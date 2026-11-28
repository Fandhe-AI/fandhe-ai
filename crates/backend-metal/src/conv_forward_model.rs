//! 常駐チェーンの Conv2d forward（`BackendOps::conv2d_forward_device_tracked` の Metal 実装。
//! イシュー #4513・親 #4488）が積む dispatch 列を、GPU に触れずに決める純関数モデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::conv2d_forward_device_impl`（macOS 限定）が、最初の encode より前に
//! [`plan_conv2d_forward_device`] を呼んで全検査（A03・A04）を済ませ、返った [`ConvForwardPlan`] の
//! [`ConvForwardPlan::call`] を順に `gemm.rs::encode_strided_bias_act_prepared_with_c_offset` へ渡す。
//! `im2col_model`・`scan_model` と同じ設計判断で `objc2` 系 FFI に触れないため `cfg(target_os)` を付けず、
//! offset・layout の写像と範囲検査を Linux（CI）で検証できる。
//!
//! # 構成（既存カーネルだけを使う。新しいシェーダーは作らない）
//! 数値の基準は Tape 経路 `autodiff::grad::conv2d_with_fallback`
//! （`im2col` → `(n, g)` ごとの `gemm_batched`〈NN〉→ bias の `add` → `relu`）。
//! - [`ConvForwardRoute::NoBias`]: Tape と同じ `(n, g)` ごとの NN の GEMM。ReLU は epilogue へ融合する
//!   （`gemm.metal` 冒頭の数値契約は、非融合の `gemm → add → relu` と bit 一致すると明記している）。
//! - [`ConvForwardRoute::BiasPerChannel`]: 出力チャネル `(n, co)` ごとの `n = 1` の TN GEMM
//!   （A = colᵀ、B = weight の `co` 行、bias は要素 offset で 1 要素）。epilogue の bias は列方向だが
//!   Conv の bias は出力チャネル方向なので、チャネルを「列」に置くことで転置カーネルも broadcast 加算
//!   カーネルも作らずに epilogue の `v += bias[col]` を使える。出力 `[P, 1]` はメモリ上 `[1, P]` と同じで、
//!   NCHW へ直接書ける。
//!
//! # bit 一致の静的な根拠（実機は未検証）
//! (i) `gemm_tiled_bias_act` は NN・TN とも TILE 順の `acc = fma(tile_a, tile_b, acc)` で積み、`fma` の
//! 乗数は可換なので各出力要素の積和は同じ k 順・同じ丸め（k 側のゼロ詰めも k だけで決まる）。
//! (ii) epilogue の `v += bias[col]` は Tape の `ew_add_f32` と同じ単一の f32 加算。(iii) epilogue の relu は
//! `ew_relu_f32` と同一式。(iv) im2col は Tape と同じカーネル。単体テストは offset・layout の写像だけを
//! ホスト模型で検証する（GPU の挙動の検証ではない）。
//!
//! # 範囲（承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4・MT-16）
//! 新規 `unsafe` は持たない。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    Activation, Conv2dParams, ShapeError, conv2d_out_shape, im2col_out_shape,
};

use crate::im2col_model::{self, Im2colDims, Im2colPrepareError};
use crate::layout::MatrixLayout;

/// dispatch の組み立て方（モジュール doc「構成」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvForwardRoute {
    /// bias なし。`(n, g)` ごとの NN の GEMM（`N * G` 回）。
    NoBias,
    /// bias あり。`(n, co)` ごとの `n = 1` の TN GEMM（`N * Cout` 回）。
    BiasPerChannel,
}

/// bias の view（`DeviceBufferView` の shape・要素 offset・裏のバッファの論理長）。
#[derive(Debug, Clone, Copy)]
pub struct ViewSpec<'a> {
    pub shape: &'a [usize],
    pub offset: usize,
    pub buf_len: usize,
}

/// `encode_strided_bias_act_prepared_with_c_offset` への 1 回ぶんの引数。a・b・c は要素単位の offset。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedGemmCall {
    pub a_offset: usize,
    pub a_layout: MatrixLayout,
    pub b_offset: usize,
    pub b_layout: MatrixLayout,
    /// bias の要素 offset（`None` なら bias なし）。epilogue は `bias[0]` だけを読む（`n = 1`）か、
    /// bias なしのとき使わない。
    pub bias_offset: Option<usize>,
    pub c_offset: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// [`plan_conv2d_forward_device`] の結果。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct ConvForwardPlan {
    pub out_shape: Vec<usize>,
    pub out_numel: usize,
    /// `[N, G, K_g, P]` の col の形状と要素数（im2col のスクラッチ）。
    pub col_shape: Vec<usize>,
    pub col_numel: usize,
    pub dims: Im2colDims,
    pub route: ConvForwardRoute,
    pub act_relu: bool,
    pub weight_offset: usize,
    pub bias_offset: Option<usize>,
    pub n_batch: usize,
    pub groups: usize,
    pub cout: usize,
    pub cout_g: usize,
    pub k_g: usize,
    pub p: usize,
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn numel(shape: &[usize]) -> Result<usize, BackendError> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))
}

fn map_prepare_error(err: Im2colPrepareError) -> BackendError {
    match err {
        // 常駐経路にホストフォールバックはない。黙って別経路へ落とさず `Unsupported` で拒否する。
        Im2colPrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(format!("conv2d_forward_device: {err}"))
        }
        Im2colPrepareError::InvalidShape { .. } => {
            BackendError::InvalidArgument(format!("conv2d_forward_device: {err}"))
        }
    }
}

/// 検査と dispatch 計画の導出（最初の encode より前に呼ぶ。A03・A04）。
///
/// - `input_len`: 入力 `DeviceBuffer` の論理長（要素数）。`input_shape` の要素数と等しいこと
/// - `weight_*`: weight の view（`shape` は `[Cout, Cin/groups, kH, kW]`）
/// - `act`: [`Activation::None`]・[`Activation::Relu`] のみ
///
/// 空出力（`N = 0` 等）は `out_numel == 0` の計画を返す（呼び出し側は起動せずゼロ確保だけ行う）。
/// `K_g == 0`（`Cin == 0`）は Tape が `gemm_batched` の k = 0 分岐の後に bias を足す非自明な経路なので、
/// 書き込み前に `InvalidArgument` で拒否する（`linear_forward_device_impl` の `k == 0` 拒否と同じ方針）。
pub fn plan_conv2d_forward_device(
    input_shape: &[usize],
    input_len: usize,
    weight: ViewSpec<'_>,
    bias: Option<ViewSpec<'_>>,
    params: &Conv2dParams,
    act: Activation,
) -> Result<ConvForwardPlan, BackendError> {
    let act_relu = match act {
        Activation::None => false,
        Activation::Relu => true,
        // `Activation` は `#[non_exhaustive]`。未知 variant を恒等として扱わず拒否する。
        _ => {
            return Err(BackendError::Unsupported(format!(
                "conv2d_forward_device: unsupported activation {act:?}"
            )));
        }
    };
    let w_shape = weight.shape;
    if w_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: w_shape.len(),
        }));
    }
    if [w_shape[2], w_shape[3]] != params.kernel_size() {
        return Err(invalid(format!(
            "conv2d_forward_device: weight kernel {:?} != params.kernel_size {:?}",
            [w_shape[2], w_shape[3]],
            params.kernel_size()
        )));
    }
    let out_shape =
        conv2d_out_shape(input_shape, w_shape, params).map_err(BackendError::ShapeMismatch)?;
    let col_shape = im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
    let cout = w_shape[0];
    if let Some(b) = bias
        && b.shape != [cout]
    {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: b.shape.to_vec(),
            rhs: vec![cout],
        }));
    }

    let in_numel = numel(input_shape)?;
    if input_len != in_numel {
        return Err(invalid(format!(
            "conv2d_forward_device: input buffer length {input_len} != numel(input) {in_numel}"
        )));
    }
    let w_numel = numel(w_shape)?;
    let w_end = weight
        .offset
        .checked_add(w_numel)
        .ok_or_else(|| invalid("conv2d_forward_device: weight view range overflows".into()))?;
    if w_end > weight.buf_len {
        return Err(invalid(format!(
            "conv2d_forward_device: weight view range [{}, {w_end}) exceeds backing buffer length {}",
            weight.offset, weight.buf_len
        )));
    }
    if let Some(b) = bias {
        let b_end = b
            .offset
            .checked_add(cout)
            .ok_or_else(|| invalid("conv2d_forward_device: bias view range overflows".into()))?;
        if b_end > b.buf_len {
            return Err(invalid(format!(
                "conv2d_forward_device: bias view range [{}, {b_end}) exceeds backing buffer length {}",
                b.offset, b.buf_len
            )));
        }
    }

    let n_batch = out_shape[0];
    let groups = col_shape[1];
    let k_g = col_shape[2];
    let p = col_shape[3];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(invalid(format!(
            "conv2d_forward_device: Cout {cout} is not divisible by groups {groups}"
        )));
    }
    let cout_g = cout / groups;
    let out_numel = numel(&out_shape)?;
    let col_numel = numel(&col_shape)?;
    if k_g == 0 {
        return Err(invalid(
            "conv2d_forward_device: K_g == 0 (Cin == 0) is not supported on the resident path"
                .to_string(),
        ));
    }
    // GEMM の m・n・k・ld は u32 に収まること（`validate_strided_dims_impl` の二重防御の前に確定させる）。
    for (what, v) in [("Cout_g", cout_g), ("K_g", k_g), ("P", p)] {
        if u32::try_from(v).is_err() {
            return Err(BackendError::Unsupported(format!(
                "conv2d_forward_device: {what}={v} exceeds the u32 kernel argument limit"
            )));
        }
    }

    // `derive_im2col_dims` が 19 値の u32 収容と col 形状の 4 軸照合を再検査する。
    let dims = im2col_model::derive_im2col_dims(input_shape, &col_shape, params, col_numel)
        .map_err(map_prepare_error)?;

    let route = if bias.is_some() {
        ConvForwardRoute::BiasPerChannel
    } else {
        ConvForwardRoute::NoBias
    };
    // 各 dispatch の範囲は、weight view（上で検査済み）・col スクラッチ（`col_numel` ちょうどを確保）・
    // 出力（`out_numel` ちょうどを確保）に収まる。closed form の根拠は `call` の doc と単体テスト
    // （全 call を列挙して範囲を検算する）を参照。
    mul(mul(n_batch, groups)?, mul(k_g, p)?)?;
    Ok(ConvForwardPlan {
        out_shape,
        out_numel,
        col_shape,
        col_numel,
        dims,
        route,
        act_relu,
        weight_offset: weight.offset,
        bias_offset: bias.map(|b| b.offset),
        n_batch,
        groups,
        cout,
        cout_g,
        k_g,
        p,
    })
}

impl ConvForwardPlan {
    /// 積む GEMM の回数（`out_numel == 0` なら 0）。
    pub fn call_count(&self) -> usize {
        if self.out_numel == 0 {
            return 0;
        }
        match self.route {
            ConvForwardRoute::NoBias => self.n_batch * self.groups,
            ConvForwardRoute::BiasPerChannel => self.n_batch * self.cout,
        }
    }

    /// `i`（`0 <= i < call_count()`）番目の GEMM の引数。
    ///
    /// - `NoBias`（`i = n * G + g`）: A = weight の `g` 群ぶん `[Cout_g, K_g]`、B = col の `(n, g)` ぶん
    ///   `[K_g, P]`、C = 出力の `(n, g)` ぶん `[Cout_g, P]`（NCHW の `(n, g * Cout_g)` 行頭と一致）
    /// - `BiasPerChannel`（`i = n * Cout + co`）: A = col の `(n, g)` ぶんの転置 `[P, K_g]`、
    ///   B = weight の `co` 行 `[K_g, 1]`、bias = `bias_offset + co`、C = 出力の `(n, co)` ぶん `[P, 1]`
    pub fn call(&self, i: usize) -> StridedGemmCall {
        let (g_stride_w, col_stride) = (self.cout_g * self.k_g, self.k_g * self.p);
        match self.route {
            ConvForwardRoute::NoBias => {
                let (n, g) = (i / self.groups, i % self.groups);
                let ng = n * self.groups + g;
                StridedGemmCall {
                    a_offset: self.weight_offset + g * g_stride_w,
                    a_layout: MatrixLayout {
                        rows: self.cout_g,
                        cols: self.k_g,
                        ld: self.k_g,
                        transposed: false,
                    },
                    b_offset: ng * col_stride,
                    b_layout: MatrixLayout {
                        rows: self.k_g,
                        cols: self.p,
                        ld: self.p,
                        transposed: false,
                    },
                    bias_offset: None,
                    c_offset: ng * self.cout_g * self.p,
                    m: self.cout_g,
                    n: self.p,
                    k: self.k_g,
                }
            }
            ConvForwardRoute::BiasPerChannel => {
                let (n, co) = (i / self.cout, i % self.cout);
                let g = co / self.cout_g;
                let ng = n * self.groups + g;
                StridedGemmCall {
                    a_offset: ng * col_stride,
                    a_layout: MatrixLayout {
                        rows: self.p,
                        cols: self.k_g,
                        ld: self.p,
                        transposed: true,
                    },
                    b_offset: self.weight_offset + co * self.k_g,
                    b_layout: MatrixLayout {
                        rows: self.k_g,
                        cols: 1,
                        ld: 1,
                        transposed: false,
                    },
                    bias_offset: self.bias_offset.map(|o| o + co),
                    c_offset: (n * self.cout + co) * self.p,
                    m: self.p,
                    n: 1,
                    k: self.k_g,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::required_span;

    fn params(
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        g: usize,
    ) -> Conv2dParams {
        Conv2dParams::new(k, s, p, d, g).unwrap()
    }

    struct Case {
        x: Vec<usize>,
        w: Vec<usize>,
        p: Conv2dParams,
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                x: vec![2, 4, 6, 6],
                w: vec![6, 4, 3, 3],
                p: params([3, 3], [1, 1], [1, 1], [1, 1], 1),
            },
            Case {
                x: vec![2, 4, 7, 5],
                w: vec![6, 2, 2, 3],
                p: params([2, 3], [2, 1], [0, 1], [1, 2], 2),
            },
            Case {
                x: vec![3, 4, 5, 5],
                w: vec![4, 1, 3, 3],
                p: params([3, 3], [1, 2], [2, 0], [1, 1], 4),
            },
            Case {
                x: vec![1, 3, 4, 4],
                w: vec![5, 3, 1, 1],
                p: params([1, 1], [1, 1], [0, 0], [1, 1], 1),
            },
        ]
    }

    fn plan_for(c: &Case, w_off: usize, bias_off: Option<usize>) -> ConvForwardPlan {
        let wn: usize = c.w.iter().product();
        let xn: usize = c.x.iter().product();
        let cout = c.w[0];
        let bshape = [cout];
        let bias = bias_off.map(|o| ViewSpec {
            shape: &bshape,
            offset: o,
            buf_len: o + cout + 2,
        });
        plan_conv2d_forward_device(
            &c.x,
            xn,
            ViewSpec {
                shape: &c.w,
                offset: w_off,
                buf_len: w_off + wn + 1,
            },
            bias,
            &c.p,
            Activation::Relu,
        )
        .unwrap()
    }

    /// カーネル `gemm_tiled_bias_act` の添字式と TILE 順 `f32::mul_add` のホスト模型（offset・layout の
    /// 写像の検証用。GPU の挙動の検証ではない）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_model(
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        call: &StridedGemmCall,
        relu: bool,
        c: &mut [f32],
    ) {
        let at = |r: usize, kk: usize| {
            let l = call.a_layout;
            call_at(a, call.a_offset, l, r, kk)
        };
        let bt = |kk: usize, col: usize| call_at(b, call.b_offset, call.b_layout, kk, col);
        for row in 0..call.m {
            for col in 0..call.n {
                let mut acc = 0.0f32;
                for kk in 0..call.k {
                    acc = at(row, kk).mul_add(bt(kk, col), acc);
                }
                let mut v = acc;
                if let (Some(bs), Some(o)) = (bias, call.bias_offset) {
                    v += bs[o + col];
                }
                if relu {
                    v = if v > 0.0 { v } else { 0.0 };
                }
                c[call.c_offset + row * call.n + col] = v;
            }
        }
    }

    fn call_at(d: &[f32], off: usize, l: MatrixLayout, r: usize, c: usize) -> f32 {
        if l.transposed {
            d[off + c * l.ld + r]
        } else {
            d[off + r * l.ld + c]
        }
    }

    fn special(i: usize) -> f32 {
        match i % 11 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            5 => f32::from_bits(1),
            6 => -f32::from_bits(3),
            _ => ((i * 2654435761usize) % 1000) as f32 / 97.0 - 5.0,
        }
    }

    fn vals(n: usize, special_values: bool, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                if special_values && (i + salt).is_multiple_of(7) {
                    special(i + salt)
                } else {
                    (((i + salt) * 40503usize) % 997) as f32 / 61.0 - 8.0
                }
            })
            .collect()
    }

    fn same(a: f32, b: f32) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }

    /// 全 call の範囲が weight view・col・出力・bias に収まり、出力は重ならず全体をちょうど覆う。
    #[test]
    fn calls_stay_in_bounds_and_cover_output_exactly() {
        for c in cases() {
            for (w_off, bias_off) in [(0, None), (3, None), (0, Some(1)), (3, Some(5))] {
                let plan = plan_for(&c, w_off, bias_off);
                let w_numel: usize = c.w.iter().product();
                let mut covered = vec![0u8; plan.out_numel];
                for i in 0..plan.call_count() {
                    let call = plan.call(i);
                    let a_span = required_span(&call.a_layout).unwrap();
                    let b_span = required_span(&call.b_layout).unwrap();
                    match plan.route {
                        ConvForwardRoute::NoBias => {
                            assert!(call.a_offset + a_span <= w_off + w_numel);
                            assert!(call.a_offset >= w_off);
                            assert!(call.b_offset + b_span <= plan.col_numel);
                        }
                        ConvForwardRoute::BiasPerChannel => {
                            assert!(call.a_offset + a_span <= plan.col_numel);
                            assert!(call.b_offset >= w_off);
                            assert!(call.b_offset + b_span <= w_off + w_numel);
                            assert!(call.bias_offset.unwrap() < bias_off.unwrap() + plan.cout);
                        }
                    }
                    for slot in covered.iter_mut().skip(call.c_offset).take(call.m * call.n) {
                        *slot += 1;
                    }
                }
                assert!(covered.iter().all(|&n| n == 1), "出力が重複または欠落");
            }
        }
    }

    /// プランの dispatch 列（NN または n = 1 の TN）が、Tape の合成（im2col → (n, g) ごとの NN →
    /// bias add → relu）とホスト模型上で bit 一致する（NaN はクラス一致）。
    #[test]
    fn plan_matches_tape_composition_on_host_model() {
        for special_values in [false, true] {
            for c in cases() {
                for (w_off, bias_off) in [(0, None), (3, None), (0, Some(1)), (3, Some(5))] {
                    let plan = plan_for(&c, w_off, bias_off);
                    let xn: usize = c.x.iter().product();
                    let w_numel: usize = c.w.iter().product();
                    let cout = c.w[0];
                    let x = vals(xn, special_values, 1);
                    let w_buf = vals(w_off + w_numel + 1, special_values, 2);
                    let b_buf = vals(bias_off.unwrap_or(0) + cout + 2, special_values, 3);
                    let col = im2col_model::im2col_model(&x, &plan.dims).unwrap();
                    assert_eq!(col.len(), plan.col_numel);

                    // Tape: (n, g) ごとの NN → [N, Cout, P] → bias を足す → relu。
                    let mut tape = vec![0.0f32; plan.out_numel];
                    for n in 0..plan.n_batch {
                        for g in 0..plan.groups {
                            let ng = n * plan.groups + g;
                            for co_g in 0..plan.cout_g {
                                for pp in 0..plan.p {
                                    let mut acc = 0.0f32;
                                    for kk in 0..plan.k_g {
                                        let wv =
                                            w_buf[w_off + (g * plan.cout_g + co_g) * plan.k_g + kk];
                                        let cv = col[ng * plan.k_g * plan.p + kk * plan.p + pp];
                                        acc = wv.mul_add(cv, acc);
                                    }
                                    tape[(n * plan.cout + g * plan.cout_g + co_g) * plan.p + pp] =
                                        acc;
                                }
                            }
                        }
                    }
                    for n in 0..plan.n_batch {
                        for co in 0..plan.cout {
                            for pp in 0..plan.p {
                                let e = &mut tape[(n * plan.cout + co) * plan.p + pp];
                                if let Some(o) = bias_off {
                                    *e += b_buf[o + co];
                                }
                                *e = if *e > 0.0 { *e } else { 0.0 };
                            }
                        }
                    }

                    let mut got = vec![f32::from_bits(0xdead_beef); plan.out_numel];
                    for i in 0..plan.call_count() {
                        let call = plan.call(i);
                        let (a, b): (&[f32], &[f32]) = match plan.route {
                            ConvForwardRoute::NoBias => (&w_buf, &col),
                            ConvForwardRoute::BiasPerChannel => (&col, &w_buf),
                        };
                        let bias = bias_off.map(|_| b_buf.as_slice());
                        gemm_model(a, b, bias, &call, plan.act_relu, &mut got);
                    }
                    for (e, (g, t)) in got.iter().zip(&tape).enumerate() {
                        assert!(same(*g, *t), "要素 {e}: {g:?} vs {t:?} ({:?})", plan.route);
                    }
                }
            }
        }
    }

    fn base() -> (Vec<usize>, Vec<usize>, Conv2dParams) {
        (
            vec![2, 4, 6, 6],
            vec![6, 4, 3, 3],
            params([3, 3], [1, 1], [1, 1], [1, 1], 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_plan(
        x: &[usize],
        x_len: usize,
        w: &[usize],
        w_off: usize,
        w_len: usize,
        bias: Option<(&[usize], usize, usize)>,
        p: &Conv2dParams,
        act: Activation,
    ) -> Result<ConvForwardPlan, BackendError> {
        plan_conv2d_forward_device(
            x,
            x_len,
            ViewSpec {
                shape: w,
                offset: w_off,
                buf_len: w_len,
            },
            bias.map(|(shape, offset, buf_len)| ViewSpec {
                shape,
                offset,
                buf_len,
            }),
            p,
            act,
        )
    }

    #[test]
    fn rejects_bad_inputs_before_any_dispatch() {
        let (x, w, p) = base();
        let xn: usize = x.iter().product();
        let wn: usize = w.iter().product();
        // 未対応 act。
        assert!(matches!(
            try_plan(&x, xn, &w, 0, wn, None, &p, Activation::Sigmoid),
            Err(BackendError::Unsupported(_))
        ));
        // weight の rank。
        assert!(matches!(
            try_plan(&x, xn, &[6, 4, 3], 0, wn, None, &p, Activation::None),
            Err(BackendError::ShapeMismatch(_))
        ));
        // kernel 不一致。
        assert!(try_plan(&x, xn, &[6, 4, 2, 2], 0, wn, None, &p, Activation::None).is_err());
        // bias の shape 不一致。
        assert!(try_plan(&x, xn, &w, 0, wn, Some((&[5], 0, 9)), &p, Activation::None).is_err());
        // input 長の不一致。
        assert!(try_plan(&x, xn - 1, &w, 0, wn, None, &p, Activation::None).is_err());
        // weight view が範囲外。
        assert!(try_plan(&x, xn, &w, 1, wn, None, &p, Activation::None).is_err());
        assert!(try_plan(&x, xn, &w, usize::MAX, wn, None, &p, Activation::None).is_err());
        // bias view が範囲外。
        assert!(try_plan(&x, xn, &w, 0, wn, Some((&[6], 1, 6)), &p, Activation::None).is_err());
        assert!(
            try_plan(
                &x,
                xn,
                &w,
                0,
                wn,
                Some((&[6], usize::MAX, 6)),
                &p,
                Activation::None
            )
            .is_err()
        );
        // Cin == 0（K_g == 0）。
        let p1 = params([3, 3], [1, 1], [1, 1], [1, 1], 1);
        assert!(
            try_plan(
                &[2, 0, 6, 6],
                0,
                &[6, 0, 3, 3],
                0,
                0,
                None,
                &p1,
                Activation::None
            )
            .is_err()
        );
        // 正常系。
        assert!(try_plan(&x, xn, &w, 0, wn, None, &p, Activation::Relu).is_ok());
    }

    #[test]
    fn empty_batch_yields_empty_plan() {
        let (_, w, p) = base();
        let wn: usize = w.iter().product();
        let plan = try_plan(&[0, 4, 6, 6], 0, &w, 0, wn, None, &p, Activation::None).unwrap();
        assert_eq!(plan.out_numel, 0);
        assert_eq!(plan.call_count(), 0);
    }
}
