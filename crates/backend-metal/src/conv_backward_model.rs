//! 常駐チェーンの Conv2d backward（`BackendOps::conv2d_backward_weight_device_tracked`・
//! `conv2d_backward_input_device_tracked` の Metal 実装）が積む dispatch 列を、GPU に触れずに決める
//! 純関数モデル。dW・dX の GEMM は `(n, g)` ごとの dispatch（`*_call`）か、バッチ軸を grid の z に載せた
//! 1 dispatch（`*_batch`。`gemm_tiled_strided_batched`）で積む。両者の各要素の FMA 順は同一。数値の基準は同一デバイスの Tape 経路
//! （`autodiff::grad` の `Op::Conv2d` VJP）。
//!
//! - 呼び出し: `ops.rs::MetalBackendOps::conv2d_backward_{weight,input}_device_impl`（macOS 限定）が最初の
//!   encode より前に [`plan_conv2d_backward_weight_device`]・[`plan_conv2d_backward_input_device`] で全検査
//!   （A03・A04）を済ませ、プランの `*_call(i)`・`*_reduce()` を既存の encode 入口へ渡す。
//!   `objc2` 系 FFI に触れないため `cfg(target_os)` を付けず、offset・layout の写像と範囲検査を Linux で検証できる。
//! - dW: im2col(input) → `(n, g)` ごとの NT の GEMM を `[N, G, Cout_g, K_g]` のスクラッチへ → N 軸を
//!   `gemm_bias_grad_reduce_f32`（`f64` 逐次和）で縮約して `grad[dw_offset..]` へ。
//! - db: `g` を既存 `im2col_f32` で転置（`[N, 1, Cout, P]` を kernel `[1, P]` の入力とみなす）→
//!   `[N·P, Cout]` の行方向和を同じ縮約カーネルで `grad[db_offset..]` へ。
//! - dX: `(n, g)` ごとの TN の GEMM を `[N, G, K_g, P]` のスクラッチへ → `col2im_f32`（gather 型・soft-f64 逐次和）で dX へ。
//! - bit 一致の根拠（実機は未検証）: GEMM は NN・NT・TN とも TILE 順の `fma` 累積で転置はロード元の添字だけが
//!   変わる。縮約カーネルは `acc = +0.0`（`f64`）から行昇順に加算し 1 回だけ `f32` へ丸め、`m == 1` は
//!   直接コピー。im2col・col2im は Tape と同じカーネル。単体テストは offset・layout の写像と縮約順だけを
//!   ホスト模型で検証する（GPU の挙動の検証ではない）。
//! - 範囲外: `N == 0`・`Cout == 0`・`K_g == 0` の dW・db は書き込み前に `Unsupported`（常駐経路に
//!   ホストフォールバックはなく、`Ok` で古い勾配を残さないため）。dX は入力が空なら確保だけ返す。
//! - 統合 GEMM 経路（イシュー #5040）: dX は [`ConvBackwardInputPlan::simdgroup`] が適格なときだけ、g の並べ替え →
//!   本番の simdgroup GEMM 1 dispatch（`w_gᵀ @ g`。co 昇順の単一 K ループ）→ k-major col2im（soft-f64・(kh, kw) 昇順は
//!   従来のまま）の 3 dispatch の計画を返す。適格でなければ `None` で従来の `batch()`／`call(i)` へ戻る。
//! - 承認記録は `docs/backend-metal-resident-stage23-unsafe-audit.md` §12。新規 `unsafe` は持たない。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Conv2dParams, ShapeError, conv2d_out_shape, im2col_out_shape};

use crate::conv_forward_model::{
    ConvSimdgroupGate, ConvSimdgroupGeometry, StridedGemmCall, UnifiedGemmCall, ViewSpec,
    simdgroup_shape_eligible,
};
use crate::gemm_batch_model::{BatchStrides, StridedBatchedGemmCall};
use crate::im2col_model::{self, Im2colDims, Im2colKind, Im2colPrepareError};
use crate::layout::MatrixLayout;

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn unsupported(msg: String) -> BackendError {
    BackendError::Unsupported(msg)
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn numel(shape: &[usize]) -> Result<usize, BackendError> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(overflow)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn map_prepare_error(name: &str, err: Im2colPrepareError) -> BackendError {
    match err {
        // 常駐経路にホストフォールバックはない。黙って別経路へ落とさず `Unsupported` で拒否する。
        Im2colPrepareError::SizeLimitExceeded { .. } => unsupported(format!("{name}: {err}")),
        Im2colPrepareError::InvalidShape { .. } => invalid(format!("{name}: {err}")),
    }
}

fn check_u32(name: &str, what: &str, v: usize) -> Result<(), BackendError> {
    if u32::try_from(v).is_err() {
        return Err(unsupported(format!(
            "{name}: {what}={v} exceeds the u32 kernel argument limit"
        )));
    }
    Ok(())
}

/// `gemm_bias_grad_reduce_f32` への 1 回ぶんの引数（入力 `g` は縮約元のスクラッチ）。
/// `layout` は縮約元の `[m, n]` 行列（`m` 行を昇順に和を取り、`n` 個を `out_offset` から書く）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceCall {
    pub g_offset: usize,
    pub layout: MatrixLayout,
    pub out_offset: usize,
}

/// [`plan_conv2d_backward_weight_device`] の結果。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct ConvBackwardWeightPlan {
    pub n_batch: usize,
    pub groups: usize,
    pub cout: usize,
    pub cout_g: usize,
    pub k_g: usize,
    pub p: usize,
    pub w_numel: usize,
    /// im2col(input) の col スクラッチ `[N, G, K_g, P]` の要素数と dims。
    pub col_numel: usize,
    pub col_dims: Im2colDims,
    /// dW の N 軸縮約前 `[N, G, Cout_g, K_g]` のスクラッチ要素数（`N * w_numel`）。
    pub dw_full_numel: usize,
    /// db ありのときの転置 im2col の dims（`g` を `[N, 1, Cout, P]` とみなす）と出力の要素数
    /// （`N * P * Cout`）。
    pub transpose_dims: Option<Im2colDims>,
    pub rows_numel: usize,
    pub g_offset: usize,
    pub dw_offset: usize,
    pub db_offset: Option<usize>,
}

/// dW・db の検査と dispatch 計画の導出（最初の encode より前に呼ぶ。A03・A04）。
///
/// - `input`・`g`: view の shape・offset・裏のバッファの論理長。im2col の結線は offset 0 固定
///   （MT-4。区分 (ii) では変えない）なので、どちらも `offset == 0` かつ論理長 == numel を要求する
/// - `grad_len`: 勾配連結バッファの論理長。`offsets = (dw_offset, db_offset)` の範囲・重なりを検査する
pub fn plan_conv2d_backward_weight_device(
    input: ViewSpec<'_>,
    g: ViewSpec<'_>,
    params: &Conv2dParams,
    grad_len: usize,
    offsets: (usize, Option<usize>),
) -> Result<ConvBackwardWeightPlan, BackendError> {
    const NAME: &str = "conv2d_backward_weight_device";
    let (dw_offset, db_offset) = offsets;
    let (w_shape, col_shape) = backward_shapes(NAME, input.shape, g.shape, None, params)?;
    let w_numel = numel(&w_shape)?;
    let cout = w_shape[0];
    let in_numel = numel(input.shape)?;
    let g_numel = numel(g.shape)?;
    for (what, v, n) in [("input", &input, in_numel), ("g", &g, g_numel)] {
        if v.offset != 0 || v.buf_len != n {
            return Err(unsupported(format!(
                "{NAME}: {what} view must start at offset 0 and cover its whole buffer \
                 (offset={}, buffer length={}, numel={n})",
                v.offset, v.buf_len
            )));
        }
    }

    let n_batch = input.shape[0];
    let groups = col_shape[1];
    let k_g = col_shape[2];
    let p = col_shape[3];
    if n_batch == 0 || cout == 0 || k_g == 0 {
        return Err(unsupported(format!(
            "{NAME}: empty batch/channels (N={n_batch}, Cout={cout}, K_g={k_g}) is not supported on \
             the resident path"
        )));
    }
    let cout_g = cout / groups;

    // grad の範囲（overflow・範囲外・dW と db の重なり）。CPU の `conv2d_backward_weight_device_core` と同じ判定。
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
    for (off, len) in [(Some(dw_offset), w_numel), (db_offset, cout)] {
        let Some(off) = off else { continue };
        let end = off
            .checked_add(len)
            .ok_or_else(|| invalid(format!("{NAME}: grad offset + length overflowed usize")))?;
        if end > grad_len {
            return Err(invalid(format!(
                "{NAME}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_len})"
            )));
        }
        ranges.push((off, end));
    }
    if let [(a0, a1), (b0, b1)] = ranges[..]
        && a0 < b1
        && b0 < a1
    {
        return Err(invalid(format!(
            "{NAME}: dW and db ranges overlap in the gradient buffer"
        )));
    }

    let col_numel = numel(&col_shape)?;
    let dw_full_numel = mul(n_batch, w_numel)?;
    let np = mul(n_batch, p)?;
    let rows_numel = mul(np, cout)?;
    // GEMM（m・n・k・ld）と縮約（m・n・ld）の u32 収容。`validate_strided_dims_impl` が encode のたびに再検査する。
    for (what, v) in [
        ("Cout_g", cout_g),
        ("K_g", k_g),
        ("P", p),
        ("N", n_batch),
        ("numel(W)", w_numel),
        ("N*P", np),
        ("Cout", cout),
    ] {
        check_u32(NAME, what, v)?;
    }
    let col_dims = im2col_model::derive_im2col_dims(input.shape, &col_shape, params, col_numel)
        .map_err(|e| map_prepare_error(NAME, e))?;
    let transpose_dims = if db_offset.is_some() {
        Some(transpose_dims(NAME, n_batch, cout, p, rows_numel)?)
    } else {
        None
    };
    Ok(ConvBackwardWeightPlan {
        n_batch,
        groups,
        cout,
        cout_g,
        k_g,
        p,
        w_numel,
        col_numel,
        col_dims,
        dw_full_numel,
        transpose_dims,
        rows_numel,
        g_offset: g.offset,
        dw_offset,
        db_offset,
    })
}

/// `g`（`[N, Cout, P]` を `[N, 1, Cout, P]` とみなす）を、kernel `[1, P]`・stride 1・padding 0 の
/// im2col へ通すと col `[N, 1, P, Cout]` が `permute([0, 2, 3, 1])` と同一配置の純コピーになる。
fn transpose_dims(
    name: &str,
    n_batch: usize,
    cout: usize,
    p: usize,
    rows_numel: usize,
) -> Result<Im2colDims, BackendError> {
    let tp = Conv2dParams::new([1, p], [1, 1], [0, 0], [1, 1], 1)
        .map_err(|e| invalid(format!("{name}: transposer params: {e:?}")))?;
    im2col_model::derive_im2col_dims(
        &[n_batch, 1, cout, p],
        &[n_batch, 1, p, cout],
        &tp,
        rows_numel,
    )
    .map_err(|e| map_prepare_error(name, e))
}

impl ConvBackwardWeightPlan {
    /// dW の GEMM の回数（`N * G`）。
    pub fn dw_call_count(&self) -> usize {
        self.n_batch * self.groups
    }

    /// `i = n * G + g` 番目の dW 用 GEMM。A = `g` の `(n, g)` ぶん `[Cout_g, P]`（NN）、
    /// B = col の `(n, g)` ぶん `[P, K_g]`（col `[K_g, P]` の転置 view）、C = `[N, G, Cout_g, K_g]` の
    /// `(n, g)` ぶん。
    pub fn dw_call(&self, i: usize) -> StridedGemmCall {
        let (n, g) = (i / self.groups, i % self.groups);
        let ng = n * self.groups + g;
        StridedGemmCall {
            a_offset: self.g_offset + (n * self.cout + g * self.cout_g) * self.p,
            a_layout: MatrixLayout {
                rows: self.cout_g,
                cols: self.p,
                ld: self.p,
                transposed: false,
            },
            b_offset: ng * self.k_g * self.p,
            b_layout: MatrixLayout {
                rows: self.p,
                cols: self.k_g,
                ld: self.p,
                transposed: true,
            },
            bias_offset: None,
            c_offset: ng * self.cout_g * self.k_g,
            m: self.cout_g,
            n: self.k_g,
            k: self.p,
        }
    }

    /// dW の GEMM 全体を 1 dispatch で積む引数（`dw_call(i)` の `(n, g)` 全件と同じ offset 写像）。
    /// stride が `u32` を超えるなど検査に通らないときは `None`（呼び出し側は `dw_call` のループへ落ちる）。
    pub fn dw_batch(&self) -> Option<StridedBatchedGemmCall> {
        if self.dw_call_count() == 0 {
            return None;
        }
        let c0 = self.dw_call(0);
        let mn = self.cout_g.checked_mul(self.k_g)?;
        let batch = BatchStrides {
            count_n: self.n_batch,
            groups: self.groups,
            a_sn: self.cout.checked_mul(self.p)?,
            a_sg: self.cout_g.checked_mul(self.p)?,
            b_sn: self.groups.checked_mul(self.k_g)?.checked_mul(self.p)?,
            b_sg: self.k_g.checked_mul(self.p)?,
            c_sn: self.groups.checked_mul(mn)?,
            c_sg: mn,
        };
        batch.check(c0.m, c0.n).ok()?;
        Some(StridedBatchedGemmCall {
            a_offset: c0.a_offset,
            a_layout: c0.a_layout,
            b_offset: c0.b_offset,
            b_layout: c0.b_layout,
            c_offset: c0.c_offset,
            m: c0.m,
            n: c0.n,
            k: c0.k,
            batch,
        })
    }

    /// dW の N 軸縮約（入力 = `dw_full`・出力 = `grad[dw_offset..+numel(W)]`）。
    pub fn dw_reduce(&self) -> ReduceCall {
        ReduceCall {
            g_offset: 0,
            layout: MatrixLayout {
                rows: self.n_batch,
                cols: self.w_numel,
                ld: self.w_numel,
                transposed: false,
            },
            out_offset: self.dw_offset,
        }
    }

    /// db の行方向縮約（入力 = 転置済みの `[N·P, Cout]`・出力 = `grad[db_offset..+Cout]`）。
    /// db なしなら `None`。
    pub fn db_reduce(&self) -> Option<ReduceCall> {
        self.db_offset.map(|out_offset| ReduceCall {
            g_offset: 0,
            layout: MatrixLayout {
                rows: self.n_batch * self.p,
                cols: self.cout,
                ld: self.cout,
                transposed: false,
            },
            out_offset,
        })
    }
}

/// [`plan_conv2d_backward_input_device`] の結果。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct ConvBackwardInputPlan {
    pub input_shape: Vec<usize>,
    pub in_numel: usize,
    pub col_numel: usize,
    /// col2im の dims（`numel` は dX の要素数）。
    pub dims: Im2colDims,
    pub n_batch: usize,
    pub groups: usize,
    pub cout: usize,
    pub cout_g: usize,
    pub k_g: usize,
    pub p: usize,
    pub weight_offset: usize,
    pub g_offset: usize,
}

/// dX の検査と dispatch 計画の導出（最初の encode より前に呼ぶ。A03・A04）。
/// `weight`・`g` は GEMM が offset 付きで読むので offset ≠ 0 を許す（範囲は検査する）。
/// 入力が空（`in_numel == 0`）のときは `in_numel == 0` の計画を返す（呼び出し側は確保だけ行う）。
pub fn plan_conv2d_backward_input_device(
    weight: ViewSpec<'_>,
    g: ViewSpec<'_>,
    input_shape: &[usize],
    params: &Conv2dParams,
) -> Result<ConvBackwardInputPlan, BackendError> {
    const NAME: &str = "conv2d_backward_input_device";
    let (w_shape, col_shape) =
        backward_shapes(NAME, input_shape, g.shape, Some(weight.shape), params)?;
    let in_numel = numel(input_shape)?;
    for (what, v) in [("weight", &weight), ("g", &g)] {
        let end = v
            .offset
            .checked_add(numel(v.shape)?)
            .ok_or_else(|| invalid(format!("{NAME}: {what} view range overflows")))?;
        if end > v.buf_len {
            return Err(invalid(format!(
                "{NAME}: {what} view range [{}, {end}) exceeds backing buffer length {}",
                v.offset, v.buf_len
            )));
        }
    }
    let n_batch = input_shape[0];
    let groups = col_shape[1];
    let k_g = col_shape[2];
    let p = col_shape[3];
    let cout = w_shape[0];
    let cout_g = cout / groups;
    let col_numel = numel(&col_shape)?;
    if in_numel != 0 && cout == 0 {
        return Err(unsupported(format!(
            "{NAME}: Cout == 0 is not supported on the resident path"
        )));
    }
    for (what, v) in [("Cout_g", cout_g), ("K_g", k_g), ("P", p)] {
        check_u32(NAME, what, v)?;
    }
    mul(mul(n_batch, groups)?, mul(k_g, p)?)?;
    let dims = im2col_model::derive_im2col_dims(input_shape, &col_shape, params, in_numel)
        .map_err(|e| map_prepare_error(NAME, e))?;
    Ok(ConvBackwardInputPlan {
        input_shape: input_shape.to_vec(),
        in_numel,
        col_numel,
        dims,
        n_batch,
        groups,
        cout,
        cout_g,
        k_g,
        p,
        weight_offset: weight.offset,
        g_offset: g.offset,
    })
}

impl ConvBackwardInputPlan {
    /// dX 用 GEMM の回数（`in_numel == 0` なら 0）。
    pub fn call_count(&self) -> usize {
        if self.in_numel == 0 {
            0
        } else {
            self.n_batch * self.groups
        }
    }

    /// `i = n * G + g` 番目の dX 用 GEMM。A = weight の `g` 群ぶん `[Cout_g, K_g]` の転置 view `[K_g, Cout_g]`、
    /// B = `g` の `(n, g)` ぶん `[Cout_g, P]`、C = d_col `[N, G, K_g, P]` の `(n, g)` ぶん。
    pub fn call(&self, i: usize) -> StridedGemmCall {
        let (n, g) = (i / self.groups, i % self.groups);
        let ng = n * self.groups + g;
        StridedGemmCall {
            a_offset: self.weight_offset + g * self.cout_g * self.k_g,
            a_layout: MatrixLayout {
                rows: self.k_g,
                cols: self.cout_g,
                ld: self.k_g,
                transposed: true,
            },
            b_offset: self.g_offset + (n * self.cout + g * self.cout_g) * self.p,
            b_layout: MatrixLayout {
                rows: self.cout_g,
                cols: self.p,
                ld: self.p,
                transposed: false,
            },
            bias_offset: None,
            c_offset: ng * self.k_g * self.p,
            m: self.k_g,
            n: self.p,
            k: self.cout_g,
        }
    }

    /// dX の GEMM 全体を 1 dispatch で積む引数（`call(i)` の `(n, g)` 全件と同じ offset 写像。A は n に依存しない）。
    /// 検査に通らないときは `None`（呼び出し側は `call` のループへ落ちる）。
    pub fn batch(&self) -> Option<StridedBatchedGemmCall> {
        if self.call_count() == 0 {
            return None;
        }
        let c0 = self.call(0);
        let batch = BatchStrides {
            count_n: self.n_batch,
            groups: self.groups,
            a_sn: 0,
            a_sg: self.cout_g.checked_mul(self.k_g)?,
            b_sn: self.cout.checked_mul(self.p)?,
            b_sg: self.cout_g.checked_mul(self.p)?,
            c_sn: self.groups.checked_mul(self.k_g)?.checked_mul(self.p)?,
            c_sg: self.k_g.checked_mul(self.p)?,
        };
        batch.check(c0.m, c0.n).ok()?;
        Some(StridedBatchedGemmCall {
            a_offset: c0.a_offset,
            a_layout: c0.a_layout,
            b_offset: c0.b_offset,
            b_layout: c0.b_layout,
            c_offset: c0.c_offset,
            m: c0.m,
            n: c0.n,
            k: c0.k,
            batch,
        })
    }
}

/// dX の統合 GEMM 経路の計画（[`ConvBackwardInputPlan::simdgroup`]）。
///
/// dispatch は 3 本: (1) g `[N, Cout, P]`（`g_offset` 付き view）を `[Cout, col_ld]` へ並べ替える
/// （pad 列は 0。全要素を書く）→ (2) `gemm` の統合 GEMM で d_col `[K_g, col_ld]` を書く
/// （A = weight の転置 view、B = 並べ替え後の g。`should_split_k` を通らない）→ (3) k-major col2im で dX へ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvBwdInputSimdgroupPlan {
    pub geometry: ConvSimdgroupGeometry,
    /// k-major col2im 用の dims（`numel` は dX の要素数）。
    pub dims: Im2colDims,
    pub gemm: UnifiedGemmCall,
    /// 並べ替え元の g の要素 offset（検査済みの view。MT-3 で結線する）。
    pub g_offset: usize,
}

impl ConvBackwardInputPlan {
    /// 統合 GEMM 経路の計画。次のどれかが外れると `None`（呼び出し側は従来の経路へ戻る）。
    /// - 装置・切り替え（`gate`）
    /// - 形（[`simdgroup_shape_eligible`]。weight の offset が 4 の倍数）
    /// - 幾何（[`ConvSimdgroupGeometry::new`]）と、k-major col2im の `i32` 添字の収容
    pub fn simdgroup(&self, gate: ConvSimdgroupGate) -> Option<ConvBwdInputSimdgroupPlan> {
        if !gate.apple7 || !gate.enabled || self.in_numel == 0 {
            return None;
        }
        if !simdgroup_shape_eligible(self.groups, self.cout, self.k_g, self.weight_offset) {
            return None;
        }
        let geometry = ConvSimdgroupGeometry::new(self.n_batch, self.cout, self.k_g, self.p)?;
        if self.dims.n_batch as usize != geometry.n_batch || self.dims.p as usize != geometry.p {
            return None;
        }
        if !im2col_model::kmajor_index_fits_i32(
            &self.dims,
            Im2colKind::Col2im,
            self.in_numel,
            geometry.col_ld,
        ) {
            return None;
        }
        Some(ConvBwdInputSimdgroupPlan {
            geometry,
            dims: self.dims,
            gemm: UnifiedGemmCall {
                a_offset: self.weight_offset,
                a_layout: MatrixLayout {
                    rows: self.k_g,
                    cols: self.cout,
                    ld: self.k_g,
                    transposed: true,
                },
                b_offset: 0,
                b_layout: MatrixLayout {
                    rows: self.cout,
                    cols: geometry.col_ld,
                    ld: geometry.col_ld,
                    transposed: false,
                },
                m: self.k_g,
                n: geometry.col_ld,
                k: self.cout,
            },
            g_offset: self.g_offset,
        })
    }
}

/// backward 共通の形状検査（CPU の `conv2d_backward_shapes` と同等。モデル側で独立に行う）。
/// 返す `(w_shape, im2col_shape)` は `conv2d_out_shape(input, w_shape, params) == g_shape` を満たす。
fn backward_shapes(
    name: &str,
    input_shape: &[usize],
    g_shape: &[usize],
    w_shape: Option<&[usize]>,
    params: &Conv2dParams,
) -> Result<(Vec<usize>, Vec<usize>), BackendError> {
    let im2col_shape =
        im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
    if g_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: g_shape.len(),
        }));
    }
    let groups = params.groups();
    let cout = g_shape[1];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(invalid(format!(
            "{name}: Cout {cout} is not divisible by groups {groups}"
        )));
    }
    let [kh, kw] = params.kernel_size();
    let w_shape: Vec<usize> = match w_shape {
        Some(w) => {
            if w.len() != 4 {
                return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                    expected: 4,
                    actual: w.len(),
                }));
            }
            if [w[2], w[3]] != params.kernel_size() {
                return Err(invalid(format!(
                    "{name}: weight kernel {:?} != params.kernel_size {:?}",
                    [w[2], w[3]],
                    params.kernel_size()
                )));
            }
            w.to_vec()
        }
        None => vec![cout, input_shape[1] / groups, kh, kw],
    };
    let out_shape =
        conv2d_out_shape(input_shape, &w_shape, params).map_err(BackendError::ShapeMismatch)?;
    if out_shape != g_shape {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: g_shape.to_vec(),
            rhs: out_shape,
        }));
    }
    Ok((w_shape, im2col_shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::required_span;
    use crate::soft_f64;
    use fandhe_ai_tensor_core::grad_reduce_ref::{bias_grad_rows_f64, reduce_axes_to_target_f64};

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
                x: vec![3, 4, 7, 5],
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
            Case {
                x: vec![2, 2, 5, 4],
                w: vec![3, 2, 3, 2],
                p: params([3, 2], [1, 1], [1, 0], [1, 1], 1),
            },
        ]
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

    fn call_at(d: &[f32], off: usize, l: MatrixLayout, r: usize, c: usize) -> f32 {
        if l.transposed {
            d[off + c * l.ld + r]
        } else {
            d[off + r * l.ld + c]
        }
    }

    /// `gemm_tiled_bias_act`（bias・act なし）の添字式と k 昇順 `mul_add` のホスト模型。
    fn gemm_model(a: &[f32], b: &[f32], call: &StridedGemmCall, c: &mut [f32]) {
        for row in 0..call.m {
            for col in 0..call.n {
                let mut acc = 0.0f32;
                for kk in 0..call.k {
                    acc = call_at(a, call.a_offset, call.a_layout, row, kk)
                        .mul_add(call_at(b, call.b_offset, call.b_layout, kk, col), acc);
                }
                c[call.c_offset + row * call.n + col] = acc;
            }
        }
    }

    /// `gemm_bias_grad_reduce_f32` のホスト模型（`m == 1` は直接コピー、それ以外は `soft_f64` の逐語モデル）。
    fn reduce_model(src: &[f32], r: &ReduceCall, out: &mut [f32]) {
        let (m, n, ld) = (r.layout.rows, r.layout.cols, r.layout.ld);
        for col in 0..n {
            out[r.out_offset + col] = if m == 1 {
                src[r.g_offset + col]
            } else {
                f32::from_bits(soft_f64::sequential_sum_f32_bits(
                    (0..m).map(|row| src[r.g_offset + row * ld + col].to_bits()),
                ))
            };
        }
    }

    fn view<'a>(shape: &'a [usize], offset: usize, buf_len: usize) -> ViewSpec<'a> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    fn out_shape(c: &Case) -> Vec<usize> {
        conv2d_out_shape(&c.x, &c.w, &c.p).unwrap()
    }

    fn weight_plan(c: &Case, with_db: bool, grad_extra: usize) -> ConvBackwardWeightPlan {
        let xn: usize = c.x.iter().product();
        let os = out_shape(c);
        let gn: usize = os.iter().product();
        let wn: usize = c.w.iter().product();
        let cout = c.w[0];
        let grad_len = 3 + wn + grad_extra + cout + 2;
        plan_conv2d_backward_weight_device(
            view(&c.x, 0, xn),
            view(&os, 0, gn),
            &c.p,
            grad_len,
            (3, with_db.then_some(3 + wn + grad_extra)),
        )
        .unwrap()
    }

    /// dW・db の dispatch 列（NT の GEMM → N 軸縮約、転置 im2col → 行方向縮約）が、Tape の合成
    /// （`reduce_axes_to_target_f64`・`bias_grad_rows_f64`）とホスト模型上で bit 一致する（NaN はクラス一致）。
    #[test]
    fn weight_plan_matches_tape_composition_on_host_model() {
        for special_values in [false, true] {
            for c in cases() {
                for with_db in [false, true] {
                    let plan = weight_plan(&c, with_db, 2);
                    let xn: usize = c.x.iter().product();
                    let os = out_shape(&c);
                    let gn: usize = os.iter().product();
                    let x = vals(xn, special_values, 1);
                    let gv = vals(gn, special_values, 2);
                    let col = im2col_model::im2col_model(&x, &plan.col_dims).unwrap();
                    assert_eq!(col.len(), plan.col_numel);

                    // Tape: (n, g) ごとに g4 @ colᵀ（k = P 昇順の mul_add）→ N 軸の f64 縮約。
                    let mut full = vec![0.0f32; plan.dw_full_numel];
                    for n in 0..plan.n_batch {
                        for g in 0..plan.groups {
                            let ng = n * plan.groups + g;
                            for co_g in 0..plan.cout_g {
                                for kk in 0..plan.k_g {
                                    let mut acc = 0.0f32;
                                    for pp in 0..plan.p {
                                        let gvv = gv[(n * plan.cout + g * plan.cout_g + co_g)
                                            * plan.p
                                            + pp];
                                        let cv = col[(ng * plan.k_g + kk) * plan.p + pp];
                                        acc = gvv.mul_add(cv, acc);
                                    }
                                    full[(ng * plan.cout_g + co_g) * plan.k_g + kk] = acc;
                                }
                            }
                        }
                    }
                    let tape_dw = reduce_axes_to_target_f64(
                        &full,
                        &[plan.n_batch, plan.groups, plan.cout_g, plan.k_g],
                        &[plan.groups, plan.cout_g, plan.k_g],
                    )
                    .unwrap();

                    let sentinel = f32::from_bits(0xdead_beef);
                    let mut grad = vec![sentinel; 3 + plan.w_numel + 2 + plan.cout + 2];
                    let mut got_full = vec![sentinel; plan.dw_full_numel];
                    for i in 0..plan.dw_call_count() {
                        gemm_model(&gv, &col, &plan.dw_call(i), &mut got_full);
                    }
                    reduce_model(&got_full, &plan.dw_reduce(), &mut grad);
                    for (e, t) in tape_dw.iter().enumerate() {
                        assert!(
                            same(grad[plan.dw_offset + e], *t),
                            "dW 要素 {e}: {:?} vs {t:?}",
                            grad[plan.dw_offset + e]
                        );
                    }
                    // dW の外（先頭 3 要素）は触れない。
                    assert!(grad[..3].iter().all(|v| v.to_bits() == sentinel.to_bits()));

                    if with_db {
                        let td = plan.transpose_dims.unwrap();
                        let rows = im2col_model::im2col_model(&gv, &td).unwrap();
                        // 転置器は permute([0,2,3,1]) と同一配置。
                        for n in 0..plan.n_batch {
                            for pp in 0..plan.p {
                                for co in 0..plan.cout {
                                    let r = rows[(n * plan.p + pp) * plan.cout + co];
                                    let s = gv[(n * plan.cout + co) * plan.p + pp];
                                    assert_eq!(r.to_bits(), s.to_bits());
                                }
                            }
                        }
                        let tape_db =
                            bias_grad_rows_f64(&rows, plan.n_batch * plan.p, plan.cout).unwrap();
                        let red = plan.db_reduce().unwrap();
                        reduce_model(&rows, &red, &mut grad);
                        for (e, t) in tape_db.iter().enumerate() {
                            assert!(
                                same(grad[red.out_offset + e], *t),
                                "db 要素 {e}: {:?} vs {t:?}",
                                grad[red.out_offset + e]
                            );
                        }
                    } else {
                        assert!(plan.db_reduce().is_none());
                    }
                }
            }
        }
    }

    /// 全 call の範囲が col・g・スクラッチに収まり、dW 用スクラッチをちょうど 1 回ずつ覆う。
    #[test]
    fn weight_calls_stay_in_bounds_and_cover_scratch_exactly() {
        for c in cases() {
            let plan = weight_plan(&c, true, 0);
            let gn: usize = out_shape(&c).iter().product();
            let mut covered = vec![0u8; plan.dw_full_numel];
            for i in 0..plan.dw_call_count() {
                let call = plan.dw_call(i);
                assert!(call.a_offset + required_span(&call.a_layout).unwrap() <= gn);
                assert!(call.b_offset + required_span(&call.b_layout).unwrap() <= plan.col_numel);
                for slot in covered.iter_mut().skip(call.c_offset).take(call.m * call.n) {
                    *slot += 1;
                }
            }
            assert!(
                covered.iter().all(|&n| n == 1),
                "dW スクラッチが重複または欠落"
            );
            let dw = plan.dw_reduce();
            assert!(dw.g_offset + required_span(&dw.layout).unwrap() <= plan.dw_full_numel);
            assert_eq!(dw.layout.rows * dw.layout.cols, plan.dw_full_numel);
            let db = plan.db_reduce().unwrap();
            assert!(db.g_offset + required_span(&db.layout).unwrap() <= plan.rows_numel);
            assert_eq!(db.layout.rows * db.layout.cols, plan.rows_numel);
        }
    }

    /// バッチ版の offset 写像（`base + n * *_sn + g * *_sg`）が、全 `(n, g)` で GEMM ごとの `*_call(i)` と一致する
    /// （GPU の検証ではなく写像の検証）。
    fn assert_batch_matches(
        b: &StridedBatchedGemmCall,
        calls: impl Iterator<Item = StridedGemmCall>,
        groups: usize,
    ) {
        let bs = b.batch;
        assert_eq!(bs.groups, groups);
        let mut count = 0;
        for (i, c) in calls.enumerate() {
            let (n, g) = (i / groups, i % groups);
            assert_eq!(c.a_offset, b.a_offset + n * bs.a_sn + g * bs.a_sg, "a {i}");
            assert_eq!(c.b_offset, b.b_offset + n * bs.b_sn + g * bs.b_sg, "b {i}");
            assert_eq!(c.c_offset, b.c_offset + n * bs.c_sn + g * bs.c_sg, "c {i}");
            assert_eq!((c.a_layout, c.b_layout), (b.a_layout, b.b_layout));
            assert_eq!((c.m, c.n, c.k), (b.m, b.n, b.k));
            count += 1;
        }
        assert_eq!(count, bs.count_n * bs.groups);
    }

    #[test]
    fn batch_mapping_matches_per_call_mapping() {
        for c in cases() {
            let plan = weight_plan(&c, false, 0);
            let b = plan.dw_batch().unwrap();
            assert_batch_matches(
                &b,
                (0..plan.dw_call_count()).map(|i| plan.dw_call(i)),
                plan.groups,
            );
            let os = out_shape(&c);
            let gn: usize = os.iter().product();
            let wn: usize = c.w.iter().product();
            for (w_off, g_off) in [(0, 0), (3, 5)] {
                let plan = plan_conv2d_backward_input_device(
                    view(&c.w, w_off, w_off + wn + 1),
                    view(&os, g_off, g_off + gn + 2),
                    &c.x,
                    &c.p,
                )
                .unwrap();
                let b = plan.batch().unwrap();
                assert_batch_matches(
                    &b,
                    (0..plan.call_count()).map(|i| plan.call(i)),
                    plan.groups,
                );
            }
        }
    }

    #[test]
    fn batch_is_none_when_strides_exceed_u32() {
        let c = &cases()[0];
        let mut plan = weight_plan(c, false, 0);
        assert!(plan.dw_batch().is_some());
        plan.p = u32::MAX as usize;
        assert!(plan.dw_batch().is_none());
    }

    /// dX の dispatch 列（TN の GEMM → col2im の soft-f64 逐次和）が、Tape の合成
    /// （contiguous 化した `w_matᵀ` の NN → col2im）とホスト模型上で bit 一致する。weight・g の offset は非整列。
    #[test]
    fn input_plan_matches_tape_composition_on_host_model() {
        for special_values in [false, true] {
            for c in cases() {
                for (w_off, g_off) in [(0, 0), (3, 5)] {
                    let os = out_shape(&c);
                    let gn: usize = os.iter().product();
                    let wn: usize = c.w.iter().product();
                    let plan = plan_conv2d_backward_input_device(
                        view(&c.w, w_off, w_off + wn + 1),
                        view(&os, g_off, g_off + gn + 2),
                        &c.x,
                        &c.p,
                    )
                    .unwrap();
                    let w_buf = vals(w_off + wn + 1, special_values, 4);
                    let g_buf = vals(g_off + gn + 2, special_values, 5);

                    // Tape: (n, g) ごとに w_matᵀ[K_g, Cout_g] @ g4[Cout_g, P]（k = Cout_g 昇順の mul_add）。
                    let mut tape_col = vec![0.0f32; plan.col_numel];
                    for n in 0..plan.n_batch {
                        for g in 0..plan.groups {
                            let ng = n * plan.groups + g;
                            for kk in 0..plan.k_g {
                                for pp in 0..plan.p {
                                    let mut acc = 0.0f32;
                                    for co_g in 0..plan.cout_g {
                                        let wv =
                                            w_buf[w_off + (g * plan.cout_g + co_g) * plan.k_g + kk];
                                        let gvv = g_buf[g_off
                                            + (n * plan.cout + g * plan.cout_g + co_g) * plan.p
                                            + pp];
                                        acc = wv.mul_add(gvv, acc);
                                    }
                                    tape_col[(ng * plan.k_g + kk) * plan.p + pp] = acc;
                                }
                            }
                        }
                    }
                    let tape_dx = im2col_model::col2im_soft_f64(&tape_col, &plan.dims).unwrap();

                    let mut got_col = vec![f32::from_bits(0xdead_beef); plan.col_numel];
                    let mut covered = vec![0u8; plan.col_numel];
                    for i in 0..plan.call_count() {
                        let call = plan.call(i);
                        assert!(
                            call.a_offset + required_span(&call.a_layout).unwrap() <= w_off + wn
                        );
                        assert!(
                            call.b_offset + required_span(&call.b_layout).unwrap() <= g_off + gn
                        );
                        gemm_model(&w_buf, &g_buf, &call, &mut got_col);
                        for slot in covered.iter_mut().skip(call.c_offset).take(call.m * call.n) {
                            *slot += 1;
                        }
                    }
                    assert!(covered.iter().all(|&n| n == 1), "d_col が重複または欠落");
                    let got_dx = im2col_model::col2im_soft_f64(&got_col, &plan.dims).unwrap();
                    assert_eq!(got_dx.len(), plan.in_numel);
                    for (e, (g, t)) in got_dx.iter().zip(&tape_dx).enumerate() {
                        assert!(same(*g, *t), "dX 要素 {e}: {g:?} vs {t:?}");
                    }
                }
            }
        }
    }

    /// 相殺列（`[2^48, 2^24, 1, -2^48, -2^24]` 型）でも縮約模型が f64 逐次和と一致する。
    #[test]
    fn reduce_model_matches_f64_sequential_on_cancelling_columns() {
        let col = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let r = ReduceCall {
            g_offset: 0,
            layout: MatrixLayout {
                rows: 5,
                cols: 1,
                ld: 1,
                transposed: false,
            },
            out_offset: 0,
        };
        let mut out = [f32::NAN];
        reduce_model(&col, &r, &mut out);
        let want = bias_grad_rows_f64(&col, 5, 1).unwrap()[0];
        assert!(same(out[0], want), "{} vs {want}", out[0]);
        // m == 1 は直接コピー（-0.0 を保つ）。
        let r1 = ReduceCall {
            layout: MatrixLayout {
                rows: 1,
                ..r.layout
            },
            ..r
        };
        let mut o1 = [f32::NAN];
        reduce_model(&[-0.0], &r1, &mut o1);
        assert_eq!(o1[0].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn weight_plan_rejects_bad_inputs_before_any_dispatch() {
        let c = &cases()[0];
        let xn: usize = c.x.iter().product();
        let os = out_shape(c);
        let gn: usize = os.iter().product();
        let wn: usize = c.w.iter().product();
        let cout = c.w[0];
        let plan =
            |x: ViewSpec<'_>, g: ViewSpec<'_>, grad_len: usize, offs: (usize, Option<usize>)| {
                plan_conv2d_backward_weight_device(x, g, &c.p, grad_len, offs)
            };
        let (xv, gv) = (view(&c.x, 0, xn), view(&os, 0, gn));
        assert!(plan(xv, gv, wn + cout, (0, Some(wn))).is_ok());
        // grad の範囲外・overflow・重なり。
        assert!(plan(xv, gv, wn + cout - 1, (0, Some(wn))).is_err());
        assert!(plan(xv, gv, wn + cout, (usize::MAX, None)).is_err());
        assert!(plan(xv, gv, wn + cout, (0, Some(usize::MAX))).is_err());
        assert!(plan(xv, gv, 2 * wn, (0, Some(wn - 1))).is_err());
        // view の offset ≠ 0・論理長不一致は Unsupported。
        assert!(matches!(
            plan(view(&c.x, 1, xn + 1), gv, wn + cout, (0, Some(wn))),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan(xv, view(&os, 0, gn + 1), wn + cout, (0, Some(wn))),
            Err(BackendError::Unsupported(_))
        ));
        // g の shape 不一致。
        let bad = [os[0], os[1] + 1, os[2], os[3]];
        let bn: usize = bad.iter().product();
        assert!(plan(xv, view(&bad, 0, bn), wn + cout, (0, Some(wn))).is_err());
        // 空バッチは Unsupported（`Ok` で古い勾配を残さない）。
        let x0 = [0, c.x[1], c.x[2], c.x[3]];
        let o0 = [0, os[1], os[2], os[3]];
        assert!(matches!(
            plan(view(&x0, 0, 0), view(&o0, 0, 0), wn + cout, (0, Some(wn))),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn input_plan_rejects_bad_inputs_and_handles_empty_input() {
        let c = &cases()[0];
        let os = out_shape(c);
        let gn: usize = os.iter().product();
        let wn: usize = c.w.iter().product();
        let plan = |w: ViewSpec<'_>, g: ViewSpec<'_>, x: &[usize]| {
            plan_conv2d_backward_input_device(w, g, x, &c.p)
        };
        assert!(plan(view(&c.w, 0, wn), view(&os, 0, gn), &c.x).is_ok());
        // 範囲外・overflow。
        assert!(plan(view(&c.w, 1, wn), view(&os, 0, gn), &c.x).is_err());
        assert!(plan(view(&c.w, usize::MAX, wn), view(&os, 0, gn), &c.x).is_err());
        assert!(plan(view(&c.w, 0, wn), view(&os, 1, gn), &c.x).is_err());
        // weight kernel 不一致・input_shape の rank 違反。
        assert!(plan(view(&[6, 4, 2, 2], 0, wn), view(&os, 0, gn), &c.x).is_err());
        assert!(plan(view(&c.w, 0, wn), view(&os, 0, gn), &[1, 1, 1]).is_err());
        // 空バッチは確保だけで済む計画。
        let x0 = [0, c.x[1], c.x[2], c.x[3]];
        let o0 = [0, os[1], os[2], os[3]];
        let p0 = plan(view(&c.w, 0, wn), view(&o0, 0, 0), &x0).unwrap();
        assert_eq!((p0.in_numel, p0.call_count()), (0, 0));
    }
}
#[cfg(test)]
mod simdgroup_tests {
    use super::*;
    use crate::conv_forward_model::test_inputs::{cancel, unit};
    use fandhe_ai_tensor_core::conv2d_out_shape;

    const GATE: ConvSimdgroupGate = ConvSimdgroupGate {
        apple7: true,
        enabled: true,
    };
    const SENTINEL: u32 = 0x7FC0_DEAD;

    fn plan(
        x: [usize; 4],
        w: [usize; 4],
        p: &Conv2dParams,
        w_off: usize,
        g_off: usize,
    ) -> ConvBackwardInputPlan {
        let gs = conv2d_out_shape(&x, &w, p).unwrap();
        let wn: usize = w.iter().product();
        let gn: usize = gs.iter().product();
        plan_conv2d_backward_input_device(
            ViewSpec {
                shape: &w,
                offset: w_off,
                buf_len: w_off + wn,
            },
            ViewSpec {
                shape: &gs,
                offset: g_off,
                buf_len: g_off + gn,
            },
            &x,
            p,
        )
        .unwrap()
    }

    #[test]
    fn c3_shapes_take_the_unified_gemm_route() {
        for (n, col_ld) in [(64usize, 8640usize), (53, 7160)] {
            for k in [3usize, 5, 7] {
                let p = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
                let pl = plan([n, 64, 1, 135], [128, 64, 1, k], &p, 0, 0);
                let sg = pl.simdgroup(GATE).expect("C3 は適格");
                let c = sg.gemm;
                assert_eq!((c.m, c.n, c.k), (64 * k, col_ld, 128));
                assert!(c.a_layout.transposed && !c.b_layout.transposed);
                assert_eq!((c.a_layout.ld, c.b_layout.ld), (64 * k, col_ld));
                assert_eq!(sg.dims.numel as usize, n * 64 * 135);
            }
        }
    }

    #[test]
    fn each_failed_condition_returns_none() {
        let p = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let ok = || plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, 0);
        assert!(ok().simdgroup(GATE).is_some());
        for gate in [
            ConvSimdgroupGate {
                apple7: false,
                ..GATE
            },
            ConvSimdgroupGate {
                enabled: false,
                ..GATE
            },
        ] {
            assert!(ok().simdgroup(gate).is_none());
        }
        // weight の offset が 4 の倍数でない（g の offset は MT-3 の要素 offset なので制約しない）。
        assert!(
            plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 1, 0)
                .simdgroup(GATE)
                .is_none()
        );
        assert!(
            plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, 3)
                .simdgroup(GATE)
                .is_some()
        );
        // Cout・K_g が 8 の倍数でない。
        assert!(
            plan([2, 8, 1, 9], [12, 8, 1, 3], &p, 0, 0)
                .simdgroup(GATE)
                .is_none()
        );
        assert!(
            plan([2, 3, 1, 9], [16, 3, 1, 3], &p, 0, 0)
                .simdgroup(GATE)
                .is_none()
        );
        // groups != 1。
        let p2 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 2).unwrap();
        assert!(
            plan([2, 16, 1, 9], [16, 8, 1, 3], &p2, 0, 0)
                .simdgroup(GATE)
                .is_none()
        );
        // 空入力。
        let mut empty = ok();
        empty.in_numel = 0;
        assert!(empty.simdgroup(GATE).is_none());
    }

    /// `kmajor_index_fits_i32`／`ConvSimdgroupGeometry::new` の失敗と、`dims` と幾何の食い違いは `plan.simdgroup` でも `None`。
    #[test]
    fn plan_returns_none_for_unfit_shapes_and_mismatched_dims() {
        let p =
            Conv2dParams::new([1, 3], [1, 1], [0, 1_000_000_000], [1, 1_000_000_000], 1).unwrap();
        assert!(
            plan([1, 8, 1, 10], [8, 8, 1, 3], &p, 0, 0)
                .simdgroup(GATE)
                .is_none()
        );
        let p = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let ok = plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, 0);
        assert!(ok.simdgroup(GATE).is_some());
        let mut grid = ok.clone();
        grid.cout = 8 * 65_536;
        assert!(grid.simdgroup(GATE).is_none());
        let mut overflow = ok.clone();
        overflow.p = usize::MAX / 2;
        assert!(overflow.simdgroup(GATE).is_none());
        let mut bad = ok.clone();
        bad.dims.n_batch += 1;
        assert!(bad.simdgroup(GATE).is_none());
        let mut bad = ok;
        bad.dims.p += 1;
        assert!(bad.simdgroup(GATE).is_none());
    }

    /// `conv_nchw_to_cols_f32` のホスト模型（grid = (max(p, pad), cout, n_batch + 1)）。
    fn nchw_to_cols_model(g: &[f32], sg: &ConvBwdInputSimdgroupPlan) -> Vec<f32> {
        let geo = sg.geometry;
        let mut cols = vec![f32::from_bits(SENTINEL); geo.cout_cols_numel()];
        let x_extent = geo.p.max(geo.pad_cols());
        for z in 0..=geo.n_batch {
            for y in 0..geo.cout {
                for x in 0..x_extent {
                    let row = y * geo.col_ld;
                    if z < geo.n_batch {
                        if x < geo.p {
                            cols[row + z * geo.p + x] =
                                g[sg.g_offset + (z * geo.cout + y) * geo.p + x];
                        }
                    } else if x < geo.pad_cols() {
                        cols[row + geo.valid_cols + x] = 0.0;
                    }
                }
            }
        }
        cols
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    /// `col2im_body<_, true>` のホスト逐語模型（`col_idx = (g*k_g + k_idx)*col_ld + col_j`・`col_j >= col_ld` は読まない）。
    fn kmajor_col2im_model(d_col: &[f32], dims: &Im2colDims, col_ld: usize) -> Vec<f32> {
        use crate::soft_f64::{add_f64_bits, narrow_f64_bits, widen_f32_bits};
        let u = |v: u32| v as usize;
        let (w_in, h_in, cin) = (u(dims.w_in), u(dims.h_in), u(dims.cin));
        let mut out = vec![0.0f32; u(dims.numel)];
        for (gid, slot) in out.iter_mut().enumerate() {
            let mut rem = gid;
            let w = rem % w_in;
            rem /= w_in;
            let h = rem % h_in;
            rem /= h_in;
            let c = rem % cin;
            let n = rem / cin;
            let (g, c_g) = (c / u(dims.cin_g), c % u(dims.cin_g));
            let mut acc = widen_f32_bits(0.0f32.to_bits());
            for kh_ in 0..u(dims.kh) {
                let num_h = h as i64 + dims.ph as i64 - (kh_ * u(dims.dh)) as i64;
                if num_h < 0 || num_h % dims.sh as i64 != 0 {
                    continue;
                }
                let oh = (num_h / dims.sh as i64) as usize;
                if oh >= u(dims.h_out) {
                    continue;
                }
                for kw_ in 0..u(dims.kw) {
                    let num_w = w as i64 + dims.pw as i64 - (kw_ * u(dims.dw)) as i64;
                    if num_w < 0 || num_w % dims.sw as i64 != 0 {
                        continue;
                    }
                    let ow = (num_w / dims.sw as i64) as usize;
                    if ow >= u(dims.w_out) {
                        continue;
                    }
                    let k_idx = (c_g * u(dims.kh) + kh_) * u(dims.kw) + kw_;
                    let p_idx = oh * u(dims.w_out) + ow;
                    let col_j = n * u(dims.p) + p_idx;
                    if col_j >= col_ld {
                        continue;
                    }
                    let col_idx = (g * u(dims.k_g) + k_idx) * col_ld + col_j;
                    acc = add_f64_bits(acc, widen_f32_bits(d_col[col_idx].to_bits()));
                }
            }
            *slot = f32::from_bits(narrow_f64_bits(acc));
        }
        out
    }

    /// dX の GEMM（`reverse` なら co 逆順の陰性対照）。`d_col[k, j] = sum_co w[co, k] * cols[co, j]`。
    fn dx_gemm_model(
        pl: &ConvBackwardInputPlan,
        w: &[f32],
        w_off: usize,
        cols: &[f32],
        col_ld: usize,
        reverse: bool,
    ) -> Vec<f32> {
        let mut d_col = vec![0.0f32; pl.k_g * col_ld];
        for k in 0..pl.k_g {
            for j in 0..col_ld {
                let mut acc = 0.0f32;
                let mut step = |co: usize| {
                    acc = w[w_off + co * pl.k_g + k].mul_add(cols[co * col_ld + j], acc);
                };
                if reverse {
                    (0..pl.cout).rev().for_each(&mut step);
                } else {
                    (0..pl.cout).for_each(&mut step);
                }
                d_col[k * col_ld + j] = acc;
            }
        }
        d_col
    }

    /// 3 段の dX（g の並べ替え → co 昇順 GEMM → k-major col2im）を、標準配置の参照
    /// （co 昇順 `mul_add` → `col2im_soft_f64`）と bit 比較する。
    #[test]
    fn host_model_matches_reference_and_covers_everything() {
        let p13 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let p33 = Conv2dParams::new([3, 3], [2, 1], [1, 1], [1, 1], 1).unwrap();
        let cases = [
            ([3usize, 8, 1, 10], [16usize, 8, 1, 3], &p13, 4usize, 3usize),
            ([5, 8, 5, 6], [8, 8, 3, 3], &p33, 0, 0),
        ];
        for (ci, (x, w, p, w_off, g_off)) in cases.into_iter().enumerate() {
            let pl = plan(x, w, p, w_off, g_off);
            let sg = pl.simdgroup(GATE).unwrap();
            let geo = sg.geometry;
            let gn: usize = pl.n_batch * pl.cout * pl.p;
            let wl = w_off + pl.cout * pl.k_g;
            for special in [false, true] {
                let mut gv = cancel(g_off + gn, ci as u64);
                let mut wv = unit(wl, 5 + ci as u64);
                if special {
                    gv[g_off + 1] = f32::NAN;
                    gv[g_off + 7] = -0.0;
                    wv[w_off + 2] = f32::INFINITY;
                }
                let cols = nchw_to_cols_model(&gv, &sg);
                assert!(cols.iter().all(|v| v.to_bits() != SENTINEL), "case {ci}");
                let d_col_km = dx_gemm_model(&pl, &wv, w_off, &cols, geo.col_ld, false);
                let got = kmajor_col2im_model(&d_col_km, &sg.dims, geo.col_ld);
                // 標準配置の参照。
                let mut d_col_std = vec![0.0f32; pl.col_numel];
                for n in 0..pl.n_batch {
                    for k in 0..pl.k_g {
                        for pp in 0..pl.p {
                            let mut acc = 0.0f32;
                            for co in 0..pl.cout {
                                acc = wv[w_off + co * pl.k_g + k]
                                    .mul_add(gv[g_off + (n * pl.cout + co) * pl.p + pp], acc);
                            }
                            d_col_std[(n * pl.k_g + k) * pl.p + pp] = acc;
                        }
                    }
                }
                let want = im2col_model::col2im_soft_f64(&d_col_std, &pl.dims).unwrap();
                assert!(same(&got, &want), "case {ci} special={special}");
            }
        }
    }

    /// 陰性対照: co 逆順の GEMM は co 昇順と bit が異なる（入力が結合順の違いを検出できる）。
    #[test]
    fn negative_control_reversed_co_order_differs_in_bits() {
        let p13 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let pl = plan([3, 8, 1, 10], [16, 8, 1, 3], &p13, 0, 0);
        let sg = pl.simdgroup(GATE).unwrap();
        let geo = sg.geometry;
        let gv = cancel(pl.n_batch * pl.cout * pl.p, 1);
        let wv = cancel(pl.cout * pl.k_g, 2);
        let cols = nchw_to_cols_model(&gv, &sg);
        let fwd = dx_gemm_model(&pl, &wv, 0, &cols, geo.col_ld, false);
        let rev = dx_gemm_model(&pl, &wv, 0, &cols, geo.col_ld, true);
        let differ = fwd
            .iter()
            .zip(&rev)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(differ * 4 > fwd.len(), "differ={differ}/{}", fwd.len());
    }
}
