//! 常駐チェーンの MultiheadAttention forward（`BackendOps::multihead_attention_forward_device_tracked`
//! の Metal 実装。イシュー #4518・親 #4488）が積む dispatch 列を、GPU に触れずに決める純関数モデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::multihead_attention_forward_device_impl`（macOS 限定）が、最初の確保・
//! encode より前に [`plan_mha_forward_device`] を呼んで全検査（A03・A04）を済ませ、返った
//! [`MhaForwardPlan`] の `proj_call`／`qk_call`／`av_call` を `gemm.rs::
//! encode_strided_bias_act_prepared_with_c_offset` へ順に渡す。`conv_forward_model`・
//! `max_pool_device_model` と同じ設計判断で `objc2` 系 FFI に触れないため `cfg(target_os)` を付けず、
//! offset・layout の写像と範囲検査を Linux（CI）で検証できる。
//!
//! # 構成（承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-11・MT-16・MT-18）
//! 数値の基準は Tape 経路 `autodiff::nn::attention::MultiheadAttentionVars::forward`
//! （`project` → `split_heads` → `sdpa_compose` → head 結合 → `project`）。
//! 1. q・k・v 射影: `[B*L, E] @ [E, E]` の NN GEMM。bias は GEMM の epilogue（`v += bias[col]`）。
//!    Tape の `matmul` → `add` と同じ単一の f32 加算で、`gemm.metal` 冒頭の数値契約が非融合との
//!    bit 一致を明記している
//! 2. q へスカラー `1/sqrt(Dh)` を乗算（`shaders/mha.metal::mha_scale_f32`。要素ごとの演算なので
//!    head 分割と可換）
//! 3. head 分割はコピーしない（MT-18 の (ii)）。`(b, h)` ごとの GEMM が、`[B, L, E]` のバッファを
//!    要素 offset `b*L*E + h*Dh`・`ld = E` の strided view として直接読む。`kᵀ` は同じ view を
//!    `transposed = true` で読む
//! 4. scores = q_scaled @ kᵀ（`(b, h)` ごと。出力は `[B*H, L, L]` の連続領域）
//! 5. 最終軸 softmax（既存カーネルを流用。MT-11）
//! 6. attn = weights @ v（`(b, h)` ごと。出力は `[B*H, L, Dh]`）
//! 7. head 結合 `[B, H, L, Dh]` → `[B, L, H, Dh]`（`shaders/mha.metal::mha_permute_0213_f32`。
//!    GEMM の C には ld が無く strided GEMM では表せないため新設。MT-18 の (i)）
//! 8. out 射影（1 と同じ）
//!
//! # bit 一致の静的な根拠（実機は未検証）
//! `gemm_tiled_bias_act` は転置フラグと `lda`／`ldb` で添字を変えるだけで、k の累積は TILE 順の
//! `acc = fma(tile_a, tile_b, acc)`。範囲外のタイル要素は両オペランドとも 0 で、`acc` は +0 から
//! 始まるので結果に効かない。したがって strided view の読みは、Tape の `normalize_batched_operand`
//! （ホストでの contiguous 化）後の NN と各出力要素で同じ積和列になる（単体テストのホスト模型
//! `tiled_gemm_model`（テスト専用）が突き合わせる）。これは写像の検証であり GPU の挙動の検証ではない。
//!
//! # 範囲
//! 新規 `unsafe` は持たない。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

use crate::conv_forward_model::{StridedGemmCall, ViewSpec};
use crate::layout::MatrixLayout;

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

/// [`plan_mha_forward_device`] の結果。検査はすべて済んでいる。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MhaForwardPlan {
    pub(crate) b: usize,
    pub(crate) l: usize,
    pub(crate) e: usize,
    pub(crate) h: usize,
    pub(crate) dh: usize,
    /// `B * L`（射影 GEMM の `m`）。
    pub(crate) bl: usize,
    /// `B * L * E`（入力・出力・各射影の要素数）。
    pub(crate) io_numel: usize,
    /// `B * H * L * L`（scores・weights の要素数）。
    pub(crate) scores_numel: usize,
    /// `1 / sqrt(Dh)` の f32 ビット列（`mha_scale_f32` の u32 引数）。
    pub(crate) scale_bits: u32,
    pub(crate) has_bias: bool,
    /// q・k・v・out の weight の要素 offset（`[E, E]`）。
    pub(crate) w_offsets: [usize; 4],
    /// q・k・v・out の bias の要素 offset（`[E]`）。
    pub(crate) b_offsets: [Option<usize>; 4],
}

/// Tape と同じ `scale = 1.0f32 / (dh as f32).sqrt()`。
pub fn scale_for(dh: usize) -> f32 {
    1.0f32 / (dh as f32).sqrt()
}

/// 検査と dispatch 計画の導出（最初の確保・encode より前に呼ぶ。A03・A04）。
///
/// 検査の順序と型は CUDA 実装（`backend-cuda::ops::multihead_attention_forward_device_core`）・CPU 部品
/// と揃える: rank → `E`・`H` → bias の all-or-none → 要素数の積 → weight・bias の shape → view 範囲
/// → 空形状（`Unsupported`。確保版へ任せる契約）→ カーネル引数の上限。
///
/// - `input_len`: 入力 `DeviceBuffer` の論理長（`B*L*E` と一致すること）
/// - `weights`・`biases`: q・k・v・out の順
pub fn plan_mha_forward_device(
    input_shape: &[usize],
    input_len: usize,
    weights: [ViewSpec<'_>; 4],
    biases: [Option<ViewSpec<'_>>; 4],
    num_heads: usize,
) -> Result<MhaForwardPlan, BackendError> {
    const NAME: &str = "multihead_attention_forward_device_tracked";
    if input_shape.len() != 3 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 3,
            actual: input_shape.len(),
        }));
    }
    let (b, l, e) = (input_shape[0], input_shape[1], input_shape[2]);
    let h = num_heads;
    if h == 0 || e == 0 || !e.is_multiple_of(h) {
        return Err(invalid(format!(
            "{NAME}: embed_dim {e} must be a positive multiple of num_heads {h}"
        )));
    }
    let any_bias = biases.iter().any(Option::is_some);
    let all_bias = biases.iter().all(Option::is_some);
    if any_bias != all_bias {
        return Err(invalid(format!(
            "{NAME}: biases must be all present or all absent"
        )));
    }
    let bl = b.checked_mul(l).ok_or_else(overflow)?;
    let io_numel = bl.checked_mul(e).ok_or_else(overflow)?;
    let scores_numel = b
        .checked_mul(h)
        .and_then(|x| x.checked_mul(l))
        .and_then(|x| x.checked_mul(l))
        .ok_or_else(overflow)?;
    if input_len != io_numel {
        return Err(invalid(format!(
            "{NAME}: input buffer length {input_len} != numel(input) {io_numel}"
        )));
    }
    let want = |got: &[usize], rhs: &[usize]| {
        BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: got.to_vec(),
            rhs: rhs.to_vec(),
        })
    };
    // weight 1 枚の要素数 E*E。巨大 E で乗算が溢れても panic せず型付きエラーで返す。
    let ee = e.checked_mul(e).ok_or_else(overflow)?;
    let mut w_offsets = [0usize; 4];
    let mut b_offsets = [None; 4];
    for (i, w) in weights.iter().enumerate() {
        if w.shape != [e, e] {
            return Err(want(w.shape, &[e, e]));
        }
        let end = w
            .offset
            .checked_add(ee)
            .ok_or_else(|| invalid(format!("{NAME}: weight view range overflows")))?;
        if end > w.buf_len {
            return Err(invalid(format!(
                "{NAME}: weight view range [{}, {end}) exceeds backing buffer length {}",
                w.offset, w.buf_len
            )));
        }
        w_offsets[i] = w.offset;
        if let Some(bv) = biases[i] {
            if bv.shape != [e] {
                return Err(want(bv.shape, &[e]));
            }
            let end = bv
                .offset
                .checked_add(e)
                .ok_or_else(|| invalid(format!("{NAME}: bias view range overflows")))?;
            if end > bv.buf_len {
                return Err(invalid(format!(
                    "{NAME}: bias view range [{}, {end}) exceeds backing buffer length {}",
                    bv.offset, bv.buf_len
                )));
            }
            b_offsets[i] = Some(bv.offset);
        }
    }
    if io_numel == 0 {
        return Err(BackendError::Unsupported(format!(
            "{NAME}: empty/degenerate shape is left to the allocating path"
        )));
    }
    // GEMM の m・n・k・ld は u32、softmax の rows・hidden・numel と各カーネルの `uint numel` は i32 に
    // 収まること（`validate_strided_dims_impl`・`validate_row_kernel_launch` の二重防御の前に確定）。
    for (what, v) in [("B*L", bl), ("E", e), ("L", l)] {
        if u32::try_from(v).is_err() {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: {what}={v} exceeds the u32 kernel argument limit"
            )));
        }
    }
    for (what, v) in [("B*L*E", io_numel), ("B*H*L*L", scores_numel)] {
        if v > i32::MAX as usize {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: {what}={v} exceeds the i32 kernel argument limit"
            )));
        }
    }
    let dh = e / h;
    Ok(MhaForwardPlan {
        b,
        l,
        e,
        h,
        dh,
        bl,
        io_numel,
        scores_numel,
        scale_bits: scale_for(dh).to_bits(),
        has_bias: any_bias,
        w_offsets,
        b_offsets,
    })
}

impl MhaForwardPlan {
    /// `(b, h)` 番号 `i` の範囲検査。計画由来の `h >= 1`・`b*h*L*L` 検査済みを前提に、
    /// 外部から渡る `i` だけが未検証のため、ゼロ除算・添字溢れを型付きエラーで閉じる。
    fn check_pair(&self, i: usize) -> Result<(), BackendError> {
        if self.h == 0 || i >= self.head_pairs() {
            return Err(invalid(format!(
                "multihead_attention_forward_device_tracked: head 組番号 {i} は範囲外（0..{}）",
                self.head_pairs()
            )));
        }
        Ok(())
    }

    /// `(b, h)` の組の数（QKᵀ・AV の GEMM 回数）。
    pub fn head_pairs(&self) -> usize {
        self.b * self.h
    }

    /// 射影 `p`（0 = q・1 = k・2 = v・3 = out）の GEMM 引数。A は `[B*L, E]` の連続バッファ全体
    /// （offset 0）、B は weight の view、bias は epilogue、C は `[B*L, E]` の連続バッファ全体。
    pub fn proj_call(&self, p: usize) -> Result<StridedGemmCall, BackendError> {
        if p >= self.w_offsets.len() {
            return Err(invalid(format!(
                "multihead_attention_forward_device_tracked: 射影番号 {p} は範囲外（0..4）"
            )));
        }
        Ok(StridedGemmCall {
            a_offset: 0,
            a_layout: MatrixLayout {
                rows: self.bl,
                cols: self.e,
                ld: self.e,
                transposed: false,
            },
            b_offset: self.w_offsets[p],
            b_layout: MatrixLayout {
                rows: self.e,
                cols: self.e,
                ld: self.e,
                transposed: false,
            },
            bias_offset: self.b_offsets[p],
            c_offset: 0,
            m: self.bl,
            n: self.e,
            k: self.e,
        })
    }

    /// `(b, h)` の `i = b * H + h` 番目の QKᵀ の GEMM 引数。A は q_scaled の view（`[L, Dh]`・`ld = E`）、
    /// B は k の同じ view を転置して読む `[Dh, L]`、C は `[B*H, L, L]` の `i` 番目の連続領域。
    pub fn qk_call(&self, i: usize) -> Result<StridedGemmCall, BackendError> {
        self.check_pair(i)?;
        let (bi, hi) = (i / self.h, i % self.h);
        let head_off = bi * self.l * self.e + hi * self.dh;
        Ok(StridedGemmCall {
            a_offset: head_off,
            a_layout: MatrixLayout {
                rows: self.l,
                cols: self.dh,
                ld: self.e,
                transposed: false,
            },
            b_offset: head_off,
            b_layout: MatrixLayout {
                rows: self.dh,
                cols: self.l,
                ld: self.e,
                transposed: true,
            },
            bias_offset: None,
            c_offset: i * self.l * self.l,
            m: self.l,
            n: self.l,
            k: self.dh,
        })
    }

    /// `i = b * H + h` 番目の AV の GEMM 引数。A は weights の `i` 番目の連続領域 `[L, L]`、B は v の
    /// view（`[L, Dh]`・`ld = E`）、C は `[B*H, L, Dh]` の `i` 番目の連続領域。
    pub fn av_call(&self, i: usize) -> Result<StridedGemmCall, BackendError> {
        self.check_pair(i)?;
        let (bi, hi) = (i / self.h, i % self.h);
        Ok(StridedGemmCall {
            a_offset: i * self.l * self.l,
            a_layout: MatrixLayout {
                rows: self.l,
                cols: self.l,
                ld: self.l,
                transposed: false,
            },
            b_offset: bi * self.l * self.e + hi * self.dh,
            b_layout: MatrixLayout {
                rows: self.l,
                cols: self.dh,
                ld: self.e,
                transposed: false,
            },
            bias_offset: None,
            c_offset: i * self.l * self.dh,
            m: self.l,
            n: self.dh,
            k: self.l,
        })
    }
}

/// `shaders/mha.metal::mha_permute_0213_f32` のホスト側逐語モデル。`src` は `[d0, d1, d2, d3]` の
/// 連続バッファで、`[d0, d2, d1, d3]` の連続バッファを返す。出力の線形 index `gid` を下位軸から分解して
/// 入力 index を求める式は MSL と同一。
/// 単体テスト専用（`#[cfg(test)]`）。入力長・次元積を検証しないため、本番経路へ公開しない。
#[cfg(test)]
pub fn permute_0213_model(src: &[f32], d0: usize, d1: usize, d2: usize, d3: usize) -> Vec<f32> {
    let numel = d0 * d1 * d2 * d3;
    let mut dst = vec![0.0f32; numel];
    for (gid, out) in dst.iter_mut().enumerate() {
        let mut i = gid;
        let x3 = i % d3;
        i /= d3;
        let x1 = i % d1;
        i /= d1;
        let x2 = i % d2;
        i /= d2;
        let x0 = i;
        *out = src[((x0 * d1 + x1) * d2 + x2) * d3 + x3];
    }
    dst
}

/// `gemm_tiled_bias_act` の 1 出力要素のホスト模型（k 昇順の `mul_add` 累積。epilogue なし）。
/// strided view の読みと contiguous 化後の読みが同じ積和列になることの単体テストに使う。
/// 単体テスト専用（`#[cfg(test)]`）。スライス長・次元積を検証しないため、本番経路へ公開しない。
#[cfg(test)]
pub fn tiled_gemm_model(
    (a, a_off, al): (&[f32], usize, MatrixLayout),
    (b, b_off, bl): (&[f32], usize, MatrixLayout),
    (m, n, k): (usize, usize, usize),
) -> Vec<f32> {
    let at = |r: usize, c: usize| {
        if al.transposed {
            a[a_off + c * al.ld + r]
        } else {
            a[a_off + r * al.ld + c]
        }
    };
    let bt = |r: usize, c: usize| {
        if bl.transposed {
            b[b_off + c * bl.ld + r]
        } else {
            b[b_off + r * bl.ld + c]
        }
    };
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc = at(r, kk).mul_add(bt(kk, c), acc);
            }
            out[r * n + c] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(shape: &[usize], offset: usize, buf_len: usize) -> ViewSpec<'_> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    /// 決定的な疑似乱数（-0.5..0.5）。特殊値の混入は呼び出し側で上書きする。
    fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn plan_ok(b: usize, l: usize, e: usize, h: usize, bias: bool) -> MhaForwardPlan {
        let ee = [e, e];
        let ev = [e];
        let len = e * e + 5;
        let ws = [
            spec(&ee, 0, len),
            spec(&ee, 1, len),
            spec(&ee, 2, len),
            spec(&ee, 3, len),
        ];
        let bs = if bias {
            [
                Some(spec(&ev, 0, e + 4)),
                Some(spec(&ev, 1, e + 4)),
                Some(spec(&ev, 2, e + 4)),
                Some(spec(&ev, 3, e + 4)),
            ]
        } else {
            [None; 4]
        };
        plan_mha_forward_device(&[b, l, e], b * l * e, ws, bs, h).unwrap()
    }

    #[test]
    fn plan_derives_dims_and_scale() {
        let p = plan_ok(2, 5, 8, 2, true);
        assert_eq!((p.bl, p.io_numel, p.scores_numel, p.dh), (10, 80, 100, 4));
        assert_eq!(p.scale_bits, (1.0f32 / 2.0).to_bits());
        assert_eq!(p.head_pairs(), 4);
        assert_eq!(p.w_offsets, [0, 1, 2, 3]);
        assert_eq!(p.b_offsets, [Some(0), Some(1), Some(2), Some(3)]);
        assert!(
            plan_ok(1, 3, 6, 3, false)
                .b_offsets
                .iter()
                .all(Option::is_none)
        );
    }

    #[test]
    fn plan_rejects_bad_inputs_before_anything_else() {
        let ee = [4usize, 4];
        let ev = [4usize];
        let ws = || {
            [
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
            ]
        };
        let nb = [None; 4];
        // rank
        assert!(matches!(
            plan_mha_forward_device(&[2, 4], 8, ws(), nb, 2),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // E % H・H == 0
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, ws(), nb, 3),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, ws(), nb, 0),
            Err(BackendError::InvalidArgument(_))
        ));
        // bias の all-or-none
        let mixed = [Some(spec(&ev, 0, 4)), None, None, None];
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, ws(), mixed, 2),
            Err(BackendError::InvalidArgument(_))
        ));
        // 入力長の不一致
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 7, ws(), nb, 2),
            Err(BackendError::InvalidArgument(_))
        ));
        // weight の shape
        let bad = [3usize, 4];
        let bad_ws = [
            spec(&bad, 0, 16),
            spec(&ee, 0, 16),
            spec(&ee, 0, 16),
            spec(&ee, 0, 16),
        ];
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, bad_ws, nb, 2),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        // weight view の範囲外
        let oob = [
            spec(&ee, 1, 16),
            spec(&ee, 0, 16),
            spec(&ee, 0, 16),
            spec(&ee, 0, 16),
        ];
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, oob, nb, 2),
            Err(BackendError::InvalidArgument(_))
        ));
        // bias の shape・範囲
        let bshape = [5usize];
        let bb = [
            Some(spec(&bshape, 0, 8)),
            Some(spec(&ev, 0, 4)),
            Some(spec(&ev, 0, 4)),
            Some(spec(&ev, 0, 4)),
        ];
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, ws(), bb, 2),
            Err(BackendError::ShapeMismatch(_))
        ));
        let boob = [
            Some(spec(&ev, 1, 4)),
            Some(spec(&ev, 0, 4)),
            Some(spec(&ev, 0, 4)),
            Some(spec(&ev, 0, 4)),
        ];
        assert!(matches!(
            plan_mha_forward_device(&[1, 2, 4], 8, ws(), boob, 2),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    #[test]
    fn plan_rejects_empty_and_overflow() {
        let ee = [4usize, 4];
        let ws = || {
            [
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
                spec(&ee, 0, 16),
            ]
        };
        assert!(matches!(
            plan_mha_forward_device(&[0, 2, 4], 0, ws(), [None; 4], 2),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_mha_forward_device(&[usize::MAX, 2, 4], 0, ws(), [None; 4], 2),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // scores（B*H*L*L）が i32 上限を超える形状は Unsupported（io_numel は小さい）。
        let big_l = 1usize << 16;
        let ee1 = [1usize, 1];
        let w1 = || {
            [
                spec(&ee1, 0, 1),
                spec(&ee1, 0, 1),
                spec(&ee1, 0, 1),
                spec(&ee1, 0, 1),
            ]
        };
        assert!(matches!(
            plan_mha_forward_device(&[1, big_l, 1], big_l, w1(), [None; 4], 1),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// E*E が usize を溢れる形状は panic せず ElementCountOverflow を返す（64bit のみ）。
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn plan_rejects_weight_numel_overflow() {
        let e = 1usize << 32;
        let ee = [e, e];
        let ws = || {
            [
                spec(&ee, 0, 1),
                spec(&ee, 0, 1),
                spec(&ee, 0, 1),
                spec(&ee, 0, 1),
            ]
        };
        assert!(matches!(
            plan_mha_forward_device(&[0, 1, e], 0, ws(), [None; 4], 1),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
    }

    /// 範囲外の射影番号・head 組番号は panic せず型付きエラーを返す。
    #[test]
    fn out_of_range_calls_are_typed_errors() {
        let p = plan_ok(2, 5, 8, 2, true);
        assert!(p.proj_call(3).is_ok());
        assert!(matches!(
            p.proj_call(4),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(p.qk_call(p.head_pairs() - 1).is_ok());
        assert!(matches!(
            p.qk_call(p.head_pairs()),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            p.av_call(usize::MAX),
            Err(BackendError::InvalidArgument(_))
        ));
        let mut z = p.clone();
        z.h = 0;
        assert!(matches!(
            z.qk_call(0),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            z.av_call(0),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    /// 全 call の範囲（A・B・C）が裏のバッファ（入力・scores・attn）に収まる。
    #[test]
    fn calls_stay_within_buffers() {
        for (b, l, e, h) in [(1, 1, 4, 1), (2, 5, 8, 2), (3, 7, 12, 4), (1, 40, 16, 4)] {
            let p = plan_ok(b, l, e, h, true);
            for i in 0..p.head_pairs() {
                for (call, a_len, b_len, c_len) in [
                    (
                        p.qk_call(i).unwrap(),
                        p.io_numel,
                        p.io_numel,
                        p.scores_numel,
                    ),
                    (
                        p.av_call(i).unwrap(),
                        p.scores_numel,
                        p.io_numel,
                        p.io_numel,
                    ),
                ] {
                    let span = |ly: &MatrixLayout| {
                        if ly.transposed {
                            (ly.cols - 1) * ly.ld + ly.rows
                        } else {
                            (ly.rows - 1) * ly.ld + ly.cols
                        }
                    };
                    assert!(
                        call.a_offset + span(&call.a_layout) <= a_len,
                        "{b} {l} {e} {h}"
                    );
                    assert!(
                        call.b_offset + span(&call.b_layout) <= b_len,
                        "{b} {l} {e} {h}"
                    );
                    assert!(call.c_offset + call.m * call.n <= c_len, "{b} {l} {e} {h}");
                }
            }
            for q in 0..4 {
                let c = p.proj_call(q).unwrap();
                assert_eq!((c.m, c.n, c.k), (p.bl, e, e));
                assert_eq!(c.bias_offset, p.b_offsets[q]);
            }
        }
    }

    #[test]
    fn permute_model_is_a_bijection_and_matches_loop_nest() {
        let (d0, d1, d2, d3) = (2usize, 3, 5, 4);
        let src: Vec<f32> = (0..d0 * d1 * d2 * d3).map(|i| i as f32).collect();
        let dst = permute_0213_model(&src, d0, d1, d2, d3);
        let mut seen = vec![false; src.len()];
        for x0 in 0..d0 {
            for x2 in 0..d2 {
                for x1 in 0..d1 {
                    for x3 in 0..d3 {
                        let o = ((x0 * d2 + x2) * d1 + x1) * d3 + x3;
                        let s = ((x0 * d1 + x1) * d2 + x2) * d3 + x3;
                        assert_eq!(dst[o], src[s]);
                        seen[s] = true;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&v| v));
    }

    fn softmax_rows(x: &mut [f32], hidden: usize) {
        for row in x.chunks_mut(hidden) {
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - m).exp();
                s += *v;
            }
            for v in row.iter_mut() {
                *v /= s;
            }
        }
    }

    /// head 分割・結合を strided view で表した dispatch 列が、Tape の合成（contiguous な head 分割 →
    /// バッチ matmul → softmax → permute）と各要素 bit 一致することをホスト模型で確かめる。
    /// 特殊値（-0・inf・NaN）を入力へ混ぜ、NaN はクラス一致で比べる。
    #[test]
    fn strided_dispatch_matches_tape_composition_bitwise() {
        for (b, l, e, h, special) in [
            (1, 1, 4, 1, false),
            (2, 3, 8, 2, false),
            (2, 5, 12, 4, true),
            (1, 33, 8, 2, false),
            (2, 4, 6, 3, true),
        ] {
            let p = plan_ok(b, l, e, h, false);
            let dh = p.dh;
            let mut x = rand_vec(1, p.io_numel);
            let mut v = rand_vec(2, p.io_numel);
            if special {
                x[0] = -0.0;
                x[1] = f32::INFINITY;
                v[2] = f32::NAN;
                v[3] = -0.0;
            }
            // 擬似的な q_scaled・k・v（射影後）。
            let qs: Vec<f32> = x.iter().map(|t| t * f32::from_bits(p.scale_bits)).collect();
            let k = rand_vec(3, p.io_numel);

            // chain: strided view を GEMM 模型へ。
            let mut scores = vec![0.0f32; p.scores_numel];
            for i in 0..p.head_pairs() {
                let c = p.qk_call(i).unwrap();
                let out = tiled_gemm_model(
                    (&qs, c.a_offset, c.a_layout),
                    (&k, c.b_offset, c.b_layout),
                    (c.m, c.n, c.k),
                );
                scores[c.c_offset..c.c_offset + c.m * c.n].copy_from_slice(&out);
            }
            let mut weights = scores.clone();
            softmax_rows(&mut weights, l);
            let mut attn = vec![0.0f32; p.io_numel];
            for i in 0..p.head_pairs() {
                let c = p.av_call(i).unwrap();
                let out = tiled_gemm_model(
                    (&weights, c.a_offset, c.a_layout),
                    (&v, c.b_offset, c.b_layout),
                    (c.m, c.n, c.k),
                );
                attn[c.c_offset..c.c_offset + c.m * c.n].copy_from_slice(&out);
            }
            let merged = permute_0213_model(&attn, b, h, l, dh);

            // Tape: head 分割（contiguous）→ バッチごとの NN matmul（k^T は contiguous 化）。
            let split = |src: &[f32]| -> Vec<f32> {
                // [B, L, H, Dh] → [B, H, L, Dh]
                permute_0213_model(src, b, l, h, dh)
            };
            let (qh, kh, vh) = (split(&qs), split(&k), split(&v));
            let mut t_scores = vec![0.0f32; p.scores_numel];
            for i in 0..b * h {
                let kt: Vec<f32> = (0..dh * l)
                    .map(|idx| {
                        let (r, c) = (idx / l, idx % l); // kt[r][c] = kh[c][r]
                        kh[i * l * dh + c * dh + r]
                    })
                    .collect();
                let lay_a = MatrixLayout {
                    rows: l,
                    cols: dh,
                    ld: dh,
                    transposed: false,
                };
                let lay_b = MatrixLayout {
                    rows: dh,
                    cols: l,
                    ld: l,
                    transposed: false,
                };
                let out = tiled_gemm_model((&qh, i * l * dh, lay_a), (&kt, 0, lay_b), (l, l, dh));
                t_scores[i * l * l..(i + 1) * l * l].copy_from_slice(&out);
            }
            let mut t_weights = t_scores.clone();
            softmax_rows(&mut t_weights, l);
            let mut t_attn = vec![0.0f32; p.io_numel];
            for i in 0..b * h {
                let lay_a = MatrixLayout {
                    rows: l,
                    cols: l,
                    ld: l,
                    transposed: false,
                };
                let lay_b = MatrixLayout {
                    rows: l,
                    cols: dh,
                    ld: dh,
                    transposed: false,
                };
                let out = tiled_gemm_model(
                    (&t_weights, i * l * l, lay_a),
                    (&vh, i * l * dh, lay_b),
                    (l, dh, l),
                );
                t_attn[i * l * dh..(i + 1) * l * dh].copy_from_slice(&out);
            }
            let t_merged = permute_0213_model(&t_attn, b, h, l, dh);

            for (idx, (a, t)) in merged.iter().zip(&t_merged).enumerate() {
                let same = if a.is_nan() || t.is_nan() {
                    a.is_nan() && t.is_nan()
                } else {
                    a.to_bits() == t.to_bits()
                };
                assert!(same, "({b},{l},{e},{h}) idx {idx}: {a} vs {t}");
            }
        }
    }
}
