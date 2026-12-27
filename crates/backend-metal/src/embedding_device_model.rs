//! 常駐チェーンの Embedding（`BackendOps::embedding_{forward,backward}_device_tracked` の Metal 実装）の
//! 検査・dispatch 計画と、カーネルの逐語ホストモデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::embedding_{forward,backward}_device_impl`（macOS 限定）が、**最初の確保・
//! encode より前**に [`plan_embedding_forward`]・[`plan_embedding_backward`] を呼んで全検査（A03・A04・REQ-8）を
//! 済ませる。`objc2` 系 FFI に触れないため `cfg(target_os)` を付けず、検査と写像を Linux（CI）で単体テストできる。
//! 検査の順序とエラー型は CPU 部品（`backend-cpu::ops_train_chain_parts::embedding_{forward,backward}_device_core`）に
//! 揃える。device・ハンドル型の検査は buffer 長を得るために呼び出し側が先に行う。
//!
//! # カーネルの逐語モデル
//! `shaders/embedding_resident.metal` の 2 カーネルを 1 要素ぶんずつ写す純関数
//! （[`decode_id_model`]・[`forward_model`]・[`backward_model`]）。soft-f64 は `crate::soft_f64`（MSL の `emb_f64_*` の元）を使い、
//! 単体テストで CPU 部品（`CpuBackendOps::embedding_*_device_tracked`）との bit 一致を固定する。
//!
//! # 不正 id の契約（監査記録 §20）
//! CPU は書き込み前に `InvalidArgument` で止めるが、Metal はカーネル内の復号で値として表す。
//! forward は該当行の全要素を NaN、backward は不正 id が 1 つでもあれば全要素を NaN にし、いずれも
//! `status = 1` を立てる（同期完了時に `token` へ `InvalidArgument` が登録されチェーンは poison する）。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{DeviceMatrixLayout, EmbeddingGradTarget, ShapeError, Tensor};

use crate::conv_forward_model::ViewSpec;
use crate::gather_scatter_model::validate_index_range;
use crate::soft_f64;

/// 各寸法・offset・要素数の上限（`thread_position_in_grid` が `uint` のため `i32::MAX` に揃える。
/// 常駐経路にホストフォールバックはないので超過は `Unsupported`）。
pub const EMB_MAX_DIM: usize = i32::MAX as usize;

/// forward の計画。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct EmbForwardPlan {
    pub m: usize,
    pub d: usize,
    pub v: usize,
    pub ids_off: usize,
    pub w_off: usize,
    /// `m * d`。0 のとき呼び出し側は起動せず空の `[m, d]` を返す。
    pub numel: usize,
    pub out_shape: Vec<usize>,
}

/// backward の計画。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct EmbBackwardPlan {
    pub m: usize,
    pub d: usize,
    pub v: usize,
    pub ids_off: usize,
    pub g_off: usize,
    pub grad_off: usize,
    pub transposed: bool,
    pub padding: Option<usize>,
    /// `v * d`（`grad` へ書く要素数）。0 のとき起動しない。
    pub total: usize,
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn rank_error(expected: usize, actual: usize) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::RankMismatch { expected, actual })
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

/// view `[offset, offset + n)` が裏のバッファの論理長に収まること（`checked_add`）。
fn check_view(name: &str, what: &str, v: &ViewSpec<'_>, n: usize) -> Result<(), BackendError> {
    let end = v
        .offset
        .checked_add(n)
        .ok_or_else(|| invalid(format!("{name}: {what} view range overflows")))?;
    if end > v.buf_len {
        return Err(invalid(format!(
            "{name}: {what} view range [{}, {end}) exceeds backing buffer length {}",
            v.offset, v.buf_len
        )));
    }
    Ok(())
}

fn check_limits(name: &str, vals: &[(&str, usize)]) -> Result<(), BackendError> {
    for (what, x) in vals {
        if *x > EMB_MAX_DIM {
            return Err(BackendError::Unsupported(format!(
                "{name}: {what}={x} exceeds the Metal kernel limit ({EMB_MAX_DIM})"
            )));
        }
    }
    Ok(())
}

/// forward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。
pub fn plan_embedding_forward(
    ids: ViewSpec<'_>,
    weight: ViewSpec<'_>,
) -> Result<EmbForwardPlan, BackendError> {
    const NAME: &str = "embedding_forward_device_tracked";
    let (v, d) = match weight.shape {
        [v, d] => (*v, *d),
        other => return Err(rank_error(2, other.len())),
    };
    let m = match ids.shape {
        [m] => *m,
        other => return Err(rank_error(1, other.len())),
    };
    let numel = m.checked_mul(d).ok_or_else(overflow)?;
    let total = v.checked_mul(d).ok_or_else(overflow)?;
    if v == 0 && m > 0 {
        return Err(invalid(format!(
            "{NAME}: weight has no rows (V = 0) but ids has {m} entries"
        )));
    }
    check_view(NAME, "ids", &ids, m)?;
    check_view(NAME, "weight", &weight, total)?;
    check_limits(
        NAME,
        &[
            ("m", m),
            ("D", d),
            ("V", v),
            ("m*D", numel),
            ("V*D", total),
            ("ids offset", ids.offset),
            ("weight offset", weight.offset),
        ],
    )?;
    Ok(EmbForwardPlan {
        m,
        d,
        v,
        ids_off: ids.offset,
        w_off: weight.offset,
        numel,
        out_shape: vec![m, d],
    })
}

/// backward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。`grad_numel` は `grad` の要素数。
pub fn plan_embedding_backward(
    ids: ViewSpec<'_>,
    g: ViewSpec<'_>,
    g_layout: DeviceMatrixLayout,
    target: EmbeddingGradTarget,
    grad_numel: usize,
) -> Result<EmbBackwardPlan, BackendError> {
    const NAME: &str = "embedding_backward_device_tracked";
    let m = match ids.shape {
        [m] => *m,
        other => return Err(rank_error(1, other.len())),
    };
    let [g0, g1] = match g.shape {
        [a, b] => [*a, *b],
        other => return Err(rank_error(2, other.len())),
    };
    let transposed = match g_layout {
        DeviceMatrixLayout::RowMajor => false,
        DeviceMatrixLayout::Transposed => true,
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: unsupported layout {g_layout:?}"
            )));
        }
    };
    let (g_rows, d) = if transposed { (g1, g0) } else { (g0, g1) };
    if g_rows != m {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: vec![g_rows, d],
            rhs: vec![m, d],
        }));
    }
    let v = target.num_embeddings;
    if let Some(p) = target.padding_idx
        && p >= v
    {
        return Err(invalid(format!(
            "{NAME}: padding_idx {p} is outside [0, {v})"
        )));
    }
    let total = v.checked_mul(d).ok_or_else(overflow)?;
    let end = target
        .offset
        .checked_add(total)
        .ok_or_else(|| invalid(format!("{NAME}: grad offset + V*D overflowed usize")))?;
    if end > grad_numel {
        return Err(invalid(format!(
            "{NAME}: grad range [{}, {end}) exceeds the gradient buffer ({grad_numel})",
            target.offset
        )));
    }
    if v == 0 && m > 0 {
        return Err(invalid(format!("{NAME}: V = 0 but ids has {m} entries")));
    }
    let g_numel = m.checked_mul(d).ok_or_else(overflow)?;
    check_view(NAME, "ids", &ids, m)?;
    check_view(NAME, "g", &g, g_numel)?;
    check_limits(
        NAME,
        &[
            ("m", m),
            ("D", d),
            ("V", v),
            ("m*D", g_numel),
            ("V*D", total),
            ("ids offset", ids.offset),
            ("g offset", g.offset),
            ("grad end", end),
        ],
    )?;
    Ok(EmbBackwardPlan {
        m,
        d,
        v,
        ids_off: ids.offset,
        g_off: g.offset,
        grad_off: target.offset,
        transposed,
        padding: target.padding_idx,
        total,
    })
}

/// `emb_decode_id` の逐語モデル。有効なら行番号（`< v`）。規則は CPU 契約（有限・整数・`0 <= id < V`。
/// -0.0 は 0 として受理）。比較は uint 同士。
pub fn decode_id_model(bits: u32, v: u32) -> Option<u32> {
    if (bits & 0x7FFF_FFFF) == 0 {
        return if v > 0 { Some(0) } else { None };
    }
    if (bits & 0x8000_0000) != 0 {
        return None;
    }
    let e = (bits >> 23) & 0xFF;
    if e == 255 || e < 127 {
        return None;
    }
    let shift = e - 127;
    if shift >= 31 {
        return None;
    }
    let mant = (bits & 0x007F_FFFF) | 0x0080_0000;
    let id = if shift >= 23 {
        mant << (shift - 23)
    } else {
        let frac_mask = (1u32 << (23 - shift)) - 1;
        if (mant & frac_mask) != 0 {
            return None;
        }
        mant >> (23 - shift)
    };
    if id >= v { None } else { Some(id) }
}

const NAN_BITS: u32 = 0x7FC0_0000;

/// `embedding_fwd_f32` の逐語モデル。`(out, status)`。`ids`・`weight` は view の先頭から（offset は
/// 計画の `ids_off`・`w_off` で足す）。
pub fn forward_model(plan: &EmbForwardPlan, ids: &[f32], weight: &[f32]) -> (Vec<f32>, bool) {
    let mut out = vec![0.0f32; plan.numel];
    let mut status = false;
    for (gid, o) in out.iter_mut().enumerate() {
        let i = gid / plan.d;
        let col = gid % plan.d;
        match decode_id_model(ids[plan.ids_off + i].to_bits(), plan.v as u32) {
            None => {
                *o = f32::from_bits(NAN_BITS);
                status = true;
            }
            Some(id) => {
                *o = f32::from_bits(weight[plan.w_off + id as usize * plan.d + col].to_bits());
            }
        }
    }
    (out, status)
}

/// `embedding_bwd_f32` の逐語モデル。`grad_off` からの `total` 要素の新しい値と `status`。
pub fn backward_model(plan: &EmbBackwardPlan, ids: &[f32], g: &[f32]) -> (Vec<f32>, bool) {
    let mut out = vec![0.0f32; plan.total];
    let mut status = false;
    for (gid, o) in out.iter_mut().enumerate() {
        let r = gid / plan.d;
        let col = gid % plan.d;
        let mut acc = soft_f64::widen_f32_bits(0);
        let mut bad = false;
        for i in 0..plan.m {
            match decode_id_model(ids[plan.ids_off + i].to_bits(), plan.v as u32) {
                None => bad = true,
                Some(id) if id as usize == r => {
                    let gv = if plan.transposed {
                        g[plan.g_off + col * plan.m + i]
                    } else {
                        g[plan.g_off + i * plan.d + col]
                    };
                    acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(gv.to_bits()));
                }
                Some(_) => {}
            }
        }
        if bad {
            *o = f32::from_bits(NAN_BITS);
            status = true;
        } else if plan.padding == Some(r) {
            *o = 0.0;
        } else {
            *o = f32::from_bits(soft_f64::narrow_f64_bits(acc));
        }
    }
    (out, status)
}
/// 行走査カーネルの simdgroup 幅（`embedding_bwd_rowscan_f32` のタイル・列ブロック幅）。
pub const ROWSCAN_WIDTH: usize = 32;

/// 行走査カーネルへ渡す各バッファの終端（要素単位の実長。MSL の `ids_end`・`g_end`・`grad_end`）。
#[derive(Debug, Clone, Copy)]
pub struct RowscanEnds {
    pub ids_end: usize,
    pub g_end: usize,
    pub grad_end: usize,
}

/// 書き込まれなかった出力要素の印（`backward_rowscan_model` の戻り値）。
pub const UNWRITTEN_BITS: u32 = 0xDEAD_BEEF;

/// `embedding_bwd_rowscan_f32` の逐語モデル。1 simdgroup = `(行 r, 列ブロック)`、レーン = 列。
/// 32 個ずつのタイルで id を 1 回だけ復号し、一致マスクを `ctz` の昇順に加算する。終端検査は
/// `ends` で行い、`grad_end` 超過の要素は書かず（[`UNWRITTEN_BITS`] のまま）status だけ立てる。
/// 戻り値は `grad_off` からの `total` 要素と `status`。
pub fn backward_rowscan_model(
    plan: &EmbBackwardPlan,
    ids: &[f32],
    g: &[f32],
    ends: RowscanEnds,
) -> (Vec<f32>, bool) {
    let mut out = vec![f32::from_bits(UNWRITTEN_BITS); plan.total];
    let mut status = false;
    let col_blocks = plan.d.div_ceil(ROWSCAN_WIDTH);
    for r in 0..plan.v {
        for cb in 0..col_blocks {
            let col_of = |lane: usize| cb * ROWSCAN_WIDTH + lane;
            let mut acc = [soft_f64::widen_f32_bits(0); ROWSCAN_WIDTH];
            let mut bad_ids = [false; ROWSCAN_WIDTH];
            let mut bad_g = [false; ROWSCAN_WIDTH];
            let mut dst_ok = [false; ROWSCAN_WIDTH];
            for (lane, ok) in dst_ok.iter_mut().enumerate() {
                let col = col_of(lane);
                let in_cols = col < plan.d;
                let dst = plan.grad_off + r * plan.d + col;
                *ok = in_cols && dst < ends.grad_end;
                if in_cols && !*ok {
                    status = true;
                }
            }
            let mut base = 0usize;
            while base < plan.m {
                let mut mask = 0u32;
                for (lane, bad) in bad_ids.iter_mut().enumerate() {
                    let i = base + lane;
                    if i >= plan.m {
                        continue;
                    }
                    let ids_idx = plan.ids_off + i;
                    if ids_idx >= ends.ids_end {
                        *bad = true;
                    } else {
                        match decode_id_model(ids[ids_idx].to_bits(), plan.v as u32) {
                            None => *bad = true,
                            Some(id) => {
                                if id as usize == r {
                                    mask |= 1 << lane;
                                }
                            }
                        }
                    }
                }
                while mask != 0 {
                    let j = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let ii = base + j;
                    for lane in 0..ROWSCAN_WIDTH {
                        let col = col_of(lane);
                        if col >= plan.d {
                            continue;
                        }
                        let gi = if plan.transposed {
                            col * plan.m + ii
                        } else {
                            ii * plan.d + col
                        };
                        let g_idx = plan.g_off + gi;
                        if g_idx >= ends.g_end {
                            bad_g[lane] = true;
                        } else {
                            acc[lane] = soft_f64::add_f64_bits(
                                acc[lane],
                                soft_f64::widen_f32_bits(g[g_idx].to_bits()),
                            );
                        }
                    }
                }
                base += ROWSCAN_WIDTH;
            }
            let any_bad_ids = bad_ids.iter().any(|&b| b);
            for lane in 0..ROWSCAN_WIDTH {
                let bad = any_bad_ids || bad_g[lane];
                if bad {
                    status = true;
                }
                if dst_ok[lane] {
                    let col = col_of(lane);
                    out[r * plan.d + col] = if bad {
                        f32::from_bits(NAN_BITS)
                    } else if plan.padding == Some(r) {
                        0.0
                    } else {
                        f32::from_bits(soft_f64::narrow_f64_bits(acc[lane]))
                    };
                }
            }
        }
    }
    (out, status)
}

/// tape の Embedding 順伝播のホスト本体。1 次元 `ids` の順に `weight` の行を `[N, D]` へ写す。
/// 検査（rank・要素数の overflow・id の範囲）は確保より前に行い、エラー型は CPU 本体に揃える（REQ-8）。
pub fn embedding_forward_host(
    weight: &Tensor<f32>,
    ids: &Tensor<i32>,
) -> Result<Tensor<f32>, BackendError> {
    let rank = |expected, actual| {
        BackendError::ShapeMismatch(ShapeError::RankMismatch { expected, actual })
    };
    let &[vocab, dim] = weight.shape() else {
        return Err(rank(2, weight.shape().len()));
    };
    let &[n] = ids.shape() else {
        return Err(rank(1, ids.shape().len()));
    };
    let numel = n
        .checked_mul(dim)
        .filter(|&x| x <= isize::MAX as usize / std::mem::size_of::<f32>())
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    let ids = ids.host_slice();
    validate_index_range(&ids, 0, vocab).map_err(BackendError::ShapeMismatch)?;
    let w = weight.host_slice();
    let mut out = Vec::with_capacity(numel);
    for &id in ids.iter() {
        let start = id as usize * dim;
        out.extend_from_slice(&w[start..start + dim]);
    }
    Tensor::new(out, &[n, dim]).map_err(BackendError::ShapeMismatch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_backend_cpu::CpuBackendOps;
    use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
    use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, Tensor};

    fn spec(shape: &[usize], offset: usize, buf_len: usize) -> ViewSpec<'_> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    fn target(offset: usize, v: usize, padding: Option<usize>) -> EmbeddingGradTarget {
        EmbeddingGradTarget {
            offset,
            num_embeddings: v,
            padding_idx: padding,
        }
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// CPU 契約（`decode_embedding_ids`）の写し。
    fn cpu_decode(x: f32, v: usize) -> Option<u32> {
        if !x.is_finite() || x.fract() != 0.0 || x < 0.0 || (x as f64) >= v as f64 {
            None
        } else {
            Some(x as usize as u32)
        }
    }

    #[test]
    fn decode_matches_cpu_rule_on_edge_patterns() {
        let edges: Vec<u32> = vec![
            0,
            0x8000_0000,
            1,
            0x007F_FFFF,
            0x0080_0000,
            0x3F7F_FFFF,
            0x3F80_0000,
            0x3F80_0001,
            0x4000_0000,
            0x4040_0000,
            0x4B7F_FFFF,
            0x4B80_0000,
            0x4B80_0001,
            0x4B80_0002,
            0x4EFF_FFFF,
            0x4F00_0000,
            0x4F80_0000,
            0x7F7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_0000,
            0x7F80_0001,
            0xBF80_0000,
            0xC000_0000,
            0x3F00_0000,
            0x4F7F_FFFF,
        ];
        for v in [
            0usize,
            1,
            2,
            3,
            4,
            7,
            300,
            1 << 24,
            (1 << 24) + 1,
            1 << 30,
            i32::MAX as usize,
        ] {
            for &b in &edges {
                assert_eq!(
                    decode_id_model(b, v as u32),
                    cpu_decode(f32::from_bits(b), v),
                    "bits={b:#x} v={v}"
                );
            }
        }
    }

    #[test]
    fn decode_matches_cpu_rule_on_random_bits_and_integers() {
        let mut s = 99u64;
        for _ in 0..200_000 {
            let b = (lcg(&mut s) << 1 ^ lcg(&mut s)) as u32;
            let v = (lcg(&mut s) % 1000 + 1) as usize;
            assert_eq!(
                decode_id_model(b, v as u32),
                cpu_decode(f32::from_bits(b), v)
            );
        }
        for _ in 0..50_000 {
            let n = (lcg(&mut s) % 70_000) as f32;
            let v = (lcg(&mut s) % 70_000 + 1) as usize;
            assert_eq!(decode_id_model(n.to_bits(), v as u32), cpu_decode(n, v));
        }
    }

    fn upload(data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
        CpuBackendOps
            .memory_ops()
            .unwrap()
            .upload(&Tensor::new(data, shape).unwrap())
            .unwrap()
    }

    fn host(b: &DeviceBuffer<f32>) -> Vec<f32> {
        CpuBackendOps
            .memory_ops()
            .unwrap()
            .download(b)
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .to_vec()
    }

    fn specials(n: usize, seed: u64) -> Vec<f32> {
        let sp = [
            -0.0f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e-40,
            -1.0e-40,
            16_777_216.0,
            1.0,
        ];
        let mut s = seed;
        (0..n)
            .map(|_| {
                let r = lcg(&mut s);
                if r.is_multiple_of(11) {
                    sp[(r as usize / 11) % sp.len()]
                } else {
                    ((r % 20_001) as f32 - 10_000.0) * 1.0e-3
                }
            })
            .collect()
    }

    fn ids_for(m: usize, v: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..m)
            .map(|i| match i {
                0 => 0.0,
                1 => (v - 1) as f32,
                _ => (lcg(&mut s) as usize % v) as f32,
            })
            .collect()
    }

    const SHAPES: [(usize, usize, usize); 6] = [
        (1, 1, 1),
        (7, 5, 3),
        (33, 300, 37),
        (40, 4, 6),
        (5, 2, 129),
        (64, 9, 16),
    ];

    #[test]
    fn forward_model_matches_cpu_bits_with_offsets() {
        let token = DispatchFailureCell::default();
        for (m, v, d) in SHAPES {
            let ids = ids_for(m, v, 1 + m as u64);
            let w = specials(v * d, 7);
            let (lead_i, lead_w) = (3usize, 5usize);
            let mut ids_all = vec![9.0f32; lead_i];
            ids_all.extend_from_slice(&ids);
            let mut w_all = vec![777.0f32; lead_w];
            w_all.extend_from_slice(&w);
            let ib = upload(ids_all.clone(), &[ids_all.len()]);
            let wb = upload(w_all.clone(), &[w_all.len()]);
            let (is, ws) = ([m], [v, d]);
            let cpu = CpuBackendOps
                .embedding_forward_device_tracked(
                    DeviceBufferView::new(&ib, lead_i, &is).unwrap(),
                    DeviceBufferView::new(&wb, lead_w, &ws).unwrap(),
                    &token,
                )
                .unwrap();
            let plan = plan_embedding_forward(
                spec(&is, lead_i, ids_all.len()),
                spec(&ws, lead_w, w_all.len()),
            )
            .unwrap();
            let (got, status) = forward_model(&plan, &ids_all, &w_all);
            assert!(!status);
            let want = host(&cpu);
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "fwd m={m} v={v} d={d} [{i}]");
            }
        }
    }

    #[test]
    fn backward_model_matches_cpu_bits_and_scatter_model() {
        let token = DispatchFailureCell::default();
        for (m, v, d) in SHAPES {
            for transposed in [false, true] {
                for padding in [None, Some(0usize), Some(v - 1)] {
                    let ids = ids_for(m, v, 3 + m as u64);
                    let dy = specials(m * d, 11 + d as u64);
                    let (g_store, g_shape) = if transposed {
                        let mut t = vec![0.0; m * d];
                        for i in 0..m {
                            for k in 0..d {
                                t[k * m + i] = dy[i * d + k];
                            }
                        }
                        (t, [d, m])
                    } else {
                        (dy.clone(), [m, d])
                    };
                    let layout = if transposed {
                        DeviceMatrixLayout::Transposed
                    } else {
                        DeviceMatrixLayout::RowMajor
                    };
                    let off = 5usize;
                    let total_len = off + v * d + 7;
                    let mut cpu_grad = upload(vec![123.5; total_len], &[total_len]);
                    let ib = upload(ids.clone(), &[m]);
                    let gb = upload(g_store.clone(), &g_shape);
                    let is = [m];
                    CpuBackendOps
                        .embedding_backward_device_tracked(
                            DeviceBufferView::new(&ib, 0, &is).unwrap(),
                            DeviceBufferView::new(&gb, 0, &g_shape).unwrap(),
                            layout,
                            target(off, v, padding),
                            &mut cpu_grad,
                            &token,
                        )
                        .unwrap();
                    let want = host(&cpu_grad);
                    let plan = plan_embedding_backward(
                        spec(&is, 0, m),
                        spec(&g_shape, 0, m * d),
                        layout,
                        target(off, v, padding),
                        total_len,
                    )
                    .unwrap();
                    let (got, status) = backward_model(&plan, &ids, &g_store);
                    assert!(!status);
                    for (i, a) in got.iter().enumerate() {
                        let b = want[off + i];
                        assert!(
                            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                            "bwd m={m} v={v} d={d} tr={transposed} pad={padding:?} [{i}]: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_ids_become_nan_with_status() {
        let (v, d) = (4usize, 3usize);
        let w: Vec<f32> = (0..v * d).map(|x| x as f32 + 0.5).collect();
        for bad in [
            f32::NAN,
            1.5,
            -1.0,
            v as f32,
            f32::INFINITY,
            4_294_967_296.0,
        ] {
            let ids = [1.0f32, bad, 3.0];
            let (is, ws) = ([3usize], [v, d]);
            let plan = plan_embedding_forward(spec(&is, 0, 3), spec(&ws, 0, v * d)).unwrap();
            let (out, status) = forward_model(&plan, &ids, &w);
            assert!(status);
            assert!(out[..d].iter().all(|x| !x.is_nan()));
            assert!(out[d..2 * d].iter().all(|x| x.is_nan()));
            assert!(out[2 * d..].iter().all(|x| !x.is_nan()));
            let g = vec![1.0f32; 3 * d];
            let gs = [3usize, d];
            let bp = plan_embedding_backward(
                spec(&is, 0, 3),
                spec(&gs, 0, 3 * d),
                DeviceMatrixLayout::RowMajor,
                target(0, v, Some(0)),
                v * d,
            )
            .unwrap();
            let (grad, status) = backward_model(&bp, &ids, &g);
            assert!(status);
            assert!(grad.iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    fn plan_rejections_happen_before_any_write() {
        let rm = DeviceMatrixLayout::RowMajor;
        // forward
        assert!(matches!(
            plan_embedding_forward(spec(&[2, 2], 0, 4), spec(&[3, 2], 0, 6)),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            plan_embedding_forward(spec(&[2], 0, 2), spec(&[6], 0, 6)),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(plan_embedding_forward(spec(&[2], 0, 2), spec(&[0, 2], 0, 0)).is_err());
        assert!(plan_embedding_forward(spec(&[2], 1, 2), spec(&[3, 2], 0, 6)).is_err());
        assert!(plan_embedding_forward(spec(&[2], 0, 2), spec(&[3, 2], 1, 6)).is_err());
        assert!(plan_embedding_forward(spec(&[2], usize::MAX, 2), spec(&[3, 2], 0, 6)).is_err());
        assert!(matches!(
            plan_embedding_forward(spec(&[1], 0, 1), spec(&[usize::MAX, 2], 0, 6)),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        assert!(matches!(
            plan_embedding_forward(
                spec(&[1], 0, 1),
                spec(&[(1usize << 31) + 1, 1], 0, usize::MAX)
            ),
            Err(BackendError::Unsupported(_))
        ));
        // 書く要素が 0 の形状（m > 0 && D == 0）は ids を検査しない（view の範囲だけ）。
        let p = plan_embedding_forward(spec(&[2], 0, 2), spec(&[3, 0], 0, 0)).unwrap();
        assert_eq!(p.numel, 0);
        // backward
        let g22 = [2usize, 2];
        assert!(matches!(
            plan_embedding_backward(
                spec(&[2, 1], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(0, 3, None),
                6
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            plan_embedding_backward(
                spec(&[3], 0, 3),
                spec(&g22, 0, 4),
                rm,
                target(0, 3, None),
                6
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(0, 3, Some(3)),
                6
            )
            .is_err()
        );
        assert!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(1, 3, None),
                6
            )
            .is_err()
        );
        assert!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(usize::MAX, 3, None),
                6
            )
            .is_err()
        );
        assert!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 1, 4),
                rm,
                target(0, 3, None),
                6
            )
            .is_err()
        );
        assert!(matches!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(0, usize::MAX, None),
                6
            ),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        assert!(
            plan_embedding_backward(
                spec(&[2], 0, 2),
                spec(&g22, 0, 4),
                rm,
                target(0, 0, None),
                0
            )
            .is_err()
        );
        // m == 0 && V*D > 0 は計画できる（範囲の上書きだけ要る）。
        let z = plan_embedding_backward(
            spec(&[0], 0, 0),
            spec(&[0, 2], 0, 0),
            rm,
            target(0, 3, Some(1)),
            6,
        )
        .unwrap();
        assert_eq!((z.m, z.total), (0, 6));
        // 転置の g は論理行数を shape[1] から読む。
        let t = plan_embedding_backward(
            spec(&[2], 0, 2),
            spec(&[3, 2], 0, 6),
            DeviceMatrixLayout::Transposed,
            target(0, 4, None),
            12,
        )
        .unwrap();
        assert_eq!((t.m, t.d, t.total), (2, 3, 12));
    }

    /// 旧カーネル `embedding_bwd_f32` の終端つき逐語モデル（行走査版の期待値）。
    fn reference_with_ends(
        plan: &EmbBackwardPlan,
        ids: &[f32],
        g: &[f32],
        ends: RowscanEnds,
    ) -> (Vec<f32>, bool) {
        let mut out = vec![f32::from_bits(UNWRITTEN_BITS); plan.total];
        let mut status = false;
        for (gid, o) in out.iter_mut().enumerate() {
            if plan.grad_off + gid >= ends.grad_end {
                status = true;
                continue;
            }
            let (r, col) = (gid / plan.d, gid % plan.d);
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for i in 0..plan.m {
                let ids_idx = plan.ids_off + i;
                if ids_idx >= ends.ids_end {
                    bad = true;
                    continue;
                }
                match decode_id_model(ids[ids_idx].to_bits(), plan.v as u32) {
                    None => bad = true,
                    Some(id) if id as usize == r => {
                        let gi = if plan.transposed {
                            col * plan.m + i
                        } else {
                            i * plan.d + col
                        };
                        if plan.g_off + gi >= ends.g_end {
                            bad = true;
                        } else {
                            acc = soft_f64::add_f64_bits(
                                acc,
                                soft_f64::widen_f32_bits(g[plan.g_off + gi].to_bits()),
                            );
                        }
                    }
                    Some(_) => {}
                }
            }
            if bad {
                *o = f32::from_bits(NAN_BITS);
                status = true;
            } else if plan.padding == Some(r) {
                *o = 0.0;
            } else {
                *o = f32::from_bits(soft_f64::narrow_f64_bits(acc));
            }
        }
        (out, status)
    }

    fn assert_same(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{label} [{i}]: {a} vs {b}"
            );
        }
    }

    fn rowscan_plan(
        m: usize,
        v: usize,
        d: usize,
        transposed: bool,
        padding: Option<usize>,
    ) -> EmbBackwardPlan {
        EmbBackwardPlan {
            m,
            d,
            v,
            ids_off: 3,
            g_off: 5,
            grad_off: 7,
            transposed,
            padding,
            total: v * d,
        }
    }

    /// 形状ごとの入力（先頭に offset ぶんのダミーを置く）。
    fn rowscan_inputs(plan: &EmbBackwardPlan, seed: u64) -> (Vec<f32>, Vec<f32>, RowscanEnds) {
        let mut ids = vec![9.0f32; plan.ids_off];
        ids.extend(ids_for(plan.m, plan.v, seed));
        let mut g = vec![-3.5f32; plan.g_off];
        g.extend(specials(plan.m * plan.d, seed + 1));
        let ends = RowscanEnds {
            ids_end: ids.len(),
            g_end: g.len(),
            grad_end: plan.grad_off + plan.total,
        };
        (ids, g, ends)
    }

    #[test]
    fn rowscan_model_matches_reference_across_shapes() {
        // d が 32 の倍数・非倍数、m が 32 の倍数・非倍数・0・1、重複 id が多い形を含む。
        let shapes = [
            (0usize, 3usize, 5usize),
            (1, 1, 1),
            (1, 4, 33),
            (7, 5, 3),
            (31, 3, 32),
            (32, 3, 32),
            (33, 300, 37),
            (64, 9, 64),
            (65, 2, 129),
            (100, 2, 31),
            (135, 6, 40),
        ];
        for (m, v, d) in shapes {
            for transposed in [false, true] {
                for padding in [None, Some(0usize), Some(v - 1)] {
                    let plan = rowscan_plan(m, v, d, transposed, padding);
                    let (ids, g, ends) = rowscan_inputs(&plan, 5 + m as u64);
                    let (got, gs) = backward_rowscan_model(&plan, &ids, &g, ends);
                    let (want, ws) = reference_with_ends(&plan, &ids, &g, ends);
                    assert_eq!(gs, ws);
                    assert!(!gs);
                    assert_same(
                        &got,
                        &want,
                        &format!("m={m} v={v} d={d} tr={transposed} pad={padding:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn rowscan_model_handles_single_row_and_zero_signs() {
        // 全 id が同一行（全タイルで複数ビットが立つ）。-0.0 だけの蓄積は +0 になる（`+0 + -0`）。
        let plan = rowscan_plan(70, 3, 33, false, None);
        let mut ids = vec![0.0f32; plan.ids_off];
        ids.extend(std::iter::repeat_n(2.0f32, plan.m));
        let mut g = vec![0.0f32; plan.g_off];
        g.extend(std::iter::repeat_n(-0.0f32, plan.m * plan.d));
        let ends = RowscanEnds {
            ids_end: ids.len(),
            g_end: g.len(),
            grad_end: plan.grad_off + plan.total,
        };
        let (got, _) = backward_rowscan_model(&plan, &ids, &g, ends);
        let (want, _) = reference_with_ends(&plan, &ids, &g, ends);
        assert_same(&got, &want, "all same row");
        assert!(got[2 * plan.d].to_bits() == 0u32);
    }

    #[test]
    fn rowscan_model_invalid_ids_and_shrunk_ends() {
        let (m, v, d) = (70usize, 4usize, 35usize);
        for bad_pos in [0usize, 31, 32, 63, 64, 69] {
            let plan = rowscan_plan(m, v, d, false, Some(1));
            let (mut ids, g, ends) = rowscan_inputs(&plan, 11);
            ids[plan.ids_off + bad_pos] = f32::NAN;
            let (got, gs) = backward_rowscan_model(&plan, &ids, &g, ends);
            let (want, ws) = reference_with_ends(&plan, &ids, &g, ends);
            assert!(gs && ws);
            assert!(got.iter().all(|x| x.is_nan()), "bad_pos={bad_pos}");
            assert_same(&got, &want, "bad id");
        }
        for transposed in [false, true] {
            let plan = rowscan_plan(m, v, d, transposed, None);
            let (ids, g, full) = rowscan_inputs(&plan, 13);
            let shrunk = [
                RowscanEnds {
                    ids_end: full.ids_end - 4,
                    ..full
                },
                RowscanEnds {
                    g_end: full.g_end - 40,
                    ..full
                },
                RowscanEnds {
                    grad_end: full.grad_end - 50,
                    ..full
                },
                RowscanEnds {
                    ids_end: plan.ids_off,
                    g_end: plan.g_off,
                    grad_end: plan.grad_off,
                },
            ];
            for ends in shrunk {
                let (got, gs) = backward_rowscan_model(&plan, &ids, &g, ends);
                let (want, ws) = reference_with_ends(&plan, &ids, &g, ends);
                assert_eq!(gs, ws);
                assert!(gs);
                assert_same(&got, &want, &format!("shrunk tr={transposed} {ends:?}"));
            }
        }
    }

    /// ホストの順伝播が CPU 本体と bit 一致し（NaN の payload・符号付きゼロも）、異常系のエラー型も揃う。
    #[test]
    fn forward_host_matches_cpu_bits_and_error_classes() {
        let bits =
            |t: &Tensor<f32>| -> Vec<u32> { t.host_slice().iter().map(|v| v.to_bits()).collect() };
        let mut w: Vec<f32> = (0..15).map(|i| i as f32 * 0.37 - 2.0).collect();
        w[0] = -0.0;
        w[4] = f32::from_bits(0x7fc0_1234);
        w[7] = f32::NEG_INFINITY;
        // 連続でない重み（転置 view）も含める。
        let dense = Tensor::new(w, &[5, 3]).unwrap();
        let view = dense.transpose(0, 1).unwrap();
        for (weight, ids) in [
            (&dense, vec![4, 0, 0, 2]),
            (&dense, vec![]),
            (&view, vec![2, 1, 2]),
        ] {
            let ids = Tensor::new(ids.clone(), &[ids.len()]).unwrap();
            let got = embedding_forward_host(weight, &ids).unwrap();
            let want = CpuBackendOps.embedding_forward(weight, &ids).unwrap();
            assert_eq!(got.shape(), want.shape());
            assert_eq!(bits(&got), bits(&want));
        }
        let ids = |v: Vec<i32>, shape: &[usize]| Tensor::new(v, shape).unwrap();
        for (weight, bad) in [
            (&dense, ids(vec![5], &[1])),
            (&dense, ids(vec![-1], &[1])),
            (&dense, ids(vec![0, 1], &[1, 2])),
            (
                &Tensor::new(vec![0.0f32; 3], &[3]).unwrap(),
                ids(vec![0], &[1]),
            ),
        ] {
            let got = embedding_forward_host(weight, &bad).unwrap_err();
            let want = CpuBackendOps.embedding_forward(weight, &bad).unwrap_err();
            assert_eq!(format!("{got:?}"), format!("{want:?}"));
        }
    }
}
