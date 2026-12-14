//! 記録と再生の encode-only 部品（`BackendOps::*_tracked`）の CPU 実装。
//!
//! - 契約: CPU は呼び出し内で完了するので `DispatchFailureCell` は使わず、エラーは同期的に `Err` で返す。
//!   検査はすべて最初の書き込みより前に済ませ、`Err` のとき出力は変えない。
//! - 数値: eager と同じ核（または `tensor_core::replay_ref`）へ委ね、`to_bits` で一致させる。
//! - 非有限: 値を理由に `Unsupported` を返さない（`Diverged` の判定は再生ループ側）。
//! - 境界検査（REQ-8・OWASP A03）: 積と和は `checked_*`、スライスは `get` で取り、panic させない。
//! - `arg` は i32 を `f32::from_bits(a as u32)` で格納する（`-1` は `0xFFFF_FFFF`）。値として演算しない。

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::replay_parts::{
    ColumnBlock, ConvPoolBackwardDeviceArgs, ConvPoolForwardDeviceArgs, EmbeddingCsr, GemmNnDims,
    RowFill,
};
use fandhe_ai_tensor_core::replay_ref::{
    concat_dropout_ref, dx_hits_from_arg, split_dropout_backward_ref, transpose_copy_ref,
};
use fandhe_ai_tensor_core::{DeviceMatrixLayout, EmbeddingGradTarget, ShapeError, Tensor};

use super::train_chain_parts::{
    check_cpu_handle, gemm_fp32_strict_into_device_core, invalid, shape_mismatch, view_slice,
};
use crate::memory::CpuBufferHandle;

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn add(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_add(b).ok_or_else(overflow)
}

fn rank(shape: &[usize], expected: usize) -> Result<(), BackendError> {
    if shape.len() == expected {
        Ok(())
    } else {
        Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected,
            actual: shape.len(),
        }))
    }
}

/// `buf` の `[offset, offset+len)` が device・ハンドル・実体長の内側にあるか検査する。
fn check_region(buf: &DeviceBuffer<f32>, offset: usize, len: usize) -> Result<(), BackendError> {
    if buf.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let handle = buf
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let end = add(offset, len)?;
    if end > buf.numel() || end > handle.data().len() {
        return Err(invalid(format!(
            "write range [{offset}, {end}) exceeds buffer length {}",
            buf.numel().min(handle.data().len())
        )));
    }
    Ok(())
}

/// `check_region` 済みの区間への可変スライス。
fn region_mut(
    buf: &mut DeviceBuffer<f32>,
    offset: usize,
    len: usize,
) -> Result<&mut [f32], BackendError> {
    check_region(buf, offset, len)?;
    let end = add(offset, len)?;
    let handle = buf
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle
        .data_mut()
        .get_mut(offset..end)
        .ok_or_else(|| invalid("write range exceeds buffer".into()))
}

fn full_slice(buf: &mut DeviceBuffer<f32>) -> Result<&mut [f32], BackendError> {
    let n = buf.numel();
    region_mut(buf, 0, n)
}

fn tensor_of(v: &DeviceBufferView<'_>) -> Result<Tensor<f32>, BackendError> {
    Tensor::new(view_slice(v)?.to_vec(), v.shape()).map_err(BackendError::ShapeMismatch)
}

fn column_block(
    block: ColumnBlock,
    rows_mask: &DeviceBufferView<'_>,
) -> Result<usize, BackendError> {
    rank(rows_mask.shape(), 2)?;
    if rows_mask.shape()[1] != block.total_cols {
        return Err(shape_mismatch(rows_mask.shape(), &[0, block.total_cols]));
    }
    Ok(rows_mask.shape()[0])
}

pub(super) fn transpose_copy(
    src: DeviceBufferView<'_>,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
) -> Result<(), BackendError> {
    check_cpu_handle(&src)?;
    rank(src.shape(), 3)?;
    let s = src.shape();
    let total = mul(mul(s[0], s[1])?, s[2])?;
    check_region(out, out_offset, total)?;
    let data = view_slice(&src)?;
    transpose_copy_ref(data, [s[0], s[1], s[2]], full_slice(out)?, out_offset)
}

pub(super) fn concat_dropout(
    src: DeviceBufferView<'_>,
    mask: DeviceBufferView<'_>,
    block: ColumnBlock,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
) -> Result<(), BackendError> {
    check_cpu_handle(&src)?;
    check_cpu_handle(&mask)?;
    rank(src.shape(), 2)?;
    let rows = column_block(block, &mask)?;
    if src.shape()[0] != rows {
        return Err(shape_mismatch(src.shape(), mask.shape()));
    }
    check_region(out, out_offset, mul(rows, block.total_cols)?)?;
    let (s, m) = (view_slice(&src)?, view_slice(&mask)?);
    concat_dropout_ref(
        s,
        rows,
        src.shape()[1],
        m,
        block,
        full_slice(out)?,
        out_offset,
    )
}

pub(super) fn split_dropout_backward(
    g: DeviceBufferView<'_>,
    mask: DeviceBufferView<'_>,
    block: ColumnBlock,
    width: usize,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
) -> Result<(), BackendError> {
    check_cpu_handle(&g)?;
    check_cpu_handle(&mask)?;
    rank(g.shape(), 2)?;
    let rows = column_block(block, &mask)?;
    if g.shape() != mask.shape() {
        return Err(shape_mismatch(g.shape(), mask.shape()));
    }
    check_region(out, out_offset, mul(rows, width)?)?;
    let (gs, ms) = (view_slice(&g)?, view_slice(&mask)?);
    split_dropout_backward_ref(gs, ms, rows, block, width, full_slice(out)?, out_offset)
}

pub(super) fn gemm_nn_auto(
    a: DeviceBufferView<'_>,
    b: DeviceBufferView<'_>,
    dims: GemmNnDims,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
) -> Result<(), BackendError> {
    let GemmNnDims { m, n, k } = dims;
    if a.shape() != [m, k] || b.shape() != [k, n] {
        return Err(shape_mismatch(a.shape(), b.shape()));
    }
    let (a_shape, b_shape) = ([m, k], [k, n]);
    let a2 = DeviceBufferView::new(a.buffer(), a.offset(), &a_shape)?;
    let b2 = DeviceBufferView::new(b.buffer(), b.offset(), &b_shape)?;
    gemm_fp32_strict_into_device_core(
        a2,
        DeviceMatrixLayout::RowMajor,
        b2,
        DeviceMatrixLayout::RowMajor,
        out,
        out_offset,
        None,
    )
    .map(|_| ())
}

pub(super) fn conv_forward(
    ops: &super::CpuBackendOps,
    args: ConvPoolForwardDeviceArgs<'_>,
    pooled: &mut DeviceBuffer<f32>,
    arg: &mut DeviceBuffer<f32>,
) -> Result<(), BackendError> {
    rank(args.x.shape(), 3)?;
    rank(args.w.shape(), 3)?;
    let no = mul(args.x.shape()[0], args.w.shape()[0])?;
    check_region(pooled, 0, no)?;
    check_region(arg, 0, no)?;
    let x = tensor_of(&args.x)?;
    let w = tensor_of(&args.w)?;
    let b = args.b.as_ref().map(tensor_of).transpose()?;
    let mask = tensor_of(&args.mask)?;
    let r = crate::conv_pool_fused::forward(ops, &x, &w, b.as_ref(), &mask, args.padding)?;
    let p = r.pooled.contiguous();
    let a = r.arg.contiguous();
    let (Some(ps), Some(az)) = (p.as_slice(), a.as_slice()) else {
        return Err(invalid("conv forward result is not contiguous".into()));
    };
    if ps.len() != no || az.len() != no {
        return Err(invalid("conv forward result length mismatch".into()));
    }
    region_mut(pooled, 0, no)?.copy_from_slice(ps);
    for (d, &v) in region_mut(arg, 0, no)?.iter_mut().zip(az) {
        *d = f32::from_bits(v as u32);
    }
    Ok(())
}

pub(super) fn conv_backward(
    args: ConvPoolBackwardDeviceArgs<'_>,
    grad: &mut DeviceBuffer<f32>,
    dx: Option<(&mut DeviceBuffer<f32>, usize)>,
) -> Result<(), BackendError> {
    let need = args.need;
    if !(need.dx || need.dw || need.db) {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_backward_tracked: need is all false".into(),
        ));
    }
    if need.dw != args.dw_offset.is_some()
        || need.db != args.db_offset.is_some()
        || need.dx != dx.is_some()
        || need.dx != args.dx_hits.is_some()
    {
        return Err(invalid("need と offset・dx・dx_hits が整合しない".into()));
    }
    rank(args.x.shape(), 3)?;
    rank(args.w.shape(), 3)?;
    let (n, c, t) = (args.x.shape()[0], args.x.shape()[1], args.x.shape()[2]);
    let (o, k) = (args.w.shape()[0], args.w.shape()[2]);
    if args.w.shape()[1] != c {
        return Err(shape_mismatch(args.x.shape(), args.w.shape()));
    }
    if args.arg.shape() != [n, o] {
        return Err(shape_mismatch(args.arg.shape(), &[n, o]));
    }
    if args.g.shape() != [n, o] {
        return Err(shape_mismatch(args.g.shape(), &[n, o]));
    }
    let padded = add(mul(args.padding, 2)?, t)?;
    let t_out = padded
        .checked_sub(k)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_mismatch(args.x.shape(), args.w.shape()))?;
    // dw・db を要求しない場合も grad のデバイス・ハンドル型を検査する。
    check_region(grad, 0, 0)?;
    // 出力区間（dW・db は grad 内、dX は dx バッファ内）。
    let dw_len = mul(mul(o, c)?, k)?;
    let dx_len = mul(mul(n, c)?, t)?;
    if let Some(off) = args.dw_offset {
        check_region(grad, off, dw_len)?;
    }
    if let Some(off) = args.db_offset {
        check_region(grad, off, o)?;
    }
    if let (Some(a), Some(b)) = (args.dw_offset, args.db_offset) {
        let (ae, be) = (add(a, dw_len)?, add(b, o)?);
        if dw_len > 0 && o > 0 && a < be && b < ae {
            return Err(invalid("dW と db の区間が重なる".into()));
        }
    }
    if let Some((buf, off)) = dx.as_ref() {
        check_region(buf, *off, dx_len)?;
    }
    // arg の復号と範囲検査。
    check_cpu_handle(&args.arg)?;
    let arg_i32: Vec<i32> = view_slice(&args.arg)?
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    // 当たり表は arg から一意に決まる。ずれた表は CPU の結果を変えないので、ここで検出する。
    // dx_hits の有無に関わらず、全要素が -1 または [0, t_out) に収まることを書き込み前に確かめる。
    if let Some(&bad) = arg_i32
        .iter()
        .find(|&&a| a != -1 && usize::try_from(a).map_or(true, |tp| tp >= t_out))
    {
        return Err(BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
            dim: 1,
            index: i64::from(bad),
            dim_size: t_out,
        }));
    }
    if let Some(h) = args.dx_hits {
        let want = dx_hits_from_arg(&arg_i32, n, o, t_out)?;
        if h.ptr != want.ptr.as_slice() || h.hit_o != want.hit_o.as_slice() {
            return Err(invalid("dx_hits が arg と一致しない".into()));
        }
    }
    let x = tensor_of(&args.x)?;
    let w = tensor_of(&args.w)?;
    let g = tensor_of(&args.g)?;
    let arg_t = Tensor::new(arg_i32, &[n, o]).map_err(BackendError::ShapeMismatch)?;
    let r = crate::conv_pool_fused::sparse_backward_par(&x, &w, &arg_t, &g, args.padding, need)?;
    let take = |t: Option<Tensor<f32>>, len: usize| -> Result<Vec<f32>, BackendError> {
        let t = t.ok_or_else(|| invalid("conv backward result missing".into()))?;
        let t = t.contiguous();
        let s = t
            .as_slice()
            .ok_or_else(|| invalid("conv backward result is not contiguous".into()))?;
        if s.len() != len {
            return Err(invalid("conv backward result length mismatch".into()));
        }
        Ok(s.to_vec())
    };
    let dw = args.dw_offset.map(|_| take(r.dw, dw_len)).transpose()?;
    let db = args.db_offset.map(|_| take(r.db, o)).transpose()?;
    let dxv = dx.as_ref().map(|_| take(r.dx, dx_len)).transpose()?;
    if let (Some(off), Some(v)) = (args.dw_offset, dw) {
        region_mut(grad, off, dw_len)?.copy_from_slice(&v);
    }
    if let (Some(off), Some(v)) = (args.db_offset, db) {
        region_mut(grad, off, o)?.copy_from_slice(&v);
    }
    if let (Some((buf, off)), Some(v)) = (dx, dxv) {
        region_mut(buf, off, dx_len)?.copy_from_slice(&v);
    }
    Ok(())
}

pub(super) fn embedding_backward_csr(
    csr: EmbeddingCsr<'_>,
    g: DeviceBufferView<'_>,
    target: EmbeddingGradTarget,
    grad: &mut DeviceBuffer<f32>,
) -> Result<(), BackendError> {
    check_cpu_handle(&g)?;
    rank(g.shape(), 2)?;
    let (n, d) = (g.shape()[0], g.shape()[1]);
    let v = target.num_embeddings;
    if csr.offsets.len() != add(v, 1)? || csr.perm.len() != n {
        return Err(invalid(
            "CSR の offsets／perm の長さが V+1／N と一致しない".into(),
        ));
    }
    if csr.offsets.first() != Some(&0)
        || csr.offsets.last().map(|&e| e as usize) != Some(n)
        || csr.offsets.windows(2).any(|p| p[0] > p[1])
    {
        return Err(invalid(
            "CSR の offsets が不正（先頭 0・単調・末尾 N）".into(),
        ));
    }
    if csr.perm.iter().any(|&i| i as usize >= n) {
        return Err(invalid("CSR の perm が範囲外".into()));
    }
    for r in 0..v {
        let row = &csr.perm[csr.offsets[r] as usize..csr.offsets[r + 1] as usize];
        if row.windows(2).any(|p| p[0] >= p[1]) {
            return Err(invalid("CSR の行内で perm が狭義昇順でない".into()));
        }
    }
    if target.padding_idx.is_some_and(|p| p >= v) {
        return Err(invalid("padding_idx が num_embeddings 以上".into()));
    }
    let len = mul(v, d)?;
    check_region(grad, target.offset, len)?;
    if v == 0 || d == 0 {
        return Ok(());
    }
    let gs = view_slice(&g)?;
    let dst = region_mut(grad, target.offset, len)?;
    let mut acc = vec![0.0f64; d];
    for r in 0..v {
        let out = &mut dst[r * d..(r + 1) * d];
        if target.padding_idx == Some(r) {
            out.fill(0.0);
            continue;
        }
        acc.fill(0.0);
        for &i in &csr.perm[csr.offsets[r] as usize..csr.offsets[r + 1] as usize] {
            let src = &gs[i as usize * d..(i as usize + 1) * d];
            for (a, &x) in acc.iter_mut().zip(src) {
                *a += f64::from(x);
            }
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            *o = *a as f32;
        }
    }
    Ok(())
}

pub(super) fn fill_rows(dst: &mut DeviceBuffer<f32>, rows: RowFill) -> Result<(), BackendError> {
    let start = add(rows.offset, mul(rows.row_start, rows.row_len)?)?;
    let len = mul(rows.row_count, rows.row_len)?;
    region_mut(dst, start, len)?.fill(rows.value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBackendOps;
    use fandhe_ai_tensor_core::buffer::MemoryOps;
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    use fandhe_ai_tensor_core::replay_parts::ConvPoolDxHits;

    const SENT: f32 = 123.5;

    fn buf(ops: &CpuBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
        ops.upload(&Tensor::new(data, shape).unwrap()).unwrap()
    }

    fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
        DeviceBufferView::new(b, 0, b.shape()).unwrap()
    }

    fn untouched(ops: &CpuBackendOps, b: &DeviceBuffer<f32>) {
        let t = ops.download(b).unwrap();
        assert!(
            t.contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .all(|&v| v == SENT)
        );
    }

    #[test]
    fn transpose_rejects_bad_rank_and_region_without_writing() {
        let ops = CpuBackendOps::new();
        let src = buf(&ops, vec![1.0; 6], &[2, 3]);
        let src3 = buf(&ops, vec![1.0; 6], &[1, 2, 3]);
        let mut out = buf(&ops, vec![SENT; 6], &[6]);
        assert!(transpose_copy(view(&src), &mut out, 0).is_err());
        assert!(transpose_copy(view(&src3), &mut out, 1).is_err());
        assert!(transpose_copy(view(&src3), &mut out, usize::MAX).is_err());
        untouched(&ops, &out);
    }

    #[test]
    fn dropout_parts_reject_shape_violations() {
        let ops = CpuBackendOps::new();
        let src = buf(&ops, vec![1.0; 6], &[2, 3]);
        let mask = buf(&ops, vec![1.0; 8], &[2, 4]);
        let mut out = buf(&ops, vec![SENT; 8], &[2, 4]);
        let blk = ColumnBlock {
            col_offset: 2,
            total_cols: 4,
        };
        assert!(concat_dropout(view(&src), view(&mask), blk, &mut out, 0).is_err());
        let blk = ColumnBlock {
            col_offset: 0,
            total_cols: 5,
        };
        assert!(concat_dropout(view(&src), view(&mask), blk, &mut out, 0).is_err());
        assert!(split_dropout_backward(view(&mask), view(&mask), blk, 2, &mut out, 0).is_err());
        untouched(&ops, &out);
    }

    #[test]
    fn gemm_and_fill_reject_bad_ranges() {
        let ops = CpuBackendOps::new();
        let a = buf(&ops, vec![1.0; 6], &[2, 3]);
        let mut out = buf(&ops, vec![SENT; 4], &[4]);
        let bad = GemmNnDims { m: 2, n: 2, k: 4 };
        assert!(gemm_nn_auto(view(&a), view(&a), bad, &mut out, 0).is_err());
        let rows = RowFill {
            offset: 0,
            row_len: 2,
            row_start: 1,
            row_count: 2,
            value: 0.0,
        };
        assert!(fill_rows(&mut out, rows).is_err());
        let rows = RowFill {
            offset: usize::MAX,
            row_len: 2,
            row_start: 1,
            row_count: 1,
            value: 0.0,
        };
        assert!(fill_rows(&mut out, rows).is_err());
        untouched(&ops, &out);
    }

    #[test]
    fn csr_rejects_malformed_tables() {
        let ops = CpuBackendOps::new();
        let g = buf(&ops, vec![1.0; 6], &[3, 2]);
        let mut grad = buf(&ops, vec![SENT; 6], &[6]);
        let tgt = |p| EmbeddingGradTarget {
            offset: 0,
            num_embeddings: 3,
            padding_idx: p,
        };
        let run = |off: &[u32], perm: &[u32], p, grad: &mut DeviceBuffer<f32>| {
            embedding_backward_csr(EmbeddingCsr { offsets: off, perm }, view(&g), tgt(p), grad)
        };
        assert!(run(&[0, 1, 2, 3], &[0, 1, 2], None, &mut grad).is_ok());
        let mut grad = buf(&ops, vec![SENT; 6], &[6]);
        assert!(run(&[0, 1, 2, 2], &[0, 1, 2], None, &mut grad).is_err());
        assert!(run(&[1, 1, 2, 3], &[0, 1, 2], None, &mut grad).is_err());
        assert!(run(&[0, 2, 1, 3], &[0, 1, 2], None, &mut grad).is_err());
        assert!(run(&[0, 1, 2, 3], &[0, 1, 3], None, &mut grad).is_err());
        assert!(run(&[0, 2, 2, 3], &[1, 0, 2], None, &mut grad).is_err());
        assert!(run(&[0, 1, 2, 3], &[0, 1, 2], Some(3), &mut grad).is_err());
        untouched(&ops, &grad);
    }

    #[test]
    fn conv_backward_rejects_inconsistent_arguments() {
        let ops = CpuBackendOps::new();
        let (n, c, t, o, k) = (2usize, 1usize, 4usize, 1usize, 3usize);
        let x = buf(&ops, vec![1.0; n * c * t], &[n, c, t]);
        let w = buf(&ops, vec![1.0; o * c * k], &[o, c, k]);
        let g = buf(&ops, vec![1.0; n * o], &[n, o]);
        let arg = buf(&ops, vec![f32::from_bits(0), f32::from_bits(1)], &[n, o]);
        let mut grad = buf(&ops, vec![SENT; 8], &[8]);
        let all = ConvPoolNeed {
            dx: false,
            dw: true,
            db: true,
        };
        let mk = |need, dw, db| ConvPoolBackwardDeviceArgs {
            x: view(&x),
            w: view(&w),
            arg: view(&arg),
            g: view(&g),
            padding: 0,
            need,
            dw_offset: dw,
            db_offset: db,
            dx_hits: None,
        };
        let none = ConvPoolNeed {
            dx: false,
            dw: false,
            db: false,
        };
        let r = conv_backward(mk(none, None, None), &mut grad, None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        assert!(conv_backward(mk(all, Some(0), None), &mut grad, None).is_err());
        assert!(conv_backward(mk(all, Some(0), Some(2)), &mut grad, None).is_err());
        assert!(conv_backward(mk(all, Some(0), Some(8)), &mut grad, None).is_err());
        let with_dx = ConvPoolNeed { dx: true, ..all };
        let bad = ConvPoolDxHits {
            ptr: &[0, 0, 0, 0, 0],
            hit_o: &[],
        };
        let mut a = mk(with_dx, Some(0), Some(3));
        a.dx_hits = Some(bad);
        let mut dx = buf(&ops, vec![SENT; n * c * t], &[n, c, t]);
        assert!(conv_backward(a, &mut grad, Some((&mut dx, 0))).is_err());
        untouched(&ops, &grad);
        untouched(&ops, &dx);
    }

    #[test]
    fn conv_backward_rejects_out_of_range_arg_without_dx_hits() {
        let ops = CpuBackendOps::new();
        let (n, c, t, o, k) = (2usize, 1usize, 4usize, 1usize, 3usize);
        let x = buf(&ops, vec![1.0; n * c * t], &[n, c, t]);
        let w = buf(&ops, vec![1.0; o * c * k], &[o, c, k]);
        let g = buf(&ops, vec![1.0; n * o], &[n, o]);
        // t_out = 2。2 は範囲外、-2 も範囲外。
        for bad in [2i32, -2, i32::MAX] {
            let arg = buf(
                &ops,
                vec![f32::from_bits(0), f32::from_bits(bad as u32)],
                &[n, o],
            );
            let mut grad = buf(&ops, vec![SENT; 4], &[4]);
            let a = ConvPoolBackwardDeviceArgs {
                x: view(&x),
                w: view(&w),
                arg: view(&arg),
                g: view(&g),
                padding: 0,
                need: ConvPoolNeed {
                    dx: false,
                    dw: true,
                    db: true,
                },
                dw_offset: Some(0),
                db_offset: Some(3),
                dx_hits: None,
            };
            assert!(conv_backward(a, &mut grad, None).is_err());
            untouched(&ops, &grad);
        }
    }

    #[test]
    fn arg_encoding_roundtrips_minus_one() {
        assert_eq!(f32::from_bits(-1i32 as u32).to_bits(), 0xFFFF_FFFF);
        assert_eq!(f32::from_bits(-1i32 as u32).to_bits() as i32, -1);
    }
}
