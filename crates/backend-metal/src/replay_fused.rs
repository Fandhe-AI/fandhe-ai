//! 記録と再生の融合部品（`BackendOps::conv1d_relu_add_max_{forward,backward}_tracked`・
//! `embedding_backward_csr_tracked`）の Metal 実装（macOS 限定）。`ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → `replay_fused_model` の検査・計画 → 結線の検査（`check_buffer_args`）→ 確保 → encode。
//!   encode より前の失敗はすべて `Err` で、出力には書かない。待たず、完了と失敗は `token` で回収する。
//! - カーネルは既存のものをそのまま使い、MSL は変えない。結線は `encoder_args` の安全ヘルパだけで、新規 `unsafe` を持たない。
//! - 失敗: CSR の範囲違反は status 経由でその `token` だけを失敗にする。conv は範囲外を quiet NaN にする
//!   （status を持たない）ため、再生ループの非有限判定と影の突き合わせが拾う。

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::EmbeddingGradTarget;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBackwardDeviceArgs, ConvPoolForwardDeviceArgs, EmbeddingCsr, RowFill,
};

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::context_cache;
use crate::conv_pool_fused_backward::{BACKWARD_ENABLED, TrackedBindings};
use crate::conv_pool_fused_backward_model::plan_fused_backward;
use crate::conv_pool_fused_model::plan_fused_forward;
use crate::embedding_backward_csr::TrackedLaunch;
use crate::encoder_args::{BufferArg, check_buffer_args};
use crate::index_buffer::MetalIndexBuffer;
use crate::memory::{MetalBufferHandle, map_metal_error};
use crate::ops::fused_pool_device_enabled;
use crate::replay_fused_model::{
    BackwardSelect, CsrTrackedInput, CsrTrackedPlan, Region, check_backward_need,
    check_backward_shapes, check_dw_db_disjoint, check_dx_hits, check_regions, forward_out_len,
    plan_csr_tracked,
};
use crate::replay_small::{
    fill_rows_tracked_impl, handle_len, launch_err, metal_handle, raw_of, status_arg, view_handle,
};

/// バッファの `numel` と確保実体の長さの小さいほう。
fn cap_of(numel: usize, h: &MetalBufferHandle) -> usize {
    numel.min(handle_len(h))
}

fn view_cap(v: &DeviceBufferView<'_>, h: &MetalBufferHandle) -> usize {
    cap_of(v.buffer().numel(), h)
}

/// 4 バイト要素（`float`・`int`）の結線 1 本。
fn arg4(
    buf: &MetalBuffer,
    (offset_elems, numel): (usize, usize),
    index: usize,
    writable: bool,
) -> BufferArg<'_> {
    BufferArg {
        buf,
        offset_elems,
        numel,
        elem_size: 4,
        writable,
        index,
    }
}

/// 融合順伝播。`pooled[..N*O]`・`arg[..N*O]`（i32 のビット列）を先頭から上書きする。
/// - 不適格（N < 2・切り替え OFF・形の条件）は書き込み前に `Unsupported`／`ShapeMismatch`
/// - `pooled` と `arg` が同じバッファを指す、または入力と重なる場合は `InvalidArgument`
pub(crate) fn conv_forward_tracked_impl(
    args: ConvPoolForwardDeviceArgs<'_>,
    pooled: &mut DeviceBuffer<f32>,
    arg: &mut DeviceBuffer<f32>,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let xh = view_handle(&args.x, "conv forward x")?;
    let wh = view_handle(&args.w, "conv forward w")?;
    let mh = view_handle(&args.mask, "conv forward mask")?;
    let bh = args
        .b
        .as_ref()
        .map(|b| view_handle(b, "conv forward bias"))
        .transpose()?;
    let ph = metal_handle(pooled, "conv forward pooled")?;
    let ah = metal_handle(arg, "conv forward arg")?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    if !fused_pool_device_enabled(&ctx) {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward_tracked: 装置が Apple7 未満、または切り替え OFF".into(),
        ));
    }
    let kernel = context_cache::cached_conv_pool_fused(&ctx).map_err(launch_err)?;
    let plan = plan_fused_forward(
        args.x.shape(),
        args.w.shape(),
        args.b.as_ref().map(DeviceBufferView::shape),
        args.mask.shape(),
        args.padding,
        kernel.gate(&ctx),
    )?;
    let out_len = forward_out_len(plan.n, plan.o)?;
    let mut regions = vec![
        Region {
            what: "conv forward x",
            offset: args.x.offset(),
            len: plan.x_len,
            cap: view_cap(&args.x, xh),
        },
        Region {
            what: "conv forward w",
            offset: args.w.offset(),
            len: plan.w_len,
            cap: view_cap(&args.w, wh),
        },
        Region {
            what: "conv forward mask",
            offset: args.mask.offset(),
            len: plan.mask_len,
            cap: view_cap(&args.mask, mh),
        },
        Region {
            what: "conv forward pooled",
            offset: 0,
            len: out_len,
            cap: cap_of(pooled.numel(), ph),
        },
        Region {
            what: "conv forward arg",
            offset: 0,
            len: out_len,
            cap: cap_of(arg.numel(), ah),
        },
    ];
    if let (Some(b), Some(h)) = (args.b.as_ref(), bh) {
        regions.push(Region {
            what: "conv forward bias",
            offset: b.offset(),
            len: plan.o,
            cap: view_cap(b, h),
        });
    }
    check_regions(&regions)?;

    let x_buf = raw_of(xh, "conv forward x")?;
    let w_buf = raw_of(wh, "conv forward w")?;
    let m_buf = raw_of(mh, "conv forward mask")?;
    let p_buf = raw_of(ph, "conv forward pooled")?;
    let a_buf = raw_of(ah, "conv forward arg")?;
    let bias_dummy = match bh {
        Some(_) => None,
        None => Some(MetalBuffer::new_with_data(&ctx, &[0.0f32]).map_err(launch_err)?),
    };
    let (b_buf, b_span) = match (bh, args.b.as_ref(), bias_dummy.as_ref()) {
        (Some(h), Some(b), _) => (raw_of(h, "conv forward bias")?, (b.offset(), plan.o)),
        (_, _, Some(d)) => (d, (0, 1)),
        _ => {
            return Err(BackendError::InvalidArgument(
                "conv forward: bias binding unavailable".into(),
            ));
        }
    };
    let checked = check_buffer_args(&[
        arg4(x_buf, (args.x.offset(), plan.x_len), 0, false),
        arg4(w_buf, (args.w.offset(), plan.w_len), 1, false),
        arg4(b_buf, b_span, 2, false),
        arg4(m_buf, (args.mask.offset(), plan.mask_len), 3, false),
        arg4(p_buf, (0, out_len), 4, true),
        arg4(a_buf, (0, out_len), 5, true),
    ])?;
    let resources: [&MtlBuffer; 6] = [
        x_buf.raw(),
        w_buf.raw(),
        b_buf.raw(),
        m_buf.raw(),
        p_buf.raw(),
        a_buf.raw(),
    ];
    ctx.encode("replay_conv_pool_fwd", &resources, Some(token), |encoder| {
        kernel.encode_tracked(encoder, &plan, &checked);
    })
    .map_err(launch_err)
}

/// 融合 Op の疎な逆伝播。dW・db は `grad` 内の区間、dX は `dx` の `(buffer, offset)` を上書きする。
/// - 当たり表は構造だけ検査する（arg との一致は待ちが要るため見ない。再生ループが待ち 1 の後に arg から作る）
/// - 前提を満たさない入力は書き込み前に型付きエラー。カーネルは範囲外の読みを quiet NaN にする
pub(crate) fn conv_backward_tracked_impl(
    args: ConvPoolBackwardDeviceArgs<'_>,
    grad: &mut DeviceBuffer<f32>,
    dx: Option<(&mut DeviceBuffer<f32>, usize)>,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    if !BACKWARD_ENABLED {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_backward_tracked: 切り替え OFF".into(),
        ));
    }
    let need = args.need;
    check_backward_need(
        need,
        args.dw_offset,
        args.db_offset,
        dx.is_some(),
        args.dx_hits.is_some(),
    )?;
    let xh = view_handle(&args.x, "conv backward x")?;
    let wh = view_handle(&args.w, "conv backward w")?;
    let ah = view_handle(&args.arg, "conv backward arg")?;
    let gh = view_handle(&args.g, "conv backward g")?;
    let grad_h = metal_handle(grad, "conv backward grad")?;
    let dx_h = dx
        .as_ref()
        .map(|(b, _)| metal_handle(b, "conv backward dx"))
        .transpose()?;
    check_backward_shapes(
        args.x.shape(),
        args.w.shape(),
        args.arg.shape(),
        args.g.shape(),
    )?;
    let plan = plan_fused_backward(args.x.shape(), args.w.shape(), args.padding)?;
    let grad_cap = cap_of(grad.numel(), grad_h);
    let region = |what, offset, len, cap| Region {
        what,
        offset,
        len,
        cap,
    };
    let mut regions = vec![
        region(
            "conv backward x",
            args.x.offset(),
            plan.x_len,
            view_cap(&args.x, xh),
        ),
        region(
            "conv backward w",
            args.w.offset(),
            plan.dw_len,
            view_cap(&args.w, wh),
        ),
        region(
            "conv backward arg",
            args.arg.offset(),
            plan.arg_len,
            view_cap(&args.arg, ah),
        ),
        region(
            "conv backward g",
            args.g.offset(),
            plan.arg_len,
            view_cap(&args.g, gh),
        ),
    ];
    if let Some(off) = args.dw_offset {
        regions.push(region("conv backward dW", off, plan.dw_len, grad_cap));
    }
    if let Some(off) = args.db_offset {
        regions.push(region("conv backward db", off, plan.o, grad_cap));
    }
    let dx_off = dx.as_ref().map(|(_, off)| *off);
    if let (Some(off), Some(h), Some((b, _))) = (dx_off, dx_h, dx.as_ref()) {
        regions.push(region(
            "conv backward dX",
            off,
            plan.x_len,
            cap_of(b.numel(), h),
        ));
    }
    check_regions(&regions)?;
    check_dw_db_disjoint(args.dw_offset, plan.dw_len, args.db_offset, plan.o)?;
    if let Some(h) = args.dx_hits {
        check_dx_hits(h.ptr, h.hit_o, plan.ptr_len, plan.o)?;
    }

    let sel = BackwardSelect::new(need, plan.dwdb_tg_fits());
    let x_buf = raw_of(xh, "conv backward x")?;
    let w_buf = raw_of(wh, "conv backward w")?;
    let a_buf = raw_of(ah, "conv backward arg")?;
    let g_buf = raw_of(gh, "conv backward g")?;
    let grad_buf = if need.dw || need.db {
        Some(raw_of(grad_h, "conv backward grad")?)
    } else {
        None
    };
    let dx_buf = match dx_h {
        Some(h) => Some(raw_of(h, "conv backward dx")?),
        None => None,
    };

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let kernel = context_cache::cached_conv_pool_fused_backward(&ctx).map_err(launch_err)?;
    // 長さ 0 の index buffer は作れないため、当たりなしは番兵 1 要素と `hit_len = 0` で渡す。
    let hits_bufs = match args.dx_hits {
        Some(h) if sel.dx => {
            let sentinel = [0u32];
            let hit_o: &[u32] = if h.hit_o.is_empty() {
                &sentinel
            } else {
                h.hit_o
            };
            Some((
                MetalIndexBuffer::new_with_u32(&ctx, h.ptr).map_err(launch_err)?,
                MetalIndexBuffer::new_with_u32(&ctx, hit_o).map_err(launch_err)?,
                h.hit_o.len(),
            ))
        }
        _ => None,
    };
    // db を求めない threadgroup 版は、db の slot に書かれないダミーを結線する（dW と重ねない）。
    let db_dummy = if sel.dwdb_tg && !need.db {
        Some(MetalBuffer::alloc_uninit_pooled(&ctx, plan.o).map_err(launch_err)?)
    } else {
        None
    };

    let mut dx_set = Vec::new();
    if let (true, Some(d)) = (sel.dx, dx_buf) {
        dx_set = check_buffer_args(&[
            arg4(w_buf, (args.w.offset(), plan.dw_len), 0, false),
            arg4(g_buf, (args.g.offset(), plan.arg_len), 1, false),
            arg4(d, (dx_off.unwrap_or(0), plan.x_len), 4, true),
        ])?;
    }
    let mut main_set = Vec::new();
    if let (true, Some(gr)) = (sel.dwdb_tg || sel.dw, grad_buf) {
        let mut v = vec![
            arg4(x_buf, (args.x.offset(), plan.x_len), 0, false),
            arg4(a_buf, (args.arg.offset(), plan.arg_len), 1, false),
            arg4(g_buf, (args.g.offset(), plan.arg_len), 2, false),
            arg4(gr, (args.dw_offset.unwrap_or(0), plan.dw_len), 3, true),
        ];
        if sel.dwdb_tg {
            v.push(match (args.db_offset, db_dummy.as_ref()) {
                (Some(off), _) => arg4(gr, (off, plan.o), 4, true),
                (None, Some(d)) => arg4(d, (0, plan.o), 4, true),
                (None, None) => {
                    return Err(BackendError::InvalidArgument(
                        "conv backward: db binding unavailable".into(),
                    ));
                }
            });
        }
        main_set = check_buffer_args(&v)?;
    }
    let mut db_set = Vec::new();
    if let (true, Some(gr)) = (sel.db, grad_buf) {
        db_set = check_buffer_args(&[
            arg4(a_buf, (args.arg.offset(), plan.arg_len), 0, false),
            arg4(g_buf, (args.g.offset(), plan.arg_len), 1, false),
            arg4(gr, (args.db_offset.unwrap_or(0), plan.o), 2, true),
        ])?;
    }

    let bindings = TrackedBindings {
        dx: dx_set,
        hits: hits_bufs
            .as_ref()
            .map(|(p, h, len)| (p.raw(), h.raw(), *len)),
        main: main_set,
        db: db_set,
        want_db: need.db,
    };
    let mut resources: Vec<&MtlBuffer> = vec![x_buf.raw(), w_buf.raw(), a_buf.raw(), g_buf.raw()];
    resources.extend(grad_buf.map(MetalBuffer::raw));
    resources.extend(dx_buf.map(MetalBuffer::raw));
    resources.extend(db_dummy.as_ref().map(MetalBuffer::raw));
    if let Some((p, h, _)) = hits_bufs.as_ref() {
        resources.extend([p.raw(), h.raw()]);
    }
    ctx.encode("replay_conv_pool_bwd", &resources, Some(token), |encoder| {
        kernel.encode_tracked(encoder, sel, &plan, &bindings);
    })
    .map_err(launch_err)
}

/// CSR 版 embedding 逆伝播。`grad[target.offset..][..V*D]` を上書きする（`N == 0` は +0 の埋め直し）。
/// - 前提: `perm` は各行内で狭義昇順（`i` 昇順の加算順が bit 一致の前提）
/// - 範囲違反は書き込み前に型付きエラー。カーネルが検出した違反はその `token` だけを失敗にする
pub(crate) fn embedding_backward_csr_tracked_impl(
    csr: EmbeddingCsr<'_>,
    g: DeviceBufferView<'_>,
    target: EmbeddingGradTarget,
    grad: &mut DeviceBuffer<f32>,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let gh = view_handle(&g, "embedding csr g")?;
    let grad_h = metal_handle(grad, "embedding csr grad")?;
    let plan = plan_csr_tracked(CsrTrackedInput {
        offsets: csr.offsets,
        perm: csr.perm,
        g_shape: g.shape(),
        g_offset: g.offset(),
        g_cap: view_cap(&g, gh),
        num_embeddings: target.num_embeddings,
        padding_idx: target.padding_idx,
        grad_offset: target.offset,
        grad_cap: cap_of(grad.numel(), grad_h),
    })?;
    let (vocab, dim, n) = match plan {
        CsrTrackedPlan::Noop => return Ok(()),
        CsrTrackedPlan::Fill { vocab, dim } => {
            return fill_rows_tracked_impl(
                grad,
                RowFill {
                    offset: target.offset,
                    row_len: dim,
                    row_start: 0,
                    row_count: vocab,
                    value: 0.0,
                },
                token,
            );
        }
        CsrTrackedPlan::Launch { vocab, dim, n } => (vocab, dim, n),
    };
    let g_buf = raw_of(gh, "embedding csr g")?;
    let out_buf = raw_of(grad_h, "embedding csr grad")?;
    let checked = check_buffer_args(&[
        arg4(g_buf, (g.offset(), n * dim), 0, false),
        arg4(out_buf, (target.offset, vocab * dim), 3, true),
    ])?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let kernel = context_cache::cached_embedding_backward_csr(&ctx).map_err(launch_err)?;
    let perm = MetalIndexBuffer::new_with_u32(&ctx, csr.perm).map_err(launch_err)?;
    let offsets = MetalIndexBuffer::new_with_u32(&ctx, csr.offsets).map_err(launch_err)?;
    // 2 個は CSR の perm と offsets。
    crate::replay_encode_runtime::record_small_buffers(2);
    let status = status_arg(&ctx)?;
    let launch = TrackedLaunch {
        vocab,
        dim,
        n,
        padding_idx: target.padding_idx,
    };
    let resources: [&MtlBuffer; 4] = [g_buf.raw(), out_buf.raw(), perm.raw(), offsets.raw()];
    ctx.encode_with_status_at(
        "replay_embedding_bwd_csr",
        &resources,
        token,
        (status, 4),
        |encoder, status| {
            kernel.encode_tracked(
                encoder,
                &launch,
                &checked,
                (perm.raw(), offsets.raw(), status),
            );
        },
    )
    .map_err(launch_err)
}
