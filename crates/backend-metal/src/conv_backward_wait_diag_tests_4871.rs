//! Mac mini の Metal で、常駐 conv 逆伝播の「最後の読み戻し待ち」を GPU 計算・固定費・転送・段別に分ける
//! record-only 診断（現行の常駐経路: db はホストの `bias_grad_channels_f64`・dW の GEMM はバッチ軸 1 encode・
//! dX は g の並べ替え → simdgroup GEMM → k-major col2im）。
//! 腕は W0（本番入口）／W1（本番の `*_device_tracked` 部品の再現）／W2（6 段 + host_db）／F0／F1。
//! 規則・結果は `docs/perf/logs/conv-bwd-wait-split-4921/RULE.txt` と `docs/metal-conv-backward-tape-resident-design.md` §14。
//!
//! # 配置理由
//! `synchronize_with_gpu_timestamps`（`pub(crate)`）・同期カウンタ・各 `encode_*` が crate 内部面のため兄弟モジュールに置く。
//! `#[cfg(test)]`・`#[ignore]` で lib には入らない。facade は dev-dependency にしない（`cached_context` の singleton が分かれるため）。
//!
//! # 契約
//! 値の大小は assert せず、hard 条件（同期 1 回・タイムスタンプ取得・W1／W2 が W0 と bit 一致・有限）と
//! 構造検査（W2 のラベル列の連結 = W1・W0 の encode 数 = W1 の dispatch 数・バッチ 1・段ごとのラベル）だけ assert する。
//! 出力は `CONVBWD_4921_OUT`（腕の逆順は `CONVBWD_4921_REVERSE=1`）。実行は `scripts/bench/framework-compare/run_conv_bwd_wait_split_metal_4921.sh`。
//!
//! # #4889（縮約段の dW 側・db 側の分離。旧 db 経路を前提とする記録用）
//! 末尾の `conv_bwd_reduce_split_4889_k*`。規則は `docs/perf/logs/conv-bwd-reduce-split-4889/RULE.txt`、
//! 出力は `CONVBWD_4889_OUT`、実行は `run_conv_bwd_reduce_split_metal_4889.sh`。

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::conv_backward_resident::conv2d_backward_resident_unchecked;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::grad_reduce_ref::bias_grad_channels_f64;
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DispatchFailureCell, Tensor, conv2d_out_shape,
};

use crate::buffer::MetalBuffer;
use crate::context::BatchGpuTimestamps;
use crate::context_cache::{cached_context, cached_gemm, cached_im2col};
use crate::conv_backward_model::{
    plan_conv2d_backward_input_device, plan_conv2d_backward_weight_device,
};
use crate::conv_forward_model::{ConvSimdgroupGate, ViewSpec};
use crate::im2col::ConvReorderShape;
use crate::memory::MetalBufferHandle;
use crate::ops::MetalBackendOps;

const N: usize = 64;
const CIN: usize = 64;
const COUT: usize = 128;
const L: usize = 256;
const WARMUP: usize = 10;
const ITERS: usize = 60;
/// 1 バッチの dispatch 上限（256）に達して自動 flush されない深さ。
const MAX_BATCH: usize = 255;

fn counters() -> crate::context::BatchCountersSnapshot {
    crate::__diagnostic_batch_counters_snapshot().expect("counters")
}

fn med(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).expect("非 NaN"));
    s[s.len() / 2]
}

fn us(v: &[f64]) -> f64 {
    med(v) * 1e6
}

fn emit(line: &str) {
    println!("{line}");
    if let Ok(p) = std::env::var("CONVBWD_4921_OUT") {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("出力 JSONL を開けない");
        writeln!(f, "{line}").expect("JSONL 書き込み");
    }
}

fn mbuf(b: &DeviceBuffer<f32>) -> &MetalBuffer {
    b.downcast_handle::<MetalBufferHandle>()
        .expect("Metal ハンドル")
        .buffer
        .as_ref()
        .expect("確保済み")
}

fn spec(shape: &[usize]) -> ViewSpec<'_> {
    ViewSpec {
        shape,
        offset: 0,
        buf_len: shape.iter().product(),
    }
}

/// 同期で得たバッチ列の GPU 時間（End−Start の和・秒）。欠落は過小評価になるため hard 条件。
fn gpu_secs(batches: &[BatchGpuTimestamps]) -> f64 {
    batches
        .iter()
        .map(|b| b.kernel_gpu_secs().expect("GPU タイムスタンプが取れない"))
        .sum()
}

fn label_seq(batches: &[BatchGpuTimestamps]) -> Vec<&'static str> {
    batches
        .iter()
        .flat_map(|b| b.labels().iter().copied())
        .collect()
}

fn dispatches(batches: &[BatchGpuTimestamps]) -> usize {
    batches.iter().map(|b| b.labels().len()).sum()
}

fn label_json(batches: &[BatchGpuTimestamps]) -> String {
    let mut m: BTreeMap<&str, usize> = BTreeMap::new();
    for b in batches {
        for l in b.labels() {
            *m.entry(l).or_default() += 1;
        }
    }
    let body: Vec<String> = m.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    format!("{{{}}}", body.join(","))
}

struct Inputs {
    x: Tensor<f32>,
    w: Tensor<f32>,
    g: Tensor<f32>,
    params: Conv2dParams,
    k: usize,
}

fn inputs(k: usize) -> Inputs {
    let params = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).expect("params");
    let (xs, ws) = ([N, CIN, 1, L], [COUT, CIN, 1, k]);
    let gs = conv2d_out_shape(&xs, &ws, &params).expect("out shape");
    let mut rng = Xorshift64Star::new(0x4871 + k as u64);
    let mut mk = |s: &[usize]| {
        let n: usize = s.iter().product();
        Tensor::new(rng.fill_vec(n), s).expect("tensor")
    };
    let x = mk(&xs);
    let w = mk(&ws);
    let g = mk(&gs);
    Inputs { x, w, g, params, k }
}

type Grads = (Tensor<f32>, Tensor<f32>, Tensor<f32>);

fn bits_eq(a: &Tensor<f32>, b: &Tensor<f32>) -> bool {
    let (a, b) = (a.contiguous(), b.contiguous());
    let (Some(a), Some(b)) = (a.as_slice(), b.as_slice()) else {
        return false;
    };
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

/// 再現コードが本番とずれていないこと（bit 一致）と出力が有限であることを assert する。
fn assert_same(name: &str, k: usize, got: &Grads, want: &Grads) {
    for (i, (a, b)) in [(&got.0, &want.0), (&got.1, &want.1), (&got.2, &want.2)]
        .into_iter()
        .enumerate()
    {
        assert!(
            bits_eq(a, b),
            "{name} k={k}: 出力 {i}（dX/dW/db）が W0 と bit 一致しない"
        );
        let c = a.contiguous();
        assert!(
            c.as_slice().expect("連続").iter().all(|v| v.is_finite()),
            "{name} k={k}: 非有限"
        );
    }
}

struct W0Out {
    grads: Grads,
    wall: Vec<f64>,
    wait_min: usize,
    wait_max: usize,
    command_buffers: usize,
    encode_calls: usize,
    encode_calls_min: usize,
}

fn run_w0(inp: &Inputs, ops: &MetalBackendOps) -> W0Out {
    let (mut wall, mut last) = (Vec::new(), None);
    let (mut wait_min, mut wait_max, mut command_buffers, mut encode_calls) = (usize::MAX, 0, 0, 0);
    let mut encode_calls_min = usize::MAX;
    for i in 0..(WARMUP + ITERS) {
        let c0 = counters();
        let t = Instant::now();
        let r = conv2d_backward_resident_unchecked(ops, &inp.x, &inp.w, &inp.g, &inp.params, true)
            .expect("W0")
            .expect("常駐経路が Ok(None)");
        let s = t.elapsed().as_secs_f64();
        let c1 = counters();
        let waits = c1.wait_until_completed - c0.wait_until_completed;
        if i >= WARMUP {
            assert_eq!(waits, 1, "W0 k={} iter={i}: wait の差分", inp.k);
            wait_min = wait_min.min(waits);
            wait_max = wait_max.max(waits);
            command_buffers = command_buffers.max(c1.command_buffers - c0.command_buffers);
            encode_calls = encode_calls.max(c1.encode_calls - c0.encode_calls);
            encode_calls_min = encode_calls_min.min(c1.encode_calls - c0.encode_calls);
            wall.push(s);
        }
        last = Some(r);
    }
    let (dx, dw, db) = last.expect("非空");
    W0Out {
        grads: (dx, dw, db.expect("bias あり")),
        wall,
        wait_min,
        wait_max,
        command_buffers,
        encode_calls,
        encode_calls_min,
    }
}

/// 連続な g から本番と同じ `bias_grad_channels_f64` で db を作る（ホスト。待ちの外）。
fn host_bias_grad(g: &Tensor<f32>, cout: usize) -> Tensor<f32> {
    let p = g.shape()[2] * g.shape()[3];
    let s = g.as_slice().expect("g は連続");
    let data = bias_grad_channels_f64(s, g.shape()[0], cout, p).expect("db");
    Tensor::new(data, &[cout]).expect("db tensor")
}

#[derive(Default)]
struct W1Rec {
    upload: Vec<f64>,
    encode_w: Vec<f64>,
    encode_x: Vec<f64>,
    commit_wait: Vec<f64>,
    gpu_busy: Vec<f64>,
    readout: Vec<f64>,
    host_db: Vec<f64>,
    host_post: Vec<f64>,
    wall: Vec<f64>,
}

/// W1 の dispatch 数・バッチ数・ラベル（最終反復）と出力。
struct W1Out {
    grads: Grads,
    dispatches: usize,
    batches: usize,
    labels: String,
    label_seq: Vec<&'static str>,
    waits_max: usize,
    encode_calls: usize,
    command_buffers: usize,
}

/// 本番入口（`conv2d_backward_resident_unchecked`）と同じ部品を同じ引数で呼ぶ（db はホスト・grad 長は `w_numel`）。
/// 待ちの前にタイムスタンプ取得の同期を挟み、download はその後に行う。
fn run_w1(inp: &Inputs, ops: &MetalBackendOps) -> (W1Rec, W1Out) {
    let ctx = cached_context().expect("Metal context");
    let mem = ops.memory_ops().expect("MemoryOps");
    let (xs, ws, gs) = (inp.x.shape(), inp.w.shape(), inp.g.shape());
    let (w_numel, cout) = (inp.w.numel(), ws[0]);
    let mut rec = W1Rec::default();
    let mut out = None;
    let mut waits_max = 0;
    for i in 0..(WARMUP + ITERS) {
        let c0 = counters();
        let t_all = Instant::now();
        let t = Instant::now();
        let x_dev = mem.upload(&inp.x).expect("x");
        let w_dev = mem.upload(&inp.w).expect("w");
        let g_dev = mem.upload(&inp.g).expect("g");
        let mut grad = mem.alloc_zeroed(&[w_numel]).expect("grad");
        let token = DispatchFailureCell::new();
        let xv = DeviceBufferView::new(&x_dev, 0, xs).expect("view");
        let wv = DeviceBufferView::new(&w_dev, 0, ws).expect("view");
        let gv = DeviceBufferView::new(&g_dev, 0, gs).expect("view");
        let upload = t.elapsed().as_secs_f64();
        let t = Instant::now();
        ops.conv2d_backward_weight_device_tracked(
            xv,
            gv,
            &inp.params,
            &mut grad,
            (0, None),
            &token,
        )
        .expect("dW");
        let encode_w = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let dx = ops
            .conv2d_backward_input_device_tracked(wv, gv, xs, &inp.params, &token)
            .expect("dX");
        let encode_x = t.elapsed().as_secs_f64();
        let c1 = counters();
        let t = Instant::now();
        let batches = ctx
            .synchronize_with_gpu_timestamps()
            .expect("commit + wait");
        let commit_wait = t.elapsed().as_secs_f64();
        let busy = gpu_secs(&batches);
        let t = Instant::now();
        let mut host = mem
            .download_many(&[&grad, &dx])
            .expect("download")
            .into_iter();
        assert!(token.take().is_none(), "dispatch 失敗");
        let (grad_h, dx_h) = (host.next().expect("grad"), host.next().expect("dx"));
        let readout = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let db = host_bias_grad(&inp.g, cout);
        let host_db = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let dw = grad_h.reshape(ws).expect("dw");
        let host_post = t.elapsed().as_secs_f64();
        let wall = t_all.elapsed().as_secs_f64();
        let waits = counters().wait_until_completed - c0.wait_until_completed;
        if i >= WARMUP {
            waits_max = waits_max.max(waits);
            rec.upload.push(upload);
            rec.encode_w.push(encode_w);
            rec.encode_x.push(encode_x);
            rec.commit_wait.push(commit_wait);
            rec.gpu_busy.push(busy);
            rec.readout.push(readout);
            rec.host_db.push(host_db);
            rec.host_post.push(host_post);
            rec.wall.push(wall);
        }
        out = Some(W1Out {
            grads: (dx_h, dw, db),
            dispatches: dispatches(&batches),
            batches: batches.len(),
            labels: label_json(&batches),
            label_seq: label_seq(&batches),
            waits_max: 0,
            encode_calls: c1.encode_calls - c0.encode_calls,
            command_buffers: c1.command_buffers - c0.command_buffers,
        });
    }
    let mut o = out.expect("非空");
    o.waits_max = waits_max;
    (rec, o)
}

const STAGES: [&str; 6] = [
    "im2col_x",
    "dw_gemm",
    "dw_reduce",
    "dx_reorder",
    "dx_gemm",
    "col2im",
];
/// dW のバッチ GEMM 1 encode のラベル（`gemm.rs::encode_strided_batched_prepared_tracked_with_kernel`）。
const BATCHED_LABEL: &str = "gemm_strided_batched";

#[derive(Default, Clone)]
struct StageRec {
    encode: Vec<f64>,
    commit_wait: Vec<f64>,
    gpu_busy: Vec<f64>,
    dispatches: usize,
    labels: Vec<&'static str>,
}

/// W2 の結果。`dw_batched` は dW がバッチ 1 encode 経路かどうか。
struct W2Out {
    recs: [StageRec; 6],
    grads: Grads,
    host_db: Vec<f64>,
    dw_batched: bool,
}

/// 6 段に分けて同期する再現。`ops.rs::conv2d_backward_{weight,input}_device_impl` の encode 列を同じ順で写す。
/// dX は C3 形が通る統合 GEMM 経路だけを写し、外れたら失敗させる。
fn run_w2(inp: &Inputs, ops: &MetalBackendOps) -> W2Out {
    let ctx = cached_context().expect("Metal context");
    let mem = ops.memory_ops().expect("MemoryOps");
    let ic = cached_im2col(&ctx).expect("im2col");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let (xs, ws, gs) = (inp.x.shape(), inp.w.shape(), inp.g.shape());
    let (w_numel, cout) = (inp.w.numel(), ws[0]);
    let mut recs: [StageRec; 6] = Default::default();
    let mut host_db = Vec::new();
    let mut last = None;
    let mut dw_batched = false;
    for i in 0..(WARMUP + ITERS) {
        let x_dev = mem.upload(&inp.x).expect("x");
        let w_dev = mem.upload(&inp.w).expect("w");
        let g_dev = mem.upload(&inp.g).expect("g");
        let grad = mem.alloc_zeroed(&[w_numel]).expect("grad");
        let token = DispatchFailureCell::new();
        let pw =
            plan_conv2d_backward_weight_device(spec(xs), spec(gs), &inp.params, w_numel, (0, None))
                .expect("plan w");
        let px =
            plan_conv2d_backward_input_device(spec(ws), spec(gs), xs, &inp.params).expect("plan x");
        assert!(
            pw.transpose_dims.is_none() && pw.db_reduce().is_none(),
            "本番の常駐経路は db を GPU に積まない"
        );
        let (x_b, w_b, g_b, grad_b) = (mbuf(&x_dev), mbuf(&w_dev), mbuf(&g_dev), mbuf(&grad));
        // 確保はすべて最初の encode より前（本番と同じ）。
        let col = MetalBuffer::alloc_uninit_pooled(&ctx, pw.col_numel).expect("col");
        let dw_full = MetalBuffer::alloc_uninit_pooled(&ctx, pw.dw_full_numel).expect("dw_full");
        let sg = px
            .simdgroup(ConvSimdgroupGate {
                apple7: ctx.caps().metal_apple7_supported,
                enabled: crate::conv_simdgroup_runtime::enabled(),
            })
            .expect("C3 形の dX が統合 GEMM 経路に乗らない");
        let (geo, c) = (&sg.geometry, &sg.gemm);
        let planned = gemm
            .plan_strided_tiled(
                &ctx,
                w_b.len(),
                c.a_offset,
                c.a_layout,
                geo.cout_cols_numel(),
                c.b_offset,
                c.b_layout,
                geo.col_numel(),
                c.m,
                c.n,
                c.k,
            )
            .expect("plan dx gemm");
        let g_cols = MetalBuffer::alloc_uninit_pooled(&ctx, geo.cout_cols_numel()).expect("g_cols");
        let d_col = MetalBuffer::alloc_uninit_pooled(&ctx, geo.col_numel()).expect("d_col");
        let dx_dev = mem.alloc_zeroed(&px.input_shape).expect("dx");
        let dx_b = mbuf(&dx_dev);
        let reorder = ic
            .prepare_conv_nchw_to_cols(
                g_b,
                sg.g_offset,
                &g_cols,
                ConvReorderShape {
                    n_batch: geo.n_batch,
                    cout: geo.cout,
                    k_g: geo.k_g,
                    p: geo.p,
                    col_ld: geo.col_ld,
                },
            )
            .expect("prepare g reorder");
        dw_batched = pw.dw_batch().is_some();

        let mut stage = |s: usize, f: &mut dyn FnMut()| {
            let t = Instant::now();
            f();
            let e = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let batches = ctx
                .synchronize_with_gpu_timestamps()
                .expect("commit + wait");
            let c = t.elapsed().as_secs_f64();
            let g = gpu_secs(&batches);
            assert!(token.take().is_none(), "dispatch 失敗 stage={}", STAGES[s]);
            if i >= WARMUP {
                recs[s].encode.push(e);
                recs[s].commit_wait.push(c);
                recs[s].gpu_busy.push(g);
            }
            recs[s].dispatches = dispatches(&batches);
            recs[s].labels = label_seq(&batches);
        };
        stage(0, &mut || {
            ic.encode_im2col_resident_tracked(&ctx, x_b, &col, &pw.col_dims, &token)
                .expect("im2col x");
        });
        stage(1, &mut || {
            if let Some(batch) = pw.dw_batch() {
                gemm.encode_strided_batched_prepared_tracked(
                    &ctx,
                    g_b,
                    &col,
                    &dw_full,
                    &batch,
                    Some(&token),
                )
                .expect("dw gemm");
            } else {
                for j in 0..pw.dw_call_count() {
                    let c = pw.dw_call(j);
                    gemm.encode_strided_bias_act_prepared_with_c_offset(
                        &ctx,
                        g_b,
                        c.a_offset,
                        c.a_layout,
                        &col,
                        c.b_offset,
                        c.b_layout,
                        None,
                        false,
                        &dw_full,
                        c.c_offset,
                        c.m,
                        c.n,
                        c.k,
                        Some(&token),
                    )
                    .expect("dw gemm");
                }
            }
        });
        stage(2, &mut || {
            let reduces = vec![(&dw_full, pw.dw_reduce())];
            gemm.encode_bias_grad_reduces_with_offsets(&ctx, grad_b, &reduces, Some(&token))
                .expect("reduce");
        });
        stage(3, &mut || {
            ic.encode_conv_nchw_to_cols_tracked(&ctx, &reorder, &token)
                .expect("dx reorder");
        });
        stage(4, &mut || {
            gemm.encode_strided_tiled_planned_tracked(
                &ctx,
                "conv_dx_simdgroup_gemm",
                &planned,
                w_b,
                &g_cols,
                &d_col,
                &token,
            )
            .expect("dx gemm");
        });
        stage(5, &mut || {
            ic.encode_col2im_kmajor_tracked(&ctx, &d_col, dx_b, &sg.dims, geo.col_ld, &token)
                .expect("col2im");
        });
        let mut host = mem
            .download_many(&[&grad, &dx_dev])
            .expect("download")
            .into_iter();
        let (grad_h, dx_h) = (host.next().expect("grad"), host.next().expect("dx"));
        let t = Instant::now();
        let db = host_bias_grad(&inp.g, cout);
        if i >= WARMUP {
            host_db.push(t.elapsed().as_secs_f64());
        }
        last = Some((dx_h, grad_h.reshape(ws).expect("dw"), db));
    }
    W2Out {
        recs,
        grads: last.expect("非空"),
        host_db,
        dw_batched,
    }
}

/// 小形状 `[8, 8] @ [8, 8]` の dispatch を `depth` 個積んで 1 回待つ（`depth = 1` が F0）。
/// 戻りは記録・バッチ数の最大。
fn run_floor(ops: &MetalBackendOps, depth: usize) -> (StageRec, usize) {
    let ctx = cached_context().expect("Metal context");
    let mem = ops.memory_ops().expect("MemoryOps");
    let t = |salt: usize| {
        Tensor::new(
            (0..64)
                .map(|i| ((i * 7 + salt) % 13) as f32 * 0.01)
                .collect(),
            &[8, 8],
        )
        .expect("tensor")
    };
    let (a, w) = (mem.upload(&t(1)).expect("a"), mem.upload(&t(2)).expect("w"));
    let shape = [8usize, 8];
    let mut rec = StageRec::default();
    let mut batches_max = 0;
    for i in 0..(WARMUP + ITERS) {
        let view = || DeviceBufferView::new(&w, 0, &shape).expect("view");
        let t0 = Instant::now();
        let mut h = ops
            .linear_forward_device(&a, view(), None, Activation::None)
            .expect("linear");
        for _ in 1..depth {
            h = ops
                .linear_forward_device(&h, view(), None, Activation::None)
                .expect("linear");
        }
        let e = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let b = ctx
            .synchronize_with_gpu_timestamps()
            .expect("commit + wait");
        let c = t1.elapsed().as_secs_f64();
        let g = gpu_secs(&b);
        let _ = mem.download(&h).expect("download");
        if i >= WARMUP {
            rec.encode.push(e);
            rec.commit_wait.push(c);
            rec.gpu_busy.push(g);
            rec.dispatches = dispatches(&b);
            batches_max = batches_max.max(b.len());
        }
    }
    (rec, batches_max)
}

fn host_fixed(r: &StageRec) -> f64 {
    let d: Vec<f64> = r
        .commit_wait
        .iter()
        .zip(&r.gpu_busy)
        .map(|(c, g)| c - g)
        .collect();
    us(&d)
}

fn emit_stage(k: usize, arm: &str, stage: &str, r: &StageRec, extra: &str) {
    emit(&format!(
        "{{\"task\":\"conv_bwd_wait_4921\",\"k\":{k},\"arm\":\"{arm}\",\"stage\":\"{stage}\",\"n\":{},\"encode_us\":{:.3},\"commit_wait_us\":{:.3},\"gpu_busy_us\":{:.3},\"host_fixed_us\":{:.3},\"dispatches\":{}{extra}}}",
        r.encode.len(),
        us(&r.encode),
        us(&r.commit_wait),
        us(&r.gpu_busy),
        host_fixed(r),
        r.dispatches
    ));
}

fn json_seq(v: &[&str]) -> String {
    let body: Vec<String> = v.iter().map(|l| format!("\"{l}\"")).collect();
    format!("[{}]", body.join(","))
}

/// 診断の段が本番の常駐経路とずれていないことを構造で検査する。
/// db は契約上 bit 一致するため、bit 一致だけでは経路（GPU／ホスト）の変更を検知できない。
fn assert_structure(k: usize, w0: &W0Out, o: &W1Out, w2: &W2Out) {
    let ctx = |m: &str| format!("本番の常駐経路と診断の段がずれた k={k}: {m}");
    let joined: Vec<&'static str> = w2.recs.iter().flat_map(|r| r.labels.clone()).collect();
    assert_eq!(
        joined,
        o.label_seq,
        "{}",
        ctx("W2 の段のラベル列の連結が W1 と一致しない")
    );
    assert_eq!(o.batches, 1, "{}", ctx("W1 のバッチが 1 でない"));
    assert_eq!(
        (w0.encode_calls_min, w0.encode_calls),
        (o.dispatches, o.dispatches),
        "{}",
        ctx("W0 の encode 数が W1 の dispatch 数と違う")
    );
    assert_eq!(o.encode_calls, o.dispatches, "{}", ctx("W1 の encode 数"));
    assert_eq!(
        w0.command_buffers,
        1,
        "{}",
        ctx("W0 のコマンドバッファ差分")
    );
    assert_eq!(o.command_buffers, 1, "{}", ctx("W1 のコマンドバッファ差分"));
    assert!(
        w2.dw_batched,
        "{}",
        ctx("C3 形の dW がバッチ GEMM（1 encode）に落ちない")
    );
    let want: [&str; 6] = [
        "im2col_resident",
        BATCHED_LABEL,
        "gemm_bias_grad_reduces",
        "conv_dx_nchw_to_cols",
        "conv_dx_simdgroup_gemm",
        "conv_dx_kmajor_col2im",
    ];
    for (s, r) in w2.recs.iter().enumerate() {
        assert_eq!(
            r.labels,
            vec![want[s]],
            "{}",
            ctx(&format!("段 {}", STAGES[s]))
        );
    }
}

fn run_k(k: usize) {
    let ops = MetalBackendOps::new();
    let inp = inputs(k);
    let mut order = ["w0", "w1", "w2"];
    if std::env::var("CONVBWD_4921_REVERSE").is_ok_and(|v| v == "1") {
        order.reverse();
    }
    let (mut w0, mut w1, mut w2) = (None, None, None);
    for arm in order {
        match arm {
            "w0" => w0 = Some(run_w0(&inp, &ops)),
            "w1" => w1 = Some(run_w1(&inp, &ops)),
            _ => w2 = Some(run_w2(&inp, &ops)),
        }
    }
    let w0 = w0.expect("w0");
    emit(&format!(
        "{{\"task\":\"conv_bwd_wait_4921\",\"k\":{k},\"arm\":\"w0\",\"n\":{},\"wall_us\":{:.3},\"wait_min\":{},\"wait_max\":{},\"command_buffers_max\":{},\"encode_calls_max\":{},\"encode_calls_min\":{}}}",
        w0.wall.len(),
        us(&w0.wall),
        w0.wait_min,
        w0.wait_max,
        w0.command_buffers,
        w0.encode_calls,
        w0.encode_calls_min
    ));
    let (rec, o) = w1.expect("w1");
    assert_same("W1", k, &o.grads, &w0.grads);
    let w2 = w2.expect("w2");
    assert_same("W2", k, &w2.grads, &w0.grads);
    assert_structure(k, &w0, &o, &w2);
    let hf: Vec<f64> = rec
        .commit_wait
        .iter()
        .zip(&rec.gpu_busy)
        .map(|(c, g)| c - g)
        .collect();
    emit(&format!(
        "{{\"task\":\"conv_bwd_wait_4921\",\"k\":{k},\"arm\":\"w1\",\"n\":{},\"upload_us\":{:.3},\"encode_w_us\":{:.3},\"encode_x_us\":{:.3},\"commit_wait_us\":{:.3},\"gpu_busy_us\":{:.3},\"host_fixed_us\":{:.3},\"readout_us\":{:.3},\"host_db_us\":{:.3},\"host_post_us\":{:.3},\"wall_us\":{:.3},\"dispatches\":{},\"batches\":{},\"autoflush\":{},\"waits_max\":{},\"encode_calls\":{},\"labels\":{},\"label_seq\":{}}}",
        rec.wall.len(),
        us(&rec.upload),
        us(&rec.encode_w),
        us(&rec.encode_x),
        us(&rec.commit_wait),
        us(&rec.gpu_busy),
        us(&hf),
        us(&rec.readout),
        us(&rec.host_db),
        us(&rec.host_post),
        us(&rec.wall),
        o.dispatches,
        o.batches,
        o.batches > 1,
        o.waits_max,
        o.encode_calls,
        o.labels,
        json_seq(&o.label_seq)
    ));
    for (s, r) in w2.recs.iter().enumerate() {
        emit_stage(
            k,
            "w2",
            STAGES[s],
            r,
            &format!(",\"label_seq\":{}", json_seq(&r.labels)),
        );
    }
    emit(&format!(
        "{{\"task\":\"conv_bwd_wait_4921\",\"k\":{k},\"arm\":\"w2\",\"stage\":\"host_db\",\"n\":{},\"wall_us\":{:.3}}}",
        w2.host_db.len(),
        us(&w2.host_db)
    ));
    let (f0, f0b) = run_floor(&ops, 1);
    emit_stage(k, "f0", "floor", &f0, &format!(",\"batches\":{f0b}"));
    let depth = o.dispatches.clamp(1, MAX_BATCH);
    let (f1, f1b) = run_floor(&ops, depth);
    emit_stage(
        k,
        "f1",
        "floor",
        &f1,
        &format!(",\"batches\":{f1b},\"depth\":{depth}"),
    );
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_wait_4921_k3() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_k(3);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_wait_4921_k5() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_k(5);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_wait_4921_k7() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_k(7);
}

// ---- #4889: 縮約段（gemm_bias_grad_reduce_f32）を dW 側と db 側に分けて測る ----

fn emit_4889(line: &str) {
    println!("{line}");
    if let Ok(p) = std::env::var("CONVBWD_4889_OUT") {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("出力 JSONL を開けない");
        writeln!(f, "{line}").expect("JSONL 書き込み");
    }
}

const REDUCE_LABEL: &str = "{\"gemm_bias_grad_reduces\":1}";

/// 1 つの縮約腕の記録。
#[derive(Default)]
struct ReduceRec {
    encode: Vec<f64>,
    commit_wait: Vec<f64>,
    gpu_busy: Vec<f64>,
    dispatches: usize,
    batches: usize,
}

impl ReduceRec {
    fn as_stage(&self) -> StageRec {
        StageRec {
            encode: self.encode.clone(),
            commit_wait: self.commit_wait.clone(),
            gpu_busy: self.gpu_busy.clone(),
            dispatches: self.dispatches,
            labels: Vec::new(),
        }
    }
}

/// `f`（encode）を 1 回流して同期し、バッチ数 1・ラベル 1 件・タイムスタンプ取得を assert して `rec` へ積む。
fn timed_reduce(
    ctx: &crate::context::MetalContext,
    arm: &str,
    record: bool,
    rec: &mut ReduceRec,
    f: &mut dyn FnMut(),
) {
    let t = Instant::now();
    f();
    let e = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let batches = ctx
        .synchronize_with_gpu_timestamps()
        .expect("commit + wait");
    let c = t.elapsed().as_secs_f64();
    let g = gpu_secs(&batches);
    assert_eq!(batches.len(), 1, "{arm}: バッチ数が 1 でない");
    assert_eq!(label_json(&batches), REDUCE_LABEL, "{arm}: ラベルが想定外");
    if record {
        rec.encode.push(e);
        rec.commit_wait.push(c);
        rec.gpu_busy.push(g);
        rec.dispatches = dispatches(&batches);
        rec.batches = batches.len();
    }
}

/// `shape` が Some なら縮約の形（行数＝直列鎖の長さ・列数＝スレッド数）も出す。
fn emit_reduce(k: usize, arm: &str, r: &ReduceRec, shape: Option<(usize, usize)>) {
    let sh = shape.map_or(String::new(), |(m, n)| {
        format!(
            ",\"m\":{m},\"n_cols\":{n},\"chain_len\":{m},\"threads\":{n},\"total_adds\":{}",
            m * n
        )
    });
    emit_4889(&format!(
        "{{\"task\":\"conv_bwd_reduce_split\",\"k\":{k},\"arm\":\"{arm}\",\"n\":{},\"encode_us\":{:.3},\"commit_wait_us\":{:.3},\"gpu_busy_us\":{:.3},\"host_fixed_us\":{:.3},\"dispatches\":{},\"batches\":{}{sh}}}",
        r.encode.len(),
        us(&r.encode),
        us(&r.commit_wait),
        us(&r.gpu_busy),
        host_fixed(&r.as_stage()),
        r.dispatches,
        r.batches,
    ));
}

/// host の db: `co` ごとに (n, p) 昇順で f64 へ逐次加算し、最後に 1 回 f32 へ落とす（rows 行順 n*P+p と同じ）。
fn host_db(
    g: &[f32],
    cout: usize,
    p: usize,
    n_batch: usize,
    co_range: std::ops::Range<usize>,
) -> Vec<f32> {
    co_range
        .map(|co| {
            let mut acc = 0.0f64;
            for n in 0..n_batch {
                let base = (n * cout + co) * p;
                for &v in &g[base..base + p] {
                    acc += f64::from(v);
                }
            }
            acc as f32
        })
        .collect()
}

fn host_db_par(g: &[f32], cout: usize, p: usize, n_batch: usize, threads: usize) -> Vec<f32> {
    let chunk = cout.div_ceil(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let r = (t * chunk).min(cout)..((t + 1) * chunk).min(cout);
                s.spawn(move || host_db(g, cout, p, n_batch, r))
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("host db thread"))
            .collect()
    })
}

fn bits_eq_slice(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn run_split_4889(k: usize) {
    let ops = MetalBackendOps::new();
    let inp = inputs(k);
    let ctx = cached_context().expect("Metal context");
    let mem = ops.memory_ops().expect("MemoryOps");
    let ic = cached_im2col(&ctx).expect("im2col");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let (xs, ws, gs) = (inp.x.shape(), inp.w.shape(), inp.g.shape());
    let (w_numel, cout) = (inp.w.numel(), ws[0]);

    // 参照値（本番）。
    let (_dx_ref, dw_ref, db_ref) =
        conv2d_backward_resident_unchecked(&ops, &inp.x, &inp.w, &inp.g, &inp.params, true)
            .expect("本番")
            .expect("常駐経路が Ok(None)");
    let db_ref = db_ref.expect("bias あり");
    let (dw_c, db_c) = (dw_ref.contiguous(), db_ref.contiguous());
    let dw_want = dw_c.as_slice().expect("連続").to_vec();
    let db_want = db_c.as_slice().expect("連続").to_vec();

    // 準備（計時しない）: im2col(x)・dW GEMM・転置 im2col(g)。
    let x_dev = mem.upload(&inp.x).expect("x");
    let g_dev = mem.upload(&inp.g).expect("g");
    let grad_dw = mem.alloc_zeroed(&[w_numel + cout]).expect("grad_dw");
    let grad_db = mem.alloc_zeroed(&[w_numel + cout]).expect("grad_db");
    let grad_both = mem.alloc_zeroed(&[w_numel + cout]).expect("grad_both");
    let token = DispatchFailureCell::new();
    let pw = plan_conv2d_backward_weight_device(
        spec(xs),
        spec(gs),
        &inp.params,
        w_numel + cout,
        (0, Some(w_numel)),
    )
    .expect("plan w");
    let (x_b, g_b) = (mbuf(&x_dev), mbuf(&g_dev));
    let col = MetalBuffer::alloc_uninit_pooled(&ctx, pw.col_numel).expect("col");
    let dw_full = MetalBuffer::alloc_uninit_pooled(&ctx, pw.dw_full_numel).expect("dw_full");
    let rows = MetalBuffer::alloc_uninit_pooled(&ctx, pw.rows_numel).expect("rows");
    let scratch = MetalBuffer::alloc_uninit_pooled(&ctx, cout).expect("scratch");
    ic.encode_im2col_resident_tracked(&ctx, x_b, &col, &pw.col_dims, &token)
        .expect("im2col x");
    for j in 0..pw.dw_call_count() {
        let c = pw.dw_call(j);
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx,
            g_b,
            c.a_offset,
            c.a_layout,
            &col,
            c.b_offset,
            c.b_layout,
            None,
            false,
            &dw_full,
            c.c_offset,
            c.m,
            c.n,
            c.k,
            Some(&token),
        )
        .expect("dw gemm");
    }
    ctx.synchronize_with_gpu_timestamps().expect("prep sync");
    // 転置も他の腕と同じ warmup + 計測回数で反復し、中央値を取る。
    let mut tr = Vec::new();
    for i in 0..(WARMUP + ITERS) {
        ic.encode_im2col_resident_tracked(
            &ctx,
            g_b,
            &rows,
            pw.transpose_dims.as_ref().expect("bias あり"),
            &token,
        )
        .expect("transpose im2col");
        let tb = ctx.synchronize_with_gpu_timestamps().expect("prep sync");
        if i >= WARMUP {
            tr.push(gpu_secs(&tb));
        }
        assert!(token.take().is_none(), "prep dispatch 失敗");
    }
    let transpose_us = us(&tr);

    let dw_call = pw.dw_reduce();
    let db_call = pw.db_reduce().expect("db");
    let m_db = db_call.layout.rows;
    let mut db_half = db_call;
    db_half.layout.rows = m_db / 2;
    db_half.out_offset = 0;
    let mut db_quarter = db_call;
    db_quarter.layout.rows = m_db / 4;
    db_quarter.out_offset = 0;

    let mut order = ["r_dw", "r_db", "r_both", "r_db_m2", "r_db_m4", "h_db"];
    if std::env::var("CONVBWD_4889_REVERSE").is_ok_and(|v| v == "1") {
        order.reverse();
    }
    let g_host = inp.g.contiguous();
    let g_slice = g_host.as_slice().expect("連続");
    let n_threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(cout);
    let mut recs: BTreeMap<&str, ReduceRec> = BTreeMap::new();
    let (mut h1, mut hp): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for i in 0..(WARMUP + ITERS) {
        let rec = i >= WARMUP;
        for arm in order {
            let mut one = |name: &'static str,
                           out: &MetalBuffer,
                           reduces: &[(&MetalBuffer, crate::conv_backward_model::ReduceCall)]| {
                let r = recs.entry(name).or_default();
                timed_reduce(&ctx, name, rec, r, &mut || {
                    gemm.encode_bias_grad_reduces_with_offsets(&ctx, out, reduces, Some(&token))
                        .expect("reduce");
                });
                assert!(token.take().is_none(), "{name}: dispatch 失敗");
            };
            match arm {
                "r_dw" => one("r_dw", mbuf(&grad_dw), &[(&dw_full, dw_call)]),
                "r_db" => one("r_db", mbuf(&grad_db), &[(&rows, db_call)]),
                "r_both" => one(
                    "r_both",
                    mbuf(&grad_both),
                    &[(&dw_full, dw_call), (&rows, db_call)],
                ),
                "r_db_m2" => one("r_db_m2", &scratch, &[(&rows, db_half)]),
                "r_db_m4" => one("r_db_m4", &scratch, &[(&rows, db_quarter)]),
                _ => {
                    // 後に走る側はキャッシュが温まるため、単一・並列の順を反復ごとに入れ替える。
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    let (mut t1, mut t2) = (0.0, 0.0);
                    for single in [i % 2 == 1, i % 2 == 0] {
                        let t = Instant::now();
                        if single {
                            a = host_db(g_slice, cout, L, N, 0..cout);
                            t1 = t.elapsed().as_secs_f64();
                        } else {
                            b = host_db_par(g_slice, cout, L, N, n_threads);
                            t2 = t.elapsed().as_secs_f64();
                        }
                    }
                    assert!(
                        bits_eq_slice(&a, &db_want),
                        "H_DB 単一が本番 db と bit 不一致"
                    );
                    assert!(
                        bits_eq_slice(&b, &db_want),
                        "H_DB 並列が本番 db と bit 不一致"
                    );
                    if rec {
                        h1.push(t1);
                        hp.push(t2);
                    }
                }
            }
        }
    }

    // bit 一致: 各腕が書いた範囲を参照値（本番）と比べる。
    let mut dl = mem
        .download_many(&[&grad_dw, &grad_db, &grad_both])
        .expect("download")
        .into_iter();
    let (h_dw, h_db, h_both) = (
        dl.next().expect("dw"),
        dl.next().expect("db"),
        dl.next().expect("both"),
    );
    let part = |t: &Tensor<f32>, off: usize, len: usize| -> Vec<f32> {
        t.contiguous().as_slice().expect("連続")[off..off + len].to_vec()
    };
    assert!(
        bits_eq_slice(&part(&h_dw, 0, w_numel), &dw_want),
        "R_DW の dW が本番と bit 不一致"
    );
    assert!(
        bits_eq_slice(&part(&h_db, w_numel, cout), &db_want),
        "R_DB の db が本番と bit 不一致"
    );
    assert!(
        bits_eq_slice(&part(&h_both, 0, w_numel), &dw_want),
        "R_BOTH の dW が本番と bit 不一致"
    );
    assert!(
        bits_eq_slice(&part(&h_both, w_numel, cout), &db_want),
        "R_BOTH の db が本番と bit 不一致"
    );
    assert!(
        dw_want.iter().chain(&db_want).all(|v| v.is_finite()),
        "非有限"
    );

    emit_4889(&format!(
        "{{\"task\":\"conv_bwd_reduce_split\",\"k\":{k},\"arm\":\"prep\",\"im2col_g_transpose_us\":{transpose_us:.3}}}"
    ));
    emit_reduce(
        k,
        "r_dw",
        &recs["r_dw"],
        Some((dw_call.layout.rows, dw_call.layout.cols)),
    );
    emit_reduce(k, "r_db", &recs["r_db"], Some((m_db, cout)));
    emit_reduce(k, "r_both", &recs["r_both"], None);
    emit_reduce(k, "r_db_m2", &recs["r_db_m2"], Some((m_db / 2, cout)));
    emit_reduce(k, "r_db_m4", &recs["r_db_m4"], Some((m_db / 4, cout)));
    emit_4889(&format!(
        "{{\"task\":\"conv_bwd_reduce_split\",\"k\":{k},\"arm\":\"h_db_1\",\"n\":{},\"wall_us\":{:.3},\"threads\":1}}",
        h1.len(),
        us(&h1)
    ));
    emit_4889(&format!(
        "{{\"task\":\"conv_bwd_reduce_split\",\"k\":{k},\"arm\":\"h_db_par\",\"n\":{},\"wall_us\":{:.3},\"threads\":{n_threads}}}",
        hp.len(),
        us(&hp)
    ));
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_reduce_split_4889_k3() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_split_4889(3);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_reduce_split_4889_k5() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_split_4889(5);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_reduce_split_4889_k7() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run_split_4889(7);
}
