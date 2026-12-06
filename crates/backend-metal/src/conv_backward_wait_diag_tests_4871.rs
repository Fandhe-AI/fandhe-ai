//! Mac mini の Metal で、常駐 conv 逆伝播の「最後の読み戻し待ち」を GPU 計算・固定費・転送・段別に分ける
//! record-only 診断（`docs/metal-conv-backward-tape-resident-design.md` §7・事前登録規則
//! `docs/perf/logs/conv-bwd-wait-split-4871/RULE.txt`）。
//!
//! # 配置理由
//! `synchronize_with_gpu_timestamps`（既定ビルドで `pub(crate)`）・同期カウンタ・各 `encode_*` が crate 内部面のため、
//! `resident_chain_breakdown_diag_tests_3612` と同じく兄弟モジュールに置く。`#[cfg(test)]`・`#[ignore]` で lib には
//! 入らず本番経路は変わらない。facade は dev-dependency にしない（`cached_context` の singleton が分かれるため）。
//!
//! # 腕（C3 形 N=64・Cin=64・Cout=128・L=256、k∈{3,5,7}、bias あり）
//! - **W0**: 本番 `conv2d_backward_resident_unchecked` の wall と同期回数（定常で 1。hard）。
//! - **W1**: W0 と同じ部品列を再現し、待ちの前に `synchronize_with_gpu_timestamps` で GPU 時間を取る。
//! - **W2**: encode 列を 6 段（im2col(x)・dW GEMM・転置 im2col(g)・縮約・dX GEMM・col2im）に分け、段ごとに同期する。
//! - **F0／F1**: 小 dispatch 1 個／W1 と同数のバッチの commit・待ちの固定費の床。
//!
//! 値の大小は assert しない。hard 条件（同期 1 回・タイムスタンプ取得・W1／W2 が W0 と bit 一致・有限）だけ assert する。
//! JSONL を環境変数 `CONVBWD_4871_OUT` のパスへ追記する（未設定なら stdout のみ）。腕の順序は
//! `CONVBWD_4871_REVERSE=1` で反転する。
//!
//! 実機実行: `cargo test --release -p fandhe-ai-backend-metal --lib conv_backward_wait_diag_tests_4871 -- --ignored --nocapture --test-threads=1`

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::conv_backward_resident::conv2d_backward_resident_unchecked;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DispatchFailureCell, Tensor, conv2d_out_shape,
};

use crate::buffer::MetalBuffer;
use crate::context::BatchGpuTimestamps;
use crate::context_cache::{cached_context, cached_gemm, cached_im2col};
use crate::conv_backward_model::{
    plan_conv2d_backward_input_device, plan_conv2d_backward_weight_device,
};
use crate::conv_forward_model::ViewSpec;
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
    if let Ok(p) = std::env::var("CONVBWD_4871_OUT") {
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

/// 連結 grad `[dW | db]` と dX を `(dx, dw, db)` へ分ける（本番と同じホスト後処理）。
fn split_grads(grad_h: &Tensor<f32>, dx: Tensor<f32>, w_shape: &[usize]) -> Grads {
    let gc = grad_h.contiguous();
    let v = gc.as_slice().expect("連続");
    let wn: usize = w_shape.iter().product();
    let dw = Tensor::new(v[..wn].to_vec(), w_shape).expect("dw");
    let db = Tensor::new(v[wn..].to_vec(), &[w_shape[0]]).expect("db");
    (dx, dw, db)
}

struct W0Out {
    grads: Grads,
    wall: Vec<f64>,
    wait_min: usize,
    wait_max: usize,
    command_buffers: usize,
    encode_calls: usize,
}

fn run_w0(inp: &Inputs, ops: &MetalBackendOps) -> W0Out {
    let (mut wall, mut last) = (Vec::new(), None);
    let (mut wait_min, mut wait_max, mut command_buffers, mut encode_calls) = (usize::MAX, 0, 0, 0);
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
    }
}

#[derive(Default)]
struct W1Rec {
    upload: Vec<f64>,
    encode_w: Vec<f64>,
    encode_x: Vec<f64>,
    commit_wait: Vec<f64>,
    gpu_busy: Vec<f64>,
    readout: Vec<f64>,
    host_post: Vec<f64>,
    wall: Vec<f64>,
}

/// W1 の dispatch 数・バッチ数・ラベル別件数（最終反復）と出力。
struct W1Out {
    grads: Grads,
    dispatches: usize,
    batches: usize,
    labels: String,
    waits_max: usize,
}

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
        let mut grad = mem.alloc_zeroed(&[w_numel + cout]).expect("grad");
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
            (0, Some(w_numel)),
            &token,
        )
        .expect("dW");
        let encode_w = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let dx = ops
            .conv2d_backward_input_device_tracked(wv, gv, xs, &inp.params, &token)
            .expect("dX");
        let encode_x = t.elapsed().as_secs_f64();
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
        let grads = split_grads(&grad_h, dx_h, ws);
        let host_post = t.elapsed().as_secs_f64();
        let wall = t_all.elapsed().as_secs_f64();
        let c1 = counters();
        let waits = c1.wait_until_completed - c0.wait_until_completed;
        if i >= WARMUP {
            waits_max = waits_max.max(waits);
            rec.upload.push(upload);
            rec.encode_w.push(encode_w);
            rec.encode_x.push(encode_x);
            rec.commit_wait.push(commit_wait);
            rec.gpu_busy.push(busy);
            rec.readout.push(readout);
            rec.host_post.push(host_post);
            rec.wall.push(wall);
        }
        out = Some(W1Out {
            grads,
            dispatches: dispatches(&batches),
            batches: batches.len(),
            labels: label_json(&batches),
            waits_max: 0,
        });
    }
    let mut o = out.expect("非空");
    o.waits_max = waits_max;
    (rec, o)
}

const STAGES: [&str; 6] = [
    "im2col_x",
    "dw_gemm",
    "im2col_g_transpose",
    "bias_dw_reduce",
    "dx_gemm",
    "col2im",
];

#[derive(Default, Clone)]
struct StageRec {
    encode: Vec<f64>,
    commit_wait: Vec<f64>,
    gpu_busy: Vec<f64>,
    dispatches: usize,
}

/// 6 段に分けて同期する再現。`ops.rs::conv2d_backward_{weight,input}_device_impl` の encode 列を同じ順で写す。
fn run_w2(inp: &Inputs, ops: &MetalBackendOps) -> ([StageRec; 6], Grads) {
    let ctx = cached_context().expect("Metal context");
    let mem = ops.memory_ops().expect("MemoryOps");
    let ic = cached_im2col(&ctx).expect("im2col");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let (xs, ws, gs) = (inp.x.shape(), inp.w.shape(), inp.g.shape());
    let (w_numel, cout) = (inp.w.numel(), ws[0]);
    let mut recs: [StageRec; 6] = Default::default();
    let mut last = None;
    for i in 0..(WARMUP + ITERS) {
        let x_dev = mem.upload(&inp.x).expect("x");
        let w_dev = mem.upload(&inp.w).expect("w");
        let g_dev = mem.upload(&inp.g).expect("g");
        let grad = mem.alloc_zeroed(&[w_numel + cout]).expect("grad");
        let token = DispatchFailureCell::new();
        let pw = plan_conv2d_backward_weight_device(
            spec(xs),
            spec(gs),
            &inp.params,
            w_numel + cout,
            (0, Some(w_numel)),
        )
        .expect("plan w");
        let px =
            plan_conv2d_backward_input_device(spec(ws), spec(gs), xs, &inp.params).expect("plan x");
        let (x_b, w_b, g_b, grad_b) = (mbuf(&x_dev), mbuf(&w_dev), mbuf(&g_dev), mbuf(&grad));
        // 確保はすべて最初の encode より前（本番と同じ）。
        let col = MetalBuffer::alloc_uninit_pooled(&ctx, pw.col_numel).expect("col");
        let dw_full = MetalBuffer::alloc_uninit_pooled(&ctx, pw.dw_full_numel).expect("dw_full");
        let rows = MetalBuffer::alloc_uninit_pooled(&ctx, pw.rows_numel).expect("rows");
        let d_col = MetalBuffer::alloc_uninit_pooled(&ctx, px.col_numel).expect("d_col");
        let dx_dev = mem.alloc_zeroed(&px.input_shape).expect("dx");
        let dx_b = mbuf(&dx_dev);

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
                recs[s].dispatches = dispatches(&batches);
            }
        };
        stage(0, &mut || {
            ic.encode_im2col_resident_tracked(&ctx, x_b, &col, &pw.col_dims, &token)
                .expect("im2col x");
        });
        stage(1, &mut || {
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
        });
        stage(2, &mut || {
            let td = pw.transpose_dims.as_ref().expect("bias あり");
            ic.encode_im2col_resident_tracked(&ctx, g_b, &rows, td, &token)
                .expect("transpose im2col");
        });
        stage(3, &mut || {
            let reduces = vec![
                (&dw_full, pw.dw_reduce()),
                (&rows, pw.db_reduce().expect("db")),
            ];
            gemm.encode_bias_grad_reduces_with_offsets(&ctx, grad_b, &reduces, Some(&token))
                .expect("reduce");
        });
        stage(4, &mut || {
            for j in 0..px.call_count() {
                let c = px.call(j);
                gemm.encode_strided_bias_act_prepared_with_c_offset(
                    &ctx,
                    w_b,
                    c.a_offset,
                    c.a_layout,
                    g_b,
                    c.b_offset,
                    c.b_layout,
                    None,
                    false,
                    &d_col,
                    c.c_offset,
                    c.m,
                    c.n,
                    c.k,
                    Some(&token),
                )
                .expect("dx gemm");
            }
        });
        stage(5, &mut || {
            ic.encode_col2im_resident_tracked(&ctx, &d_col, dx_b, &px.dims, &token)
                .expect("col2im");
        });
        let mut host = mem
            .download_many(&[&grad, &dx_dev])
            .expect("download")
            .into_iter();
        let (grad_h, dx_h) = (host.next().expect("grad"), host.next().expect("dx"));
        last = Some(split_grads(&grad_h, dx_h, ws));
    }
    (recs, last.expect("非空"))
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
        "{{\"task\":\"conv_bwd_wait\",\"k\":{k},\"arm\":\"{arm}\",\"stage\":\"{stage}\",\"n\":{},\"encode_us\":{:.3},\"commit_wait_us\":{:.3},\"gpu_busy_us\":{:.3},\"host_fixed_us\":{:.3},\"dispatches\":{}{extra}}}",
        r.encode.len(),
        us(&r.encode),
        us(&r.commit_wait),
        us(&r.gpu_busy),
        host_fixed(r),
        r.dispatches
    ));
}

fn run_k(k: usize) {
    let ops = MetalBackendOps::new();
    let inp = inputs(k);
    let mut order = ["w0", "w1", "w2"];
    if std::env::var("CONVBWD_4871_REVERSE").is_ok_and(|v| v == "1") {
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
        "{{\"task\":\"conv_bwd_wait\",\"k\":{k},\"arm\":\"w0\",\"n\":{},\"wall_us\":{:.3},\"wait_min\":{},\"wait_max\":{},\"command_buffers_max\":{},\"encode_calls_max\":{}}}",
        w0.wall.len(),
        us(&w0.wall),
        w0.wait_min,
        w0.wait_max,
        w0.command_buffers,
        w0.encode_calls
    ));
    let (rec, o) = w1.expect("w1");
    assert_same("W1", k, &o.grads, &w0.grads);
    let hf: Vec<f64> = rec
        .commit_wait
        .iter()
        .zip(&rec.gpu_busy)
        .map(|(c, g)| c - g)
        .collect();
    emit(&format!(
        "{{\"task\":\"conv_bwd_wait\",\"k\":{k},\"arm\":\"w1\",\"n\":{},\"upload_us\":{:.3},\"encode_w_us\":{:.3},\"encode_x_us\":{:.3},\"commit_wait_us\":{:.3},\"gpu_busy_us\":{:.3},\"host_fixed_us\":{:.3},\"readout_us\":{:.3},\"host_post_us\":{:.3},\"wall_us\":{:.3},\"dispatches\":{},\"batches\":{},\"autoflush\":{},\"waits_max\":{},\"labels\":{}}}",
        rec.wall.len(),
        us(&rec.upload),
        us(&rec.encode_w),
        us(&rec.encode_x),
        us(&rec.commit_wait),
        us(&rec.gpu_busy),
        us(&hf),
        us(&rec.readout),
        us(&rec.host_post),
        us(&rec.wall),
        o.dispatches,
        o.batches,
        o.batches > 1,
        o.waits_max,
        o.labels
    ));
    let (recs, g2) = w2.expect("w2");
    assert_same("W2", k, &g2, &w0.grads);
    for (s, r) in recs.iter().enumerate() {
        emit_stage(k, "w2", STAGES[s], r, "");
    }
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
fn conv_bwd_wait_4871_k3() {
    run_k(3);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_wait_4871_k5() {
    run_k(5);
}

#[test]
#[ignore = "Metal 実機（Mac mini）依存の record-only 診断。CI では実行しない"]
fn conv_bwd_wait_4871_k7() {
    run_k(7);
}
