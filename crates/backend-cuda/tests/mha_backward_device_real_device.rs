//! `CudaBackendOps::multihead_attention_backward_device_tracked`（常駐チェーンの MultiheadAttention
//! backward）の実機必須テスト（イシュー #4579。親 #4508。
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §21.10）。forward の同名テスト
//! （`mha_forward_device_real_device.rs`）・Metal 版（`backend-metal/tests/mha_backward_device_real_device.rs`）と同型。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test mha_backward_device_real_device -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # 判定
//! 比較先は**同一デバイス（CUDA）の Tape 経路**（`MultiheadAttentionVars::forward` から
//! `loss = Σ(y * upstream)` を作り `Tape::backward`）で得た 8 本のパラメータ勾配と x の勾配。チェーンの
//! 部品は共有しない。同じ入力・同じ重みで `to_bits()` の完全一致（NaN はクラス一致）を比べる。
//! **bit 不一致が出ても本ファイルでは REQ-2 の統一複合判定へ切り替えない**（実測値を記録して所有者へ
//! 戻す。tolerance・baseline は不変）。ローカル GPU での参考実行は「実機検証済み」とは扱わない
//! （GB10 の正式な記録は #4509）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, MhaBackwardGradOffsets, MhaForwardDeviceParams,
    Tensor,
};

const SENTINEL: f32 = 0.125;

fn ops() -> CudaBackendOps {
    CudaBackendOps::new(0)
}

/// 共有 context を使うため、ファイル内のテストを直列化する。
fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn dev(o: &CudaBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    o.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(o: &CudaBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    o.memory_ops()
        .unwrap()
        .download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn same(x: &f32, y: &f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    let bad: Vec<usize> = (0..a.len()).filter(|&i| !same(&a[i], &b[i])).collect();
    assert!(
        bad.is_empty(),
        "{what}: {} mismatches, first at {:?} ({} vs {})",
        bad.len(),
        bad.first(),
        bad.first().map_or(0.0, |&i| a[i]),
        bad.first().map_or(0.0, |&i| b[i]),
    );
}

/// 決定的な擬似乱数列（xorshift。`[-0.5, 0.5)`）。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// 4 本の射影の重み（`[E, E]`）と bias（`[E]`）の生データ。
struct Weights {
    w: [Vec<f32>; 4],
    b: Option<[Vec<f32>; 4]>,
}

fn weights(e: usize, bias: bool, seed: u64) -> Weights {
    Weights {
        w: [0, 1, 2, 3].map(|i| fill(seed + i, e * e)),
        b: bias.then(|| [0, 1, 2, 3].map(|i| fill(seed + 10 + i, e))),
    }
}

/// 同一デバイスの Tape の逆伝播。戻り値は `(dx, [dWq, dWk, dWv, dWo], Option<[dbq, dbk, dbv, dbo]>)`。
#[allow(clippy::type_complexity)]
fn tape_backward(
    x: &[f32],
    up: &[f32],
    wt: &Weights,
    (b, l, e, h): (usize, usize, usize, usize),
) -> (Vec<f32>, [Vec<f32>; 4], Option<[Vec<f32>; 4]>) {
    let tape = Tape::new_with_ops(Box::new(ops()));
    let lin = |i: usize| LinearVars {
        weight: tape.var(&Tensor::new(wt.w[i].clone(), &[e, e]).unwrap()),
        bias: wt
            .b
            .as_ref()
            .map(|bs| tape.var(&Tensor::new(bs[i].clone(), &[e]).unwrap())),
    };
    let lins = [lin(0), lin(1), lin(2), lin(3)];
    let weight_vars: Vec<_> = lins.iter().map(|l| l.weight).collect();
    let bias_vars: Vec<_> = lins.iter().map(|l| l.bias).collect();
    let [l0, l1, l2, l3] = lins;
    let mha = MultiheadAttentionVars::new(h, l0, l1, l2, l3).unwrap();
    let xv = tape.var(&Tensor::new(x.to_vec(), &[b, l, e]).unwrap());
    let upv = tape.var_no_grad(&Tensor::new(up.to_vec(), &[b, l, e]).unwrap());
    let y = mha.forward(&xv, &xv, &xv, None, false).unwrap();
    let loss = y.mul(&upv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| -> Vec<f32> {
        grads
            .get(v)
            .unwrap()
            .expect("勾配がある")
            .contiguous()
            .as_slice()
            .unwrap()
            .to_vec()
    };
    let dw = [0, 1, 2, 3].map(|i| get(&weight_vars[i]));
    let db = bias_vars[0]
        .is_some()
        .then(|| [0, 1, 2, 3].map(|i| get(bias_vars[i].as_ref().unwrap())));
    (get(&xv), dw, db)
}

/// 4 本の重み・bias を 1 本の連結バッファへ詰める（先頭に `pad` 要素の余白）。
fn packed(
    o: &CudaBackendOps,
    wt: &Weights,
    pad: usize,
) -> (DeviceBuffer<f32>, [usize; 4], Option<[usize; 4]>) {
    let mut flat = vec![0.25f32; pad];
    let mut w_off = [0; 4];
    for (i, w) in wt.w.iter().enumerate() {
        w_off[i] = flat.len();
        flat.extend_from_slice(w);
    }
    let b_off = wt.b.as_ref().map(|bs| {
        let mut off = [0; 4];
        for (i, b) in bs.iter().enumerate() {
            off[i] = flat.len();
            flat.extend_from_slice(b);
        }
        off
    });
    let n = flat.len();
    (dev(o, &flat, &[n]), w_off, b_off)
}

fn params_of<'a>(
    buf: &'a DeviceBuffer<f32>,
    w_off: [usize; 4],
    b_off: Option<[usize; 4]>,
    shapes: &'a ([usize; 2], [usize; 1]),
    h: usize,
) -> MhaForwardDeviceParams<'a> {
    let w = |i: usize| DeviceBufferView::new(buf, w_off[i], &shapes.0).unwrap();
    let b = |i: usize| b_off.map(|o| DeviceBufferView::new(buf, o[i], &shapes.1).unwrap());
    MhaForwardDeviceParams {
        q_weight: w(0),
        q_bias: b(0),
        k_weight: w(1),
        k_bias: b(1),
        v_weight: w(2),
        v_bias: b(2),
        out_weight: w(3),
        out_bias: b(3),
        num_heads: h,
    }
}

/// 勾配連結バッファの配置（先頭・各区間の間に使わない領域を置く）。
fn grad_layout(e: usize, bias: bool) -> (MhaBackwardGradOffsets, usize) {
    let stride = e * e + 3;
    let w = [2, 2 + stride, 2 + 2 * stride, 2 + 3 * stride];
    let b_base = 2 + 4 * stride;
    let b = bias.then(|| [0, 1, 2, 3].map(|i| b_base + i * (e + 2)));
    let len = b_base + 4 * (e + 2) + 5;
    (
        MhaBackwardGradOffsets {
            q_weight: w[0],
            q_bias: b.map(|b| b[0]),
            k_weight: w[1],
            k_bias: b.map(|b| b[1]),
            v_weight: w[2],
            v_bias: b.map(|b| b[2]),
            out_weight: w[3],
            out_bias: b.map(|b| b[3]),
        },
        len,
    )
}

fn check_case(b: usize, l: usize, e: usize, h: usize, bias: bool, pad: usize, tricky: bool) {
    let o = ops();
    let seed = (b * 31 + l * 7 + e) as u64;
    let mut x = fill(1 + seed, b * l * e);
    let mut up = fill(900 + seed, b * l * e);
    if tricky {
        // NaN・±inf・±0・非正規化数・大きな値（upstream 側）。
        let n = up.len();
        up[0] = f32::NAN;
        if n > 3 {
            up[1] = f32::INFINITY;
            up[2] = -0.0;
            up[3] = 1e-40;
        }
        x[0] = -0.0;
        up[n - 1] = 3e19;
    }
    let wt = weights(e, bias, 100 + (e + h) as u64);
    let (want_dx, want_dw, want_db) = tape_backward(&x, &up, &wt, (b, l, e, h));

    let (buf, w_off, b_off) = packed(&o, &wt, pad);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let xb = dev(&o, &x, &[b, l, e]);
    let ub = dev(&o, &up, &[b, l, e]);
    let (offsets, glen) = grad_layout(e, bias);
    let mut grads = dev(&o, &vec![SENTINEL; glen], &[glen]);
    let token = DispatchFailureCell::new();
    let dx = o
        .multihead_attention_backward_device_tracked(
            &xb, &ub, &params, &mut grads, &offsets, &token,
        )
        .unwrap();
    assert_eq!(dx.shape(), &[b, l, e]);
    let got_dx = read(&o, &dx);
    let got_grads = read(&o, &grads);
    assert!(token.take().is_none(), "dispatch failure");

    let tag = format!("(b={b},l={l},e={e},h={h},bias={bias},pad={pad},tricky={tricky})");
    assert_bits(&got_dx, &want_dx, &format!("{tag} dx"));
    let mut expect = vec![SENTINEL; glen];
    let w_dst = [
        offsets.q_weight,
        offsets.k_weight,
        offsets.v_weight,
        offsets.out_weight,
    ];
    for i in 0..4 {
        expect[w_dst[i]..w_dst[i] + e * e].copy_from_slice(&want_dw[i]);
    }
    if let Some(db) = &want_db {
        let b_dst = [
            offsets.q_bias,
            offsets.k_bias,
            offsets.v_bias,
            offsets.out_bias,
        ];
        for i in 0..4 {
            let off = b_dst[i].unwrap();
            expect[off..off + e].copy_from_slice(&db[i]);
        }
    }
    // 8 区間は Tape と bit 一致し、使わない領域は番兵のまま。
    assert_bits(&got_grads, &expect, &format!("{tag} grads"));
}

#[test]
#[ignore = "requires a CUDA device"]
fn matches_tape_bit_for_bit_over_shapes_and_bias() {
    let _g = serialize();
    for (b, l, e, h) in [
        (2, 5, 8, 2),
        (1, 1, 4, 1),
        (3, 7, 12, 3),
        (2, 4, 6, 6), // Dh = 1
        (2, 9, 16, 1),
        (4, 16, 32, 4),
        (2, 5, 10, 2),
        (1, 6, 9, 3),
        (1, 40, 16, 4), // L > 32
        (2, 8, 16, 2),
    ] {
        for bias in [true, false] {
            check_case(b, l, e, h, bias, 0, false);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn matches_tape_with_unaligned_weight_offsets_and_special_values() {
    let _g = serialize();
    for pad in [1usize, 3] {
        check_case(2, 5, 8, 2, true, pad, false);
        check_case(2, 6, 12, 3, false, pad, false);
    }
    check_case(2, 5, 8, 2, true, 0, true);
    check_case(2, 4, 6, 3, false, 0, true);
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejections_leave_grads_untouched() {
    let _g = serialize();
    let o = ops();
    let (b, l, e, h) = (2, 3, 8, 2);
    let wt = weights(e, true, 11);
    let (buf, w_off, b_off) = packed(&o, &wt, 0);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    let x = dev(&o, &fill(1, b * l * e), &[b, l, e]);
    let up = dev(&o, &fill(2, b * l * e), &[b, l, e]);
    let (good, glen) = grad_layout(e, true);
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let token = DispatchFailureCell::new();

    let run = |offsets: &MhaBackwardGradOffsets, grads_len: usize, up: &DeviceBuffer<f32>| {
        let mut grads = dev(&o, &vec![SENTINEL; grads_len], &[grads_len]);
        let r = o.multihead_attention_backward_device_tracked(
            &x, up, &params, &mut grads, offsets, &token,
        );
        (r, read(&o, &grads))
    };
    let untouched =
        |g: &[f32]| assert!(g.iter().all(|v| *v == SENTINEL), "grads must be untouched");

    // 範囲外（バッファが短い）。
    let (r, g) = run(&good, glen - 8, &up);
    assert!(
        matches!(r, Err(BackendError::InvalidArgument(_))),
        "{:?}",
        r.err()
    );
    untouched(&g);
    // 区間の重なり。
    let mut overlap = good;
    overlap.k_weight = overlap.q_weight + 1;
    let (r, g) = run(&overlap, glen, &up);
    assert!(
        matches!(r, Err(BackendError::InvalidArgument(_))),
        "{:?}",
        r.err()
    );
    untouched(&g);
    // bias offset の一部欠落。
    let mut mixed = good;
    mixed.v_bias = None;
    let (r, g) = run(&mixed, glen, &up);
    assert!(
        matches!(r, Err(BackendError::InvalidArgument(_))),
        "{:?}",
        r.err()
    );
    untouched(&g);
    // upstream の shape 不一致。
    let bad_up = dev(&o, &fill(2, b * l * e), &[b * l, e]);
    let (r, g) = run(&good, glen, &bad_up);
    assert!(
        matches!(r, Err(BackendError::ShapeMismatch(_))),
        "{:?}",
        r.err()
    );
    untouched(&g);
    // 空の系列は確保版へ任せる `Unsupported`。
    let empty = dev(&o, &[], &[b, 0, e]);
    let mut grads = dev(&o, &vec![SENTINEL; glen], &[glen]);
    let r = o.multihead_attention_backward_device_tracked(
        &empty, &empty, &params, &mut grads, &good, &token,
    );
    assert!(
        matches!(r, Err(BackendError::Unsupported(_))),
        "{:?}",
        r.err()
    );
    untouched(&read(&o, &grads));
}

#[test]
#[ignore = "requires a CUDA device"]
fn repeated_calls_with_changing_shapes_reuse_and_grow_the_workspace() {
    let _g = serialize();
    // 小 → 大（拡張）→ 小（短いバッチが先頭のビューを使う）を同じプロセス・同じストリームで繰り返す。
    for (b, l, e, h) in [
        (1, 3, 8, 2),
        (3, 9, 8, 2),
        (1, 3, 8, 2),
        (2, 5, 8, 2),
        (3, 9, 8, 2),
    ] {
        check_case(b, l, e, h, true, 0, false);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn comparison_is_sensitive_to_the_upstream() {
    let _g = serialize();
    // 比較が空振りでないこと: upstream を 1 要素変えた Tape とは一致しない。
    let o = ops();
    let (b, l, e, h) = (2, 5, 8, 2);
    let x = fill(7, b * l * e);
    let up = fill(8, b * l * e);
    let mut other = up.clone();
    other[3] += 0.125;
    let wt = weights(e, true, 5);
    let (want_dx, ..) = tape_backward(&x, &other, &wt, (b, l, e, h));
    let (buf, w_off, b_off) = packed(&o, &wt, 0);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let (offsets, glen) = grad_layout(e, true);
    let mut grads = dev(&o, &vec![SENTINEL; glen], &[glen]);
    let token = DispatchFailureCell::new();
    let dx = o
        .multihead_attention_backward_device_tracked(
            &dev(&o, &x, &[b, l, e]),
            &dev(&o, &up, &[b, l, e]),
            &params,
            &mut grads,
            &offsets,
            &token,
        )
        .unwrap();
    let got = read(&o, &dx);
    let bad = got
        .iter()
        .zip(&want_dx)
        .filter(|(a, b)| !same(a, b))
        .count();
    assert!(bad > 0, "a perturbed upstream must change dx");
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejects_unprepared_scale_without_changing_anything() {
    let _g = serialize();
    // Dh = 7 の `1/sqrt(7)` は本ファイルのほかのケースでは準備しない。
    let o = ops();
    let (b, l, e, h) = (1, 2, 14, 2);
    let wt = weights(e, true, 9);
    let (buf, w_off, b_off) = packed(&o, &wt, 0);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    let x = dev(&o, &fill(3, b * l * e), &[b, l, e]);
    let up = dev(&o, &fill(4, b * l * e), &[b, l, e]);
    let (offsets, glen) = grad_layout(e, true);
    let mut grads = dev(&o, &vec![SENTINEL; glen], &[glen]);
    let token = DispatchFailureCell::new();
    let r = o.multihead_attention_backward_device_tracked(
        &x, &up, &params, &mut grads, &offsets, &token,
    );
    assert!(
        matches!(r, Err(BackendError::InvalidArgument(_))),
        "{:?}",
        r.err()
    );
    assert!(read(&o, &grads).iter().all(|v| *v == SENTINEL));
    // 準備したあとは通る。
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let dx = o
        .multihead_attention_backward_device_tracked(&x, &up, &params, &mut grads, &offsets, &token)
        .unwrap();
    assert_eq!(dx.shape(), &[b, l, e]);
}
