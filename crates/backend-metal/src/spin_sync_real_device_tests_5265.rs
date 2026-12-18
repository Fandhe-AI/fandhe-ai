//! `synchronize_spin`（status の spin で cb の完了を待つ同期）の実機確認（`#[ignore]`）。判定は bit 一致で tolerance は使わない。
//!
//! 本物の `MTLCommandBufferStatus::Error` は安全に起こせないため、cb の失敗の確認は既存の試験と同じ不正入力
//! （CE の不正 target。cb は成功し status の束が token へ `InvalidArgument` を立てる）で、`synchronize` と同じ結果になることを見る。
//! 実機で `status == Error` の分岐は踏まない（確認の尾は `synchronize` と共通の同じコード）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib spin_sync_real_device_tests_5265 -- --ignored --nocapture --test-threads=1`

use std::time::Duration;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, BackendOps, DispatchFailureCell, Tensor};

use crate::context::MetalContext;
use crate::context_cache;
use crate::ops::MetalBackendOps;
use crate::test_gpu_lock;

fn up(ops: &MetalBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data, shape).unwrap())
        .expect("upload")
}

/// 完了済みの状態で読む（呼び出し前に `synchronize` 済みであること）。
fn down(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    let t = ops
        .memory_ops()
        .expect("memory_ops")
        .download(b)
        .expect("download");
    t.contiguous().as_slice().unwrap().to_vec()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn input(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31) % 101) as f32 * 0.037 - 1.8)
        .collect()
}

/// tanh を `depth` 段つなぐ encode（待たない）。`depth` が大きいほど 1 本の cb が長くなる。
fn encode_tanh_chain(
    ops: &MetalBackendOps,
    src: &DeviceBuffer<f32>,
    depth: usize,
) -> DeviceBuffer<f32> {
    let token = DispatchFailureCell::new();
    let n = src.numel();
    let shape: &[usize] = &[n];
    let mut cur = ops
        .activation_forward_device_tracked(
            Activation::Tanh,
            DeviceBufferView::new(src, 0, shape).expect("view"),
            &token,
        )
        .expect("tanh");
    for _ in 1..depth {
        cur = ops
            .activation_forward_device_tracked(
                Activation::Tanh,
                DeviceBufferView::new(&cur, 0, shape).expect("view"),
                &token,
            )
            .expect("tanh");
    }
    assert!(token.take().is_none());
    cur
}

fn ctx() -> std::sync::Arc<MetalContext> {
    context_cache::cached_context().expect("ctx")
}

/// 待ち方ごとに chain を積んで同期し、出力のビット列と診断カウンタの差を返す。
struct Run {
    out: Vec<u32>,
    waits: usize,
    spin_waits: usize,
    spin_fallbacks: usize,
}

fn run_chain(depth: usize, n: usize, sync: impl FnOnce(&MetalContext)) -> Run {
    let ops = MetalBackendOps::new();
    let c = ctx();
    c.synchronize().expect("drain");
    let x = up(&ops, input(n), &[n]);
    c.synchronize().expect("upload sync");
    let (b0, s0) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    let y = encode_tanh_chain(&ops, &x, depth);
    sync(&c);
    let (b1, s1) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    Run {
        out: bits(&down(&ops, &y)),
        waits: b1.wait_until_completed - b0.wait_until_completed,
        spin_waits: s1.spin_waits - s0.spin_waits,
        spin_fallbacks: s1.spin_fallbacks - s0.spin_fallbacks,
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_output_is_bit_identical_to_wait_without_fallback() {
    let _gpu = test_gpu_lock::exclusive();
    let (depth, n) = (40, 1 << 22);
    let wait = run_chain(depth, n, |c| c.synchronize().expect("wait"));
    let spin = run_chain(depth, n, |c| {
        c.synchronize_spin_with_budget(Duration::from_secs(30))
            .expect("spin");
    });
    assert_eq!(spin.out, wait.out);
    assert_eq!((wait.spin_waits, wait.waits), (0, 1));
    assert!(spin.spin_waits >= 1, "spin で待っていない");
    assert_eq!(spin.spin_fallbacks, 0);
    assert_eq!(
        spin.waits, 0,
        "フォールバック以外で waitUntilCompleted を呼ばない"
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_with_default_budget_matches_wait() {
    let _gpu = test_gpu_lock::exclusive();
    let (depth, n) = (40, 1 << 22);
    let wait = run_chain(depth, n, |c| c.synchronize().expect("wait"));
    let spin = run_chain(depth, n, |c| c.synchronize_spin().expect("spin"));
    assert_eq!(spin.out, wait.out);
    assert!(spin.spin_waits >= 1);
    // 予算超過の切り替えは 1 回ごとに待ちを 1 回数える。
    assert_eq!(spin.waits, spin.spin_fallbacks);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn zero_budget_falls_back_to_wait_and_still_succeeds() {
    let _gpu = test_gpu_lock::exclusive();
    let (depth, n) = (40, 1 << 22);
    let wait = run_chain(depth, n, |c| c.synchronize().expect("wait"));
    let spin = run_chain(depth, n, |c| {
        c.synchronize_spin_with_budget(Duration::ZERO)
            .expect("spin");
    });
    assert_eq!(spin.out, wait.out);
    // 最初の status 確認までに cb が完了していれば切り替わらないため、回数は上限だけを見る。
    // 予算 0 で必ず切り替わることは `batch_state::spin_until` の単体テストで見る。
    assert!(spin.spin_waits >= 1);
    assert!(spin.spin_fallbacks <= spin.spin_waits);
    assert_eq!(spin.waits, spin.spin_fallbacks);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_waits_every_command_buffer_when_auto_flush_splits_the_batch() {
    let _gpu = test_gpu_lock::exclusive();
    // 256 dispatch の自動 flush で cb が複数になる深さ。
    let (depth, n) = (600, 1 << 12);
    let wait = run_chain(depth, n, |c| c.synchronize().expect("wait"));
    let spin = run_chain(depth, n, |c| {
        c.synchronize_spin_with_budget(Duration::from_secs(30))
            .expect("spin");
    });
    assert_eq!(spin.out, wait.out);
    assert!(wait.waits >= 3, "cb が分かれていない: {}", wait.waits);
    assert_eq!(spin.spin_waits, wait.waits);
    assert_eq!(spin.waits, 0);
}

fn ce_with_invalid_target(
    ops: &MetalBackendOps,
    sync: impl FnOnce(&MetalContext) -> Result<(), crate::error::MetalError>,
) -> (Result<(), String>, Option<BackendError>, Vec<u32>) {
    let (m, c) = (4usize, 5usize);
    let x = up(
        ops,
        (0..m * c).map(|i| i as f32 * 0.1 - 1.0).collect(),
        &[m, c],
    );
    let mut t = vec![0.0f32, 1.0, 2.0, 3.0];
    t[2] = c as f32; // 範囲外
    let t = up(ops, t, &[m]);
    let cx = ctx();
    cx.synchronize().expect("drain");
    let token = DispatchFailureCell::new();
    let out = ops
        .cross_entropy_loss_device_tracked(&x, &t, &token)
        .expect("encode のみで Ok");
    let r = sync(&cx).map_err(|e| format!("{e:?}"));
    let taken = token.take();
    cx.synchronize().expect("drain");
    (r, taken, bits(&down(ops, &out)))
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn status_bundle_failure_is_reported_identically_by_spin() {
    let _gpu = test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (r_wait, tok_wait, out_wait) = ce_with_invalid_target(&ops, |c| c.synchronize());
    let before = ctx().diagnostic_spin_counters();
    let (r_spin, tok_spin, out_spin) = ce_with_invalid_target(&ops, |c| c.synchronize_spin());
    let after = ctx().diagnostic_spin_counters();
    assert!(after.spin_waits > before.spin_waits, "spin を通っていない");
    assert_eq!(r_wait, r_spin);
    assert!(
        r_spin.is_ok(),
        "status の束の失敗は synchronize の戻りを変えない"
    );
    assert!(
        matches!(tok_spin, Some(BackendError::InvalidArgument(_))),
        "token = {tok_spin:?}"
    );
    assert_eq!(format!("{tok_wait:?}"), format!("{tok_spin:?}"));
    assert_eq!(out_wait, out_spin);
}
