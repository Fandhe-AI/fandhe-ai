//! `memory.rs` の同期点（読み・書き）の spin 待ち（`MetalContext::set_host_sync_spin`）の実機確認（`#[ignore]`）。
//! 判定は bit 一致で tolerance は使わない。
//!
//! spin 有効時は、読み・書きが cb の完了確認の後に行われること（出力が wait と bit 一致・書き込みが GPU に上書きされない）、
//! spin のカウンタが増え `waitUntilCompleted` が呼ばれないこと、無効時は従来どおり spin のカウンタが増えないことを見る。
//! cb の失敗は既存の試験と同じ不正入力（CE の不正 target。status の束が token へ `InvalidArgument` を立てる）で、wait と同じ結果になることを見る。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib host_sync_spin_real_device_tests_5266 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, BackendOps, DispatchFailureCell, Tensor};

use crate::context::MetalContext;
use crate::context_cache;
use crate::ops::MetalBackendOps;
use crate::test_gpu_lock;

const DEPTH: usize = 40;
const N: usize = 1 << 22;

/// スイッチを必ず既定（無効）へ戻す。
struct SpinGuard(std::sync::Arc<MetalContext>);

impl SpinGuard {
    fn new(enabled: bool) -> Self {
        let c = ctx();
        c.synchronize().expect("drain");
        c.set_host_sync_spin(enabled);
        Self(c)
    }
}

impl Drop for SpinGuard {
    fn drop(&mut self) {
        self.0.set_host_sync_spin(false);
    }
}

fn ctx() -> std::sync::Arc<MetalContext> {
    context_cache::cached_context().expect("ctx")
}

fn up(ops: &MetalBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data, shape).unwrap())
        .expect("upload")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn tensor_bits(t: &Tensor<f32>) -> Vec<u32> {
    bits(t.contiguous().as_slice().unwrap())
}

fn input(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31) % 101) as f32 * 0.037 - 1.8)
        .collect()
}

/// tanh を `DEPTH` 段つなぐ encode（待たない）。
fn encode_chain(ops: &MetalBackendOps, src: &DeviceBuffer<f32>) -> DeviceBuffer<f32> {
    let token = DispatchFailureCell::new();
    let shape: &[usize] = &[src.numel()];
    let mut cur = ops
        .activation_forward_device_tracked(
            Activation::Tanh,
            DeviceBufferView::new(src, 0, shape).expect("view"),
            &token,
        )
        .expect("tanh");
    for _ in 1..DEPTH {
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

/// 待ちの診断カウンタの差。
struct Delta {
    waits: usize,
    spin_waits: usize,
    spin_fallbacks: usize,
}

fn delta(c: &MetalContext, f: impl FnOnce()) -> Delta {
    let (b0, s0) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    f();
    let (b1, s1) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    Delta {
        waits: b1.wait_until_completed - b0.wait_until_completed,
        spin_waits: s1.spin_waits - s0.spin_waits,
        spin_fallbacks: s1.spin_fallbacks - s0.spin_fallbacks,
    }
}

#[derive(Clone, Copy, Debug)]
enum ReadKind {
    Download,
    DownloadMany,
    HostView,
}

/// 未完了の chain を積み、`kind` の読みで同期する。出力のビット列と待ちの差を返す。
fn read_chain(kind: ReadKind, spin: bool) -> (Vec<u32>, Delta) {
    let ops = MetalBackendOps::new();
    let mem = ops.memory_ops().expect("memory_ops");
    let guard = SpinGuard::new(spin);
    let x = up(&ops, input(N), &[N]);
    guard.0.synchronize().expect("upload sync");
    let y = encode_chain(&ops, &x);
    let mut out = Vec::new();
    let d = delta(&guard.0, || match kind {
        ReadKind::Download => out = tensor_bits(&mem.download(&y).expect("download")),
        ReadKind::DownloadMany => {
            let v = mem.download_many(&[&y]).expect("download_many");
            out = tensor_bits(&v[0]);
        }
        ReadKind::HostView => mem
            .with_host_view(&y, &mut |s| out = bits(s))
            .expect("with_host_view"),
    });
    (out, d)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_read_waits_for_completion_and_matches_wait() {
    let _gpu = test_gpu_lock::exclusive();
    for kind in [
        ReadKind::Download,
        ReadKind::DownloadMany,
        ReadKind::HostView,
    ] {
        let (out_wait, d_wait) = read_chain(kind, false);
        let (out_spin, d_spin) = read_chain(kind, true);
        assert_eq!(
            out_spin, out_wait,
            "{kind:?}: spin の読みが wait と一致しない"
        );
        // 無効（既定）は従来どおり。spin のカウンタは増えず wait を 1 回呼ぶ。
        assert_eq!((d_wait.spin_waits, d_wait.waits), (0, 1), "{kind:?}");
        // 有効は spin で待ち、予算超過のフォールバック以外で waitUntilCompleted を呼ばない（cb が長いと切り替わりうる）。
        assert!(d_spin.spin_waits >= 1, "{kind:?}: spin で待っていない");
        assert_eq!(d_spin.waits, d_spin.spin_fallbacks, "{kind:?}");
    }
}

/// 未完了の chain の出力バッファへホストが書き、GPU に上書きされないことを `upload_into` で見る。
fn write_into_pending_output(spin: bool) -> (Vec<u32>, Delta) {
    let ops = MetalBackendOps::new();
    let mem = ops.memory_ops().expect("memory_ops");
    let guard = SpinGuard::new(spin);
    let x = up(&ops, input(N), &[N]);
    guard.0.synchronize().expect("upload sync");
    let mut y = encode_chain(&ops, &x);
    let patch = Tensor::new(vec![7.0_f32; 1024], &[1024]).unwrap();
    let d = delta(&guard.0, || {
        mem.upload_into(&patch, &mut y, 0).expect("upload_into");
    });
    // 書いた範囲は GPU の遅れた書き込みで壊れていないこと（完了確認の後に書いた証拠）。
    let after = tensor_bits(&mem.download(&y).expect("download"));
    (after, d)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_write_happens_after_completion_and_matches_wait() {
    let _gpu = test_gpu_lock::exclusive();
    let (out_wait, d_wait) = write_into_pending_output(false);
    let (out_spin, d_spin) = write_into_pending_output(true);
    assert_eq!(out_spin, out_wait);
    assert_eq!(out_spin[..1024], vec![7.0_f32.to_bits(); 1024][..]);
    assert_eq!((d_wait.spin_waits, d_wait.waits), (0, 1));
    assert!(d_spin.spin_waits >= 1, "spin で待っていない");
    assert_eq!(d_spin.waits, d_spin.spin_fallbacks);
}

type CeOutcome = (Result<Vec<u32>, String>, Option<BackendError>);

/// CE の不正 target を積み、`download_many` で同期する（失敗は token の status の束で伝わる）。
fn ce_invalid_target_via_download_many(spin: bool) -> (CeOutcome, Delta) {
    let ops = MetalBackendOps::new();
    let mem = ops.memory_ops().expect("memory_ops");
    let (m, c) = (4usize, 5usize);
    let x = up(
        &ops,
        (0..m * c).map(|i| i as f32 * 0.1 - 1.0).collect(),
        &[m, c],
    );
    let mut t = vec![0.0f32, 1.0, 2.0, 3.0];
    t[2] = c as f32; // 範囲外
    let t = up(&ops, t, &[m]);
    let guard = SpinGuard::new(spin);
    let token = DispatchFailureCell::new();
    let out = ops
        .cross_entropy_loss_device_tracked(&x, &t, &token)
        .expect("encode のみで Ok");
    let mut read = None;
    let d = delta(&guard.0, || {
        read = Some(
            mem.download_many(&[&out])
                .map(|v| tensor_bits(&v[0]))
                .map_err(|e| format!("{e:?}")),
        );
    });
    ((read.unwrap(), token.take()), d)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn spin_read_reports_status_bundle_failure_like_wait() {
    let _gpu = test_gpu_lock::exclusive();
    let ((r_wait, tok_wait), d_wait) = ce_invalid_target_via_download_many(false);
    let ((r_spin, tok_spin), d_spin) = ce_invalid_target_via_download_many(true);
    assert_eq!(d_wait.spin_waits, 0);
    assert!(d_spin.spin_waits >= 1, "spin を通っていない");
    assert_eq!(r_spin, r_wait);
    assert!(r_spin.is_ok(), "status の束の失敗は読みの戻りを変えない");
    assert!(
        matches!(tok_spin, Some(BackendError::InvalidArgument(_))),
        "token = {tok_spin:?}"
    );
    assert_eq!(format!("{tok_wait:?}"), format!("{tok_spin:?}"));
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn backend_ops_synchronize_device_spin_spins_and_default_sync_does_not() {
    let _gpu = test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let guard = SpinGuard::new(false);
    let x = up(&ops, input(N), &[N]);
    guard.0.synchronize().expect("upload sync");

    let y_wait = encode_chain(&ops, &x);
    let d_wait = delta(&guard.0, || ops.synchronize_device().expect("wait"));
    assert_eq!((d_wait.spin_waits, d_wait.waits), (0, 1));

    let y_spin = encode_chain(&ops, &x);
    let d_spin = delta(&guard.0, || ops.synchronize_device_spin().expect("spin"));
    assert!(d_spin.spin_waits >= 1);
    assert_eq!(d_spin.waits, d_spin.spin_fallbacks);

    let mem = ops.memory_ops().expect("memory_ops");
    assert_eq!(
        tensor_bits(&mem.download(&y_spin).unwrap()),
        tensor_bits(&mem.download(&y_wait).unwrap())
    );
}
