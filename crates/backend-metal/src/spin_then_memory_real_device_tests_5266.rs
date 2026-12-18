//! `BackendOps::synchronize_device_spin` の後の `memory.rs` の同期（読み・書き）の実機確認（`#[ignore]`）。
//! 判定は bit 一致で tolerance は使わない。
//!
//! 設計記録 `docs/metal-replay-wait-spin-design.md` §4.4 に従い、`memory.rs` は spin を知らない。再生が明示的に
//! `synchronize_device_spin` を呼んだ後は committed が空なので、`memory.rs` の同期は完了済み cb の確認だけになり
//! `waitUntilCompleted` を新たに呼ばない（spin のカウンタも増えない）。spin を呼ばない通常経路は従来どおり待つ。
//! cb の失敗は既存の試験と同じ不正入力（CE の不正 target。status の束が token へ `InvalidArgument` を立てる）で、
//! wait と同じ結果になることを見る。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib spin_then_memory_real_device_tests_5266 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, BackendOps, DispatchFailureCell, Tensor};

use crate::context::MetalContext;
use crate::context_cache;
use crate::ops::MetalBackendOps;
use crate::test_gpu_lock;

const DEPTH: usize = 40;
const N: usize = 1 << 22;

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
#[derive(Debug, Clone, Copy)]
struct Delta {
    waits: usize,
    spin_waits: usize,
    spin_fallbacks: usize,
}

fn delta<T>(c: &MetalContext, f: impl FnOnce() -> T) -> (T, Delta) {
    let (b0, s0) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    let out = f();
    let (b1, s1) = (c.diagnostic_batch_counters(), c.diagnostic_spin_counters());
    (
        out,
        Delta {
            waits: b1.wait_until_completed - b0.wait_until_completed,
            spin_waits: s1.spin_waits - s0.spin_waits,
            spin_fallbacks: s1.spin_fallbacks - s0.spin_fallbacks,
        },
    )
}

#[derive(Clone, Copy, Debug)]
enum How {
    /// spin を呼ばない通常経路（`memory.rs` 自身が待つ）。
    Plain,
    /// `synchronize_device`（`waitUntilCompleted`）で待ってから `memory.rs` を呼ぶ。
    Wait,
    /// `synchronize_device_spin` で待ってから `memory.rs` を呼ぶ。
    Spin,
}

#[derive(Clone, Copy, Debug)]
enum MemOp {
    Download,
    DownloadMany,
    HostView,
    UploadInto,
}

struct Outcome {
    out: Vec<u32>,
    sync: Delta,
    mem: Delta,
}

/// 未完了の chain を積み、`how` で待ってから `op` を行う。出力のビット列と、待ち・`memory.rs` それぞれの待ちの差を返す。
fn run(op: MemOp, how: How) -> Outcome {
    let ops = MetalBackendOps::new();
    let mem = ops.memory_ops().expect("memory_ops");
    let c = ctx();
    c.synchronize().expect("drain");
    let x = up(&ops, input(N), &[N]);
    c.synchronize().expect("upload sync");
    let mut y = encode_chain(&ops, &x);
    let ((), sync) = delta(&c, || match how {
        How::Plain => {}
        How::Wait => ops.synchronize_device().expect("wait"),
        How::Spin => ops.synchronize_device_spin().expect("spin"),
    });
    let mut out = Vec::new();
    let ((), memd) = delta(&c, || match op {
        MemOp::Download => out = tensor_bits(&mem.download(&y).expect("download")),
        MemOp::DownloadMany => {
            let v = mem.download_many(&[&y]).expect("download_many");
            out = tensor_bits(&v[0]);
        }
        MemOp::HostView => mem
            .with_host_view(&y, &mut |s| out = bits(s))
            .expect("with_host_view"),
        MemOp::UploadInto => {
            let patch = Tensor::new(vec![7.0_f32; 1024], &[1024]).unwrap();
            mem.upload_into(&patch, &mut y, 0).expect("upload_into");
        }
    });
    if matches!(op, MemOp::UploadInto) {
        // 書いた範囲が GPU の遅れた書き込みで壊れていないことも含め、全体を読み戻す。
        out = tensor_bits(&mem.download(&y).expect("download"));
    }
    Outcome {
        out,
        sync,
        mem: memd,
    }
}

const ALL_OPS: [MemOp; 4] = [
    MemOp::Download,
    MemOp::DownloadMany,
    MemOp::HostView,
    MemOp::UploadInto,
];

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn memory_ops_after_spin_match_wait_and_only_confirm() {
    let _gpu = test_gpu_lock::exclusive();
    for op in ALL_OPS {
        let wait = run(op, How::Wait);
        let spin = run(op, How::Spin);
        assert_eq!(
            spin.out, wait.out,
            "{op:?}: spin の後の結果が wait と一致しない"
        );
        if let MemOp::UploadInto = op {
            assert_eq!(
                spin.out[..1024],
                vec![7.0_f32.to_bits(); 1024][..],
                "書き込みが GPU に上書きされた"
            );
        }
        // wait 版: `synchronize_device` が 1 回待ち、spin のカウンタは増えない。
        assert_eq!((wait.sync.spin_waits, wait.sync.waits), (0, 1), "{op:?}");
        // spin 版: spin で待ち、`waitUntilCompleted` は予算超過のフォールバックの分だけ。
        assert!(spin.sync.spin_waits >= 1, "{op:?}: spin で待っていない");
        assert_eq!(spin.sync.waits, spin.sync.spin_fallbacks, "{op:?}");
        // どちらも `memory.rs` の同期は完了済み cb の確認だけ（新たな wait も spin も無い）。
        for (name, r) in [("wait", &wait), ("spin", &spin)] {
            assert_eq!(r.mem.waits, 0, "{op:?}/{name}: memory.rs が新たに待った");
            assert_eq!(r.mem.spin_waits, 0, "{op:?}/{name}");
            assert_eq!(r.mem.spin_fallbacks, 0, "{op:?}/{name}");
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn plain_path_without_spin_is_unchanged() {
    let _gpu = test_gpu_lock::exclusive();
    for op in ALL_OPS {
        let plain = run(op, How::Plain);
        let wait = run(op, How::Wait);
        assert_eq!(plain.out, wait.out, "{op:?}");
        // spin を呼ばない経路では `memory.rs` 自身が 1 回待ち、spin のカウンタは増えない。
        assert_eq!(
            (
                plain.mem.spin_waits,
                plain.mem.spin_fallbacks,
                plain.mem.waits
            ),
            (0, 0, 1),
            "{op:?}"
        );
    }
}

type CeOutcome = (Result<Vec<u32>, String>, Option<BackendError>);

/// CE の不正 target を積み、spin の有無で待ってから `download_many` で読む（失敗は token の status の束で伝わる）。
fn ce_invalid_target(spin: bool) -> (CeOutcome, Delta) {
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
    let cx = ctx();
    cx.synchronize().expect("drain");
    let token = DispatchFailureCell::new();
    let out = ops
        .cross_entropy_loss_device_tracked(&x, &t, &token)
        .expect("encode のみで Ok");
    let (sync, sd) = delta(&cx, || {
        if spin {
            ops.synchronize_device_spin()
        } else {
            ops.synchronize_device()
        }
        .map_err(|e| format!("{e:?}"))
    });
    let (read, md) = delta(&cx, || {
        mem.download_many(&[&out])
            .map(|v| tensor_bits(&v[0]))
            .map_err(|e| format!("{e:?}"))
    });
    assert_eq!(md.waits, 0, "memory.rs が新たに待った");
    // 待ちの戻りも読みの戻りも合わせて比べる。
    let merged = sync.and(read);
    ((merged, token.take()), sd)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn status_bundle_failure_after_spin_is_reported_like_wait() {
    let _gpu = test_gpu_lock::exclusive();
    let ((r_wait, tok_wait), d_wait) = ce_invalid_target(false);
    let ((r_spin, tok_spin), d_spin) = ce_invalid_target(true);
    assert_eq!(d_wait.spin_waits, 0);
    assert!(d_spin.spin_waits >= 1, "spin を通っていない");
    assert_eq!(r_spin, r_wait);
    assert!(r_spin.is_ok(), "status の束の失敗は戻りを変えない");
    assert!(
        matches!(tok_spin, Some(BackendError::InvalidArgument(_))),
        "token = {tok_spin:?}"
    );
    assert_eq!(format!("{tok_wait:?}"), format!("{tok_spin:?}"));
}
