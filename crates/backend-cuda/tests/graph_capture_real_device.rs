//! 学習 step の update 区間を対象とする CUDA Graph capture／instantiate／launch 経路の実機検証
//! （イシュー #1349。`docs/backend-cuda-graph-step-capture-design.md`）。
//!
//! - opt-in: 全テストが `fandhe_ai_backend_cuda::graph::set_step_graph_enabled` をプロセスグローバルに変更し、
//!   他スレッドにも見える。fail-closed の判定（`captured_segment_key` が「opt-in ON かつ capturable stream」を要求する分岐）を
//!   安定させるため、直接実行は `cargo test -p fandhe-ai-backend-cuda --release --test graph_capture_real_device --
//!   --ignored --nocapture --test-threads=1` とする（`docs/real-hardware-verification-env.md` に手順を追記する）。
//! - 検証範囲: 受け入れ条件 (a)（10 step の loss・勾配・パラメータが bit 同一）は
//!   `crates/facade/tests/cuda_graph_step_bit_identity.rs`（`DeviceParamStore::step` 結線を通す。design doc §10）が担い、
//!   本ファイルは `backend-cuda` 単体（`BackendOps::captured_segment_key`／`run_captured_sgd_step_segment`）の契約
//!   （capture 可否判定・再利用〈Replayed〉・fail-closed の poison 伝播）を検証する。
//! - 任意クロージャを capture 区間へ注入するテストは無い: `run_captured_sgd_step_segment` は `param`／`grad`／`velocity` の
//!   3 引数のみを受け、区間本体（SGD 更新）は実装が固定的に行うため、同期点呼び出しを注入する経路が型レベルで存在しない。
//!   同期点ガードの状態機械は実機非依存の `context_cache.rs` の
//!   `begin_sync_point_call_rejects_before_touching_driver_while_capturing` が検証する。
//! - opt-in OFF の検証は別ファイル `graph_capture_real_device_optin_off.rs`: `context_cache::cached_device`
//!   （`ordinal` キーのプロセス内 singleflight キャッシュ）は opt-in フラグを変えてもヒットに影響しないため、OFF 側と ON 側が
//!   同一プロセスだと先に走った方の `CudaDevice` が後続にも見えて判定が実行順序に依存する。`tests/` 配下のファイルは
//!   独立プロセスで実行されるので、別ファイルに分けてこのキャッシュ共有を断つ。

use fandhe_ai_backend_cuda::graph::{set_step_graph_enabled, step_graph_enabled};
use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::buffer::DeviceBuffer;
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, SegmentRun, SgdStepConfig, Tensor};

/// opt-in を明示的に ON へ切り替え、テスト終了時に OFF へ戻す RAII ガード（`crate::precision::tests::FlagGuard` と同型）。
///
/// opt-in フラグ（`set_step_graph_enabled`）はプロセスグローバルで、本ファイル内の複数テストが並行実行されると
/// 片方が OFF へ戻した瞬間に他方の `captured_segment_key` 判定が崩れる。そこでプロセスワイド `Mutex` を
/// ガードの生存期間中保持して ON 側テスト同士を直列化し、`--test-threads=1` の有無に関わらず安全にする
/// （`make test-ignored-cuda` は `--test-threads` 未指定の並列実行で本ファイルを含む全 `#[ignore]` テストを起動する）。
/// opt-in OFF のテストは別プロセスに分けてある（ファイル冒頭参照）。
struct GraphOptInGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl GraphOptInGuard {
    fn enable() -> Self {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let lock = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_step_graph_enabled(true);
        Self { _lock: lock }
    }
}

impl Drop for GraphOptInGuard {
    fn drop(&mut self) {
        set_step_graph_enabled(false);
    }
}

/// SGD の update 区間を capture・再生できることを確認する（design doc
/// §4.1 の実機プローブを兼ねる）。
///
/// 手順: opt-in を有効化 → `CudaDevice::new(0)`（capturable stream で
/// 初期化される）→ 連結パラメータ・grad staging・velocity なしの最小
/// 構成で `captured_segment_key` → `Some` を確認 → 1 回目の
/// `run_captured_sgd_step_segment` が [`SegmentRun::Captured`] を返し、
/// param が期待どおり更新されることを確認 → 2 回目（同一 key）が
/// [`SegmentRun::Replayed`] を返し、region 本体（実装内部の SGD 更新）を
/// 再実行しなくても同じ更新が再生されることを param の値で確認する
/// （区間本体は `body` クロージャではなく実装内部の SGD 更新なので、「本体を呼んだか」は param の値でしか観測できない）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須。--test-threads=1 で実行すること"]
fn sgd_update_segment_captures_then_replays_bit_identically() {
    let _guard = GraphOptInGuard::enable();
    assert!(step_graph_enabled());

    let device =
        CudaDevice::new(0).expect("CUDA device 0 must be available on ignored test runner");
    assert!(
        device.is_capturable_stream(),
        "opt-in が最初のデバイス初期化より前に設定されていれば capturable stream になるはず"
    );

    let cuda = CudaBackendOps::new(0);
    let mem = cuda
        .memory_ops()
        .expect("CudaBackendOps::memory_ops must be Some");

    let numel = 4usize;
    let mut param = mem
        .upload(&Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[numel]).unwrap())
        .expect("param upload succeeds");
    let grad = mem
        .upload(&Tensor::new(vec![0.1, 0.1, 0.1, 0.1], &[numel]).unwrap())
        .expect("grad upload succeeds");

    let config = SgdStepConfig {
        lr: 0.5,
        momentum: 0.0,
        dampening: 0.0,
        weight_decay: 0.0,
        nesterov: false,
        is_first_step: true,
    };
    let config_key = config.lr.to_bits() as u64;

    let key = {
        let refs: [&DeviceBuffer<f32>; 2] = [&param, &grad];
        cuda.captured_segment_key(&refs, config_key)
            .expect(
                "captured_segment_key must not error when opt-in is on and stream is \
                     capturable",
            )
            .expect("captured_segment_key must return Some when opt-in is on")
    };

    let token = DispatchFailureCell::new();

    // イシュー #1350: launch 固定費の診断カウンタ（`framework-compare`
    // の `--graph` A/B が読む）が capture/replay の実回数どおりに実際に
    // 増えることを実機で裏付ける（ホストモデルテスト
    // `graph::tests::step_graph_stats_reflects_counters` はカウンタを
    // 直接操作するのみで、実際の capture／replay 経路を通していない）。
    let stats_before = fandhe_ai_backend_cuda::graph::step_graph_stats();

    let run1 = cuda
        .run_captured_sgd_step_segment(key.clone(), &mut param, &grad, None, &config, &token)
        .expect("first run_captured_sgd_step_segment call must succeed (capture)");
    assert_eq!(run1, SegmentRun::Captured);

    let stats_after_capture = fandhe_ai_backend_cuda::graph::step_graph_stats();
    assert_eq!(
        stats_after_capture.captured - stats_before.captured,
        1,
        "capture success must increment captured by exactly 1"
    );
    assert_eq!(
        stats_after_capture.replayed, stats_before.replayed,
        "capture must not increment replayed"
    );
    assert_eq!(
        stats_after_capture.graph_launches - stats_before.graph_launches,
        1,
        "capture performs exactly one graph launch (the post-instantiate warmup launch)"
    );

    let after_first = mem.download(&param).expect("download succeeds");
    // lr=0.5, grad=0.1 → param -= 0.05 per element.
    fandhe_ai_backend_cpu::parity::assert_parity(
        "graph capture sgd step 1",
        after_first.as_slice().unwrap(),
        &[0.95, 1.95, 2.95, 3.95],
    );

    let run2 = cuda
        .run_captured_sgd_step_segment(key, &mut param, &grad, None, &config, &token)
        .expect("second run_captured_sgd_step_segment call must succeed (replay)");
    assert_eq!(run2, SegmentRun::Replayed);

    let stats_after_replay = fandhe_ai_backend_cuda::graph::step_graph_stats();
    assert_eq!(
        stats_after_replay.captured, stats_after_capture.captured,
        "replay must not increment captured"
    );
    assert_eq!(
        stats_after_replay.replayed - stats_after_capture.replayed,
        1,
        "replay success must increment replayed by exactly 1"
    );
    assert_eq!(
        stats_after_replay.graph_launches - stats_after_capture.graph_launches,
        1,
        "replay performs exactly one graph launch"
    );

    let after_second = mem.download(&param).expect("download succeeds");
    fandhe_ai_backend_cpu::parity::assert_parity(
        "graph capture sgd step 2 (replayed)",
        after_second.as_slice().unwrap(),
        &[0.90, 1.90, 2.90, 3.90],
    );
}

/// capture 済み graph が触れるバッファ集合を [`SegmentKey`] で捉えている
/// ため、異なる config（例えば学習率変更）は別 key になり再 capture が
/// 促されることを確認する（design doc §4.5 の「設定変更検出」契約の
/// backend-cuda 側の裏付け）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須。--test-threads=1 で実行すること"]
fn different_config_key_produces_a_different_segment_key() {
    let _guard = GraphOptInGuard::enable();
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    assert!(device.is_capturable_stream());

    let cuda = CudaBackendOps::new(0);
    let mem = cuda.memory_ops().expect("memory_ops must be Some");
    let param = mem
        .upload(&Tensor::new(vec![1.0], &[1]).unwrap())
        .expect("upload succeeds");
    let refs: [&DeviceBuffer<f32>; 1] = [&param];

    let key_a = cuda
        .captured_segment_key(&refs, 1)
        .unwrap()
        .expect("Some when opt-in is on");
    let key_b = cuda
        .captured_segment_key(&refs, 2)
        .unwrap()
        .expect("Some when opt-in is on");
    assert_ne!(
        key_a, key_b,
        "config_key が異なれば SegmentKey も異なるはず（再 capture の契機）"
    );

    // `device` はここまでの `CudaDevice::new(0)`／`is_capturable_stream()` 検証で使用済み。`CudaDevice::stream()`／
    // `context()` は既定ビルドで `pub(crate)`（`internal-diagnostics` 有効時のみ `pub`。`device.rs::CudaDevice::context`
    // doc 参照）で、本ファイル（`[[test]] required-features` 未指定）は同 feature を要求しないため直接アクセスしない。
    drop(device);
}
