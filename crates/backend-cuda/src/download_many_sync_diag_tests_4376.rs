//! イシュー #4376: `MemoryOps::download_many` の CUDA 実装が、複数バッファの読み出しを
//! **1 回の `stream.synchronize()`** にまとめることを、診断カウンタ（`gemm.rs` の
//! `GemmLaunchDiagCounters`。`cfg(test)` で有効）で確かめる実機診断テスト。
//! 決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の「正常終了時のホスト待ち ≤ 1」を
//! 本番の `download_many` 経路（逐次 `download` の既定実装ではないこと）に結び付ける。
//! 兄弟配置の理由・スレッドローカルのカウンタ前提は `train_step_parts_sync_diag_tests_3224` と同じ。
//!
//! 実行: `cargo test -p fandhe-ai-backend-cuda --release download_many_sync_diag_tests_4376 -- --ignored --test-threads=1`

use fandhe_ai_tensor_core::{BackendOps, Tensor};

use crate::device::CudaDevice;
use crate::gemm::{gemm_launch_diag_reset, gemm_launch_diag_snapshot};
use crate::ops::CudaBackendOps;

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn download_many_waits_once_and_matches_sequential_download() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mem = ops.memory_ops().expect("memory_ops");
    let bufs: Vec<_> = [7usize, 1, 64]
        .iter()
        .map(|&n| {
            let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
            mem.upload(&Tensor::new(data, &[n]).expect("tensor"))
                .expect("upload")
        })
        .collect();
    let refs: Vec<_> = bufs.iter().collect();

    gemm_launch_diag_reset();
    let before = gemm_launch_diag_snapshot();
    let many = mem.download_many(&refs).expect("download_many");
    let d = gemm_launch_diag_snapshot().since(before);
    assert_eq!(
        d.stream_syncs, 1,
        "download_many は待ちを 1 回にまとめる: {d:?}"
    );
    assert_eq!(d.d2h_calls, 3, "D2H はバッファ数: {d:?}");
    // pinned staging の `as_slice` が内部で呼ぶ `event.synchronize()` はバッファごとに 1 回（呼び出し回数）。
    // いずれも明示のストリーム同期（stream_syncs = 1）の後に呼ばれ、完了済み event を待つだけで実ブロッキング
    // 待ちは起きない。呼び出し回数（event_syncs）と明示の待ち（stream_syncs）は別カウンタで区別する。
    assert_eq!(d.event_syncs, 3, "event 同期の呼び出しはバッファ数: {d:?}");

    for (m, b) in many.iter().zip(&bufs) {
        let one = mem.download(b).expect("download");
        assert_eq!(m.shape(), one.shape());
        assert_eq!(m.contiguous().as_slice(), one.contiguous().as_slice());
    }
}
