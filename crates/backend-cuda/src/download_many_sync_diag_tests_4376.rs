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
    // 待ちは明示のストリーム同期 1 回だけ（PR #4470 レビュー指摘）。pinned staging の `as_slice` が内部で
    // 呼ぶ `event.synchronize()` を通さず copy-out するので、`event_syncs`（ホスト側の event 待ち）は 0 で、
    // 両種の同期呼び出しの合算も 1 以下。バッファ数に比例して増えない。
    assert_eq!(
        d.stream_syncs, 1,
        "download_many は待ちを 1 回にまとめる: {d:?}"
    );
    assert_eq!(d.event_syncs, 0, "event 同期を通さない: {d:?}");
    assert!(
        d.stream_syncs + d.event_syncs <= 1,
        "ストリーム同期とイベント同期の合算は 1 以下: {d:?}"
    );
    assert_eq!(d.d2h_calls, 3, "D2H はバッファ数: {d:?}");

    for (m, b) in many.iter().zip(&bufs) {
        let one = mem.download(b).expect("download");
        assert_eq!(m.shape(), one.shape());
        assert_eq!(m.contiguous().as_slice(), one.contiguous().as_slice());
    }
}

/// `argmax_rows_device_tracked`（イシュー #4376）が CPU 参照（`BackendOps::argmax` の `dim = Some(1)`）と
/// 一致し、出力が `[m]` の `f32` 添字であること（転送量が C に比例しないこと）を確かめる。タイ・NaN・±0・
/// 全要素 NaN の行・大きい C を含む。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn argmax_rows_matches_cpu_reference_and_downloads_only_m_elements() {
    use fandhe_ai_tensor_core::DispatchFailureCell;
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mem = ops.memory_ops().expect("memory_ops");
    for &(m, c) in &[(5usize, 7usize), (3, 1), (4, 5000), (130, 3)] {
        let mut data: Vec<f32> = (0..m * c)
            .map(|i| (((i * 2654435761usize) >> 7) % 97) as f32 * 0.25 - 10.0)
            .collect();
        // 行 0: 全要素 NaN（添字 0）。行 1: 先頭が NaN・同値タイ（最初の添字）。行 2: -0.0 と +0.0 の同値。
        data[..c].fill(f32::NAN);
        if m > 1 {
            data[c] = f32::NAN;
            data[c + 1..2 * c].fill(3.0);
        }
        if m > 2 && c > 1 {
            data[2 * c] = -0.0;
            data[2 * c + 1] = 0.0;
            data[2 * c + 2..3 * c].fill(-1.0);
        }
        let t = Tensor::new(data, &[m, c]).expect("tensor");
        let reference = fandhe_ai_backend_cpu::CpuBackendOps::new()
            .argmax(&t, Some(1))
            .expect("cpu reference argmax");
        let buf = mem.upload(&t).expect("upload");
        let token = DispatchFailureCell::new();
        let out = ops
            .argmax_rows_device_tracked(&buf, &token)
            .expect("argmax_rows_device_tracked");
        assert_eq!(out.shape(), [m], "出力は [m]");
        gemm_launch_diag_reset();
        let before = gemm_launch_diag_snapshot();
        let host = mem.download(&out).expect("download");
        let d = gemm_launch_diag_snapshot().since(before);
        assert_eq!(
            d.d2h_bytes as usize,
            m * std::mem::size_of::<f32>(),
            "転送量は m 要素ぶんで C に比例しない: {d:?}"
        );
        let got: Vec<i32> = host
            .contiguous()
            .as_slice()
            .expect("slice")
            .iter()
            .map(|&v| v as i32)
            .collect();
        assert_eq!(
            got.as_slice(),
            reference.contiguous().as_slice().expect("ref slice"),
            "m={m}, c={c}"
        );
        assert!(!token.is_set());
    }
}
