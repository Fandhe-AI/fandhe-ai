//! イシュー #4579（親 #4508）: 常駐 MultiheadAttention backward 部品の**転送予算**（承認条件 5・AC3）の実機診断。
//! `multihead_attention_backward_device_tracked` の 1 回の呼び出し（step 内）で、ホスト⇔デバイス転送と待ちが
//! 0 であることを診断カウンタ（`gemm.rs` の `GemmLaunchDiagCounters`。`cfg(test)` で有効）で確かめる。
//!
//! # 構成
//! `launch_backward` は dx の出力確保（`alloc_zeroed` 1 回）以外にデバイス確保をしない。準備
//! （`prepare_multihead_attention_device`＝スケール定数の H2D）と 1 回目の呼び出し（ワークスペースの拡張・
//! `CudaGemm` の device workspace の拡張）は計測窓の外で済ませ、2 回目の呼び出しだけを窓に入れる。
//!
//! # 観測できない範囲
//! 診断カウンタは `mha.rs` が直接呼ぶ `stream.clone_htod`・`memcpy_dtoh`・`synchronize` を数えない。
//! `launch_backward` にそれらの呼び出しがないことはコード監査（監査記録 §21.10）で補う。
//! 対照として upload 区間で H2D が数えられること（カウンタが常に 0 を返す壊れ方でないこと）を確かめる。
//!
//! 実行: `cargo test -p fandhe-ai-backend-cuda --release --lib mha_backward_transfer_diag_tests_4579 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendOps, DispatchFailureCell, MhaBackwardGradOffsets, MhaForwardDeviceParams, Tensor,
};

use crate::gemm::{gemm_launch_diag_reset, gemm_launch_diag_snapshot};
use crate::ops::CudaBackendOps;

fn pattern(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + salt * 17) % 23) as f32 - 11.0) * 0.011)
        .collect()
}

fn upload(o: &CudaBackendOps, v: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    o.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(v, shape).expect("tensor"))
        .expect("upload")
}

#[test]
#[ignore = "requires a CUDA device"]
fn mha_backward_step_has_no_transfers_or_waits() {
    let o = CudaBackendOps::new(0);
    let (b, l, e, h) = (2usize, 5usize, 8usize, 2usize);
    let ee = e * e;
    // 連結バッファ: 4 本の weight → 4 本の bias。
    let flat_len = 4 * ee + 4 * e;
    let params_buf = upload(&o, pattern(flat_len, 1), &[flat_len]);
    let w_shape = [e, e];
    let b_shape = [e];
    let w = |i: usize| DeviceBufferView::new(&params_buf, i * ee, &w_shape).expect("w view");
    let bias =
        |i: usize| DeviceBufferView::new(&params_buf, 4 * ee + i * e, &b_shape).expect("b view");
    let params = MhaForwardDeviceParams {
        q_weight: w(0),
        q_bias: Some(bias(0)),
        k_weight: w(1),
        k_bias: Some(bias(1)),
        v_weight: w(2),
        v_bias: Some(bias(2)),
        out_weight: w(3),
        out_bias: Some(bias(3)),
        num_heads: h,
    };
    let x = upload(&o, pattern(b * l * e, 2), &[b, l, e]);
    let up = upload(&o, pattern(b * l * e, 3), &[b, l, e]);
    let offsets = MhaBackwardGradOffsets {
        q_weight: 0,
        q_bias: Some(4 * ee),
        k_weight: ee,
        k_bias: Some(4 * ee + e),
        v_weight: 2 * ee,
        v_bias: Some(4 * ee + 2 * e),
        out_weight: 3 * ee,
        out_bias: Some(4 * ee + 3 * e),
    };
    let mut grads = upload(&o, vec![0.0; flat_len], &[flat_len]);
    let token = DispatchFailureCell::new();

    // 準備（スケール定数の H2D）と 1 回目（ワークスペース・GEMM device workspace の拡張）は窓の外。
    o.prepare_multihead_attention_device(&[b, l, e], h)
        .expect("prepare");
    let warm = o
        .multihead_attention_backward_device_tracked(&x, &up, &params, &mut grads, &offsets, &token)
        .expect("warm-up backward");
    drop(warm);

    gemm_launch_diag_reset();
    let dx = o
        .multihead_attention_backward_device_tracked(&x, &up, &params, &mut grads, &offsets, &token)
        .expect("backward");
    let d = gemm_launch_diag_snapshot();
    println!("mha backward 1 call: {d:?}");
    assert_eq!(d.h2d_calls, 0, "H2D (upload_h2d_new) in a step");
    assert_eq!(d.mem_uploads, 0, "MemoryOps::upload in a step");
    assert_eq!(d.d2h_calls, 0, "D2H in a step");
    assert_eq!(d.stream_syncs, 0, "stream synchronize in a step");
    assert_eq!(d.event_syncs, 0, "event synchronize in a step");
    // 確保は dx の出力 1 回だけ（ワークスペースは拡張済みで grow しない）。
    assert_eq!(d.mem_allocs, 1, "allocations in a steady-state step");

    // 同期点は窓の外（呼び出し元の download に集約する契約）。
    let _ = o.memory_ops().expect("memory_ops").download(&dx);

    // 対照: upload 区間では転送が数えられる（カウンタが常に 0 を返す壊れ方でないこと）。
    gemm_launch_diag_reset();
    let _probe = upload(&o, pattern(16, 9), &[16]);
    let c = gemm_launch_diag_snapshot();
    assert!(
        c.mem_uploads + c.h2d_calls >= 1,
        "the counter must observe an upload: {c:?}"
    );
}
