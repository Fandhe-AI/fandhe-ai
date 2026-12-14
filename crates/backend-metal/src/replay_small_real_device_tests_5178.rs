//! 再生用の小カーネルと待たない NN GEMM の実機確認（`#[ignore]`）。判定は bit 一致（NaN はクラス一致）で tolerance は使わない。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_small_real_device_tests_5178 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::replay_parts::{ColumnBlock, GemmNnDims, RowFill};
use fandhe_ai_tensor_core::replay_ref::{
    concat_dropout_ref, split_dropout_backward_ref, transpose_copy_ref,
};
use fandhe_ai_tensor_core::{BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;
use crate::replay_small::gemm_nn_auto_tracked_impl;

fn values(n: usize, seed: usize) -> Vec<f32> {
    let sp = [
        -0.0f32,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        f32::MAX,
        1.0 / 0.7,
    ];
    (0..n)
        .map(|i| {
            if (i + seed).is_multiple_of(7) {
                sp[(i + seed) % sp.len()]
            } else {
                ((i * 31 + seed) % 101) as f32 * 0.173 - 8.0
            }
        })
        .collect()
}

/// 決定的な有限値のみ（GEMM の bit 一致用。NaN・inf の伝播は別ケースで確かめる）。
fn finite_values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31 + seed) % 101) as f32 * 0.173 - 8.0)
        .collect()
}

fn up(ops: &MetalBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    let mem = ops.memory_ops().expect("memory_ops");
    mem.upload(&Tensor::new(data, shape).unwrap())
        .expect("upload")
}

fn down(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("sync");
    let t = ops.memory_ops().unwrap().download(b).expect("download");
    t.contiguous().as_slice().unwrap().to_vec()
}

fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: len");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: NaN 期待");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]");
        }
    }
}

/// 乗算を含むカーネルの参照照合用。GPU は非正規化数の積を符号付き 0 に丸めるので、参照側を同じく丸める。
fn same_ftz(got: &[f32], want: &[f32], what: &str) {
    let w: Vec<f32> = want
        .iter()
        .map(|&v| {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        })
        .collect();
    same(got, &w, what);
}

/// 呼び出しが待たず、token をバッチへ登録することを確かめる。
fn assert_no_wait(f: impl FnOnce(&DispatchFailureCell)) {
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("drain");
    let token = DispatchFailureCell::new();
    let before = ctx.diagnostic_batch_counters();
    f(&token);
    let after = ctx.diagnostic_batch_counters();
    assert_eq!(after.wait_until_completed, before.wait_until_completed);
    assert!(after.encode_calls > before.encode_calls);
    assert!(ctx.open_batch_token_count().unwrap() >= 1);
    ctx.synchronize().expect("sync");
    assert!(!token.is_set());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn small_kernels_match_reference_and_do_not_wait() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    // transpose
    let dims = [4usize, 9, 5];
    let total: usize = dims.iter().product();
    let src = values(total + 3, 1);
    let sb = up(&ops, src.clone(), &[total + 3]);
    let shape = dims;
    let sv = DeviceBufferView::new(&sb, 3, &shape).unwrap();
    let mut out = up(&ops, vec![7.5; total + 2], &[total + 2]);
    assert_no_wait(|t| {
        ops.transpose_copy_tracked(sv, &mut out, 2, t)
            .expect("transpose")
    });
    let mut want = vec![7.5f32; total + 2];
    transpose_copy_ref(&src[3..3 + total], dims, &mut want, 2).unwrap();
    same(&down(&ops, &out), &want, "transpose");

    // concat / split dropout（mask に 0・-0 を含む）
    let (rows, w_total, col, width) = (6usize, 12usize, 4usize, 4usize);
    let block = ColumnBlock {
        col_offset: col,
        total_cols: w_total,
    };
    let mask = values(rows * w_total, 2);
    let a = values(rows * width, 3);
    let (ab, mb) = (
        up(&ops, a.clone(), &[rows, width]),
        up(&ops, mask.clone(), &[rows, w_total]),
    );
    let (as_, ms) = ([rows, width], [rows, w_total]);
    let mut out = up(&ops, vec![9.0; rows * w_total], &[rows * w_total]);
    assert_no_wait(|t| {
        ops.concat_dropout_tracked(
            DeviceBufferView::new(&ab, 0, &as_).unwrap(),
            DeviceBufferView::new(&mb, 0, &ms).unwrap(),
            block,
            &mut out,
            0,
            t,
        )
        .expect("concat")
    });
    let mut want = vec![9.0f32; rows * w_total];
    concat_dropout_ref(&a, rows, width, &mask, block, &mut want, 0).unwrap();
    same_ftz(&down(&ops, &out), &want, "concat_dropout(ref)");
    // eager 合成（Metal の mul と mask==0 の +0 上書き）。
    let eager = ops
        .mul(
            &Tensor::new(a.clone(), &[rows, width]).unwrap(),
            &Tensor::new(
                (0..rows)
                    .flat_map(|n| mask[n * w_total + col..n * w_total + col + width].to_vec())
                    .collect(),
                &[rows, width],
            )
            .unwrap(),
        )
        .unwrap();
    let got = down(&ops, &out);
    for n in 0..rows {
        for j in 0..width {
            let m = mask[n * w_total + col + j];
            let e = eager.contiguous().as_slice().unwrap()[n * width + j];
            let g = got[n * w_total + col + j];
            let w = if m == 0.0 { 0.0 } else { e };
            assert!(
                (w.is_nan() && g.is_nan()) || w.to_bits() == g.to_bits(),
                "concat vs eager [{n},{j}]"
            );
        }
    }

    let gb = up(&ops, values(rows * w_total, 4), &[rows, w_total]);
    let g_host = down(&ops, &gb);
    let mut out = up(&ops, vec![9.0; rows * width], &[rows * width]);
    assert_no_wait(|t| {
        ops.split_dropout_backward_tracked(
            DeviceBufferView::new(&gb, 0, &ms).unwrap(),
            DeviceBufferView::new(&mb, 0, &ms).unwrap(),
            block,
            width,
            &mut out,
            0,
            t,
        )
        .expect("split")
    });
    let mut want = vec![9.0f32; rows * width];
    split_dropout_backward_ref(&g_host, &mask, rows, block, width, &mut want, 0).unwrap();
    same_ftz(&down(&ops, &out), &want, "split_dropout_backward");

    // fill_rows（-0 と NaN payload のビットを保つ）
    let mut dst = up(&ops, vec![1.0; 30], &[30]);
    let rowsp = RowFill {
        offset: 2,
        row_len: 5,
        row_start: 1,
        row_count: 3,
        value: -0.0,
    };
    assert_no_wait(|t| ops.fill_rows_tracked(&mut dst, rowsp, t).expect("fill"));
    let got = down(&ops, &dst);
    let mut want = vec![1.0f32; 30];
    want[7..22].fill(-0.0);
    same(&got, &want, "fill_rows");
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn gemm_nn_auto_tracked_matches_eager_route_and_bits() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    let gemm = context_cache::cached_gemm(&ctx).expect("gemm");
    // C3 の形・揃った形・offset あり・split-K になりうる大きい K。
    for (m, n, k, a_off, out_off) in [
        (64usize, 9usize, 384usize, 0usize, 0usize),
        (53, 9, 384, 0, 0),
        (64, 16, 384, 0, 0),
        (53, 9, 384, 5, 3),
        (128, 64, 4096, 0, 0),
        (64, 64, 2048, 0, 0),
    ] {
        let a = finite_values(a_off + m * k, m + k);
        let b = finite_values(k * n, n + k);
        let a_buf = up(&ops, a.clone(), &[a_off + m * k]);
        let b_buf = up(&ops, b.clone(), &[k * n]);
        let (a_shape, b_shape) = ([m, k], [k, n]);
        let av = DeviceBufferView::new(&a_buf, a_off, &a_shape).unwrap();
        let bv = DeviceBufferView::new(&b_buf, 0, &b_shape).unwrap();
        let mut out = up(&ops, vec![5.0; out_off + m * n + 1], &[out_off + m * n + 1]);
        let token = DispatchFailureCell::new();
        let route =
            gemm_nn_auto_tracked_impl(av, bv, GemmNnDims { m, n, k }, &mut out, out_off, &token)
                .expect("tracked");
        let got = down(&ops, &out);
        assert!(!token.is_set());
        let (want, want_route) = gemm
            .dispatch_auto_with_route(&ctx, &a[a_off..], &b, m, n, k)
            .expect("dispatch_auto");
        assert_eq!(route, want_route, "route ({m},{n},{k})");
        same(
            &got[out_off..out_off + m * n],
            &want,
            &format!("gemm ({m},{n},{k})"),
        );
        let eager = ops
            .gemm(
                &Tensor::new(a[a_off..].to_vec(), &[m, k]).unwrap(),
                &Tensor::new(b.clone(), &[k, n]).unwrap(),
            )
            .unwrap();
        same(
            &got[out_off..out_off + m * n],
            eager.as_slice().unwrap(),
            "gemm vs ops.gemm",
        );
        assert_eq!(got[..out_off], vec![5.0; out_off][..], "offset 前は不変");
        eprintln!("replay_gemm_nn ({m},{n},{k}) route={route:?} bit-match");
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn gemm_nn_auto_tracked_does_not_wait_and_rejects_bad_ranges() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (m, n, k) = (53usize, 9usize, 384usize);
    let a_buf = up(&ops, finite_values(m * k, 1), &[m, k]);
    let b_buf = up(&ops, finite_values(k * n, 2), &[k, n]);
    let (a_shape, b_shape) = ([m, k], [k, n]);
    let av = DeviceBufferView::new(&a_buf, 0, &a_shape).unwrap();
    let bv = DeviceBufferView::new(&b_buf, 0, &b_shape).unwrap();
    let mut out = up(&ops, vec![5.0; m * n], &[m, n]);
    assert_no_wait(|t| {
        ops.gemm_nn_auto_tracked(av, bv, GemmNnDims { m, n, k }, &mut out, 0, t)
            .expect("tracked")
    });
    // 出力区間が収まらない: Err で out は不変。
    let before = down(&ops, &out);
    let token = DispatchFailureCell::new();
    assert!(
        ops.gemm_nn_auto_tracked(av, bv, GemmNnDims { m, n, k }, &mut out, 1, &token)
            .is_err()
    );
    same(&down(&ops, &out), &before, "out unchanged");
    // 0 次元は Unsupported。
    assert!(
        ops.gemm_nn_auto_tracked(av, bv, GemmNnDims { m: 0, n, k }, &mut out, 0, &token)
            .is_err()
    );
}

/// 端数 53 の dW（K=53 の TN）が eager と同じ経路・bit になることの確認と記録。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tn_dw_k53_matches_eager() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    for rows in [53usize, 64] {
        let (inf, outf) = (384usize, 9usize);
        let x = finite_values(rows * inf, rows);
        let g = finite_values(rows * outf, rows + 1);
        let xt = Tensor::new(x.clone(), &[rows, inf])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let eager = ops
            .gemm_fp32_strict(&xt, &Tensor::new(g.clone(), &[rows, outf]).unwrap())
            .unwrap();
        let (xb, gb) = (up(&ops, x, &[rows, inf]), up(&ops, g, &[rows, outf]));
        let (xs, gs) = ([rows, inf], [rows, outf]);
        let mut out = up(&ops, vec![0.0; inf * outf], &[inf * outf]);
        let token = DispatchFailureCell::new();
        ops.gemm_fp32_strict_into_device_tracked(
            DeviceBufferView::new(&xb, 0, &xs).unwrap(),
            DeviceMatrixLayout::Transposed,
            DeviceBufferView::new(&gb, 0, &gs).unwrap(),
            DeviceMatrixLayout::RowMajor,
            &mut out,
            0,
            None,
            &token,
        )
        .expect("tn tracked");
        let got = down(&ops, &out);
        assert!(!token.is_set());
        same(&got, eager.contiguous().as_slice().unwrap(), "dW");
        eprintln!("tn dW K={rows} ({inf}x{outf}) bit-match with eager");
    }
}
