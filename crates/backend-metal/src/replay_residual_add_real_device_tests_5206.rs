//! 残差加算 `residual_add_device_tracked` の実機確認（`#[ignore]`）。判定は bit 一致（NaN はクラス一致）で tolerance は使わない。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_residual_add_real_device_tests_5206 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;

const RM: DeviceMatrixLayout = DeviceMatrixLayout::RowMajor;
const TR: DeviceMatrixLayout = DeviceMatrixLayout::Transposed;

fn values(n: usize, seed: usize) -> Vec<f32> {
    let sp = [
        -0.0f32,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        -1.0e-40,
        f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        1.0 / 0.7,
    ];
    (0..n)
        .map(|i| {
            if (i + seed).is_multiple_of(5) {
                sp[(i * 3 + seed) % sp.len()]
            } else {
                ((i * 31 + seed) % 101) as f32 * 0.173 - 8.0
            }
        })
        .collect()
}

fn up(ops: &MetalBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data, shape).unwrap())
        .expect("upload")
}

fn down(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    context_cache::cached_context()
        .expect("ctx")
        .synchronize()
        .expect("sync");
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

/// 論理 `[m, n]` の行優先へ並べ直す（Transposed は格納 `[n, m]` の転置）。
fn logical(data: &[f32], off: usize, m: usize, n: usize, tr: bool) -> Vec<f32> {
    (0..m * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            data[off + if tr { j * m + i } else { k }]
        })
        .collect()
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn residual_add_matches_host_and_cpu_and_does_not_wait() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let shapes = [(1usize, 1usize), (3, 5), (7, 33), (16, 257), (32 * 128, 64)];
    let layouts = [(RM, RM), (TR, RM), (RM, TR), (TR, TR)];
    for &(m, n) in &shapes {
        for &(la, lb) in &layouts {
            for off in [0usize, 3] {
                let (ta, tb) = (la == TR, lb == TR);
                let sa: Vec<usize> = if ta { vec![n, m] } else { vec![m, n] };
                let sb: Vec<usize> = if tb { vec![n, m] } else { vec![m, n] };
                let da = values(off + m * n, 1);
                let db = values(m * n, 2);
                let (ba, bb) = (
                    up(&ops, da.clone(), &[da.len()]),
                    up(&ops, db.clone(), &[db.len()]),
                );
                let va = DeviceBufferView::new(&ba, off, &sa).unwrap();
                let vb = DeviceBufferView::new(&bb, 0, &sb).unwrap();
                let mut got = None;
                assert_no_wait(|t| {
                    got = Some(
                        ops.residual_merge_add_device_tracked(va, la, vb, lb, t)
                            .expect("add"),
                    );
                });
                let got = down(&ops, got.as_ref().unwrap());
                let (la_v, lb_v) = (logical(&da, off, m, n, ta), logical(&db, 0, m, n, tb));
                let host: Vec<f32> = la_v.iter().zip(&lb_v).map(|(a, b)| a + b).collect();
                same(
                    &got,
                    &host,
                    &format!("host {m}x{n} {la:?}/{lb:?} off={off}"),
                );

                let cpu_a = CpuBackendOps.memory_ops().unwrap();
                let (ca, cb) = (
                    cpu_a
                        .upload(&Tensor::new(da.clone(), &[da.len()]).unwrap())
                        .unwrap(),
                    cpu_a
                        .upload(&Tensor::new(db.clone(), &[db.len()]).unwrap())
                        .unwrap(),
                );
                let t = DispatchFailureCell::new();
                let cpu = CpuBackendOps
                    .residual_add_device_tracked(
                        DeviceBufferView::new(&ca, off, &sa).unwrap(),
                        la,
                        DeviceBufferView::new(&cb, 0, &sb).unwrap(),
                        lb,
                        &t,
                    )
                    .expect("cpu");
                let cpu = cpu_a
                    .download(&cpu)
                    .unwrap()
                    .contiguous()
                    .as_slice()
                    .unwrap()
                    .to_vec();
                same(&got, &cpu, &format!("cpu {m}x{n} {la:?}/{lb:?} off={off}"));
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn residual_add_merge_chain_matches_eager_accumulate() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (m, n) = (32 * 8usize, 64usize);
    let s: Vec<Vec<f32>> = (0..3).map(|k| values(m * n, 10 + k)).collect();
    let bufs: Vec<DeviceBuffer<f32>> = s.iter().map(|d| up(&ops, d.clone(), &[m, n])).collect();
    let shape = [m, n];
    let view = |i: usize| DeviceBufferView::new(&bufs[i], 0, &shape).unwrap();
    let token = DispatchFailureCell::new();
    let acc = ops
        .residual_merge_add_device_tracked(view(0), RM, view(1), RM, &token)
        .expect("first");
    let acc = ops
        .residual_merge_add_device_tracked(
            DeviceBufferView::new(&acc, 0, &shape).unwrap(),
            RM,
            view(2),
            RM,
            &token,
        )
        .expect("second");
    drop(bufs);
    let got = down(&ops, &acc);
    assert!(!token.is_set());
    let want: Vec<f32> = (0..m * n).map(|i| (s[0][i] + s[1][i]) + s[2][i]).collect();
    same(&got, &want, "chain");
}

fn v<'a>(
    b: &'a DeviceBuffer<f32>,
    off: usize,
    s: &'a [usize],
) -> Result<DeviceBufferView<'a>, BackendError> {
    DeviceBufferView::new(b, off, s)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn residual_add_contract_errors_do_not_encode() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("drain");
    let token = DispatchFailureCell::new();
    let before = ctx.diagnostic_batch_counters().encode_calls;
    let b4 = up(&ops, vec![1.0; 4], &[4]);
    let b6 = up(&ops, vec![1.0; 6], &[6]);
    let b8 = up(&ops, vec![1.0; 8], &[8]);

    // rank 違い
    let r = ops.residual_add_device_tracked(
        v(&b8, 0, &[2, 2, 2]).unwrap(),
        RM,
        v(&b4, 0, &[2, 2]).unwrap(),
        RM,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
    // 論理形の不一致
    let r = ops.residual_add_device_tracked(
        v(&b4, 0, &[2, 2]).unwrap(),
        RM,
        v(&b6, 0, &[2, 3]).unwrap(),
        RM,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
    // view の区間超過（view 構築で弾かれる場合は構築側の拒否を成功とみなす）
    if let Ok(va) = v(&b4, 1, &[2, 2]) {
        let r = ops.residual_add_device_tracked(va, RM, v(&b4, 0, &[2, 2]).unwrap(), RM, &token);
        assert!(r.is_err());
    }
    // CPU のバッファは DeviceMismatch
    let cpu = CpuBackendOps.memory_ops().unwrap();
    let c4 = cpu
        .upload(&Tensor::new(vec![1.0f32; 4], &[2, 2]).unwrap())
        .unwrap();
    let r = ops.residual_add_device_tracked(
        DeviceBufferView::new(&c4, 0, &[2, 2]).unwrap(),
        RM,
        v(&b4, 0, &[2, 2]).unwrap(),
        RM,
        &token,
    );
    assert!(matches!(r, Err(BackendError::DeviceMismatch)));
    assert_eq!(ctx.diagnostic_batch_counters().encode_calls, before);

    // 空は空バッファで encode しない
    let e = up(&ops, vec![], &[0, 4]);
    let out = ops
        .residual_add_device_tracked(
            v(&e, 0, &[0, 4]).unwrap(),
            RM,
            v(&e, 0, &[0, 4]).unwrap(),
            RM,
            &token,
        )
        .expect("empty");
    assert_eq!(out.numel(), 0);
    assert_eq!(ctx.diagnostic_batch_counters().encode_calls, before);
    assert!(!token.is_set());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn residual_add_forward_matches_metal_add_including_subnormals() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (m, n) = (4usize, 8usize);
    let mut da = values(m * n, 21);
    let mut db = values(m * n, 22);
    da[0] = f32::from_bits(0x0000_0003);
    db[0] = f32::from_bits(0x0000_0001);
    da[1] = f32::from_bits(0x0080_0000);
    db[1] = f32::from_bits(0x8000_0001);
    let (ba, bb) = (up(&ops, da.clone(), &[m, n]), up(&ops, db.clone(), &[m, n]));
    let shape = [m, n];
    let token = DispatchFailureCell::new();
    let got = ops
        .residual_add_device_tracked(
            DeviceBufferView::new(&ba, 0, &shape).unwrap(),
            RM,
            DeviceBufferView::new(&bb, 0, &shape).unwrap(),
            RM,
            &token,
        )
        .expect("forward");
    let got = down(&ops, &got);
    assert!(!token.is_set());
    let want = ops
        .add(
            &Tensor::new(da, &[m, n]).unwrap(),
            &Tensor::new(db, &[m, n]).unwrap(),
        )
        .expect("add");
    let want = want.contiguous().as_slice().unwrap().to_vec();
    same(&got, &want, "forward vs BackendOps::add");
}
