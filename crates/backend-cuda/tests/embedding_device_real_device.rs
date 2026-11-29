//! イシュー #4506: `CudaBackendOps` の Embedding デバイス版 3 入口（`embedding_forward_device_tracked`・
//! `embedding_forward_device_into_tracked`・`embedding_backward_device_tracked`）の実機検証
//! （`#[ignore]` 分離。CUDA 実機必須）。承認記録
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19、決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §17。
//!
//! 判定は **bit 一致**（NaN はクラス一致）で、tolerance は使わない。比較先は同一デバイス（同じ
//! `CudaBackendOps`）の独立した参照経路 = `Tape` の `Var::embedding`（forward の gather・backward の
//! Embedding VJP = CUDA `scatter_add_f32` の f64 逐次加算 + `padding_idx` 行の 0 上書き）。
//! - weight・ids・grad は 4 の倍数でない offset の部分ビューにも置く（カーネルは `float4` を使わない）。
//! - grad の範囲外は変わらない。不正 id は forward が該当行 NaN、backward が範囲全体 NaN（承認済みの CPU 契約との差）。
//! - 拒否（`Err`）では何も書かない。空形状の契約と、1 要素の変化を検出できること（感度）も確かめる。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test embedding_device_real_device -- --ignored --nocapture --test-threads=1
//! ```
//! 実機で成立した場合も、正式な実機検証記録は GB10 の #4509 で取る（本テストの結果を「検証済み」と書かない）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    BackendOps, DeviceBuffer, DeviceBufferView, DeviceMatrixLayout, DispatchFailureCell,
    EmbeddingGradTarget, Tensor,
};

fn cuda() -> CudaBackendOps {
    let device =
        CudaDevice::new(0).expect("CUDA device 0 must be available on ignored test runner");
    CudaBackendOps::new(device.ordinal())
}

fn upload(ops: &CudaBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data.to_vec(), shape).expect("tensor"))
        .expect("upload")
}

fn download(ops: &CudaBackendOps, buf: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .download(buf)
        .expect("download")
        .as_slice()
        .expect("contiguous")
        .to_vec()
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

/// 一般乱数に -0.0・NaN・±inf・非正規化数・2^24 を混ぜる。
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let specials = [
        -0.0f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        16_777_216.0,
        -16_777_216.0,
        1.0,
    ];
    (0..n)
        .map(|i| {
            let r = lcg(&mut s);
            if r.is_multiple_of(13) {
                specials[(r as usize / 13) % specials.len()]
            } else {
                ((r % 20_001) as f32 - 10_000.0) * 1.0e-3 + i as f32 * 1.0e-6
            }
        })
        .collect()
}

/// 有限値のみ（loss の勾配に NaN が混ざらない構成。感度検査用）。
fn finite_values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| ((lcg(&mut s) % 2001) as f32 - 1000.0) * 1.0e-3)
        .collect()
}

/// 重複を多く含む ids（先頭・末尾の行を必ず含む）。
fn ids_for(m: usize, v: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..m)
        .map(|i| match i {
            0 => 0.0,
            1 => (v - 1) as f32,
            _ => (lcg(&mut s) as usize % v) as f32,
        })
        .collect()
}

fn same(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: len");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{what}[{i}]: expected NaN, got {a}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{what}[{i}]: {a} vs {e}");
        }
    }
}

/// `Tape`（同一 `CudaBackendOps`）の Embedding 参照: `(y, dW)`。`dy` は loss = Σ y·dy の係数
/// （dW の入力 `g` そのもの）。
fn tape_reference(
    weight: &[f32],
    (v, d): (usize, usize),
    ids: &[f32],
    dy: &[f32],
    padding: Option<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let m = ids.len();
    let tape = Tape::new_with_ops(Box::new(cuda()));
    let w = tape.var(&Tensor::new(weight.to_vec(), &[v, d]).unwrap());
    let ids_i32 = Tensor::<i32>::new(ids.iter().map(|&f| f as i32).collect(), &[m]).unwrap();
    let c = tape.var(&Tensor::new(dy.to_vec(), &[m, d]).unwrap());
    let y = w.embedding(&ids_i32, padding).expect("tape embedding");
    let y_val = y.to_tensor().as_slice().expect("y").to_vec();
    let loss = y.mul(&c).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).expect("tape backward");
    let dw = grads
        .get(&w)
        .expect("grad lookup")
        .expect("dW present")
        .as_slice()
        .expect("dW contiguous")
        .to_vec();
    (y_val, dw)
}

fn view<'a>(b: &'a DeviceBuffer<f32>, offset: usize, shape: &'a [usize]) -> DeviceBufferView<'a> {
    DeviceBufferView::new(b, offset, shape).expect("view")
}

/// `data` の先頭に `lead` 個の番兵を置いた 1 次元バッファ（部分ビューの offset 検証用）。
fn upload_with_lead(ops: &CudaBackendOps, lead: usize, data: &[f32]) -> DeviceBuffer<f32> {
    let mut all = vec![777.25f32; lead];
    all.extend_from_slice(data);
    all.extend_from_slice(&[888.5; 3]);
    upload(ops, &all, &[all.len()])
}

const SHAPES: [(usize, usize, usize); 8] = [
    (1, 1, 1),
    (7, 5, 3),
    (33, 300, 37),
    (256, 64, 8),
    (257, 300, 37),
    (40, 4, 6),
    (64, 1000, 16),
    (5, 2, 129),
];

#[test]
#[ignore = "CUDA 実機必須"]
fn forward_matches_tape_bitwise_with_offset_views() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    for (m, v, d) in SHAPES {
        let ids = ids_for(m, v, 1 + m as u64);
        let w = values(v * d, 7 + v as u64);
        let dy = finite_values(m * d, 3);
        let (want_y, _) = tape_reference(&w, (v, d), &ids, &dy, None);
        // offset 3・5（4 の倍数でない）の部分ビューで渡す。
        let (ib, wb) = (upload_with_lead(&cu, 3, &ids), upload_with_lead(&cu, 5, &w));
        let (ids_shape, w_shape) = ([m], [v, d]);
        let got = cu
            .embedding_forward_device_tracked(
                view(&ib, 3, &ids_shape),
                view(&wb, 5, &w_shape),
                &token,
            )
            .expect("cuda forward");
        assert_eq!(got.shape(), &[m, d]);
        same(
            &download(&cu, &got),
            &want_y,
            &format!("fwd m={m} V={v} D={d}"),
        );

        // `_into`: 既存内容（NaN）を読まず全要素を上書きする。
        let mut out = upload(&cu, &vec![f32::NAN; m * d], &[m, d]);
        cu.embedding_forward_device_into_tracked(
            view(&ib, 3, &ids_shape),
            view(&wb, 5, &w_shape),
            &mut out,
            &token,
        )
        .expect("cuda forward into");
        same(&download(&cu, &out), &want_y, &format!("fwd into m={m}"));
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn backward_matches_tape_bitwise_for_both_layouts_and_padding() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    for (m, v, d) in SHAPES {
        for transposed in [false, true] {
            for padding in [None, Some(0usize), Some(v - 1)] {
                let ids = ids_for(m, v, 3 + m as u64);
                let w = values(v * d, 5);
                let dy = values(m * d, 11 + d as u64);
                let (_, want_dw) = tape_reference(&w, (v, d), &ids, &dy, padding);

                // 格納: RowMajor は `[m, D]`、Transposed は `[D, m]`（論理形は同じ）。
                let (g_store, g_shape): (Vec<f32>, [usize; 2]) = if transposed {
                    let mut t = vec![0.0; m * d];
                    for i in 0..m {
                        for k in 0..d {
                            t[k * m + i] = dy[i * d + k];
                        }
                    }
                    (t, [d, m])
                } else {
                    (dy.clone(), [m, d])
                };
                let layout = if transposed {
                    DeviceMatrixLayout::Transposed
                } else {
                    DeviceMatrixLayout::RowMajor
                };
                let offset = 5usize; // 4 の倍数でない
                let total = offset + v * d + 7;
                let sentinel = 123.5f32;
                let mut grad = upload(&cu, &vec![sentinel; total], &[total]);
                let (ib, gb) = (
                    upload_with_lead(&cu, 3, &ids),
                    upload_with_lead(&cu, 1, &g_store),
                );
                let ids_shape = [m];
                cu.embedding_backward_device_tracked(
                    view(&ib, 3, &ids_shape),
                    view(&gb, 1, &g_shape),
                    layout,
                    EmbeddingGradTarget {
                        offset,
                        num_embeddings: v,
                        padding_idx: padding,
                    },
                    &mut grad,
                    &token,
                )
                .expect("cuda backward");
                let got = download(&cu, &grad);
                let what = format!("bwd m={m} V={v} D={d} tr={transposed} pad={padding:?}");
                same(&got[offset..offset + v * d], &want_dw, &what);
                // 範囲の外は変わらない（上書きであり、範囲外へ書かない）。
                assert!(got[..offset].iter().all(|x| *x == sentinel), "{what}: head");
                assert!(
                    got[offset + v * d..].iter().all(|x| *x == sentinel),
                    "{what}: tail"
                );
            }
        }
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn backward_overwrites_instead_of_accumulating() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let (m, v, d) = (9usize, 4usize, 3usize);
    let ids = ids_for(m, v, 9);
    let dy = finite_values(m * d, 4);
    let (ib, gb) = (upload(&cu, &ids, &[m]), upload(&cu, &dy, &[m, d]));
    let mut grad = upload(&cu, &vec![1.0e6; v * d], &[v * d]);
    let target = EmbeddingGradTarget {
        offset: 0,
        num_embeddings: v,
        padding_idx: None,
    };
    let (ids_shape, g_shape) = ([m], [m, d]);
    let mut once = Vec::new();
    for _ in 0..2 {
        cu.embedding_backward_device_tracked(
            view(&ib, 0, &ids_shape),
            view(&gb, 0, &g_shape),
            DeviceMatrixLayout::RowMajor,
            target,
            &mut grad,
            &token,
        )
        .expect("backward");
        let got = download(&cu, &grad);
        if once.is_empty() {
            once = got;
        } else {
            same(&got, &once, "second call equals the first (overwrite)");
        }
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn invalid_ids_become_nan_rows_forward_and_nan_range_backward() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let (v, d) = (4usize, 3usize);
    let w: Vec<f32> = (0..v * d).map(|x| x as f32 + 0.5).collect();
    for bad in [
        f32::NAN,
        1.5,
        -1.0,
        v as f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        4_294_967_296.0,
    ] {
        let ids = [1.0f32, bad, 3.0];
        let m = ids.len();
        let (ib, wb) = (upload(&cu, &ids, &[m]), upload(&cu, &w, &[v, d]));
        let (ids_shape, w_shape) = ([m], [v, d]);
        let out = cu
            .embedding_forward_device_tracked(
                view(&ib, 0, &ids_shape),
                view(&wb, 0, &w_shape),
                &token,
            )
            .expect("forward must not fail on a bad id (NaN row)");
        let got = download(&cu, &out);
        assert!(got[..d].iter().all(|x| !x.is_nan()), "bad={bad}: row 0");
        assert!(got[d..2 * d].iter().all(|x| x.is_nan()), "bad={bad}: row 1");
        assert!(got[2 * d..].iter().all(|x| !x.is_nan()), "bad={bad}: row 2");
        assert_eq!(&got[..d], &w[d..2 * d], "row 0 is weight row 1");

        // backward: 範囲全体が NaN（padding 行も）。範囲の外は変わらない。
        let g = vec![1.0f32; m * d];
        let gb = upload(&cu, &g, &[m, d]);
        let g_shape = [m, d];
        let (offset, total) = (2usize, 2 + v * d + 2);
        let mut grad = upload(&cu, &vec![9.0; total], &[total]);
        cu.embedding_backward_device_tracked(
            view(&ib, 0, &ids_shape),
            view(&gb, 0, &g_shape),
            DeviceMatrixLayout::RowMajor,
            EmbeddingGradTarget {
                offset,
                num_embeddings: v,
                padding_idx: Some(0),
            },
            &mut grad,
            &token,
        )
        .expect("backward must not fail on a bad id (NaN range)");
        let got = download(&cu, &grad);
        assert!(
            got[offset..offset + v * d].iter().all(|x| x.is_nan()),
            "bad={bad}: whole range NaN"
        );
        assert!(got[..offset].iter().all(|x| *x == 9.0));
        assert!(got[offset + v * d..].iter().all(|x| *x == 9.0));
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn rejections_do_not_write() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let (m, v, d) = (3usize, 4usize, 2usize);
    let ids = [0.0f32, 1.0, 2.0];
    let (ib, gb) = (upload(&cu, &ids, &[m]), upload(&cu, &[1.0; 6], &[m, d]));
    let (ids_shape, g_shape) = ([m], [m, d]);
    let sentinel = 42.0f32;
    let mut grad = upload(&cu, &vec![sentinel; v * d + 3], &[v * d + 3]);
    let rm = DeviceMatrixLayout::RowMajor;
    for target in [
        EmbeddingGradTarget {
            offset: 0,
            num_embeddings: v,
            padding_idx: Some(v),
        },
        EmbeddingGradTarget {
            offset: 4,
            num_embeddings: v,
            padding_idx: None,
        },
        EmbeddingGradTarget {
            offset: usize::MAX,
            num_embeddings: v,
            padding_idx: None,
        },
    ] {
        let r = cu.embedding_backward_device_tracked(
            view(&ib, 0, &ids_shape),
            view(&gb, 0, &g_shape),
            rm,
            target,
            &mut grad,
            &token,
        );
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "{target:?}: {r:?}"
        );
    }
    // 論理形の不一致（g の行数が ids と違う）。
    let g_bad_shape = [m + 1, d];
    let gb_bad = upload(&cu, &[1.0; 8], &[m + 1, d]);
    let r = cu.embedding_backward_device_tracked(
        view(&ib, 0, &ids_shape),
        view(&gb_bad, 0, &g_bad_shape),
        rm,
        EmbeddingGradTarget {
            offset: 0,
            num_embeddings: v,
            padding_idx: None,
        },
        &mut grad,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    assert!(
        download(&cu, &grad).iter().all(|x| *x == sentinel),
        "拒否では grad を書かない"
    );

    // forward `_into` の shape 不一致は out を書かない。
    let wb = upload(&cu, &vec![1.0; v * d], &[v, d]);
    let w_shape = [v, d];
    let mut out = upload(&cu, &vec![sentinel; m * d + 1], &[m * d + 1]);
    let r = cu.embedding_forward_device_into_tracked(
        view(&ib, 0, &ids_shape),
        view(&wb, 0, &w_shape),
        &mut out,
        &token,
    );
    assert!(r.is_err(), "{r:?}");
    assert!(download(&cu, &out).iter().all(|x| *x == sentinel));
}

#[test]
#[ignore = "CUDA 実機必須"]
fn empty_shape_contracts() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let rm = DeviceMatrixLayout::RowMajor;
    // forward: m == 0 は空の [0, D] を返す。`_into` は書き込み前に Unsupported。
    let (ib, wb) = (upload(&cu, &[], &[0]), upload(&cu, &[1.0; 6], &[3, 2]));
    let (ids_shape, w_shape) = ([0usize], [3usize, 2usize]);
    let out = cu
        .embedding_forward_device_tracked(view(&ib, 0, &ids_shape), view(&wb, 0, &w_shape), &token)
        .expect("empty forward");
    assert_eq!(out.shape(), &[0, 2]);
    let mut into = upload(&cu, &[], &[0, 2]);
    let r = cu.embedding_forward_device_into_tracked(
        view(&ib, 0, &ids_shape),
        view(&wb, 0, &w_shape),
        &mut into,
        &token,
    );
    assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    // forward: V == 0 で行がある → InvalidArgument（D によらない）。
    let ids3 = upload(&cu, &[0.0; 3], &[3]);
    for d in [0usize, 2] {
        let w0 = upload(&cu, &[], &[0, d]);
        let (s3, w0_shape) = ([3usize], [0usize, d]);
        let r = cu.embedding_forward_device_tracked(
            view(&ids3, 0, &s3),
            view(&w0, 0, &w0_shape),
            &token,
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }
    // backward: m == 0 は範囲を 0 で埋める（範囲の外は変えない）。
    let (v, d) = (3usize, 2usize);
    let g0 = upload(&cu, &[], &[0, d]);
    let g0_shape = [0usize, d];
    let mut grad = upload(&cu, &vec![5.0; 2 + v * d + 2], &[2 + v * d + 2]);
    cu.embedding_backward_device_tracked(
        view(&ib, 0, &ids_shape),
        view(&g0, 0, &g0_shape),
        rm,
        EmbeddingGradTarget {
            offset: 2,
            num_embeddings: v,
            padding_idx: None,
        },
        &mut grad,
        &token,
    )
    .expect("m == 0 backward");
    let got = download(&cu, &grad);
    assert!(got[2..2 + v * d].iter().all(|x| *x == 0.0));
    assert!(got[..2].iter().all(|x| *x == 5.0) && got[2 + v * d..].iter().all(|x| *x == 5.0));
    // backward: V*D == 0 は何も書かない（Ok）。
    let mut grad2 = upload(&cu, &[5.0; 4], &[4]);
    let (s3, g3_shape) = ([3usize], [3usize, 0usize]);
    let g3 = upload(&cu, &[], &[3, 0]);
    cu.embedding_backward_device_tracked(
        view(&ids3, 0, &s3),
        view(&g3, 0, &g3_shape),
        rm,
        EmbeddingGradTarget {
            offset: 0,
            num_embeddings: 4,
            padding_idx: None,
        },
        &mut grad2,
        &token,
    )
    .expect("D == 0 backward");
    assert!(download(&cu, &grad2).iter().all(|x| *x == 5.0));
}

/// 1 要素の変化を検出できること（比較が緩く常に通る状態の否定）。
#[test]
#[ignore = "CUDA 実機必須"]
fn single_element_change_is_detected() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let (m, v, d) = (6usize, 5usize, 4usize);
    let ids = ids_for(m, v, 21);
    let dy = finite_values(m * d, 6);
    let w = finite_values(v * d, 8);
    let run = |dy: &[f32], w: &[f32]| {
        let (ib, gb, wb) = (
            upload(&cu, &ids, &[m]),
            upload(&cu, dy, &[m, d]),
            upload(&cu, w, &[v, d]),
        );
        let (ids_shape, g_shape, w_shape) = ([m], [m, d], [v, d]);
        let mut grad = upload(&cu, &vec![0.0; v * d], &[v * d]);
        cu.embedding_backward_device_tracked(
            view(&ib, 0, &ids_shape),
            view(&gb, 0, &g_shape),
            DeviceMatrixLayout::RowMajor,
            EmbeddingGradTarget {
                offset: 0,
                num_embeddings: v,
                padding_idx: None,
            },
            &mut grad,
            &token,
        )
        .expect("backward");
        let y = cu
            .embedding_forward_device_tracked(
                view(&ib, 0, &ids_shape),
                view(&wb, 0, &w_shape),
                &token,
            )
            .expect("forward");
        (download(&cu, &grad), download(&cu, &y))
    };
    let (g0, y0) = run(&dy, &w);
    let mut dy2 = dy.clone();
    dy2[m * d - 1] += 0.25;
    let mut w2 = w.clone();
    w2[0] += 0.25;
    let (g1, y1) = run(&dy2, &w2);
    assert_ne!(
        g0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_ne!(
        y0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        y1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
