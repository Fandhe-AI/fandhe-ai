//! `CpuBackendOps::embedding_forward_device_*`・`embedding_backward_device_tracked` の受け入れ基準対応テスト
//! （イシュー #4388。決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§17）。
//!
//! # 判定
//! - forward: Tape の `Var::embedding`（gather）の出力と bit 一致（NaN のみクラス一致）。
//! - backward: Tape の Embedding VJP（ゼロへ scatter-add → `padding_idx` 行を 0）の重み勾配と bit 一致。
//!   部品は `f64` アキュムレータを index の行優先順に加え 1 回 `f32` へ丸めるので、scatter の `Add` と同一。
//! - 検査エラー（範囲外・NaN・非整数・形状・offset 範囲・overflow・`padding_idx`）では `out`・`grad` が
//!   一切変わらない（panic しない。REQ-8・OWASP A03）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, EmbeddingGradTarget, Tensor,
};

fn dev(mem: &CpuMemory, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    mem.upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(mem: &CpuMemory, b: &DeviceBuffer<f32>) -> Vec<f32> {
    mem.download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
    }
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

fn ids_f32(ids: &[i32]) -> Vec<f32> {
    ids.iter().map(|&i| i as f32).collect()
}

/// Tape の Embedding（forward 出力と重み勾配）。上流勾配は `dy`（`sum(y * dy)` の勾配）。
fn tape_embedding(
    w: &[f32],
    ids: &[i32],
    dy: &[f32],
    vocab: usize,
    dim: usize,
    padding_idx: Option<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let wv = tape.var(&Tensor::new(w.to_vec(), &[vocab, dim]).unwrap());
    let idx = Tensor::new(ids.to_vec(), &[ids.len()]).unwrap();
    let y = wv.embedding(&idx, padding_idx).unwrap();
    let out = y.value().contiguous().as_slice().unwrap().to_vec();
    let dyv = tape.var_no_grad(&Tensor::new(dy.to_vec(), &[ids.len(), dim]).unwrap());
    let loss = y.mul(&dyv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dw = grads
        .get(&wv)
        .unwrap()
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec();
    (out, dw)
}

const CASES: [(usize, usize, &[i32]); 5] = [
    (1, 1, &[0]),
    (4, 3, &[3, 0, 3, 3, 1]),
    (7, 33, &[6, 6, 6, 2, 0, 5, 5, 1, 6]),
    (5, 70, &[4]),
    (16, 8, &[0, 15, 15, 15, 15, 3, 3, 9, 9, 9, 1, 2, 3, 4]),
];

#[test]
fn forward_matches_tape_embedding_bit_exact() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for &(vocab, dim, ids) in &CASES {
        let mut w = fill(3, vocab * dim);
        if w.len() > 2 {
            w[0] = f32::NAN;
            w[1] = f32::INFINITY;
            w[2] = -0.0;
        }
        let (want, _) = tape_embedding(&w, ids, &vec![1.0; ids.len() * dim], vocab, dim, None);
        let wb = dev(&mem, &w, &[vocab, dim]);
        let ib = dev(&mem, &ids_f32(ids), &[ids.len()]);
        let got = ops
            .embedding_forward_device_tracked(view(&ib), view(&wb), &token)
            .unwrap();
        assert_eq!(got.shape(), [ids.len(), dim]);
        assert_bits(&read(&mem, &got), &want, "alloc");
        // `_into` は既存内容（ゴミ値）を読まず全要素を上書きする。
        let mut out = dev(&mem, &vec![7.0; ids.len() * dim], &[ids.len(), dim]);
        ops.embedding_forward_device_into_tracked(view(&ib), view(&wb), &mut out, &token)
            .unwrap();
        assert_bits(&read(&mem, &out), &want, "into");
    }
}

#[test]
fn backward_matches_tape_vjp_bit_exact_for_both_layouts_and_padding() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for &(vocab, dim, ids) in &CASES {
        let m = ids.len();
        let mut dy = fill(11, m * dim);
        if dy.len() > 3 {
            // 相殺・NaN・巨大値を含める（f64 蓄積と NaN 伝播の一致を見る）。
            dy[0] = 1e30;
            dy[1] = -1e30;
            dy[2] = f32::NAN;
        }
        let w = fill(2, vocab * dim);
        for padding_idx in [None, Some(ids[0] as usize), Some(vocab - 1)] {
            let (_, want) = tape_embedding(&w, ids, &dy, vocab, dim, padding_idx);
            let ib = dev(&mem, &ids_f32(ids), &[m]);
            for transposed in [false, true] {
                let (g, layout) = if transposed {
                    (
                        dev(&mem, &transpose(&dy, m, dim), &[dim, m]),
                        DeviceMatrixLayout::Transposed,
                    )
                } else {
                    (dev(&mem, &dy, &[m, dim]), DeviceMatrixLayout::RowMajor)
                };
                // 範囲の前後にゴミ値を置き、範囲全体の上書き（加算しない）と範囲外の不変を確かめる。
                let offset = 3;
                let total = vocab * dim;
                let mut grad = dev(&mem, &vec![9.0; offset + total + 2], &[offset + total + 2]);
                let target = EmbeddingGradTarget {
                    offset,
                    num_embeddings: vocab,
                    padding_idx,
                };
                ops.embedding_backward_device_tracked(
                    view(&ib),
                    view(&g),
                    layout,
                    target,
                    &mut grad,
                    &token,
                )
                .unwrap();
                let got = read(&mem, &grad);
                assert_bits(&got[offset..offset + total], &want, "dW");
                assert_eq!(&got[..offset], &[9.0; 3], "before range untouched");
                assert_eq!(&got[offset + total..], &[9.0; 2], "after range untouched");
            }
        }
    }
}

#[test]
fn invalid_inputs_are_rejected_before_any_write() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let (vocab, dim) = (4usize, 3usize);
    let w = dev(&mem, &fill(1, vocab * dim), &[vocab, dim]);
    let bad_ids: [&[f32]; 6] = [
        &[0.0, -1.0],
        &[0.0, 4.0],
        &[f32::NAN, 1.0],
        &[1.5, 1.0],
        &[f32::INFINITY, 1.0],
        &[1e30, 1.0],
    ];
    for bad in bad_ids {
        let ib = dev(&mem, bad, &[2]);
        assert!(matches!(
            ops.embedding_forward_device_tracked(view(&ib), view(&w), &token),
            Err(BackendError::InvalidArgument(_))
        ));
        let mut out = dev(&mem, &[5.0; 6], &[2, dim]);
        assert!(matches!(
            ops.embedding_forward_device_into_tracked(view(&ib), view(&w), &mut out, &token),
            Err(BackendError::InvalidArgument(_))
        ));
        assert_eq!(read(&mem, &out), vec![5.0; 6], "out unchanged");
        let g = dev(&mem, &[1.0; 6], &[2, dim]);
        let mut grad = dev(&mem, &[5.0; 12], &[12]);
        let target = EmbeddingGradTarget {
            offset: 0,
            num_embeddings: vocab,
            padding_idx: None,
        };
        assert!(matches!(
            ops.embedding_backward_device_tracked(
                view(&ib),
                view(&g),
                DeviceMatrixLayout::RowMajor,
                target,
                &mut grad,
                &token
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        assert_eq!(read(&mem, &grad), vec![5.0; 12], "grad unchanged");
    }
    assert!(!token.is_set());

    // 形状・offset・padding_idx。
    let ib = dev(&mem, &[0.0, 1.0], &[2]);
    let g = dev(&mem, &[1.0; 6], &[2, dim]);
    let mk = |offset, vocab, padding_idx| EmbeddingGradTarget {
        offset,
        num_embeddings: vocab,
        padding_idx,
    };
    let cases = [
        mk(1, vocab, None),          // 範囲外（12 + 1 > 12）
        mk(usize::MAX, vocab, None), // overflow
        mk(0, vocab, Some(vocab)),   // padding_idx >= V
        mk(0, usize::MAX, None),     // V*D の overflow
    ];
    for t in cases {
        let mut grad = dev(&mem, &[5.0; 12], &[12]);
        assert!(
            ops.embedding_backward_device_tracked(
                view(&ib),
                view(&g),
                DeviceMatrixLayout::RowMajor,
                t,
                &mut grad,
                &token
            )
            .is_err(),
            "{t:?}"
        );
        assert_eq!(read(&mem, &grad), vec![5.0; 12], "grad unchanged {t:?}");
    }
    // g の行数が ids の長さと違う・rank 違い。
    let g3 = dev(&mem, &[1.0; 9], &[3, dim]);
    let mut grad = dev(&mem, &[5.0; 12], &[12]);
    assert!(matches!(
        ops.embedding_backward_device_tracked(
            view(&ib),
            view(&g3),
            DeviceMatrixLayout::RowMajor,
            mk(0, vocab, None),
            &mut grad,
            &token
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    let ib2 = dev(&mem, &[0.0, 1.0], &[1, 2]);
    assert!(matches!(
        ops.embedding_forward_device_tracked(view(&ib2), view(&w), &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    let w1 = dev(&mem, &[0.0; 4], &[4]);
    assert!(matches!(
        ops.embedding_forward_device_tracked(view(&ib), view(&w1), &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    // `_into` の出力形状違い。
    let mut bad_out = dev(&mem, &[5.0; 4], &[2, 2]);
    assert!(matches!(
        ops.embedding_forward_device_into_tracked(view(&ib), view(&w), &mut bad_out, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert_eq!(read(&mem, &bad_out), vec![5.0; 4]);
}
