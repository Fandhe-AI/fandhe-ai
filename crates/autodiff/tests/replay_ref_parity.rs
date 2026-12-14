//! 再生部品のホスト参照核（`tensor_core::replay_ref`）と eager（`Var::transpose`・`Var::cat`・
//! `Var::dropout`・`Tape::backward`）の `to_bits` 一致（NaN はクラス一致）。
//! dropout のマスクは `manual_seed` と `rand` から `grad::dropout_mask` の規則で再現する。

mod common;

use std::sync::Mutex;

use fandhe_ai_autodiff::{Tape, Var};
use fandhe_ai_tensor_core::ColumnBlock;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::replay_ref::{
    concat_dropout_ref, split_dropout_backward_ref, transpose_copy_ref,
};

fn test_lock() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("fixture")
}

fn same(a: &[f32], b: &[f32], tag: &str) {
    assert_eq!(a.len(), b.len(), "{tag}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let ok = if x.is_nan() || y.is_nan() {
            x.is_nan() && y.is_nan()
        } else {
            x.to_bits() == y.to_bits()
        };
        assert!(ok, "{tag}[{i}]: {x:?} vs {y:?}");
    }
}

fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match (i + salt) % 11 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            k => (k as f32 - 6.0) * 0.37 + (i as f32) * 0.01,
        })
        .collect()
}

fn mask_for(seed: u64, shape: &[usize], p: f32) -> Vec<f32> {
    fandhe_ai_autodiff::manual_seed(seed);
    let u = fandhe_ai_autodiff::rand(shape).expect("rand");
    let scale = 1.0f32 / (1.0f32 - p);
    u.as_slice()
        .unwrap()
        .iter()
        .map(|&v| if v >= p { scale } else { 0.0 })
        .collect()
}

fn contig(g: &Tensor<f32>) -> Vec<f32> {
    g.contiguous().as_slice().unwrap().to_vec()
}

#[test]
fn transpose_forward_and_vjp_match_eager() {
    let _g = test_lock().lock().unwrap_or_else(|e| e.into_inner());
    let (b, tt, c) = (2usize, 5usize, 3usize);
    let emb = vals(b * tt * c, 0);
    let gup = vals(b * c * tt, 4);
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t(emb.clone(), &[b, tt, c]));
    let xt = x.transpose(1, 2).unwrap();
    let mut want = vec![0.0; b * c * tt];
    transpose_copy_ref(&emb, [b, tt, c], &mut want, 0).unwrap();
    same(&contig(&xt.value()), &want, "fwd");

    let gv = tape.var(&t(gup.clone(), &[b, c, tt]));
    let loss = xt.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads.get(&x).unwrap().unwrap();
    let mut want = vec![0.0; b * tt * c];
    transpose_copy_ref(&gup, [b, c, tt], &mut want, 0).unwrap();
    same(&contig(dx), &want, "vjp");
}

#[test]
fn concat_dropout_forward_and_split_backward_match_eager() {
    let _g = test_lock().lock().unwrap_or_else(|e| e.into_inner());
    let (n, widths, p) = (4usize, [3usize, 5, 4], 0.3f32);
    let w_total: usize = widths.iter().sum();
    let mask = mask_for(11, &[n, w_total], p);
    assert!(mask.contains(&0.0) && mask.iter().any(|&m| m != 0.0));
    let srcs: Vec<Vec<f32>> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| vals(n * w, i * 3))
        .collect();

    let tape = Tape::new_with_ops(common::naive_ops());
    let leaves: Vec<Var> = srcs
        .iter()
        .zip(&widths)
        .map(|(s, &w)| tape.var(&t(s.clone(), &[n, w])))
        .collect();
    let cat = Var::cat(&leaves, 1).unwrap();
    fandhe_ai_autodiff::manual_seed(11);
    let feat = cat.dropout(p, true).unwrap();

    let mut want = vec![f32::from_bits(0x7fc0_0001); n * w_total];
    let mut off = 0;
    for (s, &w) in srcs.iter().zip(&widths) {
        let blk = ColumnBlock {
            col_offset: off,
            total_cols: w_total,
        };
        concat_dropout_ref(s, n, w, &mask, blk, &mut want, 0).unwrap();
        off += w;
    }
    same(&contig(&feat.value()), &want, "fwd");

    let gup = vals(n * w_total, 5);
    let gv = tape.var(&t(gup.clone(), &[n, w_total]));
    let loss = feat.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let mut off = 0;
    for (leaf, &w) in leaves.iter().zip(&widths) {
        let blk = ColumnBlock {
            col_offset: off,
            total_cols: w_total,
        };
        let mut want = vec![0.0; n * w];
        split_dropout_backward_ref(&gup, &mask, n, blk, w, &mut want, 0).unwrap();
        let got = grads.get(leaf).unwrap().unwrap();
        same(&contig(got), &want, &format!("bwd@{off}"));
        off += w;
    }
}
