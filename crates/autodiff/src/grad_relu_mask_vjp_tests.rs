//! `elementwise_mul_mask` が変更前の実装（`dense_vec` 2 本 → 選択 → `build_tensor`）と
//! ビット単位で一致することを確かめる回帰テスト（`grad.rs` から `#[path]` で取り込む）。

use super::*;

fn tt(data: &[f32], shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data.to_vec(), shape).unwrap()
}

fn reference(g: &Tensor<f32>, x: &Tensor<f32>) -> Vec<u32> {
    let shape = g.shape().to_vec();
    let gd = dense_vec(g);
    let xd = dense_vec(x);
    let out: Vec<f32> = gd
        .iter()
        .zip(xd.iter())
        .map(|(&gv, &mv)| if mv > 0.0 { gv } else { 0.0 })
        .collect();
    dense_vec(&build_tensor(out, &shape))
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn actual(g: &Tensor<f32>, x: &Tensor<f32>) -> Vec<u32> {
    let out = elementwise_mul_mask(g, x, |v| v > 0.0);
    assert_eq!(out.shape(), g.shape());
    assert!(out.is_contiguous());
    assert_eq!(out.offset(), 0);
    dense_vec(&out).iter().map(|v| v.to_bits()).collect()
}

fn special() -> (Vec<f32>, Vec<f32>) {
    let nan_payload = f32::from_bits(0x7fc0_1234);
    let g = vec![
        1.0,
        -2.0,
        nan_payload,
        -0.0,
        f32::INFINITY,
        1e-40,
        3.0,
        -4.0,
        0.0,
        f32::NAN,
        5.0,
        -6.0,
        f32::NEG_INFINITY,
        7.0,
        -8.0,
        9.0,
        1.5,
        2.5,
        -3.5,
        -0.0,
    ];
    let x = vec![
        1.0,
        -1.0,
        0.0,
        -0.0,
        2.0,
        f32::NAN,
        -3.0,
        4.0,
        0.0,
        1.0,
        f32::NAN,
        -0.0,
        5.0,
        1e-40,
        -1e-40,
        6.0,
        -7.0,
        0.0,
        8.0,
        9.0,
    ];
    (g, x)
}

#[test]
fn contiguous_matches_reference_bitwise() {
    let (g, x) = special();
    let (g, x) = (tt(&g, &[4, 5]), tt(&x, &[4, 5]));
    for enabled in [false, true] {
        let _guard = fandhe_ai_tensor_core::alloc::override_enabled_for_scope(enabled);
        assert_eq!(actual(&g, &x), reference(&g, &x));
    }
}

#[test]
fn zero_mask_gives_positive_zero_and_nan_mask_gives_zero() {
    let g = tt(&[3.0, -3.0, 3.0], &[3]);
    let x = tt(&[0.0, -0.0, f32::NAN], &[3]);
    assert_eq!(actual(&g, &x), vec![0.0f32.to_bits(); 3]);
}

#[test]
fn nan_upstream_passes_through_when_mask_true() {
    let nan = f32::from_bits(0x7fc0_1234);
    let g = tt(&[nan, -0.0, f32::INFINITY], &[3]);
    let x = tt(&[1.0, 1.0, 1.0], &[3]);
    assert_eq!(
        actual(&g, &x),
        vec![nan.to_bits(), (-0.0f32).to_bits(), f32::INFINITY.to_bits()]
    );
}

#[test]
fn transposed_views_match_reference_bitwise() {
    let (g, x) = special();
    let (g, x) = (tt(&g, &[4, 5]), tt(&x, &[5, 4]));
    let xt = x.transpose_2d().unwrap();
    assert_eq!(actual(&g, &xt), reference(&g, &xt));
    let g2 = tt(&special().0, &[5, 4]);
    let gt = g2.transpose_2d().unwrap();
    let x2 = tt(&special().1, &[4, 5]);
    assert_eq!(actual(&gt, &x2), reference(&gt, &x2));
    let x3 = tt(&special().1, &[5, 4]).transpose_2d().unwrap();
    assert_eq!(actual(&gt, &x3), reference(&gt, &x3));
}

#[test]
fn rank3_transposed_view_matches_reference_bitwise() {
    let g: Vec<f32> = (0..24).map(|i| i as f32 - 12.0).collect();
    let x: Vec<f32> = (0..24)
        .map(|i| if i % 3 == 0 { -1.0 } else { i as f32 })
        .collect();
    let gt = tt(&g, &[2, 3, 4]).transpose(0, 2).unwrap();
    let x = tt(&x, &[4, 3, 2]);
    assert_eq!(actual(&gt, &x), reference(&gt, &x));
}
