//! `nn::Mean`（任意 1 軸の平均層。イシュー #4406・親 #4405。設計は
//! `docs/compat-permute-mean-pool-fit-verbose-decision.md` §11・§5）の受け入れ条件検証。
//!
//! - 手計算例（厳密に表現できる値だけ）と `Var::mean_dims` との bit 一致、`keepdim` 両方。
//! - tape 経路（`forward`）と host 経路（`forward_host`）の値・形状・エラー variant の一致。
//! - backward: 上流勾配が縮約軸長 `n` で割られて全位置へ複製される（`1/n` の独立検証）。
//! - gradcheck（承認済みの閾値組 `eps=1e-3`・`atol=1e-3`・`rtol=1e-2`・`tau=1e-4` のみ使用）。
//! - 構築時の `dim == 0` 拒否、forward 時の軸範囲外・縮約長 0 の拒否（失敗時に tape へ
//!   ノードを残さない）。
//!
//! 新しい `Op`・カーネルは追加していないため、本テストは CPU の参照バックエンドだけで完結する。

mod common;

use fandhe_ai_autodiff::gradcheck::{GradcheckOptions, gradcheck};
use fandhe_ai_autodiff::nn::{Mean, Module};
use fandhe_ai_autodiff::{AutodiffError, Tape};
use fandhe_ai_tensor_core::{ShapeError, Tensor};

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は事前に一致させている")
}

/// 失敗時は panic する（`unwrap_or_default` で空ベクトルに潰して比較が空振りするのを避ける）。
fn dense(tensor: &Tensor<f32>) -> Vec<f32> {
    tensor
        .contiguous()
        .as_slice()
        .expect("contiguous() 直後は必ず as_slice() が Some を返す")
        .to_vec()
}

fn assert_bit_exact(label: &str, a: &Tensor<f32>, b: &Tensor<f32>) {
    assert_eq!(a.shape(), b.shape(), "{label}: shape が一致しない");
    let av = dense(a);
    let bv = dense(b);
    assert_eq!(av.len(), bv.len(), "{label}: 要素数が一致しない");
    for (i, (&x, &y)) in av.iter().zip(bv.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: bit 不一致（a={x}, b={y}）"
        );
    }
}

fn seq_input(shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    t((0..n).map(|v| v as f32).collect(), shape)
}

/// 任意値（2 のべきでない縮約長を含む）の入力。厳密な手計算には使わず bit 一致比較専用。
fn wobbly_input(shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    t(
        (0..n)
            .map(|v| ((v * 37 % 23) as f32) * 0.173 - 1.9)
            .collect(),
        shape,
    )
}

fn tape_forward(layer: &Mean, x: &Tensor<f32>) -> Tensor<f32> {
    let tape = Tape::new_with_ops(common::naive_ops());
    let xv = tape.var(x);
    layer.forward(&xv).unwrap().to_tensor()
}

fn host_forward(layer: &Mean, x: &Tensor<f32>) -> Tensor<f32> {
    let ops = common::naive_ops();
    layer.forward_host(ops.as_ref(), x).unwrap()
}

// --- 1. 手計算例 ---

#[test]
fn hand_computed_dim1_and_dim2_both_keepdim() {
    let x = seq_input(&[2, 3, 4]);

    // dim 1: 各 [b, :, d] の 3 要素平均。b=0 は (d, d+4, d+8) の平均 = d + 4。
    let l = Mean::new(1, false).unwrap();
    for y in [tape_forward(&l, &x), host_forward(&l, &x)] {
        assert_eq!(y.shape(), &[2, 4]);
        assert_eq!(dense(&y), vec![4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0]);
    }
    let l = Mean::new(1, true).unwrap();
    for y in [tape_forward(&l, &x), host_forward(&l, &x)] {
        assert_eq!(y.shape(), &[2, 1, 4]);
        assert_eq!(dense(&y), vec![4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0]);
    }

    // dim 2: 各 [b, t, :] の 4 要素平均 = 4t + 1.5（b=0）。
    let l = Mean::new(2, false).unwrap();
    for y in [tape_forward(&l, &x), host_forward(&l, &x)] {
        assert_eq!(y.shape(), &[2, 3]);
        assert_eq!(dense(&y), vec![1.5, 5.5, 9.5, 13.5, 17.5, 21.5]);
    }
    let l = Mean::new(2, true).unwrap();
    for y in [tape_forward(&l, &x), host_forward(&l, &x)] {
        assert_eq!(y.shape(), &[2, 3, 1]);
    }
}

#[test]
fn matches_var_mean_dims_for_ranks_2_to_4_bit_exact() {
    for shape in [vec![3, 5], vec![2, 3, 7], vec![2, 3, 5, 6]] {
        let x = wobbly_input(&shape);
        for dim in 1..shape.len() {
            for keepdim in [false, true] {
                let layer = Mean::new(dim, keepdim).unwrap();
                let tape = Tape::new_with_ops(common::naive_ops());
                let xv = tape.var(&x);
                let reference = xv.mean_dims(&[dim], keepdim).unwrap().to_tensor();
                let label = format!("shape={shape:?} dim={dim} keepdim={keepdim}");
                assert_bit_exact(
                    &format!("tape {label}"),
                    &layer.forward(&xv).unwrap().to_tensor(),
                    &reference,
                );
                assert_bit_exact(
                    &format!("host {label}"),
                    &host_forward(&layer, &x),
                    &reference,
                );
            }
        }
    }
}

#[test]
fn non_contiguous_input_matches_between_tape_and_host() {
    // [2,4,3] を permute して [2,3,4] の非 contiguous view にする。
    let base = wobbly_input(&[2, 4, 3]);
    let x = base.permute(&[0, 2, 1]).unwrap();
    assert!(!x.is_contiguous(), "前提: 入力は非 contiguous");
    let layer = Mean::new(1, false).unwrap();
    let via_tape = tape_forward(&layer, &x);
    let via_host = host_forward(&layer, &x);
    assert_bit_exact("non-contiguous tape vs host", &via_tape, &via_host);
    assert_eq!(via_host.shape(), &[2, 4]);
}

#[test]
fn zero_length_non_reduced_axis_is_accepted() {
    let x = t(Vec::new(), &[0, 3, 4]);
    let layer = Mean::new(1, false).unwrap();
    assert_eq!(tape_forward(&layer, &x).shape(), &[0, 4]);
    assert_eq!(host_forward(&layer, &x).shape(), &[0, 4]);
}

// --- 2. backward（1/n の独立検証） ---

fn backward_dx(layer: &Mean, x: &Tensor<f32>, g: &Tensor<f32>) -> Vec<f32> {
    let tape = Tape::new_with_ops(common::naive_ops());
    let xv = tape.var(x);
    let gv = tape.var(g);
    let y = layer.forward(&xv).unwrap();
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    dense(grads.get(&xv).unwrap().unwrap())
}

#[test]
fn backward_divides_upstream_by_reduced_length_and_broadcasts() {
    // 縮約軸 T = 3（2 のべきでない）と T = 4。dx[b,t,d] == g[b,d] / T（bit 一致）。
    for t_len in [3usize, 4] {
        let (b, d) = (2usize, 5usize);
        let x = wobbly_input(&[b, t_len, d]);
        let g_data: Vec<f32> = (0..b * d).map(|i| 0.7 * (i as f32) - 2.3).collect();
        for keepdim in [false, true] {
            let g_shape: Vec<usize> = if keepdim { vec![b, 1, d] } else { vec![b, d] };
            let g = t(g_data.clone(), &g_shape);
            let dx = backward_dx(&Mean::new(1, keepdim).unwrap(), &x, &g);
            assert_eq!(dx.len(), b * t_len * d);
            for bi in 0..b {
                for ti in 0..t_len {
                    for di in 0..d {
                        let got = dx[(bi * t_len + ti) * d + di];
                        let want = g_data[bi * d + di] / t_len as f32;
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "T={t_len} keepdim={keepdim} [{bi},{ti},{di}]: got={got} want={want}"
                        );
                    }
                }
            }
            // `1/n` を掛けずに g をそのまま複製する実装とは一致しない。
            let replicated: Vec<f32> = (0..b * t_len * d)
                .map(|i| g_data[(i / (t_len * d)) * d + i % d])
                .collect();
            assert_ne!(dx, replicated, "T={t_len}: 1/n の係数が掛かっていない");
        }
    }
}

#[test]
fn backward_with_reduction_on_last_axis() {
    // 縮約軸が末尾（dim 2、長さ 4）。dx[b,t,d] == g[b,t] / 4。
    let x = wobbly_input(&[2, 3, 4]);
    let g_data: Vec<f32> = (0..6).map(|i| 1.0 + i as f32).collect();
    let g = t(g_data.clone(), &[2, 3]);
    let dx = backward_dx(&Mean::new(2, false).unwrap(), &x, &g);
    for (i, &got) in dx.iter().enumerate() {
        assert_eq!(got.to_bits(), (g_data[i / 4] / 4.0).to_bits(), "[{i}]");
    }
}

// --- 3. gradcheck ---

fn run_gradcheck(shape: &[usize], dim: usize, keepdim: bool) -> usize {
    let x = wobbly_input(shape);
    let layer = Mean::new(dim, keepdim).unwrap();
    let out_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| {
            if i == dim {
                keepdim.then_some(1)
            } else {
                Some(s)
            }
        })
        .collect();
    let numel: usize = out_shape.iter().product();
    // 出力ごとに非対称な重みを掛けて係数（1/n）の誤りを検出できるようにする。
    let w = t(
        (0..numel).map(|i| 0.3 + 0.41 * (i as f32)).collect(),
        &out_shape,
    );
    let opts = GradcheckOptions::new(1e-3, 1e-3, 1e-2, 1e-4).unwrap();
    let report = gradcheck(
        || Ok(Tape::new_with_ops(common::naive_ops())),
        |tape, xs| {
            let y = layer.forward(&xs[0])?;
            let wv = tape.var(&w);
            Ok(y.mul(&wv)?.sigmoid())
        },
        &[x],
        &opts,
    )
    .unwrap();
    assert!(report.passed(), "gradcheck 不合格: {report:?}");
    report.checked_elements()
}

#[test]
fn gradcheck_passes_for_both_keepdim() {
    // 出力要素数 8 × 入力要素数 24 = 192。
    assert_eq!(run_gradcheck(&[2, 3, 4], 1, false), 8 * 24);
    assert_eq!(run_gradcheck(&[2, 3, 4], 1, true), 8 * 24);
}

#[test]
fn gradcheck_passes_for_rank4_middle_axis() {
    run_gradcheck(&[2, 2, 3, 2], 2, false);
}

// --- 4. エラー ---

#[test]
fn new_rejects_batch_axis() {
    for keepdim in [false, true] {
        assert!(matches!(
            Mean::new(0, keepdim),
            Err(AutodiffError::InvalidArgument(_))
        ));
    }
}

fn is_axis_out_of_range(e: &AutodiffError) -> bool {
    matches!(e, AutodiffError::Shape(ShapeError::AxisOutOfRange { .. }))
}

#[test]
fn out_of_range_axis_is_rejected_on_both_paths_without_tape_growth() {
    let ops = common::naive_ops();
    for (shape, dim) in [(vec![4usize], 1usize), (vec![2, 3, 4], 3), (vec![2, 3], 9)] {
        let x = seq_input(&shape);
        let layer = Mean::new(dim, false).unwrap();

        let tape = Tape::new_with_ops(common::naive_ops());
        let xv = tape.var(&x);
        let before = tape.len();
        let err = layer.forward(&xv).unwrap_err();
        assert!(is_axis_out_of_range(&err), "tape: {err:?}");
        assert_eq!(tape.len(), before, "失敗時に tape へノードを残さない");

        let err = layer.forward_host(ops.as_ref(), &x).unwrap_err();
        assert!(is_axis_out_of_range(&err), "host: {err:?}");
    }
}

#[test]
fn zero_length_reduced_axis_is_rejected_on_both_paths_with_same_variant() {
    let x = t(Vec::new(), &[2, 0, 4]);
    let layer = Mean::new(1, false).unwrap();
    let ops = common::naive_ops();

    let tape = Tape::new_with_ops(common::naive_ops());
    let xv = tape.var(&x);
    let before = tape.len();
    let tape_err = layer.forward(&xv).unwrap_err();
    assert!(matches!(tape_err, AutodiffError::InvalidArgument(_)));
    assert_eq!(tape.len(), before, "失敗時に tape へノードを残さない");

    let host_err = layer.forward_host(ops.as_ref(), &x).unwrap_err();
    assert!(matches!(host_err, AutodiffError::InvalidArgument(_)));
}

// --- 5. Module 契約 ---

#[test]
fn is_pooling_true_and_no_parameters() {
    let layer = Mean::new(1, false).unwrap();
    assert!(Module::is_pooling(&layer));
    assert_eq!(layer.dim(), 1);
    assert!(!layer.keepdim());
    assert!(Module::named_parameters(&layer).is_empty());
}
