//! `nn::Permute`／`nn::Transpose`（イシュー #4403・親 #4402・設計 #4400・承認 #4401）の
//! 受け入れ条件検証。純粋な軸の並べ替え（view）なので REQ-2 複合判定より強い bit 完全一致で
//! 比較し、backward は `gradcheck`（承認済みの閾値組のみ）でも確認する。

mod common;

use fandhe_ai_autodiff::gradcheck::{GradcheckOptions, gradcheck};
use fandhe_ai_autodiff::nn::{Module, Permute, Transpose};
use fandhe_ai_autodiff::{AutodiffError, Tape};
use fandhe_ai_tensor_core::{ShapeError, Tensor};

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は事前に一致させている")
}

fn dense(tensor: &Tensor<f32>) -> Vec<f32> {
    // 取得失敗を空 Vec へ潰すと zip 比較が 0 要素で通過しうるため、失敗は panic にする。
    tensor
        .contiguous()
        .as_slice()
        .map(|s| s.to_vec())
        .expect("test fixture: contiguous() 後は as_slice が取得できるはず")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn seq(shape: &[usize]) -> Vec<f32> {
    let n: usize = shape.iter().product();
    (0..n).map(|v| v as f32 * 0.5 - 3.0).collect()
}

/// 素朴な添字ループの参照: `out[idx_out] = in[idx_in]`、`out_shape[k] = shape[perm[k]]`。
fn naive_permute(data: &[f32], shape: &[usize], perm: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let rank = shape.len();
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let mut in_strides = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        in_strides[k] = in_strides[k + 1] * shape[k + 1];
    }
    let total: usize = shape.iter().product();
    let mut out = vec![0.0f32; total];
    let mut idx = vec![0usize; rank];
    for slot in out.iter_mut() {
        let src: usize = idx
            .iter()
            .enumerate()
            .map(|(k, &i)| i * in_strides[perm[k]])
            .sum();
        *slot = data[src];
        for k in (0..rank).rev() {
            idx[k] += 1;
            if idx[k] < out_shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    (out, out_shape)
}

fn err_of<T>(result: Result<T, AutodiffError>) -> AutodiffError {
    match result {
        Err(err) => err,
        Ok(_) => panic!("expected Err"),
    }
}

fn new_tape_ok() -> Result<Tape, AutodiffError> {
    Ok(Tape::new_with_ops(common::naive_ops()))
}

fn approved_options() -> GradcheckOptions {
    GradcheckOptions::new(1e-3, 1e-3, 1e-2, 1e-4).expect("承認済みの閾値組")
}

#[test]
fn hand_computed_example_rank3() {
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t((0..24).map(|v| v as f32).collect(), &[2, 3, 4]));
    let y = Permute::new(vec![0, 2, 1]).unwrap().forward(&x).unwrap();
    assert_eq!(y.to_tensor().shape(), &[2, 4, 3]);
    assert_eq!(dense(&y.to_tensor())[..6], [0.0, 4.0, 8.0, 1.0, 5.0, 9.0]);
    let z = Transpose::new(1, 2).unwrap().forward(&x).unwrap();
    assert_eq!(bits(&dense(&z.to_tensor())), bits(&dense(&y.to_tensor())));
}

#[test]
fn forward_matches_naive_for_rank_2_to_5_and_asymmetric_perms() {
    let cases: Vec<(Vec<usize>, Vec<usize>)> = vec![
        (vec![3, 4], vec![0, 1]),
        (vec![2, 3, 4], vec![0, 2, 1]),
        (vec![2, 3, 4, 5], vec![0, 3, 1, 2]),
        (vec![2, 3, 4, 5], vec![0, 2, 3, 1]),
        (vec![2, 3, 4, 5], vec![0, 3, 2, 1]),
        (vec![2, 2, 3, 2, 3], vec![0, 4, 2, 1, 3]),
    ];
    for (shape, perm) in cases {
        let data = seq(&shape);
        let (expected, out_shape) = naive_permute(&data, &shape, &perm);
        let ops = common::naive_ops();
        let tape = Tape::new_with_ops(common::naive_ops());
        let layer = Permute::new(perm.clone()).unwrap();
        let input = t(data.clone(), &shape);
        let via_var = layer.forward(&tape.var(&input)).unwrap().to_tensor();
        assert_eq!(via_var.shape(), out_shape.as_slice(), "{shape:?} {perm:?}");
        assert_eq!(
            bits(&dense(&via_var)),
            bits(&expected),
            "{shape:?} {perm:?}"
        );
        let via_host = Module::forward_host(&layer, &*ops, &input).unwrap();
        assert_eq!(via_host.shape(), out_shape.as_slice(), "{shape:?} {perm:?}");
        assert_eq!(
            bits(&dense(&via_host)),
            bits(&expected),
            "{shape:?} {perm:?}"
        );
    }
}

#[test]
fn transpose_equals_permute_and_identity_is_noop() {
    let shape = [2usize, 3, 4, 5];
    let data = seq(&shape);
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t(data.clone(), &shape));
    let a = Transpose::new(1, 3).unwrap().forward(&x).unwrap();
    let b = Permute::new(vec![0, 3, 2, 1]).unwrap().forward(&x).unwrap();
    assert_eq!(bits(&dense(&a.to_tensor())), bits(&dense(&b.to_tensor())));
    for y in [
        Permute::new(vec![0, 1, 2, 3]).unwrap().forward(&x).unwrap(),
        Transpose::new(2, 2).unwrap().forward(&x).unwrap(),
    ] {
        assert_eq!(y.to_tensor().shape(), &shape);
        assert_eq!(bits(&dense(&y.to_tensor())), bits(&data));
    }
}

#[test]
fn backward_is_inverse_permutation_of_upstream_grad() {
    let shape = [2usize, 3, 4, 5];
    let perm = [0usize, 3, 1, 2];
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t(seq(&shape), &shape));
    let (_, out_shape) = naive_permute(&seq(&shape), &shape, &perm);
    let gd: Vec<f32> = (0..out_shape.iter().product::<usize>())
        .map(|v| v as f32 * 0.25 + 1.0)
        .collect();
    let g = tape.var(&t(gd.clone(), &out_shape));
    let y = Permute::new(perm.to_vec()).unwrap().forward(&x).unwrap();
    let loss = y.mul(&g).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads.get(&x).unwrap().expect("x へ到達する");
    // 順列 perm の逆順列で gd を並べ替えたものが dx。
    let mut inv = vec![0usize; perm.len()];
    for (k, &p) in perm.iter().enumerate() {
        inv[p] = k;
    }
    let (expected, exp_shape) = naive_permute(&gd, &out_shape, &inv);
    assert_eq!(exp_shape, shape);
    assert_eq!(dx.shape(), &shape);
    assert_eq!(bits(&dense(dx)), bits(&expected));
}

#[test]
fn gradcheck_passes_for_permute_and_transpose() {
    let shape = [2usize, 3, 4];
    let input = [t(seq(&shape), &shape)];
    let weight = t(
        (0..24).map(|v| (v as f32 * 0.37).sin() + 1.5).collect(),
        &[2, 4, 3],
    );
    let layers: Vec<(&str, Box<dyn Module>)> = vec![
        ("permute", Box::new(Permute::new(vec![0, 2, 1]).unwrap())),
        ("transpose", Box::new(Transpose::new(1, 2).unwrap())),
    ];
    for (name, layer) in &layers {
        let report = gradcheck(
            new_tape_ok,
            |tape, xs| {
                let y = layer.forward(tape, &xs[0])?;
                let w = tape.var_no_grad(&weight);
                Ok(y.mul(&w)?.sigmoid())
            },
            &input,
            &approved_options(),
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(
            report.passed(),
            "{name}: abs={} rel={}",
            report.max_abs_error(),
            report.max_rel_error()
        );
        assert_eq!(report.checked_elements(), 24 * 24, "{name}");
    }
}

#[test]
fn gradcheck_passes_for_asymmetric_rank4_permute() {
    let shape = [1usize, 2, 3, 2];
    let input = [t(seq(&shape), &shape)];
    let layer = Permute::new(vec![0, 3, 1, 2]).unwrap();
    let weight = t(
        (0..12).map(|v| 0.5 + v as f32 * 0.1).collect(),
        &[1, 2, 2, 3],
    );
    let report = gradcheck(
        new_tape_ok,
        |tape, xs| {
            let y = layer.forward(&xs[0])?;
            y.mul(&tape.var_no_grad(&weight))
        },
        &input,
        &approved_options(),
    )
    .unwrap();
    assert!(report.passed());
    assert_eq!(report.checked_elements(), 12 * 12);
}

#[test]
fn forward_and_forward_host_agree_on_non_contiguous_input() {
    let tape = Tape::new_with_ops(common::naive_ops());
    let ops = common::naive_ops();
    let base = t(seq(&[2, 3, 4]), &[2, 3, 4]);
    let nc = base.permute(&[0, 2, 1]).unwrap();
    assert!(!nc.is_contiguous());
    let layer = Transpose::new(1, 2).unwrap();
    let via_host = Module::forward_host(&layer, &*ops, &nc).unwrap();
    let via_var = layer.forward(&tape.var(&nc)).unwrap().to_tensor();
    assert_eq!(bits(&dense(&via_host)), bits(&dense(&base)));
    assert_eq!(bits(&dense(&via_var)), bits(&dense(&base)));
}

#[test]
fn rank_mismatch_and_axis_out_of_range_are_shape_errors_without_tape_growth() {
    let tape = Tape::new_with_ops(common::naive_ops());
    let ops = common::naive_ops();
    let input = t(seq(&[2, 3]), &[2, 3]);
    let x = tape.var(&input);
    let before = tape.len();

    let p = Permute::new(vec![0, 2, 1]).unwrap();
    assert!(matches!(
        err_of(p.forward(&x)),
        AutodiffError::Shape(ShapeError::RankMismatch { .. })
    ));
    assert!(matches!(
        err_of(Module::forward_host(&p, &*ops, &input)),
        AutodiffError::Shape(ShapeError::RankMismatch { .. })
    ));

    let tr = Transpose::new(1, 5).unwrap();
    assert!(matches!(
        err_of(tr.forward(&x)),
        AutodiffError::Shape(ShapeError::AxisOutOfRange { .. })
    ));
    assert!(matches!(
        err_of(Module::forward_host(&tr, &*ops, &input)),
        AutodiffError::Shape(ShapeError::AxisOutOfRange { .. })
    ));
    assert_eq!(tape.len(), before, "失敗時に tape へ孤児ノードを残さない");
}

#[test]
fn zero_length_axes_keep_shape() {
    let ops = common::naive_ops();
    for shape in [[0usize, 3, 4], [2, 0, 4]] {
        let input = t(Vec::new(), &shape);
        let y = Module::forward_host(&Transpose::new(1, 2).unwrap(), &*ops, &input).unwrap();
        assert_eq!(y.shape(), &[shape[0], shape[2], shape[1]]);
        assert_eq!(dense(&y).len(), 0);
    }
}

#[test]
fn non_contiguous_prediction_feeds_mse_and_grad_reaches_input_through_transpose() {
    // transpose の出力（非 contiguous view）を予測値として MSE へ渡し backward する。MSE のホスト VJP は
    // 連続な勾配を作るため、転置の VJP が受ける上流勾配は連続である。非連続な上流勾配を受け取るのは、
    // 2 段目の VJP が作る view を渡される 1 段目の `Permute` で、その検証は次のテスト
    // （`chained_permutes_pass_non_contiguous_upstream_grad_to_previous_layer`）が担う。
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t(seq(&[2, 3, 4]), &[2, 3, 4]));
    let y = Transpose::new(1, 2).unwrap().forward(&x).unwrap();
    let target = tape.var_no_grad(&t(vec![0.0; 24], &[2, 4, 3]));
    let loss = y.mse_loss(&target).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads.get(&x).unwrap().expect("x へ到達する");
    assert_eq!(dx.shape(), &[2, 3, 4]);
    // d/dx mean((x-0)^2) = 2x / N
    let expected: Vec<f32> = seq(&[2, 3, 4]).iter().map(|v| 2.0 * v / 24.0).collect();
    let got = dense(dx);
    assert_eq!(
        got.len(),
        expected.len(),
        "勾配の要素数が期待値と一致しない"
    );
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn chained_permutes_pass_non_contiguous_upstream_grad_to_previous_layer() {
    // 2 段目の VJP が作る非 contiguous view を 1 段目へ渡し、入力勾配を参照値と比較する。
    let shape = [2usize, 3, 4, 5];
    let tape = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&t(seq(&shape), &shape));
    let y1 = Permute::new(vec![0, 2, 3, 1]).unwrap().forward(&x).unwrap();
    let y2 = Transpose::new(1, 2).unwrap().forward(&y1).unwrap();
    // y2 の shape は [2, 5, 4, 3]。合成順列 c[k] = p1[p2[k]] = [0, 3, 2, 1]。
    let out_shape = [2usize, 5, 4, 3];
    assert_eq!(y2.to_tensor().shape(), &out_shape);
    let gd: Vec<f32> = (0..120).map(|v| v as f32 * 0.25 + 1.0).collect();
    let g = tape.var_no_grad(&t(gd.clone(), &out_shape));
    let loss = y2.mul(&g).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads.get(&x).unwrap().expect("x へ到達する");
    let (expected, exp_shape) = naive_permute(&gd, &out_shape, &[0, 3, 2, 1]);
    assert_eq!(exp_shape, shape);
    assert_eq!(dx.shape(), &shape);
    assert_eq!(bits(&dense(dx)), bits(&expected));
}

/// イシュー #4404: ONNX export が層を判別するための内部フック。`Permute`／`Transpose` だけが
/// 自分自身を返し、他の層（`Relu` 等）は既定の `None`。
#[test]
fn module_downcast_hooks_identify_only_axis_swap_layers() {
    let permute = Permute::new(vec![0, 2, 1]).unwrap();
    let transpose = Transpose::new(1, 2).unwrap();
    assert_eq!(
        Module::as_permute(&permute).map(|p| p.dims().to_vec()),
        Some(vec![0, 2, 1])
    );
    assert!(Module::as_transpose(&permute).is_none());
    assert_eq!(
        Module::as_transpose(&transpose).map(|t| (t.dim0(), t.dim1())),
        Some((1, 2))
    );
    assert!(Module::as_permute(&transpose).is_none());
    let relu = fandhe_ai_autodiff::nn::activation::Relu;
    assert!(Module::as_permute(&relu).is_none());
    assert!(Module::as_transpose(&relu).is_none());
}
