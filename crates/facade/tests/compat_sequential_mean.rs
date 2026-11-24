//! `compat::Sequential::add_mean`（イシュー #4406・親 #4405。公開形は設計 #4400・承認 #4401。
//! 正は `docs/compat-permute-mean-pool-fit-verbose-decision.md` §11・§5）の facade 公開面を
//! CPU で検証する統合テスト。
//!
//! - 構築検査（`dim == 0`）と forward 時の遅延検査（軸範囲外・縮約長 0。`predict`・`forward`
//!   の両方）。
//! - 数値: `predict`（host 経路）・`forward`（tape 経路）・`Var::mean_dims` の bit 一致と形状一致、
//!   バッチ独立性、train／eval 非依存。
//! - 学習経路: `Linear → unflatten → mean → Linear` の `fit` で先頭 Linear の重みが更新される
//!   （勾配が mean を通る）。
//! - 常駐経路: mean だけが拒否要因のモデルを各入口が `Unsupported` で拒否する（fail-closed）。
//! - 保存は #4407 まで `UnsupportedModel`（kind `mean` の実装後に本テストの該当箇所を反転する）、
//!   ONNX export は `UnsupportedLayer`。
//!
//! 新しい `Op`・カーネルを追加していないため、GPU 実機の確認は行わない（未実測）。

use fandhe_ai::compat::{FitConfig, FunctionalBuilder, Loss, Optimizer, Sequential};
#[cfg(unix)]
use fandhe_ai::compat::{ModelIoError, save_model};
use fandhe_ai::interop::onnx::{OnnxError, OnnxModel};
use fandhe_ai::optim::SgdConfig;
use fandhe_ai::{AutodiffError, BackendError, ShapeError, Tensor};

// 一時ディレクトリを使う保存拒否テストだけが Unix 固有（ほかの回帰は全プラットフォームで走る）。
#[cfg(unix)]
mod common;
#[cfg(unix)]
use common::temp_dir::TempDirGuard;

fn tensor(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は一致させている")
}

fn ramp(shape: &[usize], scale: f32) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    tensor(
        (0..n)
            .map(|v| ((v * 31 % 17) as f32) * scale - 1.3)
            .collect(),
        shape,
    )
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous() 後は as_slice が Some")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn assert_bit_exact(label: &str, a: &Tensor<f32>, b: &Tensor<f32>) {
    assert_eq!(a.shape(), b.shape(), "{label}: shape が一致しない");
    assert_eq!(bits(a), bits(b), "{label}: bit 不一致");
}

// --- 構築・遅延検査 ---

#[test]
fn add_mean_rejects_batch_axis_at_construction() {
    for keepdim in [false, true] {
        let err = Sequential::new().add_mean(0, keepdim).err().unwrap();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)), "{err:?}");
    }
}

#[test]
fn out_of_range_axis_and_zero_length_are_rejected_at_forward_time() {
    let model = Sequential::new().add_mean(2, false).unwrap();
    let tape = fandhe_ai::tape();

    // 軸 2 は rank 2 の入力に対して範囲外。
    let x = ramp(&[3, 4], 0.1);
    let err = model.predict(&x).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Shape(ShapeError::AxisOutOfRange { .. })),
        "predict: {err:?}"
    );
    let xv = tape.var(&x);
    let err = model.forward(&tape, &xv).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Shape(ShapeError::AxisOutOfRange { .. })),
        "forward: {err:?}"
    );

    // 縮約軸の長さ 0。
    let empty = tensor(Vec::new(), &[2, 3, 0]);
    let err = model.predict(&empty).unwrap_err();
    assert!(matches!(err, AutodiffError::InvalidArgument(_)), "{err:?}");
    let ev = tape.var(&empty);
    let err = model.forward(&tape, &ev).unwrap_err();
    assert!(matches!(err, AutodiffError::InvalidArgument(_)), "{err:?}");
}

// --- 数値 ---

#[test]
fn predict_forward_and_var_mean_dims_are_bit_exact() {
    for (shape, dim) in [
        (vec![2usize, 3, 5], 1usize),
        (vec![2, 4, 3, 5], 2),
        (vec![3, 7], 1),
    ] {
        let x = ramp(&shape, 0.173);
        for keepdim in [false, true] {
            let model = Sequential::new().add_mean(dim, keepdim).unwrap();
            let tape = fandhe_ai::tape();
            let xv = tape.var(&x);
            let reference = xv.mean_dims(&[dim], keepdim).unwrap().to_tensor();
            let label = format!("shape={shape:?} dim={dim} keepdim={keepdim}");
            assert_bit_exact(
                &format!("predict {label}"),
                &model.predict(&x).unwrap(),
                &reference,
            );
            assert_bit_exact(
                &format!("forward {label}"),
                &model.forward(&tape, &xv).unwrap().to_tensor(),
                &reference,
            );
        }
    }
}

#[test]
fn predict_is_batch_independent_and_mode_independent() {
    let x = ramp(&[4, 3, 5], 0.21);
    let mut model = Sequential::new().add_mean(1, false).unwrap();
    let whole = model.predict(&x).unwrap();
    let data = x.contiguous().as_slice().unwrap().to_vec();
    let whole_bits = bits(&whole);
    for b in 0..4 {
        let one = tensor(data[b * 15..(b + 1) * 15].to_vec(), &[1, 3, 5]);
        let y = model.predict(&one).unwrap();
        assert_eq!(
            bits(&y),
            whole_bits[b * 5..(b + 1) * 5].to_vec(),
            "sample {b}"
        );
    }
    model.train();
    let train_bits = bits(&model.predict(&x).unwrap());
    model.eval();
    assert_eq!(train_bits, bits(&model.predict(&x).unwrap()));
    assert_eq!(train_bits, whole_bits);
}

// --- 学習経路 ---

fn seq_model(keepdim: bool) -> Sequential {
    let m = Sequential::new()
        .add_linear(4, 6, 11)
        .unwrap()
        .add_unflatten(1, vec![2, 3])
        .unwrap();
    if keepdim {
        // mean(dim=2, keepdim) → [N, 2, 1] を Flatten して Linear へ渡す。
        m.add_mean(2, true)
            .unwrap()
            .add_flatten(1, 2)
            .add_linear(2, 2, 12)
            .unwrap()
    } else {
        m.add_mean(1, false).unwrap().add_linear(3, 2, 12).unwrap()
    }
}

#[test]
fn fit_updates_parameters_before_mean() {
    for keepdim in [false, true] {
        let mut model = seq_model(keepdim);
        model
            .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
            .unwrap();
        let x = ramp(&[6, 4], 0.2);
        let y = ramp(&[6, 2], 0.3);
        let before = bits(model.trainable_parameters()[0]);
        let history = model.fit(&x, &y, FitConfig::new(4, 2)).unwrap();
        assert_eq!(history.loss.len(), 4);
        assert!(
            history.loss.iter().all(|l| l.is_finite()),
            "{:?}",
            history.loss
        );
        // 先頭 Linear の重みが動いたなら、勾配が mean を通って届いている。
        assert_ne!(
            before,
            bits(model.trainable_parameters()[0]),
            "keepdim={keepdim}"
        );
    }
}

#[test]
fn mean_as_last_layer_with_keepdim_predicts_and_fits() {
    let mut model = Sequential::new()
        .add_linear(4, 6, 5)
        .unwrap()
        .add_unflatten(1, vec![2, 3])
        .unwrap()
        .add_mean(2, true)
        .unwrap();
    let x = ramp(&[5, 4], 0.2);
    assert_eq!(model.predict(&x).unwrap().shape(), &[5, 2, 1]);
    model
        .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
        .unwrap();
    let y = ramp(&[5, 2, 1], 0.3);
    let history = model.fit(&x, &y, FitConfig::new(2, 5)).unwrap();
    assert!(history.loss.iter().all(|l| l.is_finite()));
}

#[test]
fn functional_builder_apply_accepts_mean_block() {
    let mut b = FunctionalBuilder::new();
    let inp = b.input().unwrap();
    let h = b
        .apply(Sequential::new().add_mean(1, false).unwrap(), inp)
        .unwrap();
    let mut model = b.build(&[inp], &[h]).unwrap();
    model.eval();
    let x = ramp(&[2, 3, 4], 0.1);
    let out = model.predict(&[&x]).unwrap();
    let expected = Sequential::new()
        .add_mean(1, false)
        .unwrap()
        .predict(&x)
        .unwrap();
    assert_bit_exact("functional", &out[0], &expected);
}

// --- 常駐経路 fail-closed ---

#[test]
fn resident_entry_points_reject_mean_layer() {
    // 対照: Linear のみのモデルは受理される（mean だけが拒否要因であることの確認）。
    let linear_only = Sequential::new().add_linear(4, 3, 1).unwrap();
    let tape = fandhe_ai::tape();
    let mut store = linear_only.init_device_param_store(&tape).unwrap();

    let model = Sequential::new()
        .add_linear(4, 3, 1)
        .unwrap()
        .add_mean(1, false)
        .unwrap();
    let x = ramp(&[2, 4], 0.1);

    let err = model.init_device_param_store(&tape).unwrap_err();
    assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
    let err = model
        .init_device_param_store_with_param_groups(&tape, &[])
        .unwrap_err();
    assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");

    let xv = tape.var(&x);
    let err = model.forward_resident(&tape, &xv, &mut store).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
    let err = model.predict_resident(&store, &x).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
    let rx = tape.upload_resident(&store, &x).unwrap();
    let err = model.predict_resident_input(&store, &rx).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
    let ry = tape.upload_resident(&store, &ramp(&[2, 3], 0.1)).unwrap();
    let err = model
        .train_step_resident(&mut store, &rx, &ry, &SgdConfig::new(0.1))
        .unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
}

// --- 保存・ONNX（#4407 まで未対応の現行挙動を固定） ---

#[cfg(unix)]
#[test]
fn save_model_rejects_mean_until_4407_and_creates_nothing() {
    // kind `mean` の保存は #4407。実装後はこのテストを往復テストへ反転する。
    let model = Sequential::new().add_mean(1, false).unwrap();
    let guard = TempDirGuard::new("mean_save_rejected");
    let dir = guard.path().join("m");
    let err = save_model(&model, &dir).unwrap_err();
    match err {
        ModelIoError::UnsupportedModel { reason } => {
            assert!(reason.contains("（mean）"), "{reason}");
        }
        other => panic!("UnsupportedModel 以外: {other:?}"),
    }
    assert!(!dir.exists(), "拒否時は dir に何も作らない");
}

#[test]
fn onnx_export_rejects_mean() {
    let model = Sequential::new().add_mean(1, false).unwrap();
    let err = OnnxModel::from_sequential(&model).unwrap_err();
    assert!(matches!(err, OnnxError::UnsupportedLayer { .. }), "{err:?}");
}
