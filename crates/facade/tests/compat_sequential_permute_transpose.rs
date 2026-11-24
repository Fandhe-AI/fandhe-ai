//! `compat::Sequential::add_permute`／`add_transpose`（イシュー #4403・親 #4402・設計 #4400・
//! 承認 #4401。`docs/compat-permute-mean-pool-fit-verbose-decision.md` §10）の facade 公開面を
//! CPU で検証する統合テスト。内部実装（`nn::Permute`／`nn::Transpose`）は
//! `Var::permute`／`Var::transpose` への薄い委譲で、出力は view（層内で `contiguous()` しない）。
//!
//! - 構築検査（空・範囲外・重複・バッチ軸）と forward 時の遅延検査（ランク・軸範囲）
//! - 数値: tape 経路（`forward`）・host 経路（`predict`）・`Var` 直呼びの bit 一致
//! - 学習経路（`fit`）・バッチ独立性・`FunctionalBuilder::apply`
//! - 実際に非 contiguous な出力を直後の `add_flatten` へ渡すと両経路で同じ `NonContiguousReshape`
//!   （長さ 1 の軸は stride が無視され連続のままなので、その場合は成功する）
//! - 常駐経路: `predict_resident` は通り、`predict_resident_input`／`train_step_resident` は `Unsupported`
//! - 保存・ONNX export は #4404 まで型付きエラーで拒否（#4404 で反転する現行挙動の固定）

use fandhe_ai::compat::{
    FitConfig, FunctionalBuilder, Loss, ModelIoError, Optimizer, Sequential, save_model,
};
use fandhe_ai::interop::onnx::{OnnxError, OnnxModel};
use fandhe_ai::{AutodiffError, BackendError, SgdConfig, ShapeError, Tensor};

mod common;
use common::temp_dir::TempDirGuard;

fn tensor(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は一致させている")
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous() 後は as_slice が Some")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn ramp(shape: &[usize], scale: f32) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    tensor(
        (0..n).map(|i| ((i as f32) * 0.37).sin() * scale).collect(),
        shape,
    )
}

#[test]
fn construction_rejects_invalid_permute_dims() {
    let bad: Vec<Vec<usize>> = vec![
        vec![],
        vec![0, 0],
        vec![0, 2],
        vec![1, 0],
        vec![0, 1, 1],
        vec![0, usize::MAX],
    ];
    for dims in bad {
        assert!(
            matches!(
                Sequential::new().add_permute(dims.clone()),
                Err(AutodiffError::InvalidArgument(_))
            ),
            "{dims:?}"
        );
    }
    for dims in [vec![0], vec![0, 1], vec![0, 2, 1]] {
        assert!(
            Sequential::new().add_permute(dims.clone()).is_ok(),
            "{dims:?}"
        );
    }
}

#[test]
fn construction_rejects_batch_axis_in_transpose() {
    for (a, b) in [(0, 1), (1, 0), (0, 0)] {
        assert!(
            matches!(
                Sequential::new().add_transpose(a, b),
                Err(AutodiffError::InvalidArgument(_))
            ),
            "({a}, {b})"
        );
    }
    assert!(Sequential::new().add_transpose(1, 1).is_ok());
}

#[test]
fn rank_and_axis_range_are_checked_at_forward() {
    let p = Sequential::new().add_permute(vec![0, 2, 1]).unwrap();
    assert!(matches!(
        p.predict(&ramp(&[2, 3], 1.0)),
        Err(AutodiffError::Shape(ShapeError::RankMismatch { .. }))
    ));
    let t = Sequential::new().add_transpose(1, 5).unwrap();
    assert!(matches!(
        t.predict(&ramp(&[2, 3, 4], 1.0)),
        Err(AutodiffError::Shape(ShapeError::AxisOutOfRange { .. }))
    ));
    // tape 経路も同じ種別で拒否する。
    let tape = fandhe_ai::tape();
    let xv = tape.var(&ramp(&[2, 3, 4], 1.0));
    assert!(matches!(
        t.forward(&tape, &xv),
        Err(AutodiffError::Shape(ShapeError::AxisOutOfRange { .. }))
    ));
}

#[test]
fn predict_forward_var_and_both_adders_are_bit_identical() {
    let x = ramp(&[2, 3, 4, 2], 1.0);
    let tape = fandhe_ai::tape();
    let xv = tape.var(&x);

    let perm = Sequential::new().add_permute(vec![0, 3, 1, 2]).unwrap();
    let via_predict = perm.predict(&x).unwrap();
    let via_forward = perm.forward(&tape, &xv).unwrap().to_tensor();
    let via_var = xv.permute(&[0, 3, 1, 2]).unwrap().to_tensor();
    assert_eq!(via_predict.shape(), &[2, 2, 3, 4]);
    assert_eq!(bits(&via_predict), bits(&via_forward));
    assert_eq!(bits(&via_predict), bits(&via_var));

    let tr = Sequential::new().add_transpose(1, 3).unwrap();
    let perm13 = Sequential::new().add_permute(vec![0, 3, 2, 1]).unwrap();
    let tr_out = tr.predict(&x).unwrap();
    assert_eq!(bits(&tr_out), bits(&perm13.predict(&x).unwrap()));
    assert_eq!(
        bits(&tr_out),
        bits(&xv.transpose(1, 3).unwrap().to_tensor())
    );
}

#[test]
fn batch_independence_holds() {
    let model = Sequential::new().add_transpose(1, 2).unwrap();
    let x = ramp(&[3, 4, 5], 1.0);
    let whole = model.predict(&x).unwrap();
    let flat = x.contiguous();
    let data = flat.as_slice().unwrap();
    let per = 4 * 5;
    let mut joined: Vec<u32> = Vec::new();
    for i in 0..3 {
        let one = tensor(data[i * per..(i + 1) * per].to_vec(), &[1, 4, 5]);
        joined.extend(bits(&model.predict(&one).unwrap()));
    }
    assert_eq!(bits(&whole), joined);
}

/// `[N, T, D] -> transpose(1, 2) -> conv1d -> flatten -> linear` の学習モデル。
fn transpose_conv_model(use_permute: bool) -> Sequential {
    let base = Sequential::new();
    let base = if use_permute {
        base.add_permute(vec![0, 2, 1]).unwrap()
    } else {
        base.add_transpose(1, 2).unwrap()
    };
    base.add_conv1d(3, 4, 2, 1, 0, 1, 1, 21)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(4 * 4, 2, 22)
        .unwrap()
}

fn fit_once(mut model: Sequential) -> (Vec<f32>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    model
        .compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let x = ramp(&[4, 5, 3], 1.0);
    let y = ramp(&[4, 2], 0.5);
    let before: Vec<Vec<u32>> = model
        .trainable_parameters()
        .iter()
        .map(|p| bits(p))
        .collect();
    let history = model.fit(&x, &y, FitConfig::new(3, 2)).unwrap();
    let after: Vec<Vec<u32>> = model
        .trainable_parameters()
        .iter()
        .map(|p| bits(p))
        .collect();
    (history.loss, before, after)
}

#[test]
fn fit_updates_parameters_and_permute_matches_transpose() {
    let (loss_t, before, after) = fit_once(transpose_conv_model(false));
    assert!(loss_t.iter().all(|l| l.is_finite()), "{loss_t:?}");
    assert_ne!(before, after, "fit でパラメータが更新されるはず");
    let (loss_p, _, after_p) = fit_once(transpose_conv_model(true));
    assert_eq!(
        loss_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        loss_p.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(after, after_p);
}

#[test]
fn permute_as_final_layer_works_for_predict_and_fit() {
    let mut model = Sequential::new()
        .add_linear(3, 6, 31)
        .unwrap()
        .add_unflatten(1, vec![2, 3])
        .unwrap()
        .add_transpose(1, 2)
        .unwrap();
    let x = ramp(&[4, 3], 1.0);
    assert_eq!(model.predict(&x).unwrap().shape(), &[4, 3, 2]);
    model
        .compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let y = ramp(&[4, 3, 2], 0.5);
    let before: Vec<Vec<u32>> = model
        .trainable_parameters()
        .iter()
        .map(|p| bits(p))
        .collect();
    let history = model.fit(&x, &y, FitConfig::new(2, 2)).unwrap();
    assert!(
        history.loss.iter().all(|l| l.is_finite()),
        "{:?}",
        history.loss
    );
    let after: Vec<Vec<u32>> = model
        .trainable_parameters()
        .iter()
        .map(|p| bits(p))
        .collect();
    assert_ne!(before, after);
}

#[test]
fn flatten_right_after_a_view_is_rejected_identically_via_both_paths() {
    let x = ramp(&[2, 3, 4], 1.0);
    // `add_transpose(1, 2)` と `add_permute(vec![0, 2, 1])` は同じ非 contiguous view を作るため、
    // どちらか片方だけが出力をコピーする回帰も検出できるよう両方を検証する。
    let models = [
        Sequential::new()
            .add_transpose(1, 2)
            .unwrap()
            .add_flatten(1, 2),
        Sequential::new()
            .add_permute(vec![0, 2, 1])
            .unwrap()
            .add_flatten(1, 2),
    ];
    for model in &models {
        let host_err = model.predict(&x).unwrap_err();
        let tape = fandhe_ai::tape();
        let tape_err = model.forward(&tape, &tape.var(&x)).unwrap_err();
        assert!(
            matches!(
                host_err,
                AutodiffError::Shape(ShapeError::NonContiguousReshape)
            ),
            "{host_err:?}"
        );
        assert_eq!(format!("{host_err:?}"), format!("{tape_err:?}"));
    }
    // 間に活性化を挟めば contiguous になって通る。
    let ok = Sequential::new()
        .add_transpose(1, 2)
        .unwrap()
        .add_relu()
        .add_flatten(1, 2);
    assert_eq!(ok.predict(&x).unwrap().shape(), &[2, 12]);
}

fn resident_model() -> Sequential {
    Sequential::new()
        .add_linear(4, 6, 41)
        .unwrap()
        .add_unflatten(1, vec![2, 3])
        .unwrap()
        .add_permute(vec![0, 2, 1])
        .unwrap()
}

#[test]
fn predict_resident_matches_predict_and_input_paths_are_unsupported() {
    let model = resident_model();
    let x = ramp(&[3, 4], 1.0);
    let tape = fandhe_ai::tape();
    let store = model
        .init_device_param_store(&tape)
        .expect("常駐 store を作れるはず");
    let resident = model.predict_resident(&store, &x).unwrap();
    assert_eq!(resident.shape(), &[3, 3, 2]);
    assert_eq!(bits(&resident), bits(&model.predict(&x).unwrap()));

    let identity = Sequential::new()
        .add_linear(4, 6, 41)
        .unwrap()
        .add_unflatten(1, vec![2, 3])
        .unwrap()
        .add_transpose(1, 1)
        .unwrap();
    let store_i = identity.init_device_param_store(&tape).unwrap();
    assert_eq!(
        bits(&identity.predict_resident(&store_i, &x).unwrap()),
        bits(&identity.predict(&x).unwrap())
    );

    // predict_resident_input／train_step_resident は Unsupported（拒否後も store は使える）。
    // 拒否側は Linear のみのモデルが受理されること（対照）を確認したうえで、追加した軸入れ替え層
    // だけが拒否要因になる構成（Unflatten など他の非対応層を含めない）で検証する。
    let control = Sequential::new().add_linear(4, 6, 41).unwrap();
    let control_store = control.init_device_param_store(&tape).unwrap();
    let control_rx = tape.upload_resident(&control_store, &x).unwrap();
    control
        .predict_resident_input(&control_store, &control_rx)
        .expect("Linear のみのモデルは常駐チェーンで受理されるはず（対照）");
    let reject_models = [
        Sequential::new()
            .add_linear(4, 6, 41)
            .unwrap()
            .add_permute(vec![0, 1])
            .unwrap(),
        Sequential::new()
            .add_linear(4, 6, 41)
            .unwrap()
            .add_transpose(1, 1)
            .unwrap(),
    ];
    for reject in &reject_models {
        let mut rstore = reject.init_device_param_store(&tape).unwrap();
        let rrx = tape.upload_resident(&rstore, &x).unwrap();
        let rerr = reject.predict_resident_input(&rstore, &rrx).unwrap_err();
        assert!(
            matches!(rerr, AutodiffError::Backend(BackendError::Unsupported(_))),
            "{rerr:?}"
        );
        let rry = tape.upload_resident(&rstore, &ramp(&[3, 6], 0.5)).unwrap();
        let rerr = reject
            .train_step_resident(&mut rstore, &rrx, &rry, &SgdConfig::new(0.05))
            .unwrap_err();
        assert!(
            matches!(rerr, AutodiffError::Backend(BackendError::Unsupported(_))),
            "{rerr:?}"
        );
    }
    let mut store = model.init_device_param_store(&tape).unwrap();
    let rx = tape.upload_resident(&store, &x).unwrap();
    let err = model.predict_resident_input(&store, &rx).unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
    let ry = tape
        .upload_resident(&store, &ramp(&[3, 3, 2], 0.5))
        .unwrap();
    let before: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    let err = model
        .train_step_resident(&mut store, &rx, &ry, &SgdConfig::new(0.05))
        .unwrap_err();
    assert!(
        matches!(err, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{err:?}"
    );
    let after: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    assert_eq!(before, after, "拒否時は params 不変");
}

#[test]
fn functional_builder_apply_accepts_axis_swap_block() {
    let mut b = FunctionalBuilder::new();
    let a = b.input().unwrap();
    let block = Sequential::new()
        .add_transpose(1, 2)
        .unwrap()
        .add_relu()
        .add_flatten(1, 2)
        .add_linear(12, 2, 51)
        .unwrap();
    let out = b.apply(block, a).unwrap();
    let mut model = b.build(&[a], &[out]).unwrap();
    model.eval();
    let y = model.predict(&[&ramp(&[2, 3, 4], 1.0)]).unwrap();
    assert_eq!(y[0].shape(), &[2, 2]);
}

/// #4404 で `save_model` 対応に反転する現行挙動（kind 未登録は `UnsupportedModel`）。
/// `add_permute`／`add_transpose` は別々に `LayerSpec` を登録するため、両方を表駆動で検証し、
/// 各 kind（`permute`／`transpose`）が理由に現れること・保存先が作られないことを確かめる。
#[test]
fn save_model_is_rejected_until_4404_without_creating_target() {
    let cases: [(&str, Sequential); 2] = [
        (
            "permute",
            Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
        ),
        ("transpose", Sequential::new().add_transpose(1, 2).unwrap()),
    ];
    for (kind, model) in cases {
        let guard = TempDirGuard::new(&format!("permute_save_unsupported_{kind}"));
        let dir = guard.path().join("m");
        let err = save_model(&model, &dir).unwrap_err();
        match &err {
            ModelIoError::UnsupportedModel { reason } => assert!(
                reason.contains(&format!("（{kind}）")),
                "{kind}: 理由に kind が現れない: {reason}"
            ),
            other => panic!("{kind}: UnsupportedModel 以外: {other:?}"),
        }
        assert!(!dir.exists(), "{kind}: 拒否時は保存先に何も作らない");
    }
}

/// #4404 で export 対応に反転する現行挙動。
#[test]
fn onnx_export_rejects_axis_swap_layers_until_4404() {
    for model in [
        Sequential::new().add_transpose(1, 2).unwrap(),
        Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
    ] {
        let err = OnnxModel::from_sequential(&model).unwrap_err();
        assert!(matches!(err, OnnxError::UnsupportedLayer { .. }), "{err:?}");
    }
}
