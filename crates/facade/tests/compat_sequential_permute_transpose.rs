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
//! - 保存（イシュー #4404）: kind `permute`／`transpose` の `save_model`→`load_model` 往復（bit 一致）・
//!   9 軸の拒否・v1 manifest の受理・非信頼 manifest の拒否・Functional 往復
//! - ONNX export（イシュー #4404）: ランク 2・3・4 の往復と、ランク不確定・矛盾構成の
//!   `UnsupportedLayer` 拒否

use std::collections::HashMap;

use fandhe_ai::compat::{FitConfig, FunctionalBuilder, Loss, Optimizer, Sequential};
// 保存 API（`save_model`／`save_functional_model`）は非 Unix で `ErrorKind::Unsupported` を返すため、
// 保存を呼ぶテストと専用ヘルパー・import は `cfg(unix)` で分離する（既存のモデル保存テストと同じ扱い）。
#[cfg(unix)]
use fandhe_ai::compat::{
    ModelIoError, load_functional_model, load_model, save_functional_model, save_model,
};
use fandhe_ai::interop::onnx::{OnnxError, OnnxExportOptions, OnnxModel, OnnxValue};
use fandhe_ai::{AutodiffError, BackendError, SgdConfig, ShapeError, Tensor};

#[cfg(unix)]
mod common;
#[cfg(unix)]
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

#[cfg(unix)]
fn saved_manifest(model: &Sequential, label: &str) -> (TempDirGuard, String) {
    let guard = TempDirGuard::new(label);
    save_model(model, guard.path()).expect("保存できるはず");
    let text = std::fs::read_to_string(guard.path().join("manifest.json")).expect("manifest");
    (guard, text)
}

/// #4404: permute／transpose を含むモデルは `save_model`→`load_model` で往復し、`predict` が bit 一致する。
#[test]
#[cfg(unix)]
fn save_model_round_trips_permute_and_transpose_bit_exact() {
    let cases: Vec<(&str, Sequential, Tensor<f32>)> = vec![
        (
            "permute",
            Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
            ramp(&[2, 3, 4], 1.0),
        ),
        (
            "transpose",
            Sequential::new().add_transpose(1, 2).unwrap(),
            ramp(&[2, 3, 4], 1.0),
        ),
        (
            "permute4",
            Sequential::new()
                .add_permute(vec![0, 3, 1, 2])
                .unwrap()
                .add_transpose(2, 3)
                .unwrap(),
            ramp(&[2, 3, 4, 5], 1.0),
        ),
        (
            "linear_transpose",
            Sequential::new()
                .add_linear(4, 3, 7)
                .unwrap()
                .add_transpose(1, 1)
                .unwrap(),
            ramp(&[5, 4], 1.0),
        ),
    ];
    for (label, model, x) in cases {
        let (guard, text) = saved_manifest(&model, &format!("permute_rt_{label}"));
        assert!(text.contains("\"format_version\":2"), "{label}");
        let loaded = load_model(guard.path()).expect("読み込めるはず");
        assert_eq!(
            bits(&model.predict(&x).unwrap()),
            bits(&loaded.predict(&x).unwrap()),
            "{label}"
        );
    }
    let (_g, text) = saved_manifest(
        &Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
        "permute_manifest_keys",
    );
    assert!(text.contains("\"kind\":\"permute\""), "{text}");
    assert!(text.contains("\"size_len\":3"), "{text}");
    let (_g, text) = saved_manifest(
        &Sequential::new().add_transpose(1, 2).unwrap(),
        "transpose_manifest_keys",
    );
    assert!(text.contains("\"kind\":\"transpose\""), "{text}");
    assert!(
        text.contains("\"dim0\":1") && text.contains("\"dim1\":2"),
        "{text}"
    );
}

/// #4404: 9 軸の permute は保存できず（`UnsupportedModel`）、保存先も作らない。
#[test]
#[cfg(unix)]
fn save_model_rejects_nine_axis_permute_without_creating_target() {
    let model = Sequential::new().add_permute((0..9).collect()).unwrap();
    let guard = TempDirGuard::new("permute_nine_axes");
    let dir = guard.path().join("m");
    let err = save_model(&model, &dir).unwrap_err();
    assert!(
        matches!(err, ModelIoError::UnsupportedModel { .. }),
        "{err:?}"
    );
    assert!(!dir.exists());
}

/// #4404 R5: buffer を持たない kind は v1 manifest でも受理する。
#[test]
#[cfg(unix)]
fn v1_manifest_with_permute_and_transpose_is_accepted() {
    let model = Sequential::new()
        .add_permute(vec![0, 2, 1])
        .unwrap()
        .add_transpose(1, 2)
        .unwrap();
    let (guard, text) = saved_manifest(&model, "permute_v1");
    std::fs::write(
        guard.path().join("manifest.json"),
        text.replace("\"format_version\":2", "\"format_version\":1"),
    )
    .unwrap();
    let loaded = load_model(guard.path()).expect("v1 でも読めるはず");
    let x = ramp(&[2, 3, 4], 1.0);
    assert_eq!(
        bits(&model.predict(&x).unwrap()),
        bits(&loaded.predict(&x).unwrap())
    );
}

/// #4404: 非信頼 manifest。固定スキーマ違反は `Manifest`、順列・次元の意味違反は `Autodiff`。
#[test]
#[cfg(unix)]
fn tampered_permute_transpose_manifests_are_rejected_with_typed_errors() {
    let (guard, text) = saved_manifest(
        &Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
        "permute_tamper_p",
    );
    let write = |t: &str| std::fs::write(guard.path().join("manifest.json"), t).unwrap();
    write(&text.replace("\"size_len\":3", "\"size_len\":9"));
    assert!(matches!(
        load_model(guard.path()),
        Err(ModelIoError::Manifest { .. })
    ));
    // 順列でない（重複）。
    write(&text.replace("\"size_2\":1", "\"size_2\":2"));
    assert!(matches!(
        load_model(guard.path()),
        Err(ModelIoError::Autodiff(_))
    ));
    // バッチ軸を動かす。
    write(
        &text
            .replace("\"size_0\":0", "\"size_0\":1")
            .replace("\"size_1\":2", "\"size_1\":0"),
    );
    assert!(matches!(
        load_model(guard.path()),
        Err(ModelIoError::Autodiff(_))
    ));

    let (guard, text) = saved_manifest(
        &Sequential::new().add_transpose(1, 2).unwrap(),
        "permute_tamper_t",
    );
    std::fs::write(
        guard.path().join("manifest.json"),
        text.replace("\"dim0\":1", "\"dim0\":0"),
    )
    .unwrap();
    assert!(matches!(
        load_model(guard.path()),
        Err(ModelIoError::Autodiff(_))
    ));
}

/// #4404 R10: Functional の保存でも permute を含むブロックが往復する。
#[test]
#[cfg(unix)]
fn functional_model_with_permute_round_trips() {
    let mut b = FunctionalBuilder::new();
    let a = b.input().unwrap();
    let block = Sequential::new()
        .add_permute(vec![0, 2, 1])
        .unwrap()
        .add_relu()
        .add_transpose(1, 2)
        .unwrap();
    let out = b.apply(block, a).unwrap();
    let mut model = b.build(&[a], &[out]).unwrap();
    model.eval();
    let guard = TempDirGuard::new("permute_functional");
    save_functional_model(&model, guard.path()).expect("保存できるはず");
    let mut loaded = load_functional_model(guard.path()).expect("読み込めるはず");
    loaded.eval();
    let x = ramp(&[2, 3, 4], 1.0);
    assert_eq!(
        bits(&model.predict(&[&x]).unwrap()[0]),
        bits(&loaded.predict(&[&x]).unwrap()[0])
    );
}

fn onnx_roundtrip(model: &Sequential, x: &Tensor<f32>) -> Tensor<f32> {
    let exported = OnnxModel::from_sequential(model).expect("export できるはず");
    let bytes = exported.to_bytes(&OnnxExportOptions::default()).unwrap();
    let re = OnnxModel::from_bytes(&bytes).unwrap();
    let mut feeds = HashMap::new();
    feeds.insert("input".to_string(), OnnxValue::F32(x.clone()));
    match re.run(feeds).unwrap().into_iter().next() {
        Some((_, OnnxValue::F32(t))) => t,
        other => panic!("OnnxValue::F32 を期待: {other:?}"),
    }
}

/// #4404: ランクが確定する構成は ONNX `Transpose` で往復し、純粋なデータ移動なので bit 一致する。
#[test]
fn onnx_export_round_trips_permute_and_transpose_bit_exact() {
    let cases: Vec<(&str, Sequential, Tensor<f32>)> = vec![
        (
            "permute3",
            Sequential::new().add_permute(vec![0, 2, 1]).unwrap(),
            ramp(&[2, 3, 4], 1.0),
        ),
        (
            "permute3_transpose",
            Sequential::new()
                .add_permute(vec![0, 2, 1])
                .unwrap()
                .add_transpose(1, 2)
                .unwrap(),
            ramp(&[2, 3, 4], 1.0),
        ),
        (
            "permute4_transpose",
            Sequential::new()
                .add_permute(vec![0, 3, 1, 2])
                .unwrap()
                .add_transpose(2, 3)
                .unwrap(),
            ramp(&[2, 3, 4, 5], 1.0),
        ),
        (
            "linear_transpose_identity",
            Sequential::new()
                .add_linear(4, 3, 7)
                .unwrap()
                .add_transpose(1, 1)
                .unwrap(),
            ramp(&[5, 4], 1.0),
        ),
    ];
    for (label, model, x) in cases {
        let expected = model.predict(&x).unwrap();
        let actual = onnx_roundtrip(&model, &x);
        assert_eq!(expected.shape(), actual.shape(), "{label}");
        assert_eq!(bits(&expected), bits(&actual), "{label}");
    }
}

/// #4404（PR レビュー指摘）: `add_permute`／`add_transpose` の export が ONNX `Transpose` ノードへ
/// `perm` 属性を必ず書くこと（属性省略は ONNX で全軸反転を意味し、順列が変わる）を、書き出した
/// バイト列の復号結果で直接検証する。ソース表記（`perm: None` 等）に依存しない振る舞いの検査で、
/// `api_surface.rs` の軸入れ替えガードの文字列検査を置き換える。
#[test]
fn onnx_export_writes_explicit_perm_attribute() {
    let perm_attrs = |model: &Sequential| -> Vec<Vec<i64>> {
        let bytes = OnnxModel::from_sequential(model)
            .expect("export できるはず")
            .to_bytes(&OnnxExportOptions::default())
            .unwrap();
        let proto = fandhe_ai_onnx_interop::onnx::proto::decode_model(&bytes).unwrap();
        proto
            .graph
            .expect("graph があるはず")
            .node
            .iter()
            .filter(|n| n.op_type == "Transpose")
            .map(|n| {
                n.attribute
                    .iter()
                    .find(|a| a.name == "perm")
                    .map(|a| a.ints.clone())
                    .expect("Transpose ノードに perm 属性が書かれるはず")
            })
            .collect()
    };
    let p = Sequential::new().add_permute(vec![0, 3, 1, 2]).unwrap();
    assert_eq!(perm_attrs(&p), vec![vec![0, 3, 1, 2]]);
    let t = Sequential::new()
        .add_permute(vec![0, 3, 1, 2])
        .unwrap()
        .add_transpose(2, 3)
        .unwrap();
    assert_eq!(perm_attrs(&t), vec![vec![0, 3, 1, 2], vec![0, 1, 3, 2]]);
}

/// #4404: Conv2d（ランク 4 を確定）→ transpose。Conv2d を含むので REQ-2 統一複合判定で比べる。
#[test]
fn onnx_export_conv2d_then_transpose_matches_predict_within_req2() {
    let model = Sequential::new()
        .add_conv2d(2, 3, [3, 3], [1, 1], [1, 1], [1, 1], 1, 11)
        .unwrap()
        .add_transpose(2, 3)
        .unwrap();
    let x = ramp(&[1, 2, 4, 5], 1.0);
    let expected = model.predict(&x).unwrap();
    let actual = onnx_roundtrip(&model, &x);
    assert_eq!(expected.shape(), actual.shape());
    let e = expected.contiguous();
    let a = actual.contiguous();
    fandhe_ai_backend_cpu::parity::assert_parity(
        "conv2d→transpose ONNX vs predict",
        a.as_slice().unwrap(),
        e.as_slice().unwrap(),
    );
}

/// #4404: ランクが確定しない・矛盾する構成は推測せず `UnsupportedLayer`（拒否した層の index と名前を報告）。
#[test]
fn onnx_export_rejects_rank_unknown_or_inconsistent_layers() {
    let conv = |m: Sequential| {
        m.add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 3)
            .unwrap()
    };
    let cases: Vec<(&str, Sequential, usize, &str)> = vec![
        (
            "先頭 transpose",
            Sequential::new().add_transpose(1, 2).unwrap(),
            0,
            "Transpose",
        ),
        (
            "relu 後の transpose",
            Sequential::new().add_relu().add_transpose(1, 2).unwrap(),
            1,
            "Transpose",
        ),
        (
            "dim >= rank",
            Sequential::new()
                .add_permute(vec![0, 2, 1])
                .unwrap()
                .add_transpose(1, 3)
                .unwrap(),
            1,
            "Transpose",
        ),
        (
            "ランク 3 の後に conv2d",
            conv(Sequential::new().add_permute(vec![0, 2, 1]).unwrap()),
            1,
            "Conv2d",
        ),
        (
            "ランク 3 の permute 後に linear",
            Sequential::new()
                .add_permute(vec![0, 2, 1])
                .unwrap()
                .add_linear(2, 2, 5)
                .unwrap(),
            1,
            "Linear",
        ),
        (
            "ランク 4 の後に長さ 3 の permute",
            conv(Sequential::new()).add_permute(vec![0, 2, 1]).unwrap(),
            1,
            "Permute",
        ),
    ];
    for (label, model, want_index, want_kind) in cases {
        match OnnxModel::from_sequential(&model) {
            Err(OnnxError::UnsupportedLayer { index, layer_kind }) => {
                assert_eq!(index, want_index, "{label}");
                assert_eq!(layer_kind, want_kind, "{label}");
            }
            other => panic!("{label}: UnsupportedLayer を期待: {:?}", other.map(|_| ())),
        }
    }
}

/// 回帰（PR #4465 レビュー P1）: 軸入れ替え層を含まない既存層の構成は main と同じく export が成功する。
/// `Linear → Softmax(dim=2)`・`Softmax` の `dim` はランクと照合しない。軸入れ替え層を含まない
/// `Conv2d → Linear` のランク矛盾も拒否しない。
#[test]
fn onnx_export_keeps_main_behavior_for_layers_without_axis_swap() {
    let linear_softmax = Sequential::new()
        .add_linear(3, 2, 1)
        .unwrap()
        .add_softmax(2);
    assert!(OnnxModel::from_sequential(&linear_softmax).is_ok());
    let conv_linear = Sequential::new()
        .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 3)
        .unwrap()
        .add_linear(2, 2, 5)
        .unwrap();
    assert!(OnnxModel::from_sequential(&conv_linear).is_ok());
}
