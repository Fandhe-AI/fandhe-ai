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
//! - 保存（イシュー #4407）: kind `mean` の `save_model`／`load_model`／Functional の bit 一致往復、
//!   v1 manifest の受理、改竄 manifest（`dim` 0・型違い・キー名改変）の型付き拒否。
//! - Transformer 結合（#4407）: `embedding → transformer_encoder → add_mean(1, false) → linear`
//!   の `fit`・保存・読込後の再学習。ONNX export は `UnsupportedLayer`（`ReduceMean` は対象外）。
//!
//! 新しい `Op`・カーネルを追加していないため、GPU 実機の確認は行わない（未実測）。

use fandhe_ai::compat::{FitConfig, FunctionalBuilder, Loss, Optimizer, Sequential};
#[cfg(unix)]
use fandhe_ai::compat::{
    ModelIoError, load_functional_model, load_model, save_functional_model, save_model,
};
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

// --- 保存（kind `mean`。イシュー #4407） ---

#[cfg(unix)]
fn manifest_path(dir: &std::path::Path) -> std::path::PathBuf {
    dir.join("manifest.json")
}

#[cfg(unix)]
fn rewrite_manifest(dir: &std::path::Path, from: &str, to: &str) {
    let path = manifest_path(dir);
    let text = std::fs::read_to_string(&path).expect("manifest が読めるはず");
    // 置換の空振りで偽の合格にならないよう、対象文字列の実在を先に確かめる。
    assert!(text.contains(from), "manifest に {from} が無い: {text}");
    std::fs::write(&path, text.replace(from, to)).expect("manifest を書けるはず");
}

#[cfg(unix)]
#[test]
fn save_model_round_trips_mean_bit_exact() {
    let cases: Vec<(&str, Sequential, Tensor<f32>)> = vec![
        (
            "mean1",
            Sequential::new().add_mean(1, false).unwrap(),
            ramp(&[2, 3, 4], 0.1),
        ),
        (
            "mean2_keep",
            Sequential::new().add_mean(2, true).unwrap(),
            ramp(&[2, 3, 4], 0.2),
        ),
        ("seq_plain", seq_model(false), ramp(&[3, 4], 0.3)),
        ("seq_keep", seq_model(true), ramp(&[3, 4], 0.4)),
    ];
    for (label, mut model, x) in cases {
        model.eval();
        let guard = TempDirGuard::new("mean_save_roundtrip");
        let dir = guard.path().join("m");
        save_model(&model, &dir).unwrap_or_else(|e| panic!("{label}: 保存できない: {e:?}"));
        let text = std::fs::read_to_string(manifest_path(&dir)).unwrap();
        assert!(text.contains("\"kind\":\"mean\""), "{label}: {text}");
        assert!(text.contains("\"format_version\":2"), "{label}: {text}");
        let loaded = load_model(&dir).unwrap_or_else(|e| panic!("{label}: 読めない: {e:?}"));
        assert_bit_exact(
            label,
            &model.predict(&x).unwrap(),
            &loaded.predict(&x).unwrap(),
        );
    }
    let model = Sequential::new().add_mean(1, false).unwrap();
    let guard = TempDirGuard::new("mean_save_params");
    let dir = guard.path().join("m");
    save_model(&model, &dir).unwrap();
    let text = std::fs::read_to_string(manifest_path(&dir)).unwrap();
    assert!(text.contains("\"dim\":1"), "{text}");
    assert!(text.contains("\"keepdim\":false"), "{text}");
}

/// mean は buffer を持たないため v1 manifest でも受理する（設計 §11・R5）。
#[cfg(unix)]
#[test]
fn load_model_accepts_mean_under_format_version_1() {
    let mut model = seq_model(false);
    model.eval();
    let guard = TempDirGuard::new("mean_save_v1");
    let dir = guard.path().join("m");
    save_model(&model, &dir).unwrap();
    rewrite_manifest(&dir, "\"format_version\":2", "\"format_version\":1");
    let loaded = load_model(&dir).expect("v1 でも mean は受理されるはず");
    let x = ramp(&[3, 4], 0.3);
    assert_bit_exact(
        "v1",
        &model.predict(&x).unwrap(),
        &loaded.predict(&x).unwrap(),
    );
}

#[cfg(unix)]
#[test]
fn tampered_mean_manifest_is_rejected_with_typed_errors() {
    let save = |name: &str| {
        let guard = TempDirGuard::new(name);
        let dir = guard.path().join("m");
        save_model(&Sequential::new().add_mean(1, false).unwrap(), &dir).unwrap();
        (guard, dir)
    };
    // 意味違反（バッチ軸平均）は add_mean の検査で Autodiff。構築経路と同じ検査を通る。
    let (_g, dir) = save("mean_tamper_dim0");
    rewrite_manifest(&dir, "\"dim\":1", "\"dim\":0");
    assert!(matches!(
        load_model(&dir),
        Err(ModelIoError::Autodiff(AutodiffError::InvalidArgument(_)))
    ));
    // スキーマ違反（型違い・キー名改変）は Manifest。
    let (_g, dir) = save("mean_tamper_bool");
    rewrite_manifest(&dir, "\"keepdim\":false", "\"keepdim\":0");
    assert!(matches!(
        load_model(&dir),
        Err(ModelIoError::Manifest { .. })
    ));
    let (_g, dir) = save("mean_tamper_key");
    rewrite_manifest(&dir, "\"dim\":1", "\"axis\":1");
    assert!(matches!(
        load_model(&dir),
        Err(ModelIoError::Manifest { .. })
    ));
}

#[cfg(unix)]
#[test]
fn functional_model_with_mean_round_trips_bit_exact() {
    let mut b = FunctionalBuilder::new();
    let inp = b.input().unwrap();
    let block = Sequential::new()
        .add_mean(1, false)
        .unwrap()
        .add_linear(4, 2, 7)
        .unwrap();
    let h = b.apply(block, inp).unwrap();
    let mut model = b.build(&[inp], &[h]).unwrap();
    model.eval();
    let guard = TempDirGuard::new("mean_functional_roundtrip");
    let dir = guard.path().join("m");
    save_functional_model(&model, &dir).expect("保存できるはず");
    let loaded = load_functional_model(&dir).expect("復元できるはず");
    let x = ramp(&[2, 3, 4], 0.1);
    let want = model.predict(&[&x]).unwrap();
    let got = loaded.predict(&[&x]).unwrap();
    assert_bit_exact("functional", &want[0], &got[0]);
}

// --- Transformer 結合（イシュー #4407） ---

const VOCAB: usize = 10;
const D_MODEL: usize = 8;
const SEQ: usize = 5;
const BATCH: usize = 6;
const CLASSES: usize = 3;

/// `embedding → transformer_encoder → 系列平均 → linear`（ハンズオンで flatten に頼った構成の置換）。
fn transformer_mean_pool_model() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, D_MODEL, None, 1)
        .unwrap()
        .add_transformer_encoder(D_MODEL, 2, 16, 2)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D_MODEL, CLASSES, 3)
        .unwrap()
}

fn token_ids() -> Tensor<f32> {
    tensor(
        (0..BATCH * SEQ)
            .map(|i| ((i * 7 + 3) % VOCAB) as f32)
            .collect(),
        &[BATCH, SEQ],
    )
}

#[test]
fn transformer_mean_pool_model_predicts_pooled_shape() {
    let model = transformer_mean_pool_model();
    let y = model.predict(&token_ids()).unwrap();
    assert_eq!(y.shape(), &[BATCH, CLASSES]);
}

#[test]
fn transformer_mean_pool_model_fits_and_gradient_reaches_embedding() {
    let mut model = transformer_mean_pool_model();
    model
        .compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let x = token_ids();
    let y = ramp(&[BATCH, CLASSES], 0.3);
    let before = bits(model.trainable_parameters()[0]);
    let history = model.fit(&x, &y, FitConfig::new(3, 2)).unwrap();
    assert_eq!(history.loss.len(), 3);
    assert!(
        history.loss.iter().all(|l| l.is_finite()),
        "{:?}",
        history.loss
    );
    // 先頭の embedding weight が動いたなら、勾配が linear → mean → TE を通って届いている。
    assert_ne!(before, bits(model.trainable_parameters()[0]));
}

#[cfg(unix)]
#[test]
fn trained_transformer_mean_pool_model_saves_loads_and_keeps_training() {
    let mut model = transformer_mean_pool_model();
    model
        .compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let x = token_ids();
    let y = ramp(&[BATCH, CLASSES], 0.3);
    model.fit(&x, &y, FitConfig::new(2, 2)).unwrap();
    model.eval();

    let guard = TempDirGuard::new("mean_transformer_roundtrip");
    let dir = guard.path().join("m");
    save_model(&model, &dir).expect("保存できるはず");
    let text = std::fs::read_to_string(manifest_path(&dir)).unwrap();
    for kind in ["embedding", "transformer_encoder", "mean", "linear"] {
        assert!(
            text.contains(&format!("\"kind\":\"{kind}\"")),
            "{kind}: {text}"
        );
    }
    let mut loaded = load_model(&dir).expect("読めるはず");
    assert_bit_exact(
        "trained vs loaded",
        &model.predict(&x).unwrap(),
        &loaded.predict(&x).unwrap(),
    );
    // 再 compile を挟まずに fit する。復元された optimizer／loss が失われる回帰があれば、
    // ここで失敗する（再 compile は復元済みの学習設定を上書きして隠してしまう）。
    let history = loaded.fit(&x, &y, FitConfig::new(1, 2)).unwrap();
    assert_eq!(history.loss.len(), 1);
    assert!(
        history.loss.iter().all(|l| l.is_finite()),
        "{:?}",
        history.loss
    );
}

// --- ONNX（対象外。UnsupportedLayer を固定） ---

#[test]
fn onnx_export_rejects_mean() {
    let model = Sequential::new().add_mean(1, false).unwrap();
    let err = OnnxModel::from_sequential(&model).unwrap_err();
    assert!(matches!(err, OnnxError::UnsupportedLayer { .. }), "{err:?}");
    // Linear の後ろでも mean 自体が index 1 で拒否される（先頭が未対応層だと mean の拒否を証明しない）。
    let model = Sequential::new()
        .add_linear(4, 3, 1)
        .unwrap()
        .add_mean(1, true)
        .unwrap();
    let err = OnnxModel::from_sequential(&model).unwrap_err();
    assert!(
        matches!(err, OnnxError::UnsupportedLayer { index: 1, .. }),
        "{err:?}"
    );
}

#[test]
fn onnx_export_rejects_transformer_mean_pool_model_fail_closed() {
    let model = transformer_mean_pool_model();
    let err = OnnxModel::from_sequential(&model).unwrap_err();
    assert!(
        matches!(err, OnnxError::UnsupportedLayer { index: 0, .. }),
        "{err:?}"
    );
}
