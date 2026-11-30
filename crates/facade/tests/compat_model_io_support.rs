//! `compat::model_save_supported`／`model_load_supported`（イシュー #4430・親 #4427。承認は
//! `docs/compat-model-io-support-query-decision.md` §1）と、実際の `save_model`／`load_model`
//! （および Functional 版）の挙動の一致を固定する統合テスト。
//!
//! 判定が `false` の環境では常に `Io(Unsupported)`（save は `dir` に触れず、load は何も読まない）、
//! `true` の環境では往復が bit 一致する、という契約を、cfg の写しを持たず判定関数の値から
//! 期待値を導いて検査する。ファイル全体に cfg を付けず全ターゲット（Windows クロス clippy を
//! 含む）でコンパイルされるため、非対応側の分岐も型検査される。実行時の検証は対応環境ごとの
//! 実機（Mac mini・GB10）で行う。
//! `ModelRegistry` は対象外（条件が別）。

use std::io::ErrorKind;

use fandhe_ai::Tensor;
use fandhe_ai::compat::{
    FunctionalBuilder, FunctionalModel, ModelIoError, Sequential, load_functional_model,
    load_model, model_load_supported, model_save_supported, save_functional_model, save_model,
};

mod common;
use common::temp_dir::TempDirGuard;

fn model() -> Sequential {
    Sequential::new()
        .add_linear(3, 4, 7)
        .and_then(|m| m.add_relu().add_linear(4, 2, 8))
        .expect("構築できるはず")
}

fn functional() -> FunctionalModel {
    let mut b = FunctionalBuilder::new();
    let inp = b.input().expect("入力を作れるはず");
    let block = Sequential::new()
        .add_linear(3, 2, 9)
        .expect("構築できるはず");
    let out = b.apply(block, inp).expect("適用できるはず");
    b.build(&[inp], &[out]).expect("構築できるはず")
}

fn input() -> Tensor<f32> {
    Tensor::new(vec![0.1, -0.2, 0.3, 0.4, 0.5, -0.6], &[2, 3]).expect("テンソルを作れるはず")
}

fn is_unsupported<T>(r: Result<T, ModelIoError>) -> bool {
    matches!(r, Err(ModelIoError::Io(e)) if e.kind() == ErrorKind::Unsupported)
}

/// load できるなら save もできる（往復の片側だけが対応する状態を作らない）。
#[test]
fn load_supported_implies_save_supported() {
    assert!(!model_load_supported() || model_save_supported());
}

#[test]
fn sequential_save_matches_save_supported() {
    let g = TempDirGuard::new("support-seq-save");
    let dir = g.path().join("m");
    let res = save_model(&model(), &dir);
    if model_save_supported() {
        res.expect("対応環境では保存できるはず");
        assert!(dir.exists());
    } else {
        assert!(is_unsupported(res));
        assert!(!dir.exists(), "非対応環境では dir に触れない");
    }
}

#[test]
fn sequential_load_matches_load_supported() {
    let g = TempDirGuard::new("support-seq-load");
    let m = model();
    let saved = g.path().join("saved");
    let saved_ok = save_model(&m, &saved).is_ok();
    let missing = g.path().join("missing");
    let fake = g.path().join("fake");
    std::fs::create_dir(&fake).expect("作れるはず");
    std::fs::write(fake.join("manifest.json"), b"{}").expect("書けるはず");

    if model_load_supported() {
        assert!(saved_ok, "load 対応なら save も成功するはず");
        let mut restored = load_model(&saved).expect("復元できるはず");
        let mut orig = m;
        orig.eval();
        restored.eval();
        let x = input();
        let a = orig.predict(&x).expect("推論できるはず");
        let b = restored.predict(&x).expect("推論できるはず");
        assert_eq!(a.as_slice(), b.as_slice());
    } else {
        assert!(is_unsupported(load_model(&missing)));
        assert!(is_unsupported(load_model(&fake)));
        if saved_ok {
            assert!(is_unsupported(load_model(&saved)));
        }
    }
}

#[test]
fn functional_save_matches_save_supported() {
    let g = TempDirGuard::new("support-fn-save");
    let dir = g.path().join("m");
    let res = save_functional_model(&functional(), &dir);
    if model_save_supported() {
        res.expect("対応環境では保存できるはず");
        assert!(dir.exists());
    } else {
        assert!(is_unsupported(res));
        assert!(!dir.exists(), "非対応環境では dir に触れない");
    }
}

#[test]
fn functional_load_matches_load_supported() {
    let g = TempDirGuard::new("support-fn-load");
    let m = functional();
    let saved = g.path().join("saved");
    let saved_ok = save_functional_model(&m, &saved).is_ok();
    let missing = g.path().join("missing");
    let fake = g.path().join("fake");
    std::fs::create_dir(&fake).expect("作れるはず");
    std::fs::write(fake.join("manifest.json"), b"{}").expect("書けるはず");

    if model_load_supported() {
        assert!(saved_ok, "load 対応なら save も成功するはず");
        let restored = load_functional_model(&saved).expect("復元できるはず");
        let x = input();
        let a = m.predict(&[&x]).expect("推論できるはず");
        let b = restored.predict(&[&x]).expect("推論できるはず");
        assert_eq!(a[0].as_slice(), b[0].as_slice());
    } else {
        assert!(is_unsupported(load_functional_model(&missing)));
        assert!(is_unsupported(load_functional_model(&fake)));
        if saved_ok {
            assert!(is_unsupported(load_functional_model(&saved)));
        }
    }
}
