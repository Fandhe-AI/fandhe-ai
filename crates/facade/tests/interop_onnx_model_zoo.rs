//! `fandhe_ai::interop::onnx::OnnxModel` と `fandhe_ai_onnx_interop` の直接
//! 呼び出し（`decode_model` → `build_graph` → `interp::run`）を、第三者公開
//! モデル（ONNX Model Zoo `mnist-12`。イシュー #2081）に対して突合する
//! テスト（`tests/interop_onnx_internal_parity.rs` の Model Zoo 版）。
//!
//! **本ファイルは意図的に `fandhe_ai` と `fandhe_ai_onnx_interop` の両方を
//! import する**（facade ラッパーが内部エラーを写像するだけの薄い層で
//! あり、迂回経路がないことを直接検証するため）。
//!
//! facade は `prost` を dev-dependency にも持たないため `.pb` を facade 側で
//! decode できない。そのため本ファイルは決定的な合成入力
//! （`[1,1,28,28]` の固定パターン）を使い、Model Zoo 同梱 `output_0.pb` との
//! REQ-7 parity 実測は内部クレート側 `crates/onnx-interop/tests/model_zoo_parity.rs`
//! が正であり本ファイルでは重複しない。
//!
//! ## 期待値
//!
//! `mnist-12` の `Conv` が使う `auto_pad="SAME_UPPER"` を含めて `run` が成功し、facade の
//! `OnnxModel::run` と内部クレートの `interp::run` が同一入力で出力を bit 単位で一致させる
//! ことを要求する（facade が内部結果を変える迂回経路を持たないことの確認。
//! `tests/interop_onnx_internal_parity.rs` と同型の判定）。

use std::collections::HashMap;
use std::path::PathBuf;

use fandhe_ai::Tensor;
use fandhe_ai::interop::onnx::{OnnxModel, OnnxValue};

use fandhe_ai_onnx_interop::onnx::graph::build_graph;
use fandhe_ai_onnx_interop::onnx::interp::{self, Value};
use fandhe_ai_onnx_interop::onnx::proto;

fn model_zoo_fixture(rel: &str) -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-interop/tests/fixtures/model-zoo"
    ))
    .join(rel)
}

/// `[1,1,28,28]`（mnist-12 の入力形）の決定的な合成入力。`.pb` を使わず
/// 固定パターンで多要素を網羅する（乱数生成器を新規導入しない。
/// `tests/interop_onnx_internal_parity.rs::slice_repro_onnx_...` と同じ方針）。
fn synthetic_mnist_input() -> Vec<f32> {
    (0..28 * 28).map(|i| ((i as f32) * 0.011) % 1.0).collect()
}

#[test]
fn mnist12_facade_and_internal_agree_bit_for_bit() {
    let facade_model =
        OnnxModel::from_path(model_zoo_fixture("mnist-12/mnist-12.onnx")).expect("from_path 成功");
    let mut facade_feeds = HashMap::new();
    facade_feeds.insert(
        "Input3".to_string(),
        OnnxValue::F32(Tensor::<f32>::new(synthetic_mnist_input(), &[1, 1, 28, 28]).unwrap()),
    );
    let facade_out = facade_model
        .run(facade_feeds)
        .expect("facade run は成功するはず（auto_pad=SAME_UPPER 対応済み）");
    let facade_tensor = match &facade_out["Plus214_Output_0"] {
        OnnxValue::F32(t) => t.clone(),
        other => panic!("OnnxValue::F32 を期待したが {other:?}"),
    };

    let bytes =
        std::fs::read(model_zoo_fixture("mnist-12/mnist-12.onnx")).expect("mnist-12.onnx 読込失敗");
    let internal_model = proto::decode_model(&bytes).expect("decode は成功するはず");
    let internal_graph = build_graph(&internal_model).expect("build_graph は成功するはず");
    let mut internal_feeds = HashMap::new();
    internal_feeds.insert(
        "Input3".to_string(),
        Value::F32(Tensor::<f32>::new(synthetic_mnist_input(), &[1, 1, 28, 28]).unwrap()),
    );
    let internal_out = interp::run(&internal_graph, internal_feeds).expect("internal run は成功");
    let internal_tensor = match &internal_out["Plus214_Output_0"] {
        Value::F32(t) => t.clone(),
        other => panic!("Value::F32 を期待したが {other:?}"),
    };

    assert_eq!(facade_tensor.shape(), &[1, 10]);
    assert_eq!(facade_tensor.shape(), internal_tensor.shape());
    let a = facade_tensor.contiguous();
    let b = internal_tensor.contiguous();
    for (x, y) in a.as_slice().unwrap().iter().zip(b.as_slice().unwrap()) {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "facade と internal の出力が bit 不一致"
        );
        assert!(x.is_finite());
    }
}
