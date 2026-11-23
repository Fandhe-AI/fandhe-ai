//! `fandhe_ai::interop::onnx::OnnxModel::{input_names, output_names}` の受入テスト
//! （イシュー #4355・親 #4347。決定記録 `docs/facade-handson-usability-decision.md`
//! §11・§12.4）。
//!
//! 契約: `input_names` は `run` が必須とする feed だけを宣言順で返し、
//! `output_names` は出力を宣言順で返す。期待値はすべて実装と独立に配列リテラルで
//! 書く（空・固定名・並べ替え・全入力返却の実装で落ちる）。実機依存なし。

use std::collections::{HashMap, HashSet};

use fandhe_ai::Tensor;
use fandhe_ai::compat::Sequential;
use fandhe_ai::interop::onnx::{OnnxError, OnnxExportOptions, OnnxModel, OnnxValue};
use fandhe_ai_onnx_interop::onnx::proto::{
    self, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
};

fn fixture(rel: &str) -> String {
    format!(
        "{}/../onnx-interop/tests/fixtures/{rel}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn value_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
    }
}

fn node(op: &str, name: &str, input: Vec<&str>, output: Vec<&str>) -> NodeProto {
    NodeProto {
        input: input.into_iter().map(String::from).collect(),
        output: output.into_iter().map(String::from).collect(),
        name: name.to_string(),
        op_type: op.to_string(),
        attribute: vec![],
        domain: String::new(),
    }
}

/// 入力宣言 `["zeta", "w_shadow", "alpha"]`（`w_shadow` は initializer と同名）・
/// 出力宣言 `["z_out", "a_out"]`（辞書順 `a_out` < `z_out` と逆）のモデル。
fn shadow_model_bytes() -> Vec<u8> {
    let w = TensorProto {
        dims: vec![2],
        data_type: proto::data_type::FLOAT,
        float_data: vec![10.0, 20.0],
        name: "w_shadow".to_string(),
        ..Default::default()
    };
    let model = ModelProto {
        opset_import: vec![proto::OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            node: vec![
                // 宣言順（zeta, alpha / z_out, a_out）と逆順に、独立な 2 ノードを置く。
                // ノード順・辞書順で列挙する実装はどちらも宣言順と食い違い落ちる。
                node("Relu", "n_relu", vec!["alpha"], vec!["a_out"]),
                node("Add", "n_add", vec!["zeta", "w_shadow"], vec!["z_out"]),
            ],
            name: "io_names_test".to_string(),
            initializer: vec![w],
            input: vec![
                value_info("zeta"),
                value_info("w_shadow"),
                value_info("alpha"),
            ],
            output: vec![value_info("z_out"), value_info("a_out")],
            value_info: vec![],
            sparse_initializer: vec![],
        }),
        ..Default::default()
    };
    proto::encode_model(&model)
}

fn t2(v: [f32; 2]) -> OnnxValue {
    OnnxValue::F32(Tensor::<f32>::new(v.to_vec(), &[2]).expect("2 要素テンソル"))
}

fn f32s(v: &OnnxValue) -> Vec<f32> {
    match v {
        OnnxValue::F32(t) => t.as_slice().expect("連続メモリ").to_vec(),
        other => panic!("F32 出力のはず: {other:?}"),
    }
}

fn keys(m: &HashMap<String, OnnxValue>) -> HashSet<&str> {
    m.keys().map(String::as_str).collect()
}

fn sequential_model() -> OnnxModel {
    let seq = Sequential::new()
        .add_linear(2, 3, 7)
        .expect("linear 構築")
        .add_relu();
    OnnxModel::from_sequential(&seq).expect("from_sequential 成功")
}

#[test]
fn t1_from_sequential_has_fixed_export_names() {
    let m = sequential_model();
    assert_eq!(m.input_names(), ["input"]);
    assert_eq!(m.output_names(), ["output"]);
}

#[test]
fn t2_roundtrip_names_drive_run() {
    let bytes = sequential_model()
        .to_bytes(&OnnxExportOptions::default())
        .expect("to_bytes 成功");
    let m = OnnxModel::from_bytes(&bytes).expect("from_bytes 成功");
    assert_eq!(m.input_names(), ["input"]);
    assert_eq!(m.output_names(), ["output"]);

    let x = Tensor::<f32>::new(vec![0.5, -0.5], &[1, 2]).expect("入力");
    let feeds: HashMap<String, OnnxValue> = m
        .input_names()
        .into_iter()
        .map(|n| (n.to_string(), OnnxValue::F32(x.clone())))
        .collect();
    let out = m.run(feeds).expect("run 成功");
    let expected: HashSet<&str> = m.output_names().into_iter().collect();
    assert_eq!(keys(&out), expected);
}

#[test]
fn t3_external_model_zoo_mnist_names() {
    let m = OnnxModel::from_path(fixture("model-zoo/mnist-12/mnist-12.onnx"))
        .expect("mnist-12 の読み込み");
    assert_eq!(m.input_names(), ["Input3"]);
    assert_eq!(m.output_names(), ["Plus214_Output_0"]);
}

#[test]
fn t4_external_pytorch_file_names_drive_run() {
    let m = OnnxModel::from_path(fixture("pytorch-onnx-cnn-ops/avgpool1d_basic_ts.onnx"))
        .expect("avgpool1d_basic_ts の読み込み");
    assert_eq!(m.input_names(), ["x"]);
    assert_eq!(m.output_names(), ["y"]);

    let x = Tensor::<f32>::new((0..27).map(|i| i as f32 * 0.1).collect(), &[1, 3, 9])
        .expect("入力 [1,3,9]");
    let feeds: HashMap<String, OnnxValue> = m
        .input_names()
        .into_iter()
        .map(|n| (n.to_string(), OnnxValue::F32(x.clone())))
        .collect();
    let out = m.run(feeds).expect("run 成功");
    let expected: HashSet<&str> = m.output_names().into_iter().collect();
    assert_eq!(keys(&out), expected);
}

#[test]
fn t5_initializer_shadow_input_is_excluded_in_declared_order() {
    let m = OnnxModel::from_bytes(&shadow_model_bytes()).expect("from_bytes 成功");
    assert_eq!(m.input_names(), ["zeta", "alpha"]);
    assert!(!m.input_names().contains(&"w_shadow"));
}

#[test]
fn t6_output_names_keep_declared_order() {
    let m = OnnxModel::from_bytes(&shadow_model_bytes()).expect("from_bytes 成功");
    assert_eq!(m.output_names(), ["z_out", "a_out"]);

    let feeds: HashMap<String, OnnxValue> = m
        .input_names()
        .into_iter()
        .map(|n| (n.to_string(), t2([1.0, -1.0])))
        .collect();
    let out = m.run(feeds).expect("run 成功");
    let expected: HashSet<&str> = m.output_names().into_iter().collect();
    assert_eq!(keys(&out), expected);
}

#[test]
fn t7_required_feed_contract_matches_run() {
    let m = OnnxModel::from_bytes(&shadow_model_bytes()).expect("from_bytes 成功");

    let required: HashMap<String, OnnxValue> = m
        .input_names()
        .into_iter()
        .map(|n| (n.to_string(), t2([1.0, -1.0])))
        .collect();
    let out = m
        .run(required)
        .expect("必須 feed だけで run が成功するはず");
    assert_eq!(
        f32s(&out["z_out"]),
        [11.0, 19.0],
        "initializer 値 [10,20] を使う"
    );

    // initializer と同名の入力は上書き可能な任意 feed。
    let mut with_shadow: HashMap<String, OnnxValue> = HashMap::new();
    for n in ["zeta", "alpha"] {
        with_shadow.insert(n.to_string(), t2([1.0, -1.0]));
    }
    with_shadow.insert("w_shadow".to_string(), t2([1.0, -1.0]));
    let out = m
        .run(with_shadow)
        .expect("上書き feed を足しても成功するはず");
    assert_eq!(
        f32s(&out["z_out"]),
        [2.0, -2.0],
        "上書き feed が出力へ反映される"
    );

    // 必須名を 1 つ抜くと MissingFeed 相当で失敗する。
    for missing in m.input_names() {
        let feeds: HashMap<String, OnnxValue> = m
            .input_names()
            .into_iter()
            .filter(|n| *n != missing)
            .map(|n| (n.to_string(), t2([1.0, -1.0])))
            .collect();
        let err = m.run(feeds).expect_err("必須 feed 欠落は失敗するはず");
        assert!(
            matches!(err, OnnxError::MissingFeed { .. }),
            "欠落時のエラー種別が想定外: {err:?}"
        );
    }
}

#[test]
fn t8_empty_graph_outputs_behavior_is_fixed() {
    let model = ModelProto {
        opset_import: vec![proto::OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            node: vec![node("Relu", "n", vec!["x"], vec!["y"])],
            name: "no_output".to_string(),
            initializer: vec![],
            input: vec![value_info("x")],
            output: vec![],
            value_info: vec![],
            sparse_initializer: vec![],
        }),
        ..Default::default()
    };
    // 実測（#4355）: build_graph は出力 0 個のモデルを受け付け、空の Vec を返す。
    let m =
        OnnxModel::from_bytes(&proto::encode_model(&model)).expect("出力なしモデルは受理される");
    assert!(m.output_names().is_empty());
}

/// initializer の上書き feed 契約（#4356。`OnnxModel::run`・`input_names` の doc を裏付ける）。
/// opset_import を持つモデルで、IR 3・4・8 の各々について `w` をグラフ入力に宣言する形としない形の
/// 両方を検証する（IR 以外の差は initializer 宣言の有無だけ）。IR 3 で未宣言の形は IR 3 の
/// 要件（initializer はグラフ入力にも宣言する）を満たさないモデルを意図的に作るもので、fandhe-ai がこれを
/// 受理し、IR に依らず同じ上書き契約を適用することを確認する（上書きは仕様ではなく fandhe-ai の実行時契約）。
/// `ValueInfoProto` は名前のみ保持する（型・形状は proto 未対応）ため入出力の型・形状は付けない。いずれも必須は `x` のみ、
/// `w` を feed すればその `run` の間だけ置き換わり、次の `run` では元の値に戻る。未知の名前は `UnknownFeed`。
#[test]
fn t9_undeclared_initializer_override_is_per_run_and_ir_version_independent() {
    // (ir_version, w をグラフ入力としても宣言するか)
    for (ir_version, declared) in [
        (3_i64, false),
        (3, true),
        (4, false),
        (4, true),
        (8, false),
        (8, true),
    ] {
        let w = TensorProto {
            dims: vec![2],
            data_type: proto::data_type::FLOAT,
            float_data: vec![10.0, 20.0],
            name: "w".to_string(),
            ..Default::default()
        };
        let model = ModelProto {
            ir_version,
            opset_import: vec![proto::OperatorSetIdProto {
                domain: String::new(),
                version: 13,
            }],
            graph: Some(GraphProto {
                node: vec![node("Add", "n_add", vec!["x", "w"], vec!["y"])],
                name: "undeclared_init".to_string(),
                initializer: vec![w],
                input: if declared {
                    vec![value_info("x"), value_info("w")]
                } else {
                    vec![value_info("x")]
                },
                output: vec![value_info("y")],
                value_info: vec![],
                sparse_initializer: vec![],
            }),
            ..Default::default()
        };
        let m = OnnxModel::from_bytes(&proto::encode_model(&model)).expect("from_bytes 成功");
        assert_eq!(m.input_names(), ["x"], "ir_version={ir_version}");

        let run = |extra: Option<(&str, [f32; 2])>| {
            let mut feeds: HashMap<String, OnnxValue> = HashMap::new();
            feeds.insert("x".to_string(), t2([1.0, -1.0]));
            if let Some((name, v)) = extra {
                feeds.insert(name.to_string(), t2(v));
            }
            m.run(feeds)
        };
        let y = |r: HashMap<String, OnnxValue>| f32s(&r["y"]);

        assert_eq!(y(run(None).expect("x だけで成功")), [11.0, 19.0]);
        assert_eq!(
            y(run(Some(("w", [100.0, 200.0]))).expect("w の上書きで成功")),
            [101.0, 199.0],
            "ir_version={ir_version}: 上書き値が使われる"
        );
        assert_eq!(
            y(run(None).expect("再実行で成功")),
            [11.0, 19.0],
            "ir_version={ir_version}: 上書きは次の run に残らない"
        );
        let err = run(Some(("nope", [0.0, 0.0]))).expect_err("未知の feed は失敗");
        assert!(
            matches!(err, OnnxError::UnknownFeed { .. }),
            "ir_version={ir_version}: {err:?}"
        );

        // 必須の x がなく、未知名だけを渡した場合は MissingFeed が優先する（必須の欠落 → 未知名の順で検査）。
        let mut only_unknown: HashMap<String, OnnxValue> = HashMap::new();
        only_unknown.insert("nope".to_string(), t2([0.0, 0.0]));
        let err = m.run(only_unknown).expect_err("x 欠落は失敗");
        assert!(
            matches!(&err, OnnxError::MissingFeed { input } if input == "x"),
            "ir_version={ir_version}: UnknownFeed ではなく MissingFeed {{ input: \"x\" }} を期待: {err:?}"
        );
    }
}
