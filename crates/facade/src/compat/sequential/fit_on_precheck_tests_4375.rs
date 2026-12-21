//! `fit_on` 系の E1（層の許可リスト・eval 経路の静的判定・`MemoryOps` 能力判定）の
//! 単体テスト。副作用のない純関数を直接呼ぶ（公開入口を通す検査は `training/fit_on_tests_4375.rs`）。
//!
//! 判定の正は `docs/compat-gpu-fit-entry-decision.md` §4 E1・§9 段階 1・§17 項目 4。

use super::fit_on_precheck::{FitOnLayerPlan, check_memory_ops};
use super::*;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_rocm::{GfxTarget, RocmBackendOps};
use fandhe_ai_tensor_core::Device;

const CTX: &str = "Sequential::fit_on";

fn base() -> Sequential {
    Sequential::new().add_linear(4, 4, 1).unwrap()
}

fn plan_err(m: &Sequential) -> String {
    match m.fit_on_layer_plan(CTX) {
        Err(BackendError::Unsupported(msg)) => msg,
        Err(e) => panic!("Unsupported を期待: {e:?}"),
        Ok(p) => panic!("拒否を期待したが通った: {p:?}"),
    }
}

fn steps(m: &Sequential) -> Vec<(usize, bool, Activation)> {
    m.fit_on_layer_plan(CTX)
        .unwrap_or_else(|e| panic!("通るはず: {e:?}"))
        .steps
        .iter()
        .map(|s| (s.layer_index, s.has_bias, s.activation))
        .collect()
}

#[test]
fn accepts_stage1_tables() {
    let m = base();
    assert_eq!(steps(&m), vec![(0, true, Activation::None)]);

    let m = base().add_relu().add_linear(4, 2, 2).unwrap();
    assert_eq!(
        steps(&m),
        vec![(0, true, Activation::Relu), (2, true, Activation::None)]
    );

    // 中間の Sigmoid・Tanh・GELU。
    let m = base()
        .add_sigmoid()
        .add_linear(4, 4, 2)
        .unwrap()
        .add_tanh()
        .add_linear(4, 2, 3)
        .unwrap()
        .add_gelu();
    assert_eq!(
        steps(&m),
        vec![
            (0, true, Activation::Sigmoid),
            (2, true, Activation::Tanh),
            (4, true, Activation::Gelu)
        ]
    );
}

#[test]
fn accepts_trailing_activation_of_each_kind() {
    for (m, act) in [
        (base().add_relu(), Activation::Relu),
        (base().add_sigmoid(), Activation::Sigmoid),
        (base().add_tanh(), Activation::Tanh),
        (base().add_gelu(), Activation::Gelu),
    ] {
        assert_eq!(steps(&m), vec![(0, true, act)]);
    }
}

#[test]
fn zero_probability_dropout_family_is_identity() {
    // 先頭・Linear と活性化の間・末尾のどこに置いても恒等写像として列から外れる。
    let m = Sequential::new()
        .add_dropout(0.0)
        .unwrap()
        .add_linear(4, 4, 1)
        .unwrap()
        .add_dropout2d(0.0)
        .unwrap()
        .add_relu()
        .add_alpha_dropout(0.0)
        .unwrap()
        .add_linear(4, 2, 2)
        .unwrap()
        .add_dropout(0.0)
        .unwrap();
    assert_eq!(
        steps(&m),
        vec![(1, true, Activation::Relu), (5, true, Activation::None)]
    );
}

#[test]
fn positive_probability_dropout_family_is_rejected() {
    let cases = [
        ("Dropout", base().add_dropout(0.5).unwrap()),
        ("Dropout2d", base().add_dropout2d(0.5).unwrap()),
        ("AlphaDropout", base().add_alpha_dropout(0.5).unwrap()),
    ];
    for (kind, m) in cases {
        let msg = plan_err(&m);
        assert!(msg.contains(kind), "{msg}");
        assert!(msg.contains("p > 0"), "{msg}");
    }
}

#[test]
fn rejects_every_layer_outside_stage1() {
    let table: Vec<(&str, Sequential)> = vec![
        ("Silu", base().add_silu()),
        ("Hardswish", base().add_hardswish()),
        ("GeluTanh", base().add_gelu_tanh()),
        ("LeakyRelu", base().add_leaky_relu(0.1)),
        ("Elu", base().add_elu(1.0)),
        ("Softmax", base().add_softmax(1)),
        ("LogSoftmax", base().add_log_softmax(1)),
        ("Softplus", base().add_softplus(1.0, 20.0).unwrap()),
        ("Mish", base().add_mish()),
        ("Selu", base().add_selu()),
        ("Softsign", base().add_softsign()),
        ("Hardsigmoid", base().add_hardsigmoid()),
        ("LogSigmoid", base().add_log_sigmoid()),
        ("Tanhshrink", base().add_tanhshrink()),
        ("Celu", base().add_celu(1.0).unwrap()),
        ("Hardshrink", base().add_hardshrink(0.5).unwrap()),
        ("Softshrink", base().add_softshrink(0.5).unwrap()),
        ("Softmin", base().add_softmin(1)),
        ("Threshold", base().add_threshold(0.0, 0.0)),
        ("RRelu", base().add_rrelu(0.1, 0.3).unwrap()),
        ("Hardtanh", base().add_hardtanh(-1.0, 1.0).unwrap()),
        ("Relu6", base().add_relu6()),
        ("Glu", base().add_glu(1)),
        ("PRelu", base().add_prelu(1, 0.25).unwrap()),
        ("Identity", base().add_identity()),
        ("RmsNorm", base().add_rms_norm(4, 1e-5).unwrap()),
        (
            "BatchNorm1d",
            base().add_batch_norm1d(4, 1e-5, 0.1).unwrap(),
        ),
        ("GroupNorm", base().add_group_norm(2, 1e-5).unwrap()),
        ("InstanceNorm", base().add_instance_norm(1e-5).unwrap()),
        (
            "TransformerDecoderLayer",
            base().add_transformer_decoder_layer(4, 2, 8, 1).unwrap(),
        ),
        ("Conv1d", base().add_conv1d(1, 1, 1, 1, 0, 1, 1, 1).unwrap()),
        (
            "AdaptiveAvgPool2d",
            base().add_adaptive_avg_pool2d([1, 1]).unwrap(),
        ),
        ("Mean", base().add_mean(1, false).unwrap()),
        (
            "Reparam",
            base().parametrize_weight_norm(0, Some(1)).unwrap(),
        ),
    ];
    for (kind, m) in table {
        let msg = plan_err(&m);
        assert!(msg.contains(kind), "{kind} が理由文に出ない: {msg}");
        assert!(msg.contains(CTX), "{msg}");
        assert!(msg.contains("gpu-training.md"), "{msg}");
        assert!(!msg.contains("決定記録"), "{msg}");
    }
}

#[test]
fn rejects_parametrized_and_untracked_module() {
    // add_module（構成を記録できない利用者定義層）は `LayerSpec::Unsupported`。
    #[derive(Debug)]
    struct Pass;
    impl crate::nn::Module for Pass {
        fn forward<'t>(
            &self,
            _tape: crate::TapeRef<'t>,
            x: &crate::Var<'t>,
        ) -> Result<crate::Var<'t>, AutodiffError> {
            Ok(*x)
        }
    }
    let m = base().add_module(Pass);
    let msg = plan_err(&m);
    assert!(msg.contains("Unsupported"), "{msg}");
}

#[test]
fn rejects_bad_structure_and_empty_models() {
    // 先頭の活性化・連続する活性化・空モデル・p = 0 の Dropout だけのモデル。
    for m in [
        Sequential::new().add_relu().add_linear(4, 4, 1).unwrap(),
        base().add_relu().add_relu(),
        base().add_relu().add_sigmoid(),
        Sequential::new(),
        Sequential::new().add_dropout(0.0).unwrap(),
    ] {
        let msg = plan_err(&m);
        assert!(
            msg.contains("活性化") || msg.contains("空モデル"),
            "構造の理由が出ない: {msg}"
        );
    }
}

#[test]
fn eval_layout_static_check_matches_production_plan_and_builder() {
    // 本番の E1 判定（恒等層を除いた `FitOnLayerPlan::eval_chain_is_buildable`）を評価し、
    // 恒等層（p = 0 の Dropout 系）を含まない構成では既存ビルダー
    // `build_device_chain_steps(..).is_some()`（CPU store の leaves）と突き合わせる。
    // 恒等層を含む構成と Sigmoid・Tanh・GELU を含む構成は、ビルダーとの
    // 差があるため期待値を直接固定する。
    let models: Vec<(Sequential, Option<bool>)> = vec![
        (base(), None),
        (base().add_relu(), None),
        (base().add_relu().add_linear(4, 2, 2).unwrap(), None),
        // Sigmoid・Tanh・GELU は fit の検証（`Loss` 末尾の eval）が対応する。Logits 末尾の
        // 既存ビルダーは ReLU のままなので突き合わせず、期待値を固定する。
        (base().add_sigmoid(), Some(true)),
        (base().add_tanh(), Some(true)),
        (base().add_gelu(), Some(true)),
        // 恒等層を含む構成: Linear -> Dropout(0) は eval でも通る（§9）。
        (
            Sequential::new()
                .add_dropout(0.0)
                .unwrap()
                .add_linear(4, 4, 1)
                .unwrap(),
            Some(true),
        ),
        (base().add_dropout(0.0).unwrap().add_relu(), Some(true)),
        (base().add_dropout(0.0).unwrap().add_sigmoid(), Some(true)),
    ];
    for (i, (m, fixed)) in models.iter().enumerate() {
        let plan = m
            .fit_on_layer_plan(CTX)
            .unwrap_or_else(|e| panic!("モデル {i} は E1 の層判定を通るはず: {e:?}"));
        let prod = plan.eval_chain_is_buildable();
        match fixed {
            Some(expected) => assert_eq!(prod, *expected, "モデル {i}（期待値固定）"),
            None => {
                let tape = crate::tape();
                let store = m.init_device_param_store(&tape).unwrap();
                let leaves = store.snapshot_resident_params(&tape.0).unwrap();
                assert_eq!(
                    prod,
                    m.build_device_chain_steps(&leaves).is_some(),
                    "モデル {i}（既存ビルダーと不一致）"
                );
                assert_eq!(prod, m.predict_chain_layout_is_buildable(), "モデル {i}");
            }
        }
    }
    // Sigmoid・Tanh・GELU: 検証経路（E1 の eval 判定）は許可し、既存の予測経路
    // （`predict_chain_layout_is_buildable`・`build_device_chain_steps`）は拒否する。
    // 検証側の拡張が予測側へ波及したときにここで検出する。
    for m in [base().add_sigmoid(), base().add_tanh(), base().add_gelu()] {
        let plan = m.fit_on_layer_plan(CTX).expect("E1 の層判定を通る");
        assert!(plan.eval_chain_is_buildable(), "検証経路は許可");
        assert!(!m.predict_chain_layout_is_buildable(), "予測経路は拒否");
        let tape = crate::tape();
        let store = m.init_device_param_store(&tape).unwrap();
        let leaves = store.snapshot_resident_params(&tape.0).unwrap();
        assert!(
            m.build_device_chain_steps(&leaves).is_none(),
            "ビルダーは拒否"
        );
    }
    // E1 を通らない構成（空モデル・先頭活性化・連続活性化）は eval 判定の対象外で、
    // 既存ビルダーも拒否する。
    for m in [
        Sequential::new(),
        Sequential::new().add_relu().add_linear(4, 4, 1).unwrap(),
    ] {
        assert!(m.fit_on_layer_plan(CTX).is_err());
        assert!(!m.predict_chain_layout_is_buildable());
    }
}

#[test]
fn memory_ops_capability_rejects_rocm_and_accepts_cpu() {
    let rocm = RocmBackendOps::new(GfxTarget::Gfx942);
    match check_memory_ops(&rocm, Device::Rocm(1), CTX) {
        Err(BackendError::Unsupported(m)) => assert!(m.contains("MemoryOps"), "{m}"),
        other => panic!("Unsupported を期待: {other:?}"),
    }
    assert!(check_memory_ops(&CpuBackendOps::new(), Device::Cpu, CTX).is_ok());
}

#[test]
fn memory_ops_init_failure_is_not_reported_as_missing_capability() {
    // 静的には対応（CUDA）だが memory_ops() が None のバックエンド（初期化失敗の模擬）は
    // 「MemoryOps を実装しない」ではなく DeviceUnavailable になる。
    let rocm = RocmBackendOps::new(GfxTarget::Gfx942);
    match check_memory_ops(&rocm, Device::Cuda(0), CTX) {
        Err(BackendError::DeviceUnavailable(m)) => assert!(m.contains("初期化"), "{m}"),
        other => panic!("DeviceUnavailable を期待: {other:?}"),
    }
}

#[test]
fn device_activation_capability_rejects_unsupported_backends_before_store() {
    for (m, act) in [
        (base().add_sigmoid(), "Sigmoid"),
        (base().add_tanh(), "Tanh"),
        (base().add_gelu(), "Gelu"),
    ] {
        let plan = m.fit_on_layer_plan(CTX).unwrap();
        assert!(plan.check_device_activations(Device::Cpu, CTX).is_ok());
        assert!(plan.check_device_activations(Device::Cuda(0), CTX).is_ok());
        // ROCm は 3 つとも拒否。
        match plan.check_device_activations(Device::Rocm(1), CTX) {
            Err(BackendError::Unsupported(msg)) => {
                assert!(msg.contains(act) && msg.contains("層 "), "{msg}")
            }
            other => panic!("Unsupported を期待: {other:?}"),
        }
        // Metal は #4606 で Sigmoid・Gelu を開けた。Tanh は所有者決定（#4602）で拒否のまま。
        #[cfg(target_os = "macos")]
        match (act, plan.check_device_activations(Device::Metal, CTX)) {
            ("Tanh", Err(BackendError::Unsupported(msg))) => {
                assert!(msg.contains("Tanh") && msg.contains("層 "), "{msg}")
            }
            ("Sigmoid" | "Gelu", Ok(())) => {}
            (_, other) => panic!("Metal の期待と不一致: {act} {other:?}"),
        }
    }
    // ReLU・活性化なしはどのデバイスでも通る。
    let plan = base().add_relu().fit_on_layer_plan(CTX).unwrap();
    assert!(plan.check_device_activations(Device::Rocm(1), CTX).is_ok());
}

/// #4606: Metal の能力表（Linux CI でも `metal_fit_caps` で検査できる）は Sigmoid・Gelu を受け、
/// Tanh だけを Dense 経路・ノード経路の両方で拒否する。ほかのデバイスの表との対応も固定する。
#[test]
fn metal_caps_accept_sigmoid_gelu_and_reject_tanh_on_dense_and_node_routes() {
    use super::fit_on_precheck::metal_fit_caps;
    let ln_head = |act: fn(Sequential) -> Sequential| {
        act(Sequential::new()
            .add_layer_norm(4, 1e-5)
            .unwrap()
            .add_linear(4, 4, 1)
            .unwrap())
        .add_linear(4, 2, 2)
        .unwrap()
    };
    let emb_head = |act: fn(Sequential) -> Sequential| {
        act(Sequential::new()
            .add_embedding(8, 4, None, 1)
            .unwrap()
            .add_linear(4, 4, 1)
            .unwrap())
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_linear(4, 2, 2)
        .unwrap()
    };
    let dense = |act: fn(Sequential) -> Sequential| act(base()).add_linear(4, 2, 2).unwrap();
    let sig: fn(Sequential) -> Sequential = Sequential::add_sigmoid;
    let gel: fn(Sequential) -> Sequential = Sequential::add_gelu;
    let tan: fn(Sequential) -> Sequential = Sequential::add_tanh;
    let plans = |act: fn(Sequential) -> Sequential| {
        vec![
            ("dense", dense(act)),
            ("LayerNorm→Linear(act)", ln_head(act)),
            ("Embedding→Linear(act)→LayerNorm", emb_head(act)),
        ]
    };
    for act in [sig, gel] {
        for (label, m) in plans(act) {
            let plan = m.fit_on_layer_plan(CTX).unwrap();
            assert!(
                plan.check_device_activations_with_caps(metal_fit_caps(), CTX)
                    .is_ok(),
                "{label}"
            );
            assert!(plan.check_device_activations(Device::Cpu, CTX).is_ok());
            assert!(plan.check_device_activations(Device::Cuda(0), CTX).is_ok());
            assert!(plan.check_device_activations(Device::Rocm(0), CTX).is_err());
        }
    }
    for (label, m) in plans(tan) {
        let plan = m.fit_on_layer_plan(CTX).unwrap();
        match plan.check_device_activations_with_caps(metal_fit_caps(), CTX) {
            Err(BackendError::Unsupported(msg)) => assert!(
                msg.contains("Tanh") && msg.contains("層 ") && msg.contains("#4602"),
                "{label}: {msg}"
            ),
            other => panic!("{label}: Metal の Tanh は拒否のはず: {other:?}"),
        }
        assert!(plan.check_device_activations(Device::Cpu, CTX).is_ok());
        assert!(plan.check_device_activations(Device::Cuda(0), CTX).is_ok());
        assert!(plan.check_device_activations(Device::Rocm(0), CTX).is_err());
    }
    // Sigmoid の層の後ろに Tanh の層がある混在計画は、Tanh の層の添字で拒否される。
    let mixed = base()
        .add_sigmoid()
        .add_linear(4, 4, 2)
        .unwrap()
        .add_tanh()
        .add_linear(4, 2, 3)
        .unwrap();
    let plan = mixed.fit_on_layer_plan(CTX).unwrap();
    match plan.check_device_activations_with_caps(metal_fit_caps(), CTX) {
        Err(BackendError::Unsupported(msg)) => {
            assert!(msg.contains("層 2") && msg.contains("Tanh"), "{msg}")
        }
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

/// 静的拒否条件の列挙（チェーンの `plan_train_chain` が、データを見ずにモデル構造だけで
/// `Unsupported` にするもの）。E1 の `check_chain_static` が同じ述語で判定することを確かめる
/// （`Linear → Linear`・最終出力幅 0 を含む）。
#[test]
fn chain_static_check_rejects_unactivated_middle_and_zero_width_output() {
    let msg = |m: &Sequential| match m.fit_on_layer_plan(CTX).unwrap().check_chain_static(CTX) {
        Err(BackendError::Unsupported(msg)) => msg,
        other => panic!("Unsupported を期待: {other:?}"),
    };
    // 末尾以外に活性化がない（2 層・3 層の先頭と途中）。
    let ll = Sequential::new()
        .add_linear(4, 8, 1)
        .unwrap()
        .add_linear(8, 2, 2)
        .unwrap();
    assert!(msg(&ll).contains("layer 0 activation None"), "{}", msg(&ll));
    let mid = Sequential::new()
        .add_linear(4, 8, 1)
        .unwrap()
        .add_relu()
        .add_linear(8, 8, 2)
        .unwrap()
        .add_linear(8, 2, 3)
        .unwrap();
    assert!(
        msg(&mid).contains("layer 1 activation None"),
        "{}",
        msg(&mid)
    );
    // 最終出力幅 0（単層・活性化つき・多層）。
    for m in [
        Sequential::new().add_linear(4, 0, 1).unwrap(),
        Sequential::new().add_linear(4, 0, 1).unwrap().add_relu(),
        Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_relu()
            .add_linear(8, 0, 2)
            .unwrap(),
    ] {
        assert!(msg(&m).contains("zero-width"), "{}", msg(&m));
    }
}

/// E1 が通す構成（末尾活性化つき・p = 0 の Dropout 入り・単層）は静的検査も通す。
#[test]
fn chain_static_check_accepts_what_the_chain_accepts() {
    let ok = |m: Sequential| {
        m.fit_on_layer_plan(CTX)
            .unwrap()
            .check_chain_static(CTX)
            .unwrap_or_else(|e| panic!("通るはず: {e:?}"))
    };
    ok(Sequential::new().add_linear(4, 2, 1).unwrap());
    ok(Sequential::new().add_linear(4, 2, 1).unwrap().add_sigmoid());
    ok(Sequential::new()
        .add_linear(4, 8, 1)
        .unwrap()
        .add_tanh()
        .add_dropout(0.0)
        .unwrap()
        .add_linear(8, 2, 2)
        .unwrap()
        .add_gelu());
}

/// E1 の静的検査とチェーン本体の事前検証（`plan_train_chain`）が、同じ構成で同じ結論になる
/// ことを実物で突き合わせる（Linear・ReLU だけで組める構成。両者は同じ関数を呼ぶため食い違わない）。
#[test]
fn chain_static_check_agrees_with_resident_chain_validation() {
    use fandhe_ai_autodiff::optim::SgdConfig;
    let sgd = SgdConfig::new(0.1);
    let layouts: Vec<(&str, Sequential, usize, usize)> = vec![
        (
            "Linear→ReLU→Linear",
            Sequential::new()
                .add_linear(4, 8, 1)
                .unwrap()
                .add_relu()
                .add_linear(8, 2, 2)
                .unwrap(),
            4,
            2,
        ),
        (
            "Linear（単層）",
            Sequential::new().add_linear(4, 2, 1).unwrap(),
            4,
            2,
        ),
        (
            "Linear→Linear",
            Sequential::new()
                .add_linear(4, 8, 1)
                .unwrap()
                .add_linear(8, 2, 2)
                .unwrap(),
            4,
            2,
        ),
        (
            "Linear→ReLU→Linear→Linear",
            Sequential::new()
                .add_linear(4, 8, 1)
                .unwrap()
                .add_relu()
                .add_linear(8, 8, 2)
                .unwrap()
                .add_linear(8, 2, 3)
                .unwrap(),
            4,
            2,
        ),
        (
            "出力幅 0",
            Sequential::new().add_linear(4, 0, 1).unwrap(),
            4,
            0,
        ),
    ];
    let mut agreed_ok = 0;
    let mut agreed_err = 0;
    for (label, m, k, n) in layouts {
        let e1 = m.fit_on_layer_plan(CTX).unwrap().check_chain_static(CTX);
        let tape = crate::tape();
        let chain = (|| -> Result<(), AutodiffError> {
            let store = m.init_device_param_store(&tape)?;
            let x = tape.upload_resident(
                &store,
                &super::train_step_chain_tests_3251::host_tensor(1, &[5, k]),
            )?;
            let y = tape.upload_resident(
                &store,
                &super::train_step_chain_tests_3251::host_tensor(2, &[5, n]),
            )?;
            let leaves = store.snapshot_resident_params(&tape.0)?;
            let steps = m
                .build_device_chain_steps(&leaves)
                .ok_or_else(|| BackendError::InvalidArgument("steps".into()))?;
            store
                .validate_train_step_device_chain(&tape.0, &x.0, &y.0, &steps, &sgd)
                .map_err(AutodiffError::Backend)
        })();
        match (&e1, &chain) {
            (Ok(()), Ok(())) => agreed_ok += 1,
            (
                Err(BackendError::Unsupported(e1_msg)),
                Err(AutodiffError::Backend(BackendError::Unsupported(chain_msg))),
            ) => {
                // チェーン側の理由（`plan_train_chain` の本文）が E1 の理由に含まれる
                // （store 生成・upload など別の位置の `Unsupported` を一致扱いにしない）。
                assert!(
                    chain_msg.contains("unsupported (non-final layers")
                        || chain_msg.contains("zero-width"),
                    "{label}: チェーンの拒否が静的検証によるものでない: {chain_msg}"
                );
                // 末尾活性化の許可範囲の文言だけが入口ごとに違う（公開の事前検証は末尾 `None` のみ）
                // ため、層・理由までの共通部分で突き合わせる。
                let common = chain_msg
                    .split(" and the final")
                    .next()
                    .unwrap_or(chain_msg);
                assert!(
                    e1_msg.contains(common),
                    "{label}: E1 の理由がチェーンの理由を含まない: {e1_msg} / {chain_msg}"
                );
                agreed_err += 1;
            }
            other => panic!("{label}: E1 とチェーンの結論が食い違う: {other:?}"),
        }
    }
    assert_eq!((agreed_ok, agreed_err), (2, 3));
}

/// `Embedding → MHA → Flatten(1, 2) → Linear`（`L = 3`・`E = 4`。#4536 の受け入れ形）。
fn emb_mha_flatten_linear() -> Sequential {
    Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_multihead_attention(4, 2, 2)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(12, 3, 3)
        .unwrap()
}

/// 段階 3（イシュー #4495）: LayerNorm・Embedding・MHA はノード経路の規則で判定する。受理する構成と
/// 拒否する構成を両方並べ、拒否の理由文が層の種別名と ctx を含むことを確かめる。
#[test]
fn stage3_layers_follow_fit_on_node_rules() {
    let accepted: Vec<(&str, Sequential)> = vec![
        // Linear の直後が LayerNorm なら活性化なしも可。
        ("Linear→LayerNorm", base().add_layer_norm(4, 1e-5).unwrap()),
        (
            "Embedding→LayerNorm→Linear",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_linear(4, 3, 2)
                .unwrap(),
        ),
        (
            "LayerNorm→Linear(Tanh)→Linear",
            Sequential::new()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_linear(4, 4, 1)
                .unwrap()
                .add_tanh()
                .add_linear(4, 2, 2)
                .unwrap(),
        ),
        (
            "MHA→MHA",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_multihead_attention(4, 2, 2)
                .unwrap(),
        ),
        // MHA と他ノードの混在（#4536）。Linear→MHA は構造としてだけ受理する（Linear は rank 3 を
        // 受けないので、データではホストと同じ形状エラーになる）。
        (
            "Linear→MHA",
            base().add_multihead_attention(4, 2, 1).unwrap(),
        ),
        (
            "Embedding→MHA",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_multihead_attention(4, 2, 1)
                .unwrap(),
        ),
        (
            "Embedding→MHA→Linear",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_linear(4, 3, 2)
                .unwrap(),
        ),
        (
            "LayerNorm→MHA→LayerNorm",
            Sequential::new()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_layer_norm(4, 1e-5)
                .unwrap(),
        ),
    ];
    for (name, m) in &accepted {
        let plan = m
            .fit_on_layer_plan(CTX)
            .unwrap_or_else(|e| panic!("{name} は通るはず: {e:?}"));
        assert!(plan.nodes.is_some(), "{name}: ノード経路の計画のはず");
        assert!(plan.steps.is_empty(), "{name}");
        assert!(plan.eval_chain_is_buildable(), "{name}");
        assert_eq!(plan.param_count(), m.trainable_parameters().len(), "{name}");
    }
    // TransformerEncoder（#4498）: ノード経路で受理する。残差を eval チェーンが受けないため検証データ付きは
    // 拒否し（`eval_chain_is_buildable` が偽）、パラメータ数は q・k・v・out・linear1・linear2・norm1・norm2 の
    // 16 個。CPU・Metal は通し、CUDA は専用フラグ（`transformer_encoder`。残差部品なし）で拒否する。
    for (name, m) in [
        (
            "TEL",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap(),
        ),
        (
            "LayerNorm→TEL",
            Sequential::new()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap(),
        ),
        (
            "Embedding→TEL→TEL",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_transformer_encoder(4, 2, 8, 2)
                .unwrap(),
        ),
    ] {
        let plan = m
            .fit_on_layer_plan(CTX)
            .unwrap_or_else(|e| panic!("{name} は通るはず: {e:?}"));
        assert!(plan.nodes.is_some(), "{name}");
        assert!(!plan.eval_chain_is_buildable(), "{name}");
        assert_eq!(plan.param_count(), m.trainable_parameters().len(), "{name}");
        assert!(plan.check_device_layers(Device::Cpu, CTX).is_ok(), "{name}");
        assert!(metal_layers(&plan).is_ok(), "{name}");
        match plan.check_device_layers(Device::Cuda(0), CTX) {
            Err(BackendError::Unsupported(msg)) => {
                // 先頭の LayerNorm・Embedding は #4510 で CUDA でも通るため、拒否の理由は常に TEL（残差部品なし）。
                assert!(msg.contains("TransformerEncoder"), "{name}: {msg}");
            }
            other => panic!("{name}: CUDA は Unsupported を期待: {other:?}"),
        }
    }
    // Flatten(1, 2) を含む MHA 列（#4536）: ノード経路で受理し、eval チェーンが受けないため検証データ付きは
    // 拒否する（`eval_chain_is_buildable` が偽）。`param_count` は Flatten を 0 と数える。
    let flat_model = emb_mha_flatten_linear();
    let plan = flat_model
        .fit_on_layer_plan(CTX)
        .unwrap_or_else(|e| panic!("Embedding→MHA→Flatten→Linear は通るはず: {e:?}"));
    assert!(plan.nodes.is_some());
    assert!(!plan.eval_chain_is_buildable());
    assert_eq!(plan.param_count(), flat_model.trainable_parameters().len());
    assert!(plan.summary().contains("Flatten"), "{}", plan.summary());
    // MHA・Embedding・Linear だけなので CPU・CUDA（#4510）・Metal（#4521）は通し、ROCm は層フラグで拒否する。
    assert!(plan.check_device_layers(Device::Cpu, CTX).is_ok());
    assert!(
        plan.check_device_layers_with_caps(super::fit_on_precheck::metal_fit_caps(), CTX)
            .is_ok()
    );
    #[cfg(target_os = "macos")]
    assert!(plan.check_device_layers(Device::Metal, CTX).is_ok());
    assert!(plan.check_device_layers(Device::Cuda(0), CTX).is_ok());
    assert!(plan.check_device_layers(Device::Rocm(0), CTX).is_err());
    // 検証データなしの E1 は通る（Flatten の次元・位置の規則は計画段階で判定済み）。
    assert!(plan.check_chain_static(CTX).is_ok());
    let rejected: Vec<(&str, &str, Sequential)> = vec![
        // Embedding は先頭にだけ置ける。
        (
            "Linear→Embedding",
            "Embedding",
            base().add_embedding(4, 4, None, 1).unwrap(),
        ),
        // MHA 列の Linear は活性化なしか Relu だけ（#4536）。
        (
            "MHA→Flatten→Linear(Sigmoid)",
            "Linear",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_flatten(1, 2)
                .add_linear(12, 3, 2)
                .unwrap()
                .add_sigmoid(),
        ),
        // Flatten は (1, 2) を 1 回だけ・直後に Linear か LayerNorm・後ろに MHA は置けない・末尾は不可。
        (
            "MHA→Flatten(1,3)→Linear",
            "Flatten",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_flatten(1, 3)
                .add_linear(12, 3, 2)
                .unwrap(),
        ),
        (
            "MHA→Flatten→Flatten→Linear",
            "Flatten",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_flatten(1, 2)
                .add_flatten(1, 2)
                .add_linear(12, 3, 2)
                .unwrap(),
        ),
        (
            "MHA→Flatten",
            "Flatten",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_flatten(1, 2),
        ),
        (
            "MHA→Flatten→MHA",
            "Flatten",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_flatten(1, 2)
                .add_multihead_attention(4, 2, 2)
                .unwrap(),
        ),
        (
            "Flatten→MHA（先頭の Flatten）",
            "Flatten",
            Sequential::new()
                .add_flatten(1, 2)
                .add_multihead_attention(4, 2, 1)
                .unwrap(),
        ),
        // MHA を含まない列に Flatten は置けない。
        (
            "Embedding→LayerNorm→Flatten→Linear",
            "Flatten",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_flatten(1, 2)
                .add_linear(12, 3, 2)
                .unwrap(),
        ),
        // Conv2d・MaxPool2d と MHA は同じモデルに置けない。
        (
            "Conv2d→MHA",
            "同じモデル",
            Sequential::new()
                .add_conv2d(1, 2, [1, 1], [1, 1], [0, 0], [1, 1], 1, 1)
                .unwrap()
                .add_multihead_attention(4, 2, 2)
                .unwrap(),
        ),
        (
            "MHA→MaxPool2d",
            "同じモデル",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap(),
        ),
        // LayerNorm の直後の活性化は置けない。
        (
            "LayerNorm→ReLU",
            "活性化",
            base().add_layer_norm(4, 1e-5).unwrap().add_relu(),
        ),
        // 中間の Linear は活性化が必須（直後が LayerNorm でない場合）。
        (
            "Linear→Linear→LayerNorm",
            "Linear",
            base()
                .add_linear(4, 4, 2)
                .unwrap()
                .add_layer_norm(4, 1e-5)
                .unwrap(),
        ),
        // Mean（#4499）は MHA 系列の後ろの `dim = 1`・`keepdim = false` だけを 1 回受ける。
        (
            "Linear→Mean（MHA なし）",
            "Mean",
            base().add_mean(1, false).unwrap(),
        ),
        (
            "Embedding→Mean→Linear（MHA なし）",
            "Mean",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_linear(4, 2, 2)
                .unwrap(),
        ),
        (
            "TEL→Mean(dim=2)",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(2, false)
                .unwrap(),
        ),
        (
            "TEL→Mean(keepdim)",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, true)
                .unwrap(),
        ),
        (
            "TEL→Mean→Mean",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_mean(1, false)
                .unwrap(),
        ),
        (
            "Mean→MHA（先頭の Mean）",
            "Mean",
            Sequential::new()
                .add_mean(1, false)
                .unwrap()
                .add_multihead_attention(4, 2, 1)
                .unwrap(),
        ),
        (
            "TEL→Mean→TEL",
            "TransformerEncoder",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_transformer_encoder(4, 2, 8, 2)
                .unwrap(),
        ),
        (
            "TEL→Mean→Flatten→Linear",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_flatten(1, 2)
                .add_linear(4, 2, 2)
                .unwrap(),
        ),
        (
            "TEL→Flatten→Mean",
            "Flatten",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_flatten(1, 2)
                .add_mean(1, false)
                .unwrap(),
        ),
    ];
    for (name, kind, m) in &rejected {
        let msg = plan_err(m);
        assert!(msg.contains(kind), "{name}: 種別が理由文に出ない: {msg}");
        assert!(msg.contains(CTX), "{name}: {msg}");
    }
}

/// Mean（#4499）: MHA 系列の後ろの `Mean(1, false)` はノード経路で受理する。ハンズオン形（Embedding→TEL→Mean→Linear）
/// を含む。eval チェーンは Mean を受けないため検証データ付きは拒否し（`eval_chain_is_buildable` が偽）、
/// パラメータ数は計画と一致する。CPU は通し、CUDA は専用フラグ `mean` で層名つきに拒否する。
#[test]
fn mean_after_attention_is_accepted_on_cpu_only() {
    let accepted: Vec<(&str, Sequential)> = vec![
        (
            "TEL→Mean",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap(),
        ),
        (
            "MHA→Mean→Linear",
            Sequential::new()
                .add_multihead_attention(4, 2, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_linear(4, 2, 2)
                .unwrap(),
        ),
        (
            "Embedding→TEL→Mean→Linear",
            Sequential::new()
                .add_embedding(8, 4, None, 1)
                .unwrap()
                .add_transformer_encoder(4, 2, 8, 2)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_linear(4, 3, 3)
                .unwrap(),
        ),
        (
            "TEL→Mean→LayerNorm→Linear",
            Sequential::new()
                .add_transformer_encoder(4, 2, 8, 1)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_linear(4, 3, 2)
                .unwrap(),
        ),
    ];
    for (name, m) in &accepted {
        let plan = m
            .fit_on_layer_plan(CTX)
            .unwrap_or_else(|e| panic!("{name} は通るはず: {e:?}"));
        assert!(plan.nodes.is_some(), "{name}: ノード経路の計画のはず");
        assert!(!plan.eval_chain_is_buildable(), "{name}");
        assert_eq!(plan.param_count(), m.trainable_parameters().len(), "{name}");
        assert!(plan.check_device_layers(Device::Cpu, CTX).is_ok(), "{name}");
        match plan.check_device_layers(Device::Cuda(0), CTX) {
            Err(BackendError::Unsupported(msg)) => {
                // Embedding・MHA・LayerNorm は #4510 で開いたため、拒否の理由は TEL か Mean（部品なし）に限る。
                assert!(
                    msg.contains("TransformerEncoder") || msg.contains("Mean"),
                    "{name}: {msg}"
                )
            }
            other => panic!("{name}: CUDA は Unsupported を期待: {other:?}"),
        }
    }
}

/// デバイスの層フラグ（CPU → CUDA → Metal の順に段階解除。CUDA は LayerNorm・Embedding・MHA・CNN を
/// 解除し、TEL・Mean・ノード経路の Adam は閉じたまま。Metal は TEL も開く）。
/// 公開入口は `resolve_ops` が CI で CUDA・Metal を落とすため、純関数を直接呼んで固定する。
#[test]
fn device_layer_flags_open_cuda_and_metal_for_stage23() {
    use super::fit_on_precheck::device_fit_caps;
    let cpu = device_fit_caps(Device::Cpu);
    assert!(cpu.layer_norm && cpu.embedding && cpu.multihead_attention && cpu.transformer_encoder);
    // Mean（#4499）は専用フラグで、CPU だけ true（CUDA・Metal・ROCm は部品が未実装のため false のまま）。
    assert!(cpu.mean && cpu.node_chain_adam && cpu.layer_norm_max_hidden.is_none());
    // CUDA（#4510）: 段階 2・3 の層は true。残差・Mean の部品がなく、ノード経路の Adam も未実測のため
    // TEL・Mean・`node_chain_adam` は false。
    let cu = device_fit_caps(Device::Cuda(0));
    assert!(cu.layer_norm && cu.embedding && cu.multihead_attention && cu.cnn_layers);
    assert!(!cu.transformer_encoder && !cu.mean && !cu.node_chain_adam);
    let r = device_fit_caps(Device::Rocm(0));
    assert!(
        !r.layer_norm
            && !r.embedding
            && !r.multihead_attention
            && !r.cnn_layers
            && !r.transformer_encoder
            && !r.mean
            && !r.node_chain_adam,
        "Rocm"
    );
    // Metal は #4521 で LayerNorm・Embedding・MHA・CNN を開き、#4606 で Sigmoid・Gelu の活性化を開き、
    // 残差部品がある TEL も開いた。Mean・Adam・Tanh（所有者決定 #4602）は閉じたまま。
    // 表は cfg を外した `metal_fit_caps` で Linux CI でも固定する。
    let c = super::fit_on_precheck::metal_fit_caps();
    assert!(c.layer_norm && c.embedding && c.multihead_attention && c.cnn_layers);
    assert!(c.transformer_encoder && !c.mean && !c.node_chain_adam);
    assert!(c.resident_activations && !c.resident_tanh);
    assert!(device_fit_caps(Device::Cpu).resident_tanh && cu.resident_tanh && !r.resident_tanh);
    assert!(c.memory_ops);
    assert_eq!(c.layer_norm_max_hidden, Some(1 << 24));
    #[cfg(target_os = "macos")]
    assert_eq!(device_fit_caps(Device::Metal), c);
    // 既存の段階 1 の 2 フラグは CUDA で true のまま（層フラグの追加で退行しない）。
    let cuda = device_fit_caps(Device::Cuda(0));
    assert!(cuda.memory_ops && cuda.resident_activations);

    let m = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap();
    let plan = m.fit_on_layer_plan(CTX).unwrap();
    assert!(plan.check_device_layers(Device::Cpu, CTX).is_ok());
    assert!(plan.check_device_layers(Device::Cuda(0), CTX).is_ok());
    match plan.check_device_layers(Device::Rocm(0), CTX) {
        Err(BackendError::Unsupported(msg)) => {
            assert!(msg.contains("Embedding") && msg.contains("層 0"), "{msg}")
        }
        other => panic!("Rocm: Unsupported を期待: {other:?}"),
    }
    // Linear だけの計画は層フラグの対象外。
    let lin = base().fit_on_layer_plan(CTX).unwrap();
    assert!(lin.check_device_layers(Device::Cuda(0), CTX).is_ok());
}

/// ノード経路の件数検査。`param_count` が `trainable_parameters()` と一致し、
/// 計画を壊すと `init_fit_on_param_store` が件数不一致で fail-closed に拒否する。
#[test]
fn node_route_param_count_matches_and_mismatch_is_rejected() {
    let m = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_linear(4, 4, 1)
        .unwrap();
    let plan = m.fit_on_layer_plan(CTX).unwrap();
    assert!(plan.nodes.is_some());
    assert_eq!(plan.param_count(), m.trainable_parameters().len());
    let tape = Tape(fandhe_ai_autodiff::Tape::new_with_ops(Box::new(
        CpuBackendOps::new(),
    )));
    let r = m.init_fit_on_param_store(&tape, &plan);
    assert!(r.is_ok(), "{:?}", r.err());

    // MHA（q・k・v・out の 4 射影 × weight・bias）も件数が一致する。
    let mha = Sequential::new().add_multihead_attention(4, 2, 1).unwrap();
    let mha_plan = mha.fit_on_layer_plan(CTX).unwrap();
    assert_eq!(mha_plan.param_count(), mha.trainable_parameters().len());

    let mut bad = plan.clone();
    if let Some(nodes) = bad.nodes.as_mut() {
        nodes.pop();
    }
    match m.init_fit_on_param_store(&tape, &bad) {
        Err(BackendError::InvalidArgument(msg)) => assert!(msg.contains("一致しない"), "{msg}"),
        other => panic!("件数不一致の拒否を期待: {:?}", other.map(|_| ())),
    }
}
// ---------------------------------------------------------------- Metal の E1 解除（#4521）

/// Metal の表で層を判定する（`Device::Metal` は macOS だけの variant のため、Linux CI でも
/// 回るよう表を直接渡す）。
fn metal_layers(plan: &FitOnLayerPlan) -> Result<(), BackendError> {
    plan.check_device_layers_with_caps(super::fit_on_precheck::metal_fit_caps(), CTX)
}

#[test]
fn metal_caps_accept_stage23_layers_and_tel_and_reject_mean() {
    // CNN。
    let cnn_model = Sequential::new()
        .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 1)
        .unwrap();
    assert!(metal_layers(&cnn_model.fit_on_layer_plan(CTX).unwrap()).is_ok());
    // Embedding → LayerNorm。
    let seq = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap();
    assert!(metal_layers(&seq.fit_on_layer_plan(CTX).unwrap()).is_ok());
    // Embedding → MHA → Flatten → Linear。
    assert!(metal_layers(&emb_mha_flatten_linear().fit_on_layer_plan(CTX).unwrap()).is_ok());
    // TEL は残差部品があるため受理する（Mean は部品がなく層名つきで拒否のまま）。
    let tel = Sequential::new()
        .add_transformer_encoder(4, 2, 8, 3)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(8, 2, 4)
        .unwrap();
    assert!(metal_layers(&tel.fit_on_layer_plan(CTX).unwrap()).is_ok());
    let tel_mean = Sequential::new()
        .add_transformer_encoder(4, 2, 8, 3)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(4, 2, 4)
        .unwrap();
    match metal_layers(&tel_mean.fit_on_layer_plan(CTX).unwrap()) {
        Err(BackendError::Unsupported(msg)) => assert!(msg.contains("Mean"), "{msg}"),
        other => panic!("Mean の拒否を期待: {other:?}"),
    }
}

#[test]
fn metal_caps_gate_layer_norm_hidden_at_two_pow_24() {
    let model = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap();
    let mut plan = model.fit_on_layer_plan(CTX).unwrap();
    let max = super::fit_on_precheck::METAL_LN_MAX_HIDDEN;
    assert_eq!(max, 1 << 24);
    let set_hidden = |plan: &mut FitOnLayerPlan, h: usize| {
        for n in plan.nodes.as_mut().unwrap() {
            if let super::fit_on_nodes::FitOnNode::LayerNorm { hidden, .. } = n {
                *hidden = h;
            }
        }
    };
    set_hidden(&mut plan, max);
    assert!(metal_layers(&plan).is_ok());
    set_hidden(&mut plan, max + 1);
    match metal_layers(&plan) {
        Err(BackendError::Unsupported(msg)) => {
            assert!(msg.contains("LayerNorm") && msg.contains("層 1"), "{msg}")
        }
        other => panic!("hidden 上限超過の拒否を期待: {other:?}"),
    }
    // 上限のない表（CPU）は通す。
    assert!(
        plan.check_device_layers_with_caps(
            super::fit_on_precheck::device_fit_caps(Device::Cpu),
            CTX
        )
        .is_ok()
    );
}

#[test]
fn adam_family_is_gated_for_stage23_plans_by_node_chain_adam_flag() {
    use super::fit_on_precheck::{device_fit_caps, metal_fit_caps};
    let cnn_model = Sequential::new()
        .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 1)
        .unwrap();
    let cnn_plan = cnn_model.fit_on_layer_plan(CTX).unwrap();
    let node_plan = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .fit_on_layer_plan(CTX)
        .unwrap();
    let dense_plan = base().fit_on_layer_plan(CTX).unwrap();
    let metal = metal_fit_caps();
    let cpu = device_fit_caps(Device::Cpu);
    for p in [&cnn_plan, &node_plan] {
        match p.check_device_optimizer_with_caps(metal, true, CTX) {
            Err(BackendError::Unsupported(msg)) => assert!(msg.contains("SGD"), "{msg}"),
            other => panic!("Metal × Adam の拒否を期待: {other:?}"),
        }
        assert!(
            p.check_device_optimizer_with_caps(metal, false, CTX)
                .is_ok()
        );
        assert!(p.check_device_optimizer_with_caps(cpu, true, CTX).is_ok());
        assert!(p.check_device_optimizer_with_caps(cpu, false, CTX).is_ok());
    }
    // Dense 経路（段階 1）の Metal × Adam は従来どおり通す。
    assert!(
        dense_plan
            .check_device_optimizer_with_caps(metal, true, CTX)
            .is_ok()
    );
}

/// #4510: CNN 経路・ノード経路の Adam・AdamW は `node_chain_adam` が false のデバイス（CUDA・ROCm）で
/// store 生成前に拒否し（SGD だけ対応）、CPU は通す。Dense 経路は段階 1 の CUDA Adam（#4369）を退行
/// させないため常に通る。SGD 側（`is_adam_family = false`）はどのデバイスでも対象外。
#[test]
fn node_and_cnn_adam_is_gated_by_the_dedicated_device_flag() {
    let cnn = Sequential::new()
        .add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 1)
        .unwrap()
        .add_flatten(1, 3)
        .add_linear(2, 2, 2)
        .unwrap();
    let node = Sequential::new()
        .add_embedding(8, 4, None, 1)
        .unwrap()
        .add_linear(4, 4, 1)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_linear(4, 2, 2)
        .unwrap();
    for (name, m) in [("CNN", cnn), ("ノード", node)] {
        let plan = match m.fit_on_layer_plan(CTX) {
            Ok(p) => p,
            Err(e) => panic!("{name}: {e:?}"),
        };
        assert!(
            plan.check_device_optimizer(Device::Cpu, true, CTX).is_ok(),
            "{name}"
        );
        for d in [Device::Cuda(0), Device::Rocm(0)] {
            match plan.check_device_optimizer(d, true, CTX) {
                Err(BackendError::Unsupported(msg)) => {
                    assert!(msg.contains("SGD"), "{name} {d:?}: {msg}")
                }
                other => panic!("{name} {d:?}: Unsupported を期待: {other:?}"),
            }
            assert!(
                plan.check_device_optimizer(d, false, CTX).is_ok(),
                "{name} {d:?}"
            );
        }
    }
    let dense = base().fit_on_layer_plan(CTX).unwrap();
    for d in [Device::Cpu, Device::Cuda(0)] {
        assert!(dense.check_device_optimizer(d, true, CTX).is_ok(), "{d:?}");
    }
}
