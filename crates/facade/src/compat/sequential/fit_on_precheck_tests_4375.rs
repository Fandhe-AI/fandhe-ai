//! イシュー #4375: `fit_on` 系の E1（層の許可リスト・eval 経路の静的判定・`MemoryOps` 能力判定）の
//! 単体テスト。副作用のない純関数を直接呼ぶ（公開入口を通す検査は `training/fit_on_tests_4375.rs`）。
//!
//! 判定の正は `docs/compat-gpu-fit-entry-decision.md` §4 E1・§9 段階 1・§17 項目 4。

use super::fit_on_precheck::check_memory_ops;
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
        ("Flatten", base().add_flatten(1, 1)),
        ("Identity", base().add_identity()),
        ("LayerNorm", base().add_layer_norm(4, 1e-5).unwrap()),
        ("RmsNorm", base().add_rms_norm(4, 1e-5).unwrap()),
        (
            "BatchNorm1d",
            base().add_batch_norm1d(4, 1e-5, 0.1).unwrap(),
        ),
        ("GroupNorm", base().add_group_norm(2, 1e-5).unwrap()),
        ("InstanceNorm", base().add_instance_norm(1e-5).unwrap()),
        ("Embedding", base().add_embedding(4, 4, None, 1).unwrap()),
        (
            "MultiheadAttention",
            base().add_multihead_attention(4, 2, 1).unwrap(),
        ),
        (
            "TransformerEncoder",
            base().add_transformer_encoder(4, 2, 8, 1).unwrap(),
        ),
        ("Conv1d", base().add_conv1d(1, 1, 1, 1, 0, 1, 1, 1).unwrap()),
        (
            "Conv2d",
            base()
                .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 1)
                .unwrap(),
        ),
        (
            "MaxPool2d",
            base().add_max_pool2d([2, 2], None, [0, 0], [1, 1]).unwrap(),
        ),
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
        assert!(msg.contains("段階 1"), "{msg}");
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
    // 恒等層を含む構成はビルダーが元の層列を見て拒否するため、段階 1 の期待値を直接固定する。
    let models: Vec<(Sequential, Option<bool>)> = vec![
        (base(), None),
        (base().add_relu(), None),
        (base().add_relu().add_linear(4, 2, 2).unwrap(), None),
        (base().add_sigmoid(), None),
        (base().add_tanh(), None),
        (base().add_gelu(), None),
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
        (base().add_dropout(0.0).unwrap().add_sigmoid(), Some(false)),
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
        #[cfg(target_os = "macos")]
        let devices = vec![Device::Rocm(1), Device::Metal];
        #[cfg(not(target_os = "macos"))]
        let devices = vec![Device::Rocm(1)];
        for d in devices {
            match plan.check_device_activations(d, CTX) {
                Err(BackendError::Unsupported(msg)) => {
                    assert!(msg.contains(act) && msg.contains("層 "), "{msg}")
                }
                other => panic!("Unsupported を期待: {other:?}"),
            }
        }
    }
    // ReLU・活性化なしはどのデバイスでも通る。
    let plan = base().add_relu().fit_on_layer_plan(CTX).unwrap();
    assert!(plan.check_device_activations(Device::Rocm(1), CTX).is_ok());
}
