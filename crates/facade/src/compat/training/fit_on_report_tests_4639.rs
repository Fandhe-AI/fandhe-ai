//! イシュー #4639: `fit_on` 系の E1 が、静的に分かる未対応（層・optimizer・損失・組合せ）を
//! 1 つの `Unsupported` にまとめて報告し、対応表を案内することのテスト。
//!
//! 拒否する構成の集合・エラーの型は変えない。ここでは「複数箇所が同時に出る」ことと、
//! 単独の欠陥が従来どおり 1 件だけ出ることを、能力表を直接渡して Linux CI で確かめる
//! （`fit_on_static_check` は能力表を引数に取る）。

use super::*;
use crate::compat::callbacks::EmaCallback;
use crate::compat::sequential::fit_on_precheck::{
    FitOnInputShapes, device_fit_caps, metal_fit_caps,
};
use crate::optim::{AdamConfig, LbfgsConfig, SgdConfig};

const D: usize = 4;

fn sgd() -> Optimizer {
    Optimizer::Sgd(SgdConfig::new(0.05))
}

fn compile(mut m: Sequential, opt: Optimizer, loss: Loss) -> Sequential {
    m.compile(opt, loss).expect("compile");
    m
}

/// 静的検査を能力表つきで直接呼ぶ。
fn check(
    m: &Sequential,
    caps: crate::compat::sequential::fit_on_precheck::DeviceFitCaps,
    config: &FitConfig,
    callbacks: &[Callback],
) -> Result<(), BackendError> {
    let compiled = m.compiled.as_ref().expect("compile 済み");
    m.fit_on_static_check(
        caps,
        "fit_on",
        config,
        compiled,
        callbacks,
        FitOnInputShapes {
            train_x: &[8, 4],
            validation_x: None,
        },
        false,
    )
    .map(|_| ())
}

fn report(r: Result<(), BackendError>) -> String {
    match r {
        Err(BackendError::Unsupported(m)) => m,
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

/// 報告の件数（ヘッダの「N 件」）。
fn count_of(m: &str) -> usize {
    let after = m.split("未対応の構成が ").nth(1).expect("ヘッダ");
    after
        .split(' ')
        .next()
        .and_then(|n| n.parse().ok())
        .expect("件数")
}

/// ハンズオンの構成（Transpose・Conv1d・TransformerEncoder・Mean・Linear）。
fn handson() -> Sequential {
    Sequential::new()
        .add_transpose(1, 2)
        .unwrap()
        .add_conv1d(D, D, 1, 1, 0, 1, 1, 1)
        .unwrap()
        .add_transformer_encoder(D, 2, 8, 2)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, 3, 3)
        .unwrap()
}

#[test]
fn handson_on_cuda_reports_every_static_unsupported_at_once() {
    let m = compile(
        handson(),
        Optimizer::Adam(AdamConfig::default()),
        Loss::CrossEntropy,
    );
    let msg = report(check(
        &m,
        device_fit_caps(Device::Cuda(0)),
        &FitConfig::new(1, 4),
        &[],
    ));
    for want in [
        "層 0（Transpose）",
        "層 1（Conv1d）",
        "層 2（TransformerEncoder）",
        "層 3（Mean）",
        "Adam",
        "CrossEntropy",
    ] {
        assert!(msg.contains(want), "{want} が出ない: {msg}");
    }
    // optimizer の行はモデルの中身によらず 1 件（#4659）。
    assert_eq!(msg.matches("Adam・AdamW は").count(), 1, "{msg}");
    assert_eq!(count_of(&msg), 6, "{msg}");
    assert!(msg.contains("gpu-training.md"), "{msg}");
    assert!(msg.contains("追加の未対応が出ることがある"), "{msg}");
    assert!(!msg.contains("決定記録"), "{msg}");
}

#[test]
fn handson_on_cpu_reports_only_what_cpu_still_rejects() {
    let m = compile(
        handson(),
        Optimizer::Adam(AdamConfig::default()),
        Loss::CrossEntropy,
    );
    let msg = report(check(
        &m,
        device_fit_caps(Device::Cpu),
        &FitConfig::new(1, 4),
        &[],
    ));
    // CPU は TransformerEncoder・Mean の部品を持つので層のデバイス拒否は出ない。
    assert!(msg.contains("層 0（Transpose）"), "{msg}");
    assert!(msg.contains("層 1（Conv1d）"), "{msg}");
    assert!(
        !msg.contains("層 2（TransformerEncoder）はこのデバイス"),
        "{msg}"
    );
    assert!(!msg.contains("層 3（Mean）はこのデバイス"), "{msg}");
    // MHA 系の Adam・CE は CPU でも未対応。
    assert!(msg.contains("Adam"), "{msg}");
    assert!(msg.contains("CrossEntropy"), "{msg}");
}

#[test]
fn metal_tanh_and_unsupported_layer_are_reported_together() {
    let m = compile(
        Sequential::new()
            .add_linear(D, D, 1)
            .unwrap()
            .add_tanh()
            .add_linear(D, D, 2)
            .unwrap()
            .add_silu(),
        sgd(),
        Loss::Mse,
    );
    let msg = report(check(&m, metal_fit_caps(), &FitConfig::new(1, 4), &[]));
    assert!(msg.contains("Tanh"), "{msg}");
    assert!(msg.contains("層 3（Silu）"), "{msg}");
    assert_eq!(count_of(&msg), 2, "{msg}");
    // 計画が作れない経路でも、活性化の層番号は直前の Linear の番号（計画が作れる経路と同じ基準）。
    assert!(msg.contains("層 0（Linear 直後の活性化 Tanh）"), "{msg}");
}

/// 計画が作れない場合も、LayerNorm の幅上限違反（Metal の hidden 上限超過）を未対応の Silu と
/// 同時に報告する（`check_device_layers_collect` と同じ判定・同じ文面）。
#[test]
fn metal_layer_norm_width_limit_is_reported_with_unsupported_layer() {
    use crate::compat::sequential::fit_on_precheck::METAL_LN_MAX_HIDDEN;
    let hidden = METAL_LN_MAX_HIDDEN + 1;
    let m = compile(
        Sequential::new()
            .add_layer_norm(hidden, 1e-5)
            .unwrap()
            .add_silu(),
        sgd(),
        Loss::Mse,
    );
    let msg = report(check(&m, metal_fit_caps(), &FitConfig::new(1, 4), &[]));
    assert!(msg.contains("層 1（Silu）"), "{msg}");
    assert!(
        msg.contains(&format!("層 0（LayerNorm）の hidden = {hidden}")),
        "{msg}"
    );
}

/// 計画が作れる場合も、デバイス能力の拒否は全層分を集める（最初の 1 件で打ち切らない）。
/// 層番号は活性化が付く Linear の番号で、計画が作れない経路と同じ表示になる。
#[test]
fn plan_path_collects_every_device_cap_rejection() {
    let m = compile(
        Sequential::new()
            .add_linear(D, D, 1)
            .unwrap()
            .add_tanh()
            .add_linear(D, D, 2)
            .unwrap()
            .add_tanh(),
        sgd(),
        Loss::Mse,
    );
    let msg = report(check(&m, metal_fit_caps(), &FitConfig::new(1, 4), &[]));
    assert_eq!(count_of(&msg), 2, "{msg}");
    assert!(msg.contains("層 0（Linear 直後の活性化 Tanh）"), "{msg}");
    assert!(msg.contains("層 2（Linear 直後の活性化 Tanh）"), "{msg}");
}

#[test]
fn loss_optimizer_and_combinations_are_all_listed() {
    let m = compile(
        Sequential::new()
            .add_linear(D, D, 1)
            .unwrap()
            .add_relu()
            .add_linear(D, 2, 2)
            .unwrap()
            .add_silu(),
        Optimizer::Lbfgs(LbfgsConfig::default()),
        Loss::Bce,
    );
    let mut config = FitConfig::new(1, 4);
    config.accumulate_steps = 2;
    let cbs = [Callback::Ema(EmaCallback::new(0.9).unwrap())];
    let msg = report(check(&m, device_fit_caps(Device::Cpu), &config, &cbs));
    for want in ["Silu", "Bce", "Lbfgs", "accumulate_steps", "Callback::Ema"] {
        assert!(msg.contains(want), "{want} が出ない: {msg}");
    }
    assert_eq!(count_of(&msg), 5, "{msg}");
}

#[test]
fn single_defects_stay_a_single_finding() {
    let cases: Vec<(&str, Sequential)> = vec![
        (
            "Silu",
            compile(
                Sequential::new().add_linear(D, D, 1).unwrap().add_silu(),
                sgd(),
                Loss::Mse,
            ),
        ),
        (
            "Linear→Linear",
            compile(
                Sequential::new()
                    .add_linear(D, D, 1)
                    .unwrap()
                    .add_linear(D, D, 2)
                    .unwrap(),
                sgd(),
                Loss::Mse,
            ),
        ),
        (
            "Bce",
            compile(
                Sequential::new().add_linear(D, D, 1).unwrap(),
                sgd(),
                Loss::Bce,
            ),
        ),
    ];
    for (label, m) in cases {
        let msg = report(check(
            &m,
            device_fit_caps(Device::Cpu),
            &FitConfig::new(1, 4),
            &[],
        ));
        assert_eq!(count_of(&msg), 1, "{label}: {msg}");
        assert!(msg.contains("gpu-training.md"), "{label}: {msg}");
    }
}

#[test]
fn supported_model_still_passes_the_static_check() {
    let m = compile(
        Sequential::new()
            .add_linear(D, D, 1)
            .unwrap()
            .add_relu()
            .add_linear(D, 2, 2)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    for caps in [
        device_fit_caps(Device::Cpu),
        device_fit_caps(Device::Cuda(0)),
        metal_fit_caps(),
    ] {
        check(&m, caps, &FitConfig::new(1, 4), &[]).expect("通るはず");
    }
}

/// 公開入口（`Device::Cpu`）でも複数箇所が 1 つの `Unsupported` に出る。拒否時はパラメータが不変。
#[test]
fn public_entry_reports_multiple_findings_and_leaves_parameters_untouched() {
    let mut m = compile(
        Sequential::new()
            .add_linear(D, D, 1)
            .unwrap()
            .add_silu()
            .add_conv1d(D, D, 1, 1, 0, 1, 1, 1)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let before: Vec<Vec<f32>> = m
        .trainable_parameters()
        .iter()
        .map(|t| t.contiguous().as_slice().unwrap().to_vec())
        .collect();
    let x = Tensor::new(vec![0.1f32; 8 * D], &[8, D]).unwrap();
    let y = Tensor::new(vec![0.2f32; 8 * D], &[8, D]).unwrap();
    let mut cbs = [Callback::Ema(EmaCallback::new(0.9).unwrap())];
    let r = m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(1, 4),
        None,
        &mut cbs,
        &[],
    );
    let msg = match r {
        Err(AutodiffError::Backend(BackendError::Unsupported(m))) => m,
        other => panic!("Backend(Unsupported) を期待: {other:?}"),
    };
    for want in [
        "層 1（Silu）",
        "層 2（Conv1d）",
        "Callback::Ema",
        "gpu-training.md",
    ] {
        assert!(msg.contains(want), "{want} が出ない: {msg}");
    }
    let after: Vec<Vec<f32>> = m
        .trainable_parameters()
        .iter()
        .map(|t| t.contiguous().as_slice().unwrap().to_vec())
        .collect();
    assert_eq!(before, after);
}
