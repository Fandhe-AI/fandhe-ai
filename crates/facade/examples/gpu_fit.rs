//! `Sequential::fit_on_with_callbacks` で GPU 上の学習を行う example（イシュー #4398・親 #4396）。
//!
//! 実行: `cargo run -p fandhe-ai --example gpu_fit --release`（debug でも動く）。
//!
//! - デバイスは cfg で固定する。macOS は `Device::Metal`、それ以外は `Device::Cuda(0)`。
//!   コマンドライン引数・環境変数・ファイルは読まない。
//! - 使う GPU 学習の入口は `fit_on`／`fit_on_with_callbacks` だけ（決定記録
//!   `docs/compat-gpu-fit-entry-decision.md` §5）。検証データ・callbacks・metrics が要らなければ
//!   `fit_on(device, &x, &y, config)` で足りる。`DeviceParamStore` 等の低レベル入口は使わない。
//! - モデルは `Linear → ReLU → Linear`、損失は `CrossEntropy`、optimizer は `Adam`
//!   （同 §9 の段階 1 の範囲）。Sigmoid・Tanh・GELU は Metal の `device_fit_caps`
//!   （`resident_activations: false`）で `Unsupported` になるため、どのデバイスでも通る ReLU に限る。
//! - GPU がない環境（CUDA ドライバ不在・デバイス 0 個・範囲外 ordinal・Metal デバイス不在）では、
//!   `fit_on` 系が返す `AutodiffError::Backend(CudaUnavailable | DeviceUnavailable)`（同 §4 エラー表）
//!   だけを「GPU が使えない」と判定し、理由を stderr に出して終了コード 0 で終わる
//!   （GitHub ホステッド CI でも `cargo run --example` が成功する。`backend_switching` と同じ方針）。
//!   暗黙の CPU フォールバックはしない（同 §6）。`Unsupported` や実行時エラーは
//!   「GPU なし」に読み替えず、メッセージを出して終了コード 1 にする。
//! - データは乱数を使わない決定的な 2 クラス合成データ（格子点を `x0 + x1 > 1` で分ける）。
//! - 使うのは `fandhe_ai`（facade）の公開面と std だけ（公開パッケージに同梱されるため）。

use std::process::ExitCode;

use fandhe_ai::compat::{FitConfig, History, Loss, Metrics, Optimizer, Sequential};
use fandhe_ai::optim::AdamConfig;
use fandhe_ai::{AutodiffError, BackendError, Device, Tensor};

const EPOCHS: usize = 20;
const BATCH_SIZE: usize = 16;
const HIDDEN: usize = 16;
const LR: f32 = 0.05;

/// 学習に使うデバイス。`Device::Metal` は macOS 限定の cfg なので cfg で分ける。
fn default_device() -> Device {
    #[cfg(target_os = "macos")]
    {
        Device::Metal
    }
    #[cfg(not(target_os = "macos"))]
    {
        Device::Cuda(0)
    }
}

/// 実行結果。GPU 不在は異常ではなく「学習を省略した」結果として表す。
enum Outcome {
    Trained(History),
    DeviceUnavailable {
        device: Device,
        reason: BackendError,
    },
}

/// 「GPU が使えない」と判定してよい `BackendError`。`Unsupported` 等は含めない。
fn is_device_unavailable(e: &BackendError) -> bool {
    matches!(
        e,
        BackendError::CudaUnavailable(_) | BackendError::DeviceUnavailable(_)
    )
}

/// `n × n` の格子点（各軸 `offset + i / n`）と、`x0 + x1 > 1` で付けた 2 クラスのラベル。
fn grid_data(n: usize, offset: f32) -> Result<(Tensor<f32>, Tensor<i32>), AutodiffError> {
    let mut xs = Vec::with_capacity(n * n * 2);
    let mut ys = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let a = offset + i as f32 / n as f32;
            let b = offset + j as f32 / n as f32;
            xs.extend([a, b]);
            ys.push(i32::from(a + b > 1.0));
        }
    }
    Ok((Tensor::new(xs, &[n * n, 2])?, Tensor::new(ys, &[n * n])?))
}

fn build_model() -> Result<Sequential, AutodiffError> {
    let mut model = Sequential::new()
        .add_linear(2, HIDDEN, 1)?
        .add_relu()
        .add_linear(HIDDEN, 2, 2)?;
    model.compile(
        Optimizer::Adam(AdamConfig {
            lr: LR,
            ..AdamConfig::default()
        }),
        Loss::CrossEntropy,
    )?;
    Ok(model)
}

/// `device` で学習する。GPU 不在は `Outcome::DeviceUnavailable`、それ以外の失敗は `Err`。
fn run(device: Device) -> Result<Outcome, AutodiffError> {
    let (x, y) = grid_data(8, 0.0)?;
    let (x_val, y_val) = grid_data(6, 0.05)?;
    let mut model = build_model()?;
    let result = model.fit_on_with_callbacks(
        device,
        &x,
        &y,
        FitConfig::new(EPOCHS, BATCH_SIZE),
        Some((&x_val, &y_val)),
        &mut [],
        &[Metrics::Accuracy],
    );
    match result {
        Ok(history) => Ok(Outcome::Trained(history)),
        Err(AutodiffError::Backend(reason)) if is_device_unavailable(&reason) => {
            Ok(Outcome::DeviceUnavailable { device, reason })
        }
        Err(e) => Err(e),
    }
}

fn main() -> ExitCode {
    let device = default_device();
    match run(device) {
        Ok(Outcome::Trained(history)) => {
            for (epoch, loss) in history.loss.iter().enumerate() {
                let val_loss = history.val_loss.get(epoch).copied();
                let val_acc = history.val_metrics.get(epoch).and_then(|m| m.accuracy);
                println!(
                    "epoch {epoch}: loss={loss:.4} val_loss={val_loss:?} val_accuracy={val_acc:?}"
                );
            }
            ExitCode::SUCCESS
        }
        Ok(Outcome::DeviceUnavailable { device, reason }) => {
            eprintln!("{device:?} が使えないため GPU 学習を省略しました: {reason}");
            eprintln!(
                "GPU のある環境で実行してください（CPU で学習するなら `Sequential::fit` を使います）。"
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("学習に失敗しました: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicate_classifies_variants() {
        assert!(is_device_unavailable(&BackendError::CudaUnavailable(
            "x".into()
        )));
        assert!(is_device_unavailable(&BackendError::DeviceUnavailable(
            "x".into()
        )));
        assert!(!is_device_unavailable(&BackendError::Unsupported(
            "x".into()
        )));
        assert!(!is_device_unavailable(&BackendError::InvalidArgument(
            "x".into()
        )));
    }

    #[test]
    fn device_unavailable_is_reported_without_panic() {
        // Rocm(n >= 1) はハードウェアの有無に関係なく DeviceUnavailable になる。
        match run(Device::Rocm(1)) {
            Ok(Outcome::DeviceUnavailable { reason, .. }) => {
                assert!(matches!(reason, BackendError::DeviceUnavailable(_)));
                assert!(!reason.to_string().is_empty());
            }
            Ok(Outcome::Trained(_)) => panic!("Rocm(1) で学習が成功した"),
            Err(e) => panic!("GPU 不在が Err になった: {e}"),
        }
    }

    #[test]
    fn cpu_fit_on_trains() {
        let Ok(Outcome::Trained(h)) = run(Device::Cpu) else {
            panic!("Device::Cpu の fit_on が失敗した");
        };
        assert_eq!(h.loss.len(), EPOCHS);
        assert!(h.loss.iter().all(|l| l.is_finite()));
        assert!(h.loss[EPOCHS - 1] < h.loss[0]);
        assert_eq!(h.val_metrics.len(), EPOCHS);
    }

    #[test]
    fn default_device_matches_cfg() {
        // 実機を使わず、cfg ごとの既定デバイスの variant だけを確かめる。
        #[cfg(target_os = "macos")]
        assert!(matches!(default_device(), Device::Metal));
        #[cfg(not(target_os = "macos"))]
        assert!(matches!(default_device(), Device::Cuda(0)));
    }

    #[test]
    #[ignore = "実機 GPU（CUDA/Metal）で 20 epoch の学習を実行するため、実機依存テストとして分離する"]
    fn default_device_never_errors() {
        assert!(matches!(
            run(default_device()),
            Ok(Outcome::Trained(_) | Outcome::DeviceUnavailable { .. })
        ));
    }
}
