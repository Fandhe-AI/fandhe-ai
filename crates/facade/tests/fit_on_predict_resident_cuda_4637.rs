//! `fit_on` で学習した MLP を GPU で推論する公開経路（`tape_for` →
//! `Sequential::init_device_param_store` → `Sequential::predict_resident`）の検証
//! （イシュー #4637。手順の正は `site/guides/gpu-training.md`「学習後の推論」節）。
//!
//! - 実機テスト: `fit_on(Device::Cuda(0), ..)` 後の store 構築と `predict_resident` の出力を、
//!   同じモデルの CPU `predict` と REQ-2 統一複合判定（`fandhe_ai_backend_cpu::assert_parity` へ
//!   委譲。許容誤差は緩めない）で突合する。CUDA 実機必須のため `#[ignore]` で分離する
//!   （`.claude/rules/ci.md`「実機依存」節）。
//! - 負のテスト: CNN は store の構築が拒否される（公開の GPU 推論経路がない）ことを
//!   CPU だけで確認する。ガイドの「CNN の推論は CPU」という記述の根拠で、通常 CI で動く。
//!
//! ```sh
//! cargo test -p fandhe-ai --release --test fit_on_predict_resident_cuda_4637 -- --ignored --nocapture
//! ```

use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
use fandhe_ai::{Device, SgdConfig, Tensor};

fn dense_vec(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous 直後は as_slice が Some")
        .to_vec()
}

/// ガイドの手順（`fit_on` → `tape_for` → `init_device_param_store` → `predict_resident`）を
/// 指定デバイスで通し、CPU `predict` と REQ-2 判定で突合する共通本体。
fn run_fit_on_then_predict_resident(device: Device) {
    let mut model = Sequential::new()
        .add_linear(8, 16, 0x4637)
        .unwrap()
        .add_relu()
        .add_linear(16, 3, 0x4638)
        .unwrap();
    model
        .compile(Optimizer::Sgd(SgdConfig::new(1e-2)), Loss::Mse)
        .unwrap();

    let n = 32usize;
    let xs: Vec<f32> = (0..n * 8)
        .map(|i| ((i * 37 % 101) as f32) / 101.0 - 0.5)
        .collect();
    let ys: Vec<f32> = (0..n * 3).map(|i| ((i * 13 % 29) as f32) / 29.0).collect();
    let x = Tensor::new(xs, &[n, 8]).unwrap();
    let y = Tensor::new(ys, &[n, 3]).unwrap();

    model.fit_on(device, &x, &y, FitConfig::new(3, 8)).unwrap();

    // ガイドの手順どおり: 学習後の重み（ホストへ書き戻し済み）を GPU の store へ載せて推論する。
    let tape = fandhe_ai::tape_for(device).expect("デバイスが必要");
    let store = model.init_device_param_store(&tape).unwrap();
    let gpu = model.predict_resident(&store, &x).unwrap();
    let gpu_again = model.predict_resident(&store, &x).unwrap();
    assert_eq!(
        dense_vec(&gpu)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        dense_vec(&gpu_again)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "store 再利用の 2 回目が 1 回目と一致しない"
    );

    let cpu = model.predict(&x).unwrap();
    assert_eq!(gpu.shape(), cpu.shape());
    fandhe_ai_backend_cpu::assert_parity(
        "fit_on 後の predict_resident vs CPU predict",
        &dense_vec(&gpu),
        &dense_vec(&cpu),
    );
}

#[test]
#[ignore = "CUDA 実機必須"]
fn fit_on_cuda_then_predict_resident_matches_cpu_predict() {
    run_fit_on_then_predict_resident(Device::Cuda(0));
}

/// 同じ手順を CPU で通す（CUDA 非搭載の通常 CI でも手順そのものの退行を検出する）。
#[test]
fn fit_on_cpu_then_predict_resident_matches_cpu_predict() {
    run_fit_on_then_predict_resident(Device::Cpu);
}

#[test]
fn init_device_param_store_rejects_cnn_so_no_public_gpu_inference_path() {
    let model = Sequential::new()
        .add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 0x4639)
        .unwrap()
        .add_relu()
        .add_flatten(1, 3)
        .add_linear(2 * 2 * 2, 3, 0x463a)
        .unwrap();
    let tape = fandhe_ai::tape_for(Device::Cpu).unwrap();
    // Conv を含むモデルは store の構築自体が拒否される（predict_resident も同じガード）。
    assert!(model.init_device_param_store(&tape).is_err());
}
