//! `Sequential::fit_on` の `validation_split` 解除（イシュー #4420・段階 1 の末尾）の統合テスト。
//! 正は `docs/compat-gpu-fit-entry-decision.md` §6・§9・§10・§17。公開 API のみを使う。
//!
//! - CI で実行: `Device::Cpu` で split 付きの `fit_on` が受理される正のテスト
//! - `#[ignore]`: CUDA・Metal 実機で CPU の `fit`（同じ `validation_split`）と `loss`・`val_loss` を
//!   REQ-2 統一複合判定（`composite_close_f32`）で比べる。2 epoch の短い学習に限る。
//!   実機 parity の実測は #4392 へ申し送り（本ファイルでは未実測）。tolerance・判定式は変えない。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai::compat::{FitConfig, History, Loss, Optimizer, Sequential};
use fandhe_ai::optim::SgdConfig;
use fandhe_ai::{Device, Tensor};
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

const N: usize = 16;
const SEED: u64 = 0x4420;

fn data(seed: u64, cols: usize) -> Tensor<f32> {
    let mut rng = Xorshift64Star::new(seed);
    Tensor::new(rng.fill_vec(N * cols), &[N, cols]).expect("fixture")
}

fn model(sigmoid: bool) -> Sequential {
    let m = Sequential::new()
        .add_linear(4, 8, 0x11)
        .expect("l1")
        .add_relu()
        .add_linear(8, 2, 0x22)
        .expect("l2");
    let mut m = if sigmoid { m.add_sigmoid() } else { m };
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .expect("compile");
    m
}

fn cfg() -> FitConfig {
    FitConfig::new(2, 4).shuffle(false).validation_split(0.25)
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| composite_close_f32(*p, *q))
}

fn assert_matches_cpu(device: Device, sigmoid: bool) {
    let (x, y) = (data(SEED, 4), data(SEED + 1, 2));
    let h: History = model(sigmoid).fit(&x, &y, cfg()).expect("cpu fit");
    let d: History = model(sigmoid)
        .fit_on(device, &x, &y, cfg())
        .expect("fit_on（validation_split は拒否されない）");
    assert_eq!(h.val_loss.len(), 2);
    assert!(
        close(&h.val_loss, &d.val_loss),
        "{:?} / {:?}",
        h.val_loss,
        d.val_loss
    );
    assert!(close(&h.loss, &d.loss), "{:?} / {:?}", h.loss, d.loss);
}

#[test]
fn fit_on_cpu_accepts_validation_split() {
    let (x, y) = (data(SEED, 4), data(SEED + 1, 2));
    let h = model(false)
        .fit_on(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(2, 4).validation_split(0.25),
        )
        .expect("validation_split の初期拒否は解除済み");
    assert_eq!(h.val_loss.len(), 2);
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
fn cuda_fit_on_validation_split_matches_the_cpu_fit() {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    assert_matches_cpu(Device::Cuda(0), false);
    assert_matches_cpu(Device::Cuda(0), true);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn metal_fit_on_validation_split_matches_the_cpu_fit() {
    // Metal は Sigmoid・Tanh・GELU を E1 で拒否するため ReLU だけの MLP。
    assert_matches_cpu(Device::Metal, false);
}
