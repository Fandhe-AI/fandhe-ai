//! `FitConfig::default()` と `epochs`／`batch_size` ビルダーの結合テスト
//! （イシュー #4352・承認 #4350。`docs/facade-handson-usability-decision.md` §4）。
//! 検証対象の公開 API は `fandhe_ai` 経由でのみ利用し、`bench_harness` はテストデータ生成
//! （決定的乱数）にだけ使う。承認された書き方（ビルダーの連鎖）が
//! `Sequential::fit` へ渡せて `FitConfig::new` と同じ結果になることを固定する。
//! 決定的シードで駆動し、`shuffle` 既定 `false` のためグローバル RNG は消費しない。
//! 実機非依存のため `#[ignore]` なし。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai::Tensor;
use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
use fandhe_ai::optim::SgdConfig;

const N: usize = 16;
const D_IN: usize = 4;
const D_OUT: usize = 2;

fn data() -> (Tensor<f32>, Tensor<f32>) {
    let mut rng = Xorshift64Star::new(0xC0FFEE);
    let x = rng.fill_vec(N * D_IN);
    let y = rng.fill_vec(N * D_OUT);
    (
        Tensor::new(x, &[N, D_IN]).unwrap(),
        Tensor::new(y, &[N, D_OUT]).unwrap(),
    )
}

fn model() -> Sequential {
    let mut m = Sequential::new()
        .add_linear(D_IN, D_OUT, 0x1111_1111)
        .unwrap();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    m
}

#[test]
fn builder_chain_matches_new() {
    let (x, y) = data();
    let h1 = model()
        .fit(&x, &y, FitConfig::default().epochs(2).batch_size(4))
        .unwrap();
    let h2 = model().fit(&x, &y, FitConfig::new(2, 4)).unwrap();
    assert_eq!(h1.loss.len(), 2);
    assert_eq!(h1.loss, h2.loss);
}

#[test]
fn default_can_be_passed_to_fit_directly() {
    let (x, y) = data();
    let h1 = model().fit(&x, &y, FitConfig::default()).unwrap();
    let h2 = model().fit(&x, &y, FitConfig::new(1, 32)).unwrap();
    assert_eq!(h1.loss.len(), 1);
    assert_eq!(h1.loss, h2.loss);
}
