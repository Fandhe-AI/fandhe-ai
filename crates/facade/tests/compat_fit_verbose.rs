//! `FitConfig::verbose`／`Verbosity` の結合テスト（イシュー #4408・承認 #4401。
//! `docs/compat-permute-mean-pool-fit-verbose-decision.md` §12）。
//! 公開 API は `fandhe_ai` 経由でのみ使い、`bench_harness` は決定的なテストデータ生成にだけ使う。
//! 固定するのは「進捗表示の ON／OFF で `History`・パラメータが bit 一致する」「既定は `Silent`」
//! 「`Silent` 指定は `FitConfig` を変えない」こと。表示内容の検証は crate 内テスト
//! （`training/fit_verbose_tests.rs`。stderr は libtest に捕捉されないため）。
//! `shuffle(true)` は `manual_seed` をそろえて比較する（表示が RNG を消費しないことの確認）。
//! 実機非依存のため `#[ignore]` なし。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai::Tensor;
use fandhe_ai::compat::{
    Callback, FitConfig, FunctionalBuilder, History, Loss, Metrics, Optimizer, Sequential,
    Verbosity,
};
use fandhe_ai::optim::SgdConfig;

const N: usize = 12;
const D_IN: usize = 4;
const D_OUT: usize = 3;

fn x_data(seed: u64, n: usize) -> Tensor<f32> {
    let mut rng = Xorshift64Star::new(seed);
    Tensor::new(rng.fill_vec(n * D_IN), &[n, D_IN]).unwrap()
}

fn labels(n: usize) -> Tensor<i32> {
    Tensor::new((0..n).map(|k| (k % D_OUT) as i32).collect(), &[n]).unwrap()
}

fn model() -> Sequential {
    let mut m = Sequential::new()
        .add_linear(D_IN, D_OUT, 0x1111_1111)
        .unwrap();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
        .unwrap();
    m
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn param_bits(m: &Sequential) -> Vec<Vec<u32>> {
    let mut keys: Vec<_> = m.state_dict().into_iter().collect();
    keys.sort_by(|a, b| a.0.cmp(&b.0));
    keys.iter().map(|(_, t)| bits(&t.host_slice())).collect()
}

fn assert_same_history(a: &History, b: &History) {
    assert_eq!(bits(&a.loss), bits(&b.loss));
    assert_eq!(bits(&a.lr), bits(&b.lr));
    assert_eq!(bits(&a.val_loss), bits(&b.val_loss));
    assert_eq!(a.val_metrics.len(), b.val_metrics.len());
}

#[test]
fn verbosity_default_is_silent_and_silent_keeps_config() {
    assert_eq!(Verbosity::default(), Verbosity::Silent);
    assert_eq!(
        FitConfig::default().verbose(Verbosity::Silent),
        FitConfig::default()
    );
    assert_ne!(
        FitConfig::default().verbose(Verbosity::Epoch),
        FitConfig::default()
    );
}

#[test]
fn sequential_fit_is_bit_identical_with_and_without_verbose() {
    let (x, y) = (x_data(1, N), labels(N));
    let mut off = model();
    let mut on = model();
    let h_off = off.fit(&x, &y, FitConfig::new(3, 4)).unwrap();
    let h_on = on
        .fit(&x, &y, FitConfig::new(3, 4).verbose(Verbosity::Epoch))
        .unwrap();
    assert_same_history(&h_off, &h_on);
    assert_eq!(param_bits(&off), param_bits(&on));
}

#[test]
fn fit_with_metrics_and_validation_is_bit_identical_with_verbose() {
    let (x, y) = (x_data(2, N), labels(N));
    let (xv, yv) = (x_data(3, 6), labels(6));
    let run = |v: Verbosity| {
        let mut m = model();
        let mut cbs: [Callback; 0] = [];
        let h = m
            .fit_with_metrics(
                &x,
                &y,
                FitConfig::new(2, 4).verbose(v),
                Some((&xv, &yv)),
                &mut cbs,
                &[Metrics::Accuracy],
            )
            .unwrap();
        (h, param_bits(&m))
    };
    let (h_off, p_off) = run(Verbosity::Silent);
    let (h_on, p_on) = run(Verbosity::Epoch);
    assert_same_history(&h_off, &h_on);
    assert_eq!(p_off, p_on);
}

#[test]
fn shuffle_fit_consumes_the_same_rng_with_and_without_verbose() {
    let (x, y) = (x_data(4, N), labels(N));
    let run = |v: Verbosity| {
        fandhe_ai::manual_seed(42);
        let mut m = model();
        m.fit(&x, &y, FitConfig::new(3, 4).shuffle(true).verbose(v))
            .unwrap()
    };
    let a = run(Verbosity::Silent);
    let b = run(Verbosity::Epoch);
    assert_same_history(&a, &b);
}

#[test]
fn functional_fit_is_bit_identical_with_and_without_verbose() {
    let (x, y) = (x_data(5, N), labels(N));
    let run = |v: Verbosity| {
        let mut b = FunctionalBuilder::new();
        let i = b.input().unwrap();
        let block = Sequential::new()
            .add_linear(D_IN, D_OUT, 0x2222_2222)
            .unwrap();
        let o = b.apply(block, i).unwrap();
        let mut fm = b.build(&[i], &[o]).unwrap();
        fm.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
            .unwrap();
        fm.fit(&[&x], &[&y], FitConfig::new(2, 4).verbose(v))
            .unwrap()
    };
    let a = run(Verbosity::Silent);
    let b = run(Verbosity::Epoch);
    assert_same_history(&a, &b);
}
