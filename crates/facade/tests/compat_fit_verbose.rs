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
    for (ma, mb) in a.val_metrics.iter().zip(&b.val_metrics) {
        assert_eq!(ma.num_classes, mb.num_classes);
        let opt = |v: Option<f32>| v.map(f32::to_bits);
        assert_eq!(opt(ma.accuracy), opt(mb.accuracy));
        assert_eq!(opt(ma.precision), opt(mb.precision));
        assert_eq!(opt(ma.recall), opt(mb.recall));
        assert_eq!(opt(ma.f1), opt(mb.f1));
        assert_eq!(ma.confusion_matrix, mb.confusion_matrix);
    }
    assert_eq!(a.stopped_epoch, b.stopped_epoch);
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
                &[
                    Metrics::Accuracy,
                    Metrics::Precision,
                    Metrics::Recall,
                    Metrics::F1,
                    Metrics::ConfusionMatrix,
                ],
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
        let h = m
            .fit(&x, &y, FitConfig::new(3, 4).shuffle(true).verbose(v))
            .unwrap();
        // fit 直後の公開乱数の値。進捗表示が RNG を余分に消費すればここがずれる。
        let next = fandhe_ai::rand(&[4]).unwrap();
        (h, bits(&next.host_slice()))
    };
    let (a, ra) = run(Verbosity::Silent);
    let (b, rb) = run(Verbosity::Epoch);
    assert_same_history(&a, &b);
    assert_eq!(ra, rb);
}

/// `FunctionalModel` を組んで `fit` し、`History` と学習後 `state_dict`（キー順ソート済みの
/// キーとビット列）を返す。
fn run_functional(
    x: &Tensor<f32>,
    y: &Tensor<i32>,
    v: Verbosity,
) -> (History, Vec<(String, Vec<u32>)>) {
    let mut b = FunctionalBuilder::new();
    let i = b.input().unwrap();
    let block = Sequential::new()
        .add_linear(D_IN, D_OUT, 0x2222_2222)
        .unwrap();
    let o = b.apply(block, i).unwrap();
    let mut fm = b.build(&[i], &[o]).unwrap();
    fm.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
        .unwrap();
    let h = fm.fit(&[x], &[y], FitConfig::new(2, 4).verbose(v)).unwrap();
    let mut sd: Vec<_> = fm
        .state_dict()
        .unwrap()
        .into_iter()
        .map(|(k, t)| (k, bits(&t.host_slice())))
        .collect();
    sd.sort_by(|a, b| a.0.cmp(&b.0));
    (h, sd)
}

#[test]
fn functional_fit_is_bit_identical_with_and_without_verbose() {
    let (x, y) = (x_data(5, N), labels(N));
    let (a, sa) = run_functional(&x, &y, Verbosity::Silent);
    let (b, sb) = run_functional(&x, &y, Verbosity::Epoch);
    assert_same_history(&a, &b);
    assert!(!sa.is_empty());
    assert_eq!(sa, sb);
}

/// 子プロセス側の本体。環境変数 `FIT_VERBOSE_CHILD` が無いとき（通常の実行）は何もしない。
#[test]
fn child_runs_public_fit() {
    let level = match std::env::var("FIT_VERBOSE_CHILD").as_deref() {
        Ok("epoch") => Verbosity::Epoch,
        Ok("silent") => Verbosity::Silent,
        _ => return,
    };
    let (x, y) = (x_data(1, N), labels(N));
    model()
        .fit(&x, &y, FitConfig::new(2, 4).verbose(level))
        .unwrap();
}

/// 子プロセス側の本体（公開 `FunctionalModel::fit`）。`child_runs_public_fit` と同じ契約。
#[test]
fn child_runs_functional_fit() {
    let level = match std::env::var("FIT_VERBOSE_CHILD").as_deref() {
        Ok("epoch") => Verbosity::Epoch,
        Ok("silent") => Verbosity::Silent,
        _ => return,
    };
    let (x, y) = (x_data(1, N), labels(N));
    let _ = run_functional(&x, &y, level);
}

/// 公開 `fit` を子プロセスで実行し、stdout と stderr を分けて捕捉する
/// （libtest は stderr を捕捉しないため、プロセス境界で検証する）。
fn run_child(test: &str, level: &str) -> (String, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env("FIT_VERBOSE_CHILD", level)
        .output()
        .unwrap();
    assert!(out.status.success());
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn epoch_progress_goes_to_stderr_only_and_silent_prints_nothing() {
    for test in ["child_runs_public_fit", "child_runs_functional_fit"] {
        let (out, err) = run_child(test, "epoch");
        // stderr は順番どおりの進捗ちょうど 2 行で、各行に loss と lr が同居する。
        let lines: Vec<&str> = err.lines().collect();
        assert_eq!(lines.len(), 2, "{test} stderr: {err}");
        for (k, line) in lines.iter().enumerate() {
            assert!(
                line.starts_with(&format!("Epoch {}/2 - ", k + 1)),
                "{test} line {k}: {line}"
            );
            assert!(
                line.contains("loss:") && line.contains("lr:"),
                "{test} line {k}: {line}"
            );
        }
        assert!(!out.contains("Epoch"), "{test} stdout: {out}");
        let (out, err) = run_child(test, "silent");
        assert!(err.is_empty(), "{test} silent stderr: {err}");
        assert!(!out.contains("Epoch"), "{test} silent stdout: {out}");
    }
}
