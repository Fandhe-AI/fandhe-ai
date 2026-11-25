//! `FitConfig::verbose` の進捗表示（イシュー #4408）のクレート内テスト。
//!
//! 出力先を `Vec<u8>` へ差し替えられる私的入口
//! `Sequential::fit_with_callbacks_named_to`（`training.rs`）を直接呼び、
//! 行の内容・出す epoch・書き込みエラーの無視・ON／OFF での学習結果の bit 一致を固定する。
//! 公開 API だけを使う検査は `tests/compat_fit_verbose.rs`。
//! 所要時間は非決定的なため `\d+\.\d{3}s` の形だけを見る。

use super::*;
use crate::compat::callbacks::{EarlyStopping, LambdaCallback, Monitor};
use crate::optim::SgdConfig;
use std::io;

fn data(rows: usize, cols: usize, salt: f32) -> Tensor<f32> {
    let v = (0..rows * cols)
        .map(|k| ((k as f32) * 0.37 + salt).sin())
        .collect();
    Tensor::new(v, &[rows, cols]).expect("fixture")
}

fn labels(rows: usize) -> Tensor<i32> {
    Tensor::new((0..rows).map(|k| (k % 3) as i32).collect(), &[rows]).expect("fixture")
}

fn mse_model() -> Sequential {
    let mut m = Sequential::new().add_linear(4, 2, 7).expect("linear");
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .expect("compile");
    m
}

fn ce_model() -> Sequential {
    let mut m = Sequential::new().add_linear(4, 3, 9).expect("linear");
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
        .expect("compile");
    m
}

fn run_mse(
    m: &mut Sequential,
    config: FitConfig,
    callbacks: &mut [Callback],
    out: &mut dyn Write,
) -> Result<History, AutodiffError> {
    let x = data(8, 4, 0.1);
    let y = data(8, 2, 0.2);
    m.fit_with_callbacks_named_to(
        "fit_with_callbacks",
        &x,
        &y,
        config,
        &FitWeights::default(),
        None,
        callbacks,
        &[],
        None,
        None,
        out,
    )
}

/// 行頭 `Epoch {k}/{n} - ` と所要時間 `\d+\.\d{3}s - ` を検査し、残り（列部分）を返す。
fn strip_head(line: &str, k: usize, n: usize) -> &str {
    let head = format!("Epoch {k}/{n} - ");
    assert!(line.starts_with(&head), "{line}");
    let (secs, tail) = line[head.len()..].split_once("s - ").expect("elapsed");
    let (int, frac) = secs.split_once('.').expect("decimal");
    assert!(
        !int.is_empty() && int.chars().all(|c| c.is_ascii_digit()),
        "{line}"
    );
    assert!(
        frac.len() == 3 && frac.chars().all(|c| c.is_ascii_digit()),
        "{line}"
    );
    tail
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn epoch_prints_one_line_per_epoch_with_history_values() {
    let mut m = mse_model();
    let mut out: Vec<u8> = Vec::new();
    let h = run_mse(
        &mut m,
        FitConfig::new(3, 4).verbose(Verbosity::Epoch),
        &mut [],
        &mut out,
    )
    .expect("fit");
    let text = String::from_utf8(out).expect("utf8");
    assert!(text.is_ascii() && text.ends_with('\n'));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3);
    for (k, line) in lines.iter().enumerate() {
        let tail = strip_head(line, k + 1, 3);
        assert_eq!(tail, format!("loss: {} - lr: {}", h.loss[k], h.lr[k]));
    }
}

#[test]
fn silent_writes_nothing_and_matches_epoch_results_bit_for_bit() {
    let mut off = mse_model();
    let mut out_off: Vec<u8> = Vec::new();
    let h_off = run_mse(
        &mut off,
        FitConfig::new(3, 3).shuffle(false),
        &mut [],
        &mut out_off,
    )
    .expect("fit");
    assert!(out_off.is_empty());

    let mut on = mse_model();
    let mut out_on: Vec<u8> = Vec::new();
    let h_on = run_mse(
        &mut on,
        FitConfig::new(3, 3).verbose(Verbosity::Epoch),
        &mut [],
        &mut out_on,
    )
    .expect("fit");
    assert!(!out_on.is_empty());
    assert_eq!(bits(&h_on.loss), bits(&h_off.loss));
    assert_eq!(bits(&h_on.lr), bits(&h_off.lr));
}

#[test]
fn validation_and_metrics_columns_follow_logger_order() {
    let mut m = ce_model();
    let x = data(9, 4, 0.1);
    let y = labels(9);
    let xv = data(6, 4, 0.5);
    let yv = labels(6);
    let mut out: Vec<u8> = Vec::new();
    let h = m
        .fit_with_callbacks_named_to(
            "fit_with_metrics",
            &x,
            &y,
            FitConfig::new(2, 3).verbose(Verbosity::Epoch),
            &FitWeights::default(),
            Some((&xv, &yv)),
            &mut [],
            &[Metrics::F1, Metrics::Accuracy],
            None,
            None,
            &mut out,
        )
        .expect("fit");
    let text = String::from_utf8(out).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    for (k, line) in lines.iter().enumerate() {
        let tail = strip_head(line, k + 1, 2);
        let mm = &h.val_metrics[k];
        assert_eq!(
            tail,
            format!(
                "loss: {} - lr: {} - val_loss: {} - val_accuracy: {} - val_f1: {}",
                h.loss[k],
                h.lr[k],
                h.val_loss[k],
                mm.accuracy.expect("acc"),
                mm.f1.expect("f1")
            )
        );
    }
}

#[test]
fn early_stopped_epoch_still_prints_its_line() {
    let mut m = mse_model();
    let mut cbs = [Callback::EarlyStopping(
        EarlyStopping::new(1)
            .monitor(Monitor::Loss)
            .min_delta(1e9)
            .expect("delta"),
    )];
    let mut out: Vec<u8> = Vec::new();
    let h = run_mse(
        &mut m,
        FitConfig::new(5, 4).verbose(Verbosity::Epoch),
        &mut cbs,
        &mut out,
    )
    .expect("fit");
    assert_eq!(h.stopped_epoch, Some(1));
    let n = String::from_utf8(out).expect("utf8").lines().count();
    assert_eq!(n, 2, "停止した epoch の行も出る（stopped_epoch + 1 行）");
}

/// 進捗行の書き込みとコールバック呼び出しを同じイベント列へ記録する writer。
/// 決定記録 §12 の「進捗行はコールバックより先に出る」順序を検証するために使う。
struct EventWriter(std::rc::Rc<std::cell::RefCell<Vec<String>>>);

impl Write for EventWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let line = String::from_utf8_lossy(buf);
        let line = line.trim_end();
        if !line.is_empty() {
            self.0.borrow_mut().push(format!("write:{line}"));
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn callback_error_epoch_prints_before_callback_and_fit_returns_err() {
    let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    let ev_cb = events.clone();
    let mut m = mse_model();
    let mut cbs = [Callback::Lambda(LambdaCallback::on_epoch_end(
        move |e, _| {
            ev_cb.borrow_mut().push(format!("cb:{e}"));
            if e == 1 {
                Err(AutodiffError::InvalidArgument("stop".to_string()))
            } else {
                Ok(())
            }
        },
    ))];
    let mut out = EventWriter(events.clone());
    let r = run_mse(
        &mut m,
        FitConfig::new(4, 4).verbose(Verbosity::Epoch),
        &mut cbs,
        &mut out,
    );
    assert!(r.is_err());
    let ev = events.borrow();
    assert_eq!(ev.len(), 4, "{ev:?}");
    for (k, pair) in ev.chunks(2).enumerate() {
        assert!(
            pair[0].starts_with(&format!("write:Epoch {}/4 - ", k + 1)),
            "{ev:?}"
        );
        assert_eq!(pair[1], format!("cb:{k}"), "{ev:?}");
    }
}

#[test]
fn epoch_without_processed_samples_prints_nothing() {
    // drop_last で全バッチが落ちる（8 件・batch 100）と count == 0 の Err になり、行は出ない。
    let mut m = mse_model();
    let mut out: Vec<u8> = Vec::new();
    let r = run_mse(
        &mut m,
        FitConfig::new(2, 100)
            .drop_last(true)
            .verbose(Verbosity::Epoch),
        &mut [],
        &mut out,
    );
    assert!(r.is_err());
    assert!(out.is_empty());
}

#[test]
fn write_errors_are_ignored_and_results_are_unchanged() {
    struct Failing;
    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("closed"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("closed"))
        }
    }
    let mut a = mse_model();
    let h_fail = run_mse(
        &mut a,
        FitConfig::new(3, 4).verbose(Verbosity::Epoch),
        &mut [],
        &mut Failing,
    )
    .expect("書き込み失敗でも fit は Ok");
    let mut b = mse_model();
    let h_ok = run_mse(&mut b, FitConfig::new(3, 4), &mut [], &mut Vec::new()).expect("fit");
    assert_eq!(bits(&h_fail.loss), bits(&h_ok.loss));
}
