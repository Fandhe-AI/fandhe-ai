//! `FitConfig::verbose(Verbosity::Epoch)` の epoch ごとの進捗 1 行の整形・出力
//! （イシュー #4408・親 #4399。承認: #4401 コメント
//! <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>。
//! `docs/compat-permute-mean-pool-fit-verbose-decision.md` §12・§13）。
//!
//! 役割は「行の組み立て（純関数）」「stderr へ行単位で書く writer」「書き込み
//! エラーを捨てる出力補助」に限る。`training.rs`（`Sequential` の fit 6 入口が
//! 共有する `run_fit`）と `functional/train.rs`（`FunctionalModel::fit`）から
//! 呼ばれ、公開面には何も出さない（全て `pub(super)`）。列の集合と順序は
//! `training.rs` の `run_fit` が `logger_io::columns` で、値の取り出しは同じく
//! `logger_io::collect_values` で求めて渡す（本ファイルは `logger_io` を呼ばない。
//! `CsvLogger` と同じ列・同じ `f32::to_string()` 表記）。
//!
//! # ロックの契約
//!
//! 学習全体で stderr のロックを持ち続けない。1 行ごとに `String` へ組み立て、
//! `stderr().lock()` を 1 回取って `write_all` で書き切り、すぐ解放する
//! （`LambdaCallback` が別スレッドから stderr に書いてその終了を待つ構成での
//! デッドロックと、行の途中への他スレッド出力の混入を避けるため）。
//! `eprintln!`／`writeln!` は使わない（前者は書き込み失敗で panic する）。
//!
//! # セキュリティ上の前提
//!
//! 出力は固定 ASCII のラベルと数値のみで、利用者由来の文字列（モデル名・パス・
//! エラーメッセージ）は含めない。書き込みエラーは無視し `fit` を失敗させない。

use std::io::{self, Write};
use std::time::Duration;

/// 進捗 1 行（末尾の改行を含む）を組み立てる純関数。
///
/// `Epoch {k}/{epochs} - {elapsed:.3}s - {col}: {v}...`。`cols` と `values` の長さが
/// 異なる場合は短い方に揃える（panic しない）。`epoch_local` は 0 始まり。
pub(super) fn format_epoch_line(
    epoch_local: usize,
    epochs: usize,
    elapsed: Duration,
    cols: &[&str],
    values: &[f32],
) -> String {
    let mut s = format!(
        "Epoch {}/{} - {:.3}s",
        epoch_local.saturating_add(1),
        epochs,
        elapsed.as_secs_f64()
    );
    for (c, v) in cols.iter().zip(values.iter()) {
        s.push_str(" - ");
        s.push_str(c);
        s.push_str(": ");
        s.push_str(&v.to_string());
    }
    s.push('\n');
    s
}

/// 行ごとに stderr のロックを取り、解放する writer。
///
/// `write_all` を上書きして 1 回のロックで書き切る（既定の `write_all` は `write`
/// を繰り返し呼び、そのたびにロックを取り直すため行の途中に他スレッドの出力が
/// 挟まりうる）。ロック済みハンドルは保持しない。
pub(super) struct StderrLineWriter;

impl Write for StderrLineWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        io::stderr().lock().write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        io::stderr().lock().write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stderr().lock().flush()
    }
}

/// 1 行を出す。書き込みエラー（EPIPE・閉じた stderr 等）は無視する
/// （承認形。進捗表示の失敗で学習結果を失わないため）。
pub(super) fn emit_epoch_line(out: &mut dyn Write, line: &str) {
    let _ = out.write_all(line.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_basic_line() {
        let s = format_epoch_line(
            0,
            3,
            Duration::from_millis(1234),
            &["loss", "lr"],
            &[0.5, 0.1],
        );
        assert_eq!(s, "Epoch 1/3 - 1.234s - loss: 0.5 - lr: 0.1\n");
    }

    #[test]
    fn formats_validation_columns_in_given_order() {
        let s = format_epoch_line(
            2,
            3,
            Duration::ZERO,
            &["loss", "lr", "val_loss", "val_accuracy", "val_f1"],
            &[1.0, 0.5, 2.0, 0.25, 0.75],
        );
        assert_eq!(
            s,
            "Epoch 3/3 - 0.000s - loss: 1 - lr: 0.5 - val_loss: 2 - val_accuracy: 0.25 - val_f1: 0.75\n"
        );
    }

    #[test]
    fn non_finite_values_use_fixed_tokens_and_stay_ascii() {
        let s = format_epoch_line(
            0,
            1,
            Duration::ZERO,
            &["loss", "lr", "val_loss"],
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        );
        assert_eq!(
            s,
            "Epoch 1/1 - 0.000s - loss: NaN - lr: inf - val_loss: -inf\n"
        );
        assert!(s.is_ascii());
    }

    #[test]
    fn mismatched_lengths_do_not_panic() {
        let s = format_epoch_line(0, 1, Duration::ZERO, &["loss", "lr"], &[1.0]);
        assert_eq!(s, "Epoch 1/1 - 0.000s - loss: 1\n");
    }

    #[test]
    fn emit_ignores_write_errors() {
        struct Failing;
        impl Write for Failing {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("closed"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        emit_epoch_line(&mut Failing, "x\n");
    }

    #[test]
    fn stderr_writer_handles_empty_buffer() {
        let mut w = StderrLineWriter;
        w.write_all(b"").unwrap();
        assert_eq!(w.write(b"").unwrap(), 0);
    }
}
