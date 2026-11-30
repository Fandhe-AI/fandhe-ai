//! `Sequential::fit_on` 系の GPU 固有の静的事前検査（E1）が見つけた「未対応」を、1 つの
//! `BackendError::Unsupported` にまとめる収集器と報告文の整形（イシュー #4639）。
//!
//! # 役割
//! - 呼び出し元は `fit_on_precheck.rs`（層判定）と `training.rs` の `fit_on_static_check`
//!   （損失・optimizer・組合せ）。各検査は最初の 1 件で打ち切らず、`Unsupported` を
//!   [`FitOnFindings`] へ集め、最後に [`FitOnFindings::finish`] が 1 つの報告文にする。
//! - 報告文のヘッダは利用者向けの対応表（`site/guides/gpu-training.md` の「対応範囲」節）を指す。
//!   設計記録（`docs/compat-gpu-fit-entry-decision.md`）の節番号は利用者向けの文字列に出さない。
//! - 拒否する構成の集合・エラーの型は変えない。変えるのは「最初の 1 件だけ返す」から
//!   「静的に分かる分を全部返す」への見せ方だけである。
//! - `Unsupported` 以外のエラー（`DeviceUnavailable`・`InvalidArgument` 等）は、先に
//!   `Unsupported` が集まっていなければそのまま呼び出し元へ返す（従来どおり、先に当たった
//!   検査のエラーが出る）。集まっていれば報告を優先する。
//!
//! メッセージは静的な文字列・層の添字・列挙型の Debug だけで組む（利用者入力の文字列は
//! 埋め込まない）。列挙は [`MAX_LISTED`] 件までで、残りは「ほか N 件」にする
//! （層数の多いモデルでメッセージが肥大しない）。

use fandhe_ai_tensor_core::BackendError;

/// 報告文のヘッダが案内する対応表の場所（`site/guides/gpu-training.md` の見出し「対応範囲」）。
/// ファイル名と見出しはテストで実在を固定する（変えたときにメッセージが宙に浮かない）。
pub(in crate::compat) const SUPPORT_TABLE_PATH: &str = "site/guides/gpu-training.md";
/// 対応表の節名。
pub(in crate::compat) const SUPPORT_TABLE_SECTION: &str = "対応範囲";
/// 公開サイト上の同じページ。
pub(in crate::compat) const SUPPORT_TABLE_URL: &str =
    "https://fandhe-ai.github.io/fandhe-ai/guides/gpu-training/";

/// 報告文に列挙する件数の上限。超えた分は「ほか N 件」にまとめる。
pub(in crate::compat) const MAX_LISTED: usize = 20;

/// 静的な未対応の収集器。重複する理由文は 1 回だけ残す。
#[derive(Debug, Default)]
pub(in crate::compat) struct FitOnFindings {
    items: Vec<String>,
    /// 層の構造規則（活性化の位置・Flatten の配置等）を評価できなかったか。
    structure_unchecked: bool,
}

impl FitOnFindings {
    pub(in crate::compat) fn new() -> Self {
        Self::default()
    }

    /// 1 件足す（同じ文字列は捨てる）。
    pub(in crate::compat) fn push(&mut self, msg: String) {
        if !self.items.contains(&msg) {
            self.items.push(msg);
        }
    }

    /// 構造の規則を評価できなかったことを記録する（報告文に「直すと追加で出ることがある」を付ける）。
    pub(in crate::compat) fn mark_structure_unchecked(&mut self) {
        self.structure_unchecked = true;
    }

    pub(in crate::compat) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 検査 1 つの結果を取り込む。`Unsupported` は集めて `Ok` を返す。それ以外の型は、
    /// まだ何も集まっていなければそのまま `Err` で返す（従来の優先順位）。集まっていれば捨てる。
    pub(in crate::compat) fn absorb(
        &mut self,
        r: Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        match r {
            Ok(()) => Ok(()),
            Err(BackendError::Unsupported(m)) => {
                self.push(m);
                Ok(())
            }
            Err(e) if self.items.is_empty() => Err(e),
            Err(_) => Ok(()),
        }
    }

    /// 0 件なら `Ok`、1 件以上なら 1 つの `Unsupported`。各理由文の先頭の `"{ctx}: "` は外し、
    /// ヘッダに 1 回だけ置く。
    pub(in crate::compat) fn finish(self, ctx: &str) -> Result<(), BackendError> {
        if self.items.is_empty() {
            return Ok(());
        }
        Err(BackendError::Unsupported(format_report(
            ctx,
            &self.items,
            self.structure_unchecked,
        )))
    }
}

fn format_report(ctx: &str, items: &[String], structure_unchecked: bool) -> String {
    let prefix = format!("{ctx}: ");
    let mut out = format!(
        "{ctx}: GPU の学習ループでは未対応の構成が {} 件ある（対応表: {SUPPORT_TABLE_PATH}\
         「{SUPPORT_TABLE_SECTION}」 / {SUPPORT_TABLE_URL}）",
        items.len()
    );
    for (n, item) in items.iter().take(MAX_LISTED).enumerate() {
        let body = item.strip_prefix(&prefix).unwrap_or(item);
        out.push_str(&format!("\n  {}. {body}", n + 1));
    }
    if items.len() > MAX_LISTED {
        out.push_str(&format!("\n  ほか {} 件", items.len() - MAX_LISTED));
    }
    if structure_unchecked {
        out.push_str("\n  （上の箇所を直すと、層の並びの規則で追加の未対応が出ることがある）");
    }
    out
}

#[cfg(test)]
#[path = "fit_on_report_tests_4639.rs"]
mod tests;
