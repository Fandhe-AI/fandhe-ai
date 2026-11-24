//! facade 統合テスト共有の数値判定ヘルパー（`mod common` 経由では取り込まない）。
//!
//! REQ-2 統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）を、閾値を再定義せず
//! `tensor-core::tolerance::composite_close_f32`（単一定義・f64 計算）へ委譲して公開する。
//! 利用側テストは `#[path = "common/tolerance.rs"] mod tolerance;` で取り込み、
//! tensor-core を直接参照せず公開 API 縛りのファイルでも使えるようにする
//! （`mod.rs` に足すと使わない binary で `dead_code` になるため別ファイルにしている）。

/// REQ-2 統一複合判定。
pub fn close(a: f32, b: f32) -> bool {
    fandhe_ai_tensor_core::tolerance::composite_close_f32(a, b)
}
