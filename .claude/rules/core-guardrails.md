# 中核の禁止事項・承認条件（常時ロード）

`deps-policy.md`（依存）と `coding-rust.md`（Rust コード）は、該当ファイルを触るときだけ読み込まれる。依存の追加や方針変更の相談のように、それらのファイルを開かない場面でも守る禁止事項・承認条件を、2 ファイルから節ごと原文のまま移した。本文中の「本節」「上記」は元のファイル内の位置を指していた。

<!-- 移動元: deps-policy.md -->

## 依存禁止リスト（CI で機械検査。TASK-1.2）

- `burn` 系一式（`burn`・`burn-core`・`burn-store`・`burn-onnx`・`burn-import` 等）
- `cubecl`・`candle`・`tch`・`ndarray`

<!-- 移動元: deps-policy.md -->

## バージョン固定

- 許容依存は `Cargo.toml` で **`=x.y.z` 完全固定**とし、`Cargo.lock` をコミットする
- 依存の追加・更新は `docs/license-matrix.md` の更新とセットで行い、**AI 自律メンテナンスの自動適用対象外（人間承認必須）**とする（REQ-5）

<!-- 移動元: deps-policy.md -->

## ライセンス要件

- 適合基準は MIT OR Apache-2.0 系（`objc2-metal` は Zlib OR Apache-2.0 OR MIT の三重ライセンス）
- MPL-2.0 等コピーレフトの推移的混入は、feature 除外による回避を**推定で記述せず**、有効化しうる feature 組合せごとの `cargo tree` 実測で個別に適合確認する（旧 issue #2 の教訓）
- 新規追加時は境界の判断軸 a〜e（`docs/spec/01-brainstorm.md`）に基づく判断理由を記録する

<!-- 移動元: coding-rust.md -->

## 基盤方針（REQ-1 v2、変更禁止）

- **完全自作コア**（テンソル・autodiff・演算グラフ／カーネル融合機構・計算カーネル・バックエンド抽象層）とする。Burn 等の既存 ML フレームワークへの統合は行わない
- 依存は許容依存 12 区分のみ（本体 workspace の直接依存は第 1〜8・第 10〜12 区分の 11 区分、第 9 区分はベンチ比較対象の独立ハーネス限定。詳細は [deps-policy.md](./deps-policy.md)）。禁止リスト（`burn` 系一式・`cubecl`・`candle`・`tch`・`ndarray`）は CI で機械検査する（TASK-1.2）
- 互換 API 層（`compat::array`／`compat::Sequential` 相当）は自作コアの上の薄いラッパーに徹する（REQ-9）
