# fandhe-ai-tensor-core

[fandhe-ai](https://github.com/Fandhe-AI/fandhe-ai) のテンソル型・
演算グラフ／カーネル融合機構を担う完全自作コアの内部クレートです。

**このクレートへの直接依存・直接利用はサポート対象外です。** 唯一のサポート
される公開 API 面は
[`fandhe-ai`](https://crates.io/crates/fandhe-ai)
（composition root・compat 公開面）であり、本クレートはその内部実装として
crates.io にも公開されています（依存解決のため）。

## 利用方法

```toml
[dependencies]
fandhe-ai = "0.16.0"
```

開発版（main）を試す場合は、submodule なしで clone して path 依存で参照します。

```bash
git clone https://github.com/Fandhe-AI/fandhe-ai.git   # --recurse-submodules は付けない
```

```toml
[dependencies]
fandhe-ai = { path = "<clone 先>/crates/facade" }
```

git 依存は非公開 submodule（`docs/spec`）の取得で失敗するため使えません。
詳細は [`fandhe-ai` の README](https://github.com/Fandhe-AI/fandhe-ai/blob/main/README.md#インストール) を参照してください。

インストール・最小コード例は
[`fandhe-ai` の README](https://github.com/Fandhe-AI/fandhe-ai/blob/main/README.md#最小コード例)
を参照してください。

## ドキュメント・リポジトリ

利用者向けドキュメントサイト（GitHub Pages）: https://fandhe-ai.github.io/fandhe-ai/（Getting Started / Guides / Examples / API Reference）。API リファレンスは https://docs.rs/fandhe-ai

- ソース: <https://github.com/Fandhe-AI/fandhe-ai/tree/main/crates/tensor-core>
- サポート境界の詳細: [`docs/compat-api-scope.md`](https://github.com/Fandhe-AI/fandhe-ai/blob/main/docs/compat-api-scope.md)

## ライセンス

MIT または Apache License 2.0（デュアルライセンス）。
[LICENSE-MIT](https://github.com/Fandhe-AI/fandhe-ai/blob/main/LICENSE-MIT) ／
[LICENSE-APACHE](https://github.com/Fandhe-AI/fandhe-ai/blob/main/LICENSE-APACHE)
