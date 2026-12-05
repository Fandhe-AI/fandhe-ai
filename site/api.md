# API Reference

## サポート境界

`fandhe-ai` クレートが**唯一のサポートされる公開 API 面**です。
`fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal` は内部クレートであり、
これらを `fandhe-ai` を経由せず直接利用することはサポート対象外です。

`fandhe-ai-autodiff` の `Tape::new_with_ops` や各バックエンドの実装型は、Rust の
可視性としては `pub`（クレート単体のドキュメント上は到達可能）な箇所が
ありますが、サポート境界上は内部 API です。技術的に `pub` であることと、
利用者向けにサポートされる公開面であることは区別しています。

利用者が使うことを想定する入口は次の 4 つです。

- `fandhe_ai::tape()` / `fandhe_ai::tape_for(Device)`: composition root。
  `Device` 識別子を受け取り、対応するバックエンドへ結線した `Tape` を
  構築します（詳細は [Getting Started](/getting-started/)
  のバックエンド切替節）
- `fandhe_ai::compat::{array, Sequential}`: numpy/Keras 慣習の互換 API 層
- `fandhe_ai::optim`: `Sgd`／`AdamW`／`clip_grad_norm`／`LrScheduler`／
  `GradScaler`（AMP 損失スケーリング）等の optimizer 群の再エクスポート
- `fandhe_ai::DeviceParamStore` / `Tape::step_device_param_store`:
  学習ループのパラメータ更新をデバイス上に常駐させる経路

`fandhe-ai` は任意の `BackendOps` 実装を注入できる公開 API をあえて設けて
いません。そのため `Tape` は内部クレートの型をそのまま公開せず、`fandhe-ai`
側の newtype で包んでいます（次節）。メソッドの全一覧は rustdoc の
`fandhe_ai::Tape` を正とし、このサイトには載せません。

## 2 つの Tape の使い分け

`Tape` という名前の型は 2 つあります。docs.rs 上でも同名の 2 型が並んで
見えますが、利用者が使うのは常に `fandhe_ai::Tape` です。

| | `fandhe_ai::Tape` | `fandhe_ai_autodiff::Tape` |
|---|---|---|
| 所属 | `fandhe-ai`（公開クレート） | `fandhe-ai-autodiff`（内部クレート） |
| サポート | 対象 | 対象外 |
| 構築方法 | `fandhe_ai::tape()` / `fandhe_ai::tape_for(Device)` だけ | `Tape::new`・`Tape::new_with_ops`（任意の `BackendOps` を注入できる） |
| 受け取る API | `Sequential::forward`／`bind`、`DeviceParamStore` 系 | 内部クレート同士の呼び出し |

`fandhe_ai::Tape` は内部の `Tape` を包んだ newtype です。任意の `BackendOps`
を注入できる経路を公開面に出さない方針（REQ-12）のため、構築口を
`tape()`／`tape_for` に絞っています。

- やること: `use fandhe_ai::Tape`、または `fandhe_ai::tape()` の戻り値を
  そのまま使う
- やらないこと: `fandhe_ai_autodiff::Tape` を `use` して `Sequential` へ渡す
  （型が合わず、`mismatched types` のコンパイルエラーになる）。エラーになったら
  `fandhe_ai::tape()` で作り直す

`fandhe_ai::Tape` の主なメソッドは用途別に次のとおりです（個別の一覧は
rustdoc を参照）。

- 値の生成: `var`／`var_from`／`var_no_grad`
- 逆伝播: `backward`／`backward_accumulate`／`backward_create_graph` など
- 再利用: `reset`／`leaf_count`／`leaf`（学習ループ・reuse GEMM。#1048）
- デバイス常駐: `upload_resident`／`step_device_param_store*`／
  `backward_device_param_store` など
- そのほか: `device`／`transfer` など

## ページ一覧

- [compat API](/api/compat/): `compat::array`・
  `compat::Sequential` の要点
- [guardrail / self-repair CLI](/api/cli/): ガードレール
  判定・自己修復ループの CLI コマンド要点
