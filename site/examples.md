# Examples

`crates/facade/examples/` に実際にコンパイル・実行確認済みの example
として置いてあるコードを転記したページです。すべて CPU バックエンドで
完結するため、実機（CUDA/Metal）がない環境（GitHub ホステッド CI 含む）
でもそのまま `cargo run` できます（`mnist_mlp` の save/load の往復だけは
対応環境〈Linux x86_64／aarch64・macOS〉が必要です）。

## ページ一覧・実行コマンド

| ページ | 内容 | 実行コマンド |
|---|---|---|
| [学習ループ](/examples/training-loop/) | `compat::Sequential` + `fandhe_ai::optim::Sgd` の手書き学習ループ | `cargo run -p fandhe-ai --example training_loop` |
| [fit による MNIST 学習](/examples/mnist-fit/) | `compile`／`fit`／`evaluate`／`predict` と `save_model`／`load_model` の往復（合成データ既定・実 MNIST 対応） | `cargo run --release -p fandhe-ai --example mnist_mlp -- --save-dir './mnist_mlp_example_model'` |
| [推論](/examples/inference/) | `predict()` と 明示的な `Tape` 経由 `forward()` の 2 経路 | `cargo run -p fandhe-ai --example inference` |
| [GEMM ベンチ](/examples/gemm-bench/) | `Var::matmul` の 5 回計測中央値デモ | `cargo run --release -p fandhe-ai --example facade_gemm_bench` |

各ページのコードブロックは、対応する `crates/facade/examples/*.rs` の
「`use` 以降の実行コード部分」（冒頭のモジュールドキュメンテーション
コメントを除く）とバイト一致です。

ただし `mnist_mlp.rs` は末尾の `#[cfg(test)]` 項目（テスト用モジュール）も除きます。
