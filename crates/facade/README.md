# fandhe-ai

*A from-scratch Rust AI/ML library — no Burn/candle/tch dependency.*

Rust 製 AI/ML ライブラリ [fandhe-ai](https://github.com/Fandhe-AI/fandhe-ai) の
composition root であり、**唯一のサポートされる公開 API 面**です。テンソル・autodiff・
バックエンド抽象層を完全自作コアとして実装した内部クレート群（`fandhe-ai-tensor-core`・
`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・
`fandhe-ai-backend-metal`・`fandhe-ai-backend-rocm`）を結線し、`Device` 指定によるバックエンド選択と
compat 公開面（`compat::array`／`compat::Sequential`）・optimizer 公開面
（`optim::{Sgd, AdamW, clip_grad_norm, LrScheduler}` 等）を提供します。

## インストール

```toml
[dependencies]
fandhe-ai = "0.15.0"
```

開発版（main）を試す場合は、submodule なしで clone して path 依存で参照します。

```bash
# --recurse-submodules は付けない（docs/spec は非公開 submodule のため不要）
git clone https://github.com/Fandhe-AI/fandhe-ai.git
```

```toml
[dependencies]
fandhe-ai = { path = "<clone 先>/crates/facade" }
```

> **注意**: `fandhe-ai = { git = "https://github.com/Fandhe-AI/fandhe-ai" }` は使えません。
> cargo は git 依存の submodule も再帰取得し、非公開の `docs/spec` を取得できない環境では
> `failed to update submodule docs/spec` で依存解決に失敗します。
>
> main の `Cargo.toml` の版は次の公開まで直前の公開版（現在 0.15.0）のままです。cargo の出力が
> `fandhe-ai v0.15.0` でも crates.io の 0.15.0 とは中身が異なり、main には `fit_on` など
> 公開版にない API が含まれます。
>
> 外部プロジェクトの `Cargo.lock` は cargo が新しく解決するため、推移的依存（`cc`・`syn`・
> `serde_json` など）の多くはリポジトリの `Cargo.lock` と同じ版になりません。CI が検証した版で
> 試す場合は、初回の `cargo build` の前に、リポジトリの `Cargo.lock` を自分のプロジェクトの
> ルートへコピーしてください（既存の `Cargo.lock` は上書きされます。cargo が不足分を追記し、
> 使わない項目を取り除きます）。個別に合わせるなら `cargo update -p <crate> --precise <版>` を
> 使います。コピーした直後の `--locked` 付きのビルドは、プロジェクト自身の項目がないため失敗します。

## ビルド要件

Linux では、HTTPS によるモデル取得に使う TLS 依存（`ureq`。`cfg(unix)` 限定・OpenSSL を静的に同梱）のため `perl`・`make`・C ツールチェーンが必要です（`libssl-dev` は不要）。

## 最小コード例

```rust
use fandhe_ai::compat::{Sequential, array};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = array(vec![
        vec![0.1_f32, 0.2, 0.3, 0.4],
        vec![0.5_f32, 0.6, 0.7, 0.8],
    ])?;

    let model = Sequential::new()
        .add_linear(4, 8, /* seed = */ 42)?
        .add_relu()
        .add_linear(8, 2, /* seed = */ 43)?;

    let output = model.predict(&input)?;

    println!("output shape: {:?}", output.shape());
    Ok(())
}
```

`cargo run -p fandhe-ai --example getting_started` で実行確認済みです
（出力: `output shape: [2, 2]`）。

## バックエンド

バックエンド切替は feature フラグを使わない cfg ベースです。既定の
`fandhe_ai::tape()` は常に利用可能な CPU バックエンドを結線し、`Device::Cuda(_)`／
`Device::Metal` を明示指定したい場合は `fandhe_ai::tape_for(Device)` を使います。
CUDA・Metal は実行時にデバイスの存在を検証し、利用できない場合はエラーを返します
（自動フォールバックはしません）。

`Device::Rocm(0)`（AMD GPU）は**条件付き・実験的**です。HIP・HIPRTC・gfx942 の code object の
ロードがそろうホストだけで使え、それ以外のホストと `Device::Rocm(n >= 1)` は
`DeviceUnavailable` になります（自動フォールバックはしません）。実機での確認は未実施です
（#3159・#3867）。バックエンド間の数値一致は「相対誤差 1e-3 未満
または絶対誤差 1e-5 未満」の複合判定で担保します。

## 相互運用（interop）

`fandhe_ai::interop::safetensors` から safetensors 形式の save／load
（`compat::Sequential::state_dict`／`load_state_dict` と組み合わせて
使います）へ到達できます。bf16／f16／i64 等が混在するファイルは
`load_safetensors_typed`／`load_safetensors_typed_from_bytes` と
`SafetensorsTensor::to_f32`（明示 opt-in）で読めます。書出しは `save_safetensors_typed`／`save_safetensors_typed_to_bytes` です。`&str`・`String` のパスは `load_safetensors_f32_from_path`／`load_safetensors_typed_from_path`／`save_safetensors_f32_to_path`／`save_safetensors_typed_to_path` で渡せます（既存の `&Path` 版は不変。これらは開発版（main）で利用でき、crates.io では 0.16.0 から提供予定です。`fandhe-ai = "0.15.0"` では import できません）。NumPy 互換の `.npy`／`.npz` 読み書き
（`Tensor<f32>` 限定のパス版 `load_npy`／`save_npy`／`load_npz`／`save_npz` と
`NpyError`）は `fandhe_ai::interop::npy` から利用できます（書き出しは
原子的ではなく、読み込みは symlink を辿ります。詳細はモジュール doc）。

```rust
use fandhe_ai::compat::Sequential;
use fandhe_ai::interop::safetensors::{
    load_safetensors_f32_from_bytes, save_safetensors_f32_to_bytes,
};

let model = Sequential::new().add_linear(4, 8, /* seed = */ 1).unwrap();
let bytes = save_safetensors_f32_to_bytes(&model.state_dict(), None).unwrap();
let loaded = load_safetensors_f32_from_bytes(&bytes).unwrap();
```

ONNX の import と export は `fandhe_ai::interop::onnx` から使えます。
import は `OnnxModel::from_bytes`／`from_path` で行い、推論は `run` で
行います。export は `OnnxModel::to_bytes`／`to_path`（`OnnxExportOptions`。
既定 `ir_version=8`・`opset_version=17`）で行い、import したモデルを
書き出せます（元の `opset_import`／`ir_version` は保持せず `OnnxExportOptions` の値で出力するため、元の opset に合わせたい場合は明示指定してください）。export した ONNX は、中間値の `value_info` が空で、グラフの入出力の `ValueInfoProto` にも名前だけで `TypeProto`（型・形状）を持たないため、`onnx.checker` 等の外部ツールによる厳密な妥当性検証は保証しません。また `OnnxExportOptions` の opset 指定は宣言値の設定だけでバージョン変換は行わず、ノードの入力・属性はそのまま複製します（例: `axes` 属性を持つ opset 12 の `Unsqueeze` を既定設定で書き出すと、opset 17 宣言と旧形式ノードが混在します）。指定先の opset の仕様に既存ノードが適合している必要があります。また、`compat::Sequential` から `OnnxModel::from_sequential`
でモデルを作り、その `to_bytes`／`to_path` で書き出せます（対応層は `Linear`／`ReLU`／`Sigmoid`／`Softmax`／
`LayerNorm`／`GELU`〈erf 版〉／`Conv2d`／`Permute`／`Transpose` の 9 種で、`Transpose` は先行層から入力ランクが確定する場合だけ export できます。それ以外の層を含むと
`OnnxError::UnsupportedLayer` で拒否します）。export 非対応の op
（`MaxPool`／`AveragePool` など）を含むグラフは `OnnxError::UnsupportedOp`
で拒否します。詳細は `docs/facade-onnx-import-exposure-decision.md`・
`docs/facade-onnx-export-exposure-decision.md` を参照してください。

### ローカルモデルレジストリ

`fandhe_ai::model::ModelRegistry` は `$HOME/.fandhe-ai/models/<name>/<version>/model.safetensors`
（Windows は `$USERPROFILE`）というレイアウトを規定し、名前・バージョン
指定での同期ロードを提供します（読み取り系は作成・削除をしません。
書き込むのは `save`（Linux x86_64／aarch64 限定）と、HTTPS 取得の `download`／`download_with`（unix 限定。それ以外では `Unsupported` で失敗）だけです）。**`load`／`available_models` の対応プラットフォームは
Linux（x86_64／aarch64）・macOS 限定です**。キャッシュルート解決
（`$USERPROFILE` 優先）自体は Windows でも動作しますが、シンボリック
リンク経由の脱出対策（no-follow オープン）が Linux／macOS 限定実装の
ため、Windows および上記以外のアーキテクチャでは fail-closed で
非対応（`load` は常に `Err`、`available_models` は常に空の一覧）です。

```rust,no_run
use fandhe_ai::model::ModelRegistry;

let registry = ModelRegistry::new().unwrap();
let state_dict = registry.load("mlp", "v1").unwrap();
for (name, versions) in registry.available_models() {
    println!("{name}: {versions:?}");
}
```

## ドキュメント・リポジトリ

利用者向けドキュメントサイト（GitHub Pages）: https://fandhe-ai.github.io/fandhe-ai/（Getting Started / Guides / Examples / API Reference）。API リファレンスは https://docs.rs/fandhe-ai

- ソース: <https://github.com/Fandhe-AI/fandhe-ai/tree/main/crates/facade>
- サポート境界の詳細: [`docs/compat-api-scope.md`](https://github.com/Fandhe-AI/fandhe-ai/blob/main/docs/compat-api-scope.md)

## ライセンス

MIT または Apache License 2.0（デュアルライセンス）。
[LICENSE-MIT](https://github.com/Fandhe-AI/fandhe-ai/blob/main/LICENSE-MIT) ／
[LICENSE-APACHE](https://github.com/Fandhe-AI/fandhe-ai/blob/main/LICENSE-APACHE)
