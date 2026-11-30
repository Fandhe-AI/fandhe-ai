# ONNX・safetensors 相互運用

## サポート境界（現状の重要な制約）

**ONNX import／export は `fandhe_ai::interop::onnx`（`OnnxModel`／
`OnnxValue`／`OnnxError`・`OnnxModel::{from_bytes, from_path, run,
to_bytes, to_path, from_sequential}`・`OnnxExportOptions`）として、
safetensors save／load は `fandhe_ai::interop::safetensors`
（`LoadError`／`SaveError`／`load_safetensors_f32`／
`load_safetensors_f32_from_bytes`／`require_keys`／
`save_safetensors_f32`／`save_safetensors_f32_to_bytes`。`&str`・`String` のパスを渡せる
`load_safetensors_f32_from_path`／`load_safetensors_typed_from_path`／
`save_safetensors_f32_to_path`／`save_safetensors_typed_to_path` は開発版（main）で利用でき、
crates.io では 0.16.0 から提供予定）として、
いずれも `fandhe-ai` から公開されています。NumPy 互換の `.npy`／`.npz` 読み書きは
`fandhe_ai::interop::npy`（`NpyError`／`load_npy`／`save_npy`／`load_npz`／`save_npz`。
`Tensor<f32>` 限定・パス版のみ。書き出しは原子的ではなく、読み込みは symlink を辿る）です。** import 済みモデルの
roundtrip export に加え、学習済み `compat::Sequential`（対応層は
`Linear`／`ReLU`／`Sigmoid`／`Softmax`／`LayerNorm`／`GELU`〈erf 版〉／
`Conv2d`・`Permute`・`Transpose` の 9 種、`Sigmoid` を含む）から
直接 ONNX へ書き出すこともできます
（`OnnxModel::from_sequential`）
（`onnx-interop` クレート。公開名 `fandhe-ai-onnx-interop`。依存解決の
ための公開であり直接利用はサポート対象外）。`fandhe-ai` が唯一の
サポートされる公開 API 面であるという原則（[API Reference](/api/)参照）
に従うと、`onnx-interop` を直接 `use` する経路はサポート対象外の内部
利用にあたります。

### ONNX import の最小コード例

```rust
use std::collections::HashMap;

use fandhe_ai::interop::onnx::{OnnxModel, OnnxValue};
use fandhe_ai::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxModel::from_path("model.onnx")?;

    let mut feeds = HashMap::new();
    feeds.insert(
        "input".to_string(),
        OnnxValue::F32(Tensor::<f32>::new(vec![0.0, 1.0], &[1, 2])?),
    );

    let outputs = model.run(feeds)?;
    if let OnnxValue::F32(y) = &outputs["output"] {
        println!("{:?}", y.as_slice());
    }
    Ok(())
}
```

`from_path` は PyTorch の dynamo exporter が出力する external data
（companion `.onnx.data`）も読み込めます。読み込み予算の既定は合計
64 GiB・ファイル 4096 個で、低メモリ環境では `from_path_with_limits` で
下げられます（超過モデルは確保前に `OnnxError::InvalidModel` で拒否）。

```rust
use fandhe_ai::interop::onnx::{OnnxExternalDataLimits, OnnxModel};

let mut limits = OnnxExternalDataLimits::default();
limits.max_total_bytes = 8 << 30; // 8 GiB
let model = OnnxModel::from_path_with_limits("model.onnx", &limits)?;
```

**`OnnxModel::run` は推論専用・ホスト CPU 実行のみ**です（`BackendOps`／
`Device` を経由しないため GPU 実行にはなりません）。入出力は
[`Tensor`](/api/)であり `Var` ではないため、`run` では勾配は取れません。
学習（autograd）は `OnnxModel::bind_autograd(&tape, &OnnxAutogradOptions::default())`
で `Tape` に束縛します。勾配が取れる op は 11 種で、学習できない 22 op
（`Reshape`・`Transpose`・`Conv` など）に到達すると
`OnnxError::UnsupportedInAutograd` で拒否されます。GPU の `Tape` でも計算は
ホストで実行され、性能は保証しません。
`OnnxValue::F16` は `half::f16` を素通しするため、扱うには利用者側が
`half` クレートへ直接依存する必要があります。数値契約は
「`abs_err/(|ref|+1e-6) <= 1e-3`」という ONNX 固有の判定式であり、
[数値一致契約](/guides/numerical-parity/)のバックエンド間統一複合判定とは
別指標です。以下は残りの設計解説です。

### ONNX export の最小コード例

```rust
use fandhe_ai::interop::onnx::{OnnxExportOptions, OnnxModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxModel::from_path("model.onnx")?;
    model.to_path("model_roundtrip.onnx", &OnnxExportOptions::default())?;
    Ok(())
}
```

以下の点に注意してください:

- `value_info`（中間テンソルの型・形状情報）は常に空で書き出されます。
  `fandhe-ai` 自身の `from_bytes`／`from_path` に対する roundtrip は bit
  同一で保証しますが、`onnx.checker` 等の外部ツールでの厳密な妥当性
  検証までは保証しません。
- `OnnxExportOptions` の既定値は `ir_version=8`・`opset_version=17`
  です。**import 時に元モデルの `opset_import`／`ir_version`／
  `producer_name`／グラフ名は保持されない**ため、export 結果には
  options の値が書き出されます。元モデルの opset と合わせる責任は
  利用者側にあります。
- export allowlist（26 op・既定 domain。`GlobalAveragePool`／
  `BatchNormalization`／`Flatten` を含む）外のノードを含むモデルは、
  `from_bytes` では構築できても `to_bytes`／`to_path` の時点で
  `OnnxError::UnsupportedOp` により拒否されます。import 対応は 36 op
  で、`MaxPool`／`AveragePool`（イシュー #2199）・`Clip`／`Tanh`／
  `Gelu`／`Where`／`Expand`／`ReduceMean`／`Pad`／`Resize`（イシュー
  #2186）は import のみ対応（export 側は未対応のため export allowlist
  には含まれません）。

### `Sequential` からの export の最小コード例

学習済みの `compat::Sequential` を直接 ONNX へ書き出せます
（`torch.onnx.export` 相当）。

```rust
use fandhe_ai::compat::Sequential;
use fandhe_ai::interop::onnx::{OnnxExportOptions, OnnxModel, OnnxValue};
use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new()
        .add_linear(4, 8, 0x1111)?
        .add_relu()
        .add_linear(8, 2, 0x2222)?;

    let onnx = OnnxModel::from_sequential(&model)?;
    onnx.to_path("model.onnx", &OnnxExportOptions::default())?;

    // 書き出したモデルを読み込んで実行すると、`model.predict(&x)`
    // と bit 完全一致する（feed 名は常に "input"・出力名は "output"）。
    let reimported = OnnxModel::from_path("model.onnx")?;
    let mut feeds = HashMap::new();
    feeds.insert(
        "input".to_string(),
        OnnxValue::F32(fandhe_ai::Tensor::<f32>::new(vec![0.0; 4], &[1, 4])?),
    );
    let _outputs = reimported.run(feeds)?;
    Ok(())
}
```

以下の点に注意してください:

- **対応層は `Linear`／`ReLU`／`Sigmoid`／`Softmax`／`LayerNorm`／
  `GELU`（erf 版）／`Conv2d`・`Permute`・`Transpose` の 9 種**です。`Sigmoid` を含むモデルの数値は
  複合判定で一致し、bit 一致は保証しません（Tanh・GeluTanh・
  LogSoftmax・Conv1d 等の非対応層を 1 つでも含む場合、`Graph` を
  一切構築せず `OnnxError::UnsupportedLayer { index, layer_kind }`
  を返します。部分的なモデルは返りません）。`LayerNorm` は
  `elementwise_affine=true`（既定）構成のみ対応します（ONNX
  `LayerNormalization` の `Scale` 必須制約のため）。`Conv2d` の構成は、
  単体・`Conv2d` → 活性化・`Conv2d` → `Transpose`（または `Permute`）などを**例**とし、
  実際の制約は「対応層だけで構成され、各層の要求ランクが整合すること」です
  （`Conv2d` の後にランク 4 の `Permute` が続く構成や、対応層をさらに連結する構成も受理されます）。
  `Flatten`／Pooling は非対応のため、CNN 全体の export はできません。
  `Permute` は `dims` の長さから入力ランクが確定するため単独で export できます。
  `Transpose` は入力ランクが確定している場合だけ export できます。ランクを確定するのは
  先行する `Linear`（2）・`Conv2d`（4）・`Permute`（`dims` の長さ）で、
  `Transpose` を先頭に置く場合や、`ReLU` など階数を保つ層しか先行しない場合、
  先行層のランクと矛盾する場合は `OnnxError::UnsupportedLayer` になります。
  export が検証するランクの範囲は次のとおりです。`Permute`／`Transpose` を 1 つでも含む
  層列では、走査全体で `Linear`（2）・`Conv2d`（4）・`Permute`（`dims` の長さ）のランクが
  そろうかを検査し、矛盾すれば `UnsupportedLayer` を返します（`ReLU`・`Sigmoid`・
  `Softmax`・`LayerNorm`・`GELU` を挟んでもランクは引き継がれます）。軸入れ替え層を含まない層列では
  ランクを検査せず、`Softmax` の `dim` もランクと照合しません（従来どおり）。そのため
  `Conv2d → Linear` のように実行時に Shape エラーになる構成でも `from_sequential` は成功します。
  実行時（`predict`・書き出したモデルの `run`）には、`Linear` はランク 2、`Conv2d` はランク 4
  （NCHW）の入力、`Softmax` は `dim` が入力ランクの範囲内であることが必要です。
- 空の `Sequential`（層 0 個）は `OnnxError::InvalidModel` で拒否され
  ます。
- `value_info` は常に空で書き出されます（前節と同じ制約）。
- 書き出しはホスト CPU 実行のみで `BackendOps`／`Device` を経由しません。
- `Linear`／`ReLU`／`Permute`／`Transpose` のみのモデルは（軸入れ替え自体はビットを保ちますが）、ReLU 入力に NaN が現れず
  `±0.0` の符号が結果に影響しない場合、roundtrip 後の `run` 出力は
  `model.predict(&x)` と bit 完全一致します。Softmax・
  LayerNorm・GELU・Conv2d を含むモデルは、結合順序・実装経路の違いに
  より REQ-2 統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5
  未満）で一致します。

### safetensors の最小コード例

`compat::Sequential::state_dict`／`load_state_dict`（`docs/compat-
callbacks-design.md`）と組み合わせて、モデルの重みをファイルへ保存・
復元できます。

```rust
use fandhe_ai::compat::Sequential;
use fandhe_ai::interop::safetensors::{load_safetensors_f32, save_safetensors_f32};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add_linear(4, 8, /* seed = */ 1)?;
    let path = Path::new("weights.safetensors");
    save_safetensors_f32(path, &model.state_dict())?;

    let mut restored = Sequential::new().add_linear(4, 8, /* seed = */ 2)?;
    restored.load_state_dict(load_safetensors_f32(path)?)?;
    Ok(())
}
```

`&str` のパスで書く場合は `*_from_path`／`*_to_path` を使えます
（開発版〈main〉で利用でき、crates.io では 0.16.0 から提供予定。`fandhe-ai = "0.15.0"` では import できません）。

```rust
use fandhe_ai::compat::Sequential;
use fandhe_ai::interop::safetensors::{
    load_safetensors_f32_from_path, save_safetensors_f32_to_path,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add_linear(4, 8, /* seed = */ 1)?;
    save_safetensors_f32_to_path("weights.safetensors", &model.state_dict())?;

    let mut restored = Sequential::new().add_linear(4, 8, /* seed = */ 2)?;
    restored.load_state_dict(load_safetensors_f32_from_path("weights.safetensors")?)?;
    Ok(())
}
```

保存 → 読込は bit 完全一致を保証し、`load_state_dict` は不足キー・
形状不一致を型付き `Err` で fail-closed に拒否します（strict・
two-pass アトミック契約。既存 `Sequential` の shape が保存前と異なる
場合はパラメータが一切変更されません）。

### ローカルモデルレジストリ

`fandhe_ai::model::ModelRegistry` は `$HOME/.fandhe-ai/models/<name>/<version>/model.safetensors`
（Windows は `$USERPROFILE`）というレイアウトを規定し、名前・バージョン
指定での同期ロードを提供します。配置は利用者が手動で行い、
`ModelRegistry` の読み取り系（`load`／`available_models`）はディレクトリの
作成・削除を行いません。保存系の `save`（Linux x86_64／aarch64 限定）だけが
書き込みます。

> **Windows・非対応アーキテクチャでの対応状況**: キャッシュルートの
> 解決（`$USERPROFILE` 配下）自体は Windows でも動作しますが、
> `load`・`available_models` はシンボリックリンク経由の脱出対策
> （no-follow オープン）が Linux（x86_64／aarch64）・macOS 限定実装の
> ため、Windows および上記以外のアーキテクチャでは現時点で常に失敗
> （`load` はエラー、`available_models` は常に空の一覧）します。
> 安全な Windows 実装はスコープ外です。Issue は未起票で、
> `out-of-scope-tracking.md` の規約に従いユーザー承認後に別イシューで
> 追跡します。

```rust,no_run
use fandhe_ai::model::ModelRegistry;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let registry = ModelRegistry::new()?;
    let state_dict = registry.load("mlp", "v1")?;
    for (name, versions) in registry.available_models() {
        println!("{name}: {versions:?}");
    }
    Ok(())
}
```

## safetensors: ワイヤフォーマット処理のみ

`safetensors` クレートは**ワイヤフォーマットの読み書きのみ**に使い、
テンソルへのマッピング（`fandhe_ai_tensor_core::Tensor` への変換）は自作
しています。外部クレートに委ねる範囲を「バイト列の構造化」だけに
絞り込むことで、テンソル抽象自体は完全自作コアの方針
（`.claude/rules/coding-rust.md`）と両立させています。

## dtype は F32 限定・キー充足検査は fail-closed

保存・読込の双方で dtype は `F32` のみをサポートします。`Tensor<f32>`
にのみ型付けされた関数群のため型レベルでも保証されますが、読込側は
さらに実行時にも dtype を検査し、F32 以外は `UnsupportedDtype` として
明示的にエラーにします（無言でスキップして後続処理を進めることは
しません）。同様に、期待するキー集合に対する充足検査も無言 skip せず
fail-closed に倒す設計です（`.claude/rules/security.md` A03
「外部フォーマットパースは長さ・形状の検証を先に行う」）。

保存 → 読込のラウンドトリップは bit 一致を保証します。これは
[数値一致契約](/guides/numerical-parity/)の「同一実装同士の比較には
許容誤差を持ち込まない」という考え方と同じ設計思想です。

## ONNX: prost 手書き derive

ONNX の protobuf デコードには `prost` を使いますが、`prost-build`
（ビルド時に `protoc` を要求する）は使わず、**手書き derive** で
対応しています。ビルド時の外部ツール依存（`protoc` のインストール
要求）を避け、CI・開発環境のセットアップを単純に保つための判断です。

## 外部フォーマットの入力検証を先に行う

safetensors・ONNX（prost）いずれの外部フォーマットパースも、長さ・
形状の検証をデータ変換より先に行います（OWASP Top 10 の A03
インジェクション対策と同じ考え方: 外部入力を信頼せず、想定外の
サイズ・形状のデータで内部状態が壊れる前に検査で弾きます。
`.claude/rules/security.md`）。
