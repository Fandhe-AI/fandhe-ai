# バックエンド構成

## feature フラグなしの cfg ベース切替

`fandhe-ai` はバックエンド（CPU・CUDA・Metal・ROCm）の切替に Cargo
feature を使いません。**`target_os`／条件付きコンパイル（`cfg`）だけで
切り替わる構成**です。

| バックエンド | 依存の分離方法 | 備考 |
|---|---|---|
| CPU（`rayon`） | 無条件依存 | 常に利用可能な既定バックエンド |
| CUDA（`cudarc`） | 無条件依存＋動的ロード（`dynamic-loading` feature） | CUDA toolkit 非搭載環境でも `cargo build` が成立し、toolkit の要求は実行時のみ |
| Metal（`objc2`・`objc2-foundation`・`objc2-metal`） | `[target.'cfg(target_os = "macos")'.dependencies]` 分離 | 非 macOS ではコード・依存ごとビルド対象から外れる |
| ROCm（`libloading`） | 無条件依存＋実行時の動的ロード（ビルド時リンクなし） | ROCm 非搭載でも `cargo build` が成立する。HIP・HIPRTC・gfx942 の code object のロードがそろうホストだけで使える。条件付き・実験的で、実機 parity は未実測 |

feature の組合せが増えるほど CI の検証マトリクスが組合せ的に増加し、
feature 指定漏れによる経路欠落が起きえます。cfg ベースはターゲットから
自動的に決定されるため、この失敗モード自体が存在しません。設計の詳細・
PoC 実測（PoC-v2-1／PoC-v2-3／PoC-v2-5）根拠は
[`docs/backend-switching-design.md`](https://github.com/Fandhe-AI/fandhe-ai/blob/main/docs/backend-switching-design.md)
を参照してください。

## `tape()` と `tape_for(Device)` の使い分け

利用者が composition root（`Device` → 具体バックエンドの結線）に触れる
入口は 2 関数だけです。

- `fandhe_ai::tape()`: 常に利用可能な既定バックエンド（CPU）で `Tape` を
  構築します。デバイスの存在検証が不要なため非 fallible（`Result` を
  返しません）。
- `fandhe_ai::tape_for(Device)`: `Device::Cpu`／`Device::Cuda(ordinal)`／
  `Device::Metal`（macOS 限定）／`Device::Rocm(0)` を明示的に指定します。
  CUDA・Metal・ROCm は構築時にドライバ・デバイスの存在検証を行い、
  `Result<Tape, BackendError>` を返します。ここで返る `Tape` は `fandhe_ai::Tape` で、
  内部クレートの同名型とは別です（[API Reference](/api/)）。
  - `Device::Rocm(0)`（AMD GPU）は**条件付き・実験的**です。ROCm 搭載ホスト
    （HIP・HIPRTC・gfx942 の code object のロードがそろうホスト）でだけ
    `Ok` になります。`Rocm(n >= 1)`・HIP 不在・gfx942 のロード失敗は
    `DeviceUnavailable`（`Err`）で、自動フォールバックはしません。
    実機 parity は未実測です。

`crates/facade/examples/backend_switching.rs`（`cargo run -p fandhe-ai
--example backend_switching` で実行確認済み。転記コードは
[Getting Started の「バックエンド切替」節](/getting-started/)参照）が
示すとおり、`Device::Cuda(0)` が失敗した場合の CPU フォールバックは
呼び出し側が `Result` を見て自分で書く処理です。`Sequential` を GPU で学習する方法は
[GPU での学習](/guides/gpu-training/)を参照してください。

## fail-fast 設計（自動フォールバックはしない）

`Device::Cuda(ordinal)`／`Device::Metal`／`Device::Rocm(0)` はいずれも構築時にデバイスの
存在を検証し、ドライバ不在・範囲外 ordinal の場合は
`BackendError` を返します。**`fandhe-ai` はデバイスが利用できないときに
自動的に別のバックエンドへフォールバックすることはしません。**
フォールバックが必要なら、呼び出し側で `Result` を見て分岐してください。

## 利用できるデバイスの列挙（`available_devices()`）

`fandhe_ai::available_devices()` は実行時に利用可能な `Device` を
`Vec<Device>` で返します。

- **順序契約**: `Device::Cpu`（常に含まれる）→ `Device::Cuda(0..n)`
  （ordinal 昇順。CUDA ドライバ不在なら 0 件）→ `Device::Metal`
  （macOS 限定）→ `Device::Rocm(0)`。同一プロセス内では決定的です。
  `Rocm(0)` は HIP・HIPRTC・gfx942 の code object のロードがそろうときだけ
  含まれます（条件付き・実験的）。
- **fail-safe**: 個々のバックエンドの列挙が失敗しても panic せず、その分を
  除いた結果を返します。
- **一貫性**: 返った各 `Device` は `tape_for` が `Ok` を返すことを意図して
  いますが、列挙後に状態が変わる場合は契約の対象外です。
- **`#[non_exhaustive]`**: `Device` は `#[non_exhaustive]` のため、下流で
  網羅的な `match` を書くときは `_` 腕が必要です。
- **副作用**: CUDA では列挙時にコンテキストを初期化します。ROCm では HIP の
  動的ロード試行が入り、ROCm ホストでは初回に gfx942 の GEMM カーネルの
  コンパイルが走ります。
- **公開面**: 返すのは `Device` 識別子のみで、`DeviceProvider`／
  `DeviceInfo` は公開しません。

```rust
use fandhe_ai::{Device, available_devices, tape_for};

let devices = available_devices();
assert!(devices.contains(&Device::Cpu));
for d in &devices {
    match d {
        Device::Cpu | Device::Cuda(_) | Device::Rocm(_) => {}
        #[cfg(target_os = "macos")]
        Device::Metal => {}
        _ => {}
    }
}
// 列挙された Device は tape_for が Ok を返すことを意図する。
assert!(tape_for(Device::Cpu).is_ok());
// ROCm が列挙されないホストでは Rocm(0) も Err になる。
if !devices.contains(&Device::Rocm(0)) {
    assert!(tape_for(Device::Rocm(0)).is_err());
}
```

どのデバイスを使うかを列挙結果から選ぶのも呼び出し側の責務です
（自動フォールバックはしません）。`Device::Rocm(0)` の条件は
[Getting Started の「バックエンド切替」節](/getting-started/)も参照して
ください。

## バックエンド間の丸め方針（FMA 契約）

CPU 参照実装は `f32::mul_add` を用い、GPU 側（CUDA NVRTC・Metal
`simdgroup_multiply_accumulate`）の既定 FMA 契約と揃えています。詳しい
数値一致の判定方法は [数値一致契約](/guides/numerical-parity/)を
参照してください。
