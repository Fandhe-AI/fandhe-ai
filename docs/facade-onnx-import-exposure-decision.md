# ONNX import（onnx-interop）の facade 公開可否の設計判断記録（#1652）

イシュー #1652「ONNX import（onnx-interop）の facade 公開可否を判断する」に対応する。親: #1629（Tier 2）・ルート: #1570。

本ドキュメントは **コード変更を伴わない設計記録のみ**である。`crates/**`・`docs/spec/`（正本 submodule）・依存（`Cargo.toml`／`Cargo.lock`）・ガードレール閾値・数値一致許容誤差（tolerance／baseline）はいずれも変更しない。仕様変更が必要になった場合は正本である `docs/spec/`（fandhe-ai-spec リポジトリ）側への提案とし、本リポでは `docs/spec/` を編集しない。

基準コミット: `da8e52c23c451055ced24ec4aedc688686ea56e0`（2026-09-14）。`file_path:line` は同コミット時点のもの。後続の変更で行番号がずれる可能性があるため、参照する際は当該コミット、または近傍のコミットで再確認すること。

## 1. 背景

対応する PyTorch 機能: `torch.onnx.load` 相当（ONNX モデルの読み込み・推論実行。逆方向の `torch.onnx.export` は #1653・#1775 の対象）。

`docs/compat-feature-gap.md` §1.9「リポ内非公開（`onnx-interop`。crates.io 非公開・facade から到達不可）」・§2「ONNX import」行（`docs/compat-feature-gap.md:347`）は、`onnx::interp`（22 種のオペをホスト参照実装として持つ推論専用グラフ解釈器。autograd 未接続）が facade から到達不可であることを明記している。一方 spec REQ-7（`docs/spec/archive/04-requirements.pre-behavior.md:172-186`）のユーザーストーリー「PyTorch 学習済みモデルを Rust 側へ移行したい」には、現状サポートされる唯一の公開入口である facade から到達できる ONNX 読み込み手段が存在しない。

spec REQ-9 の 2026-09-12 追記（`docs/spec/archive/04-requirements.pre-behavior.md:232`）は Tier 2（長尾）の一覧に「ONNX import 公開／export」を明示列挙している（`docs/compat-api-scope.md:249`）。**DDP（#1628）・量子化（#1627）と異なり、この行には除外事項への従属も格上げ条件表も付いていない**。ONNX import の facade 公開判断は、こうした構造的な足かせがない状態から独立に評価できる。

`crates/onnx-interop/src/onnx/export.rs`（#1772）冒頭コメントは「facade 公開は #1775（#1652 の判断待ち）」と明記しており、本判断は #1775 の前提でもある（`crates/onnx-interop/src/onnx/export.rs:18-19`）。

## 2. 現状のコード事実

| 事実 | 出典 |
|---|---|
| `facade`（`fandhe-ai`）は crates.io 公開クレート（`publish = true`）。`onnx-interop` はルート `[workspace.package]` の `publish = false`（`publish.workspace = true` により継承）の非公開 5 クレートの 1 つ（`onnx-interop`／`guardrail`／`self-repair`／`bench-harness`／`docs-site`） | `crates/facade/Cargo.toml:1-6`・`crates/onnx-interop/Cargo.toml:1-6`・`Cargo.toml:84` |
| 公開 6 クレートの `[dependencies]`（通常依存）に非公開クレートが現れないことは `docs/crates-io-publishing-order.md` §6 で実測確認済み（dev-dependency の path のみ依存に限られる）。**facade が `onnx-interop` を通常依存に持つと `cargo publish` が成立しない**（公開クレートの `Cargo.toml` に非公開クレートへの path 依存を含めることになるため） | `docs/crates-io-publishing-order.md:169-187` |
| 一括リリースは `release-all.yml` の `env.RELEASE_CRATES`（`fandhe-ai-tensor-core fandhe-ai-autodiff fandhe-ai-backend-cpu fandhe-ai-backend-cuda fandhe-ai-backend-metal fandhe-ai` の 6 クレート固定・依存順）で駆動する | `.github/workflows/release-all.yml:90-92` |
| `onnx-interop` の `tensor-core` 依存は `{ path = "../tensor-core" }` のみで `version` 併記なし（公開 6 クレートの規則は `{ path = "...", version = "=x.y.z" }` 併記。公開する場合は同規則への追従が必要） | `crates/onnx-interop/Cargo.toml:22`・`docs/crates-io-publishing-order.md` §5 |
| `onnx::interp` の公開 API: `pub fn run(&Graph, HashMap<String, Value>) -> Result<HashMap<String, Value>, InterpError>`（`interp.rs:793`）・`pub enum Value { F32(Tensor<f32>), I64(Tensor<i64>), Bool(Tensor<bool>), F16(Tensor<f16>) }`（`interp.rs:62`）・`pub enum InterpError`（`#[non_exhaustive]`。`interp.rs:71-73`） | `crates/onnx-interop/src/onnx/interp.rs:62`・`:71-73`・`:793` |
| `onnx::graph::Graph { pub nodes: Vec<NodeProto>, pub initializers: HashMap<String, RawTensor>, pub inputs: Vec<String>, pub outputs: Vec<String> }`。`NodeProto` は `onnx::proto` の手書き `#[derive(prost::Message)]` 型 | `crates/onnx-interop/src/onnx/graph.rs:183-187` |
| decode 入口は `onnx::proto::ModelProto::decode`（`prost::Message` トレイトの `use` を利用者側で要する） | `crates/onnx-interop/tests/onnx_interp.rs:22-24` |
| `onnx::interp` は `ops::*`（`Tensor<f32>` 上のホスト純関数群）へディスパッチするのみで、`BackendOps`／`Device` を一切参照しない（grep 該当なし。doc コメント中の `eval::relu` 言及のみ） | `crates/onnx-interop/src/onnx/interp.rs`・`crates/onnx-interop/src/ops/activation.rs` |
| 対応オペは 22 種（8 種＋14 種）。`transformer.onnx` end-to-end テストは REQ-7 判定式 `abs_err/(|ref|+1e-6) <= 1e-3` で pass（`#[ignore]` なし） | `docs/compat-feature-gap.md:169-173`・`crates/onnx-interop/src/onnx/interp.rs:12-18` |
| 数値契約は REQ-7 の別指標であり、REQ-2 統一複合判定（相対誤差 1e-3 未満 または絶対誤差 1e-5 未満）とは混同禁止と明記済み | `crates/onnx-interop/tests/onnx_interp.rs:11-16`・`.claude/rules/coding-rust.md` |
| facade の公開面ガード: `pub use` に `Tape`／`BackendOps`／`new_with_ops` を含めない・`pub fn` が `BackendOps` を引数として直接受け取らない（REQ-12） | `crates/facade/tests/api_surface.rs:57-110` |
| facade は `half::f16` を公開型として出していない（`Value::F16` の素通しは新規露出になる） | `docs/compat-feature-gap.md:52-53` |
| `onnx::export`（#1772）は「facade 公開は #1775（#1652 判断待ち）」と明記し、内部 API のみを提供する | `crates/onnx-interop/src/onnx/export.rs:11-19` |
| `docs/compat-api-scope.md` §1.3 の Tier 2 表は「ONNX import 公開／export \| #1629」の 1 行のみで、DDP／量子化のような除外事項への従属記載はない。§5 に #1628 型（DDP）の適用記録の先例がある | `docs/compat-api-scope.md:249`・`:456-462` |
| crates.io 名 `fandhe-ai-onnx-interop`・`fandhe-ai-interop` はいずれも未登録（HTTP 404。2026-09-14 実測・読み取りのみ） | `curl https://crates.io/api/v1/crates/<name>`（本 PR 実施） |
| 並列実行中の他 worktree・open PR に `onnx-interop`／#1754／#1616 を触るものは無い（2026-09-14 時点） | `git worktree list`・`gh pr list` |

## 3. 契約整理

### 3.1 「facade から公開する」の構造的な意味

`facade` は唯一のサポートされる公開 API 面である（REQ-9 2026-08-08 追記・`docs/compat-api-scope.md` §0）。facade は crates.io 公開クレートであり、公開クレートの `Cargo.toml` は非公開クレートへの通常依存を持てない（2 節の実測事実）。したがって「facade から `onnx-interop` を公開する」は、単なる再エクスポートの追加ではなく、**`onnx-interop` 自体を 7 クレート目として crates.io へ公開すること**と構造的に等価である。

これは 2026-09-12 の #1652 承認コメント（facade 公開面拡張。`docs/compat-api-scope.md` §5 手続き）が対象とする「公開済みクレート内での公開面拡張」とは異なる、**別個のユーザー承認事項**である:

- crates.io での命名確定（先例: #878／#879 の `fandhe-ai` prefix 命名判断）
- 公開対象クレート数の拡大（`docs/crates-io-naming-decision.md`・`docs/crates-io-publishing-order.md` が前提とする「公開 6 クレート」という構成そのものの変更）
- `release-all.yml`／`release.yml` の `RELEASE_CRATES` 変更（CI ワークフロー変更のため `.claude/rules/security.md` の監査対象）
- `onnx-interop/Cargo.toml` の `tensor-core` 依存への `version = "=x.y.z"` 併記（公開クレート規則への追従）

### 3.2 REQ-12・薄いラッパー原則との整合

`onnx::interp::run` は `ops::*`（`Tensor<f32>` 上のホスト純関数）へディスパッチするのみで `BackendOps`／`Device` を一切参照しない。したがって facade へ公開しても REQ-12（「任意 `BackendOps` 実装を注入できる公開 API を設けない」）・`api_surface.rs` の機械検査（`Tape`／`BackendOps`／`new_with_ops` を再エクスポートしない）と衝突しない——公開する場合の実装形（3.3 の案 B）は `BackendOps` を一切引数に取らない設計で成立する。

一方、`onnx::proto`（`prost::Message` derive 型）・`onnx::graph::Graph`（`NodeProto` を `pub` フィールドで保持）・`Value::F16`（`half::f16` の素通し）を facade の公開面へそのまま出す案（3.3 の案 A）は、薄いラッパー原則（`docs/compat-api-scope.md` §3）・`=x.y.z` 完全固定の下での SemVer 安定性（`prost`・`half` のバージョンアップが facade の破壊的変更に直結する）に反する。

### 3.3 REQ-7／REQ-2 の指標分離

REQ-7 の受け入れ判定式（`abs_err/(|ref|+1e-6) <= 1e-3`）は REQ-2 統一複合判定（バックエンド間数値一致）とは別指標であり、両者を混同してどちらかを緩和しない契約が既存テストのコメントで明記されている（2 節）。`onnx::interp` を facade へ公開しても、この指標分離自体は変更しない。`onnx::interp` は現状 CPU ホスト実行のみで `BackendOps` を経由しないため、公開後も REQ-2 parity（バックエンド間数値一致）の対象にはならない——`BackendOps` 経由化（GPU 実行化）を将来行う場合にのみ REQ-2 が発生する、独立した後続課題である。

## 4. 案比較

| 案 | 概要 | 判定 | 主な理由 |
|---|---|---|---|
| A: 素の再エクスポート（`fandhe_ai::interop::onnx::{proto, graph, interp}`） | 既存 API をそのまま `pub use` | 不採用 | `prost`（`ModelProto::decode`・`Graph.nodes: Vec<NodeProto>`）と `half::f16`（`Value::F16`）が facade 公開 API へ漏れ、`=x.y.z` 固定下で `prost`／`half` のバンプが facade の SemVer 破壊になる。薄いラッパー原則（`docs/compat-api-scope.md` §3）にも反する |
| **B: 薄いラッパー型**（`fandhe_ai::interop::onnx::{OnnxModel, OnnxValue, OnnxError}` 相当。`OnnxModel::from_bytes(&[u8])`／`from_path`・`run(feeds) -> outputs`） | `prost`／proto 型を公開面に出さない専用ラッパー | **方針として推奨（現時点では未着手）** | REQ-9 Tier 2 に列挙済み・REQ-7 ユーザーストーリーの唯一のサポート経路になる・`onnx::interp` は `BackendOps` 非依存のため `api_surface.rs` ガード／REQ-12 と無衝突。ただし案 A と同じく §3.1 の publish 前提（onnx-interop の crates.io 公開）が未承認のため**現時点では着手不可** |
| C: `onnx-interop` のコードを `facade` クレートへ移設 | 依存構造を変えず公開面だけ確保 | 不採用 | REQ-1 の 10 クレート構成（`docs/spec/archive/04-requirements.pre-behavior.md:50`）に反する。クレート境界の恣意的な崩しは他クレートへも波及する |
| D: `fandhe-ai-onnx-interop` を facade を経由しない独立の公開面として公開 | facade に一切結線しない第 2 の公開面 | 不採用 | 「facade が唯一のサポートされる公開 API 面」（REQ-9 2026-08-08 追記・`docs/compat-api-scope.md` §0）に反する |
| E: 段階 0 — 非公開のまま維持し再開条件を記録するのみ | 現状維持 | **現状の確定状態**（B の前提承認が得られるまで） | `site/guides/interop.md` 等の既存記述と整合・既存契約への影響ゼロ |

## 5. 推奨（方針／現状の二層）

- **方針**: 公開する（案 B）。理由: DDP／量子化と異なり spec 上の除外事項に従属していない・REQ-7 のユーザーストーリーに現状公開入口が皆無・`onnx::interp` が `BackendOps` 非依存で REQ-12 と無衝突。
- **現状**: 非公開・未実装。ブロッカーは §3.1 に列挙した「onnx-interop の crates.io 公開」というユーザー承認事項（＋命名確定）であり、これは 2026-09-12 の #1652 承認コメントの範囲には含まれない。

この二層は #1628（DDP。除外事項への従属で Won't 相当）とは性質が異なる点に注意する: DDP は「除外事項の格上げがない限り実装着手不可」という**制度的な足かせ**が理由だが、ONNX import 公開は制度的な足かせはなく、**単に crates.io 公開という別個の承認手続きが未完了**という状態にすぎない。

## 6. 再開条件・依存 issue の読み替え

### 6.1 再開条件

1. `onnx-interop` の crates.io 公開承認: 命名（候補 `fandhe-ai-onnx-interop`。2026-09-14 時点で未登録確認済み）・`publish = true`（`publish.workspace = true` からの上書き。#881 での公開 6 クレート化と同型の変更）・`onnx-interop/Cargo.toml` の `tensor-core` 依存への `version = "=x.y.z"` 併記・`release-all.yml` の `RELEASE_CRATES` への追加・per-crate README（#882 先例）・`docs/crates-io-naming-decision.md`／`docs/crates-io-publishing-order.md` の更新。
2. ラッパー API 形状（案 B）の確定: `OnnxValue` の dtype 表現（`half::f16` を素通しするか独自表現へ変換するか）・エラー型の `#[non_exhaustive]` 方針・`crates/facade/tests/api_surface.rs` への公開面検査追加。
3. 実装 issue の起票（本 PR では起票しない。承認取得後に `.claude/rules/out-of-scope-tracking.md` に従い起票する）: (i) publish 準備、(ii) facade ラッパー実装＋`docs/compat-api-scope.md` §1.3 更新＋`api_surface.rs` 拡張、(iii) 学習可能化（`Tape` への変換層）は別系統の issue。

### 6.2 依存 issue への読み替え

- **#1775（ONNX export の facade 公開）**: 「公開しない」という結論ではないため close しない。§6.1 の publish 承認が得られるまで blocked として扱う。承認が却下された場合に限り close し、親 #1653 へ判断結果を記録する。export 固有の設計記録（export 元の限定・橋渡しの配置候補・facade `api_surface.rs` guard テスト等）は `docs/facade-onnx-export-exposure-decision.md`（#1775 で完了）を参照する。
- **#1653 配下 #1773／#1774**: `onnx::export` の内部実装（`Graph -> GraphProto` の組み立て・op 属性の逆マッピング・roundtrip テスト）であり、facade 公開可否とは独立に進行できるため本判断の影響を受けない。
- **#1754（safetensors save／load の facade 再公開）**: `onnx-interop` は ONNX と safetensors の両方を扱う同一クレートであり、safetensors 側の facade 再公開も §3.1 と同じ publish 前提を共有する。本 doc の判断を再度導出せず、**承認依頼は「onnx-interop の crates.io 公開」として 1 回にまとめることを推奨**する（`st_load`／`st_save` と `onnx` モジュールは同一クレートに同居するため）。

### 6.3 記録すべき制約（将来のラッパー実装が満たすべき設計要件）

- (a) `onnx::interp` はホスト CPU 実行のみで `Device` を無視する。将来のラッパー doc には「`Device::Cuda`／`Device::Metal` を渡しても GPU 実行にはならない」旨を明示する設計要件を残す。
- (b) 数値契約は REQ-7 判定式のまま・REQ-2 parity は `BackendOps` 経由化を将来行う場合にのみ発生する（3.3 節）。本判断のスコープ外。
- (c) 学習可能化（`Tape`／`Var` への変換層）は別 issue（`docs/compat-feature-gap.md:347`「学習させるなら」の注記どおり）。
- (d) `Value::F16` の公開表現（`half::f16` を facade の公開型として素通しするか否か）は #1626（dtype dispatch）の進捗と整合させる副次判断として、ラッパー API 形状確定時（§6.1 の 2）に扱う。

## 7. セキュリティ考慮（OWASP Top 10。docs のみのため留意点として記録）

- **A03 インジェクション／不正入力**: ONNX は非信頼の外部フォーマットである。`onnx::graph`／`onnx::proto` は dims 非負・`checked_mul`・データ長一致を復号前に検証し fail-closed で失敗する設計になっている（`crates/onnx-interop/src/onnx/graph.rs` の decode 経路）。将来ラッパーを facade に置く場合も同じ契約を維持し、`checked_mul` が個別要素の overflow は防ぐが総メモリ量までは制限しないため、要素数・総バイト数の上限設定を設計要件として追加検討する必要がある（本 issue のスコープ外・将来のラッパー実装 issue で扱う）。
- **A06 脆弱コンポーネント**: 本判断は新規依存を追加しない。`safetensors`／`prost` は既に許容依存区分（`.claude/rules/deps-policy.md`）で `=x.y.z` 固定済み・`docs/license-matrix.md` に記載済み。`onnx-interop` を publish する場合も追加の外部依存は発生しない。
- **A08 データ整合性**: 将来の `release-all.yml`（`RELEASE_CRATES` 追加）変更は CI ワークフロー変更として `.claude/rules/security.md` に基づき security-auditor の監査対象になることを承認事項に明記する。
- **A05／情報漏えい**: 本 doc に内部ホスト名・秘密情報は含めない。

## 8. スコープ外（実装は含めない。`.claude/rules/out-of-scope-tracking.md` に基づき承認後に別 issue で起票）

- `onnx-interop` の crates.io 公開作業そのもの（命名確定・`publish = true`・`RELEASE_CRATES` 追加・README 整備）。
- facade ラッパー実装（`OnnxModel`／`OnnxValue`／`OnnxError`）・`crates/facade/tests/api_surface.rs` の拡張。
- 学習可能化（`Tape`／`Var` への変換層）・`BackendOps` 経由の GPU 実行化（REQ-2 parity を伴う）。
- ONNX export の facade 公開（#1775。本判断の読み替え〈§6.2〉に従う）。
- safetensors 再公開の API 形状（#1754。publish 前提のみを共有し、API 形状自体は別途判断する）。

## 9. 承認事項（列挙のみ。本 PR ではユーザー承認を得ない）

1. `onnx-interop` の crates.io 公開そのもの（命名・`publish = true`・`RELEASE_CRATES` 追加を含む一式）。
2. 上記 1 が承認された場合の、facade ラッパー API 形状（案 B）の確定。
3. `Value::F16`／`half::f16` を facade の公開型として素通しするか、独自表現へ変換するかの判断。

## 10. 出典一覧

| 出典 | 内容 |
|------|------|
| `crates/facade/Cargo.toml` | facade の crates.io 公開設定 |
| `crates/onnx-interop/Cargo.toml` | onnx-interop の非公開設定・依存構成 |
| `Cargo.toml` | workspace 既定 `publish = false` |
| `docs/crates-io-publishing-order.md` | 公開 6 クレートの依存規則・非公開クレートとの依存が公開を阻害しないことの実測確認 |
| `.github/workflows/release-all.yml` | `RELEASE_CRATES` の一覧 |
| `crates/onnx-interop/src/onnx/interp.rs` | `onnx::interp::run`／`Value`／`InterpError` の公開 API 定義 |
| `crates/onnx-interop/src/onnx/graph.rs` | `Graph` 構造体・decode 経路の境界検査 |
| `crates/onnx-interop/src/onnx/proto.rs` | 手書き `prost::Message` derive 型 |
| `crates/onnx-interop/src/onnx/export.rs` | ONNX export の facade 公開待ち状態の明記 |
| `crates/onnx-interop/tests/onnx_interp.rs` | REQ-7 判定式と REQ-2 の指標分離の明記 |
| `crates/facade/tests/api_surface.rs` | REQ-12 公開面ガード（`Tape`／`BackendOps`／`new_with_ops` 非再エクスポート） |
| `docs/compat-api-scope.md` | Tier 2 一覧（ONNX import 公開／export の除外事項非従属）・§5 適用記録の先例 |
| `docs/compat-feature-gap.md` | §1.9／§2 の ONNX import ギャップ記述 |
| `docs/spec/archive/04-requirements.pre-behavior.md` | REQ-7・REQ-9（2026-09-12 追記）・REQ-12 |
| `docs/facade-multi-gpu-ddp-decision.md` | 同型の設計判断記録（構成テンプレートの先例） |

## 11. 追補（イシュー #1963・2026-09-17）: publish 承認取得済み

§9 承認事項 1（「onnx-interop の crates.io 公開」自体の承認）は
**取得済み**（2026-09-17・イシュー #1963 承認コメント。`docs/crates-io-
publishing-order.md` §13・`docs/crates-io-naming-decision.md`「7 件目」節）。
`onnx-interop` は `fandhe-ai-onnx-interop` として 7 クレート目の公開準備が
完了し、次回リリースサイクルで `release-all.yml` を通じて crates.io へ
公開される見込みである。

ただし本追補は「facade からの ONNX import ラッパー実装」自体を承認する
ものではない。§9 承認事項 2・3（`OnnxModel`／`OnnxValue` 等のラッパー API
形状・`Value::F16` の扱い）は未承認のまま残り、facade 公開面（段階 0）は
継続する。`crates/facade/tests/api_surface.rs` の否定ガード（facade が
`onnx-interop` へ通常依存しないことの機械固定）も維持する。ラッパー実装の
起票はユーザー承認を得てから行う。

## 12. 実装記録（イシュー #2017・2026-09-17）

§9 承認事項 2・3 は issue 本文・2026-09-17 承認コメントで取得済みとなり、
以下のとおり実装した。§11 の「段階 0 は継続」は **import に限り解消**
（export は §8 のとおり引き続き段階 0。**safetensors は #2019 で解消済み**
——`fandhe_ai::interop::safetensors`。`docs/facade-safetensors-exposure-
decision.md` §11 参照）。

### 12.1 公開面

- `fandhe_ai::interop::onnx::{OnnxModel, OnnxValue, OnnxError}`
  （`crates/facade/src/interop/{mod.rs, onnx.rs}`。新規モジュール
  `pub mod interop;` を `crates/facade/src/lib.rs` に追加）。
- `OnnxModel::{from_bytes, from_path, run}` の 3 メソッドのみ（§4 案 B の
  設計どおり）。`input_names` 等の追加アクセサは承認範囲外のため未実装。
- `OnnxValue`（`#[non_exhaustive]` ではない exhaustive enum。承認文言
  どおり）: `F32(Tensor<f32>)`／`I64(Tensor<i64>)`／`Bool(Tensor<bool>)`／
  `F16(Tensor<half::f16>)`。§6.3 (d) の判断: `half::f16` を**素通し**する
  （facade は `half` を再エクスポートしない。`TypedOps<half::f16>`
  〈#1939〉と同じ扱い。利用者は `half` へ直接依存し version を
  `fandhe-ai` の固定版に合わせる）。
- `OnnxError`（`#[non_exhaustive]`）: `Io`／`Decode`／`UnsupportedDataType`／
  `UnsupportedOp`／`MissingFeed`／`UnknownFeed`／`InvalidModel`／
  `Execution` の 8 variant。

### 12.2 `OnnxError` の設計判断（自己完結型を採用）

内部クレートのエラー enum（`GraphError`／`InterpError`）をそのまま
ペイロードに持たせる案（`Graph(GraphError)`／`Interp(InterpError)`）は
**不採用**とした。理由:

1. 承認済み公開面は `OnnxModel`／`OnnxValue`／`OnnxError` の 3 型のみ。
   内部エラー enum をペイロードに含めると facade 利用者がそれらを
   名指しできず、「型付き `Err` を fail-closed に拒否する」という
   受け入れ条件（AC2）を facade 単独では満たせない。
2. 名指し可能にするには内部エラー型自体の再エクスポートが必要になり、
   承認範囲（3 型のみ）を超える。
3. `GraphError`／`InterpError` は `onnx-interop` のエラー面がそのまま
   facade の SemVer 面へ侵入することになり、薄いラッパー原則
   （`docs/compat-api-scope.md` §3）に反する。

代わりに `OnnxError` を「名指し variant ＋ ワイルドカード（内部
`Display` 文字列を保持する `InvalidModel`／`Execution` への退避）」の
自己完結型として定義した（`crates/facade/src/interop/onnx.rs::
map_graph_error`／`map_interp_error`）。`InterpError::Graph(GraphError::
UnknownDataType{..})`（`Constant` 属性テンソル decode 経由）も
モデル構築時と同じ写像規則（`OnnxError::UnsupportedDataType`）を適用する
よう統一した。

### 12.3 `prost` 非露出の機構

facade は `prost` へ直接依存せず（Cargo.toml に追加していない）、
`onnx-interop` 側に新設した `onnx::proto::{decode_model, encode_model}`
（`ModelProto::decode`／`encode_to_vec` への薄い委譲。呼び出し側が
`prost::Message` を `use` しなくても呼べる入口）を経由する。facade は
戻りの `prost::DecodeError` を `to_string()` するだけで `prost` 型を
名指ししない。

### 12.4 guard テストの差し替え（`crates/facade/tests/api_surface.rs`）

§6.1「実装 issue の起票」で予告したとおり、旧負ガード 2 件を承認済み
依存形状の正ガードへ差し替えた:

- `facade_does_not_depend_on_unpublished_onnx_interop` →
  `facade_depends_on_onnx_interop_only_in_approved_shape`
  （`fandhe-ai-onnx-interop` が素の `[dependencies]` に丁度 1 回・
  `path = "../onnx-interop"`・`version` が他の公開 path 依存と同一・
  `git`／`registry`／`branch`／`rev`／`tag`／`optional`／`features`
  キーを含まない、を fail-closed に検査する）。回帰テスト 5 件
  （承認形状 pass・ヘッダコメント付き build-dependencies 検出・
  version 欠落／ドリフト検出・`git` 取得元差し替え検出・
  `[dependencies.<name>]` テーブル形式検出）を追加した。
- `facade_sources_do_not_reference_onnx_interop` →
  `facade_sources_reference_onnx_interop_only_in_interop_module`
  （`onnx_interop`／`fandhe_ai_onnx_interop` 等への参照が `src/interop/`
  配下に閉じていることを検査する。`src/interop/` 以外からの参照は
  引き続き禁止）。
- 新設 `interop_module_exposes_only_approved_onnx_surface`（`src/
  interop/mod.rs` の公開アイテムが `pub mod onnx;` のみ・`src/interop/
  onnx.rs` の `pub` シグネチャに `ModelProto`／`NodeProto`／`prost::`／
  `onnx::graph::Graph` が現れないことを検査）・`onnx_import_types_are_
  reachable_via_facade`（3 型の名指し・`OnnxError` の `#[non_exhaustive]`
  ワイルドカード `match` をコンパイル時に固定）を追加した。

### 12.5 テスト構成

- `crates/facade/tests/interop_onnx_import.rs`（**`fandhe_ai` と `std`
  のみ import**。facade 単独到達性の直接的な裏付け）: `model.onnx`
  （8 サンプル・`onnx_reference.json` からの転記）・`slice_repro.onnx`
  （動的境界 Slice パターン。5×6 → 5×4）を `from_path`／`from_bytes`
  両方で REQ-7 判定式（`abs_err/(|ref|+1e-6) <= 1e-3`）突合。負例
  （壊れたバイト列・空バイト列・存在しないパス・feed 欠落・未知
  feed 名）・`OnnxError` の `#[non_exhaustive]` ワイルドカード `match`
  を検証。9 テストすべて green。
- `crates/facade/tests/interop_onnx_internal_parity.rs`（**facade と
  `fandhe_ai_onnx_interop` の両方を意図的に import**）: AC1（facade 経由
  と内部クレート直接呼び出し〈`decode_model → build_graph → interp::run`〉
  の出力が `to_bits()` 完全一致であることを `model.onnx`・
  `slice_repro.onnx` で確認）・AC2（`onnx::proto::*` の struct リテラル
  ＋ `encode_model` で合成した壊れたモデル〈未対応 op `LSTM`・
  `data_type=999` の initializer・負 dims〉が `OnnxError::UnsupportedOp`／
  `UnsupportedDataType`／`InvalidModel` へ正しく写像されることを確認）・
  `Cast(to=FLOAT16)` の合成モデル出力が `OnnxValue::F16` になることを
  確認。6 テストすべて green。
- 正しさは AC1（bit 完全一致）・AC2（負例の型付き `Err`）で検証済み。
  移動・コピーのみで再計算を挟まない設計（`onnx_value_to_interp`／
  `interp_value_to_onnx` は move）のため bit 一致は構造的に成立する。

### 12.6 §6.3 制約の充足状況

- (a) 推論専用・ホスト CPU 実行のみ・autograd 未接続——doc comment
  （`crates/facade/src/interop/onnx.rs` モジュール冒頭）に明記。
- (b) 数値契約は REQ-7 判定式のまま・REQ-2 parity 非経由（`BackendOps`
  を一切参照しない）。
- (c) 学習可能化（`Tape`／`Var` への変換層）は未実装のまま。
- (d) `Value::F16` は素通し方針で確定（12.1 参照）。

### 12.7 スコープ外（実装しない・issue は起票しない）

- ONNX export（**#2018 で実装済み**。`OnnxModel::to_bytes`／`to_path`・
  `docs/facade-onnx-export-exposure-decision.md` §14）は本 issue の
  スコープ外だったが別 issue で公開済み。safetensors 側も #2019 で
  facade 公開が完了済み（本 issue とは別ファイル
  `docs/facade-safetensors-exposure-decision.md` §11 参照）。`Sequential`／
  `nn` → `ExportNode` 橋渡し・学習可能化・`BackendOps` 経由の GPU 実行化は
  引き続きスコープ外。
- 入力総バイト数／要素数の明示上限導入（§7 A03 の懸念事項。値の決定に
  承認が必要なため見送り。既存の fail-closed 境界〈`build_graph` の長さ
  整合検査〉のみで運用）。
- `OnnxModel::input_names` 等の追加アクセサ・`OnnxValue` の
  `#[non_exhaustive]` 化（承認文言に無いため見送り）。

## 13. 追補（イシュー #2079）: `sparse_initializer` の fail-closed 拒否

### 13.1 背景

`GraphProto` は `sparse_initializer`（onnx.proto3 tag 15）を宣言していな
かったため、`prost::Message::decode` がワイヤフォーマット仕様どおり
未宣言フィールドを無言スキップしていた。sparse initializer だけを持つ
テンソルは「最初から存在しない」ものとして扱われ、モデルはエラーなしで
構築されてしまう非対称があった
（`docs/tensor-core-sparse-complex-decision.md` §2 の記録事実・§9(a)
の引き継ぎ候補）。sparse テンソル自体は引き続き対象外（REQ-9）であり、
本追補は **存在検出のみ**（無言スキップの解消）を扱う。

### 13.2 変更内容

- `crates/onnx-interop/src/onnx/proto.rs`: `SparseTensorProto`（検出専用
  部分実装。`values`／`indices`／`dims` を宣言するが中身は解釈しない）を
  新設し、`GraphProto.sparse_initializer`（tag=15）を追加。本モジュールが
  宣言するメッセージ数は 7 から 8 になった。
- `crates/onnx-interop/src/onnx/graph.rs`: `GraphError::
  SparseInitializerNotSupported { tensor_name, count }` を新設。
  `build_graph` が `NoGraph` 検査の直後・dense initializer decode の前に
  非空検査を挿入し、`tensor_name` は先頭要素の `values.name`（非信頼入力
  のため空文字列もありうる）、`count` は総数を報告する。
- `crates/onnx-interop/src/onnx/export.rs`: `build_model_proto` は
  `sparse_initializer` を常に空のまま書き出す（内部 `Graph` は sparse を
  保持しない設計のため。`value_info` と同じ契約パターン）。

### 13.3 facade 公開面（`OnnxError` variant 9 → の追加。承認事項）

- `OnnxError::SparseInitializerNotSupported { tensor_name: String, count:
  usize }` を追加した（イシュー #2079 の受け入れ条件が variant 名まで
  明示していたため、それを根拠に実装した。前例: `UnsupportedLayer`
  〈#2037 承認事項 4〉と同じ扱い）。`OnnxError` は `#[non_exhaustive]`
  のため SemVer 非破壊。
- `map_graph_error`（`crates/facade/src/interop/onnx.rs`）に
  `GraphError::SparseInitializerNotSupported` → `OnnxError::
  SparseInitializerNotSupported` の明示 arm を追加した（`other =>` の
  `InvalidModel` 吸収へ落とさない。11.1 節の `UnsupportedDataType` と
  同じ判断）。
- 依存追加・新規 `unsafe`・spec 提案はいずれもなし。

### 13.4 追補（2026-09-22・codex-review 是正）: メモリ増幅対策

PR #2221 の codex-review（P0）指摘: §13.2 の `SparseTensorProto` が
`values`／`indices` を `TensorProto` 全体（`raw_data`・packed
`float_data`/`int64_data` を含む）として宣言していたため、`decode_model`
が §13.2 の非空検査に到達する**前**に非信頼入力の sparse payload を
構造体へ完全展開してしまい、巨大な payload によるメモリ枯渇（DoS）を
招く余地があった。是正内容:

- `decode_model`（`crates/onnx-interop/src/onnx/proto.rs`）は
  `ModelProto::decode` を呼ぶ**前**に、`prost::encoding` の公開
  プリミティブだけを使う bounded なワイヤスキャン
  （`prescan_sparse_initializer`）で `sparse_initializer`（tag=15）の
  存在だけを検出し、検出時は `ModelProto` を一切構築せず新設の
  `DecodeModelError::SparseInitializerNotSupported { tensor_name, count }`
  で拒否する（主対策）。
- `SparseTensorProto.values` は `TensorProto` 全体ではなく `name`
  （tag=8）のみを宣言した軽量型 `SparseTensorValueName` に縮小した。
  `indices`／`dims` はフィールド自体を削除し、prost の自動フィールド
  スキップに委ねる。これにより `ModelProto::decode` を直接呼ぶ経路
  （本クレート内テスト等）でも `raw_data` 等が展開されない
  （構造体側の多層防御。§13.2 の `build_graph` 検査自体は不変）。
- `crates/facade/src/interop/onnx.rs`: `decode_model` のエラー型変更
  （`prost::DecodeError` → `DecodeModelError`）に伴い `map_decode_error`
  を新設し、`DecodeModelError::SparseInitializerNotSupported` を
  §13.3 と同じ `OnnxError::SparseInitializerNotSupported` へ写像する
  （facade の公開面・payload は変更なし）。
- 受け入れ判定（`tensor_name`／`count`）・`OnnxError` の公開面・
  依存追加・新規 `unsafe`・spec 提案はいずれも変更なし。

### 13.4 検査位置が `build_graph` 単一である理由

`from_path`／`from_bytes` はいずれも `decode_model → build_graph` を
経由するため、`build_graph` に 1 か所だけ検査を置けば両入口とも自動的に
拒否される（facade 側に検証を複製・迂回しない契約。`crates/facade/src/
interop/onnx.rs` モジュール doc 参照）。

### 13.5 fixture の出自

`crates/onnx-interop/tests/fixtures/sparse_initializer.onnx`（95 bytes）
は本リポで合成したフィクスチャであり、他の `docs/spec` 由来 fixture と
異なる（`tests/fixtures/README.md` に例外として明記）。`values.name=
"w_sparse"`・sparse initializer 1 件・dense 双子となる `Relu` ノード 1 件
を含む。生成方法・sha256 は同 README 参照。

### 13.6 テスト

内部クレート（`onnx_decode.rs`）に 6 テスト（存在検出・dense 併存・
`values=None` の fallback・対照〈sparse を除いた双子が成功〉・手書き
ワイヤバイト列での非循環検証・fixture ファイル経由）、export 側に 1
テスト（`sparse_initializer` が常に空で export される契約の固定）、
facade（`interop_onnx_import.rs`）に 4 テスト（`from_path`／`from_bytes`
経由の拒否・`Display` の tensor 名含有・`#[non_exhaustive]` ワイルドカード
`match` への追加）、facade-internal parity（`interop_onnx_internal_parity.
rs`）に 1 テスト（内部 `GraphError` と facade `OnnxError` の payload 一致）
を追加した。

### 13.5 追補（PR #2221 codex-review P1 是正）: `onnx-interop::decode_model`
の戻り値型変更と互換性方針の関係

**指摘**: §13.4 の是正で `crates/onnx-interop/src/onnx/proto.rs::
decode_model` の戻り値型を `Result<ModelProto, prost::DecodeError>` から
`Result<ModelProto, DecodeModelError>` へ変更し、`GraphProto` へ
`sparse_initializer` フィールドを追加し、`GraphError`／`OnnxError` に
新 variant を追加した。AGENTS.md「公開 API 設計（P1/P2）」は「破壊的
変更・内部表現の公開 API への漏出は P1」と定めており、`onnx-interop` は
CLAUDE.md に「公開準備は完了済み・実 publish は次回リリースサイクル」と
記載された crates.io 公開予定クレートであるため、この戻り値型変更が
互換性方針違反にあたらないかの検討が必要との指摘。

**判断: 変更を維持する（撤回しない）。互換性方針違反ではない**。理由:

1. **`onnx-interop` は本 PR 時点で crates.io に一度も publish されて
   いない**（CLAUDE.md「crates.io 公開済みは 6 クレート」の列挙に
   `onnx-interop` は含まれず、「#1963 のユーザー承認を受けた 7 クレート
   目で、公開準備は完了済み・実 publish は次回リリースサイクル」との
   記載どおり、実際の `cargo publish` はまだ実行されていない）。
   `curl -H "User-Agent: ..." https://crates.io/api/v1/crates/fandhe-ai-
   onnx-interop` は HTTP `404`（`crate fandhe-ai-onnx-interop does not
   exist`）を返すことを 2026-09-22 実測で再確認した（`fandhe-ai-
   onnx-interop`／`fandhe-ai-interop` 名双方が未登録という 2026-09-14
   時点の実測〈2 節表〉から変わっていない）。crates.io 上に存在しない
   クレートの API に対して SemVer 上の「破壊的変更」は定義上発生しない
   （依拠する外部利用者が存在しない）。
2. **`facade`（唯一のサポートされる公開 API 面。`docs/compat-api-
   scope.md` §0）の公開 API・payload は本変更で一切変わらない**。
   `OnnxError::SparseInitializerNotSupported { tensor_name, count }` は
   §13.3（`d884fe41`）の時点で既に追加済みで、§13.4（本追補対象コミット）
   は `map_decode_error` という新設の**内部**関数を経由して同じ
   `OnnxError` variant・同じ payload へ写像するのみ（13.4 節末尾に記載
   済み）。facade 利用者（実際の外部利用者が想定される唯一の面）から
   観測できる挙動・型は変更前後で同一である。
3. `decode_model`（`onnx-interop` の `pub fn`）は Rust の可視性としては
   `pub` だが、`docs/compat-api-scope.md` §0 の整理（「技術的に `pub`
   であることと、利用者向けにサポートされる公開面であることは区別
   する」）と同じ考え方に立てば、facade を経由しない `tensor-core`／
   `autodiff`／`backend-*` の `pub` API と同様、`onnx-interop` の
   `pub` API も unpublished の間は互換性維持の対象外として扱える。
   本追補はこの整理を `onnx-interop`（unpublished 期間限定）へ明示的に
   適用する記録である。
4. **是正の目的は non-published 期間中に発見された DoS 脆弱性
   （§13.4 冒頭の codex-review P0 指摘）の是正**であり、変更を撤回して
   `prost::DecodeError` のみを返す旧シグネチャへ戻すと、`decode_model`
   の呼び出し元が「事前走査で拒否されたのか」「ワイヤ形式が壊れて
   いるのか」を区別できなくなり、facade 側の診断品質（`tensor_name`・
   `count` を含む `OnnxError::SparseInitializerNotSupported`）を保てない。
   撤回は同 P0 是正の価値を損なうため採用しない。

**今後の運用**: `onnx-interop` が実際に crates.io へ initial publish
された後は、本節の「unpublished のため互換性方針の対象外」という
理由づけは失効する。initial publish 以降の `decode_model` 等
`onnx-interop` の `pub` API 変更は、AGENTS.md の破壊的変更 P1 判定を
通常どおり適用する（本節はその適用除外を initial publish 以前に
限定する）。

### 13.6 追補（PR #2221 codex-review P2 是正）: `tensor_name` の
protobuf 後勝ちマージ・256 バイト上限の両経路統一

**指摘**: §13.4 の事前走査（`scan_sparse_tensor_bytes_for_values_name`・
`scan_tensor_bytes_for_name`）は `values`（tag=1）・`name`（tag=8）の
**最初の出現**を見つけた時点で即座に `return` していた。しかし protobuf
のワイヤフォーマット仕様では、同一メッセージ内で singular field
（`values`・`name` はいずれも singular）が複数回出現した場合は
**後勝ち**でマージされる（`prost::Message::merge` の実装）。このため、
悪意ある・不正な形式の入力で `sparse_initializer` 内に `values`／`name`
が複数回出現すると、`decode_model`（事前走査。層 1）が報告する
`tensor_name` と `ModelProto::decode` を直接呼ぶ経路（層 2。§13.4 末尾
参照）が `build_graph` へ渡す `tensor_name` とが食い違いうる。加えて、
事前走査は診断名を 256 バイトで切り詰めていたが、`build_graph` 側
（`g.sparse_initializer[0].values.name`）には同じ上限が無く、両経路の
診断 payload の契約が非対称だった。

**是正内容**:

- `scan_sparse_tensor_bytes_for_values_name`／`scan_tensor_bytes_for_name`
  （`crates/onnx-interop/src/onnx/proto.rs`）を、最初の出現で `return`
  するのではなく**全出現を走査し最後の出現を採用する**よう変更した
  （protobuf の後勝ちマージ規則に一致させる）。ある出現にフィールドが
  存在しない場合は以前の出現で得た値を保持する（マージ時にフィールド
  不在の出現が既存値を消すことはないため）。「出現順で最初の要素」
  判定（`GraphProto.sparse_initializer` は `repeated` フィールドのため
  Vec 要素そのものはマージされない。13.4 節・Cursor Bugbot 是正）は
  不変。
- 新設の `pub(crate) const SPARSE_TENSOR_NAME_DIAG_CAP: usize = 256` と
  `pub(crate) fn cap_sparse_tensor_diag_name(bytes: &[u8]) -> String`
  （`crates/onnx-interop/src/onnx/proto.rs`）へ 256 バイト切り詰め
  ロジックを一本化し、事前走査側（`scan_tensor_bytes_for_name`）と
  `graph::build_graph`（`crates/onnx-interop/src/onnx/graph.rs`。
  `values.name.as_bytes()` へ適用）の両方がこの共通ヘルパを経由する
  ことで、両経路の `tensor_name` payload を一致させた（診断契約の
  統一）。
- `crates/onnx-interop/tests/onnx_decode.rs` に 2 テストを追加した:
  `decode_model_sparse_tensor_name_follows_protobuf_last_wins_merge_on_duplicate_values_field`
  （同一 `SparseTensorProto` 内で `values` が複数回出現するケースで
  後勝ちが適用され、かつ `decode_model` と `ModelProto::decode` 直接
  呼び出しの結果が一致することを確認）・
  `decode_model_and_build_graph_agree_on_256_byte_diag_name_cap_for_long_name`
  （300 バイトの名前で `decode_model`（層 1）と `build_graph`（層 2）が
  同じ 256 バイト上限で切り詰め、`tensor_name` が一致することを確認）。
- 受け入れ判定（`tensor_name`／`count`）・`OnnxError`／`GraphError` の
  公開面・依存追加・新規 `unsafe`・spec 提案はいずれも変更なし。

## 14. 追補（イシュー #2077・2026-09-22）: `BackendOps` 経由の GPU 実行 opt-in

12.6(a) の「`BackendOps`／`Device` 非経由（GPU 実行にはならない）」は
**opt-in（既定 OFF）で解除済み**。`OnnxModel::run` は既定ではこの節の
記述どおり不変（bit 完全一致）のままだが、`fandhe_ai::
set_cuda_onnx_gpu_execution_enabled`／`set_metal_onnx_gpu_execution_enabled`
（プロセスワイド・既定 `false`）を明示的に有効化した場合のみ `BackendOps`
経由の device 実行を試みる。設計判断・op 別結線表・parity 契約・承認事項の
詳細は `docs/onnx-gpu-execution-decision.md` を正とする（本節は追補ポイン
タのみ）。

## 15. 追補（イシュー #2347・2026-09-28）: external data パス入力 import 入口を `from_path` へ公開済み

§6.3(a) の「要素数・総バイト数の上限設定を設計要件として追加検討する
必要がある」に対応する形で、`onnx-interop` 内部限定モジュール
`onnx::external_data`（`onnx::graph::build_graph_with_external_data`。
基点ディレクトリ `base_dir` を受け取り external data
〈`TensorProto.data_location`／`external_data`〉を fail-closed に検証・
読み込みする新入口）を実装した。`ExternalDataOptions::max_total_bytes`
（2026-09-28 ユーザー承認により既定 **64 GiB** へ改定。当初の 4 GiB
暫定値から更新）が確保前検査の上限として、`ExternalDataOptions::
max_external_files`（既定 4096。2026-09-28 ユーザー承認で正式な既定値として確定）が
distinct ファイル数（open／`fstat` 回数の有界化。A04。external data
ファイルのハンドルは 1 つずつ開いて閉じるため同時保持 fd 数はこの値に
依存しない〈PR #2348 codex P1 是正〉）の上限として機能する（詳細は
`docs/onnx-external-data-decision.md`）。

**facade 公開は 2026-09-28 にユーザー承認を得て実施済み**
（`docs/compat-api-scope.md` §5 の該当段落を解消）。新規メソッドの追加
ではなく、**既存 API `OnnxModel::from_path` を external data 対応へ
拡張**した（`std::fs::read` → protobuf デコード →
`build_graph_with_external_data`。基点ディレクトリはモデルファイルの
親ディレクトリ、オプションは `ExternalDataOptions::default()`）。
`OnnxModel::from_bytes` は従来どおり変更しておらず、external data を
持つモデルは従来どおり `OnnxError::InvalidModel` で拒否される（A6 の
不変条件。`crates/facade/tests/interop_onnx_internal_parity.rs::
facade_from_bytes_rejects_external_data_model_from_path_attempts_
resolution` で固定）。`from_path` が実際に external data を解決できる
ことの正例は `crates/facade/tests/interop_onnx_external_data.rs::
from_path_resolves_external_data_and_matches_manifest_reference`
（PyTorch dynamo exporter 生出力 fixture 使用）を参照。

**確保失敗の写像（2026-09-28・PR #2348 codex P0 是正）**: external data
の読み込みバッファ・復号先の確保を失敗可能化し、`onnx-interop` 内部の
新 variant `ExternalDataError::AllocationFailed` を facade では既存の
`OnnxError::Io`（`ErrorKind::OutOfMemory`）へ写像する（公開 variant の
追加なし。同じ `from_path` 内の `std::fs::read` による `.onnx` 本体の
確保失敗と同じ判別方法になる）。`from_path` は `ExternalDataOptions::
default()` 固定のため、facade 利用者が `max_total_bytes` を下げる手段は
`from_path` には無い（#2360 へ切り出し済み・実装済み。§16 参照。
詳細・ピークメモリ見積もりは `docs/onnx-external-data-decision.md`
4.3 節・7 節）。

**実行時・export 時の確保失敗の写像（2026-09-28・PR #2348 codex P0
是正 2 回目）**: `OnnxModel::run` が実行ごとに initializer を実行時値へ
複製する処理と `Constant` 属性テンソルの復号、`OnnxModel::to_bytes`／
`to_path` の export 用バイト列（initializer の `raw_data`・`Constant`
属性テンソルの複製・モデル全体の encode 結果）も失敗可能確保とした。
`onnx-interop` 内部の新 variant `InterpError::AllocationFailed`（`map_
interp_error`）・`ExportError::AllocationFailed`（`map_export_error`）は、
読み込み時と同じ既存の `OnnxError::Io`（`ErrorKind::OutOfMemory`）へ
写像する（公開 variant の追加なし）。既存の実行時 fallback
`OnnxError::Execution { message }` へ畳み込まない理由: 文字列しか持たず
資源不足を型で判別できないうえ、読み込み時（`Io(OutOfMemory)`）と実行時
で判別方法が分かれるため。`OnnxError::Io` の doc コメントへ対象経路を
追記した（doc のみの変更で公開 API 面は不変）。演算カーネルの出力確保は
一般の推論メモリとして対象外（`docs/onnx-external-data-decision.md`
4.3 節の洗い出し表）。

## 16. 追補（イシュー #2360・2026-09-29）: external data 読み込み予算の公開

`from_path` は既定予算（合計 64 GiB・distinct ファイル 4096）固定で、低
メモリ環境の facade 利用者が予算を下げられなかった（§15）。#2360 で次を
追加した（追加のみ・semver minor 相当）。

- **新規公開面 2 件**: `OnnxExternalDataLimits { max_total_bytes: u64,
  max_external_files: usize }`（`#[non_exhaustive]`・`Clone`／`Copy`／
  `Debug`／`PartialEq`／`Eq`・`Default`）と
  `OnnxModel::from_path_with_limits(path, &OnnxExternalDataLimits)`。
  `from_path` は既定値の `from_path_with_limits` へ委譲する（経路 1 本・
  挙動不変・既定値不変）
- **内部型は非露出**: 内部 `ExternalDataOptions` は再エクスポートせず
  private `to_internal()` で変換する（`OnnxExportOptions` と同型）。
  `api_surface.rs` の内部型名検査に `ExternalDataOptions`／
  `external_data::` を追加したため、公開型名にこれらの部分文字列を含め
  られない（`OnnxExternalDataLimits` はこの制約による命名）
- **値は無検証で素通し**: 上げる指定も含めクランプしない（未承認の挙動
  変更を避ける）。上げるとピーク（最悪でおよそ 2 倍。
  `docs/onnx-external-data-decision.md` 4.3 節）が増え、確保後の OOM
  という残存リスクは消えない。`0` は fail-closed 側（非ゼロ長 external
  テンソル／external 参照が 1 件でもあれば拒否）
- **エラー写像**: `OnnxError` の variant 追加なし。予算超過
  （`TotalSizeLimitExceeded`／`TooManyExternalFiles`）は既存 catch-all の
  `InvalidModel { message }`、確保失敗は従来どおり `Io(OutOfMemory)`
- **ガード**: `api_surface.rs` の承認範囲を 10 → 12 件、内部型名禁止
  リストを 10 → 12 件へ更新し、負例（内部型のシグネチャ露出・`pub type`
  別名・`pub use` 再エクスポート）と到達性テストを追加
- **テスト**: `tests/interop_onnx_external_data_limits.rs`（疎ファイルの
  巨大テンソルが下げた予算で確保前に拒否・ファイル数超過・境界値・
  `from_path` と既定予算版の一致）、`interop_onnx_internal_parity.rs`
  （既定値ドリフトガード）、`map_graph_error_tests`
- **スコープ外（据え置き）**: 既定値の変更・`run` ごとの initializer
  複製の廃止・facade の Windows 対応
