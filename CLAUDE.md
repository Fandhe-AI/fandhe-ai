# CLAUDE.md

## Overview

Rust 製 AI/ML ライブラリの実装リポジトリ（v2）。Burn 依存を排した**完全自作コア**（テンソル・autodiff・演算グラフ／カーネル融合機構・計算カーネル・バックエンド抽象層）で実装する。仕様の正本は [Fandhe-AI/fandhe-ai-spec](https://github.com/Fandhe-AI/fandhe-ai-spec)（`docs/spec` submodule）にあり、本リポでは編集しない。本リポジトリ自体は **public** で、CI は GitHub ホステッド `ubuntu-latest` が既定（self-hosted は ai-review の専用 runner と `gha-light-public` の限定例外のみ。再導入は `runner-policy` ジョブが fail-closed で検知する。詳細 → `.claude/rules/ci.md`）。仕様 submodule（`docs/spec`）と旧実装（v1）は private を維持する（README「位置づけ」節）。

- クレートは `crates/<name>`（名称はディレクトリ名であり変更しない。一覧は `Cargo.toml`・`ls crates/`）。**`facade` が唯一のサポートされる公開 API 面**であり `tensor-core`・`autodiff`・`backend-*` は内部クレート（範囲の正は `docs/compat-api-scope.md` §0）。`docs-site` は開発者・CI 専用の SSG（`publish = false`）、`hf-hub` は facade の公開 API だけを使う補助クレート（§0 の限定例外。`docs/hf-hub-integration-design.md` §9・§10）、`backend-rocm` は ROCm の雛形（実機 parity は未実測のまま所有者判断で公開。`docs/backend-rocm-hip-ffi-decision.md`）
- crates.io へ公開するのは `publish = true` の 9 クレートで、`[package] name` は `fandhe-ai` prefix 付きの公開名（`docs/crates-io-naming-decision.md`）。`guardrail`・`self-repair`・`bench-harness`・`docs-site` は非公開。facade からの ONNX import／export・safetensors save／load の公開範囲は `docs/facade-onnx-import-exposure-decision.md`・`docs/facade-onnx-export-exposure-decision.md`・`docs/facade-safetensors-exposure-decision.md` を正とする
- crates.io への公開は `.github/workflows/release.yml` 1 本（workflow_dispatch・Trusted Publishing で長期トークンは使わない）。新規クレートの初回公開は `release.yml` では行えず所有者の手順（`docs/crates-io-publishing-order.md` §9.6）による。手順・版数運用・公開履歴の正は同 §9〜11・`.claude/rules/ci.md`
- 依存は許容 12 区分のみ・`=x.y.z` 完全固定。禁止リスト（`burn` 系・`cubecl`・`candle`・`tch`・`ndarray`）は CI で機械検査（`.claude/rules/deps-policy.md`）
- バックエンド切替は feature フラグなしの cfg ベース（PoC-v2-5 実証構成）

## Repository Structure

```
fandhe-ai/
├── CLAUDE.md                # 本ファイル
├── README.md                # 開発環境構築・実装方針の要点
├── LICENSE-APACHE           # Apache License 2.0 全文（MIT/Apache-2.0 デュアルライセンス）
├── LICENSE-MIT              # MIT ライセンス本文（同上）
├── Makefile                 # 薄い入口のタスクランナー（make help で一覧。処理の定義は scripts/ 側。規約は .claude/rules/makefile.md）
├── lefthook.yml             # git hooks（rustfmt-check・secrets-guard・commit-msg。CI と重複する clippy・test は置かない）
├── .editorconfig            # インデント・改行規約
├── Dockerfile / compose.yaml # 環境非依存の開発コンテナ（CPU バックエンドのみ）
├── skills-lock.json         # 導入スキルのハッシュ管理（npx skills）
├── Cargo.toml               # workspace 定義（許容直接依存を =x.y.z 固定。deps-policy.md）
├── Cargo.lock                # 依存解決の完全固定（deps-policy.md）
├── rust-toolchain.toml       # toolchain 単一真実源（stable + rustfmt/clippy。rust-base-ci 前提）
├── deny.toml                 # cargo-deny 設定（licenses 許可リスト・sources = crates.io 限定〈TASK-1.3〉+ advisories / bans）
├── guardrail.toml             # guardrail 判定閾値の確定設定（TASK-4.3c。default プリセット）
├── crates/                  # 各クレート（役割は Overview、一覧は `ls crates/`）
├── scripts/
│   ├── lib.sh / help.sh / setup.sh / rustup.sh / hooks.sh / lint.sh / deny.sh / doc-warnings.sh # Makefile の入口が呼ぶ共通ヘルパーと環境構築・品質チェック
│   ├── build-cross.sh / build-no-cuda.sh / check-cross.sh / test-ignored.sh / bench-harness.sh / ci-checks.sh # 同上（クロスビルド・実機テスト・計測・CI 共用検査の一括実行）
│   ├── ci-detect.sh         # ci.yml 各ジョブの detect ステップ（Cargo.toml 有無・PR が docs のみなら cargo 系を省く）
│   ├── ci-prune-target.sh   # ci.yml の target キャッシュ保存前に workspace メンバー成果物を削除（依存 crate の成果物のみ残す。CI 専用）
│   ├── check-forbidden-deps.sh # 依存禁止リストの検査ロジック（ci.yml・Makefile 共用。TASK-1.2）
│   ├── check-fixture-locks.sh # テスト fixture の独立 crate の Cargo.lock と path 依存先の版のずれを `cargo metadata --locked` で検知（ci.yml の deps-forbidden ジョブ・Makefile 共用）
│   ├── check-rocm-absent.sh # ROCm 非搭載の fail-closed 検査（probe／assert／self-test。ci.yml の build-no-cuda-toolkit・verification-gates ジョブ・build-no-cuda.sh 共用）
│   ├── check-workflow-runner-policy.sh # self-hosted runner 逆戻り防止の fail-closed 契約検査の呼び出し面（ci.yml・Makefile 共用）
│   ├── check-workflow-runner-policy.py # 同検査の本体（python3 標準ライブラリのみの自前 YAML サブセットパーサー方式。追加依存なしで表記トリック迂回を遮断）
│   ├── tally-compat-tracker.py # 追跡表 docs/compat-matrix-ari-tracker.md の形式検査と行別残件の集計（python3 標準ライブラリのみ・--self-test つき・CI 非接続。手動実行）
│   ├── run-verification-gates.sh # AI 自律メンテナンス検証 4 ゲート（build/test/clippy/bench）の実行ロジック（ci.yml・Makefile 共用。TASK-6.1c）
│   ├── run-guardrail-regression.sh # guardrail 2 層検証ロジック（ci.yml・schedule 共用。TASK-6.1a）
│   ├── report-guardrail-schedule-result.sh # schedule 定期実行失敗時の Issue 起票・復旧クローズ（TASK-6.1b）
│   ├── report-clippy-nocache-schedule-result.sh # キャッシュなしフルビルド clippy 定期検証の失敗時 Issue 起票・復旧クローズ
│   ├── testdata/             # 上記の self-test 用固定 fixture
│   └── bench/
│       ├── oss-gemm-compare/ # CPU GEMM OSS 直接比較ハーネス（本体 workspace 外の独立 Cargo パッケージ。matrixmultiply・gemm crate）
│       ├── gemm_bench_torch_mps_f16.py／gemm_bench_torch_mps_f32.py # PyTorch MPS 参照計測
│       ├── gemm_bench_torch_cpu_f32.py # PyTorch CPU f32 GEMM 参照計測
│       ├── gemm_bench_mlx_f32.py # MLX f32 GEMM 計測
│       └── framework-compare/parity_torch_truth.py # PyTorch GEMM の parity fail 要素を厳密真値と突合する診断専用ツール（`parity_dump_truth.py` 同型。`bench_py.py` と同じ入力・参照・複合判定を再現し c／線形 K・√K 形の救済表を出力。`--self-test` は torch 不在で torch 経路 skip）
├── .github/workflows/       # CI・ai-review・release・docs-site ほか（一覧は `ls .github/workflows/`、規約は `.claude/rules/ci.md`・`github-actions.md`）
├── site/                    # GitHub Pages 公開原稿（`nav.toml` + Markdown。`docs/spec` の内容は含めない）
├── .claude/
│   ├── agents/              # research / implement / testing / quality / docs / specialists（スペシャリスト skill の相談用 sub-agent。init-claude-specialist が生成）
│   ├── rules/               # 委譲・コーディング・依存・CI・セキュリティ等の規約
│   ├── skills/              # npx skills add で導入（skills-lock.json 管理）
│   ├── workflows/           # implement-issue-tree.js（skills への相対 symlink）
│   └── settings.json        # SessionStart / PostToolUse hooks
└── docs/
    ├── README.md            # docs/ 配下（設計判断記録・perf 実測記録・perf/logs 実測ログ）の注釈付き索引。doc の新設・追記に伴う索引更新は本ファイルに対して行い CLAUDE.md には書かない（CLAUDE.md から逐語移設）
    ├── perf/                # 性能実測・下限確定の記録群（`performance-floor-decision.md` ほか。GEMM 最適化の実測記録を含む。個々の doc の索引は `docs/README.md`）
    └── spec/                # 正本 submodule（fandhe-ai-spec。編集禁止）
```

## 委譲方針（必読）

main はコンテキスト消費を抑えるため判断と統合に専念し、調査・実装・テスト・レビューは subagent へ委譲する。詳細は `.claude/rules/delegation.md`（調査・設計）・`delegation-impl.md`（作成・編集）を参照。

### model 配分

| 用途 | model |
|------|-------|
| 複雑な横断判断・アーキテクチャ設計 | opus または fable（fable は特に大規模設計・横断判断の最上位 tier） |
| 調査・生成・実装・レビュー | sonnet |
| 機械的集計・lint・ドキュメント更新 | haiku |

## Sub-agents

| カテゴリ | subagent_type | 担当 | model |
|---------|---------------|------|-------|
| research | explorer | コードベース・docs/spec 横断調査（読み取り専用） | sonnet |
| research | reference-researcher | cudarc/CUDA・objc2/Metal・safetensors/ONNX 等の外部仕様調査 | sonnet |
| implement | core-builder | `tensor-core`・`autodiff`・workspace 骨格・`facade`（composition root・compat API 層） | sonnet |
| implement | backend-builder | `backend-cpu`・`backend-cuda`・`backend-metal`・`backend-rocm`・数値一致回帰テスト | sonnet |
| implement | interop-builder | `onnx-interop`（safetensors / prost 自前取り込み）・`hf-hub`（HF Hub 連携） | sonnet |
| implement | runtime-builder | `guardrail`・`self-repair`・`bench-harness` | sonnet |
| testing | test-runner | テスト実行・追加・失敗解析（実機依存は `#[ignore]` 分離） | sonnet |
| testing | bench-runner | ベンチ計測・性能回帰検出（5 回計測中央値・読み取り専用） | sonnet |
| quality | reviewer | コードレビュー（spec 突合・読み取り専用） | sonnet |
| quality | security-auditor | OWASP Top 10・unsafe・ライセンス監査（読み取り専用） | sonnet |
| quality | linter | fmt / clippy / frontmatter lint の機械的実行 | haiku |
| docs | docs-writer | CLAUDE.md・README・license-matrix 等の更新 | haiku |

## Rules

| ファイル | 内容 |
|---------|------|
| `.claude/rules/delegation.md` | 調査・設計フェーズの委譲原則・パスベース切り替え |
| `.claude/rules/delegation-impl.md` | 作成・編集フェーズの委譲マッピング・実装フロー標準 |
| `.claude/rules/coding-rust.md` | 完全自作コア方針・cfg ベースバックエンド・FMA 契約統一・品質基準（`crates/**/*.rs`・`crates/**/*.metal`・`scripts/bench/**/*.rs` の編集時のみ読み込み） |
| `.claude/rules/deps-policy.md` | 許容依存 12 区分（本体直接依存は第 1〜8・第 10〜12 区分）・`=x.y.z` 完全固定・禁止リスト・ライセンス要件（`Cargo.toml`・`Cargo.lock`・`deny.toml`〔独立ハーネスのものを含む〕・依存検査スクリプト・`docs/license-matrix.md` の編集時のみ読み込み） |
| `.claude/rules/ci.md` | **CI は GitHub ホステッド（`ubuntu-latest`）既定**（self-hosted の例外は別枠の 2 つだけ: ai-review の review ジョブ〔codex・antigravity ほか〕と、ai-review の gate / preflight / post_feedback および軽量の job の `gha-light-public`〔承認済み 2026-12-09・2026-12-10〕）・fork PR 対策・timeout 必須・SHA 固定・fail-closed 集約（`.github/workflows/**`・runner 方針の検査スクリプト・`scripts/check-fixture-locks.sh`・`rust-toolchain.toml` の編集時のみ読み込み。ai-review・release・main-red-notify の各 workflow の節は `ci-ai-review.md`・`ci-release.md`・`ci-main-red-notify.md` へ分け、その workflow の編集時だけ読み込む） |
| `.claude/rules/ci-ai-review.md` | CI 規約（ai-review）（`.github/workflows/ai-review.yml`・`.github/ai-review/prompts/review.md` の編集時のみ読み込み） |
| `.claude/rules/ci-release.md` | CI 規約（release.yml）（`.github/workflows/release.yml` の編集時のみ読み込み） |
| `.claude/rules/ci-main-red-notify.md` | CI 規約（main-red-notify.yml）（`.github/workflows/main-red-notify.yml` の編集時のみ読み込み） |
| `.claude/rules/security.md` | OWASP Top 10・秘密情報混入防止・自己修復ループのガードレール |
| `.claude/rules/japanese-style.md` | 日本語出力スタイル |
| `.claude/rules/conventional-commits.md` | Conventional Commits 詳細規約（`--no-verify` 禁止） |
| `.claude/rules/makefile.md` | Makefile は薄い入口・scripts/ の規約・ターゲット追加時の手順（`Makefile`・`scripts/**` 編集時のみ読み込み） |
| `.claude/rules/github-actions.md` | ワークフローの発火条件・必須チェック・ジョブ追加チェックリスト・キャッシュ方針（上限 10GB・main 限定保存・キー設計・サイズ）・計測方法（`.github/workflows/**` 編集時のみ読み込み） |
| `.claude/rules/git-hooks.md` | lefthook 編集ルール（pre-commit は通常コミットで 1 秒未満・CI と重複する検査は置かない・明示的な例外）。`lefthook.yml` 編集時のみ読み込み |
| `.claude/rules/code-comment-style.md` | コメント規約（役割・契約・理由を短く。経緯は書かない）（`**/*.rs`・`**/*.ts` 等のソース〔glob は frontmatter〕の編集時のみ読み込み） |
| `.claude/rules/out-of-scope-tracking.md` | 実装対象外の追跡規約（スコープ外事項を放置しない） |
| `.claude/rules/core-guardrails.md` | 常時ロード。依存禁止リスト・`=x.y.z` 固定と人間承認・ライセンス要件・完全自作コア方針（`deps-policy.md`・`coding-rust.md` から節ごと移した。依存や方針の相談だけでも守る） |
| `.claude/rules/context-budget.md` | context 予算（CLAUDE.md・`paths:` の無い rules・agents の上限と、書き足すときの原則） |
| `.claude/rules/specialist-delegation.md` | スペシャリストの専門領域の相談は該当 sub-agent へ委譲する（init-claude-specialist が生成） |

### paths 付き rules を作業前に読む（自動ロードされない場面の索引）

- Rust のコードの設計・実装・レビューの前（`.rs` を開く前）は `.claude/rules/coding-rust.md` を読む
- 依存の追加・更新・採否の検討の前（`Cargo.toml` を触る前）は `.claude/rules/deps-policy.md` を読む
- CI・runner・ワークフローの設計や self-hosted の可否の検討の前は `.claude/rules/ci.md`（個別の workflow は同 `ci-ai-review.md`・`ci-release.md`・`ci-main-red-notify.md`）を読む

## Current Skills

`npx skills add` で導入済み（`skills-lock.json` 管理。更新は update-external.yml が自動追従）。

- **Git/GitHub 運用**: create-commit・create-pr・create-issue・create-issue-tree・update-issue-tree
- **実装フロー**: create-plan・implement-issue・implement-issue-tree・implement-review・implement-review-pr
- **ドキュメント**: update-docs・comment-code
- **スキル管理**: init-claude・update-claude・contribute-skill・sync-skills-lock・init-claude-specialist
- **スペシャリスト**（Fandhe-AI/agent-specialist-skills）: engineer-architecture
- **技術リファレンス**: rust・nvidia-cuda・apple-silicon・amd-rocm・lefthook・editorconfig・commitlint・github-docs・make

## Specialist Agents

| subagent_type | model | effort | 対応 skill | 相談領域 |
|---------------|-------|--------|-----------|---------|
| engineer-architecture | sonnet | medium | engineer-architecture | アーキテクチャ（モジュールの境界と依存の向き・構成の選択・品質特性のトレードオフ・ADR・C4・段階的な移行・技術選定） |

## Conventions

- 日本語でやりとり・報告・コミット・PR を書く（`japanese-style.md`）
- Conventional Commits 厳守・`--no-verify` 禁止（`conventional-commits.md`）
- 依存の追加・更新、ガードレール閾値・テスト許容誤差の変更はユーザー承認必須
- `docs/spec/`（正本 submodule）は編集しない。仕様変更は spec リポ側で対応する
- implement-issue は計画のユーザー承認後に実装する
- スコープ外事項は `out-of-scope-tracking.md` の規約に沿って Issue で追跡する
- `docs/` の doc 新設・イシュー別追記は**各 doc 本文と `docs/README.md`（索引）へ書き、CLAUDE.md には書かない**。CLAUDE.md は毎セッション自動ロードされるため、イシュー別の履歴を積むとコンテキストを圧迫する（`.claude/rules/` も同様に自動ロードされるので規約以外を置かない）

## hooks（settings.json）

- **SessionStart** / **PostToolUse**（Edit|Write で `.rs` に rustfmt）は `.claude/settings.json` を参照
