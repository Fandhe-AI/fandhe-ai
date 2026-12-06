# `nn::Module` trait と `ModuleList` の facade 公開設計判断記録（#2132）

イシュー #2132「`nn::Module` trait と `ModuleList` の facade 公開設計判断記録」。親 #2131（Phase 5「PyTorch／TF 置き換えの API 網羅」5-A 基盤）。後続 #2133（実装）の前提となる。

本ドキュメントは **コード変更を伴わない設計記録**を成果物とする。`crates/**`・`CLAUDE.md`・`docs/spec/`（正本 submodule）・`Cargo.toml`／`Cargo.lock`・tolerance／baseline・ガードレール閾値・CI／hooks はいずれも変更しない。

基準コミット: `ae3e0fe0`（本ブランチ作成時点の `origin/main`。2026-09-22）。

## 0. 結論・段階

本イシューは docs のみ・**段階 0**（facade 公開面は不変）。

> **2026-09-29 追記**: 本節は #2132 当時の記述である。#2338 で承認済み、#2394〜#2402 で実施済み（段階 0 は解除）。承認と実施のまとめは §22 を参照。

`nn::Module` trait は `dyn Module` として object safe である（§3。`ModuleList` が既に `Vec<Box<dyn Module>>` を保持してコンパイル・テスト済みのため実証済み）。しかし **#2133 が想定する「素の再エクスポート」（`pub use fandhe_ai_autodiff::nn::{Module, ModuleList}`）は、REQ-12 以前に「ユーザー定義層を facade だけで書けるようにする」という目的自体を満たさない**（§1.3）。理由は `Module::forward` が生の `fandhe_ai_autodiff::Tape` を引数に取り、facade 利用者は `fandhe-ai` のみの依存では `impl Module for MyLayer` を書けないためである。

推奨案は **案 B**（facade 独自の薄い `Module` trait と `ModuleList`／`Sequential` コンテナを新設し、内部型・`BackendOps`・生 `Tape` を一切露出しない構成。§5・§6）。ただし採否・実装形は承認事項（§10）であり、本 doc では決定しない。**#2133 の実装形は本 doc の承認結果に従って再確定する必要がある**（本イシューでは #2133 を編集しない。申し送りは PR 本文と summary に記す）。

## 1. 背景

### 1.1 要件（受入基準の構造化要約）

PyTorch の `nn.Module` サブクラス相当（ユーザー定義層）を facade から扱えるようにするための設計判断記録を作る。成果物は次を満たす:

1. `nn::Module` trait の object safety（`dyn Module` が成立するか）を確認して記録する
2. sealed vs open の判断基準（trait 拡張・required method 追加の後方互換リスク）を明記する
3. `ModuleList`／内部 `Sequential` を facade へ再エクスポートするか・別 API へ統合するかの方針を確定（推奨案と承認事項として提示）する
4. crates.io 出荷済み `fandhe-ai =0.9.0` の既存公開メソッド（`set_parameter`／`named_parameters` 等の defaulted メソッドを含む）との互換性を表で示す
5. 「背景・設計案・承認事項」構成で書く

契約（イシュー共通）: 0.9.0 公開 API 非破壊／依存追加・新規 `unsafe`・facade 公開面拡張・spec 提案はユーザー承認事項として列挙し承認前に実施しない／`nn::Module` 実装本体の変更と required method の新規追加はスコープ外。

### 1.2 解決する課題

現状、facade（`fandhe_ai`）利用者がモデルを組む手段は `compat::Sequential::add_*`（Linear・活性化・Conv・Norm・Pooling 等の閉集合ビルダー）のみで、`Var` 演算を自由に組み合わせた独自層を定義し、コンテナに積む経路が存在しない。内部クレート `fandhe_ai_autodiff::nn` には `Module` trait・`ModuleList`／`Sequential`（#1759）が実装済みだが、facade は意図的に非公開としてきた（`crates/autodiff/src/nn/container.rs` モジュール doc「facade への非公開」・`crates/facade/src/nn/rnn.rs` doc「`Module` trait: … `BackendOps` を露出させずには到達できない（REQ-12）」）。本 doc はその非公開判断を再検討し、公開形を確定するための材料と推奨を記録する。

### 1.3 調査で判明した決定的な構造制約

- `Module::forward<'t>(&self, tape: &'t Tape, input: &Var<'t>)`（`crates/autodiff/src/nn/module.rs:81`）の `Tape` は**生の `fandhe_ai_autodiff::Tape`** である
- facade の `Tape` は newtype `pub struct Tape(pub(crate) fandhe_ai_autodiff::Tape)`（`crates/facade/src/lib.rs`）で、生 `Tape` は再エクスポートしない（REQ-12。`crates/facade/tests/api_surface.rs::facade_does_not_reexport_tape_or_backend_ops`〈:70〉・`compat_public_functions_do_not_accept_raw_autodiff_tape_argument`〈:164〉が機械固定）。`Var<'t>` のフィールド `tape: &'t Tape` は private でアクセサなし（`crates/autodiff/src/var.rs:109-110`）
- Rust の `impl Trait for T` はメソッド引数型を明示記述しなければならないため、**`fandhe-ai` のみに依存する利用者は、素の `pub use fandhe_ai_autodiff::nn::Module` では `impl Module for MyLayer` を書けない**（生 `Tape` を名指しできない）。`fandhe-ai-autodiff` を直接依存に足せば書けるが、それは `docs/compat-api-scope.md` §0 のサポート境界外
- したがって #2133 本文が想定する「`pub use autodiff::nn::{Module, ModuleList}` の素の再エクスポート」は、REQ-12 以前に「ユーザー定義層」という目的自体を満たさない。これが本 doc の可否判断の核であり、#2133 の実装形は本 doc の承認結果に従って再確定する必要がある

## 2. 現状のコード事実（基準コミット `ae3e0fe0`）

| 事実 | 出典 |
|---|---|
| `pub trait Module` は supertrait なし・sealed なし。required method は `forward` の 1 件のみ。他はすべて defaulted | `crates/autodiff/src/nn/module.rs:79-595` |
| defaulted メソッド: `forward_host(&dyn BackendOps, &Tensor<f32>)`〈:107〉・`supports_forward_host`〈:145〉・`as_linear`〜`as_transformer_encoder_layer`（`_mut` 込み。戻り値は `Option<&Linear>` 等の内部型）〈:159-317〉・`as_relu`〈:330〉・`is_pooling`〈:343〉・`set_training`〈:368〉・`training`〈:374〉・`named_parameters`〈:393〉・`set_parameter`〈:429〉・`state_dict`〈:440〉・`load_state_dict`〈:510〉 | 同上 |
| `forward_host` の doc は「`fandhe-ai-autodiff` は crates.io 公開クレートであり、本メソッドは非破壊拡張（デフォルトメソッド追加。外部実装者の既存 `impl Module` を壊さない）」と明記 → 内部 trait は既に **open + defaulted 限定拡張**の運用 | `module.rs:93-100` |
| `ModuleList { modules: Vec<Box<dyn Module>>, training: bool }` が存在しコンパイル済み → **object safety は実証済み**。`Sequential { inner: ModuleList }`・`Sequential::add<M: Module + 'static>`〈container.rs:250〉 | `crates/autodiff/src/nn/container.rs:59,218,250` |
| `dyn Module` に `Send`／`Sync` 境界なし（`Box<dyn Module>` は `Send` でない） | 同上 |
| `container.rs` doc「facade への非公開」: 「`Module` trait 自体が非公開のため使途がなく、`api_surface.rs` の走査対象を増やさない」 | `container.rs:25-29` |
| `nn/rnn.rs` doc: 「`Module` trait: … `forward_host`（`&dyn BackendOps` 引数を取る）は facade へ `BackendOps` を露出させずには到達できない（REQ-12）」として再エクスポート対象から除外（#1955） | `crates/facade/src/nn/rnn.rs` |
| facade `nn/mod.rs` の公開宣言は `pub mod rnn;` の 1 件のみ。`api_surface.rs::nn_mod_declares_only_rnn_submodule`〈:3323〉が完全一致で固定（`nn/mod.rs` へ何か足すと fail） | `crates/facade/src/nn/mod.rs`・`api_surface.rs:3320-3335` |
| `api_surface.rs` の ONNX 走査 `FORBIDDEN_INTERNAL_TYPE_SUBSTRINGS` に `"nn::Module"` が含まれる（走査対象は `src/interop/onnx.rs` のみ） | `api_surface.rs:1634,2111` |
| facade が再エクスポートする autodiff 型は `AutodiffError`／`Gradients`／`Var`／`LinearVars`／`VarHostView`／`QrVars`／`SvdVars` 等。`Linear`・`Conv2d`・`LayerNorm` 等の層型は非再エクスポート | `crates/facade/src/lib.rs:161-176` |
| `compat::Sequential::forward(&self, tape: &crate::Tape, …)` は facade `Tape` を取り、内部で `tape.0` を `nn::Sequential::forward` へ渡す。`layers()` は `pub(crate)` | `crates/facade/src/compat/sequential.rs:612,1044` |
| sealed trait の先例: `CastElement`（利用者が実装してはならない型境界。`f32`／`f64`／`i32`／`i64`／`bool` の 5 型に閉じる） | `docs/compat-api-scope.md:232` |
| 内部限定実装＋facade 公開は未承認のまま否定ガード固定の先例: custom autograd Function は §12.5 (b) 未承認（`Tape::custom` は内部クレート限定・facade `Tape` へ転送メソッドを追加しない限り到達不能） | `docs/autodiff-custom-function-decision.md` §12.5 |
| 純再エクスポート＋`Tape` 委譲メソッドの先例: `fandhe_ai::nn::rnn`（#1955。`Tape::rnn_forward_seq` 等は `&self.0` を渡すだけの薄い委譲） | `crates/facade/src/nn/rnn.rs`・`lib.rs:471-504` |
| `docs/compat-api-scope.md` §1.2／§1.3 に「ユーザー定義 Module」行は存在しない（Phase 5 #2131 は Tier 表とは別系統）。§5 に「#NNNN の設計記録は `docs/...` として完了した」形式の docs-only 完了記録の先例あり（#1652・#1775・#1962 等） | `docs/compat-api-scope.md` §1.2・§5 |
| 兄弟 issue: #2134（`named_modules`／`parameter_count`／`ModuleDict`／`summary` を autodiff trait へ defaulted 追加し facade `nn/mod.rs` で再エクスポート予定）・#2137（`freeze`／`set_requires_grad` 同型）・#2140（`nn::init` 再エクスポート）・#2138/#2139（hooks） | `gh issue view` |

## 3. object safety 確認

判定基準（Rust の object safety 規則）: (a) 型パラメータを持つメソッドがない（ライフタイムパラメータのみは可）、(b) `Self` を値で返す／受けるメソッドがない、(c) `where Self: Sized` が付いた required method がない、(d) 関連定数・関連型がない、(e) supertrait に `Sized` がない。

| メソッド | (a) | (b) | (c) | 判定 |
|---|---|---|---|---|
| `forward<'t>(&self, tape: &'t Tape, input: &Var<'t>) -> Result<Var<'t>, AutodiffError>` | ライフタイムのみ・可 | 値渡しなし | なし | OK |
| `forward_host(&self, ops: &dyn BackendOps, input: &Tensor<f32>) -> Result<Tensor<f32>, AutodiffError>` | なし | なし | なし | OK |
| `as_linear(&self) -> Option<&Linear>` 等（`_mut` 込み 8 種） | なし | 参照のみ | なし | OK |
| `set_training(&mut self, training: bool)`／`training(&self) -> bool` | なし | なし | なし | OK |
| `named_parameters`／`set_parameter`／`state_dict`／`load_state_dict` | なし | なし | なし | OK |

`Module` trait 自体に supertrait はなく `Sized` 境界も持たない。よって `dyn Module` は成立する。

実証根拠: `ModuleList { modules: Vec<Box<dyn Module>>, .. }`（`container.rs:59-60`）が既にコンパイル・テスト済み（`cargo test -p fandhe-ai-autodiff --lib container` を本判断記録作成時に実行し 13 件 pass を確認済み）。

既知事項:
- `dyn Module` は `Send`／`Sync` 境界を持たない。`Box<dyn Module>` はマルチスレッド共有を前提としない（DDP 等は別イシュー #1628 の対象）
- 既定で `'static`（`Sequential::add<M: Module + 'static>`。`container.rs:250`）

## 4. sealed vs open の判断基準

(a) **利用者が実装する trait は sealed にできない**。sealed trait は「利用者がこの型境界を実装してはならない」契約に使う（先例: `CastElement`。`docs/compat-api-scope.md:232`）。`nn::Module` は逆に「利用者が独自層として実装する」ことが目的であるため、sealed 化は目的と矛盾する。よって **`Module` は open trait**とする。

(b) **open trait の後方互換規則**（内部 `autodiff::nn::Module` は既にこの運用。`module.rs:93-100`）:
- **defaulted メソッド追加＝非破壊**（既存 `impl Module` を壊さない。`forward_host` 追加時〈#1028／#1760〉に確立済み）
- **required メソッド追加・既存シグネチャ変更・supertrait 追加は semver 破壊的変更である**。ただし `docs/compat-api-scope.md` §0（「`facade` が唯一のサポートされる公開 API 面であり `tensor-core`／`autodiff`／`backend-*` は内部クレート、これらを `facade` を経由せず直接利用することはサポート対象外」）の境界の下では、内部クレートの破壊的変更が一律不可という前提自体が成り立たない。先例として `Tape::new()`／`impl Default for Tape`（引数なし版）の削除という内部クレートの破壊的変更が、同じ REQ-9 2026-08-08 追記（内部クレート＝非サポート宣言）を根拠に許容されている（`docs/public-api-design.md:585`「この破壊は REQ-9 の 2026-08-08 追記…を根拠に許容するが、`!`／`BREAKING CHANGE:` 告知は省略しない」・`docs/fusion-graph-design.md` §1）。したがって本 doc が `Module` の required method 追加・既存シグネチャ変更を選択肢から外すのは crates.io 公開済みという事実そのものではなく、次の実質的な理由による: (i) `Tape::new()` の破壊時点では facade `Tape` newtype 経由が唯一の到達経路であり内部クレート直接利用が事実上存在しない構成だったのに対し、`fandhe-ai-autodiff` は crates.io 公開クレートとして誰でも `Cargo.toml` に直接追加でき `impl Module for Foo` を書ける（サポート対象外と宣言されていても技術的な破壊の影響範囲がゼロとは言い切れない）。(ii) 本イシューの契約（§1.1）が「`nn::Module` 実装本体の変更と required method の新規追加はスコープ外」と明記しており、autodiff 側 trait 自体の改修は #2132 のスコープ外である。(iii) 案 B は autodiff 側 trait を一切変更せずに REQ-12 を満たせるため、autodiff 側改修の当否そのものを判断する必要がない——この「変更不要で目的を達成できる」という関係が本 doc の推奨の実質的な決め手であり、破壊的変更が「不可能」だからではない
- 内部型を返す defaulted フック（`as_linear` 等）は、`fandhe-ai-autodiff` の `Module` trait 自体としては open trait のままであり、外部実装者が型システム上オーバーライドすることを妨げない（型システムで強制される禁止契約ではない）。ただし戻り値の内部型（`Linear` 等）は外部クレートから構築できないため、外部実装者が意味のある値を返すオーバーライドを書くことは実用上できない。本 doc がこれらのフックを facade trait 側へ持ち込まない根拠は、autodiff 側へ新たな禁止契約を課すことではなく、あくまで REQ-12（`BackendOps`・生 `Tape`・内部型の facade 非露出）適合のみである（§5 案 B）

(c) autodiff 側 `Module` trait のシグネチャ変更（例: `forward` の tape 引数を facade 互換の型へ差し替える）は §5 の案 E として比較したうえで、(b) に述べた実質的な理由——本イシューのスコープ契約（§1.1）が autodiff 側 trait 本体の変更を対象外としていること、および案 B が同変更なしで目的を達成できること——により選択肢から除外する。「crates.io 公開済みだから一律不可」という理由づけはしない（内部クレートの破壊的変更自体は `docs/compat-api-scope.md` §0 の境界の下で先例があり禁止されていない）。autodiff 側 trait 改修の当否そのものは本 doc のスコープ外の判断であり、必要になれば改めて別イシューでユーザー承認を得て検討する。

## 5. 公開形の案比較

判定軸: (1) 利用者が facade 依存のみで独自層を実装できるか、(2) REQ-12（`BackendOps`・生 `Tape` 非露出）適合、(3) 内部型露出の有無、(4) 0.9.0 非破壊、(5) 薄いラッパー原則（REQ-9）適合、(6) `api_surface.rs` への影響、(7) 新規 `unsafe` 要否。

| 案 | 内容 | 判定 |
|---|---|---|
| **A: 素の再エクスポート** | `pub use fandhe_ai_autodiff::nn::{Module, ModuleList, Sequential}` | (1) **不成立**（§1.3。生 `Tape` 引数のため利用者は `impl Module` を書けない）。`forward_host(&dyn BackendOps)`・`as_linear() -> Option<&Linear>` 等の内部型が facade 到達 trait の署名に露出し（2)(3) にも抵触。#1955（rnn）が `Module` を再エクスポート対象から明示除外した判断（§2 表）とも矛盾する → **不採用** |
| **B: facade 側 trait ＋ facade 側コンテナ**（推奨） | `fandhe_ai::nn::Module { fn forward<'t>(&self, tape: &'t fandhe_ai::Tape, input: &Var<'t>) -> Result<Var<'t>, AutodiffError>; }` を required とし、`named_parameters`／`set_parameter`／`state_dict`／`load_state_dict`／`set_training`／`training` を autodiff 側と同一意味論・同一命名の defaulted メソッドとして持つ薄い trait。`forward_host`・`as_*`・`as_relu`・`is_pooling` は載せない。`fandhe_ai::nn::{ModuleList, Sequential}` は `Box<dyn fandhe_ai::nn::Module>` を保持する facade 側の薄いコンテナ | (1) 成立（facade `Tape::var` と `Var` 演算だけで独自層を書ける）。(2)(3) 適合（内部型非露出）。(4) 適合（facade への追加のみ）。(5)(6)(7) は §6 で詳述 → **推奨候補** |
| **C: 案 A ＋ 生 `Tape` の再エクスポート／型エイリアス** | `pub type Tape = fandhe_ai_autodiff::Tape;` 等 | `Tape::new_with_ops` 等が到達可能になり REQ-12 違反・`facade_does_not_reexport_tape_or_backend_ops` 否定ガードと衝突 → **不採用** |
| **D: 段階 0 継続** | 非公開のまま | 親 #2131 の目的（ユーザー定義層）が未達のまま。比較基準線として記載 |
| **E: autodiff 側 `Module::forward` のシグネチャを facade 互換型へ改修** | `fandhe_ai_autodiff::nn::Module::forward` の `tape: &'t Tape` 引数を facade からも構築できる型（例: 抽象化した trait 境界・facade 側 newtype を autodiff が受け取れる形への逆依存）へ差し替え、`pub use` する | (1) 成立しうる（facade はそのまま素の再エクスポートで目的を達成できる可能性がある）。(2)(3) は改修内容次第。(4) は required シグネチャ変更のため semver 破壊的変更——ただし `docs/compat-api-scope.md` §0 の内部クレート境界の下で `Tape::new()` 破壊の先例（`docs/public-api-design.md:585`）があり「crates.io 公開済みだから一律不可」ではない。(7) 不要。**不採用の実質的理由**: (i) 本イシューの契約（§1.1）が `nn::Module` 実装本体の変更をスコープ外と明記しており、本 doc の決定範囲を超える。(ii) `autodiff` は `facade` に依存できない（依存方向の逆転は crate 分割の前提に反する）ため、facade 側の型を autodiff 側 trait のシグネチャへ直接持ち込むことはできず、実現には autodiff 側に facade 非依存の抽象境界（trait／ハンドル型）を新設する追加設計が要る。(iii) 案 B はこの改修なしで同じ目的を達成できるため、コスト・スコープ・影響範囲（autodiff 直接利用者・他の内部クレート呼び出し箇所すべて）の観点で劣後する → **不採用（内部抽象改修コストが見合わないため。「不可能」ではなく「案 B より高コストでスコープ外」）** |

## 6. 推奨案（案 B）の詳細

配置は `crates/facade/src/nn/{module.rs, container.rs}` 相当（既存 `crates/facade/src/nn/rnn.rs` と並列）。名前衝突なし（`compat::Sequential`〈`crate::compat::sequential`〉と `nn::Sequential`〈`crate::nn::container`〉はパスが異なる。内部クレート `fandhe_ai_autodiff::nn::Sequential` と `fandhe_ai_facade::compat::Sequential` が既にパスで区別されているのと同型。`container.rs:18-23`）。

defaulted メソッド（`named_parameters`／`set_parameter`／`state_dict`／`load_state_dict`／`set_training`／`training`）は autodiff 側と同じ意味論・同じ fail-closed 検証（`set_parameter` は未知キー・shape 不一致で型付き `Err`、`load_state_dict` は strict two-pass ＋ ベストエフォート・ロールバック方式――パス 1 で全キーを検証してから適用し、パス 2 の途中失敗時は既に適用済みのキーを逆順で元の値へ戻す。ロールバック自体が失敗した場合（外部実装が状態を持つ・非決定的挙動を返す等）は完全な原子性を構造的には保証しない。`module.rs:452-510` のドキュメンテーションコメントが正）を鏡写しにする方針とする。

`api_surface.rs` への波及（#2133 で必要になる見込み）:
- `nn_mod_declares_only_rnn_submodule`〈:3323〉の期待集合を `["rnn"]` → `["rnn", "module", "container"]`（または同等の構成）へ更新
- `nn_rnn_module_is_pure_reexport` は rnn 専用の純再エクスポート検査であり、facade 独自 trait を持つ `nn::module`／`nn::container` には適用できない。別途「facade trait の defaulted メソッド集合が承認済み集合と一致する」検査が必要
- ONNX 走査の `FORBIDDEN_INTERNAL_TYPE_SUBSTRINGS` の `"nn::Module"`〈:1634,2111〉は `src/interop/onnx.rs` 限定の走査のため当面非衝突だが、`fandhe_ai::nn::Module` という新規公開名との混同を避ける命名レビューが必要

**橋渡しの非対称性**（決めていない論点。§10 承認事項 4）: 組み込み層（autodiff `Module` 実装済み型）→ facade trait は facade 内で `tape.0` を渡せるため安全に実装可能。一方、facade 利用者の独自層 → autodiff コンテナ（`compat::Sequential` へ積む等）は `&fandhe_ai_autodiff::Tape → &fandhe_ai::Tape` 方向の変換が必要で、次のいずれかが要る（`.claude/rules/coding-rust.md` の unsafe 統制方針〈FFI 境界・CPU SIMD intrinsics 等の必要最小限に限定〉に従い、安全な代替が既にある `#[repr(transparent)]` ＋ unsafe 参照キャスト案は設計候補から除外する）:
1. `var` 系メソッドのみを持つ借用ハンドル型（例: `TapeRef<'t>(pub(crate) &'t fandhe_ai_autodiff::Tape)`）を新設（安全だが第 2 のハンドル型が増える）
2. 第 1 段では橋渡し自体を対象外とし、facade 側 `nn::Module` 実装層は facade 側 `nn::{ModuleList, Sequential}` の中でのみ完結させる（`compat::Sequential` との相互運用は行わない）

**実装形の確定（#2394・2026-09-29 承認事項 4）**: 案 1（借用ハンドル型・`unsafe` なし）を採用した。`fandhe_ai::TapeRef<'t>` を `crates/facade/src/lib.rs` に `pub struct` として直接定義し（`pub use` を通さないため `facade_does_not_reexport_tape_or_backend_ops` は不変）、公開メソッドは `var`／`var_from`／`var_no_grad` のみ、crate 外の入口は `From<&Tape>` のみ、crate 内の構築は `pub(crate) fn from_autodiff`（#2397 のアダプタ用）とした。#2395 の `forward` の第 1 引数は `&'t fandhe_ai::Tape` ではなく `TapeRef<'t>` になるため、§5・§6 の擬似コードとはこの点でずれる。固定するガードは `tests/api_surface.rs` の `tape_ref_public_surface_is_exactly_var_family`・`tape_ref_declared_once_with_crate_private_field`・`tape_ref_pub_fns_do_not_return_raw_tape`（自己テスト `collect_type_impls_detects_each_category`）。最終まとめは #2403。

利用例（擬似コード。実装は行わない）:

```rust
struct MyBlock { linear: /* 何らかの facade 層 */ }

impl fandhe_ai::nn::Module for MyBlock {
    fn forward<'t>(&self, tape: fandhe_ai::TapeRef<'t>, x: &fandhe_ai::Var<'t>)
        -> Result<fandhe_ai::Var<'t>, fandhe_ai::AutodiffError> {
        // tape・x のみで既存 Var 演算を合成する
        todo!()
    }
}
```

> 確定形（#2394・#2395）: 上記コード例の第 1 引数は確定形の `tape: fandhe_ai::TapeRef<'t>`
> （値渡しの借用ハンドル。§5・§6 の擬似コードの `&'t fandhe_ai::Tape` ではない）である。

## 7. 0.9.0 互換性表

| 公開面 | 案 B での扱い |
|---|---|
| `compat::Sequential::{set_training, train, eval, training, named_parameters, state_dict, load_state_dict, add_*, forward, predict, bind, …}` | 不変 |
| `fandhe_ai::nn::rnn`（`Rnn`／`Lstm`／`Gru` 等） | 不変 |
| root 再エクスポート群（`AutodiffError`／`Gradients`／`Var`／`LinearVars`／`VarHostView`／`QrVars`／`SvdVars` 等） | 不変 |
| autodiff 側 `Module` の defaulted メソッド（`set_parameter`〈#1752〉・`named_parameters`／`set_training`／`training`〈#1758〉・`state_dict`／`load_state_dict`〈#1752〉・`forward_host`／`supports_forward_host`〈#1028／#1760〉） | 本判断で一切変更しない |
| facade 新規公開面（`fandhe_ai::nn::{Module, ModuleList, Sequential}` 等） | **追加のみ**（semver minor 相当。既存公開面の削除・シグネチャ変更なし） |

## 8. 兄弟 issue との整合

- **#2133（実装）**: 想定形（素の `pub use`）は§1.3 の構造制約により再確定が必要。本 doc の承認結果（案 B の採否・橋渡し方式）を前提として実装形を決め直す
- **#2134／#2137**: 「`named_modules`／`parameter_count`／`ModuleDict`／`summary`」「`freeze`／`set_requires_grad`」を autodiff trait へ defaulted 追加し facade `nn/mod.rs` で再エクスポートする計画は、案 B 採用時には「autodiff trait への defaulted 追加」＋「facade trait 側 defaulted メソッドへの鏡写し追加」の 2 段構成へ読み替えが必要。**#2137 は前段（autodiff trait への defaulted 追加。`Module::freeze`／`set_requires_grad`／`requires_grad`）のみ実装済み**（`crates/autodiff/src/nn/module.rs`。`docs/autodiff-nograd-leaf-dinput-skip-decision.md`「実装記録（#2137）」参照）。facade 側鏡写しは本 doc §10 の承認（項目 1・2・6）待ちのまま未実施（#2137 分の鏡写しは #2400 で実施済み。§21 参照）
- **#2140**（`nn::init` 純再エクスポート）: `Module` trait に依存しない独立の再エクスポートのため非衝突
- **#2138／#2139**（hooks）: `Var`／`Tape` レベルで独立のため非衝突

## 9. スコープ外

- `nn::Module`（内部クレート `autodiff::nn::module`）実装本体の変更
- required method の新規追加
- `compat::Sequential` への `add_module` 追加（**#2398 で上書き**: 2026-09-29 ユーザー承認により公開入口 1 件として追加。§17）
- 組み込み層型（`Linear` 等）の facade 公開（別途承認が必要な独立の事項）
- GPU 専用カーネルの追加・変更

## 10. 承認事項（列挙のみ・実施しない）

1. 案 B の採否（または案 A／D の指名）
2. facade trait の defaulted メソッド集合（`named_parameters`／`set_parameter`／`state_dict`／`load_state_dict`／`set_training`／`training` の 6 件）と命名契約の踏襲
3. facade 側 `ModuleList`／`Sequential` の新設可否
4. 独自層 → autodiff コンテナ橋渡しの方式（§6「橋渡しの非対称性」の 2 択: 借用ハンドル型／第 1 段では対象外。unsafe 参照キャスト案は unsafe 統制方針により設計候補から除外済み）
5. #2133 本文の実装形更新
6. #2134／#2137 への鏡写し要件（facade trait 側への defaulted メソッド追加を伴う場合）

## 11. 出典

- `docs/compat-api-scope.md` §0・§5
- `docs/public-api-design.md`
- `docs/facade-onnx-import-exposure-decision.md`
- `docs/facade-safetensors-exposure-decision.md`
- `docs/autodiff-custom-function-decision.md` §12.5
- `crates/autodiff/src/nn/{module.rs, container.rs}`
- `crates/facade/src/{lib.rs, nn/mod.rs, nn/rnn.rs, compat/sequential.rs}`
- `crates/facade/tests/api_surface.rs`
- spec REQ-9／REQ-12（`docs/spec/archive/04-requirements.pre-behavior.md`）

## 12. facade 公開の保留記録（イシュー #2133）

イシュー #2133「`nn::Module` trait・`ModuleList` の facade 公開実装」の実装着手時
（2026-09-23・main HEAD `ea838b71`）に、`gh issue view 2133 --comments`・
`gh issue view 2132 --comments`（本 doc の対応 issue）・`gh issue view 2131
--comments`（親 issue）を確認したところ、いずれもコメント 0 件だった。PR #2230
（#2132 の設計記録 PR）に付いているのは github-actions（codex-review）による
自動レビューコメントのみで、リポジトリ所有者による §10 承認事項 1〜6 のいずれ
に対する明示的な承認コメントも存在しない。issue が起票されていること自体は
承認事項の承認にはならない（前例: #2063「facade: 高階微分 API の公開面追加」・
#2064「facade: custom autograd Function の公開面追加」も同様に未承認のまま
保留し、それぞれ PR #2208（`ef415e6d`）・PR #2212（`ea838b71`）で facade／
autodiff src を一切変更せず否定ガード＋保留記録 doc のみをマージした。同 doc
`docs/autodiff-higher-order-grad-decision.md` §15・`docs/autodiff-custom-
function-decision.md` §15 と本節は同型）。

#2133 本文が想定する形（案 A: `pub use fandhe_ai_autodiff::nn::{Module,
ModuleList}` の素の再エクスポート）は、§1.3・§5 で不採用と判定済みである
（`Module::forward` が生の `fandhe_ai_autodiff::Tape` を引数に取るため、
`fandhe-ai` のみに依存する利用者は `impl Module for MyLayer` を書けない）。
推奨案 B（facade 独自の薄い trait とコンテナの新設）も §10 で未承認のまま
であるため、案 A・案 B のいずれも実施できない。

自動運転（承認待ち不可）かつ判断は安全側に倒す方針、`docs/compat-api-scope.md`
§5（範囲拡張は経路 1／2 の承認必須）、`.claude/rules/security.md`（自己修復に
よる無断拡大禁止）に基づき、本イシューでは `crates/facade/src/**`（`#[cfg(doctest)]`
限定の非公開足場 1 件を除く）・`crates/autodiff/src/**` を一切変更せず、次の
否定ガード群を追加・拡充して「facade 未公開」状態を機械固定した:

- `crates/facade/tests/api_surface.rs::
  facade_does_not_reexport_nn_module_or_containers`（新規）: facade src の
  全 `pub use` 文の葉（[`collect_pub_use_leaves`]。ソース側・rename 前）を
  走査し、葉が `Module`／`ModuleList` である行、または葉が `Sequential` かつ
  パスに `fandhe_ai_autodiff`／`nn` を含む行を違反とする。別名再エクスポート
  （`as Layer` 等）もソース側の葉で判定するため検出できる。`compat/mod.rs` の
  `pub use sequential::{Sequential, SequentialVars};`（パスに
  `fandhe_ai_autodiff`／`nn` を含まない）は正当な既存形として許容する
- `crates/facade/tests/api_surface.rs::facade_declares_no_nn_module_items`
  （新規）: facade src に facade 独自の `trait`／`struct`／`enum`／`type`
  版の `Module`／`ModuleList` 宣言、または `struct Sequential`
  （`src/compat/sequential.rs` 以外）が可視性を問わず存在しないことを固定
  する。非公開 `use fandhe_ai_autodiff::nn::{..., Module, ...}`・
  `Box<dyn Module>` の型参照・`compat/sequential.rs` 自身の
  `pub struct Sequential` は正当な既存形として許容する
- `crates/facade/tests/api_surface.rs::
  compat_sequential_does_not_expose_module_add_methods`（新規）:
  `src/compat` 配下に `add_module`／`add_boxed`／`push_module` の `pub fn`
  宣言が存在しないことを固定する（§9 で `add_module` はスコープ外と明記
  済み）
- `crates/facade/src/lib.rs::NnModuleHoldDoctestGuard`（新規。
  `VarCustomHoldDoctestGuard`〈#2064〉と同型の正のプローブ 1 ブロック
  方式）: facade の全 `pub mod` を glob import したスコープへ、本 doctest
  内でのみ定義したローカル `__fandhe_nn_hold_probe::{Module, ModuleList}`
  を導入し、`fn __probe(_: &dyn Module, _: ModuleList, _: &Sequential) {}`
  を実際に書く。facade がどの経路（別名再エクスポート・trait 定義・
  `pub type` 別名・`nn::Sequential` の新設等）で `Module`／`ModuleList`／
  （`compat::Sequential` 以外の）`Sequential` という名前を公開しても、
  ローカル定義との glob 衝突により名前解決が曖昧になり（E0659 等）、
  エラーコードに依存せずコンパイルが失敗する。ドリフト検査（glob 対象
  集合の一致は `nn_module_hold_doctest_globs_all_pub_modules`、本文の固定
  文言 `NN_MODULE_HOLD_PROBE_BODY` との完全一致は `nn_module_hold_doctest_
  probe_body_matches_fixed_contract`）は `extract_var_custom_hold_doctest_
  guard_doc` を struct 名引数版 `extract_hold_doctest_guard_doc(content,
  struct_name)` へ最小限リファクタしたうえで共用する。既存の呼び出し側は
  `"VarCustomHoldDoctestGuard"` を渡すだけで挙動は不変であることを
  `custom_function_hold_doctest_*` の 2 テストが無変更のまま合格し続ける
  ことで確認済み

上記 3 件のソース走査ガードと doctest 1 件が実際に漏れを検出することは、
一時的な合成入力（コミットしない）で個別に確認済み: `src/nn/mod.rs` へ
`pub use fandhe_ai_autodiff::nn::{Module, ModuleList};` を追加すると
`facade_does_not_reexport_nn_module_or_containers` と `NnModuleHoldDoctestGuard`
doctest（`ModuleList` の glob 衝突・E0659）の両方が fail する。`src/lib.rs`
へ `pub use fandhe_ai_autodiff::nn::Module as Layer;`（別名再エクスポート）
を追加すると `facade_does_not_reexport_nn_module_or_containers` が fail する。
`src/nn/rnn.rs` へ `pub trait Module {}` を追加すると
`facade_declares_no_nn_module_items` が fail する。

既存 3 件のガード（`nn_mod_declares_only_rnn_submodule`・`nn_rnn_module_
reexports_exactly_expected_surface`・`facade_pub_use_leaves_are_not_
modules`）も #2133 の保留を部分的に担っていることを doc comment へ追記した
（`nn_mod_declares_only_rnn_submodule` は `nn::module`／`nn::container` の
無断新設を、`nn_rnn_module_reexports_exactly_expected_surface` は
`nn/rnn.rs` への `Module` 追加を、`facade_pub_use_leaves_are_not_modules`
は `nn` の別名モジュール再エクスポート一般形を、それぞれ fail-closed に
拒否する）。ロジック自体は変更していない。

承認取得後（経路 B）に実施する変更範囲（事前提示）:

- 案 B を採用する場合: `crates/facade/src/nn/{module.rs, container.rs}` を
  新設し、facade 独自の `nn::Module`（required は `forward(&self, &fandhe_
  ai::Tape, &Var)`。§10 承認事項 2 の defaulted 6 件を踏襲）と
  `ModuleList`／`Sequential` を置く
- `nn_mod_declares_only_rnn_submodule` の期待集合を `["rnn"]` から
  `["rnn", "module", "container"]`（または同等の構成）へ更新する
- defaulted メソッド集合（`named_parameters`／`set_parameter`／
  `state_dict`／`load_state_dict`／`set_training`／`training`）の一致検査を
  新設する
- 本 PR の否定ガード 3 件（ソース走査）と `NnModuleHoldDoctestGuard` を
  外すか、正ガードへ転換する
- facade だけに依存するユーザー定義層の最小 unit test を追加する
- 橋渡し方式（借用ハンドル型か、第 1 段では対象外か）は §10 承認事項 4 の
  承認結果に従う
- #2134／#2137 の鏡写し要件（§10 承認事項 6）は引き続き承認待ちのまま

本 PR のマージで #2133 は COMPLETED となる（前例 #2063・#2064 と同じ）。
承認取得後は本節の事前提示に基づき、新規イシュー（または #2133 の
reopen）で経路 B（公開実施）を別 PR で行う。

## 13. facade 公開の再追跡記録（イシュー #2338）

確認日時 2026-09-28・main HEAD `d1b2dd47`（`git checkout -B` 時点の
`origin/main`）。イシュー #2338「`nn::Module`・`ModuleList` の facade
公開が未実施のまま #2133 がクローズされた件を追跡し直す」の実装着手
時に、承認状況を再確認した。

### 13.1 確認結果（承認は存在しない）

`gh issue view` で #2131・#2132・#2133・#2338 のコメントを確認した:

| issue | コメント数 | 内容 |
|---|---|---|
| #2131（親） | 0 | ― |
| #2132（本 doc の対応 issue） | 0 | ― |
| #2133（実装。クローズ済み） | 1 | 所有者が付けた「未実施分は #2338 で追跡します」の定型コメント 1 件のみ。§10 承認事項への言及はなし |
| #2338（本イシュー） | 0 | ― |

PR #2230（#2132 の設計記録 PR）のコメント・レビューも確認した。
コメント 0 件・レビュー 5 件はすべて `github-actions`（codex-review）
による自動レビューで、所有者による明示的な承認コメントは存在しない。

§10 承認事項 1〜6 の状況は次のとおり、いずれも未承認のまま変わって
いない。

| # | 承認事項 | 状況 |
|---|---|---|
| 1 | 案 B の採否（または案 A／D の指名） | 未承認 |
| 2 | facade trait の defaulted メソッド集合（6 件）と命名契約の踏襲 | 未承認 |
| 3 | facade 側 `ModuleList`／`Sequential` の新設可否 | 未承認 |
| 4 | 独自層 → autodiff コンテナ橋渡しの方式 | 未承認 |
| 5 | #2133 本文の実装形更新 | 未承認 |
| 6 | #2134／#2137 への鏡写し要件 | 未承認 |

### 13.2 #2133 クローズの経緯（是正）

#2133 は「誤ってクローズされた」のではなく、PR #2233 によって
**意図的に** COMPLETED としてクローズされた。これは前例 #2063
（PR #2208）・#2064（PR #2212）と同じ運用（保留固定を機械的なガード
で完了させ、承認待ち事項は doc へ事前提示として記録したうえで issue
自体は閉じる）であり、本 doc §12 末尾にもその方針が明記されている。

実際の欠陥は運用そのものではなく、**この運用の結果として「facade
公開面拡張がユーザー承認待ちである」ことを追跡する open な issue が
残らなかったこと**である。#2338 はその追跡先として機能する。今後
同様の保留 PR で issue をクローズする際は、承認待ち事項を追う別の
open issue（今回でいう #2338）を残すか、親 issue（#2131）側に承認
待ち一覧を集約する運用が望ましい。

### 13.3 #2338 の AC3 と本 doc §1.3・§5 の矛盾

#2338 の受入条件 3（AC3）は「`Module`・`ModuleList` を facade へ
再エクスポートする」（案 A）という文言のままである。しかし本 doc
§1.3・§5 は案 A を **不採用**と判定済みである
（`Module::forward` が生の `fandhe_ai_autodiff::Tape` を引数に取る
ため、`fandhe-ai` のみに依存する利用者は `impl Module for MyLayer`
を書けない構造制約による）。

したがって、承認事項 1（§10）が承認された場合の実装形は AC3 の文言
どおりの素の再エクスポートではなく、**案 B**（facade 独自の薄い
trait とコンテナの新設。§5・§6）になる見込みである。本節はこの
矛盾を記録するのみとし、AC3 の文言を書き換えて「解消」する対応は
行わない（イシュー本文の編集は本 doc の対象外）。

### 13.4 保留固定の検証結果（HEAD `d1b2dd47` で合格）

§12 の否定ガード群が HEAD でも有効であることを、本イシューの実装
着手時に再実行して確認した（全件 pass）:

- `cargo test -p fandhe-ai --test api_surface`（`nn_module`／
  `facade_declares_no_nn_module`／`compat_sequential_does_not_expose_
  module_add`／`nn_mod_declares_only_rnn_submodule` を含む対象テスト
  群）: `facade_does_not_reexport_nn_module_or_containers`（+
  `_detects_each_category`）・`facade_declares_no_nn_module_items`
  （+ `_detects_each_category`）・`compat_sequential_does_not_expose_
  module_add_methods`（+ `_detects_offense`）・
  `nn_module_hold_doctest_globs_all_pub_modules`・
  `nn_module_hold_doctest_probe_body_matches_fixed_contract`・
  `nn_mod_declares_only_rnn_submodule` の計 11 件すべて pass
- `cargo test -p fandhe-ai --doc`: `NnModuleHoldDoctestGuard` を含む
  46 件の doctest すべて pass

1 件も fail していないため、ガードの退行是正は不要だった。

### 13.5 承認取得後に実施する変更範囲

§12 末尾の「承認取得後（経路 B）に実施する変更範囲」をそのまま参照
する（本節では重複して書かない）。本イシュー（#2338）でもコード
変更（`crates/facade/src/**`・`crates/autodiff/src/**`）は一切行わず、
`crates/facade/tests/api_surface.rs` の対象 3 テストの doc コメントへ
本節への参照を 1 行追記したのみである。

### 13.6 本 PR での #2338 の扱い

本 PR は #2338 を **close しない**。§13.2 で記録したとおり、
「承認待ち事項を追跡する open な issue が消える」という #2338 発生
の原因そのものを再発させないための判断であり、前例（#2063・#2064
→ #2133）の運用から意図的に外れる。PR 本文にもこの判断理由を明記
する。

**2026-09-29 追記**: 承認は同日に取得され、#2394〜#2402 で実施済み（§22）。#2338 は #2403 の PR マージ後に明示的に close する。

## 14. 実装記録（イシュー #2395）

`fandhe_ai::nn::Module`（required `forward` 1 件 + defaulted 6 件）を
`crates/facade/src/nn/module.rs` に新設した（#2338 承認事項 1・2・4）。

- **公開形**: `nn/mod.rs` に非公開 `mod module;` と `pub use module::Module;`
  を置く。`pub mod module;` にしないのは、`collect_public_module_paths` の集合
  （約 43 件の hold doctest の glob 一覧）と `nn_mod_declares_only_rnn_submodule`
  の期待値 `["pub mod rnn;"]` を不変に保つためである。`pub use` 経路の漏れは
  縮小した `facade_does_not_reexport_nn_module_or_containers` が固定する。
  #2396 のコンテナも同型（`mod container;` + `pub use`）で揃える。
- **`load_state_dict`**: crate 内非公開の借用ブリッジ `ParamBridge` が autodiff 側
  `Module` を実装し、autodiff の既定実装（two-pass・キー昇順適用・逆順ロールバック・
  ロールバック失敗時の部分適用エラー）をそのまま再利用する。意味論の一致が構造的に
  保証されコピーによるドリフトがない。`set_parameter` 既定のメッセージは
  autodiff 側と同一文字列で、in-crate テストが一致を固定する。
- **ガードの縮小**: `facade_does_not_reexport_nn_module_or_containers` は
  `src/nn/mod.rs` の `pub use module::Module;` 1 件だけを許容し（件数 1 のインベントリ
  つき）、`ModuleList`／nn 系 `Sequential` は従来どおり違反とする。
  `facade_declares_no_nn_module_items` は `src/nn/module.rs` の `trait Module` のみ許容する。
  `NnModuleHoldDoctestGuard` の probe から `Module` を外した（glob 衝突回避。`ModuleList`
  と `Sequential` は #2396 まで保留）。`compat_sequential_does_not_expose_module_add_methods`
  は不変（`add_module` は #2398）。
- **正ガード**: `facade_nn_module_trait_methods_match_approved_set`（required =
  `forward`・defaulted 6 件の完全一致）と `facade_nn_module_trait_signatures_hide_internal_types`
  （シグネチャに `fandhe_ai_autodiff`／`BackendOps`／裸の `Tape` が現れず `forward` の第 1 引数が
  `TapeRef`）と自己テスト。#2400／#2401 で鏡写しメソッドを足すときは集合を更新する。
- **申し送り**: #2397 のアダプタは `ParamBridge` を一般化・置換してよい。#2403 で台帳
  （`docs/compat-api-scope.md`）を最終まとめする。

## 15. 実装記録（イシュー #2396）

#2338 承認事項 3 に基づき、facade 側コンテナ `fandhe_ai::nn::ModuleList`／`nn::Sequential` を
新設した（実装は `crates/facade/src/nn/container.rs`）。

- **公開形**: §14 と同型。非公開 `mod container;` と `pub use container::{ModuleList, Sequential};`
  （`src/nn/mod.rs`）。`pub mod` にしないため `nn_mod_declares_only_rnn_submodule` の期待値と
  hold doctest の glob 集合は変わらない。
- **実装方式**: `Vec<Box<dyn nn::Module>>` と `training` を facade 側で直接保持する（autodiff
  コンテナを包むアダプタ方式は採らない）。理由は (a) #2397 のアダプタが未マージ、(b) 子が不透明な
  facade `Module` のため autodiff `Sequential` の Linear→ReLU 融合は適用できない、(c) 内部型が
  公開シグネチャに出ない（REQ-12）。`Sequential` は内部の `ModuleList` へ委譲する。
- **意味論**（`crates/autodiff/src/nn/container.rs` と一致）: `ModuleList::forward` は常に
  `InvalidArgument`（同一文言）／`Sequential::forward` は層順適用・空は恒等（融合なし）／
  `set_training` は自身のフラグを更新し全子へ伝播（`push` した子は同期しない）／
  `named_parameters` は `"{index}.{name}"`／`set_parameter` は `split_once('.')` → `usize` parse →
  範囲検査で振り分け、失敗は同一文言の `InvalidArgument`（panic なし）。`state_dict`／
  `load_state_dict` は override せず `Module` の既定実装（`ParamBridge` 経由の two-pass・ロールバック）を再利用する。
- **ガードの切り替え**: `NnModuleHoldDoctestGuard`・テスト `nn_module_hold_doctest_globs_all_pub_modules`／
  `nn_module_hold_doctest_probe_body_matches_fixed_contract`・定数 `NN_MODULE_HOLD_PROBE_BODY` を削除。
  `facade_does_not_reexport_nn_module_or_containers` は承認済みの 2 形（`module::Module`・
  `container::{ModuleList, Sequential}`。`src/nn/mod.rs` のみ）を許し、承認済み配置内の別名・分割形も
  違反とする正ガードへ切り替え（承認済み葉の合計 3 件のインベントリ）。
  `facade_declares_no_nn_module_items` は `src/nn/container.rs` の `struct ModuleList`／
  `struct Sequential` のみ許容（各 1 件のインベントリ）。
- **テスト**: `crates/facade/tests/nn_containers.rs`（facade だけに依存。手動合成とのビット一致・命名・
  fail-closed・モード伝播・空コンテナ・dyn 入れ子）と、`container.rs` の in-crate テスト
  （テスト専用の包み型で autodiff `ModuleList` と名前列・エラー文言の一致を確認）。
- **申し送り（#2403）**: `docs/compat-api-scope.md` の台帳、autodiff `container.rs` の
  「facade への非公開」doc、`crates/facade/examples/models/reference_module.rs` の古い参照。
  `compat::Sequential` との相互運用は #2397／#2398、`ModuleDict` は #2402。

## 16. 実装記録（イシュー #2397）

facade `nn::Module` を autodiff `Module` として扱う crate 内アダプタを実装した（#2338 承認事項 4・§6・§10・§14 の申し送りに沿う）。

- **一般化**: 非公開の `ParamBridge<'a, M>` を `pub(crate) struct FacadeModuleAdapter<P>(pub(crate) P)`（`P: DerefMut, P::Target: Module`）へ置き換えた。`P = &mut M` は facade `load_state_dict` 既定の内部ブリッジ、`P = Box<dyn Module>` は autodiff コンテナ（`'static` 必須）へ積む実体になる。`unsafe` は使わず `TapeRef::from_autodiff` の安全な借用変換で橋渡しする
- **委譲**: `forward`・`named_parameters`・`set_parameter`・`set_training`・`training`。`state_dict`／`load_state_dict` は autodiff 既定のまま（委譲済みの `named_parameters`／`set_parameter` の上で動く）。facade 層が独自に `load_state_dict` を override していても本アダプタ経由では迂回される（`ModuleList` が子を扱うのと同じ意味論）
- **`supports_forward_host` は `false` へ override**: イシュー本文は「既定の `false` のまま」と記すが、autodiff trait の実際の既定は `true`。既定のままだと `compat::Sequential::predict` の事前判定を通過し、途中層の `Err` で手前層の副作用（Dropout の RNG 消費・BatchNorm の running stats 更新）が tape 経路再実行と二重化するため、`Embedding`／`MultiheadAttention` の前例に倣い明示的に `false` を返す
- **`forward_host` は `AutodiffError::InvalidArgument`（fail-closed）**: `BackendError::Unsupported` は「フォールバックの合図」で `predict_recorded` が捕捉して再実行するため使わない（前例 `ModuleList::forward_host`）
- **検証の読み替え**: #2396（facade `nn::Sequential`）は未マージのため、「facade `nn::Sequential` と bit 一致」は同じ層を手動連鎖させた参照経路（別 tape）との bit 一致（値・入力勾配・葉勾配・ノード数。`[Linear, Adapter]`／`[Adapter, Linear]` の 2 並び）で代替した
- **申し送り**: #2398 で `nn/mod.rs` に `pub(crate) use module::FacadeModuleAdapter;` を追加し `compat::Sequential` の公開入口を作る。`set_requires_grad`／`requires_grad` の委譲は #2400、`children`／`type_name` は #2401 で対応（§18）（それまで既定の fail-closed のため、パラメータ持ちアダプタを含む `Sequential::freeze()` は `Err`）


## 17. 実装記録（イシュー #2398）

`compat::Sequential::add_module<M: crate::nn::Module + 'static>(self, m: M) -> Self` を追加した（#2338 承認事項 4・2026-09-29 ユーザー承認。§9 の「`add_module` はスコープ外」を上書き）。内部は `Box<dyn Module>` を `FacadeModuleAdapter`（#2397。`nn/mod.rs` で `pub(crate)` 再エクスポート）で包み `inner.push` する。

- **学習契約は (b) fail-closed を採用**: facade `Module::forward(TapeRef, &Var)` は forward 内で `tape.var(&param)` と毎回新しい葉を登録するため、`bind` が事前登録した `Var` を差し込めず `Gradients::get` で勾配を取り出せない。(a)（実際に学習）は trait の変更（破壊的変更）なしには成立しない。
- **検出述語**: `first_untracked_parametric_layer`（`bind` が収集する 10 種の型付きアクセサのどれにも当たらず `named_parameters()` が非空の最初の層）。`type_name()` 文字列一致は #2401 でアダプタの `type_name` が委譲される予定のため使わない。
- **拒否する経路**: `fit`／`fit_with_callbacks`／`fit_with_metrics`（`fit_with_callbacks_named` の引数検査。モード変更・`compiled.take` の前後関係を保ち書き戻す）・`SequentialVars::forward`・`SequentialVars::trainable_grads` は `InvalidArgument`。`init_device_param_store`・`forward_resident`・`predict_resident` は既存の常駐拒否とは別検査で `Unsupported`。学習側で `Unsupported`（`predict_recorded` のフォールバックの合図）は使わない。
- **例外**: `bind`・`SequentialVars::trainable_vars` は signature 上 `Err` を返せず（非破壊要件）、独自層を含まない短い列を返しうる。後続の `forward`／`trainable_grads`／optimizer と `apply_parameters` の件数検査で塞がる。
- **通過するもの**: 推論・`state_dict`／`load_state_dict`（キー `"{index}.{name}"`）・`apply_parameters`（独自層も実際に更新）・`evaluate`・無状態の独自層の学習／常駐経路。
- **ガード**: `compat_sequential_does_not_expose_module_add_methods` は `sequential.rs` の `add_module` ちょうど 1 件のみ許容（`add_boxed`／`push_module` は禁止のまま）。正ガード `compat_sequential_add_module_is_sole_approved_entry` が承認済みシグネチャを固定する。
- **申し送り**: (a)（パラメータ持ち独自層の学習対応）は `Module` trait の拡張が必要で別承認の対象。`freeze` 等の委譲は #2400／#2401、`docs/compat-api-scope.md` 台帳は #2403。

## 18. 実装記録（イシュー #2401）

- **追加**: facade `nn::Module` へ #2134 の defaulted メソッド 4 件（`children`・`named_modules`・`parameter_count`・`type_name`）を autodiff 側と同一意味論で鏡写し（§10 承認事項 6・2026-09-29 確定方針）。defaulted 6 件 → 10 件。required は増やさず公開面は追加のみ。`named_modules` は `(データポインタ, type_name)` キーの祖先スタック＋非 ZST の訪問済み集合 dedup（循環でも panic しない）、`parameter_count` は `saturating_add`。`NodeKey`・`collect_named_modules` は非公開。
- **コンテナ**: `ModuleList::children` は `"{index}"`、`Sequential::children` は内側 `ModuleList` へ委譲。
- **アダプタ（#2397）**: `type_name` は委譲する（autodiff 側表示に利用者層の型名を出すため）。`children` は委譲しない。facade の `&dyn Module` を借用のまま autodiff の `&dyn Module` へ変換するには所有アダプタ実体が要り、`unsafe`／リーク／保持構造なしには成立しないため。残存する非対称: autodiff の `named_modules` はアダプタで包んだ facade コンテナの内側へ降りない。
- **テスト**: `crates/facade/tests/nn_module_introspection.rs`（ネスト順・ZST・offset 0・自己／間接循環・共有子・dyn 経由）、`nn/module.rs` の unit test（アダプタ）。`api_surface.rs` の defaulted 集合正ガードと自己テスト fixture を更新。否定ガード `compat_sequential_has_no_introspection_methods` は不変。
- **範囲外**: `ModuleDict`・`summary`（#2402。§19 で実装済み）、`compat::Sequential` への委譲。

## 19. 実装記録（イシュー #2402）

- **追加**: `fandhe_ai::nn::{ModuleDict, summary}`（autodiff #2134 の鏡写し。§10 承認事項 6）。`src/nn/container.rs` に `ModuleDict`（挿入順 `Vec<(String, Box<dyn Module>)>`・キー検証〈空・`'.'` 拒否。文言は autodiff とバイト一致〉・`from_pairs`／`insert`／`remove`／`get`／`get_mut`／`contains_key`／`keys`／`iter`／`iter_mut`／`len`／`is_empty`）と `summary(&dyn Module) -> String` を置き、`nn/mod.rs` で既存行とは別の `pub use container::{ModuleDict, summary};` として公開する。公開面は追加のみ（semver minor 相当）。
- **意味論**: `forward` は常に `InvalidArgument`、`children` はキー・挿入順、`named_parameters` は `"{key}.{name}"`、`set_parameter` は `split_once('.')` で振り分け（区切りなし・未知キーは `Err`）、`set_training` は全子へ伝播。`state_dict`／`load_state_dict` は既定実装に任せる。`summary` は循環を祖先スタックで打ち切り、非 ZST の共有子を `(ptr, type_name)` で dedup する（`NodeKey` を `pub(super)` にして `named_modules` と共有）。
- **`set_requires_grad`／`requires_grad`**: #2400（PR #2426）で `ModuleList` と同形（葉単位スナップショット・失敗子を含む逆順ロールバック・失敗集約）を実装済み（§21）。
- **テスト**: `tests/nn_module_dict_summary.rs`（facade のみ依存。`summary` の文字列形式を完全一致で固定〈葉ルート・ネスト・空辞書・ジェネリクス・複数 ZST・循環・共有子〉）、`container.rs` の in-crate parity（autodiff との `summary`・エラー文言・命名のバイト一致）。
- **ガード**: `facade_does_not_reexport_module_dict_or_summary` を正ガード化（承認済みの `src/nn/mod.rs` の 1 形のみ許容・葉 2 件のインベントリ・自己テスト）。`LOWERCASE_PUB_USE_LEAF_ALLOWLIST` に `summary` を追加。`facade_declares_no_nn_module_items` は `struct ModuleDict` を `container.rs` のみ許容。`compat_sequential_has_no_introspection_methods` は不変。
- **範囲外**: shape 推定・`extra_repr`、`compat::Sequential::summary()` への委譲、`docs/compat-api-scope.md` 台帳（#2403）。

## 20. 実装記録（イシュー #2399）

#2338 受け入れ条件 4（公開面の正ガードとユーザー定義層の統合テスト）をテストのみで実装した。`crates/facade/src/` は変更していない。

- **追加した正ガード（`crates/facade/tests/api_surface.rs`）**: `nn_module_types_are_reachable_via_facade_only`（facade だけの import での到達性）・`nn_{mod,module_rs,container_rs}_public_items_match_expected_set`（`src/nn/*.rs` の全種別の公開 item 集合の完全一致。§18〜§19 で承認済みの `ModuleDict`・`summary` を期待集合に含み、制限付き可視性は `FacadeModuleAdapter`〈`pub(crate)`〉・`NodeKey`〈`pub(super) type`〉のみ）・`nn_containers_inherent_and_trait_impls_match_expected_set`（`ModuleList`／`Sequential`／`ModuleDict` の固有 pub メソッド集合と手書き trait impl 集合）・自己テスト `nn_public_item_set_scanners_detect_each_category`
- **`"nn::Module"` の区別**: ONNX 走査（`src/interop/onnx.rs` 限定）の禁止部分文字列 `nn::Module` は内部型の漏洩検出用だが、部分文字列一致のため facade 公開名 `fandhe_ai::nn::Module` にも一致する。facade `nn::Module` を受ける ONNX API は承認範囲外のため意図した fail-closed であり衝突ではない（現状 `onnx.rs` に参照 0 件）。両リストにコメントを追加し、`onnx_forbidden_nn_module_substring_does_not_collide_with_facade_nn_module` が固定する。将来 export を承認する場合はエントリを同時に見直す
- **統合テスト（`crates/facade/tests/nn_module_user_defined.rs`）**: `fandhe_ai` と `bench_harness::rng` だけに依存する residual block を `nn::Sequential`（入れ子含む）に積み、学習（loss が初期の 0.5 倍未満）・`state_dict` 往復（bit 一致・fail-closed）・`set_training` 伝播を確認する。パラメータ勾配は葉プレフィックス方式（パラメータ持ち層を index 0 に置き最初の op より前に登録し、`Tape::leaf(i)` で取得）で取り出し、毎 step の葉数・葉値のインベントリ assert と手組み参照との bit 一致で対応のずれを検出する。更新は `Module::load_state_dict` で適用し、crate 内アダプタ経由の公開経路を毎 step 通す
- **申し送り（#2403）**: facade `nn::Module` には、forward 内で登録したパラメータ `Var`／勾配を公開経由で収集する経路がない（本テストは葉プレフィックスの順序に依存する回避策）。`reference_module.rs` の書き換え評価も #2403

## 21. 実装記録（イシュー #2400）

facade `nn::Module` へ #2137 の凍結 API を鏡写しした（#2338 承認事項 6）。公開面は追加のみ（semver minor 相当）。

- **追加 3 件（defaulted、合計 9 件）**: `set_requires_grad(&mut self, bool) -> Result<(), AutodiffError>`・`freeze`（`set_requires_grad(false)` の別名）・`requires_grad(&self) -> bool`（既定 `true`）。`set_requires_grad` の既定は fail-closed（パラメータ 0 件なら `Ok(())`、1 件以上なら `InvalidArgument`。文言は autodiff 側とバイト一致で in-crate テストが固定。security.md A08）
- **実装者契約**: パラメータを持つ層は `requires_grad` フィールドを持ち、`forward` 内で `tape.var`／`tape.var_no_grad` を切り替える。反映は次の forward から。`training` とは独立で、`state_dict`／`load_state_dict`／`set_parameter` の対象外
- **コンテナ**: `ModuleList`／`Sequential` は子へ伝播し、失敗時は `0..=index` を逆順に適用前の値へ必ず戻す（`requires_grad()` が一致して見えても呼ぶ）。復元失敗は打ち切らず集約して部分適用を明示した `Err` を返す。`requires_grad` は「パラメータ要素数が 0 でない子の `any`、該当なしは `true`」。facade trait に `parameter_count` がないため `container.rs` にモジュール private の `param_numel` を置いた（#2401 で `parameter_count` が入った後の置換は #2401 側で判断）
- **アダプタ**: `FacadeModuleAdapter` が `set_requires_grad`／`requires_grad` を委譲する。`freeze` は autodiff 既定が `set_requires_grad(false)` を経由するため委譲しない。これで autodiff コンテナに積んだパラメータ持ち facade 層の `freeze()` が `Err` にならなくなる
- **葉単位ロールバックと公開 `children_mut`（PR #2426 レビュー P1 是正・第 3 回で最終形。2026-09-29 ユーザー承認済みの公開面追加: https://github.com/Fandhe-AI/fandhe-ai/issues/2338#issuecomment-5890443852）**: 当初は集約値 1 つで復元しており、「凍結済みと追跡中を併せ持つ複合層＋後続子の失敗」で内側が均一化された。封印トークン付き内部フック（`__nested_modules`／`__nested_modules_mut`・`sealed::Token`）は外部利用者の複合層が override できず同じ不備が残ったため**廃止**し、facade `Module` に **公開** の defaulted メソッド `fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)>`（`children` と同じ件数・名前・順序。既定は空）を追加した（defaulted は合計 14 件＝13 件＋`children_mut`。公開面は追加のみ）。ロールバックは `children`／`children_mut` 経由の葉（`children` が空の層）単位スナップショットで復元し、`ModuleList`・`Sequential`・`ModuleDict` は `children_mut` を実装する。**事前検査**: 状態変更の前に全子孫を辿り、`children` と `children_mut` の件数・名前・順序が食い違う層（`children` だけ実装した利用者複合層を含む）があれば何も変更せず `InvalidArgument` で `set_requires_grad` を拒否する。照合キー（名前・型・データアドレス・サイズ。型は第 8 回で追加）も検査する（PR #2426 第 5 回レビュー P1 是正。同名で別の子を `children_mut` から返す実装はスナップショット・復元が実際に変わる子を辿れずロールバックが偽成功するため）。検出できない範囲は第 8 回の項に定義する。子を持つ利用者定義の複合層は `children`／`children_mut` を対で実装する。**複合層自身のフラグ（PR #2426 第 4 回レビュー P1 是正）**: スナップショットは子を持つノードについても自身の `requires_grad()` を保存し（`Nested { own, children }`）、復元は「自身へ `set_requires_grad(own)` → 子を葉単位で再帰復元」の順で行う（自身の呼び出しが子へ伝播した値は直後の子の復元で上書きされる）。自身のフラグを持つ複合層は `requires_grad()` がそのフラグを返す契約を trait doc に明記した（公開面の追加なし）。autodiff 側の組込みコンテナは自身のフラグを持たないため `RequiresGradSnapshot` は不変で、facade 層を包む `FacadeModuleAdapter` の `Opaque` が同じ facade スナップショットを運ぶため両経路とも自身→子の順で復元される。注意: 自身への復元呼び出しが（全子凍結時などに）子の拒否する値を伝播する複合層では、復元失敗として集約 `Err` になりうる。**復元時の子の照合（PR #2426 第 6 回レビュー P1 是正）**: 復元時も子を照合し、キーが食い違う子は復元せず部分適用エラーにする。`Nested` の各子は取得時の照合キー（名前・型・データアドレス・`size_of_val`。事前検査と同じ `ChildIdentity`。型は第 8 回で追加）を保持し、復元は自身へ `set_requires_grad(own)` → `children_mut` を取り直し → 位置ごとに名前・アドレス・サイズを照合する。キーが食い違う子には復元せず失敗として集約し、残りの子の復元は続行して、最後に部分適用を明示した `InvalidArgument` を返す（件数が変わった場合も self 復元済みの部分適用を示す早期 `Err`）。`ModuleList`／`Sequential`／`ModuleDict` の呼び出し側は元エラーと復元失敗の両方を含めて返す。前段落の注意（自身への復元呼び出しが子の拒否する値を伝播する場合）と同様、いずれも `Ok` を偽装せず `Err` で表面化する。autodiff 側は子が組込みコンテナ所有の `Box<dyn Module>` で操作中に差し替わらず、facade 層を包むアダプタは `Opaque` 経由で同じ facade 復元を通るため変更不要
- **復元は自身の setter より前に参照先を照合する（PR #2426 第 7 回レビュー P1 是正）**: 第 6 回の復元は子の参照先を照合する前に自身へ `set_requires_grad(own)` を呼んでいたため、自身の setter が子へ伝播する利用者定義複合層で凍結中に `children_mut` の参照先が別の子へ切り替わっていると、新しい子まで書き換わった（後段の同一性検査で復元をスキップしても取り消せない）。是正後の `restore_requires_grad` は (1) `Nested` の先頭で `children_mut` の結果（名前・型・アドレス・`size_of_val` と件数）を取得時のキーと照合し、照合用の参照を drop してから、不一致なら**自身の setter を呼ばず**、一致した位置の子だけを個別に復元する。「自身は伝播回避のため未復元」と「キーが食い違う子は未復元」を失敗として集約し、部分適用を明示した `InvalidArgument` を返す。(2) 全一致のときは従来どおり自身の setter を呼び、`children_mut` を取り直して再照合する。**setter の実行中に差し替えが起きた場合の伝播先は利用者コードの中で決まるためライブラリは防げず、事後照合で検出して部分適用エラーとして報告するだけで取り消しはできない**（第 6 回で追記した「差し替わった子には復元値を適用しない」は、照合キーで検出できる範囲に限る。setter 実行中の伝播に対する保証ではない）。(3) `Leaf` 分岐も同型の抜け（取得時は葉だった層が復元時に子を持つと setter が未知の子へ伝播しうる）を塞ぎ、復元前に `children()` が空のままであることを確かめ、空でなければ setter を呼ばず部分適用エラーにする。利用者実装の契約として、`children`／`children_mut` は `set_requires_grad` の間、同じ子を返し続けること（trait doc の `children_mut` に明記。公開面のメソッド集合・シグネチャは不変）。同類の洗い出し: スナップショット取得（getter のみ）・`set_requires_grad_with_rollback` の本処理（全子のスナップショットを先に取り、その後に setter。順序は正）・アダプタ `Opaque` 経路（同じ `restore_requires_grad` を通る）に、照合より前に状態を変える呼び出しは残っていない。テスト: `nn_module_children_mut_rollback.rs`（`PreSwitching`＝凍結の本処理で切替・setter 回数と b の値で確認、`SwitchOnRestore`＝setter 実行中の切替を事後照合で検出、`GrowingLeaf`＝葉が子を持つ）と `container.rs` の `adapter_in_autodiff_module_list_skips_own_setter_when_child_swapped`。
- **照合キーへの `type_name` 追加と検出範囲の定義（PR #2426 第 8 回レビュー P1 是正）**: PR #2426 第 8 回レビュー P1 是正: 照合キーに type_name を追加。真の同一性は協力なしに取得不能なため、ロールバックは位置単位と定義し、検出範囲を明記。第 7 回までの照合（名前・アドレス・サイズ）は、同じサイズの別の `Module` 型が enum の同じ格納位置へ入れ替わる場合を通過させ、取得時の値が別の型の子へ適用されえた。`ChildIdentity` を「名前・`Module::type_name()`・アドレス・サイズ」へ拡張し、事前検査（`check_children_consistent`）と復元時（`child_matches`）の両方に適用した（エラー文言に期待型・実際の型を含める）。`Module` 参照から真の同一性は利用者の協力なしに得られず、override 可能な識別 API を足しても信頼ベースで健全性が上がらないため、公開の識別 API は追加しない（公開面は不変）。**意味論（trait doc の `children_mut`・container.rs モジュール doc と一致）**: (a) `children`／`children_mut` は `set_requires_grad` の間、同じ子を返し続けることが実装側の契約。(b) ライブラリは件数・名前・型・アドレス・サイズで検出できる契約違反を、状態変更前の `InvalidArgument` または部分適用エラーとして報告する。(c) 同じ型・同じ格納位置での置き換え（同じアドレスでの再確保を含む）は検出できず、ロールバックは位置（格納スロット）単位で、そのスロットを凍結前の値へ戻す（正当な意味論）。(d) setter 実行中の伝播先は利用者の実装の責任。`type_name` を偽って override する実装は信頼境界の外。第 6・7 回の記述のうち「差し替わった子へは復元しない」等は、キーで検出できる範囲に限る意味へ改めた（無条件の fail-closed 保証ではない）。テスト（`nn_module_children_mut_rollback.rs`）: `Tagged<N>`（同サイズの 2 型）を enum スロットに置く複合層で、事前検査経路（`same_size_different_type_swap_is_rejected_by_precheck`）と復元経路（`..._is_detected_on_restore`。setter 非呼び出し・別型へ非適用）を検出、同型・同位置の置き換えは位置単位で復元されること（`same_type_same_slot_replacement_is_restored_by_position`）を固定、前提（同サイズ・同アドレス）は `slot_variants_share_size_and_address` が固定する。
- **アダプタ境界のロールバック（PR #2426 第 2 の P1 是正・2026-09-29 ユーザー承認済み。非対称は解消）**: 旧記述の非対称（facade コンテナを `FacadeModuleAdapter` 経由で autodiff コンテナへ積むと、autodiff 側スナップショットがアダプタを単一の葉として集約値で保存し内側の混在状態を均一化する）は、autodiff（内部クレート）の `nn::Module` へ `#[doc(hidden)]` の defaulted 内部メソッド `requires_grad_snapshot`／`restore_requires_grad_snapshot` と不透明スナップショット型 `RequiresGradSnapshot`（`Leaf`／`Nested`／`NestedDict`／`Opaque(Box<dyn Any>)`）を追加して解消した。autodiff の `ModuleList`／`Sequential`／`ModuleDict` は子のスナップショットを必ずこのメソッド経由で取り復元する（従来の `as_module_list`／`as_module_dict` による再帰スナップショットを置換。同じ手法へ統一）。`FacadeModuleAdapter` は両メソッドを override して facade 側の葉単位スナップショットを `Opaque` に包んで保存・復元する（型違い・`Opaque` 以外は fail-closed の `InvalidArgument`）。autodiff の `Module` は facade から再エクスポートされていないため facade の公開面は増えない（`tests/api_surface.rs` は不変）。autodiff 側は内部クレートの追加のみ（既定実装あり・既存実装は非破壊）。facade コンテナ内の facade コンテナ・autodiff コンテナ内の autodiff コンテナ・autodiff コンテナ内アダプタ越しの facade コンテナのいずれも葉単位復元となる。**第 3 回是正（同上承認）**: 事前検査を可能にするため autodiff の内部フックを `requires_grad_snapshot(&mut self) -> Result<RequiresGradSnapshot, AutodiffError>` へ変更し（内部クレート・`#[doc(hidden)]`）、`FacadeModuleAdapter` は facade 側の `children`／`children_mut` 経由の葉単位スナップショットを `Opaque` に包む（不整合は状態変更前に `InvalidArgument`）。autodiff は `children_mut` を持たないため autodiff 側の trait は不変
- **ガード**: `tests/api_surface.rs` の `facade_nn_module_trait_methods_match_approved_set`（defaulted は合計 14 件。承認済み集合はフック 2 件を除き `children_mut` を追加）と自己テストを更新
- **テスト**: `module.rs`／`container.rs` の in-crate テスト（文言一致・伝播・集約・ロールバック・アダプタ委譲・autodiff `ModuleList`／`Sequential`／`ModuleDict` にアダプタ越しで積んだ混在状態 facade コンテナの葉単位復元〈`adapter_in_autodiff_*`〉）と autodiff 側 `nn/container.rs` の `*_rollback_uses_child_snapshot_hook_*`（不透明混在状態の復元）と `tests/nn_module_requires_grad.rs`（facade だけに依存。凍結前後の forward・`dx` の bit 一致、パラメータ葉の `GradientTrackingDisabled`、反映タイミング、`training`／`state_dict` との独立、既定の fail-closed）。CUDA／Metal 実機 parity は対象外（凍結は tape メタデータのみで、autodiff 経路は `nn_module_freeze_backend_parity.rs` が担う）。`crates/facade/tests/nn_module_children_mut_rollback.rs`（外部利用者視点: 利用者定義の複合層〈`children`／`children_mut` 実装あり・混在状態・2 段ネスト〉を `ModuleList`／`Sequential`／`ModuleDict` に積み後続失敗後に全葉が完全一致・`children_mut` 未実装／名前不整合の複合層は状態変更前に `InvalidArgument`）と、`container.rs` の `adapter_in_autodiff_module_list_*user_composite*`／`*children_only_composite*`（アダプタ経由）

## 22. 承認取得と実施記録（イシュー #2338・#2403）

#2338（facade `nn::Module` 公開の承認待ちの追跡）を締めくくる記録。コード変更なし（doc コメントの追従のみ）。

### 22.1 節番号についての注記

#2403 の本文は本節を「§14 を新設」と指定しているが、§14〜§21 は子 issue #2395〜#2400 の実装記録として使用済みで、他 doc・`api_surface.rs` の doc コメントから参照されている。番号の振り直しを避けるため、承認取得と実施のまとめは §22 とした。あわせて §8 の「§17 参照」（#2398 の記録）を、#2137 鏡写しの記録である §21 に訂正した。

### 22.2 承認の記録

所有者の承認は #2338 のコメントに残っている（いずれも 2026-09-29）。

| 承認内容 | 出典 |
|---|---|
| §10 承認事項 1〜6 を推奨案（案 B）で承認 | https://github.com/Fandhe-AI/fandhe-ai/issues/2338#issuecomment-5881439884 |
| 子 issue #2394〜#2402 への分解と確定事項（`forward` の第 1 引数は `TapeRef<'t>`・`add_module` の追加・鏡写しに `children`／`type_name` を含める） | https://github.com/Fandhe-AI/fandhe-ai/issues/2338#issuecomment-5882029568 |
| 追加承認 1: 封印フックと autodiff の内部スナップショットメソッド（`#[doc(hidden)]`） | https://github.com/Fandhe-AI/fandhe-ai/issues/2338#issuecomment-5888987363 |
| 追加承認 2: 封印フックを廃止し、公開 defaulted の `children_mut` に置き換え | https://github.com/Fandhe-AI/fandhe-ai/issues/2338#issuecomment-5890443852 |

### 22.3 実施の対応表

| 子 issue | PR | 内容 | 記録 |
|---|---|---|---|
| #2394 | #2407 | 借用ハンドル `TapeRef<'t>`（`unsafe` なし） | §14 の前提 |
| #2395 | #2412 | facade `nn::Module` trait | §14 |
| #2396 | #2417 | `nn::ModuleList`／`nn::Sequential` | §15 |
| #2397 | #2419 | autodiff 側へのアダプタ（`FacadeModuleAdapter`。`pub(crate)`） | §16 |
| #2398 | #2425 | `compat::Sequential::add_module` | §17 |
| #2399 | #2432 | 正ガードとユーザー定義層の統合テスト | §20 |
| #2400 | #2426 | 凍結 API（#2137）の鏡写し・`children_mut` | §21 |
| #2401 | #2427 | イントロスペクション（#2134）の鏡写し | §18 |
| #2402 | #2429 | `nn::ModuleDict`・`nn::summary` | §19 |

### 22.4 §6 からのずれ

- `forward` の第 1 引数は `&'t fandhe_ai::Tape` ではなく `TapeRef<'t>`（値渡しの借用ハンドル。#2394・#2395）
- §9 の「`add_module` はスコープ外」を #2398 で上書きした（公開入口は 1 件のみ）
- defaulted メソッドは 6 件から 14 件へ増えた（凍結 3 件・イントロスペクション 4 件・`children_mut`）
- コンテナは autodiff の型を包まず、facade 側で直接保持する方式にした（§15）
- autodiff（内部クレート）の `nn::Module` へ `#[doc(hidden)]` の内部スナップショットメソッドを追加した（§21）。facade の公開面は増えない

### 22.5 最終の公開面と 0.9.0 互換性

公開面は追加のみ（semver minor 相当）で、`fandhe-ai =0.9.0` の既存公開面は変えていない。一覧は `docs/compat-api-scope.md` §5 の「適用記録（経路 2。イシュー #2338）」を正とする。

### 22.6 残った課題と起票候補

- **`ReferenceModule` の facade `nn::Module` への移行**: 現行の公開面では委譲による移行はできない（`docs/reference-models-decision.md` §10.8 (d)）。成り立たせるには新しい公開面が要り、別承認が必要。起票候補「examples `ReferenceModule`／`Trainable` を facade `nn::Module` へ移行する（前提: `compat::Sequential` への `nn::Module` 実装または `TapeRef` を受ける forward の公開承認、もしくは部品の手組み書き換え方針の決定）」。自動運転のため未起票
- **パラメータを持つ独自層の学習対応**: `compat::Sequential` に積んだ場合の `fit`／`bind` 系は fail-closed のまま（§17）。forward 内で登録したパラメータ `Var`／勾配を公開経由で集める経路もない（§20）。trait の拡張で別承認が必要
- `compat::Sequential::parameter_count()`／`summary()` への委譲は未実施（§19）

### 22.7 #2338 の close の扱い

#2338 は過去に意図せず reopen された経緯があるため（§13.2）、本記録を入れる #2403 の PR ではクローズキーワードを使わない。PR のマージを確認したうえで明示的に close する。

## 23. 保守・運用チェックリスト（イシュー #3741）: 独自 `Module` から組み込み層を呼ぶ経路の公開形

雛形 `docs/decision-record-template.md`（#3716）の「保守・運用チェックリスト」9 節に沿った設計記録である。`docs/compat-matrix-ari-tracker.md` の行 #8（Issue 上は項目 9 と呼ばれる同一項目）に対応する。docs のみの PR で、`crates/**`・`docs/spec`・`Cargo.toml`／`Cargo.lock` は変えない。

- 承認の状態: **未承認**。#3768 の論点 2 の回答待ちで、承認を得たとは書かない
- 承認の追記（#3815 で反映）: 2026-11-01 に承認済み。#3768 の所有者の回答コメント 6554564412（<https://github.com/Fandhe-AI/fandhe-ai/issues/3768#issuecomment-6554564412>）で論点 2 は案 A（`compat::Sequential` に `nn::Module` を実装）。補足は、凍結は既定の fail-closed、`children` は空、呼び出しは UFCS を案内、保存は #3750 の方針、学習は fail-closed。§23.10 の論点 1〜6 は推奨どおり。上の「未承認」は §23 起票時点（#3741）の記録として残す
- 実装は #3815、受入テストは #3816。実機 parity は該当 issue なし
- 根拠: §22.6（起票候補）、`docs/facade-nn-layer-type-exposure-decision.md` §6（残課題）、`docs/reference-models-decision.md` §10.8 (d)

### 23.0 課題と案の比較

現状、利用者は facade の `nn::Module`（`forward(&self, TapeRef<'t>, &Var<'t>)`。`crates/facade/src/nn/module.rs`）で独自層を書けるが、その `forward` の中から組み込み層を呼べない。理由は 3 つある。

- 層の型名を公開していない（#3022 の (i)+(iv) 方針）
- `compat::Sequential` は facade の `nn::Module` を実装していない（trait impl は `Default` のみ。`crates/facade/src/compat/sequential.rs:578`）
- inherent の `compat::Sequential::forward` は `&Tape` を取り（同 :2540）、`TapeRef<'t>(pub(crate) &Tape)`（`crates/facade/src/lib.rs:2001`）から安全には作れない

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| **A（推奨）** | `compat::Sequential` に facade `nn::Module` を実装する。impl は `inner` が private のため `compat/sequential.rs` に置く。`forward` は `self.inner.forward(tape.0, input)` | 公開名の追加は 0 件で trait impl が 1 件増えるだけ。組み込み層は既存の `add_*` で組み、1 層だけの `Sequential` がハンドル役になる。`unsafe` なし。数値は inherent `forward` と同じ関数を通る | inherent `forward` が trait メソッドを隠すため、メソッド構文では呼べず UFCS か `nn::Sequential` で包む形になる（§23.1） |
| B | 組み込み層を個別の facade `Module` 型として出す | 型名で直接組める | #3022 (iv) の (a) 名指ししないと使えない操作がない（A で足りる）、(b) autodiff の層は autodiff の `Module` しか実装せず型ごとに newtype が要る、(c) 多数の正ガードが要る。公開面の恒久的増分が大きく劣後 |
| C | ハンドル型（`Box<dyn autodiff::Module>` を包む不透明型）を新設する | `compiled`／`specs` を持たない単純な意味論 | 型と構築子の追加が要り、A と同じ目的を公開名を増やして実現するだけで劣後 |
| D | 対象外にする | 公開面は不変 | 独自層は組み込み層を呼べないまま。§22.6 の `ReferenceModule` 移行の前提も満たされない |

**推奨: 実装する（案 A）**。追加のみ・公開名 0 件・(i)+(iv) と矛盾しない・安全な 1 行委譲で数値同一性が構造的に保証される、の 4 点が理由である。§6 で除外した `repr(transparent)` と unsafe キャストは再び候補にしない。

### 23.1 公開形

```rust
impl crate::nn::Module for Sequential {
    fn forward<'t>(&self, tape: TapeRef<'t>, input: &Var<'t>) -> Result<Var<'t>, AutodiffError>;
    // 他に override するのは named_parameters / set_parameter / state_dict /
    // load_state_dict / set_training / training のみ（inherent へ委譲）
}
```

- 配置: `crates/facade/src/compat/sequential.rs` の `impl Default for Sequential`（:578）の直後
- 委譲先: `forward` は `self.inner.forward(tape.0, input)`（Linear→ReLU 融合を含む）。`set_parameter` は autodiff `nn::Sequential` の `"{index}.{name}"` 分割＋範囲・shape 検査へ委譲する（未 override だと入れ子の `load_state_dict` が既定の拒否で失敗する）。`training` の委譲漏れは既定 `true` を返すためテスト項目にする
- パラメータの所有: 値所有。テンソルは inner の層が持つ。キーは `add_module` の入れ子で `"{外 index}.{内 index}.{name}"`。利用者の複合層は接頭辞（例 `block.`）を `named_parameters`／`set_parameter`／`children` の名前とそろえる契約
- 保存形式: `state_dict` → `interop::safetensors::save_safetensors_f32`／`load_safetensors_f32` → `load_state_dict` の往復は成り立つ。`save_model`（manifest）は `LayerSpec::Unsupported` で `UnsupportedModel` の fail-closed のまま（#3750 の横断方針に委ねる）。ONNX export も既存の fail-closed のまま（#3815 で確認）
- train／eval の伝播: 外側コンテナの `set_training` → trait impl → inherent → inner の全層（Dropout・BatchNorm）。利用者の複合層は既定 `set_training` が no-op のため自分で override して子へ伝える
- 凍結: **override しない**（既定の fail-closed。パラメータを持てば `InvalidArgument`）。現在 `compat::Sequential` を凍結する公開経路はなく、委譲すると `fit`／`bind`／常駐経路との未検証の組合せが公開経路で作れるため（論点 2）
- `children`／`children_mut`: **空（葉として扱う）**。inner の子は autodiff の `Box<dyn Module>` で、facade の `&dyn Module` を返すには所有アダプタが要るため（論点 3）。`summary` は 1 ノード、`parameter_count` は `named_parameters` から正しく出る
- 学習: 広げない。パラメータを持つ入れ子の外側 `fit`／`bind` は `InvalidArgument`、常駐経路は `Unsupported` のまま（既存の fail-closed）。勾配を集める経路は §22.6 第 2 項で別承認。内側単体の `fit` は従来どおり
- 派生効果: `compat::Sequential` を `add_module` で入れ子にできる／`nn::Sequential::add(seq)` が成り立つ／`ForwardHooked<compat::Sequential>` が成り立つ／§22.6 の `ReferenceModule` 移行の前提を満たす（移行は別 issue）
- 呼び出し構文: メソッド解決は inherent を優先するため、独自層内の `self.block.forward(tape_ref, x)` は `&Tape` 版が選ばれ型不一致になる。UFCS の `fandhe_ai::nn::Module::forward(&self.block, tape, x)` か、facade の `nn::Sequential` で包む形を案内する。inherent の別名メソッドは足さず、inherent `forward` のシグネチャ変更（`impl Into<TapeRef>`）は破壊的のため除外する（api-compat §8 手順 2）。挙動は #3815 で小実験により確認する（未検証）

ガード計画: 現状 `compat::Sequential` への facade `nn::Module` impl を禁じる否定ガード・保留 doctest ガードは**ない**（`scan_type_impl_surface(content, "Sequential")` は inherent fn の集合のみ）。したがって「反転」は正ガードの新設を指す。#3815 で新設する（名前は案）。

- `compat_sequential_nn_module_impl_matches_approved_shape`: impl がちょうど 1 件／override 集合が {`forward`,`named_parameters`,`set_parameter`,`state_dict`,`load_state_dict`,`set_training`,`training`} と完全一致／`forward` 本体が `self.inner.forward(tape.0, input)` への委譲／`unsafe` なし
- `compat_sequential_trait_impls_match_expected_set`: trait impl 集合が {`Default`,`Module`}（`Deref` や autodiff `Module` impl を検出）
- 上記 2 件の `..._detects_each_category`（override 過不足・`Deref` 追加・autodiff `Module` impl・`unsafe` 混入・`forward` 本体のすり替えを合成入力で検出）

維持する既存ガード: `facade_nn_module_trait_methods_match_approved_set`（`api_surface.rs:7710`。trait 本体は変えない）、`facade_nn_module_trait_signatures_hide_internal_types`、`facade_declares_no_nn_module_items`、`facade_does_not_reexport_nn_module_or_containers`、`compat_sequential_add_module_is_sole_approved_entry`（:8091）、`tape_ref_public_surface_is_exactly_var_family`（:28052）、`facade_does_not_reexport_tape_or_backend_ops`、`compat_public_functions_do_not_accept_raw_autodiff_tape_argument`。#3815 では `scan_parametrize_downcast_sites` の走査対象に `compat/sequential.rs` が入るかも確認する。

### 23.2 rustdoc と doctest

- impl ブロックに役割要約（独自層から組み込み層を呼ぶ入口。inherent `forward` と同じ関数を通る）を付ける
- doctest は CPU だけ・facade だけで通る形にする。(i) 独自 `Residual { block: compat::Sequential }` が UFCS で組み込み層を呼び、`Var::add` で残差を足す。`named_parameters`／`set_parameter` の接頭辞を `children` の名前とそろえ、`set_training` の伝播も示す。(ii) `nn::Sequential::new().add(seq)` で包む例
- 失敗系は `compile_fail` に頼らず（stable rustdoc はコード未照合）、統合テストで `Err` の variant まで照合する

### 23.3 エラー型

新しい variant は足さない。`forward` のエラーはそのまま伝える。`set_parameter` の未知キー・範囲外・shape 不一致は `InvalidArgument`、`load_state_dict` は two-pass とロールバックで inherent と同一。凍結は既定の fail-closed。本番経路で `unwrap`／`expect` を使わず、キーの分割と parse は確保より前に行う。

### 23.4 テスト計画

置き場は #3815（公開形・正ガード・意味論）と #3816（利用者の書き方による受入テスト）で分担する。実機列はすべて「該当なし」（新しいカーネル・Op・VJP がなく inherent `forward` と同じ関数を通るため。Phase 10 の実機テストもなし）。

| 受け入れ基準 | テスト（`crates/facade/tests/nn_compat_sequential_module.rs`） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| Module 経路 `forward` が inherent と bit 一致（融合含む） | `module_forward_matches_inherent_forward_bit_exact` | CI | 該当なし | 該当なし | 該当なし |
| 独自層から UFCS で組み込み層を呼べる | `custom_module_calls_builtin_block_via_ufcs` | CI | 該当なし | 該当なし | 該当なし |
| train／eval の伝播（Dropout eval が決定的・`training()` が委譲値） | `training_mode_propagates_into_nested_compat_sequential` | CI | 該当なし | 該当なし | 該当なし |
| `named_parameters` の順序・キー・`parameter_count` | `nested_named_parameters_keys_and_order` | CI | 該当なし | 該当なし | 該当なし |
| `state_dict`→safetensors→`load_state_dict` の往復 bit 一致、不正キー・shape はロールバック | `nested_state_dict_safetensors_roundtrip`・`nested_load_state_dict_rejects_and_rolls_back` | CI | 該当なし | 該当なし | 該当なし |
| 凍結が fail-closed | `freeze_on_compat_sequential_module_is_fail_closed` | CI | 該当なし | 該当なし | 該当なし |
| `children` が空で `summary` が 1 ノード | `compat_sequential_module_is_leaf_in_introspection` | CI | 該当なし | 該当なし | 該当なし |
| 外側の `fit` は `InvalidArgument`、常駐は `Unsupported`。内側単体の `fit` は従来どおり | `outer_fit_rejects_parametric_nested_compat_sequential` | CI | 該当なし | 該当なし | 該当なし |
| 入れ子の `save_model` は `UnsupportedModel`、ONNX export は既存の fail-closed | `nested_save_model_and_onnx_export_fail_closed` | CI | 該当なし | 該当なし | 該当なし |
| 既定経路が不変 | 既存 `cargo test -p fandhe-ai` 一式 | CI | 該当なし | 該当なし | 該当なし |
| 公開形の正ガードと自己テスト | `crates/facade/tests/api_surface.rs`（§23.1） | CI | 該当なし | 該当なし | 該当なし |

### 23.5 数値契約

REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）は既存 `forward` の契約を引き継ぐだけで変えない。Module 経路と inherent 経路は bit 一致を契約にする。FMA 契約・f64 長軸縮約への影響はなく、baseline の追加・更新、tolerance・ガードレール閾値の変更もない。

### 23.6 互換への影響

**追加のみ**（`docs/api-compat-0.14.0-decision.md` §8 手順 1〜4）。

- 触れる公開型は `compat::Sequential`（構築は `new`／`Default` のみ・フィールドは private）で、変更は trait impl の追加 1 件。§1.2 の `Sequential` 行は「追加のみ」
- `nn::Module` trait のメソッドは増やさないため、§1.3 の `Module` 行（既定実装なしの追加は破壊的）には当たらない
- 利用者の独自 trait が同名メソッドを持つと呼び出しが曖昧になりうるが、RFC 1105 では minor の範囲
- 案 B／C を選んでも追加のみだが、公開名が大きく増える

### 23.7 適用記録・索引・追跡表

- 適用記録の案（`docs/compat-api-scope.md` §5 へは実装 PR #3815 で追記し、本 PR では書かない）: `**適用記録（イシュー #3815・親 #3741。承認: <#3768 の回答 URL>）**: compat::Sequential に facade nn::Module を実装（公開名の追加なし・trait impl 1 件）。凍結は fail-closed、children は空、学習は fail-closed のまま。公開状態: 公開済み`
- 本 PR の更新: `docs/README.md` の注釈と追跡表の行 #8「設計記録」。公開状態は未公開のまま

### 23.8 ベンチと性能への影響

既定経路（inherent の `forward`／`predict`／`fit`）は変えない。入れ子にした場合は `FacadeModuleAdapter` が `supports_forward_host()==false` のため `predict` は tape 経路になるが、これは新経路だけの性質で既定経路を遅くしない。ベンチは足さず前後比較も不要（未実測）。

### 23.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合結果も変わらない。新しい `unsafe` もない（`TapeRef.0` は crate 内フィールドへの安全なアクセス）。

### 23.10 所有者へ戻す論点（#3768 の論点 2 へ渡す）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 公開形 | A `compat::Sequential` へ `nn::Module` を実装／B 個別型／C ハンドル型／D 対象外 | A | 実装へ進めない（公開面は現状のまま） |
| 2. 凍結 API | (a) override せず既定の fail-closed／(b) inner の `set_requires_grad` へ委譲（`fit`／`bind`／常駐経路との相互作用の検証が条件） | (a) | (a) 相当を維持 |
| 3. `children` | (a) 空（葉）／(b) 積んだ facade 層を子として返す（所有アダプタの設計が要る） | (a) | (a) 相当を維持 |
| 4. 呼び出し構文 | UFCS と `nn::Sequential` で包む形を案内／inherent の別名メソッドを足す／inherent `forward` のシグネチャ変更（破壊的） | UFCS の案内 | 別名メソッドは足さない |
| 5. 保存 | 入れ子の `save_model` を `UnsupportedModel` のまま／manifest を入れ子に広げる | 維持（#3750 に委ねる） | 維持 |
| 6. 学習 | 入れ子のパラメータ付き層を含む外側の学習は fail-closed のまま／勾配を集める経路の公開（§22.6 第 2 項） | 範囲外のまま（別承認） | fail-closed を維持 |

### 23.11 セキュリティ観点・スコープ外

- A03: 外部入力は `load_state_dict` のキー（safetensors 由来）のみ。既存の `split_once('.')`→`usize` parse→範囲検査→shape 検査を確保より前に行い panic しない。新しい parse は足さない
- A04／A08: 学習と凍結の fail-closed を保ち「したつもりで何も起きない」黙った成功を作らない。trait impl は inherent への委譲 1 本で、判定の迂回経路を作らない
- REQ-12: 生の `Tape`・`BackendOps`・内部層型を公開シグネチャに出さない（既存ガードを維持）。新しい `unsafe`・秘密情報なし
- スコープ外: `ReferenceModule`／`Trainable` の移行（§22.6 第 1 項）、独自層の学習対応（同第 2 項）、`compat::Sequential::parameter_count()`／`summary()` の inherent 化（同第 3 項）、manifest 保存・ONNX export の入れ子対応（#3750）、組み込み層の型名の公開（#3022 で対象外）
- 参照: Closes #3741。Refs #3768・#3815・#3816

## 24. 実装記録（イシュー #3815）

`compat::Sequential` に facade `nn::Module` を実装した（§23 の案 A。親 #3741、承認は #3768 の回答コメント 6554564412）。PR #3973。

- **配置**: `crates/facade/src/compat/sequential.rs:643`（`impl Default for Sequential` の直後の `impl crate::nn::Module for Sequential`）。trait パスは必ず `crate::nn::Module` と書く（このファイルの素の `Module` は autodiff の trait）。公開名の追加は 0 件、`unsafe` なし、依存の追加なし
- **override は 7 件**: `forward`（`self.inner.forward(tape.0, input)`。inherent と同じ関数で Linear→ReLU 融合を含む）・`named_parameters`・`set_parameter`・`state_dict`・`load_state_dict`・`set_training`・`training`。いずれも `self.inner` への 1 行委譲。`set_parameter` は inherent が無いため `inner` の `"{index}.{name}"` 分割・範囲検査へ委ねる（未 override だと入れ子の `load_state_dict` が既定の拒否で失敗する）。`training` は委譲しないと既定の `true` が返るため、テストで固定した
- **override しないもの**: `set_requires_grad`／`freeze`／`requires_grad`（既定の fail-closed。パラメータを持てば `InvalidArgument`）、`children`／`children_mut`／`named_modules`（空）、`parameter_count`／`type_name`
- **正ガード**（`crates/facade/tests/api_surface.rs`。基準 sha `acbee7ab6`）: `compat_sequential_nn_module_impl_matches_approved_shape`（:45992。impl が 1 件・ヘッダ `crate::nn::Module`・override 集合・`forward` の 1 行委譲・`unsafe` なし）、`compat_sequential_trait_impls_match_expected_set`（:46098。`src/compat/` 全体で `Sequential` の trait impl 集合が {`Default`, `crate::nn::Module`}）、到達性 `compat_sequential_is_facade_nn_module_via_facade_only`（:46157）、doctest 実在検査 `compat_sequential_nn_module_usage_doctest_is_present_and_compiled`（:46182）。前 2 者には `..._detects_each_category` の自己テストを付けた（override 不足／過剰・本体のすり替え・`unsafe`・ヘッダのすり替え・impl の 2 件化・`Deref`／`AsRef`・別ファイルへの impl を検出し、コメント・文字列中の impl は無害として扱う）。否定ガードは元々無かったため反転ではなく新設
- **既存ガードの期待値更新**: `workspace_declares_optimizer_state_dict_fn_names_only_in_allowed_locations` の `facade/src/compat/sequential.rs` の `state_dict`／`load_state_dict` を 1 → 2 件へ更新（trait impl の宣言が各 1 件増えるため。optimizer への混入検出は不変）。他の既存ガードは無変更で通る
- **統合テスト**: `crates/facade/tests/nn_compat_sequential_module.rs`（10 件）。UFCS と inherent の bit 一致（出力・入力勾配）、独自層からの UFCS 呼び出し、学習モードの入れ子伝播、キーと順序、safetensors 往復、拒否とロールバック、凍結の fail-closed、葉としての introspection、外側 `fit`／常駐経路の拒否、入れ子の `save_model`（`UnsupportedModel`）と ONNX export（`UnsupportedLayer`）の維持
- **小実験（§23.1 の「未検証」の解消）**: `compat::Sequential` の値に対し `TapeRef` を渡すメソッド構文 `seq.forward(TapeRef::from(&tape), &x)` は inherent の `forward(&Tape)` が優先され `expected &Tape, found TapeRef` の型エラーになる。UFCS（`fandhe_ai::nn::Module::forward(&seq, tape, x)`）と `fandhe_ai::nn::Sequential::new().add(seq)` で包む形は通る（doctest とテストで固定）
- **構造体 doc の訂正**: 「ネストは facade 経由では到達不能」を、`add_module` で入れ子にできる（最上位の `as_linear()` だけを見る学習契約は不変で、入れ子のパラメータは `fit`／`bind` が fail-closed）に直した
- **§23 からのずれ**: なし。`set_parameter` の shape 不一致は層側の `Shape` エラー（`InvalidArgument` ではない）で拒否される。キー・index の不正は `InvalidArgument`
- **`docs/reference-models-decision.md` の前提**: 同書の「`compat::Sequential` は `nn::Module` を実装していない」は過去時点の記録で、本件で前提が満たされた。同書は書き換えない
- **申し送り**: 受入テスト（利用者の書き方・`ForwardHooked` 越し・複数段の入れ子）は #3816。`ReferenceModule` の移行、独自層や入れ子の学習対応（勾配を集める経路）、`compat::Sequential::parameter_count()`／`summary()` の inherent 化は §22.6 のとおり別承認・スコープ外。利用者の独自 trait が同名メソッドを持つと呼び出しが曖昧になりうる（RFC 1105 の minor の範囲）

## 25. 実装記録（イシュー #3816）

独自 `Module` 経路の受入テストと正ガードを足した（§23.4 の受入列。親 #3741、承認は #3768 の回答コメント 6554564412）。`crates/facade/src/**`・`Cargo.toml`・`Cargo.lock` は無変更で、既定経路の挙動は bit 単位で変わらない（既存テストは書き換えていない）。実機依存の経路はなく（§23.4 の実機列はすべて「該当なし」）、`#[ignore]` テストは置かず、未実測の項目もない。

- **受入テスト**（`crates/facade/tests/nn_compat_sequential_module_acceptance.rs`、10 件）: facade だけに依存し（`fandhe_ai_autodiff` は import しない）、tolerance なしの bit 一致で比べる。利用者の複合層 `Encoder`（`stem`／`head` の 2 つの `compat::Sequential` を UFCS で呼び、`named_parameters` と `set_parameter` を対で override して接頭辞を付け外し）の forward・入力勾配の手組みとの bit 一致、キー列と `parameter_count`・`children`・`named_modules`・`summary`、safetensors の**ファイル**往復（#3815 はバイト列往復のみ）、欠落・余剰・接頭辞誤り・shape 不一致の拒否と無変更、`set_parameter` 未 override の複合層の既定拒否、3 段の入れ子（`compat::Sequential` → `nn::Sequential` → `compat::Sequential`）での `set_training` 伝播とキー（`0.0.0.weight` 形式）・往復、`ForwardHooked` 越し（1 forward 1 発火・透過・hook の `Err` 伝播・`nn::Sequential`／`compat::Sequential::add_module` 内での発火回数）、入れ子ブロックを持つ外側 `predict` と `Module::forward` の bit 一致
- **BatchNorm の観測**: running stats は `named_parameters`／`state_dict` に出ない buffer のため、「eval 出力が train forward の前後で変わる」という間接観測で固定し、inherent 経路の対照と bit 一致を確かめた（計画どおり成立）
- **正ガード**（`crates/facade/tests/api_surface.rs`、#3815 ブロックの直後）: `compat_sequential_module_acceptance_coverage_map_matches`（受入シナリオ 10 件→テスト関数の対応表。キー集合の完全一致、各テストが有効な `#[test]`、`fandhe_ai_autodiff` 参照なし、`#[ignore]` なし）と、自己テスト `compat_sequential_module_acceptance_coverage_map_detects_each_category`（キー欠落・余剰・重複、存在しないテスト名、`#[test]` なし、`#[ignore]` 付き、コメント内の偽テスト、autodiff の混入、`#[ignore]` 単独の混入を検出）。反転対象の否定ガード・保留 doctest は元から無かった（§23.1・§24）ため、反転ではなく正ガードの新設として扱った。#3815 のガードは無変更で通る
- **§23 からのずれ**: なし
- **申し送り**: `nn/forward_hook.rs` のモジュール doc の「包める型」の列挙に `compat::Sequential` が載っていない（`compat::Sequential` は facade `Module` 実装なので誤りではないが、書き足しは `src/**` の変更になるため本件では行わない。ドリフト候補）。§22.6 の残課題（`ReferenceModule` の移行、入れ子パラメータの学習対応、`parameter_count()`／`summary()` の inherent 化）は別承認・スコープ外
