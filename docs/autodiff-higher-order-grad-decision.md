# 高階微分（grad of grad）の設計判断（イシュー #1622）

- 対応イシュー: #1622（親 #1573〈Tier 2〉→ ルート #1570）。本追記: イシュー #1941
- 位置づけ: 本文書は**設計判断のみ**を記録する。`crates/` 配下・`docs/spec/`（正本 submodule）へのコード変更は行わない。tolerance／baseline（数値一致の許容誤差・非後退ベースライン）の変更も対象外
- 基準コミット: `origin/main` `92d75265`（イシュー #1941。前段の基準コミットは `581d5208`〈#1675 時点〉）。行番号・事実はすべて本コミットで再確認した

## 0. #1941 追記の要点

前提 issue（#1593・#1597・#1599・#1601・#1612）は本追記時点ですべて **CLOSED** であることを `gh issue view` で確認した（§2「前提 issue の完了確認」）。これを受け、旧版（#1622 執筆時点）が「前提未完了のため段階 0（非対応の明文化）に留める」としていた記述を HEAD 基準へ更新し、主案 A-2（子テープ方式の `create_graph`）の API 契約を「契約案」として一段具体化した（§7 の 2 案・§8 の対象 Op 分類表・§9 の API 契約節）。**採否の確定・実装着手はいずれもユーザー承認が前提**（§10）であり、本追記でも実装は行わない。段階 1（設計確定・実装未着手）へ位置づけを更新する。

## 1. 背景

- 機能ギャップ表 `docs/compat-feature-gap.md` §2.11「高階微分（`grad of grad`）」行（`docs/compat-feature-gap.md:312`）は「なし（テープは 1 階のみを前提とした構造と推定）・必要物: Op 自体を微分可能にする再設計（VJP の VJP）・難度 XL」のまま（本追記でも実装状態は「なし」で不変）
- spec 側は 2026-09-12 の REQ-9 改定（`docs/spec/archive/04-requirements.pre-behavior.md:232`。`docs/spec` submodule ポインタは `581d5208`〜`92d75265` 間で変更なし〈`git log 581d5208..92d75265 -- docs/spec` が空〉ため行番号は不変）で高階微分を **Tier 2**（長尾。PyTorch／TensorFlow 機能網羅の第 2 段階）に明記済み。実装リポ側の `docs/compat-api-scope.md` §1.3 Tier 2 表は当該行を「高階微分 | #1622（設計記録。`docs/autodiff-higher-order-grad-decision.md`）」（`docs/compat-api-scope.md:248`）としており、本 doc がその設計記録に該当する
- 対比対象: PyTorch `torch.autograd.grad(create_graph=True)`（VJP をテープ上の演算として記録し、その計算グラフをさらに `backward()` できる）、TensorFlow `GradientTape` のネスト（外側テープが内側テープの `gradient()` 呼び出しを記録する）。いずれも Hessian-vector product・二階の損失正則化（gradient penalty）・メタ学習（MAML 等）の実装に使われる
- 目的（受入基準の構造化。#1941 版）:
  1. 前提 issue 完了後の HEAD で §2 の事実を再検証し、陳腐化した行番号・記述を更新する
  2. 子テープ方式で二階微分を取れる**対象 Op の一覧**（初期スコープ）と**非対象**（resident／fused 経路を含む）を Op enum の全 variant について分類し記録する
  3. 公開 API（`Tape::backward_create_graph` 相当）の契約を承認事項として列挙する（確定は §10 のユーザー承認に委ねる）
  4. tolerance・baseline は変更しない。コード変更は行わない

## 2. 前提 issue の完了確認・現状のコード事実（`origin/main` `92d75265`）

**前提 issue の状態**（`gh issue view <n> --json state`）:

| issue | 内容 | 状態 |
|---|---|---|
| #1593 | `Var::sub`／`neg`／`div`／`pow`／`sqrt`／`log` 系・比較演算 | CLOSED |
| #1597 | `permute`／`squeeze`／`unsqueeze`／`expand`（`broadcast_to`）／`flatten` | CLOSED |
| #1599 | `narrow`／`where`／`masked_fill`／`gather`／`scatter`／`scatter_add`／`index_select` | CLOSED |
| #1601 | `mean`／`min`／`argmax`／`argmin`／`var`／`std`／`norm`・複数軸／keepdim | CLOSED |
| #1612 | `no_grad`／`detach`／`retain_graph`・勾配蓄積 | CLOSED |

前提 5 件がすべて完了したことで、旧版が挙げていた「VJP 内部で使う演算のうち `Var` に公開 API として存在しないもの」という制約は解消済みである（下記「VJP ヘルパー → Var 演算」対応表参照）。

**コード事実**（HEAD `92d75265`）:

| 事実 | 出典 |
|---|---|
| `grad::vjp(op, out_value, upstream, nodes, ops, resident, tape_id, tape_epoch) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError>` は入力・出力とも**生 `Tensor<f32>`**（`Var` ではない）で計算する。`ops: &dyn BackendOps`（forward と同じカーネル。#1674 で elementwise VJP を `BackendOps` 経由化）と `eval::*`（ホスト参照実装。三角ソルブ等）を直接呼ぶのみで `Var`／`Tape::push_*` を一切使わない。**二階の計算グラフはテープ上に一切生成されない**（この事実自体は #1941 時点でも不変） | `crates/autodiff/src/grad.rs:188`（`vjp`）・`:127`（`vjp_elementwise_add`。ファイル総行数 10547 行へ拡大） |
| `Tape::backward_impl` は #1624（activation checkpointing）により、逆走査ループ全体を単一の不変借用で完結させる旧設計から**反復ごとに `Ref` を取得しその反復内で drop する**方式へ再構成済み。ただし「ある反復の処理中（`Ref` が生存している間）に同一テープへ `push_*`〈`borrow_mut()`〉で VJP 演算を記録できない」という結論（同一テープ方式 A-1 の困難の核心）は不変（`Ref` の生存期間が反復単位に狭まっただけ） | `crates/autodiff/src/backward.rs:119`（`backward`）・`:153`（`backward_accumulate`。#1749）・`:194`（`backward_impl`）。`docs/autodiff-checkpoint-design.md` §3.1 点 4 |
| `retain_graph`（グラフを `reset`／drop まで常時保持し複数回 `backward` を無条件成功させる契約）は #1749 で確定済み。追加 API は不要（`Tape::backward` を素朴に複数回呼べば成立）。`Tape::backward_accumulate`（同一世代の `Gradients` へ複数回分の backward 結果を蓄積する opt-in API）は `grad::vjp_elementwise_add` への委譲のみで新規 `Op`／`BackendOps` を伴わない。resident 勾配経路（`DeviceParamStore::backward`）由来の `Gradients` は fingerprint 契約と衝突するため `backward_accumulate` から fail-closed に拒否される | `crates/autodiff/src/backward.rs:153`。`docs/autodiff-retain-graph-accumulate-decision.md` |
| `Gradients { tape_id, epoch, grads, resident_fingerprint }` は `Vec<Option<Tensor<f32>>>` を保持する値型で `Tape` を借用しない。`Tape::reset()` は葉プレフィックスのみ `truncate` で残し `epoch` を 1 進める。`Gradients::get` は `tape_id`／`epoch` 不一致で `TapeMismatch` を返す fail-closed 設計 | `crates/autodiff/src/backward.rs`（`Gradients` 定義・`reset`／`get` 実装） |
| `Tape` は `Send` が静的アサーションで固定されている（`assert_send::<Tape>()`） | `crates/autodiff/tests/fusion_backend_integration.rs:391-392` |
| `Tape::var_no_grad`（#1748）・`Var::detach`（同 issue。専用 `Op::Detach` は追加せず既存葉ノード機構を再利用）・`TapeNode::requires_grad`（前方伝播）・`AutodiffError::GradientTrackingDisabled` が実装済み。`backward_impl` は `loss.requires_grad() == false` を実体化前に検査し `Err` を返す | `crates/autodiff/src/tape.rs:1897`（`var_no_grad`）・`:1702`（`requires_grad` フィールド）・`crates/autodiff/src/backward.rs:194-215`（`backward_impl` の requires_grad 検査）・`crates/autodiff/src/error.rs:72`（`GradientTrackingDisabled`） |
| `Op`（`pub(crate)` のクローズド enum）は 69 variant（旧版「少数」時点から線形代数・RNN・pooling・loss 系等の追加を経て拡大。§8 で全 variant を分類）。うち `QrQ{r}`／`QrR{q}`／`SvdU{s,vh}`／`SvdS`／`SvdVh`／`CrossEntropyLoss{targets: Tensor<i32>}` は**非追跡ペイロード**（`Tensor<f32>`／`Tensor<i32>` を直接持つ）を持つ。`LinearAct`／`LinearResident`／`ResidentLeaf`（reuse 経路）の d_weight は `ResidentResolver::fill_resident_weight_grad` がデバイス常駐 staging へ直接書き込み `Gradients` に一切現れない | `crates/autodiff/src/tape.rs:91-993`（`Op` enum 本体）・`:288`（`CrossEntropyLoss`）・`:348`（`ResidentLeaf`）・`:370`（`LinearResident`）・`:402`（`LinearAct`）・`:596,599`（`QrQ`／`QrR`）。`crates/autodiff/src/grad.rs:657`（`Op::LinearResident` match arm） |
| **VJP ヘルパー → Var 演算 対応表**（旧版「`Var` に公開 API として存在しないもの」を置き換え。前提 issue 完了によりいずれも既存 `Var` 演算で再表現可能）: `tanh_grad_factor`（1−y²）→ `1 - y.pow(2.0)`（`Var::pow`）または `y.mul(&y)` と `sub`／リテラル、`sigmoid_grad_factor`（y(1−y)）→ `y.mul(&(1 - y))` 相当、`mse_loss_scale` → スカラー倍（`Var` にスカラー乗算の合成は既存演算で可能）、`elementwise_mul_mask` → `Var::mul` と `Var::where_cond`／`masked_fill`（#1599）の組み合わせ、`reduce_to_shape`／`unreduce_broadcast`（broadcast の逆・keepdim 復元）→ `Var::sum_dims`／`Var::broadcast_to`（#1597／#1601）、`extremum_first_match_vjp`（`Max`／`Min` の先勝ち決定的散布）→ `Var::eq` と `Var::where_cond`（先勝ちタイ規則は `eq` マスクの単純合成では再現不可。§8「非対象」参照）、`softmax_vjp_along`／`log_softmax_vjp_along`（行ごとの内積と broadcast）→ 形の上では `Var::mul`／`Var::sum_dims`／`Var::broadcast_to` へ分解できるが、両ヘルパーは縮約後の減算・乗算まで `f64` で保持し最後に 1 回だけ `f32` へ downcast する契約（`.claude/rules/coding-rust.md` の縮約契約と同型。有限入力〈例 `y=[0.25,0.75]`・上流勾配 `g=[3e38,-3e38]`〉でも overflow を防ぐための設計）を持ち、`Var` 演算の合成（各演算が `f32` で中間値を持つ）では同じ有限性を再現できないため、既存 `Var` 合成では再現できない数値契約を持つ（§8「非対象」参照）、`cross_entropy_loss_vjp`（one-hot／gather 相当）→ `Var::one_hot`（#1755）／`Var::gather`（#1599）、線形代数 VJP（`inv`／`det`／`cholesky` の三角ソルブ等）→ 既存 `Var::solve`／`Var::matmul` 等はあるが三角ソルブ自体を `Var` 演算として直接合成する経路は未整備（§8「保留」） | `crates/autodiff/src/grad.rs:4335`（`tanh_grad_factor`）・`:4345`（`sigmoid_grad_factor`）・`:5514`（`mse_loss_scale`）・`:4101`（`elementwise_mul_mask`）・`:3956`（`reduce_to_shape`）・`:4055`（`reduce_bias_grad`）・`:5065`（`unreduce_broadcast`）・`:5176`（`extremum_first_match_vjp`）・`:4362`（`softmax_vjp_along`）・`:4408`（`log_softmax_vjp_along`）・`:5628`（`cross_entropy_loss_vjp`） |
| 遅延評価（`push_lazy`・`MAX_FUSED_CHAIN_LEN`）・`push_view`（reshape／transpose の再計算方式）は forward の elementwise 連鎖のみを対象とする。`docs/fusion-graph-design.md`「backward（VJP）は融合対象外（初期スコープ外）」が明示契約（HEAD でも同一の見出しが存在し不変） | `docs/fusion-graph-design.md:789`（見出し）・`:774,782,1873` |
| 公開面: `facade::Tape(pub(crate) fandhe_ai_autodiff::Tape)` の newtype・`Gradients`／`Var` を素で再エクスポート。`crates/facade/tests/api_surface.rs` が `pub use` での `Tape`／`BackendOps`／`new_with_ops` 再エクスポート禁止・`pub fn` が `BackendOps` を直接引数に取ることの禁止を機械検査する（両検査とも HEAD で健在） | `crates/facade/src/lib.rs:35-90`（doc comment）・`crates/facade/tests/api_surface.rs:66-113` |
| `AutodiffError`（`#[non_exhaustive]`）の variant は `Shape`／`Backward(String)`／`TapeMismatch`／`InvalidArgument(String)`／`Backend`／**`GradientTrackingDisabled`（#1748 追加）**／**`DeviceMismatch{requested, actual}`（#1614 追加）**。「（現時点で）未対応の演算」を表す専用 variant はなお存在せず、既存実装は `InvalidArgument` を「shape 検査より前に弾く構築時エラー」用途で使っている | `crates/autodiff/src/error.rs:19-83` |
| `Var::device()`／`Var::to(device)`（同一デバイス恒等・不一致は `DeviceMismatch`）・`Var::to_tape`（別 `Tape` への値転送。bit 完全一致・非微分境界）が #1614 で実装済み。子テープ方式（案 A-2）の「元テープの葉 ↔ 子テープの葉」対応の実装土台として利用できる | `crates/autodiff/src/var.rs:287`（`device`）・`:309`（`to`）。`docs/facade-device-transfer-enumeration-design.md` |
| REQ-12「利用者向け融合制御 API を提供しない」の受け入れ基準は `facade` を唯一の公開面としバックエンド結線を composition root に集約することで充足する設計（`create_graph` 相当のフラグを追加する場合、これが融合制御 API に該当しないことの整理が必要。§9 で整理） | `docs/spec/archive/04-requirements.pre-behavior.md:277-280`（submodule ポインタ不変につき行番号も不変） |
| PoC-v2-2（`docs/spec/03-poc/poc-v2-2-autodiff/README.md`）・`docs/public-api-design.md` §3 は 1 階の動的テープのみを確定しており高階微分への言及がない（本追記でも変更なしを grep で再確認） | `docs/spec/03-poc/poc-v2-2-autodiff/README.md`・`docs/public-api-design.md` |

## 3. 契約整理（設計が守るべき既存契約。不変）

1. 1 階の `Tape::backward` の結果は**bit 同一で不変**（既存 backward／parity／bit 一致テスト群を後退させない）。REQ-2 統一複合判定・FMA 契約・tolerance／baseline はいずれも不変
2. `docs/fusion-graph-design.md`「backward（VJP）は融合対象外」契約（現状は「VJP がテープに一切乗らない」というさらに強い状態であり、これを緩めて VJP をテープへ乗せる案は本契約の解釈拡張を伴う）
3. `Tape: Send`（`crates/autodiff/tests/fusion_backend_integration.rs:392`）は維持する
4. `TapeId`／`epoch` の世代契約（`Gradients::get` の fail-closed 検査）・`Tape::reset` の葉プレフィックス契約・`retain_graph`（#1749）契約は維持する
5. REQ-12「利用者向け融合制御 API を提供しない」・facade 公開面の機械検査（`api_surface.rs`）は維持する
6. reuse（デバイス常駐）経路・`Op::LinearResident`／`ResidentLeaf`・CUDA Graph capture（#1349）は高階微分の対象外とする（staging 書き込みは `Gradients` に現れず、二階の入力として使えない）
7. `TapeNode::requires_grad`（#1748）・`AutodiffError::GradientTrackingDisabled` の契約は維持する（子テープ方式でも requires_grad=false の葉から二階勾配を要求されたら fail-closed に拒否する）

## 4. 設計案の比較（旧版から不変。§5〜§9 で A-2 を一段具体化）

| 案 | 概要 | テープ再設計 | `RefCell` 借用の回避 | 前提 issue | §3 契約への影響 | 数値契約 | facade 公開面 | 実装難度 |
|---|---|---|---|---|---|---|---|---|
| **A-1: 同一テープへの `create_graph`** | `backward` 中に VJP 演算を同一 `Tape` へ `push_*` で記録する | 要（backward を「不変借用のまま逆走査」から「都度 borrow を解放する二相化」へ再設計） | 借用衝突を構造的に解消する必要（走査と記録を分離するか、`RefCell` を別のインデックス方式に置換） | 完了済み（#1593／#1597／#1599／#1601） | 契約 2（VJP を融合対象に含めるか要再定義）・契約 4（backward 中に生成したノードの世代扱い）に抵触。承認事項 | 変更なし（backward の実行順序自体は不変） | `Var` を返す新 API が必要 | 高（backward の内部設計を破壊的に変更） |
| **A-2: 子テープ（`create_graph` を新規 `Tape` へ記録）** | `backward` が既存 `Tape` とは別の新規 `Tape` を構築し、VJP を `Var` 演算としてそこへ記録して返す | 不要（既存 `backward_impl` のロック方式は温存し、外側からは別インスタンスとして扱う） | 解消（別インスタンスの `RefCell` のため衝突しない） | 完了済み（同上） | 契約 2・3（子 `Tape` の `ops`〈`Box<dyn BackendOps + Send>`〉の所有権をどこから得るか）は要検討だが契約自体の書き換えは不要 | 変更なし | `Tape::backward_create_graph(&self, loss) -> (Gradients, Tape, HashMap<NodeId, NodeId>)` 相当の新 API（§9 で具体化） | 高（VJP の `Var` 再表現＋子テープの `ops` 供給経路の設計） |
| **B: ネストテープ（TF `GradientTape` 方式）** | 外側テープが内側 `backward` の各 VJP 呼び出しを `Op::Backward{...}` 相当の 1 ノードとして記録し、その VJP（＝二階 VJP）を Op ごとに手書きする | 要（新 Op variant・二階 VJP の手書き実装が Op の数だけ必要） | 解消（内側 backward は独立して完結） | 手書き二階 VJP の網羅性検討が別途必要（前提 issue は A と同一集合＋線形代数・非追跡ペイロード Op の二階 VJP 追加） | 契約 6（非追跡ペイロード Op の二階微分は未定義のまま据え置きやすい）との整合は取りやすいが、Op 追加のたびに二階 VJP を保守する負担が恒久的に生じる | 変更なし | 新 API が必要 | 非常に高（Op ごとに二階 VJP を手書き・保守コスト大） |
| **C: forward-over-reverse（JVP／双対数）による HVP 限定提供** | Hessian-vector product のみを目的とし、`vjp(x)` の JVP（前方モード）を計算する。テープを介さない | 不要 | 該当なし（テープを使わない） | `Op` ごとの JVP 追加（`BackendOps` trait 拡張に相当。#1623〈custom Op〉の設計と関係） | 契約 2〜6 への抵触なし（VJP／テープの外側で完結） | 変更なし | HVP 専用の新 API（`facade` へ載せる場合は §9 の手続きが必要） | 中（HVP 用途に限定すれば Op 種別は絞れるが、`BackendOps` trait 拡張は承認事項） |
| **D: 有限差分による HVP の暫定提供** | `(grad(x + εv) − grad(x)) / ε` を数値的に計算する | 不要 | 該当なし | なし | 契約への抵触なし | 変更なし（tolerance は新規に定めない） | 載せない（診断用途限定） | 低（既存 `grad` の呼び出しを組み合わせるだけ） |
| **E: 段階 0 のまま維持** | 高階微分は未対応のまま留保する | 不要 | 該当なし | 前提 issue の完了が再開条件（達成済み） | 契約への抵触なし | 変更なし | 変更なし | 極小 |

## 5. 推奨（前提充足後・段階 1 設計確定）

自動運転での作業のため、以下は「推奨」であり**採用の確定はユーザー承認に委ねる**（§10）。

- 前提 issue（#1593・#1597・#1599・#1601・#1612）は**すべて CLOSED 済み**（§2）。段階 0（案 E・非対応の明文化）から**段階 1（設計確定・実装未着手）**へ位置づけを更新する
- **段階 1（本追記で設計確定・実装は別イシューで承認後着手）**: 主案として **案 A-2（子テープ方式の `create_graph`）**、代替として **案 C（HVP 限定 JVP）** を比較実装 issue の起票候補とする。対象 Op の一覧は本節では列挙せず §8 の対象 Op 分類表を唯一の定義として参照する（elementwise・matmul・sum 等の合成可能な Op が対象である一方、softmax／max 等の「合成では再現できない数値契約」を持つ Op は §8 の是正〈#1941〉により非対象へ分類済み。線形代数 Op〈非追跡ペイロード〉・reuse 経路・`LinearAct` も同表の非対象区分に含まれる）。
- **判断根拠**（旧版から不変）:
  - 同一テープ方式（案 A-1）は `backward_impl` の借用規律（#1624 で反復単位へ narrow 化されたが依然として「反復処理中の同一テープへの push は不可」という制約が残る。§2）を壊すため、backward の実行モデル自体の再設計を要する。子テープ方式（案 A-2）は既存 `backward_impl` を温存したまま「二階の勾配グラフをどこに置くか」という論点だけを切り出せるため、既存契約への影響が最小
  - ネストテープ方式（案 B）は Op 追加のたびに二階 VJP を手書きで保守する恒久コストを生む。本リポは `Op` を頻繁に拡張しており（69 variant まで拡大。§2）、保守負担の増大が大きい
  - 案 C（JVP／HVP 限定）はテープ再設計が不要で契約への影響が最小だが、提供できる機能が HVP に限られ「grad of grad」の一般形（任意階数の `create_graph`）には届かない。段階 1 の代替案として位置づける
  - 案 D（有限差分）は実装難度が最小だが数値精度が ε 依存であり REQ-2 の統一複合判定の対象にできない。診断・デバッグ用途の暫定手段としてのみ有効

（#2545／#2546 追記）主案 A-2 は facade へ公開済み。実装記録は §18・§19。

## 6. 数値一致・既存テストとの整合

- 1 階 backward の不変性テスト（既存 `crates/autodiff/tests/backward.rs`・`tape_recording.rs` 等）の非後退を、段階 1 実装 issue の受入条件として引き継ぐ
- 二階検証テスト案（段階 1 で具体化）: 小形状（2×2〜4×4 程度）での解析解（手計算または `f64` ホスト参照実装）との突合、案 D（有限差分）との相互検証を組み合わせる
- **新規 tolerance は本追記でも定めない**。段階 1 で二階微分専用の許容誤差・baseline が必要になった場合は、既存の tolerance／baseline 変更と同様にユーザー承認を要する（§10）

## 7. `ops` 供給方式の比較（#1941 追記・§9 API 契約の前提）

子テープ（案 A-2）を構築する際、子テープの `ops: Box<dyn BackendOps + Send>`（`crates/autodiff/src/tape.rs:1751`）をどこから得るかが実装上の論点になる。

| 選択肢 | 概要 | trait／bound 変更 | 評価 |
|---|---|---|---|
| **(i) 呼び出し側が子 `Tape` を渡す（推奨）** | `backward_create_graph(&self, loss: &Var<'_>, child: &Tape) -> Result<(Gradients, HashMap<NodeId, NodeId>), AutodiffError>` 相当のシグネチャとし、呼び出し側があらかじめ `Tape::new(ops)`（または `Tape::default()`）で構築した子テープを渡す。`child.device() == self.device()` を既存 `Var::device`／`Var::to` と同型の検査（`AutodiffError::DeviceMismatch`）で検査する | なし（`BackendOps` に `Clone`／`Sync` 等を要求しない） | trait 拡張ゼロで既存の `Tape::device`（#1614）をそのまま転用できる。呼び出し側が「同じバックエンドの新規テープを用意する」責務を負うが、facade 側で `tape.child()` 相当のヘルパーを 1 つ用意すれば利用者体験は損なわれない |
| (ii) `Arc<dyn BackendOps + Send + Sync>` 共有 | `Tape` 内部の `ops` フィールドを `Box` から `Arc` へ変更し、子テープと親テープで同一インスタンスを共有する | `BackendOps: Sync` の追加要求（既存 3 バックエンド実装が `Sync` を満たすかの確認が必要）・`Tape` 内部表現の破壊的変更 | 内部実装の破壊的変更を伴い影響範囲が広い。承認事項が増える |
| (iii) `BackendOps::box_clone` 追加 | trait に `fn box_clone(&self) -> Box<dyn BackendOps + Send>` を追加し、子テープ構築時に親の `ops` を複製する | trait 拡張（3 バックエンド実装への追加実装が必要） | 3 クレート（backend-cpu／cuda／metal）すべてに実装が要る。`BackendOps` は非公開契約であり trait 拡張自体は REQ-12 に抵触しないが、実装コストが (i) より高い |

(i) を主案として §9 の API 契約を設計する（trait・bound の変更を要しないため §3 契約 5〈facade 公開面の機械検査〉への影響が最小）。

## 8. 対象 Op 分類表（#1941 追記・受入条件 1）

`crates/autodiff/src/tape.rs:91-993` の `Op` enum 69 variant を、次の基準で「対象（初期スコープ）」「非対象」「保留」に分類する。基準:

- (a) VJP が既存 `Var` 演算の合成で表現できる（§2「VJP ヘルパー → Var 演算」対応表）
- (b) resident／fused 経路でない
- (c) 非追跡ペイロードを持たない
- (d) 合成では再現できない数値契約（`f64` アキュムレータ縮約契約・先勝ちタイ規則等）を持たない

| 分類 | Op | 根拠 |
|---|---|---|
| **対象（初期スコープ）** | `Leaf`・`Add`・`Mul`・`Relu`・`Exp`・`Tanh`・`Sigmoid`・`ScalarUnary`・`ScalarBinary`・`MatMul`・`Sum`（`dim=None` または単一軸）・`Mean`（`dim=None` または単一軸）・`Reshape`・`Transpose`・`Permute`・`BroadcastTo`・`Narrow`・`Concat`・`Contiguous`・`Where`・`MaskedFill`・`Gather`・`Scatter`・`Pad`・`MseLoss`・`CrossEntropyLoss`（`CrossEntropyLoss` の整数ラベル target は非微分入力として扱う。`MseLoss` の浮動小数 target は追跡可能な入力で、`dTarget=-dPred` の寄与を維持する。(c) の非追跡ペイロードは入力側であり出力勾配の合成自体は可能） | (a)(b)(d) を満たす。VJP は §2 の対応表がすでに `Var` 演算への分解を示す。`Mean` は `mean_vjp`（`crates/autodiff/src/grad.rs:5118`）が `Sum` の VJP（`unreduce_broadcast`）を `1/n` でスケールしたものと一致し追加の数値契約を持たないため `Sum` と同じ扱いとする。`Pad` は `pad_vjp`（`:1568`）が `Op::Narrow` の forward と同じ `narrow` 呼び出し連鎖のみで構成され算術を含まないため `Narrow` と同じ扱いとする。`CrossEntropyLoss` は整数ラベル target が非微分入力のため合成可能（PyTorch の `create_graph=True` でも整数ラベルには勾配は流れない）。浮動小数の target を持つ損失（`MseLoss`・`PoissonNllLoss`・`GaussianNllLoss` 等）は target を追跡可能な入力として扱い、非微分と一律に見なさない（§21.3 #3082）。`Softmax`／`LogSoftmax` は #1941 是正により本行から除外し「非対象（合成では再現できない数値契約）」へ移した（下表参照） |
| **非対象（resident／fused／CUDA Graph）** | `ResidentLeaf`・`LinearResident`・`LinearAct` | 契約 6（§3）。d_weight がデバイス常駐 staging（`ResidentResolver::fill_resident_weight_grad`）へ直接書き込まれ `Gradients` に現れないため、二階の入力として使えない。CUDA Graph capture（#1349）区間も同様に非対象 |
| **非対象（非追跡ペイロード）** | `QrQ{r}`・`QrR{q}`・`SvdU{s,vh}`・`SvdS`・`SvdVh` | (c) 抵触。多出力ノードが `Tensor<f32>` を直接ペイロードとして持ち、それ自体をテープ上の追跡演算として再構成する経路が未整備 |
| **非対象（合成では再現できない数値契約）** | `Softmax`・`LogSoftmax`（`softmax_vjp_along`／`log_softmax_vjp_along` が縮約後の減算・乗算まで `f64` で保持し最後に 1 回だけ `f32` へ downcast する契約。§2）・`Max`（先勝ちタイ規則。`extremum_first_match_vjp`）・`Min`（同上）・`Var`（分散。`f64` アキュムレータ縮約契約）・`Std`・`VectorNorm`・`MatrixNorm`・`RmsNorm`・`LayerNorm`・`BatchNorm`・`Conv2d`（d_weight／d_bias の `f64` 縮約契約）・`ConvTranspose2d`（同上。イシュー #2067）・`AvgPool2d`・`AdaptiveAvgPool2d`（`f64` 相当縮約契約）・`Cumsum`（`cumsum_vjp_along`〈`:4654`〉が lane ごと `f64` アキュムレータで逆順累積和を構築する契約） | (d) 抵触。`.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64` アキュムレータで統一する」契約・`extremum_first_match_vjp` の先勝ち決定的方式（#1718）は、既存 `Var` 演算（`eq` マスク等）の単純合成では bit 再現できない。子テープで再構成すると縮約順序が変わり 1 階と異なる丸め誤差を生む可能性がある。`Softmax`／`LogSoftmax` も同型: `y=[0.25,0.75]`・上流勾配 `g=[3e38,-3e38]` のような有限入力で `softmax_vjp_along` は有限値を返すが、`Var::mul`／`Var::sum_dims`／`Var::broadcast_to` への素朴な合成（各演算が `f32` で中間値を持つ）では途中の乗算・減算が overflow し `inf`／`NaN` を生む（#1941 是正。codex-review 指摘） |
| **保留（合成経路が未整備）** | `Inv`・`Solve`・`Det`・`Cholesky`・`Dropout`（マスク再利用契約）・`Sort`・`Topk`・`Cumprod`・`Embedding`・`Interpolate`・`MaxPool2d`（索引ベース VJP）・`RnnCell`・`LstmCell`・`LstmHidden`・`GruCell`（時系列ループの再構成）・`HuberLoss`・`BceLoss`・`NllLoss`・`KlDivLoss`（融合カーネル VJP。§2 対応表に含まれない） | (a) 未確認または (d) 未評価。三角ソルブ等の VJP を `Var` 演算として直接合成する経路が未整備（§2）。線形代数系は checkpoint（#1624）と同様に別途の合成方式を要する可能性がある |
| **非対象（非微分演算）** | `OneHot` | VJP が明示ゼロの非微分演算のため、二階微分の対象そのものが存在しない |

上記で 69 variant すべて（対象 26・非対象〈resident/fused〉3・非対象〈非追跡ペイロード〉5・非対象〈数値契約〉15・保留 19・非対象〈非微分〉1）を分類済み。

**70 番目の variant（`Op::Custom`。イシュー #1946。上記分類表は本 variant 新設前の
69 variant 時点のもの）**: `custom autograd Function` プラグイン機構（案 B。
`docs/autodiff-custom-function-decision.md`）の実装で追加された `Op::Custom { inputs,
func: CustomFn }` も「非対象」に分類する。`CustomFunction::backward` はユーザー提供の
数値関数（上流勾配のテンソルを受け取り入力勾配のテンソルを返すのみ）であり、
(a) の基準「VJP が既存 `Var` 演算の合成で表現できる」を構造的に満たさない
（ブラックボックスの host 計算であり `Var` 演算列として再生する手段がない）。
詳細・実装記録は `docs/autodiff-custom-function-decision.md` §14 を参照。

**checkpoint 区間（#1624）との相互作用**: `Tape::checkpoint`／`Var::checkpoint_from` で構成した区間は forward 値を破棄し `recompute_value` で再計算する。子テープ方式で二階勾配を取る際、checkpoint 済みノードの VJP（1 階）を子テープへ記録するには forward 値の再計算（1 階と同じ `recompute_value` 経路）が必要になり、対象 Op（`MatMul`／`Sigmoid`／`Sum`／`Max`）が checkpoint 対象と重なる場合は追加の設計整理を要する（本追記では踏み込まず段階 1 実装 issue へ引き継ぐ）。

**`var_no_grad`／`detach` 葉との相互作用**（#1941 是正: 到達拒否と勾配要求拒否の区別）: 1 階 `backward_impl` は非追跡葉（`requires_grad == false`）への**到達自体は拒否しない**——`backward.rs:316-333` は当該ノードへの寄与を `accumulate` へ渡さず静かに捨てるのみで（`grads[target]` は `None` のまま）、走査自体は継続する。これは `loss = x.mul(&x).mul(&c)`（`x` は学習対象・`c` は `var_no_grad` の定数）のような通常の二階微分パターンで `c` を定数として扱うために必要な挙動であり、拒否してしまうと成立しなくなる。拒否されるのは別の 2 点のみ（実装値を実測して訂正。#1941 追加是正）: (i) **`loss` 自身**が非追跡の場合（`Tape::backward` 冒頭の `requires_grad` 検査。`backward.rs:209-215` の実装は `Err(AutodiffError::Backward(String))` を返す——「勾配追跡対象の祖先を持たない」旨のメッセージ付きであり `GradientTrackingDisabled` ではない）、(ii) 非追跡の葉**自体の勾配値を明示的に要求**した場合（`Gradients::get`。`backward.rs:87-89` の実装は `Err(AutodiffError::GradientTrackingDisabled)` を返す——こちらは「未到達」（`Ok(None)`）とは型で区別される別の分岐であり、`None` を返す契約ではない）。子テープ方式でも同じ区別を踏襲し、子テープ構築前に検査するのは (i)（`loss` の requires_grad）のみとする。非追跡葉への到達自体（寄与の破棄）は子テープでも 1 階と同じ挙動（当該葉への VJP 記録をスキップし定数として扱う）とし、拒否しない（契約 7 を上記のとおり精密化）。

**機構案**: `Op::is_checkpoint_eligible()`（`crates/autodiff/src/tape.rs:1217`）・`Op::for_each_input`（`:1395`）と同型の網羅 match 述語 `Op::supports_create_graph() -> bool` を新設し、非対象 Op に到達した場合は `backward_create_graph` が fail-closed で型付きエラーを返す設計とする（承認事項。§10）。

## 9. API 契約節（#1941 追記・受入条件 2）

以下は「契約案」であり、決裁が要る点はすべて §10 承認事項へ列挙する。

- **シグネチャ案**: `Tape::backward_create_graph(&self, loss: &Var<'_>, child: &Tape) -> Result<CreateGraphResult, AutodiffError>`（`ops` 供給方式は §7 (i) を採用。`child` は呼び出し側があらかじめ構築した空の `Tape`）
- **戻り値**: 1 階 `Gradients`（既存 `backward_impl` の無変更な結果）＋子テープ上に構築した勾配 `Var<'child>`（対象ノードごと `Option`）＋「元テープの葉ノード ↔ 子テープの葉ノード」対応表（`HashMap<NodeId, NodeId>` 等）。元テープの葉を子テープへ写す方法は `Var::to_tape`（#1614。非微分境界・bit 完全一致）を用い、子テープ側で改めて葉として登録する
- **1 階勾配の bit 同一性**（既存契約 1）: 選択肢 (i) 1 階 `Gradients` は無変更の `backward_impl` で得て、子グラフは別パス（`Op::supports_create_graph()` を満たすノードのみを対象に、子テープへ `Var` 演算として再記録する専用の走査）で構築する。子グラフ上で計算した値は 1 階の `Gradients` と REQ-2 統一複合判定で突合する（**推奨**。bit 同一が自明）／選択肢 (ii) 単一パス化し CPU のみ bit 同一を要求する（Metal NT/TN matmul VJP〈#1215〉は REQ-2 契約のため bit 不成立になり、バックエンド間で判定方式が割れる）。採否は決定しない（承認事項）
- **世代契約**: 子テープは独立の `TapeId`／`epoch` を持つ（親と衝突しない）。親の `reset()` 後も子テープは独立して有効（`retain_graph` 契約〈#1749〉と同様に子テープ自身の `reset`／drop まで保持）。`backward_accumulate`（#1749）との併用は対象外とする（子テープ上の勾配蓄積は別途検討）。`Tape: Send` は子テープ・親テープとも維持する
- **エラー契約**: `Op::supports_create_graph() == false` の Op へ到達した場合は fail-closed。既存 `AutodiffError::Backward(String)` を流用する案と、専用 variant（例: `UnsupportedForCreateGraph`）を新設する案を比較する（`AutodiffError` は `#[non_exhaustive]` のため新設自体は破壊的変更にならないが、facade 再エクスポート型の変更は承認事項）。**`requires_grad == false` の葉への到達自体は拒否しない**（§8「`var_no_grad`／`detach` 葉との相互作用」の区別と整合させる。#1941 追加是正）: 子テープ構築前に検査するのは `loss` 自身の requires_grad のみ（§8 (i)。実装は `Err(AutodiffError::Backward(String))` を返す）であり、既存 `GradientTrackingDisabled`（§8 (ii)。`Gradients::get` が非追跡ノードに対して返す型）を子テープ構築の到達時エラーとして再利用するわけではない。子テープ側の `Gradients::get` 相当 API を設ける場合、そこでの明示要求時のみ `GradientTrackingDisabled` を再利用する対象になりうる（承認事項）
- **facade**: newtype `Tape`（`crates/facade/src/lib.rs`）が子テープもラップする設計とし、`new_with_ops` は引き続き非公開のまま（`api_surface.rs` の機械検査を維持）。`docs/compat-api-scope.md` §5「範囲拡張の手続き」の対象となる（正本 REQ-9 改定または本リポのユーザー承認を経る必要がある）
- **REQ-12 整理**: `create_graph`（二階の勾配グラフを構築するか否かの選択）は「カーネル融合の制御」（`docs/fusion-graph-design.md` §3.3 の融合境界）とは別軸である。`docs/spec/archive/04-requirements.pre-behavior.md:280`「autodiff の ops 受け取り構築子はサポート外の内部 API」と同型の整理により、`backward_create_graph` は融合制御 API に該当しないと整理する（承認事項として明記）
- **`docs/fusion-graph-design.md` §3.3 との整合**: 子テープに記録された VJP 演算（`Var` 演算として再表現されたもの）は、子テープ自身の forward 経路として通常の融合対象になりうる（§3.3「backward（VJP）は融合対象外」は**親テープの 1 階 backward**を指す契約であり、子テープ上で `Var` 演算として明示的に記録された二階の「forward」相当の計算列には及ばない、という解釈を採る）。この解釈自体を承認事項とする
- **検証方針案**: 小形状の解析解・`f64` ホスト参照実装・有限差分（案 D）との相互検証。**新規 tolerance／baseline は定めない**

## 10. 承認事項（実装着手の前提）

1. `docs/fusion-graph-design.md` §3.3「VJP は融合対象外」契約の解釈拡張（§9「`docs/fusion-graph-design.md` §3.3 との整合」で示した「子テープ上の再表現には及ばない」という解釈の採否）
2. `ops` 供給方式（§7 の (i)〜(iii) のいずれを採るか。推奨は (i)）
3. 1 階勾配の bit 同一性の判定方式（§9「1 階勾配の bit 同一性」の選択肢 (i)／(ii) のいずれを採るか。推奨は (i)）
4. エラー契約（既存 `AutodiffError::Backward` 流用か専用 variant 新設か）
5. facade 公開面への高階 API 追加（`docs/compat-api-scope.md` §5 手続き）
6. 対象 Op の初期スコープ（§8 の分類表。「対象」区分を実装対象として確定するか）
7. 二階微分の数値判定方式（新規 tolerance／baseline を伴う場合）
8. `Op::supports_create_graph()` 機構の新設可否（§8「機構案」）
9. 段階 1 実装 issue の起票

（#2545／#2546 追記）承認事項 5 について、ルート #2499 本文の一括承認（2026-10-04）の範囲として #2545 で §17.2 の確定形を公開した。記録は §17〜§19。本追記は他の承認事項の状態には言及しない。

## 11. スコープ外（不変）

- reuse／resident 経路（`LinearResident`／`ResidentLeaf`）・CUDA Graph capture（#1349）・線形代数 Op の高階微分
  （#3086 で `Inv`・`Solve`・`Det`・`SlogdetLogAbsDet` は対象へ。残る線形代数 Op の扱いは §30）
- 混合精度（#1625。実装済み〈#1721/#1722〉だが高階微分との相互作用は未検討）・activation checkpointing（#1624。再計算との併用は §8 で言及に留める）
- custom autograd Function（#1623。`Op` enum 拡張の論点は重なるが、本 doc では参照に留め決定しない）

## 12. 出典

- Issue #1622・#1573・#1570・#1941
- `docs/compat-feature-gap.md:312`（§2.11）
- `docs/compat-api-scope.md:248`（§1.3）
- `docs/spec/archive/04-requirements.pre-behavior.md:232`（REQ-9 2026-09-12 追記）・`docs/spec/archive/04-requirements.pre-behavior.md:277-280`（REQ-12）
- `docs/fusion-graph-design.md:789`（backward は融合対象外の見出し）・`:774,782,1873`
- `docs/autodiff-view-recompute-decision.md`
- `docs/autodiff-nograd-leaf-dinput-skip-decision.md`
- `docs/autodiff-retain-graph-accumulate-decision.md`
- `docs/autodiff-checkpoint-design.md` §3.1 点 4
- `docs/autodiff-amax-grad-distribution-decision.md`（`extremum_first_match_vjp` の先勝ち決定的方式）
- `docs/facade-device-transfer-enumeration-design.md`（`Var::device`／`to`／`to_tape`）
- `docs/device-resident-update-design.md` §3.3b
- `docs/public-api-design.md` §3
- `docs/spec/03-poc/poc-v2-2-autodiff/README.md`
- `crates/autodiff/src/grad.rs:127,188,3956,4055,4101,4335,4345,4362,4408,5065,5176,5514,5628`
- `crates/autodiff/src/backward.rs:119,153,194-215`
- `crates/autodiff/src/tape.rs:91-993,1217,1395,1702,1751,1897,2013,2063,2143`
- `crates/autodiff/src/error.rs:19-83`
- `crates/autodiff/src/var.rs:287,309`
- `crates/autodiff/tests/fusion_backend_integration.rs:391-392`
- `crates/facade/src/lib.rs:35-90`
- `crates/facade/tests/api_surface.rs:66-113`

## 13. 実装記録（#1942・段階 2「部分実装」）

自動運転（ユーザー承認待ちを介さない実装 issue）のため、§10 承認事項の
うち内部クレート限定の範囲（trait／API の新規追加は `fandhe_ai_autodiff`
非公開のまま）に限定して実装した。**facade 公開（承認事項 5）は未承認の
まま不実施**。

- **実装物**: `crates/autodiff/src/create_graph.rs`（新規モジュール）に
  `Tape::backward_create_graph(&self, loss: &Var<'_>, child: &'c Tape) ->
  Result<CreateGraphResult<'c>, AutodiffError>` と戻り値型
  `CreateGraphResult<'c>`（`first_order()`・`grad()`・`child_var()`）を
  実装した。`tape.rs` に `Op::supports_create_graph()`（新設。
  `pub(crate)`・網羅 match）・`Tape::has_registered_checkpoints()`（新設）
  を追加し、`Op::for_each_input` を `pub(crate)` へ可視性緩和した
  （本体・網羅性は無変更）。
- **§10 承認事項の採否（本実装時点の確定）**:
  1. `docs/fusion-graph-design.md` §3.3 解釈拡張 → 採用（子テープ上の
     再生は対象外という解釈のまま実装）。
  2. `ops` 供給方式 → §7 の (i)（呼び出し側が子 `Tape` を渡す）を採用。
  3. 1 階勾配の bit 同一性 → §9 の選択肢 (i)（2 パス方式）を採用。
     `backward_create_graph` は既存 `Tape::backward`（無変更）をそのまま
     呼ぶため、1 階勾配は単体で `backward` を呼んだ場合と bit 同一
     （`tests/create_graph.rs::create_graph_first_order_matches_plain_
     backward_and_leaves_parent_intact` で確認）。
  4. エラー契約 → 既存 `AutodiffError::Backward(String)` を流用（専用
     variant は新設せず）。
  5. facade 公開 → **未承認のまま不実施**（内部クレート限定）。
  6. 対象 Op の初期スコープ → `Leaf`・`Add`・`Mul`・`Relu`・`Exp`・
     `Tanh`・`Sigmoid`・`Sum`・`Mean`・`Reshape`・`BroadcastTo` の 11
     variant のみ実装（§8「対象」区分のうち `MatMul`・
     `ScalarUnary`／`ScalarBinary`・`Transpose`／`Permute`／`Narrow`／
     `Concat`／`Contiguous`／`Where`／`MaskedFill`／`Gather`／
     `Scatter`／`Pad`／`MseLoss`／`CrossEntropyLoss` は未実装のまま
     `Op::supports_create_graph() == false` に残し、#1943 等の後続
     イシューへ引き継ぐ）。
  7. 二階微分の数値判定方式 → 新規 tolerance／baseline は定めない
     （§6 の方針どおり）。二階側の子テープ上の演算列は既存 VJP
     ヘルパー（`grad.rs`）とは独立の実装（`Var` 演算の合成）であり
     bit 同一は主張しない。正しさは有限差分突合（1 階解析勾配
     `Tape::backward` の中央差分。`create_graph` を経由しない独立経路）
     ＋代表的合成の閉形式突合で検証した
     （`crates/autodiff/tests/create_graph.rs`）。
  8. `Op::supports_create_graph()` 機構 → 新設（上記）。
  9. 段階 1 実装 issue の起票 → 本 issue（#1942）自体がそれに該当。
- **機構（設計 doc §8「機構案」の実装）**: 祖先集合は `loss` から
  `Op::for_each_input` を辿る走査で求め、`requires_grad == false` の
  ノードでは descend しない（当該部分木はまるごと `child.var_no_grad`
  の定数葉へ変換し、Op 種別を問わず replay しない。`ResidentLeaf`／
  `LinearResident`／`LinearAct` は `requires_grad` の値に関わらず値の
  実体化を試みる前に無条件で `Err` とする）。子テープの葉プレフィックス
  契約（`Tape::reset` doc）を保つため、葉相当（`Op::Leaf`・
  `requires_grad == false` の任意ノード）をすべて先に登録してから、
  残り（`supports_create_graph() == true` の非葉ノード）を昇順で再生
  する 2 段構成とした。
- **checkpoint 併用**: `Tape::has_registered_checkpoints()` が親テープに
  登録済みの checkpoint 区間を検出すると fail-closed に拒否する
  （checkpoint 済みノードの forward 値解放・再計算経路との統合は §8
  「checkpoint 区間との相互作用」のとおり本 issue のスコープ外）。
- **`retain_graph`／`backward_accumulate` との併用**: 子テープは独立の
  `TapeId`／`epoch` を持ち、`Tape::reset`／drop まで保持され続ける
  （§9「世代契約」）ため `retain_graph`（#1749）と同型に複数回
  `child.backward(..)` を呼べる（`tests/create_graph.rs` の Hessian
  各テストが `x` の成分ごとに `child.backward` を反復呼び出しすること
  で検証済み）。`backward_accumulate` との組み合わせは対象外のまま
  （§9 の方針を維持）。
- **数値実測**: CPU（`common::naive_ops()`。ホスト参照実装）でのみ
  実装・検証した。CUDA／Metal は機構上同一経路（`Var` 演算の合成の
  みで新規カーネルを追加していない）だが実機実測は未実施のまま Mac／
  GB10 セッションへ申し送る。
- **facade／compat-api-scope への反映**: `docs/compat-api-scope.md`
  §1.3「高階微分」行・`docs/compat-feature-gap.md` §2.11 を本追記と
  同時に更新した（内部クレート限定の部分実装であることを明記）。

## 14. 実装記録（#1943・§8「対象」区分の `MatMul` 拡張・HVP 例）

親 #1940・前段 #1942 を受け、`Op::supports_create_graph()` の対象を
`MatMul`（**rank 2 × rank 2 限定**）へ拡張し、小型 MLP（`Linear`→
`tanh`→`Linear`）の HVP（ヘッセ・ベクトル積）を有限差分と突合する
統合テストを追加した。§13 の 11 variant からの累積で **12 variant**
が対象になる。

- **`MatMul` の VJP（`crates/autodiff/src/create_graph.rs::build_cgrads`
  の `Op::MatMul` 腕）**: `da = g.matmul_fp32_strict(&bᵀ)`・
  `db = aᵀ.matmul_fp32_strict(&g)`（1 階 `grad.rs::matmul_vjp` の
  rank 2 経路と同一のオペランド順序）を `Var::matmul_fp32_strict`
  （`ops().gemm_fp32_strict` 経由）／`transpose` の合成として子テープ
  へ記録する（当初案の `Var::matmul`〈`ops().gemm`〉から PR #2003
  codex-review 指摘を受けて切り替えた。§14a 参照）。
- **rank≥3 を対象外とした理由**: 1 階 `matmul_vjp` の rank≥3 経路は
  `reduce_batch_axes_f64`（`f64` アキュムレータの broadcast 縮約。
  `.claude/rules/coding-rust.md` の勾配長軸縮約契約）を経由するが、
  子テープ側の [`reduce_to`]（`Var::narrow`＋`Var::add` の `f32` 逐次和）
  はこれを逐語再現しない。PR #1998 の codex-review 指摘（§13 実装記録
  参照）と同型の数値乖離を生みうるため、rank 2 × rank 2 のみを対象
  とした（rank≥3 は `validate_ancestors` が型付き `Err` で事前拒否）。
- **入口検査の新設（`validate_ancestors`）**: `loss` から到達する祖先
  ノードを `Tape::backward_create_graph` の入口で `build_mirror`／
  `build_cgrads` より前に走査し、(a) resident／fused 経路
  （`ResidentLeaf`／`LinearResident`／`LinearAct`）・(b) 未対応 Op・
  (c) rank≥3 の `MatMul` をまとめて `Err(AutodiffError::Backward)` で
  拒否する。**素の `Tape::backward` より前に実行する**——resident
  グラフでは素の `backward` 自体が `AutodiffError::InvalidArgument`
  （`DeviceParamStore::backward` を使えという誤誘導的なメッセージ）を
  返してしまうため、順序を入れ替えて正確な型付きエラーを先に返す
  ようにした（§13 時点の実装では `self.backward(loss)?` が
  `collect_ancestors`／検査より先だったが、本 issue でこの順序自体を
  入れ替えた）。拒否時は `child` へ一切書き込まれない
  （`crates/autodiff/src/optim/device_store.rs::tests::
  create_graph_rejects_resident_path_with_typed_error` で resident
  経路の型付き拒否・`child.is_empty()`・拒否後も通常の
  `store.backward(&tape, &loss)` が成功することを検証済み）。
- **数値契約**: 子テープの `MatMul` VJP は `Var::matmul_fp32_strict`
  （= `ops().gemm_fp32_strict`）経由であり、1 階 `matmul_vjp`（同じく
  `ops.gemm_fp32_strict` 経由）と入口が揃っている。CPU バックエンドは
  両者が同一カーネルへ帰着するため bit 同一で、CUDA TF32 opt-in
  （`docs/cuda-tf32-optin-api-decision.md`）が有効な場合も 1 階
  `matmul_vjp` と同じく常に FP32 厳密のまま計算されるため
  `first_order()` との bit 一致が崩れない（§14a）。本モジュールは
  元々「子テープの数値方式は一般に bit 同一を主張せず、正しさは
  有限差分突合で検証する」立場（`create_graph.rs` モジュール doc）の
  ためこの整理はその範囲内に収まる。tolerance／baseline は無変更。
- **テスト**: `crates/autodiff/tests/create_graph.rs` に以下を追加（31
  件が全 green。CPU `common::naive_ops()` でのみ検証）。
  - `hessian_matmul_quadratic_w_matches_finite_difference_and_closed_form`／
    `hessian_matmul_quadratic_x_matches_finite_difference`: matmul の
    二次形式で `da`／`db` 両腕を網羅し、閉形式（`2・XᵀX ⊗ I`）とも突合。
  - `hessian_linear_with_bias_w_matches_finite_difference`／
    `_b_matches_finite_difference`: `MatMul`→`Add`（bias パターン）の
    合成（`nn::Linear` 既定 forward 経路と同型）。
  - `hessian_via_nn_linear_forward_matches_manual_composition`:
    `nn::Linear::from_parameters(..).bind(&tape).forward(..)` 経由の
    2 階勾配が手動 `matmul`＋`add` 合成と数値的に一致することを確認。
  - `hvp_small_mlp_matches_finite_difference`: 2 層 MLP（`Linear`→
    `tanh`→`Linear`。二乗誤差 loss は未対応 `Var::sub` を避け
    `add`＋自乗＋`mean` で構成）の HVP（`Σ_p grad_p・v_p` を子テープ上で
    合成し再度 `backward`）を、`create_graph` を経由しない独立な方向
    微分の中央差分と突合。判定は既存 `common::req2_close`（REQ-2
    統一複合判定）のみを使用し、tolerance は変更していない。
  - `create_graph_rejects_unsupported_op_sub`（旧
    `create_graph_rejects_unsupported_op_matmul` を置き換え）・
    `create_graph_rejects_fused_linear_act`・
    `create_graph_rejects_rank3_matmul`: いずれも `child.is_empty()`
    まで確認する fail-closed 契約テスト。
- **残る対象外事項**: `ScalarUnary`／`ScalarBinary`（`Var::sub` 等）・
  `Transpose`／`Permute`／`Narrow`／`Concat`／`Contiguous`／`Where`／
  `MaskedFill`／`Gather`／`Scatter`／`Pad`／`MseLoss`／
  `CrossEntropyLoss`（§8「対象」区分の残り）は引き続き未実装のまま
  `Op::supports_create_graph() == false`。facade 公開（§10 承認事項 5）
  も引き続き未承認のまま不実施。checkpoint 併用・rank≥3 matmul の
  対応は後続イシューへ引き継ぐ。
- **CUDA／Metal 実機実測**: CPU（`naive_ops()`）でのみ検証済み。新規
  カーネルは追加していない（既存 `Var::matmul_fp32_strict`／
  `transpose` の合成のみ）が、実機実測は未実施のまま Mac／GB10
  セッションへ申し送る。
- **facade／compat-api-scope への反映**: `docs/compat-api-scope.md`
  §1.3「高階微分」行・`docs/compat-feature-gap.md` §2.11 を本追記と
  同時に更新した。

## 14a. 是正記録（PR #2003 codex-review 指摘・イシュー #1943）

§14 時点の実装は 2 点の精度契約上の問題を含んでいた。いずれも
codex-review（PR #2003）の指摘を受けて是正した。

- **問題 1（P1・`build_cgrads` の `Op::MatMul` 腕）**: 当初 `da =
  g.matmul(&bᵀ)`・`db = aᵀ.matmul(&g)`（`Var::matmul` = `ops().gemm`）
  として子テープへ記録していたため、CUDA TF32 opt-in
  （`set_cuda_gemm_precision`）が有効な間、1 階 `grad.rs::matmul_vjp`
  （`ops.gemm_fp32_strict` 経由で常に FP32 厳密）が守る
  「バックプロパゲーションは常に FP32 厳密」という契約が、二階微分の
  記録経路でだけ TF32 相当まで精度低下していた。`Var::matmul_fp32_strict`
  （`crates/autodiff/src/var.rs`。`ops().gemm_fp32_strict` を forward
  値の計算に使う以外は `Var::matmul` と同一の `pub(crate)` メソッド）
  を新設し、`build_cgrads` の `Op::MatMul` 腕をこちらへ切り替えた。
- **問題 2（P1・checkpoint との相互作用）**: `Var::matmul_fp32_strict`
  も記録するノードは通常版と同じ `Op::MatMul(a, b)` であり、`Op::
  MatMul` は `is_checkpoint_eligible() == true`（`docs/
  autodiff-checkpoint-design.md`）。区別する情報が `Op` 側にないため、
  子テープ上で `g`（`matmul_fp32_strict` の結果）から `h = g.mul(&g)?.
  sum(None)?` を作り `h.checkpoint_from(&[])` を呼ぶと `g` が解放対象
  になり、後続 `child.backward(&h)` の再計算（`tape.rs::
  recompute_value` の `Op::MatMul` 分岐）が非厳密な `matmul_forward`
  （`ops.gemm`）を使ってしまい、問題 1 と同じ精度低下が checkpoint
  経由で再発する経路があった。`TapeNode`（`tape.rs`）へ `fp32_strict:
  bool` フィールド（既定 `false`）を追加し、`Var::matmul_fp32_strict`
  が `push_eager` 直後に戻り値ノードへ限定して `true` を立てる。
  `release_checkpoint_region`（`Tape::register_checkpoint`／
  `Tape::release_checkpoints_ending_at` 共通の解放ロジック。唯一の
  `is_checkpoint_eligible()` 呼び出し箇所）の判定を `node.op.
  is_checkpoint_eligible() && !node.fp32_strict` へ変更し、フラグが
  立ったノードは checkpoint 区間に含まれても解放されない（`value`
  は常に厳密精度のまま保持され、`recompute_fallible`／`recompute_
  infallible` がこのノードを再計算する経路へは一切到達しない）よう
  にした。`Op::MatMul` の通常版（`Var::matmul`）・他の全 Op variant の
  checkpoint 適格性は無変更。
- **影響範囲**: `TapeNode` を直接構築する全箇所（`tape.rs` の
  `push_eager`／`push_leaf`／`push_resident_leaf`／`push_view`／
  `push_lazy`、`grad.rs` のテストフィクスチャ 3 箇所）へ
  `fp32_strict: false` の初期化を追加。フィールド追加自体が構造体
  リテラルの網羅性によりコンパイルエラーで検出されるため、更新漏れ
  はビルドで機械的に防がれる。
- **CUDA／Metal 実機実測**: 問題 1・2 とも数値契約の是正であり新規
  カーネルは追加していない。実機実測は未実施のまま Mac／GB10
  セッションへ申し送る（§14 の既存申し送りと同一）。

## 15. facade 公開の保留記録（イシュー #2063）

イシュー #2063「facade: 高階微分 API の公開面追加」の実装着手時
（2026-09-19・main HEAD `adcf468a`）に、`gh issue view 2063 --comments`・
`gh issue view 2059 --comments`（親 issue）を確認したところ、§10
承認事項 5「facade 公開面への高階 API 追加」を対象とするリポジトリ
所有者の明示的な承認コメントは存在しなかった（#2063 のコメントは
2026-09-19T13:20Z の「実装保留（ユーザー承認待ち）」通知 1 件のみ、
親 #2059 はコメント 0 件）。issue が起票されていること自体は
承認事項 5 の承認にはならない（前例: #1955／#1758／#2017 はいずれも
明示的な承認コメントが先行してから facade 実装に着手している）。

自動運転（承認待ち不可）かつ判断は安全側に倒す方針、`docs/
compat-api-scope.md` §5（範囲拡張は経路 1／2 の承認必須）、`.claude/
rules/security.md`（自己修復による無断拡大禁止）に基づき、本 issue
では `crates/facade/src/**`・`crates/autodiff/**` を一切変更せず、
`crates/facade/tests/api_surface.rs` に否定ガード 2 件
（`facade_does_not_reexport_create_graph_result`・`facade_tape_does_
not_expose_backward_create_graph_method`）を追加して「facade 未公開」
状態を機械固定した（`facade_does_not_reexport_custom_function`・
`facade_tape_does_not_expose_custom_forwarding_method`〈§10 承認事項
5 と同種の未承認公開面〉と同型の走査）。

承認取得後に実施する変更範囲（事前提示。#2063 コメント本文と同一）:

- `crates/facade/src/lib.rs`: `pub use fandhe_ai_autodiff::
  CreateGraphResult;`（1 行の再エクスポート）・`impl Tape` への
  `backward_create_graph` 委譲メソッド 1 件（`&self.0.
  backward_create_graph(loss, &child.0)` を返すだけの薄い委譲。
  `transfer`／`rnn_forward_seq` と同型）
- `crates/autodiff/src/create_graph.rs`: モジュール doc の
  「facade 非公開」記述を「facade 公開済み」へ更新（ロジック変更なし）
- `crates/facade/tests/api_surface.rs`: 上記否定ガード 2 件を削除し、
  ソース走査による正ガード・facade 経由の到達性テストへ差し替え
- `docs/compat-api-scope.md`・`docs/compat-feature-gap.md`: 実装記録・
  適用記録の追記

イシューは close せず、承認取得後に別 PR で経路 B（公開実施）を行う。

（#2545／#2546 追記）本節の保留は #2545 で解除済み。事前提示した変更範囲との対応は §19。

## 16. 実装記録（イシュー #2062・§8「対象」区分の残り Op 拡張）

`Op::supports_create_graph()`（`tape.rs`）が判定する対象を、#1942・
#1943 で実装済みの 12 variant から以下へ拡張した。数値方式・doc の
出典は `crates/autodiff/src/create_graph.rs`（`scalar_unary_
replayable`／`scalar_binary_replayable`・`replay_op`／`build_cgrads`
の各腕コメント）を正とし、本節では要点のみ記す。

- **`Transpose`・`Permute`・`Narrow`・`Concat`・`Contiguous`・`Where`**:
  無条件で対象。`replay_op` は既存 `Var` の公開メソッド
  （`transpose`／`permute`／`narrow`／`Var::cat`／`contiguous`／
  `Var::where_cond`）へ薄く委譲する。`build_cgrads` は 1 階 VJP
  （`grad.rs`）と同型の構成（対合性・Split⟷Concat 双対性・恒等・
  `grad.rs::inverse_permutation` の再利用〈`pub(crate)` 化〉）。
- **`ScalarBinary`（既知 13 variant）**: `scalar_binary_replayable` が
  すべて `true` を返す。`replay_op` は `Var::scalar_binary`
  （`pub(crate)`。同一 crate のため呼べる）への委譲で variant 分岐が
  不要。`build_cgrads` は 1 階 VJP（`eval::scalar::binary_partials`）の
  式をそのまま `Var` 演算へ写す（`Sub`／`Mul`／`Div`／`Pow`〈`a==0`／
  `b==0` ガードは host マスク〉／`Maximum`／`Minimum`〈勝ち／タイ／
  `NaN` の 3 分類 host マスク〉／比較 6 種〈直接ゼロ定数。`0 * upstream`
  を経由せず `inf`／`NaN` 汚染を避ける〉）。broadcast 縮約は
  `reduce_bias_grad_var`（1 階の `reduce_bias_grad` と同一の bias
  パターン判定）を使う。
- **`ScalarUnary`（`Gelu`・`GeluTanh` を除く既知 variant）**:
  `scalar_unary_replayable` が `Neg`・`Abs`・`Sqrt`・`Log`／`Log2`／
  `Log10`・`Sin`／`Cos`／`Tan`・`Relu`／`Exp`／`Tanh`／`Sigmoid`
  （既存）・`Silu`・`Hardswish`・`LeakyRelu`・`Elu`・`Softplus`・
  `Clamp`・`PowScalar` を `true` にする。滑らかな variant は写し
  （`x_m`／`y_m`）から `Var` 演算で係数を合成し（`eval::scalar::
  unary_grad_factor` の式の順序を踏襲）、区分定数な variant（`Abs`・
  `LeakyRelu`・`Elu`・`Softplus`・`Clamp`・`Hardswish`）は host マスク
  （`mask_from_pred`）＋`Var::where_cond` で選択する（`vjp_elementwise_
  mul` のゲート付き乗算と異なり、素の `g.mul(&0/1 定数)` は `inf * 0 =
  NaN` を生みうるため使わない）。`Gelu`（誤差関数版）は導関数が `erf`
  を要し `Var` 演算の合成だけでは再現できないため対象外のまま
  （`.claude/rules/deps-policy.md` により `erf` crate 依存は追加不可）。
  `GeluTanh` は式の複雑さから本イシューでは見送り、`false` のまま残す
  （後続イシューへ引き継ぐ）。`PowScalar` は `Var` 側に公開 API がなく
  （スカラー指数版は CUDA／Metal カーネル未実装のため `Var::pow` は
  Var×Var 限定）現状は到達不能だが、`Op::ScalarUnary { op:
  PowScalar { .. }, .. }` が将来公開されたときに備え実装だけ済ませて
  ある。
- **`Op::Pad`／`Op::MaskedFill`／`Op::Gather`／`Op::Scatter`／
  `Op::MseLoss`／`Op::CrossEntropyLoss`**: 本イシューのスコープ外の
  まま残す（`supports_create_graph` は `false`）。`Pad`／`MaskedFill`
  は置換定数 `value` を `Op` payload が保持しないため、子テープでの
  forward 再生に `value: f32` フィールド追加が必要（設計は Plan 段階
  で確定済みだが本イシューの実装時間の都合で見送った）。`Gather`／
  `Scatter` は索引付き scatter_add／scatter の子テープ再生、
  `MseLoss`／`CrossEntropyLoss` は損失関数の閉形式 VJP 合成が必要で、
  いずれも後続イシューへ引き継ぐ（`.claude/rules/
  out-of-scope-tracking.md`）。
- **既知の不整合（スコープ外・記録のみ）**: 子テープの `Op::
  BroadcastTo` 腕は `reduce_to`（f32 逐次和）のままだが、1 階
  `grad.rs::Op::BroadcastTo` は codex-review P1 是正で `reduce_bias_
  grad` へ変更済み（2026-09-12）。bias パターン（`[m,n]` → `[1,n]`
  の明示 broadcast）で子テープと 1 階が数値的に乖離しうる。本イシュー
  では触れず、別イシュー化を PR 側で提案する。
- **CUDA／Metal 実機実測**: 新規カーネルは追加していない（既存
  `Var` 演算の合成のみ）ため機構上 REQ-2 非後退。実機実測は Mac／GB10
  セッションで `cargo test -p fandhe-ai-autodiff --test create_graph`
  を実バックエンド `ops` で再実行する手順として
  `docs/perf/logs/create-graph-remaining-ops-2062/README.md` へ申し
  送る。
- **有限差分突合テストの件数（中断復旧・#2062 継続実装）**:
  `crates/autodiff/tests/create_graph.rs` は 51 件（`Hardswish` の
  interior／飽和境界の 2 件を追加）。`Hardswish` の 2 階マスク境界
  （`mask_from_pred` の `<=`／`>=`）を `tensor-core::scalar_op::
  hardswish_grad` の飽和域境界規約（`x <= -3.0`／`x >= 3.0` で定数
  勾配・曲率 0）へ一致させる回帰テストを追加した（境界ちょうどは
  1 階導関数自体が不連続な kink 点のため有限差分突合の対象にできず、
  解析 Hessian が飽和域〈曲率 0〉を使うことを直接検査する形とした）。
  `Maximum`／`Minimum`（勝ち／タイ／`NaN` の 3 分類）は `Var::
  scalar_binary` が `pub(crate)` のため統合テスト（別クレート扱い）
  から呼べず、`Op::Contiguous` と同じ理由で `crates/autodiff/src/
  create_graph.rs` 内部の `#[cfg(test)] mod maximum_minimum_tests` へ
  3 件追加した（勝ち／負け／タイの対角曲率突合 2 件・`NaN` 要素の
  1 階勾配ゼロと子テープ再構成が `Tape::backward` 経路と bit 一致
  することの突合 1 件）。`Var` に `maximum`／`minimum` の公開ラッパー
  は存在しない（`ScalarBinaryOp::Maximum`／`Minimum` を直接公開する
  メソッドが `var.rs` に未実装のまま）ため、facade はもちろん通常の
  `Var` API からも到達不能——このギャップの解消は本イシューのスコープ
  外として別イシューへ引き継ぐ。

内部ホスト名・秘密情報は含めない。


## 17. facade 公開形の確定記録（イシュー #2544）

基準コミット: `origin/main` `89bb480a`。ルート #2499 → Phase 3 #2542 → #2543
（高階微分の公開）の第 1 段として、§5・§10・§15 に**書かれた形**を確定形として
読み出し、`fandhe-ai =0.10.0` に対する非破壊性を論点別に確認した記録。
本節は既存節（§5／§10／§15）を書き換えず、承認範囲を超える新しい形は導入しない
（ルート #2499 の一括承認〈2026-10-04〉は決定記録に書かれた形にのみ及ぶものとして読む）。

### 17.1 論点の判定（推奨形が一意に記載済みか）

| 論点 | 記録上の根拠 | 判定 |
|------|-------------|------|
| 方式 | §5 主案 A-2（子テープ方式） | 確定 |
| `ops` 供給 | §7 (i)（呼び出し側が空の子 `Tape` を渡す）。§10 承認事項 2 の推奨と同一 | 確定 |
| facade の型 | §9「facade」: newtype `Tape` が子テープもラップ・`new_with_ops` は非公開維持 | 確定 |
| 公開シグネチャ・配置 | §15「承認取得後に実施する変更範囲」: crate ルートの再エクスポート 1 行＋`impl Tape` への薄い委譲 1 件 | 確定 |
| エラー型 | §9 の比較のうち既存 `AutodiffError::Backward(String)` 流用（専用 variant 新設なし）。§15 の変更範囲にも variant 追加がない | 確定 |
| 1 階勾配 bit 同一性 | §9 選択肢 (i)（2 パス方式。1 階は無変更の `backward_impl`） | 確定 |
| `tape.child()` 等の補助ヘルパー | §7 (i) の評価欄に言及があるのみで §15 の変更範囲に含まれない | 含めない（17.3） |

未決・複数案のまま残る論点はないため、承認依頼のための停止は行わない。

### 17.2 確定形

- **再エクスポート**: `crates/facade/src/lib.rs` の crate ルートに `pub use fandhe_ai_autodiff::CreateGraphResult;`
- **委譲メソッド**: facade `impl Tape` に
  `pub fn backward_create_graph<'c>(&self, loss: &Var<'_>, child: &'c Tape) -> Result<CreateGraphResult<'c>, AutodiffError>`
  を追加し、本体は `self.0.backward_create_graph(loss, &child.0)` のみとする
  （`transfer`／`rnn_forward_seq` と同型の薄い委譲。§15 本文の先頭 `&` は表記揺れであり、戻り値は所有値の `Result`）。
  `child` は facade の newtype `Tape`。子テープは既存の `fandhe_ai::tape()`／`tape_for(parent.device())` で構築する
- **エラー型**: 既存 `AutodiffError`（`#[non_exhaustive]`・0.10.0 で再エクスポート済み）の既存 variant のみ。
  `Backward(String)`（未対応 Op・同一テープ指定・非空の子テープ・checkpoint 併用・resident／fused 経路・rank≥3 matmul 等）、
  `TapeMismatch`、`DeviceMismatch`、`GradientTrackingDisabled` ほか内部から伝播しうる既存 variant。新規 variant は追加しない
- **`CreateGraphResult` の公開メソッド**: `first_order() -> &Gradients`、
  `grad(&Var) -> Result<Option<Var<'c>>, AutodiffError>`、`child_var(&Var) -> Result<Option<Var<'c>>, AutodiffError>` を無変更で公開
  （`crates/autodiff/src/create_graph.rs`）。フィールドは非公開のため外部構築不可。
  シグネチャに現れる `Gradients`・`Var`・`AutodiffError` はいずれも 0.10.0 で facade 再エクスポート済みで、
  `NodeId`／`TapeId`／`BackendOps` は露出しない
- **モジュール配置**: 新規モジュールなし（crate ルート＋既存 `Tape` 型上のメソッド）

### 17.3 本公開形に含めないもの

- `tape.child()` 等の補助ヘルパー（§15 の変更範囲に無く、一括承認の範囲を広げない）。#2545 で追加しない
- `TapeRef::backward_create_graph`、`new_with_ops` への到達経路（REQ-12 の非公開維持）
- HVP 専用 API（案 C）、`backward_accumulate` 併用、checkpoint 併用、残る非対象 Op の拡張
- いずれも必要になれば別途「決定記録の作成 → ユーザー承認」の 2 段を経る

### 17.4 `fandhe-ai =0.10.0` 非破壊確認（`v0.10.0` タグ対 `89bb480a`）

| 論点 | 確認結果 |
|------|---------|
| crate ルート `CreateGraphResult` の再エクスポート | 0.10.0 の facade `lib.rs` に `CreateGraph`／`backward_create_graph` の出現が 0 件。追加のみ（minor）。利用者側 glob import との同名衝突は Cargo SemVer ガイド上 minor 扱いで、既存の再エクスポート追加と同じ受容 |
| `Tape::backward_create_graph` | 0.10.0 `Tape` に同名メソッドなし（`api_surface.rs` の否定ガード 2 件〈`facade_does_not_reexport_create_graph_result`・`facade_tape_does_not_expose_backward_create_graph_method`〉が同タグに存在＝未公開の証跡）。inherent メソッド追加のみで既存メソッドの意味論は不変 |
| エラー型 | `AutodiffError` は 0.10.0 で `#[non_exhaustive]` かつ再エクスポート済み。使用 variant（`Backward`・`TapeMismatch`・`DeviceMismatch`・`GradientTrackingDisabled`）はすべて 0.10.0 に存在し、variant 追加なし |
| 戻り値型に現れる型 | `Gradients`／`Var`／`AutodiffError` は 0.10.0 で公開済み。新たな内部型の露出なし |
| 子テープ構築 | 既存 `tape()`／`tape_for(Device)`／`Tape::device()` が 0.10.0 に存在し、新規構築子は不要。`new_with_ops` 非公開は不変 |
| 内部シグネチャ | `backward_create_graph` と `CreateGraphResult` の公開メソッド（`first_order`／`grad`／`child_var`）は `v0.10.0` と `89bb480a` で差分なし |
| 既存 1 階 backward | `backward_create_graph` は既存 `Tape::backward` を無変更で呼ぶのみ（§13）で、`Tape::backward` の意味論は不変 |

結論: 追加のみ（minor 相当）で 0.10.0 に対する破壊的変更はない。tolerance／baseline／ガードレール閾値／依存は変更しない。

### 17.5 後続イシューへの申し送り

- #2545: 17.2 の確定形のみを実装する（`create_graph.rs` のモジュール doc 更新を含む）。17.3 の項目は追加しない
- #2546: 否定ガード 2 件の正ガード化、`docs/compat-api-scope.md` §5 適用記録、`docs/compat-feature-gap.md` の更新
- #2063（先行 issue）のクローズ判断は本節の範囲外

## 18. 実装記録（#2545）

- §17.2 の確定形のみを実装した: crate ルート `pub use fandhe_ai_autodiff::CreateGraphResult;`（1 行）と facade `Tape::backward_create_graph`（`self.0.backward_create_graph(loss, &child.0)` の薄い委譲 1 件）。autodiff 側のロジック変更なし（`create_graph.rs` のモジュール doc のみ更新）。§17.3 の項目は追加していない
- **ガード反転の前倒し**: §17.5 は否定ガード 2 件の正ガード化を #2546 に割り当てていたが、公開と同時にそれらが失敗し `cargo test --workspace` が green にならないため、#2545 で `tests/api_surface.rs` を正ガード 4 件（再エクスポート形状・薄い委譲本体・宣言インベントリ・シグネチャ到達性）へ置き換えた（#2727・#2729〜#2731 と同じ運用）
- **#2546 の残りスコープ**: `docs/compat-api-scope.md` §5 適用記録・`docs/compat-feature-gap.md` §2.11 の更新（必要なら追加のガード強化）。**#2546 で実施済み（§19）**
- 公開経路テストは `crates/facade/tests/create_graph_facade.rs`（CPU 9 件・GPU `#[ignore]`）と `Tape::backward_create_graph` の doctest。GPU 実機手順は `docs/perf/logs/create-graph-facade-2545/README.md`

## 19. facade 公開の実装記録（#2545／#2546）

§17.2 の確定形は PR #2735（#2545。`0e5737f1`）で公開済みである。承認の範囲はルート #2499 本文の一括承認（2026-10-04）に基づく §17 のとおりで、本節はそれを超える承認を主張しない。本節は #2546 による記録であり、公開面は変更しない。

### 19.1 公開した名前

- crate ルート `pub use fandhe_ai_autodiff::CreateGraphResult;`（1 件）
- facade `Tape::backward_create_graph<'c>(&self, loss: &Var<'_>, child: &'c Tape) -> Result<CreateGraphResult<'c>, AutodiffError>`（本体は `self.0.backward_create_graph(loss, &child.0)` の 1 行委譲）
- `CreateGraphResult` の公開メソッド `first_order`／`grad`／`child_var`（無変更）

### 19.2 ガード反転の対応表

| #2063 の否定ガード | 現行の正ガード（`crates/facade/tests/api_surface.rs`） |
|---|---|
| `facade_does_not_reexport_create_graph_result` | `facade_reexports_create_graph_result_in_approved_shape`（`lib.rs` の 1 行再エクスポートのみ許可） |
| `facade_tape_does_not_expose_backward_create_graph_method` | `facade_tape_backward_create_graph_is_thin_delegation`（宣言の存在＋本体 `self.0.backward_create_graph(loss, &child.0)` の固定） |
| （新設） | `workspace_declares_backward_create_graph_only_in_approved_locations`（workspace 内の `fn backward_create_graph` は autodiff 本体 1＋facade 委譲 1 のみ） |
| （新設） | `tape_backward_create_graph_is_reachable_via_facade`（公開シグネチャ固定＋CPU 最小呼び出し） |

反転の実施は #2735（#2545 での前倒し。§18）で、#2546 では判定ロジック・メッセージとも変更していない。追加のガード強化は不要と判断した。理由は次のとおり。

- 宣言インベントリが facade 側の `backward_create_graph` を 1 件に固定しており、同ファイル内で `TapeRef` 版などを追加すると件数 2 で fail-closed に検出される
- create_graph 用の `*HoldDoctestGuard`（部分反転が必要な doctest プローブ）は存在しない
- 4 正ガードの失敗メッセージは既に §17.2 を根拠としている

### 19.3 テスト・利用例

- `Tape::backward_create_graph` の rustdoc doctest
- `crates/facade/tests/create_graph_facade.rs`（#2545 の CPU 9 件・GPU `#[ignore]` 群）
- #2546 で追加した 2 件（CPU のみ・tolerance は新設せず既存 `req2_close` を使用）:
  - `child_built_with_tape_for_parent_device_works`（§17.2 の子テープ構築 `tape_for(parent.device())`・ミラー取得・2 階微分の閉形式一致）
  - `rejects_parent_with_registered_checkpoint_via_facade`（facade 到達可能な `Var::checkpoint_from` で登録した親を `Err(AutodiffError::Backward(_))` で拒否し、子を変更しない）

### 19.4 保留継続（承認範囲外）

§17.3 の列挙をそのまま維持する。

- `tape.child()` 等の子テープ構築ヘルパー
- `TapeRef::backward_create_graph`、`new_with_ops` への到達経路
- HVP 専用 API（案 C）、`backward_accumulate` 併用、checkpoint 併用、残る非対象 Op の拡張

### 19.5 数値契約・実機・互換性

- tolerance／baseline／ガードレール閾値は不変。数値判定は REQ-2 統一複合判定のまま
- GPU 実機手順は `docs/perf/logs/create-graph-facade-2545/README.md` の申し送りが有効（#2546 の追加テストは CPU のみ）
- `Cargo.toml`／`Cargo.lock`・`docs/spec/` は不変。`fandhe-ai =0.10.0` に対する非破壊の結論は §17.4 を参照
- 適用記録は `docs/compat-api-scope.md` §5、追記は `docs/compat-feature-gap.md`

### 19.6 §15 事前提示の変更範囲との対応

| §15 の事前提示 | 実施 |
|---|---|
| `crates/facade/src/lib.rs` の再エクスポート＋委譲メソッド | #2735（#2545） |
| `crates/autodiff/src/create_graph.rs` のモジュール doc 更新 | #2735（#2545） |
| `api_surface.rs` の否定ガード 2 件の差し替え | #2735（#2545。§19.2） |
| `docs/compat-api-scope.md`・`docs/compat-feature-gap.md` の記録 | #2546（本節） |

## 20. 2026-10-11 所有者判断の反映（#3020）

- §16 が「スコープ外のまま残す」とした Op 群（`Pad`・`MaskedFill`・`Gather`・`Scatter`・`MseLoss`・`CrossEntropyLoss` ほか）と §19.4 の保留継続は、D-A により対象 Op 拡張として実装へ進む（#3075）。
- Gelu（erf）は依存追加不可の制約が従来どおり残る。
- 基づく判断: 2026-10-11 の所有者判断 D-A（推奨形で一括承認。#3018 ツリー起票の根拠。`compat-api-scope.md` §5 末尾の適用記録を参照）。本節は記録の反映であり新規承認ではない。
- 各 issue で本記録に公開形を書き、その形のまま実装まで進む。記録に形が無い点だけ承認依頼へ戻す。
- 依存・`unsafe`・tolerance・baseline・`docs/spec` は変更していない。既存本文は書き換えていない。

## 21. create_graph の対象 Op 拡張の範囲と族ごとの二階 VJP 方針（#3076・親 #3075）

- 基準コミットは `origin/main` `27e0472d`。本節の `file:line` はこのコミットで確かめた（`tensor-core/src/scalar_op.rs` 以外は `crates/autodiff/src/` 配下）。
- 本節は設計判断だけを書く。コード・依存・`unsafe`・tolerance・baseline・`docs/spec`・既存節の本文は変えていない。根拠は §20（2026-10-11 の D-A）で、新しい承認ではない。

### 21.1 共通方式

**(1) 不変条件**
- 1 階の `Tape::backward` と `CreateGraphResult::first_order()` は親テープで加工せずに計算する。bit 同一は構造上保たれる（§3 契約 1・§9 選択肢 (i)）。
- 子テープ上の `cg.grad(..)` は 1 階勾配と REQ-2 統一複合判定で突き合わせる（§9 (i)）。bit 同一は要求しない。V3 を採る族だけは値が bit 同一になる。
- 新しい tolerance・baseline は作らない。

**(2) 再生 R**
- `replay_op` は公開 `Var` メソッドへ薄く委譲する（#2062 と同形）。forward と同じカーネルを通るので写しの値は親と一致する。
- 再生に必要で payload に無い値は `Op` へ足す。`Op` は `pub(crate)` なので公開 API には影響しない。

**(3) 二階 VJP の構成方式**

| 方式 | 内容 | 前例 |
|---|---|---|
| V1 | 1 階 VJP の式を replayable な `Var` 演算の合成で子テープへ書く（f32） | #2062 の `Silu` など |
| V2 | 選択・区分定数の部分は親の記録値からホストでマスク・索引を作り、`where_cond`／`gather`／`scatter` で選ぶ。マスク規則は 1 階と同じなので先勝ちタイが保たれる。`g.mul(0/1 定数)` は `inf*0=NaN` を生むので使わない | `mask_from_pred`（`create_graph.rs:1353`）、`Maximum`／`Minimum` の 3 分類 |
| V3 | 値は 1 階 VJP と同じホスト関数（f64 縮約契約を持つもの）で計算し、構造は V1 の合成グラフを入力に、VJP が前方値に依存しない Op タグ（`Contiguous`〈恒等〉・`Sum`）で `Tape::push_eager` する。値は 1 階と bit 同一、二階の微分は合成グラフを流れる。ホスト関数は `pub(crate)` にする（#2062 の `inverse_permutation` と同様）。孫テープで再生すると合成側の f32 が再計算されるが、この差は REQ-2 の範囲で受け入れる | `reduce_bias_grad_var`（`create_graph.rs:1310`） |
| V4 | 1 階 VJP そのものを専用 Op にし、その VJP を手で書く。§4／§5 が案 B を一般方針として退けているので既定では採らない。採る族は個別に理由を書く | なし |

**(4) 閉包性**
- `jvp_create_graph`（`functional_ops.rs:742`、`:799` の `child.backward_create_graph(&prod, grandchild)`）は子テープをさらに孫テープへ再生する。#3087 は jacfwd が拡張 Op を通ることを確かめる。
- したがって `build_cgrads` が子テープへ積むノードは、すべて `supports_create_graph == true` でなければならない。族の節に「積む Op」を書き、他の族・fail-closed に依存する場合は 21.4 の依存順に載せる。

**(5) 数値契約**
- f64 縮約は原則 V3。overflow 回避は 1 階の回帰ベクトル（§8 の `y=[0.25,0.75]`・`g=[3e38,-3e38]` など）を族のテストで必須にする。先勝ちタイは V2。
- **中間値の overflow（V3 の値補正では防げない）**: V3 はノードの最終値だけをホスト関数に置き換えるので、構造側の合成グラフが f32 で持つ中間値（例: `x=1e20` の二乗が `inf`、そこから `rstd=0`）は二階微分・孫テープ再生にそのまま使われる。したがって f64 縮約契約を持つ族は、V3 の値補正に加えて次のいずれかで中間統計量を安全に作ることを族の節に明記する。(S1) スケール付き合成: 行ごとの最大絶対値 `s`（ホスト定数。全ゼロ行・全要素が 0 の行では `s=0` となり `x/s` が `NaN` になるため、`s=0` の行は正のスケール `s=1` を使う規則とする。`x` が全ゼロなら二乗和は 0 で、正の `eps` を持つ `LayerNorm`・`RmsNorm` の統計量・入力勾配は 1 階と同じく有限になる）で `x/s` を作ってから二乗和・rstd を合成し、`rstd = rstd_scaled / s` で戻す。孫テープ再生でも同じスケール付き構造が再計算される（ただし upstream・weight・`rstd` の組み合わせで構造の中間値が f32 を超えうるので、構造の各段が f32 に収まることは族ごとの総括的な適用判定で確かめ、overflow しないことの保証はその判定を通った入力に限る。#3078 は §27.3）。**eps の値域保護（S1 の適用条件）**: スケール後の統計量に載せる `eps` は `eps/s²` に変換する。これを f64 で計算して f32 へ丸めた値が 0 になる（`s` が大きく `eps/s²` が f32 正規最小値 `1.17549435e-38` 未満）場合でも、`s` が「中心化後の偏差の最大絶対値」（`LayerNorm`。`RmsNorm` は `x` の最大絶対値）である限り、スケール後の分散（平均二乗）は少なくとも `1/n`（最大要素の寄与が `1`）なので `eps/s²` は丸めで消えるだけで `rstd_scaled` は変わらず有限である。`LayerNorm` で `s` を中心化前の `x` の最大絶対値から選んではならない（定数行 `x=[1e30,1e30]`・`eps=1e-5` は分散 0 のまま `eps/s²=1e-65` が f32 で 0 になり `rstd_scaled=inf` になる）。`s` は構造側と同一手順の f32 演算で得た中心化後偏差から算出し、全偏差が 0 の行は `s=1`（`eps` を変換せず `rstd=1/√eps` で有限）とする。**eps 側の overflow 保護（小スケール入力）**: `s` が極小だと `eps/s²` が f32 で overflow する（`RmsNorm` の `x=[1e-30,1e-30]`・`eps=1e-5` は `s=1e-30` で `eps/s²≈1e55` が `inf` になり、`rstd_scaled=0`・復元した `rstd=0` と誤る。既存 `row_rms_stats` は約 316.23。`0` は有限なので S2 への切替条件にも当たらない）。このため `s` は「最大絶対値（`LayerNorm` は中心化後偏差の最大絶対値）」と `√eps` の大きい方を 2 のべき乗へ切り上げた値とする（`eps>0` のとき `s≥√eps` なので `eps/s²≤1` で常に有限。`s` が最大絶対値で決まる場合は上記の議論どおり。`√eps` で決まる場合は `eps/s²∈(1/4,1]` かつ `x/s` の絶対値が 1 以下で、`rstd_scaled≤2` となり有限）。`eps=0` の行は従来どおり最大絶対値のみで `s` を決め、`s=0` なら `s=1` とする。この規則は全ゼロ偏差行も包含する（`s=√eps` で `rstd=1/√eps`）。`rstd_scaled` が非有限になる（スケール後分散と `eps/s²` の和が 0）入力は S1 の適用外として S2 へ切り替える（既存 `row_ln_stats` は `eps` を f64 で保持するので S2 の値側と整合する）。(S2) 中間統計量（`rstd` 等）を 1 階と同じ f64 先昇格のホスト関数で計算し、`push_eager` した定数ノードとして保持した上で、二階の微分に必要な項は解析式で別途合成する。(S3) V4（専用 VJP）。既定は S1。いずれの場合も、1 階・`cg.grad`・孫テープ再生（`jvp_create_graph` 経由）の 3 段すべてで有限入力の overflow 回帰ベクトルを必須テストにする（1 階だけの確認では不足）。

### 21.2 `supports_create_graph` の Op 割り当て

`tape.rs:2432` の網羅 match は `true` が 18 variant、payload 判定の `ScalarUnary`・`ScalarBinary` が 2、`false` が 103 で、enum 全体 123 と一致する（18 + 2 + 103）。103 件は次で機械的に抽出した（`ScalarBinary` を除く）。

```bash
sed -n 2453,2570p crates/autodiff/src/tape.rs | grep -oE "Op::[A-Za-z0-9]+" | sed 's/Op:://' | sort -u
```

**A. 恒久対象外（5）**

| Op | 根拠 |
|---|---|
| `ResidentLeaf`・`LinearResident`・`LinearAct` | §3 契約 6（resident／fused はテープ外の値を持つ） |
| `Custom` | §8・`autodiff-custom-function-decision.md` §14（利用者関数の二階は定義できない） |
| `OneHot` | 非微分 |

**B. 族へ割り当て（74）**

| 族 | Op | 数 | 方式 |
|---|---|---|---|
| #3077 | `Softmax`・`LogSoftmax` | 2 | V3 |
| #3078 | `LayerNorm`・`RmsNorm` | 2 | V3 |
| #3079 | `BatchNorm` | 1 | V3（推論時は V1） |
| #3080 | `Conv2d`・`ConvTranspose2d`・`Conv3d`・`ConvTranspose3d`・`Unfold`・`Fold` | 6 | d_input は転置畳み込み合成、d_weight／d_bias は V3。`Unfold`・`Fold` は閉包性のため同梱 |
| #3082 | `MseLoss`・`L1Loss`・`HuberLoss`・`PoissonNllLoss`・`GaussianNllLoss`・`KlDivLoss`・`BceLoss`・`BceWithLogitsPosWeightLoss`・`SoftMarginLoss`・`SigmoidFocalLoss`・`MarginRankingLoss`・`HingeEmbeddingLoss`・`CrossEntropyLoss`・`CrossEntropyLossWithOptions`・`NllLoss`・`MultiMarginLoss`・`MultiLabelMarginLoss`・`MultiLabelSoftMarginLoss`・`CosineEmbeddingLoss`・`TripletMarginLoss` | 20 | V1。f64 の scale・縮約を持つものは V3 |
| #3082（fail-closed） | `CtcLoss` | 1 | 族に置いたまま fail-closed。ホストの動的計画法（alpha／beta）を `Var` 演算で再生できない |
| #3083 | `Gather`・`Scatter`・`IndexedScatterReduce`・`Embedding`・`Cumsum`・`Cumprod`・`Logcumsumexp`・`Cummax`・`Cummin`・`Sort`・`Topk` | 11 | 索引 V1、累積 V3、選択 V2 |
| #3084 | `Pad`・`PadMode`・`MaskedFill` | 3 | V1／V2 |
| #3085 | `MaxPool2d`・`MaxPool3d`・`AvgPool2d`・`AvgPool3d`・`AdaptiveAvgPool2d` | 5 | Max 系 V2、Avg 系 V3 |
| #3086 対象 | `Inv`・`Solve`・`Det`・`SlogdetLogAbsDet` | 4 | V1（`Det` は V3。下記 `Det` の数値契約） |
| #3086 条件付き | `Fft`・`Ifft`・`Rfft`・`Irfft` | 4 | 随伴写像を g に作用させる形。随伴が replayable な `Var` 演算（`Var::fft`／`ifft`・スケール・Hermitian 重みマスク）で書けることを #3086 の冒頭で確かめ、書けなければ fail-closed |
| #3086 fail-closed | `QrQ`・`QrR`・`SvdU`・`SvdS`・`SvdVh`・`EighValues`・`EighVectors`（多出力 payload。§8）、`Cholesky`・`Pinv`・`Lstsq`・`MatrixNorm`（二階式が複雑）、`SlogdetSign`・`MatrixRank`（1 階 VJP が恒等ゼロ。`grad.rs:2279`／`:2303`）、`Stft`・`Istft`（窓と overlap-add） | 15 | fail-closed |

- #3086 の判定基準は「1 階 VJP を replayable な公開 `Var` メソッドだけで書き直せるか」。`Inv`／`Solve`／`Det` は `Var::inv`／`solve`／`det`（`var.rs:6740`／`:6761`／`:6806`）で再生でき、cgrad は写しの `Inv` 出力・`matmul`・`transpose` の合成（例 `-Yᵀ g Yᵀ`、`g·det·A⁻ᵀ`）で書ける。`Inv` を最初に replayable にする。
- **`Det` の数値契約（V1 単独では不足。V3 に変更）**: `g·det·A⁻ᵀ` を再生された `Var::det` の f32 出力で組むと、`A=diag(1e20,1e20)`・`g=1` で `det=1e40` が f32 の `inf` に丸まり、本来有限な対角勾配 `1e20` が `inf`、非対角が `NaN` になる。既存の `eval::linalg::det_vjp`（`crates/autodiff/src/eval/linalg.rs:1229`）は forward の丸め済み出力を使わず det と逆行列の積を f64 で保持して 1 回だけ downcast するので、この入力でも有限である。したがって `Det` は V3 とする。値は `det_vjp` と同じホスト関数（`pub(crate)`）で 1 階と bit 同一に計算する。構造は大スケール入力を再生時まで保つ**行別**スケール付き合成: 行 `i` ごとに `r_i`（その行の最大絶対値以上の 2 のべき乗。厳密に割れる。全ゼロ行は `r_i=1`）を取り、`B=D⁻¹A`（`D=diag(r)`）を作る。`det(A)=(∏r_k)·det(B)`、`A⁻ᵀ=D⁻¹B⁻ᵀ` なので `∂det/∂A_ij=(∏_{k≠i}r_k)·det(B)·(B⁻ᵀ)_ij` となる。係数 `∏_{k≠i}r_k` は指数（2 のべき乗の指数の和 `E_i`）をホストで整数として足すが、**係数そのものを 1 個の f32 定数として `push_eager` してはならない**（`A=diag(1e20,1e20,1e20)`・`g=1e-30` では既存 `det_vjp` の対角勾配は約 `1e10` で有限だが、行別係数は約 `1e40` で f32 定数化により `inf` になる。`det(B)`・`B⁻¹` は有限なので S2 への切替条件にも当たらない）。**指数分割と g との適用順**: `g` を行列全体で共通の 2 のべき乗 `s_g` で割った `g̃=g/s_g` を作り（`s_g` は **f32 で表現可能な範囲 `[2^-126, 2^127]` に収める**: `s_g = clamp(max(abs(g)) 以上の最小の 2 のべき乗, 2^-126, 2^127)`。`g=0` は `s_g=1`。2 のべき乗による除算は厳密。`max(abs(g)) > 2^127` の入力〈例 `A=I(2×2)`・`g=3e38` では素朴な選び方だと `s_g=2^128` が f32 で `inf` になり `g/s_g` が `0` になる〉は `s_g=2^127` に固定し、`g̃` は絶対値 2 以下の有限値になる〈`3e38/2^127≈1.76`〉。`g̃` の絶対値が 1 を超えうる点は、後続チャンクの単調性〈実行中の値が最終値を超えて overshoot しない〉の議論に影響しない上限 2 倍の余裕として扱う。`log2(s_g)` は f32 定数ではなくホスト整数として `c_i` に足すので、clamp で `g̃` に残らなかった指数分も `c_i` が保持し最終値は変わらない）、`g̃` を作り、各行の合計指数 `c_i=E_i+log2(s_g)` を ±2^100 以下の 2 のべき乗チャンクの積へ分割して、`g̃·det(B)·(B⁻ᵀ)_ij` へチャンクごとに `Mul` で順に掛ける（各チャンクは f32 で有限な定数。符号は `c_i` の符号に揃え、実行中の値の大きさが最終値へ向かって単調に動き最終値を超えて overshoot しないようにする。最終値が真に f32 を超える場合のみ 1 階と同じく `inf`）。上記の例では `c_i` が最終的に相殺されて途中の値が `1e40` を経由せず `1e10` で有限になる。この構造（`Mul` のチャンク列。`Contiguous`・`Sum` 等の VJP が前方値に依存しない Op タグ）を `push_eager` する。**最終値だけの V3 補正では修復できない理由**: V3 はノードの最終値だけをホスト関数に置き換えるため、`inf` の中間定数ノードが二階微分・孫テープ再生にそのまま使われる。構造側でチャンク分割を保たなければ 1 階が bit 一致でも二階以降が `inf`／`NaN` になる。下記の適用条件を満たす入力では、孫テープ再生でも同じ行別スケール構造が再計算される（孫テープ再生での有限性は #3086 の必須テストで確かめる）。真に f32 を超える勾配は 1 階と同じく `inf`。**一律スケーリング（最大要素 1 つで全体を割る方式）は採らない**: `A=diag(1e30,1e-30)`・`g=1` では既存 `det_vjp` は有限な `[1e-30,1e30]` を返すが、`s≈1e30` で `B` を作ると第 2 対角が約 `1e-60` で f32 の `0` に丸まり `B` が特異になって `B⁻ᵀ` を構築できず、V3 の値補正でも構造側の失敗は直らない。行別スケールなら `B=I`・`r=[1e30,1e-30]` で有限に保たれる。**適用条件と代替経路**: 行別スケール後も `B` が f32 で特異・非有限になる入力（1 行の内部に f32 の表現幅を超える桁差があり行別スケールでも情報が失われる場合。`det_vjp` の f64 では有限）は本方式の適用外とし、構造は S2 に切り替える（`det_vjp` と同じ f64 ホスト関数で勾配値を `push_eager` した定数ノードとして保持し、二階の微分は解析式〈`∂²det` は余因子行列と `A⁻¹` の積〉で別途合成する。それも合成できない場合は V4〈専用 VJP〉）。適用外の判定はホストで `B` の f32 `det`／逆行列が有限かを確認して行い、**行列式のアンダーフローも適用外に含める**: `B` の f32 `det(B)` が `0` または非正規化数になる一方で `B⁻¹` は有限・f64 の `det(B)` は非零という入力（例 `A=1.001·I`〈160×160〉・`g=1` では行別スケール後の `B=0.5005·I` の `det(B)≈8e-49` が f32 で `0` になるが、`B⁻¹` は有限なので有限性判定だけでは S2 へ切り替わらない）を、ホストで `det(B)` を f64 で計算して f32 の最小正規数 `2^-126` 未満の非零値になるか、または f32 `det(B)==0` かつ f64 `det(B)≠0` となることで検出し、S2／V4 へ切り替える（`det(B)` を仮数・指数に分離して保持する構成は、`det(B)` が `Var` の f32 ノードである限り再生側で表現できないため採らない）。真に特異な行列（f64 でも `det(B)==0`）は適用外にせず上記の既存扱いに従う。**総括的な適用判定（個別条件は既知の失敗例であり網羅を主張しない）**: 上記の個別条件に加え、構造を組む時点でホストが、構築する f32 構造の各段（チャンク適用前の積 `g̃·det(B)·(B⁻ᵀ)_ij` と各チャンク適用後の値）を f32 で再計算し、`det_vjp` と同じ f64 計算による参照値と比べて、有限性の食い違い（f64 で有限なのに f32 で `inf`／`NaN`）またはゼロ化の食い違い（f64 で非零なのに f32 で `0`）が 1 要素でもあれば S2／V4 に切り替える。指数復元前の積のアンダーフロー（例: 256 次上三角・対角 1.5・`A[0,1]=2^-100`・`g=2^-100` で積が約 `2^-207` となり f32 で `0` になる）もこの判定で検出する。本項の数値契約が保証するのは、この判定を通った入力で 1 階・`cg.grad` が有限かつ 1 階と REQ-2 判定で一致することまでであり、判定外の入力は S2／V4 の契約に従う。`Inv`／`Solve` も同様に中間積が f32 範囲を超えうるため、族の必須テストに大スケール入力（`diag(1e20,1e20)`・`g=1`。`g` 側の回帰として `A=I(2×2)`・`g=3e38`、行列式アンダーフローの回帰として `A=1.001·I`〈160×160〉・`g=1`〈S2／V4 へ切り替わり有限〉も必須。指数復元前の積アンダーフローの回帰として 256 次上三角〈対角 1.5・`A[0,1]=2^-100`〉・`g=2^-100`〈総括的な適用判定で S2／V4 へ切り替わる〉も必須。係数オーバーフローの回帰として `diag(1e20,1e20,1e20)`・`g=1e-30` も必須。1 階の対角勾配約 `1e10`）と混在スケール入力（`diag(1e30,1e-30)`・`g=1`。既存 `det_vjp` は `[1e-30,1e30]`）を含め、1 階・`cg.grad`・孫テープ再生で有限かつ 1 階と REQ-2 判定で一致することを確かめる。特異行列（`det_vjp` の既存扱い）も同じ契約に従う。上表 #3086 の `Det` の方式欄は V1 ではなく本項（V3）を正とする。
- 表の数: 族割当 2+2+1+6+20+11+3+5+4+4 = 58、`CtcLoss` 1、#3086 fail-closed 15 で、合計 74。

**C. 本ラウンドで fail-closed に固定（族なし。24）**

| 候補グループ | Op | 補足 |
|---|---|---|
| 選択縮約 | `Max`・`Min`・`Amax`・`Amin`・`OrderSelect`・`MedianAll`・`Quantile` | V2 の前例があり技術的には可能 |
| 統計縮約 | `Var`・`Std`・`VectorNorm`・`PNorm`・`LogSumExp`・`Nansum`・`Nanmean` | V3 |
| 構造変換 | `Dropout`・`Interpolate`・`MaxUnpool` | `Dropout` は記録済みマスクの `where_cond` で最小 |
| 正規化・再パラメータ | `LocalResponseNorm`・`WeightNorm`・`SpectralNorm` | |
| RNN セル | `RnnCell`・`LstmCell`・`LstmHidden`・`GruCell` | 恒久寄り。利用者が replayable な primitive で手組みすれば create_graph は通る |

- 割り当てには新規イシュー起票（ユーザー承認）が要るため、自動運転では fail-closed に固定する。
- 照合: A 5 + B 74 + C 24 = 103。`ScalarUnaryOp` は `Op` の行を持たないので #3081（21.5）は表の外。

### 21.3 族ごとの方針

- **#3077 Softmax・LogSoftmax**: R は `Var::softmax`／`log_softmax`（`var.rs:2042`／`:2081`）。V3 で、値は `softmax_vjp_along`／`log_softmax_vjp_along`（`grad.rs:6997`／`:7043`。f64 保持・最後に 1 回 downcast）。構造は Softmax が `y⊙g − y⊙Σ(g⊙y)`（§8 のベクトルで中間値が overflow しない並べ替え）、LogSoftmax が `g − exp(y_log)⊙Σg` を縮約前スケーリングで組んだ `s⊙(g/s − exp(y_log)⊙Σ(g/s))`（`s` は行ごとの `max(abs(g))` のホスト定数で、`s=0` の行は `s=1`。`g/s` の各要素は絶対値 1 以下なので `Σ(g/s)` は要素数以下に収まる。素朴な `Σg` は `y_log=[ln0.5,ln0.5]`・`g=[2e38,2e38]` で `inf` になり、最終値だけを V3 で補正しても二階微分・孫テープ再生にこの `inf` が残るため。§21.1 (5) の S1 に準拠し、`log_softmax_vjp_along` の f64 縮約が有限値を返すことと整合させる）。積む Op は `Mul`・`Sub`・`Sum`・`Exp`・`BroadcastTo`・`Contiguous`。必須テスト: §8 のベクトルに加え LogSoftmax は `y_log=[ln0.5,ln0.5]`・`g=[2e38,2e38]` で、1 階・`cg.grad`・孫テープ再生（`jvp_create_graph` 経由）のすべてが有限かつ 1 階と bit 一致。V4 は採らない。
- **#3078 LayerNorm・RmsNorm**: V3。値は `layer_norm_vjp_rows`／`rmsnorm_vjp_rows`（`grad.rs:6043`／`:5979`）。構造は mean／rstd を `Mean`・`Sub`・`Mul`・`Sqrt`・`Div` で組み直す。**`LayerNorm` の中心化は `Mean` の f32 出力を早期に引かない**（`x=[16777216,16777218]` の正しい平均は 16777217 だが f32 の `Mean` 出力は 16777216 に丸まり、偏差が `[-1,1]` ではなく `[0,2]` になる。既存 `row_ln_stats`／`layer_norm_vjp_rows` は平均と偏差を f64 で保持するため構造側と食い違い、二階微分・孫テープ再生に誤差が残る）。安定な中心化として、行ごとの基準値 `x_ref`（行の先頭要素を `Narrow` で取り `BroadcastTo`。いずれも replayable）を先に引いて `d=x−x_ref` を作り、`m=Mean(d)`、`dev=d−m` とする（上記の入力では `d=[0,2]`・`m=1`・`dev=[-1,1]` で厳密）。さらに `dev2=dev−Mean(dev)` の補正パスを 1 回加えて残差の丸めを除く（§21.1 (5) の S1 の `s` は `dev2` の最大絶対値から取る）。`d=x−x_ref` 自体が f32 で非有限になる入力（`x=[3e38,-3e38]` 等）は S2 へ切り替える。`Rsqrt`／`Reciprocal`・`Op::Var` は replayable でないので使わない（閉包性）。二乗和の「先に f64 へ昇格してから二乗」契約（`coding-rust.md`）は V3 の値側で保つ。中間値の overflow は V3 の値補正では防げない（`x=1e20` の f32 二乗が `inf`、`rstd=0` となりこの誤値が二階微分・再生に使われる）ため、21.1 (5) の S1（スケール付き合成。行ごとの最大絶対値 `s` で `x/s` を作ってから二乗和・rstd を合成し `rstd/s` で戻す）を既定とし、`LayerNorm` の分散項にも同様に適用する。`eps` は `eps/s²` に変換し、`s` は 21.1 (5) の規則（`eps/s²` の overflow 保護のため `max(最大絶対値, √eps)` を 2 のべき乗へ切り上げる。小スケール入力 `x=[1e-30,1e-30]`・`eps=1e-5` で `rstd≈316.23` を保つ）に従い、最大絶対値は `LayerNorm` では中心化後偏差の最大絶対値、`RmsNorm` では `x` の最大絶対値とする（`eps/s²` が f32 で 0 に丸まっても、スケール後分散が `1/n` 以上なので `rstd` は不変。中心化前の `x` から `s` を取ると定数行で `rstd_scaled=inf` になるため禁止）。非有限になる入力は S2 へ切り替える。必須テスト: 中心化の丸め回帰 `x=[16777216,16777218]`（偏差が厳密に `[-1,1]`・`mean` が 16777217 相当、既存 `row_ln_stats` と一致）、有限入力 `x=1e20`、小スケール行 `x=[1e-30,1e-30]`・`eps=1e-5`（`eps/s²` overflow の回帰。`RmsNorm` の `rstd≈316.23` が 1 階と一致）、定数行 `x=[1e30,1e30]`・`eps=1e-5`（`LayerNorm` の `eps/s²` 丸め消失の回帰。`rstd=1/√eps` で有限）と全ゼロ行（`s=0`→`s=1` 規則の回帰。統計量・入力勾配が有限で `NaN` を含まない）で、1 階・`cg.grad`・孫テープ再生のすべてが有限かつ 1 階と REQ-2 判定で一致する。**総括的な適用判定（§27.3。PR #3346 のレビューで追加）**: upstream `g`・`w`・`rstd` の組み合わせによる構造の中間値（`cg.grad`・二階の逆伝播・孫テープ再生）の overflow は、構造を組む前にホストが各段の上界を f64 で求めて判定し、f32 の安全域を外れる入力は型付きエラーで拒否する。本項の数値契約が保証するのはこの判定（と §27.2 の入口検査）を通った入力に限る。
- **#3079 BatchNorm**: V3（`batch_norm_vjp_channels`、`grad.rs:6139`）。学習時と推論時で分岐し、推論時は統計量が定数なので V1 で足りる。
- **#3080 Conv 系**: d_input は転置畳み込みの合成（族内で閉じる）。d_weight／d_bias は V3（f64 縮約契約。`grad.rs:1380` 以降）で、構造は `Var::unfold`（`var.rs:5575`）＋matmul を推奨し、閉包性のため `Unfold`・`Fold` を同梱する。`compute_dtype` が F32 でない `Conv2d` は `TapeNode::low_precision` を立てない（立てるのは `low_precision_ops.rs:93`・`var.rs:3652` の matmul 系だけ）ので、`validate_ancestors` に明示的な拒否を足す。
- **#3081 Gelu・GeluTanh**: 21.5。
- **#3082 損失**: 要素ごとの合成は V1、1 階が f64 の scale・縮約を持つものは V3。`CrossEntropyLoss` 系は cgrad に Softmax を積むので #3077 に依存する。target を一律に非微分入力として扱わない。非微分なのは整数ラベル（`CrossEntropyLoss` 系の `Tensor<i32>` ペイロード）だけであり、浮動小数の target は追跡可能な入力として区別する。既存の 1 階 VJP が返す全入力への寄与を子テープでも維持する: `MseLoss` は `dTarget=-dPred`、`PoissonNllLoss` は `dtarget`、`GaussianNllLoss` は `dtarget` と `dvar` を返すため、target（と var）を定数化すると target 自身の勾配に加え pred と target の混合二階微分も失われる。`build_cgrads` は 1 階の `grad.rs` が返す入力数と同数の寄与を子テープに積み、各寄与の依存関係（pred・target・var への経路）を保つ。必須テスト: target に `requires_grad` を持たせ、`d²L/dpred·dtarget` の混合項をループ参照（有限差分または解析式）と一致確認する。
- **#3083 索引・累積**: 索引系は「Gather の VJP は scatter_add」の双対性を使い、ホストの index を固定して V1 で書く。`Cumsum` は V3（`cumsum_vjp_along`、`grad.rs:7289`。lane ごとの f64）、`Cumprod`・`Logcumsumexp` も V3。`Sort`・`Topk`・`Cummax`・`Cummin` は V2（ホスト index と scatter）。
- **#3084 Pad・PadMode・MaskedFill**: 21.5。`PadMode`（reflect／replicate／circular）は `value` を持たない別 variant で、cgrad は index ベースの scatter-add なので #3083 の索引系に依存する。
- **#3085 プーリング**: Max 系は V2（先勝ち argmax をホストで作り scatter で流す）で #3083 の索引系に依存。Avg 系・Adaptive は V3（`avg_pool2d_vjp`／`adaptive_avg_pool2d_vjp`、`grad.rs:7116`／`:7219`）で、構造は `Fold`（col2im）経由なので #3080 に依存する。
- **#3086 線形代数・FFT**: 21.2 の行ごとの判定に従う。

### 21.4 再分解方針と族間の依存順

2 時間を超える族は次のサブイシューへ分ける。起票は `out-of-scope-tracking.md` に従いユーザー承認後で、本 PR では行わない。

| 族 | 分割 |
|---|---|
| #3080 | (a) 2D（`Conv2d`・`ConvTranspose2d`・`Unfold`・`Fold`）／(b) 3D（`Conv3d`・`ConvTranspose3d`） |
| #3082 | (a) 回帰系 6（`Mse`・`L1`・`Huber`・`PoissonNll`・`GaussianNll`・`KlDiv`）／(b) 二値・マージン系 6（`Bce`・`BceWithLogitsPosWeight`・`SoftMargin`・`SigmoidFocal`・`MarginRanking`・`HingeEmbedding`）／(c) クラス軸・距離系 8（`CE`・`CEWithOptions`・`Nll`・`MultiMargin`・`MultiLabelMargin`・`MultiLabelSoftMargin`・`CosineEmbedding`・`TripletMargin`） |
| #3083 | (a) 索引 4／(b) 累積 3／(c) 選択 4 |
| #3085 | (a) Max 系 2／(b) Avg 系 3 |
| #3086 | (a) 線形代数 4／(b) FFT 4（条件付き） |

依存順（積む Op が他族にある場合）:
- #3083(a) → #3083(c)・#3084 の `PadMode`・#3085(a)
- #3080(a) → #3085(b)
- #3077 → #3082(c)
- #3081 は `Erf` を同時に replayable にする（族内で閉じる）
- #3789・#3790 は §16・§25 の後、他の C 区分と独立（§34.11。#3789 の実装記録は §49）

### 21.5 個別論点の結論

**`Gelu`: 実装する**
- R は `Var::scalar_unary(Gelu)`。V1 で `g⊙(Φ(x)+x·φ(x))`、Φ は `0.5·(1+erf(x/√2))` を `ScalarUnaryOp::Erf`（`tensor-core/src/scalar_op.rs:228`）に載せ、φ は `Exp` で作る。
- 閉包性のため `Erf` も `scalar_unary_replayable` に加え、`build_cgrads` に `g⊙(2/√π)·exp(−x²)` の腕を足す（導関数は `erf_grad`〈`scalar_op.rs:756`〉と同じ式）。
- forward の `erf` は自作近似（Abramowitz–Stegun 7.1.26、最大絶対誤差 1.5e-7）、導関数は解析式という規約を 1 階の `erf_grad`・`gelu_erf_grad`（`scalar_op.rs:719`）が既に採っているので踏襲する。有限差分テストは近似誤差 / h が REQ-2 を超えない刻みを選ぶ。
- 1 階は f64 で計算し 1 回だけ downcast する。子テープの f32 合成との差は §9 (i) の範囲。`erf` クレートは deps-policy により追加しない。
- `new_2649_kinds_are_not_replayable`（`create_graph.rs:1610`）は、`Erf` を `true` にしても `Selu` などが `false` のままであることを保つ回帰テストとして残す。

**`GeluTanh`: 実装する**
- V1 で `0.5(1+tanh u) + 0.5·x·sech²(u)·u'`（`Tanh`・`Mul`・`Add`）。`gelu_tanh_grad`（`scalar_op.rs:731`）の `sech2 == 0.0` ガードはホストの `mask_from_pred` と `where_cond` へ写し（`Hardswish` の前例）、飽和域の第 2 項を定数 0 にする。

**`Pad`・`MaskedFill`: payload に `value: f32` を足す**
- `value` を使うのは `replay_op` だけで、どちらの VJP も使わない（Pad は narrow の連鎖、MaskedFill は `g⊙(mask==0)`）。
- 生成側は `Var::pad`（`var.rs:3319`）と `Var::masked_fill`（`var.rs:4404`）が設定する。分解側は `grad.rs:2514`・`:2536` が `..` なしで束縛しているので `..` を足す（`tape.rs:2204`／`:2219` は済み）。
- cgrad は Pad が narrow の連鎖、MaskedFill が `where_cond(mask, 0, g)`（積は `inf*0` を避けるため使わない）。`Op` は `pub(crate)` で `api_surface.rs` に影響しない。

### 21.6 fail-closed 契約

- `supports_create_graph == false` の Op に `backward_create_graph` が到達したら `Err(AutodiffError::Backward(_))` を返し、子テープは変更しない（`validate_ancestors` が子テープへ書く前に拒否する）。
- 判定対象は「`requires_grad == true` かつ葉でない祖先」だけで、追跡なしノードは Op の種類によらず `build_mirror` の段 1 で定数葉になる。
- 入口の判定順は、resident／fused、`low_precision`、`supports_create_graph`、`MatMul` の rank、（追加予定）`Conv2d` の `compute_dtype`。
- 網羅 match（ワイルドカードなし）と、`ScalarUnaryOp`／`ScalarBinaryOp` の未知 variant を `false` へ倒す規約は弱めない。
- 基準テストは `create_graph_rejects_unsupported_op_custom`（`crates/autodiff/tests/create_graph.rs:734`。`child.is_empty()` の検査を含む）。族イシューでは、fail-closed のまま残る隣接 Op を 1 つ選び拒否を確かめるテストを推奨する。

### 21.7 所有者へ戻す論点

記録に形が書けない点だけを挙げる。
1. C 区分 24 variant を将来の族として起票するか（21.2。起票にはユーザー承認が要る）。
2. 21.4 のサブイシューを起票するか。
3. V3（値と Op タグを分ける方式）を `reduce_bias_grad_var` 以外へ広げる点は前例があるので推奨形として確定しているが、レビューで争点になった場合に限り戻す。

### 21.8 変更していないもの

コード・依存・`unsafe`・tolerance・baseline・`docs/spec`・既存節の本文。

## 23. 実装記録（#3080・Conv 系 2D の create_graph 対応）

- 基準コミットは `origin/main` `6d08419a`。方針の正は §21（21.2 の #3080 族・21.3 の conv 方針・21.4 の 2D／3D 分割・21.6 の fail-closed）で、本節は実装結果だけを書く。
- 実装範囲は §21.4 (a)＝2D の 4 variant（`Conv2d`・`ConvTranspose2d`・`Unfold`・`Fold`）。`Conv3d`・`ConvTranspose3d` は `supports_create_graph() == false` のまま残し、入口検査が拒否する（(b) への申し送り）。

### 23.1 実装した内容

| 項目 | 実装 |
|---|---|
| 対象判定 | `Op::supports_create_graph`（`tape.rs`）の `true` 側へ 4 variant を移動した。網羅 match を維持し、ワイルドカードは足していない |
| 入口検査 | `validate_ancestors`（`create_graph.rs`）に `Conv2d` の `compute_dtype != F32` 拒否を追加した（判定順は `MatMul` の rank の直前）。子テープへ書く前に `Err(Backward)` で拒否し、`child.is_empty()` が保たれる。`replay_op` の `Conv2d` 腕にも同条件を置いた（多層防御） |
| forward 再生 | `create_graph/conv.rs` の `replay_*`。公開 `Var` メソッドへの委譲 |
| 二階 VJP | `create_graph/conv.rs` の `conv2d_vjp`・`conv_transpose2d_vjp`・`unfold_vjp`・`fold_vjp` |
| 共有ホスト関数 | `grad.rs` に `conv2d_dw_from_col`・`conv_transpose2d_dw_from_col` を抽出した（1 階の既存腕は式・評価順・呼び出し回数を変えず、これらを呼ぶだけにした） |

- `output_padding`（`ConvTranspose2d`）と `output_size`（`Fold`）は `Op` に足さず、再生対象ノード自身の shape から導出する。`output_padding = out − ((in−1)·s − 2p + d·(k−1) + 1)` を `checked_*` で計算し、負・桁あふれは型付きエラー。`output_padding < stride` の検査は委譲先の `Var::conv_transpose2d` が行う。
- 子テープへ積む Op は `Narrow`・`Reshape`・`Permute`・`Contiguous`・`Concat`・`MatMul`（rank 2）・`Unfold`・`Fold`・`Sum` だけで、すべて replayable（閉包性。§21.1(4)）。N 軸は `Permute`＋`Reshape` で列軸へ畳み込み、groups は `Narrow` のループと `Var::cat` で扱う。
- matmul は `matmul_fp32_strict` を使う（PR #2003 の前例）。`Var::conv2d`／`conv_transpose2d` を VJP 内で呼ばないのは、forward が非 strict の `gemm_batched` を通り、CUDA の TF32 opt-in 下でも backprop を FP32 厳密に保つ契約を破るため。
- K 軸の並び `(c, kh, kw)` は、groups 付き im2col（`[N, G, K_g, P]`）の平坦化と groups = 1 の `unfold`／`fold` で一致する。このため groups > 1 でも `Var::unfold`／`fold` を使える。
- 要素数 0 の入力は matmul を呼ばず、子テープ上のゼロ定数を返す。

### 23.2 方式（V1／V3）

- d_input は V1（unfold／fold と groups ごとの rank 2 strict matmul の合成）。
- d_weight は V3。構造は V1 と同じ合成、値は 1 階と同じホスト関数（`gemm_batched_fp32_strict`＋N 軸 `f64` 縮約）の結果を専用 Op `Op::ConvWeightGradHost { structure, g, x, params, transposed }` で `push_eager` する。VJP は恒等で `structure` のみへ渡し、孫テープでの再生（`replay_op`）は同じホスト関数で値を再計算する。
- d_bias は V3。`reduce_bias_grad_var`（`eval::reduce_bias_grad_rows`）を再利用する。
- `Unfold`／`Fold` は V1（1 階と同じ `col2im`／`im2col` を `fold`／`unfold` として書く。値も一致する）。

### 23.3 数値契約と残余（§21.1(5) との関係）

- 1 階と `cg.grad`（d_weight・d_bias）は bit 一致する。N·P 方向の長軸縮約が f32 逐次和では overflow し、`f64` 縮約では有限になる入力（N=3・1×1 カーネル・`x=[1,1,-1]`・`g=[3e38;3]`）の回帰テストで固定した。
- conv は x と w に対する双線形写像で、構造側の合成（`MatMul`・`Permute`・`Reshape`・`Narrow`・`Concat`・`Unfold`・`Fold`）の VJP は各ノード自身の前方値を読まない（`MatMul` が読むのはオペランドの値だけ）。そのため二階の微分値は V3 の前方値だけで有限かつ正しい。
- 孫テープ（3 段目以降）で再生しても d_weight の前方値は同じホスト関数で再計算され、上の overflow 入力でも有限のまま 1 階と一致する（`Op::ConvWeightGradHost`。`Op::Contiguous` タグでは再生時に f32 の構造側合成へ落ちて `inf` になっていた〈レビュー指摘 P1〉）。孫テープ上で `h = (gw·1e-38)²` を作って更に微分した x 勾配が通常の `backward` と bit 一致する回帰テストで固定した。
- `ConvTranspose2d` の `output_padding` は `out + 2p − ((in−1)·s + d·(k−1) + 1)` を符号付き（`i128`）で導出する（出力長から `output_padding` を除いた base は `2p` が大きいと負になりうる）。
- d_bias は入力・重みがゼロ次元でも上流 `g` が非空なら通常どおり縮約する（`Cin = 0` で 1 階と一致）。
- 代替の S1（`g/s_g`・`col/s_x` で matmul を取り 2 のべき乗で戻す）は採らない。順方向は有限に保てるが、逆伝播で上流勾配へ `2^(e_g+e_x)` のチャンク積が先に掛かり、真値が有限でも二階の微分値が `inf` になる（overflow を二階側へ移すだけ）。
- tolerance・baseline・FMA 契約は変更しない。

### 23.4 テスト

`crates/autodiff/tests/create_graph.rs`（追加分）:

- Hessian と有限差分の突合: `Conv2d`・`ConvTranspose2d` の `{bias あり・なし} × {groups 1・2}`、`stride=2・padding=1`、`dilation=2`、`ConvTranspose2d` の `stride=2・output_padding=1` と `dilation=2`、`Unfold`・`Fold` 単体（窓が重なる設定）。x・w・b を 1 本の葉から切り出し、純ブロックと混合ブロックを同時に検証する。loss は多項式 `sum(y⊙y⊙c)`。f32 勾配の丸めノイズが小さい Hessian 成分で絶対許容を超えるため、h を大きく取り Richardson 外挿（多項式 loss では打ち切り誤差が厳密に消える）で補った。tolerance は変更していない。
- 子テープ上の 1 階勾配（`cg.grad`）と `Tape::backward` の REQ-2 一致、`first_order()` の bit 同一。
- d_weight・d_bias の overflow 回帰（`Conv2d`・`ConvTranspose2d` それぞれ）と、二階・3 段目の微分値が有限であること。
- `jvp_create_graph`（親→子→孫）と独立な中央差分の方向微分の一致（`Conv2d`・`ConvTranspose2d`）。
- fail-closed: `Conv3d` が `Err(Backward)` かつ `child.is_empty()`。低精度 `Conv2d`（F16）は `Var::conv2d_low_precision` と F16 の typed ops が crate 内限定のため、`create_graph.rs` 内の単体テスト `conv_low_precision_tests` で固定した。

既存テストの更新: `tape.rs` の `unfold_and_fold_op_meta_properties`（`supports_create_graph` を `true` へ反転）、`conv2d_family_supports_create_graph`（新規）、`fold_unfold_parity.rs` の `records_exactly_one_node_and_supports_create_graph`（旧: 拒否を確認）。`conv_transpose3d_parity.rs`・`pool3d_parity.rs` の拒否テストは 3D のため変更していない。

### 23.5 所有者へ戻す論点

1. §21.4 (b)（3D: `Conv3d`・`ConvTranspose3d`）のサブイシュー起票（起票にはユーザー承認が要る）。
2. CUDA・Metal 実機で create_graph と conv を組み合わせた実測は未実施（申し送り）。

### 23.6 変更していないもの

1 階 `Tape::backward` の数値（bit 同一）・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文。

## 22. 実装記録（#3081: Gelu・GeluTanh・Erf の create_graph 対応）

§21.5 の決定に従い実装した。コードは `crates/autodiff/src/create_graph.rs`（`scalar_unary_replayable`・`build_cgrads` の `Op::ScalarUnary` 腕）。

### 22.1 実装形

- `scalar_unary_replayable` に `Gelu`・`GeluTanh`・`Erf` を追加した。`Erf` は `Gelu` の `Φ(x)` を子テープへ `ScalarUnary(Erf)` として記録するため、孫テープでの再生（閉包性、§21.1 (4)）に必要で同時に対象化した。`replay_op` は `Var::scalar_unary` への委譲で全 variant に対応済みのため変更していない。
- `Erf`: `g ⊙ (2/√π)·exp(-x²)`（`erf_grad` と同じ順序）。
- `Gelu`: `g ⊙ (Φ(x) + x·φ(x))`。`Φ = 0.5(1 + erf(x/√2))`、`φ = exp(-x²/2)/√(2π)`（`gelu_erf_grad` と同順）。子テープに積む Op は `Mul`・`Add`・`Exp`・`ScalarUnary(Erf)` のみ。
- `GeluTanh`: `0.5(1+tanh u) + 0.5·x·sech²(u)·u'`。飽和判定（`1 - tanh² == 0`）は 1 階 `gelu_tanh_grad` と同じ f32 演算でホスト側マスク化する。さらに `where_cond` の死に枝へも 0 の余接が流れ、後続 `Mul` の VJP が `0·相方` を作る（相方が `inf` だと NaN が 2 階へ混入する）ため、飽和要素を 0 に置換した `x_safe` で滑らかな式を組み（double-where）、飽和要素では `limit`（厳密に 0 または 1）を選ぶ。
- `Gelu` の裾（`x·x = inf`）は `exp(-inf) = 0` となり、2 階 backward でも `0·inf` が追跡ノードへ流れないことを回帰テストで確認した。追加の安全化は不要だった。

### 22.2 検証

- 有限差分（h=1e-3、点 `[-1.3, -0.4, 0.0, 0.7, 1.2]`）と REQ-2 統一複合判定で一致（tolerance は不変）。f32 の 1 階勾配を差分するためノイズが約 1e-4 あり、|x| が大きいと 2 階導関数が絶対 1e-5 を満たせないので、|x| ≥ 3 は f64 閉形式（Gelu: `φ(x)(2−x²)`）と突合した。
- 近似 erf（A-S 7.1.26）を含む 1 階と解析式の φ との整合は、上記突合が REQ-2 内で通ることをもって確認した（不整合は出なかったため方式の見直しは不要。最大差の数値は未採取）。
- 巨大入力（±1e20・±1e30・±3e38）で `cg.grad`・Hessian が有限（Hessian は `abs < 1e-6`）。
- `first_order` は素の `backward` と bit 同一。孫テープでの再生は `functional_ops_jvp_tests` の `j2`・`double_vjp_feasibility` の `c2` に gelu・gelu_tanh・erf を追加して通した。

### 22.3 fail-closed テストの差し替え

`create_graph_rejects_unsupported_op_gelu` を廃止し、`create_graph_rejects_custom_downstream_of_gelu`（`Custom` 到達で `child.is_empty()`）と `create_graph_rejects_unsupported_scalar_unary_selu`（隣接 Op の拒否）へ置換した。`functional_ops_jvp_tests`・`double_vjp_feasibility` の gelu 拒否行は削除した（`selu` は残存）。

### 22.4 変更していないもの

1 階 `Tape::backward` の経路（`grad.rs`・スカラー評価・`tensor-core`）、`Op` payload、公開 API、依存、`unsafe`、tolerance・baseline、`docs/spec`、既存節の本文。

## 24. 実装記録（#3077・Softmax／LogSoftmax の create_graph 対応）

§21.1・§21.3 の V3 方式で `Op::Softmax`・`Op::LogSoftmax` を `supports_create_graph` の対象に加えた（網羅 match のまま）。

### 24.1 構造グラフと値

- 値は 1 階 VJP と同じホスト関数。構造は子テープに積む `Var` 演算で、値付きの `Op::Contiguous` ノードとして登録する。登録前に値と構造の shape が一致することを `Err(Backward)` で検査する。
- Softmax: `y⊙g − y⊙Σ_dim(g⊙y)`。積む Op は `Mul`・`Sum`・`Contiguous`・`Reshape`・`BroadcastTo`・`ScalarBinary(Sub)`。
- LogSoftmax: `s ⊙ (g/s − exp(y) ⊙ Σ_dim(g/s))`。`s` はレーンごとの `max|g|` をホストで求めた定数葉。`s == 0` と非有限のレーンは `s = 1` とし、IEEE の伝播は構造側に任せる。
- §21.3 の「積む Op」一覧に `ScalarBinary(Div)` を補足する。逆数を掛ける形は `s` が f32 最大値付近で非正規数になるため採らない。
- 空テンソル（shape に 0 を含む）は 1 階の早期 return と揃え、全ゼロの定数葉を寄与として返す。

### 24.1b 二階の逆伝播の overflow 保護

- Softmax: `y` を使用箇所（`y⊙g`・`y⊙dot`・`g⊙y` の縮約）ごとに入力から別の `softmax` ミラーとして立てる。各寄与を別々に Softmax VJP へ通してから入力側で蓄積するため、同一ノードでの寄与の和が f32 範囲を超えない（定数シフト不変性で相殺される量）。
- LogSoftmax: `exp(y)·Σgs` を `exp(y + ln n)·(Σgs / n)` に分け、`exp` ノードへの寄与を `-s·mean_gs`（`≤ s`）に抑える。さらに `q` の VJP 積 `q⊙寄与`（最大 `n·s`）が LogSoftmax VJP の手前で溢れる（確率偏り＋大スケール。例 `x=[ln9,0]`・`g=[3e38,3e38]`）ため、`q·mean_gs` を入力から別々に立てた `log_softmax` ミラーへ等分し、各寄与を別々に VJP へ通して入力側で蓄積する。分割数はホストで `n·p·s·|mean_gs|` の上界から決める（2e38 超過分のみ増やす・最大 64・通常 1）。`y` への寄与の総和は従来と同値。限界: 分割上限を超える規模は保護できない。分割数 2 以上の状態でさらに jvp_create_graph（三階）へ通す経路は NaN を生む場合を確認しており未保護（二階 Hessian 経路のみ保証）。
- 上流勾配が入力依存の場合の保護（codex-review 指摘）: `s⊙(gs − q·mean_gs)` を `g − q·mean_g`（`mean_g = Σ g/(n·pieces)`）へ恒等変形し、`s` を掛ける積と `g/s` 除算を作らない。`mean_g` 側へ `-s·q`（最大 `n·s`）が逆伝播しない。回帰: `create_graph_log_softmax_input_dependent_large_upstream_hessian_is_finite`（`x=[ln9,0]`・`loss=Σ y²·5e37`）。
- 回帰テスト: `create_graph_softmax_large_upstream_second_order_is_finite`・`create_graph_log_softmax_large_upstream_second_order_is_finite`（`cg.grad` の各要素を入力で微分した Hessian を f64 閉形式と比較）。
- 限界: 真の二階寄与そのものが f32 範囲を超える入力は保護できない。

### 24.2 LogSoftmax の値の dispatch（決定記録の解釈）

§21.3 は値を「ホスト関数」と書くが、1 階は `log_softmax_backward`（backend カーネル）を先に使う。§21.1(1) の bit 同一を CUDA でも満たすため、3 分岐 dispatch を `grad::log_softmax_vjp_dispatch` へ切り出し、1 階と子テープの両方が同じ関数を `ops` に対して呼ぶ。1 階の挙動は変えていない。Softmax には backend backward がないので dispatch は不要。`softmax_vjp_along`・`log_softmax_vjp_along` は `pub(crate)` にした。

### 24.3 テスト

- `crates/autodiff/tests/create_graph.rs`: `hessian_softmax_matches_finite_difference`・`hessian_log_softmax_matches_finite_difference`（軸 0／最終軸／rank 3 中間軸・自乗・`⊙x`・`tanh` 連鎖）、`create_graph_softmax_first_order_is_bit_identical`、`create_graph_softmax_first_order_chain_matches_req2`、`create_graph_softmax_large_upstream_does_not_overflow`・`create_graph_log_softmax_large_upstream_does_not_overflow`（§8・§21.3 のベクトル。1 階・`cg.grad`・`jvp_create_graph` の孫テープ再生がすべて有限）、`create_graph_softmax_empty_tensor_returns_zero_shaped_grad`、`create_graph_rejects_unsupported_op_logsumexp`（拒否契約は `LogSumExp` で維持）、`create_graph_rejects_softmax_mixed_with_unsupported_op_and_keeps_child_empty`。
- 孫テープ再生の値は REQ-2 判定で比較した（§21.1(3) のとおり合成側の f32 再計算差は範囲内として受け入れる）。bit 一致は主張しない。
- `crates/facade/tests/create_graph_facade.rs`: 実 CPU バックエンドでの 1 階 bit 一致と Hessian の列和の中央差分突合。

### 24.4 変更していないもの

1 階 `Tape::backward` の値・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文。

## 26. 実装記録（#3082・損失 Op 第 1 弾の create_graph 対応）

§21.4 の損失族のうち、1 階 VJP が f32 の要素式だけで f64 縮約契約を持たない 5 variant を `supports_create_graph` の対象に加えた（網羅 match のまま）。残りは fail-closed のまま下表に記録する。サブイシューの起票は所有者承認が要るため行っていない。

### 26.1 対象にした 5 variant と方式

| variant | 方式 | 二階の構造 |
|---|---|---|
| `MseLoss` | V1 | `dpred = (pred − target) ⊙ s`、`dtarget = −dpred`。`s` は Mean で `(g·2)/n`、Sum で `g·2` |
| `L1Loss` | V2 | `sign(d)` は区分定数。`pos`／`neg`／`nan` のマスクを親の値から作り `where_cond` で選ぶ。`d == 0` は 0、NaN は `d_m` を通して伝播する |
| `HuberLoss`（`Huber`／`SmoothL1`） | V1＋V2 | 二次領域（`!(|d| >= delta)`）は `g_b ⊙ d`（`SmoothL1` は `d/delta`）、線形領域は `g_b ⊙ copysign(delta または 1, d)`（非零定数）。`where_cond` で選ぶ |
| `CrossEntropyLoss` | V1 | `dlogits = (softmax(logits) − onehot) ⊙ s`。子テープに `Softmax` を積む。`onehot` は親の `targets` から作る定数 |
| `NllLoss` | V2 | `dinput = where(onehot_mask, −s, 0)`。入力について定数なので、二階の寄与は `g` を経由する分だけ |

- 上流勾配 `g` は子テープ上の `Var` のまま扱う（損失が根でない場合や孫テープ再生で、二階の勾配が `g` を通って流れるため）。scale は `g` に定数を掛ける・割る形で作り、演算順は 1 階（`mse_loss_scale`・`nll_loss_scale` 等）に合わせた。
- float の target は追跡可能な入力として扱い、`dtarget` は子テープの `Var`（`dpred.neg()`）にした。`requires_grad == false` の target は `accumulate` が捨てる。
- 区分定数の部分は §21.1 V2 に従い `where_cond` で作り、`g.mul(0/1 定数)` は使わない（`inf·0 = NaN` を避ける）。
- 範囲外の `targets` 添字は 1 階と同じくスキップする（forward が検査済み。panic しない）。空テンソルは 1 階と同じく全ゼロを返す。
- `replay_op` は公開 `Var` メソッド（`mse_loss_with`・`l1_loss`・`huber_loss_impl`・`cross_entropy_loss`・`nll_loss`）へ委譲し、forward の検証を迂回しない。`huber_loss_impl` は `pub(crate)` にした（公開 API は不変）。未知の `HuberKind` は `Err(Backward)` に倒す。

### 26.2 残した 16 variant（fail-closed のまま）

| 族（§21.4） | variant | 理由・後続 |
|---|---|---|
| (a) 回帰 | `PoissonNllLoss`・`GaussianNllLoss`・`KlDivLoss` | #3798 で対象化済み（§53） |
| (b) 二値・マージン | `BceLoss`・`BceWithLogitsPosWeightLoss`・`SoftMarginLoss`・`SigmoidFocalLoss`・`MarginRankingLoss`・`HingeEmbeddingLoss` | #3799 で対象化済み（§54） |
| (c) クラス軸 | `CrossEntropyLossWithOptions`・`MultiMarginLoss`・`MultiLabelMarginLoss`・`MultiLabelSoftMarginLoss`・`CosineEmbeddingLoss`・`TripletMarginLoss` | #3800 で対象化済み（§55） |
| 恒久 | `CtcLoss` | §21.2 のとおり恒久的に fail-closed。#3767 で対象外に確定（§60） |

### 26.3 `reduction` と既知の差

- `crate::var::Reduction` は `Mean`／`Sum` の 2 variant だけで、`None` は存在しない。`None` の追加は公開 API の変更なので本 issue では行わない（所有者承認が必要）。両 variant をすべての対象損失で検証し、「none 相当」は要素ごとの二乗誤差（非スカラー損失）の Hessian テストで代替した。
- `L1Loss` は `d == 0` かつ `g` が `±inf` のとき、1 階は `inf·0 = NaN` だが子テープは 0 になる。§21.1 V2 の規則を優先した結果。

### 26.4 テスト

- `crates/autodiff/tests/create_graph.rs`: 5 損失 × `Mean`／`Sum` の Hessian と有限差分の REQ-2 一致（恒等入力・`tanh` 連鎖・MSE の閉形式）、CE・NLL のクラス軸バリエーション（軸 0・最終軸・rank 3 中間軸）、`CE ≡ NLL∘LogSoftmax` の Hessian 突合、pred・target 両方を追跡する混合二階微分、`first_order()` と `Tape::backward` の bit 一致、`jvp_create_graph` の孫テープ再生と方向微分の突合、none 相当、大きな logits（`±1e30`）の有限性、空テンソル、残る損失（`KlDivLoss`）の拒否。
- `crates/autodiff/src/tape.rs`: 5 variant が `true`・隣接する `KlDivLoss` が `false` を固定する単体テスト。
- `crates/facade/tests/create_graph_facade.rs`: 実 CPU バックエンド（融合 `mse_loss_backward`・`nll_loss_backward` 経路）で、1 階との REQ-2 一致と Hessian 列和の中央差分突合。
- 5 損失は V3 でないため、`cg.grad` と 1 階の bit 一致は主張せず REQ-2 で比較する。1 階 `first_order()` が `Tape::backward` と bit 同一である点（§21.1(1)）は構造上保たれる。

### 26.5 変更していないもの

1 階 `Tape::backward`・`grad.rs`・`backward.rs` の値、tolerance・baseline、FMA 契約、依存（`Cargo.toml`・`Cargo.lock`）、`unsafe`、公開 API、`docs/spec`、既存節の本文。CUDA／Metal 実機実測は未実施（#3080 と同じく申し送り）。


## 25. 実装記録（#3083・索引・累積 Op の create_graph 対応）

§21.2 の「索引 V1・累積 V3・選択 V2」のうち、`Gather`・`Scatter`・`Embedding`・`Sort`・`Topk`・`Cummax`・`Cummin`・`Cumsum` の 8 variant を `supports_create_graph` の対象に加えた（網羅 match のまま）。実装は `crates/autodiff/src/create_graph/index_cum.rs`。承認範囲は §20（D-A）の一括承認で、新しい承認は得ていない。

### 25.1 11 variant の扱い

| variant | 本 PR | 方式 | replay（写しの forward） | cgrad（子テープへ積む式） |
|---|---|---|---|---|
| `Gather` | 対象 | V1 | `gather(dim, index)` | `zeros.scatter_add(dim, index, g)` |
| `Scatter`（Add／Overwrite） | 対象 | V1＋V2 | reduce に応じて `scatter_add`／`scatter` | d_src は `gather`（Overwrite は last-writer マスクの `where_cond`）。d_input は Add が恒等、Overwrite が `g.scatter(dim, index, 0)` |
| `Embedding` | 対象 | V1＋V2 | `weight.gather(0, index)` | `scatter_add`（dim 0）の後に `padding_idx` 行を `where_cond` で 0 |
| `Sort`・`Topk` | 対象 | V2 | `gather(dim, index)` | Gather と同じ |
| `Cummax`・`Cummin` | 対象 | V2 | `gather(dim, index)` | Gather と同じ（索引は必ず重複する） |
| `Cumsum` | 対象 | V3 | `cumsum(dim)` | 構造 `flip → cumsum → flip`、値 `cumsum_vjp_along` |
| `IndexedScatterReduce` | Sum・Mean・Amax・Amin は #3802 で対象（§41・§62）。Prod は fail-closed のまま | V3 | `scatter_reduce(dim, index, src, mode, include_self)` | 値は `scatter_reduce_vjp_host`、構造は `Gather`＋定数係数＋`where_cond`（当初は「モードごとの入力依存ホストカーネルで構造グラフを組めない」としていたが、値は V3 で載せ、構造は線形な合成に限る方式で解いた） |
| `Cumprod` | fail-closed のまま | — | — | 1 階は `WideFloat` の Horner 型再帰。合成グラフでは §21.1(5) の overflow 契約を保てない |
| `Logcumsumexp` | fail-closed のまま | — | — | 1 階は lane ごとの f64 prefix 再計算。合成すると `exp` の中間 overflow が出るため S1 スケーリングの設計が要り、2h 枠を超える |

- 残る 3 variant は §21.4 の (a)(b) の残りに当たる。起票には所有者承認が要るため本 PR では起票していない。
- 閉包性（§21.1(4)）: `Gather` の cgrad は `Scatter{Add}`、`Scatter` の d_src は `Gather` を積むため、両者は同時に対象にした。`Var::flip` は `index_select` 経由で `Op::Gather` になる。ほかに積む Op は `Where`・`Narrow`・`Contiguous`・`Cumsum` で、いずれも対象。

### 25.2 方式の要点

- 索引系は 1 階と同じ `scatter_with_fallback(Add)` を同じ引数で通るため、`cg.grad` は 1 階と bit 一致する（重複索引は `ScatterReduce::Add` の f64 決定的集約）。
- `Sort`・`Topk`・`Cummax`・`Cummin` の `Op` payload は `descending`／`largest` を持たない。写しは値を選ぶだけの `Var::gather` で再生する（値は親と bit 一致）。§21.1(2) からの逸脱は子テープ上の Op タグが `Gather` になる点だけで、VJP は 1 階と同じ scatter_add(Add) である。
- `Scatter` の d_src は `src_shape[axis] < input_shape[axis]` の非 dim 軸ごとに `g.narrow(axis, 0, len)` してから `gather` する（1 階と同じ）。Overwrite の d_src は `mul` ではなく `where_cond` で選ぶ（`inf*0` を作らない）。
- `ScatterReduce` は `#[non_exhaustive]`。未知 variant は `validate_ancestors` が子テープへ書く前に拒否する（`child.is_empty()` を保つ）。`replay_op`・`build_cgrads` の `_ =>` は多層防御として残す。`Embedding` の `padding_idx` の範囲も入口で再確認する。
- `Cumsum` の値は 1 階と同じホスト関数 `cumsum_vjp_along`（lane ごとの f64 アキュムレータ）。構造 `flip → cumsum → flip` の前方値がホスト値と bit 一致することを単体テストで確認した（`cumsum_structure_value_matches_host_bitwise`。桁落ち列・`[3e38, -3e38, 3e38]` を含む）。そのため孫テープで `Op::Contiguous` が構造を再計算しても §23.3 の P1（f32 へ落ちて inf になる問題）は起きず、`ConvWeightGradHost` 型の専用ホスト値 Op は不要と判断した。空テンソルは 1 階に揃えゼロ定数の葉を返す。

### 25.3 Embedding の padding_idx の二階の意味論（所有者へ戻す論点）

写しを `Gather` として再生するため、二階の逆伝播は forward 経路を通って行 `padding_idx` へ流れる寄与を 0 にしない。これは「1 階勾配関数を有限差分で微分した値」と一致する（forward は行 `p` の値を実際に使い、1 階勾配の行 `p` は常に 0 のため `H[p, *] = 0`、`H[*, p]` は forward 経由で非零）。一方 PyTorch の double backward とは行 `p` の混合二階項で異なりうる。受入条件が有限差分突合のため本方式を採った。PyTorch 準拠へ寄せるかは所有者判断として残す。

### 25.4 テスト

- `crates/autodiff/tests/create_graph.rs`（「索引・累積族」節）:
  - Hessian の有限差分突合（REQ-2 判定・tolerance 不変）: Gather（重複索引・dim 0／1）・Scatter Add（input と src の混合ブロック・非 dim 軸 narrow・重複索引）・Scatter Overwrite（重複索引・最後の書き手）・Embedding（重複 id・`padding_idx` あり／なし・行 `p` と他行が結合する `(Σy)²` 項）・Sort（昇順／降順）・Topk・Cummax・Cummin（重複索引）・Cumsum（軸 0／最終軸／rank 3 中間軸）。loss は y³⊙c で勾配が 2 次多項式のため中央差分が厳密になる。
  - `cg.grad` と `Tape::backward` の突合（線形 loss は bit 一致、連鎖 loss は REQ-2）と `first_order()` の bit 同一。
  - Cumsum の数値回帰: 桁落ち列 `[1, 1e8, -1e8, 1]`（f64 縮約 2 と f32 逐次和 1 が分かれる）と `[3e38, -3e38, 3e38]` で 1 階と `cg.grad` が bit 一致、孫テープ（`jvp_create_graph`）も有限。
  - 孫テープ: `scatter_add → cumsum → gather` を含む関数の `jvp_create_graph` を独立な方向微分と突合。
  - fail-closed: `create_graph_rejects_custom_downstream_of_gather`・`create_graph_rejects_unsupported_op_cumprod`・`create_graph_rejects_gather_mixed_with_unsupported_op_and_keeps_child_empty`（いずれも拒否時 `child.is_empty()`）。旧 `create_graph_rejects_unsupported_op_gather` は廃止（Gather が対象になったため）。`Logcumsumexp`・`IndexedScatterReduce` の既存拒否テストは変更なしで green。
- 内部単体テスト: `tape.rs::index_cumulative_family_supports_create_graph`（8 件が true・3 件が false）、`index_cum.rs` の構造値 bit 一致と `replay_scatter`。

### 25.5 変更していないもの

1 階 `Tape::backward` の値（`grad.rs` の差分は `cumsum_vjp_along`・`scatter_overwrite_last_writer_mask` の可視性を `pub(crate)` にしただけ）・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文。CUDA／Metal 実機での create_graph×索引系の実測は未実施（#3168・#3169 へ申し送り）。

## 27. 実装記録（#3078・§21.3「#3078 LayerNorm・RmsNorm」の実装）

- 親は #3075、方針の正は §21.1（V3・S1・閉包性）と §21.3。本節は実装した形と、§21.3 から外れた点だけを書く。
- 変更ファイル: `crates/autodiff/src/create_graph_norm.rs`（新規）・`create_graph.rs`・`tape.rs`・`grad.rs`（`rmsnorm_vjp_rows`／`layer_norm_vjp_rows` を `pub(crate)` にしただけ。本体・数値は不変で 1 階は bit 同一）・`lib.rs`。テストは `crates/autodiff/tests/create_graph_norm.rs`。

### 27.1 実装形

- `supports_create_graph` は `Op::RmsNorm`・`Op::LayerNorm` を `true` にした（網羅 match のまま。ワイルドカードは足していない）。`replay_op` は `Var::rms_norm`／`layer_norm` へ委譲し、`build_cgrads` は `create_graph_norm::{rms_norm_cgrads, layer_norm_cgrads}` の寄与列を `accumulate` する。
- **値（V3）**: `dx`・`dw`・`db` の値は 1 階と同じ `*_vjp_rows`。`dy` は子テープ上の `g` の実値（`reduce_bias_grad_var` と同じ借用パターン）。CPU・`naive_ops` では 1 階 VJP も同じ関数へフォールバックするので、`g` が親の upstream と bit 一致する範囲では `cg.grad` は 1 階と bit 同一。CUDA は 1 階が専用カーネルを通るため、REQ-2 統一複合判定の範囲の一致のみを主張する。`db` も `reduce_bias_grad_var` ではなく V3 で書く（`rows == 1` の符号付きゼロの扱いを 1 階と揃えるため）。
- **構造（S1）**: 行ごとの 2 のべき乗 `s`（`max(最大絶対値, √eps)` を切り上げ。`eps=0` は最大絶対値のみ・0 なら `s=1`。指数は `[-126, 127]` にクランプ）で `x/s` を作り、`ms`・`rstd_s=1/√(ms+eps/s²)`・`xhat=xs·rstd_s`・`dx=(rstd_s/s)·(dxhat−…)` を合成する。`1/s` の乗算は `s=2^127` で非正規化数になるため `Div` を使う。`eps/s²` は f64 で計算して f32 へ丸める。出力ごとに `Op::Contiguous`（VJP は恒等）のノードを `push_eager` し、値だけをホスト関数の結果にする。
- **`LayerNorm` の中心化**: `x_ref=Narrow(x,1,0,1)`・`d=x−x_ref`・`m=Mean(d)`・`dev=d−m`・補正 `dev2=dev−Mean(dev)`。`s` は中心化前の `x` ではなく `dev2` の子テープ上の実値から決める。
- **積む Op**: `Reshape`・`Contiguous`・`Narrow`・`Mean`・`Sum`・`Mul`・`Add`・`ScalarBinary{Sub, Div}`・`ScalarUnary{Sqrt}`。すべて `supports_create_graph == true` なので孫テープ再生（`backward_create_graph` の再帰・`jvp_create_graph`）が通る。`Rsqrt`／`Reciprocal`／`Op::Var`・`BroadcastTo` は使っていない。

### 27.2 §21.3 より狭い拒否（所有者へ戻す論点）

§21.3 は「`d=x−x_ref` が非有限、または `rstd_scaled` が非有限になる入力は S2 へ切り替える」とした。S2（ホストの統計定数と二階の項の手書き合成）は 1 イシューの粒度を超え、誤ると Hessian が黙って誤値になるため、本実装は S2 を作らず、**子テープへ書く前**の `validate_ancestors`（`create_graph_norm::validate_norm_s1`）で次の入力を `Err(AutodiffError::Backward)` として拒否する。拒否時に `child` は空のまま保たれる。**これは新しい承認ではなく、S2 または代替の採否を所有者へ戻す。**

| Op | 拒否条件（親テープの `x` の値だけで決まる保守的な判定） |
|---|---|
| `LayerNorm` | (a) 非有限要素 (b) f32 の `x_i−x_0` が非有限 (c) f64 で `hidden·max｜x_i−x_0｜ ≥ 2^125`（`Mean` の f32 部分和が overflow しうる。例 `[-2e38,1e38,1e38]`）(d) `eps==0` かつ `max｜x_i−x_0｜ < 2^-100`（定数行・極小偏差行で `rstd=inf`） |
| `RmsNorm` | (a) 非有限要素 (d') `eps==0` かつ全ゼロ行 |

§21.3 の必須ベクトル（`x=1e20`・`[16777216,16777218]`・`[1e-30,1e-30]`/`eps=1e-5`・`[1e30,1e30]`/`eps=1e-5`・全ゼロ行）はいずれもこの判定を通り、1 階・`cg.grad`・孫テープ再生が有限かつ REQ-2 判定で一致する（テストで固定）。将来の代替案として「S0 前スケーリング（中心化の前に `x` を行ごとの 2 のべき乗で割る）」も候補に残すが実装していない。

### 27.3 総括的な適用判定と数値契約の保証範囲

- **upstream のスケーリング（構造の形）**: `dxhat = g·w` を行ごとの 2 のべき乗 `gs`（`g·w` の f64 行最大絶対値から決める）で割ってから `Sum` へ渡し、縮約の**直後**に `gs/hidden`（定数葉）を掛けて `mean_dxhat·gs`・`mean_dot·gs` を作る。`dx` の構造は `rstd/s · (g·w − mean_dxhat·gs − xhat·mean_dot·gs)` で、`gs` を縮約の手前（逆伝播では縮約の後ろ）で復元しない。
- **個別条件では収束しなかった経緯**: PR #3346 のレビューでは、有限な入力・upstream で構造（`cg.grad`・二階の逆伝播・孫テープ再生）の中間値が f32 を超える指摘が同じ類型で続いた。`g=[3e38,3e38]`（RmsNorm `x=[1,1]`）の縮約、LayerNorm `x=[1,-1,1,-1]`・`g=±1e38` の `gs` 復元と `hidden·g` 規模の cotangent 和（HVP が NaN。真値は約 ±3e33）、低分散行の `rstd` 増幅（別のレビューの指摘）、RmsNorm `x=[0.75×4]`・追跡ありの `w=0`・`g=8e37` で `g·w=0` の検査を素通りし、dw 構造の `rstd_s` への cotangent（約 2.4e38）に `Div` の分母側係数（約 −1.78）が掛かって `−inf` になる経路（真の混合二階微分は各約 1.9e33）。経路ごとに条件を足す方式では網羅できないため、次の総括的な判定へ置き換えた。
- **総括的な適用判定（`create_graph_norm::check_structure_stages`）**: `rms_norm_cgrads`／`layer_norm_cgrads` が構造を積む前に、ホストが構造の各段を f64 で再計算し、各段の絶対値の上界を求める。対象は (i) dx／dw／db 構造の forward の各段（統計量・`dxhat`・行方向和・`inner`・構造の出力・dw／db の行をまたぐ和）、(ii) 二階の逆伝播で各段に現れる「cotangent × 微分係数」と行方向の部分和の上界、(iii) 境界ノード（`x`・`w`・`g` の写しのうち勾配を受け取るもの）へ出る cotangent。(ii) は `cg.grad` の出力へ入る seed の各要素の絶対値が 1 以下という前提で、構造の演算順（`binary_partials` の `Div` 係数 `-(a/b)/b`・`Sqrt` の `0.5/y`・`Mean` の `1/hidden`）を逐語でなぞり、三角不等式で押さえる。LayerNorm の `s`・`xs` は子テープ上の `dev2` の実値から取り、構造と同じ値で判定する。どれか 1 段でも上界が `2^125` 以上（または非有限）、または `g` に非有限要素があれば `Err(AutodiffError::Backward)` で拒否し、`Tape::backward_create_graph` のロールバックが `child` を空へ戻す（同じ `child` で再試行できる）。閾値 `2^125` は入口検査（`MEAN_OVERFLOW_GUARD`）と同値で、f32 最大値との 8 倍の差は f32 丸めの累積への余裕である。上に挙げた経路は既知の失敗例であり、網羅を主張するのはこの判定の方である。
- **保証範囲**: 本節の数値契約が保証するのは、判定を通った入力で 1 階・`cg.grad`・二階（seed の各要素の絶対値 ≤ 1）・孫テープ再生が有限であり、`cg.grad` が 1 階と REQ-2 判定で一致し、孫テープ再生の二階が子テープの二階と REQ-2 判定で一致することまでである。孫テープ側で子テープ上の正規化の写しが再び微分される場合（例: `g = 2c·norm` のように upstream が入力に依存する損失）は、そこでも同じ判定が走り、通らなければ同じく型付きエラーで孫テープは空へ戻る。上界は符号を見ない最悪値なので拒否は保守的で、拒否は実際の overflow を意味しない。構造の forward 出力も判定するため、1 階の値が有限でも `2^125` 以上の入力は拒否する（孫テープ再生では `Op::Contiguous` が構造の f32 値を再計算するため）。対象外: `g` を作る上流の Op の逆伝播（例: `g = 2c·norm` の `Mul` が cotangent に `2c` を掛ける段。各 Op の契約に従う）、絶対値 1 を超える seed、三階以上の微分、真の値そのものが f32 を超える場合（1 階と同じく `inf`）。
- 1 階側も要素積 `dy·w`・`dy·xhat` は f32 で計算するので、要素単位の overflow は 1 階と同じ挙動になる。
- 拒否範囲を狭める（S2 化）かは所有者判断（§27.2 と同じく所有者へ戻す論点）。
- CUDA／Metal 実機での `cg.grad` の parity は未確認（申し送り）。

### 27.4 テスト

`crates/autodiff/tests/create_graph_norm.rs`: Hessian の有限差分突合（RmsNorm の weight なし／あり・LayerNorm の weight・bias 4 通り・rank 1／2／3・`x`／`w`／`b` 各微分・`x`×`w` の混合項・tanh 合成）、`first_order` の bit 同一と `cg.grad` の REQ-2 一致、§21.3 必須ベクトルの 3 段（1 階・`cg.grad`・孫テープ再生）、`eps=0` の非退化行の受理、§27.2 の拒否と `child.is_empty()`、fail-closed のまま残る隣接 Op（`LocalResponseNorm`）。有限差分は測定側の丸め雑音を抑えるため 5 点中央差分（h=1e-2）を使う（判定式・tolerance は不変）。§27.3 の判定は正のプローブで確かめる: レビューで指摘された入力そのもの（と LayerNorm の dw 同型・`[3,4]` の db 行をまたぐ和）が拒否され `child` が空になること、同じ入力を upstream 1e30 倍へ下げると受理され全段が有限かつ一致すること、kind × weight（なし・0・非ゼロ・定数）× bias × 微分対象 `x`／`w`／`b` × 幅 4／32 × 行数 1／3 × upstream の大きさ（1〜3e38）× 線形／入力依存（`g = 2c·norm`）の損失 × seed の符号パターンの掛け合わせで「受理なら全段が有限で一致・拒否なら `child` が空」が成り立ち、受理と拒否の両方が現れること。

### 27.5 変更していないもの

1 階 `Tape::backward` の数値、tolerance・baseline、FMA 契約、依存、`unsafe`、`docs/spec`、既存節の本文（§21.1 (5) の S1 と §21.3 の #3078 項に、保証を §27.3 の判定を通った入力に限る旨を足した以外）。

## 28. 実装記録（#3079・`BatchNorm` の create_graph 対応。親 #3075）

- 親は #3075、方針の正は §21.1（V3・S1・閉包性）と §21.3（#3079 行）。数値契約の考え方は §27.3（総括的な適用判定）をそのまま使い、BatchNorm 用に判定を拡張した。本節は実装した形と、§21.3・§27 から外れた点だけを書く。
- 変更ファイル: `crates/autodiff/src/create_graph_norm.rs`（#3078 のモジュールへ BatchNorm を追加）・`create_graph.rs`（`validate_ancestors` の空入力拒否・`replay_op`・`build_cgrads` の薄い腕）・`tape.rs`（`supports_create_graph` で `Op::BatchNorm` を `true`・`Op::BatchNormGradHost` の追加）・`grad.rs`（`batch_norm_vjp_channels` を `pub(crate)` にしただけ。本体・数値は不変で 1 階は bit 同一）。テストは `crates/autodiff/tests/create_graph.rs`（BatchNorm 節）と `crates/autodiff/tests/create_graph_batch_norm.rs`（判定の正のプローブ・掃引）。

### 28.1 方式の割り当て（出力ごと）

| 出力 | train | eval | 理由 |
|---|---|---|---|
| dx | V3 | V3 | 値は 1 階と同じ `batch_norm_vjp_channels`。eval の構造は定数統計との要素積だけ（§21.3「推論時は V1」の構造に相当）だが、値は f64 の `rstd` を使う 1 階と bit で揃えるためホスト関数で与える |
| dw・db | V3 | V3 | どちらのモードも 1 階は長軸縮約を f64 で蓄積する（§21.1 (5)「f64 縮約は原則 V3」） |

- 値は `Op::Contiguous` ではなく **`Op::BatchNormGradHost`**（`structure`・`g`・`x`・`weight` と `fixed_stats` を持ち、VJP は `structure` への恒等）に載せる。`replay_op` は同じホスト関数で値を再計算するため、構造側の f32 縮約とホストの f64 縮約で丸めが異なる入力（例 `g=[2^24,1,1]` の db は f32 逐次和が `2^24`、f64 縮約が `2^24+2`）でも、孫テープ再生の値が 1 階と bit 同一のまま保たれる（PR #3348 の Codex P1「孫テープへの再生でもホスト補正値を保持する」への対応。§27 の `Op::Contiguous` 方式より強い）。
- `replay_op` は `fixed_stats` payload をそのまま使い、`Var::batch_norm`／`batch_norm_infer` へ委譲する。

### 28.2 構造（S1。§27.1 と同じ構造をチャネル行へ）

チャネル軸を前に出した行 `[c, m = n·spatial]`（`Reshape`・`Permute`・`Contiguous`）を行として組む。BatchNorm 専用の別方式は持たない。

- **train**: `LayerNorm` と同じ構造（§27.1）。安定な中心化（`x_ref`・`d`・`dev`・`dev2`）、`dev2` の実値から決める行スケール `s`、`rstd_s = 1/√(mean((dev2/s)²)+eps/s²)`・`xhat`、dx は `gs` で割ってから縮約し縮約の直後に `gs/m` を掛ける `(rstd_s/s)·(g·w − mean_dxhat·gs − xhat·mean_dot·gs)`。違いは `w`・`b` が行ごと（`[c]`。`g·w` は `[c,1]` の broadcast）で、dw＝`Σ_m g·xhat`・db＝`Σ_m g` が行方向の `Sum(1)` であることだけ。構造の組み立ては `LayerNorm`／`RmsNorm` と共通の関数（`stable_centering`・`scaled_stats`・`dx_rows`）を使う。
- **eval**: 統計量が定数なので `xhat = (x − mean)·rstd`（`mean`・`rstd` は定数葉。`rstd` は f64 で求めて f32 へ丸めた値）、dx の構造は `(g·w)·rstd`、dw・db は train と同じ行方向和。
- 積む Op は `Reshape`・`Permute`・`Contiguous`・`Narrow`・`Mean`・`Sum`・`Mul`・`Add`・`Sub`・`ScalarBinary{Div}`・`ScalarUnary{Sqrt}`・`BatchNormGradHost` のみで、すべて `supports_create_graph == true`（閉包性。孫テープ再生で閉じる）。

### 28.3 総括的な適用判定の拡張（§27.3 の `check_structure_stages` を共用）

- PR #3348 のレビューでは、前置スケール方式（`x` を `2^p` で割ってから中心化・`s_g` で割ってから縮約・`±100` 段の 2 のべき乗で復元）に対し、有限な入力・upstream で構造（`cg.grad`・二階の逆伝播・孫テープ再生）の中間値が f32 を超える指摘が同じ類型で続いた（Codex P1 × 8・別のレビュー 1 件。§28.5 の表）。`p`・`s_g` の上限・下限を経路ごとに足す方式では、逆伝播の倍率・中心化の差・平均の縮約のどこかで再発したため、前置スケールを撤去し、#3078 の総括的な適用判定（§27.3）へ載せ替えた。
- `create_graph_norm::check_structure_stages` に 2 つの区分を足した（判定の段・閾値 `2^125`〈`STAGE_BOUND_GUARD`。値は不変〉・「seed の各要素の絶対値 ≤ 1」の前提は §27.3 と同じ）:
  - **`ParamAxis`**（`Column`＝`LayerNorm`／`RmsNorm`、`Row`＝`BatchNorm`）: `w` の添字と、dw／db 構造の縮約・`w` への cotangent の蓄積を列ごと（行をまたぐ和）か行ごと（行方向の和）かで切り替える。三角不等式の積み方は同じ。BatchNorm train は `Row` として、`LayerNorm` と同じ forward の各段・二階の逆伝播の各段（中心化の 3 段の `Mean` を含む）を判定する。
  - **`FixedStats`**（BatchNorm eval）: `rstd`・`x − mean`・`xhat`・`g·w`・dx 構造の出力（`g·w·rstd`）・`g·xhat`・dw／db の縮約と、二階の逆伝播で `g`（`|w|·rstd`・`|xhat|`・1）・`w`（`Σ|g|·rstd`）・`x`（`|g|·rstd`）へ出る cotangent の上界を判定する。
- 入口検査（`validate_norm_s1`）に BatchNorm の腕を足した: train はチャネル行ごとに `LayerNorm` と同じ (a) 非有限要素 (b) f32 の `x_i − x_0` が非有限 (c) f64 で `m·max|x_i − x_0| ≥ 2^125`（`Mean` の f32 部分和）(d) `eps == 0` かつ `max|x_i − x_0| < 2^-100`。eval は `x`・`mean`・`var` の非有限要素。形状の積は取る前にゼロ軸を判定し（空入力は `validate_ancestors` が拒否）、`n·spatial` は `checked_mul` で型付きエラーにする。
- **保証範囲**（§27.3 と同じ書き方）: 判定を通った入力で 1 階・`cg.grad`・二階（seed の各要素の絶対値 ≤ 1）・孫テープ再生が有限で、`cg.grad` は 1 階と REQ-2 判定で一致する。拒否は `Err(AutodiffError::Backward)` で、`backward_create_graph` のロールバックにより `child` は空へ戻る。上界は符号を見ない最悪値なので拒否は保守的。対象外は §27.3 と同じ（`g` を作る上流の Op の逆伝播、絶対値 1 を超える seed、三階以上、真の値そのものが f32 を超える場合。eval の `xhat` は固定統計からの距離で有界でないため、`x` が固定平均から遠い入力の入力依存損失では真の二階微分自体が f32 を超えうる）。
- **f32 精度の限界（overflow とは別）**: train の dw は正規化と同じ行で縮約するため、入力依存の損失（`g = 2c·bn`）では `∂dw/∂x` が `xhat` のスケール不変性（`Σxhat = 0`・`Σxhat² ≈ m`）で打ち消し合う `c` 規模の項の残差になり、真値が `c·eps/var` 程度まで小さくなりうる。この桁落ちでは f32 の丸め誤差が真値を上回りうるので、子テープ（`grad.rs` の VJP）と孫テープ（子テープ上の `Var` 合成）の二階の値は REQ-2 判定で一致しないことがある（両方とも有限）。テストではこの組み合わせの x への二階のみ有限性を確かめ、一致は問わない。
- 拒否範囲を狭める（S2 化・前置スケールの再導入）かは所有者判断（§27.2 と同じく所有者へ戻す論点）。CUDA／Metal 実機での `cg.grad` の parity は未確認（申し送り。#3168・#3169）。

### 28.4 running stats・fail-closed

- `replay_op`・`build_cgrads` は `Var::` プリミティブとホスト関数だけを呼び、`nn::BatchNorm*` の buffer・`num_batches_tracked` へ触れる経路がない。子テープ構築・二階 backward・孫テープ再生（`jvp_create_graph`）で二重更新されないことを統合テストで固定した。
- 空テンソル（`n`／`c`／`spatial` のいずれかが 0）は `validate_ancestors` で子テープへ書く前に拒否する（形状の積ではなく `shape.contains(&0)` で判定。`[usize::MAX, 2, 0]` で積が overflow して panic するため）。
- 対象外のまま残る Op（例: `local_response_norm`）は従来どおり入口で拒否され、子テープは無変更。

### 28.5 レビュー指摘（PR #3348）と判定後の扱い

| 指摘 | 入力（要旨） | 判定後 |
|---|---|---|
| Codex 1 | eval `x=mean=3e38`・`var=0`・追跡 `w=1`・`loss=sum(y)` の `∂dw/∂x`（train 側の同型も） | 受理。`x − mean = 0` で全段が安全域。`∂dw/∂x ≈ 316.23` を突合 |
| Codex 2 | 空入力 `[usize::MAX, 2, 0]` の形状積 | `contains(&0)` で拒否（panic しない）。`n·spatial` は `checked_mul` |
| Codex 3 | train `x=[0,0]`・`g=1e38`・`cg.grad(x)` の二階 | 拒否（dx 構造の `Σdxhat` への cotangent `k·gs` が `2^125` 超）。`g=1e30` は受理で Hessian 0 と一致 |
| Codex 4 | eval `x=mean=3e38`・`g=1e20` の `∂dw/∂x` | 受理。`∂dw/∂x ≈ 3.16e22` を突合 |
| Codex 5 | train `x=[3e38,-3e38]`・`g=1e38` | 拒否（入口 (b)：`x_i − x_0 = -inf`） |
| Codex 6 | train `x=[0,0]`・`g=1e38`・`cg.grad(w)` の二階 | 拒否（`xhat` への cotangent `|g|` が `2^125` 超）。`g=1e30` は受理で 0 と一致 |
| Codex 7 | eval `[3,1]`・追跡 `b`・`loss=sum(y²·[1e38,1e38,-1e38])`（孫テープでホスト補正値が失われる） | 拒否（db 構造の縮約の上界）。判定を通る入力で孫テープの `db` がホスト値と bit 同一であることは別テストで固定（§28.1） |
| Codex 8 | train `[3,1]`・`x=[3e38,-3e38,-3e38]`・`g=1e38`（中心化の平均の縮約） | 拒否（入口 (b)） |
| 別のレビュー | 同符号の巨大入力で前置スケールの下限が余計な倍率を足す | 前置スケールを撤去。`x=[3e38,2.9e38]` の `∂dw/∂x` は受理で有限 |

### 28.6 テスト

- `crates/autodiff/tests/create_graph.rs`（BatchNorm 節）: Hessian の有限差分突合（rank 2・train／eval・affine の有無・`x`／`w`／`b`・`x`×`w` の混合項）と rank 2／4 の独立合成との突合、1 階一致（`first_order()` は bit 同一・`cg.grad` は REQ-2）、running stats 不変、閉包性（孫テープへの再生）、`local_response_norm` の fail-closed、空入力の拒否、回帰ベクトルの 3 段（受理側: `x=1e20` 系・中心化の丸め・小スケール・定数・全ゼロ・`3e38` の定数行・上流 1e30 版。拒否側: `[3e38,-3e38]`・巨大な上流勾配・eval の逆符号大値。拒否側は `child` が空）。
- `crates/autodiff/tests/create_graph_batch_norm.rs`: §28.5 の全例を正のプローブ（受理なら 1 階・`cg.grad`・二階・孫テープ再生が有限かつ一致、拒否なら `Err(Backward)` で `child` が空）で固定し、拒否例を 1e30 規模へ下げると受理されること、eval の `∂dw/∂x` の値、判定を通る入力で孫テープの `db` がホスト値と bit 同一であること、拒否後の同じ `child` での再試行を確かめる。掃引は train／eval（通常分散・分散 0）× rank 2／3／4 × weight なし／あり（0 と非ゼロ）／定数・bias × チャネル値（定数・交互符号・低分散・小スケール・1e20）× upstream の大きさ（1〜3e38）× 線形／入力依存の損失 × upstream と seed の符号パターンで、受理と拒否の両方が現れることも確かめる。判定（`stage`）を一時的に常に通すと、レビュー例・掃引・再試行の 3 テストが落ちることを確認した（デバッグビルドで約 16 秒）。
- §28.3 の f32 精度の限界（train・入力依存損失・dw の x への二階）と、eval の入力依存損失で真の二階微分が f32 を超える入力は、掃引で有限性のみ確かめる／除外する（いずれも判定の対象外で、tolerance は変更していない）。

### 28.7 変えていないもの

1 階 `Tape::backward` の結果（bit 同一）・tolerance・baseline・`STAGE_BOUND_GUARD` 等の閾値・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文（`LayerNorm`／`RmsNorm` の構造は共通関数へ切り出しただけで、組む Op と値は不変。子テープへ積むノードの順序が一部入れ替わるのみ）。facade の `hvp`／`jacfwd` の総合確認は #3087、実機（CUDA／Metal）の parity は #3168・#3169 の範囲。

## 29. 実装記録（#3084・`Pad`・`PadMode`・`MaskedFill` の create_graph 対応。親 #3076）

### 29.1 対象と方式

§21.2 の B 表どおり 3 variant を `supports_create_graph() == true` にした。実装は `crates/autodiff/src/create_graph/pad_mask.rs`（cgrad）と `create_graph.rs`（replay・分岐）。

| Op | replay（写しの forward） | cgrad（子テープへ積む式） | 方式 | 積む Op |
|---|---|---|---|---|
| `Pad` | `mirror(input).pad(&pads, value)` | 各軸へ `narrow(axis, before, input_len)` を連鎖（1 階と同じ順序） | V1 | `Narrow` |
| `MaskedFill` | `mirror(input).masked_fill(mask_bool, value)` | `where_cond(mask, 0, g)`（`mul` は `inf*0=NaN` のため使わない） | V1／V2 | `Where` |
| `PadMode` | `pad_with_mode(&mirror(input), &pads, mode)` | `g` の平坦化 → `zeros.scatter_add(0, idx, ·)` → 入力 shape へ reshape。値は 1 階と同じ `pad_modes_vjp_host`（`f64` 縮約・1 回 downcast）で `push_v3` により結合 | V3 | `Reshape`・`Contiguous`・`Scatter` |

- `PadMode` を V3 にした理由: §21.2 は族の方式を V1／V2 としているが、`PadMode` の 1 階 VJP は添字重複を `f64` で縮約する契約（`docs/autodiff-pad-modes-decision.md`）を持つ。§21.1(5) の原則（`f64` 縮約は V3）に従い、バックエンドの `scatter` 実装に依らず値が 1 階と bit 一致することを構造上保証する。
- 添字表 `idx`（出力の行優先順の入力平坦添字）は tensor-core に追加した `pad_modes::pad_modes_source_indices` から得る。forward・VJP と同じ内部走査（`walk_sources`）を共有し、写像を autodiff 側へ複製しない。内部クレートへの非破壊の追加で、facade の pad_modes 保留ガード（`api_surface.rs`）の対象外。`usize → i32` は `try_from` で行い、失敗は型付き `Err`（panic・wrap しない）。空テンソル（`in_numel == 0`／`out_numel == 0`）は 1 階に揃えゼロ定数を返す。

### 29.2 payload の変更

`Op::Pad` と `Op::MaskedFill` に `value: f32` を追加した（§21.5）。子テープの forward 再生（replay）専用で、VJP は使わない。`Op` は `pub(crate)` のため facade の公開面は変わらない。`grad.rs` の差分は束縛の `..` とコメントのみで、1 階の値は不変（テストで bit 同一を固定）。

### 29.3 閉包性

積む Op（`Narrow`・`Where`・`Reshape`・`Contiguous`・`Scatter`）はすべて `supports_create_graph == true`。孫テープで再生すると `PadMode` の V3 ノード（`Contiguous`）は構造（`scatter_add`）を再計算する。これは §21.1(3) の受け入れ範囲内で、`jvp_create_graph` のテストで確認した。

### 29.4 テスト

- `crates/autodiff/tests/create_graph.rs`「Pad・PadMode・MaskedFill 族」節: `value ≠ 0` の Hessian と `value = 0` との対照、pad の連続適用、broadcast する mask、attention 型（`-1e4` → softmax）、`value = -inf` で勾配が有限かつマスク位置が 0、3 モードの Hessian（reflect／replicate〈pad が軸長超〉／circular）、1 階 bit 一致（線形 loss）と REQ-2 判定（連鎖 loss）、桁落ち入力（`[1,1e8,-1e8,1]`）での 1 階 bit 一致、`jvp_create_graph`（孫テープ）、空テンソル・恒等形、`cumprod` との混在拒否（`Err(Backward)`・`child` 空）。判定は既存の `finite_diff_hessian`・`assert_hessian_close`・`req2_close` を使い、tolerance は追加・変更していない。
- fail-closed の差し替え: 旧 `create_graph_rejects_unsupported_op_masked_fill` は廃止し、fail-closed のまま残る隣接 Op（`cumprod`）との混在拒否テストへ置換した（単独の `cumprod` 拒否は既存 `create_graph_rejects_unsupported_op_cumprod`）。
- `crates/autodiff/tests/pad_modes_parity.rs`: 旧 `create_graph_is_a_typed_error_not_a_panic` を `create_graph_succeeds_and_matches_first_order`（3 モードで `cg.grad` が 1 階と bit 一致）へ置換した。
- 単体: `tape.rs::pad_mask_family_supports_create_graph`、`pad_mask.rs` の構造値テスト、tensor-core の `pad_modes_source_indices` テスト（`pad_modes_host` に iota を与えた結果との一致）。

### 29.5 変えていないもの・申し送り

1 階 `Tape::backward` の値（bit 同一）・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・checkpoint の適格性（`Pad`・`PadMode`・`MaskedFill` は非適格のまま）・facade の公開面。承認範囲は §20（D-A）の一括承認であり、新しい承認は得ていない。CUDA／Metal 実機での create_graph×pad 系の実測は未実施（申し送り先の Issue 起票は所有者承認事項のため本変更では起票していない）。`Dropout`・`Interpolate`・`MaxUnpool` など §21.2 C 群、`PadMode` の activation checkpoint 対応、`f64` 自動微分経路は対象外のまま。

## 30. 実装記録（#3085・プーリング Op 群の create_graph 対応。親 #3076）

§21.2・§21.3 の「#3085 プーリング」の実装記録。コードは `crates/autodiff/src/create_graph/pool.rs`、`create_graph.rs` の `replay_op`／`build_cgrads`、`tape.rs` の `Op::supports_create_graph`。

### 30.1 対象にしたもの・残したもの

| variant | 方式 | forward 再生 | 子テープへ積む Op | 値の扱い |
|---|---|---|---|---|
| `MaxPool2d`（`adaptive_max_pool2d` が記録するものを含む） | V1（記録済み `index` の固定） | `contiguous → reshape [N·C, H·W] → gather(1, index) → reshape` | `Contiguous`・`Reshape`・`Gather`・`Scatter` | 1 階と同じ `scatter_with_fallback(Add)`（`f64` 決定的集約）で bit 一致 |
| `MaxPool3d` | 同上（`[N·C, D·H·W]`） | 同上 | 同上 | 同上 |
| `AvgPool2d` | V3 | `avg_pool2d`（`ceil_mode=false`） | `Contiguous`・`Reshape`・`Mul`・`Gather`・`Scatter` | 1 階と同じ `avg_pool2d_vjp` を `push_v3` で登録 |
| `AvgPool3d` | V3 | `avg_pool3d`（`ceil_mode=false`） | 同上 | `grad::avg_pool3d_vjp`（1 階の腕から抜き出し。式・評価順は不変） |
| `AdaptiveAvgPool2d` | V3 | `adaptive_avg_pool2d`（出力サイズはノード shape から） | 同上 | 1 階と同じ `adaptive_avg_pool2d_vjp` |

残したもの（fail-closed のまま）: `MaxUnpool`（§21.2 C 区分）。`Conv3d`／`ConvTranspose3d` は #3080(b)。

### 30.2 §21.2・§21.3 からの差分

- **Max 系は V2 ではなく V1 になった**: argmax をホストで再計算せず、forward が確定した `index`（先勝ちタイ・NaN 規則込み）をそのまま使う。タイ規則は構造上 1 階と一致する。`index` が入力空間の範囲外なら子テープへ書く前に型付きエラーにする。
- **Avg 系の構造は `Fold` 経由ではなく索引の合成に統一した**: Adaptive は窓の大きさが可変（`H % Ho != 0` では固定の kernel/stride にならない）、3D には fold が無いため、§21.3 の「`Fold`（col2im）経由」は `AvgPool2d` にしか当てはまらない。3 variant を同一の構造（`g` を `[N·C, 出力空間]` へ平坦化 → 窓の分類ごとに `gather(1, 出力位置)` → `1/s` → `zeros.scatter_add(1, 入力位置)` → `s/d` → 入力 shape へ）に揃えた。窓の列挙は 1 階と同じ情報源（`pool_window_input_pos`・`adaptive_window`・`pool3d_layout` の窓規約）から作る。
- 索引テンソルは `[N·C, E]`（`E` は 1 平面の窓要素の総数）。`i32` の範囲と `N·C·E` の桁あふれは確保前に型付きエラーで拒否する。

### 30.3 数値契約

- 値は 1 階のホスト関数（`f64` アキュムレータ・1 回 downcast）を `push_v3` で登録するため `cg.grad` は 1 階と bit 一致する。構造側は窓を divisor `d` ごとに `gather` → `1/s` → `scatter_add`（`f64` 集約）→ `s/d` で組む（`s` は `d` 以下の最大の 2 のべき乗。重み `s/d ∈ (0.5, 1]`。codex-review 指摘・PR #3352）。(a) 除算の前に窓内を `f64` で集約するため相殺する上流でも丸め誤差が残らない。(b) 集約前に厳密な `1/s` を掛けて窓内和を `|g|` 程度に抑える。(c) 重みを 1 以下にするため、二階の逆伝播で seed を増幅する乗算が無く（`d=3` で `seed=3e38` が `inf` になる旧構造を解消）、`gather` の VJP が集約する値は `|seed|·m/d ≤ |seed|` に収まる（§21.1(5)）。(d) divisor が異なる分類（`count_include_pad=false` の境界窓・Adaptive の不均一窓）は部分和を f32 で丸めてから足すため、桁違いの打ち消しで孫テープ再生値が 1 階値から外れうる。構造を組む前にホストで構造を模擬し（`check_structure_contract`）、REQ-2 複合判定を外れる入力・集約前中間和が f32 範囲を超える入力は型付きエラーで拒否する（§27.3 と同型の fail-closed。保証は判定を通った入力に限る。同一 `g` の再生を前提とし、tolerance は不変）。
- tolerance・baseline・FMA 契約・依存・`unsafe` は変更していない。

### 30.4 テスト

- `crates/autodiff/tests/create_graph_pool.rs`: Hessian と有限差分の突合（平均系は重なり・padding・`count_include_pad`、Adaptive は 4→2・5→3、最大系はタイなしの入力・重なり・padding・dilation）、先勝ちタイの解析曲率と重複索引の 1 階 bit 一致（`first_order()` も）、平均系の値が打ち消し入力で 1 階と bit 一致すること、3e38 の上流での 1 階・`cg.grad`・二階の有限性、`jvp_create_graph`（孫テープ）が独立な参照と一致すること、`MaxUnpool` の fail-closed と `child` が空のままであること。
- `create_graph/pool.rs` の単体テスト: 構造値が 1 階のホスト関数と REQ-2 で一致、Max の gather 再生が forward と bit 一致（NaN・タイ・負値）、範囲外 `index` が型付きエラー。
- `tests/pool3d_parity.rs`: 旧 `create_graph_is_a_typed_error_not_a_panic` を、成功して 1 階勾配と bit 一致する確認へ反転した。`tape.rs` に `pooling_family_supports_create_graph` を追加。
- f32 overflow を引き起こす平均系の打ち消し入力は divisor があるため構成できなかった。構成できない回帰ベクトルは主張しない（代わりに大振幅の上流での有限性を確認）。

### 30.5 所有者へ戻す論点・申し送り

- CUDA／Metal 実機での create_graph とプーリングを組み合わせた parity 実測は未実施（#3168・#3169 系への申し送り）。
- §21.4 のサブイシュー（(a) Max 系／(b) Avg 系）は起票されていなかったため、5 variant を本イシューで扱った。

### 30.6 変えていないもの

1 階 `Tape::backward` の結果（bit 同一）・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・公開 API（`api_surface`）。

追記（#3823）: `Op::AdaptiveAvgPool3d` を V3 で `create_graph` の対象に加えた（窓表は `adaptive_window` を軸ごとに呼ぶ `plan_adaptive3d`）。adaptive max 3d は `Op::MaxPool3d` を記録するため追加の `Op` はない。記録は `docs/autodiff-pool3d-ops-decision.md` §21。

## 31. 実装記録（#3086・線形代数 Op と FFT の create_graph 対応の可否と対応分。親 #3076）

### 31.1 23 件の判断

§21.2 を正とした（#3086 の issue は `Stft`・`Istft` を実装側に置く案だったが、§21.2 の理由が成立するため fail-closed にした）。

| Op | 判断 | 方式 | 理由・子テープへ積む Op |
|---|---|---|---|
| `Fft`・`Ifft` | 実装 | V1 | 随伴は逆向きの FFT（`norm` は `Backward <-> Forward` を入れ替え、`Ortho` は不変）に、実軸の `narrow`／ゼロ定数との `concat` を足すだけで書ける。積む Op: `Ifft`／`Fft`・`Narrow`・`Concat` |
| `Rfft` | 実装 | V1 | `irfft(g * h, n, dim, swap(norm))`。`h` は DC と（`n` 偶数の）Nyquist で 1、それ以外で 0.5 のホスト定数（0 を含まないので `inf * 0` は起きない）。積む Op: `Irfft`・`Mul`・`Narrow`・`Concat` |
| `Irfft` | 実装 | V1 | `rfft(g, n, dim, swap(norm)) * c`。`c` は DC と Nyquist で 1、それ以外で 2。bin 軸を入力の bin 数 `m` へ合わせる。積む Op: `Rfft`・`Mul`・`Narrow`・`Concat` |
| `Stft`・`Istft` | fail-closed | — | 窓とフレームの overlap-add を再生可能な `Var` 演算で組むには O(T) 個のノードが要る（§21.2）。`center=true` の反射パディングは #3084 で `PadMode` が再生可能になったため保留理由ではない |
| `Inv` | 実装 | V1 | `dA = -(X^T g X^T)`（`X` は `Inv` ノードの写し）。積む Op: `Transpose`・`MatMul`（`matmul_fp32_strict`）・`ScalarUnary{Neg}` |
| `Solve` | 実装 | V1 | `dB = solve(A^T, g)`、`dA = -dB X^T`。積む Op: `Solve`・`Transpose`・`Contiguous`・`MatMul`・`Neg` |
| `SlogdetLogAbsDet` | 実装 | V1 | `dA = broadcast(g) * inv(A)^T`。積む Op: `BroadcastTo`・`Inv`・`Transpose`・`Mul` |
| `Det` | 実装（判定付き V1） | V1 | `dA = broadcast(g * det) * inv(A)^T`。§21.2 の行別スケール＋2 のべき乗チャンク構造（V3）は実装していない。V3 が必要になる入力は 29.3 の判定で拒否する |
| `Cholesky` | fail-closed | — | 二階の式が複雑（§21.2） |
| `Pinv`・`Lstsq` | fail-closed | — | 二階の式が複雑で、`rcond` による打ち切りが区分定数になる（§21.2） |
| `MatrixNorm` | fail-closed | — | 二階の式が複雑で、`Nuc`／`Spectral` は SVD の縮退を含む（§21.2） |
| `QrQ`・`QrR`・`SvdU`・`SvdS`・`SvdVh`・`EighValues`・`EighVectors` | fail-closed | — | 多出力ノードが兄弟の値を非追跡ペイロードとして持つ（§8 (c)）。固有値・特異値が縮退すると二階微分が不安定になる |
| `SlogdetSign`・`MatrixRank` | fail-closed | — | 1 階 VJP が恒等的にゼロ（`grad.rs` の明示ゼロ）で二階の対象がない |

件数: 実装 8（FFT 4・線形代数 4）、fail-closed 15、合計 23。

### 31.2 FFT の数値契約

- 値は 1 階 VJP（`fandhe_ai_tensor_core::fft::*_vjp_host`）と REQ-2 統一複合判定で一致する。bit 同一は主張しない（子テープは `Var` の FFT 呼び出し、1 階はホスト関数で、どちらも f64 内部だが定数 2 のべき乗の掛け順が異なる）。
- 掛ける定数（0.5・2・ゼロ詰め）は 2 のべき乗で丸めに影響しない。FFT は有限和で段をまたぐ増幅がないため overflow の上界判定は付けない。真の値が f32 を超える場合だけ 1 階と同じく `inf` になる。
- `FftNorm` は `#[non_exhaustive]`。未知 variant は `validate_ancestors` が子テープへ書く前に `Err(Backward)` で拒否する（`check_fft_norm`）。

### 31.3 線形代数の数値契約と総括的な適用判定

1 階 VJP は f64 の LU で計算し f32 へ丸めるのは最後の 1 回だけだが、子テープの構造は f32 の `Var` 演算の連鎖である。そのため構造を積む前に f64 参照（`eval::linalg::inv_and_det_f64`。読み取り専用の補助関数で既存関数の数値は不変）で各段の値と上界を求め、次のいずれかなら `Err(Backward)` で拒否する（呼び出し側のロールバックで `child` は空へ戻る。§27.3・§28.3 と同じ形）。

- 上流 `g`（`Solve` は `b` も）に非有限要素がある。行列が特異で逆行列を作れない。
- 構造の段（`X`、`X^T g`、`X^T g X^T`／`solve(A^T, g)`・`dB X^T`／`g * X`、`Det` は `det` と `g * det`）のどれかが、非有限・`2^125` 以上（`STAGE_BOUND_GUARD`。値は変えていない）・「非零なのに f32 の正規化最小値未満」（ゼロ化・subnormal 化しうる）。
- 二階の逆伝播の上界（seed の各要素の絶対値 1 以下を仮定し、`Inv`・`Solve` は `(n * max|X|)^4 * max(1,|g|)`、`Det` 系は `^3` に `max(1,|det|)` を掛けた保守的な見積もり）が `2^125` 以上。

保証範囲: 判定を通った入力では、`cg.grad` が 1 階と REQ-2 で一致し、seed が 1 以下の二階・孫テープへの再生が有限になる。対象外は §27.3 と同じ（上流 Op・|seed|>1・三階以上・真の値が f32 を超える場合）。判定は保守的で、拒否されても実際に overflow するとは限らない。`Det` は V3 を作らなかったため、`A = diag(1e20, 1e20)`（`det = 1e40`）のような「V3 なら受理できる」入力は拒否する。

### 31.4 テスト

- `crates/autodiff/tests/create_graph_linalg_fft.rs`: 8 件の Hessian を 5 点中央差分と REQ-2 判定で突合（FFT は norm 3 種 × 長さ縮小・同長・拡大 × rank 1〜3・dim 先頭／中央、`Solve` は `A`・`B` の混合項を含む）。1 階の bit 同一・`cg.grad` の REQ-2 一致・孫テープ再生の一致。拒否例（`A=[[1e-39]]` の `Inv`、`A=[[1e-10]]`・`B=[[1e30]]` の `Solve`、`diag(1e20)` の `Det`）が `Err(Backward)` で `child` が空・同じ `child` で再試行できること。ほどほどの入力が受理されること。fail-closed の 15 件が型付きエラーで拒否されること、`requires_grad == false` の部分木の fail-closed Op は定数として扱われること。
- `tape.rs` の `linalg_fft_family_supports_create_graph`: 8 件が `true`、隣接 5 件が `false`。
- 二次形式の FFT 損失は勾配が入力に対し厳密に線形なので、f32 の勾配丸め雑音を抑えるため刻み 0.5 の中央差分を使った（判定式・tolerance は変えていない）。

### 31.5 所有者へ戻す論点

1. `Det`・`Inv`・`Solve`・`SlogdetLogAbsDet` で判定に引っかかる入力を、拒否ではなく §21.2 の S2／V4（行別スケール＋チャンク）で受理する方向へ広げるか。
2. `SlogdetSign` を損失に使う経路は fail-closed のため create_graph 全体が拒否される（使い勝手上の制約）。
3. `Stft`・`Istft` は overlap-add の構造（O(T) 個のノードが要る）を解く設計が決まったら再検討する（`PadMode` は #3084 で再生可能になり、保留理由ではなくなった）。
4. 分解系（`Svd*`・`Eigh*`・`Qr*`）の縮退の扱いを決めたうえでの起票（起票にはユーザーの承認が要るため本 issue では行っていない）。
5. CUDA／Metal 実機での `cg.grad` の parity は未確認（線形代数の forward は GPU からホスト f64 へフォールバックする。#3168・#3169 と同じ申し送り）。

### 31.6 変えていないもの

1 階 `Tape::backward` の結果（bit 同一）・tolerance・baseline・`STAGE_BOUND_GUARD` の値・FMA 契約・依存・`unsafe`・`docs/spec`・facade の公開面。

## 32. 実装記録（#3087・facade 経由の確認と拒否基準の差し替え。親 #3075）

- facade の `backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi` で、§22〜§31 で拡張した Op 族の代表を確認するテストを足した（対応表は `autodiff-functional-transforms-design.md` §34.1）。§21.6 の基準テストに対応する facade 側のテストは `crates/facade/tests/create_graph_facade.rs` の `*_create_graph_via_facade`（17 件）。
- 拒否の基準 Op を `LogSumExp`・`Max`（C 区分。将来の拡張で対象になりうる）から恒久対象外の `Op::Custom`（§21.2 A 区分）に替えた。`.is_err()` は `Err(AutodiffError::Backward(_))` の一致に強めた。
- 1 階 `first_order()` は素の `backward` と bit 一致。`cg.grad` は §9 (i) のとおり REQ-2 が契約で、gelu・gelu_tanh・inv・det・huber・cross_entropy は REQ-2、それ以外は実測で bit 一致のため bit 一致で固定した。
- GPU 実機（LayerNorm・Conv2d・MaxPool2d）は `#[ignore]` で追加。実測は #3168・#3169 へ申し送る（`docs/perf/logs/create-graph-extended-ops-3087/README.md`）。
- 変えていないもの: 公開 API・1 階 `backward` の値・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・`crates/autodiff/src`。

## 33. 決定記録（イシュー #3725・親 #3719。create_graph の C 区分・統計縮約 7 Op）

### 33.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えない
- **基準**: `origin/main` の `69881d9da`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: §21.2 の C 区分（族を割り当てず fail-closed に固定した 24 Op）のうち、統計縮約の 7 Op（`Var`・`Std`・`VectorNorm`・`PNorm`・`LogSumExp`・`Nansum`・`Nanmean`）。§21.2 の C 表は方式欄を「V3」とだけ書くが、Op ごとに中身が違う（33.10）
- **根拠**: §21.1（共通方式 V1〜V4・S1〜S3・閉包性）、§21.6（fail-closed 契約）、前例は §24（Softmax／LogSoftmax の V3）、§27（LayerNorm／RmsNorm の S1 と `check_structure_stages`）、§28、§31（総括的な判定）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3791（Var・Std・VectorNorm・PNorm）と #3792（LogSumExp・Nansum・Nanmean）。承認は #3767、実機 parity は #3856（`<cuda-node>`）・#3858（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **推奨**: **実装する（7 Op すべて）**。理由は次の 4 つ
  1. 1 階 VJP がすべてホストの f64 関数で、V3 の値にそのまま流用できる（`crates/autodiff/src/grad.rs` の `var_vjp`:8110・`std_vjp`:8181・`vector_norm_vjp`:8268・`logsumexp_vjp`:8362・`pnorm_vjp`:8472、`crates/tensor-core/src/stat_reduce.rs` の `nan_reduce_vjp_host`:583）
  2. 構造に要る Op がすべて既に `supports_create_graph == true`（33.11）
  3. S1 と総括判定の前例（§27.3）がある
  4. 分散・ノルム・logsumexp を含む損失が `jvp`／`jacfwd`／`hvp` で拒否される実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 7 Op を実装する | 正則化項・logsumexp 損失の HVP が使える。追跡表の項目 3 が「ある」に近づく | 実装と保守の費用。総括判定の追加 |
| B | 対象外にして fail-closed を恒久契約にする | 費用ゼロ | 上記の損失で高階変換が使えないまま残る |

### 33.1 公開形

該当なし。新しい公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。`crates/facade/tests/api_surface.rs` には、この 7 Op に関わる否定ガードも保留 doctest ガードも無く、正ガードへ反転するものも無い。実装 PR で変える箇所:

- facade の rustdoc（`crates/facade/src/lib.rs`）にある「対象 Op の正本は §21.2・§22〜§31」の範囲に §33 を加える
- `Op` の doc コメント（`crates/autodiff/src/tape.rs`）
- `supports_create_graph`（`tape.rs:2526`）の網羅 match で 7 Op を false 側から true 側へ移す。ワイルドカードは足さない。`VectorNorm` は payload で判定し（`ord` が `L1`／`L2` なら true）、`#[non_exhaustive]` の未知 `ord` は false にする（`ScalarUnary` の前例）

### 33.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `backward_create_graph` に `std` か `logsumexp` を含む CPU だけで通る HVP 例を 1 つ足す。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 33.3 エラー型

- 新しい variant は足さない。総括判定で外れた入力、非対応の `ord`、非有限レーンの拒否（33.12）は `AutodiffError::Backward(String)` にする
- 検証順: 判定は子テープへ書く前に行う（`validate_ancestors` か cgrad 構築の冒頭）。拒否したら `Tape::backward_create_graph` のロールバックで `child` を空に戻し、再試行できるようにする（§27.3 と同じ）。shape・`dim`・`correction` は forward 側の確保前検証を通ったものだけが届く。本番経路で `unwrap`／`expect` を使わない

### 33.4 テスト計画

候補名は案であり、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_stat_reduce.rs` に置く。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|--------------|--------|------|---------------|----------------|----------------|
| 1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致（V3 は CPU で bit 一致も見る） | `stat_reduce_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致（7 Op × `dim` None／Some × rank 1〜3 × `correction` 0／1 × `p` ∈ {0.5, 1, 1.5, 2, 3}。5 点中央差分 h=1e-2 は §27.4 の前例どおり。判定式は変えない） | `stat_reduce_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 必須ベクトルが 3 段（1 階・`cg.grad`・`jvp_create_graph` 経由の孫テープ再生）で有限 | `stat_reduce_mandatory_vectors_finite_in_three_stages` | CI | 未実測 | 未実測 | 未実測 |
| 分母ゼロのレーン（std=0・‖x‖=0・p<1 で x_i=0・全 −inf・nanmean の count=0） | `stat_reduce_zero_denominator_lanes` | CI | 未実測 | 未実測 | 未実測 |
| 安全でない入力の拒否・`child` が空・再試行できる | `stat_reduce_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 構造の全経路が有限か拒否（§27.4 と同型の掛け合わせ。受理と拒否の両方が出ることも確かめる） | `stat_reduce_sweep_every_structure_path_is_finite_or_rejected` | CI | 未実測 | 未実測 | 未実測 |
| 隣接 Op（`MatrixNorm`）が fail-closed のまま | `stat_reduce_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由（代表は `std`・`logsumexp`） | `crates/facade/tests/create_graph_facade.rs` に `*_create_graph_via_facade` を追加 | CI | 未実測 | 未実測 | 未実測 |
| CUDA／Metal の parity（forward がホストへフォールバックするかを含む。33.12） | `create_graph_stat_reduce_cuda_parity`／`create_graph_stat_reduce_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場・名前は #3776・#3777 の雛形が確定するまで仮。測り方は #3739 に従う | `#[ignore]` | 未実測 | 未実測 | 未実測 |

実機の実行は #3856・#3858 が担う。Linux や開発機の代替値で pass にしない。

### 33.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない（作るなら実機の実測値に限り所有者承認）
- 1 階は構造上 bit 同一（§21.1(1)）。V3 の Op は `cg.grad` の値も CPU で 1 階と bit 同一。V1／V2 は REQ-2
- f64 長軸縮約の契約（`coding-rust.md`。二乗和は先に f64 へ上げてから二乗する）は V3 の値側で守る。構造側の f32 合成は値を決めない。FMA 契約には影響しない
- 必須ベクトル（3 段すべてで有限かつ一致。外れる場合は総括判定で拒否され `child` が空になることを固定する）:
  - 大スケール `x=1e20`・`[-1e20, 1e20]`
  - 中心化の丸め `[16777216, 16777218]`（Var・Std）
  - 小スケール `[1e-30, 1e-30]` と非正規化数の入力
  - 大きな upstream `g=3e38`・`g=[3e38, -3e38]`
  - 定数レーン（std=0）・全ゼロレーン
  - LogSumExp の `[-inf, -inf]`・`[+inf, 1]`・`[+inf, +inf]`
  - PNorm の `p=0.5` でゼロ要素を含むレーン、極小 `p`（例 0.01）× 長いレーン
  - NaN を含むレーン（Nansum／Nanmean）
- 保証範囲は §27.3 と同じ書き方にする。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上の微分と、真値が f32 を超える場合（1 階と同じく `inf`）は対象外

### 33.6 互換への影響

**追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる公開型が無く（`Op` は `pub(crate)`）、`AutodiffError` の variant も公開シグネチャも変わらない。以前 `Err` だった入力が `Ok` になる受理範囲の拡大であり、§1.1 の破壊的条件には当たらない。`Op` の payload（`dim`・`correction`・`ord`・`p`）は再生に必要な値を持っており、追加は要らない。

### 33.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は #3767 の承認後の実装 PR で書く。文案: `**適用記録（イシュー #3791・#3792・親 #3725。承認: <#3767 の回答 URL>）**: 統計縮約 7 Op を create_graph の対象にした。公開名の追加なし。`
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認後の PR で行う。承認が無いうちは書かない）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 3 の設計記録の欄に §33 を追記）

### 33.8 ベンチと性能への影響

既定経路（`Tape::backward`・forward）は変わらない。`supports_create_graph` は create_graph の入口でしか呼ばれない。増えるのは create_graph 経路の構造ノード（1 Op あたり数〜十数ノード）と総括判定のホスト走査 O(numel) だけである。既定経路に触れないので前後比較は不要と判断する。実装で既定経路に触れた場合は、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 33.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` なし。`erf` 等の外部クレートも使わない。

### 33.10 族の方式と式（Op ごと）

記号: `x_m` は子テープ上の入力の写し、`g` は子テープ上の upstream、`g_b` は `g` を縮約軸へ broadcast したもの。縮約軸は `dim` を permute／reshape で `[lanes, axis_len]` に寄せて扱い、終わったら戻す（`Permute`・`Reshape`・`Contiguous`。`dim=None` はレーン 1 本）。再生（R）は公開メソッドへ委譲する（`Var::var`:7026・`std`:7087・`norm_l1`:7109・`norm_l2`:7116・`logsumexp`:5999・`norm_p`:6017・`nansum`:5245・`nanmean`:5239。いずれも `crates/autodiff/src/var.rs`）。V3 の値に使う 1 階のホスト関数は `pub(crate)` にする（本体・数値は変えない）。

**#3791 側**

- **Var（V3。中心化を安定化する）**: cgrad = `g_b · 2·dev / (n−c)`。dev は §21.3／§27.1 の安定な中心化（`x_ref=Narrow`・`d=x−x_ref`・`dev=d−Mean(d)`・補正 `dev2=dev−Mean(dev)`）で作る。`create_graph_norm::stable_centering`（`create_graph_norm.rs:640`）を軸一般化して共用する。dev について線形なので S1 のスケールは要らない。値は `var_vjp`。`Mean` の f32 部分和の overflow（§27.2(c) と同じ型）は総括判定で拒否する
- **Std（V3 + 2 段スケール）**: cgrad = `g_b ⊙ dev / ((n−c)·std)`。dev／std はスケール不変なので、まず `x/s0`（s0 は `max|x|` 以上の 2 のべき乗。指数は [-126, 127] にクランプし、全ゼロは 1）で前スケールし、安定な中心化のあと、さらに `dev/s1`（s1 は子テープ上の実値 `max|dev2|` 以上の 2 のべき乗）で正規化する。そのうえで `std_s = sqrt(Σ dev_s² / (n−c))` を Sum・Mul・Div・Sqrt で合成する。`|dev_s / std_s| ≤ √(n−c)` に収まる。値は `std_vjp`。`(std as f32)==0` のレーンは 1 階が 0 勾配にマスクしているので V2 にする。出力側の `where_cond` だけでは足りない。捨てた側の `Div` の VJP が分母 0 で NaN を作るため、分母を `where_cond(mask, 1, std_s)` で先に守る。さらに分母だけの保護でも足りない。出力を 0 に置き換えると逆伝播で `Sqrt` にゼロの cotangent が届き、`Sqrt` の微分係数 `0.5/y`（`crates/autodiff/src/eval/scalar.rs:90`）が `y=0` で `0×inf=NaN` になる。そこで定数レーンでは `Sqrt` に入る二乗和 `Σ dev_s²/(n−c)` を先に `where_cond(mask, 1, 二乗和)` で正の定数へ置換し、そのあとで出力を `where_cond(mask, 0, …)` でゼロにする（`Sqrt` の入力側を守る）。前スケールは §27.2 が将来案に残した「S0」を、この族で採る形になる（§27.2 の本文は書き換えない）。代替は `x_m.std` の自己再生（`Op::Std` 自身を積む）で、33.14 に載せる
- **VectorNorm L1（V3 の値 + V2 の構造）**: 1 階は `g·sign(x)` を f32 の乗算で計算している（`grad.rs:8268` 以降。`g=inf` かつ `x=0` で NaN）。構造は `where_cond(x>0, g_b, where_cond(x<0, −g_b, 0))` とし、0/1 定数を掛ける方式は使わない（§21.1(3) の `inf*0` 規則）。値は `vector_norm_vjp` を V3 で入れて 1 階と bit 一致させる。x による二階は 0
- **VectorNorm L2（V3 + S1）**: cgrad = `g_b ⊙ x_s / ‖x_s‖₂`。`x_s = x/s` で、x/‖x‖ はスケール不変なので戻しは要らない。‖x_s‖ は Sum・Mul・Sqrt で合成し、値は 1 以上 √n 以下になる。‖x‖=0 のレーンは分母を `where_cond` で 1 にし、出力を 0 にする。ただし `Sqrt` の出力だけを置換しても、逆伝播で `Sqrt` にゼロの cotangent が届き、微分係数 `0.5/y`（`crates/autodiff/src/eval/scalar.rs:90`）が `y=0` で `0×inf=NaN` になる。そのため全ゼロレーンでは `Sqrt` に入る二乗和 `Σ x_s²` を先に `where_cond(mask, 1, 二乗和)` で正の定数へ置換し、そのあとで出力をゼロにする（`Sqrt` の入力側を守る）。NaN は IEEE のまま伝播させる（1 階の NaN 分岐と同じ）。値は `vector_norm_vjp`
- **PNorm（V3 + S1 + V2）**: cgrad = `g_b ⊙ sign(x) ⊙ (|x_s| / ‖x_s‖_p)^(p−1)`。sign は `where_cond` の 3 分岐にする。`x_i=0` の要素は `|x_s|` を `where_cond(x==0, 1, |x_s|)` で守ってから `PowScalar` に入れ、出力を 0 にする（p<1 で `0^負` が inf になるのを防ぐ。1 階の劣勾配の選び方と同じ）。`‖x_s‖_p = (Σ |x_s|^p)^(1/p)` は Abs・PowScalar・Sum で合成する。全ゼロレーンでは `Sum` の結果（`PowScalar(1/p)` の入力）も同様に `where_cond` で正の定数へ先に置換する（`0^(1/p)` の微分係数が `p>1` で `0×inf=NaN` になるのを防ぐ）。極小の p では f32 で overflow するので総括判定で拒否する。`±inf` を含むレーン（1 階は均等分配の特別分岐）は 33.12 と 33.14 で扱う。値は `pnorm_vjp`

**#3792 側**

- **LogSumExp（V3）**: 有限なレーンの cgrad = `g_b ⊙ softmax(x_m, dim)`（`dim=None` は reshape して軸 0）。Softmax は #3077（§24）で対象になっており依存は満たされている。値の範囲は [0, 1] で `|cgrad| ≤ |g|`。代替の `g·exp(x_m − lse_m)` は LogSumExp 自身を積むので採らない。値は `logsumexp_vjp`。非有限レーンの 3 分岐（全 −inf は 0、+inf は均等分配、NaN は伝播）はこの構造では表せない。推奨は V2: 入力を `where_cond(非有限レーン, 0, x_m)` で守り、全 −inf レーンは 0、+inf レーンはホスト定数 `1/inf_count` を +inf の位置に置いて `g_b` と選び合わせ、NaN レーンは伝播に任せる。代替は非有限な x を入口で拒否する案（§27.2(a) 型）で、33.14 に載せる
- **Nansum（V3 の値 + V2 の構造）**: 構造は `where_cond(isnan_mask, 0, g_b)` で `x_m` に依存しない（x による二階は 0）。値は `nan_reduce_vjp_host`（NaN の位置は `0×t` なので、`g` が非有限なら NaN）。構造との違いは `g` が非有限な場合の構造側だけに限られる
- **Nanmean（V3 の値 + V2 の構造）**: 構造は `where_cond(isnan_mask, 0, g_b / count)`（count はホストの整数定数）。値は `nan_reduce_vjp_host`（f64 で割ってから 1 回 downcast）。count=0（全 NaN）のレーンは分母を 1 に守って構造を有限にし、値はホスト関数の NaN をそのまま使う（1 階と同じ）

### 33.11 閉包性と族間の依存

- 子テープへ積む Op: `Reshape`・`Permute`・`Contiguous`・`Narrow`・`BroadcastTo`・`Sum`・`Mean`・`Mul`・`Add`・`Where`・`ScalarBinary`（Sub・Div）・`ScalarUnary`（Sqrt・Abs・PowScalar・Neg）・`Softmax`（LogSumExp だけ）。基準時点で `supports_create_graph`（`tape.rs:2526`）と `scalar_unary_replayable`（`create_graph.rs:145`）で true になっていることを確かめた。`ScalarBinary` は実装前に origin/main で再確認する
- 他族への依存は #3077（Softmax）だけで、マージ済み。7 Op はどれも自分自身を構造に積まない（Std の自己再生は代替案）
- 孫テープの再生では、子テープ上にある 7 Op の forward の写しが再生されるので、7 Op 自身が true であることが要る（族の中で閉じる）
- 依存順: #3791 と #3792 は互いに独立。`stable_centering` の共用化は #3791 が持つ

### 33.12 fail-closed・総括的な適用判定・拒否テスト

- **総括判定**: `check_structure_stages`（`create_graph_norm.rs:338`）と同型の判定を族全体に置く。構造の forward の各段、二階の逆伝播の「cotangent × 微分係数」、境界の cotangent の上界をホストが f64 で求め、`2^125` 以上か非有限になる段があれば拒否する（閾値と seed の絶対値 1 以下という前提は §27.3 と同じ）。個別の条件を足していく方式は、§27.3 でレビューが収束しなかった経緯から採らない。特に危ない段は PNorm の `(Σ)^(1/p)`、Std／L2 の低分散レーンで `1/std²` 型の係数が cotangent を増幅する段、Var の `Mean` の部分和
- **入口での拒否の候補**: 非有限要素を含む x（Std／L2／PNorm／Var。推奨は「NaN は伝播、±inf は拒否」）、非有限の g（§27.3 と同じ）。33.14 で問う
- **既存テストの差し替え（#3792 の作業）**: `crates/autodiff/tests/create_graph.rs` の `create_graph_rejects_unsupported_op_logsumexp`（:697）と `create_graph_rejects_softmax_mixed_with_unsupported_op_and_keeps_child_empty`（:2955）は LogSumExp を拒否の見本にしており、LogSumExp が true になると壊れる。隣接 Op は `MatrixNorm`（§21.2 の #3086 で fail-closed。ノルムに近く、兄弟の C 区分 issue の対象でもない）に替える。実装時点で `MatrixNorm` が true になっていたら恒久対象外の `Op::Custom` に替える。`Max`／`Amax` は兄弟 issue と同時に true になりうるので使わない
- **CUDA／Metal の forward**: forward は 1 階の既存経路のままで、本設計では変えない。create_graph の構造ノードはホストの再生経路（既存のホスト実装）で評価し、GPU カーネルを新設しない。GPU で cgrad の値が一致するかは未実測で、#3856・#3858 が `#[ignore]` テストで確かめる（33.4）
- §21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない

### 33.13 セキュリティ観点・スコープ外・Closes／Refs

- A03: shape・`dim`・`correction` は forward 側の確保前検証を通ったものだけが届く。総括判定はホスト走査で、新しい確保は O(numel) の f64 一時領域に限る
- A04: 拒否時に子テープを空に保ち、fail-closed を維持する
- A06: 依存を追加しない。A08: 該当なし。秘密情報・ホスト名・個人のパスは書かない
- **スコープ外**: GPU 実機の parity（#3856・#3858）、測り方（#3739）、f64 テープの create_graph（#3722）、S2 の実装（拒否範囲を狭めるかは 33.14）、`VectorNormOrd` の新 variant。新しい issue は承認なしに起票しない
- `Closes #3725`。`Refs #3791 #3792 #3767 #3719`

### 33.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 族の採否 | 7 Op を実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2. LogSumExp・PNorm の ±inf レーン | V2 で 1 階の極限の意味を写す／入口で拒否 | V2 で写す | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 3. Std／L2／PNorm／Var の非有限な x | NaN は伝播し ±inf は拒否／全部拒否／全部受理 | NaN は伝播し ±inf は拒否 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 4. 総括判定で外れる入力 | 型付きエラーで拒否（§27.2 と同じ）／S2 を作って受理 | 型付きエラーで拒否 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 5. Std の構造 | 2 段スケールの合成／`Op::Std` の自己再生 | 2 段スケールの合成 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 6. 前スケール S0 をこの族で採ること（§27.2 の将来案を先に使う） | 採る／採らない | 採る | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 7. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別方式 | #3739 に従う | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |

### 33.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 34. 設計記録（イシュー #3724・親 #3719 系。create_graph の C 区分・選択縮約 7 Op）

### 34.0 位置づけ・承認根拠・境界・推奨

- 状態: **設計記録のみ**。承認は #3767 の回答待ちで、本節は承認を代行しない。コード・公開面・tolerance・baseline は変えない。基準 sha は `69881d9da`。
- 対象 7 Op: `Max`・`Min`・`Amax`・`Amin`・`OrderSelect`・`MedianAll`・`Quantile`。いずれも `crates/autodiff/src/tape.rs` の `supports_create_graph`（:2526）で `false` の腕にあり、`backward_create_graph` は型付きエラーで拒否する（fail-closed）。
- 根拠: §20（D-A・2026-10-11）、§21.2 の C 区分表、ルート #3711 の起票経緯（実装を既定とする方針）。これらは設計方針の根拠であって承認ではない。
- 推奨: **実装する**。理由は次の 3 点。
  - 7 Op とも 1 階 VJP が「選択（マスク・索引）× 定数重み」の形で、V1／V2／V3 の既存前例（§21.1(3)・§25・§30）で閉じる。
  - 子テープへ積む Op は既に対象の Op とこの族自身だけで、他の C 区分の族（#3725〜#3728）に依存しない。
  - 既定経路（1 階 `backward`）は変わらない。
- 境界: 統計縮約（`Nansum`・`Nanmean` 等。#3725）は扱わない。公開面の追加はしない。実装は #3789（`Max`・`Min`・`Amax`・`Amin`）と #3790（`OrderSelect`・`MedianAll`・`Quantile`）に分ける。
- 訂正の注記: §21.2 の表は選択縮約を「V2」と一括りにしている。本節では Op ごとに V1／V2／V3 を割り当てる。§21.2 の本文は書き換えない。

- 承認の転記（#3767「回答後の扱い」。実装 PR #3789 が行う）: 所有者の回答 <https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013>（2026-11-01）に「設計記録の推奨どおり、すべての論点を承認」とある。本節の論点表の番号は 34.15 で、回答本文が挙げる個別の点の番号とずれるが、全論点の一括承認に含まれると読む（点 1: `Amax`／`Amin` は V3、点 2: `cg.grad` の bit 一致をテストで固定、点 4: 7 Op を全部実装）。上の「承認は #3767 の回答待ち」は本節の初版時点の記述で、本行で承認済みに更新する（既存の文は書き換えない）。

### 34.1 公開形

- 該当なし。新しい公開名は無い。facade は `Var` をそのまま再エクスポートし（`crates/facade/src/lib.rs:281`）、`max`／`min`／`amax`／`amin`／`median`／`kthvalue`／`quantile` と `backward_create_graph`（:935）は公開済みで、変わるのは受理する Op の範囲だけである。
- `api_surface.rs` に本族を拒否する否定ガードは無い（fail-closed は挙動で固定されている）。正ガードに当たるものは 34.4 の facade 挙動テスト `*_create_graph_via_facade` とし、追跡表のセルは実装 PR で更新する。

### 34.2 rustdoc と doctest

- facade `backward_create_graph` の rustdoc（`lib.rs:910` 付近）の「対象 Op の正本」へ選択縮約を追記する。実装 PR で行う。
- doctest は CPU で通る `x.max(None)` を含む二階の例を 1 つ置く。失敗系は `compile_fail` に頼らず挙動テストで検証する。

### 34.3 エラー型

- 新しい variant は足さず、既存の `AutodiffError::Backward` を使う。拒否するのは次の場合。
  - 未知の `QuantileInterpolation`（`#[non_exhaustive]`。`stat_reduce.rs:53`。`validate_ancestors` に `check_fft_norm`〈`create_graph/linalg_fft.rs:68`〉と同形の検査を足す）
  - `OrderSelect` の `index` の範囲外と i32 の桁あふれ（§30.1 の前例）
  - V3 の shape 不一致（`push_v3`）
- 検査はすべて確保より前、かつ子テープへ書く前に行い、拒否時は `child` が空のまま残る。本番経路で `unwrap`／`expect` は使わない。

### 34.4 テスト計画

| 区分 | 内容 |
|---|---|
| CI（ubuntu-latest） | 新設 `crates/autodiff/tests/create_graph_select_reduce.rs`。7 Op の Hessian を 5 点中央差分と REQ-2 判定で突き合わせる。選択だけでは二階が 0 なので合成形を使う（`max(x⊙x)`・`max(x)²`・`amax(x)²`・`kthvalue(x³)`・`median(x)²`・`quantile(x², q)`。`dim` は None／中央軸、補間は 5 種すべて） |
| CI | 1 階 `first_order()` の bit 一致、`cg.grad` の bit 一致、`jvp_create_graph`（孫テープ）と独立参照の一致 |
| CI | タイと NaN の回帰（34.12 の回帰ベクトル） |
| CI | 隣接する fail-closed の拒否テスト: `Op::Custom` との組み合わせで拒否され `child` が空のままであること |
| CI | `tape.rs` 単体テスト `selection_reduce_family_supports_create_graph`: 7 Op が `true`、隣接の `Nansum`・`Nanmean` が `false`（兄弟の族が反転した PR がこの一覧を直す） |
| CI | `create_graph/` 配下の単体テスト: マスク・重みが 1 階ホスト関数と bit 一致、範囲外 `index` が型付きエラー |
| CI | facade `crates/facade/tests/create_graph_facade.rs` に `max_`／`amax_`／`kthvalue_`／`median_`／`quantile_create_graph_via_facade` を `check_create_graph_family` で追加 |
| CI | 34.13 の既存テスト差し替え |
| `#[ignore]`（実機） | `gpu_extended_ops_match_cpu` のケース表へ `max`・`amax`・`quantile` を追加（`create_graph_extended_ops_{cuda,metal}_matches_cpu` で走る）。#3776／#3777 の雛形ができたら登録表へ移す |

実機の結果はすべて **未実測**。実測は #3856（`<cuda-node>`）・#3858（`<metal-node>`）に申し送る。

### 34.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）を使う。tolerance 定数・baseline・ガードレール閾値・FMA 契約は変えない。f64 長軸縮約の契約はホスト関数側でそのまま保たれる。baseline の追加は無い。詳細は 34.12。

### 34.6 互換への影響

- 該当なし。facade の公開型とシグネチャは変わらない。`api-compat-0.14.0-decision.md` §1.2 の項目 3（挙動のみ。`Err` が `Ok` になる受理拡大）にあたり、§8 の手順に当てはめても破壊的変更は生じない。
- tensor-core に `pub fn`（34.10(e)）を足す場合も内部クレートへの追加のみで、facade は `stat_reduce` を再エクスポートしない。

### 34.7 適用記録・索引・追跡表

- `compat-api-scope.md` の適用記録は承認後の実装 PR で書く。本 PR では行わない。
- 本 PR で行うのは `docs/README.md` の索引と、`docs/compat-matrix-ari-tracker.md` 行 3 の「設計記録」セルの更新だけ。

### 34.8 ベンチ

- 既定経路（1 階 `backward`）に影響は無い。変わるのは create_graph 経路と `supports_create_graph` の腕だけで、共有ヘルパーの切り出しも値を変えない。前後比較は不要。

### 34.9 依存

- 追加しない。許容 12 区分と禁止リストに照らして新規なし。新しい `unsafe` も無い。

### 34.10 方式と式

| Op | 方式 | 再生 | cgrad の構造 | 子テープへ積む Op |
|---|---|---|---|---|
| `Max`／`Min` | V2 | `Var::max`／`min` | 1 階 `extremum_first_match_vjp`（`grad.rs:7912`）と同じ走査で bool マスクをホスト生成し `where_cond(M, g を keepdim→broadcast, 0)` | `Reshape`・`BroadcastTo`・`Where`・定数 `Leaf` |
| `Amax`／`Amin` | V3（推奨） | `Var::amax`／`amin` | 一致全要素のマスクと一致数 `k`。`k_safe = max(k,1)` の f32 定数で割り `where_cond`。値は `extremum_even_split_vjp`（:8009）を `push_v3` で載せる | `Reshape`・`BroadcastTo`・`ScalarBinary{Div}`・`Where`・`Contiguous` |
| `OrderSelect` | V1 | `gather(dim, index_keep).reshape` | `gather_like_vjp` ＝ `zeros.scatter_add`。1 階と同じ `scatter_with_fallback(Add)` を通る | `Gather`・`Reshape`・`Scatter{Add}`・定数 `Leaf` |
| `MedianAll` | V3 | `Var::median(None)` | 1 階と同じ規則で中央値 `m` を求め、等価マスク（`m` が NaN なら NaN 同士）と `count` から `where_cond`。値は `median_all_vjp_host` を `push_v3` で載せる | `Reshape`・`BroadcastTo`・`ScalarBinary{Div}`・`Where` |
| `Quantile` | V3 | `Var::quantile(q, dim, interp)` | 1 階と同じ安定ソートと rank 規則で lane ごとの下側・上側の添字と重みを得て、互いに素なマスクと f32 重み定数の `Mul`・`Add` で組む。値は `quantile_vjp_host`（`stat_reduce.rs:507`）を `push_v3` で載せる | `Where`・`Mul`・`Add`・`Gather`・`Scatter{Add}` |

(a) `Max`／`Min`
- 走査は外側 × 軸 × 内側の順で、記録値 `out_value` と `==` で一致した lane 内の最初の要素だけが選ばれる。`out_value` が NaN なら全要素が不一致で勾配は全ゼロになる。規則を 1 階と共用するため、走査を `pub(crate)` ヘルパーに切り出す（1 階の値は変えず、既存テストが無変更で通ることをガードにする）。
- マスクは区分定数なので x による二階微分は 0 で、`g` を通る混合項だけが流れる。

(b) `Amax`／`Amin`
- 1 階は一致全要素へ f32 の `g / (k as f32)` を 1 回だけ配る。`k == 0` の lane は 0 のまま。
- `k_safe` を使う理由は、`k == 0` の lane で `div` の VJP（`-g·y/k²`）が `inf·0` を生まないようにするため（前例: `create_graph.rs:1930` 付近の `safe_a_for_pow`）。
- V3 とする理由は、デバイスの `Div`（Metal の fast-math 等）が正しい丸めである保証が無く、V3 ならどのバックエンドでも `cg.grad` が 1 階と bit 一致するため。`k > 2^24` の丸めは 1 階に既にある限界と同じで、新しい拒否は足さない。

(c) `OrderSelect`
- payload に `k` が無く `kthvalue` を再実行できないため、子テープのタグは `Gather`＋`Reshape` になる（§25 の `Sort` と同じ前例）。

(d) `MedianAll`
- 1 階は f64 で `g/count` を計算し f32 へ丸める。構造側の f32 除算との bit 一致をデバイス演算に委ねないため、値はホスト関数で固定する。要素数 0 の入力では 1 階が空ベクトルを返すことと整合させる。

(e) `Quantile`
- lane に NaN があれば安定順で最後の NaN へ `g` を流す。`lo == hi` なら `g` を直接代入し、それ以外は `g·(1-w)`・`g·w` を配る。f32 に丸めると 0 になる重みの項は、乗算ではなくマスクで外す（`inf*0` を避ける）。
- 規則を 1 か所で持つため、tensor-core の `stat_reduce` に lane ごとの選択位置を返す `pub fn`（仮名 `quantile_select_host`）を足す案とする。1 階側の `sort_order`・`quantile_positions` は private。足すかどうかは #3790 で確定し、代案は 34.15 の論点 3。
- 重みは x について区分定数で、x による二階微分は 0。

### 34.11 閉包性

- 子テープへ積む Op は、`Reshape`・`BroadcastTo`・`Where`・`Contiguous`・`ScalarBinary{Div, Mul}`・`Add`・`Gather`・`Scatter{Add}`・定数 `Leaf` と、写しの forward として積む `Max`・`Min`・`Amax`・`Amin`・`MedianAll`・`Quantile`。前者は既に対象で、後者はこの族を `true` にしたときに初めて孫テープでも閉じる。このため #3789 と #3790 は、担当する Op を同じ PR の中で `true` にする。
- 依存先は §25（#3083 の索引系）と §16（#2062 の `Where`／`ScalarBinary`）だけで、いずれもマージ済み。他の C 区分の族には依存しない。§21.4 の依存順には「#3789・#3790 は §16・§25 の後、他の C 区分と独立」の 1 行を足す扱いとする。

### 34.12 タイ・NaN・1 階との bit 一致

- 1 階 `first_order()` は親テープを加工しないので構造上 bit 同一（§21.1(1)）。
- `cg.grad` が bit 一致する理由は Op で異なる。`Max`・`Min`・`OrderSelect` は選択だけだから。`Amax`・`Amin`・`MedianAll`・`Quantile` は V3 で 1 階のホスト値を使うから。
- 契約として約束するのは REQ-2（§9 (i)）で、テストでは bit 一致で固定する（§32 の運用と同じ）。孫テープ（`jvp_create_graph`）で再生した値は REQ-2 で一致すればよい。
- 回帰ベクトル: タイ（先勝ち・均等分配）、`[0.0, -0.0]`、NaN を含む lane（`Max` は勾配ゼロ、`Quantile` は最後の NaN）、`Amax` で `k == 0` の lane の二階が NaN を生まないこと、上流 `3e38` で 1 階・`cg.grad`・二階が有限であること。

### 34.13 既存テストの差し替え（#3789 で必須）

次の 7 か所は `x.max(None)` を「拒否される Op」の代表に使っており、#3789 で `Max` を `true` にした時点で壊れる。

- `crates/autodiff/tests/double_vjp_feasibility.rs:434`（`c4_unsupported_ops_are_rejected_fail_closed`）
- `crates/autodiff/tests/functional_ops_parity.rs:541`（`h3_rejections_leave_both_tapes_unchanged`）
- `crates/autodiff/src/functional_ops_jvp_tests.rs:419`（`j5_`）・:793（`m5_`。親テープの増分 `len + 2` を検査）・:1177（`c7_zero_paths_and_node_counts`）
- `crates/autodiff/tests/functional_ops_composition.rs:469`（`c7_fail_closed_on_composition`）
- `crates/autodiff/tests/jacobian_hessian_parity.rs:406`（`j4_hessian_propagates_create_graph_rejections_without_touching_child`）

代わりの拒否 Op は恒久的に対象外の `Op::Custom`（A 区分）に統一する（§32 と同じ判断）。`Var`・`LogSumExp`・`Nansum` 等は #3725 で `true` になりうるため使わない。`custom` のケースを既に持つテストでは `max` のケースを「受理される」確認へ反転するか削除し、ノード数を検査するテストは期待値を直す。`stat_reduce_parity.rs` の `create_graph_is_a_typed_error_not_a_panic` は `nansum` を使うので触らない（#3725 の扱い）。

### 34.14 GPU の forward 経路と Phase 10

- `Max`・`Min`・`Amax`・`Amin` の forward はデバイスカーネルで走る（CUDA: `crates/backend-cuda/src/ops.rs:6371`・:6380。Metal: `crates/backend-metal/src/ops.rs:4122`・:4220。Metal の `min` は ±0 の符号が実装依存で bit 一致は主張しない）。マスクは親の記録値から `==` で作るので、各バックエンドの NaN／±0 規則と 1 階の結果が構造上一致する。
- `OrderSelect`・`MedianAll`・`Quantile` の `BackendOps::stat_*` を実装するのは `backend-cpu`（`ops.rs:3665`）だけで、CUDA／Metal では `Unsupported` になりホストのカーネルへフォールバックする（`stat_reduce_ops.rs` 冒頭の経路 ③）。
- 子テープの構造 Op（`where_cond`・`div`・`mul`・`scatter_add`・`gather`）はデバイスで実行され、V3 の値はホストで計算する。実機の結果は全部**未実測**で、Phase 10 の #3856・#3858 へ申し送る。

### 34.15 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. `Amax`／`Amin` の値の方式 | V3 ／ V2 のみ（GPU では REQ-2 で一致） | V3 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 2. `cg.grad` の bit 一致を 7 Op のテストで固定するか | 固定する ／ V3 の Op だけ REQ-2 にする | 固定する（契約は REQ-2 のまま） | 同上 |
| 3. `Quantile` の位置情報の取得元 | tensor-core に `pub fn` を足す ／ autodiff 側で同じ規則を写す | `pub fn` を足す（規則を 1 か所で持つ） | 同上 |
| 4. 7 Op を実装するか | 全部実装する ／ 一部を対象外にする | 全部実装する | 同上 |

### 34.16 その他

- セキュリティ観点: 外部入力は扱わない。`index`・形状・`q`・enum variant・確保サイズは確保前に検証する。秘密情報は書かない。
- スコープ外: 統計縮約（#3725）など他の C 区分の族、公開面の追加、f64 テープ（#3722）。
- Issue の紐付け: 本 PR は `Closes #3724`、`Refs #3767 #3789 #3790`。
- 変えていないもの: コード・依存・`unsafe`・tolerance・baseline・`docs/spec`・既存節の本文・公開 API。

## 35. 設計記録（イシュー #3726・親 #3719。create_graph の C 区分・構造変換 3 Op）

### 35.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えない
- **基準**: `origin/main` の `ad92b6aa7`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: §21.2 の C 区分（族を割り当てず fail-closed に固定した 24 Op）のうち、構造変換の 3 Op（`Dropout`・`Interpolate`・`MaxUnpool`）
- **根拠**: §21.1（共通方式 V1〜V3・閉包性）、§21.6（fail-closed 契約）。前例は §25（索引系・`scatter_vjp`）、§29（`MaskedFill` の `where_cond`）、§30（`MaxPool` の記録済み index を固定する V1、Avg 系の V3 と `check_structure_contract`）、§32（拒否見本を `Op::Custom` に替える方針）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3793。承認は #3767、実機 parity は #3856（`<cuda-node>`）・#3858（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **最初に押さえる事実**: 3 Op はどれも入力 x について**線形**（y = A·x。A は Dropout が記録済みマスク、Interpolate が座標式から決まる固定の重み行列、MaxUnpool が記録済み index による散布）。このため cgrad は `Aᵀ g` で g だけに依存し、x による二階の項は恒等的に 0 になる。二階微分は g を通る経路（下流の非線形）からだけ流れる
- **推奨**: **実装する（3 Op すべて）**。理由は次の 3 つ
  1. 1 階 VJP が supported な `Gather`・`Scatter`・`Mul`・`Where`・`BroadcastTo` と、§30 で前例のある V3 だけで子テープに書ける
  2. `Op` の payload の追加が要らない（Dropout は `mask`、Interpolate は `size`・`mode`、MaxUnpool は `index` とノード shape で足りる）
  3. 学習時の Dropout や U-Net 系の Interpolate・MaxUnpool を含むモデルが `hvp`・`jvp`・`jacfwd` で拒否される実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 3 Op を実装する | Dropout 入りの学習モデルや decoder 系の HVP が使える。追跡表の項目 3 が「ある」に近づく | 実装と保守の費用。Area の構造判定の一般化 |
| B | 対象外にして fail-closed を恒久契約にする | 費用ゼロ | 上記のモデルで高階変換が使えないまま残る |

### 35.1 公開形

該当なし。新しい公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。`crates/facade/tests/api_surface.rs` には、この 3 Op の create_graph に関わる否定ガードも保留 doctest ガードも無い（`DropoutEmbeddingBagHoldDoctestGuard`・`ConvTranspose3dMaxUnpoolHoldDoctestGuard` は層の公開の保留で、create_graph とは無関係なので触らない）。実装 PR（#3793）で変える箇所:

- `supports_create_graph`（`crates/autodiff/src/tape.rs:2526`）の網羅 match で `Dropout`・`MaxUnpool` を true 側へ移す。`Interpolate` は payload で判定する（`InterpolateMode` は `#[non_exhaustive]` なので内側の match に `_ => false` を置く。`ScalarUnary` の前例。§21.6 の「未知 variant は false」を守る）。外側の match にワイルドカードは足さない
- `Op` の doc コメント（`tape.rs:1109` Dropout・`:1365` MaxUnpool の「高階微分非対応」・`:1431` Interpolate・`:2506` の「隣接する `MaxUnpool` は `false` のまま」）、`crates/autodiff/src/max_unpool_ops.rs` のモジュール doc、`crates/autodiff/src/create_graph.rs` の「`MaxUnpool` は対象外」の記述
- facade の rustdoc（`crates/facade/src/lib.rs`）にある「対象 Op の正本は §21.2・§22〜§31」の範囲に §35 を加える
- `is_checkpoint_eligible`（`tape.rs:2014`・`:2073`・`:2098`）は変えない

### 35.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `backward_create_graph` に `interpolate`（Nearest）を含む CPU だけで通る HVP 例を 1 つ足す。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 35.3 エラー型

- 新しい variant は足さない。拒否はすべて `AutodiffError::Backward(String)`: Interpolate の未知 `mode`、`sp_in_numel > i32::MAX`、索引テンソル長の桁あふれ、Area の構造判定外れ、MaxUnpool の index 範囲外・shape 不整合
- 検証順: 判定は子テープへ書く前に行う（`validate_ancestors` か cgrad 構築の冒頭）。拒否したら `child` を空に戻し、再試行できるようにする（§27.3・§30 と同じ）。本番経路で `unwrap`／`expect` を使わない

### 35.4 テスト計画

候補名は案であり、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_structural.rs` に置く。線形 Op は `hessian(sum(op(x)))` が恒等的に 0 で有限差分が何も確かめないので、**非線形を合成した損失**で突き合わせる。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|--------------|--------|------|---------------|----------------|----------------|
| 1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致（CPU では bit 一致も見る。Dropout の非有限 g の drop 位置は 35.10 の既知差として別に固定） | `structural_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致: `sum(interpolate(x)²)`（全 7 mode × `align_corners` × アップ・ダウン・恒等 size × rank 3〜5）、`sum(max_unpool(max_pool(x))²)`（重なりなし・重複 index あり）、`sum(dropout_with_mask(x)²)`。5 点中央差分 h=1e-2 は §27.4 の前例どおり。判定式は変えない | `structural_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 素の和のヘッシアンが厳密に 0（線形性） | `structural_plain_sum_hessian_is_exact_zero` | CI | 未実測 | 未実測 | 未実測 |
| 孫テープ（`jvp_create_graph`）の再生が独立な参照と一致し、3 段（1 階・`cg.grad`・孫）すべてで有限 | `structural_grandchild_replay_matches_reference` | CI | 未実測 | 未実測 | 未実測 |
| Dropout の replay がグローバル RNG を消費しない（`manual_seed` で固定し、`backward_create_graph`／`jvp_create_graph` の前後で次の `rand` が同じ）。`Dropout2d`・`AlphaDropout`（同じ `Op::Dropout` 経路）と `p=1.0` も含む | `dropout_create_graph_does_not_consume_global_rng` | CI | 未実測 | 未実測 | 未実測 |
| 必須ベクトル（35.5）の有限性・bit 一致 | `structural_mandatory_vectors` | CI | 未実測 | 未実測 | 未実測 |
| 拒否（未知 mode は単体テスト、`sp_in` の i32 超過、Area の構造判定外れ、MaxUnpool の範囲外 index）で `child` が空・再試行できる | `structural_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 隣接 Op（`Op::Custom`）が fail-closed のまま | `structural_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| `tape.rs` のメタテスト: Interpolate の既知 7 mode が true、未知は false | `structural_family_supports_create_graph`（単体） | CI | — | — | — |
| facade 経由（代表は `dropout`・`interpolate`・`max_unpool2d`） | `crates/facade/tests/create_graph_facade.rs` に `*_create_graph_via_facade` を追加 | CI | 未実測 | 未実測 | 未実測 |
| CUDA／Metal の parity。GPU ネイティブの mode（Nearest・Bilinear）とホストフォールバックの mode（Bicubic・Area など）を最低 1 つずつ。Dropout と MaxUnpool も含める | `create_graph_structural_cuda_parity`／`create_graph_structural_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場・名前は #3776・#3777 の雛形が確定するまで仮。測り方は #3739 に従う | `#[ignore]` | 未実測 | 未実測 | 未実測 |

実機の実行は #3856・#3858 が担う。Linux や開発機の代替値で pass にしない。

**既存テストで反転・差し替えが要るもの（#3793 の必須作業）**:

- `crates/autodiff/src/tape.rs` の `pooling_family_supports_create_graph`: `!MaxUnpool` を assert しているので true へ反転
- 同 `conv_transpose3d_max_unpool_op_tests::max_unpool_op_meta_properties`: `supports_create_graph()` だけ true へ（`is_checkpoint_eligible` は false のまま）
- `crates/autodiff/tests/create_graph_pool.rs` の `create_graph_still_rejects_max_unpool_after_pooling`: 成功して 1 階と bit 一致する確認へ反転（隣接 Op の拒否は上の新テストへ移す）
- `crates/autodiff/tests/max_unpool_parity.rs` の `records_exactly_one_node_and_rejects_create_graph`: 1 ノード記録の確認は残し、create_graph は成功と 1 階 bit 一致へ

隣接 Op には恒久対象外の `Op::Custom`（§21.2 A 区分。§32 の前例）を使う。`ConvTranspose3d`（#3797）・`LocalResponseNorm`（#3794）など兄弟 issue が並行して true にしうる Op は使わない。

### 35.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない（作るなら実機の実測値に限り所有者承認）
- 1 階は構造上 bit 同一（§21.1(1)。1 階の VJP には触れない）
- `cg.grad` の CPU での bit 一致の見込み: Nearest・NearestExact・MaxUnpool はコピーと f64 決定的集約なので bit 一致。固定 tap の mode は 1 階と同じ f32 積 `u·w` と同じ `scatter_with_fallback(Add)`（f64 集約）を通るので bit 一致。Area は V3 なので値が bit 一致。Dropout は keep 位置で bit 一致し、drop 位置で g が非有限のときだけ 35.10 の既知差がある
- GPU（CUDA・Metal）では `Mul`・scatter を backend カーネルで評価するので、契約は REQ-2 とし、bit 一致は主張しない
- f64 長軸縮約の契約（`coding-rust.md`）: Area の値は 1 階の `interpolate_area_vjp`（f64 アキュムレータ・最後に 1 回 downcast）を V3 でそのまま使う。固定 tap の mode は f64 集約の `ScatterReduce::Add` に乗る。FMA 契約には影響しない
- 必須ベクトル（3 段すべてで有限かつ一致。外れる場合は型付き拒否で `child` が空になることを固定する）:
  - 大きな upstream `g=3e38`・`g=[3e38, -3e38]`（Bicubic の負の重みを含む）
  - 非有限の g（drop 位置・keep 位置の両方）
  - MaxUnpool の重複 index（last-writer）と NaN・inf の入力
  - Interpolate の `outer==0`（空 batch）
  - Area の不均一な窓（例 5→3）と打ち消し合う upstream
  - Dropout の `p=1.0`（mask がすべて 0）
- 保証範囲は §27.3・§30.3 と同じ書き方にする。Area は構造判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上の微分と、真値が f32 を超える場合（1 階と同じく `inf`）は対象外

### 35.6 互換への影響

**追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる公開型が無く（`Op` は `pub(crate)`）、`AutodiffError` の variant も公開シグネチャも変わらない。以前 `Err` だった入力が `Ok` になる受理範囲の拡大であり、§1.1 の破壊的条件には当たらない。`Op` の payload の追加は要らない。

### 35.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は #3767 の承認後の実装 PR で書く。文案: `**適用記録（イシュー #3793・親 #3726。承認: <#3767 の回答 URL>）**: 構造変換 3 Op を create_graph の対象にした。公開名の追加なし。`
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認後の PR で行う。承認が無いうちは書かない）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 3 の設計記録の欄に §35 を追記）

### 35.8 ベンチと性能への影響

既定経路（`Tape::backward`・forward）は変わらない。`supports_create_graph` は create_graph の入口でしか呼ばれない。増えるのは create_graph 経路の構造ノードと、索引・重み定数（`[outer, sp_out·K]`）のホスト確保だけなので、前後比較は不要と判断する。実装で既定経路に触れた場合は、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 35.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` なし。

### 35.10 族の方式と式（Op ごと）

記号: `x_m` は子テープ上の入力の写し、`g` は子テープ上の upstream。

- **Dropout（V1 + V2）**
  - R: `x_m.dropout_with_mask(mask.clone())`（`crates/autodiff/src/var.rs:4499`。`pub(crate)`）。forward と同じ `dropout_with_fallback`（`grad.rs:3935`。`ops.mul` と drop 位置のゼロ上書き）を通るので写しの値は bit 一致。**`Var::dropout`（`var.rs:4473`）は呼ばない**: マスクを引き直してグローバル RNG を消費してしまうため（`docs/rng-global-contract-design.md` §3.2）。replay は RNG に触れない
  - cgrad（推奨）: `where_cond(mask != 0, g.mul(mask_const), 0)`。keep 位置は 1 階の `vjp_elementwise_mul`（`grad.rs:84`）と同じ IEEE 乗算 1 回なので bit 一致。drop 位置は常に 0 で、g が非有限のとき 1 階（`inf·0 = NaN`）と違う。§21.2 の「記録済みマスクの `where_cond`」・§21.1(3) の `inf*0` 規則・forward のゼロ出力契約に揃う。代替は素の `g.mul(mask_const)`（1 階と完全に bit 一致し NaN も 1 階と同じ）で、35.14 の論点 2 に載せる
  - 1 階の非有限 upstream の扱いは変えない
  - `Dropout2d`・`AlphaDropout` も同じ `Op::Dropout` を記録するので追加作業なしで対象になる（AlphaDropout の定数バイアス加算は `Add`）
- **Interpolate**
  - R: `x_m.interpolate(&size, mode)`（`var.rs:4610`）。payload で足りる
  - Nearest・NearestExact（V1）: `g → contiguous → reshape [outer, sp_out] → zeros[outer, sp_in].scatter_add(1, index, ·) → reshape input_shape`。index は 1 階と同じ `nearest_src_index_map`（`grad.rs:5502`）・`nearest_exact_src_index_map`（`grad.rs:5620`）から作る
  - Linear・Bilinear・Trilinear・Bicubic（V1。K = 2／4／8／16）: `g → reshape [outer, sp_out, 1] → broadcast_to [outer, sp_out, K] → contiguous → reshape [outer, sp_out·K] → mul(weight_const) → zeros.scatter_add(1, index, ·) → reshape`。index と weight は 1 階と同じ `*_src_index_and_weight_map`（forward と共有する座標式）から作り、必要なものは `pub(crate)` にする（本体と数値は変えない）。**重み定数との `Mul` を使ってよい理由**: 1 階 VJP（`interpolate_fixed_tap_scatter_vjp`、`grad.rs:5812`）自身が同じ f32 積 `u·w` を作ってから同じ f64 集約の scatter_add を通るので、§21.1(3) が禁じる「選択の 0/1 マスクを掛ける」形には当たらない（Bicubic の負の重みや 0 の重みでも 1 階と同じ積になる）
  - Area（V3）: 値は 1 階の `interpolate_area_vjp`（`grad.rs:5876`。`pub(crate)` にする）を `push_v3` で登録する。構造は §30 の Adaptive と同じ窓の分類ごとの `gather → 1/s → scatter_add → s/d` で、`pool.rs` の `plan_adaptive2d`（:273）・`window_scatter_structure`（:385）・`check_structure_contract`（:443）を空間 N 次元へ一般化して共用する。§30.3(d) と同じく、divisor の違う分類が混ざる入力で REQ-2 を外れるものや、集約前の中間和が f32 を超えるものは型付きエラーで拒否する。代替（Area だけ fail-closed のまま残す）は 35.14 の論点 3
  - 共通の拒否: `outer == 0` は 1 階と同じくゼロの定数を返す（大きな確保をしない）。`sp_in_numel > i32::MAX` と `outer·sp_out·K` の桁あふれは確保の前に拒否する（1 階 `grad.rs:2887` 付近と同じ順序）
- **MaxUnpool（V1 + V2）**
  - R: `max_unpool_ops` に `pub(crate)` の入口を新設する。引数は `(x_m, index, out_shape)` で、`replay_op` が受け取るノード shape を使う（`pool::replay_max_pool(&mirror, &index, shape)`〈`create_graph/pool.rs:58`〉と同じ形）。index の範囲検査と `scatter_with_fallback(Overwrite)`（`grad.rs:4732`）を通して `Op::MaxUnpool` を積む。payload の変更は要らない。公開入口（`max_unpool1d/2d/3d`）は kernel・stride・padding を要求するので replay には使わない
  - cgrad: `where_cond(last_writer_mask, g_flat.gather(1, index_flat), 0)` を `[N·C, in_plane]` から入力 shape へ戻す。これは `index_cum::scatter_vjp`（`create_graph/index_cum.rs:119`）の Overwrite の `d_src` の枝そのものなので、`ScatterSpec { input_shape: flat_out, src_shape: flat_in, dim: 1, index, reduce: Overwrite }`・`need_input=false` で再利用する。gather はコピーで、選択は 1 階の `elementwise_mul_mask`（`grad.rs:6773`。選択であって乗算ではない）と同じ規則なので bit 一致
  - 重複 index の意味論は 1 階どおり last-writer（PyTorch とは違うが `docs/autodiff-conv-transpose3d-max-unpool-decision.md` で決定済み）。新しい論点にはしない
  - 空（`nc==0`・`in_plane==0`・`out_plane==0`）はゼロの定数

### 35.11 閉包性と族間の依存

- 子テープへ積む Op: `Reshape`・`Contiguous`・`BroadcastTo`・`Mul`・`Where`・`Gather`・`Scatter`（Add）と、forward の写しの `Dropout`・`Interpolate`・`MaxUnpool`。基準時点の `supports_create_graph`（`tape.rs:2526`）で前の 7 つが true であることを確かめた
- 他族への依存は #3083（索引系 `Gather`／`Scatter`。§25）と #3085（`pool.rs` の窓構造。§30）で、どちらもマージ済み
- 孫テープの再生では、子テープ上の写し（`Dropout`・`Interpolate`・`MaxUnpool`）が再生されるので、3 Op 自身が true であることが要る（族の中で閉じる）

### 35.12 fail-closed・拒否テスト・GPU の forward

- §21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない
- 隣接 Op は `Op::Custom`（35.4）
- CUDA／Metal の forward: `Interpolate` は Nearest と Bilinear だけ GPU カーネルを持ち（`crates/backend-cuda/src/ops.rs`・`crates/backend-metal/src/ops.rs`）、ほかの mode は `Unsupported` を受けてホストの参照実装へフォールバックする。`Dropout` は `ops.mul`（GPU）のあとホストでゼロ上書きする。`MaxUnpool` は `scatter_with_fallback(Overwrite)` を通る。本設計は forward も GPU カーネルも変えない。子テープの構造ノードは子テープの backend で評価される。GPU での一致は未実測で、#3856・#3858 が `#[ignore]` テストで確かめる（35.4）

### 35.13 セキュリティ観点・スコープ外・Closes／Refs

- A03: shape・`size`・`mode`・index は forward 側の確保前検証を通ったものだけが届く。そのうえで子テープへ書く前に i32 範囲・確保長の桁あふれ・index 範囲を検査する。新しい確保は `[outer, sp_out·K]` の索引・重み定数と Area の構造判定の f64 一時領域に限る
- A04: 拒否時に子テープを空に保つ fail-closed、網羅 match、未知 `InterpolateMode` を false にする規約を維持する。Dropout の replay がグローバル RNG を消費しないことを契約とテストで固定する（学習の再現性の破れを防ぐ）
- A06: 依存を追加しない。A08: 判定・閾値・tolerance の迂回経路を作らない。秘密情報・ホスト名・個人のパスは書かない
- **スコープ外**: GPU 実機の parity（#3856・#3858）、測り方（#3739）、1 階の Dropout の非有限 upstream の意味論、MaxUnpool の重複 index を PyTorch に寄せること、`InterpolateMode` の新 variant、f64 テープの create_graph（#3722）。新しい issue は承認なしに起票しない
- `Closes #3726`。`Refs #3793 #3767 #3719`

### 35.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 族の採否 | 3 Op を実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2. Dropout の drop 位置で g が非有限のときの cgrad | `where_cond` で 0（§21.2 の記載どおり）／素の `mul` で 1 階と bit 一致（NaN） | `where_cond` | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 3. Interpolate の Area | V3（§30 の窓構造を N 次元へ一般化し、判定外れは拒否）／Area だけ fail-closed のまま残す | V3 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 4. MaxUnpool の replay | `max_unpool_ops` に out_shape を受ける `pub(crate)` 入口を新設して `Op::MaxUnpool` を積む／`Scatter(Overwrite)` の合成で再生する | 新設の入口 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 5. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別方式 | #3739 に従う | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |

### 35.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 36. 決定記録（イシュー #3727・親 #3719。create_graph の C 区分・正規化・再パラメータ 3 Op）

### 36.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えず、`supports_create_graph` もまだ `true` にしない
- **基準**: `origin/main` の `6402d6087`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: §21.2 の C 区分（族を割り当てず fail-closed に固定した 24 Op）のうち、正規化・再パラメータの 3 Op（`Op::LocalResponseNorm`・`Op::WeightNorm`・`Op::SpectralNorm`）。§21.2 の C 表ではこの 3 Op の方式欄が空で、本節が埋める。3 Op は `supports_create_graph`（`crates/autodiff/src/tape.rs:2526`）の網羅 match の false 側（`tape.rs:2667`〜`:2669`）にある
- **根拠**: §21.1（共通方式 V1〜V4・S1〜S3・閉包性）、§21.6（fail-closed 契約）、前例は §27（S1 と `check_structure_stages`）、§33（Sqrt 入力側の保護・2 のべき乗スケール）、§21.2 の `Det`（大きな指数を 1 個の f32 定数にしないチャンク分割）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3794、承認は #3767、実機 parity は #3856（`<cuda-node>`）・#3858（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **推奨**: **実装する（3 Op すべて）**。理由は次の 4 つ
  1. 1 階 VJP がすべてホストの f64 関数で、V3 の値にそのまま使える（`crates/autodiff/src/grad.rs:3536`〈LRN → `local_response_norm_vjp_host`。`crates/tensor-core/src/lrn.rs:200`〉・`:3560`〈WeightNorm → `weight_norm_vjp_host`。`weight_reparam.rs:219`〉・`:3590`〈SpectralNorm → `spectral_norm_vjp_host`。`weight_reparam.rs:422`〉）
  2. 構造に要る Op がすべて既に replayable（36.11）
  3. S1 と総括判定の前例がある（§27.3・§33.12）
  4. `weight_norm`・`spectral_norm` は GAN の判別器や勾配ペナルティ（二階微分が要る典型例）で使われ、LRN は CNN で使われる。拒否されたままだと `hvp`／`jvp`／`jacfwd` が使えない実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 3 Op を実装する | 勾配ペナルティ・正規化層を含む損失の HVP が使える。追跡表の項目 3 が「ある」に近づく | 実装と保守の費用。総括判定の追加 |
| B | 対象外にして fail-closed を恒久契約にする | 費用ゼロ | 上記の損失で高階変換が使えないまま残る |

### 36.1 公開形

該当なし。新しい公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。`Var::{local_response_norm, weight_norm, spectral_norm}` と `SpectralNormState` は #2851 で公開済みで、形は変えない。

`crates/facade/tests/api_surface.rs` には、この 3 Op の create_graph を対象にした否定ガードも保留 doctest ガードも無く、反転するものは無い。`LrnWeightReparamHoldDoctestGuard`（`crates/facade/src/lib.rs:7044`）が固定しているのは `norm_except_dim` や層 struct などの保留名で、create_graph とは無関係なので反転せず残す。実装 PR（#3794）で変える箇所:

- facade の rustdoc にある「対象 Op の正本は §21.2・§22〜§31」（`crates/facade/src/lib.rs` の 6 か所）の範囲に §36 を加える
- `Op` の doc コメント（`tape.rs:1378` 以降の「高階微分非対応」の記述）と、`lrn_ops.rs`・`weight_reparam_ops.rs` 冒頭の「高階微分（create_graph）は対象外」
- `supports_create_graph` の網羅 match で 3 Op を false 側から true 側へ移す。ワイルドカードは足さない
- `docs/autodiff-lrn-weight-reparam-decision.md` の「create_graph 対象外」の記述への追記（実装 PR の作業。本 PR では書き換えない）

### 36.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `backward_create_graph` に CPU だけで通る `weight_norm` の HVP 例を 1 つ足す。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 36.3 エラー型

- 新しい variant は足さない。総括判定で外れた入力、`d_s <= 0` のレーン、ゼロノルムのグループ、`σ` が 0 または非有限、非有限の upstream の拒否は `AutodiffError::Backward(String)` にする
- 検証順: 判定は子テープへ書く前に行う（`validate_ancestors` か cgrad 構築の冒頭）。拒否したら `Tape::backward_create_graph` のロールバックで `child` を空に戻し、再試行できるようにする（§27.3 と同じ）。shape・`dim`・`LrnParams` は forward 側の確保前検証を通ったものだけが届く。本番経路で `unwrap`／`expect` を使わない

### 36.4 テスト計画

候補名は案であり、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_norm_reparam.rs`（仮名）に置く。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|--------------|--------|------|---------------|----------------|----------------|
| 1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致（V3 は CPU で bit 一致も見る） | `norm_reparam_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致（LRN: `size` 奇数・偶数 × β ∈ {0.5, 0.75, 1, 2} × k ∈ {1, 2}。WeightNorm: `dim` None／0／末尾 × v と g の混合二階項。SpectralNorm: `dim` 0／1 × rank 2〜4。5 点中央差分 h=1e-2 は §27.4 の前例どおり。判定式は変えない） | `norm_reparam_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 必須ベクトルが 3 段（1 階・`cg.grad`・`jvp_create_graph` 経由の孫テープ再生）で有限か、拒否されて `child` が空 | `norm_reparam_mandatory_vectors_finite_in_three_stages` | CI | 未実測 | 未実測 | 未実測 |
| SpectralNorm の replay と `hvp` が power iteration を回さず、`SpectralNormState` の `u`・`v` を変えない（training／eval の両方） | `spectral_norm_create_graph_does_not_advance_power_iteration_state` | CI | 未実測 | 未実測 | 未実測 |
| 安全でない入力の拒否・`child` が空・再試行できる | `norm_reparam_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 構造の全経路が有限か拒否（§27.4 と同型の掛け合わせ。受理と拒否の両方が出ることも確かめる） | `norm_reparam_sweep_every_structure_path_is_finite_or_rejected` | CI | 未実測 | 未実測 | 未実測 |
| 隣接 Op（`Op::Custom`）が fail-closed のまま | `norm_reparam_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由（代表は `weight_norm`・`spectral_norm`） | `crates/facade/tests/create_graph_facade.rs` に `*_create_graph_via_facade` を追加 | CI | 未実測 | 未実測 | 未実測 |
| CUDA／Metal の parity（forward がホストへフォールバックすることを含む。36.12） | `create_graph_norm_reparam_cuda_parity`／`create_graph_norm_reparam_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場・名前は #3776・#3777 の雛形が確定するまで仮。測り方は #3739 に従う | `#[ignore]` | 未実測 | 未実測 | 未実測 |

**差し替える既存テスト（#3794 の作業）**: 3 Op が true になると次の 3 件が壊れる。

1. `crates/autodiff/src/tape.rs:5817` の `lrn_weight_norm_spectral_norm_op_meta_properties`: `!supports_create_graph()` の検査を `supports_create_graph()` に直す（checkpoint 対象外と `for_each_input` の検査は残す）
2. `crates/autodiff/tests/create_graph.rs:4674` の `batch_norm_neighbor_local_response_norm_stays_rejected`: 上流の拒否見本を LRN から恒等の `Op::Custom` へ替え、shape `[1,4,2,2]` を保つ。テスト名も直す
3. `crates/autodiff/tests/create_graph_norm.rs:582` の `neighbouring_unsupported_norm_op_stays_fail_closed`: 同じく `Op::Custom` に替える

隣接 Op に `MatrixNorm` を使わない理由: §33 が既に使っており、#3734（B 区分の線形代数）が設計中で true に変わりうる。`Op::Custom` は §21.6 が基準テストに使う恒久的な対象外である。実機の実行は #3856・#3858 が担い、Linux や開発機の代替値で pass にしない。

### 36.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない（作るなら実機の実測値に限り所有者承認）
- 1 階は構造上 bit 同一（§21.1(1)）。3 Op とも V3 なので `cg.grad` の値も CPU で 1 階と bit 同一。CUDA／Metal も 1 階 VJP がホストで同じ関数を通るが、主張は REQ-2 の範囲までにする（実機は未実測）
- f64 長軸縮約の契約（`coding-rust.md`）は V3 の値側で守る。LRN の二乗和は先に f64 へ上げてから二乗し、WeightNorm・SpectralNorm の内積は要素積を f32 で確定してから f64 へ上げる。構造側の f32 合成は値を決めない。FMA 契約には触れない
- 必須ベクトル（3 段すべてで有限かつ一致。外れる場合は総括判定で拒否され `child` が空になることを固定する）:
  - LRN: `x=1e20`（f32 の二乗が overflow する）、`k=0` かつ窓内が全ゼロ（`d=0`）、`α<0` で `d<0`（β が非整数なら 1 階は NaN）、小さな `x=[1e-30, …]`、`g=3e38`・`g=[3e38, -3e38]`、偶数 `size` の非対称窓
  - WeightNorm: ゼロノルムのグループ（1 階は `0·inf=NaN`）、`dim=None`、`v=1e20`、小スケールの `v`、大きな `g`・upstream
  - SpectralNorm: `σ=0`（1 階は NaN／inf を伝播）、極小の `σ`、`W=1e20`、`eps` で clamp された `u`・`v`、training と eval の両方
- 保証範囲は §27.3 と同じ書き方にする。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上の微分と、真値が f32 を超える場合（1 階と同じく `inf`）は対象外

### 36.6 互換への影響

**追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる公開型が無く（`Op` は `pub(crate)`）、`AutodiffError` の variant も公開シグネチャも変わらない。以前 `Err` だった入力が `Ok` になる受理範囲の拡大であり、§1.1 の破壊的条件には当たらない。payload（`params`・`dim`・`u`/`v` スナップショット）は再生に必要な値を既に持っており、追加は要らない。`SpectralNormState` の公開形も変えない。

### 36.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は #3767 の承認後の実装 PR で書く。文案: `**適用記録（イシュー #3794・親 #3727。承認: <#3767 の回答 URL>）**: 正規化・再パラメータ 3 Op を create_graph の対象にした。公開名の追加なし。`
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認後の PR で行う。承認が無いうちは書かない）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 3 の設計記録の欄に §36 を追記）

### 36.8 ベンチと性能への影響

既定経路（`Tape::backward`・forward）は変わらない。`supports_create_graph` は create_graph の入口でしか呼ばれない。増えるのは create_graph 経路の構造ノード（LRN は窓幅に比例して O(size) 個の Pad／Narrow／Add、ほかは十数ノード）と総括判定のホスト走査 O(numel) だけである。既定経路に触れないので前後比較は不要と判断する。実装で既定経路に触れた場合は、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 36.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` なし。

### 36.10 族の方式と式（Op ごと）

記号は §33.10 に揃える。`x_m` は子テープ上の入力の写し、`g` は子テープ上の upstream、`g_b` は `g` を縮約軸へ broadcast したもの。V3 の値は 1 階のホスト関数を `pub(crate)` にして使う（本体・数値は変えない）。結合は `push_v3`（`crates/autodiff/src/create_graph.rs:986`）。

- **LocalResponseNorm（V3 + S1 + 総括判定）**
  - 1 階の式（`lrn.rs:14-31`）: `dx_m = g_m·d_m^{−β} − (2αβ/size)·x_m·Σ_{c∈W'(m)} g_c·x_c·d_c^{−β−1}`、`d_c = k + (α/size)·Σ_{W(c)} x²`。窓は前方 `W(c) = [c−⌊size/2⌋, c+⌊(size−1)/2⌋]`、第 2 項は反転窓 `W'(m) = [m−⌊(size−1)/2⌋, m+⌊size/2⌋]` で、偶数 `size` では非対称になるため別々に作る
  - **R**: `Var::local_response_norm(x_m, size, alpha, beta, k)`。`LrnParams` のアクセサから値を取る。forward は子テープ上でもホストの共有カーネルへ落ちるので値は同じ
  - **構造**: `[N, C, *S]` を `[N, C, inner]` へ Reshape し、レーンを `(n, inner)` 列（チャネル方向）とする。レーンごとの 2 のべき乗スケール `s` をホスト定数で決め、`x_s = x_m/s`、`d_s = k/s² + (α/size)·Σ x_s²`（`d = s²·d_s`）とする。窓和は、チャネル軸を `Pad`（値 0）してから `Narrow` でずらして `Add` で作る。ずらしのオフセット範囲は、窓（前方窓 `W` と反転窓 `W'` それぞれ）のオフセット範囲を `[−(C−1), C−1]` と交差させたもので、空になる寄与だけを除く（`size` を `C` で打ち切らない。例: `C=3`・`size=5` では `−2..+2` の 5 オフセットすべてが非ゼロ寄与を持ち、`lrn.rs` の境界切り詰めと一致する）。`size<=C` の通常ケースに加え `size>C` も 36.12 の確認対象に含める。この窓和を使うと `dx = s^{−2β} · [ g⊙d_s^{−β} − (2αβ/size)·x_s ⊙ Σ_{W'} g·x_s·d_s^{−β−1} ]` となり、スケール `s^{−2β}` は最後に 1 回掛ければよい。冪は `PowScalar(−β)`・`PowScalar(−β−1)`。0/1 定数の行列を掛ける方式は §21.1(3) の `inf*0` 規則に触れるので採らず、累積和の差分も非負の和の桁落ちになるので採らない（`lrn.rs` が直接加算を選んだ理由と同じ）
  - **`s` の規則**: §21.1(5) の eps 規則を写し、`s = pow2ceil(max(max|x|, √(|k|·size/|α|)))`。指数は [−126, 127] にクランプし、全ゼロのレーンは `s=1`。`α=0` は `y = x·k^{−β}` に縮退し構造は `x` の線形（V1）で足りるので別分岐にする
  - **定数の指数**: `s^{−2β}` は β が非整数だと 1 個の f32 定数では範囲を外れうる。§21.2 の `Det` と同じく 1 個の f32 定数にせず、±2^100 以下の 2 のべき乗チャンクに分けて順に `Mul` する。2 のべき乗にならない端数は 1 個の定数にする
  - **拒否**: `d_s <= 0` のレーン（`k<=0` で窓が全ゼロ、または `α<0`）は拒否する。`LrnParams::new` は `size==0` と非有限の α/β/k だけを拒否し（`lrn.rs:55-75`）、`k<=0` と負の α は受理して結果へ伝播する。1 階は NaN／inf を伝播するが、構造の `PowScalar` の微分係数が `0×inf` を生むため。代替（V2 でマスクして 1 階の値を写す）は 36.14
  - 値は `local_response_norm_vjp_host`
- **WeightNorm（V3 + S1。2 入力）**
  - 1 階の式（`weight_reparam.rs:15-34`）: `dot = Σ up·v`、`dg = dot/n`、`dv = (g/n)·up − (g·dot/n³)·v`（`n` はグループのノルム）
  - **R**: `Var::weight_norm(v_m, g_m, dim)`
  - **構造**: `dim` を先頭へ `Permute` し `[groups, rest]` へ `Reshape` する（`dim=None` は `[1, numel]`）。グループごとの 2 のべき乗スケール `s` で `v_s = v_m/s`、`n_s = Sqrt(Sum(v_s²))`、単位ベクトル `v̂ = v_s/n_s` を作る。`dg = Σ(up⊙v̂)`、`dv = (g_b/(s·n_s))⊙(up − dg_b⊙v̂)`。`v̂` はスケール不変で各要素の絶対値は 1 以下、`1/s` は 2 のべき乗なので厳密に表せる
  - `build_cgrads` は `v` と `g` の**両方**へ寄与を返す（§21.3 #3082 の「入力を定数化しない」と同じ）。`g` から `v` への混合二階項を保つため、`g_m` は子テープ上の Var のまま使う
  - **ゼロノルム**: §33.10 の VectorNorm L2 と同じく、`Sqrt` に入る二乗和を先に `where_cond(mask, 1, …)` で正の定数へ置き換え（`Sqrt` の微分係数 `0.5/y` が `y=0` で `0×inf=NaN` になるのを防ぐ）、そのあとで出力側を処理する。推奨はゼロノルムのグループを拒否すること（1 階の forward 自体が NaN）。代替（V2 で 1 階の NaN／inf を写す）は 36.14
  - 値は `weight_norm_vjp_host` の `(dv, dg)` を、それぞれ `push_v3` で入れる
- **SpectralNorm（V3 + S1。power iteration は定数）**
  - 1 階の式: `σ = uᵀ W_mat v`、`dW = up/σ − (s/σ²)·u vᵀ`、`s = Σ up·W`。`u`・`v` は forward 時点の**非追跡スナップショット**（`tape.rs:1378` 以降の payload `{weight, u, v, dim}`、`grad.rs:3590`）で、1 階 VJP は両者を定数として扱う
  - **冪乗法の扱い（イシューの論点）**: **定数として扱う**。1 階 VJP が既に `u`・`v` を detach したスナップショットとして扱っており、PyTorch も `_power_method` を no_grad で回し buffer を clone する。反復を微分すると 1 階と別の関数を微分することになり、「1 階 bit 同一」の契約と PyTorch の二階微分の意味論の両方を壊す。真の最大特異値の微分（SVD の微分）にする案も同じ理由で採らない
  - **R**: 公開の `spectral_norm(&mut state, training)`（`crates/autodiff/src/weight_reparam_ops.rs:296`）は使わない。training のときは power iteration を回して状態を書き戻すため、孫テープの再生で状態が進んでしまう。`pub(crate)` の再生用入口（例 `spectral_norm_from_snapshot(weight, u: &Tensor, v: &Tensor, dim)`）を新設する。この入口は layout の検査、`spectral_norm_forward`（またはホストの forward）、同じスナップショットで `Op::SpectralNorm` を積むことだけを行う。**replay は power iteration を回さず、どの `SpectralNormState` にも触れない**ことを必須要件とする。代替は `W_m/σ_m` を `Mul`（ホスト定数 `uvᵀ`）・`Sum`・`Div` で合成する案（Op 自身を積まない）で、36.14 に載せる
  - **構造**: `uvᵀ` を W の shape へ並べたホスト定数 `P` を用意する（`dim` を先頭にした `W_mat` の並びを逆 permute する）。2 のべき乗スケール `s ≥ max|W|` で `W_s = W_m/s`、`σ_s = Sum(W_s⊙P)`、`Ŵ = W_s/σ_s` とする。cgrad は `(1/(s·σ_s))⊙(up − Sum(up⊙Ŵ)·P)`。`u`・`v` が正規化済みなら `P` の各要素の絶対値は 1 以下
  - **拒否**: `σ_s` が 0 または非有限（1 階は伝播する）
  - 値は `spectral_norm_vjp_host`

### 36.11 閉包性と族間の依存

- 子テープへ積む Op: `Reshape`・`Permute`・`Contiguous`・`Pad`・`Narrow`・`BroadcastTo`・`Sum`・`Mul`・`Add`・`Where`・`ScalarBinary`（Sub・Div）・`ScalarUnary`（Sqrt・PowScalar・Neg・Abs）。基準時点で `supports_create_graph`（`tape.rs:2526`）と `scalar_unary_replayable`（`create_graph.rs:145`）で true になっていることを確かめた。`ScalarBinary` は実装前に origin/main で再確認する
- 他族への依存は #3084 の `Pad`（§29。マージ済み）だけ。3 Op はどれも構造に自分自身を積まない（SpectralNorm の R 用入口は Op 自身を積むが、族の中で閉じる）
- 孫テープの再生では子テープ上にある 3 Op の forward の写しが再生されるので、3 Op 自身が true であることが要る。3 Op は互いに依存しないので、#3794 の中でどの順に実装してもよい

### 36.12 fail-closed・総括的な適用判定・拒否テスト

- **総括判定**: `check_structure_stages`（`crates/autodiff/src/create_graph_norm.rs:338`）と同型の判定を族全体に置く。構造の forward の各段、二階の逆伝播の「cotangent × 微分係数」（`PowScalar` の `−β·d_s^{−β−1}`、`Div` の `−(a/b)/b`、`Sqrt` の `0.5/y`）、境界の cotangent の上界をホストが f64 で求め、`2^125` 以上か非有限になる段があれば拒否する。閾値と seed の絶対値 1 以下という前提は §27.3 と同じ。個別の条件を足していく方式は、§27.3 でレビューが収束しなかった経緯から採らない
- **入口での拒否**: 非有限の upstream は §27.3 と同じく拒否する。非有限の `x`／`v`／`g`／`W` は §33.14 の論点 3 と同じ規則（NaN は伝播し ±inf は拒否）に合わせる。LRN の `d_s<=0`、ゼロノルム、`σ=0` は 36.10 のとおり拒否する。いずれも 36.14 で問う
- **CUDA／Metal の forward**: 3 Op とも `BackendOps::{lrn_forward, weight_norm_forward, spectral_norm_forward}`（`crates/tensor-core/src/backend_ops.rs:2669`〜`:2708`）の既定は `Unsupported` で、override しているのは `backend-cpu` だけである。CUDA／Metal／ROCm にデバイスカーネルは無く、forward も 1 階 VJP もホストの共有カーネルで計算する。create_graph の構造ノードも既存のホスト再生経路で評価し、GPU カーネルを新設しない。#3856・#3858 が測るのはデバイスからホストへの実体化を含む経路の parity であり、カーネル間の parity ではない。値は未実測
- **LRN の `size>C` ケース**: `C=3`・`size=5`（偶数 `size` では非対称窓も）で、前方窓・反転窓の窓和と二階微分が `lrn.rs` の境界切り詰めと一致することを、実装時の数値テストに含める（打ち切り方式との差が出る形状）
- §21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない

### 36.13 セキュリティ観点・スコープ外・Closes／Refs

- A03: shape・`dim`・`LrnParams` は forward 側の確保前検証を通ったものだけが届く。総括判定はホスト走査で、新しい確保は O(numel) の f64 一時領域と、`P`（W と同じ shape）に限る。LRN のずらし回数は、前方窓・反転窓それぞれのオフセット範囲を `[−(C−1), C−1]` と交差させた個数（最大 `2C−1` 回）に抑える。`size` が `C` より大きくても、窓は境界で切り詰められるだけで寄与は消えないため、`min(size, C)` のような打ち切りはしない
- A04: 拒否時に子テープを空に保ち、fail-closed を維持する
- A06: 依存を追加しない。A08: SpectralNorm の状態が create_graph で変わらないことをテストで固定する（36.4）。秘密情報・ホスト名・個人のパスは書かない
- **スコープ外**: GPU 実機の parity（#3856・#3858）、測り方（#3739）、f64 テープの create_graph、S2 の実装（拒否範囲を狭めるかは 36.14）、`Sequential::add_weight_norm`／`add_spectral_norm`・`norm_except_dim` の公開。新しい issue は承認なしに起票しない
- `Closes #3727`。`Refs #3794 #3767 #3719`

### 36.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 族の採否 | 3 Op を実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2. SpectralNorm の power iteration | 定数として扱う（1 階・PyTorch と同じ）／反復を微分する／SVD の微分 | 定数 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 3. SpectralNorm の R | `pub(crate)` のスナップショット再生入口／`Mul`・`Sum`・`Div` の合成で Op を積まない | スナップショット再生入口 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 4. LRN の `d_s<=0`・WeightNorm のゼロノルム・`σ=0` | 型付きエラーで拒否／V2 で 1 階の NaN／inf を写す | 拒否 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 5. 非有限な入力 | §33.14 の論点 3 と同じ規則（NaN は伝播し ±inf は拒否）／全部拒否 | §33 と同じ規則 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 6. 総括判定で外れる入力 | 型付きエラーで拒否（§27.2 と同じ）／S2 を作って受理 | 型付きエラーで拒否 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 7. LRN の窓和の構造 | `Pad` + ずらした `Narrow` + `Add`／0/1 の帯行列との MatMul／Cumsum の差分 | `Pad` + `Narrow` | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 8. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別方式 | #3739 に従う | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |

### 36.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`・`docs/autodiff-lrn-weight-reparam-decision.md`。

## 37. 設計記録（イシュー #3728・親 #3719。create_graph の C 区分・RNN セル 4 Op）

### 37.0 位置づけ・承認根拠・境界・推奨

- 状態: **設計記録のみ**。承認は #3767 の回答待ちで、本節は承認を代行しない。コード・公開面・tolerance・baseline は変えない。基準 sha は `b0a48b25d`。
- 対象 4 Op: `RnnCell`・`LstmCell`・`LstmHidden`・`GruCell`。いずれも `crates/autodiff/src/tape.rs` の `supports_create_graph`（:2526。RNN の行は :2634〜2637）で `false` の腕にあり、`backward_create_graph` は型付きエラーで拒否する（fail-closed）。
- 根拠: §20（D-A）、§21.1、§21.2 の C 区分表、§21.6、ルート #3711 の方針。これらは設計方針の根拠であって承認ではない。
- 推奨: **A. 実装する（4 Op すべて）**。

| 案 | 内容 | 評価 |
|---|---|---|
| A（推奨） | 4 Op を `Var::rnn_cell`／`lstm_cell`／`gru_cell` への自己再生で子テープに写し、cgrad を primitive の合成で書く | payload の追加が不要。既定経路は不変 |
| B | 対象外にし、fail-closed を恒久契約にする | RNN を含むモデルの `hvp`・`jvp`・`jacfwd` が拒否され続ける |
| C | モジュールに非 fused モードを足し、利用者に primitive 経路を渡す | 公開面の追加になるため別承認。推奨しない |

- §21.2 は RNN セルを「恒久寄り。利用者が replayable な primitive で手組みすれば create_graph は通る」とする。fused Op は性能のためにあり、その言い分には理がある。ただし次の事実が反対側にある。
  - facade は `GateParams` を再エクスポートしていない（`fandhe_ai_autodiff` の `lib.rs:430` にだけある）ので、facade 利用者は `Var::rnn_cell` 等を直接組めない。
  - facade の RNN 系公開 API（`Tape::rnn_forward_seq`／`lstm_forward_seq`／`gru_forward_seq`、stacked 系、packed 系。`crates/facade/src/lib.rs:1779〜1864`）はどれも fused Op を積む。
  - よって facade 利用者には手組みの経路が事実上無く、RNN を含むモデルの二階微分が拒否される実害が残る。
- A を推す理由:
  - 1 階 VJP が「pointwise 因子 × アフィン（GEMM）」で、どちらも対象の Op で書ける。
  - payload の追加が要らない。
  - 他の C 区分の族に依存しない。
  - 既定経路（1 階 `backward`）は変わらない。
- 境界: 統計縮約（#3725）・選択縮約（#3724）・構造変換（#3726）・正規化（#3727）は扱わない。実装は #3795（`RnnCell`・`GruCell`）と #3796（`LstmCell`・`LstmHidden`）に分ける。
- 前提となるコードの事実（基準 sha の値。実装 PR の前に引き直す）:
  - payload は、`RnnCell` が NodeId だけ、`LstmCell` が `gates_ifg [B,3H]`、`LstmHidden { cell, gate_o [B,H] }`、`GruCell` が `gates_rzn [B,3H]` と `q [B,H]`。いずれも追跡しない Tensor（`tape.rs:771〜830`）。
  - push 順序の契約: `Var::lstm_cell` は `LstmCell` → `LstmHidden` をこの順で続けて push し `(h_t, c_t)` を返す（`var.rs:6528`・:6625・:6638）。1 階 VJP の `LstmHidden` 腕は `nodes[cell].op` が `LstmCell` でなければ型付きエラーにする（`grad.rs:2085〜2118`）。
  - `for_each_input` では `LstmHidden` の入力は `cell` だけ（`tape.rs:2452`）。VJP は o ゲート経由で x・h_prev・w_ih・w_hh・b にも寄与する。
  - `is_checkpoint_eligible` にも 4 Op が並ぶ（`tape.rs:1854`・:1954〜1957）。本件では変えない。

### 37.1 公開形

- 該当なし。新しい公開名は無い。変わるのは受理する Op の範囲だけ。
- `api_surface.rs` に RNN の create_graph を拒否する否定ガードや保留 doctest ガードは無い（nn::rnn の公開面ガードは層の公開範囲を見るもので無関係）。正ガードの代わりは 37.4 の facade 挙動テスト `*_create_graph_via_facade` とする。
- 実装 PR で変える箇所: `supports_create_graph` で 4 Op を `true` 側へ移す（ワイルドカードは足さない）、`Op` の doc コメント、facade の rustdoc（`lib.rs:910` 付近ほか）が指す「§21.2・§22〜§31」の範囲に本節を加える。

### 37.2 rustdoc と doctest

- 必須の doctest は無い。任意で、facade の `backward_create_graph` に `Tape::rnn_forward_seq` を含む CPU だけで通る HVP 例を 1 つ足す。GPU の例は `no_run`／`#[ignore]`。
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` と `child.is_empty()` で確かめる。

### 37.3 エラー型

- 新しい variant は足さず `AutodiffError::Backward(String)` を使う。拒否するのは次の場合。
  - `validate_ancestors` で、親の `LstmHidden.cell` が `LstmCell` を指していない（子テープに書く前に判定する）。
  - 再生直後に、子テープ側の対応ノード（37.10）が `LstmHidden { cell: 写しの c の id }` になっていない（push 順序契約の違反。`rollback_to` で `child` を空に戻す。`create_graph.rs:366〜373`）。
  - shape 不整合。
- 本番経路で `unwrap`／`expect` は使わない。

### 37.4 テスト計画

CI の行は新設 `crates/autodiff/tests/create_graph_rnn_cell.rs` に置く。テスト名は案で、実装 PR で確定する。

| 受け入れ基準 | テスト（案） | 区分 |
|---|---|---|
| 1 階 `first_order()` が素の `backward` と bit 同一。`cg.grad` が REQ-2 で一致（4 Op × bias None／Some × B=1・H=1 と B=3・D=4・H=5） | `rnn_cells_first_order_bit_identical_and_cgrad_req2` | CI |
| ヘッシアンと有限差分の一致。x・h_prev・c_prev・w_ih・w_hh・b のそれぞれと混合二階（weight × input）。損失は `sum(h²)`・`sum(h⊙c)` など非線形を合成。5 点中央差分 h=1e-2（§27.4 の前例）。判定式は変えない | `rnn_cells_hessian_matches_finite_difference` | CI |
| BPTT T=3 で重みを共有し fan-in がある場合（`nn::Rnn/Lstm/Gru` の forward_seq 経由）。LSTM は h だけ使う／c だけ使う（`LstmHidden` が祖先に無い）／両方使う、の 3 通り | `rnn_cells_bptt_fan_in_and_lstm_output_subsets` | CI |
| 3 段（1 階・`cg.grad`・`jvp_create_graph` 経由の孫テープ再生）で、有限か 1 階と同じ非有限か。飽和ゲート（pre=±1e4・±1e30）、`g=3e38`、大きな `c_prev`・`q` | `rnn_cells_mandatory_vectors_three_stages` | CI |
| 掃引: 1 階が有限なら cgrad・二階も有限 | `rnn_cells_sweep_first_order_finite_implies_cgrad_finite` | CI |
| push 順序契約の違反が型付きエラーになり `child` が空のまま残る | `create_graph.rs` 内の単体テスト（`Op` が `pub(crate)` のため） | CI |
| 4 Op が `true`、隣接の `CtcLoss` が `false` | `rnn_cell_family_supports_create_graph`（`tape.rs` 単体） | CI |
| 隣接する fail-closed: `Op::Custom` と組み合わせると拒否され `child` が空（§32・§34 の方針） | `rnn_cells_neighbouring_unsupported_op_stays_fail_closed` | CI |
| facade 経由 | `create_graph_facade.rs` に `rnn_`／`lstm_`／`gru_create_graph_via_facade` を `check_create_graph_family`（:552）で追加（`Tape::*_forward_seq` 経由） | CI |
| 実機 parity | `gpu_extended_ops_match_cpu`（:826）のケース表へ rnn／lstm／gru を追加（`create_graph_extended_ops_{cuda,metal}_matches_cpu`）。#3776・#3777 の雛形ができたら登録表へ移す。ROCm は雛形が無く `<rocm-node>` は未実測 | `#[ignore]` |

- 既存テストの差し替え: **無し**。RNN セルを「拒否される Op」の見本にしている既存テストは無い（`create_graph*.rs`・`double_vjp_feasibility.rs`・`functional_ops*.rs`・`jacobian_hessian_parity.rs`・`functional_ops_jvp_tests.rs`・`nn_rnn.rs`・facade の `create_graph_facade.rs` を grep して 0 件）。§34.13 のような差し替えは要らない。
- 実機の結果はすべて **未実測**。実行は #3856（`<cuda-node>`）と #3858（`<metal-node>`）が担う。開発機の代替値で pass にしない。

### 37.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値・FMA 契約は変えない。新しい baseline は作らない。
- 1 階は構造上 bit 同一（§21.1(1)）。写しの値も、forward と同じ公開 `Var` メソッド・同じカーネルを通るので 1 階と bit 同一になる。
- `cg.grad` は REQ-2 で一致させる。pointwise 因子を子テープの primitive 合成で作り直すので、fused カーネル・FMA（GRU の forward は `mul_add`。`eval.rs:5405〜5590`）・Metal fast-math とは演算順が違う。
- bias の項は V3（`reduce_bias_grad_var`。`create_graph.rs:2475`）。保証は「同じ入力に対する bias 縮約は 1 階と同じ f64 契約を保つ」ことに限る。bias 勾配全体の値は上流の `g` を含め他の `cg.grad` と同じく REQ-2 統一複合判定の範囲の一致を主張し、1 階との bit 一致は主張しない。
- 保証範囲: seed の絶対値が 1 以下で、1 階が有限な入力に限る。真値が f32 を超える場合（1 階と同じく `inf`）と三階以上は対象外。

### 37.6 互換への影響

- **追加のみ**。`api-compat-0.14.0-decision.md` §1.2 項目 3（`Err` が `Ok` になる受理範囲の拡大）にあたり、§8 の手順に当てはめても破壊的変更は生じない。`Op` は `pub(crate)` で、payload は追加しない。

### 37.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）。
- [ ] `compat-api-scope.md` の適用記録（承認後の実装 PR で行う）
- [x] `docs/README.md` の索引
- [x] `docs/compat-matrix-ari-tracker.md` 行 3 の「設計記録」セル

### 37.8 ベンチと性能への影響

- 既定経路（forward・`Tape::backward`）は変わらない。増えるのは create_graph 経路だけ。
  - LSTM／GRU は cgrad の中でゲートを作り直すため、セル 1 つあたり GEMM が 2 本と pointwise 数ノード増える。
  - `RnnCell` は写しの出力 `h_m` で済むので GEMM は増えない。
- 既定経路に触れないので前後比較は不要。触れた場合は 5 回計測の中央値で比べ、判定規則を計測前に固定する。

### 37.9 依存

- 追加しない。許容 12 区分と禁止リストに照らして新規なし。新しい `unsafe` も無い。

### 37.10 方式と式

共通事項:

- 再生 R は公開メソッド `Var::rnn_cell`／`lstm_cell`／`gru_cell` への自己再生にする（§21.1(2)）。cgrad は V1（primitive の合成）で書き、bias だけ V3 にする。
- 記号: `x_m`・`h_m`・`c_prev_m`・`W_m` は写し、`g` は upstream。
- 子テープの GEMM は親ノードの `fp32_strict` を引き継ぎ、`transpose` ＋ `matmul_fp32_strict` を使う（§14a、`matmul_vjp` と同じオペランド順）。
- `dW` の部分幅ブロックは `Pad`（§29）かゼロ定数との `Concat` で列位置へ戻す（1 階の `embed_columns_*` の写し）。`db` は `reduce_bias_grad_var`（V3）を通したあと同じ方法で戻す。
- **payload のゲートは cgrad で定数として使えない**。`gates_ifg`・`gate_o`・`gates_rzn`・`q` は x・h_prev・W の関数で、定数扱いにすると二階が落ちる。そこで子テープ上で `pre = x_m·W_ih_m (+b_ih) + h_m·W_hh_m (+b_hh)` → `narrow` → `sigmoid`／`tanh` と作り直す。
- **GRU は共通手順の例外（reset-after）**。`pre_i = x·W_ih (+b_ih)` と `pre_h = h_prev·W_hh (+b_hh)` を分離したまま作り、`r = sigmoid(pre_i_r + pre_h_r)`、`z = sigmoid(pre_i_z + pre_h_z)`、`q = pre_h_n`、`n = tanh(r⊙q + pre_i_n)` と再構築する（`eval.rs::gru_pointwise` と同じ。`n = tanh(pre_i_n + pre_h_n)` ではなく `r` の乗算が入る）。

| Op | 方式 | cgrad の式 |
|---|---|---|
| `RnnCell` | V1＋bias V3 | `d_pre = g ⊙ (1 − h_m²)`（`h_m` は写しの出力。`Op::Tanh` の腕と同じ形）。`dx = d_pre·W_ihᵀ`、`dW_ih = x_mᵀ·d_pre`。h 側も同形 |
| `LstmCell` | V1＋bias V3 | `g` は fan-in 合算後の `dc`（同じ step の `LstmHidden` 腕の寄与と、次 step の `dc_prev`）。`eval.rs:5429` 付近と同じ式: `d_pre_i = dc⊙g⊙i⊙(1−i)`、`d_pre_f = dc⊙c_prev_m⊙f⊙(1−f)`、`d_pre_g = dc⊙i⊙(1−g²)`、`dc_prev = dc⊙f`。`i,f,g` は作り直したゲート。積は 1 階と同じく左から順に掛け、非有限になるかを 1 階と揃える。列ブロック i,f,g を `Concat` して `[B,3H]` を作り、`W[:, :3H]` を `narrow` |
| `LstmHidden` | V1＋bias V3 | `d_pre_o = dh⊙tanh(c_m)⊙o⊙(1−o)`、`dc = dh⊙o⊙(1−tanh(c_m)²)`。`o` は作り直したゲート、`c_m` は写しの c。x・h_prev・W・b への寄与は親の `nodes[cell].op` から NodeId を読み列ブロック `[3H, 4H)` に置く。`(cell, dc)` も `accumulate` する |
| `GruCell` | V1＋bias V3 | 式は `eval.rs:5525` 付近と同じ。`q` は `h_m·W_hh_m (+b_hh)` の n ブロックから作り直す。`d_pre_i` と `d_pre_h`（n ブロックだけ `⊙r`）を別々の affine に流す。`h_prev` への 2 系統（直接の `dh⊙z` と affine 経由）は `accumulate` で合算する |

**`LstmCell`／`LstmHidden` の 2 ノード再生（#3796 の核）**

- §21.2 が QR／SVD を多出力 payload で fail-closed にしたのとは事情が違う。`h_t` は `cell` を NodeId の入力として持ち、`c_t` は祖先として先に写される。
- 案 (a)（推奨）: `LstmCell` の再生で `Var::lstm_cell` を呼び `mirror[cell] = c_m` とする。`LstmHidden { cell }` の再生では push 順序契約を使い、子テープの `c_m.id + 1` のノードを `Var::from_raw` で取り、`Op::LstmHidden { cell: c_m.id }` であることを検査して違えば fail-closed にする。`build_mirror`（`create_graph.rs:588`）のシグネチャを変えず、状態も持たない。
- 案 (b): `build_mirror` に側表（親の cell id → `h_m`）を持たせる。
- h を使わない場合、子テープに孤立した `LstmHidden` が残るがどこからも到達しないので無害。

### 37.11 閉包性と族間の依存

- 子テープへ積む Op は、構造側が `MatMul`（rank 2・strict）・`Transpose`・`Add`・`Mul`・`ScalarBinary`（Sub）・`Sigmoid`・`Tanh`・`Narrow`・`Concat`・`Pad`・`Reshape`・`BroadcastTo`・`Sum`（V3 のタグ）・定数 `Leaf`、写しの forward として積む 4 Op 自身。構造側はいずれも `supports_create_graph == true` であることを確かめた（`Pad`・`ScalarBinary` は実装前に origin/main でもう一度確かめる）。
- 他の C 区分の族には依存しない。孫テープでは 4 Op 自身が再生されるので、#3795 は `RnnCell` と `GruCell` を、#3796 は `LstmCell` と `LstmHidden` を同じ PR の中で `true` にする。LSTM の 2 Op は必ず一緒に反転する。
- §21.4 の依存順には「#3795・#3796 は互いに独立、他の C 区分とも独立」の 1 行を足す扱いとする（§21.4 の本文は書き換えない）。

### 37.12 fail-closed・総括的な判定

- 構造は 1 階と同じ f32 の積を同じ順で並べるだけで、スケール変換も f64 縮約も入らない。このため既定では §27.3 型の総括判定を置かない。
- 掃引テストで「1 階が有限なら cgrad・二階も有限」を固定する。違反する入力が見つかったら、実装 PR で型付きの拒否を足し、本節に逸脱として追記する（37.14 の論点 5）。
- **逸脱（PR #3952 の codex 指摘で追加）**: RNN・GRU は掃引で違反入力が見つかったため、型付きの拒否を足した。(1) GRU の `r·q + pre_i_n` は forward が FMA、再構築が分離丸めで、相殺入力で `n` が REQ-2 の許容を超えてずれる場合に `Err`。(2) 上流 `g` × オペランド（x・h_prev・W・bias・GRU の `q`）の上界が `STAGE_BOUND_GUARD`（2^125）以上なら、真の二階が 0 でも `0 × inf = NaN` になりうるため `Err`（RNN・GRU 共通）。(3) GRU の `n` は FMA と分離丸めの差が許容内でも `1 − n²` と上流勾配で増幅され勾配が REQ-2 を外れうる（`n` が 1 と 0.99999976 になる例。w_ih の n 列の勾配が素の backward 0・cgrad 約 0.002384）。このため再構築した `n` のうち丸めが割れた要素を、値 `n_fwd`・傾き `1 − n_fwd²` の一次式 `n_fwd + (a − a₀)(1 − n_fwd²)`（`a₀` は tanh 引数の値の定数写し）へ置き換え、値と微分因子の両方を forward と一致させる。値だけ定数補正すると Tanh の逆伝播が補正前の出力を使い、reset 列への混合二階が約 -93752 ずれたため（PR #3952 codex P1 再指摘）。割れない要素は `tanh` のまま。割れた要素は 3 階以上の曲率を落とす（二階までは forward と整合）。割れる要素に非有限の tanh 引数が混在する入力は `Err`。tolerance は変えない。
- `is_checkpoint_eligible` は触らない。§21.6 の判定順・網羅 match・未知 variant を `false` に倒す規約は弱めない。

### 37.13 GPU の forward 経路と Phase 10

- forward と 1 階の pointwise は CPU・CUDA・Metal・ROCm のすべてでデバイスカーネルが走り、ホストへのフォールバックは無い（`backend-cpu/src/ops.rs:3032〜3148`、`backend-cuda/src/ops.rs:7614〜7799`、`backend-metal/src/ops.rs:5927〜6082`、`backend-rocm/src/ops.rs:833〜872`）。`gemm_bias_act` は常に FP32 厳密。
- 子テープの構造 Op（GEMM・pointwise）もデバイスで走る。V3 の bias は f64 のホスト縮約。
- Metal の fast-math では、pointwise の作り直しとカーネルの値が ulp 単位でずれる。これは REQ-2 で受け、bit 一致は主張しない。
- 実機の結果はすべて **未実測**。#3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。ROCm は雛形が無く `<rocm-node>` は未実測のまま記録する。

### 37.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 族の採否 | 4 Op を実装する／対象外にする（B）／非 fused モードの公開（C。別承認） | 実装する | 実装へ進めず fail-closed を維持 |
| 2. 写し R の方式 | `Var::*_cell` の自己再生／primitive 合成＋値を V3 で親の記録値に置き換え（子テープに 4 Op が載らないが §21.1(2) から外れ、置き換えなければずれが T step で累積する） | 自己再生 | 同上 |
| 3. `LstmHidden` の対応づけ | push 順序契約（`c_m.id+1` を検査）／側表 | push 順序契約 | 同上 |
| 4. pointwise 因子の値 | V1（REQ-2）／V3（`push_v3` で 1 階カーネル値に bit 一致） | V1（GEMM の経路でも bit 一致は保証されないため） | 同上 |
| 5. 総括判定 | 置かない（掃引で固定し違反時に拒否を足す）／§27.3 型を置く | 置かない | 同上 |
| 6. GPU parity の判定方式 | #3739 に従う（tolerance は変えない）／別方式 | #3739 | 同上 |

### 37.15 その他

- セキュリティ観点: 外部入力は forward 側の確保前検証（rank・`D,H>0`・`checked_gate_width`）を通ったものに限る。新しい検査は子テープへ書く前に行い、拒否時は rollback で `child` を空に保つ。秘密情報・実機のホスト名・個人のパスは書かない。
- スコープ外: 実機の parity（#3856・#3858）、測り方（#3739）、f64 テープ（#3722）、他の C 区分の族、非 fused モードの公開、双方向／projection など新しい variant。
- Issue の紐付け: 本 PR は `Closes #3728`、`Refs #3767 #3795 #3796 #3719`。
- 変えていないもの: コード・依存・`unsafe`・tolerance・baseline・FMA 契約・`docs/spec`・既存節の本文・公開 API・`compat-api-scope.md`。

## 38. 設計記録（イシュー #3729・親 #3719。create_graph の B 区分・Conv3d・ConvTranspose3d）

### 38.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えない
- **基準**: `origin/main` の `fefb069df`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: §21.4 (b) の `Conv3d`・`ConvTranspose3d`。§21.2 は B 区分の #3080 族へ Conv 系 6 Op を割り当てたが、#3080 は §21.4 (a) の 2D 4 variant だけを実装し（§23）、3D の 2 Op は `supports_create_graph() == false` のまま fail-closed で残っている（§23.5 の 1 の申し送り）。このため 3D の畳み込みを含むモデルでは `hvp`・`jvp`・`jacfwd`・`jvp_create_graph` が `Err(AutodiffError::Backward)` で拒否される（追跡表の項目 4）
- **根拠**: §21.1（V1〜V3・閉包性）、§21.3 の #3080 方針、§21.6（fail-closed 契約）、§23（2D の実装記録）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3797。承認は #3767、実機 parity は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **最初に押さえる事実**: conv は x と w について双線形なので、二階の値は構造側の `MatMul` オペランドだけで決まる（§23.3 と同じ）
- **推奨**: **実装する（2 Op とも）**。理由は次の 3 つ
  1. 2D と同じ式が、3D 版の内部 Op を足すだけで書ける
  2. 1 階 VJP がすでに strict GEMM と f64 縮約のホスト関数を持っており、V3 の値にそのまま使える
  3. 3D CNN・動画モデルで HVP・jacfwd が拒否される実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 2 Op を実装する | 3D CNN で高階変換が使える。追跡表の項目 4 の残りが埋まる | 内部 Op 3 つの追加と保守の費用。子テープのメモリ増（38.12） |
| B | 対象外にして fail-closed を恒久契約にする | 費用ゼロ | 上記のモデルで高階変換が使えないまま残る |

### 38.1 公開形

該当なし。公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。`crates/facade/tests/api_surface.rs` には 3D 畳み込みの create_graph に関わる否定ガードも保留 doctest ガードも無い（`VarConv3dHoldDoctestGuard`・`ConvTranspose3dMaxUnpoolHoldDoctestGuard` は層の公開の保留で、create_graph とは無関係なので触らない）。

新しい内部 Op はすべて `pub(crate)` とする。

- `Op::Unfold3d { input, params: Conv3dParams }`: groups=1 の im2col3d。出力は `[N, C·kD·kH·kW, P]`
- `Op::Fold3d { input, params: Conv3dParams }`: groups=1 の col2im3d。出力の空間 shape はノード自身の shape から取る（2D の `Fold` と同じ）
- `Op::ConvWeightGradHost3d { structure, g, x, params: Conv3dParams, transposed }`: d_weight の値ノード。2D の `ConvWeightGradHost`（`params` は `Conv2dParams` 固定。`tape.rs:685`）の 3D 版

3 つとも `push_eager` で実体化し、`is_checkpoint_eligible == false`・`supports_create_graph == true` とする。2D の `Unfold`／`Fold`（`tape.rs:1371`・`:1377`）の payload は `Conv2dParams` で、3D の unfold／fold に当たる Op・`Var` メソッドは存在しない。

**命名の制約**: `api_surface.rs` の関数名インベントリのガード 3 本（`workspace_declares_conv3d_fn_names_only_in_allowed_locations` が `conv3d`・`add_conv3d`・`im2col3d`・`col2im3d`、`workspace_declares_conv_transpose3d_max_unpool_fn_names_only_in_allowed_locations` が `conv_transpose3d`・`max_unpool*`、`workspace_declares_fold_unfold_fn_names_only_in_allowed_locations` が `fold`・`unfold`）が数える名前と完全に同じ `fn` 名は新しく宣言しない。例として `unfold3d_var`・`fold3d_var`・`replay_conv3d`・`conv3d_vjp`・`conv3d_dw_from_col`・`conv_transpose3d_dw_from_col` を使う。

実装 PR（#3797）で変える箇所:

- `supports_create_graph`（`crates/autodiff/src/tape.rs:2526`）の網羅 match で、`Conv3d`・`ConvTranspose3d` と新しい 3 Op を true 側へ置く（外側にワイルドカードは足さない）
- `Op` の doc コメントの「高階微分非対応」（`tape.rs:1353`・`:1522`）、`crates/autodiff/src/create_graph.rs` のモジュール doc
- facade の rustdoc（`crates/facade/src/lib.rs:911`・`:1036`・`:1140`・`:1201`・`:1300`・`:1382`）にある「対象 Op の正本は §21.2・§22〜§31」の範囲に §38 を加える

### 38.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `backward_create_graph` に CPU だけで通る小さな `conv3d` の HVP 例を足してよい。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 38.3 エラー型

- 新しい variant は足さない。拒否はすべて `AutodiffError::Backward(String)`: 入力 rank が 5 でない（内部契約違反）、shape・要素数・確保長の `checked_mul` 桁あふれ、ConvTranspose3d の `output_padding` 導出が負・桁あふれ・`>= stride`、値 shape と構造 shape の不一致
- 検証順: 判定は子テープへ書く前に行う。拒否したら `child` は空のままにし、再試行できるようにする（§21.6）。本番経路で `unwrap`／`expect` を使わない

### 38.4 テスト計画

候補名は案であり、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_conv3d.rs` に置く。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|--------------|--------|------|---------------|----------------|----------------|
| 1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致（CPU では d_weight・d_bias の bit 一致も見る） | `conv3d_family_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致。Conv3d・ConvTranspose3d × bias あり・なし × groups 1・2。軸ごとに異なるハイパーパラメータ（例: stride `[1,2,2]`・padding `[0,1,1]`・dilation `[2,1,1]`・kernel `[2,3,2]`、ConvTranspose3d の output_padding `[0,1,0]`）で D／H／W 軸の取り違えを検出する。x・w・b は 1 本の葉から切り出して純ブロックと混合ブロックを同時に見る。loss は `sum(y⊙y⊙c)`。h を大きく取り Richardson 外挿で補う（§23.4 の前例）。CI 時間のため葉の総数は小さくする | `conv3d_family_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 長軸縮約の overflow 回帰: N=3・1×1×1 カーネル・`x=[1,1,-1]`・`g=[3e38;3]` で 1 階と `cg.grad` が bit 一致する。有限性を要求するのは d_weight のみ（f64 縮約で相殺されるため）。d_bias = sum(g) = 9e38 は f32 へ変換すると `inf` になるので、d_bias は 1 階と `cg.grad` がともに `inf` で一致することを期待する（有限性の検査は別途、打ち消す入力 `g=[3e38;-3e38;0]` 等で行う） | `conv3d_family_weight_bias_grad_overflow_regression` | CI | 未実測 | 未実測 | 未実測 |
| 孫テープで `h=(gw·1e-38)²` を作って更に微分した x 勾配が素の `backward` と bit 一致 | `conv3d_family_grandchild_replay_stays_finite` | CI | 未実測 | 未実測 | 未実測 |
| `jvp_create_graph` が中央差分と一致 | `conv3d_family_jvp_create_graph_matches_central_difference` | CI | 未実測 | 未実測 | 未実測 |
| 空入力: N=0 は d_bias もゼロ、N>0・Cin=0・Cout>0 は d_bias = sum(g) が非零になり得る（§23.3 と同じ。2 ケースに分けて検査） | `conv3d_family_empty_inputs_zero_grads` | CI | 未実測 | 未実測 | 未実測 |
| output_padding の符号付き導出（padding が大きく、output_padding を除いた base が負になる場合） | `conv_transpose3d_output_padding_derivation_signed` | CI | 未実測 | 未実測 | 未実測 |
| 隣接 Op（`Op::Custom`）が fail-closed のまま | `conv3d_family_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| `create_graph/conv3d.rs` 内の単体: groups=G の im2col3d を平坦化したものと groups=1 の結果が bit 一致（K 軸の並び `(c,kd,kh,kw)` の前提を固定） | `unfold3d_groups1_matches_grouped_im2col3d_flatten` | CI | — | — | — |
| 同: `<unfold(x),y> = <x,fold(y)>`（相互随伴） | `unfold3d_fold3d_are_adjoint` | CI | — | — | — |
| facade 経由 | `crates/facade/tests/create_graph_facade.rs` に `conv3d_create_graph_via_facade`・`conv_transpose3d_create_graph_via_facade` を追加 | CI | 未実測 | 未実測 | 未実測 |
| CUDA／Metal の parity | `create_graph_conv3d_family_cuda_parity`／`create_graph_conv3d_family_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場・名前は #3776・#3777 の雛形が確定するまで仮。測り方は #3739 に従う | `#[ignore]` | 未実測 | 未実測 | 未実測 |

実機の実行は #3857・#3859 が担う。Linux や開発機の代替値で pass にしない。

**既存テストで反転・差し替えが要るもの（#3797 の必須作業）**:

- `crates/autodiff/src/tape.rs:5522` の `conv3d_op_does_not_support_create_graph`: `conv3d_family_supports_create_graph` へ反転
- 同 `conv_transpose3d_max_unpool_op_tests::conv_transpose3d_op_meta_properties`: `supports_create_graph` だけ true へ。新 3 Op のメタテストを足す
- `crates/autodiff/tests/create_graph.rs:2579` の `create_graph_still_rejects_conv3d`: 成功して 1 階と bit 一致する確認へ変える
- `crates/autodiff/tests/conv_transpose3d_parity.rs:687` の `records_exactly_one_node_and_rejects_create_graph`: 1 ノード記録の確認は残し、create_graph は成功させる

隣接 Op には恒久対象外の `Op::Custom`（§21.2 A 区分。§32 の前例）を使う。兄弟 issue が並行して true にしうる Op（`MaxUnpool`・`LocalResponseNorm` 等）は拒否見本にしない。

### 38.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えず、新しい baseline も作らない
- 1 階は構造上 bit 同一（§21.1(1)）
- `cg.grad` の d_weight・d_bias は CPU で 1 階と bit 一致する（V3 の値が同じホスト関数だから）
- d_input は V1。1 階は batched GEMM、子テープは group ごとの rank 2 strict matmul で GEMM の分割が違いうるので REQ-2 で判定する（§23 と同じ）。GPU では bit 一致を主張しない
- f64 長軸縮約の契約（`coding-rust.md`）は V3 の値側（`reduce_batch_axes_f64`・`reduce_bias_grad_rows`）で守る。FMA 契約には影響しない
- S1（スケール付き合成）は採らない（§23.3 と同じ理由）
- 必須ベクトルは 38.4 の overflow・孫テープ・空入力。三階以上の微分と、真値が f32 を超える場合（1 階と同じく `inf`）は保証外

### 38.6 互換への影響

**追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる型は `pub(crate)` の `Op` だけで、`AutodiffError` の variant も公開シグネチャも変わらない。以前 `Err` だった入力が `Ok` になる受理範囲の拡大であり、§1.1 の破壊的条件には当たらない。

### 38.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は #3767 の承認後の実装 PR で書く。文案: `**適用記録（イシュー #3797・親 #3729。承認: <#3767 の回答 URL>）**: Conv3d・ConvTranspose3d を create_graph の対象にした。公開名の追加なし。`
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認後の PR で行う。承認が無いうちは書かない）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 4 の設計記録の欄に §38 を追記）

### 38.8 ベンチと性能への影響

既定経路（`Tape::backward`・forward）は変えない。#3797 では 1 階の Conv3d・ConvTranspose3d の腕から dw のホスト関数（`conv3d_dw_from_col`／`conv_transpose3d_dw_from_col`）を切り出す。式・評価順・呼び出し回数は変えない（§23.1 の 2D の前例）。bit 同一は既存の conv3d テストで担保する。切り出し以外で既定経路に触れた場合だけ、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 38.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` なし。

### 38.10 方式と式

記号: K_g = Cin_g·kD·kH·kW、P = Dout·Hout·Wout、P_x = Din·Hin·Win。

- **R（replay）**
  - Conv3d: `Var::conv3d(x_m, w_m, b_m, stride, padding, dilation, groups)`（`var.rs:3371`）
  - ConvTranspose3d: `Var::conv_transpose3d`（`var.rs:5489`）。`output_padding` は軸ごとに `out + 2p − ((in−1)·s + d·(k−1) + 1)` を `i128` で導出し、負・桁あふれ・`>= stride` なら拒否する（§23.3）
- **Conv3d の cgrad**
  - d_input（V1）: 各 group で `w_gᵀ [K_g, Cout_g] · channel_rows(g) [Cout_g, N·P]` を計算し、`[N, K_g, P]` に戻して cat で `[N, G·K_g, P]` にしたあと `fold3d` で `[N, Cin, D, H, W]` にする
  - d_weight（V3）: 構造は `col = unfold3d(x)` から `g_g · col_np_by_k(col)` で `[Cout_g, K_g]` を作り、cat して reshape する。値は `conv3d_dw_from_col`（strict GEMM と `reduce_batch_axes_f64`）で、`Op::ConvWeightGradHost3d { transposed: false }` として `push_eager` する
  - d_bias（V3）: `permute([0,2,3,4,1])` で `[N·P, Cout]` の行にして `reduce_bias_grad_var`
- **ConvTranspose3d の cgrad**
  - `col = unfold3d(g)` で `[N, Cout·kvol, P_x]` を作る
  - d_input: `w_g [Cin_g, K_g] · channel_rows(col)` を計算し、cat して reshape する
  - d_weight: 構造は `x_g · col_np_by_k(col)`、値は `conv_transpose3d_dw_from_col`（`transposed: true`）
  - d_bias: 1 階と同じ行縮約
- `Unfold3d` の VJP は `Fold3d`、`Fold3d` の VJP は `Unfold3d` で、互いに随伴になる。`ConvWeightGradHost3d` の VJP は恒等で `structure` だけへ渡し、孫テープでの再生でも同じホスト関数で値を再計算する（§23.3 の是正と同じ）
- 実装の置き場は新規 `create_graph/conv3d.rs` とし、2D のファイル（`create_graph/conv.rs`）は触らない。rank 一般のヘルパー（`channel_rows`・`col_np_by_k`・`np_cols_to_n_rows_p`・`cat_or_single`・`zeros_var`）は可視性を `pub(super)` に上げて共用し、rank 4 前提の `bias_grad`・`weight_grad_value`・`zero_grads` は 3D 版を別に書く（2D の数値は不変）
- `ConvNeeds` で不要な寄与は構造ノードもホスト計算も作らない。shape に 0 を含むときは寄与ごとにゼロ定数で短絡するが、d_bias は g が空でない限り `bias_grad`（sum(g)）を呼ぶ（`create_graph/conv.rs::zero_grads` と同じ分岐。N=0 のみ d_bias もゼロ、N>0・Cin=0・Cout>0 では非零になり得る）
- **方式を合成にしない理由**: 1 階 VJP の forward 相当（`conv3d_with_fallback`）は `ops.conv3d` の override フックと非 strict の `gemm_batched` を通り、TF32 opt-in の影響を受ける。構造側を `Var::conv3d` の合成で書くと FP32 strict 契約を破るため、groups=1 の `Unfold3d`／`Fold3d` と rank 2 strict matmul で組む

### 38.11 閉包性と族間の依存

- 子テープへ積む Op: `Narrow`・`Contiguous`・`Reshape`・`Permute`・`Transpose`・`Concat`・rank 2 `MatMul`・`Sum`・`Unfold3d`・`Fold3d`・`ConvWeightGradHost3d` と、写しの `Conv3d`・`ConvTranspose3d`。実装 PR の前に `supports_create_graph`（`tape.rs:2526`）で前の 6 つ以外が true であることを引き直す
- 他族への依存は無い（#3080(a) の前例だけを使う）
- 内部 Op は §21.2 の A/B/C の 123 件の数えには入れない（`ConvWeightGradHost`・`BatchNormGradHost` と同じ扱いの補助 Op）。層ではないので model_io の kind にも現れない

### 38.12 fail-closed・メモリ量・GPU の forward

- §21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない
- **メモリ量**（見積であり、実測ではない）
  - C_x = 4·N·Cin·kvol·P バイト（Conv3d の col。ConvTranspose3d は 4·N·Cout·kvol·P_x）
  - 1 階 VJP の一時的なピークは約 2·C_x（col と d_col）
  - 子テープは生きている間、unfold3d の出力・group 並べ替えのコピー・d_col の部分・`np_cols_to_n_rows_p` のコピー・cat を保持するので約 4〜5·C_x になる。V3 のホスト再計算で一時的に約 1·C_x が加わる。孫テープへ再生すると、その分がさらに加算される
  - 例: N=2・Cin=32・k=3³・16³ では C_x ≈ 28.3MB で子テープは約 113〜142MB、32³ では C_x ≈ 226MB で約 0.9〜1.1GB
  - 推奨: 2D と同じく新しい上限は設けない。すべてのサイズ計算を確保前に `checked_mul` し、桁あふれは型付きで拒否する。見積の式は `create_graph/conv3d.rs` の rustdoc に書く（38.14 の論点 4）
- **GPU の forward**: CUDA・Metal・ROCm は `im2col3d`／`col2im3d`／`conv3d` を override しておらず（override は CPU だけ。`backend-cpu/src/ops.rs:2259`・`:2276`）、`Unsupported` を受けてホスト参照の `eval::im2col3d`／`col2im3d` へフォールバックする。GEMM はバックエンドで動く（forward は `gemm_batched`、構造は `gemm_batched_fp32_strict`）。本設計は forward も GPU カーネルも変えない。GPU 版 im2col3d カーネルはスコープ外。CUDA の TF32 opt-in 下では写しの forward が非 strict になる既知差がある（2D と同じ）が、構造は strict のまま。GPU での一致は未実測で、#3857・#3859 が `#[ignore]` テストで確かめる

### 38.13 Phase 5 の段分け・セキュリティ観点・スコープ外・Closes／Refs

**Phase 5 の段分け（#3797。2h 単位。起票・分割は承認後で、本 PR では行わない）**:

1. P5-1: 内部 Op `Unfold3d`／`Fold3d` を足す（`pub(crate)` の入口・`push_eager`・1 階 VJP〈相互随伴〉・`replay_op`／`build_cgrads` の腕・メタテスト・単体テスト 2 本）
2. P5-2: `grad.rs` から `conv3d_dw_from_col`・`conv_transpose3d_dw_from_col` を切り出す（1 階は不変）。あわせて `Op::ConvWeightGradHost3d`（値ノード・replay）を足す
3. P5-3: Conv3d の replay と cgrad を実装し、true 側へ移す。既存テストを反転する
4. P5-4: ConvTranspose3d の replay（output_padding 導出）と cgrad を実装し、反転する
5. P5-5: 有限差分・overflow・孫テープ・jvp・facade のテスト、Op／モジュール／facade の rustdoc、実装記録・適用記録・追跡表、`#[ignore]` の実機テストの枠

Phase 10 の実測（#3857・#3859）は別に行う。PR は Phase 10 まで `Refs #3797` を使う。

**セキュリティ観点**:

- A03: shape・params は forward 側の検証を通ったものだけが届く。そのうえで子テープへ書く前に桁あふれ・output_padding を検査する
- A04: 拒否時に子テープを空に保ち、網羅 match を維持する
- A06: 依存を追加しない。A08: 判定・閾値・tolerance の迂回経路を作らない。秘密情報・ホスト名・個人のパスは書かない

**スコープ外**: GPU の im2col3d カーネル、低精度 conv3d、メモリ上限の新設（承認があれば別 issue）、GPU 実機 parity（#3857・#3859）、測り方（#3739）。新しい issue は承認なしに起票しない。

`Closes #3729`。`Refs #3797 #3767 #3719`

### 38.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 族の採否 | 2 Op を実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2. 3D の構造 | 内部 Op `Unfold3d`／`Fold3d`（groups=1・相互随伴）を新設する／`Var::conv3d`・`conv_transpose3d` の合成で書く（非 strict GEMM と `ops.conv3d` フックを通り FP32 strict 契約を破る）／2D unfold を D 方向のスライスに分解する（ノード数 O(Dout·kD)） | 内部 Op の新設 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 3. d_weight の値ノード | 新 variant `ConvWeightGradHost3d`（2D の腕を触らない）／既存 `ConvWeightGradHost` の `params` を 2D／3D の内部 enum に一般化する | 新 variant | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 4. メモリ | 上限なし（桁あふれ検査と見積の明記。2D と同じ）／子テープへ書く前にバイト上限で型付き拒否（新しい定数は所有者承認） | 上限なし | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 5. GPU の im2col3d | ホストフォールバックのまま（forward と同じ）／GPU カーネルを追加する（別 issue） | ホストフォールバック | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 6. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別方式 | #3739 に従う | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |

### 38.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 39. 設計記録（イシュー #3730・親 #3719。create_graph の B 区分・損失の回帰・二値・マージン系 9 variant）

### 39.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えず、`supports_create_graph` もまだ `true` にしない
- **基準**: `origin/main` の `c6c73f9c2`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: §26.2 の表で第 1 弾（§26。Mse・L1・Huber・CE・Nll の 5 つ）に含まれず `supports_create_graph()`（`crates/autodiff/src/tape.rs:2526`）が `false` のまま残った損失 16 variant のうち、§21.4 の (a) 回帰系の残り 3 つ（`PoissonNllLoss`・`GaussianNllLoss`・`KlDivLoss`）と (b) 二値・マージン系 6 つ（`BceLoss`・`BceWithLogitsPosWeightLoss`・`SoftMarginLoss`・`SigmoidFocalLoss`・`MarginRankingLoss`・`HingeEmbeddingLoss`）の計 9 variant。網羅 match の false 側（`tape.rs:2615`〜`:2630` 付近）にある。残るクラス軸系は #3731、`CtcLoss` は #3801
- **根拠**: §21.1（V1〜V3・S1・閉包性）、§21.3 の #3082（target を定数化しない・入力の数と同じ数の寄与を返す）、§21.6（fail-closed 契約）、§26（第 1 弾の方式）、§27.3・§36.12（総括判定）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3798（回帰 3 variant）と #3799（二値・マージン 6 variant）、承認は #3767、実機 parity は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **推奨**: **実装する（9 variant すべて）**。理由は次の 4 つ
  1. 9 つとも 1 階 VJP が要素ごとの閉じた式で、replayable な Op の合成で書ける
  2. f64 で評価する 7 つは、1 階のホスト関数をそのまま V3 の値に使える
  3. §26 の部品（`loss_scale_bcast`・`pairwise_mask`・`where_cond`・`push_v3`）を流用できる
  4. BCE・KL・Gaussian NLL・focal loss は二値分類・VAE・不確実性推定・検出で一般的で、勾配ペナルティやメタ学習のように HVP・二階を使う手法が拒否されると実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 9 variant を実装する | 損失を含むグラフで `hvp`・`jvp`・`jacfwd`・`jvp_create_graph` が使える。追跡表の項目 4 が「ある」に近づく | 実装と保守の費用。総括判定の追加 |
| B | 対象外にして fail-closed を恒久契約にする | 費用ゼロ | 上記の損失で高階変換が使えないまま残る |

### 39.1 公開形

該当なし。公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。9 損失の `Var` メソッド（`bce_loss`・`bce_with_logits_loss`・`kl_div_loss`・`kl_div_loss_with_log_target`・`margin_ranking_loss`・`hinge_embedding_loss`・`soft_margin_loss`・`bce_with_logits_loss_with`・`gaussian_nll_loss`・`sigmoid_focal_loss`・`poisson_nll_loss`。`crates/autodiff/src/var.rs`）は公開済みで、形は変えない。

`crates/facade/tests/api_surface.rs` には、この 9 損失の create_graph を対象にした否定ガードも保留 doctest ガードも無く、反転するものは無い（損失まわりのシグネチャのガードは create_graph と無関係なので残す）。実装 PR（#3798・#3799）で変える箇所:

- `supports_create_graph` の網羅 match で 9 variant を false 側から true 側へ移す。ワイルドカードは足さない
- `create_graph.rs` のモジュール doc にある「対象外」の列挙（77〜85 行付近）
- facade の rustdoc にある「対象 Op の正本は §21.2・§22〜§31」（`crates/facade/src/lib.rs` の 6 か所）の範囲に §39 を加える
- §26.2 の表の更新（本 PR では既存節の本文を書き換えない。実装 PR の作業）

### 39.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `backward_create_graph` か `hvp` に、CPU だけで通る `bce_with_logits_loss` の HVP 例を 1 つ足す。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 39.3 エラー型

- 新しい variant は足さず、`AutodiffError::Backward(String)` に統一する。拒否するもの: 総括判定で外れた入力、非有限の upstream、±inf の入力、未知の `BceKind`／`KlDivTarget`（§26 の未知 `HuberKind` と同じく fail-closed）
- 検証順: 判定は子テープへ書く前に行う（`validate_ancestors` か cgrad 構築の冒頭）。拒否したら `Tape::backward_create_graph` のロールバックで `child` を空に戻し、再試行できるようにする（§27.3 と同じ）。shape・`eps`・`margin`・`alpha`・`gamma`・`pos_weight`・`y`（±1）・Bce Probabilities の `[0,1]` は forward 側の検証を通ったものだけが届く。本番経路で `unwrap`／`expect` を使わない

### 39.4 テスト計画

候補名は案であり、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_loss_b.rs`（仮名）に置く。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|--------------|--------|------|---------------|----------------|----------------|
| 1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致（V3 の 7 つは CPU で bit 一致も見る） | `loss_b_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致（9 variant × Mean／Sum × 各 kind・option。Bce は Probabilities／Logits、KlDiv は Probabilities／LogProbabilities、Poisson は log_input × full、Gaussian は full と `var>=eps` の通常領域を含む、focal は γ ∈ {0, 0.5, 1, 2} × alpha 有無。中央差分の刻みは §26.4・§27.4 の前例どおり。判定式は変えない。`var<eps` の clamp 区間は有限差分で検証しない: 既存の `gaussian_nll_loss_vjp` は呼ぶたびに `c = max(var, eps)` を計算するため、clamp 区間で `var` を摂動した `dx` の有限差分は 0 になる一方、§39.10 の素通し構造の `∂dx/∂var` は `−s_b·d/c²` で 0 にならず（丸め誤差ではなく構造の差）、両者は一致しない。clamp 区間は次の行の独立した解析式で検証する） | `loss_b_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 追跡する target・var との混合二階項（`d²L/dx·dt`。Gaussian は `dx·dvar`・`dt·dvar`）が、通常領域（`var>=eps`）では有限差分と一致し、Gaussian の clamp 区間（`var<eps`）では §39.10 の素通し契約から導いた独立の解析式（`∂dx/∂var = −s_b·d/c²` など。有限差分は使わない）と一致 | `loss_b_mixed_second_derivatives_with_tracked_target` | CI | 未実測 | 未実測 | 未実測 |
| `jvp_create_graph` で孫テープに再生し、方向微分と一致 | `loss_b_grandchild_replay_matches_directional_derivative` | CI | 未実測 | 未実測 | 未実測 |
| 必須ベクトル（39.5）が 3 段（1 階・`cg.grad`・孫テープ）で有限か、拒否されて `child` が空 | `loss_b_mandatory_vectors_finite_or_rejected_in_three_stages` | CI | 未実測 | 未実測 | 未実測 |
| 区分の境界（Hinge の `x == margin`、MarginRanking の `raw == 0`、Bce の両クランプ境界、KlDiv の `t == 0`、Poisson の `t == 1`、Gaussian の `var == eps`）で 1 階の分岐規則と一致 | `loss_b_piecewise_boundaries_follow_first_order_rule` | CI | 未実測 | 未実測 | 未実測 |
| 安全でない入力の拒否・`child` が空・再試行できる | `loss_b_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 空テンソルで全ゼロ | `loss_b_empty_tensor_returns_zeros` | CI | 未実測 | 未実測 | 未実測 |
| 隣接 Op（`Op::Custom`）が fail-closed のまま | `loss_b_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由（代表は `bce_loss`〈CPU 融合経路〉・`kl_div_loss`・`gaussian_nll_loss`） | `crates/facade/tests/create_graph_facade.rs` に `*_create_graph_via_facade` を追加 | CI | 未実測 | 未実測 | 未実測 |
| CUDA／Metal の parity（Bce・KlDiv は融合カーネルを含む経路、残る 7 つはホスト実体化を含む経路。39.12） | `create_graph_loss_b_cuda_parity`／`create_graph_loss_b_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場・名前は #3776・#3777 の雛形が確定するまで仮。測り方は #3739 に従う | `#[ignore]` | 未実測（#3857 が測る） | 未実測（#3859 が測る） | 未実測 |

**差し替える既存テスト（#3798・#3799 の作業）**: 9 variant が true になると次の 2 件が壊れる。

1. `crates/autodiff/tests/create_graph.rs:3498` の `create_graph_still_rejects_remaining_loss_ops`: 拒否見本が `kl_div_loss` なので、恒等の `Op::Custom` へ替え、テスト名も直す
2. `crates/autodiff/src/tape.rs:5862` の `first_wave_losses_are_supported_and_neighbors_stay_closed`: 9 variant を `supported` 側へ移し、`closed`（現状 `Op::KlDivLoss`）を `Op::Custom` 系に替える

隣接見本に `CtcLoss` を使わない理由: §21.2 では恒久 fail-closed だが #3801 が実装 issue として起票済みで true に変わりうる。`CrossEntropyLossWithOptions`・`CosineEmbeddingLoss` などクラス軸系も #3731・#3800 で変わりうる。`Op::Custom` は §21.6・§32 が基準テストに使う恒久的な対象外である（§36.4 と同じ理由づけ）。二つの実装 PR のどちらが先に入っても壊れないよう、最初の PR で両テストを `Op::Custom` 基準へ替える。実機の実行は #3857・#3859 が担い、Linux や開発機の代替値で pass にしない。

### 39.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない（作るなら実機の実測値に限り所有者承認）
- 1 階は構造上 bit 同一（§21.1(1)）。V3 の 7 つは `cg.grad` の値も CPU で 1 階と bit 同一。Bce と KlDiv は V1 なので REQ-2 で比べる（1 階の dinput は融合カーネルを通り、子テープは f32 合成。§26.4 の MSE・NLL と同じ扱い）
- f64 の契約は V3 の値側で守る。構造側の f32 合成は値を決めない。FMA 契約には触れない
- 必須ベクトル（3 段すべてで有限かつ一致。外れる入力は総括判定で拒否され `child` が空になることを固定する）:
  - Poisson: log_input の `x=100`（f32 の `exp` が overflow）、非 log の `x+eps=0`、`t=1` の境界、full で `t` が大きい場合
  - Gaussian: `var=0 < eps`、`d=1e20`、`eps=1e-6` で `d²/c²` が overflow する組
  - KlDiv: `t=0`、LogProbabilities の `t=90`（`exp` が overflow）
  - Bce Probabilities: `p=0`・`p=1`・`p=1e-30`。Logits: `x=±1e30`
  - BcePosWeight: `x=±1e30`・`pos_weight=0`
  - SoftMargin: `x=±1e30`
  - focal: `q` が f32 で 0 になる飽和域（`|x|` が大きい）を γ < 1・γ = 0 で
  - 全般: `g=3e38`・`g=[3e38, -3e38]`
- 保証範囲は §27.3 と同じ書き方にする。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上は対象外
- 既知の差を明記する: (1) focal の `0<γ<1` で `q=0` のとき、1 階は第 2 項を極限値 0 にする。(2) `Softplus` の threshold（20）で恒等に切り替わる区間では構造の二階が 0 になる。真値は約 2e-9 で、REQ-2 の絶対誤差の救済範囲に収まる

### 39.6 互換への影響

**追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる型は `Op`（`pub(crate)`）だけで、`AutodiffError` の variant・公開シグネチャ・オプション型（`PoissonNllOptions`・`GaussianNllOptions`・`BceWithLogitsOptions`・`SigmoidFocalLossOptions`）・`Reduction` は変えない。以前 `Err` だった入力が `Ok` になる受理範囲の拡大であり、破壊的条件には当たらない。payload の追加も要らない（再生に要る値は `tape.rs:303`〜`:522` の各 payload に揃っている）。

### 39.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は #3767 の承認後の実装 PR で書く。文案: `**適用記録（イシュー #3798／#3799・親 #3730。承認: <#3767 の回答 URL>）**: 損失の回帰・二値・マージン系 9 variant を create_graph の対象にした。公開名の追加なし。`
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認後の PR で行う。承認が無いうちは書かない）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 4 の設計記録の欄に §39 を追記）

### 39.8 ベンチと性能への影響

既定経路（forward・`Tape::backward`・融合カーネル）は変わらない。`supports_create_graph` は create_graph の入口でしか呼ばれない。増えるのは create_graph 経路の要素ごとのノード（variant ごとに十数ノード）と、マスク・総括判定のホスト走査 O(numel) だけである。既定経路に触れないので前後比較は不要と判断する。実装で既定経路に触れた場合は、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 39.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` なし。

### 39.10 方式と式（variant ごと）

記号: `x_m`・`t_m`・`v_m` は子テープ上の入力の写し、`s_b = loss_scale_bcast(child, &g, reduction, false, n = numel, &shape)`（`create_graph.rs:2559`。`g` は子テープの `Var` のまま）。V3 の値は 1 階のホスト関数を `pub(crate)` にして `push_v3`（`create_graph.rs:986`）で入れる（本体・数値は変えない）。区分定数は V2（親の記録値からホストでマスクを作り `where_cond`。`g.mul(0/1 定数)` は使わない）。マスクで選ばれない分岐の入力は、`Log`・`Div`・`PowScalar` に入れる前に安全な値へ置き換える（§26 の Huber の `d_safe` と同じ。ゼロ余接 × 無限大の微分係数で NaN が出るのを防ぐ）。1 階の scale は、Bce・KlDiv が f32（`grad.rs:8742`・`:9672`）、残る 7 つが f64（`grad.rs:8906` の `elementwise_loss_scale` か、その場の `g as f64 / n as f64`）。9 つとも Mean の分母は `numel` で、`n == 0` なら zeros を返す。

- **KlDivLoss（V1 + V2。f32。融合カーネルあり）**
  - R: `kind` で `kl_div_loss`／`kl_div_loss_with_log_target` へ委譲する。未知の kind は `Err`
  - Probabilities: `dinput = −s_b⊙t_m`、`dtarget = where(t≠0, s_b⊙(Log(t_safe) + 1 − x_m), 0)`。`t_safe` は `t==0` のレーンを 1 に置き換えたもの
  - LogProbabilities: `dinput = −s_b⊙Exp(t_m)`、`dtarget = s_b⊙Exp(t_m)⊙(t_m − x_m + 1)`
  - 負の `t` で出る NaN は 1 階と同じく伝播させる
- **BceLoss（V1 + V2。f32。融合カーネルあり）**
  - R: `kind` で `bce_loss`／`bce_with_logits_loss` へ委譲する
  - Logits: `dinput = s_b⊙(Sigmoid(x_m) − t_m)`、`dtarget = −s_b⊙x_m`
  - Probabilities: `dinput = s_b⊙(x_m − t_m)/D`。`D` は `p(1−p) < 1e-12` のレーン（マスクは 1 階と同じ f32 式でホストで作る）では定数 1e-12、それ以外では `x_m⊙(1 − x_m)`。`dtarget = −s_b⊙(L(x_m) − L(1 − x_m))`。`L(u)` は `ln u < −100` のレーンでは定数 −100、それ以外では `Log(u_safe)`
  - 境界の近くでヘッシアンは `1/(p(1−p))²` に比例して大きくなる。正しい値であり tolerance は変えない。上界は総括判定で見る
- **PoissonNllLoss（V3 + V2。2 入力）**
  - R: `poisson_nll_loss(t_m, &options, reduction)`
  - `log_input` は payload の定数で、マスクではなく構造の分岐にする。log の場合: `dx = s_b⊙(Exp(x_m) − t_m)`、`dt = −s_b⊙x_m`。log でない場合: `dx = s_b⊙(1 − t_m/(x_m + eps))`、`dt = −s_b⊙Log(x_m + eps)`
  - `full` かつ `t>1` のレーン（V2 マスク）だけ、`dt` に `s_b⊙(Log(t_m) + 0.5/t_m)` を足す
  - 値は `poisson_nll_loss_vjp`（`grad.rs:9025`）
- **GaussianNllLoss（V3。3 入力）**
  - R: `gaussian_nll_loss(t_m, v_m, &options, reduction)`
  - `c = max(var, eps)` の勾配は、1 階が clamp で遮らない（`var<eps` でも `dvar` を流す。PyTorch の no_grad 下での `clamp_` と同じ）。これに合わせ、構造は**素通しの形** `c_m = (v_m − const(var)) + const(c)` にする（値はちょうど `c`、`var` についての微分は 1）。`where_cond(var≥eps, v_m, eps)` は clamp 区間で微分が 0 になり 1 階と食い違うので採らない（39.16 の論点 4）
  - `d = x_m − t_m`、`dx = s_b⊙d/c_m`、`dt = −dx`、`dvar = 0.5·s_b⊙(1/c_m − (d/c_m)²)`
  - 値は `gaussian_nll_loss_vjp`（`eval/elementwise_loss.rs:271`）の 3 出力を、それぞれ `push_v3` で入れる
- **BceWithLogitsPosWeightLoss（V3。2 入力。`pos_weight` は定数 `P`）**
  - R: `bce_with_logits_loss_with` に、`pos_weight` を input の shape へ展開済みの `P` として渡す（展開が冪等であることを実装時に確かめる。不可なら `pub(crate)` の内部入口を使う）
  - `lw = 1 + (P − 1)⊙t_m`、`dx = s_b⊙((1 − t_m) − lw⊙Sigmoid(−x_m))`、`dt = s_b⊙(−x_m + (P − 1)⊙Softplus(−x_m; β=1, threshold=20))`
  - 値は `bce_with_logits_pos_weight_loss_vjp`（`eval/elementwise_loss.rs:98`）
- **SoftMarginLoss（V3。`y` は定数）**
  - R: `soft_margin_loss(&y, reduction)`
  - `dx = s_b⊙(−y)⊙Sigmoid(−y⊙x_m)`。値は `soft_margin_loss_vjp`（`eval/elementwise_loss.rs:208`）
- **HingeEmbeddingLoss（V3 + V2。x について区分定数）**
  - `dx = where(y==1, s_b, where(margin − x > 0, −s_b, 0))`。マスクは 1 階と同じ f64 比較でホストで作る。境界 `x == margin` は 0
  - 曲率は `g` を経由する分しか流れない（§26 の Nll と同じ形）。値は `hinge_embedding_loss_vjp`（`eval/elementwise_loss.rs:156`）
- **MarginRankingLoss（V3 + V2。2 入力）**
  - `active = (−y·(x1 − x2) + margin ≥ 0)`。f64 でホストで判定し、境界は通す（`clamp_min` の契約）。`dx1 = where(active, −s_b⊙y, 0)`、`dx2 = −dx1`。値は `margin_ranking_loss_vjp`（`grad.rs:8918`）
- **SigmoidFocalLoss（V3 + V2。最も難しい。`target`・`alpha_t` は定数）**
  - `p = Sigmoid(x_m)`、`q = t⊙Sigmoid(−x_m) + (1 − t)⊙p`、`ce = (1 − t)⊙x_m + Softplus(−x_m)`
  - `dx = s_b⊙α_t⊙[(p − t)⊙PowScalar(q, γ) + γ⊙ce⊙PowScalar(q, γ−1)⊙(1 − 2t)⊙p⊙(1 − p)]`
  - `γ == 0` は payload の定数で分岐し、第 2 項を構造に積まない
  - 飽和域（f32 で `q==0`）で `γ<1` のレーン、および二階で `q^(γ−2)` が発散する `1<γ<2` の飽和レーンは、推奨では総括判定で拒否する。代替は V2 で 1 階の極限値 0 を写す案で、39.16 の論点 5 に載せる
  - 値は `sigmoid_focal_loss_vjp`（`eval/margin_focal_loss.rs:311`）

### 39.11 閉包性と族間の依存

- 子テープへ積む Op: `Sub`・`Mul`・`Div`・`Add`（ScalarBinary）、`Neg`・`Exp`・`Log`・`Sigmoid`・`Softplus`・`PowScalar`（ScalarUnary）、`Where`・`BroadcastTo`・`Contiguous`（`push_v3`）。基準時点で `scalar_unary_replayable`（`create_graph.rs:145`）と `scalar_binary_replayable`（`:180`）で true になっていることを確かめた。実装前に `origin/main` で再確認する
- 他の族に依存しない（Softmax や索引系を使わない）。9 variant は自分自身を構造に積まない。孫テープの再生では写しの forward が再生されるので、9 variant 自身が true であることが要る。#3798 と #3799 は互いに独立

### 39.12 fail-closed・総括判定・GPU の forward

- **総括判定**: `check_structure_stages`（`crates/autodiff/src/create_graph_norm.rs:338`）と同型の判定を、`Exp`・`Log`・`Div`・`PowScalar` を含む構造（Poisson・Gaussian・Bce Probabilities・KlDiv LogProbabilities・focal）に置く。構造の forward の各段、二階の逆伝播の「cotangent × 微分係数」、境界の cotangent の上界をホストが f64 で求め、`2^125` 以上か非有限の段があれば拒否する。閾値と seed の前提は §27.3 と同じ。値域が有界な構造（Sigmoid と線形だけ）にも upstream の検査は適用する
- **入口での拒否**: 非有限の upstream は拒否する。非有限の入力は §33.14 の論点 3 と同じ規則（NaN は伝播し ±inf は拒否）に合わせる。§21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない
- **GPU の forward**:
  - `BceLoss`・`KlDivLoss` は CPU・CUDA・Metal・ROCm に融合 forward と backward があり（`crates/backend-*/src/ops.rs` の `bce_loss_backward`／`kl_div_loss_backward`）、子テープ上の replay もその backend の forward を通る。parity はカーネルを含む経路で測ることになる
  - 残る 7 つはどの backend でもホストの `push_eager` で計算するので、#3857・#3859 が測るのはデバイスからホストへの実体化を含む経路であって、カーネル間の parity ではない
  - GPU カーネルは新設しない。値は未実測。Linux や開発機の代替値で pass にしない

### 39.13 実装の段分け（Phase 5・2h 単位）

- #3798: ① KlDiv（V1 + V2・融合カーネル経路の REQ-2 確認。39.4 の既存テスト差し替えもここで行う）→ ② PoissonNll（V3・full のマスク・総括判定）→ ③ GaussianNll（V3・3 入力・素通し c・総括判定）
- #3799: ① Bce + BceWithLogitsPosWeight → ② SoftMargin + Hinge + MarginRanking（V3 + V2）→ ③ SigmoidFocal（V3・飽和域の拒否）
- 各段で 39.4 の該当行と facade テストを足す。実機の実行は #3857・#3859 に任せる

### 39.14 セキュリティ観点

- A03: forward の検証を通った値だけが届く。新しい確保はマスクと O(numel) の f64 一時領域に限る
- A04: 拒否時に子テープを空に保ち、fail-closed を維持する
- A06: 依存を追加しない。A08: 総括判定と網羅 match を迂回する経路を作らない。秘密情報・ホスト名・個人のパスは書かない

### 39.15 スコープ外・Closes／Refs

- **スコープ外**: クラス軸系 6 variant（#3731）、`CtcLoss`（#3801）、`Reduction::None` の追加（公開 API の変更。§26.3）、f64 テープの create_graph、GPU 実機の parity（#3857・#3859）、測り方（#3739）。新しい issue は承認なしに起票しない
- `Closes #3730`。`Refs #3798 #3799 #3767 #3719`

### 39.16 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 9 variant の採否 | 実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（fail-closed を維持） |
| 2. f64 で評価する 7 つの方式 | V3（値を 1 階と bit 同一にする）／V1（f32 合成で REQ-2） | V3 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 3. Bce・KlDiv の方式 | V1 + V2（融合カーネルの 1 階と REQ-2 で比べる）／ホスト関数による V3 | V1 + V2 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 4. GaussianNll の clamp の二階 | 素通し（1 階・PyTorch に一致）／`where` で clamp 区間を 0 にする | 素通し | 確認があるまで実装へ進めない（fail-closed を維持） |
| 5. focal の飽和域・Poisson の `x+eps<=0`・overflow する入力 | 総括判定で型付き拒否（§27.2 と同じ）／V2 で 1 階の値（極限 0・inf）を写す | 拒否 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 6. 非有限の入力 | §33.14 の論点 3 と同じ規則（NaN は伝播し ±inf は拒否）／全部拒否 | §33 と同じ規則 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 7. Softplus の threshold | 構造に `Softplus(β=1, threshold=20)` を使い差は REQ-2 の範囲として受け入れる／`Sigmoid`・`Log` で組む | threshold=20 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 8. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別方式 | #3739 に従う | 確認があるまで実装へ進めない（fail-closed を維持） |
| 9. 隣接見本 | `Op::Custom`／`CtcLoss` | `Op::Custom` | 確認があるまで実装へ進めない（fail-closed を維持） |

### 39.17 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 40. 設計記録（イシュー #3731・親 #3719。create_graph の B 区分・損失のクラス軸系 6 variant と CtcLoss）

### 40.0 位置づけ・承認根拠・境界・推奨

- 状態: **設計記録のみ**。承認は #3767 の回答待ちで、本節は承認を代行しない。コード・公開面・tolerance・baseline は変えない。基準 sha は `49d627a5b`。
- 対象: §26.2 表の (c) クラス軸系のうち未実装の 6 variant（`CrossEntropyLossWithOptions`・`MultiMarginLoss`・`MultiLabelMarginLoss`・`MultiLabelSoftMarginLoss`・`CosineEmbeddingLoss`・`TripletMarginLoss`）と、§21.2 で恒久 fail-closed とした `CtcLoss`。いずれも `crates/autodiff/src/tape.rs` の `supports_create_graph`（:2606〜2630 付近）の網羅 match で `false` 側にあり、`backward_create_graph` は型付きエラーで拒否する（fail-closed）。
- 根拠: §20（D-A）、§21.1（V1〜V4・S1・閉包性・数値契約）、§21.2、§21.3 の #3082、§21.6、§26、§27.3（総括判定）。これらは設計方針の根拠であって承認ではない。
- 推奨: **6 variant は A「実装する」**、**CtcLoss は B「対象外にする（恒久 fail-closed を維持）」**。ただし採否は #3767 で個別に問う。

| 案（6 variant） | 内容 | 評価 |
|---|---|---|
| A（推奨） | 各 variant を自己再生＋cgrad の primitive 合成で書く。hvp・jvp・jacfwd・jvp_create_graph が通る | 1 階 VJP が閉じた式で、`Softmax`・`Sigmoid`・`Sqrt`・`Abs`・`PowScalar`・`Sum`・`Gather`・`Where` 等の replayable な Op で書ける |
| B | 対象外にし fail-closed を恒久契約にする | label smoothing 付き CE や metric learning 損失を含むモデルの二階微分が拒否され続ける |

| 案（CtcLoss） | 内容 | 評価 |
|---|---|---|
| A | α／β を `Var` の合成で子テープに再生する | 40.10 の理由 1〜5 で不採用 |
| B（推奨） | 対象外（恒久 fail-closed を維持） | 現状のまま。上限なしのノード生成を避けられる |
| C | V4（専用の二階 VJP） | §4／§5 が一般方針として退けているため不採用 |

- 6 variant を推す理由: (1) 1 階 VJP がすべて閉じた式、(2) 6 つとも 1 階が f64 のホスト関数なので V3 の値に流用できる、(3) §26 の部品（`loss_scale_bcast`・`onehot_*`・`pairwise_mask`・`push_v3`）を使い回せる、(4) CE の label smoothing・class weight と metric learning（Cosine・Triplet）は実用頻度が高い。
- 境界: #3730（§39 の 9 variant）、他の B 区分、C 区分（`VectorNorm`・`PNorm`・`LogSumExp`・`Max` は #3725・#3724 で設計中の fail-closed Op）は扱わない。**構造に C 区分の Op を積まない**。

### 40.1 公開形

- 該当なし。公開名は増えない。対象の `Var` メソッド（`cross_entropy_loss_with`・`cosine_embedding_loss`・`multilabel_margin_loss`・`multi_margin_loss`・`multilabel_soft_margin_loss`・`triplet_margin_loss`・`ctc_loss`）は公開済みで形は変えない。変わるのは受理する Op の範囲だけ。
- `crates/facade/tests/api_surface.rs` に、これらの create_graph を拒否する否定ガードや保留 doctest ガードは無い（`__Fandhe*HoldMarker` 系はメソッド公開のガードで無関係）。**反転するガードは無い**。正ガードの代わりは 40.4 の facade 挙動テストとする。
- 実装 PR（#3800）で変える箇所: `supports_create_graph` で 6 variant を `true` 側へ移す（ワイルドカードは足さない）、`create_graph.rs` のモジュール doc の「対象外」列挙、facade `lib.rs` の rustdoc が指す「§21.2・§22〜§31」の範囲に本節を加える、§26.2 表の更新（本 PR では行わない）。

### 40.2 rustdoc と doctest

- 必須の doctest は無い。任意で、facade の `hvp` か `backward_create_graph` に CPU だけで通る `cross_entropy_loss_with`（label_smoothing 付き）の HVP 例を 1 つ足す。GPU の例は `no_run`／`#[ignore]`。
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` と `child.is_empty()` で確かめる。

### 40.3 エラー型

- 新しい variant は足さず `AutodiffError::Backward(String)` に統一する。拒否するのは、総括判定（40.12）を外れた入力、非有限の upstream、±inf の入力（§33.14 論点 3 と同じ規則。NaN は伝播し ±inf は拒否）、未知の enum 値、内部の shape 不整合。
- 判定は子テープへ書く前に行い（`validate_ancestors` か cgrad 構築の冒頭）、拒否時は `Tape::backward_create_graph` のロールバックで `child` を空に戻す。
- 外部入力（targets 範囲・`y` が ±1・`p>=1`・`eps>=0`・`margin` 有限・class_weight 非負）は forward の検証を通ったものだけが届く。本番経路で `unwrap`／`expect` は使わない。
- CtcLoss が対象外のままなら、拒否経路は現行の `supports_create_graph == false` のまま変えない。

### 40.4 テスト計画

CI の行は新設 `crates/autodiff/tests/create_graph_loss_class.rs`（仮名）に置く。名前は案で、実装 PR で確定する。

| 受け入れ基準 | テスト（案） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 1 階が素の `backward` と bit 同一。`cg.grad` は REQ-2 で一致（V3 の値は CPU で bit 一致も見る） | `loss_class_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが有限差分と一致（6 variant × Mean／Sum）。CEWO は label_smoothing・ignore_index・class_weight の各組と class_dim 0／最終軸／rank3 中間軸、MultiMargin は p=1／2・weight 有無、Triplet は p ∈ {1, 2, 3}・swap 有無・同値タイ。刻みは §26.4・§27.4 の前例どおり | `loss_class_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| 多入力の混合二階（Cosine の `d²L/dx1·dx2`、Triplet の a·p・a·n・p·n） | `loss_class_mixed_second_derivatives` | CI | 未実測 | 未実測 | 未実測 |
| `jvp_create_graph` で孫テープへ再生し方向微分と一致 | `loss_class_grandchild_replay_matches_directional_derivative` | CI | 未実測 | 未実測 | 未実測 |
| 必須ベクトル（40.5）が 3 段（1 階・`cg.grad`・孫テープ）で有限か、拒否されて `child` が空 | `loss_class_mandatory_vectors_three_stages` | CI | 未実測 | 未実測 | 未実測 |
| 区分の境界が 1 階の規則と一致（Multi* は `z>0` 厳密、Cosine・Triplet は `>=0`、Triplet swap の同値タイは 0.5 等分、CEWO の早期 return 2 種） | `loss_class_piecewise_boundaries_follow_first_order_rule` | CI | 未実測 | 未実測 | 未実測 |
| ignore 行・全クラス重み 0・`Mean && W==0` で logits に NaN があっても 0 を返す | `cewo_zero_weight_paths_return_zero_not_nan` | CI | 未実測 | 未実測 | 未実測 |
| 安全でない入力の拒否・`child` が空・再試行できる | `loss_class_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 空テンソルで全ゼロ | `loss_class_empty_tensor_returns_zeros` | CI | 未実測 | 未実測 | 未実測 |
| 6 variant が `true` | `tape.rs` 単体テスト `class_axis_losses_support_create_graph` | CI | 未実測 | 未実測 | 未実測 |
| 隣接する fail-closed: `Op::Custom` との組み合わせは拒否され `child` が空 | `loss_class_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由（6 損失。`check_create_graph_family` で） | `*_create_graph_via_facade` | CI | 未実測 | 未実測 | 未実測 |
| 実機 parity: `gpu_extended_ops_match_cpu`（`create_graph_facade.rs`）のケース表へ 6 損失を足す。#3776・#3777 の雛形ができたら登録表へ移す。測り方は #3739 | 同左（置き場と名前は仮） | `#[ignore]` | 未実測（#3857） | 未実測（#3859） | 未実測（雛形なし） |

- 既存テストの差し替えは無い。6 variant と CtcLoss を拒否の見本にしている既存テストは無い。`tape.rs` の `first_wave_losses_are_supported_and_neighbors_stay_closed` と `tests/create_graph.rs` の `create_graph_still_rejects_remaining_loss_ops` は `KlDivLoss` を見本にしており、#3730 系の PR が `Op::Custom` へ替える予定（§39.4）。#3800 の実装 PR では、その時点の main で引き直し、6 variant が見本にされていないことを再確認する。
- 隣接見本は `Op::Custom` とする。CtcLoss は #3767 の回答で変わりうるので見本にしない。
- 実機の実行は #3857・#3859 が担う。Linux や開発機の代替値で pass にしない。

### 40.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値・FMA 契約は変えない。新しい baseline は作らない（作る場合は実機の実測値に限り所有者承認が要る）。
- 1 階は構造上 bit 同一（§21.1(1)）。6 つとも V3 なので `cg.grad` の値も CPU で 1 階と bit 同一になる。構造側の f32 合成は二階と孫テープにだけ効く。
- f64 の契約（`coding-rust.md`。二乗和は先に昇格）は V3 の値側で守る。構造側の overflow は S1 と総括判定で防ぐ。
- 必須ベクトル（3 段すべて）:
  - CEWO: logits `±1e30`、class_weight に大きな値（Σw が f32 を超える組は拒否）、`g=3e38`。
  - Multi*: `x=±1e30`・p=2 で `z²` 相当が大きい組、`g=3e38`。
  - MultiMargin p=2: 1 行 2 クラス・`x=[-1e38, 1e38]`・target=0・`w_y=1e-38`・margin=0・`g=1`（f64 VJP は有限だが f32 構造の `H` が overflow するため、総括判定で拒否されること）。
  - Cosine: `x1=x2=1e20` の行（f32 の二乗が inf）、零ベクトル行（`m=ε`）、`x=1e-30` の行（`ε/s²` の保護）、`y=-1` で `cos==margin`。
  - MultiLabelSoft: C=N=1・x=0・target=0.5・weight=1e30・`g=1e10`（二階が約 2.5e39。総括判定で拒否）。
  - MultiMargin p=1（重み付き）: x=0・target=0・weight=1e20・Sum・`g=1e20`（勾配が約 5e39。総括判定で拒否）。
  - Triplet: 差分 `1e20`、`p=1024` 相当、差分がちょうど `-eps` になるレーン、swap の同値、`d_an=inf` の側、p=2 で一部レーンだけ `u_i==0`（`norm'>0`）の行（二階の曲率が 0 に落ちないこと。混合二階の確認項目 `loss_class_mixed_second_derivatives` に含める）。
  - 全般: `g=[3e38]`・`g=-3e38`。
- 保証範囲は §27.3 の書き方に揃える。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上は対象外。

### 40.6 互換への影響

- **追加のみ**。`docs/api-compat-0.14.0-decision.md` §1.2 項目 3（`Err` が `Ok` になる受理範囲の拡大）にあたり、§8 の手順に当てはめても破壊的条件には当たらない。
- 型ごと: `Op`（`pub(crate)`）は payload を追加しない（再生に要る値は `tape.rs` の既存 payload に揃っている）。`AutodiffError` の variant は不変。オプション型（`CrossEntropyOptions`・`TripletMarginOptions`・`MultiMarginOptions`・`MultiLabelSoftMarginOptions`・`CtcLossOptions`）と `Reduction` は不変。公開シグネチャは不変。
- CtcLoss を対象外にした場合は現状のまま（`Err`）なので影響は無い。

### 40.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）。
- `compat-api-scope.md` 適用記録の文案（承認後の実装 PR で書く）: 「**適用記録（イシュー #3800・親 #3731。承認: <#3767 の回答 URL>）**: 損失のクラス軸系 6 variant を create_graph の対象にした。公開名の追加なし。」CtcLoss は「対象外に確定（承認 URL）」と「実装した場合」の 2 通りを書く。
- チェック欄:
  - [ ] `compat-api-scope.md`（承認後の実装 PR で行う）
  - [x] `docs/README.md` の索引
  - [x] 追跡表（`docs/compat-matrix-ari-tracker.md`）行 4 の設計記録の欄に本節を記入

### 40.8 ベンチと性能への影響

- 既定経路（forward・`Tape::backward`）は変わらない。`supports_create_graph` を呼ぶのは create_graph の入口だけ。
- 増えるのは create_graph 経路だけ。variant ごとに数〜二十数ノード、CEWO は子テープに `Softmax` が 1 つ増え、Cosine・Triplet は行ごとのスケール・ノルム合成が増える。マスクと総括判定のホスト走査は O(numel)。
- 既定経路に触れないので前後比較は不要と判断する。触れた場合は 5 回計測の中央値で比べ、判定規則を計測前に固定する。実機の値は未実測。

### 40.9 依存の追加の有無

- 追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` も無い（`docs/license-matrix.md` の更新は不要）。

### 40.10 方式と式（variant ごと）

記号: `x_m` 等は子テープ上の写し、`g` は子テープ上の upstream `Var`。R は公開メソッドへの自己再生（§21.1(2)。forward の検証を迂回しない）。V3 の値は 1 階のホスト関数（`grad.rs` の各 VJP、`eval/margin_focal_loss.rs`）を `pub(crate)` にして `push_v3`（`create_graph.rs`）で入れる。本体と数値は変えない。区分定数は V2 で作り（親の記録値からホストで 1 階と同じ f64 判定でマスクを作り `where_cond`）、`g.mul(0/1 定数)` は使わない（`inf·0=NaN` を避けるため）。

Mean の分母は variant ごとに違う。`loss_scale_bcast`（`create_graph.rs`）は `n: usize` しか取らない。

| variant | Mean の分母 |
|---|---|
| CEWO | 非 ignore サンプルの重み和 `W`（f64）。`loss_scale_bcast` は使えないので `g / const(W as f32)` の別ヘルパーを足す |
| Multi* 3 種 | 行数 N（`rows_cols`。rank 1 は 1） |
| Cosine・Triplet | 行数 n（`shape[0]`。rank 1 は 1） |

- **CrossEntropyLossWithOptions（V3 + V1 構造。`Softmax` に依存）**
  - R: `cross_entropy_loss_with(&targets, class_dim, reduction, &options)`。非既定オプションなので再生でも同じ variant が積まれる。
  - 構造: `dx = where(valid, s_b ⊙ (A_b ⊙ softmax(x_m, class_dim) − B), 0)`。`A = (1−ε)·w_t + (ε/C)·Σw`（サンプルごと）、`B_c = (1−ε)·w_t·δ_{c,t} + (ε/C)·w_c` はホスト定数（f64 で作り f32 へ）。`valid` は ignore でない行のマスク。
  - 早期 return（`Σw==0`、`Mean && W==0`）は定数ゼロの cgrad にする。1 階と同じく NaN を出さない。
  - `class_weight` を定数化しても二階は失われない（非追跡データのため）。V1 単独で REQ-2 比較にする案もある（論点 3）。
- **MultiMarginLoss（V3 + V2）**
  - `z_j = margin − x_y + x_j`。`x_y` は `gather(x_m, y)` を broadcast して作る。活性マスク `M = (j≠y ∧ z_j>0)` はホストで作る。
  - p=1: `dx = where(K≠0, s_b ⊙ const(K), 0)`（`K` は `w_y/C` の符号付き個数）。
  - p=2: `H = where(M, 2·Z, 0)`、`dx = s_b ⊙ c_w ⊙ where(onehot_y, −Sum(H, 1)_b, H)`（`c_w = w_y/C` は行定数）。二階は p=2 でだけ曲率を持ち、p=1 は `g` を経由する分だけ。
- **MultiLabelMarginLoss（V3 + V2）**: x について区分定数なので `dx = where(K≠0, s_b ⊙ const(K/C), 0)`。`K` は活性な (t, d) 組の符号付き個数で、重複 target は重複分だけ数える（1 階と同じ）。
- **MultiLabelSoftMarginLoss（V3 + V1）**: `dx = s_b ⊙ (const(w_c/C) ⊙ (Sigmoid(x_m) − t))`。掛ける順はこの括弧のとおりで、中間値が最終値を超えないようにする。
- **CosineEmbeddingLoss（V3 + V2 + S1 構造。2 入力）**
  - `coeff ∈ {−1, +1, 0}`（`y>0` → −1、`y<0 ∧ cos−margin>=0` → +1、それ以外 0）は V2。ホストで 1 階と同じ f64 の `cos` から判定する。
  - 行ごとのノルムを `Mul`・`Sum(dim)`・`Sqrt`・`Div` で組む。**`Op::VectorNorm` は使わない**（C 区分の fail-closed Op）。
  - `x²` は `1e20` で f32 の inf になるので §21.1(5) の S1 を使う。行ごとに `s_i = max(max|x_i|, √ε)` を 2 のべき乗へ切り上げ、`x/s` を作り、`ε` を `ε/s²` に変換する（ε=1e-12）。
  - 式: `dx1 = s_b·coeff/s1·(b'/denom' − cos·a'/m1')`。`dx2` も同形。1/s の掛け順は総括判定で確かめる。rank 1 は `[1, d]` へ reshape する。
- **TripletMarginLoss（V3 + V2 + S1 構造。3 入力）**
  - `v = a_m − p_m + eps`（an・pn も同形）。p ノルムは 1 階の `p_norm_f64` と同じスケール形 `mx·(Σ(|v|/mx)^p)^(1/p)` で組む。`mx` は行ごとの 2 のべき乗のホスト定数で、`Abs`・`PowScalar`・`Sum`・`Mul` を使う。勾配は `sign(u)·(|u|/norm')^(p−1)`。**p=2 は `u/norm'` で組む**（`sign(u)·(|u|/norm')` だと `Abs` の VJP が `u==0` で 0 になり、`norm'>0` の行で `u_i==0` のレーンの曲率 `1/norm'` が二階から消えるため。`Mul`・`Div` だけの式なので零点で曲率が保たれる）。p=1 の符号は V2 の定数、p≠2 の `u==0` は論点 5 のとおり。
  - V2 にするもの: `hinge_active`（`>=0`）、`an_coeff`（1／0／0.5。乗算でなく `where` で選び、0.5 の同値だけ非零定数を掛ける）、`norm==0`（PyTorch と同じく 0）、p=1 の符号。
  - 寄与は `da = g_ap − c_an·g_an`、`dp = −g_ap − c_pn·g_pn`、`dn = c_an·g_an + c_pn·g_pn`（1 階 VJP と同じ）。
  - `1<p<2` で `u==0` のレーンは二階が発散する（真値も特異）。推奨は総括判定で拒否（論点 5）。
- **CtcLoss（推奨: 対象外）**
  - 実装案 A: α／β を `Var` の合成で子テープに再生する。1 セルは 3 項以下の logaddexp と emission で、`Gather`・`Exp`・`Log`・`Add`・`ScalarBinary::Maximum`・`Where` は replayable。logaddexp は `m + Log(Exp(a−m)+Exp(b−m))`（m はホスト定数）で書ける。値は `ctc_loss_vjp` の V3、`γ = Exp(α+β+nll)` を構造にする。
  - 不採用の理由:
    1. `ctc_add_emission` の「−inf は加算相手を問わず支配する」規約と β の規約（`docs/autodiff-ctc-design.md` §2.4）が、合成では `−inf−(−inf)=NaN` を生む。到達不能セルごとに V2 マスクが要る。
    2. サンプルごとの `nll==+inf`・`zero_infinity`・NaN の分岐はホストの制御フローで、構造に写すと分岐ごとの定数化が要る。
    3. ノード数がセル単位で O(N·T·L') × 約 8（例: N=32・T=100・L'=50 で約 128 万ノード）。時刻ごとにベクトル化しても O(N·T) × 十数ノードで β 側で倍になる。上限なしの消費は A04／DoS の観点からも拒否理由になる。
    4. 1 階は f64 の α／β だが構造は f32 の対数空間になる。長い T で誤差が積み上がり、二階が REQ-2 に収まる保証が弱い。
    5. V4（専用の二階 VJP）は §4／§5 が退けている。
  - 補足: PyTorch が CTC の double backward を提供するかは**未確認**。実装判断の前に一次資料（derivatives.yaml）で確かめる。推測で事実化しない。
  - 対象外に決まった場合、#3801 は #3767 の回答 URL を設計記録・追跡表に書く docs のみの PR で閉じる。実装に決まった場合の段分けは 40.13。

### 40.11 閉包性と族間の依存

- 子テープへ積む Op: `Add`・`Mul`・`Sum`・`BroadcastTo`・`Reshape`・`Narrow`・`Concat`・`Contiguous`（`push_v3`）・`Where`・`Gather`・`Softmax`（#3077・V3）・`ScalarBinary`（Sub・Div・Maximum）・`ScalarUnary`（Neg・Abs・Sqrt・Sigmoid・PowScalar・Exp・Log）。基準時点で `true` であることを `supports_create_graph` で確かめた。実装前に origin/main で再確認する。
- C 区分の `VectorNorm`・`PNorm`・`LogSumExp`・`Max` は積まない。
- 依存は #3077（Softmax）→ CEWO の 1 本だけ（§21.4 の「#3077 → #3082(c)」と一致）。#3083(a) の `Gather` は実装済み。
- 孫テープでは 6 variant 自身が再生されるので、各 variant の `true` への反転は、その variant の cgrad と同じ PR で行う。

### 40.12 fail-closed・総括判定・GPU の forward

- 総括判定: §27.3 の `check_structure_stages`（`create_graph_norm.rs`）と同型の判定を、Cosine・Triplet（スケール・ノルム・`PowScalar`）と CEWO（大きな class_weight を含む定数）に置く。構造の各段・二階の cotangent × 微分係数の上界をホストが f64 で求め、`2^125` 以上か非有限なら拒否する。閾値と seed の前提は §27.3 と同じ。MultiLabelMargin は x について区分定数なので upstream の検査だけを適用する。**MultiLabelSoftMarginLoss（weight 有無とも）・MultiMarginLoss の p=1（重み付き）・p=2 は対象に含める**。MultiLabelSoft は x について線形でなく、曲率が `s_b·(w_c/C)·σ(1−σ)` になる。weight・upstream `g`・微分係数 `σ(1−σ)`・行数分母 `s_b` の積と、`Sigmoid(x)−t`・`const(w_c/C) ⊙ …`・`s_b ⊙ …` の各段の上界をホストが f64 で求め、同じ `2^125` 閾値で拒否する（反例: C=N=1・x=0・target=0.5・weight=1e30・`g=1e10` は二階が約 2.5e39 で f32 overflow）。MultiMargin の p=1 は `K`・`w_y/C`・`s_b`・`g` の積（反例: x=0・target=0・weight=1e20・Sum・`g=1e20` は勾配が約 5e39 で f32 overflow）を同様に段別で検査する。`H = 2·Z`、`Sum(H, 1)`、`c_w ⊙ …`、`s_b ⊙ …` の各段の上界をホストが f64 で求め、同じ `2^125` 閾値で拒否する。重み `w_y` を後から掛ける構造のため、f64 では有限（例: 1 行 2 クラス・`x=[-1e38, 1e38]`・target=0・`w_y=1e-38`・margin=0・`g=1` は VJP が約 `[-2, 2]`）でも f32 の `H` が約 4e38 で overflow する入力を、この段別の上界検査で拒否する（重みを先に掛ける演算順への組み替えは採らない。`Z` 自体が f32 を超えるため解決しない）。必須ベクトルにこの反例を加える。
- §21.6 の判定順・網羅 match・未知 variant を `false` に倒す規約は弱めない。CtcLoss は `false` のまま。
- GPU の forward: 7 Op はどれも全 backend でホストの `push_eager` で計算し、融合カーネルは無い。子テープの構造 Op（Softmax・pointwise・Sum）はデバイスで走る。よって #3857・#3859 が測るのは「デバイス→ホストの実体化を含む経路」で、カーネル間の parity ではない。GPU カーネルは新設しない。値は未実測。

### 40.13 実装の段分け（Phase 5・2h 単位）

- #3800:
  1. CEWO（W 分母のスケールヘルパー・早期 return・Softmax 依存）
  2. MultiMargin + MultiLabelMargin + MultiLabelSoftMargin（行数の分母・V2 マスク）
  3. CosineEmbedding（S1 の行スケール・ε 保護・総括判定・混合二階）
  4. TripletMargin（スケール形 p ノルム・swap・`1<p<2` の扱い・3 入力の混合二階）
  - 各段で 40.4 の該当行と facade テストを足す。
- #3801（実装に決まった場合だけ）: ① α の合成 → ② β と γ の合成 → ③ 分岐の V2 化・ノード数上限の拒否・テスト。
- 実機は #3857・#3859 に任せる。

### 40.14 セキュリティ観点

- A03: forward の検証を通った値だけが届く。新しい確保はマスクと O(numel) の f64 一時領域に限る。
- A04: 拒否時は子テープを空に保つ。CtcLoss を対象外にする理由の 1 つは上限なしのノード生成（DoS）を避けること。
- A06: 依存を追加しない。A08: 総括判定と網羅 match を迂回する経路を作らない。
- 秘密情報・実機のホスト名・個人のパスは書かない。

### 40.15 スコープ外・Closes／Refs

- スコープ外: §39 の 9 variant（#3730）、他の B 区分（#3729・#3732〜#3735）、C 区分の `VectorNorm` 等（#3725）、`Reduction::None` の追加（公開 API の変更。§26.3）、f64 テープ（#3722）、GPU 実機 parity（#3857・#3859）、測り方（#3739）。
- 本 PR は `Closes #3731`、`Refs #3800 #3801 #3767 #3719`。

### 40.16 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. 6 variant の採否 | 実装する／対象外 | 実装する | 実装へ進めず fail-closed を維持 |
| 2. CtcLoss の採否 | 対象外（恒久 fail-closed）／α・β の `Var` 合成で実装／V4 | 対象外 | 同上 |
| 3. CEWO の方式 | V3（1 階 bit 一致）／V1 単独（REQ-2 比較） | V3 | 同上 |
| 4. Cosine・Triplet のノルム構造 | S1（行ごとの 2 のべき乗スケール＋総括判定）／S2（統計量をホスト定数化し解析式） | S1 | 同上 |
| 5. Triplet の `1<p<2`・`u==0` | 総括判定で拒否／V2 で 1 階の値を写す | 拒否 | 同上 |
| 6. hinge 境界 | 1 階の規則を継承（Multi* は `z>0` 厳密、Cosine・Triplet は `>=0`。不揃いは既存規則の引き継ぎで本設計が作るものではない）／揃える（1 階の変更になるため別承認） | 継承 | 同上 |
| 7. 非有限の入力 | §33.14 論点 3 と同じ（NaN は伝播し ±inf は拒否）／全部拒否 | §33 と同じ | 同上 |
| 8. GPU parity の判定方式 | #3739 に従う（tolerance は変えない）／別方式 | #3739 | 同上 |
| 9. 隣接見本 | `Op::Custom`／`CtcLoss` | `Op::Custom` | 同上 |

### 40.17 変えていないもの

- コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 41. 設計記録（イシュー #3732・親 #3719。create_graph の B 区分・IndexedScatterReduce・Cumprod・Logcumsumexp）

### 41.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えず、`supports_create_graph` もまだ `true` にしない
- **基準**: `origin/main` の `3f974d9b1`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: 3 variant。`IndexedScatterReduce`（`crates/autodiff/src/tape.rs:1163`）・`Cumprod`（`tape.rs:1222`）・`Logcumsumexp`（`tape.rs:1282`）。3 つとも `supports_create_graph` の網羅 match の false 側（`tape.rs:2653`・`:2662`・`:2663`）にあり、§25.1 の表で「fail-closed のまま」と記録された。理由は、prod／amax／amin のタイ規則を持つ入力依存のホストカーネル、`WideFloat` を使う Horner 型の再帰、prefix の `exp` で起きる中間 overflow の 3 つ
- **根拠**: §21.1（V1〜V3・S1・閉包性）、§21.3 の #3083、§21.6（fail-closed 契約）、§25（索引・累積族の第 1 弾）、§27.3・§31 Det（総括判定）。ルート #3711 の「実装を既定に設計する」趣旨は設計方針の根拠であり、承認ではない
- **後続**: 実装は #3802（IndexedScatterReduce）と #3803（Cumprod・Logcumsumexp）、承認は #3767、実機 parity は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **推奨**: **3 variant とも実装する**。`IndexedScatterReduce` の `Prod` は、§41.10 の区分つき scan を条件とする。理由は次の 3 つ
  1. 3 つとも 1 階の値は既存のホスト関数（f64／`WideFloat`／(仮数, 指数)）で決まる。V3 でそのまま値に使えるので、`cg.grad` は CPU で 1 階と bit 同一になる
  2. 構造は replayable な Op（`Narrow`・`Concat`・`Mul`・`Add`・`Exp`・`Where`・`Gather`・`Scatter`・`Div`）の合成で書ける
  3. 累積積・累積 logsumexp・scatter_reduce は系列モデル・生存解析・グラフ集約で使われ、HVP や勾配ペナルティが拒否されると実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 3 variant とも実装する | 該当 Op を含むグラフで `hvp`・`jvp`・`jacfwd`・`jvp_create_graph` が使える | 実装と保守の費用。scan 補助と総括判定の追加 |
| B | `Prod` だけ mode 単位で fail-closed にする | `Prod` 専用の区分つき scan が要らなくなる | `scatter_reduce(Prod)` で高階変換が使えない |
| C | 3 つとも対象外にし、fail-closed を恒久契約にする | 費用ゼロ | 上記の用途で高階変換が使えないまま残る |

### 41.1 公開形

該当なし。公開名は増えない。`Tape::backward_create_graph`・`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` は公開済みで、受理する Op の範囲が広がるだけである。forward の公開面も既にあり形は変えない: `Var::cumprod`（`crates/autodiff/src/var.rs:2160`）・`Var::logcumsumexp`（`var.rs:5198`）・`Var::scatter_reduce`（`var.rs:5339`）・`ScatterReduceMode` の再エクスポート（`crates/facade/src/lib.rs:320`）。

`crates/facade/tests/api_surface.rs` には、この 3 Op の create_graph を対象にした否定ガードも保留 doctest ガードも無く、反転するものは無い。forward の公開形を固定するガード群（`cumulative_ops_hold_doctest_*`・`facade_does_not_reexport_or_declare_cumulative_ops`・`indexed_update_ops_hold_doctest_*` 等）は create_graph と無関係なので残す。`indexed_update_ops.rs` のモジュール doc に残る「facade 非公開（保留）」の記述は古いので、更新を実装 PR の作業に含める。実装 PR（#3802・#3803）で変える箇所:

- `supports_create_graph` の網羅 match で 3 variant を true 側へ移す。ワイルドカードは足さない
- `create_graph.rs:69-70` のモジュール doc の「対象外」列挙、`tape.rs:2502`・`:2568` の doc とコメント、`tape.rs` の 3 variant の「高階微分非対応」の doc（`OrderSelect` 等が「`Op::Logcumsumexp` と同じ分類」と参照する `tape.rs:1301`・`:1313` は意味が変わらないよう直す）
- `cumulative_ops.rs:34`・`indexed_update_ops.rs:40` のモジュール doc
- facade の rustdoc にある「§21.2・§22〜§31」（`crates/facade/src/lib.rs` の 6 か所）に §41 を加える
- §25.1 の表の更新（本 PR では既存節の本文を書き換えない。実装 PR の作業）

### 41.2 rustdoc と doctest

- 新しい公開 API が無いので必須の doctest は無い。任意で facade の `hvp` か `backward_create_graph` に、CPU だけで通る `cumprod` の HVP 例を 1 つ足せる。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らず、ランタイムの `Err(AutodiffError::Backward(_))` 一致と `child.is_empty()` で確かめる

### 41.3 エラー型

新しい variant は足さず `AutodiffError::Backward(String)` に統一する。拒否するもの:

- 総括判定（§41.12）で外れた入力
- 非有限の upstream と ±inf の入力（§33.14 の論点 3 と同じ規則。NaN は伝播させる）
- 未知の `ScatterReduceMode`。`#[non_exhaustive]`（`crates/tensor-core/src/indexed_update.rs:56`）なので、§25.2 の未知 `ScatterReduce` と同じく `validate_ancestors` が子テープへ書く前に拒否する
- `Prod` を対象外とする回答が #3767 で出た場合の、mode 単位の拒否

検証順: 判定は子テープへ書く前（`validate_ancestors` か cgrad 構築の冒頭）に行う。拒否したら `Tape::backward_create_graph` のロールバックで `child` を空に戻し、再試行できるようにする（§27.3 と同じ）。shape・`dim`・`index` の範囲は forward 側の検査（`cumulative_layout`・`scatter_reduce_layout`）を通ったものだけが届く。本番経路で `unwrap`／`expect` は使わない。

### 41.4 テスト計画

新規の `crates/autodiff/tests/create_graph_index_cum_b.rs`（仮名）に置く。実測欄はすべて「未実測」。

| 受け入れ基準 | テスト名（案） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 1 階が素の `backward` と bit 同一で、`cg.grad` が CPU で 1 階と bit 同一（V3） | `index_cum_b_first_order_bit_identical_and_cgrad_bit_identical` | CI | - | - | - |
| ヘッシアンが有限差分と一致する。Cumprod は零が 0／1／2 個・`dim` が 0・最終軸・rank 3 の中間軸、Logcumsumexp は広い値域、scatter_reduce は 5 mode × `include_self` × 重複索引。Amax／Amin はタイを含まない入力に限る。loss は §25.4 と同じ `y³⊙c` | `index_cum_b_hessian_matches_finite_difference` | CI | - | - | - |
| 零を含む Cumprod の混合二階項 `H[j,z]`（`j>z`、`z` は最初の零）が有限差分と一致する（除算形を退けた根拠の回帰。§41.10） | `cumprod_mixed_hessian_after_first_zero_matches_finite_difference` | CI | - | - | - |
| `jvp_create_graph` で孫テープに再生した結果が、独立に求めた方向微分と一致する | `index_cum_b_grandchild_replay_matches_directional_derivative` | CI | - | - | - |
| 必須ベクトル（§41.5）が 3 段（1 階・`cg.grad`・孫テープ）のすべてで有限か、拒否されて `child` が空である | `index_cum_b_mandatory_vectors_finite_or_rejected_in_three_stages` | CI | - | - | - |
| Amax／Amin のタイで、1 階の均等分配（`ties` で割る）に bit で一致する。NaN の結果では勾配 0 で、`g` への二階の微分も NaN にならず有限（`ties_safe`）。触れられていない位置の `d_input` は 1 階と同じく `g` の素通しで、ヘッシアンが有限差分と一致する | `scatter_reduce_extremum_ties_follow_first_order_rule` | CI | - | - | - |
| 安全でない入力の拒否・`child` が空・再試行できる（未知 mode を含む） | `index_cum_b_unsafe_inputs_rejected_child_empty_and_retry` | CI | - | - | - |
| 空テンソルで全ゼロ | `index_cum_b_empty_tensor_returns_zeros` | CI | - | - | - |
| 隣接 Op（`Op::Custom`）が fail-closed のまま | `index_cum_b_neighbouring_unsupported_op_stays_fail_closed` | CI | - | - | - |
| scan 補助（§41.10）の構造値がホストの逐次計算と REQ-2 で一致し、段数が `⌈log2 n⌉` である | 内部単体テスト `scan_structure_matches_sequential_host` | CI | - | - | - |
| facade 経由（`cumprod`・`logcumsumexp`・`scatter_reduce`） | `crates/facade/tests/create_graph_facade.rs` に `*_create_graph_via_facade` を追加 | CI | - | - | - |
| CUDA／Metal の parity。Cumprod は GPU カーネルを通る経路、残る 2 つはホスト実体化を含む経路（§41.12） | `create_graph_index_cum_b_cuda_parity`／`create_graph_index_cum_b_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場と名前は #3776・#3777 の確定まで仮。測り方は #3739 に従う | `#[ignore]` | 未実測 | 未実測 | 対象外（全面フォールバック） |

**差し替える既存テスト**（#3802・#3803 の作業。3 variant が true になると壊れる。先に入る PR が自分に関係するものを差し替える）:

1. `crates/autodiff/tests/create_graph.rs:3982` の `create_graph_rejects_unsupported_op_cumprod`: 拒否の見本を恒等の `Op::Custom`（cumsum の下流）へ替え、名前も直す。基準テスト `:749` の `create_graph_rejects_unsupported_op_custom` と重複するなら削除
2. `create_graph.rs:3993` の `create_graph_rejects_gather_mixed_with_unsupported_op_and_keeps_child_empty`: 隣接見本の `cumprod` を `Op::Custom` へ
3. `create_graph.rs:5139` の `create_graph_rejects_pad_mask_mixed_with_unsupported_op_and_keeps_child_empty`: 同じく `Op::Custom` へ
4. `crates/autodiff/src/tape.rs` の `index_cumulative_family_supports_create_graph`（`:5457` 付近）: `rejected` 側の 3 件を `supported` 側へ移し、`rejected` は `Op::Custom` 系にする
5. `crates/autodiff/tests/cumulative_parity.rs:660` の `create_graph_is_a_typed_error_not_a_panic`（logcumsumexp）: 正の受理テスト、または ±inf 入力の型付き拒否テストに替える
6. `crates/autodiff/tests/indexed_update_parity.rs:814` の同名テスト（scatter_reduce `Sum`）: 同様に替える

あわせて `create_graph.rs:2039`・`:3512` の「fail-closed のまま: IndexedScatterReduce・Cumprod・Logcumsumexp」のコメントを直す。隣接見本に `Op::Custom` を使うのは、§21.6・§32 が基準テストに使う恒久的な対象外だからである。実機での実行は #3857・#3859 が担い、Linux や開発機の代替値で pass にしない。

### 41.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない（作るなら実機の実測値に限り、所有者承認が要る）
- 1 階は構造上 bit 同一（§21.1(1)）。`cg.grad` は V3 で値を入れるので CPU では 1 階と bit 同一。Logcumsumexp の値は libm の `exp`／`ln_1p` に依存するため、bit 同一は同じホストの中に限り、backend 間は REQ-2 で比べる（`crates/tensor-core/src/cumulative.rs` の冒頭 doc と同じ扱い）
- f64／`WideFloat` の契約は V3 の値の側で守る。構造側の f32 合成は値を決めない。FMA 契約には触れず `mul_add` は使わない
- **必須ベクトル**（3 段すべてで有限かつ一致するか、総括判定で拒否されて `child` が空になることを固定する）:
  - Cumprod（受理されて有限）: `[1e-30, 1e-30, 1e30]`（`backward.rs:2218` の underflow 回帰。scan の中間値が有限であることを §41.10 の計算例で示す）、零が 0／1／2 個の場合（`backward.rs:2295`〜`:2334`）
  - Cumprod（拒否されて `child` が空）: `backward.rs:2382`（1e30 の連続と零）、`:2418`（複数の零と overflow）、`:2469`（`[0]+[2^-100]×11+[2^100]×11`。suffix 積が f32 で発散）、`:2529`（大きい値から小さい値へ）。1 階はこれらでも有限のまま変わらない
  - Logcumsumexp: 広い値域 `x=[-1000, 1000]`（素朴な合成 `exp(x)⊙revcumsum(g⊙exp(-out))` では overflow する反例）、`x=[-100, -100, 80]`、一定の lane、大きな共通オフセット（`x=[1e8, 1e8]`・`g=[0,1]`、`x=[1e8, 1e8+1, 1e8]`。f32 丸めで `c` が 1 に潰れ、参照約 0.5 と食い違うので拒否されて `child` が空になることを固定する。オフセットが無い同形の入力 `x=[0, 0]` は受理され対角ヘッシアンが有限差分と一致することも対で固定する）、`g=3e38`、`g=[3e38,-3e38]`
  - scatter_reduce: `Prod` は零を含む位置・寄与の積が f32 で overflow する組（例 `[1e30, 1e30]`）・`include_self` の自己寄与、`Amax`／`Amin` はタイと NaN、`Mean` は寄与数が大きい位置、全般で `g=3e38`
- 保証範囲は §27.3 と同じ。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上は対象外
- **既知の差**:
  1. Amax／Amin はタイの点で微分不能。二階は 1 階と同じ均等分配の劣勾配に従い、有限差分では検証しない
  2. Logcumsumexp の係数 `exp(out[j]-out[j+1])` が f32 で 0 に underflow するレーンの寄与は、`|T|` を上限とする絶対誤差に収まる。これは「ゼロ化の食い違い」として拒否には数えない

### 41.6 互換への影響

追加のみ。`api-compat-0.14.0-decision.md` §8 の手順で判定する。触れる型は `Op`（`pub(crate)`）だけで payload は足さない（再生に要る値は `tape.rs:1163`・`:1222`・`:1282` の payload に揃っている）。`AutodiffError` の variant・公開シグネチャ・`ScatterReduceMode` は変えない。以前は `Err` だった入力が `Ok` になるのは受理範囲の拡大であり、破壊的条件には当たらない。

### 41.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` への適用記録は、#3767 の承認後に実装 PR で書く。文案: `**適用記録（イシュー #3802／#3803・親 #3732。承認: <#3767 の回答 URL>）**: IndexedScatterReduce・Cumprod・Logcumsumexp を create_graph の対象にした。公開名の追加なし。`
- チェックリスト: `[ ]` compat-api-scope（承認後の PR で行う）、`[x]` `docs/README.md` の索引、`[x]` 追跡表（`docs/compat-matrix-ari-tracker.md`）の項目 4

### 41.8 ベンチと性能への影響

既定経路（forward・`Tape::backward`・GPU の cumprod カーネル）は変わらない。`supports_create_graph` は create_graph の入口でしか呼ばれない。create_graph 経路で増えるのは、scan の `⌈log2 n⌉` 段 × 段ごとの数ノード（各ノードは numel の大きさ）・総括判定のホスト走査 O(numel log n)・`Prod` の並べ替え O(N log N)。既定経路に触れないので前後比較は不要と判断する。実装で触れた場合は 5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測。

### 41.9 依存の追加の有無

追加なし。許容 12 区分・禁止リストとの照合でも変化はない。新しい `unsafe` もない。`docs/license-matrix.md` の更新も不要。

### 41.10 方式と式（variant ごと）

記号: `x_m`・`s_m`・`in_m` は子テープ上の写し、`g` は子テープの `Var`。V3 の値は 1 階のホスト関数を `pub(crate)` にして `push_v3`（`create_graph.rs:986`）で入れる（本体と数値は変えない）。区分定数は V2 で扱う。親の記録値からホストでマスクを作り `where_cond` で選ぶ。`g.mul(0/1 定数)` は使わない。

**共通の部品: replayable な scan 補助**（`create_graph/` 配下の新しいサブモジュール。実装時に決める）

- 線形再帰 `S[a] = b[a] + A[a]·S[a+1]`（末尾は `S[n-1]=b[n-1]`）を Hillis–Steele 型で `⌈log2 n⌉` 段に展開する。段 `l` の更新は `S[a] += A[a]·S[a+2^l]`、`A[a] *= A[a+2^l]`。端は `Concat` で 0 を詰める
- 使う Op は `Narrow`・`Concat`・`Mul`・`Add` だけで、すべて true（`tape.rs:2526` 付近）。`dim` 以外の軸を lane としてまとめてベクトル化する
- 区分つきの変種は、ホストで作る区切りマスクを `where_cond` で入れ、区間をまたぐ係数を 0 にする
- 逐次ループの展開（ノード数 O(n)）と O(n²) の行列形は、ノード数とメモリの点で退ける

**Cumprod（V3 + scan）**

- R: `Var::cumprod(dim)`。CPU・CUDA（`crates/backend-cuda/src/ops.rs:6152`）・Metal（`crates/backend-metal/src/ops.rs:4991`）の forward カーネルを通る
- 1 階: `d_x[a] = L[a]·S[a]`。`L` は排他的 prefix 積、`S[a] = g[a] + x[a+1]·S[a+1]`（`crates/autodiff/src/grad.rs:7458` の `cumprod_vjp_along`、`WideFloat`）
- 構造: `S` は scan 補助に `b=g`、`A[a]=x_m[a+1]`（`A[n-1]=0`）を渡して求める。`L` は `Concat([1], Narrow(y_m, 0, n-1))`（`y_m` は replay の出力）か、同じ scan の乗算版とする。どちらにするかは実装で決め、総括判定の対象段に含める
- 除算を使わない多項式の合成なので、零が何個あっても一階・二階とも厳密
- **除算形と最初の零のマスク（PyTorch 型）を退ける理由**: `x=[2,0,3]`・`g=[0,0,1]`（`f=x0·x1·x2`）では真の `∂d_x2/∂x1 = x0 = 2` だが、`j>z` の勾配を定数 0 にする構造ではこれが 0 になり、ヘッシアンが非対称になって有限差分と一致しない
- 値: `cumprod_vjp_along` を `pub(crate)` にして `push_v3` で入れる
- 計算例 `[1e-30,1e-30,1e30]`・`g=1`: 段 0 で `S=[1,1e30,1]`・`A=[1,0,0]`、段 1 で `S[0]=2`。中間値はすべて有限

**Logcumsumexp（V3 + 係数が [0,1] の再帰 scan）**

- R: `Var::logcumsumexp(dim)`（`var.rs:5198`）。forward は CPU カーネルのみで、GPU はホストへフォールバック
- 1 階は `crates/tensor-core/src/cumulative.rs:252` の `logcumsumexp_vjp_host`: `T[j] = g[j] + exp(out[j]-out[j+1])·T[j+1]`、`d_x[j] = exp(x[j]-out[j])·T[j]`
- 構造: `c = Exp(Narrow(out_m,0,n-1) - Narrow(out_m,1,n-1))`、`w = Exp(x_m - out_m)`。`T` は scan 補助（`b=g`、`A=c`）で求め、`d_x = w⊙T`
- `out` は lane ごとに単調非減少で `x[j] ≤ out[j]` が成り立つ。丸めは単調なので f32 の replay 値でもこの関係は保たれる。したがって `exp` の引数は常に 0 以下で、係数は [0,1] に収まり overflow しない。`|T| ≤ Σ|g|`
- 素朴な合成 `exp(x)⊙revcumsum(g⊙exp(-out))` と lane 一律のシフト（S1）は、広い値域で overflow や 0 への丸めが起きるので退ける（`x=[-1000,1000]`）
- **丸め済み `out_m` から係数を作る限界（案 2: 拒否条件で閉じる）**: 構造の `c` は f32 に丸めた replay 出力 `out_m` の差から作るので、大きな共通オフセットがあると差が失われる。`x=[1e8,1e8]`・`g=[0,1]` では replay の `out_m` が両段とも `1e8` になり `c=1`・`w=1` となる。一方 1 階の `logcumsumexp_vjp_host` は f64 の prefix を再計算するので対応する重みは約 0.5 で、V3 で勾配値を直しても構造の微分は直らず、対角ヘッシアンが約 0.25 のところ約 0.5 になる。全段が有限かつ `2^125` 未満なので既存の「非有限・`2^125` 以上」の拒否では防げない。安定化した差分から係数を作る案（lane の最大値を引く等）は、`out` 自体の f32 丸めが残り、広い値域の反例で S1 と同じ問題に戻るため採らない。代わりに §41.12 の総括判定へ「係数の食い違い」（REQ-2 の複合判定を係数と Hessian の両方に適用）を加えて拒否する
- 値は `logcumsumexp_vjp_host` を `push_v3` で入れる

**IndexedScatterReduce（mode ごと）**

- R: `Var::scatter_reduce(dim, index, src, mode, include_self)`（`var.rs:5339`）。forward は CPU のみで、GPU はホストへフォールバック
- 値は `crates/tensor-core/src/indexed_update.rs:326` の `scatter_reduce_vjp_host` を `push_v3` で入れる（2 出力）
- **未タッチ位置の素通し（全 mode 共通）**: 1 階の `scatter_reduce_vjp_host`（`indexed_update.rs:326` 以降）は、src が一度も書かない位置 `q`（`cnt[q]==0`）の `d_input[q]` を mode によらず上流 `g[q]` で初期化する。V2 の `d_input` もこの恒等経路を構造として持つ。ホストで「触れられた位置」のマスク `touched` を作り、`d_input = where(touched, d_touched, g)` と組む（`d_touched` は下の mode ごとの式）。素通しの枝は `g` そのものなので、二階では `g` を経由する分だけ曲率が流れ、欠くと Hessian が 0 に潰れて有限差分と合わない。`Sum` の `where(触れられた位置, 0, g)` はこの形の特殊例で、`Mean`・`Amax`／`Amin`・`Prod` も同じ形に揃える
- `Sum`（V1 + V2）: `d_src = Gather(g, dim, index)`。`d_input` は `include_self` なら `g`、そうでなければ `where(触れられた位置, 0, g)`
- `Mean`（V1 + V2）: `d_src = Gather(g)/m`。`m` は位置ごとの寄与数（`include_self` の自己寄与を含む）をホストの定数として src の位置へ写したもの。`d_input` は触れられた位置で `g/(cnt+1)`（`include_self` のとき）か 0、触れられていない位置は `g` の素通し
- `Amax`／`Amin`（V2）: forward の値の選択は「先勝ち」だが、1 階の VJP は結果と等しい寄与の数 `ties` で**均等に分ける**（`indexed_update.rs:449` 以降）。V2 のマスクは forward の先勝ちではなくこの VJP の規則を写す（§21.1(3) の「先勝ちタイ」との違い）。マスク `sel` は親の記録値を使い、1 階と同じ f32 の比較でホストで作る。`d_src = where(sel, Gather(g)/ties_safe, 0)`、`d_input` の触れられた位置も同様（`include_self` のときのみ。そうでなければ 0）で、触れられていない位置は上の素通し。**分母はホストで `ties_safe = max(ties, 1)` に置き換えてから `Div` に渡す**。`ties=0`（NaN の結果）の位置は `sel` が false なので `where` が 0 を選ぶが、`Div` ノード自体は選ばれない枝でも実行される。分母が 0 のままだと `g/0` が非有限になり、`Where` から 0 が渡る逆伝播で `Div` が 0/0 や 0×inf を作って `g` への微分が NaN になる（`jvp_create_graph` など他経路にも波及する）。`max(ties,1)` なら選ばれない枝も有限で、勾配は 0・`g` への微分も 0 になり、1 階が `ties>0` のときだけ除算する（`indexed_update.rs` の `ties[q] > 0` 判定）のと同じ安全性を合成表現でも保つ。NaN の結果では勾配 0。値について二階は 0 で、曲率は `g` を経由する分しか流れない
- `Prod`（V3 + 区分つき scan）: ホストで、寄与を出力位置ごとに走査順に並べる。自己寄与は末尾に置き 1 階と同じ並びにする。その置換を `Gather` で写し、区分つき scan で排他的 prefix 積と suffix 積を作る。`excl = prefix⊙suffix`、`d = Gather(g)⊙excl` とし、逆置換で src と input へ戻す。零と inf を含んでも除算を使わないので二階まで厳密。除算形を退ける理由は Cumprod と同じ。中間積の overflow は総括判定で拒否し、1 階の (仮数, 指数) の値は影響を受けない。scan 補助（#3803 の ①）に依存するので、#3802 の `Prod` は #3803 の ① の後に置く

### 41.11 閉包性と族間の依存

- 子テープへ積む Op は `Narrow`・`Concat`・`Mul`・`Add`・`Sub`・`Div`・`Exp`・`Where`・`Gather`・`Scatter{Add}`・`BroadcastTo`・`Contiguous`（`push_v3`）。基準時点で true であることを確かめた。`ScalarUnary`／`ScalarBinary` は `scalar_unary_replayable`（`create_graph.rs:145`）・`scalar_binary_replayable`（`:180`）で判定する
- 孫テープの再生では写しの forward が再生されるので、3 variant 自身が true であることが要る。scan 補助は他の族に依存しない（`Gather`／`Scatter` は §25 で対象済み）
- 族内の順序: #3803 の ①（scan 補助・Logcumsumexp）→ ②（Cumprod）。#3802 の ①（Sum・Mean・Amax・Amin）は独立に進められ、#3802 の ②（Prod）は #3803 の ① の後

### 41.12 fail-closed・総括判定・GPU の forward

- **総括判定**: `check_structure_stages`（`crates/autodiff/src/create_graph_norm.rs:338`）と同型の判定を置く。ホストは構造の各段（replay の出力・scan の各段の `S` と `A`・最終値）を同じ f32 の演算で再計算し、f64／`WideFloat`／(仮数, 指数) の参照と比べる。二階の逆伝播の「cotangent × 微分係数」の上界も f64 で求める。非有限の食い違いがあるか `2^125` 以上の段があれば拒否する。閾値と seed の前提は §27.3 と同じ。**Logcumsumexp の係数の食い違い**: 各段 `j` で、replay の f32 の `c[j]` と、f64 の prefix から求めた参照係数 `exp(out64[j]-out64[j+1])` を、REQ-2 の統一複合判定（相対誤差 `1e-3` 未満 または 絶対誤差 `1e-5` 未満。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD` を再利用し、新しい許容誤差や絶対カットオフは作らない）で比べ、外れたら拒否する。係数 `c` は二階で cotangent に掛かる微分係数なので、係数の誤差は Hessian へそのまま入る（対角が約 0.25 のような小さい値では、絶対 `1e-3` の係数誤差でも REQ-2 を外す）。このため係数の判定に加え、**Hessian 側の判定**として「cotangent × 係数」の各項（f64 の参照との比較）にも同じ複合判定を適用し、どちらかが外れたら拒否する。反例の確認（共有オフセットの中間帯）: `x=[5e4,5e4]` では `5e4` が `[2^15, 2^16)` にあり f32 の ulp は `2^-8`（約 `3.9e-3`）。replay の `out_m[1]=fl(5e4+ln2)` は `ln2*256≈177.45` から 177 に丸まり、`out_m[0]-out_m[1]=-177/256≈-0.69141`（真値 `-0.69315`）、`c[0]=exp(-0.69141)≈0.50087`（参照 0.5）となる。絶対誤差は約 `8.7e-4` で旧案の絶対 `1e-3` カットオフでは通ってしまうが、相対誤差は約 `1.7e-3`（`1e-3` 以上）かつ絶対誤差も `1e-5` 以上なので複合判定で拒否される。`4e4`〜`6e4` の共有オフセットは同じ ulp（`2^-8`）帯で、係数の丸めが `1e-3` 相対を超える段は同様に拒否され、通る段も Hessian 側の複合判定を満たすことが拒否条件の定義から保証される（「係数が通って Hessian が落ちる」組合せは作らない）。`c` が f32 で 0 に underflow する段は参照も 0 に近く、絶対誤差 `1e-5` 未満の既存の救済で通る（絶対比較ではなく REQ-2 の絶対誤差による救済が理由）ので §41.5 の既知の差に収まる。`x=[1e8,1e8]`・`g=[0,1]` は `c=1` と参照約 0.5 で食い違い、拒否されて `child` が空になる。Logcumsumexp の係数の underflow は §41.5 の理由で拒否条件に数えない
- **入口での拒否**: 非有限の upstream と ±inf の入力は拒否し、NaN は伝播させる（§33.14 の論点 3）。§21.6 の判定順・網羅 match・未知 variant を false にする規約は弱めない
- **GPU の forward**: Cumprod には CUDA と Metal（soft-f64 モデル `crates/backend-metal/src/scan_model.rs`）のカーネルがあり、子テープでの replay もそのカーネルを通る。#3857・#3859 はカーネルを含む経路を測る。Logcumsumexp と IndexedScatterReduce はどの GPU backend でもホストへフォールバックする（`crates/tensor-core/src/backend_ops.rs:2615`・`:3482` の既定は `Unsupported`）ので、測るのはデバイスからホストへの実体化を含む経路で、カーネル間の parity ではない。ROCm は全面フォールバック。GPU カーネルは新設しない。値は未実測

### 41.13 実装の段分け（Phase 5・2h 単位）

- #3803: ① scan 補助と Logcumsumexp（V3・再帰 scan・総括判定・`cumulative_parity.rs:660` の差し替え）、② Cumprod（V3・scan・零が 0／1／2 個・`H[j,z]` の回帰・既存テスト 1〜4 の差し替え）
- #3802: ① Sum・Mean・Amax・Amin（V1／V2・タイ・未知 mode の拒否・`indexed_update_parity.rs:814` の差し替え）、② Prod（区分つき scan。#3803 の ① の後）
- 各段で §41.4 の該当行と facade のテストを足す。実機の実行は #3857・#3859 に任せる

### 41.14 セキュリティ観点

- A03: forward の検証を通った shape・`dim`・`index` だけが届く。新しく確保するのはマスク・置換・O(numel log n) の f32／f64 の一時領域に限り、`Prod` の並べ替えでは確保の前に `checked_mul` で要素数を検査する
- A04: 拒否時は子テープを空に保ち、fail-closed を維持する
- A06: 依存を追加しない
- A08: 総括判定と網羅 match を迂回する経路を作らない
- 秘密情報・ホスト名・個人のパスは書かない

### 41.15 スコープ外・Closes／Refs

- スコープ外: 他の B 区分（#3729・#3730・#3731・#3733〜#3735）、Embedding の `padding_idx`（#3738）、f64 テープの create_graph、GPU カーネルの新設、実機 parity（#3857・#3859）と測り方（#3739）。新しい issue は承認なしに起票しない
- PR 本文には `Closes #3732` と `Refs #3802 #3803 #3767 #3719` を書く

### 41.16 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 3 variant を採るか | 実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（fail-closed を維持） |
| 2. 値の方式 | V3（1 階と bit 同一）／V1（f32 合成で REQ-2） | V3 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 3. Cumprod の構造 | 除算を使わない scan／除算形と最初の零のマスク（PyTorch 型。二階が不正確） | scan | 確認があるまで実装へ進めない（fail-closed を維持） |
| 4. Logcumsumexp の構造 | 係数が [0,1] の再帰 scan／対数領域の自己 replay で符号を分ける案／チャンク分割の案 | 再帰 scan | 確認があるまで実装へ進めない（fail-closed を維持） |
| 5. `Prod` | 区分つき scan で実装する／mode 単位で fail-closed にする | 実装する（#3803 の ① の後） | 確認があるまで実装へ進めない（fail-closed を維持） |
| 6. Amax／Amin のタイの二階 | 1 階の均等分配に従う（PyTorch と同じ）／先勝ちに寄せる | 均等分配 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 7. 総括判定で外れた入力（Cumprod の suffix 積の発散など） | 型付きで拒否する／S2（ホスト値の定数ノード） | 拒否 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 8. 非有限の入力 | §33.14 の論点 3 と同じ規則／すべて拒否 | §33 と同じ規則 | 確認があるまで実装へ進めない（fail-closed を維持） |
| 9. GPU parity の判定方式 | #3739 に従う／別の方式 | #3739 に従う | 確認があるまで実装へ進めない（fail-closed を維持） |
| 10. 隣接見本 | `Op::Custom`／他の fail-closed の Op | `Op::Custom` | 確認があるまで実装へ進めない（fail-closed を維持） |

### 41.17 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 42. 設計記録（イシュー #3733・親 #3719。create_graph の B 区分・Stft・Istft）

### 42.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えない
- 承認の転記（実装 PR #3804 が行う）: 所有者の回答 <https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013>（2026-11-01）に「B 区分: Op ごとの範囲の絞り込みを含め、§38〜§44 の推奨どおり実装する」とあり、§31.5 の 3 は「§42 で扱う」とされた。§42.14 の点 1〜6 を推奨どおり承認と読む。上の「承認は #3767 の回答待ち」「何も承認しない」は本節の初版時点の記述で、本行で承認済みに更新する（既存の文は書き換えない）。実装記録は §63
- **基準**: `origin/main` の `839a88f6d`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: `Stft`・`Istft` の 2 Op。§21.2 は B 区分の #3086 族に置いたが、§31.1 は「窓と overlap-add を再生可能な `Var` 演算で組むと O(T) 個のノードが要る」ことを理由に fail-closed へ固定した。このため STFT を含む損失（音声モデル・スペクトル損失など）では `hvp`・`jvp`・`jacfwd`・`jvp_create_graph` が `Err(AutodiffError::Backward)` で拒否される（追跡表の項目 4）
- **根拠**: §21.1、§21.6、§31.1・§31.5 の 3、`docs/autodiff-fft-ops-decision.md` §13
- **後続**: 実装は #3804。承認は #3767、実機 parity は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777、測り方は #3739
- **§31.5 の 3 の前提の訂正**: O(T) 個のノードが要るのは、フレームごとに `Narrow`／`Concat` を組む場合だけである。下の案 A・案 B はどちらも T に対して O(1) 個のノードで済む
- **推奨: 実装する（2 Op とも）**。理由は次の 3 つ
  1. 2 Op は入力に対して実線形で、1 階 VJP のホスト関数（`stft_vjp_host`／`istft_vjp_host`。`crates/tensor-core/src/fft/stft.rs:385`・`:734`）がすでにあり、随伴性もテスト済み（同 `:987`・`:1107`）
  2. 随伴 Op 対で閉じるので、1 ノードで済み、1 階と bit 一致する
  3. STFT を含む損失で高階変換が拒否される実害がある

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | 随伴 Op 対: `pub(crate)` の `Op::StftAdjoint`・`Op::IstftAdjoint` を新設する。値は `stft_vjp_host`／`istft_vjp_host`、VJP は forward の `stft_host`／`istft_host` | 閉包は 4 Op。cgrad は 1 ノード。CPU では 1 階と bit 一致。新しい数値判定は要らない | `Op` に 2 variant 増え、網羅 match の保守が要る。形式上は §21.1(3) の V4 に当たる（下記に正当化） |
| B | V3 合成: 値は同じホスト関数。構造は `Gather`／`scatter_add`（反射パディングの随伴と共役ミラー）、`Unfold`／`Fold`（kernel `[1,n_fft]`・stride `[1,hop]`）、`Var::irfft`／`rfft`、窓や `window/env` の定数 `Mul`、`Pad`・`Permute`・`Narrow` | `Op` を増やさない。積む Op はすべて既存の true 側 | 1 Op あたり約 10〜15 ノード。構造値は f32 なので REQ-2 だけ。f32 の中間値が overflow しうるため総括判定（§27.3・§31.3 の形）が要る。中央寄せの窓・ミラー・`length` の詰めの写し間違いが起きやすい |
| C | フレームごとの `Narrow`／`Concat`／`Add` で組む V1 | 新しい Op が要らない | ノードが O(T)（§21.2 が退けた形） |
| D | 対象外として fail-closed を恒久契約にする | 費用ゼロ | 上記のモデルで高階変換が使えないまま残る |

- **V4 形の正当化**: Op が線形なので、手で書く VJP は既存の forward カーネルそのもの（随伴の随伴）になる。Op ごとに二階の式を作って保守する負担（§4・§5 が退けた理由）は生じない。先例は相互随伴の Op 対 `Unfold`↔`Fold`（§23）・`Unfold3d`↔`Fold3d`（§38）と、B 区分の設計で `pub(crate)` の補助 Op を足した `ConvWeightGradHost3d`（§38）

### 42.1 公開形

- 該当なし。公開名は増えない。`Var::stft`／`istft`（#2678 で公開済み）が create_graph を通るようになるだけ
- `crates/facade/tests/api_surface.rs` に create_graph の Stft に関する否定ガードも保留 doctest ガードも無い。`FftOpsHoldDoctestGuard` 系は #2678 の公開形を固定するもので触らない
- **命名の制約**: `workspace_declares_fft_ops_fn_names_only_in_allowed_locations`（`api_surface.rs:25671`）は `rfft`・`irfft`・`fft`・`ifft`・`stft`・`istft` と同じ名前の `fn` を数える。新しい関数には別の名前を使う。候補は `stft_from_resolved`・`istft_from_resolved`（`fft_ops.rs`）、`stft_adjoint_var`・`istft_adjoint_var`・`stft_cgrad`・`istft_cgrad`（新規 `create_graph/stft.rs`）
- **新しい内部 Op**（すべて `pub(crate)`。`push_eager` で実体化し、`is_checkpoint_eligible == false`・`supports_create_graph == true`）
  - `Op::StftAdjoint { input: g, window: Tensor<f32>, params: StftParams }`: 出力は信号の shape。layout は自ノードの shape から `stft_layout(own_shape, params)` で作る（2D の `Fold` と同じ導出）
  - `Op::IstftAdjoint { input: g, window, params: IstftParams }`: 出力はスペクトルの shape。layout は `istft_layout(own_shape, params)`。`params.onesided` は解決済み（`Some`）の値を保持する
- **実装 PR（#3804）で変える箇所**: `supports_create_graph`（`tape.rs:2526`）の網羅 match の true 側へ 4 Op を移す（ワイルドカードは足さない）、`Op::Stft`／`Istft` の doc（`tape.rs:955`〜`:975`）、`tape.rs:2594`・`:2652` のコメント（「`PadMode` 再生不可。§29」は #3084 の後では事実でない）、`create_graph.rs:74` のモジュール doc、`fft_ops.rs:46`〜`:48`、facade の rustdoc 6 か所（`crates/facade/src/lib.rs:911`・`:1036`・`:1140`・`:1201`・`:1300`・`:1382`）の「§21.2・§22〜§31」へ §42 を加える
- 内部 Op は §21.2 の 123 件の数えに入れない（§38 の補助 Op と同じ扱い）

### 42.2 rustdoc と doctest

- 新しい公開 API が無いので、必須の doctest は無い
- 任意で、facade の `backward_create_graph` に CPU だけで通る `stft` の HVP 例を足してよい。GPU の例は置かない（置くなら `no_run` か `#[ignore]`）
- 失敗系は `compile_fail` に頼らない。実行時の `Err(AutodiffError::Backward(_))` との一致と `child.is_empty()` で確かめる

### 42.3 エラー型

- 新しい variant は足さない。拒否はすべて `AutodiffError::Backward(String)`（layout の再構築失敗、NOLA 違反、上流 shape の不一致〈`check_fft_upstream_shape`〉。いずれも forward の検査を通っていれば起きない内部契約違反）。`FftError` は既存の `From` 変換に従う
- **検証順**: `validate_ancestors`（`create_graph.rs:444`）で、追跡中の各 `Stft`／`Istft` 祖先について、子テープへ書く前に `stft_layout`／`istft_layout` の再計算、`istft_check_nola`、窓の長さが `n_fft` であることの確認を行う。これで `build_cgrads` が途中で失敗しない。二重の防御として呼び出し側のロールバックで `child` は空に戻る（§27.3・§28.3 の形）
- `StftPadMode`（`#[non_exhaustive]`）の未知 variant に対する検査は足さない。cgrad は pad mode で分岐せず、1 階と同じホスト関数に委ねるので、1 階が対応した variant は二階でも対応になる。`normalized` は `bool` なので `check_fft_norm` に当たる検査も要らない
- 本番経路で `unwrap`／`expect` を使わない

### 42.4 テスト計画

名前は案で、実装 PR で確定する。CI の行は新規 `crates/autodiff/tests/create_graph_stft.rs` に置く。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| Var の段で `<stft(x), y> = <x, StftAdjoint(y)>`、`<istft(X), y> = <X, IstftAdjoint(y)>`。center × Reflect／Constant × normalized × onesided × rank 1／2 × `win_length < n_fft` の hann 窓 × hop が割り切れない場合 × istft の `length` 短・長 × `onesided=Some(false)` | `stft_family_adjoint_ops_are_mutually_adjoint` | CI | — | — | — |
| 1 階が素の `backward` と bit 同一。`cg.grad` は REQ-2 で一致 | `stft_family_first_order_bit_identical_and_cgrad_req2` | CI | 未実測 | 未実測 | 対象外（全面フォールバック） |
| 線形な上流では `cg.grad` が 1 階と bit 一致（CPU） | `stft_family_cgrad_bit_identical_for_linear_upstream` | CI | — | — | — |
| ヘッシアンが有限差分と一致。二次の損失は大きな h で厳密に一致（§31.4 の前例）、`tanh` 合成は 5 点中央差分。x が stft と別の非線形項の両方へ流れる構成も含める | `stft_family_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 対象外 |
| `istft(stft(x))` の往復の二階が直接の合成と一致 | `stft_istft_roundtrip_second_order_matches_direct` | CI | — | — | — |
| 孫テープへの再生値が一致（閉包性） | `stft_family_grandchild_replay_matches` | CI | 未実測 | 未実測 | 対象外 |
| `jvp_create_graph` が中央差分と一致 | `stft_family_jvp_create_graph_matches_central_difference` | CI | 未実測 | 未実測 | 対象外 |
| 非有限の入力・上流が 1 階と同じクラスで伝わる | `stft_family_nonfinite_propagates_like_first_order` | CI | — | — | — |
| 上流 `g≈±3e38` で `cg.grad` と 1 階がともに有限か、ともに `inf` で一致 | `stft_family_large_upstream_matches_first_order` | CI | — | — | — |
| istft の `length` 超過部分（0 詰め）と `onesided=Some(false)` の上位 bin の二階勾配が 0 | `istft_zero_padded_tail_and_upper_bins_have_zero_second_order` | CI | — | — | — |
| 隣接 Op（`Op::Custom`）は fail-closed のまま。`Err(Backward)` で `child` が空 | `stft_family_neighbouring_unsupported_op_stays_fail_closed` | CI | — | — | — |
| `tape.rs` のメタ: 4 Op が true、新しい 2 Op が checkpoint 非対象 | `stft_family_supports_create_graph` | CI | — | — | — |
| facade 経由 | `crates/facade/tests/create_graph_facade.rs` に `stft_create_graph_via_facade`・`istft_create_graph_via_facade` | CI | 未実測 | 未実測 | 対象外 |
| CUDA／Metal の parity | `create_graph_stft_family_cuda_parity`／`create_graph_stft_family_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場と名前は #3776・#3777 の確定まで仮。測り方は #3739 | `#[ignore]` | 未実測 | 未実測 | 対象外 |

- backend override の経路は CI でも確かめられる: `stft_parity.rs:783` のフェイクバックエンド（`fft_stft` を override）で、子テープの replay が override を通ることを見る
- **既存テストの反転・差し替え（#3804 の必須作業）**: `crates/autodiff/tests/create_graph_linalg_fft.rs` の `fail_closed_cases()`（`:639`〜`:665`）から `stft`・`istft` を外し、件数を 15 から 13 へ（`:759` のテストとモジュール doc `:13` も直す）。`tape.rs:5370` のテストの supported 側に 4 Op を足す
- 実機の実行は #3857・#3859 が担う。Linux や開発機の代替値で pass にしない

### 42.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えず、新しい baseline も作らない
- 1 階は構造上 bit 同一（§21.1(1)）。`cg.grad` の寄与は 1 階と同じホスト関数を子テープ上の上流に当てた値で、上流が bit 一致なら CPU では bit 一致する。一般の場合は REQ-2 で判定する。孫テープの値も同じホスト関数で再計算される
- **新しい数値判定は足さない**（S1 も総括判定も置かない）。積むのは forward と 1 階の既存カーネルだけで、f32 の中間合成が無いため。契約は既存カーネルのものを引き継ぐ（窓掛けは f32 の積、DFT は f64、overlap-add と包絡除算は f64 アキュムレータで index 昇順、最後に 1 回だけ downcast。`mul_add` は使わず FMA 契約には触れない）。非有限の値は拒否せずに伝える（§31.2 の FFT と同じ）
- **保証外**: 窓への勾配と窓を通る混合項（窓は非追跡のペイロード）、三階以上の微分、真の値が f32 を超える場合（1 階と同じく `inf`）、二階の逆伝播で使う forward カーネルの f32 窓積が overflow する場合（forward と同じ意味論）

### 42.6 互換への影響

- **追加のみ**。`api-compat-0.14.0-decision.md` §8 の手順で判定する
- 触れる型は `pub(crate)` の `Op` だけ。`AutodiffError`・`StftOptions`・`IstftOptions`・`StftPadMode`・公開シグネチャは変わらない
- これまで `Err` だった入力が `Ok` になる受理範囲の拡大で、§1.1 の破壊的条件には当たらない

### 42.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` の適用記録は承認後の実装 PR で書く。文案: `**適用記録（イシュー #3804・親 #3733。承認: <#3767 の回答 URL>）**: Stft・Istft を create_graph の対象にした。公開名の追加なし。` 0.14.0 の移行ノート（#3780）の該当欄も実装 PR で更新する
- [ ] compat-api-scope（承認後の PR で行う）
- [x] `docs/README.md` の索引
- [x] 追跡表（項目 4 に §42 を追記）

### 42.8 ベンチと性能への影響

- 既定経路（`Tape::backward`・forward）の演算は変えない
- #3804 で `fft_ops::stft`／`istft`（`fft_ops.rs:430`・`:480`）の後半を `pub(crate)` の `*_from_resolved` に切り出す。ただの整理で、式・評価順・呼び出し回数は変えない。bit 同一は既存の `stft_parity.rs` で担保する。1 階 VJP のホスト関数はすでに `pub` なので切り出しは要らない
- 二階の費用は、cgrad で随伴を 1 回評価し、二階の逆伝播で forward を 1 回評価するだけ。直接 DFT なのでフレームあたり O(n_fft²) で、1 階と同じ次数
- 切り出し以外で既定経路に触れた場合だけ、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する。実機の値は未実測

### 42.9 依存の追加の有無

追加なし。許容 12 区分と禁止リストに照らして変化なし。新しい `unsafe` も無い。

### 42.10 方式と式

- **R（replay）**: `Stft` は `stft_from_resolved(x_m, &window, &params)`、`Istft` は `istft_from_resolved(..)`（NOLA の検査を含む）。公開 `Var::stft` にオプションを組み立て直して渡す方式は採らない（`resolve_window` は `window.len() == win_length` を要求するので、`win_length < n_fft` の解決済み窓を渡すと失敗する）。`StftAdjoint`／`IstftAdjoint` は `stft_adjoint_var`／`istft_adjoint_var` に写しの入力を渡して再び `push_eager` する
- **cgrad**（g は子テープ上の上流）
  - `Stft`: `dx = StftAdjoint(g)`（値は `stft_vjp_host(g, window, stft_layout(x_shape, params))`）
  - `Istft`: `dX = IstftAdjoint(g)`（値は `istft_vjp_host(..)`）
  - `StftAdjoint`: `dg = Stft(u)`（u はこの Op の上流。値は `stft_host`）
  - `IstftAdjoint`: `dg = Istft(u)`（値は `istft_host`）
- 1 階の VJP 腕（`grad.rs:2384`・`:2399` の隣）を 2 つ足す（`StftAdjoint` → `stft_host`、`IstftAdjoint` → `istft_host`。どちらも `check_fft_upstream_shape` を通す）
- 置き場は新規 `create_graph/stft.rs` とし、`linalg_fft.rs` は触らない

### 42.11 閉包性と族間の依存

- 子テープへ積む Op は `Stft`・`Istft`・`StftAdjoint`・`IstftAdjoint` の 4 つだけで、すべて true（§21.1(4)）。他の族への依存は無い
- 案 B を採る場合の積む Op（`Gather`・`Scatter`・`Unfold`・`Fold`・`Rfft`・`Irfft`・`Mul`・`Pad`・`Permute`・`Narrow`・`Reshape`）も、すべて既存の true 側にある。案 B が成り立つ根拠として記録する
- 網羅 match で 2 variant を足す箇所: `tape.rs:1999` 付近（checkpoint／再計算の分類）、`:2226` 付近（入力の列挙）、`:2526`（`supports_create_graph`）、`grad.rs` の VJP、`create_graph.rs` の `replay_op`（`:676`）と `build_cgrads`（`:1197`）。`crates/autodiff/src` で `Op::Stft` に match しているのはこれらだけ

### 42.12 fail-closed・メモリ量・GPU の forward

- §21.6 の判定順、網羅 match、未知 variant を false にする規約は弱めない
- **メモリ量（見積で実測ではない）**: `StftAdjoint` の値は信号と同じ大きさ、`IstftAdjoint` の値はスペクトルと同じ大きさで、どちらも窓のコピー（n_fft 要素）を持つ。一時的なピークは 1 階 VJP と同じ（フレームの作業領域 `B·T·n_fft`）。新しい上限は設けず、確保サイズは既存の `check_alloc` と `checked_mul` が検査する
- **GPU の forward**: 新しい Op の値計算は 1 階 VJP と同じくホストで行う。CUDA・Metal・ROCm の forward は従来どおりホストへフォールバックする（backend override は CPU だけ。`backend-cpu/src/ops.rs:3864`・`:3882`）。GPU 版 STFT カーネルはスコープ外。一致は未実測で、#3857・#3859 が `#[ignore]` のテストで確かめる。`<rocm-node>` は全面フォールバックのため対象外

### 42.13 Phase 5 の段分け・セキュリティ観点・スコープ外

- **Phase 5（#3804。2h 単位。起票と分割は承認後で、本 PR では行わない）**
  - P5-1: `fft_ops.rs` に `stft_from_resolved`／`istft_from_resolved` を切り出す（forward は bit 同一。既存の `stft_parity.rs` が通ること）
  - P5-2: `Op::StftAdjoint`／`IstftAdjoint` を足す（網羅 match、`grad.rs` の VJP 腕、`create_graph/stft.rs` の入口、メタテスト、Var の段の随伴テスト）
  - P5-3: `replay_op`・`build_cgrads` の腕と `validate_ancestors` の事前検査を足し、4 Op を true 側へ移す。既存テストを反転する（15 件から 13 件へ）。古いコメントを直す
  - P5-4: `create_graph_stft.rs` の残りのテスト、facade のテスト 2 本、`#[ignore]` の実機テストの枠、facade の rustdoc 6 か所、実装記録・適用記録・追跡表・移行ノート
  - PR は Phase 10 まで `Refs #3804` を使う
- **セキュリティ観点**: A03: shape と params は forward の検査を通ったものだけが届くが、子テープへ書く前に layout・NOLA・窓の長さを検査し直す。A04: 拒否したら `child` を空に保ち、網羅 match を保つ。A06: 依存を追加しない。A08: 判定・閾値・tolerance を迂回する経路を作らない
- **スコープ外**: 窓への勾配（PyTorch との差。`autodiff-fft-ops-decision.md` §13）、GPU の STFT カーネル、O(n log n) 化、GPU 実機の parity（#3857・#3859）、測り方（#3739）。新しい issue は承認なしに起票しない

### 42.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 族の採否 | 2 Op を実装する／対象外にする | 実装する | 確認があるまで実装へ進めない（fail-closed を維持） |
| 2. 構造の方式 | 案 A 随伴 Op 対（V4 形。正当化つき）／案 B V3 合成（総括判定が要る）／案 C フレームごとの V1 | 案 A | 同上 |
| 3. 数値判定 | 新しい判定を置かず既存カーネルの契約を引き継ぐ／案 B と同じ総括判定を足す | 置かない | 同上 |
| 4. `StftPadMode` の未知 variant | 検査しない（1 階と同じホスト関数に委ねる）／`validate_ancestors` で既知以外を拒否する | 検査しない | 同上 |
| 5. GPU の forward | ホストへのフォールバックのまま／GPU カーネルを追加する（別 issue） | フォールバックのまま | 同上 |
| 6. GPU parity の判定方式 | #3739 の推奨に従う（tolerance は変えない）／別の方式 | #3739 に従う | 同上 |

### 42.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 43. 設計記録（イシュー #3734・親 #3719。create_graph の B 区分・線形代数 6 Op）

### 43.0 位置づけ・承認根拠・境界・推奨

- 状態: **設計記録のみ**。承認は #3767 の回答待ちで、本節は承認を代行しない。コード・公開面・tolerance・baseline は変えない。基準 sha は `6f51dbcac`。節番号は、並行する設計 PR（索引累積 4 Op・Stft／Istft）が §41・§42 を使うため §43 とした。
- 対象: `Cholesky`・`Pinv`・`Lstsq`・`MatrixNorm`・`SlogdetSign`・`MatrixRank` の 6 Op。いずれも `crates/autodiff/src/tape.rs` の `supports_create_graph`（:2595〜2651 付近）の網羅 match で `false` 側にあり、`backward_create_graph` は型付きエラーで拒否する（fail-closed）。§21.2 は `Cholesky`・`Pinv`・`Lstsq`・`MatrixNorm` を「二階の式が複雑」、`SlogdetSign`・`MatrixRank` を「1 階 VJP が恒等ゼロ」として残した。§31.5 の 2 は、`SlogdetSign` を使うと create_graph 全体が拒否される使い勝手の問題を挙げている。
- 根拠: §21.1（V1〜V4・S1・閉包性・数値契約）、§21.2、§21.6、§27.3（総括判定）、§31.1・§31.3・§31.5。これらは設計方針の根拠であって承認ではない。
- 推奨（Op ごと。採否は #3767 で個別に問う）:

| Op | 推奨 | 方式 | 理由 |
|---|---|---|---|
| `SlogdetSign` | 実装する | V2（ゼロの cgrad） | 1 階が恒等ゼロ。§31.5 の 2 を解消する |
| `MatrixRank` | 実装する | V2（ゼロの cgrad） | 同上 |
| `Cholesky` | 実装する | V3 + f32 構造 + 総括判定 | 閉じた式。`Solve`（#3086）に依存 |
| `Pinv` | 実装する。**受理は打ち切りなし（rank == min(m,n)）の入力だけ** | V3 + f32 構造 + 総括判定 | 打ち切りありは rank の局所一定性が崩れ、式が別物になる |
| `Lstsq` | 同上 | V3 + f32 構造（`Pinv` に依存） | 同上 |
| `MatrixNorm` | **ord で分ける**。`Fro`・`One`・`Inf` は実装、`Nuc`・`Spectral` は fail-closed を維持 | `Fro` は V3 + S1、`One`・`Inf` は V2 | `Nuc`・`Spectral` は SVD の多出力に依存し、`Svd*` は §8 (c) で fail-closed。`Spectral` は σ1 = σ2、`Nuc` は σ = 0 で微分できない |

- 境界: 他の B 区分（#3729〜#3733・#3735）、分解系（`Qr*`・`Svd*`・`Eigh*`）、C 区分は扱わない。**構造に C 区分の Op（`VectorNorm` 等）や fail-closed の Op（`Svd*` 等）を積まない**。

### 43.1 公開形

- 公開名は増えない。対象の `Var` メソッド（`cholesky`・`pinv`・`lstsq`・`matrix_norm`・`slogdet`・`matrix_rank`。`crates/autodiff/src/var.rs:5857`〜`:6975`、入口は `linalg_ops.rs`）は公開済みで、シグネチャは変えない。変わるのは受理する範囲だけ。
- `crates/facade/tests/api_surface.rs` に、これらの create_graph を拒否する否定ガードや保留 doctest ガードは無い。あるのは `LINALG_OPS_FN_NAMES`（:12444）の正のインベントリだけ。**反転するガードは無い**。正ガードの代わりは 43.4 の facade 挙動テストとする。
- 実装 PR への注意: `fn eigh`・`fn slogdet`・`fn pinv`・`fn matrix_rank`・`fn lstsq` と同名の関数を新しく宣言すると上のインベントリが fail-closed で落ちる。ヘルパー名は `pinv_cgrad`・`guard_pinv` のようにする。
- 実装 PR で変える箇所: `supports_create_graph`（`MatrixNorm` は payload 判定。43.10）、`create_graph.rs` のモジュール doc の fail-closed 列挙（:74-75）、`create_graph/linalg_fft.rs` のモジュール doc、`tests/create_graph_linalg_fft.rs` 冒頭 doc の 15 件の列挙。

### 43.2 rustdoc と doctest

- 必須の doctest は無い。任意で、facade の `hvp` か `backward_create_graph` に CPU だけで通る `cholesky` の HVP 例を 1 つ足してよい。GPU の例は `no_run`／`#[ignore]`。
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` と `child.is_empty()` で確かめる。

### 43.3 エラー型

- 新しい variant は足さず `AutodiffError::Backward(String)` に統一する。拒否は子テープへ書く前（`validate_ancestors` か cgrad 構築の冒頭の guard）に行い、`Tape::backward_create_graph` のロールバックで `child` を空に戻す。
- 拒否する入力: 総括判定（43.12）を外れたもの、非有限の upstream（`SlogdetSign`・`MatrixRank` は除く。1 階が `g` によらずゼロを返すので受理し、bit 一致する）、`Pinv`・`Lstsq` で打ち切りが起きるもの、rcond の閾値付近（43.10）、`MatrixNorm` の `Nuc`・`Spectral`・未知の ord、`MatrixNorm` の入力に ±inf を含むもの、内部の shape 不整合。
- 外部入力（rank 2・正方・有限・rcond）は forward 側（`linalg_ops.rs`・`var.rs`）の検証を通ったものだけが届く。本番経路で `unwrap`／`expect` は使わない。

### 43.4 テスト計画

CI の行は既存の `crates/autodiff/tests/create_graph_linalg_fft.rs` に追記するか、新設の `crates/autodiff/tests/create_graph_linalg_b.rs`（仮名）に置く。名前は案で、実装 PR で確定する。

| 受け入れ基準 | テスト（案） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 1 階が素の `backward` と bit 同一。`cg.grad` は V3／V2 で bit 一致（V1 を選んだ場合は REQ-2） | `linalg_b_first_order_bit_identical_and_cgrad` | CI | 未実測 | 未実測 | 未実測 |
| ヘッシアンが 1 階勾配の 5 点中央差分と REQ-2 で一致。**Cholesky は `A = (X+Xᵀ)/2 + cI` で X をパラメータにする**（VJP が dA を対称化する一方、forward は下三角しか読まないため、生の A を成分ごとに差分すると合わない）。ゼロを確認するのは「出力 L の上三角位置にだけ置いた upstream」（L の上三角は forward の出力に現れないので勾配が 0）に限り、入力 X の上三角方向の二階は一般にゼロにならない（`A=(X+Xᵀ)/2+cI` では X の上三角を動かすと A の上下両三角が変わる。反例: `X=0`・`c=1`・損失 `L[1,1]` で `X[0,1]=t` のとき損失は `sqrt(1−t²/4)`、`t=0` の二階は `−1/4`）。入力方向の検証は有限差分との一致で行い、上記のゼロ確認とは分けて書く | `linalg_b_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| Lstsq の A・B の混合二階 | `lstsq_mixed_second_derivatives` | CI | 未実測 | 未実測 | 未実測 |
| `jvp_create_graph`（孫テープへの再生）が方向微分と一致 | `linalg_b_grandchild_replay_matches_directional_derivative` | CI | 未実測 | 未実測 | 未実測 |
| Pinv・Lstsq の縦長・横長・正方（打ち切りなし）が受理され、打ち切りあり（例 `A=diag(2,1)`・`rcond=0.75`）・rank 落ち・閾値付近が拒否され、`child` が空で再試行できる | `pinv_lstsq_truncation_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| Pinv の構造が m×m の中間行列を作らない（縦長 `[100000,1]`。1 階の `pinv_vjp_tall_matrix_does_not_allocate_full_m_by_m_intermediate` の構造版） | `pinv_cgrad_does_not_materialize_m_by_m` | CI | 未実測 | 未実測 | 未実測 |
| SlogdetSign・MatrixRank の cg.grad がゼロ（`Some(zeros)`。1 階と同じ）。logabsdet と混ぜた損失（例 `sign·exp(logabsdet)`）の二階が有限差分と一致。非有限の `g` でもゼロ | `slogdet_sign_and_matrix_rank_zero_cgrad` | CI | 未実測 | 未実測 | 未実測 |
| MatrixNorm One・Inf の先勝ちのタイが 1 階と同じ列・行を選ぶ。sign(0)=0 で、`g<0` のゼロ要素の符号付きゼロ（`−0`）も 1 階と bit 一致する。空行列（0×n・m×0）は panic せず空の勾配を返し、Fro の空入力も定義された値になる | `matrix_norm_one_inf_tie_follows_first_order` | CI | 未実測 | 未実測 | 未実測 |
| MatrixNorm Fro の大スケール（`1e30`）・小スケール（`1e-38`）・零行列・NaN が 3 段（1 階・`cg.grad`・孫テープ）で有限か、1 階と同じクラス | `matrix_norm_fro_mandatory_vectors_three_stages` | CI | 未実測 | 未実測 | 未実測 |
| 総括判定の拒否域（悪条件の Cholesky・巨大な `g`）で `Err(Backward)`、`child` が空 | `linalg_b_unsafe_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 6 Op（MatrixNorm は Fro・One・Inf）が `true`、Nuc・Spectral が `false` | `tape.rs` 単体テスト `linalg_b_family_supports_create_graph` | CI | 未実測 | 未実測 | 未実測 |
| 隣接する fail-closed: `Op::Custom` との組み合わせは拒否され `child` が空 | `linalg_b_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由 | `*_create_graph_via_facade`（`create_graph_facade.rs`） | CI | 未実測 | 未実測 | 未実測 |
| 実機 parity: `gpu_extended_ops_match_cpu`（`create_graph_facade.rs:826`）のケース表へ 6 Op を足す。測り方は #3739 | 同左（置き場と名前は仮） | `#[ignore]` | 未実測（#3857） | 未実測（#3859） | 未実測（雛形なし） |

**既存テストの差し替え**（実装 PR の作業。#3805・#3806 の時点の main で数え直す）:

- `tests/create_graph_linalg_fft.rs` の `fail_closed_cases()`（:639）と `fail_closed_ops_are_rejected_with_typed_error_and_leave_child_empty`（:759。`assert_eq!(cases.len(), 15)` が :761）: cholesky・pinv・lstsq・slogdet.sign・matrix_rank を外し、matrix_norm のケースは `Fro` から `Nuc`（と `Spectral`）へ替える。件数は並行する PR（Stft・Istft）も変えるので、固定値は書かず実装時に数える。
- `fail_closed_op_in_untracked_subtree_is_treated_as_constant`（:777）: `cholesky` を見本にしているので `Op::Custom` か `svd` 系へ替える。
- `tape.rs` の `linalg_fft_family_supports_create_graph`（:5370）: unsupported 配列の `Cholesky`・`SlogdetSign`・`MatrixRank`・`Pinv`・`MatrixNorm{Fro}` を `MatrixNorm{Nuc}`・`MatrixNorm{Spectral}`・`QrQ` などへ替える。
- §33 と §34.13 は `MatrixNorm` を隣接見本にする予定がある。#3806 で `Fro`・`One`・`Inf` が `true` になれば、§34.13 の規定どおり `Op::Custom` へ替える必要がある（§33・§34 の本文は本 PR で変えない）。
- 隣接見本は `Op::Custom` だけにする。実機の実行は #3857・#3859 が担い、Linux や開発機の代替値で pass にしない。

### 43.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約は変えない。新しい baseline は作らない（作る場合は実機の実測値に限り所有者承認が要る）。
- 1 階は構造上 bit 同一（§21.1(1)）。V3 の Op（Cholesky・Pinv・Lstsq・MatrixNorm Fro）と V2 の Op（One・Inf・SlogdetSign・MatrixRank）は `cg.grad` も CPU で 1 階と bit 一致する。構造側の f32 合成が効くのは二階と孫テープだけ。
- 必須ベクトル（3 段すべて）: Fro の `1e30`・`1e-38`・零行列・NaN、Cholesky の悪条件（対角 `1e-20` 付近）と `g=3e38`、Pinv の縦長で cond の大きい入力、One・Inf のタイと sign(0)、全般の `g=±3e38`。
- 保証範囲は §27.3・§31.3 の書き方に揃える。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上は対象外。

### 43.6 互換への影響

- **追加のみ**。`docs/api-compat-0.14.0-decision.md` §1.2 項目 3（`Err` が `Ok` になる受理範囲の拡大）にあたり、同 §8 の手順（公開型を引く → §1.1 の規則で判定）に当てはめても破壊的条件には当たらない。
- 型ごと: `Op`（`pub(crate)`）は payload を変えない（`MatrixNorm{ord}`・`Pinv{rcond}` 等は既存のまま）。`AutodiffError` の variant、`MatrixNormOrd`（`#[non_exhaustive]`）、`SlogdetVars`、公開シグネチャはいずれも不変。

### 43.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）。
- `compat-api-scope.md` 適用記録の文案（承認後の実装 PR で書く）:
  - #3805: 「**適用記録（イシュー #3805・親 #3734。承認: <#3767 の回答 URL>）**: `Cholesky`・`Pinv`・`Lstsq` を create_graph の対象にした（`Pinv`・`Lstsq` は打ち切りなしの入力に限る）。公開名の追加なし。」
  - #3806: 「**適用記録（イシュー #3806・親 #3734。承認: <#3767 の回答 URL>）**: `SlogdetSign`・`MatrixRank`・`MatrixNorm`（`Fro`・`One`・`Inf`）を create_graph の対象にした。`Nuc`・`Spectral` は対象外に確定（承認 URL）。公開名の追加なし。」
- チェック欄:
  - [ ] `compat-api-scope.md`（承認後の実装 PR で行う）
  - [x] `docs/README.md` の索引
  - [x] 追跡表（`docs/compat-matrix-ari-tracker.md`）行 4 の設計記録の欄に本節を記入

### 43.8 ベンチと性能への影響

- 既定経路（forward・`Tape::backward`）は変わらない。`supports_create_graph` を呼ぶのは create_graph の入口だけ。
- 増えるのは create_graph 経路だけ。Cholesky は `MatMul` 1・`Solve` 2・転置と対称化、Pinv は `MatMul` が 4〜6 と `Pinv` の再生 1、Lstsq はそれに `Pinv` ノードの追加。総括判定のホスト走査は O(n³)（f64 の SVD・LU。1 階の VJP と同じ規模）。
- 既定経路に触れないので前後比較は不要と判断する。触れた場合は 5 回計測の中央値で比べ、判定規則を計測前に固定する。実機の値は未実測。

### 43.9 依存の追加の有無

- 追加なし。許容 12 区分・禁止リストとの照合で変化なし。新しい `unsafe` も無い（`docs/license-matrix.md` の更新は不要）。

### 43.10 方式と式（Op ごと）

記号: `*_m` は子テープ上の写し、`g` は子テープ上の upstream。R は公開メソッドへの自己再生（§21.1(2)。forward の検証を迂回しない）。V3 の値は `eval::linalg` の既存の 1 階ホスト関数（`pub(crate)`）を `push_v3`（`create_graph.rs:986`）で入れる。本体と数値は変えない。

- **SlogdetSign（V2・ゼロ）**: R は `slogdet()?.sign`。cgrad は `child.var_no_grad(&Tensor::zeros(input_shape))`（既存の定数ゼロのパターン）。`g.mul(0)` は使わない（`inf·0=NaN`）。accumulate は省かない（省くと sign 経路しかないときに 1 階の `Some(zeros)` と食い違う）。`SlogdetLogAbsDet` と同じ親呼び出しから両方を再生すると子テープで `slogdet` が 2 回呼ばれる（決定的なホスト f64 なので値は一致する）。片方の未使用ノードは根から到達しない。推奨は「重複して再生」で、mirror を共有する案は論点 8。
- **MatrixRank（V2・ゼロ）**: R は `matrix_rank(Some(rcond))`。cgrad はゼロの定数。
- **rcond の payload の丸め**: `Op::Pinv`・`Lstsq`・`MatrixRank` の `rcond` は `resolve_rcond(..) as f32` で丸めた値（`linalg_ops.rs:266`・`:296`）。1 階 VJP も `Some(payload)` を使うので 1 階の bit 同一性には影響しない。ただし `max(m,n)` が大きいなどで payload が forward の解決値と異なると、再生で rank が反転しうる。guard で「どれかの特異値が `rcond·σmax` から f32 の丸め幅の範囲内にある入力」を拒否する（具体式は実装 PR で決める。新しい tolerance・閾値定数は作らない）。MatrixRank は、再生したスカラーが親の記録値と一致することを確かめる案も併記する（論点 6）。
- **Cholesky（V3 + f32 構造）**: R は `a_m.cholesky()`。値は `cholesky_vjp`（`eval/linalg.rs:1267`。入力ではなく forward の L を使う）。構造は L の写し（Cholesky ノードの mirror）から `Φ = tril(Lᵀ g)`（下三角マスクは `where_cond`、対角は 0.5 倍の定数 `Mul`）、`Y = solve(Lᵀ, Φ)`、`S = solve(Lᵀ, Yᵀ)ᵀ`、`dA = 0.5(S + Sᵀ)`。Op は `Transpose`・`Contiguous`・`MatMul`（`matmul_fp32_strict`）・`Where`・`Mul`・`Solve`・`Add`。代替は §31 と同じ「V1 + 総括判定」（論点 2）。
- **Pinv（V3 + f32 構造。打ち切りなしの入力に限る）**: R は `a_m.pinv(Some(rcond))`。値は `pinv_vjp`（`eval/linalg.rs:2361`）。受理するのは、ホストの SVD で `rank == min(m,n)` かつ打ち切られた非零の特異値が無い入力だけ（`pinv_vjp_direct_f64`〈:2121〉の前提。rank の局所一定性）。構造は P = Pinv ノードの mirror を使い、`gA = −Pᵀ G Pᵀ + (I−AP) Gᵀ P Pᵀ + Pᵀ P Gᵀ (I−PA)` にする。フルランクでは、縦長（m ≥ n）で `PA ≡ I_n`、横長で `AP ≡ I_m` が近傍で恒等的に成り立つので、該当する項とその微分は 0 になり構造から落とせる。正方は `−Pᵀ G Pᵀ`（Inv と同形）。**m×m を作らない結合順**を規定する: 縦長の第 2 項は `M − A(P M)`（`M = Gᵀ P Pᵀ`）、横長の第 3 項は `M − (M P)A`（`M = Pᵀ P Gᵀ`。m×m は短辺側）。
- **Lstsq（V3 + f32 構造。Pinv に依存）**: R は `a_m.lstsq(&b_m, Some(rcond))`（`pinv(A)·B` で合成すると丸めが変わるので自己再生にする）。値は `lstsq_vjp`（`eval/linalg.rs:2503`）。構造は、子テープで新しく `P = a_m.pinv(Some(rcond))` を積み、`gB = Pᵀ gX`、`gA = Pinv の構造（G = gX·Bᵀ）` とする。受理条件は Pinv と同じ。**#3805 の中では Pinv を Lstsq より先に `true` にする**。
- **MatrixNorm（ord で分ける）**:
  - `supports_create_graph` は payload 判定にする: `Op::MatrixNorm { ord: Fro | One | Inf, .. } => true`。内側の match は `MatrixNormOrd` が `#[non_exhaustive]`（別クレート）なので `_ => false` が必須で、§21.6 の「未知 variant を `false` へ倒す」規約に当たる。外側の `Op` の網羅 match にワイルドカードは足さない。`validate_ancestors` に `check_fft_norm`（`create_graph/linalg_fft.rs:68`）と同形の ord 検査を足す。
  - `Fro`（V3 + S1 + V2）: 値は `matrix_norm_vjp`（`eval/linalg.rs:1526`）。構造は、行列全体の 2 のべき乗スケール `s`（最大絶対値以上。全ゼロなら 1。指数は f32 の範囲にクランプ）で `B = A_m/s` を作り、`g_b ⊙ B / sqrt(Σ B²)`。ホストの f64 ノルムが 0 なら cgrad はゼロの定数にする（`Sqrt` の 0 で `0×inf` になるのを避ける。§33 の Std の教訓）。NaN は 1 階と同じく伝播させ、±inf は拒否する（§33.14 論点 3 と同じ規則）。
  - `One`・`Inf`（V2）: ホストで 1 階と同じ f64 の先勝ち選択（`best_col`〈:1585〉・`best_row`〈:1629〉）と sign の ±1・0 マスクを作る。**空行列（行数または列数が 0）は VJP 構築の前に早期 return する**（1 階 `matrix_norm_vjp` と同じく入力形状の空の勾配を返す。cgrad も空のゼロ定数。`best_col`／`best_row` のループは空行列の後ろでだけ始め、長さ 0 のバッファの列 0／行 0 を参照しない。Fro の `max(abs)` も空入力では呼ばず、スケール `s` は 1 とする）。**符号付きゼロの扱い**: 1 階は選択した列・行で `g*sign(a)` を計算するので、`g<0` かつ `a=0` の要素は `−0` になる。`where_cond(pos, g_b, where_cond(neg, −g_b, 0))` は零要素で常に `+0` を返し bit が合わない（反例: One・`A=[[1],[0]]`・`g=−1`）。そこで選択した列・行では、ゼロ要素でも `g_b * sign`（`sign=0` の積。`g_b` の符号を保つ）で値を作るか、既存ホスト VJP の値を V3 として結合する。選択外の要素は 1 階と同じ `+0` のままにする。A に関する二階は 0（`g` を経由する分だけ残る）。選択ロジックを共有するために抽出する場合は、数値を変えない `pub(crate)` ヘルパーにする。NaN は `Fro` と同じ規則。
  - `Nuc`・`Spectral`: fail-closed のまま（理由は 43.0）。

### 43.11 閉包性と族間の依存

- 子テープへ積む Op: `Transpose`・`Contiguous`・`MatMul`・`Solve`・`Where`・`Mul`・`Add`・`Sum`・`Div`・`BroadcastTo`・`ScalarUnary`（Sqrt・Neg）、それに自己再生の `Cholesky`・`Pinv`・`Lstsq`・`SlogdetSign`・`MatrixRank`・`MatrixNorm`。実装前に origin/main の `supports_create_graph` で、基準時点で `true`（または同じ PR で `true` になる）ことを再確認する。
- 依存: #3086（`Solve`・`Inv`。実装済み）→ Cholesky、および Pinv → Lstsq（同じ #3805 の中）。`Svd*` は積まない。

### 43.12 fail-closed・総括判定・GPU の forward

- 総括判定は §31.3 の `guard_inv`（`create_graph/linalg_fft.rs:328`）・`guard_solve`（:359）と同型にする: f64 の参照で構造の各段を求め、次のどれかなら拒否する — 非有限、`STAGE_BOUND_GUARD`（2^125）以上、非零なのに f32 の正規化最小値未満、二階の上界が 2^125 以上、丸め幅の許容を超える。Cholesky の段は `Lᵀg`・`Φ`・`Y`・`S`・`dA`、Pinv の段は各 `MatMul` の出力。上界の具体的な冪は実装 PR で確定し、本節には形（Inv と同型の保守的な上界。閾値は不変）だけを書く。
- §21.6 の判定順・網羅 match・未知 variant を `false` に倒す規約は弱めない。
- GPU の forward: `linalg_*` を実装しているのは `backend-cpu` だけで（`crates/backend-cpu/src/ops.rs`）、CUDA・Metal は `Unsupported` を返してホストの `eval::linalg` へフォールバックする。構造の Op（`MatMul` 等）はデバイスで走る。したがって #3857・#3859 が測るのは「デバイスとホストの往復を含む経路」で、新しいカーネルは作らない。値は未実測。

### 43.13 実装の段分け（Phase 5・2h 単位）

- #3805: ① Cholesky（構造・guard・対称パラメータでの FD テスト）→ ② Pinv（打ち切り判定・向き別の結合順・m×m を作らないテスト）→ ③ Lstsq（Pinv ノードの積み増し・混合二階）→ ④ 既存の fail-closed テストの差し替え・facade テスト。
- #3806: ① SlogdetSign・MatrixRank（ゼロの cgrad・rcond の再生確認）→ ② MatrixNorm `Fro`（S1・V3）→ ③ `One`・`Inf`（V2・タイ）と ord の payload 判定・既存テストの差し替え。
- 実機は #3857・#3859 に任せる。PR は `Refs` にする（Phase 10 の実測 PR が閉じる）。

### 43.14 セキュリティ観点

- A03: forward の検証（rank 2・有限・rcond）を通った値だけが届く。payload の ord・rcond は入口で検査する。
- A04: m×m の中間行列を作らない（縦長 `[100000,1]` で 10^10 要素になる確保を避ける）。総括判定のホスト走査は 1 階 VJP と同じ規模に収める。拒否時は子テープを空に保つ。
- A06: 依存を追加しない。A08: 総括判定と網羅 match を迂回する経路を作らない。
- 秘密情報・実機のホスト名・個人のパスは書かない。

### 43.15 スコープ外・Closes／Refs

- スコープ外: 分解系（`Qr*`・`Svd*`・`Eigh*`）、MatrixNorm の `Nuc`・`Spectral`、打ち切りありの Pinv・Lstsq の二階（§8 のスコープ外課題）、他の B 区分（#3729〜#3733・#3735）、C 区分、f64 テープ（#3722）、GPU 実機 parity（#3857・#3859）、測り方（#3739）。
- 本 PR は `Closes #3734`、`Refs #3805 #3806 #3767 #3719`。

### 43.16 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. SlogdetSign・MatrixRank の採否 | 実装（ゼロの cgrad）／対象外 | 実装 | 実装へ進めず fail-closed を維持 |
| 2. Cholesky の採否と方式 | V3 + 構造／V1 + 総括判定（§31 型）／対象外 | V3 + 構造 | 同上 |
| 3. Pinv・Lstsq の受理範囲 | 打ち切りなしだけ受理／打ち切りありも rank 制限式で構造化（§8 のスコープ外課題に踏み込む）／対象外 | 打ち切りなしだけ | 同上 |
| 4. Pinv・Lstsq の値の方式 | V3／V1 | V3 | 同上 |
| 5. MatrixNorm の ord | `Fro`・`One`・`Inf` だけ／全 ord（SVD の再生が要る）／対象外 | `Fro`・`One`・`Inf` | 同上 |
| 6. rcond の閾値付近 | 拒否／payload に任せる／再生値を親の記録値と照合 | 拒否 | 同上 |
| 7. 非有限の入力 | §33.14 論点 3 と同じ（NaN は伝播し ±inf は拒否）／全部拒否 | §33 と同じ | 同上 |
| 8. slogdet の二重再生 | 重複して再生（決定的）／mirror を共有 | 重複して再生 | 同上 |
| 9. GPU parity の判定方式 | #3739 に従う（tolerance は変えない）／別方式 | #3739 | 同上 |
| 10. 隣接見本 | `Op::Custom`／`MatrixNorm{Nuc}` | `Op::Custom` | 同上 |

### 43.17 変えていないもの

- コード・公開 API・rustdoc・tolerance・baseline・`STAGE_BOUND_GUARD`・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 44. 設計記録（イシュー #3735・親 #3719。create_graph の B 区分・分解系 7 Op）

### 44.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md` は変えない
- **基準**: `origin/main` の `ccd2d7835`。以下の `file:line` はこの時点の値で、実装 PR の前に引き直す
- **節番号**: base では §41・§43 が未使用だが、並行 PR（#3894 が §41、#3896 が §43）が使うため、衝突しない §44 にした
- **対象**: `QrQ`・`QrR`・`SvdU`・`SvdS`・`SvdVh`・`EighValues`・`EighVectors` の 7 Op。§21.2 は B 区分の #3086 族に置き、§31.1 は「多出力ノードが兄弟の値を追跡されない payload として持ち、縮退で不安定」を理由に fail-closed へ固定した。§31.5 の 4 は「縮退の扱いを決めたうえで起票する」としている。このため分解を含む損失（直交化・スペクトル正則化・固有値損失）では `hvp`・`jvp`・`jacfwd`・`jvp_create_graph` が `Err(AutodiffError::Backward)` で拒否される（追跡表の項目 4）
- **根拠**: §21.1（V1〜V4・閉包性・数値契約）、§21.2、§21.6、§27.3、§31.1・§31.3・§31.5 の 4、§37.10（LSTM の複数ノード再生の前例）。設計方針の根拠であって承認ではない
- **後続**: 実装は #3807（QR）・#3808（SVD・Eigh）。承認は #3767、実機 parity は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、測り方は #3739
- **推奨: 案 A（7 Op すべて実装する）**。理由は 3 つ
  1. 1 階 VJP の式はすべて replayable な Op で書ける
  2. 1 回の再生から兄弟をそろえて取るので、因子どうしの整合が構造的に保たれる
  3. §37 の `LstmHidden` に同じ前例がある

| 案 | 内容 | 評価 |
|---|---|---|
| A（推奨） | 7 Op を `Var::qr`／`svd`／`eigh` の自己再生で写す。兄弟は push 順序契約で取る。値は V3（1 階のホスト関数）、構造は f32 の合成、縮退などは事前に拒否する | payload も公開面も増えない。既定経路は変わらない |
| B | 対象外として fail-closed を恒久契約にする | 費用は無いが、分解を含む損失の高階変換が拒否され続ける |
| C | 兄弟の NodeId を `Op` の payload に足す | `pub(crate)` なので公開面は変わらないが、網羅 match の保守が増える。A で足りる |
| D | 兄弟ごとに重複して再生する | 状態を持たずに済むが、因子分解が最大 3 回になる。GPU の opt-in ゲート ON のとき決定性に依存し、Q と R が別呼び出しから来ると値の整合が崩れうる |

- **境界**: 他の B 区分（#3729〜#3734）と C 区分は扱わない。`MatrixNorm` の `Nuc`／`Spectral`（§43 の領域）も扱わない。`Svd*` が使えるようになっても σ1 = σ2・σ = 0 の微分できない点は残るので、再検討の要否だけを論点 11 として所有者に戻す

### 44.1 公開形

- 該当なし。公開名は増えず、`Var::qr`／`svd`／`eigh` と `QrVars`／`SvdVars`／`EighVars`（`crates/facade/src/lib.rs:296`〜`:300` で公開済み）のシグネチャも変えない。変わるのは受理する範囲だけ
- 反転する否定ガード・保留 doctest ガードは無い（`crates/facade/tests/api_surface.rs` に分解系の create_graph を拒否するガードは無い）。正ガードの代わりは 44.4 の facade 挙動テストとする
- **命名の制約**: `LINALG_OPS_FN_NAMES`（`api_surface.rs:12444`）が `eigh` などの関数名を数えるので、同名の `fn` は宣言しない。ヘルパーは `qr_cgrad`・`svd_cgrad`・`eigh_cgrad`・`guard_qr`・`guard_svd`・`guard_eigh`・`decomp_siblings` のような形にし、新規 `create_graph/decomp.rs` に置く案とする
- **実装 PR で変える箇所**: `supports_create_graph`（`crates/autodiff/src/tape.rs:2526`。7 Op は `:2639`〜`:2647` の false 側）の網羅 match で 7 Op を true 側へ移す（ワイルドカードは足さない）、`create_graph.rs` のモジュール doc（`:74`〜`:75` の fail-closed 列挙）、`tape.rs` の `Op` の doc（`:842`〜`:894`）と `:2594` 付近のコメント、`tests/create_graph_linalg_fft.rs` 冒頭の列挙、facade の rustdoc 6 か所（`lib.rs:911`・`:1036`・`:1140`・`:1201`・`:1300`・`:1382`）の「§21.2・§22〜§31」へ §44 を加える
- `is_checkpoint_eligible`（`tape.rs:1962`〜`:1975`）は触らない

### 44.2 rustdoc と doctest

- 必須の doctest は無い。任意で、facade の `hvp` に CPU だけで通る `eigh` の固有値損失の HVP 例を 1 つ足してよい。GPU の例は `no_run`／`#[ignore]` にする
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` との一致と `child.is_empty()` で確かめる

### 44.3 エラー型

- 新しい variant は足さず、`AutodiffError::Backward(String)` に統一する
- **検証順**
  1. 子テープへ書く前（`validate_ancestors`。`create_graph.rs:444`）に、親の情報だけで決まる条件を拒否する
     - (a) 兄弟の push 順序契約の違反（親の `id±k` のノードが同じ `input` を持つ兄弟 Op でない）
     - (b) QR で `m < n`
     - (c) QR で R の対角に 0 がある（rank 落ち）か、R が特異
     - (d) SVD で特異値の縮退（`svd_vjp` と同じ述語 `|σj²−σi²| < 1e-9`。`eval/linalg.rs:1371`）か `σ == 0`
     - (e) Eigh で固有値の縮退（`EIGH_DEGENERATE_RTOL` の相対判定。`eval/linalg.rs:1719`。値は変えず、可視性だけ `pub(crate)` にする）
     - (f) `k == 0` の空分解（論点 10）
  2. 上流 `g` に依存する総括判定（44.12）は、cgrad の腕の冒頭でノードを push する前に行う。二重の防御として、呼び出し側のロールバック（`create_graph.rs:366`〜`:373` の `rollback_to`）で `child` を空に戻す
  3. 再生の直後に、子テープ側の兄弟ノードの Op と `input` が契約どおりかを検査する（§37.3 と同形）。違えば `rollback_to`
- ガードは `qr_vjp`（`eval/linalg.rs:1309`）・`svd_vjp`・`eigh_vjp`（`:1849`）以上に厳しくする。これで V3 の値計算が `InvalidArgument` を返す経路が無くなり、拒否は常に `Backward` になる
- 本番経路で `unwrap`／`expect` は使わない。外部入力（rank 2・正方・有限）は forward 側の検証を通ったものだけが届く。新しい tolerance・閾値定数は作らない

### 44.4 テスト計画

CI の行は新規 `crates/autodiff/tests/create_graph_decomp.rs`（仮名）に置く。テスト名は案で、実装 PR で確定する。

| 受け入れ基準 | テスト（案） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 1 階が素の `backward` と bit 同一。`cg.grad` も V3 なので CPU で bit 一致 | `decomp_first_order_bit_identical_and_cgrad` | CI | 未実測 | 未実測 | 未実測 |
| QR（縦長・正方）のヘッシアンが 5 点中央差分と REQ-2 で一致。Q だけ・R だけ・両方を使う損失 | `qr_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| SVD（縦長・横長・正方。スペクトルはよく分離、例 σ≈3,2,1）のヘッシアン。U・S・Vh それぞれと混合の損失を、gauge 不変な損失と、符号依存だが max-abs のタイから離れた入力の損失の両方で | `svd_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| Eigh のヘッシアン。パラメータは下三角の成分だけ（forward は下三角しか読まない）にし、上三角方向の勾配と二階が 0 であることも確かめる。固有値だけ・固有ベクトルだけ・両方の損失 | `eigh_hessian_matches_finite_difference` | CI | 未実測 | 未実測 | 未実測 |
| `jvp_create_graph`（孫テープへの再生）が方向微分と一致する | `decomp_grandchild_replay_matches_directional_derivative` | CI | 未実測 | 未実測 | 未実測 |
| 兄弟が祖先に無い場合（Q だけ・S だけ・固有値だけを使う）でも、push 順序契約で兄弟の写しが取れ、二階が正しい | `decomp_sibling_not_in_ancestors_second_order` | CI | 未実測 | 未実測 | 未実測 |
| 縮退の拒否: `eigh(I_2)`・`eigh(diag(2,2,1))`・`svd(diag(2,2))`、しきい値の内側の近接スペクトル、`svd([[1,0],[0,0]])`（σ=0）、rank 落ちの QR、横長の QR、空行列で `Err(Backward)`。`child` が空で同じ `child` で再試行できる。固有値だけの損失でも拒否する（1 階は受理するのと対比） | `decomp_degenerate_inputs_rejected_child_empty_and_retry` | CI | 未実測 | 未実測 | 未実測 |
| 総括判定の拒否域（`g=±3e38`、しきい値の外だが 1/E² の上界が 2^125 を超える近接スペクトル、悪条件の R）で `Err(Backward)`、`child` が空 | `decomp_unsafe_inputs_rejected_child_empty` | CI | 未実測 | 未実測 | 未実測 |
| ほどほどのスケール（1e-3〜1e3）の入力は受理され、3 段とも有限 | `decomp_moderate_inputs_accepted_and_finite` | CI | 未実測 | 未実測 | 未実測 |
| 縦長 `[100000,1]` の QR／SVD で、構造が m×m の中間行列を作らない | `decomp_cgrad_does_not_materialize_m_by_m` | CI | 未実測 | 未実測 | 未実測 |
| push 順序契約の違反が型付きエラーになり `child` が空のまま残る | `create_graph.rs` 内の単体テスト（`Op` が `pub(crate)` のため） | CI | 未実測 | 未実測 | 未実測 |
| 7 Op が true、隣接の fail-closed（その時点で false のもの）が false | `tape.rs` の単体テスト `decomp_family_supports_create_graph` | CI | 未実測 | 未実測 | 未実測 |
| 隣接する fail-closed: `Op::Custom` と組み合わせると拒否され、`child` が空 | `decomp_neighbouring_unsupported_op_stays_fail_closed` | CI | 未実測 | 未実測 | 未実測 |
| facade 経由 | `qr_`／`svd_`／`eigh_create_graph_via_facade`（`check_create_graph_family`。`crates/facade/tests/create_graph_facade.rs:552`） | CI | 未実測 | 未実測 | 未実測 |
| 実機 parity: `gpu_extended_ops_match_cpu`（`:826`）のケース表へ qr・svd・eigh を足す。ゲート OFF の既定経路で測る。ゲート ON の決定性は別の行にする | 同左。ゲート ON 用は `decomp_gpu_linalg_gate_on_replay_deterministic`（仮名・`#[ignore]`） | `#[ignore]` | 未実測（#3857） | 未実測（#3859） | 未実測（雛形なし） |

**既存テストの差し替え**（実装 PR の作業。その時点の main で数え直す）

- `fail_closed_cases()`（`crates/autodiff/tests/create_graph_linalg_fft.rs:639`）から分解系 7 行（`:700`〜`:735`）を外す。件数の固定値（`:761` の `assert_eq!(cases.len(), 15)`）は §42・§43 の実装でも変わるので、固定値は本節に書かず実装時に数える。拒否の見本は 44.4 の拒否テストへ移す
- `tape.rs` の `linalg_fft_family_supports_create_graph`（`:5370`）の unsupported 配列から分解系を外す
- **§43.4 との関係**（並行 PR #3896 の記述。本節からは §43 を変えない）: §43.4 が差し替え先に挙げる `QrQ`・svd 系は、#3807・#3808 の後は fail-closed でなくなる。隣接の見本は `Op::Custom` だけにする
- 実機の実行は #3857・#3859 が担う。Linux や開発機の代替値で pass にしない

### 44.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。次は変えない: `RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`、baseline、ガードレール閾値、`STAGE_BOUND_GUARD`（2^125）、FMA 契約、f64 長軸縮約の契約、`EIGH_DEGENERATE_RTOL` と `svd_vjp` の 1e-9（どちらもアルゴリズムの引数で REQ-2 の tolerance ではない）。新しい baseline は作らない
- 1 階は構造上 bit 同一（§21.1(1)）。`cg.grad` は V3 なので CPU では 1 階と bit 一致する
  - 根拠: 再生した兄弟の値は、親の payload と同じ決定的なホスト f64 関数から来る
  - 部分寄与は 1 階と同じくノードごとに計算し `accumulate` で合算する。まとめて 1 回で計算すると丸めが変わるので、そうしない
  - GPU で opt-in ゲートを ON にしたときは REQ-2 だけを主張する
- 二階と孫テープでは構造側の f32 合成が効く
- 必須ベクトル（3 段すべて）: 近接スペクトル（しきい値のすぐ外）、`g=±3e38`、スケール `1e20`／`1e-20`。`1e-20` の SVD は σ² の絶対値判定で縮退として拒否され、1 階と同じ挙動になることを確かめる
- 保証範囲は §27.3・§31.3 に揃える。総括判定を通った入力で、seed の各要素の絶対値が 1 以下のときに限る。三階以上と、真の値が f32 を超える場合は対象外

### 44.6 互換への影響

- **追加のみ**。`docs/api-compat-0.14.0-decision.md` §1.2 項目 3（`Err` が `Ok` になる受理範囲の拡大）にあたり、同 §8 の手順に当てはめても破壊的条件には当たらない
- `Op`（`pub(crate)`）の payload、`QrVars`・`SvdVars`・`EighVars`、`AutodiffError` の variant、公開シグネチャはいずれも変えない。縮退の拒否は create_graph の経路だけで、1 階の受理範囲は変えない

### 44.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `compat-api-scope.md` の適用記録の文案（承認後の実装 PR で書く）
  - #3807 用: 「適用記録（イシュー #3807・親 #3735。承認: <#3767 の回答 URL>）: `QrQ`・`QrR` を create_graph の対象にした（`m ≥ n`・フルランクに限る）。公開名の追加なし。」
  - #3808 用: 「適用記録（イシュー #3808・親 #3735。承認: <URL>）: `SvdU`・`SvdS`・`SvdVh`・`EighValues`・`EighVectors` を create_graph の対象にした（縮退・σ=0 は拒否）。公開名の追加なし。」
- チェック欄
  - [ ] `compat-api-scope.md`（承認後の実装 PR で行う）
  - [x] `docs/README.md` の索引
  - [x] 追跡表（`docs/compat-matrix-ari-tracker.md`）の行 4

### 44.8 ベンチと性能への影響

- 既定経路（forward・`Tape::backward`）は変わらない。増えるのは create_graph の経路だけ
  - 再生は分解 1 つにつき 1 回（push 順序契約を使うので兄弟の数だけ繰り返さない）
  - cgrad 1 ノードあたりの `MatMul` は、QR が 3〜4 本と `Solve` 1 本、SVD が 6〜8 本、Eigh が 3〜4 本
  - 総括判定のホスト走査は 1 階 VJP と同規模（O(mnk) 程度）
- 既定経路に触れないので前後比較は不要。触れた場合は 5 回計測の中央値で比べ、判定規則を計測前に固定する。実機の値は未実測

### 44.9 依存の追加の有無

- 追加なし。許容 12 区分と禁止リストに照らして変化なし。新しい `unsafe` も無いので `docs/license-matrix.md` の更新は不要

### 44.10 方式と式

**共通（多出力 payload の扱い。本節の核）**

- 兄弟の payload（`tape.rs:842`〜`:894`。`QrQ { input, r }` など）は cgrad で定数として使わない。二階には dR/dA・dV/dA・dσ/dA が要るので、子テープ上で追跡される兄弟の写しを使う（§37.10 の「ゲートを定数にしない」と同じ理由）。`for_each_input`（`tape.rs:2194`〜`:2200`）は `input` しか辿らず、兄弟の NodeId は持たない
- 再生は公開メソッドへの自己再生にする（`a_m.qr()`・`a_m.svd()`・`a_m.eigh()`。§21.1(2)）。push 順序は `Var::qr` が `QrQ`→`QrR`（`var.rs:6866`）、`Var::svd` が `SvdU`→`SvdS`→`SvdVh`（`:6915`）、`linalg_ops::eigh` が `EighValues`→`EighVectors`（`linalg_ops.rs:150`）
- 兄弟は **push 順序契約** で取る
  - 親側の検査（`validate_ancestors`）: `QrQ` が `id` なら `QrR` は `id+1`。`SvdU`・`SvdS`・`SvdVh` は `id`・`id+1`・`id+2`。`EighValues`・`EighVectors` は `id`・`id+1`。いずれも同じ `input` を持つこと
  - 子側の検査: 再生した写しの id から兄弟を `Var::from_raw(child, id±k)` で取り、Op と `input` を確かめる
  - 兄弟の写しがすでにある場合（両方とも祖先にある場合）は、それから offset で導いて再生を 1 回で済ませる
  - mirror の表には祖先だけを登録し、祖先でない兄弟は cgrad の中でだけ取る。`build_mirror`（`create_graph.rs:588`）のシグネチャは変えず、状態も持たない
- 値は V3: `push_v3`（`create_graph.rs:986`）に、既存の 1 階ホスト関数を子の兄弟の値で呼んだ結果を入れる。本体の関数と数値は変えない
- 構造は V1 の f32 合成、マスクは V2 にする
  - 対角・三角はホスト定数の bool マスクを `where_cond` に渡して作る。`g.mul(0/1 定数)` は使わない（`inf·0=NaN` になるため。§21.1(3)）
  - 0 除算になりうる位置は「安全な分母」で囲む: `D_safe = where(eye, 1, D)` としてから `where(eye, 0, 1/D_safe)` を取る
- MatMul は `matmul_fp32_strict` を使う（§14a）

**QrQ・QrR（V3 ＋ f32 構造。`m ≥ n` かつフルランクに限る）**

- QrQ の部分寄与（dR = 0）: `M = −gᵀQ_m`。QrR の部分寄与（dQ = 0）: `M = R_m gᵀ`
- 以降は共通: `C = copyltu(M) = where(下三角〈対角を含む〉マスク, M, Mᵀ)`、`inner = (QrQ なら g、QrR なら 0) + Q_m C`、`dA = solve(R_m, innerᵀ)ᵀ`
- 積む Op: `Transpose`・`Contiguous`・`MatMul`・`Where`・`Add`・`Neg`・`Solve`
- 「縮退」に当たるのは rank 落ち（R_ii = 0）で、事前に拒否する。R の対角を非負にする符号正規化は、フルランクの近傍では局所的に一定

**SvdU・SvdS・SvdVh（V3 ＋ f32 構造。縮退と σ=0 を拒否）**

- 子テープ上で σ_m から次を作る: `s2 = σ_m⊙σ_m`、`D_ij = σj² − σi²`（reshape した s2 の broadcast 差）、`F = where(eye, 0, 1/where(eye, 1, D))`、`inv_s = 1/σ_m`（σ = 0 は事前に拒否済み）
- SvdU の部分寄与: `J = (U_mᵀg − gᵀU_m)⊙F`、`term1 = U_m (J⊙σ の列 broadcast) Vh_m`、`term2 = (g⊙inv_s) Vh_m − U_m((U_mᵀ(g⊙inv_s)) Vh_m)`
- SvdS の部分寄与: `(U_m⊙bcast(g)) Vh_m`
- SvdVh の部分寄与: `dV = gᵀ`、`K = (V_mᵀdV − dVᵀV_m)⊙F`、`term1 = U_m (σ の行 broadcast⊙K) Vh_m`、`term3 = U_m(inv_s⊙g) − U_m(((inv_s⊙g) V_m) Vh_m)`
- いずれも k×k を経由する結合順にし、m×m・n×n を作らない（1 階 `svd_vjp` と同じ）
- σ = 0 を拒否する理由: 1 階は `1/σ` を「`σ == 0` なら 0」と区分的に扱っているが、二階は定義されない（σ(A) は σ = 0 で |x| と同型に微分できない）

**EighValues・EighVectors（V3 ＋ f32 構造。縮退を拒否）**

- EighValues の部分寄与: `ga = (V_m⊙bcast(g)) V_mᵀ`
- EighVectors の部分寄与: `X = V_mᵀ g`、`skew = 0.5(X − Xᵀ)`、`E_ij = λ_j − λ_i`、`middle = where(eye, 0, skew / where(eye, 1, E))`、`ga = V_m middle V_mᵀ`
- 両者に共通する下三角への集約: `where(狭義下三角マスク, ga + gaᵀ, where(eye, ga, 0))`。forward は下三角しか読まないので勾配も下三角へ集約する（非対角は 2 倍、上三角は 0）。2 倍は 2 のべき乗で丸めに影響しない
- **1 階との意図的な違い**: 1 階は固有値だけの損失なら縮退でも受理する（`gV ≡ 0` のとき検査を省く）。create_graph は、Eigh・Svd のノードが追跡中の祖先にあれば、どの兄弟を使う損失でも縮退を拒否する。理由は 2 つ
  1. 固有値だけの損失でも二階 `d²λ_k` は `Σ_j 2(v_jᵀ dA v_k)²/(λ_k−λ_j)` を含み、縮退で発散する
  2. 構造 `V_m diag(g) V_mᵀ` は子テープの `EighVectors` を通るので、二階の逆伝播で `eigh_vjp` に非ゼロの `gV` が届き `InvalidArgument` になる
- 例外として、クラスタ内で `g` が一定の損失（`trace` など）は数学的には滑らかで、射影子の形の構造なら受理できる。ただし構造が別物になるので推奨せず、論点 3 として戻す

### 44.11 閉包性と族間の依存

- 子テープへ積む Op
  - 構造側: `Transpose`・`Contiguous`・`MatMul`・`Where`・`Add`・`Mul`・`Reshape`・`BroadcastTo`・`Solve`・`ScalarUnary`（Neg）・`ScalarBinary`（Sub・Div・Mul）・定数 `Leaf`
  - V3 のタグ: `Contiguous`
  - 自己再生: 7 Op 自身
- 基準時点で、構造側はすべて true 側にあることを確かめた。実装前に origin/main で再確認する
- 依存: #3086（`Solve`。実装済み）→ QR。孫テープでは分解の Op 自身が再生されるので、QR の 2 Op は #3807 で、SVD の 3 Op と Eigh の 2 Op は #3808 で、それぞれ同じ PR の中でまとめて true にする。push 順序契約の共通ヘルパー `decomp_siblings` は #3807 で入れ、#3808 が使う。したがって #3807 → #3808 の順にする
- §21.4 の依存順に 1 行足す扱いとする（§21.4 の本文は書き換えない）

### 44.12 fail-closed・総括判定・GPU の forward

- 総括判定は §31.3 の `guard_inv`・`guard_solve`（`linalg_fft`）と同型にする。f64 の参照で構造の各段を求め、次のどれかなら拒否する: 非有限、`STAGE_BOUND_GUARD`（2^125）以上、非零なのに f32 の正規化最小値未満、二階の上界が 2^125 以上
- 各 Op の段と二階の上界の形: QR の段は `M`・`C`・`inner`・`dA`（上界は R⁻¹ の冪を含む）、SVD の段は `F`・`J`・`K`・`term1〜3`（上界は `1/min gap²` と `1/σ_min²` を含む）、Eigh の段は `skew/E` と `ga`（上界は `1/min|E|²` を含む）。具体的な冪は実装 PR で確定し、本節には形だけを書く。閾値は不変
- §21.6 の判定順・網羅 match・未知 variant を false に倒す規約は弱めない
- **GPU の forward**
  - SVD は CUDA・Metal とも `Unsupported` で、ホストの f64 へフォールバックする。QR は CUDA（`crates/backend-cuda/src/ops.rs:6494`）と Metal（`crates/backend-metal/src/ops.rs:4512`）に、Eigh は CUDA だけ（`ops.rs:6527`）にデバイスカーネルがある。いずれも opt-in ゲート `linalg_gate_prepare` の後ろで、既定は OFF（ホストへフォールバック）。ROCm は未実装。facade の opt-in 関数は未公開（追跡表の行 6）
  - 既定では 7 Op の forward はすべてホストの `eval::linalg` で走り、構造の Op（`MatMul` など）はデバイスで走る。#3857・#3859 が測るのは「デバイスとホストの往復を含む経路」で、新しいカーネルは作らない
  - ゲート ON は facade の opt-in が未公開（#3405）なので Phase 10 の主対象にしない。決定性の確認行だけを `#[ignore]` で置く。値はすべて未実測

### 44.13 Phase 5 の段分け（2h 単位）・セキュリティ観点・スコープ外

- **#3807（QR）**
  1. 兄弟の push 順序契約: 親側の検査、子側の検査、ヘルパー `decomp_siblings`、`replay_op` の腕と単体テスト
  2. QR の事前拒否（`m<n`・rank 落ち）と総括判定 `guard_qr`、V3 ＋構造の cgrad
  3. FD テスト・孫テープ・拒否テスト・m×m を作らないテスト
  4. 既存の fail-closed テストの差し替え（QR 分）と facade テスト
- **#3808（SVD・Eigh）**。E 行列が 1 つで済む Eigh を先にする
  1. Eigh: 縮退の事前拒否、下三角への集約を含む cgrad、下三角パラメータでの FD テスト
  2. SVD: F 行列の安全な構築、σ=0 の拒否、U・S・Vh の cgrad
  3. 総括判定と、縮退・近接スペクトルの拒否テスト
  4. 既存テストの差し替え（残り）、facade テスト、`gpu_extended_ops_match_cpu` のケース追加
- 実機は #3857・#3859 に任せる。実装 PR は `Refs` にし、Phase 10 の実測 PR が閉じる
- **セキュリティ観点（OWASP）**
  - A03: forward の検証（rank 2・正方・有限）を通った値だけが届く。push 順序契約と `m≥n` などは子テープへ書く前に検査する
  - A04: m×m の中間行列を作らない（縦長 `[100000,1]` で 10^10 要素の確保を避ける）。総括判定のホスト走査は 1 階 VJP の規模に収め、拒否時は子テープを空に保つ
  - A06: 依存を追加しない。A08: 総括判定と網羅 match を迂回する経路を作らない
- **スコープ外**: `MatrixNorm` の `Nuc`／`Spectral`、縮退クラスタで `g` が一定の損失を受理する射影子の構造、横長 QR の二階（1 階も未対応）、GPU の opt-in ゲート ON の公開（#3405）、他の B 区分（#3729〜#3734）、C 区分、f64 テープ（#3722）、GPU 実機 parity（#3857・#3859）と測り方（#3739）
- 本設計の PR は `Closes #3735`、`Refs #3807 #3808 #3767 #3719 #3739 #3857 #3859`

### 44.14 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 族の採否 | 7 Op を実装する／QR だけ実装する／対象外 | 7 Op を実装する | 実装へ進めず fail-closed を維持 |
| 2. 兄弟の取得方式 | push 順序契約（1 回再生）／重複して再生／側表／`Op` に NodeId を追加 | push 順序契約 | 同上 |
| 3. 縮退の扱い | 追跡中の祖先にあればどの兄弟の損失でも拒否／1 階と同じく `gV≡0` なら受理／クラスタ内で `g` が一定なら射影子の構造で受理 | どの兄弟でも拒否 | 同上 |
| 4. SVD の縮退判定 | 既存の絶対値判定 1e-9 のまま／create_graph だけ相対判定（定数の新設は要承認） | 既存のまま | 同上 |
| 5. σ = 0（rank 落ちの SVD） | 拒否／1 階と同じ区分的な扱いで受理 | 拒否 | 同上 |
| 6. 値の方式 | V3（CPU で bit 一致）／V1（REQ-2 のみ） | V3 | 同上 |
| 7. QR の範囲 | `m ≥ n` かつフルランクだけ／横長も（1 階の拡張が要る） | `m ≥ n` だけ | 同上 |
| 8. 非有限の上流 `g` | 総括判定で拒否／伝播 | 拒否（§31.3 と同じ） | 同上 |
| 9. GPU parity の判定方式 | #3739 に従う（tolerance は変えない）／別方式 | #3739 | 同上 |
| 10. 空分解 `k==0` | 拒否／自明に受理 | 拒否 | 同上 |
| 11. `MatrixNorm` の `Nuc`／`Spectral` の再検討 | #3808 の後に別イシューで再評価／現状の結論を維持 | 起票の要否だけを問う（起票には承認が要る） | 起票しない |
| 12. 隣接見本 | `Op::Custom` だけ／分解系を残す | `Op::Custom` だけ | 同上 |

### 44.15 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・`STAGE_BOUND_GUARD`・`EIGH_DEGENERATE_RTOL` の値・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 45. 設計記録（イシュー #3736・親 #3719。create_graph の拒否範囲・LayerNorm／RmsNorm／BatchNorm）

### 45.0 位置づけ・承認根拠・境界・推奨

- **追記（#3809）**: 案 A（S0）は #3767 の回答（2026-11-01）で承認され、#3809 で実装済み（実装記録は §69）。以下の本文は設計時点の記述のまま残す。
- **状態**: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md`・閾値は変えない
- **基準**: `origin/main` の `ad4213dd1`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: `Op::LayerNorm`・`Op::RmsNorm`・`Op::BatchNorm` の `create_graph`（`hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` が使う子テープ方式）が、入口検査と構造段の上界判定で拒否している入力。§27.2（`docs/autodiff-higher-order-grad-decision.md`）は「S2 か、代替の S0 前スケーリングか」を所有者へ戻していた。本節はその設計を書く。追跡表（`docs/compat-matrix-ari-tracker.md`）の項目 5
- **根拠**: §21.1、§21.3、§27.2・§27.3、§28.3・§28.5
- **後続**: 実装は #3809。承認は #3767、GPU parity の測り方は #3739、実機は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777
- **推奨: 実装する（案 A = S0 前スケーリング。入口検査の (b)(c) だけを受理へ移す）**。理由は次の 3 つ
  1. 恒等式 `LN(x; eps) = LN(x/p; eps/p²)` を使うと、二階の項を手で書く必要が無い。二階は子テープ上の自動微分が `Div` を通して得るので、Hessian が「有限のまま誤値」になる構造的な危険が無い（45.11）
  2. 残る危険は overflow／underflow だけで、既存の構造段の判定（`check_structure_stages`）が fail-closed で拾う
  3. `[3e38, -3e38]` のような有限入力で `hvp` が使えないままになる実害がある（現状は型付きエラー）

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | S0 前スケーリング。(b)(c) に当たる行だけ `x` を 2 のべき乗 `p` で割ってから既存の S1 構造に入れ、dx の出力を `p` で割って戻す | 二階の項を手で書かない。Hessian の構造的な誤値が起きない。1 階の値は bit 同一のまま | 構造に除算の段が 1 つ増える。underflow の扱いを書く必要がある（45.12） |
| B | S2。ホストで統計量（`mean`・`rstd`）を f64 で求め、定数として `push_eager` し、二階の項を解析式で手書き合成する | 中間値が f32 を超えない | 手書きの項が 1 つ欠けると Hessian が有限のまま誤値になり、有限性のプローブでは検出できない。塞ぐには項ごとの f64 参照テストが要り、§27.2 が「1 イシューの粒度を超える」とした理由そのもの |
| C | 対象外。現状の fail-closed を恒久契約にする | 費用ゼロ | 上記の実害が残る |

### 45.1 公開形

- 該当なし。新しい公開名は増えない。`Tape::backward_create_graph` と、それを使う `hvp`・`jvp`・`jacfwd`・`jvp_multi`・`jvp_create_graph` が受理する入力の範囲が広がるだけ
- `crates/facade/tests/api_surface.rs` には Norm の create_graph の拒否範囲を固定する否定ガードも保留 doctest ガードも無い。反転対象は無い
- **実装 PR（#3809）が直す記述**: `crates/autodiff/src/create_graph_norm.rs` のモジュール doc「拒否条件」節（`:36` 付近）、`reject()`（`:108`）のメッセージ（§27・§28 に §45 を足す）、`tape.rs:2526` の `supports_create_graph` の周辺 doc、facade `crates/facade/src/lib.rs:1168`・`:1239` の「設計記録 §27・§28」の参照

### 45.2 rustdoc と doctest

- 新しい公開 API が無いので、必須の doctest は無い
- 任意で、facade の `backward_create_graph` に CPU だけで通る広い偏差の行（例 `[3e38, -3e38]`、`g = 1`）の受理例を足してよい。GPU の例は置かない
- 失敗系は `compile_fail` に頼らない。実行時の `Err(AutodiffError::Backward(_))` との一致と `child.is_empty()` で確かめる（`compile_fail` はコードを照合しないため。stable rustdoc の実測）

### 45.3 エラー型

- 新しい variant は足さない。拒否は従来どおり `AutodiffError::Backward(String)`
- スケール指数 `k` の計算と、(b)(c) に当たるかの判定は、子テープへ書く前（入口検査 `validate_norm_s1`〈`create_graph_norm.rs:123`〉・`validate_batch_norm`〈`:970`〉）に行う。構造段の判定 `check_structure_stages`（`:338`）は、スケール後の領域で従来どおり構造を組む前に走らせる。拒否は `backward_create_graph` のロールバックで `child` を空に戻し、同じ `child` で再試行できる
- `n·spatial` と `hidden` の積は既存どおり `checked_mul`。本番経路で `unwrap`／`expect` を使わない

### 45.4 テスト計画

名前は案で、実装 PR で確定する。CI の行は既存の `crates/autodiff/tests/create_graph_norm.rs`・`create_graph_batch_norm.rs` へ足す。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 受理へ移す入力で、1 階が素の `backward` と bit 同一、`cg.grad` が REQ-2 で一致し、1 階・`cg.grad`・孫テープ再生の 3 段が有限 | `layer_norm_prescaled_rows_three_stages_finite`、`rms_norm_prescaled_*` | CI | 未実測 | 未実測 | 対象外（全面フォールバック） |
| 二階の値（混合項 `∂dw/∂x`・`∂dx/∂w`、`w`・`b` の二階）がホスト f64 の参照と一致 | `layer_norm_prescaled_hessian_matches_f64_reference` | CI | 未実測 | 未実測 | 対象外 |
| BatchNorm train のチャネル行で同上 | `batch_norm_prescaled_*` | CI | 未実測 | 未実測 | 対象外 |
| 同じ行を S0 あり（強制 `k`）と S0 なし（S1 のみ）で組んだとき、受理域の中程度の `x` で `cg.grad`・二階が REQ-2 で一致（S0 の構造が値を変えないことの直接確認） | `layer_norm_prescale_forced_k_matches_s1` | CI | — | — | — |
| 拒否を残す入力（45.13 の表）が拒否され、`child` が空で再試行できる | 既存 `layer_norm_rejects_unsafe_inputs_and_keeps_child_empty`・`rms_norm_rejects_unsafe_inputs_and_keeps_child_empty` の縮小 | CI | — | — | — |
| 掃引に広い偏差の行を足しても「受理なら有限・一致、拒否なら `child` 空」が成り立ち、受理と拒否の両方が出る | 既存 `sweep_every_structure_path_is_finite_or_rejected` の拡張 | CI | — | — | — |
| 判定（`stage`）を一時的に常に通すと掃引が落ちる（置き換えの確認。§28.6 と同じ確かめ方を S0 経路にも適用） | 手動確認 | 手動 | — | — | — |
| facade 経由の受理例 | `crates/facade/tests/create_graph_facade.rs` に `*_prescaled_create_graph_via_facade` | CI | 未実測 | 未実測 | 対象外 |
| CUDA／Metal の parity | `create_graph_norm_prescale_cuda_parity`／`create_graph_norm_prescale_metal_parity`（後者は `cfg(target_os = "macos")`）。置き場と名前は #3776・#3777 の確定まで仮。測り方は #3739 | `#[ignore]` | 未実測 | 未実測 | 対象外 |

- 二階の値の参照は、テスト内のホスト f64 実装による 5 点中央差分とする。`h` は `x` のスケールに比例させる。判定式・tolerance は変えない
- **値テストの検出力に関する注意**: `|x| ~ 3e38` の行では、真の `∂²L/∂x²` が約 `1/σ²`（`σ ~ 3e38` で約 1e-77。f32 では 0 に丸まる）、混合項 `∂dx/∂w` が約 `g·rstd`（約 3e-39）で、いずれも REQ-2 の絶対誤差 1e-5 より小さい。このため極端な行の値テストは「有限で 0 近傍」を確かめるだけで、式の誤りを検出する力が弱い。値の正しさは上の「強制 `k`」テストと、S0 が発動するぎりぎりの広さの行（`x_i − x_0` が f32 最大に近い行）で確かめる。判定の下限は実装 PR で f64 スクリプトにより実測してから書く
- 実機の実行は #3857・#3859 が担う。Linux や開発機の代替値で pass にしない

### 45.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・`STAGE_BOUND_GUARD`／`MEAN_OVERFLOW_GUARD`／`TINY_DEVIATION_GUARD` は変えず、新しい baseline も作らない
- 1 階の値（`layer_norm_vjp_rows`・`rmsnorm_vjp_rows`・`batch_norm_vjp_channels`）は元の `x` で計算するので bit 同一のまま。S0 は構造（二階の経路）にだけ入る
- FMA 契約と f64 長軸縮約の契約（`.claude/rules/coding-rust.md`）には触れない
- `p` は 2 のべき乗なので、`x/p` と `dx'/p` は（underflow しない範囲で）丸めなしの厳密な除算になる。`eps' = eps/(p·s')²` は f64 で計算して f32 へ丸める。`p = 2^127` のとき `eps'` は f32 の最小正規数より小さく 0 に丸まる（`eps = 1e-5` なら約 2e-77。f64 スクリプトで確認）。S0 が発動する行は偏差が大きく、スケール後の分散は `1/n` 規模以上なので、`eps' = 0` でも `rstd` は有限で、真の `eps` の寄与（相対約 1e-77）は f32 の丸めの下に埋もれる。tolerance を使って隠す扱いではない
- 保証範囲は §27.3 と同じ書き方にする: 判定を通った入力に限る。seed の各要素は絶対値 1 以下。三階以上は対象外
- 実測した前提（f64 と f32 の模擬）: `[3e38, -3e38]` の f32 の `x_1 − x_0` は `-inf`。`[-2e38, 1e38, 1e38]` は差が有限（約 3e38）でも `Mean` の部分和が `inf`。どちらも `k` は 127 を超えるので 127 にクランプし、スケール後の最大絶対値は約 1.76（`3e38 / 2^127`）になる

### 45.6 互換への影響

- **該当なし**。`api-compat-0.14.0-decision.md` §8 の手順で引くべき公開型に触れない（公開名・シグネチャ・`AutodiffError` の variant は不変）
- 一部の入力が `Err` から `Ok` に変わる挙動の変化だけを注記する。拒否の範囲を狭める変更で、既存の成功入力の結果は変わらない（1 階は bit 同一、S0 は (b)(c) の行だけで発動し、いま受理している入力の子テープの構造は変わらない）

### 45.7 適用記録・索引・追跡表

- 公開状態: 未公開（公開型の変化なし）
- `docs/compat-api-scope.md` の適用記録は承認後の実装 PR（#3809）で書く。文案: `**適用記録（イシュー #3809・親 #3736。承認: <#3767 の回答 URL>）**: LayerNorm・RmsNorm・BatchNorm の create_graph で、f32 の差・部分和が overflow する入力を S0 前スケーリングで受理へ広げた。公開名の追加なし。` 0.14.0 の移行ノート（#3780）の該当欄も実装 PR で更新する
- [x] compat-api-scope（#3809 で §69 とともに記入済み）
- [x] `docs/README.md` の索引
- [x] 追跡表（項目 5 に §45 を追記）

### 45.8 ベンチと性能への影響

- 既定経路（`Tape::backward`・forward）の演算は変えない
- S0 は (b)(c) に当たる行だけで有効にする。それ以外の行では `p = 1` とし、ノードを足さない。S0 が発動する行の費用は `Div` 2 段（`x/p`、`dx'/p`）と `p` の定数列で、行数に比例する
- 掃引テストの CI 時間の参考値は §28.6 の「約 16 秒（デバッグ）」。それ以外の値は未実測。既定経路に触れた場合だけ、5 回計測の中央値で前後を比べ、判定規則を計測前に固定する

### 45.9 依存の追加の有無

追加なし。許容 12 区分と禁止リストに照らして変化なし。新しい `unsafe` も無い。

### 45.10 現状の拒否の棚卸し（2 つの軸を分ける）

- **入口検査**（親テープの `x` だけで決まる。`validate_norm_s1`・`validate_batch_norm`）
  - LayerNorm／BatchNorm train: (a) 非有限要素、(b) f32 の `x_i − x_0` が非有限、(c) `hidden · max|x_i − x_0| ≥ 2^125`、(d) `eps == 0` かつ `max|x_i − x_0| < 2^-100`
  - RmsNorm: (a)、(d') `eps == 0` かつ全ゼロ行
  - BatchNorm eval: `x`・`mean`・`var` の非有限要素
- **構造段の上界判定**（`check_structure_stages`。`g`・`w`・`rstd` との組み合わせで構造の各段と二階の逆伝播の cotangent が `2^125` 以上になる入力を拒否する）。§28.5 の Codex 3・6・7、§27.3 のレビュー例、eval の `x − mean` overflow がこれに当たる
- **S0 が動かすのは入口検査の (b)(c) だけ**で、構造段の判定には触れない。(b)(c) を通った行も、構造段の判定を通らなければ拒否される

### 45.11 方式比較（S0 と S2）

- **S2**: ホストで f64 の統計量を求めて定数ノードにし、二階の項を解析式で手書き合成する。定数ノードは子テープ上で `x` に依存しないので、手書きの項が 1 つでも欠けたり誤ったりすると、Hessian は**有限のまま誤値**になる。有限性のプローブ（受理なら全段が有限で一致）では検出できず、孫テープ再生（`jvp_create_graph`）でも定数の微分は 0 として扱われる。塞ぐ手段は 2 つあり、どちらも費用が大きい: (1) 値が 0 で微分が恒等の項 `x − const(x)` で接線を運ぶ、(2) S1 経路と重なる受理域での突合と f64 参照 Hessian のテスト
- **S0**: `p` を行ごとの 2 のべき乗にする。RmsNorm と BatchNorm train も同じスケール不変性（分子・分母が同次）を持つ。子テープ上で `x' = Div(x, p)` を作り、既存の S1 構造（`x'`・`eps'`）の dx 出力を `Div(dx', p)` で戻す。二階は自動微分が `Div` を通して自動で得る。**手書きの二階の項が無い**ので、Hessian の構造的な誤値は起きない
- 結論: 推奨は S0（案 A）。所有者が S2 を望む場合の費用は上の (1)(2) で、別 issue で設計する（45.19 の論点 1）

### 45.12 S0 の構造と式

- `p = 2^k`。`k` は行の `max|x_i|` から `max|x_i| / 2^k ≤ 1` となる最小の `k ≥ 0`、ただし上限 127 にクランプする（`max|x_i| > 2^127` のとき `|x'_i| < 2`）。`p` は縮小方向だけに使い（`k ≥ 0`）、小さなスケールは S1 の行スケール `s` が引き続き扱う
- **適用条件**: その行が (b) か (c) に当たるときだけ `p > 1` にする。それ以外は `p = 1` で、ノードを足さない
- **構造段の判定**はスケール後の領域（`x'`・`eps'`）で既存の `check_structure_stages` をそのまま走らせる。`/p` の段は値を縮めるだけ（`p ≥ 1`）で、二階の逆伝播でも seed を縮めるだけなので上界は保たれる。fail-closed の透明性のため、`/p` の段も判定の段として明示する
- **指数の範囲**: `s'·p` を 1 個の f32 定数にしない。`Div(·, s')` と `Div(·, p)` を別ノードにする。各定数は `[2^-126, 2^127]` に収まる
- `p` は `[rows, 1]` の定数列として broadcast する。BatchNorm train ではチャネル行ごとに同じことをする。**eval は固定統計に対してスケール不変ではない**ので S0 を適用しない
- **underflow**: 行の最大値の f32 の ulp より下の情報は、元の f32 の `x_i − x_0` でもすでに失われている。S0 で出る underflow（`dx'/p` が非正規数や 0 になる）は、真の `dx ~ g·rstd` が約 1e-39 規模の行で起きるもので、REQ-2 の絶対誤差 1e-5 のうえでは一致とみなせる。実質的な損失にならないことを実装 PR のテストで確かめる（45.4 の値テストの注意と同じ）

### 45.13 拒否を残す入力／受理へ移す入力

| 入力 | 現状 | 提案 | 理由 |
|---|---|---|---|
| (a) 非有限要素 | 拒否 | 拒否のまま | 1 階も非有限で、契約の外 |
| (b) f32 の `x_i − x_0` が非有限（例 `[3e38, -3e38]`） | 拒否 | 受理へ（S0）。ただし構造段の判定を通った場合に限る | スケール後は差が 4 未満 |
| (c) `Mean` の部分和の overflow（例 `[-2e38, 1e38, 1e38]`） | 拒否 | 受理へ（S0）。同上 | スケール後は `hidden · 4` 未満 |
| (d) `eps == 0` の定数行・極小偏差行 | 拒否 | 拒否のまま | 定数行は真の微分が未定義。極小偏差は `rstd ≥ 2^100` で、真の二階も f32 を超えうる |
| (d') RmsNorm の `eps == 0` 全ゼロ行 | 拒否 | 拒否のまま | 真の微分が未定義 |
| BatchNorm eval の非有限要素 | 拒否 | 拒否のまま | (a) と同じ |
| BatchNorm eval の `x − mean` overflow | 拒否 | 拒否のまま | S0 は適用外（固定統計） |
| 構造段の判定による拒否（大きな upstream など） | 拒否 | 拒否のまま（本節の範囲外） | 論点 3 として所有者へ戻す |

- (d) の境界を「厳密な定数行だけ」に狭める案は、論点 2 として所有者へ戻す

### 45.14 §28 で撤去した前置スケールとの違い

§28.5 が撤去した方式は次の 3 点を持っていた: (1) upstream `s_g` のスケールとその打ち切り、(2) `±100` 段の 2 のべき乗の掛け戻し（拡大方向）、(3) 無条件の適用。S0 との違い:

- `x` だけを縮小方向に割る。掛け戻しはせず、`dx'` を `p` で割って戻す
- (b)(c) の行だけに適用する。レビューが指摘した「同符号の巨大入力で余計な倍率」の例（`[3e38, 2.9e38]`）は (b)(c) に当たらないので S0 は発動しない
- 後段に構造段の総括判定（`2^125`）を置く。撤去時には、この総括判定が後ろに無かった

### 45.15 正のプローブの更新計画（#3809 で差し替える既存テスト）

- `create_graph_norm.rs`: `layer_norm_rejects_unsafe_inputs_and_keeps_child_empty`（`:555`）から (b)(c) の行を外し、受理テストへ移す。(a)(d) の行は残す。`rms_norm_rejects_unsafe_inputs_and_keeps_child_empty`（`:563`）は変更なし。`sweep_rows`（`:849`）と `sweep_every_structure_path_is_finite_or_rejected`（`:885`）に広い偏差の行を足す。`review_examples`（`:776`）・`review_examples_are_rejected_with_empty_child`（`:831`）のうち入口の (b)(c) に依存する例があるかは実装時に確かめる
- `create_graph_batch_norm.rs`: `review_examples`（`:267`）の Codex 5・8（`[3e38, -3e38]`・`g = 1e38` 系）は**期待値を反転しない**。入口は通るが構造段の判定で拒否される見込みで、拒否の理由が入口の (b) から構造段へ変わる。結果は #3809 で実行して確かめ、受理された場合は全段が有限で一致することを確かめる。同じ `x` で `g = 1` の変形を足して期待値を受理にし、`rejected_review_examples_at_moderate_scale_are_accepted`（`:350`）も見直す。掃引（`:458`・`:507`）にも広い偏差のチャネル値を足す
- `create_graph.rs`: `batch_norm_create_graph_overflow_regression_vectors_are_finite_or_rejected`（`:4523`）の `[3e38, -3e38]` の扱いを同じ規則で分ける
- プローブの契約は従来どおり: 受理なら 1 階・`cg.grad`・孫テープ再生が有限で一致、拒否なら `child` が空

### 45.16 実装の段分け（#3809。2h 単位の目安。起票と分割は承認後で、本 PR では行わない）

1. 入口検査の分岐を (b)(c) 用の S0 へ切り替え、`k` を計算する
2. 構造に `Div(x, p)`・`Div(dx', p)` を入れ、判定の段を足す（LayerNorm・RmsNorm の共通関数）
3. BatchNorm train のチャネル行へ展開する
4. テストの差し替えと追加（強制 `k` の比較、f64 参照の Hessian テストを含む）
5. rustdoc・決定記録・適用記録・追跡表・facade のテスト

### 45.17 セキュリティ観点（OWASP Top 10）

- A03: テンソル値は外部入力として扱う。`k` の計算と判定は子テープへ書く前、確保の前に行い、拒否は型付きエラーにする
- A04／A08: 黙った誤値（Hessian）を構造で防ぐのが S0 を推す理由。tolerance・判定の閾値を緩めない。判定の迂回経路を作らない
- A06: 依存を追加しない

### 45.18 スコープ外・Closes／Refs

- 構造段の判定による拒否を狭めること（S2 の再検討）は範囲外。所有者の承認なしに起票しない（`.claude/rules/out-of-scope-tracking.md`）
- Det 系は #3737、`padding_idx` は #3738、GPU の測り方は #3739 の範囲
- 本 PR は受け入れ条件がすべて docs なので `Closes #3736` でよい

### 45.19 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 方式 | A S0／B S2／C 対象外 | A | 確認があるまで実装へ進めない（fail-closed を維持） |
| 2. (d) の境界 | 現状維持／厳密な定数行だけに狭める | 現状維持 | 同上 |
| 3. 構造段の判定による拒否 | 範囲外のまま／別 issue で S2 を設計 | 範囲外のまま。起票は承認後 | 同上 |
| 4. BatchNorm eval の `x − mean` overflow | 拒否のまま／別方式 | 拒否のまま | 同上 |
| 5. 実機 parity | #3857・#3859 の範囲に S0 経路を含める／含めない | 含める | 同上 |

### 45.20 変えていないもの

コード・公開 API・rustdoc・1 階の値・tolerance・baseline・閾値・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`docs/compat-api-scope.md`。

## 46. 設計記録（イシュー #3737・親 #3719。create_graph の拒否範囲・Det／Inv／Solve／SlogdetLogAbsDet）

### 46.0 位置づけ・承認根拠・境界・推奨

- 状態: **設計記録のみ**。承認は #3767 の回答待ちで、本節は承認を代行しない。コード・公開面・rustdoc・tolerance・baseline・`STAGE_BOUND_GUARD`・`docs/spec` は変えない。基準 sha は `f8dd5e53f`。並行する設計 PR が §44・§45 を使うため §46 とした。
- 実装状態: 承認済み（#3767 の回答コメント 2026-11-01）。`Det` は #3810 で実装済み（実装記録は §70）。`Inv`・`Solve`・`SlogdetLogAbsDet` は対象外として恒久化した。
- 対象: `Det`・`Inv`・`Solve`・`SlogdetLogAbsDet` の 4 Op（追跡表 `docs/compat-matrix-ari-tracker.md` の項目 5）。#3086（§31）は総括的な適用判定で実装済みで、判定に当たる入力は `AutodiffError::Backward` で拒否している。§31.5 の論点 1 は「拒否せず §21.2 の行別スケール＋チャンクで受理へ広げるか」を所有者へ戻していた。本節はその設計である。
- 根拠: §21.1・§21.2（`Det` の数値契約の段落）・§27.3・§31.1・§31.3・§31.5。これらは設計方針の根拠であって承認ではない。
- 後続: 実装 #3810、承認 #3767、GPU の測り方 #3739、実機 #3857（`<cuda-node>`）・#3859（`<metal-node>`）。
- 推奨（Op ごと）:

| Op | 推奨 | 方式 | 理由 |
|---|---|---|---|
| `Det` | 実装する | §21.2 の行別スケール＋2 のべき乗チャンク。値は V3（`det_vjp` を `push_v3`） | `det` が f32 を超えても 1 階・二階が有限な入力がある。二階は厳密な 2 のべき乗の `Mul` を自動微分が通るだけで、手書きの二階項が無い |
| `Inv` | 対象外にする（現行の判定を恒久的な契約とする） | - | 1 階が `X²g`、二階が `X³g` の規模で伸びる。途中の段が溢れる入力は、ほぼ真の値も f32 を超える |
| `Solve` | 対象外にする | - | 同上。`B` 側のスケール案は 46.20 の選択肢として残す |
| `SlogdetLogAbsDet` | 対象外にする | - | 1 階が `gX`、二階が `gX²` の規模で同様 |

案の比較（Det を中心に）:

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | `Det` だけ行別スケール＋チャンク（V3）。他 3 Op は対象外 | 手書きの二階項が無く構造的な誤値が出ない。既存の判定と閾値を使える | `Det` の構造に `Mul` の段が増える。判定の式を書き直す必要がある |
| B | 4 Op すべてに S2（f64 定数＋二階の手書き合成） | 中間値が f32 を超えない | 手書きの項が欠けると Hessian が有限のまま誤値になり、有限性のプローブで検出できない（§45 と同じ論拠）。項ごとの f64 参照テストが要る |
| C | V4（専用 VJP の Op） | 桁落ちの拒否も救える | §4・§5 が一般方針として退けている。孫テープ再生のため専用 Op の VJP も再生可能にする必要がある |
| D | 4 Op すべて対象外（現行のまま） | 費用ゼロ | `det` が溢れる有限勾配の入力（`diag(1e20,1e20)`）で `hvp` が使えないまま |

- 境界: LayerNorm 系（#3736）、Embedding（#3738）、他の B 区分（§43 ほか）、分解系、`Stft` は扱わない。

### 46.1 公開形

- 該当なし。公開名とシグネチャは変わらない（`Var::inv`・`solve`・`det`・`slogdet` は公開済み）。変わるのは `Det` で受理する範囲だけ。
- `crates/facade/tests/api_surface.rs` に、線形代数の create_graph を拒否する否定ガードや保留 doctest ガードは無い。あるのは `LINALG_OPS_FN_NAMES` の正のインベントリだけで、**反転するガードは無い**（§43.1 と同じ）。
- 実装 PR への注意: `fn det`・`fn inv` と同名の関数を新たに宣言するとインベントリが fail-closed で落ちる。ヘルパー名は `det_row_scaled_cgrad`・`guard_det_scaled` のようにする。

### 46.2 rustdoc と doctest

- 必須の doctest は無い。任意で、facade の `backward_create_graph` に CPU だけで通る `diag(1e20,1e20)` の `Det` の HVP 例を足してよい。GPU の例は置かない。
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` との一致と `child.is_empty()` で確かめる。

### 46.3 エラー型

- 新しい variant は足さず `AutodiffError::Backward(String)` のままにする。経路の選択と判定は子テープへ書く前（`guard_det_like` とその拡張）に行い、拒否されたら呼び出し側のロールバックで `child` を空に戻して再試行できるようにする。
- 本番経路で `unwrap`／`expect` を使わない。チャンクの指数の和は `i32`／`i64` の checked 演算で求め、範囲外は fail-closed にする。

### 46.4 テスト計画

名前は案で、実装 PR（#3810）で確定する。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 受理へ移す入力（`diag(1e20,1e20)`・`g=1`、`diag(1e20)×3`・`g=1e-30`）で 1 階が素の `backward` と bit 同一、`cg.grad` が 1 階と bit 一致（V3）、1 階・`cg.grad`・孫テープ再生（`jvp_create_graph`）が有限、Hessian が f64 参照（またはスケールに比例した刻みの 5 点中央差分）と REQ-2 で一致 | `crates/autodiff/tests/create_graph_linalg_fft.rs` に追加 | CI | 未実測 | 未実測 | 未実測 |
| 拒否が残る入力（`A=I`・`g=3e38`、`1.001·I`〈160 次〉、256 次上三角・`g=2^-100`）が `Err(Backward)` で `child` が空、同じ `child` で再試行できる | 同上 | CI | 未実測 | 未実測 | 未実測 |
| 強制スケール比較: ほどほどの入力を行別スケールを強制した構造とスケールなしの構造で組み、`cg.grad`・二階が REQ-2 で一致（§45 の「強制 k」と同じ確かめ方） | 同上 | CI | 未実測 | 未実測 | 未実測 |
| 今受理している入力（dense など）では構造が変わらない | 同上 | CI | 未実測 | 未実測 | 未実測 |
| **桁落ちの回帰**（`1e10 * det` の dense）がスケール経路でも拒否される（必須） | 同上 | CI | 未実測 | 未実測 | 未実測 |
| チャンクの cotangent 上界を超える作り込みの入力が拒否される | 同上 | CI | 未実測 | 未実測 | 未実測 |
| facade: `det_create_graph_via_facade` を `grad_exact=true` へ強める（強めるだけで緩めない）。`*_row_scaled_create_graph_via_facade` を足す | `crates/facade/tests/create_graph_facade.rs` | CI | 未実測 | 未実測 | 未実測 |
| `gpu_extended_ops_match_cpu` のケース表に行別スケール経路の `Det` を 1 件足す | 同上（CUDA・Metal 版） | `#[ignore]` | 未実測（#3857） | 未実測（#3859） | 未実測（雛形なし） |

- `tape.rs` の `linalg_fft_family_supports_create_graph` は変えない。

### 46.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・`STAGE_BOUND_GUARD`（`2^125`）・FMA 契約・f64 長軸縮約の契約は変えない。新しい baseline も作らない。
- `Det` の値は V3 なので `cg.grad` は 1 階と bit 一致する（§21.1(1)）。構造の f32 合成が効くのは二階と孫テープだけ。2 のべき乗による乗除は、アンダーフローしない範囲で厳密。
- 保証範囲は §27.3・§31.3 と同じ書き方にする。判定を通った入力に限り、seed の各要素の絶対値は 1 以下、三階以上は対象外。

### 46.6 互換への影響

- **該当なし**。`docs/api-compat-0.14.0-decision.md` §1.2 の行 4（挙動のみ）と §8 の手順で、引くべき公開型に触れない。
- `Err` が `Ok` に変わる挙動の変化だけを注記する。既存の受理入力の 1 階値は bit 同一。`Det` の `cg.grad` は REQ-2 一致から bit 一致へ強まるだけ。

### 46.7 適用記録・索引・追跡表

- 公開状態: 未公開。
- #3810 で `compat-api-scope.md` へ書く適用記録の文案（承認 URL は承認後に埋める）:

```text
**適用記録（イシュー #3810・親 #3737。承認: <#3767 の回答 URL>）**: Det の create_graph で、det が f32 を超えるが勾配と二階が有限な入力を、行別スケール＋2 のべき乗チャンクの構造（値は V3）で受理へ広げた。Inv・Solve・SlogdetLogAbsDet は現行の判定を恒久的な契約とした。公開名の追加なし。
```

- [x] `docs/compat-api-scope.md` に適用記録を追記した（承認後の実装 PR で行う）（#3810・§70 で追記済み）
- [x] `docs/README.md` の索引を更新した
- [x] 追跡表 `docs/compat-matrix-ari-tracker.md` を更新した（項目 5 の設計記録セル）

### 46.8 ベンチと性能への影響

- 既定経路（forward・`Tape::backward`）は変わらない。行別スケール経路は、現行の判定が区分 (ii) で拒否する `Det` の入力でだけ発動し、今受理している入力ではノードを足さない（§45 と同じ原則）。
- 追加の費用は `Mul`（スケールとチャンク）の段と、ホストでの O(n³) の再評価（1 階 VJP と同じ規模）。既定経路に触れないので前後比較は不要と判断する。値は未実測。

### 46.9 依存の追加の有無

- 依存追加: なし。許容 12 区分・禁止リストに照らして変化なし。新規 `unsafe`: なし。`docs/license-matrix.md` の更新は不要。

### 46.10 用語の整理

- §31.5 の 1 が「S2／V4（行別スケール＋チャンク）」と書いている箇所を §21.2 の用語に当てはめ直す。行別スケール＋チャンクは §21.2 の `Det`（V3）の構造部分であり、S2・V4 はその適用外の入力に対するフォールバックである。
- 本節では行別スケール＋チャンクだけを推奨し、フォールバックは採らない。

### 46.11 現行の拒否の棚卸し

判定は 4 区分に分かれる（`crates/autodiff/src/create_graph/linalg_fft.rs`）。

| 区分 | 判定 | 内容 |
|---|---|---|
| (0) | `inverse_of`・入口の非有限検査 | 特異、`g`・`b` に非有限要素。1 階 VJP（`eval/linalg.rs` の `inv_vjp`・`solve_vjp`・`det_vjp`・`slogdet_logabsdet_vjp`）も特異では `Err` を返す |
| (i) | `stage_ok`（:238） | 真の値（forward 出力または 1 階勾配）がすでに f32 を超える |
| (ii) | `stage_ok`（:238） | 最終値は f32 に収まるが、途中の段（`X`・`X^T g`・`det`・`g·det` など）が `2^125` 以上になるか、f32 の正規化最小値未満へゼロ化する |
| (iii) | `rounding_ok`（:303）・`det_second_order_rounding_ok`（:408） | f32 構造の桁落ち上界が REQ-2 を超える |
| (iv) | `second_order_ok`（:321） | 二階の逆伝播の上界。冪は `Inv`・`Solve` が 4、`Det` 系が 3 |

呼び出し側は `guard_inv`（:328）・`guard_solve`（:359）・`guard_det_like`（:427）。

### 46.12 受理へ移す入力と残す入力

数値は計画段階の f64 概算による**見込み**で、実装 PR で f64 スクリプトにより再現できたものだけを確定値として扱う。

| 入力 | 現行の区分 | 提案 | 理由・テスト |
|---|---|---|---|
| `Inv` の `A=[[1e-39]]`・`g=1`（`inv_subnormal_input_is_rejected`） | (i) | 拒否のまま | forward `X≈1e39`、1 階 `≈-1e78` が f32 を超える。**issue が例に挙げた入力は受理へ移らない** |
| `Solve` の `A=[[1e-10]]`・`B=[[1e30]]`（`solve_overflowing_state_is_rejected`） | (i) | 拒否のまま | `x≈1e40`、`dA≈-1e50` |
| `Det` の `diag(1e20,1e20)`・`g=1`（`det_large_input_is_rejected`） | (ii) | **受理へ移す** | `det=1e40` は f32 超だが 1 階は `1e20`、二階は ±1 で有限 |
| `Det` の `diag(1e20)×3`・`g=1e-30` | (ii) | 受理へ移す（見込み） | スケール後の段が収まる |
| `Det` の `diag(1e30,1e-30)`・`g=1` | (iii) | 拒否のまま | 区分 (iii) の救済（V4）は本 issue のスコープ外で、スケール経路の発動条件（区分 (ii) だけで拒否する入力）にも含めない。受け入れ基準の受理対象にも入れない。V4 は別 issue で扱う |
| `Det` の `A=I`・`g=3e38` | (ii) | 拒否が残る（見込み） | 最終値 `3e38` が `2^125` 以上 |
| `Det` の `1.001·I`（160 次） | (iii) | 拒否が残る（見込み） | `det(B)` のアンダーフロー |
| `Det` の 256 次上三角・`g=2^-100` | (ii) | 拒否が残る（見込み） | スケール後も段が収まらない |
| `Det` の桁落ち 3 件（`det_second_order_cancellation_*`・`inv_cancellation_input_is_rejected`） | (iii) | 拒否のまま | f32 構造そのものの桁落ち。スケールで直らない |

- §21.2 の必須ベクトルのうち `A=I`・`g=3e38`、`1.001·I`（160 次）、256 次上三角は、`STAGE_BOUND_GUARD` を変えず S2・V4 も採らない限り拒否が残る。§21.2 本文との差分としてここに記録する。
- **落とし穴**: 計画段階の概算では、B 領域の `B`・`g̃` だけで判定すると dense・`g=1e10` の桁落ち回帰例を誤って受理した。判定は復元係数を掛けた最終領域で行うこと。

### 46.13 Det の構造

§21.2 の段落を正とし、要点だけ書く。

- `r_i`: 行の最大絶対値以上の 2 のべき乗（全ゼロ行は 1）。`B = D⁻¹A`。`s_g` は `[2^-126, 2^127]` にクランプ。
- `c_i = E_i + log2(s_g)` を ±2^100 以下のチャンクに分け、最終値へ向かって単調に `Mul` で掛ける。係数を 1 個の f32 定数にしない。
- 値は `det_vjp` を `push_v3`（`create_graph.rs`:986）で入れる。子テープへ積む Op は `Mul`・`Det`・`Inv`・`Transpose`・`BroadcastTo`・`Contiguous` で、いずれも `supports_create_graph == true`。
- 発動条件: 現行の判定が区分 (ii) だけで拒否する入力に限る。特異は従来どおり拒否する。
- 判定のやり直し: B 領域の段に加えて各チャンクを掛けた後の値を `stage_ok` で見る。桁落ち上界は B 領域の量で求め、行ごとの復元係数（`2^{c_i}`、`B=D⁻¹A` の微分で入る `1/r`）を掛けた最終領域で比べる（`g̃` だけで評価しない）。二階の逆伝播の cotangent 上界はチャンク段を含めて求め直す。具体的な冪と式は実装 PR で確定し、閾値は変えない。

### 46.14 Inv・Solve・SlogdetLogAbsDet を対象外にする理由

- 1 階が `X²g`（`Slogdet` は `gX`）、二階が `X³g`（`Slogdet` は `gX²`）の規模で伸びる。区分 (ii) に当たる入力は、ほぼ区分 (i) に含まれる。
- 区分 (ii) に当たる例は、`g` を非正規化数にする、`B` を f32 の最大値近くに置くなど作り込んだものしか見つからない。
- `Solve` の作り込みの例（`A=[[1]]`、`B=[[1e38]]` を変数に、損失 `1e-3·sum`）は、46.20 の選択肢として残す。数値は f64 で再現できた場合だけ確定値とする。

### 46.15 既存テストの差し替え計画（#3810 の作業）

- `det_large_input_is_rejected`（`tests/create_graph_linalg_fft.rs`:540）を受理テストへ反転する。
- `inv_subnormal_input_is_rejected`（:517）・`solve_overflowing_state_is_rejected`（:527）は残し、コメントの拒否理由を「真の値が f32 を超える」に直す。
- 桁落ち 3 件（:553・:566・:811）は残す。
- `moderate_scale_inputs_are_accepted_and_finite`（:580）の除外条件は、実装後に受理されるようになるか確かめて見直す。件数を固定値で書かない（並行 PR が変えるため）。

### 46.16 #3810 が直す記述

- `linalg_fft.rs` 冒頭のモジュール doc（`Det` は V3 を実装せず、の部分）。
- `create_graph.rs`:73 付近のモジュール doc。
- `det_large_input_is_rejected` のコメント。
- `crates/facade/src/lib.rs` の「§22〜§31」の参照に §46 を足す。

### 46.17 実装の段分け（#3810。2h 単位の目安）

起票と分割は承認後で、本 PR では行わない。

1. 経路の選択と、スケール後の判定（段・桁落ち・cotangent）。
2. 構造（チャンク）と V3 の値。
3. テストの差し替えと追加（強制スケールの比較・桁落ちの回帰を含む）。
4. facade のテストと doc の参照。

PR は `Refs` にする。

### 46.18 セキュリティ観点（OWASP Top 10）

- A03: forward の検証を通った値だけが判定に届く。指数は checked 演算で求める。
- A04: ホストでの走査を O(n³) に抑え、拒否したら `child` を空にする。
- A06: 依存を追加しない。
- A08: 総括判定と `supports_create_graph` の網羅 match を迂回する経路を作らない。
- 秘密情報・実機ホスト名を書かない。

### 46.19 スコープ外・Closes／Refs

- スコープ外: 区分 (iii) の救済（V4）、S2・V4 のフォールバック、区分 (iv) の上界の冪の見直し、#3736・#3738・§43、GPU 実機（#3857・#3859）と測り方（#3739）、`Stft`・分解系。
- 本 PR は `Closes #3737`、`Refs #3810 #3767 #3719 #3739`。

### 46.20 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. `Det` の採否と方式 | 行別スケール＋チャンク（V3）／S2／V4／対象外 | 行別スケール＋チャンク | 実装へ進めず fail-closed を維持 |
| 2. `Det` の V3 の適用範囲 | 全入力（`cg.grad` が bit 一致になる）／スケール経路だけ | 全入力 | 同上 |
| 3. `Inv`・`Solve`・`Slogdet` の扱い | 対象外（恒久化）／`Det` と同じ行別スケール／`Solve` の B 側スケールだけ | 対象外 | 同上 |
| 4. 区分 (iii) 桁落ちの拒否 | 残す／V4 で受理（別 issue） | 残す | 同上 |
| 5. 区分 (i)（真の値が f32 を超える）の扱い | 拒否のまま／1 階と同じ inf を返して受理 | 拒否のまま | 同上 |
| 6. §21.2 の必須ベクトルのうち拒否が残るもの | 拒否のまま記録／S2・V4 を別 issue で設計 | 拒否のまま記録 | 同上 |
| 7. 二階上界の冪（区分 iv） | 見直さない／f64 で実測して見直す（`STAGE_BOUND_GUARD` は不変） | 見直さない | 同上 |
| 8. GPU parity の判定方式 | #3739 に従う（tolerance は不変）／別方式 | #3739 | 同上 |

### 46.21 変えていないもの

- コード・公開 API・rustdoc・tolerance・baseline・`STAGE_BOUND_GUARD`・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・`compat-api-scope.md`。

## 47. 設計記録（イシュー #3738・親 #3719。create_graph の意味論・Embedding の padding_idx の二階）

### 47.0 位置づけ・承認根拠・境界・推奨

- **状態（#3811 で更新）**: 承認済み・**実装済み**（実装記録は §71。以下は承認前の設計記録として残す）。旧記述: 設計記録のみ。承認は #3767 の回答待ちで、本節は何も承認しない。回答があるまでコード・rustdoc・公開 API・`docs/compat-api-scope.md`・閾値は変えない
- **節番号**: `origin/main` の最終節は §45。並行する設計 PR（#3897 の §44、#3899 の §46）が使うため §47 とした
- **基準**: `origin/main` の `0dc5fa6ff`。以下の `file:line` はこの時点で確かめた値で、実装 PR の前に引き直す
- **対象**: `Op::Embedding`（`padding_idx: Some(p)`）を含むグラフの `create_graph`（`hessian`・`hvp`・`jvp_create_graph` など）が返す二階の意味論。追跡表（`docs/compat-matrix-ari-tracker.md`）の項目 5
- **根拠**: §21.1(2)(4)、§25.1〜§25.4（特に §25.3 が「有限差分準拠か PyTorch 準拠か」を所有者へ戻していた）
- **後続**: 実装は #3811。承認は #3767、GPU parity の測り方は #3739、実機は #3857（`<cuda-node>`）・#3859（`<metal-node>`）、雛形は #3776・#3777
- **推奨: 実装する（案 B1 = 子テープ上の写しを `Op::Embedding` として再生し、二階でも行 `p` の寄与を 0 にする。PyTorch 準拠）**。理由は次の 4 つ
  1. ライブラリ内の一貫性: 1 階と `jvp`／`jacfwd` は既に `W[p]` を定数として扱う（47.11）。二階だけが forward 経由で `W[p]` の寄与を拾う現状は規約の混在
  2. 二階の行列が対称になり、`hvp` の rustdoc（C² の範囲で `H·v`）と整合する。現状は非対称で `Hᵀv` になる（47.10）
  3. 手書きの二階の項が要らない。`embedding_vjp`（`crates/autodiff/src/create_graph/index_cum.rs:80`）が子テープ上でも行 `p` を `where_cond` で 0 にするので、孫テープまで同じ規約が自動で続く。1 階と `cg.grad` の値は bit 同一のまま
  4. PyTorch の `nn.Embedding(padding_idx=..)`（行 `p` を学習しない）との互換（REQ-9）

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A | 現状維持。有限差分準拠（1 階勾配関数 `G(W)` の有限差分）を契約化する | 費用最小。既存テストのまま | 二階が非対称で、`hvp`／`hessian` の rustdoc に注記が要る。jvp との規約混在が残る |
| B1（推奨） | 写し（現状 `Gather`、`create_graph.rs:842`）を `Op::Embedding` で再生する | ノード数が増えない。二階の項を手書きしない。値は `gather` と bit 同一 | 展開済み `[N, D]` の `index` の扱いを決める（47.3） |
| B2 | `gather` の前に `where_cond(keep_rows, W の写し, W の値の定数葉)` を置き、行 `p` の勾配を止める | 値は bit 同一。Op の再利用が不要 | `padding_idx` ありのときノードが 2 つ増える。子テープ上の Op タグが `Gather` のまま |

全案共通: 1 階の `Tape::backward` と `cg.grad` の値は変わらない。

### 47.1 公開形

- 該当なし。新しい公開名・シグネチャは無い。`hessian`・`hvp`・`jvp_create_graph` が返す値の、列 `p` 方向の成分だけが変わる（案 B のとき）
- `crates/facade/tests/api_surface.rs` に Embedding／`padding_idx` の二階を固定する否定ガードも保留 doctest ガードも無い（grep で確かめた）。反転対象は無い
- **実装 PR（#3811）が直す記述**: `index_cum.rs` のモジュール doc と `embedding_vjp` の doc、`create_graph.rs:842` の `replay_op` の腕、`Var::embedding`（`crates/autodiff/src/var.rs` の doc）に二階の意味論を 1 文、facade の `hessian`／`hvp` の doc、`crates/autodiff/tests/create_graph.rs` のテスト内コメント（§25 参照）

### 47.2 rustdoc と doctest

- 新しい公開 API が無いので、必須の doctest は無い
- 任意で、facade の `hvp` に CPU だけで通る `padding_idx` 付きの例（行 `p` の結果が 0）を足してよい。GPU の例は置かない（置くなら `no_run`／`#[ignore]`）
- 失敗系は `compile_fail` に頼らない（stable rustdoc はコードを照合しない）

### 47.3 エラー型

- 新しい variant は足さない。範囲外の `padding_idx` は既存どおり `validate_ancestors`（`create_graph.rs:537`）が子テープへ書く前に `AutodiffError::Backward` で拒否し、`child` は空のまま
- B1 の写しは公開 `Var::embedding` の検査（rank・`padding_idx`・添字範囲）を迂回しない。写しの `index` は展開済みの `[N, D]` なので、次の 2 案があり、選択は #3811 に委ねる: (1) 列 0 から rank 1 の ids を作り直して `Var::embedding` へ委譲する、(2) 展開済み index を受ける `pub(crate)` ヘルパーを足し、そこで同じ検査を行う。どちらも本番経路で `unwrap`／`expect` を使わない

### 47.4 テスト計画

名前は案で、実装 PR で確定する。CI 行は `crates/autodiff/tests/create_graph.rs` の索引・累積族の節へ足す。

| 受け入れ基準 | テスト（案） | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| `padding_idx` 付き Hessian が「マスク付き有限差分」（既存 `finite_diff_hessian` の結果のうち行・列 `p` を 0 にしたもの）と REQ-2 で一致 | `hessian_embedding_padding_idx_matches_masked_finite_difference`（既存 `hessian_embedding_padding_idx_matches_finite_difference_of_first_order` を置き換える。tolerance は緩めない） | CI | 未実測 | 未実測 | 対象外（全面フォールバック） |
| Hessian が対称 | `hessian_embedding_padding_idx_is_symmetric` | CI | 未実測 | 未実測 | 対象外 |
| `hvp` の行 `p` が 0 | `hvp_embedding_padding_row_is_zero` | CI | 未実測 | 未実測 | 対象外 |
| 1 階と `cg.grad` が bit 同一のまま | 既存 `embedding_padding_row_first_order_grad_is_zero_in_child`（変更なし） | CI | 未実測 | 未実測 | 対象外 |
| `padding_idx` なしは従来どおり | 既存 `hessian_embedding_matches_finite_difference`（変更なし） | CI | 未実測 | 未実測 | 対象外 |
| `jvp` が行 `p` の接線を落とす現行規約を固定（47.11 の確認） | `jvp_embedding_padding_ignores_tangent_on_padding_row` | CI | 未実測 | 未実測 | 対象外 |
| 孫テープ再生（`jvp_create_graph`）でも行・列 `p` が 0 | `jvp_create_graph_embedding_padding_matches_masked_reference` | CI | 未実測 | 未実測 | 対象外 |
| （B1 のとき）子テープの写しの Op タグが `Embedding` | 内部単体テスト | CI | 未実測 | 未実測 | 対象外 |
| facade 経由の CPU 例 | `crates/facade/tests/create_graph_facade.rs` に `embedding_padding_hvp_via_facade` | CI | 未実測 | 未実測 | 対象外 |
| CUDA／Metal の parity | `create_graph_embedding_padding_cuda_parity`／`..._metal_parity`（置き場と名前は #3776・#3777 の確定まで仮。測り方は #3739） | `#[ignore]` | 未実測 | 未実測 | 対象外 |

- **有限差分突合から PyTorch 参照値突合への切替の要否**: 案 B を採るなら参照の切替は要る。ただし参照は CI で計算できるマスク付き有限差分で足りる（47.10 の式で PyTorch のソース上の式と一致する）。PyTorch の実測値の fixture は、torch が無く値を作れないので置かない（47.12）。実測値との突合を足すかは所有者判断（47.16）

### 47.5 数値契約

- REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）をそのまま使う。`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えず、新しい baseline も作らない
- FMA 契約と f64 長軸縮約の契約に影響しない。B1・B2 とも写しの値は `gather` と同じ経路で bit 同一のはずで、実装 PR で bit 一致を確かめる。重複 id は従来どおり `ScatterReduce::Add` の f64 決定的集約

### 47.6 互換への影響

- 公開型: 該当なし（`docs/api-compat-0.14.0-decision.md` §8 の手順で引く公開型に触れない。同 §1.2 で項目 5 は「挙動のみ」）
- **挙動の変化**: §45 の「Err→Ok」と違い、**既に `Ok` を返している入力の値が変わる**。対象は `padding_idx: Some(p)` を含むグラフの `hessian`・`hvp`・`jvp_create_graph` の列 `p` 方向の成分。1 階・`cg.grad`・`jvp`・`jacfwd` の値は変わらない
- 移行ノート（`docs/migration/0.14.0.md`、雛形 #3780）の「挙動のみの変更」欄に載せる計画を持つ。所有者へ戻す論点にも独立の行を置く（47.16）
- 案 A を採る場合は値の変化が無く、rustdoc の注記だけになる

### 47.7 適用記録・索引・追跡表

- 公開状態: 未公開（公開型の変化なし）
- `docs/compat-api-scope.md` の適用記録は承認後の実装 PR（#3811）で書く。文案: 「適用記録（イシュー #3811・親 #3738。承認: 承認の回答 URL）: Embedding の padding_idx を含むグラフの create_graph で、二階の行・列 padding_idx を 0 にし PyTorch と同じ意味論にした。公開名の追加なし」
- [x] `docs/compat-api-scope.md`（#3811 で適用記録を追記。§71）
- [x] `docs/README.md` の索引
- [x] 追跡表（項目 5 の設計記録セルへ §47 を追記）

### 47.8 ベンチと性能への影響

- 既定経路（`Tape::backward`・forward）は変えない。B1 は子テープのノード数が変わらない（`Gather`→`Embedding` の差し替え。ids を作り直す場合は O(N) のホスト処理が 1 回増える）。B2 は `padding_idx` ありのときだけノードが 2 つ増える
- 計測値は未実測。既定経路に触れた場合だけ 5 回計測の中央値で前後比較し、判定規則は計測前に固定する

### 47.9 依存の追加の有無

- 追加なし。許容 12 区分・禁止リストに照らして変化なし。新しい `unsafe` なし。PyTorch は Rust の依存に入れない（参照はソースの確認のみ）

### 47.10 方式と式

記号: `S` は `index` による scatter_add、`Sᵀ` は gather（その転置）、`M` は行 `p` を 0 にする対角マスク、`L''` は損失の `y = Sᵀ·W` に関する二階。

| 方式 | 1 階 `G(W)` | 二階（`∂G_j/∂W_i`） | 性質 |
|---|---|---|---|
| 現状（案 A） | `M·S·g(y)` | `M·S·L''·Sᵀ` | 行 `p` は 0、列 `p` は非零。非対称 |
| 案 B／PyTorch（ソース上の式、47.12） | 同上 | `M·S·L''·Sᵀ·M` | 行・列 `p` が 0。対称 |

- 現状では写しが `Gather` なので、二階の逆伝播は `y→W` をマスク無しの `S` で通る。`(Σy)²` のような損失では `L''` が全要素を結ぶため、列 `p` が非零になる（既存の `embedding_loss` が該当）
- 案 B は「`W[p]` を固定した関数の有限差分」と一致する。したがって `hvp` の返す `Hᵀv` は、案 B なら `H·v` と同じになる。現状 `hvp` の rustdoc が書く「C² の範囲で `H·v`」は、非対称な `H` では成り立たない（コード読解による導出。実装 PR のテストで確かめる）

### 47.11 ライブラリ内の整合

- `jvp`／`jacfwd`／`jvp_multi` は double-VJP 法で、`double_vjp_front`（`crates/autodiff/src/functional_ops.rs:411`）が `g = Jᵀu = embedding_vjp(u)`（マスクあり）を作り、`g·t` を `u` で微分する。結果は `Sᵀ·M·t` で、**行 `p` の接線を既に落としている**（`W[p]` を定数扱い）
- つまり現状は「1 階・JVP・Jacobian は `W[p]` を定数として扱う」「二階だけが forward 経由で `W[p]` の寄与を拾う」の混在になる。案 B はライブラリ自身の 1 階の規約を二階へ一貫して適用する
- これはコード読解による結論で、実装 PR で「`jvp` が行 `p` の接線を落とす」ことをテストで固定して確かめる（47.4）

### 47.12 PyTorch との差

- **PyTorch 2.14.0 の実測: 未実測**。本環境の `python3` に `torch` が無い（`ModuleNotFoundError` を確認した）。実測値は推測で埋めない
- ソース上の式: `embedding` の backward は行 `padding_idx` を 0 にし、その double backward も `padding_idx` の位置を 0 にした gather を返す、と理解している。これを使えば二階は `M·S·L''·Sᵀ·M` になる。**ソースは本記録の執筆時に未確認**で、v2.14.0 のタグでの確認（`tools/autograd/derivatives.yaml`・`torch/csrc/autograd/FunctionsManual.cpp`）を #3811 の着手前に行う
- forward-mode（`torch.func.jvp`）が `embedding` の行 `p` の接線をどう扱うかは**要確認**。未確認のまま論点に残す

### 47.13 実装の段分け（#3811。2h 単位の目安。起票と分割は承認後で、本 PR では行わない）

1. `replay_op` の `Op::Embedding` の腕を差し替える（B1。47.3 の index の扱いを決める）
2. 既存テストの置き換えと、47.4 のテストの追加
3. rustdoc・決定記録・適用記録・移行ノート・追跡表・facade のテスト

### 47.14 セキュリティ観点（OWASP Top 10）

- A03: `padding_idx` と ids は外部入力として扱い、子テープへ書く前、確保の前に検査する。forward の検証を迂回しない
- A04／A08: tolerance・判定を緩めて差を隠さない。判定の迂回経路を作らない。承認を代行しない（#3767 の回答待ち）
- A06: 依存を追加しない

### 47.15 スコープ外・Closes／Refs

- `EmbeddingBag` の `padding_idx` の二階（create_graph 非対象のまま）、forward-mode AD の新設、PyTorch 実測ハーネスの追加は範囲外。所有者の承認なしに起票しない（`.claude/rules/out-of-scope-tracking.md`）
- Norm 系は #3736、Det 系は #3737、GPU の測り方は #3739 の範囲
- 本 PR は受け入れ条件がすべて docs で、PyTorch 実測は「未実測と書く」ことが許されているので `Closes #3738` でよい

### 47.16 所有者へ戻す論点（#3767 で問う）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 意味論 | A 現状維持（有限差分準拠）／B PyTorch 準拠 | B | 確認があるまで実装へ進めない（現状の意味論を維持） |
| 2. B の実装形 | B1 写しを `Op::Embedding` で再生／B2 `where_cond` で勾配を止める | B1（index の扱いは #3811 で決める） | 同上 |
| 3. 既存 `Ok` 入力の値の変化（挙動のみの変更として移行ノートに載せる） | 受け入れる／受け入れない | 受け入れる | 同上 |
| 4. 受入テストの参照 | マスク付き有限差分のみ／PyTorch 実測 fixture も足す | マスク付き有限差分のみ（実測は未実測のまま残す） | 同上 |
| 5. 実機 parity | #3857・#3859 の範囲に含める／含めない | 含める | 同上 |

### 47.17 変えていないもの

コード・公開 API・rustdoc・1 階の値・tolerance・baseline・閾値・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文（§25.3 を含む）・`docs/compat-api-scope.md`。

## 48. 設計記録（イシュー #3739・親 #3719。create_graph の GPU parity の測り方。C 区分・B 区分・拒否範囲の申し送りの集約）

### 48.0 位置づけ・承認根拠・境界・推奨

- **状態**: 設計記録のみ。承認は #3767 の論点 5 の回答待ちで、本節は何も承認しない。回答があるまで、テストコード・雛形・baseline には手を付けない
- **基準**: `origin/main` の `a5baca51b`。以下の `file:line` はこの時点で確かめた値で、雛形 PR の前に引き直す
- **節番号**: §46（PR #3899）と §47（PR #3900）は並行 PR が使うため、本節は §48 にした
- **対象**: 追跡表（`docs/compat-matrix-ari-tracker.md`）の項目 3（C 区分 24 Op。§33〜§37）、項目 4（B 区分の未実装 Op。§38〜§44）、項目 5（拒否範囲と意味論。§45〜§47）の GPU parity の測り方。§23.5 の 2（Conv2d と create_graph の実機未測）と §31.5 の 5（線形代数の `cg.grad` の parity 未確認）の申し送りもここに集める
- **後続**: 雛形は #3776（CUDA）・#3777（Metal）、実測は #3856・#3858（C 区分）と #3857・#3859（B 区分・拒否範囲）、承認は #3767
- **推奨: 案 A（実装する）**。本節の測り方で雛形と実測を行う。判定は統一複合判定をそのまま使い、新しい baseline は作らない

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | 統一複合判定をそのまま使う。Metal は split-K が発火しない形状だけを選ぶ（形状規則 S3）。CUDA の strict 経路は単一 K ループなのでそのまま適用する | tolerance・baseline に触れない。#3168／#3169 の手順を再利用できる | split-K 形状の二階は測らない（論点 8） |
| B | 結合順序が異なる経路を含む族だけ baseline 非後退方式にする | split-K 形状も測れる | GEMM 単体の baseline は合成した二階出力へ流用できない。族ごとに実機の実測値と所有者承認が要り、Phase 10 が承認待ちで止まる |
| C | GPU parity を測らない（CPU だけで閉じる） | 費用が無い | 追跡表の実機 parity 欄が埋まらず、監査で「部分的」が残る |

- **境界（扱わない）**: TF32 opt-in ON、GPU linalg ゲート ON の parity（決定性の確認を除く）、ROCm、f64 テープの create_graph（#3722）、新しい GPU カーネル、GPU 上での PyTorch との突き合わせ

### 48.1 公開形

- 該当なし。テストと docs だけで、公開名は増えない
- `crates/facade/tests/api_surface.rs` に、GPU parity に関わる否定ガードも保留 doctest ガードも置かない。反転対象は無い（対象 Op の正ガードは #3812 が扱う）。実装 PR 側で `create_graph` を含む行を引き直して確かめる
- facade のテストが内部クレートの既存の pub 項目（`fandhe_ai_backend_metal::should_split_k`。`crates/backend-metal/src/tile.rs:2888`）を読むが、公開面は変わらない

### 48.2 rustdoc と doctest

- 必須の doctest は無い。GPU の例は置かない（置く場合は `no_run`）
- 失敗系は `compile_fail` に頼らず、`Err(AutodiffError::Backward(_))` との一致と子テープが空であること（`child.is_empty()`）で確かめる（stable rustdoc は `compile_fail` のコードを照合しないため）

### 48.3 エラー型

- 新しい variant は足さない
- 拒否の判定はホストの f64 で行う総括判定と入口検査で、デバイスに依存しない設計になっている。そのため「GPU でも CPU と同じ入力で `Err(Backward)` を返し、子テープが空のまま」を Q5 に含める
- `DeviceMismatch` は既存テスト（`create_graph_rejects_device_mismatch`）の範囲で、変えない

### 48.4 テスト計画

**事実（調べた結果）**

1. `crates/autodiff` の依存は `tensor-core` だけで、GPU バックエンドに届かない。`crates/autodiff/tests/` は CPU 専用（有限差分・bit 同一・拒否の CI テスト）になる
2. `crates/facade` は backend-cpu・backend-cuda（macOS では backend-metal も）を合成する。既存の GPU 版 create_graph テストは `crates/facade/tests/create_graph_facade.rs` にある（`gpu_hessian_matches_cpu`〈`:308`〉、`gpu_extended_ops_match_cpu`〈`:826`。LayerNorm・Conv2d・MaxPool2d について `H v` と `hvp` だけを比べる〉、`create_graph_{hessian,extended_ops}_{cuda,metal}_matches_cpu`、`create_graph_rejects_device_mismatch`）。#3168（`docs/perf/logs/cuda-autodiff-parity-3168/`）と #3169（`docs/perf/logs/metal-autodiff-parity-3169/`）で pass と記録済み。ただし #3169 は、カーネル経路とホストフォールバックをログから区別できなかったと書いている
3. CUDA の FP32 strict GEMM（`gemm_fp32_strict_impl`。`crates/backend-cuda/src/ops.rs:744`）は単一 K ループのタイル方式を呼ぶ。SplitK 変種は診断専用 feature の後ろで、本番の選択では到達しない。Tensor Core は TF32 opt-in（既定 OFF）のときだけ使われる。この読みは雛形 PR（#3776）が再確認する（未確認の前提として扱う）
4. Metal の `gemm_fp32_strict` は trait の既定実装で `gemm` に委譲し（`crates/tensor-core/src/backend_ops.rs:1780`）、Metal の `gemm` は split-K を通りうる。発火条件は `should_split_k`（`crates/backend-metal/src/tile.rs:2888`。`k >= max(m, n)` など）。split-K の判定は全形状一律の baseline 方式に決まっている（`docs/backend-metal-splitk-parity-judgment-decision.md`。対象は GEMM 単体の形状）
5. split-K・ホスト再パックのカウンタは `pub(crate)` で、facade から読めない
6. 比較関数は `fandhe_ai_backend_cpu::parity::compare`（`crates/backend-cpu/src/parity.rs:138`）。定数の正本は `crates/tensor-core/src/tolerance.rs`
7. 各族の GPU forward の経路は §33.12・§34・§35.12・§36.12・§37.13・§38.12・§39.12・§40.12・§41.12・§42.12・§43.12・§44.12 が分類済み（デバイスカーネル／ホストへのフォールバック／opt-in ゲートの後ろ）
8. facade に `Device::Rocm` が無い（追跡表の項目 24）

**測る量**（比較相手は、同じテストコードを `fandhe_ai::tape()`〈CPU〉で走らせた値）

| 記号 | 量 | GPU での判定 |
|---|---|---|
| Q1 | `first_order()` | 同じデバイスの素の `backward` と bit 一致（§21.1(1) の構造的な性質）。GPU と CPU の間は REQ-2 |
| Q2 | 子テープ上の `cg.grad` | GPU と CPU の間を REQ-2 で比べる。CPU で bit 一致する族でも、GPU では REQ-2 だけを主張する |
| Q3 | 二階 `H v` | 固定方向 `probe_dir` の子テープ backward。GPU と CPU の間を REQ-2 で比べ、`H v` がゼロでないことも assert する（線形な Op で二階の検査が自明に通るのを防ぐ） |
| Q4 | 孫テープへの再生 | `jvp_create_graph`、または子の create_graph から孫の backward。GPU と CPU の間を REQ-2 で比べる |
| Q5 | 拒否の一致 | 各設計記録の拒否テストから代表を 1 件以上取り、GPU でも `Err(Backward)` を返し子テープが空であること |

- PyTorch との突き合わせと有限差分は CI（CPU）の責務とし、GPU テストでは使わない
- 比較は既存の `compare` を使う。fail 時は fail_count・max_abs_diff・max_rel_err を panic メッセージに出し、RULE.txt から引用できるようにする。新しい定数は作らない

**経路区分**（登録表の各ケースに付ける列）

- `K`: デバイスカーネル経路
- `H`: デバイスからホストへの実体化を含むフォールバック経路
- `G`: opt-in ゲートの後ろの経路（既定 OFF なので `H` として測る）
- 区分は雛形 PR が `file:line` で静的に書く。facade からは経路を assert しない（事実 5）。`H` の pass は「経路の parity」であり、カーネル同士の parity ではないと併記する

**形状規則**

- S1: CI テスト（`crates/autodiff/tests/`）の小さな形状と同じ入力を、最低 1 つ使う
- S2: タイル境界をまたぐ中くらいの形状を 1 つ使う。各次元を 2 のべき乗でない値（例 17・33）にし、要素数は数千以下を目安にする
- S3: Metal では、子テープの構造に含まれる MatMul の `(m, n, k)` が `should_split_k(m, n, k) == None` となる形状に限る。GEMM の形状を列挙できる族はテスト内で assert する。列挙できない族は `k < max(m, n)` になるよう形状を選ぶ規則を書く。避けられない族（長軸の K が大きくなる conv3d の d_weight など）は Phase 10 の主表から外し、論点 8 に残す
- S4: 決定的な入力にする（固定式、または dev-dep の `bench_harness` の `Xorshift64Star` を seed 固定で使う）
- S5: しきい値から離れた入力にする。2^125 の guard・縮退判定・タイ（max／min・`OrderSelect`）の近くを避ける。GPU の forward 値のわずかなずれで受理と拒否が入れ替わるのを防ぐためで、Q5 の拒否入力は拒否域の十分内側から取る

**置き場**

- 推奨: 新規 `crates/facade/tests/create_graph_gpu_parity.rs`（#3776 が作り、#3777 が `#[cfg(target_os = "macos")]` の Metal 版を同じファイルに足す）。理由は、(1) autodiff は GPU に届かない（事実 1）、(2) facade は全バックエンドを合成する公開経路で、#3168／#3169 と同じ実行経路、(3) backend-cuda の tests に置くと Metal と二重になり公開経路を通らない
- backend 側に置くのは、facade から到達できない内部の切替が要る行（GPU linalg ゲート ON の決定性。opt-in 関数の facade 公開は #3405 で未完了）だけにする
- baseline の置き場（#3776 の作業 2）は、`crates/backend-cuda/tests/common/parity_baseline.rs` の形に倣って値の無い置き場だけを作る。fail-closed にし、baseline 方式に指定されたケースで行が無ければ undetermined とする。値は実機の実測値で、所有者の承認 URL がある場合だけ入れる

**粒度と命名**

- 1 実装 issue につき、デバイスごとに `#[ignore]` テストを 1 本置く（RULE.txt は `--exact` で 1 本ずつ実行し、Phase 10 は実装 issue 単位で `Closes` するため）
- 名前は `create_graph_<族>[_<小分類>]_{cuda,metal}_matches_cpu`。各族の設計記録にある仮名（`create_graph_<x>_{cuda,metal}_parity` や「`gpu_extended_ops_match_cpu` へ足す」）は次の表に置き換える。既存の節の本文は書き換えない
- 既存の `create_graph_hessian_*`・`create_graph_extended_ops_*`・`create_graph_rejects_device_mismatch` は変えない（実測済みのログを無効にしない）

| 設計記録 | 実装 issue | 族の部分 |
|---|---|---|
| §34 | #3789・#3790 | `select_reduce_minmax`・`select_reduce_order` |
| §33 | #3791・#3792 | `stat_reduce_norm`・`stat_reduce_nan_lse` |
| §35 | #3793 | `structural` |
| §36 | #3794 | `norm_reparam` |
| §37 | #3795・#3796 | `rnn_gru_cell`・`lstm_cell` |
| §38 | #3797 | `conv3d_family` |
| §39 | #3798・#3799 | `loss_regression`・`loss_binary_margin` |
| §40 | #3800・#3801 | `loss_class_axis`・`ctc_loss` |
| §41 | #3802・#3803 | `indexed_scatter_reduce`・`cumprod_logcumsumexp` |
| §42 | #3804 | `stft_family` |
| §43 | #3805・#3806 | `linalg_cholesky_pinv_lstsq`・`linalg_norm_sign_rank` |
| §44 | #3807・#3808 | `decomp_qr`・`decomp_svd_eigh`（ゲート ON の決定性は `decomp_gpu_linalg_gate_on_replay_deterministic`） |
| §45 | #3809 | `norm_prescale` |
| §46（PR #3899） | #3810 | `det_family_rowscale` |
| §47（PR #3900） | #3811 | `embedding_padding` |
| 実装済みの族（§22〜§31） | なし | `landed_families`（§23.5 の 2 と §31.5 の 5 の申し送り分。Q2・Q4 を含めて測り直す） |

**テスト計画の表**

| 行 | 内容 | CUDA | Metal | ROCm |
|---|---|---|---|---|
| Q1〜Q4 | 族ごとの `#[ignore]` テスト（上表） | 未実測 | 未実測 | 未実測（雛形なし。facade に `Device::Rocm` が無い・項目 24） |
| Q5 | 拒否の一致 | 未実測 | 未実測 | 同上 |
| S3 assert | Metal の MatMul 形状が split-K 非発火 | 該当なし | 未実測 | 同上 |
| `landed_families` | §23.5 の 2・§31.5 の 5 の測り直し | 未実測 | 未実測 | 同上 |
| ゲート ON の決定性 | 同じ入力で 2 回評価し bit 一致（GPU の atomic 縮約を誤って fail にしないため、この行だけで確かめる） | 未実測 | 未実測 | 同上 |
| CI ビルド | `cargo test -p fandhe-ai --test create_graph_gpu_parity --no-run` が通り、Linux では Metal の行が cfg で外れる | 雛形 PR で確認 | 雛形 PR で確認 | 該当なし |

**RULE.txt の項目**（Phase 10 が計測前に固定する。#3168 の形を踏襲）

1. 宣言日時（UTC。実機の実行より前）
2. 機体の区分（`<cuda-node>`／`<metal-node>`）
3. 対象コミットと、`crates/`・`Cargo.toml`・`Cargo.lock`・`rust-toolchain.toml` に差が無いことを確かめる条件
4. `.rev-stamp` の形式と、dirty でないことの担保
5. 展開先と `CARGO_TARGET_DIR`（ログではマスクする）
6. 事前ビルドの `--no-run`（判定外）
7. 実行コマンド（`-- --ignored --exact --nocapture --test-threads=1 <テスト名>`。`--release` なし。timeout つき）。テスト名は固定の文字列だけで、外部入力をシェル展開しない
8. 各コマンドの前に `--list` で、選ばれるテストがちょうど 1 件か確かめる
9. テストごとの判定（REQ-2／bit 一致／型付きエラー）、経路区分（K／H／G）、既定の切替状態（TF32 opt-in OFF・GPU linalg ゲート OFF・Metal split-K の実行時トグルは既定のまま触らない）
10. pass／fail／undetermined の定義（undetermined は timeout・`--list` の件数違い・ビルド不能・到達不能）
11. run 数は各コマンド 1 回。時間計測ではないので中央値は取らない。fail の後に再実行して pass に置き換えない。再実行するなら RULE.txt を登録し直す
12. 計測中は他のビルドを並走させない
13. fail 時は tolerance・入力・判定を変えず、数値を引用して「要対応」と書く。起票と baseline 化は承認を得てから
14. 記録規則（ホスト名・`$HOME`・ユーザー名のマスク。漏れがあれば記録を捨てる）。`SHA256SUMS` と、スクリプトの sha256 を `env_info.txt` に記録する

### 48.5 数値契約

- REQ-2 の統一複合判定をそのまま使う。次は変えない: `RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`、baseline、ガードレール閾値、`STAGE_BOUND_GUARD`、FMA 契約、f64 の長軸縮約と soft-f64 の bit 一致契約。新しい baseline は作らない
- 結合順序の扱い（`.claude/rules/coding-rust.md` の baseline 非後退方式に当たるか）を経路ごとに書く
  - **CUDA**: strict 経路は単一 K ループ（事実 3）なので、統一複合判定を直接当てる。非 strict の forward 再生も既定（TF32 OFF）では同じ系統。雛形 PR が再確認する
  - **Metal**: split-K は結合順序の異なるカーネルで、全形状一律の baseline 方式が決まっている（事実 4）。GEMM 単体の baseline は合成した二階出力へ流用できない。そのため S3 で split-K を避けて統一複合判定を当てる。避けられない形状は、baseline（実機の実測値と所有者承認）を作るまで Phase 10 の主表に入れない
  - **GPU のツリー縮約**（`sum` など）: baseline 方式に指定した決定記録は無い。既存の parity テストと同じく統一複合判定を当てる
  - **Metal の fast-math** による pointwise の ulp 単位の差は REQ-2 で受ける。bit 一致は主張しない
- 保証範囲は §27.3・§31.3 に揃える（総括判定を通った入力で、seed の各要素の絶対値が 1 以下のとき）

### 48.6 互換への影響

- 該当なし。テストと docs だけで、公開面・`Op`・エラー型を変えない（`docs/api-compat-0.14.0-decision.md` §8 に照らしても追加は無い）

### 48.7 適用記録・索引・追跡表

- 公開状態: 未公開（設計のみ）
- `docs/compat-api-scope.md` の適用記録: 該当なし（公開名の追加も対象外化も無い）
- `[x]` `docs/README.md` の索引
- `[x]` 追跡表の項目 3・4・5 の設計記録列。実機 parity 列は未実測のまま変えない

### 48.8 ベンチと性能への影響

- 既定経路は変わらない。`#[ignore]` のテストバイナリが 1 本増えるため、CI のテストビルド時間がわずかに増える（雛形 PR で `rust-ci / cargo test` の所要時間を確認する）。前後比較は不要

### 48.9 依存の追加の有無

- 追加なし。許容 12 区分と禁止リストに照らして変化なし。新しい `unsafe` も無い。`docs/license-matrix.md` の更新は不要

### 48.10 セキュリティ観点・スコープ外・Closes／Refs

- **A03**: 外部入力は無い。RULE.txt の実行コマンドは固定のテスト名だけを渡す
- **A04**: undetermined と未実測を pass に数えない。経路が不明なときは pass に経路区分を併記する
- **A05・秘密情報**: RULE.txt とログでホスト名・個人のパス・ユーザー名をマスクし、漏れがあれば記録を捨てる。認証情報は書かない
- **A08**: 計測前の事前登録、`SHA256SUMS`・`.rev-stamp` による改竄検知。判定と tolerance の迂回経路を作らない
- **スコープ外**: TF32 opt-in ON での二階、GPU linalg ゲート ON の parity（決定性を除く）、ROCm（項目 24 の後）、split-K 形状の二階、f64 テープ（#3722）、新しい GPU カーネル、GPU での PyTorch との突き合わせ。いずれも承認なしに起票しない
- 本 PR は `Closes #3739`、`Refs #3719 #3767 #3776 #3777 #3856 #3857 #3858 #3859`

### 48.11 #3767 で問う論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 判定方式（#3767 の論点 5） | 統一複合判定＋split-K 非発火の形状規則／結合順序の異なる経路は baseline 方式 | 統一複合判定（tolerance は変えない） | 確認があるまで雛形を作らない |
| 2. 置き場 | facade/tests の新ファイル／backend 側／既存の `create_graph_facade.rs` | facade/tests の新ファイル | 同上 |
| 3. 既存記録（§34・§37・§40・§43・§44・§46）の「`gpu_extended_ops_match_cpu` へ足す」 | 新しい登録表へ置き換える／既存関数へ足す | 置き換える（既存のログを無効にしない） | 同上 |
| 4. 粒度 | 実装 issue ごとに 1 本／族ごとに 1 本／全体で 1 本 | 実装 issue ごとに 1 本 | 同上 |
| 5. `H` 経路の pass の数え方 | 経路区分を併記して pass／カーネル経路だけを pass に数える | 併記して pass | 同上 |
| 6. 経路の観測 | backend 側に観測用の probe を足す（別承認）／静的な区分で足りる | 静的な区分（probe は別 issue の候補） | 静的な区分のまま |
| 7. ゲート ON と TF32 ON | Phase 10 に含める／決定性の行だけ／対象外 | 決定性の行だけ | 対象外のまま |
| 8. split-K 形状の二階 | baseline を作って測る／スコープ外 | スコープ外 | スコープ外のまま |
| 9. `landed_families` | #3857・#3859 で測る／別 issue にする | #3857・#3859 で測る | 未実測のまま |
| 10. ROCm | 項目 24 の承認後に別 issue／対象外 | 項目 24 の承認後に別 issue | 未実測のまま |

### 48.12 変えていないもの

コード・公開 API・rustdoc・tolerance・baseline・ガードレール閾値・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文・既存の実機テストとログ。

## 49. 実装記録（イシュー #3789・親 #3719 系。create_graph の C 区分・選択縮約 `Max`・`Min`・`Amax`・`Amin`）

### 49.0 位置づけ・承認

- 状態: **実装済み**（設計は §34）。承認は #3767 の所有者の回答 <https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013>（2026-11-01。「設計記録の推奨どおり、すべての論点を承認」）。§34.15 の論点表の番号と回答本文の番号がずれる点は、全論点の一括承認に含まれると読んだ（§34.0 末尾に転記）。
- 基準 sha: `4e19fdff2`。
- 対象は 4 Op。`OrderSelect`・`MedianAll`・`Quantile` は #3790 の担当で、本 PR の時点では `false` だった（記録時点の状態。現在は #3790 の取り込みで 7 Op とも `true`。§50）。

### 49.1 実装したもの

| Op | 方式 | 子テープの構造 |
|----|------|----------------|
| `Max`・`Min` | V2 | 親の記録値から「各 lane で `==` 一致する最初の 1 位置」の bool マスクをホストで作り、`where_cond(M, g_b, 0)`。`mul` を使わないので `inf * 0` を作らない。1 階と bit 一致 |
| `Amax`・`Amin` | V3 | 値は 1 階と同じ `extremum_even_split_vjp` を `push_v3` で載せる。構造は `where_cond(M_all, g_b / k, 0)`。`k == 0` の lane はマスク全 false・`k = 1` で `0/1` となり、Div の VJP が NaN を生まない |

- 実装: `crates/autodiff/src/create_graph/select_reduce.rs`（新規）、`create_graph.rs` の `replay_op`／`build_cgrads`、`tape.rs` の `supports_create_graph`（4 variant を `true`。網羅 match のまま）。
- 写しの Op タグは親と同じ（`Amax`／`Amin` は `Var::amax`／`amin` で再生。`Max` のタグで記録すると孫テープが先勝ち VJP を使ってしまう）。
- 1 階の走査規則は `grad.rs` に `extremum_first_match_mask`／`extremum_all_match_mask` として足した（`pub(crate)`）。1 階 VJP 関数の本体は変えていない（`extremum_first_match_vjp`／`extremum_even_split_vjp` の可視性を `pub(crate)` にしただけ）。単体テスト `extremum_mask_tests` が、マスクと `k` が 1 階 VJP（`g = 1`）の非ゼロ位置・`1/k` と一致することを、タイ・NaN・`[0.0, -0.0]`・全軸で固定する。
- 子テープへ積む Op は `Reshape`・`BroadcastTo`・`Contiguous`・`Where`・`ScalarBinary{Div}`・定数 `Leaf` と、写しの `Max`／`Min`／`Amax`／`Amin` だけ。すべて `supports_create_graph == true`（閉包性。§34.11）。
- 入口で「入力・記録値・上流」の shape 整合を確かめ、崩れていれば子テープへ書く前に `AutodiffError::Backward` で拒否する（多層防御。§34.3 は 4 Op 向けの拒否条件を挙げていないので `validate_ancestors` は変えていない）。
- `max_dims(&[..], keepdim)` は `Op::Max` の連鎖と reshape なので追加の実装なしで受理される（テストで固定）。

### 49.2 設計からの逸脱

- §34.4 の「7 Op が `true`」は、本 PR の時点では 4 Op だった。兄弟 PR（#3790）の取り込み後は 7 Op とも `true` で、`tape.rs` の単体テスト `selection_reduce_family_supports_create_graph` は `MedianAll` を含めて `true` を要求し、隣接する `Nansum`・`Nanmean` は `false` のままであることを確認する（§50）。
- §34.4 の「`gpu_extended_ops_match_cpu` へ足す」は、§48.4 の命名表（族ごとに `create_graph_<族>_cuda_matches_cpu`）に従い、`create_graph_gpu_parity.rs` の登録表 `CASES` へ族 `select_reduce_minmax` の 4 行を足す形に置き換えた。既存の `gpu_extended_ops_match_cpu` は変えていない。実機の形状は `[17, 33]`（S2）の 1 種で、軸 1 縮約。小形状（S1）は CPU の統合テストが担う。
- §34.1 のとおり本族を拒否する否定ガードは `api_surface.rs` に存在しなかったため、「否定ガードの反転」は行っていない。受け入れ条件は次の対応で満たした: 正ガード = facade 挙動テスト `{max,min,amax,amin}_create_graph_via_facade` と、doctest の実在検査 `backward_create_graph_select_reduce_usage_doctest_is_present_and_compiled`（`api_surface.rs`）。すり替え検出 = `H v ≠ 0` の assert、検出器が空振りしないことの自己テスト、fail-closed 拒否テスト。

### 49.3 テスト

| 区分 | テスト |
|------|--------|
| autodiff 統合 | `crates/autodiff/tests/create_graph_select_reduce.rs`: Hessian と有限差分の突合（`max_min_*`・`amax_amin_*`）、閉形式（`max_hessian_matches_closed_form`・`amax_tie_second_order_matches_closed_form`）、1 階との bit 一致（`first_order_and_cg_grad_are_bit_identical`・`tie_nan_signed_zero_regressions`）、`k == 0` の NaN 非伝播、孫テープ、隣接 Op の fail-closed |
| autodiff 単体 | `grad.rs::extremum_mask_tests`、`tape.rs::selection_reduce_family_supports_create_graph` |
| facade | `create_graph_facade.rs` の 4 本、`create_graph_gpu_parity.rs` の登録 4 行と CPU 自己検査 `select_reduce_minmax_cases_pass_cpu_against_cpu`、`api_surface.rs` の doctest 実在検査、rustdoc の doctest（`max(x)^2`） |
| 差し替え（§34.13） | 拒否の代表に `max` を使っていた 7 か所を、`Op::Custom` または `selu`（いずれも対象外のまま）へ替えた。判定（`Err` の種類・子が空・テープ長）は変えていない。`double_vjp_feasibility.rs` の `max` は受理側の `c4_max_is_accepted_since_3789` へ移した |

CI（CPU）相当の結果: `cargo test --workspace`・`cargo clippy --workspace --all-targets --all-features -- -D warnings`・`cargo test -p fandhe-ai --doc` が通った。

### 49.4 GPU 実機 parity

**未実測**。実機テストは `create_graph_select_reduce_minmax_cuda_matches_cpu`（GB10、#3856）と `create_graph_select_reduce_minmax_metal_matches_cpu`（macOS 限定、#3858）で、どちらも `#[ignore]`。判定は `Judge::Strict`（`fail_count == 0`）、構造に MatMul は無いので S3 は `NoMatMul`。Linux 側の値で pass とは書かない。

### 49.5 変えていないもの

`docs/spec`・依存（`Cargo.toml`／`Cargo.lock`）・`unsafe`・REQ-2 の tolerance 定数・parity baseline（空のまま）・ガードレール閾値・FMA 契約・`AutodiffError` の variant・facade の公開名とシグネチャ（rustdoc と doctest を足しただけ）・1 階 VJP の出力値。


## 50. 実装記録（イシュー #3790・親 #3719 系。create_graph の C 区分・選択縮約 `OrderSelect`・`MedianAll`・`Quantile`）

### 50.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3790`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §34 で、本節はその実装記録。`Max`・`Min`・`Amax`・`Amin` は #3789（§49）の担当で本節では扱わない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「設計記録の推奨どおり、すべての論点を承認」「C 区分 全 5 族を実装」とある。回答本文が挙げる節番号は §33.14〜§37.14 だが、選択縮約の論点表は §34.15 にある。節番号のずれは事実としてここに残し、§34.15 の論点 1〜4 は包括承認の範囲として扱った（個別の承認を上乗せして主張しない）。
- §34.15 の推奨との対応: 論点 2（`cg.grad` の bit 一致をテストで固定。契約は REQ-2 のまま）、論点 3（`Quantile` の位置情報は tensor-core に `pub fn` を足す）、論点 4（全 Op を実装）。論点 1（`Amax`／`Amin`）は #3789。

### 50.1 対象と方式

| Op | 公開メソッド | 方式 | forward の写し | cgrad |
|---|---|---|---|---|
| `OrderSelect` | `kthvalue`・`median(Some(d))`・`median_with_indices` | V1 | `gather(dim, index_keep)` → `reshape` | `g.reshape(keep)` → `zeros.scatter_add`（§25 の `gather_like_vjp` を再利用） |
| `MedianAll` | `median(None)` | V3 | `stat_reduce_ops::median(x, None)` | 値は `median_all_vjp_host`、構造は `where_cond(M, g_b ⊙ W, 0)`（`M` は中央値と等しい要素、`W = 1/count`） |
| `Quantile` | `quantile` | V3 | `stat_reduce_ops::quantile(..)` | 値は `quantile_vjp_host`、構造は `Single` lane を `where_cond(M1, g_b, 0)`（乗算なし）、`Pair` lane を `where_cond(M2, g_b ⊙ W, 0)` の和 |

- 実装は `crates/autodiff/src/create_graph/stat_select.rs`。マスクと重みは x について区分定数の定数テンソルなので、二階は `g` を通る混合項だけが流れる。
- `Single` lane（`lo == hi`・NaN lane の最後の NaN）は `g` を乗算を通さずに選ぶ（`inf * 0 = NaN` を避ける）。f32 で 0 に丸まる重みの位置はマスクから外す。
- 要素数 0 の入力は 1 階（空ベクトル）に揃え、`push_v3` を通さずゼロ定数を返す。
- 位置情報は tensor-core の `stat_reduce::quantile_select_host`（新設）と `QuantileLaneSelect`。規則（`sort_order`・`quantile_positions`・`quantile_precheck`）は `quantile_vjp_host` と同じ private 関数を使い、1 階の `quantile_vjp_host` は書き換えていない（bit 同一が構造上保たれる）。単体テストで `g = 1` の `quantile_vjp_host` の非ゼロ位置・重みとの一致を 5 補間・NaN lane・`dim` の None／中央軸で固定した。

### 50.2 設計（§34.10）からの差

- `Quantile` の構造は §34.10 の表の `Gather`／`Scatter` ではなく、`Reshape`・`BroadcastTo`・`Where`・`Mul`・`Add` の合成にした（位置が lane ごとに 1〜2 個の定数マスクで表せるため）。子テープへ積む Op はすべて `supports_create_graph() == true` で、閉包性は変わらない。
- 入口検査 `validate_ancestors` に payload 検査を足した: `OrderSelect` の `dim` 範囲・`index` shape・各索引値の範囲・軸長の `i32` 収容、`Quantile` の `q`（有限かつ `[0, 1]`）と補間方式（`#[non_exhaustive]` のため既知 5 variant の allowlist で、未知は拒否）。子テープへ書く前に型付き `Err(Backward)` で拒否する。新しい `AutodiffError` variant は足していない。
- 統合テストのファイル名は `create_graph_select_reduce_order.rs`（§34.4 は 7 Op 1 ファイルだが、#3789 と並行したため族ごとに分けた）。GPU parity の族名は `select_reduce_order`（#3789 は `select_reduce_minmax`）。
- 実装記録の節番号は、並行する #3789（§49）と衝突しないよう §50 とした。

### 50.3 テスト

- `crates/autodiff/tests/create_graph_select_reduce_order.rs`: Hessian と有限差分の REQ-2 突合（`kthvalue`・`median` の `dim` 指定・`median_with_indices`・`median(None)`・`quantile` 5 補間 × `dim` None／各軸）、`first_order()` と `cg.grad` の bit 一致（桁落ちする上流付き）、`jvp_create_graph` の孫テープ、回帰ベクトル（タイの均等分配と安定順・`±0`・NaN lane・`3e38` 上流の 3 段有限・要素数 0）、隣接する fail-closed（`quantile` と `Op::Custom` の合成が `Err(Backward)` で `child` が空、親テープ長も不変）。
- `stat_select.rs` の単体テスト（payload 検査）、`tape.rs` の `order_select_family_supports_create_graph`（3 Op が `true`、`Nansum`・`Nanmean` が `false`）、tensor-core の `quantile_select_host` の単体テスト。
- facade: `{kthvalue,median_dim,median_all,quantile}_create_graph_via_facade`（`grad_exact = true`）。このファミリーを拒否する `api_surface.rs` の否定ガードは元から無く（§34.1）、反転するものは無い。代わりの正ガードは上の facade 挙動テストで、`supports_create_graph` を `false` へ戻す変更は `backward_create_graph` の `Err` で panic して検出される。
- GPU parity: `crates/facade/tests/create_graph_gpu_parity.rs` の登録表に族 `select_reduce_order`（経路 `H`・`Judge::Strict`・`NoMatMul`）の 3 ケースを登録し、`create_graph_select_reduce_order_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 50.4 GPU（未実測）

`BackendOps::stat_*` を実装するのは `backend-cpu` だけで、CUDA／Metal ではホストへフォールバックする（経路 `H`）。子テープの構造 Op はデバイスで走り、V3 の値はホストで計算する。実機の結果はすべて**未実測**で、Phase 10 の #3856（GB10）・#3858（Mac mini）へ申し送る。baseline の置き場は空のまま。

### 50.5 §21.4 の依存順

「#3789・#3790 は §16・§25 の後、他の C 区分と独立」の 1 行（§34.11）は #3789 と重複するため、ここに再掲するだけで §21 本文は書き換えない。

### 50.6 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。`index`・`dim`・`q`・補間方式・shape は確保前に検証し、`index` は `i32::try_from` で変換する（無検査の `as` 変換や `get_unchecked` は使わない）。秘密情報は書かない。
- スコープ外: `Nansum`・`Nanmean`（#3725）、f64 テープ（#3722）、GPU 実機 parity の実測（#3856・#3858）、公開面の追加。
- 変えていないもの: 1 階の経路（`grad.rs`）・tolerance・baseline・ガードレール閾値・依存・`unsafe`・`docs/spec`・既存節の本文・公開 API。
- 本 PR は `Refs #3790 #3724 #3767`。


## 51. 実装記録（イシュー #3792・親 #3719 系。create_graph の C 区分・統計縮約 `LogSumExp`・`Nansum`・`Nanmean`）

### 51.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3792`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §33（#3725）で、本節はその実装記録。`Var`・`Std`・`VectorNorm`・`PNorm` は #3791 の担当で本節では扱わない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「設計記録の推奨どおり、すべての論点を承認」とある。§33.14 の論点 1（実装する）・論点 2（LogSumExp の `±inf` レーンは V2 で 1 階の極限を写す）・論点 4（総括判定から外れる入力は型付きエラーで拒否）・論点 7（GPU parity は §48 の方式）が本節に関わる。論点 3（非有限 x は NaN を伝播し `±inf` を拒否）は `Std`・`L2`・`PNorm`・`Var` が対象で、本 3 Op には当たらない。個別の承認を上乗せして主張しない。

### 51.1 実装したもの

| Op | 公開メソッド | 方式 | forward の写し | cgrad |
|---|---|---|---|---|
| `LogSumExp` | `logsumexp` | V3（非有限レーンは V2） | `Var::logsumexp(dim)` | 値は `grad::logsumexp_vjp`（1 階と同じ関数）、構造は `g_b ⊙ softmax(x_safe)` と `where_cond` 2 段（`+inf` 位置は `g_b / inf_count`、0 位置は 0） |
| `Nansum` | `nansum` | V3（構造は V2） | `Var::nansum(dim)` | 値は `stat_reduce::nan_reduce_vjp_host(mean = false)`、構造は `where_cond(isnan(x), 0, g_b)` |
| `Nanmean` | `nanmean` | V3（構造は V2） | `Var::nanmean(dim)` | 値は同関数（`mean = true`）、構造は `where_cond(isnan(x), 0, g_b / count)` |

- 実装は `crates/autodiff/src/create_graph/stat_reduce_lse_nan.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`。
- `±inf` レーンの分類は `grad::logsumexp_lane_masks`（新設。`logsumexp_vjp` と同じ走査・同じ `nan_propagating_max_f64`）。`logsumexp_vjp` は可視性を `pub(crate)` にしただけで本体は変えていない。NaN レーンはどのマスクにも入れず伝播させる。
- `Nanmean` の `count == 0`（全 NaN）レーンの個数は 1 に守る。構造は全 0 で有限、値はホスト関数の NaN で 1 階と同じ。個数は f32 で持つため 2^24 を超えると丸まるが、影響は構造側だけで値は決まらない。
- `±inf` レーンは `x` を 0 に差し替えてから softmax する（守らないと `where_cond` で選ばれない側でも Softmax の VJP が NaN を出す）。
- 要素数 0 の入力は 1 階に揃え、ゼロ定数を返す。

### 51.2 設計（§33）からの差・明確化

- ファイル名は §33.4 の仮名 `create_graph_stat_reduce` ではなく `stat_reduce_lse_nan.rs`、GPU parity の族名は `stat_reduce_lse_nan`（#3791 の実装物との衝突を避けるため）。
- 総括判定（§33.12）は `check_structure_stages` の写しを作らず、構造の各段が `|g|`（softmax は [0, 1]・マスクは 0/1・`1/count` と `1/inf_count` は 1 以下）で押さえられることから、子テープへ書く前の 1 判定に集約した: `g` に非有限要素がある、または `max|g|·max(1, 軸長)` が `STAGE_BOUND_GUARD`（2^125）以上なら型付き `Err(Backward)` で拒否する。拒否後は既存のロールバックで `child` が空に戻り、同じ `child` で再試行できる。
- 非有限 `g` の拒否は、§33.12 では候補として書かれただけで §33.14 に行が無い。§27.3 と同じ扱いにした明確化で、承認済みとは書かない。x 側は拒否しない（`LogSumExp` は V2 の分岐と伝播、`Nansum`・`Nanmean` はマスクで扱う）。
- 拒否契約の見本として 3 Op を使っていた既存テストを恒久的に未対応の `selu` へ差し替えた: `tests/create_graph.rs` の `create_graph_rejects_unsupported_op_selu`（旧 `..._logsumexp`）・`create_graph_rejects_softmax_mixed_with_unsupported_op_and_keeps_child_empty`、`tests/create_graph_select_reduce.rs` の `adjacent_fail_closed_ops_stay_rejected`、`tests/stat_reduce_parity.rs` の `create_graph_nansum_is_supported_and_unsupported_op_is_a_typed_error`。`tape.rs` の単体テスト 2 件は 3 Op を `true` 側へ移し、`false` のままの隣接 Op は `MatrixNorm` にした。

### 51.3 テスト

- `crates/autodiff/tests/create_graph_stat_reduce_lse_nan.rs`: Hessian と有限差分の REQ-2 突合（3 Op × `dim` None／各軸）、`LogSumExp` の閉形式 `diag(s) − s sᵀ`、`first_order()`／`cg.grad` と 1 階 `Tape::backward` の bit 一致（NaN は値のクラス一致）、`±inf`・NaN・全 NaN レーンの入力、必須ベクトル（`1e20`・`[-1e20, 1e20]`・`1e-30`・非正規化数）の 3 段有限、全 `-inf`／count=0 レーン、`3e38`・`inf`・NaN の上流の拒否と再試行、`1e30` の受理、`jvp_create_graph` の孫テープ、隣接する `selu` の fail-closed。
- `grad.rs` の単体テスト（レーン分類が `logsumexp_vjp` の出力パターンと一致）。
- facade: `{logsumexp,nansum,nanmean}_create_graph_via_facade`（`grad_exact = true`）、`backward_create_graph` の rustdoc に `logsumexp` の HVP の doctest。本族を拒否する `api_surface.rs` の否定ガードは元から無く（§33.1）、反転するものは無い。代わりの正ガードは doctest 実在検査 `backward_create_graph_stat_reduce_lse_nan_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `stat_reduce_lse_nan`（経路 `H`・`Judge::Strict`・`NoMatMul`）の 3 ケースを登録し、`create_graph_stat_reduce_lse_nan_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 51.4 GPU（未実測）

`logsumexp`・`stat_nansum`・`stat_nanmean` を実装するのは `backend-cpu` だけで、CUDA／Metal ではホストへフォールバックする（経路 `H`）。実機の結果はすべて**未実測**で、Phase 10 の #3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。baseline の置き場は空のまま。

### 51.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。shape と `dim` は forward 側の確保前検証を通ったものだけが届き、新しい確保は O(numel) のマスク・定数テンソルと O(レーン数) の個数に限る。本番経路で `unwrap`／`expect` は使わず、内部契約違反は型付きエラーにする。`unsafe` は追加しない。
- スコープ外: `Var`・`Std`・`VectorNorm`・`PNorm`（#3791）、f64 テープの create_graph、`MatrixNorm` の反転、GPU 実機 parity の実測（#3856・#3858）、公開面の追加。
- 変えていないもの: 1 階の経路（`grad.rs` の VJP 本体）・tolerance・baseline・ガードレール閾値・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。
- 本 PR は `Refs #3792 #3725 #3767 #3856 #3858`。

## 52. 実装記録（イシュー #3791・親 #3719 系。create_graph の C 区分・統計縮約 `Var`・`Std`・`VectorNorm`・`PNorm`）

### 52.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3791 #3725 #3767`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §33 で、本節はその実装記録。`LogSumExp`・`Nansum`・`Nanmean` は #3792 の担当で本節では扱わない（記録時点で `false` のまま）。
- 承認根拠: #3767 の所有者の回答コメント <https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013>（2026-11-01）。回答は「設計記録の推奨どおり、すべての論点を承認」「C 区分は全 5 族を実装」「非有限は NaN を伝播し ±inf は拒否」「外れる入力は型付きで拒否」「前提スケールは S0」。承認の範囲はこれを超えて書かない。§33.14 の論点表の番号と回答本文の番号がずれる点は、全論点の一括承認に含まれると読んだ。
- 基準 sha: `335c95432`。

### 52.1 実装したもの

縮約軸を最後へ寄せた `[lanes, n]` に正準化して軸 1 で扱い（`dim=None` は `[1, numel]`。`Reshape`・`Permute`・`Contiguous`）、終わったら元の並びへ戻す。値はすべて V3（1 階と同じホスト関数を `push_v3` で載せる）で、`cg.grad` は CPU で 1 階と bit 一致する。

| Op | 構造 |
|----|------|
| `Var` | `cg = g_b · 2·dev2/(n−c)`。`dev2` は LayerNorm と共有する安定な中心化 `create_graph_norm::stable_centering`（`pub(crate)` にしただけで演算列は不変）。`dev2` について線形なのでスケールは使わない |
| `Std` | 2 段スケール（S0）。`x0 = x/s0`（`s0` はレーンの `max|x|` 以上の 2 のべき乗）→ 安定な中心化 → 子テープ上の `dev2` の実値から `s1` を決めて `dev_s = dev2/s1` → `ss = Σdev_s²/(n−c)` → `std_s = √ss`。`std==0`（ホストが `std_vjp` と同じ順序・精度で f32 丸めを判定）または `dev2` が全ゼロのレーンは、`Sqrt` の入力側と分母を `where_cond` で 1 に置換してから出力を 0 にする |
| `VectorNorm::L1` | `where_cond(x>0, g_b, where_cond(x<0, −g_b, 0))`。0/1 定数を掛けない。x についての二階は 0 |
| `VectorNorm::L2` | `x_s = x/s`、`cg = g_b · x_s/√Σx_s²`。全ゼロレーンは `Sqrt` の入力側を守って出力を 0 にする |
| `PNorm` | `x_s = x/s`、ゼロ要素は `where_cond` で 1 に置換してから `PowScalar`、全ゼロレーンは和を 1 に置換。`cg = g_b · sign · (|x_s|/‖x_s‖_p)^(p−1)` |

- 実装: `crates/autodiff/src/create_graph/stat_varnorm.rs`（新規）、`create_graph.rs` の `replay_op`（4 腕。`VectorNorm` は `ord` で `norm_l1`／`norm_l2` へ。未知の `ord` は内部契約違反の `Err`）・`build_cgrads`（4 腕）・`validate_ancestors`（入口検査 1 行）、`tape.rs` の `supports_create_graph`（`Var`・`Std`・`PNorm` を `true`。`VectorNorm { ord: L1 | L2, .. }` を `true`、`VectorNorm { .. }` を `false`。網羅 match のまま）。`grad.rs` の 4 つの VJP 関数は可視性を `pub(crate)` にしただけで本体は変えていない。
- 写しの Op タグは親と同じ（`norm_p` は p=1／2 で `L1`／`L2` へ委譲するが、親が `PNorm` なら p は 1・2 以外）。
- 子テープへ積む Op は `Reshape`・`Permute`・`Contiguous`・`Narrow`・`Sum`・`Mean`・`Mul`・`Add`・`Where`・`ScalarBinary{Sub,Div}`・`ScalarUnary{Sqrt,Abs,PowScalar,Neg}`・定数 `Leaf` で、すべて `supports_create_graph() == true`（閉包性。孫テープでも族の中で閉じる）。
- 入口検査 `validate_stat_varnorm`（子テープへ書く前）: `Var`／`Std`／`L2`／`PNorm` の入力に ±inf がある、自由度不足（`n <= correction`）、`Var` の `x_i − x_0` が f32 で非有限または `n·max|x_i − x_0| >= 2^125`、未知の `VectorNormOrd`。NaN は通す。
- 総括判定（`g` が手に入った時点で構造を積む前。`Std` だけは `dev2` の実値が要るので中心化まで積んでから）: 構造の forward の各段と、二階の逆伝播（seed の各要素の絶対値 ≤ 1）の「cotangent × 微分係数」と縮約の部分和を f64 で積み上げ、1 段でも `STAGE_BOUND_GUARD`（2^125）以上か非有限なら `AutodiffError::Backward` で拒否する。非有限の上流 `g` も拒否する。NaN を含むレーンは判定から外す。拒否は `backward_create_graph` のロールバックで `child` が空へ戻り、再試行できる。保証範囲は §27.3 と同じ書き方（判定を通った入力に限り、seed の各要素 ≤ 1、三階以上と真値が f32 を超える場合は対象外）。

### 52.2 設計（§33）からの逸脱・判断

- **D1. PNorm の ±inf（§33.14 の点 2 と点 3 の衝突）**: 点 2 は「PNorm の ±inf レーンは V2 で 1 階の極限を写す」、点 3 は「Std／L2／PNorm／Var の非有限な x は NaN を伝播し ±inf は拒否」。所有者の回答本文が「±inf は拒否」と明記しているため、PNorm の ±inf は**入口で拒否**した（fail-closed）。点 2 の PNorm の部分は実装していない。必要なら所有者の判断で別対応にする（`pnorm_vjp` の `input_has_inf` 分岐は create_graph からは到達しない）。点 2 の LogSumExp の部分は #3792 の担当。
- **D2. L1 の非有限な x**: ±inf も NaN も受理する。点 3 の対象は Std／L2／PNorm／Var で L1 は入っていない。構造（3 分岐の `where_cond`）は x=±inf でも有限で、NaN は 1 階と同じく符号 0 になる。テストで固定した。
- **D3. NaN を含むレーン**: 伝播させる。総括判定から外し、NaN レーンが他のレーンへ漏れないことをテストで固定した（1 階と bit 一致、2 階も隣のレーンは有限）。
- **D4. 非有限の上流 `g`**: §27.3 の前例と同じく拒否する（L1 を含む）。
- **D5. 隣接する fail-closed Op**: §33.12 の代替規定に従い、恒久対象外の `Op::Custom` を使う（`MatrixNorm` は B 区分で並行して `true` になりうるため）。
- **D6. 兄弟 #3792 との名前の分離**: §33.4 の単一ファイル名 `create_graph_stat_reduce.rs` ではなく、統合テストは `crates/autodiff/tests/create_graph_stat_varnorm.rs`、サブモジュールは `stat_varnorm.rs`、GPU parity の族名は `stat_varnorm` にした（#3789・#3790 の前例）。§33.4 の 7 Op 一括を 4 Op に分けた形になる。
- **D8. 安定な中心化の軸一般化はしなかった**: 計画の `stable_centering_along` は作らず、`[lanes, n]` への正準化（縮約軸を最後へ寄せる）で既存の `stable_centering`（軸 1）をそのまま使った。LayerNorm／BatchNorm の演算列は bit 同一のまま。
- 前スケール S0 は §27.2 が将来案に残したものを本族で採った（§33.14 の点 6。承認済み）。相対的に極小な要素が f32 で 0 に落ちる場合の二階の精度は保証しない（構造は二階だけを担い値は V3。§45 の S0 と同じ扱い）。
- 実装記録の節番号は、並行する #3792 の実装記録が §51 を使うため、base 取り込み時に #3791 側を §52 へ振り直した。

### 52.3 テスト

| 区分 | テスト |
|------|--------|
| autodiff 統合 | `crates/autodiff/tests/create_graph_stat_varnorm.rs`: 1 階の bit 同一と `cg.grad` の bit 一致（4 Op × `dim` None／各軸 × `correction` 0／1 × `p`、桁落ちする上流付き）、Hessian と 5 点中央差分（h=3e-2。判定式は REQ-2 のまま）の突合（rank 1〜3）、必須ベクトルの 3 段（1 階・HVP・孫テープ再生）有限または拒否で `child` が空、分母ゼロのレーン、入口の拒否（±inf）と遅い拒否（極小の p × 長いレーン・非有限の g・`Var` の `Mean` 部分和）と再試行、構造の全経路の掛け合わせ（受理と拒否の両方が出ることを assert）、NaN 伝播と L1 の ±inf 受理、`jvp_create_graph` の孫テープ、`Op::Custom` との合成が fail-closed |
| autodiff 単体 | `stat_varnorm.rs` の単体テスト（レーン並べ替え・上界判定・`check_var`／`check_pnorm`・std ゼロ判定）、`tape.rs` の `stat_varnorm_family_supports_create_graph` |
| facade | `create_graph_facade.rs` の `{var,std,norm_l1,norm_l2,norm_p}_create_graph_via_facade`（`grad_exact = true`）、`create_graph_gpu_parity.rs` の登録 5 行と CPU 自己検査 `stat_varnorm_cases_pass_cpu_against_cpu`、rustdoc の doctest（`x.var(None, 1)`）、`api_surface.rs` の正ガード `backward_create_graph_stat_varnorm_usage_doctest_is_present_and_compiled` とすり替え検出の自己テスト |

本族を拒否する否定ガードは `api_surface.rs` に元から無く（§33.1）、反転するものは無い。既存テストの拒否の見本に 4 Op を使っているものは無く、差し替えは不要だった。

CI（CPU）相当の結果は PR の検証欄に記録する。

### 52.4 GPU 実機 parity

**未実測**。`BackendOps::var`／`vector_norm`／`vector_norm_p` を実装するのは `backend-cpu` だけで、CUDA／Metal ではホストへフォールバックする。`Std` は対応する `BackendOps` メソッドが無く常にホスト実装（経路 `H`。pass は「経路の parity」でカーネル同士ではない）。実機テストは `create_graph_stat_varnorm_cuda_matches_cpu`（GB10、#3856）と `create_graph_stat_varnorm_metal_matches_cpu`（macOS 限定、#3858）で、どちらも `#[ignore]`。判定は `Judge::Strict`、構造に MatMul は無いので S3 は `NoMatMul`。Linux 側の値で pass とは書かない。baseline の置き場は空のまま。

### 52.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。shape・`dim`・`correction`・`p` は forward 側の確保前検証を通ったものだけが届き、`dim` の範囲は入口でも再確認する。総括判定はホスト走査で、新しい確保は O(numel) の f64／f32 一時領域だけ。`get_unchecked` は使わない（REQ-8）。拒否は子テープへ書く前か、ロールバックで `child` が空に戻る経路のどちらかで、本番経路に `unwrap`／`expect`／panic は無い。依存・`unsafe` の追加なし。秘密情報・ホスト名は書かない。
- スコープ外: `LogSumExp`・`Nansum`・`Nanmean`（#3792）、PNorm の ±inf レーンを V2 で受理すること（D1。所有者が求めれば別対応）、GPU 実機 parity の実測（#3856・#3858）、f64 テープの create_graph（#3722）、S2 の実装、`VectorNormOrd` の新 variant。
- 変えていないもの: `docs/spec`・`Cargo.toml`／`Cargo.lock`・`unsafe`・REQ-2 の tolerance 定数・parity baseline（空のまま）・ガードレール閾値・FMA 契約・`AutodiffError` の variant・facade の公開名とシグネチャ（rustdoc と doctest を足しただけ）・1 階 VJP の本体と出力値・既存節の本文。

## 54. 実装記録（イシュー #3799・親 #3719 系。create_graph の B 区分・損失の二値・マージン系 `BceLoss`・`BceWithLogitsPosWeightLoss`・`SoftMarginLoss`・`HingeEmbeddingLoss`・`MarginRankingLoss`・`SigmoidFocalLoss`）

### 54.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3799`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §39（#3730）で、本節はその実装記録。回帰系の 3 variant は #3798（§53）の担当で本節では扱わない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「B 区分は §38〜§44 の推奨どおり実装する」とある。§39.16 の論点（実装する・f64 を持つ variant は V3・Bce は V1 + V2・focal の飽和域は型付きで拒否・総括判定から外れる入力は型付きエラーで拒否・NaN は伝播し `±inf` は拒否・Softplus は threshold=20・GPU parity は §48 の方式・隣接見本は `Op::Custom`）が本節に関わる。個別の承認を上乗せして主張しない。

### 54.1 実装したもの

| Op | 公開メソッド | 方式 | forward の写し | cgrad |
|---|---|---|---|---|
| `BceLoss` | `bce_loss`・`bce_with_logits_loss` | V1 + V2（f32） | `kind` で公開メソッドを選ぶ。未知の `BceKind` は `Err(Backward)` | Logits は `dinput = s ⊙ (σ(x) − t)`・`dtarget = −s ⊙ x`。Probabilities は `dinput = s ⊙ (x − t)/D`（`D` は `x(1−x) < 1e-12` のレーンで定数 `1e-12`、それ以外は `x(1−x)`）・`dtarget = −s ⊙ (L(x) − L(1−x))`（`L(u)` は `ln u < −100` のレーンで定数 `−100`、それ以外は `Log(u_safe)`） |
| `BceWithLogitsPosWeightLoss` | `bce_with_logits_loss_with`（`pos_weight`） | V3 | `BceWithLogitsOptions::pos_weight(payload)`。payload は input の shape へ展開済みなので `broadcast_to` は恒等で、写した Op の payload は親と同じ | 値は `bce_with_logits_pos_weight_loss_vjp`。構造は `lw = 1 + (P−1) ⊙ t`・`dx = s ⊙ ((1−t) − lw ⊙ σ(−x))`・`dt = s ⊙ (−x + (P−1) ⊙ Softplus(−x; 1, 20))` |
| `SoftMarginLoss` | `soft_margin_loss` | V3 | `Var::soft_margin_loss` | 値は `soft_margin_loss_vjp`。構造は `dx = s ⊙ (−y) ⊙ σ(−y ⊙ x)` |
| `HingeEmbeddingLoss` | `hinge_embedding_loss` | V3 + V2 | `Var::hinge_embedding_loss` | 値は `hinge_embedding_loss_vjp`。構造は `where(y==1, s, where(margin−x > 0, −s, 0))`。マスクは 1 階と同じ f64 比較で、境界 `x == margin` は 0 |
| `MarginRankingLoss` | `margin_ranking_loss` | V3 + V2 | `Var::margin_ranking_loss` | 値は `margin_ranking_loss_vjp`。構造は `active = (−y(x1−x2) + margin ≥ 0)`（f64。境界は通す）で `dx1 = where(active, −s ⊙ y, 0)`・`dx2 = where(active, s ⊙ y, 0)` |
| `SigmoidFocalLoss` | `sigmoid_focal_loss` | V3 + V2 | `SigmoidFocalLossOptions::alpha(..).gamma(..)` | 値は `sigmoid_focal_loss_vjp`。構造は `dx = s ⊙ α_t ⊙ [(p − t) ⊙ q^γ + γ ⊙ ce ⊙ q^(γ−1) ⊙ (1−2t) ⊙ p ⊙ (1−p)]`（`α_t`・`t` は定数、`ce = (1−t) x + Softplus(−x; 1, 20)`） |

- 実装は `crates/autodiff/src/create_graph/loss_binary_margin.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`。`grad.rs` は `margin_ranking_loss_vjp` と `elementwise_loss_scale` の可視性を、`eval.rs` は `BCE_LOG_CLAMP_MIN` の可視性を `pub(crate)` にしただけで本体・値は変えていない（Bce の dtarget のマスクは 1 階と同じ定数を使い二重管理しない）。
- `s` は `loss_scale_bcast` で子テープ上の `g` を通すので、損失が根でなくても二階が `g` へ流れる。
- 要素数 0 の入力は 1 階に揃え、ゼロ定数を返す。区分定数の損失（Hinge・MarginRanking）の Hessian は損失が根のとき全ゼロで、`g` を通る分だけ二階が流れる。

### 54.2 設計（§39）からの差・明確化

- ファイル名は `loss_binary_margin.rs`、GPU parity の族名は `loss_binary_margin`（#3798 の `loss_regression` との衝突を避けるため）。総括判定のヘルパー（`stage`・`upstream_scale` など）は #3798 と共有せず、この新モジュールの private 関数として同等のものを置いた（両 PR が独立にマージできるようにするため）。マージ後の共通化は別途の整理候補。
- 総括判定（§39.12）は variant ごとに構造の各段と二階逆伝播の「cotangent × 微分係数」（係数は f32 で先に作られるので単独でも）を f64 の三角不等式で上から押さえ、非有限または `STAGE_BOUND_GUARD`（2^125）以上の段があれば子テープへ書く前に型付き `Err(Backward)` で拒否する具体形にした。拒否後は既存のロールバックで `child` が空に戻り、同じ `child` で再試行できる。
- Bce Probabilities の `L(u)` は `ln u ≥ −100` のレーンで `Log` の VJP `1/u` を f32 で作る。`u` が約 `2.4e-38` 未満の非 clamp レーン（`ln u` が `−100` の少し上の非正規数付近）は `1/u` が overflow するため拒否する。clamp 側（`ln u < −100`）は定数なので受理する。
- focal の飽和域: `0 < γ < 1` または `1 < γ < 2` のとき、`q = t σ(−x) + (1−t) σ(x)`（f64 で評価）が `f32::MIN_POSITIVE` 未満のレーンを拒否する（`q^(γ−1)`・`q^(γ−2)` が発散するため）。1 階は `0 < γ < 1` かつ `q == 0` の第 2 項を極限値 0 とするため、ここで 1 階と 2 階の受理範囲が分かれる（§39.5 の既知の差。V2 で極限値を写す代替案は採っていない）。`γ == 0`・`γ == 1`・`γ ≥ 2` の飽和レーンは受理する（`γ == 1` は `PowScalar` を構造に積まない）。`q_safe` による置き換えは、飽和域を拒否するため不要になり積んでいない。
- 非有限の `g` と、入力（x・target・x1・x2）の `±inf` は拒否する。NaN のレーンは段検査から外して伝播させる。追跡されていない入力も保守的に同じ検査へ含める。これらは §39.12 の具体化・明確化であり、個別の承認を上乗せして主張しない。
- 既存の拒否見本テスト（`tests/create_graph.rs` の `create_graph_still_rejects_remaining_loss_ops` と `tape.rs` の `first_wave_losses_are_supported_and_neighbors_stay_closed`）は、見本が `KlDivLoss` で本節の 6 variant では壊れないため本 PR では触らない。`Op::Custom` 基準への差し替えは #3798 が担う（§39.4 の「どちらが先に入っても壊れない」を満たす）。`tape.rs` には 6 variant を確かめる単体テスト `binary_margin_losses_support_create_graph` を追加した。

### 54.3 テスト

- `crates/autodiff/tests/create_graph_loss_binary_margin.rs`: `first_order()` と 1 階の bit 一致（`cg.grad` は V3 の 5 variant が bit 一致、Bce が REQ-2）、損失が根でないときの子テープ上の損失値の写し（forward と bit 一致。`pos_weight` payload の冪等性を含む）、Hessian と有限差分の REQ-2 突合（損失が根の場合と根でない場合。h と h/2 の Richardson 外挿。Bce Probabilities だけ刻みを 0.01 にした）、追跡する target との混合二階項の独立な解析式との突合、`jvp_create_graph` の孫テープ、必須ベクトルの有限または拒否（focal の飽和域は `γ=0.5`・`1.5` を拒否し `γ=0`・`1`・`2` を受理）、`g = ±3e38` の拒否と再試行、区分境界（Hinge の `x == margin`・MarginRanking の `raw == 0`・Bce の ln 境界と `D` の境界）、`±inf` の拒否と NaN の伝播、空テンソル、隣接する `Op::Custom` の fail-closed。
- facade: `{bce_loss,bce_with_logits_pos_weight_loss,sigmoid_focal_loss,margin_ranking_loss}_create_graph_via_facade`、`backward_create_graph` の rustdoc に `bce_with_logits_loss` の HVP の doctest。本族を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い。代わりの正ガードは doctest 実在検査 `backward_create_graph_loss_binary_margin_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `loss_binary_margin` の 6 ケース（Bce は経路 `K`、残る 5 つは経路 `H`。いずれも `Judge::Strict`・`NoMatMul`）を登録し、`create_graph_loss_binary_margin_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 54.4 GPU（未実測）

Bce の 1 階は融合カーネル `bce_loss_backward` を通り、残る 5 つの 1 階はホスト関数（CUDA／Metal ではホストへ実体化）である。実機の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline の置き場は空のまま。

### 54.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。shape・`pos_weight`（有限かつ非負）・`y`（±1）・`target`（[0, 1]）・`alpha`・`gamma`・`margin` は forward 側の検証を通ったものだけが届き、写しは公開 `Var` メソッド経由なので検証は迂回されない。新しい確保は O(numel) のマスク・f64 一時領域・定数テンソルに限る。本番経路で `unwrap`／`expect` は使わず、内部契約違反は型付きエラーにする。`unsafe` は追加しない。
- スコープ外: 回帰系 3 variant（#3798）、クラス軸系（#3731・#3800）、`CtcLoss`、`Reduction::None` の追加、f64 テープの create_graph、GPU 実機 parity の実測（#3857・#3859）、公開面の追加、#3798 との総括判定ヘルパーの共通化。
- 変えていないもの: 1 階の経路（`grad.rs` の VJP 本体）・tolerance・baseline・ガードレール閾値・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文（§26.2 の表の 1 行を除く）・公開 API。
- 本 PR は `Refs #3799 #3730 #3767 #3857 #3859`。

## 53. 実装記録（イシュー #3798・親 #3719 系。create_graph の B 区分・損失の回帰系 `KlDivLoss`・`PoissonNllLoss`・`GaussianNllLoss`）

### 53.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3798`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §39（#3730）で、本節はその実装記録。二値・マージン系の 6 variant は #3799 の担当で本節では扱わない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「B 区分は §38〜§44 の推奨どおり実装する」とある。§39.16 の論点（実装する・f64 を持つ variant は V3・KlDiv は V1 + V2・Gaussian の clamp は素通し・総括判定から外れる入力は型付きエラーで拒否・NaN は伝播し `±inf` は拒否・GPU parity は §48 の方式・隣接見本は `Op::Custom`）が本節に関わる。個別の承認を上乗せして主張しない。

### 53.1 実装したもの

| Op | 公開メソッド | 方式 | forward の写し | cgrad |
|---|---|---|---|---|
| `KlDivLoss` | `kl_div_loss`・`kl_div_loss_with_log_target` | V1 + V2（f32） | `kind` で公開メソッドを選ぶ。未知の `KlDivTarget` は `Err(Backward)` | Probabilities は `dinput = −(s ⊙ t)`・`dtarget = where(t≠0, s ⊙ ((ln t_safe + 1) − x), 0)`、LogProbabilities は `dinput = −(s ⊙ e^t)`・`dtarget = s ⊙ (e^t ⊙ ((t − x) + 1))` |
| `PoissonNllLoss` | `poisson_nll_loss` | V3 + V2 | `Var::poisson_nll_loss` | 値は `grad::poisson_nll_loss_vjp`（1 階と同じ関数）、構造は `log_input` の分岐と、`full` の Stirling 項を `t > 1` マスクの `where_cond` で選ぶ |
| `GaussianNllLoss` | `gaussian_nll_loss` | V3 | `Var::gaussian_nll_loss` | 値は `gaussian_nll_loss_vjp`、構造は `c = (var − const(var)) + const(max(var, eps))` の素通し形で `q = d/c`・`dx = s ⊙ q`・`dt = −dx`・`dvar = 0.5 s ⊙ (1/c − q²)` |

- 実装は `crates/autodiff/src/create_graph/loss_regression.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`。`grad.rs` は `poisson_nll_loss_vjp` と `elementwise_loss_scale` の可視性を `pub(crate)` にしただけで本体は変えていない。
- `s` は `loss_scale_bcast` で子テープ上の `g` を通すので、損失が根でなくても二階が `g` へ流れる。
- マスクで選ばれない分岐の入力（`t == 0` の `Log`、`t <= 1` の `Log`/`Div`）は、演算に入れる前に安全な値へ置き換える。
- 要素数 0 の入力は 1 階に揃え、ゼロ定数を返す。

### 53.2 設計（§39）からの差・明確化

- ファイル名は `loss_regression.rs`、GPU parity の族名は `loss_regression`（#3799 の実装物との衝突を避けるため）。
- 総括判定（§39.12）は variant ごとに構造の各段と二階逆伝播の係数を f64 の三角不等式で上から押さえ、非有限または `STAGE_BOUND_GUARD`（2^125）以上の段があれば子テープへ書く前に型付き `Err(Backward)` で拒否する具体形にした。拒否後は既存のロールバックで `child` が空に戻り、同じ `child` で再試行できる。固有の拒否: Poisson 非 log の `x + eps <= 0`、Gaussian の `max(var, eps) == 0`、KlDiv LogProbabilities の `exp(t)` の overflow。
- Poisson 非 log の `u = x + eps` は構造側が f32 の `Add` で作るため、検査も同じ f32 加算の結果で行い（`stage(u)`）、f64 では有限でも f32 で inf になる入力（例: `eps = x = 2e38`）を子テープ構築前に拒否する。
- 非有限の `g` と、入力の `±inf` は拒否する。NaN のレーンは段検査から外して伝播させる。追跡されていない入力も保守的に同じ検査へ含める。これらは §39.12 の具体化・明確化であり、個別の承認を上乗せして主張しない。
- 拒否契約の見本として `KlDivLoss` を使っていた既存テストを恒久的に未対応の `Op::Custom` へ差し替えた: `tests/create_graph.rs` の `create_graph_still_rejects_custom_downstream_of_loss`（旧 `..._remaining_loss_ops`）、`tape.rs` の単体テスト `create_graph_supported_losses_and_custom_stays_closed`（旧 `first_wave_losses_are_supported_and_neighbors_stay_closed`）。

### 53.3 テスト

- `crates/autodiff/tests/create_graph_loss_regression.rs`: `first_order()` と 1 階の bit 一致（`cg.grad` は Poisson・Gaussian が bit 一致、KlDiv が REQ-2）、Hessian と有限差分の REQ-2 突合（損失が根の場合と根でない場合。x・target・var を 1 本の葉から切り出して混合二階項も含む。差分は h と h/2 の Richardson 外挿）、Gaussian の clamp 区間の独立な解析式との突合、`jvp_create_graph` の孫テープ、必須ベクトルの有限または拒否、`g = ±3e38` の拒否と再試行、区分境界（KlDiv の `t == 0`・Poisson の `t == 1`・Gaussian の `var == eps`）、`±inf` の拒否と NaN の伝播、空テンソル、隣接する `Op::Custom` の fail-closed。
- facade: `{kl_div,poisson_nll,gaussian_nll}_loss_create_graph_via_facade`、`backward_create_graph` の rustdoc に `poisson_nll_loss` の HVP の doctest。本族を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い。代わりの正ガードは doctest 実在検査 `backward_create_graph_loss_regression_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `loss_regression` の 3 ケース（KlDiv は経路 `K`、Poisson・Gaussian は経路 `H`。いずれも `Judge::Strict`・`NoMatMul`）を登録し、`create_graph_loss_regression_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 53.4 GPU（未実測）

KlDiv の 1 階は融合カーネル `kl_div_loss_backward` を通り、Poisson・Gaussian の 1 階はホスト関数（CUDA／Metal ではホストへ実体化）である。実機の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline の置き場は空のまま。

### 53.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。shape・`eps`・`var >= 0` は forward 側の検証を通ったものだけが届く。新しい確保は O(numel) のマスク・f64 一時領域・定数テンソルに限る。本番経路で `unwrap`／`expect` は使わず、内部契約違反は型付きエラーにする。`unsafe` は追加しない。
- スコープ外: 二値・マージン系 6 variant（#3799）、クラス軸系（#3731・#3800）、`CtcLoss`、f64 テープの create_graph、GPU 実機 parity の実測（#3857・#3859）、公開面の追加。
- 変えていないもの: 1 階の経路（`grad.rs` の VJP 本体）・tolerance・baseline・ガードレール閾値・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文（§26.2 の表の 1 行を除く）・公開 API。
- 本 PR は `Refs #3798 #3730 #3767 #3857 #3859`。

## 55. 実装記録（イシュー #3800・親 #3719 系。create_graph の B 区分・損失のクラス軸系 `CrossEntropyLossWithOptions`・`MultiMarginLoss`・`MultiLabelMarginLoss`・`MultiLabelSoftMarginLoss`・`CosineEmbeddingLoss`・`TripletMarginLoss`）

### 55.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3800`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §40（#3731）で、本節はその実装記録。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「B 区分は §38〜§44 の推奨どおり実装する」「CtcLoss は対象外とし恒久的に fail-closed にする」「§40 点 6（hinge 境界は継承）は推奨どおり」とあり、§40.16 のほかの論点（6 variant を実装・CEWO は V3・Cosine と Triplet は S1・Triplet の `1<p<2` かつ `u==0` は拒否・NaN は伝播し `±inf` は拒否・GPU parity は §48 の方式・隣接見本は `Op::Custom`）も推奨どおり。個別の承認を上乗せして主張しない。
- `CtcLoss` は承認により恒久的に対象外で、`supports_create_graph` は `false` のまま。拒否経路も変えていない。#3801 の docs のみのクローズは本 PR の作業ではない。

### 55.1 実装したもの

| Op | 公開メソッド | 方式 | cgrad |
|---|---|---|---|
| `CrossEntropyLossWithOptions` | `cross_entropy_loss_with` | V3 + V1 | 値は `cross_entropy_loss_with_options_vjp`。構造は `dx = where(valid, s ⊙ (A ⊙ softmax(x) − B), 0)`。`A = (1−ε) w_t + (ε/C) Σw`・`B_c = (1−ε) w_t δ_{c,t} + (ε/C) w_c`・`valid` はホストが f64 で作る定数。Mean の分母は非 ignore サンプルの重み和 `W`（`g / const(W)`）。`Σw == 0` と `Mean && W == 0` は定数ゼロ |
| `MultiMarginLoss` | `multi_margin_loss` | V3 + V2 | p=1 は `where(K≠0, s ⊙ const(K), 0)`（`K` は `w_y/C` の符号付き個数）、p=2 は `H = where(M, 2Z, 0)`・`dx = s ⊙ c_w ⊙ where(onehot_y, −Sum(H), H)`。`Z = margin − x_y + x`（`x_y` は `Gather`）、`M` は 1 階と同じ f64 の厳密 `z > 0` |
| `MultiLabelMarginLoss` | `multilabel_margin_loss` | V3 + V2 | x について区分定数。`dx = where(K≠0, s ⊙ const(K/C), 0)`（重複 target は重複分だけ数える） |
| `MultiLabelSoftMarginLoss` | `multilabel_soft_margin_loss` | V3 + V1 | `dx = s ⊙ (const(w_c/C) ⊙ (σ(x) − t))`。`σ(x) − t` は符号別の安定形（x ≥ 0: `(1−t) − σ(−x)`、x < 0: `σ(x) − t`）。大きい側の σ を Sigmoid の出力から作ると VJP の `y(1−y)` が f32 で曲率を失うため（§54 と同じ扱い） |
| `CosineEmbeddingLoss` | `cosine_embedding_loss` | V3 + V2 + S1 | 行ごとに 2 のべき乗の `s_i = max(max|x_i|, √ε)` で `x/s` を作り、`ε` を `ε/s²` へ変換する。`Mul`・`Sum`・`Sqrt`・`Div` でノルムを組み、`dx1 = s_b ⊙ coeff ⊙ (1/s1) ⊙ (b'/den − cos ⊙ a'/m1')`（`dx2` も同形）。`coeff ∈ {−1, +1, 0}` は 1 階と同じ f64 の `cos` で決める V2 定数 |
| `TripletMarginLoss` | `triplet_margin_loss` | V3 + V2 + S1 | 差分 `v = x − y + eps` から p ノルムの勾配を組む。p=2 は `u/norm'`、p=1 は符号の V2 定数、一般の p は `sign(u) ⊙ (|u|/norm')^(p−1)`。`hinge_active`（`>=`）・`an_coeff`（1／0／0.5）・`norm == 0` は V2。寄与は 1 階 VJP と同じ `da = g_ap − c_an g_an`・`dp = −g_ap − c_pn g_pn`・`dn = c_an g_an + c_pn g_pn` |

- 実装は `crates/autodiff/src/create_graph/loss_class.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`（ワイルドカードは足していない）。`grad.rs` は `cross_entropy_loss_with_options_vjp`・`cosine_embedding_loss_vjp`・`triplet_margin_loss_vjp` の可視性を `pub(crate)` にしただけで、本体・値は変えていない。`create_graph.rs` の `reduce_dim_bcast` を `pub(super)` にした。
- 再生（`replay_op`）は公開 `Var` メソッドへ委譲するので forward の検証を迂回しない。`MultiMarginLoss` の `targets`／`weight`、`MultiLabelMarginLoss` の `targets` は `Op` payload の `Vec` から `Tensor` を組み直して渡す。
- `s` は `loss_scale_bcast` で子テープ上の `g` を通すので、損失が根でなくても二階が `g` へ流れる。CEWO だけ分母が `W` なので `g / const(W as f32)` の別経路にした。
- `g.mul(0/1 定数)` は使わず、区分は `where_cond` で選ぶ（`inf·0 = NaN` を避ける）。
- 要素数 0 の入力は 1 階に揃え、ゼロ定数を返す。

### 55.2 設計（§40）からの差・明確化

（既定オプションの `CrossEntropyLoss` への同判定の適用は §77。）

- **`Op::VectorNorm`／`Op::PNorm` を使わない理由**: §40 の基準 sha 以降、`VectorNorm`（L1・L2）と `PNorm` は #3942（§52）で `supports_create_graph` が `true` になった。それでも Cosine・Triplet のノルムは §40.10 のとおり `Mul`・`Sum`・`Sqrt`・`Div`（Triplet は `Abs`・`PowScalar`）で手に組み、S1 の行スケールと `ε → ε/s²` の変換を入れた。承認は S1 の構造（スケール・`ε/s²` の扱い・総括判定）に対して出ており、`norm_l2`／`norm_p` への簡略化はその前提を変えるため。
- Triplet のスケール `mx` は、設計の「2 のべき乗」ではなく**行ごとの差分の最大絶対値**（ホスト定数）にした。2 のべき乗に切り上げると最大要素が `(0.5, 1]` に入り、`p` が大きいとき（`p = 1024` 等）`Σ(|v|/mx)^p` が f32 で 0 に潰れて `norm'` が 0 になるため。最大絶対値で割れば最大要素が約 1 になり、`norm' ≥ 約 1` が保たれる。`1/mx` が f32 で表せない小さな差分（`max|v| < 2^-100`、全要素 0 の行を除く）は拒否する。Cosine は `norm'` が `ε'` 側でも `m' ≥ 約 0.25` となるので、設計どおり 2 のべき乗を使う。
- Triplet の `1<p<2` で差分が 0 のレーンは、**活性でない行も含めて**拒否する。非活性行の構造にも `PowScalar(p−1)` が積まれ、`0·inf = NaN` が二階へ混ざるのを避けるため（設計は「二階が発散するので拒否」。承認は論点 5 の拒否）。`p = 1`・`p = 2`・`p > 2` では差分 0 のレーンを受理する（p=2 は `u/norm'` で曲率を保つ）。
- 総括判定（§40.12）の第 1 の軸（overflow）は、variant ごとに構造の各段と二階逆伝播の「cotangent × 微分係数」を f64 で上から押さえ、非有限または `STAGE_BOUND_GUARD`（2^125）以上の段があれば子テープへ書く前に型付き `Err(Backward)` で拒否する具体形にした。拒否後は既存のロールバックで `child` が空に戻り、同じ `child` で再試行できる。§40.5 の必須ベクトル 3 件（MultiMargin p=2 の `H` overflow・MultiLabelSoft の `weight=1e30`・MultiMargin p=1 の `weight=1e20`）は拒否される。
- **総括判定の第 2 の軸（相殺・桁落ち）**: 第 1 の軸は「大きな値」しか見ないため、ε の吸収や差し引きの桁落ちで構造の二階が有限のまま f64 の参照から外れる入力を通していた（PR #3947 のレビューで同じ類型の指摘が続いた。例: x1=[1]・x2=[1]・y=[1]・Sum の Cosine に 1e10 を掛けると、f32 の `m' = a'² + ε'` から `ε'` が丸めで消えて二階が 0 になる。真値は `3·1e10·ε/(1+ε)^3` で約 0.03）。`push_v3` は 1 階の値しか補正しないので、構造内の差し引きの丸めはそのまま二階へ入る。経路ごとに条件を足すのをやめ、次の 1 つの判定（`loss_class.rs::cancel_check`）に寄せた。構造を積む前に、seed が 1 要素（Hessian の 1 列）のときの二階の各要素を構造の演算順どおりに f64 で展開し、参照値 `V` と、同じ式を各項の絶対値の和で評価した `M`（相殺が無ければ `|V|` と等しい）を求める。誤差の見積り `coeff·M·scale`（`scale` は上流 `|g|`・`1/n`・`1/W`・行スケール `1/s` 等の積）が絶対 1e-5 未満でも、`coeff·M ≤ (1e-3/2)·|V|` でもない要素が 1 つでもあれば型付き `Err(Backward)` で拒否する。形は `linalg_fft.rs::rounding_ok` と同じで、tolerance 定数は `tensor-core::tolerance` から読み、値は変えない（相対は許容の半分を使う）。`coeff = (2·L + 4)·2^-23` で、`L` は最長の縮約長（Cosine・Triplet は行の幅 `d`、CEWO・MultiMargin は軸長 `C`、MultiLabelSoft は 1。f32 の逐次和でも成り立つ最悪値として長さに比例させる）。Triplet は p ノルムの累乗で相対誤差が増幅されるため `2·(|p−1| + 1)·(κ + 1)·2^-23` を足す（`κ = (|x − y| + |eps|)/|v|` は差分の再構成の条件数）。ε の吸収は「`M` に比べて小さい `V`」として同じ式で検出される。
- **f32 の中間値の underflow（同じ判定の第 2 項）**: 構造が f32 で計算する中間値が、ホストの f64 では非ゼロ（または正規数）なのに f32 では 0 や非正規数になると、その成分の曲率が消える（PR #3947 のレビューで 2 回指摘された類型。例: rank 1 の anchor=[0,0,0]・positive=[−1e10,−1e10,−1e-40]・negative=[−2e10,−1e10,−2e-40]・p=2.1・eps=0・margin=3e10・Sum・1e14 倍では、差分の第 3 成分が `v·(1/mx)` で 0 になり、positive の第 3 成分の Hessian 対角は参照約 0.0765 に対し構造は 0）。個別の条件にせず、判定の誤差の見積りを `(|V_str − V| + coeff·M)·scale` に広げた。`V_str` は、構造が f32 で計算する中間値を f32 で再現し、それを同じ展開式に入れて組んだ値である。比べる値は、CEWO の Softmax（`exp(x − max)` の逐次和と除算）・定数 `A`・`B`、MultiMargin の `Z`・定数 `c_w`・`K`、MultiLabelMargin の定数 `K/C`、MultiLabelSoft の `Sigmoid(−|x|)`・安定形の差し引き・定数 `w_c/C`、Cosine の `a·(1/s)`・`Σa'² + ε'`・`sqrt`・内積・`cos`、Triplet の差分の再構成・`v·(1/mx)`・`|u|^p` の逐次和・`ssum^(1/p)`・`|u|/N`・`PowScalar` とその微分係数、全 variant の `s_b`（子テープの f32 の `g / n`・`g / W`）。f32 の再現値がどれも `coeff` 以内で f64 の値と一致する行は、従来どおり `V_str = V` として O(d) の速い経路を使う。ずれる行（underflow・非正規数・再構成の桁落ち）は、速い経路を使わず要素ごとに比べる。
- **相殺の判定の検出範囲（契約）**:
  - Cosine: x 経路の 4 ブロック（dx1／dx2 × x1／x2）の全要素と、g 経路（`b'/den − cos·a'/m'`）。平行に近い行と ε の吸収はここで拒否される。
  - CEWO: x 経路は Softmax の VJP の対角 `y_j(1 − y_j)`（確信度の高い行で相殺。参照の `1 − y_j` は他クラスの和で作る）。非対角は単項で相殺しないため、`coeff` が相対の半分を超える長い軸（C が約 2000 超）のときだけ上位 2 クラスの積で絶対判定を確かめる。g 経路は `A·y − B`（target の `A·y_t ≈ B_t`）。
  - MultiMargin p=2: g 経路の `Z = (margin − x_y) + x_j` と target レーンの `−ΣH`。x 経路は `±2·c_w` の同符号の和で相殺しない。既存の再構成の検査（2^-10）は残す。
  - MultiLabelSoft: g 経路の `σ(x) − t`（安定形の差し引き）。x 経路の `σ(1−σ)` は安定形で単項になり相殺しない。
  - Triplet（p ≠ 1）: 9 ブロック（da／dp／dn × a／p／n）の全要素と g 経路。1 成分が支配的な差分（p=2 では `(1 − û²)/‖v‖`）と、`H_ap − c_an·H_an`・`H_ap − c_pn·H_pn` の 2 ペアの差を含む。p=1 は符号の定数で二階は厳密に 0 なので対象外。既存の再構成・norm の丸めの検査は残す。
  - MultiLabelMargin と MultiMargin p=1: x について区分定数で、構造の係数は f32 の定数の和なので相殺が起きず対象外。
  - 定数と `s_b`: MultiMargin（p=1 の `K`・p=2 の `c_w`）・MultiLabelMargin の `K/C`・MultiLabelSoft の `w_c/C`・CEWO の `A`・`B`・全 variant の `s_b` は、f32 の値と f64 の値の差を同じ判定で比べる（f32 で 0 や非正規数になる定数で曲率・g 経路が消える入力を拒否する）。
  - f32 の中間値の underflow: 上の各 variant で、構造が f32 で計算する中間値を f32 で再現する。再現の範囲は前項の列挙のとおり。CPU の逐次の演算順で再現し、和の順序の違い（GPU 等）は `coeff` の長さ比例項に含める。
  - 離散量（符号・マスク・活性判定など）: `V_str` は、構造の子テープが実際に使う離散量から組む。ホストの f64 由来の値を `V` と共有するのは、構造自身もその値を V2 定数として使う箇所に限る。洗い出した結果（PR #3947 のレビューの指摘を受けた全数の確認）は次のとおり。
    - 構造が f32 の値から決める離散量は Triplet の符号だけである。p=2 の `u/norm'` は勾配の符号を f32 の `u` から取る。一般の p では、`Abs` の VJP が逆伝播の符号を f32 の `u` から取る（`sign(0) = 0`）。`V_str` ではこの 2 つを f32 の `u` の符号に置き換えた（`PairRow` の `sg`・`sa`・`dsg`）。一般の p の勾配の符号 `sign_c` は V2 定数（ホスト）のままである。f32 の符号がホストと異なる行は、速い経路を使わず要素ごとに比べる。
    - f32 の再構成で符号が反転する入力は作れない。丸めは単調で、`eps` は f32 で表せるからである。`(x − y) + eps > 0` なら `fl(x − y) ≥ −eps` となり、よって `fl(fl(x − y) + eps) ≥ 0` が成り立つ（負も同様）。正の `fl(1/mx)` を掛けても、符号は反転せず 0 へ潰れるだけである。0 への潰れは、`pair_info` の「0 と非 0 の不一致」と underflow の判定で拒否される。テスト `triplet_f32_reconstruction_never_flips_sign_and_collapse_is_rejected` は、桁落ちの近傍の格子で反転が無いことを全数で確かめる。反転に最も近い入力（f32 で 0、f64 で −1.96e-8）が拒否されることも確かめる。
    - ほかの離散量は、どれも構造が V2 定数として使うホストの値で、`V_str` が共有して正しい。該当するのは次のとおり。
      - Triplet: `hinge_active`・`an_coeff` のマスク・全 0 行のマスク・一般の p の `sign_c`
      - Cosine: `coeff ∈ {−1, 0, +1}`・活性マスク・行スケール
      - CEWO: `valid`（ignore と範囲外）・`A`・`B`
      - MultiMargin: マスク `M`（f64 の `z > 0`）・onehot・p=1 の `K`
      - MultiLabelMargin: `K`
      - MultiLabelSoft: 符号別の安定形の分岐（f32 の入力 `x` から決まり、ホストの `f64::from(x)` と同じ符号）
    - MultiMargin p=2 で、ホストでは `z > 0` なのに f32 の `Z` が 0 以下になる場合は、構造が `where(M, 2Z, 0)` で f32 の `Z` を使うので、`V_str` も f32 の `Z` を使う。Softmax の最大値の引き算は値を変えない（離散量が結果に効かない）。
  - 計算量: 行ごとに O(d) の速い経路を先に試す。速い経路は、f32 の再現値がどれも `coeff` 以内で一致し、かつブロックの `M` の上界で絶対判定を満たすかを見る。満たさないブロックだけ O(d²) で走査する（CEWO の非対角は、再現値がずれる行だけ O(C²)）。
- **保証範囲（本節の数値契約。§27.3 の書き方に揃える）**: 保証は総括判定（第 1・第 2 の軸）を通った入力に限る。通った入力では、1 階・`cg.grad`（1 階と bit 同一）・二階が有限である。二階の各要素（seed が 1 要素のときの Hessian の成分と、g への二階）は、上の見積りの範囲で f64 の参照と REQ-2 判定で一致する。見積りは、f32 で再現した中間値と参照の差に、各項の相対誤差を `coeff` と置いた一次の評価を足したもので、厳密な証明ではない。f32 の再現は CPU の演算を写したもので、各 Op の内部の実装（`powf`・`exp` 等の丸め）とは数 ulp ずれうる。この差は `coeff` が覆う（`coeff` を安全側に取り、相対は許容の半分を使う）。拒否は保守的で、許容内の入力も拒否する（例: 平行な行・1 成分だけの差分・確信度の高い行で上流係数が大きい場合、行の幅や C が大きく上流係数も大きい場合、大きな p）。対象外: 1 要素でない seed の縮約での相殺（`Σ_i w_i·H_ij` の打ち消し。1 階の各 Op と同じ扱い）、g への二階が `g` を作る上流の Op で増幅される分（§27.3 と同じ）、三階以上、真の値そのものが f32 を超える場合。拒否範囲を狭める（S2 化）かは所有者判断。
- **構造で曲率を保つ修正を採らない理由**: `ε'/m' < 2^-24` の行では f32 の `m'` に ε の情報が残らない。平行に近い行・確信度の高い行・支配的な成分の相殺は、f32 の中間値では表せない大きさの差を求めることになり、構造の組み替えでは解決しない。判定で拒否するのが実装のしていない保証を書かない形だと判断した。
- 非有限の `g` と、入力の `±inf` は拒否する。NaN のレーンは段検査から外して伝播させる（§33.14 論点 3 と同じ）。これらは §40.12 の具体化・明確化であり、個別の承認を上乗せして主張しない。
- ヘルパー（`stage`・`upstream_scale`・`check_g_cotangent` 等）は #3798／#3799 と共有せず、この新モジュールの private 関数として同等のものを置いた（独立にマージできるようにするため）。マージ後の共通化は整理候補。
- 既存テスト `tape.rs` の `binary_margin_losses_support_create_graph` は拒否の見本に `Op::MultiMarginLoss` を使っていたため、`Op::Custom` 基準へ差し替えた（本 PR の変更で見本が受理側に入るため）。ほかに 6 variant を拒否の見本にしている既存テストは無かった（`tests/create_graph*.rs`・`crates/facade/tests/create_graph*.rs` を確認）。追加の単体テスト `class_axis_losses_support_create_graph` は `CtcLoss` が `false` のままであることも固定する。

### 55.3 テスト

- `crates/autodiff/tests/create_graph_loss_class.rs`: `first_order()` と `cg.grad` の 1 階 bit 一致（6 つとも V3）、損失が根でないときの子テープ上の損失値の写し、Hessian と有限差分の REQ-2 突合（6 variant × Mean／Sum。CEWO は label_smoothing・ignore_index・class_weight の各組と class_dim 0／最終軸／rank 3 中間軸、MultiMargin は p=1／2・weight 有無、Triplet は p ∈ {1, 2, 3}・swap 有無。損失が根の場合と根でない場合。h と h/2 の Richardson 外挿）、混合二階（Cosine の x1·x2、Triplet の a·p・a·n・p·n）と p=2 で一部レーンの差分が 0 の行の曲率保持、`jvp_create_graph` の孫テープ、必須ベクトル（拒否と `child` が空・再試行）、区分境界（MultiMargin／MultiLabelMargin の `z == 0` は非活性、Cosine の `cos == margin`・Triplet の hinge 境界は活性、swap の同値タイ）、CEWO の早期 return 2 種が NaN logits でも 0、`±inf` の拒否と NaN の伝播、空テンソル、隣接する `Op::Custom` の fail-closed。相殺の判定の正のプローブ（`cosine_epsilon_absorption_second_order_is_rejected_or_exact`〈Codex P1 の入力そのもの〉・`cewo_confident_row_softmax_curvature_is_rejected_or_exact`・`triplet_dominant_component_curvature_is_rejected_or_exact`・`multilabel_soft_sigma_near_target_g_path_is_rejected_or_exact`）: 上流係数 1〜1e10 を振り、受理なら構造の Hessian が f64 の閉形式の参照と REQ-2 で一致し、拒否なら `child` が空で、受理と拒否の両方が現れること（判定を外すと 1e4 倍で REQ-2 を外れることを確認済み）。f32 の中間値の underflow の正のプローブ `triplet_scaled_component_underflow_is_rejected_or_exact`（Codex の入力そのもの）: 1e12 倍以上は拒否され、受理される係数では positive の第 3 成分の Hessian 対角が閉形式 `(p−1)/N·q^(p−2)·(1 − q^p)` と REQ-2 で一致する（`V_str` の項を外すと 1e12 倍で受理されてしまうことを確認済み）。
- facade: `{cross_entropy_loss_with,multi_margin_loss,multilabel_margin_loss,multilabel_soft_margin_loss,cosine_embedding_loss,triplet_margin_loss}_create_graph_via_facade`、`backward_create_graph` の rustdoc に label smoothing 付き `cross_entropy_loss_with` の HVP の doctest。本族を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い。代わりの正ガードは doctest 実在検査 `backward_create_graph_loss_class_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `loss_class` の 6 ケース（いずれも経路 `H`・`Judge::Strict`・`NoMatMul`。1 階は 6 つともホスト関数）を登録し、`create_graph_loss_class_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 55.4 GPU（未実測）

6 つの 1 階はすべてホスト関数（CUDA／Metal ではホストへ実体化）で、子テープの構造 Op（Softmax・pointwise・Sum）がデバイスで走る。実機の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。`<rocm-node>` は雛形なし。baseline は作らず、置き場は空のまま。

### 55.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。targets の範囲・`y`（±1）・`p`・`eps`・`margin`・class_weight（有限かつ非負）・shape は forward 側の検証を通ったものだけが届き、写しは公開 `Var` メソッド経由なので検証は迂回されない。新しい確保は O(numel) のマスク・f64 一時領域・定数テンソルに限る。本番経路で `unwrap`／`expect` は使わず、内部契約違反は型付きエラーにする。`unsafe` は追加しない。
- スコープ外: `CtcLoss`（恒久 fail-closed）、他の B 区分、`Reduction::None` の追加、f64 テープの create_graph、GPU 実機 parity の実測（#3857・#3859）、測り方の変更（#3739）、公開面の追加、#3798／#3799 との総括判定ヘルパーの共通化。
- 変えていないもの: 1 階の経路（`grad.rs` の VJP 本体）・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文（§26.2 の表の 1 行を除く）・公開 API。
- 本 PR は `Refs #3800 #3731 #3767 #3857 #3859`。

## 56. 実装記録（イシュー #3793・親 #3719 系。create_graph の C 区分・構造変換 `Dropout`・`Interpolate`・`MaxUnpool`）

### 56.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3793`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §35（#3726）で、本節はその実装記録。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「C 区分 24 Op は全 5 族を実装する（§33〜§37 の推奨）」「§33.14〜§37.14 の個別の点も推奨どおり」「GPU parity は §48.11 の方式」とあり、§35.14 の 5 点（3 Op を実装する・Dropout の drop 位置の cgrad は `where_cond` で 0・Interpolate の Area は V3・MaxUnpool の replay は `max_unpool_ops` に `pub(crate)` の入口を新設・GPU parity は §48）も推奨どおり。個別の承認を上乗せして主張しない。

### 56.1 実装したもの

3 Op はどれも入力 x について線形（`y = A·x`）なので、cgrad は `Aᵀ g` で g だけに依存し、x についての二階の項は恒等的に 0 になる（二階は下流の非線形からだけ流れる）。payload の追加は要らない。

| Op | 公開メソッド | 方式 | cgrad |
|---|---|---|---|
| `Dropout` | `dropout`・`dropout2d`・`alpha_dropout`（同じ `Op::Dropout`） | V1 + V2 | 写しは記録済みマスクを固定した `dropout_with_mask`（`Var::dropout` は呼ばない。グローバル RNG を消費しない）。cgrad は `where_cond(mask != 0, g ⊙ mask, 0)` |
| `Interpolate` の `Nearest`・`NearestExact` | `interpolate` | V1 | `zeros[outer, sp_in].scatter_add(index, g)`。index は 1 階と同じ `nearest_src_index_map`／`nearest_exact_src_index_map` |
| `Interpolate` の `Linear`・`Bilinear`・`Trilinear`・`Bicubic`（K = 2／4／8／16） | 同上 | V1 | `g` を K 個に複製して `weight` を f32 で掛け、`scatter_add`（並びと IEEE 演算は 1 階の `interpolate_fixed_tap_scatter_vjp` と同じ） |
| `Interpolate` の `Area` | 同上 | V3 | 値は 1 階の `interpolate_area_vjp`、構造は窓構造（`pool` の `window_scatter_structure`）を空間 N 次元へ一般化したもの |
| `MaxUnpool` | `max_unpool1d/2d/3d` | V1 + V2 | 1 階と同じ `Scatter(Overwrite)` の d_src（`gather`＋last-writer マスク）。写しは `max_unpool_ops::replay_max_unpool` |

- 実装は `crates/autodiff/src/create_graph/structural.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`（外側にワイルドカードは足していない）。`Interpolate` は payload で判定し、既知 7 mode だけ `true`（`#[non_exhaustive]` の未知 mode は `false`。内側の match にも `_ =>` の拒否を置いた）。
- 変えたファイル: `grad.rs` は `interpolate_area_vjp` の可視性を `pub(crate)` にしただけ。`create_graph/pool.rs` は `window_scatter_structure`／`check_structure_contract`／`WindowPlan` を `pub(super)` にし、`plan_adaptive_nd` を足した。`max_unpool_ops.rs` は共通本体の後半を `scatter_and_push` に切り出し（公開入口の挙動・エラー variant は不変）、`replay_max_unpool` を足した。
- 子テープへ積む Op は `Reshape`・`Contiguous`・`BroadcastTo`・`Mul`・`Where`・`Gather`・`Scatter(Add)` と、写しの `Dropout`・`Interpolate`・`MaxUnpool`。すべて `supports_create_graph() == true`（閉包性。§21.1(4)）。
- 入口の検査は cgrad 構築の冒頭で行う（Interpolate の `outer == 0`・桁あふれ・`sp_in > i32::MAX`・空間軸数とモードの不一致、MaxUnpool の shape 整合と index の範囲）。構築中の失敗は既存のロールバックで `child` が空へ戻り、同じ `child` で再試行できる。

### 56.2 設計（§35）からの差・明確化

- **Dropout の drop 位置の符号付きゼロ**: g が負の有限値のとき、1 階は `g·0 = −0.0`、`where_cond` は `+0.0` を返すので、ビット表現だけが違う（値は `==` で等しい）。g が非有限のときは、1 階が `inf·0 = NaN`、cgrad は 0（§35.10 の想定どおり）。keep 位置は 1 階と同じ IEEE 乗算 1 回で bit 一致する。テストは drop 位置を `==`（±0 を同一視）、keep 位置を `to_bits` で比べる。
- **固定タップの bit 一致の実測**: CPU（naive）で、`Linear`・`Bilinear`・`Trilinear`・`Bicubic`（`align_corners` の両方）・`Nearest`・`NearestExact` の `cg.grad` は 1 階と bit 一致した。V3（`push_v3`）への切り替えは不要だった。
- **Area の一般化の採用案**: 案 a（疑似 shape `[outer, 1, sp_in…]` で既存の `window_scatter_structure`／`check_structure_contract` を再利用し、`plan_adaptive_nd` を新設）。`plan_adaptive_nd` の 2 次元の結果が `plan_adaptive2d` と窓・divisor・並びで一致することを単体テストで固定した。`check_structure_contract` の拒否メッセージの「平均プーリング」は「窓集約（平均プーリング／Area 補間）」へ汎用化した（エラー variant は不変）。窓要素の総数が 2^31 を超える入力は確保前に拒否する。
- **Area 5→3 の実測**: 打ち消し合う上流 `[1e8, −1e8, 1]` は `check_structure_contract` を**通る**（CPU naive）。1 階と REQ-2 で一致した。上流が `inf` のとき（集約前の中間和が f32 範囲を超える）は構造を積んだあとに型付き `Err(Backward)` で拒否され、`child` は空に戻り、同じ `child` で通常の入力を再試行できる。
- **MaxUnpool の Route**: forward は `scatter`（Overwrite）で、CUDA（`backend-cuda/src/ops.rs` の `scatter`）・Metal（`backend-metal/src/ops.rs` の `scatter`）とも GPU 側で処理する（rank 上限 `GS_MAX_RANK` 以内。平坦化した rank 2 なので範囲内）。登録表では `Route::K`。`interpolate` の forward は CUDA で `Nearest`・`Bilinear` だけがカーネルで、ほかの mode は `Unsupported` でホストへ落ちるため、`Bicubic`・`Area` は `Route::H`。
- 隣接する fail-closed Op の見本は恒久対象外の `Op::Custom`（§32 の前例）。#3794・#3797 のように並行して `true` になりうる Op は見本にしなかった。
- 重複 index の MaxUnpool は 1 階どおり last-writer（PyTorch に寄せない。新しい論点にはしていない）。

### 56.3 テスト

- `crates/autodiff/tests/create_graph_structural.rs`: `first_order()` の bit 一致と `cg.grad` の一致（Interpolate 全 7 mode × アップ・ダウン・恒等・rank 3〜5、MaxUnpool、Dropout 3 種）、Hessian と有限差分の REQ-2 突合（補間・Dropout は線形なので h = 1.0、MaxUnpool は argmax が入れ替わらない h = 0.05）、素の `sum(op(x))` の Hessian が 0、`jvp_create_graph` の孫テープ再生が `op(tangent)` と一致、`dropout` の写しがグローバル RNG を消費しないこと（`backward_create_graph`・`jvp_create_graph` の前後で次の乱数が同じ。`dropout2d`・`alpha_dropout`・`p = 1.0` を含む）、必須ベクトル（`g = ±3e38`・非有限の上流・重複 index と NaN・inf の入力・空 batch・Area の不均一な窓）、拒否後の `child` 空と再試行、`Op::Custom` の fail-closed。
- 単体: `tape.rs` の `structural_family_supports_create_graph`、`pool.rs` の `plan_adaptive_nd_matches_adaptive2d`、`structural.rs` の入口検査。
- 反転した既存テスト 4 件（§35.4）: `tape.rs` の `pooling_family_supports_create_graph`（`MaxUnpool` を `true` へ）・`max_unpool_op_meta_properties`、`create_graph_pool.rs` の `create_graph_still_rejects_max_unpool_after_pooling`（`create_graph_accepts_max_unpool_after_pooling` へ）、`max_unpool_parity.rs` の `records_exactly_one_node_and_rejects_create_graph`（`..._accepts_create_graph` へ）。
- facade: `{dropout,interpolate,max_unpool2d}_create_graph_via_facade`・`interpolate_nearest_hessian_diagonal_is_twice_copy_count`、`backward_create_graph` の rustdoc に `Nearest` のアップサンプルの Hessian の doctest。本族の create_graph を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い（層／FunctionalBuilder の公開の保留ガード `DropoutEmbeddingBagHoldDoctestGuard`・`ConvTranspose3dMaxUnpoolHoldDoctestGuard` は無関係なので変えていない）。代わりの正ガードは doctest 実在検査 `backward_create_graph_structural_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `structural` の 6 ケース（`interpolate` の nearest・bilinear が `K`、bicubic・area が `H`、max_unpool が `K`、dropout が `K`。いずれも `Judge::Strict`・`NoMatMul`）を登録し、`create_graph_structural_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。Dropout のマスクはホスト RNG なので `manual_seed` で固定し、並行実行を `Mutex` で直列化する。

### 56.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP に触れていない）。`cg.grad` は REQ-2 で一致し、CPU では Dropout の drop 位置（±0）を除き bit 一致する。tolerance・baseline・ガードレール閾値は変えない。新しい baseline は作らない。
- Area の保証は、構造判定（`check_structure_contract`）を通った入力で、上流の各要素の絶対値が 1 以下のときに限る（§30.3 と同じ書き方。値は 1 階の f64 アキュムレータのホスト関数を `push_v3` で登録し、構造は窓の divisor ごとの索引合成）。三階以上、真値が f32 を超える場合は対象外。
- GPU では `Mul`・scatter を backend のカーネルで評価するので、契約は REQ-2 とし、bit 一致は主張しない。

### 56.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。
- スコープ外: GPU 実機 parity の実測（Phase 10）と測り方の変更（#3739・§48）、1 階の Dropout の非有限 upstream の意味論の変更、MaxUnpool の重複 index を PyTorch に寄せること、`InterpolateMode` の新しい variant、f64 テープの create_graph、facade の公開名の追加、他の C 区分・B 区分の Op。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 本 PR は `Refs #3793 #3726 #3767 #3719 #3856 #3858`。

## 57. 実装記録（イシュー #3794・親 #3727。create_graph の C 区分・正規化・再パラメータ `LocalResponseNorm`・`WeightNorm`・`SpectralNorm`）

### 57.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3794`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §36（#3727）で、本節はその実装記録。§36 本文は書き換えていない。§36.7 のチェック欄（`compat-api-scope.md` への適用記録）は本 PR で追記したので済みとして扱う。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「設計記録の推奨どおり、すべての論点を承認」「C 区分は全 5 族を実装」「SpectralNorm の power iteration は定数扱い」「非有限は NaN を伝播し `±inf` は拒否」「外れる入力は型付きで拒否」とある。§36.14 の論点 1〜8 はこの包括承認の範囲として扱い、個別の承認を上乗せして主張しない。

### 57.1 実装したもの

| Op | 公開メソッド | 方式 | cgrad |
|---|---|---|---|
| `LocalResponseNorm` | `local_response_norm` | V3 + S1 | 値は `local_response_norm_vjp_host`。構造は `[N, C, inner]` に畳み、`(n, inner)` 列ごとの 2 のべき乗 `s = pow2ceil(max(max\|x\|, √(\|k\|·size/\|α\|)))` で `x_s = x/s`、`d_s = k/s² + (α/size)·Σ_W x_s²`、`dx = s^{-2β}·[g·d_s^{-β} − (2αβ/size)·x_s·Σ_{W'} g·x_s·d_s^{-β-1}]`。窓和は `Pad`（値 0）＋ずらした `Narrow` の `Add`（前方窓 `W`＝`[c−⌊size/2⌋, c+⌊(size−1)/2⌋]` と反転窓 `W'`＝`[m−⌊(size−1)/2⌋, m+⌊size/2⌋]` を別々に作り、ずらしは `[−(C−1), C−1]` に打ち切る）。`s^{-2β}` は ±2^100 以下のチャンクに分けて順に `Mul`。`α = 0` は `dx = g·k^{-β}` の別分岐 |
| `WeightNorm` | `weight_norm` | V3 + S1 | 値は `weight_norm_vjp_host` の `(dv, dg)`。`dim` 軸を先頭へ寄せた `[groups, rest]` で、グループごとの 2 のべき乗 `s` から `v_s = v/s`、`n_s = ‖v_s‖`、`v̂ = v_s/n_s`、`dg = Σ(g_up⊙v̂)`、`dv = (g/n_s/s)·(g_up − dg·v̂)`。`g` は子テープ上の写しのまま使い（v と g の混合二階項を保つ）、`dv`・`dg` を `v`・`g` の両方へ蓄積する |
| `SpectralNorm` | `spectral_norm` | V3 + S1 | 値は `spectral_norm_vjp_host`。`u`・`v` は forward 時点のスナップショットで定数扱い。ホスト定数 `P[i,j] = u_i·v_j`（`W` と同じ並び）と `s = pow2ceil(max\|W\|)` から `W_s = W/s`、`σ_s = Σ(W_s⊙P)`、`Ŵ = W_s/σ_s`、`dW = (g_up − Σ(g_up⊙Ŵ)·P)/(σ_s·s)`。`σ` の符号は問わない（0 と非有限だけ拒否） |

- 実装は `crates/autodiff/src/create_graph/norm_reparam.rs`。`replay_op`・`build_cgrads`・`validate_ancestors` の結線は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`（ワイルドカードは足していない）。`grad.rs` の可視性変更は不要だった（3 つのホスト関数は `tensor-core` で既に `pub`）。`tensor-core` は変更していない。
- `SpectralNorm` の再生は新設の `weight_reparam_ops::spectral_norm_from_snapshot(weight, u, v, dim)`（`pub(crate)`）で行う。layout・`u`／`v` の長さを検査してから実体化し、`spectral_norm_forward`（`Unsupported` ならホスト）→戻り shape 検証→同じスナップショットで `Op::SpectralNorm` を `push_eager` するだけで、power iteration は回さず `SpectralNormState` も受け取らない。テスト `spectral_norm_create_graph_does_not_advance_power_iteration_state` が training／eval の両方で `backward_create_graph`・`hvp` の前後の `u`／`v` が bit 単位で不変なことを固定する。
- `g.mul(0/1 定数)` は使わず、区分は `where_cond`／定数で選ぶ（`inf·0 = NaN` を作らない）。要素数 0 の入力は 1 階に揃え、ゼロ定数を返す。

### 57.2 設計（§36）からの差・明確化

- **総括判定の第 2 軸（相殺・f32 の underflow／overflow）の具体形**: §36.12 の「f64 の参照 `V`・各項の絶対値和 `M`・f32 で再現した `V_str`」を、`loss_class.rs`（§55.2）と同じ形で二階の各要素に掛ける。構造を積む前に、seed が 1 要素（値 1）のときの二階の各要素を 2 通りに計算する（`norm_reparam.rs` の `lrn_col_judge`・`wn_group_judge`・`sn_judge`。判定は `entry_check`）。`V`・`M` は構造の演算列を f64 の厳密な定数で評価した参照値と各項の絶対値の和（和・差は足し、積は掛け、商・平方根・累乗の分母・底には値を使い、その相殺は増幅率 `κ = M/|V|` として掛ける）。`V_str` は構造が子テープで実際に行う f32 の演算列を同じ順で再現した値で、forward の中間値、`eval/scalar.rs` の VJP 係数（Div は `1/b`・`-(a/b)/b`、Sqrt は `0.5/y`、PowScalar は `e·x^(e−1)` で `e == 0` は 0）、`grad.rs` の `cot·係数` の積、LRN のチャンクの `Mul` を逆順にたどる cotangent（スケール復元）を含む。誤差の見積り `|V_str − V| + coeff·M` が絶対 1e-5 未満か `(1e-3/2)·|V|` 以内でない要素が 1 つでもあれば型付き `Err(Backward)` で拒否する。`coeff = (len + depth + amp)·u`（`u = 2^-24`）は、二階の 1 項が通る丸めの回数を一次で数えたもので、`loss_class.rs` の `(2L + 4)·2^-23` と同じ水準である。`len` は縮約の長さと、和から作った値が同じ項に何度も現れる分の合計（LRN は `2·(nt_f + nt_r)`、WeightNorm は `n_s` が最大 5 回現れるので `5·rest`、SpectralNorm は `σ_s` が最大 4 回現れるので `6·N`）、`depth` は残りの段数（24、LRN はチャンク数の 2 倍を足す）、`amp` は累乗が底 `d` の丸めを増幅する分（LRN だけ `(2|β| + 4)·(nt_f + 4)`。Triplet の扱い〈§55.2〉と同じく係数側に足す）。f32 の forward 値・VJP 係数に `±inf` が 1 つでもあれば拒否する（逆伝播は全要素に `cot·係数` を作るので `0·inf = NaN`）。NaN の扱いは下の「NaN の到達範囲」による。計算量の上限: 走査量（f32 の再現 1 系統が回す内側ループの反復回数。f64 の参照〈`Rf`〉も同じ回数を回す）が `2^27` を超える入力は、判定へ入る前に計算量の fail-closed として拒否する（`lrn_judge_cost`・`wn_judge_cost`・`sn_judge_cost`）。LRN は列（`ncols` 本・長さ `C`）ごとに、forward の窓和 `C·(nf + nr)`（窓和の再現は範囲外も 0 として回るので `nf = bf + ff + 1`・`nr = br + fr + 1` は打ち切らない。最大 `2C − 1`）と長さ `C` の走査 `33 + 2·nchunks` 回、seed（`C` 個）ごとに `3·sx + 2·wr + wr·wf`（作業領域の初期化・`x` への戻し・判定、反転窓の走査と判定、反転窓の各位置から前方窓への蓄積〈二重走査〉）を数える。seed 側の `wf`・`wr`・`sx` は前方窓・反転窓・`x` への要素の幅で、どれも `C` に打ち切る。WeightNorm はグループごとに forward `18·rest` と seed（`rest + 1` 個）ごとに `7·rest + 1`、SpectralNorm は forward `23·N` と seed（`N` 個）ごとに `4·N`。当初は二階の出力要素数（LRN は `numel·帯幅`、WeightNorm は `groups·(rest+1)·(2·rest+1)`、SpectralNorm は `2·N²`）だけを数えており、LRN の二重走査 `wr·wf` が漏れていた（Codex P2: `shape = [1, 4096, 1]`・`size = 8191`・全ゼロ・`α = 0.5`・`β = 1`・`k = 1e10`・損失は出力の和で、旧い数え方では約 5033 万で上限内なのに、判定は合計約 1374 億回の内側加算になり `backward_create_graph` が長時間止まる）。窓への蓄積を累積和で速くすると構造の f32 の加算順を写せなくなるため、数え方を直す方を採った（上限の値は変えない。数え方が厳しくなった分、拒否は広がる）。構造を積んだ後の 1 階の値の照合（`shadow_check`。`|構造 − ホスト| + coeff·m`）も残す。tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）は `tensor-core::tolerance` から読み、値は変えない。 WeightNorm の幅の小さいグループの判定は §78 で丸めの一次伝播へ置き換えた（拒否範囲の変化は §78 を参照）。
- **第 2 軸を二階の要素へ寄せた経緯（PR #3950 のレビュー）**: 当初は構造の forward 値（1 階）による代理検査だけで、Codex の指摘が続いた（LRN の PowScalar 係数の f32 overflow、Div 係数の overflow〈`0·inf`〉と中間商 `g/n_s` の underflow、up = 0 で見えない `1 − v̂²`・LRN 対角・`I − ŴP`・σ_s の相殺、LRN のスケール復元の cotangent の underflow〈`x = 2^-80`・`α = 1e36`・`β = −1`・`k = 0`・size 1 で `2^-60·2^-100 = 2^-160` が f32 で 0、解析値 `6αx ≈ 4.96e12`〉）。経路ごとの個別検査（`div_partials_check`・`coef_cancel_check`・`1 − v̂²` の検査・σ_s の相対誤差の検査・PowScalar 係数の検査）を足すのをやめ、上の 1 つの判定へ置き換えた。指摘の入力はすべて回帰テストで拒否され、判定を外すとそれらが受理されてしまうことを確かめた。スケール復元の cotangent `s^{-2β}` は真の偏微分そのものなので、スケールの置き方を変えても f32 で表せない列は表せない。このため構造の組み替えではなく、判定で拒否する。
- **検出範囲（契約）**: LRN は列ごとに `x`・`up` への全要素（帯の内側）と `α = 0` の縮退分岐の `up` への対角。WeightNorm はグループごとに `dv` の各 seed と `dg` の seed からの `v`・`up`・`g` への全要素。SpectralNorm は `dW` の各 seed からの `W`・`up` への全要素。f32 の中間値として再現するもの: forward のスケール `x/s`・2 乗・窓和・`ρ` 倍と `kk` の加算・`d^{-β}`・`d^{-β-1}`・`up·x_s·b`・`Σv_s²`・`√`・`v̂`・`Σup⊙v̂`・`g/n_s`・`/s`・`σ_s`・`Ŵ`・`Σup⊙Ŵ`・`t`。逆伝播の VJP 係数・cotangent の積・チャンクの逆順の積も再現する。構造が f32 の値から決める離散量（符号・マスク・分岐）は無い。スケール指数・窓・グループ分け・PowScalar の `e == 0` の扱いはホストの V2 定数か構造の f32 定数で決まり、`V_str` もそれを共有して正しい。`up` が追跡されない場合も `up` への要素を判定に含める（保守的）。NaN を含む列・グループ（WeightNorm は `g` が NaN のグループも）は判定から外し、NaN を伝播させる。f32 の再現は CPU の逐次の演算順で行う。和の順序の違いは `coeff` の長さの項が覆う。
- 判定の前提（`V_str` が子テープの実際の二階を写すこと）は単体テスト `{lrn,weight_norm,spectral_norm}_emulation_reproduces_child_tape_second_order` で固定する。これらは子テープの `backward` で求めた Hessian の行（`x`／`v`／`W` に加え `up` と WeightNorm の `g` への要素。`up` は損失の重みを追跡して読む）が、f32 の再現値から `coeff·M` 以内にあることを確かめる（LRN は size 1〜5・β ∈ {0.75, 2, −1}、WeightNorm は `dv` と `dg` の両方の seed）。
- **第 1 軸（overflow）**: `check_l2` 等と同型に、構造の forward の各段と二階の逆伝播（seed の各要素の絶対値 ≤ 1）の「cotangent × 微分係数」の上界を f64 で押さえ、非有限か `STAGE_BOUND_GUARD`（2^125）以上の段があれば子テープへ書く前に型付き `Err(Backward)` で拒否する。上界は保守的で、`1/s`・`1/(n_s·s)`・`1/σ_s` の増幅と、LRN の `d_s^{-β-2}` を含む。非有限の上流 `g` も拒否する。
- 入口検査（`validate_norm_reparam`）: 入力（WeightNorm は `v`・`g`、SpectralNorm は重み）に `±inf` があれば拒否し、NaN は伝播させる。LRN は窓内の `D = k + (α/size)·Σx²` が 0 以下か非有限、WeightNorm は全要素 0 のグループ、SpectralNorm は `σ = 0` か非有限を拒否する（入口検査で外すのは、NaN の `D`〈窓が NaN を含むチャネル〉・NaN を含む `v` のグループ・NaN を含む重みだけ。どれも NaN が実際に届く単位で、二階の判定は下の「NaN の到達範囲」のとおり別に掛ける）。LRN は構造段で `d_s` が 0 以下または f32 の非正規数になる入力（`k` が小さく `s` が大きい列）も拒否する。
- **NaN の到達範囲（Codex P1・PR #3950。解決済みスレッドの「WeightNorm の g が NaN のグループを判定から外す」扱いを置き換える）**: NaN は伝播させる（#3767 の承認）が、NaN の届かない有限の要素は検査なしで通さない。NaN の到達範囲は手で追跡せず、構造の演算そのもので決める。総括判定（第 2 軸）は f32 の再現と f64 の参照（`Rf`）の両方に NaN を伝播させ、外すのは**両方が NaN で、参照の NaN が入力の NaN の届いたものである要素だけ**とする（`entry_check`）。参照 `Rf` は入力の NaN への依存（taint）を持ち、NaN の定数（入力の NaN を載せた値）で立ち、演算で被演算子から伝わる（定数を返す `pow_grad` の `e == 0` は f32 と同じく伝えない）。taint の無い NaN（f64 の `0/0`・`0·inf` 等、演算で生まれた NaN）・片側だけ NaN・どちらかが `±inf` の要素は拒否する。forward の再現は `±inf` だけを拒否し（`no_inf`）、さらに forward の値・VJP 係数で f32 と参照の NaN の位置が一致することを確かめる（`same_nan`。負の底の `powf`・`0/0` のような、入力に無い f32 だけの NaN と、参照の taint の無い NaN は、逆伝播の `0·NaN` で依存しない二階の要素まで NaN にするので拒否する）。**ホストの 1 階（V3 で `cg.grad` に載る値）**: 3 Op の全分岐（LRN の `α = 0` を含む）で、構造を積む前に非有限を検査する（`host_nonfinite_check`）。非有限の要素は、NaN で、かつ入力の NaN が届く位置にあるものだけを伝播として通し、それ以外（有限の入力から演算で生まれた非有限。例: ホスト VJP の f32 の積 `up·x` が inf になり `0·inf = NaN`）は型付き `Err(Backward)` で拒否する（Codex P1。以前の `α = 0` の分岐は構造だけを検査し、ホストの非有限を見ずに受理していた）。到達範囲はホスト VJP の依存範囲で、LRN は軸 1 の窓 2 段の和 `[m − (size−1), m + (size−1)]` に NaN がある要素（forward 窓の分け方によらない上界）、WeightNorm は `dv` がグループの `v` か `g` の NaN、`dg` がグループの `v` の NaN、SpectralNorm は `W` かスナップショット `u`・`v` の NaN で全要素（`u`・`v` の NaN は `σ_s` の検査で拒否する）。構造を積んだ後の 1 階の照合（`shadow_check`／`struct_check`。`α = 0` の分岐にも入れた）が外すのはホストの 1 階が NaN の要素だけで、`m` だけが NaN の要素は拒否する。判定から外す列・グループの `m` は NaN にし、ホストが有限なら照合で拒否する側へ倒す。Op ごとの扱い: LRN は NaN を含む列を機械的に列ごとには外さない（以前は列全体の段検査・総括判定・`m` を外していた。外すのは、下の依存の走査で 1 階・二階の全要素が入力の NaN で NaN と確かめた列だけ）。スケール指数の最大値は、有限の出力（1 階と二階の要素のうち、入力の NaN で NaN にならない要素）が依存する入力 `x` だけから取る（下の依存の走査。NaN の要素と、NaN の経路にしか入らない値は外す。以前は列の全有限値から取っており、`x = [1e30, NaN, 1, 1, 1]`・`size = 3`・`α = 0.5`・`β = −1` で NaN の窓にしか入らない `1e30` が `s = 2^100` を決め、有限のチャネルを `s^{-2β}` の段で拒否していた）。f32 の再現の `±inf` の検査は `sq = x_s²` を対象から外す（`sq` の値は逆伝播で係数として使われず、消費先の `d` を検査する。NaN の窓にしか入らない要素の `sq` の inf は NaN に吸収される。`x_s` 自体の inf は保守的に拒否のまま）。`d_s` の検査は NaN でない `d_s` に掛け、段の上界は有限のチャネルの上界になる。**外す単位は二階の出力要素で決める（Codex P1。PR #3950 の 2f58587f7 への指摘）**: 全 forward 窓が NaN の列でも、二階が全要素 NaN とは限らない。偶数 `size` では反転窓が forward 窓とずれ、`β ∈ {0, −1, −2}` では冪の指数が 0 になる段（`a = d^{-β}`・`b = d^{-β-1}` の `d^0 = 1`、`pow_grad` の定数）で NaN が消えるため、子テープに入力の NaN に依存しない二階の経路が残りうる（例: `x = [NaN, 1e30]`・`size = 2`・`α = 0.5`・`β = −1`・`k = 1`・損失は出力の和。以前は全窓 NaN の列として外して受理し、子テープの有限の経路で `1e30` の 2 乗の overflow と 0 との積から NaN が生まれていた）。そこで NaN を含む列は、構造の forward と seed ごとの二階の逆伝播を依存の型 `Dm`（値の代わりに「入力の NaN で NaN になるか」と「依存する入力 `x` の最大絶対値」を運ぶ）で再現し（`lrn_col_scan`）、1 階と全 seed の二階の各要素（帯の内側。帯の外は子テープで 0 か `0·NaN` の NaN）を調べて次の 3 通りに分ける。(1) 全要素が入力の NaN で NaN になる列は、スケールの段検査（`s^{-2β}`）を含むすべての段検査と判定より前に外して受理する（Codex P2 の入力 `x = [NaN, 1e30]`・`size = 3`・`β = −1` はここ。以前は段検査の後に判定しており、有限値の最大から `s = 2^100` を選び、守る有限の要素が無いのに `2^200` の段で拒否していた。外す列はスケール指数を 0 にして、チャンク数・係数・構造の定数へ影響させず、`m` は NaN にする）。(2) 有限の出力が残るのに有限の `d_s` が 1 つも無い列（冪の指数 0 で NaN が消える経路だけが残る列）は、段の上界を定められないので fail-closed で `Err(Backward)` にする（上の `size = 2` の入力はここ）。(3) それ以外の列は外さず全要素を判定し、スケールは有限の出力が依存する `x` の最大値と floor から取る。依存の規則は構造の f32 の演算と同じにする: 四則・`√` は被演算子のどれかが NaN なら NaN（`0·NaN = NaN` なので定数 0 も特別扱いしない）、NaN を消すのは冪だけで、`powe` の指数 0（Rust の `powf` で `NaN^0 = 1`）と `pow_grad` の指数 0（定数 0）・指数 1（`e·x^0 = e`）の定数になる場合（条件は f32 と同じく `e as f32` で判定する）。この依存の再現が子テープの NaN の位置と一致することは単体テストで固定する（下）。WeightNorm は g が NaN のグループも総括判定に掛ける（`dg` への seed の `v`・`up` への要素と、`dv` への seed の `g` への要素は g に依存せず有限）。`v` に NaN があるグループは `n_s` を通って 1 階・二階が全要素 NaN になる見込み（グループは互いに独立）だが、外す前に同じ依存の型 `Dm` で構造の forward と全 seed の二階（`dv`・`dg` と `v`・`up`・`g` への要素）を再現して全要素 NaN を確かめ（`wn_group_all_nan`）、確かめたグループだけを段検査より前に外す。有限の要素が残るグループは fail-closed で拒否する。SpectralNorm は `W` に NaN が 1 つでもあると `σ_s = ΣW_s⊙P` を通ってテンソル全体が NaN になる見込み（`P` の成分が 0 でも `NaN·0 = NaN`）で、同じく `Dm` で全要素 NaN を確かめた（`sn_all_nan`）ときだけテンソル単位で外し、有限の要素が残れば拒否する。いまの構造には冪が無いので WN・SN の拒否の分岐には入らない（構造の演算が変わって NaN の消える経路ができた場合の fail-closed）。上流 `up` の非有限は 3 Op とも拒否する（`check_finite`。`up` の NaN の起源は Op の外にあり、入力由来か演算で生まれたものかを Op の中で区別できないため、意図的に fail-closed のまま据え置く）。計算量の上限の走査量は、依存の走査も判定と同じ規模で数える。LRN は NaN を含む列を走査と判定の 2 回分（外す列は走査の 1 回分）、WeightNorm は全グループ分、SpectralNorm はテンソル 1 回分を数え、走査の前に検査する。契約: 1 階・二階のうち、入力の NaN が届く要素（構造の演算の `0·NaN` を含む）は NaN になりうる。それ以外の要素は、判定を通った入力で有限であり、二階は REQ-2 の見積り内で参照と一致する。演算で生まれた NaN・inf は 1 階・二階とも受理しない。除外が守る範囲は `Dm` の規則（上の冪の扱いを含む）での依存であり、CPU の `powf` の `NaN^0 = 1` を前提とする。LRN の再現は seed ごとに帯の内側だけを計算するので、帯の外で子テープが `0·NaN` により NaN になる要素は再現では 0（判定に掛けない）、帯の内側で子テープが NaN でも再現が有限な要素は検査する側（厳しい側）に倒れる。再現が NaN の要素は子テープも NaN であること、子テープが有限な要素は再現と一致することを単体テストで固定する。
- 拒否は `AutodiffError::Backward`。新しいエラー variant は足していない。`backward_create_graph` のロールバックで `child` は空へ戻り、同じ `child` で安全な入力を再試行できる。
- **相殺の拒否が起きる典型**: 上流 `g` が `v̂`（WeightNorm）や `P`（SpectralNorm）に平行になると `g_up − dg·v̂` が丸めの桁で相殺する。例えば `loss = Σ w²` は `g` のみで決まり、WeightNorm の上流は `w` に平行になるため拒否される（テストでは `tanh` を挟んだ損失を使う）。保守的な拒否で、許容内の入力も拒否しうる。
- 既存テストの差し替え（§36.4 に載っていた分に加え、**§36.4 に未掲載の 2 本**）: `tape.rs` のメタ性質テスト `lrn_weight_norm_spectral_norm_op_meta_properties`（`supports_create_graph()` を true へ）、`tests/create_graph.rs` の `batch_norm_neighbor_local_response_norm_stays_rejected`→`batch_norm_neighbor_custom_op_stays_rejected`、`tests/create_graph_norm.rs` の `neighbouring_unsupported_norm_op_stays_fail_closed`（いずれも拒否の見本を `Op::Custom` へ）。未掲載の `tests/lrn_parity.rs`・`tests/weight_reparam_parity.rs` の `create_graph_is_a_typed_error_not_a_panic` は `.is_err()` を期待していたため、承認された拒否入力（`k=0` の全ゼロ窓・ゼロノルムのグループ・`σ=0`）で `Err(Backward)` と `child.is_empty()` を確かめ、安全な入力では `Ok` になる確認を足した。ほかに 3 Op を拒否の見本にしている既存テストは無い（`crates/*/tests`・`crates/*/src` を確認）。
- ヘルパー（`stage`・`struct_check`・`rounding_coeff` 等）は他の族と共有せず、この新モジュールの private 関数として同等のものを置いた（独立にマージできるようにするため）。マージ後の共通化は整理候補。
- **保証範囲（§27.3 の書き方に揃える）**: 保証は総括判定（第 1・第 2 の軸）を通った入力に限る。通った入力では、入力の NaN が届かない要素について、1 階・`cg.grad`（1 階と bit 同一）・二階（seed の各要素の絶対値 ≤ 1）・孫テープ再生が有限である（入力の NaN が届く要素は NaN を伝播する。上の「NaN の到達範囲」）。二階の各要素（seed が 1 要素のときの Hessian の成分。`up`・`g` への要素を含む）は、第 2 軸の見積りの範囲で f64 の参照と REQ-2 で一致する。見積りは、f32 で再現した値と参照の差に、各項の相対誤差を `coeff` と置いた一次の評価を足したもので、厳密な証明ではない。f32 の再現は CPU の演算を写したもので、`powf` 等の内部の丸めとは数 ulp ずれうる。この差は `coeff` が覆う（`coeff` を安全側に取り、相対は許容の半分を使う）。拒否は保守的で、許容内の入力も拒否する。例: 相殺の大きい Hessian 成分で上流係数も大きい場合、縮約が長い場合（WeightNorm の大きなグループ、SpectralNorm の大きな重み）、走査量が上限を超える場合。本 PR で足したテストのうち 2 件は、入力を判定を通る大きさへ下げた。facade の `weight_norm_create_graph_via_facade` は当初の `g = [1.5, 0.9]` だと group 0 の Hessian 対角（項の大きさ約 7.5、値約 0.01）が拒否されるため `g = [0.8, 0.5]` に、`create_graph_gpu_parity.rs` の `norm_reparam_weight_norm` は group 1 の Hessian 対角（項の大きさ約 5.5、値約 0.029）が拒否されるため `g²` を使う形にした（GPU は未実測のまま。baseline は作らない）。対象外: 1 要素でない seed の縮約での相殺（`Σ_j w_j·H_ji` の打ち消し）、絶対値 1 を超える seed、`g` を作る上流の Op の逆伝播、三階以上、真の値そのものが f32 を超える場合、CPU 以外の演算順と非正規数の扱い（GPU は未実測）。拒否範囲を狭める（S2 化）かは所有者判断。

### 57.3 テスト

- `crates/autodiff/tests/create_graph_norm_reparam.rs`: Hessian と 5 点中央差分の REQ-2 突合（LRN は `size` 1〜5・`C` 3／4〈`size > C` を含む〉・β ∈ {0.5, 0.75, 1, 2}・k ∈ {1, 2}・`α = 0` の縮退分岐、WeightNorm は `dim` None／0／1／2 で v と g の混合項を含む、SpectralNorm は `dim` と rank 2〜4）、`first_order()` の bit 同一と `cg.grad` の bit 一致（V3）、power iteration の状態不変（training／eval・`backward_create_graph`・`hvp`）、拒否と `child` が空・再試行、隣接する `Op::Custom` の fail-closed、必須ベクトル（`x=1e20`・偶数 `size` の非対称窓・小スケール・`g=3e38`・`v=1e20` など）が 1 階・`cg.grad`・二階・孫テープ再生で有限かつ一致するか、拒否されて `child` が空になること、掃引（Op × パラメータ × 入力スケール 1e-30〜3e38 × 上流の大きさ）で「受理なら全段が有限かつ一致、拒否なら `Err(Backward)` で `child` が空」を確かめ、受理と拒否の両方が現れること。単体テスト（`norm_reparam.rs`・`weight_reparam_ops.rs`）はチャンク分割・`struct_check`・`entry_check` と `Rf` の規則・走査量の上限・添字写像・スナップショット再生の孤児ノード無しと、f32 の再現が子テープの二階を写すこと（`{lrn,weight_norm,spectral_norm}_emulation_reproduces_child_tape_second_order`）、Codex の入力でスケール復元の cotangent が f32 で 0 になり判定が拒否すること（`lrn_emulation_sees_scale_restoration_cotangent_underflow`）、走査量が LRN の二重走査を数え Codex P2 の入力（`C = 4096`・`size = 8191`）が上限を超えること（`judge_cost_counts_inner_loops`）、NaN を含む列・g が NaN のグループ・v が NaN のグループで、再現が NaN の要素は子テープも NaN、子テープが有限な要素は再現と一致すること（`lrn_emulation_nan_reach_matches_child_tape`・`weight_norm_emulation_nan_reach_matches_child_tape`）を固定する。統合テスト `lrn_judge_budget_counts_window_double_scan` は同じ入力が走査量の上限で短時間（CPU の debug ビルドで約 0.3 秒。旧い数え方へ戻すと 60 秒以内に終わらない）に `Err(Backward)` で拒否され `child` が空になることを確かめる。レビュー指摘の回帰（すべて総括判定の第 2 軸の 1 つの判定で拒否され、判定を外すと受理されてしまうことを確かめた）: `lrn_pow_scalar_coefficient_f32_overflow_is_rejected_child_empty`・`weight_norm_div_partial_underflow_is_rejected`・`weight_norm_div_partial_overflow_is_rejected`・`spectral_norm_div_partial_overflow_is_rejected`・`weight_norm_zero_upstream_with_cancelling_vhat_is_rejected`・`lrn_zero_upstream_with_cancelling_diagonal_is_rejected`・`spectral_norm_zero_upstream_with_cancelling_sigma_is_rejected`・`spectral_norm_zero_upstream_with_cancelling_coefficient_matrix_is_rejected`・`lrn_scale_restoration_cotangent_underflow_is_rejected_or_exact`（スケール復元の cotangent の underflow。α ∈ {1, 1e20, 1e30, 1e36} を振り、受理なら二階が解析値 `6αx` と REQ-2 で一致し、拒否なら `child` が空。Codex の入力 α = 1e36 は拒否され、受理側も現れる）。NaN の `g` は拒否せず伝播させる（`weight_norm_nan_g_propagates_instead_of_rejecting`）。NaN の到達範囲（Codex P1）: `lrn_nan_column_still_judges_independent_finite_window`（Codex の入力 `x = [NaN, 1]`・`size = 1`・`α = 1e-30`・`β = -0.5`・`k = 0`。有限側の `-0.5·d_s^{-1.5}` の f32 overflow で拒否）、`lrn_nan_column_finite_window_matches_reference`（正のプローブ。`size` 1・3 で NaN の届かない窓の 1 階・二階が有限で、NaN を有限値へ置き換えた入力と REQ-2 で一致し、NaN の窓の 1 階は NaN）、`weight_norm_nan_g_group_still_judges_g_independent_entries`（g が NaN のグループの `dg` の `v` への二階が f32 の `v̂₀² = 1` の丸めで相殺する入力を拒否）、`weight_norm_nan_g_group_finite_entries_match_reference`（正のプローブ。g が NaN のグループの `dv` は NaN、`dg` とその `v` への二階は g を有限にした入力と一致）、`spectral_norm_single_nan_reaches_every_entry`（W の NaN 1 つで 1 階・二階が全要素 NaN）。拒否側の 2 件は、以前の実装（NaN の列・g が NaN のグループを判定から外す）では受理されて失敗することを確かめた。ホストの 1 階の非有限と全窓 NaN の列の順序（Codex P1／P2）: `lrn_alpha_zero_rejects_generated_nonfinite_host_grad`（Codex P1 の入力 `x = 1e20`・`size = 1`・`α = 0`・`β = 1`・`k = 1e20`・損失は出力 × 1e20 の和。以前の実装では受理されて失敗する）、`lrn_alpha_zero_accepts_finite_and_propagates_input_nan`（正のプローブ。`α = 0` で積が f32 に収まる入力は受理され `cg.grad = up·k^{-β}`、x の NaN はその位置だけ NaN）、`lrn_all_nan_window_column_is_skipped_before_stage_checks`（Codex P2 の入力を受理し、1 階は全要素 NaN。以前の実装では `s^{-2β}` の段で拒否されて失敗する）、`lrn_nan_column_finite_window_matches_reference` に `β = −1`（`pow_grad` の `e == 0`）の部分 NaN 列を 2 件追加。`lrn_all_nan_window_column_with_finite_second_order_path_is_rejected`（Codex P1 の入力 `x = [NaN, 1e30]`・`size = 2`・`α = 0.5`・`β = −1`・`k = 1` を、有限の `d_s` が無いのに有限の二階の経路が残る形として `Err(Backward)` で拒否し、`child` が空。2f58587f7 の実装では受理されて失敗することを確かめた）、`lrn_nan_column_finite_window_matches_reference` に `size = 2`（窓のずれ）で `β ∈ {0.75, −1, 0, −2}` の部分 NaN 列を 4 件追加（正のプローブ）。`lrn_nan_column_scale_ignores_values_only_in_nan_windows`（正のプローブ。上の `x = [1e30, NaN, 1, 1, 1]` を受理し、NaN の届かない ch3・ch4 の 1 階と ch4 の二階が参照と一致。`β = −1` は `d^0 = 1` なので ch3 も有限。以前の実装では `s^{-2β}` の段で拒否されて失敗する）。WeightNorm・SpectralNorm のホスト VJP では、演算で生まれた NaN は必ず inf（`dg` やほかの要素）を伴い、以前から `shadow_check` が inf で拒否していたため、以前の実装で受理される入力は構成できなかった（ホストの検査は 3 Op に一様に入れ、単体テスト `host_nonfinite_check_rules` で規則を直接固定する）。単体テスト `lrn_nan_masks_follow_windows`（到達範囲と NaN を含む列）・`entry_check_and_rf_rules`（taint の規則）・`lrn_col_scan_classifies_nan_columns`（上の `size = 2`・`β = −1` は有限の経路あり、`size = 3`・`β = −1` と `size = 2`・`β = 0.75` は全要素 NaN）・`wn_sn_nan_scans_cover_all_entries`（`v` に NaN がある WN のグループ〈g が NaN の場合を含む〉と `W` に NaN がある SN は全要素 NaN、NaN の無い入力は外さない）も足した。`lrn_emulation_nan_reach_matches_child_tape` は `size ∈ {1, 2, 3}`・`β ∈ {0.75, 0, −1, −2}` の 9 通りで、`Dm` の NaN の位置が f32 の再現の NaN の位置と一致することも確かめる。
- facade: `{local_response_norm,weight_norm,spectral_norm}_create_graph_via_facade`、`backward_create_graph` の rustdoc に `weight_norm` の混合二階項の doctest。本族を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い（`LrnWeightReparamHoldDoctestGuard` は `add_weight_norm` 等の未公開名の保留で create_graph と無関係のため変更なし）。代わりの正ガードは doctest 実在検査 `backward_create_graph_norm_reparam_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `norm_reparam` の 3 ケース（いずれも経路 `H`・`Judge::Strict`・`NoMatMul`）を登録し、`create_graph_norm_reparam_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。

### 57.4 GPU（未実測）

`BackendOps::{lrn_forward, weight_norm_forward, spectral_norm_forward}` を実装するのは `backend-cpu` だけで、CUDA／Metal は forward も 1 階もホストへ落ちる（区分 H）。GPU カーネルは新設しない。子テープの構造 Op（Pad・Narrow・Mul・Div・Sum・Sqrt・PowScalar）がデバイスで走る。実機の結果はすべて**未実測**で（デバイスの `PowScalar` が `pow(NaN, 0)` を 1 にするか〈NaN の除外の前提〉も未実測）、Phase 10 の #3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。

### 57.5 セキュリティ観点・スコープ外・変えていないもの

- 外部入力は扱わない。shape・`dim`・`LrnParams` は forward 側の検証を通ったものだけが届き、写しは公開 `Var` メソッド（と `spectral_norm_from_snapshot`）経由なので検証は迂回されない。`spectral_norm_from_snapshot` は `u`／`v` の長さと layout を照合してから実体化する。新しい確保は O(numel) の f64 一時領域・`P`（`W` と同じ shape）・定数テンソルに限り、LRN のずらし回数は最大 `2C−1`。本番経路で `unwrap`／`expect` は使わず、内部契約違反は型付きエラーにする。`unsafe` は追加しない。
- スコープ外: GPU 実機 parity の実測（#3856・#3858）、測り方の変更（#3739）、f64 テープの create_graph、S2 の実装、三階以上の保証、`Sequential::add_weight_norm`／`add_spectral_norm`・`norm_except_dim` の公開、他の C 区分の族と B 区分、総括判定ヘルパーの兄弟モジュールとの共通化。
- 変えていないもの: 1 階の経路（`grad.rs`）・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API（`SpectralNormState` の公開形を含む）。
- 本 PR は `Refs #3794 #3727 #3767 #3856 #3858`。

## 58. 実装記録（イシュー #3795・親 #3719 系。create_graph の C 区分・RNN セル `RnnCell`・`GruCell`）

### 58.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3795`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §37（#3728）で、本節はその実装記録。節番号は §57（#3794。open PR で予約済み）の次を取った。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「C 区分 24 Op は全 5 族を実装する（§33〜§37 の推奨）」「§33.14〜§37.14 の個別の点も推奨どおり」「GPU parity は §48.11 の方式」とあり、RNN セルは §37 の対象に入っている。個別の承認を上乗せして主張しない。
- 範囲は `RnnCell`・`GruCell` の 2 Op。`LstmCell`・`LstmHidden` は #3796 で 2 つ一緒に反転するため、本 PR では `false` の腕に残した。

### 58.1 実装したもの

| Op | 公開メソッド（facade） | 方式 | cgrad |
|---|---|---|---|
| `RnnCell` | `rnn_forward_seq`（内部は `Var::rnn_cell`） | V1 + bias のみ V3 | 自ノードの写し `h_t` から `factor = 1 − h_t²`、`d_pre = g ⊙ factor`。`dx = d_pre·W_ihᵀ`、`dW_ih = xᵀ·d_pre`、`dh_prev = d_pre·W_hhᵀ`、`dW_hh = h_prevᵀ·d_pre`（すべて `matmul_fp32_strict`）。`db_ih`・`db_hh` は 1 階 `affine_vjp` と同じ f64 縮約ホスト関数を `reduce_bias_grad_var` 経由で使う |
| `GruCell` | `gru_forward_seq`（内部は `Var::gru_cell`） | V1 + bias のみ V3 | payload `gates_rzn`・`q` は x・h_prev・W の関数なので定数に使わず、子テープ上で `pre_i`・`pre_h` から `r,z,n`・`q` を作り直す（reset-after。§37.10 の例外）。1 階 `eval::gru_backward` と同じ式・同じ掛ける順で `d_pre_i = cat[d_pre_r, d_pre_z, d_pre_n]`、`d_pre_h = cat[d_pre_r, d_pre_z, d_pre_n ⊙ r]` を作り、重みごとに GEMM 1 本 |

- 実装は `crates/autodiff/src/create_graph/rnn_gru_cell.rs`。`replay_op` と `build_cgrads` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`（ワイルドカードは足していない）。写しは `Var::rnn_cell`／`gru_cell` で自己再生し、子テープでも forward と同じ `rnn_cell_forward_value`／`gru_cell_forward_values` を通る（`GruCell` の payload は子テープ側が計算し直す）。
- 子テープへ積む Op は `MatMul`・`Transpose`・`Narrow`・`Concat`・`Add`・`Sub`・`Mul`・`Sigmoid`・`Tanh`・`Sum` と、写しの `RnnCell`・`GruCell`。すべて `supports_create_graph() == true`（閉包性。§21.1(4)）。孫テープ（`jvp_create_graph`）でも再生できる。
- 入口の検査: 構築の冒頭で `H`・`3H` を `checked_mul` で導き、`w_ih` の列数が `3H` と合わなければ型付き `Err(Backward)`。構築中の失敗は既存のロールバックで `child` が空へ戻る。
- `is_checkpoint_eligible` は触っていない（両 Op とも `false` のまま）。

### 58.2 設計（§37）からの差・明確化

- **GRU は全幅で `Pad`・列埋め込みが要らない**: 1 階でも GRU の `affine_vjp` は全幅 `[B,3H]` で呼ばれる。§37.10 の `Pad`／部分幅の記述は LSTM 向けで、本 PR の GRU では使っていない。
- **ファイル名**: 設計表の族名 `rnn_gru_cell`（§48）に合わせ、実装は `rnn_gru_cell.rs`、統合テストは `create_graph_rnn_gru_cell.rs`（#3796 が並行して別名のファイルを足しても衝突しない）。
- **RNN の bit 一致の実測**: facade の経路（CPU バックエンド）で `rnn_forward_seq` の `cg.grad` は素の `backward` と bit 一致した。`gru_forward_seq` は子テープでゲートを作り直す（forward の `mul_add` と丸めがずれる）ので REQ-2 で突合する。
- **Hessian の突合方式**: f32 の 1 階勾配の中央差分は、解析 Hessian の対称性（`|H[j][i] − H[i][j]| ≲ 1e-7`）から見て、差分側に絶対誤差 ~2e-5 の丸め雑音がある（BPTT 3 step では ~6e-5）。そこで (1) 融合 Op を使わず既存の primitive（`matmul`・`add`・`tanh`・`sigmoid`・`narrow`・`mul`・`sub`）で書いた参照の解析 Hessian と REQ-2 で雑音なしに突合し（`assert_hessian_matches_primitives`）、(2) 有限差分は Richardson 外挿（h = 2e-2 と 1e-2）に差分側の分解能として絶対誤差 5e-5（BPTT は 1.5e-4）の床を足して併用する。tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）は変えていない。
- **掃引の範囲（§37.12・§37.14 論点 5）**: 「1 階が有限なら cgrad が有限」は全スケール（1e-3〜1e30 の入力・重み、上流 1〜3e38）で成り立った。一方、二階の行列ベクトル積 `Hv` と孫テープの出力が有限であることは、`g × scale³ ≤ 1e30` の範囲に限って問う。外側（例: 重み・入力 1e10 で上流 1e30）では、1 階が有限（飽和して 0）でも cotangent × W × x の中間積が f32 を超え、真値が 0 でも `0 × inf = NaN` になる。これは §27.3 と同じ「真の二階が f32 に収まらない領域」で、§37.12 の逸脱どおり `guard_overflow`（上流 `g` の最大絶対値 × max(1, オペランドの最大絶対値) が `STAGE_BOUND_GUARD`〈2^125〉以上）が型付きの `Err` で拒否する。上の例（重み・入力 1e10、上流 1e30）は拒否対象で、受理されるのは上界が 2^125 未満の入力に限る。
- 隣接する fail-closed Op の見本は恒久対象外の `Op::Custom`（§32 の前例）。#3796 で反転する `LstmCell`／`LstmHidden` は見本にしていない（単体テストの隣接見本は `Cholesky`）。
- 既存テストの反転は無かった（RNN セルを「拒否される Op」の見本にしている既存テストは無い）。

### 58.3 テスト

- `crates/autodiff/tests/create_graph_rnn_gru_cell.rs`: `first_order()` の bit 一致と `cg.grad` の REQ-2 一致（2 Op × bias なし／あり × (B,D,H) = (1,1,1)・(3,4,5)、6 入力すべて）、全パラメータを 1 本の平坦ベクトルにまとめた Hessian（混合二階を含む）の primitive 参照との REQ-2 突合と有限差分突合、`hvp`・`jacfwd` が拒否されないこと、BPTT（重み共有・fan-in の 3 step）、`nn::Rnn`／`nn::Gru` の `forward_seq`（`h0` について）、必須ベクトル（飽和ゲート 1e4・1e30、上流 3e38、GRU の大きな `q`）を 1 階・`cg.grad`・孫テープの 3 段で、決定的な入力スケール掃引、`Op::Custom` の fail-closed と拒否後の `child` 空・再試行。
- 単体: `tape.rs` の `rnn_gru_cell_family_supports_create_graph`。
- facade: `{rnn,gru}_create_graph_via_facade`（`h0` について。公開 API の `x` は定数で、`GateParams` は facade から使えない）、`backward_create_graph` の rustdoc に `h0` の Hessian の doctest（RNN は独立な 1 階勾配の中央差分、GRU は対称性）。本族の create_graph を拒否する `api_surface.rs` の否定ガードは元から無く、反転するものは無い。代わりの正ガードは doctest 実在検査 `backward_create_graph_rnn_gru_cell_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `rnn_gru_cell` の 2 ケース（`rnn_gru_cell_rnn`・`rnn_gru_cell_gru`。`Route::K`・`Judge::Strict`）を登録し、`create_graph_rnn_gru_cell_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査 `rnn_gru_cell_cases_pass_cpu_against_cpu` を足した。形状は B=3・D=4・H=5 で、構造とその二階の GEMM の k はすべて 15 以下（split-K は k/16 = 0 で発火しない）。S3 は `SplitKShapes::Rule` で宣言した。

### 58.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP に触れていない）。`first_order()` は素の `backward` と bit 一致する。`cg.grad` は REQ-2 で一致し、CPU の RNN は bit 一致した。tolerance・baseline・ガードレール閾値は変えない。新しい baseline は作らない。
- GPU では GEMM・pointwise を backend のカーネルで評価するので、契約は REQ-2 とし、bit 一致は主張しない。Metal の fast-math では pointwise の作り直しとカーネルの値が ulp 単位でずれうる（REQ-2 で受ける）。
- 三階以上、真値が f32 を超える場合は対象外。

### 58.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。ROCm は雛形で `<rocm-node>` も未実測。baseline は作らず、置き場は空のまま。
- スコープ外: `LstmCell`・`LstmHidden`（#3796）、GPU 実機 parity の実測（Phase 10）と測り方の変更（#3739・§48）、f64 テープの create_graph、非 fused モードの公開、双方向・projection などの新しい variant、facade の公開名の追加、他の C 区分・B 区分の Op。stacked／packed 系の公開 API は、本 PR のテストで確かめていないため facade の rustdoc では対象として書いていない。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`is_checkpoint_eligible`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 本 PR は `Refs #3795 #3728 #3767 #3719 #3856 #3858`。

## 59. 実装記録（イシュー #3797・親 #3719 系。create_graph の B 区分・3D 畳み込み `Conv3d`・`ConvTranspose3d`）

### 59.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3797`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §38（#3729）で、本節はその実装記録。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「B 区分は §38〜§44 の推奨どおり」「§38 の点 4 はバイト上限を設けない」で、§38.14 の 6 点（2 Op を実装する・内部 Op `Unfold3d`／`Fold3d` を新設・新 variant `ConvWeightGradHost3d`・メモリ上限なし・GPU の im2col3d はホストフォールバックのまま・GPU parity は §48）も推奨どおり。個別の承認を上乗せして主張しない。

### 59.1 実装したもの

§23（2D）の空間 3 軸一般化で、方式は 2D と同じ。

| 対象 | d_input | d_weight | d_bias |
|---|---|---|---|
| `Conv3d` | V1: group ごとの `w_gᵀ · g_g`（rank 2 の `matmul_fp32_strict`）→ `fold3d` | V3: 構造は `g_g · col_g`、前方値は `grad::conv3d_dw_from_col`（`Op::ConvWeightGradHost3d`） | V3: `reduce_bias_grad_var`（1 階と同じ行の並び） |
| `ConvTranspose3d` | V1: `w_g · col_g`（`col = unfold3d(g)`） | V3: 構造は `x_g · col_g`、前方値は `grad::conv_transpose3d_dw_from_col`（`transposed: true`） | 同上 |

- 内部 Op（`pub(crate)`、公開名の追加なし）: `Unfold3d`（`[N, C, D, H, W]` → `[N, C·kvol, P]`、groups = 1 の im2col3d）、`Fold3d`（その随伴の col2im3d。出力 shape はノード自身の shape から導出）、`ConvWeightGradHost3d`（d_weight のホスト値ノード。恒等 VJP で `structure` のみへ渡す）。`supports_create_graph`・`is_checkpoint_eligible`・`for_each_input` の網羅 match にはワイルドカードを足していない。
- 実装は `crates/autodiff/src/create_graph/conv3d.rs`。`replay_op`／`build_cgrads` の腕は `create_graph.rs`。`create_graph/conv.rs` は `channel_rows`・`col_np_by_k`・`np_cols_to_n_rows_p`・`cat_or_single`・`zeros_var`・`invalid` の可視性を `pub(super)` にしただけで、2D の数値・処理は変えていない。
- 1 階の VJP: `grad.rs` の `Op::Conv3d`／`Op::ConvTranspose3d` の腕から d_weight の計算を `conv3d_dw_from_col`／`conv_transpose3d_dw_from_col` へ**逐語で**切り出した（式・評価順・呼び出し回数は不変。既存の conv3d 系テストが無変更で通ることで bit 同一を確認）。`Op::Unfold3d`／`Op::Fold3d` の VJP と `Op::ConvWeightGradHost3d` の恒等を足した。
- `Var::conv3d` を d_input の合成に使わないのは、forward が非 strict の `gemm_batched` と `ops.conv3d` フックを通り、backprop の FP32 厳密契約を破るため（再生〔`replay_conv3d`〕だけは親の forward と同じ経路が必要なので使う）。
- `ConvTranspose3d` の再生は `output_padding` をノード自身の shape から `i128` の `checked_*` で軸ごとに導出し、負・桁あふれ・`>= stride` を `AutodiffError::Backward` で拒否する（2D 版に `>= stride` の検査を追加）。
- shape に 0 を含むとき（`N = 0`・`Cin = 0` 等）は `unfold3d` を呼ぶ前に短絡する（`im2col3d_out_shape` は空間軸 0 を拒否するため）。d_bias は上流 `g` が非空なら通常どおり縮約する。要素数・確保長は `checked_mul` で求める。
- 入口の検査はすべて子テープへ書く前に済み、拒否時に `child` は空のまま（§21.6）。

### 59.2 設計（§38）からの差・明確化

- **正ガードの方式**: 本族の create_graph を拒否する否定ガードも保留 doctest ガードも `api_surface.rs` に元から無かった（§38.1 と `create_graph` の grep で確認）。反転するものが無いので、#3793 の前例どおり、facade の doctest の実在を固定する正ガード `backward_create_graph_conv3d_family_usage_doctest_is_present_and_compiled` を足した（存在しない needle を課すと違反が返る自己テスト付き）。層／FunctionalBuilder の公開の保留ガード（`VarConv3dHoldDoctestGuard`・`ConvTranspose3dMaxUnpoolHoldDoctestGuard`）は公開面の保留で無関係のため変えていない。
- **関数名の制約**: `api_surface.rs` の関数名インベントリのガードが数える名前（`conv3d`・`im2col3d`・`col2im3d`・`fold`・`unfold`・`prod` 等）と完全一致する `fn` を宣言しない（`unfold3d_var`／`fold3d_var`／`checked_dims_product` と命名）。
- **d_input の判定**: V1 合成のため facade の `cg.grad` は REQ-2 で判定する（bit 一致を主張しない。§38.5）。d_weight・d_bias は同じホスト関数を通るため、CPU（naive）では 1 階と bit 一致した。
- **N = 0**: `conv3d`／`conv_transpose3d` の forward は N = 0 を受理することを確認し、空入力テストのケースに含めた（外したケースは無い）。

### 59.3 テスト

- `crates/autodiff/tests/create_graph_conv3d.rs`（CI）: `conv3d_family_hessian_matches_finite_difference`（Conv3d・ConvTranspose3d × bias あり・なし × groups 1・2 と、軸ごとに異なる kernel `[2,3,2]`・stride `[1,2,2]`・padding `[0,1,1]`・dilation `[2,1,1]`〈ConvTranspose3d は output_padding `[0,1,0]`〉。x・w・b を 1 本の葉から切り出し、有限差分は 2D 版と同じ h = 0.1／0.2 の Richardson 外挿）、`conv3d_family_first_order_bit_identical_and_cgrad_req2`、`conv3d_family_weight_bias_grad_overflow_regression`（N = 3・1×1×1・`g = 3e38`。d_weight は 1 階と bit 一致、d_bias は打ち消す入力で有限・打ち消さない入力で両方 `inf`）、`conv3d_family_grandchild_replay_stays_finite`、`conv3d_family_jvp_create_graph_matches_central_difference`、`conv3d_family_empty_inputs_zero_grads`、`conv_transpose3d_output_padding_derivation_signed`、`conv3d_family_neighbouring_unsupported_op_stays_fail_closed`（隣接 Op の見本は恒久対象外の `Op::Custom`。兄弟イシューが `true` にしうる Op は見本にしない）。
- 単体: `tape.rs` の `conv3d_family_supports_create_graph`・`conv3d_internal_op_tests`、`conv3d.rs` の `unfold3d_groups1_matches_grouped_im2col3d_flatten`・`unfold3d_fold3d_are_adjoint`。
- 反転した既存テスト 4 件（§38.4）: `tape.rs` の `conv3d_op_does_not_support_create_graph`（`conv3d_family_supports_create_graph` へ）・`conv_transpose3d_op_meta_properties`（`supports_create_graph` の assert のみ）、`tests/create_graph.rs` の `create_graph_still_rejects_conv3d`（`create_graph_supports_conv3d_and_first_order_matches_backward` へ）、`tests/conv_transpose3d_parity.rs` の `records_exactly_one_node_and_rejects_create_graph`（`..._supports_create_graph` へ）。それ以外の既存テストは無変更で通る。
- facade: `{conv3d,conv_transpose3d}_create_graph_via_facade`（`grad_exact = false`）、`backward_create_graph` の rustdoc に 1×1×1 `conv3d` の HVP の doctest。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `conv3d_family` の 2 ケース（`conv3d_family_conv3d`・`conv3d_family_conv_transpose3d`。`Route::H`・`Judge::Strict`）を登録し、`create_graph_conv3d_family_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を足した。`SplitKShapes::Listed` には子テープ構造の rank 2 MatMul とその VJP が積む MatMul の `(m, n, k)` を列挙した。どの形状も縮約長が 128 未満なので `should_split_k` は `None`（`k/16 < 8`）。

### 59.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一。`cg.grad` は d_weight・d_bias が CPU で bit 一致、d_input は REQ-2 で一致。tolerance・baseline・ガードレール閾値は変えない。新しい baseline は作らない。
- N·P 方向の長軸縮約の `f64` アキュムレータ契約は V3 の値側（`reduce_batch_axes_f64`・`reduce_bias_grad_rows`）で守る。三階以上と、真値が f32 を超える場合は保証外。
- GPU では GEMM がデバイスで走るため契約は REQ-2 とし、bit 一致は主張しない。`im2col3d`／`col2im3d` は CUDA・Metal・ROCm で override されておらずホストへフォールバックする。

### 59.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。
- スコープ外: GPU 版の im2col3d／col2im3d カーネル、低精度 conv3d、子テープのメモリ上限の新設（#3767 で「設けない」と承認済み。見積式は `conv3d.rs` のモジュール doc）、GPU 実機 parity の実測と測り方の変更（§48）、split-K が発火する形状の二階（§48 の論点 8）、他の B 区分・C 区分の Op、f64 テープの create_graph、facade の公開名の追加。
- 変えていないもの: 1 階の VJP の式・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 本 PR は `Refs #3797 #3729 #3767 #3719 #3857 #3859`。

## 60. 実装記録（イシュー #3801・親 #3719 系。create_graph の B 区分・`CtcLoss` を対象外に確定）

### 60.0 位置づけ・承認根拠

- 状態: **対象外で確定（docs のみ）**。設計は §40（#3731）の論点 2。コード・テスト・公開面は変えない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答の該当文は「CtcLoss は対象外とし、恒久的に fail-closed にする（§40.16）」。承認はこの回答の範囲を超えて主張しない。

### 60.1 確定した扱い

- `supports_create_graph` は `false` のまま。`backward_create_graph` の型付きエラーによる拒否経路と、拒否時に子テープを空に保つ扱い（§21.6）は不変。
- fail-closed は `crates/autodiff/src/tape.rs` の単体テスト `class_axis_losses_support_create_graph` が固定している。反転する否定ガードは `api_surface.rs` に元から無い。
- 理由は §40.10 の 1〜5 を正とし、ここには書き写さない。§40.10 の補足（PyTorch が CTC の double backward を提供するか）は未確認のまま残し、推測で事実にしない。

### 60.2 受け入れ条件の読み替え

| 受け入れ条件（要約） | 本 PR での扱い |
|---|---|
| 承認済みの設計記録どおりにする | §40.16 の論点 2「対象外」のとおり |
| 否定ガードの反転 | 該当なし（元から無い） |
| CI テスト・実機 `#[ignore]` テスト | 該当なし（挙動不変。既存単体テストが固定） |
| 既定経路が bit 同一 | コード変更なしのため自明に満たす |
| 追跡表・移行ノート | 追跡表の行 4 を更新。移行ノートは記入規則 11（対象外の項目は載せない）により編集しない |
| 実機 parity | 該当なし（`cg.grad` を作らない） |

### 60.3 §48・Phase 10 への申し送り

- §48 の族名表の `ctc_loss` の欄は該当なし。`create_graph_gpu_parity.rs` に CtcLoss のケースは登録せず、baseline も作らない。#3857・#3859 で測る対象は無い。§48 の表そのものは書き換えない。

### 60.4 変えていないもの

- コード、公開 API、rustdoc、tolerance、baseline、ガードレール閾値、FMA 契約、依存（`Cargo.toml`／`Cargo.lock`）、`unsafe`、`docs/spec`、移行ノート。
- 本 PR は `Closes #3801`、`Refs #3731 #3767 #3857 #3859`。

## 64. 実装記録（イシュー #3803・親 #3719 系。create_graph の B 区分・累積 `Cumprod`・`Logcumsumexp`）

### 64.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3803`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §41（#3732）で、本節はその実装記録。節番号は、同時に進んでいる #3802（`IndexedScatterReduce`）が §62、#3804（`Stft`・`Istft`）が §63 を使うため §64 とした。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。回答は「B 区分は §38〜§44 の推奨どおり」で、§41.16 の 10 論点（V3 で値を入れる／`Cumprod` は除算を使わない scan／`Logcumsumexp` は係数が [0,1] の再帰 scan／総括判定で外れたら型付きで拒否／非有限は §33.14 の規則／GPU parity は §48／隣接見本は `Op::Custom`）も推奨どおり。個別の承認を上乗せして主張しない。

### 64.1 実装したもの

| 対象 | 値（`push_v3`） | 構造（二階を流す `Var` 列） |
|---|---|---|
| `Cumprod` | 1 階と同じ `grad::cumprod_vjp_along`（`WideFloat` アキュムレータ。`pub(crate)` にしただけで本体は不変） | `d_x = L ⊙ S`。`S[a] = g[a] + x[a+1]·S[a+1]` を scan 補助で `⌈log2 n⌉` 段に展開、`L = Concat([1], Narrow(y, 0, n-1))`（`y` は forward 出力の写し） |
| `Logcumsumexp` | 1 階と同じ `tensor_core::cumulative::logcumsumexp_vjp_host` | `d_x = w ⊙ T`。`w = exp(x - out)`、`T[j] = g[j] + c[j]·T[j+1]`、`c[j] = exp(out[j] - out[j+1])`（係数は [0,1]） |

- scan 補助 `crates/autodiff/src/create_graph/scan.rs`: Hillis–Steele 型。段 `k = 1, 2, 4, …`（`k < n`）で `S ← S + A ⊙ shift(S, k)`・`A ← A ⊙ shift(A, k)`、`shift` は `Narrow` と 0 の `Concat`。最終段では `A` を更新しない。子テープへ積む Op は `Narrow`・`Concat`・`Mul`・`Add`・`Where`・定数葉だけで、すべて `supports_create_graph() == true`（閉包性）。区切りマスク（`cut`）で境界をまたぐ係数を断つフックを持つ（使い手は #3802 の `Prod`。本イシューでは区切りなしだけを使い、区切りありは単体テストで値だけ確かめた）。同じ f32 演算順のホスト再計算 `scan_lane_host` を総括判定と単体テストが共用する。
- cgrad・総括判定は `create_graph/cumulative_b.rs`。`replay_op` は公開 `Var::cumprod`／`logcumsumexp` へ委譲（forward の検証・CPU／CUDA／Metal のカーネル経路を迂回しない）。`build_cgrads` の腕は `Op::Cumsum` の隣。
- `Op::supports_create_graph` の false 側から 2 Op を true 側（索引・累積族）へ移した（ワイルドカードは足していない。`IndexedScatterReduce` だけ false のまま）。公開名の追加なし（受理範囲の拡大のみ）。

### 64.2 設計（§41）からの差・明確化

- **`L` の構成**: §41.10 が実装に委ねた点を `Concat([1], Narrow(y_m, 0, n-1))` に確定した（追加の scan が不要で安い。`y_m` は replay の出力なので `Cumprod` 自身の VJP を通って二階が流れる）。
- **`w = exp(x - out)` も係数判定に含めた**: §41.12 は `c` を明示し `w` は黙示だったため明確化した。`x = [1e8, 1e8]` では f32 の `out` が ln2 の差を失い `w[0] = 1`（参照 0.5）になる。
- **総括判定の第 1 軸（overflow）**: 入口規則（`g` の非有限・`x` の `±inf` は拒否、`x` の NaN は伝播。`max|g|·n` が `2^125` 以上も拒否）に加え、`Cumprod` は構造の各段（`A`・`S`・`L`・`L⊙S`）の f32 ホスト再計算が非有限または `2^125` 以上、および二階の逆伝播の各段（「cotangent × 微分係数」）の上界が `2^125` 以上なら拒否する（`cumprod_stage_bounds`）。上界は seed の各要素の絶対値を 1 として、絶対値の f64 で歩いて求める（scan 側は `scan_cotangent_bound` が段ごとに `S`・`A` の cotangent を逆順に積み、`L` 側は絶対値の入力を 1 階と同じ cumprod の VJP〈`WideFloat`〉に通す。§27.3 と同じ流儀）。この軸では 0 への underflow を拒否しない（`[1e-30, 1e-30, 1e30]` は 1 階・`cg.grad`・孫テープの 3 段で有限。二階の要素への影響は第 2 軸が見る）。当初案の `max|g|·n²·Π max(1,|x|)` はこのベクトルの孫テープ段を過剰に拒否したため、要素ごとの歩きに替えた。`Logcumsumexp` は f32 の出力の `±inf`（と、入力に NaN が無いのに出る NaN）と、scan の各段の f32 再計算、および二階の逆伝播の各段（`w ⊙ T` から `Exp`・scan の逆伝播・`c` の `Exp`・`y` への合算・写しの VJP〈f64 の参照係数〉まで）を絶対値の f64 で歩いた上界が非有限または `2^125` 以上なら拒否する（`lcse_stage_bounds`。PR #3959 の見直しで、それまで `Logcumsumexp` には逆伝播の上界が無く、1 要素でない seed で `n²·max|g|` の桁の cotangent が f32 を超えうるのに保証範囲が §27.3 と同じと書いていた点を、`Cumprod` と同じ規則に揃えて直した）。NaN を含む lane は、NaN を 0 に置き換えた lane で同じ上界を取る（入力の NaN が届かない有限の中間値は、置き換え後の計算でも同じ値になるので、その上界になる。以前は NaN を含む lane を丸ごと外していた）。
- **`Logcumsumexp` の係数の照合（§41.12 が名指しする判定。設計どおり残す）**: 出力を経由しない参照係数（下の「参照の独立性」。`lcse_ref_coeffs`）と f32 構造の係数 `c`・`w` を REQ-2 の統一複合判定（`tolerance::composite_close_f32`）で比べ、外れたら拒否する（両方 NaN の要素は伝播として外し、片側だけ NaN なら拒否）。新しい定数・カットオフは作らない。`c` が f32 で 0 へ underflow する段は絶対誤差 1e-5 未満の既存の救済で通る。`x = [5e4, 5e4]` は係数の相対誤差が約 1.7e-3 で拒否される。参照を独立にした後もこの照合を残すのは、係数の食い違い（f32 の `out` の丸めと共通オフセットの消失）を seed ごとの走査より前に O(n) で落とすためで、検出の主体は第 2 軸である（共通オフセットの入力は、係数の照合・ホストの 1 階の照合・第 2 軸のどれでも単独で拒否されることを単体テストで確かめた）。§41.12 の「Hessian 側の判定」（「cotangent × 係数」の各項の複合判定）は、次の第 2 軸（二階の要素ごとの判定）として具体化した。項ごとの判定と、それを補うために足していた見積り（微分係数の差の上界 `max(1-c_j, w_{j+1})`・`1-w_j` と `eps·|項|` の判定、最終 Hessian 成分の `eps·Σ|項|` の判定）は外した。
- **総括判定の第 2 軸（二階の要素ごとの判定。PR #3959 のレビューで同じ類型の指摘が続いたため 1 つの判定へ寄せた）**: 当初は誤差の見積りを検査ごとに足していた（`Cumprod` の scan の `S` と f64 逐次参照の照合、その誤差に prefix 乗数の上界 `Π max(1,|x|)` を掛けた照合、`Logcumsumexp` の項 `c·T`・`w·T` の照合、微分係数の差の上界と `eps·|項|` の判定、最終 Hessian 成分の `eps·Σ|項|` の判定）。そのたびに別の入力で抜けを指摘された（下の「検出範囲」の表）。`push_v3` は 1 階の値しか補正しないので、構造の f32 の丸めはどの段で起きても二階へそのまま入り、「どの段の誤差を見積もるか」を足していく方式では閉じない。そこで §55.2・§57.2 と同じ形に揃え、子テープが実際に組む二階を直接比べる 1 つの判定に置き換えた（`cumulative_b.rs` の `cumprod_lane_judge`・`lcse_lane_judge`、判定は `entry_check`）。構造を積む前に、lane ごと・seed が 1 要素（値 1）ごとに、二階の各要素（`x` への要素と上流 `g` への要素）を次の 2 通りで求める。
  - `V_str`（f32）: 子テープが実際に行う演算列を同じ順で再現した値。構造の forward（`Cumprod` は記録値 `y` から作る `L`・`A = x[1..]`、`Logcumsumexp` は記録値 `out` から f32 の `Sub`・`Exp` で作る `c`・`w`）、scan の各段（`scan_forward`）、逆伝播の各段（`scan_backward`。`linear_scan` の Op 列を生成の逆順にたどり、`accumulate` の加算順〈既存の勾配 + 後から来た寄与〉で合算する。`Mul` の VJP は `cot·相手`、`Exp` は `cot·出力`、`Sub` は `±cot`、`Narrow`・`Concat`・`push_v3` の `Contiguous` は経路の付け替え）、写し `y_m` の VJP（1 階と同じ `cumprod_vjp_along`／`logcumsumexp_vjp_host` を符号付きの cotangent で呼ぶ）、`x_m`・`y_m` への fan-in の合算（`Logcumsumexp` の `y_m` は `−cot_z` → `Narrow(1..)` → `Narrow(0..)` の順）を含む。
  - `V`・`M`（`Rf`）: 同じ代数分解（`d_x = L ⊙ S`・`d_x = w ⊙ T` とその連鎖律）を、入力だけから作る f64 の参照値で評価した値と、各項の絶対値の和（和は足し、積は掛ける）。参照値は、`Cumprod` は f64 の prefix 積 `L` と `x`、`Logcumsumexp` は prefix の最大値 `m_k` と正規化和 `Z_k = Σ_{i≤k} exp(x_i − m_k)` から作る `c_j = Z_j·exp(m_j − m_{j+1}) / Z_{j+1}`・`w_j = exp(x_j − m_j) / Z_j`（`cumulative_b.rs` の `RefLane`・`cumprod_ref_lane`・`lcse_ref_lane`・`lcse_ref_coeffs`）。分解は厳密な恒等式なので、`V` は解析的な二階（の f64 評価）になる（次の「参照の独立性」）。
  判定は `|V_str − V| + coeff·M` が絶対 1e-5 未満か `(1e-3/2)·|V|` 以内（`loss_class.rs::struct_check` と同じ余裕の取り方。`scale` は seed が 1 なので 1）でない要素が 1 つでもあれば型付き `Err(Backward)` で拒否する。tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）は `tensor-core::tolerance` から読み、値は変えない。`V_str` は CPU の子テープの二階と値で一致する（単体テスト `emulation_reproduces_child_tape_second_order` が、零・NaN・長さ 1 を含む rank 1 の代表入力と、rank 3（shape `[2, 5, 3]`・`dim` 0／1／2）の多 lane の入力で、子テープを実際に `backward` した Hessian の行〈`x` と `g` への要素〉と `==`〈NaN は位置〉で一致することを固定する）。このため `|V_str − V|` は CPU での実際の誤差そのもので、scan の桁落ち・その prefix 乗数での増幅・逆伝播の fan-in での相殺・`out` から作る係数の丸め・合算後の桁落ち・f32 の underflow は、どれもこの項に直接現れる。`coeff = 2^-23`（f32 の丸め 2 回分）は、f64 の参照 `V` 自身の丸めと、再現が子テープと 1 回の丸めだけずれる場合への余裕で、相殺の大きい要素（`M ≫ |V|`）はこの項でも拒否される。loss_class.rs・norm_reparam.rs の `coeff`（二階の 1 項が通る丸めの回数を一次で数えた値。`(2L + 4)·2^-23` 等）より小さいのは、あちらが f32 の中間値の一部だけを再現し残りの丸めを `coeff·M` で見積もるのに対し、こちらは演算列のすべてを値で再現しているためである（当初 `(steps + 1)·2^-23` 程度を試したが、`V_str` が参照と 1e-7 の桁で一致している通常の入力〈`create_graph_gpu_parity.rs` の `cumulative_b_logcumsumexp`・`logcumsumexp_hessian_matches_finite_difference` の 3 次損失〉を拒否したため、見積りの根拠どおりの値にした）。
- **参照の独立性（契約。PR #3959 の Codex P1 `PRRT_kwDOTuUCJc6yq6Hk`）**: `V_str` と `V` の比較が意味を持つのは、`V` が構造の誤差を共有しない場合だけである（§55.2 の「`V_str` では、構造が f32 で決める離散量をホスト値と共有しない」と同じ原則）。参照 `V` は入力 `x`・`g`（f32 の値そのもの）だけから作り、構造の丸めた中間値（記録値 `y`・`out`、f32 の係数 `c`・`w`、scan の段）を一切使わない。構造と共有するのは入力と、厳密な恒等式である代数分解だけである。以前の `Logcumsumexp` の参照は f64 の prefix `out64`（`log_add_exp` の連鎖）の差から `c`・`w` を作っており、大きな共通オフセットの上の小さな差（`x = [1e30, 1e30]` の `ln 2`）が f64 でも消えて、参照が構造と同じ誤った係数 1 を共有していた（子テープの Hessian は `[[0,-1],[-1,0]]`、解析値は `[[0.25,-0.25],[-0.25,0.25]]` なのに受理していた）。prefix の最大値と正規化和から作る形では指数の引数がどれも入力どうしの差（0 以下）になり、共通オフセットはこの段階で消える。NaN は最初の NaN の位置以降の `m`・`Z` を NaN にし、`c`・`w` の NaN の位置を以前の形と揃える。参照が解析的な Hessian（`Logcumsumexp` は `p_{ik} = exp(x_i − m_k)/Z_k` から `∂d_x[j]/∂g_k = p_{jk}`・`∂d_x[j]/∂x_i = Σ_{k≥max(i,j)} g_k p_{jk}(δ_ij − p_{ik})`、`Cumprod` は除算を使わず零を除いた積 `Π_{l≤k, l∉{i,j}} x_l` から作る形）と f64 の桁（`1e-12·max(1, M)`。REQ-2 の判定とは無関係の固定）で一致することを、指摘の入力を含めて単体テスト（`logcumsumexp_reference_matches_analytic_hessian`・`cumprod_reference_matches_analytic_hessian`）で固定する。`Cumprod` の参照は以前から記録値 `y` を使わず f64 の prefix 積から作っており、同じ類型は無かった（解析式との一致で確かめた）。
- **seed への一般性の根拠**: 二階の seed は後から任意に与えられるが、判定は §55.2・§57.2 と同じく Hessian の要素ごと（seed が 1 要素のときの列）に掛ける。任意の seed の二階はこの列の線形結合なので、各要素が REQ-2 の判定内なら、seed の各要素の絶対値が 1 以下で結合に相殺が無い限り結果も判定内に収まる。1 要素でない seed の縮約での相殺（`Σ_k s_k·H[k, m]` の打ち消し）は対象外（§55.2・§57.2 と同じ扱い）。seed の絶対値の大きさによる overflow は第 1 軸（seed の各要素の絶対値 ≤ 1 の上界）が押さえる。
- **検出範囲（契約）**: `Cumprod`・`Logcumsumexp` の全 lane（NaN を含む lane も）で、seed `k = 0..n` ごとに `x` への `n` 要素と `g` への `n` 要素（lane あたり `2n²` 要素）。長さ 1 の lane（`Cumprod` は `L` が定数 1・`S = g` で `x` への経路が無い、`Logcumsumexp` は scan が無い）・零を含む `Cumprod`（除算を使わないので特別な分岐は無い）も同じ判定を通る。構造が f32 の値から決める離散量（符号・マスク・分岐）は無い（`A` の末尾 0・`L` の先頭 1・`shift` の詰め物は定数）。`y_m`・`x_m` に本 Op 以外の消費者がある場合の合算と、`g` を作る上流の Op の逆伝播は対象外（各 Op で判定する）。PR #3959 で指摘された入力と、どの項で落ちるかは次のとおり（いずれも単体テストと統合テストで拒否を固定し、受理側の同形〈相殺・係数の丸めが無い入力〉が受理されて有限差分と一致することも固定した）。

  | 入力 | 構造の二階 | 解析値 | 落ちる項 |
  |---|---|---|---|
  | `Cumprod` `x=[1,1,1,1]`・`g=[0,1e10,1,-1e10]`（scan の桁落ち） | `H[1,0] = 0` | 1 | `abs(V_str − V) = 1`、`coeff·M ≈ 2.4e3` |
  | `Cumprod` `x=[1e20,1,1,1,1]`・`g=[0,0,1e-10,1e-20,-1e-10]`（prefix 乗数での増幅） | 0 | 1 | `abs(V_str − V) = 1`、`coeff·M ≈ 2.4e3` |
  | `Cumprod` `x=[1,1,1,1]`・`g=[1e10,1e10,-1e10,1]`（逆伝播の fan-in での相殺。P1 `PRRT_kwDOTuUCJc6yo9xp`） | `H[0,1] = 1e10 + f32(-1e10+1) = 0` | 1 | `abs(V_str − V) = 1`、`coeff·M ≈ 2.4e3` |
  | `Logcumsumexp` `x=[0,-20]`・`g=[0,1e10]`（二階の桁落ち増幅） | `H[0,0] = 0` | 約 20.6 | `abs(V_str − V) ≈ 20.6`、`coeff·M ≈ 4.8e3` |
  | `Logcumsumexp` `x=[0,0,0]`・`g=[1001,-8000,9000]`（合算での相殺） | 約 -1.6e-4 | 0 | `abs(V_str − V) ≈ 1.6e-4`、`coeff·M ≈ 3.5e-3` |
  | `Logcumsumexp` `x=[1e4,1e4,1e4]`・`g=[0,-8,9]`（係数の丸め。P1 `PRRT_kwDOTuUCJc6ypSUU`） | 約 3.83e-4 | 0 | `abs(V_str − V) ≈ 3.8e-4`（`coeff·M ≈ 3.2e-6` は単独では通る） |
  | `Logcumsumexp` `x=[1e8,1e8]`・`g=[0,1]`、`[1e8,1e8+1,1e8]`、`[5e4,5e4]` | — | — | 係数の照合で拒否（第 2 軸だけでも `abs(V_str − V)` で拒否されることを確かめた） |
  | `Logcumsumexp` `x=[1e30,1e30]`・`g=[0,1]`（共通オフセットの消失。P1 `PRRT_kwDOTuUCJc6yq6Hk`） | `[[0,-1],[-1,0]]` | `[[0.25,-0.25],[-0.25,0.25]]` | 係数の照合（`c = 1` 対 参照 0.5）・ホストの 1 階の照合（`[1,1]` 対 `[0.5,0.5]`。**#3965 でホストの 1 階が正しくなり、ホスト値は受理される。誤値 `[1,1]` を直接渡した場合に拒否する安全網として残る。§77**）・第 2 軸のどれでも単独で拒否 |
  | `Logcumsumexp` `x=[1e30,1e30]`・`g=[1,1]`、`[3e20,3e20,3e20]`・`g=[0,0,1]`、`[0,2e20,2e20,1]`・`g=[0,1,1,1]`（prefix の途中から）、`[-3,1,5e19,5e19,5e19]`・`g=[1,0,0,0,1]`（途中から） | — | — | 同上（3 つの検出のどれでも単独で拒否） |

  指摘 1・2 と共通オフセットの 5 入力は修正前の実装で受理され（指摘 1・2 は判定関数と `backward_create_graph` の両方で、共通オフセットの 5 入力は `backward_create_graph` で確かめた）、修正後は拒否される。`[1e8, 1e8+1]` は f32 では `[1e8, 1e8]` に潰れ、上の表の行と同じ入力になる（f64 の prefix では差が残るので、修正前から係数の照合で拒否されていた）。
- **ホストの 1 階（V3 で `cg.grad` に載る値）**: 構造を積む前に非有限を検査する（`host_nonfinite_check`）。非有限の要素は、NaN で、かつ入力の NaN が届く位置にあるものだけを伝播として通し、それ以外（有限の入力から演算で生まれた非有限）は拒否する。届く範囲は 1 階のホスト関数の依存範囲で、`Cumprod` の `d_x[k]` は `x_k` 以外の lane の要素（`L` と `S` の再帰。`WideFloat` の `NaN·0 = NaN`）、`Logcumsumexp` は lane の全要素。さらに値そのものを、上の独立な参照の 1 階（`cumprod_vjp_ref`・`lcse_vjp_ref` を参照値で評価したもの）と `entry_check` と同じ規則で比べる（`host_ref_check`）。`Logcumsumexp` のホストの 1 階（`tensor_core::cumulative::logcumsumexp_vjp_host`）は f64 の prefix の差から係数を作るので、共通オフセットの入力では誤った値（`[1e30, 1e30]`・`g = [0, 1]` で `[1, 1]`、真値 `[0.5, 0.5]`）を返し、それが V3 で `cg.grad` に載る。この照合はそれを構造を積む前に拒否する。余裕の係数は `HOST_COEFF = 2^-36`（ホストの値は実際の値そのものなので `|host − V|` が誤差そのもので、`coeff·M` は参照自身の f64 の誤差だけを覆う。1 項の相対誤差は指数の引数の丸め〈項が 0 に潰れない範囲では引数の和が 745 以下〉と漸化式の深さ〈予算内で `n ≤ 2^11`〉の `2^-53` 倍の和で `2^-38` 以下。`Logcumsumexp` の項は係数 `c` を最大 `n` 個掛けるが、`c_j` の分母 `Z_{j+1}` と `c_{j+1}` の分子は同じ計算値なので積では `Z` の累積誤差が打ち消し合い〈`Π c = Z_a·Π exp(m_j − m_{j+1}) / Z_b`〉、残るのは両端の `Z`〈正の項の和なので相対誤差 `n·2^-53` 以下〉と演算ごとの丸めだけで `n` について一次）。上流の相殺が大きく f64 の参照でも保証できない入力（指摘 1 の `g = [1e10, 1e10, -1e10, 1]`。`M = 2e10`）はこの照合でも拒否側に倒れる。
- **NaN の到達範囲（§57.2 と同じ規則）**: NaN を含む lane を丸ごと外さない。第 2 軸は f32 の再現と f64 の参照の両方に NaN を伝播させ（逆伝播は密に計算し、`0·NaN = NaN` も子テープと同じに作る）、外すのは**両方が NaN で、参照の NaN が入力の NaN の届いたもの（taint 付き）の要素だけ**とする。参照 `Rf` の taint は、forward の参照値のうち NaN のもの（入力の NaN が届いた値。入口で `±inf` を拒否するので、forward の f64 の参照値が NaN になるのは入力の NaN からだけ）で立ち、演算で被演算子から伝わる。片側だけ NaN・taint の無い NaN・どちらかが `±inf` の要素は拒否する。写しの VJP の参照（`cumprod_vjp_ref`・`lcse_vjp_ref`）は 1 階のホスト関数と同じ漸化式で、NaN の位置も一致する（`Logcumsumexp` は係数の作り方が違うが、NaN の位置は同じになる。上の単体テストと `lcse_ref_coeffs_nan_positions_and_values_match_out_difference` が NaN を含む入力で固定する）。
- **計算量の上限（P2 `PRRT_kwDOTuUCJc6ypSUd`）**: 以前の `Logcumsumexp` の最終 Hessian 成分の判定は lane ごとに `n × n` の成分を走査し、その都度 `exp` を計算していた（長さ 65536 で約 43 億回。CPU の debug ビルドで約 90 秒かかって受理していた）。§41.8 が想定する `O(numel log n)` から外れる。二階の要素ごとの判定は lane あたり `2n²` 要素を見るので、要素数そのものが `n²` に比例する（prefix・suffix の再帰で O(n) にする案は、子テープの f32 の演算順を要素ごとに写せなくなるので採らない。§57.2 が LRN の窓和で累積和を採らなかったのと同じ理由）。そこで §57.2 と同じく、走査量（f32 の再現 1 系統が回す内側ループの反復回数の上界。f64 の参照も同じ回数を回す）が `2^27` を超える入力は、lane の走査より前に計算量の fail-closed として `Err(Backward)` で拒否する（`judge_cost`・`judge_budget`）。走査量は `lanes·n·((22·steps + 44) + n·(3·steps + 16))`（`lanes = outer·inner`、`steps = ⌈log2 n⌉`。forward 側は lane の取り出し・第 1 軸の段検査・ホストの 1 階の非有限の検査・参照係数と係数の照合・第 2 軸の forward・ホストの 1 階と参照の照合〈参照の VJP の 2 パスと比較〉、seed 側は `scan_backward` の `3·steps·n`・seed と cotangent の組み立て・写しの VJP・`x` と `g` への判定）で、`Cumprod`・`Logcumsumexp` に同じ式を使う（両者の上界の大きい方）。**拒否範囲（契約）**: 1 lane なら長さ 1652 まで走査量が上限内で（1653 以上は超える。単体テストで両側を固定する。1024 は上限内、2048 は超える）、長さ 65536 は拒否する。lane が多い場合は lane 数に比例して上限に達する（例: 長さ 8 の lane が 2^20 本なら拒否、64 本なら受理）。上限の値は norm_reparam.rs と同じ `2^27`（ヘルパーは共有しない）。このため §41.8 の「総括判定のホスト走査 O(numel log n)」は、本実装では `O(numel·n·log n)`（上限 `2^27` で打ち切り）に変わる（§41.8 本文は書き換えない）。
- **判定の置き場所**: 入口規則と総括判定はすべて cgrad 関数の中で、子テープへ構造を積む前に行う（upstream `g` は `build_cgrads` でしか得られないため。`validate_ancestors` へ前処理は足していない）。拒否時は `backward_create_graph` のロールバックで `child` は空に戻る。
- **テストの名前**: §41.4 の仮名 `create_graph_index_cum_b.rs` は #3802 と同じファイルを奪い合うため、本イシュー専用の `create_graph_cumprod_logcumsumexp.rs` にした。GPU 族名も `cumulative_b` にした。
- **§41.4 の差し替え**（反転した既存テスト）: `tests/create_graph.rs` の `create_graph_rejects_unsupported_op_cumprod` は、同ファイルの `create_graph_rejects_unsupported_op_custom` と重複するので、「`cumsum` の下流の `Op::Custom`」を拒否する `create_graph_rejects_custom_downstream_of_cumsum` へ置換した。隣接見本が `cumprod` だった 2 件（`..._gather_mixed_with_unsupported_op...`・`..._pad_mask_mixed_with_unsupported_op...`）は `Op::Custom` へ差し替えた。`tests/cumulative_parity.rs` の `create_graph_is_a_typed_error_not_a_panic` は、`logcumsumexp` が対象になったため ±inf 入力の型付き拒否を見る `create_graph_rejects_inf_input_with_typed_error` へ替えた（「型付きエラーで panic しない」の意図は保つ）。`tape.rs` の `index_cumulative_family_supports_create_graph` は 2 Op を `supported` へ移した。`indexed_update_parity.rs` の差し替えは #3802 の担当で触れていない。
- **§25.1**: 本文（「fail-closed のまま」の `Cumprod`・`Logcumsumexp` の行）は兄弟 PR の慣行どおり書き換えず、本節で対象化したと前方参照する。
- **正ガードの方式**: 本族を拒否する否定ガードも保留 doctest ガードも `api_surface.rs` に元から無かった。反転するものが無いので、facade の doctest の実在を固定する正ガード `backward_create_graph_cumulative_b_usage_doctest_is_present_and_compiled` を足した（存在しない needle を課すと違反が返る自己テスト付き）。累積の forward 公開形のガード（`cumulative_ops_hold_doctest_*` ほか）は create_graph と無関係で変えていない。

### 64.3 テスト

- `crates/autodiff/tests/create_graph_cumprod_logcumsumexp.rs`（CI）: 1 階 bit 同一と `cg.grad` の bit 同一（V3）、Hessian の有限差分突合（`Cumprod` は零 0／1／2 個・先頭と末尾の零・dim が先頭／最終軸／rank 3 の中間軸。零点では打ち切り誤差を避けるため多重線形な loss で突合。`Logcumsumexp` は一定 lane を含む）、最初の零より後ろの混合二階 `H[j,z]`（`x=[2,0,3]`・`g=[0,0,1]`。除算形を退けた根拠の回帰）、孫テープ（`jvp_create_graph`）と独立の方向微分の一致、必須ベクトル（受理／拒否。拒否は `Err(Backward)`・`child` 空・素の `backward` は NaN にならない）、`±inf` 入力・非有限 upstream の拒否と再試行・NaN 入力の伝播、空テンソル、`Op::Custom` 隣接の fail-closed。
- 単体: `scan.rs` の `scan_structure_matches_sequential_host`（構造値がホスト逐次計算と REQ-2 で一致し、同じ f32 演算順のホスト再計算と bit 一致。段数 `⌈log2 n⌉`）・区切りマスク、`cumulative_b.rs` の総括判定の境界（受理・拒否の両側）、`tape.rs` の `index_cumulative_family_supports_create_graph`。
- 総括判定の第 2 軸と計算量の上限（PR #3959 のレビュー指摘の回帰）: 単体の `emulation_reproduces_child_tape_second_order`（`V_str` が子テープの二階の行と値で一致。零・NaN・長さ 1 を含む rank 1 と、rank 3 の多 lane〈`dim` 0／1／2。lane の外の二階が 0 であることも確かめる〉）、`scan_forward_matches_scan_lane_host`、`cumprod_check_rejects_reviewed_cancellations`・`logcumsumexp_check_rejects_reviewed_cancellations`（指摘の入力を拒否し、相殺・係数の丸めの無い同形を受理）、`entry_check_rules`・`host_nonfinite_check_rules`、`logcumsumexp_stage_bounds_walk_second_order_backward`（`Logcumsumexp` の第 1 軸の逆伝播の上界。NaN を含む lane を含む）、`judge_cost_counts_second_order_entries`（走査量の式・上限の境界〈1652 は上限内・1653 は超える〉・長さ 65536 の拒否）。参照の独立性（Codex P1 `PRRT_kwDOTuUCJc6yq6Hk`）: `logcumsumexp_reference_matches_analytic_hessian`・`cumprod_reference_matches_analytic_hessian`（参照の 1 階・二階が解析式と f64 の桁で一致。指摘の入力・f32 で厳密なシフト・零を含む lane を含む）、`lcse_ref_coeffs_nan_positions_and_values_match_out_difference`（参照係数の NaN の位置が以前の形と同じ、共通オフセットの無い lane では値も一致）、`logcumsumexp_check_rejects_common_offset_loss`（共通オフセットの 5 入力が判定全体で拒否され、係数の照合・ホストの 1 階の照合・第 2 軸のどれでも単独で拒否される。`[1e30, 0]`・`+128` のシフトは受理）、`host_ref_check_rules`（誤ったホスト値の拒否、`g` の相殺で `d_x ≈ 0` の良性の入力の受理、NaN の伝播、片側だけ NaN の拒否）。統合テストの `cum_b_common_offset_loss_inputs_are_rejected`（共通オフセットの 5 入力が `Err(Backward)`・`child` 空。修正前の実装ではどれも受理されて失敗することを確かめた）、`cum_b_shifted_lanes_are_accepted_and_shift_invariant`（正のプローブ: `+128` のシフトが受理され、Hessian がシフト無しの Hessian・有限差分と REQ-2 で一致。`[1e30, 0]` も受理）。統合テストの `cum_b_reviewed_cancellation_inputs_are_rejected`（指摘の 6 入力が `Err(Backward)`・`child` 空）、`cum_b_reviewed_shapes_without_cancellation_are_accepted_and_match`（正のプローブ: 同形の受理入力が 3 段で有限かつ Hessian が有限差分と REQ-2 で一致）、`cum_b_judge_budget_rejects_long_lane_and_accepts_within_budget`（長さ 65536 は短時間で拒否・`child` 空、長さ 512 は受理で `cg.grad` が 1 階と bit 一致）。修正前の実装では、`cum_b_reviewed_cancellation_inputs_are_rejected` が指摘 1 の入力で、`cum_b_judge_budget_rejects_long_lane_and_accepts_within_budget` が長さ 65536 の受理で失敗することを確かめた（指摘 2 の入力も判定関数の単体で受理されることを確かめた）。
- facade: `{cumprod,logcumsumexp}_create_graph_via_facade`（`grad_exact = true`。零を含む lane も）・`cumulative_b_create_graph_rejects_inf_input_via_facade`、`backward_create_graph` の rustdoc に `cumprod` の HVP と `logcumsumexp` の doctest。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `cumulative_b` の 2 ケース（`cumulative_b_cumprod` は `Route::K`、`cumulative_b_logcumsumexp` は `Route::H`。どちらも `Judge::Strict`・`SplitKShapes::NoMatMul`・±inf 入力の拒否一致〈Q5〉）を登録し、`create_graph_cumulative_b_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査 `cumulative_b_cases_pass_cpu_against_cpu` を足した。
- 孫テープ: 必須ベクトルの 3 段目は `jvp_create_graph` の出力と、その孫テープでの逆伝播がともに有限であることを要求する（`[1e-30, 1e-30, 1e30]` を含む。jvp は子テープ上の累積 Op を再度 create_graph で微分するので、上流が `S` の大きさ〈1e30〉になるが、要素ごとの歩きで f32 に収まることを確かめている）。

### 64.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（`grad.rs` は可視性だけの変更）。`cg.grad` は V3 により CPU で 1 階と bit 一致。`Logcumsumexp` の値は libm の `exp`／`ln_1p` に依存するため bit 同一は同じホストの中に限る（backend 間は REQ-2）。tolerance・baseline・ガードレール閾値・FMA 契約は変えない。新しい baseline は作らない。
- **保証範囲（§55.2・§57.2 の書き方に揃える）**: 保証は総括判定（入口規則・計算量の上限・第 1 軸・ホストの 1 階の検査・係数の照合・第 2 軸）を通った入力に限る。通った入力では、入力の NaN が届かない要素について、1 階・`cg.grad`（1 階と bit 同一）・二階（seed の各要素の絶対値 ≤ 1）が有限である（入力の NaN が届く要素は NaN を伝播する）。`cg.grad` の各要素は、出力を経由しない f64 の参照の 1 階と `|host − V| + HOST_COEFF·M` の範囲で REQ-2 の判定（相対は許容の半分）内に一致する。二階の各要素（seed が 1 要素のときの Hessian の成分と、上流 `g` への要素）は、CPU では f64 の参照と `|V_str − V| + coeff·M` の範囲で REQ-2 の判定（相対は許容の半分）内に一致する。この主張は、再現 `V_str` が CPU の子テープの二階と値で一致することと、参照 `V` が構造の丸めた中間値を共有せず解析的な二階に f64 の桁で一致すること（参照の独立性）の 2 つに拠る。どちらの一致も代表入力の単体テストで固定したもので、全入力での証明ではない。拒否は保守的で、許容内の入力も拒否する（例: 相殺の大きい要素で `coeff·M` が救済を超える場合、走査量が上限を超える長い lane や lane の多い入力）。対象外: 1 要素でない seed の縮約での相殺（`Σ_k s_k·H[k, m]` の打ち消し）、絶対値 1 を超える seed、`g` を作る上流の Op の逆伝播、写し `x_m`・`y_m` の他の消費者との合算、三階以上（孫テープは必須ベクトルで有限性だけを確かめる）、真の値そのものが f32 を超える場合、create_graph を使わない素の 1 階 `Tape::backward` の精度（`Logcumsumexp` の 1 階のホスト関数は共通オフセットを失う入力〈`[1e30, 1e30]`・`g = [0, 1]` で `[1, 1]`、真値 `[0.5, 0.5]`〉で誤るが、本 PR は create_graph の経路でそれを拒否するだけで、1 階の VJP は変えていない）、CPU 以外の演算順・`exp` の実装・`cumprod` のカーネル（GPU は未実測）。拒否範囲を狭めるかは所有者判断。
- 既知の差: `Logcumsumexp` は f32 の `out` が係数の相対誤差 1e-3 を満たさない大きなオフセットの入力（f64 でも差が消える共通オフセットの入力を含む）と、二階の要素が係数の丸めで参照から外れる入力を拒否する。`Cumprod` は構造段・二階の逆伝播の上界が `2^125` に達する入力と、二階の要素が scan の桁落ち・相殺で参照から外れる入力を拒否する。どちらも走査量が `2^27` を超える入力（1 lane なら長さ 1653 以上）を拒否する。新しい定数・tolerance は作らない（`JUDGE_BUDGET` は norm_reparam.rs と同値、`coeff = 2^-23`・`HOST_COEFF = 2^-36` は余裕の係数で tolerance ではない）。

### 64.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。`cumprod` は CUDA・Metal のカーネル（経路区分 K）、`logcumsumexp` はホストフォールバック（経路区分 H）。
- スコープ外: `IndexedScatterReduce`（#3802。scan 補助の区切りありの使用を含む）、GPU カーネルの新設、実機 parity の実測と測り方の変更（§48）、f64 テープの create_graph、他の B 区分・C 区分の Op、三階以上の保証、facade の公開名の追加。
- 変えていないもの: 1 階の VJP の式・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 本 PR は `Refs #3803 #3732 #3767 #3719 #3857 #3859`。
## 61. 実装記録（イシュー #3796・親 #3719 系。create_graph の C 区分・LSTM `LstmCell`・`LstmHidden`）

### 61.0 位置づけ・承認根拠

- 状態: **実装済み**（本 PR は `Refs #3796`。実機 parity の実測が Phase 10 に残るため `Closes` は使わない）。設計は §37（#3728）で、本節はその実装記録。節番号は、open PR #3956 が §60 を予約していたため §61 を取った（rebase 時に再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。「C 区分 24 Op は全 5 族を実装する」「§33.14〜§37.14 の個別の点も推奨どおり」「GPU parity は §48.11 の方式」。個別の承認を上乗せして主張しない。
- 範囲は `LstmCell`・`LstmHidden` の 2 Op。push 順序契約（§37.3）のため **同じ PR で一緒に** `supports_create_graph() == true` へ移した。**これで C 区分 24 Op の実装が揃った**（§33 が 7、§34 が 7、§35 が 3、§36 が 3、§37 が 4）。残るのは Phase 10 の GPU 実機 parity だけ。

### 61.1 実装したもの

| Op | 公開メソッド（facade） | 方式 | cgrad |
|---|---|---|---|
| `LstmCell`（値 `c_t`） | `lstm_forward_seq`（内部は `Var::lstm_cell`） | V1 + bias のみ V3 | 子テープで `pre = x·W_ih + h·W_hh (+bias)` から `i,f,g` を作り直す（payload `gates_ifg` は定数に使わない）。`d_pre_i = g·gc·i·(1−i)`、`d_pre_f = g·c_prev·f·(1−f)`、`d_pre_g = g·i·(1−gc²)`、`dc_prev = g·f`（1 階 `eval::lstm_cell_backward` と同じ掛ける順）。`dx`・`dh_prev` は `d_pre_ifg`（`[B,3H]`）と W の `narrow(1,0,3H)` の転置との GEMM |
| `LstmHidden`（値 `h_t`） | 同上 | V1 + bias のみ V3 | 写しの `c_m` から `tanh(c)`、`o` は作り直す。`d_pre_o = g·tanh(c)·o·(1−o)`、`dc = g·o·(1−tanh(c)²)`。x 等の NodeId は親の `nodes[cell].op`（`LstmCell`）から読み、W の `narrow(1,3H,H)` の転置との GEMM |

- 実装は `crates/autodiff/src/create_graph/lstm_cell.rs`。`replay_op`／`build_cgrads`／`validate_ancestors` の腕は `create_graph.rs`、網羅 match の `supports_create_graph` は `tape.rs`（ワイルドカードは足していない）。`overflow` の拒否など共通ヘルパー（`guard_overflow`・`ones_like`）は `rnn_gru_cell.rs` のものを可視性だけ `pub(super)` に上げて再利用した（数値・処理は不変）。
- 再生: `LstmCell` は `Var::lstm_cell` で `(h, c)` を積み `c` を写しにする。`LstmHidden` は `c_m.id + 1` の位置が `Op::LstmHidden { cell: c_m }` で shape が一致することを検査して拾う（違えば型付き `Err(Backward)`）。入口（`validate_ancestors`）でも `LstmHidden.cell` が親テープの範囲内の `Op::LstmCell` を指すことを子テープへ書く前に検査する。
- 子テープへ積む Op は `MatMul`・`Transpose`・`Narrow`・`Concat`・`Add`・`Sub`・`Mul`・`Sigmoid`・`Tanh`・`Sum`・定数 `Leaf` と、写しの `LstmCell`・`LstmHidden`。すべて `supports_create_graph() == true`（閉包性）で、孫テープでも再生できる。
- `is_checkpoint_eligible` は触っていない（両 Op とも `false` のまま）。

### 61.2 設計（§37）からの差・明確化

- **部分幅は `narrow` と `cat` で処理し、`Pad` は使わない**: 1 階の `affine_vjp` は LSTM では W を部分幅（`LstmCell` は 3H 列、`LstmHidden` は H 列）で扱う。`d_pre` を `[B,4H]` へゼロ埋めして全幅の W と掛けると、W の `o` 列に非有限値があるとき `0 × inf = NaN` になり 1 階が触れない列で値が食い違う。そこで dx・dh_prev は W を `narrow` した部分幅と GEMM し、dW・db だけを `cat` でゼロ埋めして全幅へ戻した。`Pad` は §37.11 が再確認を求めているので使っていない。
- **forward 揃えの補正は不要だった（GRU との違い）**: forward の FMA（`c = f.mul_add(c_prev, i·g)`）は `c` の写しが同じカーネルで再生されるので作り直さない。作り直したゲートが forward の payload（`gates_ifg`・`gate_o`）と bit 一致するかを掃引（bias あり／なし × 入力スケール 1e-2〜1e4、B,D,H = 3,4,5）で確かめた（単体 `rebuilt_gates_match_payload_bitwise`）。CPU の既定バックエンドでは全要素が bit 一致したので、GRU のような一次式の補正と FMA 相殺の拒否は入れていない（§37.12 の逸脱なし）。GPU カーネルでの一致は Phase 10 で測る。
- **出力部分集合**: 損失が `c_n` だけに掛かる場合、`LstmHidden` は祖先に無く、子テープには孤立した `LstmHidden` が残るが、到達しないので害はない（統合テストで h のみ・c のみ・両方を確認）。
- **overflow の拒否**: GRU（§58.2）と同じ `guard_overflow`。オペランドは `LstmCell` が x・h_prev・c_prev・W_ih・W_hh・bias、`LstmHidden` が x・h_prev・W・bias。
- Hessian の突合方式と二階の有限性の範囲（`g × scale³ ≤ 1e30`）は §58.2 と同じ（tolerance 定数は変えていない）。

### 61.3 テスト

- `crates/autodiff/tests/create_graph_lstm_cell.rs`: `first_order()` の bit 一致と `cg.grad` の REQ-2 一致（bias なし／あり × (B,D,H) = (1,1,1)・(3,4,5) × 出力 h／c／両方、7 入力すべて）、Hessian の primitive 参照との REQ-2 突合と有限差分突合、`hvp`・`jacfwd` が拒否されないこと、BPTT（重み共有・fan-in の 3 step。出力 3 通り）、`nn::Lstm::forward_seq`（h0・c0 について）、必須ベクトル（飽和ゲート 1e4・1e30、上流 3e38、大きな `c_prev`）を 1 階・`cg.grad`・孫テープの 3 段で、スケール掃引、overflow guard の境界（内側受理・外側は型付き拒否）、`Op::Custom` の fail-closed と拒否後の `child` 空・再試行。
- 単体: `tape.rs` の `lstm_cell_family_supports_create_graph`、`lstm_cell.rs` の push 順序違反の拒否（入口検査・再生の 2 件と正のプローブ）とゲートの bit 一致の掃引。
- facade: `lstm_create_graph_via_facade`（葉 `z: [B,2H]` から `h0`・`c0` を切り出す）、`backward_create_graph` の rustdoc に `h0` の Hessian の doctest。本族の create_graph を拒否する `api_surface.rs` の否定ガードは元から無く、代わりの正ガードは `backward_create_graph_lstm_cell_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` に族 `lstm_cell` の 2 ケース（`lstm_cell_h`・`lstm_cell_c`。`Route::K`・`Judge::Strict`）、`create_graph_lstm_cell_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `lstm_cell_cases_pass_cpu_against_cpu`。形状は B=3・D=4・H=5 で GEMM の k は最大 20（4H）。`should_split_k` は `k/16 >= min_k_tiles16 (=8)` を要するので split-K は発火しない（S3 は `SplitKShapes::Rule` で宣言）。

### 61.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP に触れていない）。`first_order()` は素の `backward` と bit 一致する。`cg.grad` は REQ-2 で一致する（bit 一致は主張しない）。tolerance・baseline・ガードレール閾値は変えない。新しい baseline は作らない。
- GPU では GEMM・pointwise を backend のカーネルで評価するので、契約は REQ-2 とし、bit 一致は主張しない。三階以上、真値が f32 を超える場合は対象外。

### 61.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3856（`<cuda-node>`）・#3858（`<metal-node>`）へ申し送る。ROCm は雛形で `<rocm-node>` も未実測。baseline は作らず、置き場は空のまま。
- スコープ外: GPU 実機 parity の実測と測り方の変更（#3739・§48）、f64 テープの create_graph、非 fused モードの公開、双方向・projection などの新しい variant、facade の公開名の追加、他の B 区分の Op。stacked／packed 系の LSTM API は本 PR のテストで確かめていないため facade の rustdoc では対象として書いていない。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`is_checkpoint_eligible`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 本 PR は `Refs #3796 #3728 #3767 #3719 #3856 #3858`。

## 62. 実装記録（イシュー #3802・親 #3719 系。create_graph の B 区分・`IndexedScatterReduce` の Sum・Mean・Amax・Amin）

### 62.0 位置づけ・承認根拠

- 状態: **一部実装済み**。設計は §41（#3732）、本節はその実装記録。`Prod` mode は §41.11・§41.13 が「区分つき scan 補助（#3803 の ①）の後」と順序を固定しており、本 PR の時点で scan 補助が main に無いため**実装していない**（fail-closed のまま）。これは §41.16 の「3 variant を実装する」承認の範囲の一部を先送りするもので、隠さずここに明記する。受け皿（#3803 へ含めるか、新規 issue か）は所有者判断で、本 PR では起票しない。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。「B 区分は §38〜§44 の推奨どおり」で、§41.16 の 10 点（3 variant を実装、値は V3、Amax／Amin のタイは均等分配、外れる入力は型付きで拒否、非有限は §33 と同じ規則、隣接見本は `Op::Custom`、GPU parity は §48 の S3 方式）も推奨どおり。個別の承認を上乗せして主張しない。
- 節番号: 計画時点で #3801 の PR（#3956）が §60 を使うため、本節は §62（§61 は #3796 の LSTM）。

### 62.1 実装したもの

| mode | d_src（構造） | d_input（構造） | 値 |
|---|---|---|---|
| Sum | `Gather(g)` | `include_self` なら `g`、そうでなければ触れられた位置を `where_cond` で 0 | V3（`scatter_reduce_vjp_host`） |
| Mean | `Gather(g) ⊙ 1/m`（`m = cnt + include_self`） | `include_self` なら `g ⊙ 1/(cnt+1)`（未タッチは係数 1）、そうでなければ触れられた位置を 0 | V3 |
| Amax／Amin | `where_cond(sel, Gather(g) ⊙ 1/max(ties,1), 0)` | `include_self` かつ入力が極値と等しい位置だけ `g ⊙ 1/ties`、他の触れられた位置は 0 | V3 |

- 値はすべて `scatter_reduce_vjp_host`（親の記録値の input・src・index と子テープ上の `g` の実体値）を `push_v3` で載せる。f32 の `Var` 合成は微分を流すためだけで、値は決めない（Mean の `g/m` を f32 のまま使うと、寄与数が 2^24 を超えたとき 1 階の f64 割り算と食い違うため）。
- 未タッチ位置は全 mode で `g` を素通しする。`g.mul(0/1 定数)` は使わず `where_cond` で選ぶ（`inf × 0` を作らない）。
- Amax／Amin の選択マスクは forward の先勝ちではなく **1 階 VJP の規則**（`src[p] == result[q]`、f32 の `==`）をホストで写す。`ties` が 0 になる NaN の結果は勾配 0。分母は `max(ties, 1)` で 0 にしない。
- index の非 dim 軸が input より小さい形状は、`index_cum::scatter_vjp` と同じく gather の前に `g` を narrow する。index／src が空のときは 1 階に揃え、`d_input = g`・`d_src = []`（§41.4 の「全ゼロ」を `d_input` をゼロにする意味に読まない）。
- 実装は `crates/autodiff/src/create_graph/scatter_reduce.rs`（新規。§41.4 の仮名 `create_graph_index_cum_b.rs` は #3803 と共有の名前なので使わず、本イシュー専用の名前にした）。`create_graph.rs` の `validate_ancestors`／`replay_op`／`build_cgrads` に腕を足した。`replay` は公開の `indexed_update_ops::scatter_reduce` へ委譲し、forward の検証を迂回しない。
- `Op::supports_create_graph`（`tape.rs`）は `IndexedScatterReduce` を網羅 match の false 側から外し、payload 判定の腕 `Op::IndexedScatterReduce { mode, .. }` にした（`VectorNorm` の前例）。`Prod` と `#[non_exhaustive]` の未知 mode は false。
- `tensor-core` の `ScatterReduceLayout::positions` を `pub` にした（追加のみ。既存関数の挙動は不変）。autodiff 側が 1 階 VJP と同じ位置規則でマスク・寄与数を作るため。
- 1 階の VJP（`grad.rs` の腕と `scatter_reduce_vjp_host` の本体）・forward・`Tape::backward` は変えていない。

### 62.2 fail-closed・総括判定（§41.12）

- 子テープへ書く前（`validate_ancestors`）: 未知 mode、`Prod`（`supports_create_graph` が先に拒否する）、input／src の値に `±inf` を含むものを `AutodiffError::Backward` で拒否する。NaN は伝播させる（§33.14）。
- cgrad 構築時: 上流 `g` が非有限、または `max|g| ≥ STAGE_BOUND_GUARD` なら拒否する。構造の各段は `|g|` 以下（係数は 0/1 か `1/n`）なので、この判定だけで足りる。拒否時は `backward_create_graph` のロールバックで `child` が空に戻り、同じ `child` で再試行できる。
- 判定順・網羅 match・「未知 variant は false」は弱めていない。本番経路で `unwrap`／`expect` を使っていない。

### 62.3 テスト

- `crates/autodiff/tests/create_graph_scatter_reduce.rs`（CI）: 1 階・`cg.grad` が素の `backward` と bit 一致（4 mode × `include_self` × 重複索引 × 非末尾 dim × index の非 dim 軸が小さい形状 × input 側・src 側・結合）、Hessian の有限差分突合、未タッチ位置の曲率の素通し、`jvp_create_graph` の独立参照突合、`scatter_reduce_extremum_ties_follow_first_order_rule`（タイの均等分配）、NaN の結果の勾配 0 と二階の有限性、寄与数が大きい Mean、`±inf` 入力・`Prod` の拒否（`child` が空）、非有限・過大な上流の拒否と再試行、空の index。
- 反転・差し替え: `tape.rs` の `index_cumulative_family_supports_create_graph`（4 mode は supported、`Prod` は rejected）、`tests/indexed_update_parity.rs` の `create_graph_is_a_typed_error_not_a_panic` を `create_graph_accepts_sum_mean_amax_amin_and_rejects_prod_typed` へ、`tests/create_graph.rs` のコメント。
- 単体: `scatter_reduce.rs` の `masks_agree_with_first_order_vjp`（ホストで作るマスク・係数が `scatter_reduce_vjp_host` と整合）、`replay_matches_forward`。
- facade: `scatter_reduce_{sum,mean,amax}_create_graph_via_facade`、`backward_create_graph` の rustdoc に `Mean` の HVP の doctest、正ガード `backward_create_graph_scatter_reduce_usage_doctest_is_present_and_compiled`（この Op の create_graph を拒否する否定ガードも保留 doctest ガードも元から無かったため、反転ではなく新設。存在しない needle を課すと違反が返る自己テスト付き。`IndexedUpdateOpsHoldDoctestGuard` は公開面の保留で無関係のため不変）。
- GPU parity: `create_graph_gpu_parity.rs` に族 `scatter_reduce` の 4 ケース（`Route::H`・`Judge::Strict`・`SplitKShapes::NoMatMul`）、`create_graph_scatter_reduce_{cuda,metal}_matches_cpu`（`#[ignore]`）と CPU 同士の自己検査を登録した。

### 62.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一。`cg.grad` は V3 なので CPU（naive）で 1 階と bit 一致。REQ-2 の統一複合判定・`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`・baseline・ガードレール閾値は変えない。新しい baseline は作らない。FMA 契約には触れない。
- 保証範囲は §27.3 と同じ（総括判定を通った入力で、seed の各要素の絶対値が 1 以下のとき。三階以上は対象外）。Amax／Amin のタイの点は微分不能で、二階は均等分配の劣勾配に従う（有限差分では検証しない）。

### 62.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。`indexed_scatter_reduce` は CUDA・Metal・ROCm で override されておらずホストへフォールバックする（経路区分 H）。
- スコープ外: `Prod` mode（#3803 の scan 補助待ち）、`Cumprod`・`Logcumsumexp`（#3803）、GPU 実機 parity の実測、GPU カーネルの新設、f64 テープの create_graph、三階以上の保証。
- 変えていないもの: 1 階の VJP の式・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開名。`unsafe` は追加していない。

## 63. 実装記録（イシュー #3804・親 #3719 系。create_graph の B 区分・`Stft`・`Istft`）

### 63.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §42（#3733）で、本節はその実装記録。節番号は、open PR #3957（#3802）が §61 を書いており rebase 後に §62 になる見込みのため、衝突を避けて §63 を取った（rebase 時に再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。「B 区分: Op ごとの範囲の絞り込みを含め、§38〜§44 の推奨どおり実装する」とあり、§31.5 の 3 は「§42 で扱う」。`Stft`・`Istft` を対象外にする回答は無い。§42.14 の 6 点（2 Op とも実装・案 A・新しい数値判定を置かない・`StftPadMode` の未知 variant は検査しない・GPU の forward はホストのまま・GPU parity は §48）も推奨どおりで、個別の承認を上乗せして主張しない。

### 63.1 実装したもの

| 対象 | cgrad | 方式 |
|---|---|---|
| `Stft` | `dx = StftAdjoint(g)` | 随伴 Op 1 ノード。値は `fft::stft_vjp_host`（1 階 VJP と同一関数） |
| `Istft` | `dX = IstftAdjoint(g)` | 同上。値は `fft::istft_vjp_host` |
| `StftAdjoint`（内部） | `dg = stft(up)` | `fft_ops::stft_from_resolved`（子テープの backend override を通る） |
| `IstftAdjoint`（内部） | `dg = istft(up)` | `fft_ops::istft_from_resolved` |

- 内部 Op `StftAdjoint`・`IstftAdjoint` は `pub(crate)` で、公開名の追加も §21.2 の 123 件の数えへの追加もない。`supports_create_graph() == true`、`is_checkpoint_eligible() == false`、`for_each_input` は `input` の 1 件。網羅 match 6 か所（`tape.rs` の 3 関数、`grad.rs` の VJP、`create_graph.rs` の `replay_op`・`build_cgrads`）にワイルドカードは足していない。
- `fft_ops.rs` の `stft`・`istft` の後半を `stft_from_resolved`・`istft_from_resolved` に切り出した（式・評価順・呼び出し回数は不変。layout を再計算するが純関数で値は変わらない）。`istft_from_resolved` は NOLA 検査をバックエンド呼び出しより前に置き、再生経路でも迂回しない。再生で公開の `Var::stft` を使わないのは、`win_length` から窓を再解決するため、解決済みの窓（長さ `n_fft`）を渡すと失敗するから。
- 実装は `crates/autodiff/src/create_graph/stft.rs`。`validate_ancestors` が 4 Op の layout・窓長・NOLA・入力 shape の整合を子テープへ書く前に検査し、違反は型付き `Err(Backward)` で `child` は空のまま。

### 63.2 設計（§42）からの差・明確化

- **行番号**: §42 の `file:line` は `839a88f6d` 時点の値で、実装前に引き直した。
- **`stft_adjoint_var`・`istft_adjoint_var` に出力 shape の引数を足した**: 信号長はフレーム数から一意に決まらない（`T = 1 + (L_pad − n_fft)/hop`）ため、呼び出し側が親ノードの shape（`replay_op` ではノード自身の shape）を渡す。
- **`IstftAdjoint` の `params`**: 対応する `Op::Istft` と同じ値（`onesided` が `None` のままでよい）。出力〈スペクトル〉shape から `istft_layout` を再構築すると同じ解決結果になるため、解決済みの値へ置き換えていない。
- **正ガードの方式**: 本族の create_graph を拒否する否定ガードは `api_surface.rs` に元から無かった（§42.1）ので、#3797 の前例どおり facade の doctest の実在を固定する正ガード `backward_create_graph_stft_family_usage_doctest_is_present_and_compiled` を足した（存在しない needle を課すと違反が返る自己テスト付き）。`FftOpsHoldDoctestGuard` 系は公開名の保留で無関係のため変えていない。
- **関数名の制約**: `api_surface.rs` の関数名インベントリが数える名前（`stft`・`istft`・`dot` 等）と完全一致する `fn` を宣言しない（`*_from_resolved`・`*_adjoint_var`・テストの `inner_prod` と命名）。
- **GPU parity のテスト名**: §42.4 の仮名（`..._parity`）は、既存の命名規則に合わせて `create_graph_stft_family_{cuda,metal}_matches_cpu` とした。

### 63.3 テスト

- `crates/autodiff/tests/create_graph_stft.rs`（CI）: `stft_family_first_order_bit_identical_and_cgrad_req2`（center〈Reflect／Constant〉・normalized・onesided・rank 1／2・短い窓・hop が割り切れない場合 × 二次形式／`tanh`）、`istft_family_first_order_and_hessian_match`（`length` の短縮・延長・`onesided = Some(false)`・batch）、`stft_istft_roundtrip_second_order_matches_direct`、`stft_family_x_flows_to_stft_and_nonlinear_branch`、`stft_family_cgrad_bit_identical_for_linear_upstream`、`stft_family_jvp_create_graph_matches_central_difference`、`stft_family_nonfinite_propagates_like_first_order`、`stft_family_large_upstream_matches_first_order`、`istft_zero_padded_tail_and_upper_bins_have_zero_second_order`、`stft_family_neighbouring_unsupported_op_stays_fail_closed`（隣接 Op の見本は `Cholesky`）、`stft_family_child_replay_uses_backend_override`。Hessian は `Tape::backward` の 5 点中央差分（`create_graph` を経由しない独立経路）と REQ-2 で突合する。`onesided = Some(false)` と batch 付きの `istft` の `tanh` 損失は、f32 の中央差分雑音が小さな Hessian 成分で REQ-2 の相対側を超えるため二次形式（厳密）だけで突合した（判定式・tolerance は変えていない）。
- 単体: `create_graph/stft.rs` の `stft_family_adjoint_ops_are_mutually_adjoint`・`istft_family_adjoint_ops_are_mutually_adjoint`（`⟨S x, y⟩ = ⟨x, Sᵀ y⟩`）、`tape.rs` の `stft_family_supports_create_graph`。
- 反転した既存テスト: `tests/create_graph_linalg_fft.rs` の fail-closed の固定を 15 件から 13 件へ（`stft`・`istft` を外した）。それ以外の既存テストは無変更で通る。
- facade: `{stft,istft}_create_graph_via_facade`（`grad_exact = false`。二次形式の損失）、`backward_create_graph` の rustdoc に矩形窓・`hop = n_fft` の `stft` の `H v = 8 v` の doctest。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `stft_family` の 2 ケース（`stft_family_stft`・`stft_family_istft`。`Route::H`・`Judge::Strict`・`NoMatMul`）、`create_graph_stft_family_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `stft_family_cases_pass_cpu_against_cpu`。

### 63.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致する。`cg.grad` は REQ-2 で一致し、線形な上流では CPU で 1 階と bit 一致した。新しい数値判定（適用判定・S1）は置かない。tolerance・baseline・ガードレール閾値は変えない。新しい baseline は作らない。
- 窓は非追跡で、窓への勾配は流れない（`docs/autodiff-fft-ops-decision.md` §13）。三階以上と、真値が f32 を超える場合は保証外。
- 随伴 Op はホスト計算。`fft_stft`・`fft_istft` は CUDA・Metal・ROCm で override されておらずホストへフォールバックする。

### 63.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。
- スコープ外: 窓への勾配、GPU の STFT カーネル、O(n log n) 化、GPU 実機 parity の実測と測り方の変更（§48）、f64 テープの create_graph、他の B 区分・C 区分の Op、facade の公開名の追加。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 追跡表の項目 4 は「保留」のまま（`Cholesky` 等の他 Op が残るため）。

## 65. 実装記録（イシュー #3805・親 #3719 系。create_graph の B 区分・`Cholesky`・`Pinv`・`Lstsq`）

### 65.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §43（#3734）で、本節はその実装記録。節番号は、main が §63 まで使い、open PR #3959（#3803）が §64 を使うため §65 を取った（rebase 時に、兄弟の #3806 などと衝突していないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。「B 区分: Op ごとの範囲の絞り込みを含め、§38〜§44 の推奨どおり実装する」とあり、`Pinv`・`Lstsq` は打ち切りなしだけを実装する推奨（§43.0）に当たる。`Cholesky`・`Pinv`・`Lstsq` を対象外にする回答は無い。これ以上の承認は主張しない。

### 65.1 実装したもの

| 対象 | cgrad | 方式 |
|---|---|---|
| `Cholesky` | `dA = 0.5 (S + Sᵀ)` | V3 + f32 構造。`Φ = tril(Lᵀ g) ⊙ W`、`Y = solve(Lᵀ, Φ)`、`S = solve(Lᵀ, Yᵀ)ᵀ`。値は `cholesky_vjp` |
| `Pinv`（打ち切りなしだけ） | 向き別の `gA`（下記） | V3 + f32 構造。値は `pinv_vjp` |
| `Lstsq`（同上） | `gB = Pᵀ gX`、`gA` は `G = gX Bᵀ` の `Pinv` 構造 | V3 + f32 構造。子テープへ `P = pinv(A)` を新しく積む。値は `lstsq_vjp` の `(ga, gb)` |

- 再生は公開メソッドへの自己再生（`cholesky()`・`pinv(Some(rcond))`・`lstsq(b, Some(rcond))`）。`supports_create_graph` は 3 Op を `true` 側へ移した（`Pinv` を `Lstsq` と同じ PR で有効化したので閉包性は保たれる）。網羅 match にワイルドカードは足していない。
- `Pinv` の構造は **長辺側の `m×m`（`n×n`）を作らない結合順**。縦長（`m > n`。`PA ≡ I_n` なので第 3 項が落ちる）は `T1 = Pᵀ (G Pᵀ)`、`M = Gᵀ (P Pᵀ)`、`gA = (M − A (P M)) − T1`。横長（`m < n`。`AP ≡ I_m` で第 2 項が落ちる）は `T1 = (Pᵀ G) Pᵀ`、`M = (Pᵀ P) Gᵀ`、`gA = (M − (M P) A) − T1`。正方は `gA = −Pᵀ (G Pᵀ)`。
- 実装は `crates/autodiff/src/create_graph/linalg_cholesky_pinv.rs`。判定用の共有ヘルパー（`stage_ok`・`rounding_ok`・`mm` など）は `linalg_fft.rs` で `pub(super)` にした（本体は不変）。`eval/linalg.rs` では `truncated_svd_rank` を `pub(crate)` にし、f64 の特異値と擬似逆行列を返す読み取り専用の `singular_values_and_pinv_f64` を足した（既存関数の挙動と数値は不変）。
- 総括判定（`guard_cholesky`・`guard_pinv`・`guard_lstsq`）は `build_cgrads` の中で構造を積む前に呼ぶ。外れる入力は `Err(Backward)` で、呼び出し側のロールバックにより `child` は空に戻る。

### 65.2 設計（§43）からの差・明確化

- **行番号**: §43 の `file:line` は基準時点の値で、実装前に引き直した。
- **Cholesky の上三角マスク**: §43.10 の `where_cond` と同じく、`Var::where_cond` で上三角を定数 0 に置換する（0 定数との `Mul` は `inf·0 = NaN` を生むため使わない）。対角 0.5 倍は定数 `W`（下三角と対角以外は 1）との `Mul`。
- **`Pinv` の第 1 項の結合順**: §43.10 は第 2・3 項の順だけを書いていたが、縦長では `Pᵀ G` も `m×m` になるため、向きごとに第 1 項も結合順を変えた（縦長は `Pᵀ (G Pᵀ)`、横長は `(Pᵀ G) Pᵀ`）。f64 の判定側（`pinv_struct_check`）も同じ結合順で、`m×m` を確保しない。
- **rcond の閾値付近の式**（§43.10・論点 6）: `rank == min(m,n)` のうえで、どの特異値 `σ_i` も `[σmax·prev_f32(rcond), σmax·next_f32(rcond)]` に入らないことを要求する。`prev_f32`・`next_f32` は f32 の隣接値（ビット列 ±1）で、新しい tolerance 定数は作らない。`rcond = 0` は下限を 0 とする。
- **二階の上界の冪**: `Cholesky` は因子 `n·max|L⁻¹|`・`n·max|L|`、`Pinv`・`Lstsq` は `max(m,n)·max|P|`・`max(m,n)·max|A|` を使い、冪はいずれも 4（`Inv` の `guard_inv` と同型の保守的な値）、`extra` は `max|g|`（下限 1）。閾値 `STAGE_BOUND_GUARD` は不変。
- **判定の位置**: guard は `Inv` の前例と同じく `build_cgrads` の中（構造を積む前）で呼ぶ。
- **差し替えた既存テスト**（§43.4）: `tests/create_graph_linalg_fft.rs` の fail-closed の固定を 13 件から 10 件へ（`cholesky`・`pinv`・`lstsq` を外した。`matrix_norm`・`slogdet.sign`・`matrix_rank` は #3806 の分として残した）、untracked 部分木の見本を `cholesky` から `Op::Custom` へ、`tests/create_graph_stft.rs` の隣接見本を `cholesky` から `Op::Custom` へ、`tape.rs` の `linalg_fft_family_supports_create_graph` の unsupported 配列から `Cholesky`・`Pinv` を外し、RNN／LSTM 族の単体テストの隣接見本を `Op::OneHot`（非微分）へ替えた。
- **関数名の制約**: `api_surface.rs` の関数名インベントリ（`LINALG_OPS_FN_NAMES`）と完全一致する `fn` を宣言しない（`pinv_struct`・`pinv_cgrad`・`guard_pinv` と命名）。

### 65.3 テスト

- `crates/autodiff/tests/create_graph_linalg_cholesky_pinv_lstsq.rs`（CI）: Hessian と 5 点中央差分の突合（`cholesky_hessian_matches_finite_difference`〈`A = (X+Xᵀ)/2 + cI`〉、`pinv_hessian_matches_finite_difference`〈縦長・横長・正方〉、`lstsq_mixed_second_derivatives`〈A・B の混合〉）、`cholesky_upper_triangle_upstream_has_zero_gradient`、`linalg_cpl_jvp_create_graph_matches_central_difference`、`linalg_cpl_cg_grad_bit_identical_for_linear_upstream`、拒否（`pinv_lstsq_truncation_rejected_child_empty_and_retry`〈打ち切り・rank 落ち・閾値付近〉、`linalg_cpl_unsafe_inputs_rejected_child_empty_and_retry`〈悪条件の Cholesky・`g = ±3e38`・cond の大きい Pinv〉）、`pinv_cgrad_does_not_materialize_m_by_m`（`[100000,1]`）、`linalg_cpl_neighbouring_unsupported_op_stays_fail_closed`。
- 単体: `create_graph/linalg_cholesky_pinv.rs` の `pinv_cgrad_has_no_long_side_square_node`（子テープの全ノードに長辺側の正方行列がない）、`tape.rs` の `linalg_cholesky_pinv_lstsq_supports_create_graph`。
- facade: `{cholesky,pinv,lstsq}_create_graph_via_facade`、`pinv_truncated_is_rejected_via_facade`、`backward_create_graph` の rustdoc に 1×1 の `cholesky`・`pinv` の閉形式の二階の doctest、正ガード `backward_create_graph_linalg_cholesky_pinv_lstsq_usage_doctest_is_present_and_compiled`（`api_surface.rs`。存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `linalg_cholesky_pinv_lstsq` の 4 ケース（`linalg_cholesky`・`linalg_pinv_tall`・`linalg_pinv_wide`・`linalg_lstsq`。`Route::H`・`Judge::Strict`・`Listed`〈`k < 128` の小形状で split-K を発火させない〉。Q5 は打ち切りありの `pinv` の拒否）、`create_graph_linalg_cholesky_pinv_lstsq_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `linalg_cholesky_pinv_lstsq_cases_pass_cpu_against_cpu`。

### 65.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致する。値は V3 なので `cg.grad` も CPU で 1 階と bit 一致する（線形な上流で確認）。tolerance・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約は変えない。新しい baseline・定数は作らない。
- 保証範囲は、総括判定を通った入力で、seed の各要素の絶対値が 1 以下の二階と孫テープまで。三階以上、打ち切りあり・rank 落ち・閾値付近の `Pinv`・`Lstsq` の二階（`docs/autodiff-linalg-ops-decision.md` §8 のスコープ外課題）、真値が f32 を超える場合は保証外。

### 65.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。`linalg_*` は backend-cpu だけが実装し、CUDA・Metal はホストの `eval::linalg` へフォールバックする（新しいカーネルは作らない）。
- スコープ外: `SlogdetSign`・`MatrixRank`・`MatrixNorm`（#3806）、分解系（`Qr*`・`Svd*`・`Eigh*`。#3807・#3808）、打ち切りありの `Pinv`・`Lstsq` の二階、f64 テープの create_graph（#3722）、GPU 実機 parity の実測と測り方の変更（§48）、facade の公開名の追加。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 追跡表の項目 4 は「保留」のまま（`MatrixNorm` 等の他 Op が残るため）。

## 66. 実装記録（イシュー #3806・親 #3719 系。create_graph の B 区分・`MatrixNorm`・`SlogdetSign`・`MatrixRank`）

### 66.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §43（#3734）で、本節はその実装記録。節番号は、main が §65 まで使うため §66 を取った（rebase 時に、兄弟の #3807・#3808 などと衝突していないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。「B 区分: Op ごとの範囲の絞り込みを含め、§38〜§44 の推奨どおり実装する」とあり、`MatrixNorm` を `Fro`・`One`・`Inf` に絞る推奨（§43.0）に当たる。`SlogdetSign`・`MatrixRank` を対象外にする回答は無い。これ以上の承認は主張しない。

### 66.1 実装したもの

| 対象 | cgrad | 方式 |
|---|---|---|
| `SlogdetSign` | 入力 shape のゼロ定数 | 1 階 VJP が恒等ゼロ。`accumulate` は省かない（1 階の `Some(zeros)` と揃える）。非有限の上流 `g` も受理（`g·0` を作らない） |
| `MatrixRank` | 同上 | 同上。入口検査で rank 一定性を確かめる（66.2） |
| `MatrixNorm(Fro)` | `g · A / ‖A‖_F` | V3 + S1。全要素を 1 レーンとする L2 の構造を `stat_varnorm` から再利用する（`StatKind::MatrixFro`）。値は `matrix_norm_vjp(Fro)` |
| `MatrixNorm(One)`・`MatrixNorm(Inf)` | `g · S` | V3。値は `matrix_norm_vjp`。構造は `g_b ⊙ S`（`S = matrix_norm_vjp(A, ord, 1)` の符号定数）。A に関する二階は 0 で、`g` を経由する分だけが残る |
| `MatrixNorm(Nuc)`・`MatrixNorm(Spectral)` | — | 拒否のまま（SVD の多出力に依存） |

- 再生は公開メソッドへの自己再生（`matrix_norm(ord)`・`slogdet()?.sign`・`matrix_rank(Some(rcond))`）。`SlogdetSign` は `slogdet` を重複して再生する（値は決定的で一致し、未使用ノードはどの根からも到達しない。§43 論点 8）。`supports_create_graph` は `SlogdetSign`・`MatrixRank` を `true` 側へ移し、`MatrixNorm` は `ord` による payload 判定（`Fro`・`One`・`Inf` だけ `true`、`#[non_exhaustive]` の未知 `ord` は `false`）にした。外側の網羅 match にワイルドカードは足していない。
- 実装は `crates/autodiff/src/create_graph/linalg_norm_rank.rs` と `stat_varnorm.rs`（`MatrixFro` と入口検査の `MatrixNorm` 腕）。`linalg_cholesky_pinv.rs` の `prev_f32`・`next_f32` を `pub(super)` にした（挙動は不変）。`eval/linalg.rs` は変更していない。

### 66.2 設計（§43）からの差・明確化

- **`One`・`Inf` は V3 に決めた**（§43.10 の併記案のうちホスト VJP を V3 で結合する案）。先勝ちのタイ・`sign(0) = 0`・`g < 0` での `-0` まで構造上 1 階と bit 一致するため。構造の符号定数 `S` は、同じ `matrix_norm_vjp` を `g = 1` で呼んで得る（選択ロジックを複製しない）。上流 `g` に非有限要素があれば拒否する。
- **`MatrixRank` の rcond の閾値付近の判定は「rank 一定性」にした**。`prev_f32(rcond)`・`rcond`・`next_f32(rcond)` で数え直した rank と、親の記録値がすべて一致することを要求する（`validate_ancestors` の入口で、子テープへ書く前）。`Pinv` の「特異値が `[σmax·prev, σmax·next]` に入るか」の包含判定をそのまま当てると、零行列（`σmax = 0`）や `rcond = 0` で `σ = 0` を持つ入力まで拒否してしまうため。新しい tolerance・閾値定数は作らない。
- **`Fro` の `1e-38` と巨大な上流**: 二階の上界（約 `1/‖A‖`）が `STAGE_BOUND_GUARD`（2^125）を超えるため `Err(Backward)` で拒否される（`child` は空）。`|g| = 3e38` も `q·g` などの段が 2^125 以上になり拒否される。受理されるのは `1e30`・良条件の入力（`g = 1`）、零行列、NaN（上流の大きさによらない）。§43.4 の「有限」という推測は実測で置き換え、実測結果を `matrix_norm_fro_mandatory_vectors_three_stages` が固定する。`STAGE_BOUND_GUARD` は変えない。
- **ord と ±inf の入口検査**は `validate_stat_varnorm` の腕に足した（`Fro`・`One`・`Inf` は L2 と同じ ±inf 拒否、それ以外の `ord` は拒否。`supports_create_graph` の false との二重防御）。
- **差し替えた既存テスト**（§43.4）: `tests/create_graph_linalg_fft.rs` の fail-closed の固定を 10 件から 9 件へ（`matrix_norm`〈Fro〉・`slogdet.sign`・`matrix_rank` を外し、`matrix_norm` の `Nuc`・`Spectral` を足した）、`tape.rs` の `linalg_fft_family_supports_create_graph` の unsupported 配列、統計縮約・選択縮約の単体テストの隣接見本（`MatrixNorm(Fro)`）を非微分の `Op::OneHot`／`Op::Custom` へ替えた。
- **関数名の制約**: `api_surface.rs` の `LINALG_OPS_FN_NAMES` と完全一致する `fn` を宣言しない（`zero_cgrad`・`one_inf_cgrad`・`validate_matrix_rank` と命名）。

### 66.3 テスト

- `crates/autodiff/tests/create_graph_linalg_norm_rank.rs`（CI）: 1 階の bit 同一と `cg.grad`（`linalg_nr_first_order_bit_identical_and_cgrad`）、Hessian と 5 点中央差分の突合（`matrix_norm_slogdet_rank_hessian_matches_finite_difference`。`One`・`Inf` は `tanh` を噛ませる）、ゼロ cgrad と非有限の上流（`slogdet_sign_and_matrix_rank_zero_cgrad`・`..._accept_non_finite_upstream`）、`MatrixRank` の閾値付近（`matrix_rank_threshold_near_rejected_child_empty_and_retry`。零行列・`rcond = 0` は受理）、`One`・`Inf` のタイと `-0`（`matrix_norm_one_inf_tie_follows_first_order`）、空行列（`matrix_norm_empty_input_returns_empty_gradient`）、`Fro` の必須ベクトル（`matrix_norm_fro_mandatory_vectors_three_stages`）、拒否（`matrix_norm_rejects_inf_input_nuc_spectral_child_empty`・`matrix_norm_one_inf_reject_non_finite_upstream`）、孫テープ（`linalg_nr_grandchild_replay_matches_directional_derivative`）、隣接 Op（`linalg_nr_neighbouring_unsupported_op_stays_fail_closed`）。
- 単体: `create_graph/linalg_norm_rank.rs` の rank 一定性判定、`tape.rs` の `linalg_norm_rank_supports_create_graph`。
- facade: `{matrix_norm,slogdet_sign,matrix_rank}_create_graph_via_facade`、`matrix_norm_nuc_is_rejected_via_facade`、`backward_create_graph` の rustdoc に 1×1 の `matrix_norm(Fro)`・`slogdet` の二階 0 の doctest、正ガード `backward_create_graph_linalg_norm_rank_usage_doctest_is_present_and_compiled`（`api_surface.rs`。存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `linalg_norm_rank` の 5 ケース（`linalg_matrix_norm_{fro,one,inf}`・`linalg_slogdet_sign`・`linalg_matrix_rank`。`Route::H`・`Judge::Strict`・`NoMatMul`。Q5 は `Nuc` の拒否）、`create_graph_linalg_norm_rank_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `linalg_norm_rank_cases_pass_cpu_against_cpu`。

### 66.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致し、値は V3／ゼロ定数なので `cg.grad` も CPU で 1 階と bit 一致する。tolerance・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約は変えない。新しい baseline・定数は作らない。
- 保証範囲は、拒否条件を通った入力で、二階と孫テープまで（有限差分と REQ-2 判定で一致）。三階以上、`Nuc`・`Spectral`、真値が f32 を超える場合は保証外。

### 66.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。`linalg_*` は backend-cpu だけが実装し、CUDA・Metal はホストの `eval::linalg` へフォールバックする（新しいカーネルは作らない）。
- スコープ外: `MatrixNorm` の `Nuc`・`Spectral`（拒否のまま。再評価の起票は所有者が承認済みの「§44 点 11」だが未起票）、分解系（`Qr*`・`Svd*`・`Eigh*`。#3807・#3808）、`Cumprod`・`Logcumsumexp`（#3803）、f64 テープの create_graph（#3722）、GPU 実機 parity の実測と測り方の変更（§48）、facade の公開名の追加。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`eval/linalg.rs`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 追跡表の項目 4 は「保留」のまま（`Qr*`・`Svd*`・`Eigh*` が残るため）。

## 67. 実装記録（イシュー #3807・親 #3719 系。create_graph の B 区分・`QrQ`・`QrR`）

### 67.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §44（#3735）で、本節はその実装記録。節番号は、main が §66 まで使うため §67 を取った（rebase 時に、兄弟の #3808 などと衝突していないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。書かれているのは次の 3 点で、これ以上の承認は主張しない。
  - 「B 区分: §38〜§44 の推奨どおり実装する」
  - 「QR は m≥n だけを実装する（§44.14）」
  - 「§44 点 4: 相対判定の定数は新設しない」

### 67.1 実装したもの

| 対象 | cgrad | 方式 |
|---|---|---|
| `QrQ`（`dR = 0` の部分寄与） | `M = −gᵀQ`、`C = copyltu(M)`、`dA = (g + Q C) R⁻ᵀ` | V3 + f32 構造。値は 1 階と同じ `eval::linalg::qr_vjp` |
| `QrR`（`dQ = 0` の部分寄与） | `M = R gᵀ`、`C = copyltu(M)`、`dA = (Q C) R⁻ᵀ` | 同上 |

- 再生は公開メソッド `Var::qr` への自己再生。`replay_op` には親 `NodeId` が渡らないため、`build_mirror` 段 2 で `QrQ`／`QrR` だけを専用の `decomp::replay_qr` へ振り分ける（`lstm_cell` の前例と同形）。`qr()` は 1 回しか呼ばない。`QrQ` が先に再生されていれば `QrR` はその隣接ノード（`id + 1`）から導く。
- 兄弟は push 順序契約で取る（`Var::qr` は `QrQ` → `QrR` を連続で積む）。`decomp::sibling_of` が子テープ上の隣接ノードの Op と `input` を検査して返す（#3808 の `Svd*`・`Eigh*` も再利用する想定）。payload（`QrQ.r`・`QrR.q`）は値（V3）にだけ使い、構造には使わない。
- 部分寄与はノードごとに別々に計算し、`accumulate` が逆祖先順で合算する（まとめて 1 回で計算すると丸めが変わるため。§44.5）。
- 構造の MatMul は `matmul_fp32_strict`（§14a）。`copyltu` は上三角の bool マスクを `where_cond` に渡して作る（0 定数との `Mul` は `inf·0 = NaN` になるため使わない）。`m×m` を作らない結合順で、`gᵀQ`・`R gᵀ` は `n×n`、`Q C` は `m×n`。
- `supports_create_graph` は `QrQ`・`QrR` を同時に `true` 側へ移した（外側の網羅 match にワイルドカードは足していない）。実装は `crates/autodiff/src/create_graph/decomp.rs`。

### 67.2 設計（§44）からの差・明確化

- **入口検査 `check_qr_pair`**（`validate_ancestors`。子テープへ書く前）: push 順序契約（`QrQ@id` なら `id + 1` が `QrR` で同じ `input`）、因子の整合（`QrQ.r` が `QrR` の記録値と、`QrR.q` が `QrQ` の記録値と bit 一致）、横長（`m < n`）、空分解（`n == 0`）、rank 落ち（`R` の対角が 0、または f64 で特異）を拒否する。これで `qr_vjp` の `InvalidArgument` 経路は事前に閉じ、拒否は常に `Err(Backward)` になる（1 階の `backward` 単体では横長が `InvalidArgument` になるのと対照的）。
- **総括判定 `guard_qr`**（§44.12）: f64 参照で `M`・`C`・`inner`・`R⁻¹`・`dA` を求め、`g` の非有限、`all_stage_ok` 外れ、`rounding_ok`（桁落ち）、`second_order_ok` 外れを拒否する。新しい定数は作らない。
  - 二階の上界: 因子は `n·max|R⁻¹|`・`n·max|R|`・`m·max|Q|`、冪 4、`extra = max(max|g|, 1)`（`guard_cholesky` と同じ保守的な値）。
  - 積和の段長 `terms`: `QrQ` は `m + 2n`（`gᵀQ` の縮約が長さ `m`）、`QrR` は `3n`。`QrR` に `m` を入れると `[100000,1]` が正当な入力でも拒否されるため分けた。
- **差し替えた既存テスト**: `tests/create_graph_linalg_fft.rs` の fail-closed 固定を 9 件から 7 件へ（`qr.q`・`qr.r` を外した）。`tape.rs` の `linalg_fft_family_supports_create_graph` の unsupported 見本を `QrQ` から `SvdU` へ替えた（#3808 で対象化されたら再度差し替える。§44.14 点 12 の第一候補は `Op::Custom` だが、単体テストで組みにくいため、この時点で `false` の `SvdU` にした）。
- **関数名の制約**: `api_surface.rs` の `LINALG_OPS_FN_NAMES` と完全一致する `fn` を宣言しない（`check_qr_pair`・`replay_qr`・`guard_qr`・`qr_cgrad` と命名）。

### 67.3 テスト

- `crates/autodiff/tests/create_graph_decomp.rs`（CI。#3808 が追記する置き場）
  - Hessian と 5 点中央差分の突合（`qr_hessian_matches_finite_difference`。縦長 `[4,2]`・`[3,2]` と正方 `[3,3]`、損失は Q だけ・R だけ・両方）
  - 1 階の bit 同一と `cg.grad`（`qr_cg_grad_bit_identical_for_linear_upstream`）、`jvp_create_graph`（`qr_jvp_create_graph_matches_central_difference`）、孫テープ（`check_all_h` 内）
  - 拒否: rank 落ち・横長・空行列（`qr_degenerate_inputs_rejected_child_empty_and_retry`）、横長の 1 階と create_graph の対照（`qr_wide_first_order_errs_but_create_graph_is_backward_err`）、巨大な上流 `±3e38`・悪条件（`qr_unsafe_inputs_rejected_child_empty`）
  - 受理域（`1e-3`〜`1e3`）で 3 段とも有限（`qr_moderate_scales_accepted_and_finite`）。必須ベクトル（§44.5）の実測は、スケール `1e20`・`1e-20` が全損失で拒否（二階の上界または段の overflow／ゼロ化域）、`g = ±3e38` も拒否。決定的に固定した（`qr_extreme_scales_mandatory_vectors`）。
  - `[100000,1]`（`qr_cgrad_does_not_materialize_m_by_m`）、隣接 Op（`Op::Custom`・`svd`）の fail-closed（`qr_neighbouring_unsupported_op_stays_fail_closed`）
- 単体: `decomp.rs` の push 順序契約違反 3 通り（隙間・別 input・孤立した `QrR`）の入口拒否と `child` が空のまま、`qr()` が 1 回だけであること、子テープに `m×m` のノードが無いこと。`tape.rs` の `qr_family_supports_create_graph`。
- facade: `qr_create_graph_via_facade`・`qr_wide_is_rejected_via_facade`、`backward_create_graph` の rustdoc に 2×1 の閉形式（1 階 `(0.6, 0.8)`・2 階 `(0.032, −0.024)`）と横長の拒否を示す doctest、正ガード `backward_create_graph_linalg_qr_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `linalg_qr` の 2 ケース（`linalg_qr_tall`・`linalg_qr_square`。`Route::H`・`Judge::Strict`・MatMul の形状を列挙。Q5 は横長の拒否）、`create_graph_linalg_qr_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `linalg_qr_cases_pass_cpu_against_cpu`。

### 67.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致し、値は V3 なので `cg.grad` も CPU で 1 階と bit 一致する。tolerance・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約は変えない。新しい baseline・定数は作らない。
- 保証範囲は、総括判定を通った入力で、seed の各要素の絶対値が 1 以下の二階と孫テープまで（有限差分と REQ-2 判定で一致）。三階以上、横長、rank 落ち、真値が f32 を超える場合は保証外。判定は保守的で、拒否されても実際に破綻するとは限らない。

### 67.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。QR のデバイスカーネルは opt-in ゲートの後ろで既定 OFF のため既定ではホストの `eval::linalg::qr` へフォールバックし、構造の `MatMul`／`Solve` だけがデバイスで走る（新しいカーネルは作らない）。§44.4 の「ゲート ON の決定性」の行（`linalg_gpu_optin_cuda_parity.rs` の `GateOn` を使う `#[ignore]` テスト）は本 PR では未追加で、Phase 10 へ申し送る。
- スコープ外: `Svd*`・`Eigh*`（#3808）、横長 QR の二階（1 階も未対応）、GPU の opt-in ゲート ON の公開（#3405）、f64 テープの create_graph（#3722）、GPU 実機 parity の実測と測り方の変更（#3739）、`MatrixNorm` の `Nuc`・`Spectral` の再評価の起票、facade の公開名の追加。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`eval/linalg.rs`・`Var::qr`・tolerance・baseline・ガードレール閾値・FMA 契約・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文・公開 API。`unsafe` は追加していない。
- 追跡表の項目 4 は「保留」のまま（`Svd*`・`Eigh*`・`Nuc`／`Spectral` が残るため）。

## 68. 実装記録（イシュー #3808・親 #3719 系。create_graph の B 区分・`SvdU`・`SvdS`・`SvdVh`・`EighValues`・`EighVectors`）

### 68.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §44（#3735）で、本節はその実装記録。節番号は、main が §67 まで使うため §68 を取った（rebase 時に、兄弟のイシューと衝突していないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。書かれているのは次の 2 点で、これ以上の承認は主張しない。
  - 「B 区分: §38〜§44 の推奨どおり実装する」（§44.14 の推奨: 7 Op を実装する／push 順序契約で兄弟を取る／縮退は兄弟を問わず拒否する／SVD の縮退判定は既存の絶対判定 1e-9 のまま／σ=0 は拒否する／値は V3／非有限の g は拒否する／空分解は拒否する）
  - 「§44 点 4: 相対判定の定数は新設しない」

### 68.1 実装したもの

| 対象 | cgrad（`F_ij = 1/(σj² − σi²)`、`i = j` は 0） | 方式 |
|---|---|---|
| `SvdU`（`dU = g`） | `J = (Uᵀg − gᵀU) ⊙ F`、`dA = U (J ⊙ σ_j) Vh + g̃ Vh − U (Uᵀ g̃) Vh`（`g̃ = g ⊙ (1/σ_j)`） | V3 + f32 構造。値は 1 階と同じ `eval::linalg::svd_vjp` |
| `SvdS`（`dS = g`） | `dA = (U ⊙ g_j) Vh` | 同上 |
| `SvdVh`（`dV = gᵀ`） | `K = (Vh gᵀ − g Vhᵀ) ⊙ F`、`dA = U (σ_i ⊙ K) Vh + U g̃ − U (g̃ V) Vh`（`g̃ = (1/σ_i) ⊙ g`） | 同上 |
| `EighValues`（`dλ = g`） | `ga = (V ⊙ g_j) Vᵀ` | 同上。値は `eval::linalg::eigh_vjp` |
| `EighVectors`（`dV = g`） | `X = Vᵀg`、`middle_ij = 0.5 (X − Xᵀ)_ij / (λ_j − λ_i)`（`i ≠ j`）、`ga = V middle Vᵀ` | 同上 |

- Eigh の `ga` は、1 階の `eigh_vjp` と同じく下三角へ集約する（`where(狭義下三角, ga + gaᵀ, where(対角, ga, 0))`）。forward は下三角だけを読むため、上三角方向の勾配は 0。
- 再生は公開メソッド `Var::svd`／`Var::eigh`（`linalg_ops::eigh`）への自己再生で、`build_mirror` 段 2 から専用の `decomp::replay_svd`／`replay_eigh` へ振り分ける。分解ごとに `svd()`／`eigh()` は 1 回しか呼ばない（より前の兄弟の写しがあれば、その隣接ノードから `sibling_of` で導く）。
- 兄弟は push 順序契約で取る（`Var::svd` は `SvdU`→`SvdS`→`SvdVh`、`eigh` は `EighValues`→`EighVectors` を連続 push）。`decomp::sibling_of`（§67 で導入）を共用する。
- 部分寄与はノードごとに別々に計算し、`accumulate` が合算する（丸めが変わるため）。構造の MatMul は `matmul_fp32_strict`。対角・三角のマスクは bool を `where_cond` に渡して作る。`F` と `E` は `where(eye, 1, D)` で安全な分母にしてから逆数を取る。`m×m`・`n×n` は作らず、`k×k` を経由する結合順にする。
- `supports_create_graph` は SVD 3 Op と Eigh 2 Op を、それぞれ同時に `true` 側へ移した（外側の網羅 match にワイルドカードは足していない）。実装は `crates/autodiff/src/create_graph/decomp.rs`。

### 68.2 設計（§44）からの差・明確化

- **入口検査 `check_svd_triple`／`check_eigh_pair`**（`validate_ancestors`。子テープへ書く前）: push 順序契約、因子の bit 整合、空分解、縮退、SVD の σ == 0 を拒否する。
  - SVD の縮退判定は 1 階の `svd_vjp`（`eval/linalg.rs`）と同じ絶対判定 `|σj² − σi²| < 1e-9` の述語を `decomp.rs` に写した（`svd_vjp` 本体は触らず、定数も新設しない）。しきい値のすぐ内側・外側で `svd_vjp` の `InvalidArgument` と一致することを単体テスト `svd_degenerate_predicate_matches_first_order_svd_vjp` で固定した。
  - Eigh の縮退判定は `EIGH_DEGENERATE_RTOL`（値は 1e-9 のまま。可視性だけを `pub(crate)` にした）と `eigh_vjp` と同じ式・同じ不等号。
  - **1 階との意図的な違い**: 1 階の `eigh_vjp` は固有値だけの損失（`gV ≡ 0`）なら縮退でも受理する。create_graph では二階が `1/E²` で破綻するため、どの兄弟を使う損失でも縮退を拒否する（`eigh_degenerate_values_only_first_order_ok_but_create_graph_rejected` で対比）。
  - **横長（`m < n`）は拒否しない**。SVD の forward は転置で横長に対応しており、§44.4 のテストも縦長・横長・正方を対象にしている。横長を拒否する QR（§67）とは非対称になる。
  - σ == 0 の判定は厳密ゼロ比較（1 階は `1/σ` を 0 として扱うが、二階は定義されない）。
- **総括判定 `guard_svd`／`guard_eigh`**（§44.12）: f64 参照で構造の各段を求め、`g` の非有限、`all_stage_ok` 外れ、`rounding_ok`（桁落ち）、`second_order_ok` 外れを拒否する。新しい定数は作らない。
  - 二階の上界: SVD は因子 `max(m,n)·max(|U|,|Vh|)`・`max|F|·max(σ_max,1)²`・`max(1/σ)`・`σ_max`、Eigh は `n·max|V|`・`1/min|E|`。冪は 4、`extra = max(max|g|, 1)`（保守的な見積り）。
  - 積和の段長 `terms`: 最長の縮約長に段数 4 を足した値（`SvdU` は `m + 4`、`SvdS` は `k + 1`、`SvdVh` は `n + 4`、Eigh は `EighVectors` が `3n + 2`・`EighValues` が `n + 1`）。`SvdS` に `m` を入れると `[100000,1]` が正当な入力でも拒否されるため分けた（§67.2 の `QrR` と同じ）。各段の長さの総和にすると小さな入力でも桁落ちとして拒否されすぎたため、この見積りにした。
- **既知の保守的拒否（三階の機構）**: 孫テープ（子テープ上の勾配をさらに `backward_create_graph` する経路）では、子テープ側の cotangent が大きく、`svd` 損失の `s`・`[3,3]` のケースが桁落ちの見積りで拒否される。拒否は型付きエラーで孫テープは空のまま（`check_grandchild` が SVD に限り許容）。保証範囲は二階まで（§68.4）。
- **差し替えた既存テスト**: `tests/create_graph_linalg_fft.rs` の fail-closed 固定を 7 件から 2 件へ（`svd.u`・`svd.s`・`svd.vh`・`eigh.values`・`eigh.vectors` を外した。残りは `MatrixNorm` の `Nuc`・`Spectral`）。`tape.rs` の `linalg_fft_family_supports_create_graph` の unsupported 見本から `SvdU` を外し、`qr_family_supports_create_graph` を分解族 7 Op の検査に広げた。`tests/create_graph_decomp.rs` の隣接 Op の見本は `Op::Custom` だけにした（§44.14 点 12）。
- **関数名の制約**: `api_surface.rs` の `LINALG_OPS_FN_NAMES` と完全一致する `fn`（`svd`・`eigh` など）を宣言しない（`check_svd_triple`・`check_eigh_pair`・`replay_svd`・`replay_eigh`・`guard_svd`・`guard_eigh`・`svd_cgrad`・`eigh_cgrad` と命名）。

### 68.3 テスト

- `crates/autodiff/tests/create_graph_decomp.rs`（CI）
  - Hessian と 5 点中央差分の突合（`svd_hessian_matches_finite_difference`: 縦長 `[4,3]`・横長 `[2,3]`・正方 `[3,3]`、損失は U・S・Vh それぞれと混合に加え、gauge 不変な再構成 `U diag(s) Vh` と `U²`・`Vh²`。`eigh_hessian_matches_finite_difference`: `n = 2, 3, 4`、固有値だけ・固有ベクトルだけ・両方。上三角方向の勾配が 0 であることも確認）
  - 1 階の bit 同一と `cg.grad`（`svd_eigh_cg_grad_bit_identical_for_linear_upstream`）、`jvp_create_graph`（`svd_eigh_jvp_create_graph_matches_central_difference`）、兄弟が祖先に無い場合（`svd_eigh_sibling_not_in_ancestors_second_order`）
  - 拒否: 縮退・σ == 0・空行列（`svd_eigh_degenerate_inputs_rejected_child_empty_and_retry`）、固有値だけの損失の縮退（`eigh_degenerate_values_only_first_order_ok_but_create_graph_rejected`）、巨大な上流 `±3e38`・上界超過の近接スペクトル（`svd_eigh_unsafe_inputs_rejected_child_empty`）
  - 受理域（`1e-3`〜`1e3`）で 3 段とも有限（`svd_eigh_moderate_scales_accepted_and_finite`）。必須ベクトル（§44.5、スケール `1e20`・`1e-20`）は、受理なら勾配が有限、拒否なら `Err(Backward)` かつ `child` が空であることを固定した（`svd_eigh_extreme_scales_mandatory_vectors`）。SVD の `1e-20` は σ² の絶対判定で拒否され、1 階と同じ挙動になる。
  - `[100000,1]`（`svd_cgrad_does_not_materialize_m_by_m`）、隣接 Op `Op::Custom` の fail-closed（`svd_eigh_neighbouring_unsupported_op_stays_fail_closed`）
- 単体: `decomp.rs` の push 順序契約違反（隙間・別 input・孤立 `SvdS`／`SvdVh`・順序入れ替え・孤立 `EighVectors`）の入口拒否、`svd()`／`eigh()` が 1 回だけであること、SVD の縮退述語と `svd_vjp` の一致。`tape.rs` の `qr_family_supports_create_graph`（分解族 7 Op と、隣接の `MatrixNorm` `Nuc`・`Spectral` が `false`）。
- facade: `{svd,eigh}_create_graph_via_facade`・`eigh_degenerate_is_rejected_via_facade`、`backward_create_graph` の rustdoc に `eigh` の閉形式（1 階 `(4, 0, 4, 6)`・2 階 `(2, 0, 4, 2)`）と `eigh(I₂)` の拒否を示す doctest、正ガード `backward_create_graph_linalg_svd_eigh_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き。facade に本族を拒否する否定ガードは元から無かった）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `linalg_svd`（`linalg_svd_tall`・`linalg_svd_wide`）と `linalg_eigh`（`linalg_eigh_sym3`。Q5 は縮退の拒否）を追加（`Route::H`・`Judge::Strict`・MatMul の形状を列挙）、`create_graph_linalg_{svd,eigh}_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `linalg_{svd,eigh}_cases_pass_cpu_against_cpu`。

### 68.4 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致し、値は V3 なので `cg.grad` も CPU で 1 階と bit 一致する。tolerance・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約は変えない。新しい baseline・定数は作らない。
- 保証範囲は、総括判定を通った入力で、seed の各要素の絶対値が 1 以下の二階まで（有限差分と REQ-2 判定で一致）。孫テープ（三階の機構）は有限差分との突合は通るが、保守的に拒否されうる（§68.2）。縮退・σ == 0・真値が f32 を超える場合は保証外。判定は保守的で、拒否されても実際に破綻するとは限らない。
- gauge（符号・縮退部分空間の基底）に依存する損失は、forward の符号正規化（`normalize_max_abs_sign`）の下で、入力の摂動で符号が反転しない範囲に限って有限差分と一致する。

### 68.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。SVD はデバイスカーネルが無く、Eigh は CUDA のゲートが既定 OFF のため、どちらも既定ではホストへフォールバックし、構造の `MatMul` 等だけがデバイスで走る（新しいカーネルは作らない）。§44.4 の「ゲート ON の決定性」の行は本 PR では未追加で、Phase 10 へ申し送る。
- スコープ外: `MatrixNorm` の `Nuc`・`Spectral` の再評価と起票（#3767 の承認は得ているが、起票は別途ユーザー確認が要る）、縮退クラスタ内で `g` が一定の損失を射影子の構造で受理すること、GPU の opt-in ゲート ON の公開（#3405）、f64 テープの create_graph（#3722）、GPU 実機 parity の実測と測り方の変更（#3739）、`IndexedScatterReduce` の `Prod`、facade の公開名の追加。
- 変えていないもの: 1 階の VJP 本体（`svd_vjp`・`eigh_vjp`）・forward・`Tape::backward`・`Var::svd`／`eigh` のシグネチャ・`Op` の payload・`SvdVars`／`EighVars`・`AutodiffError` の variant・tolerance・baseline・ガードレール閾値・`STAGE_BOUND_GUARD`・FMA 契約・`EIGH_DEGENERATE_RTOL` の値・SVD の 1e-9・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文。`unsafe` は追加していない。
- 追跡表の項目 4 は「保留」のまま（`Nuc`／`Spectral` と `IndexedScatterReduce` の `Prod` が残るため。閉じるのは #3812 の役目）。

## 69. 実装記録（イシュー #3809・親 #3719 系。create_graph の拒否範囲・LayerNorm・BatchNorm の S0 前スケーリング）

### 69.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §45（#3736。§45.10〜§45.16 が実装の正）で、本節はその実装記録。節番号は、main が §68 まで使うため §69 を取った（open PR に衝突する節は無かった。rebase 時に、兄弟の #3810・#3811 と衝突していないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。書かれているのは「推奨どおり全論点承認」で、論点 3 は §45.19 の案 A（S0 前スケーリングで入口の (b)(c) を受理へ移す）を採り、案 B（S2）は採らない。点 2〜5 も推奨どおり（(d) の境界は現状維持、構造段の判定による拒否は範囲外のまま、BatchNorm eval の `x - mean` overflow は拒否のまま、実機 parity の範囲に S0 経路を含める）。これ以上の承認は主張しない。

### 69.1 実装したもの

恒等式 `LN(x; eps) = LN(x/p; eps/p²)`（`p = 2^k`）を使う。`crates/autodiff/src/create_graph_norm.rs`。

- **指数の共有**: `prescale_exponents(data, rows, hidden)` が行ごとに、生の `x` で (b)（f32 の `x_i - x_0` が非有限）または (c)（`hidden·max|x_i - x_0| ≥ 2^125`）に当たる行だけ `k = ceil(log2(max|x_i|))`（`|x'| ≤ 1`）とし、当たらない行は 0。全行 0 なら `None`（構造へノードを足さない）。入口検査（`validate_norm_s1`・`validate_batch_norm`）と構造（`layer_norm_cgrads`・`batch_norm_cgrads`）の両方がこの関数の結果を使う（判定と構造は同じ値）。BatchNorm はチャネル行を行として扱うので rank 2／3／4／5 で同じ。
- **入口検査**: (a) 非有限は従来どおり先に拒否する。その後 `x' = x/2^k` に対して (b)(c)(d) を判定し直す（`check_centered_row`。`k = 0` は従来と同一。S0 の行では再判定でも通るはずだが fail-closed のために残す）。RmsNorm と BatchNorm eval の検査は変えない。
- **構造**: `prescale_exponents` が `Some` のときだけ、`p` の定数列 `[rows, 1]` を子テープへ置き、`stable_centering` の入力を `x/p` にする。dx の構造だけ `/p` で戻す（`Div` は `Div(·, s')` と別ノード。`s'·p` を 1 個の f32 定数にまとめない）。dw（`Σ g·xhat`）と db（`Σ g`）は `xhat` がスケール不変なので戻さない。値（V3）は元の `x` で計算するため、1 階と `cg.grad` の値は変わらない。`None` のときは今までと同じノード列。
- **eps と行スケールの受け渡し**: `eps_scaled(eps, e, pre) = (eps / 2^(2(e+pre))) as f32` を f64 で 1 回計算して f32 へ 1 回だけ丸める単一の定義とし、構造（`scale_consts`）と判定（`check_structure_stages`）の両方が使う（丸め済みの `eps/p²` は f32 で 0 になりうるため経由しない）。`scale_exponent` も `√eps' = √eps/2^pre` を使う。`pre` が全 0 の入力では `e + 0` で従来と bit 同一。
- **判定**: `check_structure_stages` の入力 `StageCheck` に `pre` を足し、`eps_s` を上の定義へ揃えた。`/p` は値を縮めるだけだが、段（`rstd（S0 の /p 後）`）として明示した。判定の seed は dx' に対し 1 のままで（真の seed は `1/p`）、保守側の拒否になる（閾値 `STAGE_BOUND_GUARD` は不変）。

### 69.2 受理へ移った入力・拒否が残る入力

| 入力 | 結果 |
|---|---|
| LayerNorm `[3e38, -3e38]`（(b)）、`[-2e38, 1e38, 1e38]`（(c)）、hidden = 64・値 ±1e36（(c)） | 受理（1 階・`cg.grad`・二階・孫テープ再生が有限で一致） |
| BatchNorm train のチャネル行 `[3e38, -3e38]` 等（rank 2／3／4、affine あり・なし） | 受理 |
| BatchNorm review の Codex 5（`g = 1e38`）・Codex 8（`g = 1e38`） | **拒否のまま**（入口は通るが構造段の判定で拒否。期待値は反転していない）。同じ `x` で `g = 1` に変えた変形は受理 |
| 非有限要素 (a)、`eps = 0` の定数行 (d)・全ゼロ行 (d')、BatchNorm eval の非有限・`x - mean` overflow、巨大な上流勾配 | 拒否のまま（`child` は空） |
| RmsNorm の広い行（`[3e38, -3e38]` など） | 変更前から受理（`s = ceil2(max|x|)` が二乗の前に割るため）。S0 は入れず、回帰テストだけを足した |

### 69.3 設計（§45）からの逸脱

- **RmsNorm には S0 を入れていない**: §45.4・§45.12 は RmsNorm にも S0 を書いていたが、RmsNorm には (b)(c) の入口拒否が元から無い。実測で広い行が受理されることを確かめたため、回帰テスト `rms_norm_wide_rows_stay_accepted` だけを足した。
- **既存テストの書き換え**: (b)(c) の拒否を固定していた `layer_norm_rejects_unsafe_inputs_and_keeps_child_empty` の 2 行を受理テストへ移し、`tests/create_graph.rs` の `batch_norm_create_graph_overflow_regression_vectors_are_finite_or_rejected` の `prescale`（`[2,1]`・`[3e38,-3e38]`・`g = [1,2]`）を拒否から受理へ移した（§45.15 が予定していた承認済みの契約変更）。`prescale-huge-g`・`prescale-huge-g-eval`・`eval-opposite`・`huge-g` は拒否のまま。
- **否定ガードの反転は無い**: `api_surface.rs` に反転対象のガードは元から無い（§45.1）。#3800・#3808 と同じく、受理を示す doctest の正ガードを新設した。
- **強制 k のフック**: `prescale_exponents` に `#[cfg(test)]` 限定の thread_local フックを置いた（本番ビルドに残らない）。極端な行の Hessian は f32 で 0 へ潰れ（`~1/x²`）値テストの検出力が弱いため、中程度の入力に k を強制して S1 のみと比べる。強制 k の上限は 20 とした（k = 60 では判定の seed = 1 の保守性により、真の cotangent より約 `p` 倍大きい上界が 2^125 を超えて拒否される。実際の S0 の行は `|x'| ≤ 1` で、この領域には入らない）。

### 69.4 テスト

- `crates/autodiff/src/create_graph_norm.rs`（単体）: `prescale_forced_k_matches_s1_for_layer_norm_and_batch_norm`（k = 1・10・20 を全行へ強制し、`cg.grad`（x・w）・二階（x・w）・孫テープ再生が S1 のみと REQ-2 判定で一致）、`prescale_absent_adds_no_nodes`（当たらない入力は `None`）。
- `crates/autodiff/tests/create_graph_norm.rs`: `layer_norm_prescaled_rows_three_stages_finite`、`rms_norm_wide_rows_stay_accepted`、拒否テストの縮小、掃引へ幅広の行（`±2e38` の交互・`[-2e38, 1e38, 1e38, 0, …]`）を追加（受理と拒否の両方が出ることを確認）。
- `crates/autodiff/tests/create_graph_batch_norm.rs`: `batch_norm_prescaled_layouts_are_accepted_and_finite`（rank 2／3／4・affine あり／なし）、review 例へ Codex 5・8 の `g = 1` 変形（受理）、掃引へ幅広のチャネル値。
- `crates/autodiff/tests/create_graph.rs`: 上記の `prescale` の期待値の反転。
- facade: `{layer_norm,batch_norm}_prescaled_create_graph_via_facade`、`backward_create_graph` の rustdoc に `[3e38, -3e38]` の `layer_norm` が二階まで有限であることと `eps=0` の定数行の拒否を示す doctest、正ガード `backward_create_graph_norm_prescale_usage_doctest_is_present_and_compiled`（存在しない needle を課すと違反が返る自己テスト付き）。
- GPU parity: `create_graph_gpu_parity.rs` の登録表に族 `norm_prescale`（`norm_prescale_layer_norm_wide`。`Route::K`・`Judge::Strict`・`NoMatMul`。Q5 は `eps = 0` の定数行の拒否）、`create_graph_norm_prescale_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査 `norm_prescale_cases_pass_cpu_against_cpu`。幅広の行の Hessian は f32 で 0 に潰れるため、同ケースに通常の値の行を 1 行足して二階の検出力を持たせた。

### 69.5 手動確認

- `stage()` を一時的に常に通すと、BatchNorm 側の `review_examples_match_expected_outcome`・`sweep_every_structure_path_is_finite_or_rejected`・`rejected_input_leaves_child_empty_and_allows_retry` と、LayerNorm／RmsNorm 側の `layer_norm_upstream_1e38_is_rejected_instead_of_nan_hvp`・`rejected_upstream_leaves_child_empty_and_allows_retry`・`review_examples_are_rejected_with_empty_child`・掃引が落ちた（判定が効いていることの確認。コミットしていない）。
- 掃引の所要時間（デバッグビルド）: LayerNorm／RmsNorm の掃引は約 36 秒、BatchNorm の統合テスト 7 件は約 31 秒。

### 69.6 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`first_order()` は素の `backward` と bit 一致し、値は V3 なので `cg.grad` も CPU で 1 階と bit 一致する。tolerance・baseline・`STAGE_BOUND_GUARD`・`MEAN_OVERFLOW_GUARD`・`TINY_DEVIATION_GUARD`・FMA 契約は変えない。
- 保証範囲は、入口と構造段の判定を通った入力で、seed の各要素の絶対値が 1 以下の二階まで（§27.3・§28 と同じ）。判定は保守的で、拒否されても実際に破綻するとは限らない。
- 受理例の二階の値は、`p` が大きいほど f32 で 0 に潰れる（Hessian ~ `1/x²`）。判定が守るのは有限性と REQ-2 判定での一致までで、極端な行での Hessian の相対精度は保証しない。

### 69.7 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らず、置き場は空のまま。新しいカーネルは作らない。
- スコープ外: 構造段の判定による拒否を狭めること（S2 の再検討。論点 3 で範囲外）、(d) の境界の変更（論点 2）、BatchNorm eval の `x - mean` overflow（論点 4）、実機 parity の実測と測り方（#3857・#3859・#3739）、Det 系（#3810）、`padding_idx`（#3811）、追跡表の項目 5 を閉じること（#3812）。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`Op` の payload・facade の公開名とシグネチャ・`AutodiffError` の variant・tolerance・baseline・ガードレール閾値・依存（`Cargo.toml`／`Cargo.lock`）・`docs/spec`・既存節の本文（§45.0 に追記 1 行、§45.7 のチェック欄を更新したのみ）。`unsafe` は追加していない。

## 70. 実装記録（イシュー #3810・親 #3719 系。create_graph の拒否範囲・Det の行別スケール＋チャンク）

### 70.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity だけが Phase 10 に残り、本記録の範囲では未実測）。設計は §46（#3737。§46.11〜§46.17 が実装の正）で、本節はその実装記録。節番号は、main が §69 まで使い open PR も無かったため §70 を取った（rebase 時に兄弟 #3811 の節と衝突しないか再確認する）。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。書かれているのは「推奨どおり全論点承認」で、論点 3 は §46.20 の案 A（`Det` だけを受理し、`Inv`・`Solve`・`SlogdetLogAbsDet` は対象外として恒久化）。点 2（`Det` の V3 は全入力）、点 4（区分 (iii) の拒否は残す）、点 5（区分 (i) は拒否のまま）、点 6（拒否が残る必須ベクトルは拒否のまま記録）、点 7（区分 (iv) の冪は 3 のまま）、点 8（GPU parity は #3739〈§48〉に従う）も推奨どおり。これ以上の承認は主張しない。

### 70.1 実装したもの

`crates/autodiff/src/create_graph/linalg_fft.rs` と `create_graph.rs` の `Op::Det` 分岐。

- **値は全入力で V3**: `det_vjp(a, g_scalar)` を `push_v3` で入れる（1 階と同じ関数・同じ `g` の取り出し方）。`cg.grad` は CPU で 1 階と bit 一致する。非スケール経路でも `Contiguous` ノードが 1 個増える（点 2 の承認による）。空行列は従来経路（V3 なし）。
- **経路の選択**: `det_row_scale_plan(a, g, g_requires_grad)` が判定と構造の単一の源。従来の検査（段 (ii)・桁落ち (iii)・二階上界 (iv)）を従来と同じ順と式で行い、すべて通れば `Ok(None)`（構造は従来の V1 のまま）。段 (ii) だけで落ちた入力に限り、(i)（真の 1 階値 `g·det·X^T` が `stage_ok` でない）なら拒否、そうでなければスケール域で判定をやり直して `Some(DetRowScale)` を返す。
- **構造**: `B = D⁻¹A`（`r_i = 2^{e_i}` は行の最大絶対値以上で最小の 2 のべき乗）、`g̃ = g/s_g`（`s_g` は `[2^-126, 2^127]` へクランプ）、`p = broadcast(g̃·det(B)) ⊙ inv(B)^T`、行 `i` に `2^{c_i}`（`c_i = Σ_{k≠i} e_k + log2 s_g`）。`1/r_i`・`1/s_g`・`2^{c_i}` はすべて ±2^100 以下のチャンクに分けた `Mul` 列で掛け、同符号なので実行中の値は最終値へ向かって単調に動く。係数を 1 個の f32 定数にまとめない。積む Op は `Mul`・`Det`・`Inv`・`Transpose`・`BroadcastTo` だけ。
- **スケール域の判定**: `B`・`inv(B)`・`det(B)`・`g̃`・`g̃·det(B)`・チャンク前の積・各チャンク後の値がすべて `stage_ok`。(iii) は `det_second_order_rounding_ok` に復元係数 `mult = max_i 2^{c_i} · max_k 2^{-e_k}` を掛けた最終域で絶対 1e-5 と比べる（`g̃` だけで評価しない）。(iv) は冪 3 のまま、`(n·max|X_B|)³ · max(1,|g̃|) · max(1,|det_B|) · max(path_B, path_g)`（`path_B = max(1, 2^c の最大) · max(1, 1/r の最大)`、`path_g = g が勾配を要するとき max(1, 2^{E_max})`、それ以外 1）を `2^125` 未満に要求する。チャンク段数は 64 を上限にした（A04）。指数の和は checked 演算。
- **`SlogdetLogAbsDet`・`Inv`・`Solve`** は従来の V1 と判定のまま（bit 同一）。対象外として恒久化した理由は §46.14（1 階が `X²g`、二階が `X³g` の規模で伸び、区分 (ii) に当たる入力はほぼ区分 (i) に含まれる）。
- **強制フック**: `#[cfg(test)]` 限定の thread_local（`with_forced_scale`）。段 (ii) の判定を飛ばしてスケール経路を強制する（本番ビルドに残らない）。

### 70.2 受理へ移った入力・拒否が残る入力（テストで確かめた結果）

| 入力 | 結果 |
|---|---|
| `Det` の `diag(1e20, 1e20)`・`g = 1` | 受理（行別スケール。1 階 bit 同一・`cg.grad` bit 一致・二階が f64 閉形式と REQ-2 で一致） |
| `Det` の `diag(1e20)×3`・`loss = 1e-30·det(A)`（`g` は定数） | 受理（同上） |
| `Det` の `diag(3e38, 3e38)`・`g = 1e-8`（行の最大値が `2^127` 超で `1/r = 2^-128`） | 受理（`1/r` が `[-100, -28]` の 2 チャンクになる経路） |
| `diag(1e20)×3` を `w`（勾配を要する葉、`1e-30`）と掛けた損失 | 拒否（`d²/dg dA = det·X^T ≈ 1e40` が f32 を超える。(iv) の `path_g`） |
| `A = I`・`g = 3e38` | 拒否（区分 (i)） |
| `1.001·I`（160 次）・`g = 1`、256 次上三角（対角 1.5・`A[0,1] = 2^-100`）・`g = 2^-100` | 拒否（`Err(Backward)`・`child` は空・再試行可。拒否した段までは個別に特定していない） |
| `diag(1e30, 1e-30)`・`diag(1e3, 1e-3)`・`diag(30, 0.05)` | 拒否のまま（区分 (iii)。点 4） |
| 桁落ち 3 件（`det_second_order_cancellation_*`・`inv_cancellation_input_is_rejected`） | 拒否のまま（無変更） |
| `Inv` の `[[1e-39]]`・`Solve` の `A = 1e-10`・`B = 1e30` | 拒否のまま（区分 (i)。対象外として恒久化） |

§46.12 の「見込み」との差: `diag(1e20)×3`・`g = 1e-30` は、§46.13 の `1/s_g` を `max 2^{c_i}` に単純に掛ける式だと `2^125` を超えて拒否になる。`g` が定数なら `g` へ戻る経路は無く、`g` が勾配を要する場合も `2^{c_i}/s_g = 2^{E_i}` で `s_g` は相殺する。そのため `path_B` と `path_g` を分けて評価した（「70.3」の逸脱 2）。

### 70.3 設計（§46）からの逸脱

1. **孫テープ再生は行別スケール入力でも有限に受理する（是正済み）**: 初版は、子テープ上の `det(B)` への cotangent が下流の `2^c` チャンクで `2^c` 倍になり（`diag(1e20, 1e20)` で約 `2^67`）、(iii) の桁落ち上界が上流勾配に比例するため孫テープ再生を拒否していた（§46.4 の受け入れ条件と矛盾）。レビュー指摘（PRRT_kwDOTuUCJc6y0YEW）を受け、実装で解消した: 行別スケール構造が積む `det(B)` ノードへ下流の縮小率 `max 2^-e_i`（`B = D^-1 A` の微分で A 側へ戻る最大係数）を `Tape::det_downstream_gain` に登録し、孫テープ再生の `Det` 分岐が (iii) の `mult` へ渡す。cotangent の `2^c` 倍は A 側へ戻る際に `2^-c` 倍に戻るため、最終域での誤差見積りは (iii) の式のまま変わらない（tolerance・判定式は緩めない。(iv) の上界は不変）。登録は `rollback_to`・`reset` で切り詰めたノード分を除く。テストは `det_row_scaled_grandchild_replay_is_finite`（`backward_create_graph`・`jvp_create_graph` が受理され有限）。所有者判断は不要になった（対象外化していない）。三階以上は引き続き保証範囲外（§46.5）。
2. **(iv) の `g` 経路は `g` が勾配を要するときだけ含める**（`Var::requires_grad()`）。理由は 70.2 のとおり。
3. **(iii) の復元係数**: 計画の `max_i 2^{c_i}` と `1/r_a` のうち、後者はシード側の最大 `1/r_k` にして保守側へ寄せた。
4. **(i) の判定は `stage_ok`**: 真の 1 階値が非正規化数の入力も (i) 扱い（保守側）で拒否される。
5. **既存テストの書き換え**（§46.15 の承認済みの契約変更）: `det_large_input_is_rejected` を `det_large_input_is_accepted_via_row_scale` へ反転、`inv_subnormal_input_is_rejected`・`solve_overflowing_state_is_rejected` はコメントのみ「区分 (i)・対象外として恒久化」に修正、facade の `det_create_graph_via_facade` は `grad_exact` を `false` から `true` へ強めた。`moderate_scale_inputs_are_accepted_and_finite` の `Det` 除外条件は、`diag(1e3, 1e-3)`・`diag(30, 0.05)` が今も拒否であることを `det_diagonal_scale_gap_stays_rejected_after_row_scale` で固定したため据え置いた。
6. **否定ガードの反転は無い**: `api_surface.rs` に反転対象のガードは元から無い（§46.1）。#3809 と同じく受理を示す doctest の正ガード `backward_create_graph_det_rowscale_usage_doctest_is_present_and_compiled` を新設した。

### 70.4 テスト

- `crates/autodiff/src/create_graph/linalg_fft.rs`（単体）: 2 のべき乗補助関数、スケールなしで受理される入力は計画が `None`、`diag(1e20,1e20)` は `Some`・`A=I, g=3e38` は拒否、強制スケールとスケールなしの比較（`cg.grad` bit 一致・Hessian REQ-2 一致。dense 2×2・3×3、`g` = 1／0.25）、強制スケールでも `1e10·det(dense)` が `Err(Backward)` で `child` が空。
- `crates/autodiff/tests/create_graph_linalg_fft.rs`: 受理テスト（f64 閉形式 Hessian `H[(ij),(kl)] = g·det·(X_ji X_lk − X_li X_jk)` と REQ-2 判定）、`2^127` 超の行、拒否が残る入力、256 次上三角、`g` 経路の cotangent 上界、(iii) 拒否の固定、孫テープ再生が有限であることの検査。
- facade: `det_row_scaled_create_graph_via_facade`、`det_create_graph_via_facade` の強化、`backward_create_graph` の rustdoc の doctest（`diag(1e20, 1e20)` の二階が有限・`inv([[1e-39]])` が拒否で `leaf_count() == 0`）、正ガード（存在しない needle で違反が返る自己テスト付き）。
- GPU parity: 登録表に族 `det_family_rowscale`（`det_family_rowscale_diag_large`。`Route::H`・`Judge::Strict`・`NoMatMul`。Q5 は `A = I`・`g = 3e38` の拒否）、`create_graph_det_family_rowscale_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査。孫テープ再生（Q4）は CPU 側で `det_row_scaled_grandchild_replay_is_finite` が検査済み、実機 parity は未実測のため `replay: None` のまま（#3857・#3859）。

### 70.5 手動確認

- 判定が効いていることの確認（スケール域の段の判定を一時的に常に通して拒否テストが落ちるか）は**未実施**。拒否テストは通常実行で期待どおり拒否になることまでを確かめた。

### 70.6 数値契約と保証範囲

- 1 階 `Tape::backward` は構造上 bit 同一（VJP 本体に触れていない）。`cg.grad` は CPU で 1 階と bit 一致する（V3）。tolerance・baseline・`STAGE_BOUND_GUARD`・FMA 契約・依存・`unsafe`・`docs/spec` は変えない。
- 保証範囲は、判定を通った入力で seed の各要素の絶対値が 1 以下の二階まで（§27.3・§31.3 と同じ）。行別スケール入力の孫テープ再生は有限に受理される（70.3 の逸脱 1・是正済み）。三階以上は対象外。

### 70.7 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、Phase 10 の #3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らない。
- スコープ外: `Inv`・`Solve`・`SlogdetLogAbsDet` の受理拡大（恒久化）、区分 (iii) の救済（V4）・S2 フォールバック、区分 (iv) の冪の見直し、実機 parity の実測（#3857・#3859・#3739）、`padding_idx`（#3811）、追跡表の項目 5 を閉じること（#3812）。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`Op` の payload・facade の公開名とシグネチャ・`AutodiffError` の variant・`supports_create_graph` の値・tolerance・baseline・`STAGE_BOUND_GUARD`・依存（`Cargo.toml`／`Cargo.lock`）・既存節の本文（§46.0 に状態 1 行、§46.7 のチェック欄を更新したのみ）。

## 71. 実装記録（イシュー #3811・親 #3719 系。create_graph の意味論・Embedding の `padding_idx` の二階を承認形〈B1・PyTorch 準拠〉にする）

### 71.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity は未実測）。設計は §47（#3738）で、本節はその実装記録。節番号は、main が §70 まで使い open PR も無かったため §71 を取った。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。書かれているのは「推奨どおり全論点承認」で、論点 4 は案 B（PyTorch 準拠）の B1（子テープの写しを `Op::Embedding` として再生）、`padding_idx: Some(p)` のとき `hessian`・`hvp`・`jvp_create_graph` の列 `p` の値が変わること、移行ノートに独立した行で書くこと。点 4（受入テストの参照はマスク付き有限差分だけ）と点 5（実機 parity は #3857・#3859）も推奨どおり。これ以上の承認は主張しない。
- §25.3（Embedding を `Gather` として再生し二階が行 `p` を通る）は本節で**置き換わる**（§25 の本文は書き換えない）。

### 71.1 実装したもの

- `create_graph.rs` の `replay_op` の `Op::Embedding` の腕を `index_cum::replay_embedding` へ差し替え（従来は `get_mirror(weight).gather(0, &index)`）。子テープ上の写しが `Op::Embedding{padding_idx}` になり、子テープ上の 1 階 VJP（`grad.rs` の Embedding VJP、孫テープでは `index_cum::embedding_vjp`）が行 `p` をゼロ上書きする。二階は `M·S·L''·Sᵀ·M`（`M` は行 `p` のマスク）で、行と列 `p` が 0 の対称行列になる。手書きの二階の項は無く、孫テープ以降も同じ規約が自動で続く。1 階・`cg.grad` の値は bit 同一のまま。
- `Var::embedding`（`var.rs`）を、公開側の検査部（rank・`padding_idx` 範囲・ids の添字範囲・`[N, D]` への展開）と、共有の非公開コア `embedding_core`（weight の実体化 → `gather_with_fallback` → 戻り shape 検証 → `push_eager(Op::Embedding)`）に分けた。公開経路の呼び出し列・引数・payload は変更前と同じ。
- 展開済み index（`[N, D]`）を受ける `pub(crate)` の入口 `Var::embedding_expanded_index` を追加。§47.3 の方式 (2) を採用（`embedding_dim == 0` で ids を作り直せない問題と、親と同じテンソルを子テープに置ける利点のため）。子テープへ書く前・確保の前に rank 2・`padding_idx < num_embeddings`・index の rank 2 と列幅・全添字範囲を検査し、既存の `Shape(RankMismatch/ShapeMismatch)`／`InvalidArgument` で返す（A03。新しい variant は無い）。範囲外の `padding_idx` は従来どおり `validate_ancestors` が子テープへ書く前に `Err(Backward)` で拒否する。
- 「各行が定数」の追加検査は入れなかった（多層防御としての任意項目。`Op::Embedding` の不変条件は forward の構築経路が保つ）。

### 71.2 設計（§47）からの逸脱

- なし（方式 (2) は §47.3 が #3811 に任せた選択）。`hvp` の rustdoc 中の「C² の範囲で `H·v`」の文言は変えていない。

### 71.3 テスト

- `crates/autodiff/tests/create_graph.rs`: `hessian_embedding_padding_idx_matches_finite_difference_of_first_order`（§47.4 が置き換えを指定した 1 本。承認済みの値の変化をちょうど検出する形だったため）を `hessian_embedding_padding_idx_matches_masked_finite_difference`（数値 Hessian の行と列 `p` を 0 にした参照。マスク前の列 `p` が非零であることの assert 付き。tolerance は不変）へ置き換え。追加: `hessian_embedding_padding_idx_is_symmetric`、`hvp_embedding_padding_row_is_zero_and_independent_of_padding_column`、`jvp_embedding_padding_ignores_tangent_on_padding_row`（現行規約の固定）、`jvp_create_graph_embedding_padding_matches_masked_reference`。他の既存テストは無変更で green。
- 検出力の確認（手元）: `replay_op` を一時的に旧実装（`gather`）へ戻すと、置き換えた 1 本を含む新規 4 本が落ちる（`hessian_embedding_padding_idx_matches_masked_finite_difference`・`..._is_symmetric`・`hvp_...`・`jvp_create_graph_...`）。確認後に戻した。
- `index_cum.rs` の単体: `replay_embedding_is_bit_identical_and_validates`（`gather(0, index)` と bit 一致・Op タグが `Op::Embedding`・範囲外 `padding_idx`／添字・rank／列幅不一致が `Err`）。
- facade: `embedding_padding_hvp_via_facade`、`Tape::backward_create_graph` の doctest（1 階の行 `p` と二階の行 `p` が 0）、正ガード `backward_create_graph_embedding_padding_usage_doctest_is_present_and_compiled`（存在しない needle で違反が返る自己テスト付き。facade に反転対象の否定ガードは元から無かった）。
- GPU parity: 族 `embedding_padding`（`embedding_padding_dup_ids`。`Route::K`〔`gather`／`scatter` は CUDA・Metal で override 済み〕・`Judge::Strict`・`NoMatMul`・reject なし・Q4 の孫テープ再生を比較）、`create_graph_embedding_padding_{cuda,metal}_matches_cpu`（`#[ignore]`）、CPU 同士の自己検査。実機は未実測。

### 71.4 PyTorch のソース確認と forward-mode の差

- PyTorch v2.14.0 のソースを読んだ: `derivatives.yaml` の `embedding`（weight 勾配は `embedding_backward`、行 `p` をマスク）、`embedding_dense_backward` の `grad_output` の二階 `embedding_dense_double_backward_symint`（`index_select` の後に `indices == padding_idx` を 0 に埋める。式で `Sᵀ·M`）。reverse-over-reverse の二階は `M·S·L''·Sᵀ·M` で B1 と一致する（ソース読解。PyTorch での実測は未実施。torch は使えない）。
- 新しく分かったこと: `embedding` は `result: auto_linear` なので、PyTorch の forward-mode（`torch.func.jvp`）は forward 関数をそのまま接ベクトルに当て、**行 `p` の接線も伝わる**と読める。fandhe の `jvp`／`jacfwd` は double-VJP 法で行 `p` の接線を落とす（§47.11）。`torch.func.hvp`（forward-over-reverse）も列 `p` が非零の非対称な値になりうる。本 PR は `jvp` を変えない（§47.15 で forward-mode は範囲外）。B1 が合わせるのは reverse-over-reverse（`torch.autograd.grad(create_graph=True)`・`torch.autograd.functional.hessian`）の意味論。`jvp` の規約を変えるかは別の承認事項として所有者へ報告する。

### 71.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果はすべて**未実測**で、#3857（`<cuda-node>`）・#3859（`<metal-node>`）へ申し送る。baseline は作らない。ROCm は対象外。
- スコープ外: `EmbeddingBag` の `padding_idx` の二階（create_graph の対象外のまま）、forward-mode AD の新設、PyTorch 実測ハーネス・fixture（§47.15）、追跡表の項目 5 を閉じること（#3812）。
- 変えていないもの: 1 階の VJP 本体・forward・`Tape::backward`・`Op` の variant と payload・`supports_create_graph` の値・`AutodiffError` の variant・facade の公開名とシグネチャ・`jvp`／`jacfwd` の値・`padding_idx: None` の二階・tolerance・baseline・依存（`Cargo.toml`／`Cargo.lock`）・`unsafe`・`docs/spec`・既存節の本文（§47.0 の状態行と §47.7 のチェック欄を除く）。

## 72. 実装記録（イシュー #3812・親 #3719 系。create_graph の対象 Op 一覧の正ガードと、残る fail-closed の契約化）

### 72.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity は未実測）。コードの挙動は変えない。変えたのはテスト・rustdoc・docs だけ。節番号は、main が §71 まで使い open PR も無かったため §72 を取った。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）。C 区分 24 Op はすべて実装、B 区分は §38〜§44 の推奨どおり（`CtcLoss` は恒久 fail-closed、`Pinv`・`Lstsq` は打ち切りなし、`MatrixNorm` は `Fro`・`One`・`Inf`、QR は m ≥ n）、拒否範囲は §45 の案 A（S0）と §46 の `Det` だけ受理（`Inv`・`Solve`・`SlogdetLogAbsDet` は対象外として恒久化）、§47 は B1。これ以上の承認は主張しない。

### 72.1 最終一覧（`Op::supports_create_graph` の再抽出結果）

`crates/autodiff/src/tape.rs` の `supports_create_graph`（網羅 match・ワイルドカードなし）の腕を機械的に抽出した結果。

| 区分 | 内容 | 根拠 |
|---|---|---|
| T: 無条件で受理（118 Op） | 四則・`MatMul`（rank 2）・構造 Op・Conv2d／3d 族（内部 Op `ConvWeightGradHost`・`BatchNormGradHost`・`Unfold3d`・`Fold3d`・`ConvWeightGradHost3d`・`StftAdjoint`・`IstftAdjoint` を含む）・プーリング・Softmax 系・索引累積・損失・正規化・Pad 系・FFT・線形代数（`Inv`・`Solve`・`Det`・`SlogdetLogAbsDet`・`SlogdetSign`・`MatrixRank`・`Cholesky`・`Pinv`・`Lstsq`）・選択縮約・統計縮約・RNN・分解（`QrQ`・`QrR`・`Svd*`・`Eigh*`） | §21・§22〜§31・§49〜§71 |
| P: payload で判定（6 Op） | `IndexedScatterReduce`（`Sum`・`Mean`・`Amax`・`Amin`）、`Interpolate`（既知 7 mode）、`VectorNorm`（`L1`・`L2`）、`MatrixNorm`（`Fro`・`One`・`Inf`）、`ScalarUnary`（`scalar_unary_replayable` の 23 variant）、`ScalarBinary`（同 13 variant） | 同上 |
| F1: Op 単位の恒久 fail-closed（6 Op） | `ResidentLeaf`・`LinearResident`・`LinearAct`・`Custom`・`OneHot`（§21.2 A 区分）、`CtcLoss`（承認による恒久。§40.16・§60） | §21.2、#3767 回答 2 |
| F2: Op は受理するが入力の拒否範囲を恒久化 | `Inv`・`Solve`・`SlogdetLogAbsDet` の overflow／ゼロ化域の入力（§46.14・§70.2。**Op 自体は `true`**）、`Pinv`・`Lstsq` の打ち切りあり／rcond 閾値付近（§43.16）、QR の横長・rank 落ち・空行列（§44.14）、SVD・Eigh の縮退・σ == 0・空行列（§44・§68）、`LayerNorm`／`BatchNorm` の非有限要素・`eps = 0` の定数行・構造段の判定（§45.19。案 B〈S2〉は採らない）、±inf 入力の型付き拒否（NaN は伝播） | #3767 回答 3、各節 |
| F3: 現時点 fail-closed・再評価の起票は承認済み・未起票 | `MatrixNorm` の `Nuc`・`Spectral`（§43.16 で拒否を維持。§44 点 11 で起票は承認済みだが未起票。§66・§68 に記載） | **無条件の「恒久」とは書かない** |
| F4: 承認済みだが未実装 | `IndexedScatterReduce` の `Prod`（§41.16 の承認は 3 variant の実装。§62 が scan 補助待ちとして先送りし、§64 で補助は入ったが受け皿 issue は未起票） | **恒久 fail-closed ではない** |
| F5: 本ツリー（追跡表 3〜5）の外の既存 fail-closed | `ScalarUnaryOp` の `Selu`・`Celu`・`Softsign`・`Hardsigmoid`・`LogSigmoid`（#2649）、`ScalarBinaryOp::Atan2`（#2634） | 記録のみ。承認の有無は事実以上に書かない |
| 未知 variant | `#[non_exhaustive]` の未知 variant（`ScalarUnaryOp`・`ScalarBinaryOp`・`InterpolateMode`・`VectorNormOrd`・`MatrixNormOrd`・`ScatterReduceMode`）は安全側の `false` | 契約の本文。外部クレートの `#[non_exhaustive]` のため、テストからは未知 variant を作れず実行では確かめられない（ソース上のワイルドカード腕で担保） |

### 72.2 実装したもの

- 正ガード（`crates/facade/tests/api_surface.rs`）:
  - `create_graph_supported_op_set_matches_approved_list`: `strip_comments_and_literals` 後に `supports_create_graph` の腕を構文解析し、T・P・F1 の集合、payload の列挙値、ワイルドカード腕の不在、Op の重複を固定値と突き合わせる。`scalar_unary_replayable`・`scalar_binary_replayable`・`scatter_reduce::mode_supported` の列挙値も固定する。
  - `create_graph_supported_op_set_detects_each_category`: F1 から T、T から F1、T の欠落、ワイルドカード追加、payload 列挙の拡大・縮小、payload 腕の削除、Op の重複、`name_f64` の取り違えを合成ソースで検出できることを確かめる（コメント内の `Op::CtcLoss`・空白改行の変更は無害）。
  - `create_graph_facade_coverage_map_matches_supported_set`: 対象 Op ごとに、`create_graph_facade.rs` の有効な `#[test]` 名（`#[ignore]` なし）を対応表で固定する。拒否側は、F1 の全 Op と残る拒否の挙動テスト名を固定し、facade から到達できない 4 件（`LinearAct`・`LinearResident`・`OneHot`・`ResidentLeaf`）は `None` として明示する。
  - `create_graph_facade_coverage_map_detects_each_category`: キー欠落・余分なキー・重複・存在しないテスト名・`#[test]` なし・`#[ignore]` を検出できることを確かめる。
- facade 挙動テスト（`crates/facade/tests/create_graph_facade.rs`）: 受理側に `basic_and_structure_ops_`・`index_select_ops_`・`pool3d_fold_padmode_ops_`・`fft_family_`・`solve_slogdet_`・`elementwise_margin_losses_`・`scalar_unary_binary_`・`conv_transpose2d_` の各 `_create_graph_via_facade` を足した（非線形の包みで `H v ≠ 0`、`first_order` と素の `backward` の bit 一致、`create_graph` を経由しない中央差分と REQ-2 判定の突合。tolerance は新設・緩和しない）。拒否側に `ctc_loss`・`scatter_reduce(Prod)`・`matrix_norm(Spectral)`・`selu` 等 5 つと `atan2`・`inv`／`solve` の overflow・`lstsq` の打ち切り・`svd` の縮退の各テストを足した（`Err(Backward)` と `child.leaf_count() == 0`）。`scatter_reduce(Prod)` のテストは名前に `_rejected_today_` を含め、「未実装の現状固定」であって恒久契約ではない。実装されたら受理テストへ反転する。
- rustdoc: `Op::supports_create_graph`（`tape.rs`）の古い記述（「残る 16 variant は fail-closed」「`Prod` は #3803 待ち」「ScalarUnary の既知 variant はすべて true」）を最終一覧へ直した。facade `Tape::backward_create_graph` の rustdoc に「対象外として残る範囲」を足し、`Prod` の文言を「承認済み・未実装のため現状は型付きエラー」へ直した。doctest と needle は変えていない。

### 72.3 設計・計画からの逸脱と所有者への報告

1. **逸脱（受け入れ条件 1）**: `IndexedScatterReduce` の `Prod` は #3767 で実装が承認されている（§41.16）が未実装で、受け皿 issue も無い。本件は `test(facade)` の範囲のため実装していない。受け皿の起票は所有者の判断を仰ぐ。
2. `MatrixNorm` の `Nuc`・`Spectral` の再評価 issue は §44 点 11 で起票が承認済みだが未起票。無承認では起票しない（`out-of-scope-tracking.md`）ため、起票してよいかを所有者に確認する。
3. 上の 2 点により追跡表の項目 4 は「保留 0 件」と言えず、「0.14.0 の区分」は「未確定」のままにした（項目 3・5 は「公開」）。PR は `Refs #3812` にとどめる。
4. `SlogdetLogAbsDet` の overflow 入力は、facade から再現できる拒否入力を特定できなかったため、拒否テストは `Inv`・`Solve` のみ（`SlogdetLogAbsDet` は Op として受理する挙動テストだけ）。F2 の分類としては §46.14・§70.2 のとおり扱う。
5. `ScalarUnary` の `Erf` は、f32 の中央差分の雑音が REQ-2 判定を外れやすく代表テストから外した（`gelu_create_graph_via_facade` が子テープ上の `Erf` 記録を通して固定する）。tolerance は動かしていない。

### 72.4 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果は**未実測**。#3856〜#3859 へ申し送る。baseline は作らない。
- スコープ外: `Prod`・`Nuc`・`Spectral` の実装、`TapeF64` の対象一覧（追跡表の項目 2）、GPU 実機 parity、新しい公開名、`docs/spec`、ruleset の変更。
- 変えていないもの: `Op` の variant・payload・`supports_create_graph` の値・1 階の VJP・forward・facade の公開名とシグネチャ・`AutodiffError` の variant・tolerance・baseline・依存（`Cargo.toml`／`Cargo.lock`）・`unsafe`・`docs/spec`・既存節の本文。

### 72.5 追記（イシュー #5082）

F1 に `Conv1dReluAddMax`（conv1d → relu → マスク加算 → max の融合の内部 Op。facade 未到達。§21.2 A 区分相当）が加わった。facade 未到達の拒否は 5 件。拒否は autodiff 側の `conv_pool_fused_tests::create_graph_is_rejected` が固定する（`docs/autodiff-conv-pool-fused-op-design.md` §6）。

## 73. 実装記録（イシュー #3821・親 #3813。`CosineSimilarity`・`PairwiseDistance` を `create_graph` の拒否集合へ追加する）

- 背景: C5 `Var::cosine_similarity`・C6 `Var::pairwise_distance` は新しい host `Op`（`Op::CosineSimilarity`・`Op::PairwiseDistance`）で実装した（`docs/autodiff-similarity-distance-decision.md` §13）。#3768 の Q9 (a)（<https://github.com/Fandhe-AI/fandhe-ai/issues/3768#issuecomment-6554564412>）で「`create_graph` は false で始め、別設計」と承認されている。
- 区分: §72.1 の F1（恒久）とは別に、**承認済み（#3768 Q9 (a)）・`create_graph` は別設計待ち（現状は拒否。恒久ではない）**とする。起票は所有者の承認事項で、未起票。
- 実装: `Op::supports_create_graph` の false 側（ワイルドカードなし）へ 2 variant を追加。#3812 の正ガードに合わせ、`CG_REJECT_OPS`（`crates/facade/tests/api_surface.rs`）へ 2 件、`CG_FACADE_REJECT_MAP` へ `cosine_similarity_create_graph_is_rejected_via_facade`・`pairwise_distance_create_graph_is_rejected_via_facade`（`create_graph_facade.rs`）を追加した。`CG_REJECT_OPS` の doc コメントは「恒久」と「承認済み・別設計待ち」を書き分けた。autodiff 側の拒否は `tests/create_graph.rs::create_graph_rejects_cosine_similarity_and_pairwise_distance`。facade `Tape::backward_create_graph` の rustdoc「対象外として残る範囲」に 1 項目を足した。
- 拒否は入口検査で `Err(Backward)`、`child` は空のまま。1 階の VJP・forward は他の Op と同じく動く。
- 変えていないもの: §72 の本文、既存 Op の値、tolerance・baseline、依存。

## 74. 実装記録（イシュー #3977・親 #3719 系。create_graph の B 区分・`IndexedScatterReduce` の `Prod`）

### 74.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity は未実測）。§72.1 の F4（承認済み・未実装）だった `IndexedScatterReduce` の `Prod` を実装した。設計は §41.10・§41.11・§41.13、土台の区分つき scan 補助は §64（#3803）。節番号は、main が §73 まで使い、open PR に本ファイルを触れるものが無かったため §74 を取った。
- 承認根拠: #3767 の所有者の回答コメント（2026-11-01、`https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013`）が §41.16 の 3 variant（`IndexedScatterReduce` 全 mode・`Cumprod`・`Logcumsumexp`）の実装を承認した。これ以上の承認は主張しない。§74.3 の NaN の拒否は §41.16 点 8（NaN は伝播）からの逸脱で、所有者への報告事項である。
- 既存節（§41・§62・§72 の本文）は書き換えず、本節から前方参照する。§72.1 の F4 行は本節で解消した。

### 74.1 実装したもの

値は 1 階と同じ `tensor_core::indexed_update::scatter_reduce_vjp_host`（(仮数, 指数) の前置積×後置積。本体は不変）の結果を `push_v3` で載せる。構造は `crates/autodiff/src/create_graph/scatter_reduce_prod.rs`。除算は使わない（除算形は寄与列の最初の零より後ろの混合二階を取りこぼす。§41.10、§64 の `Cumprod` と同じ理由）。

1. 出力位置 `q` ごとの寄与列を「区間」とし、全区間を連結した長さ `K` の 1 本の lane に並べる（区間内は src の走査順→自己寄与〈`include_self`〉。1 階の lane と同じ並び）。`v = Gather(Concat([src_m, self_m]), perm)`。`src_m`・`input_m` は子テープ上の写しで、`build_cgrads` が Prod のときだけ `get_mirror` で渡す（他 mode の経路は不変）。
2. 排他的 suffix 積: `linear_scan_steps(b, A, cut)`。`b` は区間末尾で 1、`A = Concat(Narrow(v, 1, K-1), [0])`、`cut` は区間末尾で真。`S[last] = 1`・`S[a] = v[a+1]·S[a+1]`。
3. 排他的 prefix 積: 区間内だけを逆順にした置換 `rev`（自己逆）で同じ scan を行い、`Gather(·, rev)` で戻す。全体の逆順にしないのは、区間の位置を保って `b`・`cut` を共有するため。
4. `d = Gather(g, q_of_slot) ⊙ (pre ⊙ suf)`。`d_src = Gather(d, src_slot)`、`d_input` は自己寄与スロットを `Gather(Concat([d, 0]))` で戻し、未タッチ位置は `where_cond` で `g` を素通しする。`!include_self` の触れられた位置は 0。
5. `scan.rs` に段数明示版 `linear_scan_steps` を足した（`linear_scan` はこれへ委譲し bit 同一）。段数は最長区間長の `⌈log2⌉`。区間をまたぐ係数は `cut` で 0 なので、余分な段は 0 を足すだけであり、減らすとノード数と `0·inf` の危険が減る。
6. 索引は `i32`。`K`・`n`・`S` が `i32::MAX` を超える場合は確保の前に型付き `Err(Backward)`（§41.14 A03）。

子テープへ積む Op は `Narrow`・`Concat`・`Gather`・`Mul`・`Add`・`Where`・`Reshape`・`Contiguous`・定数葉で、すべて `supports_create_graph() == true`（閉包性）。`Op::supports_create_graph` の網羅 match の腕は変えていない（payload 腕が `scatter_reduce_mode_supported` に委譲済みで、`mode_supported` の肯定形 `matches!` に `Prod` を足しただけ）。公開名の追加なし（受理範囲の拡大のみ）。

### 74.2 設計（§41）からの差・明確化

- **窓（区間ごと）での判定**: 区間は互いに独立なので、判定は区間ごと（窓）に行う。窓の再現が全体 lane の子テープと値で一致するのは、区間をまたぐ項が `cut` により厳密な `0 × 有限` になるため（有限でなければ第 1 軸が先に拒否する）。窓では `A[m-1] = 0` で `cut` は不要になり、`A[last]` への cotangent は `cut` の `Where` で捨てられるのと同じく無視する。この同値は単体テスト `emulation_reproduces_child_tape_second_order` が `==` で固定する（複数区間・重複 index・単一スロット区間・零を含む区間・自己寄与の零・非末尾 dim・index の非 dim 軸が input より小さい形状・末尾 dim の複数行）。`segments_do_not_leak_into_each_other` は、ある区間への seed が別区間に二階を作らないことを子テープで固定する。
- **`v` への 2 経路の合算**: `v` は suffix 側の `Narrow` と prefix 側の `Gather(rev)` の 2 消費者を持つ。2 項の f32 の和は可換なので、`backward.rs` の逆順処理・`accumulate` の加算順に依らず再現は一致する。
- **NaN は拒否する（§41.16 点 8 からの逸脱）**: §74.3。

### 74.3 総括判定（すべて子テープへ構造を積む前に行う）

拒否は型付き `Err(Backward)` で、親の rollback により `child` は空へ戻り、同じ `child` で再試行できる。

| 段 | 内容 |
|---|---|
| 入口（親） | `validate`: input／src の `±inf` を拒否（NaN は通す）。`cgrad` 冒頭の `check_upstream_bound`: 上流 `g` の非有限と `max|g| >= 2^125` を拒否（空 index も同じ） |
| 入口（Prod） | `max|g|·最長区間長 >= 2^125` を拒否。**触れられた位置の寄与（src と `include_self` の自己寄与）の NaN を拒否**。未タッチ位置の NaN は素通しなので影響しない |
| 計算量 | `judge_cost` が `JUDGE_BUDGET = 2^27`（`cumulative_b.rs` と共有）を超えたら、区間の走査より前に拒否 |
| 第 1 軸（overflow） | 窓の 2 本の scan・`excl`・`d` を f32 で再計算し、非有限または `2^125` 以上なら拒否。二階の逆伝播の上界（seed の各要素の絶対値 1）も `scan_cotangent_bound` で同じ閾値 |
| ホストの 1 階 | 非有限は拒否。値は独立な f64 参照（`g·Π_{l≠i} v_l`）と `host_ref_check`（`HOST_COEFF`）で比べる |
| 第 2 軸 | seed を区間内の 1 スロット（値 1）にしたときの `v` への要素と `g` への要素を、子テープの f32 演算列の再現 `V_str` と独立な f64 の解析形 `V`・`M` で `entry_check`（`JUDGE_COEFF`）にかける |

**拒否範囲（契約）**:

- **NaN**: 触れられた位置の寄与に NaN があれば拒否する。理由: Hillis–Steele の段の積が区間をまたぎ、`cut` で 0 にした係数も `0 × NaN = NaN` になる。順伝播では後ろの区間から前へ、逆伝播では前から後ろへ流れるので、NaN を含む区間を配列の端に寄せるだけでは両方向を閉じられない。§41.16 点 8（NaN は伝播）からの逸脱であり、所有者への報告事項。1 階（forward・`Tape::backward`）の NaN の挙動は変わらない。
- **予算**: 走査量は区間ごとの和 `Σ_q cost(m_q)`（区間は独立なので `K²` では数えない）に構築の `8K` を足す。`cost(m)`（`steps = ⌈log2 m⌉`）は forward 側 `m·(2·(22·steps+44)+64)`、seed 側 `m·m·(2·(3·steps+16)+16)`。1 区間なら長さ 1082 まで受理し 1083 は拒否（134159344 対 134406798、上限 134217728）。長さ 8 の区間なら約 2 万本まで。境界は単体テスト `judge_cost_budget_boundary` が両側で固定する。
- **overflow（第 1 軸）**: Hillis–Steele の段で、隣接スロットの積は排他的積が有限でも overflow しうる。例 `[1e30, 1e30, 1e-30]`（排他的積は 1e-30・1e30・1 で有限だが、段の積 `1e30·1e30` が非有限）は拒否する契約で、1 階の (仮数, 指数) の値は有限のまま変わらない。`[1e30, 1e30]` は各排他的積が 1e30 で `2^125` 未満のため受理する。`[1e30, 1e30, 1e30]` は拒否。facade では `scatter_reduce_prod_overflow_is_rejected_via_facade`。
- **underflow（第 2 軸）**: `[1e-30, 1e-30, 1e30, 1e30, 1e30]` は構造の `excl` が 0 に潰れ、`∂d/∂g` の要素が参照と食い違うので第 2 軸で拒否する。`[1e-30, 1e30]` は受理する（`excl` が 1e30・1e-30 で潰れない）。
- **過大な上流**: `g` の非有限と `max|g| >= 2^125`（`3e38` 等）を拒否する。

### 74.4 テスト・数値契約と保証範囲

- 単体（`scatter_reduce_prod.rs`）: `prod_reference_matches_analytic_hessian`（参照が定義どおりの総当たりと f64 の桁で一致）、`forward32_matches_exclusive_products`、`plan_matches_lane_order_and_rev_is_involution`（置換・逆置換と `scatter_reduce_vjp_host` の lane 並びの整合）、`judge_cost_budget_boundary`、`judge_accepts_and_rejects_reviewed_vectors`、`host_ref_rule_rejects_wrong_first_order`、`emulation_reproduces_child_tape_second_order`、`segments_do_not_leak_into_each_other`。`scatter_reduce.rs` の `replay_matches_forward` は Prod の受理へ反転した。
- autodiff 統合（`tests/create_graph_scatter_reduce.rs`）: `MODES` に `Prod` を加え、1 階と `cg.grad` の bit 一致（`include_self` × 重複索引 × 非末尾 dim × index の非 dim 軸が小さい形状 × input／src／結合）、Hessian の有限差分突合、孫テープ（`jvp_create_graph`）、`±inf`・過大な上流の拒否と再試行、空 index、中程度の上流（1e30）の受理を共通に通す。加えて `prod_zero_patterns_match_finite_difference`（零が 0／1／2 個の区間・自己寄与の零。多重線形な loss で零点の打ち切り誤差を避ける。除算形を退けた根拠の回帰）、`prod_wide_range_pair_is_accepted_and_finite_at_three_stages`（`[1e-30, 1e30]`）、`prod_nan_overflow_and_underflow_are_rejected_with_empty_child`、`prod_untouched_nan_is_not_rejected`。`tests/indexed_update_parity.rs` は 5 mode の受理（`cg.grad` が 1 階と bit 一致）と Prod の `±inf` の型付き拒否へ差し替えた。隣接見本 `Op::Custom` の拒否は既存テストのまま。
- facade: `scatter_reduce_prod_create_graph_via_facade`（`scatter_reduce_x()` は零を含む）、`scatter_reduce_prod_overflow_is_rejected_via_facade`。`api_surface.rs` の `CG_SCATTER_REDUCE_ACCEPTED` に `ScatterReduceMode::Prod` を足し、`CG_FACADE_REJECT_MAP` の `IndexedScatterReduce::Prod` を F2 型の `IndexedScatterReduce::Prod::overflow` へ置き換えた。doctest は足していない（`backward_create_graph_scatter_reduce_usage_doctest_is_present_and_compiled` の「存在しないはずの needle」が壊れるため）。
- 保証範囲: 第 2 軸の再現は CPU の演算順（GPU の演算順は保証の対象外）。保証は Hessian の要素ごと（seed が 1 要素のとき）で、1 要素でない seed の縮約での相殺は対象外（§64.2 と同じ扱い）。`src_m`・`input_m` に本 Op 以外の消費者がある場合の合算と、`g` を作る上流の Op の逆伝播は対象外。

### 74.5 GPU（未実測）・スコープ外・変えていないもの

- 実機（CUDA・Metal）の結果は**未実測**。`crates/facade/tests/create_graph_gpu_parity.rs` の族 `scatter_reduce` に `scatter_reduce_prod`（`Route::H`・`Judge::Strict`・`SplitKShapes::NoMatMul`）を登録し、CPU 同士の自己検査が通ることだけを確かめた。実機は #3857（`<cuda-node>`）・#3859（`<metal-node>`）に申し送る。baseline は作らない。
- スコープ外: GPU カーネルの新設、実機 parity の実測と baseline、`MatrixNorm` の `Nuc`・`Spectral`（追跡表の項目 4 が「未確定」のまま残る理由）、三階以上の保証、f64 テープの create_graph、公開名の追加。
- 変えていないもの: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・baseline・ガードレール閾値・FMA 契約・1 階 VJP（`scatter_reduce_vjp_host`）・forward・既定経路（`Tape::backward`）・依存（`Cargo.toml`／`Cargo.lock`）・`unsafe`・`docs/spec`・既存節の本文。

## 75. 設計記録（イシュー #3978・親 #3719 系。create_graph の B 区分・MatrixNorm の Nuc・Spectral の再評価）

### 75.0 位置づけ・承認根拠・境界

- 状態: **設計記録のみ。実装はしない**。所有者の採否は未取得で、本節は承認を代行しない。コードの参照はすべて基準 sha `b5cf87f18` の `path:line`。
- 節番号: 本 doc の main 上の最終節は §73。open PR #3988（#3977・`IndexedScatterReduce` の `Prod`）が §74 を使うため、本節は §75 とする。
- 承認根拠は「起票の承認」だけ。#3767 の回答コメント（<https://github.com/Fandhe-AI/fandhe-ai/issues/3767#issuecomment-6554564013>）と §44.14 点 11 で、#3808 の後に再評価する issue の起票が承認された。実装の承認は無い。
- §72.1 の F3（現時点 fail-closed・起票は承認済み・未起票）の「未起票」は、#3978 の起票で解消した。§72 の本文は変えない。

### 75.1 現状（コード事実）

- `Var::matrix_norm`（`crates/autodiff/src/var.rs:7315`）は `Op::MatrixNorm { input, ord }` を 1 ノードだけ積み、`Svd*` ノードは積まない。親テープの mirror に SVD の因子は無い。
- forward は `eval::linalg::matrix_norm`（`crates/autodiff/src/eval/linalg.rs:1120`）。`Nuc` はホストの SVD の σ を `f64` で合計して 1 回だけ `f32` にする（:1129-1132）。`Spectral` は σ の先頭（最大値）を返す（:1134-1137）。
- 1 階 VJP は `matrix_norm_vjp`（`eval/linalg.rs:1526`）。`Nuc` は `g·U Vh`（:1669）、`Spectral` は `g·u₀v₀ᵀ`（:1678）。縮退・σ = 0 の検査は無く、特異ベクトルの選び方に任せる。
- create_graph は拒否。`supports_create_graph` の payload 判定（`crates/autodiff/src/tape.rs:2853-2858`）が `Fro`・`One`・`Inf` だけ true。入口検査は `create_graph/stat_varnorm.rs:144-149`、cgrad の振り分けは `create_graph.rs:3623-3647`、再生は `create_graph.rs:1461`（公開メソッドへの自己再生）。
- §68 の基盤: `check_svd_triple`（`create_graph/decomp.rs:393`。`k == 0` は :447、σ に 0 を含むと :454、`svd_gap_degenerate` は :377 で閾値 `1e-9`）、`guard_svd`（:622）、`svd_cgrad`（:850）、`replay_svd`（:524）。1 階の `svd_vjp`（`eval/linalg.rs:1371`）は全ペアの縮退を検査する（:1399）。

### 75.2 数学的な可微分域と §68 の拒否域のずれ

- `Nuc` = Σσᵢ。σ_min > 0 なら滑らか。σᵢ = 0 があると |x| と同じ形で二階が定義できない。σᵢ = σⱼ > 0 の縮退でも滑らかなはずだが、本セッションでは数値で確かめていない（実装 issue の FD 検証事項）。
- `Spectral` = σ₁。σ₁ > σ₂ なら滑らか。σ₁ = σ₂ と σ₁ = 0 では微分できない。j ≥ 2 の σⱼ = 0 や i, j ≥ 2 同士の縮退は、σ₁ の微分に影響しないはず（同上、未検証）。
- §68 の拒否域は「σ に 0 を含む」「全ペアの縮退（`|σj² − σi²| < 1e-9`）」をすべて拒否する。したがって `Nuc` の縮退（単位行列・直交行列を含む）と、`Spectral` の rank 落ち（rank 1 など）・下位の縮退は、可微分でも拒否しすぎになる。拒否は fail-closed 側に倒れる。

### 75.3 選択肢

- **A1: §68 の上に組む**
  - 再生は 2 段。値は公開メソッドへの自己再生 `a_m.matrix_norm(ord)`（forward の `f64` 合計と丸めを揃えるため）。構造は子テープで `a_m.svd()` を新しく積み、cgrad は `Nuc` が `g·(U Vh)`、`Spectral` が `g·(U の列 0)(Vh の行 0)`。列・行の取り出しに使う Op が `supports_create_graph` で true かは実装 PR で確かめる。値は V3（`matrix_norm_vjp`）で CPU の 1 階と bit 一致を目標にする。
  - 拒否範囲は `check_svd_triple`＋`guard_svd` と同じ。子テープへ書く前（`validate_ancestors`）に同じ述語で拒否し、`child` を空に保つ。型付きエラー（`AutodiffError::Backward`）で、新しい定数・閾値は作らない（§44 点 4）。
  - 計算量: 子テープでホストの SVD を 1 回、§68 の結合順の MatMul、`guard_svd` のホスト走査。`Spectral` は 1 組しか使わないのに分解全体の費用を払う。m×m は作らない。
  - 公開面: 公開名は増えない。`MatrixNormOrd` は `#[non_exhaustive]` で、受理範囲が広がるだけ（`docs/api-compat-0.14.0-decision.md` §1.2 項目 3）。
  - 追跡表: 実装 issue が追加で要る。行 4 は実装と実機 parity まで「未確定」のまま。
- **A2: 専用の構造（`Nuc` は極分解の微分、`Spectral` は先頭の特異値の組だけを使う）**
  - 拒否範囲を 75.2 の可微分域に合わせられる。ただし子テープで微分可能にするには新しい内部 Op と固有の 1 階 VJP が要り、規模は A1 より大きい。
  - §44.14 点 3 で推奨しなかった「クラスタ内で g が一定なら受理」と同じ型で、§68.0 の承認（どの兄弟でも拒否）の延長ではない。**新しい承認が要る**。
- **B: 恒久 fail-closed（対象外）**
  - §72.1 の F3 から F1（恒久）へ移す。`CtcLoss`（§60）が前例。拒否範囲は `Nuc`・`Spectral` の全入力。計算量・公開面は不変。
  - 追跡表: #3988 がマージされた後なら、追加の実装 issue なしに行 4 が「未確定」を抜けられる唯一の選択肢（区分の変更は承認後の PR が行う）。後続に rustdoc（`tape.rs:2636`・`create_graph.rs:79`）と区分コメントを「恒久」に直す小さな PR が要る。
- 組み合わせ案: `Spectral` だけ A1、`Nuc` は B など、ord ごとに分けることもできる。

### 75.4 推奨

- 第一候補は **A1（縮退・σ = 0 は §68 と同じ型付き拒否）**、代替は B。理由は、§68 の基盤・承認済みの方針（縮退は兄弟を問わず拒否・σ = 0 は拒否・定数は新設しない）・テストの型をそのまま使えて新しい承認事項が最小になること、拒否しすぎは fail-closed 側に倒れること、公開面が変わらないこと。
- A1 は実装 issue が追加で要るため、0.14.0 の日程との兼ね合いを所有者が判断する。他フレームワークの挙動は本セッションで確かめていないため書かない。

### 75.5 A1 を採った場合の申し送り（後続の実装 issue 向け）

- 反転する箇所: `tape.rs:2853-2858`、`stat_varnorm.rs:144-149`、`create_graph.rs:3623-3647`、`create_graph.rs:79`・`tape.rs:2636` の doc、`create_graph/linalg_norm_rank.rs:21` の doc、`crates/autodiff/tests/create_graph_linalg_fft.rs:895-903`（fail-closed 固定の 2 件。件数が 0 になる扱いも決める）、`tests/create_graph_linalg_norm_rank.rs:593`、facade の `crates/facade/tests/create_graph_facade.rs:2015-2022`・`:2671-2679`、`api_surface.rs` の payload 列挙と拒否の対応表、`create_graph_gpu_parity.rs` の `linalg_norm_rank` 族。
- テストの型は §68.3 に揃える（5 点中央差分との Hessian 突合を縦長・横長・正方で、1 階と `cg.grad` の bit 一致、孫テープ、縮退・σ = 0・空行列での拒否と `child` が空であること、`[100000,1]` で m×m を作らないこと、隣接の `Op::Custom`）。実機 parity は Phase 10（#3857・#3859）に任せ未実測のままにする。関数名は `LINALG_OPS_FN_NAMES` と同名にしない。

### 75.6 所有者へ戻す論点

| 点 | 論点 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1 | 採否（A1／A2／B／ord ごとに分ける） | A1 | fail-closed を維持（F3 のまま） |
| 2 | `Nuc` と `Spectral` を同じ扱いにするか | 同じ（A1） | 同上 |
| 3 | 縮退・σ = 0: §68 準拠／可微分域に合わせた専用判定（新しい承認が要る） | §68 準拠 | 同上 |
| 4 | 値の方式（V3／V1） | V3 | 同上 |
| 5 | 隣接見本 | `Op::Custom` のみ | 同上 |
| 6 | GPU parity の判定方式 | #3739（§48）に従い tolerance は変えない | 同上 |
| 7 | B を選んだ場合の後続 rustdoc 修正 PR の起票要否 | 要否だけ問う | 起票しない |

### 75.7 セキュリティ観点・変えていないもの

- 実行コードを足さない。設計要件として、入力（rank 2・有限）は forward の検証を通ったものだけが届くこと、A1 は m×m の中間行列を作らないこと、拒否時に `child` を空に保つこと、`supports_create_graph` の網羅 match と総括判定を迂回しないことを維持する。依存・設定・ruleset に触れない。実機のホスト名・個人のパス・秘密情報は書かない。
- 変えていないもの: コード・公開 API・rustdoc・tolerance・baseline・`STAGE_BOUND_GUARD`・SVD の `1e-9`・FMA 契約・依存・`unsafe`・`docs/spec`・既存節の本文。
- スコープ外: 実装（A1・A2・B のいずれも。所有者の回答後に別 issue で起票）、rustdoc の「未起票」表現の修正、`Prod`（#3977・#3988）、GPU 実機 parity（#3857・#3859）、f64 テープ（#3722）。

## 76. 実装記録（イシュー #3991・親 #3719 系。create_graph の B 区分・MatrixNorm の Nuc・Spectral）

### 76.0 位置づけ・承認根拠

- 状態: **実装済み**（GPU 実機 parity は CUDA・Metal とも族単位で pass。#4052）。§72.1 の F3（`Nuc`・`Spectral` が fail-closed）を、§75 の推奨 A1 で解消した。節番号は、main が §75 まで使い、open PR に本ファイルを触れるものが無かったため §76 を取った。 **CUDA 実機の結果（追記・#4052・2026-11-05）**: 値のケース `linalg_matrix_norm_nuc`・`linalg_matrix_norm_spectral` を含む `create_graph_linalg_norm_rank_cuda_matches_cpu` は `<cuda-node>` で族単位の pass（コミット `8966befde`）。ケース別の数値は出ず、ケースの実行は事前登録した代替証拠による（`docs/perf/logs/create-graph-nuc-spectral-4052-cuda/`）。**Metal 実機の結果（追記・#4052・2026-11-05）**: `create_graph_linalg_norm_rank_metal_matches_cpu` は `<metal-node>` で pass（コミット `df9e060a0`。fail 0・undetermined 0）。ログにケース名の直接の跡は無く、間接の根拠（ソースの指紋の一致・族の全ケースを打ち切らずに判定するコード構造）にもとづき、所有者の判断（2026-11-05、<https://github.com/Fandhe-AI/fandhe-ai/issues/4052#issuecomment-6656452767>）で族単位の pass と扱う（`docs/perf/logs/create-graph-nuc-spectral-4052-metal/`）。
- 承認根拠: #3711 の所有者コメント 6604937225（2026-11-03）が §75.6 への回答として、点 1 は A1、点 2〜6 は推奨どおり（`Nuc`・`Spectral` は同じ扱い／縮退と σ = 0 は §68 準拠の型付き拒否で新しい定数・閾値は作らない／値は V3／隣接見本は `Op::Custom` だけ／GPU parity は §48 に従い tolerance を変えない）とした。これ以上の承認は主張しない。A2（可微分域に合わせた専用判定）は別途承認が要るため実装しない。
- 既存節（§72・§75 の本文）は書き換えず、本節から前方参照する。

### 76.1 実装したもの

- `supports_create_graph`（`tape.rs`）の `MatrixNorm` の payload 判定へ `Nuc`・`Spectral` を足した（外側の網羅 match にワイルドカードは足していない）。公開名の追加なし（`Err` が `Ok` になる受理範囲の拡大のみ）。
- 入口検査 `linalg_norm_rank::check_matrix_norm_svd`（`validate_ancestors` の `validate_stat_varnorm` の後。子テープへ書く前）。親テープに `Op::MatrixNorm` の 1 ノードしか無く `check_svd_triple` は使えないため、ホストの `eval::linalg::svd` を 1 回実行し、同じ述語（空の分解・σ == 0・`decomp::svd_gap_degenerate`）を当てる。SVD の失敗と σ の非有限は `Backward` へ変換して拒否する。±inf は先に `validate_stat_varnorm`（`Kind::L2` へ回した）が拒否する。
- cgrad `linalg_norm_rank::nuc_spectral_cgrad`（`build_cgrads` の `MatrixNorm` 腕）: 子テープ上の入力の写しに `Var::svd` を積み（`SvdU`→`SvdS`→`SvdVh` の連続 push で push 順序契約を満たす）、構造は `g ⊙ (U Vh)`（`Nuc`）／`g ⊙ (u₀ v₀ᵀ)`（`Spectral`）。`k` を経由する結合順で `m×m`・`n×n` を作らない。値は 1 階と同じ `matrix_norm_vjp` を `push_v3` で載せる（`cg.grad` は 1 階と bit 一致）。
- 総括判定 `decomp::guard_matrix_norm_svd`（構造を積む前）: 上流 `g` の有限性、構造の段（`U Vh`・`g·U Vh`）の有限性、二階の上界（`guard_svd` と同じ 4 因子・冪 4・`extra = max(|g|, 1)`）。`guard_svd` は因子 shape の `g` 前提のためスカラー上流には使えず、シグネチャを変えずに別関数にした。新しい定数は無い。拒否は `rollback_to` で `child` を空に戻す。

積む Op は `SvdU`/`SvdS`/`SvdVh`・`MatMul`・`Narrow`・`Contiguous`・`BroadcastTo`・`Mul`・定数葉で、すべて `supports_create_graph() == true`（閉包性）。

### 76.2 設計（§75）からの差・明確化

- **`rounding_ok` は使わない**: 値は V3 でホスト値が入るため、構造の f32 丸めは `cg.grad` の値に効かず、逆伝播の経路だけを決める。段の有限性と二階の上界だけを見る。
- **空行列の非対称**: `Fro`・`One`・`Inf` は空行列を受理し `empty_grad` を返すが、`Nuc`・`Spectral` は空の分解（`k == 0`）として拒否する（§68 の SVD と同じ）。
- **`Spectral` の保守的拒否**: 二階の `svd_vjp` が全ペアの縮退で失敗するため、最大 σ だけが可微分域でも、下位 σ のみが縮退・0 の入力は拒否する（§75.2 の保守的な拒否。A2 の対象で本節では扱わない）。
- **NaN**: 入口検査で SVD が非有限の特異値を返す（または収束しない）入力は拒否する。テストで `Err(Backward)`・`child` が空・再試行可で固定した。

### 76.3 テスト

`crates/autodiff/tests/create_graph_linalg_norm_rank.rs` 節 8（縦長・横長・正方の Hessian を 5 点中央差分と REQ-2 判定で突合・1 階と `cg.grad` の bit 一致・単位行列／回転／σ = 0／空／±inf／NaN の拒否と再試行・過大な上流の拒否・`[100000,1]` で m×m を作らない・隣接 `Op::Custom` の fail-closed）。`tape.rs` の `supports_create_graph` 3 テストを反転。facade は `matrix_norm_nuc_spectral_create_graph_via_facade`・`matrix_norm_nuc_spectral_degenerate_is_rejected_via_facade`、`api_surface.rs` の正ガード（`CG_PAYLOAD_EXPECTED`・拒否対応表）を更新。`create_graph_linalg_fft.rs` の「fail-closed に固定した 2 件」は 0 件になったため削除した。

### 76.4 数値契約と保証範囲

- 受理した入力で `cg.grad` は 1 階と bit 一致（V3）。二階は seed の各要素の絶対値 1 以下の範囲で有限差分と REQ-2 判定で一致する。
- 孫テープ（三階の機構）は `guard_svd` の桁落ち見積りで保守的に拒否されうる（§68.2 と同じ）。テストは拒否なら `Err(Backward)` かつ孫テープが空であることを確かめる。
- tolerance 定数・baseline・SVD の `1e-9`・`STAGE_BOUND_GUARD`・FMA 契約・ガードレール閾値は変えていない。

### 76.5 GPU（未実測）・スコープ外・変えていないもの

- GPU 実機（CUDA・Metal）は未実測（#3857・#3859）。`create_graph_gpu_parity.rs` の `reject_matrix_norm_nuc` は今後受理されるため縮退入力の拒否 `reject_matrix_norm_nuc_degenerate` へ変えた。`linalg_matrix_norm_nuc`／`spectral` の実機比較ケース（MatMul の形状列挙を伴う）は実機側の作業と合わせて追加する。
- スコープ外: A2、f64 テープ（#3722）、三階以上の保証、公開名の追加。
- ホストの SVD を入口・cgrad・子テープ再生で複数回行う費用は §75.3 で受容済み。
- 変えていないもの: `svd_vjp`・`matrix_norm_vjp`、forward、`Tape::backward`、`Op` の payload、`AutodiffError` の variant、`guard_svd` のシグネチャ、依存、`docs/spec`。

## 77. 実装記録（イシュー #3954・親 #3719 系。既定 `CrossEntropyLoss` の create_graph の相殺の総括判定）

### 77.0 位置づけ

- 状態: 実装済み。#3947（#3800）のレビューで発見された §55.2（相殺の総括判定）の漏れの修正である。#3767 で承認済みの B 区分の方針の範囲内の欠陥修正で、新たな承認を上乗せしては主張しない。

### 77.1 原因

- 既定オプションの `cross_entropy_loss`／`cross_entropy_loss_with`（既定値）は `Op::CrossEntropyLoss` に落ち、`build_cgrads` の腕は構造 `s_b⊙(softmax(x) − onehot)` を相殺の総括判定なしで積んでいた。
- 確信度の高い行では f32 の Softmax の VJP `y(1−y)` が、`y_t` が 1 に丸まって 0 になる。例: logits=[0, 20]・target=1 の f64 参照は `y0·y1 ≈ 2.06e-9`。上流係数が 1e4 なら 2.06e-5、1e6 なら 2.06e-3 になり、REQ-2 の統一複合判定を外れる値を沈黙で返していた。
- `CrossEntropyLossWithOptions` 側は §55.2 の `cewo_cancel_check` で拒否済みだった。既存テスト `cewo_confident_row_softmax_curvature_is_rejected_or_exact` は `class_weight=[1,1]` を明示して CEWO へ迂回しており、既定側が検査の外に残っていた。

### 77.2 修正

- `loss_class.rs::ce_cancel_check` を追加し、`Op::CrossEntropyLoss` の腕で子テープへ何かを積む前に呼ぶ。既定 CE は CEWO の特殊ケース（`A = 1`・`B = onehot`・`W = n`、重み全 1・ε = 0・ignore なし）なので `cewo_cancel_check` をそのまま再利用し、構造は変えない。
- 非有限の `g` を新たに拒否することはしない（既存の受理挙動を保つ。NaN は素通し、inf は上界が非有限になり自然に拒否される）。CEWO 並みの `stage`／`reject_inf` の厳格化は本節のスコープ外。
- 範囲外の target は 1 階・onehot と同じくスキップする。計算量は O(N·C)（外れる行のみ O(C²)）。

### 77.3 保証範囲

- 保証は判定を通った入力に限る（§55.2・§27.3 と同じ書き方）。拒否は保守的で、許容内の入力も拒否しうる。確信度の高い行で上流係数が大きい場合や C が大きい場合が該当する。三階以上と、1 要素でない seed の縮約の相殺は対象外。

### 77.4 テスト

- `crates/autodiff/tests/create_graph_loss_class.rs` の `ce_default_confident_row_softmax_curvature_is_rejected_or_exact`（Sum・Mean(n=1)・既定オプション委譲。係数 1・1e2・1e4・1e6・1e10 を振り、受理なら f64 閉形式と REQ-2 で一致、拒否なら `child` が空、1e4 以上は拒否）と `ce_default_moderate_logits_still_accepted`（通常の logits は受理され続ける）。
- 変異確認（実測）: `ce_cancel_check` を即 `Ok(())` にするとプローブは 1e4 以上の係数の受理で失敗した。確認後に元へ戻した。
- 既存の create_graph 系テストは無変更で通る。

### 77.5 GPU

- 1 階は既定 CE のホスト／デバイス経路に変更なし。親の変更は検査のみで、GPU 実機 parity は未実測のまま（`#[ignore]`、baseline は作らない）。

### 77.6 変えていないもの

- tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・1 階の VJP・forward・依存・`docs/spec`・公開 API。

## 78. 実装記録（イシュー #3965。`logcumsumexp` の 1 階 VJP の共通オフセット修正）

### 78.1 症状と原因

- `tensor_core::cumulative::logcumsumexp_vjp_host` は f64 の prefix `out` の差 `exp(out[j] - out[j+1])`・`exp(x - out)` を係数にしていた。`x` が大きいと f64 でも `x + ln 2 == x` と丸まり、係数の情報が消える。
- 素の `Tape::backward` で `x=[1e30,1e30]` が `g=[0,1]` で `[1,1]`（真値 `[0.5,0.5]`）、`g=[1,1]` で `[2,1]`（真値 `[1.5,0.5]`）になっていた。create_graph は §64 で拒否側に倒していたが、1 階そのものは誤ったままだった（§64.4 の「既知の差」）。

### 78.2 修正

- 係数を `out` を経由せず入力どうしの差だけから作る（PR #3959 の `lcse_ref_coeffs` と同型）。prefix 最大値 `m[k]` と正規化和 `Z[k] = Σ exp(x[i] - m[k])` を `lead[k] = Z[k-1]·exp(m[k-1] - m[k])`・`Z[k] = lead[k] + exp(x[k] - m[k])` で求め、`c[j] = lead[j+1]/Z[j+1]`・`w[j] = exp(x[j] - m[j])/Z[j]`。指数の引数は常に 0 以下で、共通オフセット不変・overflow なし。逆向き再帰 `T[j] = g[j] + c[j]·T[j+1]`・`d_x[j] = w[j]·T[j]` は従来と同じ。
- 参照（`lcse_ref_coeffs`）は create_graph の独立な突き合わせ（§64.2）のため実装を共有しない。
- 非有限（NaN・±inf）を含む lane は従来の prefix の差の式のまま残した。実測で、新式をそのまま使うと `[inf, 0]`（旧 `[NaN, 0]`→新 `[NaN, NaN]`）・`[0, inf]`（旧 `[1, NaN]`→新 `[NaN, NaN]`）のように NaN／有限のクラスが変わり、PyTorch fixture との一致数（`cumulative_parity` の 9 一致・4 不一致）が 8 一致に後退したため。非有限 lane の値・クラスは bit 同一で、拒否もしない。

### 78.3 旧実装との差の実測

- `cfg(test)` の旧式 `logcumsumexp_vjp_legacy` と、決定的な LCG 入力（`n` 1〜64 × スケール 0.5／8／40）6240 要素を比較した。f32 downcast 後の bit 差は 0 件、最大 ULP 差 0（実行環境 x86_64 Linux。libm 依存のため他環境での bit 一致は保証しない）。一般には式が変わるので bit 一致は保証しないが、REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）内に収まることを必須アサートにした。
- rank 3（`dim` 0／1／2）の多 lane でも旧式と一致し、run-to-run で bit 同一。`x=[-1000,1000]` で有限。f32 で厳密な +128 シフトで結果が一致（共通オフセット不変）。

### 78.4 GPU・変えていないもの

- GPU（CUDA・Metal・ROCm）に `logcumsumexp` の VJP カーネルは無い（`crates/backend-{cuda,metal,rocm}/src` を grep して該当なし。backend-cpu の `scan_logcumsumexp` は forward のみ）。1 階はこのホスト関数を全バックエンドが共用するので GPU の修正は不要。GPU 実機 parity は未実測のまま、新しい baseline は作らない。
- create_graph: 構造側の `c32 = exp(ol[j]-ol[j+1])`（f32 の `out` から作る）は変えていないので、`[1e30,1e30]` 等は係数の照合・第 2 軸で引き続き拒否される。ホストの 1 階の照合だけが受理に変わり、`host_ref_check_rules` と `logcumsumexp_check_rejects_common_offset_loss` の期待値を更新した。
- テスト: `tensor-core` の `vjp_resists_common_offset` ほか、`cumulative_parity.rs` の `logcumsumexp_first_order_resists_common_offset`。
- tolerance 定数・baseline・ガードレール閾値・FMA 契約・依存・`docs/spec`・公開 API のシグネチャは不変。

## 79. 実装記録（イシュー #3955・親 #3719 系。create_graph の総括判定の補助関数の共通化と WeightNorm の拒否範囲の縮小）

### 79.0 位置づけ

- 状態: 実装済み（Tier A・Tier B）。起票は 2026-11-02 の所有者承認（#3955 本文）。#3767 で承認済みの B 区分の方針の範囲内で、tolerance・baseline・`STAGE_BOUND_GUARD`・依存・公開 API は変えない。新たな承認は上乗せして主張しない。

### 79.1 Tier A: 補助関数の共通化（挙動不変）

- 新規 `crates/autodiff/src/create_graph/judge.rs` に、`loss_class.rs`・`loss_regression.rs`・`loss_binary_margin.rs`・`norm_reparam.rs` で複製されていた次を集約した。`stage`・`upstream_abs`／`upstream_scale`／`upstream_scale32`・`check_g_cotangent`・`dense`・`reject_inf`・`rounding_coeff`・`struct_check`。
- エラー文面は族ごとの `invalid`（族名と節番号つき）なので、共通関数は `reject: fn(&str) -> AutodiffError` を引数に取る。各モジュールには同名の薄いラッパーを残し、呼び出し箇所とメッセージは byte 同一。
- NaN の扱いが 2 系統ある事実は統合せず並置した。loss 系（`stage`・`struct_check`）は NaN レーンを素通しし、norm 系（`stage_strict_ok`・`struct_check_unscaled`）は段検査の NaN を拒否し、`m` が NaN の有限要素も拒否する。
- 対象外（形が異なるため触っていない）: `linalg_fft.rs` の `stage_ok`／`rounding_ok`（bool 返し）、`create_graph_norm.rs::stage`、`scatter_reduce_prod.rs::stage_bounds`。

### 79.2 Tier B: WeightNorm の見積りを丸めの一次伝播へ置き換える

- 原因: 従来の見積り `(|V_str − V| + coeff·M)` は、`coeff` が全演算の丸めを一次で数えた係数で、`M` が各項の絶対値和である。同じ中間値（`n_s` 等）を複数の項が共有し、共有した丸めの誤差が項の間で打ち消し合う式（Hessian 対角に値の数百倍の項が相殺する要素）でも、各項の丸めを独立に足すため過剰に拒否した。PR #3950 は facade／GPU parity のテスト入力を下げて回避していた。
- 実測（Step 0）: facade 入力の拒否は `entry_check`（二階の総括判定）由来で、値 1.017e-2 の要素に対し、演算ごとに独立な誤差として足す running error bound（丸め単位 `u`）では 1.15e-5 と見積もられ、閾値（絶対 1e-5、相対は `5.09e-6`）を超えた。丸めの事象ごとの一次式で追うと 4.26e-6 で収まった。
- 実装: `norm_reparam.rs` に数値型 `Lin` を追加した。値は f64 の参照値と、誤差の一次式 `Σ cₖ·δₖ`（`δₖ` は k 番目の丸め事象。`|δₖ| ≤ μₖ`）で、上界は `Σ|cₖ|·μₖ`。各演算の結果ごとに新しい事象 `μ = u·|r| + 2^-150`（`u = 2^-24`）を足す。定数は f32 へ丸めた誤差を厳密に計算した事象（f32 で厳密な値は事象なし）。多項の和（`Num::total`。`ss`・`dg`・逆伝播の蓄積）は、実カーネルの和の順序に依らないよう各項の一次式を足したうえで `γ_{n−1}·Σ|vᵢ|` を 1 つの独立な事象にする。`wn_fwd`／`wn_rev` の縮約はこの `total` 経由に変えた（`f32` の再現は先頭から逐次で従来と同じ丸め）。判定は `|V_str − V| + 一次の上界·(1 + 16·N·u)` を従来と同じ閾値で比べる（`N` は事象の総数。`16·N·u ≥ 0.01` は拒否）。
- 適用範囲: WeightNorm のグループの幅が 8 以下で、`groups × 6000·rest²`（実測で幅 8 が約 4e5 反復相当）が `2^26` 以内のテンソルに限る（テンソル単位で選ぶ）。幅が広い、またはグループが多いテンソルは従来の `Rf` と `coeff·M` のまま（拒否範囲は従来と同じ。走査量の上限 `JUDGE_BUDGET` は変えていない）。LRN・SpectralNorm・`shadow_check`（構造を積んだ後の 1 階の照合）は変えていない。
- 仮定: 除算・平方根を含め IEEE 754 の正しい丸めを仮定する（CPU・CUDA の既定と、Metal の `MathMode::Safe` + `Precise` の想定）。丸めを 2 倍にすると上の入力は `5.84e-6` で拒否に戻る。GPU 実機は未実測。
- 二次項: 一次近似の二次項は事象数に比例する余裕係数で覆う。厳密な証明ではなく、soundness テストで実測と突き合わせている。

### 79.3 拒否範囲の変化

- 受理に変わる: PR #3950 が下げた 2 入力（facade の `z = [0.3, -0.8, 0.5, 1.0, 0.7, 0.4, 1.5, 0.9]`、GPU parity の `g.mul(&g)` を外した形）。CPU で二階が f64 参照と REQ-2 で一致する。
- 拒否のまま: 既存の拒否プローブ（`*_is_rejected*` 群）は無変更で通る。相殺が実際に大きい入力は `|V_str − V|` の項が見えるため拒否される。
- 変えていない: LRN・SpectralNorm の拒否範囲、幅が 8 を超える・グループが多い WeightNorm、`JUDGE_BUDGET`、`STAGE_BOUND_GUARD`。

### 79.4 保証範囲

- 保証は判定を通った入力に限る（§55.2・§57.2 と同じ書き方）。拒否は保守的で、許容内の入力も拒否しうる。対象外は §57.2 と同じ（1 要素でない seed の縮約、三階以上、GPU の演算順・実装差）。

### 79.5 テスト

- `crates/autodiff/tests/create_graph_norm_reparam.rs::weight_norm_ordinary_cancelling_hessian_is_accepted_and_matches_f64`: 上の 2 入力が受理され、二階が f64 の二階中央差分参照と REQ-2 で一致する。
- `norm_reparam.rs` の `lin_bound_covers_f32_deviation_for_weight_norm_sweep`: 乱数・スケール（振幅 1e-3〜1e3）・幅 2〜8 の掃引で、f32 の再現と和の順序を変えた再現の実測の誤差が上界を超えないこと、上界が桁違いに緩くないことを確かめる。
- 変異確認（実測）: `Lin::bound` を 0 にすると soundness テストが失敗する。既存の拒否プローブは `|V_str − V|` の項で拒否されるため変わらず通る（上界を 0 にしても失敗しない）。
- facade の `weight_norm_create_graph_via_facade`・GPU parity の `run_norm_reparam_weight_norm` は入力を元に戻した（GPU 比較は `#[ignore]` のまま）。

### 79.6 未着手（後続候補）

- `loss_class` の行系の見積り、`JUDGE_BUDGET`（2^27）の見直し、SpectralNorm の `shadow_check` の `rounding_coeff(N+4)`、幅 8 超の WeightNorm への適用（係数列の疎化が前提）。Issue は未起票（起票は所有者承認後）。

### 79.7 変えていないもの

- tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・FMA 契約・依存・`docs/spec`・公開 API。GPU 実機 parity は未実測。

## 80. 実装記録（イシュー #4074 系・親 #4097／#4101。`Lin` の共通化と WeightNorm の一次伝播の適用範囲）

### 80.0 位置づけ

- §79 で入れた丸めの一次伝播の数値型 `Lin` を、SpectralNorm・LRN（#4073）や損失のクラス軸系（#4071）が使えるよう共通モジュールへ切り出す系統の記録。本節は挙動不変のリファクタで、新たな承認は主張しない。兄弟（#4076〜#4078・#4082）の記録は後続の小節へ追記する。

### 80.1 #4075: `Num`・`Lin` の `create_graph/lin.rs` への切り出し

- 移したもの: `Num` trait と `impl Num for f32`、`Lin`・`LinArena`・`LIN_ARENA`・`LIN_U`・`LIN_TINY`・`LIN_REST_MAX`・`LIN_BUDGET`・`lin_group_cost`・`lin_reset`・`lin_mark`・`lin_truncate`・`lin_events`・`lin_comb`・`impl Num for Lin`・`entry_check_lin`。
- 残したもの: norm 専用の `Rf`・`Dm`・`entry_check`・`*_coeff`・`JUDGE_BUDGET` 等（`norm_reparam.rs`）。
- `entry_check_lin` は `judge::Reject`（`reject: fn(&str) -> AutodiffError`）を最後の引数に取る。呼び出し側（`wn_group_judge`）は従来の `invalid` を渡すので、エラー文面（`format!` のリテラルと族名・節番号の接尾辞）は byte 同一。
- 可視性は `pub(super)` に留めた（`create_graph` は private モジュール）。`Lin` のフィールドと補助関数は `lin.rs` 内に閉じる。
- テスト: `F32Rev`・`lin_bound_covers_f32_deviation_for_weight_norm_sweep`・`wn_group_judge_modes_agree_on_easy_group` を `lin.rs` へ移した（中身は不変）。これらが使う `wn_fwd`・`wn_rev`・`WnSeed`・`WnFwd`・`wn_group_judge`・`wn_coeff`・`pow2` を `norm_reparam.rs` で `pub(super)` に上げた。
- 変えていないもの: tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`／`LIN_BUDGET` の値・拒否範囲・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測（`#[ignore]` のまま）。

### 80.2 #4076: `Lin` の判定時間の実測（幅・グループ数・内訳・幅の上限）

- 位置づけ: 計測のみ。判定・定数・拒否範囲は変えない（新たな承認は主張しない）。`lin_group_cost`・`LIN_REST_MAX`・`LIN_BUDGET` の見直しは #4082、確保・clone の削減は #4077、疎化は #4078 の担当で、本節の計測と数値を前提にする。
- 計測テスト: `crates/autodiff/src/create_graph/lin.rs` の `tests::lin_judge_cost_profile`（`#[ignore]`・通常の CI では走らない）。再実行: `cargo test -p fandhe-ai-autodiff --release --lib -- --ignored --nocapture --test-threads=1 lin_judge_cost_profile`（stderr に `LINPROF` 行。所要は約 35 秒）。判定ループは本番の `wn_group_judge_with::<Lin>` と同じ列を、最初の拒否で打ち切らず全要素検査する版で（forward の `same_nan` 照合だけ省く）、内訳は `#[cfg(test)]` の計数器（`LIN_PROF`。非テストビルドには存在しない）から読む。`wn_judge_cost` は換算のため `pub(super)` に上げた。

#### 実行環境

| 項目 | 値 |
|------|----|
| CPU | 13th Gen Intel(R) Core(TM) i7-13700K（論理 10 コア・x86_64。計測は 1 スレッド） |
| OS | Linux 7.0.0-34-generic |
| rustc | 1.98.1 (48a229cea 2026-09-01) |
| ビルド | `cargo test --release`（ワークスペースは `[profile.dev]` のみ上書き。release は既定の opt-level 3・LTO なし）、`--test-threads=1` |
| 方法 | ウォームアップ 1 回の後 5 回計測の中央値（1 回が 6 s 超なら 3 回。今回は全て 5 回）。入力は決定的な LCG の振幅 1 の `v`・`up`、`g` は [0.05, 2.05) |
| 注意 | 他の並列作業がある共有機で 2 回走らせた。幅 4 以上は 2 回で ±5% 以内で一致。幅 2 は 1 回目 12.9 µs・2 回目 7.4 µs と負荷で揺れた。表は 2 回目 |

#### 表 1: 幅の軸（1 グループ当たり。2 回目の実行）

| 幅 | 時間（中央値） | 隣接幅との指数 | N（Dv／Dg） | 16·N·u | 確保（回／要素／バイト） | clone（回／要素） | make 回数 | 本番判定 |
|---:|---:|---:|---:|---:|---|---|---:|---|
| 2 | 7.4 µs | - | 53／48 | 0.00005 | 117／2,382／38,112 | 6／45 | 129 | 受理 |
| 4 | 25.6 µs | 1.79 | 89／84 | 0.00008 | 321／11,038／176,608 | 10／117 | 315 | 受理 |
| 8 | 123.4 µs | 2.27 | 161／156 | 0.00015 | 1,017／61,722／987,552 | 18／357 | 927 | 受理 |
| 16 | 667.5 µs | 2.44 | 305／300 | 0.00029 | 3,561／398,050／6,368,800 | 34／1,221 | 3,111 | 受理 |
| 32 | 4.29 ms | 2.68 | 593／588 | 0.00057 | 13,257／2,822,322／45,157,152 | 66／4,485 | 11,319 | 受理 |
| 64 | 45.6 ms | 3.41 | 1169／1164 | 0.00111 | 51,081／21,171,538／338,744,608 | 130／17,157 | 43,095 | 受理 |

- 確保・clone は 1 グループ（全 seed）分の計数。バイトは要素数 × `size_of::<(u32, f64)>()`（16）で、`Vec` のヘッダ・容量の余りを含まない。確保は `lin_comb` の出力、clone は `terms_of`（`negate`・`root`）。確保の要素数は幅 8→64 で約 343 倍（幅の指数約 2.8）、時間は約 369 倍（指数約 2.85）で伸び方が近い。clone は要素数で確保の 1 % 以下。
- 全幅で全要素が受理（拒否 0）。検査した要素数は幅 2〜64 で 14／44／152／560／2,144／8,384。

#### 表 2: グループ数の軸（1 グループ当たり）

| 幅 | グループ数 1 | 16 | 128 |
|---:|---:|---:|---:|
| 8 | 136.7 µs | 126.4 µs | 129.2 µs |
| 32 | 4.24 ms | 4.20 ms | 未実測（所要が長いため上限を設けてスキップ） |

グループごとに `lin_reset` を挟むため、1 グループ当たりの時間はグループ数にほぼ依らない（幅 8 で 8% 以内。1 グループのみの行が高いのは初回のキャッシュ・確保の分と見られるが、原因の切り分けは未実施）。

#### 表 3: 反復相当（`wn_judge_cost` 換算）

`Rf` 経路（`use_lin = false`）の 1 グループ時間を `wn_judge_cost(1, rest)` で割った 1 反復当たり時間で、`Lin` の本番経路の時間を割った値。採用した入力は全幅で 1 回目に受理された（試行回数 1）。

| 幅 | `Rf` の 1 グループ | `Rf` の 1 反復 | `Lin`（本番経路）の 1 グループ | `Lin` の反復相当 | `lin_group_cost`（現行値） |
|---:|---:|---:|---:|---:|---:|
| 2 | 567 ns | 7.0 ns | 7.2 µs | 1.0e3 | 2.4e4 |
| 4 | 1.18 µs | 5.4 ns | 24.9 µs | 4.6e3 | 9.6e4 |
| 8 | 2.66 µs | 4.1 ns | 121.6 µs | 3.0e4 | 3.84e5 |
| 16 | 7.10 µs | 3.2 ns | 651.6 µs | 2.0e5 | 1.54e6 |
| 32 | 20.0 µs | 2.5 ns | 4.19 ms | 1.7e6 | 6.14e6 |
| 64 | 68.2 µs | 2.2 ns | 45.0 ms | 2.0e7 | 2.46e7 |

#### 幅の上限（`16·N·u < 0.01`）

- `N` は幅に対し線形で、Dv の最大は `18·rest + 17`（幅 2〜64 の 6 点で一致）、Dg は 5 小さい。`N < 0.01 / (16·u) = 10485.76` を満たす最大の幅は **581**（`N = 10,475`、`16·N·u = 0.00999`）、582 で `N = 10,493`（0.01001）となり `slack < 0.01` を外れる。581／582 の `N` は探索（倍々＋二分探索）の後に実際に数え直した値で、別の乱数入力 5 通りでも一致した（入力に依らず幅で決まる）。582 の入力は本番の `wn_group_judge(use_lin = true)` で拒否された。探索は検査を省いた 3 seed（`Dg`・先頭と末尾の `Dv`）の逆伝播だけで `N` を数える `n_probe` を使い、幅 2〜64 で全走査の `N` と一致することを確認した。
- 幅 581 付近の判定時間は未実測（`N` の数え上げのみ）。表 1 の傾向（指数 2.4〜3.4）が続くなら slack 条件より前に走査量（時間）が制約になるが、これは外挿であり実測ではない。

#### 既存記述との照合

- 「幅 8 で約 4e5 反復相当」: 実測は 3.0e4 反復相当で、現行値 `lin_group_cost(8) = 3.84e5` は約 13 倍の過大見積り。過大の度合いは幅で変わり（幅 2 で約 23 倍、4 で約 21 倍、16 で約 7.6 倍、32 で約 3.7 倍、64 で約 1.2 倍）、幅 64 ではほぼ一致する。1 反復の時間が幅で 7.0→2.2 ns と変わるため、換算自体が幅に依存する点に注意。
- 「幅の 2 乗に比例」: 実測の指数は 1.8（幅 2→4）から 3.4（32→64）へ増え、幅 8→64 の平均で約 2.85。幅が大きいほど 2 乗より急で、現行式は幅 64 を超えると過小になりうる（幅 128 以上は未実測）。時間と並んで伸びるのは係数列の確保（`lin_comb` の出力）の要素数。
- 食い違いは据え置き（値の見直しは #4082、確保・clone の削減は #4077）。`lin_group_cost` のコメントは本節への参照に改めた（値は不変）。

#### 変えていないもの

tolerance 定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`／`LIN_BUDGET`／`lin_group_cost` の値・拒否範囲・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（`#[ignore]`。Linux の値を GPU の代わりにしない）。

### 80.3 #4077: `Lin` の係数列の確保・clone の削減（平坦な領域）

- 位置づけ: 性能改善のみ。上界の値・事象の数・受理／拒否は bit 単位で変えず、判定・定数・拒否範囲は変えない（新たな承認は主張しない）。`lin_group_cost`・`LIN_REST_MAX`・`LIN_BUDGET` の見直しは #4082、疎化・残余事象への集約は #4078 の担当で、本節の値と前後比較テストを前提にする。
- 動機: §80.2 は時間の伸び（幅 8→64 で指数約 2.85）が `lin_comb` の確保要素数の伸び（約 2.8）と近いこと、clone は確保の 1 % 以下であることを示した。主対象は `lin_comb` の出力の確保と `total` の逐次併合の中間列で、clone の除去は副次的。

#### 変更内容

- 領域を「全値の係数列を連結した 1 本のバッファ `coefs` ＋ 値ごとの `(start, len)`（`spans`）」へ変えた（旧: 値ごとの `Vec`）。`Lin { v, id, t }` の形は不変で `Copy` のまま。演算の結果は常に `coefs` の末尾へ追記し、書いた列は後から書き換えない。mark 後に作った値の列は mark 時点の `coefs.len()` より後ろにあるので、`lin_truncate` は 3 つの長さ（値の数・`coefs`・事象の数）を戻すだけで済み、容量は次の seed へ使い回す。`lin_reset` は従来どおり領域を解放する（判定後に大きな容量を thread-local へ残さない）。
- `lin_mark` は不透明な `LinMark` を返す（呼び出し側 `norm_reparam.rs` は無変更）。
- `lin_comb` は、結果を `coefs` の末尾へ直接書く `merge_lin`（演算式・順序は旧実装と一字一句同じ。FMA を使わず、係数 0 の項も落とさず、事象の重複除去もしない）に置き換えた。`negate`・`root` は clone の `Vec` を作らず `coefs` の末尾へ写してから係数を書き換える（`terms_of` は削除）。1 つの値を作る処理は `borrow_mut` 1 回の中で読み取りと追記を行い、`LIN_ARENA.with` を入れ子にしない。`unsafe`・`set_len` は使っていない。
- `total` は旧実装の逐次併合（`acc = 1·acc + 1·x`）と同じ演算式・順序のまま、中間の和を領域の作業バッファ 2 本で交互に持つ（項ごとの確保をしない）。先頭の入力は `1.0·c` が厳密なのでそのまま写す。
- 採らなかった案: 全入力の列を連結して事象で安定ソートし、事象ごとに左から足し込む案（O(L log L) で確保も 1 回）。bit 同一は保てたが、実測で旧実装より遅かった（幅 8: 約 160 µs 対 124 µs、幅 32: 約 6.3 ms 対 4.1 ms、幅 64: 約 49 ms 対 44.5 ms。`comb` を `split_at_mut` で書く最適化を入れた後も同じ）。比較コストが併合より高いためと見られる（原因の切り分けは未実施）。併合の確保をなくす現行案へ切り替えて改善に転じた。

#### 計数器の意味の変更

`#[cfg(test)]` の `LIN_PROF`（非テストビルドには存在しない）の意味を定義し直し、`write_entries` を足した（配列は 6 要素）。

| 添字 | 旧（§80.2） | 新（本節） |
|---|---|---|
| `allocs`／`alloc_entries` | 係数列ごとの新規確保の回数／予約要素数 | 領域（`coefs`・`scratch`・`scratch2`）の容量が増えた回数／増えた要素数 |
| `clones`／`clone_entries` | `terms_of` の clone | 常に 0（clone しない） |
| `makes` | 領域へ積まれた値の数 | 同じ |
| `write_entries`（新設） | なし | 係数列へ書いた要素数（`coefs` の出力と `total` の併合結果の合計） |

旧実装の「確保の要素数」は `lin_comb` の入力長の和（≒書き込み量）なので、`write_entries` と並べて仕事量を比べられる。`write_entries` は併合結果の書き込みを含むため、旧の確保要素数より 5〜13 % 小さい（幅 64: 18.4M 対 21.2M）。仕事量の減少ではなく、確保の回数が桁違いに減ったことが本節の主な変化。

#### 実行環境

§80.2 と同じ（i7-13700K・Linux 7.0.0-34-generic・rustc 1.98.1・`cargo test --release`・`--test-threads=1`・ウォームアップ 1 回の後 5 回中央値・同じ LCG 入力）。共有機で揺れるため、変更前（`origin/main` の別 worktree）と変更後を交互に 2 回ずつ走らせ、両方を載せる。変更前の 1 回目の幅 2 は 12.8 µs と負荷で揺れた（2 回目 7.95 µs）。

#### 表 1: 幅の軸（1 グループ当たり。変更前 1 回目／2 回目 → 変更後 1 回目／2 回目）

| 幅 | 時間（中央値） | 比（前の 2 回目／後の 2 回目） | 確保（回／要素） 前 → 後 | clone（回／要素） 前 → 後 | 書き込み要素 後 |
|---:|---|---:|---|---|---:|
| 2 | 12.8／7.95 µs → 5.04／4.97 µs | 1.6 | 117／2,382 → 17／1,228 | 6／45 → 0／0 | 2,269 |
| 4 | 26.7／26.9 µs → 17.2／17.1 µs | 1.6 | 321／11,038 → 18／2,368 | 10／117 → 0／0 | 10,087 |
| 8 | 124.9／124.5 µs → 86.2／85.9 µs | 1.45 | 1,017／61,722 → 20／8,768 | 18／357 → 0／0 | 55,063 |
| 16 | 656／659 µs → 535／532 µs | 1.24 | 3,561／398,050 → 21／33,600 | 34／1,221 → 0／0 | 350,407 |
| 32 | 4.11／4.15 ms → 3.48／3.41 ms | 1.22 | 13,257／2,822,322 → 23／132,672 | 66／4,485 → 0／0 | 2,466,919 |
| 64 | 44.6／44.5 ms → 25.9／25.6 ms | 1.74 | 51,081／21,171,538 → 25／527,424 | 130／17,157 → 0／0 | 18,437,287 |

- 確保の回数は幅 64 で 51,081 → 25（領域の容量が最初の数 seed で育ち、以降は使い回される）。時間の伸びの指数（幅 8→64）は約 2.83 → 約 2.74、書き込み要素の伸びは約 2.80。N（Dv／Dg）・make 回数・検査した要素数・全幅受理は変更前と同一。
- 時間の改善は確保の減り方（桁違い）よりずっと小さい。残る時間の大半は併合そのもの（書き込み要素数に比例）で、これは疎化（#4078）の対象。

#### 表 2: グループ数の軸（1 グループ当たり。前の 2 回目 → 後の 2 回目）

| 幅 | グループ数 1 | 16 | 128 |
|---:|---|---|---|
| 8 | 138.0 → 91.2 µs | 126.5 → 86.0 µs | 128.9 → 85.9 µs |
| 32 | 4.18 → 3.47 ms | 4.15 → 3.44 ms | 未実測（所要が長いため上限でスキップ） |

#### 表 3: `Lin`（本番経路）の 1 グループ時間（`kind=equiv` の `lin_prod_ns_per_group`。前の 2 回目 → 後の 2 回目）

| 幅 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| 時間 | 7.6 → 5.2 µs | 26.0 → 17.0 µs | 121.9 → 86.1 µs | 652 → 524 µs | 4.09 → 3.47 ms | 44.5 → 25.8 ms |

反復相当（`Rf` の 1 反復で割った値）は `Rf` 側の時間も揺れて安定しないため、本節では表にしない（`lin_group_cost` は見直さない。#4082）。

#### 幅の上限

`kind=limit` は変更前後で同一（幅 581: `N = 10,475`、`16·N·u = 0.00999`。582: `N = 10,493`、0.01001。582 は本番判定で拒否）。`N`（事象の数）は不変。

#### 前後比較テストと変異確認

- 参照型 `LinRef`（旧実装を逐語で写した型。`lin.rs` の `tests` 内）と新しい `Lin` を同じ入力で走らせ、値・taint・係数列・上界（`bound`）・事象の数・`entry_check_lin` の受理／拒否が一致することを確かめる。
  - `lin_matches_reference_for_weight_norm_sweep`: 既存の soundness テストと同じ LCG・振幅 3 段で、幅 2〜8 と幅 16・32 の数ケースを全 seed・全出力要素で比較する。
  - `lin_matches_reference_for_random_op_programs`: `k`（f32 で厳密／不厳密・NaN・±inf・極端な値）と `plus`・`minus`・`times`・`over`・`negate`・`root`・`root_grad`・`total`（0 項〜6 項・重複）・`powe`・`pow_grad` を決定的な乱数で組み合わせた 40 本 × 300 手の演算列を、途中の `lin_mark`／`lin_truncate` を挟んで比較する。
  - 比較は NaN を 1 つの bit 列へ正規化し、それ以外は bit 同一で比べる。2 つの NaN の加算が返す NaN の符号・payload は被演算子の順に依存し、コンパイラが可換演算の順を入れ替えうるため（`total` の書き方を変えただけで新旧の NaN の符号が食い違うのを実測した）。NaN であること（NaN 性・taint）自体は一致を要求している。
- 既存の `lin_bound_covers_f32_deviation_for_weight_norm_sweep`・`wn_group_judge_modes_agree_on_easy_group` と `tests/create_graph_norm_reparam.rs` の拒否プローブ・正のプローブは無変更で通る。
- 変異確認（一時的な変更。コミットしない）。いずれも 2 本の比較テストが失敗した: (1) 両方にある項の係数に `1.000_000_000_000_000_2` を掛ける、(2) `total` の併合の `kb` を `0.999_999_999_999_999_9` にする、(3) `negate` の符号を外す。なお IEEE 754 の加算は可換なので、`ka·a + kb·b` を `kb·b + ka·a` に並べ替える変異は bit 同一になり検出対象にならない（変異として不適）。

#### 変えていないもの

tolerance 定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`／`LIN_BUDGET`／`lin_group_cost` の値・拒否範囲・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（`#[ignore]`。Linux の値を GPU の代わりにしない）。

#### 後続への引き継ぎ

- #4078（疎化）: 書き込み要素数（`write_entries`）が残る時間の主因。本節の `write_entries` と時間を基準にし、`LinRef` との前後比較テストを流用できる（疎化で係数列の意味が変わる場合も参照型は変えず、比較の条件を「上界が旧以上であること〈緩めないこと〉」へ定義し直す）。
- #4082（適用範囲）: 本節の表 1・3 が新しい基準値。`lin_group_cost`（現行 `6000·rest²`）は変更前の実測にも過大で、本節の改善でさらに過大になった。

### 80.4 #4078: 小さな誤差項を 1 つの残余事象にまとめて係数列を疎にする

- 位置づけ: 性能改善。判定を緩めない向き（上界は広がる側にしか動かない）の変更で、tolerance 定数・parity baseline・`STAGE_BOUND_GUARD` は変えない。実際に得ていない承認は主張しない。`LIN_REST_MAX`・`lin_group_cost`・`LIN_BUDGET`・`wn` の `use_lin` 条件の見直しと、幅 8 超を本番で受理させることは #4082 の担当で、本節は本番の適用範囲（幅 8 以下）を変えない。
- 動機: §80.3 のとおり、残る時間の主因は併合の書き込み要素数（`write_entries`）で、幅に対しておよそ 3 乗で伸びる。`n_s = √Σv_s²` などのハブ値は全要素の事象を持つため、下流の値の係数列がほぼ密になる。

#### 設計

- 値の上界 `B = Σ|c|·μ` に比べて小さい項（`|c|·μ < θ·B/L`。`L` は列の長さ、`θ = LIN_FOLD_FRAC`）と、既存の残余事象の項を落とし、落とした `Σ|c|·μ` を係数 1 の独立な事象（残余事象）1 つにまとめる（`LinArena::pool_small_terms`）。三角不等式により、まとめた後の上界はまとめる前以上。失うのは相殺だけで、上界は広がる側にしか動かない。落とす量の合計は高々 `θ·B`。
- 適用箇所: 列が伸びる `binary`（`plus`／`minus`／`times`／`over`）・`root`・`total` の、結果の列（自身の丸めの事象を含む）を書いた直後。`k`・`make`・`negate` は対象外、`settle` は従来のまま。`coefs` の末尾の区間をその場で詰めるので確保は増えず、`unsafe`・`set_len` は使わない。
- 残余事象には印を付ける（`LinArena::residual`。`mus` と同じ長さ）。`times` などで残余に係数が掛かって閾値を超えても、疎モードでは次のまとめで無条件に新しい残余へ畳む（祖先の演算ごとに残余が溜まって列が縮まなくなるのを防ぐ）。`lin_truncate` は印の列も `mus` と同じ長さへ戻す。
- まとめる条件: 落とす項（係数 ≠ 0）が 2 個以上のときだけ。1 個だけなら列を変えない（1 個を落として 1 個足しても短くならない）。
- NaN／inf: `B` が有限でない列（NaN の事象〈`unbounded`〉・`0·NaN` を含む）はまとめない。NaN の上界を有限の残余へ畳んで「常に拒否」を受理に変えないため。`B` が有限なら列の全項の `μ` も有限なので、`c = 0` の項を落としても寄与は厳密に 0。
- 浮動小数点の順序: まとめる前の `B` は index 順の一括和、まとめた後は「残す項の和 + 残余」で、f64 の和の結合順が違う。数 ulp の差で上界が下がらないよう、残余の `μ` に `2·L·ε·B` を足す。これでまとめた後の `Lin::bound` がまとめる前以上であることを丸めまで含めて保つ（テストの比較も、`fold` 内の assert は余裕なしの `>=`）。
- 事象数: 残余事象は `N` に数える（`entry_check_lin` の `16·N·u` が大きくなる保守側の変化）。二次項の対象は実際の丸め事象に限るので数えない理屈も立つが、安全側の「数える」を採った。
- 有効範囲: `LinArena::sparse` で opt-in する疎モード。`lin_reset()` は厳密モード（一切まとめない）、新設の `lin_reset_sparse()` が疎モード。本番では `wn_group_judge` の `use_lin` 分岐だけが `lin_reset_sparse()` を呼ぶ。SpectralNorm（`sn_judge`・`sn_judge_margins`）と既存テストは厳密モードのままで、係数列・事象数（`sn_lin_events_max`）・拒否範囲は bit 同一。モードは領域に属し、`lin_mark`／`lin_truncate` では変わらず、グループ先頭の reset で毎回設定し直す。

#### 閾値 `θ` の選定

候補を 2 のべきから選び、(a) §79.2 で受理に戻した 2 入力（facade の `z = [0.3, -0.8, 0.5, 1.0, 0.7, 0.4, 1.5, 0.9]`〈上界 4.26e-6 に対し閾値 5.09e-6 で余裕 約 16 %〉と GPU parity 形）が受理のまま、(b) `tests/create_graph_norm_reparam.rs` の全テストと facade の `weight_norm_create_graph_via_facade` が無変更で通る、を境界の確認に使った。`LIN_FOLD_FRAC` を書き換えて `cargo test -p fandhe-ai-autodiff --test create_graph_norm_reparam` と `cargo test -p fandhe-ai --test create_graph_facade weight_norm` を回した結果:

| `θ` | §79.2 の 2 入力（`weight_norm_ordinary_cancelling_hessian_is_accepted_and_matches_f64`・`weight_norm_create_graph_via_facade`） | 他の WeightNorm テスト |
|---:|---|---|
| 0.125／0.25／0.5 | 受理 | 全て通る |
| 0.75／0.9／1.0／2／8／64 | 2 件とも拒否に変わり失敗 | 他は通る |

- 境界は 0.5 と 0.75 の間にある。0.5 は境界に近すぎる（上の余裕 約 16 % の入力が相手）ため採らず、境界の 2 倍手前の **`θ = 0.25`** を採用した。0.125 は幅 8 以上で書き込み量・時間とも 0.25 より悪い（下表）。
- 変更前後の効果（次節）が幅 32・64 で 0.25 と 0.5 に差がなく、幅 8・16 では 0.5 が速い。速度を最大化するなら 0.5 だが、受理の余裕を優先した。

#### 実行環境

§80.2・§80.3 と同じ（i7-13700K・Linux 7.0.0-34-generic・rustc 1.98.1・`cargo test --release`・`--test-threads=1`・ウォームアップ 1 回の後 5 回中央値・同じ LCG 入力）。GPU は未実測。

#### 計測結果（`lin_sparse_cost_profile`。`#[ignore]`。1 グループ当たり。全要素を検査する走査）

| 幅 | モード（`θ`） | 時間（中央値） | 書き込み要素（先頭の入力） | `N`（Dv／Dg） | まとめた回数／落とした項 |
|---:|---|---:|---:|---|---|
| 8 | 厳密 | 91.7 µs | 55,063 | 161／156 | 0／0 |
| 8 | 疎 0.5 | 35.3 µs | 4,169 | 276／225 | 699／2,764 |
| 8 | 疎 0.25 | 104.6 µs | 15,772 | 273／237 | 498／2,900 |
| 8 | 疎 0.125 | 164.7 µs | 29,726 | 229／194 | 284／1,909 |
| 16 | 厳密 | 540 µs | 350,407 | 305／300 | 0／0 |
| 16 | 疎 0.25 | 181 µs | 50,962 | 412／389 | 995／7,607 |
| 32 | 厳密 | 3.43 ms | 2,466,919 | 593／588 | 0／0 |
| 32 | 疎 0.25 | 349 µs | 61,427 | 1,114／1,040 | 9,882／27,882 |
| 64 | 厳密 | 26.1 ms | 18,437,287 | 1,169／1,164 | 0／0 |
| 64 | 疎 0.25 | 1.40 ms | 303,865 | 2,209／2,071 | 38,210／107,339 |

- 幅 16・32・64 で書き込み要素数が 6.9 倍・40 倍・61 倍減り、時間は 3.0 倍・9.8 倍・18.7 倍速い。幅の軸の時間の伸び（32→64）は指数約 2.9 から約 2.0 になった。受理／拒否の件数は厳密モードと同一（全入力で受理）。
- 幅 8 では `θ = 0.25` はほぼ速度中立（+14 %）。まとめの判定（列を 3 回走査する）の費用が、短い列では書き込みの減少に見合わない。`θ = 0.5` なら速い。
- 本番経路（`wn_group_judge(use_lin = true)`。`lin_judge_cost_profile` の `kind=equiv`、`lin_prod_ns_per_group`。1 グループの受理される入力、§80.3 表 3 の「後の 2 回目」と比較）: 幅 2: 5.2 → 8.2 µs、4: 17.0 → 22.7 µs、8: 86.1 → 68.0 µs、16: 524 → 168 µs、32: 3.47 ms → 344 µs、64: 25.8 ms → 1.41 ms。幅 4 以下はまとめの判定の費用で遅くなる（+57 %・+34 %）。本番の適用範囲は幅 8 以下で、幅 8 は 21 % 速くなる。幅 4 以下の費用は絶対値で数 µs 〜 6 µs に留まる。最小の列長でまとめを省く案（`len < 32`）も試したが、幅 8 以上が遅くなり（幅 8: 94 µs、32: 927 µs）採らなかった。
- `N` は疎モードで増える（残余事象を数えるため）。幅 8 で約 1.7 倍（273）。`16·N·u < 0.01` の上限 `N ≤ 10,485` には遠い。`lin_judge_cost_profile` の `kind=limit` は従来どおり厳密モードの走査（581／582）で、疎モードでは動きうるが、本番は幅 8 以下なので判定には現れない（`assert!` は成立）。

#### 解析との照合

ハブ値 `n_s` の扇の入り口の項（各 `v_s` 由来の事象）は、`B` に対する比が小さい（概算で `2/(r(r+4))` 程度。本節では解析式そのものは検証していない）ので、幅が広いほど落とされる項が増える。実測は幅 64 で 1 回のまとめ当たり平均 2.8 項を落とし、書き込みが 61 倍減った。幅 8 以下では効果が小さい（上の表）。効果が小さい幅があることもそのまま記録する（受け入れ条件は正しさで、速度の約束ではない）。

#### テスト

- 参照は厳密モードの `Lin`（まとめない旧挙動と bit 同一であることは `lin_matches_reference_*`〈`LinRef` との比較〉が固定している）。
  - `sparse_lin_never_looser_than_exact_for_weight_norm_sweep`（受け入れ条件 1・下流まで）: 幅 2〜32 の掃引を両モードで走らせ、全 seed・全出力要素で値と taint が bit 同一、疎の上界 ≥ 厳密の上界（相対 1e-12 の余裕）、事象数が減らない、疎で受理なら厳密でも受理、を確かめる。まとめが実際に起きる（回数 > 0）ことも確かめる。
  - `sparse_fold_never_shrinks_bound_for_random_op_programs`（受け入れ条件 1・まとめた時点）: 決定的な乱数の演算列 40 本 × 400 手。`LinArena::pool_small_terms` の末尾（`#[cfg(test)]`）が、疎モードで走る全テストの全まとめ箇所で「まとめた後の上界 ≥ まとめる前の上界」（余裕なし）を assert する。
  - `lin_bound_covers_f32_deviation_for_weight_norm_wide_sweep`（受け入れ条件 2）: 幅 2〜8 を中心に 12・16・24・32 を混ぜた掃引で、f32 と和の順序を変えた再現の実測の誤差が疎モードの上界 × `(1 + 16·N·u)` 以内（検査 > 1000・`tight > 0`）。
  - `sparse_fold_leaves_non_finite_bounds_alone`: NaN の上界はまとめず NaN のまま・常に拒否、`0·NaN` も NaN のまま。
  - `wn_judge_uses_sparse_mode_and_reset_restores_exact`: 本番の WeightNorm 判定は疎モード、`lin_reset` は厳密モードへ戻す、`lin_mark`／`lin_truncate` はモードを変えない。
- 無変更で通るもの: 幅 8 以下の `tests/create_graph_norm_reparam.rs` 全 31 件（本番経路なので疎モードで判定）、facade の `weight_norm_create_graph_via_facade`、SpectralNorm の `sn_*`、既存の `lin_*`・`settle_*`・`total_*`。

#### 変異確認（一時的な変更。コミットしない）

| 変異 | 失敗したテスト |
|---|---|
| `Lin::bound` を 0 にする | `lin_bound_covers_f32_deviation_for_weight_norm_wide_sweep` ほか soundness 系 6 件 |
| 残余事象を列に足さない（項を落とすだけ） | wide sweep・`sparse_lin_never_looser_*`・`sparse_fold_never_shrinks_*`・`wn_group_judge_modes_agree_on_easy_group` ほか計 5 件 |
| 残余の `μ` を半分にする | 同上 5 件 |
| `B` が非有限でもまとめる | 失敗なし（等価に近い変異）。NaN の項は `w < thr` が偽、`B = inf` では inf の項は `inf < inf` が偽で残るため、`is_finite` の分岐は防御的で、無くても結果は変わらない。分岐は保守側に残した |

#### 変えていないもの

tolerance 定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`／`LIN_BUDGET`／`lin_group_cost` の値・`wn` の `use_lin` 条件・SpectralNorm の判定・拒否範囲（既存の拒否プローブと正のプローブは無変更で同じ結果）・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（`#[ignore]`。Linux の値を GPU の代わりにしない）。

#### 後続への引き継ぎ

- #4082（適用範囲）: 本節の表が疎モードの基準値。幅 16 で 168 µs、幅 32 で 344 µs と、`lin_group_cost`（`6000·rest²`）は引き続き大幅に過大。幅 8 超を本番で受理させる場合は、`16·N·u` の `N`（疎モードで約 1.7 倍）、§79.2 入力と同じ余裕の確認（`θ` の境界）、幅 8 超の受理テストを併せて見る。SpectralNorm への疎モードの適用は本イシューでは行っていない（必要なら #4073 系で別途扱う）。

### 80.5 #4082: WeightNorm の `Lin`（疎モード）の適用範囲を幅 8 超へ広げる

- 位置づけ: #4074 の起票の範囲内の内部判定の見直し。新たな承認は主張しない。判定を緩めるのではなく、過大だった走査量の見積り（`lin_group_cost`）と幅の上限（`LIN_REST_MAX`）を実測から決め直し、幅 8 超でも従来の `Rf` + `coeff·M` より厳密な `Lin`（疎モード）で判定する。#4076（§80.2）・#4077（§80.3）・#4078（§80.4）の計測・実装が前提。
- 計測テスト: `crates/autodiff/src/create_graph/lin.rs` の `tests::lin_wide_apply_profile`（`#[ignore]`。疎モードの全走査時間・事象数 `N`・同じ実行内の `Rf` 1 反復時間による反復相当を `WIDEPROF` 行で出す）、`norm_reparam.rs` の `tests::wn_wide_rejection_breakdown_measurement`（`#[ignore]`。`Rf`／`Lin` の判定の差を `WIDEFLIP` 行で出す）。実行環境は §80.2 と同じ（i7-13700K・Linux・rustc 1.98.1・`--release`・1 スレッド）。

#### 疎モードの実測（幅 2〜256・1 グループ）

同じ実行内で測った `Rf` の 1 反復は 3.45 ns（§80.3 のとおり実行をまたぐと揺れるため、同じ実行で割る）。

| 幅 | 1 グループ | 反復相当 | 旧 `6000·rest²` | 新 `150·rest²+4000·rest` | 新／実測 | `N`（最大） | `16·N·u` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12.8 µs | 3.7e3 | 2.4e4 | 8.6e3 | 2.3 | 82 | 0.00008 |
| 4 | 47.1 µs | 1.37e4 | 9.6e4 | 1.84e4 | 1.35 | 152 | 0.00014 |
| 8 | 104 µs | 3.02e4 | 3.84e5 | 4.16e4 | 1.38 | 284 | 0.00027 |
| 16 | 204 µs | 5.92e4 | 1.54e6 | 1.02e5 | 1.73 | 416 | 0.00040 |
| 32 | 347 µs | 1.01e5 | 6.14e6 | 2.82e5 | 2.8 | 1121 | 0.00107 |
| 64 | 1.42 ms | 4.12e5 | 2.46e7 | 8.70e5 | 2.1 | 2209 | 0.00211 |
| 128 | 6.21 ms | 1.80e6 | 9.83e7 | 2.97e6 | 1.65 | 4385 | 0.00418 |
| 192 | 15.7 ms | 4.56e6 | 2.21e8 | 6.3e6 | 1.38 | 6561 | 0.00626 |
| 256 | 31.2 ms | 9.05e6 | 3.93e8 | 1.09e7 | 1.2 | 8736 | 0.00833 |

（幅 12・24・48・96 も測った。新見積りはすべて実測を上回る。）旧見積りは幅 128 で実測の約 55 倍と大幅に過大だった。疎モードの `N` は厳密モードの `18·rest+17` の約 2 倍（約 `34·rest+12`。残余事象が 1 回のまとめごとに 1 つ増えるため）。

#### 定数の決め方

- `lin_group_cost(rest) = 150·rest² + 4000·rest`: 上表の全点（幅 2〜256）を覆う（見積り／実測は 1.2 倍以上）。2 次の項だけでは小さい幅の定数項（確保など）を覆えないため線形項を足した。測っていない幅へは外挿しない。
- `LIN_REST_MAX = 128`: 測った最大幅は 256 だが、幅 192 以上は見積りの余裕が 1.4 倍以下に薄くなる。幅 128 では `16·wn_lin_events_max(128)·u` が約 0.0049 で `0.01` を下回る（幅 256 は約 0.0098 で余裕がない）。
- `wn_lin_events_max(rest) = 40·rest + 40`: 実測の最大（約 `34·rest+12`）に余裕を乗せた上界。`wn_use_lin` は `16·wn_lin_events_max(rest)·u < 0.01` を条件に足し、`Lin` を選んで全要素が余裕係数の上限で拒否される状況を避ける（`sn_use_lin` と同じ方針）。
- `LIN_BUDGET = 2^26`: 据え置き（`sn_use_lin` も読むため SpectralNorm の拒否範囲を動かさない）。`Rf` の 1 反復 3.45 ns で約 0.23 秒の判定上限に当たる。
- 新しい条件: `wn_use_lin(groups, rest) = rest ≤ 128 && groups·lin_group_cost(rest) ≤ LIN_BUDGET && 16·wn_lin_events_max(rest)·u < 0.01`。テンソル単位の選択は変えない。幅 8 以下でもグループ数の上限が 175 から約 1600 グループ（幅 8）へ緩む（見積りが実測に近づいたため）。

#### 拒否範囲の変化

幅 9〜128 の決定的な入力（振幅 1e-3／1／1e3・乱数と `[0.2, 1.0)` の正の入力・`g`・上流を振る）を、グループ判定で `Rf`（`use_lin = false`）と `Lin`（疎）の両方で判定した（各幅 60 入力）。

| 幅 | 両方受理 | 両方拒否 | `Rf` 受理→`Lin` 拒否 | `Rf` 拒否→`Lin` 受理 |
|---:|---:|---:|---:|---:|
| 9 | 49 | 4 | 0 | 7 |
| 12 | 47 | 2 | 0 | 11 |
| 16 | 40 | 12 | 0 | 8 |
| 24 | 37 | 17 | 0 | 6 |
| 32 | 36 | 19 | 0 | 5 |
| 48 | 36 | 20 | 0 | 4 |
| 64 | 35 | 20 | 0 | 5 |
| 96 | 34 | 20 | 0 | 6 |
| 128 | 31 | 20 | 0 | 9 |

- 受理→拒否の反転は全幅で 0 件。旧見積りとの `min` は取らない（§81.9.1 の先例どおり。旧見積りに相殺の健全性の根拠が無い）。
- 受け入れ条件 1: `sq_tanh_loss`（`(Σ tanh(weight_norm(v, g)))²`）の幅 12（g0=1.0）・16（g0=1.5）の入力は、変更前は拒否され、変更後は受理されて Hessian の全要素が f64 の二階中央差分参照と REQ-2 統一複合判定で一致する（`tests/create_graph_norm_reparam.rs::weight_norm_wide_cancelling_hessian_is_accepted_and_matches_f64`。`LIN_REST_MAX = 8` に戻すと失敗することを確認）。同様の探索で幅 32 の入力も受理に変わった。
- `shadow_check`（`rounding_coeff(rest+4)·m`）の置き換えは行わなかった: 上の受理される入力は `shadow_check` を通過しており、受理を妨げることを示す入力が見つからなかった。なお、残る拒否のうち `entry_check` と `shadow_check` のどちらによるものかの切り分けは行っていない（必要なら #4081 と同じ置き換えを WeightNorm へ別途適用する）。

#### テスト

- `norm_reparam.rs::tests::wn_lin_events_stay_within_bound`（`N ≤ wn_lin_events_max`。幅 2〜128・振幅 3 通り）、`wn_use_lin_boundaries`（幅の上限とその +1・`LIN_BUDGET` 境界のグループ数）。
- 既存の soundness（`lin_bound_covers_f32_deviation_for_weight_norm_wide_sweep`）と疎の非後退（`sparse_lin_never_looser_than_exact_for_weight_norm_sweep`）の幅の集合へ 48・64 を追加した。
- 既存の拒否プローブ（`*_is_rejected*` 群）・正のプローブ・掃引は無変更で通る（autodiff 全体 2151 件、facade の `weight_norm` 系も通る）。

#### 変異確認（一時的な変更。コミットしない）

| 変異 | 失敗したテスト |
|---|---|
| `Lin::bound` を 0 にする | `lin_bound_covers_f32_deviation_for_weight_norm_wide_sweep` ほか soundness 系 5 件 |
| `wn_lin_events_max` を `10·rest+10` に縮める | `wn_lin_events_stay_within_bound` |
| `LIN_REST_MAX` を 8 に戻す | `weight_norm_wide_cancelling_hessian_is_accepted_and_matches_f64` |

#### 変えていないもの

tolerance 定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・SpectralNorm の判定・`shadow_check`・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（`#[ignore]`。Linux の値を GPU の代わりにしない）。

#### 後続

- `JUDGE_BUDGET`（`wn_judge_cost`）の見直しは #4072。幅 192 以上への拡大は、見積りの余裕と slack（幅 256 で 0.0083）の再確認が要る。

### 80.6 #4117: WeightNorm の `Lin` の上界の soundness 掃引を幅 65〜128 へ広げる

#### 位置づけ

検証の補強のみ。判定・定数・既存テストの期待値は変えない（新たな承認は主張しない）。§80.5 で `Lin`（疎モード）の適用範囲を幅 128 まで広げたが、soundness 掃引（`lin_bound_covers_f32_deviation_for_weight_norm_wide_sweep`）は幅 2〜64 のままだった。新テスト `lin_bound_covers_f32_deviation_for_weight_norm_sweep_65_to_128`（`crates/autodiff/src/create_graph/lin.rs`）で幅 65〜128 を照合する。既存テストの入力列（乱数の消費順）を変えないため別テストにし、照合本体は複製した（共通化していない）。

#### 掃引

- 幅: 65・72・81・96・100・113・127・128（96・128 と奇数幅を含む）。各幅 6 ケース＝振幅 {1e-3, 1, 1e3} × 符号 {符号付き一様, 正のみ `[0.2, 1.0)·amp`}。乱数は `sweep_rng()` の固定シード。`#[ignore]` なし。
- 照合は既存と同じ: f32 の再現と逆順和の再現の実測の誤差 ≤ `Lin::bound() × slack`（全 seed・全出力要素）。幅ごとの被覆（照合できたケース ≥ 2・`checked > 0`）も assert する。
- 実行は debug で約 2 秒（Linux x86_64 の 1 台の実測）。

#### 実測（実測の誤差 / 上界×slack の最大比）

| 幅 | ケース | checked | tight（> 0.1） | 最大比 |
|---|---|---|---|---|
| 65 | 6 | 103740 | 0 | 0.0770 |
| 72 | 6 | 127008 | 0 | 0.0776 |
| 81 | 6 | 160380 | 0 | 0.0700 |
| 96 | 6 | 224640 | 0 | 0.0713 |
| 100 | 6 | 243600 | 0 | 0.0857 |
| 113 | 6 | 310524 | 0 | 0.0662 |
| 127 | 6 | 391668 | 0 | 0.0629 |
| 128 | 6 | 397824 | 0 | 0.0629 |

soundness 違反（実測の誤差 > 上界×slack）は 0 件。最大比は 0.0857 で、上界は実測を覆う。

#### `tight > 0` の assert は幅 65〜128 では課さない

既存テストと同じ「上界が実測より桁違いに大きくない」assert（`tight > 0`、`dev > 0.1·bound` の要素が 1 つ以上）は、幅 65〜128 では成立しない（tight = 0）。最大比が 0.1 未満であり、これは「上界が覆わない」ではなく「上界が緩い」に分類される（実測の誤差はおよそ √幅、最悪ケースの上界はおよそ幅で伸びるため）。0.1 の係数・slack・下限は変えていない（判定を緩めて通さない）。このため新テストは `tight > 0` を合否にせず（soundness `dev <= bound` と幅ごとの被覆のみ合否）、tight と最大比は `eprintln` で記録する。係数の見直し、または幅別の基準を課すかは所有者判断で、本イシューでは決めない。（その後 §80.8 で、0.1 の係数は変えず、幅ごとの最大比の下限 0.01 を別に課した。）

#### 変異確認

`Lin::bound` の戻り値を 0 にすると、新テストは幅 65・variant 0 の最初の要素で「実測の誤差 5.2e-4 が上界 0 を超えた」により失敗し、既存の幅 2〜64 の掃引（2 本）も失敗する。元に戻して確認済み（コミットしていない）。

#### 変えていないもの

tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`・`LIN_BUDGET`・`lin_group_cost`・`wn_lin_events_max`・`LIN_FOLD_FRAC`・`slack`・既存テストの期待値・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（Linux の値を GPU の代わりにしない）。

### 80.7 #4118: `Rf` 拒否から `Lin` 受理に変わった入力の f64 照合を幅 24〜128 へ広げる

#### 位置づけ

検証の補強のみ。判定・定数・既存テストの期待値は変えない（新たな承認は主張しない）。§80.5 で総括判定の `Lin` が幅 128 まで使われ、従来の `Rf` + `coeff·M` で拒否していた入力の一部が受理に変わった。受理後の二階が f64 参照と一致することは、幅 12・16 の 2 件（`weight_norm_wide_cancelling_hessian_is_accepted_and_matches_f64`）でしか確かめていなかった。幅 24・32・48・64・96・128 に広げる。

#### 入力の選び方

- 系統は既存の `wn_wide_input`（`v` は `[0.2, 1.0)` の LCG、`g = [g0, 0.8·g0]`）で、損失は `(Σ tanh(weight_norm(v, g)))²`（`sq_tanh_loss`）。シードは `12345 + 幅 + 1000·k`。
- 全幅で g0 = 0.05・0.1・0.2 を k = 0..39 で走査した（幅 24 の g0 = 0.05 は 0/40。§80.9 で訂正）（計測テスト `wn_sq_tanh_flip_search_measurement`〈`#[ignore]`〉。`cargo test -p fandhe-ai-autodiff --release --lib wn_sq_tanh_flip_search_measurement -- --ignored --nocapture`）。条件は「2 グループとも `Lin` が受理・少なくとも 1 グループを `Rf` が拒否・`backward_create_graph` が受理」。
- g0 が 0.5 以上の入力は、幅 32 以上では条件を満たさない（幅 24 は g0 = 0.5 で 2/40・g0 = 1 で 6/40 が満たす。§80.9 で訂正）。幅 64 以上では `Rf` と `Lin` の両方が全入力で拒否し、幅 24〜48 の一部で `Lin` だけが受理しても、`WeightNorm` 全体は `shadow_check`（`Rf`・`rounding_coeff(rest + 4)` の係数）が拒否した（g0 ≥ 0.5 で計 51 件。g0 ≤ 0.2 では 0 件。§80.9）。そのため「`Rf` 拒否・`Lin` 受理」の入力は主に g0 ≈ 0.05〜0.2 の範囲にある。g0 = 0.02 は幅 24〜128 のすべてで `Rf` も受理する。
- 条件を満たす入力は g0 = 0.1 で幅 32・48・64・96 は 40/40、幅 24 は 8/40、幅 128 は 36/40。
- 採用は幅ごとに 3 件の計 18 件（`WN_FLIP_CASES`）。幅 24: (0.1, 12369)・(0.1, 15369)・(0.2, 13369)、幅 32: (0.1, 12377)・(0.1, 13377)・(0.2, 12377)、幅 48: (0.1, 12393)・(0.1, 13393)・(0.2, 12393)、幅 64: (0.05, 12409)・(0.1, 12409)・(0.2, 12409)、幅 96: (0.05, 12441)・(0.1, 12441)・(0.1, 13441)、幅 128: (0.05, 12473)・(0.1, 12473)・(0.1, 15473)（`(g0, シード)`）。

#### 照合

- `crates/autodiff/tests/create_graph_norm_reparam.rs::weight_norm_wide_flip_hessian_matches_f64_up_to_width_128`（`#[ignore]` なし）。`analytic_hessian`（`create_graph` 経由の二階）と `wn_sq_tanh_hessian_f64`（f64 の二階中央差分・刻み 1e-4）を REQ-2 統一複合判定（`common::req2_close`）で**全要素**比べる。行の部分集合には絞っていない（全 18 件で debug 約 7 秒）。
- 「`Rf` 拒否・`Lin` 受理・全体受理」の確認は `norm_reparam.rs` の `tests::wn_sq_tanh_flip_inputs_reject_rf_accept_lin`（同じ 18 件。`up` は `Tape::backward` の `weight_norm` 出力の勾配。本番の `wn_group_judge` を `use_lin = false`／`true` で呼ぶ）。入力表と LCG は 2 つのテストで複製しており、互いのコメントに同一に保つことを書いた。
- 注意: クレート内の確認は `test_ops()`、f64 照合は `naive_ops()` を使う。同じ f32 意味論をうたうが独立した実装で、`up` の bit がずれれば理屈の上では判定が変わりうる。これを補う根拠が下の変異確認。

#### 結果

| 幅 | 件数 | 比べた要素 | REQ-2 不一致 | 最大絶対誤差 | 最大相対誤差（絶対誤差 1e-5 以上の要素） |
|---|---|---|---|---|---|
| 24 | 3 | 全要素（50 行 × 50 列） | 0 | 2.88e-6 | 該当要素なし |
| 32 | 3 | 全要素（66 × 66） | 0 | 1.02e-5 | 1.83e-7 |
| 48 | 3 | 全要素（98 × 98） | 0 | 8.30e-6 | 該当要素なし |
| 64 | 3 | 全要素（130 × 130） | 0 | 3.20e-5 | 2.86e-7 |
| 96 | 3 | 全要素（194 × 194） | 0 | 4.32e-5 | 2.61e-7 |
| 128 | 3 | 全要素（258 × 258） | 0 | 8.85e-5 | 3.94e-7 |

絶対誤差 1e-5 未満の要素は絶対側で受理されるため、相対誤差は絶対側で救われない要素だけを集計した（値は `WNFLIP` 行）。全 18 件で soundness 違反（REQ-2 不一致）は 0 件。

#### 変異確認

`LIN_REST_MAX` を一時的に 8 へ戻すと（コミットしていない）、`wn_sq_tanh_flip_inputs_reject_rf_accept_lin` が失敗し、統合テストも最初の幅 24 の入力で `backward_create_graph` が WeightNorm の二階の拒否を返して失敗する。計測テストの走査では幅 24〜128 の全 g0 で、条件を満たす入力は 0 件になる。つまり選んだ入力はいずれも `Lin` を幅 128 まで広げたことで受理に変わった入力である。元に戻して確認済み。

#### 実行環境

i7-13700K・Linux・rustc 1.98.1。照合は debug、探索は `--release`。

#### 変えていないもの

tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`・`LIN_BUDGET`・`lin_group_cost`・`wn_lin_events_max`・`LIN_FOLD_FRAC`・`slack`・`shadow_check`・既存テストの期待値・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（Linux の値を GPU の代わりにしない）。

#### 後続

- `shadow_check` の `Lin` 化（g0 ≥ 0.5 の入力は、幅 24 の一部を除き `shadow_check` かその他の判定が拒否するため受理にならない）は本イシューの範囲外。`shadow_check` だけが拒否する入力の計測は §80.9。

### 80.8 #4121: WeightNorm の幅 65〜128 の掃引に上界の緩さの下限を足す

#### 位置づけ

検証の補強のみ。判定・定数・既存テストの期待値は変えない。§80.6 は幅 65〜128 で `tight > 0` が成立しないため上界の緩さを合否にせずログ出力だけにしており、幅 65〜128 だけ上界が大きく緩む回帰を検出できなかった。本イシューは、幅ごとの「実測の誤差 / 上界×slack」の最大比に下限を課してこの回帰を検出できるようにする（`crates/autodiff/src/create_graph/lin.rs` の `mod tests`。`WN_WIDE_MAX_RATIO_FLOOR`・`lin_bound_covers_f32_deviation_for_weight_norm_sweep_65_to_128`）。

#### 下限の根拠と承認

- 下限は `WN_WIDE_MAX_RATIO_FLOOR = 0.01`。§80.6 の実測で幅ごとの最大比は 0.0629〜0.0857 で、0.01 はその最小値の約 6 分の 1 の余裕を持つ。
- 値 0.01 の承認は、#4121 と親 #4116 の本文の記載（2026-11-07 所有者承認）を出典とする。独立のコメント URL は確認していない。
- 既存の 0.1 の係数と、幅 2〜64 のテストの `tight > 0` は変えない。幅 65〜128 の `tight` はログ出力のまま。

#### 実測

実行環境は Linux・rustc 1.98.1・debug。`cargo test -p fandhe-ai-autodiff --lib lin_bound_covers_f32_deviation_for_weight_norm_sweep_65_to_128 -- --nocapture` の出力（`[4117]` 行）。

| 幅 | ケース | checked | tight | 最大比 | 下限の倍率（最大比 / 0.01） |
|---|---|---|---|---|---|
| 65 | 6 | 103740 | 0 | 0.0770 | 7.7 |
| 72 | 6 | 127008 | 0 | 0.0776 | 7.8 |
| 81 | 6 | 160380 | 0 | 0.0700 | 7.0 |
| 96 | 6 | 224640 | 0 | 0.0713 | 7.1 |
| 100 | 6 | 243600 | 0 | 0.0857 | 8.6 |
| 113 | 6 | 310524 | 0 | 0.0662 | 6.6 |
| 127 | 6 | 391668 | 0 | 0.0629 | 6.3 |
| 128 | 6 | 397824 | 0 | 0.0629 | 6.3 |

合計 checked 1959384・tight 0。最大比は §80.6 の実測（0.0629〜0.0857）と一致した。全幅で 0.01 を満たし、soundness 違反は 0 件。

#### 検出できる範囲

下限は幅ごとの最大比に対する基準なので、全幅一様に緩む場合、上界が約 6.3 倍（幅 127・128）〜約 8.6 倍（幅 100）を超えて緩んだときに失敗する。それ未満の緩みは検出しない。

#### 変異確認（コミットしていない）

`lin.rs` を複製してから変異を入れ、確認後に複製から復元して `cmp` で一致を確かめた。

- `Lin::bound` の和を 100 倍: 新テストは新しい assert で失敗した（幅 65 で最大比 7.70e-4 が下限 1e-2 を下回った）。既存の幅 2〜64 の掃引 2 テスト（`..._weight_norm_sweep`・`..._weight_norm_wide_sweep`）も `tight > 0` の assert で失敗した。
- `Lin::bound` が 0 を返す: 新テストは soundness の assert で失敗した（幅 65 variant 0: 実測の誤差 5.24e-4 が上界 0 を超えた）。既存の 2 テストも幅 2 のケースで同じ assert により失敗した。

#### 変えていないもの

tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`・`LIN_BUDGET`・`lin_group_cost`・`wn_lin_events_max`・`LIN_FOLD_FRAC`・`slack`・`shadow_check`・既存テストの期待値・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま。

### 80.9 #4122: WeightNorm の `shadow_check` だけが拒否する入力を計測する

#### 位置づけ

計測のみ。判定・定数・本番コード・既存テストの期待値は変えない（新たな承認は主張しない）。§80.7 は「`Lin` が受理しても `shadow_check`（`Rf` 由来の `rounding_coeff(rest + 4)·m`）が全体を拒否する入力がある」と書いたが、その範囲と件数は未計測だった。コミット済みの探索テストが走査するのは全幅で g0 = 0.05・0.1・0.2 だけで、§80.7 の「g0 ≥ 0.5」「g0 = 0.02」の記述はこのテストでは再現できなかった。本節は両方を実測し、`shadow_check` の `Lin` 化に価値があるかを所有者が判断するための材料を残す。**`shadow_check` の `Lin` 化の可否は決めない（実装もしない）。**

#### 計測

- テスト: `crates/autodiff/src/create_graph/norm_reparam.rs` の `tests::wn_shadow_rejection_breakdown_measurement`（`#[ignore]`）。`cargo test -p fandhe-ai-autodiff --release --lib wn_shadow_rejection_breakdown_measurement -- --ignored --nocapture --test-threads=1`。
- 入力: 幅 24・32・48・64・96・128 × g0 = 0.02・0.05・0.1・0.2・0.5・1.0 × シード `12345 + 幅 + 1000·k`（k = 0..39）の計 1440 入力。系統と損失は §80.7 と同じ（`wn_flip_input`・`(Σ tanh(weight_norm(v, g)))²`）。既存の `wn_flip_probe` は共通の本体 `wn_flip_detail` へ切り出した（挙動は不変。既存 2 テストは通る）。
- 分類は本番のエラー文面と本番の判定関数の呼び直しだけで決める。`shadow_check` の拒否は文面 `WeightNorm の dv／dg: f32 構造の丸め` で識別し、`weight_norm_cgrads` 後半（`m_dv`／`m_dg`・構造・`shadow_check`）を新しい子テープで同じ式で再現して拒否が再現することを確かめた。`host_nonfinite_check` の文面も `WeightNorm の dv: ` で始まるため、接頭辞だけでなく `f32 構造の丸め` まで照合する。
- 再現が本番とずれていれば `unknown`（文面と再計算の矛盾）または `inconsistent_accept`（受理なのに再計算が `Lin` 受理かつ shadow 通過でない）に出る。今回は**どちらも全 1440 件で 0**。再計算の `up` は `Tape::backward` の値で、本番は子テープの値を使う（理屈の上では bit がずれうる）。0 件だったので影響は観測されなかった。
- `shadow_check` だけが拒否した入力では、構造とホストの 1 階を閉じた式の f64 参照（`dv = g/n·(up − dg·v/n)`・`dg = Σup·v/n`）と突き合わせ、REQ-2 複合判定に対する比（`str_req2`）で「拒否が正しい（`str_req2 ≥ 1`）」と「拒否が過大の可能性（`< 1`）」に分けた。
- soundness の assert（緩めていない）: 全 1440 入力で、`shadow_check` を通した入力は `str_req2 < 1`、かつ `shadow_check` の見積り `coeff·m` が構造と f64 参照の誤差を覆う。違反は 0 件。

#### 実行環境

i7-13700K・Linux・rustc 1.98.1・`--release`・`--test-threads=1`。所要時間はテスト本体 7.6 秒。2 回実行した `WNSHADOW` 行（SUM と DETAIL の全 48 行）は `cmp` で完全一致した（乱数は LCG の決定的な値のみで、出力に時刻を含めない）。

#### 表 1: 幅 × g0 の計数（各 40 入力）

「`Rf` 全受理」「`Lin` 全受理」は 2 グループとも受理した入力数。「その他の拒否」は総括判定（`entry_check`／`entry_check_lin`）などによる拒否で、すべて `Lin` の判定が拒否する入力（`Lin` 受理の入力は含まない）。

| 幅 | g0 | `Rf` 全受理 | `Lin` 全受理 | 全体受理 | うち `Rf` 拒否・`Lin` 受理 | `Lin` 受理・`shadow_check` のみ拒否 | その他の拒否 | うち `shadow_check` も拒否 |
|---|---|---|---|---|---|---|---|---|
| 24 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 24 | 0.05 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 24 | 0.1 | 32 | 40 | 40 | 8 | 0 | 0 | 0 |
| 24 | 0.2 | 2 | 40 | 40 | 38 | 0 | 0 | 0 |
| 24 | 0.5 | 3 | 20 | 5 | 2 | 15 | 20 | 20 |
| 24 | 1 | 0 | 20 | 6 | 6 | 14 | 20 | 20 |
| 32 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 32 | 0.05 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 32 | 0.1 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 32 | 0.2 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 32 | 0.5 | 0 | 10 | 0 | 0 | 10 | 30 | 30 |
| 32 | 1 | 0 | 10 | 0 | 0 | 10 | 30 | 30 |
| 48 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 48 | 0.05 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 48 | 0.1 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 48 | 0.2 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 48 | 0.5 | 0 | 1 | 0 | 0 | 1 | 39 | 39 |
| 48 | 1 | 0 | 1 | 0 | 0 | 1 | 39 | 39 |
| 64 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 64 | 0.05 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 64 | 0.1 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 64 | 0.2 | 0 | 18 | 18 | 18 | 0 | 22 | 0 |
| 64 | 0.5 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 64 | 1 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 96 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 96 | 0.05 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 96 | 0.1 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 96 | 0.2 | 0 | 0 | 0 | 0 | 0 | 40 | 39 |
| 96 | 0.5 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 96 | 1 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 128 | 0.02 | 40 | 40 | 40 | 0 | 0 | 0 | 0 |
| 128 | 0.05 | 0 | 40 | 40 | 40 | 0 | 0 | 0 |
| 128 | 0.1 | 0 | 36 | 36 | 36 | 0 | 4 | 0 |
| 128 | 0.2 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 128 | 0.5 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| 128 | 1 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |

全体: 試行 1440・全体受理 865・`Lin` 受理かつ `shadow_check` のみ拒否 51（`dv` 51・`dg` 0）・その他の拒否 524・`unknown` 0・`inconsistent_accept` 0。

#### 表 2: `shadow_check` だけが拒否した 51 件

| 幅 | g0 | 件数 | 拒否側 | 余裕 `err/閾値` の範囲 | `str_req2` の最大 | 拒否が正しい | 過大の可能性 |
|---|---|---|---|---|---|---|---|
| 24 | 0.5 | 15 | dv | 1.1673〜2.1700 | 0.0190 | 0 | 15 |
| 24 | 1 | 14 | dv | 1.1987〜3.0381 | 0.0172 | 0 | 14 |
| 32 | 0.5 | 10 | dv | 1.1526〜2.5460 | 0.0221 | 0 | 10 |
| 32 | 1 | 10 | dv | 1.1943〜3.1128 | 0.0175 | 0 | 10 |
| 48 | 0.5 | 1 | dv | 2.6343 | 0.0036 | 0 | 1 |
| 48 | 1 | 1 | dv | 2.9458 | 0.0066 | 0 | 1 |

- 余裕は `Worst::take` の `(|v_str − v| + coeff·m) / max(1e-5, 5e-4·|v|)`（`shadow_check` が拒否する条件は 1 超）。
- 51 件すべてで構造の 1 階は f64 参照から REQ-2 の 2.2% 以内（`str_req2 ≤ 0.0221`）に収まっており、拒否は見積り `coeff·m`（`m` は 2.0〜8.0 程度）が実誤差（`str_err` は 2e-6〜1.6e-5。表 3 の 12 件で見積り `est` は `str_err` の約 2〜8 倍）より大きいことによる。この 51 件に「拒否が正しい」ものはない。
- 拒否が出たのは g0 ≥ 0.5 かつ幅 24〜48 だけ。g0 ≤ 0.2 の全 960 入力（および幅 64 以上の全入力）では 0 件。

#### 表 3: 幅ごとの代表（`WNSHADOW-DETAIL`。走査順の先頭 5 件まで）

| 幅 | g0 | シード | 側 | 余裕 | `diff` | `est` | `v` | `m` | `host_err` | `str_err` | `str_req2` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.5 | 12369 | dv | 2.0946 | 1.322e-7 | 2.081e-5 | -1.635e-2 | 2.910 | 1.702e-6 | 2.571e-6 | 0.0078 |
| 24 | 0.5 | 17369 | dv | 1.8660 | 1.397e-7 | 2.053e-5 | -2.216e-2 | 2.871 | 1.967e-6 | 2.957e-6 | 0.0064 |
| 32 | 0.5 | 24377 | dv | 2.5460 | 3.353e-7 | 2.512e-5 | -1.555e-2 | 2.773 | 1.655e-6 | 6.413e-6 | 0.0221 |
| 32 | 0.5 | 27377 | dv | 1.3819 | 6.706e-8 | 2.279e-5 | 3.308e-2 | 2.515 | 1.059e-6 | 1.071e-5 | 0.0052 |
| 48 | 0.5 | 23393 | dv | 2.6343 | 6.519e-8 | 2.628e-5 | -1.855e-2 | 2.041 | 3.982e-6 | 6.411e-6 | 0.0036 |
| 48 | 1 | 23393 | dv | 2.9458 | 4.694e-7 | 1.033e-4 | -7.042e-2 | 8.020 | 2.938e-6 | 1.598e-5 | 0.0066 |

全 12 行は実行出力の `WNSHADOW-DETAIL`（幅 24・32 は各 5 件、幅 48 は 2 件）。幅 64 以上は 0 件。

#### `Lin` 化で受理に変わりうる入力の範囲（実測した組に限る）

`over_reject > 0` の組は、幅 24（g0 = 0.5・1）、幅 32（g0 = 0.5・1）、幅 48（g0 = 0.5・1）の 6 組・計 51 入力だけ。ほかの組（幅 64 以上、および g0 ≤ 0.2）は `shadow_check` が拒否する入力が 0 件で、`Lin` 化しても受理は増えない。実測していない幅・g0 へは外挿しない。

#### 判断材料としての限界

- 実際に受理へ変わるかは `shadow_check` に使う `Lin` の上界の緩さに依存する。`shadow_check` の `Lin` 化は未実装で、上界の緩さは測っていない（本計測は現行の見積りが過大であることを示すだけで、新しい見積りが 51 件を通すことは示さない）。
- 測ったのは 1 階の構造だけ。二階の f64 照合は §80.7 の 18 件の範囲に留まる。51 件の二階は照合していない。
- 「その他の拒否」の入力は、`shadow_check` を `Lin` 化しても総括判定（`Lin`）で落ちる。表 1 の `judge_and_shadow` 相当（右端の列）は幅 24 の g0 = 0.5・1、幅 32・48 の g0 = 0.5・1 で全件、再計算の `shadow_check` も拒否する。
- SpectralNorm の類例は §81.9 を参照（そこから本件の結論は導かない）。

#### §80.7 との突合と訂正

| §80.7 の記述 | 実測 | 訂正 |
|---|---|---|
| g0 ≥ 0.5 は条件を満たさない | 幅 24 は g0 = 0.5 で 2/40、g0 = 1 で 6/40 が条件（`Rf` 拒否・`Lin` 受理・全体受理）を満たす。幅 32 以上は 0/40 | あり（幅 24 を除く） |
| 幅 64 以上は g0 ≥ 0.5 で `Rf` と `Lin` の両方が拒否 | 幅 64・96・128 の g0 = 0.5・1 で `Rf` 全受理・`Lin` 全受理とも 0/40 | なし（全入力で成立） |
| 幅 24〜48 の一部は `shadow_check` が拒否 | 幅 24・32・48 の g0 = 0.5・1 で計 51 件。g0 ≤ 0.2 では 0 件 | なし。ただし g0 ≥ 0.5 に限ると明記 |
| 条件を満たす入力は g0 ≈ 0.05〜0.2 の範囲 | 幅 24 の g0 = 0.5・1（計 8 件）も該当。幅 24 の g0 = 0.05 は 0/40 | あり |
| g0 = 0.02 は全幅で `Rf` も受理 | 全幅で `Rf` 全受理 40/40 | なし |
| 幅 24 は g0 = 0.1 と 0.2 を走査 | コードの走査は全幅で 0.05・0.1・0.2。幅 24 の g0 = 0.05 は 0/40 | あり（採用 18 件の g0 の記述は不変） |
| 後続: g0 ≥ 0.5 は `shadow_check` が拒否するため受理にならない | 幅 24 は一部（g0 = 0.5 で 5/40、1 で 6/40）が全体受理。ほかは `shadow_check` かその他の判定で拒否 | あり |
| g0 = 0.1 の条件成立数（幅 32・48・64・96 は 40/40、幅 24 は 8/40、幅 128 は 36/40） | 同じ値で再現 | なし |

§80.7 の実測の表（照合結果）は書き換えていない。§80.7 の本文だけを直した（上の「あり」の行）。`FLIPSEARCH-SUM`（`wn_sq_tanh_flip_search_measurement`）の g0 = 0.05・0.1・0.2 の 18 組は、本テストの `flips_full` と全組で一致した。

#### 変異確認（コミットしていない）

`norm_reparam.rs` を複製してから、本番の `weight_norm_cgrads` の `rounding_coeff(rest + 4)` だけを `rounding_coeff(rest + 40)` に変えた。再計算（`rest + 4`）と本番がずれ、`unknown` が幅 24 の g0 = 0.5・1 で 5・6 件、幅 48 の g0 = 0.2 で 5 件、幅 64 の g0 = 0.2 で 18 件出た（全体受理も変わった）。再計算が本番と結び付いていることを確かめた。複製から復元し `cmp` で一致を確認済み。

#### 変えていないもの

tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_REST_MAX`・`LIN_BUDGET`・`lin_group_cost`・`wn_lin_events_max`・`LIN_FOLD_FRAC`・`slack`・`shadow_check`・既存テストの期待値・本番コード・依存・公開 API・`docs/spec`。GPU 実機 parity は未実測のまま（Linux の値を GPU の代わりにしない）。

## 81. 計測・設計記録（イシュー #4079・親 #4073。SpectralNorm の create_graph の拒否の内訳と係数 `N+4` の由来）

### 81.0 位置づけ

- 範囲は計測と記録だけ。判定（`sn_judge`・`shadow_check`・`rounding_coeff`・`sn_coeff`）、本番経路、tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、`JUDGE_BUDGET`、依存、`docs/spec`、公開 API は変えていない。既存の拒否プローブも変えていない。
- 親 #4073 は「`shadow_check` の `rounding_coeff(N+4)` が大きな重みを実質的に拒否している」という仮説に立つ。本節はその仮説を実測で確かめ、後続（#4080 `sn_judge` を `Lin` で追う・#4081 `shadow_check` を `Lin` の上界で置き換える）が再利用する入力を定義する。承認は #4073 の起票に書かれた範囲だけで、本節は上乗せしていない。
- 節番号は親ごとに割り当て済みの §81（§80 は #4074／#4075 の記録用に空けてある）。

### 81.1 拒否の段の並び

`norm_reparam.rs::spectral_norm_cgrad` は次の順に判定する（先に当たった段が拒否の理由になる）。

1. `check_finite(up)`（上流 `g` の非有限）
2. `host_nonfinite_check`（ホストの 1 階の非有限）
3. `judge_budget(sn_judge_cost(N))`（走査量。`sn_judge_cost = 23N + 4N²`、上限 `JUDGE_BUDGET = 2^27`。`N` が約 5.79k 要素を超えると拒否）
4. `sn_all_nan`（`W` に NaN があるときだけ）
5. `σ_s == 0` または非有限
6. `stage(...)` 群（Ŵ・Σg·Ŵ・t/σ_s・dW・各 cotangent。上界が `2^125` 以上で拒否）
7. `sn_judge`（`entry_check`。二階の各要素の `|V_str − V| + sn_coeff(N)·M`）
8. 構造の組み立て
9. `shadow_check`（1 階の子テープの値とホスト VJP の f32 値の `|composed − host| + rounding_coeff(N+4)·m_abs`）

2 つの係数が掛かる量は違う。`sn_judge` の `M` は二階の項の絶対値和で、分母・底の相殺の増幅 `κ = M/|V|` を含む。`shadow_check` の `m_abs = (|up_i| + |sp|·|P_i|)/(|σ_s|·s)` は 1 階の項の絶対値和で、`σ_s` の相殺 `Σ|W_s⊙P|/|σ_s|` を含まない。係数の大小（`sn_coeff = (6N+24)·2^-24`、`rounding_coeff(N+4) = (4N+24)·2^-24`）だけではどちらが効くか決まらない。

### 81.2 拒否の内訳（実測）

- 測定条件: CPU（x86_64 Linux）・rustc 1.98.1・`--release`。入力は決定的（固定の `pattern` と `SpectralNormState::from_vectors`。乱数なし）。2 回実行して全 112 行が一致した。GPU は未実測。
- 実行: `cargo test -p fandhe-ai-autodiff --release --lib spectral_norm_rejection_breakdown_measurement -- --ignored --nocapture`（約 7 秒。`#[ignore]` で通常の CI は回さない）。出力は `SNROW` 行。
- テスト `norm_reparam.rs::tests::spectral_norm_rejection_breakdown_measurement`（`#[ignore]`）が、公開経路（`backward_create_graph`）の拒否を文面で分類し（計測用の分類。本番が文面に依存するわけではない）、`sn_judge`・`shadow_check` を同じ式で再計算して余裕 `err/閾値`（1 以上で拒否。閾値は `max(1e-5, (1e-3/2)·|V|)`）を出す。再計算が本番と食い違えば assert で落ちる（本番が `sn_judge` 拒否なのに再計算が全要素通過、`shadow_check` の結果の不一致、拒否なのに子テープが空でない、等）。
- 入力の軸: 形状 `[2,3]`・`[4,4]`・`[8,8]`・`[16,16]`（それぞれ振幅 `amp ∈ {1e-3, 1, 1e3}`・`α ∈ {0, 2}`・上流 `{一般, P に平行}`・上流のスケール `{1, 1e3}` の全 24 通り）、`[32,32]`・`[64,64]`・`[64,96]`（`amp = 1`・`α`・上流の 4 通り、スケール 1）、rank 3 の `[4,4,4]`（`dim = 0`・`amp = 1`・`α`・スケール `{1, 1e3}` の 4 通り）。

#### 結果の要約（全 112 行）

| 形状（N） | 行数 | 受理 | `sn_judge` 拒否 | `shadow_check` 拒否 | 走査量拒否 | `sn_judge` のみが拒否 | 両方が拒否 | `shadow_check` のみが拒否 |
|---|---|---|---|---|---|---|---|---|
| `[2,3]`（6） | 24 | 17 | 7 | 0 | 0 | 1 | 6 | 0 |
| `[4,4]`（16） | 24 | 8 | 16 | 0 | 0 | 10 | 6 | 0 |
| `[8,8]`（64） | 24 | 3 | 20 | 1 | 0 | 3 | 17 | 1 |
| `[16,16]`（256） | 24 | 3 | 20 | 1 | 0 | 3 | 17 | 1 |
| `[32,32]`（1024） | 4 | 0 | 4 | 0 | 0 | 0 | 4 | 0 |
| `[64,64]`（4096） | 4 | 0 | 4 | 0 | 0 | 0 | 4 | 0 |
| `[64,96]`（6144） | 4 | 0 | 0 | 0 | 4 | - | - | - |
| `[4,4,4]`（64） | 4 | 0 | 4 | 0 | 0 | 2 | 2 | 0 |
| 合計 | 112 | 31 | 75 | 2 | 4 | 19 | 56 | 2 |

- 「拒否」の列は公開経路が実際に返した理由。「のみ／両方」の列は、各判定を単独で再計算した余裕が 1 以上か（走査量拒否の行は `sn_judge` 単独を計算していない）。段検査（`構造段の上界判定`）による拒否は 0 件（この入力の範囲では 2^125 に届かない）。
- 仮説の検証結果: **`shadow_check` が単独で効いているのは 112 行中 2 行だけ**で、拒否のほとんどは `sn_judge`（75 行）。`shadow_check` を単独で通せる 19 行は、いずれも `sn_judge` が拒否している。つまり `N+4` の係数を直すだけでは大きな重みは受理に変わらない。受理を広げるには `sn_judge`（#4080）と `shadow_check`（#4081）の両方が要る。
- この入力の範囲では `N ≥ 1024` は両方の判定が拒否する。`[64,64]`（N=4096、走査量は上限の 0.501 倍）の一般形で `sn_judge` の余裕 1.8e6・`shadow_check` の余裕 2.5e2。`[64,96]`（N=6144）は走査量が上限の 1.126 倍で、その手前で拒否される。
- 「P に平行な上流」（`up = scale·P`。`t = up − sp·P` が相殺する対照）は、f64 参照で実際に REQ-2 を外す（f32 の構造の 1 階の REQ-2 比 `|差|/max(1e-5, 1e-3·|真値|)` が 1 以上になる行が、P に平行な 54 行中 24 行。ほかに `[64,96]`・`α = 2`・一般形の 1 行〈走査量で拒否〉が 1.13）ので、拒否のままであるべき。1 階が REQ-2 を外す 25 行はすべて `shadow_check` の余裕も 2.8e2 以上で、拒否は正しい。

#### 代表行

余裕は `err/閾値`（1 以上で拒否）。`sn` は `sn_judge` の最悪要素、`sh` は `shadow_check` の最悪要素。`REQ-2 比` は構造の f32 の 1 階を f64 の閉じた式と比べた最大値（1 未満で合格）。

| 形状 | amp | α | 上流（スケール） | 公開経路 | 走査量/上限 | `sn` の余裕 | `sh` の余裕 | REQ-2 比 |
|---|---|---|---|---|---|---|---|---|
| `[2,3]` | 1 | 0 | 一般（1） | 受理 | 0.000 | 0.419 | 0.102 | 1.4e-3 |
| `[2,3]` | 1e-3 | 0 | P に平行（1） | `sn_judge` | 0.000 | 8.1e5 | 2.8e2 | 6.0e0（真に外れる） |
| `[4,4]` | 1 | 2 | 一般（1） | `sn_judge` | 0.000 | 2.898 | 0.0174 | 2.7e-4 |
| `[4,4,4]` | 1 | 2 | 一般（1） | `sn_judge` | 0.000 | 6.2e3 | 0.0847 | 2.1e-4 |
| `[8,8]` | 1e3 | 0 | 一般（1e3） | `shadow_check` | 0.000 | 6.3e-3 | 1.093 | 1.1e-2 |
| `[16,16]` | 1 | 0 | 一般（1） | `sn_judge` | 0.002 | 7.9e5 | 33.7 | 2.6e-1 |
| `[16,16]` | 1e3 | 0 | 一般（1） | `sn_judge` | 0.002 | 18.08 | 0.150 | 1.5e-3 |
| `[16,16]` | 1e3 | 2 | 一般（1e3） | `shadow_check` | 0.002 | 9.8e-2 | 1.630 | 3.6e-4 |
| `[32,32]` | 1 | 2 | 一般（1） | `sn_judge` | 0.031 | 2.4e3 | 26.1 | 4.4e-2 |
| `[64,64]` | 1 | 0 | 一般（1） | `sn_judge` | 0.501 | 1.8e6 | 2.5e2 | 1.2e-1 |
| `[64,64]` | 1 | 2 | 一般（1） | `sn_judge` | 0.501 | 1.6e4 | 77.3 | 6.5e-2 |
| `[64,96]` | 1 | 0 | 一般（1） | 走査量 | 1.126 | - | 2.5e2 | 4.7e-1 |

- `sn_judge` の拒否 75 行のうち「P に平行でない上流」は 36 行あり、うち 34 行は f32 の構造の 1 階が f64 参照から REQ-2 の閾値の 1/4 以内に収まる（残る 2 行は `[16,16]`・`amp = 1`・`α = 0` の一般形で REQ-2 比 0.26 と 0.48）。拒否の多くは、実際には REQ-2 の範囲内に収まる入力を、`M` の `κ` が大きいことで保守的に拒否している。
- 非 P 平行の行で、`sn_judge` の `|V_str − V|`（実際の f32 と f64 参照の差）は見積り `coeff·M` より 2 桁以上小さい（見積り/差の最小は 100 倍。例 `[64,64]` 一般形: 差 1.6e-7・見積り 18）。

### 81.3 係数 `N+4` の由来

- 導入は PR #3950（コミット 42a66df47）。決定記録の本文（`rounding_coeff` を検索して当たる §36.12 ほかの総括判定の記述と §79.6）、PR #3950 の本文・コメントのいずれにも、`N+4` の導出は書かれていない。**「`+4` は `loss_class.rs` の `(2L+4)·2^-23` の水準に合わせた一律の深さの余裕で、導出の記録は無い」が確認できた範囲の事実**。推測で由来を作らない。
- 呼び出しの比較: LRN は `rounding_coeff(nt_f + nt_r + 4)`、WeightNorm は `rounding_coeff(rest + 4)`、SpectralNorm は `rounding_coeff(w_data.len() + 4)`。縮約長に一律で 4 を足す形は 3 族で同じ。`rounding_coeff(terms) = (2·terms + 4)·2^-23` の内側の `+4` と合わせて 2 重に余裕が入っている。
- 単位を揃えた比較（`u = 2^-24`）:

| 係数 | 式 | N=64 | N=256 | N=4096 | 掛かる量 |
|---|---|---|---|---|---|
| `sn_coeff(N)`（`sn_judge`） | `(6N + 24)·u` | 408u | 1560u | 24600u | 二階の絶対値和 `M`（`κ` を含む） |
| `rounding_coeff(N+4)`（`shadow_check`） | `(4N + 24)·u` | 280u | 1048u | 16408u | 1 階の絶対値和 `m_abs`（`σ_s` の相殺を含まない） |
| 構造側の一次の見積り（81.4） | `(3N + 8)·u` | 200u | 776u | 12296u | 同上 |

### 81.4 誤差の構成（一次の数え上げ）

数え方は一次近似で、IEEE 754 の正しい丸めを仮定する（§79.2 と同じ。CPU の値であり、GPU は未実測）。`σ_s` が相殺しない場合の最悪の見積りで、相殺の増幅 `κ_σ = Σ|W_s⊙P|/|σ_s|` は別に掛かる。

- 構造側（すべて f32）: `P` の f32 への丸め 1・積 1・`σ_s` の和 `N−1`（`/s` は 2 のべき乗で厳密）→ `σ_s` の相対誤差 `(N+1)u`。`Ŵ = W_s/σ_s` は `N+2`。`sp = Σ up⊙Ŵ` は積 1 + 和 `N−1` + `Ŵ` の `N+2` で `2N+2` 程度。`sp·P` は `sp` の誤差に積と `P` の丸めを足して `2N+5` 程度、`t = up − sp·P` に 1、`t/σ_s` に 1 と `σ_s` の `N+1`。`sp·P/σ_s` の項は `3N+8` 回程度の `u`、`up/σ_s` の項は `N+3` 回程度。
- ホスト側（`spectral_norm_vjp_host`）: `Σ f32(up·x)` の積の f32 丸めが 1 回（和は f64）、f64 の演算は無視できる（2^-53 程度）、最後の f32 への丸めが 1 回。ホスト側の誤差は `N` に依存せず `O(1)·u`。
- 含意: `shadow_check` は `|composed − host|` で構造側の実際のずれを直接観測するので、`coeff·m_abs` の項が覆うのは主にホスト自身の丸め（`O(1)·u`）で、`N` に比例する理由は薄い。`N+4` の `N` 依存は保守側の余裕である。実測の 1 階の誤差（f64 参照との最大絶対差）は、ホスト側が構造側より小さい（例: `[16,16]`・`amp=1`・`α=0`・一般形でホスト 2.1e-6・構造 8.8e-5。`σ_s` の相殺のぶん構造側が大きい）。
- 見積りと実測: `shadow_check` のみが拒否する 2 行では、観測した差 `|composed − host|` が 1.1e-7（`[8,8]`）・3.7e-9（`[16,16]`）に対して見積り `coeff·m_abs` が 1.1e-5・2.7e-5 で、見積りが観測の 100〜7000 倍。拒否は見積りの項が絶対 1e-5 の閾値を超えることで起きる。
- soundness の観察: 112 行すべてで、`shadow_check` が通るのに構造の 1 階が f64 参照から REQ-2 を外す行は 0 件（テストの「要注意」列）。構造の 1 階が REQ-2 を外す 25 行は、`shadow_check` も 2.8e2〜6.7e6 の余裕で拒否している。`m_abs` に `σ_s` の相殺が入っていない点が実害になる入力は、この範囲では見つからなかった（網羅ではない）。

### 81.5 後続で受理に変える入力

選定基準: (a) 現在 `sn_judge` か `shadow_check` で拒否される（走査量・段検査の拒否は除く）、(b) 走査量の上限内、(c) 実際の f32 の 1 階と二階が、独立な f64 の閉じた式と REQ-2 の閾値の 1/4 以内で一致する、(d) 既存の拒否プローブの入力と重ならない、(e) 決定的に再構成できる。

入力の再構成: `u`・`v` は `SpectralNormState::from_vectors(shape, dim, pattern(行数, 2.0), pattern(列数, 6.0), 1, 1e-12)` が正規化した値、`P_ij = u_i·v_j`（W と同じ並び）、`w = amp·pattern(N, 1.0) + α·amp·P`、上流は `scale·pattern(N, 3.0)`。`pattern(n, phase)[i] = sin((i + phase)·0.731)·0.9 + 0.2`（f32）。`dim = 0`。実装は `norm_reparam.rs::tests::sn_followup_candidates`（`sn_inputs` が上の式）。

| 区分 | 形状 | amp | α | 上流スケール | `sn` の余裕 | `sh` の余裕 | 1 階の REQ-2 比 | 二階の REQ-2 比 |
|---|---|---|---|---|---|---|---|---|
| `shadow_check` のみが拒否 | `[8,8]` | 1e3 | 0 | 1e3 | 6.3e-3 | 1.093 | 1.1e-2 | 1.1e-5 |
| `shadow_check` のみが拒否 | `[16,16]` | 1e3 | 2 | 1e3 | 9.8e-2 | 1.630 | 3.6e-4 | 6.3e-6 |
| `sn_judge` のみが拒否 | `[4,4]` | 1 | 2 | 1 | 2.898 | 1.7e-2 | 2.7e-4 | 8.0e-4 |
| `sn_judge` のみが拒否 | `[16,16]` | 1e3 | 0 | 1 | 18.08 | 0.150 | 1.5e-3 | 4.7e-4 |

- 二階の f64 参照は閉じた式: `∂dW_j/∂W_i = −up_j·P_i/σ² − (up_i/σ² − 2A·P_i/σ³)·P_j`、`∂dW_j/∂up_i = δ_ij/σ − W_i·P_j/σ²`（`σ = Σ W·P`・`A = Σ up·W`）。小さい入力で f64 の中央差分と一致することを `spectral_norm_closed_form_matches_f64_central_difference` が確かめる。f32 側は子テープに本番と同じ演算順で構造を組み、`child_row` で実際のヘッセ行列の行を取る。手組みの構造が本番と一致することは `spectral_norm_hand_built_structure_matches_public_path`（受理される入力で公開経路の二階と bit 一致）が確かめる。
- 回帰テスト `spectral_norm_followup_candidates_are_req2_within_f64`（通常の単体テスト。約 0.03 秒）が、上の 4 入力について (1) 現在の拒否の種別、(2) 単独の余裕（`shadow_check` のみ: `sn` < 1 ≤ `sh`、`sn_judge` のみ: `sh` < 1 ≤ `sn`）、(3) 1 階・二階の REQ-2 比 < 0.25 を固定する。後続が判定を直して受理に変えるときは、種別の assert を「受理」に更新する（REQ-2 比の assert は残す）。
- `shadow_check` を単独で通せるのに `sn_judge` が拒否する入力は 19 件、逆（`sn_judge` を通せるのに `shadow_check` が拒否）は 2 件だった。受理を広げる効果は `sn_judge`（#4080）の方が大きい（ただし 2 判定は独立で、両方直さないと大きな N は受理に変わらない）。

### 81.6 GPU・スコープ外・変えていないもの

- GPU 実機 parity は未実測のまま。CPU の値で代替しない。
- スコープ外（本節で触れていない）: `JUDGE_BUDGET` の見直し（#4072）、LRN（#4088）、`powf` の誤差規則（#4084）、`docs/README.md` に §79 の索引が無いこと、§57.2 本文の「§78 で丸めの一次伝播へ置き換えた」が §79 の誤りであること。
- 変えていないもの: 判定・本番経路・tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・依存・`docs/spec`・公開 API。

### 81.7 後続の追記先

- #4080（`sn_judge` を `Lin` で追う）・#4081（`shadow_check` を `Lin` の上界とホスト側の丸めで置き換える）が、それぞれの結果を 81.7 以降へ追記する。上の 81.5 の入力を使い、受理に変えたときの余裕を同じ表の形で記録する。

### 81.8 #4080: `sn_judge` の `Lin` 化の実装記録

#### 81.8.0 位置づけ

- #4080 の実装記録。承認は #4073 の起票の範囲に限り、上乗せしない。親 #4073 に割り当て済みの節番号（§81）への追記。
- 変えていないもの: tolerance 定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET` の値・`sn_coeff`・`shadow_check` とその係数 `N+4`（#4081 の担当）・依存・公開 API・`docs/spec`。
- GPU 実機 parity は未実測のまま。CPU の値で代替しない。

#### 81.8.1 実装

- `sn_judge` を `sn_judge_with::<R: Num>` と分岐 `sn_judge(…, use_lin)` に分けた（WeightNorm の `wn_group_judge` と同じ形）。`use_lin` なら `Lin`＋`entry_check_lin`、そうでなければ従来の `Rf`＋`sn_coeff(N)·M`。判定後は thread-local の領域を `lin_reset()` で解放する。
- `sn_fwd`・`sn_rev` の縮約（`σ_s`・`sp`・`σ_s` への cotangent）を `Num::total` に置き換えた。f32・`Rf`・`Dm` は従来と同じ逐次和なので値は不変（`σ_s` への cotangent の初項 `0 + c₀` の 0 の符号だけが違いうるが、比較する値には影響しない）。`Lin` は順序に依らない丸めの上界を足す。
- `Lin::total` を、項ごとの併合の繰り返し（`O(n²)`）から、事象の番号での安定な並べ替えと加算（`O(L log L)`）に変えた。同じ事象の係数を足す順序は項の順のままで、係数は逐次の併合と同じ（`total_matches_sequential_merge`）。WeightNorm の結果は変わらない。
- 係数列の束ね `Num::settle(self, anchors)`（既定は恒等。`Lin` だけが実装）を足し、`σ_s`（anchors なし）・`sp`（anchors: `σ_s`・`1/s`）・逆伝播の `σ_s` への cotangent（anchors: `σ_s`・`sp`・`1/σ_s`・`1/s`・`cot_t`・`cot_sp`）の直後に掛ける。
  - 理由: `σ_s`・`sp`・`σ_s` への cotangent・`Ŵ` は全要素に依存し、そのまま通すと各値の係数列が `O(N)` になって判定全体が `O(N³)` になる（N = 144 で `Rf` の約 3e8〜1e9 反復相当、N = 256 で約 1e11 反復相当。実測 3.6 秒）。
  - 健全性: anchors の係数列に現れる事象は厳密に残し、それ以外の項 `Σcₖδₖ` を `Σ|cₖ|μₖ` を大きさとする独立な事象 1 つ（係数 1）にまとめる。`|Σcₖδₖ| ≤ Σ|cₖ|μₖ` なので、束ねた上界は束ねない上界以上になる（`settle_never_shrinks_bound_and_keeps_anchor_events`）。`σ_s` の誤差（支配項。共有する事象）は全経路で係数を保つので、Hessian の項の間の打ち消しは残る。失うのは「`W_s` の要素ごとの事象」と「その要素を直接使う値」の相関だけ。
  - 閾値による残余事象への集約（#4078）とは選び方が違う（構造で anchors を指定する）。#4078 で統合しうる。本 PR は #4078 の作業を取り込まない。
- `Lin` を選ぶ条件 `sn_use_lin(N)`: `sn_lin_cost(N) = 300·N² ≤ LIN_BUDGET` かつ `16·sn_lin_events_max(N)·u < 0.01`（`sn_lin_events_max(N) = 20·N + 16`）。後者は `entry_check_lin` の余裕係数の上限で、超える N で `Lin` を選ぶと全要素が拒否されるため、`Rf` に残す（拒否範囲を広げない）。`N ≤ 472` が上限で、`[16,16]`（N = 256）は含み、`[32,32]` 以上は含まない（従来どおり `Rf`）。

#### 81.8.2 仮定

- §79.2 から引き継ぐ。除算・平方根を含め IEEE 754 の正しい丸めを仮定する（CPU・CUDA の既定と、Metal の `MathMode::Safe` + `Precise` の想定）。SpectralNorm の構造に `Sqrt` は無いが、仮定は `Lin` 全体の契約として書く。GPU 実機は未実測。

#### 81.8.3 実測（`spectral_norm_lin_judge_cost_measurement`。`#[ignore]`）

- 測定条件: CPU（x86_64 Linux）・rustc 1.98.1・`--release`・5 回の中央値。検査を常に通して全要素を走査させる。実行: `cargo test -p fandhe-ai-autodiff --release --lib spectral_norm_lin_judge_cost_measurement -- --ignored --nocapture`。

| N | 事象の総数 | `Lin` の所要時間 | `Rf` の 1 反復あたり | `Lin` の `Rf` 反復相当 |
|---|---|---|---|---|
| 16 | 332 | 0.25 ms | 4.2 ns | 5.9e4 |
| 64 | 1292 | 3.6 ms | 4.1 ns | 8.9e5 |
| 144 | 2892 | 10.5 ms | 2.0 ns | 5.2e6 |
| 256 | 5132 | 33 ms | 2.1 ns | 1.6e7 |
| 400 | 8012 | 80 ms | 2.2 ns | 3.7e7 |
| 484 | 9692 | 120 ms | 2.2 ns | 5.4e7 |

- 事象の総数は `20·N + 12`（forward と seed 1 回分の逆伝播）。`Lin` の反復相当は `N²` に比例し、`300·N²` が全点を覆う。

#### 81.8.4 拒否範囲の変化

- §81.2 の計測行列（112 行）のうち `sn_judge` の余裕を出せる 108 行（残る 4 行は走査量の上限）で、従来の `Rf` 版が拒否していたのは 75 行、`Lin` 版（`Lin` の条件内の行だけ `Lin`）が拒否するのは 55 行。**`Rf` で受理していた行が `Lin` で拒否に変わったものは 0 件**。`sn_judge` の拒否が外れた 20 行のうち 14 行は公開経路の判定が受理に、6 行は `shadow_check` のみの拒否に変わった。`[32,32]` 以上の行は `Rf` のままで余裕は不変。
- §81.5 の入力（余裕は `err/閾値`、1 以上で拒否）:

| 区分 | 形状 | amp | α | 上流スケール | `Rf` の余裕 | `Lin` の余裕 | `sh` の余裕 | 判定 |
|---|---|---|---|---|---|---|---|---|
| `sn_judge` のみが拒否していた | `[4,4]` | 1 | 2 | 1 | 2.898 | 0.128 | 1.7e-2 | 受理 |
| `sn_judge` のみが拒否していた | `[16,16]` | 1e3 | 0 | 1 | 18.08 | 0.209 | 0.150 | 受理 |
| `shadow_check` のみが拒否 | `[8,8]` | 1e3 | 0 | 1e3 | 6.3e-3 | 4.5e-4 | 1.093 | `shadow_check` で拒否（#4081） |
| `shadow_check` のみが拒否 | `[16,16]` | 1e3 | 2 | 1e3 | 9.8e-2 | 2.3e-3 | 1.630 | `shadow_check` で拒否（#4081） |

- 受理に変わった入力は、公開経路の 1 階・二階が独立な f64 の閉じた式と REQ-2 の閾値の 1/4 以内で一致する（`spectral_norm_followup_candidates_are_req2_within_f64`）。ほかに受理に変わった 6 入力でも REQ-2 比 < 1 を確かめる（`spectral_norm_newly_accepted_by_lin_match_f64_second_order`）。

#### 81.8.5 テスト

- soundness: `lin_bound_covers_f32_deviation_for_spectral_norm_sweep`（乱数・振幅 {1e-3, 1, 1e3}・α ∈ {0, 2}・上流 {1, 1e3}・形状 N = 6〜81 の 240 通り。`Lin` の上界が f32 の再現と縮約順を変えた再現の実測の誤差を全要素で押さえる。`tight > 0` で上界が桁違いに緩くないことも課す）。
- 変異確認（手動・コミットしない）: `Lin::bound` を 0 に変えると、この soundness テスト（と WeightNorm 版）が失敗する。戻して通ることを確認した。
- 拒否プローブ 3 件（`spectral_norm_zero_upstream_with_cancelling_sigma_is_rejected`・`spectral_norm_div_partial_overflow_is_rejected`・`spectral_norm_zero_upstream_with_cancelling_coefficient_matrix_is_rejected`）は無変更で拒否のまま通る。`sn_judge_lin_still_rejects_the_three_probes` が入力を `sn_judge` 単体へ再構成して `Lin` 版でも拒否されることを確かめる。`Lin::bound` を 0 にしても拒否のままなので、拒否の理由は上界の項ではなく `|V_str − V|`（`σ_s` の相殺・係数行列の相殺）と `sn_fwd` の f32 の ±inf の検査（Div 係数の overflow）である。
- `sn_judge_lin_accepts_what_rf_rejected`（§81.5 の 2 入力で `Lin` 版は受理・`Rf` 版は拒否）・`sn_lin_events_stay_within_bound`（事象の実測が `sn_lin_events_max` 以下）。

#### 81.8.6 後続

- `shadow_check` で止まる入力（上の表の下 2 行）と、N が大きい入力は #4081 で扱う。閾値による疎化の一般化は #4078、確保・clone の削減は #4077、LRN は #4088、`JUDGE_BUDGET` の見直しは #4072。

### 81.9 #4081: `shadow_check` の見積りを `Lin` の上界とホスト側の丸めで置き換える

#### 81.9.0 位置づけ

- #4081 の実装記録（親 #4073）。承認は #4073 の起票の範囲だけで、上乗せしない。変えていないもの: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・`sn_judge`・`sn_coeff`・`rounding_coeff`・LRN と WeightNorm の `shadow_check`・依存・公開 API・`docs/spec`。`lin.rs` は触っていない。
- GPU 実機 parity は未実測のまま。値はすべて CPU（x86_64 Linux・rustc 1.98.1・`--release`）の決定的入力の実測で、GPU の代替ではない。

#### 81.9.1 新しい見積り

`spectral_norm_cgrad` の `shadow_check` は、要素ごとに `err_i = |composed_i − host_i| + B_i`（係数 1。判定の閾値と式は従来どおり `judge::struct_check_unscaled`）で判定する。`B_i = B_str_i·(1 + 16·E·u) + B_host_i`（`norm_reparam.rs::sn_shadow_bound`）。根拠は `|composed − true| ≤ |composed − host| + |host − true|` で、`B_host` が第 2 項を、`B_str` が和の順序の違う構造の実現（他バックエンド・孫テープの再生）のずれを覆う。

- `B_str`: `sn_fwd::<Lin>` を 1 回だけ回し（`O(N log N)`。`sn_judge` の `O(N²)` とは別）、1 階 `dW = (t/σ_s)/s` の `Lin::bound()` に `1 + 16·E·u`（`E` は forward の事象数）を掛ける。そのために `SnFwd` に `dw` を保存した（値は不変）。
- `B_host`（`sn_host_bound`。`spectral_norm_vjp_host` の演算列を数える）: `σ_h` の f64 の和 `γ_{N+2}·Σ|W||P|`、`S_h = Σ f64(f32(up·W))` の積の丸め `u/(1−u)·B + N·2^-150` と f64 の和 `γ_N·B`、`σ_h` の相対誤差 `ε` の `1/σ`・`1/σ²` への伝播（`ε/(1−ε)`・`ε(2+ε)/(1−ε)²`）、f64 の演算の丸め `γ_5·(|up/σ_h| + |S_h/σ_h²·P|)`、最後の `as f32` の `u(1+2u)|host| + 2^-150`。一次近似の余裕として f64 評価の項に `1 + 8ε` を掛ける。`spectral_norm_vjp_host` 側にも対応のコメントを足した。
- フォールバック（拒否を増やさないための規則）: `16·E·u ≥ 0.01`（領域を作る前に `sn_lin_events_max` で判定）・`ε ≥ 0.01`・`σ_h = 0`・上界か host が非有限なら `None` とし、従来の `rounding_coeff(N+4)·m_abs` を使う。`W` に NaN があるときは従来どおり `m_abs` を NaN にして照合で拒否する側へ倒す。旧見積りとの `min` は取らない（旧見積りは `σ_s` の相殺を含まず健全性の根拠が無い）。
- 仮定: IEEE 754 の正しい丸め（§79.2・§81.8.2 から引き継ぐ）。

#### 81.9.2 実測

CPU・`spectral_norm_shadow_bound_breakdown_measurement`（`#[ignore]`）。余裕は `err/閾値`（1 以上で拒否）、内訳は余裕が最悪の要素。

| 形状 | amp | α | 上流 | 旧 `sh` の余裕 | 新 `sh` の余裕 | `|c−h|` | `B_str` | `B_host` | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| `[8,8]` | 1e3 | 0 | 1e3 | 1.093 | 0.656 | 1.1e-7 | 6.4e-6 | 6.3e-8 | 受理（旧: `shadow_check` で拒否） |
| `[16,16]` | 1e3 | 2 | 1e3 | 1.630 | 2.241 | 3.7e-9 | 3.7e-5 | 9.5e-8 | `shadow_check` で拒否のまま |
| `[4,4]` | 1 | 2 | 1 | 1.7e-2 | 1.7e-2 | 6.0e-8 | 1.6e-6 | 7.3e-8 | 受理 |
| `[16,16]` | 1e3 | 0 | 1 | 0.150 | 1.651 | 3.2e-8 | 1.8e-5 | 6.1e-9 | 拒否に変わった（81.9.3） |

`B_host` は `B_str` の 1/100 以下で、見積りを決めるのは `B_str`（`Lin` の上界）である。`[16,16]`（amp 1e3・α 2・上流 1e3）は `B_str`（3.7e-5）が閾値（1.65e-5）を超えるため、判定を合わせ込まず拒否のまま残した（受け入れ条件 1 の片方は未達）。

#### 81.9.3 拒否範囲の変化

§81.2 の 112 行（`spectral_norm_rejection_breakdown_measurement`）で、公開経路の判定は 受理 45→46、`shadow_check` のみの拒否 8→7、`sn_judge` の拒否 55、走査量 4 で、変化は次の 3 行だけ。

- 拒否→受理 2 行: `[8,8]`（amp 1e3・α 0・上流 1e3）、`[8,8]`（amp 1・α 0・上流 1）。
- 受理→拒否 1 行: `[16,16]`（amp 1e3・α 0・上流 1）。構造の 1 階の REQ-2 比は 1.5e-3 で実際の誤差は小さいが、`B_str` が `Σ|up·Ŵ|` の和の誤差 `γ_{N−1}` を順序に依らない上界として含み（相殺した `sp` の大きさに比例する旧見積りより大きい）、閾値を超えた。旧見積りは `σ_s` の相殺・和の順序を含まないため、この行の受理は旧見積りでは健全性の根拠が無かった。
- 「要注意」（`shadow_check` が通るのに構造の 1 階が f64 参照から REQ-2 を外す行）は 0 件のまま。1 階が REQ-2 を外す行は引き続き拒否される。

#### 81.9.4 テスト・変異確認

- `spectral_norm_shadow_bound_components_cover_deviations`: 乱数掃引（形状 4 通り・振幅 {1e-3, 1, 1e3}・α ∈ {0, 2}・上流 {1, 1e3}）で、構造側は f32 の再現と要素の並びを逆順・回転にした再現の 1 階が f64 の閉じた式から `B_str` 以内、ホスト側は `spectral_norm_vjp_host` の値が `B_host` 以内であることを成分ごとに確かめる（観測差を足した合成では見ない。真値の f64 評価の誤差 `~N·2^-53` だけ明示の許容を足す）。上界の総和が実誤差の総和の 1e4 倍未満であることも課す。
- `spectral_norm_shadow_bound_falls_back_to_none`（フォールバックの条件）・`spectral_norm_newly_accepted_by_shadow_bound_match_f64`（受理に変わった 2 入力の 1 階・二階が f64 参照と REQ-2 比 < 1）。`spectral_norm_followup_candidates_are_req2_within_f64` は新しい判定に更新した（REQ-2 比 < 0.25 の assert は残す）。
- 変異確認（手動・コミットしない）: `B_host` を 0 にすると、ホスト側の assert が失敗し、`B_str` を 0 にすると構造側の assert が失敗する。戻して通ることを確認した。
- 拒否プローブ（`*_is_rejected*` 群・`sn_judge_lin_still_rejects_the_three_probes`）は無変更で拒否のまま通る。

#### 81.9.5 後続・スコープ外

- WeightNorm へは `shadow_check(…, bound, 1.0, …)` に「`Lin` の上界 + ホスト側の上界」を渡す同じ形で使えるが、WN 用のホスト側の上界は未実装で、適用の判断は #4074。
- `B_str` の `γ_{N−1}Σ|·|` は最悪ケースの上界で、N が大きいと `[16,16]` のような入力が閾値を超える。さらに狭めるには和の順序を固定する等の前提が要る（本イシューの範囲外。#4072・#4077・#4078・#4088 とも別）。


### 81.10 #4084: `Lin` に `powf` の誤差規則を足す

#### 81.10.0 位置づけ

- #4084 の実装記録（親 #4073）。仮定の決定は #4083（2026-11-07 所有者決定）で、本節は上乗せしない。仮定: CPU の `f32::powf` は結果が正規化数の範囲で 2 ulp 以内（名前付き定数 `LIBM_F32_MAX_ULP = 2.0`。**設計値であって実測値ではない**）。底が 0 以下は拒否のまま、結果が非正規化数なら絶対誤差の項を足し、足せなければ拒否する。GPU・aarch64 Linux・macOS は未実測。
- 範囲は規則の追加だけ。`Num::powe`・`Num::pow_grad`（常に拒否）、WeightNorm・SpectralNorm の判定結果、tolerance 定数、parity baseline、`STAGE_BOUND_GUARD`、依存、公開 API、`docs/spec` は変えていない。新メソッド `Num::powf_bounded`・`Num::pow_grad_bounded` は本番から呼ばれず（配線は #4088〈LRN〉・#4095・#4096〈Triplet〉。`exp` の #4092 は定数を共有）、受理も拒否も変わらない。未配線の間は `#[cfg_attr(not(test), expect(dead_code))]` で clippy を通す（配線した時点で `unfulfilled_lint_expectations` になるので外すこと）。

#### 81.10.1 規則

記号: `x = self.v`、`y = x.powf(e)`（参照の指数 `e`）、`Δe = e_str − e`（構造の f32 が実際に使う指数 `e_str`。Triplet の `1.0/p32`・`p32−1.0` は `e as f32` と一致しない）、`L = |ln x|`、`ρ = 2·bound(self)/x`。

- 拒否（上界 NaN。NaN の底の taint は保つ）: `x` が NaN・0 以下・`f32::MAX` 超、`e`・`e_str` が非有限、`ρ > 1/2`、`Z = 2(|e|+|Δe|)ρ + |Δe|L` が `LIN_POWF_Z_MAX`（`2^-10`。本計画の設計値で #4083 の決定には無かったが、2026-11-07 に所有者が追認した〈記録: https://github.com/Fandhe-AI/fandhe-ai/issues/4083#issuecomment-6710229848〉。拒否する側にだけ働く）超、`|y|(1+2Z)(1+4u)` が `f32::MAX` 以上（構造が `inf` になりうる）。
- 受理: 底の事象への係数 `k = e·y/x`（共有した丸めの打ち消しを保つため余裕は掛けない）と、新しい独立な事象 1 つ `μ = 2·LIBM_F32_MAX_ULP·u·|y|(1+2Z) + LIBM_F32_MAX_ULP·2^-149 + |y|(|Δe|L + Z² + |e|ρ² + 2|Δe|ρ)`。1 ulp ≤ `2u|y|`。
- 根拠: `x̂ = x(1+δ)`（`|δ| ≤ ρ`）とすると `x̂^(e+Δe) = y·exp(z)`、`z = (e+Δe)ln(1+δ) + Δe·ln x`。`|ln(1+δ)| ≤ 2|δ|`・`|ln(1+δ) − δ| ≤ δ²` から `|z| ≤ Z`、`|z − (eδ + Δe ln x)| ≤ |e|ρ² + 2|Δe|ρ`。`|z| ≤ 1` で `|exp z − 1 − z| ≤ z²`・`|exp z − 1| ≤ 2|z|`。libm の誤差は `|y·exp z|·4u + 2^-148 ≤ 4u|y|(1+2Z) + 2^-148` で覆う。
- `pow_grad_bounded(e)`: `e == 0` は定数 0、`e as f32 == 0`（`e ≠ 0`）は拒否、それ以外は `Lin::k(e).times(powf_bounded(e−1, e_f32−1))`（f32 の `e * x.powf(e - 1.0)` と同じ演算列）。

#### 81.10.2 一次資料の確認

- glibc 2.42 の配布ソース（`ftp.gnu.org/gnu/glibc`）の `sysdeps/ieee754/flt-32/e_powf.c` の冒頭コメントは `ULP error: 0.82`（`relerr` 1.27·2^-26）。マニュアル（`manual/math.texi`）は「テストスイートは 9 ulp 超だけを誤りとする」と述べ、`powf` の ulp の表は持たない。
- `libm-test-ulps`（x86_64）は配布物の該当パスで見つからず**未確認**（#4083 の「`powf` は 1 ulp」は確認できていない）。sourceware の gitweb は自動取得を拒否されたので回避していない。2 ulp は設計値のまま。

#### 81.10.3 計測

x86_64 Linux・glibc 2.43（Ubuntu）・rustc 1.98.1・`--release`、`powf_ulp_measurement`（`--ignored`。参照は `f64::powf`。これも libm 依存で厳密値ではなく、誤差は f32 の ulp の約 `2^-29`）。各層 268,435,460 件（`std::thread::available_parallelism()` のスレッド数で `div_ceil` 分割する実装で、計測環境は 10 スレッド。26,843,546 × 10 の値。**件数は環境のスレッド数で変わる**）。**乱数掃引であって証明ではない**。

| 層 | 最大 ulp | 最大の入力 `(x, e)` | overflow 件数 |
|---|---|---|---|
| 全域（結果 `2^-150..2^128`） | 0.7761 | (1.0225841, 3938.4214) | 2 |
| 非正規化数（結果 `2^-152..2^-125`） | 0.7567 | (1.0219586, -3991.4292) | 0 |
| オーバーフロー近傍（結果 `2^127..2^128.05`） | 0.8106 | (1.0233419, 3844.779) | 12,782,857 |
| 底が 1 の近く | 0.5251 | (0.9997633, 366043.38) | 0 |
| 大きい指数（`|e| ≥ 2^20` 近傍） | 0.5130 | (0.9999999, 715244800.0) | 0 |
| 実用域 | 0.5025 | (0.004238969, 7.617456) | 22,255,437 |

全層で 2 ulp 以内（glibc の注記 0.82 とも整合）。通常テスト `lin_powf_ulp_within_assumption` は各層 `2^17` 件を x86_64 Linux glibc でだけ既定実行し、他の環境は `ignore`（`powf_ulp_measurement` が全環境で実行可能）。

#### 81.10.4 未実測

GPU（CUDA・Metal・ROCm）、aarch64 Linux、macOS は未実測で、Linux x86_64 の値で代替しない。macOS の libm の精度は仮定のまま。この判定は GPU の値を保証しない。

#### 81.10.5 テスト・変異確認

- `lin_powf_bound_covers_f32_deviation_strata`（6 層 × `2^17` 件で受理全件 `|f32 − v| ≤ bound·(1+16Nu)`。受理 769,081 件・最大比 `dev/bound` 0.2868 を実測し、下限を 0.1 とした）、`lin_powf_bound_covers_composed_programs`（`(x+y)^e`・`(xy)^e z`・Triplet 形・LRN 形と `pow_grad_bounded`・`Z` が上限近傍の入力を、f32・和を逆順にした f32・`Lin` で突合）、決定的な拒否・受理のテスト（NaN の底、非正規化数の絶対項、`Δe ≠ 0`、`y/y` の打ち消し、`e == 0`）。既存の create_graph のテストと拒否プローブは無変更で通る。
- 変異確認（手動・コミットしない。戻して通ることを確認）: 上界を 0 にする → `lin_powf_bound_covers_composed_programs`・`lin_powf_bound_covers_f32_deviation_strata`・`powf_bounded_exponent_mismatch_widens_bound`・`powf_bounded_subnormal_result_gets_absolute_term` が失敗。`LIBM_F32_MAX_ULP = 0` → 掃引 2 本と `lin_powf_ulp_within_assumption` が失敗。絶対項を消す → strata と `powf_bounded_subnormal_result_gets_absolute_term` が失敗。`k = 0` だけ → 合成プログラムが失敗。`|Δe|·L` を消す → 合成プログラム（Triplet 形）が失敗。**二次の剰余（`Z² + |e|ρ² + 2|Δe|ρ`）を消す変異は、どのテストも失敗しなかった**（健全性の必要条件ではなく、数式上の余裕として残している）。

#### 81.10.6 後続・変えていないもの

- 配線側（#4088・#4095・#4096）への申し送り: `expect(dead_code)` を外す。`Dm` は `powe` 内で `e as f32 == 0` を見るので `e_str != e as f32` の呼び出しでは食い違いうる。`self.bound()` の走査が `lin_group_cost`・`LIN_BUDGET` に与える影響と、事象数 `N` の増加による `1 + 16·N·u` を確かめる。
- 変えていないもの: 上記 81.10.0 のとおり。

### 81.11 #4088: LRN の総括判定を `Lin` で追う

#### 81.11.0 位置づけ

- #4088 の実装記録（親 #4073。依存 #4084〈`powf` の規則〉・#4086〈`JUDGE_BUDGET` の集約〉はクローズ済み）。LRN の `create_graph` の総括判定（第 2 軸。`lrn_col_judge`）は、`Rf`（f64 の参照と各項の絶対値の和 `M`）と係数 `lrn_coeff(nt_f, nt_r, nchunks, β)·M` で判定していた。これは丸めを最終的な絶対値和に一律に掛ける最悪見積りで、相殺の大きい二階の要素を、実際の誤差が小さくても拒否する。WeightNorm（§79・§80）・SpectralNorm（§81.8）・Cosine（§82.8）と同じく、丸めの一次伝播 `Lin` で見積りを精密にする。LRN は `d^{-β}`・`d^{-β-1}`（`PowScalar`）を含むので、#4084 の `powf_bounded`・`pow_grad_bounded` を配線する。
- 守ったもの: 判定は緩めない。tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、`JUDGE_BUDGET`、`LIN_BUDGET`、`LIBM_F32_MAX_ULP`、依存、公開 API、`docs/spec` は変えていない。既存の拒否プローブ（統合テスト 4 件）は無変更で拒否のまま通る。
- 仮定は #4083（2026-11-07 所有者決定）の「`f32::powf` は結果が正規化数の範囲で 2 ulp 以内」と、IEEE 754 の正しい丸め（除算・平方根。§80.1）。**どちらも CPU（x86_64 Linux・glibc）の値であって、GPU・aarch64 Linux・macOS は未実測**。この判定は GPU の値を保証しない。

#### 81.11.1 実装

- **either 受理**（要素ごと）。まず従来の `Rf`（`entry_check`）で判定し、拒否した要素だけを `Lin`（`entry_check_lin`）で判定し直して、どちらかが受理すれば受理する。どちらの見積りも f32 構造の誤差の上界として独立に健全なので、片方が閾値内なら REQ-2 は成り立つ（§82.8 と同じ論拠）。**`Rf` で受理していた要素が拒否に変わることは構造上起きない**。WeightNorm・SpectralNorm のようにテンソル単位で `Rf` を `Lin` に置き換えない理由: NaN を含む列で `β = 0`（または `β = −1` の `b`）のとき、f32 の `NaN.powf(0) = 1` は厳密で `Rf` は受理するが、`Lin::powf_bounded` は NaN の底を「上界なし」にするので、置き換えると受理していた要素が拒否に変わる。
- `Lin` は遅延して作る（`LrnLinState`）。`Rf` がその列で最初に拒否した要素のときだけ forward を 1 回作り、seed ごとに `lin_truncate` で forward の直後へ戻してから逆伝播を 1 回だけ回す。`Drop` で領域を解放する（エラーで抜ける経路を含む）。`Rf` で全部受理する速い経路は `Lin` を一切作らない。`Lin` の forward が ±inf、または f32 と NaN の位置が一致しない場合は救済せず `Rf` の拒否を返す。厳密モード（`lin_reset`）を使い、疎モード・`settle` は使わない（LRN の係数列は窓の幅で上限が決まり、全要素に依存するハブ値が無い）。
- **冪の配線**: `lrn_col_fwd` の `d.powe(−β)`・`d.powe(−β−1)` を `powf_bounded(e, e as f32)` に、`pow_grad(e)` を `pow_grad_bounded(e)` に替えた。構造が使う指数は `(−β) as f32`・`(−β − 1.0) as f32` で `e_str == e as f32`。f32・`Rf`・`Dm` の値は変わらない（`Rf`・`Dm` は既定実装で `powe`／`pow_grad` へ委ねる）。**§81.10.6 の申し送りへの回答**: `Dm` は `powe` 内で `e as f32 == 0` を見るが、LRN は `e_str == e as f32` なので構造と食い違わない。`Num::powf_bounded`・`pow_grad_bounded` の `expect(dead_code)` は外した（Triplet〈#4095・#4096〉は配線側で確認する）。
- **縮約の順序**: 子テープが勾配を足す順序は再現（`lrn_col_rev`）の順序と一致する保証がない。複数の寄与を足す箇所（`sq[l]` への窓の蓄積、`xs[l]` への寄与〈t2・`z` の経路・`sq` の 2 回〉、`d[j]`・`up[j]` への 2 経路）を `Num::total` に替え、`Lin` の上界を順序に依らないものにした。f32・`Rf`・`Dm` の `total` は 0 から順に足す fold で値は変わらない（既存のエミュレーションのテストが無変更で通る）。
- **適用条件** `lrn_use_lin`（テンソル単位）: `16·lrn_lin_events_max·u < 0.01` かつ `判定する列数·lrn_lin_cost ≤ LIN_BUDGET`。満たさないテンソルは `Rf` だけで判定する（受理の集合は従来と同じ）。`lrn_lin_events_max(c, win, nchunks) = c·(20 + 2·W) + 2·nchunks·c + 100`、`lrn_lin_cost(c, win) = c·(300 + 3·W³) + 2000`（`W = nf + nr`）。
- **`α = 0` の分岐**: 第 2 軸は `entry_check(Rf::k(f), …, rounding_coeff(4))` を `entry_check_lin(Lin::k(f), f as f32, …)` に置き換えた（この要素の f32 の値は `f as f32` そのもので、誤差は f32 への丸め 1 回。従来の `12·2^-23·f` は約 24 倍の余裕だった。`Lin::k` の上界は厳密に計算した丸め誤差で、`Rf` が受理する入力は `Lin` も受理する）。1 階の照合 `shadow_check` は `lrn_alpha0_shadow_bound` の要素ごとの上界 `B_str·(1 + 16·E·u) + B_host` を係数 1 で渡す。`B_str` は `Lin::k(g)·Lin::k(f)` の上界、`B_host = 2^-53·|g·f| + u(1+2u)|host| + 2^-150`。根拠: `α = 0` のとき `column_denominators` は `f64(k) + 0·Σx²`（入口で ±inf を拒否済みなので有限）で `d = k` を厳密に返し、ホストの `dx = f64(g)·d^{-β} − 0·x·acc` は呼び出し元の `f = k.powf(−β)` と同じ `f64::powf` の呼び出しなので同じ値になる。ホストが NaN の要素は上界を使わず、上界が非有限なら `None` で従来の `rounding_coeff(4)·m` に戻す。実効の変化はほぼ無い（従来の係数も実質的に拒否していない）。

#### 81.11.2 実測

測定条件: x86_64 Linux・rustc 1.98.1・`--release`・CPU。ホスト名・個人のパスは記録しない。

- 費用・事象数（`lrn_lin_judge_cost_measurement`。`--ignored`。`c` = 4〜256・`size` = 1〜17・β = 0.75／2／−1・全 seed の `Lin` 逆伝播を回す最悪の場合。`Rf` の 1 反復時間で換算）: 事象数の最大は `c·(16 + 1.03·W)` 程度（小さい `c` は定数項が大きく `c = 4`・`size = 17` で 173、`c = 256`・`size = 17` で 13047）で、`lrn_lin_events_max` が全点を覆う。走査量（`Rf` の 1 反復相当）は `c` あたり `W = 2` で約 200、4 で約 380、6 で約 720、10 で約 1950、18 で約 8000、34 で約 76000 で、`lrn_lin_cost` が全点を覆う（超過 0 件）。測っていない範囲（`c > 256`・`size > 17`）へは外挿しない。`LIN_BUDGET`（`2^26`）いっぱいの最悪時間は、1 列あたりの実測時間（`c = 64`・`size = 5` で約 0.5 ms、`size = 17` で約 12 ms、`c = 256`・`size = 9` で約 7.7 ms）× 許される列数から約 0.1〜0.2 秒と算出した（直接計測ではない）。
- 拒否範囲の変化（`lrn_rejection_breakdown_measurement`。`--ignored`。`c ∈ {4, 16, 64}`・`size ∈ {1, 2, 3, 5}`・β ∈ {0.75, 2, −1, 0.5}・(α, k) ∈ {(1e-4, 2), (1, 1), (1, 1e-3), (10, 1e-6)}・振幅 {1e-3, 1, 1e3}・上流 {1, 1e3} の 1152 列。値は決定的な `pattern`）:

| 区分 | 件数 |
|---|---|
| 判定した列 | 1152 |
| 従来の `Rf` が拒否 | 134 |
| `Rf` が拒否し either 受理で受理に変わった | 98 |
| 受理に変わったうち公開経路も受理 | 77 |
| 受理に変わったが公開経路の `shadow_check` が拒否 | 21 |
| **`Rf` で受理 → 拒否に変わった** | **0** |

  受理に変わった 98 件の f64 参照との REQ-2 比（`min(絶対/1e-5, 相対/1e-3)` の最大。1 未満で一致）は最大 0.032。

#### 81.11.3 受理に変わった入力（AC1）

`Rf` だけなら拒否し、公開経路も受理し、f64 の参照と REQ-2 で一致する入力（`C = 4`。損失は `Σ w·y`。f64 の参照は損失の Hessian の二階中央差分）:

| x | w（上流） | size | α | β | k | REQ-2 比（最大） |
|---|---|---|---|---|---|---|
| [0.9, −0.6, 0.4, 1.1] | [1, 1, 1, 1] | 3 | 1 | 2 | 1e-3 | 8.0e-3 |
| [0.9, −0.6, 0.4, 1.1] | [1, 0.5, −0.8, 0.3] | 2 | 1 | 0.5 | 1e-3 | 2.1e-3 |
| [1.2, −0.4, 0.6, −0.9] | [1, 0.5, −0.8, 0.3] | 5 | 1 | 2 | 1e-3 | 7.0e-3 |

（`lrn_col_judge_lin_accepts_what_rf_rejected` が `Rf` 単独の拒否・either の受理・REQ-2 比 < 1/4 を、統合テスト `lrn_newly_accepted_by_lin_match_f64_second_order` が公開経路の受理と f64 参照との REQ-2 一致を確かめる。）

#### 81.11.4 テスト・変異確認

- soundness: `lin_bound_covers_f32_deviation_for_lrn_sweep`（乱数 240 通り。f32 の再現と和の順序を逆にした再現の誤差を `Lin` の上界が全 seed・全要素で押さえる。`tight > 0` も課す）、`lrn_lin_bound_covers_child_tape_second_order`（子テープが実際に出す二階の値が `Lin` の値 ± 上界に収まる。足し順の違いの実測）、`lrn_lin_events_stay_within_bound`（事象数の上界）、`lrn_alpha_zero_shadow_bound_covers_structure_vs_host`（構造とホストの差を `α = 0` の上界が覆い、従来の `rounding_coeff(4)·|g·f|` の半分未満）。
- 拒否: `lrn_col_judge_lin_still_rejects_probes`（相殺〈`x = 2^-33`・`k = 1e-28`〉・スケール復元の underflow〈`x = 2^-80`・`α = 1e36`〉・pow 係数の overflow、および実際の誤差〈REQ-2 比 約 0.02〉は小さいが `Lin` の上界が閾値を超える入力）。統合テストの 4 プローブ（`lrn_pow_scalar_coefficient_f32_overflow_is_rejected_child_empty`・`lrn_zero_upstream_with_cancelling_diagonal_is_rejected`・`lrn_scale_restoration_cotangent_underflow_is_rejected_or_exact`・`lrn_all_nan_window_column_with_finite_second_order_path_is_rejected`）は無変更で通る。
- 変異確認（手動・コミットしない。戻して通ることを確認）: `Lin::bound` を 0 にすると `lin_bound_covers_f32_deviation_for_lrn_sweep`・`lrn_lin_bound_covers_child_tape_second_order`・`lrn_alpha_zero_shadow_bound_covers_structure_vs_host`・`lrn_col_judge_lin_still_rejects_probes`（上界だけが拒否の根拠の入力）が失敗する（ほかの `Lin` の soundness テストも失敗する）。**統合テストの既存プローブ 4 件は `Lin::bound` を 0 にしても拒否のまま**で、拒否の理由は上界の項ではなく `|V_str − V|`（相殺・underflow）と forward の f32 の ±inf・NaN の検査である（§81.8.5 の SpectralNorm と同じ）。`α = 0` の `B_host` を 0 にすると `lrn_alpha_zero_shadow_bound_covers_structure_vs_host` が失敗する。

#### 81.11.5 一般の分岐の `shadow_check`（据え置き）

- `B_str` は作れる（forward に縮約が無いので `lrn_col_fwd::<Lin>` の `dx` の上界で足りる）が、`B_host` にはホストの `local_response_norm_vjp_host` が使う f64 の `d.powf(−β)`・`d.powf(−β−1)` の精度の仮定が要る。#4083 の決定は CPU の f32 の `powf`／`exp` に限られ、f64 の `powf` の精度は決まっていない。新しい仮定を自分で置かないため、一般の分岐の照合は `rounding_coeff(nt_f + nt_r + 4)·m_abs` のままにした。
- 影響: 上の表の「受理に変わったが公開経路の `shadow_check` が拒否」21 件（受理に変わった 98 件の約 2 割）。f64 の `powf` の精度の仮定を決めれば、これらも受理に変えられる見込み。

#### 81.11.6 後続・スコープ外・変えていないもの

- 後続候補（Issue は起票していない。起票は所有者承認が要る）: 一般の分岐の `shadow_check` の置き換え（ホストの f64 `powf` の精度の仮定の決定が要る）。
- スコープ外: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS の実測。`lrn_lin_cost`・`lrn_lin_events_max` の測っていない範囲（`c > 256`・`size > 17`）への外挿。
- 変えていないもの: 上記 81.11.0 のとおり。WeightNorm・SpectralNorm・Cosine の結果は変わらない。

## 82. 計測・設計記録（イシュー #4089・親 #4071。損失のクラス軸系の create_graph の拒否の内訳と後続で受理に変える入力）

### 82.0 位置づけ

- 範囲は計測と記録だけ。判定（`struct_check`・`cewo_cancel_check`・`cosine_cancel_check`・`triplet_cancel_check`・`pair_info`・`rounding_coeff`）、本番経路、tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、`JUDGE_BUDGET`、依存、`docs/spec`、公開 API は変えていない。既存の拒否プローブ（統合テスト `create_graph_loss_class.rs`）も変えていない（27 件が無変更で通る）。
- 親 #4071 は、損失のクラス軸系の相殺の総括判定（§55.2・§77）が、`(|V_str − V| + coeff·M)·scale` の保守的な見積りで REQ-2 の範囲内の入力まで拒否している、という仮説に立つ（§77.3・§79.6）。本節はその仮説を族ごと（Cosine・CE〈既定 CE と CEWO〉・Triplet）に実測で確かめ、後続（#4090／#4091 Cosine、#4092 `Lin` の exp、#4093／#4094 CE・CEWO、#4095／#4096 Triplet）が受理に変える入力を定義する。承認は #4071 の起票に書かれた範囲だけで、本節は上乗せしていない。
- 追加したのはテストの記録フックだけで、`#[cfg(test)]` 限定（`loss_class.rs::probe`）。`struct_check` は `judge::struct_check` の戻り値をそのまま返し（記録は戻り値を変えない・迂回や続行のモードは無い）、非 test ビルドの本体は変わらない。フックは拒否した呼び出しの入力 `(v, v_str, m, scale, coeff)` と、行の `flag`（`deviates` が真で f32 再現値の経路に入ったか）を、計測テストが開く記録にだけ積む。
- 節番号は親ごとに割り当て済みの §82（§81 は #4073 の記録）。

### 82.1 拒否の段の並び

先に当たった段が拒否の理由になる。

- Cosine（`cosine_cgrad`）: `checked_shape` → y の長さ → `reject_inf`（入力の ±inf）→ `upstream_scale`（`g` の有限・段）→ 行ごとに `stage(…)` 群 → `cosine_cancel_check` → `check_g_cotangent`。
- 既定 CE（`create_graph.rs` の `Op::CrossEntropyLoss` 腕）: `ce_cancel_check`（内部で `cewo_cancel_check` を `A=1`・`B=onehot`・`W=n` で呼ぶ）。非有限の `g` は新たに拒否しない（§77.2）。構造は `softmax(x) − onehot` に `s_b` を掛けるだけ。
- CEWO（`cewo_cgrad`）: 形状・`class_weight` 長の契約 → 早期ゼロ → `reject_inf` → `upstream_abs` → 重み和の段検査 → サンプルごとに `stage(…)` と `cewo_cancel_check`。
- Triplet（`triplet_cgrad`）: `reject_inf` → `upstream_scale` → `stage(p)`・`stage(sb·p²)` → `pair_info`（`1<p<2` の 0 レーン・f32 再構成の桁落ち・スケール下限・`|u|^p` の和の下限／上限・大きな p の norm 丸め・各段）→ `p≠1` の行ごとに `triplet_cancel_check`（`coeff = rounding_coeff(d) + 2((p−1)+1)(κ+1)·2^-23`）→ `check_g_cotangent`。

相殺判定の中の `struct_check` は、拒否の判断が `err = |V_str − V| + coeff·M` と、閾値 `err·scale < 1e-5` または `err ≤ (1e-3/2)·|V|` で決まる（`judge::struct_check`）。Cosine の `flag` が偽の行は `V_str = V` なので、必ず `coeff·M` の項だけで決まる。`flag` が真のときだけ `|V_str − V|` が効きうる。

### 82.2 拒否の内訳（実測）

- 測定条件: CPU（x86_64 Linux）・rustc 1.98.1・`--release`。入力は決定的（固定の `pattern` と明示的な定数。乱数なし）。2 回実行して全 660 行が一致した。GPU は未実測。
- 実行: `cargo test -p fandhe-ai-autodiff --release --lib loss_class_rejection_breakdown_measurement -- --ignored --nocapture`（約 0.6 秒。`#[ignore]` で通常の CI は回さない）。出力は `LCROW` 行。
- テスト `loss_class_tests.rs::loss_class_rejection_breakdown_measurement`（`#[ignore]`）が、公開経路（`backward_create_graph`）の拒否を文面とフックの記録で分類し（計測用の分類。本番が文面に依存するわけではない）、拒否された入力でも本番と同じ演算順の構造を子テープに手で組んで実際の f32 の二階を測り、独立な f64 の閉じた式と REQ-2 で比べる（判定は迂回しない）。計測の健全性 assert（相殺判定で拒否したのに不合格の記録が無い・受理なのに不合格の記録がある・拒否後に `child` が空でない）が 1 件も落ちなかった。
- 入力はいずれも 1 サンプル（Cosine は 1 行 `[1,d]`、CE は `[1,C]`、Triplet は `[1,d]`）で、上流は 2 のべき乗 `2^0`・`2^13`・`2^20`（Triplet は `2^0`・`2^20`）。Sum（CEWO の weight だけ Mean で `W = w_t`）。REQ-2 比は seed の部分集合（先頭 4・末尾 4・target 等）の全入力要素で測り、判定は全要素。`REQ-2 比` は `|f32 の二階 − f64 の閉じた式| / max(1e-5, 1e-3·|真値|)`（1 未満で合格）で、x への二階と `g` への二階の大きい方。
- 入力の軸:
  - CE: 種別 `{既定 CE, CEWO-weight（class_weight・Mean）, CEWO-smooth（label_smoothing=0.1・Sum）}`、`C ∈ {2, 10, 100, 1000, 2000, 2100, 4000}`、target の logit に足す余裕 `{5, 10, 20, 40}`、上流 `{2^0, 2^13, 2^20}`（各 84 行）。1 サンプルでは 3 種別の x への二階が一致するため、3 種別は同じ値になる（複数サンプル・ignore_index は未測定）。
  - Cosine: `d ∈ {1, 2, 8, 64, 512, 2048, 4096}`、平行からのずれ `b = a + δ·pattern` の `δ ∈ {0, 1e-2, 1e-4, 1e-6}`、`y ∈ {+1, −1}`、上流 `{2^0, 2^13, 2^20}`（168 行）。
  - Triplet: 支配成分 1 に対する他成分の比 `r ∈ {1e-1, 1e-3, 1e-6}`、`d ∈ {2, 8, 64, 512}`、`p ∈ {2, 1.5, 3, 10, 50}`、swap `{off, on}`、上流 `{2^0, 2^20}`（240 行。margin は十分大きく常に active、eps = 0）。

#### 結果の要約

「過剰」は REQ-2 比が 1/4 未満、「中間」は 1/4 以上 1 未満、「真に外れる」は 1 以上（拒否のままであるべき）。「受理なのに REQ-2 を外す」行はどの族にも 0 件だった。

| 族 | 行数 | 受理 | 段検査 | pair_info | 相殺判定 | うち `coeff·m` のみ | うち両方 | V_str−V の項のみ／合算でのみ | 過剰 | 中間 | 真に外れる |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 既定 CE | 84 | 18 | 0 | - | 66 | 50 | 16 | 0 | 47 | 3 | 16 |
| CEWO-weight | 84 | 18 | 0 | - | 66 | 50 | 16 | 0 | 47 | 3 | 16 |
| CEWO-smooth | 84 | 18 | 0 | - | 66 | 50 | 16 | 0 | 47 | 3 | 16 |
| Cosine | 168 | 96 | 0 | - | 72 | 72 | 0 | 0 | 50 | 6 | 16 |
| Triplet | 240 | 26 | 0 | 4 | 210 | 170（`flag` 経路 72・非 `flag` 98） | 40 | 0 | 113 | 34 | 63 |

- **拒否は相殺判定の `coeff·m` の項で決まる**: 相殺判定の拒否 480 行（族別の行数の合計）はすべて `coeff·m` の項が閾値を超えていて、`|V_str − V|` の項だけで超えた行は 0 件。両方が超えたのは CE 系 3 族の 48 行（16 行ずつ）と Triplet の 40 行で、いずれも `coeff·m` の項が単独でも超える。`flag` 経路（f32 再現値で組む経路）で拒否されたのは Triplet の 72 行（`p = 10`・`p = 50`）だけで、Cosine と CE は 0 件。
- **REQ-2 内なのに拒否される行が多い**: 相殺判定の拒否 480 行のうち 304 行（既定 CE 47・CEWO-weight 47・CEWO-smooth 47・Cosine 50・Triplet 113）は、実際の f32 の二階が f64 の閉じた式と REQ-2 の閾値の 1/4 未満で一致している。この 304 行の見積りの余裕 `err/閾値` は 1.001〜3.6e8（中央値 15.5）で、余裕の大きさだけでは「過剰」と「真に外れる」を区別できない（余裕が 1e3 を超える拒否 192 行のうち、REQ-2 内は CE 系 3 族の 14 行ずつ＋Triplet 26 行の 68 行、中間は Triplet 8 行、真に外れるのは 116 行）。
- **真に外れる行は拒否のままであるべき**: CE の「両方」16 行（確信度の高い行 `margin ≥ 20` ＋大きな上流）、Cosine の `d = 1` の平行な行 16 行、Triplet の `p = 50`・上流 `2^20` などで REQ-2 比は 1 を超え、判定は正しい。
- `pair_info` で拒否したのは Triplet の 4 行（`d = 64, 512`・`r = 1e-6`・`p = 1.5`・swap on。どの理由かは未分類）で、この 4 行は手組みの構造を作れないため REQ-2 比は未測定。
- 受理 176 行（CE 系 3 族 × 18 + Cosine 96 + Triplet 26）はすべて REQ-2 比が 1 未満（最大 1.35e-2）で、「判定を通ったのに REQ-2 を外す」行は 0 件（soundness の観察）。

#### 入力の軸ごとの判定の現れ方（`A` 受理・`o` 過剰・`m` 中間・`T` 真に外れる・`f` `flag` 経路で過剰・`M*`/`T*` `flag` 経路で中間／真に外れる・`P` pair_info）

既定 CE（1 サンプル。列は余裕 5・10・20・40 × 上流 `2^0`・`2^13`・`2^20`。CEWO は同じ）:

| C \ 余裕, 上流 | 5 | 5 | 5 | 10 | 10 | 10 | 20 | 20 | 20 | 40 | 40 | 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | A | A | A | A | T | T | A | T | T | A | o | o |
| 10 | A | A | A | A | o | o | A | T | T | A | o | o |
| 100 | A | A | A | o | o | o | o | T | T | o | o | o |
| 1000 | A | A | A | o | o | o | o | T | T | o | o | o |
| 2000 | o | o | o | o | o | o | m | T | T | o | o | o |
| 2100 | o | o | o | o | o | o | m | T | T | o | o | o |
| 4000 | o | o | o | o | o | o | m | T | T | o | o | o |

- 軸長 `C` が 1000 以下だと余裕 5 は受理され、2000 以上では余裕 5 でも上流 `2^0` から拒否される（余裕 5・`C = 2000` で `err/閾値` = 1.106、`2100` で 1.154、`4000` で 2.06。実際の REQ-2 比は 4.6e-4〜2.4e-3）。拒否は対角の曲率 `Softmax の対角の曲率`（`1 − y_j` の相殺）で決まり、`rounding_coeff(C)` が `C` に比例して増える（`C = 2000` で 4.8e-4、`4000` で 9.5e-4）ことで相対の閾値 `5e-4` に近づく。親が書く「`C` が約 2000 を境に非対角が相対判定に収まらなくなる」境界は、この入力の範囲では対角の曲率が先に拒否するため非対角の判定としては観測できていない（`C ≥ 2096` で `rounding_coeff(C) > 5e-4` になること自体は式のとおり）。
- 余裕 10 以上では `C = 100` から、REQ-2 比 2〜6e-2 の入力が上流 `2^0` でも拒否される（余裕 10・`C = 100`・`2^0` の `err/閾値` は 4.86、実際の REQ-2 比 2.5e-2）。

Cosine（`d × (δ, y, 上流)`。24 列を `δ ∈ {0, 1e-2, 1e-4, 1e-6}`・`y ∈ {+1, −1}`・上流 `{2^0, 2^13, 2^20}` の順に並べた 1 行の文字列）:

| d | 判定の並び |
|---|---|
| 1 | `oTToTTmTTmTTmTTmTTmTTmTT`（d = 1 は平行そのもので ε の吸収により真に外れる行が 16 行） |
| 2, 8, 64 | すべて `A`（72 行） |
| 512, 2048, 4096 | `A`（上流 `2^0`）と `o`（`2^13`・`2^20`）の繰り返し（上流が大きいと `coeff·m` の項が閾値を超え、実際の REQ-2 比は 6.8e-4〜8.2e-3） |

Triplet（上流 `2^0`。`r × d` の行、`p` ごとに swap off・on の 2 列）:

| (r, d) | p=2 | p=1.5 | p=3 | p=10 | p=50 |
|---|---|---|---|---|---|
| 1e-1, 2 | A A | A A | o o | o o | M* M* |
| 1e-1, 8 | A A | A A | o o | o o | M* M* |
| 1e-1, 64 | A A | o o | o o | o o | M* M* |
| 1e-1, 512 | o o | o o | o o | o o | M* M* |
| 1e-3, 64 | o o | o o | o o | o f | M* M* |
| 1e-3, 512 | m m | o o | o o | o f | M* M* |
| 1e-6, 64 | o o | o P | o o | f f | M* M* |
| 1e-6, 512 | o o | o P | o o | f f | M* M* |

- Triplet の `p = 50` は `flag` 経路（f32 の `|u|^p`・norm 再現の丸め）で拒否され、REQ-2 比は 0.38（中間）。上流 `2^20` では `T*` になる。`p = 10` で支配成分が 1 でほかが 1e-6 の行は、真値自体が `1e-43` 台で f32 の二階が 0 でも REQ-2 内（`f`）。

#### 代表行

余裕は `err/閾値`（1 以上で拒否）。`REQ-2 比` は f32 の二階を f64 の閉じた式と比べた最大値（x への二階／`g` への二階）。

| 族 | 入力 | 上流 | 公開経路 | 余裕 | 経路 | REQ-2 比 x／g |
|---|---|---|---|---|---|---|
| CE | `C=100`・余裕 10 | 2^0 | 相殺判定 `coeff·m` のみ | 4.86 | 非 flag | 2.5e-2／2.5e-2 |
| CE | `C=2100`・余裕 10 | 2^0 | 相殺判定 `coeff·m` のみ | 23.3 | 非 flag | 2.1e-2／2.3e-2 |
| CE | `C=2`・余裕 20 | 2^13 | 相殺判定 両方 | 1.56e3 | 非 flag | 1.59（真に外れる）／1.9e-4 |
| CEWO-weight | `C=100`・余裕 10 | 2^0 | 相殺判定 `coeff·m` のみ | 4.86 | 非 flag | 2.5e-2／2.6e-2 |
| CEWO-smooth | `C=1000`・余裕 10 | 2^0 | 相殺判定 `coeff·m` のみ | 22.8 | 非 flag | 1.9e-2／1.4e-2 |
| Cosine | `d=512`・`δ=1e-2`・`y=+1` | 2^20 | 相殺判定 `coeff·m` のみ | 1.32 | 非 flag | 6.1e-3／1.1e-4 |
| Cosine | `d=2048`・`δ=0`・`y=−1` | 2^13 | 相殺判定 `coeff·m` のみ | 2.11 | 非 flag | 1.7e-3／1.2e-5 |
| Cosine | `d=4096`・`δ=1e-4`・`y=+1` | 2^13 | 相殺判定 `coeff·m` のみ | 1.95 | 非 flag | 2.6e-3／1.2e-4 |
| Cosine | `d=1`・`δ=0`（`x1=x2` の平行） | 2^20 | 相殺判定 `coeff·m` のみ | 1.1e7 | 非 flag | 2.0e5（真に外れる）／1.3e-5 |
| Triplet | `d=64`・`r=1e-1`・`p=3`・swap off | 2^0 | 相殺判定 `coeff·m` のみ | 7.04 | 非 flag | 2.4e-2／1.6e-4 |
| Triplet | 同・swap on | 2^0 | 相殺判定 `coeff·m` のみ | 7.04 | 非 flag | 2.4e-2／1.6e-4 |
| Triplet | `d=512`・`r=1e-1`・`p=2` | 2^0 | 相殺判定 `coeff·m` のみ（g への二階） | 1.00 | 非 flag | 7.4e-4／8.0e-4 |
| Triplet | `d=64`・`r=1e-3`・`p=1.5` | 2^0 | 相殺判定 `coeff·m` のみ | 2.48 | 非 flag | 2.0e-2／5.1e-4 |
| Triplet | `d=64`・`r=1e-6`・`p=10` | 2^0 | 相殺判定 `coeff·m` のみ | 55.4 | flag | 6e-43／7e-50 |
| Triplet | `d=8`・`r=1e-1`・`p=50` | 2^0 | 相殺判定 `coeff·m` のみ | 386 | flag | 0.38（中間）／5e-47 |
| Triplet | `d=2`・`r=1e-1`・`p=3` | 2^20 | 相殺判定 `coeff·m` のみ | 35.6 | 非 flag | 0.55（中間）／1.3e-4 |

### 82.3 誤差の構成の観察

観察した範囲の事実だけを書く（一般化はしない）。

- 見積りの `coeff` は CE では軸長 `C`、Cosine・Triplet では行の幅 `d` に比例する（`(2d+4)·2^-23`。Triplet はさらに `p` と差分の条件数 `κ` に比例する項が加わる）。受理と拒否の境は、同じ入力でも `d`・`C` と上流の大きさで動く（Cosine は `d = 64` まで受理、`d = 512` 以上は上流 `2^13` 以上で拒否。拒否された `d ≥ 512` の実際の REQ-2 比は 6.8e-4〜8.2e-3）。
- 実際の f32 の二階の REQ-2 比は、Cosine の拒否された `d = 512〜4096` で 6.8e-4〜8.2e-3 に収まり、`d` に比例しては増えない（`coeff` は `d` に比例して増える）。保守的な `coeff·m` の増え方と実際の誤差の増え方が揃っていない。
- Triplet の `m`（絶対値和）に `p` が効く: `p = 3` は `p = 2`・`p = 1.5` より小さい `d` から拒否される（`d = 2` から）。`p = 50` は `d` に依らず `flag` 経路で、f32 の `|u|^p` が丸め誤差の見積りを超えてずれる。
- 余裕の大きさでは「過剰」と「真に外れる」を分けられない: 過剰の拒否の余裕は 1.001〜3.6e8、真に外れる拒否の余裕は 3.3〜2.3e9 に及ぶ（CE の余裕 40 に上流 `2^20` を掛けた行は、余裕 2e5〜2e8 でも REQ-2 比 4e-7〜1.7e-3）。後続が受理に変える範囲を決めるには、余裕ではなく `Lin` による精密な上界（#4090 以降）が要る。

### 82.4 後続で受理に変える入力

選定基準: (a) 現在、相殺判定の `coeff·m` の項だけで拒否される（段検査・`pair_info`・非有限での拒否は除く）、(b) 実際の f32 の二階（x と `g`）が、独立な f64 の閉じた式と REQ-2 の閾値の 1/4 以内で一致、(c) 参照の f64 の丸めの不確かさ（項の絶対値和 × `4·2^-52` を同じ閾値で割った比）が 5% 未満、(d) 既存の拒否プローブの入力と重ならない、(e) 決定的に再構成できる、(f) 族ごとに少なくとも 1 件（Triplet は `flag` 経路を含める）。Cosine には `flag` 経路で拒否される入力が計測の範囲に無く、候補は非 `flag` のみ（82.5）。

候補（テストの関数名で再利用できる）:

| 族 | 関数 | 入力 | 現在の拒否 | 余裕 | REQ-2 比 x／g |
|---|---|---|---|---|---|
| 既定 CE | `ce_followup_candidates()` | `C=100`・余裕 10・`2^0` | 相殺判定 `coeff·m` のみ・非 flag | 4.86 | 2.5e-2／2.5e-2 |
| 既定 CE | 同 | `C=2100`・余裕 10・`2^0` | 同 | 23.3 | 2.1e-2／2.3e-2 |
| CEWO-weight | 同 | `C=100`・余裕 10・`2^0`（Mean・`W=w_t`） | 同 | 4.86 | 2.5e-2／2.6e-2 |
| CEWO-smooth | 同 | `C=1000`・余裕 10・`2^0` | 同 | 22.8 | 1.9e-2／1.4e-2 |
| Cosine | `cosine_followup_candidates()` | `d=512`・`δ=1e-2`・`y=+1`・`2^20` | 同 | 1.32 | 6.1e-3／1.1e-4 |
| Cosine | 同 | `d=2048`・`δ=0`・`y=−1`・`2^13` | 同 | 2.11 | 1.7e-3／1.2e-5 |
| Cosine | 同 | `d=4096`・`δ=1e-4`・`y=+1`・`2^13` | 同 | 1.95 | 2.6e-3／1.2e-4 |
| Triplet | `triplet_followup_candidates()` | `d=64`・`r=1e-1`・`p=3`・swap off・`2^0` | 同 | 7.04 | 2.4e-2／1.6e-4 |
| Triplet | 同 | 同・swap on | 同 | 7.04 | 2.4e-2／1.6e-4 |
| Triplet | 同 | `d=512`・`r=1e-1`・`p=2`・swap off（`g` 経路） | 同 | 1.00 | 7.4e-4／8.0e-4 |
| Triplet | 同 | `d=64`・`r=1e-3`・`p=1.5`・swap off | 同 | 2.48 | 2.0e-2／5.1e-4 |
| Triplet | 同 | `d=64`・`r=1e-6`・`p=10`・swap off（`flag` 経路） | 同・flag | 55.4 | 6e-43／7e-50 |

入力の再構成（いずれも `loss_class_tests.rs` の定義）:

- `pattern(n, phase)[i] = sin((i+phase)·0.731)·0.9 + 0.2`。
- CE: logits は `0.1·pattern(C, 0)` の target（添字 1）に余裕を足す。`CEWO-weight` の重みは `0.5 + 0.4·sin(i·0.731)`（Mean）、`CEWO-smooth` は `label_smoothing = 0.1`（Sum）。上流は損失に 2 のべき乗を掛けて作る。
- Cosine: `a = pattern(d, 0)`、`b = a + δ·pattern(d, 3)`、margin 0。
- Triplet: `a = pattern(d, 0)`、`a − p = [1, r·(0.5+0.4 sin(0.731k))…]`、`a − n = [−2, r·(0.7+0.2 cos(0.5k))…]`、margin 1000、eps 0。

f64 の参照は閉じた式（判定の `v` は使わない）:

- CE: `∂dx_j/∂x_i = s·A·y_j·(δ_ij − y_i)`（対角の `1 − y_j` は他クラスの和で作る）、`g` への二階 `(A·y_j − B_j)/W`。
- Cosine: `m1 = |a|²+ε`、`m2 = |b|²+ε`、`den = √(m1·m2)`、`c = a·b/den` として `H_aa = −(b aᵀ + a bᵀ)/(den·m1) + 3c·a aᵀ/m1² − c·I/m1`、`H_ab = I/den − b bᵀ/(den·m2) − a g_bᵀ/m1`（`g_b = a/den − c b/m2`）。`dx2` は a と b を入れ替える。`g` への二階は `cf·g_a`。
- Triplet: `‖v‖_p` のヘッセ行列 `(1/‖v‖)·(diag((p−1)q^(p−2)) − (p−1)(s⊙e)(s⊙e)ᵀ)`（`q = |v|/‖v‖_p`、`e = q^(p−1)`、対角は `(p−1)q^(p−2)(1 − q^p)` で `1 − q^p` は他成分の和）を 3 ペア（ap・an・pn）の係数で組み合わせる。

小さな O(1) の入力では、閉じた式を f64 の勾配の中央差分と突き合わせた（`ce_closed_form_matches_f64_central_difference`・`cosine_closed_form_matches_f64_central_difference`・`triplet_closed_form_matches_f64_central_difference`）。手組みの構造が本番と一致することは、受理される入力で公開経路の二階と bit 一致（符号付きゼロは同一視）で確かめた（`ce_hand_built_structure_matches_public_path`・`cosine_hand_built_structure_matches_public_path`・`triplet_hand_built_structure_matches_public_path`）。

回帰テスト `loss_class_followup_candidates_are_req2_within_f64`（通常の単体テスト。モジュール全体で約 0.3 秒、debug）が、上の候補について (1) 現在の拒否の分類（相殺判定の `coeff·m` のみ・`flag` 経路の別）、(2) x と `g` の REQ-2 比 < 0.25 と参照の不確かさ < 5% を固定する。後続が候補を受理に変えたら `verdict` の assert を受理へ更新し、REQ-2 比の assert は残す。`existing_rejection_probes_stay_rejected_and_truly_fail_req2` が、既存の拒否プローブに近い入力（CE の確信度の高い行・Cosine の平行な行）が拒否のままで REQ-2 を外すことを固定する。

### 82.5 GPU・スコープ外・変えていないもの・未測定

- GPU 実機 parity は未実測のまま。CPU の値で代替しない（Phase 10 の #3857・#3859）。
- 未測定（本イシューの範囲で測っていない）: 複数サンプルの行・`ignore_index`・Triplet の eps ≠ 0・Mean の Cosine／Triplet・`an_coeff` が 0.5 の swap の同点・`pair_info` で拒否した Triplet 4 行の REQ-2 比。`flag` 経路で拒否される Cosine の入力は、この軸の範囲では見つからなかった（非 `flag` のみ）。
- スコープ外: MultiMargin・MultiLabelMargin・MultiLabelSoft（#4071 の対象外）、`Lin` の exp 規則（#4092）、`JUDGE_BUDGET`（#4072）。
- 変えていないもの: 判定・本番経路・tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・依存・`docs/spec`・公開 API・既存の拒否プローブ。

### 82.6 後続の追記先

- #4090／#4091（Cosine）、#4093／#4094（CE・CEWO。#4092 に依存）、#4095／#4096（Triplet）が、それぞれの結果を 82.6 以降へ追記する。82.4 の入力を使い、受理に変えたときの余裕を同じ表の形で記録する。

### 82.7 #4090: Cosine の相殺判定の上界を `Lin` で並行計算する（判定は変えない）

親 #4071 の 1 段目。判定への切り替え（受理に変えること）は #4091 で、本イシューは判定を一切変えない。

- 変更範囲（`crates/autodiff/src/create_graph/`）:
  - `lin.rs`: `impl Num for f64` を追加（素の f64 演算。`total` は従来の参照実装と同じ `Iterator::sum::<f64>()`）。
  - `loss_class.rs`: `cosine_cancel_check` が f64 の参照と f32 の再現で 2 回書いていた forward を、総称関数 `cos_fwd<T: Num>`（`CosFwd<T>`）に統一した。`cos_m`・`flag`・`CosSide`・`struct_check`・`fast_ok` は変えていない。
  - `loss_class.rs`（`#[cfg(test)]` のみ）: 二階の逆伝播のモデル `cos_rev<T: Num>` と、`Lin` の上界を seed ごとに並行計算する `cosine_lin_rows`。本番の経路では `Lin` を計算しない（`d` が最大 4096 の行で seed ごとに O(d²) 個の `Lin` を作ると、結果を判定に使わないまま性能が大きく落ちるため）。#4091 が判定へ配線するときに、`cfg` を外し、走査量の上限（`sn_use_lin` 相当）と、行のスカラー（`m1`・`m2`・`den`・`dot`・`cos`）への `Num::settle` を入れる見込み。
- `cos_rev` の写し方（`grad.rs` の eager VJP と `eval/scalar.rs::binary_partials` に合わせた丸めの位置）: `Mul` は `上流·相手の値`（丸め 1 回）、`Div` は係数 `1/b` と `−(a/b)/b` を f32 で作ってから上流を掛ける、`Sqrt` は `0.5/y`、`Sub` の ±1 は厳密。複数回使う値への寄与の合算と `[1,1]→[1,d]` の broadcast の縮約は `Num::total`（順序に依らない上界）。`where`・`reshape`・`narrow`・`contiguous`・`Sum` の VJP は値を変えない。
- テスト（`loss_class_tests.rs`）:
  - `cosine_fwd_generic_matches_previous_formulas`: 総称化の前の式を逐語でコピーした参照と、`cos_fwd::<f64>`／`cos_fwd::<f32>` の全中間値が bit 一致する（NaN・0・微小値・巨大値の行を含む）。判定を変えていないことの主な錠。
  - `lin_bound_covers_f32_deviation_for_cosine_sweep`: 乱数の掃引（`d ∈ {1,2,3,8,16,32}`・振幅 `{1e-3,1,1e3}`・`δ ∈ {0,1e-6,1e-4,1e-2,1}`・`y = ±1`・上流 `2^{0,13,20}`）で、手組みの構造の f32 の二階（実際の eager 逆伝播）と `cos_rev::<f32>` の双方について `|実測 − Lin.v| ≤ Lin.bound()·(1 + 16·N·u)` を確かめる。非有限の要素は除く。
  - `cosine_f32_model_stays_close_to_hand_built_structure`: `cos_rev::<f32>` が手組みの構造と REQ-2 比 1 未満で一致する（縮約の順序の違いで bit 一致しない要素は許す。soundness は上のテストが正）。
- 実測（上の掃引。debug ビルド）: 検査した要素 343,440、実測の誤差が非 0 の要素 342,710、`dev > 0.1·bound` の要素 4,246、最大の `dev/bound` は 0.445。上界は実測を覆い、かつ空振り（上界が常に桁違いに大きい）ではない。
- 未測定: `d ≥ 512` の候補（`cosine_followup_candidates()`）での `Lin` の上界と走査量は測っていない。#4091 が測る。GPU 実機 parity は未実測のまま（CPU の値で代替しない）。
- 変えていないもの: 判定・閾値・本番経路の戻り値とエラー文面・tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・依存・`docs/spec`・公開 API・既存の拒否プローブ。

### 82.8 #4091: Cosine の判定を `Lin` の上界へ切り替える

親 #4071 の 2 段目。承認は #4071 の起票の範囲に限り、上乗せしない。実際に得ていない承認は主張しない。

**結論（先に）**: 判定は `Lin` の上界で救う形に配線した。ただし #4089 が選んだ 3 候補（§82.4）は、`Lin` の契約（和の誤差を実カーネルの順序に依らない最悪値 `γ_{n−1}·Σ|vᵢ|` で追う）のままでは受理に変えられない。受理に変わった行は、本イシューの掃引で `d = 128`・上流 `2^20` の 2 行（旧判定は `coeff·m` のみで拒否していた行）である。AC1（3 候補の受理）は未達で、理由と後続候補を下に実測で書く。

#### 実装（`crates/autodiff/src/create_graph/loss_class.rs`）

- **either 受理**: 要素ごとに従来の見積り（`judge::struct_check`）を先に評価し、拒否した要素だけ `Lin` の判定（`entry_check_lin`）を評価する（`cos_elem`）。どちらの見積りも f32 構造の誤差の上界として独立に健全なので、片方が閾値内なら REQ-2 は成り立つ。従来の受理を拒否へ変えることは構造的に起きない（実測でも 0 件）。拒否するときのエラー文面は従来と同じで、計測フックには最終的に拒否した要素だけを積む。`fast_ok` の速い経路・`flag` の行・`CosSide`・`cos_m` は変えていない。
- **`Lin` の状態 `CosLinState`**: 従来の見積りが最初に拒否した要素で forward を 1 回だけ作る（速い経路や受理される行では `Lin` を一切作らない）。seed のスカラー cotangent は `(side, j)` が変わるたびに作り直し、要素ごとの値は作ってすぐ `lin_truncate` で戻す（`cos_rev_seed`・`cos_rev_own`・`cos_rev_other` に分割。全要素版 `cos_rev` は test 限定の合成として残す）。判定時の事象数は forward ＋ seed のスカラー ＋ 要素 1 つ分で、約 `5d + 50`。`Drop` で thread-local の領域を解放する。
- **`Num::settle`**: `cos_fwd` の行全体の縮約 `Σa'²`・`Σb'²`・`Σa'b'` の直後に `settle(&[])`（anchors なし）を掛ける。`f64`・`f32` では恒等で、`cosine_fwd_generic_matches_previous_formulas`（bit 一致の錠）は無変更で通る。束ね方の選択は実測で確かめた: `settle` を外しても（係数列が O(d) に伸びて判定が `d = 512` で 約 22 秒・`d = 1024` で 約 170 秒になる）、全要素の余裕は `d = 512`・`d = 2048` とも小数第 2 位まで同じで、相関を失う影響は無い。
- **Mean の `s_b` の写し**: 子テープの `loss_scale_bcast` に合わせ、Mean は f32 の `g / n`、`g` への二階は `Div` の VJP の係数 `1/n` を f32 で作ってから掛ける。soundness の掃引に Mean（分母 3・7）を足した（§82.5 で Cosine の Mean は未測定だった）。
- **適用条件 `cos_use_lin(n, d)`**（テンソル単位）: `16·cos_lin_events_max(d)·u < 0.01`（`entry_check_lin` の余裕係数の上限）かつ `n·cos_lin_cost(d) ≤ LIN_BUDGET`。満たさないテンソルは従来の見積りだけで判定する（受理集合は従来と同じ）。`cos_lin_events_max(d) = 5d + 80`、`cos_lin_cost(d) = 1000·d²`。`LIN_BUDGET`（`2^26`）の値は変えていない。

#### 実測（CPU・x86_64 Linux・rustc 1.98.1・`--release`・seed を先頭 4・末尾 4・中央から 9 本取り全 seed に換算。入力は `a = pattern(d, 0)`・`b = a + 1e-2·pattern(d, 3)`・上流 1。1 `Rf` 反復 = 3.45 ns〈§80.5〉で換算）

| d | forward の事象数 | 判定時の最大事象数 | `16·N·u` | 1 行の判定時間（全要素を `Lin` で見たとき） | 反復相当 | ÷ d² |
|---|---|---|---|---|---|---|
| 64 | 334 | 369 | 0.0004 | 0.005 秒 | 1.45e6 | 355 |
| 256 | 1294 | 1329 | 0.0013 | 0.086 秒 | 2.48e7 | 379 |
| 512 | 2574 | 2609 | 0.0025 | 0.383 秒 | 1.11e8 | 423 |
| 1024 | 5134 | 5169 | 0.0049 | 1.856 秒 | 5.38e8 | 513 |
| 1536 | 7694 | 7729 | 0.0074 | 4.948 秒 | 1.43e9 | 608 |
| 2048 | 10254 | 10289 | 0.0098 | 10.17 秒 | 2.95e9 | 703 |
| 4096 | 20494 | 20529 | 0.0196（上限 0.01 超） | 約 62 秒 | 1.8e10 | 1074 |

- `cos_lin_cost = 1000·d²` は測った全点（d ≤ 2048）を覆い、見積り／実測は 1.4 倍以上。`LIN_BUDGET = 2^26` に当たるのは `n = 1` で `d = 259`。**測った d = 512 の 1.11e8 は上限を超えるため、本番では `d ≤ 259`（n = 1）のテンソルだけが `Lin` を使う**。
- 余裕係数の条件（`16·N·u < 0.01`）は `d ≥ 2082` で効く。`d = 4096` は N ≈ 20529 で 0.0196 となり、`Lin` の契約（余裕係数の規則）を変えない限り全要素が拒否される。

#### 拒否範囲の変化

| 候補（§82.4） | 旧の余裕 | `Lin` で全要素を見たときの拒否要素・最大の `err/閾値` | 本番の判定 |
|---|---|---|---|
| `d=512`・`δ=1e-2`・`y=+1`・`2^20` | 1.32 | 31／18450 要素（標本）が拒否・最大 4.17 | 拒否のまま（走査量の上限で `Lin` を使わない。使っても拒否） |
| `d=2048`・`δ=0`・`y=−1`・`2^13` | 2.11 | 1066／73746 要素が拒否・最大 1.18 | 拒否のまま（走査量の上限で `Lin` を使わない。使っても拒否） |
| `d=4096`・`δ=1e-4`・`y=+1`・`2^13` | 1.95 | 全要素が拒否（余裕係数の上限超）・最大 1.50 | 拒否のまま（同上） |

- 理由: 3 候補の実際の f32 の二階は REQ-2 の閾値の 1/160〜1/600 で一致している（REQ-2 比 1.2e-5〜6.1e-3）が、`Lin` の和の誤差は実カーネルの順序に依らない最悪値で、平行に近い行（`cos ≈ 1`）では `inner = bp/den − cos·ap/m` の差し引きで `1/δ` 倍に増幅される。`d = 512` では `Σa'²`・`Σa'b'` の `γ_{511}Σ|v|`（相対 約 3e-5）が `δ = 1e-2` で増幅され、一部の要素（値が 0.01〜0.06 で相対許容 5e-4 が絶対 1e-5 に近い要素）で上界が閾値を超える。これは `Lin` の契約の帰結であり、本イシューで契約は変えない。
- 168 行（§82.2 の `cos_cases()`）に `d ∈ {128, 256}` の 48 行を足した 216 行で、旧判定／新判定の公開経路を比べた（`cosine_lin_switch_rejection_delta_measurement`）: 旧拒否 76 行 → 新拒否 74 行。**「旧受理 → 新拒否」は 0 件**。「旧拒否 → 新受理」は 2 行（`d=128`・`δ=1e-2`・`y=±1`・`2^20`。旧判定は `coeff·m` のみで拒否）で、REQ-2 比は x が 4.6e-3、`g` が 9.0e-4（参照の不確かさ 2.1e-11）。§82.2 の 168 行そのものの受理・拒否は変わらない（`d ≥ 512` は走査量の上限で `Lin` を使わず、`d ≤ 64` は旧判定で受理済み）。

#### テスト・変異確認

- `loss_class_followup_candidates_are_req2_within_f64`: Cosine の 3 候補は拒否のまま（`coeff·m` のみ・REQ-2 比 < 0.25）。受理に変えられない理由を `cosine_followup_candidates_exceed_lin_bound`（`#[ignore]`・`--release`）が固定する。
- `cosine_lin_accepts_rows_rejected_by_coeff_bound_and_matches_f64`: 旧判定が `coeff·m` で拒否する `d=128`・`2^20` の行が受理に変わり、REQ-2 比 < 1・参照の不確かさ < 5% であること。
- `lin_bound_covers_f32_deviation_for_cosine_sweep`（Mean の分母 3・7 を追加）・`lin_bound_covers_f32_deviation_for_cosine_underflow_rows`（微小成分が非正規数・0 へ落ちる `flag` の行）: `|実測 − Lin.v| ≤ Lin.bound()·(1 + 16·N·u)`。
- `cos_lin_events_stay_within_bound`（事象数 ≤ `cos_lin_events_max`）・`cos_use_lin_boundaries`（走査量の上限・テンソル単位の選択・余裕係数の条件）。
- 既存の拒否プローブ（統合テスト `create_graph_loss_class.rs` の 27 件、`cosine_epsilon_absorption_second_order_is_rejected_or_exact` を含む）と `existing_rejection_probes_stay_rejected_and_truly_fail_req2` は無変更で通る。
- 変異確認（手動・コミットなし）: `Lin::bound` を常に 0 にすると、(i) soundness の 2 テスト（`lin_bound_covers_f32_deviation_for_cosine_sweep`・`..._underflow_rows`）が失敗し、(ii) Codex P1 の統合テスト `cosine_epsilon_absorption_second_order_is_rejected_or_exact`（`x1=x2=[1]`・scale 掃引）が失敗した（上界の項を落とすと拒否すべき scale で受理に変わる）。元に戻して全テストが通ることを確かめた。

#### 後続候補（Issue は未起票。起票は所有者承認後）

- 候補 3 件を受理に変えるには、和の誤差の上界を現行の最悪値から精密化する `Lin` の契約の変更が要る（例: 実カーネルの縮約順序〈pairwise など〉を仮定した `total` の上界、`16·N·u` の余裕係数を値ごとの依存事象数で数える精密化）。契約の変更は所有者承認の対象。
- 走査量の見積り（`1000·d²`）を下げる最適化（要素ごとの `Lin` の演算の削減）で `LIN_BUDGET` 内に収まる `d` を広げる案。ただし上記の理由で候補は受理にならない。

#### 変えていないもの

tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET` の値・`entry_check_lin` と `Lin` の意味論・`rounding_coeff`・CE／CEWO／Triplet の判定（#4093〜#4096 の担当）・依存・`docs/spec`・公開 API・既存の拒否プローブ。GPU 実機 parity は未実測のまま（CPU の値で代替しない）。

### 82.9 #4092: `Lin` に `exp` の誤差規則を足す

#### 82.9.0 位置づけ

- 親 #4071。損失のクラス軸系（CE・CEWO。`loss_class.rs::cewo_cancel_check`）の softmax は f32 の `exp(x − max)` を使う（`eval.rs::softmax_along`）。後続の #4093・#4094 が CE・CEWO の判定を `Lin` へ移すために、libm の `f32::exp` の誤差の上界を `Lin` で表す規則（`Num::exp_bounded`）を足した。#4084（§81.10）の `powf_bounded` と同じ形である。
- 仮定は所有者決定 #4083（2026-11-07）をそのまま使い、上乗せしない。CPU の `f32::exp` は結果が正規化数の範囲で 2 ulp 以内（`LIBM_F32_MAX_ULP`。設計値であって実測値ではない）、非正規化数の結果には絶対誤差の項を足す。GPU・aarch64 Linux・macOS は未実測。
- **本番は未配線**で、既存の判定は 1 件も変わらない（`loss_class.rs`・`judge.rs`・`eval.rs`・統合テストは無変更）。
- 変えていないもの: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・依存（`Cargo.toml`／`Cargo.lock`）・公開 API・`docs/spec`。

#### 82.9.1 規則と根拠

記号: `x = self.v`、`b = self.bound()`（x の誤差の**絶対**上界。`d/dx exp = exp` なので powf の相対誤差ではなく絶対誤差で扱う）、`y = exp(x)`（f64）、`u = 2^-24`。

- **拒否**（上界 NaN の値。NaN の taint は保つ）: x が非有限（`-inf` は f32 で厳密に 0 だが、安全側で拒否する）・`b > LIN_EXP_DELTA_MAX`（NaN も拒否側へ倒す否定形）・`top = |y|·(1+2b)·(1+4u)` が `f32::MAX` 以上・`μ` が非有限。
- **受理**: x の既存事象への係数は `y`（共有した丸めの打ち消しを保つため余裕は掛けない。`exp(a)/exp(a)` の上界は `≤ 2u` に収まる）。新しい独立事象を 1 つ足す: `μ = LIBM_F32_MAX_ULP·2u·|y|·(1+2b) + LIBM_F32_MAX_ULP·2^-149 + |y|·b²`。
- **根拠**: `x̂ = x + δ`（`|δ| ≤ b`）なら `exp(x̂) = y·e^δ`。`|δ| ≤ 1` で `|e^δ − 1| ≤ 2|δ|`・`|e^δ − 1 − δ| ≤ δ²`（`(e^z − 1 − z)/z²` は単調増加で z=1 のとき 0.718）。一次の項 `y·δ` は係数 `y`、二次の剰余は `y·b²` で覆う。libm の誤差は f32 の入力 `x̂` に対する厳密値 `exp(x̂)` からのずれで `≤ 2 ulp`。正規化数では `1 ulp ≤ 2u·|w|`、`|w| ≤ y(1+2b)`。非正規化数は `2·2^-149` で覆う。参照の `f64::exp` の誤差（約 `2^-52·y`）は `entry_check_lin` の余裕 `(1+16Nu)` に収まる。
- **`LIN_EXP_DELTA_MAX = 1/2`** は #4083 に記載のない本イシューの設計値で、**拒否する側にだけ働く**（受理を増やす方向には使わない）。1 ではなく 1/2 にしたのは、真の δ が一次の上界 b を余裕 `(1+16Nu)` の分だけ超えうるためで、`δ²` の剰余の不等式は `|δ| ≤ 1/2` なら約 0.82 倍の余裕がある。`LIN_POWF_Z_MAX = 2^-10` は意味が違う（指数の増幅 Z）ので流用しない。2026-11-07 に所有者が追認した（記録: https://github.com/Fandhe-AI/fandhe-ai/issues/4083#issuecomment-6710229848）。拒否する側にだけ働き、`δ²` の剰余の不等式が成り立つための条件である。
- 他の型: `f32`・`f64`・テスト用 `F32Rev` は `exp()`、`LinRef` は上界なし、norm の `Rf` は安全側で上界なし（`m = inf`で `no_inf` が偽になり判定が必ず拒否する。norm は `exp` を使わない）、`Dm` は依存を保つ。VJP の係数は出力 `y` そのものなので勾配用の新メソッドは足していない。

#### 82.9.2 一次資料の確認結果

- glibc 2.42 の配布 tarball（`ftp.gnu.org/gnu/glibc`）の `sysdeps/ieee754/flt-32/e_expf.c` の冒頭コメントは次のとおり（逐語）: 「ULP error: 0.502 (nearest rounding.)」「Wrong count: 170635 (all nearest rounding wrong results with fma.)」「Non-nearest ULP error: 1 (rounded ULP error)」。2 ulp の仮定は、この記載に対して十分に安全側である。
- `libm-test-ulps` の `exp` の行は**未確認**（取得した tarball の該当パスで見つけられなかった）。実測の環境の glibc は 2.43 で、確認した 2.42 とは版が異なる（`e_expf.c` の記載が 2.43 でも同じかは未確認）。

#### 82.9.3 計測

- 実行環境: x86_64 Linux（glibc 2.43）・rustc 1.98.1・`--release`・CPU は FMA を持つ（x86_64 の glibc は CPU に応じて FMA 版／非 FMA 版の `expf` を選ぶ。この環境は FMA 版側と考えられるが、どちらの実装が選ばれたかは直接確認していない）。ホスト名・パスは記録しない。
- 総当たり（`exp_ulp_measurement`。`cargo test -p fandhe-ai-autodiff --release --lib exp_ulp_measurement -- --ignored --nocapture`。約 10 秒）: f32 の全 2^32 入力。NaN のビット列 16,777,214 件は結果が NaN であることを確認、`±0 → 1`・`+inf → inf`・`-inf → 0` は厳密に一致。残りの有限 4,278,190,078 件で**最大 0.5016 ulp**（入力 x = -0.0070555876）。参照は `f64::exp`（これも libm 依存で厳密値ではない。f32 の ulp の約 2^-29 の誤差）。
- 層ごと（件数・最大 ulp・その入力）:

| 層 | 件数 | 最大 ulp | 入力 x |
|---|---|---|---|
| 全域（有限・非零） | 4,278,190,078 | 0.5016 | -0.0070555876 |
| 非正規化数の結果（x ∈ [-103.98, -87.33]） | 2,182,350 | 0.5006 | -87.369 |
| オーバーフロー近傍（x ≥ 88） | 1,020,264,448 | 0.5013 | 88.542564 |
| 0 の近く（\|x\| < 2^-10） | 1,962,934,270 | 0.5001 | -0.00096471934 |
| softmax 実用域（[-30, 0]） | 124,780,545 | 0.5016 | -0.0070555876 |
| 正の中域（[0, 87)） | 137,232,384 | 0.5016 | 63.069492 |

  overflow（結果が inf）は 25,165,824 件で、すべて x ≥ 88 の層に含まれる。0 への underflow（x < -103.98）は「全域」にだけ含まれる（上表のどの層にも属さない入力は全域のみ）。2 ulp の仮定（実測の約 4 倍の余裕）を超えた入力はなかった。
- 乱数掃引（`lin_exp_ulp_within_assumption`・各層 2^17 件）は証明ではない。総当たりは「この環境の libm に限った」全数確認である。

#### 82.9.4 未実測

- GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS の `exp` の ulp は**未実測**で、Linux x86_64 の値で代替しない。macOS の libm の精度は仮定のまま。`exp_ulp_measurement` は cfg で絞っていないので、各環境で `--ignored` 実行すれば計測できる。
- この判定は GPU の値を保証しない。

#### 82.9.5 テスト・変異確認

- テスト（`lin_libm_tests.rs`）: 総当たり計測（`#[ignore]`）・乱数掃引・soundness（`lin_exp_bound_covers_f32_deviation_strata`。6 層 × 2^17 件、偶数件は厳密な入力・奇数件は丸めを伴う入力 `x + d`。受理は 123,343〜131,072 件/層〔全域 130,889〕、**最大比 `dev/bound` = 0.933**、下限 `EXP_RATIO_FLOOR = 0.3`）・合成プログラム（`lin_exp_bound_covers_composed_programs`。softmax の行・CEWO の曲率の形・`exp(a·b)·z`〈受理 9000/9000〉と、相殺で b を上限近くへ広げた入力〈受理 891/1000〉）・決定的なテスト（定義域外の拒否・NaN の taint・`x = 0`・非正規化数の絶対項・`b > LIN_EXP_DELTA_MAX` の拒否と内側の受理・オーバーフロー近傍の拒否・`exp(a)/exp(a)` の打ち消し）。x86_64 Linux glibc 以外では乱数掃引系は既定で `ignore`。
- 変異確認（手動・コミットなし）:

| 変異 | 失敗したテスト |
|---|---|
| 上界を 0（`μ = 0` かつ係数 0） | soundness・合成プログラム・非正規化数・`x = 0`（受入基準 4） |
| 係数 `y` を 0 | soundness・合成プログラム |
| `LIBM_F32_MAX_ULP = 0` | exp の掃引・soundness・合成プログラム（powf の同名テストも失敗） |
| 非正規化数の絶対項を消す | 非正規化数・soundness・合成プログラム |
| `b²` の項を消す | **失敗なし**（二次の剰余は数式上の余裕で、掃引では実測の偏差に現れない。#4084 と同じく数式上の余裕として残す） |

- 既存の create_graph のテスト・`create_graph_loss_class.rs` の拒否プローブ・`lin_matches_reference_for_random_op_programs`・powf のテストは無変更で通る（`cargo test -p fandhe-ai-autodiff` 全通過）。

#### 82.9.6 後続・申し送り（#4093・#4094）

- 配線した時点で `Num::exp_bounded` の `expect(dead_code)` が `unfulfilled_lint_expectations` になるので外す。
- マスク付きロジットなどで `-inf` 入力が要るかは配線側の判断（本規則は `-inf` を拒否する）。
- `lin_group_cost`・`LIN_BUDGET`、事象数 N の増加による `1+16Nu` の余裕（`16Nu ≥ 0.01` の拒否）を、クラス数の大きい softmax で確認する。

### 82.10 #4093: CE・CEWO の相殺判定の上界を `Lin` で並行計算する（判定は変えない）

#### 82.10.0 位置づけ

- 親 #4071 の CE・CEWO 系の 1 段目。`cewo_cancel_check` の 3 つの値（Softmax の対角の曲率・非対角の曲率・`g` への二階 `A·y − B`）を `Lin` で評価できるようにするだけで、**判定には使わない**。判定の切り替えは #4094（Cosine の #4090 と同じ立ち位置）。承認は #4071 の起票の範囲に限り、上乗せしない。

#### 82.10.1 変更範囲

- `loss_class.rs`: forward を総称関数 `cewo_fwd<T: Num>`（`CewoFwd<T> { e, total, y }`）へまとめ、`cewo_cancel_check` の f64 参照と f32 再現を同じ関数で組む（従来は同じ式を 2 回書いていた）。`rest` 以降の分岐・`struct_check`／`cancel_check` の引数・エラー文面は一字一句変えていない。
- `lin.rs`: `Num::exp_bounded` が本番の f64／f32 から呼ばれるようになったため `expect(dead_code)` を外した（§82.9.6 の申し送りの履行）。規則の中身は不変。`powf_bounded`・`pow_grad_bounded` の `expect` は #4088／#4095 の担当なので残す。
- test 限定: `cewo_rev`（二階の写し）・`cewo_model_rows_f32`・`cewo_lin_rows`。

#### 82.10.2 写し方

- `total` には `settle` を掛けない。`y_j = e_j/total` で分子と分母が同じ `e_j` の事象を共有し、確信度の高い行の打ち消し `1 − y_j` を保つため。`y` は `settle` で事象 1 つへ束ね、二階の各要素の演算が O(C) に伸びるのを抑える。
- Softmax の VJP は実際のカーネルが差と積を f64 で計算して 1 回だけ f32 へ落とす混合精度だが、f32 の丸め事象として写す（健全な過大評価。二重丸めの余分は相対 2^-29 以下で `entry_check_lin` の余裕 `1 + 16Nu` に収まる）。`Num` の trait は変えていない。
- Mean の `s_b` は `g / T::k(W)`（f32 の `W` の丸めが `rho` の出どころ）、`g` への Div の VJP は `1/W` を f32 で先に作る。既定 CE は `A = 1`・`B = onehot`・`W = n` で同じ写しを共有する（実際の構造に `·A` は無いが A = 1 で値は同じ。余分な事象は過大評価で健全）。

#### 82.10.3 テスト

- `cewo_fwd_generic_matches_previous_formulas`: 従来の式の逐語コピーと f64／f32 の全中間値が bit 一致（C=1、全要素等しい、余裕 0〜120 の underflow、±inf・NaN を含む行）。判定不変の主な錠。
- `lin_bound_covers_f32_deviation_for_ce_sweep`: 既定 CE と CEWO の Sum／Mean（W = 1, 3, 7, 0.37）、C ∈ {2, 3, 10, 33, 64}、振幅 {1e-3, 1, 30}、余裕 {0, 5, 10, 20, 40}、上流 `2^{0,13,20}` で、手組みの構造（実際の eager 逆伝播）と `cewo_rev::<f32>` の双方が `|実測 − v| ≤ bound·(1 + 16Nu)`。実測（debug）: checked=332640・nonzero=332310・tight(dev > 0.1·bound)=104160・最大 dev/bound=0.9966。
- `lin_bound_covers_f32_deviation_for_ce_underflow_rows`（余裕 80〜120）、`ce_f32_model_stays_close_to_hand_built_structure`（REQ-2 比 1 未満）。
- 既存のテスト（`loss_class_followup_candidates_are_req2_within_f64`・`existing_rejection_probes_stay_rejected_and_truly_fail_req2`・`ce_hand_built_structure_matches_public_path`・統合テスト `create_graph_loss_class.rs` の拒否プローブ）は無変更で通る（`cargo test -p fandhe-ai-autodiff` 全通過）。
- 変異確認: `Lin::bound` を 0 にすると soundness 2 テストが失敗（dev=5.9e-10 > bound=0）。`total` に `settle` を掛けても健全のまま通る（上界が広がる側にしか動かないため。相関を失う影響は下の計測で見る対象）。変異は戻した。

#### 82.10.4 計測（`--release`、Linux x86_64・glibc 2.43・rustc 1.98.1。`ce_lin_candidates_measurement`）

| 入力 | N | 16Nu | 最大 bound | 1 seed の時間 |
|---|---|---|---|---|
| CE C=33 | 171 | 0.0002 | 2.0e-6 | 3.3e-6 s |
| CE C=100 | 506 | 0.0005 | 6.0e-6 | 4.8e-5 s |
| CEWO-weight C=100 | 506 | 0.0005 | 4.6e-6 | 2.0e-5 s |
| CEWO-smooth C=1000 | 5007 | 0.0048 | 5.7e-5 | 1.9e-3 s |
| CE C=2100 | 10506 | 0.0100 | 1.2e-4 | 8.3e-3 s |

上界はすべて有限。受理に変えてよいかは #4094 で判断する（本イシューでは判定を変えない）。

#### 82.10.5 #4094 への申し送り

- `total` はすべての `e` の事象を持つハブ値で、`y` を作る `over` は 1 要素 O(C)、forward 全体で O(C²)。`16Nu ≥ 0.01` になる C は 2100 付近。`LIN_BUDGET` との関係を #4094 で確認する。
- `Lin::total` の和の誤差 `γ_{C−1}·Σ|e|` が確信度の高い行で支配的になりうる（Cosine の §82.8 と同型の契約による制約）。
- `exp_bounded` は `|x − max| > 2^23` と `-inf` のロジットで上界を持たない（安全側の拒否）。掃引では非有限の上界の要素を除外した。既定 CE は `reject_inf` を通らないので、配線時に扱いを決める。

#### 82.10.6 未実測・変えていないもの

- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。Linux x86_64 の値で代替しない。
- 不変: tolerance 定数・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・`LIBM_F32_MAX_ULP`・`LIN_EXP_DELTA_MAX`・`entry_check_lin`・`rounding_coeff`・判定・エラー文面・依存・公開 API・`docs/spec`・既存の拒否プローブ。

### 82.11 #4094: CE・CEWO の判定を `Lin` の上界へ切り替える

#4094・#4096 は受け入れ条件 1 が一部未達のまま `Closes` でクローズされた。所有者判断で再オープンせず、残件は `Lin::total` の精密化 #4132（owner:human）で追跡する（テストの穴は #4133、本記録の訂正は #4134）。#4132 は 2026-11-08 に契約維持で決定し閉じた（§82.15.6）。

親 #4071 の CE・CEWO 系の 2 段目。承認は #4071 の起票の範囲に限り、上乗せしない。実際に得ていない承認は主張しない。

**結論（先に）**: 判定は、従来の見積りが拒否した要素だけ `Lin` の上界で救う形に配線した（Cosine の §82.8 と同型の either 受理）。#4089 が選んだ 4 候補（§82.4）のうち、**C=100 の 2 件（既定 CE・CEWO-weight）は受理に変わった**。C=1000（CEWO-smooth）と C=2100（既定 CE）は、`Lin` の契約（和の誤差を実カーネルの順序に依らない最悪値 `γ_{n−1}·Σ|vᵢ|` で追う）のままでは受理に変えられない。AC1（4 候補の受理）は一部未達で、理由を下に実測で書く。判定を緩めて通すことはしていない。

#### 82.11.1 実装（`crates/autodiff/src/create_graph/loss_class.rs`）

- **二階の写しの分割**: #4093 の test 限定 `cewo_rev` を、seed のスカラー部 `cewo_seed`（`CewoSeed { c, term, g }`）と要素部 `cewo_x` に分けて本番から呼べる形にした。演算の順序は #4093 と同じで、`cewo_rev`・`cewo_model_rows_f32`・`cewo_lin_rows` は test 限定の合成として残る（#4093 の soundness 掃引・bit 一致の錠は無変更で通る）。
- **either 受理**: 要素ごとに従来の見積り（`judge::struct_check`）を先に評価し、拒否した要素だけ `Lin` の判定（`entry_check_lin`）を評価する（Cosine の `cos_elem` を `lin_elem` と改名して共用）。どちらも独立に健全な上界なので、片方が閾値内なら REQ-2 は成り立つ。拒否するときのエラー文面は従来と同じで、計測フックには最終的に拒否した要素だけを積む。対象は (a) Softmax の対角の曲率、(b) `g` への二階、(c) `flag` 行の非対角の要素ごとの判定、(d) 非 `flag` 行の非対角。
- **`CeLinState`**: 従来の見積りが行で最初に拒否した要素で forward を 1 回だけ作る（速い経路や受理される行では `Lin` を一切作らない）。seed のスカラーは `j` が変わるたびに作り直し、要素ごとの値は作ってすぐ `lin_truncate` で戻す（`entry_check_lin` は判定時点の全体の事象数を余裕係数に使うため、要素ごとの truncate は必須）。`Drop` で thread-local の領域を解放する。入力は符号つきの実際の `g` と、Mean の分母 `W`（f32 へ丸める前の f64。構造は `g / W` を f32 で作るので `rho` のずれも自然に含まれる）。
- **非対角（上位 2 クラスの近似）の扱い**: 近似を消すのではなく、**速い経路として残す**。上位 2 クラスの積が従来の見積りで通れば全非対角が通る（単項の積は大きさに対して単調）ので、そのまま受理（従来の受理は変わらない）。通らないときだけ、`Lin` を使えるテンソル（`CeLinCtx::off`）で全非対角 `(i, j)` を要素ごとに「従来の見積り → `Lin`」の順で評価し直し、1 要素でも両方で拒否なら従来の上位 2 クラスのエラーを返す。受理は全要素を確かめた場合に限るので、旧受理 → 新拒否は構造的に 0 件。
- **適用条件 `ce_lin_ctx(g, w, n_rows, c)`**（テンソル単位）: `16·ce_lin_events_max(c)·u < 0.01`（`entry_check_lin` の余裕係数の上限）かつ `n_rows·ce_lin_cost_diag(c) ≤ LIN_BUDGET` のとき `Some`（対角・`g` の救済）。さらに `n_rows·(ce_lin_cost_diag + ce_lin_cost_off) ≤ LIN_BUDGET` のときだけ `off = true`（非対角の全要素の救済）。`n_rows` は判定する有効な行（ignore と範囲外を除く）の数。`ce_lin_events_max(c) = 4c + 40`、`ce_lin_cost_diag(c) = 6c² + 200c`、`ce_lin_cost_off(c) = 24c²`。`LIN_BUDGET`（`2^26`）・`JUDGE_BUDGET` の値は変えていない。
- **予算超過の扱い**: 「`judge_budget` で守る」は、走査量の上限を超えたら **`Lin` を使わない**形で満たした（従来の判定の結果がそのまま残り、O(C²) の救済を走らせない）。`judge::judge_budget` で新たに `Err` を返す形は採らない: 従来受理していた入力（大きな C の `flag` 行など）を拒否に変え、受理 → 拒否の反転と既存プローブの文面の変化を生みうるため。
- **非有限・巨大差のロジット**: 既定 CE は `reject_inf` を通らない。`-inf` と `|x − max| > 2^23` のロジットでは `Num::exp_bounded` が上界なし（NaN 係数）になり `entry_check_lin` が拒否する。救済は常に偽になり、従来の判定が残る（新しい拒否も受理も生まない。`ce_lin_non_finite_and_huge_gap_logits_keep_previous_verdict`）。NaN の行は従来どおり早期 return。#4093 §82.10.5 の申し送りを閉じる。

#### 82.11.2 実測（CPU・x86_64 Linux・glibc 2.43・rustc 1.98.1・`--release`。1 `Rf` 反復 = 3.45 ns〈§80.5〉で換算。`ce_lin_cost_profile`）

値は 5 回の実行にわたる範囲（±10〜30% の揺れ）。seed を 16 本取り、対角と `g`（seed ごとに 1 要素）と非対角（seed ごとに C−1 要素）の時間を別々に測って全 seed に換算した。事象数と時間は 3 種別（既定 CE・CEWO-weight・CEWO-smooth）でほぼ同じ。

| C | forward の事象数 | 判定時の最大事象数 | `16·N·u` | forward（反復相当） | 対角・`g`（全 seed） | 非対角（全 seed） |
|---|---|---|---|---|---|---|
| 33 | 133 | 139〜142 | 0.0001 | 約 3.5e3〜5.1e3 | 約 1.2e3〜2.0e3 | 約 0.8e4〜1.9e4 |
| 100 | 401 | 407〜410 | 0.0004 | 約 2.4e4〜3.0e4 | 約 3.7e3〜5.5e3 | 約 1.0e5〜1.1e5 |
| 256 | 1025 | 1031〜1034 | 0.0010 | 約 1.4e5〜1.7e5 | 約 1.0e4〜1.3e4 | 約 6.6e5〜7.1e5 |
| 1000 | 4001 | 4007〜4010 | 0.0038 | 約 4.6e6〜5.2e6 | 約 1.0e5〜2.1e5 | 約 1.05e7〜1.2e7 |
| 2100 | 8401 | 8407〜8410 | 0.0080 | 約 1.9e7〜2.0e7 | 約 3.0e5〜3.5e5 | 約 5.0e7〜5.3e7 |

- 事象数は forward が `4C + 1`、判定時の最大が `4C + 10`（定数分の最大 10）。`16·N·u < 0.01` は `C ≤ 2611` で成り立つ。`ce_lin_events_max = 4C + 40` は測った全点を覆う。
- 見積り／実測は、対角・`g`（forward 込み）が 1.29〜2.92 倍、非対角が 1.61〜2.39 倍（C = 2〜2100 の 3 種別全点）。forward は `C²` に比例（約 `4.3C²`）、対角・`g` は約 `140C`、非対角は約 `11.5C²`。
- 本番で `off = true` になるのは `n_rows = 1` で C ≤ 約 1490。ただし非対角の救済走査に入るのは上位 2 クラスの積が拒否されるとき、すなわち `coeff` が相対の半分（5e-4）を超える C ≥ 2096 に限る。その C では `off` の走査量が上限を超えるため、**非対角の全要素走査は現行の `LIN_BUDGET` では本番に到達しない**（分岐は `ce_lin_off_diagonal_scan_is_either_accept_when_forced` が判定関数を直接呼んで固定する。`LIN_BUDGET` を上げる、または要素あたりの `Lin` の演算を減らす最適化をすれば到達する）。
- 公開経路の判定時間（`ce_lin_public_judge_time`）: `n=1, C=2000`（受理）0.063 秒、`n=1, C=2100`（拒否）0.069 秒、`n=150, C=256` 0.003 秒、`n=1500, C=33` 0.004 秒。§83.1 の水準（0.5 秒未満）に収まる。

#### 82.11.3 拒否範囲の変化

| 候補（§82.4） | 旧の余裕 | `Lin` の最大 `err/閾値` | 本番の判定 |
|---|---|---|---|
| 既定 CE・C=100・余裕 10・上流 `2^0` | 4.86 | 0.625 | **受理に変更**（REQ-2 比 x 2.5e-2・g 2.5e-2） |
| CEWO-weight・C=100・余裕 10・`2^0` | 4.86 | 0.627 | **受理に変更**（REQ-2 比 x 2.5e-2・g 2.6e-2） |
| CEWO-smooth・C=1000・余裕 10・`2^0` | 22.8 | 2.72（標本 9 seed の 9009 要素のうち 2 要素が拒否） | 拒否のまま（`coeff·m` のみ） |
| 既定 CE・C=2100・余裕 10・`2^0` | 23.3 | 2.86（標本 9 seed の `g`・対角 18 要素のうち 2 要素が拒否） | 拒否のまま（`coeff·m` のみ） |

- 理由（拒否のまま 2 件）: 実際の f32 の二階は REQ-2 の閾値の 1/4 以内で一致している（`loss_class_followup_candidates_are_req2_within_f64`）。拒否される要素は確信度の高い対角（`y_j ≈ 1`）で、`Lin::total` の和の誤差 `γ_{C−1}·Σ|e|`（C=1000 で相対 約 6e-5、C=2100 で 約 1.3e-4）が `1 − y_j` の打ち消しにそのまま乗る。これは実カーネルの和の順序に依らない最悪値という `Lin` の契約の帰結で、本イシューで契約は変えない。`ce_followup_candidates_exceed_lin_bound`（`#[ignore]`・`--release`）が、全 seed の対角と `g` を `Lin` で走査しても上界が閾値を超える要素が残り、本番の判定も拒否のままであることを固定する。
- 旧判定／新判定の公開経路の比較（`ce_lin_switch_rejection_delta_measurement`。§82.2 の 252 行に C ∈ {33, 64, 256, 512} の 144 行を足した 396 行）: 旧拒否 306 行 → 新拒否 267 行。**「旧受理 → 新拒否」は 0 件**。「旧拒否 → 新受理」は 39 行（既定 CE・CEWO-weight・CEWO-smooth それぞれ C=33・64・100 の余裕 10・20・40 〈上流 `2^0`〉と、C=2000 の余裕 5〈上流 `2^0`・`2^13`・`2^20`〉・C=2100 の余裕 5〈上流 `2^0`〉）で、全件の REQ-2 比は x・g とも 3e-2 以下（C=100・余裕 10 が最大の 2.9e-2。参照の不確かさは x で 1.8e-10 以下）。旧判定が拒否していたこれらの行は、`coeff·m` のみが理由だった。
- 複数サンプル（n = 4・Mean・class_weight）と `ignore_index` を含む行（`ce_lin_multi_sample_and_ignore_never_flip_accept_to_reject`）: 4 通りすべて旧拒否 → 新受理で、旧受理 → 新拒否は 0 件（§82.2 では未測定だった範囲）。
- Cosine の比較（`cosine_lin_switch_rejection_delta_measurement`）は `FORCE_OLD` を共有しても変わらない（旧拒否 76 → 新拒否 74、受理への反転 2 件で §82.8 と同じ）。

#### 82.11.4 テスト・変異確認

- 更新: `loss_class_followup_candidates_are_req2_within_f64`（C=100 の 2 件は受理、C=1000・2100 は拒否のまま。REQ-2 比 < 0.25・参照の不確かさ < 5% は全件で維持）。
- 追加: `ce_lin_accepts_rows_rejected_by_coeff_bound_and_matches_f64`（旧判定が `coeff·m` で拒否する C=100 が受理に変わり、REQ-2 比 < 1）、`ce_lin_events_stay_within_bound`（事象数 ≤ `ce_lin_events_max`）、`ce_use_lin_boundaries`（余裕係数・対角と非対角の走査量の上限が独立・行数が増えると偽・`FORCE_OLD`）、`ce_lin_multi_sample_and_ignore_never_flip_accept_to_reject`、`ce_lin_non_finite_and_huge_gap_logits_keep_previous_verdict`、`ce_lin_off_diagonal_scan_is_either_accept_when_forced`、計測 `ce_lin_cost_profile`・`ce_lin_switch_rejection_delta_measurement`・`ce_followup_verdict_measurement`・`ce_lin_public_judge_time`・`ce_followup_candidates_exceed_lin_bound`（`#[ignore]`・`--release`）。
- 無変更で通る: `cewo_fwd_generic_matches_previous_formulas`（bit 一致）、`lin_bound_covers_f32_deviation_for_ce_sweep`・`..._ce_underflow_rows`、`ce_f32_model_stays_close_to_hand_built_structure`、`existing_rejection_probes_stay_rejected_and_truly_fail_req2`、`ce_hand_built_structure_matches_public_path`、統合テスト `create_graph_loss_class.rs` の全件（`ce_default_confident_row_softmax_curvature_is_rejected_or_exact`・`cewo_confident_row_softmax_curvature_is_rejected_or_exact`・`ce_default_moderate_logits_still_accepted` を含む）。
- 変異確認（手動・コミットなし。いずれも元に戻して全テストが通ることを確かめた）:

| 変異 | 失敗したテスト |
|---|---|
| `Lin::bound` を常に 0 | `lin_bound_covers_f32_deviation_for_ce_sweep`・`..._ce_underflow_rows`（soundness。Cosine の 2 件も）、`loss_class_followup_candidates_are_req2_within_f64`（C=1000・2100 が受理に変わる）、`ce_followup_candidates_exceed_lin_bound`、統合テスト `cosine_epsilon_absorption_second_order_is_rejected_or_exact`。**統合テストの CE の確信度の高い行のプローブ（`[0, 20]`・C=2）は失敗しなかった**: この行は `|V_str − V|` の項（f32 の `y(1−y)` が 0 に潰れる）で拒否されるため、`Lin` の上界の項を落としても拒否のまま。上界の項への感度は soundness 掃引と候補の固定テストが担う |
| 救済（`CeLinState::ok`）を常に真 | `existing_rejection_probes_stay_rejected_and_truly_fail_req2`、`loss_class_followup_candidates_are_req2_within_f64`、統合テスト `ce_default_confident_row_softmax_curvature_is_rejected_or_exact`・`cewo_confident_row_softmax_curvature_is_rejected_or_exact`（either 受理の救済側が判定に効いており、拒否すべき行を通していない） |

#### 82.11.5 後続候補（`Lin::total` の精密化は #4132 で起票済み）

- 残る 2 候補（C=1000・2100）を受理に変えるには、和の誤差の上界を現行の最悪値から精密化する `Lin` の契約の変更が要る（例: 実カーネルの縮約順序〈pairwise など〉を仮定した `total` の上界、`16·N·u` の余裕係数を値ごとの依存事象数で数える精密化）。契約の変更は所有者承認の対象（#4132。owner:human）。Cosine の §82.8 と同じ後続候補。（2026-11-08 決定: §82.15.6）
- 非対角の全要素走査を本番で使えるようにするには、`LIN_BUDGET` の見直しか要素あたりの `Lin` の演算の削減が要る。ただし C ≥ 2096 では事象数の上限（`16·N·u < 0.01`、C ≤ 2611）にも近く、得られる受理の増加は小さい見込み。
- 既存の `flag` 行の O(C²) の走査（f64）には走査量の上限が無い（本イシューでは変えない。導入すると受理 → 拒否になりうるため所有者判断）。

#### 82.11.6 未実測・変えていないもの

- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。Linux x86_64 の値で代替しない。
- 不変: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・`LIBM_F32_MAX_ULP`・`LIN_EXP_DELTA_MAX`・`entry_check_lin` と `Lin` の意味論・`rounding_coeff`・エラー文面・依存・公開 API・`docs/spec`・既存の拒否プローブ・Cosine と Triplet の判定。

### 82.12 #4095: Triplet の相殺判定の上界を `Lin` で並行計算する（判定は変えない）

#### 82.12.0 位置づけ

- 親 #4071 の Triplet 系の 1 段目。Triplet の二階の逆伝播を `Lin` で評価できるようにするだけで、**判定には使わない**。判定の切り替えは #4096（Cosine の #4090・CE の #4093 と同じ立ち位置）。承認は #4071 の起票の範囲に限り、上乗せしない。

#### 82.12.1 変更範囲

- `loss_class.rs`: `triplet_pair_row` の forward を総称関数 `tri_fwd<T: Num>`（`TriFwd<T> { u, au, ssum, norm, q, e, dg }`）へまとめ、f64 の参照と f32 の再現を同じ関数で組む。`pair_info`・`triplet_cancel_check`・`coeff` の式・`flag` の式・エラー文面・`triplet_cgrad` の流れは変えていない。`|u|` と `sign_c` の乗算は補助関数 `by_sign`（`s>0` 恒等・`s<0` 符号反転・`s==0` で定数 0）で書く（`Num` に `abs` が無く、trait は変えない）。
- 計画からの差分: `tri_fwd` は生の行 `(x, y)` ではなく差分 `v` を受ける。本番は f64 が `triplet_distance_stats` の差分 `h`、f32 が `row32` の再構成 `rec` をそのまま渡すので、差分の bit 一致は構造上保たれる。`Lin` 用の差分は test 限定の `tri_v` が `minus`・`plus` の丸めの事象つきで作り、差分の桁落ち（条件数 κ）はその事象が運ぶ（従来の `(κ+1)` の係数の代わり）。符号は f64 が `sign0(h)`、f32・`Lin` が `sign0(rec)`。`TriCase` には `eps` を足さず、`hand_rows_with(rows, eps, mean_n, seeds)` の引数で渡す（既存テストの初期化子を変えないため）。
- test 限定: `TriSetup`／`triplet_setup`（本番の前段と同じ `triplet_distance_stats`・`pair_info`）、`tri_rev_pair`／`tri_rev`（二階の写し）、`triplet_model_rows_f32`、`triplet_lin_rows`。

#### 82.12.2 写し方

- 閉じた式のヘッセ行列ではなく、子テープの eager VJP を写す（`grad.rs::vjp`・`eval/scalar.rs::binary_partials`／`unary_grad_factor`）。`Mul` は `上流·相手の値`、`Div` は係数 `1/b` と `−(a/b)/b` を先に作ってから上流を掛ける、`PowScalar` は f32 の `e·x^(e−1)`、`Abs` は f32 の `u` の符号、`Sqrt` は `0.5/y`。`norm`・`ssum` は broadcast だが上流が lane `j` だけなので 1 項。
- 指数は `e as f32` に頼らず `e_str`（`p32-1.0`・`1.0/p32`・`p32-2.0`）を明示して渡す（`powf_bounded`）。
- `sign0(rec) ≠ sign0(h)` のレーンがある入力は `triplet_setup` が除外する（`|v̂| − |v| = s·(v̂ − v)` が成り立つ範囲に限るため。本番ではその食い違いを `flag`〈`sa` の不一致〉が検出する）。
- swap の `ean`・`epn` は `m_one`／`m_half`〈`half` の `Mul` を丸めの事象として写す〉／`m_zero` を通す。`g` への二階は `W_o[j]`（Mean は `1/n` を f32 で先に作って掛ける）。
- `Num::settle` と走査量の上限は入れていない（#4096 の担当）。本番の経路では `Lin` を計算しない。

#### 82.12.3 テスト

- `triplet_pair_row_generic_matches_previous_formulas`: 従来の `triplet_pair_row` の逐語コピー `triplet_pair_row_previous` と、`PairRow` の全フィールドと `flag` が bit 一致（NaN の行・全要素 0 の行・符号付きゼロ・eps ≠ 0・p ∈ {1.5, 2, 3, 10, 50, 1e3}・`[1e10, 1e10, 1e-40]` 型の underflow 行・乱数の行）。判定不変の主な錠。
- `lin_bound_covers_f32_deviation_for_triplet_sweep`: `d ∈ {2,3,8,16,32,64}`・`p ∈ {2,1.5,3,10}`・`ratio ∈ {1e-1,1e-3,1e-6}`・`eps ∈ {0,1e-4}`・swap off/on・上流 `2^{0,13,20}`（`exp = 13` で Mean 3・7 も）で、手組みの構造（実際の eager 逆伝播）と `tri_rev::<f32>` の双方が `|実測 − v| ≤ bound·(1 + 16Nu)`。実測（debug）: checked=4200960・nonzero=3249810・tight(dev > 0.1·bound)=279842・最大 dev/bound=0.8844（864 ケース中 860 が前段を通過）。
- `lin_bound_covers_f32_deviation_for_triplet_underflow_rows`（微小成分 1e-20〜1e-42、p ∈ {3,10,50}）、`triplet_f32_model_stays_close_to_hand_built_structure`（REQ-2 比 1 未満）。underflow 行で手組みの構造の要素のうち上界が有限だった数は、tiny ∈ {1e-20, 1e-30, 1e-38} では全要素（d=2: 42、d=4: 156、d=8: 600）、`1e-42`（非正規数域）では d=2: 8/42、d=4: 32/156、d=8: 128/600。
- 既存のテスト（`loss_class_followup_candidates_are_req2_within_f64`・`existing_rejection_probes_stay_rejected_and_truly_fail_req2`・統合テスト `create_graph_loss_class.rs` の Triplet の拒否プローブ）は無変更で通る。
- 変異確認: `tri_rev_pair` の `d_norm` の符号（`negate`）を外すと soundness 2 テストが失敗（dev=1.6e4 > bound=1.1e-1 など）。変異は戻した。

#### 82.12.4 計測（`--release`、Linux x86_64・glibc・rustc 1.98.1。`triplet_lin_candidates_measurement`）

| 入力 | N | 16Nu | 最大 bound | 閾値超の要素 | 1 seed の時間 |
|---|---|---|---|---|---|
| d=64 ratio=0.1 p=3 | 2165 | 0.0021 | 1.6e-5 | 1/5211 | 1.2e-3 s |
| d=64 ratio=0.1 p=3 swap | 2681 | 0.0026 | 2.6e-5 | 0/5211 | 1.2e-3 s |
| d=512 ratio=0.1 p=2 | 11813 | 0.0113 | 2.2e-5 | 0/41499 | 9.3e-2 s |
| d=64 ratio=1e-3 p=1.5 | 2165 | 0.0021 | 1.5e-4 | 0/5211 | 9.2e-4 s |
| d=64 ratio=1e-6 p=10 | 2165 | 0.0021 | 7.3e-5 | 7/5211 | 9.4e-4 s |

上界はすべて有限。「閾値超」は `bound·(1+16Nu) ≥ max(1e-5, RELATIVE_TOLERANCE/2·|v|)` の要素数。受理に変えてよいかは #4096 で判断する（本イシューでは判定を変えない）。

#### 82.12.5 #4096 への申し送り

- `settle` を掛けていない。`ssum`・`norm` は全要素の事象を持つハブ値で、`q` を作る `over` が 1 要素 O(d)、forward 全体は O(d²)。d=512 で N=11813 となり `16Nu = 0.0113 ≥ 0.01`（`entry_check_lin` が拒否する域）。走査量の上限と `settle` の位置は #4096 で決める。
- 実カーネルの `PowScalar` の VJP 係数は `e·x^((p−1)−1)` だが、本番の再現 `dg32` は `x.powf(p32−2.0)` で、巨大な p では f32 の指数の丸めが食い違いうる。本イシューは判定不変のため本番の式を変えず、`tri_rev` はカーネルどおりに写した。是正は判定が変わるため #4096 以降で所有者判断。
- Mean は `s_b = g/n` の f32 の丸めと `g` への `Div` の VJP を写した。`rho`（`sb_ratio`）との対応は #4096 で確認する。
- 上界を持たない行（`|x|` の指数規則の域外・`sign0(rec) ≠ sign0(h)` など）の扱い（常に拒否の扱いにするか従来判定へ戻すか）は #4096 で決める。

#### 82.12.6 未実測・変えていないもの

- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。Linux x86_64 の値で代替しない。
- 不変: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・`LIBM_F32_MAX_ULP`・`LIN_POWF_Z_MAX`・`entry_check_lin` と `Lin` の意味論・`Num` の trait・`rounding_coeff`・判定・エラー文面・依存・公開 API・`docs/spec`・既存の拒否プローブ・Cosine と CE の判定。

### 82.13 #4096: Triplet の判定を `Lin` の上界へ切り替える

#### 82.13.0 位置づけ

#4094・#4096 は受け入れ条件 1 が一部未達のまま `Closes` でクローズされた。所有者判断で再オープンせず、残件は `Lin::total` の精密化 #4132（owner:human）で追跡する（テストの穴は #4133、本記録の訂正は #4134）。#4132 は 2026-11-08 に契約維持で決定し閉じた（§82.15.6）。

親 #4071 の Triplet 系の 2 段目（Cosine の §82.8、CE・CEWO の §82.11 と同型）。承認は #4071 の起票の範囲に限り、上乗せしない。実際に得ていない承認は主張しない。

**結論（先に）**: 判定は、従来の見積りが拒否した要素だけ `Lin` の上界で救う形に配線した（either 受理）。#4089 が選んだ 5 候補（§82.4）のうち、**d=64 の swap あり p=3 と p=1.5 の 2 件は受理に変わった**。残る 3 件は拒否のままで、理由は 82.13.3 に実測で書く。AC1（5 候補の受理）は一部未達で、判定を緩めて通すことはしていない。旧受理 → 新拒否は構造上 0 件で、計測でも 0 件だった。

#### 82.13.1 実装（`crates/autodiff/src/create_graph/loss_class.rs`）

- **写しの分割**: #4095 の test 限定 `tri_rev_pair`／`tri_rev` を、seed 部（`tri_pair_seed`・`tri_seed`。ペア別の上流・swap の mask・`g` への二階 `W_o[j]`）とレーン部（`tri_pair_lane`・`tri_x`。要素 1 つ分）に分け、本番から呼べる形にした。`TriSetup`・`tri_v`・`tri_setup_fwds`・`tri_core` の `#[cfg(test)]` を外し、`TriFwd` の `expect(dead_code)` を除いた。演算の順序は #4095 と同じで、`tri_rev`・`triplet_model_rows_f32`・`triplet_lin_rows` は seed 部とレーン部の合成として test 限定で残る（#4095 の soundness 掃引 2 件・bit 一致の錠は無変更で通る）。`TriSetup` の構築は `tri_setup_row`（`pair_info` の結果を読む）に寄せ、test の `triplet_setup` はそれを包むだけにした。
- **either 受理**: `triplet_cancel_check` の `g` への二階と 9 ブロックの要素の `struct_check` を、`lin_elem`（Cosine・CE と共用）に置き換えた。従来の見積りを先に評価し、拒否した要素だけ `TriLinState` の `entry_check_lin` を評価する。`fast_ok` の速い経路・`flag` の式・`pair_info`・`coeff` の式・`triplet_pair_row`（`dg32` の `p32 − 2.0` を含む）・エラー文面・`triplet_cgrad` の子テープの構造は変えていない。従来の受理は救済を通らないので、旧受理 → 新拒否は構造的に 0 件。
- **`TriLinState`**: forward（ペアごとに `tri_fwd::<Lin>` と `tri_fwd::<f32>`）は行で最初に従来の見積りが拒否した要素で 1 回だけ作る。seed のスカラーは `(o, j)` が変わるたびに作り直し、要素ごとの値は作ってすぐ `lin_truncate` で戻す（`entry_check_lin` は判定時点の全体の事象数を余裕係数に使うため）。`Drop` で領域を解放する。`f32` 側はカーネルどおりに写したモデルで、本番の `dg32`（`p32 − 2.0`）は使わないため、`Lin` の健全性は指数の食い違いに依らない。`rho` は掛けない（Mean の `g/n` の丸めはモデルの `input(g).over(k(n))` が運ぶ）。
- **適用条件 `tri_lin_ctx(g, mean_n, n_rows, d, swap)`**（テンソル単位・2 段階）: `16·tri_lin_events_max·u < 0.01` かつ `n_rows·tri_lin_cost_g ≤ LIN_BUDGET` のとき `Some`（`g` の救済）。さらに `n_rows·(cost_g + cost_x) ≤ LIN_BUDGET` のときだけ `x = true`（9 ブロックの要素の救済）。`tri_lin_events_max = 8·pairs·d + 120`、`tri_lin_cost_g = (30 + 3·18)·pairs·d² + 3000`、`tri_lin_cost_x = 90·d³ + 3000`（pairs は swap で 3、なしで 2）。`n_rows` は活性な行の数。`LIN_BUDGET`・`JUDGE_BUDGET` の値は変えていない。
- **予算超過の扱い**: §82.11 と同じく、上限を超えたら **`Lin` を使わない**形で守る（従来の判定がそのまま残る）。`judge_budget` で新たに `Err` を返す形は採らない（従来の受理を拒否に変えうるため）。
- **`settle` は採らなかった**: `settle` は係数列を短くするが、事象を 1 つ足すので事象数を減らす手段にならない。ハブ値（`ssum`・`norm`）に掛けると `1 − q^p` の打ち消しの相関を失って上界が広がるおそれがある。`settle` なしでも、候補の d=512 は `g` の救済の予算内に収まる（`cost_g` 4.4e7 ≤ 2^26）ため不要と判断した。
- **救済しない行**（従来の判定が残る。§82.12.5 の「上界を持たない行は常に拒否か従来判定へ戻すか」は **従来判定へ戻す**に決めた）:
  - 生きているペアの `info.zero`、差分の f32 再構成の符号が f64 の差分の符号と食い違うレーン（`tri_setup_row` が `None`）。
  - **`u = rec·inv` が 0 へ underflow して `sa ≠ sg` になるレーンがある行（一般の p。`TriSetup::rescuable`）**。実装中に統合テスト `triplet_scaled_component_underflow_is_rejected_or_exact`（差分 `[1e10, 1e10, 1e-40]`・p=2.1・上流 `1e12`）が、`rescuable` なしの版で「拒否されるべき入力が受理された」と落ちて見つかった。モデルは `sa` を f32 の値から取るため、離散量ごと「その成分の曲率が 0」の値を作り、`Lin.v` も 0 になって f32 の値と一致してしまう。真の曲率は f64 の符号 `sg` の側で非ゼロ（約 7.65e-4）で、`Lin` の上界はそのずれを覆えない。#4095 の soundness 掃引は `Lin.v` と f32 の値の差だけを見るため、この型を検出できなかった。`sa ≠ sg` の行は救済しないことで閉じた。p=2 の構造は `sa` を使わず `u/N` が連続なので対象外。
  - 上界を持たない `Lin`（`powf_bounded` の域外・非正規数域・巨大な p）は NaN の係数になり `entry_check_lin` が拒否する。救済は偽になり従来の判定が残る。
  - NaN の行は従来どおり判定の前に `continue` する。
  - どれも新しい受理も新しい拒否も生まない。

#### 82.13.2 実測（CPU・x86_64 Linux・rustc 1.98.1・`--release`。1 `Rf` 反復 = 3.45 ns〈§80.5〉で換算。`triplet_lin_cost_profile`）

d ∈ {2, 8, 32, 64, 128, 256, 512} × p ∈ {2, 1.5, 3, 10} × swap の 56 点。seed を 8 本取り、`g`（seed×出力ごとに 1 要素）と 9 ブロックの要素（seed×出力×入力×レーンごと）の時間を別々に測って全体に換算した（3 回の最小）。

| 項目 | 実測 | 見積り式 |
|---|---|---|
| forward の事象数 | p≠2 で `8·pairs·d + 4〜6`、p=2 で `5·pairs·d + 4〜6`（d=512: noswap 8196〈p≠2〉・5124〈p=2〉、swap 12294・7686） | `8·pairs·d + 120`（判定時の最大は forward + 最大 43） |
| forward の時間 | d=64 で 約 4e4〜1.7e5、d=512 で 約 4.7e6〜2.2e7 | `30·pairs·d²` |
| `g` の全要素（forward 込み） | d=64 で 約 3e5〜4.4e5、d=512 で 約 2.4e7〜4.5e7 | `(30+54)·pairs·d² + 3000` が全点を覆う |
| 9 ブロックの全要素 | d=8 で 約 4.2e4〜4.7e4、d=64 で 約 1.0e7〜1.5e7、d=512 で 約 4.7e9〜7.5e9 | `90·d³ + 3000` が全点を覆う |

- `16·N·u < 0.01` は事象数の上界で `pairs·d` が約 1300 まで。実際に効く上限は `g` の走査量で、行数 1 の noswap で d ≤ 631、`x` まで許すのは d ≤ 約 89。`tri_use_lin_boundaries` が 2 段の独立性と境界を固定する。
- 公開経路の判定時間（`triplet_lin_public_judge_time`・5 回の最小）: 候補 d=64 の 4 件は 0.0003〜0.0007 秒（旧判定は 0.0000 秒）、d=512 は 0.019 秒（旧 0.0002 秒）。§83.1 の水準（0.5 秒未満）に収まる。
- 実測値は 3 回の最小で揺れがある（±10〜30%）。見積り式は測った全点を覆う向きにしてあるが、再計測で境界の点が動きうる。

#### 82.13.3 拒否範囲の変化

| 候補（§82.4） | 旧の余裕 | `Lin` の最大 `err/閾値`（全 seed・`g` と 9 ブロック） | 本番の判定 |
|---|---|---|---|
| d=64・r=1e-1・p=3・swap なし | 7.04 | 1.12（37056 要素のうち 1 要素が拒否） | 拒否のまま（`coeff·m` のみ） |
| d=64・r=1e-1・p=3・swap あり | 4.22 | 0.66 | **受理に変更**（REQ-2 比 x 1.7e-3・g 2.4e-4） |
| d=512・r=1e-1・p=2・swap なし | 1.00（`g` への二階） | 0.146（標本 16 seed） | 拒否のまま（`g` は救済できるが、9 ブロックの要素の救済走査が走査量の上限を超える。拒否は 9 ブロック側に移り余裕 1.57） |
| d=64・r=1e-3・p=1.5・swap なし | 2.48 | 0.42 | **受理に変更**（REQ-2 比 x 2.0e-2・g 5.1e-4） |
| d=64・r=1e-6・p=10・swap なし（`flag` 経路） | 55.4 | 7.27（7 要素が拒否） | 拒否のまま（`coeff·m` のみ・`flag`） |

- 理由（拒否のまま 3 件）: いずれも実際の f32 の二階は REQ-2 の閾値の 1/4 以内で一致している（`loss_class_followup_candidates_are_req2_within_f64`）。(1) 1 件目は 37056 要素のうち 1 要素だけ `Lin` の上界が閾値をわずかに超える（最大 `err/閾値` 1.12。どの項が支配的かは未解析）。(2) 3 件目は、d=512 の 9 ブロックの全要素の `Lin` 走査が約 5e9 反復で `LIN_BUDGET`（2^26）の 70 倍超になるため行わない。`LIN_BUDGET` の見直しか要素あたりの演算の削減が要る。(3) 5 件目は、p=10 で微小成分の `|u|^p` が f32 の下限付近まで小さくなる行で、`Lin` の上界が閾値を超える要素が 7 つ残る。`triplet_followup_candidates_exceed_lin_bound` が 1・5 件目の全 seed 走査と 3 件目の予算の段を固定する。
- 旧判定／新判定の公開経路の比較（`triplet_lin_switch_rejection_delta_measurement`。§82.2 の 240 行）: 旧拒否 215 行 → 新拒否 192 行。**「旧受理 → 新拒否」は 0 件**。「旧拒否 → 新受理」は 23 行（d=2・8・64 の p=2・3・1.5 の余裕 0.1・0.001・1e-6 の一部）で、全件の REQ-2 比は x・g とも 1 未満（通常テスト版 `triplet_lin_flipped_rows_match_f64` が d ≤ 64 の行で固定する）。
- 複数行・Mean・eps ≠ 0・swap（`triplet_lin_mean_eps_multi_row_never_flip_accept_to_reject`。n=3 の 576 通り）: 旧受理 89 → 新拒否 0。旧拒否 → 新受理は 80 通り（この範囲は閉じた式との突合ができないため、受理の正しさは soundness 掃引と単一行の突合に依る）。swap の `an_coeff` が中間になる入力は専用の行を足していない。
- Cosine・CE の比較は `FORCE_OLD` を共有しても変わらない（各テストが無変更で通る）。

#### 82.13.4 テスト・変異確認

- 更新: `loss_class_followup_candidates_are_req2_within_f64`（2 件は受理、3 件は拒否のまま。REQ-2 比 < 0.25・参照の不確かさ < 5% は全件で維持）。
- 追加: `triplet_lin_accepts_rows_rejected_by_coeff_bound_and_matches_f64`、`triplet_lin_events_stay_within_bound`、`tri_use_lin_boundaries`、`triplet_lin_mean_eps_multi_row_never_flip_accept_to_reject`、`triplet_lin_sign_mismatch_and_zero_rows_are_not_rescued`、`triplet_lin_underflowed_sign_rows_are_not_rescuable`、`triplet_lin_unbounded_rows_keep_previous_verdict`、`triplet_followup_candidates_exceed_lin_bound`、`triplet_lin_flipped_rows_match_f64`、計測 `triplet_lin_cost_profile`・`triplet_lin_followup_measurement`・`triplet_lin_switch_rejection_delta_measurement`・`triplet_lin_public_judge_time`（`#[ignore]`・`--release`）。
- 無変更で通る: #4095 の錠（`lin_bound_covers_f32_deviation_for_triplet_sweep`・`..._underflow_rows`・`triplet_f32_model_stays_close_to_hand_built_structure`・`triplet_pair_row_generic_matches_previous_formulas`）、`existing_rejection_probes_stay_rejected_and_truly_fail_req2`、`triplet_hand_built_structure_matches_public_path`、`triplet_closed_form_matches_f64_central_difference`、Cosine・CE の全テスト、統合テスト `create_graph_loss_class.rs` の全件。
- 変異確認（手動・コミットなし。いずれも元に戻して全テストが通ることを確かめた）:

| 変異 | 失敗したテスト |
|---|---|
| `Lin::bound` を常に 0 | soundness 掃引（Triplet の 2 件・Cosine の 2 件・CE の 2 件）、`triplet_followup_candidates_exceed_lin_bound`、`triplet_lin_unbounded_rows_keep_previous_verdict`、`loss_class_followup_candidates_are_req2_within_f64`、統合テスト `cosine_epsilon_absorption_second_order_is_rejected_or_exact`。**統合テストの Triplet のプローブは失敗しなかった**（下の表のとおり前段で拒否されるか、相殺判定の段でも `|V_str − V|` の項で拒否されるため）。上界の項への感度は soundness 掃引と候補の固定テストが担う |
| 救済（`TriLinState::ok`）を常に真 | `triplet_followup_candidates_exceed_lin_bound`、`triplet_lin_flipped_rows_match_f64`、`triplet_lin_unbounded_rows_keep_previous_verdict`、`loss_class_followup_candidates_are_req2_within_f64`、統合テスト `triplet_dominant_component_curvature_is_rejected_or_exact` |
| `TriSetup::rescuable` を常に真 | `triplet_lin_underflowed_sign_rows_are_not_rescuable`、統合テスト `triplet_scaled_component_underflow_is_rejected_or_exact` |

- AC2 の既存の拒否プローブ 9 件（統合テスト）が拒否される段。相殺判定に届く 2 件は `lin_elem` の最終拒否の記録で確認し、残る 7 件は `lin_elem` に届かない（最終拒否の記録なし）ことを確認した。前段の内訳（`pair_info`・`stage`）は各テストの doc コメントと拒否文面に依る:

| プローブ | 拒否される段 |
|---|---|
| `triplet_cancellation_in_f32_reconstruction_is_rejected`・`triplet_f32_reconstruction_never_flips_sign_and_collapse_is_rejected` | `pair_info`（再構成の桁落ち・符号。相殺判定の前） |
| `triplet_p_between_1_and_2_tiny_component_is_rejected` | `pair_info`（1<p<2 で差分 0 のレーン） |
| `triplet_huge_p_norm_collapse_is_rejected`・`triplet_large_p_f32_rounding_underflow_is_rejected` | `pair_info`（`|u|^p` の和の下限・norm の f32 丸め） |
| `triplet_inverse_scale_second_order_overflow_is_rejected`・`triplet_large_p_f32_pow_overflow_is_rejected` | `stage`（f32 範囲を超える段） |
| `triplet_dominant_component_curvature_is_rejected_or_exact` | 相殺判定（`二階` の要素。`Lin` の救済でも通らず拒否、受理されるスケールは閉形式と一致） |
| `triplet_scaled_component_underflow_is_rejected_or_exact` | 相殺判定（`二階` の要素。`u` の underflow で `rescuable` が偽になり救済されない） |

- 前段（`pair_info`・`stage`）で拒否されるプローブは救済の変異に反応しない。受理に変わる側に動いたテストの assert は緩めていない。

#### 82.13.5 後続候補（`Lin::total` の精密化は #4132 で起票済み）

- `dg32` の指数の食い違い（`p32 − 2.0` と `(p32 − 1) − 1`）の是正。判定が変わるため所有者判断。本イシューは `f32` 側をカーネルどおりのモデルで取り、`Lin` の健全性が依らない形にした。
- `Lin::total` の和・累乗の上界の精密化（契約の変更。#4132 で起票済み。owner:human）。拒否のまま残る 1 件目（上界の項がわずかに超える）の受理に変える手段になりうる。（2026-11-08 決定: §82.15.6）
- `LIN_BUDGET` の見直しか要素あたりの `Lin` 演算の削減（d=512 の 9 ブロックの要素の救済走査を本番に到達させる）。
- 既存の `flag` 行の O(d²) の走査（f64）への走査量の上限の導入（受理 → 拒否になりうるため所有者判断）。
- `settle` によるハブ値の走査量の削減（本イシューでは採らなかった。採るときは soundness 掃引が `settle` を含む本番の経路を覆うこと）。
- `rescuable` の対象の見直し（`sa ≠ sg` の行でも、`Lin` が離散量の切り替えを事象として運ぶ形にできれば救済できる。`Lin` の意味論の変更を伴う）。

#### 82.13.6 未実測・変えていないもの

- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。Linux x86_64 の値で代替しない。
- 不変: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・`LIBM_F32_MAX_ULP`・`LIN_POWF_Z_MAX`・`entry_check_lin` と `Lin` の意味論・`Num` の trait・`rounding_coeff`・`coeff` の式・`dg32`・エラー文面・依存・公開 API・`docs/spec`・既存の拒否プローブ・Cosine と CE の判定。
- §82.12.5 の申し送り 4 点の決着: (1) `settle` と走査量の上限 → `settle` は採らず、`tri_lin_ctx` の 2 段の予算で守る（82.13.1）。(2) `dg32` → 変えない（`f32` 側はカーネルどおりのモデル。82.13.5）。(3) Mean の `rho` → 掛けない（モデルが `g/n` の丸めを運ぶ。`triplet_lin_mean_eps_multi_row_never_flip_accept_to_reject` で反転 0 件）。(4) 上界を持たない行 → 従来判定へ戻す（82.13.1）。

### 82.14 #4133: CE・Triplet の `Lin` 救済の通常テストの穴を埋める（テストと決定記録のみ）

#### 82.14.0 位置づけ

#4129（§82.11）・#4131（§82.13）の監査で見つかった 2 つの穴をテストで埋める。**判定のコード（`loss_class.rs` の本番経路・`lin.rs` の規則）は変えていない**。変えたのは `loss_class_tests.rs`（テスト限定）だけで、既存のテストと拒否プローブは無変更で通る。§82.13 の本文は書き換えず、同節の「swap の `an_coeff` が中間になる入力は専用の行を足していない」をここで閉じる。

- 穴 1（Triplet）: swap で `an_coeff` が中間（`d_an == d_pn` の厳密な同値で 0.5。`Lin` 側は `m_half` を通る）になる入力が、soundness 掃引にも受理へ反転した行の f64 照合にも入っていなかった。既存の掃引の swap 行は `d_pn < d_an`（`an_coeff = 0`）の配置である。
- 穴 2（CE・CEWO）: 「旧受理 → 新拒否 0 件」と反転行の REQ-2 比の assert は `#[ignore]` の計測にしか無く、通常テスト `ce_lin_multi_sample_and_ignore_never_flip_accept_to_reject` は旧受理 → 新受理しか見なかった。

#### 82.14.1 追加したテスト（通常テスト・`#[ignore]` なし）

| テスト | 固定する内容 |
|---|---|
| `lin_bound_covers_f32_deviation_for_triplet_an_coeff_half_rows` | `a − n = u`・`a − p = 2u`（`p − n = −u`）で `d_an == d_pn` となる swap 行（`tri_tie_rows`。`a` は 2^-6 の格子、`u` は 10 bit の仮数で f32 の差分を厳密にする）で、実際の f32 の子テープ（hand）とモデルの二階が `Lin` の値 ± 上界（`1 + 16·N·u` の余裕係数）に収まる。`tri_is_tie` と `TriSetup::an_kind == 2` で入力が中間であることも固定。d ∈ {3, 8, 16, 32, 64} × p ∈ {2, 1.5, 3, 10} × ratio ∈ {1e-1, 1e-3, 1e-6} × 上流 ∈ {2^0, 2^13}（2^13 は Mean の分母 3・7 も）。eps は 0 のみ（eps ≠ 0 では差分が `±u + eps` になり同値が崩れる） |
| `triplet_lin_an_coeff_half_rows_flip_only_to_accept_and_match_f64` | 同じ型の行（d ∈ {8, 16, 32, 64} × p ∈ {2, 1.5, 3} × ratio × 上流）で旧受理 → 新拒否が 0 件、旧拒否 → 新受理の行の二階（`x` 9 ブロックと `g`）が f64 の閉じた式（`TriCase::reference_with`。`c_an = 0.5` の係数）と REQ-2 比 < 1・参照の不確かさ < 5% で一致 |
| `ce_lin_multi_sample_flipped_rows_match_f64` | 4 サンプル・Mean（`denom_w`）・`class_weight`・`ignore_index`（なし・2・0）・確信度 3 通りの CEWO で、旧受理 → 新拒否 0 件、受理された行（旧拒否 → 新受理を含む）の公開経路の二階を f64 の参照（`multi_ce_reference`。有効サンプルの `w_t/denom_w` で重み付けした softmax のヤコビアン）と全要素 REQ-2 比 < 1 で照合 |
| `ce_lin_switch_rows_up_to_c1000_never_flip_to_reject_and_flipped_match_f64` | `ce_switch_cases` のうち C ≤ 1000 の行で旧受理 → 新拒否 0 件、旧拒否 → 新受理の行の x・g の REQ-2 比 < 1・参照の不確かさ < 5%。全 396 行は `#[ignore]` の `ce_lin_switch_rejection_delta_measurement` に残す（debug で約 18 秒かかるため C ≤ 1000 に絞った） |

テスト側の補助として `TriCase` に `f64_of`・`coefs_with`・`reference_with`・`measure_rows` を足した（既存の `f64_inputs`・`coefs`・`reference` はそれぞれの `_with` へ委譲する。挙動は不変）。

#### 82.14.2 実測（x86_64 Linux・rustc 1.98.1・debug。実行した出力のみ）

| 項目 | 実測 |
|---|---|
| Triplet 中間 soundness 掃引 | 120 通り中 101 通りで setup が作れた（`an_kind == 2`）。検査した要素 706620（誤差が非ゼロの要素 538874）。誤差 / 上界の最大 0.6619。違反 0 件。所要約 3.7 秒 |
| Triplet 中間の公開経路 | 56 行（72 通りのうち同値が成立した行）。旧受理 0 行・**旧拒否 → 新受理 16 行**・旧受理 → 新拒否 0 件。反転 16 行の x・g の最大 REQ-2 比 5.170e-2。所要約 0.25 秒 |
| CE 複数サンプル | 18 通りすべて受理、うち**旧拒否 → 新受理 15 通り**・旧受理 → 新拒否 0 件。全要素の最大 REQ-2 比 2.335e-2（反転行に限っても同値）。所要約 0.09 秒 |
| CE 単一サンプル（C ≤ 1000） | 288 行。旧受理 90・**旧拒否 → 新受理 27 行**・旧受理 → 新拒否 0 件。反転行の最大 REQ-2 比 2.628e-2。所要約 1.8 秒 |
| 参考（C ≤ 4000 の全 396 行を一時的に通常テストで実行） | 旧受理 90・旧拒否 → 新受理 39 行・旧受理 → 新拒否 0 件・最大 REQ-2 比 2.628e-2、所要約 18.5 秒（コミットしていない） |

- Triplet の中間の行では旧受理が 0 行なので、「旧受理 → 新拒否 0 件」はこの入力型では自明に成り立つ（反転方向は旧拒否 → 新受理だけが観測された）。受理の正しさは f64 照合と soundness 掃引が担う。
- CE の複数サンプルの行は、救済を常に真にしても（下の変異 A）REQ-2 を満たす入力のため通る。このテストは救済の可否ではなく `denom_w`・ignore・`class_weight` の配線ずれ（二階の値が変わる）を検出する錠である。

#### 82.14.3 変異確認（手動・コミットなし。元に戻して全テストが通ることを確かめた）

| 変異 | 新しいテストの結果 |
|---|---|
| A: `CeLinState::ok` を常に真 | `ce_lin_switch_rows_up_to_c1000_never_flip_to_reject_and_flipped_match_f64` が失敗（受理に反転した行が REQ-2 を外す）。他の 3 本は通る |
| B: Triplet の救済（`TriLinState::ok`）を常に真 | `triplet_lin_an_coeff_half_rows_flip_only_to_accept_and_match_f64` が失敗。他の 3 本は通る |
| C: `Lin::bound` を常に 0 | `lin_bound_covers_f32_deviation_for_triplet_an_coeff_half_rows` が失敗（上界 0 では実測の偏差を覆えない）。他の 3 本は通る |

#### 82.14.4 未実測・変えていないもの

- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。x86_64 Linux の値で代替しない。同値の行は `d_an == d_pn` の厳密な一致を要するため、格子に載せた入力だけを扱う（一般の中間入力の網羅ではない）。
- 不変: 判定のコード（`loss_class.rs`・`lin.rs`）・tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`JUDGE_BUDGET`・`LIN_BUDGET`・既存のテストと拒否プローブ・依存・公開 API・`docs/spec`。

### 82.15 #4132: 拒否のまま残った 4 候補の `Lin` の上界を項ごとに分解する（計測のみ）

#### 82.15.0 位置づけ

所有者決定（#4132・2026-11-07）の 2「まず上界の内訳を計測する（判定は変えない）」の実施記録。§82.11.3 の「拒否は `Lin::total` の和の誤差が支配的」と §82.13.3 の「Triplet 1 件目はどの項が支配的か未解析」に、項を分けた計測の裏付けを足す。**方式の決定はしない**（所有者が決める）。判定のコード・`Lin` の意味論・tolerance 定数・`LIN_BUDGET`・`JUDGE_BUDGET`・`LIBM_F32_MAX_ULP`・`STAGE_BOUND_GUARD`・parity baseline・既存テストは変えていない。

#### 82.15.1 計測の方法

`crates/autodiff/src/create_graph/lin.rs` に `#[cfg(test)]` 限定の仕掛けを足した。非テストビルドには存在しない（確認方法は 82.15.5）。

- **事象の内訳**（`LinArena::comps`）: 事象ごとの `μ` を種別別の内訳で持つ。種別は `BD_ROUND`（加減乗除・平方根の結果の丸め）・`BD_CONST`（`Lin::k` の定数の f32 丸め）・`BD_TOTAL`（`Num::total` の `k/(1−k)·Σ|v| + n·TINY`、`k = (n−1)·u`）・`BD_LIBM_ULP`（`exp_bounded`・`powf_bounded` の `LIBM_F32_MAX_ULP` ぶんと非正規化数の絶対項）・`BD_LIBM_REM`（同じ libm の事象の二次の剰余・指数の差の項。`exp` は `y·b²`、`powf` は `y·(Δe·ln x + z² + |e|ρ² + 2Δe·ρ)`）・`BD_OTHER`（上界なしの NaN）。`settle`（CE が使う）と疎モードの残余事象は、まとめた項の内訳の和を持つ（`settle` が事象をまとめても内訳が消えない）。`lin_breakdown(r)` が `Σ|c|·内訳` を種別ごとに返す（合計は `Lin::bound` と同じ）。
- **アブレーション**（`BdAblate`）: thread_local のマスクで指定した種別の `μ` を 0 にし、**forward から計算し直す**（最終の上界から項を引くのではなく、`exp_bounded`・`powf_bounded` の `b`・`ρ` が下流で変わる分も含む）。事象は 0 の `μ` のまま数えるので事象数 `N`（余裕係数）は変わらない。`FORCE_OLD` と同じ流儀の drop で戻るガード。
  - Codex 指摘（PR #4137・P2）への対応: 当初の `Lin::k` は `BD_CONST` を 0 にすると事象自体を作らず `N` が減っていた（`no_const`・`only_total` の余裕係数に混入し、上の契約に反していた）。事象を作るかはアブレーション前の誤差で決め、`μ` と内訳だけをアブレーション後の値にするよう直した（マスク 0 の挙動と非テストビルドは不変）。ほかの経路は、`binary`・`root`・`total`・`exp_bounded`・`powf_bounded` は常に事象を 1 つ作る（`μ` の有限性の拒否判定はアブレーション前の `μ`）。疎モードの `pool_small_terms` は `μ` に依存して畳む項と残余事象を決めるが、本計測の走査（CE・Triplet）は厳密モードで走るため畳まない（計測側で厳密モードを assert）。`exp_bounded`・`powf_bounded` の受理／拒否判定は入力の `bound()`（アブレーション後）を使うため、理論上は拒否が受理に変わって構造が変わりうるが、上の `N` 一致の assert が通っており本計測の 4 候補では起きていない。検査として、計測テストは全シナリオの全要素で `lin_events()` が base と一致することを assert する（修正前のコードでは CEWO-smooth C=1000 の `g,0` で失敗することを確認）。
  - 修正後の再計測では 82.15.2 の表の値（`LINBD`・`LINBDSUM` の全シナリオ）は 4 桁表示で全行一致だった（`k` の事象は定数の丸めで 1 件ずつ増減するだけで、`16·N·u` の変化が表示桁に出なかったため）。表・結論・含意（82.15.3・82.15.4）は変更なし。
- **テスト側で 0 にする項**: `|s − v|`（f32 の構造値と f64 参照の差）と余裕係数 `(1 + 16·N·u)`（`slack` を 0 にして `1` を掛ける）。これは再計算なしで同じ run の記録から出す。
- **走査**: 判定と同じ状態（`CeLinState`・`TriLinState`）で、CE は全 seed の `g` と対角、Triplet は全 seed の `g` と 9 ブロックの全レーンを走査し、要素ごとに `err/閾値`（`entry_check_lin` と同じ式）を記録する。run 間は要素の添字で突き合わせる。
- シナリオ: `base`・`no_total`・`no_round`・`no_const`・`no_libm_ulp`・`no_libm_rem`・`no_libm`（両方）・`no_slack`・`no_sv`・`only_total`（`Total` 以外の事象と `|s − v|`・余裕係数をすべて 0。`Total` 単独の `Σ|c|·μ / 閾値`）。

実行（`#[ignore]`・`--release`。1 要素 1 行の `LINBD` と、候補×シナリオの要約 `LINBDSUM` を stderr に出す）:

```
cargo test -p fandhe-ai-autodiff --release --lib lin_bound_breakdown_for_followup_candidates_measurement -- --ignored --nocapture
```

環境: x86_64 Linux・rustc 1.98.1 (48a229cea 2026-09-01)・`--release`。所要は約 2.4 秒。

#### 82.15.2 候補ごと・拒否要素ごとの結果

`err/閾値` は 1 以上で拒否。`sv` = `|s − v|/閾値`、`slack` = `bound·slack/閾値`。種別の列は **その要素の上界に占める割合**（`Σ|c|·内訳 / bound`）。右 4 列は、その項を 0 にして計算し直したときの `err/閾値`（`total`・`round`・`libm`〈ulp と剰余の両方〉・`only_total`）。

| 候補 | 拒否要素 | base | sv | slack | total | round | const | libm_ulp | libm_rem | no_total | no_round | no_libm | only_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CEWO-smooth・C=1000・余裕 10・上流 `2^0` | `g`（seed 1） | 1.9807 | 0.0271 | 0.0074 | 99.71% | 0.25% | 0.01% | 0.03% | 0.00% | 0.0328 | 1.9758 | 1.9800 | 1.9405 |
| 同上 | `x`（seed 1・対角） | 2.7185 | 0.0369 | 0.0102 | 99.71% | 0.26% | 0.00% | 0.03% | 0.00% | 0.0447 | 2.7116 | 2.7176 | 2.6636 |
| 既定 CE・C=2100・余裕 10・上流 `2^0` | `g`（seed 1） | 2.8563 | 0.0462 | 0.0223 | 99.83% | 0.14% | 0.00% | 0.03% | 0.00% | 0.0510 | 2.8524 | 2.8554 | 2.7830 |
| 同上 | `x`（seed 1・対角） | 2.5998 | 0.0421 | 0.0203 | 99.82% | 0.15% | 0.00% | 0.03% | 0.00% | 0.0468 | 2.5959 | 2.5990 | 2.5327 |
| Triplet d=64・r=1e-1・p=3・swap なし | `x`（出力 0・wrt 0・i 0・seed 0） | 1.1159 | 0.0204 | 0.0011 | 71.49% | 10.30% | 0.55% | 17.64% | 0.02% | 0.3326 | 1.0031 | 0.9225 | 0.7824 |
| Triplet d=64・r=1e-6・p=10・swap なし | `x`（出力 0・wrt 0・i 0・seed 0） | 7.2704 | 0.0000 | 0.0074 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 2.0341 | 6.5449 | 5.9807 | 5.2303 |
| 同上 | 同（出力 0・wrt 1・i 0・seed 0） | 4.8469 | 0.0000 | 0.0049 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 1.3560 | 4.3632 | 3.9871 | 3.4869 |
| 同上 | 同（出力 0・wrt 2・i 0・seed 0） | 2.4234 | 0.0000 | 0.0024 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 0.6780 | 2.1816 | 1.9936 | 1.7434 |
| 同上 | 同（出力 1・wrt 0・i 0・seed 0） | 4.8468 | 0.0000 | 0.0048 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 1.3560 | 4.3632 | 3.9871 | 3.4869 |
| 同上 | 同（出力 1・wrt 1・i 0・seed 0） | 4.8468 | 0.0000 | 0.0048 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 1.3560 | 4.3632 | 3.9871 | 3.4869 |
| 同上 | 同（出力 2・wrt 0・i 0・seed 0） | 2.4234 | 0.0000 | 0.0024 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 0.6780 | 2.1816 | 1.9935 | 1.7434 |
| 同上 | 同（出力 2・wrt 2・i 0・seed 0） | 2.4234 | 0.0000 | 0.0024 | 72.01% | 9.97% | 0.28% | 17.73% | 0.01% | 0.6780 | 2.1816 | 1.9935 | 1.7434 |

`no_const`・`no_libm_ulp`・`no_libm_rem`・`no_slack`・`no_sv` を含む全列は `LINBD` 行に出る。候補ごとの最大 `err/閾値`（走査した全要素での最大。拒否数は括弧内）:

| シナリオ | CEWO-smooth C=1000（走査 2000 要素） | 既定 CE C=2100（4200） | Triplet p=3（37056） | Triplet p=10（37056） |
|---|---|---|---|---|
| base | 2.7185（2） | 2.8563（2） | 1.1159（1） | 7.2704（7） |
| no_total | 0.0447（0） | 0.0510（0） | 0.3326（0） | 2.0341（4） |
| no_round | 2.7116（2） | 2.8524（2） | 1.0031（1） | 6.5449（7） |
| no_const | 2.7185（2） | 2.8563（2） | 1.1098（1） | 7.2502（7） |
| no_libm_ulp | 2.7176（2） | 2.8554（2） | 0.9226（0） | 5.9815（7） |
| no_libm_rem | 2.7185（2） | 2.8563（2） | 1.1157（1） | 7.2695（7） |
| no_libm | 2.7176（2） | 2.8554（2） | 0.9225（0） | 5.9807（7） |
| no_slack | 2.7083（2） | 2.8340（2） | 1.1148（1） | 7.2630（7） |
| no_sv | 2.6816（2） | 2.8101（2） | 1.0955（1） | 7.2704（7） |
| only_total（`Total` 単独） | 2.6636（2） | 2.7830（2） | 0.7824（0） | 5.2303（7） |

CE の拒否は上表の 2 要素（seed 1 の `g` と対角）だけ。Triplet p=10 の拒否 7 要素は実際の二階が約 1e-15 以下（閾値は絶対救済の 1e-5）の要素。走査した要素数は本計測の範囲（CE は `g` と対角のみ、Triplet は `g` と 9 ブロック）で、§82.11.3 の標本数とは数え方が違う。

#### 82.15.3 結論（事実）

- **CE の 2 候補（C=1000・2100）**: 拒否要素の上界の 99.7〜99.8% は `Total` の事象（`γ_{C−1}·Σ|v|`）で、`Total` を 0 にすると最大 `err/閾値` は 0.045〜0.051 まで下がり拒否は 0 になる。`Total` 以外の項（丸め・定数・libm・`|s − v|`・余裕係数）を 1 つずつ 0 にしても最大は 2.68〜2.86 のままで、拒否は 2 要素残る。**§82.11.3 の「和の誤差が支配的」は、この 2 候補で計測の裏付けが得られた。**
- **Triplet d=64・r=1e-1・p=3・swap なし（1.12）**: `Total` が上界の 71.5%。`Total` を 0 にすると 0.33（拒否 0）。ただし超過は 12% と小さく、libm の ulp 項を 0 にしても 0.9226（拒否 0）になる。丸めを 0 にしても 1.0031（拒否 1 のまま）。`Total` 単独は 0.78。上界の内訳は `Total` 71.5%・libm ulp 17.6%・丸め 10.3%・定数 0.6%・libm 剰余 0.02%。
- **Triplet d=64・r=1e-6・p=10・swap なし（flag 経路。7.27）**: `Total` が上界の 72.0%（`Total` 単独 5.23）だが、**`Total` を 0 にしても最大 2.03 で拒否は 4 要素残る**（拒否 7 要素の内訳は base 7.27 が 1 要素・4.85 が 3 要素・2.42 が 3 要素。`Total` を 0 にすると 7.27 → 2.03・4.85 → 1.36 の 4 要素は拒否のまま、2.42 → 0.68 の 3 要素は受理に変わる）。`Total` 以外の項（libm の ulp 17.7%・丸め 10.0%・定数 0.3%）だけで 1 を超える。libm の ulp 項を 0 にしても 5.98 で拒否は 7 要素のまま。
- どの候補でも、定数・libm の剰余・余裕係数 `(1 + 16·N·u)`・`|s − v|` が `err/閾値` に足す分はそれぞれ 0.05 以下（定数 ≤ 0.02、libm 剰余 ≤ 0.001、余裕係数 ≤ 0.0223〈CE C=2100〉、`|s − v|` ≤ 0.0462〈CE C=2100〉。上表の sv・slack 列と `no_*` 列）。

#### 82.15.4 #4132 の分岐に対する含意（方式は決めない）

所有者決定 3 の 2 分岐に対し、計測が示すこと:

- **CE の 2 候補**: 「和の誤差が支配的」の分岐に当たる。`Total` を 0 にすれば受理される一方、`Total` 以外の項は 1 つずつ 0 にしても最大が 2.68 以上のまま拒否が残るため、`Total` 以外の精密化は効かない。拒否 4 要素を受理に変えるには `Total` の寄与を 0.33〜0.49 倍以下に縮める必要がある（要素ごとに `(1 − Total 以外の合計) / Total 単独` で、g C=2100 が 0.33・x C=2100 が 0.37・g C=1000 が 0.49・x C=1000 が 0.36。表の値からの算術であり実測ではない）。
- **Triplet p=3（1.12）**: `Total` が支配的（71.5%）だが超過が小さく、`Total` を約 0.85 倍以下に縮める（`(1 − 0.33) / 0.78`。算術）か、libm の ulp 項を 0 にすれば（0.9226）受理側に入る。丸めの項は 0 にしても 1.0031 で足りない。どちらの分岐とも言い切れない境界の事例。
- **Triplet p=10（7.27）**: `Total` が最大の項（72.0%）だが、**`Total` を 0 にしても拒否が残る**。「和の誤差が支配的」だけでは説明がつかず、「ほかの項が支配的」の分岐（libm の ulp 項と演算の丸めが合計で 1 を超える）にも当たる。この候補は `Total` の精密化だけでは受理に変わらない（`Total` を完全に 0 にしても足りない）。

したがって結果は一様ではない: CE の 2 件は「契約維持で閉じる」候補、p=10 は「足し順に依らない精密化」の検討でも別の項（libm・丸め）が残る候補、p=3 はその中間。

推測（実測の裏付けなし）: `Total` の最悪値 `γ_{n−1}·Σ|v|` は `n` に比例し（C=2100 で `n−1` が約 2100）、CE の拒否要素の上界がほぼ `Total` だけで決まるのはこのため。足し順（pairwise 等）を仮定すれば `n` の依存は `log₂ n` 程度に落ちるが、所有者決定 1 のとおり足し順を仮定した上界は採らない前提で、ここでは算術の目安にとどめる。

決定は §82.15.6。

#### 82.15.5 切り替えが `cfg(test)` に閉じていること・未実測・変えていないもの

- 追加したものは `lin.rs` の `BD_*` 定数・`ABLATE_MASK`・`abl`・`BdAblate`・`lin_breakdown`・`LinArena::comps`／`set_comp`／`set_libm_comp` と各事象の生成点の `#[cfg(test)]` 文、`loss_class_tests.rs` の計測（`BdRow`・`ce_bd_rows`・`tri_bd_rows`・`lin_bound_breakdown_report`・`lin_bound_breakdown_for_followup_candidates_measurement`）。すべて `#[cfg(test)]` で、非テストビルドには存在しない。
- 確認: (1) `cargo clippy -p fandhe-ai-autodiff -- -D warnings`（`cfg(test)` なし）が警告なしで通る。(2) 変更前（`origin/main`）と変更後で `cargo rustc -p fandhe-ai-autodiff --release --lib -- --emit=asm -C debuginfo=0` のアセンブリを比べ、シンボルのハッシュを除いて**差分は panic 位置（行・列）を埋めた定数のみ**（差分行はすべて `.asciz` の位置データで、コードの差分は 0）。行番号がずれたことによる差である。
- 未実測: GPU（CUDA・Metal・ROCm）・aarch64 Linux・macOS。Linux x86_64 の値で代替しない。libm の精度（`LIBM_F32_MAX_ULP = 2`）は設計値のまま（実測ではない）。
- 不変: tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）・parity baseline・`STAGE_BOUND_GUARD`・`LIBM_F32_MAX_ULP`・`LIN_BUDGET`・`JUDGE_BUDGET`・判定・`entry_check_lin` と `Lin` の意味論・エラー文面・依存・公開 API・`docs/spec`・既存のテスト。

#### 82.15.6 決定（2026-11-08 所有者承認）

- 決定: `Lin::total` の和の誤差の見積り（順序に依らない最悪値 `k/(1−k)·Σ|v| + n·TINY`）は変えない。#4132 を閉じた（2026-11-08 所有者承認。記録: https://github.com/Fandhe-AI/fandhe-ai/issues/4132#issuecomment-6717005412 ）。
- 根拠（数値は §82.15.2・§82.15.3 を参照）:
  - CE の 2 件（CEWO-smooth C=1000・既定 CE C=2100）は、上界の 99.7〜99.8% が `Lin::total` である。受理に変えるには和の足し順の仮定が要る。子テープは CPU・CUDA・Metal・ROCm で走り足し順がバックエンドごとに違うため、足し順を仮定した見積りは採らない（2026-11-07 決定）。
  - Triplet d=64・r=1e-6・p=10 は、`Total` を 0 にしても 4 要素が拒否のまま（最大 2.0341）で、和の見積りの精密化では受理にならない（§82.15.4）。
  - Triplet d=64・p=3 だけが、順序に依らない精密化で受理に変わる余地のある境界の事例（1.1159）である。1 件のために判定の前提を変える価値は小さいと判断した。
  - 4 候補はいずれも「誤差が大きすぎるかもしれない」として拒否されているだけで、判定は安全側に倒れている（誤った値を受理しない）。
- 帰結:
  - #4094・#4096 の AC1（#4089 の候補の受理）の未達分（§82.11・§82.13 の訂正注記で #4132 に回したもの）は、この決定をもって受容する。
  - tolerance（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・`STAGE_BOUND_GUARD`・`LIBM_F32_MAX_ULP`・`LIN_POWF_Z_MAX`・`LIN_EXP_DELTA_MAX` は不変。判定のコードと `Lin` の意味論も変えない。
- 計測用の切り替え（`#[cfg(test)]`。82.15.1・82.15.5）と計測テスト（`#[ignore]`。`lin_bound_breakdown_for_followup_candidates_measurement`）は残す。再計測に使える。

## 83. 計測・設計記録（親 #4072。create_graph の総括判定の走査量の上限 `JUDGE_BUDGET` の見直し）

### 83.0 位置づけ

- 親 #4072 は、PR #3950 で走査量の数え方を「f32 で再現する 1 系統の内側ループの反復回数」に変えたため上限 `JUDGE_BUDGET = 2^27` が実質厳しくなった（WeightNorm で約 3.5 倍、SpectralNorm で約 2 倍）が、値と数え方を支える実測が無い（§79.6）、という前提に立つ。実測を根拠に値を見直すか、据え置く根拠を残すかを決める。
- 分担: #4085（本節 §83.1）は計測と記録だけ。`judge.rs` への定義の集約は #4086、値の見直しは #4087。本節は #4087 が使う材料を示すだけで、値の提案はしない。承認は #4072 の起票に書かれた範囲だけで、本節は上乗せしていない。

### 83.1 #4085: 総括判定の走査時間を上限ぎりぎりの入力で実測

- 位置づけ: 計測のみ。判定・`JUDGE_BUDGET`・`LIN_BUDGET`・`lin_group_cost`・走査量の式・拒否範囲は変えていない。本番コード（`#[cfg(test)]` の外）の差分は無い。
- 計測テスト（いずれも `#[ignore]`。通常の CI では走らない）:
  - `create_graph/cumulative_b.rs` の `tests::judge_budget_timing_cumulative`（Cumprod・Logcumsumexp）
  - `create_graph/scatter_reduce_prod.rs` の `tests::judge_budget_timing_scatter_prod`（scatter_reduce Prod。`whole_lane_bounds` と区間ごとの `judge_window` を含む `judge` 全体）
  - `create_graph/norm_reparam.rs` の `tests::judge_budget_timing_norm_rf`（LRN・WeightNorm〈`Rf`〉・SpectralNorm〈`Rf`〉）と `tests::judge_budget_timing_norm_lin`（WeightNorm〈`Lin`・疎モード〉・SpectralNorm〈`Lin`〉）
- 再実行: `cargo test -p fandhe-ai-autodiff --release --lib -- --ignored --nocapture --test-threads=1 judge_budget_timing`（stderr に `JUDGETIME` 行。全体で 1 分未満）。`Lin` の領域は thread-local なので `--test-threads=1` が要る。

#### 実行環境

| 項目 | 値 |
|------|----|
| CPU | 13th Gen Intel(R) Core(TM) i7-13700K（論理 10 コア・x86_64。計測は 1 スレッド） |
| OS | Linux 7.0.0-34-generic |
| rustc | 1.98.1 (48a229cea 2026-09-01) |
| ビルド | `cargo test --release`（ワークスペースは `[profile.dev]` のみ上書き。release は既定の opt-level 3・LTO なし）、`--test-threads=1` |
| 方法 | ウォームアップ 1 回の後 5 回計測の中央値（1 回が 6 s 超なら 3 回。今回は全て 5 回）。入力は決定的な LCG。境界は式から二分探索で求め、`cost ≤ 2^27 < cost(+1 単位)` をテスト内で assert |
| 注意 | 他の並列作業がある共有機で全体を 2 回走らせた。中央値は 2 回で 3% 以内（大半は 1% 以内）で一致した。表は 1 回目 |

#### 計測の方法（全走査の担保）

- 本番の判定は最初に拒否した要素で止まるため、上限ぎりぎりの時間が全走査の時間になるのは全要素が受理されるときだけである。そこで次の 2 通りで全走査させた。
  - Cumprod・Logcumsumexp・scatter Prod・LRN: 受理される入力を選び、本番の判定関数をそのまま呼んで `Ok`（全走査）を assert した（x は 1 近傍または [0.3, 1]、上流は正または小さな振幅）。
  - WeightNorm・SpectralNorm: 判定は検査を引数で受け取る。本番の検査（`entry_check`・`entry_check_lin`。`Lin::bound()` の係数列走査を含む）を各要素で実際に実行して結果を `black_box` で消費し、拒否しても `Ok` を返して全 seed を走査させた（PR #4112 のレビュー指摘〈Codex・P2〉で、当初の「何もしない検査」から変更。何もしない検査では本番の検査の計算が時間に入らず、最悪時間を過小評価していた）。本番の判定関数に通した受理／拒否は別に出した。
- 形は (a) 長い lane／区間／グループ 1 本、(b) 短い lane／区間／グループを多数並べて、同じ走査量の上限に合わせた。(b) の入力は、グループ・列が多い形では異なる入力を最大 256 種作って循環させた（判定は入力ごとに独立で全件を走査する）。
- 「二階要素数」は判定が検査する二階の要素数で、判定ごとの定義による（Cumprod・Logcumsumexp は lane あたり `2n²`、scatter Prod は区間あたり `2m²`、LRN は seed ごとの帯の内側の `x`・`up` の要素、WeightNorm は `(rest+1)·2·rest`、SpectralNorm は `2n²`）。

#### 表 1: `Rf` 系の判定の上限ぎりぎりの時間

| 判定 | 形 | 走査量 / 2^27 | 二階要素数 | 中央値 | ns/反復 | ns/要素 | 全走査の担保 |
|------|----|---:|---:|---:|---:|---:|------|
| Cumprod | (a) 1 lane・n=1652 | 0.9999 | 5.46M | 213 ms | 1.59 | 39.1 | 受理（本番の判定） |
| Cumprod | (b) 891 lane・n=64 | 0.9993 | 7.30M | 237 ms | 1.77 | 32.5 | 同 |
| Cumprod | (b) 54120 lane・n=8 | 1.0000 | 6.93M | 377 ms | 2.81 | 54.5 | 同 |
| Logcumsumexp | (a) 1 lane・n=1652 | 0.9999 | 5.46M | 217 ms | 1.61 | 39.7 | 同 |
| Logcumsumexp | (b) 891 lane・n=64 | 0.9993 | 7.30M | 240 ms | 1.79 | 32.9 | 同 |
| Logcumsumexp | (b) 54120 lane・n=8 | 1.0000 | 6.93M | 302 ms | 2.25 | 43.6 | 同 |
| scatter Prod | (a) 1 区間・m=1080 | 0.9992 | 2.33M | 58.8 ms | 0.44 | 25.2 | 同 |
| scatter Prod | (b) 346 区間・m=64 | 0.9992 | 2.83M | 68.3 ms | 0.51 | 24.1 | 同 |
| scatter Prod | (b) 17119 区間・m=8 | 1.0000 | 2.19M | 90.5 ms | 0.67 | 41.3 | 同 |
| LRN | (a) 79891 列・C=16・size=5 | 1.0000 | 15.8M | 264 ms | 1.97 | 16.7 | 受理（`lrn_col_judge`） |
| LRN | (b) 1 列・C=508・size=1017 | 0.9942 | 0.52M | 134 ms | 1.00 | 260 | 同 |
| WeightNorm（`Rf`） | (a) 1 グループ・rest=4376 | 0.9996 | 38.3M | 274 ms | 2.04 | 7.15 | 本番の検査を実行して消費（本番の判定は 0/1 受理） |
| WeightNorm（`Rf`） | (b) 288 グループ・rest=256 | 0.9987 | 37.9M | 276 ms | 2.06 | 7.28 | 同（本番の判定は 59/256 受理） |
| SpectralNorm（`Rf`） | 76×76（n=5776） | 0.9953 | 66.7M | 3366 ms（5 回: 3.11〜3.62 s） | 25.2 | 50.4 | 同（本番の判定は拒否） |

- LRN の入力は `alpha = size`・`k = 1`・`beta = 0.75`、x は [0.3, 1.0]（スケール指数 0・チャンク 0 個）。窓は `lrn_cgrad` と同じ組み立て（`size/2` 前・`(size-1)/2` 後）。(b) の C=508 は `size = 2C+1` で二重走査 `wr·wf` が効く形の境界。
- 走査量の境界は式から: Cumprod・Logcumsumexp の 1 lane は n=1652（既知の境界と一致）、scatter Prod の 1 区間は m=1080、WeightNorm の 1 グループは rest=4376（`wn_judge_cost(1, 4400)` は拒否という既知の事実と整合）、SpectralNorm は side=76。

#### 表 2: `Lin` 経路（別の予算 `LIN_BUDGET = 2^26`）

`Lin` の走査量の単位は `Rf` の 1 反復相当の見積り（`lin_group_cost`・`sn_lin_cost`）で、`ns/単位` はその単位 1 つ当たりの時間。「`Rf` の ns/反復」は同じ入力を `Rf`（本番の検査を実行）で回した 1 反復当たりの時間で、比が 1 を超える行は、見積りの単位が実際の時間より少ないことを示す。

| 判定 | 幅・形 | グループ数 | 単位 / `LIN_BUDGET` | 中央値 | ns/単位 | `Rf` の ns/反復 | 比 | 本番の検査 |
|------|--------|---:|---:|---:|---:|---:|---:|------|
| WeightNorm（`Lin`・疎モード） | rest=8 | 1613 | 0.9999 | 168 ms | 2.50 | 4.00 | 0.63 | 256/256 受理 |
| WeightNorm（`Lin`・疎モード） | rest=32 | 238 | 0.9987 | 82.2 ms | 1.23 | 2.78 | 0.44 | 238/238 受理 |
| WeightNorm（`Lin`・疎モード） | rest=128 | 22 | 0.9735 | 138 ms | 2.11 | 2.13 | 0.99 | 22/22 受理 |
| SpectralNorm（`Lin`） | 8×59（n=472） | - | 0.9959 | 464 ms | 6.95 | 15.05 | 0.46 | 拒否 |
| SpectralNorm（`Lin`） | 21×21（n=441） | - | 0.8694 | 379 ms | 6.50 | 19.88 | 0.33 | 拒否 |

- WeightNorm の `groups` は `LIN_BUDGET / lin_group_cost(rest)`（`wn_use_lin(groups, rest)` が真、`groups+1` が偽になることを assert）。SpectralNorm の n=472 は `sn_use_lin` が真になる最大の N（形は積で作れる 8×59 と 21×21）。
- 本番の検査の列は、入力が全件受理される行と、SpectralNorm のように拒否される行がある。拒否される行の本番の時間は、最初の拒否で止まるので表の時間より短い（本節では測っていない）。

#### 数え方の根拠の整理（実測から言えることだけ）

- 上限ぎりぎりの最悪の時間（全走査）は、`Rf` 系で 0.06〜3.4 s、`Lin` 経路で 0.08〜0.46 s。SpectralNorm（`Rf`）だけが 0.5 s を大きく超え 3.4 s（本番の検査を実行した場合。何もしない検査で測った当初の 0.30 s は過小評価で、約 11 倍）。それ以外は 0.5 s 未満。
- ns/反復は判定をまたいで 0.44〜25.2 の範囲（約 57 倍。SpectralNorm〈`Rf`〉の 25.2 が突出し、それ以外は 0.44〜2.81 で約 6.4 倍）、ns/要素は 7.2〜260（約 36 倍）。判定をまたいだ比較では、要素数より反復回数の方が時間とよく並ぶ。ただし二階要素数の定義が判定ごとに違う点に注意（LRN の (b) は seed ごとの二重走査が反復を占めるため ns/要素が大きく出る）。
- 同じ判定の形 (a)/(b) の差: Cumprod・Logcumsumexp は短い lane（n=8）で 1.4〜1.8 倍、scatter Prod は短い区間（m=8）で 1.5 倍、LRN は小さい窓で約 2 倍、WeightNorm（`Rf`）は 1.01 倍（形に依らない）。判定ごとの式の定数（lane・区間あたりの定数項）が、短い lane・区間の多い形で時間を押し上げている。
- `Lin` 経路: WeightNorm の疎モードは単位当たりの時間が幅で 1.23〜2.50 ns と動き、`Rf` 比は 0.44〜0.99（rest=128 でほぼ 1）。SpectralNorm は `Rf` 比が約 0.33〜0.46（`Rf` 側の 1 反復が 15〜20 ns と重いため。`Rf` の SpectralNorm の検査は 1 反復当たりの計算が大きい）。`sn_lin_cost` の doc コメントの注記（N=400 で約 3.5e7 ≒ `219·N²`）との対応は、注記を測ったときの構成を確認していないため判断しない。
- #4087 への材料（事実の提示に留める。値の提案はしない）: (1) 上限ぎりぎりの全走査の最悪時間は上のとおり（SpectralNorm〈`Rf`〉の 3.4 s を除き 0.5 s 未満）。 (2) 反復回数あたりの時間は判定ごとに最大約 57 倍の幅がある（SpectralNorm〈`Rf`〉を除くと約 6.4 倍）。 (3) Cumprod・Logcumsumexp・scatter Prod・LRN は、上限ぎりぎりの走査量で本番の判定が受理する入力を作れた。WeightNorm・SpectralNorm の本番の検査が拒否した入力は、拒否しても短絡させず全走査の時間を測ったもので、入力の性質による拒否であり走査量とは別。

#### GPU・スコープ外・未測定・変えていないもの

- GPU 実機は未実測（CPU の値で代替しない）。この計測は CPU の `create_graph` の総括判定（ホスト側の走査）だけを対象にしている。
- 未測定: LRN の NaN 列の走査（`lrn_col_scan`。`lrn_judge_cost(n_nan, c, win, 0)` で別に数える分）、`include_self = true` の scatter Prod、拒否される入力での本番の判定の時間（最初の拒否で止まる側）、他の CPU・OS。
- 変えていないもの: 判定、`JUDGE_BUDGET`、`LIN_BUDGET`、`lin_group_cost`、走査量の式、tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、既存の拒否プローブと正のプローブ、依存、公開 API、`docs/spec`。

### 83.2 #4086: JUDGE_BUDGET と judge_budget の judge.rs への集約

- 位置づけ: 定義の場所を移すだけ。値 `2^27`、比較 `cost <= JUDGE_BUDGET`、各族の走査量の式、拒否範囲、エラー文（`2^27` を含む全文）は変えていない。
- 変更: 定義を `create_graph/judge.rs` の 1 か所にした。
  - `cumulative_b.rs` は `JUDGE_BUDGET` の再エクスポートと、委譲だけの `judge_budget`（`。§64 参照` の注記を渡す）を持つ。
  - `norm_reparam.rs` は import と、委譲だけの `judge_budget`（注記なし）を持つ。
  - `scatter_reduce_prod.rs` は従来どおり `cumulative_b` の `judge_budget` を使う。
  - 委譲用の関数と再エクスポートを残したのは、既存の単体テスト（2 引数の呼び出しと `cumulative_b::JUDGE_BUDGET` の import）を変えないため。
  - 文面の `2^27` と値は、コンパイル時検査（`const _: () = assert!(JUDGE_BUDGET == 1 << 27)`）で結び付けた。
- §41・§64 との整合:
  - §64.2 の「上限の値は norm_reparam.rs と同じ `2^27`（ヘルパーは共有しない）」と §64.4 の「`JUDGE_BUDGET` は norm_reparam.rs と同値」は、並行する PR を独立にマージするための当時の制約で、設計上の不変条件ではない。§53〜§57 の loss 系・norm 系のヘルパーを §79 が `judge.rs` へ共通化したのと同じ扱いで、値が同じという事実は本節で 1 定義に置き換えた。§64 の本文は書き換えず、本節を参照先とする。
  - §41.11（族間の依存）: `judge.rs` は族ではなく総括判定の共通補助なので、scan 補助が他の族に依存しないという性質は変わらない。
  - §41.12（`check_structure_stages` と同型の総括判定）: 共通の上限は、この「同型」を計算量の側でも 1 つの定義で表すもので、整合する。
  - §74 の表の「`cumulative_b.rs` と共有」は、`judge.rs` の定義を `cumulative_b` 経由で使う形として引き続き正しい。
- `cumulative_b.rs` の「ヘルパーは共有しない」コメントは、計算量の上限については撤回した。第 2 軸の判定（`entry_check`・`host_ref_check` など）は族ごとに持つまま。
- #4087 への申し送り: 値を見直すときは `judge.rs` の定義 1 か所と、コンパイル時検査・エラー文の `2^27` を直せばよい。
- 変えていないもの: 判定、`JUDGE_BUDGET` の値、`LIN_BUDGET`、走査量の式、拒否範囲（既存の拒否プローブと正のプローブは同じ結果）、tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、依存、公開 API、`docs/spec`。GPU 実機 parity は未実測のまま。

### 83.3 #4087: JUDGE_BUDGET の値の判断（2^27 に据え置き）

- 位置づけ: 判断の記録。`JUDGE_BUDGET = 2^27`・走査量の数え方（f32 再現 1 系統の内側ループの反復回数）・判定・拒否範囲・エラー文は変えていない。コードの差分は `judge.rs` のコメントだけ。承認は #4072 の起票に書かれた範囲だけで、本節は上乗せしていない。
- 判断: 値 `2^27` と反復回数で数える方式を据え置く。実測が値の変更を支えないため、実測の無い変更はしない。

#### 根拠

1. 最悪時間を縛っているのは SpectralNorm（`Rf`）だけである。上限ぎりぎりの全走査は、SpectralNorm（`Rf`・76×76）が 3.1〜3.4 s、それ以外の族は 0.5 s 未満（§83.1 表 1）。上げればこの最悪時間はさらに伸びる（向きのみ。上げた値での時間は測っていないので数値は書かない）。
2. 1 つの定数では時間を均一に縛れない。1 反復あたりの時間は族で最大約 57 倍（SpectralNorm〈`Rf`〉を除くと約 6.4 倍）違う。反復回数に掛かる 1 つの値を動かしても族ごとの偏りは解消しない。族ごとの上限や時間で重み付けした数え方は別の設計になり、本イシューの範囲外とする。
3. 上げても受理は増えない見込みが高い。§83.1 表 1 の上限ぎりぎりの入力で、本番の判定は SpectralNorm（`Rf`）が拒否、WeightNorm（`Rf`・1 グループ・rest=4376）が 0/1 受理だった。つまり走査量とは別の判定（`sn_judge` の拒否など）で落ちている。§81.2 で走査量により拒否された SpectralNorm の `[64,96]`（N=6144）も、同じ範囲では `sn_judge`・`shadow_check` の両方が拒否している。現在のコードで上限を上げた場合の受理数は再測定していない（見込みであり実測ではない）。
4. 下げると拒否範囲が広がる。SpectralNorm 以外の族は 0.5 s 未満で、下げる理由になる実測も無い。
5. 元の問題（WeightNorm が厳しい）は別の経路で和らいでいる。#4082（§80.5）で、WeightNorm の `Lin` は幅 128 まで別の予算 `LIN_BUDGET` の範囲で使われる。`Lin` 経路の全走査は 0.08〜0.46 s（§83.1 表 2）。#4082（PR #4110）は #4085（PR #4112）より前にマージ済みなので、表 2 が「#4074 の後の `Lin` 経路の再計測」にあたる。
6. 数え方は反復回数のまま。§83.1 の族をまたいだ比較で、時間は要素数より反復回数の方とよく並んだ。
7. ゲートの順序（`norm_reparam.rs`）: WeightNorm は `wn_use_lin` の後に `judge_budget(wn_judge_cost(..))`、SpectralNorm は `judge_budget(sn_judge_cost(..))` の後に `sn_use_lin`。つまり `JUDGE_BUDGET` は `Lin` を選ぶ入力にも `Rf` の式で掛かる。ただし `Lin` を選ぶ範囲の `Rf` 換算は上限より十分小さい（WeightNorm の `Lin` 行は `Rf` 換算で 2^27 の 0.008〜0.019 倍、SpectralNorm は N ≤ 472 で `sn_judge_cost` が約 9.0e5）ので、`Lin` を選ぶ入力が `JUDGE_BUDGET` で落ちることはない。

#### 再実測（現在の HEAD）

- 再実行: `cargo test -p fandhe-ai-autodiff --release --lib -- --ignored --nocapture --test-threads=1 judge_budget_timing`（4 本とも ok）。§83.1 と同じ機種・設定（i7-13700K・Linux 7.0.0-34-generic・rustc 1.98.1・`--release`・1 スレッド・5 回中央値。計測日 2026-11-06）。
- 結果: §83.1 の表と大半が 1% 以内で一致。差があった行は SpectralNorm（`Rf`）の 3074 ms（§83.1 は 3366 ms、共有機の負荷差と推定）、LRN (b) の 142.7 ms（同 134 ms）、WeightNorm（`Lin`）rest=8 の `Rf` 側 4.08 ns（同 4.00 ns）。結論は変わらない。
- 未再測: SpectralNorm の `[64,96]` 行の公開経路の結果（本節では測っていない。§81.2 の記録を引くのみ）。

#### 検討して採らなかった代替案

- (a) 2^28 などへ上げる: SpectralNorm（`Rf`）の最悪時間が伸び、受理は増えない見込み。新しい値で実測していない。
- (b) 下げる: 拒否範囲が広がる。
- (c) 族ごとの上限、時間で重み付けした数え方: 別の設計になり範囲外。

#### 値を変える場合の影響範囲（参考）

`judge.rs` の定数・コンパイル時検査・エラー文の `2^27`、`cumulative_b.rs` の境界テスト（1 lane の長さ 1652／1653 と `assert_eq!(n_single, 1652)`）、`scatter_reduce_prod.rs` の境界（m=1080）、`norm_reparam.rs` の拒否プローブ（`wn_judge_cost(1, 4400)`・`sn_judge_cost(6000)`）と境界（rest=4376・side=76）、§64.2 の拒否範囲の契約、§81.2 の「約 5.79k 要素を超えると拒否」、`docs/README.md` の記述。

#### 拒否範囲・境界テスト

- 拒否範囲は変わらない。既存の拒否プローブと正のプローブの結果も同じ。
- 境界テスト（`judge_budget(JUDGE_BUDGET)` が通り `JUDGE_BUDGET + 1` が拒否。Cumprod・Logcumsumexp の 1 lane 長さ 1652／1653 を含む）は変更なしで通る。

#### GPU・スコープ外・未測定・変えていないもの

- GPU 実機は未実測（CPU の値で代替しない）。
- 未測定: 他の CPU・OS、上げた値での時間。
- 後続の候補（未起票。起票は所有者の承認後）: 族ごとの上限、時間で重み付けした数え方、SpectralNorm（`Rf`）の 1 反復あたりの時間（約 23〜25 ns）の削減。
- 変えていないもの: `JUDGE_BUDGET`、`LIN_BUDGET`、走査量の式、判定、tolerance 定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）、parity baseline、`STAGE_BOUND_GUARD`、依存、公開 API、`docs/spec`。
