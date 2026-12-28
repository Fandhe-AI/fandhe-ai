//! 動的テープ式の自動微分エンジン。
//!
//! `tensor-core` が定義するテンソル型・演算グラフの上に、順伝播で実行した演算を動的テープへ記録し
//! 逆伝播で勾配を計算する（REQ-1 v2）。互換 API 層（`compat::array`／`compat::Sequential` 等。REQ-9）は
//! このテープ機構を薄くラップして呼び出す。互換 API 層固有のロジック（numpy/Keras 慣習の入出力変換）は
//! `compat` モジュールに閉じ込め、コア（`tape`/`var`/`nn`）側へは互換慣習を一切漏らさない
//! （依存方向は `compat` → `nn`/`var`/`tape` の一方向で、逆方向の `use` はない）。
//!
//! **`compat` の移設**: 唯一のサポート対象実装は `fandhe_ai::compat`（`facade` クレート）にある
//! （compat 公開面を composition root と同じ `facade` クレートへ一本化するサポート境界。
//! `docs/compat-api-scope.md`「サポート境界」節・
//! `docs/spec/archive/04-requirements.pre-behavior.md:209-210` 参照）。
//! 本クレートの `compat` モジュール（`pub mod compat`・非推奨シム）は、既存の
//! `fandhe_ai_autodiff::compat::{array, Sequential, SequentialVars}` 利用コードのソース互換性を保つ
//! ために旧実装を複製して残したもの（詳細は `crates/autodiff/src/compat/mod.rs` モジュール doc 参照）。
//! 本クレートは compat 層が依拠する `Tape`/`Var`/`nn`（`Module`・`Linear`・`activation` 等）を `pub` API として
//! 提供し続ける内部クレートである（利用者が `autodiff` を直接使うことはサポート対象外。同ドキュメント参照）。
//!
//! **構成**:
//! - テープ構造（`Tape`/`TapeId`/`NodeId`）と forward 演算群（`Var::matmul`/`add`/`mul`/`relu`/`exp`/`tanh`/
//!   `sum`/`max`/`mse_loss` 等）の値計算・ノード記録。`Op`（`tape.rs`・非公開）が各演算の入力 `NodeId` を
//!   保持するため、発生順に記録されたノード列を逆走査できる（`docs/public-api-design.md` §3）。
//! - 各演算の勾配関数（VJP: vector-Jacobian product）と `Op` 単位のディスパッチ入口 `vjp()`（`grad.rs`・
//!   非公開）。数値微分との突合テストは `grad.rs` 内のユニットテストに含む。
//! - 勾配伝播 API（`Tape::backward`・`Gradients`。`backward.rs`）。テープを発生順とは逆順に走査して
//!   `grad::vjp()` を呼び、複数経路から同一ノードへ流入する勾配を合算する。合成関数 end-to-end 勾配の検証は
//!   `tests/backward.rs`、PoC-v2-2 の確定ケース（2 層 MLP grad check・50 step SGD 学習の決定性）の再現は
//!   `tests/poc_v2_2_parity.rs`（PoC evidence は `docs/spec/03-poc/poc-v2-2-autodiff/evidence/`）。
//! - 活性化関数プリミティブ `Var::sigmoid`（`var.rs`・`Op::Sigmoid`・VJP は `grad.rs`）と、互換 API 層が積む
//!   薄いレイヤー実装群の入口 `nn`（`nn::activation`。ReLU/Sigmoid/Tanh）。
//! - `Var::mse_loss_with`/[`Reduction`]（mean/sum 縮約）と `nn::loss::MseLoss`（薄いラッパー）。`Var::mse_loss` は
//!   `mse_loss_with(target, Reduction::Mean)` への委譲。
//! - CrossEntropy 損失（log-sum-exp 安定化・クラス次元指定）。`Var::cross_entropy_loss`（`var.rs`・
//!   `Op::CrossEntropyLoss`）は log-softmax → NLL を個別オペ合成せず `MseLoss` と同じ 1 個の融合オペで、VJP
//!   （`grad.rs`）は解析形 `softmax(x) − onehot(t)` で閉じる。`nn::loss::CrossEntropyLoss` はその薄い
//!   ラッパー。`Reduction`（`Mean`/`Sum`）は `var.rs` の定義を `nn::loss` から再利用する。
//! - optimizer `optim::Sgd`/`optim::SgdConfig`（momentum・dampening・weight decay・nesterov 対応。PyTorch
//!   `torch.optim.SGD` 準拠）。`nn`（`Tape`/`Var` に直接依存する層プリミティブ）とは別モジュール（`optim/mod.rs` 参照）。
//! - `nn` モジュール（`Linear` 等、自作 NN モジュール）。`Tape`/`Var` に直接依存する自作コア側の部品で、
//!   互換 API 層とは区別される（`nn/mod.rs` の境界説明を参照）。上記「互換レイヤ固有のロジックを持ち込まない」
//!   方針は `compat` 層本体を指しており、`nn` には適用されない。共通 `nn::Module` trait（`nn/module.rs`）は
//!   `Linear`・活性化関数（ReLU・Sigmoid・Tanh）を均一に扱う。
//!
//! forward の値計算は `backend-cpu`（TASK-1.6・#20 以降）が完成するまでの暫定参照実装（`eval.rs`、非公開）で行い、
//! TASK-1.9（バックエンド抽象層への接続）で backend 経由の実行に差し替える（PoC-v2-2 と同じ構成）。
//! `grad.rs`・`backward.rs` も同じ `eval.rs` のヘルパーを再利用するため、差し替えの影響範囲は
//! forward/backward 双方でこの 1 ファイルに閉じる。

//! #1047（親 #1043「カーネル融合・autodiff 実行モデルの強化」）で
//! view 系ノード `Var::reshape`/`Var::transpose`（`tape::Op::Reshape`/
//! `Op::Transpose`）を追加した。`push_eager`/`push_lazy` に続く第 3 の
//! 登録経路 `Tape::push_view` はホスト値を一切保持せず、backward 時
//! （または後続の実体化要求時）に入力ノードから `tape::resolve_view`
//! で再導出する（burn-autodiff の `MemoryBound { retro_forward }` 相当。
//! `tensor-core::Tensor::reshape`/`transpose` の zero-copy 性質（`Arc`
//! 共有）を利用するため中間バッファを一切確保しない。設計判断・メモリ
//! 実測は `docs/autodiff-view-recompute-decision.md` を参照）。
//! elementwise 5 演算の融合連鎖には参加しない融合境界ノードであり、
//! これは `docs/kernel-fusion.md` が既に確定させた「transpose を挟む
//! 連鎖は融合しない」方針と整合する。

//! イシュー #1624 で activation checkpointing（`torch.utils.checkpoint`
//! 相当）を追加した。`Tape::checkpoint`（閉包版）／`Var::checkpoint_from`
//! （低儀式版。facade からはこちらのみ既存の `Var` 再エクスポート経由で
//! 到達可能）が区間内の再計算可能ノード（`Op::MatMul`／`Sigmoid`／
//! `Sum`／`Max`。`Op::is_checkpoint_eligible()`）の forward 値を解放し、
//! 上記 view 系ノードの `resolve_view` 機構を一般化した `tape::
//! recompute_value`／`recompute_fallible`／`recompute_infallible` が
//! backward 時に再導出する。設計判断・実装記録は `docs/
//! autodiff-checkpoint-design.md` を参照。
//! #1597 で同じ `push_view`／`resolve_view` 骨格を任意軸並べ替え・
//! ブロードキャストへ一般化した `Var::permute`（`tape::Op::Permute`。
//! zero-copy）・`Var::broadcast_to`／`expand`（`tape::Op::BroadcastTo`。
//! forward は stride 0 view で zero-copy だが VJP は `Op::Add`/`Op::Mul`
//! の暗黙ブロードキャストと同じ `reduce_to_shape` 縮約を使うため勾配
//! バッファを確保する）を追加した。`Var::squeeze`／`unsqueeze`／
//! `flatten` は新規 `Op` を持たず `Var::reshape` へ委譲する（案 A
//! 制約を継承。`docs/autodiff-view-recompute-decision.md` §5 が予告
//! した拡張）。

//! イシュー #1620 で `Var::einsum`（PyTorch `torch.einsum`／TF
//! `tf.einsum` 相当の汎用縮約記法）を追加した。新規カーネルは追加せず、
//! 既存の `Var::matmul`（GEMM）・`sum`（縮約）・`permute`／`reshape`
//! （view）・`mul`（broadcast 乗算）への分解（`einsum` モジュール）
//! として実装しているため、VJP は分解先各演算の VJP 合成として自動的
//! に成立する（`einsum` 専用の VJP は `grad.rs` に追加していない）。
//! 分解の前段で `permute` 後の非 contiguous view を明示実体化する
//! eager ノード `Var::contiguous`（`pub(crate)`。`tape::Op::Contiguous`）
//! も新設した。受理範囲（batch 添字を伴う縮約は rank≥3 `matmul`
//! 〈#1600〉未実装のため拒否等）・分解アルゴリズムは `einsum` モジュール
//! doc を参照。

//! イシュー #1946（親 #1944・設計確定は兄弟 #1945）でユーザー定義
//! forward／backward プラグイン機構（案 B。`Op` enum への trait object
//! variant）を追加した。[`CustomFunction`]（`custom.rs`）を実装し
//! `Tape::custom` へ渡すことで、組み込み演算では表現できない独自の
//! 勾配（straight-through estimator・gradient reversal 等）をグラフへ
//! 登録できる。facade（唯一のサポート対象公開面）へはイシュー #2549
//! （`docs/autodiff-custom-function-decision.md` §16.1）で
//! `fandhe_ai::CustomFunction` の再エクスポートと facade `Tape::custom`
//! の薄い委譲として公開済み（`Var::custom` は設けない）。

//! イシュー #2141（親 #2131）で bool を返す比較 6 種
//! （`gt_bool`／`ge_bool`／`lt_bool`／`le_bool`／`eq_bool`／`ne_bool`）・
//! logical 3 種（`logical_and`／`logical_or`／`logical_not`）・
//! `masked_select` を [`bool_ops`] へ追加した。いずれも非微分・tape
//! 非記録の自由関数で、比較 6 種と `masked_select` は #2510 で `Var` の
//! 委譲メソッドとして、logical 3 種は #2596 で facade 直下の委譲関数として
//! facade 公開済み。自由関数モジュール自体は再エクスポートしない（`docs/autodiff-bool-ops-exposure-decision.md`・
//! モジュール doc 参照）。

//! イシュー #2195（親 #2142「f64 autograd の最小集合」の第 1 段）で
//! `f32` の `Tape`/`Var` とは完全に独立した f64 専用グラフ
//! [`f64_autograd::TapeF64`]/[`f64_autograd::VarF64`] を追加した。
//! elementwise 4 演算（add・mul・div・pow）の forward と VJP・1 step
//! backward を持つ（`add`/`mul` は `Tape::typed_ops_f64` が `Some`
//! ならネイティブ実装へ委譲し `None`/`Unsupported` ならホスト参照実装
//! へフォールバック、`div`/`pow` は常にホスト参照実装）。`Var`
//! （本ファイル既存の f32 版）へ inherent メソッドは追加せず、facade も
//! 再エクスポートしない（facade は #2599 で同名の newtype を承認形 D-2
//! として別途公開。`docs/autodiff-var-dtype-multiplexing-design.md`
//! §4.1・§10.1。設計判断・バックエンド別 dispatch 表は
//! `f64_autograd` モジュール doc・同 doc §13 を参照）。

//! イシュー #2144（親 #2131）で `tril`／`triu`／`diag`／`trace`／
//! `outer`／`dot` の 6 種形状・行列演算を [`matrix_ops`] へ追加した。
//! [`bool_ops`]／[`rearrange_ops`] と同じく非公開の自由関数群（`Var`
//! への inherent メソッドではない）で、facade 公開は承認待ちのため
//! 意図的に再エクスポートしない（`docs/autodiff-matrix-ops-decision.md`・
//! モジュール doc 参照）。

//! イシュー #2146（親 #2131）で `mish`／`hardtanh`／`relu6`／`prelu`／
//! `glu` の 5 活性化演算を [`activation_ops`] へ追加した。facade へは #2516 で
//! `Var` の委譲メソッドとして公開済み（モジュール自体は意図的に再エクスポート
//! しない。`compat::Sequential::add_*` は #2529 で公開済み。
//! `docs/autodiff-activation-ops-decision.md`・モジュール doc 参照）。

//! イシュー #2649（親 #2648）で `selu`／`celu`／`softsign`／`hardsigmoid`／
//! `log_sigmoid` の 5 活性化演算を [`activation_scalar_ops`] へ追加した
//! （`ScalarUnaryOp` 5 variant への薄い委譲・新規 `Op` ゼロ）。facade 公開は
//! 承認依頼 #2677 の承認待ちで保留（公開は #2678・#2679。
//! `docs/autodiff-activation-scalar-ops-decision.md`）。
//!
//! **#2678 の更新**: 下の各モジュール記述にある「facade への公開は保留」のうち、承認形の `Var` 委譲メソッド・facade `Tape` のメソッド・
//! 型のルート再エクスポート（`StftOptions`・`IstftOptions`・`MeshgridIndexing` は本クレートのルートから中継）は #2678 で公開済み。保留を維持したのは
//! 損失 3 本・`anomaly` 系・3D プーリング等（`gradcheck` 系は #2847 で `Tape::gradcheck` と型 2 つのみ公開）（`docs/compat-api-scope.md` §5.1・§5 の適用記録〈#2678〉）。
//! このうち損失 3 本（`hinge_embedding_loss`・`soft_margin_loss`・`multilabel_margin_loss`）は #2602 のマージ後に #2677 で `Var` の 1 行委譲メソッドとして公開した
//! （オプション型を取る損失 5 本とオプション型 5 つは保留のまま）。

//! イシュー #2147（親 #2131）で `prod`／`logsumexp`／`any`／`all`／
//! `norm_p`（p-ノルム）の 5 縮約を [`reduce_ops`] へ追加した。
//! #2514（ルート #2499 の一括承認）で `Var` の 1 行委譲メソッドとして
//! facade へ公開済み（モジュール自体は再エクスポートしない。
//! `docs/autodiff-reduce-ops-decision.md`・モジュール doc 参照）。

//! イシュー #2149（親 #2131）で、[`crate::var::Var::einsum`] が
//! rank≥3 `matmul`（#1600 未実装）を理由に拒否していた batch 添字
//! （両オペランドと出力に共通する添字。例 `"bij,bjk->bik"`）を伴う
//! 2 項縮約を、その後実装済みの rank≥3 `Var::matmul`（イシュー
//! #1715）へ分解する経路として `crate::einsum` 内に実装した。
//! 当初は承認待ちのため内部クレート限定の到達入口 [`einsum_batch`]
//! だけを公開していたが、イシュー #2517 で `Var::einsum` 自体が
//! batch 添字付き縮約を受理するよう拡張され facade へ公開された
//! （`docs/autodiff-einsum-batch-decision.md` §11）。[`einsum_batch`]
//! は公開済み 0.10.0 互換の同一挙動の薄い委譲として維持する。

//! イシュー #2153（親 #2131）で、`Var::topk`（`sorted=True` 固定・
//! 非負 `dim` のみ）・`Var::unique`（`dim`／`return_inverse`／
//! `return_counts` 非対応）のオプション拡張（`sorted=false`・負
//! `dim`・unique の `dim` 指定・`return_inverse`・`return_counts`・
//! `unique_consecutive`）を [`topk_unique_ops`] へ追加した。イシュー #2519 で
//! `Var::topk_with_options`／`unique_with_options`／`unique_consecutive` の
//! 1 行委譲メソッドとして facade へ公開済み（入出力型 `TopkOptions`／
//! `UniqueOptions`／`UniqueOutput` はルートから再エクスポート。モジュール自体は
//! facade へ再エクスポートしない。`docs/autodiff-topk-unique-ops-decision.md` §6）。

//! イシュー #2154（親 #2131）で `amax`／`amin`（PyTorch `torch.amax`／
//! `amin` 相当。タイに勾配を均等分配する VJP）を [`extremum_ops`] へ
//! 追加した。既存 `Var::max`／`min`／`max_dims`（先勝ち決定的方式。
//! イシュー #1718 で出荷済み挙動として維持を確定）とは独立の `Op`
//! （`tape::Op::Amax`／`Amin`）・VJP として実装し、既存経路の勾配値は
//! 変えない。#2514（ルート #2499 の一括承認）で `Var::amax`／`amin` の
//! 1 行委譲メソッドとして facade へ公開済み（モジュール自体は再エクスポート
//! しない。`docs/autodiff-amax-grad-distribution-decision.md`・モジュール
//! doc 参照）。

pub mod activation_ops;
pub mod activation_scalar_ops;
mod adaptive_max_pool_ops;
pub mod anomaly;
mod attention;
mod backward;
#[doc(hidden)]
pub mod backward_breakdown;
#[cfg(test)]
mod backward_breakdown_tests;
#[cfg(test)]
mod backward_skip_out_value_tests;
pub mod binning_ops;
pub mod bool_ops;
pub mod compat;
#[cfg(test)]
mod conv1d_relu_masked_max_tests;
pub mod conv3d_ops;
#[doc(hidden)]
pub mod conv_backward_resident;
#[doc(hidden)]
pub mod conv_forward_resident;
mod conv_pool_backward_defer;
mod conv_pool_forward_defer;
// conv1d→relu→マスク加算→max の内部融合 Op の入口と診断（facade へは再公開しない）。
#[doc(hidden)]
pub mod conv_pool_fused;
#[cfg(test)]
mod conv_pool_fused_tests;
mod create_graph;
mod create_graph_norm;
pub mod cumulative_ops;
mod custom;
mod default_ops;
pub mod determinism;
#[doc(hidden)]
pub mod eager_release;
mod einsum;
pub mod einsum_batch;
mod error;
mod eval;
pub mod extremum_ops;
mod fused_fill_max;
mod fused_max;
// f64 テープの `create_graph`（`TapeF64::backward_create_graph`。イシュー #3785・#3786。設計記録
// `docs/autodiff-functional-transforms-design.md` §37・§38）は facade へ公開済み。`TapeF64::jvp`／`jacfwd`
// （#3787・同 §39）は内部クレート限定で、facade 公開は #3788。
pub mod f64_autograd;
pub mod fft_ops;
pub mod indexed_update_ops;
// LLM 推論向け自己回帰生成ループ（イシュー #2191。`nn` とは別の推論
// ループ層のためトップレベルに置く。`activation_ops`／
// `topk_unique_ops` と同型）。facade（`fandhe_ai::inference`）へはイシュー
// #2575 で純再エクスポートとして公開済み（`docs/facade-generate-decision.md`）。
pub mod generate;
// DDP 初期形のホスト側 collective のトランスポート・ランク発見（イシュー #3144。std::net のみ）。
// facade 公開は #3147。`docs/facade-distributed-host-collective-decision.md`。
pub mod distributed;
mod grad;
mod hooks;
pub mod indexing_ops;
// ヤコビアン・ヘッセ行列（`jacobian`・`hessian`。イシュー #2670）。既存の `Tape::backward`／
// `backward_create_graph` の要素ごとの繰り返しのみで、新規 Op・VJP はない。facade への公開は
// 保留（承認依頼 #2677・公開 #2678。`docs/autodiff-jacobian-hessian-gradcheck-decision.md`）。
pub mod jacobian_ops;
// 有限差分との勾配突合（`gradcheck`）と非有限値を生んだ Op の検出（`anomaly`。イシュー
// #2671）。既存 `jacobian_ops::jacobian`／`Tape::backward` の合成のみで、新規 Op・VJP・
// `AutodiffError` variant はない。facade へは `Tape::gradcheck`・`GradcheckOptions`・
// `GradcheckReport` のみ #2847 で公開（モジュール名・`anomaly` 系は保留。
// `docs/autodiff-jacobian-hessian-gradcheck-decision.md` §11・§12）。
pub mod gradcheck;
// 関数型 AD ラッパー（`vjp`・`hvp`・`vmap`。イシュー #2874・#2875・#2876。`jvp`／`jacfwd` は #2940 で
// 内部実装として追加し #2956 で facade 公開済み）。既存 `Tape::backward`／
// `backward_create_graph` と `mul`、`vmap` は `unbind`／`contiguous`／`stack` の合成のみで、
// 新規 Op・VJP・`AutodiffError` variant はない。facade への公開は保留
// （`docs/autodiff-functional-transforms-design.md` §5・§10）。
pub mod functional_ops;
mod layout;
pub mod linalg_ops;
pub mod loss_ops;
mod masked_fill_view;
// MatMul と elementwise 5 演算の opt-in 低精度 forward（イシュー #2628）。
// facade への公開は保留（承認依頼 #2677・公開 #2678。
// `docs/autodiff-low-precision-op-extension-decision.md`）。
pub mod low_precision_ops;
pub mod matrix_ops;
pub mod nn;
pub mod nonfinite_ops;
pub mod optim;
pub mod pad_ops;
// 3D プーリング 2 演算（`max_pool3d`・`avg_pool3d`。イシュー #2643）。`Var` の 1 行委譲メソッドとして
// #2850 で facade へ公開済み（モジュール自体は再エクスポートしない。autodiff 側の層 struct `nn::MaxPool3d`／
// `AvgPool3d` は #3027 で追加済みで、facade の `Sequential::add_max_pool3d`／`add_avg_pool3d` は #3028 で公開済み。
// `docs/autodiff-pool3d-ops-decision.md` §12・§13・§16）。
pub mod pool3d_ops;
// LPPool 3 演算（`lp_pool1d`／`lp_pool2d`／`lp_pool3d`。イシュー #3825）。`Var` の 1 行委譲メソッドとして
// facade から到達できる（モジュール自体・層型は再エクスポートしない。#3022）。
pub mod lp_pool_ops;
// 3D 適応プーリング 2 演算（`adaptive_avg_pool3d`・`adaptive_max_pool3d`。イシュー #3823）。`Var` の
// 1 行委譲メソッドとして facade から到達できる（モジュール自体は再エクスポートしない。層型・
// `Sequential::add_adaptive_*_pool3d` は #3824。`docs/autodiff-pool3d-ops-decision.md` §18・§21）。
pub mod adaptive_pool3d_ops;
// FractionalMaxPool2d／3d の 2 演算（`fractional_max_pool2d`・`fractional_max_pool3d`。イシュー #3826）。
// `Var` の 1 行委譲メソッドとして facade から到達できる（モジュール自体・標本を明示する
// `*_with_samples` は非公開で再エクスポートしない。層型・`Sequential::add_fractional_max_pool*` は
// #3827。`docs/autodiff-pool3d-ops-decision.md` §20・§24）。
mod fractional_max_pool_ops;
// ConvTranspose3d と MaxUnpool1d／2d／3d（`conv_transpose3d`・`max_unpool{1,2,3}d`。イシュー #2644）。
// `Var` の 1 行委譲メソッドとして #2850 で facade へ公開済み（モジュール自体は再エクスポートしない。
// autodiff 側の `nn::ConvTranspose3d` は #3031 で追加済み、facade 側の `Sequential::add_conv_transpose3d` は #3032 で公開済み（`nn::MaxUnpool{1,2,3}d` は #3035 で追加済み。facade 側は未公開）。
// `docs/autodiff-conv-transpose3d-max-unpool-decision.md` §12・§13・§16）。
pub mod conv_transpose3d_ops;
// Fold／Unfold（`fold`・`unfold`。イシュー #2645）。既存 `im2col`／`col2im` の再利用。`Var` の 1 行委譲
// メソッドとして #2851 で facade へ公開済み（モジュール自体は再エクスポートしない。autodiff 側の層 struct
// `nn::Fold`／`Unfold` は #3039 で追加済み・facade の `Sequential::add_fold`／`add_unfold` は公開済み。
// `docs/autodiff-fold-unfold-decision.md` §12・§13）。
pub mod fold_ops;
// LocalResponseNorm（`local_response_norm`。イシュー #2646）。`Var` の 1 行委譲メソッドとして #2851 で
// facade へ公開済み（モジュール自体は再エクスポートしない。autodiff 側の層 struct
// `nn::LocalResponseNorm` は #3043 で追加済み・`Sequential::add_local_response_norm` は #3044 で公開済み（weight_norm／spectral_norm の結線は `parametrize_weight_norm`／`parametrize_spectral_norm` で公開済み）。
// `docs/autodiff-lrn-weight-reparam-decision.md` §12・§13）。
pub mod lrn_ops;
pub mod max_unpool_ops;
pub mod rearrange_ops;
mod reduce_dims;
pub mod reduce_ops;
pub mod scalar_unary_ops;
// 形状演算 6 種（`unbind`・`movedim`・`swapaxes`・`tensor_split`・`meshgrid`・`rot90`。
// イシュー #2639）。既存 Op の合成のみ。facade への公開は保留（承認依頼 #2677・公開
// #2678。`docs/autodiff-shape-view-ops-decision.md`）。
pub mod shape_view_ops;
// Softmin・Tanhshrink・RReLU・Threshold（`softmin`・`tanhshrink`・`threshold`・`rrelu`・
// `rrelu_with_noise`。イシュー #2650）。既存 Op の合成のみ。facade への公開は保留（承認依頼
// #2677・公開 #2678・層化 #2679。`docs/autodiff-softmin-threshold-ops-decision.md`）。
pub mod softmin_threshold_ops;
// Hardshrink・Softshrink（`hardshrink`・`softshrink`。イシュー #3817・親 #3813）。既存 Op の合成のみ
// （新規 Op・カーネル・依存ゼロ）。`Var` 委譲メソッドと `Sequential::add_*` のみ facade 公開。
pub mod shrink_ops;
// Bilinear（`bilinear`。イシュー #3818・親 #3813）。既存 Op の合成のみ（新規 Op・カーネル・依存ゼロ）。
// `Var::bilinear` の委譲メソッドだけ facade 公開（層型 `nn::Bilinear` は autodiff 内部）。
pub mod bilinear_ops;
// CosineSimilarity・PairwiseDistance（`cosine_similarity`・`pairwise_distance`。イシュー #3821・親 #3813）。
// 新規 Op 2 種 + ホスト参照実装（`BackendOps`・カーネル・`unsafe`・依存ゼロ）。`Var` の委譲メソッドだけ
// facade 公開（本モジュール自体は再エクスポートしない。`docs/autodiff-similarity-distance-decision.md`）。
pub mod similarity_ops;
// pos_weight 付き BCEWithLogits・HingeEmbedding・SoftMargin・GaussianNLL（`bce_with_logits_loss_with`・
// `hinge_embedding_loss`・`soft_margin_loss`・`gaussian_nll_loss`。イシュー #2652）。新規 Op 4 種 +
// ホスト参照実装。`Var` の委譲メソッドとオプション型は #2677・#2854 で facade 公開済み（本モジュール自体は
// 再エクスポートしない。`docs/autodiff-elementwise-loss-ops-decision.md`）。
pub mod elementwise_loss_ops;
// MultiMargin・MultiLabelMargin・MultiLabelSoftMargin・sigmoid focal loss（`multi_margin_loss`・
// `multilabel_margin_loss`・`multilabel_soft_margin_loss`・`sigmoid_focal_loss`。イシュー #2653）。
// 新規 Op 4 種 + ホスト参照実装。`Var` の委譲メソッドとオプション型は #2677・#2854 で facade 公開済み
// （本モジュール自体は再エクスポートしない。`docs/autodiff-margin-focal-loss-ops-decision.md`）。
pub mod margin_focal_loss_ops;
// 結合 4 演算（`merge_concatenate`・`merge_add`・`merge_multiply`・`merge_average`。
// イシュー #2666）。既存 Op の合成のみ。facade への公開は保留（承認依頼 #2677・公開 #2679。
// `docs/facade-functional-api-decision.md` §17）。
pub mod merge_ops;
pub mod stat_reduce_ops;
mod tape;
// 記録と再生（段 2a）。診断入口だけを `#[doc(hidden)]` で公開し、facade では再公開しない。
mod replay;
#[doc(hidden)]
pub use replay::diag::{
    __RecordArgs, __RecordOutcome, __ReplayCounters, __ReplayLowering, __ReplayMasks,
    __ReplayPrefetch, __ReplayPrefetchCounters, __ReplayStep, __ReplayStepInput, __ReplaySubmit,
    __ReplayTrainer, __replay_nonfinite_gpu, __replay_prefetch, __replay_wait,
    __reset_replay_nonfinite, __set_replay_nonfinite_gpu, __set_replay_prefetch, __set_replay_wait,
};
// double-VJP 法の実現可能性検証テスト（イシュー #2880。テスト専用で本番公開面なし）。
#[cfg(test)]
mod double_vjp_feasibility_tests;
// `jvp`／`jacfwd` の受入テスト（イシュー #2940。テスト専用）。
#[cfg(test)]
mod conv1d_shared_contiguous_tests;
#[cfg(test)]
mod conv_saved_col_tests;
#[cfg(test)]
mod functional_ops_jvp_tests;
#[cfg(test)]
mod test_support;
// テンソル積・距離・外積 4 演算（`kron`・`tensordot`・`cdist`・`cross`。イシュー #2640）。
// 既存 Op の合成のみ。facade への公開は保留（承認依頼 #2677・公開 #2678。
// `docs/autodiff-tensor-product-ops-decision.md`）。
pub mod tensor_product_ops;
pub mod topk_unique_ops;
pub mod trig_ops;
mod var;
// 重み再パラメータ化（`weight_norm`・`norm_except_dim`・`spectral_norm`・`SpectralNormState`。
// イシュー #2646）。`weight_norm`／`spectral_norm` は `Var` の 1 行委譲メソッド、`SpectralNormState` は
// クレートルート再エクスポート 1 行として #2851 で facade へ公開済み（モジュール自体・`norm_except_dim` は
// 非公開のまま。層化・結線は `Sequential::parametrize_weight_norm`／`parametrize_spectral_norm` で公開済み。
// `docs/autodiff-lrn-weight-reparam-decision.md` §12・§13）。
pub mod weight_reparam_ops;

pub use backward::Gradients;
// 子テープ方式の高階微分（`create_graph`。イシュー #1942・設計
// `docs/autodiff-higher-order-grad-decision.md` §7〜§9）: `Tape::
// backward_create_graph`（`impl Tape` ブロック内で定義。`create_graph.rs`
// を参照）に加え、その戻り値型 `CreateGraphResult` を公開する。facade
// は `fandhe_ai::CreateGraphResult` として再エクスポート済み（#2545。
// 同 doc §17.2・§19。承認はルート #2499 の一括承認）。
pub use create_graph::CreateGraphResult;
// 微分可能な `jvp`（`jvp_create_graph`）の戻り値型（イシュー #3067・設計記録
// `docs/autodiff-functional-transforms-design.md` §31.1）。facade への公開は #3068 で扱う。
pub use custom::CustomFunction;
pub use error::AutodiffError;
pub use functional_ops::JvpCreateGraphResult;
pub use hooks::HookHandle;
pub use tape::{NodeId, Tape, TapeId};
// `manual_seed`（イシュー #1724）・`randn`／`rand`／`randint`（イシュー
// #1725）: PyTorch `torch.manual_seed`／`randn`／`rand`／`randint` 相当の
// プロセスグローバル決定的 RNG 契約とその消費側（乱数テンソル生成）。
// 実体は `tensor-core::rng`（本クレートの `nn::init::Xorshift64Star` が
// 委譲する共通コアと同じ場所）にあり、`autodiff` はここで素通しするのみ。
// `facade` がさらにこれを再委譲する（composition root。
// `docs/rng-global-contract-design.md`）。
// `bernoulli`／`multinomial`／`normal`・`Generator`（イシュー #2156）:
// PyTorch `torch.bernoulli`／`torch.multinomial`／`torch.normal`／
// `torch.Generator` 相当の確率分布サンプラーと、グローバル RNG 状態と
// 完全に独立した乱数源。同じく `tensor-core::rng` が実体で本クレートは
// 素通しするのみ。facade への再委譲はイシュー #2593 で承認形として
// 実施済み（`docs/rng-distributions-generator-decision.md` §5.2・
// `docs/compat-api-scope.md` §1.2）——`fandhe_ai_autodiff::normal`（本関数。引数順
// `mean, std, shape`）と `nn::init::normal`（`shape, mean, std`）は
// パスが異なるため衝突しない。
pub use fandhe_ai_tensor_core::rng::{
    Generator, RngError, bernoulli, manual_seed, multinomial, normal, rand, randint, randn,
};
// `arange`／`linspace`／`eye`／`zeros_like`／`ones_like`（イシュー
// #1726）: PyTorch 相当の決定的テンソル生成 API。`rng` と同じく実体は
// `tensor-core::creation` にあり、本クレートは素通しするのみ（`facade`
// がさらに再委譲する。`docs/rng-global-contract-design.md` §11）。
pub use fandhe_ai_tensor_core::creation::{
    CreationError, arange, eye, linspace, ones_like, zeros_like,
};
// `topk_unique_ops` の入出力型（イシュー #2519。facade が `Var` の委譲メソッドと
// ともに再エクスポートする。`QrVars`／`SvdVars` と同じ「ルート経由」の形）。
pub use topk_unique_ops::{TopkOptions, UniqueOptions, UniqueOutput};
// `fft_ops`／`shape_view_ops` の入力型（イシュー #2678。`Var::stft`／`istft`／
// `meshgrid` の引数型。`TopkOptions` と同じ「ルート経由」の形で、モジュール
// 自体は facade へ再エクスポートしない）。
pub use fft_ops::{IstftOptions, StftOptions};
pub use shape_view_ops::MeshgridIndexing;
pub use var::{GateParams, QrVars, Reduction, SvdVars, Var, VarHostView};
// `Var::eigh`／`Var::slogdet` の多出力戻り値型（イシュー #2515。承認 2026-10-07。
// facade が再エクスポートする。`QrVars`／`SvdVars` と同じ「ルート経由」の形で、
// `linalg_ops` モジュール自体は引き続き再エクスポートしない）。
pub use linalg_ops::{EighVars, SlogdetVars};
