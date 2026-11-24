//! 自作 NN モジュール（TASK-9.1、REQ-9・M3、親イシュー #90）。
//!
//! `Tape`/`Var`（`tape.rs`/`var.rs`）に直接依存する自作コア側の部品群
//! （PyTorch `nn.Module` 相当）を置く。**互換 API 層
//! （`fandhe_ai::compat::array`/`fandhe_ai::compat::Sequential`。REQ-9・
//! TASK-9.2・TASK-9.4）とは区別する**: `nn` はこのクレートの一部として
//! `Var`/`Tape` の内部契約（クロステープ検査・shape 検査・`Tape` の
//! ステップ単位ライフサイクル）を直接扱う実装であり、compat 層
//! （TASK-9.4・#411 で `fandhe_ai::compat` へ移設済み。numpy/Keras 慣習の
//! 薄いラッパー）とは区別される。compat 層は本モジュールの [`Module`]
//! trait・`Linear`・`activation` を呼ぶだけで、`Var`/`Tape` の内部契約
//! には触れない（`lib.rs` クレート doc の「互換レイヤ固有のロジックを
//! 持ち込まない」は compat 層本体の話であり、本モジュールには適用
//! されない）。
//!
//! TASK-9.1a（#91）で第 1 分割として `Linear`（全結合層）を実装した。
//! TASK-9.1b（#92）で活性化関数（[`activation`]）を追加した。#190
//! （親 #189）で MSE 損失（[`loss`]）を追加し、#191 で CrossEntropy
//! 損失（同じく [`loss`]）を追加した。#1737（親 #1609）で二値交差
//! エントロピー損失（`loss::BceLoss`／`loss::BceWithLogitsLoss`）を
//! 追加した。#194（親 #192）で optimizer の
//! 第 1 弾として AdamW（[`optim::AdamW`]）を追加した。#195（親 #192）で
//! gradient clipping・LR スケジューラ最小セット（[`optim::clip`]・
//! [`optim::lr_scheduler`]）を追加した。SGD 本体は `crate::optim`
//! （本モジュールとは別モジュール。#193）で実装済み。TASK-9.2a（#95）
//! で共通 [`Module`] trait（`module.rs`）を確定し、`Sequential`
//! （当時 `crate::compat::Sequential`。TASK-9.4・#411 で
//! `fandhe_ai::compat::Sequential` へ移設）がこれを介して `Linear`・
//! 活性化関数を均一に扱えるようにした。共通 `Optimizer` trait の定義は
//! 本イシューでは
//! 行わない（`optim` 配下が揃った時点で確定する）。イシュー #1596 で
//! [`RmsNorm`]／[`LayerNorm`]（`norm` モジュール）を追加し、既存の RMSNorm 行
//! カーネル（`backend-cpu`／`backend-cuda`／`backend-metal` の
//! `rmsnorm.rs`）を `BackendOps::rmsnorm` 経由で・LayerNorm を新設
//! カーネル経由でそれぞれ接続した（`docs/norm-ops-design.md`）。
//! イシュー #1604 で Embedding 層（`embedding` モジュール。
//! `Var::embedding` を薄くラップする `nn::Embedding`／`EmbeddingVars`）を
//! 追加した。`Module` trait は実装しない（`embedding.rs` モジュール
//! doc 参照。id 入力の型が `Module::forward` の f32 `Var` 契約と
//! 一致しないうえ、`compat::Sequential` の学習可能パラメータ収集が
//! `as_linear` フック限定のため）。イシュー #1640 で `MultiheadAttention`
//! Module（`attention` モジュール）を追加した。新規 `Op`／`BackendOps`
//! メソッドは追加せず、`nn::Linear` 4 層（q/k/v/out projection）と
//! 既存 `Var` 演算（`matmul`／`reshape`／`permute`／`masked_fill`／
//! `softmax`）の合成として実装している。`Module` trait は self-attention
//! （`q=k=v=input`）として実装する（`attention.rs` モジュール doc
//! 参照）。イシュー #1738（親 #1609）で `NllLoss`（`Var::nll_loss` の
//! ラッパー。PyTorch `nn.NLLLoss` 相当）・`KlDivLoss`（`Var::kl_div_loss`／
//! `kl_div_loss_with_log_target` のラッパー。PyTorch `nn.KLDivLoss`
//! 相当。同じく [`loss`]）を追加した。
//! 参照）。イシュー #1739 で Huber／SmoothL1 損失（[`loss::HuberLoss`]／
//! [`loss::SmoothL1Loss`]）を追加した。`MseLoss`／`CrossEntropyLoss` と
//! 同じ「`BackendOps` の専用融合カーネルを優先し `Unsupported` のとき
//! のみホスト参照実装へフォールバックする」設計を踏襲する
//! （`loss.rs` モジュール doc 参照）。イシュー #1758 で [`Module`] trait
//! に `set_training`／`training`（PyTorch `Module.training` 相当）・
//! `named_parameters`（PyTorch `Module.named_parameters()` 相当）の
//! defaulted メソッドを追加した。本クレート内実装（`Linear`・活性化
//! 関数群・`RmsNorm`／`LayerNorm`・`Softmax`／`LogSoftmax`・
//! `MultiheadAttention`・`Rnn`／`Lstm`／`Gru`）はいずれもモード非依存
//! のため `set_training`／`training` は既定（no-op／常に `true`）の
//! まま——モードの正はコンテナ（`fandhe_ai_facade::compat::sequential::
//! Sequential`）が保持するフラグとする契約（`module.rs` の trait doc
//! 参照）。`named_parameters` は `Linear`／`RmsNorm`／`LayerNorm`／
//! `MultiheadAttention`／`Rnn`／`Lstm`／`Gru` でオーバーライドし、
//! struct フィールド名／accessor 名をそのまま使う命名契約（PyTorch の
//! packed 命名は追わない）とした。イシュー #1759（親 #1617）で
//! [`Module`] trait doc が「将来の `ModuleList`／汎用 `Sequential`」
//! として予告していたコンテナを `container` モジュールへ実装した
//! （`ModuleList`・`Sequential`）。`fandhe_ai_facade::compat::sequential::
//! Sequential`（Linear／活性化関数の閉集合限定ビルダー）は本モジュール
//! の `Sequential` を `inner` として合成する薄いラッパーへ再構成した
//! （`container.rs` モジュール doc「配置」節参照）。`ModuleList`／
//! `Sequential` は facade から再エクスポートしない（`Module` trait
//! 自体が非公開のため）。イシュー #1603 で [`Dropout`]（`dropout`
//! モジュール）を追加した。`Var::dropout` の薄いラッパーであると
//! 同時に、`set_training`／`training` を実際にオーバーライドする
//! **最初の実装**（`dropout.rs` モジュール doc・`module.rs` の trait
//! doc「今後 Dropout・BatchNorm 等のモード依存層を追加する際は…」
//! 参照）。イシュー #1770（親 #1645）で [`Conv2d`]／[`Conv1d`]（`conv`
//! モジュール）を追加した。`Var::conv2d`／`Var::conv1d`（#1764・#1765）
//! を薄くラップするのみで新規 `Op`／`BackendOps`／VJP は追加しない。
//! `Module` trait へ `as_conv2d`／`as_conv1d`（各 `_mut` 版込み）フックを
//! 追加し、`fandhe_ai_facade::compat::sequential::Sequential` の学習
//! 経路（`bind`／`trainable_parameters`／`apply_parameters` 等）へ
//! 接続した（`docs/compat-api-scope.md` §5 手続き・親 #1645 コメントで
//! ユーザー承認済み）。イシュー #2066（親 #2058）で [`GroupNorm`]／
//! [`InstanceNorm`]（`normalization` モジュール）を追加した。既存の
//! 最終軸限定 [`LayerNorm`]（`norm` モジュール）を「軸削減 reshape →
//! `layer_norm`（affine なし）→ 逆 reshape」で呼ぶ合成のみで新規
//! `Op`／`BackendOps`／VJP は追加しない（`normalization.rs` モジュール
//! doc「軸削減公式」参照）。PyTorch 既定と異なり **affine（学習可能な
//! per-channel `weight`／`bias`）を持たない**（`normalization.rs`
//! モジュール doc「affine 非対応」節参照。`.claude/rules/
//! coding-rust.md` の勾配長軸縮約契約との抵触を避けるため）。`Module`
//! trait への統合（`as_group_norm`／`as_instance_norm`）はあるが、
//! `compat::Sequential::add_group_norm`／`add_instance_norm` は
//! イシュー #2525 で facade に公開済み（`docs/norm-ops-design.md` §11）。イシュー #2065（親 #2059）で [`Flatten`]（`flatten`
//! モジュール）を追加した。`Var::flatten`（#1597）を薄くラップする
//! のみで新規 `Op`／`BackendOps`／VJP は追加しない。同イシューで
//! `fandhe_ai_facade::compat::sequential::Sequential` に
//! `add_softmax`／`add_log_softmax`／`add_gelu`／`add_gelu_tanh`／
//! `add_softplus`／`add_flatten` の 6 `pub fn` を追加した（`Softmax`／
//! `LogSoftmax`／`Gelu`／`GeluTanh`／`Softplus` 自体は `nn::activation`
//! に既存実装済み。`docs/compat-api-scope.md` §5「適用記録（経路2。
//! イシュー #2065）」参照）。イシュー #2068（親 #2059）で
//! [`TransformerEncoderLayer`]（`transformer_encoder_layer` モジュール）
//! を追加した。既存の [`MultiheadAttention`]・[`LayerNorm`]・
//! `nn::Linear` 2 層の合成（post-norm 固定・新規 `Op`／`BackendOps`／
//! VJP なし）として PyTorch `nn.TransformerEncoderLayer` 相当の 1 層を
//! 実装する（`transformer_encoder_layer.rs` モジュール doc 参照）。
//! `fandhe_ai_facade::compat::sequential::Sequential` に
//! `add_transformer_encoder` を追加した（`docs/compat-api-scope.md`
//! §5「適用記録（経路2。イシュー #2068）」参照）。イシュー #2165
//! （親 #2131・#2068 の対）で [`TransformerDecoderLayer`]
//! （`transformer_decoder_layer` モジュール）・[`Transformer`]
//! （`transformer` モジュール。encoder スタック＋decoder スタック＋
//! 各終端 LayerNorm の合成）を追加した。いずれも新規 `Op`／
//! `BackendOps`／VJP／カーネルを追加しない既存部品の合成（
//! `transformer_decoder_layer.rs`・`transformer.rs` の各モジュール doc
//! 参照）。facade 公開は、decoder 1 層（`TransformerDecoderLayer`・
//! `TransformerConfig` の再エクスポートと `compat::Sequential::
//! add_transformer_decoder_layer`）をイシュー #2532 で公開済み。`Transformer`／
//! `compat::Sequential::add_transformer` もイシュー #2533 で公開済み
//! （保留ガードは撤去し、`crates/facade/tests/api_surface.rs` の正ガードへ反転）。イシュー #2134
//! （親 #2131）で [`Module`] trait に `children`／`named_modules`／
//! `parameter_count`／`type_name`（PyTorch `Module.children()`／
//! `named_modules()`／`sum(p.numel() for p in model.parameters())`
//! 相当）の defaulted メソッド 4 件を追加し、`ModuleList`・
//! `Sequential`・`MultiheadAttention`・`TransformerEncoderLayer` に
//! `children` をオーバーライドした。新規コンテナ [`container::
//! ModuleDict`]（PyTorch `nn.ModuleDict` 相当）・自由関数
//! [`container::summary`]（`print(model)` 相当の簡易表示）を
//! `container` モジュールへ追加した。いずれも数値経路（`Op`／
//! `BackendOps`／VJP）を追加しない CPU ホスト側の introspection
//! 機構であり、facade へは再エクスポートしない（`container.rs`
//! モジュール doc「facade への非公開」節参照）。
//! イシュー #2084（親 #2059）で KV キャッシュ付き attention
//! （[`attention::KvCache`]・`MultiheadAttentionVars::
//! forward_with_cache`・[`attention::StatefulAttention`]）を
//! 追加した。既存 `Var` 演算（`cat`／`var_no_grad`）と
//! `nn/attention.rs` の既存合成（`project`／`split_heads`／
//! `sdpa_compose`）のみで実装し、新規 `Op`／`BackendOps`／
//! カーネル／依存は追加しない（`docs/kv-cache-design.md`）。
//! K-1（本 autodiff 内部実装）は 2026-09-24 にユーザー承認済み
//! （`docs/kv-cache-design.md` §6 承認事項 1）。facade 公開
//! （K-2）はイシュー #2579 で公開済み（`fandhe_ai::nn::kv_cache`・
//! `Tape::stateful_attention_forward`、外部キャッシュ版は #3096 の
//! `Tape::stateful_attention_forward_with_cache`。`docs/kv-cache-design.md`
//! §11.4）。
//! イシュー #2140（親 #2131）で [`init`] を `pub mod` 化し、PyTorch
//! `torch.nn.init.*` 相当の初期化関数群（`uniform`／`normal`／
//! `constant`／`xavier_uniform`／`xavier_normal`／`kaiming_uniform`／
//! `kaiming_normal`／`orthogonal`／`trunc_normal`）を追加した。個別
//! シード方式の既存 `pub(crate)` ヘルパー（`uniform_init` 等）とは独立
//! に、プロセスグローバル決定的 RNG（`tensor-core::rng::manual_seed`）
//! へ従属する（`init.rs` モジュール doc「`nn::init`」節参照）。facade
//! への再エクスポートはイシュー #2504（ルート #2499 の一括承認。
//! `docs/compat-api-scope.md` §5 経路 2）で `fandhe_ai::nn::init` として
//! 公開済み（`docs/facade-nn-init-exposure-decision.md` 参照）。
//! イシュー #2159（親 #2131）で [`ConvTranspose1d`]（`conv`
//! モジュール）・[`Upsample`]（`upsample` モジュール）・[`ZeroPad2d`]
//! （`padding` モジュール）・[`Identity`]（`identity` モジュール）・
//! [`Unflatten`]（`unflatten` モジュール）の 5 層を追加した。いずれも
//! 既存 `Var` 演算（`conv_transpose2d`／`interpolate`／`pad`／
//! `reshape`）の薄いラッパーで新規 `Op`／`BackendOps`／VJP／カーネル
//! は追加しない。`compat::Sequential::add_conv_transpose1d`／
//! `add_unflatten`（と `Var::conv_transpose1d`／`Var::unflatten`）は
//! イシュー #2521 で、`add_upsample`／`add_zero_pad2d`／`add_identity` は
//! イシュー #2522 で facade 公開済み（`add_upsample` は size 指定のみ）。
//! 公開前の否定ガードは `crates/facade/src/lib.rs` の
//! `SpatialLayersHoldDoctestGuard`・
//! `crates/facade/tests/api_surface.rs` の否定ガードで固定。
//! `docs/autodiff-spatial-layers-decision.md` §6 承認事項）。
//! イシュー #4406（親 #4405）で任意 1 軸の平均層 [`Mean`]（`reduce_mean` モジュール）を
//! 追加した。`Var::mean_dims` の薄いラッパーで新規 `Op`／VJP／カーネルは追加しない。
//! イシュー #2161（親 #2131）で [`Dropout2d`]／[`AlphaDropout`]
//! （`dropout` モジュール）・[`EmbeddingBag`]（`embedding_bag`
//! モジュール）を追加した。`Dropout2d`／`AlphaDropout` は既存
//! `Var::dropout_with_mask`（[`Dropout`] と共有する forward 入口）を
//! 再利用する合成、`EmbeddingBag` は `Var::embedding` と
//! `sum`／`mean`／`max` 縮約の合成で、いずれも新規 `Op`／`BackendOps`／
//! VJP／カーネルは追加しない。`compat::Sequential::add_dropout2d`／
//! `add_alpha_dropout`／`add_embedding_bag`・`Var::dropout2d`／
//! `alpha_dropout`／`embedding_bag` は、イシュー #2528（親 #2520・ルート
//! #2499 の一括承認）で facade 公開済み（層型そのものの再エクスポートは
//! 未承認のまま。`crates/facade/src/lib.rs` の
//! `DropoutEmbeddingBagHoldDoctestGuard`〈縮小形〉・`crates/facade/tests/
//! api_surface.rs` の正ガードで固定。
//! `docs/autodiff-dropout-embedding-bag-decision.md` §6・§8）。
//! イシュー #2162（親 #2131）で [`PixelShuffle`]／[`PixelUnshuffle`]
//! （`pixel_shuffle` モジュール）を追加した。既存 `Var::reshape`／
//! `permute`／`contiguous` の合成のみで新規 `Op`／`BackendOps`／VJP／
//! カーネルは追加しない。`compat::Sequential::add_pixel_shuffle`／
//! `add_pixel_unshuffle`・`Var::pixel_shuffle`／`pixel_unshuffle` は
//! イシュー #2526（親 #2520）で facade 公開済み（`Module` の `as_*` フックは
//! 無状態層のため追加しない。`docs/autodiff-pixel-shuffle-decision.md` §6）。
//! イシュー #3825（設計 #3748・承認 #3768）で [`LpPool1d`]／[`LpPool2d`]／[`LpPool3d`] を追加した。
//! `pow_scalar`／`avg_pool`／`sign` 等の合成のみで新規 `Op`／カーネルは追加しない
//! （`create_graph` 非対応）。`Var::lp_pool*d`／`compat::Sequential::add_lp_pool*d` で公開する。
//! イシュー #3822（設計 #3746・承認 #3768）で [`ChannelShuffle`]
//! （`channel_shuffle` モジュール。チャネル軸 dim 1 固定）を追加した。
//! `contiguous`／`reshape`／`permute` の合成のみで新規 `Op`／カーネルは
//! 追加しない。`Var::channel_shuffle`／`compat::Sequential::add_channel_shuffle`
//! で公開する（層型自体は facade から再エクスポートしない）。
//! イシュー #4403（設計 #4400・承認 #4401）で軸入れ替え層 [`Permute`]／[`Transpose`]
//! （`permute` モジュール。バッチ軸 0 固定）を追加した。`Var::permute`／`Var::transpose` への
//! 委譲のみで新規 `Op`／カーネルは追加しない（出力は view で、層内で `contiguous()` しない）。
//! `compat::Sequential::add_permute`／`add_transpose` で公開する（層型は facade から再エクスポートしない）。
//! イシュー #2163（親 #2131）で [`MultiheadAttention`] に
//! [`attention::MultiheadAttentionConfig`]（`batch_first`・`kdim`・
//! `vdim`）・`MultiheadAttentionVars::forward_with_key_padding_mask`
//! （`key_padding_mask`）を追加した。既存 `Var` 演算の合成のみで新規
//! `Op`／`BackendOps`／カーネルは追加しない。`batch_first == true`・
//! `key_padding_mask.is_none()` の既定経路はテープに積むノード列が
//! 変更前と bit 同一（`attention.rs` モジュール doc「構築時オプション」
//! ／「呼び出し時オプション」節参照）。facade 公開（`compat::
//! Sequential::add_multihead_attention_with_config`・`compat::
//! MultiheadAttentionConfig` の再エクスポート）はイシュー #2530 で
//! 公開済み（`docs/autodiff-mha-options-decision.md` §承認事項）。
//! イシュー #2179（親 #2131）で [`ExponentialMovingAverage`]（`ema`
//! モジュール）を追加した。学習中にパラメータの shadow copy を保持し
//! `update`／`update_named`／`update_from_module` で指数平滑更新、
//! `apply`／`restore`（[`Module::load_state_dict`] へ委譲）で shadow
//! 重みへ一時差し替え・復帰する。新規 `Op`／`BackendOps`／VJP／カーネル
//! は追加しない（ホスト `Tensor<f32>` への要素ごとの `f32::mul_add`
//! のみ）。facade へはイシュー #2560 で `fandhe_ai::optim::
//! ExponentialMovingAverage`（独自ラッパー）・`compat::Callback::Ema` として
//! 公開済み（`docs/autodiff-ema-decision.md` §10.2・§13）。`FitConfig` への
//! `use_ema`／`ema_decay` 追加は行わない。
//! イシュー #2647（親 #2625）で可変長系列の [`packed_sequence`]
//! （`pack_padded_sequence`／`pad_packed_sequence`／`PackedSequence` と
//! `Rnn`／`Lstm`／`Gru`・`Stacked*` の packed 実行）を追加した。新規
//! `Op`／`BackendOps`／VJP／カーネルは追加せず、`nn` 直下・クレート
//! ルートへの `pub use` も行わない（内部パス
//! `nn::packed_sequence::*` のみ）。facade へは #2679 で
//! `fandhe_ai::nn::rnn` の純再エクスポートとして公開済み
//! （`docs/autodiff-packed-sequence-decision.md` §7・§12。`Var`／`Tape` への
//! 委譲は未承認のまま `PackedSequenceHoldDoctestGuard` が固定する）。
//! イシュー #2658（親 #2657）で等重み平均の [`AveragedModel`]（`swa`
//! モジュール。PyTorch `AveragedModel` 既定 `avg_fn` 相当）と、学習率側の
//! `optim::SwaLr`／`optim::SwaAnneal`（`SWALR` 相当）を追加した。新規
//! `Op`／`BackendOps`／VJP／カーネルは追加しない（ホスト `f32` のみ）。
//! facade へは #2679 で公開済み（`fandhe_ai::optim`。`docs/autodiff-swa-decision.md`
//! §7・§14）。`fit` への結線は facade の `Callback::Swa`（#3058〜#3060。決定記録 §16〜§19）。`FitConfig`／`Sequential` 経路は `SwaHoldDoctestGuard` が禁止経路として固定する。
//! イシュー #2586（親 #2584）で forward hook の Module ラッパー
//! [`ForwardHooked`]／[`ForwardHookCtx`]（`forward_hook` モジュール）を追加した
//! （backward hook は `Tape::register_backward_hook`。設計記録
//! `docs/autodiff-forward-backward-hooks-design.md` §5.3・§17）。新規
//! `Op`／`BackendOps`／VJP／カーネルは追加しない。facade 公開は #2587 で行う。
//! イシュー #3039（親 #3018）で `fold` モジュールの [`Unfold`]／[`Fold`]（`Var::unfold`／`fold` への
//! 1 行委譲の無状態層）を追加した。新規 `Op`／`BackendOps`／VJP／カーネルは無い。facade の
//! `Sequential::add_*` は後続 issue の範囲。
//! イシュー #3043（親 #3018）で `lrn` モジュールの [`LocalResponseNorm`]（`Var::local_response_norm` への
//! 1 行委譲の無状態層）を追加した。新規 `Op`／`BackendOps`／VJP／カーネルは無い。facade の
//! `Sequential::add_*` は後続 issue の範囲。
//! イシュー #3110（親 #3108）で [`PagedKvCacheReference`]／[`paged_attention_reference`]（`paged_kv`
//! モジュール。デバイス常駐 KV K-3 の CPU 参照。設計 `docs/device-resident-kv-paged-attention-design.md`）
//! を追加した。新規 `Op`／`BackendOps`／`unsafe` は無く、facade 公開は #3112。

mod attention;
mod batch_norm;
mod bilinear;
mod channel_shuffle;
mod container;
mod conv;
mod dropout;
mod ema;
mod embedding;
mod embedding_bag;
mod flatten;
mod fold;
mod forward_hook;
mod identity;
pub mod init;
mod linear;
mod lrn;
mod max_unpool;
mod module;
mod norm;
mod normalization;
mod padding;
mod paged_kv;
mod paged_kv_device;
mod permute;
mod pixel_shuffle;
mod pooling;
mod reduce_mean;
mod rnn;
mod rnn_stacked;
mod swa;
mod transformer;
mod transformer_decoder_layer;
mod transformer_encoder_layer;
mod unflatten;
mod upsample;
mod weight_reparam;

pub mod activation;
pub mod loss;
pub mod optim;
pub mod packed_sequence;
pub mod shrink;
pub mod softmin_threshold;

pub use attention::{
    KvCache, MultiheadAttention, MultiheadAttentionConfig, MultiheadAttentionVars,
    StatefulAttention, multihead_attention_forward_low_precision,
};
pub use batch_norm::{
    BATCH_NORM_DEFAULT_EPS, BATCH_NORM_DEFAULT_MOMENTUM, BatchNorm1d, BatchNorm2d, BatchNorm3d,
    BatchNormVars,
};
pub use bilinear::{Bilinear, BilinearVars};
pub use channel_shuffle::ChannelShuffle;
pub(crate) use channel_shuffle::channel_shuffle_forward;
pub use container::{ModuleDict, ModuleList, Sequential, summary};
pub(crate) use conv::conv_transpose1d_forward;
pub use conv::{
    Conv1d, Conv1dVars, Conv2d, Conv2dVars, Conv3d, Conv3dVars, ConvTranspose1d,
    ConvTranspose1dVars, ConvTranspose2d, ConvTranspose2dVars, ConvTranspose3d,
    ConvTranspose3dVars, conv2d_forward_low_precision,
};
pub use dropout::{AlphaDropout, Dropout, Dropout2d};
pub(crate) use dropout::{alpha_dropout_forward, dropout2d_forward};
pub use ema::ExponentialMovingAverage;
pub use embedding::{Embedding, EmbeddingVars};
pub(crate) use embedding_bag::embedding_bag_forward;
pub use embedding_bag::{EmbeddingBag, EmbeddingBagMode, EmbeddingBagVars};
pub use flatten::Flatten;
pub use fold::{Fold, Unfold};
pub use forward_hook::{ForwardHookCtx, ForwardHooked};
pub use identity::Identity;
pub use linear::{Linear, LinearVars, linear_forward_low_precision};
pub use lrn::LocalResponseNorm;
pub use max_unpool::{MaxUnpool1d, MaxUnpool2d, MaxUnpool3d};
pub use module::{Module, RequiresGradSnapshot};
pub use norm::{
    LAYER_NORM_DEFAULT_EPS, LayerNorm, LayerNormVars, RMS_NORM_DEFAULT_EPS, RmsNorm, RmsNormVars,
};
pub use normalization::{
    GROUP_NORM_DEFAULT_EPS, GroupNorm, INSTANCE_NORM_DEFAULT_EPS, InstanceNorm,
};
pub use padding::ZeroPad2d;
pub use paged_kv::{
    DEFAULT_BLOCK_SIZE, PagedKvCacheConfig, PagedKvCacheReference, paged_attention_reference,
};
pub use paged_kv_device::PagedKvCache;
pub use permute::{Permute, Transpose};
pub use pixel_shuffle::{PixelShuffle, PixelUnshuffle};
pub(crate) use pixel_shuffle::{pixel_shuffle_forward, pixel_unshuffle_forward};
pub use pooling::{
    AdaptiveAvgPool1d, AdaptiveAvgPool2d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool2d,
    AdaptiveMaxPool3d, AvgPool1d, AvgPool2d, AvgPool3d, FractionalMaxPool2d, FractionalMaxPool3d,
    GlobalPool, GlobalPoolMode, LpPool1d, LpPool2d, LpPool3d, MaxPool1d, MaxPool2d, MaxPool3d,
};
pub use reduce_mean::Mean;
pub use rnn::{
    Gru, GruCell, GruCellVars, Lstm, LstmCell, LstmCellVars, LstmSeqOutput, Rnn, RnnCell,
    RnnCellVars, RnnSeqOutput,
};
pub use rnn_stacked::{
    RnnConfig, StackedGru, StackedLstm, StackedLstmSeqOutput, StackedRnn, StackedRnnSeqOutput,
};
pub use swa::AveragedModel;
pub use transformer::{Transformer, TransformerConfig, TransformerVars};
pub use transformer_decoder_layer::{
    TransformerDecoderLayer, TransformerDecoderLayerParts, TransformerDecoderLayerVars,
    TransformerDecoderLayerVarsParts,
};
pub use transformer_encoder_layer::{
    FeedForwardActivation, TransformerEncoderLayer, TransformerEncoderLayerVars,
};
pub use unflatten::Unflatten;
pub(crate) use unflatten::unflatten_forward;
pub use upsample::{Upsample, UpsampleSize};
