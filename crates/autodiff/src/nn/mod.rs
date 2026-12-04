//! 自作 NN モジュール（REQ-9・M3）。
//!
//! `Tape`/`Var`（`tape.rs`/`var.rs`）に直接依存する自作コア側の部品群（PyTorch `nn.Module` 相当）。
//! **互換 API 層（`fandhe_ai::compat::array`/`fandhe_ai::compat::Sequential`）とは区別する**:
//! `nn` は `Var`/`Tape` の内部契約（クロステープ検査・shape 検査・`Tape` のステップ単位ライフサイクル）を
//! 直接扱う実装で、compat 層（numpy/Keras 慣習の薄いラッパー）は本モジュールの [`Module`] trait・
//! `Linear`・`activation` を呼ぶだけで内部契約に触れない（`lib.rs` の「互換レイヤ固有のロジックを
//! 持ち込まない」は compat 層本体の話で、本モジュールには適用されない）。
//!
//! 各層は既存 `Var` 演算の薄いラッパー／合成で、特記が無い限り新規 `Op`／`BackendOps`／VJP／カーネルを
//! 持たない。facade 公開の経緯と範囲は各モジュール doc と `docs/compat-api-scope.md` §5 の適用記録を正とする。
//! - 基本層・損失・optimizer: `Linear`・[`activation`]・[`loss`]・`optim::AdamW`・[`optim::clip`]・
//!   [`optim::lr_scheduler`]。SGD は `crate::optim`。共通 [`Module`] trait は `module.rs`。
//!   共通 `Optimizer` trait は `optim` 配下が揃った時点で確定する（未定義）。
//! - [`Module`] trait の defaulted メソッド: `set_training`／`training`（本クレート内実装はモード非依存の
//!   ため既定のまま。モードの正はコンテナ〈`fandhe_ai_facade::compat::sequential::Sequential`〉が保持する
//!   フラグ。[`Dropout`] が最初のオーバーライド実装）・`named_parameters`（struct フィールド名／accessor 名を
//!   そのまま使う命名契約。PyTorch の packed 命名は追わない）・`children`／`named_modules`／
//!   `parameter_count`／`type_name`。`Conv2d`／`Conv1d` などは `as_*` フックで facade の `Sequential` の
//!   学習経路へ接続する。
//! - 正規化: [`RmsNorm`]／[`LayerNorm`]（`docs/norm-ops-design.md`）。[`GroupNorm`]／[`InstanceNorm`] は
//!   [`LayerNorm`] の軸削減 reshape 合成で、**affine を持たない**（`normalization.rs` doc「affine 非対応」。
//!   `.claude/rules/coding-rust.md` の勾配長軸縮約契約との抵触を避けるため）。
//! - `Embedding`（`embedding`）は `Module` trait を実装しない（id 入力が `Module::forward` の f32 `Var`
//!   契約と合わず、`compat::Sequential` の学習可能パラメータ収集が `as_linear` フック限定のため）。
//!   [`EmbeddingBag`]・[`Dropout2d`]／[`AlphaDropout`]（`Var::dropout_with_mask` を [`Dropout`] と共有）も同様に合成。
//! - 注意機構: [`MultiheadAttention`]（self-attention として `Module`。構築時オプションは [`attention::MultiheadAttentionConfig`]
//!   〈`batch_first`・`kdim`・`vdim`〉と `MultiheadAttentionVars::forward_with_key_padding_mask`〈`key_padding_mask`〉で
//!   指定。`batch_first == true`・`key_padding_mask.is_none()` の既定経路はテープのノード列が変更前と bit 同一。
//!   `attention.rs` doc 参照）・KV キャッシュ（[`attention::KvCache`]・[`attention::StatefulAttention`]。
//!   `docs/kv-cache-design.md`）・[`TransformerEncoderLayer`]・[`TransformerDecoderLayer`]・[`Transformer`]。
//! - コンテナ: `ModuleList`・`Sequential`・[`container::ModuleDict`]・[`container::summary`]（CPU ホスト側の
//!   introspection で facade 非公開）。`fandhe_ai_facade` の `Sequential` は本モジュールの `Sequential` を
//!   `inner` として合成する薄いラッパー（`container.rs` doc「配置」節）。
//! - 初期化・平均化: [`init`]（`torch.nn.init.*` 相当。プロセスグローバル決定的 RNG に従属。
//!   `init.rs` doc）・[`ExponentialMovingAverage`]（`ema`）・[`AveragedModel`]（`swa`）・`optim::SwaLr`。
//! - その他の層: [`Conv2d`]／[`Conv1d`]／[`ConvTranspose1d`]・[`Upsample`]・[`ZeroPad2d`]・[`Identity`]・
//!   [`Unflatten`]・[`Flatten`]・[`Mean`]・[`PixelShuffle`]／[`PixelUnshuffle`]・[`LpPool1d`]／[`LpPool2d`]／
//!   [`LpPool3d`]・[`ChannelShuffle`]・[`Permute`]／[`Transpose`]・[`ForwardHooked`]／[`ForwardHookCtx`]・
//!   [`Unfold`]／[`Fold`]・[`LocalResponseNorm`]・[`PagedKvCacheReference`]／[`paged_attention_reference`]。
//!   [`LpPool1d`]／[`LpPool2d`]／[`LpPool3d`] は `pow_scalar`／`avg_pool`／`sign` 等の合成で `create_graph` 非対応
//!   （`Var::lp_pool*d`／`compat::Sequential::add_lp_pool*d` で公開）。[`ChannelShuffle`] はチャネル軸 dim 1 固定。
//!   [`Permute`]／[`Transpose`] はバッチ軸 0 固定で、出力は view（層内で `contiguous()` しない）。
//!   [`Unfold`]／[`Fold`]・[`LocalResponseNorm`] は `Var::unfold`／`fold`・`Var::local_response_norm` への
//!   1 行委譲の無状態層。
//!   [`packed_sequence`] は `nn` 直下・クレートルートへ再エクスポートしない（内部パス `nn::packed_sequence::*`）。
//! - facade 公開: [`Unfold`]／[`Fold`]・[`LocalResponseNorm`] は `Sequential::add_unfold`／`add_fold`／
//!   `add_local_response_norm` で公開済み。[`PagedKvCacheReference`]／[`paged_attention_reference`] は
//!   facade へ公開しない（facade はデバイス常駐版 `PagedKvCache` を公開する）。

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
