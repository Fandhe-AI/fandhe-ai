//! カーネルディスパッチ機構（TASK-1.9c・#46）。
//!
//! 単一の計算記述（[`BackendOps`] を受け取る関数）から CPU／CUDA／Metal
//! いずれのバックエンドのカーネルへも呼び分けられるようにする入口。
//! `device`（TASK-1.9a・#44）と同じ依存逆転構成を踏襲する: trait 定義を
//! 3 バックエンドクレートが依存できる本クレートに置き、各バックエンド
//! クレート（`backend-cpu`／`backend-cuda`／`backend-metal`）側で実装する
//! （`tensor-core` → `backend-*` の逆依存は作らない）。
//!
//! シグネチャは `docs/public-api-design.md` §4.2 の `BackendOps` trait案を
//! 正本としつつ、以下の点で拡張・簡略化している（同文書「TASK-1.9 実装
//! イシューで本文書との突合を行うこと」に対応。突合結果は同文書にも
//! 注記する）:
//!
//! - **`DeviceBuffer`／`upload`／`download` を含めない**。§4.2 が示す
//!   デバイス常駐バッファ型・転送 API は TASK-1.9b（#45）の担当であり、
//!   本イシュー時点で `tensor-core`・3 バックエンドクレートいずれにも
//!   存在しない（実装開始時に `git fetch origin main` で確認済み）。
//!   本イシューの受け入れ条件は「同一コードで 3 バックエンドのカーネルが
//!   呼び分けられる」（機構的な呼び分け）であり、既存カーネル入口
//!   （CPU `gemm_blis_parallel`・CUDA `CudaGemm::run_tiled_f32`・Metal
//!   `MetalGemm::dispatch_auto`）がいずれもホスト常駐 `&[f32]` を受け取り
//!   内部で H2D／D2H 転送を完結させる契約であるため、`DeviceBuffer` なしで
//!   本受け入れ条件を満たせる。§4.2 の `DeviceBuffer` 版シグネチャへの
//!   移行（`upload`／`download` の追加）は #45 のマージ後、`BackendOps` の
//!   非破壊拡張（デフォルトメソッド追加等）として TASK-1.9d（#47）以降で
//!   検討する
//! - 各メソッドはホスト常駐 [`Tensor<f32>`](crate::Tensor) を受け取り
//!   [`Tensor<f32>`](crate::Tensor) を返す（§4.2 の `DeviceBuffer<f32>` を
//!   `Tensor<f32>` に読み替えた形）。CPU 実装は転送コストが発生しないため
//!   このままで問題なく、CUDA／Metal 実装は各メソッド内で
//!   `Tensor::as_slice` → カーネル呼び出し（内部で H2D／D2H）→
//!   `Tensor::new` で完結させる
//! - 未実装カーネル（CUDA／Metal の elementwise・reduction。TASK-1.9c 時点
//!   では両バックエンドとも GEMM カーネルのみ実装済み）は
//!   [`crate::device::BackendError::Unsupported`]（本イシューで追加した
//!   非破壊拡張 variant）を返す fail-safe 実装とする。GPU 側
//!   elementwise・reduction カーネルの実装自体は本イシューのスコープ外
//!   （out-of-scope-tracking.md 対象。引き継ぎ先はユーザー承認を得て別
//!   Issue で追跡する）
//!
//! ディスパッチ規則（形状・HW 判定による経路選択）は TASK-11.2b（#68）の
//! 担当でありスコープ外（`docs/dispatch-rules-design.md`。TASK-11.2a・
//! #67）。既定デバイス選択ロジック（CUDA 既定有効化の構成決定含む）も
//! ユーザー承認必須のためスコープ外（`device` モジュールと同方針）。
//! 3 バックエンド横断の統合テストは TASK-1.9d（#47）が本格的に担当し、
//! 本イシューは受け入れ条件検証に必要な最小限のテストに留める。

use crate::Tensor;
use crate::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use crate::cast::CastOps;
use crate::device::{BackendError, Device};
use crate::dispatch_failure::DispatchFailureCell;
use crate::error::ShapeError;
use crate::fusion::FusionPlan;
use crate::paged_kv::{PagedAttentionArgs, PagedKvLayout};
use crate::pool_core::PoolStats;
use crate::scalar_op::{ScalarBinaryOp, ScalarUnaryOp};
use crate::tensor::{checked_numel, checked_numel_for};
use crate::typed_ops::TypedOps;
use half::{bf16, f16};

/// [`BackendOps::sgd_step_device`] の 1 ステップ分のハイパーパラメータ
/// （イシュー #935・`docs/device-resident-update-design.md` §3.1）。
///
/// `fandhe_ai_autodiff::optim::sgd::SgdConfig`（ホスト参照実装。`lr`／
/// `momentum`／`dampening`／`weight_decay`／`nesterov` の 5 フィールド）と
/// 同じ意味論のフィールドに `is_first_step` を加えたもの。`autodiff`
/// クレートは `tensor-core` へ依存する側（`tensor-core` → `autodiff` の
/// 逆依存は作らない）であるため、`SgdConfig` をここへ再エクスポートせず
/// 独立した型として定義する（`fandhe_ai_autodiff::optim::device_store::
/// DeviceParamStore::step` が `SgdConfig` から本型へ変換して渡す）。
///
/// `is_first_step`: PyTorch `torch.optim.SGD` の momentum 初期化規則
/// （`docs/spec` 由来。`fandhe_ai_autodiff::optim::sgd` モジュールコメント
/// 「Algorithm」節）は「初回 step は `b ← g`、2 回目以降は
/// `b ← μ·b + (1−τ)·g`」であり、この分岐はパラメータの値そのものではなく
/// 呼び出し元（`DeviceParamStore`）が保持するステップカウンタに依存する。
/// `SgdConfig` 自体は構築後不変（`fandhe_ai_autodiff::optim::sgd::SgdConfig`
///参照）だが、`is_first_step` はステップごとに変化するため `SgdConfig` の
/// フィールドではなく本型（呼び出しごとに構築する値）のフィールドとする。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdStepConfig {
    /// 学習率。
    pub lr: f32,
    /// momentum 係数 `μ`。`0.0` は momentum 無効（`velocity` 引数は
    /// 無視してよい）。
    pub momentum: f32,
    /// dampening `τ`。
    pub dampening: f32,
    /// weight decay `λ`（L2 正則化。`torch.optim.SGD` と同じく `p` に
    /// 係数を乗じて勾配へ加算する）。
    pub weight_decay: f32,
    /// nesterov momentum を使うか。
    pub nesterov: bool,
    /// このパラメータ列にとって最初の `step()` 呼び出しか（momentum
    /// バッファの初期化分岐。上記フィールドドキュメント参照）。
    pub is_first_step: bool,
}

/// [`AdamStepConfig`] の weight decay 適用方式（イシュー #1959・
/// `fandhe_ai_autodiff::nn::optim::{adam, adamw}` の 2 方式に対応）。
///
/// `#[non_exhaustive]` はガードレール条件（`.claude/rules/security.md`
/// A08。公開 API 非破壊）を保ちながら将来 variant 追加を可能にするため
/// （`SgdStepConfig` と異なり enum のため列挙値の追加余地を残す）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdamStepKind {
    /// `fandhe_ai_autodiff::nn::optim::adam::Adam` と同じ coupled L2
    /// weight decay（`g_eff = mul_add(weight_decay, p, g)`。`weight_decay
    /// == 0.0` では decay 項の演算自体を skip する）。
    Coupled,
    /// `fandhe_ai_autodiff::nn::optim::adamw::AdamW` と同じ decoupled
    /// weight decay（`p_eff = p * decay_factor`。`decay_factor` は
    /// `AdamStepConfig::decay_factor` を無条件に乗じる——`weight_decay
    /// == 0.0` でも `decay_factor == 1.0` として同じ演算列を通る）。
    Decoupled,
}

/// [`BackendOps::adam_step_device`] の 1 ステップ分のハイパーパラメータ
/// （イシュー #1959・`docs/device-resident-update-design.md`）。
///
/// `SgdStepConfig` と同じ設計方針: `fandhe_ai_autodiff::optim::
/// device_store::DeviceParamStore` がホスト側で `beta1_pow_t`／
/// `beta2_pow_t`（`f64` 逐次積。PyTorch の Python float 丸め挙動へ寄せる
/// ため `f64` のまま保持する契約は `Adam`／`AdamW` ホスト実装と同一）を
/// 保持し、本型へは呼び出しごとに導出済みの `f32` スカラー
/// （`step_size`／`bias_correction2_sqrt`／`decay_factor`）として渡す
/// （カーネル内で `beta^t` を再計算しない。`.claude/rules/coding-rust.md`
/// の bit 一致契約を CPU 実装で満たすための設計）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamStepConfig {
    /// 1 次モーメント（`m`）の指数移動平均係数 `β1`。
    pub beta1: f32,
    /// 2 次モーメント（`v`）の指数移動平均係数 `β2`。
    pub beta2: f32,
    /// 分母のゼロ除算防止項。
    pub eps: f32,
    /// `AdamStepKind::Coupled` の場合のみ参照する coupled L2 weight
    /// decay 係数（`AdamStepKind::Decoupled` では未使用。呼び出し元は
    /// `decay_factor` 側へ既に織り込み済み）。
    pub weight_decay: f32,
    /// `AdamStepKind::Decoupled` の場合のみ参照する事前計算済み
    /// `1.0 - lr * weight_decay`（`AdamStepKind::Coupled` では未使用）。
    pub decay_factor: f32,
    /// ホストで `(lr as f64 / (1.0 - beta1_pow_t)) as f32` として
    /// 事前計算した値。
    pub step_size: f32,
    /// ホストで `((1.0 - beta2_pow_t).sqrt()) as f32` として事前計算
    /// した値。
    pub bias_correction2_sqrt: f32,
    /// weight decay の適用方式。
    pub kind: AdamStepKind,
}

/// [`BackendOps::rmsprop_step_device`] の 1 ステップ分のハイパー
/// パラメータ（イシュー #2175・`docs/device-resident-update-design.md`）。
///
/// `fandhe_ai_autodiff::nn::optim::rmsprop::RmsPropConfig` と同じ意味論の
/// フィールドを持つ（ステップ数に依存するスカラーが存在しないため、
/// `AdamStepConfig` と異なり事前計算フィールドはない）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsPropStepConfig {
    /// 学習率。
    pub lr: f32,
    /// 二乗移動平均の減衰率 `alpha`。
    pub alpha: f32,
    /// ゼロ除算防止項（`sqrt(square_avg)` の**後**に加算。ホスト
    /// `RmsProp::step_with_slot_hparams` と同順）。
    pub eps: f32,
    /// L2 正則化係数（coupled 方式。`weight_decay == 0.0` では decay
    /// 項の演算自体を skip する）。
    pub weight_decay: f32,
    /// モメンタム係数。`> 0.0` のとき `momentum_buf` 引数が必須になる。
    pub momentum: f32,
    /// centered RMSprop（`grad_avg` 引数が必須になる）を有効化するか。
    pub centered: bool,
}

/// [`BackendOps::adagrad_step_device`] の 1 ステップ分のハイパー
/// パラメータ（イシュー #2175）。
///
/// `clr`（`lr / (1 + (step-1) * lr_decay)`）はホストが `f64` で事前計算
/// してから `f32` へ 1 回だけ丸めた値を渡す（`fandhe_ai_autodiff::optim::
/// device_store::DeviceParamStore` が `AdagradStoreState::adagrad_step`
/// を保持し、カーネル内では `step` を再計算しない設計。`AdamStepConfig`
/// の `step_size` と同じ理由）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradStepConfig {
    /// ホストで `(lr as f64 / (1.0 + (step-1) as f64 * lr_decay as f64))
    /// as f32` として事前計算した学習率（`RmsProp`／`Lamb` と異なり
    /// `lr` そのものではなくこの逓減後の値を渡す）。
    pub clr: f32,
    /// ゼロ除算防止項（`sqrt(state_sum)` の**後**に加算）。
    pub eps: f32,
    /// L2 正則化係数（coupled 方式。`RmsPropStepConfig::weight_decay` と
    /// 同じ意味論）。
    pub weight_decay: f32,
}

/// [`BackendOps::rmsprop_step_device`] の optional バッファ束（イシュー
/// #2175・PR レビュー是正: `clippy::too_many_arguments` を個々の引数
/// 展開ではなく構造体化で解消する。`AdamHyperparams`〈`fandhe_ai_autodiff::
/// optim::device_store`〉と同じ理由。`.claude/rules/coding-rust.md` の
/// `#[allow(clippy::…)]` 非追加方針に従う）。
///
/// `grad_avg` は `config.centered == true` の場合のみ、`momentum_buf` は
/// `config.momentum > 0.0` の場合のみ `Some` である必要がある
/// （`rmsprop_step_device` doc「エラー」節参照）。
pub struct RmsPropOptionalBuffers<'a> {
    /// centered RMSprop 用の勾配移動平均バッファ。
    pub grad_avg: Option<&'a mut DeviceBuffer<f32>>,
    /// momentum バッファ。
    pub momentum_buf: Option<&'a mut DeviceBuffer<f32>>,
}

/// [`BackendOps::lamb_step_device`] の 1 次・2 次モーメントバッファ束
/// （イシュー #2175・`RmsPropOptionalBuffers` と同じ `clippy::too_many_
/// arguments` 回避目的）。
pub struct LambMoments<'a> {
    /// 1 次モーメント（`m`）。
    pub m: &'a mut DeviceBuffer<f32>,
    /// 2 次モーメント（`v`）。
    pub v: &'a mut DeviceBuffer<f32>,
}

/// [`BackendOps::lamb_step_device`] の 1 ステップ分のハイパーパラメータ
/// （イシュー #2175）。
///
/// `step_size`／`bias_correction2_sqrt` はホストが `beta1_pow_t`／
/// `beta2_pow_t`（`f64` 逐次積）から事前計算した `f32` スカラーとして
/// 渡す（`AdamStepConfig` と同じ設計。カーネル内では `beta^t` を再計算
/// しない）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambStepConfig {
    /// 学習率（trust ratio `f = lr * ‖x‖ / ‖t‖` の計算にも使う）。
    pub lr: f32,
    /// 1 次モーメント（`m`）の指数移動平均係数 `β1`。
    pub beta1: f32,
    /// 2 次モーメント（`v`）の指数移動平均係数 `β2`。
    pub beta2: f32,
    /// 分母のゼロ除算防止項。
    pub eps: f32,
    /// L2 正則化係数（LAMB は paper 定義どおり更新方向 `u` へ coupled で
    /// 織り込む。`weight_decay == 0.0` では decay 項の演算自体を skip
    /// する）。
    pub weight_decay: f32,
    /// ホストで `(lr as f64 / bias_correction1) as f32` として事前計算
    /// した値。
    pub step_size: f32,
    /// ホストで `((1.0 - beta2_pow_t).sqrt()) as f32` として事前計算
    /// した値。
    pub bias_correction2_sqrt: f32,
}

/// param groups（イシュー #3837・設計 `docs/autodiff-param-groups-decision.md`
/// §19）向けの区間テーブル要素群。`DeviceParamStore` の連結バッファを
/// 「連続する同値ハイパラの区間」に分け、`*_step_device_grouped` へ 1 回の
/// 起動で渡す。各型は `numel`（区間の要素数）と、対応する `*StepConfig` の
/// うち group で変わる導出済みスカラーだけを持つ。
///
/// 契約: 区間 s の結果は「既存スカラーカーネルを、config の該当フィールドを
/// 区間の値で上書きして区間の部分範囲へ適用した結果」と演算順まで同一。
/// facade の安定性保証の外（内部型。facade は再エクスポートしない）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdStepSegment {
    /// 区間の要素数。
    pub numel: usize,
    /// 区間の学習率（`SgdStepConfig::lr` を上書き）。
    pub lr: f32,
    /// 区間の weight decay（`SgdStepConfig::weight_decay` を上書き）。
    pub weight_decay: f32,
}

/// [`SgdStepSegment`] の Adam／AdamW 版。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamStepSegment {
    /// 区間の要素数。
    pub numel: usize,
    /// 区間の `step_size`（`AdamStepConfig::step_size` を上書き）。
    pub step_size: f32,
    /// 区間の coupled weight decay（`AdamStepConfig::weight_decay` を上書き）。
    pub weight_decay: f32,
    /// 区間の `decay_factor`（`AdamStepConfig::decay_factor` を上書き）。
    pub decay_factor: f32,
}

/// [`SgdStepSegment`] の RmsProp 版。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsPropStepSegment {
    /// 区間の要素数。
    pub numel: usize,
    /// 区間の学習率。
    pub lr: f32,
    /// 区間の weight decay。
    pub weight_decay: f32,
}

/// [`SgdStepSegment`] の Adagrad 版。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradStepSegment {
    /// 区間の要素数。
    pub numel: usize,
    /// 区間の逓減後学習率（`AdagradStepConfig::clr` を上書き）。
    pub clr: f32,
    /// 区間の weight decay。
    pub weight_decay: f32,
}

/// [`SgdStepSegment`] の LAMB 版。LAMB の trust ratio は層単位の縮約のため、
/// 区間は統合せず 1 層 1 行（並びと数は層と一致させる）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambStepSegment {
    /// 層の要素数。
    pub numel: usize,
    /// 層の学習率。
    pub lr: f32,
    /// 層の `step_size`。
    pub step_size: f32,
    /// 層の weight decay。
    pub weight_decay: f32,
}

/// 常駐チェーンの MultiheadAttention forward（イシュー #4389。決定記録
/// `docs/compat-gpu-fit-entry-decision.md` §17）に渡す 4 本の射影と head 数の束。
///
/// `BackendOps::multihead_attention_forward_device_tracked` の引数を束ねて
/// `too_many_arguments` を避け、q・k・v・out の取り違えを名前で防ぐ。weight は `[E, E]`
/// （`x @ W` の向き。`nn::Linear` と同じ）、bias は `[E]`。bias は 4 つとも `Some` か
/// 4 つとも `None` でなければならない（`MultiheadAttentionVars::new` の契約と同じ）。
#[derive(Debug, Clone, Copy)]
pub struct MhaForwardDeviceParams<'a> {
    pub q_weight: DeviceBufferView<'a>,
    pub q_bias: Option<DeviceBufferView<'a>>,
    pub k_weight: DeviceBufferView<'a>,
    pub k_bias: Option<DeviceBufferView<'a>>,
    pub v_weight: DeviceBufferView<'a>,
    pub v_bias: Option<DeviceBufferView<'a>>,
    pub out_weight: DeviceBufferView<'a>,
    pub out_bias: Option<DeviceBufferView<'a>>,
    /// head 数 H。`E % H == 0` かつ `H > 0`。
    pub num_heads: usize,
}

/// 常駐チェーンの MultiheadAttention backward（イシュー #4390）が、勾配連結バッファのどこへ 8 本の
/// パラメータ勾配を書くかを表す offset の束（要素単位。各区間の長さは weight が `E*E`・bias が `E`）。
///
/// `BackendOps::multihead_attention_backward_device_tracked` の引数を束ねて `too_many_arguments` を避け、
/// q・k・v・out の取り違えを名前で防ぐ。bias の offset は [`MhaForwardDeviceParams`] の bias と同じく
/// 4 つとも `Some` か 4 つとも `None` でなければならない（params の bias の有無とも一致させる）。
/// 8 区間は互いに重ならず、バッファ長以内でなければならない（実装が書き込み前に検査する）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MhaBackwardGradOffsets {
    pub q_weight: usize,
    pub q_bias: Option<usize>,
    pub k_weight: usize,
    pub k_bias: Option<usize>,
    pub v_weight: usize,
    pub v_bias: Option<usize>,
    pub out_weight: usize,
    pub out_bias: Option<usize>,
}

/// Conv2d（`BackendOps::im2col`／`col2im`／`conv2d`）のパラメータ記述子
/// （イシュー #1764・設計 `docs/conv-ops-design.md` §8）。
///
/// `#[non_exhaustive]` はガードレール条件（`.claude/rules/security.md`
/// A08。公開 API 非破壊）を保ちながら将来フィールド追加を可能にする
/// ため（`GemmChecksum`・`ScatterReduce` と同方針）。フィールドは
/// コンストラクタ [`Conv2dParams::new`] 経由のみで設定し、各 getter
/// でアクセスする。
///
/// `kernel_size` を保持する理由: [`BackendOps::im2col`]／
/// [`BackendOps::col2im`] は `weight` を引数に取らない契約のため、
/// `kernel_size` を本構造体経由で渡さない限りカーネル寸法を知る手段が
/// ない（`Var::conv2d` が `weight.shape()[2..4]` から導出して構築する。
/// 公開 `Var::conv2d` シグネチャ自体には `kernel_size` 引数を追加しない。
/// 設計 doc §2 参照）。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Conv2dParams {
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
}

impl Conv2dParams {
    /// `kernel_size`／`stride`／`dilation`／`groups` の 0 を
    /// [`BackendError::InvalidArgument`] で拒否する（PyTorch
    /// `check_shape_forward` の non-positive stride／dilation／groups
    /// 拒否相当。設計 doc §3）。`padding` は上限なし（Conv は
    /// pooling と異なり `padding <= floor(kernel/2)` の制約を持たない。
    /// 設計 doc §0.2／§3 の意図的な差異）が、`2 * padding` の
    /// `usize` オーバーフローは `checked_mul` で拒否する。
    pub fn new(
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Result<Self, BackendError> {
        if kernel_size[0] == 0 || kernel_size[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Conv2dParams::new: kernel_size の各軸は 1 以上である必要がある".into(),
            ));
        }
        if stride[0] == 0 || stride[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Conv2dParams::new: stride の各軸は 1 以上である必要がある".into(),
            ));
        }
        if dilation[0] == 0 || dilation[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Conv2dParams::new: dilation の各軸は 1 以上である必要がある".into(),
            ));
        }
        if groups == 0 {
            return Err(BackendError::InvalidArgument(
                "Conv2dParams::new: groups は 1 以上である必要がある".into(),
            ));
        }
        for &p in &padding {
            p.checked_mul(2).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "Conv2dParams::new: 2 * padding が usize の範囲でオーバーフローする".into(),
                )
            })?;
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// カーネル空間サイズ `[kH, kW]`。
    pub fn kernel_size(&self) -> [usize; 2] {
        self.kernel_size
    }

    /// ストライド `[sH, sW]`。
    pub fn stride(&self) -> [usize; 2] {
        self.stride
    }

    /// パディング `[pH, pW]`（各軸の前後同一幅）。
    pub fn padding(&self) -> [usize; 2] {
        self.padding
    }

    /// dilation `[dH, dW]`。
    pub fn dilation(&self) -> [usize; 2] {
        self.dilation
    }

    /// グループ数。
    pub fn groups(&self) -> usize {
        self.groups
    }
}

/// Conv3d（`BackendOps::im2col3d`／`col2im3d`／`conv3d`）のパラメータ
/// 記述子（イシュー #2158・設計 `docs/conv-ops-design.md` §16）。
///
/// `Conv2dParams` の空間 2 軸〈H, W〉を 3 軸〈D, H, W〉へ一般化した
/// 兄弟型であり、`Conv2dParams` 自体は crates.io 公開済み型の同一性を
/// 保つため const generic 化・型エイリアス化しない（設計 doc §16「却下
/// した案」）。検査規則（0 拒否・`2*padding` の `checked_mul` 検査）は
/// `Conv2dParams::new` と同一。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Conv3dParams {
    kernel_size: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
}

impl Conv3dParams {
    /// `kernel_size`／`stride`／`dilation`／`groups` の 0 を
    /// [`BackendError::InvalidArgument`] で拒否する（`Conv2dParams::new`
    /// と同方針）。`2 * padding`（各軸独立）の `usize` オーバーフローも
    /// `checked_mul` で拒否する。
    pub fn new(
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> Result<Self, BackendError> {
        if kernel_size.contains(&0) {
            return Err(BackendError::InvalidArgument(
                "Conv3dParams::new: kernel_size の各軸は 1 以上である必要がある".into(),
            ));
        }
        if stride.contains(&0) {
            return Err(BackendError::InvalidArgument(
                "Conv3dParams::new: stride の各軸は 1 以上である必要がある".into(),
            ));
        }
        if dilation.contains(&0) {
            return Err(BackendError::InvalidArgument(
                "Conv3dParams::new: dilation の各軸は 1 以上である必要がある".into(),
            ));
        }
        if groups == 0 {
            return Err(BackendError::InvalidArgument(
                "Conv3dParams::new: groups は 1 以上である必要がある".into(),
            ));
        }
        for &p in &padding {
            p.checked_mul(2).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "Conv3dParams::new: 2 * padding が usize の範囲でオーバーフローする".into(),
                )
            })?;
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// カーネル空間サイズ `[kD, kH, kW]`。
    pub fn kernel_size(&self) -> [usize; 3] {
        self.kernel_size
    }

    /// ストライド `[sD, sH, sW]`。
    pub fn stride(&self) -> [usize; 3] {
        self.stride
    }

    /// パディング `[pD, pH, pW]`（各軸の前後同一幅）。
    pub fn padding(&self) -> [usize; 3] {
        self.padding
    }

    /// dilation `[dD, dH, dW]`。
    pub fn dilation(&self) -> [usize; 3] {
        self.dilation
    }

    /// グループ数。
    pub fn groups(&self) -> usize {
        self.groups
    }
}

/// Pooling（`BackendOps::max_pool2d`／`avg_pool2d`／
/// `adaptive_avg_pool2d`）のパラメータ記述子（イシュー #1728・設計
/// `docs/pooling-ops-design.md` §3）。
///
/// `Conv2dParams` と異なり `groups` を持たない（pooling はチャンネル
/// 独立の空間演算）。`ceil_mode`／`count_include_pad` は本構造体に
/// 含めない——`ceil_mode` は `Var::*_pool2d` 入口で `true` を拒否する
/// （設計 doc §11 スコープ外）契約フラグ、`count_include_pad` は
/// `avg_pool2d` の呼び出しごとの引数（同じ `Pool2dParams` を
/// `count_include_pad` の異なる呼び出しで再利用できるようにするため
/// 型に含めない）。
///
/// `#[non_exhaustive]` はガードレール条件（`.claude/rules/security.md`
/// A08。公開 API 非破壊）を保ちながら将来フィールド追加を可能にする
/// ため（`Conv2dParams` と同方針）。フィールドは
/// コンストラクタ [`Pool2dParams::new`] 経由のみで設定し、各 getter
/// でアクセスする。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Pool2dParams {
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
}

impl Pool2dParams {
    /// `kernel_size`／`stride`／`dilation` の 0 を
    /// [`BackendError::InvalidArgument`] で拒否する（`Conv2dParams::new`
    /// と同方針）。`stride` が `None` の場合は `kernel_size` と同値
    /// （PyTorch `nn.MaxPool2d`／`nn.AvgPool2d` の既定意味論）を使う。
    ///
    /// Conv とは異なり pooling は **`padding <= kernel_size / 2`**
    /// （`dilation` 非依存の整数除算・floor。設計 doc §3「padding 上限
    /// の根拠」）を要求する。`2 * padding` の `usize` オーバーフローも
    /// `checked_mul` で拒否する。
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        dilation: [usize; 2],
    ) -> Result<Self, BackendError> {
        if kernel_size[0] == 0 || kernel_size[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Pool2dParams::new: kernel_size の各軸は 1 以上である必要がある".into(),
            ));
        }
        let stride = stride.unwrap_or(kernel_size);
        if stride[0] == 0 || stride[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Pool2dParams::new: stride の各軸は 1 以上である必要がある".into(),
            ));
        }
        if dilation[0] == 0 || dilation[1] == 0 {
            return Err(BackendError::InvalidArgument(
                "Pool2dParams::new: dilation の各軸は 1 以上である必要がある".into(),
            ));
        }
        for i in 0..2 {
            let two_p = padding[i].checked_mul(2).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "Pool2dParams::new: 2 * padding が usize の範囲でオーバーフローする".into(),
                )
            })?;
            if two_p > kernel_size[i] {
                return Err(BackendError::InvalidArgument(format!(
                    "Pool2dParams::new: padding[{i}]（{}）は kernel_size[{i}]（{}）の半分以下である必要がある",
                    padding[i], kernel_size[i]
                )));
            }
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
        })
    }

    /// カーネル空間サイズ `[kH, kW]`。
    pub fn kernel_size(&self) -> [usize; 2] {
        self.kernel_size
    }

    /// ストライド `[sH, sW]`。
    pub fn stride(&self) -> [usize; 2] {
        self.stride
    }

    /// パディング `[pH, pW]`（各軸の前後同一幅）。
    pub fn padding(&self) -> [usize; 2] {
        self.padding
    }

    /// dilation `[dH, dW]`。
    pub fn dilation(&self) -> [usize; 2] {
        self.dilation
    }
}

/// GEMM epilogue で適用する activation 種別（TASK-12.1f・#203）。
///
/// [`BackendOps::gemm_bias_act`] の第 4 引数として渡す。CUTLASS 系実測
/// （epilogue 融合で平均 1.38〜1.45 倍。イシュー #203）が動機の
/// Linear+bias+ReLU 相当パターンを表現できれば TASK-12.1f の受け入れ
/// 条件を満たせるため、まず `Relu` のみを持つ。`#[non_exhaustive]` は
/// 公開 API 非破壊（ガードレール条件・`.claude/rules/security.md`）を
/// 保ちながら将来 `Gelu`／`Sigmoid` 等を追加できるようにするため
/// （呼び出し側の網羅的 match を破壊しない。`GemmError`・`ParityError`
/// と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// activation なし（bias 加算のみ、または恒等関数）。
    None,
    /// `max(x, 0)`。`BackendOps::relu` と同一の定義を epilogue 内で適用する。
    Relu,
    /// `1 / (1 + exp(-x))`（符号分岐形）。**epilogue 融合では未対応**
    /// （`gemm_bias_act`・`linear_forward_device*` 等は `Unsupported` で拒否する）。
    /// 常駐学習チェーン（`autodiff::DeviceParamStore::train_step_device_chain`。
    /// イシュー #4371）が `BackendOps::activation_forward_device_tracked` /
    /// `activation_backward_device_tracked` で使う種別選択子としてのみ有効。
    Sigmoid,
    /// `tanh(x)`。融合未対応・用途は [`Self::Sigmoid`] と同じ（イシュー #4371）。
    Tanh,
    /// GELU の誤差関数版（`x * Φ(x)`。PyTorch 既定 `approximate='none'`・
    /// `ScalarUnaryOp::Gelu` と同じ定義）。融合未対応・用途は [`Self::Sigmoid`] と同じ
    /// （常駐チェーンの種別選択子。イシュー #4372）。tanh 近似版（`GeluTanh`）は
    /// 意図的に表現しない（決定記録 `docs/compat-gpu-fit-entry-decision.md` §9）ため、
    /// チェーンは `gelu_tanh` を構造上受け取れない。backward の `src` は前活性値（他の種別と異なる）。
    Gelu,
}

/// [`BackendOps::binary_elementwise_device`] が適用する 2 項 elementwise
/// 演算の種別（イシュー #1584。`BackendOps::add`／`mul` と同一の演算を
/// [`DeviceBuffer`] 常駐のまま実行するための選択子）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation`／`MseReduction`
/// と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryElementwiseOp {
    /// `a + b`（`BackendOps::add` と同一の定義）。
    Add,
    /// `a * b`（`BackendOps::mul` と同一の定義）。
    Mul,
}

/// [`BackendOps::unary_elementwise_device`] が適用する単項 elementwise
/// 演算の種別（イシュー #1584。`BackendOps::relu`／`exp`／`tanh` と同一の
/// 演算を [`DeviceBuffer`] 常駐のまま実行するための選択子）。
///
/// `#[non_exhaustive]`: `BinaryElementwiseOp` と同方針。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryElementwiseOp {
    /// `max(x, 0)`（`BackendOps::relu` と同一の定義）。
    Relu,
    /// `exp(x)`（`BackendOps::exp` と同一の定義）。
    Exp,
    /// `tanh(x)`（`BackendOps::tanh` と同一の定義）。
    Tanh,
}

/// [`BackendOps::mse_loss`]／[`BackendOps::mse_loss_backward`] の縮約種別
/// （イシュー #1045・親イシュー #1043「カーネル融合・autodiff 実行モデル
/// の強化」）。
///
/// `fandhe_ai_autodiff::var::Reduction`（`Mean`／`Sum`）と同一の意味論を
/// 持つが、`tensor-core` → `autodiff` の逆依存は作れない（本ファイル
/// 冒頭コメント・`SgdStepConfig` と同じ整理）ため独立した型として定義
/// する。`autodiff` 側で `impl From<Reduction> for MseReduction` を用意し
/// 変換する（`var.rs` 参照）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation` と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MseReduction {
    /// 全要素平均（`Σ(pred−target)² / n`）。
    Mean,
    /// 全要素総和（`Σ(pred−target)²`）。
    Sum,
}

/// [`BackendOps::kl_div_loss`]／[`BackendOps::kl_div_loss_backward`] の
/// `target` 種別（イシュー #1738。親イシュー #1609「損失関数の拡張」）。
///
/// PyTorch `nn.KLDivLoss` は既定で `target` を確率（`Probabilities`）
/// として扱うが、`log_target=True` の場合は `target` を対数確率
/// （`LogProbabilities`）として受け取る（`Var::kl_div_loss_with_log_target`
/// 経由）。要素式・backward の `dInput`／`dTarget` 式が異なるため、
/// [`MseReduction`] とは独立にこの種別で分岐する（縮約種別自体は
/// [`MseReduction`] を共用する。`Mean`／`Sum` の意味論は KLDiv でも同一
/// のため）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`MseReduction` と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KlDivTarget {
    /// `target` は確率（PyTorch `log_target=False`。既定）。
    Probabilities,
    /// `target` は対数確率（PyTorch `log_target=True`）。
    LogProbabilities,
}

/// [`BackendOps::huber_loss`]／[`BackendOps::huber_loss_backward`] が
/// 計算する要素損失の種別（イシュー #1739）。`d = pred − target` として
/// `Huber`（PyTorch `nn.HuberLoss(delta)`）は二次分岐に `0.5·d²`・
/// 線形分岐に `delta·(|d| − 0.5·delta)` を使う。`SmoothL1`（PyTorch
/// `nn.SmoothL1Loss(beta)`）は同じ折れ点構造だが二次分岐が
/// `0.5·d²/beta` に `beta` でスケールされる点のみ異なる（`beta = 1.0`
/// のとき両者は一致する）。1 個の `Op::HuberLoss`／1 組のカーネルで両者を
/// 表現するための選択子（`delta`／`beta` はどちらも同じ `f32` 引数
/// スロットで渡す。呼び出し側の意味論は `delta`／`beta` という呼称の
/// 違いのみ）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation`／`MseReduction`
/// と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuberKind {
    /// PyTorch `nn.HuberLoss(delta)` 相当（二次分岐 `0.5·d²`）。
    Huber,
    /// PyTorch `nn.SmoothL1Loss(beta)` 相当（二次分岐 `0.5·d²/beta`）。
    SmoothL1,
}

/// [`BackendOps::bce_loss`]／[`BackendOps::bce_loss_backward`] の入力種別
/// （イシュー #1737。親イシュー #1609「損失関数の拡張」）。
///
/// `BCELoss`（PyTorch）は `input` を確率（`[0, 1]`）として扱うのに対し、
/// `BCEWithLogitsLoss` は `input` を未正規化の logits として受け取り
/// カーネル内で sigmoid を適用する（`log(sigmoid(x))` を素朴に
/// `ln(1/(1+exp(-x)))` で計算すると `x` が大きい負値のとき桁落ち・
/// overflow するため、数値安定な合成式（`x>=0`: `(1-y)·x + ln(1+exp(-x))`、
/// `x<0`: `-y·x + ln(1+exp(x))`。`max(x,0) - x·y + ln(1+exp(-|x|))` と
/// 数式として等価だが `x - x·y` の桁落ちを避けるため乗算のみで書く）
/// を使う。`docs/compat-api-scope.md` §1.2 損失行参照）。両者は forward
/// の要素式・backward の `dInput` 式が異なるため、[`MseReduction`] とは
/// 独立にこの入力種別で分岐する（縮約種別自体は [`MseReduction`] を
/// 共用する。`Mean`／`Sum` の意味論は BCE 系でも同一のため）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation`／`MseReduction`
/// と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BceKind {
    /// `input` は確率（`[0, 1]`）。`BCELoss` 相当。
    Probabilities,
    /// `input` は logits（範囲制約なし）。`BCEWithLogitsLoss` 相当
    /// （sigmoid をカーネル内に内包し数値安定な合成式で計算する）。
    Logits,
}

/// [`BackendOps::scatter`] が行う縮約種別（イシュー #1776）。
/// `torch.scatter`（`Overwrite`）と `torch.scatter_add`（`Add`）の
/// 差異を 1 メソッドへ集約する（`Var::scatter`／`Var::scatter_add` は
/// それぞれ本 enum の異なる値で共通実装 `scatter_impl` を呼ぶ）。
///
/// **`Add` の決定的集約順序・精度契約（実装側が必ず守ること）**:
/// `index`（同 shape の `src`）を row-major（`Tensor::contiguous()` と
/// 同じ末尾軸最速の C-order）で走査し、同一出力位置への複数回の書き込み
/// は「この走査順で逐次加算」した結果とする。出力位置ごとに `f64`
/// アキュムレータを `input[pos] as f64` で初期化し、走査順に
/// `acc += src[p] as f64` を適用したうえで、走査完了後に**1 回だけ**
/// `as f32` へ downcast する（`.claude/rules/coding-rust.md`
/// 「勾配の長軸縮約」節・要素積を伴わない単純な行方向和と同じ精度
/// 規律の先取り適用。CUDA は `double` アキュムレータ、Metal は
/// `crates/backend-metal/src/soft_f64.rs`〈イシュー #1659 で導入済みの
/// binary64 逐次和ソフトウェアエミュレーション〉が同じ契約を満たす
/// 既存手段として使える）。`Overwrite` はこの走査順で「最後に処理された
/// 値」が残る単純代入のため `f64` 昇格は不要。
///
/// 本 issue（#1776）の CPU 参照実装（`backend-cpu::gather_scatter`）・
/// ホストフォールバック（`autodiff::eval::scatter`）はいずれも単一
/// スレッド逐次ループでこの契約を実装する（並列化は将来の性能最適化
/// issue のスコープ・`.claude/rules/out-of-scope-tracking.md` 対象）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation`／`MseReduction`
/// と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterReduce {
    /// 上書き（`torch.scatter` 相当）。同一位置への複数回書き込みは
    /// row-major 走査順で最後に処理された値が残る。
    Overwrite,
    /// 加算（`torch.scatter_add` 相当）。上記の決定的集約契約
    /// （`f64` アキュムレータ・row-major 走査順の逐次加算）に従う。
    Add,
}

/// [`BackendOps::interpolate`] が適用するリサンプリング方式（イシュー
/// #1757）。現時点では `Nearest`（最近傍）のみ持つが、後続 #1762
/// （bilinear）が同じ足場（`Op::Interpolate`／`BackendOps::interpolate`）
/// を共有できるよう enum で受ける設計とする。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`ScatterReduce`／
/// `Activation` と同方針）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolateMode {
    /// 最近傍（`torch.nn.functional.interpolate(mode='nearest')`／
    /// `tf.image.resize(method='nearest')` 相当）。添字式は
    /// `src = (dst * in_size) / out_size`（整数除算＝床。PyTorch
    /// `mode='nearest'` は `floor(dst * (in/out))` を `f32` で計算する
    /// ため極端な形状で 1 要素ずれうる差異がある——本 variant は
    /// float を一切使わない整数演算のみで、3 バックエンド間で
    /// **構造的に bit 完全一致**する。`nearest-exact`〈`floor((dst+0.5)
    /// *in/out)`〉は対象外・別 variant として扱う）。
    Nearest,
    /// バイリニア（`torch.nn.functional.interpolate(mode='bilinear',
    /// align_corners=…)`／`tf.image.resize(method='bilinear')` 相当。
    /// イシュー #1762）。空間軸は**ちょうど 2 軸**（`size.len() == 2`。
    /// 末尾 2 軸 = `(H, W)`）限定——1 次元 `linear`／3 次元
    /// `trilinear`／`bicubic` は対象外（[`crate::ops_shape::
    /// interpolate_out_shape_for_mode`] が rank 違反を
    /// `ShapeError::RankMismatch` で拒否する）。
    ///
    /// 各出力位置は 4 個の入力近傍（`(y0,x0)`／`(y0,x1)`／`(y1,x0)`／
    /// `(y1,x1)`）を線形重み付けして合成する（`Nearest` と異なり
    /// 算術を含む）。座標・重みの単一情報源は
    /// [`crate::interpolate::bilinear_src_coord`]（`autodiff::eval`・
    /// `backend-cpu`・`backend-metal::interpolate_model` が共有する）。
    ///
    /// `scale = align_corners ? (in-1)/(out-1) : in/out`（`out<=1` の
    /// `align_corners=true` は `scale=0`。PyTorch
    /// `area_pixel_compute_scale` 相当）:
    /// - `align_corners=false`: `src = (dst + 0.5) * scale - 0.5`
    ///   （`src < 0` は `0` へクランプ）
    /// - `align_corners=true`: `src = dst * scale`
    ///
    /// `i0 = min(floor(src), in_size-1)`・`i1 = min(i0+1, in_size-1)`・
    /// `lambda1 = src - i0`（`src` をクランプした後の差。境界・
    /// `in_size==1` では `lambda1=0`）。ブレンドは
    /// `out = lerp(lerp(v00,v01,l1x), lerp(v10,v11,l1x), l1y)` を
    /// `fma` で構成する固定式順序（[`crate::interpolate`] doc 参照）。
    ///
    /// **受入契約は REQ-2 統一複合判定**（相対誤差 1e-3 未満 または
    /// 絶対誤差 1e-5 未満。`fandhe_ai_backend_cpu::parity::
    /// assert_parity`）であり `Nearest` のような bit 完全一致は
    /// 断言しない——NVRTC の `fmad` 既定契約（上書き禁止。
    /// `.claude/rules/coding-rust.md`）により GPU 側カーネルの丸めが
    /// Rust ホスト参照実装と一致しない可能性があるため。Rust 実装
    /// 同士（CPU ネイティブ ⟷ ホスト参照・Metal 逐語モデル ⟷ CPU）は
    /// 引き続き bit 完全一致を検証する。
    Bilinear {
        /// `true` なら入力・出力の四隅を一致させる（PyTorch
        /// `align_corners=True` 相当）。`false`（既定的に使われる値。
        /// PyTorch のデフォルトと同じ）はピクセル中心を基準にする
        /// half-pixel 変換を使う。
        align_corners: bool,
    },
    /// 最近傍・半ピクセルオフセット版（`torch.nn.functional.
    /// interpolate(mode='nearest-exact')` 相当。イシュー #2152）。
    /// 添字式は `src = min(floor((dst+0.5)*in/out), in-1)`（float を
    /// 使わない整数専用の等価式。単一情報源は [`crate::interpolate::
    /// nearest_exact_src_coord`]）。`Nearest`（`src = (dst*in)/out`）
    /// とは half-pixel オフセットの有無が異なるため一般に異なる添字
    /// を返す。`Nearest` と同じく算術を含まない純粋なコピー演算のため
    /// 3 バックエンド間で構造的に **bit 完全一致**する。
    NearestExact,
    /// 領域平均（`torch.nn.functional.interpolate(mode='area')`／
    /// `tf.image.resize(method='area')` 相当。adaptive average
    /// pooling と同型。イシュー #2152）。空間軸は任意（1..=rank）。
    /// 各出力位置の窓は [`crate::ops_shape::adaptive_window`]（forward
    /// ・backward 共有の単一情報源）が定める `[start, end)` で、窓内
    /// 平均は `f64` アキュムレータで蓄積し最後に 1 回だけ `f32` へ
    /// downcast する（`.claude/rules/coding-rust.md`「勾配の長軸縮約」
    /// 節と同じ精度規律の先取り適用）。`align_corners` は持たない
    /// （PyTorch と同じ——窓の定義自体が入出力比から決まるため）。
    Area,
    /// 線形（1 軸。`torch.nn.functional.interpolate(mode='linear')`
    /// 相当。イシュー #2152）。空間軸は**ちょうど 1 軸**
    /// （[`crate::ops_shape::interpolate_out_shape_for_mode`] が
    /// `size.len() != 1` を `ShapeError::RankMismatch` で拒否する）。
    /// 座標は [`crate::interpolate::bilinear_src_coord`]（1 軸分の
    /// 呼び出し）、ブレンドは [`crate::interpolate::linear_blend`]
    /// （`Bilinear` の行方向補間と同じ式）を単一情報源として使う。
    Linear {
        /// `Bilinear::align_corners` と同じ意味（1 軸版）。
        align_corners: bool,
    },
    /// 三線形（3 軸。`torch.nn.functional.interpolate(mode=
    /// 'trilinear')` 相当。イシュー #2152）。空間軸は**ちょうど 3 軸**
    /// （`(D, H, W)`）。8 個の入力近傍を [`crate::interpolate::
    /// trilinear_blend`]（`z0`／`z1` 面をそれぞれ `bilinear_blend` で
    /// 合成し `linear_blend` で z 軸方向に結ぶ固定順序）で合成する。
    Trilinear {
        /// `Bilinear::align_corners` と同じ意味（3 軸版）。
        align_corners: bool,
    },
    /// 双三次（2 軸・16 tap。`torch.nn.functional.interpolate(mode=
    /// 'bicubic')` 相当。イシュー #2152）。空間軸は**ちょうど 2 軸**
    /// （`(H, W)`）。cubic convolution（`A = -0.75`。PyTorch と同一
    /// 係数）の 4-tap を x／y 軸それぞれに適用する（単一情報源は
    /// [`crate::interpolate::bicubic_src_taps`]／[`crate::interpolate::
    /// bicubic_blend`]）。`align_corners=false` でも `src<0` を
    /// クランプしない（PyTorch `area_pixel_compute_source_index(...,
    /// cubic=true)` と同じ契約——cubic 補間は `[-1,0,1,2]` の近傍参照
    /// が必要なため。`bicubic_src_taps` doc 参照）。出力値はクランプ
    /// しない（overshoot を許す。PyTorch と同じ）。
    Bicubic {
        /// `Bilinear::align_corners` と同じ意味（2 軸版）。
        align_corners: bool,
    },
}

/// [`BackendOps::captured_segment_key`]／[`BackendOps::run_captured_sgd_step_segment`]
/// が扱う 1 個のデバイスバッファの識別子（イシュー #1349・親 #1348・
/// ルート #1341 → #1269）。
///
/// CUDA Graph capture は「同じアドレス・同じ要素数のバッファへ、同じ
/// カーネル引数で launch する」ことを再利用の前提とする（`docs/
/// backend-cuda-graph-step-capture-design.md` §4.4）。`addr` はバックエンド
/// 実装（`backend-cuda::ops::CudaBackendOps`）がバッファのハンドルから
/// 取り出す値で、`tensor-core` 自体はその由来（`cudarc::driver::
/// DevicePtr::device_ptr` 等）を知らない・関与しない（バックエンド非依存
/// の型として定義するため）。`numel == 0`（空バッファ）は `addr == 0` で
/// 表す契約とする（呼び出し元がゼロ要素バッファを capture 対象に含めた
/// 場合の識別に使う。実際に capture するかどうかの判断＝空 graph の回避
/// は呼び出し元〈`run_captured_sgd_step_segment` 実装〉の責務）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SegmentResource {
    /// バックエンド固有のバッファ識別子（CUDA では device pointer）。
    pub addr: u64,
    /// バッファの要素数。
    pub numel: usize,
}

/// capture 済み CUDA Graph の再利用可否を判定するキー（イシュー #1349）。
///
/// `generation` はバックエンドの poison 状態機械の世代
/// （`backend-cuda::context_cache::current_generation` 等）と一致させる
/// ことで、`invalidate` による回復（poison → 新世代）を跨いだ古い graph
/// を再利用しない（世代不一致は「別のデバイスコンテキストのグラフ」を
/// 意味し、キャッシュ側で evict する）。`config_key` は当該区間の
/// カーネル起動パラメータ（学習率等のハイパーパラメータ・`is_first_step`
/// 等の分岐フラグ）を呼び出し元が `u64` へ畳み込んだ値で、設定変更を
/// 検出して再 capture を促す。`resources` は区間が触れる全バッファの
/// [`SegmentResource`]（`Vec` の順序も含めて比較する。同じ集合でも順序が
/// 異なれば別キー＝別 graph として扱う。これは呼び出し元が毎回同じ順序で
/// 構築する契約であるため実害はなく、`Hash`/`Eq` の実装を単純に保つ
/// ための割り切り）。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SegmentKey {
    /// バックエンドの poison 状態機械の世代（世代不一致の古い graph を
    /// 再利用しないためのキー要素）。
    pub generation: u64,
    /// 当該区間のカーネル起動パラメータを畳み込んだ値（設定変更の検出）。
    pub config_key: u64,
    /// 当該区間が触れる全バッファの識別子（順序を含めて比較する）。
    pub resources: Vec<SegmentResource>,
}

/// [`BackendOps::run_captured_sgd_step_segment`] が実際に capture したか、
/// 既存の graph を再生（replay）しただけかを呼び出し元へ伝える（イシュー
/// #1349。呼び出し元の launch 回数計測・テストでの制御フロー検証に使う）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentRun {
    /// 新規に stream capture → instantiate → 初回 launch した。
    Captured,
    /// 既存のキャッシュ済み graph を launch（再生）した。
    Replayed,
}

/// [`TrainChainCapturePlan`] の 1 層分の記述（イシュー #3260）。`w_offset`・`bias_offset` は
/// 連結パラメータバッファ（`params`）内の要素オフセットで、weight の形状は `[k, n]`、bias は `[n]`。
/// 活性化は `DeviceParamStore::train_step_device_chain` と同じく、最後の層以外が
/// [`Activation::Relu`]・最後の層が [`Activation::None`] に限られる（呼び出し元が検証済み）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainChainCaptureLayer {
    /// weight（`[k, n]`）の `params` 内オフセット。
    pub w_offset: usize,
    /// 入力幅。
    pub k: usize,
    /// 出力幅。
    pub n: usize,
    /// bias（`[n]`）の `params` 内オフセット。bias なしは `None`。
    pub bias_offset: Option<usize>,
    /// 層の活性化。
    pub act: Activation,
}

/// 非 capture の学習チェーン（複数の driver 呼び出しの列）が実行中であることを、バックエンドの
/// Graph capture 排他機構へ表明する RAII スコープ（イシュー #3596）。
/// [`BackendOps::begin_device_chain_scope`] が返し、drop で排他区間が終わる。
///
/// 呼び出し元は autodiff の `DeviceParamStore::train_step_device_chain` のみ。CUDA はスコープの
/// 間 ordinal の in-flight トークンを 1 つ持ち続け、別スレッドの capture 開始（in-flight ドレイン）が
/// チェーンの完走を待ち、capture 開始後の新しいチェーンは書き込み前に一過性エラーで拒否される。
///
/// - **`Send` ではない**: 実体は thread-local な深度カウンタと対で動くため、別スレッドでの drop は
///   カウンタを壊す（`PhantomData<*const ()>` で型として禁止する）。
/// - `mem::forget` してはならない（in-flight が戻らず capture・invalidate が永久に待つ）。
/// - capture 試行（`train_chain_captured`）と待機（`wait_device_capture_idle`）はスコープの**外**で
///   呼ぶ（自スレッドがトークンを持つと capture 開始は `InvalidArgument` で拒否される）。
/// - 内部クレート用の API であり facade には公開しない。
#[must_use = "drop した時点で排他区間が終わる。チェーンを抜けるまで変数に束縛して保持すること"]
pub struct DeviceChainScope {
    _guard: Option<Box<dyn std::any::Any>>,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl DeviceChainScope {
    /// 排他の保持を持たないスコープ（既定実装・legacy stream 用）。
    pub fn none() -> Self {
        Self {
            _guard: None,
            _not_send: std::marker::PhantomData,
        }
    }

    /// バックエンド実装が排他の実体（drop で解放される値）を包んで返す。
    pub fn holding(guard: Box<dyn std::any::Any>) -> Self {
        Self {
            _guard: Some(guard),
            _not_send: std::marker::PhantomData,
        }
    }

    /// 排他の実体を保持しているか（テスト・診断用）。
    pub fn is_holding(&self) -> bool {
        self._guard.is_some()
    }
}

impl std::fmt::Debug for DeviceChainScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceChainScope")
            .field("holding", &self.is_holding())
            .finish()
    }
}

/// [`BackendOps::train_chain_captured`] に渡す、学習 1 step 全体（forward・MSE・backward・SGD）が
/// 触れる全リソースの束（イシュー #3260。決定記録 `docs/backend-cuda-graph-step-capture-design.md`
/// §8）。任意クロージャを受け取らず触れるバッファを全て明示する固定形にするのは、
/// `run_captured_sgd_step_segment` の codex-review P0 指摘（区間本体がリソース一覧に無い
/// バッファへ触れる抜け道の排除。§4.3）と同じ理由による。
///
/// 配列系フィールドの並びは `DeviceParamStore` の `TrainChainBufs` と同じ: `outs` は層順、
/// `d_input`（`[k, m]`）と `masked`（`[m, k]`）は層 `n-1, n-2, .., 1` の順（生成順）。
pub struct TrainChainCapturePlan<'a> {
    /// 常駐入力 `x`（`[m, k0]`）。
    pub x: &'a DeviceBuffer<f32>,
    /// 常駐目標 `y`（`[m, n_last]`）。
    pub y: &'a DeviceBuffer<f32>,
    /// 全パラメータの連結バッファ（SGD が更新する）。
    pub params: &'a mut DeviceBuffer<f32>,
    /// 層の記述（層順）。
    pub layers: &'a [TrainChainCaptureLayer],
    /// 勾配の連結バッファ（`params` と同形）。
    pub grad: &'a mut DeviceBuffer<f32>,
    /// momentum バッファ（momentum 無効なら `None`）。
    pub velocity: Option<&'a mut DeviceBuffer<f32>>,
    /// 層ごとの出力（`[m, n_i]`）。
    pub outs: &'a mut [DeviceBuffer<f32>],
    /// MSE の出力側勾配（`[m, n_last]`）。
    pub dpred: &'a mut DeviceBuffer<f32>,
    /// 層ごとの d_input（層 `n-1` から `1` の順）。
    pub d_input: &'a mut [DeviceBuffer<f32>],
    /// 層ごとの ReLU マスク後勾配（同順）。
    pub masked: &'a mut [DeviceBuffer<f32>],
    /// loss スカラー（1 要素）。
    pub loss: &'a mut DeviceBuffer<f32>,
    /// MSE backward の係数（`mse_loss_scale` の値）。
    pub mse_scale: f32,
    /// SGD の設定（`is_first_step` を含む）。
    pub sgd: SgdStepConfig,
    /// 失敗トークン（`*_tracked` 部品へ渡す）。
    pub token: &'a DispatchFailureCell,
}

/// [`BackendOps::gemm_checksum`] の読み戻しモード（イシュー #1339）。
///
/// framework-compare の gemm 計測窓では、GEMM 出力 `C = A@B` を毎反復
/// ホストへ D2H した上で「縮退検出用の全要素和（checksum）」をホスト側
/// `f64` 逐次和で求め直しており、`docs/perf/cuda-gemm-reuse-phase-
/// breakdown.md`・`metal-gemm-reuse-phase-breakdown.md` の実測でこの
/// `host_copy`＋`checksum` の 2 段がハーネス計測窓の 66〜75% を占める
/// ことが確定した（イシュー #1338 承認）。本 enum は「毎反復は checksum
/// のみ 8 バイト読み戻す」（`ChecksumOnly`）か「加えて `C` 自体もホストへ
/// download する」（`WithOutput`。末尾反復の parity 検証用）かを選ぶ。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChecksumReadout {
    /// checksum（8 バイト）のみ読み戻す。`output` は `None`。
    ChecksumOnly,
    /// checksum に加えて `C` 全体もホストへ download する。
    WithOutput,
}

/// [`BackendOps::gemm_checksum`] の戻り値。`checksum` は `C = A@B`
/// （論理領域 `m×n`）の全要素和を **`f64`（Metal は Neumaier 補償和で
/// `f64` 相当）アキュムレータ・固定順序**で求めた値（決定的。同一入力・
/// 同一カーネル選択であれば bit 決定的に同じ値を返す契約。CPU／CUDA／
/// Metal の各実装 doc 参照）。`output` は
/// [`ChecksumReadout::WithOutput`] のときのみ `Some`（[`BackendOps::gemm`]
/// と bit 同一の `Tensor<f32>`）。
#[derive(Debug, Clone)]
pub struct GemmChecksum {
    /// `C` の全要素和（f64 アキュムレータ・固定順序で決定的）。
    pub checksum: f64,
    /// [`ChecksumReadout::WithOutput`] のときのみ `Some`。
    pub output: Option<Tensor<f32>>,
}

/// [`BackendOps::linalg_qr`] の戻り値（イシュー #1621。`docs/
/// autodiff-linalg-design.md`）。`torch.linalg.qr(mode="reduced")` と
/// 同じ reduced QR（`A: [m,n]` → `q: [m,k]`・`r: [k,n]`、`k = min(m,n)`）。
/// `r` の対角は非負に正規化する（`fandhe_ai_autodiff::eval::linalg`
/// と本クレートの実装が同一符号規約を採る契約。設計文書 §3.5「符号・
/// ゲージ規約」）。フィールドは `pub`（`MseReduction`／`Activation` の
/// ような `#[non_exhaustive]` enum ではなく、バックエンド実装が値を
/// 直接構築する struct のため。`GemmChecksum` と同方針）。
#[derive(Debug, Clone)]
pub struct QrFactors {
    /// `[m, k]`（`k = min(m, n)`）。列直交（`QᵀQ ≈ I_k`）。
    pub q: Tensor<f32>,
    /// `[k, n]`（`k = min(m, n)`）。上三角・対角非負。
    pub r: Tensor<f32>,
}

/// [`BackendOps::linalg_svd`] の戻り値（イシュー #1621）。
/// `torch.linalg.svd(A, full_matrices=False)` と同じ reduced SVD
/// （`A: [m,n]` → `u: [m,k]`・`s: [k]`・`vh: [k,n]`、`k = min(m,n)`）。
/// `s` は降順（同値は安定ソート）に正規化する契約（設計文書 §3.5）。
#[derive(Debug, Clone)]
pub struct SvdFactors {
    /// `[m, k]`（`k = min(m, n)`）。列直交。
    pub u: Tensor<f32>,
    /// `[k]`。特異値（降順・非負）。
    pub s: Tensor<f32>,
    /// `[k, n]`（`k = min(m, n)`）。行直交（`V^T`）。
    pub vh: Tensor<f32>,
}

/// [`BackendOps::linalg_eigh`] の戻り値（イシュー #2150。`docs/
/// autodiff-linalg-ops-decision.md`）。`torch.linalg.eigh(UPLO='L')` と
/// 同じ対称固有値分解（`A: [n,n]` → `eigenvalues: [n]`〈昇順〉・
/// `eigenvectors: [n,n]`〈列が固有ベクトル〉）。各固有ベクトル列は
/// 最大絶対値成分（同値は最小添字）が正になるよう符号を正規化する
/// 契約（`fandhe_ai_autodiff::eval::linalg` と本クレートの実装が同一
/// 符号規約を採る。`QrFactors`／`SvdFactors` と同方針）。
#[derive(Debug, Clone)]
pub struct EighFactors {
    /// `[n]`。固有値（昇順・同値は安定順）。
    pub eigenvalues: Tensor<f32>,
    /// `[n, n]`。列が固有ベクトル（列直交・単位長）。
    pub eigenvectors: Tensor<f32>,
}

/// [`BackendOps::linalg_slogdet`] の戻り値（イシュー #2150）。
/// `torch.linalg.slogdet` と同じ `(sign, log|det A|)` の組
/// （`A: [n,n]` → ともにスカラー `[]`）。
#[derive(Debug, Clone)]
pub struct SlogdetFactors {
    /// `[]`。行列式の符号（`-1.0`／`0.0`／`1.0`）。
    pub sign: Tensor<f32>,
    /// `[]`。`ln|det A|`（`sign == 0.0` の場合は `-inf`）。
    pub logabsdet: Tensor<f32>,
}

/// [`BackendOps::linalg_matrix_norm`] が計算する行列ノルムの種類
/// （イシュー #1621。`torch.linalg.matrix_norm` の `ord` 引数のうち
/// facade が対応する 5 種）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`Activation`／`MseReduction`
/// と同方針）。将来 `ord=p`（任意次数）・`dim` 指定版を追加しうる
/// （設計文書「スコープ外」節）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixNormOrd {
    /// Frobenius ノルム（`√Σ a_ij²`）。
    Fro,
    /// 最大絶対列和（`max_j Σ_i |a_ij|`）。
    One,
    /// 最大絶対行和（`max_i Σ_j |a_ij|`）。
    Inf,
    /// 核ノルム（特異値の総和）。
    Nuc,
    /// スペクトルノルム（最大特異値）。
    Spectral,
}

/// [`BackendOps::vector_norm`] が計算するベクトルノルムの種類
/// （イシュー #1723。`torch.norm`／`tf.norm` の L1／L2 相当。
/// [`MatrixNormOrd`] と対をなすがこちらは軸方向縮約〈`dim:
/// Option<usize>`〉を持つ点が異なるため別 enum とする）。
///
/// `#[non_exhaustive]`: 公開 API 非破壊（ガードレール条件・
/// `.claude/rules/security.md`）を保つため（`MatrixNormOrd` と同方針）。
/// 将来 `Lp`（任意次数）を追加しうる（実装計画 §8「スコープ外」節）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorNormOrd {
    /// L1 ノルム（`Σ |x_i|`）。
    L1,
    /// L2 ノルム（`√Σ x_i²`）。
    L2,
}

/// [`BackendOps::gru_backward`] の戻り値型エイリアス（イシュー #1647）。
/// `(d_pre_i, d_pre_h, dh_prev_direct)`（順に `[B, 3H]`・`[B, 3H]`・
/// `[B, H]`）。`clippy::type_complexity` 回避のための命名（doc は
/// `gru_backward` 側に集約する）。
pub type GruBackwardOutput = (Tensor<f32>, Tensor<f32>, Tensor<f32>);

/// [`BackendOps::layer_norm_backward`] の戻り値型エイリアス（イシュー
/// #1950）。`(dx, dw, db)`（`dx` は shape 恒等・`dw`／`db` は
/// `weight`／`has_bias` に応じて `Some`／`None`）。[`GruBackwardOutput`]
/// と同じ `clippy::type_complexity` 回避のための命名（doc は
/// `layer_norm_backward` 側に集約する）。
pub type LayerNormBackwardOutput = (Tensor<f32>, Option<Tensor<f32>>, Option<Tensor<f32>>);

/// [`BackendOps::unique_ext`] の戻り値型（イシュー #2153・親 #2131）。
/// `torch.unique`（`return_inverse`／`return_counts`／`dim` 指定）・
/// `torch.unique_consecutive` を合わせた拡張版 unique の出力を常に
/// 3 出力（`values`・`inverse`・`counts`）として返す（呼び出し元が
/// 要求しなかった出力の破棄は `autodiff` 層〈`fandhe_ai_autodiff::
/// topk_unique_ops`〉が行い、バックエンド署名は単純化する）。契約の
/// 詳細（群化キー・±0／NaN の扱い・退化ケース）は
/// [`BackendOps::unique_ext`] doc・`docs/autodiff-topk-unique-ops-
/// decision.md` を正とする。
#[derive(Debug, Clone)]
pub struct UniqueExtOutput {
    /// 一意値集合（`sorted=True`。`dim` 指定時は軸 `dim` のスライス
    /// 単位で重複除去した値、`dim=None` は平坦化した値）。
    pub values: Tensor<f32>,
    /// 各入力要素（`dim` 指定時は各スライス）が属する `values` の
    /// 添字（`torch.unique(..., return_inverse=True)` 相当）。
    pub inverse: Tensor<i32>,
    /// `values` の各要素（スライス）の出現回数
    /// （`torch.unique(..., return_counts=True)` 相当）。
    pub counts: Tensor<i32>,
}

/// [`BackendOps::relu_backward_mask_device`] が `g` の格納形をどう読むか
/// （イシュー #3218・設計 `docs/train-step-resident-parts-design.md` §3）。
/// `RowMajor` は格納形をそのまま、`Transposed` は格納 `[r, c]` を論理
/// `[c, r]` として転置して読む。行列系のデバイス常駐 API（#3220・#3221・
/// #3223）が共有する。`#[non_exhaustive]` のため追加は非破壊。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMatrixLayout {
    /// 格納形をそのまま行優先で読む。
    RowMajor,
    /// 格納 `[r, c]` を論理 `[c, r]` として読む。
    Transposed,
}

/// 常駐チェーンの Embedding backward（[`BackendOps::embedding_backward_device_tracked`]。イシュー #4388）が
/// 書く勾配の置き場。`grad[offset .. offset + num_embeddings * D)` が重み `[V, D]` の勾配範囲で、
/// `padding_idx` の行は 0 に上書きする（`Var::embedding` の VJP と同じ意味論）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingGradTarget {
    /// 勾配連結バッファ内の重み勾配の先頭位置（要素単位）。
    pub offset: usize,
    /// 重みの行数 `V`（ids の範囲検査の上限）。
    pub num_embeddings: usize,
    /// 勾配を流さない行（`Some(p)` は `p < V` が必要）。
    pub padding_idx: Option<usize>,
}

/// 各バックエンド（CPU／CUDA／Metal）が実装するカーネル入口
/// （`docs/public-api-design.md` §4.2。差分はモジュール冒頭コメント参照）。
///
/// object-safe に設計している（`&dyn BackendOps` として扱える。
/// [`ops_for`] が複数バックエンドを横断して選択する際に使用する）。
/// v1 は PoC-v2-5 実測 API（`MetalOps`）のスコープに合わせて `f32` 固定
/// とする（f16 経路のジェネリック化は §4.2 6-8 のとおり保留）。
///
/// 公開 API はすべて safe。`unsafe` は各バックエンド実装内部の FFI 境界
/// （`cudarc`・`objc2` 系呼び出し）に閉じ込める
/// （`.claude/rules/coding-rust.md`）。
pub trait BackendOps {
    /// このインスタンスが対応する [`Device`]（呼び出し元がログ・
    /// エラーメッセージで識別するために使う）。
    fn device(&self) -> Device;

    /// このバックエンドの [`MemoryOps`]（確保・アップロード・ダウンロード）
    /// 実装への参照（イシュー #935・`docs/device-resident-update-design.md`
    /// §3.1）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は `None`（`MemoryOps` を持たない）。`BackendOps` を
    /// `MemoryOps` の supertrait にする案（`buffer.rs` モジュール冒頭
    /// コメント旧稿）は crates.io 公開済み trait への破壊的変更となる
    /// ため不採用と確定した（設計文書 §3.1）。本デフォルトメソッド追加は
    /// `gemm_bias_act`／`run_fused` と同じ非破壊拡張パターン（`BackendOps`
    /// を実装する外部クレートは何もしなくても既存実装のままコンパイル
    /// が通る）。
    ///
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::new` が
    /// `tape.ops().memory_ops()` を呼び、`None` の場合は
    /// [`BackendError::Unsupported`] としてデバイス常駐パラメータ更新を
    /// 拒否する（fail-closed。「`memory_ops()` を呼ぶフォールバック合成は
    /// 設けない」という設計文書 §3.2 改訂の確定事項に従い、`Some` を返す
    /// バックエンドのみがこの経路をサポートする）。CPU／CUDA／Metal の 3
    /// バックエンドはいずれも本デフォルトを `Some(self)` へオーバーライド
    /// する（各バックエンドクレートの `ops.rs` 参照）。
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        None
    }

    /// `f64` 演算本体（[`TypedOps<f64>`]）への capability accessor
    /// （イシュー #1687・`docs/backend-dtype-dispatch-design.md`）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は `None`（f64 演算未対応。fail-closed）。`memory_ops` と同じ
    /// 非破壊拡張パターンで、`BackendOps` を実装する外部クレートは何も
    /// しなくても既存実装のままコンパイルが通る。CPU 実装は #1697 が
    /// `Some(self)` へオーバーライドする。
    fn typed_ops_f64(&self) -> Option<&dyn TypedOps<f64>> {
        None
    }

    /// `half::f16` 演算本体（[`TypedOps<f16>`]）への capability accessor。
    /// 同上のデフォルト（`None`）。CPU 実装は #1698 が担当する。
    fn typed_ops_f16(&self) -> Option<&dyn TypedOps<f16>> {
        None
    }

    /// `half::bf16` 演算本体（[`TypedOps<bf16>`]）への capability
    /// accessor。同上のデフォルト（`None`）。CPU 実装は #1699 が担当する。
    fn typed_ops_bf16(&self) -> Option<&dyn TypedOps<bf16>> {
        None
    }

    /// dtype 変換カーネル（[`CastOps`]）への capability accessor
    /// （イシュー #1750・`docs/tensor-core-cast-design.md`）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は `None`（cast 未対応。`crate::cast::cast_from_f32`／
    /// `cast_to_f32`〈ホスト参照実装〉へフォールバックする契約は
    /// `autodiff` 側のヘルパーが担う）。`typed_ops_f64` 等と同じ
    /// 非破壊拡張パターンで、`BackendOps` を実装する外部クレートは
    /// 何もしなくても既存実装のままコンパイルが通る。CPU 実装は
    /// 本イシューが `Some(self)` へオーバーライドする
    /// （`backend-cpu::cast::CastOps` 実装参照）。
    fn cast_ops(&self) -> Option<&dyn CastOps> {
        None
    }

    /// SGD の 1 パラメータ分の更新をデバイス上で in-place に実行する
    /// （イシュー #935・`docs/device-resident-update-design.md` §3.2）。
    ///
    /// `param`／`grad`／`velocity`（momentum 有効時のみ）はいずれも
    /// このバックエンド自身が確保した [`DeviceBuffer<f32>`]
    /// （[`MemoryOps::alloc_zeroed`]／[`MemoryOps::upload`] の戻り値）を
    /// 要求する契約。呼び出し元（`fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore::step`）は毎ステップ `grad` のみをアップロードし
    /// `param`／`velocity` は前ステップから使い回すことで、param の
    /// ホスト再アップロードを排除する（本イシューの受け入れ条件）。
    ///
    /// **呼び出し元は全パラメータを連結した単一バッファで 1 回だけ呼ぶ**
    /// （イシュー #1023「パラメータ横断の単一連結バッファ化」）。
    /// `param`／`grad`／`velocity` はいずれもパラメータ数だけ個別に渡す
    /// のではなく、`DeviceParamStore` が全パラメータを 1 本の shape
    /// `[total_numel]` バッファへ連結して常駐させ、`step()` ごとに本
    /// メソッド（`sgd_step_device_tracked` 経由）を 1 回だけ起動する。
    /// 本メソッド自体は要素単位で shape 非依存に定義されているため、
    /// この呼び出し規約変更はシグネチャ・カーネル実装（CPU／CUDA／
    /// Metal のいずれも）に一切変更を要求しない。
    ///
    /// 更新式は `fandhe_ai_autodiff::optim::sgd`（`Sgd::step` ホスト参照
    /// 実装）と同一の項順序（weight_decay → momentum〈`is_first_step` で
    /// `b ← g` 分岐〉→ nesterov → 減算）を 3 バックエンドで揃える契約
    /// （設計文書 §5.2）。カーネル境界検査は省略しない（REQ-8・
    /// `.claude/rules/coding-rust.md`）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed
    /// （`memory_ops()` を呼ぶフォールバック合成は設けない。設計文書
    /// §3.2 改訂）。CPU／CUDA／Metal はこのデフォルトを実カーネルで
    /// オーバーライドする。
    ///
    /// # エラー
    /// - `param`／`grad`／`velocity` のいずれかがこのバックエンドの
    ///   ハンドル型へダウンキャストできない・デバイスが一致しない →
    ///   [`BackendError::DeviceMismatch`]
    /// - shape が一致しない → [`BackendError::ShapeMismatch`]
    /// - `config.momentum != 0.0` なのに `velocity` が `None` →
    ///   [`BackendError::Unsupported`]
    fn sgd_step_device(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _velocity: Option<&mut DeviceBuffer<f32>>,
        _config: &SgdStepConfig,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "sgd_step_device: default fail-safe (no in-place SGD kernel available)".into(),
        ))
    }

    /// [`BackendOps::sgd_step_device`] と同型だが、Metal のコマンド
    /// バッファ共有（イシュー #1017・`docs/backend-metal-command-
    /// batching-design.md`）向けに共有失敗トークン
    /// [`DispatchFailureCell`] を追加引数として受け取る非破壊拡張
    /// （`gemm_bias_act`／`run_fused` と同じ「デフォルトメソッド追加」
    /// パターン。`BackendOps` の SemVer 非破壊拡張）。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`BackendOps::sgd_step_device`] へ
    /// そのまま委譲する。CPU は dispatch ごとに同期実行するため実行時
    /// エラーが呼び出し元に即座に返り、遅延失敗トークンを必要としない
    /// （このデフォルトのままでよい）。CUDA はイシュー #1013
    /// （`docs/backend-cuda-async-execution-design.md` §5）でカーネル
    /// 起動直後の都度 `synchronize()` を除去し非同期実行契約へ移行した
    /// が、本 `token`（`DispatchFailureCell`）は使わずオーバーライドも
    /// しない（このデフォルトのまま）。`backend-cuda::context_cache` は
    /// ordinal 単位の poison 状態機械（`begin_driver_call`／
    /// `observe_driver_result`／`observe_cuda_result`／`is_poisoned`。
    /// 単一ストリームの FIFO 順序保証を前提に sticky エラー観測時点で
    /// ordinal を poison する設計）を備え、PR #1064（イシュー #1013 の
    /// codex-review P0 指摘への対応）で `backend-cuda::ops`／
    /// `backend-cuda::memory` の `BackendOps`／`MemoryOps` 実装境界
    /// （`with_driver_call` ヘルパー）へ結線済みである
    /// （`docs/backend-cuda-async-execution-design.md` §12）。
    /// これにより、`sgd_step_device` 自身のカーネル起動が sticky な
    /// 実行時エラーを引き起こした場合、その ordinal 上で最初に
    /// `observe_cuda_result` が観測した時点（同一ステップの起動自体・
    /// 別の同一ステップ内 driver 呼び出し・または別テンソル演算の
    /// いずれか）で poison 化され、以降の `sgd_step_device` 呼び出しは
    /// `begin_driver_call` の拒否により `Err` を返す。`DeviceParamStore::
    /// step` は `sgd_step_device_tracked` が返す `Err` を常に
    /// `poisoned.store(true, ..)` へ変換する（`device_store.rs`
    /// `step` 実装参照）ため、この `Err` は必ず `StorePoisoned` への
    /// 自己遷移につながる。ただし検出は「次に同一 ordinal 上で
    /// driver 呼び出しが起きた時点」に限られ、poison からの**回復**
    /// （`context_cache::invalidate_with` の呼び出し）は #1062 へ
    /// 引き継いだままである。Metal のみ
    /// `backend-metal::ops::MetalBackendOps` がオーバーライドし、
    /// `MetalContext::encode` と**同一ロック区間で** `token` をバッチへ
    /// 登録する（encode と登録の間に別スレッドの `synchronize` が
    /// 割り込む競合を防ぐ。設計文書 §3.7 (2)）。
    ///
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::step`
    /// が呼び出し元となり、自身が保持する `failure_token` を渡す
    /// （4 つの状態機械エントリ全てが `token.is_set()` を検査して
    /// 自己 poison する。`device_store.rs` モジュール冒頭コメント参照）。
    fn sgd_step_device_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        velocity: Option<&mut DeviceBuffer<f32>>,
        config: &SgdStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.sgd_step_device(param, grad, velocity, config)
    }

    /// デバイス常駐パラメータへ Adam／AdamW 1 step を in-place 適用する
    /// （イシュー #1959・`docs/device-resident-update-design.md`）。
    ///
    /// `param`／`m`／`v` は同一 shape・同一デバイス。演算列は
    /// `fandhe_ai_autodiff::nn::optim::{adam::Adam::step, adamw::AdamW::
    /// step}` を逐語再現する契約（`AdamStepConfig::kind` で分岐）:
    /// `g_eff`（`Coupled` のみ `weight_decay` を勾配へ coupled 加算）→
    /// `m ← mul_add(β1, m, (1-β1)·g_eff)` → `v ← mul_add(β2, v,
    /// (1-β2)·g_eff²)` → `denom = sqrt(v)/bias_correction2_sqrt + eps` →
    /// `new_p = p_eff - step_size·m/denom`（`p_eff` は `Decoupled` のみ
    /// `decay_factor` を乗算済み）。`f32::mul_add` を使い CPU 参照実装
    /// （`Adam`／`AdamW`）と bit 一致させる契約は CPU 実装が担う（`SgdConfig`
    /// と異なり `beta^t` はホスト側で確定済みの `step_size`／
    /// `bias_correction2_sqrt` として受け取るためカーネル内では再計算
    /// しない）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed
    /// （`sgd_step_device` と同方針。設計文書 §3.2 改訂）。CPU・CUDA・
    /// Metal はこのデフォルトを実カーネルでオーバーライドする（CUDA は
    /// イシュー #2069。`crates/backend-cuda/src/adam.rs`／
    /// `kernels_adam.rs`。Metal はイシュー #2070。`crates/
    /// backend-metal/src/adam.rs`／`shaders/adam.metal`）。
    ///
    /// # エラー
    /// - `param`／`m`／`v` のいずれかがこのバックエンドのハンドル型へ
    ///   ダウンキャストできない・デバイスが一致しない →
    ///   [`BackendError::DeviceMismatch`]
    /// - shape が一致しない → [`BackendError::ShapeMismatch`]
    fn adam_step_device(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _m: &mut DeviceBuffer<f32>,
        _v: &mut DeviceBuffer<f32>,
        _config: &AdamStepConfig,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "adam_step_device: default fail-safe (no in-place Adam kernel available)".into(),
        ))
    }

    /// [`BackendOps::adam_step_device`] と同型だが、Metal のコマンド
    /// バッファ共有向けに共有失敗トークン [`DispatchFailureCell`] を
    /// 追加引数として受け取る非破壊拡張（`sgd_step_device_tracked` と
    /// 同じ「デフォルトメソッド追加」パターン）。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`BackendOps::adam_step_device`] へ
    /// そのまま委譲する（CPU はこのデフォルトのままでよい。`sgd_step_
    /// device_tracked` と同じ理由）。
    fn adam_step_device_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        m: &mut DeviceBuffer<f32>,
        v: &mut DeviceBuffer<f32>,
        config: &AdamStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adam_step_device(param, grad, m, v, config)
    }

    /// デバイス常駐パラメータへ RmsProp 1 step を in-place 適用する
    /// （イシュー #2175・`docs/device-resident-update-design.md`）。
    ///
    /// 演算列は `fandhe_ai_autodiff::nn::optim::rmsprop::RmsProp::
    /// step_with_slot_hparams` の内側ループを逐語再現する契約: `g_eff`
    /// （`weight_decay != 0.0` のときのみ coupled 加算）→
    /// `square_avg ← mul_add(alpha, square_avg, (1-alpha)·g_eff²)` →
    /// `centered` なら `grad_avg` の lerp を経て `avg = sqrt(square_avg -
    /// grad_avg²)`、そうでなければ `avg = sqrt(square_avg)` → `avg += eps`
    /// （sqrt の**後**）→ `momentum > 0.0` なら `momentum_buf ←
    /// mul_add(momentum, momentum_buf, g_eff/avg)` を経由した更新、
    /// そうでなければ `p -= (lr·g_eff)/avg`。`f32::mul_add` を使い CPU
    /// 参照実装（`RmsProp`）と bit 一致させる契約は CPU 実装が担う
    /// （`AdamStepConfig` と同じ理由）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed
    /// （`adam_step_device` と同方針）。CPU はこのデフォルトを実カーネル
    /// でオーバーライドする。CUDA・Metal は後続イシューの対象。
    ///
    /// # エラー
    /// - `param`／`grad`／`square_avg`／`grad_avg`／`momentum_buf` の
    ///   いずれかがこのバックエンドのハンドル型へダウンキャストできない・
    ///   デバイスが一致しない → [`BackendError::DeviceMismatch`]
    /// - shape が一致しない → [`BackendError::ShapeMismatch`]
    /// - `config.centered == true` なのに `grad_avg` が `None`、または
    ///   `config.momentum > 0.0` なのに `momentum_buf` が `None` →
    ///   [`BackendError::Unsupported`]（どの要素も更新前に返す）
    fn rmsprop_step_device(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _square_avg: &mut DeviceBuffer<f32>,
        _optional: RmsPropOptionalBuffers<'_>,
        _config: &RmsPropStepConfig,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "rmsprop_step_device: default fail-safe (no in-place RmsProp kernel available)".into(),
        ))
    }

    /// [`BackendOps::rmsprop_step_device`] と同型だが、Metal のコマンド
    /// バッファ共有向けに共有失敗トークン [`DispatchFailureCell`] を
    /// 追加引数として受け取る非破壊拡張（`adam_step_device_tracked` と
    /// 同じパターン）。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`BackendOps::rmsprop_step_device`] へ
    /// そのまま委譲する（CPU はこのデフォルトのままでよい）。
    fn rmsprop_step_device_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        square_avg: &mut DeviceBuffer<f32>,
        optional: RmsPropOptionalBuffers<'_>,
        config: &RmsPropStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.rmsprop_step_device(param, grad, square_avg, optional, config)
    }

    /// デバイス常駐パラメータへ Adagrad 1 step を in-place 適用する
    /// （イシュー #2175）。
    ///
    /// 演算列は `fandhe_ai_autodiff::nn::optim::adagrad::Adagrad::
    /// step_with_slot_hparams` の内側ループを逐語再現する契約: `g_eff`
    /// （`weight_decay != 0.0` のときのみ coupled 加算）→
    /// `state_sum ← mul_add(g_eff, g_eff, state_sum)` → `std =
    /// sqrt(state_sum) + eps` → `p -= (config.clr·g_eff)/std`。
    ///
    /// # デフォルト実装
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed
    /// （`adam_step_device` と同方針）。CPU はこのデフォルトを実カーネル
    /// でオーバーライドする。CUDA・Metal は後続イシューの対象。
    ///
    /// # エラー
    /// `adam_step_device` と同じ分類（`DeviceMismatch`／
    /// `ShapeMismatch`）。
    fn adagrad_step_device(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _state_sum: &mut DeviceBuffer<f32>,
        _config: &AdagradStepConfig,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "adagrad_step_device: default fail-safe (no in-place Adagrad kernel available)".into(),
        ))
    }

    /// [`BackendOps::adagrad_step_device`] と同型だが、Metal のコマンド
    /// バッファ共有向けに共有失敗トークンを追加引数として受け取る
    /// 非破壊拡張。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`BackendOps::adagrad_step_device`] へ
    /// そのまま委譲する。
    fn adagrad_step_device_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        state_sum: &mut DeviceBuffer<f32>,
        config: &AdagradStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adagrad_step_device(param, grad, state_sum, config)
    }

    /// デバイス常駐パラメータへ LAMB 1 step を in-place 適用する
    /// （イシュー #2175）。
    ///
    /// 演算列は `fandhe_ai_autodiff::nn::optim::lamb::Lamb::
    /// step_with_slot_hparams` の 3 フェーズ契約（計算 → 全 segment 検証
    /// → コミット）を再現する。`segment_numels` は連結バッファ内の各
    /// パラメータ（layer）の要素数を登録順に並べたもので、LAMB の
    /// trust ratio が layer-wise（segment 単位で独立に縮約する）ため
    /// 必要になる（`fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore` の `layout` から導出する）。
    ///
    /// # デフォルト実装
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed。
    /// CPU はこのデフォルトを実カーネルでオーバーライドする。CUDA・
    /// Metal は後続イシューの対象。
    ///
    /// # エラー
    /// - `param`／`grad`／`m`／`v` のいずれかがこのバックエンドの
    ///   ハンドル型へダウンキャストできない・デバイスが一致しない →
    ///   [`BackendError::DeviceMismatch`]
    /// - shape が一致しない → [`BackendError::ShapeMismatch`]
    /// - `segment_numels` の合計が `param.numel()` と一致しない、または
    ///   `usize` でオーバーフローする → [`BackendError::InvalidArgument`]
    /// - いずれかの要素で `m`／`v`／norm／trust ratio が非有限になった
    ///   → [`BackendError::InvalidArgument`]（`param`／`m`／`v` は
    ///   一切変更しない no-op 失敗。`Lamb::step` と同じ fail-closed 契約。
    ///   `.claude/rules/security.md` A08）
    fn lamb_step_device(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _moments: LambMoments<'_>,
        _segment_numels: &[usize],
        _config: &LambStepConfig,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "lamb_step_device: default fail-safe (no in-place LAMB kernel available)".into(),
        ))
    }

    /// [`BackendOps::lamb_step_device`] と同型だが、Metal のコマンド
    /// バッファ共有向けに共有失敗トークンを追加引数として受け取る
    /// 非破壊拡張。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`BackendOps::lamb_step_device`] へ
    /// そのまま委譲する。
    fn lamb_step_device_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        segment_numels: &[usize],
        config: &LambStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.lamb_step_device(param, grad, moments, segment_numels, config)
    }

    /// [`BackendOps::sgd_step_device`] の param groups 版（イシュー #3837・
    /// 設計 §19）。`segments` の各区間へ、`config` の該当フィールドを区間の値で
    /// 上書きしたスカラー版と同じ演算を適用する（演算順まで同一）。
    /// `segments` の `numel` 合計が `param.numel()` と一致しない・overflow する
    /// 場合は、どの要素も更新せず [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`]（fail-closed。
    /// [`BackendOps::supports_grouped_optimizer_step`] が `false` のまま）。
    fn sgd_step_device_grouped(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _velocity: Option<&mut DeviceBuffer<f32>>,
        _config: &SgdStepConfig,
        _segments: &[SgdStepSegment],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "sgd_step_device_grouped: default fail-safe (no grouped kernel available)".into(),
        ))
    }

    /// [`BackendOps::sgd_step_device_grouped`] の失敗トークン付き版。既定は
    /// `token` を無視して非 tracked 版へ委譲する。
    fn sgd_step_device_grouped_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        velocity: Option<&mut DeviceBuffer<f32>>,
        config: &SgdStepConfig,
        segments: &[SgdStepSegment],
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.sgd_step_device_grouped(param, grad, velocity, config, segments)
    }

    /// [`BackendOps::adam_step_device`] の param groups 版（イシュー #3837・
    /// 設計 §19）。`segments` の各区間へ、`config` の該当フィールドを区間の値で
    /// 上書きしたスカラー版と同じ演算を適用する（演算順まで同一）。
    /// `segments` の `numel` 合計が `param.numel()` と一致しない・overflow する
    /// 場合は、どの要素も更新せず [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`]（fail-closed。
    /// [`BackendOps::supports_grouped_optimizer_step`] が `false` のまま）。
    fn adam_step_device_grouped(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _moments: LambMoments<'_>,
        _config: &AdamStepConfig,
        _segments: &[AdamStepSegment],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "adam_step_device_grouped: default fail-safe (no grouped kernel available)".into(),
        ))
    }

    /// [`BackendOps::adam_step_device_grouped`] の失敗トークン付き版。既定は
    /// `token` を無視して非 tracked 版へ委譲する。
    fn adam_step_device_grouped_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &AdamStepConfig,
        segments: &[AdamStepSegment],
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adam_step_device_grouped(param, grad, moments, config, segments)
    }

    /// [`BackendOps::rmsprop_step_device`] の param groups 版（イシュー #3837・
    /// 設計 §19）。`segments` の各区間へ、`config` の該当フィールドを区間の値で
    /// 上書きしたスカラー版と同じ演算を適用する（演算順まで同一）。
    /// `segments` の `numel` 合計が `param.numel()` と一致しない・overflow する
    /// 場合は、どの要素も更新せず [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`]（fail-closed。
    /// [`BackendOps::supports_grouped_optimizer_step`] が `false` のまま）。
    fn rmsprop_step_device_grouped(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _square_avg: &mut DeviceBuffer<f32>,
        _optional: RmsPropOptionalBuffers<'_>,
        _config: &RmsPropStepConfig,
        _segments: &[RmsPropStepSegment],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "rmsprop_step_device_grouped: default fail-safe (no grouped kernel available)".into(),
        ))
    }

    /// [`BackendOps::adagrad_step_device`] の param groups 版（イシュー #3837・
    /// 設計 §19）。`segments` の各区間へ、`config` の該当フィールドを区間の値で
    /// 上書きしたスカラー版と同じ演算を適用する（演算順まで同一）。
    /// `segments` の `numel` 合計が `param.numel()` と一致しない・overflow する
    /// 場合は、どの要素も更新せず [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`]（fail-closed。
    /// [`BackendOps::supports_grouped_optimizer_step`] が `false` のまま）。
    fn adagrad_step_device_grouped(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _state_sum: &mut DeviceBuffer<f32>,
        _config: &AdagradStepConfig,
        _segments: &[AdagradStepSegment],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "adagrad_step_device_grouped: default fail-safe (no grouped kernel available)".into(),
        ))
    }

    /// [`BackendOps::adagrad_step_device_grouped`] の失敗トークン付き版。既定は
    /// `token` を無視して非 tracked 版へ委譲する。
    fn adagrad_step_device_grouped_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        state_sum: &mut DeviceBuffer<f32>,
        config: &AdagradStepConfig,
        segments: &[AdagradStepSegment],
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adagrad_step_device_grouped(param, grad, state_sum, config, segments)
    }

    /// [`BackendOps::lamb_step_device`] の param groups 版（イシュー #3837・
    /// 設計 §19）。`segments` の各区間へ、`config` の該当フィールドを区間の値で
    /// 上書きしたスカラー版と同じ演算を適用する（演算順まで同一）。
    /// `segments` の `numel` 合計が `param.numel()` と一致しない・overflow する
    /// 場合は、どの要素も更新せず [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`]（fail-closed。
    /// [`BackendOps::supports_grouped_optimizer_step`] が `false` のまま）。
    fn lamb_step_device_grouped(
        &self,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _moments: LambMoments<'_>,
        _config: &LambStepConfig,
        _segments: &[LambStepSegment],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "lamb_step_device_grouped: default fail-safe (no grouped kernel available)".into(),
        ))
    }

    /// [`BackendOps::lamb_step_device_grouped`] の失敗トークン付き版。既定は
    /// `token` を無視して非 tracked 版へ委譲する。
    fn lamb_step_device_grouped_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &LambStepConfig,
        segments: &[LambStepSegment],
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.lamb_step_device_grouped(param, grad, moments, config, segments)
    }

    /// `*_step_device_grouped`（param groups 向け区間テーブル更新）を実カーネルで
    /// 持つかの capability（イシュー #3837）。`DeviceParamStore` の groups あり
    /// 構築はこれが `false` なら `Unsupported` で拒否する（ROCm 等）。
    /// 既定 `false`。CPU・CUDA・Metal が `true` を返す。ただし GPU の RmsProp・
    /// Adagrad・LAMB の grouped メソッドは既定の `Unsupported` のまま（実行時に
    /// 型付きエラー。スカラー経路と同じ扱い）。
    fn supports_grouped_optimizer_step(&self) -> bool {
        false
    }

    /// 学習 step の一区間（イシュー #1349 では
    /// [`Self::sgd_step_device_tracked`] の update 区間のみ）を CUDA Graph
    /// で capture・再利用できるかを判定し、可能なら [`SegmentKey`] を返す
    /// （opt-in・既定 OFF。`docs/backend-cuda-graph-step-capture-design.md`
    /// §4.4）。
    ///
    /// `resources` に渡す各 [`DeviceBuffer<f32>`] は当該区間が読み書きする
    /// 全バッファ（例: `param`／`grad_staging`／`velocity`）を呼び出し元
    /// が**毎回同じ順序**で並べる契約（[`SegmentKey::resources`] の順序
    /// 込み比較）。`config_key` は当該区間のカーネル起動パラメータ
    /// （学習率等）を呼び出し元が `u64` へ畳み込んだ値。
    ///
    /// 呼び出し元（`fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore::step`）は本メソッドが `Ok(Some(key))` を返した
    /// ときのみ [`Self::run_captured_sgd_step_segment`] を呼ぶ（`Ok(None)`
    /// は「このバックエンド・現在の設定では capture 非対応」を意味し、
    /// 呼び出し元は区間を直接実行する現行経路へフォールバックする）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に `Ok(None)`（graph 機構を持たないバックエンド・opt-in
    /// OFF の既定状態）。CUDA opt-in ON 時のみ
    /// `backend-cuda::ops::CudaBackendOps` がオーバーライドする。CPU・
    /// Metal はこのデフォルトのまま（graph 機構自体を持たない）。
    fn captured_segment_key(
        &self,
        _resources: &[&DeviceBuffer<f32>],
        _config_key: u64,
    ) -> Result<Option<SegmentKey>, BackendError> {
        Ok(None)
    }

    /// [`Self::captured_segment_key`] が返した `key` に対応する SGD 更新
    /// 区間（[`Self::sgd_step_device_tracked`] 相当）を capture（初回）
    /// または再生（2 回目以降）する（イシュー #1349）。
    ///
    /// **codex-review P0 指摘対応（任意クロージャの public 安全 API 化を
    /// 撤回）**: 旧稿は「`resources: &mut [&mut DeviceBuffer<f32>]` と
    /// 任意クロージャ `body: &mut dyn FnMut(&mut [&mut DeviceBuffer<f32>])`
    /// を受け取り、実装が `resources` のアドレスのみを再検証してから
    /// `body` を呼ぶ」形だった。この形には、`body` が **Rust クロージャの
    /// 環境キャプチャ経由で `resources` に含まれない外部の
    /// `DeviceBuffer<f32>` を直接触れる**（`resources` 引数を無視して
    /// クロージャがキャプチャした変数へ書き込む）という抜け道があり、
    /// 実装側の「`resources` のアドレス一致」再検証はその外部バッファを
    /// 一切カバーしない。CUDA Graph は capture 時点で触れた全アドレスを
    /// 焼き込むため、そのバッファが後で drop・再利用されると replay が
    /// 解放済み／別用途のアドレスを参照するメモリ安全性違反になりうる
    /// （`body` の型が `dyn FnMut` である限り、この抜け道を型システムで
    /// 塞ぐ手段がない）。本メソッドはこの型を公開 API から排除し、
    /// 「区間が触れる全リソースをメソッド自身の引数として直接受け取り、
    /// 区間本体（SGD 更新）もこのメソッドの実装が固定的に行う」——
    /// 任意クロージャを一切受け取らない操作記述に置き換える。これにより
    /// capture 中に触れうる `DeviceBuffer<f32>` は `param`／`grad`／
    /// `velocity` の 3 引数に限定され、実装のアドレス再検証がこの区間が
    /// 触れる全リソースを漏れなくカバーすることを型で保証する
    /// （`docs/backend-cuda-graph-step-capture-design.md` §4.4 追記）。
    ///
    /// `param`／`grad`／`velocity` は [`Self::captured_segment_key`] を
    /// 得たときと**同一の借用**で渡す契約: `SegmentKey` 自身はバッファの
    /// 所有権・借用を保持しない値型（`addr`／`numel` のみを畳み込んだ
    /// 識別子）であるため、呼び出し元が対応するバッファを drop した後に
    /// 本メソッドを呼ぶと、解放済み（または別バッファへ再利用済み）の
    /// アドレスを参照する古い graph を安全確認なしに再生してしまいうる
    /// （メモリ安全性違反）。実装は **replay 直前に** `param`／`grad`／
    /// `velocity` から導出した現在のアドレス集合が `key.resources`
    /// （capture 時点で刻印済み）と一致することを再検証し、不一致
    /// （呼び出し元の借用が `key` 発行時と異なる＝契約違反）なら
    /// [`BackendError::InvalidArgument`] で replay も新規 capture も
    /// 行わず拒否する（fail-closed）。
    ///
    /// `velocity` は [`Self::captured_segment_key`] の `resources` に
    /// velocity を含めた呼び出しと対でなければならない（`config.momentum
    /// != 0.0` かつ velocity 引数が異なる本メソッド・`captured_segment_key`
    /// を混在させない）。
    ///
    /// 初回（キャッシュミス）は stream capture を開始し、実装内部で
    /// [`Self::sgd_step_device_tracked`] 相当の更新を 1 回実行してから
    /// capture を終了・instantiate し、得られた graph をキーへ紐づけて
    /// キャッシュしたのち初回 launch する（[`SegmentRun::Captured`]）。
    /// 2 回目以降（キャッシュヒット）は更新を再実行せず、キャッシュ済み
    /// graph をそのまま launch する（[`SegmentRun::Replayed`]）。
    ///
    /// 区間本体が `Err` を返した場合、capture 自体は安全に終了させた
    /// うえでその `Err` を呼び出し元へ返す（capture 失敗の graph は
    /// キャッシュに残さない）。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は常に [`BackendError::Unsupported`] を返す fail-closed。
    /// 呼び出し元は [`Self::captured_segment_key`] が `Some` を返した
    /// ときのみ本メソッドを呼ぶ契約であり、デフォルト実装のまま
    /// `Some` を返すバックエンドは存在しない（既定 `captured_segment_key`
    /// が常に `Ok(None)` を返すため、通常この `Err` へは到達しない。
    /// 到達した場合は呼び出し元・バックエンド実装間の契約違反であり、
    /// fail-closed に拒否する）。
    #[allow(clippy::too_many_arguments)]
    fn run_captured_sgd_step_segment(
        &self,
        _key: SegmentKey,
        _param: &mut DeviceBuffer<f32>,
        _grad: &DeviceBuffer<f32>,
        _velocity: Option<&mut DeviceBuffer<f32>>,
        _config: &SgdStepConfig,
        _token: &DispatchFailureCell,
    ) -> Result<SegmentRun, BackendError> {
        Err(BackendError::Unsupported(
            "run_captured_sgd_step_segment: default fail-safe (no CUDA Graph capture \
             mechanism available for this backend)"
                .into(),
        ))
    }

    /// 行列積 `C = A @ B` を計算する（`A: [m, k]`・`B: [k, n]` の 2 次元
    /// テンソルのみ受け付ける。shape 不整合は
    /// [`BackendError::ShapeMismatch`]）。
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;

    /// [`Self::gemm`] と同じ行列積 `C = A @ B` を、**デバイスに upload 済みの
    /// 入力 [`DeviceBuffer`]** に対して行い、結果もデバイス常駐の
    /// [`DeviceBuffer`] で返す（イシュー #3250 P4・`docs/
    /// compat-resident-train-step-decision.md` §4・§10）。
    ///
    /// `fandhe_ai_autodiff::optim::resident_input::matmul_resident`（facade
    /// `Tape::matmul_resident`）から呼ばれる。入力の H2D を計測窓の外へ出し、
    /// 窓の中を「演算＋ D2H 1 回」にするための入口。
    ///
    /// # 契約
    /// - `a: [m, k]`・`b: [k, n]`（いずれも upload 済みの contiguous 行優先 2 次元）。
    ///   shape 不整合は [`BackendError::ShapeMismatch`]、デバイス違いは
    ///   [`BackendError::DeviceMismatch`]
    /// - 同じ入力に対し、現在の精度モードの [`Self::gemm`] と **bit 一致**する
    ///   （カーネルの出どころを `gemm` と同じにするバックエンドだけが実装する）
    /// - 同期: CUDA はストリーム順序で積むだけ（結果の読み出しで同期）。
    ///   Metal・CPU は復帰時に完了している
    /// - 失敗トークンの義務は持ち込まない（`_tracked` 版は #3251／#3252 が必要なら足す）
    ///
    /// # デフォルト実装
    /// [`BackendError::Unsupported`]（ホストへの黙示フォールバックはしない。
    /// 呼び出し側もホスト経路へ落とさず `Unsupported` を返して止める）。
    fn gemm_device(
        &self,
        _a: &DeviceBuffer<f32>,
        _b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_device: default fail-safe (no device-resident gemm available)".into(),
        ))
    }

    /// `gemm` と同じ行列積だが、**`crate::precision`（`backend-cuda`）の
    /// TF32 opt-in フラグ（`set_cuda_tf32_gemm_enabled`）の状態に関わらず
    /// 常に FP32 厳密で計算する**ことを契約するエントリ。
    ///
    /// `docs/cuda-tf32-optin-api-decision.md`・`backend-cuda::precision`
    /// モジュール冒頭コメントの契約「適用範囲は `CudaBackendOps::gemm`
    /// （素の公開 GEMM 入口）のみ。学習経路は本イシューのスコープ外の
    /// まま FP32 で動作する」を、`autodiff::grad`（VJP。イシュー #1211）
    /// のように **バックエンド非依存 `dyn BackendOps` 経由**で GEMM を
    /// 呼ぶ学習経路が満たすための入口。`ops.gemm(..)` を直接呼ぶと、
    /// CUDA では opt-in フラグが有効な間バックプロパゲーションが暗黙に
    /// TF32 化してしまう（codex-review 指摘。PR #1223）。
    ///
    /// 既定実装は `self.gemm(a, b)` に委譲する（TF32 の概念を持たない
    /// CPU・Metal はこれで契約を満たす）。TF32 opt-in を持つ
    /// `backend-cuda::CudaBackendOps` のみ、フラグを一切参照しない FP32
    /// 厳密経路（`run_tiled_f32`）へオーバーライドする。
    fn gemm_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm(a, b)
    }

    /// バッチ行列積（rank≥2。バッチ次元は NumPy 互換ブロードキャスト）を
    /// 計算する（イシュー #1715。spec REQ-9 2026-09-12 追記 Tier 1
    /// 「バッチ行列積」・`docs/compat-api-scope.md` §1.2）。
    ///
    /// `fandhe_ai_autodiff::Var::matmul`（rank≥3 を含む場合の分岐先）から
    /// 呼ばれる。shape 検査は [`crate::matmul_out_shape`] に委譲する
    /// （rank・内部次元・バッチブロードキャストの不整合は
    /// [`BackendError::ShapeMismatch`]）。
    ///
    /// # デフォルト実装（既定合成。非破壊拡張）
    ///
    /// rank 2 同士は [`Self::gemm`] へ直接委譲する（同一カーネル呼び出しで
    /// bit 同一を構造的に保証。`crates/backend-cpu` の `gemm_batched_parity`
    /// テストが検証する）。rank≥3 を含む場合は、各オペランドを
    /// `[batch..., m, k]`／`[batch..., k, n]` の contiguous 3 次元
    /// `[B, m, k]`／`[B, k, n]` へ正規化（バッチ shape が出力と異なる
    /// 〈broadcast が必要〉場合は `broadcast_to` → `contiguous()` →
    /// `reshape`、等しい場合は `contiguous()` → `reshape`。中間軸の
    /// broadcast〈stride 0〉を `reshape` へ直接渡すと
    /// `ShapeError::NonContiguousReshape` になるため、必ず `broadcast_to`
    /// で実体化してから `reshape` する）したうえで、出力バッチ `i` ごとに
    /// `narrow(0, i, 1).reshape([m, k])`（`Tensor::as_slice` は `offset`
    /// 起点で `numel` 分の窓を返す offset-aware 実装のため、narrow 後の
    /// view をそのまま [`Self::gemm`] へ渡せる）で [`Self::gemm`] を呼び、
    /// 結果を `[batch..., m, n]` の contiguous 出力へ順に書き込む
    /// （per-batch 2 次元 `gemm` と同一カーネル・同一累積順序のため
    /// bit 同一）。専用バッチカーネル（CUDA／Metal）へのオーバーライドは
    /// 後続イシュー（#1716／#1717）が担う。
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        default_gemm_batched(self, a, b, BatchedGemmKind::Standard)
    }

    /// [`Self::gemm_batched`] と同じバッチ行列積だが、各バッチの計算に
    /// [`Self::gemm_fp32_strict`] を使う（CUDA の TF32 opt-in フラグに
    /// 追従しない厳密 FP32 経路。イシュー #1715）。
    ///
    /// # デフォルト実装（既定合成。非破壊拡張）
    /// [`Self::gemm_batched`] と同一の正規化・バッチループ構成で、各
    /// バッチの計算のみ [`Self::gemm_fp32_strict`] に差し替える。
    /// TF32 の概念を持たない CPU・Metal では [`Self::gemm_batched`] と
    /// 同一結果になる。
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        default_gemm_batched(self, a, b, BatchedGemmKind::Fp32Strict)
    }

    /// [`Self::gemm_fp32_strict`] と同じ行列積 `C = A @ B` を計算するが、
    /// 結果をホストへ戻さず**呼び出し元が渡す既存の [`DeviceBuffer<f32>`]
    /// の指定オフセットへ直接書き込む**（イシュー #1212・`docs/
    /// device-resident-update-design.md` 追補）。
    ///
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore` が
    /// `Op::LinearResident` の d_weight（`crate::grad::vjp` が
    /// `gemm_fp32_strict` で計算し、GPU バックエンドでは戻り値の
    /// `Tensor<f32>` 構築自体が D2H を伴っていた）を、自身が保持する
    /// grad staging バッファへデバイス常駐のまま直接書き込むための入口。
    /// D2H（本メソッドの戻り値）に続く `DeviceParamStore::step` 側の
    /// H2D（`MemoryOps::upload`）を 1 パラメータぶん丸ごと排除する。
    ///
    /// # 契約
    ///
    /// - `out[out_offset .. out_offset + m*n]` を `A @ B` の結果で**上書き**
    ///   する（累積ではない）。`out_offset + m*n` は呼び出し元・実装側の
    ///   両方で `checked_mul`/`checked_add` により `out.numel()` 以内で
    ///   あることを検査し、範囲外は [`BackendError::InvalidArgument`]
    ///   （REQ-8「シェーダ・カーネル側の手動境界チェックを省略しない」・
    ///   OWASP A03）。
    /// - 数値は同 shape の [`Self::gemm_fp32_strict`] と **bit 同一**
    ///   （同一カーネル選択・CUDA の TF32 opt-in フラグには追従しない）。
    /// - `out.device()` は `self.device()` と一致すること
    ///   （[`BackendError::DeviceMismatch`]）。
    /// - `a`／`b` は 2 次元のみ（[`BackendError::ShapeMismatch`]）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張パターン。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、`grad::vjp`
    /// の `Op::LinearResident` 分岐は `Unsupported` のときのみ既存の
    /// ホスト経路（`gemm_fp32_strict` を呼び戻り値をそのまま勾配として
    /// 使う）へフォールバックする（判定迂回を作らない。`.claude/rules/
    /// security.md` A08）。`backend-cpu::CpuBackendOps`（#1212）と
    /// `backend-metal::MetalBackendOps`（#1555。NT/TN 限定・encode-only）
    /// `backend-cuda::CudaBackendOps`（#1559。NT/TN 限定・GPU 側 smem
    /// 転置カーネル再利用）がオーバーライドする（3 バックエンドすべてが
    /// オーバーライド済み。詳細は `docs/perf/
    /// train-resident-grad-device-update.md`）。
    fn gemm_fp32_strict_into(
        &self,
        _a: &Tensor<f32>,
        _b: &Tensor<f32>,
        _out: &mut DeviceBuffer<f32>,
        _out_offset: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "gemm_fp32_strict_into: default fail-safe (no in-place device GEMM kernel \
             available for this backend)"
                .into(),
        ))
    }

    /// [`Self::gemm_fp32_strict_into`] と同型だが、[`Self::
    /// sgd_step_device_tracked`] と同じく Metal のコマンドバッファ共有
    /// （イシュー #1017・`docs/backend-metal-command-batching-design.md`）
    /// 向けに共有失敗トークン [`DispatchFailureCell`] を追加引数として
    /// 受け取る非破壊拡張（`sgd_step_device`／`sgd_step_device_tracked`
    /// と同じ「デフォルトメソッド追加」パターン。`BackendOps` の SemVer
    /// 非破壊拡張）。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`Self::gemm_fp32_strict_into`] へ
    /// そのまま委譲する。CPU は都度同期実行のため実行時エラーが
    /// 呼び出し元へ即座に返り、遅延失敗トークンを必要としない（この
    /// デフォルトのままでよい）。CUDA（`backend-cuda::ops::
    /// CudaBackendOps`。#1559）も同じ理由（`context_cache` の poison／
    /// 世代検査が各呼び出しごとに同期的に完結し、NT/TN 経路自体が
    /// 内部で `stream.synchronize()` する）でこのデフォルトのままで
    /// 良いが、トレイト doc の更新漏れを避けるため機能的に同一の明示
    /// オーバーライドを置いている（`ops.rs::CudaBackendOps::
    /// gemm_fp32_strict_into_tracked` のドキュメンテーションコメント
    /// 参照）。
    ///
    /// Metal のみ `backend-metal::ops::MetalBackendOps` がオーバーライド
    /// し、encode-only（待たない）で直接書き込む NT/TN 経路
    /// （`gemm_fp32_strict_into` doc「NT/TN 経路のみ encode-only にできる
    /// 理由」参照）で `MetalContext::encode` と**同一ロック区間で**
    /// `token` をバッチへ登録する（`sgd_step_device_tracked` doc と同じ
    /// 「encode と登録の間に別スレッドの `synchronize` が割り込む競合を
    /// 防ぐ」設計。codex-review 指摘・PR #1556: この登録がないと、
    /// 共有 `MetalContext` を使う別スレッドが先に `synchronize()` して
    /// GPU エラーを回収した場合、当該バッチは `committed` 列から drain
    /// 済みになり、呼び出し元（`DeviceParamStore`）自身の後続
    /// `download`／`upload_into` がエラーを observe できないまま成功
    /// してしまう——未完成または前回の勾配を正常値として読み出し・更新
    /// に使ってしまう fail-closed 違反を防ぐ）。
    ///
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::
    /// fill_resident_weight_grad` が呼び出し元となり、自身が保持する
    /// `failure_token` を渡す（`sgd_step_device_tracked` doc「4 つの
    /// 状態機械エントリ」と同様、`step()` 冒頭の `failure_token.is_set()`
    /// 検査が自己 poison する）。
    fn gemm_fp32_strict_into_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.gemm_fp32_strict_into(a, b, out, out_offset)
    }

    /// [`Self::gemm_fp32_strict_into_tracked`] と同じ `C = A @ B` を
    /// 計算するが、加えて `b`（`Op::LinearResident` の VJP では
    /// `d_weight = x_t @ g` の `g` そのもの）の**行方向の和**（bias 勾配。
    /// `autodiff::grad::reduce_to_shape` の rank-2→rank-1 特殊ケースと
    /// 同型の縮約〈shape の対応は同一だが蓄積方式は下記「# 引数」参照〉）
    /// を計算できる場合は `out` の別範囲へ同時に書き込むための非破壊
    /// 拡張（イシュー #1566・`docs/backend-metal-command-batching-
    /// design.md` §10）。
    ///
    /// `docs/perf/train-resident-grad-device-update.md`（#1212）で
    /// `d_weight` を resident staging へ直接書き込む経路が確立した後も、
    /// bias 勾配（`Op::LinearResident.bias`）は依然ホスト側
    /// `reduce_to_shape`（f32 逐次和）で計算し `MemoryOps::upload_into`
    /// で書き戻していた。この `upload_into` が防御的に呼ぶ
    /// `MetalContext::synchronize()` が `command_batching_bench` に残る
    /// 最後の同期点だった（`docs/backend-metal-command-batching-design.md`
    /// §10「案 A′」）。本メソッドは、既にアップロード済みの `g`
    /// （d_weight 計算に使う `b` 引数）を再利用して bias 勾配も同一
    /// ディスパッチ内で encode-only に計算することで、この同期点を
    /// 削減する経路を提供する。
    ///
    /// # 引数
    ///
    /// `bias` が `Some((bias_offset, n))` の場合、`out[bias_offset ..
    /// bias_offset + n]` へ `b` の行方向和（`b: [m, n]` の各列 `j` に
    /// ついて `sum_{i=0}^{m-1} b[i, j]`。走査順は行 `0..m` 昇順）を書き
    /// 込む。蓄積方式は `.claude/rules/coding-rust.md` の勾配長軸縮約
    /// `f64` アキュムレータ方針（2026-09-12 ユーザー承認 A）に従い、
    /// 実装はホスト `f64` アキュムレータ（`acc: f64 = 0.0` から行 `0..m`
    /// を昇順に加算し最後に 1 回 `as f32`）、または `double` 非対応の
    /// Metal では同じ演算列を IEEE 754 binary64 加算の 64bit 整数ソフト
    /// ウェアエミュレーションで再現するカーネル（`fandhe_ai_backend_
    /// metal::shaders::gemm_bias_grad_reduce_f32`。逐語モデルは
    /// `fandhe_ai_backend_metal::soft_f64`）を用いる。いずれも
    /// `fandhe_ai_backend_metal::layout::reduce_bias_grad_rows_host` と
    /// **bit 完全一致**する（NaN のみ payload がハードウェア依存のため
    /// クラス一致。`docs/backend-metal-command-batching-design.md`
    /// §10.14）。
    /// `bias_offset + n` は [`Self::gemm_fp32_strict_into`]
    /// の `out_offset + m*n` と同じ検査規約（`checked_add`・範囲外は
    /// [`BackendError::InvalidArgument`]。REQ-8・OWASP A03）を適用する。
    ///
    /// # 戻り値
    ///
    /// `Ok(bias_filled)`: weight（`out[out_offset..]`）は常に書き込まれる
    /// （成功時）。`bias_filled` は `bias` が `Some` のときに実際に
    /// `out[bias_offset..]` へも書き込めたかを示す——`bias` が `None` の
    /// ときは常に `false`。バックエンドが weight のみ対応し bias 縮約を
    /// 実装しない場合も `bias` を `Some` のまま `Ok(false)` を返してよい
    /// （呼び出し元はホスト `reduce_to_shape` へフォールバックする。
    /// weight/bias の対応可否は独立という契約——`autodiff::tape::
    /// ResidentResolver::fill_resident_weight_grad` doc 参照）。
    /// `Err`（`Unsupported` 含む）の場合は weight・bias いずれも `out` へ
    /// 書き込まれていないことを呼び出し元は仮定してよい（`gemm_fp32_
    /// strict_into` と同じ全体成功/失敗契約）。
    ///
    /// # デフォルト実装
    ///
    /// `bias` を無視して [`Self::gemm_fp32_strict_into_tracked`]
    /// （weight のみ）へ委譲し `Ok(false)` を返す（`CpuBackendOps`
    /// （#1212）は本メソッドをオーバーライドしない＝挙動変更ゼロ）。
    /// `backend-cuda::ops::CudaBackendOps`（#3204）は NT/TN で GEMM が読む
    /// `g` の device バッファから既存の `reduce_sum_axis_f32`（`double`
    /// 逐次加算・最後に 1 回 `float`）を同一ストリームへ積んでデバイス上で
    /// 縮約し、それ以外はホスト `f64` 縮約＋`upload_into` で書く（`bias` が
    /// `Some` なら常に `Ok(true)`）。`backend-metal::ops::
    /// MetalBackendOps`（#1566）もオーバーライドし、NT/TN
    /// （encode-only）経路では同一 `ctx.encode` 呼び出し内で bias 縮約
    /// も追加ディスパッチし、それ以外（NN/TT・分類不能形状）は
    /// ホスト経路フォールバック（`gemm_fp32_strict` → `upload_into` に
    /// 続けて bias もホスト計算 → `upload_into`）で `bias` の有無に
    /// 関わらず常に成功する（`gemm_fp32_strict_into_impl` の
    /// `resident_grad_capability` 汚染防止契約を維持する）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_with_bias_reduce_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        let _ = bias;
        self.gemm_fp32_strict_into_tracked(a, b, out, out_offset, token)?;
        Ok(false)
    }

    // elementwise（`docs/public-api-design.md` §4.2 と同じ 5 演算）
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError>;

    /// `op(a)`（`op` は [`ScalarUnaryOp`]）をホスト常駐 `Tensor<f32>`
    /// 入出力で計算する（イシュー #1634・親 #1592）。
    ///
    /// 上記 5 演算固定の elementwise 面を、演算を 1 つ足すごとに trait
    /// メソッド追加が要らない形へ拡張する機構（`crate::scalar_op` モジュ
    /// ール doc「動機」参照）。`a` は broadcast 不要（単項）。数値契約
    /// （`NaN`／`inf` の伝播・`Relu` variant が既存 `Self::relu` と
    /// 異なる点）は [`ScalarUnaryOp::apply`] のドキュメントを正とする。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::linear_forward_device`] 等と同じ非破壊拡張パターン
    /// （`BackendOps` トレイトへのデフォルトメソッド追加。公開 API
    /// 非破壊はガードレール条件・`.claude/rules/security.md`）であり、
    /// 既定は [`BackendError::Unsupported`] を返す fail-safe とする。
    /// `backend-cpu`（`CpuBackendOps`）はこのデフォルトを汎用 `rayon`
    /// ループ（`backend-cpu::scalar_elementwise`）でオーバーライド
    /// する。`backend-cuda`／`backend-metal` は本イシュー時点では未
    /// 実装で既定のまま（親 #1592 の分担: #1635／#1636 が担当）。
    /// 呼び出し元（`fandhe_ai_autodiff::grad::scalar_unary_with_
    /// fallback`）は `Unsupported` を検出した場合ホスト参照実装
    /// （`ScalarUnaryOp::apply` の逐次適用）へフォールバックする契約。
    fn scalar_unary(
        &self,
        op: ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let _ = (op, a);
        Err(BackendError::Unsupported(
            "scalar_unary: default fail-safe (no ScalarUnaryOp kernel available for this \
             backend; #1592 分担: CUDA/Metal は #1635/#1636)"
                .into(),
        ))
    }

    /// `op(a, b)`（`op` は [`ScalarBinaryOp`]）をホスト常駐 `Tensor<f32>`
    /// 入出力で計算する（イシュー #1634）。[`Self::scalar_unary`] の
    /// 2 項版で契約・デフォルト実装の設計方針は同一。`a`／`b` は
    /// `BackendOps::add`／`mul` と同じ NumPy 互換ブロードキャスト
    /// （broadcast 後の共通 shape で計算する）。
    fn scalar_binary(
        &self,
        op: ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let _ = (op, a, b);
        Err(BackendError::Unsupported(
            "scalar_binary: default fail-safe (no ScalarBinaryOp kernel available for this \
             backend; #1592 分担: CUDA/Metal は #1635/#1636)"
                .into(),
        ))
    }

    // reduction（`docs/public-api-design.md` §4.2 と同じ 2 演算）
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError>;
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError>;

    /// `dim` 軸に沿った縮約最小値（`torch.min(dim)` 相当。イシュー
    /// #1720）。`dim: None` は全軸縮約（スカラー）。[`Self::max`] と
    /// 対称の意味論だが、`max` が必須メソッドなのに対し本メソッドは
    /// **デフォルトメソッド**として非破壊拡張する（`fandhe-ai-tensor-core`
    /// は crates.io 公開済みのため、既存の全 `BackendOps` 実装者
    /// 〈テスト用モック等〉を壊さない `sort`／`topk` と同じ拡張方針。
    /// 詳細は下記「デフォルト実装」節）。
    ///
    /// **数値契約**:
    /// - **NaN 非伝播**: `f32::min`（`fminf` と同じ）を用いる。
    ///   `+0.0`／`-0.0` は `partial_cmp` が `Equal` とみなすため実装
    ///   依存の一方が採用される。
    /// - **空縮約**: 縮約対象の要素数が 0 の場合は単位元を持たないため
    ///   エラーとする（`Self::max` の CPU 参照実装
    ///   〈`backend-cpu::reduction::max`〉と同じ `EmptyReduction`
    ///   方針。実装側は [`crate::ops_shape::reduce_out_shape`] で
    ///   `dim` を再検査したうえで空縮約を検出すること）。
    fn min(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "min: default fail-safe (no min reduction kernel available for this backend; \
             fall back to fandhe_ai_autodiff::eval::min)"
                .into(),
        ))
    }

    /// `dim` 軸に沿った最大値の添字（`torch.argmax(dim)` 相当。イシュー
    /// #1720）。戻り値は `Tensor<i32>`（[`Self::sort`] の `index` と同型）
    /// で shape は [`crate::ops_shape::reduce_out_shape`]（`min`／`max`
    /// と同じ縮約 shape）。**非微分演算**（テープにノードを追加しない。
    /// `Var::argsort` と同じ扱い）。
    ///
    /// **走査契約**（実装側が必ず守ること）:
    /// 1. **タイ**: 同値（`==`）の場合は `dim` 軸上の**最初の**添字を
    ///    返す（`v > best` のときのみ更新する昇順走査）。
    /// 2. **NaN**: [`Self::max`] の NaN 非伝播規約と整合させる——
    ///    `best` が NaN なら次の非 NaN 値で置換し、`v` が NaN なら
    ///    無視する（全要素 NaN の場合は添字 0）。
    /// 3. **決定性**: 逐次走査（縮約軸内は逐次・出力要素側のみ並列可）
    ///    で run-to-run bit 同一の添字を返す。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::sort`]／[`Self::topk`] と同じ非破壊拡張・fail-safe。
    /// 既定は [`BackendError::Unsupported`] を返し、`Var::argmax` は
    /// `Unsupported` のときのみホスト参照実装（`fandhe_ai_autodiff::
    /// eval::argmax`）へフォールバックする（それ以外のエラーは伝播
    /// する。判定迂回経路を作らない。`.claude/rules/security.md` A08）。
    /// 実装側でも `dim` を [`crate::ops_shape::reduce_out_shape`] で
    /// 再検査し、範囲外は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。空縮約は [`Self::min`] と同じくエラーとする。
    fn argmax(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        Err(BackendError::Unsupported(
            "argmax: default fail-safe (no argmax kernel available for this backend; fall \
             back to fandhe_ai_autodiff::eval::argmax)"
                .into(),
        ))
    }

    /// `dim` 軸に沿った最小値の添字（`torch.argmin(dim)` 相当。イシュー
    /// #1720）。[`Self::argmax`] の最小値版で、走査契約・空縮約の扱い
    /// （エラー）・デフォルト実装方針（既定 `Unsupported`・`Var::argmin`
    /// が `fandhe_ai_autodiff::eval::argmin` へフォールバック）は
    /// [`Self::argmax`] と対称（NaN 規約は [`Self::min`] と整合させ、
    /// `v < best` のときのみ更新する）。
    fn argmin(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        Err(BackendError::Unsupported(
            "argmin: default fail-safe (no argmin kernel available for this backend; fall \
             back to fandhe_ai_autodiff::eval::argmin)"
                .into(),
        ))
    }

    /// 平均二乗誤差 `reduction(Σ(pred−target)²)` の forward を 1 個の
    /// 融合カーネルで計算する（イシュー #1045・親イシュー #1043）。
    ///
    /// `pred`／`target` は同一 shape（呼び出し元が [`crate::ops_shape::
    /// require_same_shape`] で検証済み）。戻り値は shape `[]`（スカラー）。
    /// `numel == 0` は `Mean`／`Sum` とも `0.0`（`fandhe_ai_autodiff::eval::
    /// mse_loss` の既存契約と同じ。mean 側はゼロ除算回避、sum 側は空和が
    /// 数学的に 0 のため元々の定義と一致）。
    ///
    /// # デフォルト実装
    ///
    /// 本メソッドは `gemm_bias_act`・`sgd_step_device` と同じ非破壊拡張
    /// （デフォルトメソッド追加。公開 API 非破壊はガードレール条件・
    /// `.claude/rules/security.md`）であり、既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする。
    /// `fandhe_ai_autodiff::var::Var::mse_loss_with` は `Unsupported` の
    /// ときのみ従来のホスト参照実装（`eval::mse_loss`）へフォールバック
    /// し、それ以外のエラーは伝播する（判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。CPU／CUDA／Metal の各実装は
    /// このデフォルトをカーネル内融合実装でオーバーライドする
    /// （`backend-cpu::mse`・`backend-cuda::mse`・`backend-metal::mse`
    /// 参照）。
    fn mse_loss(
        &self,
        _pred: &Tensor<f32>,
        _target: &Tensor<f32>,
        _reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss: default fail-safe (no fused MSE forward kernel available)".into(),
        ))
    }

    /// 平均二乗誤差の backward（`dPred = scale·(pred−target)`）を 1 個の
    /// 融合カーネルで計算する（イシュー #1045）。
    ///
    /// `scale` は呼び出し元（`fandhe_ai_autodiff::grad::vjp` の
    /// `Op::MseLoss` 分岐）が上流勾配 `g`（スカラー）と `reduction` から
    /// 事前計算して渡す（`Mean` は `g·2/n`、`Sum` は `g·2`）。カーネル側は
    /// 縮約種別を意識せずこの `scale` を適用するだけでよい。
    ///
    /// `dTarget = −dPred` は常に成り立つ（`d/dtarget (pred−target)² =
    /// −2(pred−target)`）ため、本メソッドは `dPred` の 1 テンソルのみを
    /// 返す契約とする（`dTarget` を別テンソルとしてカーネルに計算・
    /// 転送させるのは無駄な allocation・D2H を増やすだけであり、融合
    /// カーネルで転送量を削減するという本イシューの目的と矛盾する）。
    /// 呼び出し元がホスト側で `dPred` を符号反転するだけで `dTarget` を
    /// 得る（`grad.rs` 参照）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、`Var::
    /// mse_loss_with` の呼び出し元（`grad::vjp`）は `Unsupported` の
    /// ときのみ既存のホスト参照実装（`mse_loss_vjp`）へフォールバックする。
    fn mse_loss_backward(
        &self,
        _pred: &Tensor<f32>,
        _target: &Tensor<f32>,
        _scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss_backward: default fail-safe (no fused MSE backward kernel available)".into(),
        ))
    }

    /// Huber／SmoothL1 損失（`d = pred − target` として `|d| < delta` で
    /// `0.5·d²`〈`SmoothL1` は `/delta` でスケール〉・それ以外で
    /// `delta·(|d| − 0.5·delta)`〈`SmoothL1` は `|d| − 0.5·delta`〉）の
    /// forward を 1 個の融合カーネルで計算する（イシュー #1739）。
    ///
    /// `pred`／`target` は同一 shape（呼び出し元が [`crate::ops_shape::
    /// require_same_shape`] で検証済み）。`delta` は呼び出し元
    /// （`fandhe_ai_autodiff::var::Var::huber_loss`／`smooth_l1_loss`）が
    /// 有限かつ `> 0` を検証済み。戻り値は shape `[]`（スカラー）。
    /// `numel == 0` は `Mean`／`Sum` とも `0.0`（[`Self::mse_loss`] と
    /// 同じ契約）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張（デフォルトメソッド追加）
    /// であり、既定は [`BackendError::Unsupported`] を返す fail-safe と
    /// する。`Var::huber_loss_impl` は `Unsupported` のときのみ従来の
    /// ホスト参照実装（`eval::huber_loss`）へフォールバックし、それ以外
    /// のエラーは伝播する（判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。CPU／CUDA／Metal の各実装は
    /// このデフォルトをカーネル内融合実装でオーバーライドする
    /// （`backend-cpu::huber`・`backend-cuda::huber`・`backend-metal::huber`
    /// 参照）。
    fn huber_loss(
        &self,
        _pred: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: HuberKind,
        _delta: f32,
        _reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "huber_loss: default fail-safe (no fused Huber/SmoothL1 forward kernel available)"
                .into(),
        ))
    }

    /// Huber／SmoothL1 損失の backward（`dPred = scale·grad_elem(d)`。
    /// `grad_elem(d)` は `|d| < delta` で `d`〈`SmoothL1` は `/delta`〉・
    /// それ以外で `copysign(delta, d)`〈`SmoothL1` は `copysign(1, d)`〉）
    /// を 1 個の融合カーネルで計算する（イシュー #1739）。
    ///
    /// `scale` は呼び出し元（`fandhe_ai_autodiff::grad::vjp` の
    /// `Op::HuberLoss` 分岐）が上流勾配 `g`（スカラー）と `reduction` から
    /// 事前計算して渡す（`Mean` は `g/n`、`Sum` は `g`。[`Self::
    /// mse_loss_backward`] と異なり係数 2 は付かない）。
    ///
    /// `dTarget = −dPred` は常に成り立つ（損失は `d = pred − target`
    /// のみに依存する）ため、[`Self::mse_loss_backward`] と同じ理由で
    /// 本メソッドは `dPred` の 1 テンソルのみを返す契約とする
    /// （呼び出し元がホスト側で符号反転して `dTarget` を得る）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::huber_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、`Var::
    /// huber_loss_impl` の呼び出し元（`grad::vjp`）は `Unsupported` の
    /// ときのみ既存のホスト参照実装（`huber_loss_vjp`）へフォールバック
    /// する。
    fn huber_loss_backward(
        &self,
        _pred: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: HuberKind,
        _delta: f32,
        _scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "huber_loss_backward: default fail-safe (no fused Huber/SmoothL1 backward kernel \
             available)"
                .into(),
        ))
    }

    /// 二値交差エントロピー損失（`BCELoss`／`BCEWithLogitsLoss`。
    /// [`BceKind`] で分岐）の forward を 1 個の融合カーネルで計算する
    /// （イシュー #1737・親イシュー #1609）。
    ///
    /// `input`／`target` は同一 shape（呼び出し元が
    /// [`crate::ops_shape::require_same_shape`] で検証済み）。戻り値は
    /// shape `[]`（スカラー）。`numel == 0` は `Mean`／`Sum` とも `0.0`
    /// （[`Self::mse_loss`] と同じ空縮約契約）。
    ///
    /// `input ∈ [0, 1]`（[`BceKind::Probabilities`] のときのみ）の範囲
    /// 検査は呼び出し元（`fandhe_ai_autodiff::var::Var::bce_loss`）が
    /// 本メソッド呼び出し前にホスト側で行う契約であり、本メソッド自身は
    /// 範囲検査を行わない（カーネル内での分岐・エラー伝播コストを避ける
    /// ため。`.claude/rules/security.md` A03 の観点はホスト側検査で
    /// 満たす）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、
    /// `Var::bce_loss`／`bce_with_logits_loss` は `Unsupported` の
    /// ときのみホスト参照実装（`eval::bce_loss`）へフォールバックする
    /// （それ以外のエラーは伝播する。判定迂回経路を作らない）。
    fn bce_loss(
        &self,
        _input: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: BceKind,
        _reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "bce_loss: default fail-safe (no fused BCE forward kernel available)".into(),
        ))
    }

    /// 二値交差エントロピー損失の backward（`dInput`）を 1 個の融合
    /// カーネルで計算する（イシュー #1737）。
    ///
    /// [`Self::mse_loss_backward`] と異なり `dTarget = -dInput` という
    /// 単純な符号反転関係が成り立たない（`dInput`／`dTarget` の式が
    /// 非対称。`docs/compat-api-scope.md` §1.2 参照）ため、本メソッドは
    /// `dInput` のみを返し、`dTarget` は呼び出し元（`grad::vjp`）が
    /// ホスト側で要素ごとに計算する（新規 GPU カーネル起動・D2H を
    /// 増やさないための設計判断。`mse_loss_backward` の dTarget 省略と
    /// 同じ動機）。
    ///
    /// `scale` は呼び出し元が上流勾配 `g`（スカラー）と `reduction` から
    /// 事前計算して渡す（`Mean` は `g/n`、`Sum` は `g`。二乗誤差の
    /// `2` 倍係数を持つ `mse_loss_backward` の `scale` とは異なる）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::bce_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする。
    fn bce_loss_backward(
        &self,
        _input: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: BceKind,
        _scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "bce_loss_backward: default fail-safe (no fused BCE backward kernel available)".into(),
        ))
    }

    /// 負対数尤度損失（`NLLLoss`。`input` は log 確率・`targets` は正解
    /// クラス添字）の forward を 1 個の融合カーネルで計算する（イシュー
    /// #1738・親イシュー #1609「損失関数の拡張」）。
    ///
    /// `input` は shape `[..., C, ...]`（`class_dim` がクラス軸）、
    /// `targets` は shape `[crate::ops_shape::reduce_out_shape(input.shape(),
    /// Some(class_dim))]` の `i32`（呼び出し元
    /// `fandhe_ai_autodiff::var::Var::nll_loss` が shape 一致・
    /// `0 <= t < C` 範囲を検証済み。本メソッド自身は範囲検査を行わない。
    /// `.claude/rules/security.md` A03 の観点はホスト側検査で満たす）。
    /// 戻り値は shape `[]`（スカラー）。`targets.numel() == 0` は
    /// `Mean`／`Sum` とも `0.0`（[`Self::mse_loss`] と同じ空縮約契約）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、
    /// `Var::nll_loss` は `Unsupported` のときのみホスト参照実装
    /// （`eval::nll_loss`）へフォールバックする（それ以外のエラーは伝播
    /// する。判定迂回経路を作らない）。
    fn nll_loss(
        &self,
        _input: &Tensor<f32>,
        _targets: &Tensor<i32>,
        _class_dim: usize,
        _reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "nll_loss: default fail-safe (no fused NLL forward kernel available)".into(),
        ))
    }

    /// 負対数尤度損失の backward（`dInput`）を 1 個の融合カーネルで計算
    /// する（イシュー #1738）。`targets` は非追跡（`fandhe_ai_autodiff::
    /// tape::Op::CrossEntropyLoss` の `targets` と同型）のため、本
    /// メソッドは `dInput` の 1 テンソルのみを返す契約とする。
    ///
    /// `dInput[(o·C + c)·inner + i] = −scale·1{c == t_s}`（`t_s` は
    /// サンプル `s = o·inner + i` の正解クラス添字）。`scale` は
    /// 呼び出し元（`fandhe_ai_autodiff::grad::vjp` の `Op::NllLoss`
    /// 分岐）が上流勾配 `g`（スカラー）と `reduction` から事前計算して
    /// 渡す（`Mean` は `g/N`、`Sum` は `g`。`N` はサンプル数）。戻り値は
    /// shape `input_shape`。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::nll_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする。
    fn nll_loss_backward(
        &self,
        _input_shape: &[usize],
        _targets: &Tensor<i32>,
        _class_dim: usize,
        _scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "nll_loss_backward: default fail-safe (no fused NLL backward kernel available)".into(),
        ))
    }

    /// Kullback-Leibler ダイバージェンス損失（`KLDivLoss`。[`KlDivTarget`]
    /// で分岐）の forward を 1 個の融合カーネルで計算する（イシュー
    /// #1738）。
    ///
    /// `input`（log 確率）／`target`（[`KlDivTarget`] に応じ確率または
    /// 対数確率）は同一 shape（呼び出し元が [`crate::ops_shape::
    /// require_same_shape`] で検証済み）。戻り値は shape `[]`（スカラー）。
    /// `numel == 0` は `Mean`／`Sum` とも `0.0`（[`Self::mse_loss`] と
    /// 同じ空縮約契約）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、
    /// `Var::kl_div_loss`／`kl_div_loss_with_log_target` は `Unsupported`
    /// のときのみホスト参照実装（`eval::kl_div_loss`）へフォールバック
    /// する（それ以外のエラーは伝播する。判定迂回経路を作らない）。
    fn kl_div_loss(
        &self,
        _input: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: KlDivTarget,
        _reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "kl_div_loss: default fail-safe (no fused KLDiv forward kernel available)".into(),
        ))
    }

    /// KLDiv 損失の backward（`dInput`）を 1 個の融合カーネルで計算する
    /// （イシュー #1738）。
    ///
    /// [`Self::mse_loss_backward`] と異なり `dTarget = −dInput` という
    /// 単純な符号反転関係が成り立たない（`dInput`／`dTarget` の式が
    /// 非対称）ため、本メソッドは `dInput` のみを返し、`dTarget` は
    /// 呼び出し元（`grad::vjp`）がホスト側で要素ごとに計算する（新規
    /// GPU カーネル起動・D2H を増やさないための設計判断。
    /// `mse_loss_backward` の dTarget 省略と同じ動機）。
    ///
    /// `scale` は呼び出し元が上流勾配 `g`（スカラー）と `reduction` から
    /// 事前計算して渡す（`Mean` は `g/n`、`Sum` は `g`）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::kl_div_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする。
    fn kl_div_loss_backward(
        &self,
        _input: &Tensor<f32>,
        _target: &Tensor<f32>,
        _kind: KlDivTarget,
        _scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "kl_div_loss_backward: default fail-safe (no fused KLDiv backward kernel available)"
                .into(),
        ))
    }

    /// 行方向 softmax（`exp(x - max(x)) / sum(exp(x - max(x)))`）の
    /// 独立エントリ（イシュー #1594）。既存の [`Self::run_fused`] 経由
    /// （`match_softmax_plan` の canonical プラン一致限定）とは別に、
    /// `fandhe_ai_autodiff::var::Var::softmax` が直接呼べる入口を提供する。
    ///
    /// **契約**: `dim` が `x` の最終軸のときのみ計算を試みてよい
    /// （[`crate::ops_shape::row_softmax_layout`] が非最終軸を `Ok(None)`
    /// として区別する契約に対応。行カーネルは最終軸専用のため、
    /// 非最終軸は本メソッドをオーバーライドしない実装でも
    /// [`BackendError::Unsupported`] を返す既定のままでよい）。戻り値の
    /// shape は入力 `x` と恒等（softmax は shape 不変）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、`Var::
    /// softmax` は `Unsupported` のときのみホスト参照実装
    /// （`eval::softmax_along`）へフォールバックする（それ以外のエラーは
    /// 伝播する。判定迂回経路を作らない。`.claude/rules/security.md`
    /// A08）。CPU／CUDA／Metal はいずれもこのデフォルトを既存の融合
    /// softmax カーネル（`run_fused` の softmax 一致経路が使うものと同一
    /// のカーネル実体）でオーバーライドする。
    fn softmax(&self, _x: &Tensor<f32>, _dim: usize) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "softmax: default fail-safe (no fused softmax kernel available)".into(),
        ))
    }

    /// `dim` 軸に沿った累積和（`torch.cumsum` 相当。イシュー #1731）。
    /// `dim` 以外の軸の組（lane）ごとに `dim` の添字昇順で
    /// `out[i] = Σ_{j<=i} x[j]` を逐次計算する。出力 shape は入力と
    /// 恒等（累積演算は shape を変えない）。`dim` は呼び出し元
    /// （`fandhe_ai_autodiff::var::Var::cumsum`）が
    /// [`crate::reduce_out_shape`] で範囲検査済み。
    ///
    /// **数値契約**: lane 全体で `f64` アキュムレータを保持し、各
    /// ステップで `acc = acc + (x[i] as f64)` を計算したうえで、
    /// 出力要素 `out[i]` はその時点の `acc` を `f32` へ downcast した
    /// スナップショットとする（次ステップは downcast 後の `f32` を
    /// 読み戻さない。PyTorch CPU の `acc_type<float> = double` と同じ
    /// 読み方。`.claude/rules/coding-rust.md` の f64 アキュムレータ
    /// 方針を forward の scan へ拡張したもの）。この契約により
    /// `cumsum([1e8, 1.0, -1e8], 0) == [1e8, 1e8, 1.0]` となる（f32
    /// 逐次アキュムレータなら末尾が `0.0` になり丸め誤差が蓄積する）。
    /// NaN／inf は IEEE 754 のまま伝播する。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::softmax`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::cumsum` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::cumsum_along`）へフォールバックする
    /// （それ以外のエラーは伝播する。判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。**後続 GPU 実装（CUDA／
    /// Metal）への受け入れ契約**: 本 CPU 参照実装と bit 完全一致
    /// （REQ-2 の tolerance は使わない）。CUDA は native `double` の
    /// lane 逐次カーネル、Metal は `double` 非対応のため
    /// `crates/backend-metal/src/soft_f64.rs` と同型の binary64 逐次
    /// エミュレーションで達成できる。VJP はホスト側（`grad.rs`）に
    /// 留めるため、GPU 実装は forward のみでよい。
    fn cumsum(&self, _x: &Tensor<f32>, _dim: usize) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "cumsum: default fail-safe (no fused cumsum kernel available)".into(),
        ))
    }

    /// `dim` 軸に沿った累積積（`torch.cumprod` 相当。イシュー #1731）。
    /// [`Self::cumsum`] と同じ lane 構造・非破壊拡張・フォールバック
    /// 規律に従うが、アキュムレータは `1.0` から開始し各ステップで
    /// `acc = acc * (x[i] as f64)` を計算する。`f64` アキュムレータに
    /// より `f32` では即座に underflow する極小値の積も、途中の
    /// アキュムレータが有限のまま追跡され続ける（例:
    /// `cumprod([1e-30, 1e-30, 1e30], 0)` の `out[2]` は f32 逐次なら
    /// `0.0` になるが、f64 アキュムレータでは非零有限値になる）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::cumsum`] と同じ非破壊拡張・fail-safe・GPU 受け入れ契約。
    /// 既定は [`BackendError::Unsupported`] を返し、`Var::cumprod` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::cumprod_along`）へフォールバック
    /// する。
    fn cumprod(&self, _x: &Tensor<f32>, _dim: usize) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "cumprod: default fail-safe (no fused cumprod kernel available)".into(),
        ))
    }

    /// 累積最大値（値と索引。`torch.cummax` 相当。イシュー #2636・
    /// `docs/autodiff-cumulative-ops-decision.md`）。出力はいずれも入力と同
    /// shape で、索引は `dim` 軸上の位置（`i32`）。タイは後勝ち・NaN は伝播
    /// （規則の正は [`crate::cumulative`]）。
    ///
    /// # デフォルト実装
    /// [`Self::fft_rfft`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::cumulative_ops::cummax` は `Unsupported` のときだけ
    /// ホスト参照実装 [`crate::cumulative::cummax_host`] へフォールバックし、
    /// それ以外のエラーは伝播する。実装側も `cumulative::cumulative_layout` で
    /// 形状を再検査する（fail-closed）。
    fn scan_cummax(
        &self,
        _x: &Tensor<f32>,
        _dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "scan_cummax: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 累積最小値（値と索引。`torch.cummin` 相当。イシュー #2636）。
    /// 契約は [`Self::scan_cummax`] と同じ。
    fn scan_cummin(
        &self,
        _x: &Tensor<f32>,
        _dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "scan_cummin: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 累積 `logsumexp`（`torch.logcumsumexp` 相当。イシュー #2636）。
    /// 契約は [`Self::scan_cummax`] と同じ（出力は入力と同 shape の値のみ）。
    fn scan_logcumsumexp(
        &self,
        _x: &Tensor<f32>,
        _dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "scan_logcumsumexp: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 3D max pooling（値と索引。`torch.nn.functional.max_pool3d(..., return_indices=True)`
    /// 相当。NCDHW 固定。イシュー #2643・`docs/autodiff-pool3d-ops-decision.md`）。
    /// 出力は `([N,C,Dout,Hout,Wout] の値, 同 shape の `i32` 索引)`。索引は `(n, c)` 平面内
    /// flat 添字 `d·H·W + h·W + w`、タイ先勝ち・NaN 伝播（規則の正は [`crate::pool3d`]）。
    ///
    /// # デフォルト実装
    /// [`Self::scan_cummax`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::pool3d_ops::max_pool3d` は `Unsupported` のときだけホスト参照実装
    /// [`crate::pool3d::max_pool3d_host`] へフォールバックし、それ以外のエラーは伝播する。
    /// 実装側も [`crate::pool3d::pool3d_layout`] で形状・パラメータを再検査する（fail-closed）。
    fn pool3d_max(
        &self,
        _input: &Tensor<f32>,
        _params: &crate::pool3d::Pool3dParams,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "pool3d_max: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 3D average pooling（`torch.nn.functional.avg_pool3d` 相当。`ceil_mode = false`・
    /// `divisor_override = None`。イシュー #2643）。契約は [`Self::pool3d_max`] と同じ
    /// （フォールバック先は [`crate::pool3d::avg_pool3d_host`]）。`params.dilation()` は
    /// `[1, 1, 1]` でなければならない（実装側が `InvalidArgument` で拒否する）。
    fn pool3d_avg(
        &self,
        _input: &Tensor<f32>,
        _params: &crate::pool3d::Pool3dParams,
        _count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "pool3d_avg: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 3D Adaptive average pooling（`torch.nn.functional.adaptive_avg_pool3d` 相当。NCDHW 固定。
    /// イシュー #3823・`docs/autodiff-pool3d-ops-decision.md` §18・§21）。窓は軸ごとの
    /// [`crate::adaptive_window`]、数値契約の正は [`crate::adaptive_pool3d`]。
    ///
    /// # デフォルト実装
    /// [`Self::pool3d_max`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::adaptive_pool3d_ops::adaptive_avg_pool3d` は `Unsupported` のときだけ
    /// ホスト参照実装 [`crate::adaptive_pool3d::adaptive_avg_pool3d_host`] へフォールバックし、
    /// それ以外のエラーは伝播する。実装側も [`crate::adaptive_pool3d::adaptive_pool3d_layout`] で
    /// 形状を再検査する（fail-closed）。
    fn adaptive_pool3d_avg(
        &self,
        _input: &Tensor<f32>,
        _output_size: [usize; 3],
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "adaptive_pool3d_avg: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 3D Adaptive max pooling（値と索引。`F.adaptive_max_pool3d(..., return_indices=True)` 相当）。
    /// 索引は `(n, c)` 平面内 flat 添字 `d·H·W + h·W + w`。契約は [`Self::adaptive_pool3d_avg`] と
    /// 同じ（フォールバック先は [`crate::adaptive_pool3d::adaptive_max_pool3d_host`]）。
    fn adaptive_pool3d_max(
        &self,
        _input: &Tensor<f32>,
        _output_size: [usize; 3],
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "adaptive_pool3d_max: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 2D Fractional max pooling（`F.fractional_max_pool2d(..., return_indices=True)` 相当。
    /// イシュー #3826・`docs/autodiff-pool3d-ops-decision.md` §20・§24）。引数は**ホストで計算済みの
    /// 整数の窓表**（[`crate::fractional_max_pool::FractionalMaxPoolWindows`]）で、乱数標本は渡さない
    /// （GPU 側で窓の式を再計算せず、同じ標本ならバックエンド間で bit 一致させるため）。
    /// 索引は `(n, c)` 平面内 flat 添字 `h·W + w`。
    ///
    /// # デフォルト実装
    /// [`Self::pool3d_max`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff` の `fractional_max_pool_ops` は `Unsupported` のときだけ共有ホストカーネル
    /// [`crate::fractional_max_pool::fractional_max_pool_host`] へフォールバックし、他のエラーは伝播する。
    /// 実装側も窓表の `in_shape` と入力 shape の一致を実体化より前に再検査する（fail-closed）。
    fn fractional_max_pool2d_windows(
        &self,
        _input: &Tensor<f32>,
        _windows: &crate::fractional_max_pool::FractionalMaxPoolWindows<2>,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "fractional_max_pool2d_windows: default fail-safe (no device-side kernel available)"
                .into(),
        ))
    }

    /// 3D Fractional max pooling。索引は `d·H·W + h·W + w`。契約は
    /// [`Self::fractional_max_pool2d_windows`] と同じ。
    fn fractional_max_pool3d_windows(
        &self,
        _input: &Tensor<f32>,
        _windows: &crate::fractional_max_pool::FractionalMaxPoolWindows<3>,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "fractional_max_pool3d_windows: default fail-safe (no device-side kernel available)"
                .into(),
        ))
    }

    /// LocalResponseNorm の forward（`F.local_response_norm` 相当。入力 `[N, C, *S]`。
    /// イシュー #2646・`docs/autodiff-lrn-weight-reparam-decision.md`）。出力は入力と同 shape。
    /// 窓定義・数値契約の正は [`crate::lrn`]。
    ///
    /// # デフォルト実装
    /// [`Self::pool3d_max`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::lrn_ops::local_response_norm` は `Unsupported` のときだけホスト参照実装
    /// [`crate::lrn::local_response_norm_host`] へフォールバックし、それ以外のエラーは伝播する。
    /// 実装側も [`crate::lrn::lrn_layout`] で形状を再検査する（fail-closed）。
    fn lrn_forward(
        &self,
        _input: &Tensor<f32>,
        _params: &crate::lrn::LrnParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "lrn_forward: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// weight_norm の forward（`torch._weight_norm(v, g, dim)` 相当。`w = v·(g/‖v‖)`。イシュー
    /// #2646）。`dim = None` はテンソル全体。`g` の shape 規約は
    /// [`crate::weight_reparam::norm_except_dim_shape`]。契約は [`Self::lrn_forward`] と同じ
    /// （フォールバック先は [`crate::weight_reparam::weight_norm_host`]）。
    fn weight_norm_forward(
        &self,
        _v: &Tensor<f32>,
        _g: &Tensor<f32>,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "weight_norm_forward: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// spectral_norm の forward（`out = W / (uᵀ W_mat v)`。`u`／`v` は更新済みの非追跡状態。
    /// イシュー #2646）。契約は [`Self::lrn_forward`] と同じ（フォールバック先は
    /// [`crate::weight_reparam::spectral_norm_host`]）。
    fn spectral_norm_forward(
        &self,
        _weight: &Tensor<f32>,
        _u: &Tensor<f32>,
        _v: &Tensor<f32>,
        _dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "spectral_norm_forward: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 非定数モード（reflect／replicate／circular）の `pad`（`F.pad` の `mode`
    /// 相当。イシュー #2642・`docs/autodiff-pad-modes-decision.md`）。`pads` は
    /// 先頭軸から順の `(before, after)`（既存 [`Self::pad`] と同じ並び）。出力 shape は
    /// [`crate::ops_shape::pad_out_shape`] が定める。**bit 完全一致契約**（算術を含まない
    /// 純粋なコピー。規則の正は [`crate::pad_modes`]）。
    ///
    /// # デフォルト実装
    /// [`Self::fft_rfft`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::pad_ops::pad_with_mode` は `Unsupported` のときだけ
    /// ホスト参照実装 [`crate::pad_modes::pad_modes_host`] へフォールバックし、
    /// それ以外のエラーは伝播する。実装側も [`crate::pad_modes::pad_modes_layout`] で
    /// 形状・pad 上限を再検査する（fail-closed）。既存 [`Self::pad`] は変更しない。
    fn pad_modes_forward(
        &self,
        _input: &Tensor<f32>,
        _pads: &[(usize, usize)],
        _mode: crate::pad_modes::PadMode,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "pad_modes_forward: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// `kthvalue`（`k` は 1 始まり。値と索引。`torch.kthvalue` 相当。イシュー #2637・
    /// `docs/autodiff-stat-reduce-ops-decision.md`）。出力は `dim` 軸を落とした shape
    /// で、索引は `dim` 軸上の位置（`i32`）。順序規則（安定昇順・NaN 最大）の正は
    /// [`crate::stat_reduce`]。
    ///
    /// # デフォルト実装
    /// [`Self::scan_cummax`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::stat_reduce_ops::kthvalue` は `Unsupported` のときだけ
    /// ホスト参照実装 [`crate::stat_reduce::kthvalue_host`] へフォールバックし、
    /// それ以外のエラーは伝播する。実装側も `stat_reduce::stat_layout` で形状を
    /// 再検査する（fail-closed）。
    fn stat_kthvalue(
        &self,
        _x: &Tensor<f32>,
        _k: usize,
        _dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "stat_kthvalue: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 軸指定の `median`（下側中央値。値と索引。イシュー #2637）。契約は
    /// [`Self::stat_kthvalue`] と同じ。
    fn stat_median_dim(
        &self,
        _x: &Tensor<f32>,
        _dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "stat_median_dim: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 全要素の `median`（0 次元の値のみ。イシュー #2637）。契約は
    /// [`Self::stat_kthvalue`] と同じ。
    fn stat_median_all(&self, _x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "stat_median_all: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// スカラー `q` の `quantile`（`dim = None` は全要素。イシュー #2637）。契約は
    /// [`Self::stat_kthvalue`] と同じ（出力は縮約後 shape の値のみ）。
    fn stat_quantile(
        &self,
        _x: &Tensor<f32>,
        _q: f32,
        _dim: Option<usize>,
        _interpolation: crate::stat_reduce::QuantileInterpolation,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "stat_quantile: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// `nansum`（NaN を無視した和。`dim = None` は全要素。イシュー #2637）。
    /// 契約は [`Self::stat_quantile`] と同じ。
    fn stat_nansum(
        &self,
        _x: &Tensor<f32>,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "stat_nansum: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// `nanmean`（NaN を無視した平均。`dim = None` は全要素。イシュー #2637）。
    /// 契約は [`Self::stat_quantile`] と同じ。
    fn stat_nanmean(
        &self,
        _x: &Tensor<f32>,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "stat_nanmean: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// `histc`（ヒストグラム。入力は平坦化され出力は長さ `bins` の `f32` カウント。
    /// イシュー #2638）。
    ///
    /// # デフォルト実装
    /// [`Self::scan_cummax`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::binning_ops::histc` は `Unsupported` のときだけホスト参照実装
    /// [`crate::binning::histc_host`] へフォールバックし、それ以外のエラーは伝播する。
    /// 実装側も `binning::histc_check` で引数を再検査する（fail-closed）。非微分。
    fn binning_histc(
        &self,
        _x: &Tensor<f32>,
        _bins: usize,
        _min: f32,
        _max: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "binning_histc: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 重みなし `bincount`（`i32` カウント。イシュー #2638）。契約は
    /// [`Self::binning_histc`] と同じ（フォールバック先は
    /// [`crate::binning::bincount_host`]）。
    fn binning_bincount(
        &self,
        _input: &Tensor<i32>,
        _minlength: usize,
    ) -> Result<Tensor<i32>, BackendError> {
        Err(BackendError::Unsupported(
            "binning_bincount: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 重みあり `bincount`（`f32`。イシュー #2638）。契約は [`Self::binning_histc`] と
    /// 同じ（フォールバック先は [`crate::binning::bincount_weighted_host`]）。
    fn binning_bincount_weighted(
        &self,
        _input: &Tensor<i32>,
        _weights: &Tensor<f32>,
        _minlength: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "binning_bincount_weighted: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// `searchsorted`／`bucketize` 共通の二分探索（`right = false` は下限・`true` は上限。
    /// 出力は `values` と同 shape の `i32` 索引。イシュー #2638）。契約は
    /// [`Self::binning_histc`] と同じ（フォールバック先は
    /// [`crate::binning::searchsorted_host`]）。`bucketize` は `(boundaries, input)` で呼ぶ
    /// 1 次元特例。
    fn binning_searchsorted(
        &self,
        _sorted_sequence: &Tensor<f32>,
        _values: &Tensor<f32>,
        _right: bool,
    ) -> Result<Tensor<i32>, BackendError> {
        Err(BackendError::Unsupported(
            "binning_searchsorted: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 行方向 log_softmax（`x − m − ln(Σ exp(x − m))`。`m` は行 max）の
    /// 独立エントリ（イシュー #1594）。[`Self::softmax`] と同じ最終軸
    /// 限定契約・非破壊拡張・フォールバック規律に従う
    /// （`Var::log_softmax` は `Unsupported` のときのみ `eval::
    /// log_softmax_along` へフォールバックする）。
    ///
    /// **`ln(softmax(x))` にしない理由**: softmax の出力がアンダー
    /// フローで `0.0` になった要素で `ln(0.0) = -inf` を経由し数値精度を
    /// 落とすため、`x − m − ln(Σexp(x−m))` の解析形で計算する（PyTorch
    /// `F.log_softmax` と同じ安定化方針）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::softmax`] と同じ非破壊拡張・fail-safe。CPU は融合
    /// カーネル（`backend-cpu::softmax::run_log_softmax_f32`）で
    /// オーバーライドする。CUDA（`backend-cuda::softmax::CudaSoftmax::
    /// run_log_softmax_f32`）・Metal（`backend-metal::softmax::
    /// MetalSoftmax::run_log_softmax_f32`）も GPU カーネルでオーバー
    /// ライドしている（イシュー #2155。`Self::softmax` と同じ online
    /// softmax の `(m, l)` 計算を共有し、最終書き出しのみ
    /// `(x - m) - ln(l)` に変える。CPU 参照実装との数値一致は bit 完全
    /// 一致を主張せず REQ-2 統一複合判定〈相対誤差 1e-3 未満または
    /// 絶対誤差 1e-5 未満〉で検証する）。非最終軸は 3 バックエンドとも
    /// この既定〈`Unsupported`〉のままホストフォールバックへ委ねる。
    fn log_softmax(&self, _x: &Tensor<f32>, _dim: usize) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "log_softmax: default fail-safe (no fused log_softmax kernel available)".into(),
        ))
    }

    /// `log_softmax` の backward（VJP）をカーネル 1 個で計算する
    /// エントリ（イシュー #1949・親 #1947）。`out` は forward 記録値
    /// `y = log_softmax(x, dim)`（`Self::log_softmax` または
    /// ホスト参照実装 `eval::log_softmax_along` のいずれで得た値でも
    /// よい。数式上 forward の生成元に依存しない）、`upstream` は `y`
    /// と同一 shape の上流勾配 `g`。意味論は
    /// `dx = g − exp(y)·Σ_dim(g)`（`Σ_dim` は `dim` 軸に沿った縮約。
    /// `Var::log_softmax` の既存ホスト VJP `grad::log_softmax_vjp_along`
    /// と同じ式）。戻り値 shape は `out`（および `upstream`）と同一。
    ///
    /// **数値契約**: `Σ_dim(g)` は要素を直接 `f64` へ昇格してから加算
    /// する縮約（`.claude/rules/coding-rust.md` の勾配長軸縮約契約。
    /// 要素積を伴わない単純和のため二乗和方式ではなく直接昇格）。GPU
    /// 実装（warp／simdgroup 単位の butterfly 縮約等）は縮約の結合順序
    /// がホスト参照実装（`dim` 添字の昇順逐次和）と異なりうるため、
    /// **bit 完全一致は要求せず** REQ-2 統一複合判定（相対誤差 1e-3
    /// 未満 または 絶対誤差 1e-5 未満）で検証する。tolerance／baseline
    /// は変更しない。
    ///
    /// `dim` は `out`／`upstream` の最終軸限定（`Self::log_softmax` と
    /// 同じ最終軸限定契約）。非最終軸の呼び出しは実装側で
    /// `Unsupported` を返してよい（呼び出し元がホストへフォールバック
    /// する）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::log_softmax`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Op::LogSoftmax` の VJP
    /// （`fandhe_ai_autodiff::grad`）は `Unsupported` のときのみ既存
    /// ホスト参照実装（`grad::log_softmax_vjp_along`）へフォールバック
    /// する（それ以外のエラーは伝播する。判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。本イシュー時点で CPU に
    /// 専用カーネルは存在しないためこの既定のまま（ホスト
    /// フォールバックに委ねる）で、CUDA は 1 warp = 1 行の融合
    /// カーネル、Metal は `Σ_dim(g)` を soft-f64（binary64 逐次和の
    /// 64bit 整数ソフトウェアエミュレーション）で計算する 2 パス
    /// カーネルでそれぞれオーバーライドする（イシュー #1952。Metal
    /// 実装は `docs/backend-metal-reduce-sum-design.md` 追補節を
    /// 参照）。
    fn log_softmax_backward(
        &self,
        _out: &Tensor<f32>,
        _upstream: &Tensor<f32>,
        _dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "log_softmax_backward: default fail-safe (no fused log_softmax backward kernel available)"
                .into(),
        ))
    }

    /// `inputs` を `dim` 軸で連結する（`torch.cat` 相当。イシュー
    /// #1598）。入力は strided view（`contiguous()` を経ずに渡されうる）
    /// でよく、出力は必ず contiguous・**bit 完全一致のコピー**（丸め
    /// なし。REQ-2 の複合判定より強い bit 同一を parity テストで要求
    /// する）。`dim` 以外の軸の shape 一致は呼び出し元
    /// （[`crate::ops_shape::concat_out_shape`]）で検査済みだが、実装側
    /// でも `inputs` の shape を再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed。
    /// 判定迂回経路を作らない。`.claude/rules/security.md` A08）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::softmax`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::cat`（`grad.rs::
    /// concat_with_fallback` 経由）は `Unsupported` のときのみホスト
    /// 参照実装（`eval::concat`）へフォールバックする（それ以外の
    /// エラーは伝播する）。
    fn concat(&self, _inputs: &[&Tensor<f32>], _dim: usize) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "concat: default fail-safe (no fused concat kernel available)".into(),
        ))
    }

    /// 条件テンソルによる要素選択（`torch.where` 相当。イシュー
    /// #1637）。`cond` は `a`／`b` と同じ shape へ broadcast 済みの
    /// **f32 マスク**として渡される（`Tensor<bool>` はデバイス転送
    /// 契約〈`MemoryOps` は f32 専用〉の対象外のため、呼び出し元
    /// `fandhe_ai_autodiff::var::Var::where_cond` が bool→f32 変換を
    /// 1 回だけ行い `out_shape` ちょうどの contiguous テンソルへ
    /// 実体化する）。真偽の判定契約は**3 バックエンド共通で
    /// `c != 0.0`**（CPU `Rust c != 0.0`・CUDA `c != 0.0f`・Metal MSL
    /// `c != 0.0f`。NaN マスクは呼び出し元で発生し得ないため考慮不要）。
    /// `cond`／`a`／`b` は全て同一 shape（`out_shape`）であること。
    /// 出力 shape は `a`（＝`b`＝`cond`）と恒等。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::concat`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::where_cond` は
    /// `Unsupported` のときのみホスト参照実装（`eval::where_cond`）へ
    /// フォールバックする（それ以外のエラーは伝播する。判定迂回経路を
    /// 作らない。`.claude/rules/security.md` A08）。実装側でも
    /// `cond`／`a`／`b` の shape を再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed）。
    fn where_cond(
        &self,
        _cond: &Tensor<f32>,
        _a: &Tensor<f32>,
        _b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "where_cond: default fail-safe (no fused where kernel available)".into(),
        ))
    }

    /// マスク位置を定数 `value` で置換する（`torch.masked_fill` 相当。
    /// イシュー #1637）。`mask` は `x` と同じ shape へ broadcast 済みの
    /// f32 マスク（[`Self::where_cond`] と同じ `c != 0.0` 判定契約・
    /// bool→f32 変換の位置づけ）。`mask` の要素が真（`!= 0.0`）の位置を
    /// `value` に置換し、それ以外は `x` の値をそのまま返す。出力 shape
    /// は `x` と恒等。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::where_cond`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::masked_fill` は
    /// `Unsupported` のときのみホスト参照実装（`eval::masked_fill`）へ
    /// フォールバックする。実装側でも `x`／`mask` の shape 一致を
    /// 再検査し、不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn masked_fill(
        &self,
        _x: &Tensor<f32>,
        _mask: &Tensor<f32>,
        _value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "masked_fill: default fail-safe (no fused masked_fill kernel available)".into(),
        ))
    }

    /// `dim` 軸に沿って `index` が指す要素を独立に読み出す
    /// （`torch.gather` 相当。イシュー #1776）。各出力位置 `p`
    /// （`p` は `index.shape()` 上の多次元添字）は
    /// `out[p] = input[p[0], .., index[p], .., p[rank-1]]`
    /// （`index[p]` を `dim` 軸の添字に差し替えた位置から読む）で
    /// 決まり、出力位置同士の書き込み衝突がないため決定的集約順序の
    /// 契約は不要（[`ScatterReduce`] doc 参照）。`index` の値は
    /// `[0, input.shape()[dim])` の範囲内であることを呼び出し元
    /// （`fandhe_ai_autodiff::var::Var::gather`）が forward 時点で
    /// 検査済み（本メソッドは値検査を行わない前提）。
    ///
    /// 出力 shape は `index.shape()` と恒等（`dim` 軸以外は
    /// `input.shape()` と一致する必要がある。
    /// [`crate::ops_shape::gather_out_shape`] 参照）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::masked_fill`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::gather` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::gather`）へフォールバックする
    /// （それ以外のエラーは伝播する。判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。実装側でも `input`／`index`
    /// の shape を [`crate::ops_shape::gather_out_shape`] で再検査し、
    /// 不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn gather(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _index: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "gather: default fail-safe (no fused gather kernel available)".into(),
        ))
    }

    /// 各軸を `(before, after)` だけ定数値 `value` で拡張する
    /// （`torch.nn.functional.pad(mode='constant')` 相当。イシュー
    /// #1756）。出力の各要素は「`input` 内部位置ならそのままコピー・
    /// パディング領域なら `value`」の 2 分岐のみで決まる純粋なコピー
    /// 演算（算術を含まない）であり、`f64` アキュムレータ契約は非該当。
    /// バックエンド間数値一致は REQ-2 複合判定ではなく **bit 完全
    /// 一致**（`value` が NaN の場合のみクラス一致。`.claude/rules/
    /// coding-rust.md` 数値契約節参照）。
    ///
    /// `pads` は先頭次元から順に対応する（PyTorch `F.pad` の「末尾次元
    /// から逆順の平坦リスト」とは異なる意図的な設計。
    /// `docs/compat-feature-gap.md` 追補参照）。出力 shape は
    /// [`crate::ops_shape::pad_out_shape`] が定める。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gather`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::pad` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::pad`）へフォールバックする（それ
    /// 以外のエラーは伝播する。判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。実装側でも `input.shape()`
    /// と `pads` を [`crate::ops_shape::pad_out_shape`] で再検査し、
    /// 不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn pad(
        &self,
        _input: &Tensor<f32>,
        _pads: &[(usize, usize)],
        _value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "pad: default fail-safe (no fused pad kernel available)".into(),
        ))
    }

    /// Conv2d の im2col（`torch.nn.functional.unfold` の grouped 版相当。
    /// イシュー #1764・設計 `docs/conv-ops-design.md` §5／§8）。
    ///
    /// `input: [N, Cin, H, W]` を `[N, G, Cin_g·kH·kW, Hout·Wout]`
    /// （`K_g` 軸は `(c_in_g, kh, kw)` の row-major・`P` 軸は
    /// `(oh, ow)` の row-major）へ展開する。padding 位置には `0.0` を
    /// 書く（padded 入力を実体化しない。境界は手動検査。REQ-8）。出力
    /// shape は [`crate::ops_shape::im2col_out_shape`] が定める。
    ///
    /// 数値契約: 算術を含まない純粋なコピー演算のため **bit 完全
    /// 一致**（`.claude/rules/coding-rust.md` 数値契約節・[`Self::pad`]
    /// と同型）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::pad`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、
    /// `fandhe_ai_autodiff::grad::im2col_with_fallback` は `Unsupported`
    /// のときのみホスト参照実装（`fandhe_ai_autodiff::eval::im2col`）へ
    /// フォールバックする（それ以外のエラーは伝播する。判定迂回経路を
    /// 作らない。`.claude/rules/security.md` A08）。実装側でも
    /// `input.shape()` と `params` を [`crate::ops_shape::im2col_out_shape`]
    /// で再検査し、不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn im2col(
        &self,
        _input: &Tensor<f32>,
        _params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "im2col: default fail-safe (no fused im2col kernel available)".into(),
        ))
    }

    /// Conv2d の col2im（[`Self::im2col`] の随伴＝転置畳み込みの fold。
    /// イシュー #1764・設計 `docs/conv-ops-design.md` §6.2／§8）。
    ///
    /// `d_col: [N, G, Cin_g·kH·kW, Hout·Wout]` を `input_shape:
    /// [N, Cin, H, W]` へ畳み戻す。入力位置定常（1 出力要素＝1 入力
    /// 位置）の走査で `(kh, kw)` を row-major に加算し、重なり窓
    /// （`stride < dilation·(kernel−1)+1`）は **`f64` アキュムレータへ
    /// 逐次加算・最後に 1 回 `f32` へ downcast**する（`.claude/rules/
    /// coding-rust.md` の勾配の長軸縮約規約。CUDA は `double`・Metal は
    /// `soft_f64`。3 バックエンド **bit 完全一致**）。座標
    /// `(h + p_h) − kh·d_h` 等は `checked_sub` で符号安全に計算し、
    /// アンダーフロー（＝この `(kh, kw)` は寄与なし）は `usize` の
    /// 通常減算で panic／ラップアラウンドさせず早期スキップする
    /// （設計 doc §6.2「訂正 2」）。padding 領域への書き込みは行わない。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::im2col`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、
    /// `fandhe_ai_autodiff::grad::col2im_with_fallback` は `Unsupported`
    /// のときのみホスト参照実装（`fandhe_ai_autodiff::eval::col2im`）へ
    /// フォールバックする。実装側でも `d_col.shape()`／`input_shape`／
    /// `params` を再検査し、不一致は [`BackendError::ShapeMismatch`]
    /// を返すこと（fail-closed）。
    fn col2im(
        &self,
        _d_col: &Tensor<f32>,
        _input_shape: &[usize],
        _params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "col2im: default fail-safe (no fused col2im kernel available)".into(),
        ))
    }

    /// Conv2d の直接融合カーネル入口（`torch.nn.functional.conv2d`
    /// 相当。イシュー #1764・設計 `docs/conv-ops-design.md` §5.3／§8）。
    ///
    /// **既定 `Unsupported` の純粋な override フック**
    /// （[`Self::linear_forward_device`] と同じ fail-safe 型）。v1 では
    /// 3 バックエンドとも override せず、
    /// `fandhe_ai_autodiff::grad::conv2d_with_fallback`（`ops.conv2d` →
    /// `Unsupported` のときのみ [`Self::im2col`] → [`Self::gemm_batched`]
    /// → `ops.add`〈bias〉の段階的合成）を経由する（CPU 参照実装は
    /// この合成経路そのもの）。将来 GPU が direct／fused カーネルで
    /// override する場合は CPU 参照実装に対し REQ-2 複合判定を満たす
    /// こと。
    fn conv2d(
        &self,
        _input: &Tensor<f32>,
        _weight: &Tensor<f32>,
        _bias: Option<&Tensor<f32>>,
        _params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "conv2d: default fail-safe (no fused conv2d kernel available)".into(),
        ))
    }

    /// Conv3d の im2col（[`Self::im2col`] の空間 3 軸一般化。イシュー
    /// #2158・設計 `docs/conv-ops-design.md` §16）。
    ///
    /// `input: [N, Cin, D, H, W]` を `[N, G, Cin_g·kD·kH·kW,
    /// Dout·Hout·Wout]`（`K_g` 軸は `(c_in_g, kd, kh, kw)` の
    /// row-major・`P` 軸は `(od, oh, ow)` の row-major）へ展開する。
    /// 出力 shape は [`crate::ops_shape::im2col3d_out_shape`] が定める。
    ///
    /// 数値契約: [`Self::im2col`] と同じ純粋なコピー演算のため **bit
    /// 完全一致**。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::im2col`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、
    /// `fandhe_ai_autodiff::grad::im2col3d_with_fallback` は `Unsupported`
    /// のときのみホスト参照実装（`fandhe_ai_autodiff::eval::im2col3d`）へ
    /// フォールバックする。実装側でも `input.shape()` と `params` を
    /// [`crate::ops_shape::im2col3d_out_shape`] で再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed）。
    fn im2col3d(
        &self,
        _input: &Tensor<f32>,
        _params: &Conv3dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "im2col3d: default fail-safe (no fused im2col3d kernel available)".into(),
        ))
    }

    /// Conv3d の col2im（[`Self::im2col3d`] の随伴。イシュー #2158・
    /// 設計 `docs/conv-ops-design.md` §16）。
    ///
    /// `d_col: [N, G, Cin_g·kD·kH·kW, Dout·Hout·Wout]` を
    /// `input_shape: [N, Cin, D, H, W]` へ畳み戻す。重なり窓は
    /// [`Self::col2im`] と同じく `(kd, kh, kw)` row-major で **`f64`
    /// アキュムレータへ逐次加算・最後に 1 回 `f32` へ downcast**する
    /// （`.claude/rules/coding-rust.md` の勾配の長軸縮約規約）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::col2im`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、
    /// `fandhe_ai_autodiff::grad::col2im3d_with_fallback` は `Unsupported`
    /// のときのみホスト参照実装（`fandhe_ai_autodiff::eval::col2im3d`）へ
    /// フォールバックする。実装側でも `d_col.shape()`／`input_shape`／
    /// `params` を再検査し、不一致は [`BackendError::ShapeMismatch`]
    /// を返すこと（fail-closed）。
    fn col2im3d(
        &self,
        _d_col: &Tensor<f32>,
        _input_shape: &[usize],
        _params: &Conv3dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "col2im3d: default fail-safe (no fused col2im3d kernel available)".into(),
        ))
    }

    /// Conv3d の直接融合カーネル入口（`torch.nn.functional.conv3d`
    /// 相当。イシュー #2158・設計 `docs/conv-ops-design.md` §16）。
    ///
    /// **既定 `Unsupported` の純粋な override フック**
    /// （[`Self::conv2d`] と同じ fail-safe 型）。v1 では 3 バックエンド
    /// とも override せず、`fandhe_ai_autodiff::grad::conv3d_with_fallback`
    /// （`ops.conv3d` → `Unsupported` のときのみ [`Self::im2col3d`] →
    /// [`Self::gemm_batched`] → `ops.add`〈bias〉の段階的合成）を経由
    /// する。将来 GPU が direct／fused カーネルで override する場合は
    /// CPU 参照実装に対し REQ-2 複合判定を満たすこと。
    fn conv3d(
        &self,
        _input: &Tensor<f32>,
        _weight: &Tensor<f32>,
        _bias: Option<&Tensor<f32>>,
        _params: &Conv3dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "conv3d: default fail-safe (no fused conv3d kernel available)".into(),
        ))
    }

    /// 2 次元 max pooling（`torch.nn.functional.max_pool2d` 相当。NCHW
    /// 固定。イシュー #1728・設計 `docs/pooling-ops-design.md`）。
    /// `input: [N, C, H, W]`。戻り値は `(values, index)` で、`values`
    /// の shape は [`crate::ops_shape::pool2d_out_shape`] が定める
    /// `[N, C, Hout, Wout]`・`index` は同 shape の `Tensor<i32>` で
    /// 各出力位置が選んだ窓内要素の `(c, n)` 平面内 flat 添字
    /// `h·W + w`（設計 doc §5「MaxPool の索引表現」）。
    ///
    /// タイ規則・NaN 伝播は設計 doc §5 を正とする: 窓内を `kh` 外側・
    /// `kw` 内側の row-major で走査し、`v > best || (v.is_nan() &&
    /// !best.is_nan())` の条件で先勝ち更新する（同値は最初の添字が
    /// 残り、NaN が現れたら以後 NaN 以外に更新されない・最初の NaN
    /// の添字が残る）。padding 位置は走査対象外（設計 doc §3 の
    /// padding 上限〈`padding <= kernel/2`〉と `dilation` の組合せに
    /// より窓が空になる場合は [`crate::ops_shape::pool2d_out_shape`]
    /// が事前に拒否するため、本メソッドは「窓内に有効入力が 0 件」
    /// という状態を想定しない）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::conv2d`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::max_pool2d` は
    /// `Unsupported` のときのみホスト参照実装（`fandhe_ai_autodiff::
    /// eval::max_pool2d`）へフォールバックする。実装側でも
    /// `input.shape()`／`params` を
    /// [`crate::ops_shape::pool2d_out_shape`] で再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed）。
    fn max_pool2d(
        &self,
        _input: &Tensor<f32>,
        _params: &Pool2dParams,
    ) -> Result<(Tensor<f32>, crate::tensor::Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "max_pool2d: default fail-safe (no fused max_pool2d kernel available)".into(),
        ))
    }

    /// 2 次元 average pooling（`torch.nn.functional.avg_pool2d`
    /// 相当。NCHW 固定。イシュー #1728・設計 `docs/pooling-ops-
    /// design.md`）。`input: [N, C, H, W]`。出力 shape は
    /// [`crate::ops_shape::pool2d_out_shape`] が定める
    /// `[N, C, Hout, Wout]`。
    ///
    /// `count_include_pad`（PyTorch と同名の引数）: `true` なら
    /// divisor は常に `kernel_size[0]·kernel_size[1]`（設計上
    /// `ceil_mode=false` 固定のため窓が padded 境界を超えることはない
    /// ——設計 doc §5「AvgPool の divisor」）・`false` なら padding を
    /// 除いた有効要素数。窓内の縮約は
    /// **`f64` アキュムレータへ row-major 逐次加算・最後に 1 回
    /// `f32` へ downcast**する（`.claude/rules/coding-rust.md` の
    /// 勾配の長軸縮約規約と同型の数値契約。3 バックエンド bit
    /// 完全一致）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::max_pool2d`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::avg_pool2d` は
    /// `Unsupported` のときのみホスト参照実装（`fandhe_ai_autodiff::
    /// eval::avg_pool2d`）へフォールバックする。実装側でも
    /// `input.shape()`／`params` を
    /// [`crate::ops_shape::pool2d_out_shape`] で再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed）。
    fn avg_pool2d(
        &self,
        _input: &Tensor<f32>,
        _params: &Pool2dParams,
        _count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "avg_pool2d: default fail-safe (no fused avg_pool2d kernel available)".into(),
        ))
    }

    /// 2 次元 adaptive average pooling（`torch.nn.functional.
    /// adaptive_avg_pool2d` 相当。NCHW 固定。イシュー #1728・設計
    /// `docs/pooling-ops-design.md`）。`input: [N, C, H, W]`・
    /// `output_size: [Hout, Wout]`（`1` 以上）。出力 shape は
    /// [`crate::ops_shape::adaptive_pool2d_out_shape`] が検査・確定
    /// する `[N, C, Hout, Wout]`。
    ///
    /// 出力位置 `(oh, ow)` ごとの窓は PyTorch と同じ動的窓式
    /// `[floor(o·in/out), ceil((o+1)·in/out))`（[`crate::
    /// adaptive_window`] を forward／VJP 双方が単一情報源として共有
    /// する。設計 doc §4）。縮約の数値契約は [`Self::avg_pool2d`]
    /// （`count_include_pad=true` 相当。adaptive の divisor は常に
    /// 実際の窓要素数）と同じ `f64` アキュムレータ方式。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::avg_pool2d`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、
    /// `Var::adaptive_avg_pool2d` は `Unsupported` のときのみホスト
    /// 参照実装（`fandhe_ai_autodiff::eval::adaptive_avg_pool2d`）へ
    /// フォールバックする。実装側でも `input.shape()`／
    /// `output_size` を
    /// [`crate::ops_shape::adaptive_pool2d_out_shape`] で再検査し、
    /// 不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn adaptive_avg_pool2d(
        &self,
        _input: &Tensor<f32>,
        _output_size: [usize; 2],
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "adaptive_avg_pool2d: default fail-safe (no fused adaptive_avg_pool2d kernel available)"
                .into(),
        ))
    }

    /// 2 次元 adaptive max pooling（`torch.nn.AdaptiveMaxPool2d`
    /// 相当。NCHW 固定。イシュー #2160・設計 `docs/pooling-ops-
    /// design.md` §11）。`input: [N, C, H, W]`・`output_size:
    /// [Hout, Wout]`（`1` 以上）。出力 shape は [`crate::ops_shape::
    /// adaptive_pool2d_out_shape`] が検査・確定する
    /// `[N, C, Hout, Wout]`。戻り値は `(values, index)` で、
    /// `index`（`(n,c)` 平面内 flat 添字 `h·W+w`）の意味論は
    /// [`Self::max_pool2d`] と同一。
    ///
    /// 出力位置 `(oh, ow)` ごとの窓は [`Self::adaptive_avg_pool2d`]
    /// と同じ動的窓式（[`crate::adaptive_window`] を forward／VJP
    /// 双方が単一情報源として共有）。タイ規則・NaN 伝播は
    /// [`Self::max_pool2d`] と同一（先勝ち更新・`v > best ||
    /// (v.is_nan() && !best.is_nan())`）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::adaptive_avg_pool2d`] と同じ非破壊拡張・fail-safe。
    /// 既定は [`BackendError::Unsupported`] を返し、
    /// `fandhe_ai_autodiff` 側は `Unsupported` のときのみホスト参照
    /// 実装（`fandhe_ai_autodiff::eval::adaptive_max_pool2d`）へ
    /// フォールバックする。実装側でも `input.shape()`／
    /// `output_size` を
    /// [`crate::ops_shape::adaptive_pool2d_out_shape`] で再検査し、
    /// 不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn adaptive_max_pool2d(
        &self,
        _input: &Tensor<f32>,
        _output_size: [usize; 2],
    ) -> Result<(Tensor<f32>, crate::tensor::Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "adaptive_max_pool2d: default fail-safe (no fused adaptive_max_pool2d kernel available)"
                .into(),
        ))
    }

    /// `dim` 軸に沿って `index` が指す位置へ `src` の値を書き込む
    /// （`torch.scatter`／`torch.scatter_add` 相当。`reduce` で選択。
    /// イシュー #1776）。出力 shape は `input.shape()` と恒等
    /// （scatter は shape を変えない）。`index`／`src` は同一 shape
    /// であることを要求する（本実装の簡略化。PyTorch の
    /// `index.size(d) <= src.size(d)` という緩い制約は対象外。
    /// [`crate::ops_shape::scatter_out_shape`] 参照）。
    ///
    /// 同一出力位置に複数回書き込まれる場合の意味論・数値契約は
    /// [`ScatterReduce`] のドキュメントを正とする（決定的集約順序・
    /// `Add` の `f64` アキュムレータ契約）。`index` の値は
    /// `[0, input.shape()[dim])` の範囲内であることを呼び出し元
    /// （`fandhe_ai_autodiff::var::Var::scatter`／`scatter_add`）が
    /// forward 時点で検査済み（本メソッドは値検査を行わない前提）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gather`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::scatter`／
    /// `scatter_add` は `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::scatter`。[`ScatterReduce`] の
    /// 決定的集約契約に厳密に従う）へフォールバックする。実装側でも
    /// `input`／`index`／`src` の shape を
    /// [`crate::ops_shape::scatter_out_shape`] で再検査し、不一致は
    /// [`BackendError::ShapeMismatch`] を返すこと（fail-closed）。
    fn scatter(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _index: &Tensor<i32>,
        _src: &Tensor<f32>,
        _reduce: ScatterReduce,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "scatter: default fail-safe (no fused scatter kernel available)".into(),
        ))
    }

    /// `scatter_reduce`（`torch.scatter_reduce` 相当。`Sum`／`Prod`／`Mean`／
    /// `Amax`／`Amin` と `include_self`。イシュー #2641・
    /// `docs/autodiff-indexed-update-ops-decision.md`）。出力は `input` と同 shape。
    /// 数値契約（走査順・`f64` アキュムレータ・タイ／NaN 規則）の正は
    /// [`crate::indexed_update`]。既存の [`Self::scatter`]／[`ScatterReduce`] は
    /// 拡張せず（未知 variant が黙って `Overwrite` になる経路を避けるため）、
    /// 別 enum [`crate::ScatterReduceMode`] の別メソッドとして提供する。
    ///
    /// # デフォルト実装
    /// [`Self::scan_cummax`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::indexed_update_ops::scatter_reduce` は `Unsupported`
    /// のときだけ共有ホストカーネル [`crate::indexed_update::scatter_reduce_host`]
    /// へフォールバックし、それ以外のエラーは伝播する。実装側も
    /// [`crate::indexed_update::scatter_reduce_layout`] で形状・`index` 範囲を
    /// 再検査する（fail-closed）。
    fn indexed_scatter_reduce(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _index: &Tensor<i32>,
        _src: &Tensor<f32>,
        _mode: crate::ScatterReduceMode,
        _include_self: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "indexed_scatter_reduce: default fail-safe (no device-side kernel available)".into(),
        ))
    }

    /// 空間軸（末尾 `size.len()` 軸）を `size` へリサンプリングする
    /// （`torch.nn.functional.interpolate`／`tf.image.resize` 相当。
    /// イシュー #1757）。先頭の残り軸（batch／channel 等）は素通し。
    /// 出力 shape は [`crate::ops_shape::interpolate_out_shape`] が
    /// 検査・確定する（`shape[..rank-k]` に `size` を連結した形）。
    ///
    /// [`InterpolateMode::Nearest`] の添字式・数値契約は同 variant の
    /// doc を正とする——float を使わない整数演算のみのため forward は
    /// **3 バックエンド間で構造的に bit 完全一致**する（`InterpolateMode`
    /// は `#[non_exhaustive]` のため、実装が未対応の variant（本
    /// crate 側で追加され得る `Bilinear`／`NearestExact`／`Area`／
    /// `Linear`／`Trilinear`／`Bicubic` 等）に遭遇した場合は
    /// [`BackendError::Unsupported`] を返す契約とする）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::scatter`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::interpolate` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::interpolate_nearest`）へ
    /// フォールバックする（それ以外のエラーは伝播する。判定迂回経路を
    /// 作らない。`.claude/rules/security.md` A08）。実装側でも
    /// `input`／`size` を [`crate::ops_shape::interpolate_out_shape`]
    /// で再検査し、不一致は [`BackendError::ShapeMismatch`] を返す
    /// こと（fail-closed）。
    fn interpolate(
        &self,
        _input: &Tensor<f32>,
        _size: &[usize],
        _mode: InterpolateMode,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "interpolate: default fail-safe (no fused interpolate kernel available)".into(),
        ))
    }

    /// `dim` 軸に沿って `input` を並べ替える（`torch.sort` 相当。
    /// イシュー #1733）。戻り値は `(values, index)` で、`values` は
    /// 並べ替え後の値、`index` は元の（`dim` 軸上の）添字（PyTorch の
    /// `torch.sort` の第 2 戻り値と同じ意味論。`values[.., i, ..] ==
    /// input[.., index[.., i, ..], ..]`）。出力 shape は両方とも
    /// `input.shape()` と恒等（[`crate::ops_shape::sort_out_shape`]
    /// 参照）。
    ///
    /// **順序契約（実装側が必ず守ること。後続 GPU 実装〈イシュー
    /// #1741〉の bit 一致契約の正）**:
    /// 1. **安定性**: 同値（ties）は `descending` の値に関わらず元の
    ///    `dim` 軸上の添字の昇順で並ぶ（`descending` でも「値の降順・
    ///    同値内は添字昇順」——単純な昇順ソート結果の `reverse()` は
    ///    同値の添字順を反転させてしまうため禁止）。
    /// 2. **NaN**: `f32::partial_cmp` が `None` を返す比較は
    ///    「NaN は任意の非 NaN より大きい・NaN 同士は同値（1 の安定性
    ///    契約に従う）」として扱う（PyTorch `torch.sort` と同じ）。
    /// 3. **±0**: `partial_cmp` は `-0.0` と `0.0` を `Equal` とみなす
    ///    ため、1 の安定性契約により同値扱い（添字順）となる。
    /// 4. **決定性**: 単一スレッド逐次実装とし run-to-run で bit
    ///    同一の出力を返す（並列化する場合も本契約の観測結果を
    ///    不変に保つこと。`.claude/rules/out-of-scope-tracking.md`
    ///    対象・並列化自体は本イシューのスコープ外）。
    ///
    /// `values` は算術演算を含まない `input` の要素の並べ替え（`gather`
    /// と数学的に同一）であるため、FMA 契約・`f64` アキュムレータ契約
    /// は非該当。CPU vs GPU の数値一致判定は REQ-2 複合判定ではなく
    /// 「上記 1〜3 の index 契約の完全再現＋`values` の bit 一致」で
    /// 行う。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::scatter`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::sort`／`argsort` は
    /// `Unsupported` のときのみホスト参照実装（`fandhe_ai_autodiff::
    /// eval::sort`）へフォールバックする（それ以外のエラーは伝播する。
    /// 判定迂回経路を作らない。`.claude/rules/security.md` A08）。
    /// 実装側でも `dim` を [`crate::ops_shape::sort_out_shape`] で
    /// 再検査し、範囲外は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn sort(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _descending: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "sort: default fail-safe (no fused sort kernel available)".into(),
        ))
    }

    /// `dim` 軸に沿って上位（または下位）`k` 個を選ぶ（`torch.topk`
    /// 相当。`sorted=True` 固定。イシュー #1733）。戻り値は
    /// [`Self::sort`] と同じ `(values, index)` の形で、`largest=true`
    /// なら降順 sort の先頭 `k`、`largest=false` なら昇順 sort の
    /// 先頭 `k` に等しい（同値・NaN の扱いは [`Self::sort`] の順序
    /// 契約 1〜4 にそのまま従う）。出力 shape は `dim` 軸のみ `k` に
    /// 置換した shape（[`crate::ops_shape::topk_out_shape`] 参照）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::sort`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::topk` は
    /// `Unsupported` のときのみホスト参照実装（`fandhe_ai_autodiff::
    /// eval::topk`）へフォールバックする。実装側でも `dim`／`k` を
    /// [`crate::ops_shape::topk_out_shape`] で再検査し、`k` が対象軸
    /// のサイズを超える場合は [`BackendError::ShapeMismatch`] を
    /// 返すこと（fail-closed）。
    fn topk(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _k: usize,
        _largest: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        Err(BackendError::Unsupported(
            "topk: default fail-safe (no fused topk kernel available)".into(),
        ))
    }

    /// クラス id 列（整数値の `index`）を one-hot 行列へ展開する
    /// （`torch.nn.functional.one_hot`／`tf.one_hot` 相当。**非微分演算**。
    /// イシュー #1755）。出力 shape は `index.shape()` へ末尾軸として
    /// `num_classes` を付加した形（[`crate::ops_shape::one_hot_out_shape`]
    /// 参照）で、`out[.., c] = 1.0 if index[..] == c else 0.0`。
    ///
    /// `index` の値は `[0, num_classes)` の範囲内であることを呼び出し元
    /// （`fandhe_ai_autodiff::var::Var::one_hot`）が forward 時点で検査
    /// 済み（本メソッドは値検査を行わない前提だが、[`Self::gather`] 等と
    /// 同様に実装側でも独立に値域を再検査し縦深防御とすることが望ましい。
    /// `.claude/rules/security.md` A08）。
    ///
    /// **非微分演算の契約**: `one_hot` は整数クラス id から離散的な
    /// 0/1 行列を作るため勾配を持たない。`fandhe_ai_autodiff::Op::OneHot`
    /// の VJP（`crates/autodiff/src/grad.rs::vjp`）は入力へ明示的にゼロ
    /// 勾配を返す（寄与なしではなく「ゼロ勾配が流れる」ことを
    /// `Gradients::get` で観測可能にするため）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gather`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::one_hot` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::one_hot`）へフォールバックする
    /// （それ以外のエラーは伝播する。判定迂回経路を作らない）。実装側
    /// でも戻り shape を [`crate::ops_shape::one_hot_out_shape`] で
    /// 再検査し、不一致は [`BackendError::ShapeMismatch`] を返すこと
    /// （fail-closed）。
    fn one_hot(
        &self,
        _index: &Tensor<i32>,
        _num_classes: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "one_hot: default fail-safe (no fused one_hot kernel available)".into(),
        ))
    }

    /// 入力を平坦化しソートしたうえで重複を除去した一意値集合を返す
    /// （`torch.unique(input, sorted=True)` の values のみ。
    /// `return_inverse`／`return_counts`／`dim` 指定は対象外。イシュー
    /// #1734・`docs/unique-facade-exposure-decision.md`）。
    ///
    /// # 契約
    ///
    /// - **意味論**: 入力を row-major で平坦化 → ソート → 隣接重複除去
    ///   → rank 1・contiguous な `Tensor<f32>`（shape `[m]`、
    ///   `0 <= m <= numel`）を返す。空入力（`numel == 0`）は shape `[0]`。
    /// - **順序キー**: IEEE 754 totalOrder（Rust `f32::total_cmp`）。
    ///   `-NaN < -inf < … < -0.0 < +0.0 < … < +inf < +NaN`。NaN 同士は
    ///   符号・payload の bit 順で一意に順序が定まる。
    /// - **重複判定述語**: `a == b`（IEEE 比較。PyTorch 互換）。
    ///   `-0.0` と `+0.0` は同一とみなされ 1 要素へ集約され、totalOrder
    ///   の先頭側である **`-0.0` が代表として残る**。NaN は
    ///   `NaN != NaN` のため **すべて保持**される（bit パターンが同一でも
    ///   集約しない）。
    /// - **出力不変条件**（呼び出し元が事後検査に使う）: (1) rank 1、
    ///   (2) `len <= numel`、(3) 隣接ペア `(a, b)` すべてについて
    ///   `a.total_cmp(&b) != Ordering::Greater` かつ `!(a == b)`
    ///   （同一 bit の NaN が隣接しうるため「厳密増加」ではなく
    ///   「非減少 ＋ 隣接 `==` なし」）。
    /// - **数値契約**: 選択演算（丸めなし）。3 バックエンドの出力は
    ///   互いに bit 完全一致（NaN payload 含む）。REQ-2 複合判定は
    ///   用いない。
    /// - 入力は strided view（非 contiguous）でもよく、各実装が
    ///   `Tensor::contiguous()`／`host_slice()` で稠密化してから処理
    ///   する契約とする。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gather`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`Var::unique`（`autodiff`）
    /// は `Unsupported` のときのみホスト参照実装（`eval::unique`）へ
    /// フォールバックする。出力は非微分（勾配なし）のため `Op` を
    /// tape に記録せず、`Var::unique` は detached な `Tensor<f32>` を
    /// 返す（出力形状が入力値に依存して動的に決まるため、静的 shape
    /// 前提の `Var`／`DeviceBuffer` 常駐チェーンには乗らない設計判断。
    /// `docs/unique-facade-exposure-decision.md` 参照）。
    fn unique(&self, _x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "unique: default fail-safe (no fused unique kernel available)".into(),
        ))
    }

    /// [`Self::unique`] の拡張版（`torch.unique(sorted=True,
    /// return_inverse, return_counts, dim)`・`torch.unique_consecutive`
    /// 相当。イシュー #2153・親 #2131「5-B 演算」）。呼び出し元
    /// （`fandhe_ai_autodiff::topk_unique_ops`）が要求する出力
    /// （`inverse`／`counts`）に関わらず常に 3 出力（[`UniqueExtOutput`]）
    /// を返す。
    ///
    /// # 契約（`docs/autodiff-topk-unique-ops-decision.md` §2.4 が正）
    ///
    /// - `dim = None` の場合: 入力を row-major で平坦化し、`(値, 元
    ///   添字)` を `f32::total_cmp` の昇順＋元添字昇順のタイブレーク
    ///   で安定ソートしたうえで、先頭から走査して隣接要素を IEEE `==`
    ///   で群化する（[`Self::unique`] と同じ順序キー・重複判定述語）。
    ///   `values` の各群代表は群の先頭（`-0.0`／`+0.0` は totalOrder
    ///   で隣接するため `-0.0` が代表になり [`Self::unique`] と
    ///   bit 一致する）で、NaN は `NaN != NaN` のためすべて個別の
    ///   群として保持される。`inverse[i]` は入力の位置 `i` が属する
    ///   群番号（shape は入力 shape と同一）、`counts` は各群のサイズ
    ///   （shape `[m]`）。
    /// - `dim = Some(d)` の場合: 軸 `d` の各スライス（他軸を
    ///   row-major で平坦化した行）を 1 単位として、上と同じ手続きを
    ///   行方向に適用する（比較キーは要素ごとの `total_cmp` 辞書式
    ///   ＋ ±0 を同一視する正規化キーの併用。`consecutive=true` の
    ///   場合はソートせず元の並び順のまま隣接群化のみ行う——群代表は
    ///   各ランの**先頭出現**、`inverse`／`counts` の shape 規則は
    ///   同一）。退化ケース（対象要素数 0・スライス長 0）は
    ///   `values`/`inverse`/`counts` すべて対応する 0 長 shape。
    /// - `consecutive = true` の場合（`dim` の有無を問わず）:
    ///   ソートを行わず、入力の元順序のまま隣接（`dim` 指定時は隣接
    ///   スライス）を IEEE `==` で群化する（`torch.unique_consecutive`
    ///   相当）。群代表は各連続ランの**先頭出現値**。
    /// - `inverse`／`counts` は [`Tensor`]`<i32>`（対象要素数が
    ///   `i32::MAX` を超える場合は呼び出し元が事前に
    ///   `AutodiffError::InvalidArgument` で拒否する契約——本メソッドは
    ///   その検査済み前提で呼ばれる）。
    /// - 入力は strided view（非 contiguous）でもよく、各実装が
    ///   `Tensor::contiguous()`／`host_slice()` で稠密化してから処理
    ///   する契約（[`Self::unique`] と同じ）。
    /// - **数値契約**: 選択演算（丸めなし）のため 3 バックエンドの
    ///   出力は bit 完全一致（REQ-2 複合判定は用いない）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::unique`] と同じ非破壊拡張・fail-safe。既定は
    /// [`BackendError::Unsupported`] を返し、`fandhe_ai_autodiff::
    /// topk_unique_ops::{unique_with_options, unique_consecutive}` は
    /// `Unsupported` のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::unique_ext`）へフォールバックする
    /// （それ以外のエラーは伝播。判定迂回経路を作らない）。CUDA／Metal
    /// は本メソッドを override しない（GPU 専用カーネルは別イシュー。
    /// `docs/autodiff-topk-unique-ops-decision.md` §7「スコープ外」）。
    fn unique_ext(
        &self,
        _x: &Tensor<f32>,
        _dim: Option<usize>,
        _consecutive: bool,
    ) -> Result<UniqueExtOutput, BackendError> {
        Err(BackendError::Unsupported(
            "unique_ext: default fail-safe (no fused unique_ext kernel available)".into(),
        ))
    }

    /// GEMM の epilogue（bias 加算・activation）を融合した
    /// `act(A @ B + bias)` を計算する（TASK-12.1f・#203）。
    ///
    /// `bias` は `[n]`（`B` の列数）の 1 次元テンソルで、`A @ B: [m, n]` の
    /// 各行へブロードキャスト加算される（`None` の場合は bias 加算を
    /// 省略する）。`act` は bias 加算後に適用する
    /// （[`Activation::None`] なら恒等関数）。
    ///
    /// # デフォルト実装（非融合合成）
    ///
    /// 本メソッドは **デフォルトメソッド**として追加している（`BackendOps`
    /// の非破壊拡張。公開 API 非破壊はガードレール条件・
    /// `.claude/rules/security.md`）。デフォルト実装は `gemm` →
    /// （`bias` があれば）`add`（行方向ブロードキャスト。
    /// `docs/public-api-design.md` §4.2 のブロードキャスト規約に従い
    /// `[n]` を `[1, n]` として `[m, n]` へ揃える）→ `act` に応じた
    /// activation メソッド呼び出しの 3 段合成である。CPU バックエンドは
    /// [`crate`] を利用する `backend-cpu::ops::CpuBackendOps` がこの
    /// デフォルトを **カーネル内融合実装でオーバーライド**し、中間
    /// `Tensor` 2 個の割当・GEMM 結果の再読み出しパスを削減する
    /// （CUTLASS 系実測で epilogue 融合が平均 1.38〜1.45 倍。動機は
    /// イシュー #203）。CUDA はイシュー #599 で
    /// `backend-cuda::ops::CudaBackendOps::gemm_bias_act` が本デフォルトを
    /// **カーネル内融合実装でオーバーライド**した（CPU と同じ「bias が
    /// `None` または `[n]` 厳密一致なら融合、それ以外は非融合合成へ
    /// フォールバック」という分岐条件。`backend-cuda::ops::
    /// gemm_bias_act_route` 参照）。Metal はイシュー #605 で
    /// `backend-metal::ops::MetalBackendOps::gemm_bias_act` が本デフォルトを
    /// **カーネル内融合実装でオーバーライド**した（CPU／CUDA と同じ「bias
    /// が `None` または `[n]` 厳密一致なら融合、それ以外は非融合合成へ
    /// フォールバック」という分岐条件。`backend-metal::ops::
    /// gemm_bias_act_route` 参照）。CPU／CUDA／Metal の 3 バックエンドが
    /// すべて融合カーネルでオーバーライド済みとなった。
    ///
    /// `bias` の shape が `[n]` の場合（CPU バックエンドでは融合カーネルの
    /// 対応範囲）はそのまま計算する。`[n]` でない場合は `add` の NumPy
    /// 互換ブロードキャスト判定へ委譲し、`out: [m, n]` へブロードキャスト
    /// **不能**な場合にのみ [`BackendError::ShapeMismatch`] を返す
    /// （`[1]`・`[1, n]`・`[m, n]` 等ブロードキャスト可能な shape は
    /// 成功する。CPU／CUDA／Metal で同一の意味論。#203 Review 指摘）。
    fn gemm_bias_act(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        bias: Option<&Tensor<f32>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        // 融合未対応の種別は GEMM より前に拒否する（恒等扱いへ黙って落とさない。A08）。
        if !matches!(act, Activation::None | Activation::Relu) {
            return Err(BackendError::Unsupported(format!(
                "gemm_bias_act: unsupported activation {act:?}"
            )));
        }
        let mut out = self.gemm(a, b)?;
        if let Some(bias) = bias {
            out = self.add(&out, bias)?;
        }
        out = match act {
            Activation::None => out,
            Activation::Relu => self.relu(&out)?,
            Activation::Sigmoid | Activation::Tanh | Activation::Gelu => {
                return Err(BackendError::Unsupported(format!(
                    "gemm_bias_act: unsupported activation {act:?}"
                )));
            }
        };
        Ok(out)
    }

    /// デバイス常駐 `w`（・`bias`）のまま `y = a @ w (+ bias)` を計算する
    /// （イシュー #1022・#1023「R3」・`docs/device-resident-update-design.md`
    /// §3.3e）。
    ///
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::linear_forward`
    /// が学習ループの forward で使う。`a`（ホスト常駐）は毎ステップ変化
    /// する活性化値、`w`（デバイス常駐）は学習対象パラメータであり、
    /// `sgd_step_device` と同じく **本メソッドが `w`／`bias` を
    /// ホストへ download しない**ことが受け入れ条件の中核（本イシューが
    /// 排除する対象は「forward のたびにパラメータをホストへ落とす」
    /// D2H であり、`a`・戻り値の D2H は含まない。`docs/device-resident-
    /// update-design.md` §1.2 の解釈）。
    ///
    /// `w`／`bias` は [`DeviceBufferView`]（イシュー #1023「パラメータ
    /// 横断の単一連結バッファ化」後、`DeviceParamStore` が全パラメータを
    /// 1 本の連結 `DeviceBuffer<f32>` として保持するため、個々の
    /// パラメータは連結バッファ内の要素オフセット範囲としてしか
    /// 表現できない。「R3: 要素オフセット付き常駐ビュー」設計。
    /// `docs/device-resident-update-design.md` 追補参照）で渡す。実装は
    /// `view.offset()..view.offset() + view.numel()` の範囲のみを
    /// `view.shape()` の重みとして扱う契約（この範囲チェック自体は
    /// [`DeviceBufferView::new`] が構築時に行うため、本メソッドの実装は
    /// 追加のオフセット境界検査を要しないが、カーネル側の手動境界検査
    /// 〈REQ-8〉は従来どおり省略しない）。
    ///
    /// `bias` は `Some` の場合 `[n]`（`w` の列数）への行方向複製のみ
    /// 対応する（[`BackendOps::gemm_bias_act`] の融合カーネルと同じ厳密
    /// 一致契約。ブロードキャスト全般は非対応）。`k`（`a` の列数 = `w`
    /// の行数）が 0 の呼び出しは `sgd_step_device` と同様に呼び出し元
    /// （`fandhe_ai_autodiff::nn::linear::Linear::new` が `in_features == 0`
    /// を構築時に拒否する）の契約により実運用では到達しない。
    ///
    /// # デフォルト実装
    ///
    /// 本メソッドは `sgd_step_device`／`gemm_bias_act` と同じ非破壊拡張
    /// （デフォルトメソッド追加。公開 API 非破壊はガードレール条件・
    /// `.claude/rules/security.md`）であり、既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする（デバイス
    /// 常駐オペランドを扱えないバックエンドが誤って黙示のホスト
    /// フォールバック〈`w` を download してから `gemm_bias_act` へ委譲する
    /// 等〉を行い、D2H 排除という受け入れ条件を静かに破ることを防ぐため。
    /// `download` してよいなら本メソッドを呼ぶ意味がない）。CPU／CUDA／
    /// Metal の各実装はこのデフォルトをカーネル呼び出しでオーバーライド
    /// する（`backend-cpu::ops::CpuBackendOps`・`backend-cuda::ops::
    /// CudaBackendOps`・`backend-metal::ops::MetalBackendOps` 参照）。
    fn gemm_resident_rhs(
        &self,
        _a: &Tensor<f32>,
        _w: DeviceBufferView<'_>,
        _bias: Option<DeviceBufferView<'_>>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_resident_rhs: default fail-safe (no resident-operand GEMM kernel available)"
                .into(),
        ))
    }

    /// [`Self::gemm_resident_rhs`] の activation 融合版（イシュー #1044・
    /// `docs/kernel-fusion.md` §2.2）。学習 forward の `Linear` 層に続く
    /// `ReLU` 層をこの epilogue へ折り込み、層 1 個あたりのカーネル
    /// 起動数を 2（gemm+bias／relu）から 1（gemm+bias+act）へ減らす。
    /// 呼び出し元は `fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore::linear_forward_with_activation`（次層が
    /// `ReLU` の場合のみ `Activation::Relu` を渡し、それ以外は
    /// `Activation::None` を渡す。bias のみの融合は既存
    /// `gemm_resident_rhs` と同じ）。
    ///
    /// `bias` は `Some` の場合 `[n]`（`w` の列数）への行方向複製のみ
    /// 対応する（[`Self::gemm_resident_rhs`] と同じ厳密一致契約）。
    ///
    /// # デフォルト実装（非破壊拡張）
    ///
    /// `gemm_bias_act`（`gemm` → `add` → `act` の 3 段合成）と同型の
    /// フェイルセーフ合成: [`Self::gemm_resident_rhs`]（bias 融合のみ・
    /// `act` なし）を呼んだ後、`act == Relu` なら結果へ
    /// `self.relu`（ホスト常駐 `Tensor` に対する elementwise。実体化済み
    /// のためこの合成は追加のデバイス常駐制約を破らない）を適用する。
    /// `gemm_resident_rhs` 自体が `Unsupported` を返すバックエンド
    /// （本メソッドをオーバーライドしていないバックエンド）では、この
    /// デフォルトも同じ `Unsupported` を透過的に伝播する。CPU
    /// バックエンド（`backend-cpu::ops::CpuBackendOps`）はこのデフォルトを
    /// カーネル内融合実装（`gemm_blis_bias_act_parallel` へ `act` を
    /// 直接渡す）でオーバーライドする。CUDA は #3202 で epilogue 融合
    /// （`launch_tiled_bias_act_f32_resident` へ `act_relu` を渡す 1 起動）の
    /// override 済み。Metal は #2113 の encode-only（opt-in）、ROCm は
    /// このデフォルト合成を継承する。
    fn gemm_resident_rhs_act(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        if !matches!(act, Activation::None | Activation::Relu) {
            return Err(BackendError::Unsupported(format!(
                "gemm_resident_rhs_act: unsupported activation {act:?}"
            )));
        }
        let out = self.gemm_resident_rhs(a, w, bias)?;
        match act {
            Activation::None => Ok(out),
            Activation::Relu => self.relu(&out),
            Activation::Sigmoid | Activation::Tanh | Activation::Gelu => {
                Err(BackendError::Unsupported(format!(
                    "gemm_resident_rhs_act: unsupported activation {act:?}"
                )))
            }
        }
    }

    /// デバイス常駐 `w` のまま `c = w @ b` を計算する（イシュー #1022・
    /// #1023「R3」）。
    ///
    /// `DeviceParamStore` の resident backward（`Op::LinearResident` の
    /// VJP。`fandhe_ai_autodiff::grad`）が `d_input^T = w @ g^T` を計算する
    /// ために使う（`w: [k, n]`・`b: [n, m]` → `c: [k, m]`。呼び出し元が
    /// `c` を転置して `d_input: [m, k]` を得る）。[`Self::gemm_resident_rhs`]
    /// と対になる「常駐オペランドが左辺」の形（`w` が左、`b` がホスト
    /// 常駐の右辺）。`w` が [`DeviceBufferView`] を取る理由は
    /// [`Self::gemm_resident_rhs`] と同じ。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gemm_resident_rhs`] と同じ理由・同じ fail-safe 方針
    /// （[`BackendError::Unsupported`]）のデフォルトメソッド。
    fn gemm_resident_lhs(
        &self,
        _w: DeviceBufferView<'_>,
        _b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_resident_lhs: default fail-safe (no resident-operand GEMM kernel available)"
                .into(),
        ))
    }

    /// `a`（デバイス常駐）・`w`（デバイス常駐）・`bias`（デバイス常駐・
    /// 任意）から `y = act(a @ w + bias)` を、入力・出力いずれもホストへ
    /// 実体化せずに計算する（イシュー #1028・`docs/inference-forward-
    /// fixed-cost-design.md` §3.2）。
    ///
    /// [`Self::gemm_resident_rhs`] は `a`・戻り値がホスト常駐 `Tensor<f32>`
    /// であり、多層 MLP の推論チェーンでは層ごとに D2H（戻り値）→ H2D
    /// （次層の `a`）が発生する（`docs/backend-cuda-async-execution-
    /// design.md` §2.3 が指摘する「ホスト `Tensor` を返す `BackendOps` API
    /// は戻り値の D2H が構造的な同期点」の具体例）。本メソッドは `a`・
    /// 戻り値をいずれも [`DeviceBuffer`] のまま扱うことで、推論チェーンの
    /// 同期点を最終出力の 1 回（呼び出し元が明示的に `download` する
    /// 箇所）へ集約できるようにする。
    ///
    /// `act` は bias 加算後の elementwise 適用（[`Activation::Relu`] は
    /// `max(0, x)` で数値的に恒等な後段適用。[`Self::gemm_bias_act`] と
    /// 同じ契約）。`bias` は `Some` の場合 `[n]`（`w` の列数）への行方向
    /// 複製のみ対応する（[`Self::gemm_resident_rhs`] と同じ厳密一致契約。
    /// ブロードキャスト全般は非対応）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gemm_resident_rhs`]・[`Self::gemm_resident_lhs`] と同じ
    /// 非破壊拡張（デフォルトメソッド追加）であり、既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする（デバイス
    /// 常駐の入出力を扱えないバックエンドが誤って黙示のホスト
    /// フォールバック〈`a` を download して `gemm_bias_act` へ委譲し
    /// 結果を再 upload する等〉を行い、「入出力とも D2H/H2D しない」
    /// という受け入れ条件を静かに破ることを防ぐため。呼び出し元
    /// （`fandhe_ai_autodiff::optim::device_store` の推論ヘルパー）は
    /// `Unsupported` を検出した場合、層構成全体を [`Self::gemm_bias_act`]
    /// ベースの per-op 経路へフォールバックする契約とする）。CPU 実装
    /// （`backend-cpu::ops::CpuBackendOps`）はこのデフォルトをカーネル
    /// 呼び出しでオーバーライドする。CUDA（`backend-cuda::ops::
    /// CudaBackendOps`）・Metal（`backend-metal::ops::MetalBackendOps`）
    /// は #1216 で実装済み（融合カーネル `launch_tiled_bias_act_f32_
    /// resident`／`encode_strided_bias_act_prepared`〈`dispatch_
    /// strided_bias_act_prepared` の encode-only 版。`ctx.synchronize()`
    /// を呼ばずコマンドバッファへ積むのみで待たない〉を再利用し、
    /// `a`／戻り値もデバイス常駐のまま扱う。実機実測は `docs/perf/
    /// linear-forward-device-gpu.md`）。
    fn linear_forward_device(
        &self,
        _a: &DeviceBuffer<f32>,
        _w: DeviceBufferView<'_>,
        _bias: Option<DeviceBufferView<'_>>,
        _act: Activation,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linear_forward_device: default fail-safe (no device-resident chained forward \
             kernel available)"
                .into(),
        ))
    }

    /// [`Self::linear_forward_device`] と同型だが、Metal のコマンドバッファ
    /// 共有（イシュー #1017）向けに共有失敗トークン [`DispatchFailureCell`]
    /// を追加引数として受け取る非破壊拡張（`sgd_step_device_tracked`／
    /// `gemm_fp32_strict_into_tracked` と同じ「デフォルトメソッド追加」
    /// パターン）。
    ///
    /// # デフォルト実装
    /// 既定は `token` を無視して [`Self::linear_forward_device`] へそのまま
    /// 委譲する。CPU は同期実行のため実行時エラーが即座に返り遅延失敗
    /// トークンを必要としない。CUDA はストリーム順序契約
    /// （`docs/backend-cuda-async-execution-design.md`）に従い本 `token`
    /// を使わずオーバーライドもしない（`sgd_step_device_tracked` と同じ
    /// 判断。設計文書 `docs/inference-chain-single-sync-design.md` 決定 5）。
    /// Metal のオーバーライド（`backend-metal::ops::MetalBackendOps`）は
    /// イシュー #1688 codex-review 指摘対応で追加済み: `token` を
    /// `gemm::MetalGemm::encode_strided_bias_act_prepared_with_c_offset`
    /// へ渡し、`encode` と同一ロック区間でバッチへ登録させる（`gemm_
    /// fp32_strict_into_tracked` と同型）。
    fn linear_forward_device_tracked(
        &self,
        a: &DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.linear_forward_device(a, w, bias, act)
    }

    /// [`Self::linear_forward_device_tracked`] と同じ計算を、**呼び出し元が持つ既存の出力バッファ
    /// `out` へ書き込む**版（イシュー #3205。推論チェーンの層ごとの出力確保・memset・解放を
    /// 呼び出しを跨いで再利用して削る内部 trait の非破壊拡張。公開 API ではない）。
    ///
    /// # 契約
    /// - `out` は shape `[m, n]`・同一デバイス・現行世代でなければならない（不一致は型付きエラー）。
    ///   `out` の既存内容は読まれず、論理形の全要素が上書きされる（前回の値が残らない）。
    /// - `a` と `out` は別バッファ（Rust の借用規則が `&`／`&mut` の同時保持を禁じる）。
    /// - 同期点は [`Self::linear_forward_device`] と同じく呼び出し元の `download` に集約する。
    ///
    /// # デフォルト実装
    /// 既定は [`BackendError::Unsupported`]。呼び出し元（`autodiff::DeviceParamStore::
    /// predict_device_chain`）はこれを「その層は確保経路を使う」の合図として扱い、
    /// [`Self::linear_forward_device_tracked`] へ進む（呼び出し元の全体フォールバックには
    /// 伝播させない）。CUDA のみがオーバーライドする。
    fn linear_forward_device_into_tracked(
        &self,
        _a: &DeviceBuffer<f32>,
        _w: DeviceBufferView<'_>,
        _bias: Option<DeviceBufferView<'_>>,
        _act: Activation,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "linear_forward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーン向けの Conv2d forward（イシュー #4380。決定記録
    /// `docs/compat-gpu-fit-entry-decision.md` §17）。`input [N, Cin, H, W]`・
    /// `weight [Cout, Cin/groups, kH, kW]`・`bias [Cout]`（任意）から
    /// `act(conv2d(input, weight) + bias)`（出力 `[N, Cout, Hout, Wout]`）を、ホストへ
    /// 実体化せずデバイスバッファのまま返す。`autodiff::DeviceParamStore` の常駐チェーン
    /// forward（`ResidentChainLayer::Conv2d`）から呼ばれる。
    ///
    /// # 契約
    /// - 数値は同じバックエンドの Tape 経路 `conv2d_with_fallback` の合成（im2col →
    ///   `gemm_batched`〈`w_mat [G, Cout_g, K_g]` × `col [N, G, K_g, P]`〉→ `[1, Cout, 1, 1]` へ
    ///   reshape した bias の f32 加算 1 回 →（`Relu` のとき）`relu`）と bit 一致することを目標とする。
    /// - `act` は [`Activation::None`]・[`Activation::Relu`] のみ。それ以外は計算・書き込みの前に
    ///   [`BackendError::Unsupported`] を返す。
    /// - 実装は `input`・`weight`・`bias`・`params` の形状を `im2col_out_shape`・`conv2d_out_shape`
    ///   で検査し直し、不一致は型付きエラーで返す（fail-closed。REQ-8）。`weight` の kH・kW は
    ///   `params.kernel_size()` と一致しなければならない。
    /// - col（im2col の結果）は返さない。backward（#4381）は dW 用の col を自前で作り直す。
    ///
    /// # デフォルト実装
    /// [`BackendError::Unsupported`]（黙示のホストフォールバックを作らない fail-safe。
    /// CPU・CUDA（イシュー #4502）・Metal〈#4513。実機 bit 比較は未検証〉がオーバーライドする。ROCm は未実装で、
    /// 呼び出し元は書き込み前に `Unsupported` で止まる）。CUDA は bias あり・なしとも常に FP32 strict の経路で計算し、
    /// ストリームへ積むだけで同期しない（同期点は呼び出し元）。
    fn conv2d_forward_device_tracked(
        &self,
        _input: &DeviceBuffer<f32>,
        _weight: DeviceBufferView<'_>,
        _bias: Option<DeviceBufferView<'_>>,
        _params: &Conv2dParams,
        _act: Activation,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "conv2d_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーンの Conv2d backward のうち、重み勾配 dW と bias 勾配 db を勾配連結バッファ `grad` の
    /// 指定 offset へ**上書き**する部品（イシュー #4381。決定記録 `docs/compat-gpu-fit-entry-decision.md`
    /// §9・§17）。`autodiff` の学習チェーン（`train_chain/conv_train.rs`）から呼ばれる。
    ///
    /// # 契約
    /// - `input`: 層の入力 `[N, Cin, H, W]`（行優先）。`g`: 層の**前活性値**についての勾配
    ///   `[N, Cout, Hout, Wout]`（行優先。活性化 backward 済み）。weight の shape
    ///   `[Cout, Cin/groups, kH, kW]` は `g`・`input`・`params` から導き、`conv2d_out_shape` が
    ///   `g` の shape と一致することを検査する。
    /// - `offsets = (dw_offset, db_offset)`。dW を `grad[dw_offset..+numel(W)]`、`db_offset` が `Some` なら
    ///   db を `grad[db_offset..+Cout]` へ書く（加算ではなく上書き）。範囲の overflow・範囲外・重なり、
    ///   shape・groups の整合、デバイスとハンドル型はすべて書き込みより前に検査し、`Err` のとき `grad` は
    ///   変えない。
    /// - 数値は同じバックエンドの Tape（`Op::Conv2d` の VJP）と bit 一致することを目標とする
    ///   （縮約は `.claude/rules/coding-rust.md` の `f64` アキュムレータ契約: 要素を直接 `f64` へ昇格して
    ///   index 順に加算し最後に 1 回だけ `f32` へ丸める）。
    ///
    /// # デフォルト実装
    /// 既定は [`BackendError::Unsupported`]（黙ってホストへ落とさない。A08。CPU と CUDA〈#4503〉・Metal〈#4514〉が
    /// オーバーライドする。CUDA・Metal の実機 bit 比較は未検証〈CUDA は #4509〉。ROCm は未実装）。
    fn conv2d_backward_weight_device_tracked(
        &self,
        _input: DeviceBufferView<'_>,
        _g: DeviceBufferView<'_>,
        _params: &Conv2dParams,
        _grad: &mut DeviceBuffer<f32>,
        _offsets: (usize, Option<usize>),
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "conv2d_backward_weight_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーンの Conv2d backward のうち、入力勾配 dX（`input_shape`・行優先）を新しく確保して返す部品
    /// （イシュー #4381）。第 1 層では呼ばれない。`weight`: `[Cout, Cin/groups, kH, kW]`、`g`: 前活性値に
    /// ついての勾配 `[N, Cout, Hout, Wout]`（行優先）。`im2col_out_shape`・`conv2d_out_shape` を書き込み前に
    /// 検査する。契約・既定動作・bit 一致の目標は
    /// [`Self::conv2d_backward_weight_device_tracked`] と同じ（既定は [`BackendError::Unsupported`]）。
    fn conv2d_backward_input_device_tracked(
        &self,
        _weight: DeviceBufferView<'_>,
        _g: DeviceBufferView<'_>,
        _input_shape: &[usize],
        _params: &Conv2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "conv2d_backward_input_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーン向けの MaxPool2d forward（イシュー #4384。決定記録
    /// `docs/compat-gpu-fit-entry-decision.md` §17）。`input [N, C, H, W]` から値
    /// `[N, C, Hout, Wout]` だけを、ホストへ実体化せずデバイスバッファのまま返す。
    /// `autodiff` の学習チェーン（`train_chain/conv_train.rs`）から呼ばれる。
    ///
    /// # 契約
    /// - 勝者の索引は返さない。backward（[`Self::max_pool2d_backward_device_tracked`]）が
    ///   `input` から再計算する（Conv2d の col と同じ扱い。索引バッファを別途持たない）。
    ///   **この形は GPU 部品（U3・M3）の実装も拘束する**（索引を保存したい場合は別部品として後から足す）。
    /// - 数値は同じバックエンドの Tape 経路（`Var::max_pool2d`。`ops.max_pool2d`）と bit 一致
    ///   することを目標とする（タイは先勝ち・NaN は最初の NaN）。
    /// - 実装は `input`・`params` を [`crate::ops_shape::pool2d_out_shape`] で検査し直し、
    ///   `H·W <= i32::MAX` も検査して、不一致は書き込み前に型付きエラーで返す（fail-closed。REQ-8）。
    ///
    /// # デフォルト実装
    /// [`BackendError::Unsupported`]（黙示のホストフォールバックを作らない fail-safe。
    /// CPU・CUDA（#4504。ストリームへ積むだけで同期せず、索引は backend 内の scratch で再計算する）・Metal（#4515。コマンドバッファへ積むだけで同期せず、索引は捨て値の scratch へ向ける）がオーバーライドする。ROCm は未実装）。
    fn max_pool2d_forward_device_tracked(
        &self,
        _input: &DeviceBuffer<f32>,
        _params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "max_pool2d_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーンの MaxPool2d backward（イシュー #4384）。層の入力 `input [N, C, H, W]` と
    /// 出力についての勾配 `g [N, C, Hout, Wout]` から、入力勾配 dX `[N, C, H, W]` を新しく確保して返す。
    /// 勝者の索引は `input` から再計算する（[`Self::max_pool2d_forward_device_tracked`] と同じ選択規則）。
    ///
    /// # 契約
    /// - 数値は Tape の `Op::MaxPool2d` VJP（`[N·C, H·W]` へ reshape した上での `scatter` Add。
    ///   窓が重なるときは f64 で index 順に加算し最後に 1 回 `f32` へ丸める）と bit 一致することを目標とする。
    /// - `g` の shape が `pool2d_out_shape(input, params)` と一致することを書き込み前に検査する。
    /// - 既定は [`BackendError::Unsupported`]（CPU・CUDA（#4504）・Metal（#4515。勝者を再計算して soft-f64 で index 順に加算する gather 型の専用カーネル）がオーバーライドする。ROCm は未実装）。
    fn max_pool2d_backward_device_tracked(
        &self,
        _input: DeviceBufferView<'_>,
        _g: DeviceBufferView<'_>,
        _params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "max_pool2d_backward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーンの MaxPool2d backward が使う形状データを、学習 step の外（最初の起動より前）で
    /// 用意する（イシュー #4504。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §8・§17.3）。
    /// `autodiff` の常駐チェーンが、層ごとの入力 shape（`[N, C, H, W]`）と `params` で、step の encode
    /// より前に呼ぶ。同じ shape を何度呼んでも 2 回目以降は何もしない（冪等）。
    ///
    /// # 契約
    /// - これを呼ばずに [`Self::max_pool2d_backward_device_tracked`] を呼んだとき、形状データを
    ///   必要とするバックエンド（CUDA）は step 中に転送せず、型付きエラーで拒否してよい。
    /// - 不正な shape・params は書き込み前に型付きエラーで返す（fail-closed。REQ-8）。
    ///
    /// # デフォルト実装
    /// 何もしない（`Ok(())`。形状データを持たないバックエンドは準備が要らない。CUDA がオーバーライドする）。
    fn prepare_max_pool2d_device(
        &self,
        _input_shape: &[usize],
        _params: &Pool2dParams,
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// 常駐チェーンの MultiheadAttention forward が使う定数データを、学習・評価 step の外（最初の起動より
    /// 前）で用意する（イシュー #4507。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §20）。
    /// `autodiff` の常駐チェーンが、層ごとの入力 shape（`[B, L, E]`）と head 数で、step の encode より前に
    /// 呼ぶ。同じ値を何度呼んでも 2 回目以降は何もしない（冪等）。
    ///
    /// # 契約
    /// - これを呼ばずに [`Self::multihead_attention_forward_device_tracked`] を呼んだとき、定数データを
    ///   必要とするバックエンド（CUDA の `1/sqrt(Dh)` スケール）は step 中に転送せず、型付きエラーで拒否してよい。
    /// - 不正な shape・head 数は書き込み前に型付きエラーで返す（fail-closed。REQ-8）。
    ///
    /// # デフォルト実装
    /// 何もしない（`Ok(())`。定数データを持たないバックエンドは準備が要らない。CUDA がオーバーライドする）。
    fn prepare_multihead_attention_device(
        &self,
        _input_shape: &[usize],
        _num_heads: usize,
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// 常駐チェーン向けの MultiheadAttention forward（イシュー #4389。決定記録
    /// `docs/compat-gpu-fit-entry-decision.md` §17）。`input [B, L, E]` を q = k = v とする
    /// self-attention（`batch_first = true`・マスクなし・非 causal・kdim = vdim = E）を、
    /// ホストへ実体化せずデバイスバッファのまま `[B, L, E]` で返す。`autodiff` の常駐チェーン
    /// forward（`ResidentChainLayer::MultiheadAttention`）から呼ばれる。
    ///
    /// # 契約
    /// - 数値は同じバックエンドの Tape 経路（`MultiheadAttentionVars::forward`）の合成と
    ///   bit 一致することを目標とする。順序は ①q・k・v を `[B*L, E]` へ reshape して
    ///   `gemm` → bias の f32 加算 ②`[B, H, L, Dh]` へ head 分割 ③q へスカラー
    ///   `1/sqrt(Dh)` を乗算 ④`k^T` との `gemm_batched` ⑤最終軸 `softmax` ⑥`v` との
    ///   `gemm_batched` ⑦head 結合 ⑧out 射影。
    /// - 実装は形状（rank 3・`[E, E]`・`[E]`・bias の all-or-none・`E % H == 0`・要素数の
    ///   overflow）を検査し直し、不一致は型付きエラーで返す（fail-closed。REQ-8）。
    /// - 中間値（射影後の head・softmax の重み）は返さない。backward（#4390）は再計算するか
    ///   中間値を返す版を足す。
    ///
    /// # デフォルト実装
    /// [`BackendError::Unsupported`]（黙示のホストフォールバックを作らない fail-safe。CPU と CUDA
    /// （#4507）・Metal（#4518）がオーバーライドする。ROCm は未実装）。
    fn multihead_attention_forward_device_tracked(
        &self,
        _input: &DeviceBuffer<f32>,
        _params: &MhaForwardDeviceParams<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "multihead_attention_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐チェーンの MultiheadAttention backward（イシュー #4390。決定記録
    /// `docs/compat-gpu-fit-entry-decision.md` §9・§17）。[`Self::multihead_attention_forward_device_tracked`]
    /// と同じ self-attention（`batch_first = true`・マスクなし・非 causal・kdim = vdim = E）の逆伝播で、
    /// 入力 `input [B, L, E]` と上流勾配 `upstream [B, L, E]`（行優先）から、q・k・v・out の weight／bias の
    /// 勾配を `grads[offset..]` へ**上書き**し、入力への勾配 `dx [B, L, E]`（行優先）を返す。
    ///
    /// # 契約
    /// - 数値は同じバックエンドの Tape 経路（`MultiheadAttentionVars::forward` の逆伝播）と bit 一致する
    ///   ことを目標とする（NaN はクラス一致）。中間値（射影後の head・softmax の重み）は返されないので、
    ///   実装は forward と同じ関数・同じ順で再計算する。`dx` は q・k・v の 3 射影の寄与を
    ///   `((dv + dk) + dq)` の順で加えた値（Tape が x の 3 本の reshape ノードから累積する順）。
    /// - 検査（形状・head 数・bias の all-or-none・offset の範囲と重なり・要素数の積）はすべて最初の
    ///   書き込みより前に行い、`Err` のとき `grads` も出力も 1 要素も変えない（all-or-nothing）。
    ///
    /// # デフォルト実装
    /// [`BackendError::Unsupported`]（黙示のホストフォールバックを作らない fail-safe。CPU・Metal（#4519）・CUDA（#4579）が
    /// オーバーライドする。ROCm は未実装）。
    fn multihead_attention_backward_device_tracked(
        &self,
        _input: &DeviceBuffer<f32>,
        _upstream: &DeviceBuffer<f32>,
        _params: &MhaForwardDeviceParams<'_>,
        _grads: &mut DeviceBuffer<f32>,
        _offsets: &MhaBackwardGradOffsets,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "multihead_attention_backward_device_tracked: not supported by this backend"
                .to_string(),
        ))
    }

    /// [`Self::mse_loss_device_tracked`] と同じ計算を、**呼び出し元が持つ既存のスカラー出力
    /// `out`（shape `[]`・numel 1）へ書き込む**版（イシュー #3252。学習チェーンの loss
    /// 確保を step 間で再利用して区間内の確保を 0 にする内部 trait の非破壊拡張。公開 API ではない。
    /// 設計 `docs/train-step-resident-parts-design.md` §3）。
    ///
    /// # 契約
    /// - `out` は同一デバイス・現行世代・numel 1 でなければならない（不一致は型付きエラー。
    ///   driver 呼び出しより前に検出する）。既存内容は読まれず全要素が上書きされる。
    /// - `numel == 0`（pred が空）は確保経路へ任せるため `Unsupported`。
    /// - `_tracked` 版だけを置き、トークンなしの encode-only 入口は作らない（#3217 記録 §5）。
    ///
    /// # デフォルト実装
    /// 既定は [`BackendError::Unsupported`]（ホストへ黙示フォールバックしない。A08）。呼び出し元
    /// （`autodiff::DeviceParamStore::train_step_device_chain`）はこれを「その部品は確保版の
    /// `_tracked` を使う」合図として消費し、チェーン全体の `Unsupported` には伝播させない。
    fn mse_loss_device_into_tracked(
        &self,
        _pred: &DeviceBuffer<f32>,
        _target: &DeviceBuffer<f32>,
        _reduction: MseReduction,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::mse_loss_backward_device_tracked`] と同じ計算を、既存の出力 `out`（pred と同じ
    /// shape）へ書き込む版（イシュー #3252）。契約・既定動作は
    /// [`Self::mse_loss_device_into_tracked`] と同じ（`numel == 0` は `Unsupported`）。
    fn mse_loss_backward_device_into_tracked(
        &self,
        _pred: &DeviceBuffer<f32>,
        _target: &DeviceBuffer<f32>,
        _scale: f32,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss_backward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::relu_backward_mask_device_tracked`] と同じ選択を、既存の出力 `out`（論理形・
    /// 行優先）へ書き込む版（イシュー #3252）。契約・既定動作は
    /// [`Self::mse_loss_device_into_tracked`] と同じ（空形状は `Unsupported`）。
    fn relu_backward_mask_device_into_tracked(
        &self,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _mask_src: DeviceBufferView<'_>,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "relu_backward_mask_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::gemm_resident_lhs_device_tracked`] と同じ `w @ op(b)` を、既存の出力 `out`
    /// （shape `[k, m]`。既存版の出力形と同じ）へ書き込む版（イシュー #3252）。契約・既定動作は
    /// [`Self::mse_loss_device_into_tracked`] と同じ（退化形状は `Unsupported`）。
    fn gemm_resident_lhs_device_into_tracked(
        &self,
        _w: DeviceBufferView<'_>,
        _b: DeviceBufferView<'_>,
        _b_layout: DeviceMatrixLayout,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "gemm_resident_lhs_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// ReLU の backward マスクをデバイス常駐のまま適用する（イシュー #3218・
    /// 設計 `docs/train-step-resident-parts-design.md` §3 行 3・§4・§5。
    /// 学習 1 step の同期回数を 1 回へ減らす #3248・#3251 の部品）。
    ///
    /// # 意味論（最重要。乗算ではなく**選択**）
    /// 論理形の各要素について
    /// `out[i] = (mask_src[i] > 0.0) ? g[i] : +0.0` を返す。
    /// - `mask_src[i]` が NaN のときは比較が偽となり `+0.0` を返す。
    /// - `g[i]` の NaN／inf／−0.0 は mask が真ならビットのまま保存する。
    /// - `g * (m > 0)` の乗算形は禁止（NaN×0・負値×0 で bit がずれる）。
    ///   CPU 参照は `autodiff::grad::elementwise_mul_mask(.., |v| v > 0.0)`。
    ///
    /// # レイアウト契約
    /// - `g.shape()` は**格納形**で rank 2（`[r, c]`）を必須とする（不一致は
    ///   `ShapeError::RankMismatch`）。論理形は `RowMajor` なら `[r, c]`、
    ///   `Transposed` なら `[c, r]`（格納 `[r, c]` を転置して読む）。
    /// - `mask_src.shape()` は論理形と完全一致し、行優先の連続とみなす
    ///   （不一致は `ShapeError::ShapeMismatch`）。
    /// - 戻り値の shape は論理形・行優先。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`] を返す fail-safe（ホストへの黙示
    /// フォールバックは同期回数の受け入れ条件を静かに破るため禁止）。
    /// Metal（`backend-metal::ops::MetalBackendOps`）と CUDA
    /// （`backend-cuda::ops::CudaBackendOps`。#3221）が実装し、CPU は #3253 で
    /// 実装済み（`backend-cpu::ops`）。ROCm は既定を継承する。
    ///
    /// # 同期契約
    /// 本メソッド（非 tracked）は復帰時点で GPU 実行の完了・成否を返す。
    /// 待たない encode-only 版は [`Self::relu_backward_mask_device_tracked`]
    /// のみとする（トークンなしの encode-only 入口は作らない。設計 §5）。
    /// CUDA は例外で、ストリーム順序契約に従い非 tracked・tracked とも同期せず
    /// 起動だけを積む（起動エラーは次の同期点で poison／世代検査から観測される。
    /// `linear_forward_device` と同じ。`docs/backend-cuda-async-execution-design.md`）。
    fn relu_backward_mask_device(
        &self,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _mask_src: DeviceBufferView<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "relu_backward_mask_device: default fail-safe (no device-resident ReLU mask \
             select kernel available)"
                .into(),
        ))
    }

    /// [`Self::relu_backward_mask_device`] と同型だが、Metal のコマンド
    /// バッファ共有向けに共有失敗トークン [`DispatchFailureCell`] を受け取る
    /// 非破壊拡張（`linear_forward_device_tracked` と同じパターン）。
    ///
    /// 既定は `token` を無視して [`Self::relu_backward_mask_device`] へ委譲する。
    /// Metal のオーバーライドは待たずに encode のみ行い、`token` を `encode`
    /// と同一ロック区間でバッチへ登録する。CUDA は `token` を使わず非 tracked 版と
    /// 機能的に同一の明示 override を置く（設計 §5）。
    fn relu_backward_mask_device_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.relu_backward_mask_device(g, g_layout, mask_src)
    }

    /// 常駐学習チェーンの層の活性化 forward（`out = act(src)`。イシュー #4371・#4373〈末尾の層も同じ部品〉・
    /// 設計 `docs/train-step-resident-parts-design.md` §3）。`autodiff::DeviceParamStore::
    /// train_step_device_chain` が Sigmoid／Tanh／Gelu 層（中間層・末尾とも）の `linear_forward_device*(.., None)` の後に呼ぶ。
    ///
    /// # 契約
    /// - 対応種別は [`Activation::Sigmoid`]・[`Activation::Tanh`]・[`Activation::Gelu`]（イシュー #4372）のみ。`None`・`Relu`・未知の
    ///   variant は `Unsupported`（ホストや恒等写像へ黙って落とさない。A08）。
    ///   フックが受け付ける種別と、チェーンが各層位置で許す種別は別: チェーンは中間層・末尾とも
    ///   Relu・Sigmoid・Tanh・Gelu を許し（末尾はさらに `None`）、このフックには Sigmoid・Tanh・Gelu の層だけを渡す
    ///   （Relu は Linear の活性化融合と ReLU マスク部品で処理しフックを呼ばない）。末尾の Gelu も中間層と同じく呼ぶ。
    /// - `src` は forward の前活性値 `pre`（行優先の連続とみなす）。戻り値は同 shape の新規バッファ。
    /// - Sigmoid は符号分岐形（`eval::sigmoid_scalar` と同式）、Tanh は `tanh`、Gelu は誤差関数版
    ///   （`ScalarUnaryOp::Gelu` と同式）。
    /// - **forward を実装するバックエンドは同じ種別の [`Self::activation_backward_device_tracked`]
    ///   も実装すること**（中間層の backward の `Unsupported` は最初の dW 書き込み後に出て store を poison する。
    ///   末尾の層の backward は最初の dW より前に走るため、書き込み前の `Unsupported` として返る）。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]。トークンなしの encode-only 入口は作らない（設計 §5）。
    /// `token` は失敗の共有セル（`relu_backward_mask_device_tracked` と同じ扱い）。
    /// Metal はこの確保版と [`Self::activation_backward_device_tracked`] をオーバーライドする（イシュー #4522）。
    /// `_into_tracked` の 2 本は既定のままで、チェーンは確保版へ落ちる。
    fn activation_forward_device_tracked(
        &self,
        _act: Activation,
        _src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "activation_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::activation_forward_device_tracked`] と同じ計算を既存の出力 `out`（`src` と同 shape）
    /// へ書き込む版（`out` の既存内容は読まず全要素を上書きする。`_into_tracked` 系と同契約）。
    /// 既定は `Unsupported`（呼び出し元は「確保版の `_tracked` を使う」合図として消費する）。
    fn activation_forward_device_into_tracked(
        &self,
        _act: Activation,
        _src: DeviceBufferView<'_>,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "activation_forward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの層の活性化 backward（イシュー #4371。末尾の層は #4373 で `g` を dPred〈`RowMajor`〉にして同じ部品を呼ぶ）。
    /// `out[i] = g[i] * factor(src[i])`。`src` は**種別ごとに異なる**: Sigmoid・Tanh は
    /// **forward の出力値** `v`（Sigmoid: `factor = v * (1 - v)`、Tanh: `factor = 1 - v * v`）、
    /// Gelu（イシュー #4372）は **forward の前活性値** `x`（`factor = gelu_erf_grad(x)`）。
    /// `factor` を f32 で確定してから 1 回だけ `g * factor` を掛ける（FMA 縮約しない。
    /// CPU 参照は `autodiff::grad` の `eval::mul(upstream, factor)`）。
    ///
    /// レイアウト・形状契約は [`Self::relu_backward_mask_device_tracked`] と同じ
    /// （`g` は格納形 rank 2 で `g_layout` に従い読み、`src` は論理形と一致する行優先・
    /// 戻り値は論理形・行優先）。対応種別は Sigmoid・Tanh・Gelu のみ（他は `Unsupported`）。
    /// 既定は `Unsupported`。
    fn activation_backward_device_tracked(
        &self,
        _act: Activation,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "activation_backward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::activation_backward_device_tracked`] を既存の出力 `out`（論理形・行優先）へ
    /// 書き込む版。契約・既定動作は [`Self::activation_forward_device_into_tracked`] と同じ。
    fn activation_backward_device_into_tracked(
        &self,
        _act: Activation,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _src: DeviceBufferView<'_>,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "activation_backward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの系列平均 forward（イシュー #4499。`ResidentChainNode::Mean { dim: 1, keepdim: false }`。
    /// `autodiff` の MHA 系列チェーン〈`mha_train`〉が Mean ノードで呼ぶ）。
    ///
    /// # 契約
    /// - `x` は行優先 rank 3 の論理形 `[B, L, D]`。戻り値は新規の行優先 `[B, D]`。
    /// - 計算は Tape の `Var::mean_dims(&[1], false)` と同じ順序で、**bit 一致**する（NaN はクラス一致）:
    ///   L 方向の和（`f64` アキュムレータで逐次加算し最後に 1 回 `f32` へ丸める。ホストの `sum(x, Some(1))`
    ///   と同じ核）を求めてから、`f32` の結果を `/ L as f32` で 1 回だけ割る（逆数の乗算にも `f64` 除算にも
    ///   しない）。
    /// - 検査（rank・デバイス・ハンドル型・要素数の `checked_mul`・`B`／`L`／`D` が 0 でないこと・view が
    ///   論理形を覆うこと）はすべて書き込みより前に行い、`Err` のとき出力は作らない（REQ-8・A03）。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（ホストへ黙って落とさない。A08）。CPU だけが実装する
    /// （CUDA・Metal・ROCm は未実装。`docs/compat-gpu-fit-entry-decision.md` §17）。`token` は失敗の共有セル。
    fn mean_seq_forward_device_tracked(
        &self,
        _x: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mean_seq_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの系列平均 backward（イシュー #4499）。上流勾配 `g`（行優先 `[B, D]`）を
    /// `g / seq_len as f32`（`f32` で 1 回だけ割る。Tape の `mean_vjp` と同じ）にして、L 方向へそのまま
    /// 複製した行優先 `[B, seq_len, D]` を返す（Tape の勾配と bit 一致）。
    ///
    /// 検査は [`Self::mean_seq_forward_device_tracked`] と同じ方針（`seq_len == 0` は `InvalidArgument`。
    /// `B * seq_len * D` のオーバーフローは `ShapeMismatch`）で、書き込み前に済ませる。
    /// 既定は `Unsupported`。
    fn mean_seq_backward_device_tracked(
        &self,
        _g: DeviceBufferView<'_>,
        _seq_len: usize,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mean_seq_backward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの LayerNorm forward（イシュー #4387。`autodiff::DeviceParamStore` の
    /// ノード列内部入口 `train_step_device_chain_nodes_with_loss` が LayerNorm ノードで呼ぶ）。
    ///
    /// # 契約
    /// - `src` は行優先 rank 2 の `[rows, hidden]`。統計は行方向。意味論は [`Self::layer_norm`] と同じ
    ///   （biased 分散・f64 統計・`x̂` を確定する直前の 1 回だけ `f32` へ丸める）。
    /// - `weight`／`bias` は `Some` なら shape `[hidden]`。`eps` は有限かつ 0 以上（不正は
    ///   `InvalidArgument`）。戻り値は `src` と同 shape の新規バッファ。
    /// - 検査はすべて書き込みより前に行い、`Err` のとき出力は作らない。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（ホストや恒等写像へ黙って落とさない。A08）。CPU と CUDA（#4505。
    /// 承認済み移設 CU-3〜CU-5。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §18）と
    /// Metal（#4516。確保版のみ・`_into` は既定のまま。`docs/backend-metal-resident-stage23-unsafe-audit.md` §16）が
    /// 実装する。ROCm は未実装（`docs/compat-gpu-fit-entry-decision.md` §14・§17）。`token` は失敗の共有セル。
    fn layer_norm_forward_device_tracked(
        &self,
        _src: DeviceBufferView<'_>,
        _weight: Option<DeviceBufferView<'_>>,
        _bias: Option<DeviceBufferView<'_>>,
        _eps: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::layer_norm_forward_device_tracked`] を既存の出力 `out`（`src` と同 shape）へ書き込む版
    /// （`out` の既存内容は読まず全要素を上書きする。`_into_tracked` 系と同契約）。既定は `Unsupported`
    /// （呼び出し元は「確保版の `_tracked` を使う」合図として消費する）。
    fn layer_norm_forward_device_into_tracked(
        &self,
        _src: DeviceBufferView<'_>,
        _weight: Option<DeviceBufferView<'_>>,
        _bias: Option<DeviceBufferView<'_>>,
        _eps: f32,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm_forward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの LayerNorm backward（イシュー #4387）。戻り値は `dx`（`[rows, hidden]`・行優先）。
    ///
    /// # 契約
    /// - `x` は論理形 `[rows, hidden]` と一致する行優先。`g` は格納形 rank 2 で、`g_layout` が
    ///   `Transposed` なら格納行列の転置を論理形 `[rows, hidden]` として読む（上流 Linear の d_input は
    ///   転置格納 `[hidden, rows]` のため）。`weight` は forward に渡した値と同一。
    /// - `dγ`・`dβ` は `grad[dw_offset..+hidden]`・`grad[db_offset..+hidden]` へ**上書き**する（加算しない）。
    ///   `weight.is_none()` なら `dw_offset` は `None`、`dβ` を要らない（bias なし）なら `db_offset` は
    ///   `None` を要求する。不一致・範囲外・`checked_add` の overflow は `InvalidArgument`。
    /// - 数値方式は `.claude/rules/coding-rust.md` の長軸縮約契約に従う（dγ は要素積を `f32` で確定して
    ///   から `f64` へ昇格して蓄積、dβ は要素を直接 `f64` へ昇格、行内の `sum(dx̂)`・`dot(dx̂, x̂)` は
    ///   butterfly 順の `f64`、最終書き出しは 1 回だけ `f32` へ丸める）。
    /// - 検査はすべて書き込みより前に行い、`Err` のとき `grad` も出力も書かない。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（A08）。
    #[allow(clippy::too_many_arguments)] // 入力 4 ＋ grad の offset 2 組＋ token。部品の契約を 1 か所に保つ。
    fn layer_norm_backward_device_tracked(
        &self,
        _x: DeviceBufferView<'_>,
        _weight: Option<DeviceBufferView<'_>>,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _eps: f32,
        _grad: &mut DeviceBuffer<f32>,
        _dw_offset: Option<usize>,
        _db_offset: Option<usize>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm_backward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::layer_norm_backward_device_tracked`] の `dx` を既存の出力 `out_dx`
    /// （論理形 `[rows, hidden]`・行優先）へ書き込む版。契約・既定動作は
    /// [`Self::layer_norm_forward_device_into_tracked`] と同じ。
    #[allow(clippy::too_many_arguments)] // 確保版と同じ引数に出力先を足した版。
    fn layer_norm_backward_device_into_tracked(
        &self,
        _x: DeviceBufferView<'_>,
        _weight: Option<DeviceBufferView<'_>>,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _eps: f32,
        _grad: &mut DeviceBuffer<f32>,
        _dw_offset: Option<usize>,
        _db_offset: Option<usize>,
        _out_dx: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm_backward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの Embedding forward（イシュー #4388。`autodiff::DeviceParamStore` のノード列
    /// 内部入口 `train_step_device_chain_nodes_with_loss` が先頭の Embedding ノードで呼ぶ）。
    ///
    /// # 契約
    /// - `ids` は rank 1 の `[m]`。要素は f32 に符号化した行番号（`upload_embedding_ids` が検証済みの
    ///   値だけを置く）。`weight` は行優先 `[V, D]`。戻り値は `[m, D]`・行優先の新規バッファで、
    ///   `out[i, :] = weight[ids[i], :]`（行の純粋なコピー。`Var::embedding` の gather と bit 一致）。
    /// - **境界検査（REQ-8）**: 実装は各 id が有限・整数・`0 <= id < V` であることを書き込み前に確かめ、
    ///   違反は `InvalidArgument`（範囲外アクセスをしない。カーネルへ移すときも手動の境界チェックを
    ///   省略しない）。`Err` のとき出力は作らない。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（ホストへ黙って落とさない。A08）。CPU（#4388）・CUDA（#4506）・
    /// Metal（#4517）が実装する（ROCm は未実装。`docs/compat-gpu-fit-entry-decision.md` §14・§17）。`token` は
    /// 失敗の共有セル。
    ///
    /// # CUDA の契約差（#4506。所有者承認済み。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19）
    /// - 不正な ids（非有限・非整数・負・`>= V`）を書き込み前に `InvalidArgument` で止めず、カーネル内の復号で
    ///   **該当行の全要素を NaN にして**値で表す（backward は範囲全体を NaN にする。CE の前例と同じ）。
    /// - 書く要素が 0 の形状（`m > 0 && D == 0`）では ids を検査しない。`V == 0 && m > 0` は形状だけで
    ///   `InvalidArgument`。`m * D == 0` の確保版は空の `[m, D]` を返し、`_into` 版は書き込み前に `Unsupported`。
    ///
    /// # Metal の契約差（#4517。所有者承認済み。`docs/backend-metal-resident-stage23-unsafe-audit.md` §20）
    /// - フックは `Ok` を返す。不正な ids は書き込み前に止めず、カーネル内の復号で**該当行の全要素を NaN にし**、
    ///   同期の完了時に `token` へ `InvalidArgument` が遅れて登録される（CE の Metal と同じ。チェーンは poison する）。
    ///   backward は不正 id が 1 つでもあれば `grad` の範囲全体を NaN にして同様に通知する。
    /// - `_into` 版は Metal では実装しない（`Unsupported`。チェーンは確保版へ落ちる）。空形状の契約は CUDA と同じ。
    /// - 通常の経路（`upload_embedding_ids`）では、不正 id は H2D の前に CPU と同じ `InvalidArgument` で止まる。
    fn embedding_forward_device_tracked(
        &self,
        _ids: DeviceBufferView<'_>,
        _weight: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "embedding_forward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::embedding_forward_device_tracked`] を既存の出力 `out`（`[m, D]`）へ書き込む版
    /// （`out` の既存内容は読まず全要素を上書きする）。既定は `Unsupported`。
    fn embedding_forward_device_into_tracked(
        &self,
        _ids: DeviceBufferView<'_>,
        _weight: DeviceBufferView<'_>,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "embedding_forward_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの残差（skip 接続）加算 `out = a + b`（イシュー #4496。`autodiff::DeviceParamStore` の
    /// ノード列内部入口が `ResidentChainNode::Residual` の forward と、skip 元での勾配の合流の両方で呼ぶ。
    /// 合流は同形状の加算の VJP の 2 寄与を足すだけで、`Op::Add` の bias 縮約〈`reduce_bias_grad`〉とは別物）。
    ///
    /// # 契約
    /// - `a`・`b` は論理形が同じ `[m, n]` の rank 2。`Transposed` の operand は格納 `[n, m]` を転置して読む
    ///   （合流で skip 元の d_input が Linear の転置格納 `t` のまま来るため）。戻り値は行優先 `[m, n]` の
    ///   新規バッファで、要素ごとに `a + b` を **1 回だけ**計算する（FMA 縮約なし。式を写し直さず、同じ
    ///   バックエンドの `BackendOps::add`＝Tape の `Var::add`／勾配合流 `accumulate` と bit 一致する。
    ///   NaN はクラス一致。REQ-2）。
    /// - **境界検査（REQ-8・OWASP A03）**: rank・論理形の一致・デバイス・ハンドル型は書き込み前に検査し、
    ///   違反は型付きエラー。`Err` のとき出力は作らない。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（ホストへ黙って落とさない。A08）。CPU だけが実装する（CUDA・Metal・
    /// ROCm は未実装。デバイス入出力の起動経路に `unsafe` が要るため。`docs/compat-gpu-fit-entry-decision.md`
    /// §14・§17）。**forward を実装するバックエンドは合流にも同じ部品が要る**（呼び出し側は forward 用と
    /// 合流用で能力のラッチを分けるため、片方だけ実装すると書き込み後に `Unsupported` が出うる）。
    fn residual_add_device_tracked(
        &self,
        _a: DeviceBufferView<'_>,
        _a_layout: DeviceMatrixLayout,
        _b: DeviceBufferView<'_>,
        _b_layout: DeviceMatrixLayout,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "residual_add_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::residual_add_device_tracked`] を既存の出力 `out`（行優先 `[m, n]`）へ書き込む版（`out` の
    /// 既存内容は読まず全要素を上書きする。`Err` のとき `out` は不変）。既定は `Unsupported`。
    #[allow(clippy::too_many_arguments)]
    fn residual_add_device_into_tracked(
        &self,
        _a: DeviceBufferView<'_>,
        _a_layout: DeviceMatrixLayout,
        _b: DeviceBufferView<'_>,
        _b_layout: DeviceMatrixLayout,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "residual_add_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 常駐学習チェーンの Embedding backward（イシュー #4388）。重み勾配を `grad` の
    /// `[target.offset, target.offset + V*D)` へ**上書き**する（勾配バッファは step を跨いで再利用される
    /// ので加算しない）。
    ///
    /// # 契約
    /// - `g` は論理形 `[m, D]`。`g_layout` が `Transposed` なら格納行列の転置を論理形として読む
    ///   （直後が Linear のとき d_input は転置格納 `[D, m]`）。
    /// - 意味論は `Tape` の Embedding VJP と同じ: 範囲全体を 0 にし、ids の行優先順に `grad[id, :] += g[i, :]`
    ///   （`f64` アキュムレータで蓄積し最後に 1 回 `f32` へ丸める。`.claude/rules/coding-rust.md` の長軸縮約契約）、
    ///   最後に `padding_idx` の行を 0 にする。
    /// - **境界検査（REQ-8）**: ids の値・offset の範囲（`checked_*`）・`padding_idx < V`・形状を書き込み前に
    ///   すべて確かめ、`Err` のとき `grad` を書かない。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`]（A08）。CPU（#4388）・CUDA（#4506）・Metal（#4517）が実装する。CUDA・Metal は
    /// ids に不正値があると `grad` の範囲全体を NaN にする（上の forward の「契約差」と同じ。`padding_idx` の行も。
    /// Metal は加えて同期完了時に `token` へ `InvalidArgument` を登録する）。
    fn embedding_backward_device_tracked(
        &self,
        _ids: DeviceBufferView<'_>,
        _g: DeviceBufferView<'_>,
        _g_layout: DeviceMatrixLayout,
        _target: EmbeddingGradTarget,
        _grad: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "embedding_backward_device_tracked: not supported by this backend".to_string(),
        ))
    }

    /// 平均二乗誤差の forward をデバイス入出力で行う（イシュー #3219・設計
    /// `docs/train-step-resident-parts-design.md` §3）。意味論は
    /// [`Self::mse_loss`] と同じで、`pred`・`target` はデバイス常駐の
    /// `DeviceBuffer`、戻り値は shape `[]`（numel 1）のデバイス常駐スカラー。
    /// `numel == 0` は 0.0。学習 1 step 1 同期のチェーンで loss を最後に 1 回だけ
    /// 読むための部品。
    ///
    /// # 入力契約
    /// `pred.shape() == target.shape()`（不一致は `ShapeMismatch`）、device 不一致は
    /// `DeviceMismatch`、未知の `MseReduction` は `Unsupported`。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`] を返す fail-safe（ホストへの黙示フォール
    /// バックは禁止）。Metal が #3219、CUDA が #3222 で実装し、CPU は #3253 で
    /// 実装済み（`backend-cpu::ops`）。ROCm は既定を継承する。
    ///
    /// # 同期契約
    /// 本メソッド（非 tracked）は復帰時点で GPU 実行の完了・成否を返す。encode のみの
    /// 入口は [`Self::mse_loss_device_tracked`] だけ（設計 §5）。
    /// CUDA（#3222）は例外で、ストリーム順序契約に従い非 tracked・tracked とも同期せず
    /// 起動だけを積む（起動エラーは次の同期点で poison／世代検査から観測される）。
    fn mse_loss_device(
        &self,
        _pred: &DeviceBuffer<f32>,
        _target: &DeviceBuffer<f32>,
        _reduction: MseReduction,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss_device: default fail-safe (no device-resident MSE forward kernel \
             available)"
                .into(),
        ))
    }

    /// [`Self::mse_loss_device`] と同型で共有失敗トークン [`DispatchFailureCell`] を
    /// 受け取る非破壊拡張。既定は `token` を無視して非 tracked 版へ委譲する。
    /// Metal のオーバーライドは待たずに encode のみ行い、`token` を `encode` と
    /// 同一ロック区間でバッチへ登録する。CUDA は `token` を使わず非 tracked 版と
    /// 機能的に同一（#3222）。
    fn mse_loss_device_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_device(pred, target, reduction)
    }

    /// 平均二乗誤差の backward（`dPred = scale·(pred−target)`）をデバイス入出力で
    /// 行う（イシュー #3219）。意味論は [`Self::mse_loss_backward`] と同じ。戻り値は
    /// `pred.shape()` の `dPred` のみで、`dTarget = −dPred` は呼び出し側の責務
    /// （#3249）。`scale` はホスト `f32`（`mse_loss_scale(1.0, n, reduction)` を
    /// ホストで計算する前提。設計 §3）。
    ///
    /// 入力契約・既定実装・同期契約は [`Self::mse_loss_device`] と同じ。
    fn mse_loss_backward_device(
        &self,
        _pred: &DeviceBuffer<f32>,
        _target: &DeviceBuffer<f32>,
        _scale: f32,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "mse_loss_backward_device: default fail-safe (no device-resident MSE backward \
             kernel available)"
                .into(),
        ))
    }

    /// [`Self::mse_loss_backward_device`] の `_tracked` 版（encode のみ・
    /// [`Self::mse_loss_device_tracked`] と同じ契約）。
    fn mse_loss_backward_device_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_backward_device(pred, target, scale)
    }

    /// CrossEntropy（mean）forward をデバイス入出力で行う（イシュー #4363。常駐チェーンへ CE を
    /// 結線するための内部 trait の非破壊拡張で、公開 API ではない。決定記録
    /// `docs/compat-gpu-fit-entry-decision.md` §9・設計 `docs/train-step-resident-parts-design.md` §3）。
    /// 入口は `_tracked` だけ（設計 §3。トークンなしの encode-only 入口は作らない）。
    ///
    /// # 意味論
    /// - `logits` は shape `[m, C]`（行優先・class 軸 = 1）、`targets` は shape `[m]` で、
    ///   クラス添字を `f32` に符号化した値（2^24 以下の整数は `f32` で厳密）。
    /// - `loss = (Σ_s (lse_s − logits[s, t_s])) / m`。`lse` は行最大値シフトで安定化し、和は `f32` の逐次加算
    ///   （Tape 参照 `eval::cross_entropy_loss` と同じ演算順。bit 一致の比較先）。出力は shape `[]`。
    /// - mean 固定（reduction 引数は持たない）。
    ///
    /// # 境界検査（REQ-8・OWASP A03）
    /// 実装は添字を復号する前に、`targets` が有限・整数・`0 <= t < C` であることを検査する。CPU は書き込み
    /// 前に `InvalidArgument` を返す。GPU 実装はカーネル内の手動境界チェックを省略しない（REQ-8）。
    ///
    /// # 失敗の通知（契約。緩めた条項は所有者承認 2026-11-24）
    /// 旧契約「GPU 実装は失敗をトークンへ登録する」を、バックエンドごとに次へ改める。
    /// - **Metal**: `_tracked` 自体は encode のみで `Ok` を返し、カーネルが検出した不正ラベルは
    ///   同期完了時にステータスを読んで当該 `token` だけへ登録する（出力は NaN。#4365・
    ///   `docs/backend-metal-command-batching-design.md` §7.8）。
    /// - **CUDA**: `token` を使わない（`docs/train-step-resident-parts-design.md` §5 のストリーム順序契約）。
    ///   通常経路の不正ラベルは、ホスト検証（`upload_class_targets`）とチェーンの事前検証
    ///   （C = 最終層の幅）が GPU 実行の前に止める。カーネル内の手動境界チェックは多層防御として
    ///   省略せず、違反時は範囲外アクセスをせず、forward は loss を、backward は該当行の全要素を NaN にする。
    ///   このため**内部フックを直接呼んだ場合の不正ラベルは型付きエラーで通知されない**。
    /// - CPU は上記のとおり書き込み前に `InvalidArgument`。
    ///
    /// 承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4364#issuecomment-7125569017>。
    ///
    /// # backward の `scale`（契約。緩めた条項は所有者承認 2026-11-24）
    /// backward の `scale` は有限であること。**backward を実装するバックエンド**は、非有限（NaN・±inf）に
    /// 対して出力への書き込み・encode の前に [`BackendError::InvalidArgument`] を返す（旧契約は非有限も
    /// 受け付けていた）。実装しないバックエンド（既定実装を継承する ROCm など）は `scale` を見ずに既定の
    /// [`BackendError::Unsupported`] を返す（`_into` 版だけ未実装のバックエンドの `_into` 入口も同じ。
    /// 呼び出し元は確保版へ移り、そこで検証される）。検証順序は
    /// 既存の検査（デバイス・形状・空形状の `Unsupported`・出力形状。ホストで target 値を検査する CPU は
    /// それも含む）のあとで、書き込み・encode の前。CUDA・Metal は target 値をカーネル内で検査するため、
    /// 不正ラベルと非有限 `scale` が同居する呼び出しでは `scale` の拒否が先になり、カーネルは起動しない
    /// （Metal の `token` も立たない）。チェーンが渡す `scale` は常に `1/m`（m >= 1）で有限のため通常経路は不変。
    /// 承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4365#issuecomment-7125569393>。
    ///
    /// # 空形状
    /// 空形状（`m == 0` または `C == 0`）は確保版・`_into` 版（forward・backward とも）のどの入口でも
    /// 対象外で、実装は書き込み前に [`BackendError::Unsupported`] を返す（MSE 部品の `_into` 版が空形状を
    /// 確保版へ委ねるのとは違い、CE 部品は委ねる先がない。Tape 参照が空バッチに返す平均 loss `0.0` の
    /// 再現は行わない）。チェーン入口も空バッチを `Unsupported` で拒否する。
    ///
    /// # デフォルト実装
    /// 既定は [`BackendError::Unsupported`]（ホストへ黙示フォールバックしない。A08）。
    fn cross_entropy_loss_device_tracked(
        &self,
        _logits: &DeviceBuffer<f32>,
        _targets: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "cross_entropy_loss_device_tracked: default fail-safe (no device-resident \
             CrossEntropy forward kernel available)"
                .into(),
        ))
    }

    /// CrossEntropy（mean）backward `dLogits = (softmax(logits) − onehot(t)) · scale` を
    /// デバイス入出力で行う（#4363）。出力は `logits.shape()`。`scale` はホストで
    /// `cross_entropy_loss_scale(1.0, m, Mean)`（= `1.0 / m`）を計算した値。入力契約・境界検査・既定実装は
    /// [`Self::cross_entropy_loss_device_tracked`] と同じ（失敗の通知・`scale` の有限性の契約を含む）。
    /// `dTargets` は作らない（整数ラベルは微分対象外）。
    fn cross_entropy_loss_backward_device_tracked(
        &self,
        _logits: &DeviceBuffer<f32>,
        _targets: &DeviceBuffer<f32>,
        _scale: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "cross_entropy_loss_backward_device_tracked: default fail-safe (no device-resident \
             CrossEntropy backward kernel available)"
                .into(),
        ))
    }

    /// [`Self::cross_entropy_loss_device_tracked`] と同じ計算を既存のスカラー出力 `out`
    /// （shape `[]`・numel 1）へ書く版（#4363）。境界検査・失敗の通知・空形状の契約は
    /// [`Self::cross_entropy_loss_device_tracked`] の各節がそのまま適用される（空形状は確保版へ委ねず、
    /// 両入口とも対象外の `Unsupported`）。[`Self::mse_loss_device_into_tracked`] と共通なのは、出力
    /// バッファの条件（同一デバイス・現行世代・numel 1・全要素の上書き）と、既定の `Unsupported` を
    /// 「その部品は確保版を使う」合図とする既定動作だけ。
    fn cross_entropy_loss_device_into_tracked(
        &self,
        _logits: &DeviceBuffer<f32>,
        _targets: &DeviceBuffer<f32>,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "cross_entropy_loss_device_into_tracked: not supported by this backend".to_string(),
        ))
    }

    /// [`Self::cross_entropy_loss_backward_device_tracked`] と同じ計算を既存の出力 `out`
    /// （`logits` と同じ shape）へ書く版（#4363）。境界検査・失敗の通知・有限 `scale`・空形状の契約は
    /// [`Self::cross_entropy_loss_device_tracked`] の各節がそのまま適用される（空形状は確保版へ委ねず、
    /// 両入口とも対象外の `Unsupported`）。[`Self::mse_loss_backward_device_into_tracked`] と共通なのは、出力
    /// バッファの条件（同一デバイス・現行世代・`logits` と同じ shape・全要素の上書き）と既定動作だけ。
    fn cross_entropy_loss_backward_device_into_tracked(
        &self,
        _logits: &DeviceBuffer<f32>,
        _targets: &DeviceBuffer<f32>,
        _scale: f32,
        _out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "cross_entropy_loss_backward_device_into_tracked: not supported by this backend"
                .to_string(),
        ))
    }

    /// 行ごとの argmax（`logits` は `[m, C]`。出力は `[m]`）をデバイス入出力で行う（イシュー #4376・
    /// PR #4470 レビュー指摘）。常駐チェーンの検証が分類 metrics の予測クラスを、`[m, C]` の logits 全体を
    /// ホストへ転送せずに取り出すための部品で、出力の各要素は **クラス添字を `f32` で表した値**
    /// （`0..C`。`C <= `[`ARGMAX_ROWS_MAX_CLASSES`]`（2^24）のときだけ `f32` が整数を損失なく表すため、
    /// 超えるときは書き込み・encode の前に [`BackendError::InvalidArgument`]）。ホストは
    /// [`Self::cross_entropy_loss_device_tracked`] の loss と同じ `download_many` で `\[m\]` だけを読み、
    /// 整数へ戻す。
    ///
    /// # 走査契約
    /// [`BackendOps::argmax`]（`dim = Some(1)`）と同じ: タイは**最初の**添字（`v > best` の厳密比較のみ
    /// 更新）・NaN は無視・全要素 NaN の行は添字 0・行内は昇順の逐次走査（決定的）。
    ///
    /// # 空形状・失敗
    /// rank 2 以外は [`BackendError::ShapeMismatch`]、`m == 0` または `C == 0` は書き込み前に
    /// [`BackendError::Unsupported`]（[`argmax_rows_plan`] が全バックエンド共通の検査）。
    ///
    /// # デフォルト実装
    /// 既定は [`BackendError::Unsupported`]（ホストへ黙示フォールバックしない。A08）。
    fn argmax_rows_device_tracked(
        &self,
        _logits: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "argmax_rows_device_tracked: default fail-safe (no device-resident row argmax kernel \
             available)"
                .into(),
        ))
    }

    /// dW の GEMM（`out[out_offset..+m*n] = A @ B`、`bias` が `Some` のときは
    /// `B` の行方向和を `out[bias_offset..+n]` へ）を、デバイス常駐の view を
    /// 入力・`DeviceBuffer` を出力として行う（イシュー #3220・設計
    /// `docs/train-step-resident-parts-design.md` §3 行 4）。学習 1 step 1 同期の
    /// チェーン（#3251）が backward の dW を同期なしで積むための部品で、
    /// ホスト版 [`Self::gemm_fp32_strict_into_with_bias_reduce_tracked`] の
    /// 入力側を device view に置き換えたもの。bit 一致の比較先もそのホスト版。
    ///
    /// # 意味論
    /// - 戻り値 `bias_filled` と、`Err` のとき weight・bias のどちらも書かれない
    ///   契約はホスト版と同じ。
    /// - `a`・`b` の `view.shape()` は**格納形**（rank 2 必須）で、`Transposed` は
    ///   格納行列の転置を論理オペランドとして読む。
    /// - `out` は `&mut` なので、`&DeviceBuffer` を借用する `a`・`b` と同一バッファ
    ///   にはなり得ない（借用規則。追加のエイリアス検査は不要）。
    ///
    /// # 既定実装
    /// [`BackendError::Unsupported`] を返す fail-safe（ホストへの黙示フォール
    /// バックは禁止）。Metal が #3220、CUDA が #3223 で実装し、CPU は #3253 で
    /// 実装済み（`backend-cpu::ops`）。ROCm は既定を継承する。
    ///
    /// # 同期契約
    /// 本メソッド（非 tracked）は復帰時点で GPU 実行の完了・成否を返す。encode のみの
    /// 入口は [`Self::gemm_fp32_strict_into_device_tracked`] だけ（設計 §5）。
    /// CUDA は例外で、ストリーム順序契約に従い非 tracked・tracked とも同期せず起動
    /// だけを積む（`_tracked` は `token` を使わない明示 override。起動エラーは次の
    /// 同期点で poison／世代検査から観測される。#3223）。
    // 引数は a/b それぞれ view+layout・out+offset・bias の 7 個で削れない
    // （既存の `gemm_fp32_strict_into_with_bias_reduce_tracked` と同じ判断）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device(
        &self,
        _a: DeviceBufferView<'_>,
        _a_layout: DeviceMatrixLayout,
        _b: DeviceBufferView<'_>,
        _b_layout: DeviceMatrixLayout,
        _out: &mut DeviceBuffer<f32>,
        _out_offset: usize,
        _bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_fp32_strict_into_device: default fail-safe (no device-input dW GEMM \
             available)"
                .into(),
        ))
    }

    /// [`Self::gemm_fp32_strict_into_device`] と同型で共有失敗トークン
    /// [`DispatchFailureCell`] を受け取る非破壊拡張。既定は `token` を無視して
    /// 非 tracked 版へ委譲する。Metal のオーバーライドは待たずに encode のみ行い、
    /// `token` を `encode` と同一ロック区間でバッチへ登録する。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        _token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_device(a, a_layout, b, b_layout, out, out_offset, bias)
    }

    /// d_input の GEMM（`W @ B`。`W` は行優先 `[p, q]`、`B` の論理形は `[q, r]`）を
    /// デバイス入出力で行い、デバイス常駐の `[p, r]` を返す（イシュー #3220・設計
    /// §3 行 5）。ホスト版 [`Self::gemm_resident_lhs`] の入力側を device view に
    /// し、戻り値をホスト `Tensor` ではなく `DeviceBuffer` にしたもの（末尾の
    /// download による同期が無い）。bit 一致の比較先はそのホスト版。
    ///
    /// `b_layout` の意味は [`Self::gemm_fp32_strict_into_device`] と同じ。
    /// `p == 0 || r == 0` は空、`q == 0` は全 0 の `[p, r]` を返す。
    ///
    /// # 既定実装・同期契約
    /// [`Self::gemm_fp32_strict_into_device`] と同じ（Metal が #3220、CUDA が
    /// #3223、CPU は #3253。encode のみの入口は `_tracked` 版だけ。CUDA は非
    /// tracked・tracked とも同期しない）。
    fn gemm_resident_lhs_device(
        &self,
        _w: DeviceBufferView<'_>,
        _b: DeviceBufferView<'_>,
        _b_layout: DeviceMatrixLayout,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_resident_lhs_device: default fail-safe (no device-input d_input GEMM \
             available)"
                .into(),
        ))
    }

    /// [`Self::gemm_resident_lhs_device`] の `_tracked` 版（encode のみ・
    /// [`Self::gemm_fp32_strict_into_device_tracked`] と同じ契約）。
    fn gemm_resident_lhs_device_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.gemm_resident_lhs_device(w, b, b_layout)
    }

    /// 新トークンの K／V 行を、デバイス常駐のページ化 KV プールへスロット写像どおりに
    /// 書き込む（K-3。イシュー #3111・設計 `docs/device-resident-kv-paged-attention-
    /// design.md` §2・§4）。
    ///
    /// `k_new`／`v_new` は `[B, L_new, E]` を行優先で平坦化した `slot_mapping.len()` 行、
    /// `k_pool`／`v_pool` は `[num_blocks, block_size, E]`。行 `r` は
    /// `slot_mapping[r]`（= `block_id · block_size + pos % block_size`）番目の
    /// トークン行へ書かれる。写像はホストのブロックテーブルが作り、検証は
    /// [`crate::paged_kv::validate_paged_kv_append`] を FFI の前に通す。ホストとの
    /// 同期は行わない（同期点は呼び出し元の `download`）。
    ///
    /// # デフォルト実装
    ///
    /// [`BackendError::Unsupported`] を返す fail-safe（[`Self::linear_forward_device`] と
    /// 同じ非破壊拡張）。呼び出し元は K-1 経路へ暗黙にフォールバックしない（設計 §4）。
    fn paged_kv_append(
        &self,
        _k_new: &DeviceBuffer<f32>,
        _v_new: &DeviceBuffer<f32>,
        _k_pool: &mut DeviceBuffer<f32>,
        _v_pool: &mut DeviceBuffer<f32>,
        _slot_mapping: &[u32],
        _layout: &PagedKvLayout,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "paged_kv_append: default fail-safe (no device-resident paged KV kernel available)"
                .into(),
        ))
    }

    /// [`Self::paged_kv_append`] の `token` つき版（Metal のコマンドバッファ共有。
    /// [`Self::linear_forward_device_tracked`] と同型）。既定は `token` を無視して委譲する。
    /// CUDA はストリーム順序契約と ordinal 単位 poison で表すため上書きしない。
    // `_tracked` は既存メソッドの引数に `token` を足す非破壊拡張のため引数数が上限を超える。
    #[allow(clippy::too_many_arguments)]
    fn paged_kv_append_tracked(
        &self,
        k_new: &DeviceBuffer<f32>,
        v_new: &DeviceBuffer<f32>,
        k_pool: &mut DeviceBuffer<f32>,
        v_pool: &mut DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.paged_kv_append(k_new, v_new, k_pool, v_pool, slot_mapping, layout)
    }

    /// ページ化 KV プールに対する attention（head 結合後・`out_proj` 適用前）を
    /// デバイスで計算する（K-3。イシュー #3111）。
    ///
    /// `q` は `[B, L_new, E]`、戻り値も `[B, L_new, E]`。`block_tables` は
    /// `[B, max_blocks_per_seq]` の `u32`（未使用枠は番兵 `u32::MAX`）、`seq_lens` は
    /// `[B]`。mask は「位置 `j` に attend できるのは `j <= seq_len − L_new + i`」の
    /// 1 規則。縮約順序は系列方向（j）・`Dh` 方向とも論理順の単一ループ
    /// （CPU 参照 `paged_attention_reference` と同じ。REQ-2 の統一複合判定を適用）。
    /// 検証は [`crate::paged_kv::validate_paged_attention`]。
    ///
    /// # デフォルト実装
    ///
    /// [`BackendError::Unsupported`]（fail-safe。K-1 へ暗黙フォールバックしない）。
    fn paged_attention_forward(
        &self,
        _q: &DeviceBuffer<f32>,
        _k_pool: &DeviceBuffer<f32>,
        _v_pool: &DeviceBuffer<f32>,
        _block_tables: &[u32],
        _seq_lens: &[u32],
        _args: &PagedAttentionArgs,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "paged_attention_forward: default fail-safe (no device-resident paged attention \
             kernel available)"
                .into(),
        ))
    }

    /// [`Self::paged_attention_forward`] の `token` つき版（既定は委譲。
    /// [`Self::paged_kv_append_tracked`] と同じ方針）。
    // `_tracked` は既存メソッドの引数に `token` を足す非破壊拡張のため引数数が上限を超える。
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_forward_tracked(
        &self,
        q: &DeviceBuffer<f32>,
        k_pool: &DeviceBuffer<f32>,
        v_pool: &DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.paged_attention_forward(q, k_pool, v_pool, block_tables, seq_lens, args)
    }

    /// 推論 forward チェーン（`Linear`〈＋`ReLU`〉の連なり）全体を、
    /// バックエンド固有の「一括再生機構」（CUDA では CUDA Graph の
    /// stream capture → graph launch。イシュー #2115）で 1 回の起動へ
    /// まとめて計算し、ホスト `Tensor` として返す opt-in 拡張。
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::
    /// predict_device_chain` が、層ごとの [`Self::linear_forward_device_tracked`]
    /// ループの**前**に 1 回だけ呼ぶ。
    ///
    /// # 戻り値の契約（`captured_segment_key` とは意図的に異なる）
    ///
    /// - `Ok(Some(t))`: 一括再生機構で計算済み。`t` は最終出力
    ///   （`layers` の最終層の `[m, n_last]`）。呼び出し元は層ループも
    ///   `upload`／`download` も行わない。
    /// - `Ok(None)`: このバックエンド・この設定・この入力では本機構を
    ///   使わない（既定 OFF・未対応の形状・非対応ストリーム等）。
    ///   呼び出し元は既存の非 capture チェーンを実行する。
    /// - `Err(e)`: 実際の driver・起動失敗のみ。呼び出し元はそのまま伝播する。
    ///
    /// **「不適用」を `Err(Unsupported)` で表現しない**。チェーン側の
    /// `Unsupported` は呼び出し元（`Sequential::predict_resident`）が
    /// tape 経路へ全体フォールバックする契約（設計文書決定 7）であり、
    /// 不適用を `Unsupported` にすると非 capture チェーンを飛び越えて
    /// 遅い経路へ落ちてしまうため、`Option` で区別する。
    ///
    /// # デフォルト実装
    /// 常に `Ok(None)`（非破壊拡張。CPU・Metal は既定のまま）。
    fn linear_chain_forward_captured(
        &self,
        _input: &Tensor<f32>,
        _layers: &[(
            DeviceBufferView<'_>,
            Option<DeviceBufferView<'_>>,
            Activation,
        )],
    ) -> Result<Option<Tensor<f32>>, BackendError> {
        Ok(None)
    }

    /// 学習 1 step 全体（forward・MSE・backward・SGD）を、バックエンド固有の一括再生機構
    /// （CUDA では CUDA Graph の stream capture → graph launch。イシュー #3260）で実行する
    /// opt-in 拡張。`DeviceParamStore::train_step_device_chain` が、部品ごとの encode ループの
    /// **前**に 1 回だけ呼ぶ。決定記録は `docs/backend-cuda-graph-step-capture-design.md` §8。
    ///
    /// # 戻り値の契約（`linear_chain_forward_captured` と同型）
    /// - `Ok(Some(run))`: 1 step 分（SGD の更新を含む）を実行済み。呼び出し元は部品の encode も
    ///   SGD も行わない。`plan` の `loss` には今回の loss が書かれている。
    /// - `Ok(None)`: このバックエンド・この設定・この状態では使わない（既定 OFF・未対応・
    ///   キー不一致の再 capture 抑止中・capture の準備段階の失敗等）。**`plan` のバッファは
    ///   1 つも書き換えていない**ので、呼び出し元は既存の encode ループを実行する。
    /// - `Err(DeviceContextCaptureInProgress)`: 別スレッドの capture と衝突した（launch 前。
    ///   何も書いていない）。呼び出し元は待って再試行できる。
    /// - その他の `Err`: 実際の driver・起動失敗。書き込み後の可能性があるため呼び出し元は
    ///   store を poison する。
    ///
    /// **不適用を `Err(Unsupported)` で表現しない**。チェーン側の `Unsupported` は書き込み前なら
    /// Tape 経路への全体フォールバックを意味するため、不適用は `Option` で区別する。
    ///
    /// # デフォルト実装
    /// 常に `Ok(None)` で `plan` に触れない（非破壊拡張。CPU・Metal は既定のまま）。
    fn train_chain_captured(
        &self,
        _plan: TrainChainCapturePlan<'_>,
    ) -> Result<Option<SegmentRun>, BackendError> {
        Ok(None)
    }

    /// 別スレッドが同じデバイスで行っている Graph capture の終了を、上限
    /// `timeout` 付きで待つ（イシュー #3205。推論チェーンの capture 競合是正）。
    ///
    /// 呼び出し元は `DeviceParamStore::predict_device_chain` のみで、
    /// `DeviceContextCaptureInProgress` を受けたときに 1 回だけ呼んで
    /// チェーン全体をやり直す。`Ok(())` は「再試行してよい」の意味で、
    /// 期限切れ・自スレッドが driver 呼び出し中の場合は
    /// `DeviceContextCaptureInProgress` を返す（fail-closed）。
    ///
    /// # デフォルト実装
    /// 待つべき capture が無いため常に `Ok(())`（CPU・Metal は既定のまま。
    /// 非破壊拡張）。
    fn wait_device_capture_idle(&self, _timeout: std::time::Duration) -> Result<(), BackendError> {
        Ok(())
    }

    /// 非 capture の学習チェーン（encode ＋ SGD）の実行区間を、同じ ordinal の Graph capture と
    /// 排他するスコープを開く（イシュー #3596。決定記録
    /// `docs/backend-cuda-graph-step-capture-design.md` §8.11）。
    ///
    /// 返した [`DeviceChainScope`] を持つ間、別スレッドの capture 開始はチェーンの完走を待ち、
    /// capture 中のコンテキストへは書き込み前に `DeviceContextCaptureInProgress` で入れない
    /// （チェーン途中で拒否されて store が poison される経路を閉じる）。呼び出し元は
    /// `DeviceParamStore::train_step_device_chain` のみで、capture 試行・待機はスコープの外で行う。
    ///
    /// # デフォルト実装
    /// 排他すべき capture が無いため中身のないスコープを返す（CPU・Metal は既定のまま。非破壊拡張）。
    fn begin_device_chain_scope(&self) -> Result<DeviceChainScope, BackendError> {
        Ok(DeviceChainScope::none())
    }

    /// D2H（ホスト転送）を伴わずに、このバックエンドへ積まれた仕事（`*_tracked` で encode-only に
    /// 積んだ部品を含む）の完了を待つ（イシュー #3254 P7。決定記録
    /// `docs/compat-resident-train-step-decision.md` §4・§11）。
    ///
    /// 呼び出し元は autodiff の `DeviceParamStore::wait_device`（facade の
    /// `Tape::wait_device_param_store` の実体）。学習ループの途中（loss を読まない step）で
    /// デバイスの進行を区切りたい利用者が、読み出しなしに同期点だけを置くための部品。
    ///
    /// # デフォルト実装
    /// `Err(BackendError::Unsupported)`。「待てない」を黙って `Ok` にすると、完了を前提にした
    /// 呼び出し側（計測窓の終端など）が誤るため fail-closed とする（非破壊拡張。#3217 記録 §3 と同型）。
    /// ホストへの黙示フォールバックはしない。同期実行のバックエンド（CPU）は `Ok(())` で override する。
    fn synchronize_device(&self) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "BackendOps::synchronize_device: this backend does not implement a D2H-free wait"
                .to_string(),
        ))
    }

    /// `a op b`（`op` は [`BinaryElementwiseOp`]）を `a`／`b`／戻り値
    /// いずれも [`DeviceBuffer`] 常駐のまま計算する（イシュー #1584）。
    /// `linear_forward_device` と同じ動機（`docs/inference-forward-
    /// fixed-cost-design.md` §2.3 の「ホスト `Tensor` を返す `BackendOps`
    /// API は戻り値の D2H が構造的な同期点」）で、H2D／D2H・同期を伴わず
    /// ストリーム／コマンドバッファへ積むだけの経路を提供し、呼び出し元
    /// が複数の elementwise 演算を連鎖させたうえで最後に 1 回だけ
    /// `download` できるようにする。
    ///
    /// `a`・`b` は shape 完全一致限定（ブロードキャスト非対応。不一致は
    /// `BackendError::ShapeMismatch` で fail-closed）。数値は対応する
    /// ホスト版（`BackendOps::add`／`mul`）と同一カーネルにより bit 同一
    /// となる契約。
    ///
    /// # 同期契約はバックエンドごとに異なる（イシュー #1675 codex-review
    /// 指摘）
    ///
    /// 上記「ストリーム／コマンドバッファへ積むだけで待たない」は
    /// `backend-cuda`（ストリーム順序実行。`docs/backend-cuda-async-
    /// execution-design.md`）の同期契約であり、**全バックエンド共通の
    /// トレイト契約ではない**。`backend-metal` の実装（`elementwise::
    /// MetalElementwise::dispatch_binary_resident`）は `MetalContext::
    /// dispatch_sync` 経由のため、呼び出しごとに 1 回 `waitUntilCompleted`
    /// する（`docs/backend-metal-command-batching-design.md`。呼び出し元
    /// が複数演算を連鎖させても同期点は 1 回に集約されない）。「同期点を
    /// 呼び出し元の `download` へ集約する」設計を前提にする呼び出し側は
    /// バックエンドごとの実装 doc（各 `fn binary_elementwise_device`／
    /// `unary_elementwise_device` オーバーライド）を確認すること。
    ///
    /// # デフォルト実装
    ///
    /// `linear_forward_device` と同じ非破壊拡張パターン（`BackendOps`
    /// トレイトへのデフォルトメソッド追加。公開 API 非破壊はガードレール
    /// 条件・`.claude/rules/security.md`）であり、既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とする（デバイス
    /// 常駐の入出力を扱えないバックエンドが黙示のホストフォールバック
    /// 〈`a`／`b` を download して `add`／`mul` へ委譲し結果を再 upload
    /// する等〉を行い、「入出力とも D2H/H2D しない」という受け入れ条件を
    /// 静かに破ることを防ぐため）。`backend-cpu`・`backend-cuda`・
    /// `backend-metal` の各実装はこのデフォルトをオーバーライドする。
    fn binary_elementwise_device(
        &self,
        _op: BinaryElementwiseOp,
        _a: &DeviceBuffer<f32>,
        _b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "binary_elementwise_device: default fail-safe (no device-resident elementwise \
             kernel available)"
                .into(),
        ))
    }

    /// `op(a)`（`op` は [`UnaryElementwiseOp`]）を `a`・戻り値いずれも
    /// [`DeviceBuffer`] 常駐のまま計算する（イシュー #1584）。
    /// [`Self::binary_elementwise_device`] の単項版で契約・デフォルト
    /// 実装の設計方針は同一（数値は対応するホスト版〈`BackendOps::
    /// relu`／`exp`／`tanh`〉と同一カーネルにより bit 同一）。
    ///
    /// # デフォルト実装
    /// [`Self::binary_elementwise_device`] と同じ非破壊拡張パターン。
    /// 既定は [`BackendError::Unsupported`]。
    fn unary_elementwise_device(
        &self,
        _op: UnaryElementwiseOp,
        _a: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "unary_elementwise_device: default fail-safe (no device-resident elementwise \
             kernel available)"
                .into(),
        ))
    }

    /// 融合グラフ（#162 が検出した elementwise 連鎖・#163 が生成する
    /// カーネル）を 1 回のカーネル呼び出しで実行する（TASK-12.1d・#164）。
    ///
    /// `gemm_bias_act` と同型の非破壊拡張（デフォルトメソッド追加）。
    /// デフォルト実装は `BackendError::Unsupported` を返す fail-safe
    /// （既存 elementwise・reduction 未実装カーネルと同じ設計）であり、
    /// `fandhe_ai_autodiff::Tape` の実体化経路（`materialize_fallible`／
    /// `materialize_non_fallible`。`crates/autodiff/src/tape.rs`）は
    /// `Unsupported` を検出した場合に `leaves` を使わず `self`（同じ
    /// `ops`）の per-op メソッド（`add`／`mul`／`relu`／`exp`／`tanh`）へ
    /// 逐次フォールバックする契約（`docs/fusion-graph-design.md` §3.4・
    /// §3.5.2・§3.5.3）。CPU 融合実行の提供元は `backend-cpu` 側の
    /// `run_fused` オーバーライド（#163 のスコープ。本イシュー〈#164〉
    /// 時点では #163 が未マージのため、CPU 側も本デフォルト実装のまま
    /// フォールバックする）。CUDA／Metal は融合カーネル生成が未実装の間
    /// このデフォルトへフォールバックする。
    fn run_fused(
        &self,
        _plan: &FusionPlan,
        _leaves: &[&Tensor<f32>],
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "run_fused: default fail-safe (no fusion kernel available)".into(),
        ))
    }

    /// REQ-14 の明示解放 API（イシュー #1018 ツリー・#1019 設計・#1020
    /// CUDA 実装・#1021 Metal 実装）。このバックエンドのデバイスメモリ
    /// プールがアイドル保持しているバッファを全て解放する。CUDA で
    /// `has_async_alloc()` が真の環境では、自作プール層の解放に加え
    /// driver 側 memory pool のトリム（`cuMemPoolTrimTo(0)` 相当）・
    /// 2 回の対象 stream 同期を内部で行う（`docs/device-memory-pool-
    /// design.md` §3.6 (2) の 4 フェーズ）。Metal は driver トリムを
    /// 持たないためフェーズが少ない（同 doc §3.6 (2)「バックエンド別の
    /// 該当フェーズ」表参照）。
    ///
    /// `crate::pool::PooledMemory::release_all_pooled`（`MemoryOps`
    /// デコレータ側の解放 API）とは別経路であり、本メソッドはホット
    /// パス確保（`backend_ops::BackendOps` 経由の GEMM／elementwise／
    /// softmax カーネル）が使う `SizeClassPool`（`pool_core.rs`）を
    /// 対象とする。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は `Ok(())`（プールを持たないバックエンドは解放対象なし。
    /// fail-open ではなく「対象が存在しないため自明に成功」という
    /// 意味）。CPU バックエンドは常にこのデフォルトのまま（本イシューの
    /// 対象外。#1026）。CUDA（`backend-cuda::CudaBackendOps`）／Metal
    /// は同 doc §3.6 (2) の契約で実カーネルへオーバーライドする
    /// （`crates/backend-cuda/src/ops.rs`・`crates/backend-metal/src/
    /// ops.rs`）。
    ///
    /// # エラー
    /// `Err` は同 doc §3.6 (2)「バックエンド別の該当フェーズ」表が定める
    /// フェーズのいずれかの失敗を表す。実際に到達しうる `Err` の種別・
    /// 個数はバックエンドごとに異なるため（例: Metal はフェーズ (ii) が
    /// 失敗しない設計のため実質的にフェーズ (i) 失敗の 1 種類のみへ
    /// 到達しうる。CPU は本メソッドを常にデフォルト実装のまま使うため
    /// 到達しない）、本 doc comment では数を明記しない（正本は同 doc
    /// §3.6 (2) の表）。黙殺・panic は禁止する（fail-closed。
    /// `.claude/rules/coding-rust.md`）。
    fn release_cached_device_memory(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// デバイスメモリプールの統計スナップショット（診断用。イシュー
    /// #1020・#1021）。[`PoolStats`]（POD。内部ハンドル表現を一切
    /// 含まない）のみを返す。
    ///
    /// # デフォルト実装（非破壊拡張）
    /// 既定は `None`（プールを持たないバックエンド。`backend-cpu`）。
    /// `backend-cuda`・`backend-metal` は `Some(stats)` を返す
    /// オーバーライドを持つ。
    fn device_memory_pool_stats(&self) -> Option<PoolStats> {
        None
    }

    /// `C = A @ B` を [`Self::gemm`] と**同一カーネル・同一選択ロジック**
    /// で計算し（`output` を返す場合は `gemm` と bit 同一）、`C` の論理
    /// 領域 `m×n` 全要素和（checksum）を `f64` アキュムレータ（Metal は
    /// Neumaier 補償和で `f64` 相当）・固定順序で決定的に求める（イシュー
    /// #1339・親イシュー #1338）。
    ///
    /// `readout` が [`ChecksumReadout::ChecksumOnly`] のとき、GPU
    /// バックエンド（CUDA／Metal）は `C` をホストへ download せず
    /// checksum（8 バイト）のみ読み戻す契約とする（framework-compare の
    /// 毎反復計測窓から `host_copy` を排除する目的。`docs/perf/
    /// device-checksum-readback-ab.md` 参照）。[`ChecksumReadout::
    /// WithOutput`] のときは続けて `C` も download し
    /// [`GemmChecksum::output`] へ格納する。
    ///
    /// # デフォルト実装
    ///
    /// 本メソッドは `gemm_bias_act`・`linear_forward_device` と同じ
    /// 非破壊拡張パターン（`BackendOps` トレイトへのデフォルトメソッド
    /// 追加。公開 API 非破壊はガードレール条件・`.claude/rules/
    /// security.md`）であり、既定は [`BackendError::Unsupported`] を
    /// 返す fail-safe とする。`fandhe_ai_autodiff::var::Var::
    /// matmul_checksum` は `Unsupported` を透過し呼び出し元（framework-
    /// compare のハーネス）が判定する契約とする（判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。`backend-cpu`・`backend-cuda`・
    /// `backend-metal` の各実装はこのデフォルトをオーバーライドする。
    fn gemm_checksum(
        &self,
        _a: &Tensor<f32>,
        _b: &Tensor<f32>,
        _readout: ChecksumReadout,
    ) -> Result<GemmChecksum, BackendError> {
        Err(BackendError::Unsupported(
            "gemm_checksum: default fail-safe (no device-side reduction kernel available)".into(),
        ))
    }

    /// 行方向 RMSNorm（`x · rsqrt(mean(x²) + eps) · w`。`w` が `None` の
    /// 場合は乗算をスキップ。イシュー #1596）の独立エントリ。既存の
    /// [`Self::run_fused`] 経由（`match_rmsnorm_plan` の canonical プラン
    /// 一致限定・`mean` 化なし・`eps` なし・`weight` なし）とは別に、
    /// `fandhe_ai_autodiff::var::Var::rms_norm` が直接呼べる入口を
    /// 提供する（`docs/compat-feature-gap.md` §2.7）。
    ///
    /// **契約**: 正規化軸は常に最終軸（[`crate::ops_shape::
    /// row_norm_layout`] が `(rows, hidden)` を導出する）。`weight` を
    /// 渡す場合は shape `[hidden]` を要求する（呼び出し元
    /// `Var::rms_norm` が事前検査する）。戻り値の shape は入力 `x` と
    /// 恒等（正規化は形状を変えない）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、`Var::
    /// rms_norm` は `Unsupported` のときのみホスト参照実装
    /// （`eval::rmsnorm_rows`）へフォールバックする（それ以外のエラーは
    /// 伝播する。判定迂回経路を作らない。`.claude/rules/security.md`
    /// A08）。CPU／CUDA／Metal はいずれもこのデフォルトを既存の
    /// RMSNorm 行カーネル（`run_fused` の RMSNorm 一致経路が使うものと
    /// 同一のカーネル実体）でオーバーライドする。
    fn rmsnorm(
        &self,
        _x: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "rmsnorm: default fail-safe (no fused RMSNorm kernel available)".into(),
        ))
    }

    /// 行方向 LayerNorm（`(x − mean(x)) · rsqrt(var(x) + eps) · w + b`。
    /// `w`／`b` はそれぞれ `None` の場合は対応する演算をスキップ。
    /// 分散は biased（÷N）。イシュー #1596）の独立エントリ。[`Self::
    /// rmsnorm`] と同じ最終軸限定契約・非破壊拡張・フォールバック規律
    /// に従う（`Var::layer_norm` は `Unsupported` のときのみ
    /// `eval::layer_norm_rows` へフォールバックする）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::rmsnorm`] と同じ非破壊拡張・fail-safe。CPU／CUDA／Metal
    /// はいずれも本イシューで新設する専用カーネルでこのデフォルトを
    /// オーバーライドする（既存の融合 `run_fused` canonical プランには
    /// LayerNorm 一致経路を追加しない。LayerNorm は本エントリ経由でのみ
    /// 到達する）。
    fn layer_norm(
        &self,
        _x: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _bias: Option<&Tensor<f32>>,
        _eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm: default fail-safe (no fused LayerNorm kernel available)".into(),
        ))
    }

    /// [`Self::rmsnorm`] の逆伝播（イシュー #1950。`fandhe_ai_autodiff::
    /// grad::vjp` の `Op::RmsNorm` 分岐から呼ばれる）。
    ///
    /// `x`／`dy` は forward（[`Self::rmsnorm`]）と同じ任意 shape（呼び出し元
    /// が `contiguous()` を適用済みではあるが `[rows, hidden]` へ reshape は
    /// しない）で渡される。実装は [`Self::rmsnorm`] と同じく
    /// [`crate::ops_shape::row_norm_layout`] で `x.shape()` から
    /// `(rows, hidden)` を自ら導出する契約とする（rank 1／rank 3 以上の入力
    /// も受理する）。`weight` は forward に渡した値と同一のもの（呼び出し元が
    /// `input`／`weight` ノードを実体化し直して渡す）。
    ///
    /// 戻り値は `(dx, dw)`。`dx.shape() == x.shape()` を常に満たす。`dw` は
    /// `weight.is_some()` のときのみ `Some`（shape `[hidden]`）で、`None`
    /// のときは常に `None`（forward で乗算していない以上 `weight` への
    /// 勾配は存在しない）。`rows == 0 || hidden == 0` は `dx` が空・`dw` が
    /// （`weight` ありなら）ゼロ埋めの `[hidden]` を返す（`Self::rmsnorm`
    /// の 0 要素契約と対称）。
    ///
    /// `dw`（行方向・長軸縮約）の数値方式は `.claude/rules/coding-rust.md`
    /// 「勾配の長軸縮約の要素積は `f32` で確定してから `f64` へ昇格して
    /// 蓄積する」契約に従う（各バックエンドの実装がこれを満たす）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::mse_loss_backward`] と同じ非破壊拡張。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe とし、呼び出し元
    /// （`grad::vjp` の `Op::RmsNorm` 分岐）は `Unsupported` のときのみ
    /// 既存のホスト参照実装（`grad::rmsnorm_vjp_rows`）へフォールバックする
    /// （それ以外のエラーは伝播する。判定迂回経路を作らない。
    /// `.claude/rules/security.md` A08）。
    fn rmsnorm_backward(
        &self,
        _x: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _dy: &Tensor<f32>,
        _eps: f32,
    ) -> Result<(Tensor<f32>, Option<Tensor<f32>>), BackendError> {
        Err(BackendError::Unsupported(
            "rmsnorm_backward: default fail-safe (no fused RMSNorm backward kernel available)"
                .into(),
        ))
    }

    /// [`Self::layer_norm`] の逆伝播（イシュー #1950。`fandhe_ai_autodiff::
    /// grad::vjp` の `Op::LayerNorm` 分岐から呼ばれる）。[`Self::
    /// rmsnorm_backward`] と同じ入力契約（`x`／`dy` は forward と同じ任意
    /// shape のまま渡され、実装が [`crate::ops_shape::row_norm_layout`] で
    /// `(rows, hidden)` を自ら導出する。`weight` は forward と同一値）。
    ///
    /// `has_bias`（forward で `bias` が `Some` だったか。`weight` の有無とは
    /// 独立）は `db` を計算するかどうかを決める。`bias` の実データは backward
    /// では不要（`db = Σ_rows dy` は `bias` の値に依存しない）ため引数に
    /// 含めない。
    ///
    /// 戻り値は `(dx, dw, db)`。`dx.shape() == x.shape()` を常に満たす。
    /// `dw` は `weight.is_some()` のときのみ `Some`（shape `[hidden]`）、
    /// `db` は `has_bias` のときのみ `Some`（shape `[hidden]`）。
    /// `rows == 0 || hidden == 0` は [`Self::rmsnorm_backward`] と同じ
    /// 0 要素契約（`dx` 空・`dw`／`db` は該当時ゼロ埋め）。
    ///
    /// `dw`／`db` の数値方式は [`Self::rmsnorm_backward`] と同じ
    /// `.claude/rules/coding-rust.md` の長軸縮約契約に従う。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::rmsnorm_backward`] と同じ非破壊拡張・fail-safe・
    /// フォールバック規律（`grad::layer_norm_vjp_rows` へフォールバック）。
    fn layer_norm_backward(
        &self,
        _x: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _has_bias: bool,
        _dy: &Tensor<f32>,
        _eps: f32,
    ) -> Result<LayerNormBackwardOutput, BackendError> {
        Err(BackendError::Unsupported(
            "layer_norm_backward: default fail-safe (no fused LayerNorm backward kernel \
             available)"
                .into(),
        ))
    }

    /// BatchNorm1d／2d の train モード（バッチ統計。イシュー #1732・
    /// 親 #1608・`docs/batch-norm-ops-design.md`）。統計計算と正規化を
    /// 1 カーネルで融合し、内部の `f64` `mean`／`rstd` を `x̂` 書き出し
    /// まで保持する（[`Self::layer_norm`] と同じ理由で、統計計算と
    /// 適用を別呼び出しに分けると `mean` を `f32` へ丸めてから `x̂` を
    /// 計算することになり精度が損なわれるため、2 メソッドに分けず
    /// 1 メソッドへ集約する）。
    ///
    /// **契約**: チャネル軸は常に dim 1（[`crate::ops_shape::
    /// batch_norm_layout`] が `(n, c, spatial)` を導出。NCHW／NCL
    /// 固定）。`weight`／`bias` を渡す場合はそれぞれ独立に shape `[c]`
    /// を要求する（呼び出し元 `Var::batch_norm` が事前検査する）。
    /// `x` の `n*spatial <= 1`（チャネルごとの縮約要素数が 1 以下。
    /// unbiased 分散の `M-1` 除算で 0 除算になる）は呼び出し元が
    /// 事前に拒否する（本メソッドはその検査を前提とする）。
    ///
    /// 戻り値 [`BatchNormTrainOutput::output`] の shape は入力 `x` と
    /// 恒等。[`BatchNormTrainOutput::batch_mean`]／
    /// [`BatchNormTrainOutput::batch_var`]（biased ÷M）は shape `[c]`
    /// で、running stats 更新専用（呼び出し元 `nn::BatchNorm1d`／
    /// `BatchNorm2d` が unbiased 化して合成する）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::layer_norm`] と同じ非破壊拡張・fail-safe。`Var::
    /// batch_norm`／`batch_norm_with_batch_stats` は `Unsupported` の
    /// ときのみホスト参照実装（`eval::batch_norm_train_channels`）へ
    /// フォールバックする（それ以外のエラーは伝播する。判定迂回経路を
    /// 作らない。`.claude/rules/security.md` A08）。
    fn batch_norm_train(
        &self,
        _x: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _bias: Option<&Tensor<f32>>,
        _eps: f32,
    ) -> Result<BatchNormTrainOutput, BackendError> {
        Err(BackendError::Unsupported(
            "batch_norm_train: default fail-safe (no fused BatchNorm train kernel available)"
                .into(),
        ))
    }

    /// BatchNorm1d／2d の eval モード（固定統計。イシュー #1732・親
    /// #1608）。[`Self::batch_norm_train`] と同じチャネル軸契約だが、
    /// `mean`／`var` は呼び出し元（`nn::BatchNorm1d`／`BatchNorm2d`）が
    /// 保持する running stats（shape `[c]` の `f32`）をそのまま渡す
    /// （train のようにバッチから統計を計算しない）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::batch_norm_train`] と同じ非破壊拡張・fail-safe。`Var::
    /// batch_norm_infer` は `Unsupported` のときのみホスト参照実装
    /// （`eval::batch_norm_infer_channels`）へフォールバックする。
    fn batch_norm_infer(
        &self,
        _x: &Tensor<f32>,
        _mean: &Tensor<f32>,
        _var: &Tensor<f32>,
        _weight: Option<&Tensor<f32>>,
        _bias: Option<&Tensor<f32>>,
        _eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "batch_norm_infer: default fail-safe (no fused BatchNorm infer kernel available)"
                .into(),
        ))
    }

    /// LSTM セルの pointwise 段（イシュー #1647・設計 `docs/autodiff-
    /// rnn-cell-tape-design.md` 決定 1・決定 1b・決定 5）。融合 GEMM
    /// `pre = x·W_ih + b_ih + h_prev·W_hh + b_hh`（`[B,4H]`。列ブロック
    /// 順 `i,f,g,o`）を受け取り、4 ゲートの活性化・セル状態更新・隠れ
    /// 状態を 1 呼び出しで計算する。
    ///
    /// `pre` は `[B, 4H]`（`H` は `c_prev` の列数から導出）、`c_prev` は
    /// `[B, H]`。戻り値 `gates` は活性化後の `i,f,g,o`（`[B, 4H]`。
    /// `Op::LstmCell`／`Op::LstmHidden` の VJP が backward で読む
    /// payload そのもの）、`c` は新セル状態 `[B, H]`、`h` は新隠れ状態
    /// `[B, H]`。
    ///
    /// `c = f·c_prev + i·g`（FMA 契約統一・`.claude/rules/coding-rust.md`）、
    /// `h = o·tanh(c)`。
    ///
    /// `fandhe_ai_autodiff::var::Var::lstm_cell` から呼ばれ、
    /// [`BackendError::Unsupported`] のときのみホスト参照実装
    /// （`fandhe_ai_autodiff::eval::lstm_pointwise`）へフォールバックする
    /// （A08。判定迂回経路を作らない）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::gemm_bias_act`] と同じ非破壊拡張パターン。既定は
    /// [`BackendError::Unsupported`] を返す fail-safe。CPU／CUDA／Metal
    /// の各実装がこのデフォルトをオーバーライドする。
    fn lstm_pointwise(
        &self,
        _pre: &Tensor<f32>,
        _c_prev: &Tensor<f32>,
    ) -> Result<LstmPointwiseOutput, BackendError> {
        Err(BackendError::Unsupported(
            "lstm_pointwise: default fail-safe (no fused LSTM pointwise kernel available)".into(),
        ))
    }

    /// `Op::LstmHidden` の VJP 補助（決定 1b・決定 1b 追記）。`c`
    /// （現在のセル状態）・`gate_o`（forward 記録済みの o ゲート値）・
    /// `dh`（上流勾配）から、o ゲートの pre-activation 勾配
    /// `d_pre_o = dh·tanh(c)·o·(1−o)` と、`cell`（`Op::LstmCell`）へ
    /// 伝播するセル状態勾配 `dc = dh·o·(1−tanh(c)²)` を計算する。
    ///
    /// `c`／`gate_o`／`dh` はいずれも `[B, H]`。戻り値 `(d_pre_o, dc)`
    /// も `[B, H]`。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::lstm_pointwise`] と同じ fail-safe パターン。
    fn lstm_hidden_backward(
        &self,
        _c: &Tensor<f32>,
        _gate_o: &Tensor<f32>,
        _dh: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        Err(BackendError::Unsupported(
            "lstm_hidden_backward: default fail-safe (no fused LSTM hidden backward kernel available)"
                .into(),
        ))
    }

    /// `Op::LstmCell` の VJP 補助（決定 1b）。forward 記録済みの
    /// `gates_ifg`（`i,f,g` の活性化後値。`[B, 3H]`）・`c_prev`
    /// （`[B, H]`）・上流のセル状態勾配 `dc`（`[B, H]`。`Op::LstmHidden`
    /// からの寄与と次 step の `dc_prev` の fan-in 合算済み）から、
    /// `i,f,g` 3 ゲートの pre-activation 勾配 `d_pre_ifg`（`[B, 3H]`）と
    /// 前セル状態への勾配 `dc_prev = dc·f`（`[B, H]`）を計算する。
    ///
    /// `d_pre_i = dc·g·i·(1−i)`、`d_pre_f = dc·c_prev·f·(1−f)`、
    /// `d_pre_g = dc·i·(1−g²)`。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::lstm_pointwise`] と同じ fail-safe パターン。
    fn lstm_cell_backward(
        &self,
        _gates_ifg: &Tensor<f32>,
        _c_prev: &Tensor<f32>,
        _dc: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        Err(BackendError::Unsupported(
            "lstm_cell_backward: default fail-safe (no fused LSTM cell backward kernel available)"
                .into(),
        ))
    }

    /// GRU セルの pointwise 段（決定 1c・決定 5。`reset_after=True`
    /// 規約）。`pre_i = x·W_ih + b_ih`・`pre_h = h_prev·W_hh + b_hh`
    /// （いずれも `[B, 3H]`。列ブロック順 `r,z,n`）と前隠れ状態
    /// `h_prev`（`[B, H]`）を受け取り、`r,z` ゲート・`n`（新候補）・
    /// 新隠れ状態を計算する。
    ///
    /// `r = σ(pre_i_r + pre_h_r)`、`z = σ(pre_i_z + pre_h_z)`、
    /// `q = pre_h_n`（decision 1c: GEMM 再計算を避けるため payload に
    /// 保持する再帰側アフィン値）、`n = tanh(r·q + pre_i_n)`、
    /// `h = z·h_prev + (1−z)·n`。
    ///
    /// 戻り値 `gates` は活性化後の `r,z,n`（`[B, 3H]`）、`q` は再帰側
    /// アフィン値（`[B, H]`。決定 1c）、`h` は新隠れ状態（`[B, H]`）。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::lstm_pointwise`] と同じ fail-safe パターン。
    fn gru_pointwise(
        &self,
        _pre_i: &Tensor<f32>,
        _pre_h: &Tensor<f32>,
        _h_prev: &Tensor<f32>,
    ) -> Result<GruPointwiseOutput, BackendError> {
        Err(BackendError::Unsupported(
            "gru_pointwise: default fail-safe (no fused GRU pointwise kernel available)".into(),
        ))
    }

    /// `Op::GruCell` の VJP 補助。forward 記録済みの `gates_rzn`
    /// （`[B, 3H]`）・`q`（決定 1c の再帰側アフィン値。`[B, H]`）・
    /// `h_prev`（`[B, H]`）・上流勾配 `dh`（`[B, H]`）から、`W_ih` 側
    /// pre-activation 勾配 `d_pre_i`（`[B, 3H]`）・`W_hh` 側
    /// pre-activation 勾配 `d_pre_h`（`[B, 3H]`）・`h_prev` への直接
    /// 勾配 `dh_prev_direct = dh·z`（`[B, H]`）を計算する。
    ///
    /// `dn = dh·(1−z)`、`dz = dh·(h_prev−n)`、`d_pre_n = dn·(1−n²)`、
    /// `dr = d_pre_n·q`、`d_pre_r = dr·r·(1−r)`、
    /// `d_pre_z = dz·z·(1−z)`。`d_pre_i = [d_pre_r, d_pre_z, d_pre_n]`、
    /// `d_pre_h = [d_pre_r, d_pre_z, d_pre_n·r]`（`n` の `q` に対する
    /// 偏微分が `r` であるため、`W_hh` 側の n 列ブロックのみ追加で `r`
    /// を乗じる）。呼び出し元（`grad::vjp`）は `d_pre_h` を用いて
    /// `dh_prev = dh_prev_direct + d_pre_h·W_hhᵀ` を合成する。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::lstm_pointwise`] と同じ fail-safe パターン。
    fn gru_backward(
        &self,
        _gates_rzn: &Tensor<f32>,
        _q: &Tensor<f32>,
        _h_prev: &Tensor<f32>,
        _dh: &Tensor<f32>,
    ) -> Result<GruBackwardOutput, BackendError> {
        Err(BackendError::Unsupported(
            "gru_backward: default fail-safe (no fused GRU backward kernel available)".into(),
        ))
    }

    /// `A^{-1}`（`A: [n,n]`）。イシュー #1621・`docs/autodiff-linalg-design.md`。
    ///
    /// # デフォルト実装
    /// `gemm_checksum` と同じ非破壊拡張パターン。既定は
    /// [`BackendError::Unsupported`]（GPU バックエンドは本イシュー時点で
    /// 未実装。CUDA の LU 系は #2674 で内部 opt-in ゲート〈既定 OFF〉の背後に追加され #3135 で
    /// ゲート ON 時に実カーネルを起動する（ゲート OFF の既定では `Unsupported`）。Metal の LU 系は #2676 で内部 opt-in ゲート〈既定 OFF〉の
    /// 背後に追加され、既定では `Unsupported` のまま。`fandhe_ai_autodiff::var::Var::inv` がこの `Unsupported`
    /// のみをホスト参照実装 `eval::linalg::inv` へフォールバックし、
    /// それ以外のエラー〈特異行列の `InvalidArgument` 等〉は伝播する）。
    /// `A` が特異（ピボットが厳密 0）の場合は `BackendError::
    /// InvalidArgument` を返す契約とする。
    fn linalg_inv(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_inv: default fail-safe (no device-side linear-algebra kernel available)".into(),
        ))
    }

    /// `A X = B` を解く（`A: [n,n]`・`B: [n,k]` → `X: [n,k]`）。
    /// イシュー #1621。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    /// `A` が特異の場合は [`BackendError::InvalidArgument`]。
    fn linalg_solve(
        &self,
        _a: &Tensor<f32>,
        _b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_solve: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// `det(A)`（`A: [n,n]` → スカラー `[]`）。イシュー #1621。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    /// 特異行列は `0.0` を返す（`torch.linalg.det` と同じくエラーに
    /// しない。設計文書 §3.5「エラー分類」）。
    fn linalg_det(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_det: default fail-safe (no device-side linear-algebra kernel available)".into(),
        ))
    }

    /// Cholesky 分解（`A: [n,n]`〈対称正定値。下三角のみ読む〉→
    /// `L: [n,n]`〈下三角、`A = L Lᵀ`〉）。イシュー #1621。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約
    /// （CUDA は #2675・Metal は #2676 で LU 系と同じ内部 opt-in ゲート〈既定 OFF〉の
    /// 背後に追加。既定では `Unsupported` のまま）。
    /// 非正定値（対角が非有限または非正）の場合は
    /// [`BackendError::InvalidArgument`]。
    fn linalg_cholesky(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_cholesky: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// reduced QR 分解（`A: [m,n]` → [`QrFactors`]）。イシュー #1621。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約
    /// （CUDA は #2675・Metal は #2676 で内部 opt-in ゲート〈既定 OFF〉の背後に追加）。
    fn linalg_qr(&self, _a: &Tensor<f32>) -> Result<QrFactors, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_qr: default fail-safe (no device-side linear-algebra kernel available)".into(),
        ))
    }

    /// reduced SVD（`A: [m,n]` → [`SvdFactors`]）。イシュー #1621。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    /// 反復が収束しない場合は [`BackendError::InvalidArgument`]。
    fn linalg_svd(&self, _a: &Tensor<f32>) -> Result<SvdFactors, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_svd: default fail-safe (no device-side linear-algebra kernel available)".into(),
        ))
    }

    /// 行列ノルム（`A: [m,n]`・`ord` → スカラー `[]`）。イシュー #1621。
    /// `ord` が [`MatrixNormOrd::Nuc`]／[`MatrixNormOrd::Spectral`] の
    /// 場合、実装内部で特異値分解を用いてよい（`Var` 側で `svd` ノードを
    /// 別途合成しない。設計文書 §3.2）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn linalg_matrix_norm(
        &self,
        _a: &Tensor<f32>,
        _ord: MatrixNormOrd,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_matrix_norm: default fail-safe (no device-side linear-algebra kernel \
             available)"
                .into(),
        ))
    }

    /// 対称固有値分解（`A: [n,n]`〈対称。下三角のみ読む〉→
    /// [`EighFactors`]）。イシュー #2150・`docs/autodiff-linalg-ops-
    /// decision.md`。`torch.linalg.eigh(UPLO='L')` 相当。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約
    /// （`fandhe_ai_autodiff::linalg_ops::eigh` がこの `Unsupported` のみを
    /// ホスト参照実装 `eval::linalg::eigh` へフォールバックする。CUDA は
    /// #2675 で内部 opt-in ゲート〈既定 OFF〉の背後にオーバーライドを追加）。巡回
    /// Jacobi 法が反復上限内に収束しない場合は
    /// [`BackendError::InvalidArgument`] を返す契約とする。
    fn linalg_eigh(&self, _a: &Tensor<f32>) -> Result<EighFactors, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_eigh: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// 符号付き log 行列式（`A: [n,n]` → [`SlogdetFactors`]）。イシュー
    /// #2150。`torch.linalg.slogdet` 相当。特異行列は `(sign=0,
    /// logabsdet=-inf)`（エラーにしない。`eval::linalg::slogdet` doc
    /// 参照）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn linalg_slogdet(&self, _a: &Tensor<f32>) -> Result<SlogdetFactors, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_slogdet: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// Moore–Penrose 擬似逆行列（`A: [m,n]` → `[n,m]`）。イシュー #2150。
    /// `torch.linalg.pinv` 相当。`rcond`（`None` は
    /// `max(m,n)・f32::EPSILON`。`Var::norm` 等と同じ「アルゴリズムの
    /// 引数であり REQ-2 の tolerance ではない」契約）を下回る特異値は
    /// 0 として扱う。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn linalg_pinv(
        &self,
        _a: &Tensor<f32>,
        _rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_pinv: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// 最小二乗解（`A: [m,n]`・`B: [m,k]` → `X: [n,k]`）。イシュー #2150。
    /// `torch.linalg.lstsq` 相当（rank 落ち・非正方でも `A⁺ B`
    /// 〈最小ノルム解〉を返す。PyTorch 既定 driver の residuals／rank／
    /// singular_values は返さない。`docs/autodiff-linalg-ops-decision.md`
    /// §8「対象外」）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn linalg_lstsq(
        &self,
        _a: &Tensor<f32>,
        _b: &Tensor<f32>,
        _rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_lstsq: default fail-safe (no device-side linear-algebra kernel available)"
                .into(),
        ))
    }

    /// 行列のランク（`A: [m,n]` → スカラー `[]`。値は非負整数を表す
    /// `f32`）。イシュー #2150。`torch.linalg.matrix_rank` 相当（`rcond`
    /// を上回る特異値の個数）。非微分（勾配は明示ゼロ。`Op::OneHot` と
    /// 同型）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn linalg_matrix_rank(
        &self,
        _a: &Tensor<f32>,
        _rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "linalg_matrix_rank: default fail-safe (no device-side linear-algebra kernel \
             available)"
                .into(),
        ))
    }

    /// 実数 FFT（`input: [..., L, ...]` → `[..., n/2+1, ..., 2]`。末尾
    /// 次元 2 は `(re, im)`。イシュー #2631・`docs/autodiff-fft-ops-
    /// decision.md`）。`torch.fft.rfft` 相当。`n`・`dim` は
    /// `fft::rfft_layout` で**解決済み**の値（`n >= 1`・`dim < rank`）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    /// `fandhe_ai_autodiff::fft_ops::rfft` は `Unsupported` のときだけ
    /// ホスト参照実装 [`crate::fft::rfft_host`] へフォールバックし、それ以外
    /// のエラーは伝播する。実装側も `fft::rfft_layout` で形状を再検査する
    /// （fail-closed）。
    fn fft_rfft(
        &self,
        _input: &Tensor<f32>,
        _n: usize,
        _dim: usize,
        _norm: crate::fft::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_rfft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 実数逆 FFT（`input: [..., m, ..., 2]` → 実 `[..., n, ...]`。イシュー
    /// #2631）。`torch.fft.irfft` 相当。`n`・`dim` は `fft::irfft_layout` で
    /// 解決済みの値（`dim` は複素軸を除いた実軸の添字）。
    ///
    /// # デフォルト実装
    /// [`Self::fft_rfft`] と同じ非破壊拡張・フォールバック契約。
    fn fft_irfft(
        &self,
        _input: &Tensor<f32>,
        _n: usize,
        _dim: usize,
        _norm: crate::fft::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_irfft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 複素 FFT（`input: [..., L, ..., 2]` → `[..., n, ..., 2]`。末尾次元 2 は
    /// `(re, im)`。イシュー #2632）。`torch.fft.fft` 相当。`n`・`dim` は
    /// `fft::fft_layout` で解決済みの値（`dim` は複素軸を除いた実軸の添字）。
    ///
    /// # デフォルト実装
    /// [`Self::fft_rfft`] と同じ非破壊拡張・フォールバック契約
    /// （`Unsupported` のときだけホスト参照実装へフォールバックする）。
    fn fft_fft(
        &self,
        _input: &Tensor<f32>,
        _n: usize,
        _dim: usize,
        _norm: crate::fft::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_fft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 複素逆 FFT（`input: [..., L, ..., 2]` → `[..., n, ..., 2]`。イシュー
    /// #2632）。`torch.fft.ifft` 相当。[`Self::fft_fft`] と同じ契約。
    fn fft_ifft(
        &self,
        _input: &Tensor<f32>,
        _n: usize,
        _dim: usize,
        _norm: crate::fft::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_ifft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 短時間フーリエ変換（`input: [L]`／`[B, L]` → `[N, T, 2]`／`[B, N, T, 2]`。
    /// イシュー #2633）。`torch.stft`（`return_complex=True` の
    /// `view_as_real`）相当。`window` は `fft::stft_window` で解決済みの長さ
    /// `n_fft` の実効窓、`params` は `fft::StftParams`（検査済み）。
    ///
    /// # デフォルト実装
    /// [`Self::fft_rfft`] と同じ非破壊拡張・フォールバック契約
    /// （`Unsupported` のときだけホスト参照実装 `fft::stft_host` へフォールバックする）。
    fn fft_stft(
        &self,
        _input: &Tensor<f32>,
        _window: &Tensor<f32>,
        _params: &crate::fft::StftParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_stft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 逆短時間フーリエ変換（`input: [N, T, 2]`／`[B, N, T, 2]` → 実
    /// `[L_out]`／`[B, L_out]`。イシュー #2633）。`torch.istft` 相当。
    /// `window` は解決済みの実効窓（長さ `n_fft`）。NOLA 検査
    /// （`fft::istft_check_nola`）は呼び出し側が事前に済ませるが、実装側も
    /// 共有カーネルを通すことで迂回できない。
    ///
    /// # デフォルト実装
    /// [`Self::fft_stft`] と同じ契約。
    fn fft_istft(
        &self,
        _input: &Tensor<f32>,
        _window: &Tensor<f32>,
        _params: &crate::fft::IstftParams,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "fft_istft: default fail-safe (no device-side FFT kernel available)".into(),
        ))
    }

    /// 分散（`Var: [.., dim_len, ..] → reduce_out_shape(dim)`。イシュー
    /// #1723。`torch.var(dim, correction)`／`tf.math.reduce_variance`
    /// 相当）。`dim=None` は全要素縮約（スカラー出力）。`correction`
    /// （`0` = 母分散・`1` = 不偏分散。`torch.var` の `correction`
    /// 引数と同じ意味）。
    ///
    /// # 数値契約
    /// [`Self::sum`]（`.claude/rules/coding-rust.md`「正規化統計・勾配の
    /// 長軸縮約は `f64` アキュムレータで統一する」契約）と同じく、
    /// 縮約対象の各要素を `f64` へ昇格してから平均・二乗和を計算し、
    /// **最後に 1 回だけ** `f32` へ downcast する。
    ///
    /// # エラー契約
    /// 縮約対象の要素数 `n`（`dim=Some(axis)` は `shape[axis]`・
    /// `dim=None` は全要素数）が `0` の場合、または `n <= correction`
    /// （自由度が非正になり `NaN`／`inf` を黙って返してしまう。PyTorch
    /// は `NaN`／`inf` をそのまま返す点と意図的に異なる安全側の判断）
    /// の場合は [`BackendError::InvalidArgument`] を返す。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn var(
        &self,
        _a: &Tensor<f32>,
        _dim: Option<usize>,
        _correction: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "var: default fail-safe (no device-side reduction kernel available)".into(),
        ))
    }

    /// ベクトルノルム（`ord` は [`VectorNormOrd`]。イシュー #1723。
    /// `torch.norm`／`tf.norm` の L1／L2 相当）。`dim=None` は全要素
    /// 縮約（スカラー出力）。
    ///
    /// # 数値契約
    /// [`Self::var`] と同じ `f64` 二段計算契約（要素を `f64` へ昇格して
    /// から縮約し、最後に 1 回だけ `f32` へ downcast する）。
    ///
    /// # エラー契約
    /// 縮約対象の要素数が `0` の場合は [`BackendError::InvalidArgument`]
    /// を返す（`L1`／`L2` いずれも空縮約は数学的には単位元 `0.0` を
    /// 持つが、[`Self::var`] と対称な「空縮約は明示エラー」の方針を
    /// 揃える。実装計画 §3.3）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn vector_norm(
        &self,
        _a: &Tensor<f32>,
        _ord: VectorNormOrd,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "vector_norm: default fail-safe (no device-side reduction kernel available)".into(),
        ))
    }

    /// log-sum-exp（`torch.logsumexp(dim)` 相当。イシュー #2147・
    /// 親 #2131「5-B 演算」）。`dim=None` は全要素縮約（スカラー出力）。
    /// `sum`／`exp`／`log` の素朴な合成は `max.detach → sub → exp → sum
    /// → log → add` の経路で全要素が `-inf`（または `+inf` を含む）
    /// lane で `NaN` を生むため、`autodiff` クレートの `Var::sum` 等の
    /// 合成ではなく専用のデバイス側カーネル余地を持つメソッドとして独立させる
    /// （`docs/autodiff-reduce-ops-decision.md` §2.4）。
    ///
    /// # 数値契約
    /// [`Self::var`] と同じ `f64` 二段計算契約: 縮約対象を `f64` の
    /// `m = max(x)`（非有限なら `m` を `0` に置き換える安定化シフト）で
    /// シフトしてから `Σ exp(x_i − m)` を `f64` で蓄積し、
    /// `ln(acc) + m` を計算して最後に 1 回だけ `f32` へ downcast する。
    /// `NaN` 入力はそのまま伝播する。
    ///
    /// # エラー契約
    /// 縮約対象の要素数が `0` の場合は [`BackendError::InvalidArgument`]
    /// を返す（`-inf` を黙って返さない安全側の判断。[`Self::var`] と
    /// 同じ方針）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn logsumexp(
        &self,
        _a: &Tensor<f32>,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "logsumexp: default fail-safe (no device-side reduction kernel available)".into(),
        ))
    }

    /// p-ノルム（`torch.linalg.vector_norm(ord=p)` 相当。イシュー
    /// #2147・親 #2131）。`dim=None` は全要素縮約（スカラー出力）。
    /// `p` は呼び出し元（`autodiff` クレートの `Var` 側の入口）が有限かつ正で
    /// あることを検証済みの前提（本メソッド自体は `p` を検査しない。
    /// `docs/autodiff-reduce-ops-decision.md` §2.5「`p` の検証」）。
    ///
    /// # 数値契約
    /// [`Self::vector_norm`] と同じ `f64` 二段計算契約だが、overflow を
    /// 避けるためスケール形（`mx = max|x_i|` を括り出し、`norm = mx ·
    /// (Σ (|x_i|/mx)^p)^(1/p)` を `f64` で計算）を用いる。`mx == 0` の
    /// lane は `0.0`、`mx` が `inf` の lane は `inf`、`NaN` はそのまま
    /// 伝播する。最後に 1 回だけ `f32` へ downcast する。
    ///
    /// # エラー契約
    /// 縮約対象の要素数が `0` の場合は [`BackendError::InvalidArgument`]
    /// を返す（[`Self::vector_norm`] と同じ方針）。
    ///
    /// # デフォルト実装
    /// [`Self::linalg_inv`] と同じ非破壊拡張・フォールバック契約。
    fn vector_norm_p(
        &self,
        _a: &Tensor<f32>,
        _p: f32,
        _dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "vector_norm_p: default fail-safe (no device-side reduction kernel available)".into(),
        ))
    }
}

/// [`BackendOps::argmax_rows_device_tracked`] が出力する `f32` のクラス添字が整数を損失なく表せる最大の
/// クラス数 `C`（2^24。`f32` の仮数部 24 bit）。超えるときは各バックエンドが書き込み前に
/// [`BackendError::InvalidArgument`] を返す（イシュー #4376）。
pub const ARGMAX_ROWS_MAX_CLASSES: usize = 1 << 24;

/// [`BackendOps::argmax_rows_device_tracked`] の全バックエンド共通の形状検査（イシュー #4376）。
/// `logits_shape` が `[m, C]` なら `(m, C)` を返す。rank 2 以外は [`BackendError::ShapeMismatch`]・
/// `m == 0` または `C == 0` は [`BackendError::Unsupported`]・`C` が [`ARGMAX_ROWS_MAX_CLASSES`] 超は
/// [`BackendError::InvalidArgument`]（出力の `f32` 添字が丸められるため）。デバイス一致の検査は呼び出し元が
/// 先に行う。
pub fn argmax_rows_plan(logits_shape: &[usize]) -> Result<(usize, usize), BackendError> {
    let [m, c] = logits_shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: logits_shape.len(),
        }));
    };
    let (m, c) = (*m, *c);
    if m == 0 || c == 0 {
        return Err(BackendError::Unsupported(
            "argmax_rows_device_tracked: empty shape (m == 0 or C == 0) is unsupported".to_string(),
        ));
    }
    if c > ARGMAX_ROWS_MAX_CLASSES {
        return Err(BackendError::InvalidArgument(format!(
            "argmax_rows_device_tracked: C must be <= {ARGMAX_ROWS_MAX_CLASSES} so that f32 \
             class indices are exact (C = {c})"
        )));
    }
    Ok((m, c))
}

/// `default_gemm_batched`（CUDA／Metal が経由する既定合成実装）と
/// `crates/backend-cpu::CpuBackendOps::gemm_batched`（専用オーバーライド
/// 実装）が共有する、バッチ GEMM 出力バッファの要素数を確保前に検証する
/// ヘルパー（PR #1810 codex-review P1 是正・イシュー #1715）。
///
/// `batch_len * m * n` の素朴な乗算は、結果が `usize` の範囲を超える
/// 巨大なバッチ次元では debug ビルドで overflow-checks によりパニック
/// し、release ビルドでは静かにラップして誤ったバッファサイズを生む
/// （本番経路 panic／未定義挙動禁止規約 `.claude/rules/coding-rust.md`
/// に反する）。加えて要素数が `usize` の範囲に収まっても `f32` 要素込み
/// のバイトサイズが `Vec` の allocation 上限（`isize::MAX` バイト）を
/// 超えると `Vec::with_capacity` が capacity overflow でパニックする
/// （`crate::tensor::checked_numel_for` と同じ理由だが、同関数は
/// `pub(crate)` でクレート外〈`backend-cpu` 等〉から呼べないため、本関数
/// を新設して両者が共有する単一情報源とする）。`ShapeError::
/// ElementCountOverflow` は両方のケースを表す型付きエラーとして
/// `checked_numel_for` と同じ規約で再利用する。
pub fn checked_gemm_batched_output_len(
    batch_len: usize,
    m: usize,
    n: usize,
) -> Result<usize, ShapeError> {
    let mn = m.checked_mul(n).ok_or(ShapeError::ElementCountOverflow)?;
    let total = batch_len
        .checked_mul(mn)
        .ok_or(ShapeError::ElementCountOverflow)?;
    let bytes = total
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(ShapeError::ElementCountOverflow)?;
    if bytes > isize::MAX as usize {
        return Err(ShapeError::ElementCountOverflow);
    }
    Ok(total)
}

/// [`BackendOps::gemm_batched`] の既定合成実装（`default_gemm_batched`
/// を `BatchedGemmKind::Standard` で呼ぶ薄いラッパー）を、
/// [`BackendOps::gemm_batched`] をオーバーライド済みのバックエンドから
/// でも明示的に呼べるようにする公開入口（イシュー #1716）。
///
/// `default_gemm_batched`・`BatchedGemmKind` 自体は private のため、
/// `crates/backend-cuda` のように精度モード（TF32 opt-in）ごとに経路を
/// 分岐する必要があるオーバーライドは、この関数を経由して「既定合成
/// （per-batch `T::gemm` 呼び出し）」へ明示的に戻す。**一般利用の公開
/// API ではない**（バックエンドオーバーライド実装、および実機 bit 同一
/// テストのオラクルからの利用を想定した internal-facing な公開関数。
/// `docs/compat-api-scope.md` の対象外）。
///
/// 挙動は [`BackendOps::gemm_batched`] の既定実装のドキュメンテーション
/// コメントと同一（rank 2 は `T::gemm` へ直接委譲・rank≥3 は正規化＋
/// バッチループ）。
pub fn gemm_batched_via_per_batch_gemm<T: BackendOps + ?Sized>(
    ops: &T,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
) -> Result<Tensor<f32>, BackendError> {
    default_gemm_batched(ops, a, b, BatchedGemmKind::Standard)
}

/// [`gemm_batched_via_per_batch_gemm`] の `T::gemm_fp32_strict` 版
/// （[`BackendOps::gemm_batched_fp32_strict`] の既定合成実装。イシュー
/// #1716）。位置づけ・公開範囲の注意は上記と同一。
pub fn gemm_batched_via_per_batch_gemm_fp32_strict<T: BackendOps + ?Sized>(
    ops: &T,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
) -> Result<Tensor<f32>, BackendError> {
    default_gemm_batched(ops, a, b, BatchedGemmKind::Fp32Strict)
}

/// [`BackendOps::gemm_batched`]／[`BackendOps::gemm_batched_fp32_strict`]
/// の既定合成実装が各バッチにどちらの 2 次元カーネルへ委譲するかを表す
/// （イシュー #1715）。
enum BatchedGemmKind {
    /// [`BackendOps::gemm`] へ委譲する。
    Standard,
    /// [`BackendOps::gemm_fp32_strict`] へ委譲する。
    Fp32Strict,
}

/// [`BackendOps::gemm_batched`]／[`BackendOps::gemm_batched_fp32_strict`]
/// の既定合成実装本体（イシュー #1715）。`ops` の 2 次元カーネル
/// （`kind` で選択）をバッチループで呼び出す形で汎用にバッチ行列積を
/// 実現する。CUDA／Metal の専用バッチカーネル（後続イシュー）は
/// このデフォルトメソッドをオーバーライドして本関数を経由しなくなる。
fn default_gemm_batched<T: BackendOps + ?Sized>(
    ops: &T,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    kind: BatchedGemmKind,
) -> Result<Tensor<f32>, BackendError> {
    let plan = crate::ops_shape::batched_matmul_plan(a.shape(), b.shape())
        .map_err(BackendError::ShapeMismatch)?;

    let dispatch = |x: &Tensor<f32>, y: &Tensor<f32>| match kind {
        BatchedGemmKind::Standard => ops.gemm(x, y),
        BatchedGemmKind::Fp32Strict => ops.gemm_fp32_strict(x, y),
    };

    // rank 2 同士（`plan.batch_shape` が空）は 2 次元カーネルへ直接
    // 委譲する。バッチをほどく正規化・ループを経由しないため、
    // rank 2 入力に対しては `gemm`/`gemm_fp32_strict` 単体呼び出しと
    // bit 完全一致することが構造的に保証される。
    if plan.batch_shape().is_empty() {
        return dispatch(a, b);
    }

    let m = plan.m();
    let k = plan.k();
    let n = plan.n();
    let batch_len: usize = plan.batch_shape().iter().product();

    // 出力バッファ（`out_data`）を確保する前に、出力全体の shape
    // （`plan.out_shape()` == `batch_shape ++ [m, n]`）が
    // `Vec::<f32>::with_capacity` の allocation 上限（バイトサイズが
    // `isize::MAX` 以内）に収まるか検査する（PR #1810 codex-review
    // P1 是正）。`plan` 構築時の `checked_numel`（`ops_shape.rs`）は
    // 要素数積が `usize` の範囲に収まるかしか見ないため、要素数積は
    // 収まるがバイトサイズは超える shape（例えば batch 次元が
    // `isize::MAX as usize / 4 + 1` で m = n = 1）を通過させてしまい、
    // 後続の `Vec::with_capacity(batch_len * m * n)` が capacity
    // overflow で panic する（本番経路 panic 禁止方針
    // `.claude/rules/coding-rust.md` に反する）。
    checked_numel_for::<f32>(&plan.out_shape()).map_err(BackendError::ShapeMismatch)?;

    // 出力要素数を確保前に検証する（PR #1810 codex-review P1 是正）。
    // 以前は `Vec::with_capacity(batch_len * m * n)` を素朴な乗算で
    // 呼んでいたため、`batch_len * m * n` が `usize` の範囲を超える
    // 巨大なバッチ次元では debug ビルドで overflow-checks によりパニック
    // し、release ビルドでは静かにラップして誤ったバッファサイズを生む
    // （本番経路 panic／未定義挙動禁止規約 `.claude/rules/coding-rust.md`
    // に反する）。加えて要素数が `usize` の範囲に収まっても `f32` 要素
    // 込みのバイトサイズが `Vec` の allocation 上限（`isize::MAX`
    // バイト）を超えると `Vec::with_capacity` が capacity overflow で
    // パニックする（`crate::tensor::checked_numel_for` と同じ理由。
    // 同関数は `pub(crate)` でクレート外〈`backend-cpu` 等〉から呼べない
    // ため、[`checked_gemm_batched_output_len`] を新設して両者が共有する
    // 単一情報源とする）。
    let total =
        checked_gemm_batched_output_len(batch_len, m, n).map_err(BackendError::ShapeMismatch)?;
    // 出力要素数が 0（`m == 0` または `n == 0`）なら結果は空テンソルで
    // 確定するため、バッチループへ入らずに返す。空の `k`／`m` 軸を持つ
    // 入力は実データなしで巨大な `batch_len`（例: `isize::MAX / 4 + 1`）
    // を構成できるので、no-op GEMM を `batch_len` 回繰り返すと実質
    // ハングする（PR #1810 Cursor Bugbot Medium 是正）。
    // 出力要素数の検査と 0 判定はオペランドの正規化（broadcast の
    // 実体化）より前に置く（PR #1810 codex-review P2 是正）。空の結果
    // に対して巨大な入力コピー（例: a = [1, 1, 1]・b = [B, 1, 0] で
    // a を B 要素へ実体化）を行わないため。
    if total == 0 {
        return Tensor::new(Vec::new(), &plan.out_shape()).map_err(BackendError::ShapeMismatch);
    }

    // 各オペランドを `[B, m, k]`／`[B, k, n]` の contiguous 3 次元へ
    // 正規化する（`docs/compat-api-scope.md` §1.2 実装記録・イシュー
    // #1715 実装計画 §2.2 の「正規化規則」）。
    let a_norm = normalize_batched_operand(a, plan.batch_shape(), m, k)?;
    let b_norm = normalize_batched_operand(b, plan.batch_shape(), k, n)?;

    let mut out_data: Vec<f32> = Vec::with_capacity(total);
    for i in 0..batch_len {
        let a_i = a_norm
            .narrow(0, i, 1)
            .and_then(|t| t.reshape(&[m, k]))
            .map_err(BackendError::ShapeMismatch)?;
        let b_i = b_norm
            .narrow(0, i, 1)
            .and_then(|t| t.reshape(&[k, n]))
            .map_err(BackendError::ShapeMismatch)?;
        let c_i = dispatch(&a_i, &b_i)?;
        // `gemm`/`gemm_fp32_strict` は shape `[m, n]` の新規確保
        // テンソルを返す契約（既存 2 次元カーネル入口の契約そのもの）
        // であり、常に contiguous のため `as_slice` は必ず `Some` を
        // 返す。`None`（契約違反）は fail-closed で拒否する。
        let c_slice = c_i.as_slice().ok_or_else(|| {
            BackendError::InvalidArgument(
                "gemm_batched: per-batch gemm returned a non-contiguous tensor \
                 (contract violation)"
                    .into(),
            )
        })?;
        out_data.extend_from_slice(c_slice);
    }

    let out_shape = plan.out_shape();
    Tensor::new(out_data, &out_shape).map_err(BackendError::ShapeMismatch)
}

/// `default_gemm_batched` が呼ぶ、オペランドをバッチ次元付き
/// contiguous 3 次元 `[B, rows, cols]` へ正規化するヘルパー
/// （イシュー #1715）。`pub` にして `crates/backend-cpu` の
/// `CpuBackendOps::gemm_batched` オーバーライドからも再利用できるように
/// する（既定合成実装と同じ正規化規則を 2 重管理しない）。呼び出し元
/// （同上）はいずれも `batched_matmul_plan`（`ops_shape.rs`）が
/// 検査済みの rank≥2 shape から `[m, k]`/`[k, n]` を渡すが、本関数は
/// `pub` 公開面であり呼び出し元の契約に依存せず自前で rank を検証する
/// （PR #1810 codex-review 指摘。rank<2 のテンソルを渡すと
/// `operand_rank - 2` が `usize` 減算アンダーフローし、デバッグビルドでは
/// panic・リリースビルドでは範囲外スライス参照になる。
/// `.claude/rules/coding-rust.md` の本番経路 panic 禁止方針）。
///
/// - `operand` の rank が 2 未満の場合 `BackendError::ShapeMismatch`
///   （`ShapeError::RankMismatch { expected: 2, actual }`）を返す。
/// - `out_batch_shape` の要素数積が `usize` の範囲でオーバーフローする
///   場合も同様に `BackendError::ShapeMismatch`
///   （`ShapeError::ElementCountOverflow`）を返す（`checked_numel` 経由。
///   PR #1810 codex-review 指摘。呼び出し元の契約に依存せず自前で検証
///   する理由は上記 rank 検証と同じ）。
///
/// `operand` 自身のバッチ shape（先頭 rank−2 軸）が出力バッチ shape
/// `out_batch_shape` と**異なる**場合（broadcast が必要。中間軸の
/// broadcast を含む）は `broadcast_to(out_batch_shape ++ [rows, cols])`
/// で実体化してから `contiguous()` → `reshape` する。中間軸の
/// broadcast（stride 0）を `reshape` へ直接渡すと
/// `ShapeError::NonContiguousReshape` になるため、必ずこの順序で行う。
/// **等しい**場合は `contiguous()`（既に contiguous なら `Arc` 共有で
/// コピーなし）→ `reshape` のみで足りる。
pub fn normalize_batched_operand(
    operand: &Tensor<f32>,
    out_batch_shape: &[usize],
    rows: usize,
    cols: usize,
) -> Result<Tensor<f32>, BackendError> {
    let operand_rank = operand.shape().len();
    if operand_rank < 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: operand_rank,
        }));
    }
    let operand_batch_shape = &operand.shape()[..operand_rank - 2];

    // 末尾 2 軸（`[rows, cols]`）が要求と一致することを実体化前に検証
    // する（PR #1810 codex-review P1 是正）。本関数は `pub` 公開面の
    // ため呼び出し元の `plan` との整合を前提にできない。不一致のまま
    // 下記の `contiguous()` へ進むと、`full_shape` のバイトサイズ検査
    // （`out_batch_shape ++ [rows, cols]`）が実際の `operand.shape()`
    // を見ていないため、例えば 1 要素を `[H, 1, 1]`（H = isize::MAX /
    // 4 + 1）へ broadcast した view に `rows = cols = 0` を渡すと検査
    // を通過し、`contiguous()` が H 個の f32 を確保しようとして
    // capacity overflow で panic する（本番経路 panic 禁止方針
    // `.claude/rules/coding-rust.md` に反する）。
    let operand_tail = &operand.shape()[operand_rank - 2..];
    if operand_tail != [rows, cols] {
        return Err(BackendError::ShapeMismatch(ShapeError::MatmulDimMismatch {
            lhs: operand.shape().to_vec(),
            rhs: vec![rows, cols],
        }));
    }

    // `out_batch_shape` の要素数積を `checked_numel`（`tensor.rs` と共有）で
    // 検査する（PR #1810 codex-review 指摘。本関数は `pub` 公開面のため、
    // 呼び出し元が渡す `out_batch_shape` の健全性を前提にせず自前で
    // オーバーフローを検査する。未検証の `iter().product()` のままだと
    // 例えば `[usize::MAX, 2]` のような値でオーバーフローチェック有効
    // ビルドで乗算が panic し `.claude/rules/coding-rust.md` の本番経路
    // panic 禁止方針に反する）。
    let flat_len = checked_numel(out_batch_shape).map_err(BackendError::ShapeMismatch)?;
    let mut flat_shape = Vec::with_capacity(out_batch_shape.len() + 2);

    // 実体化後の完全な形状（`out_batch_shape ++ [rows, cols]`）を
    // `checked_numel_for::<f32>` で事前検査する（PR #1810 codex-review
    // P1 是正）。上記の `checked_numel` は要素数積が `usize` の範囲に
    // 収まるかしか見ないため、要素数積は収まるがバイトサイズ
    // （`numel * size_of::<f32>()`）が `Vec` の allocation 上限
    // （`isize::MAX` バイト）を超える shape（例えば
    // `out_batch_shape = [isize::MAX as usize / 4 + 1]`・
    // `rows = cols = 1`）を通過させてしまい、下記の `contiguous()`／
    // `broadcast_to().contiguous()` が内部の `Vec::with_capacity` で
    // capacity overflow により panic する（本番経路 panic 禁止方針
    // `.claude/rules/coding-rust.md` に反する）。`operand` 自身は既に
    // 検証済みの `Tensor` のため equal 分岐（`operand.contiguous()`）
    // 自体は安全だが、broadcast 分岐との分岐前に一括で検査すること
    // で分岐間の重複を避ける。
    let mut full_shape = Vec::with_capacity(out_batch_shape.len() + 2);
    full_shape.extend_from_slice(out_batch_shape);
    full_shape.push(rows);
    full_shape.push(cols);
    checked_numel_for::<f32>(&full_shape).map_err(BackendError::ShapeMismatch)?;

    let normalized = if operand_batch_shape == out_batch_shape {
        operand.contiguous()
    } else {
        operand
            .broadcast_to(&full_shape)
            .map_err(BackendError::ShapeMismatch)?
            .contiguous()
    };

    flat_shape.push(flat_len);
    flat_shape.push(rows);
    flat_shape.push(cols);
    normalized
        .reshape(&flat_shape)
        .map_err(BackendError::ShapeMismatch)
}

/// [`BackendOps::lstm_pointwise`] の戻り値（イシュー #1647）。
///
/// `gates` は活性化後の `i,f,g,o`（`[B, 4H]`。`Op::LstmCell`／
/// `Op::LstmHidden` の VJP が backward で参照する payload そのもの）、
/// `c` は新セル状態、`h` は新隠れ状態（いずれも `[B, H]`）。他クレート
/// （`backend-cpu`／`backend-cuda`／`backend-metal`）が構築するため
/// `#[non_exhaustive]` は付けない（フィールド追加は破壊的変更として
/// 扱う）。
#[derive(Debug, Clone)]
pub struct LstmPointwiseOutput {
    pub gates: Tensor<f32>,
    pub c: Tensor<f32>,
    pub h: Tensor<f32>,
}

/// [`BackendOps::batch_norm_train`] の戻り値（イシュー #1732・親
/// #1608）。
///
/// `output` は正規化・affine 適用後の値（入力 `x` と shape 恒等）。
/// `batch_mean`／`batch_var`（biased ÷M。shape `[c]`）は running stats
/// 更新専用で、呼び出し元（`nn::BatchNorm1d`／`BatchNorm2d`）が
/// unbiased 化して合成する。他クレート（`backend-cpu`／
/// `backend-cuda`／`backend-metal`）が構築するため `#[non_exhaustive]`
/// は付けない（フィールド追加は破壊的変更として扱う。
/// `LstmPointwiseOutput` と同じ判断）。
#[derive(Debug, Clone)]
pub struct BatchNormTrainOutput {
    pub output: Tensor<f32>,
    pub batch_mean: Tensor<f32>,
    pub batch_var: Tensor<f32>,
}

/// [`BackendOps::gru_pointwise`] の戻り値（イシュー #1647）。
///
/// `gates` は活性化後の `r,z,n`（`[B, 3H]`）、`q` は決定 1c の再帰側
/// アフィン値（`[B, H]`。GEMM 再計算なしで `∂n/∂r` を復元するための
/// payload）、`h` は新隠れ状態（`[B, H]`）。
#[derive(Debug, Clone)]
pub struct GruPointwiseOutput {
    pub gates: Tensor<f32>,
    pub q: Tensor<f32>,
    pub h: Tensor<f32>,
}

/// 複数の `&dyn BackendOps` を横断して `device` に一致する実装を選択する。
///
/// `device::select_from`（TASK-1.9a）と同型の注入式ディスパッチ:
/// `tensor-core` は `backend-cpu`／`backend-cuda`／`backend-metal` を直接
/// 参照できないため、呼び出し側（結線を担う上位クレート・テスト）が
/// `ops` を注入する。本関数こそが受け入れ条件「同一コードで 3 バック
/// エンドのカーネルが呼び分けられる」の直接の実装であり、`device` の
/// variant にのみ基づいて対応実装を返す（形状・HW ヒューリスティクスは
/// 一切持ち込まない。TASK-11.2b・#68 のスコープ）。
///
/// 対応する実装が `ops` に含まれない場合は
/// [`BackendError::DeviceUnavailable`] を返す（`device::select_from` と
/// 同じエラー variant・同じ意味論。「対応 provider／ops 未登録」を表す）。
pub fn ops_for<'a>(
    ops: &[&'a dyn BackendOps],
    device: Device,
) -> Result<&'a dyn BackendOps, BackendError> {
    ops.iter()
        .find(|candidate| candidate.device() == device)
        .copied()
        .ok_or_else(|| {
            BackendError::DeviceUnavailable(format!(
                "no BackendOps registered for device {device:?}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::BufferHandle;
    use std::any::Any;

    /// テスト専用のモック `BackendOps`。実バックエンドに依存せず
    /// `ops_for` の選択ロジックを検証するために `tensor-core` 内で定義
    /// する（実バックエンドの検証は各バックエンドクレートの結合テスト
    /// で行う。`device` モジュールの `MockProvider` と同じ位置付け）。
    struct MockOps(Device);

    impl BackendOps for MockOps {
        fn device(&self) -> Device {
            self.0
        }

        fn gemm(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: gemm".into()))
        }

        fn add(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: add".into()))
        }

        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: mul".into()))
        }

        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: relu".into()))
        }

        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: sum".into()))
        }

        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: max".into()))
        }
    }

    /// [`TypedOps<f64>`] の positive-path テスト用スタブ（イシュー #1687）。
    /// 全メソッドが `Unsupported` を返すだけだが、`&Self → &dyn
    /// TypedOps<f64>` の coercion・dyn 呼び出しが実際に機能することを
    /// 検証する目的のため、値の正しさではなく呼び出しの到達を確認する。
    struct TypedF64StubOps;

    impl TypedOps<f64> for TypedF64StubOps {
        fn gemm(&self, _a: &Tensor<f64>, _b: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: gemm".into()))
        }

        fn add(&self, _a: &Tensor<f64>, _b: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: add".into()))
        }

        fn mul(&self, _a: &Tensor<f64>, _b: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: mul".into()))
        }

        fn relu(&self, _a: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: relu".into()))
        }

        fn exp(&self, _a: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f64>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f64>, _dim: Option<usize>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: sum".into()))
        }

        fn max(&self, _a: &Tensor<f64>, _dim: Option<usize>) -> Result<Tensor<f64>, BackendError> {
            Err(BackendError::Unsupported("stub: max".into()))
        }
    }

    /// `typed_ops_f64` を `Some(self.0)` へオーバーライドする `BackendOps`
    /// 実装（イシュー #1687）。`&dyn BackendOps` 経由で `TypedOps<f64>` の
    /// 具象実装へ実際に到達できることを検証するために使う（#1697 が
    /// CPU 実装で使うのと同じオーバーライドパターン）。
    struct OpsWithTypedF64(TypedF64StubOps);

    impl BackendOps for OpsWithTypedF64 {
        fn device(&self) -> Device {
            Device::Cpu
        }

        fn typed_ops_f64(&self) -> Option<&dyn TypedOps<f64>> {
            Some(&self.0)
        }

        fn gemm(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: gemm".into()))
        }

        fn add(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: add".into()))
        }

        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: mul".into()))
        }

        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: relu".into()))
        }

        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: sum".into()))
        }

        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: max".into()))
        }
    }

    /// `gemm_bias_act` のデフォルト実装（非融合合成）を数値検証するための
    /// naive 計算モック。`MockOps`（常に `Unsupported`）と異なり `gemm`／
    /// `add`／`relu` を実際に計算する（行方向ブロードキャストのみ対応する
    /// 簡易 `add`。テスト用途のため `Tensor::get`／strided view には
    /// 対応しない）。
    struct ComputingMockOps;

    impl BackendOps for ComputingMockOps {
        fn device(&self) -> Device {
            Device::Cpu
        }

        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            let (m, k) = (a.shape()[0], a.shape()[1]);
            let n = b.shape()[1];
            let a_data = a.as_slice().expect("test: a must be contiguous");
            let b_data = b.as_slice().expect("test: b must be contiguous");
            let mut out = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc = a_data[i * k + p].mul_add(b_data[p * n + j], acc);
                    }
                    out[i * n + j] = acc;
                }
            }
            Tensor::new(out, &[m, n]).map_err(BackendError::ShapeMismatch)
        }

        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            // テストで使う形状のみ対応: `a: [m, n]`・`b: [n]`（行方向
            // ブロードキャスト）または同一 shape。
            let a_shape = a.shape().to_vec();
            let a_data = a.as_slice().expect("test: a must be contiguous");
            let b_data = b.as_slice().expect("test: b must be contiguous");
            let out = if b.shape() == a.shape() {
                a_data
                    .iter()
                    .zip(b_data)
                    .map(|(x, y)| x + y)
                    .collect::<Vec<_>>()
            } else if b.shape().len() == 1 && a_shape.len() == 2 && b.shape()[0] == a_shape[1] {
                let n = a_shape[1];
                a_data
                    .iter()
                    .enumerate()
                    .map(|(idx, x)| x + b_data[idx % n])
                    .collect::<Vec<_>>()
            } else {
                return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                    expected: a_shape.len(),
                    actual: b.shape().len(),
                }));
            };
            Tensor::new(out, &a_shape).map_err(BackendError::ShapeMismatch)
        }

        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("computing mock: mul".into()))
        }

        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            let data = a.as_slice().expect("test: a must be contiguous");
            let out = data.iter().map(|x| x.max(0.0)).collect::<Vec<_>>();
            Tensor::new(out, a.shape()).map_err(BackendError::ShapeMismatch)
        }

        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("computing mock: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("computing mock: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("computing mock: sum".into()))
        }

        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("computing mock: max".into()))
        }
    }

    /// object-safe であることの型検査を兼ねる（`Box<dyn BackendOps>` が
    /// 構築できることをコンパイル時に確認する）。
    fn assert_object_safe(_ops: &dyn BackendOps) {}

    #[test]
    fn gemm_bias_act_default_matches_manual_composition() {
        let ops = ComputingMockOps;
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
        let bias = Tensor::new(vec![-100.0, 1.0], &[2]).unwrap();

        // A@B = [[19, 22], [43, 50]] → + bias [-100, 1] → [[-81, 23], [-57, 51]]
        // → relu → [[0, 23], [0, 51]]
        let out = ops
            .gemm_bias_act(&a, &b, Some(&bias), Activation::Relu)
            .expect("gemm_bias_act should succeed");
        assert_eq!(out.as_slice().unwrap(), &[0.0, 23.0, 0.0, 51.0]);
    }

    #[test]
    fn gemm_bias_act_default_no_bias_no_act_matches_gemm() {
        let ops = ComputingMockOps;
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();

        let plain_gemm = ops.gemm(&a, &b).unwrap();
        let fused = ops
            .gemm_bias_act(&a, &b, None, Activation::None)
            .expect("gemm_bias_act should succeed");
        assert_eq!(
            plain_gemm.as_slice().unwrap(),
            fused.as_slice().unwrap(),
            "bias=None・act=None は gemm と同一結果のはず"
        );
    }

    #[test]
    fn gemm_bias_act_default_propagates_unsupported_from_composed_ops() {
        // `MockOps` は `gemm` 自体が `Unsupported` を返すため、
        // デフォルト実装が最初のステップのエラーをそのまま伝播することを
        // 検証する（GPU バックエンドが GEMM 自体未実装の場合の fail-safe。
        // elementwise 未実装〈`add`/`relu` が `Unsupported`〉の伝播は
        // `backend-cuda`/`backend-metal` の結合テスト側で検証する）。
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();

        let result = ops.gemm_bias_act(&a, &b, None, Activation::Relu);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn ops_for_dispatches_to_matching_device() {
        let cpu = MockOps(Device::Cpu);
        let cuda = MockOps(Device::Cuda(0));
        let ops: Vec<&dyn BackendOps> = vec![&cpu, &cuda];

        let selected = ops_for(&ops, Device::Cuda(0)).expect("cuda ops registered");
        assert_eq!(selected.device(), Device::Cuda(0));
        assert_object_safe(selected);

        let selected = ops_for(&ops, Device::Cpu).expect("cpu ops registered");
        assert_eq!(selected.device(), Device::Cpu);
    }

    #[test]
    fn ops_for_missing_device_returns_device_unavailable() {
        let cpu = MockOps(Device::Cpu);
        let ops: Vec<&dyn BackendOps> = vec![&cpu];

        // `ops_for` の `Ok` 側は `&dyn BackendOps` を含み `Debug` を実装
        // しないため `expect_err` は使わず、`is_err`／`matches!` で
        // `Err` 経路のみ検査する。
        let result = ops_for(&ops, Device::Cuda(0));
        assert!(result.is_err());
        assert!(matches!(result, Err(BackendError::DeviceUnavailable(_))));
    }

    #[test]
    fn unsupported_error_carries_shape_error_independently() {
        // `BackendError::Unsupported` が既存 variant（`ShapeMismatch` 等）と
        // 独立して構築・表示できることを確認する（非破壊追加の検証）。
        let err = BackendError::Unsupported("elementwise add on cuda".into());
        assert!(err.to_string().contains("elementwise add on cuda"));

        let shape_err = BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: 1,
        });
        assert!(!shape_err.to_string().is_empty());
    }

    #[test]
    fn run_fused_default_returns_unsupported() {
        // `run_fused`（TASK-12.1d・#164）のデフォルト実装は `Unsupported`
        // を返す fail-safe（`gemm_bias_act` 等の既存 elementwise・
        // reduction 未実装カーネルと同型の設計。backend_ops.rs 冒頭コメ
        // ント参照）。`MockOps` はこのデフォルトを override しない。
        let ops = MockOps(Device::Cpu);
        // `from_ops`（`fusion::plan`。TASK-12.1c・#163）は「`Input` エント
        // リのみで elementwise ノードが 1 個も無い」プランを
        // `FusionPlanError::NoElementwiseNode` として拒否する契約
        // （融合する意味が無いため。`plan.rs` ドキュメント参照）ため、本
        // テストは最小の elementwise ノード（`Relu`）を 1 個含む有効な
        // プランを使う。
        let plan = crate::fusion::FusionPlan::from_ops(
            vec![
                crate::fusion::FusedOpKind::Input { leaf_index: 0 },
                crate::fusion::FusedOpKind::Relu { input: 0 },
            ],
            vec![4],
            crate::dispatch::DType::F32,
            1,
        )
        .expect("from_ops should succeed for a minimal single-op plan");
        let leaf = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let leaves: Vec<&Tensor<f32>> = vec![&leaf];
        let result = ops.run_fused(&plan, &leaves);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn conv3d_ops_default_return_unsupported() {
        // イシュー #2158: `im2col3d`／`col2im3d`／`conv3d` はいずれも
        // `im2col`／`col2im`／`conv2d` と同じ fail-safe 型（既定
        // `Unsupported`）。`MockOps` は override しないため 3 メソッド
        // すべてが `Unsupported` を返すことを固定する。
        let ops = MockOps(Device::Cpu);
        let p = Conv3dParams::new([1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1).unwrap();
        let x: Tensor<f32> = Tensor::zeros(&[1, 1, 1, 1, 1]).unwrap();
        assert!(matches!(
            ops.im2col3d(&x, &p),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.col2im3d(&x, &[1, 1, 1, 1, 1], &p),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.conv3d(&x, &x, None, &p),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// テスト専用の最小 `BufferHandle`（イシュー #1017・
    /// `sgd_step_device_tracked_default_delegates_to_sgd_step_device`
    /// が `DeviceBuffer<f32>` を構築するためだけに使う。データの実体は
    /// 持たず downcast のためだけの空ハンドル）。
    #[derive(Debug)]
    struct EmptyHandle;

    impl BufferHandle for EmptyHandle {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn empty_device_buffer(device: Device) -> DeviceBuffer<f32> {
        DeviceBuffer::new(device, vec![1], Box::new(EmptyHandle))
    }

    /// [`BackendOps::sgd_step_device_tracked`] のデフォルト実装が
    /// `token` を無視して [`BackendOps::sgd_step_device`] へそのまま
    /// 委譲することを確認する（イシュー #1017 の非破壊拡張ガード。
    /// `MockOps` はいずれのメソッドもオーバーライドしていないため、
    /// 両者が同一の `Unsupported` メッセージを返すことで委譲を検証する）。
    #[test]
    fn sgd_step_device_tracked_default_delegates_to_sgd_step_device() {
        let ops = MockOps(Device::Cpu);
        let mut param = empty_device_buffer(Device::Cpu);
        let grad = empty_device_buffer(Device::Cpu);
        let config = SgdStepConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: true,
        };
        let token = DispatchFailureCell::new();

        let direct = ops.sgd_step_device(&mut param, &grad, None, &config);
        let tracked = ops.sgd_step_device_tracked(&mut param, &grad, None, &config, &token);

        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        // デフォルト委譲は token に一切触れない。
        assert!(!token.is_set());
    }

    /// [`BackendOps::linear_forward_device`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1028）。デバイス常駐の入出力を扱えないバックエンド（`MockOps`）
    /// が黙示のホストフォールバックへ落ちず、明示的に拒否することが
    /// 受け入れ条件の中核（`docs/inference-forward-fixed-cost-design.md`
    /// §3.2 のフォールバック契約）。
    #[test]
    fn linear_forward_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let w_view = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();

        let result = ops.linear_forward_device(&a, w_view, None, Activation::None);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::conv2d_forward_device_tracked`] の既定実装が
    /// [`BackendError::Unsupported`] を返すことを確認する（イシュー #4380）。
    #[test]
    fn conv2d_forward_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let w_view = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();
        let params = Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let token = DispatchFailureCell::new();

        let r =
            ops.conv2d_forward_device_tracked(&a, w_view, None, &params, Activation::None, &token);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::conv2d_backward_weight_device_tracked`]・
    /// [`BackendOps::conv2d_backward_input_device_tracked`] の既定実装が
    /// [`BackendError::Unsupported`] を返すことを確認する（イシュー #4381）。
    #[test]
    fn conv2d_backward_device_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let mut grad = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&a, 0, &[1]).unwrap();
        let params = Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let token = DispatchFailureCell::new();

        let w =
            ops.conv2d_backward_weight_device_tracked(v, v, &params, &mut grad, (0, None), &token);
        assert!(matches!(w, Err(BackendError::Unsupported(_))));
        let x = ops.conv2d_backward_input_device_tracked(v, v, &[1, 1, 1, 1], &params, &token);
        assert!(matches!(x, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::max_pool2d_forward_device_tracked`]・
    /// [`BackendOps::max_pool2d_backward_device_tracked`] の既定実装が
    /// [`BackendError::Unsupported`] を返すことを確認する（イシュー #4384）。
    #[test]
    fn max_pool2d_device_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&a, 0, &[1]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let token = DispatchFailureCell::new();

        let f = ops.max_pool2d_forward_device_tracked(&a, &params, &token);
        assert!(matches!(f, Err(BackendError::Unsupported(_))));
        let b = ops.max_pool2d_backward_device_tracked(v, v, &params, &token);
        assert!(matches!(b, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::prepare_multihead_attention_device`] の既定実装が何もしない（`Ok`）ことを確認する
    /// （イシュー #4507。定数データを持たないバックエンドは準備が要らない）。
    #[test]
    fn prepare_multihead_attention_device_default_is_a_noop() {
        let ops = MockOps(Device::Cpu);
        assert!(
            ops.prepare_multihead_attention_device(&[2, 3, 8], 2)
                .is_ok()
        );
        assert!(ops.prepare_multihead_attention_device(&[], 0).is_ok());
    }

    /// [`BackendOps::multihead_attention_forward_device_tracked`] の既定実装が
    /// [`BackendError::Unsupported`] を返すことを確認する（イシュー #4389）。
    #[test]
    fn multihead_attention_forward_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let w = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();
        let params = MhaForwardDeviceParams {
            q_weight: w,
            q_bias: None,
            k_weight: w,
            k_bias: None,
            v_weight: w,
            v_bias: None,
            out_weight: w,
            out_bias: None,
            num_heads: 1,
        };
        let token = DispatchFailureCell::new();

        let r = ops.multihead_attention_forward_device_tracked(&a, &params, &token);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));

        // backward（#4390）の既定実装も fail-safe で、勾配バッファを変えない。
        let mut grads = empty_device_buffer(Device::Cpu);
        let offsets = MhaBackwardGradOffsets {
            q_weight: 0,
            q_bias: None,
            k_weight: 0,
            k_bias: None,
            v_weight: 0,
            v_bias: None,
            out_weight: 0,
            out_bias: None,
        };
        let r = ops.multihead_attention_backward_device_tracked(
            &a, &a, &params, &mut grads, &offsets, &token,
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::relu_backward_mask_device`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー #3218）。
    #[test]
    fn relu_backward_mask_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let g_buf = empty_device_buffer(Device::Cpu);
        let m_buf = empty_device_buffer(Device::Cpu);
        let g = DeviceBufferView::new(&g_buf, 0, &[1, 1]).unwrap();
        let m = DeviceBufferView::new(&m_buf, 0, &[1, 1]).unwrap();

        let result = ops.relu_backward_mask_device(g, DeviceMatrixLayout::RowMajor, m);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// `_tracked` の既定実装が `token` を無視して非 tracked 版へ委譲する
    /// ことを確認する（`linear_forward_device_tracked` と同型のガード）。
    #[test]
    fn relu_backward_mask_device_tracked_default_delegates_to_relu_backward_mask_device() {
        let ops = MockOps(Device::Cpu);
        let g_buf = empty_device_buffer(Device::Cpu);
        let m_buf = empty_device_buffer(Device::Cpu);
        let g = DeviceBufferView::new(&g_buf, 0, &[1, 1]).unwrap();
        let m = DeviceBufferView::new(&m_buf, 0, &[1, 1]).unwrap();
        let token = DispatchFailureCell::new();

        let direct = ops.relu_backward_mask_device(g, DeviceMatrixLayout::Transposed, m);
        let tracked =
            ops.relu_backward_mask_device_tracked(g, DeviceMatrixLayout::Transposed, m, &token);

        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    /// MSE デバイス入出力版の既定実装が fail-safe を返し、`_tracked` が
    /// token を無視して委譲することを確認する（イシュー #3219）。
    #[test]
    fn mse_loss_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let p = empty_device_buffer(Device::Cpu);
        let t = empty_device_buffer(Device::Cpu);
        let result = ops.mse_loss_device(&p, &t, MseReduction::Mean);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn mse_loss_device_tracked_default_delegates_to_mse_loss_device() {
        let ops = MockOps(Device::Cpu);
        let p = empty_device_buffer(Device::Cpu);
        let t = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let direct = ops.mse_loss_device(&p, &t, MseReduction::Sum);
        let tracked = ops.mse_loss_device_tracked(&p, &t, MseReduction::Sum, &token);
        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    #[test]
    fn mse_loss_backward_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let p = empty_device_buffer(Device::Cpu);
        let t = empty_device_buffer(Device::Cpu);
        let result = ops.mse_loss_backward_device(&p, &t, 1.0);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn mse_loss_backward_device_tracked_default_delegates_to_mse_loss_backward_device() {
        let ops = MockOps(Device::Cpu);
        let p = empty_device_buffer(Device::Cpu);
        let t = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let direct = ops.mse_loss_backward_device(&p, &t, 2.0);
        let tracked = ops.mse_loss_backward_device_tracked(&p, &t, 2.0, &token);
        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    /// CrossEntropy 部品の既定はすべて fail-safe の `Unsupported`（#4363。入口は `_tracked` のみ）。
    #[test]
    fn cross_entropy_device_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let l = empty_device_buffer(Device::Cpu);
        let t = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        assert!(matches!(
            ops.cross_entropy_loss_device_tracked(&l, &t, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.cross_entropy_loss_backward_device_tracked(&l, &t, 1.0, &token),
            Err(BackendError::Unsupported(_))
        ));
        let mut out = empty_device_buffer(Device::Cpu);
        assert!(matches!(
            ops.cross_entropy_loss_device_into_tracked(&l, &t, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.cross_entropy_loss_backward_device_into_tracked(&l, &t, 1.0, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// 行 argmax 部品の既定は fail-safe の `Unsupported`（#4376。ホストへ黙示フォールバックしない）。
    #[test]
    fn argmax_rows_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let l = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        assert!(matches!(
            ops.argmax_rows_device_tracked(&l, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// `argmax_rows_plan` は全バックエンド共通の形状検査（#4376）。
    #[test]
    fn argmax_rows_plan_checks_rank_empty_and_the_f32_exact_class_bound() {
        assert_eq!(argmax_rows_plan(&[3, 5]).unwrap(), (3, 5));
        assert_eq!(
            argmax_rows_plan(&[1, ARGMAX_ROWS_MAX_CLASSES]).unwrap(),
            (1, ARGMAX_ROWS_MAX_CLASSES)
        );
        assert!(matches!(
            argmax_rows_plan(&[1, ARGMAX_ROWS_MAX_CLASSES + 1]),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            argmax_rows_plan(&[4]),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            argmax_rows_plan(&[2, 3, 4]),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            argmax_rows_plan(&[0, 4]),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            argmax_rows_plan(&[4, 0]),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// dW・d_input のデバイス入力 GEMM の既定実装が fail-safe を返し、`_tracked`
    /// が token を無視して委譲することを確認する（イシュー #3220）。
    #[test]
    fn gemm_fp32_strict_into_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a_buf = empty_device_buffer(Device::Cpu);
        let b_buf = empty_device_buffer(Device::Cpu);
        let mut out = empty_device_buffer(Device::Cpu);
        let numel_before = out.numel();
        let a = DeviceBufferView::new(&a_buf, 0, &[1, 1]).unwrap();
        let b = DeviceBufferView::new(&b_buf, 0, &[1, 1]).unwrap();
        let result = ops.gemm_fp32_strict_into_device(
            a,
            DeviceMatrixLayout::Transposed,
            b,
            DeviceMatrixLayout::RowMajor,
            &mut out,
            0,
            Some((0, 1)),
        );
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
        // Err のとき out は書き換えられない。
        assert_eq!(out.numel(), numel_before);
    }

    #[test]
    fn gemm_fp32_strict_into_device_tracked_default_delegates_to_gemm_fp32_strict_into_device() {
        let ops = MockOps(Device::Cpu);
        let a_buf = empty_device_buffer(Device::Cpu);
        let b_buf = empty_device_buffer(Device::Cpu);
        let mut out = empty_device_buffer(Device::Cpu);
        let a = DeviceBufferView::new(&a_buf, 0, &[1, 1]).unwrap();
        let b = DeviceBufferView::new(&b_buf, 0, &[1, 1]).unwrap();
        let token = DispatchFailureCell::new();
        let direct = ops.gemm_fp32_strict_into_device(
            a,
            DeviceMatrixLayout::Transposed,
            b,
            DeviceMatrixLayout::RowMajor,
            &mut out,
            0,
            None,
        );
        let tracked = ops.gemm_fp32_strict_into_device_tracked(
            a,
            DeviceMatrixLayout::Transposed,
            b,
            DeviceMatrixLayout::RowMajor,
            &mut out,
            0,
            None,
            &token,
        );
        match (direct, tracked) {
            (Err(BackendError::Unsupported(x)), Err(BackendError::Unsupported(y))) => {
                assert_eq!(x, y);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    #[test]
    fn gemm_resident_lhs_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let b_buf = empty_device_buffer(Device::Cpu);
        let w = DeviceBufferView::new(&w_buf, 0, &[1, 1]).unwrap();
        let b = DeviceBufferView::new(&b_buf, 0, &[1, 1]).unwrap();
        let result = ops.gemm_resident_lhs_device(w, b, DeviceMatrixLayout::Transposed);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn gemm_resident_lhs_device_tracked_default_delegates_to_gemm_resident_lhs_device() {
        let ops = MockOps(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let b_buf = empty_device_buffer(Device::Cpu);
        let w = DeviceBufferView::new(&w_buf, 0, &[1, 1]).unwrap();
        let b = DeviceBufferView::new(&b_buf, 0, &[1, 1]).unwrap();
        let token = DispatchFailureCell::new();
        let direct = ops.gemm_resident_lhs_device(w, b, DeviceMatrixLayout::RowMajor);
        let tracked =
            ops.gemm_resident_lhs_device_tracked(w, b, DeviceMatrixLayout::RowMajor, &token);
        match (direct, tracked) {
            (Err(BackendError::Unsupported(x)), Err(BackendError::Unsupported(y))) => {
                assert_eq!(x, y);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    /// [`BackendOps::linear_forward_device_tracked`] のデフォルト実装が
    /// `token` を無視して [`BackendOps::linear_forward_device`] へそのまま
    /// 委譲することを確認する（イシュー #1688。
    /// `sgd_step_device_tracked_default_delegates_to_sgd_step_device` と
    /// 同型のガード）。
    #[test]
    fn linear_forward_device_tracked_default_delegates_to_linear_forward_device() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let w_view = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();
        let token = DispatchFailureCell::new();

        let direct = ops.linear_forward_device(&a, w_view, None, Activation::None);
        let tracked = ops.linear_forward_device_tracked(&a, w_view, None, Activation::None, &token);

        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected both to return the same Unsupported error: {other:?}"),
        }
        // デフォルト委譲は token に一切触れない。
        assert!(!token.is_set());
    }

    /// イシュー #4499: 系列平均の常駐部品 2 フックの既定は `Unsupported`（token 不触）。
    #[test]
    fn mean_seq_chain_parts_default_to_unsupported() {
        let ops = MockOps(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        let token = DispatchFailureCell::new();
        assert!(matches!(
            ops.mean_seq_forward_device_tracked(v, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.mean_seq_backward_device_tracked(v, 2, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// イシュー #4387: LayerNorm の常駐部品 4 フックの既定は `Unsupported`（token 不触）。
    #[test]
    fn layer_norm_chain_parts_default_to_unsupported() {
        let ops = MockOps(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        let mut out = empty_device_buffer(Device::Cpu);
        let mut grad = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let l = DeviceMatrixLayout::RowMajor;
        assert!(matches!(
            ops.layer_norm_forward_device_tracked(v, None, None, 1e-5, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.layer_norm_forward_device_into_tracked(v, None, None, 1e-5, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.layer_norm_backward_device_tracked(
                v, None, v, l, 1e-5, &mut grad, None, None, &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.layer_norm_backward_device_into_tracked(
                v, None, v, l, 1e-5, &mut grad, None, None, &mut out, &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// イシュー #4388: Embedding の常駐部品 3 フックの既定は `Unsupported`（token 不触）。
    #[test]
    fn embedding_chain_parts_default_to_unsupported() {
        let ops = MockOps(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        let mut out = empty_device_buffer(Device::Cpu);
        let mut grad = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let target = EmbeddingGradTarget {
            offset: 0,
            num_embeddings: 1,
            padding_idx: None,
        };
        assert!(matches!(
            ops.embedding_forward_device_tracked(v, v, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.embedding_forward_device_into_tracked(v, v, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.embedding_backward_device_tracked(
                v,
                v,
                DeviceMatrixLayout::RowMajor,
                target,
                &mut grad,
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// イシュー #4496: 残差加算の常駐部品 2 フックの既定は `Unsupported`（token 不触）。
    #[test]
    fn residual_add_chain_parts_default_to_unsupported() {
        let ops = MockOps(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        let mut out = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let l = DeviceMatrixLayout::RowMajor;
        assert!(matches!(
            ops.residual_add_device_tracked(v, l, v, l, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.residual_add_device_into_tracked(v, l, v, l, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// イシュー #4371: 活性化 4 部品の既定は `Unsupported`（token 不触）、Sigmoid／Tanh は融合経路
    /// （`gemm_bias_act`・`gemm_resident_rhs_act`）で GEMM 前に拒否される。
    #[test]
    fn activation_chain_parts_default_to_unsupported_and_fused_paths_reject_new_variants() {
        let ops = MockOps(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let v = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        let mut out = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let l = DeviceMatrixLayout::RowMajor;
        for act in [Activation::Sigmoid, Activation::Tanh, Activation::Gelu] {
            assert!(matches!(
                ops.activation_forward_device_tracked(act, v, &token),
                Err(BackendError::Unsupported(_))
            ));
            assert!(matches!(
                ops.activation_forward_device_into_tracked(act, v, &mut out, &token),
                Err(BackendError::Unsupported(_))
            ));
            assert!(matches!(
                ops.activation_backward_device_tracked(act, v, l, v, &token),
                Err(BackendError::Unsupported(_))
            ));
            assert!(matches!(
                ops.activation_backward_device_into_tracked(act, v, l, v, &mut out, &token),
                Err(BackendError::Unsupported(_))
            ));
            let a = Tensor::new(vec![1.0f32], &[1, 1]).unwrap();
            let w = Tensor::new(vec![1.0f32], &[1, 1]).unwrap();
            let r = ops.gemm_bias_act(&a, &w, None, act);
            assert!(matches!(r, Err(BackendError::Unsupported(m)) if m.contains("gemm_bias_act")));
            // 有効な rank 2 の常駐 RHS でも、GEMM 呼び出し前の事前チェックで拒否される。
            let w_view = DeviceBufferView::new(&b, 0, &[1, 1]).unwrap();
            let r = ops.gemm_resident_rhs_act(&a, w_view, None, act);
            assert!(matches!(
                r,
                Err(BackendError::Unsupported(m)) if m.contains("gemm_resident_rhs_act: unsupported activation")
            ));
        }
        assert!(!token.is_set());
    }

    /// 既定の `linear_forward_device_into_tracked` は `Unsupported` を返し、`token` に触れない
    /// （イシュー #3205。呼び出し元は層単位で確保経路へ進む合図として扱う）。
    #[test]
    fn linear_forward_device_into_tracked_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let w_buf = empty_device_buffer(Device::Cpu);
        let w_view = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();
        let mut out = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let r = ops.linear_forward_device_into_tracked(
            &a,
            w_view,
            None,
            Activation::None,
            &mut out,
            &token,
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        assert!(!token.is_set());
    }

    /// 既定の `*_into_tracked` 4 部品は `Unsupported` を返し、`token` に触れない
    /// （イシュー #3252。呼び出し元は部品単位で確保版へ進む合図として扱う）。
    #[test]
    fn train_chain_into_tracked_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);
        let mut out = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let va = DeviceBufferView::new(&a, 0, &[1]).unwrap();
        let vb = DeviceBufferView::new(&b, 0, &[1]).unwrap();
        assert!(matches!(
            ops.mse_loss_device_into_tracked(&a, &b, MseReduction::Mean, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.mse_loss_backward_device_into_tracked(&a, &b, 1.0, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.relu_backward_mask_device_into_tracked(
                va,
                DeviceMatrixLayout::RowMajor,
                vb,
                &mut out,
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.gemm_resident_lhs_device_into_tracked(
                va,
                vb,
                DeviceMatrixLayout::RowMajor,
                &mut out,
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        assert!(!token.is_set());
    }

    /// 既定の `paged_kv_append`／`paged_attention_forward` は fail-safe の
    /// `Unsupported` を返す（K-1 へ暗黙フォールバックしない。イシュー #3111）。
    #[test]
    fn paged_kv_append_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let (k, v) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let (mut kp, mut vp) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let layout = PagedKvLayout::new(2, 2, 2).unwrap();
        let r = ops.paged_kv_append(&k, &v, &mut kp, &mut vp, &[], &layout);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
    }

    #[test]
    fn paged_attention_forward_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let (q, kp, vp) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let layout = PagedKvLayout::new(2, 2, 2).unwrap();
        let args = PagedAttentionArgs::new(layout, 1, 1, 1, 1, 1.0).unwrap();
        let r = ops.paged_attention_forward(&q, &kp, &vp, &[0], &[1], &args);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
    }

    /// `_tracked` 既定は `token` に触れず非 tracked 版へ委譲する。
    #[test]
    fn paged_kv_append_tracked_default_delegates_to_paged_kv_append() {
        let ops = MockOps(Device::Cpu);
        let (k, v) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let (mut kp, mut vp) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let layout = PagedKvLayout::new(2, 2, 2).unwrap();
        let token = DispatchFailureCell::new();
        let direct = ops.paged_kv_append(&k, &v, &mut kp, &mut vp, &[], &layout);
        let tracked = ops.paged_kv_append_tracked(&k, &v, &mut kp, &mut vp, &[], &layout, &token);
        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b)
            }
            other => panic!("expected the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    #[test]
    fn paged_attention_forward_tracked_default_delegates_to_paged_attention_forward() {
        let ops = MockOps(Device::Cpu);
        let (q, kp, vp) = (
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
            empty_device_buffer(Device::Cpu),
        );
        let layout = PagedKvLayout::new(2, 2, 2).unwrap();
        let args = PagedAttentionArgs::new(layout, 1, 1, 1, 1, 1.0).unwrap();
        let token = DispatchFailureCell::new();
        let direct = ops.paged_attention_forward(&q, &kp, &vp, &[0], &[1], &args);
        let tracked = ops.paged_attention_forward_tracked(&q, &kp, &vp, &[0], &[1], &args, &token);
        match (direct, tracked) {
            (Err(BackendError::Unsupported(a)), Err(BackendError::Unsupported(b))) => {
                assert_eq!(a, b)
            }
            other => panic!("expected the same Unsupported error: {other:?}"),
        }
        assert!(!token.is_set());
    }

    /// [`BackendOps::linear_chain_forward_captured`] の既定実装が
    /// `Ok(None)`（不適用。`Err(Unsupported)` ではない）を返すことを
    /// 確認する（イシュー #2115。`Unsupported` は tape 経路への全体
    /// フォールバックを意味するため、不適用と区別する契約のガード）。
    #[test]
    fn linear_chain_forward_captured_default_returns_none() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0_f32, 2.0], &[1, 2]).unwrap();
        let w_buf = empty_device_buffer(Device::Cpu);
        let w_view = DeviceBufferView::new(&w_buf, 0, &[1]).unwrap();

        let result = ops.linear_chain_forward_captured(&input, &[(w_view, None, Activation::None)]);

        assert!(matches!(result, Ok(None)));
    }

    /// [`BackendOps::train_chain_captured`] の既定実装は `Ok(None)` で `plan` のバッファに触れない
    /// （イシュー #3260。`Err(Unsupported)` ではない）。
    #[test]
    fn train_chain_captured_default_returns_none_without_touching_buffers() {
        let ops = MockOps(Device::Cpu);
        let x = empty_device_buffer(Device::Cpu);
        let y = empty_device_buffer(Device::Cpu);
        let mut params = empty_device_buffer(Device::Cpu);
        let mut grad = empty_device_buffer(Device::Cpu);
        let mut dpred = empty_device_buffer(Device::Cpu);
        let mut loss = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::default();
        let plan = TrainChainCapturePlan {
            x: &x,
            y: &y,
            params: &mut params,
            layers: &[],
            grad: &mut grad,
            velocity: None,
            outs: &mut [],
            dpred: &mut dpred,
            d_input: &mut [],
            masked: &mut [],
            loss: &mut loss,
            mse_scale: 1.0,
            sgd: SgdStepConfig {
                lr: 0.1,
                momentum: 0.0,
                dampening: 0.0,
                weight_decay: 0.0,
                nesterov: false,
                is_first_step: false,
            },
            token: &token,
        };
        assert!(matches!(ops.train_chain_captured(plan), Ok(None)));
        assert!(!token.is_set());
    }

    /// [`BackendOps::wait_device_capture_idle`] の既定実装が待たず `Ok(())`
    /// を返すこと（イシュー #3205）。
    #[test]
    fn wait_device_capture_idle_default_returns_ok() {
        let ops = MockOps(Device::Cpu);
        assert!(
            ops.wait_device_capture_idle(std::time::Duration::from_millis(1))
                .is_ok()
        );
    }

    /// [`BackendOps::begin_device_chain_scope`] の既定実装が中身のないスコープを返すこと
    /// （イシュー #3596）。`Box<dyn BackendOps + Send>` の object safety も保つ。
    #[test]
    fn begin_device_chain_scope_default_holds_nothing() {
        let ops = MockOps(Device::Cpu);
        let scope = ops.begin_device_chain_scope().unwrap();
        assert!(!scope.is_holding());
        let boxed: Box<dyn BackendOps + Send> = Box::new(MockOps(Device::Cpu));
        assert!(!boxed.begin_device_chain_scope().unwrap().is_holding());
        assert!(DeviceChainScope::holding(Box::new(7_u8)).is_holding());
    }

    /// [`BackendOps::synchronize_device`] の既定実装が `Unsupported`（`Ok` に黙示フォールバック
    /// しない）を返すこと（イシュー #3254 P7）。
    #[test]
    fn synchronize_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        assert!(matches!(
            ops.synchronize_device(),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::fft_rfft`]／[`BackendOps::fft_irfft`] の既定実装が
    /// fail-safe（[`BackendError::Unsupported`]）を返し panic しないことの
    /// ガード（イシュー #2631。GPU 専用 FFT カーネルは対象外）。
    #[test]
    fn fft_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0_f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let r = ops.fft_rfft(&a, 4, 0, crate::fft::FftNorm::Backward);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        let b = Tensor::new(vec![1.0_f32, 0.0, 2.0, 0.0], &[2, 2]).unwrap();
        let r = ops.fft_irfft(&b, 2, 0, crate::fft::FftNorm::Backward);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        let r = ops.fft_fft(&b, 2, 0, crate::fft::FftNorm::Backward);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        let r = ops.fft_ifft(&b, 2, 0, crate::fft::FftNorm::Backward);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::fft_stft`]／[`BackendOps::fft_istft`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返し panic しないことのガード
    /// （イシュー #2633。GPU 専用 STFT カーネルは対象外）。
    #[test]
    fn fft_stft_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![0.0_f32; 16], &[16]).unwrap();
        let w = Tensor::new(vec![1.0_f32; 4], &[4]).unwrap();
        let sp = crate::fft::StftParams::new(
            4,
            None,
            true,
            crate::fft::StftPadMode::Reflect,
            false,
            true,
        )
        .unwrap();
        assert!(matches!(
            ops.fft_stft(&x, &w, &sp),
            Err(BackendError::Unsupported(_))
        ));
        let ip = crate::fft::IstftParams::new(4, None, None, true, false, None, None).unwrap();
        let s = Tensor::new(vec![0.0_f32; 3 * 5 * 2], &[3, 5, 2]).unwrap();
        assert!(matches!(
            ops.fft_istft(&s, &w, &ip),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::scalar_unary`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1634。CUDA／Metal は本イシュー時点で未実装のため既定のまま
    /// （親 #1592 の分担）であることのガード）。
    #[test]
    fn scalar_unary_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();

        let result = ops.scalar_unary(crate::scalar_op::ScalarUnaryOp::Relu, &a);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::scalar_binary`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1634。`scalar_unary_default_is_unsupported` と同型のガード）。
    #[test]
    fn scalar_binary_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
        let b = Tensor::new(vec![4.0_f32, 5.0, 6.0], &[3]).unwrap();

        let result = ops.scalar_binary(crate::scalar_op::ScalarBinaryOp::Add, &a, &b);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::binary_elementwise_device`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1584。`linear_forward_device_default_is_unsupported` と同型の
    /// ガード）。
    #[test]
    fn binary_elementwise_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);
        let b = empty_device_buffer(Device::Cpu);

        let result = ops.binary_elementwise_device(BinaryElementwiseOp::Add, &a, &b);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::unary_elementwise_device`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1584。`binary_elementwise_device_default_is_unsupported` と同型）。
    #[test]
    fn unary_elementwise_device_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = empty_device_buffer(Device::Cpu);

        let result = ops.unary_elementwise_device(UnaryElementwiseOp::Relu, &a);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::mse_loss`]／[`BackendOps::mse_loss_backward`] の
    /// 既定実装が両方とも fail-safe（[`BackendError::Unsupported`]）を
    /// 返すことを確認する（イシュー #1045。`run_fused_default_returns_
    /// unsupported`・`linear_forward_device_default_is_unsupported` と
    /// 同型のガード）。`MockOps` はいずれのメソッドもオーバーライドして
    /// いないため、融合カーネル未実装のバックエンドが黙示のホスト
    /// フォールバックへ落ちず明示的に拒否することが受け入れ条件の中核。
    #[test]
    fn mse_loss_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let pred = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let target = Tensor::new(vec![0.0, 0.0], &[2]).unwrap();

        let forward = ops.mse_loss(&pred, &target, MseReduction::Mean);
        let backward = ops.mse_loss_backward(&pred, &target, 1.0);

        assert!(matches!(forward, Err(BackendError::Unsupported(_))));
        assert!(matches!(backward, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::huber_loss`]／[`BackendOps::huber_loss_backward`] の
    /// 既定実装が fail-safe（[`BackendError::Unsupported`]）を返すことを
    /// 確認する（イシュー #1739。`mse_loss_default_is_unsupported` と
    /// 同型）。
    #[test]
    fn huber_loss_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let pred = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let target = Tensor::new(vec![0.0, 0.0], &[2]).unwrap();

        let forward = ops.huber_loss(&pred, &target, HuberKind::Huber, 1.0, MseReduction::Mean);
        let backward = ops.huber_loss_backward(&pred, &target, HuberKind::Huber, 1.0, 1.0);

        assert!(matches!(forward, Err(BackendError::Unsupported(_))));
        assert!(matches!(backward, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::rmsnorm_backward`]／[`BackendOps::
    /// layer_norm_backward`] の既定実装が両方とも fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する
    /// （イシュー #1950。`mse_loss_default_is_unsupported` と同型の
    /// ガード）。
    #[test]
    fn norm_backward_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let dy = Tensor::new(vec![0.1, 0.2, 0.3, 0.4], &[2, 2]).unwrap();

        let rms = ops.rmsnorm_backward(&x, None, &dy, 1e-5);
        let ln = ops.layer_norm_backward(&x, None, false, &dy, 1e-5);

        assert!(matches!(rms, Err(BackendError::Unsupported(_))));
        assert!(matches!(ln, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::bce_loss`]／[`BackendOps::bce_loss_backward`] の
    /// 既定実装が両方とも fail-safe（[`BackendError::Unsupported`]）を
    /// 返すことを確認する（イシュー #1737。
    /// `mse_loss_default_is_unsupported` と同型のガード）。
    #[test]
    fn bce_loss_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![0.3, 0.7], &[2]).unwrap();
        let target = Tensor::new(vec![0.0, 1.0], &[2]).unwrap();

        let forward = ops.bce_loss(&input, &target, BceKind::Probabilities, MseReduction::Mean);
        let backward = ops.bce_loss_backward(&input, &target, BceKind::Probabilities, 1.0);

        assert!(matches!(forward, Err(BackendError::Unsupported(_))));
        assert!(matches!(backward, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::nll_loss`]／[`BackendOps::nll_loss_backward`] の
    /// 既定実装が両方とも fail-safe（[`BackendError::Unsupported`]）を
    /// 返すことを確認する（イシュー #1738。
    /// `mse_loss_default_is_unsupported` と同型のガード）。
    #[test]
    fn nll_loss_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![-0.1, -2.0, -0.5, -1.0], &[2, 2]).unwrap();
        let targets = Tensor::new(vec![0, 1], &[2]).unwrap();

        let forward = ops.nll_loss(&input, &targets, 1, MseReduction::Mean);
        let backward = ops.nll_loss_backward(&[2, 2], &targets, 1, 1.0);

        assert!(matches!(forward, Err(BackendError::Unsupported(_))));
        assert!(matches!(backward, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::kl_div_loss`]／[`BackendOps::kl_div_loss_backward`]
    /// の既定実装が両方とも fail-safe（[`BackendError::Unsupported`]）を
    /// 返すことを確認する（イシュー #1738。
    /// `mse_loss_default_is_unsupported` と同型のガード）。
    #[test]
    fn kl_div_loss_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![-0.1, -2.0], &[2]).unwrap();
        let target = Tensor::new(vec![0.3, 0.7], &[2]).unwrap();

        let forward = ops.kl_div_loss(
            &input,
            &target,
            KlDivTarget::Probabilities,
            MseReduction::Mean,
        );
        let backward = ops.kl_div_loss_backward(&input, &target, KlDivTarget::Probabilities, 1.0);

        assert!(matches!(forward, Err(BackendError::Unsupported(_))));
        assert!(matches!(backward, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::softmax`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する
    /// （イシュー #1594。`mse_loss_default_is_unsupported` と同型）。
    #[test]
    fn softmax_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();

        let result = ops.softmax(&x, 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::cumsum`] の既定実装が fail-safe を返すことを確認
    /// する（イシュー #1731。`softmax_default_is_unsupported` と同型）。
    #[test]
    fn cumsum_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();

        let result = ops.cumsum(&x, 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::cumprod`] の既定実装が fail-safe を返すことを確認
    /// する（イシュー #1731）。
    #[test]
    fn cumprod_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();

        let result = ops.cumprod(&x, 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::pad_modes_forward`] の既定実装が fail-safe を返し panic
    /// しないことの確認（イシュー #2642）。
    #[test]
    fn pad_modes_forward_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        for mode in [
            crate::pad_modes::PadMode::Reflect,
            crate::pad_modes::PadMode::Replicate,
            crate::pad_modes::PadMode::Circular,
        ] {
            assert!(matches!(
                ops.pad_modes_forward(&x, &[(1, 1)], mode),
                Err(BackendError::Unsupported(_))
            ));
        }
    }

    /// [`BackendOps::scan_cummax`]／`scan_cummin`／`scan_logcumsumexp` の
    /// 既定実装が fail-safe を返し panic しないことの確認（イシュー #2636）。
    #[test]
    fn scan_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.scan_cummax(&x, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.scan_cummin(&x, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.scan_logcumsumexp(&x, 0),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::pool3d_max`]／`pool3d_avg` の既定実装が fail-safe を返し panic しない
    /// ことの確認（イシュー #2643）。
    #[test]
    fn pool3d_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![0.0; 8], &[1, 1, 2, 2, 2]).unwrap();
        let p = crate::pool3d::Pool3dParams::new([2, 2, 2], None, [0; 3], [1; 3]).unwrap();
        assert!(matches!(
            ops.pool3d_max(&x, &p),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.pool3d_avg(&x, &p, true),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::lrn_forward`]／`weight_norm_forward`／`spectral_norm_forward` の既定実装が
    /// fail-safe を返し panic しないことの確認（イシュー #2646）。
    #[test]
    fn lrn_weight_reparam_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![0.0; 4], &[1, 2, 2]).unwrap();
        let p = crate::lrn::LrnParams::new(2, 1.0, 0.75, 1.0).unwrap();
        assert!(matches!(
            ops.lrn_forward(&x, &p),
            Err(BackendError::Unsupported(_))
        ));
        let g = Tensor::new(vec![1.0; 2], &[2, 1]).unwrap();
        let x2 = Tensor::new(vec![0.0; 4], &[2, 2]).unwrap();
        assert!(matches!(
            ops.weight_norm_forward(&x2, &g, Some(0)),
            Err(BackendError::Unsupported(_))
        ));
        let u = Tensor::new(vec![1.0; 2], &[2]).unwrap();
        assert!(matches!(
            ops.spectral_norm_forward(&x2, &u, &u, 0),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::stat_kthvalue`] ほか `stat_*` 6 メソッドの既定実装が fail-safe を
    /// 返し panic しないことの確認（イシュー #2637）。
    #[test]
    fn stat_defaults_are_unsupported() {
        use crate::stat_reduce::QuantileInterpolation;
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.stat_kthvalue(&x, 1, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.stat_median_dim(&x, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.stat_median_all(&x),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.stat_quantile(&x, 0.5, None, QuantileInterpolation::Linear),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.stat_nansum(&x, None),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.stat_nanmean(&x, Some(0)),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::binning_histc`] ほか `binning_*` 4 メソッドの既定実装が fail-safe を
    /// 返し panic しないことの確認（イシュー #2638）。
    #[test]
    fn binning_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let i = Tensor::new(vec![0i32, 1, 2], &[3]).unwrap();
        assert!(matches!(
            ops.binning_histc(&x, 4, 0.0, 4.0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.binning_bincount(&i, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.binning_bincount_weighted(&i, &x, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.binning_searchsorted(&x, &x, true),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::log_softmax`] の既定実装が fail-safe を返すことを
    /// 確認する（イシュー #1594）。
    #[test]
    fn log_softmax_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();

        let result = ops.log_softmax(&x, 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::log_softmax_backward`] の既定実装が fail-safe を
    /// 返すことを確認する（イシュー #1949）。
    #[test]
    fn log_softmax_backward_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let out = Tensor::new(vec![-1.0, -2.0, -3.0], &[3]).unwrap();
        let upstream = Tensor::new(vec![0.1, 0.2, 0.3], &[3]).unwrap();

        let result = ops.log_softmax_backward(&out, &upstream, 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::concat`] の既定実装が fail-safe を返すことを
    /// 確認する（イシュー #1598）。
    #[test]
    fn concat_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], &[2]).unwrap();

        let result = ops.concat(&[&a, &b], 0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::where_cond`] の既定実装が fail-safe を返すことを
    /// 確認する（イシュー #1637）。
    #[test]
    fn where_cond_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let cond = Tensor::new(vec![1.0, 0.0], &[2]).unwrap();
        let a = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], &[2]).unwrap();

        let result = ops.where_cond(&cond, &a, &b);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::masked_fill`] の既定実装が fail-safe を返すことを
    /// 確認する（イシュー #1637）。
    #[test]
    fn masked_fill_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let mask = Tensor::new(vec![1.0, 0.0], &[2]).unwrap();

        let result = ops.masked_fill(&x, &mask, -1.0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::gather`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1776）。
    #[test]
    fn gather_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 0, 1, 0], &[2, 2]).unwrap();

        let result = ops.gather(&input, 1, &index);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::pad`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1756）。
    #[test]
    fn pad_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

        let result = ops.pad(&input, &[(1, 0), (0, 1)], 0.0);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::scatter`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1776）。
    #[test]
    fn scatter_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 0, 1, 0], &[2, 2]).unwrap();
        let src = Tensor::new(vec![9.0, 9.0, 9.0, 9.0], &[2, 2]).unwrap();

        let result = ops.scatter(&input, 1, &index, &src, ScatterReduce::Overwrite);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::indexed_scatter_reduce`] の既定実装が fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #2641）。
    #[test]
    fn indexed_scatter_reduce_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
        let index = Tensor::<i32>::new(vec![0], &[1]).unwrap();
        let src = Tensor::new(vec![9.0], &[1]).unwrap();

        let result = ops.indexed_scatter_reduce(
            &input,
            0,
            &index,
            &src,
            crate::ScatterReduceMode::Sum,
            true,
        );

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::interpolate`] の既定実装が非破壊拡張の fail-safe
    /// 契約（`Unsupported`）を満たすことを確認する（イシュー #1757）。
    #[test]
    fn interpolate_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

        let result = ops.interpolate(&input, &[4, 4], InterpolateMode::Nearest);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::sort`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1733）。
    #[test]
    fn sort_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap();

        let result = ops.sort(&input, 1, false);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::topk`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1733）。
    #[test]
    fn topk_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap();

        let result = ops.topk(&input, 1, 1, true);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::max_pool2d`] の既定実装が非破壊拡張の fail-safe
    /// 契約（`Unsupported`）を満たすことを確認する（イシュー #1728）。
    #[test]
    fn max_pool2d_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![0.0; 16], &[1, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();

        let result = ops.max_pool2d(&input, &params);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::avg_pool2d`] の既定実装が非破壊拡張の fail-safe
    /// 契約（`Unsupported`）を満たすことを確認する（イシュー #1728）。
    #[test]
    fn avg_pool2d_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![0.0; 16], &[1, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();

        let result = ops.avg_pool2d(&input, &params, true);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::adaptive_avg_pool2d`] の既定実装が非破壊拡張の
    /// fail-safe 契約（`Unsupported`）を満たすことを確認する
    /// （イシュー #1728）。
    #[test]
    fn adaptive_avg_pool2d_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![0.0; 16], &[1, 1, 4, 4]).unwrap();

        let result = ops.adaptive_avg_pool2d(&input, [2, 2]);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::adaptive_max_pool2d`] の既定実装が非破壊拡張の
    /// fail-safe 契約（`Unsupported`）を満たすことを確認する
    /// （イシュー #2160）。
    #[test]
    fn adaptive_max_pool2d_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![0.0; 16], &[1, 1, 4, 4]).unwrap();

        let result = ops.adaptive_max_pool2d(&input, [2, 2]);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`Pool2dParams::new`] が padding 上限（`padding <=
    /// kernel_size/2`）境界を正しく検査することを確認する
    /// （イシュー #1728・設計 doc §3）。
    #[test]
    fn pool2d_params_padding_boundary() {
        // k=2 の場合 2p<=2 (p<=1) が上限。p=1 は許可・p=2 は拒否。
        assert!(Pool2dParams::new([2, 2], None, [1, 1], [1, 1]).is_ok());
        assert!(Pool2dParams::new([2, 2], None, [2, 2], [1, 1]).is_err());
    }

    /// [`Pool2dParams::new`] の kernel_size／stride／dilation ゼロ拒否
    /// を確認する（イシュー #1728）。
    #[test]
    fn pool2d_params_rejects_zero_sizes() {
        assert!(Pool2dParams::new([0, 2], None, [0, 0], [1, 1]).is_err());
        assert!(Pool2dParams::new([2, 2], Some([0, 1]), [0, 0], [1, 1]).is_err());
        assert!(Pool2dParams::new([2, 2], None, [0, 0], [0, 1]).is_err());
    }

    /// [`BackendOps::min`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1720）。
    #[test]
    fn min_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap();

        let result = ops.min(&input, Some(1));

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::argmax`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1720）。
    #[test]
    fn argmax_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap();

        let result = ops.argmax(&input, Some(1));

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::argmin`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1720）。
    #[test]
    fn argmin_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap();

        let result = ops.argmin(&input, Some(1));

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::one_hot`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1755）。
    #[test]
    fn one_hot_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let index = Tensor::<i32>::new(vec![0, 2, 1, 1], &[2, 2]).unwrap();

        let result = ops.one_hot(&index, 3);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::unique`] の既定実装が非破壊拡張の fail-safe 契約
    /// （`Unsupported`）を満たすことを確認する（イシュー #1734）。
    #[test]
    fn unique_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 1.0], &[2, 2]).unwrap();

        let result = ops.unique(&input);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::unique_ext`] の既定実装が非破壊拡張の fail-safe
    /// 契約（`Unsupported`）を満たすことを確認する（イシュー #2153）。
    #[test]
    fn unique_ext_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let input = Tensor::new(vec![3.0, 1.0, 2.0, 1.0], &[2, 2]).unwrap();

        let result = ops.unique_ext(&input, None, false);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));

        let result_dim = ops.unique_ext(&input, Some(0), true);
        assert!(matches!(result_dim, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::captured_segment_key`]／[`BackendOps::
    /// run_captured_sgd_step_segment`] の既定実装が非破壊拡張の
    /// fail-safe 契約（前者は `Ok(None)`・後者は `Err(Unsupported)`）を
    /// 満たすことを確認する（イシュー #1349）。`MockOps` は CUDA Graph
    /// 機構を持たないため、graph 非対応バックエンド・opt-in OFF の既定
    /// 状態を模す。
    #[test]
    fn captured_segment_key_default_is_none() {
        let ops = MockOps(Device::Cpu);
        let buf = empty_device_buffer(Device::Cpu);
        let key = ops.captured_segment_key(&[&buf], 0);
        assert!(matches!(key, Ok(None)));
    }

    /// 区間テーブル版 `*_step_device_grouped` の既定実装は `Unsupported` で、
    /// 対象バッファを一切変更しない（イシュー #3837）。capability も既定 `false`。
    #[test]
    fn grouped_step_defaults_are_unsupported_and_have_no_effect() {
        let ops = MockOps(Device::Cpu);
        assert!(!ops.supports_grouped_optimizer_step());
        let mut param = empty_device_buffer(Device::Cpu);
        let grad = empty_device_buffer(Device::Cpu);
        let token = DispatchFailureCell::new();
        let sgd = SgdStepConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: true,
        };
        let seg = [SgdStepSegment {
            numel: 0,
            lr: 0.1,
            weight_decay: 0.0,
        }];
        assert!(matches!(
            ops.sgd_step_device_grouped(&mut param, &grad, None, &sgd, &seg),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.sgd_step_device_grouped_tracked(&mut param, &grad, None, &sgd, &seg, &token),
            Err(BackendError::Unsupported(_))
        ));
        let adam = AdamStepConfig {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_factor: 1.0,
            step_size: 0.1,
            bias_correction2_sqrt: 1.0,
            kind: AdamStepKind::Coupled,
        };
        let aseg = [AdamStepSegment {
            numel: 0,
            step_size: 0.1,
            weight_decay: 0.0,
            decay_factor: 1.0,
        }];
        let mut m = empty_device_buffer(Device::Cpu);
        let mut v = empty_device_buffer(Device::Cpu);
        assert!(matches!(
            ops.adam_step_device_grouped_tracked(
                &mut param,
                &grad,
                LambMoments {
                    m: &mut m,
                    v: &mut v
                },
                &adam,
                &aseg,
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::run_captured_sgd_step_segment`] の既定実装は区間
    /// 本体（SGD 更新）を一切実行せずに `Unsupported` を返す（呼び出し元
    /// の契約「`captured_segment_key` が `Some` を返したときのみ呼ぶ」が
    /// 守られていれば到達しない経路だが、契約違反時も二重実行等の副作用
    /// を起こさないことを固定する）。`param` が変化しないことで「本体
    /// 未実行」を確認する（codex-review P0 指摘対応で `body` クロージャ
    /// を廃したため、旧テストの `call_count` の代わりに副作用の不在を
    /// 直接観測する）。
    #[test]
    fn run_captured_sgd_step_segment_default_is_unsupported_and_has_no_effect() {
        let ops = MockOps(Device::Cpu);
        let key = SegmentKey {
            generation: 0,
            config_key: 0,
            resources: vec![SegmentResource { addr: 0, numel: 0 }],
        };
        let mut param = empty_device_buffer(Device::Cpu);
        let grad = empty_device_buffer(Device::Cpu);
        let config = SgdStepConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: true,
        };
        let token = DispatchFailureCell::new();
        let result =
            ops.run_captured_sgd_step_segment(key, &mut param, &grad, None, &config, &token);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// `&dyn BackendOps` 経由でも新規デフォルトメソッドを呼べる
    /// （object-safety が壊れていない）ことを確認する（`run_captured_
    /// sgd_step_segment` が object-safe な形で trait に追加できている
    /// ことの回帰ガード）。
    #[test]
    fn captured_segment_methods_are_object_safe() {
        let ops = MockOps(Device::Cpu);
        let dyn_ops: &dyn BackendOps = &ops;
        let buf = empty_device_buffer(Device::Cpu);
        assert!(matches!(dyn_ops.captured_segment_key(&[&buf], 0), Ok(None)));
    }
    /// [`BackendOps::gemm_checksum`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1339。`mse_loss_default_is_unsupported` と同型のガード）。
    #[test]
    fn gemm_checksum_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 2.0], &[1, 2]).unwrap();
        let b = Tensor::new(vec![1.0, 2.0], &[2, 1]).unwrap();

        let result = ops.gemm_checksum(&a, &b, ChecksumReadout::ChecksumOnly);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::rmsnorm`] の既定実装が fail-safe
    /// （[`BackendError::Unsupported`]）を返すことを確認する（イシュー
    /// #1596。`mse_loss_default_is_unsupported` と同型）。
    #[test]
    fn rmsnorm_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[1, 3]).unwrap();

        let result = ops.rmsnorm(&x, None, 1e-6);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::layer_norm`] の既定実装が fail-safe を返すことを
    /// 確認する（イシュー #1596）。
    #[test]
    fn layer_norm_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0], &[1, 3]).unwrap();

        let result = ops.layer_norm(&x, None, None, 1e-5);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// [`BackendOps::batch_norm_train`]／[`BackendOps::batch_norm_infer`]
    /// の既定実装が fail-safe（[`BackendError::Unsupported`]）を返す
    /// ことを確認する（イシュー #1732。`layer_norm_default_is_unsupported`
    /// と同型のガード）。
    #[test]
    fn batch_norm_default_is_unsupported() {
        let ops = MockOps(Device::Cpu);
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let mean = Tensor::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::new(vec![1.0, 1.0], &[2]).unwrap();

        let train_result = ops.batch_norm_train(&x, None, None, 1e-5);
        assert!(matches!(train_result, Err(BackendError::Unsupported(_))));

        let infer_result = ops.batch_norm_infer(&x, &mean, &var, None, None, 1e-5);
        assert!(matches!(infer_result, Err(BackendError::Unsupported(_))));
    }

    /// RNN／LSTM／GRU セル演算（イシュー #1647）の 5 メソッドすべてが
    /// 既定実装で `BackendError::Unsupported` を返すことを確認する
    /// （`gemm_checksum_default_is_unsupported` と同型のガード。
    /// `fandhe_ai_autodiff::var::{rnn_cell,lstm_cell,gru_cell}` はこの
    /// 契約に依存してホスト参照実装〈`eval.rs`〉へフォールバックする）。
    #[test]
    fn rnn_cell_ops_default_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let b = 2usize;
        let hidden = 3usize;
        let pre4h = Tensor::new(vec![0.0f32; b * 4 * hidden], &[b, 4 * hidden]).unwrap();
        let pre3h = Tensor::new(vec![0.0f32; b * 3 * hidden], &[b, 3 * hidden]).unwrap();
        let bh = Tensor::new(vec![0.0f32; b * hidden], &[b, hidden]).unwrap();

        assert!(matches!(
            ops.lstm_pointwise(&pre4h, &bh),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.lstm_hidden_backward(&bh, &bh, &bh),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.lstm_cell_backward(&pre3h, &bh, &bh),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.gru_pointwise(&pre3h, &pre3h, &bh),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.gru_backward(&pre3h, &bh, &bh, &bh),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::linalg_*`]（7 メソッド）の既定実装がいずれも
    /// fail-safe（[`BackendError::Unsupported`]）を返すことを確認する
    /// （イシュー #1621。`gemm_checksum_default_is_unsupported` と同型の
    /// 回帰ガード）。
    #[test]
    fn linalg_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![1.0, 2.0], &[2, 1]).unwrap();

        assert!(matches!(
            ops.linalg_inv(&a),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_solve(&a, &b),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_det(&a),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_cholesky(&a),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_qr(&a),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_svd(&a),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.linalg_matrix_norm(&a, MatrixNormOrd::Fro),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::var`]／[`BackendOps::vector_norm`] の既定実装が
    /// いずれも fail-safe（[`BackendError::Unsupported`]）を返すことを
    /// 確認する（イシュー #1723。`linalg_defaults_are_unsupported` と
    /// 同型の回帰ガード）。
    #[test]
    fn var_vector_norm_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

        assert!(matches!(
            ops.var(&a, None, 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.vector_norm(&a, VectorNormOrd::L1, None),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.vector_norm(&a, VectorNormOrd::L2, Some(0)),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// [`BackendOps::logsumexp`]／[`BackendOps::vector_norm_p`] の既定
    /// 実装がいずれも fail-safe（[`BackendError::Unsupported`]）を
    /// 返すことを確認する（イシュー #2147。`var_vector_norm_defaults_
    /// are_unsupported` と同型の回帰ガード）。
    #[test]
    fn logsumexp_vector_norm_p_defaults_are_unsupported() {
        let ops = MockOps(Device::Cpu);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

        assert!(matches!(
            ops.logsumexp(&a, None),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.vector_norm_p(&a, 3.0, None),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ops.vector_norm_p(&a, 3.0, Some(0)),
            Err(BackendError::Unsupported(_))
        ));
    }

    /// `typed_ops_f64`／`typed_ops_f16`／`typed_ops_bf16` の 3 accessor が
    /// いずれも既定で `None`（f64/f16/bf16 演算未対応）を返すことを確認
    /// する（イシュー #1687・非破壊拡張の fail-closed 既定値回帰ガード）。
    #[test]
    fn typed_ops_accessors_default_to_none() {
        let ops = MockOps(Device::Cpu);
        assert!(ops.typed_ops_f64().is_none());
        assert!(ops.typed_ops_f16().is_none());
        assert!(ops.typed_ops_bf16().is_none());
    }

    /// `cast_ops` accessor が既定で `None`（dtype 変換未対応）を返す
    /// ことを確認する（イシュー #1750・非破壊拡張の fail-closed 既定値
    /// 回帰ガード。`typed_ops_accessors_default_to_none` と同型）。
    #[test]
    fn cast_ops_accessor_defaults_to_none() {
        let ops = MockOps(Device::Cpu);
        assert!(ops.cast_ops().is_none());
    }

    /// [`CastOps`] の positive-path テスト用スタブ（イシュー #1750）。
    /// 全メソッドを既定実装（`Unsupported`）のまま使う——`TypedF64StubOps`
    /// と異なり `CastOps` は全メソッドに既定実装を持つため、空の impl
    /// ブロックだけで `&Self → &dyn CastOps` の coercion・dyn 呼び出し
    /// が実際に機能することを検証できる。
    struct CastOpsStub;
    impl CastOps for CastOpsStub {}

    /// `cast_ops` を `Some(self.0)` へオーバーライドする `BackendOps`
    /// 実装（イシュー #1750）。`&dyn BackendOps` 経由で `CastOps` の
    /// 具象実装へ実際に到達できることを検証する
    /// （`OpsWithTypedF64` と同型のオーバーライドパターン）。
    struct OpsWithCastOps(CastOpsStub);

    impl BackendOps for OpsWithCastOps {
        fn device(&self) -> Device {
            Device::Cpu
        }

        fn cast_ops(&self) -> Option<&dyn CastOps> {
            Some(&self.0)
        }

        fn gemm(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: gemm".into()))
        }

        fn add(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: add".into()))
        }

        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: mul".into()))
        }

        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: relu".into()))
        }

        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: sum".into()))
        }

        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("mock: max".into()))
        }
    }

    /// `cast_ops` accessor が `&dyn BackendOps` 経由で具象 `CastOps`
    /// 実装まで到達することを検証する（イシュー #1750）。
    #[test]
    fn cast_ops_accessor_reaches_concrete_impl_through_dyn_backend_ops() {
        let stub = OpsWithCastOps(CastOpsStub);
        let ops: &dyn BackendOps = &stub;

        let a = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let result = ops
            .cast_ops()
            .expect("cast_ops should be Some for OpsWithCastOps")
            .cast_f32_to_f64(&a);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// `Box<dyn BackendOps + Send>` が成立し続けることを直接検証する
    /// （`fandhe_ai_autodiff::Tape.ops` と同じ型。イシュー #1687の
    /// `typed_ops_*` accessor 追加が object safety・`Send` 境界の両方を
    /// 壊していないことの回帰ガード）。
    fn assert_object_safe_send(_ops: Box<dyn BackendOps + Send>) {}

    #[test]
    fn backend_ops_boxed_with_send_is_object_safe() {
        assert_object_safe_send(Box::new(MockOps(Device::Cpu)) as Box<dyn BackendOps + Send>);
    }

    /// `typed_ops_f64` accessor が `&dyn BackendOps` 経由で具象
    /// `TypedOps<f64>` 実装まで到達することを検証する（イシュー #1687）。
    /// `&Self → &dyn TypedOps<f64>` の coercion・`TypedOps<f64>` の dyn
    /// 互換性・`dyn BackendOps` からの accessor 経由呼び出しの 3 点が
    /// 実際にコンパイル・実行できることの機械検証（#1697 が同じ
    /// オーバーライドパターンを使う前提の裏付け）。
    #[test]
    fn typed_ops_f64_accessor_reaches_concrete_impl_through_dyn_backend_ops() {
        let stub = OpsWithTypedF64(TypedF64StubOps);
        let ops: &dyn BackendOps = &stub;

        let a = Tensor::new(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![5.0f64, 6.0, 7.0, 8.0], &[2, 2]).unwrap();

        let result = ops
            .typed_ops_f64()
            .expect("typed_ops_f64 should be Some for OpsWithTypedF64")
            .gemm(&a, &b);
        assert!(matches!(result, Err(BackendError::Unsupported(_))));
    }

    /// `gemm_batched`／`gemm_batched_fp32_strict` の既定合成実装
    /// （イシュー #1715）を検証するための、実際に 2 次元 GEMM を計算する
    /// テスト用 `BackendOps`。`MockOps` は `gemm` が常に `Unsupported` を
    /// 返すため既定合成の per-batch 委譲を検証できず、本構造体を別途
    /// 用意する（naive 三重ループ。`f32::mul_add` で CPU 参照実装の FMA
    /// 契約〈`.claude/rules/coding-rust.md`〉に揃える）。
    struct NaiveMockOps;

    impl NaiveMockOps {
        fn naive_gemm_2d(a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            let out_shape = crate::ops_shape::gemm_out_shape(a.shape(), b.shape())
                .map_err(BackendError::ShapeMismatch)?;
            let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
            let a_s = a.as_slice().expect("gemm input must be contiguous in test");
            let b_s = b.as_slice().expect("gemm input must be contiguous in test");
            let mut out = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc = a_s[i * k + kk].mul_add(b_s[kk * n + j], acc);
                    }
                    out[i * n + j] = acc;
                }
            }
            Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
        }
    }

    impl BackendOps for NaiveMockOps {
        fn device(&self) -> Device {
            Device::Cpu
        }

        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Self::naive_gemm_2d(a, b)
        }

        fn add(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: add".into()))
        }

        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: mul".into()))
        }

        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: relu".into()))
        }

        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: exp".into()))
        }

        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: tanh".into()))
        }

        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: sum".into()))
        }

        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            Err(BackendError::Unsupported("naive mock: max".into()))
        }
    }

    #[test]
    fn gemm_batched_rank2_delegates_to_gemm() {
        let ops = NaiveMockOps;
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = Tensor::new((1..=12).map(|x| x as f32).collect(), &[3, 4]).unwrap();
        let batched = ops.gemm_batched(&a, &b).unwrap();
        let direct = ops.gemm(&a, &b).unwrap();
        assert_eq!(batched.shape(), direct.shape());
        assert_eq!(batched.as_slice().unwrap(), direct.as_slice().unwrap());
    }

    #[test]
    fn gemm_batched_matches_per_batch_gemm() {
        // B=2・m=2・k=3・n=2 のバッチ行列積が、各バッチを個別に
        // `gemm`（2 次元）へ渡した結果と要素単位で完全一致することを
        // 検証する（既定合成実装の bit 同一契約）。
        let ops = NaiveMockOps;
        let a = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 2, 3]).unwrap();
        let b = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 3, 2]).unwrap();

        let batched = ops.gemm_batched(&a, &b).unwrap();
        assert_eq!(batched.shape(), &[2, 2, 2]);

        for i in 0..2 {
            let a_i = a.narrow(0, i, 1).unwrap().reshape(&[2, 3]).unwrap();
            let b_i = b.narrow(0, i, 1).unwrap().reshape(&[3, 2]).unwrap();
            let expected = ops.gemm(&a_i, &b_i).unwrap();
            let got = batched.narrow(0, i, 1).unwrap().reshape(&[2, 2]).unwrap();
            assert_eq!(got.as_slice().unwrap(), expected.as_slice().unwrap());
        }
    }

    #[test]
    fn gemm_batched_broadcasts_lhs_batch() {
        // lhs=[1,2,3]（バッチ 1）・rhs=[2,3,2]（バッチ 2）。
        // lhs はバッチ 0 の内容が両方の出力バッチへ繰り返し使われる。
        let ops = NaiveMockOps;
        let a = Tensor::new(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], &[1, 2, 3]).unwrap();
        let b = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 3, 2]).unwrap();

        let batched = ops.gemm_batched(&a, &b).unwrap();
        assert_eq!(batched.shape(), &[2, 2, 2]);

        let a_2d = a.reshape(&[2, 3]).unwrap();
        for i in 0..2 {
            let b_i = b.narrow(0, i, 1).unwrap().reshape(&[3, 2]).unwrap();
            let expected = ops.gemm(&a_2d, &b_i).unwrap();
            let got = batched.narrow(0, i, 1).unwrap().reshape(&[2, 2]).unwrap();
            assert_eq!(got.as_slice().unwrap(), expected.as_slice().unwrap());
        }
    }

    #[test]
    fn gemm_batched_shape_mismatch_is_shape_mismatch_error() {
        let ops = NaiveMockOps;
        let a = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 2, 3]).unwrap();
        let b = Tensor::new((0..16).map(|x| x as f32).collect(), &[2, 4, 2]).unwrap();
        let err = ops.gemm_batched(&a, &b).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn gemm_batched_zero_batch_returns_empty_output() {
        let ops = NaiveMockOps;
        let a = Tensor::new(Vec::<f32>::new(), &[0, 2, 3]).unwrap();
        let b = Tensor::new(Vec::<f32>::new(), &[0, 3, 2]).unwrap();
        let out = ops.gemm_batched(&a, &b).unwrap();
        assert_eq!(out.shape(), &[0, 2, 2]);
        assert_eq!(out.numel(), 0);
    }

    #[test]
    fn gemm_batched_fp32_strict_matches_gemm_batched_for_backend_without_tf32() {
        // TF32 の概念を持たない CPU 相当のバックエンドでは
        // `gemm_batched_fp32_strict` は `gemm_batched` と同一結果になる
        // （既定 `gemm_fp32_strict` が `gemm` へ委譲するため）。
        let ops = NaiveMockOps;
        let a = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 2, 3]).unwrap();
        let b = Tensor::new((0..12).map(|x| x as f32).collect(), &[2, 3, 2]).unwrap();
        let standard = ops.gemm_batched(&a, &b).unwrap();
        let strict = ops.gemm_batched_fp32_strict(&a, &b).unwrap();
        assert_eq!(standard.as_slice().unwrap(), strict.as_slice().unwrap());
    }

    #[test]
    fn normalize_batched_operand_rejects_rank_below_2() {
        // PR #1810 codex-review 指摘: `pub` 公開面である
        // `normalize_batched_operand` は呼び出し元の契約（rank≥2 の shape
        // のみ渡す）に依存せず、rank 0（スカラー）・rank 1 の入力を自前で
        // 検出して `Err` を返さなければならない（`operand_rank - 2` の
        // `usize` 減算アンダーフローによる panic・範囲外スライス参照を
        // 防ぐため）。
        let scalar = Tensor::new(vec![1.0f32], &[]).unwrap();
        let err = normalize_batched_operand(&scalar, &[2], 3, 4).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: 0
            })
        ));

        let rank1 = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        let err = normalize_batched_operand(&rank1, &[2], 3, 4).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: 1
            })
        ));
    }

    #[test]
    fn normalize_batched_operand_rejects_batch_shape_element_count_overflow() {
        // PR #1810 codex-review 指摘: `out_batch_shape` の要素数積を
        // 未検証の `iter().product()` で計算すると、正常な rank≥2 の
        // `operand` を渡していても `out_batch_shape` に
        // `[usize::MAX, 2]` のような値が混入した場合、オーバーフロー
        // チェック有効ビルドでは `broadcast_to`／`reshape` へ到達する
        // 前に乗算自体が panic する。`checked_numel` 経由の事前検査で
        // `Err(ShapeError::ElementCountOverflow)` を返すことを確認する。
        let operand = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let err = normalize_batched_operand(&operand, &[usize::MAX, 2], 2, 2).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn normalize_batched_operand_rejects_byte_size_overflow_without_element_count_overflow() {
        // PR #1810 codex-review P1 指摘: `out_batch_shape =
        // [isize::MAX as usize / 4 + 1]`・rows = cols = 1 は、要素数積
        // （`checked_numel`。`usize` の範囲）自体はオーバーフローしない
        // が、f32 としてのバイトサイズ（`numel * 4`）は `isize::MAX` を
        // 超えるため `Vec::<f32>::with_capacity` が capacity overflow
        // で panic しうる。`checked_numel_for::<f32>` による事前検査で
        // panic せず `Err(ShapeError::ElementCountOverflow)` を返す
        // ことを確認する（broadcast 分岐に到達する rank≥2 operand で
        // 再現）。
        let huge = isize::MAX as usize / 4 + 1;
        let operand = Tensor::new(vec![1.0f32], &[1, 1]).unwrap();
        let err = normalize_batched_operand(&operand, &[huge], 1, 1).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn normalize_batched_operand_rejects_trailing_dims_mismatch_before_materialization() {
        // PR #1810 codex-review P1 指摘: 1 要素を `[H, 1, 1]`
        // （H = isize::MAX / 4 + 1）へ broadcast した view（実データは
        // 1 要素のまま）に `rows = cols = 0` を渡すと、`full_shape =
        // [H, 0, 0]` のバイトサイズ検査は通過するが、末尾 2 軸が一致
        // しないまま `contiguous()` へ進むと H 個の f32 を確保しようと
        // して panic する。末尾 2 軸の不一致を実体化前に
        // `MatmulDimMismatch` として拒否することを確認する。
        let huge = isize::MAX as usize / 4 + 1;
        let one = Tensor::new(vec![1.0f32], &[1, 1, 1]).unwrap();
        let view = one.broadcast_to(&[huge, 1, 1]).unwrap();
        let err = normalize_batched_operand(&view, &[huge], 0, 0).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::MatmulDimMismatch { .. })
        ));
    }

    /// [`checked_gemm_batched_output_len`] 単体の境界値検証（PR #1810
    /// codex-review P1 是正）。`batch_len * m * n` 自体は `usize` の
    /// 範囲に収まっても、`f32` 要素込みのバイトサイズが `Vec` の
    /// allocation 上限（`isize::MAX` バイト）を超える場合は
    /// `ElementCountOverflow` を返す（実際の確保を試みない）。
    #[test]
    fn checked_gemm_batched_output_len_rejects_byte_size_overflow() {
        let huge_batch = isize::MAX as usize / 4 + 1;
        let err = checked_gemm_batched_output_len(huge_batch, 1, 1).unwrap_err();
        assert_eq!(err, ShapeError::ElementCountOverflow);
    }

    #[test]
    fn checked_gemm_batched_output_len_rejects_usize_overflow() {
        let err = checked_gemm_batched_output_len(usize::MAX, 2, 2).unwrap_err();
        assert_eq!(err, ShapeError::ElementCountOverflow);
    }

    #[test]
    fn checked_gemm_batched_output_len_accepts_in_range_size() {
        assert_eq!(checked_gemm_batched_output_len(3, 4, 5).unwrap(), 60);
    }

    /// [`default_gemm_batched`]（CUDA／Metal が経由する既定合成実装）
    /// 経由でも、出力バイトサイズが `isize::MAX` を超える巨大なバッチ
    /// 次元は実際の確保を試みずに `BackendError::ShapeMismatch` を
    /// 返す（`k = 0` の shape でテスト自体は実データを確保しない）。
    #[test]
    fn gemm_batched_huge_batch_output_bytes_overflow_is_shape_mismatch_not_panic() {
        let huge_batch = isize::MAX as usize / 4 + 1;
        let ops = NaiveMockOps;
        let a = Tensor::new(Vec::<f32>::new(), &[huge_batch, 1, 0]).unwrap();
        let b = Tensor::new(Vec::<f32>::new(), &[huge_batch, 0, 1]).unwrap();
        let err = ops.gemm_batched(&a, &b).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }
}
