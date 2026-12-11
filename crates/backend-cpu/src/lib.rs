//! CPU バックエンド（参照実装）。
//!
//! `tensor-core` の演算グラフノードを CPU カーネルへ変換して実行する。バックエンド切替は feature フラグなしの
//! cfg ベース（PoC-v2-5。REQ-2）で、本バックエンドは無条件に有効な数値一致の参照点となる。並列化は許容依存の
//! `rayon`（`.claude/rules/deps-policy.md`。spec 根拠: `docs/spec/05-tasks.md` TASK-1.1・TASK-1.6）。
//!
//! - 数値契約: `backend-cuda` / `backend-metal` とは統一複合判定「相対誤差 1e-3 未満 または
//!   絶対誤差 1e-5 未満」で一致を検証する。丸めは GPU 側の既定 FMA 契約に合わせ `f32::mul_add`
//!   を用い、手動境界検査は最適化を理由に省かない（REQ-8。`.claude/rules/coding-rust.md`）。
//! - GEMM: [`gemm`] は naive / blocked / rayon 並列の段階比較の参照点（[`gemm::BlockSizes`]）。
//!   [`mod@gemm_blis`] は BLIS 5-loop・A/B packing・実行時 CPU 検出（NEON / AVX2 / AVX-512）の
//!   dispatch。epilogue（bias・activation）融合は [`gemm_blis::gemm_blis_bias_act_parallel`]。
//! - カーネル: `elementwise`・[`reduction`]・[`fused_elementwise`]（elementwise 連鎖の単一パス
//!   評価。数値契約は per-op カーネルと同一）・[`rmsnorm`]・[`softmax`]（exp は標準 `f32::exp`）。
//!   [`parity`] は統一複合判定と FMA 契約参照 matmul で、CUDA / Metal とのペア検証が共用する。
//! - trait 実装: [`device::CpuDeviceProvider`]（`DeviceProvider`）・[`memory::CpuMemory`]
//!   （`MemoryOps`・`MemoryStats`）・[`ops::CpuBackendOps`]（`BackendOps`）。
//! - `CpuMemory` の移行手引き: `Arc<AllocationTracker>` を共有する非 `Copy` 型。unit struct 構築は
//!   [`CpuMemory::new()`]（または `default()`）へ、`Copy` 依存は `clone()` へ移す（同一計測系列〈ピーク値〉の共有）。

//! - スレッド数: `thread_limit` が大コア数を判定（判定不能時はフォールバック。診断用に
//!   [`ThreadLimitReport`]／[`thread_limit_report()`] のみ公開）し、`gemm_blis` 並列 GEMM の
//!   既定並列度を単一 const ゲート `thread_limit::BIG_CORE_LIMIT_ENABLED` で制限する
//!   （`docs/perf/cpu-gemm-default-thread-limit.md`）。
//! - 並列化戦略: `gemm_blis` は (mc, nc) 2D job 動的分配（`GemmDriverVariant::TwoDDynamic`。静的行パネル分割
//!   `par_chunks_mut` に代わる）を単一 const ゲート `gemm_blis::TWO_D_DYNAMIC_PRODUCTION_ENABLED` で採用する
//!   （`docs/perf/cpu-gemm-2d-dynamic-partition-ab.md`）。
//! - 型別 `TypedOps`: `typed_f64` は自己完結の f64 実装、`typed_f16`・`typed_bf16` は f32 へ昇格して
//!   既存 f32 カーネルへ委譲し 1 回丸める。f32 経路本体は変更しない
//!   （`docs/backend-dtype-dispatch-design.md`）。

mod batch_norm;
mod bce;
mod cast;
mod constant_pad;
mod device;
mod elementwise;
pub mod fused_elementwise;
mod gather_scatter;
pub mod gemm;
pub mod gemm_blis;
mod grad_reduce;
// conv1d→relu→マスク加算→時間軸 max 融合 Op の CPU 実装（テスト・計測が `pub` 関数を直接呼ぶ）。
#[doc(hidden)]
pub mod conv_pool_fused;
// conv 逆伝播 dX のスクラッチ融合（計測器・bit 一致テストが `pub` 関数を直接呼ぶ）。
#[doc(hidden)]
pub mod conv_bwd_dx_fused;
// イシュー #1764: Conv2d forward／backward（im2col＋GEMM。設計 `docs/
// conv-ops-design.md`）の CPU 実装本体。`BackendOps::im2col`／`col2im`
// の CPU override（`ops.rs`）から呼ばれる。`conv2d` 自身は override
// せず（既定 `Unsupported`）、`autodiff::conv2d_with_fallback` の
// 段階的合成（`im2col` → `gemm_batched`〈BLIS〉→ `add`）を使う。
mod im2col;
mod interpolate;
// イシュー #1728: MaxPool／AvgPool／AdaptiveAvgPool（1d／2d）の CPU
// 参照実装（`docs/pooling-ops-design.md` §9）。
mod pooling;
mod scalar_elementwise;
mod scan;
mod unique;
// イシュー #1576: GB10（DGX Spark GB10）小形状 GEMM の大コア OS
// affinity 自機判定（`crate::thread_limit`〈スレッド数制限のみ・
// #1364 REJECT 確定〉とは独立の別系統機構。既定 OFF）。
// `crate::gemm_blis::gemm_blis_parallel_with_transpose`／
// `gemm_blis_bias_act_parallel` から呼ばれる。
mod gb10_affinity;
// イシュー #1290: `gemm --mode reuse --phases`（framework-compare。
// #1182）の `matmul` 区間内訳（alloc_c／kernel／tensor_wrap／host_copy／
// checksum）を実測分解する CPU 側診断テスト。`crate::gemm_blis::
// gemm_blis_parallel`（`pub`）・`crate::ops::CpuBackendOps`（`pub(crate)`
// フィールドは使わないが `crate::ops` 内部の型として到達）へ結線する
// ため、CUDA `gemm_reuse_phase_diag_tests`（#1182）・Metal 同名ファイル
// （#1189）と同じ理由でクレートルートの兄弟モジュールとして配置する。
#[cfg(test)]
mod gemm_reuse_phase_diag_tests;
// イシュー #1319: `docs/cpu-gemm-prefetch-decision.md`（#489・#751）の
// 「原則不要（HW ストリームプリフェッチャー任せ）」格下げ判断を覆す
// 帯域律速根拠の有無を実測する診断テスト（候補 2 `vld1q_f32_x3` 経路
// prefetch）。`crate::gemm_blis::microkernel::NeonKernel`（`pub`）へ
// 到達するためクレートルートの兄弟モジュールとして配置する
// （`gemm_reuse_phase_diag_tests` と同じ配置理由）。`unsafe asm!` は
// 本ファイル・本番経路のいずれにも追加しない（着手にはユーザー承認が
// 必要）。`NeonKernel` は aarch64 限定型（`microkernel.rs` の
// `#[cfg(target_arch = "aarch64")]`）のため、本モジュールも同条件で
// 限定する（x86_64 では `cargo check --target x86_64-unknown-linux-gnu`
// がクレート全体をスキップせず正常終了する）。
#[cfg(all(test, target_arch = "aarch64"))]
mod gemm_prefetch_bandwidth_diag_tests;
mod huber;
mod kl_div;
pub mod layer_norm;
pub mod linalg;
pub mod memory;
mod mse;
mod nll;
mod ops;
mod paged_kv;
pub mod parity;
pub mod reduction;
pub mod rmsnorm;
mod rnn_cell;
mod small_shape_thread_cap;
mod sort_topk;
mod typed_f16;
// イシュー #1587: Arm SME（Scalable Matrix Extension）の実行時検出
// （fail-closed。macOS sysctl／Linux /proc/cpuinfo・rdsvl による SVL 確認）。
// `gemm_blis::microkernel::SmeKernel::try_new` から呼ばれる。診断専用の
// `SmeReport`／`sme_report()` のみ公開し facade へは昇格しない
// （`thread_limit::ThreadLimitReport` と同型の位置づけ）。
mod sme_detect;
pub mod softmax;
mod thread_limit;
// イシュー #2385: `gb10_affinity`・`thread_limit` の単体テストが使う一時ディレクトリ
// RAII ガード（一意名＋排他作成）。テスト専用。
#[cfg(test)]
mod test_temp_dir;
// イシュー #1697（親 #1649）: `TypedOps<f64>` の CPU 実装。f32 の
// `elementwise`／`reduction`／`gemm` 本体とは自己完結（モジュール冒頭
// コメント参照）で、`ops::CpuBackendOps::typed_ops_f64()` accessor から
// のみ到達する。
mod typed_f64;
// イシュー #1699（親 #1649）: `fandhe_ai_tensor_core::TypedOps<half::bf16>`
// の CPU 実装。既存 f32 カーネル（`elementwise`/`gemm`/`gemm_blis`/
// `reduction`）を変更せず、bf16⇄f32 昇格・丸めの薄いラッパーとして
// `crate::ops::CpuBackendOps` へ `impl TypedOps<bf16>` する
// （`crate::ops` の `pub(crate) fn reduce_error_to_backend_error` へ
// 到達するためクレートルートの兄弟モジュールとして配置する）。
mod typed_bf16;

pub use batch_norm::{BatchNormError, run_batch_norm_infer_f32, run_batch_norm_train_f32};
pub use device::CpuDeviceProvider;
pub use elementwise::{
    add, add_slice, exp, exp_slice, mul, mul_slice, relu, relu_slice, tanh, tanh_slice,
};
pub use fused_elementwise::run_fused_elementwise;
pub use gb10_affinity::{Gb10AffinityReport, gb10_affinity_report};
// イシュー #4161: 推論スコープ内 jpw1 の opt-in（既定 OFF。facade では再公開しない）。
pub use gemm::{
    BlockSizes, GemmError, gemm_blocked, gemm_naive, gemm_parallel, gemm_parallel_tuned,
};
#[doc(hidden)]
pub use gemm_blis::infer_scope::{
    InferScopeJpw1Report, enter_inference_scope, infer_scope_jpw1_report,
    override_infer_scope_jpw1_for_scope,
};
pub use gemm_blis::{
    gemm_blis, gemm_blis_bias_act_parallel, gemm_blis_parallel, gemm_blis_parallel_nt,
    gemm_blis_parallel_tn, sme_production_enabled,
};
pub use layer_norm::{LayerNormError, run_layer_norm_f32};
pub use linalg::LinalgError;
pub use memory::CpuMemory;
pub use ops::CpuBackendOps;
pub use parity::{
    ABSOLUTE_RESCUE_THRESHOLD, CompareReport, ParityError, RELATIVE_TOLERANCE, assert_parity,
    assert_parity_f64, compare, compare_f64, matmul_reference_fma, matmul_reference_fma_f64,
};
pub use rmsnorm::{RmsNormError, run_rmsnorm_f32};
pub use small_shape_thread_cap::{SmallShapeCapReport, small_shape_cap_report};
pub use sme_detect::{SmeReport, sme_report};
pub use softmax::{SoftmaxError, run_log_softmax_f32, run_softmax_f32};
pub use thread_limit::{ThreadLimitReport, thread_limit_report};
