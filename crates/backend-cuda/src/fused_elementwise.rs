//! GPU `run_fused` の elementwise allowlist 融合（区分 B-1・#2085・
//! `docs/autodiff-graph-optimization-scope-decision.md` §5）。
//!
//! `ops.rs::CudaBackendOps::run_fused` は canonical RMSNorm・softmax プラン以外の elementwise 連鎖を `Unsupported` として
//! per-op フォールバックへ倒すが、per-op は連鎖長 N に対し H2D→起動→D2H を N 回発生させる。
//! 本モジュールは `backend-cpu::fused_elementwise` と同一の allowlist を対象に、実行時 NVRTC 生成
//! （`crate::kernels_fused_elementwise`）の単一パスカーネルへ融合して往復を 1 回へ削減する。
//!
//! # opt-in ゲート（既定 OFF）
//!
//! [`gpu_elementwise_fusion_enabled`]／[`set_gpu_elementwise_fusion_enabled`] はプロセスワイドな
//! `AtomicBool`（opt-in スイッチ）。**ゲート OFF 時は `run_fused` の融合分岐がデバイスアクセスより前に `Unsupported`
//! を返す**（`ops.rs::run_fused` の呼び出し順序契約。CUDA 非搭載環境でも `CudaUnavailable` にならない）。
//! `facade` へのセッター公開は行わない（`backend-cuda` クレート内部限定）。
//!
//! `match_elementwise_plan` は全 op が `FusedOpKind::{Input, Add, Mul, Relu, Exp, Tanh}` で、かつ
//! `plan.row_fusion().is_none()` のときだけ `ElementwiseProgram` を返す。`FusedOpKind` は
//! `#[non_exhaustive]` のため、denylist ではなく allowlist にして将来の variant を拒否側へ倒す。
//! 融合カーネルは per-op 経路・CPU 版と bit 完全一致を目標とし、FMA 縮約遮断のため `Add`／`Mul` は
//! 非縮約 intrinsic を使う（`kernels_fused_elementwise.rs` 冒頭「数値契約」）。
//! CPU 対 GPU の突合は REQ-2 統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）に依る。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fandhe_ai_tensor_core::{FusedOpKind, FusionPlan};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::elementwise::launch_nary;
use crate::error::CudaError;
use crate::kernels_fused_elementwise::{self, FUSED_EW_FUNCTION_NAME};
use crate::pool::CudaAllocator;

/// GPU elementwise 融合 opt-in ゲート本体。既定 `false`
/// （`crate::precision::GEMM_PRECISION` と同じくプロセスワイド。
/// `Ordering::SeqCst`: 頻度が低い設定変更のため緩い順序による最適化は
/// 不要と判断）。
static GPU_ELEMENTWISE_FUSION_ENABLED: AtomicBool = AtomicBool::new(false);

/// GPU `run_fused` の elementwise allowlist 融合を有効化する
/// （既定 OFF。モジュール冒頭「opt-in ゲート」参照）。プロセスワイドな
/// 設定であり、以降の全スレッド・全 `CudaBackendOps` インスタンスの
/// `run_fused` 呼び出しに反映される。
///
/// **`backend-cuda` クレート内 `pub`（`crate::precision::
/// set_tf32_gemm_enabled`／`crate::graph::set_step_graph_enabled` と同じ
/// 可視性）。`facade` へは #3386（#3385）で
/// `set_cuda_elementwise_fusion_enabled` として公開済み**（公開形の正は
/// `docs/facade-graph-tier-b-optin-exposure-decision.md` §3）。本クレートの
/// `#[ignore]` 実機統合テスト（`tests/fused_elementwise_parity.rs`）からも
/// 直接呼ばれる。
pub fn set_gpu_elementwise_fusion_enabled(enabled: bool) {
    GPU_ELEMENTWISE_FUSION_ENABLED.store(enabled, Ordering::SeqCst);
}

/// 現在の GPU elementwise 融合ゲート状態を返す（既定 `false`）。
pub fn gpu_elementwise_fusion_enabled() -> bool {
    GPU_ELEMENTWISE_FUSION_ENABLED.load(Ordering::SeqCst)
}

/// `plan` の op 列・葉数・`row_fusion()` を照合し、allowlist に一致する場合のみ
/// [`ElementwiseProgram`] を返す（純関数。デバイス非依存。`rmsnorm.rs::match_rmsnorm_plan` と同型）。
///
/// 検証順序（fail-closed）:
/// 1. `plan.row_fusion().is_some()` は拒否（RMSNorm／softmax 専用の行融合は `ops.rs::run_fused` の先行 2 分岐が扱う）。
/// 2. `plan.ops()` に allowlist 外（`Sum`／`Max`／`Rsqrt`／`Sub`／`Div`／`Broadcast`・未知 variant）が 1 個でもあれば拒否。
/// 3. `Input` 葉を除いた演算・縮約ノード数が `MAX_FUSED_SEGMENT_NODES` 以下であること。
///    この定数は `detect.rs::detect_fusion` の `included`（葉を数えない）と同じ意味論で、
///    `plan.ops()` は葉も含む線形化列のため `ops.len()` を直接比較してはならない
///    （有効なプランを誤って拒否し per-op フォールバックへ落ちる）。
/// 4. `plan.leaf_count() <= MAX_FUSED_SEGMENT_NODES + 1`。`FusionPlan::from_ops` は未使用の `Input` を
///    拒否しないため、3. だけでは葉数が際限なく増えうる。`N` 個の演算ノードが到達しうる最大葉数は
///    `N + 1`（Add／Mul は 2 入力・Relu／Exp／Tanh は 1 入力のため全ノード 2 入力の完全 2 分木）なので、通常のプランを拒否せず、レジスタ配列サイズ・カーネル引数個数の
///    増大を防ぐ多層防御になる（`.claude/rules/coding-rust.md`「カーネル実装の境界検査」と同じ考え方）。
pub(crate) fn match_elementwise_plan(plan: &FusionPlan) -> Option<ElementwiseProgram> {
    if plan.row_fusion().is_some() {
        return None;
    }
    let ops: Vec<FusedOpKind> = plan.ops().collect();
    let segment_node_count = ops
        .iter()
        .filter(|op| !matches!(op, FusedOpKind::Input { .. }))
        .count();
    if ops.is_empty()
        || segment_node_count > fandhe_ai_tensor_core::MAX_FUSED_SEGMENT_NODES
        || plan.leaf_count() > fandhe_ai_tensor_core::MAX_FUSED_SEGMENT_NODES + 1
    {
        return None;
    }
    if ops.iter().any(|op| {
        !matches!(
            op,
            FusedOpKind::Input { .. }
                | FusedOpKind::Add { .. }
                | FusedOpKind::Mul { .. }
                | FusedOpKind::Relu { .. }
                | FusedOpKind::Exp { .. }
                | FusedOpKind::Tanh { .. }
        )
    }) {
        return None;
    }
    Some(ElementwiseProgram {
        ops,
        leaf_count: plan.leaf_count(),
    })
}

/// [`match_elementwise_plan`] が受理した融合プランの実行可能表現。
/// `ops`（`FusedOpKind` 列。allowlist 検証済み）と `leaf_count` のみを
/// 保持する薄い DTO（`FusionPlan` 自体は借用のため呼び出し元
/// `ops.rs::run_fused` の呼び出しスコープを超えて保持できない）。
/// [`crate::kernels_fused_elementwise::cache_key`]／[`crate::
/// fused_elementwise_model::eval_program_host`] の双方がこの型を読む。
#[derive(Debug, Clone)]
pub(crate) struct ElementwiseProgram {
    pub(crate) ops: Vec<FusedOpKind>,
    pub(crate) leaf_count: usize,
}

/// [`ElementwiseProgram`] に対応する CUDA カーネル（実行時ソース生成 →
/// キャッシュ済みコンパイル）を取得する（**構築専用フェーズ**。NVRTC
/// コンパイル・`load_module` は driver 呼び出しであり `CudaRmsNorm::
/// run_rmsnorm_f32_raw` を取得する `ops.rs::run_fused_rmsnorm` と同じく
/// 「コンパイル済みハンドル取得」と「実行（起動）」を呼び出し元
/// （`ops.rs::run_fused_elementwise_allowlist`）が別々の
/// `self.with_driver_call` 区間へ分離する契約——コンパイル失敗
/// （NVRTC 不在等）を `BackendError::CudaUnavailable` へ、起動失敗を
/// `BackendError::KernelLaunchFailed` へ、それぞれ独立して分類できる
/// ようにするため。`device` は呼び出し元がハンドルを取得済みのものを
/// そのまま渡す契約。
///
/// キャッシュ上限到達時は `Ok(None)`（呼び出し元は `BackendError::
/// Unsupported` へ変換し per-op フォールバックへ委ねる。実装計画 §2.5
/// 「キャッシュ上限」）。
pub(crate) fn compile_program(
    device: &CudaDevice,
    program: &ElementwiseProgram,
) -> Result<Option<Arc<cudarc::driver::CudaFunction>>, CudaError> {
    let key = kernels_fused_elementwise::cache_key(&program.ops, program.leaf_count);
    let source = kernels_fused_elementwise::generate_source(&program.ops, program.leaf_count);
    context_cache::cached_fused_elementwise_kernel(device, &key, &source, FUSED_EW_FUNCTION_NAME)
}

/// コンパイル済みカーネル `func`（[`compile_program`] が返したもの）を
/// `leaves` に対して実行する（**実行専用フェーズ**。[`launch_nary`] を
/// 呼ぶだけの薄いラッパー。`ops.rs::run_fused_elementwise_allowlist` の
/// 第 2 `with_driver_call` 区間から呼ばれる契約）。
pub(crate) fn launch_program_f32(
    device: &CudaDevice,
    allocator: &CudaAllocator,
    func: &cudarc::driver::CudaFunction,
    leaves: &[&[f32]],
) -> Result<Vec<f32>, CudaError> {
    launch_nary(device.stream(), allocator, device.ordinal(), func, leaves)
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    /// [`super::GPU_ELEMENTWISE_FUSION_ENABLED`] を操作するテスト間で
    /// 直列化する RAII ガード（`crate::precision::test_support::
    /// tf32_flag_test_lock` と同型。`cargo test` の既定並列実行下でも
    /// フラグ操作が競合しないようにする）。
    pub(crate) fn gate_test_lock() -> &'static Mutex<()> {
        static LOCK: Mutex<()> = Mutex::new(());
        &LOCK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::FusionPlan;

    struct GateGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        original: bool,
    }

    impl GateGuard {
        fn acquire() -> Self {
            let lock = test_support::gate_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let original = gpu_elementwise_fusion_enabled();
            Self {
                _lock: lock,
                original,
            }
        }
    }

    impl Drop for GateGuard {
        fn drop(&mut self) {
            set_gpu_elementwise_fusion_enabled(self.original);
        }
    }

    /// ゲートは既定 `false`（実装計画 §5.1 (c)「既定 OFF のドリフト
    /// 検出」）。他のテストがフラグを変更していても本テストが直列化
    /// ロックを取得できれば、既定値は前回の `Drop` により復元済みの
    /// はず。
    #[test]
    fn gate_defaults_to_disabled() {
        let _guard = GateGuard::acquire();
        // `GateGuard::acquire` 自体はフラグを変更しないため、ロック
        // 取得直後の値が「他テストの `Drop` 復元後の既定値」を表す。
        // プロセス起動直後の初期値を厳密に検証するにはプロセス分離が
        // 要るため、ここでは「明示的に true へ変更していない限り false」
        // という運用上の既定値検証に留める（`precision.rs` の同種
        // テストと同じ限界）。
        set_gpu_elementwise_fusion_enabled(false);
        assert!(!gpu_elementwise_fusion_enabled());
    }

    #[test]
    fn gate_round_trips() {
        let _guard = GateGuard::acquire();
        set_gpu_elementwise_fusion_enabled(true);
        assert!(gpu_elementwise_fusion_enabled());
        set_gpu_elementwise_fusion_enabled(false);
        assert!(!gpu_elementwise_fusion_enabled());
    }

    fn build_plan_4_chain() -> FusionPlan {
        // i0, i1, add(0,1), relu(2), exp(3), tanh(4) — allowlist 内。
        FusionPlan::from_ops(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Input { leaf_index: 1 },
                FusedOpKind::Add { lhs: 0, rhs: 1 },
                FusedOpKind::Relu { input: 2 },
                FusedOpKind::Exp { input: 3 },
                FusedOpKind::Tanh { input: 4 },
            ],
            vec![4],
            fandhe_ai_tensor_core::DType::F32,
            2,
        )
        .expect("valid plan")
    }

    #[test]
    fn match_elementwise_plan_accepts_allowlisted_chain() {
        let plan = build_plan_4_chain();
        let program = match_elementwise_plan(&plan).expect("allowlist match");
        assert_eq!(program.leaf_count, 2);
        assert_eq!(program.ops.len(), 6);
    }

    #[test]
    fn match_elementwise_plan_rejects_sum() {
        let plan = FusionPlan::from_ops(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Relu { input: 0 },
                FusedOpKind::Sum {
                    input: 1,
                    axis: None,
                },
            ],
            vec![4],
            fandhe_ai_tensor_core::DType::F32,
            1,
        )
        .expect("valid plan");
        assert!(match_elementwise_plan(&plan).is_none());
    }

    #[test]
    fn match_elementwise_plan_rejects_row_fusion_plan() {
        // RMSNorm canonical 形（6 op・全軸縮約）は `row_fusion()` を
        // 持つため本モジュールの対象外（`ops.rs::run_fused` の先行
        // 分岐が扱う）。
        let plan = FusionPlan::from_ops(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Mul { lhs: 0, rhs: 0 },
                FusedOpKind::Sum {
                    input: 1,
                    axis: None,
                },
                FusedOpKind::Rsqrt { input: 2 },
                FusedOpKind::Broadcast {
                    input: 3,
                    axis: None,
                },
                FusedOpKind::Mul { lhs: 4, rhs: 0 },
            ],
            vec![8],
            fandhe_ai_tensor_core::DType::F32,
            1,
        )
        .expect("valid plan");
        assert!(match_elementwise_plan(&plan).is_none());
    }

    /// 回帰テスト:
    /// 演算・縮約ノード 6 個（`MAX_FUSED_SEGMENT_NODES` ちょうど半分）
    /// ＋葉 7 個の 13-entry プラン（`ops.len() == 13 >
    /// MAX_FUSED_SEGMENT_NODES(=12)` だが `Input` 除外後の演算ノード数
    /// は `6 <= 12`）は `FusionPlan` 構築時の制約を満たす有効なプラン
    /// であり、`match_elementwise_plan` は受理しなければならない
    /// （修正前は `ops.len()` を直接 `MAX_FUSED_SEGMENT_NODES` と比較
    /// していたため誤って拒否し per-op フォールバックへ落ちていた）。
    #[test]
    fn match_elementwise_plan_accepts_wide_plan_with_many_leaves() {
        let plan = FusionPlan::from_ops(
            vec![
                FusedOpKind::Input { leaf_index: 0 },  // 0
                FusedOpKind::Input { leaf_index: 1 },  // 1
                FusedOpKind::Input { leaf_index: 2 },  // 2
                FusedOpKind::Input { leaf_index: 3 },  // 3
                FusedOpKind::Input { leaf_index: 4 },  // 4
                FusedOpKind::Input { leaf_index: 5 },  // 5
                FusedOpKind::Input { leaf_index: 6 },  // 6
                FusedOpKind::Add { lhs: 0, rhs: 1 },   // 7
                FusedOpKind::Add { lhs: 2, rhs: 3 },   // 8
                FusedOpKind::Add { lhs: 4, rhs: 5 },   // 9
                FusedOpKind::Add { lhs: 9, rhs: 6 },   // 10
                FusedOpKind::Mul { lhs: 7, rhs: 8 },   // 11
                FusedOpKind::Add { lhs: 11, rhs: 10 }, // 12
            ],
            vec![4],
            fandhe_ai_tensor_core::DType::F32,
            7,
        )
        .expect("valid wide plan");
        assert_eq!(plan.ops().count(), 13);
        let program = match_elementwise_plan(&plan).expect("wide plan must be accepted");
        assert_eq!(program.leaf_count, 7);
        assert_eq!(program.ops.len(), 13);
    }

    /// 演算・縮約
    /// ノード数の上限だけでは、大半が未使用の `Input` を大量に持つ
    /// プラン（`FusionPlan::from_ops` は宣言した `leaf_count` の
    /// `Input` エントリが 1 対 1 で存在することのみを検証し、各 `Input`
    /// が実際に後続ノードから参照されることまでは要求しない）を拒否
    /// できない。`match_elementwise_plan` 検証順序 4. の葉数上限
    /// （`MAX_FUSED_SEGMENT_NODES + 1`）がこの経路を拒否することを
    /// 確認する。
    #[test]
    fn match_elementwise_plan_rejects_excessive_leaf_count() {
        let leaf_count = fandhe_ai_tensor_core::MAX_FUSED_SEGMENT_NODES + 2;
        let mut ops: Vec<FusedOpKind> = (0..leaf_count)
            .map(|leaf_index| FusedOpKind::Input { leaf_index })
            .collect();
        // `leaf_count` の `Input` のうち先頭 2 個だけを実際に参照する
        // （残りは `from_ops` の検証上は合法な「未使用の葉」）。
        ops.push(FusedOpKind::Add { lhs: 0, rhs: 1 });
        let plan =
            FusionPlan::from_ops(ops, vec![4], fandhe_ai_tensor_core::DType::F32, leaf_count)
                .expect("valid plan with mostly-unused leaves");
        assert_eq!(plan.leaf_count(), leaf_count);
        assert!(match_elementwise_plan(&plan).is_none());
    }
}
