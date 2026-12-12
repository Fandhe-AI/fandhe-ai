//! CPU 融合カーネル（単一パス実行器。TASK-12.1c・#163）。
//!
//! `fandhe_ai_tensor_core::fusion` が生成した elementwise 連鎖を、per-op カーネルの逐次呼び出し
//! ではなく、**出力要素ごとに 1 回のレジスタ内評価で完結する単一パス**として実行する
//! （PoC-9 `ElemwiseFuse` 方式。`docs/fusion-graph-design.md` §2.4）。
//! `fandhe_ai_tensor_core::FusionPlan` の公開 DTO アクセサ（`ops`／`output_shape`／`dtype`／
//! `leaf_count`）のみを読み、`pub(crate)` の融合 IR には依存しない（設計書 §3.4）。
//!
//! # 呼び出し元・出力ノード
//!
//! [`run_fused_elementwise`] は `BackendOps::run_fused` から薄く委譲される関数カーネルで、
//! 統合テスト（`tests/fused_elementwise_parity.rs`）が融合と非融合実行の数値一致を検証する。
//! 出力ノードは「発生順で最後の `FusedOpKind` エントリ」（`fusion::plan` の契約）。
//!
//! # 数値契約・境界検査（REQ-2・REQ-8・`.claude/rules/coding-rust.md`）
//!
//! - スカラー演算は `elementwise.rs` と完全に揃える（融合の有無で許容誤差を変えない。設計書 §4）:
//!   `add`/`mul` は `+`/`*`、`relu` は `x.max(0.0)`（NaN → 0.0）、`exp`/`tanh` は
//!   `f32::exp`/`f32::tanh`。積和畳み込みは現れないため FMA 契約は適用外。
//! - 添字アクセスは境界検査付き（`[]`）のみで `unsafe` は使わない。`FusionPlan` 構築時の検証が
//!   あっても、**性能を理由に本モジュール側の境界検査を省略しない**。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{DType, FusedOpKind, FusionPlan, ShapeError, Tensor};
use rayon::prelude::*;

use crate::elementwise::PARALLEL_THRESHOLD;

/// `plan` が表す融合済み elementwise 連鎖を `leaves` を入力として実行し、
/// 単一の出力 `Tensor<f32>` を返す。
///
/// # 実行前検証（fail-closed。設計書 §4・§5、REQ-8）
///
/// 1. `leaves.len() == plan.leaf_count()`（不一致は
///    [`BackendError::ShapeMismatch`]。設計書 §3.4「`run_fused` の
///    `leaves` の長さはこの値と一致する契約」）
/// 2. `plan.dtype() == DType::F32`（それ以外は [`BackendError::Unsupported`]。
///    現状 `FusionOp` は F32 のみを対象とするため、実運用では到達しない
///    防御的検査）
/// 3. 各 leaf が `plan.output_shape()` と同一 shape かつ contiguous
///    であること（elementwise 恒等 shape 契約。`graph.rs::FusionGraph::push`
///    が構築時に検証する契約と同じ shape を実行時にも要求する）。
///    **非 contiguous な leaf は `contiguous()` で実体化せず拒否する**
///    ——非 contiguous 連鎖は `detect_fusion` が非融合へ倒す設計
///    （`docs/fusion-graph-design.md` §1・§2.3）であり、ここで暗黙
///    実体化すると設計判断を迂回することになるため（呼び出し元
///    〈#164〉のバグを隠さない）。
pub fn run_fused_elementwise(
    plan: &FusionPlan,
    leaves: &[&Tensor<f32>],
) -> Result<Tensor<f32>, BackendError> {
    if leaves.len() != plan.leaf_count() {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch {
                expected: plan.leaf_count(),
                actual: leaves.len(),
            },
        ));
    }
    if plan.dtype() != DType::F32 {
        return Err(BackendError::Unsupported(format!(
            "run_fused_elementwise: unsupported dtype {:?} (F32 elementwise only)",
            plan.dtype()
        )));
    }

    // `FusionPlan` は reduction（`Sum`／`Max`）・`Rsqrt` を含みうるが、対応する CPU カーネルは
    // 未実装。ここで pre-scan して fail-closed に拒否し、`eval_one` の対応 arm へ到達させず
    // 「静かに誤った 0.0 を返す」経路を作らない（`.claude/rules/coding-rust.md`・`security.md` A04）。
    // `fandhe_ai_autodiff::tape::build_lazy_plan` は reduction を `push_eager` で実体化するため、
    // 実運用の `FusedOpKind` 列にこれらが混入する経路はなく、本チェックは回帰を起こさない。
    //
    // **denylist ではなく allowlist**: `FusedOpKind` は `#[non_exhaustive]` のため、名指しの
    // denylist では将来の新 variant がすり抜けて `eval_one` の `_ => 0.0` へ到達する。
    // 実装済みの elementwise 演算のみを許可し、未知の variant も安全側（拒否）へ倒す。
    if plan.ops().any(|op| {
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
        return Err(BackendError::Unsupported(
            "run_fused_elementwise: reduction (Sum/Max), Rsqrt, and any other non-elementwise \
             fused op are not yet implemented (fandhe_ai_tensor_core::fusion boundary redefinition #586 \
             extends the IR; the CPU kernel is tracked as a follow-up issue)"
                .to_string(),
        ));
    }

    let output_shape = plan.output_shape();
    let mut leaf_slices: Vec<&[f32]> = Vec::with_capacity(leaves.len());
    for (i, leaf) in leaves.iter().enumerate() {
        if leaf.shape() != output_shape {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: output_shape.to_vec(),
                rhs: leaf.shape().to_vec(),
            }));
        }
        let slice = leaf.as_slice().ok_or_else(|| {
            BackendError::Unsupported(format!(
                "run_fused_elementwise: leaf {i} is non-contiguous (broadcast/transpose \
                 view); detect_fusion already routes such chains to the non-fused \
                 fallback (docs/fusion-graph-design.md §2.3), so a validly constructed \
                 FusionPlan should never reach this rejection in practice"
            ))
        })?;
        leaf_slices.push(slice);
    }

    let ops: Vec<FusedOpKind> = plan.ops().collect();
    // `fandhe_ai_tensor_core::fusion::plan` モジュール冒頭「出力ノードの契約」:
    // 発生順で最後のエントリが出力ノード。`FusionPlan::from_ops`／
    // `from_segment` はいずれも空 `ops`（少なくとも 1 個の elementwise
    // ノードを要求）を拒否済みのため、`ops` は必ず 1 要素以上を持つ
    // （空 `FusionPlan` はここに到達しない）。
    let output_index = ops.len().saturating_sub(1);

    let numel: usize = output_shape.iter().product();
    let mut out = fandhe_ai_tensor_core::alloc::take_zeroed_f32(numel);

    // レジスタ配列（使うのは `ops.len()` 要素）はループの外側で 1 回だけ確保し、`eval_one` 呼び出し間で
    // 使い回す（要素ごとの `Vec` 確保は、per-op カーネル呼び出しの削減という融合の目的に反する）。
    // 並列時は `par_chunks_mut` でチャンクへ分割し、チャンクごとに 1 本確保する
    // （チャンク内は同一スレッドが逐次処理するため、スレッド間で共有しない）。
    if numel >= PARALLEL_THRESHOLD {
        out.par_chunks_mut(FUSED_CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let mut regs = vec![0.0f32; ops.len() + REGS_PAD];
                let base = chunk_idx * FUSED_CHUNK_SIZE;
                for (offset, o) in chunk.iter_mut().enumerate() {
                    *o = eval_one(&ops, &leaf_slices, output_index, base + offset, &mut regs);
                }
            });
    } else {
        let mut regs = vec![0.0f32; ops.len()];
        for (i, o) in out.iter_mut().enumerate() {
            *o = eval_one(&ops, &leaf_slices, output_index, i, &mut regs);
        }
    }

    Tensor::new(out, output_shape).map_err(BackendError::ShapeMismatch)
}

/// 並列実行時のチャンク分割単位（`par_chunks_mut` の chunk size）。
///
/// チャンクごとにレジスタバッファを 1 本確保して使い回すための単位。
/// 大きすぎるとロードバランスが偏り、小さすぎるとチャンク数分のバッファ
/// 確保コストが per-element 確保に近づく。elementwise カーネルの典型的な
/// キャッシュライン局所性を踏まえた固定値（`elementwise.rs::PARALLEL_THRESHOLD`
/// と同様、実測に基づくチューニング値ではなく安全側の初期値。将来ベンチ
/// （bench-harness）で見直す余地あり）。
const FUSED_CHUNK_SIZE: usize = 4096;

/// 並列経路のレジスタバッファの末尾に足す、使わない要素の数（128 バイト分）。
///
/// バッファは数バイトと小さく、要素ごとに書き込む。別スレッドのバッファと同じキャッシュラインに
/// 載ると false sharing で遅くなるため、使う領域どうしを 1 ライン以上離す。128 バイトは
/// Apple M 系のライン長で、64 バイトの CPU でも足りる
/// （実測: `docs/perf/train-c3-step-breakdown.md` §31）。
const REGS_PAD: usize = 128 / size_of::<f32>();

/// 出力要素 `i`（フラット添字）における `ops` 全体の評価結果を返す。
///
/// `regs` は呼び出し元（`run_fused_elementwise`）がループ外で 1 回だけ確保し使い回す
/// レジスタバッファ（呼び出しごとのヒープ確保を避けるための引数化）。長さは `ops.len()` 以上で、
/// 使うのは先頭の `ops.len()` 要素だけ（並列経路は末尾に [`REGS_PAD`] の余白を持つ）。
/// 発生順（トポロジカル順）に書き込む単一パスのインタープリタで、fan-out（同一ノードが
/// 複数ノードから参照される）はレジスタの再読で解決し中間値を再計算しない
/// （`docs/fusion-graph-design.md` §2.4）。メモリアクセスは葉の読み 1 回・出力の書き 1 回に閉じる。
///
/// 添字はすべて境界検査付き（`[]`）。`ops`（`FusionPlan` 構築時検証済み）
/// が保証する「自ノードより手前のみを参照する」不変条件により、
/// `regs[lhs]`／`regs[rhs]`／`regs[input]` は常にこの時点で計算済みの
/// 要素を指す。
fn eval_one(
    ops: &[FusedOpKind],
    leaf_slices: &[&[f32]],
    output_index: usize,
    i: usize,
    regs: &mut [f32],
) -> f32 {
    for (idx, op) in ops.iter().enumerate() {
        regs[idx] = match *op {
            FusedOpKind::Input { leaf_index } => leaf_slices[leaf_index][i],
            // 加減算のみで libm 非経由（`elementwise.rs::add_slice` と同一定義）。
            FusedOpKind::Add { lhs, rhs } => regs[lhs] + regs[rhs],
            // 乗算のみで libm 非経由（`elementwise.rs::mul_slice` と同一定義）。
            FusedOpKind::Mul { lhs, rhs } => regs[lhs] * regs[rhs],
            // `x.max(0.0)`。NaN 入力で 0.0 を返す（`elementwise.rs::relu_slice`
            // と同一定義。NaN 伝播しない Rust `f32::max` 仕様どおり）。
            FusedOpKind::Relu { input } => regs[input].max(0.0),
            // `f32::exp`（libm 経由。`elementwise.rs::exp_slice` と同一定義）。
            FusedOpKind::Exp { input } => regs[input].exp(),
            // `f32::tanh`（libm 経由。`elementwise.rs::tanh_slice` と同一定義）。
            FusedOpKind::Tanh { input } => regs[input].tanh(),
            // 到達不能な防御的 arm: pre-scan が Sum／Max／Rsqrt を含む plan を事前に拒否するため
            // 実運用では到達しない。本番経路 panic 禁止方針（`.claude/rules/coding-rust.md`）により
            // `unreachable!()` ではなく安全な既定値 `0.0` を返す（pre-scan の二重化）。
            FusedOpKind::Sum { .. } | FusedOpKind::Max { .. } | FusedOpKind::Rsqrt { .. } => 0.0,
            // `FusedOpKind` は `#[non_exhaustive]` のため、別クレートからの match には将来の
            // 未知 variant 用の `_` 分岐が必須。pre-scan の allowlist により、この分岐へ到達する
            // plan は `run_fused_elementwise` の時点で fail-closed に拒否済み（二重防御）。
            _ => 0.0,
        };
    }
    regs[output_index]
}
