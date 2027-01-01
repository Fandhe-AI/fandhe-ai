//! 演算ごとの勾配関数（VJP: vector-Jacobian product）と `Op` 単位の
//! ディスパッチ入口 `vjp()`。
//!
//! テープ構造（`tape::Op`/`TapeNode`）に対し、「出力側勾配（upstream）→ 各入力
//! `NodeId` への勾配」の変換層を提供する（spec 根拠: `docs/spec/05-tasks.md`
//! TASK-1.5）。`Tape::backward`（`backward.rs`）はノード列を発生順とは逆順に走査しながら
//! 本モジュールの `vjp()` を呼び、返り値（入力 `NodeId` ごとの勾配寄与）を蓄積する。
//! **勾配の蓄積そのものは本モジュールの責務ではない**（`backward.rs` 側で複数の出力先
//! から同一入力ノードへ流入する勾配を合算する）。
//!
//! 値計算は `eval.rs`（クレート非公開の暫定 CPU 参照実装）のヘルパーを再利用し、
//! forward と勾配計算で数式の実体を 2 か所に別実装しない。ただし `MatMul`／
//! `LinearAct`／`LinearResident` の GEMM 系 VJP（`matmul_vjp`・`Op::LinearResident` の
//! `d_weight`）は `BackendOps::gemm_fp32_strict`（forward と同じ CPU BLIS／CUDA／Metal
//! カーネルを使うが、CUDA の TF32 opt-in フラグ〈`set_cuda_tf32_gemm_enabled`〉の状態に
//! 関わらず常に FP32 厳密で計算する入口）を使う。`ops.gemm` では backward が
//! opt-in フラグに暗黙追従し、`docs/cuda-tf32-optin-api-decision.md` の
//! 「学習経路はスコープ外のまま FP32」契約に反するため区別する。`eval::matmul` は
//! `NaiveOps`／`TestOps`（compat・テスト経路）に限り使われる。

use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::fft;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, BatchNormTrainOutput, BceKind, CastElement,
    DeviceMatrixLayout, DispatchFailureCell, HuberKind, KlDivTarget, Pool2dParams, ScalarBinaryOp,
    ScalarUnaryOp, ScatterReduce, ShapeError, Tensor, UniqueExtOutput, VectorNormOrd,
    adaptive_window, batch_norm_layout, row_norm_layout,
};

use crate::error::AutodiffError;
use crate::eval::{self, build_tensor, dense_vec, dense_vec_i32, dense_vec_ref};
use crate::tape::{
    NodeId, Op, ResidentBiasTarget, ResidentResolver, TapeId, TapeNode, materialize_fallible,
};
use crate::var::Reduction;

/// `Op::Conv2d` の勾配の行き先（input・weight・bias のノード）。
#[derive(Clone, Copy)]
pub(crate) struct ConvTargets {
    pub(crate) input: NodeId,
    pub(crate) weight: NodeId,
    pub(crate) bias: Option<NodeId>,
}

fn check_conv2d_compute_dtype(
    compute_dtype: fandhe_ai_tensor_core::ScalarDType,
) -> Result<(), AutodiffError> {
    if !matches!(
        compute_dtype,
        fandhe_ai_tensor_core::ScalarDType::F32
            | fandhe_ai_tensor_core::ScalarDType::F16
            | fandhe_ai_tensor_core::ScalarDType::Bf16
    ) {
        return Err(AutodiffError::InvalidArgument(format!(
            "grad::vjp: Op::Conv2d has an unrecognized compute_dtype ({compute_dtype:?})"
        )));
    }
    Ok(())
}

/// 常駐 backward の結果を VJP の寄与列（dX→input・dW→weight・db→bias の順）へ並べる。
pub(crate) fn conv2d_resident_contributions(
    t: ConvTargets,
    (d_input, d_weight, d_bias): crate::conv_backward_resident::ConvGrads,
) -> Vec<(NodeId, Tensor<f32>)> {
    let mut contributions = vec![(t.input, d_input), (t.weight, d_weight)];
    if let (Some(bias_id), Some(d_bias)) = (t.bias, d_bias) {
        contributions.push((bias_id, d_bias));
    }
    contributions
}

/// `Op::Conv2d` の従来合成 backward（im2col＋GEMM。設計 `docs/conv-ops-design.md` §6）。常駐経路を試さない。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_composite_vjp(
    ops: &dyn BackendOps,
    nodes: &[TapeNode],
    upstream: &Tensor<f32>,
    input_val: &Tensor<f32>,
    weight_val: &Tensor<f32>,
    t: ConvTargets,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    saved_col: Option<Tensor<f32>>,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    let ConvTargets {
        input,
        weight,
        bias,
    } = t;
    let input_shape = input_val.shape().to_vec();
    let weight_shape = weight_val.shape().to_vec();

    let groups = params.groups();
    let cout = weight_shape[0];
    let cout_g = cout / groups.max(1);

    let upstream_shape = upstream.shape().to_vec();
    let n_batch = upstream_shape[0];
    let hout = upstream_shape[2];
    let wout = upstream_shape[3];
    let p = hout
        .checked_mul(wout)
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
    // `upstream` は転置 view（`d_input` を返す上位層の VJP 等）で
    // 来うるため、`reshape` の非 contiguous 拒否
    // （`ShapeError::NonContiguousReshape`）を防ぐため
    // `contiguous()` してから reshape する（設計 doc §6 冒頭
    // 「`g = upstream.reshape([N, G, Cout_g, P])`」の前提）。
    let g4 = upstream
        .contiguous()
        .reshape(&[n_batch, groups, cout_g, p])
        .map_err(AutodiffError::Shape)?;

    let im2col_shape = fandhe_ai_tensor_core::im2col_out_shape(&input_shape, params)
        .map_err(AutodiffError::Shape)?;
    let col = match saved_col {
        Some(c) if c.shape() == im2col_shape.as_slice() => c,
        Some(c) => {
            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch {
                    lhs: c.shape().to_vec(),
                    rhs: im2col_shape.clone(),
                },
            )));
        }
        None => im2col_with_fallback(ops, input_val, params, &im2col_shape)?,
    };
    let k_g = im2col_shape[2];

    // d_weight（相関）: dw_full = gemm_batched_fp32_strict(g4, colᵀ)
    //   -> [N, G, Cout_g, K_g] -> N 軸を f64 で縮約
    //   -> [Cout, Cin_g, kH, kW] へ reshape。
    let d_weight = conv2d_dw_from_col(ops, &g4, &col, groups, cout_g, k_g, &weight_shape)?;

    // d_input（転置畳み込み）: d_col = gemm_batched_fp32_strict(w_matᵀ, g4)
    //   -> [N, G, K_g, P] -> col2im。
    let d_input = match ops
        .conv2d_dx_fused(weight_val, &g4, &input_shape, params)
        .map_err(AutodiffError::Backend)?
    {
        Some(dx) => dx,
        None => {
            let w_mat = weight_val
                .contiguous()
                .reshape(&[groups, cout_g, k_g])
                .map_err(AutodiffError::Shape)?;
            let w_mat_t = transpose_last2(&w_mat);
            let d_col = ops
                .gemm_batched_fp32_strict(&w_mat_t, &g4)
                .map_err(AutodiffError::Backend)?;
            col2im_with_fallback(ops, &d_col, &input_shape, params)?
        }
    };

    let mut contributions = vec![(input, d_input), (weight, d_weight)];
    if let Some(bias_id) = bias {
        // d_bias[c] = Σ_{n, oh, ow} upstream[n, c, oh, ow]
        //   （設計 doc §6.3。(n, oh, ow) 昇順の f64 逐次加算を 1 回 downcast。
        //   `g4` は `[N, Cout, P]` と同一配置のため転置コピーせず直に縮約する）。
        let cout_usize = weight_shape[0];
        let bias_data = match g4.as_slice() {
            Some(s) => ops.bias_grad_channels_f64(s, n_batch, cout_usize, p),
            None => ops.bias_grad_channels_f64(&eval::dense_vec(&g4), n_batch, cout_usize, p),
        }
        .map_err(AutodiffError::Backend)?;
        let d_bias = build_tensor(bias_data, &nodes[bias_id.0].shape);
        contributions.push((bias_id, d_bias));
    }
    Ok(contributions)
}

/// `Op::Conv2d` の逆伝播の振り分け。能力のあるバックエンドは常駐 backward で完了待ちを 1 回にまとめ、
/// 未対応は従来合成へ戻す。融合 Op の密な再計算（`conv_pool_fused`）も同じ経路を共有し、eager と同じ選択にする。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_vjp_dispatch(
    ops: &dyn BackendOps,
    nodes: &[TapeNode],
    upstream: &Tensor<f32>,
    input_val: &Tensor<f32>,
    weight_val: &Tensor<f32>,
    t: ConvTargets,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    saved_col: Option<Tensor<f32>>,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    if let Some(pending) = crate::conv_backward_resident::conv2d_backward_resident_begin(
        ops,
        input_val,
        weight_val,
        upstream,
        params,
        t.bias.is_some(),
    )? {
        let grads = crate::conv_backward_resident::conv2d_backward_resident_finish(ops, pending)?;
        return Ok(conv2d_resident_contributions(t, grads));
    }
    conv2d_composite_vjp(
        ops, nodes, upstream, input_val, weight_val, t, params, saved_col,
    )
}

/// `Op::Conv2d` の逆伝播のうち、常駐 backward の積む段だけを行う（読み戻しは呼び出し側）。
///
/// 積む段の結果。
pub(crate) enum ConvBegin {
    /// `Conv2d` でない（呼び出し側が通常の `vjp` へ進む）。
    NotConv,
    /// 積み済み。読み戻しは呼び出し側。
    Deferred(
        ConvTargets,
        Box<crate::conv_backward_resident::ConvBackwardPending>,
    ),
    /// 常駐 backward 未対応のため従来合成で計算済みの寄与（常駐経路は再試行しない）。
    Composite(Vec<(NodeId, Tensor<f32>)>),
}

pub(crate) fn conv2d_begin_for_backward(
    op: &Op,
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
) -> Result<ConvBegin, AutodiffError> {
    let Op::Conv2d {
        input,
        weight,
        bias,
        params,
        compute_dtype,
        saved_col,
    } = op
    else {
        return Ok(ConvBegin::NotConv);
    };
    check_conv2d_compute_dtype(*compute_dtype)?;
    let input_val = materialize_fallible(nodes, ops, *input)?;
    let weight_val = materialize_fallible(nodes, ops, *weight)?;
    let targets = ConvTargets {
        input: *input,
        weight: *weight,
        bias: *bias,
    };
    let pending = crate::conv_backward_resident::conv2d_backward_resident_begin(
        ops,
        input_val,
        weight_val,
        upstream,
        params,
        bias.is_some(),
    )?;
    match pending {
        Some(p) => Ok(ConvBegin::Deferred(targets, Box::new(p))),
        None => Ok(ConvBegin::Composite(conv2d_composite_vjp(
            ops,
            nodes,
            upstream,
            input_val,
            weight_val,
            targets,
            params,
            saved_col.clone(),
        )?)),
    }
}

/// elementwise VJP（`Op::Mul`／`Op::Exp`／`Op::Tanh`／`Op::Sigmoid` の乗算、
/// `backward.rs::accumulate` の fan-out 勾配合算）を `BackendOps`（forward と同じ
/// CPU 並列／CUDA／Metal カーネル）経由で計算するか、ホスト逐次参照実装
/// （`eval::mul`／`eval::add`）のままにするかを切り替えるゲート（`matmul_vjp` の
/// 「backward を forward と同じ実装で計算する」方針の elementwise 版）。
///
/// いずれも単一 IEEE 演算（乗算／加算 1 回）のみで縮約を含まないため、
/// `ops.mul`／`ops.add` と `eval::mul`／`eval::add` は run-to-run・バックエンド間を
/// 問わず bit 同一（`.claude/rules/coding-rust.md`「バックエンド間数値一致は複合判定」
/// が対象とする縮約系演算には該当しない）。**対象外**（本ゲートの影響を受けない・
/// ホスト経路のまま不変）: `Op::Relu`／`LinearAct`／`LinearResident` のマスク演算
/// （[`elementwise_mul_mask`]。stride 対応 host 経路。`BackendOps` にマスク演算面が
/// なく追加は公開 trait 拡張のため別途ユーザー承認事項。追跡は #1583）、`Op::Add` の
/// broadcast 縮約（[`reduce_bias_grad`]／[`reduce_to_shape`]。f64 アキュムレータ統一・
/// Metal 側 `BackendOps::sum` 未実装のため対象外）。
///
/// 実測・出荷判断の経緯は `docs/perf/elementwise-vjp-backend-ops.md` を参照。
pub(crate) const ELEMENTWISE_VJP_VIA_BACKEND_OPS: bool = false;

/// [`ELEMENTWISE_VJP_VIA_BACKEND_OPS`] に従い `g ⊙ rhs`（elementwise
/// 積。broadcast 前提だが本関数の呼び出し元はいずれも同 shape で渡す）
/// を `ops.mul` または `eval::mul` で計算する。
///
/// フォールバックは [`BackendError::Unsupported`] の場合のみ
/// `eval::mul` へ切り替える（バックエンドがそもそも当該演算を持たない
/// 場合の救済。`matmul_vjp` と異なり無条件フォールバックを許すのは、
/// elementwise 積が単一 IEEE 演算で forward／backward・バックエンド間
/// を問わず bit 同一であり、フォールバックしても「backward だけ別の
/// 数値経路になる」ことがないため）。他のエラー（デバイス割当失敗等）
/// は `AutodiffError::Backend` として fail-closed に伝播する
/// （`.claude/rules/security.md` A08）。戻り値の shape が
/// `broadcast_shape(g, rhs)` と一致しない場合も fail-closed で
/// エラーにする（バックエンド実装のバグを静かに呑み込まない）。
fn vjp_elementwise_mul(
    ops: &dyn BackendOps,
    g: &Tensor<f32>,
    rhs: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    vjp_elementwise_mul_via(ops, g, rhs, ELEMENTWISE_VJP_VIA_BACKEND_OPS)
}

/// FFT VJP の上流勾配 shape を検査する（バックエンドや呼び出し側の契約違反を
/// 静かに呑み込まず fail-closed にする。イシュー #2631）。
fn check_fft_upstream_shape(
    upstream: &Tensor<f32>,
    expected: &[usize],
    op_name: &str,
) -> Result<(), AutodiffError> {
    if upstream.shape() == expected {
        Ok(())
    } else {
        Err(AutodiffError::Backward(format!(
            "grad::vjp: Op::{op_name} の上流勾配 shape {:?} が期待 {expected:?} と一致しない",
            upstream.shape()
        )))
    }
}

/// [`vjp_elementwise_mul`] の実体。ゲート値を引数として受け取ることで
/// ビルド時定数 [`ELEMENTWISE_VJP_VIA_BACKEND_OPS`] の値に関わらず
/// 両分岐を単体テストできるようにする（イシュー #1583）。
fn vjp_elementwise_mul_via(
    ops: &dyn BackendOps,
    g: &Tensor<f32>,
    rhs: &Tensor<f32>,
    via_backend_ops: bool,
) -> Result<Tensor<f32>, AutodiffError> {
    if !via_backend_ops {
        return Ok(eval::mul(g, rhs));
    }
    match ops.mul(g, rhs) {
        Ok(out) => {
            let expected = fandhe_ai_tensor_core::broadcast_shape(g.shape(), rhs.shape())
                .map_err(|err| AutodiffError::Backend(BackendError::ShapeMismatch(err)))?;
            if out.shape() != expected.as_slice() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.shape().to_vec(),
                        rhs: expected,
                    },
                )));
            }
            Ok(out)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::mul(g, rhs)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`ELEMENTWISE_VJP_VIA_BACKEND_OPS`] に従い `a + b`（同 shape 前提の
/// elementwise 和。`backward.rs::accumulate` の fan-out 勾配合算専用）
/// を `ops.add` または `eval::add` で計算する。エラー処理・フォール
/// バック方針は [`vjp_elementwise_mul`] と同一。`pub(crate)`:
/// `backward.rs::accumulate` から呼ばれる。
pub(crate) fn vjp_elementwise_add(
    ops: &dyn BackendOps,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    vjp_elementwise_add_via(ops, a, b, ELEMENTWISE_VJP_VIA_BACKEND_OPS)
}

/// [`vjp_elementwise_add`] の実体。[`vjp_elementwise_mul_via`] と同じ
/// 理由でゲート値を引数化する（イシュー #1583）。
fn vjp_elementwise_add_via(
    ops: &dyn BackendOps,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    via_backend_ops: bool,
) -> Result<Tensor<f32>, AutodiffError> {
    if !via_backend_ops {
        return Ok(eval::add(a, b));
    }
    match ops.add(a, b) {
        Ok(out) => {
            let expected = fandhe_ai_tensor_core::broadcast_shape(a.shape(), b.shape())
                .map_err(|err| AutodiffError::Backend(BackendError::ShapeMismatch(err)))?;
            if out.shape() != expected.as_slice() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.shape().to_vec(),
                        rhs: expected,
                    },
                )));
            }
            Ok(out)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::add(a, b)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// ノード 1 個分の VJP。`upstream`（出力側勾配）と記録済みノード列
/// `nodes` から、各入力 `NodeId` への勾配寄与を返す。`out_value` は
/// 当該ノードの forward 記録値で、`Exp`/`Tanh`/`Sigmoid`/`Max` が
/// 再計算を避けて再利用する。`Op::Leaf` は入力を持たないため空 `Vec` を返す。
///
/// `Add`／`Sum` の入力 shape は `TapeNode.shape`（実体化なしに算出済み。`tape.rs`）から
/// 直接読み、実体化を要求しない（`docs/fusion-graph-design.md` §3.5.1）。`MatMul`／
/// `Mul`／`Relu`／`Max`／`MseLoss`／`CrossEntropyLoss` は入力の実際の値を要するため、
/// forward 記録済みの未実体化ノードを [`materialize_fallible`]（層 1。`run_fused` の
/// 失敗のうち `Unsupported` 以外は `?` で伝播する）経由で読む（`Var::value`〈層 2〉は
/// 呼ばない。§3.5.2）。
///
/// `resident`: `Op::LinearResident` の VJP が
/// `weight`／`bias` のデバイス常駐バッファを取得するための
/// [`ResidentResolver`]。素の [`crate::tape::Tape::backward`] からは
/// `None` が渡り、`DeviceParamStore::backward`（`optim::device_store`）
/// 経由の呼び出し（`Tape::backward_with_resident`）でのみ `Some` になる
/// （`tape::Op::LinearResident` doc「素の `Tape::backward`（resolver
/// なし）では型付きエラー」参照）。`Op::ResidentLeaf` 自身は `Op::Leaf`
/// と同じく入力を持たないため `resident` を参照しない。
#[allow(clippy::too_many_arguments)]
pub(crate) fn vjp(
    op: &Op,
    out_value: &Tensor<f32>,
    upstream: &Tensor<f32>,
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    resident: Option<&dyn ResidentResolver>,
    // `Op::LinearResident` の VJP が
    // `ResidentResolver::fill_resident_weight_grad` へ「どの
    // テープ・どの世代を今まさに微分しているか」を伝えるため
    // （`tape::ResidentResolver::fill_resident_weight_grad` doc 参照）。
    // `backward_impl`（`backward.rs`）から差分対象 `Tape` 自身の
    // `id`／`epoch()` をそのまま渡す。
    tape_id: TapeId,
    tape_epoch: u64,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    // `Op` は `CrossEntropyLoss` の `targets: Tensor<i32>` payload ゆえに `Copy` を
    // 持たない（`tape.rs::Op` doc 参照）ため `op.clone()` で値を取り出す。
    let contributions = match op.clone() {
        Op::Leaf => Vec::new(),
        Op::MatMul(a, b) => {
            let a_val = materialize_fallible(nodes, ops, a)?;
            let b_val = materialize_fallible(nodes, ops, b)?;
            let (da, db) = matmul_vjp(ops, a_val, b_val, upstream)?;
            vec![(a, da), (b, db)]
        }
        Op::Add(a, b) => {
            let a_shape = &nodes[a.0].shape;
            let b_shape = &nodes[b.0].shape;
            // `Op::Add` の broadcast 縮約のうち bias パターン（`upstream: [m, n]` →
            // `[n]`／`[1, n]` の行方向縮約。`reduce_bias_grad` の shape 構造判定と同一
            // 条件）に限り `reduce_bias_grad`（f64 相当のアキュムレータ。
            // `Op::LinearAct`／`Op::LinearResident` の bias フォールバックと共通）へ
            // 委譲する。`LinearVars::forward`（`nn/linear.rs`。`matmul → add` の非融合
            // 合成。`nn::Linear` の既定 forward 経路）の bias 勾配はこの `Op::Add` の
            // VJP を経由するため、`LinearAct`／`LinearResident` と数値方式を揃える
            // （`[1e8, 1.0, -1e8]` で結果が変わる）。条件を満たさない broadcast 形状は
            // `reduce_bias_grad` が内部で `reduce_to_shape`（`f32` 逐次和・任意 rank・
            // 任意軸対応）へそのまま委譲するため挙動を変えない（`reduce_bias_grad` doc 参照）。
            let da = reduce_bias_grad(upstream, a_shape);
            let db = reduce_bias_grad(upstream, b_shape);
            vec![(a, da), (b, db)]
        }
        Op::Mul(a, b) => {
            let a_val = materialize_fallible(nodes, ops, a)?;
            let b_val = materialize_fallible(nodes, ops, b)?;
            let da = reduce_to_shape(&vjp_elementwise_mul(ops, upstream, b_val)?, a_val.shape());
            let db = reduce_to_shape(&vjp_elementwise_mul(ops, upstream, a_val)?, b_val.shape());
            vec![(a, da), (b, db)]
        }
        Op::Relu(a) => {
            // 劣勾配は x = 0 で 0 とする（PoC-v2-2 準拠）。NaN 入力は
            // マスク不成立（`v > 0.0` が false）となり勾配 0 を返す。
            // `upstream`（reuse backward の下流層からは非連続転置 view
            // でありうる）・`a_val` とも `elementwise_mul_mask` が
            // stride 対応で読む。
            let a_val = materialize_fallible(nodes, ops, a)?;
            let da = elementwise_mul_mask(upstream, a_val, |v| v > 0.0);
            vec![(a, da)]
        }
        Op::Exp(a) => {
            // d/dx exp(x) = exp(x)。forward 記録値 `out_value` を
            // 再利用し `exp` を再計算しない。
            let da = vjp_elementwise_mul(ops, upstream, out_value)?;
            vec![(a, da)]
        }
        Op::Tanh(a) => {
            // d/dx tanh(x) = 1 - tanh(x)^2。同じく `out_value` を再利用。
            let factor = tanh_grad_factor(out_value);
            let da = vjp_elementwise_mul(ops, upstream, &factor)?;
            vec![(a, da)]
        }
        Op::Sigmoid(a) => {
            // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))。
            // `Exp`/`Tanh` と同じく forward 記録値 `out_value`
            // （= sigmoid(x)）を再利用し再計算しない（TASK-9.1b・#92）。
            let factor = sigmoid_grad_factor(out_value);
            let da = vjp_elementwise_mul(ops, upstream, &factor)?;
            vec![(a, da)]
        }
        Op::ScalarUnary { op: sop, input } => {
            // `ScalarUnaryOp` の汎用 VJP。`eval::scalar::unary_grad_factors` が forward
            // 記録値 `out_value` を再利用しつつ入力値 `x_val` から係数テンソルを組み立て、
            // 既存の `vjp_elementwise_mul`（ゲート付き乗算。`Exp`/`Tanh`/`Sigmoid` と
            // 同じ経路）へ渡す。
            let x_val = materialize_fallible(nodes, ops, input)?;
            if sop.is_piecewise_constant() {
                // `Floor`／`Ceil`／`Round`／`Sign` は区分定数で勾配が恒等的にゼロ。
                // `Op::ScalarBinary` の比較演算分岐（下記）と同じ理由で、
                // `vjp_elementwise_mul(upstream, 0 係数)` を経由せず入力 shape のゼロ
                // テンソルを直接返す（upstream が `inf`／`NaN` を含む場合の
                // `0.0 * inf = NaN` 汚染を避ける）。
                let da = build_tensor(vec![0.0f32; x_val.numel()], x_val.shape());
                vec![(input, da)]
            } else if matches!(sop, ScalarUnaryOp::NanToNum { .. }) {
                // `nan_to_num` の勾配は有限入力位置のみ `upstream`、非有限入力位置
                // （置換値が出力された位置）は 0。係数 0 を `vjp_elementwise_mul` へ
                // 渡すと upstream が `inf`／`NaN` のとき `0 * inf = NaN` に汚染される
                // （区分定数演算と同類型）ため、`Op::Relu` と同じ要素選択ヘルパで
                // 乗算を経由せず選ぶ。PyTorch は `grad * isfinite(x)` のため
                // 入力が非有限かつ上流も非有限の位置だけ結果が異なる
                // （`docs/autodiff-nonfinite-ops-decision.md` §5）。
                let da = elementwise_mul_mask(upstream, x_val, |v| v.is_finite());
                vec![(input, da)]
            } else if matches!(sop, ScalarUnaryOp::Hardsigmoid) {
                // Hardsigmoid は領域外（`x <= -3`・`x >= 3`・`NaN`）で恒等的にゼロ勾配。
                // 係数 `0` を乗算へ通すと upstream が `inf`／`NaN` のとき
                // `0 * inf = NaN` に汚染される（区分定数演算と同類型。PyTorch は領域外で
                // literal `0`）
                // ため、`NanToNum` と同じ要素選択ヘルパで領域内だけ upstream
                // を通し、その後に傾き `1/6` を掛ける（`0 * (1/6) = 0` で汚染なし）。
                let kept = elementwise_mul_mask(upstream, x_val, |v| {
                    fandhe_ai_tensor_core::scalar_op::hardsigmoid_grad(v) != 0.0
                });
                let slope = fandhe_ai_tensor_core::scalar_op::hardsigmoid_grad(0.0);
                let scaled: Vec<f32> = dense_vec(&kept).iter().map(|&v| v * slope).collect();
                let da = build_tensor(scaled, kept.shape());
                vec![(input, da)]
            } else {
                let factor = eval::scalar::unary_grad_factors(x_val, out_value, sop);
                let da = vjp_elementwise_mul(ops, upstream, &factor)?;
                vec![(input, da)]
            }
        }
        Op::ScalarBinary { op: sop, a, b } => {
            // `ScalarBinaryOp` の汎用 VJP。`eval::scalar::binary_grad_factors` が
            // broadcast 後 shape（= `out_value` の shape）で `(da 係数, db 係数)` を返し、
            // `Op::Add` と同じ `reduce_bias_grad`（f64 相当のアキュムレータ）で元の
            // `a`/`b` shape へ縮約する（§3.5 設計方針）。
            let a_val = materialize_fallible(nodes, ops, a)?;
            let b_val = materialize_fallible(nodes, ops, b)?;
            if sop.is_comparison() {
                // 比較演算（`gt`／`ge`／`lt`／`le`／`eq`／`ne`）は区分
                // 定数で両入力の勾配が恒等的にゼロ（`binary_partials`
                // が常に `(0.0, 0.0)` を返す設計）。ここで
                // `vjp_elementwise_mul(upstream, 0 係数)` を経由すると
                // `upstream` が `inf`／`NaN` を含む場合（例:
                // `sum(x * x.gt(c))` の直通経路が生む `inf`）に
                // `0.0 * inf = NaN` へ汚染されてしまう。乗算を経由せず各入力 shape の
                // ゼロテンソルを直接返し、upstream の値に関わらず
                // 常に有限のゼロ勾配を保証する。
                let da = build_tensor(vec![0.0f32; a_val.numel()], a_val.shape());
                let db = build_tensor(vec![0.0f32; b_val.numel()], b_val.shape());
                vec![(a, da), (b, db)]
            } else {
                let (factor_a, factor_b) =
                    eval::scalar::binary_grad_factors(a_val, b_val, out_value, sop);
                let da = reduce_bias_grad(
                    &vjp_elementwise_mul(ops, upstream, &factor_a)?,
                    a_val.shape(),
                );
                let db = reduce_bias_grad(
                    &vjp_elementwise_mul(ops, upstream, &factor_b)?,
                    b_val.shape(),
                );
                vec![(a, da), (b, db)]
            }
        }
        Op::Softmax { input, dim } => {
            // d/dx softmax(x) = y ⊙ (g − Σ_dim(g ⊙ y))（`y` = forward
            // 記録値 `out_value` = softmax(x)。`Exp`/`Sigmoid` と同じ
            // 「再計算しない」方針）。軸方向の縮約は f64 アキュムレータ
            // （要素積は f32 で確定してから f64 へ昇格。
            // `.claude/rules/coding-rust.md`「勾配の長軸縮約は f64
            // アキュムレータで統一する」）。
            let da = softmax_vjp_along(out_value, upstream, dim);
            vec![(input, da)]
        }
        Op::LogSoftmax { input, dim } => {
            // d/dx log_softmax(x) = g − exp(y) ⊙ Σ_dim(g)（`y` = forward
            // 記録値 `out_value` = log_softmax(x)）。軸方向の縮約
            // （`Σ_dim(g)`）は f64 アキュムレータ。`BackendOps::
            // log_softmax_backward`（イシュー #1949）優先・`Unsupported`
            // のときのみ既存ホスト参照実装（`log_softmax_vjp_along`）へ
            // フォールバックする（`Op::NllLoss` 分岐と同型の 3 分岐。
            // 判定迂回経路を作らない。`.claude/rules/security.md` A08）。
            let da = log_softmax_vjp_dispatch(ops, out_value, upstream, dim)?;
            vec![(input, da)]
        }
        Op::Cumsum { input, dim } => {
            // d_x[i] = Σ_{j>=i} g[j]（`dim` 方向の逆順累積和。イシュー
            // #1731）。`out_value` は使わない（`cumsum` の VJP は
            // upstream のみから決まる線形演算のため）。
            let da = cumsum_vjp_along(upstream, dim);
            vec![(input, da)]
        }
        Op::Cumprod { input, dim } => {
            // 除算を用いない厳密形（`cumprod_vjp_along` doc 参照。
            // イシュー #1731）。forward 記録値 `out_value` ではなく
            // 入力 `x` 自体が必要なため `Op::Max` と同型に
            // `materialize_fallible` で取得する。
            let x_val = materialize_fallible(nodes, ops, input)?;
            let da = cumprod_vjp_along(x_val, upstream, dim);
            vec![(input, da)]
        }
        Op::Sum { input, dim } => {
            let input_shape = &nodes[input.0].shape;
            let da = unreduce_broadcast(upstream, input_shape, dim);
            vec![(input, da)]
        }
        Op::Max { input, dim } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = max_vjp(input_val, dim, out_value, upstream);
            vec![(input, da)]
        }

        Op::Var {
            input,
            dim,
            correction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = var_vjp(input_val, dim, correction, upstream);
            vec![(input, da)]
        }
        Op::VectorNorm { input, ord, dim } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = vector_norm_vjp(input_val, ord, dim, upstream);
            vec![(input, da)]
        }
        Op::Std {
            input,
            dim,
            correction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = std_vjp(input_val, dim, correction, upstream);
            vec![(input, da)]
        }
        Op::LogSumExp { input, dim } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = logsumexp_vjp(input_val, dim, upstream);
            vec![(input, da)]
        }
        Op::PNorm { input, p, dim } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = pnorm_vjp(input_val, p, dim, upstream);
            vec![(input, da)]
        }
        Op::Min { input, dim } => {
            // `extremum_first_match_vjp`（`Op::Max` の `max_vjp` と
            // 共有する実体）を直接呼ぶ: forward 記録値 `out_value` と
            // `==` 一致する最初の位置へ上流勾配を置くだけで最大／最小
            // どちらの縮約かに依存しないため（`Op::Min` doc 参照）。
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = extremum_first_match_vjp(input_val, dim, out_value, upstream);
            vec![(input, da)]
        }
        Op::Amax { input, dim } | Op::Amin { input, dim } => {
            // `crate::extremum_ops::amax`／`amin`（イシュー #2154）:
            // forward は `Op::Max`／`Op::Min` と bit 同一だが VJP は
            // 均等分配（`extremum_even_split_vjp`）を使う。最大／最小
            // どちらの縮約かに依存しない実装のため `Op::Max`／`Op::Min`
            // と同様に共有アームでよい（`extremum_first_match_vjp` と
            // 同じ判断枠組み）。
            let input_val = materialize_fallible(nodes, ops, input)?;
            let da = extremum_even_split_vjp(input_val, dim, out_value, upstream);
            vec![(input, da)]
        }
        Op::Mean { input, dim } => {
            // `d(mean)/d(x_i) = 1/n`（`n` は forward〈`Var::mean`〉と
            // 同じ縮約対象要素数）。`Sum` の VJP（複製）を `n` で割った
            // ものに等しいため `unreduce_broadcast` を再利用する
            // （`mean_vjp` 参照）。
            let input_shape = &nodes[input.0].shape;
            let da = mean_vjp(upstream, input_shape, dim);

            vec![(input, da)]
        }
        Op::MseLoss {
            pred,
            target,
            reduction,
        } => {
            let pred_val = materialize_fallible(nodes, ops, pred)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = pred_val.numel();
            let (dpred, dtarget) = if n == 0 {
                // `mse_loss_vjp` と同じゼロ除算回避（`scale` 計算前に
                // 早期 return。融合カーネル呼び出しを回避することで
                // `n == 0` を渡すバックエンド実装契約を単純に保つ）。
                let zeros = build_tensor(vec![0f32; 0], pred_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = mse_loss_scale(g_value, n, reduction);
                match ops.mse_loss_backward(pred_val, target_val, scale) {
                    Ok(dpred) => {
                        if dpred.shape() != pred_val.shape() {
                            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: dpred.shape().to_vec(),
                                    rhs: pred_val.shape().to_vec(),
                                },
                            )));
                        }
                        // `dTarget = −dPred`（`backend_ops.rs::BackendOps::
                        // mse_loss_backward` doc 参照）。カーネル側は
                        // `dPred` のみを計算する契約のため、符号反転は
                        // ホスト側の単純な逐次 map（新規 GPU カーネル
                        // 起動・D2H を増やさない）で行う。
                        let dtarget_data: Vec<f32> =
                            dense_vec(&dpred).iter().map(|&v| -v).collect();
                        let dtarget = build_tensor(dtarget_data, dpred.shape());
                        (dpred, dtarget)
                    }
                    Err(BackendError::Unsupported(_)) => {
                        mse_loss_vjp(pred_val, target_val, upstream, reduction)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                }
            };
            vec![(pred, dpred), (target, dtarget)]
        }
        Op::HuberLoss {
            pred,
            target,
            kind,
            delta,
            reduction,
        } => {
            let pred_val = materialize_fallible(nodes, ops, pred)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = pred_val.numel();
            let (dpred, dtarget) = if n == 0 {
                // `huber_loss_vjp` と同じゼロ除算回避（`Op::MseLoss`
                // 分岐と同じ理由で `scale` 計算前に早期 return）。
                let zeros = build_tensor(vec![0f32; 0], pred_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = huber_loss_scale(g_value, n, reduction);
                match ops.huber_loss_backward(pred_val, target_val, kind, delta, scale) {
                    Ok(dpred) => {
                        if dpred.shape() != pred_val.shape() {
                            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: dpred.shape().to_vec(),
                                    rhs: pred_val.shape().to_vec(),
                                },
                            )));
                        }
                        // `dTarget = −dPred`（`Op::MseLoss` 分岐と同じ理由。
                        // `backend_ops.rs::BackendOps::huber_loss_backward`
                        // doc 参照）。
                        let dtarget_data: Vec<f32> =
                            dense_vec(&dpred).iter().map(|&v| -v).collect();
                        let dtarget = build_tensor(dtarget_data, dpred.shape());
                        (dpred, dtarget)
                    }
                    Err(BackendError::Unsupported(_)) => {
                        huber_loss_vjp(pred_val, target_val, upstream, kind, delta, reduction)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                }
            };
            vec![(pred, dpred), (target, dtarget)]
        }
        Op::BceLoss {
            input,
            target,
            kind,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = input_val.numel();
            let (dinput, dtarget) = if n == 0 {
                // `mse_loss` の `Op::MseLoss` 分岐と同じゼロ除算回避
                // （`scale` 計算前に早期 return）。
                let zeros = build_tensor(vec![0f32; 0], input_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = bce_loss_scale(g_value, n, reduction);
                match ops.bce_loss_backward(input_val, target_val, kind, scale) {
                    Ok(dinput) => {
                        if dinput.shape() != input_val.shape() {
                            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: dinput.shape().to_vec(),
                                    rhs: input_val.shape().to_vec(),
                                },
                            )));
                        }
                        // `dTarget` は `dInput` と対称な単純合成
                        // （符号反転）ではないため、`BackendOps::
                        // bce_loss_backward` の doc 契約どおりホスト側の
                        // 逐次 map で求める（新規 GPU カーネル起動・
                        // D2H を増やさない）。
                        let input_data = dense_vec(input_val);
                        let target_data = dense_vec(target_val);
                        let dtarget_data: Vec<f32> = input_data
                            .iter()
                            .zip(target_data.iter())
                            .map(|(&p, &y)| scale * eval::bce_elem_grad_target(p, y, kind))
                            .collect();
                        let dtarget = build_tensor(dtarget_data, dinput.shape());
                        (dinput, dtarget)
                    }
                    Err(BackendError::Unsupported(_)) => {
                        bce_loss_vjp(input_val, target_val, kind, upstream, reduction)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                }
            };
            vec![(input, dinput), (target, dtarget)]
        }
        Op::CrossEntropyLoss {
            logits,
            targets,
            class_dim,
            reduction,
        } => {
            let logits_val = materialize_fallible(nodes, ops, logits)?;
            let dlogits =
                cross_entropy_loss_vjp(logits_val, &targets, class_dim, reduction, upstream);
            // `targets` は非追跡（`Var`/`NodeId` を持たない）ため勾配
            // 寄与を返すのは `logits` の 1 系統のみ（`tape::Op::
            // CrossEntropyLoss` doc 参照）。
            vec![(logits, dlogits)]
        }
        Op::L1Loss {
            pred,
            target,
            reduction,
        } => {
            let pred_val = materialize_fallible(nodes, ops, pred)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = pred_val.numel();
            let (dpred, dtarget) = if n == 0 {
                // `Op::MseLoss` 分岐と同じゼロ除算回避（`scale` 計算前に
                // 早期 return）。
                let zeros = build_tensor(vec![0f32; 0], pred_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = match reduction {
                    Reduction::Mean => g_value / n as f32,
                    Reduction::Sum => g_value,
                };
                // `BackendOps` に対応メソッドを持たない（`tape::Op::
                // L1Loss` doc 参照）ため常にホスト参照実装のみを経由
                // する（`Op::MseLoss`／`Op::HuberLoss` の `Unsupported`
                // フォールバック分岐と異なり、融合カーネル呼び出し自体
                // が存在しない）。
                let dpred_vec = l1_loss_vjp(pred_val, target_val, scale);
                let dtarget_data: Vec<f32> = dpred_vec.iter().map(|&v| -v).collect();
                let dpred_t = build_tensor(dpred_vec, pred_val.shape());
                let dtarget_t = build_tensor(dtarget_data, pred_val.shape());
                (dpred_t, dtarget_t)
            };
            vec![(pred, dpred), (target, dtarget)]
        }
        Op::CrossEntropyLossWithOptions {
            logits,
            targets,
            class_dim,
            reduction,
            options,
        } => {
            let logits_val = materialize_fallible(nodes, ops, logits)?;
            let dlogits = cross_entropy_loss_with_options_vjp(
                logits_val, &targets, class_dim, reduction, &options, upstream,
            );
            // `targets`／`options.class_weight` はいずれも非追跡のため
            // 勾配寄与を返すのは `logits` の 1 系統のみ（`tape::Op::
            // CrossEntropyLossWithOptions` doc 参照）。
            vec![(logits, dlogits)]
        }
        Op::CosineEmbeddingLoss {
            x1,
            x2,
            y,
            margin,
            reduction,
        } => {
            let x1_val = materialize_fallible(nodes, ops, x1)?;
            let x2_val = materialize_fallible(nodes, ops, x2)?;
            let n = if x1_val.shape().len() == 1 {
                1
            } else {
                x1_val.shape()[0]
            };
            let (dx1, dx2) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], x1_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = match reduction {
                    Reduction::Mean => g_value as f64 / n as f64,
                    Reduction::Sum => g_value as f64,
                };
                cosine_embedding_loss_vjp(x1_val, x2_val, &y, margin, scale)
            };
            vec![(x1, dx1), (x2, dx2)]
        }
        Op::MarginRankingLoss {
            x1,
            x2,
            y,
            margin,
            reduction,
        } => {
            let x1_val = materialize_fallible(nodes, ops, x1)?;
            let x2_val = materialize_fallible(nodes, ops, x2)?;
            let n = x1_val.numel();
            let (dx1, dx2) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], x1_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = match reduction {
                    Reduction::Mean => g_value as f64 / n as f64,
                    Reduction::Sum => g_value as f64,
                };
                margin_ranking_loss_vjp(x1_val, x2_val, &y, margin, scale)
            };
            vec![(x1, dx1), (x2, dx2)]
        }
        Op::TripletMarginLoss {
            anchor,
            positive,
            negative,
            options,
            reduction,
        } => {
            let anchor_val = materialize_fallible(nodes, ops, anchor)?;
            let positive_val = materialize_fallible(nodes, ops, positive)?;
            let negative_val = materialize_fallible(nodes, ops, negative)?;
            let shape = anchor_val.shape();
            let n = if shape.len() == 1 { 1 } else { shape[0] };
            let (danchor, dpositive, dnegative) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], shape);
                (zeros.clone(), zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = match reduction {
                    Reduction::Mean => g_value as f64 / n as f64,
                    Reduction::Sum => g_value as f64,
                };
                triplet_margin_loss_vjp(anchor_val, positive_val, negative_val, &options, scale)
            };
            vec![
                (anchor, danchor),
                (positive, dpositive),
                (negative, dnegative),
            ]
        }
        Op::CosineSimilarity { x1, x2, dim, eps } => {
            let x1_val = materialize_fallible(nodes, ops, x1)?;
            let x2_val = materialize_fallible(nodes, ops, x2)?;
            let (dx1, dx2) = cosine_similarity_vjp(x1_val, x2_val, upstream, dim, eps);
            vec![(x1, dx1), (x2, dx2)]
        }
        Op::PairwiseDistance {
            x1,
            x2,
            p,
            eps,
            keepdim,
        } => {
            let x1_val = materialize_fallible(nodes, ops, x1)?;
            let x2_val = materialize_fallible(nodes, ops, x2)?;
            // upstream は出力 shape（`keepdim` 真なら入力と同 rank、偽なら 1 つ少ない）。要素数は行数で
            // どちらでも同じなので VJP 本体は `keepdim` を見ない。不変条件だけ検査する。
            debug_assert_eq!(
                upstream.shape().len(),
                x1_val.shape().len() - usize::from(!keepdim)
            );
            let (dx1, dx2) = pairwise_distance_vjp(x1_val, x2_val, upstream, p, eps);
            vec![(x1, dx1), (x2, dx2)]
        }
        Op::PoissonNllLoss {
            input,
            target,
            options,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = input_val.numel();
            let (dinput, dtarget) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], input_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = match reduction {
                    Reduction::Mean => g_value as f64 / n as f64,
                    Reduction::Sum => g_value as f64,
                };
                poisson_nll_loss_vjp(input_val, target_val, &options, scale)
            };
            vec![(input, dinput), (target, dtarget)]
        }
        Op::BceWithLogitsPosWeightLoss {
            input,
            target,
            pos_weight,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = input_val.numel();
            let (dinput, dtarget) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], input_val.shape());
                (zeros.clone(), zeros)
            } else {
                let scale = elementwise_loss_scale(upstream, reduction, n);
                eval::elementwise_loss::bce_with_logits_pos_weight_loss_vjp(
                    input_val,
                    target_val,
                    &pos_weight,
                    scale,
                )
            };
            vec![(input, dinput), (target, dtarget)]
        }
        Op::HingeEmbeddingLoss {
            input,
            y,
            margin,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let n = input_val.numel();
            let dinput = if n == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let scale = elementwise_loss_scale(upstream, reduction, n);
                eval::elementwise_loss::hinge_embedding_loss_vjp(input_val, &y, margin, scale)
            };
            vec![(input, dinput)]
        }
        Op::SoftMarginLoss {
            input,
            y,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let n = input_val.numel();
            let dinput = if n == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let scale = elementwise_loss_scale(upstream, reduction, n);
                eval::elementwise_loss::soft_margin_loss_vjp(input_val, &y, scale)
            };
            vec![(input, dinput)]
        }
        Op::GaussianNllLoss {
            input,
            target,
            var,
            options,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let var_val = materialize_fallible(nodes, ops, var)?;
            let n = input_val.numel();
            let (dinput, dtarget, dvar) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], input_val.shape());
                (zeros.clone(), zeros.clone(), zeros)
            } else {
                let scale = elementwise_loss_scale(upstream, reduction, n);
                eval::elementwise_loss::gaussian_nll_loss_vjp(
                    input_val,
                    target_val,
                    var_val,
                    options.eps_value(),
                    scale,
                )
            };
            vec![(input, dinput), (target, dtarget), (var, dvar)]
        }
        Op::MultiMarginLoss {
            input,
            targets,
            weight,
            p,
            margin,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let dinput = if input_val.numel() == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                // `Mean` の分母は行数 N（rank 1 は 1）。numel ではない。
                let (rows, _) = eval::margin_focal_loss::rows_cols(input_val.shape());
                let scale = elementwise_loss_scale(upstream, reduction, rows);
                eval::margin_focal_loss::multi_margin_loss_vjp(
                    input_val,
                    &targets,
                    weight.as_deref(),
                    p,
                    margin,
                    scale,
                )
            };
            vec![(input, dinput)]
        }
        Op::MultiLabelMarginLoss {
            input,
            targets,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let dinput = if input_val.numel() == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let (rows, _) = eval::margin_focal_loss::rows_cols(input_val.shape());
                let scale = elementwise_loss_scale(upstream, reduction, rows);
                eval::margin_focal_loss::multilabel_margin_loss_vjp(input_val, &targets, scale)
            };
            vec![(input, dinput)]
        }
        Op::MultiLabelSoftMarginLoss {
            input,
            target,
            weight,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let dinput = if input_val.numel() == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let (rows, _) = eval::margin_focal_loss::rows_cols(input_val.shape());
                let scale = elementwise_loss_scale(upstream, reduction, rows);
                eval::margin_focal_loss::multilabel_soft_margin_loss_vjp(
                    input_val,
                    &target,
                    weight.as_deref(),
                    scale,
                )
            };
            vec![(input, dinput)]
        }
        Op::SigmoidFocalLoss {
            input,
            target,
            alpha,
            gamma,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let n = input_val.numel();
            let dinput = if n == 0 {
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let scale = elementwise_loss_scale(upstream, reduction, n);
                eval::margin_focal_loss::sigmoid_focal_loss_vjp(
                    input_val, &target, alpha, gamma, scale,
                )
            };
            vec![(input, dinput)]
        }
        Op::CtcLoss {
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            options,
            reduction,
        } => {
            let log_probs_val = materialize_fallible(nodes, ops, log_probs)?;
            let shape = log_probs_val.shape();
            let n = if shape.len() == 3 { shape[1] } else { 0 };
            let dlog_probs = if n == 0 {
                build_tensor(vec![0f32; log_probs_val.numel()], shape)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0) as f64;
                ctc_loss_vjp(
                    log_probs_val,
                    &targets,
                    &input_lengths,
                    &target_lengths,
                    &options,
                    reduction,
                    g_value,
                )
            };
            vec![(log_probs, dlog_probs)]
        }
        Op::NllLoss {
            input,
            targets,
            class_dim,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let n = targets.numel();
            let dinput = if n == 0 {
                // `mse_loss` の `Op::MseLoss` 分岐と同じゼロ除算回避
                // （`scale` 計算前に早期 return）。
                build_tensor(vec![0f32; 0], input_val.shape())
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = nll_loss_scale(g_value, n, reduction);
                match ops.nll_loss_backward(input_val.shape(), &targets, class_dim, scale) {
                    Ok(dinput) => {
                        if dinput.shape() != input_val.shape() {
                            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: dinput.shape().to_vec(),
                                    rhs: input_val.shape().to_vec(),
                                },
                            )));
                        }
                        dinput
                    }
                    Err(BackendError::Unsupported(_)) => {
                        nll_loss_vjp(input_val, &targets, class_dim, reduction, upstream)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                }
            };
            // `targets` は非追跡（`Var`/`NodeId` を持たない）ため勾配
            // 寄与を返すのは `input` の 1 系統のみ（`tape::Op::NllLoss`
            // doc 参照）。
            vec![(input, dinput)]
        }
        Op::KlDivLoss {
            input,
            target,
            kind,
            reduction,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let target_val = materialize_fallible(nodes, ops, target)?;
            let n = input_val.numel();
            let (dinput, dtarget) = if n == 0 {
                let zeros = build_tensor(vec![0f32; 0], input_val.shape());
                (zeros.clone(), zeros)
            } else {
                let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
                let scale = kl_div_loss_scale(g_value, n, reduction);
                match ops.kl_div_loss_backward(input_val, target_val, kind, scale) {
                    Ok(dinput) => {
                        if dinput.shape() != input_val.shape() {
                            return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: dinput.shape().to_vec(),
                                    rhs: input_val.shape().to_vec(),
                                },
                            )));
                        }
                        // `dTarget` は `dInput` と対称な単純合成（符号
                        // 反転）ではないため、`BackendOps::
                        // kl_div_loss_backward` の doc 契約どおりホスト
                        // 側の逐次 map で求める（新規 GPU カーネル起動・
                        // D2H を増やさない）。
                        let input_data = dense_vec(input_val);
                        let target_data = dense_vec(target_val);
                        let dtarget_data: Vec<f32> = input_data
                            .iter()
                            .zip(target_data.iter())
                            .map(|(&x, &t)| scale * eval::kl_div_elem_grad_target(x, t, kind))
                            .collect();
                        let dtarget = build_tensor(dtarget_data, dinput.shape());
                        (dinput, dtarget)
                    }
                    Err(BackendError::Unsupported(_)) => {
                        kl_div_loss_vjp(input_val, target_val, kind, upstream, reduction)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                }
            };
            vec![(input, dinput), (target, dtarget)]
        }
        // デバイス常駐パラメータの葉（イシュー #1022）。`Op::Leaf` と同じく
        // 入力を持たないため寄与なし（`tape::Op::ResidentLeaf` doc 参照）。
        Op::ResidentLeaf { .. } => Vec::new(),
        // デバイス常駐 weight（・bias）で forward した Linear 相当ノード
        // （イシュー #1022）。`resident`（`ResidentResolver`）経由でしか
        // `weight` の `DeviceBuffer<f32>` を取得できないため、`None` の
        // 場合は型付きエラーで拒否する（`tape::Op::LinearResident` doc
        // 「素の `Tape::backward`（resolver なし）では型付きエラー」）。
        Op::LinearResident {
            input,
            weight,
            bias,
            act,
        } => {
            let Some(resident) = resident else {
                return Err(AutodiffError::InvalidArgument(
                    "grad::vjp: Op::LinearResident requires DeviceParamStore::backward (a plain \
                     Tape::backward cannot resolve the resident weight buffer)"
                        .to_string(),
                ));
            };
            // `weight`／`bias` の `NodeId` は `DeviceParamStore::
            // register_resident_params`／`snapshot_resident_params` が発行した
            // `ResidentLeaf` から来るが、`ResidentLeaf` 自体はライフタイム引数のみで
            // `Tape` の同一性を保証しない（`optim::device_store::ResidentLeaf::tape_id`
            // 検証は `linear_forward` 側。`optim/device_store.rs` モジュール冒頭参照）。
            // 縦深防御として `nodes[weight.0]` の直接添字アクセス（別テープの葉が混入
            // した場合に範囲外添字 panic・無関係ノード誤読の余地がある）ではなく
            // `nodes.get(...)` を使い、fail-closed に拒否する
            // （`.claude/rules/security.md` A08）。
            let weight_node = nodes.get(weight.0).ok_or_else(|| {
                AutodiffError::InvalidArgument(
                    "grad::vjp: Op::LinearResident.weight node_id is out of range for this tape \
                     (contract violation: leaf registered on a different Tape?)"
                        .to_string(),
                )
            })?;
            let (store_id, slot) = match &weight_node.op {
                Op::ResidentLeaf { store_id, slot } => (*store_id, *slot),
                _ => {
                    return Err(AutodiffError::InvalidArgument(
                        "grad::vjp: Op::LinearResident.weight does not point to an \
                         Op::ResidentLeaf node (contract violation)"
                            .to_string(),
                    ));
                }
            };
            let w_dev = resident.resident_buffer(store_id, slot)?;
            let x_val = materialize_fallible(nodes, ops, input)?;

            // epilogue activation のマスク段（イシュー #1044）。`act ==
            // Relu` の場合、フォワードで融合した ReLU の劣勾配
            // （`Op::Relu` の VJP と同じ `out_value > 0` 規約。`out_value`
            // は bias 加算後・activation 適用後の forward 記録値なので
            // ここから直接マスクを復元でき、前活性化の再計算・追加ノード
            // を必要としない）を先に適用し、以降は「非融合の
            // `Op::LinearResident`（`act: None`）の VJP と同じ勾配 `g`」
            // として扱う。`upstream` はこの層が最終出力層でない限り
            // 下流の `Op::LinearResident` d_input が返す非連続転置 view
            // でありうるが、`elementwise_mul_mask` が stride 対応で
            // 読むためコピーは発生しない（イシュー #1577）。
            let masked_upstream;
            let g: &Tensor<f32> = match act {
                Activation::None => upstream,
                Activation::Relu => {
                    masked_upstream = elementwise_mul_mask(upstream, out_value, |v| v > 0.0);
                    &masked_upstream
                }
                // `Activation` は `#[non_exhaustive]`（`tensor-core::
                // backend_ops`）のため、autodiff クレート外から見た未知の
                // 将来 variant に対しては、誤った勾配（マスクなし）を
                // 静かに返すのではなく fail-closed で拒否する
                // （`.claude/rules/security.md` A08）。
                _ => {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "grad::vjp: Op::LinearResident has an unsupported Activation variant \
                         ({act:?}); the VJP mask is only defined for None/Relu"
                    )));
                }
            };

            // d_weight = x^T @ g（既存 `matmul_vjp` の `dB` と同一式。`x`・`g` は
            // いずれもホスト常駐）。`ops.gemm_fp32_strict`（forward と同じ CPU BLIS／
            // CUDA／Metal カーネルを経由するが CUDA の TF32 opt-in フラグには追従しない
            // 入口。冒頭コメント参照）を経由するため、`x_t`（`transpose2d` の zero-copy
            // view）の扱いはバックエンド実装依存になる。
            // - CPU: dense な転置 view（`strides() == [1, shape()[0]]`）を判定できる限り
            //   `contiguous()` の再パックコピーを経由せず BLIS packing 側で直接吸収する
            //   専用入口（TN パターン。`gemm_blis_parallel_tn`）へ渡す（`narrow` 後の転置・
            //   TT は一般 stride 非対応のため `contiguous()` フォールバック）。
            // - CUDA: 同型の判定で GPU 側 smem 転置カーネル → 既存 NN GEMM カーネルへ渡す
            //   専用入口（`CudaGemm::run_tiled_f32_tn`）を持つ。
            // - Metal: 片側転置（NT/TN）を `layout::classify_2d` で分類できる場合に限り、
            //   `contiguous()` を経由せず classic strided カーネル入口
            //   （`gemm::MetalGemm::dispatch_strided_bias_act_prepared`）へ分岐する
            //   （既存 NN 経路 `dispatch_auto` とは別カーネルのため、数値契約は bit 一致
            //   ではなく REQ-2 統一複合判定。`docs/matmul-vjp-zero-copy-decision.md` §4.4）。
            //   TT・分類不能形状は `contiguous()` を経由する。
            let x_t = transpose2d(x_val);

            // d_weight をホストへ戻さずデバイス常駐のまま `resolver`
            // （`DeviceParamStore`）の grad staging へ直接書き込めるか試みる
            // （`ResidentResolver::fill_resident_weight_grad`。既定 `Ok(false)`）。
            // 成功した場合、`weight` の勾配は `contributions` に含めない
            // （`Gradients::get()` からは「未到達」と区別できなくなるが、公開 API から
            // `Op::ResidentLeaf` の `Var` を得る経路は無いため実害はない。
            // `DeviceParamStore::step` は自身の grad staging を直接参照する）。
            // `Unsupported`（バックエンドが `gemm_fp32_strict_into`／`MemoryOps` を実装
            // しない。CPU・CUDA・Metal は実装済みで通常到達しない）の場合のみ、ホスト経路
            // （`ops.gemm_fp32_strict`）へフォールバックする（判定迂回を作らない。
            // `.claude/rules/security.md` A08）。`weight` は今差分している `weight_node` の
            // `NodeId` そのもので、`tape_id`／`tape_epoch` と併せて resident 書き込みの
            // 由来として実装側へ渡す。
            //
            // この呼び出し（encode-only。Metal では GPU コマンドバッファへ積むだけ）は、
            // 下の `gemm_resident_lhs`（d_input。Metal では同期点を持つ）より **前** に
            // 置く。両者は独立で出力は bit 同一のまま、d_weight のコマンドが d_input の
            // 同期 1 回で flush される（`docs/backend-metal-command-batching-design.md` §7.4）。
            //
            // bias の `Op::ResidentLeaf` 解決もこの呼び出しより前に行う（bias も同時に
            // resident staging へ書き込めるか試みるため。同 doc §10「案 A′」）。bias が
            // `Some` でも `Op::ResidentLeaf` でない／`store_id` が weight と異なる場合は
            // `bias_target` を `None` のままにし、bias は常にホスト `reduce_bias_grad`
            // フォールバックへ回す（`fill_resident_weight_grad` は weight のみを試み
            // `bias_filled: false` を返す）。`nodes.get(...)` は `weight` と同じ理由
            // （範囲外添字 panic 防止・fail-closed）で経由する。
            let bias_node = match bias {
                Some(bias_id) => Some(nodes.get(bias_id.0).ok_or_else(|| {
                    AutodiffError::InvalidArgument(
                        "grad::vjp: Op::LinearResident.bias node_id is out of range for this \
                         tape (contract violation: leaf registered on a different Tape?)"
                            .to_string(),
                    )
                })?),
                None => None,
            };
            let bias_target = match (bias, bias_node) {
                (Some(bias_id), Some(node)) => match &node.op {
                    Op::ResidentLeaf {
                        store_id: bias_store_id,
                        slot: bias_slot,
                    } if *bias_store_id == store_id => Some(ResidentBiasTarget {
                        slot: *bias_slot,
                        node_id: bias_id,
                        shape: node.shape.clone(),
                    }),
                    // 別 store の葉、または `Op::ResidentLeaf` 以外
                    // （理論上到達しないはず——`DeviceParamStore::
                    // linear_forward` は bias も `ResidentLeaf` としてのみ
                    // 受け付ける——だが fail-closed に「resident 化を
                    // 試みない」側へ倒す。誤った勾配を書き込むより安全）。
                    _ => None,
                },
                _ => None,
            };

            let outcome = resident.fill_resident_weight_grad(
                ops,
                store_id,
                slot,
                tape_id,
                tape_epoch,
                weight,
                &x_t,
                g,
                bias_target,
            )?;

            // d_input^T = W @ g^T（`W: [k,n]`・`g: [m,n]` → `g^T: [n,m]`
            // → `tmp: [k,m]`）。`W` はデバイス常駐のまま
            // `ops.gemm_resident_lhs` へ渡し、ホストへ download しない
            // （本イシューの受け入れ条件の中核）。イシュー #1563: 本
            // 呼び出しの同期点は、直前に encode-only で積んだ同じ層の
            // d_weight のコマンドバッファも合流させて完了させる合流点
            // になる（`crates/backend-metal/src/ops.rs::
            // gemm_resident_lhs` doc 参照）。
            //
            // イシュー #3246（決定記録 `docs/autodiff-nograd-leaf-dinput-skip-decision.md`
            // #3245 §4・§5）: 入力ノードが `requires_grad=false`
            // （`var_no_grad`・`detach` 由来）の場合、`backward.rs` の
            // `requires_grad` ゲートが d_input の寄与を `accumulate` へ渡さず
            // 捨てる。捨てられることが確定している寄与を最初から作らない
            // （`transpose2d`×2 と `gemm_resident_lhs` を省く）。判定は
            // `Op::Leaf` か否かではなく `requires_grad` を正とする。
            // Metal の #1563 の合流点は d_input を計算する場合に限られる。
            // d_weight・bias の計算は d_input と独立のため値は bit 同一。
            let input_requires_grad = nodes
                .get(input.0)
                .ok_or_else(|| {
                    AutodiffError::InvalidArgument(
                        "grad::vjp: Op::LinearResident.input node_id is out of range for this \
                         tape (contract violation)"
                            .to_string(),
                    )
                })?
                .requires_grad;
            let mut contributions = Vec::with_capacity(3);
            if input_requires_grad {
                let g_t = transpose2d(g);
                let tmp = ops
                    .gemm_resident_lhs(w_dev, &g_t)
                    .map_err(AutodiffError::Backend)?;
                let d_input = transpose2d(&tmp);
                contributions.push((input, d_input));
            }
            if !outcome.weight_filled {
                let d_weight = ops
                    .gemm_fp32_strict(&x_t, g)
                    .map_err(AutodiffError::Backend)?;
                contributions.push((weight, d_weight));
            }
            if let (Some(bias_id), Some(bias_node)) = (bias, bias_node)
                && !outcome.bias_filled
            {
                // bias の勾配は `Op::Add` の VJP と同じ縮約の基本形
                // （行方向ブロードキャストの逆演算）だが、`reduce_bias_
                // grad`（f64 アキュムレータ経由。上記 doc 参照）へ委譲
                // する——resident 経由で書き込めた場合（`outcome.
                // bias_filled`）はここへ来ない（weight と対称の
                // 「resident 成功時は無駄な計算をスキップする」最適化。
                // `fill_resident_weight_grad` doc 参照）が、resident
                // 非対応バックエンドのフォールバックがここに来るため、
                // resident 経路（f64 逐次和）と数値方式を揃える
                // 必要がある。
                let d_bias = reduce_bias_grad(g, &bias_node.shape);
                contributions.push((bias_id, d_bias));
            }
            contributions
        }
        Op::LinearAct {
            input,
            weight,
            bias,
            act,
            // `compute_dtype`（イシュー #1960）は forward の計算精度
            // 記録専用のフィールドであり、backward（VJP）の計算式自体は
            // 常に f32（`docs/autodiff-low-precision-linear-design.md`
            // 「backward は意図的に f32 のまま」）で `compute_dtype` を
            // 見て分岐しない。ここで束縛するのは、未対応 `Activation`
            // 拒否時の診断メッセージへ含めるため（下記 `format!`）。
            compute_dtype,
        } => {
            let w_val = materialize_fallible(nodes, ops, weight)?;
            let x_val = materialize_fallible(nodes, ops, input)?;

            // epilogue activation のマスク段（`Op::LinearResident` と同じ
            // `out_value > 0` 規約。イシュー #1044）。`upstream` が
            // 非連続転置 view の場合の扱いは `Op::LinearResident` 分岐
            // の同型コメント（イシュー #1577）を参照。
            let masked_upstream;
            let g: &Tensor<f32> = match act {
                Activation::None => upstream,
                Activation::Relu => {
                    masked_upstream = elementwise_mul_mask(upstream, out_value, |v| v > 0.0);
                    &masked_upstream
                }
                // `Activation` は `#[non_exhaustive]`（`tensor-core::
                // backend_ops`）のため、autodiff クレート外から見た未知の
                // 将来 variant に対しては、誤った勾配（マスクなし）を
                // 静かに返すのではなく fail-closed で拒否する
                // （`.claude/rules/security.md` A08）。
                _ => {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "grad::vjp: Op::LinearAct (compute_dtype={compute_dtype:?}) has an \
                         unsupported Activation variant ({act:?}); the VJP mask is only \
                         defined for None/Relu"
                    )));
                }
            };

            let (d_input, d_weight) = matmul_vjp(ops, x_val, w_val, g)?;
            let mut contributions = vec![(input, d_input), (weight, d_weight)];
            if let Some(bias_id) = bias {
                let bias_shape = &nodes[bias_id.0].shape;
                // `Op::LinearResident` の resident フォールバック（上記
                // `reduce_bias_grad` doc 参照）と数値方式を揃える
                // （fresh〈本 Op〉/reuse 間の一致）。
                let d_bias = reduce_bias_grad(g, bias_shape);
                contributions.push((bias_id, d_bias));
            }
            contributions
        }
        Op::Conv1dReluAddMax {
            input,
            weight,
            bias,
            mask,
            padding,
            fwd,
            x_packed,
        } => crate::conv_pool_fused::backward_contributions(
            nodes, ops, upstream, input, weight, bias, mask, padding, &fwd, &x_packed,
        )?,
        // `Var::conv2d`（im2col＋GEMM。イシュー #1764・設計 `docs/
        // conv-ops-design.md` §6）。forward の col は合成 backward の見込みのとき
        // `saved_col` に保持され、`None` のときだけ im2col を再計算する。GEMM は常に
        // `gemm_batched_fp32_strict`（ホストフォールバックなし。
        // `matmul_vjp` と同じ扱い）。
        Op::Conv2d {
            input,
            weight,
            bias,
            params,
            // VJP は forward の計算精度を見ない（backward は常に f32。
            // `compute_dtype` doc 参照。イシュー #2071）。ここで束縛
            // するのは、記録された dtype が既知の 3 値
            // （F32／F16／Bf16）のいずれでもない場合を fail-closed で
            // 検知する sanity check（下記）に使うため
            // （`Op::LinearAct` 分岐が診断メッセージへ含める先例と
            // 同じ「記録専用フィールドを読む正当な理由」）。
            compute_dtype,
            saved_col,
        } => {
            check_conv2d_compute_dtype(compute_dtype)?;
            let input_val = materialize_fallible(nodes, ops, input)?;
            let weight_val = materialize_fallible(nodes, ops, weight)?;
            conv2d_vjp_dispatch(
                ops,
                nodes,
                upstream,
                input_val,
                weight_val,
                ConvTargets {
                    input,
                    weight,
                    bias,
                },
                &params,
                saved_col,
            )?
        }
        // `conv3d_ops::conv3d`（im2col3d＋GEMM。イシュー #2158・設計
        // `docs/conv-ops-design.md` §16）。[`Op::Conv2d`] VJP の空間 3
        // 軸一般化——col は `Op::Conv3d` に保持しないため im2col3d を
        // 再計算する。GEMM は常に `gemm_batched_fp32_strict`（ホスト
        // フォールバックなし）。低精度 conv3d はスコープ外のため
        // `compute_dtype` フィールドを持たない（`Op::Conv2d` との差異）。
        Op::Conv3d {
            input,
            weight,
            bias,
            params,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let weight_val = materialize_fallible(nodes, ops, weight)?;
            let input_shape = input_val.shape().to_vec();
            let weight_shape = weight_val.shape().to_vec();

            let groups = params.groups();
            let cout = weight_shape[0];
            let cout_g = cout / groups.max(1);

            let upstream_shape = upstream.shape().to_vec();
            let n_batch = upstream_shape[0];
            let dout = upstream_shape[2];
            let hout = upstream_shape[3];
            let wout = upstream_shape[4];
            let p = dout
                .checked_mul(hout)
                .and_then(|v| v.checked_mul(wout))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            // `upstream` は転置 view で来うるため `contiguous()` してから
            // reshape する（`Op::Conv2d` VJP と同じ前提）。
            let g5 = upstream
                .contiguous()
                .reshape(&[n_batch, groups, cout_g, p])
                .map_err(AutodiffError::Shape)?;

            let im2col_shape = fandhe_ai_tensor_core::im2col3d_out_shape(&input_shape, &params)
                .map_err(AutodiffError::Shape)?;
            let col = im2col3d_with_fallback(ops, input_val, &params, &im2col_shape)?;
            let k_g = im2col_shape[2];

            // d_weight（相関）: dw_full = gemm_batched_fp32_strict(g5, colᵀ)
            //   -> [N, G, Cout_g, K_g] -> N 軸を f64 で縮約
            //   -> [Cout, Cin_g, kD, kH, kW] へ reshape。
            let d_weight = conv3d_dw_from_col(ops, &g5, &col, groups, cout_g, k_g, &weight_shape)?;

            // d_input（転置畳み込み）: d_col = gemm_batched_fp32_strict(w_matᵀ, g5)
            //   -> [N, G, K_g, P] -> col2im3d。
            let w_mat = weight_val
                .contiguous()
                .reshape(&[groups, cout_g, k_g])
                .map_err(AutodiffError::Shape)?;
            let w_mat_t = transpose_last2(&w_mat);
            let d_col = ops
                .gemm_batched_fp32_strict(&w_mat_t, &g5)
                .map_err(AutodiffError::Backend)?;
            let d_input = col2im3d_with_fallback(ops, &d_col, &input_shape, &params)?;

            let mut contributions = vec![(input, d_input), (weight, d_weight)];
            if let Some(bias_id) = bias {
                // d_bias[c] = Σ_{n, od, oh, ow} upstream[n, c, od, oh, ow]
                //   （`Op::Conv2d` VJP §6.3 と同じ f64 逐次加算契約。
                //   `permute([0,2,3,4,1])` で Cout 軸を末尾へ動かしてから
                //   `reduce_bias_grad_rows` の行縮約契約を再利用する）。
                let cout_usize = weight_shape[0];
                let permuted = upstream
                    .permute(&[0, 2, 3, 4, 1])
                    .map_err(AutodiffError::Shape)?;
                let rows = permuted
                    .contiguous()
                    .reshape(&[n_batch * p, cout_usize])
                    .map_err(AutodiffError::Shape)?;
                let bias_data = eval::reduce_bias_grad_rows(&rows);
                let d_bias = build_tensor(bias_data, &nodes[bias_id.0].shape);
                contributions.push((bias_id, d_bias));
            }
            contributions
        }
        // `Var::conv_transpose2d`（col2im＋GEMM。イシュー #2067・設計
        // `docs/conv-ops-design.md` §15）。`weight`: `[Cin, Cout_g,
        // kH, kW]`（`Op::Conv2d` と先頭 2 軸が逆）。`col` を保持しない
        // ため `im2col`（上流 `g` に対して）を再計算する（`Op::Conv2d`
        // VJP と同型の再計算方針）。
        //
        // 「VJP は conv2d forward へ帰着する（転置畳み込みの随伴が
        // 通常畳み込みそのもの）」という設計 doc §15 の核心関係:
        // d_input = gemm_batched_fp32_strict(w_mat, im2col(g))
        //   （＝ `Var::conv2d(g, weight, None, …)` の forward と同じ
        //   im2col＋GEMM 合成。**`conv2d_with_fallback` は直接呼ばない**
        //   ——`ops.conv2d` override フックと非 strict `gemm_batched`
        //   を経由してしまうと「VJP は TF32 opt-in に追従しない」
        //   方針〈`matmul`／`Op::Conv2d` と同じ〉を破るため）。
        Op::ConvTranspose2d {
            input,
            weight,
            bias,
            params,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let weight_val = materialize_fallible(nodes, ops, weight)?;
            let input_shape = input_val.shape().to_vec();
            let weight_shape = weight_val.shape().to_vec();

            let groups = params.groups();
            let cin = input_shape[1];
            let cin_g = cin / groups.max(1);

            let g_c = upstream.contiguous();
            let g_shape = g_c.shape().to_vec();
            let n_batch = g_shape[0];
            let hout = g_shape[2];
            let wout = g_shape[3];
            let p = hout
                .checked_mul(wout)
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

            let im2col_shape = fandhe_ai_tensor_core::im2col_out_shape(&g_shape, &params)
                .map_err(AutodiffError::Shape)?;
            let col_g = im2col_with_fallback(ops, &g_c, &params, &im2col_shape)?;
            let k_g = im2col_shape[2];

            // d_input（＝ conv2d(g, weight) forward）: gemm_batched_
            //   fp32_strict(w_mat, col_g).reshape([N, Cin, H, W])。
            let w_mat = weight_val
                .contiguous()
                .reshape(&[groups, cin_g, k_g])
                .map_err(AutodiffError::Shape)?;
            let d_input_mat = ops
                .gemm_batched_fp32_strict(&w_mat, &col_g)
                .map_err(AutodiffError::Backend)?;
            let d_input = d_input_mat
                .reshape(&input_shape)
                .map_err(AutodiffError::Shape)?;

            // d_weight: gemm_batched_fp32_strict(x4, col_gᵀ)
            //   -> [N, G, Cin_g, K_g] -> N 軸を f64 で縮約
            //   -> [Cin, Cout_g, kH, kW] へ reshape。
            let x4 = input_val
                .contiguous()
                .reshape(&[n_batch, groups, cin_g, input_shape[2] * input_shape[3]])
                .map_err(AutodiffError::Shape)?;
            let d_weight =
                conv_transpose2d_dw_from_col(ops, &x4, &col_g, groups, cin_g, k_g, &weight_shape)?;

            let mut contributions = vec![(input, d_input), (weight, d_weight)];
            if let Some(bias_id) = bias {
                // d_bias[c] = Σ_{n, oh, ow} upstream[n, c, oh, ow]
                //   （`Op::Conv2d` の d_bias と同一契約。f64 逐次和）。
                let cout_usize = nodes[bias_id.0].shape[0];
                let permuted = g_c.permute(&[0, 2, 3, 1]).map_err(AutodiffError::Shape)?;
                let rows = permuted
                    .contiguous()
                    .reshape(&[n_batch * p, cout_usize])
                    .map_err(AutodiffError::Shape)?;
                let bias_data = eval::reduce_bias_grad_rows(&rows);
                let d_bias = build_tensor(bias_data, &nodes[bias_id.0].shape);
                contributions.push((bias_id, d_bias));
            }
            contributions
        }
        // `conv_transpose3d_ops::conv_transpose3d`（イシュー #2644）。`Op::ConvTranspose2d` の空間 3 軸
        // 一般化で、`col` は保持せず `im2col3d` を再計算する。d_input は「通常 conv3d の forward」と
        // 同一の合成（`gemm_batched_fp32_strict`。VJP は TF32 opt-in に追従しない既存方針。
        // `conv3d_with_fallback` は直接呼ばない）、d_weight の N 軸縮約は `f64`、d_bias は
        // `eval::reduce_bias_grad_rows`（`f64` 逐次和・1 回 downcast。`.claude/rules/coding-rust.md`）。
        Op::ConvTranspose3d {
            input,
            weight,
            bias,
            params,
        } => {
            let input_val = materialize_fallible(nodes, ops, input)?;
            let weight_val = materialize_fallible(nodes, ops, weight)?;
            let input_shape = input_val.shape().to_vec();
            let weight_shape = weight_val.shape().to_vec();
            let g_c = upstream.contiguous();
            let g_shape = g_c.shape().to_vec();
            if input_shape.len() != 5 || weight_shape.len() != 5 || g_shape.len() != 5 {
                return Err(AutodiffError::Backward(format!(
                    "Op::ConvTranspose3d の VJP: rank が 5 でない（input={input_shape:?}, weight={weight_shape:?}, upstream={g_shape:?}。契約違反）"
                )));
            }
            let groups = params.groups();
            let cin = input_shape[1];
            let cin_g = cin / groups.max(1);
            let n_batch = g_shape[0];
            let dhw_in = input_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let p = g_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

            let mut contributions: Vec<(NodeId, Tensor<f32>)>;
            if n_batch == 0 {
                // 空バッチ: GEMM を呼ばずゼロ勾配（d_weight／d_bias は空和 0）を返す。
                contributions = vec![
                    (
                        input,
                        Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?,
                    ),
                    (
                        weight,
                        Tensor::zeros(&weight_shape).map_err(AutodiffError::Shape)?,
                    ),
                ];
                if let Some(bias_id) = bias {
                    contributions.push((
                        bias_id,
                        Tensor::zeros(&nodes[bias_id.0].shape).map_err(AutodiffError::Shape)?,
                    ));
                }
                contributions
            } else {
                let im2col_shape = fandhe_ai_tensor_core::im2col3d_out_shape(&g_shape, &params)
                    .map_err(AutodiffError::Shape)?;
                let k_g = im2col_shape[2];
                let kvol: usize = weight_shape[2..].iter().product();
                if im2col_shape[3] != dhw_in || k_g != weight_shape[1] * kvol {
                    return Err(AutodiffError::Backward(format!(
                        "Op::ConvTranspose3d の VJP: upstream {g_shape:?} から導出した im2col3d shape {im2col_shape:?} が input {input_shape:?}／weight {weight_shape:?} と整合しない（契約違反）"
                    )));
                }
                let col_g = im2col3d_with_fallback(ops, &g_c, &params, &im2col_shape)?;

                let w_mat = weight_val
                    .contiguous()
                    .reshape(&[groups, cin_g, k_g])
                    .map_err(AutodiffError::Shape)?;
                let d_input = ops
                    .gemm_batched_fp32_strict(&w_mat, &col_g)
                    .map_err(AutodiffError::Backend)?
                    .reshape(&input_shape)
                    .map_err(AutodiffError::Shape)?;

                let x5 = input_val
                    .contiguous()
                    .reshape(&[n_batch, groups, cin_g, dhw_in])
                    .map_err(AutodiffError::Shape)?;
                let d_weight = conv_transpose3d_dw_from_col(
                    ops,
                    &x5,
                    &col_g,
                    groups,
                    cin_g,
                    k_g,
                    &weight_shape,
                )?;

                contributions = vec![(input, d_input), (weight, d_weight)];
                if let Some(bias_id) = bias {
                    let cout_usize = nodes[bias_id.0].shape[0];
                    let permuted = g_c
                        .permute(&[0, 2, 3, 4, 1])
                        .map_err(AutodiffError::Shape)?;
                    let rows = permuted
                        .contiguous()
                        .reshape(&[n_batch * p, cout_usize])
                        .map_err(AutodiffError::Shape)?;
                    let bias_data = eval::reduce_bias_grad_rows(&rows);
                    let d_bias = build_tensor(bias_data, &nodes[bias_id.0].shape);
                    contributions.push((bias_id, d_bias));
                }
                contributions
            }
        }
        // view ノード（イシュー #1047・親 #1043「カーネル融合・autodiff
        // 実行モデルの強化」）。`Reshape`/`Transpose` は逆写像も同じ演算
        // 族（reshape は「元の shape へ戻す」・transpose は対合）で
        // 表現でき、いずれも zero-copy（`Tensor::reshape`/`transpose`
        // が `storage: Arc<Storage>` を共有するのみ）。中間バッファを
        // 持たないという本イシューの受け入れ条件は、forward（`tape.rs::
        // resolve_view`）だけでなく backward（本 VJP）でも成立する。
        Op::Reshape { input } => {
            let input_shape = &nodes[input.0].shape;
            // `upstream` は out_shape（このノード自身の shape）を持つ。
            // 非 contiguous（例: 上流に `transpose` が挟まる）な場合は
            // zero-copy な `reshape` が `ShapeError::NonContiguousReshape`
            // を返しうるため、その場合に限り `contiguous()`（明示コピー）
            // を経由してから戻す（勾配バッファ側の話であり、view ノード
            // 自身が確保を持つわけではない。zero-copy を優先する順序を
            // 明記する）。
            let da = match upstream.reshape(input_shape) {
                Ok(t) => t,
                Err(_) => upstream.contiguous().reshape(input_shape).unwrap_or_else(|_| {
                    debug_assert!(
                        false,
                        "grad::vjp: Op::Reshape の逆伝播で reshape が失敗した（forward 側の契約違反）"
                    );
                    upstream.clone()
                }),
            };
            vec![(input, da)]
        }
        Op::Transpose { input, dim0, dim1 } => {
            // transpose は対合（同じ軸で 2 回適用すると恒等）のため、
            // 逆伝播も同じ `dim0`/`dim1` で `upstream` を transpose する
            // だけで閉じる（zero-copy。`tape::Op::Transpose` doc 参照）。
            let da = upstream.transpose(dim0, dim1).unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "grad::vjp: Op::Transpose の逆伝播で transpose が失敗した（forward 側の契約違反）"
                );
                upstream.clone()
            });
            vec![(input, da)]
        }
        Op::RmsNorm { input, weight, eps } => {
            // forward（`Var::rms_norm`）記録値 `out_value` からは `weight`
            // に 0 要素があると `x`（正規化前入力）を逆算できないため、
            // `input`（と `weight` があれば `weight`）を実体化し直して
            // 行内統計（`rstd`）を再計算する（`eval::row_rms_stats` と
            // 同じ縮約精度契約。`.claude/rules/coding-rust.md`）。
            let x_val = materialize_fallible(nodes, ops, input)?.clone();
            let w_val = match weight {
                Some(w) => Some(materialize_fallible(nodes, ops, w)?.clone()),
                None => None,
            };
            let x_shape = x_val.shape().to_vec();
            let (rows, hidden) = row_norm_layout(&x_shape).unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "grad::vjp: Op::RmsNorm の row_norm_layout が forward 側の契約に反して失敗した"
                );
                (0, 0)
            });
            // イシュー #1950: `BackendOps::rmsnorm_backward`（CUDA 等の
            // 融合 backward カーネル）を優先し、`Unsupported` のときのみ
            // 既存のホスト参照実装（`rmsnorm_vjp_rows`）へフォールバック
            // する（`Op::MseLoss` 分岐と同型のフォールバック規律。それ以外
            // のエラーは伝播し判定迂回経路を作らない。
            // `.claude/rules/security.md` A08）。
            let upstream_c = upstream.contiguous();
            let (dx, dw) = match ops.rmsnorm_backward(&x_val, w_val.as_ref(), &upstream_c, eps) {
                Ok((dx_t, dw_t)) => {
                    if dx_t.shape() != x_shape.as_slice() {
                        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: dx_t.shape().to_vec(),
                                rhs: x_shape.clone(),
                            },
                        )));
                    }
                    if let Some(dw_t) = &dw_t
                        && dw_t.shape() != [hidden]
                    {
                        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: dw_t.shape().to_vec(),
                                rhs: vec![hidden],
                            },
                        )));
                    }
                    (dense_vec(&dx_t), dw_t.map(|t| dense_vec(&t)))
                }
                Err(BackendError::Unsupported(_)) => {
                    let x_slice = dense_vec(&x_val);
                    let w_slice = w_val.as_ref().map(dense_vec);
                    let dy_slice = dense_vec(&upstream_c);
                    rmsnorm_vjp_rows(&x_slice, w_slice.as_deref(), eps, rows, hidden, &dy_slice)
                }
                Err(other) => return Err(AutodiffError::Backend(other)),
            };
            let mut contributions = vec![(input, build_tensor(dx, &x_shape))];
            if let (Some(w), Some(dw)) = (weight, dw) {
                contributions.push((w, build_tensor(dw, &[hidden])));
            }
            contributions
        }
        Op::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            // `Op::RmsNorm` と同じ理由で `input`／`weight` を実体化し直し
            // `mean`／`rstd` を再計算する（`eval::row_ln_stats`）。
            let x_val = materialize_fallible(nodes, ops, input)?.clone();
            let w_val = match weight {
                Some(w) => Some(materialize_fallible(nodes, ops, w)?.clone()),
                None => None,
            };
            let x_shape = x_val.shape().to_vec();
            let (rows, hidden) = row_norm_layout(&x_shape).unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "grad::vjp: Op::LayerNorm の row_norm_layout が forward 側の契約に反して失敗した"
                );
                (0, 0)
            });
            // イシュー #1950: `Op::RmsNorm` 分岐と同型の
            // `BackendOps::layer_norm_backward` 優先・`Unsupported` 限定
            // フォールバック。
            let upstream_c = upstream.contiguous();
            let (dx, dw, db) = match ops.layer_norm_backward(
                &x_val,
                w_val.as_ref(),
                bias.is_some(),
                &upstream_c,
                eps,
            ) {
                Ok((dx_t, dw_t, db_t)) => {
                    if dx_t.shape() != x_shape.as_slice() {
                        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: dx_t.shape().to_vec(),
                                rhs: x_shape.clone(),
                            },
                        )));
                    }
                    if let Some(dw_t) = &dw_t
                        && dw_t.shape() != [hidden]
                    {
                        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: dw_t.shape().to_vec(),
                                rhs: vec![hidden],
                            },
                        )));
                    }
                    if let Some(db_t) = &db_t
                        && db_t.shape() != [hidden]
                    {
                        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: db_t.shape().to_vec(),
                                rhs: vec![hidden],
                            },
                        )));
                    }
                    (
                        dense_vec(&dx_t),
                        dw_t.map(|t| dense_vec(&t)),
                        db_t.map(|t| dense_vec(&t)),
                    )
                }
                Err(BackendError::Unsupported(_)) => {
                    let x_slice = dense_vec(&x_val);
                    let w_slice = w_val.as_ref().map(dense_vec);
                    let dy_slice = dense_vec(&upstream_c);
                    layer_norm_vjp_rows(
                        &x_slice,
                        w_slice.as_deref(),
                        bias.is_some(),
                        eps,
                        rows,
                        hidden,
                        &dy_slice,
                    )?
                }
                Err(other) => return Err(AutodiffError::Backend(other)),
            };
            let mut contributions = vec![(input, build_tensor(dx, &x_shape))];
            if let (Some(w), Some(dw)) = (weight, dw) {
                contributions.push((w, build_tensor(dw, &[hidden])));
            }
            if let (Some(b), Some(db)) = (bias, db) {
                contributions.push((b, build_tensor(db, &[hidden])));
            }
            contributions
        }
        Op::BatchNorm {
            input,
            weight,
            bias,
            eps,
            fixed_stats,
        } => {
            // train モード（`fixed_stats.is_none()`）のみ `input`／
            // `weight` を実体化し直して統計を再計算する（`Op::LayerNorm`
            // と同じ理由）。eval モードは `fixed_stats` が定数の
            // `mean`／`var` を直接保持しているため再計算不要。
            let x_val = materialize_fallible(nodes, ops, input)?.clone();
            let w_val = match weight {
                Some(w) => Some(materialize_fallible(nodes, ops, w)?.clone()),
                None => None,
            };
            let x_shape = x_val.shape().to_vec();
            let (n, c, spatial) = batch_norm_layout(&x_shape).unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "grad::vjp: Op::BatchNorm の batch_norm_layout が forward 側の契約に反して失敗した"
                );
                (0, 0, 0)
            });
            let x_slice = dense_vec(&x_val);
            let w_slice = w_val.as_ref().map(dense_vec);
            let dy_slice = dense_vec(upstream);
            let fixed_dense = fixed_stats
                .as_ref()
                .map(|(m, v)| (dense_vec(m), dense_vec(v)));
            let fixed_ref = fixed_dense
                .as_ref()
                .map(|(m, v)| (m.as_slice(), v.as_slice()));
            let (dx, dw, db) = batch_norm_vjp_channels(
                &x_slice,
                w_slice.as_deref(),
                bias.is_some(),
                eps,
                n,
                c,
                spatial,
                &dy_slice,
                fixed_ref,
            );
            let mut contributions = vec![(input, build_tensor(dx, &x_shape))];
            if let (Some(w), Some(dw)) = (weight, dw) {
                contributions.push((w, build_tensor(dw, &[c])));
            }
            if let (Some(b), Some(db)) = (bias, db) {
                contributions.push((b, build_tensor(db, &[c])));
            }
            contributions
        }
        // RNN（tanh 版）セル 1 step（イシュー #1647・設計 `docs/autodiff-
        // rnn-cell-tape-design.md` 決定 1・5）。`out_value` は forward
        // 記録済みの `h_t`（= `tanh(pre)`）。`Op::Tanh` と同じ
        // `tanh_grad_factor` を再利用したのち、`gate_affine_vjp` の
        // 単方向版 `affine_vjp` を `x`/`w_ih` 側・`h_prev`/`w_hh` 側の
        // 2 回に分けて呼ぶ（RNN は列ブロック分割を持たないため
        // `col_start = 0`・`total_cols = H`）。
        Op::RnnCell {
            x,
            h_prev,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
        } => {
            let x_val = materialize_fallible(nodes, ops, x)?;
            let h_prev_val = materialize_fallible(nodes, ops, h_prev)?;
            let w_ih_val = materialize_fallible(nodes, ops, w_ih)?;
            let w_hh_val = materialize_fallible(nodes, ops, w_hh)?;
            let total_cols = w_ih_val.shape().get(1).copied().unwrap_or(0);
            let factor = tanh_grad_factor(out_value);
            let d_pre = eval::mul(upstream, &factor);
            let (dx, dw_ih, db_ih) = affine_vjp(ops, x_val, w_ih_val, &d_pre, 0, total_cols)?;
            let (dh_prev, dw_hh, db_hh) =
                affine_vjp(ops, h_prev_val, w_hh_val, &d_pre, 0, total_cols)?;
            let mut contributions = vec![(x, dx), (h_prev, dh_prev), (w_ih, dw_ih), (w_hh, dw_hh)];
            if let Some(b_ih_id) = b_ih {
                contributions.push((b_ih_id, db_ih));
            }
            if let Some(b_hh_id) = b_hh {
                contributions.push((b_hh_id, db_hh));
            }
            contributions
        }
        // LSTM セルの `c_t` ノード（決定 1b）。`upstream` は
        // `backward_impl` の fan-in 蓄積により、`Op::LstmHidden` からの
        // `dc_from_h` 寄与と（多 step の場合）次 step の `Op::LstmCell`
        // からの `dc_prev` 寄与が既に合算された `dc` である。
        Op::LstmCell {
            x,
            h_prev,
            c_prev,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            gates_ifg,
        } => {
            let x_val = materialize_fallible(nodes, ops, x)?;
            let h_prev_val = materialize_fallible(nodes, ops, h_prev)?;
            let c_prev_val = materialize_fallible(nodes, ops, c_prev)?;
            let w_ih_val = materialize_fallible(nodes, ops, w_ih)?;
            let w_hh_val = materialize_fallible(nodes, ops, w_hh)?;
            let total_cols = w_ih_val.shape().get(1).copied().unwrap_or(0);
            let (d_pre_ifg, dc_prev) =
                match ops.lstm_cell_backward(&gates_ifg, c_prev_val, upstream) {
                    Ok(v) => v,
                    Err(BackendError::Unsupported(_)) => {
                        eval::lstm_cell_backward(&gates_ifg, c_prev_val, upstream)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                };
            let (dx, dw_ih, db_ih) = affine_vjp(ops, x_val, w_ih_val, &d_pre_ifg, 0, total_cols)?;
            let (dh_prev, dw_hh, db_hh) =
                affine_vjp(ops, h_prev_val, w_hh_val, &d_pre_ifg, 0, total_cols)?;
            let mut contributions = vec![
                (x, dx),
                (h_prev, dh_prev),
                (c_prev, dc_prev),
                (w_ih, dw_ih),
                (w_hh, dw_hh),
            ];
            if let Some(b_ih_id) = b_ih {
                contributions.push((b_ih_id, db_ih));
            }
            if let Some(b_hh_id) = b_hh {
                contributions.push((b_hh_id, db_hh));
            }
            contributions
        }
        // LSTM セルの `h_t` ノード（決定 1b・決定 1b 追記）。`cell` が
        // 指す先が必ず `Op::LstmCell` である push 順序契約（`tape::
        // Op::LstmCell` doc）を利用し、`nodes[cell.0].op` から
        // `x`/`h_prev`/`w_ih`/`w_hh`/`b_ih`/`b_hh` の `NodeId` を読み出す
        // （決定 1b 追記。`cell` 以外を指すことは想定しないため `_` 分岐
        // では型付きエラーで fail-closed に拒否し、パニックしない）。
        Op::LstmHidden { cell, gate_o } => {
            let c_val = materialize_fallible(nodes, ops, cell)?;
            let (d_pre_o, dc) = match ops.lstm_hidden_backward(c_val, &gate_o, upstream) {
                Ok(v) => v,
                Err(BackendError::Unsupported(_)) => {
                    eval::lstm_hidden_backward(c_val, &gate_o, upstream)
                }
                Err(other) => return Err(AutodiffError::Backend(other)),
            };
            let cell_node = nodes.get(cell.0).ok_or_else(|| {
                AutodiffError::InvalidArgument(
                    "grad::vjp: Op::LstmHidden.cell node_id is out of range for this tape \
                     (contract violation)"
                        .to_string(),
                )
            })?;
            let (x, h_prev, w_ih, w_hh, b_ih, b_hh) = match &cell_node.op {
                Op::LstmCell {
                    x,
                    h_prev,
                    w_ih,
                    w_hh,
                    b_ih,
                    b_hh,
                    ..
                } => (*x, *h_prev, *w_ih, *w_hh, *b_ih, *b_hh),
                _ => {
                    return Err(AutodiffError::InvalidArgument(
                        "grad::vjp: Op::LstmHidden.cell does not point to an Op::LstmCell node \
                         (contract violation: push order invariant broken)"
                            .to_string(),
                    ));
                }
            };
            let x_val = materialize_fallible(nodes, ops, x)?;
            let h_prev_val = materialize_fallible(nodes, ops, h_prev)?;
            let w_ih_val = materialize_fallible(nodes, ops, w_ih)?;
            let w_hh_val = materialize_fallible(nodes, ops, w_hh)?;
            let total_cols = w_ih_val.shape().get(1).copied().unwrap_or(0);
            let hidden = d_pre_o.shape().get(1).copied().unwrap_or(0);
            let col_start = total_cols.saturating_sub(hidden);
            let (dx, dw_ih, db_ih) =
                affine_vjp(ops, x_val, w_ih_val, &d_pre_o, col_start, total_cols)?;
            let (dh_prev, dw_hh, db_hh) =
                affine_vjp(ops, h_prev_val, w_hh_val, &d_pre_o, col_start, total_cols)?;
            let mut contributions = vec![
                (cell, dc),
                (x, dx),
                (h_prev, dh_prev),
                (w_ih, dw_ih),
                (w_hh, dw_hh),
            ];
            if let Some(b_ih_id) = b_ih {
                contributions.push((b_ih_id, db_ih));
            }
            if let Some(b_hh_id) = b_hh {
                contributions.push((b_hh_id, db_hh));
            }
            contributions
        }
        // GRU セル 1 step（決定 1c・5。`reset_after=True` 規約）。`pre_i`
        // 側（`x`/`w_ih`）と `pre_h` 側（`h_prev`/`w_hh`）は独立した
        // GEMM のため、`d_pre_i`/`d_pre_h` をそれぞれ `affine_vjp` へ
        // 個別に渡す（RNN／LSTM の「1 個の d_pre を共有」とは異なる）。
        // `h_prev` への寄与は `dh_prev_direct`（`z` 経由の直接項）と
        // `d_pre_h` の affine 逆伝播の 2 系統あり、`backward.rs::
        // accumulate` が同一 `NodeId` への複数寄与を合算する契約
        // （本 `Vec` 内に 2 エントリを push するだけでよい）。
        Op::GruCell {
            x,
            h_prev,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            gates_rzn,
            q,
        } => {
            let x_val = materialize_fallible(nodes, ops, x)?;
            let h_prev_val = materialize_fallible(nodes, ops, h_prev)?;
            let w_ih_val = materialize_fallible(nodes, ops, w_ih)?;
            let w_hh_val = materialize_fallible(nodes, ops, w_hh)?;
            let total_cols = w_ih_val.shape().get(1).copied().unwrap_or(0);
            let (d_pre_i, d_pre_h, dh_prev_direct) =
                match ops.gru_backward(&gates_rzn, &q, h_prev_val, upstream) {
                    Ok(v) => v,
                    Err(BackendError::Unsupported(_)) => {
                        eval::gru_backward(&gates_rzn, &q, h_prev_val, upstream)
                    }
                    Err(other) => return Err(AutodiffError::Backend(other)),
                };
            let (dx, dw_ih, db_ih) = affine_vjp(ops, x_val, w_ih_val, &d_pre_i, 0, total_cols)?;
            let (dh_prev_affine, dw_hh, db_hh) =
                affine_vjp(ops, h_prev_val, w_hh_val, &d_pre_h, 0, total_cols)?;
            let mut contributions = vec![
                (x, dx),
                (w_ih, dw_ih),
                (w_hh, dw_hh),
                (h_prev, dh_prev_direct),
                (h_prev, dh_prev_affine),
            ];
            if let Some(b_ih_id) = b_ih {
                contributions.push((b_ih_id, db_ih));
            }
            if let Some(b_hh_id) = b_hh {
                contributions.push((b_hh_id, db_hh));
            }
            contributions
        }
        // 線形代数（イシュー #1621・`docs/autodiff-linalg-design.md`
        // §3.4）。三角解法・特異値スケーリングを要する VJP 本体は
        // `eval::linalg`（`f64` 内部計算。数式の実体を二重管理しない）
        // に集約し、ここでは各 Op の入出力（forward 記録値・upstream・
        // 兄弟ノードの forward 値）を渡すだけに徹する。
        Op::Inv { input } => {
            // `out_value`（forward が返す `f32` 記録値の `A^{-1}`）は
            // 再利用せず、`input` から改めて `f64` で計算する
            // （`eval::linalg::inv_vjp` doc 参照）。
            let a_val = materialize_fallible(nodes, ops, input)?;
            let da = eval::linalg::inv_vjp(a_val, upstream)?;
            vec![(input, da)]
        }
        Op::Solve { a, b } => {
            // `out_value`（forward の解 `X` の `f32` 記録値）は再利用
            // せず、`a`／`b` から改めて `f64` で計算する
            // （`eval::linalg::solve_vjp` doc 参照）。
            let a_val = materialize_fallible(nodes, ops, a)?;
            let b_val = materialize_fallible(nodes, ops, b)?;
            let (da, db) = eval::linalg::solve_vjp(a_val, b_val, upstream)?;
            vec![(a, da), (b, db)]
        }
        Op::Det { input } => {
            let a_val = materialize_fallible(nodes, ops, input)?;
            let g_scalar = dense_vec(upstream).first().copied().unwrap_or(0.0);
            let da = eval::linalg::det_vjp(a_val, g_scalar)?;
            vec![(input, da)]
        }
        Op::Cholesky { input } => {
            let da = eval::linalg::cholesky_vjp(out_value, upstream)?;
            vec![(input, da)]
        }
        // reduced QR の多出力ノード（イシュー #1621・`tape::Op::QrQ`
        // doc「多出力の扱い」）。`QrQ` は `dQ = upstream`・`dR = 0`、
        // `QrR` はその逆として部分寄与を計算し、`Tape::backward` が
        // `input` ノードへ合算する。
        Op::QrQ { input, r } => {
            let dr_zero = build_tensor(vec![0.0; r.numel()], r.shape());
            let da = eval::linalg::qr_vjp(out_value, &r, upstream, &dr_zero)?;
            vec![(input, da)]
        }
        Op::QrR { input, q } => {
            let dq_zero = build_tensor(vec![0.0; q.numel()], q.shape());
            let da = eval::linalg::qr_vjp(&q, out_value, &dq_zero, upstream)?;
            vec![(input, da)]
        }
        // reduced SVD の多出力ノード（`tape::Op::SvdU` doc）。3 ノード
        // それぞれが自身のコタンジェントのみ非ゼロとして部分寄与を返す。
        Op::SvdU { input, s, vh } => {
            let da = eval::linalg::svd_vjp(out_value, &s, &vh, Some(upstream), None, None)?;
            vec![(input, da)]
        }
        Op::SvdS { input, u, vh } => {
            let da = eval::linalg::svd_vjp(&u, out_value, &vh, None, Some(upstream), None)?;
            vec![(input, da)]
        }
        Op::SvdVh { input, u, s } => {
            let da = eval::linalg::svd_vjp(&u, &s, out_value, None, None, Some(upstream))?;
            vec![(input, da)]
        }
        Op::MatrixNorm { input, ord } => {
            let a_val = materialize_fallible(nodes, ops, input)?;
            let g_scalar = dense_vec(upstream).first().copied().unwrap_or(0.0);
            let da = eval::linalg::matrix_norm_vjp(a_val, ord, g_scalar)?;
            vec![(input, da)]
        }
        // 対称固有値分解の多出力ノード（イシュー #2150・`tape::Op::
        // EighValues` doc「多出力の扱い」）。`QrQ`／`QrR` と同じく
        // 各出力ノードが自身のコタンジェントのみ非ゼロとして部分寄与を
        // 返す。`out_value`（自ノードの forward 値）と兄弟の forward
        // 値（payload）を `eval::linalg::eigh_vjp` へそのまま渡す。
        Op::EighValues { input, vectors } => {
            let da = eval::linalg::eigh_vjp(out_value, &vectors, Some(upstream), None)?;
            vec![(input, da)]
        }
        Op::EighVectors { input, values } => {
            let da = eval::linalg::eigh_vjp(&values, out_value, None, Some(upstream))?;
            vec![(input, da)]
        }
        // 符号付き log 行列式の符号出力ノード（イシュー #2150）。区分
        // 定数（ほとんど至る所微分ゼロ）のため明示ゼロ勾配を返す
        // （`Op::OneHot` と同型の「寄与なしではなくゼロ勾配」設計）。
        Op::SlogdetSign { input } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        Op::SlogdetLogAbsDet { input } => {
            let a_val = materialize_fallible(nodes, ops, input)?;
            let g_scalar = dense_vec(upstream).first().copied().unwrap_or(0.0);
            let da = eval::linalg::slogdet_logabsdet_vjp(a_val, g_scalar)?;
            vec![(input, da)]
        }
        Op::Pinv { input, rcond } => {
            let a_val = materialize_fallible(nodes, ops, input)?;
            let da = eval::linalg::pinv_vjp(a_val, Some(rcond), upstream)?;
            vec![(input, da)]
        }
        Op::Lstsq { a, b, rcond } => {
            let a_val = materialize_fallible(nodes, ops, a)?;
            let b_val = materialize_fallible(nodes, ops, b)?;
            let (da, db) = eval::linalg::lstsq_vjp(a_val, b_val, Some(rcond), upstream)?;
            vec![(a, da), (b, db)]
        }
        // 行列のランク（**非微分演算**。`Op::OneHot`／`SlogdetSign` と
        // 同型の明示ゼロ勾配。イシュー #2150）。
        Op::MatrixRank { input, rcond } => {
            // `rcond` は非微分演算の forward 再現にのみ使う payload
            // （VJP 自体は使わないが、フィールドを明示的に読むことで
            // dead_code lint を素通りさせない——将来 checkpoint 再計算
            // 等が forward を再現する際にこの payload が必要になる）。
            debug_assert!(
                rcond.is_finite() && rcond >= 0.0,
                "grad::vjp: Op::MatrixRank の rcond が不正（forward 側の契約違反）"
            );
            let input_shape = nodes[input.0].shape.clone();
            let d_input = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        // 実数 FFT（イシュー #2631）。線形演算のため入力値は不要で、入力
        // ノードの shape（`L`）と `upstream` だけから共有カーネルの VJP を
        // 呼ぶ（`fandhe_ai_tensor_core::fft::rfft_vjp_host`。`n` 倍は掛けない）。
        Op::Rfft {
            input,
            n,
            dim,
            norm,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::rfft_layout(&input_shape, Some(n), Some(dim)).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Rfft")?;
            let data = fft::rfft_vjp_host(&upstream.host_slice(), &layout, norm)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 実数逆 FFT（イシュー #2631）。生の r2c（正規化なし）に `t(norm)` と
        // 倍加係数 `c_k` を掛ける（`fft::irfft_vjp_host`）。
        Op::Irfft {
            input,
            n,
            dim,
            norm,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::irfft_layout(&input_shape, Some(n), Some(dim)).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Irfft")?;
            let data = fft::irfft_vjp_host(&upstream.host_slice(), &layout, norm)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 複素 FFT（イシュー #2632）。随伴は共役転置（`fft::fft_vjp_host`。
        // `n` 倍・二重スケールなし。ゼロ詰めの VJP は切り詰め）。
        Op::Fft {
            input,
            n,
            dim,
            norm,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::fft_layout(&input_shape, Some(n), Some(dim)).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Fft")?;
            let data = fft::fft_vjp_host(&upstream.host_slice(), &layout, norm)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 複素逆 FFT（イシュー #2632）。`fft::ifft_vjp_host`。
        Op::Ifft {
            input,
            n,
            dim,
            norm,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::fft_layout(&input_shape, Some(n), Some(dim)).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Ifft")?;
            let data = fft::ifft_vjp_host(&upstream.host_slice(), &layout, norm)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 短時間フーリエ変換（イシュー #2633）。線形演算のため入力値は不要で、
        // 入力ノードの shape と `params` からレイアウトを再構築して共有カーネルの
        // VJP を呼ぶ（`fft::stft_vjp_host`。窓は非追跡のため窓の勾配は無い）。
        Op::Stft {
            input,
            window,
            params,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout = fft::stft_layout(&input_shape, &params).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Stft")?;
            let data = fft::stft_vjp_host(&upstream.host_slice(), &window.host_slice(), &layout)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 逆短時間フーリエ変換（イシュー #2633）。`fft::istft_vjp_host`
        // （包絡除算 → 窓掛け → c2r の VJP。forward が読まなかった bin の勾配は 0）。
        Op::Istft {
            input,
            window,
            params,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout = fft::istft_layout(&input_shape, &params).map_err(AutodiffError::from)?;
            check_fft_upstream_shape(upstream, layout.out_shape(), "Istft")?;
            let data = fft::istft_vjp_host(&upstream.host_slice(), &window.host_slice(), &layout)
                .map_err(AutodiffError::from)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // `Op::Stft` の随伴（イシュー #3804・決定記録 §42.2）。`Sᵀ` の随伴は `S` なので、
        // 上流（信号 shape）に `stft_host` を適用する。入力ノードはスペクトル shape で、
        // 出力〈信号〉shape から layout を再構築して整合を確かめる。
        Op::StftAdjoint {
            input,
            window,
            params,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::stft_layout(upstream.shape(), &params).map_err(AutodiffError::from)?;
            if layout.out_shape() != input_shape.as_slice() {
                return Err(AutodiffError::Backward(format!(
                    "grad::vjp: Op::StftAdjoint の入力 shape {input_shape:?} が layout の {:?} と一致しない",
                    layout.out_shape()
                )));
            }
            let data = fft::stft_host(&upstream.host_slice(), &window.host_slice(), &layout)
                .map_err(AutodiffError::from)?;
            let dg = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, dg)]
        }
        // `Op::Istft` の随伴（イシュー #3804・決定記録 §42.2）。上流（スペクトル shape）に
        // `istft_host` を適用する。NOLA は forward 側で検査済みだが、再生経路の多層防御として
        // `istft_host` 自身の検査に委ねる。
        Op::IstftAdjoint {
            input,
            window,
            params,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let layout =
                fft::istft_layout(upstream.shape(), &params).map_err(AutodiffError::from)?;
            if layout.out_shape() != input_shape.as_slice() {
                return Err(AutodiffError::Backward(format!(
                    "grad::vjp: Op::IstftAdjoint の入力 shape {input_shape:?} が layout の {:?} と一致しない",
                    layout.out_shape()
                )));
            }
            fft::istft_check_nola(&window.host_slice(), &layout).map_err(AutodiffError::from)?;
            let data = fft::istft_host(&upstream.host_slice(), &window.host_slice(), &layout)
                .map_err(AutodiffError::from)?;
            let dg = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, dg)]
        }
        // `Var::permute` が記録する view ノード（イシュー #1597）。
        // 逆写像は逆置換（`inverse_permutation`）で `upstream` を
        // permute するだけで閉じる（zero-copy。`tape::Op::Permute`
        // doc 参照）。
        Op::Permute { input, perm } => {
            let inv = inverse_permutation(&perm);
            let da = upstream.permute(&inv).unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "grad::vjp: Op::Permute の逆伝播で permute が失敗した（forward 側の契約違反）"
                );
                upstream.clone()
            });
            vec![(input, da)]
        }
        // `Var::broadcast_to`（`Var::expand` はこれへ委譲）が記録する
        // view ノード（イシュー #1597）。`upstream` は out_shape
        // （ブロードキャスト後）を持つため、`Op::Add`/`Op::Mul` の
        // 暗黙ブロードキャストと**同じ数値契約**で入力 shape へ縮約
        // する（`tape::Op::BroadcastTo` doc 参照）。`reduce_bias_grad`
        // は `[1, n]` 行方向縮約等の特定パターンに限り f64 アキュムレ
        // ータ経路（`eval::reduce_bias_grad_rows`）へ委譲し、それ以外
        // は `reduce_to_shape`（f32 逐次和）へフォールバックする関数
        // であり、`Op::Add` の暗黙 broadcast 縮約と同一の関数を呼ぶことで
        // 明示 broadcast・暗黙 broadcast 間の数値方式の食い違いを防ぐ。
        Op::BroadcastTo { input } => {
            let input_shape = &nodes[input.0].shape;
            let da = reduce_bias_grad(upstream, input_shape);
            vec![(input, da)]
        }
        // `Var::cat` が記録するノード（イシュー #1598）。VJP は各入力
        // へ `upstream.narrow(dim, off_i, len_i)`（zero-copy view）を
        // 分配する（「Concat の VJP は Split（Narrow）」）。同一
        // `NodeId` の重複（`cat(&[x, x])`）は呼び出し元（`backward.rs::
        // accumulate`）が合算するため、ここでは単純に列挙する。
        Op::Concat { inputs, dim } => {
            let mut off = 0usize;
            let mut contributions = Vec::with_capacity(inputs.len());
            for input in inputs {
                let len = nodes[input.0].shape[dim];
                let da = upstream.narrow(dim, off, len).unwrap_or_else(|_| {
                    debug_assert!(
                        false,
                        "grad::vjp: Op::Concat の逆伝播で narrow が失敗した（forward 側の契約違反）"
                    );
                    upstream.clone()
                });
                contributions.push((input, da));
                off += len;
            }
            contributions
        }
        // `Var::narrow`（`split`／`split_with_sizes`／`chunk` の実体）が
        // 記録するノード（イシュー #1598）。「Split の VJP は Concat」
        // の原則どおり、選択されなかった前後の区間を zero-pad した
        // テンソルと `upstream` を `dim` で連結し入力 shape へ戻す
        // （`concat_with_fallback` を `Var::cat` の forward と共用。
        // 空区間はスキップして 1 要素連結〈恒等コピー〉に落とす）。
        Op::Narrow {
            input,
            dim,
            start,
            len,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let before_len = start;
            let after_len = input_shape[dim] - start - len;
            let mut before_shape = input_shape.clone();
            before_shape[dim] = before_len;
            let mut after_shape = input_shape.clone();
            after_shape[dim] = after_len;
            let before =
                eval::build_tensor(vec![0f32; before_shape.iter().product()], &before_shape);
            let after = eval::build_tensor(vec![0f32; after_shape.iter().product()], &after_shape);
            let mut pieces: Vec<&Tensor<f32>> = Vec::with_capacity(3);
            if before_len > 0 {
                pieces.push(&before);
            }
            pieces.push(upstream);
            if after_len > 0 {
                pieces.push(&after);
            }
            let da = concat_with_fallback(ops, &pieces, dim, &input_shape)?;
            vec![(input, da)]
        }
        // `Var::where_cond` が記録するノード（イシュー #1637）。
        // `cond` は forward 時点で実体化済みの f32 マスク
        // （`out_shape` ちょうど）を Op が保持する。本体は
        // [`where_vjp`]（単体テストから直接呼べるよう分離。
        // `matmul_vjp` と同じ切り出し方針）。
        Op::Where { cond, a, b } => {
            let a_shape = nodes[a.0].shape.clone();
            let b_shape = nodes[b.0].shape.clone();
            let (da, db) = where_vjp(&cond, upstream, &a_shape, &b_shape);
            vec![(a, da), (b, db)]
        }
        // `Var::masked_fill` が記録するノード（イシュー #1637）。
        // 本体は [`masked_fill_vjp`]。
        Op::MaskedFill { input, mask, .. } => {
            let d_input = masked_fill_vjp(&mask, upstream);
            vec![(input, d_input)]
        }
        // `Var::dropout` が記録するノード（イシュー #1603）。
        // `d_input = upstream ⊙ mask`（`mask` は `input` と同 shape の
        // ため broadcast 縮約は不要。`Op::Mul` の VJP と同じ
        // [`vjp_elementwise_mul`] を再利用する——forward `y = x ⊙ mask`
        // に対する `∂y/∂x = mask` そのもの）。
        Op::Dropout { input, mask } => {
            let d_input = vjp_elementwise_mul(ops, upstream, &mask)?;
            vec![(input, d_input)]
        }
        // `Var::pad`（イシュー #1756）。「pad の forward ⟷ narrow の
        // VJP・pad の VJP ⟷ narrow の forward」という双対性
        // （`Op::Concat`⟷`Op::Narrow` の双対性と同型）に基づき、`Op::
        // Narrow` の forward と全く同じ `narrow` 呼び出しを各軸へ
        // 連鎖適用してパディング領域を落とす（zero-copy view チェーン。
        // VJP は `value` を使わない。`Op::Pad` の
        // `value` は子テープの forward 再生〈#3084〉専用）。`narrow` の失敗は forward 側で
        // 検査済みの shape 契約違反を意味するため `Op::Narrow` の VJP
        // と同じ `?` 経由の `AutodiffError` 化で扱う。
        Op::Pad { input, pads, .. } => {
            let input_shape = nodes[input.0].shape.clone();
            let mut d_input = upstream.clone();
            for (axis, &(before, _after)) in pads.iter().enumerate() {
                let len = input_shape[axis];
                d_input = d_input
                    .narrow(axis, before, len)
                    .map_err(AutodiffError::Shape)?;
            }
            vec![(input, d_input)]
        }
        // `Var::gather`（`Var::index_select` も同一 Op へ委譲。イシュー
        // #1776）。「Gather の VJP は scatter_add」の原則
        // （`Op::Concat`⟷`Op::Narrow` の双対性と同型）: 入力 shape の
        // ゼロテンソルへ `upstream` を `index` の位置へ加算する。
        Op::Gather { input, dim, index } => {
            let input_shape = nodes[input.0].shape.clone();
            let zeros = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            let d_input = scatter_with_fallback(
                ops,
                &zeros,
                dim,
                &index,
                upstream,
                ScatterReduce::Add,
                &input_shape,
            )?;
            vec![(input, d_input)]
        }
        // `Var::embedding`（`nn::Embedding`。イシュー #1604）。VJP は「`weight` 形のゼロへ scatter_add し、
        // `padding_idx` 行を 0 にする」。バックエンドの専用経路を優先し、`Unsupported` のときだけ汎用経路へ
        // 落とす（`embedding_backward_with_fallback`）。
        Op::Embedding {
            weight,
            index,
            padding_idx,
        } => {
            let weight_shape = nodes[weight.0].shape.clone();
            let d_weight = embedding_backward_with_fallback(
                ops,
                &index,
                upstream,
                &weight_shape,
                padding_idx,
            )?;
            vec![(weight, d_weight)]
        }
        // `Var::scatter`／`Var::scatter_add`。
        // `d_src` は `upstream`（shape=`input_shape`）を `index`（shape=`src_shape`）で
        // gather して求める。`scatter_out_shape` は `dim` 以外の軸で
        // `index_shape[axis] <= input_shape[axis]`（縮小）を許容するが、
        // `gather_out_shape` は `dim` 以外の軸の完全一致を要求するため、縮小されている
        // 軸がある場合は `upstream` を該当軸の先頭 `src_shape[axis]` 要素へ narrow して
        // から gather する（scatter の非 `dim` 軸は index の座標系がそのまま input の
        // 座標系となる〈オフセットなし〉ため、先頭からの narrow で forward の書き込み
        // 対象範囲と一致する）。
        //
        // `d_input` は `reduce` で分岐: `Add` は恒等（線形性）、`Overwrite` は書き込まれた
        // 位置のみ upstream を 0 で上書きする（`grad_self.scatter_(dim, index, 0)` と同じ式）。
        //
        // `Overwrite` の `d_src` は、forward の決定的集約契約（`ScatterReduce::Overwrite`
        // doc: 同一出力位置への複数回書き込みは行優先走査順で「最後に処理された値」だけが
        // 出力に残る）に従い、上書きされて消えた重複書き込みへは 0 を返す
        // （`scatter_overwrite_last_writer_mask`）。さもないと `input=[0]／index=[0,0]／
        // src=[2,3]` で出力が `src[1]=3` のみを反映するのに両方の `src` 要素へ勾配が流れ、
        // 数値微分と不整合になる。`Add` は線形なので各 `src` 要素がそのまま upstream を
        // 受け取る（マスク不要）。
        Op::Scatter {
            input,
            dim,
            index,
            src,
            reduce,
        } => {
            let src_shape = nodes[src.0].shape.clone();
            let input_shape = nodes[input.0].shape.clone();

            let mut d_src_upstream = upstream.clone();
            for (axis, &in_s) in input_shape.iter().enumerate() {
                if axis == dim {
                    continue;
                }
                let idx_s = src_shape[axis];
                if idx_s < in_s {
                    d_src_upstream = d_src_upstream
                        .narrow(axis, 0, idx_s)
                        .map_err(AutodiffError::Shape)?;
                }
            }
            let raw_d_src = gather_with_fallback(ops, &d_src_upstream, dim, &index, &src_shape)?;

            let (d_input, d_src) = match reduce {
                ScatterReduce::Add => (upstream.clone(), raw_d_src),
                ScatterReduce::Overwrite => {
                    let zeros_src = Tensor::zeros(&src_shape).map_err(AutodiffError::Shape)?;
                    let d_input = scatter_with_fallback(
                        ops,
                        upstream,
                        dim,
                        &index,
                        &zeros_src,
                        ScatterReduce::Overwrite,
                        &input_shape,
                    )?;
                    let mask = scatter_overwrite_last_writer_mask(&index, dim, &input_shape);
                    let d_src = elementwise_mul_mask(&raw_d_src, &mask, |m| m != 0.0);
                    (d_input, d_src)
                }
                // `ScatterReduce` は `#[non_exhaustive]`（`tensor-core`
                // 側で将来 variant を追加しうる。`Activation` と同じ
                // 非破壊拡張方針）。未知 variant は fail-closed に
                // エラーを返す（`backend-cpu::ops::linear_forward_
                // device` の `Activation` 未知 variant 分岐と同型）。
                _ => {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Op::Scatter の VJP: 未知の ScatterReduce variant {reduce:?}"
                    )));
                }
            };
            vec![(input, d_input), (src, d_src)]
        }
        // `scatter_reduce`（イシュー #2641）。`Op::Logcumsumexp` と同型に入力・`src` を
        // 実体化し、共有カーネルの VJP（mode ごとの規則は
        // `tensor_core::indexed_update` doc）で `d_input`／`d_src` を求める。
        Op::IndexedScatterReduce {
            input,
            dim,
            index,
            src,
            mode,
            include_self,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let src_shape = nodes[src.0].shape.clone();
            check_fft_upstream_shape(upstream, &input_shape, "IndexedScatterReduce")?;
            let layout = fandhe_ai_tensor_core::indexed_update::scatter_reduce_layout(
                &input_shape,
                index.shape(),
                &src_shape,
                dim,
            )
            .map_err(AutodiffError::Shape)?;
            let x_val = materialize_fallible(nodes, ops, input)?;
            let s_val = materialize_fallible(nodes, ops, src)?;
            let (d_in, d_src) = fandhe_ai_tensor_core::indexed_update::scatter_reduce_vjp_host(
                &x_val.contiguous().host_slice(),
                &index.contiguous().host_slice(),
                &s_val.contiguous().host_slice(),
                &upstream.contiguous().host_slice(),
                &layout,
                mode,
                include_self,
            )
            .map_err(AutodiffError::Shape)?;
            let d_input = Tensor::new(d_in, &input_shape).map_err(AutodiffError::Shape)?;
            let d_src = Tensor::new(d_src, &src_shape).map_err(AutodiffError::Shape)?;
            vec![(input, d_input), (src, d_src)]
        }
        // `Var::sort`／`Var::topk`（`Var::argsort` はノードを記録しない
        // ため到達しない。イシュー #1733）。forward が
        // `values = gather(input, dim, index)` と数学的に同一
        // （並べ替え・選択は算術演算を含まない要素の並べ替えのみ）で
        // あるため、VJP は `Op::Gather` と同じ「scatter_add で零テンソル
        // へ upstream を index の位置へ加算する」式を使う。同一出力
        // 位置（`index` 内）に重複する添字は存在しない（sort／topk は
        // 各出力位置ごとに `input` の異なる要素を選ぶ全単射・部分
        // 単射のため）ので `ScatterReduce::Add` と `Overwrite` は同値
        // だが、`Op::Gather` VJP と実装を揃え `Add`（`f64` 経路も
        // `0.0 + x` で bit 一致）を使う。
        // 累積最大／最小値（イシュー #2636）。各出力要素は `index` が指す単一の
        // 入力要素の複製のため、VJP は upstream を `index` の位置へ scatter-add
        // する。**`Op::Sort`／`Op::Topk` と異なり `index` は重複する**（累積最大の
        // 索引は単調非減少で、例 `[3,1,2]` → `[0,0,0]`）ため、`Add`（出力位置
        // ごと `f64` アキュムレータ・1 回 downcast。f64 長軸縮約契約）は必須で
        // `Overwrite` とは同値でない。そのため上記 Sort／Topk の腕に相乗りしない。
        Op::Cummax { input, dim, index } | Op::Cummin { input, dim, index } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, &input_shape, "Cummax/Cummin")?;
            let zeros = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            let d_input = scatter_with_fallback(
                ops,
                &zeros,
                dim,
                &index,
                upstream,
                ScatterReduce::Add,
                &input_shape,
            )?;
            vec![(input, d_input)]
        }
        // 累積 logsumexp（イシュー #2636）。`Op::Cumprod` と同型に入力 `x` を
        // 実体化し、共有カーネルの O(n) 逆向き再帰 VJP を呼ぶ（f32 へ丸めた
        // forward 記録値は使わず lane 内で `f64` prefix を再計算する）。
        Op::Logcumsumexp { input, dim } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, &input_shape, "Logcumsumexp")?;
            let layout = fandhe_ai_tensor_core::cumulative::cumulative_layout(&input_shape, dim)
                .map_err(AutodiffError::Shape)?;
            let x_val = materialize_fallible(nodes, ops, input)?;
            let data = fandhe_ai_tensor_core::cumulative::logcumsumexp_vjp_host(
                &x_val.contiguous().host_slice(),
                &upstream.contiguous().host_slice(),
                &layout,
            )
            .map_err(AutodiffError::Shape)?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // 非定数モード pad（イシュー #2642）。入力 shape・`pads`・`mode` から
        // レイアウトを再構築し（pad 上限を再検査）、共有カーネルの scatter-add VJP
        // （入力要素ごとの `f64` アキュムレータ・出力の行優先順・1 回 downcast）を呼ぶ。
        // 入力値は不要のため実体化しない。
        Op::PadMode { input, pads, mode } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, out_value.shape(), "PadMode")?;
            let layout =
                fandhe_ai_tensor_core::pad_modes::pad_modes_layout(&input_shape, &pads, mode)?;
            let data = fandhe_ai_tensor_core::pad_modes::pad_modes_vjp_host(
                &upstream.contiguous().host_slice(),
                &layout,
            )?;
            let da = Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, da)]
        }
        // `kthvalue`／`median`（軸指定）の選択（イシュー #2637）。各出力は `index` が
        // 指す単一の入力要素の複製で、lane ごとに出力 1 個のため `index` は重複しない。
        // それでも `Op::Cummax` と同じく `Add`（出力位置ごと `f64` アキュムレータ・1 回
        // downcast）で scatter する。`index`・upstream は縮約後 shape のため、`dim` 位置に
        // サイズ 1 を挿入した keepdim 形へ作り直してから渡す。
        Op::OrderSelect { input, dim, index } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, out_value.shape(), "OrderSelect")?;
            let mut keep_shape = input_shape.clone();
            if let Some(d) = keep_shape.get_mut(dim) {
                *d = 1;
            }
            let index_keep = Tensor::new(index.contiguous().host_slice().to_vec(), &keep_shape)
                .map_err(AutodiffError::Shape)?;
            let upstream_keep =
                Tensor::new(upstream.contiguous().host_slice().to_vec(), &keep_shape)
                    .map_err(AutodiffError::Shape)?;
            let zeros = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            let d_input = scatter_with_fallback(
                ops,
                &zeros,
                dim,
                &index_keep,
                &upstream_keep,
                ScatterReduce::Add,
                &input_shape,
            )?;
            vec![(input, d_input)]
        }
        // 全要素 `median`（イシュー #2637）。入力を実体化して中央値と等しい要素へ均等
        // 分配する（軸指定版と規則が異なる。`stat_reduce::median_all_vjp_host`）。
        Op::MedianAll { input } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, out_value.shape(), "MedianAll")?;
            let layout = fandhe_ai_tensor_core::stat_reduce::stat_layout(&input_shape, None)?;
            let x_val = materialize_fallible(nodes, ops, input)?;
            let data = fandhe_ai_tensor_core::stat_reduce::median_all_vjp_host(
                &x_val.contiguous().host_slice(),
                &upstream.contiguous().host_slice(),
                &layout,
            )?;
            vec![(
                input,
                Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?,
            )]
        }
        // `quantile`（イシュー #2637）。入力を実体化し lane の再ソートで下側・上側と
        // 重みを導出する（`stat_reduce::quantile_vjp_host`）。
        Op::Quantile {
            input,
            q,
            dim,
            interpolation,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, out_value.shape(), "Quantile")?;
            let layout = fandhe_ai_tensor_core::stat_reduce::stat_layout(&input_shape, dim)?;
            let x_val = materialize_fallible(nodes, ops, input)?;
            let data = fandhe_ai_tensor_core::stat_reduce::quantile_vjp_host(
                &x_val.contiguous().host_slice(),
                &upstream.contiguous().host_slice(),
                &layout,
                q,
                interpolation,
            )?;
            vec![(
                input,
                Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?,
            )]
        }
        // `nansum`／`nanmean`（イシュー #2637）。非 NaN 位置へ upstream（`nanmean` は
        // `g / 個数`）、NaN 位置へ `0 × 値`（乗算。PyTorch 2.14.0 の実測に合わせる）。
        Op::Nansum { input, dim } | Op::Nanmean { input, dim } => {
            let mean = matches!(op, Op::Nanmean { .. });
            let input_shape = nodes[input.0].shape.clone();
            check_fft_upstream_shape(upstream, out_value.shape(), "Nansum/Nanmean")?;
            let layout = fandhe_ai_tensor_core::stat_reduce::stat_layout(&input_shape, dim)?;
            let x_val = materialize_fallible(nodes, ops, input)?;
            let data = fandhe_ai_tensor_core::stat_reduce::nan_reduce_vjp_host(
                &x_val.contiguous().host_slice(),
                &upstream.contiguous().host_slice(),
                &layout,
                mean,
            )?;
            vec![(
                input,
                Tensor::new(data, &input_shape).map_err(AutodiffError::Shape)?,
            )]
        }
        Op::Sort { input, dim, index } | Op::Topk { input, dim, index } => {
            let input_shape = nodes[input.0].shape.clone();
            let zeros = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            let d_input = scatter_with_fallback(
                ops,
                &zeros,
                dim,
                &index,
                upstream,
                ScatterReduce::Add,
                &input_shape,
            )?;
            vec![(input, d_input)]
        }
        // `Var::interpolate`（イシュー #1757）。「各出力要素が単一の
        // 入力要素を参照する演算（gather／sort／topk と同型）の VJP
        // は scatter_add」の原則を、空間軸のみを対象に適用する:
        // `input`／`upstream` を `[outer, sp]`（`outer` = 先頭の残り
        // 軸の積・`sp` = 空間軸の積）へ reshape してから
        // `nearest_src_index_map`（forward と同じ添字式を共有する
        // 単一情報源）で構築した index を使い `scatter_with_fallback`
        // （`dim=1`・`ScatterReduce::Add`）で入力空間位置へ加算し、
        // 最後に `input_shape` へ reshape し直す。
        Op::Interpolate { input, size, mode } => {
            let input_shape = nodes[input.0].shape.clone();
            let rank = input_shape.len();
            let spatial_start = rank - size.len();
            let out_shape = upstream.shape().to_vec();
            // `outer`（先頭の残り軸の積）も `sp_in_numel`／`sp_out_numel`（下記）と
            // 同じ理由で無検査 `.iter().product()` のままにしない（呼び出し元が
            // 構築時点で検査済みという不変条件に暗黙に依存しない）。
            let outer: usize = input_shape[..spatial_start]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

            // `outer == 0`（先頭の残り軸が空）の場合、`d_input` の全要素数は
            // `outer * sp_in_numel == 0` で自明にゼロ勾配となる。`outer == 0` のとき forward
            // は `size` に**単一の**巨大な値を指定しても成功する（出力全体の要素数積が
            // 先頭の `0` に短絡する。`ops_shape.rs::interpolate_out_shape` doc 参照。
            // `outer != 0` では単一軸でも `checked_numel_for::<f32>` のバイトサイズ上限で
            // 拒否されうる）。一方、`size` が**複数軸**で非ゼロ次元同士の部分積が `usize` を
            // overflow する組合せ（例: `size=[usize::MAX, 2]`）は、`outer == 0` でも
            // `interpolate_out_shape`（`nonzero_dims` 検査）が事前拒否するため本関数へは
            // 到達しない。空間軸の積（`sp_in_numel`／`sp_out_numel`）を `outer == 0` 判定
            // より前に計算すると、単一軸の `usize::MAX` 級の値で積計算自体が overflow する
            // （debug は panic・release は wrap。`.claude/rules/coding-rust.md` の本番経路
            // panic 禁止）。`nearest_src_index_map` も `outer` に依存せず `sp_out_numel`
            // 個分の index 行を無条件に確保するため、`outer == 0` のまま呼ぶと
            // `size=[usize::MAX]` 等で capacity overflow panic しうる。よって積の計算・
            // index 構築より前に `outer` のみで early return する（多層防御。
            // `interpolate_out_shape` の拒否をすり抜ける経路が万一あっても本関数自身が
            // 独立に安全側へ倒れる）。
            if outer == 0 {
                let d_input = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
                return Ok(vec![(input, d_input)]);
            }

            // `outer != 0` でも、空間軸だけの部分積は無検査 `.iter().product()` では
            // overflow しうる。全軸の積が生成時点で検査済みという不変条件に暗黙に依存せず、
            // ここでも自前で `checked_mul` により検査する（`.claude/rules/security.md` A03
            // の fail-closed 方針・本ファイル既存の `checked_numel_for` 系ヘルパーと同型）。
            let sp_in_numel: usize = input_shape[spatial_start..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let sp_out_numel: usize = out_shape[spatial_start..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

            match mode {
                fandhe_ai_tensor_core::InterpolateMode::Nearest => {
                    // scatter_add の index dtype は `i32`（`Tensor<i32>`）
                    // のため、空間軸の要素数が `i32::MAX` を超える場合は
                    // 添字が表現できない（REQ-8 の縦深防御。`Var::
                    // gather`／`scatter` の `IndexRangeOverflow` 契約と
                    // 同種の事前検査）。
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    let index =
                        nearest_src_index_map(&input_shape, &out_shape, spatial_start, outer);
                    let upstream2d = upstream
                        .contiguous()
                        .reshape(&[outer, sp_out_numel])
                        .map_err(AutodiffError::Shape)?;
                    let zeros2d =
                        Tensor::zeros(&[outer, sp_in_numel]).map_err(AutodiffError::Shape)?;
                    let d_input2d = scatter_with_fallback(
                        ops,
                        &zeros2d,
                        1,
                        &index,
                        &upstream2d,
                        ScatterReduce::Add,
                        &[outer, sp_in_numel],
                    )?;
                    let d_input = d_input2d
                        .reshape(&input_shape)
                        .map_err(AutodiffError::Shape)?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`Bilinear`。イシュー #1762）。
                // 各出力位置は 4 個の入力近傍への重み付き寄与を持つため
                // （`Nearest` の 1 対 1 対応とは異なる）、scatter_add の
                // index／src を「出力位置 × 4 コーナー」の平坦化 2 階
                // テンソル（shape `[outer, sp_out * 4]`）として構築する。
                // コーナー順は forward と共有する単一情報源
                // （`bilinear_src_index_and_weight_map`。`tensor-core::
                // interpolate::bilinear_src_coord` を呼ぶ）が固定する
                // `(y0,x0),(y0,x1),(y1,x0),(y1,x1)` で、scatter_add は
                // 出力位置 major・コーナー minor の逐次和として決定的に
                // 集約する（`ScatterReduce::Add` の決定的集約契約。
                // `.claude/rules/coding-rust.md`）。重複コーナー
                // （境界・`in_size==1`）はそのまま複数回加算される
                // （forward の重みの和が 1 のまま保たれるのと対）。
                fandhe_ai_tensor_core::InterpolateMode::Bilinear { align_corners } => {
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    // `sp_out_numel * 4`（各出力位置あたり 4 コーナー）・
                    // `outer * (sp_out_numel * 4)`（`index`／`src` の
                    // 実際の確保長）は `nearest_src_index_map` と同じ
                    // 理由で `checked_mul` により独立に検査する（巨大な
                    // `size` に対する capacity overflow panic 防止。
                    // `.claude/rules/coding-rust.md`）。
                    let sp_out_x4 = sp_out_numel
                        .checked_mul(4)
                        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
                    outer
                        .checked_mul(sp_out_x4)
                        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

                    let (index_row, weight_row) = bilinear_src_index_and_weight_map(
                        &input_shape,
                        &out_shape,
                        spatial_start,
                        align_corners,
                    );

                    let upstream2d = upstream
                        .contiguous()
                        .reshape(&[outer, sp_out_numel])
                        .map_err(AutodiffError::Shape)?;
                    let upstream_data = eval::dense_vec(&upstream2d);

                    let mut index_data = Vec::with_capacity(outer * sp_out_x4);
                    let mut src_data = Vec::with_capacity(outer * sp_out_x4);
                    for o in 0..outer {
                        index_data.extend_from_slice(&index_row);
                        let row_base = o * sp_out_numel;
                        for p in 0..sp_out_numel {
                            let u = upstream_data[row_base + p];
                            for k in 0..4 {
                                src_data.push(u * weight_row[p * 4 + k]);
                            }
                        }
                    }
                    let index = eval::build_index_tensor(index_data, &[outer, sp_out_x4]);
                    let src2d =
                        Tensor::new(src_data, &[outer, sp_out_x4]).map_err(AutodiffError::Shape)?;
                    let zeros2d =
                        Tensor::zeros(&[outer, sp_in_numel]).map_err(AutodiffError::Shape)?;
                    let d_input2d = scatter_with_fallback(
                        ops,
                        &zeros2d,
                        1,
                        &index,
                        &src2d,
                        ScatterReduce::Add,
                        &[outer, sp_in_numel],
                    )?;
                    let d_input = d_input2d
                        .reshape(&input_shape)
                        .map_err(AutodiffError::Shape)?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`NearestExact`。イシュー #2152）。
                // `Nearest` と同型の 1 対 1 scatter_add（1 出力位置 =
                // 1 入力位置）。添字式のみ `nearest_exact_src_index_map`
                // （forward `eval::interpolate_nearest_exact` と共有
                // する単一情報源）に差し替える。
                fandhe_ai_tensor_core::InterpolateMode::NearestExact => {
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    let index =
                        nearest_exact_src_index_map(&input_shape, &out_shape, spatial_start, outer);
                    let upstream2d = upstream
                        .contiguous()
                        .reshape(&[outer, sp_out_numel])
                        .map_err(AutodiffError::Shape)?;
                    let zeros2d =
                        Tensor::zeros(&[outer, sp_in_numel]).map_err(AutodiffError::Shape)?;
                    let d_input2d = scatter_with_fallback(
                        ops,
                        &zeros2d,
                        1,
                        &index,
                        &upstream2d,
                        ScatterReduce::Add,
                        &[outer, sp_in_numel],
                    )?;
                    let d_input = d_input2d
                        .reshape(&input_shape)
                        .map_err(AutodiffError::Shape)?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`Area`。イシュー #2152）。窓の
                // tap 数が出力位置ごとに可変なため、固定 K 個の
                // scatter_add 平坦化ではなく `interpolate_area_vjp`
                // （`Op::AdaptiveAvgPool2d` の VJP と同型の稠密加算
                // 方式。関数 doc 参照）に委譲する。
                fandhe_ai_tensor_core::InterpolateMode::Area => {
                    let d_input = interpolate_area_vjp(
                        upstream,
                        &input_shape,
                        &out_shape,
                        spatial_start,
                        outer,
                    )?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`Linear`。イシュー #2152）。
                // `Bilinear` と同型の固定 2-tap scatter_add。
                fandhe_ai_tensor_core::InterpolateMode::Linear { align_corners } => {
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    let (index_row, weight_row) = linear_src_index_and_weight_map(
                        &input_shape,
                        &out_shape,
                        spatial_start,
                        align_corners,
                    );
                    let d_input = interpolate_fixed_tap_scatter_vjp(
                        ops,
                        upstream,
                        &input_shape,
                        outer,
                        sp_in_numel,
                        sp_out_numel,
                        2,
                        &index_row,
                        &weight_row,
                    )?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`Trilinear`。イシュー #2152）。
                // `Bilinear` と同型の固定 8-tap scatter_add。
                fandhe_ai_tensor_core::InterpolateMode::Trilinear { align_corners } => {
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    let (index_row, weight_row) = trilinear_src_index_and_weight_map(
                        &input_shape,
                        &out_shape,
                        spatial_start,
                        align_corners,
                    );
                    let d_input = interpolate_fixed_tap_scatter_vjp(
                        ops,
                        upstream,
                        &input_shape,
                        outer,
                        sp_in_numel,
                        sp_out_numel,
                        8,
                        &index_row,
                        &weight_row,
                    )?;
                    vec![(input, d_input)]
                }
                // `Var::interpolate`（`Bicubic`。イシュー #2152）。
                // `Bilinear` と同型の固定 16-tap scatter_add。
                fandhe_ai_tensor_core::InterpolateMode::Bicubic { align_corners } => {
                    if sp_in_numel > i32::MAX as usize {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Op::Interpolate の VJP: 空間軸要素数 {sp_in_numel} が \
                             i32::MAX を超え scatter_add の index dtype (i32) に \
                             収まらない"
                        )));
                    }
                    let (index_row, weight_row) = bicubic_src_index_and_weight_map(
                        &input_shape,
                        &out_shape,
                        spatial_start,
                        align_corners,
                    );
                    let d_input = interpolate_fixed_tap_scatter_vjp(
                        ops,
                        upstream,
                        &input_shape,
                        outer,
                        sp_in_numel,
                        sp_out_numel,
                        16,
                        &index_row,
                        &weight_row,
                    )?;
                    vec![(input, d_input)]
                }
                // `InterpolateMode` は `#[non_exhaustive]`（`tensor-core`
                // 側で将来 variant を追加しうる。`Op::Scatter` VJP の
                // 未知 `ScatterReduce` variant 分岐と同型の fail-closed
                // 処理）。
                _ => {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Op::Interpolate の VJP: 未知の InterpolateMode variant {mode:?}"
                    )));
                }
            }
        }
        // `Var::contiguous` が記録するノード（イシュー #1620。
        // `crate::einsum` の permute 後 reshape 前の明示実体化）。
        // メモリレイアウトのみが変わり値は変わらないため、VJP は
        // upstream をそのまま入力へ渡す恒等パススルー（`tape::
        // Op::Contiguous` doc 参照）。
        Op::Contiguous { input } => {
            vec![(input, upstream.clone())]
        }
        // d_weight のホスト値ノード（`tape::Op::ConvWeightGradHost` doc）。
        // 微分経路は `structure` のみ（恒等）。
        Op::ConvWeightGradHost { structure, .. }
        | Op::ConvWeightGradHost3d { structure, .. }
        | Op::BatchNormGradHost { structure, .. } => {
            vec![(structure, upstream.clone())]
        }
        // `Var::one_hot`（**非微分演算**。イシュー #1755）。クラス id
        // から 0/1 行列を作る操作は入力に対し微分不能なため、
        // `upstream` の値を無視して常に入力 shape の**明示ゼロ**
        // テンソルを返す（`Op` doc 参照: 寄与なし〈`vec![]`〉ではなく
        // 「ゼロ勾配が流れる」ことを `Gradients::get` で観測可能にする
        // ための意図的な設計）。
        Op::OneHot { input, .. } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        // `Var::max_pool2d`（イシュー #1728・設計 `docs/pooling-ops-
        // design.md` §6）。forward が `values = gather 相当（勝者
        // 索引で選択）` と数学的に同一のため、`Op::Sort`／`Op::Topk`
        // と同じ scatter_add 式を使う。`input`／`upstream`／`index`
        // を `[N·C, H·W]`／`[N·C, Hout·Wout]` へ reshape してから
        // scatter し、最後に `[N,C,H,W]` へ戻す。
        Op::MaxPool2d { input, index } => {
            let input_shape = nodes[input.0].shape.clone();
            if input_shape.len() != 4 {
                return Err(AutodiffError::Shape(ShapeError::RankMismatch {
                    expected: 4,
                    actual: input_shape.len(),
                }));
            }
            let (n, c, h, w) = (
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            );
            let hw = h
                .checked_mul(w)
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let nc = n
                .checked_mul(c)
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let flat_in = [nc, hw];

            // `upstream` は転置 view で来うるため reshape の前に
            // `contiguous()` する（`Op::Conv2d` VJP と同じ注意）。
            let upstream_c = upstream.contiguous();
            let out_shape = upstream_c.shape().to_vec();
            if out_shape.len() != 4 {
                return Err(AutodiffError::Shape(ShapeError::RankMismatch {
                    expected: 4,
                    actual: out_shape.len(),
                }));
            }
            let out_hw = out_shape[2]
                .checked_mul(out_shape[3])
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let flat_out = [nc, out_hw];
            let upstream_flat = upstream_c
                .reshape(&flat_out)
                .map_err(AutodiffError::Shape)?;
            let index_flat = index
                .contiguous()
                .reshape(&flat_out)
                .map_err(AutodiffError::Shape)?;

            // 設計 doc §6「VJP 側でも debug_assert! と安全側スキップ」
            // より厳格な側（fail-closed。`.claude/rules/security.md`
            // A08）へ倒す: 索引がすべて `[0, H*W)` に収まることを事前
            // 検証し、契約違反（forward の空窓拒否検査を経由しない
            // 呼び出し経路等）を panic ではなく型付きエラーで拒否する。
            for v in index_flat.host_slice().iter() {
                let vi = i64::from(*v);
                if vi < 0 || (vi as usize) >= hw {
                    return Err(AutodiffError::Backward(format!(
                        "Op::MaxPool2d の VJP: index の値 {vi} が [0, H*W)=[0, {hw}) の範囲外（契約違反）"
                    )));
                }
            }

            let zeros = Tensor::zeros(&flat_in).map_err(AutodiffError::Shape)?;
            let d_input_flat = scatter_with_fallback(
                ops,
                &zeros,
                1,
                &index_flat,
                &upstream_flat,
                ScatterReduce::Add,
                &flat_in,
            )?;
            let d_input = d_input_flat
                .reshape(&input_shape)
                .map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        // `Var::avg_pool2d`（イシュー #1728・設計 `docs/pooling-ops-
        // design.md` §8）。ホスト側のみの VJP（`cumsum_vjp_along` と
        // 同方針）。
        Op::AvgPool2d {
            input,
            params,
            count_include_pad,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = avg_pool2d_vjp(upstream, &input_shape, &params, count_include_pad)?;
            vec![(input, d_input)]
        }
        // `pool3d_ops::max_pool3d`（イシュー #2643）。`Op::MaxPool2d` の rank 5 版で、
        // `input`／`upstream`／`index` を `[N·C, D·H·W]`／`[N·C, Dout·Hout·Wout]` へ reshape して
        // `scatter_with_fallback`（`Add`。重なり窓の重複索引は `f64` アキュムレータで集約）。
        Op::MaxPool3d { input, index } => {
            let input_shape = nodes[input.0].shape.clone();
            if input_shape.len() != 5 {
                return Err(AutodiffError::Shape(ShapeError::RankMismatch {
                    expected: 5,
                    actual: input_shape.len(),
                }));
            }
            let nc = input_shape[0]
                .checked_mul(input_shape[1])
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let dhw = input_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let flat_in = [nc, dhw];
            let upstream_c = upstream.contiguous();
            let out_shape = upstream_c.shape().to_vec();
            if out_shape.len() != 5 {
                return Err(AutodiffError::Shape(ShapeError::RankMismatch {
                    expected: 5,
                    actual: out_shape.len(),
                }));
            }
            let out_dhw = out_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let flat_out = [nc, out_dhw];
            let upstream_flat = upstream_c
                .reshape(&flat_out)
                .map_err(AutodiffError::Shape)?;
            let index_flat = index
                .contiguous()
                .reshape(&flat_out)
                .map_err(AutodiffError::Shape)?;
            // 索引がすべて `[0, D·H·W)` に収まることを事前検証し、契約違反は panic ではなく
            // 型付きエラーで拒否する（`Op::MaxPool2d` と同方針。security.md A08）。
            for v in index_flat.host_slice().iter() {
                let vi = i64::from(*v);
                if vi < 0 || (vi as usize) >= dhw {
                    return Err(AutodiffError::Backward(format!(
                        "Op::MaxPool3d の VJP: index の値 {vi} が [0, D*H*W)=[0, {dhw}) の範囲外（契約違反）"
                    )));
                }
            }
            let zeros = Tensor::zeros(&flat_in).map_err(AutodiffError::Shape)?;
            let d_input_flat = scatter_with_fallback(
                ops,
                &zeros,
                1,
                &index_flat,
                &upstream_flat,
                ScatterReduce::Add,
                &flat_in,
            )?;
            let d_input = d_input_flat
                .reshape(&input_shape)
                .map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        // `max_unpool_ops::max_unpool{1,2,3}d`（イシュー #2644）。forward は `(n, c)` 平面ごとの
        // `ScatterReduce::Overwrite`（row-major 走査で最後の書き手が残る）なので、その真の随伴は
        // `Op::Scatter { Overwrite }` の d_src と同じ「`gather` ×  last-writer マスク」。重複索引の
        // 負けた書き手の位置は 0 を返す（PyTorch は全書き手へ上流勾配を配るため、この位置だけ意図的に
        // 異なる。`docs/autodiff-conv-transpose3d-max-unpool-decision.md` §5・§7）。索引が重複しない
        // 通常ケース（stride >= kernel のプール由来）では PyTorch と一致する。
        Op::MaxUnpool { input, index } => {
            let input_shape = nodes[input.0].shape.clone();
            let upstream_c = upstream.contiguous();
            let out_shape = upstream_c.shape().to_vec();
            if !(3..=5).contains(&input_shape.len())
                || out_shape.len() != input_shape.len()
                || input_shape[..2] != out_shape[..2]
                || index.shape() != input_shape.as_slice()
            {
                return Err(AutodiffError::Backward(format!(
                    "Op::MaxUnpool の VJP: shape が整合しない（input={input_shape:?}, upstream={out_shape:?}, index={:?}。契約違反）",
                    index.shape()
                )));
            }
            let nc = input_shape[0]
                .checked_mul(input_shape[1])
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let in_plane = input_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let out_plane = out_shape[2..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let flat_in = [nc, in_plane];
            let flat_out = [nc, out_plane];
            let index_flat = index
                .contiguous()
                .reshape(&flat_in)
                .map_err(AutodiffError::Shape)?;
            // 索引がすべて `[0, 出力平面長)` に収まることを事前検証し、契約違反は panic ではなく
            // 型付きエラーで拒否する（`Op::MaxPool3d` と同方針。security.md A08）。
            for v in index_flat.host_slice().iter() {
                let vi = i64::from(*v);
                if vi < 0 || (vi as usize) >= out_plane {
                    return Err(AutodiffError::Backward(format!(
                        "Op::MaxUnpool の VJP: index の値 {vi} が [0, {out_plane}) の範囲外（契約違反）"
                    )));
                }
            }
            let d_input = if nc == 0 || in_plane == 0 || out_plane == 0 {
                Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?
            } else {
                let upstream_flat = upstream_c
                    .reshape(&flat_out)
                    .map_err(AutodiffError::Shape)?;
                let raw = gather_with_fallback(ops, &upstream_flat, 1, &index_flat, &flat_in)?;
                let mask = scatter_overwrite_last_writer_mask(&index_flat, 1, &flat_out);
                elementwise_mul_mask(&raw, &mask, |m| m != 0.0)
                    .reshape(&input_shape)
                    .map_err(AutodiffError::Shape)?
            };
            vec![(input, d_input)]
        }
        // `fold_ops::unfold`（イシュー #2645）。forward は `im2col`（`groups = 1`）なので、その随伴
        // `col2im` が d_input（重なる窓は `f64` アキュムレータで加算）。shape 契約違反は panic ではなく
        // 型付きエラーで拒否する。空（`N = 0` 等）はバックエンドを呼ばずゼロ勾配。
        Op::Unfold { input, params } => {
            let input_shape = nodes[input.0].shape.clone();
            let upstream_c = upstream.contiguous();
            let expected = fandhe_ai_tensor_core::fold::unfold_out_shape(&input_shape, &params)
                .map_err(|e| {
                    AutodiffError::Backward(format!(
                        "Op::Unfold の VJP: input {input_shape:?} が params と整合しない（{e:?}。契約違反）"
                    ))
                })?;
            if upstream_c.shape() != expected.as_slice() {
                return Err(AutodiffError::Backward(format!(
                    "Op::Unfold の VJP: upstream {:?} が期待 shape {expected:?} と一致しない（契約違反）",
                    upstream_c.shape()
                )));
            }
            let d_input = if input_shape.iter().product::<usize>() == 0 || expected.contains(&0) {
                Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?
            } else {
                let d_col = upstream_c
                    .reshape(&[expected[0], 1, expected[1], expected[2]])
                    .map_err(AutodiffError::Shape)?;
                col2im_with_fallback(ops, &d_col, &input_shape, &params)?
            };
            vec![(input, d_input)]
        }
        // `fold_ops::fold`（イシュー #2645）。forward は `col2im`（`groups = 1`）なので、その随伴
        // `im2col`（純コピー）が d_input。`output_size` は保持せず `upstream.shape()` から導出する。
        Op::Fold { input, params } => {
            let input_shape = nodes[input.0].shape.clone();
            let upstream_c = upstream.contiguous();
            let out_shape = upstream_c.shape().to_vec();
            let expected = fandhe_ai_tensor_core::fold::unfold_out_shape(&out_shape, &params)
                .map_err(|e| {
                    AutodiffError::Backward(format!(
                        "Op::Fold の VJP: upstream {out_shape:?} が params と整合しない（{e:?}。契約違反）"
                    ))
                })?;
            if input_shape != expected {
                return Err(AutodiffError::Backward(format!(
                    "Op::Fold の VJP: input {input_shape:?} が upstream から導出した {expected:?} と一致しない（契約違反）"
                )));
            }
            let d_input = if expected.contains(&0) || out_shape.contains(&0) {
                Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?
            } else {
                let col_shape = [expected[0], 1, expected[1], expected[2]];
                im2col_with_fallback(ops, &upstream_c, &params, &col_shape)?
                    .reshape(&input_shape)
                    .map_err(AutodiffError::Shape)?
            };
            vec![(input, d_input)]
        }
        // `create_graph/conv3d.rs` が子テープへ積む 3D の内部 Op（イシュー #3797・決定記録 §38・§59）。
        // [`Op::Unfold`] と同型: forward は groups = 1 の im2col3d なので VJP は col2im3d（`f64`
        // アキュムレータ）。shape 契約違反は型付きエラーで拒否し、空（`N = 0` 等）はバックエンドを
        // 呼ばずゼロ勾配を返す。
        Op::Unfold3d { input, params } => {
            let input_shape = nodes[input.0].shape.clone();
            let upstream_c = upstream.contiguous();
            let expected = unfold3d_out_shape(&input_shape, &params)?;
            if upstream_c.shape() != expected.as_slice() {
                return Err(AutodiffError::Backward(format!(
                    "Op::Unfold3d の VJP: upstream {:?} が期待 shape {expected:?} と一致しない（契約違反）",
                    upstream_c.shape()
                )));
            }
            let d_input = if input_shape.iter().product::<usize>() == 0 || expected.contains(&0) {
                Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?
            } else {
                let d_col = upstream_c
                    .reshape(&[expected[0], 1, expected[1], expected[2]])
                    .map_err(AutodiffError::Shape)?;
                col2im3d_with_fallback(ops, &d_col, &input_shape, &params)?
            };
            vec![(input, d_input)]
        }
        // [`Op::Fold3d`]: forward は col2im3d（groups = 1）なので VJP は im2col3d（純コピー）。
        // 出力空間 shape は `upstream.shape()` から導出する。
        Op::Fold3d { input, params } => {
            let input_shape = nodes[input.0].shape.clone();
            let upstream_c = upstream.contiguous();
            let out_shape = upstream_c.shape().to_vec();
            let expected = unfold3d_out_shape(&out_shape, &params)?;
            if input_shape != expected {
                return Err(AutodiffError::Backward(format!(
                    "Op::Fold3d の VJP: input {input_shape:?} が upstream から導出した {expected:?} と一致しない（契約違反）"
                )));
            }
            let d_input = if expected.contains(&0) || out_shape.contains(&0) {
                Tensor::zeros(&input_shape).map_err(AutodiffError::Shape)?
            } else {
                let col_shape = [expected[0], 1, expected[1], expected[2]];
                im2col3d_with_fallback(ops, &upstream_c, &params, &col_shape)?
                    .reshape(&input_shape)
                    .map_err(AutodiffError::Shape)?
            };
            vec![(input, d_input)]
        }
        // `pool3d_ops::avg_pool3d`（イシュー #2643）。ホスト側のみの VJP。レイアウトを
        // 再構築し共有カーネル `avg_pool3d_vjp_host` へ委譲する（`f64` アキュムレータ・1 回 downcast）。
        Op::AvgPool3d {
            input,
            params,
            count_include_pad,
        } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = avg_pool3d_vjp(upstream, &input_shape, &params, count_include_pad)?;
            vec![(input, d_input)]
        }
        // `lrn_ops::local_response_norm`（イシュー #2646）。ホスト側のみの VJP。入力値から統計 `d` を
        // 再計算する共有カーネル `local_response_norm_vjp_host` へ委譲する（`f64` アキュムレータ・
        // 1 回 downcast）。契約違反（shape 不一致）は panic ではなく型付きエラー。
        Op::LocalResponseNorm { input, params } => {
            let x = materialize_fallible(nodes, ops, input)?;
            let layout =
                fandhe_ai_tensor_core::lrn::lrn_layout(x.shape()).map_err(AutodiffError::Shape)?;
            let upstream_c = upstream.contiguous();
            if upstream_c.shape() != layout.shape() {
                return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                    lhs: upstream_c.shape().to_vec(),
                    rhs: layout.shape().to_vec(),
                }));
            }
            let data = fandhe_ai_tensor_core::lrn::local_response_norm_vjp_host(
                &x.contiguous().host_slice(),
                &upstream_c.host_slice(),
                &layout,
                &params,
            )
            .map_err(AutodiffError::Shape)?;
            let d_input = Tensor::new(data, layout.shape()).map_err(AutodiffError::Shape)?;
            vec![(input, d_input)]
        }
        // `weight_reparam_ops::weight_norm`（イシュー #2646）。ホスト側のみの VJP。共有カーネル
        // `weight_norm_vjp_host` が `dv`（`f64` 計算・1 回 downcast）と `dg`（グループごとの
        // `f64` 縮約）を返す。`g` の shape はレイアウトから導出して再検証する。
        Op::WeightNorm { v, g, dim } => {
            let v_val = materialize_fallible(nodes, ops, v)?;
            let g_val = materialize_fallible(nodes, ops, g)?;
            let layout = fandhe_ai_tensor_core::weight_reparam::weight_norm_layout(
                v_val.shape(),
                g_val.shape(),
                dim,
            )
            .map_err(AutodiffError::Shape)?;
            let upstream_c = upstream.contiguous();
            if upstream_c.shape() != layout.shape() {
                return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                    lhs: upstream_c.shape().to_vec(),
                    rhs: layout.shape().to_vec(),
                }));
            }
            let (dv, dg) = fandhe_ai_tensor_core::weight_reparam::weight_norm_vjp_host(
                &v_val.contiguous().host_slice(),
                &g_val.contiguous().host_slice(),
                &upstream_c.host_slice(),
                &layout,
            )
            .map_err(AutodiffError::Shape)?;
            let d_v = Tensor::new(dv, layout.shape()).map_err(AutodiffError::Shape)?;
            let d_g = Tensor::new(dg, layout.g_shape()).map_err(AutodiffError::Shape)?;
            vec![(v, d_v), (g, d_g)]
        }
        // `weight_reparam_ops::spectral_norm`（イシュー #2646）。ホスト側のみの VJP。`u`／`v` は
        // forward 時点の非追跡スナップショット（勾配は流れない）。`σ` はスナップショットと入力値から
        // 再計算する。
        Op::SpectralNorm { weight, u, v, dim } => {
            let w_val = materialize_fallible(nodes, ops, weight)?;
            let layout =
                fandhe_ai_tensor_core::weight_reparam::spectral_norm_layout(w_val.shape(), dim)
                    .map_err(AutodiffError::Shape)?;
            let upstream_c = upstream.contiguous();
            if upstream_c.shape() != layout.shape() {
                return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                    lhs: upstream_c.shape().to_vec(),
                    rhs: layout.shape().to_vec(),
                }));
            }
            let data = fandhe_ai_tensor_core::weight_reparam::spectral_norm_vjp_host(
                &w_val.contiguous().host_slice(),
                &upstream_c.host_slice(),
                &layout,
                &u.contiguous().host_slice(),
                &v.contiguous().host_slice(),
            )
            .map_err(AutodiffError::Shape)?;
            let d_w = Tensor::new(data, layout.shape()).map_err(AutodiffError::Shape)?;
            vec![(weight, d_w)]
        }
        // `Var::adaptive_avg_pool2d`（イシュー #1728・設計 `docs/
        // pooling-ops-design.md` §8）。ホスト側のみの VJP。
        Op::AdaptiveAvgPool2d { input } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = adaptive_avg_pool2d_vjp(upstream, &input_shape)?;
            vec![(input, d_input)]
        }
        // `adaptive_pool3d_ops::adaptive_avg_pool3d`（イシュー #3823）。ホスト側のみの VJP。
        // Max 側は `Op::MaxPool3d` を再利用するため腕は追加しない。
        Op::AdaptiveAvgPool3d { input } => {
            let input_shape = nodes[input.0].shape.clone();
            let d_input = adaptive_avg_pool3d_vjp(upstream, &input_shape)?;
            vec![(input, d_input)]
        }
        // `Tape::custom`（イシュー #1946・`docs/autodiff-custom-function-
        // decision.md` §12.4）が登録するユーザー定義 forward／backward。
        // 各入力を層 1（`materialize_fallible`）で実体化し、
        // `TapeNode::requires_grad`（`Op::for_each_input` と同じ情報源。
        // イシュー #1748）から `requires_grad: &[bool]` を組み立てて
        // `CustomFunction::backward` へ渡す。戻り値の長さ・shape 不一致・
        // `requires_grad[i]==true` への `None` はいずれも fail-closed で
        // `AutodiffError::Backward` とし、`name()` をメッセージへ含める
        // （どのユーザー実装が契約違反したか呼び出し元が特定できる
        // ようにするため）。
        Op::Custom { inputs, func } => {
            let input_vals: Vec<&Tensor<f32>> = inputs
                .iter()
                .map(|id| materialize_fallible(nodes, ops, *id))
                .collect::<Result<_, _>>()?;
            let requires_grad: Vec<bool> =
                inputs.iter().map(|id| nodes[id.0].requires_grad).collect();
            let name = func.0.name().to_string();
            let grads = func
                .0
                .backward(&input_vals, out_value, upstream, &requires_grad)?;
            if grads.len() != inputs.len() {
                return Err(AutodiffError::Backward(format!(
                    "Op::Custom（{name}）の backward: 戻り値の長さ {} が入力数 {} と \
                     一致しない",
                    grads.len(),
                    inputs.len()
                )));
            }
            let mut contributions = Vec::with_capacity(inputs.len());
            for (i, (input, grad)) in inputs.iter().zip(grads).enumerate() {
                match grad {
                    Some(g) => {
                        let expected = &nodes[input.0].shape;
                        if g.shape() != expected.as_slice() {
                            return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                                lhs: g.shape().to_vec(),
                                rhs: expected.clone(),
                            }));
                        }
                        contributions.push((*input, g));
                    }
                    None => {
                        if requires_grad[i] {
                            return Err(AutodiffError::Backward(format!(
                                "Op::Custom（{name}）の backward: requires_grad[{i}] == \
                                 true の入力に None を返した（勾配欠落）"
                            )));
                        }
                        // `requires_grad[i] == false` の入力への寄与は
                        // `backward_impl` 側で改めて破棄されるため、ここ
                        // では単に列挙しない（§12.4「backward の戻り値」）。
                    }
                }
            }
            contributions
        }
    };
    Ok(contributions)
}

/// [`Op::Where`] の VJP 本体（イシュー #1637）。`cond` は `out_shape`
/// ちょうど（forward 時点で broadcast 済み）の f32 マスク。`Op::Mul`
/// と同じ「まず out_shape で計算してから `reduce_to_shape` で入力
/// shape へ縮約する」契約に従う: `da = reduce(mask_keep(g, cond, c !=
/// 0.0), a_shape)`・`db = reduce(mask_keep(g, cond, c == 0.0),
/// b_shape)`。
fn where_vjp(
    cond: &Tensor<f32>,
    upstream: &Tensor<f32>,
    a_shape: &[usize],
    b_shape: &[usize],
) -> (Tensor<f32>, Tensor<f32>) {
    let da = elementwise_mul_mask(upstream, cond, |c| c != 0.0);
    let db = elementwise_mul_mask(upstream, cond, |c| c == 0.0);
    (reduce_to_shape(&da, a_shape), reduce_to_shape(&db, b_shape))
}

/// [`Op::MaskedFill`] の VJP 本体（イシュー #1637）。fill 位置
/// （`mask != 0.0`）の勾配は 0。`mask` は `input` と同 shape（stride 0 の
/// broadcast view を含む）のため broadcast 縮約は不要。
fn masked_fill_vjp(mask: &Tensor<f32>, upstream: &Tensor<f32>) -> Tensor<f32> {
    crate::masked_fill_view::masked_fill_vjp_view(mask, upstream)
}

/// [`Op::Concat`] の forward（`Var::cat`）と [`Op::Narrow`] の VJP
/// （直上）が共用する連結ヘルパー（イシュー #1598）。`ops.concat` →
/// `Unsupported` のときのみ `eval::concat` へフォールバックする
/// （`Op::Softmax` の「バックエンド実装 → フォールバック」二段構成と
/// 同型。判定迂回経路を作らない。`.claude/rules/security.md` A08）。
///
/// バックエンド実装（`Unsupported` 以外）が返した出力 shape を
/// `out_shape` と照合し、不一致は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を返す
/// （実装バグの黙認防止）。
pub(crate) fn concat_with_fallback(
    ops: &dyn BackendOps,
    inputs: &[&Tensor<f32>],
    dim: usize,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.concat(inputs, dim) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::concat(inputs, dim, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Where`] の forward（`Var::where_cond`）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1637）。
/// [`concat_with_fallback`] と同型: `ops.where_cond` →
/// `Unsupported` のときのみ `eval::where_cond` へフォールバックし、
/// それ以外のエラーは伝播する（判定迂回経路を作らない）。バックエンド
/// 実装が返した出力 shape を `out_shape` と照合し、不一致は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を返す。
pub(crate) fn where_cond_with_fallback(
    ops: &dyn BackendOps,
    cond: &Tensor<f32>,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.where_cond(cond, a, b) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::where_cond(cond, a, b, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::ScalarUnary`] の forward（`Var::scalar_unary`）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1634）。
/// [`where_cond_with_fallback`] と同型: `ops.scalar_unary` →
/// `Unsupported` のときのみ `eval::scalar::unary` へフォールバックし、
/// それ以外のエラーは伝播する（判定迂回経路を作らない）。バックエンド
/// 実装が返した出力 shape を `a` の shape と照合し、不一致は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を返す
/// （単項のため shape は不変契約）。
///
/// 呼び出し元 `Var::scalar_unary` は #1710 で公開メソッド（`Var::sqrt`
/// 等）から、#1711 で `Var::log` 等からも到達可能になったため
/// `#[allow(dead_code)]` は撤去済み（`tape::Op::ScalarUnary` doc と
/// 同じ経緯）。
pub(crate) fn scalar_unary_with_fallback(
    ops: &dyn BackendOps,
    op: ScalarUnaryOp,
    a: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.scalar_unary(op, a) {
        Ok(v) => {
            if v.shape() != a.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: a.shape().to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::scalar::unary(a, op)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::ScalarBinary`] の forward（`Var::scalar_binary`）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1634）。
/// [`scalar_unary_with_fallback`] の 2 項版で設計方針は同一。
/// `out_shape`（呼び出し元が `broadcast_shape(a, b)` で事前計算）と
/// 戻り shape を照合する。
///
/// 呼び出し元 `Var::scalar_binary` は #1710 で公開メソッド
/// （`Var::sub`／`div`／`pow`）から到達可能になったため
/// `#[allow(dead_code)]` は撤去済み（[`scalar_unary_with_fallback`]
/// と同じ経緯）。
pub(crate) fn scalar_binary_with_fallback(
    ops: &dyn BackendOps,
    op: ScalarBinaryOp,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.scalar_binary(op, a, b) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::scalar::binary(a, b, op)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::MaskedFill`] の forward（`Var::masked_fill`）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1637）。
/// [`where_cond_with_fallback`] と同型。出力 shape は `x` と恒等。
pub(crate) fn masked_fill_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    value: f32,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.masked_fill(x, mask, value) {
        Ok(v) => {
            if v.shape() != x.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: x.shape().to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::masked_fill(x, mask, value)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Dropout`] の forward（`Var::dropout`）が使うマスク生成
/// （`docs/rng-global-contract-design.md` §8）。
///
/// [`fandhe_ai_tensor_core::rng::rand`]（契約どおりホスト側の
/// グローバル RNG。`with_global_rng` 経由で `numel` 回 `[0, 1)` の
/// 一様乱数を引く）をそのまま呼び、要素ごとに `keep ⇔ u >= p`
/// （keep 確率 `1 - p`）で `scale = 1.0 / (1.0 - p)` または `0.0` へ
/// 変換する。`rand` を再利用する（独自に `with_global_rng` を叩き直さない）ことで、
/// グローバル RNG の消費回数契約（「`dropout` で `numel` 回引く」は
/// 「`rand(shape)` で `numel` 回引く」と同一の消費列）を機構として保証する。
///
/// `p` は呼び出し元（[`crate::var::Var::dropout`]）が事前に
/// `p.is_finite() && (0.0..=1.0).contains(&p)` を検査済みの前提
/// （本関数はその検査を繰り返さない）。`p == 1.0` は `scale = inf` に
/// なるが keep 位置（`u >= 1.0`）が存在しないため出力へは現れない。
///
/// `shape` は呼び出し元の `Var::shape()` 由来のため `rand` の要素数検査が失敗する
/// ことは実務上ないが、型付きエラーとして伝播する
/// （本番経路で `unwrap`/`expect` を使わない規律。`.claude/rules/coding-rust.md`）。
pub(crate) fn dropout_mask(shape: &[usize], p: f32) -> Result<Tensor<f32>, AutodiffError> {
    let uniform = fandhe_ai_tensor_core::rng::rand(shape)
        .map_err(AutodiffError::Shape)?
        .contiguous();
    let scale = 1.0f32 / (1.0f32 - p);
    let data: Vec<f32> = uniform
        .as_slice()
        .map(|s| {
            s.iter()
                .map(|&u| if u >= p { scale } else { 0.0 })
                .collect()
        })
        .unwrap_or_default();
    Ok(build_tensor(data, shape))
}

/// [`Op::Dropout`] の forward（`Var::dropout`）が使う「バックエンド
/// 実装 → フォールバック」ヘルパー。
/// [`masked_fill_with_fallback`] と同型: `ops.mul` → `Unsupported` の
/// ときのみ `eval::mul` へフォールバックし、それ以外のエラーは伝播
/// する（判定迂回経路を作らない。`.claude/rules/security.md` A08）。
/// 出力 shape は `x`（`mask` と同 shape のため broadcast 縮約は不要）と恒等。
///
/// `BackendOps::mul` は forward（`Op::Mul`）と同じ単一 IEEE 乗算のため、新規
/// `BackendOps` メソッドなしで 3 バックエンド（CPU／CUDA／Metal）の bit 同一が
/// 成立する（`docs/compat-api-scope.md` の「既存演算への合成のみ」方針）。
///
/// # ドロップ位置のゼロ出力契約
///
/// `mask` が `0.0` の位置は「ドロップされ、入力値に依存せず出力が `0.0` になる」
/// という dropout の意味論上の契約を持つ。しかし単純な IEEE 乗算 `x * 0.0` は `x` が
/// `NaN`／`±inf` のとき結果も `NaN` になり契約を破る
/// （[`crate::nn::dropout::AlphaDropout`] の `p == 1.0` 全ドロップ特例・
/// [`crate::nn::dropout::Dropout2d`] の通常経路のいずれも、抽選結果としてチャネル
/// 全体が `mask == 0.0` になりうる）。このため乗算結果に
/// [`zero_out_where_mask_is_zero`] を適用し、`mask == 0.0` の位置を無条件で
/// `0.0` へ上書きしてから返す。`mask != 0.0` の位置（keep 位置。
/// `crate::grad::dropout_mask` 系のスケール値は常に非ゼロの有限値）は乗算結果を
/// そのまま使うため、通常の dropout の数値は変わらない。
/// backward（`vjp()` 内 `Op::Dropout` 分岐 → [`vjp_elementwise_mul`]）は本関数を
/// 経由せず `upstream * mask` のまま。ドロップ位置の勾配は `mask == 0.0` により
/// 構造的に `0.0` となる（`upstream` が非有限の場合の扱いはスコープ外。
/// 追跡は #2161）。
pub(crate) fn dropout_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    let v = match ops.mul(x, mask) {
        Ok(v) => {
            if v.shape() != x.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: x.shape().to_vec(),
                    },
                )));
            }
            v
        }
        Err(BackendError::Unsupported(_)) => eval::mul(x, mask),
        Err(other) => return Err(AutodiffError::Backend(other)),
    };
    Ok(zero_out_where_mask_is_zero(&v, mask))
}

/// [`dropout_with_fallback`] の doc「ドロップ位置のゼロ出力契約」節
/// 参照。`mask`（`v` と同 shape。呼び出し元が事前に検査済み）が
/// `0.0` の位置を無条件で `0.0` へ上書きしたホスト側の新規テンソルを
/// 返す（`v`／`mask` を `contiguous()` してから走査する。非 contiguous
/// な view でも `as_slice()` が `None` を返さないようにするため）。
fn zero_out_where_mask_is_zero(v: &Tensor<f32>, mask: &Tensor<f32>) -> Tensor<f32> {
    let shape = v.shape().to_vec();
    let v_c = v.contiguous();
    let mask_c = mask.contiguous();
    let data: Vec<f32> = match (v_c.as_slice(), mask_c.as_slice()) {
        (Some(v_data), Some(mask_data)) => v_data
            .iter()
            .zip(mask_data.iter())
            .map(|(&val, &m)| if m == 0.0 { 0.0 } else { val })
            .collect(),
        // `contiguous()` 直後の `as_slice()` は内部不変条件上つねに
        // `Some` を返すはずだが（`build_tensor` doc 参照）、契約違反を
        // panic ではなく安全側（ゼロ埋め）へ吸収する
        // （`build_tensor` 自身の `unwrap_or_else` フォールバックと
        // 同じ方針）。
        _ => vec![0.0; shape.iter().product()],
    };
    build_tensor(data, &shape)
}

/// [`crate::nn::dropout::Dropout2d`] の forward が使うチャネル単位
/// dropout マスク生成（イシュー #2161）。要素単位で抽選する
/// [`dropout_mask`] と異なり、`shape`（`[N, C, H, W]`）のうち `[N, C]`
/// 分だけ抽選し（RNG 消費は `N * C` 回で `torch.nn.Dropout2d` の
/// feature-noise `[N, C, 1, 1]` と同じ回数）、その値をチャネル全体
/// （`H * W` 要素）へホスト側で展開してから返す。
///
/// **展開が必須の理由**: [`Op::Dropout`] の VJP（`vjp()` 内
/// `Op::Dropout { input, mask }` 分岐）は「`mask` と `input` が同
/// shape」を前提に [`vjp_elementwise_mul`] を呼ぶため、`[N, C, 1, 1]`
/// のままでは forward（`dropout_with_fallback` の `ops.mul` が
/// broadcast する可能性）と backward の shape 契約が食い違う。ここで
/// `[N, C, H, W]` へ展開した contiguous な実体を返すことで、
/// [`crate::var::Var::dropout_with_mask`]（`Dropout` と共有する forward
/// 入口）をそのまま再利用できる。
///
/// `shape` が呼び出し元（[`crate::nn::dropout::Dropout2d::forward`]）で
/// 事前に rank 4 と検査済みであることが前提（本関数はその検査を
/// 繰り返さない）。`p` は呼び出し元が `[0, 1]` の範囲かつ有限であると
/// 検査済みの前提（[`dropout_mask`] と同じ契約）。
pub(crate) fn feature_dropout_mask(shape: &[usize], p: f32) -> Result<Tensor<f32>, AutodiffError> {
    debug_assert_eq!(
        shape.len(),
        4,
        "feature_dropout_mask: shape must be rank 4 (got {shape:?})"
    );
    let n = shape[0];
    let c = shape[1];
    let h = shape[2];
    let w = shape[3];
    let channel_mask = dropout_mask(&[n, c], p)?;
    let channel_data = channel_mask.as_slice().ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "feature_dropout_mask: dropout_mask の結果が contiguous でない（内部不変条件違反）"
                .to_string(),
        )
    })?;
    let hw = h.checked_mul(w).ok_or_else(|| {
        AutodiffError::InvalidArgument(format!(
            "feature_dropout_mask: h ({h}) * w ({w}) overflowed usize"
        ))
    })?;
    let numel = n
        .checked_mul(c)
        .and_then(|nc| nc.checked_mul(hw))
        .ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "feature_dropout_mask: n * c * h * w overflowed usize".to_string(),
            )
        })?;
    let mut data = Vec::with_capacity(numel);
    for &m in channel_data {
        data.extend(std::iter::repeat_n(m, hw));
    }
    Ok(build_tensor(data, shape))
}

/// [`crate::nn::dropout::AlphaDropout`] の forward が使う、ノイズ
/// （マスク）と加算バイアスの同時生成。ATen
/// `aten/src/ATen/native/Dropout.cpp::_dropout_impl` の alpha 分岐と
/// 同じ丸め順序（`a`／`alpha * a`／`alpha * a * p` を `f64` で計算して
/// から**それぞれ 1 回だけ** `f32` へ narrow し、要素ごとの `noise`／
/// `bias` は narrow 済みの `f32` 定数どうしの単純な演算で確定する）を再現する。
///
/// - `noise`（keep 確率 `1 - p`。[`dropout_mask`] と同じ「`u >= p` で keep」規約）は
///   keep 位置で `a`（narrow 済み `f32`）、drop 位置で `0.0`
/// - `bias` は keep 位置で `alpha * a * p`（narrow 済み `f32` そのまま。
///   `(1 - 1) * (alpha * a) + alpha * a * p` が `f32` の加算で厳密に
///   `alpha * a * p` に一致するため追加の丸めは発生しない）、drop 位置
///   で `-(alpha * a) + alpha * a * p`（narrow 済み `f32` 2 値の 1 回の `f32` 加算）
///
/// `p == 1.0` は `a` の分母 `(1 - p)` がゼロになり `a = inf` から
/// `inf * 0 = NaN` が生じるため、呼び出し元（[`crate::nn::dropout::AlphaDropout`]）が
/// 本関数を呼ばずに専用の全ゼロマスク経路（`b` を加えない）へ分岐する契約
/// （本関数はこの特例を扱わない）。`p` は呼び出し元が `[0, 1)` の範囲かつ有限である
/// と検査済みの前提。
pub(crate) fn alpha_dropout_mask_and_bias(
    shape: &[usize],
    p: f32,
) -> Result<(Tensor<f32>, Tensor<f32>), AutodiffError> {
    // SELU 論文由来の固定定数（ATen 実装と同一値）。
    const ALPHA: f64 = 1.7580993408473766;
    let p64 = f64::from(p);
    let a = 1.0 / ((ALPHA * ALPHA * p64 + 1.0) * (1.0 - p64)).sqrt();
    let alpha_a = ALPHA * a;
    let alpha_a_p = alpha_a * p64;
    // ここで 1 回だけ f32 へ narrow する（doc「丸め順序」節）。
    let a_f32 = a as f32;
    let alpha_a_f32 = alpha_a as f32;
    let alpha_a_p_f32 = alpha_a_p as f32;
    let bias_drop = -alpha_a_f32 + alpha_a_p_f32;

    let uniform = fandhe_ai_tensor_core::rng::rand(shape)
        .map_err(AutodiffError::Shape)?
        .contiguous();
    let u = uniform.as_slice().ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "alpha_dropout_mask_and_bias: rng::rand の結果が contiguous でない（内部不変条件違反）"
                .to_string(),
        )
    })?;
    let mut noise = Vec::with_capacity(u.len());
    let mut bias = Vec::with_capacity(u.len());
    for &uv in u {
        if uv >= p {
            noise.push(a_f32);
            bias.push(alpha_a_p_f32);
        } else {
            noise.push(0.0f32);
            bias.push(bias_drop);
        }
    }
    Ok((build_tensor(noise, shape), build_tensor(bias, shape)))
}

/// [`crate::nn::dropout::AlphaDropout::forward_host`]（tape 不要経路）
/// が bias 加算に使う「バックエンド実装 → フォールバック」ヘルパー
/// tape 経路（`Var::add`）が呼ぶ `Op::Add` の VJP・
/// forward と同じ単一 IEEE 加算を `ops.add` → `Unsupported` のときのみ
/// `eval::add` で行う（[`dropout_with_fallback`] と同型。`b` は `y` と
/// 同 shape のため broadcast は不要）。
pub(crate) fn alpha_dropout_bias_add_with_fallback(
    ops: &dyn BackendOps,
    y: &Tensor<f32>,
    b: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.add(y, b) {
        Ok(v) => {
            if v.shape() != y.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: y.shape().to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::add(y, b)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Pad`] の forward（`Var::pad`）・`ZeroPad2d::forward_host`
/// （tape 不要の推論経路）双方が使う「バックエンド実装 →
/// フォールバック」ヘルパー。[`masked_fill_with_fallback`]
/// と同型: `ops.pad` → `Unsupported` のときのみ `eval::pad` へ
/// フォールバックし、それ以外のエラーは伝播する（判定迂回経路を
/// 作らない）。バックエンド実装が返した出力 shape を `out_shape` と
/// 照合し、不一致は `AutodiffError::Backend(BackendError::
/// ShapeMismatch(..))` を返す。
///
/// **確保前上限検査はここで行う**: `out_shape` の総要素数を
/// `rearrange_ops::checked_index_alloc_len`（1 GiB 上限）へ渡し、超過時は実体化・
/// `eval::pad` の失敗しない確保（`vec![value; out_numel]`）に到達する前に `Err` で
/// 拒否する。`eval::pad` 自身は検査せず本関数の検査済みを事前条件とするため、
/// `Var::pad` と `ZeroPad2d::forward_host` のどちらから呼ばれても本関数を唯一の
/// 確保前チェックポイントとすることで、新しい呼び出し元が増えても迂回できない構造にする。
pub(crate) fn pad_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    pads: &[(usize, usize)],
    value: f32,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let out_numel = out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(ShapeError::ElementCountOverflow)
        .map_err(AutodiffError::Shape)?;
    crate::rearrange_ops::checked_index_alloc_len(out_numel)?;

    match ops.pad(input, pads, value) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::pad(input, pads, value, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// Conv2d の im2col（`Var::conv2d` の forward・[`Op::Conv2d`] の VJP
/// 双方の再計算段）が使う「バックエンド実装 → フォールバック」ヘルパー
/// （イシュー #1764・設計 `docs/conv-ops-design.md` §5.3／§6.4）。
/// [`pad_with_fallback`] と同型: `ops.im2col` → `Unsupported` のとき
/// のみ `eval::im2col` へフォールバックし、それ以外のエラーは伝播する
/// （判定迂回経路を作らない）。
pub(crate) fn im2col_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.im2col(input, params) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::im2col(input, params, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Conv2d`] の VJP（d_input＝転置畳み込み）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1764）。
/// [`im2col_with_fallback`] と同型: `ops.col2im` → `Unsupported` の
/// ときのみ `eval::col2im` へフォールバックする。
pub(crate) fn col2im_with_fallback(
    ops: &dyn BackendOps,
    d_col: &Tensor<f32>,
    input_shape: &[usize],
    params: &fandhe_ai_tensor_core::Conv2dParams,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.col2im(d_col, input_shape, params) {
        Ok(v) => {
            if v.shape() != input_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: input_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::col2im(d_col, input_shape, params)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Conv2d`] の d_weight（相関）を `im2col` 済みの `col` から求める
/// 共有ホスト関数（イシュー #3080）。1 階 VJP（本ファイル `vjp` の
/// `Op::Conv2d` 腕）と、`create_graph` の子テープ側（`create_graph.rs` が
/// d_weight ノードの**前方値**として直接登録する。設計 doc §21.1(3)・
/// §22）の単一情報源であり、両者は常に同じ `gemm_batched_fp32_strict`＋
/// N 軸 `f64` 縮約（勾配長軸縮約契約）を通る。
///
/// `g4`: `[N, G, Cout_g, P]`、`col`: `[N, G, K_g, P]`。式・評価順は
/// 抽出前の腕と逐語同一（1 階は bit 同一のまま）。
pub(crate) fn conv2d_dw_from_col(
    ops: &dyn BackendOps,
    g4: &Tensor<f32>,
    col: &Tensor<f32>,
    groups: usize,
    cout_g: usize,
    k_g: usize,
    weight_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let col_t = transpose_last2(col);
    let dw_full = ops
        .gemm_batched_fp32_strict(g4, &col_t)
        .map_err(AutodiffError::Backend)?;
    let dw = reduce_dw_batch_axis_f64(ops, &dw_full, &[groups, cout_g, k_g])?;
    dw.reshape(weight_shape).map_err(AutodiffError::Shape)
}

/// `dw_full`（`[N, ...target_shape]`）の N 軸を `f64` で縮約する。連続なら複製せず直に読み、
/// `reduce_batch_axes_f64` と bit 一致する。shape が想定外なら `reduce_batch_axes_f64` へ委ねる。
fn reduce_dw_batch_axis_f64(
    ops: &dyn BackendOps,
    dw_full: &Tensor<f32>,
    target_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let shape = dw_full.shape();
    if dw_full.numel() == 0 || shape.len() != target_shape.len() + 1 || shape[1..] != *target_shape
    {
        return reduce_batch_axes_f64(dw_full, target_shape);
    }
    let n = shape[0];
    let inner = target_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d));
    let Some(inner) = inner else {
        return reduce_batch_axes_f64(dw_full, target_shape);
    };
    let owned;
    let data: &[f32] = match dw_full.as_slice() {
        Some(s) => s,
        None => {
            owned = dense_vec(dw_full);
            &owned
        }
    };
    let out = ops
        .reduce_leading_axis_f64(data, n, inner)
        .map_err(AutodiffError::Backend)?;
    Ok(build_tensor(out, target_shape))
}

/// [`Op::ConvTranspose2d`] の d_weight を求める共有ホスト関数（イシュー
/// #3080。[`conv2d_dw_from_col`] と同じ位置づけ）。`x4`:
/// `[N, G, Cin_g, H·W]`、`col_g`: 上流 `g` の im2col `[N, G, K_g, H·W]`。
pub(crate) fn conv_transpose2d_dw_from_col(
    ops: &dyn BackendOps,
    x4: &Tensor<f32>,
    col_g: &Tensor<f32>,
    groups: usize,
    cin_g: usize,
    k_g: usize,
    weight_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let col_g_t = transpose_last2(col_g);
    let dw_full = ops
        .gemm_batched_fp32_strict(x4, &col_g_t)
        .map_err(AutodiffError::Backend)?;
    let dw = reduce_batch_axes_f64(&dw_full, &[groups, cin_g, k_g])?;
    dw.reshape(weight_shape).map_err(AutodiffError::Shape)
}

/// [`Op::Conv3d`] の d_weight（相関）を `im2col3d` 済みの `col` から求める共有ホスト関数
/// （イシュー #3797。[`conv2d_dw_from_col`] の 3D 版）。1 階 VJP（`vjp` の `Op::Conv3d` 腕）と
/// `create_graph/conv3d.rs`（d_weight ノードの前方値）の単一情報源。
///
/// `g5`: `[N, G, Cout_g, P]`、`col`: `[N, G, K_g, P]`。式・評価順は抽出前の腕と逐語同一
/// （1 階は bit 同一のまま）。
pub(crate) fn conv3d_dw_from_col(
    ops: &dyn BackendOps,
    g5: &Tensor<f32>,
    col: &Tensor<f32>,
    groups: usize,
    cout_g: usize,
    k_g: usize,
    weight_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let col_t = transpose_last2(col);
    let dw_full = ops
        .gemm_batched_fp32_strict(g5, &col_t)
        .map_err(AutodiffError::Backend)?;
    let dw = reduce_batch_axes_f64(&dw_full, &[groups, cout_g, k_g])?;
    dw.reshape(weight_shape).map_err(AutodiffError::Shape)
}

/// [`Op::ConvTranspose3d`] の d_weight を求める共有ホスト関数（イシュー #3797。
/// [`conv_transpose2d_dw_from_col`] の 3D 版）。`x5`: `[N, G, Cin_g, D·H·W]`、`col_g`: 上流 `g` の
/// im2col3d `[N, G, K_g, D·H·W]`。
pub(crate) fn conv_transpose3d_dw_from_col(
    ops: &dyn BackendOps,
    x5: &Tensor<f32>,
    col_g: &Tensor<f32>,
    groups: usize,
    cin_g: usize,
    k_g: usize,
    weight_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let col_g_t = transpose_last2(col_g);
    let dw_full = ops
        .gemm_batched_fp32_strict(x5, &col_g_t)
        .map_err(AutodiffError::Backend)?;
    let dw = reduce_batch_axes_f64(&dw_full, &[groups, cin_g, k_g])?;
    dw.reshape(weight_shape).map_err(AutodiffError::Shape)
}

/// [`Op::Unfold3d`] の出力 shape `[N, C·kvol, P]`（groups = 1 の im2col3d shape `[N, 1, K, P]` を
/// 平坦化したもの）。rank・窓数・確保サイズの検査は `im2col3d_out_shape` に委ね、契約違反は
/// `AutodiffError::Backward` へ変換する。
pub(crate) fn unfold3d_out_shape(
    input_shape: &[usize],
    params: &fandhe_ai_tensor_core::Conv3dParams,
) -> Result<Vec<usize>, AutodiffError> {
    let s = fandhe_ai_tensor_core::im2col3d_out_shape(input_shape, params).map_err(|e| {
        AutodiffError::Backward(format!(
            "unfold3d: shape {input_shape:?} が params と整合しない（{e:?}。契約違反）"
        ))
    })?;
    if s.len() != 4 || s[1] != 1 {
        return Err(AutodiffError::Backward(format!(
            "unfold3d: groups = 1 の im2col3d shape が想定外: {s:?}（契約違反）"
        )));
    }
    Ok(vec![s[0], s[2], s[3]])
}

/// [`Op::ConvTranspose2d`] の forward（`Var::conv_transpose2d`）が使う
/// 段階的合成ヘルパー（イシュー #2067・設計 `docs/conv-ops-design.md`
/// §15）。
///
/// 「転置畳み込みは通常畳み込みの随伴」という関係（設計 doc §15）に
/// 基づき、`weight` を「仮想 conv2d」の重み `[Cout_conv = Cin,
/// Cin_conv/G = Cout_g, kH, kW]` とみなして GEMM＋col2im で計算する:
///
/// ```text
/// w_mat = weight.reshape([G, Cin_g, K_g])            // K_g = Cout_g·kH·kW
/// x4    = input.reshape([N, G, Cin_g, H·W])
/// d_col = ops.gemm_batched(transpose_last2(w_mat), x4)  // [N, G, K_g, H·W]（常にバックエンド）
/// out   = col2im_with_fallback(ops, d_col, out_shape, params)
/// out  += bias.reshape([1, Cout, 1, 1])                 // ops.add
/// ```
///
/// **`col2im_with_fallback` の `input_shape` 引数には「転置畳み込みの
/// 出力 shape」（`out_shape`）を渡す**——`col2im` の "input" は仮想
/// conv2d の入力（＝転置畳み込みの出力）を指すため、`Var::conv2d` の
/// `conv2d_with_fallback` に慣れた読み手ほど誤読しやすい（設計 doc
/// §15 実装ステップ 3 のコメント指示）。
///
/// GEMM は常に `ops.gemm_batched`（[`conv2d_with_fallback`] と同じく
/// ホストフォールバックなし。forward は CUDA TF32 opt-in に追従する）。
/// `ops.col2im` は `Unsupported` のときのみ `eval::col2im` へ
/// フォールバックする（判定迂回経路を作らない）。
pub(crate) fn conv_transpose2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let in_shape = input.shape().to_vec();
    let weight_shape = weight.shape().to_vec();
    let groups = params.groups();
    let cin = in_shape[1];
    let cin_g = cin / groups.max(1);
    let cout_g = weight_shape[1];
    let cout = out_shape[1];
    let k_g = cout_g
        .checked_mul(weight_shape[2])
        .and_then(|v| v.checked_mul(weight_shape[3]))
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
    let hw = in_shape[2]
        .checked_mul(in_shape[3])
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

    let w_mat = weight
        .contiguous()
        .reshape(&[groups, cin_g, k_g])
        .map_err(AutodiffError::Shape)?;
    let x4 = input
        .contiguous()
        .reshape(&[in_shape[0], groups, cin_g, hw])
        .map_err(AutodiffError::Shape)?;
    let w_mat_t = transpose_last2(&w_mat);
    let d_col = ops
        .gemm_batched(&w_mat_t, &x4)
        .map_err(AutodiffError::Backend)?;
    let out_no_bias = col2im_with_fallback(ops, &d_col, out_shape, params)?;

    match bias {
        Some(b) => {
            let bias_reshaped = b
                .contiguous()
                .reshape(&[1, cout, 1, 1])
                .map_err(AutodiffError::Shape)?;
            let out = ops
                .add(&out_no_bias, &bias_reshaped)
                .map_err(AutodiffError::Backend)?;
            if out.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(out)
        }
        None => Ok(out_no_bias),
    }
}

/// `Op::BatchNorm` train モードの forward（`Var::batch_norm_with_
/// batch_stats`／`nn::BatchNorm1d`／`BatchNorm2d::forward_host`）が
/// 共有する「バックエンド → `Unsupported` のときのみホスト参照実装」
/// ヘルパー（[`conv2d_with_fallback`] と同型。イシュー #1732・親
/// #1608）。`Var` メソッドと `Module::forward_host` の両方が本関数を
/// 呼ぶことで、tape 経路／tape 不要経路の bit 一致を構造的に担保する。
///
/// **契約**: `x` は `[n, c, spatial]` 相当（`fandhe_ai_tensor_core::
/// batch_norm_layout` が導出済み）。`weight`／`bias` を渡す場合は
/// shape `[c]` を要求する（呼び出し元が事前検査済み）。戻り値
/// [`BatchNormTrainOutput::output`] の shape は `x` と恒等・
/// `batch_mean`／`batch_var` は shape `[c]`（バックエンド実装の契約
/// 検証。実装バグの黙認防止。`.claude/rules/security.md` A08）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_train_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    weight: Option<&Tensor<f32>>,
    bias: Option<&Tensor<f32>>,
    eps: f32,
    n: usize,
    c: usize,
    spatial: usize,
) -> Result<BatchNormTrainOutput, AutodiffError> {
    match ops.batch_norm_train(x, weight, bias, eps) {
        Ok(v) => {
            if v.output.shape() != x.shape()
                || v.batch_mean.shape() != [c]
                || v.batch_var.shape() != [c]
            {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.output.shape().to_vec(),
                        rhs: x.shape().to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            let w_dense = weight.map(eval::dense_vec);
            let b_dense = bias.map(eval::dense_vec);
            let (output, batch_mean, batch_var) = eval::batch_norm_train_channels(
                x,
                w_dense.as_deref(),
                b_dense.as_deref(),
                eps,
                n,
                c,
                spatial,
            );
            Ok(BatchNormTrainOutput {
                output,
                batch_mean: build_tensor(batch_mean, &[c]),
                batch_var: build_tensor(batch_var, &[c]),
            })
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// `Op::BatchNorm` eval モードの forward（`Var::batch_norm_infer`／
/// `Module::forward_host`）が共有するフォールバックヘルパー
/// （[`batch_norm_train_with_fallback`] の eval 版）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_infer_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    mean: &Tensor<f32>,
    var: &Tensor<f32>,
    weight: Option<&Tensor<f32>>,
    bias: Option<&Tensor<f32>>,
    eps: f32,
    n: usize,
    c: usize,
    spatial: usize,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.batch_norm_infer(x, mean, var, weight, bias, eps) {
        Ok(v) => {
            if v.shape() != x.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: x.shape().to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            let mean_dense = eval::dense_vec(mean);
            let var_dense = eval::dense_vec(var);
            let w_dense = weight.map(eval::dense_vec);
            let b_dense = bias.map(eval::dense_vec);
            Ok(eval::batch_norm_infer_channels(
                x,
                &mean_dense,
                &var_dense,
                w_dense.as_deref(),
                b_dense.as_deref(),
                eps,
                n,
                c,
                spatial,
            ))
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Conv2d`] の forward（`Var::conv2d`）が使う段階的合成ヘルパー
/// （イシュー #1764・設計 `docs/conv-ops-design.md` §5.3）。
///
/// 段階: ①`ops.conv2d`（override フック。`Unsupported` のときのみ次段
/// へ）→ ②[`im2col_with_fallback`]（`ops.im2col` → `Unsupported` の
/// ときのみ `eval::im2col`）→ ③**`ops.gemm_batched`（常にバックエンド。
/// ホストフォールバックなし）** → ④`ops.add`（bias。`[Cout]` を
/// `[1, Cout, 1, 1]` へ reshape してから加算し、右詰め broadcast による
/// `Wout` 軸誤加算を回避する。設計 doc §5.2「実装上の注意」）。
///
/// **N チャンク分割（設計 doc §10）は本実装では行わない**（forward は
/// per-sample GEMM の独立性によりチャンク分割数に依らず bit 同一と
/// 設計されており、正しさには影響しない純粋なピークメモリ削減の最適化
/// のため。大規模入力でのメモリ上限は out-of-scope-tracking.md に従い
/// 別 issue で追跡する）。
pub(crate) fn conv2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    conv2d_with_fallback_keep_col(ops, input, weight, bias, params, out_shape).map(|(v, _)| v)
}

/// [`conv2d_with_fallback`] に加え、合成経路で作った im2col 結果を返す
/// （イシュー #4898）。`ops.conv2d` が値を返したときは col が無いので `None`。
pub(crate) fn conv2d_with_fallback_keep_col(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &fandhe_ai_tensor_core::Conv2dParams,
    out_shape: &[usize],
) -> Result<(Tensor<f32>, Option<Tensor<f32>>), AutodiffError> {
    match ops.conv2d(input, weight, bias, params) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            return Ok((v, None));
        }
        Err(BackendError::Unsupported(_)) => {}
        Err(other) => return Err(AutodiffError::Backend(other)),
    }

    let im2col_shape = fandhe_ai_tensor_core::im2col_out_shape(input.shape(), params)
        .map_err(AutodiffError::Shape)?;
    let col = im2col_with_fallback(ops, input, params, &im2col_shape)?;

    let groups = im2col_shape[1];
    let k_g = im2col_shape[2];
    let weight_shape = weight.shape().to_vec();
    let cout = weight_shape[0];
    let cout_g = cout / groups.max(1);
    let w_mat = weight
        .contiguous()
        .reshape(&[groups, cout_g, k_g])
        .map_err(AutodiffError::Shape)?;
    // gemm_batched の既定合成（`backend_ops.rs::default_gemm_batched`）
    // はバッチ shape `[G]`（w_mat）と `[N, G]`（col）を NumPy 互換
    // broadcast し `[N, G, Cout_g, P]` を返す（設計 doc §5.3「常に
    // バックエンド GEMM。ホストフォールバックなし」）。
    let out_mat = ops
        .gemm_batched(&w_mat, &col)
        .map_err(AutodiffError::Backend)?;
    let out_no_bias = out_mat.reshape(out_shape).map_err(AutodiffError::Shape)?;

    match bias {
        Some(b) => {
            let bias_reshaped = b
                .contiguous()
                .reshape(&[1, cout, 1, 1])
                .map_err(AutodiffError::Shape)?;
            let out = ops
                .add(&out_no_bias, &bias_reshaped)
                .map_err(AutodiffError::Backend)?;
            if out.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok((out, Some(col)))
        }
        None => Ok((out_no_bias, Some(col))),
    }
}

/// Conv3d の im2col（`conv3d_ops::conv3d` の forward・[`Op::Conv3d`] の
/// VJP 双方の再計算段）が使う「バックエンド実装 → フォールバック」
/// ヘルパー（イシュー #2158・[`im2col_with_fallback`] の空間 3 軸
/// 一般化）。`ops.im2col3d` → `Unsupported` のときのみ `eval::im2col3d`
/// へフォールバックし、それ以外のエラーは伝播する（判定迂回経路を
/// 作らない）。
pub(crate) fn im2col3d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    params: &fandhe_ai_tensor_core::Conv3dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.im2col3d(input, params) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::im2col3d(input, params, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Conv3d`] の VJP（d_input＝転置畳み込み）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #2158・
/// [`col2im_with_fallback`] の空間 3 軸一般化）。`ops.col2im3d` →
/// `Unsupported` のときのみ `eval::col2im3d` へフォールバックする。
pub(crate) fn col2im3d_with_fallback(
    ops: &dyn BackendOps,
    d_col: &Tensor<f32>,
    input_shape: &[usize],
    params: &fandhe_ai_tensor_core::Conv3dParams,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.col2im3d(d_col, input_shape, params) {
        Ok(v) => {
            if v.shape() != input_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: input_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::col2im3d(d_col, input_shape, params)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Conv3d`] の forward（`conv3d_ops::conv3d`）が使う段階的合成
/// ヘルパー（イシュー #2158・[`conv2d_with_fallback`] の空間 3 軸
/// 一般化。設計 `docs/conv-ops-design.md` §16）。
///
/// 段階: ①`ops.conv3d`（override フック。`Unsupported` のときのみ次段
/// へ）→ ②[`im2col3d_with_fallback`] → ③`ops.gemm_batched`（常に
/// バックエンド。ホストフォールバックなし）→ ④`ops.add`（bias。
/// `[Cout]` を `[1, Cout, 1, 1, 1]` へ reshape してから加算し、右詰め
/// broadcast による `Wout` 軸誤加算を回避する。[`conv2d_with_fallback`]
/// と同じ罠回避）。
pub(crate) fn conv3d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &fandhe_ai_tensor_core::Conv3dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.conv3d(input, weight, bias, params) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            return Ok(v);
        }
        Err(BackendError::Unsupported(_)) => {}
        Err(other) => return Err(AutodiffError::Backend(other)),
    }

    let im2col_shape = fandhe_ai_tensor_core::im2col3d_out_shape(input.shape(), params)
        .map_err(AutodiffError::Shape)?;
    let col = im2col3d_with_fallback(ops, input, params, &im2col_shape)?;

    let groups = im2col_shape[1];
    let k_g = im2col_shape[2];
    let weight_shape = weight.shape().to_vec();
    let cout = weight_shape[0];
    let cout_g = cout / groups.max(1);
    let w_mat = weight
        .contiguous()
        .reshape(&[groups, cout_g, k_g])
        .map_err(AutodiffError::Shape)?;
    let out_mat = ops
        .gemm_batched(&w_mat, &col)
        .map_err(AutodiffError::Backend)?;
    let out_no_bias = out_mat.reshape(out_shape).map_err(AutodiffError::Shape)?;

    match bias {
        Some(b) => {
            let bias_reshaped = b
                .contiguous()
                .reshape(&[1, cout, 1, 1, 1])
                .map_err(AutodiffError::Shape)?;
            let out = ops
                .add(&out_no_bias, &bias_reshaped)
                .map_err(AutodiffError::Backend)?;
            if out.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(out)
        }
        None => Ok(out_no_bias),
    }
}

/// [`Op::Gather`] の forward（`Var::gather`／`Var::index_select` 経由）
/// および [`Op::Gather`] の VJP（`Op::Scatter { reduce: Add }` を
/// 経由せず直接 [`Op::Gather`] を再利用する `d_src` 計算）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1776）。
/// [`where_cond_with_fallback`] と同型: `ops.gather` →
/// `Unsupported` のときのみ `eval::gather` へフォールバックし、
/// それ以外のエラーは伝播する（判定迂回経路を作らない）。バックエンド
/// 実装が返した出力 shape を `out_shape` と照合し、不一致は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を返す。
pub(crate) fn gather_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: usize,
    index: &Tensor<i32>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.gather(input, dim, index) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::gather(input, dim, index, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Scatter`] の forward（`Var::scatter`／`scatter_add` 経由）
/// および [`Op::Gather`] の VJP（`d_input` 計算）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1776）。
/// [`gather_with_fallback`] と同型: `ops.scatter` → `Unsupported` の
/// ときのみ `eval::scatter`（[`ScatterReduce`] の決定的集約契約に
/// 厳密に従う）へフォールバックする。
pub(crate) fn scatter_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: usize,
    index: &Tensor<i32>,
    src: &Tensor<f32>,
    reduce: ScatterReduce,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.scatter(input, dim, index, src, reduce) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::scatter(input, dim, index, src, reduce)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Embedding`] の順伝播本体（#4897）。`ids`（1 次元）があれば `ops.embedding_forward` を試し、
/// `Unsupported` のとき、または `ids` が `None` のときだけ `gather_with_fallback` へ落とす。
/// それ以外のエラーは伝播し、返った形が `out_shape` と違えば `ShapeMismatch`。
pub(crate) fn embedding_forward_with_fallback(
    ops: &dyn BackendOps,
    weight: &Tensor<f32>,
    ids: Option<&Tensor<i32>>,
    index_nd: &Tensor<i32>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let Some(ids) = ids else {
        return gather_with_fallback(ops, weight, 0, index_nd, out_shape);
    };
    match ops.embedding_forward(weight, ids) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            gather_with_fallback(ops, weight, 0, index_nd, out_shape)
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Embedding`] の VJP 本体（#4837）。`ops.embedding_backward` を試し、`Unsupported` のときだけ
/// `zeros` → `scatter_with_fallback` → `with_row_zeroed` の汎用経路へ落とす。それ以外のエラーは伝播し、
/// 返った形が `weight_shape` と違えば `ShapeMismatch`。
fn embedding_backward_with_fallback(
    ops: &dyn BackendOps,
    index: &Tensor<i32>,
    upstream: &Tensor<f32>,
    weight_shape: &[usize],
    padding_idx: Option<usize>,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.embedding_backward(index, upstream, weight_shape[0], padding_idx) {
        Ok(v) => {
            if v.shape() != weight_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: weight_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            let zeros = Tensor::zeros(weight_shape).map_err(AutodiffError::Shape)?;
            let scattered = scatter_with_fallback(
                ops,
                &zeros,
                0,
                index,
                upstream,
                ScatterReduce::Add,
                weight_shape,
            )?;
            match padding_idx {
                Some(p) => with_row_zeroed(&scattered, p, weight_shape[1]),
                None => Ok(scattered),
            }
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Embedding`] の VJP（`padding_idx` 行のゼロ上書き）が使う
/// ヘルパー（イシュー #1604）。`Tensor<f32>` に可変スライス API が
/// ないため、`host_slice()`（strided／owned のいずれでも密な `Vec`
/// を返す）で値を取り出し、行 `row`（`[row*cols, (row+1)*cols)` の
/// 半開区間。`row < t.shape()[0]` は呼び出し元（`vjp` の
/// `Op::Embedding` 分岐）が forward 時点で検証済みの `padding_idx`
/// をそのまま渡す契約——`Var::embedding` の入口検査を `.claude/
/// rules/coding-rust.md` の「境界検査を省略しない」方針に従い
/// 再度ここで信頼する）を 0.0 で上書きしてから新しい `Tensor` を
/// 構築して返す。
fn with_row_zeroed(t: &Tensor<f32>, row: usize, cols: usize) -> Result<Tensor<f32>, AutodiffError> {
    let mut data = t.host_slice().into_owned();
    let start = row * cols;
    let end = start + cols;
    for v in &mut data[start..end] {
        *v = 0.0;
    }
    Tensor::new(data, t.shape()).map_err(AutodiffError::Shape)
}

/// [`Op::Sort`] の forward（`Var::sort`／`argsort` 経由）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1733）。
/// [`gather_with_fallback`] と同型: `ops.sort` → `Unsupported` の
/// ときのみ `eval::sort`（[`fandhe_ai_tensor_core::BackendOps::sort`]
/// の順序契約に厳密に従う）へフォールバックし、それ以外のエラーは
/// 伝播する（判定迂回経路を作らない）。バックエンド実装が返した
/// `values`／`index` の shape を `out_shape` と照合し、不一致は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を返す。
pub(crate) fn sort_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: usize,
    descending: bool,
    out_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<i32>), AutodiffError> {
    match ops.sort(input, dim, descending) {
        Ok((values, index)) => {
            if values.shape() != out_shape || index.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: values.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok((values, index))
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::sort(input, dim, descending)?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Topk`] の forward（`Var::topk` 経由）が使う「バックエンド
/// 実装 → フォールバック」ヘルパー（イシュー #1733）。
/// [`sort_with_fallback`] と同型: `ops.topk` → `Unsupported` の
/// ときのみ `eval::topk` へフォールバックする。
pub(crate) fn topk_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: usize,
    k: usize,
    largest: bool,
    out_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<i32>), AutodiffError> {
    match ops.topk(input, dim, k, largest) {
        Ok((values, index)) => {
            if values.shape() != out_shape || index.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: values.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok((values, index))
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::topk(input, dim, k, largest, out_shape)?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::MaxPool2d`] の forward（`Var::max_pool2d` 経由）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1728）。
/// [`topk_with_fallback`] と同型: `ops.max_pool2d` → `Unsupported`
/// のときのみ `eval::max_pool2d` へフォールバックし、それ以外の
/// エラーは伝播する（判定迂回経路を作らない）。
pub(crate) fn max_pool2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    params: &Pool2dParams,
    out_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<i32>), AutodiffError> {
    match ops.max_pool2d(input, params) {
        Ok((values, index)) => {
            if values.shape() != out_shape || index.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: values.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok((values, index))
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::max_pool2d(input, params, out_shape)?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::AvgPool2d`] の forward（`Var::avg_pool2d` 経由）が使う
/// 「バックエンド実装 → フォールバック」ヘルパー（イシュー #1728）。
/// [`max_pool2d_with_fallback`] と同型。
pub(crate) fn avg_pool2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    params: &Pool2dParams,
    count_include_pad: bool,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.avg_pool2d(input, params, count_include_pad) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::avg_pool2d(
            input,
            params,
            count_include_pad,
            out_shape,
        )?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::AdaptiveAvgPool2d`] の forward（`Var::adaptive_avg_pool2d`
/// 経由）が使う「バックエンド実装 → フォールバック」ヘルパー
/// （イシュー #1728）。[`max_pool2d_with_fallback`] と同型。
pub(crate) fn adaptive_avg_pool2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    output_size: [usize; 2],
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.adaptive_avg_pool2d(input, output_size) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::adaptive_avg_pool2d(input, out_shape)?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// `adaptive_max_pool_ops::adaptive_max_pool2d`（内部クレート限定。
/// イシュー #2160）が使う「バックエンド実装 → フォールバック」
/// ヘルパー。[`max_pool2d_with_fallback`] と同型: `ops.
/// adaptive_max_pool2d` → `Unsupported` のときのみ `eval::
/// adaptive_max_pool2d` へフォールバックし、他のエラーは伝播する
/// （判定迂回経路を作らない）。
///
/// 呼び出し元（tape 経路の `adaptive_max_pool_ops`・host 経路の
/// `nn::module::Module::forward_host`）は既にこの検査を経由済みだが、
/// 本関数はバックエンド dispatch（CPU 以外の GPU バックエンドが将来
/// `adaptive_max_pool2d` を実装した場合を含む）とホストフォールバック
/// の唯一の合流点であるため、ここでも同じ `H·W <= i32::MAX` 検査を
/// 独立に行う（`AutodiffError::Shape` へ正規化し、CPU バックエンド
/// dispatch が返す `AutodiffError::Backend(ShapeMismatch(
/// IndexRangeOverflow))` とエラー variant を揃える）。
pub(crate) fn adaptive_max_pool2d_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    output_size: [usize; 2],
    out_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<i32>), AutodiffError> {
    let in_shape = input.shape();
    crate::adaptive_max_pool_ops::check_max_index_range(
        in_shape.get(2).copied().unwrap_or(0),
        in_shape.get(3).copied().unwrap_or(0),
    )?;
    match ops.adaptive_max_pool2d(input, output_size) {
        Ok((values, index)) => {
            if values.shape() != out_shape || index.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: values.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok((values, index))
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::adaptive_max_pool2d(input, out_shape)?),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// 縮約対象の要素数が 0 か（`min`／`argmax`／`argmin` は単位元を
/// 持たないためエラーとする対象。`backend-cpu::reduction::max`
/// の空縮約判定と同じ「`axis_len == 0` かつ `total_out > 0`」規則を
/// ホストフォールバック側でも再現する。イシュー #1720）。
fn is_empty_reduction(shape: &[usize], dim: Option<usize>) -> bool {
    match dim {
        None => shape.iter().product::<usize>() == 0,
        Some(axis) => {
            let axis_len = shape.get(axis).copied().unwrap_or(0);
            let total_out: usize = shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != axis)
                .map(|(_, &d)| d)
                .product();
            axis_len == 0 && total_out > 0
        }
    }
}

/// [`Op::Min`] の forward（`Var::min` 経由）が使う「バックエンド実装
/// → フォールバック」ヘルパー（イシュー #1720）。[`sort_with_fallback`]
/// と同型: `ops.min` → `Unsupported` のときのみ空縮約を検査してから
/// `eval::min` へフォールバックし、それ以外のエラーは伝播する
/// （判定迂回経路を作らない）。空縮約は
/// `AutodiffError::InvalidArgument` を返す（`min` は単位元を持たない
/// ため。`backend-cpu::reduction::min` の `EmptyReduction` と同じ
/// 方針をホスト経路でも守る）。
pub(crate) fn min_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.min(input, dim) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            if is_empty_reduction(input.shape(), dim) {
                return Err(AutodiffError::InvalidArgument(
                    "min: cannot compute min of an empty reduction".into(),
                ));
            }
            Ok(eval::min(input, dim, out_shape))
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Var::argmax`]／[`Var::argmin`] のどちらを計算するかを区別する
/// （イシュー #1720）。`ops.argmax`／`argmin`・`eval::argmax`／`argmin`
/// のどちらを呼ぶかを [`argext_with_fallback`] が切り替える。
pub(crate) enum ArgExtremum {
    Max,
    Min,
}

/// [`Op::Sort`]／[`Op::Topk`] と異なり `argmax`／`argmin` は非微分
/// 演算（テープにノードを追加しない）のため対応する `Op` variant を
/// 持たない。[`sort_with_fallback`] と同型の「バックエンド実装 →
/// フォールバック」ヘルパー（イシュー #1720）で、`kind` に応じて
/// `ops.argmax`／`argmin` → `Unsupported` のときのみ空縮約を検査して
/// から `eval::argmax`／`argmin` へフォールバックする。`Unsupported`
/// 以外のエラー（`CudaUnavailable`・`ShapeMismatch` 等）はそのまま
/// `Err` として伝播し、ここではホストへ落とさない（判定迂回経路を
/// 作らない。`.claude/rules/security.md` A08）。CUDA は
/// イシュー #1948 でネイティブカーネルを実装済み（`CudaBackendOps::
/// argmax`／`argmin`）で、`Unsupported` を返すのはカーネル引数 `int`
/// 上限（`i32::MAX`）を超える巨大テンソル（`CudaError::
/// ArgReduceSizeLimitExceeded`）のときに限る。それ以外の理由（driver
/// 不在等）は `CudaUnavailable`／`KernelLaunchFailed` 等として伝播し
/// 本フォールバックは発火しない。Metal はイシュー #1951 でネイティブ
/// カーネル（`MetalBackendOps::argmax`／`argmin`）を実装済みのため、
/// CUDA と同様に通常経路では `Unsupported` を返さない。
pub(crate) fn argext_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_shape: &[usize],
    kind: ArgExtremum,
) -> Result<Tensor<i32>, AutodiffError> {
    let backend_result = match kind {
        ArgExtremum::Max => ops.argmax(input, dim),
        ArgExtremum::Min => ops.argmin(input, dim),
    };
    match backend_result {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => {
            if is_empty_reduction(input.shape(), dim) {
                let op_name = match kind {
                    ArgExtremum::Max => "argmax",
                    ArgExtremum::Min => "argmin",
                };
                return Err(AutodiffError::InvalidArgument(format!(
                    "{op_name}: cannot compute {op_name} of an empty reduction"
                )));
            }
            let result = match kind {
                ArgExtremum::Max => eval::argmax(input, dim, out_shape),
                ArgExtremum::Min => eval::argmin(input, dim, out_shape),
            };
            Ok(result?)
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::OneHot`] の forward（`Var::one_hot` 経由）が使う「バックエンド
/// 実装 → フォールバック」ヘルパー（イシュー #1755）。[`gather_with_
/// fallback`] と同型: `ops.one_hot` → `Unsupported` のときのみ
/// `eval::one_hot` へフォールバックし、それ以外のエラーは伝播する
/// （判定迂回経路を作らない。`.claude/rules/security.md` A08）。
pub(crate) fn one_hot_with_fallback(
    ops: &dyn BackendOps,
    index: &Tensor<i32>,
    num_classes: usize,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.one_hot(index, num_classes) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => Ok(eval::one_hot(index, num_classes, out_shape)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Var::unique`] が使う「バックエンド実装 → フォールバック」ヘルパー
/// （イシュー #1734）。[`gather_with_fallback`] と同型: `ops.unique` →
/// `Unsupported` のときのみ `eval::unique` へフォールバックし、それ
/// 以外のエラーは伝播する（判定迂回経路を作らない）。バックエンドが
/// 返した出力に [`BackendOps::unique`] doc の出力不変条件（rank 1・
/// `len <= numel`・totalOrder で非減少・隣接に `==` な要素がない）を
/// 事後検査し、違反は shape 自体の不正（rank／len）は
/// `AutodiffError::Backend(BackendError::ShapeMismatch(..))`、順序の
/// 不正（totalOrder 非減少・隣接重複なし）は
/// `AutodiffError::InvalidArgument(..)` として区別して拒否する
/// （両者は異なる契約違反であり同一 variant では誤解を招くため）。
/// 3 バックエンド実装が独立に契約を守っているかを
/// 呼び出し元でも検証する二重検査方針（`.claude/rules/security.md`
/// A08）。
pub(crate) fn unique_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, AutodiffError> {
    // `x.numel()`（内部で無検査の `.iter().product()` を使い
    // `overflow-checks` 有効ビルドで panic しうる）・`ops.unique`
    // （バックエンド実装が内部で `numel()`/`contiguous()` を呼ぶ）を
    // 呼ぶ前に要素数積のオーバーフローを検査する（`transpose` 済みの
    // 非 contiguous view
    // （例: `[0, 2, usize::MAX]` → `transpose(0, 2)` → `[usize::MAX,
    // 2, 0]`）は `Tensor::new`/`transpose` 単体では要素数積を
    // 再検査しないため到達しうる。`Var::broadcast_to` と同じ自前
    // `checked_mul` 実装。`tensor-core` は `checked_numel` を非公開に
    // している）。
    if x.shape()
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .is_none()
    {
        return Err(AutodiffError::Shape(ShapeError::ElementCountOverflow));
    }
    let numel = x.numel();
    let v = match ops.unique(x) {
        Ok(v) => v,
        Err(BackendError::Unsupported(_)) => eval::unique(x),
        Err(other) => return Err(AutodiffError::Backend(other)),
    };
    validate_unique_output(&v, numel)?;
    Ok(v)
}

/// [`unique_with_fallback`] の出力不変条件検査（[`BackendOps::unique`]
/// doc の契約を正とする）。rank 1・`len <= numel` に加え、隣接ペアが
/// totalOrder で非減少（`Ordering::Greater` でない）かつ `==` でない
/// （NaN は `total_cmp` で `Equal` と判定されても IEEE `==` では
/// `false` になりうるため両者を併用する。「厳密増加」ではなく
/// 「非減少 ＋ 隣接 `==` なし」が正しい述語である点に注意——同一 bit の
/// NaN が隣接して現れうる）ことを検査する。
fn validate_unique_output(v: &Tensor<f32>, numel: usize) -> Result<(), AutodiffError> {
    // shape 違反（rank != 1 または len > numel）は真に shape の契約
    // 違反のため `ShapeMismatch` のまま報告する。一方 totalOrder 順序
    // 違反（rank・len 自体は正しいのに非減少でない／隣接 `==` が
    // 混入した）は shape 不一致ではないため `ShapeMismatch` を流用
    // すると誤解を招く。`AutodiffError::InvalidArgument`
    // （`error.rs` doc: 既存 `ShapeError` variant に意味的に適合しない
    // 契約違反の集約先）で区別して報告する。
    if v.shape().len() != 1 || v.shape()[0] > numel {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            ShapeError::ShapeMismatch {
                lhs: v.shape().to_vec(),
                rhs: vec![numel],
            },
        )));
    }
    let data = dense_vec(v);
    let order_ok = data.windows(2).all(|w| {
        let (a, b) = (w[0], w[1]);
        a.total_cmp(&b) != std::cmp::Ordering::Greater && a != b
    });
    if order_ok {
        Ok(())
    } else {
        Err(AutodiffError::InvalidArgument(format!(
            "BackendOps::unique の出力が totalOrder で非減少・隣接 `==` \
             なしという不変条件に違反している（shape={:?}）",
            v.shape()
        )))
    }
}

/// [`crate::topk_unique_ops::unique_with_options`]・[`crate::
/// topk_unique_ops::unique_consecutive`] が使う「バックエンド実装 →
/// フォールバック」ヘルパー。
/// [`unique_with_fallback`] と同型の 2 段構成: `ops.unique_ext` →
/// `Unsupported` のときのみ `eval::unique_ext` へフォールバックし、
/// それ以外のエラーは伝播する（判定迂回経路を作らない）。
///
/// **事前条件（呼び出し元が満たす）**: `x.shape()` の要素数積の
/// `usize` オーバーフロー検査、および対象要素数（`dim=None` なら
/// `numel`・`dim=Some(d)` なら `shape[d]`）が `i32::MAX` を超えない
/// ことの検査は、呼び出し元（`topk_unique_ops` の確保前検査ヘルパー）
/// が済ませている（`.claude/rules/security.md` A03。確保前検査を迂回する
/// 分岐を作らない）。
///
/// バックエンドが返した出力へ、[`fandhe_ai_tensor_core::BackendOps::
/// unique_ext`] doc の出力不変条件を事後検査する（3 バックエンドが独立に契約を
/// 守っているかを呼び出し元でも検証する二重検査方針。`.claude/rules/
/// security.md` A08）: (1) `values` の rank が `dim=None` なら 1・`dim=Some(d)` なら
/// 入力と同ランクで `dim` 軸以外が一致、(2) `inverse` の shape が `dim=None` なら
/// 入力 shape と同一・`dim=Some(d)` なら `[shape[d]]`、(3) `counts` の shape が
/// `[m]`（`m = values` の `dim` 軸長）、(4) `counts` の総和が対象要素数に一致、
/// (5) `inverse` の値域が `[0, m)`。
pub(crate) fn unique_ext_with_fallback(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    dim: Option<usize>,
    consecutive: bool,
) -> Result<UniqueExtOutput, AutodiffError> {
    let in_shape = x.shape().to_vec();
    let target_len = match dim {
        None => in_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?,
        Some(d) => in_shape[d],
    };
    let out = match ops.unique_ext(x, dim, consecutive) {
        Ok(out) => out,
        Err(BackendError::Unsupported(_)) => eval::unique_ext(x, dim, consecutive),
        Err(other) => return Err(AutodiffError::Backend(other)),
    };
    validate_unique_ext_output(&out, &in_shape, dim, target_len)?;
    Ok(out)
}

/// [`unique_ext_with_fallback`] の出力不変条件検査。違反は
/// [`validate_unique_output`] と同じ区別方針（shape 自体の不整合は
/// `ShapeMismatch`、値域・総和の不整合は `InvalidArgument`）に従う。
fn validate_unique_ext_output(
    out: &UniqueExtOutput,
    in_shape: &[usize],
    dim: Option<usize>,
    target_len: usize,
) -> Result<(), AutodiffError> {
    let m = match dim {
        None => {
            if out.values.shape().len() != 1 {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.values.shape().to_vec(),
                        rhs: vec![out.values.numel()],
                    },
                )));
            }
            if out.inverse.shape() != in_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.inverse.shape().to_vec(),
                        rhs: in_shape.to_vec(),
                    },
                )));
            }
            out.values.shape()[0]
        }
        Some(d) => {
            let mut expected_values_shape = in_shape.to_vec();
            let m = out.values.shape().get(d).copied().unwrap_or(0);
            if expected_values_shape.len() != out.values.shape().len() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.values.shape().to_vec(),
                        rhs: expected_values_shape,
                    },
                )));
            }
            expected_values_shape[d] = m;
            if out.values.shape() != expected_values_shape.as_slice() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.values.shape().to_vec(),
                        rhs: expected_values_shape,
                    },
                )));
            }
            if out.inverse.shape() != [in_shape[d]] {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: out.inverse.shape().to_vec(),
                        rhs: vec![in_shape[d]],
                    },
                )));
            }
            m
        }
    };
    if out.counts.shape() != [m] {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            ShapeError::ShapeMismatch {
                lhs: out.counts.shape().to_vec(),
                rhs: vec![m],
            },
        )));
    }
    let counts_data = dense_vec_i32(&out.counts);
    let total: i64 = counts_data.iter().map(|&c| c as i64).sum();
    if total != target_len as i64 {
        return Err(AutodiffError::InvalidArgument(format!(
            "BackendOps::unique_ext の counts 総和（{total}）が対象要素数（{target_len}）と一致しない"
        )));
    }
    let inverse_data = dense_vec_i32(&out.inverse);
    if inverse_data.iter().any(|&v| v < 0 || (v as usize) >= m) {
        return Err(AutodiffError::InvalidArgument(format!(
            "BackendOps::unique_ext の inverse の値域が [0, {m}) を外れている"
        )));
    }
    // counts 総和と inverse 値域の検査だけでは「各群の出現回数」という
    // BackendOps::unique_ext の契約（doc 不変条件 (3)(4)）を捉えきれない
    // （例: m=2・inverse=[0,0]・counts=[1,1] は総和・値域チェックのみでは
    // 通過してしまうが、群 0 の実際の出現回数は 2 で counts[0]=1 と矛盾する）。
    // inverse から群ごとの出現回数を実測集計し
    // counts と要素ごとに突合する
    let mut observed_counts = vec![0i64; m];
    for &v in &inverse_data {
        // 直前の値域検査で v は [0, m) 内と確定済みのため as usize は安全
        observed_counts[v as usize] += 1;
    }
    for (group, (&observed, &declared)) in
        observed_counts.iter().zip(counts_data.iter()).enumerate()
    {
        if observed != declared as i64 {
            return Err(AutodiffError::InvalidArgument(format!(
                "BackendOps::unique_ext の counts[{group}]（{declared}）が \
                 inverse から実測した出現回数（{observed}）と一致しない"
            )));
        }
    }
    Ok(())
}

/// [`Var::cast`] が使う「バックエンド実装 → フォールバック」ヘルパー
/// （イシュー #1750）。[`unique_with_fallback`] と同型の 2 段構成だが、
/// dtype ごとの分岐は [`CastElement::backend_cast_from_f32`] へ委譲
/// する（型パラメータ trait 1 本に集約する `CastOps` の設計。
/// `docs/tensor-core-cast-design.md` 参照）。
///
/// `ops.cast_ops()` が `None`（accessor 未対応）の場合と、`Some` だが
/// 個別方向が [`BackendError::Unsupported`] を返す場合の両方で、
/// ホスト参照実装（[`fandhe_ai_tensor_core::cast_from_f32`]）へ
/// フォールバックする（判定迂回経路を作らない。
/// `.claude/rules/security.md` A08）。要素数積のオーバーフロー検査
/// は `tensor_core::cast::cast_from_f32` 内部（`checked_numel_for::<T>`）
/// で完結しており、`unique_with_fallback` と異なり呼び出し元での
/// 重複検査は不要（`CpuBackendOps::cast_ops` の実装もこの検査を経由
/// する薄い委譲。`crates/backend-cpu/src/cast.rs` 参照）。
pub(crate) fn cast_from_f32_with_fallback<T: CastElement>(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
) -> Result<Tensor<T>, AutodiffError> {
    let result = match ops.cast_ops() {
        Some(cast_ops) => match T::backend_cast_from_f32(cast_ops, x) {
            Ok(v) => Ok(v),
            Err(BackendError::Unsupported(_)) => Ok(fandhe_ai_tensor_core::cast_from_f32::<T>(x)?),
            Err(other) => Err(AutodiffError::Backend(other)),
        },
        None => Ok(fandhe_ai_tensor_core::cast_from_f32::<T>(x)?),
    };
    let v = result?;
    if v.shape() != x.shape() {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            ShapeError::ShapeMismatch {
                lhs: v.shape().to_vec(),
                rhs: x.shape().to_vec(),
            },
        )));
    }
    Ok(v)
}

/// [`Tape::var_from`] が使う「バックエンド実装 → フォールバック」
/// ヘルパー（イシュー #1750）。[`cast_from_f32_with_fallback`] の
/// 逆方向で、同じフォールバック規則・shape 事後検査を適用する。
pub(crate) fn cast_to_f32_with_fallback<T: CastElement>(
    ops: &dyn BackendOps,
    x: &Tensor<T>,
) -> Result<Tensor<f32>, AutodiffError> {
    let result = match ops.cast_ops() {
        Some(cast_ops) => match T::backend_cast_to_f32(cast_ops, x) {
            Ok(v) => Ok(v),
            Err(BackendError::Unsupported(_)) => Ok(fandhe_ai_tensor_core::cast_to_f32::<T>(x)?),
            Err(other) => Err(AutodiffError::Backend(other)),
        },
        None => Ok(fandhe_ai_tensor_core::cast_to_f32::<T>(x)?),
    };
    let v = result?;
    if v.shape() != x.shape() {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            ShapeError::ShapeMismatch {
                lhs: v.shape().to_vec(),
                rhs: x.shape().to_vec(),
            },
        )));
    }
    Ok(v)
}

/// [`Var::interpolate`] が使う「バックエンド実装 → フォールバック」
/// ヘルパー（イシュー #1757）。[`gather_with_fallback`] と同型:
/// `ops.interpolate` → `Unsupported` のときのみホスト参照実装
/// （`eval::interpolate_nearest`。`mode` の未知 variant——将来の
/// bilinear〈#1762〉等——は `eval` 側に対応する再計算経路がないため
/// `AutodiffError::InvalidArgument` を返す）へフォールバックし、
/// それ以外のエラーは伝播する（判定迂回経路を作らない。
/// `.claude/rules/security.md` A08）。
pub(crate) fn interpolate_with_fallback(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    size: &[usize],
    mode: fandhe_ai_tensor_core::InterpolateMode,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.interpolate(input, size, mode) {
        Ok(v) => {
            if v.shape() != out_shape {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch {
                        lhs: v.shape().to_vec(),
                        rhs: out_shape.to_vec(),
                    },
                )));
            }
            Ok(v)
        }
        Err(BackendError::Unsupported(_)) => match mode {
            fandhe_ai_tensor_core::InterpolateMode::Nearest => {
                eval::interpolate_nearest(input, size).map_err(AutodiffError::Shape)
            }
            fandhe_ai_tensor_core::InterpolateMode::Bilinear { align_corners } => {
                eval::interpolate_bilinear(input, size, align_corners).map_err(AutodiffError::Shape)
            }
            // イシュー #2152 で追加した 5 モード。各ホスト参照実装は
            // `eval::` 側で forward／backward 共有の単一情報源
            // （`tensor-core::interpolate` の座標・重み関数）を使う。
            fandhe_ai_tensor_core::InterpolateMode::NearestExact => {
                eval::interpolate_nearest_exact(input, size).map_err(AutodiffError::Shape)
            }
            fandhe_ai_tensor_core::InterpolateMode::Area => {
                eval::interpolate_area(input, size).map_err(AutodiffError::Shape)
            }
            fandhe_ai_tensor_core::InterpolateMode::Linear { align_corners } => {
                eval::interpolate_linear(input, size, align_corners).map_err(AutodiffError::Shape)
            }
            fandhe_ai_tensor_core::InterpolateMode::Trilinear { align_corners } => {
                eval::interpolate_trilinear(input, size, align_corners)
                    .map_err(AutodiffError::Shape)
            }
            fandhe_ai_tensor_core::InterpolateMode::Bicubic { align_corners } => {
                eval::interpolate_bicubic(input, size, align_corners).map_err(AutodiffError::Shape)
            }
            // `InterpolateMode` は `#[non_exhaustive]`（`tensor-core`
            // 側で将来 variant を追加しうる。`ScatterReduce` の
            // `Op::Scatter` VJP 未知 variant 分岐と同型）。
            _ => Err(AutodiffError::InvalidArgument(format!(
                "Var::interpolate の Unsupported フォールバック: 未知の \
                 InterpolateMode variant {mode:?} に対応するホスト参照実装がない"
            ))),
        },
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Nearest`]）の VJP が使う scatter_add index 構築（イシュー #1757）。
/// forward のホスト参照実装（`eval::interpolate_nearest`）と**同じ
/// 添字式**（`eval::nearest_src_coord`。単一情報源）を使い、出力の
/// 各空間位置が対応する入力の空間位置（flat 添字。`sp_in` 軸内）を
/// 求める。
///
/// 戻り値は `input`／`upstream` を `[outer, sp]`（`outer` = 先頭の
/// 残り軸の積・`sp` = 空間軸の積）へ reshape した後の 2 階テンソルに
/// 対する `scatter_with_fallback` の `index` 引数として使える形
/// （shape `[outer, sp_out]`。全 `outer` 行が同一の空間添字パターンを
/// 持つ——`outer` 軸〈batch／channel 等〉は素通しで src/dst の対応が
/// 変わらないため）。
pub(crate) fn nearest_src_index_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    outer: usize,
) -> Tensor<i32> {
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);

    let mut row = vec![0i32; sp_out_numel];
    for (flat, slot) in row.iter_mut().enumerate() {
        let coords = eval::unravel(flat, sp_out);
        let mut pos = 0usize;
        for (axis, &stride) in sp_in_strides.iter().enumerate() {
            let src_c = eval::nearest_src_coord(coords[axis], sp_in[axis], sp_out[axis]);
            pos += src_c * stride;
        }
        // `pos` は `sp_in` 内の flat 添字（`< sp_in.iter().product()`）。
        // `Var::interpolate` の forward 検査（`interpolate_out_shape`
        // 経由の `checked_numel`）により `sp_in` 全体の要素数は
        // `usize` の範囲でオーバーフローしないことが保証されているが、
        // `i32` への切り詰め自体は独立に検証する（REQ-8 の縦深防御。
        // `nearest_src_index_map` 呼び出し元 `vjp` の `Op::Interpolate`
        // 腕が事前に `sp_in_numel <= i32::MAX` を検査する契約——
        // 超過時は `AutodiffError::InvalidArgument` を返し本関数へは
        // 到達しない）。
        *slot = pos as i32;
    }

    let mut data = Vec::with_capacity(outer * sp_out_numel);
    for _ in 0..outer {
        data.extend_from_slice(&row);
    }
    eval::build_index_tensor(data, &[outer, sp_out_numel])
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Bilinear`]）の VJP が使う scatter_add index／重み構築（イシュー
/// #1762）。forward のホスト参照実装（`eval::interpolate_bilinear`）と
/// **同じ座標式**（`fandhe_ai_tensor_core::interpolate::
/// bilinear_src_coord`。単一情報源）を使い、出力の各空間位置に対応する
/// 4 個の入力近傍（flat 添字。`sp_in` 軸内）とその補間重みを求める。
///
/// 戻り値は「出力位置 1 個あたり 4 コーナー」を平坦化した行
/// （長さ `sp_out * 4`。コーナー順は `(y0,x0),(y0,x1),(y1,x0),(y1,x1)`
/// 固定——`nearest_src_index_map` と同様、全 `outer` 行が同一パターン
/// を持つため呼び出し元がこの行を複製して 2 階テンソルを構築する）:
/// - `.0`（`index_row: Vec<i32>`）: `sp_in` 内の flat 添字
/// - `.1`（`weight_row: Vec<f32>`）: 対応する補間重み（`upstream` との
///   乗算は呼び出し元が行う——本関数は `outer` に依存しないため）
///
/// `in_shape`／`out_shape` の空間軸は `spatial_start..` の**ちょうど 2
/// 軸**（`(H, W)`。呼び出し元 `vjp` の `Op::Interpolate` 腕が
/// `interpolate_out_shape_for_mode` 経由で事前保証済み——`Var::
/// interpolate` が forward 時点で拒否するため `Bilinear` の `Op` は
/// 必ず 2 空間軸を持つ）。
pub(crate) fn bilinear_src_index_and_weight_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    align_corners: bool,
) -> (Vec<i32>, Vec<f32>) {
    debug_assert_eq!(
        out_shape.len() - spatial_start,
        2,
        "bilinear_src_index_and_weight_map: caller must guarantee exactly 2 spatial axes"
    );
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);
    let stride_h = sp_in_strides[0];
    let stride_w = sp_in_strides[1];
    let (in_h, in_w) = (sp_in[0], sp_in[1]);
    let (out_h, out_w) = (sp_out[0], sp_out[1]);
    let scale_h = fandhe_ai_tensor_core::bilinear_scale(in_h, out_h, align_corners);
    let scale_w = fandhe_ai_tensor_core::bilinear_scale(in_w, out_w, align_corners);

    let mut index_row = vec![0i32; sp_out_numel * 4];
    let mut weight_row = vec![0f32; sp_out_numel * 4];
    for p in 0..sp_out_numel {
        // `sp_out` はちょうど 2 軸のため flat 添字は `(y, x)` へ直接
        // 分解できる（`eval::unravel` の 2 軸特殊化——ここでは
        // `p / out_w`／`p % out_w` で十分）。
        let y = p / out_w;
        let x = p % out_w;
        let cy = fandhe_ai_tensor_core::bilinear_src_coord(y, in_h, scale_h, align_corners);
        let cx = fandhe_ai_tensor_core::bilinear_src_coord(x, in_w, scale_w, align_corners);
        let l0x = 1.0 - cx.lambda1;
        let l0y = 1.0 - cy.lambda1;
        // コーナー順固定: (y0,x0),(y0,x1),(y1,x0),(y1,x1)（forward の
        // 添字読み出し順・`bilinear_blend` の引数順と一致させる）。
        let corners = [
            (cy.i0, cx.i0, l0y * l0x),
            (cy.i0, cx.i1, l0y * cx.lambda1),
            (cy.i1, cx.i0, cy.lambda1 * l0x),
            (cy.i1, cx.i1, cy.lambda1 * cx.lambda1),
        ];
        for (k, &(iy, ix, w)) in corners.iter().enumerate() {
            let pos = iy * stride_h + ix * stride_w;
            // `pos` は `sp_in` 内の flat 添字。`i32` への切り詰めは
            // 呼び出し元（`vjp` の `Op::Interpolate` Bilinear 分岐）が
            // 事前に `sp_in_numel <= i32::MAX` を検査済みのため安全
            // （`nearest_src_index_map` の同種コメントと同じ契約）。
            index_row[p * 4 + k] = pos as i32;
            weight_row[p * 4 + k] = w;
        }
    }
    (index_row, weight_row)
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// NearestExact`]）の VJP が使う scatter_add index 構築（イシュー
/// #2152）。[`nearest_src_index_map`] と同型で、添字式のみ
/// `tensor-core::nearest_exact_src_coord`（forward `eval::
/// interpolate_nearest_exact` と共有する単一情報源）を使う。
pub(crate) fn nearest_exact_src_index_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    outer: usize,
) -> Tensor<i32> {
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);

    let mut row = vec![0i32; sp_out_numel];
    for (flat, slot) in row.iter_mut().enumerate() {
        let coords = eval::unravel(flat, sp_out);
        let mut pos = 0usize;
        for (axis, &stride) in sp_in_strides.iter().enumerate() {
            let src_c = fandhe_ai_tensor_core::nearest_exact_src_coord(
                coords[axis],
                sp_in[axis],
                sp_out[axis],
            );
            pos += src_c * stride;
        }
        // `nearest_src_index_map` と同じ契約: 呼び出し元が事前に
        // `sp_in_numel <= i32::MAX` を検査済み。
        *slot = pos as i32;
    }

    let mut data = Vec::with_capacity(outer * sp_out_numel);
    for _ in 0..outer {
        data.extend_from_slice(&row);
    }
    eval::build_index_tensor(data, &[outer, sp_out_numel])
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Linear`]）の VJP が使う scatter_add index／重み構築（イシュー
/// #2152。[`bilinear_src_index_and_weight_map`] の 1 軸・2-tap 版）。
/// 戻り値の行長は `sp_out * 2`（コーナー順固定: `i0, i1`）。
pub(crate) fn linear_src_index_and_weight_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    align_corners: bool,
) -> (Vec<i32>, Vec<f32>) {
    debug_assert_eq!(
        out_shape.len() - spatial_start,
        1,
        "linear_src_index_and_weight_map: caller must guarantee exactly 1 spatial axis"
    );
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let in_sz = sp_in[0];
    let out_sz = sp_out[0];
    let scale = fandhe_ai_tensor_core::bilinear_scale(in_sz, out_sz, align_corners);

    let mut index_row = vec![0i32; sp_out_numel * 2];
    let mut weight_row = vec![0f32; sp_out_numel * 2];
    for p in 0..sp_out_numel {
        let c = fandhe_ai_tensor_core::bilinear_src_coord(p, in_sz, scale, align_corners);
        index_row[p * 2] = c.i0 as i32;
        index_row[p * 2 + 1] = c.i1 as i32;
        weight_row[p * 2] = 1.0 - c.lambda1;
        weight_row[p * 2 + 1] = c.lambda1;
    }
    (index_row, weight_row)
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Trilinear`]）の VJP が使う scatter_add index／重み構築（イシュー
/// #2152。[`bilinear_src_index_and_weight_map`] の 3 軸・8-tap 版）。
/// コーナー順固定: forward（`eval::interpolate_trilinear`）と同じ
/// `(z0,y0,x0),(z0,y0,x1),(z0,y1,x0),(z0,y1,x1),(z1,y0,x0),(z1,y0,x1),
/// (z1,y1,x0),(z1,y1,x1)`。`in_shape`／`out_shape` の空間軸は
/// `spatial_start..` のちょうど 3 軸（`(D,H,W)`。呼び出し元が
/// `interpolate_out_shape_for_mode` 経由で事前保証済み）。
pub(crate) fn trilinear_src_index_and_weight_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    align_corners: bool,
) -> (Vec<i32>, Vec<f32>) {
    debug_assert_eq!(
        out_shape.len() - spatial_start,
        3,
        "trilinear_src_index_and_weight_map: caller must guarantee exactly 3 spatial axes"
    );
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);
    let (stride_d, stride_h, stride_w) = (sp_in_strides[0], sp_in_strides[1], sp_in_strides[2]);
    let (in_d, in_h, in_w) = (sp_in[0], sp_in[1], sp_in[2]);
    let (out_h, out_w) = (sp_out[1], sp_out[2]);
    let scale_d = fandhe_ai_tensor_core::bilinear_scale(in_d, sp_out[0], align_corners);
    let scale_h = fandhe_ai_tensor_core::bilinear_scale(in_h, out_h, align_corners);
    let scale_w = fandhe_ai_tensor_core::bilinear_scale(in_w, out_w, align_corners);

    let mut index_row = vec![0i32; sp_out_numel * 8];
    let mut weight_row = vec![0f32; sp_out_numel * 8];
    for p in 0..sp_out_numel {
        // `sp_out` はちょうど 3 軸のため flat 添字を直接分解する。
        let z = p / (out_h * out_w);
        let rem = p % (out_h * out_w);
        let y = rem / out_w;
        let x = rem % out_w;
        let cz = fandhe_ai_tensor_core::bilinear_src_coord(z, in_d, scale_d, align_corners);
        let cy = fandhe_ai_tensor_core::bilinear_src_coord(y, in_h, scale_h, align_corners);
        let cx = fandhe_ai_tensor_core::bilinear_src_coord(x, in_w, scale_w, align_corners);
        let l0z = 1.0 - cz.lambda1;
        let l0y = 1.0 - cy.lambda1;
        let l0x = 1.0 - cx.lambda1;
        let corners = [
            (cz.i0, cy.i0, cx.i0, l0z * l0y * l0x),
            (cz.i0, cy.i0, cx.i1, l0z * l0y * cx.lambda1),
            (cz.i0, cy.i1, cx.i0, l0z * cy.lambda1 * l0x),
            (cz.i0, cy.i1, cx.i1, l0z * cy.lambda1 * cx.lambda1),
            (cz.i1, cy.i0, cx.i0, cz.lambda1 * l0y * l0x),
            (cz.i1, cy.i0, cx.i1, cz.lambda1 * l0y * cx.lambda1),
            (cz.i1, cy.i1, cx.i0, cz.lambda1 * cy.lambda1 * l0x),
            (cz.i1, cy.i1, cx.i1, cz.lambda1 * cy.lambda1 * cx.lambda1),
        ];
        for (k, &(iz, iy, ix, w)) in corners.iter().enumerate() {
            let pos = iz * stride_d + iy * stride_h + ix * stride_w;
            index_row[p * 8 + k] = pos as i32;
            weight_row[p * 8 + k] = w;
        }
    }
    (index_row, weight_row)
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Bicubic`]）の VJP が使う scatter_add index／重み構築（イシュー
/// #2152。16-tap 版）。コーナー順固定: forward（`eval::
/// interpolate_bicubic`）と同じ `taps_y.idx[j] × taps_x.idx[k]`
/// （`j` major・`k` minor）。`in_shape`／`out_shape` の空間軸は
/// `spatial_start..` のちょうど 2 軸（`(H,W)`）。
pub(crate) fn bicubic_src_index_and_weight_map(
    in_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    align_corners: bool,
) -> (Vec<i32>, Vec<f32>) {
    debug_assert_eq!(
        out_shape.len() - spatial_start,
        2,
        "bicubic_src_index_and_weight_map: caller must guarantee exactly 2 spatial axes"
    );
    let sp_in = &in_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);
    let (stride_h, stride_w) = (sp_in_strides[0], sp_in_strides[1]);
    let (in_h, in_w) = (sp_in[0], sp_in[1]);
    let (out_h, out_w) = (sp_out[0], sp_out[1]);
    let scale_h = fandhe_ai_tensor_core::bilinear_scale(in_h, out_h, align_corners);
    let scale_w = fandhe_ai_tensor_core::bilinear_scale(in_w, out_w, align_corners);

    let mut index_row = vec![0i32; sp_out_numel * 16];
    let mut weight_row = vec![0f32; sp_out_numel * 16];
    for p in 0..sp_out_numel {
        let y = p / out_w;
        let x = p % out_w;
        let taps_y = fandhe_ai_tensor_core::bicubic_src_taps(y, in_h, scale_h, align_corners);
        let taps_x = fandhe_ai_tensor_core::bicubic_src_taps(x, in_w, scale_w, align_corners);
        for j in 0..4 {
            for k in 0..4 {
                let slot = p * 16 + j * 4 + k;
                let pos = taps_y.idx[j] * stride_h + taps_x.idx[k] * stride_w;
                index_row[slot] = pos as i32;
                weight_row[slot] = taps_y.w[j] * taps_x.w[k];
            }
        }
    }
    (index_row, weight_row)
}

/// [`Op::Interpolate`] の `NearestExact` 以外の新規モード
/// （`Linear`／`Trilinear`／`Bicubic`。イシュー #2152）が共有する
/// 「固定 K 個 scatter_add 平坦化」の本体を切り出したヘルパー。
/// `Bilinear` の VJP 分岐（本ファイル内）が持っていたインライン実装
/// と同じ構成（`index_row`／`weight_row` を `outer` 回複製して
/// `upstream` の重み付き寄与を `src` へ書き込み、`scatter_with_
/// fallback`〈`dim=1`・`ScatterReduce::Add`〉で加算する）を、`k`
/// （1 出力位置あたりのタップ数）を引数化して共通化する。
///
/// `index_row`／`weight_row` は呼び出し元（`*_src_index_and_weight_
/// map`）が forward と共有する単一情報源から構築した「1 行分」の
/// パターン（長さ `sp_out_numel * k`。全 `outer` 行が同一パターンを
/// 持つ——`outer` 軸〈batch 等〉は素通しで対応が変わらないため）。
#[allow(clippy::too_many_arguments)]
fn interpolate_fixed_tap_scatter_vjp(
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
    input_shape: &[usize],
    outer: usize,
    sp_in_numel: usize,
    sp_out_numel: usize,
    k: usize,
    index_row: &[i32],
    weight_row: &[f32],
) -> Result<Tensor<f32>, AutodiffError> {
    let sp_out_xk = sp_out_numel
        .checked_mul(k)
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
    outer
        .checked_mul(sp_out_xk)
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;

    let upstream2d = upstream
        .contiguous()
        .reshape(&[outer, sp_out_numel])
        .map_err(AutodiffError::Shape)?;
    let upstream_data = eval::dense_vec(&upstream2d);

    let mut index_data = Vec::with_capacity(outer * sp_out_xk);
    let mut src_data = Vec::with_capacity(outer * sp_out_xk);
    for o in 0..outer {
        index_data.extend_from_slice(index_row);
        let row_base = o * sp_out_numel;
        for p in 0..sp_out_numel {
            let u = upstream_data[row_base + p];
            for kk in 0..k {
                src_data.push(u * weight_row[p * k + kk]);
            }
        }
    }
    let index = eval::build_index_tensor(index_data, &[outer, sp_out_xk]);
    let src2d = Tensor::new(src_data, &[outer, sp_out_xk]).map_err(AutodiffError::Shape)?;
    let zeros2d = Tensor::zeros(&[outer, sp_in_numel]).map_err(AutodiffError::Shape)?;
    let d_input2d = scatter_with_fallback(
        ops,
        &zeros2d,
        1,
        &index,
        &src2d,
        ScatterReduce::Add,
        &[outer, sp_in_numel],
    )?;
    d_input2d.reshape(input_shape).map_err(AutodiffError::Shape)
}

/// [`Op::Interpolate`]（[`fandhe_ai_tensor_core::InterpolateMode::
/// Area`]）の VJP 本体（イシュー #2152）。出力位置あたりの tap 数
/// （窓要素数）が形状依存で可変のため、`Bilinear`／`Linear`／
/// `Trilinear`／`Bicubic` のような固定 K 個 scatter_add 平坦化とは
/// 異なる構成にする——`Op::AdaptiveAvgPool2d` の VJP
/// （`adaptive_avg_pool2d_vjp`）と同じ「`f64` アキュムレータを持つ
/// 稠密配列への直接加算」方式を空間軸任意次元へ一般化したもの
/// （scatter_with_fallback を経由しないため backend 側 GPU scatter
/// 実装は使わないが、`adaptive_avg_pool2d_vjp` も同じ設計であり本
/// クレート内で既に受け入れられている先例——実装計画からの妥当な
/// 簡略化。`.claude/rules/coding-rust.md`「勾配の長軸縮約」節と同じ
/// 精度規律: 窓ごとの寄与 `upstream/count` を `f64` へ昇格してから
/// 各入力位置へ加算し、最後に 1 回だけ `f32` へ downcast する）。
pub(crate) fn interpolate_area_vjp(
    upstream: &Tensor<f32>,
    input_shape: &[usize],
    out_shape: &[usize],
    spatial_start: usize,
    outer: usize,
) -> Result<Tensor<f32>, AutodiffError> {
    let sp_in = &input_shape[spatial_start..];
    let sp_out = &out_shape[spatial_start..];
    let n_spatial = sp_in.len();
    let sp_in_numel: usize = sp_in.iter().product();
    let sp_out_numel: usize = sp_out.iter().product();
    let sp_in_strides = eval::row_major_strides(sp_in);

    let upstream2d = upstream
        .contiguous()
        .reshape(&[outer, sp_out_numel])
        .map_err(AutodiffError::Shape)?;
    let upstream_data = eval::dense_vec(&upstream2d);

    let in_numel = input_shape.iter().product::<usize>();
    let mut acc = vec![0f64; in_numel];
    for o in 0..outer {
        let out_base = o * sp_in_numel;
        for p in 0..sp_out_numel {
            let coords = eval::unravel(p, sp_out);
            let mut starts = vec![0usize; n_spatial];
            let mut lens = vec![0usize; n_spatial];
            for axis in 0..n_spatial {
                let (s, e) =
                    fandhe_ai_tensor_core::adaptive_window(coords[axis], sp_in[axis], sp_out[axis])
                        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
                starts[axis] = s;
                lens[axis] = e - s;
            }
            let count: usize = lens
                .iter()
                .try_fold(1usize, |acc, &l| acc.checked_mul(l))
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            if count == 0 {
                return Err(AutodiffError::Backward(
                    "Op::Interpolate（Area）の VJP: 窓要素数が 0（契約違反）".into(),
                ));
            }
            let g = f64::from(upstream_data[o * sp_out_numel + p]) / count as f64;

            let mut idx = vec![0usize; n_spatial];
            'window: loop {
                let mut pos = out_base;
                for axis in 0..n_spatial {
                    pos += (starts[axis] + idx[axis]) * sp_in_strides[axis];
                }
                acc[pos] += g;
                let mut k = n_spatial;
                loop {
                    if k == 0 {
                        break 'window;
                    }
                    k -= 1;
                    idx[k] += 1;
                    if idx[k] < lens[k] {
                        break;
                    }
                    idx[k] = 0;
                    if k == 0 {
                        break 'window;
                    }
                }
            }
        }
    }
    let out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    Tensor::new(out, input_shape).map_err(AutodiffError::Shape)
}

/// [`Op::Scatter`]（`reduce = Overwrite`）の VJP 補助。forward の決定的集約契約
/// （`ScatterReduce::Overwrite` doc: `index`／`src` を行優先で走査し、
/// 同一出力位置への複数回書き込みは「最後に処理された値」だけが
/// 残る）に従い、`d_src` は各出力位置の最後の書き手にのみ流し、
/// 上書きされて消えた重複書き込みへは 0 を返す必要がある。`index`
/// （`src` と同 shape）を forward と同じ行優先走査順で処理し「各
/// 出力位置（`input_shape` 上の線形添字）ごとの最後の書き手 flat
/// 添字」を求め、その添字だけ `1.0`・それ以外 `0.0` の `index` と
/// 同 shape のマスクを返す（`gather_scatter.rs::scatter` の
/// `resolve_pos` と同じ位置計算式の独立実装——`autodiff` は具体
/// バックエンドクレートへ依存できないため重複実装する。
/// `.claude/rules/coding-rust.md`）。`index` の値は呼び出し元
/// （`Var::scatter`／`scatter_add` の forward）が範囲検査済みの前提。
pub(crate) fn scatter_overwrite_last_writer_mask(
    index: &Tensor<i32>,
    dim: usize,
    input_shape: &[usize],
) -> Tensor<f32> {
    let index_shape = index.shape().to_vec();
    let index_numel: usize = index_shape.iter().product();
    if index_numel == 0 {
        return build_tensor(Vec::new(), &index_shape);
    }
    let index_data = eval::dense_vec_i32(index);
    let input_strides = eval::row_major_strides(input_shape);

    // 出力位置（線形添字）ごとの最後の書き手 flat 添字。行優先で
    // 走査し後勝ちで上書きするだけで「最後の書き手」が求まる。
    let mut last_writer: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(index_numel);
    for (flat, &dim_idx_raw) in index_data.iter().enumerate() {
        let coords = eval::unravel(flat, &index_shape);
        let dim_idx = dim_idx_raw as usize;
        let mut pos = 0usize;
        for (axis, &stride) in input_strides.iter().enumerate() {
            let coord = if axis == dim { dim_idx } else { coords[axis] };
            pos += coord * stride;
        }
        last_writer.insert(pos, flat);
    }
    let mut mask = vec![0f32; index_numel];
    for &flat in last_writer.values() {
        mask[flat] = 1.0;
    }
    build_tensor(mask, &index_shape)
}

/// `Op::RmsNorm` の VJP 本体（イシュー #1596）:
/// `x̂ = x·r`（`r` = `rstd`）・`dx̂ = dy·w`（`w` なしは `dy`）・
/// `dx = r·(dx̂ − x̂·mean(dx̂·x̂))`・`dw = Σ_rows dy·x̂`。
///
/// 行内（`hidden` 軸）の `mean(dx̂·x̂)` は `softmax_vjp_along`
/// （`crates/autodiff/tests` 側の先例。要素積を `f32` で確定してから
/// `f64` へ昇格して蓄積し、`rstd` との最終乗算・`dy` からの減算は
/// `f64` のまま保持して 1 回だけ `f32` へ downcast する）と同じ overflow
/// 回避方針を踏襲する。`dw` の行方向（`rows` 軸）蓄積は
/// `.claude/rules/coding-rust.md`「勾配の長軸縮約の要素積は `f32` で
/// 確定してから `f64` へ昇格して蓄積する」契約に厳密に従う（コメント
/// が挙げる代表例そのもの）。`rows == 0 || hidden == 0` は
/// [`eval::rmsnorm_rows`] と同じ早期 return で空／ゼロ出力を返す。
pub(crate) fn rmsnorm_vjp_rows(
    x: &[f32],
    w: Option<&[f32]>,
    eps: f32,
    rows: usize,
    hidden: usize,
    dy: &[f32],
) -> (Vec<f32>, Option<Vec<f32>>) {
    let mut dx = vec![0.0f32; x.len()];
    let mut dw_acc: Option<Vec<f64>> = w.map(|_| vec![0.0f64; hidden]);
    if rows == 0 || hidden == 0 {
        let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
        return (dx, dw);
    }
    let inv_n = 1.0f64 / hidden as f64;
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let dy_row = &dy[r * hidden..(r + 1) * hidden];
        let rstd = eval::row_rms_stats(row, eps, inv_n);
        let dxhat_at = |i: usize| -> f32 {
            match w {
                Some(w) => dy_row[i] * w[i],
                None => dy_row[i],
            }
        };
        // `dot`（符号付き項 `dxhat・xhat` の行内総和）は CUDA
        // `kernels_norm_backward.rs::rmsnorm_bwd_dx_new_f32` の
        // レーンストライド＋butterfly 縮約と同一順序（`eval::
        // warp_reduce_f64`）で計算する（単純な先頭からの逐次和では
        // 相殺入力で GPU 側と乖離しうる。`eval::warp_reduce_f64` doc
        // comment 参照）。
        let dot_acc = eval::warp_reduce_f64(hidden, |i, acc| {
            let xhat = row[i] * rstd;
            let term = dxhat_at(i) * xhat;
            acc + term as f64
        });
        let mean_dot = dot_acc * inv_n;
        let dx_row = &mut dx[r * hidden..(r + 1) * hidden];
        for (i, (&xv, dxv)) in row.iter().zip(dx_row.iter_mut()).enumerate() {
            let xhat = xv * rstd;
            let dxhat = dxhat_at(i);
            let d = (rstd as f64) * (dxhat as f64 - (xhat as f64) * mean_dot);
            *dxv = d as f32;
        }
        if let Some(dw_acc) = dw_acc.as_mut() {
            for (i, (&xv, &dyv)) in row.iter().zip(dy_row.iter()).enumerate() {
                let xhat = xv * rstd;
                let term = dyv * xhat;
                dw_acc[i] += term as f64;
            }
        }
    }
    let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
    (dx, dw)
}

// `layer_norm_vjp_rows` の本体は `fandhe_ai_tensor_core::row_norm_ref` へ移設した（イシュー #4387。
// 常駐チェーンの CPU backward 部品と核を共有する。本体は逐語同一・呼び出し元は不変）。
pub(crate) use fandhe_ai_tensor_core::row_norm_ref::layer_norm_vjp_rows;

/// `Op::BatchNorm` の VJP 本体（イシュー #1732・親 #1608）:
/// [`layer_norm_vjp_rows`] のチャネル方向版。`x̂ = (x−μ_c)·r_c`・
/// `dx̂ = dy·w`（`w` はチャネルごとにブロードキャスト）・train モード
/// （`fixed_stats.is_none()`）は `dx = r_c·(dx̂ − mean_M(dx̂) −
/// x̂·mean_M(dx̂·x̂))`（`mean_M` はチャネル `c` の `M = n·spatial` 要素
/// にわたる平均）、eval モード（`fixed_stats = Some((mean, var))`。
/// `mean`／`var` は定数）は `dx = r_c·dx̂` のみ（`mean`／`var` への
/// 逆伝播は不要——forward 時点で固定統計として渡されるノードは
/// `Op::BatchNorm` の入力グラフに現れない）。`dw_c = Σ_M dy·x̂`・
/// `db_c = Σ_M dy`（train／eval 共通。要素を `f32` で確定してから
/// `f64` 蓄積する `layer_norm_vjp_rows` と同じ縮約精度契約）。
///
/// `x`／`dy` は `[n, c, spatial]` 相当の行優先平坦化データ。
/// `fixed_stats` は `Some((mean, var))`（それぞれ長さ `c`）で eval
/// モードを表す。
///
/// `pub(crate)`（イシュー #3079）: `create_graph_norm.rs` の BatchNorm
/// 二階 VJP（V3。値を 1 階と bit 同一にするためホスト関数を共有する）
/// からも呼ばれる。シグネチャ・本体は 1 階と共通のまま不変。
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_vjp_channels(
    x: &[f32],
    w: Option<&[f32]>,
    has_bias: bool,
    eps: f32,
    n: usize,
    c: usize,
    spatial: usize,
    dy: &[f32],
    fixed_stats: Option<(&[f32], &[f32])>,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let mut dx = vec![0.0f32; x.len()];
    let mut dw_acc: Option<Vec<f64>> = w.map(|_| vec![0.0f64; c]);
    let mut db_acc: Option<Vec<f64>> = if has_bias {
        Some(vec![0.0f64; c])
    } else {
        None
    };
    // 空次元判定（`n`／`c`／`spatial` のいずれかが 0）を `n * spatial`
    // の乗算より先に行う。`Tensor::new(vec![], &[usize::MAX, 0, 2])`
    // のような要素数 0 の有効テンソル（`c == 0`）では `n` が実データ
    // サイズと無関係に大きくなりうるため、乗算を先に行うと overflow
    // checks 有効時に本番経路で panic しうる（AGENTS.md「本番経路の
    // panic 禁止」）。
    // ここで早期 return したあとは `n`／`c`／`spatial` がすべて非 0
    // であることが保証され、実データ `x.len() == n*c*spatial` が
    // 既に `usize` に収まっている（`x` は実在する slice）ため
    // `n*spatial <= n*c*spatial` も収まる。`checked_mul` は追加の
    // 多層防御として残す（overflow 時は同じ退化パスへ倒す）。
    let m = match n.checked_mul(spatial) {
        Some(m) if n != 0 && c != 0 && spatial != 0 && m != 0 => m,
        _ => {
            let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
            let db = db_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
            return (dx, dw, db);
        }
    };
    let mm = m as f64;
    for ch in 0..c {
        let (mean, rstd) = match fixed_stats {
            Some((mean_arr, var_arr)) => (
                mean_arr[ch] as f64,
                1.0f64 / (var_arr[ch] as f64 + eps as f64).sqrt(),
            ),
            None => {
                let (mean, rstd, _var) = eval::channel_bn_stats(x, ch, c, spatial, m, eps);
                (mean, rstd)
            }
        };
        let wv = w.map(|w| w[ch]);
        // 局所添字 `i in 0..m` からチャネル `ch` に属する実データ添字
        // への写像（`eval::channel_bn_stats`／`batch_norm_train_channels`
        // と同一のストライドアクセス式）。
        let idx_of = |i: usize| -> usize {
            let batch = i / spatial;
            let sp = i % spatial;
            batch * (c * spatial) + ch * spatial + sp
        };
        let xhat_at = |idx: usize| -> f32 { ((x[idx] as f64 - mean) * rstd) as f32 };
        let dxhat_at = |idx: usize| -> f32 {
            match wv {
                Some(w) => dy[idx] * w,
                None => dy[idx],
            }
        };
        match fixed_stats {
            Some(_) => {
                // eval モード: mean／var は定数のため補正項なし。
                for i in 0..m {
                    let idx = idx_of(i);
                    let dxhat = dxhat_at(idx);
                    dx[idx] = (rstd * dxhat as f64) as f32;
                }
            }
            None => {
                // train モード: `layer_norm_vjp_rows` と同じ補正項
                // （`mean_M(dx̂)`／`mean_M(dx̂·x̂)` をチャネル `M` 要素
                // 全体で先に求めてから第 2 パスで `dx` を書き出す）。
                let mut sum_dxhat = 0.0f64;
                let mut dot_acc = 0.0f64;
                for i in 0..m {
                    let idx = idx_of(i);
                    let xhat = xhat_at(idx);
                    let dxhat = dxhat_at(idx);
                    sum_dxhat += dxhat as f64;
                    let term = dxhat * xhat;
                    dot_acc += term as f64;
                }
                let mean_dxhat = sum_dxhat / mm;
                let mean_dot = dot_acc / mm;
                for i in 0..m {
                    let idx = idx_of(i);
                    let xhat = xhat_at(idx);
                    let dxhat = dxhat_at(idx);
                    let d = rstd * (dxhat as f64 - mean_dxhat - (xhat as f64) * mean_dot);
                    dx[idx] = d as f32;
                }
            }
        }
        if let Some(dw_acc) = dw_acc.as_mut() {
            for i in 0..m {
                let idx = idx_of(i);
                let xhat = xhat_at(idx);
                let term = dy[idx] * xhat;
                dw_acc[ch] += term as f64;
            }
        }
        if let Some(db_acc) = db_acc.as_mut() {
            for i in 0..m {
                let idx = idx_of(i);
                db_acc[ch] += dy[idx] as f64;
            }
        }
    }
    let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
    let db = db_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
    (dx, dw, db)
}

/// [`Op::Permute`] の VJP（`vjp` 内）が使う逆置換の算出（イシュー
/// #1597）。`perm[k] = p` は「出力軸 `k` が入力軸 `p` を指す」ことを
/// 表すため、逆写像 `inv` は `inv[p] = k` を満たす（`perm ∘ inv ==
/// identity`）。`Var::permute`（`var.rs`）が push 前に `perm` を
/// `0..rank` の順列として検査済み（長さ一致・範囲内・重複なし）のため、
/// 本関数は常に `perm` と同じ長さの妥当な順列を返す（infallible）。
///
/// `pub(crate)`（イシュー #2062）: `create_graph.rs` の `Op::Permute`
/// VJP（子テープ上の `Var` 演算合成）も同じ逆置換算出を必要とするため、
/// 数式を二重管理せず本関数へ委譲する（`.claude/rules/
/// code-comment-style.md`「陳腐化しやすい実装詳細の重複を避ける」）。
pub(crate) fn inverse_permutation(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (k, &p) in perm.iter().enumerate() {
        inv[p] = k;
    }
    inv
}

/// ゲート演算（RNN／LSTM／GRU セル）の GEMM 部分の VJP 共通ヘルパー
/// （イシュー #1647・設計 `docs/autodiff-rnn-cell-tape-design.md` 決定
/// 5 の列ブロック配置に対応）。`d_pre_blk`（あるゲートブロックの
/// pre-activation 勾配。`[B, w]`）と、その GEMM の片側オペランド
/// （`input_val: [B, D]`・`weight_val: [D, total_cols]`）から、
/// `d_input = d_pre_blk · (weight[:, blk])ᵀ`（`[B, D]`）・
/// `d_weight`（`weight` と同じ `[D, total_cols]`。ブロック外はゼロ埋め）・
/// `d_bias`（`[total_cols]`。同じくブロック外はゼロ埋め）を計算する。
///
/// 全幅（`col_start == 0 && d_pre_blk` の列数 `== total_cols`）の場合は
/// `narrow`／embed を経由せず `weight_val`／結果をそのまま使う（RNN・
/// LSTM の `LstmCell` 分岐が該当。GRU・`LstmHidden` は常に部分幅）。
///
/// [`matmul_vjp`] と同じ `BackendOps::gemm_fp32_strict`（`eval::matmul`
/// へのフォールバックなし。A08）を経由する。
///
/// 戻り値 `(d_input, d_weight, d_bias)`。`clippy::type_complexity` 回避
/// のため [`AffineVjpOutput`] という名前を与える。
type AffineVjpOutput = (Tensor<f32>, Tensor<f32>, Tensor<f32>);

fn affine_vjp(
    ops: &dyn BackendOps,
    input_val: &Tensor<f32>,
    weight_val: &Tensor<f32>,
    d_pre_blk: &Tensor<f32>,
    col_start: usize,
    total_cols: usize,
) -> Result<AffineVjpOutput, AutodiffError> {
    let block_width = d_pre_blk.shape().get(1).copied().unwrap_or(0);
    let in_dim = weight_val.shape().first().copied().unwrap_or(0);
    let full_width = col_start == 0 && block_width == total_cols;

    let weight_blk_owned;
    let weight_blk: &Tensor<f32> = if full_width {
        weight_val
    } else {
        weight_blk_owned = weight_val
            .narrow(1, col_start, block_width)
            .map(|t| t.contiguous())
            .unwrap_or_else(|_| {
                debug_assert!(
                    false,
                    "affine_vjp: narrow(1, col_start, block_width) が失敗した（呼び出し元の \
                     列ブロック整合違反）"
                );
                weight_val.contiguous()
            });
        &weight_blk_owned
    };
    let weight_blk_t = transpose2d(weight_blk);
    let d_input = ops
        .gemm_fp32_strict(d_pre_blk, &weight_blk_t)
        .map_err(AutodiffError::Backend)?;

    let input_t = transpose2d(input_val);
    let d_weight_blk = ops
        .gemm_fp32_strict(&input_t, d_pre_blk)
        .map_err(AutodiffError::Backend)?;
    let d_weight_full = if full_width {
        d_weight_blk
    } else {
        embed_columns_2d(&d_weight_blk, in_dim, total_cols, col_start)
    };

    // 勾配の長軸縮約は f64（`.claude/rules/coding-rust.md`）。
    // `d_pre_blk: [rows, block_width]` → `[block_width]` は行方向
    // （軸 0）縮約であり `reduce_bias_grad` の row-axis 判定を満たす
    // ため f64 アキュムレータ経路（`eval::reduce_bias_grad_rows`）へ
    // 委譲する（RNN／LSTM／GRU 共通 bias 勾配。`reduce_to_shape` は f32 逐次和の
    // ため大きく相殺する上流勾配で桁落ちする）。
    let d_bias_blk = reduce_bias_grad(d_pre_blk, &[block_width]);
    let d_bias_full = if full_width {
        d_bias_blk
    } else {
        embed_columns_1d(&d_bias_blk, total_cols, col_start)
    };

    Ok((d_input, d_weight_full, d_bias_full))
}

/// `partial: [rows, block_width]` を `[rows, total_cols]` の零行列の
/// `[col_start, col_start+block_width)` 列範囲へ埋め込む（[`affine_vjp`]
/// の重み勾配の列ブロック配置を復元するためのホスト側 scatter）。
fn embed_columns_2d(
    partial: &Tensor<f32>,
    rows: usize,
    total_cols: usize,
    col_start: usize,
) -> Tensor<f32> {
    let block_width = partial.shape().get(1).copied().unwrap_or(0);
    let partial_data = dense_vec(partial);
    let mut out = vec![0f32; rows * total_cols];
    for r in 0..rows {
        for c in 0..block_width {
            out[r * total_cols + col_start + c] = partial_data[r * block_width + c];
        }
    }
    build_tensor(out, &[rows, total_cols])
}

/// `partial: [block_width]` を `[total_cols]` の零ベクトルの
/// `[col_start, col_start+block_width)` 範囲へ埋め込む（[`affine_vjp`]
/// の bias 勾配の列ブロック配置を復元するためのホスト側 scatter）。
fn embed_columns_1d(partial: &Tensor<f32>, total_cols: usize, col_start: usize) -> Tensor<f32> {
    let block_width = partial.shape().first().copied().unwrap_or(0);
    let partial_data = dense_vec(partial);
    let mut out = vec![0f32; total_cols];
    out[col_start..col_start + block_width].copy_from_slice(&partial_data);
    build_tensor(out, &[total_cols])
}

/// 2 次元 `matmul` の転置。shape 検査は forward（`Var::matmul` →
/// `matmul_out_shape`）が済ませた 2 次元前提であり、`transpose(0, 1)`
/// は構造的に失敗しえない。それでも本番経路で `unwrap()`/`expect()`
/// を使わない方針（`.claude/rules/coding-rust.md`）のため、失敗時は
/// `debug_assert!` で契約違反を検知しつつ入力をそのまま返す
/// （到達すれば forward 側の shape 検査ロジックにバグがある）。
fn transpose2d(tensor: &Tensor<f32>) -> Tensor<f32> {
    match tensor.transpose(0, 1) {
        Ok(t) => t,
        Err(_) => {
            debug_assert!(
                false,
                "transpose2d: matmul VJP の rank-2 前提が崩れた（forward 側の契約違反）"
            );
            tensor.clone()
        }
    }
}

/// `MatMul(A, B)` の VJP: `dA = g @ Bᵀ`、`dB = Aᵀ @ g`
/// （`A: [m,k]`・`B: [k,n]`・`g: [m,n]`）。forward と同じ
/// `BackendOps::gemm_fp32_strict`（CPU は BLIS 並列 GEMM・CUDA/Metal はデバイス
/// GEMM。`gemm` と同じカーネルを使うが、CUDA の TF32 opt-in フラグ
/// 〈`set_cuda_tf32_gemm_enabled`〉には追従せず常に FP32 厳密で計算する。
/// `docs/cuda-tf32-optin-api-decision.md` 参照）を経由する。FMA 契約は各バックエンドの
/// `gemm` 既定契約に従う（`coding-rust.md` の FMA 契約統一方針。forward の
/// `Var::matmul` と同一カーネルを通るため経路間で分岐しない）。
///
/// `transpose2d`（`Tensor::transpose` の zero-copy stride view）で作った転置
/// オペランドはそのまま `ops.gemm_fp32_strict` へ渡す。
/// - CPU: 片側転置（NT/TN）かつ dense な転置格納（`strides() == [1, shape()[0]]`）と
///   判定できる場合に限り、`contiguous()` の再パックコピーを経由せず BLIS packing 側で
///   直接吸収する専用入口（`gemm_blis_parallel_nt`／`gemm_blis_parallel_tn`）へ分岐する。
///   両方転置（TT）・一般 stride（`narrow` 後の転置等）は `contiguous()` を経由する
///   （一般 stride 化はスコープ外。`docs/matmul-vjp-zero-copy-decision.md` §3.2・§4.2・
///   §4.3）。
/// - CUDA: 同型の NT/TN 専用入口（GPU 側 smem 転置カーネル → 既存 NN GEMM カーネル。
///   `CudaGemm::run_tiled_f32_nt`／`run_tiled_f32_tn`）を持つ。
/// - Metal: 同型の NT/TN 判定で classic strided カーネル入口
///   （`gemm::MetalGemm::dispatch_strided_bias_act_prepared`）へ分岐する。既存 NN 経路
///   （`dispatch_auto`）とは別カーネルのため数値契約は bit 一致ではなく REQ-2 統一
///   複合判定（`docs/matmul-vjp-zero-copy-decision.md` §4.4）。
///
/// エラーは fail-closed で `AutodiffError::Backend` として伝播し、
/// `eval::matmul` への暗黙フォールバックは設けない（forward と backward
/// で数値経路が分岐する判定迂回を作らないため。`.claude/rules/security.md` A08）。
fn matmul_vjp(
    ops: &dyn BackendOps,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Result<(Tensor<f32>, Tensor<f32>), AutodiffError> {
    if a.shape().len() == 2 && b.shape().len() == 2 {
        if let Some(grads) = matmul_vjp_one_wait(ops, a, b, g).map_err(AutodiffError::Backend)? {
            return Ok(grads);
        }
        let b_t = transpose2d(b);
        let a_t = transpose2d(a);
        let da = ops
            .gemm_fp32_strict(g, &b_t)
            .map_err(AutodiffError::Backend)?;
        let db = ops
            .gemm_fp32_strict(&a_t, g)
            .map_err(AutodiffError::Backend)?;
        return Ok((da, db));
    }

    // rank≥3（バッチ次元を含む）の matmul VJP（イシュー #1715）。
    // `transpose_last2`（末尾 2 軸のみ転置する zero-copy view。バッチ軸
    // は不変）で転置オペランドを作り、`gemm_batched_fp32_strict`
    // （`gemm_fp32_strict` のバッチ版。TF32 opt-in に追従しない）で
    // フル（broadcast 後）バッチ形状の勾配を計算したのち、
    // `reduce_batch_axes_f64` で `a`／`b` それぞれの元のバッチ形状
    // （broadcast されていた軸）へ `f64` アキュムレータで縮約する
    // （`.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64`
    // アキュムレータで統一する」）。バッチ形状が forward と同一
    // （broadcast なし）の場合は縮約が恒等になり per-batch 2 次元 VJP
    // と bit 一致する。
    let b_t = transpose_last2(b);
    let a_t = transpose_last2(a);
    let da_full = ops
        .gemm_batched_fp32_strict(g, &b_t)
        .map_err(AutodiffError::Backend)?;
    let db_full = ops
        .gemm_batched_fp32_strict(&a_t, g)
        .map_err(AutodiffError::Backend)?;
    let da = reduce_batch_axes_f64(&da_full, a.shape())?;
    let db = reduce_batch_axes_f64(&db_full, b.shape())?;
    Ok((da, db))
}

/// [`matmul_vjp_one_wait`] の戻り値 `(dA, dB)`。
type MatmulVjpOutput = (Tensor<f32>, Tensor<f32>);

/// rank 2 の [`matmul_vjp`] の 2 本を積み、完了待ち 1 回で読み戻す。
///
/// 積む GEMM は `gemm_fp32_strict` の片側転置と同じカーネルなので `to_bits` 一致する。別のカーネルに
/// なりうる形（連続でない view・長さ 1 以下の次元）と、常駐 forward を使わない backend・未対応の
/// backend では `None` を返し、呼び出し側が 1 本ずつ待つ。
fn matmul_vjp_one_wait(
    ops: &dyn BackendOps,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Result<Option<MatmulVjpOutput>, BackendError> {
    let same_kernel = [a, b, g]
        .iter()
        .all(|t| t.is_contiguous() && t.shape().iter().all(|&d| d > 1));
    let Some(mem) = ops
        .memory_ops()
        .filter(|_| same_kernel && crate::conv_backward_resident::batched_readback_enabled(ops))
    else {
        return Ok(None);
    };
    let (a_dev, b_dev, g_dev) = (mem.upload(a)?, mem.upload(b)?, mem.upload(g)?);
    let mut da = mem.alloc_zeroed(a.shape())?;
    let mut db = mem.alloc_zeroed(b.shape())?;
    let token = DispatchFailureCell::new();
    let (row, trans) = (DeviceMatrixLayout::RowMajor, DeviceMatrixLayout::Transposed);
    let a_view = DeviceBufferView::new(&a_dev, 0, a.shape())?;
    let b_view = DeviceBufferView::new(&b_dev, 0, b.shape())?;
    let g_view = DeviceBufferView::new(&g_dev, 0, g.shape())?;
    let encoded = ops
        .gemm_fp32_strict_into_device_tracked(g_view, row, b_view, trans, &mut da, 0, None, &token)
        .and_then(|_| {
            ops.gemm_fp32_strict_into_device_tracked(
                a_view, trans, g_view, row, &mut db, 0, None, &token,
            )
        });
    match encoded {
        Ok(_) => {}
        // 1 本目だけ積まれていても書き先と token ごと捨ててよい。値は使わず待つ版で計算し直し、
        // buffer は backend が完了まで保持する（docs/autodiff-conv-pool-fused-op-design.md §6.1）。
        Err(BackendError::Unsupported(_)) => return Ok(None),
        Err(e) => return Err(e),
    }
    let host = mem.download_many(&[&da, &db])?;
    if let Some(e) = token.take() {
        return Err(e);
    }
    let [da, db] = <[_; 2]>::try_from(host).map_err(|h| {
        BackendError::KernelLaunchFailed(format!(
            "matmul VJP: download_many returned {} tensors",
            h.len()
        ))
    })?;
    Ok(Some((da, db)))
}

/// [`matmul_vjp`] の rank≥3 経路が使う、末尾 2 軸のみを転置する
/// zero-copy view（イシュー #1715）。バッチ軸（先頭 rank−2 軸）は
/// 不変のまま、行列積の m/k・k/n に相当する末尾 2 軸だけを入れ替える
/// （`transpose2d` の 2 次元専用版をバッチ次元へ一般化したもの）。
/// `tensor.shape().len() < 2` は forward（`Var::matmul` →
/// `matmul_out_shape`）が rank≥2 を保証済みのため構造的に到達しない
/// （`transpose2d` と同じ `debug_assert!` + フォールバック方針）。
fn transpose_last2(tensor: &Tensor<f32>) -> Tensor<f32> {
    let rank = tensor.shape().len();
    if rank < 2 {
        debug_assert!(
            false,
            "transpose_last2: matmul VJP の rank≥2 前提が崩れた（forward 側の契約違反）"
        );
        return tensor.clone();
    }
    match tensor.transpose(rank - 2, rank - 1) {
        Ok(t) => t,
        Err(_) => {
            debug_assert!(
                false,
                "transpose_last2: transpose が失敗した（forward 側の契約違反）"
            );
            tensor.clone()
        }
    }
}

/// [`matmul_vjp`] のバッチ軸縮約専用ヘルパー。
///
/// `g`（`ops.gemm_batched_fp32_strict` が返す broadcast 後フル
/// バッチ形状の勾配）を、`target_shape`（`a`／`b` 自身の broadcast 前
/// バッチ形状）へ、先頭のバッチ軸（末尾 2 軸＝行列積の m/k・k/n に
/// 相当する軸は broadcast されない契約のため対象外）についてのみ和を
/// 取って縮約する。`reduce_to_shape`（`f32` 逐次和。bias 縮約以外の
/// 一般 broadcast 用）とはアキュムレータの数値方式が異なる別関数と
/// して独立に保つ: 本関数は要素を直接 `f64` へ昇格して縮約全体を
/// `f64` で行い、最後に 1 回だけ `f32` へ downcast する
/// （`.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64`
/// アキュムレータで統一する」方針をバッチ軸縮約にも適用する）。
///
/// 空の勾配から `target_shape` のゼロテンソルを復元する経路は、`g` が
/// 空でも `target_shape` 自体は確保可能とは限らない（例: 1 要素を
/// `[1, H, 1]`〈H = isize::MAX / 4 + 1〉へ broadcast した `a` と空の
/// `b = [0, 1, 1]` では `da_full = [0, H, 1]` は空だが縮約先は H 個の
/// f32）ため、`Tensor::zeros` の確保前検証（バイトサイズ ≤ isize::MAX）
/// を型付きエラーとして伝播する。
fn reduce_batch_axes_f64(
    g: &Tensor<f32>,
    target_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let g_shape = g.shape().to_vec();
    if g_shape == target_shape {
        return Ok(g.clone());
    }
    debug_assert!(
        g_shape.len() >= target_shape.len(),
        "reduce_batch_axes_f64: broadcast 後 shape の rank は入力 rank 以上のはず（契約違反）"
    );
    // 勾配が空（いずれかの軸が 0 サイズ）なら縮約結果は `target_shape` のゼロ
    // テンソルで確定するため、軸ごとの縮約ループへ入らずに返す。空の `k`／`m` 軸を
    // 持つ入力は実データなしで巨大なバッチ軸（例: `a = [1, 0, 1]`・
    // `b = [2^40, 1, 0]`）を構成でき、`inner == 0` でも `axis_len` 回の空ループを
    // 回すと最適化なしビルドで実質停止する。
    if g.numel() == 0 {
        return Tensor::zeros(target_shape)
            .map_err(|err| AutodiffError::Backend(BackendError::ShapeMismatch(err)));
    }

    let data = dense_vec(g);
    // 数値部分は tensor-core の共有核（イシュー #4381 で純移設。常駐チェーンの Conv2d backward と同じ関数）。
    let out = fandhe_ai_tensor_core::grad_reduce_ref::reduce_axes_to_target_f64(
        &data,
        &g_shape,
        target_shape,
    )
    .map_err(|err| AutodiffError::Backend(BackendError::ShapeMismatch(err)))?;
    Ok(build_tensor(out, target_shape))
}

/// ブロードキャストの逆演算。`add`/`mul` の VJP が返す勾配は forward
/// 出力の shape（ブロードキャスト後）を持つため、元の入力 shape
/// （`target_shape`）へ縮約する必要がある。NumPy 風ブロードキャスト
/// は「先頭に新設された軸」と「入力側が size 1 だった軸」を複製する
/// ため、その逆演算は同じ軸集合を合計で潰せばよい（PoC-v2-2 の
/// `sum_rows_data` を任意 shape・任意軸へ一般化した実装）。
fn reduce_to_shape(g: &Tensor<f32>, target_shape: &[usize]) -> Tensor<f32> {
    let g_shape = g.shape().to_vec();
    if g_shape == target_shape {
        return g.clone();
    }
    debug_assert!(
        g_shape.len() >= target_shape.len(),
        "reduce_to_shape: broadcast 後 shape の rank は入力 rank 以上のはず（契約違反）"
    );
    let rank_diff = g_shape.len() - target_shape.len();
    let mut padded_target = vec![1usize; rank_diff];
    padded_target.extend_from_slice(target_shape);

    let mut data = dense_vec(g);
    let mut cur_shape = g_shape;
    for axis in 0..cur_shape.len() {
        if padded_target[axis] == 1 && cur_shape[axis] != 1 {
            let outer: usize = cur_shape[..axis].iter().product();
            let axis_len = cur_shape[axis];
            let inner: usize = cur_shape[axis + 1..].iter().product();
            let mut reduced = vec![0f32; outer * inner];
            for o in 0..outer {
                for a in 0..axis_len {
                    for i in 0..inner {
                        let src = (o * axis_len + a) * inner + i;
                        reduced[o * inner + i] += data[src];
                    }
                }
            }
            data = reduced;
            cur_shape[axis] = 1;
        }
    }
    build_tensor(data, target_shape)
}

/// bias 勾配専用の縮約ディスパッチ。
///
/// `Op::LinearResident` は resident 経由の成功時（`outcome.bias_filled`）
/// `eval::reduce_bias_grad_rows`（`f64` アキュムレータ。ホスト経路）・GPU カーネル
/// `gemm_bias_grad_reduce_f32`（binary64 加算の 64bit 整数エミュレーション。ホストと
/// bit 一致）のいずれかで bias を計算する（`docs/backend-metal-command-batching-
/// design.md` §10.8）。`outcome.bias_filled == false`（CPU／CUDA 等 resident 非対応
/// バックエンド、または weight tying で bias 自身が非 resident 扱いになった場合の
/// フォールバック）でも同じ縮約方式を使い、`[1e8, 1.0, -1e8]` のような相殺入力で
/// 実行環境により結果が食い違わないようにする（`g` の単純な `f32` 逐次和
/// `reduce_to_shape` は使わない）。`Op::LinearAct` にも同じ理由で適用する。
///
/// `Op::Add(a, b)` の `da`／`db` 双方も本関数へ委譲する（可換なので bias がどちらの
/// 引数に来ても対称）: `nn::Linear` の既定 forward 経路（`LinearVars::forward`。
/// `matmul → add` の非融合合成）が `Op::Add` の VJP を経由するため、同じ `Linear`
/// 層が `LinearVars::forward`・`forward_with_activation`（`Op::LinearAct`）・
/// `DeviceParamStore::linear_forward_with_activation`（`Op::LinearResident`）の
/// いずれで forward されても bias 勾配の数値方式が揃う。`Op::Add` は bias 以外の
/// 一般的な broadcast にも使われるため、下記の適用条件を満たさない呼び出しは
/// 既存の `reduce_to_shape`（`f32` 逐次和・任意 rank・任意軸対応）へ委譲する。
///
/// 適用条件は `g` が rank-2 `[m, n]` かつ `target_shape` が「軸 0（行／batch 軸）
/// 方向の縮約」を表す形状（末尾次元が `n` と一致し、それより前の全次元が `1`。
/// 典型例: `[n]`・`[1, n]`）の場合に限る。`eval::reduce_bias_grad_rows` は
/// 「rank-2 入力を行 `0..m` で縮約し列ごとの和を返す」固定の契約のため、
/// **軸 1（列）方向を縮約する broadcast 形状（例: `g: [2, 2]` に対する
/// `target_shape: [2, 1]`）には適用できない**（異なる縮約軸の結果を返し値そのものが
/// 誤りになる。回帰テスト `reduce_bias_grad_does_not_misapply_row_reduction_to_
/// column_broadcast_bias` 参照）。総要素数の一致だけでは検出できないため
/// （`[2, 1]` も総要素数 `2` で列数 `2` と一致する）shape 構造を見る。
/// `nn::Linear` は bias を `[out_features]` 厳密一致にしか構築しないため軸 1 縮約の
/// broadcast bias には到達せず、`pub(crate) fn linear_act` の直接呼び出しと
/// `Var::add` への非 bias 形状 broadcast に限られる。
fn reduce_bias_grad(g: &Tensor<f32>, target_shape: &[usize]) -> Tensor<f32> {
    let g_shape = g.shape();
    let is_row_axis_reduction = g_shape.len() == 2
        && target_shape.last() == Some(&g_shape[1])
        && target_shape[..target_shape.len().saturating_sub(1)]
            .iter()
            .all(|&d| d == 1);
    if is_row_axis_reduction {
        let data = eval::reduce_bias_grad_rows(g);
        return build_tensor(data, target_shape);
    }
    reduce_to_shape(g, target_shape)
}

/// 同 shape の 2 テンソルに対する要素ごとの条件付き選択
/// （`g` をそのまま通すか 0 にするかを `mask_src` の値で決める）。
/// `Relu` の VJP（`g ⊙ 1[x > 0]`）専用の最小実装。
///
/// reuse 学習（`DeviceParamStore` 経由・`Op::LinearResident`）の backward では、
/// 下流層の VJP が返す `d_input = transpose2d(&tmp)` が stride `[1, m]` の
/// ゼロコピー転置 view で、単一寄与なら `backward.rs::accumulate` がコピーせず
/// そのまま `upstream` になる。`dense_vec`（`eval::dense_vec` → `contiguous()`）は
/// 非連続入力を要素ごと `get(&index)`（rank・軸ごとの範囲検査を伴う）で走査するため連続入力比で大幅に劣化する
/// （実測は `docs/perf/train-reuse-relu-mask-stride.md`）。
///
/// `g`・`mask_src`（`Op::LinearAct`／`Op::LinearResident` では `out_value` が
/// `materialize_fallible` 経由で view になりうる）の双方を独立に
/// [`Tensor::as_view_slice`]（全 strides が非負な限り `contiguous()` を経由せず
/// storage を借用で読む。真に contiguous なケースも同じ formula で読める）で読み、
/// 出力を 1 パス（確保 1 回）で構築し、`Tensor::new` へムーブして複製しない。`as_view_slice` が `None`
/// （負 stride 等。現行公開 API の `transpose`/`narrow`/`broadcast_to` は負 stride を
/// 生成しないため到達しないが fail-safe）の場合や shape 不一致・オフセット計算の
/// オーバーフロー等、想定外の状態を検知した場合は、静かに 0 で埋めたり判定を
/// 迂回したりせず、`dense_vec` を使う走査へ**経路全体を丸ごと**フォールバックする
/// （数値的に同一のコピー経路であり、`.claude/rules/security.md` A08 が禁じる
/// 判定迂回ではない）。出力は算術なしの要素ごとの選択のため bit 同一を維持する。
pub(crate) fn elementwise_mul_mask(
    g: &Tensor<f32>,
    mask_src: &Tensor<f32>,
    keep: impl Fn(f32) -> bool,
) -> Tensor<f32> {
    let shape = g.shape().to_vec();
    if let Some(out) = try_elementwise_mul_mask_strided(g, mask_src, &shape, &keep) {
        return mask_out_into_tensor(out, &shape);
    }
    let g_data = dense_vec(g);
    let mask_data = dense_vec(mask_src);
    let out: Vec<f32> = g_data
        .iter()
        .zip(mask_data.iter())
        .map(|(&gv, &mv)| if keep(mv) { gv } else { 0.0 })
        .collect();
    build_tensor(out, &shape)
}

/// 出力 `Vec` を複製せず `Tensor` へムーブする。
/// 長さが shape の要素数と一致しない契約違反時は 0 埋めの `build_tensor` へ落とす。
fn mask_out_into_tensor(out: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    let numel = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    if numel != Some(out.len()) {
        return build_tensor(out, shape);
    }
    match Tensor::new(out, shape) {
        Ok(t) => t,
        Err(_) => {
            debug_assert!(false, "mask_out_into_tensor: 長さ検査後の Tensor::new 失敗");
            Tensor::scalar(0.0)
        }
    }
}

/// [`elementwise_mul_mask`] の stride 対応主経路。読み出しに失敗しうる
/// 要因（shape 不一致・オフセット計算オーバーフロー）を検出した場合は
/// `None` を返し、呼び出し元が `dense_vec` 経路へ丸ごとフォールバック
/// する（部分的に誤った値を返さない）。
fn try_elementwise_mul_mask_strided(
    g: &Tensor<f32>,
    mask_src: &Tensor<f32>,
    shape: &[usize],
    keep: &impl Fn(f32) -> bool,
) -> Option<Vec<f32>> {
    if mask_src.shape() != shape {
        // 既存実装（`dense_vec` の zip）は shape 不一致時に短い方へ
        // 暗黙に切り詰めていた。多次元 index による読み出しはこの
        // 前提を要求するため、不一致時は無条件でフォールバックし
        // 既存の暗黙切り詰め挙動をそのまま保つ。
        return None;
    }
    let numel: usize = shape.iter().product();
    let g_op = MaskReadOperand::classify(g);
    let mask_op = MaskReadOperand::classify(mask_src);

    // fresh 経路（`Op::Relu`／`Op::LinearAct` の `upstream` が
    // `matmul_vjp` の連続な GEMM 出力である通常ケース）を含む、
    // 両オペランドとも連続な最頻ケースの高速経路。`read(idx, flat)`
    // 経由の enum ディスパッチ・オフセット計算を経由せず、借用スライス
    // 2 本の `zip`／`map`／`collect` に落とすことでコンパイラの自動
    // ベクトル化を妨げない（`MaskReadOperand::read` 経由の一般化した
    // 経路は非連続 view 専用に限定する）。
    if let (MaskReadOperand::Contig(g_s), MaskReadOperand::Contig(m_s)) = (&g_op, &mask_op) {
        let mut out = fandhe_ai_tensor_core::alloc::take_cleared_f32(numel);
        out.extend(
            g_s.iter()
                .zip(m_s.iter())
                .map(|(&gv, &mv)| if keep(mv) { gv } else { 0.0 }),
        );
        return Some(out);
    }

    if shape.len() == 2 {
        let (rows, cols) = (shape[0], shape[1]);
        // reuse backward の実際のホットパス（下流層 d_input が
        // `transpose2d` のゼロコピー view・上流層 `out_value` は連続な
        // forward 記録値、またはその逆）を狙い撃ちした専用経路。片方が
        // `Contig`（行優先の連続スライスを直接インデックス）・片方が
        // `View`（行ごとの基準オフセット `i * s0` を 1 回だけ計算し、
        // 列方向は `+ j * s1` の加算のみ）に限定して読み出すことで、
        // 一般化した `MaskReadOperand::read` 経由（列ごとに strides を
        // ゼロから内積するオーバーヘッド）より高速化する（実測は
        // `docs/perf/train-reuse-relu-mask-stride.md` §5）。
        if let (
            MaskReadOperand::Contig(g_s),
            MaskReadOperand::View {
                span: m_span,
                strides: m_strides,
            },
        ) = (&g_op, &mask_op)
        {
            let (ms0, ms1) = (m_strides[0], m_strides[1]);
            let mut out = fandhe_ai_tensor_core::alloc::take_cleared_f32(numel);
            for i in 0..rows {
                let row_start = i * cols;
                let g_row = g_s.get(row_start..row_start + cols)?;
                let m_base = i * ms0;
                for (j, &gv) in g_row.iter().enumerate() {
                    let mv = *m_span.get(m_base + j * ms1)?;
                    out.push(if keep(mv) { gv } else { 0.0 });
                }
            }
            return Some(out);
        }
        if let (
            MaskReadOperand::View {
                span: g_span,
                strides: g_strides,
            },
            MaskReadOperand::Contig(m_s),
        ) = (&g_op, &mask_op)
        {
            let (gs0, gs1) = (g_strides[0], g_strides[1]);
            let mut out = fandhe_ai_tensor_core::alloc::take_cleared_f32(numel);
            for i in 0..rows {
                let row_start = i * cols;
                let m_row = m_s.get(row_start..row_start + cols)?;
                let g_base = i * gs0;
                for (j, &mv) in m_row.iter().enumerate() {
                    let gv = *g_span.get(g_base + j * gs1)?;
                    out.push(if keep(mv) { gv } else { 0.0 });
                }
            }
            return Some(out);
        }
    }

    let mut out = fandhe_ai_tensor_core::alloc::take_cleared_f32(numel);

    if shape.len() == 2 {
        // 上記 2 分岐（片方 `Contig`・片方 `View`）に該当しない rank-2
        // （両方 `View`／`Owned` を含むケース）向けの一般経路。固定長
        // 2 要素の index 配列のみでスタック上で完結し、一般 N-d 経路の
        // `Vec<usize>` 繰り上げより軽い。
        let (rows, cols) = (shape[0], shape[1]);
        for i in 0..rows {
            for j in 0..cols {
                let idx = [i, j];
                let flat = i * cols + j;
                let gv = g_op.read(&idx, flat)?;
                let mv = mask_op.read(&idx, flat)?;
                out.push(if keep(mv) { gv } else { 0.0 });
            }
        }
        return Some(out);
    }

    // 一般 N-d: index ベクタを行優先（最終軸が最速）で繰り上げる。
    let mut idx = vec![0usize; shape.len()];
    for flat in 0..numel {
        let gv = g_op.read(&idx, flat)?;
        let mv = mask_op.read(&idx, flat)?;
        out.push(if keep(mv) { gv } else { 0.0 });
        for axis in (0..shape.len()).rev() {
            idx[axis] += 1;
            if idx[axis] < shape[axis] {
                break;
            }
            idx[axis] = 0;
        }
    }
    Some(out)
}

/// [`elementwise_mul_mask`] が読む 1 オペランド分の抽象。
///
/// `as_slice()`（真に contiguous）が成功すれば `Contig` として最優先で扱う
/// （全 contig 高速経路・rank-2／一般 N-d 経路いずれからも `flat` 添字で直接読める）。
/// 次に `as_view_slice()`（`transpose`/`narrow`/`broadcast_to` の非負 stride view を
/// 含む）が成功すれば `View` として **`usize` へ変換済みの** strides 付きで借用を
/// 保持する。いずれも失敗した場合のみ `dense_vec`（コピー）を保持する `Owned` へ
/// フォールバックする。
///
/// `View` のオフセット計算（[`Self::read`]）は要素ごとの `checked_*`／`isize`↔`usize`
/// 変換を経由せず、プレーンな `usize` 乗算・加算のみを行う。安全性の根拠:
/// `as_view_slice()` が `Some` を返した時点で全 strides が非負と確定しており
/// （`classify` で 1 回だけ `usize` へ変換）、同メソッドは
/// `span = 1 + Σ (shape_i − 1)·stride_i` を `checked_add`/`checked_mul` で検証済み。
/// したがって shape 範囲内の任意の `idx` に対し `Σ idx_i·stride_i < span ==
/// span.len()` が保証される。境界外アクセスの検出は最終的な `span.get(off)` の
/// 1 回の `Option` 判定に集約し、`None` になった場合のみ
/// `try_elementwise_mul_mask_strided` 全体が `dense_vec` 経路へフォールバックする
/// （`.claude/rules/coding-rust.md` の `unwrap`／`expect` 非使用方針を保ちつつ、
/// 要素ごとの checked 演算による速度低下を避ける。
/// `docs/perf/train-reuse-relu-mask-stride.md` §5 参照）。
enum MaskReadOperand<'a> {
    Contig(&'a [f32]),
    View {
        span: &'a [f32],
        strides: Vec<usize>,
    },
    Owned(Vec<f32>),
}

impl<'a> MaskReadOperand<'a> {
    fn classify(t: &'a Tensor<f32>) -> Self {
        if let Some(s) = t.as_slice() {
            return MaskReadOperand::Contig(s);
        }
        if let Some(span) = t.as_view_slice() {
            // `as_view_slice()` が `Some` を返した時点で strides は
            // 全て非負が保証されるため、この `usize::try_from` は
            // 通常失敗しない。万一の不整合（`Tensor` 側の契約違反）
            // に備え、フォールバック先である `Owned` へ迂回する。
            let strides: Option<Vec<usize>> = t
                .strides()
                .iter()
                .map(|&s| usize::try_from(s).ok())
                .collect();
            if let Some(strides) = strides {
                return MaskReadOperand::View { span, strides };
            }
        }
        MaskReadOperand::Owned(dense_vec(t))
    }

    /// `Contig`／`Owned` の場合は `flat`（行優先の平坦 index。
    /// `as_slice()`／`dense_vec` の走査順と一致）で、`View` の場合は
    /// `idx`（strides との内積でオフセットを計算。プレーン `usize`
    /// 演算のみ・型定義側 doc 参照）で読む。境界外アクセスを検知
    /// した場合（`View` の `span.get` が `None` を返す場合。通常到達
    /// しない防御的経路）は `None` を返し、呼び出し元の
    /// `try_elementwise_mul_mask_strided` 全体を `dense_vec` 経路へ
    /// フォールバックさせる。両オペランドとも `Contig` の最頻ケースは
    /// この汎用経路を経由せず、呼び出し元の専用高速経路で処理する
    /// （enum ディスパッチのオーバーヘッドを避けるため）。
    #[inline]
    fn read(&self, idx: &[usize], flat: usize) -> Option<f32> {
        match self {
            MaskReadOperand::Contig(s) => s.get(flat).copied(),
            MaskReadOperand::View { span, strides } => {
                let mut off = 0usize;
                for (&i, &s) in idx.iter().zip(strides.iter()) {
                    off += i * s;
                }
                span.get(off).copied()
            }
            MaskReadOperand::Owned(v) => v.get(flat).copied(),
        }
    }
}

/// `Tanh` の VJP 係数 `1 - tanh(x)^2` を forward 記録値 `out_value`
/// （= `tanh(x)`）から計算する（再計算を避ける）。
fn tanh_grad_factor(out_value: &Tensor<f32>) -> Tensor<f32> {
    let shape = out_value.shape().to_vec();
    let data = dense_vec(out_value);
    let out: Vec<f32> = data.iter().map(|&v| 1.0 - v * v).collect();
    build_tensor(out, &shape)
}

/// `Sigmoid` の VJP 係数 `sigmoid(x) * (1 - sigmoid(x))` を forward
/// 記録値 `out_value`（= `sigmoid(x)`）から計算する（TASK-9.1b・#92。
/// `tanh_grad_factor` と同型の out_value 再利用パターン）。
fn sigmoid_grad_factor(out_value: &Tensor<f32>) -> Tensor<f32> {
    let shape = out_value.shape().to_vec();
    let data = dense_vec(out_value);
    let out: Vec<f32> = data.iter().map(|&v| v * (1.0 - v)).collect();
    build_tensor(out, &shape)
}

/// `Op::Softmax` の VJP 本体: `dx = y ⊙ (g − Σ_dim(g ⊙ y))`。
/// `eval::softmax_along`／`log_softmax_along` と同じ「外側（outer）×
/// 走査軸（axis_len）× 内側（inner）」の 3 段走査（`dim` は forward
/// 側で範囲検査済みの前提）。`Σ_dim(g ⊙ y)` の要素積は `f32` で確定
/// してから `f64` へ昇格して蓄積し（`.claude/rules/coding-rust.md`
/// 「勾配の長軸縮約の要素積は f32 で確定してから f64 へ昇格」）、
/// `g` からの減算・`y` との最終乗算も（`log_softmax_vjp_along` と同じ
/// 理由で）`f64` のまま保持し、最終書き出しで 1 回だけ `f32` へ
/// downcast する（縮約値を先に `f32` へ戻すと、有限の `f32` 入力でも
/// 減算・乗算の結果が overflow しうるため）。
pub(crate) fn softmax_vjp_along(
    out_value: &Tensor<f32>,
    upstream: &Tensor<f32>,
    axis: usize,
) -> Tensor<f32> {
    let shape = out_value.shape().to_vec();
    // `log_softmax_vjp_along` 直下と同じ早期 return（部分積オーバー
    // フロー回避。`eval::softmax_along` 冒頭のコメント参照）。
    if shape.contains(&0) {
        return build_tensor(Vec::new(), &shape);
    }
    let y = dense_vec(out_value);
    let g = dense_vec(upstream);
    // 数値核（f64 アキュムレータ・要素積は f32 確定後に昇格・最終書き出しで 1 回だけ f32 へ downcast）は
    // `tensor-core` の `attention_grad_ref::softmax_vjp_rows`（イシュー #4390 で逐語移設。常駐チェーンの
    // MultiheadAttention backward 部品〈backend-cpu〉と共有して bit 一致を構造で保つ）。
    let out = fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows(&y, &g, &shape, axis);
    build_tensor(out, &shape)
}

/// `Op::LogSoftmax` の VJP 値の 3 分岐 dispatch（イシュー #3077 で
/// `Op::LogSoftmax` 腕から切り出し。1 階の挙動・値は不変）。
/// `BackendOps::log_softmax_backward`（イシュー #1949）を優先し、
/// `Unsupported` のときのみホスト参照実装 [`log_softmax_vjp_along`] へ
/// フォールバックし、それ以外のエラーは伝播する（`Op::NllLoss` と同型の
/// 3 分岐。判定迂回経路を作らない。`.claude/rules/security.md` A08）。
/// 1 階 `vjp` と、子テープ方式高階微分（`create_graph.rs` の V3。
/// `docs/autodiff-higher-order-grad-decision.md` §21.3・§23）の値計算が
/// 共有し、CUDA でも `cg.grad` の値を 1 階と bit 同一に保つ。
pub(crate) fn log_softmax_vjp_dispatch(
    ops: &dyn BackendOps,
    out_value: &Tensor<f32>,
    upstream: &Tensor<f32>,
    dim: usize,
) -> Result<Tensor<f32>, AutodiffError> {
    match ops.log_softmax_backward(out_value, upstream, dim) {
        Ok(da) => {
            if da.shape() != out_value.shape() {
                return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
                    fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                        lhs: da.shape().to_vec(),
                        rhs: out_value.shape().to_vec(),
                    },
                )));
            }
            Ok(da)
        }
        Err(BackendError::Unsupported(_)) => Ok(log_softmax_vjp_along(out_value, upstream, dim)),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// `Op::LogSoftmax` の VJP 本体: `dx = g − exp(y) ⊙ Σ_dim(g)`。
/// `softmax_vjp_along` と同じ 3 段走査・f64 縮約方針（本関数の縮約は
/// 要素積ではなく単純和のため、`g` の各要素をそのまま `f64` へ昇格して
/// 蓄積する）。`Σ_dim(g)` との乗算（`exp(y) ⊙ Σ_dim(g)`）・`g` からの
/// 減算も f64 のまま行い、最終書き出しで 1 回だけ `f32` へ downcast
/// する（縮約値を先に `f32` へ戻すと、有限の `f32` 入力でも乗算結果が
/// overflow しうるため）。
pub(crate) fn log_softmax_vjp_along(
    out_value: &Tensor<f32>,
    upstream: &Tensor<f32>,
    axis: usize,
) -> Tensor<f32> {
    let shape = out_value.shape().to_vec();
    // `softmax_vjp_along` 直上と同じ早期 return（部分積オーバーフロー
    // 回避。`eval::softmax_along` 冒頭のコメント参照）。
    if shape.contains(&0) {
        return build_tensor(Vec::new(), &shape);
    }
    let outer: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let y = dense_vec(out_value);
    let g = dense_vec(upstream);
    let mut out = vec![0f32; y.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut sum_acc: f64 = 0.0;
            for a in 0..axis_len {
                let idx = (o * axis_len + a) * inner + i;
                sum_acc += g[idx] as f64;
            }
            // `sum_acc`（f64）を乗算前に `f32` へ downcast すると、
            // `exp(y) * sum_g` が有限の `f32` 入力でも overflow しうる
            // （例: `y=[0,0]`・上流勾配 `g=[2e38,2e38]` で正しい入力勾配
            // `[0,0]` が `[-inf,-inf]` になる）。`.claude/rules/
            // coding-rust.md` の f64 アキュムレータ契約に従い、
            // `exp(y)` との乗算・`g` からの減算まで f64 で保持し、
            // 最終書き出しでのみ `f32` へ downcast する。
            for a in 0..axis_len {
                let idx = (o * axis_len + a) * inner + i;
                let d = g[idx] as f64 - (y[idx].exp() as f64) * sum_acc;
                out[idx] = d as f32;
            }
        }
    }
    build_tensor(out, &shape)
}

/// [`avg_pool2d_vjp`]／[`adaptive_avg_pool2d_vjp`] が共有する、窓添字
/// から入力座標を符号安全に逆算するヘルパー（`backend-cpu::pooling::
/// window_input_pos` と同型の式。クレートが異なるため複製する。
/// イシュー #1728）。`pos = out_idx*stride + k*dilation - padding` を
/// `checked_*` のみで計算し、`padding` を超える減算はアンダーフロー
/// として `None` を返す。
pub(crate) fn pool_window_input_pos(
    out_idx: usize,
    stride: usize,
    k: usize,
    dilation: usize,
    padding: usize,
) -> Option<usize> {
    let base = out_idx.checked_mul(stride)?;
    let offset = k.checked_mul(dilation)?;
    let sum = base.checked_add(offset)?;
    sum.checked_sub(padding)
}

/// [`Op::AvgPool2d`] の VJP 本体（イシュー #1728・設計 `docs/pooling-
/// ops-design.md` §8）。
///
/// 出力（`oh`, `ow`）を row-major で走査し、各出力位置の窓に属する
/// 入力位置へ `upstream[oh,ow] / divisor` を `f64` アキュムレータ配列
/// （`numel(input)`）へ加算し、最後に 1 回だけ `f32` へ downcast する。
/// これは設計 doc §8「入力位置ごとに、それを含む窓を `(oh, ow)`
/// row-major 順に走査」と**加算順が同一**である——特定の入力位置
/// `p` への加算は、出力を row-major で辿るあいだ `p` を含む窓へ
/// 到達するたびに発生するため、`p` への加算列は常に `(oh, ow)`
/// row-major 順になる（浮動小数点和は特定アキュムレータへの加算列の
/// 順序のみに依存し、外側ループの構造には依存しない）。forward
/// （`avg_pool2d`）と同じ divisor 規約（`count_include_pad`）を使う。
pub(crate) fn avg_pool2d_vjp(
    upstream: &Tensor<f32>,
    input_shape: &[usize],
    params: &Pool2dParams,
    count_include_pad: bool,
) -> Result<Tensor<f32>, AutodiffError> {
    if input_shape.len() != 4 {
        return Err(AutodiffError::Shape(ShapeError::RankMismatch {
            expected: 4,
            actual: input_shape.len(),
        }));
    }
    let upstream = upstream.contiguous();
    let out_shape = upstream.shape().to_vec();
    if out_shape.len() != 4 {
        return Err(AutodiffError::Shape(ShapeError::RankMismatch {
            expected: 4,
            actual: out_shape.len(),
        }));
    }
    let (n_batch, c_ch, h_out, w_out) = (out_shape[0], out_shape[1], out_shape[2], out_shape[3]);
    let (h_in, w_in) = (input_shape[2], input_shape[3]);
    let [kh, kw] = params.kernel_size();
    let [sh, sw] = params.stride();
    let [ph, pw] = params.padding();
    let [dh, dw] = params.dilation();

    let in_numel: usize = input_shape.iter().product();
    let mut acc = vec![0f64; in_numel];
    for n in 0..n_batch {
        for c in 0..c_ch {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut count: usize = 0;
                    for kh_ in 0..kh {
                        let Some(h) =
                            pool_window_input_pos(oh, sh, kh_, dh, ph).filter(|&h| h < h_in)
                        else {
                            continue;
                        };
                        for kw_ in 0..kw {
                            let Some(w) =
                                pool_window_input_pos(ow, sw, kw_, dw, pw).filter(|&w| w < w_in)
                            else {
                                continue;
                            };
                            let _ = (h, w);
                            count += 1;
                        }
                    }
                    let divisor = if count_include_pad {
                        kh.checked_mul(kw)
                            .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?
                    } else {
                        count
                    };
                    // divisor == 0 は forward の `pool2d_out_shape` 空窓
                    // 拒否検査が成立している限り到達しない（契約違反の
                    // 安全側フォールバック。`max_pool2d` VJP の
                    // `AutodiffError::Backward` と同方針）。
                    if divisor == 0 {
                        return Err(AutodiffError::Backward(
                            "Op::AvgPool2d の VJP: divisor が 0（空窓・契約違反）".into(),
                        ));
                    }
                    let g = upstream.get(&[n, c, oh, ow]).ok_or_else(|| {
                        AutodiffError::Backend(BackendError::ShapeMismatch(
                            ShapeError::ShapeMismatch {
                                lhs: vec![n, c, oh, ow],
                                rhs: out_shape.clone(),
                            },
                        ))
                    })?;
                    let contrib = f64::from(g) / divisor as f64;
                    for kh_ in 0..kh {
                        let Some(h) =
                            pool_window_input_pos(oh, sh, kh_, dh, ph).filter(|&h| h < h_in)
                        else {
                            continue;
                        };
                        for kw_ in 0..kw {
                            let Some(w) =
                                pool_window_input_pos(ow, sw, kw_, dw, pw).filter(|&w| w < w_in)
                            else {
                                continue;
                            };
                            let idx = ((n * c_ch + c) * h_in + h) * w_in + w;
                            acc[idx] += contrib;
                        }
                    }
                }
            }
        }
    }
    let out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    Tensor::new(out, input_shape).map_err(AutodiffError::Shape)
}

/// [`Op::AvgPool3d`] の VJP 本体（1 階 `Tape::backward` の腕と `create_graph` の V3 ホスト値
/// （`create_graph/pool.rs`。イシュー #3085）が共有する単一情報源）。レイアウトを再構築し共有カーネル
/// `avg_pool3d_vjp_host`（`f64` アキュムレータ・1 回 downcast）へ委譲する。
pub(crate) fn avg_pool3d_vjp(
    upstream: &Tensor<f32>,
    input_shape: &[usize],
    params: &fandhe_ai_tensor_core::pool3d::Pool3dParams,
    count_include_pad: bool,
) -> Result<Tensor<f32>, AutodiffError> {
    let layout = fandhe_ai_tensor_core::pool3d::pool3d_layout(input_shape, params)
        .map_err(AutodiffError::Shape)?;
    let upstream_c = upstream.contiguous();
    if upstream_c.shape() != layout.out_shape() {
        return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
            lhs: upstream_c.shape().to_vec(),
            rhs: layout.out_shape().to_vec(),
        }));
    }
    let data = fandhe_ai_tensor_core::pool3d::avg_pool3d_vjp_host(
        &upstream_c.host_slice(),
        &layout,
        count_include_pad,
    )
    .map_err(AutodiffError::Shape)?;
    Tensor::new(data, input_shape).map_err(AutodiffError::Shape)
}

/// [`Op::AdaptiveAvgPool3d`] の VJP 本体（イシュー #3823。1 階 `Tape::backward` の腕と
/// `create_graph` の V3 ホスト値が共有する単一情報源）。レイアウトを再構築し共有カーネル
/// `adaptive_avg_pool3d_vjp_host`（`f64` アキュムレータ・1 回 downcast）へ委譲する。
/// 出力サイズは `upstream` の shape から取る。
pub(crate) fn adaptive_avg_pool3d_vjp(
    upstream: &Tensor<f32>,
    input_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    let upstream_c = upstream.contiguous();
    let us = upstream_c.shape();
    if us.len() != 5 {
        return Err(AutodiffError::Shape(ShapeError::RankMismatch {
            expected: 5,
            actual: us.len(),
        }));
    }
    let layout = fandhe_ai_tensor_core::adaptive_pool3d::adaptive_pool3d_layout(
        input_shape,
        [us[2], us[3], us[4]],
    )
    .map_err(AutodiffError::Shape)?;
    if us != layout.out_shape() {
        return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
            lhs: us.to_vec(),
            rhs: layout.out_shape().to_vec(),
        }));
    }
    let data = fandhe_ai_tensor_core::adaptive_pool3d::adaptive_avg_pool3d_vjp_host(
        &upstream_c.host_slice(),
        &layout,
    )
    .map_err(AutodiffError::Shape)?;
    Tensor::new(data, input_shape).map_err(AutodiffError::Shape)
}

/// [`Op::AdaptiveAvgPool2d`] の VJP 本体（イシュー #1728・設計
/// `docs/pooling-ops-design.md` §8）。[`avg_pool2d_vjp`] と同じ
/// 出力 major 加算順の原則を、[`adaptive_window`]（forward と共有
/// する単一情報源）が定める可変窓へ適用する。divisor は常に実際の
/// 窓要素数（`count_include_pad=true` 相当）。
pub(crate) fn adaptive_avg_pool2d_vjp(
    upstream: &Tensor<f32>,
    input_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    if input_shape.len() != 4 {
        return Err(AutodiffError::Shape(ShapeError::RankMismatch {
            expected: 4,
            actual: input_shape.len(),
        }));
    }
    let upstream = upstream.contiguous();
    let out_shape = upstream.shape().to_vec();
    if out_shape.len() != 4 {
        return Err(AutodiffError::Shape(ShapeError::RankMismatch {
            expected: 4,
            actual: out_shape.len(),
        }));
    }
    let (n_batch, c_ch, h_out, w_out) = (out_shape[0], out_shape[1], out_shape[2], out_shape[3]);
    let (h_in, w_in) = (input_shape[2], input_shape[3]);

    let in_numel: usize = input_shape.iter().product();
    let mut acc = vec![0f64; in_numel];
    for n in 0..n_batch {
        for c in 0..c_ch {
            for oh in 0..h_out {
                let (h_start, h_end) = adaptive_window(oh, h_in, h_out)
                    .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
                for ow in 0..w_out {
                    let (w_start, w_end) = adaptive_window(ow, w_in, w_out)
                        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
                    let count = (h_end - h_start)
                        .checked_mul(w_end - w_start)
                        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
                    if count == 0 {
                        return Err(AutodiffError::Backward(
                            "Op::AdaptiveAvgPool2d の VJP: 窓要素数が 0（契約違反）".into(),
                        ));
                    }
                    let g = upstream.get(&[n, c, oh, ow]).ok_or_else(|| {
                        AutodiffError::Backend(BackendError::ShapeMismatch(
                            ShapeError::ShapeMismatch {
                                lhs: vec![n, c, oh, ow],
                                rhs: out_shape.clone(),
                            },
                        ))
                    })?;
                    let contrib = f64::from(g) / count as f64;
                    for h in h_start..h_end {
                        for w in w_start..w_end {
                            let idx = ((n * c_ch + c) * h_in + h) * w_in + w;
                            acc[idx] += contrib;
                        }
                    }
                }
            }
        }
    }
    let out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    Tensor::new(out, input_shape).map_err(AutodiffError::Shape)
}

/// `Op::Cumsum` の VJP 本体: `d_x[i] = Σ_{j>=i} g[j]`（`dim` 方向の
/// 逆順累積和。イシュー #1731）。`eval::cumsum_along` と同じ
/// 「外側（outer）× 走査軸（axis_len）× 内側（inner）」の 3 段走査
/// だが、走査は `dim` の添字降順（末尾から先頭へ）で行う。forward と
/// 同じ f64 アキュムレータ契約（`.claude/rules/coding-rust.md`）で
/// lane ごとに `f64` の和を保持し、各ステップで直前の要素を加算して
/// から、その時点の和を書き出す（末尾要素の勾配は `g[n-1]` そのもの、
/// 以降は逆順に累積していく）。
pub(crate) fn cumsum_vjp_along(upstream: &Tensor<f32>, axis: usize) -> Tensor<f32> {
    let shape = upstream.shape().to_vec();
    // `softmax_vjp_along` と同じ早期 return（部分積オーバーフロー
    // 回避）。
    if shape.contains(&0) {
        return build_tensor(Vec::new(), &shape);
    }
    let outer: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let g = dense_vec(upstream);
    let mut out = vec![0f32; g.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut acc: f64 = 0.0;
            // `dim` の添字降順（`axis_len - 1` から `0` へ）に走査し、
            // `out[a] = Σ_{j>=a} g[j]` を逐次構築する。
            for a in (0..axis_len).rev() {
                let idx = (o * axis_len + a) * inner + i;
                acc += g[idx] as f64;
                out[idx] = acc as f32;
            }
        }
    }
    build_tensor(out, &shape)
}

/// `Op::Cumprod` の VJP 本体。除算を用いない
/// 厳密形 `d_x[a] = L[a] · S[a]` を計算する:
/// - `L[a] = Π_{k<a} x[k]`（排他的 prefix 積。`L[0] = 1`）。先頭から末尾へ累積。
/// - `S[axis_len-1] = g[axis_len-1]`・`S[a] = g[a] + x[a+1]·S[a+1]`
///   （後ろ向き Horner 型再帰）。末尾から先頭へ累積。
///
/// `S` は `dim` の降順、`L`（および最終的な `out = L · S`）は昇順で走査する必要が
/// あるため、まず `S` を全 `a` について 1 パスで計算してから（lane あたり
/// `axis_len` 個のアキュムレータを一時保持）、2 パス目で `L` を累積しながら
/// `out[a] = L[a] · S[a]` を書き出す。零要素が 0 個・1 個・2 個以上のいずれの場合も
/// 同一式で厳密に成り立つ（PyTorch の「零なしなら除算形」高速経路は不採用）。
/// O(axis_len) per lane。
///
/// **中間積のオーバーフロー対策**: `L`／`S` の各アキュムレータは素朴な `f64` では
/// なく [`WideFloat`]（仮数・指数分離の拡張レンジ浮動小数点数）で保持する。`f64`
/// では、軸上に極端に大きい要素（例: `2^100`）が連続する区間で `S`（Horner 型再帰）
/// の中間値が `f64` 表現域（約 `1.8e308`）を超えて `inf` に発散し、後段で小さい要素
/// （例: `2^-100`）を掛けても `inf * 有限非零 = inf` で復元できず、真に有限の
/// 勾配（`入力 = [0] + [2^-100]×11 + [2^100]×11` の `dx[0]` 等）が誤って `inf`／`NaN`
/// になる。零オペランドだけを `0.0` にする零遮断ガードは、この suffix 積自体が発散
/// するケースを救えない。[`WideFloat`] は仮数を常に `[0.5, 1.0)` へ正規化し指数を
/// `i64`（`checked_add`／`checked_sub`）のみで扱うため、真の値が有限である限り
/// どの中間結果も表現域を超えない。[`WideFloat::to_f64`] で 1 回だけ実数値へ変換して
/// `f32` へ downcast する段階でのみ、真に表現域外の場合に限り `inf` を返す
/// （正しい IEEE 754 の意味論であり、中間発散による誤 `inf`／`NaN` とは区別する）。
/// 零要素の遮断（`L[a] = 0` 以降の勾配が厳密に `0.0`）は、[`WideFloat::mul`] が
/// 零オペランドを検査して厳密な `WideFloat::ZERO` を返すため特別なガード無しで成り立つ。
pub(crate) fn cumprod_vjp_along(
    input: &Tensor<f32>,
    upstream: &Tensor<f32>,
    axis: usize,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    if shape.contains(&0) {
        return build_tensor(Vec::new(), &shape);
    }
    let outer: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let x = dense_vec(input);
    let g = dense_vec(upstream);
    let mut out = vec![0f32; x.len()];
    let mut s_values = vec![WideFloat::ZERO; axis_len];
    for o in 0..outer {
        for i in 0..inner {
            // 1 パス目: `S[a]` を末尾（`axis_len - 1`）から先頭（`0`）
            // へ逆順に構築する（[`WideFloat`] アキュムレータ。零遮断・
            // オーバーフロー耐性はいずれも `WideFloat::mul`／`add` の
            // 内部実装が担保する）。
            let mut s_running = WideFloat::ZERO;
            for a in (0..axis_len).rev() {
                let idx = (o * axis_len + a) * inner + i;
                s_running = if a + 1 == axis_len {
                    WideFloat::from_f64(g[idx] as f64)
                } else {
                    let idx_next = (o * axis_len + (a + 1)) * inner + i;
                    let x_next = WideFloat::from_f64(x[idx_next] as f64);
                    let term = x_next.mul(s_running);
                    WideFloat::from_f64(g[idx] as f64).add(term)
                };
                s_values[a] = s_running;
            }
            // 2 パス目: `L[a]`（排他的 prefix 積）を先頭から末尾へ順に
            // 累積しながら `out[a] = L[a] · S[a]` を書き出す。
            let mut l_acc = WideFloat::from_f64(1.0);
            for (a, &s_a) in s_values.iter().enumerate() {
                let idx = (o * axis_len + a) * inner + i;
                out[idx] = l_acc.mul(s_a).to_f64() as f32;
                let x_a = WideFloat::from_f64(x[idx] as f64);
                l_acc = l_acc.mul(x_a);
            }
        }
    }
    build_tensor(out, &shape)
}

/// 拡張レンジ浮動小数点数（仮数 `mantissa: f64`〈絶対値 `[0.5, 1.0)`
/// または厳密ゼロ〉・指数 `exponent: i64` の組で `value = mantissa ·
/// 2^exponent` を表す）。[`cumprod_vjp_along`] の `S`（Horner 型後方
/// 再帰）・`L`（排他的 prefix 積）専用のオーバーフロー安全アキュムレータ。
/// 動機は [`cumprod_vjp_along`] doc の「中間積のオーバーフロー対策」節を参照。
/// `Copy` な軽量値型で、2 パス走査（`O(axis_len)` per lane）へそのまま組み込める。
///
/// **指数型を `i32` ではなく `i64` にする理由**: `i32` は最大 `2^31 - 1 ≈ 2.15e9`
/// までしか表現できず、軸長に上限検査がない状態で `x = [0] + [2^127] × N`
/// （`N ≈ 17,000,000`）のような入力を与えると、suffix 積の指数が
/// `127 * N ≈ 2.16e9` で `i32` を超える（overflow checks 有効時は `debug`
/// ビルドで panic、無効時は折り返して誤った勾配を返す）。`i64` は `±9.22e18` あり、
/// 1 要素あたりの指数変化量は概ね `|Δexponent| <= 1074`
/// （`f64` の正規化数・非正規化数を合わせた全表現域は `[-1074, 1023]`）に収まるため、
/// `axis_len * 1074 < 2^63`（すなわち `axis_len < 8.58e15`）が成り立つ限り
/// `checked_add`／`checked_sub` がオーバーフローしない。この条件は `f32` テンソル
/// 1 本として確保可能な要素数では常に成立する。万一オーバーフローしても panic せず
/// `i64::MAX`／`i64::MIN` へ飽和させ、[`WideFloat::to_f64`] が `±inf`／`0.0` へ
/// 正しく変換する。
///
/// `cumprod_vjp_along` 以外から使われる想定はない（`pub` にしない。
/// `compat-api-scope.md` §5 の公開面拡張手続きの対象外に保つ）。
#[derive(Clone, Copy, Debug)]
struct WideFloat {
    mantissa: f64,
    exponent: i64,
}

impl WideFloat {
    const ZERO: WideFloat = WideFloat {
        mantissa: 0.0,
        exponent: 0,
    };

    /// `f64` から構築する。有限の非零値は [`frexp`] で `[0.5, 1.0)`
    /// へ正規化し、`0.0`・非有限値（`cumprod_vjp_along` の入力契約上
    /// 想定していないが、伝播のみ安全に行えるよう保険で扱う）は
    /// `mantissa` にそのまま保持する（`is_non_finite`／`is_zero` が
    /// この 2 状態を区別する）。
    fn from_f64(v: f64) -> WideFloat {
        if v == 0.0 || !v.is_finite() {
            return WideFloat {
                mantissa: v,
                exponent: 0,
            };
        }
        // `frexp` は `f64` の表現域内に収まる指数（`i32` で十分表現
        // できる）しか返さないため、ここでの `i64` への拡大変換は
        // 常に無損失（`as i64` で桁あふれしない）。
        let (mantissa, exponent) = frexp(v);
        WideFloat {
            mantissa,
            exponent: exponent as i64,
        }
    }

    fn is_zero(&self) -> bool {
        self.mantissa == 0.0
    }

    /// `NaN`／`inf` を保持しているかどうか。保持していれば `mantissa`
    /// が生のスカラー値そのものであり `exponent` は意味を持たない
    /// （[`Self::from_f64`] の非有限分岐参照）。
    fn is_non_finite(&self) -> bool {
        !self.mantissa.is_finite()
    }

    /// `mantissa · 2^exponent` を実数値へ変換する（1 回だけの最終
    /// downcast 対象）。真の値が `f64` の表現域を超える場合は IEEE 754
    /// の意味論どおり `inf`（極端に絶対値が小さい場合は `0.0`）を
    /// 返す——これは [`WideFloat`] が防ぐ「中間発散による誤 `inf`」
    /// とは異なり、最終結果自体が真に表現域外である場合の正しい挙動
    /// である。
    fn to_f64(self) -> f64 {
        if self.is_non_finite() {
            return self.mantissa;
        }
        if self.is_zero() {
            return 0.0;
        }
        // `exponent`（`i64`）は `mul`／`add`／`normalize` の
        // `checked_add`／`checked_sub` が飽和させた `i64::MAX`／
        // `i64::MIN` を保持している可能性がある。`f64` の全表現域は
        // 2 進指数で `[-1074, 1023]` に収まるため、それを大きく超える
        // 指数（マージンを見て `±1100` の外）は「真の値が `f64` の
        // 表現域を天文学的規模で超えている」ことを意味し、IEEE 754
        // の意味論どおり `±inf`（下回る場合は `0.0`）へ飽和させる。
        // `exponent as i32` へキャストするのは、この範囲チェックで
        // `[-1100, 1100]` に収まることを確認した後のみであり、桁あふれ
        // しない。
        if self.exponent > 1100 {
            return if self.mantissa > 0.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        if self.exponent < -1100 {
            return if self.mantissa > 0.0 { 0.0 } else { -0.0 };
        }
        ldexp(self.mantissa, self.exponent as i32)
    }

    fn mul(self, other: WideFloat) -> WideFloat {
        if self.is_non_finite() || other.is_non_finite() {
            return WideFloat::from_f64(self.to_f64() * other.to_f64());
        }
        // 零オペランドは厳密に `WideFloat::ZERO` を返す（相手がどれほど大きな
        // 指数を保持していても、`0 * 有限 = 0` を表現域と無関係に厳密に成り立たせる）。
        if self.is_zero() || other.is_zero() {
            return WideFloat::ZERO;
        }
        // 仮数の絶対値はいずれも `[0.5, 1.0)` のため積は `(0.25, 1.0)`
        // に収まり、この乗算自体が `f64` の表現域を超えることはない。
        // 指数の加算は `checked_add`（`i64`）で行い、万一オーバー
        // フローしても panic せず `i64::MAX`／`i64::MIN` へ飽和させる
        // （型の doc comment に根拠を記載。`to_f64` がこれを正しく
        // `±inf`／`0.0` へ変換する）。
        let mantissa = self.mantissa * other.mantissa;
        let exponent = match self.exponent.checked_add(other.exponent) {
            Some(e) => e,
            None => {
                if self.exponent > 0 {
                    i64::MAX
                } else {
                    i64::MIN
                }
            }
        };
        normalize(mantissa, exponent)
    }

    fn add(self, other: WideFloat) -> WideFloat {
        if self.is_non_finite() || other.is_non_finite() {
            return WideFloat::from_f64(self.to_f64() + other.to_f64());
        }
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let (hi, lo) = if self.exponent >= other.exponent {
            (self, other)
        } else {
            (other, self)
        };
        // 指数差の計算も `checked_sub`（`i64`）で行い、万一
        // オーバーフロー（`hi`／`lo` いずれかが `mul` の飽和で
        // `i64::MAX`／`i64::MIN` を保持している場合等）しても panic
        // しない。`hi.exponent >= lo.exponent` のため理論上の差は
        // `<= 0` だが、飽和値どうしの差は `i64` の表現域自体を超え
        // うるためガードする（オーバーフロー時は「差が極端に大きい」
        // 側〈`i64::MIN`〉へ倒せば、直後の `< -1100` 分岐で安全に
        // `0.0` 扱いになる）。
        let diff: i64 = lo.exponent.checked_sub(hi.exponent).unwrap_or(i64::MIN); // <= 0（オーバーフロー時は i64::MIN）
        // `diff` が極端に小さい（指数差が大きすぎる）場合、`lo` の
        // 寄与は `hi` に対して丸めで消える桁のため `0.0` として扱う
        // （2 進指数差 1100 は `f64` の全表現域〈約 2^-1074〜2^1024〉
        // より広く、早期 return は最適化であって正しさの条件では
        // ない。`pow2` 自体も極端に負の指数では正しく underflow
        // して `0.0` を返すため、この分岐がなくても結果は変わらない）。
        // `diff < -1100` を満たさない場合は `i32` の表現域内に収まる
        // ことが保証されるため `as i32` は無損失。
        let scaled_lo = if diff < -1100 {
            0.0
        } else {
            lo.mantissa * pow2(diff as i32)
        };
        // `hi.mantissa` の絶対値は `[0.5, 1.0)`、`scaled_lo` の絶対値は
        // `<= 1.0`（`diff <= 0` のため）なので、和は `(-2.0, 2.0)` に
        // 収まり `f64` の表現域を超えない。
        let mantissa = hi.mantissa + scaled_lo;
        normalize(mantissa, hi.exponent)
    }
}

/// `mantissa`（絶対値が `2.0` 未満の任意の有限値。ゼロを含む）を
/// `[0.5, 1.0)` へ正規化しつつ `exponent` を調整する
/// （[`WideFloat::mul`]／[`WideFloat::add`] の後処理として使う）。
fn normalize(mantissa: f64, exponent: i64) -> WideFloat {
    if mantissa == 0.0 {
        return WideFloat::ZERO;
    }
    let (m, e) = frexp(mantissa);
    // `e`（`frexp` が返す小さな補正量。`mantissa` の絶対値は呼び出し元
    // の契約上 `(-2.0, 2.0)` のため `e ∈ {-1, 0, 1}` 相当）を `i64` へ
    // 拡大してから `checked_add` する。`exponent` が `mul`／`add` の
    // 飽和により既に `i64::MAX`／`i64::MIN` の場合でも panic せず、
    // 同じ側へ飽和させる（`to_f64` がこれを正しく `±inf`／`0.0` へ
    // 変換する）。
    let widened =
        exponent
            .checked_add(e as i64)
            .unwrap_or(if e >= 0 { i64::MAX } else { i64::MIN });
    WideFloat {
        mantissa: m,
        exponent: widened,
    }
}

/// `value`（有限・非零）を `value == mantissa * 2^exponent`
/// （`mantissa` の絶対値は `[0.5, 1.0)`）へ分解する（C 標準ライブラリ
/// `frexp` 相当）。Rust 標準ライブラリに同等 API がなく、`libm` は
/// 許容依存 9 区分（`deps-policy.md`）に含まれないため、IEEE 754
/// binary64 のビットレイアウトから手動で計算する（`unsafe` 不使用。
/// `to_bits`/`from_bits` はいずれも安全 API）。
fn frexp(value: f64) -> (f64, i32) {
    debug_assert!(value.is_finite() && value != 0.0);
    const MANTISSA_MASK: u64 = 0x000f_ffff_ffff_ffff;
    const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
    let bits = value.to_bits();
    let sign = bits & SIGN_MASK;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let mantissa_bits = bits & MANTISSA_MASK;

    if biased_exp == 0 {
        if mantissa_bits == 0 {
            // `value == ±0.0`（呼び出し前提で除外済みだが、万一到達
            // しても安全に `0.0` を返す）。
            return (0.0, 0);
        }
        // 非正規化数（絶対値 `< 2^-1022`）: 仮数ビットの先頭ゼロ数
        // から正規化に必要なシフト量を直接求める（ループ不要）。
        // `mantissa_bits` は 52bit フィールドに収まる非零値のため
        // `leading_zeros()`（64bit 幅基準）は `12..=63`。
        let leading_zeros = mantissa_bits.leading_zeros();
        let shift = leading_zeros - 11; // 1..=52
        let normalized_mantissa_bits = (mantissa_bits << shift) & MANTISSA_MASK;
        let exponent = -1010 - leading_zeros as i32;
        let new_bits = sign | (1022u64 << 52) | normalized_mantissa_bits;
        return (f64::from_bits(new_bits), exponent);
    }

    // 正規化数: 指数フィールドを `1022`（`value ∈ [0.5, 1.0)` に対応
    // する biased exponent）へ置き換えるだけで、仮数ビットはそのまま
    // 使える。
    let exponent = biased_exp - 1022;
    let new_bits = sign | (1022u64 << 52) | mantissa_bits;
    (f64::from_bits(new_bits), exponent)
}

/// `2^exponent` を計算する。`exponent ∈ [-1022, 1023]`（`f64` の
/// 正規化数として厳密に表現できる範囲）は `f64::from_bits` による
/// ビット構成で誤差なく求める。範囲外（オーバーフロー・アンダー
/// フロー）は 2 分割した半分ずつの掛け算で段階的に構成し、IEEE 754
/// の飽和（`inf`）・下限丸め（`0.0`）へ正しく帰着させる（[`ldexp`]
/// の内部で呼ばれる。範囲外の結果はどのみち [`WideFloat`] が防ぐ
/// 「中間発散」ではなく最終値自体の真の表現域外を意味するため実害
/// はない）。
fn pow2(exponent: i32) -> f64 {
    if (-1022..=1023).contains(&exponent) {
        let biased = (exponent + 1023) as u64;
        return f64::from_bits(biased << 52);
    }
    let half = exponent / 2;
    pow2_saturating(half) * pow2_saturating(exponent - half)
}

/// [`pow2`] の範囲外分岐専用ヘルパ。ビット構成できない指数
/// （`(-1022..=1023)` の外）を、`inf`／`0.0` への飽和へ直接倒す
/// （半分に分割してもなお範囲外になりうる極端な `exponent` に対する
/// 終端条件）。
fn pow2_saturating(exponent: i32) -> f64 {
    if (-1022..=1023).contains(&exponent) {
        let biased = (exponent + 1023) as u64;
        return f64::from_bits(biased << 52);
    }
    if exponent > 1023 { f64::INFINITY } else { 0.0 }
}

/// `mantissa * 2^exponent` を計算する（C 標準ライブラリ `ldexp`
/// 相当）。指数を半分ずつ 2 回に分けて乗算することで、`f64` 表現域
/// の境界付近（`exponent` が `f64::MAX_EXP` 近傍）でも早期の
/// オーバーフロー・アンダーフローを避け、真に表現域内の値をより正確
/// に復元する（[`WideFloat::to_f64`] からのみ呼ばれる最終変換）。
fn ldexp(mantissa: f64, exponent: i32) -> f64 {
    let e1 = exponent / 2;
    let e2 = exponent - e1;
    mantissa * pow2(e1) * pow2(e2)
}

/// `Sum` の VJP: 出力側勾配 `g` を入力 shape へブロードキャストして
/// 複製する（`sum` の逆演算は複製、`reduce_out_shape` が縮約軸を
/// 除去済み〈keepdim なし〉のため、`dim: Some(axis)` はいったん
/// size-1 軸を挿入してから `broadcast_to` する）。
fn unreduce_broadcast(g: &Tensor<f32>, input_shape: &[usize], dim: Option<usize>) -> Tensor<f32> {
    match dim {
        None => {
            let value = dense_vec(g).first().copied().unwrap_or(0.0);
            match Tensor::full(input_shape, value) {
                Ok(t) => t,
                Err(_) => {
                    debug_assert!(
                        false,
                        "unreduce_broadcast: dim=None の full() 構築が失敗した（契約違反）"
                    );
                    g.clone()
                }
            }
        }
        Some(axis) => {
            let mut inserted_shape = g.shape().to_vec();
            inserted_shape.insert(axis, 1);
            let reshaped = match g.contiguous().reshape(&inserted_shape) {
                Ok(t) => t,
                Err(_) => {
                    debug_assert!(
                        false,
                        "unreduce_broadcast: reduce_out_shape 逆算の reshape が失敗した（契約違反）"
                    );
                    return g.clone();
                }
            };
            match reshaped.broadcast_to(input_shape) {
                Ok(t) => t.contiguous(),
                Err(_) => {
                    debug_assert!(
                        false,
                        "unreduce_broadcast: 挿入軸からの broadcast_to が失敗した（契約違反）"
                    );
                    reshaped
                }
            }
        }
    }
}

/// `Mean{input, dim}` の VJP（イシュー #1719）。`d(mean)/d(x_i) = 1/n`
/// （`n` は forward〈`Var::mean`〉と同じ縮約対象要素数）で、連鎖律
/// により上流勾配 `g` の各要素を `n` で割ってから
/// [`unreduce_broadcast`]（`Sum` の VJP＝複製）へ渡せば良い（`Sum` の
/// VJP を `1/n` でスケールしたものが `Mean` の VJP と一致するため、
/// 別実装を持たず合成する）。`n == 0` は forward（`Var::mean`）が
/// 事前に `AutodiffError::InvalidArgument` で拒否しているため
/// backward 側へは到達しない契約——到達した場合は 0 除算
/// （`v / 0 == NaN`）を避け `g` を無加工のまま複製する安全側
/// フォールバックとする（`unreduce_broadcast` 自身の契約違反
/// フォールバック方針と同じ）。
fn mean_vjp(g: &Tensor<f32>, input_shape: &[usize], dim: Option<usize>) -> Tensor<f32> {
    let n: usize = match dim {
        None => input_shape.iter().product(),
        Some(axis) => input_shape.get(axis).copied().unwrap_or(0),
    };
    if n == 0 {
        debug_assert!(false, "mean_vjp: n が 0（契約違反）");
        return unreduce_broadcast(g, input_shape, dim);
    }
    let scaled_data: Vec<f32> = dense_vec(g).into_iter().map(|v| v / n as f32).collect();
    let scaled = build_tensor(scaled_data, g.shape());
    unreduce_broadcast(&scaled, input_shape, dim)
}

/// `Max` の VJP: 出力側勾配 `g` を、縮約軸に沿った最大値の位置のみへ
/// 伝播する。**同値タイは「最初に現れる最大要素 1 箇所のみ」へ伝播
/// する**（PyTorch `amax` の均等分配とは異なる決定的な選択。ビット一致
/// 決定性方針・`train_repro` と整合させる）。`out_value` は forward 記録済みの
/// 縮約後最大値で、走査中に現れる要素と exact 一致するかで argmax 位置を判定する
/// （同一データ・同一 reduction 経路のため bit 一致する）。
///
/// `Var::max`／`min`／`max_dims`（`max(dim)`／`min(dim)` 族）はこの先勝ち決定的
/// 方式を維持する。根拠は 2 点: (a) crates.io 公開全版（v0.3.0〜）で出荷済みの勾配値であり、
/// 均等分配へ変更すると破壊的変更になる、(b) PyTorch 自身も
/// `torch.max(input, dim)`／`min(dim)`（添字を返す族）は返した添字 1 箇所のみへ
/// 勾配を伝播する仕様で、本リポの `argmax`／`argmin`「タイは最初の添字」契約
/// （`eval::arg_extremum`）と内部整合する。均等分配（`torch.amax`／`amin` 相当）は
/// 独立の `Op::Amax`／`Op::Amin`・[`extremum_even_split_vjp`]
/// （`docs/autodiff-amax-grad-distribution-decision.md`）が担う。
///
/// **`Op::Min` との共有**: 実体は最大／最小に依存しない [`extremum_first_match_vjp`]
/// で、本関数は既存呼び出し元（テスト・`Op::Max` アーム）の名前を変えないための
/// 薄いラッパーとして残す。
fn max_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    extremum_first_match_vjp(input, dim, out_value, g)
}

/// [`max_vjp`] doc 参照。`out_value`（縮約後の最大値または最小値）と
/// `==` 一致する `dim` 軸上の最初の要素へ `g` を伝播する、最大／最小
/// 非依存の VJP 実体（イシュー #1720 で `max_vjp` から改称・共有化）。
/// 走査軸が最内なら lane を連続区間で読み、入力が連続なら複製せず借用で読む。
pub(crate) fn extremum_first_match_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let in_shape = input.shape().to_vec();
    let in_data = dense_vec_ref(input);
    let g_data = dense_vec_ref(g);
    let out_data = dense_vec_ref(out_value);
    let mut grad = vec![0f32; in_data.len()];
    match dim {
        None => {
            if let (Some(target), Some(gv)) = (out_data.first(), g_data.first())
                && let Some(idx) = in_data.iter().position(|&v| v == *target)
            {
                grad[idx] = *gv;
            }
        }
        Some(axis)
            if in_shape
                .get(axis + 1..)
                .is_some_and(|t| t.iter().product::<usize>() == 1)
                && in_shape[axis] > 0
                && in_data.len().is_multiple_of(in_shape[axis]) =>
        {
            // 走査軸が最内: 各 lane は連続区間。
            let axis_len = in_shape[axis];
            for (o, (lane, dst)) in in_data
                .chunks_exact(axis_len)
                .zip(grad.chunks_exact_mut(axis_len))
                .enumerate()
            {
                let (Some(&target), Some(&g_val)) = (out_data.get(o), g_data.get(o)) else {
                    debug_assert!(
                        false,
                        "max_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                    );
                    continue;
                };
                if let Some(p) = lane.iter().position(|&v| v == target) {
                    dst[p] = g_val;
                }
            }
        }
        Some(axis) => {
            let outer: usize = in_shape[..axis].iter().product();
            let axis_len = in_shape[axis];
            let inner: usize = in_shape[axis + 1..].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let out_idx = o * inner + i;
                    // `out_data`/`g_data` の要素数は `reduce_out_shape`
                    // の契約上 `outer * inner` と一致するはずだが、
                    // 本ファイルの他ヘルパー（`transpose2d`／
                    // `unreduce_broadcast` 等）と同様、契約違反時に
                    // release ビルドで境界外アクセス panic させず
                    // `debug_assert!` で検知しつつ安全側（当該要素の
                    // 勾配は 0 のまま）へフォールバックする
                    // （coding-rust.md「本番経路で unwrap/expect を
                    // 使わない」方針の趣旨に揃える）。
                    let (Some(&target), Some(&g_val)) =
                        (out_data.get(out_idx), g_data.get(out_idx))
                    else {
                        debug_assert!(
                            false,
                            "max_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                        );
                        continue;
                    };
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        match in_data.get(src) {
                            Some(&v) if v == target => {
                                grad[src] = g_val;
                                break;
                            }
                            Some(_) => {}
                            None => {
                                debug_assert!(
                                    false,
                                    "max_vjp: input の要素数が in_shape と不一致（契約違反）"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    build_tensor(grad, &in_shape)
}

/// [`crate::extremum_ops::amax`]／[`crate::extremum_ops::amin`]
/// （`Op::Amax`／`Op::Amin`）の VJP: `out_value`（forward の記録値。
/// `Var::max`／`min` と bit 同一）と IEEE 754 の `==` で一致する
/// `dim` 軸上の全位置へ、上流勾配を均等分配 `g / k`（`k` は一致した
/// 要素数の整数カウント）で伝播する
/// （`docs/autodiff-amax-grad-distribution-decision.md` §5）。
/// [`extremum_first_match_vjp`]（先勝ち・最初の 1 箇所のみ）とは独立の実体で、
/// `Var::max`／`min`／`max_dims` の勾配値は変えない。
///
/// **走査**: `extremum_first_match_vjp` と同じ「外側（outer）×走査軸
/// （axis_len）×内側（inner）」の 3 段走査（`dim=None` は `outer=inner=1`）。
/// 各 lane を 2 周する: 1 周目で一致要素数 `k: usize`（整数カウント）を数え、
/// `k > 0` なら 2 周目で一致位置へ `g_val / (k as f32)`（`f32` 除算 1 回）を書く。
/// `k == 0`（forward が `Op::Max` の NaN 伝播で `out_value` が `NaN` になった場合等、
/// `in_data` のいずれとも `==` 一致しない契約違反時）は、先勝ち方式の契約違反時と
/// 同じ安全側の扱いで全ゼロのまま返す。
///
/// **f64 長軸縮約契約（`.claude/rules/coding-rust.md`）の対象外**: 演算は `g / k` の
/// 除算 1 回のみで、加算による縮約を経由しないため同契約は適用しない（決定 doc §5）。
///
/// **総量保存**: 丸め誤差を除き各 lane 内で `sum(grad) == g`（`k` が `2^24` を
/// 超えると `k as f32` 変換で丸まる既知の限界があるが、実用上想定しない）。
pub(crate) fn extremum_even_split_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let in_shape = input.shape().to_vec();
    let in_data = dense_vec_ref(input);
    let g_data = dense_vec_ref(g);
    let out_data = dense_vec_ref(out_value);
    let mut grad = vec![0f32; in_data.len()];
    match dim {
        None => {
            if let (Some(&target), Some(&gv)) = (out_data.first(), g_data.first()) {
                let k = in_data.iter().filter(|&&v| v == target).count();
                if k > 0 {
                    let share = gv / (k as f32);
                    for (dst, &v) in grad.iter_mut().zip(in_data.iter()) {
                        if v == target {
                            *dst = share;
                        }
                    }
                }
            }
        }
        Some(axis)
            if in_shape
                .get(axis + 1..)
                .is_some_and(|t| t.iter().product::<usize>() == 1)
                && in_shape[axis] > 0
                && in_data.len().is_multiple_of(in_shape[axis]) =>
        {
            // 走査軸が最内: 各 lane は連続区間。
            let axis_len = in_shape[axis];
            for (o, (lane, dst)) in in_data
                .chunks_exact(axis_len)
                .zip(grad.chunks_exact_mut(axis_len))
                .enumerate()
            {
                let (Some(&target), Some(&g_val)) = (out_data.get(o), g_data.get(o)) else {
                    debug_assert!(
                        false,
                        "extremum_even_split_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                    );
                    continue;
                };
                let k = lane.iter().filter(|&&v| v == target).count();
                if k == 0 {
                    continue;
                }
                let share = g_val / (k as f32);
                for (d, &v) in dst.iter_mut().zip(lane) {
                    if v == target {
                        *d = share;
                    }
                }
            }
        }
        Some(axis) => {
            let outer: usize = in_shape[..axis].iter().product();
            let axis_len = in_shape[axis];
            let inner: usize = in_shape[axis + 1..].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let out_idx = o * inner + i;
                    // `extremum_first_match_vjp` と同じ「契約違反時は
                    // `debug_assert!` で検知しつつ安全側（当該 lane の
                    // 勾配は 0 のまま）へフォールバックする」規律
                    // （coding-rust.md「本番経路で unwrap/expect を
                    // 使わない」方針の趣旨に揃える）。
                    let (Some(&target), Some(&g_val)) =
                        (out_data.get(out_idx), g_data.get(out_idx))
                    else {
                        debug_assert!(
                            false,
                            "extremum_even_split_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                        );
                        continue;
                    };
                    let mut k: usize = 0;
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        match in_data.get(src) {
                            Some(&v) if v == target => k += 1,
                            Some(_) => {}
                            None => {
                                debug_assert!(
                                    false,
                                    "extremum_even_split_vjp: input の要素数が in_shape と不一致（契約違反）"
                                );
                            }
                        }
                    }
                    if k == 0 {
                        continue;
                    }
                    let share = g_val / (k as f32);
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        if let Some(&v) = in_data.get(src)
                            && v == target
                        {
                            grad[src] = share;
                        }
                    }
                }
            }
        }
    }
    build_tensor(grad, &in_shape)
}

#[cfg(test)]
#[path = "grad_extremum_vjp_tests.rs"]
mod extremum_vjp_tests;

#[cfg(test)]
#[path = "grad_relu_mask_vjp_tests.rs"]
mod relu_mask_vjp_tests;

/// 各 lane（`dim` 軸に沿った 1 本の列。`dim = None` は全要素で 1 lane）の走査規則を
/// 1 か所に集めた共通イテレータ（`create_graph` の選択縮約 cgrad 用。イシュー #3789・
/// 決定記録 `docs/autodiff-higher-order-grad-decision.md` §34）。
///
/// 各 lane について `visit(target, positions)` を呼ぶ。`target` はその lane の
/// forward 記録値、`positions` は lane の要素が入力 buffer 上で持つ線形位置の列
/// （outer×axis×inner の順）。`out_value` の要素数が想定と不一致の lane は
/// 1 階 VJP（[`extremum_first_match_vjp`]・[`extremum_even_split_vjp`]）と同様
/// `debug_assert!` で検知しつつ安全側（visit しない = マスクなし）へ倒す。
fn for_each_extremum_lane(
    in_shape: &[usize],
    in_len: usize,
    dim: Option<usize>,
    out_data: &[f32],
    mut visit: impl FnMut(f32, &[usize]),
) {
    match dim {
        None => {
            if let Some(&target) = out_data.first() {
                let positions: Vec<usize> = (0..in_len).collect();
                visit(target, &positions);
            }
        }
        Some(axis) => {
            let (Some(head), Some(&axis_len), Some(tail)) = (
                in_shape.get(..axis),
                in_shape.get(axis),
                in_shape.get(axis + 1..),
            ) else {
                debug_assert!(false, "extremum lane: dim が rank 範囲外（契約違反）");
                return;
            };
            let outer: usize = head.iter().product();
            let inner: usize = tail.iter().product();
            let mut positions = Vec::with_capacity(axis_len);
            for o in 0..outer {
                for i in 0..inner {
                    let Some(&target) = out_data.get(o * inner + i) else {
                        debug_assert!(
                            false,
                            "extremum lane: out_value の要素数が reduce_out_shape の想定と不一致（契約違反）"
                        );
                        continue;
                    };
                    positions.clear();
                    positions.extend((0..axis_len).map(|a| (o * axis_len + a) * inner + i));
                    visit(target, &positions);
                }
            }
        }
    }
}

/// [`extremum_first_match_vjp`] が上流勾配を置く位置のマスク（`Max`／`Min` の
/// `create_graph` 用。イシュー #3789）。各 lane で `out_value` と IEEE 754 の `==` で
/// 一致する最初の 1 位置だけが `true`。NaN は全不一致（lane 全体が `false`）。
/// `[0.0, -0.0]` は `==` で一致するため最初の位置が選ばれる（1 階と同じ規則）。
pub(crate) fn extremum_first_match_mask(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
) -> Vec<bool> {
    let in_data = dense_vec(input);
    let out_data = dense_vec(out_value);
    let mut mask = vec![false; in_data.len()];
    for_each_extremum_lane(
        input.shape(),
        in_data.len(),
        dim,
        &out_data,
        |target, pos| {
            if let Some(&p) = pos
                .iter()
                .find(|&&p| in_data.get(p).is_some_and(|&v| v == target))
            {
                mask[p] = true;
            }
        },
    );
    mask
}

/// [`extremum_even_split_vjp`] が `g / k` を置く位置のマスクと、各位置が属する lane の
/// 一致数 `k`（`Amax`／`Amin` の `create_graph` 用。イシュー #3789）。
/// 返す `k` は入力と同じ並びの `f32`。一致位置にはその lane の一致数、それ以外
/// （`k == 0` の lane を含む）は除算を安全にするため `1.0`。`k` は整数カウントなので
/// 1 階の `g_val / (k as f32)` と同じ値になる。
pub(crate) fn extremum_all_match_mask(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
) -> (Vec<bool>, Vec<f32>) {
    let in_data = dense_vec(input);
    let out_data = dense_vec(out_value);
    let mut mask = vec![false; in_data.len()];
    let mut k_safe = vec![1.0f32; in_data.len()];
    for_each_extremum_lane(
        input.shape(),
        in_data.len(),
        dim,
        &out_data,
        |target, pos| {
            let hits: Vec<usize> = pos
                .iter()
                .copied()
                .filter(|&p| in_data.get(p).is_some_and(|&v| v == target))
                .collect();
            let k = hits.len();
            for p in hits {
                mask[p] = true;
                k_safe[p] = k as f32;
            }
        },
    );
    (mask, k_safe)
}

/// `Op::Var`（`Var::var`）の VJP: `da_i = g · 2(x_i − mean) / (n − correction)`。
/// `mean` は `out_value`（forward の `f32` downcast 済み記録値）を再利用せず
/// `input` から改めて `f64` で計算する（`matrix_norm_vjp`〈`eval/linalg.rs`〉と
/// 同じ理由。forward の丸め誤差を backward へ持ち込まない。
/// `.claude/rules/coding-rust.md` の内部精度契約）。`softmax_vjp_along` と同じ
/// 「外側（outer）×走査軸（axis_len）×内側（inner）」の 3 段走査（`dim=None` は
/// `outer=inner=1`）。`2(x_i − mean)` の計算・`g` との乗算・`(n − correction)` による
/// 除算はすべて `f64` のまま保持し、最後に 1 回だけ `f32` へ downcast する
/// （縮約値を先に `f32` へ戻すと、有限の `f32` 入力でも乗算結果が overflow しうる
/// ため）。
///
/// **事前条件（呼び出し元が満たす）**: 本関数は backward パスでのみ呼ばれ、
/// `input`（forward の `x`）・`g`（forward の出力 `out_shape` と同じ shape を持つ
/// 上流勾配）は forward 側（`Var::var`）の `var_std_out_shape_checked` による確保前
/// 検証（`checked_bytes_for::<f32>`／`checked_bytes_for::<f64>`）を経て構築済みの
/// テンソルであるため、本関数を新たに検査する必要はない（forward が拒否する
/// shape は tape に push されないため backward にも到達しない。`vector_norm_vjp`
/// と同型の契約）。確保するのは入力サイズ・出力サイズの `f32` バッファのみで、
/// どちらも forward の検査に包含される。
pub(crate) fn var_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    correction: usize,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let g_data = dense_vec(g);
    let n = axis_len as f64;
    let denom = n - correction as f64;
    let mut out = vec![0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut mean_acc = 0.0f64;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                mean_acc += data[src] as f64;
            }
            let mean = mean_acc / n;
            let out_idx = o * inner + i;
            let g_val = g_data.get(out_idx).copied().unwrap_or_else(|| {
                debug_assert!(
                    false,
                    "var_vjp: g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                );
                0.0
            }) as f64;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                let d = data[src] as f64 - mean;
                out[src] = (g_val * 2.0 * d / denom) as f32;
            }
        }
    }
    build_tensor(out, &shape)
}

/// `Op::Std`（`Var::std`）の VJP: `da_i = g · (x_i − mean) / ((n − correction) · std)`。
/// [`var_vjp`] と同じ「`input` から改めて `f64` で計算する」方針だが、`std`
/// （forward の `f32` downcast 済み記録値 `out_value`）も再利用せず
/// `mean`／`sq_acc` から `f64` で改めて `sqrt` する。`var_vjp` の
/// `2(x_i − mean) / denom` を `f32` へ downcast してから `0.5 / std`
/// （`Var::sqrt` の VJP）を掛ける合成では、`2(x_i − mean) / denom` 自体が `f32` の
/// 範囲を超えて overflow しうる（`std` は最終的に有限でも、途中の `var` の勾配項は
/// 無限大になりうるため）。本関数は `(x_i − mean)` と `denom · std` の除算を最後まで
/// `f64` に保つことでこれを回避する。`std == 0`（縮約対象が全て同値の定数列）の
/// 要素は PyTorch `std_backward`（`FunctionsManual.cpp`）の
/// `masked_fill_(result == 0, 0)` と同じ規約でゼロ勾配へ明示的にマスクする
/// （`0.0 / 0.0` の `NaN` を伝播させない。判定は forward が実際に返す `f32` 丸め後の
/// 値と同じ丸めで行う）。これは `Var::var(..).sqrt()`（新規 `Op` を追加しない合成）を
/// 使った場合の挙動（`Var::sqrt` の `y == 0` 規約により `0.0 / 0.0 = NaN` を返す）とは
/// 意図的に異なる（`Var::std` の doc「数値規約」参照）。
///
/// **事前条件（呼び出し元が満たす）**: [`var_vjp`] と同じ（forward 側 `Var::std` の
/// `var_std_out_shape_checked` で確保前検証済み。forward が拒否する shape は
/// backward にも到達しない）。
pub(crate) fn std_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    correction: usize,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let g_data = dense_vec(g);
    let n = axis_len as f64;
    let denom = n - correction as f64;
    let mut out = vec![0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut mean_acc = 0.0f64;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                mean_acc += data[src] as f64;
            }
            let mean = mean_acc / n;
            let mut sq_acc = 0.0f64;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                let d = data[src] as f64 - mean;
                sq_acc += d * d;
            }
            let std = (sq_acc / denom).sqrt();
            // PyTorch `std_backward`（FunctionsManual.cpp）は forward の
            // `f32` 出力 `result` が 0 の要素を `masked_fill_(result == 0, 0)` で
            // 明示的にゼロ勾配へ落としてから `var_backward` へ渡す（`0 / 0` の NaN
            // 伝播を避ける）。ここでは `std` を 1 回 `f32` へ downcast した値
            // （forward が実際に返す `result` と同じ丸め）で判定し、同じ規約に揃える。
            let std_is_zero = (std as f32) == 0.0;
            let out_idx = o * inner + i;
            let g_val = g_data.get(out_idx).copied().unwrap_or_else(|| {
                debug_assert!(
                    false,
                    "std_vjp: g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                );
                0.0
            }) as f64;
            let denom_std = denom * std;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                if std_is_zero {
                    out[src] = 0.0;
                    continue;
                }
                let d = data[src] as f64 - mean;
                out[src] = (g_val * d / denom_std) as f32;
            }
        }
    }
    build_tensor(out, &shape)
}

/// `Op::VectorNorm`（`Var::norm_l1`／`norm_l2`）の VJP。
/// [`var_vjp`] と同じ 3 段走査。
///
/// - `L1`: `da_i = g · sign(x_i)`（`sign(0) = 0`。`ScalarUnaryOp::Abs` の劣勾配規約
///   〈`eval::scalar`〉と同じ）。総和のみのため `f64` 縮約は不要。
/// - `L2`: `‖x‖` を `input` から改めて `f64` で再計算し（`matrix_norm_vjp` の Fro
///   ノルムと同じ理由）、`da_i = g · x_i / ‖x‖`。`‖x‖ == 0` の出力要素は勾配 0、
///   `‖x‖` が `NaN`（入力に `NaN` を含む）の場合は明示的に `NaN` を伝播する
///   （`norm > 0.0` は NaN に対して常に偽になるため、この分岐がないと NaN が黙って
///   0 として扱われ数値異常が隠れる）。
///
/// **事前条件（呼び出し元が満たす）**: 本関数は backward パスでのみ呼ばれ、
/// `input`（forward の `x`）・`g`（forward の出力 `out_shape` と同じ shape を持つ
/// 上流勾配）は forward 側（`Var::norm`）の `checked_bytes_for::<f32>` による
/// 確保前検証を経て構築済みのテンソルであるため、本関数を新たに検査する必要は
/// ない（forward が拒否する shape は tape に push されないため backward にも
/// 到達しない。`logsumexp_vjp` と同型の契約）。
pub(crate) fn vector_norm_vjp(
    input: &Tensor<f32>,
    ord: VectorNormOrd,
    dim: Option<usize>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let g_data = dense_vec(g);
    let mut out = vec![0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let out_idx = o * inner + i;
            let g_val = g_data.get(out_idx).copied().unwrap_or_else(|| {
                debug_assert!(
                    false,
                    "vector_norm_vjp: g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                );
                0.0
            });
            match ord {
                VectorNormOrd::L1 => {
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        let v = data[src];
                        let sign = if v > 0.0 {
                            1.0
                        } else if v < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        out[src] = g_val * sign;
                    }
                }
                VectorNormOrd::L2 => {
                    let mut sq_acc = 0.0f64;
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        let v = data[src] as f64;
                        sq_acc += v * v;
                    }
                    let norm = sq_acc.sqrt();
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        let v = data[src] as f64;
                        out[src] = if norm.is_nan() {
                            f32::NAN
                        } else if norm > 0.0 {
                            (g_val as f64 * v / norm) as f32
                        } else {
                            0.0
                        };
                    }
                }
                // `VectorNormOrd` は `#[non_exhaustive]`。`eval::
                // vector_norm_along` と同じ安全側フォールバック
                // （寄与なし。到達しない想定）。
                _ => {}
            }
        }
    }
    build_tensor(out, &shape)
}

/// [`logsumexp_lane_masks`] の結果（すべて入力と同じ要素数・走査順は入力の物理順）。
pub(crate) struct LogSumExpLaneMasks {
    /// `±inf` レーンの全要素（`x` を 0 に差し替えて softmax の NaN を避ける対象）。
    pub(crate) guard: Vec<bool>,
    /// `+inf` レーンの `+inf` 位置（上流を `inf_count` で均等分配する位置）。
    pub(crate) posinf_elem: Vec<bool>,
    /// 勾配が 0 になる位置（全 `-inf` レーンの全要素と、`+inf` レーンの非 `+inf` 位置）。
    pub(crate) zero_elem: Vec<bool>,
    /// `+inf` 位置では当該レーンの `+inf` 個数、それ以外は 1（除算で 0 割りを作らない）。
    pub(crate) inf_count: Vec<f32>,
}

/// `logsumexp_vjp` と同じ走査・同じ判定（`nan_propagating_max_f64`）で `±inf` レーンを
/// 分類する（イシュー #3792・決定記録 §33/§51）。`create_graph` の構造側（V3）が
/// 1 階の極限規則（`+inf` レーンは `+inf` 位置へ均等分配・全 `-inf` レーンは 0）を
/// 子テープ上の `where_cond` で写すために使う。NaN レーンはどのマスクにも入れない
/// （NaN は構造側でも伝播させる）。`logsumexp_vjp` の本体は書き換えない。
pub(crate) fn logsumexp_lane_masks(input: &Tensor<f32>, dim: Option<usize>) -> LogSumExpLaneMasks {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let n = data.len();
    let mut masks = LogSumExpLaneMasks {
        guard: vec![false; n],
        posinf_elem: vec![false; n],
        zero_elem: vec![false; n],
        inf_count: vec![1.0; n],
    };
    for o in 0..outer {
        for i in 0..inner {
            let mut m = f64::NEG_INFINITY;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                m = eval::nan_propagating_max_f64(m, data[src] as f64);
            }
            if m == f64::INFINITY {
                let cnt = (0..axis_len)
                    .filter(|&a| data[(o * axis_len + a) * inner + i] == f32::INFINITY)
                    .count() as f32;
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    masks.guard[src] = true;
                    if data[src] == f32::INFINITY {
                        masks.posinf_elem[src] = true;
                        masks.inf_count[src] = cnt;
                    } else {
                        masks.zero_elem[src] = true;
                    }
                }
            } else if m == f64::NEG_INFINITY {
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    masks.guard[src] = true;
                    masks.zero_elem[src] = true;
                }
            }
        }
    }
    masks
}

#[cfg(test)]
#[path = "grad_lane_masks_tests.rs"]
mod lane_masks_tests;

/// `Op::LogSumExp`（`crate::reduce_ops::logsumexp`）の VJP。
/// [`var_vjp`] と同じ 3 段走査で `input` から `y`（forward の
/// `eval::logsumexp_along` と同じ `f64` アルゴリズム）を改めて計算し、
/// `dx_i = g · exp(x_i − y)` を `f64` で計算してから 1 回だけ `f32` へ
/// downcast する。`y == -inf`（縮約対象が全て `-inf`）の lane は勾配を
/// 明示的に `0` へマスクする（PyTorch は同じ lane で `NaN` を返すが、
/// `NaN` 勾配で学習を汚染しない安全側の判断。`docs/autodiff-reduce-
/// ops-decision.md` §2.4 参照）。`y` が `NaN`（入力に `NaN` を含む）の
/// 場合は `x_i − y` が全要素で `NaN` になるため `exp` 経由でそのまま
/// 伝播する。
///
/// **事前条件（呼び出し元が満たす）**: `dense_vec(input)`・`dense_vec(g)`・
/// `vec![0f32; data.len()]` はいずれも無検査で `input`／`g` の shape 相応の
/// サイズを確保する。本関数は backward パスでのみ呼ばれ、`input`（forward の
/// `x`）・`g`（forward の出力 `out_shape` と同じ shape を持つ上流勾配）は
/// forward 側（`crate::reduce_ops::logsumexp`）の `checked_bytes_for::<f32>` による
/// 確保前検証を経て構築済みのテンソルであるため、本関数を新たに検査する必要は
/// ない（forward が拒否する shape は tape に push されないため backward にも
/// 到達しない）。
pub(crate) fn logsumexp_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let g_data = dense_vec(g);
    let mut out = vec![0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut m = f64::NEG_INFINITY;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                m = eval::nan_propagating_max_f64(m, data[src] as f64);
            }
            // `m` が `+inf`（縮約対象に `+inf` を含む）の場合、通常の
            // `shift → exp → sum → ln` 経路は `exp(x_i − y) = exp(inf − inf) = NaN` を
            // +inf 要素の勾配に生む（forward の `y` 自体は `+inf` で正しいが VJP が
            // 壊れる）。この lane は softmax の極限（最大要素へ勾配が集中し、同点の
            // +inf 要素間では均等分配）として扱い、+inf 要素へ上流勾配を均等分配・
            // 有限要素は 0 とする分岐で特別扱いする。
            let y_is_pos_inf = m == f64::INFINITY;
            let shift = if m.is_finite() { m } else { 0.0 };
            let y = if y_is_pos_inf {
                f64::INFINITY
            } else {
                let mut acc = 0.0f64;
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    acc += (data[src] as f64 - shift).exp();
                }
                acc.ln() + shift
            };
            let y_is_neg_inf = y == f64::NEG_INFINITY;
            let out_idx = o * inner + i;
            let g_val = g_data.get(out_idx).copied().unwrap_or_else(|| {
                debug_assert!(
                    false,
                    "logsumexp_vjp: g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                );
                0.0
            }) as f64;
            if y_is_pos_inf {
                let inf_count = (0..axis_len)
                    .filter(|&a| data[(o * axis_len + a) * inner + i] == f32::INFINITY)
                    .count();
                debug_assert!(
                    inf_count > 0,
                    "logsumexp_vjp: y_is_pos_inf は +inf 要素の存在を前提とする"
                );
                let share = g_val / inf_count as f64;
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    out[src] = if data[src] == f32::INFINITY {
                        share as f32
                    } else {
                        0.0
                    };
                }
                continue;
            }
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                if y_is_neg_inf {
                    out[src] = 0.0;
                    continue;
                }
                let d = (data[src] as f64 - y).exp();
                out[src] = (g_val * d) as f32;
            }
        }
    }
    build_tensor(out, &shape)
}

/// `Op::PNorm`（`crate::reduce_ops::norm_p`）の VJP。
/// [`var_vjp`] と同じ 3 段走査で `input` から `norm`（forward の
/// `eval::vector_norm_p_along` と同じ `f64` のスケール形アルゴリズム）を改めて
/// 計算し、`dx_i = g · sign(x_i) · (|x_i| / norm)^(p−1)` を比の形（`norm^(p−1)` を
/// 直接求めず overflow を避ける）で `f64` 計算してから 1 回だけ `f32` へ
/// downcast する。`norm == 0` の lane・`x_i == 0` の要素（`p < 1` で `0^(負)` が
/// `inf` になるのを防ぐ劣勾配の選択）は勾配 0、`norm` が `NaN`（入力に `NaN` を
/// 含む）の場合は `NaN` を伝播する（`vector_norm_vjp` の L2 分岐と同じマスク構造。
/// `docs/autodiff-reduce-ops-decision.md` §2.5 参照）。
///
/// **`norm` が `+inf` になる 2 経路の区別**: (1) 入力に実際の `±inf` 要素を含む場合
/// （`mx.is_infinite()`）は `±inf` 要素へ符号付きで上流勾配を均等分配し、有限要素を
/// `0` とする。(2) `p` が極小・有効要素数が多い等で有限入力でも
/// `mx · acc.powf(1/p)` が `f64` の範囲を超えてオーバーフローする場合（`acc` 自体は
/// `[0, axis_len]` に収まり常に有限）は、`norm` を経由せず `acc` の対数域で
/// `dx_i = g · sign(x_i) · ratio_i^(p-1) · acc^((1-p)/p)` を計算する。
/// 2 経路を混同すると (2) が (1) の分岐に入り、`±inf` 要素が無いまま
/// `inf_count == 0` の 0 除算相当となって有限入力の勾配が全要素 `0` になる。
///
/// **事前条件（呼び出し元が満たす）**: [`logsumexp_vjp`] と同じ理由で、`input`／`g` は
/// forward の `checked_bytes_for::<f32>` による確保前検証を経て構築済みのため、
/// 本関数で新たに検査しない。
pub(crate) fn pnorm_vjp(
    input: &Tensor<f32>,
    p: f32,
    dim: Option<usize>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let (outer, axis_len, inner) = match dim {
        None => (1usize, input.numel(), 1usize),
        Some(axis) => (
            shape[..axis].iter().product(),
            shape[axis],
            shape[axis + 1..].iter().product(),
        ),
    };
    let data = dense_vec(input);
    let g_data = dense_vec(g);
    let p64 = p as f64;
    let mut out = vec![0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut mx = 0.0f64;
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                mx = eval::nan_propagating_max_f64(mx, (data[src] as f64).abs());
            }
            // `mx`（縮約対象の絶対値の max）が `+inf` になるのは実際に `±inf` 要素が
            // 含まれる場合のみ。一方 `norm = mx · acc.powf(1/p)` は、`p` が極小
            // （例 `p≈0.01`）かつ有効要素数が多いと有限入力でも `f64` の範囲を超えて
            // オーバーフローしうる（`acc = Σ (|x_i|/mx)^p` は常に有限で `axis_len` 以下）。
            // 「入力に `±inf` を含む」判定を `norm.is_infinite()` で行うと、この有限入力の
            // オーバーフロー lane も同じ分岐に混入し、`inf_count == 0` の 0 除算相当で
            // 勾配が全要素 0 になる（debug build では `debug_assert!` で panic）。
            // 判定は `mx.is_infinite()` に分離し、有限入力のオーバーフローは `acc` を
            // 経由した log-domain 計算で扱う。
            let input_has_inf = mx.is_infinite();
            let (norm, acc) = if mx.is_nan() {
                (f64::NAN, 0.0)
            } else if mx == 0.0 {
                (0.0, 0.0)
            } else if input_has_inf {
                (f64::INFINITY, 0.0)
            } else {
                let mut acc = 0.0f64;
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    let ratio = (data[src] as f64).abs() / mx;
                    acc += ratio.powf(p64);
                }
                (mx * acc.powf(1.0 / p64), acc)
            };
            let out_idx = o * inner + i;
            let g_val = g_data.get(out_idx).copied().unwrap_or_else(|| {
                debug_assert!(
                    false,
                    "pnorm_vjp: g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                );
                0.0
            }) as f64;
            // 入力に実際に `±inf` 要素を含む場合、通常の `ratio = |x_i| / norm` は
            // `±inf` の要素で `inf/inf = NaN` を生む（`logsumexp_vjp` の `+inf` 分岐と
            // 同じ構造）。この lane は `logsumexp_vjp` と同じ極限的な扱いとし、
            // `±inf` 要素へ符号付きで上流勾配を均等分配し、有限要素は 0 とする。
            if input_has_inf {
                let inf_count = (0..axis_len)
                    .filter(|&a| (data[(o * axis_len + a) * inner + i] as f64).is_infinite())
                    .count();
                debug_assert!(
                    inf_count > 0,
                    "pnorm_vjp: mx.is_infinite() は ±inf 要素の存在を前提とする"
                );
                let share = g_val / inf_count as f64;
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    let v = data[src] as f64;
                    out[src] = if v.is_infinite() {
                        let sign = if v > 0.0 { 1.0 } else { -1.0 };
                        (share * sign) as f32
                    } else {
                        0.0
                    };
                }
                continue;
            }
            // 有限入力での `norm` オーバーフロー（`p` が極小・有効要素数
            // が多い等）。`dNorm/dx_i = sign(x_i) · ratio_i^(p-1) ·
            // acc^((1-p)/p)`（`ratio_i = |x_i|/mx ∈ [0, 1]`）を
            // `norm` 自体を経由せず log-domain（`ln`／`exp`）で計算する。
            // `acc` は常に有限（`<= axis_len`）なので `ln(acc)` は安全に
            // 求まる。指数部が再び `f64` の範囲を超える場合は結果が
            // `±inf` になるが、これは `p` が極小になるほど真の勾配が
            // 発散するという数学的に正しい挙動であり、`±inf` 要素の
            // 存在を前提とする上記分岐（`input_has_inf`）とは区別する。
            if norm.is_infinite() {
                for a in 0..axis_len {
                    let src = (o * axis_len + a) * inner + i;
                    let v = data[src] as f64;
                    out[src] = if v == 0.0 {
                        0.0
                    } else {
                        let sign = if v > 0.0 { 1.0 } else { -1.0 };
                        let ratio = v.abs() / mx;
                        let log_mag = (p64 - 1.0) * ratio.ln() + ((1.0 - p64) / p64) * acc.ln();
                        (g_val * sign * log_mag.exp()) as f32
                    };
                }
                continue;
            }
            for a in 0..axis_len {
                let src = (o * axis_len + a) * inner + i;
                let v = data[src] as f64;
                out[src] = if norm.is_nan() {
                    f32::NAN
                } else if norm == 0.0 || v == 0.0 {
                    0.0
                } else {
                    let sign = if v > 0.0 { 1.0 } else { -1.0 };
                    let ratio = v.abs() / norm;
                    (g_val * sign * ratio.powf(p64 - 1.0)) as f32
                };
            }
        }
    }
    build_tensor(out, &shape)
}

/// `MseLoss{pred, target, reduction}` の VJP: `dPred = g · 2(pred −
/// target) / n`（mean）／`g · 2(pred − target)`（sum）、
/// `dTarget = −dPred`（`g` はスカラー上流勾配）。#190 で sum 縮約を
/// 追加（`reduction` 分岐は forward の `eval::mse_loss` と対称）。
/// `n == 0` は mean・sum ともゼロ除算を避け zeros を返す。PoC-v2-2 は
/// `target` 側の勾配計算をスキップしていたが、本実装は数学的に完全な
/// VJP を返す（`target` 側を使うか捨てるかは #18 の勾配蓄積側の責務で
/// あり、ここでは両方提供する）。
fn mse_loss_vjp(
    pred: &Tensor<f32>,
    target: &Tensor<f32>,
    g: &Tensor<f32>,
    reduction: Reduction,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = pred.shape().to_vec();
    let n = pred.numel();
    if n == 0 {
        let zeros = build_tensor(vec![0f32; 0], &shape);
        return (zeros.clone(), zeros);
    }
    let g_value = dense_vec(g).first().copied().unwrap_or(0.0);
    let pred_data = dense_vec(pred);
    let target_data = dense_vec(target);
    let scale = mse_loss_scale(g_value, n, reduction);
    let dpred_data: Vec<f32> = pred_data
        .iter()
        .zip(target_data.iter())
        .map(|(&p, &t)| scale * (p - t))
        .collect();
    let dtarget_data: Vec<f32> = dpred_data.iter().map(|&v| -v).collect();
    let dpred = build_tensor(dpred_data, &shape);
    let dtarget = build_tensor(dtarget_data, &shape);
    (dpred, dtarget)
}

/// CrossEntropy（`class_dim` 縮約後の要素数 `n` 個の平均／総和）の backward 係数。
/// Tape の VJP（`cross_entropy_loss_vjp`）と常駐チェーンの CE 部品（#4363。`scale` を
/// ホストで求めて `BackendOps::cross_entropy_loss_backward_device*` へ渡す）が同じ式を共有する
/// （別式で書くと bit がずれる）。`Mean` の分母は `n`（`n × C` ではない）、`n == 0` は 0.0。
pub(crate) fn cross_entropy_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean if n > 0 => g_value / n as f32,
        Reduction::Mean => 0.0,
        Reduction::Sum => g_value,
    }
}

/// `mse_loss_vjp`（ホスト参照実装）と融合カーネル経路（`vjp()` の
/// `Op::MseLoss` 分岐。イシュー #1045）の双方が使う `scale` 算出の
/// 共有ロジック: `dPred = scale·(pred−target)`（`Mean` は `g·2/n`、
/// `Sum` は `g·2`）。`BackendOps::mse_loss_backward` の呼び出し元が
/// このスケールを事前計算して渡す契約（`backend_ops.rs` doc 参照）
/// であり、フォールバック（`mse_loss_vjp`）と融合カーネル経路とで
/// 同一の数式を 2 か所に別実装しないための切り出し。
pub(crate) fn mse_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean => g_value * 2.0 / n as f32,
        Reduction::Sum => g_value * 2.0,
    }
}

/// `HuberLoss{pred, target, kind, delta, reduction}` の VJP:
/// `dPred = scale · grad_elem(d)`（`d = pred − target`。`grad_elem` は
/// `eval::huber_elem_grad`）、`dTarget = −dPred`（イシュー #1739。
/// `mse_loss_vjp` と同型）。`n == 0` は mean・sum ともゼロ除算を避け
/// zeros を返す。
fn huber_loss_vjp(
    pred: &Tensor<f32>,
    target: &Tensor<f32>,
    g: &Tensor<f32>,
    kind: HuberKind,
    delta: f32,
    reduction: Reduction,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = pred.shape().to_vec();
    let n = pred.numel();
    if n == 0 {
        let zeros = build_tensor(vec![0f32; 0], &shape);
        return (zeros.clone(), zeros);
    }
    let g_value = dense_vec(g).first().copied().unwrap_or(0.0);
    let pred_data = dense_vec(pred);
    let target_data = dense_vec(target);
    let scale = huber_loss_scale(g_value, n, reduction);
    let dpred_data: Vec<f32> = pred_data
        .iter()
        .zip(target_data.iter())
        .map(|(&p, &t)| scale * eval::huber_elem_grad(p - t, kind, delta))
        .collect();
    let dtarget_data: Vec<f32> = dpred_data.iter().map(|&v| -v).collect();
    let dpred = build_tensor(dpred_data, &shape);
    let dtarget = build_tensor(dtarget_data, &shape);
    (dpred, dtarget)
}

/// `huber_loss_vjp`（ホスト参照実装）と融合カーネル経路（`vjp()` の
/// `Op::HuberLoss` 分岐）の双方が使う `scale` 算出の共有ロジック
/// （`mse_loss_scale` と同型。イシュー #1739）:
/// `dPred = scale·grad_elem(pred−target)`（`Mean` は `g/n`、`Sum` は
/// `g`。`MseLoss` と異なり係数 2 は付かない——`grad_elem` 自体が
/// `d(0.5·d²)/dd = d` を含むため）。
fn huber_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean => g_value / n as f32,
        Reduction::Sum => g_value,
    }
}

/// `BceLoss{input, target, kind, reduction}` のホスト参照 VJP（`ops.
/// bce_loss_backward` が `Unsupported` のときのみ呼ばれる。イシュー
/// #1737）。`eval::bce_elem_grad_input`／`bce_elem_grad_target`
/// （forward 要素式 `eval::bce_elem_loss` と対をなす意味論の正）に
/// `bce_loss_scale` を乗じて `dInput`／`dTarget` を構成する。`n == 0`
/// は `mse_loss_vjp` と同じくゼロ除算を避け zeros を返す。
fn bce_loss_vjp(
    input: &Tensor<f32>,
    target: &Tensor<f32>,
    kind: BceKind,
    g: &Tensor<f32>,
    reduction: Reduction,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = input.shape().to_vec();
    let n = input.numel();
    if n == 0 {
        let zeros = build_tensor(vec![0f32; 0], &shape);
        return (zeros.clone(), zeros);
    }
    let g_value = dense_vec(g).first().copied().unwrap_or(0.0);
    let input_data = dense_vec(input);
    let target_data = dense_vec(target);
    let scale = bce_loss_scale(g_value, n, reduction);
    let dinput_data: Vec<f32> = input_data
        .iter()
        .zip(target_data.iter())
        .map(|(&p, &y)| scale * eval::bce_elem_grad_input(p, y, kind))
        .collect();
    let dtarget_data: Vec<f32> = input_data
        .iter()
        .zip(target_data.iter())
        .map(|(&p, &y)| scale * eval::bce_elem_grad_target(p, y, kind))
        .collect();
    let dinput = build_tensor(dinput_data, &shape);
    let dtarget = build_tensor(dtarget_data, &shape);
    (dinput, dtarget)
}

/// `mse_loss_vjp`（ホスト参照実装）と融合カーネル経路（`vjp()` の
/// `Op::BceLoss` 分岐。イシュー #1737）の双方が使う `scale` 算出の
/// 共有ロジック: `dInput = scale·bce_elem_grad_input(..)`（`Mean` は
/// `g/n`、`Sum` は `g`。`mse_loss_scale` の `2` 倍係数〈二乗誤差由来〉
/// は BCE には現れないため異なる式）。`BackendOps::bce_loss_backward`
/// の呼び出し元がこのスケールを事前計算して渡す契約
/// （`backend_ops.rs` doc 参照）。
fn bce_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean => g_value / n as f32,
        Reduction::Sum => g_value,
    }
}

/// `CrossEntropyLoss(logits, targets)` の VJP:
/// `d loss / d logits[..., c, ...] = (softmax(logits)[..., c, ...] − 1{c == t}) × g`
/// （`g` はサンプルごとのスカラー係数。`Mean` は `g = upstream / N`、
/// `Sum` は `g = upstream`。`N` はサンプル数 `= targets.numel()`）。
/// `eval::softmax_along` を再利用し、forward（`eval::cross_entropy_loss`
/// の log-sum-exp）と数式の実体を分離しない（`grad.rs` 冒頭 doc）。
/// `targets` は非追跡のため戻り値は `logits` 側の勾配のみ（呼び出し元
/// `vjp()` の `CrossEntropyLoss` 分岐参照）。
pub(crate) fn cross_entropy_loss_vjp(
    logits: &Tensor<f32>,
    targets: &Tensor<i32>,
    class_dim: usize,
    reduction: Reduction,
    upstream: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = logits.shape().to_vec();
    let outer: usize = shape[..class_dim].iter().product();
    let axis_len = shape[class_dim];
    let inner: usize = shape[class_dim + 1..].iter().product();
    let n = outer * inner;

    let softmax = eval::softmax_along(logits, class_dim);
    let mut grad = dense_vec(&softmax);
    let target_data = eval::dense_vec_i32(targets);

    let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
    let scale = cross_entropy_loss_scale(g_value, n, reduction);

    for o in 0..outer {
        for i in 0..inner {
            let t = target_data[o * inner + i];
            // forward（`Var::cross_entropy_loss`）が事前検査済みの前提
            // （`0 <= t < axis_len`）。範囲外は契約違反であり
            // `debug_assert!` で検知しつつ onehot 減算をスキップする
            // 安全側フォールバック（`eval::cross_entropy_loss` と同型の
            // 契約違反対応）。
            if t >= 0 && (t as usize) < axis_len {
                let idx = (o * axis_len + t as usize) * inner + i;
                grad[idx] -= 1.0;
            } else {
                debug_assert!(
                    false,
                    "cross_entropy_loss_vjp: target 添字が範囲外（契約違反）"
                );
            }
        }
    }
    let scaled: Vec<f32> = grad.iter().map(|&v| v * scale).collect();
    build_tensor(scaled, &shape)
}

/// `L1Loss{pred, target}` の要素ごとの劣勾配（`d = pred − target`。
/// イシュー #2166）。`dPred[k] = scale·sign(d[k])`（`sign(0) = 0`、
/// `NaN` はそのまま `NaN` を伝播）。`Op::L1Loss` 分岐が呼ぶ（`BackendOps`
/// に対応メソッドがないため常にホスト計算。`tape::Op::L1Loss` doc
/// 参照）。`dTarget = −dPred` は呼び出し元が単純な符号反転（新規
/// カーネル起動なし）で求める（`Op::MseLoss` 分岐と同じパターン）。
fn l1_loss_vjp(pred: &Tensor<f32>, target: &Tensor<f32>, scale: f32) -> Vec<f32> {
    let pred_data = dense_vec(pred);
    let target_data = dense_vec(target);
    pred_data
        .iter()
        .zip(target_data.iter())
        .map(|(&p, &t)| scale * l1_grad_sign(p - t))
        .collect()
}

/// [`l1_loss_vjp`] が使う `sign` 関数（`sign(0) = 0`・`NaN` は `NaN` を
/// 伝播。標準ライブラリの `f32::signum`（`0.0`/`-0.0` をそれぞれ
/// `1.0`/`-1.0` に丸め `sign(0) = 0` 契約と異なる）を使わず手書きする
/// 理由）。
fn l1_grad_sign(d: f32) -> f32 {
    if d.is_nan() {
        f32::NAN
    } else if d > 0.0 {
        1.0
    } else if d < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `CosineEmbeddingLoss` の VJP（イシュー #2167）。`crate::loss_ops::
/// cosine_embedding_loss` doc の数式を `x1`／`x2` について微分する。
/// `y[n] == 1.0` は符号反転（`dx1 = −s·d(cos)/d(x1)`）、`y[n] == -1.0`
/// は hinge が有効（`cos − margin >= 0`。`clamp_min` の VJP 契約——
/// 境界ちょうど 0 でも勾配を通す）なときのみ `dx1 = s·d(cos)/d(x1)` を
/// 流す。`scale` は `Mean`／`Sum` 縮約済みの上流勾配係数（`f64`）。
pub(crate) fn cosine_embedding_loss_vjp(
    x1: &Tensor<f32>,
    x2: &Tensor<f32>,
    y: &Tensor<f32>,
    margin: f32,
    scale: f64,
) -> (Tensor<f32>, Tensor<f32>) {
    const EPSILON: f64 = 1e-12;
    let shape = x1.shape().to_vec();
    let (n, d) = if shape.len() == 1 {
        (1usize, shape[0])
    } else {
        (shape[0], shape[1])
    };
    let x1_data = dense_vec(x1);
    let x2_data = dense_vec(x2);
    let y_data = dense_vec(y);
    let mut dx1 = vec![0f32; x1_data.len()];
    let mut dx2 = vec![0f32; x1_data.len()];

    for (i, &y_v) in y_data.iter().enumerate().take(n) {
        let base = i * d;
        let mut m1 = EPSILON;
        let mut m2 = EPSILON;
        let mut dot = 0.0f64;
        for k in 0..d {
            let a = x1_data[base + k] as f64;
            let b = x2_data[base + k] as f64;
            m1 += a * a;
            m2 += b * b;
            dot += a * b;
        }
        // forward（`eval::cosine_embedding_loss_forward`）と同じ理由で各ノルムを先に
        // `sqrt` してから乗じる（`(m1 * m2).sqrt()` の中間積 overflow を避ける）。
        let denom = m1.sqrt() * m2.sqrt();
        let cos = dot / denom;
        let y_i = y_v as f64;
        // `y == 1` は常に流す。`y == -1` は hinge（`cos − margin >= 0`）
        // が有効なときのみ流す（`clamp_min` の VJP 契約）。
        let coeff = if y_i > 0.0 {
            -1.0
        } else if cos - margin as f64 >= 0.0 {
            1.0
        } else {
            0.0
        };
        if coeff == 0.0 {
            continue;
        }
        for k in 0..d {
            let a = x1_data[base + k] as f64;
            let b = x2_data[base + k] as f64;
            let dcos_dx1 = b / denom - cos * a / m1;
            let dcos_dx2 = a / denom - cos * b / m2;
            dx1[base + k] = (scale * coeff * dcos_dx1) as f32;
            dx2[base + k] = (scale * coeff * dcos_dx2) as f32;
        }
    }
    (build_tensor(dx1, &shape), build_tensor(dx2, &shape))
}

/// 要素ごと損失 4 種（イシュー #2652）の VJP 共通 `scale`（`Mean` は `g/n`、`Sum` は
/// `g`。`f64`）。`n > 0` は呼び出し側で保証する。
pub(crate) fn elementwise_loss_scale(
    upstream: &Tensor<f32>,
    reduction: Reduction,
    n: usize,
) -> f64 {
    let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
    match reduction {
        Reduction::Mean => f64::from(g_value) / n as f64,
        Reduction::Sum => f64::from(g_value),
    }
}

/// `MarginRankingLoss` の VJP（イシュー #2167）。`crate::loss_ops::
/// margin_ranking_loss` doc の数式を微分する。hinge が有効
/// （`raw = −y_i·(x1_i−x2_i)+margin >= 0`。`clamp_min` の VJP 契約）な
/// 要素のみ `dx1_i = −s·y_i`・`dx2_i = +s·y_i` を流す。
pub(crate) fn margin_ranking_loss_vjp(
    x1: &Tensor<f32>,
    x2: &Tensor<f32>,
    y: &Tensor<f32>,
    margin: f32,
    scale: f64,
) -> (Tensor<f32>, Tensor<f32>) {
    let x1_data = dense_vec(x1);
    let x2_data = dense_vec(x2);
    let y_data = dense_vec(y);
    let numel = x1_data.len();
    let mut dx1 = vec![0f32; numel];
    let mut dx2 = vec![0f32; numel];
    for i in 0..numel {
        let y_i = y_data[i] as f64;
        let raw = -y_i * (x1_data[i] as f64 - x2_data[i] as f64) + margin as f64;
        if raw >= 0.0 {
            dx1[i] = (-scale * y_i) as f32;
            dx2[i] = (scale * y_i) as f32;
        }
    }
    (build_tensor(dx1, x1.shape()), build_tensor(dx2, x1.shape()))
}

/// `TripletMarginLoss` の VJP（イシュー #2167）。`crate::loss_ops::
/// triplet_margin_loss` doc §「勾配」の配分規則
/// （`eval::triplet_distance_stats`・`eval::p_norm_grad_f64` を再利用し
/// forward と同じ距離統計を再計算する）をそのまま実装する。hinge が
/// 無効な要素は寄与 0。
pub(crate) fn triplet_margin_loss_vjp(
    anchor: &Tensor<f32>,
    positive: &Tensor<f32>,
    negative: &Tensor<f32>,
    options: &crate::loss_ops::TripletMarginOptions,
    scale: f64,
) -> (Tensor<f32>, Tensor<f32>, Tensor<f32>) {
    let shape = anchor.shape().to_vec();
    let (n, d) = if shape.len() == 1 {
        (1usize, shape[0])
    } else {
        (shape[0], shape[1])
    };
    let anchor_data: Vec<f64> = dense_vec(anchor).iter().map(|&v| v as f64).collect();
    let positive_data: Vec<f64> = dense_vec(positive).iter().map(|&v| v as f64).collect();
    let negative_data: Vec<f64> = dense_vec(negative).iter().map(|&v| v as f64).collect();
    let p = options.p_value() as f64;
    let eps = options.eps_value() as f64;
    let margin = options.margin_value() as f64;
    let swap = options.swap_value();

    let mut danchor = vec![0f32; anchor_data.len()];
    let mut dpositive = vec![0f32; anchor_data.len()];
    let mut dnegative = vec![0f32; anchor_data.len()];

    let params = eval::TripletDistanceParams { p, eps, swap };
    for i in 0..n {
        let base = i * d;
        let (stats, diff_ap, diff_an, diff_pn) = eval::triplet_distance_stats(
            &anchor_data,
            &positive_data,
            &negative_data,
            base,
            d,
            &params,
        );
        // `neg_distance()` は分岐で `d_an`／`d_pn` を選ぶ（係数付き和
        // `an_coeff·d_an + (1−an_coeff)·d_pn` だと `swap` 有効時に一方が `inf`・係数が
        // 丁度 `0.0` でも `0.0 * inf = NaN` になるため。forward
        // 〈`eval::triplet_margin_loss_forward`〉と同じ判定にする）。
        let d_neg = stats.neg_distance();
        let hinge_active = stats.d_ap - d_neg + margin >= 0.0;
        if !hinge_active {
            continue;
        }
        let g_ap = eval::p_norm_grad_f64(&diff_ap, p, stats.d_ap);
        let g_an = eval::p_norm_grad_f64(&diff_an, p, stats.d_an);
        let g_pn = if swap {
            eval::p_norm_grad_f64(&diff_pn, p, stats.d_pn)
        } else {
            vec![0.0; d]
        };
        let c_an = stats.an_coeff;
        let c_pn = 1.0 - stats.an_coeff;
        for k in 0..d {
            // `dL/da = g_ap − c_an·g_an`・`dL/dp = −g_ap − c_pn·g_pn`・
            // `dL/dn = c_an·g_an + c_pn·g_pn`（モジュール doc「勾配」の
            // 連鎖律導出。`diff_ap = a−p`・`diff_an = a−n`・
            // `diff_pn = p−n` の係数を代入した結果）。
            let da = g_ap[k] - c_an * g_an[k];
            let dp = -g_ap[k] - c_pn * g_pn[k];
            let dn = c_an * g_an[k] + c_pn * g_pn[k];
            danchor[base + k] = (scale * da) as f32;
            dpositive[base + k] = (scale * dp) as f32;
            dnegative[base + k] = (scale * dn) as f32;
        }
    }
    (
        build_tensor(danchor, &shape),
        build_tensor(dpositive, &shape),
        build_tensor(dnegative, &shape),
    )
}

/// `CosineSimilarity` の VJP（イシュー #3821）。`upstream` は出力 shape（`dim` を除いた shape）の
/// テンソルで、損失のスカラー upstream とは異なり (outer, inner) の添字でスライスごとに掛ける。
/// `∂s/∂x1_k = g·(x2_k/(c1·c2) − s·x1_k/(c1·n1))`。`n1 == 0` のとき第 2 項は 0。
/// `0 < n1 < eps` でも第 2 項を流す（クランプを勾配に記録しない straight-through。
/// PyTorch と同じ。設計記録 §5・#3768 Q2 (a)）。x2 側は対称。
pub(crate) fn cosine_similarity_vjp(
    x1: &Tensor<f32>,
    x2: &Tensor<f32>,
    upstream: &Tensor<f32>,
    dim: usize,
    eps: f32,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = x1.shape().to_vec();
    let d1 = dense_vec(x1);
    let d2 = dense_vec(x2);
    let g = dense_vec(upstream);
    // 入力が空なら勾配も空。巨大な軸と 0 の軸が並ぶ shape で外側ループが空の内側を
    // 事実上無限回まわるのを防ぐ。
    if d1.is_empty() {
        return (
            build_tensor(Vec::new(), &shape),
            build_tensor(Vec::new(), &shape),
        );
    }
    let (outer, len, inner) = eval::axis_split(&shape, dim);
    let mut dx1 = vec![0f32; d1.len()];
    let mut dx2 = vec![0f32; d1.len()];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * len * inner + i;
            let gv = g[o * inner + i] as f64;
            let st = eval::cosine_slice_stats(&d1, &d2, base, len, inner, eps as f64);
            for k in 0..len {
                let idx = base + k * inner;
                let a = d1[idx] as f64;
                let b = d2[idx] as f64;
                let t1 = if st.n1 == 0.0 {
                    0.0
                } else {
                    st.s * a / (st.c1 * st.n1)
                };
                let t2 = if st.n2 == 0.0 {
                    0.0
                } else {
                    st.s * b / (st.c2 * st.n2)
                };
                dx1[idx] = (gv * (b / (st.c1 * st.c2) - t1)) as f32;
                dx2[idx] = (gv * (a / (st.c1 * st.c2) - t2)) as f32;
            }
        }
    }
    (build_tensor(dx1, &shape), build_tensor(dx2, &shape))
}

/// `PairwiseDistance` の VJP（イシュー #3821）。`upstream` は距離ごとのテンソル（`keepdim` に
/// 依らず要素数は行数）。`dx1 = g·∇‖diff‖_p`・`dx2 = −dx1`（`diff = x1 − x2 + eps`、
/// `eval::p_norm_grad_f64` を triplet と共有）。
pub(crate) fn pairwise_distance_vjp(
    x1: &Tensor<f32>,
    x2: &Tensor<f32>,
    upstream: &Tensor<f32>,
    p: f32,
    eps: f32,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = x1.shape().to_vec();
    let d = shape[shape.len() - 1];
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let d1 = dense_vec(x1);
    let d2 = dense_vec(x2);
    let g = dense_vec(upstream);
    let mut dx1 = vec![0f32; d1.len()];
    let mut dx2 = vec![0f32; d1.len()];
    for (r, &g_r) in g.iter().enumerate().take(rows) {
        let base = r * d;
        let diff = eval::pairwise_row_diff(&d1, &d2, base, d, eps as f64);
        let dist = eval::p_norm_f64(&diff, p as f64);
        let grad = eval::p_norm_grad_f64(&diff, p as f64, dist);
        let gv = g_r as f64;
        for k in 0..d {
            let v = (gv * grad[k]) as f32;
            dx1[base + k] = v;
            dx2[base + k] = (-(gv * grad[k])) as f32;
        }
    }
    (build_tensor(dx1, &shape), build_tensor(dx2, &shape))
}

/// `PoissonNllLoss` の VJP（イシュー #2167）。`crate::loss_ops::
/// poisson_nll_loss` doc の数式を微分する。`full = true` かつ
/// `t > 1` の要素のみ `dt` に Stirling 項の微分を加える。
pub(crate) fn poisson_nll_loss_vjp(
    input: &Tensor<f32>,
    target: &Tensor<f32>,
    options: &crate::loss_ops::PoissonNllOptions,
    scale: f64,
) -> (Tensor<f32>, Tensor<f32>) {
    let input_data = dense_vec(input);
    let target_data = dense_vec(target);
    let numel = input_data.len();
    let log_input = options.log_input_value();
    let full = options.full_value();
    let eps = options.eps_value() as f64;

    let mut dinput = vec![0f32; numel];
    let mut dtarget = vec![0f32; numel];
    for i in 0..numel {
        let x = input_data[i] as f64;
        let t = target_data[i] as f64;
        let (mut dx, mut dt) = if log_input {
            (x.exp() - t, -x)
        } else {
            (1.0 - t / (x + eps), -(x + eps).ln())
        };
        if full && t > 1.0 {
            dt += t.ln() + 0.5 / t;
        }
        dx *= scale;
        dt *= scale;
        dinput[i] = dx as f32;
        dtarget[i] = dt as f32;
    }
    (
        build_tensor(dinput, input.shape()),
        build_tensor(dtarget, input.shape()),
    )
}

/// `CtcLoss` の VJP（イシュー #2168）。数式・β の規約（現フレームの
/// emission を含めない設計。`docs/autodiff-ctc-design.md` §2.4）は
/// `crate::loss_ops::ctc_loss` doc 参照。forward
/// （`eval::ctc_loss_forward`）とは独立に α・β を再計算する（`α` のみの
/// forward と共有しない——他の損失 `Op` と同じ「backward 時に再計算
/// する」設計）。`g_value` は upstream スカラ（出力 shape `[]`）、
/// reduction ごとのサンプル別スケール（`Mean` は
/// `g_value/(N·max(tl_n,1))`、`Sum` は `g_value`）はここで計算する
/// （サンプルごとに `tl_n` が異なり単一の `scale` に閉じないため、
/// 他損失と異なり呼び出し元では計算しない）。
#[allow(clippy::too_many_arguments)]
fn ctc_loss_vjp(
    log_probs: &Tensor<f32>,
    targets: &Tensor<i32>,
    input_lengths: &[usize],
    target_lengths: &[usize],
    options: &crate::loss_ops::CtcLossOptions,
    reduction: Reduction,
    g_value: f64,
) -> Tensor<f32> {
    let shape = log_probs.shape().to_vec();
    let (_, n, c) = (shape[0], shape[1], shape[2]);
    let mut grad = vec![0f32; log_probs.numel()];
    if n == 0 {
        return build_tensor(grad, &shape);
    }

    let data = dense_vec(log_probs);
    let blank = options.blank_value();
    let blank_i32 = blank as i32;
    let zero_infinity = options.zero_infinity_value();
    let sample_targets = eval::ctc_sample_targets(targets, target_lengths);

    for sample in 0..n {
        let t_n = input_lengths[sample];
        let tl_n = target_lengths[sample];
        if t_n == 0 {
            // `T_n=0` は α／β 行列を持てない（tl_n=0 の nll=0 も
            // tl_n>0 の nll=+inf も、いずれも寄与するフレームが
            // 存在しないため勾配は初期値の全 0 のまま）。
            continue;
        }
        let ext = eval::ctc_extended_labels(&sample_targets[sample], blank);
        let l_prime = ext.len();
        let last = l_prime - 1;
        let lp_at = |t: usize, k: usize| -> f64 { data[t * n * c + sample * c + k] as f64 };

        // α: [0, t_n) x [0, l_prime)（forward と同じ再帰。
        // `eval::ctc_loss_forward` とは独立に再計算する）。
        let mut alpha = vec![vec![f64::NEG_INFINITY; l_prime]; t_n];
        alpha[0][0] = lp_at(0, ext[0] as usize);
        if l_prime > 1 {
            alpha[0][1] = lp_at(0, ext[1] as usize);
        }
        for t in 1..t_n {
            for s in 0..l_prime {
                let mut acc = alpha[t - 1][s];
                if s >= 1 {
                    acc = eval::log_add_exp_f64(acc, alpha[t - 1][s - 1]);
                }
                if s >= 2 && ext[s] != blank_i32 && ext[s] != ext[s - 2] {
                    acc = eval::log_add_exp_f64(acc, alpha[t - 1][s - 2]);
                }
                alpha[t][s] = eval::ctc_add_emission(acc, lp_at(t, ext[s] as usize));
            }
        }

        let nll = if l_prime == 1 {
            -alpha[t_n - 1][last]
        } else {
            -eval::log_add_exp_f64(alpha[t_n - 1][last], alpha[t_n - 1][last - 1])
        };

        if nll.is_nan() {
            // `log_probs` 由来の `NaN` 伝播（値検査は行わない方針。
            // `crate::loss_ops::ctc_loss` doc 参照）。
            for t in 0..t_n {
                for k in 0..c {
                    grad[t * n * c + sample * c + k] = f32::NAN;
                }
            }
            continue;
        }
        if nll.is_infinite() && nll > 0.0 {
            if zero_infinity {
                // このサンプルの寄与は損失・勾配とも 0（初期値のまま）。
                continue;
            }
            // 整列不能・zero_infinity=false: 数学的に未定義のため
            // 有効フレームの勾配を明示的に NaN とする（`exp(-inf+inf)`
            // の NaN に暗黙に任せない。PyTorch も NaN を返す規約に
            // 合わせる）。
            for t in 0..t_n {
                for k in 0..c {
                    grad[t * n * c + sample * c + k] = f32::NAN;
                }
            }
            continue;
        }

        // β: 現フレーム t の emission を α 側で 1 回のみ数えるよう、
        // β_t(s) は「frames [t+1, t_n) だけを使った完了確率」と定義する
        // （標準 Graves 規約——α・β 双方が現フレームを含み lcab から
        // lp を 1 回引く——は lp=-inf で -inf-(-inf)=NaN になるため
        // 不採用。`docs/autodiff-ctc-design.md` §2.4）。
        let mut beta = vec![vec![f64::NEG_INFINITY; l_prime]; t_n];
        beta[t_n - 1][last] = 0.0;
        if l_prime > 1 {
            beta[t_n - 1][last - 1] = 0.0;
        }
        for t in (0..t_n - 1).rev() {
            for s in 0..l_prime {
                let mut acc = eval::ctc_add_emission(lp_at(t + 1, ext[s] as usize), beta[t + 1][s]);
                if s + 1 < l_prime {
                    acc = eval::log_add_exp_f64(
                        acc,
                        eval::ctc_add_emission(
                            lp_at(t + 1, ext[s + 1] as usize),
                            beta[t + 1][s + 1],
                        ),
                    );
                }
                if s + 2 < l_prime && ext[s + 2] != blank_i32 && ext[s + 2] != ext[s] {
                    acc = eval::log_add_exp_f64(
                        acc,
                        eval::ctc_add_emission(
                            lp_at(t + 1, ext[s + 2] as usize),
                            beta[t + 1][s + 2],
                        ),
                    );
                }
                beta[t][s] = acc;
            }
        }

        let scale = match reduction {
            Reduction::Mean => g_value / (n as f64 * (tl_n.max(1) as f64)),
            Reduction::Sum => g_value,
        };

        for t in 0..t_n {
            // `lcab_{t,k} = logsumexp_{s: ext[s]=k}(alpha[t][s]+beta[t][s])`。
            // 同一クラス k が複数の拡張ラベル位置に現れうるため
            // logaddexp で集約する（単純な max ではなく厳密な和）。
            let mut lcab = vec![f64::NEG_INFINITY; c];
            for s in 0..l_prime {
                let k = ext[s] as usize;
                // `alpha[t][s]` が到達不能（`-inf`）なら、`beta[t][s]` が `+inf` の
                // emission に汚染されていても `lcab` への寄与は `-inf` のまま維持する
                // （`eval::ctc_add_emission` と同じ「`-inf` は加算相手を問わず支配する」
                // 規約。素朴な `+` だと `-inf + inf = NaN`）。
                let v = eval::ctc_add_emission(alpha[t][s], beta[t][s]);
                lcab[k] = eval::log_add_exp_f64(lcab[k], v);
            }
            for (k, &lcab_k) in lcab.iter().enumerate() {
                if lcab_k == f64::NEG_INFINITY {
                    // このクラスはこの時刻で寄与しない（勾配 0 のまま）。
                    continue;
                }
                // γ_{t,k} = exp(lcab − log P) = exp(lcab + nll)
                // （`nll = −log P` なので `log P = −nll`）。
                // ∂nll/∂lp[t,n,k] = −γ_{t,k}。
                let gamma = (lcab_k + nll).exp();
                grad[t * n * c + sample * c + k] = (-gamma * scale) as f32;
            }
        }
    }

    build_tensor(grad, &shape)
}

/// `CrossEntropyLossWithOptions` の VJP（イシュー #2166）。
/// `eval::cross_entropy_loss_with_options_forward` の数式（doc 参照）を
/// クラス `c` について微分した
/// `dx_c = s·[(1−ε)·w[t_s]·(p_c − 1{c==t_s}) + (ε/C)·(p_c·Σ_k w_k − w_c)]`
/// （`p_c = softmax(logits)[c]`。`s` は `Mean` なら `g/W`〈`W` は forward
/// と同じ非 ignore サンプルの重み和〉・`Sum` なら `g`〈`W` に依存
/// しない〉。早期 return が 2 つある: ①全クラスの重み `Σ_k w_k` が
/// 0（度外れケース。`Mean`／`Sum` とも勾配全体を 0 にする）、
/// ②`Mean` かつ `W == 0`（`Σ_k w_k != 0` でも forward が損失 0.0
/// を返す Mean 専用契約と対で勾配を 0 にする）。`Sum` は `W == 0`
/// でも早期 return せず、`Σ_k w_k != 0`〈target クラスの重みだけが
/// 0〉なら smoothing 項の非ゼロ寄与を保つ。doc 参照）
/// を直接構成する。ignore されたサンプルの行は 0（`Op::
/// CrossEntropyLossWithOptions` doc 参照）。`targets`／
/// `options.class_weight` は非追跡のため戻り値は `logits` 側の勾配のみ
/// （呼び出し元 `vjp()` の `CrossEntropyLossWithOptions` 分岐参照）。
pub(crate) fn cross_entropy_loss_with_options_vjp(
    logits: &Tensor<f32>,
    targets: &Tensor<i32>,
    class_dim: usize,
    reduction: Reduction,
    options: &crate::loss_ops::CrossEntropyOptions,
    upstream: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = logits.shape().to_vec();
    // 要素数ゼロ（shape のいずれかの次元が 0）のとき、`shape[..class_dim]`／
    // `shape[class_dim+1..]` の部分積は無関係な次元（例: `usize::MAX`）を含みうり、
    // 部分積単体で usize オーバーフローしうる（`eval::cross_entropy_loss_with_options_
    // forward`・`softmax_along` と同型のガード）。要素数 0 なら勾配も要素なしの
    // 同 shape テンソルとして返す（forward が損失 0.0 を返すため勾配も寄与しない）。
    if shape.contains(&0) {
        return build_tensor(Vec::new(), &shape);
    }
    let outer: usize = shape[..class_dim].iter().product();
    let axis_len = shape[class_dim];
    let inner: usize = shape[class_dim + 1..].iter().product();

    let softmax = eval::softmax_along(logits, class_dim);
    let p = dense_vec(&softmax);
    let target_data = eval::dense_vec_i32(targets);

    let eps = options.label_smoothing_value() as f64;
    let ignore_index = options.ignore_index_value();
    let weights: Vec<f64> = match options.class_weight_value() {
        Some(cw) => dense_vec(cw).iter().map(|&v| v as f64).collect(),
        None => vec![1.0f64; axis_len],
    };
    let total_weight_all_classes: f64 = weights.iter().sum();

    // `W`（forward と同じ「非 ignore サンプルの `w[t_s]` 総和」）を
    // 独立に再計算する（`eval::cross_entropy_loss_with_options_
    // forward` と同じ縮約順序・`f64` 蓄積）。`Mean` の分母として使う
    // ほか、`Mean` 専用の `W == 0` 早期 return 判定にも使う（下記）。
    let mut denom_w: f64 = 0.0;
    for o in 0..outer {
        for i in 0..inner {
            let t = target_data[o * inner + i];
            if ignore_index == Some(t) {
                continue;
            }
            if t >= 0 && (t as usize) < axis_len {
                denom_w += weights[t as usize];
            }
        }
    }

    // 全クラスの重みが 0（`total_weight_all_classes == 0`。`weights`
    // は非負値検証済みのためこれは各 `w_c == 0` と同値）は、`term1`・
    // `term2` のいずれも数学的に 0 になる度外れなケースである。
    // `p_c`（`logits` 由来）に `NaN`／`inf` が含まれていると
    // `0 * NaN = NaN` で汚染されうるため、`s` を経由せず即座に要素
    // すべて 0 の勾配テンソルを返す（`eval::cross_entropy_loss_with_
    // options_forward` の「全クラス 0」契約と対）。
    //
    // これは `denom_w == 0`（target クラスの重み和 `W` のみが 0）とは区別する。
    // 後者は他クラスの重みが非ゼロであれば `term2`（smoothing 項）が正当に非ゼロ
    // 寄与を持つため、`Sum` はそれをそのまま反映する必要がある（`denom_w == 0` 一律で
    // 勾配 0 に潰すと smoothing 項由来の勾配を誤って消してしまう）。
    if total_weight_all_classes == 0.0 {
        return build_tensor(vec![0f32; logits.numel()], &shape);
    }

    // `Mean` は `W`（`denom_w`）による正規化が本質的なため、`W == 0`
    // は forward が損失 0.0（doc §2.2「Mean 専用の W == 0 契約」）を
    // 返すのと対で勾配も 0 にする。ここも `s = 0.0` を経由して後続ループへ進めると、
    // `p_c`（`logits` 由来）に `NaN`／`inf` が含まれる場合 `0.0 * NaN = NaN` へ
    // 汚染されうるため（`total_weight_all_classes == 0` の早期 return と同型の問題）、
    // `s` を経由せず即座に要素すべて 0 の勾配テンソルを返す。`Sum` は `denom_w` に
    // 正規化を依存しないため下の通常経路で `term2`（smoothing 項）の非ゼロ寄与を
    // 正しく反映する。
    if reduction == Reduction::Mean && denom_w == 0.0 {
        return build_tensor(vec![0f32; logits.numel()], &shape);
    }

    let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0) as f64;
    let s = match reduction {
        Reduction::Mean => g_value / denom_w,
        Reduction::Sum => g_value,
    };

    let mut grad = vec![0f32; logits.numel()];
    for o in 0..outer {
        for i in 0..inner {
            let t = target_data[o * inner + i];
            if ignore_index == Some(t) {
                // ignore されたサンプルの行は 0 のまま（`Op::
                // CrossEntropyLossWithOptions` doc 参照）。
                continue;
            }
            let in_range = t >= 0 && (t as usize) < axis_len;
            debug_assert!(
                in_range,
                "cross_entropy_loss_with_options_vjp: target 添字が範囲外（契約違反）"
            );
            if !in_range {
                continue;
            }
            let w_t = weights[t as usize];
            for (a, &w_a) in weights.iter().enumerate() {
                let idx = (o * axis_len + a) * inner + i;
                let p_c = p[idx] as f64;
                let delta = if (t as usize) == a { 1.0 } else { 0.0 };
                let term1 = (1.0 - eps) * w_t * (p_c - delta);
                let term2 = (eps / axis_len as f64) * (p_c * total_weight_all_classes - w_a);
                grad[idx] = (s * (term1 + term2)) as f32;
            }
        }
    }
    build_tensor(grad, &shape)
}

#[cfg(test)]
mod cross_entropy_with_options_vjp_empty_tensor_overflow_tests {
    use super::*;
    use fandhe_ai_tensor_core::Tensor;

    // 回帰検証: forward 側（`eval::cross_entropy_loss_with_options_forward`）と
    // 同型の部分積オーバーフローが vjp 側にもある（`shape[..class_dim]`／
    // `shape[class_dim+1..]` の部分積が `checked_numel` の吸収を経由しないため）。
    // 冒頭の空 shape 早期 return で panic せず、要素数 0 の勾配テンソルを返すことを
    // 確認する。
    #[test]
    fn cross_entropy_loss_with_options_vjp_empty_tensor_with_overflow_prone_shape_does_not_panic() {
        let shape = [0usize, 1, usize::MAX, usize::MAX];
        let logits = Tensor::<f32>::new(Vec::new(), &shape)
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let targets = Tensor::<i32>::new(Vec::new(), &[0usize, usize::MAX, usize::MAX])
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let options = crate::loss_ops::CrossEntropyOptions::default().label_smoothing(0.1);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");
        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Mean,
            &options,
            &upstream,
        );
        assert_eq!(out.shape(), &shape);
        assert_eq!(out.numel(), 0);
    }

    // 回帰検証: `Mean` で非 ignore サンプルの重み和 `denom_w` が 0（全クラスの
    // `class_weight` が 0）の場合、`s = g/denom_w` を経由すると `s = 0` になるものの、
    // 後続ループで `logits` の `NaN` と乗算されると `0 * NaN = NaN` となり勾配が
    // NaN 化しうる。`denom_w == 0` を検知した時点で同 shape のゼロ勾配を早期
    // return することを確認する。
    #[test]
    fn cross_entropy_loss_with_options_vjp_zero_denom_w_with_nan_logits_returns_zero_grad() {
        // shape [1, 2]（1 サンプル・2 クラス）。全クラスの重みを 0 に
        // することで denom_w = 0 を作り、logits に NaN を混入させる。
        let logits = Tensor::<f32>::new(vec![f32::NAN, 1.0f32], &[1usize, 2usize])
            .expect("test fixture: logits テンソル構築");
        let targets =
            Tensor::<i32>::new(vec![0i32], &[1usize]).expect("test fixture: targets テンソル構築");
        let class_weight = Tensor::<f32>::new(vec![0.0f32, 0.0f32], &[2usize])
            .expect("test fixture: class_weight テンソル構築（全クラス重み 0）");
        let options = crate::loss_ops::CrossEntropyOptions::default().class_weight(class_weight);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");

        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Mean,
            &options,
            &upstream,
        );

        let grad = dense_vec(&out);
        assert_eq!(grad.len(), 2);
        assert!(
            grad.iter().all(|&v| v == 0.0f32),
            "denom_w == 0 のとき勾配はゼロであるべき（NaN 混入は不可）: {grad:?}"
        );
    }

    // 回帰検証: 上記テストと同条件（全クラス `class_weight` 0・`logits` に `NaN` 混入）
    // を `Sum` reduction で確認する。`Sum` が `s = g` を経由すると `term1 =
    // (1-eps)*w_t*(p_c-delta)` の `w_t == 0` と `p_c`（`NaN` 混入の softmax 由来）の
    // 乗算で `0 * NaN = NaN` となり、`docs/autodiff-loss-ops-decision.md` §2.2 の
    // 「W == 0 は損失 0.0・勾配 0」契約に違反する。全クラス 0 は
    // `total_weight_all_classes == 0` の早期 return で `Sum` でもゼロ勾配になる。
    #[test]
    fn cross_entropy_loss_with_options_vjp_sum_reduction_zero_denom_w_with_nan_logits_returns_zero_grad()
     {
        let logits = Tensor::<f32>::new(vec![f32::NAN, 1.0f32], &[1usize, 2usize])
            .expect("test fixture: logits テンソル構築");
        let targets =
            Tensor::<i32>::new(vec![0i32], &[1usize]).expect("test fixture: targets テンソル構築");
        let class_weight = Tensor::<f32>::new(vec![0.0f32, 0.0f32], &[2usize])
            .expect("test fixture: class_weight テンソル構築（全クラス重み 0）");
        let options = crate::loss_ops::CrossEntropyOptions::default().class_weight(class_weight);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");

        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Sum,
            &options,
            &upstream,
        );

        let grad = dense_vec(&out);
        assert_eq!(grad.len(), 2);
        assert!(
            grad.iter().all(|&v| v == 0.0f32),
            "Sum reduction でも denom_w == 0 のとき勾配はゼロであるべき（NaN 混入は不可）: {grad:?}"
        );
    }

    // 回帰検証: `eval::cross_entropy_loss_with_options_forward` 側の同名テスト
    // （`..._sum_reduction_zero_target_weight_nonzero_other_class_weight_keeps_
    // smoothing_term`）と対になる勾配側の検証。
    // `class_weight = [0, 1]`・正解クラス 0（`w_t == 0`）・他クラス（クラス 1）は
    // 重み非ゼロのため `Σ_c w_c == 1 != 0`。`Sum` は `denom_w == 0` でも `s = g` を
    // 経由し、`term2`（smoothing 項）の非ゼロ寄与を正しく残すことを確認する。
    //
    // 手計算（`logits = [0, 0]` → `p = [0.5, 0.5]`・
    // `total_weight_all_classes = 1`・`eps = 0.2`・`g = 1.0`）:
    // `term1 = 0`（`w_t == 0`）。
    // `c = 0`: `term2 = (eps/C)*(p_0*Σw − w_0) = 0.1*(0.5*1 − 0) = 0.05`
    // `c = 1`: `term2 = (eps/C)*(p_1*Σw − w_1) = 0.1*(0.5*1 − 1) = -0.05`
    #[test]
    fn cross_entropy_loss_with_options_vjp_sum_reduction_zero_target_weight_nonzero_other_class_weight_keeps_smoothing_grad()
     {
        let logits = Tensor::<f32>::new(vec![0.0f32, 0.0f32], &[1usize, 2usize])
            .expect("test fixture: logits テンソル構築");
        let targets =
            Tensor::<i32>::new(vec![0i32], &[1usize]).expect("test fixture: targets テンソル構築");
        let class_weight = Tensor::<f32>::new(vec![0.0f32, 1.0f32], &[2usize])
            .expect("test fixture: class_weight テンソル構築（正解クラスのみ重み 0）");
        let options = crate::loss_ops::CrossEntropyOptions::default()
            .class_weight(class_weight)
            .label_smoothing(0.2);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");

        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Sum,
            &options,
            &upstream,
        );

        let grad = dense_vec(&out);
        assert_eq!(grad.len(), 2);
        assert!(
            (grad[0] - 0.05f32).abs() < 1e-5,
            "class 0 の smoothing 勾配が期待値と一致しない: {grad:?}"
        );
        assert!(
            (grad[1] - (-0.05f32)).abs() < 1e-5,
            "class 1 の smoothing 勾配が期待値と一致しない: {grad:?}"
        );
    }

    // 回帰検証: `class_weight = [0, 1]`・target 0（`W == 0`）・`Σ_c w_c == 1 != 0`
    // のケースで `logits` に `NaN` が混入する場合。`Mean` は `denom_w == 0` を検知
    // した時点で `s` を経由せず即座にゼロ勾配を返す（`s = 0.0` を経由すると `p_c` の
    // `NaN` との乗算で `0.0 * NaN = NaN` へ汚染されるため）ことを確認する。
    #[test]
    fn cross_entropy_loss_with_options_vjp_mean_reduction_zero_target_weight_nonzero_other_class_weight_with_nan_logits_returns_zero_grad_not_nan()
     {
        let logits = Tensor::<f32>::new(vec![f32::NAN, 1.0f32], &[1usize, 2usize])
            .expect("test fixture: logits テンソル構築");
        let targets =
            Tensor::<i32>::new(vec![0i32], &[1usize]).expect("test fixture: targets テンソル構築");
        let class_weight = Tensor::<f32>::new(vec![0.0f32, 1.0f32], &[2usize])
            .expect("test fixture: class_weight テンソル構築（正解クラスのみ重み 0）");
        let options = crate::loss_ops::CrossEntropyOptions::default()
            .class_weight(class_weight)
            .label_smoothing(0.2);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");

        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Mean,
            &options,
            &upstream,
        );

        let grad = dense_vec(&out);
        assert_eq!(grad.len(), 2);
        assert!(
            grad.iter().all(|&v| v == 0.0f32),
            "Mean は W == 0 のとき NaN logits 混入でも勾配は有限のゼロであるべき（NaN 混入は不可）: {grad:?}"
        );
    }

    // 上記と同条件を `Mean` reduction で確認する: `W == 0` のため
    // `Mean` は forward 側の Mean 専用契約（損失 0.0）と対で勾配も
    // 全て 0 を返す（`Sum` とは異なる扱いになる）。
    #[test]
    fn cross_entropy_loss_with_options_vjp_mean_reduction_zero_target_weight_nonzero_other_class_weight_returns_zero_grad()
     {
        let logits = Tensor::<f32>::new(vec![0.0f32, 0.0f32], &[1usize, 2usize])
            .expect("test fixture: logits テンソル構築");
        let targets =
            Tensor::<i32>::new(vec![0i32], &[1usize]).expect("test fixture: targets テンソル構築");
        let class_weight = Tensor::<f32>::new(vec![0.0f32, 1.0f32], &[2usize])
            .expect("test fixture: class_weight テンソル構築（正解クラスのみ重み 0）");
        let options = crate::loss_ops::CrossEntropyOptions::default()
            .class_weight(class_weight)
            .label_smoothing(0.2);
        let upstream =
            Tensor::<f32>::new(vec![1.0f32], &[]).expect("test fixture: スカラー upstream 勾配");

        let out = cross_entropy_loss_with_options_vjp(
            &logits,
            &targets,
            1,
            Reduction::Mean,
            &options,
            &upstream,
        );

        let grad = dense_vec(&out);
        assert_eq!(grad.len(), 2);
        assert!(
            grad.iter().all(|&v| v == 0.0f32),
            "Mean は W == 0 のとき勾配が全て 0 であるべき: {grad:?}"
        );
    }
}

/// `nll_loss_vjp`（ホスト参照実装）と融合カーネル経路（`vjp()` の
/// `Op::NllLoss` 分岐。イシュー #1738）の双方が使う `scale` 算出の
/// 共有ロジック: `dInput = −scale·1{c == t_s}`（`Mean` は `g/n`、`Sum`
/// は `g`。`mse_loss_scale` の `2` 倍係数〈二乗誤差由来〉は NLL には
/// 現れないため異なる式）。`BackendOps::nll_loss_backward` の呼び出し元
/// がこのスケールを事前計算して渡す契約（`backend_ops.rs` doc 参照）。
fn nll_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean => g_value / n as f32,
        Reduction::Sum => g_value,
    }
}

/// `NllLoss{input, targets, class_dim, reduction}` のホスト参照 VJP
/// （`ops.nll_loss_backward` が `Unsupported` のときのみ呼ばれる。
/// イシュー #1738）。`eval::nll_loss`（forward 要素式の正）の
/// `dInput[(o·C + c)·inner + i] = −scale·1{c == t_s}` を直接構成する
/// （`cross_entropy_loss_vjp` の softmax 減算方式とは異なり、NLL の
/// 入力は既に log 確率であるため softmax の再計算は不要）。`targets` は
/// 非追跡のため戻り値は `input` 側の勾配のみ（呼び出し元 `vjp()` の
/// `NllLoss` 分岐参照）。
fn nll_loss_vjp(
    input: &Tensor<f32>,
    targets: &Tensor<i32>,
    class_dim: usize,
    reduction: Reduction,
    upstream: &Tensor<f32>,
) -> Tensor<f32> {
    let shape = input.shape().to_vec();
    let outer: usize = shape[..class_dim].iter().product();
    let axis_len = shape[class_dim];
    let inner: usize = shape[class_dim + 1..].iter().product();
    let n = outer * inner;

    let mut grad = vec![0f32; input.numel()];
    let target_data = eval::dense_vec_i32(targets);

    let g_value = dense_vec(upstream).first().copied().unwrap_or(0.0);
    let scale = nll_loss_scale(g_value, n, reduction);

    for o in 0..outer {
        for i in 0..inner {
            let t = target_data[o * inner + i];
            // forward（`Var::nll_loss`）が事前検査済みの前提
            // （`0 <= t < axis_len`）。範囲外は契約違反であり
            // `debug_assert!` で検知しつつ寄与をスキップする安全側
            // フォールバック（`eval::nll_loss` と同型の契約違反対応）。
            if t >= 0 && (t as usize) < axis_len {
                let idx = (o * axis_len + t as usize) * inner + i;
                grad[idx] = -scale;
            } else {
                debug_assert!(false, "nll_loss_vjp: target 添字が範囲外（契約違反）");
            }
        }
    }
    build_tensor(grad, &shape)
}

/// `kl_div_loss_vjp`（ホスト参照実装）と融合カーネル経路（`vjp()` の
/// `Op::KlDivLoss` 分岐）の双方が使う `scale` 算出の
/// 共有ロジック: `dInput = scale·kl_div_elem_grad_input(..)`（`Mean` は
/// `g/n`、`Sum` は `g`。`bce_loss_scale` と
/// 同型・同式）。`BackendOps::kl_div_loss_backward` の呼び出し元が
/// このスケールを事前計算して渡す契約（`backend_ops.rs` doc 参照）。
fn kl_div_loss_scale(g_value: f32, n: usize, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::Mean => g_value / n as f32,
        Reduction::Sum => g_value,
    }
}

/// `KlDivLoss{input, target, kind, reduction}` のホスト参照 VJP
/// （`ops.kl_div_loss_backward` が `Unsupported` のときのみ呼ばれる。
/// イシュー #1738）。`eval::kl_div_elem_grad_input`／
/// `kl_div_elem_grad_target`（forward 要素式 `eval::kl_div_elem_loss`
/// と対をなす意味論の正）に `kl_div_loss_scale` を乗じて `dInput`／
/// `dTarget` を構成する。`n == 0` は `mse_loss_vjp` と同じくゼロ除算を
/// 避け zeros を返す。
fn kl_div_loss_vjp(
    input: &Tensor<f32>,
    target: &Tensor<f32>,
    kind: KlDivTarget,
    g: &Tensor<f32>,
    reduction: Reduction,
) -> (Tensor<f32>, Tensor<f32>) {
    let shape = input.shape().to_vec();
    let n = input.numel();
    if n == 0 {
        let zeros = build_tensor(vec![0f32; 0], &shape);
        return (zeros.clone(), zeros);
    }
    let g_value = dense_vec(g).first().copied().unwrap_or(0.0);
    let input_data = dense_vec(input);
    let target_data = dense_vec(target);
    let scale = kl_div_loss_scale(g_value, n, reduction);
    let dinput_data: Vec<f32> = input_data
        .iter()
        .zip(target_data.iter())
        .map(|(&x, &t)| scale * eval::kl_div_elem_grad_input(x, t, kind))
        .collect();
    let dtarget_data: Vec<f32> = input_data
        .iter()
        .zip(target_data.iter())
        .map(|(&x, &t)| scale * eval::kl_div_elem_grad_target(x, t, kind))
        .collect();
    let dinput = build_tensor(dinput_data, &shape);
    let dtarget = build_tensor(dtarget_data, &shape);
    (dinput, dtarget)
}

#[cfg(test)]
mod tests {
    //! 各演算の解析勾配が数値微分と一致することの直接検証。
    //!
    //! 固定の重みテンソル `s`（forward 出力と同じ shape）によるスカラー射影
    //! `L(x) = Σ (op(x) ⊙ s)` を定義し、解析側（`vjp` 経由）と数値側（中央差分。
    //! f64 で集計）を突合する。`Tape`/`Var` を経由せず `eval.rs` の値計算を直接叩く。
    //!
    //! **判定基準**: 要素ごとに「相対誤差 `|ad − num| / max(|ad|, |num|, τ)` が 1e-2
    //! 以下」または「絶対誤差が 1e-3 以下」（`h = 1e-3`・`τ = 1e-4`）。f32 の中央差分の
    //! 丸め誤差床 `≈ ε_f32 · |L| / h ≈ 1e-4` を踏まえた grad-check 専用閾値で、
    //! バックエンド間数値一致判定（相対 1e-3 / 絶対 1e-5）とは別系統。
    //!
    //! **承認記録**: テスト許容誤差の変更はユーザー承認必須
    //! （`.claude/rules/delegation-impl.md`）。本閾値（`REL_TOL`/`ABS_TOL`）は承認済み
    //! <https://github.com/Fandhe-AI/fandhe-ai/issues/223#issuecomment-5230026874>。
    //! 実測で最も僅差のケースでも絶対誤差側に約 3.4 倍の余裕（`diff ≈ 2.9e-4` に対し
    //! `ABS_TOL = 1e-3`）がある。値（`REL_TOL`/`ABS_TOL`/`TAU`/`H`）を変更する場合は
    //! 改めてユーザー承認が必須。
    //!
    //! **キンク・タイ回避**: ReLU は `|x| >= 10h` の固定入力のみ、Max は同値タイのない
    //! 固定入力のみを使う（固定値のため再生成ガードは不要）。

    use super::*;

    const H: f64 = 1e-3;
    const TAU: f32 = 1e-4;
    const REL_TOL: f32 = 1e-2;
    const ABS_TOL: f32 = 1e-3;

    fn t(data: &[f32], shape: &[usize]) -> Tensor<f32> {
        Tensor::new(data.to_vec(), shape)
            .expect("test fixture: shape とデータ長は事前に一致させている")
    }

    /// 形状（各軸の長さ）から要素数を計算する。テスト内のリテラル
    /// `1 * 2 * 5 * 5` 等の直書き乗算は clippy::identity_op（1 との
    /// 乗算除去提案）に抵触するため、shape 配列を単一の入力として
    /// 明示するこのヘルパーへ委譲する（`tests/conv2d.rs` の
    /// 同名ヘルパーと同一方針）。
    fn numel(shape: &[usize]) -> usize {
        shape.iter().product()
    }

    fn assert_grad_close(label: &str, analytic: &Tensor<f32>, numeric: &Tensor<f32>) {
        let a = dense_vec(analytic);
        let n = dense_vec(numeric);
        assert_eq!(
            a.len(),
            n.len(),
            "{label}: analytic/numeric の要素数が一致しない"
        );
        for (i, (&av, &nv)) in a.iter().zip(n.iter()).enumerate() {
            let diff = (av - nv).abs();
            let rel = diff / av.abs().max(nv.abs()).max(TAU);
            assert!(
                rel <= REL_TOL || diff <= ABS_TOL,
                "{label}[{i}]: analytic={av} numeric={nv} diff={diff} rel={rel}"
            );
        }
    }

    /// `L(x) = Σ (forward(x) ⊙ s)` の f64 集計によるスカラー射影値。
    fn scalar_dot(a: &Tensor<f32>, s: &Tensor<f32>) -> f64 {
        dense_vec(a)
            .iter()
            .zip(dense_vec(s).iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum()
    }

    /// 単一入力 `x` に対する `L` の中央差分勾配（要素ごと・f64 集計）。
    fn numeric_grad_unary(
        x: &Tensor<f32>,
        s: &Tensor<f32>,
        forward: impl Fn(&Tensor<f32>) -> Tensor<f32>,
    ) -> Tensor<f32> {
        let shape = x.shape().to_vec();
        let mut data = dense_vec(x);
        let mut grad = vec![0f32; data.len()];
        for i in 0..data.len() {
            let orig = data[i] as f64;
            data[i] = (orig + H) as f32;
            let lp = scalar_dot(&forward(&build_tensor(data.clone(), &shape)), s);
            data[i] = (orig - H) as f32;
            let lm = scalar_dot(&forward(&build_tensor(data.clone(), &shape)), s);
            data[i] = orig as f32;
            grad[i] = ((lp - lm) / (2.0 * H)) as f32;
        }
        build_tensor(grad, &shape)
    }

    // --- ScalarUnary／ScalarBinary（イシュー #1634） ---
    //
    // `scalar_unary_with_fallback`／`scalar_binary_with_fallback`
    // （`ops.scalar_unary`／`scalar_binary` が常に `Unsupported` を返す
    // `test_ops()`〈`TestOps`。イシュー #1634 では `scalar_unary`／
    // `scalar_binary` を実装しないため既定 `Unsupported` のまま〉経由で
    // `eval::scalar::unary`／`binary` へのフォールバックを実地に叩く）と
    // `vjp()` ディスパッチの解析勾配を中央差分と突合する。

    /// 微分可能点（kink を避けた固定値）でのみ検証する unary variant
    /// （代表値・入力）。`LeakyRelu`／`Elu`／`Softplus` は `x == 0`
    /// 近傍の折れ点を避けるため `x` を離す。`Sqrt`/`Log*` は定義域が
    /// 正のため正の値のみ使う。
    fn unary_numeric_grad_cases() -> Vec<(ScalarUnaryOp, Vec<f32>)> {
        let general = vec![-1.7_f32, -0.6, 0.9, 2.3];
        let positive = vec![0.4_f32, 1.1, 2.7, 5.0];
        vec![
            (ScalarUnaryOp::Neg, general.clone()),
            (ScalarUnaryOp::Abs, vec![-1.7, -0.6, 0.9, 2.3]), // 0 を避ける（kink）
            (ScalarUnaryOp::Sqrt, positive.clone()),
            (ScalarUnaryOp::Log, positive.clone()),
            (ScalarUnaryOp::Log2, positive.clone()),
            (ScalarUnaryOp::Log10, positive.clone()),
            (ScalarUnaryOp::Sin, general.clone()),
            (ScalarUnaryOp::Cos, general.clone()),
            (ScalarUnaryOp::Tan, vec![-0.7, -0.2, 0.3, 0.8]),
            (ScalarUnaryOp::Relu, vec![-1.7, -0.6, 0.9, 2.3]),
            (ScalarUnaryOp::Exp, general.clone()),
            (ScalarUnaryOp::Tanh, general.clone()),
            (ScalarUnaryOp::Sigmoid, general.clone()),
            (ScalarUnaryOp::Gelu, general.clone()),
            (ScalarUnaryOp::GeluTanh, general.clone()),
            (ScalarUnaryOp::Silu, general.clone()),
            (ScalarUnaryOp::Hardswish, vec![-4.0, -1.0, 1.0, 4.0]),
            (
                ScalarUnaryOp::LeakyRelu {
                    negative_slope: 0.1,
                },
                vec![-1.7, -0.6, 0.9, 2.3],
            ),
            (
                ScalarUnaryOp::Elu { alpha: 1.3 },
                vec![-1.7, -0.6, 0.9, 2.3],
            ),
            (
                ScalarUnaryOp::Softplus {
                    beta: 1.0,
                    threshold: 20.0,
                },
                general.clone(),
            ),
            (
                ScalarUnaryOp::Clamp {
                    min: -1.0,
                    max: 1.0,
                },
                vec![-2.0, -0.3, 0.3, 2.0], // 境界 ±1.0 は避ける
            ),
            (ScalarUnaryOp::PowScalar { exponent: 2.5 }, positive.clone()),
            // イシュー #2145: `Floor`／`Ceil`／`Round`／`Sign`
            // （区分定数）は中央差分の対象にできない（不連続点を
            // 必ずまたぐため）。`scalar_unary_piecewise_constant_grad_
            // is_always_zero` で解析値を直接検証する。
            (ScalarUnaryOp::Reciprocal, general.clone()), // general は 0 を含まない
            (ScalarUnaryOp::Rsqrt, positive),
            (ScalarUnaryOp::Erf, general.clone()),
            // イシュー #2634: 定義域の内側（境界 |x| = 1 は避ける）
            (ScalarUnaryOp::Atan, general.clone()),
            (ScalarUnaryOp::Asin, vec![-0.7, -0.2, 0.3, 0.8]),
            (ScalarUnaryOp::Acos, vec![-0.7, -0.2, 0.3, 0.8]),
            (ScalarUnaryOp::Sinh, general.clone()),
            (ScalarUnaryOp::Cosh, general.clone()),
            (ScalarUnaryOp::Asinh, general.clone()),
            (ScalarUnaryOp::Acosh, vec![1.3, 2.0, 3.5, 5.0]),
            (ScalarUnaryOp::Atanh, vec![-0.7, -0.2, 0.3, 0.8]),
            // イシュー #2649: kink（`0`・`±3`）を避ける。
            (ScalarUnaryOp::Selu, vec![-1.7, -0.6, 0.9, 2.3]),
            (
                ScalarUnaryOp::Celu { alpha: 1.3 },
                vec![-1.7, -0.6, 0.9, 2.3],
            ),
            (ScalarUnaryOp::Softsign, general.clone()),
            (ScalarUnaryOp::Hardsigmoid, vec![-4.0, -1.0, 1.0, 4.0]),
            (ScalarUnaryOp::LogSigmoid, general.clone()),
            // イシュー #2635: 有限入力のみ（導関数 1）。非有限入力は専用テスト。
            (
                ScalarUnaryOp::NanToNum {
                    nan: 0.0,
                    posinf: 1.0,
                    neginf: -1.0,
                },
                general,
            ),
        ]
    }

    #[test]
    fn scalar_unary_analytic_grad_matches_numeric_for_all_variants() {
        let ops = test_ops();
        for (op, xs) in unary_numeric_grad_cases() {
            let x = t(&xs, &[xs.len()]);
            let s = t(&vec![1.0; xs.len()], &[xs.len()]);

            let y = scalar_unary_with_fallback(&ops, op, &x).unwrap();
            let factor = eval::scalar::unary_grad_factors(&x, &y, op);
            let analytic = eval::mul(&factor, &s);

            let numeric = numeric_grad_unary(&x, &s, |xt| {
                scalar_unary_with_fallback(&ops, op, xt).unwrap()
            });

            assert_grad_close(&format!("scalar_unary({op:?})"), &analytic, &numeric);
        }
    }

    /// kink（劣勾配）点は中央差分がまたいで不定になるため、解析値を
    /// 直接検証する（§3.4 数値規約）。
    #[test]
    fn scalar_unary_subgradient_at_kink_points() {
        assert_eq!(
            eval::scalar::unary_grad_factor(ScalarUnaryOp::Relu, 0.0, 0.0),
            0.0
        );
        assert_eq!(
            eval::scalar::unary_grad_factor(ScalarUnaryOp::Abs, 0.0, 0.0),
            0.0
        );
        let clamp = ScalarUnaryOp::Clamp {
            min: -1.0,
            max: 1.0,
        };
        // 境界上は 1（通過）。
        assert_eq!(eval::scalar::unary_grad_factor(clamp, -1.0, -1.0), 1.0);
        assert_eq!(eval::scalar::unary_grad_factor(clamp, 1.0, 1.0), 1.0);
        // 範囲外は 0。
        assert_eq!(eval::scalar::unary_grad_factor(clamp, -2.0, -1.0), 0.0);
    }

    /// イシュー #2145: `Floor`／`Ceil`／`Round`／`Sign`（区分定数）の
    /// `unary_grad_factor` が常に `0.0` を返すことを確認する
    /// （`is_piecewise_constant()` の判定対象と一致）。
    #[test]
    fn scalar_unary_piecewise_constant_grad_is_always_zero() {
        for op in [
            ScalarUnaryOp::Floor,
            ScalarUnaryOp::Ceil,
            ScalarUnaryOp::Round,
            ScalarUnaryOp::Sign,
        ] {
            for &x in &[-2.7_f32, -0.5, 0.0, 0.5, 2.7] {
                let y = op.apply(x);
                assert_eq!(
                    eval::scalar::unary_grad_factor(op, x, y),
                    0.0,
                    "{op:?}(x={x}) の勾配係数は常に 0 のはず"
                );
            }
        }
    }

    /// `Op::ScalarUnary` の区分定数分岐は
    /// `vjp_elementwise_mul` を経由せずゼロテンソルを直接返すため、
    /// upstream が `inf` を含んでいても `NaN` に汚染されず有限の `0`
    /// になることを確認する（比較演算と同じ類型の回帰
    /// テスト）。`y * inf` を経由して `Op::Mul` の VJP が `inf` を
    /// `Op::ScalarUnary` の upstream として渡す形を作る。
    #[test]
    fn scalar_unary_piecewise_constant_backward_does_not_nan_with_inf_upstream() {
        for op in [
            ScalarUnaryOp::Floor,
            ScalarUnaryOp::Ceil,
            ScalarUnaryOp::Round,
            ScalarUnaryOp::Sign,
        ] {
            let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
            let x = tape.var(&t(&[1.3, -2.7, 0.0, 4.9], &[4]));
            let y = x.scalar_unary(op).unwrap();
            let inf = tape.var(&t(&[f32::INFINITY; 4], &[4]));
            let loss = y.mul(&inf).unwrap().sum(None).unwrap();
            let grads = tape.backward(&loss).unwrap();
            let dx = grads.get(&x).unwrap().unwrap();
            for i in 0..4 {
                let g = dx.get(&[i]).unwrap();
                assert!(
                    g.is_finite() && g == 0.0,
                    "{op:?}: upstream が inf でも勾配は有限の 0 であるべき（実際: {g}）"
                );
            }
        }
    }

    /// イシュー #2649: Hardsigmoid の領域外・境界（`x <= -3`・`x >= 3`・
    /// `NaN`）では上流 `inf`／`NaN` でも勾配が厳密に `0`（`0 * inf = NaN`
    /// 汚染なし）、領域内は `upstream / 6`。`y * inf` で上流 `inf` を作る。
    #[test]
    fn new_2649_hardsigmoid_backward_selects_instead_of_multiplying() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-5.0, -3.0, 0.0, 2.0, 3.0, 5.0, f32::NAN], &[7]));
        let y = x.scalar_unary(ScalarUnaryOp::Hardsigmoid).unwrap();
        let inf = tape.var(&t(&[f32::INFINITY; 7], &[7]));
        let loss = y.mul(&inf).unwrap().sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        for i in [0usize, 1, 4, 5, 6] {
            assert_eq!(dx.get(&[i]).unwrap(), 0.0, "領域外 i={i}");
        }
        for i in [2usize, 3] {
            assert_eq!(dx.get(&[i]).unwrap(), f32::INFINITY, "領域内 i={i}");
        }
    }

    /// イシュー #2635: `isnan`／`isinf`／`isfinite` 相当の kind を
    /// `Var::scalar_unary` で直接積んだ場合も勾配は上流 `inf` で NaN に
    /// ならず有限の 0 になる。`NanToNum` は入力が NaN／`±inf` の位置で
    /// 上流 `inf` でも勾配が有限の 0、有限入力位置は上流をそのまま通す。
    #[test]
    fn nonfinite_kinds_backward_does_not_nan_with_inf_upstream() {
        for op in [
            ScalarUnaryOp::IsNan,
            ScalarUnaryOp::IsInf,
            ScalarUnaryOp::IsFinite,
            ScalarUnaryOp::NanToNum {
                nan: 0.0,
                posinf: 1.0,
                neginf: -1.0,
            },
        ] {
            let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
            let x = tape.var(&t(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0], &[4]));
            let y = x.scalar_unary(op).unwrap();
            let inf = tape.var(&t(&[f32::INFINITY; 4], &[4]));
            let loss = y.mul(&inf).unwrap().sum(None).unwrap();
            let grads = tape.backward(&loss).unwrap();
            let dx = grads.get(&x).unwrap().unwrap();
            for i in 0..3 {
                assert_eq!(dx.get(&[i]).unwrap(), 0.0, "{op:?}[{i}]");
            }
            let last = dx.get(&[3]).unwrap();
            if matches!(op, ScalarUnaryOp::NanToNum { .. }) {
                assert_eq!(last, f32::INFINITY, "{op:?}: 有限入力位置は上流を通す");
            } else {
                assert_eq!(last, 0.0, "{op:?}");
            }
        }
    }

    fn binary_numeric_grad_cases() -> Vec<(ScalarBinaryOp, Vec<f32>, Vec<f32>)> {
        let a = vec![1.3_f32, -0.7, 2.1, 0.4];
        let b = vec![0.6_f32, 1.8, -1.1, 2.4]; // Div/Pow の分母・底が 0 に近すぎない
        vec![
            (ScalarBinaryOp::Add, a.clone(), b.clone()),
            (ScalarBinaryOp::Sub, a.clone(), b.clone()),
            (ScalarBinaryOp::Mul, a.clone(), b.clone()),
            (ScalarBinaryOp::Div, a.clone(), b.clone()),
            (
                ScalarBinaryOp::Pow,
                vec![1.3, 0.7, 2.1, 0.4], // Pow は a > 0 前提（ln(a) を使うため）
                b.clone(),
            ),
            (
                ScalarBinaryOp::Maximum,
                a.clone(),
                vec![0.1, -1.5, 3.0, -0.2],
            ),
            (ScalarBinaryOp::Minimum, a, vec![0.1, -1.5, 3.0, -0.2]),
            // イシュー #2634: 原点から離した 4 象限
            (
                ScalarBinaryOp::Atan2,
                vec![1.3, 0.7, -1.1, -0.9],
                vec![0.6, -1.8, -1.2, 2.4],
            ),
        ]
    }

    #[test]
    fn scalar_binary_analytic_grad_matches_numeric_for_all_variants() {
        let ops = test_ops();
        for (op, a_data, b_data) in binary_numeric_grad_cases() {
            let len = a_data.len();
            let a = t(&a_data, &[len]);
            let b = t(&b_data, &[len]);
            let s = t(&vec![1.0; len], &[len]);

            let y = scalar_binary_with_fallback(&ops, op, &a, &b, &[len]).unwrap();
            let (factor_a, factor_b) = eval::scalar::binary_grad_factors(&a, &b, &y, op);
            let analytic_da = eval::mul(&factor_a, &s);
            let analytic_db = eval::mul(&factor_b, &s);

            let numeric_da = numeric_grad_unary(&a, &s, |xt| {
                scalar_binary_with_fallback(&ops, op, xt, &b, &[len]).unwrap()
            });
            let numeric_db = numeric_grad_unary(&b, &s, |xt| {
                scalar_binary_with_fallback(&ops, op, &a, xt, &[len]).unwrap()
            });

            assert_grad_close(
                &format!("scalar_binary({op:?}) da"),
                &analytic_da,
                &numeric_da,
            );
            assert_grad_close(
                &format!("scalar_binary({op:?}) db"),
                &analytic_db,
                &numeric_db,
            );
        }
    }

    #[test]
    fn scalar_binary_maximum_minimum_tie_and_comparison_zero_grad() {
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Maximum, 1.0, 1.0, 1.0);
        assert_eq!((da, db), (0.5, 0.5));
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Gt, 1.0, 2.0, 0.0);
        assert_eq!((da, db), (0.0, 0.0));
    }

    #[test]
    fn scalar_binary_pow_db_masked_at_zero_base() {
        let (_, db) = eval::scalar::binary_partials(ScalarBinaryOp::Pow, 0.0, 2.0, 0.0);
        assert_eq!(
            db, 0.0,
            "a==0 では ln(a) 発散を避けるため db=0 にマスクする"
        );
    }

    // --- scalar op の da/db マスク・NaN 規約の回帰テスト ---
    // （`docs/scalar-op-dispatch-design.md` 参照。既存 db マスク〈a==0〉と対になる da
    // マスク〈b==0〉・unary PowScalar の exponent==0 マスク・Div の overflow/underflow
    // 耐性・Maximum/Minimum の NaN 規約）。

    #[test]
    fn scalar_binary_pow_da_masked_at_zero_exponent_even_when_base_is_also_zero() {
        // a=0, b=0 はガードなしだと `da = b * a.powf(b-1)` =
        // `0.0 * 0.0.powf(-1.0)` = `0.0 * inf` = `NaN` になっていた
        // （forward `y = 0.0.powf(0.0) = 1.0` は IEEE 754 の 0^0 規約
        // どおり有限値のため、勾配だけが不正に NaN 化する非対称な bug）。
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Pow, 0.0, 0.0, 1.0);
        assert_eq!(
            (da, db),
            (0.0, 0.0),
            "a==0 かつ b==0 では da/db とも 0 にマスクする（b==0 は定数関数のため da=0、\
             a==0 は ln(0) 発散回避のため db=0）"
        );
        // a!=0, b=0 でも da は定数関数（a^0=1）の勾配として 0。
        let (da2, _) = eval::scalar::binary_partials(ScalarBinaryOp::Pow, 3.0, 0.0, 1.0);
        assert_eq!(da2, 0.0, "b==0 では a の値によらず da=0（定数関数）");
    }

    #[test]
    fn scalar_unary_pow_scalar_grad_masked_at_zero_exponent_even_when_x_is_also_zero() {
        // x=0, exponent=0 はガードなしだと `exponent * x.powf(exponent-1)`
        // = `0.0 * 0.0.powf(-1.0)` = `NaN` になっていた（binary Pow の
        // da と同型の bug）。
        let grad =
            eval::scalar::unary_grad_factor(ScalarUnaryOp::PowScalar { exponent: 0.0 }, 0.0, 1.0);
        assert_eq!(
            grad, 0.0,
            "exponent==0 では x の値によらず勾配 0（定数関数）"
        );
    }

    #[test]
    fn scalar_binary_div_db_avoids_underflow_and_overflow_of_b_squared() {
        // a=b=1e-30: 素朴な `-a/(b*b)` は `b*b` が 0 へ underflow して
        // `-inf` になっていたが、数学的な値は `-1/b = -1e30`（有限）。
        let (_, db_small) = eval::scalar::binary_partials(ScalarBinaryOp::Div, 1e-30, 1e-30, 1.0);
        assert!(
            db_small.is_finite(),
            "a=b=1e-30 の db は有限値であるべき: {db_small}"
        );
        let rel = (db_small - (-1e30)).abs() / 1e30;
        assert!(rel < 1e-3, "db_small={db_small} が -1e30 から乖離しすぎ");

        // a=b=1e20: 素朴な `-a/(b*b)` は `b*b` が inf へ overflow して
        // `-0.0`（実質ゼロ）になっていたが、数学的な値は
        // `-1/b = -1e-20`（有限の非ゼロ値）。
        let (_, db_large) = eval::scalar::binary_partials(ScalarBinaryOp::Div, 1e20, 1e20, 1.0);
        assert!(
            db_large.is_finite() && db_large != 0.0,
            "a=b=1e20 の db は有限の非ゼロ値であるべき: {db_large}"
        );
        let rel_large = (db_large - (-1e-20)).abs() / 1e-20;
        assert!(
            rel_large < 1e-3,
            "db_large={db_large} が -1e-20 から乖離しすぎ"
        );
    }

    #[test]
    fn scalar_binary_maximum_minimum_nan_input_yields_zero_grad_for_both_sides() {
        // NaN 入力では IEEE 754 比較（`>`／`<`）がすべて false になりタイ分割
        // （0.5/0.5）へ落ちる。forward が NaN を明示伝播する契約
        // （`nan_propagating_max`/`_min`）と `Clamp` の NaN 規約に揃え、両入力の
        // 勾配をゼロにする。
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Maximum, f32::NAN, 1.0, 0.0);
        assert_eq!((da, db), (0.0, 0.0), "Maximum(NaN, 1.0) は勾配ゼロ");
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Maximum, 1.0, f32::NAN, 0.0);
        assert_eq!((da, db), (0.0, 0.0), "Maximum(1.0, NaN) は勾配ゼロ");
        let (da, db) =
            eval::scalar::binary_partials(ScalarBinaryOp::Maximum, f32::NAN, f32::NAN, 0.0);
        assert_eq!((da, db), (0.0, 0.0), "Maximum(NaN, NaN) は勾配ゼロ");

        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Minimum, f32::NAN, 1.0, 0.0);
        assert_eq!((da, db), (0.0, 0.0), "Minimum(NaN, 1.0) は勾配ゼロ");
        let (da, db) = eval::scalar::binary_partials(ScalarBinaryOp::Minimum, 1.0, f32::NAN, 0.0);
        assert_eq!((da, db), (0.0, 0.0), "Minimum(1.0, NaN) は勾配ゼロ");
    }

    #[test]
    fn scalar_unary_elu_grad_is_computed_from_input_not_rounded_forward_output() {
        // forward 出力 `y = alpha * expm1(x)` から `y + alpha` で復元すると、`alpha` が
        // 大きく `x` が負のとき `y` が `-alpha` へ丸まり係数が `0.0` になって勾配が
        // 消失する。入力 `x` から計算した係数を使うことを確認する。
        let alpha = 1e8_f32;
        let x = -20.0_f32;
        let y = ScalarUnaryOp::Elu { alpha }.apply(x);
        assert_eq!(y, -alpha, "前提: forward 出力は -alpha へ丸まる");
        let g = eval::scalar::unary_grad_factor(ScalarUnaryOp::Elu { alpha }, x, y);
        let expected = alpha * x.exp(); // 約 0.20611536
        assert!(
            (g - expected).abs() <= expected * 1e-5,
            "ELU 勾配は入力から計算した alpha*exp(x)={expected} に一致すべき: {g}"
        );
        assert!(g > 0.0, "勾配が消失してはならない");
    }

    // --- Var::scalar_unary／scalar_binary の Tape 経由エンドツーエンド ---

    #[test]
    fn var_scalar_unary_backward_matches_manual_relu_subgradient() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.5, -2.0, 0.0, 3.0], &[4]));
        let y = x.scalar_unary(ScalarUnaryOp::Relu).unwrap();
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        let expected = [1.0, 0.0, 0.0, 1.0];
        for (i, &e) in expected.iter().enumerate() {
            assert_eq!(dx.get(&[i]).unwrap(), e, "d(relu)/dx[{i}]");
        }
    }

    #[test]
    fn var_scalar_binary_backward_matches_manual_add_grad() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[1.0, 2.0, 3.0], &[3]));
        let b = tape.var(&t(&[10.0, 20.0, 30.0], &[3]));
        let y = a.scalar_binary(&b, ScalarBinaryOp::Add).unwrap();
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let da = grads.get(&a).unwrap().unwrap();
        let db = grads.get(&b).unwrap().unwrap();
        for i in 0..3 {
            assert_eq!(da.get(&[i]).unwrap(), 1.0);
            assert_eq!(db.get(&[i]).unwrap(), 1.0);
        }
    }

    // --- Var::log／log2／log10／sin／cos／tan／abs／neg（イシュー #1711）
    // Tape 経由エンドツーエンド ---

    #[test]
    fn var_log_family_forward_and_backward_matches_manual_grad() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let xs = [1.0_f32, 2.0, 4.0, 10.0];
        let x = tape.var(&t(&xs, &[4]));
        let y_ln = x.log().unwrap();
        let y_log2 = x.log2().unwrap();
        let y_log10 = x.log10().unwrap();
        for (i, &xv) in xs.iter().enumerate() {
            assert!((y_ln.value().get(&[i]).unwrap() - xv.ln()).abs() < 1e-5);
            assert!((y_log2.value().get(&[i]).unwrap() - xv.log2()).abs() < 1e-5);
            assert!((y_log10.value().get(&[i]).unwrap() - xv.log10()).abs() < 1e-5);
        }

        let loss = y_ln.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        for (i, &xv) in xs.iter().enumerate() {
            assert!(
                (dx.get(&[i]).unwrap() - 1.0 / xv).abs() < 1e-5,
                "d(ln)/dx[{i}] は 1/x に一致すべき"
            );
        }
    }

    #[test]
    fn var_log_nonpositive_input_yields_inf_or_nan_without_panic() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[0.0, -1.0], &[2]));
        let y = x.log().unwrap();
        assert_eq!(y.value().get(&[0]).unwrap(), f32::NEG_INFINITY);
        assert!(y.value().get(&[1]).unwrap().is_nan());
    }

    #[test]
    fn var_sin_cos_tan_backward_matches_manual_grad() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let xs = [-0.7_f32, 0.3, 0.8];
        let x_sin = tape.var(&t(&xs, &[3]));
        let y_sin = x_sin.sin().unwrap();
        let loss_sin = y_sin.sum(None).unwrap();
        let grads_sin = tape.backward(&loss_sin).unwrap();
        let dx_sin = grads_sin.get(&x_sin).unwrap().unwrap();

        let x_cos = tape.var(&t(&xs, &[3]));
        let y_cos = x_cos.cos().unwrap();
        let loss_cos = y_cos.sum(None).unwrap();
        let grads_cos = tape.backward(&loss_cos).unwrap();
        let dx_cos = grads_cos.get(&x_cos).unwrap().unwrap();

        let x_tan = tape.var(&t(&xs, &[3]));
        let y_tan = x_tan.tan().unwrap();
        let loss_tan = y_tan.sum(None).unwrap();
        let grads_tan = tape.backward(&loss_tan).unwrap();
        let dx_tan = grads_tan.get(&x_tan).unwrap().unwrap();

        for (i, &xv) in xs.iter().enumerate() {
            assert!((y_sin.value().get(&[i]).unwrap() - xv.sin()).abs() < 1e-5);
            assert!(
                (dx_sin.get(&[i]).unwrap() - xv.cos()).abs() < 1e-5,
                "d(sin)/dx"
            );
            assert!((y_cos.value().get(&[i]).unwrap() - xv.cos()).abs() < 1e-5);
            assert!(
                (dx_cos.get(&[i]).unwrap() - (-xv.sin())).abs() < 1e-5,
                "d(cos)/dx"
            );
            assert!((y_tan.value().get(&[i]).unwrap() - xv.tan()).abs() < 1e-4);
            let expected_dtan = 1.0 / (xv.cos() * xv.cos());
            assert!(
                (dx_tan.get(&[i]).unwrap() - expected_dtan).abs() < 1e-3,
                "d(tan)/dx"
            );
        }
    }

    /// `abs`（劣勾配）の forward・backward を検証する。`neg` とは分離
    /// 可能な独立テスト単位とする（`docs/compat-api-scope.md` §1.2 の
    /// 範囲判断参照）。
    #[test]
    fn var_abs_backward_subgradient_sign() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-2.0, 0.0, 3.0], &[3]));
        let y = x.abs().unwrap();
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_eq!(y.value().get(&[0]).unwrap(), 2.0);
        assert_eq!(y.value().get(&[1]).unwrap(), 0.0);
        assert_eq!(y.value().get(&[2]).unwrap(), 3.0);
        assert_eq!(dx.get(&[0]).unwrap(), -1.0);
        assert_eq!(dx.get(&[1]).unwrap(), 0.0, "劣勾配は x==0 で 0");
        assert_eq!(dx.get(&[2]).unwrap(), 1.0);
    }

    /// `neg` の forward（`-0.0` の符号ビット反転を含む）・backward を
    /// 検証する（`abs` とは分離可能な独立テスト単位）。
    #[test]
    fn var_neg_forward_and_backward() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.5, -0.0, -2.0], &[3]));
        let y = x.neg().unwrap();
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_eq!(y.value().get(&[0]).unwrap(), -1.5);
        let neg_zero = y.value().get(&[1]).unwrap();
        assert_eq!(neg_zero, 0.0);
        assert!(
            neg_zero.is_sign_positive(),
            "neg(-0.0) は符号ビット反転で +0.0 になるべき"
        );
        assert_eq!(y.value().get(&[2]).unwrap(), 2.0);
        for i in 0..3 {
            assert_eq!(dx.get(&[i]).unwrap(), -1.0, "d(neg)/dx は定数 -1");
        }
    }

    // --- Var::sub／div／pow／sqrt（イシュー #1710）: Tape 経由
    //     エンドツーエンド ---
    //
    // forward の解析式・VJP 係数自体は `scalar_unary_analytic_grad_
    // matches_numeric_for_all_variants`／`scalar_binary_analytic_grad_
    // matches_numeric_for_all_variants`（`Sqrt`／`Sub`／`Div`／`Pow` を
    // 含む）が既に中央差分と突合済みのため、ここでは `Var` 公開
    // メソッドが `Op::ScalarUnary`／`ScalarBinary` を正しく記録し
    // `Tape::backward` が期待どおりの勾配（broadcast 縮約を含む）を
    // 返すことを手計算値で検証する。

    #[test]
    fn var_sub_backward_matches_manual_grad_with_broadcast() {
        // [2,3] - [3]（bias broadcast）。d(a-b)/da = 1・d(a-b)/db = -1
        // で、db は broadcast された行方向に `reduce_bias_grad`
        // （f64 相当アキュムレータ）で縮約される（`Op::Add` と同型）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        let b = tape.var(&t(&[10.0, 20.0, 30.0], &[3]));
        let y = a.sub(&b).unwrap();
        assert_eq!(
            dense_vec(&y.to_tensor()),
            vec![-9.0, -18.0, -27.0, -6.0, -15.0, -24.0]
        );
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let da = grads.get(&a).unwrap().unwrap();
        let db = grads.get(&b).unwrap().unwrap();
        for i in 0..6 {
            assert_eq!(dense_vec(da)[i], 1.0, "d(a-b)/da[{i}]");
        }
        for i in 0..3 {
            // 2 行分（各 1.0）を合算するため db = -2.0。
            assert_eq!(dense_vec(db)[i], -2.0, "d(a-b)/db[{i}]");
        }
    }

    #[test]
    fn var_div_backward_matches_manual_grad() {
        // d(a/b)/da = 1/b・d(a/b)/db = -a/b^2。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[6.0, 9.0], &[2]));
        let b = tape.var(&t(&[2.0, 3.0], &[2]));
        let y = a.div(&b).unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![3.0, 3.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let da = grads.get(&a).unwrap().unwrap();
        let db = grads.get(&b).unwrap().unwrap();
        assert_grad_close("div da", da, &t(&[0.5, 1.0 / 3.0], &[2]));
        assert_grad_close("div db", db, &t(&[-1.5, -1.0], &[2]));
    }

    #[test]
    fn var_pow_backward_matches_manual_grad() {
        // y = a^b（a > 0）。da = b*a^(b-1)・db = y*ln(a)。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[2.0, 3.0], &[2]));
        let b = tape.var(&t(&[3.0, 2.0], &[2]));
        let y = a.pow(&b).unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![8.0, 9.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let da = grads.get(&a).unwrap().unwrap();
        let db = grads.get(&b).unwrap().unwrap();
        assert_grad_close("pow da", da, &t(&[12.0, 6.0], &[2]));
        assert_grad_close(
            "pow db",
            db,
            &t(&[8.0 * 2.0_f32.ln(), 9.0 * 3.0_f32.ln()], &[2]),
        );
    }

    #[test]
    fn var_sqrt_forward_and_backward_matches_manual_grad() {
        // y = sqrt(x)。dy/dx = 0.5/y。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[4.0, 9.0], &[2]));
        let y = x.sqrt().unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![2.0, 3.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_grad_close("sqrt dx", dx, &t(&[0.25, 1.0 / 6.0], &[2]));
    }

    #[test]
    fn var_sqrt_negative_input_yields_nan_without_panic() {
        // 定義域外（`x < 0`）は IEEE `NaN`（PyTorch `torch.sqrt` と同じ
        // 規約。設計 §7）で panic しない。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-1.0], &[1]));
        let y = x.sqrt().unwrap();
        assert!(dense_vec(&y.to_tensor())[0].is_nan());
    }

    #[test]
    fn var_gelu_forward_and_backward_matches_manual_grad() {
        // GELU（誤差関数版）: y = 0.5*x*(1+erf(x/sqrt(2)))。
        // x=0 で y=0・dy/dx=0.5（Φ(0)=0.5・φ(0)=1/sqrt(2π)≈0.3989 より
        // dy/dx = Φ(0) + 0*φ(0) = 0.5）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[0.0, 1.0], &[2]));
        let y = x.gelu().unwrap();
        let out = dense_vec(&y.to_tensor());
        assert!((out[0] - 0.0).abs() < 1e-6, "gelu(0) = {}", out[0]);
        assert!((out[1] - 0.841_344_7).abs() < 1e-5, "gelu(1) = {}", out[1]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_grad_close(
            "gelu dx",
            dx,
            &t(
                &[0.5, fandhe_ai_tensor_core::scalar_op::gelu_erf_grad(1.0)],
                &[2],
            ),
        );
    }

    #[test]
    fn var_gelu_tanh_forward_and_backward_matches_manual_grad() {
        // GELU（tanh 近似版）: x=0 で y=0（奇関数なので tanh(0)=0）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[0.0, 1.0], &[2]));
        let y = x.gelu_tanh().unwrap();
        let out = dense_vec(&y.to_tensor());
        assert!((out[0] - 0.0).abs() < 1e-6, "gelu_tanh(0) = {}", out[0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_grad_close(
            "gelu_tanh dx",
            dx,
            &t(
                &[
                    fandhe_ai_tensor_core::scalar_op::gelu_tanh_grad(0.0),
                    fandhe_ai_tensor_core::scalar_op::gelu_tanh_grad(1.0),
                ],
                &[2],
            ),
        );
    }

    #[test]
    fn var_softplus_forward_and_backward_matches_manual_grad() {
        // softplus(0) = ln(2)（既定 beta=1・threshold=20 では恒等分岐
        // 〈x*beta > threshold〉に入らない）。dy/dx = sigmoid(beta*x)。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[0.0, 1.0], &[2]));
        let y = x.softplus(1.0, 20.0).unwrap();
        let out = dense_vec(&y.to_tensor());
        assert!(
            (out[0] - std::f32::consts::LN_2).abs() < 1e-5,
            "softplus(0) = {}",
            out[0]
        );
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        assert_grad_close("softplus dx", dx, &t(&[sigmoid(0.0), sigmoid(1.0)], &[2]));
    }

    #[test]
    fn var_softplus_identity_branch_gradient_is_one() {
        // beta=2.0・threshold=1.0 では x=1.0 のとき x*beta=2.0 > 1.0 で
        // 恒等分岐（y=x・dy/dx=1.0）に入る。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.0], &[1]));
        let y = x.softplus(2.0, 1.0).unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![1.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_grad_close("softplus identity-branch dx", dx, &t(&[1.0], &[1]));
    }

    #[test]
    fn var_softplus_rejects_non_positive_or_non_finite_beta_and_non_finite_threshold() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.0], &[1]));
        assert!(matches!(
            x.softplus(0.0, 20.0),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.softplus(-1.0, 20.0),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.softplus(f32::NAN, 20.0),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.softplus(f32::INFINITY, 20.0),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.softplus(1.0, f32::NAN),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.softplus(1.0, f32::INFINITY),
            Err(AutodiffError::InvalidArgument(_))
        ));
        assert!(x.softplus(1.0, 20.0).is_ok());
    }

    #[test]
    fn var_sub_div_pow_reject_cross_tape_and_non_broadcastable_shape() {
        // cross-tape は fail-closed（`check_same_tape`）。
        let tape_a = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let tape_b = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape_a.var(&t(&[1.0], &[1]));
        let b = tape_b.var(&t(&[1.0], &[1]));
        assert!(a.sub(&b).is_err());
        assert!(a.div(&b).is_err());
        assert!(a.pow(&b).is_err());

        // 非 broadcast 可能 shape も fail-closed（`broadcast_shape`）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.0; 6], &[2, 3]));
        let y = tape.var(&t(&[1.0; 4], &[2, 2]));
        assert!(matches!(x.sub(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.div(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.pow(&y).unwrap_err(), AutodiffError::Shape(_)));
    }

    // --- Var::clamp／比較演算（イシュー #1712）: Tape 経由
    //     エンドツーエンド ---
    //
    // 解析式・VJP 係数自体は `ScalarUnaryOp::Clamp`／`ScalarBinaryOp`
    // 比較 6 種の中央差分突合（`tensor-core::scalar_op` の
    // 単体テスト・`scalar_binary_maximum_minimum_tie_and_comparison_
    // zero_grad` 等。#1634／#1686）が既に済んでいるため、ここでは
    // `Var` 公開メソッドが `Op::ScalarUnary`／`ScalarBinary` を正しく
    // 記録し `Tape::backward` が期待どおりの勾配（ゼロ勾配・
    // broadcast 縮約を含む）を返すことを手計算値で検証する。

    #[test]
    fn var_clamp_forward_and_backward_matches_manual_grad() {
        // clamp(x, -1, 1)。境界上（-1・1）は勾配 1、範囲外は 0。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-2.0, -1.0, 0.5, 1.0, 2.0], &[5]));
        let y = x.clamp(-1.0, 1.0).unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![-1.0, -1.0, 0.5, 1.0, 1.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_eq!(dense_vec(dx), vec![0.0, 1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn var_clamp_min_greater_than_max_is_constant_with_zero_grad() {
        // min > max は PyTorch と同じく常に max を返す定数関数
        // （panic しない）。勾配は全域でゼロ。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-10.0, 0.0, 10.0], &[3]));
        let y = x.clamp(5.0, 1.0).unwrap();
        assert_eq!(dense_vec(&y.to_tensor()), vec![1.0, 1.0, 1.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_eq!(dense_vec(dx), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn var_clamp_nan_propagates_with_zero_grad() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[f32::NAN], &[1]));
        let y = x.clamp(-1.0, 1.0).unwrap();
        assert!(dense_vec(&y.to_tensor())[0].is_nan());
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        assert_eq!(dense_vec(dx), vec![0.0]);
    }

    #[test]
    fn var_comparisons_forward_return_zero_or_one() {
        // NaN・tie（a[1]==b[1] の 2.0）を含める（IEEE 754 準拠の
        // 確認。`eq`/`ne` は NaN を含む比較で特別扱い: eq=0・ne=1）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[1.0, 2.0, 3.0, f32::NAN], &[4]));
        let b = tape.var(&t(&[2.0, 2.0, 1.0, 1.0], &[4]));
        assert_eq!(
            dense_vec(&a.gt(&b).unwrap().to_tensor()),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            dense_vec(&a.ge(&b).unwrap().to_tensor()),
            vec![0.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(
            dense_vec(&a.lt(&b).unwrap().to_tensor()),
            vec![1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            dense_vec(&a.le(&b).unwrap().to_tensor()),
            vec![1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            dense_vec(&a.eq(&b).unwrap().to_tensor()),
            vec![0.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            dense_vec(&a.ne(&b).unwrap().to_tensor()),
            vec![1.0, 0.0, 1.0, 1.0]
        );
    }

    #[test]
    fn var_comparison_backward_yields_zero_grads_with_broadcast() {
        // [2,3] gt [3]（broadcast）でも da／db は共に全ゼロ
        // （`reduce_bias_grad` の縮約経路を通っても値がゼロのまま
        // 一致することを固定）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        let b = tape.var(&t(&[2.0, 2.0, 2.0], &[3]));
        let y = a.gt(&b).unwrap();
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let da = grads.get(&a).unwrap().unwrap();
        let db = grads.get(&b).unwrap().unwrap();
        assert_eq!(dense_vec(da), vec![0.0; 6]);
        assert_eq!(dense_vec(db), vec![0.0; 3]);
    }

    #[test]
    fn var_comparison_zero_grad_does_not_block_other_paths() {
        // y = x * (x > c) という典型的なマスク合成で、比較側の
        // ゼロ勾配が x の他経路の勾配（マスク値との積）を妨げない
        // ことを確認する。c は定数（tape に登録しない）ではなく
        // 同一 tape 上の leaf とし、d(x*mask)/dx = mask + x*d(mask)/dx
        // = mask + x*0 = mask（gt 側の勾配が常にゼロのため mask 項の
        // みが残る）ことを固定する。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[-1.0, 2.0, 3.0], &[3]));
        let c = tape.var(&t(&[0.0, 0.0, 0.0], &[3]));
        let mask = x.gt(&c).unwrap(); // [0, 1, 1]
        let y = x.mul(&mask).unwrap(); // [0, 2, 3]
        assert_eq!(dense_vec(&y.to_tensor()), vec![0.0, 2.0, 3.0]);
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = grads.get(&x).unwrap().unwrap();
        // dy/dx = mask（gt 側の勾配は寄与せずゼロ）。
        assert_eq!(dense_vec(dx), vec![0.0, 1.0, 1.0]);
    }

    #[test]
    fn var_comparison_backward_does_not_propagate_upstream_inf_nan() {
        // 比較演算の VJP が upstream への乗算（`0.0 * 係数`）経由でゼロ勾配化して
        // いると、比較演算ノードへの upstream が `inf`／`NaN` を含む場合に
        // `0.0 * inf = NaN` へ汚染される。
        //
        // `y = x * x.gt(c)`（`x = inf, c = 0`）で loss = sum(y) を取ると、`Op::Mul`
        // の VJP により mask（`x.gt(c)`）自身への upstream は `x = inf` になり、
        // `Op::ScalarBinary(Gt)` 分岐へ渡される。乗算を経由せず直接ゼロテンソルを
        // 返すため、`x` の最終勾配は `mul` 側の寄与（`mask_val = 1.0`）のみで有限、
        // `c` の最終勾配は有限のゼロのままになる。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[f32::INFINITY], &[1]));
        let c = tape.var(&t(&[0.0], &[1]));
        let mask = x.gt(&c).unwrap(); // [1.0]（inf > 0）
        let y = x.mul(&mask).unwrap(); // [inf]
        let loss = y.sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let dx = dense_vec(grads.get(&x).unwrap().unwrap());
        let dc = dense_vec(grads.get(&c).unwrap().unwrap());
        // `mul` 側の寄与（mask_val = 1.0）のみが残り、`gt` 側の寄与は
        // 有限のゼロ（NaN で全体を汚染しない）。
        assert!(dx[0].is_finite(), "dx が NaN 化した: {dx:?}");
        assert_eq!(dx, vec![1.0]);
        assert!(dc[0].is_finite(), "dc が NaN 化した: {dc:?}");
        assert_eq!(dc, vec![0.0]);
    }

    #[test]
    fn var_clamp_and_comparisons_reject_cross_tape_and_non_broadcastable_shape() {
        // cross-tape は fail-closed（`check_same_tape`）。clamp は
        // 単項のため cross-tape の概念がなく、非 broadcast 可能
        // shape の検査対象外（比較演算のみ検証）。
        let tape_a = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let tape_b = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape_a.var(&t(&[1.0], &[1]));
        let b = tape_b.var(&t(&[1.0], &[1]));
        assert!(a.gt(&b).is_err());
        assert!(a.ge(&b).is_err());
        assert!(a.lt(&b).is_err());
        assert!(a.le(&b).is_err());
        assert!(a.eq(&b).is_err());
        assert!(a.ne(&b).is_err());

        // 非 broadcast 可能 shape も fail-closed（`broadcast_shape`）。
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let x = tape.var(&t(&[1.0; 6], &[2, 3]));
        let y = tape.var(&t(&[1.0; 4], &[2, 2]));
        assert!(matches!(x.gt(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.ge(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.lt(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.le(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.eq(&y).unwrap_err(), AutodiffError::Shape(_)));
        assert!(matches!(x.ne(&y).unwrap_err(), AutodiffError::Shape(_)));
    }

    /// `Op::ScalarUnary`／`ScalarBinary` は `is_checkpoint_eligible ==
    /// false`（最小・安全側の判断。`tape.rs::Op` doc 参照）。
    #[test]
    fn scalar_unary_and_binary_ops_are_not_checkpoint_eligible() {
        assert!(
            !crate::tape::Op::ScalarUnary {
                op: ScalarUnaryOp::Relu,
                input: NodeId(0),
            }
            .is_checkpoint_eligible()
        );
        assert!(
            !crate::tape::Op::ScalarBinary {
                op: ScalarBinaryOp::Add,
                a: NodeId(0),
                b: NodeId(1),
            }
            .is_checkpoint_eligible()
        );
    }

    #[test]
    fn scalar_binary_rejects_non_broadcastable_shape_via_var() {
        let tape = crate::tape::Tape::new_with_ops(crate::test_support::test_ops());
        let a = tape.var(&t(&[1.0; 6], &[2, 3]));
        let b = tape.var(&t(&[1.0; 4], &[2, 2]));
        let err = a.scalar_binary(&b, ScalarBinaryOp::Add).unwrap_err();
        assert!(matches!(err, AutodiffError::Shape(_)));
    }

    // --- MatMul ---

    #[test]
    fn matmul_grad_matches_numeric() {
        let a = t(&[1.0, 2.0, -1.0, 0.5, 3.0, -2.0], &[2, 3]);
        let b = t(&[0.5, -1.0, 2.0, 1.0, -0.5, 1.5], &[3, 2]);
        let s = t(&[1.0, -0.5, 0.3, 2.0], &[2, 2]);

        let g = s.clone();
        let (da, db) = matmul_vjp(&test_ops(), &a, &b, &g).unwrap();

        let num_da = numeric_grad_unary(&a, &s, |x| eval::matmul(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::matmul(&a, x));

        assert_grad_close("matmul dA", &da, &num_da);
        assert_grad_close("matmul dB", &db, &num_db);
    }

    /// イシュー #1046 受け入れ条件 (a) の機械検証: `matmul_vjp` は
    /// `transpose2d`（zero-copy view）で作った転置オペランドを
    /// `eval::matmul` へ渡すが、`eval::matmul_operand` が
    /// `layout::classify_2d` で分類して直接読み出すため、ホスト側
    /// 転置コピー（`eval::MATMUL_HOST_REPACK_COUNT`）が発生しない
    /// ことを確認する。
    #[test]
    fn matmul_vjp_does_not_repack_transposed_operands() {
        let a = t(&[1.0, 2.0, -1.0, 0.5, 3.0, -2.0], &[2, 3]);
        let b = t(&[0.5, -1.0, 2.0, 1.0, -0.5, 1.5], &[3, 2]);
        let g = t(&[1.0, -0.5, 0.3, 2.0], &[2, 2]);

        let before = eval::MATMUL_HOST_REPACK_COUNT.with(|c| c.get());
        let _ = matmul_vjp(&test_ops(), &a, &b, &g).unwrap();
        let after = eval::MATMUL_HOST_REPACK_COUNT.with(|c| c.get());

        assert_eq!(
            before, after,
            "matmul_vjp: test_ops()（TestOps → eval::matmul 委譲。#1211 で \
             本番経路は BackendOps::gemm_fp32_strict 経由になったが、この \
             compat 経路の \
             ゼロコピー保証は変わらない）が転置オペランド（transpose2d の \
             zero-copy view）でホスト側転置コピーへフォールバックした \
             （MATMUL_HOST_REPACK_COUNT が増加した）"
        );
    }

    // --- Add（同 shape・bias broadcast・スカラー broadcast） ---

    #[test]
    fn add_grad_same_shape_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);
        let s = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);

        let da = reduce_to_shape(&s, a.shape());
        let db = reduce_to_shape(&s, b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::add(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::add(&a, x));

        assert_grad_close("add(same) dA", &da, &num_da);
        assert_grad_close("add(same) dB", &db, &num_db);
    }

    #[test]
    fn add_grad_bias_broadcast_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let b = t(&[0.5, 1.5, -1.0], &[3]);
        let s = t(&[1.0, -1.0, 2.0, 0.5, 1.0, -0.5], &[2, 3]);

        let da = reduce_to_shape(&s, a.shape());
        let db = reduce_to_shape(&s, b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::add(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::add(&a, x));

        assert_grad_close("add(bias) dA", &da, &num_da);
        assert_grad_close("add(bias) dB", &db, &num_db);
    }

    #[test]
    fn add_grad_scalar_broadcast_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[2.0], &[]);
        let s = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);

        let da = reduce_to_shape(&s, a.shape());
        let db = reduce_to_shape(&s, b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::add(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::add(&a, x));

        assert_grad_close("add(scalar) dA", &da, &num_da);
        assert_grad_close("add(scalar) dB", &db, &num_db);
    }

    // --- Mul（同 shape・bias broadcast・スカラー broadcast） ---

    #[test]
    fn mul_grad_same_shape_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);
        let s = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);

        let da = reduce_to_shape(&eval::mul(&s, &b), a.shape());
        let db = reduce_to_shape(&eval::mul(&s, &a), b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::mul(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::mul(&a, x));

        assert_grad_close("mul(same) dA", &da, &num_da);
        assert_grad_close("mul(same) dB", &db, &num_db);
    }

    #[test]
    fn mul_grad_bias_broadcast_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let b = t(&[0.5, 1.5, -1.0], &[3]);
        let s = t(&[1.0, -1.0, 2.0, 0.5, 1.0, -0.5], &[2, 3]);

        let da = reduce_to_shape(&eval::mul(&s, &b), a.shape());
        let db = reduce_to_shape(&eval::mul(&s, &a), b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::mul(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::mul(&a, x));

        assert_grad_close("mul(bias) dA", &da, &num_da);
        assert_grad_close("mul(bias) dB", &db, &num_db);
    }

    #[test]
    fn mul_grad_scalar_broadcast_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[2.0], &[]);
        let s = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);

        let da = reduce_to_shape(&eval::mul(&s, &b), a.shape());
        let db = reduce_to_shape(&eval::mul(&s, &a), b.shape());
        let num_da = numeric_grad_unary(&a, &s, |x| eval::mul(x, &b));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::mul(&a, x));

        assert_grad_close("mul(scalar) dA", &da, &num_da);
        assert_grad_close("mul(scalar) dB", &db, &num_db);
    }

    // --- Relu（正負混在。|x| >= 10h でキンク回避） ---

    #[test]
    fn relu_grad_matches_numeric() {
        let a = t(&[2.0, -3.0, 0.5, -0.02, 1.5, -1.5], &[2, 3]);
        let s = t(&[1.0, -1.0, 2.0, 0.5, -0.5, 1.0], &[2, 3]);

        let g = s.clone();
        let da = elementwise_mul_mask(&g, &a, |v| v > 0.0);
        let num_da = numeric_grad_unary(&a, &s, eval::relu);

        assert_grad_close("relu dA", &da, &num_da);
    }

    #[test]
    fn relu_subgradient_at_zero_is_zero() {
        // x = 0 における劣勾配は 0 とする（PoC-v2-2 準拠。中央差分は
        // キンクで数値的に不安定なため、ここは解析式の直接検証のみ）。
        let a = t(&[0.0], &[1]);
        let g = t(&[3.0], &[1]);
        let da = elementwise_mul_mask(&g, &a, |v| v > 0.0);
        assert_eq!(dense_vec(&da), vec![0.0]);
    }

    // `elementwise_mul_mask`（`try_elementwise_mul_mask_strided` 経由）と、
    // `dense_vec` を zip するだけの参照実装の出力を `to_bits()` で完全一致比較し、
    // 数値的に同一の値を出す契約（bit 同一）を直接検証する。

    /// `dense_vec` 経由の参照実装。`elementwise_mul_mask` との bit 同一性を
    /// 突き合わせる基準。
    fn elementwise_mul_mask_reference(
        g: &Tensor<f32>,
        mask_src: &Tensor<f32>,
        keep: impl Fn(f32) -> bool,
    ) -> Tensor<f32> {
        let shape = g.shape().to_vec();
        let g_data = dense_vec(g);
        let mask_data = dense_vec(mask_src);
        let out: Vec<f32> = g_data
            .iter()
            .zip(mask_data.iter())
            .map(|(&gv, &mv)| if keep(mv) { gv } else { 0.0 })
            .collect();
        build_tensor(out, &shape)
    }

    fn assert_bits_eq(label: &str, actual: &Tensor<f32>, expected: &Tensor<f32>) {
        let a = dense_vec(actual);
        let e = dense_vec(expected);
        assert_eq!(a.len(), e.len(), "{label}: 要素数不一致");
        for (i, (&av, &ev)) in a.iter().zip(e.iter()).enumerate() {
            assert_eq!(
                av.to_bits(),
                ev.to_bits(),
                "{label}[{i}]: actual={av:?}（bits={:#x}） expected={ev:?}（bits={:#x}）",
                av.to_bits(),
                ev.to_bits()
            );
        }
    }

    #[test]
    fn mask_stride_transpose_view_matches_reference() {
        // reuse backward が生む `d_input = transpose2d(&tmp)` を再現
        // （`tmp: [k, m]` 連続 → 転置後 `[m, k]`・strides `[1, k]`）。
        let tmp = t(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3]);
        let g = transpose2d(&tmp); // shape [3, 2]、strides [1, 3]
        let mask_src = t(&[1.0, -1.0, 0.0, 2.0, -2.0, 0.5], &[3, 2]);

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("transpose view (g 側)", &actual, &expected);
    }

    #[test]
    fn mask_stride_mask_src_side_non_contiguous() {
        // `mask_src` 側だけが非連続（`out_value` が view の場合の
        // 想定。`g` は連続）。
        let g = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let mask_tmp = t(&[1.0, -1.0, 0.0, 2.0, -2.0, 0.5], &[2, 3]);
        let mask_src = transpose2d(&mask_tmp); // shape [3, 2]

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("transpose view (mask_src 側)", &actual, &expected);
    }

    #[test]
    fn mask_stride_narrow_offset_view() {
        // `narrow` 後の view（offset != 0・かつ真に非連続）。列方向
        // （dim 1）の `narrow` は、行方向（dim 0）の `narrow` と異なり
        // 元の行幅（stride 4）が残ったまま shape が縮む（`[3,4]` の
        // 列 1..3 を切り出すと shape `[3,2]`・strides `[4,1]` となり、
        // 新 shape の標準行優先 stride `[2,1]` とは一致しない）ため
        // `as_slice()` が `None` を返す（`Tensor::is_contiguous` 契約）。
        // 行方向の `narrow` は新 shape でも標準行優先 stride のまま
        // 残り `as_slice()` が成功してしまう（`Contig` 分類）ため、
        // 本テストの意図（`View` 分類・rank-2 `Contig`×`View` 専用
        // 経路のオフセット付きケース）を検証するには列方向でなければ
        // ならない。
        let base = t(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            &[3, 4],
        );
        let g = base
            .narrow(1, 1, 2)
            .expect("narrow: 事前に範囲内であることを確認済み");
        assert!(
            g.as_slice().is_none(),
            "narrow(dim=1) は非連続 view のはず（本テストが検証したい前提。\
release ビルドの `cargo test --release` でも前提崩れを検知できるよう \
`debug_assert!` ではなく `assert!` を使う）"
        );
        let mask_src = t(&[-1.0, 1.0, 0.0, -2.0, 3.0, -3.0], &[3, 2]);

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("narrow(dim=1) view", &actual, &expected);
    }

    #[test]
    fn mask_stride_both_operands_transposed_rank2() {
        // `g`・`mask_src` の両方が非連続 view（`View`×`View`）の
        // rank-2 ケース。rank-2 専用経路のうち「片方 `Contig`・片方
        // `View`」の 2 分岐のどちらにも該当
        // しないため、`try_elementwise_mul_mask_strided` 内の
        // 一般化した `read(idx, flat)` 経由の rank-2 経路（`MaskReadOperand::
        // read` の `View` アーム）を確実に踏む。
        let tmp_g = t(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3]);
        let g = transpose2d(&tmp_g); // shape [3, 2]、非連続 view
        let tmp_mask = t(&[1.0, -1.0, 0.0, 2.0, -2.0, 0.5], &[2, 3]);
        let mask_src = transpose2d(&tmp_mask); // shape [3, 2]、非連続 view
        assert!(
            g.as_slice().is_none() && mask_src.as_slice().is_none(),
            "両オペランドとも非連続 view のはず（本テストが検証したい前提。\
release ビルドでも検知できるよう `assert!` を使う）"
        );

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("View×View rank-2", &actual, &expected);
    }

    #[test]
    fn mask_stride_broadcast_zero_stride_view() {
        // `broadcast_to` が生む stride 0 の軸を含む view。
        let row = t(&[1.0, -1.0, 2.0], &[1, 3]);
        let g = row
            .broadcast_to(&[2, 3])
            .expect("broadcast_to: shape 互換性は事前に確認済み");
        let mask_src = t(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0], &[2, 3]);

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("broadcast (stride 0) view", &actual, &expected);
    }

    #[test]
    fn mask_stride_rank1_and_rank3() {
        // rank-1（transpose2d 適用対象外だが narrow で非連続を作る）。
        let base1 = t(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
        let g1 = base1
            .narrow(0, 1, 3)
            .expect("narrow: 事前に範囲内であることを確認済み");
        let mask1 = t(&[-1.0, 1.0, -1.0], &[3]);
        let actual1 = elementwise_mul_mask(&g1, &mask1, |v| v > 0.0);
        let expected1 = elementwise_mul_mask_reference(&g1, &mask1, |v| v > 0.0);
        assert_bits_eq("rank-1 narrow", &actual1, &expected1);

        // rank-3: 2x2x3 を transpose(0, 2) で非連続にする。
        let base3 = t(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            &[2, 2, 3],
        );
        let g3 = base3
            .transpose(0, 2)
            .expect("transpose: rank-3 は 0,2 とも範囲内");
        let mask3 = t(
            &[
                1.0, -1.0, 0.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 3.0, -3.0, 0.25,
            ],
            &[3, 2, 2],
        );
        let actual3 = elementwise_mul_mask(&g3, &mask3, |v| v > 0.0);
        let expected3 = elementwise_mul_mask_reference(&g3, &mask3, |v| v > 0.0);
        assert_bits_eq("rank-3 transpose", &actual3, &expected3);
    }

    #[test]
    fn mask_stride_empty_tensor() {
        let g = t(&[], &[0, 3]);
        let mask_src = t(&[], &[0, 3]);
        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        assert_eq!(dense_vec(&actual), Vec::<f32>::new());
    }

    #[test]
    fn mask_stride_nan_and_signed_zero_and_subnormal() {
        // NaN（マスク不成立で 0 を返す規約）・-0.0・subnormal を含む
        // 転置 view で bit 同一性を確認する。
        let tmp = t(
            &[f32::NAN, -0.0, f32::MIN_POSITIVE / 2.0, 1.0, -1.0, 0.0],
            &[2, 3],
        );
        let g = transpose2d(&tmp); // shape [3, 2]
        let mask_src = t(&[1.0, f32::NAN, -0.0, 1.0, 0.0, -1.0], &[3, 2]);

        let actual = elementwise_mul_mask(&g, &mask_src, |v| v > 0.0);
        let expected = elementwise_mul_mask_reference(&g, &mask_src, |v| v > 0.0);
        assert_bits_eq("NaN / -0.0 / subnormal", &actual, &expected);
    }

    /// マイクロベンチ（`#[ignore]`。手動実行専用。`docs/perf/
    /// lowlayer-diagnosis-2026-09-12.md` §4 の `diag_elementwise_mask_bench` と
    /// 同構成）。64×256 の連続入力と `[256,64]→transpose2d` の非連続転置 view を
    /// 1000 回反復した中央値を、`elementwise_mul_mask` と参照実装
    /// （`elementwise_mul_mask_reference`。`dense_vec` zip 経路）の双方・連続／
    /// 非連続の計 4 系列で比較する。stderr 出力のみで assert は行わない
    /// （実測記録は `docs/perf/train-reuse-relu-mask-stride.md`）。
    /// 実行例:
    /// `cargo test -p fandhe-ai-autodiff --release -- --ignored
    /// --nocapture mask_stride_microbench`
    #[test]
    #[ignore = "手動実行専用のマイクロベンチ（stderr 出力のみ）"]
    fn mask_stride_microbench() {
        use std::time::Instant;

        const ROWS: usize = 64;
        const COLS: usize = 256;
        const ITERS: usize = 1000;

        let contiguous_data: Vec<f32> = (0..ROWS * COLS).map(|i| ((i % 7) as f32) - 3.0).collect();
        let contiguous = t(&contiguous_data, &[ROWS, COLS]);
        let mask_contig = t(&contiguous_data, &[ROWS, COLS]);

        let transposed_src_data: Vec<f32> =
            (0..COLS * ROWS).map(|i| ((i % 7) as f32) - 3.0).collect();
        let transposed_src = t(&transposed_src_data, &[COLS, ROWS]);
        let non_contig = transpose2d(&transposed_src); // shape [ROWS, COLS]
        let mask_non_contig = t(&contiguous_data, &[ROWS, COLS]);

        let mut contig_times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            let out = elementwise_mul_mask(&contiguous, &mask_contig, |v| v > 0.0);
            std::hint::black_box(&out);
            contig_times.push(start.elapsed());
        }
        let mut non_contig_times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            let out = elementwise_mul_mask(&non_contig, &mask_non_contig, |v| v > 0.0);
            std::hint::black_box(&out);
            non_contig_times.push(start.elapsed());
        }
        // 参照実装（`dense_vec` zip 経路）との対照。本実装の連続経路が参照実装の
        // 連続経路を大きく下回っていないか（退行していないか）を確認する参考値。
        let mut reference_contig_times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            let out = elementwise_mul_mask_reference(&contiguous, &mask_contig, |v| v > 0.0);
            std::hint::black_box(&out);
            reference_contig_times.push(start.elapsed());
        }
        let mut reference_non_contig_times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            let out = elementwise_mul_mask_reference(&non_contig, &mask_non_contig, |v| v > 0.0);
            std::hint::black_box(&out);
            reference_non_contig_times.push(start.elapsed());
        }

        contig_times.sort();
        non_contig_times.sort();
        reference_contig_times.sort();
        reference_non_contig_times.sort();
        eprintln!(
            "mask_stride_microbench: contiguous median={:?} non_contiguous(transpose view) median={:?} reference_contiguous(dense_vec zip) median={:?} reference_non_contiguous(dense_vec zip) median={:?}",
            contig_times[ITERS / 2],
            non_contig_times[ITERS / 2],
            reference_contig_times[ITERS / 2],
            reference_non_contig_times[ITERS / 2]
        );
    }

    // --- Exp ---

    #[test]
    fn exp_grad_matches_numeric() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let s = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);

        let out_value = eval::exp(&a);
        let g = s.clone();
        let da = eval::mul(&g, &out_value);
        let num_da = numeric_grad_unary(&a, &s, eval::exp);

        assert_grad_close("exp dA", &da, &num_da);
    }

    // --- Tanh ---

    #[test]
    fn tanh_grad_matches_numeric() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let s = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);

        let out_value = eval::tanh(&a);
        let g = s.clone();
        let factor = tanh_grad_factor(&out_value);
        let da = eval::mul(&g, &factor);
        let num_da = numeric_grad_unary(&a, &s, eval::tanh);

        assert_grad_close("tanh dA", &da, &num_da);
    }

    // --- Sigmoid（飽和域を含む） ---

    #[test]
    fn sigmoid_grad_matches_numeric() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let s = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);

        let out_value = eval::sigmoid(&a);
        let g = s.clone();
        let factor = sigmoid_grad_factor(&out_value);
        let da = eval::mul(&g, &factor);
        let num_da = numeric_grad_unary(&a, &s, eval::sigmoid);

        assert_grad_close("sigmoid dA", &da, &num_da);
    }

    #[test]
    fn sigmoid_grad_saturated_region_matches_numeric() {
        // |x| が大きい飽和域（勾配 ≈ 0）でも中央差分と一致することを
        // 確認する（`eval::sigmoid` の数値安定形が飽和域で NaN/Inf を
        // 出さないことの間接検証も兼ねる）。
        let a = t(&[8.0, -8.0, 15.0, -15.0], &[2, 2]);
        let s = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);

        let out_value = eval::sigmoid(&a);
        let g = s.clone();
        let factor = sigmoid_grad_factor(&out_value);
        let da = eval::mul(&g, &factor);
        let num_da = numeric_grad_unary(&a, &s, eval::sigmoid);

        assert_grad_close("sigmoid(saturated) dA", &da, &num_da);
    }

    // --- Sum（dim: None / Some(0) / Some(1)） ---

    #[test]
    fn sum_grad_dim_none_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[2.0], &[]);

        let g = s.clone();
        let da = unreduce_broadcast(&g, a.shape(), None);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::sum(x, None, &[]));

        assert_grad_close("sum(None) dA", &da, &num_da);
    }

    #[test]
    fn sum_grad_dim_0_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0, 2.0], &[3]);

        let g = s.clone();
        let da = unreduce_broadcast(&g, a.shape(), Some(0));
        let num_da = numeric_grad_unary(&a, &s, |x| eval::sum(x, Some(0), &[3]));

        assert_grad_close("sum(dim=0) dA", &da, &num_da);
    }

    #[test]
    fn sum_grad_dim_1_matches_numeric() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0], &[2]);

        let g = s.clone();
        let da = unreduce_broadcast(&g, a.shape(), Some(1));
        let num_da = numeric_grad_unary(&a, &s, |x| eval::sum(x, Some(1), &[2]));

        assert_grad_close("sum(dim=1) dA", &da, &num_da);
    }

    // --- Max（dim: None / Some(0) / Some(1)。同値タイなし） ---

    #[test]
    fn max_grad_dim_none_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[2.0], &[]);

        let out_value = eval::max(&a, None, &[]);
        let g = s.clone();
        let da = max_vjp(&a, None, &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::max(x, None, &[]));

        assert_grad_close("max(None) dA", &da, &num_da);
    }

    #[test]
    fn max_grad_dim_0_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0, 2.0], &[3]);

        let out_value = eval::max(&a, Some(0), &[3]);
        let g = s.clone();
        let da = max_vjp(&a, Some(0), &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::max(x, Some(0), &[3]));

        assert_grad_close("max(dim=0) dA", &da, &num_da);
    }

    #[test]
    fn max_grad_dim_1_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0], &[2]);

        let out_value = eval::max(&a, Some(1), &[2]);
        let g = s.clone();
        let da = max_vjp(&a, Some(1), &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::max(x, Some(1), &[2]));

        assert_grad_close("max(dim=1) dA", &da, &num_da);
    }

    // --- Max（同値タイ。#224: 先勝ち決定的挙動の回帰固定） ---
    //
    // タイ発生時は最大値位置が複数あり数値微分（中央差分）が定義でき
    // ないため、上記の同値タイなしケースとは異なり厳密値アサーション
    // （数値微分比較なし）で「最初に現れる最大要素 1 箇所のみに勾配が
    // 伝播し、他はゼロになる」先勝ち挙動そのものを固定する。

    #[test]
    fn max_grad_dim_none_tie_first_wins() {
        // 最大値 5.0 がインデックス 1・3 の 2 箇所に現れるタイケース。
        let a = t(&[1.0, 5.0, 3.0, 5.0], &[4]);
        let g = t(&[2.0], &[]);

        let out_value = eval::max(&a, None, &[]);
        let da = max_vjp(&a, None, &out_value, &g);
        let grad = dense_vec(&da);

        assert_eq!(
            grad,
            vec![0.0, 2.0, 0.0, 0.0],
            "max(None) タイ時は最初に現れる最大要素（idx=1）のみへ伝播するはず"
        );
        // 勾配総量が上流勾配 g と一致すること（先勝ちでも保存量は保たれる）。
        assert_eq!(grad.iter().sum::<f32>(), 2.0);
    }

    #[test]
    fn max_grad_dim_axis_tie_first_wins() {
        // shape [2, 3]。行 0 は列 0・2 が 5.0 でタイ、行 1 はタイなし。
        let a = t(&[5.0, 1.0, 5.0, 1.0, -2.0, 4.0], &[2, 3]);
        let g = t(&[3.0, 7.0], &[2]);

        let out_value = eval::max(&a, Some(1), &[2]);
        let da = max_vjp(&a, Some(1), &out_value, &g);
        let grad = dense_vec(&da);

        assert_eq!(
            grad,
            vec![3.0, 0.0, 0.0, 0.0, 0.0, 7.0],
            "max(dim=1) タイ行（行 0）は軸方向で最初の最大要素（列 0）のみへ伝播するはず"
        );
        // 各 (outer) スライスごとに勾配総量が上流勾配 g[outer] と一致すること。
        assert_eq!(grad[0..3].iter().sum::<f32>(), 3.0);
        assert_eq!(grad[3..6].iter().sum::<f32>(), 7.0);
    }

    // --- Min（dim: None / Some(0) / Some(1)。同値タイなし。イシュー
    // #1720。`extremum_first_match_vjp` を `Max` と共有する回帰） ---

    #[test]
    fn min_grad_dim_none_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[2.0], &[]);

        let out_value = eval::min(&a, None, &[]);
        let g = s.clone();
        let da = extremum_first_match_vjp(&a, None, &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::min(x, None, &[]));

        assert_grad_close("min(None) dA", &da, &num_da);
    }

    #[test]
    fn min_grad_dim_0_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0, 2.0], &[3]);

        let out_value = eval::min(&a, Some(0), &[3]);
        let g = s.clone();
        let da = extremum_first_match_vjp(&a, Some(0), &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::min(x, Some(0), &[3]));

        assert_grad_close("min(dim=0) dA", &da, &num_da);
    }

    #[test]
    fn min_grad_dim_1_matches_numeric() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let s = t(&[1.0, -1.0], &[2]);

        let out_value = eval::min(&a, Some(1), &[2]);
        let g = s.clone();
        let da = extremum_first_match_vjp(&a, Some(1), &out_value, &g);
        let num_da = numeric_grad_unary(&a, &s, |x| eval::min(x, Some(1), &[2]));

        assert_grad_close("min(dim=1) dA", &da, &num_da);
    }

    // --- Min（同値タイ。先勝ち決定的挙動の回帰固定。`Max` と対称） ---

    #[test]
    fn min_grad_dim_none_tie_first_wins() {
        // 最小値 -2.0 がインデックス 1・3 の 2 箇所に現れるタイケース。
        let a = t(&[1.0, -2.0, 3.0, -2.0], &[4]);
        let g = t(&[2.0], &[]);

        let out_value = eval::min(&a, None, &[]);
        let da = extremum_first_match_vjp(&a, None, &out_value, &g);
        let grad = dense_vec(&da);

        assert_eq!(
            grad,
            vec![0.0, 2.0, 0.0, 0.0],
            "min(None) タイ時は最初に現れる最小要素（idx=1）のみへ伝播するはず"
        );
        assert_eq!(grad.iter().sum::<f32>(), 2.0);
    }

    #[test]
    fn min_grad_dim_axis_tie_first_wins() {
        // shape [2, 3]。行 0 は列 0・2 が -5.0 でタイ、行 1 はタイなし。
        let a = t(&[-5.0, 1.0, -5.0, 1.0, -2.0, 4.0], &[2, 3]);
        let g = t(&[3.0, 7.0], &[2]);

        let out_value = eval::min(&a, Some(1), &[2]);
        let da = extremum_first_match_vjp(&a, Some(1), &out_value, &g);
        let grad = dense_vec(&da);

        assert_eq!(
            grad,
            vec![3.0, 0.0, 0.0, 0.0, 7.0, 0.0],
            "min(dim=1) タイ行（行 0）は軸方向で最初の最小要素（列 0）のみへ伝播するはず"
        );
        assert_eq!(grad[0..3].iter().sum::<f32>(), 3.0);
        assert_eq!(grad[3..6].iter().sum::<f32>(), 7.0);
    }

    // --- extremum_even_split_vjp（amax／amin の均等分配 VJP。
    // イシュー #2154・決定 doc `docs/autodiff-amax-grad-distribution-
    // decision.md` §5） ---

    #[test]
    fn extremum_even_split_grad_dim_none_all_tie() {
        // 全要素が同値タイ（`[3, 1, 3]`）。g=1 を 2 要素へ均等分配。
        let a = t(&[3.0, 1.0, 3.0], &[3]);
        let g = t(&[1.0], &[]);
        let out_value = eval::max(&a, None, &[]);
        let da = extremum_even_split_vjp(&a, None, &out_value, &g);
        let grad = dense_vec(&da);
        assert_eq!(grad, vec![0.5, 0.0, 0.5]);
        assert_eq!(grad.iter().sum::<f32>(), 1.0);
    }

    #[test]
    fn extremum_even_split_grad_dim_axis_varies_per_lane() {
        // shape [3, 3]。行ごとにタイ数が 1・2・3 と異なる。
        let a = t(&[5.0, 1.0, 2.0, 5.0, 5.0, 1.0, 5.0, 5.0, 5.0], &[3, 3]);
        let g = t(&[1.0, 1.0, 1.0], &[3]);
        let out_value = eval::max(&a, Some(1), &[3]);
        let da = extremum_even_split_vjp(&a, Some(1), &out_value, &g);
        let grad = dense_vec(&da);
        assert_eq!(
            grad,
            vec![
                1.0,
                0.0,
                0.0,
                0.5,
                0.5,
                0.0,
                1.0 / 3.0,
                1.0 / 3.0,
                1.0 / 3.0
            ]
        );
        // 各行内で勾配総量が上流勾配 g[row] と一致する（丸め誤差以内）。
        for row in 0..3 {
            let s: f32 = grad[row * 3..(row + 1) * 3].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "row={row} sum={s}");
        }
    }

    #[test]
    fn extremum_even_split_grad_no_tie_matches_first_match() {
        // タイが無ければ先勝ち（`extremum_first_match_vjp`）と均等分配
        // （`extremum_even_split_vjp`）は bit 一致する（k=1 なら
        // `g/1 == g`）。
        let a = t(&[1.0, 9.0, 3.0], &[3]);
        let g = t(&[2.5], &[]);
        let out_value = eval::max(&a, None, &[]);
        let first = dense_vec(&extremum_first_match_vjp(&a, None, &out_value, &g));
        let even = dense_vec(&extremum_even_split_vjp(&a, None, &out_value, &g));
        assert_eq!(first, even);
    }

    #[test]
    fn extremum_even_split_grad_k_zero_is_all_zero() {
        // `out_value` が入力のどの要素とも `==` 一致しない契約違反
        // ケース（NaN 伝播等の安全側フォールバック相当）は全ゼロ。
        let a = t(&[1.0, 2.0, 3.0], &[3]);
        let bogus_out = t(&[f32::NAN], &[]);
        let g = t(&[5.0], &[]);
        let da = extremum_even_split_vjp(&a, None, &bogus_out, &g);
        let grad = dense_vec(&da);
        assert_eq!(grad, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn extremum_even_split_grad_negative_zero_ties_with_positive_zero() {
        // IEEE `==` は `-0.0 == 0.0` のため両方が一致要素として扱われ、
        // 均等分配される。
        let a = t(&[-0.0, 0.0, -1.0], &[3]);
        let g = t(&[1.0], &[]);
        let out_value = eval::max(&a, None, &[]);
        let da = extremum_even_split_vjp(&a, None, &out_value, &g);
        let grad = dense_vec(&da);
        assert_eq!(grad, vec![0.5, 0.5, 0.0]);
    }

    // --- MseLoss（pred/target 両勾配） ---

    #[test]
    fn mse_loss_grad_mean_matches_numeric() {
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let (dpred, dtarget) = mse_loss_vjp(&pred, &target, &g, Reduction::Mean);
        let num_dpred =
            numeric_grad_unary(&pred, &s, |x| eval::mse_loss(x, &target, Reduction::Mean));
        let num_dtarget =
            numeric_grad_unary(&target, &s, |x| eval::mse_loss(&pred, x, Reduction::Mean));

        assert_grad_close("mse(mean) dPred", &dpred, &num_dpred);
        assert_grad_close("mse(mean) dTarget", &dtarget, &num_dtarget);
    }

    #[test]
    fn mse_loss_grad_sum_matches_numeric() {
        // sum 縮約（#190）。scale が `2/n` ではなく `2` になる分岐を
        // mean と同じ数値微分ハーネスで検証する。
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let (dpred, dtarget) = mse_loss_vjp(&pred, &target, &g, Reduction::Sum);
        let num_dpred =
            numeric_grad_unary(&pred, &s, |x| eval::mse_loss(x, &target, Reduction::Sum));
        let num_dtarget =
            numeric_grad_unary(&target, &s, |x| eval::mse_loss(&pred, x, Reduction::Sum));

        assert_grad_close("mse(sum) dPred", &dpred, &num_dpred);
        assert_grad_close("mse(sum) dTarget", &dtarget, &num_dtarget);
    }

    #[test]
    fn mse_loss_grad_n_zero_is_zero() {
        // numel() == 0 はゼロ除算を避け zeros を返す（ガード条件の
        // 直接検証。中央差分は空テンソルに対して定義できないため
        // 解析式のみで確認する）。mean/sum いずれも同じ早期 return
        // 経路（`n == 0` 分岐）を通るため mean のみ代表して検証する。
        let pred = build_tensor(Vec::new(), &[0]);
        let target = build_tensor(Vec::new(), &[0]);
        let g = t(&[1.0], &[]);
        let (dpred, dtarget) = mse_loss_vjp(&pred, &target, &g, Reduction::Mean);
        assert!(dense_vec(&dpred).is_empty());
        assert!(dense_vec(&dtarget).is_empty());
    }

    // --- CrossEntropyLoss（#191。PyTorch 参照値との突合は
    //     `tests/nn_cross_entropy.rs`、ここでは既存の
    //     `numeric_grad_unary`/`assert_grad_close`〈中央差分〉基盤に
    //     揃えた eval レベルの grad check を行う） ---

    #[test]
    fn cross_entropy_loss_grad_matches_numeric() {
        let logits = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![2i32, 0], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");
        // forward 出力は既に scalar shape [] のため、`s` も scalar
        // （`mse_loss_grad_matches_numeric` と同じ「射影 s がスカラー」
        // パターン）。
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let dlogits = cross_entropy_loss_vjp(&logits, &targets, 1, Reduction::Mean, &g);
        let num_dlogits = numeric_grad_unary(&logits, &s, |x| {
            eval::cross_entropy_loss(x, &targets, 1, Reduction::Mean)
        });

        assert_grad_close("cross_entropy_loss(mean) dLogits", &dlogits, &num_dlogits);
    }

    #[test]
    fn cross_entropy_loss_grad_sum_matches_numeric() {
        let logits = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![2i32, 0], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let dlogits = cross_entropy_loss_vjp(&logits, &targets, 1, Reduction::Sum, &g);
        let num_dlogits = numeric_grad_unary(&logits, &s, |x| {
            eval::cross_entropy_loss(x, &targets, 1, Reduction::Sum)
        });

        assert_grad_close("cross_entropy_loss(sum) dLogits", &dlogits, &num_dlogits);
    }

    // --- NllLoss（input 勾配のみ。イシュー #1738）---

    #[test]
    fn nll_loss_grad_mean_matches_numeric() {
        let input = t(&[-0.1, -2.0, -1.5, -0.3], &[2, 2]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![0i32, 1], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let dinput = nll_loss_vjp(&input, &targets, 1, Reduction::Mean, &g);
        let num_dinput = numeric_grad_unary(&input, &s, |x| {
            eval::nll_loss(x, &targets, 1, Reduction::Mean)
                .expect("test fixture: shape は有限（checked_mul は失敗しない）")
        });

        assert_grad_close("nll_loss(mean) dInput", &dinput, &num_dinput);
    }

    #[test]
    fn nll_loss_grad_sum_matches_numeric() {
        let input = t(&[-0.1, -2.0, -1.5, -0.3], &[2, 2]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![0i32, 1], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let dinput = nll_loss_vjp(&input, &targets, 1, Reduction::Sum, &g);
        let num_dinput = numeric_grad_unary(&input, &s, |x| {
            eval::nll_loss(x, &targets, 1, Reduction::Sum)
                .expect("test fixture: shape は有限（checked_mul は失敗しない）")
        });

        assert_grad_close("nll_loss(sum) dInput", &dinput, &num_dinput);
    }

    /// `log_softmax(x).nll_loss(t) ≡ cross_entropy_loss(x, t)`（forward
    /// 値の等価性。計画 §3「動作確認の錨」）を確認する。`nll_loss` 自身
    /// の `dInput`（`nll_loss_vjp`）は入力が log 確率であることを前提に
    /// ターゲット位置のみへ勾配を流す疎な式であり、`log_softmax` 演算
    /// 自身の VJP（`softmax(x) − onehot(t)` を生む別演算）と合成して
    /// 初めて `cross_entropy_loss_vjp` と一致する連鎖律の結果になる
    /// （`eval.rs`／`grad.rs` レベルでの合成は本テストの対象外——`Var`／
    /// `Tape` を介した完全な合成勾配一致は `tests/nn_nll_kl_div_loss.rs`
    /// で検証する）。ここでは forward 値の等価性のみを直接計算で確認
    /// する。
    #[test]
    fn nll_loss_of_log_softmax_forward_matches_cross_entropy_forward() {
        let logits = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![2i32, 0], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");

        for reduction in [Reduction::Mean, Reduction::Sum] {
            let log_probs = eval::log_softmax_along(&logits, 1);
            let via_nll = eval::nll_loss(&log_probs, &targets, 1, reduction)
                .expect("test fixture: shape は有限（checked_mul は失敗しない）");
            let via_ce = eval::cross_entropy_loss(&logits, &targets, 1, reduction);
            // `log_softmax_along`（シフト→exp→ln 正規化）と
            // `cross_entropy_loss`（log-sum-exp を直接計算）は同じ値を
            // 別の計算経路で求めるため、f32 丸め誤差の範囲でのみ一致する
            // （`assert_grad_close` と同じ絶対誤差許容 `ABS_TOL`。厳密
            // bit 一致は要求しない）。
            let a = dense_vec(&via_nll)[0];
            let b = dense_vec(&via_ce)[0];
            assert!(
                (a - b).abs() <= ABS_TOL,
                "log_softmax(x).nll_loss(t) と cross_entropy_loss(x, t) の forward 値が \
                 reduction={reduction:?} で一致しない: nll={a} ce={b}"
            );
        }
    }

    // --- KlDivLoss（input/target 両勾配。イシュー #1738）---

    #[test]
    fn kl_div_loss_grad_mean_matches_numeric() {
        let input = t(&[-2.0, -0.5, -1.2, -0.1], &[2, 2]);
        let target = t(&[0.2, 0.8, 0.5, 0.5], &[2, 2]);
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let (dinput, dtarget) = kl_div_loss_vjp(
            &input,
            &target,
            KlDivTarget::Probabilities,
            &g,
            Reduction::Mean,
        );
        let num_dinput = numeric_grad_unary(&input, &s, |x| {
            eval::kl_div_loss(x, &target, KlDivTarget::Probabilities, Reduction::Mean)
        });
        let num_dtarget = numeric_grad_unary(&target, &s, |x| {
            eval::kl_div_loss(&input, x, KlDivTarget::Probabilities, Reduction::Mean)
        });

        assert_grad_close("kl_div_loss(mean) dInput", &dinput, &num_dinput);
        assert_grad_close("kl_div_loss(mean) dTarget", &dtarget, &num_dtarget);
    }

    #[test]
    fn kl_div_loss_grad_sum_matches_numeric() {
        let input = t(&[-2.0, -0.5, -1.2, -0.1], &[2, 2]);
        let target = t(&[0.2, 0.8, 0.5, 0.5], &[2, 2]);
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let (dinput, dtarget) = kl_div_loss_vjp(
            &input,
            &target,
            KlDivTarget::Probabilities,
            &g,
            Reduction::Sum,
        );
        let num_dinput = numeric_grad_unary(&input, &s, |x| {
            eval::kl_div_loss(x, &target, KlDivTarget::Probabilities, Reduction::Sum)
        });
        let num_dtarget = numeric_grad_unary(&target, &s, |x| {
            eval::kl_div_loss(&input, x, KlDivTarget::Probabilities, Reduction::Sum)
        });

        assert_grad_close("kl_div_loss(sum) dInput", &dinput, &num_dinput);
        assert_grad_close("kl_div_loss(sum) dTarget", &dtarget, &num_dtarget);
    }

    /// `log_target = true`（`KlDivTarget::LogProbabilities`）の勾配を
    /// 数値微分と突合する（イシュー #1738）。
    #[test]
    fn kl_div_loss_grad_log_target_matches_numeric() {
        let input = t(&[-2.0, -0.5, -1.2, -0.1], &[2, 2]);
        let target = t(&[-1.6, -0.2, -0.7, -0.7], &[2, 2]);
        let s = t(&[3.0], &[]);

        let g = s.clone();
        let (dinput, dtarget) = kl_div_loss_vjp(
            &input,
            &target,
            KlDivTarget::LogProbabilities,
            &g,
            Reduction::Mean,
        );
        let num_dinput = numeric_grad_unary(&input, &s, |x| {
            eval::kl_div_loss(x, &target, KlDivTarget::LogProbabilities, Reduction::Mean)
        });
        let num_dtarget = numeric_grad_unary(&target, &s, |x| {
            eval::kl_div_loss(&input, x, KlDivTarget::LogProbabilities, Reduction::Mean)
        });

        assert_grad_close("kl_div_loss(log_target) dInput", &dinput, &num_dinput);
        assert_grad_close("kl_div_loss(log_target) dTarget", &dtarget, &num_dtarget);
    }

    #[test]
    fn kl_div_loss_grad_n_zero_is_zero() {
        // `numel() == 0` はゼロ除算を避け zeros を返す（`mse_loss_grad_
        // n_zero_is_zero` と同型のガード条件直接検証）。
        let input = build_tensor(Vec::new(), &[0]);
        let target = build_tensor(Vec::new(), &[0]);
        let g = t(&[1.0], &[]);
        let (dinput, dtarget) = kl_div_loss_vjp(
            &input,
            &target,
            KlDivTarget::Probabilities,
            &g,
            Reduction::Mean,
        );
        assert!(dense_vec(&dinput).is_empty());
        assert!(dense_vec(&dtarget).is_empty());
    }

    // --- reduce_to_shape（中間軸縮約。ランク同一で先頭・末尾以外の
    //     軸を broadcast 元へ潰す経路。add/mul の bias broadcast テスト
    //     は末尾軸・スカラーテストは rank 0 のみで、この経路は未カバー
    //     だった） ---

    #[test]
    fn reduce_to_shape_middle_axis_matches_numeric() {
        // g: [2,4,3] を target_shape [2,1,3]（中間軸 dim=1 が size 1）
        // へ縮約する。add(a, b) の b 側勾配として同じ経路を通す
        // （a: [2,4,3]、b: [2,1,3] からの broadcast）。
        let a = t(
            &[
                1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 1.5, -0.5, 2.5, -1.5, 0.5, -2.5, 3.0, -1.0, 0.5,
                -0.5, 1.0, -1.5, 2.0, -2.0, 0.5, -0.5, 1.5, -1.0,
            ],
            &[2, 4, 3],
        );
        let b = t(&[0.5, -1.0, 2.0, 1.0, -0.5, 1.5], &[2, 1, 3]);
        let s = t(
            &[
                1.0, -1.0, 2.0, 0.5, 1.0, -0.5, 2.0, -2.0, 0.5, -0.5, 1.5, -1.0, 0.2, -0.2, 0.4,
                0.1, 0.2, -0.1, 0.4, -0.4, 0.1, -0.1, 0.3, -0.2,
            ],
            &[2, 4, 3],
        );

        let db = reduce_to_shape(&s, b.shape());
        let num_db = numeric_grad_unary(&b, &s, |x| eval::add(&a, x));

        assert_grad_close("reduce_to_shape(middle axis) dB", &db, &num_db);
    }

    // --- reduce_bias_grad ---

    /// `reduce_bias_grad` が「軸 0（行）方向の bias 縮約」用の f64 経路
    /// （`eval::reduce_bias_grad_rows`）を、**軸 1（列）方向の broadcast bias**
    /// （`target_shape` の末尾次元が `g` の列数と一致しない形状。例: `g: [2, 2]` に
    /// 対する `target_shape: [2, 1]`）へ誤って適用しないことを確認する回帰テスト。
    /// `[2, 1]` は総要素数が `2` で `g` の列数と偶然一致するため、総要素数のみで
    /// 判定すると誤って行縮約の f64 経路へ分岐する。
    #[test]
    fn reduce_bias_grad_does_not_misapply_row_reduction_to_column_broadcast_bias() {
        // g = [[1, 2], [3, 4]]（行優先）。target_shape = [2, 1] は
        // 各行の bias 値が 2 列へ複製される broadcast（軸 1 縮約）。
        // 正しい勾配は行ごとの和: row0 = 1+2=3・row1 = 3+4=7。
        // 行縮約（列ごとの和 col0=1+3=4・col1=2+4=6）を誤って適用すると
        // 全く異なる値になる。
        let g = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let got = reduce_bias_grad(&g, &[2, 1]);
        let expected = reduce_to_shape(&g, &[2, 1]);

        assert_eq!(got.shape(), &[2, 1]);
        assert_eq!(
            got.contiguous().as_slice().unwrap(),
            expected.contiguous().as_slice().unwrap(),
            "reduce_bias_grad は軸 1 縮約（[2, 1]）には reduce_to_shape をそのまま使う              はず（f64 行縮約経路を誤適用してはいけない）"
        );
        assert_eq!(
            got.contiguous().as_slice().unwrap(),
            &[3.0f32, 7.0],
            "軸 1 縮約の正しい値（行ごとの和）と一致するはず"
        );
    }

    /// 対照: 軸 0（行）方向の標準的な bias 縮約（`target_shape` の末尾
    /// 次元が `g` の列数と一致し、それより前の次元がすべて `1`）は
    /// 引き続き `eval::reduce_bias_grad_rows`（f64 経路）へ委譲される
    /// ことを、`[n]`・`[1, n]` の両形状で確認する（値は
    /// `reduce_to_shape`〈こちらは `f32` 逐次和〉と一致する範囲——
    /// 相殺による桁落ちがない入力なので両経路の値自体は一致するが、
    /// 経路選択の正しさを shape 網羅で確認する意図）。
    #[test]
    fn reduce_bias_grad_applies_row_reduction_for_rank1_and_leading_one_targets() {
        let g = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let got_rank1 = reduce_bias_grad(&g, &[2]);
        assert_eq!(got_rank1.shape(), &[2]);
        assert_eq!(
            got_rank1.contiguous().as_slice().unwrap(),
            &[4.0f32, 6.0],
            "target_shape=[2] は列ごとの和（col0=1+3=4・col1=2+4=6）のはず"
        );

        let got_leading_one = reduce_bias_grad(&g, &[1, 2]);
        assert_eq!(got_leading_one.shape(), &[1, 2]);
        assert_eq!(
            got_leading_one.contiguous().as_slice().unwrap(),
            &[4.0f32, 6.0],
            "target_shape=[1, 2] も同じ列ごとの和になるはず（先頭次元 1 個の reshape）"
        );
    }

    // --- vjp() ディスパッチの疎通確認（#18 との継ぎ目契約） ---
    //
    // MatMul 以外の 8 演算（Add/Mul/Relu/Exp/Tanh/Sum/Max/MseLoss）も
    // vjp() 経由で疎通を確認する。
    // 各 match アームの配線
    // （`nodes[a.0]`/`nodes[b.0]` の対応順序）を通しで検証するため、
    // 全 9 演算（Leaf を除く）を vjp() 経由でテストする。Sigmoid
    // （TASK-9.1b・#92）追加により対象は 10 演算に拡大。
    // CrossEntropyLoss（#191）追加により対象は 11 演算に拡大
    // （Add/Mul/Relu/Exp/Tanh/Sigmoid/Sum/Max/MseLoss/MatMul/
    // CrossEntropyLoss）。

    fn leaf_node(value: Tensor<f32>) -> TapeNode {
        // `TapeNode`（TASK-12.1d・#164）は `shape` を独立フィールドとして
        // 持ち、`value` は `OnceCell` になった。テスト用の葉ノードは
        // 常に実体化済み（`OnceCell::from`）として構築する。
        let shape = value.shape().to_vec();
        TapeNode {
            op: Op::Leaf,
            shape,
            value: std::cell::OnceCell::from(value),
            lazy_chain_size: 0,
            recompute: false,
            recompute_failed: std::cell::Cell::new(false),
            requires_grad: true,
            fp32_strict: false,
            low_precision: false,
            no_create_graph: false,
            ticket: None,
        }
    }

    /// `vjp()` の第 5 引数（`ops: &dyn BackendOps`）用テストフィクスチャ。
    /// 本モジュールのテストはすべて `leaf_node` で葉ノード（常に実体化
    /// 済み）のみを組み立てるため `materialize_fallible` は早期リターン
    /// し、`ops` の実体は使われない（`crate::test_support::TestOps` を
    /// 形式的に渡すのみ）。
    fn test_ops() -> crate::test_support::TestOps {
        crate::test_support::TestOps
    }

    #[test]
    fn vjp_dispatch_matmul_returns_both_inputs() {
        let a = t(&[1.0, 2.0, -1.0, 0.5, 3.0, -2.0], &[2, 3]);
        let b = t(&[0.5, -1.0, 2.0, 1.0, -0.5, 1.5], &[3, 2]);
        let out_value = eval::matmul(&a, &b);
        let (expected_da, expected_db) =
            matmul_vjp(&test_ops(), &a, &b, &t(&[1.0, -0.5, 0.3, 2.0], &[2, 2])).unwrap();
        let nodes = vec![leaf_node(a), leaf_node(b)];
        let op = Op::MatMul(NodeId(0), NodeId(1));
        let g = t(&[1.0, -0.5, 0.3, 2.0], &[2, 2]);

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected_da));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&expected_db));
    }

    #[test]
    fn vjp_dispatch_add_returns_both_inputs_in_order() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);
        let g = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);
        let out_value = eval::add(&a, &b);
        let nodes = vec![leaf_node(a), leaf_node(b)];
        let op = Op::Add(NodeId(0), NodeId(1));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&g));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&g));
    }

    #[test]
    fn vjp_dispatch_mul_returns_both_inputs_in_order() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let b = t(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);
        let g = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);
        let out_value = eval::mul(&a, &b);
        let nodes = vec![leaf_node(a.clone()), leaf_node(b.clone())];
        let op = Op::Mul(NodeId(0), NodeId(1));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&eval::mul(&g, &b)));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&eval::mul(&g, &a)));
    }

    #[test]
    fn vjp_dispatch_relu_returns_single_input() {
        let a = t(&[2.0, -3.0, 0.5, -0.02], &[2, 2]);
        let g = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);
        let out_value = eval::relu(&a);
        let nodes = vec![leaf_node(a.clone())];
        let op = Op::Relu(NodeId(0));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(
            dense_vec(&grads[0].1),
            dense_vec(&elementwise_mul_mask(&g, &a, |v| v > 0.0))
        );
    }

    #[test]
    fn vjp_dispatch_exp_returns_single_input() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let g = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);
        let out_value = eval::exp(&a);
        let nodes = vec![leaf_node(a)];
        let op = Op::Exp(NodeId(0));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(
            dense_vec(&grads[0].1),
            dense_vec(&eval::mul(&g, &out_value))
        );
    }

    #[test]
    fn vjp_dispatch_tanh_returns_single_input() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let g = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);
        let out_value = eval::tanh(&a);
        let nodes = vec![leaf_node(a)];
        let op = Op::Tanh(NodeId(0));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = eval::mul(&g, &tanh_grad_factor(&out_value));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_sigmoid_returns_single_input() {
        let a = t(&[0.5, -1.0, 1.5, -0.3], &[2, 2]);
        let g = t(&[1.0, -1.0, 0.5, 2.0], &[2, 2]);
        let out_value = eval::sigmoid(&a);
        let nodes = vec![leaf_node(a)];
        let op = Op::Sigmoid(NodeId(0));

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = eval::mul(&g, &sigmoid_grad_factor(&out_value));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_sum_returns_single_input() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let g = t(&[1.0, -1.0, 2.0], &[3]);
        let out_value = eval::sum(&a, Some(0), &[3]);
        let nodes = vec![leaf_node(a)];
        let op = Op::Sum {
            input: NodeId(0),
            dim: Some(0),
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = unreduce_broadcast(&g, &[2, 3], Some(0));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_max_returns_single_input() {
        let a = t(&[1.0, -2.0, 5.0, 0.5, -1.0, 2.0], &[2, 3]);
        let g = t(&[1.0, -1.0, 2.0], &[3]);
        let out_value = eval::max(&a, Some(0), &[3]);
        let nodes = vec![leaf_node(a.clone())];
        let op = Op::Max {
            input: NodeId(0),
            dim: Some(0),
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = max_vjp(&a, Some(0), &out_value, &g);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_mse_loss_mean_returns_both_inputs_in_order() {
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let g = t(&[3.0], &[]);
        let out_value = eval::mse_loss(&pred, &target, Reduction::Mean);
        let nodes = vec![leaf_node(pred.clone()), leaf_node(target.clone())];
        let op = Op::MseLoss {
            pred: NodeId(0),
            target: NodeId(1),
            reduction: Reduction::Mean,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        let (expected_dpred, expected_dtarget) = mse_loss_vjp(&pred, &target, &g, Reduction::Mean);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected_dpred));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&expected_dtarget));
    }

    #[test]
    fn vjp_dispatch_mse_loss_sum_returns_both_inputs_in_order() {
        // sum 縮約（#190）でも `Op::MseLoss` ディスパッチが reduction を
        // 正しく `mse_loss_vjp` へ引き渡すことを確認する。
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let g = t(&[3.0], &[]);
        let out_value = eval::mse_loss(&pred, &target, Reduction::Sum);
        let nodes = vec![leaf_node(pred.clone()), leaf_node(target.clone())];
        let op = Op::MseLoss {
            pred: NodeId(0),
            target: NodeId(1),
            reduction: Reduction::Sum,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        let (expected_dpred, expected_dtarget) = mse_loss_vjp(&pred, &target, &g, Reduction::Sum);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected_dpred));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&expected_dtarget));
    }

    #[test]
    fn vjp_dispatch_huber_loss_mean_returns_both_inputs_in_order() {
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let g = t(&[3.0], &[]);
        let out_value = eval::huber_loss(&pred, &target, HuberKind::Huber, 1.0, Reduction::Mean);
        let nodes = vec![leaf_node(pred.clone()), leaf_node(target.clone())];
        let op = Op::HuberLoss {
            pred: NodeId(0),
            target: NodeId(1),
            kind: HuberKind::Huber,
            delta: 1.0,
            reduction: Reduction::Mean,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        let (expected_dpred, expected_dtarget) =
            huber_loss_vjp(&pred, &target, &g, HuberKind::Huber, 1.0, Reduction::Mean);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected_dpred));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&expected_dtarget));
    }

    #[test]
    fn vjp_dispatch_huber_loss_sum_returns_both_inputs_in_order() {
        // sum 縮約（イシュー #1739）でも `Op::HuberLoss` ディスパッチが
        // reduction を正しく `huber_loss_vjp` へ引き渡すことを確認する
        // （`vjp_dispatch_mse_loss_sum_returns_both_inputs_in_order` と
        // 同型）。`SmoothL1` kind で異なる `delta` も併せて検証する。
        let pred = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let target = t(&[0.5, -1.0, 2.5, 1.0], &[2, 2]);
        let g = t(&[3.0], &[]);
        let out_value = eval::huber_loss(&pred, &target, HuberKind::SmoothL1, 2.0, Reduction::Sum);
        let nodes = vec![leaf_node(pred.clone()), leaf_node(target.clone())];
        let op = Op::HuberLoss {
            pred: NodeId(0),
            target: NodeId(1),
            kind: HuberKind::SmoothL1,
            delta: 2.0,
            reduction: Reduction::Sum,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        let (expected_dpred, expected_dtarget) =
            huber_loss_vjp(&pred, &target, &g, HuberKind::SmoothL1, 2.0, Reduction::Sum);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected_dpred));
        assert_eq!(dense_vec(&grads[1].1), dense_vec(&expected_dtarget));
    }

    #[test]
    fn huber_loss_grad_n_zero_is_zero() {
        // `n == 0`（空テンソル）は mean・sum ともゼロ除算を避け zeros を
        // 返す（`mse_loss_vjp` の同種契約と同型。イシュー #1739）。
        let pred = t(&[], &[0]);
        let target = t(&[], &[0]);
        let g = t(&[1.0], &[]);
        let (dpred, dtarget) =
            huber_loss_vjp(&pred, &target, &g, HuberKind::Huber, 1.0, Reduction::Mean);
        assert_eq!(dense_vec(&dpred), Vec::<f32>::new());
        assert_eq!(dense_vec(&dtarget), Vec::<f32>::new());
    }

    /// `pred`／`target` の一方が NaN のとき、forward（`eval::huber_loss` の `else`
    /// 分岐は `NaN − 0.5·delta = NaN`）と backward（`eval::huber_elem_grad`）で
    /// NaN 伝播の有無が食い違わないことを確認する（`abs_d < delta` は NaN 比較で
    /// 常に false のため、明示チェックなしでは backward が `copysign` 系の有限値
    /// 〈±1／±delta〉を返してしまう）。
    #[test]
    fn huber_loss_grad_propagates_nan() {
        let pred = t(&[f32::NAN], &[1]);
        let target = t(&[0.0], &[1]);
        let g = t(&[1.0], &[]);
        for kind in [HuberKind::Huber, HuberKind::SmoothL1] {
            for reduction in [Reduction::Mean, Reduction::Sum] {
                let (dpred, dtarget) = huber_loss_vjp(&pred, &target, &g, kind, 1.0, reduction);
                assert!(
                    dense_vec(&dpred)[0].is_nan(),
                    "kind={kind:?} reduction={reduction:?}: dPred は NaN を伝播すべき"
                );
                assert!(
                    dense_vec(&dtarget)[0].is_nan(),
                    "kind={kind:?} reduction={reduction:?}: dTarget は NaN を伝播すべき"
                );
            }
        }
    }

    /// Huber／SmoothL1 の解析的 VJP（`huber_loss_vjp`）を中央差分
    /// （`numeric_grad_unary`）と突合する（イシュー #1739）。損失は
    /// `d = pred − target` のみの区分関数（`eval::huber_elem_loss`）で
    /// `C¹`（連続微分可能）だが `C²` ではないため、標本点は折れ点
    /// `|d| == delta` から中央差分の刻み幅 `H` の数倍以上離した値を
    /// 選ぶ（`pred`/`target` 双方に負の差分・delta≠1 のケースを含む）。
    #[test]
    fn huber_loss_grad_matches_numeric() {
        let pred = t(&[1.5, -3.0, 0.25, -0.8, 2.2, 0.0], &[6]);
        let target = t(&[0.0, 0.0, 0.0, 0.3, -1.0, 0.0], &[6]);
        let s = t(&[1.0], &[]); // スカラー出力への射影は恒等（係数 1）。

        for kind in [HuberKind::Huber, HuberKind::SmoothL1] {
            for delta in [0.5f32, 1.0, 2.0] {
                for reduction in [Reduction::Mean, Reduction::Sum] {
                    let analytic_pred = numeric_grad_unary(&pred, &s, |x| {
                        eval::huber_loss(x, &target, kind, delta, reduction)
                    });
                    let analytic_target = numeric_grad_unary(&target, &s, |x| {
                        eval::huber_loss(&pred, x, kind, delta, reduction)
                    });
                    let (dpred, dtarget) =
                        huber_loss_vjp(&pred, &target, &s, kind, delta, reduction);
                    assert_grad_close(
                        &format!("huber_loss({kind:?}, delta={delta}, {reduction:?}) dPred"),
                        &dpred,
                        &analytic_pred,
                    );
                    assert_grad_close(
                        &format!("huber_loss({kind:?}, delta={delta}, {reduction:?}) dTarget"),
                        &dtarget,
                        &analytic_target,
                    );
                }
            }
        }
    }

    #[test]
    fn vjp_dispatch_cross_entropy_loss_returns_single_input() {
        // `targets` は非追跡（`NodeId` を持たない Op payload）のため、
        // `MseLoss`（pred/target 2 系統）とは異なり寄与は `logits` の
        // 1 系統のみ（`grads.len() == 1`）であることが配線検証の要点
        // （`tape::Op::CrossEntropyLoss` doc 参照）。
        let logits = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let targets = fandhe_ai_tensor_core::Tensor::new(vec![2i32, 0], &[2])
            .expect("test fixture: shape とデータ長は事前に一致させている");
        let g = t(&[3.0], &[]);
        let out_value = eval::cross_entropy_loss(&logits, &targets, 1, Reduction::Mean);
        let nodes = vec![leaf_node(logits.clone())];
        let op = Op::CrossEntropyLoss {
            logits: NodeId(0),
            targets: targets.clone(),
            class_dim: 1,
            reduction: Reduction::Mean,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = cross_entropy_loss_vjp(&logits, &targets, 1, Reduction::Mean, &g);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    // --- RmsNorm / LayerNorm（イシュー #1596） ---

    #[test]
    fn rmsnorm_grad_matches_numeric_no_weight() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);
        let eps = 1e-5f32;
        let (rows, hidden) = row_norm_layout(&[2, 3]).unwrap();

        let x_slice = dense_vec(&x);
        let s_slice = dense_vec(&s);
        let (da, dw) = rmsnorm_vjp_rows(&x_slice, None, eps, rows, hidden, &s_slice);
        assert!(dw.is_none());
        let da = build_tensor(da, &[2, 3]);

        let num_da =
            numeric_grad_unary(&x, &s, |xt| eval::rmsnorm_rows(xt, None, eps, rows, hidden));
        assert_grad_close("rmsnorm dx (no weight)", &da, &num_da);
    }

    #[test]
    fn rmsnorm_grad_matches_numeric_with_weight() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let w = t(&[2.0, -1.0, 0.5], &[3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);
        let eps = 1e-5f32;
        let (rows, hidden) = row_norm_layout(&[2, 3]).unwrap();

        let x_slice = dense_vec(&x);
        let w_slice = dense_vec(&w);
        let s_slice = dense_vec(&s);
        let (da, dw) = rmsnorm_vjp_rows(&x_slice, Some(&w_slice), eps, rows, hidden, &s_slice);
        let da = build_tensor(da, &[2, 3]);
        let dw = build_tensor(dw.expect("weight present"), &[3]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::rmsnorm_rows(xt, Some(&w_slice), eps, rows, hidden)
        });
        assert_grad_close("rmsnorm dx (weighted)", &da, &num_da);

        let num_dw = numeric_grad_unary(&w, &s, |wt| {
            eval::rmsnorm_rows(&x, Some(&dense_vec(wt)), eps, rows, hidden)
        });
        assert_grad_close("rmsnorm dw", &dw, &num_dw);
    }

    /// 回帰テスト（Linux 実行可能。CUDA 実機不要）。`kernels_norm_backward.rs`
    /// （レーンストライド＋butterfly 縮約）と、この `rmsnorm_vjp_rows`
    /// （`eval::warp_reduce_f64` 経由）が同一の `dot`（相殺入力での符号付き項の
    /// 行内総和）を計算することを、具体的な相殺入力で直接検証する。
    ///
    /// `x = [1.0; 32]`・`eps = 0.0`（`rstd = 1.0`）・`w = None`・
    /// `dy = [1e20, 1.0, -1e20, 0.0, ...]`。単純な先頭からの逐次和では
    /// `dot_acc` が厳密に `0.0`（`1e20` は `f64` の丸めで `1.0` を吸収
    /// し、直後の `-1e20` で完全に相殺する）になるが、32 レーンの
    /// butterfly 縮約（offset 16→1）ではペアリング順序が異なるため
    /// `dot = 1.0` になる（`dy[0]=1e20` と `dy[2]=-1e20` が
    /// offset=2 の段で先に相殺し、`dy[1]=1.0` だけが生き残る）。
    /// 逐次和なら `dx[1] == 1.0`（`dxhat` そのまま）・`dx[3] == 0.0` になるところ、
    /// butterfly 縮約では `mean_dot = 1.0/32 = 0.03125` が伝播し
    /// `dx[1] == 0.96875`・`dx[3] == -0.03125` になる。これは `f32` で厳密に表現可能な
    /// 値であり `assert_eq!` で bit 一致を検証できる。
    #[test]
    fn rmsnorm_grad_dot_reduction_matches_gpu_butterfly_order_on_cancelling_input() {
        let hidden = 32usize;
        let x = vec![1.0f32; hidden];
        let eps = 0.0f32;
        let mut dy = vec![0.0f32; hidden];
        dy[0] = 1e20;
        dy[1] = 1.0;
        dy[2] = -1e20;

        let (dx, dw) = rmsnorm_vjp_rows(&x, None, eps, 1, hidden, &dy);
        assert!(dw.is_none());

        assert_eq!(
            dx[1], 0.96875f32,
            "dx[1] は butterfly 縮約の dot=1.0 を反映するはず"
        );
        for (i, &v) in dx.iter().enumerate().skip(3) {
            assert_eq!(
                v, -0.03125f32,
                "dx[{i}] は butterfly 縮約の dot=1.0 を反映するはず"
            );
        }
    }

    #[test]
    fn layer_norm_grad_matches_numeric_no_affine() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);
        let eps = 1e-5f32;
        let (rows, hidden) = row_norm_layout(&[2, 3]).unwrap();

        let x_slice = dense_vec(&x);
        let s_slice = dense_vec(&s);
        let (da, dw, db) =
            layer_norm_vjp_rows(&x_slice, None, false, eps, rows, hidden, &s_slice).unwrap();
        assert!(dw.is_none());
        assert!(db.is_none());
        let da = build_tensor(da, &[2, 3]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::layer_norm_rows(xt, None, None, eps, rows, hidden)
        });
        assert_grad_close("layer_norm dx (no affine)", &da, &num_da);
    }

    #[test]
    fn layer_norm_grad_matches_numeric_with_weight_and_bias() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let w = t(&[2.0, -1.0, 0.5], &[3]);
        let b = t(&[0.1, -0.2, 0.3], &[3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);
        let eps = 1e-5f32;
        let (rows, hidden) = row_norm_layout(&[2, 3]).unwrap();

        let x_slice = dense_vec(&x);
        let w_slice = dense_vec(&w);
        let s_slice = dense_vec(&s);
        let (da, dw, db) =
            layer_norm_vjp_rows(&x_slice, Some(&w_slice), true, eps, rows, hidden, &s_slice)
                .unwrap();
        let da = build_tensor(da, &[2, 3]);
        let dw = build_tensor(dw.expect("weight present"), &[3]);
        let db = build_tensor(db.expect("bias present"), &[3]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::layer_norm_rows(xt, Some(&w_slice), Some(&dense_vec(&b)), eps, rows, hidden)
        });
        assert_grad_close("layer_norm dx (affine)", &da, &num_da);

        let num_dw = numeric_grad_unary(&w, &s, |wt| {
            eval::layer_norm_rows(
                &x,
                Some(&dense_vec(wt)),
                Some(&dense_vec(&b)),
                eps,
                rows,
                hidden,
            )
        });
        assert_grad_close("layer_norm dw", &dw, &num_dw);

        let num_db = numeric_grad_unary(&b, &s, |bt| {
            eval::layer_norm_rows(&x, Some(&w_slice), Some(&dense_vec(bt)), eps, rows, hidden)
        });
        assert_grad_close("layer_norm db", &db, &num_db);
    }

    /// 回帰テスト（Linux 実行可能。CUDA 実機不要）。`kernels_norm_backward.rs::
    /// layer_norm_bwd_dx_f32` の `sum_dxhat`（相殺入力での符号付き項の行内総和）と、
    /// この `layer_norm_vjp_rows`（`eval::warp_reduce_f64` 経由）が同一の値を
    /// 計算することを、具体的な相殺入力で直接検証する。
    ///
    /// `x = [0.0; 32]`・`eps = 1.0`（`mean = 0`・`var = 0`・`rstd = 1`
    /// より `xhat = 0` を全要素で恒等に満たす）・`w = None`・
    /// `has_bias = false`・`dy = [1e20, 1.0, -1e20, 0.0, ...]`。単純な
    /// 先頭からの逐次和では `sum_dxhat` が厳密に `0.0` になるが、32
    /// レーンの butterfly 縮約では `1.0` になる（`rmsnorm_grad_dot_
    /// reduction_matches_gpu_butterfly_order_on_cancelling_input` と
    /// 同じペアリング順序）。`xhat = 0` のため `dot_acc` は経路に依らず
    /// `0.0`（`mean_dot = 0`）だが、`mean_dxhat` の違いがそのまま
    /// `dx[i] = rstd * (dxhat_i - mean_dxhat - 0) = dy[i] - mean_dxhat`
    /// へ伝播する。逐次和なら `dx[1] == 1.0`・`dx[3] == 0.0` になるところ、butterfly
    /// 縮約では `mean_dxhat = 1.0/32 = 0.03125` により `dx[1] == 0.96875`・
    /// `dx[3] == -0.03125` になる（`f32` で厳密に表現可能）。
    #[test]
    fn layer_norm_grad_sum_dxhat_reduction_matches_gpu_butterfly_order_on_cancelling_input() {
        let hidden = 32usize;
        let x = vec![0.0f32; hidden];
        let eps = 1.0f32;
        let mut dy = vec![0.0f32; hidden];
        dy[0] = 1e20;
        dy[1] = 1.0;
        dy[2] = -1e20;

        let (dx, dw, db) = layer_norm_vjp_rows(&x, None, false, eps, 1, hidden, &dy).unwrap();
        assert!(dw.is_none());
        assert!(db.is_none());

        assert_eq!(
            dx[1], 0.96875f32,
            "dx[1] は butterfly 縮約の sum_dxhat=1.0 を反映するはず"
        );
        for (i, &v) in dx.iter().enumerate().skip(3) {
            assert_eq!(
                v, -0.03125f32,
                "dx[{i}] は butterfly 縮約の sum_dxhat=1.0 を反映するはず"
            );
        }
    }

    #[test]
    fn vjp_dispatch_rms_norm_returns_input_and_weight() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let w = t(&[1.0, 1.0, 1.0, 1.0], &[4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::rmsnorm_rows(&x, Some(&dense_vec(&w)), eps, 1, 4);
        let nodes = vec![leaf_node(x.clone()), leaf_node(w.clone())];
        let op = Op::RmsNorm {
            input: NodeId(0),
            weight: Some(NodeId(1)),
            eps,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
    }

    #[test]
    fn vjp_dispatch_layer_norm_returns_input_weight_bias() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let w = t(&[1.0, 1.0, 1.0, 1.0], &[4]);
        let b = t(&[0.0, 0.0, 0.0, 0.0], &[4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value =
            eval::layer_norm_rows(&x, Some(&dense_vec(&w)), Some(&dense_vec(&b)), eps, 1, 4);
        let nodes = vec![
            leaf_node(x.clone()),
            leaf_node(w.clone()),
            leaf_node(b.clone()),
        ];
        let op = Op::LayerNorm {
            input: NodeId(0),
            weight: Some(NodeId(1)),
            bias: Some(NodeId(2)),
            eps,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 3);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        assert_eq!(grads[2].0, NodeId(2));
    }

    /// イシュー #1950: `BackendOps::rmsnorm_backward`／`layer_norm_backward`
    /// を優先し `Unsupported` のときのみホスト参照実装（`rmsnorm_vjp_rows`／
    /// `layer_norm_vjp_rows`）へフォールバックする `grad::vjp` の分岐挙動を
    /// 検証するモック（CUDA 等の融合 backward カーネルをスタブ化する）。
    /// `device`／`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` は
    /// 本テストの経路では呼ばれないため `unreachable!` とする。
    enum NormBackwardBehavior {
        /// 常に `Unsupported`（ホスト参照実装へフォールバックする経路）。
        Unsupported,
        /// 固定値を返す（フォールバックを使わず、この値がそのまま
        /// contributions に載ることを確認する経路）。
        Fixed {
            dx: Vec<f32>,
            dw: Option<Vec<f32>>,
            db: Option<Vec<f32>>,
        },
        /// `dx` の shape が入力と食い違う不正値を返す（fail-closed 拒否を
        /// 確認する経路）。
        WrongDxShape,
        /// `KernelLaunchFailed` を返す（`Unsupported` 以外は伝播すること
        /// を確認する経路）。
        OtherError,
    }

    struct NormBackwardMockOps(NormBackwardBehavior);

    impl BackendOps for NormBackwardMockOps {
        fn device(&self) -> fandhe_ai_tensor_core::Device {
            fandhe_ai_tensor_core::Device::Cpu
        }
        fn gemm(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::gemm はイシュー #1950 テストでは使わない")
        }
        fn add(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::add はイシュー #1950 テストでは使わない")
        }
        fn mul(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::mul はイシュー #1950 テストでは使わない")
        }
        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::relu はイシュー #1950 テストでは使わない")
        }
        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::exp はイシュー #1950 テストでは使わない")
        }
        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::tanh はイシュー #1950 テストでは使わない")
        }
        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::sum はイシュー #1950 テストでは使わない")
        }
        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("NormBackwardMockOps::max はイシュー #1950 テストでは使わない")
        }
        fn rmsnorm_backward(
            &self,
            x: &Tensor<f32>,
            _weight: Option<&Tensor<f32>>,
            _dy: &Tensor<f32>,
            _eps: f32,
        ) -> Result<(Tensor<f32>, Option<Tensor<f32>>), BackendError> {
            match &self.0 {
                NormBackwardBehavior::Unsupported => Err(BackendError::Unsupported("stub".into())),
                NormBackwardBehavior::Fixed { dx, dw, .. } => Ok((
                    build_tensor(dx.clone(), x.shape()),
                    dw.clone().map(|v| build_tensor(v, &[v_len(dw)])),
                )),
                NormBackwardBehavior::WrongDxShape => {
                    Ok((build_tensor(vec![0.0f32; 1], &[1]), None))
                }
                NormBackwardBehavior::OtherError => Err(BackendError::KernelLaunchFailed(
                    "stub launch failure".into(),
                )),
            }
        }
        fn layer_norm_backward(
            &self,
            x: &Tensor<f32>,
            _weight: Option<&Tensor<f32>>,
            _has_bias: bool,
            _dy: &Tensor<f32>,
            _eps: f32,
        ) -> Result<(Tensor<f32>, Option<Tensor<f32>>, Option<Tensor<f32>>), BackendError> {
            match &self.0 {
                NormBackwardBehavior::Unsupported => Err(BackendError::Unsupported("stub".into())),
                NormBackwardBehavior::Fixed { dx, dw, db } => Ok((
                    build_tensor(dx.clone(), x.shape()),
                    dw.clone().map(|v| build_tensor(v, &[v_len(dw)])),
                    db.clone().map(|v| build_tensor(v, &[v_len(db)])),
                )),
                NormBackwardBehavior::WrongDxShape => {
                    Ok((build_tensor(vec![0.0f32; 1], &[1]), None, None))
                }
                NormBackwardBehavior::OtherError => Err(BackendError::KernelLaunchFailed(
                    "stub launch failure".into(),
                )),
            }
        }
    }

    /// `Option<Vec<f32>>` の長さを取り出す（`NormBackwardMockOps` の
    /// `Fixed` 分岐専用の小道具。`dw`/`db` はテストが必ず正しい
    /// `hidden` 長で組み立てるため `unwrap` する）。
    fn v_len(v: &Option<Vec<f32>>) -> usize {
        v.as_ref().map(|v| v.len()).unwrap_or(0)
    }

    #[test]
    fn rmsnorm_backward_unsupported_falls_back_to_host_reference() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::rmsnorm_rows(&x, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::RmsNorm {
            input: NodeId(0),
            weight: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::Unsupported);

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let expected = {
            let x_slice = dense_vec(&x);
            let dy_slice = dense_vec(&g);
            let (dx, _dw) = rmsnorm_vjp_rows(&x_slice, None, eps, 1, 4, &dy_slice);
            dx
        };
        assert_eq!(dense_vec(&grads[0].1), expected);
    }

    #[test]
    fn rmsnorm_backward_ok_bypasses_host_reference() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::rmsnorm_rows(&x, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::RmsNorm {
            input: NodeId(0),
            weight: None,
            eps,
        };
        let fixed_dx = vec![9.0, 8.0, 7.0, 6.0];
        let ops = NormBackwardMockOps(NormBackwardBehavior::Fixed {
            dx: fixed_dx.clone(),
            dw: None,
            db: None,
        });

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        assert_eq!(dense_vec(&grads[0].1), fixed_dx);
    }

    #[test]
    fn rmsnorm_backward_wrong_shape_is_rejected() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::rmsnorm_rows(&x, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::RmsNorm {
            input: NodeId(0),
            weight: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::WrongDxShape);

        let err = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn rmsnorm_backward_other_error_propagates() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::rmsnorm_rows(&x, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::RmsNorm {
            input: NodeId(0),
            weight: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::OtherError);

        let err = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::KernelLaunchFailed(_))
        ));
    }

    #[test]
    fn layer_norm_backward_unsupported_falls_back_to_host_reference() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::layer_norm_rows(&x, None, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::LayerNorm {
            input: NodeId(0),
            weight: None,
            bias: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::Unsupported);

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let expected = {
            let x_slice = dense_vec(&x);
            let dy_slice = dense_vec(&g);
            let (dx, _dw, _db) =
                layer_norm_vjp_rows(&x_slice, None, false, eps, 1, 4, &dy_slice).unwrap();
            dx
        };
        assert_eq!(dense_vec(&grads[0].1), expected);
    }

    #[test]
    fn layer_norm_backward_ok_bypasses_host_reference() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let w = t(&[1.0, 1.0, 1.0, 1.0], &[4]);
        let b = t(&[0.0, 0.0, 0.0, 0.0], &[4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value =
            eval::layer_norm_rows(&x, Some(&dense_vec(&w)), Some(&dense_vec(&b)), eps, 1, 4);
        let nodes = vec![
            leaf_node(x.clone()),
            leaf_node(w.clone()),
            leaf_node(b.clone()),
        ];
        let op = Op::LayerNorm {
            input: NodeId(0),
            weight: Some(NodeId(1)),
            bias: Some(NodeId(2)),
            eps,
        };
        let fixed_dx = vec![9.0, 8.0, 7.0, 6.0];
        let fixed_dw = vec![1.0, 2.0, 3.0, 4.0];
        let fixed_db = vec![0.1, 0.2, 0.3, 0.4];
        let ops = NormBackwardMockOps(NormBackwardBehavior::Fixed {
            dx: fixed_dx.clone(),
            dw: Some(fixed_dw.clone()),
            db: Some(fixed_db.clone()),
        });

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        assert_eq!(dense_vec(&grads[0].1), fixed_dx);
        assert_eq!(dense_vec(&grads[1].1), fixed_dw);
        assert_eq!(dense_vec(&grads[2].1), fixed_db);
    }

    #[test]
    fn layer_norm_backward_wrong_shape_is_rejected() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::layer_norm_rows(&x, None, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::LayerNorm {
            input: NodeId(0),
            weight: None,
            bias: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::WrongDxShape);

        let err = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn layer_norm_backward_other_error_propagates() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[1, 4]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[1, 4]);
        let eps = 1e-5f32;
        let out_value = eval::layer_norm_rows(&x, None, None, eps, 1, 4);
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::LayerNorm {
            input: NodeId(0),
            weight: None,
            bias: None,
            eps,
        };
        let ops = NormBackwardMockOps(NormBackwardBehavior::OtherError);

        let err = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &ops,
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::KernelLaunchFailed(_))
        ));
    }

    // --- BatchNorm（イシュー #1732・親 #1608） ---

    #[test]
    fn batch_norm_train_grad_matches_numeric_no_affine() {
        // [n=2, c=2, spatial=1] 相当（rank 2 の BatchNorm1d 入力）。
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let s = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let eps = 1e-5f32;
        let (n, c, spatial) = fandhe_ai_tensor_core::batch_norm_layout(&[2, 2]).unwrap();

        let x_slice = dense_vec(&x);
        let s_slice = dense_vec(&s);
        let (da, dw, db) =
            batch_norm_vjp_channels(&x_slice, None, false, eps, n, c, spatial, &s_slice, None);
        assert!(dw.is_none());
        assert!(db.is_none());
        let da = build_tensor(da, &[2, 2]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::batch_norm_train_channels(xt, None, None, eps, n, c, spatial).0
        });
        assert_grad_close("batch_norm train dx (no affine)", &da, &num_da);
    }

    #[test]
    fn batch_norm_vjp_channels_zero_channel_huge_n_does_not_overflow() {
        // `Tensor::new(vec![], &[usize::MAX, 0, 2])` のような要素数 0 の有効
        // テンソル（`c == 0`）は `n` が実データサイズと無関係に大きくなりうる。
        // 空次元判定（`n==0||c==0||spatial==0`）より先に `n * spatial` を計算
        // すると overflow checks 有効時に panic する。`n=usize::MAX, c=0,
        // spatial=2` を渡し、panic せず空の勾配（`dx` は空 vec）を返すことを
        // 確認する。
        let (dx, dw, db) =
            batch_norm_vjp_channels(&[], None, false, 1e-5, usize::MAX, 0, 2, &[], None);
        assert!(dx.is_empty());
        assert!(dw.is_none());
        assert!(db.is_none());
    }

    #[test]
    fn batch_norm_train_grad_matches_numeric_with_weight_and_bias() {
        // [n=2, c=2, spatial=2]（rank 3。BatchNorm1d の空間入力）。
        let x = t(&[1.0, 2.0, -1.0, 0.5, 3.0, -0.5, 2.0, 1.5], &[2, 2, 2]);
        let w = t(&[2.0, -1.0], &[2]);
        let b = t(&[0.1, -0.2], &[2]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3, 0.7, -0.4], &[2, 2, 2]);
        let eps = 1e-5f32;
        let (n, c, spatial) = fandhe_ai_tensor_core::batch_norm_layout(&[2, 2, 2]).unwrap();

        let x_slice = dense_vec(&x);
        let w_slice = dense_vec(&w);
        let s_slice = dense_vec(&s);
        let (da, dw, db) = batch_norm_vjp_channels(
            &x_slice,
            Some(&w_slice),
            true,
            eps,
            n,
            c,
            spatial,
            &s_slice,
            None,
        );
        let da = build_tensor(da, &[2, 2, 2]);
        let dw = build_tensor(dw.expect("weight present"), &[2]);
        let db = build_tensor(db.expect("bias present"), &[2]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::batch_norm_train_channels(
                xt,
                Some(&w_slice),
                Some(&dense_vec(&b)),
                eps,
                n,
                c,
                spatial,
            )
            .0
        });
        assert_grad_close("batch_norm train dx (affine)", &da, &num_da);

        let num_dw = numeric_grad_unary(&w, &s, |wt| {
            eval::batch_norm_train_channels(
                &x,
                Some(&dense_vec(wt)),
                Some(&dense_vec(&b)),
                eps,
                n,
                c,
                spatial,
            )
            .0
        });
        assert_grad_close("batch_norm train dw", &dw, &num_dw);

        let num_db = numeric_grad_unary(&b, &s, |bt| {
            eval::batch_norm_train_channels(
                &x,
                Some(&w_slice),
                Some(&dense_vec(bt)),
                eps,
                n,
                c,
                spatial,
            )
            .0
        });
        assert_grad_close("batch_norm train db", &db, &num_db);
    }

    #[test]
    fn batch_norm_infer_grad_matches_numeric_fixed_stats() {
        // eval モード: mean/var は定数なので dx = rstd*dy*w のみ
        // （train モードの補正項が乗らないことを数値微分で確認する）。
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let w = t(&[2.0, -1.0], &[2]);
        let b = t(&[0.1, -0.2], &[2]);
        let mean = t(&[0.5, 0.0], &[2]);
        let var = t(&[1.0, 2.0], &[2]);
        let s = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let eps = 1e-5f32;
        let (n, c, spatial) = fandhe_ai_tensor_core::batch_norm_layout(&[2, 2]).unwrap();

        let x_slice = dense_vec(&x);
        let w_slice = dense_vec(&w);
        let mean_slice = dense_vec(&mean);
        let var_slice = dense_vec(&var);
        let s_slice = dense_vec(&s);
        let (da, dw, db) = batch_norm_vjp_channels(
            &x_slice,
            Some(&w_slice),
            true,
            eps,
            n,
            c,
            spatial,
            &s_slice,
            Some((&mean_slice, &var_slice)),
        );
        let da = build_tensor(da, &[2, 2]);
        let dw = build_tensor(dw.expect("weight present"), &[2]);
        let db = build_tensor(db.expect("bias present"), &[2]);

        let num_da = numeric_grad_unary(&x, &s, |xt| {
            eval::batch_norm_infer_channels(
                xt,
                &mean_slice,
                &var_slice,
                Some(&w_slice),
                Some(&dense_vec(&b)),
                eps,
                n,
                c,
                spatial,
            )
        });
        assert_grad_close("batch_norm infer dx", &da, &num_da);

        let num_dw = numeric_grad_unary(&w, &s, |wt| {
            eval::batch_norm_infer_channels(
                &x,
                &mean_slice,
                &var_slice,
                Some(&dense_vec(wt)),
                Some(&dense_vec(&b)),
                eps,
                n,
                c,
                spatial,
            )
        });
        assert_grad_close("batch_norm infer dw", &dw, &num_dw);

        let num_db = numeric_grad_unary(&b, &s, |bt| {
            eval::batch_norm_infer_channels(
                &x,
                &mean_slice,
                &var_slice,
                Some(&w_slice),
                Some(&dense_vec(bt)),
                eps,
                n,
                c,
                spatial,
            )
        });
        assert_grad_close("batch_norm infer db", &db, &num_db);
    }

    #[test]
    fn vjp_dispatch_batch_norm_train_returns_input_weight_bias() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let w = t(&[1.0, 1.0], &[2]);
        let b = t(&[0.0, 0.0], &[2]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let eps = 1e-5f32;
        let (n, c, spatial) = fandhe_ai_tensor_core::batch_norm_layout(&[2, 2]).unwrap();
        let (out_value, _, _) = eval::batch_norm_train_channels(
            &x,
            Some(&dense_vec(&w)),
            Some(&dense_vec(&b)),
            eps,
            n,
            c,
            spatial,
        );
        let nodes = vec![
            leaf_node(x.clone()),
            leaf_node(w.clone()),
            leaf_node(b.clone()),
        ];
        let op = Op::BatchNorm {
            input: NodeId(0),
            weight: Some(NodeId(1)),
            bias: Some(NodeId(2)),
            eps,
            fixed_stats: None,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 3);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(grads[1].0, NodeId(1));
        assert_eq!(grads[2].0, NodeId(2));
    }

    #[test]
    fn vjp_dispatch_batch_norm_infer_returns_input_only_without_affine() {
        let x = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let mean = t(&[0.0, 0.0], &[2]);
        let var = t(&[1.0, 1.0], &[2]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let eps = 1e-5f32;
        let (n, c, spatial) = fandhe_ai_tensor_core::batch_norm_layout(&[2, 2]).unwrap();
        let out_value = eval::batch_norm_infer_channels(
            &x,
            &dense_vec(&mean),
            &dense_vec(&var),
            None,
            None,
            eps,
            n,
            c,
            spatial,
        );
        let nodes = vec![leaf_node(x.clone())];
        let op = Op::BatchNorm {
            input: NodeId(0),
            weight: None,
            bias: None,
            eps,
            fixed_stats: Some((mean.clone(), var.clone())),
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
    }

    // --- Softmax / LogSoftmax（イシュー #1594） ---
    //
    // softmax の行和は常に 1（一様重みでは L(x) = Σ softmax(x) が
    // 定数となり勾配が恒等的に 0 になってしまい検証が空になる）ため、
    // 射影重み `s` はすべて非一様にする。

    #[test]
    fn softmax_grad_matches_numeric_dim1() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);

        let out_value = eval::softmax_along(&x, 1);
        let da = softmax_vjp_along(&out_value, &s, 1);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::softmax_along(x, 1));

        assert_grad_close("softmax dim1", &da, &num_da);
    }

    #[test]
    fn softmax_grad_matches_numeric_dim0() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);

        let out_value = eval::softmax_along(&x, 0);
        let da = softmax_vjp_along(&out_value, &s, 0);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::softmax_along(x, 0));

        assert_grad_close("softmax dim0", &da, &num_da);
    }

    #[test]
    fn softmax_grad_matches_numeric_3d_middle_axis() {
        let x = t(
            &[
                1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 0.3, -0.2, 1.0, -1.0, 2.0, 0.1,
            ],
            &[2, 3, 2],
        );
        let s = t(
            &[
                1.0, -0.5, 2.0, 0.3, -1.0, 0.7, 0.4, -0.8, 1.2, -0.3, 0.6, -1.5,
            ],
            &[2, 3, 2],
        );

        let out_value = eval::softmax_along(&x, 1);
        let da = softmax_vjp_along(&out_value, &s, 1);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::softmax_along(x, 1));

        assert_grad_close("softmax 3d middle axis", &da, &num_da);
    }

    #[test]
    fn log_softmax_grad_matches_numeric_dim1() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);

        let out_value = eval::log_softmax_along(&x, 1);
        let da = log_softmax_vjp_along(&out_value, &s, 1);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::log_softmax_along(x, 1));

        assert_grad_close("log_softmax dim1", &da, &num_da);
    }

    #[test]
    fn log_softmax_grad_matches_numeric_dim0() {
        let x = t(&[1.0, 2.0, -1.0, 0.5, -0.5, 2.0], &[2, 3]);
        let s = t(&[1.0, -2.0, 0.5, 2.0, -1.0, 0.3], &[2, 3]);

        let out_value = eval::log_softmax_along(&x, 0);
        let da = log_softmax_vjp_along(&out_value, &s, 0);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::log_softmax_along(x, 0));

        assert_grad_close("log_softmax dim0", &da, &num_da);
    }

    #[test]
    fn log_softmax_grad_matches_numeric_3d_middle_axis() {
        let x = t(
            &[
                1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 0.3, -0.2, 1.0, -1.0, 2.0, 0.1,
            ],
            &[2, 3, 2],
        );
        let s = t(
            &[
                1.0, -0.5, 2.0, 0.3, -1.0, 0.7, 0.4, -0.8, 1.2, -0.3, 0.6, -1.5,
            ],
            &[2, 3, 2],
        );

        let out_value = eval::log_softmax_along(&x, 1);
        let da = log_softmax_vjp_along(&out_value, &s, 1);
        let num_da = numeric_grad_unary(&x, &s, |x| eval::log_softmax_along(x, 1));

        assert_grad_close("log_softmax 3d middle axis", &da, &num_da);
    }

    #[test]
    fn vjp_dispatch_softmax_returns_single_input() {
        let a = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let out_value = eval::softmax_along(&a, 1);
        let nodes = vec![leaf_node(a)];
        let op = Op::Softmax {
            input: NodeId(0),
            dim: 1,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = softmax_vjp_along(&out_value, &g, 1);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_log_softmax_returns_single_input() {
        let a = t(&[1.0, 2.0, -1.0, 0.5], &[2, 2]);
        let g = t(&[1.0, -2.0, 0.5, 2.0], &[2, 2]);
        let out_value = eval::log_softmax_along(&a, 1);
        let nodes = vec![leaf_node(a)];
        let op = Op::LogSoftmax {
            input: NodeId(0),
            dim: 1,
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = log_softmax_vjp_along(&out_value, &g, 1);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    // 回帰検証: `sum_acc`（f64）を `exp(y)` との乗算前に `f32` へ downcast すると、
    // 有限の `f32` 上流勾配でも overflow しうる（`logits=[0,0]`・`g=[2e38,2e38]`
    // では正しい入力勾配は `g - exp(y)*Σg = 2e38 - 0.5*4e38 = 0` だが、`sum_g` を
    // `f32` へ戻すと `f32::MAX ≈ 3.4e38` 近傍の乗算・減算の丸めで `-inf` を生む
    // 経路がある）。`exp(y)` との乗算・`g` からの減算まで f64 で保持して
    // overflow を避ける。
    #[test]
    fn log_softmax_vjp_along_large_upstream_grad_does_not_overflow() {
        let logits = t(&[0.0, 0.0], &[1, 2]);
        let y = eval::log_softmax_along(&logits, 1);
        let g = t(&[2e38, 2e38], &[1, 2]);
        let dx = log_softmax_vjp_along(&y, &g, 1);
        for (c, v) in dense_vec(&dx).iter().enumerate() {
            assert!(
                v.is_finite(),
                "dx[{c}] = {v} は有限であるべき（overflow 回帰）"
            );
            assert!(v.abs() < 1.0, "dx[{c}] = {v}（期待値は 0 近傍）");
        }
    }

    // 回帰検証: 縮約後の `dot`（`Σ_dim (g ⊙ y)`）を `y[idx] * (g[idx] - dot)` の
    // 減算まで `f32` で行うと、表現可能な入力勾配が overflow して `inf`/`-inf` に
    // なる。`y=[0.25,0.75]`・`g=[3e38,-3e38]` では `dot=-1.5e38` に対し
    // `g[0]-dot=4.5e38` が `f32::MAX`（約 3.4e38）を超えるが、正しい入力勾配
    // `y[0]*(g[0]-dot)=1.125e38` は有限。`log_softmax_vjp_along` と同じく
    // `g` からの減算・`y` との最終乗算まで `f64` で保持して overflow を避ける。
    #[test]
    fn softmax_vjp_along_large_upstream_grad_does_not_overflow() {
        let y = t(&[0.25, 0.75], &[1, 2]);
        let g = t(&[3e38, -3e38], &[1, 2]);
        let dx = softmax_vjp_along(&y, &g, 1);
        let dx = dense_vec(&dx);
        for (c, v) in dx.iter().enumerate() {
            assert!(
                v.is_finite(),
                "dx[{c}] = {v} は有限であるべき（overflow 回帰）"
            );
        }
        assert!(
            (dx[0] - 1.125e38).abs() < 1e33,
            "dx[0] = {}（期待値 1.125e38 近傍）",
            dx[0]
        );
        assert!(
            (dx[1] + 1.125e38).abs() < 1e33,
            "dx[1] = {}（期待値 -1.125e38 近傍）",
            dx[1]
        );
    }

    // 回帰検証: `eval::softmax_along` 冒頭コメント参照。`shape[axis+1..]` 等の
    // 部分積は `checked_numel` が通した shape（要素数積は `0`）でも overflow しうる
    // ため、`softmax_vjp_along`／`log_softmax_vjp_along` も同じ早期 return で
    // 部分積計算前に安全側へ倒れることを確認する。
    #[test]
    fn softmax_vjp_along_empty_tensor_with_overflow_prone_inner_does_not_panic() {
        let shape = [0usize, 0, usize::MAX, 2];
        let y = Tensor::<f32>::new(Vec::new(), &shape)
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let g = Tensor::<f32>::new(Vec::new(), &shape)
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let dx = softmax_vjp_along(&y, &g, 1);
        assert_eq!(dx.shape(), &shape);
        assert_eq!(dx.numel(), 0);
    }

    #[test]
    fn log_softmax_vjp_along_empty_tensor_with_overflow_prone_inner_does_not_panic() {
        let shape = [0usize, 0, usize::MAX, 2];
        let y = Tensor::<f32>::new(Vec::new(), &shape)
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let g = Tensor::<f32>::new(Vec::new(), &shape)
            .expect("要素数積は 0 のため構築は成功する契約（checked_numel）");
        let dx = log_softmax_vjp_along(&y, &g, 1);
        assert_eq!(dx.shape(), &shape);
        assert_eq!(dx.numel(), 0);
    }

    // --- イシュー #1583: elementwise VJP の BackendOps 経由化 ---
    //
    // `vjp_elementwise_mul`／`vjp_elementwise_add` はビルド時定数
    // `ELEMENTWISE_VJP_VIA_BACKEND_OPS` の値でゲートされるため、
    // `_via` バリアントへ両方の値を明示的に渡して両分岐を検証する
    // （`ELEMENTWISE_VJP_VIA_BACKEND_OPS` 自体の現在値に関わらず
    // テストが両分岐をカバーする）。

    /// `ops.mul`／`ops.add` を任意のエラーで応答させ、フォールバック・
    /// エラー伝播の分岐をテストするためだけの `BackendOps` モック。
    /// `mul`/`add` 以外は到達しないため `unreachable!` で明示的に失敗
    /// させる（静かな 0 埋め等の判定迂回を作らない。security.md A08）。
    struct MockOps {
        mul_result: Option<Result<Tensor<f32>, BackendError>>,
        add_result: Option<Result<Tensor<f32>, BackendError>>,
    }

    impl BackendOps for MockOps {
        fn device(&self) -> fandhe_ai_tensor_core::Device {
            fandhe_ai_tensor_core::Device::Cpu
        }
        fn gemm(&self, _a: &Tensor<f32>, _b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::gemm はイシュー #1583 テストでは使わない")
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            match &self.add_result {
                Some(Ok(t)) => Ok(t.clone()),
                Some(Err(e)) => Err(clone_backend_error(e)),
                None => Ok(crate::eval::add(a, b)),
            }
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            match &self.mul_result {
                Some(Ok(t)) => Ok(t.clone()),
                Some(Err(e)) => Err(clone_backend_error(e)),
                None => Ok(crate::eval::mul(a, b)),
            }
        }
        fn relu(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::relu はイシュー #1583 テストでは使わない")
        }
        fn exp(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::exp はイシュー #1583 テストでは使わない")
        }
        fn tanh(&self, _a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::tanh はイシュー #1583 テストでは使わない")
        }
        fn sum(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::sum はイシュー #1583 テストでは使わない")
        }
        fn max(&self, _a: &Tensor<f32>, _dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            unreachable!("MockOps::max はイシュー #1583 テストでは使わない")
        }
    }

    /// `BackendError` は `Clone` を持たないため、テスト用に必要な
    /// variant のみ手動で複製する（`Unsupported`／`ShapeMismatch`）。
    fn clone_backend_error(e: &BackendError) -> BackendError {
        match e {
            BackendError::Unsupported(msg) => BackendError::Unsupported(msg.clone()),
            BackendError::ShapeMismatch(err) => BackendError::ShapeMismatch(err.clone()),
            other => panic!("clone_backend_error: 未対応の variant {other:?}"),
        }
    }

    /// [`unique_with_fallback`] の回帰テスト。`backend-cpu::unique`／
    /// `backend-cuda::ops::unique`／`backend-metal::ops::unique` の同型回帰テストと
    /// 同じ手法: `[0, 2, usize::MAX]` を `transpose(0, 2)` すると
    /// `[usize::MAX, 2, 0]` になり、要素数は 0 だが中間積 `usize::MAX * 2` が
    /// `usize` を超える。`unique_with_fallback` が `x.numel()`／`ops.unique(x)` を
    /// 呼ぶ前に要素数積のオーバーフローを検査し、`overflow-checks` 有効ビルドでも
    /// panic せず `AutodiffError::Shape(ShapeError::ElementCountOverflow)` を返す
    /// ことを確認する。チェックは `ops.unique` 呼び出し前に完了するため `MockOps` の
    /// `unique`（既定実装。到達しない）には依存しない。
    #[test]
    fn unique_with_fallback_rejects_transposed_shape_with_overflowing_intermediate_product() {
        let input_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = input_base.transpose(0, 2).unwrap();
        assert_eq!(input.shape(), &[usize::MAX, 2, 0]);

        let mock = MockOps {
            mul_result: None,
            add_result: None,
        };
        let err = unique_with_fallback(&mock, &input).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Shape(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn vjp_elementwise_mul_via_false_uses_eval_reference() {
        let g = t(&[1.0, 2.0, 3.0, -4.0], &[2, 2]);
        let rhs = t(&[5.0, -6.0, 0.5, 2.0], &[2, 2]);
        let got = vjp_elementwise_mul_via(&test_ops(), &g, &rhs, false).unwrap();
        let expected = eval::mul(&g, &rhs);
        assert_eq!(dense_vec(&got), dense_vec(&expected));
    }

    /// ゲート `true`・`TestOps`（`ops.mul` が `eval::mul` へ委譲する
    /// 参照実装）経由でも `eval::mul` 直呼びと bit 完全一致する
    /// （NaN／-0.0 を含む。単一 IEEE 演算のため）。
    #[test]
    fn vjp_elementwise_mul_via_true_matches_eval_bit_exact() {
        let g = t(&[f32::NAN, -0.0, 1.0, 2.0], &[2, 2]);
        let rhs = t(&[3.0, 4.0, -0.0, f32::NAN], &[2, 2]);
        let got = vjp_elementwise_mul_via(&test_ops(), &g, &rhs, true).unwrap();
        let expected = eval::mul(&g, &rhs);
        for (a, b) in dense_vec(&got).iter().zip(dense_vec(&expected).iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// ブロードキャストを伴う `g ⊙ rhs` も `eval::mul` と一致する
    /// （`Op::Mul` の呼び出しパターン: `upstream` は forward 出力
    /// shape、`rhs` は入力側 shape で異なりうる）。
    #[test]
    fn vjp_elementwise_mul_via_true_handles_broadcast() {
        let g = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let rhs = t(&[10.0, 20.0, 30.0], &[3]);
        let got = vjp_elementwise_mul_via(&test_ops(), &g, &rhs, true).unwrap();
        let expected = eval::mul(&g, &rhs);
        assert_eq!(got.shape(), expected.shape());
        assert_eq!(dense_vec(&got), dense_vec(&expected));
    }

    /// `ops.mul` が `BackendError::Unsupported` を返した場合のみ
    /// `eval::mul` へフォールバックすることを確認する（vjp_elementwise_
    /// mul_via doc 参照）。
    #[test]
    fn vjp_elementwise_mul_via_true_falls_back_to_eval_on_unsupported() {
        let g = t(&[1.0, 2.0], &[2]);
        let rhs = t(&[3.0, 4.0], &[2]);
        let mock = MockOps {
            mul_result: Some(Err(BackendError::Unsupported("test".to_string()))),
            add_result: None,
        };
        let got = vjp_elementwise_mul_via(&mock, &g, &rhs, true).unwrap();
        let expected = eval::mul(&g, &rhs);
        assert_eq!(dense_vec(&got), dense_vec(&expected));
    }

    /// `Unsupported` 以外のエラー（例: デバイス割当失敗を模した
    /// `ShapeMismatch`）は暗黙にフォールバックせず
    /// `AutodiffError::Backend` として伝播する（fail-closed。
    /// security.md A08）。
    #[test]
    fn vjp_elementwise_mul_via_true_propagates_non_unsupported_error() {
        let g = t(&[1.0, 2.0], &[2]);
        let rhs = t(&[3.0, 4.0], &[2]);
        let mock = MockOps {
            mul_result: Some(Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch {
                    lhs: vec![2],
                    rhs: vec![3],
                },
            ))),
            add_result: None,
        };
        let err = vjp_elementwise_mul_via(&mock, &g, &rhs, true).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    /// バックエンド実装が誤った shape のテンソルを返した場合、
    /// 静かに受け入れず fail-closed でエラーにする
    /// （`vjp_elementwise_mul_via` doc 参照）。
    #[test]
    fn vjp_elementwise_mul_via_true_rejects_wrong_output_shape() {
        let g = t(&[1.0, 2.0], &[2]);
        let rhs = t(&[3.0, 4.0], &[2]);
        let wrong_shape = t(&[1.0, 2.0, 3.0], &[3]);
        let mock = MockOps {
            mul_result: Some(Ok(wrong_shape)),
            add_result: None,
        };
        let err = vjp_elementwise_mul_via(&mock, &g, &rhs, true).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn vjp_elementwise_add_via_false_uses_eval_reference() {
        let a = t(&[1.0, 2.0, 3.0, -4.0], &[2, 2]);
        let b = t(&[5.0, -6.0, 0.5, 2.0], &[2, 2]);
        let got = vjp_elementwise_add_via(&test_ops(), &a, &b, false).unwrap();
        let expected = eval::add(&a, &b);
        assert_eq!(dense_vec(&got), dense_vec(&expected));
    }

    /// `backward.rs::accumulate` の fan-out 合算（同 shape の 2 項和）を
    /// 模した bit 完全一致確認（NaN／-0.0 込み）。
    #[test]
    fn vjp_elementwise_add_via_true_matches_eval_bit_exact() {
        let a = t(&[f32::NAN, -0.0, 1.0, 2.0], &[2, 2]);
        let b = t(&[3.0, 4.0, -0.0, f32::NAN], &[2, 2]);
        let got = vjp_elementwise_add_via(&test_ops(), &a, &b, true).unwrap();
        let expected = eval::add(&a, &b);
        for (x, y) in dense_vec(&got).iter().zip(dense_vec(&expected).iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn vjp_elementwise_add_via_true_falls_back_to_eval_on_unsupported() {
        let a = t(&[1.0, 2.0], &[2]);
        let b = t(&[3.0, 4.0], &[2]);
        let mock = MockOps {
            mul_result: None,
            add_result: Some(Err(BackendError::Unsupported("test".to_string()))),
        };
        let got = vjp_elementwise_add_via(&mock, &a, &b, true).unwrap();
        let expected = eval::add(&a, &b);
        assert_eq!(dense_vec(&got), dense_vec(&expected));
    }

    #[test]
    fn vjp_elementwise_add_via_true_propagates_non_unsupported_error() {
        let a = t(&[1.0, 2.0], &[2]);
        let b = t(&[3.0, 4.0], &[2]);
        let mock = MockOps {
            mul_result: None,
            add_result: Some(Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch {
                    lhs: vec![2],
                    rhs: vec![3],
                },
            ))),
        };
        let err = vjp_elementwise_add_via(&mock, &a, &b, true).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    /// `ELEMENTWISE_VJP_VIA_BACKEND_OPS` の現在の出荷値（ドリフト検出。
    /// `docs/perf/elementwise-vjp-backend-ops.md` の verdict と一致する
    /// ことを確認する。値を変える場合は同 doc の verdict 更新とセットで
    /// 変更すること）。
    #[test]
    fn elementwise_vjp_via_backend_ops_gate_matches_documented_default() {
        // `ELEMENTWISE_VJP_VIA_BACKEND_OPS` はビルド時定数のため、素の
        // `assert!` へ渡すと clippy::assertions_on_constants
        // （`-D warnings` 下でエラー）に抵触する。`const { }` ブロックへ
        // 包んでコンパイル時評価であることを明示し、ドリフト検出の意図
        // （ゲート既定値と doc の verdict の一致を機械的に固定する）を
        // 保ったまま clippy を通す。
        const { assert!(!ELEMENTWISE_VJP_VIA_BACKEND_OPS) };
    }

    // `Op::Mul`／`Op::Exp`／`Op::Tanh`／`Op::Sigmoid` の既存 grad-check
    // テスト群（本ファイル冒頭。数値微分との突合）はゲート値に関わらず
    // 現行ビルド設定（`ELEMENTWISE_VJP_VIA_BACKEND_OPS`）の下で実行され、
    // 既に green であることを既存テスト実行で確認済み（`vjp` 経由の
    // 統合経路のカバレッジは既存テストが担う。本節は `vjp_elementwise_
    // *_via` 単体のカバレッジを補う）。
    // --- Permute / BroadcastTo（イシュー #1597） ---

    #[test]
    fn inverse_permutation_roundtrip() {
        for perm in [
            vec![0usize, 1, 2],
            vec![2, 0, 1],
            vec![1, 0],
            vec![0],
            vec![3, 1, 0, 2],
        ] {
            let inv = inverse_permutation(&perm);
            for (k, &p) in perm.iter().enumerate() {
                assert_eq!(inv[p], k, "perm={perm:?} inv={inv:?} で往復しない");
            }
        }
    }

    #[test]
    fn permute_grad_matches_numeric() {
        let x = t(
            &[
                1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -0.5, 2.5, -1.25,
            ],
            &[2, 3, 2],
        );
        let perm = [2usize, 0, 1];
        let out_value = x.permute(&perm).unwrap();
        let s = t(
            &[
                1.0, -0.5, 0.3, 2.0, -1.0, 0.5, -0.2, 1.2, 0.7, -0.3, 1.1, -0.9,
            ],
            out_value.shape(),
        );

        let g = s.clone();
        let inv = inverse_permutation(&perm);
        let da = g.permute(&inv).unwrap();

        let num_da = numeric_grad_unary(&x, &s, |v| v.permute(&perm).unwrap());
        assert_grad_close("permute dx", &da, &num_da);
    }

    #[test]
    fn broadcast_to_grad_matches_numeric_new_leading_axis() {
        // (a) 先頭軸新設: [3] → [2,3]
        let x = t(&[1.0, -2.0, 0.5], &[3]);
        let out_shape = [2usize, 3];
        let out_value = x.broadcast_to(&out_shape).unwrap();
        let s = t(&[1.0, -0.5, 0.3, 2.0, -1.0, 0.5], &out_shape);

        let da = reduce_to_shape(&s, x.shape());
        let num_da = numeric_grad_unary(&x, &s, |v| v.broadcast_to(&out_shape).unwrap());
        assert_grad_close("broadcast_to (new leading axis) dx", &da, &num_da);

        // out_value は forward zero-copy の確認（値そのものの検証は
        // shape 一致で足りる。broadcast_to の値契約自体は tensor-core
        // 側で検証済み）。
        assert_eq!(out_value.shape(), &out_shape);
    }

    #[test]
    fn broadcast_to_grad_matches_numeric_size_one_axis() {
        // (b) size-1 軸拡張: [2,1] → [2,3]
        let x = t(&[1.0, -2.0], &[2, 1]);
        let out_shape = [2usize, 3];
        let s = t(&[1.0, -0.5, 0.3, 2.0, -1.0, 0.5], &out_shape);

        let da = reduce_to_shape(&s, x.shape());
        let num_da = numeric_grad_unary(&x, &s, |v| v.broadcast_to(&out_shape).unwrap());
        assert_grad_close("broadcast_to (size-1 axis) dx", &da, &num_da);
    }

    #[test]
    fn broadcast_to_grad_matches_numeric_scalar() {
        // (c) rank 0 スカラー → [2,2]
        let x = t(&[2.0], &[]);
        let out_shape = [2usize, 2];
        let s = t(&[1.0, -0.5, 0.3, 2.0], &out_shape);

        let da = reduce_to_shape(&s, x.shape());
        let num_da = numeric_grad_unary(&x, &s, |v| v.broadcast_to(&out_shape).unwrap());
        assert_grad_close("broadcast_to (scalar) dx", &da, &num_da);
    }

    #[test]
    fn vjp_dispatch_permute_returns_single_input() {
        let a = t(&[1.0, -2.0, 3.0, 0.5, -1.0, 2.0], &[2, 3]);
        let perm = vec![1usize, 0];
        let out_value = a.permute(&perm).unwrap();
        let g = t(&[1.0, -1.0, 2.0, 0.5, -0.5, 1.5], out_value.shape());
        let nodes = vec![leaf_node(a)];
        let op = Op::Permute {
            input: NodeId(0),
            perm: perm.clone(),
        };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = g.permute(&inverse_permutation(&perm)).unwrap();
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    #[test]
    fn vjp_dispatch_broadcast_to_returns_single_input() {
        let a = t(&[1.0, -2.0, 0.5], &[3]);
        let out_shape = [2usize, 3];
        let out_value = a.broadcast_to(&out_shape).unwrap();
        let g = t(&[1.0, -1.0, 2.0, 0.5, -0.5, 1.5], &out_shape);
        let nodes = vec![leaf_node(a)];
        let op = Op::BroadcastTo { input: NodeId(0) };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        let expected = reduce_to_shape(&g, &[3]);
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&expected));
    }

    /// `Op::Contiguous`（イシュー #1620）の VJP は upstream をそのまま
    /// 単一入力へ渡す恒等パススルー（`tape::Op::Contiguous` doc参照）。
    #[test]
    fn vjp_dispatch_contiguous_returns_single_input() {
        let a = t(&[1.0, -2.0, 3.0, 0.5], &[2, 2]);
        let out_value = a.clone();
        let g = t(&[1.0, -1.0, 2.0, 0.5], &[2, 2]);
        let nodes = vec![leaf_node(a)];
        let op = Op::Contiguous { input: NodeId(0) };

        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        assert_eq!(grads.len(), 1);
        assert_eq!(grads[0].0, NodeId(0));
        assert_eq!(dense_vec(&grads[0].1), dense_vec(&g));
    }

    /// 設計 `docs/autodiff-rnn-cell-tape-design.md` 決定 11(h): `Op::GruCell` の `q`
    /// （決定 1c: `pre_h` の n 列ブロック。GEMM 再計算を避けるため backward で
    /// `∂n/∂r` の復元に直接使う payload）を意図的に破損させると backward の結果が
    /// 変化することを確認する構造テスト。`eval::gru_backward` の式（`dr = d_pre_n *
    /// q_val` → `d_pre_r`。本ファイル冒頭の doc 参照）により `q` は r ゲート列
    /// ブロックの勾配にのみ影響するため、`col_start=0` の全幅 embed を経由する
    /// `w_ih`（`affine_vjp` の `d_weight` 戻り値。r 列ブロックを含む全幅）が `q` の
    /// 値に応じて変化するはずである。変化しなければ `q` が実際には使われていない
    /// （GEMM 再計算にフォールバックしている、または死んでいる）ことを意味する。
    #[test]
    fn vjp_gru_cell_backward_is_sensitive_to_stored_q_payload() {
        // D=2, hidden=1, B=1（`total_cols = gates(=3) * hidden = 3`）。
        let x = t(&[1.0, -0.5], &[1, 2]);
        let h_prev = t(&[0.3], &[1, 1]);
        let w_ih = t(&[0.1, 0.2, -0.1, 0.05, 0.3, -0.2], &[2, 3]);
        let w_hh = t(&[0.2, -0.1, 0.05], &[1, 3]);
        // gates_rzn（活性化後の r,z,n。値域は sigmoid/tanh 範囲内）。
        let gates_rzn = t(&[0.6, 0.4, 0.2], &[1, 3]);
        let dh = t(&[1.0], &[1, 1]);
        // Op::GruCell 分岐は `out_value` を参照しない（本ファイル上部の
        // `Op::GruCell` 分岐実装参照）ためプレースホルダで足りる。
        let out_value = t(&[0.0], &[1, 1]);

        let nodes = vec![
            leaf_node(x),
            leaf_node(h_prev),
            leaf_node(w_ih),
            leaf_node(w_hh),
        ];

        let q_correct = t(&[0.5], &[1, 1]);
        let q_corrupted = t(&[9.0], &[1, 1]);

        let op_correct = Op::GruCell {
            x: NodeId(0),
            h_prev: NodeId(1),
            w_ih: NodeId(2),
            w_hh: NodeId(3),
            b_ih: None,
            b_hh: None,
            gates_rzn: gates_rzn.clone(),
            q: q_correct,
        };
        let op_corrupted = Op::GruCell {
            x: NodeId(0),
            h_prev: NodeId(1),
            w_ih: NodeId(2),
            w_hh: NodeId(3),
            b_ih: None,
            b_hh: None,
            gates_rzn,
            q: q_corrupted,
        };

        let grads_correct = vjp(
            &op_correct,
            &out_value,
            &dh,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let grads_corrupted = vjp(
            &op_corrupted,
            &out_value,
            &dh,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        let dw_ih_correct = grads_correct
            .iter()
            .find(|(id, _)| *id == NodeId(2))
            .map(|(_, g)| dense_vec(g))
            .expect("w_ih への寄与が存在するはず");
        let dw_ih_corrupted = grads_corrupted
            .iter()
            .find(|(id, _)| *id == NodeId(2))
            .map(|(_, g)| dense_vec(g))
            .expect("w_ih への寄与が存在するはず");

        assert_ne!(
            dw_ih_correct, dw_ih_corrupted,
            "q を破損させても w_ih 勾配が変化しない: q payload が backward で実際に \
             使われていない（GEMM 再計算・死んだ payload 等の）疑いがある"
        );
    }

    /// 設計 `docs/autodiff-rnn-cell-tape-design.md` 決定 11(j): `Op::LstmHidden` の
    /// VJP が `cell`（`NodeId`）経由で `nodes[cell.0].op` を参照し、そこに保持された
    /// `Op::LstmCell.w_ih`／`w_hh` の**実データ**を読んでいることを確認する構造
    /// テスト。`cell` が指す `Op::LstmCell` ノードの `w_ih`／`w_hh` leaf データだけを
    /// 差し替え（`x`／`h_prev`／`gates_ifg`／`gate_o` 等は同一のまま）、`affine_vjp`
    /// が返す `dx`（`w_ih_val` に依存）・`dh_prev`（`w_hh_val` に依存）が変化する
    /// ことを確認する。変化しなければ `cell` 参照が実際には読まれていない
    /// （固定値・別経路へのフォールバック等）ことを意味する。
    #[test]
    fn vjp_lstm_hidden_reads_referenced_cell_node_weight_data() {
        let x = t(&[1.0, -0.5], &[1, 2]);
        let h_prev = t(&[0.3, -0.2], &[1, 2]);
        let c_prev = t(&[0.1, 0.4], &[1, 2]);
        let w_ih_a = t(
            &[
                0.1, 0.2, -0.1, 0.05, 0.3, -0.2, 0.15, -0.05, 0.2, -0.3, 0.1, 0.25, 0.05, -0.1,
                0.2, -0.15,
            ],
            &[2, 8],
        );
        let w_hh_a = t(
            &[
                0.2, -0.1, 0.05, 0.1, -0.2, 0.3, 0.1, 0.05, -0.1, 0.2, 0.15, -0.05, 0.1, 0.2,
                -0.05, 0.15,
            ],
            &[2, 8],
        );
        // w_ih_b／w_hh_b は w_ih_a／w_hh_a と全要素 +1.0 だけ異なる
        // （shape 同一・データのみ破損させた「別の」重み）。
        let w_ih_b = t(
            &dense_vec(&w_ih_a)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
            &[2, 8],
        );
        let w_hh_b = t(
            &dense_vec(&w_hh_a)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
            &[2, 8],
        );
        let gates_ifg = t(&[0.6, 0.4, 0.3, 0.7, -0.2, 0.5], &[1, 6]);
        let gate_o = t(&[0.55, 0.45], &[1, 2]);
        let c_t = t(&[0.2, -0.1], &[1, 2]);
        let h_t = t(&[0.1, 0.05], &[1, 2]);
        let dh = t(&[1.0, -1.0], &[1, 2]);

        let build_nodes = |w_ih: Tensor<f32>, w_hh: Tensor<f32>| {
            let cell_op = Op::LstmCell {
                x: NodeId(0),
                h_prev: NodeId(1),
                c_prev: NodeId(2),
                w_ih: NodeId(3),
                w_hh: NodeId(4),
                b_ih: None,
                b_hh: None,
                gates_ifg: gates_ifg.clone(),
            };
            // `Op::LstmCell` ノードは常に実体化済み（`tape.rs::Op::
            // LstmCell` doc の push_eager 契約）のため、テスト用にも
            // `OnceCell::from` で事前に値を設定する。
            let cell_node = TapeNode {
                op: cell_op,
                shape: c_t.shape().to_vec(),
                value: std::cell::OnceCell::from(c_t.clone()),
                lazy_chain_size: 0,
                recompute: false,
                recompute_failed: std::cell::Cell::new(false),
                requires_grad: true,
                fp32_strict: false,
                low_precision: false,
                no_create_graph: false,
                ticket: None,
            };
            vec![
                leaf_node(x.clone()),
                leaf_node(h_prev.clone()),
                leaf_node(c_prev.clone()),
                leaf_node(w_ih),
                leaf_node(w_hh),
                cell_node,
            ]
        };

        let nodes_a = build_nodes(w_ih_a, w_hh_a);
        let nodes_b = build_nodes(w_ih_b, w_hh_b);
        let op_hidden = Op::LstmHidden {
            cell: NodeId(5),
            gate_o,
        };

        let grads_a = vjp(
            &op_hidden,
            &h_t,
            &dh,
            &nodes_a,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let grads_b = vjp(
            &op_hidden,
            &h_t,
            &dh,
            &nodes_b,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();

        let dx_a = grads_a
            .iter()
            .find(|(id, _)| *id == NodeId(0))
            .map(|(_, g)| dense_vec(g))
            .expect("x への寄与が存在するはず");
        let dx_b = grads_b
            .iter()
            .find(|(id, _)| *id == NodeId(0))
            .map(|(_, g)| dense_vec(g))
            .expect("x への寄与が存在するはず");
        let dh_prev_a = grads_a
            .iter()
            .find(|(id, _)| *id == NodeId(1))
            .map(|(_, g)| dense_vec(g))
            .expect("h_prev への寄与が存在するはず");
        let dh_prev_b = grads_b
            .iter()
            .find(|(id, _)| *id == NodeId(1))
            .map(|(_, g)| dense_vec(g))
            .expect("h_prev への寄与が存在するはず");

        assert_ne!(
            dx_a, dx_b,
            "cell 参照先の w_ih データを差し替えても dx が変化しない: LstmHidden の \
             VJP が cell 経由の w_ih を実際に読んでいない疑いがある"
        );
        assert_ne!(
            dh_prev_a, dh_prev_b,
            "cell 参照先の w_hh データを差し替えても dh_prev が変化しない: LstmHidden \
             の VJP が cell 経由の w_hh を実際に読んでいない疑いがある"
        );
    }

    // --- Where／MaskedFill（イシュー #1637） ---

    /// `where_vjp` の解析勾配が数値微分と一致することを確認する
    /// （同 shape・分岐反転なしの固定 `cond`）。`cond` 自体は摂動対象
    /// 外（定数マスク）のため `numeric_grad_unary` をそのまま使える。
    #[test]
    fn where_grad_matches_numeric_same_shape() {
        let cond = t(&[1.0, 0.0, 1.0, 0.0], &[2, 2]);
        let a = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = t(&[10.0, 20.0, 30.0, 40.0], &[2, 2]);
        let s = t(&[1.0, -0.5, 0.3, 2.0], &[2, 2]);

        let g = s.clone();
        let (da, db) = where_vjp(&cond, &g, &[2, 2], &[2, 2]);

        let num_da = numeric_grad_unary(&a, &s, |x| eval::where_cond(&cond, x, &b, &[2, 2]));
        let num_db = numeric_grad_unary(&b, &s, |x| eval::where_cond(&cond, &a, x, &[2, 2]));

        assert_grad_close("where dA", &da, &num_da);
        assert_grad_close("where dB", &db, &num_db);
    }

    /// broadcast（`a: [2,2]`, `b: [2]`）で `db` が行方向へ縮約される
    /// ことを確認する（`Op::Mul` の broadcast VJP と同じ縮約契約）。
    #[test]
    fn where_grad_broadcast_reduces_to_input_shape() {
        let cond = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let g = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let (da, db) = where_vjp(&cond, &g, &[2, 2], &[2]);

        assert_eq!(da.shape(), &[2, 2]);
        assert_eq!(db.shape(), &[2]);
        // da: cond!=0 の位置のみ g を通す。
        assert_eq!(dense_vec(&da), vec![1.0, 0.0, 0.0, 4.0]);
        // db: cond==0 の位置のみ g を通し、行方向（broadcast 元軸）で
        // 合算する。cond=[[1,0],[0,1]]・g=[[1,2],[3,4]] より
        // masked=[[0,2],[3,0]]・列ごとの和=[0+3, 2+0]=[3, 2]。
        assert_eq!(dense_vec(&db), vec![3.0, 2.0]);
    }

    /// 同一 `Var` を `a`／`b` 両方に指定した場合（`where(c, x, x)`）、
    /// `accumulate` が合算する前提のもと、`da + db == g`（全域で
    /// upstream をそのまま通す）ことを確認する。
    #[test]
    fn where_grad_same_var_both_sides_sums_to_upstream() {
        let cond = t(&[1.0, 0.0, 1.0, 0.0], &[2, 2]);
        let g = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let (da, db) = where_vjp(&cond, &g, &[2, 2], &[2, 2]);
        let sum: Vec<f32> = dense_vec(&da)
            .iter()
            .zip(dense_vec(&db).iter())
            .map(|(&a, &b)| a + b)
            .collect();
        assert_eq!(sum, dense_vec(&g));
    }

    /// NaN が非選択側に留まる（選択側の値・勾配へ伝播しない）ことを
    /// 確認する。`cond` が `1.0` の位置では `b` 側に NaN があっても
    /// forward 出力・`da` は NaN の影響を受けない。
    #[test]
    fn where_forward_and_grad_isolate_nan_to_unselected_side() {
        let cond = t(&[1.0, 0.0], &[2]);
        let a = t(&[1.0, 2.0], &[2]);
        let b = t(&[f32::NAN, 20.0], &[2]);
        let out_shape = [2usize];

        let value = eval::where_cond(&cond, &a, &b, &out_shape);
        assert_eq!(dense_vec(&value), vec![1.0, 20.0]);

        let g = t(&[1.0, 1.0], &[2]);
        let (da, db) = where_vjp(&cond, &g, &out_shape, &out_shape);
        assert_eq!(dense_vec(&da), vec![1.0, 0.0]);
        // db[0] は `cond[0] != 0.0` により 0 になるはず（NaN の位置は
        // 選択されていないため upstream を通さない）。
        assert_eq!(dense_vec(&db)[0], 0.0);
        assert_eq!(dense_vec(&db)[1], 1.0);
    }

    /// `masked_fill_vjp` の解析勾配が数値微分と一致することを確認する
    /// （fill 位置の勾配は 0、それ以外は upstream をそのまま通す）。
    #[test]
    fn masked_fill_grad_matches_numeric() {
        let mask = t(&[1.0, 0.0, 1.0, 0.0], &[2, 2]);
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let s = t(&[1.0, -0.5, 0.3, 2.0], &[2, 2]);
        let value = -9.0f32;

        let g = s.clone();
        let dx = masked_fill_vjp(&mask, &g);

        let num_dx = numeric_grad_unary(&x, &s, |t| eval::masked_fill(t, &mask, value));

        assert_grad_close("masked_fill dX", &dx, &num_dx);
    }

    /// fill 位置の勾配が厳密に 0 であることを直接確認する。
    #[test]
    fn masked_fill_grad_zero_at_filled_positions() {
        let mask = t(&[1.0, 0.0, 1.0, 0.0], &[2, 2]);
        let g = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let dx = masked_fill_vjp(&mask, &g);

        assert_eq!(dense_vec(&dx), vec![0.0, 2.0, 0.0, 4.0]);
    }

    // --- `validate_unique_output` の 2
    // 分岐（`ShapeMismatch`／`InvalidArgument`）を直接検証する。
    // 3 バックエンドとも契約を守るため通常経路では到達しないが、
    // 事後検査自体が正しく機能することを踏まえ、バックエンド実装を
    // 経由せず不変条件検査関数を直接叩いて両分岐を踏む。

    /// rank != 1（2 次元）の出力は shape 自体の契約違反として
    /// `AutodiffError::Backend(BackendError::ShapeMismatch(..))` を
    /// 返すことを確認する。
    #[test]
    fn validate_unique_output_rejects_wrong_rank() {
        let v = t(&[1.0, 2.0], &[1, 2]);
        let err = validate_unique_output(&v, 4).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    /// `len > numel`（入力要素数を超える出力長）も同じく
    /// `ShapeMismatch` として拒否されることを確認する。
    #[test]
    fn validate_unique_output_rejects_len_exceeding_numel() {
        let v = t(&[1.0, 2.0, 3.0], &[3]);
        let err = validate_unique_output(&v, 2).unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::Backend(BackendError::ShapeMismatch(_))
        ));
    }

    /// rank・len 自体は正しいが totalOrder で非減少でない（降順が
    /// 混入した）出力は、shape 違反ではなく
    /// `AutodiffError::InvalidArgument` として区別して拒否されること
    /// を確認する。
    #[test]
    fn validate_unique_output_rejects_non_monotonic_order() {
        let v = t(&[3.0, 1.0, 2.0], &[3]);
        let err = validate_unique_output(&v, 3).unwrap_err();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)));
    }

    /// 非減少ではあるが隣接に `==`（重複）が残る出力も
    /// `InvalidArgument` として拒否されることを確認する（`unique` は
    /// 重複除去済みでなければならない）。
    #[test]
    fn validate_unique_output_rejects_adjacent_duplicate() {
        let v = t(&[1.0, 2.0, 2.0, 3.0], &[4]);
        let err = validate_unique_output(&v, 4).unwrap_err();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)));
    }

    /// 契約を満たす出力（非減少・重複なし・len <= numel）は
    /// 受理されることを確認する（両分岐が誤検出しないことの対照）。
    #[test]
    fn validate_unique_output_accepts_valid_output() {
        let v = t(&[1.0, 2.0, 3.0], &[3]);
        assert!(validate_unique_output(&v, 5).is_ok());
    }

    // --- WideFloat（cumprod VJP のオーバーフロー安全アキュムレータ） ---

    /// `frexp` のラウンドトリップ性質（`mantissa * 2^exponent == v`・
    /// `mantissa` の絶対値が `[0.5, 1.0)`）を、正規化数・非正規化数
    /// （絶対値の上限・下限付近）・負値・2 のべき乗ちょうどの値の
    /// 各ケースで確認する。
    #[test]
    fn frexp_roundtrips_and_normalizes_mantissa() {
        let cases: &[f64] = &[
            1.0,
            2.0,
            0.5,
            3.0,
            -3.0,
            1e300,
            1e-300,
            f64::MIN_POSITIVE,       // 最小の正規化数（2^-1022）
            f64::MIN_POSITIVE / 2.0, // 非正規化数
            f64::MIN_POSITIVE * 1.5, // 正規化数の下限付近
            5e-324,                  // 最小の非正規化数（1 ULP）
            -5e-324,
            f64::MAX,
            -f64::MAX,
            2f64.powi(100),
            2f64.powi(-100),
        ];
        for &v in cases {
            let (m, e) = frexp(v);
            assert!(
                m.abs() >= 0.5 && m.abs() < 1.0,
                "frexp({v}): mantissa {m} が [0.5, 1.0) の範囲外"
            );
            // 検証には（ネイティブ `f64::powi` 経由の素朴な再構成では
            // なく）本モジュール自身の `ldexp` を使う。`f64::powi` は
            // `2^-1073` のような極端な非正規化数境界で `0.0` へ潰れて
            // しまい（`frexp` が解消しようとしている精度問題そのもの
            // が再構成側に混入する）、意図した回帰検出にならない。
            let reconstructed = ldexp(m, e);
            assert_eq!(
                reconstructed, v,
                "frexp({v}) のラウンドトリップが不一致（mantissa={m}, exponent={e}）"
            );
            assert_eq!(
                m.is_sign_negative(),
                v.is_sign_negative(),
                "frexp({v}): 符号不一致"
            );
        }
    }

    /// [`WideFloat`] の乗算・加算が、オーバーフローしない通常範囲では
    /// ネイティブ `f64` 演算と一致することを確認する（回帰: `WideFloat`
    /// 導入が既存の精度を劣化させていないことの直接検証）。
    #[test]
    fn wide_float_mul_add_match_native_f64_in_normal_range() {
        let pairs: &[(f64, f64)] = &[
            (1.5, 2.5),
            (-3.0, 7.0),
            (0.1, 0.2),
            (123456.789, -0.0001234),
            (1e10, 1e-5),
        ];
        for &(a, b) in pairs {
            let wa = WideFloat::from_f64(a);
            let wb = WideFloat::from_f64(b);
            assert_eq!(
                wa.mul(wb).to_f64(),
                a * b,
                "WideFloat::mul({a}, {b}) が f64 と不一致"
            );
            assert_eq!(
                wa.add(wb).to_f64(),
                a + b,
                "WideFloat::add({a}, {b}) が f64 と不一致"
            );
        }
    }

    /// [`WideFloat`] は零オペランドとの乗算を、相手がどれほど大きな
    /// 指数を持っていても厳密に `WideFloat::ZERO` に固定する（cumprod
    /// VJP の零遮断規約。`f64` ネイティブなら `0.0 * inf = NaN` に
    /// なる状況でも `NaN` を生まないことを確認する）。
    #[test]
    fn wide_float_zero_dominates_even_with_extreme_exponent() {
        // `2^1000` 自体は `f64` の表現域内（最大 `≈ 1.8e308 ≈ 2^1024`）
        // だが、それを `WideFloat::mul` で自乗すると真の値は `2^2000`
        // となり `f64` 表現域を超える。`WideFloat` は指数を `i64` の
        // 加算として保持するのみで、この乗算自体は内部でオーバー
        // フローしない（`to_f64()` した時点で初めて inf になる）。
        let big = WideFloat::from_f64(2f64.powi(1000));
        let huge = big.mul(big);
        assert!(huge.to_f64().is_infinite());
        let zero = WideFloat::ZERO;
        let product = zero.mul(huge);
        assert!(product.is_zero());
        assert_eq!(product.to_f64(), 0.0);
    }

    /// [`WideFloat`] は中間積が `f64` 表現域を大きく超えても内部では
    /// オーバーフローしない（真の値が最終的に有限へ戻るケースで、
    /// 素朴な `f64` 乗算なら `inf` のまま復元できない状況を再現する）。
    #[test]
    fn wide_float_survives_intermediate_overflow_and_recovers() {
        let big = WideFloat::from_f64(2f64.powi(600));
        // 素朴な `f64` ならここで `big_squared` は inf になる
        // （`2^600 * 2^600 = 2^1200` は `f64` 表現域〈約 `2^1024`〉超）。
        assert!((big.to_f64() * big.to_f64()).is_infinite());
        let big_squared = big.mul(big);
        // `WideFloat` は指数を分離して保持するため、この時点でも
        // 有限（`to_f64()` すると真に表現域外なので inf になるのは
        // 正しい——ここで確認したいのは、続けて小さい係数を掛けたとき
        // に「inf のまま戻らない」現象が起きないこと）。
        let small = WideFloat::from_f64(2f64.powi(-600));
        let recovered = big_squared.mul(small);
        assert_eq!(
            recovered.to_f64(),
            2f64.powi(600),
            "big^2 * small = 2^600 へ有限で復元できるはず"
        );
    }

    /// [`WideFloat`] の指数（`i64`）が `i32` の表現域（`±2.147e9`）を大きく超えても
    /// panic せず正しく飽和することを確認する回帰テスト。
    /// 大量の要素を確保せずに「2 分累乗」で軽量に再現する: `2^70` を 25 回自乗
    /// すると指数は `70 * 2^25 ≈ 2.35e9` となり `i32::MAX` を超えるが、`i64::MAX`
    /// （`≈ 9.22e18`）には遠く及ばない。`i32` 指数なら `overflow-checks` 有効時に
    /// `+` が panic し、無効時は指数が折り返して誤った有限値を返す状況である。
    #[test]
    fn wide_float_exponent_survives_i32_overflow_without_panicking() {
        let mut acc = WideFloat::from_f64(2f64.powi(70));
        for _ in 0..25 {
            acc = acc.mul(acc); // 指数は毎回 2 倍（i64 の checked_add で panic しない）
        }
        // 真の値は `2^(70 * 2^25)` であり、これは `f64` の表現域
        // （最大 `≈ 2^1024`）を天文学的規模で超えるため、`to_f64()`
        // が符号付き `inf` へ飽和するのが数学的に正しい挙動。
        let value = acc.to_f64();
        assert!(
            value.is_infinite() && value.is_sign_positive(),
            "指数オーバーフロー後も符号付き inf へ正しく飽和するはず（実際: {value}）"
        );

        // 小さい係数を掛けて指数を大きく下げても、悪化前と同様に
        // 有限へ正しく復元できる（`WideFloat::mul` の指数飽和が
        // 以後の演算を破壊しないことの確認）。
        let tiny = WideFloat::from_f64(2f64.powi(-70));
        let mut shrink = acc;
        // 24 回掛けて指数を `70 * 2^25 - 70 * 24` 程度まで下げる
        // （それでもなお表現域外に留まる規模のため inf のまま）。
        for _ in 0..24 {
            shrink = shrink.mul(tiny);
        }
        let shrunk_value = shrink.to_f64();
        assert!(
            !shrunk_value.is_nan(),
            "指数飽和後の演算が NaN を生んではならない（実際: {shrunk_value}）"
        );
    }

    /// `cumprod_vjp_along` の統合テスト: 軸上に極端に大きい要素（`2^127`）が数千個
    /// 連続し、先頭が `0` である入力で、suffix 積の指数が `f64` 表現域外まで発散
    /// しうる状況でも backward が panic せず `NaN` を生まないことを確認する
    /// （実メモリを大量消費しない小規模な軸長で近似する）。
    /// `x[0] = 0` より後段（`a >= 1`）は排他的 prefix 積 `L[a]` が厳密に `0` を
    /// 含むため、`WideFloat::mul` の零遮断規約により勾配は厳密に `0.0` になる。
    /// `dx[0]` は `S[0]`（`x[1..]` が全て `2^127` の Horner 型後方再帰の和）そのもの
    /// で、数要素で `f64` 表現域を超えるため符号付き `inf` へ飽和するのが正しい
    /// （`0.0` や有限値へ誤って wrap しないことが主眼で、「有限または 0」を
    /// 要求するものではない）。
    #[test]
    fn cumprod_vjp_along_handles_large_magnitude_run_without_panicking() {
        const AXIS_LEN: usize = 4096;
        let mut x = vec![2f64.powi(127) as f32; AXIS_LEN];
        x[0] = 0.0;
        let input = build_tensor(x, &[AXIS_LEN]);
        let upstream = build_tensor(vec![1.0f32; AXIS_LEN], &[AXIS_LEN]);

        let dx = cumprod_vjp_along(&input, &upstream, 0);
        let dx_values = dense_vec(&dx);
        assert_eq!(dx_values.len(), AXIS_LEN);
        for (i, &v) in dx_values.iter().enumerate() {
            assert!(!v.is_nan(), "index {i} の勾配が NaN になってはならない");
        }
        for (i, &v) in dx_values.iter().enumerate().skip(1) {
            assert_eq!(
                v, 0.0,
                "index {i}: 先頭の 0 を含む prefix 積により厳密に 0.0 のはず（実際: {v}）"
            );
        }
        assert!(
            dx_values[0].is_infinite() && dx_values[0].is_sign_positive(),
            "dx[0] は真に f64 表現域外へ発散するため符号付き inf のはず（実際: {}）",
            dx_values[0]
        );
    }

    // --- Conv2d（イシュー #1764・設計 `docs/conv-ops-design.md`） ---

    /// `conv2d_direct`（`(c, kh, kw)` 昇順 `mul_add` 連鎖・padding タップ
    /// 非スキップ）と `eval::conv2d`（全ホスト im2col＋`matmul` 合成）と
    /// `conv2d_with_fallback(TestOps)`（`ops.im2col`／`col2im`／`conv2d`
    /// がすべて `Unsupported` の既定実装のため、実質
    /// `eval::im2col` → `ops.gemm_batched`〈既定合成。`TestOps::gemm` は
    /// `eval::matmul` に委譲〉→ `ops.add`〈`eval::add`〉の段階的合成）の
    /// 3 経路が bit 完全一致することを確認する（設計 doc §7・§13
    /// 「CPU bit 一致 3 点」）。
    #[test]
    fn conv2d_cpu_bit_match_direct_vs_im2col_vs_fallback() {
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let x = t(
            &(0..numel(&[1, 2, 5, 5]))
                .map(|i| (i as f32 * 0.037).sin())
                .collect::<Vec<f32>>(),
            &[1, 2, 5, 5],
        );
        let w = t(
            &(0..3 * 2 * 3 * 3)
                .map(|i| (i as f32 * 0.091).cos() * 0.5)
                .collect::<Vec<f32>>(),
            &[3, 2, 3, 3],
        );
        let b = t(&[0.1, -0.2, 0.3], &[3]);
        let out_shape =
            fandhe_ai_tensor_core::conv2d_out_shape(x.shape(), w.shape(), &params).unwrap();

        let direct = eval::conv2d_direct(&x, &w, Some(&b), &params, &out_shape);
        let via_eval = eval::conv2d(&x, &w, Some(&b), &params, &out_shape);
        let via_fallback =
            conv2d_with_fallback(&test_ops(), &x, &w, Some(&b), &params, &out_shape).unwrap();

        let d = dense_vec(&direct);
        let e = dense_vec(&via_eval);
        let f = dense_vec(&via_fallback);
        assert_eq!(d.len(), e.len());
        assert_eq!(d.len(), f.len());
        for i in 0..d.len() {
            assert_eq!(
                d[i].to_bits(),
                e[i].to_bits(),
                "conv2d_direct と eval::conv2d が bit 不一致 index={i}"
            );
            assert_eq!(
                d[i].to_bits(),
                f[i].to_bits(),
                "conv2d_direct と conv2d_with_fallback が bit 不一致 index={i}"
            );
        }
    }

    /// padding タップが `NaN`／`inf` weight でも im2col 経路と
    /// bit 一致することを確認する（設計 doc §7「罠を明記」の回帰。
    /// `conv2d_direct` は padding タップを `0.0.mul_add(w, acc)` として
    /// 明示的に実行するため、`w` が `NaN`／`inf` でもスキップせず
    /// im2col〈padding 位置に `0.0` を書き GEMM で積和〉と一致する）。
    #[test]
    fn conv2d_padding_tap_not_skipped_matches_with_nan_inf_weight() {
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        // 中心タップ（kh=1,kw=1）以外を NaN／inf にする。
        let mut w_data = vec![f32::NAN; 9];
        w_data[4] = 1.0; // (kh=1, kw=1)
        w_data[0] = f32::INFINITY;
        let w = t(&w_data, &[1, 1, 3, 3]);
        let out_shape =
            fandhe_ai_tensor_core::conv2d_out_shape(x.shape(), w.shape(), &params).unwrap();

        let direct = eval::conv2d_direct(&x, &w, None, &params, &out_shape);
        let via_eval = eval::conv2d(&x, &w, None, &params, &out_shape);
        let d = dense_vec(&direct);
        let e = dense_vec(&via_eval);
        assert_eq!(d.len(), e.len());
        for i in 0..d.len() {
            let (dv, ev) = (d[i], e[i]);
            if dv.is_nan() {
                assert!(ev.is_nan(), "index {i}: direct=NaN だが eval={ev}");
            } else {
                assert_eq!(dv.to_bits(), ev.to_bits(), "index {i}");
            }
        }
    }

    /// フォールバック階層（`im2col`／`col2im`／`conv2d` がすべて
    /// `Unsupported` のスタブ）で、`conv2d_with_fallback` が
    /// `gemm_batched` をバックエンド経由で呼ぶ（ホスト `eval::matmul`
    /// へ暗黙に落ちない）ことをカウンタで固定する（設計 doc §13）。
    #[test]
    fn conv2d_fallback_hierarchy_uses_backend_gemm_batched() {
        use std::cell::Cell;

        struct CountingOps {
            gemm_batched_calls: Cell<u32>,
        }
        impl BackendOps for CountingOps {
            fn device(&self) -> fandhe_ai_tensor_core::Device {
                fandhe_ai_tensor_core::Device::Cpu
            }
            fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::matmul(a, b))
            }
            fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::add(a, b))
            }
            fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::mul(a, b))
            }
            fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::relu(a))
            }
            fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::exp(a))
            }
            fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
                Ok(eval::tanh(a))
            }
            fn sum(
                &self,
                a: &Tensor<f32>,
                dim: Option<usize>,
            ) -> Result<Tensor<f32>, BackendError> {
                let shape = a.shape().to_vec();
                let out_shape = fandhe_ai_tensor_core::reduce_out_shape(&shape, dim)
                    .map_err(BackendError::ShapeMismatch)?;
                Ok(eval::sum(a, dim, &out_shape))
            }
            fn max(
                &self,
                a: &Tensor<f32>,
                dim: Option<usize>,
            ) -> Result<Tensor<f32>, BackendError> {
                let shape = a.shape().to_vec();
                let out_shape = fandhe_ai_tensor_core::reduce_out_shape(&shape, dim)
                    .map_err(BackendError::ShapeMismatch)?;
                Ok(eval::max(a, dim, &out_shape))
            }
            fn gemm_batched(
                &self,
                a: &Tensor<f32>,
                b: &Tensor<f32>,
            ) -> Result<Tensor<f32>, BackendError> {
                self.gemm_batched_calls
                    .set(self.gemm_batched_calls.get() + 1);
                fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm(self, a, b)
            }
        }

        let ops = CountingOps {
            gemm_batched_calls: Cell::new(0),
        };
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let w = t(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]);
        let out_shape =
            fandhe_ai_tensor_core::conv2d_out_shape(x.shape(), w.shape(), &params).unwrap();
        let out = conv2d_with_fallback(&ops, &x, &w, None, &params, &out_shape).unwrap();
        assert_eq!(out.shape(), out_shape.as_slice());
        assert!(
            ops.gemm_batched_calls.get() >= 1,
            "conv2d_with_fallback は gemm_batched をバックエンド経由で呼ぶはず"
        );
    }

    /// d_bias の `f64` 逐次加算が `f32` 逐次和と異なることを固定する
    /// （設計 doc §6.3・`.claude/rules/coding-rust.md` の「要素積を
    /// 伴わない単純な行方向和は `f64` へ直接昇格」規約。
    /// `[1e8, 1.0, -1e8]` 型の相殺列で f32 和と f64 和が乖離する
    /// 古典的なケース）。
    #[test]
    fn conv2d_d_bias_uses_f64_accumulator_not_f32() {
        // upstream: [N=3, Cout=1, Hout=1, Wout=1]。行方向 (n) の和が
        // d_bias[0] になる（`reduce_bias_grad_rows` の rank-2 契約に
        // 合わせるため、VJP 内部で `permute([0,2,3,1])` → `reshape`
        // した `[N, Cout]` を経由する）。
        let upstream = t(&[1.0e8, 1.0, -1.0e8], &[3, 1, 1, 1]);
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let input = t(&[0.0; 3], &[3, 1, 1, 1]);
        let weight = t(&[0.0], &[1, 1, 1, 1]);
        let bias = t(&[0.0], &[1]);
        let out_value = t(&[0.0; 3], &[3, 1, 1, 1]);
        let nodes = vec![leaf_node(input), leaf_node(weight), leaf_node(bias)];
        let op = Op::Conv2d {
            input: NodeId(0),
            weight: NodeId(1),
            bias: Some(NodeId(2)),
            params,
            compute_dtype: fandhe_ai_tensor_core::ScalarDType::F32,
            saved_col: None,
        };
        let grads = vjp(
            &op,
            &out_value,
            &upstream,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let d_bias = grads
            .iter()
            .find(|(id, _)| *id == NodeId(2))
            .map(|(_, g)| g)
            .expect("bias が contributions に含まれるはず");
        let f32_sum: f32 = 1.0e8_f32 + 1.0 + (-1.0e8_f32);
        let f64_sum: f32 = (1.0e8_f64 + 1.0 + (-1.0e8_f64)) as f32;
        assert_eq!(
            f32_sum, 0.0,
            "f32 逐次和は丸めで 0.0 になる契約（テスト前提）"
        );
        assert_eq!(
            f64_sum, 1.0,
            "f64 逐次和は 1.0 を保持する契約（テスト前提）"
        );
        assert_eq!(
            dense_vec(d_bias),
            vec![f64_sum],
            "d_bias は f64 逐次和（1.0）のはずで f32 逐次和（0.0）ではない"
        );
    }

    /// イシュー #2067「(a) `conv_transpose2d(x, w, None)` の値 ≡
    /// `Op::Conv2d` VJP の d_input（上流＝`x`・weight 同一）」の主
    /// テスト（設計「検証方法」§6.1）。`NaiveOps` 上では `gemm_batched`／
    /// `gemm_batched_fp32_strict` が既定合成同士で数値上区別できない
    /// ため、本テストは「転置畳み込みは通常畳み込みの随伴」という
    /// 構造の正しさ（同じ入力から同じ値が出ること）を固定する。CPU
    /// バックエンドでの override 経由の bit 一致は
    /// `crates/facade/tests/conv_transpose2d_backend_parity.rs` で
    /// 追加検証する。
    #[test]
    fn conv_transpose2d_forward_matches_conv2d_vjp_d_input() {
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // x: [1,1,2,2]（Op::Conv2d の upstream として使う）。
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let w = t(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]);

        // (1) Op::Conv2d の VJP で d_input を求める（upstream = x）。
        //     入力 shape は conv2d(input=[1,1,3,3], w) の出力が [1,1,2,2]
        //     になるよう [1,1,3,3] を使う（d_input の shape は input と
        //     同じ [1,1,3,3] になる）。
        let conv2d_input_shape = [1usize, 1, 3, 3];
        let conv2d_input = t(&[0.0; 9], &conv2d_input_shape);
        let conv2d_out_value = t(&[0.0; 4], &[1, 1, 2, 2]);
        let nodes = vec![leaf_node(conv2d_input), leaf_node(w.clone())];
        let op = Op::Conv2d {
            input: NodeId(0),
            weight: NodeId(1),
            bias: None,
            params: params.clone(),
            compute_dtype: fandhe_ai_tensor_core::ScalarDType::F32,
            saved_col: None,
        };
        let grads = vjp(
            &op,
            &conv2d_out_value,
            &x,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let d_input = grads
            .iter()
            .find(|(id, _)| *id == NodeId(0))
            .map(|(_, g)| g.clone())
            .expect("input が contributions に含まれるはず");
        assert_eq!(d_input.shape(), &conv2d_input_shape);

        // (2) Var::conv_transpose2d(x, w, None) と同じ合成を直接呼ぶ
        //     （転置畳み込みの forward は「upstream=x とした conv2d の
        //     d_input」と定義上一致する）。
        let out_shape = fandhe_ai_tensor_core::conv_transpose2d_out_shape(
            x.shape(),
            w.shape(),
            &params,
            [0, 0],
        )
        .unwrap();
        assert_eq!(out_shape, conv2d_input_shape.to_vec());
        let ct_out =
            conv_transpose2d_with_fallback(&test_ops(), &x, &w, None, &params, &out_shape).unwrap();
        assert_eq!(dense_vec(&ct_out), dense_vec(&d_input));
    }

    /// イシュー #2067「(b) `Op::ConvTranspose2d` VJP の d_input（上流＝
    /// `g`）≡ `Var::conv2d(g, w, None, …)` の forward 値」の主テスト。
    #[test]
    fn conv_transpose2d_vjp_d_input_matches_conv2d_forward() {
        let params =
            fandhe_ai_tensor_core::Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // ConvTranspose2d: input [1,1,2,2] -> output [1,1,3,3]。
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let w = t(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]);
        let out_shape = fandhe_ai_tensor_core::conv_transpose2d_out_shape(
            x.shape(),
            w.shape(),
            &params,
            [0, 0],
        )
        .unwrap();
        // 上流勾配 g（ConvTranspose2d の出力 shape と同じ [1,1,3,3]）。
        let g = t(&[1.0, 0.5, -1.0, 2.0, 0.0, 1.0, -2.0, 0.5, 3.0], &out_shape);

        let nodes = vec![leaf_node(x.clone()), leaf_node(w.clone())];
        let out_value = t(
            vec![0.0f32; out_shape.iter().product()].as_slice(),
            &out_shape,
        );
        let op = Op::ConvTranspose2d {
            input: NodeId(0),
            weight: NodeId(1),
            bias: None,
            params: params.clone(),
        };
        let grads = vjp(
            &op,
            &out_value,
            &g,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .unwrap();
        let d_input = grads
            .iter()
            .find(|(id, _)| *id == NodeId(0))
            .map(|(_, gr)| gr.clone())
            .expect("input が contributions に含まれるはず");

        // Var::conv2d(g, w, None, …) の forward（conv2d_with_fallback）
        // と一致するはず。
        let conv2d_out_shape_ =
            fandhe_ai_tensor_core::conv2d_out_shape(g.shape(), w.shape(), &params).unwrap();
        let conv2d_fwd =
            conv2d_with_fallback(&test_ops(), &g, &w, None, &params, &conv2d_out_shape_).unwrap();
        assert_eq!(d_input.shape(), conv2d_fwd.shape());
        assert_eq!(dense_vec(&d_input), dense_vec(&conv2d_fwd));
    }

    // `Op::Interpolate` VJP の overflow 回避の回帰テスト（2 件）。

    #[test]
    fn nearest_src_index_map_does_not_overflow_with_huge_in_shape_and_small_out() {
        // `outer=1`・空間軸の入力サイズが巨大（`2^63`）・出力サイズが小さい（`3`）
        // 組み合わせ。`eval::nearest_src_coord` の中間積 `dst * in_size` が `usize`
        // を overflow しうるため、`u128` 昇格で正しい添字を返すことを確認する。
        // `in_size` は `i32::MAX` を超え `pos as i32` は意図的な切り詰めになる
        // （VJP 分岐が事前に `sp_in_numel <= i32::MAX` を検査する契約の範囲外）。
        // ここで検証するのは中間積が overflow せず `pos as i32` 到達前に panic
        // しないことのみ。
        let in_size = 1usize << 63;
        let index = nearest_src_index_map(&[1, in_size], &[1, 3], 1, 1);
        assert_eq!(index.shape(), &[1, 3]);
        let data = eval::dense_vec_i32(&index);
        assert_eq!(data.len(), 3);
    }

    #[test]
    fn interpolate_vjp_empty_leading_axis_with_huge_size_does_not_panic() {
        // `Op::Interpolate` VJP の `outer == 0` 早期 return 経路を `vjp` 経由で
        // 直接検証する。`outer == 0` のまま `nearest_src_index_map` を呼ぶと
        // `size=[usize::MAX]` 等で `sp_out_numel` が巨大になり capacity overflow
        // panic しうる。
        let input_shape = vec![0usize, 1];
        let input = build_tensor(Vec::new(), &input_shape);
        let nodes = vec![leaf_node(input)];
        let op = Op::Interpolate {
            input: NodeId(0),
            size: vec![usize::MAX],
            mode: fandhe_ai_tensor_core::InterpolateMode::Nearest,
        };
        let out_value = build_tensor(Vec::new(), &[0, usize::MAX]);
        let upstream = build_tensor(Vec::new(), &[0, usize::MAX]);

        let contributions = vjp(
            &op,
            &out_value,
            &upstream,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .expect("outer==0 の場合 panic せず成功するはず");
        assert_eq!(contributions.len(), 1);
        let (node, d_input) = &contributions[0];
        assert_eq!(*node, NodeId(0));
        assert_eq!(d_input.shape(), &input_shape);
        assert_eq!(d_input.numel(), 0);
    }

    /// 空間軸が **2 軸**（`usize::MAX` と `2`）の入力 `[0, usize::MAX, 2]` でも、
    /// `outer == 0` の早期 return が積計算より前にあるため panic せずゼロ勾配を
    /// 返すことの回帰テスト。上の
    /// `interpolate_vjp_empty_leading_axis_with_huge_size_does_not_panic` は空間軸が
    /// 1 軸のみで積計算を経由しない。
    ///
    /// 本テストは `vjp()` を `Var::interpolate`（`interpolate_out_shape` による
    /// 事前検査を経由する通常経路）ではなく直接呼ぶ。この入力・`size` の組合せは
    /// `ops_shape.rs::interpolate_out_shape`（`nonzero_dims` 検査）が事前拒否するため
    /// 通常経路では到達しないが、`vjp()` が「呼び出し元が検査済み」という不変条件に
    /// 暗黙に依存せず独立に安全側へ倒れることを担保する（多層防御。
    /// `interpolate_vjp_nonempty_leading_axis_with_overflowing_spatial_product_returns_error`
    /// と同じ設計判断）。
    #[test]
    fn interpolate_vjp_empty_leading_axis_with_overflowing_spatial_product_does_not_panic() {
        let input_shape = vec![0usize, usize::MAX, 2];
        let input = build_tensor(Vec::new(), &input_shape);
        let nodes = vec![leaf_node(input)];
        let op = Op::Interpolate {
            input: NodeId(0),
            size: vec![usize::MAX, 2],
            mode: fandhe_ai_tensor_core::InterpolateMode::Nearest,
        };
        let out_value = build_tensor(Vec::new(), &input_shape);
        let upstream = build_tensor(Vec::new(), &input_shape);

        let contributions = vjp(
            &op,
            &out_value,
            &upstream,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .expect("outer==0 の場合、空間軸積が overflow する組み合わせでも panic せず成功するはず");
        assert_eq!(contributions.len(), 1);
        let (node, d_input) = &contributions[0];
        assert_eq!(*node, NodeId(0));
        assert_eq!(d_input.shape(), &input_shape);
        assert_eq!(d_input.numel(), 0);
    }

    /// `outer != 0`（`outer == 0` ガード通過後）の経路で、`sp_in_numel`／
    /// `sp_out_numel` の計算が無検査 `.iter().product()` のままだと overflow しうる
    /// ことの回帰テスト。
    ///
    /// `Var::interpolate`／`Tensor::broadcast_to` を経由する通常の構築経路では
    /// shape 全体の積オーバーフロー検査が事前に行われ、`outer != 0` のとき空間軸
    /// だけの部分積が単独で overflow する状態は構築不能。本テストはその不変条件を
    /// 迂回し、`vjp()` 自身が呼び出し元の検査を前提とせず自前でも overflow を検査する
    /// ことを直接確認する（`TapeNode` を直接構築し、`shape` にだけ検査を経ていない
    /// 巨大値を注入する。`Op::Interpolate` の VJP 分岐は `nodes[input.0].value` を
    /// 参照せず `.shape` のみを読むため、`value` は軽量なダミーで構わない）。
    #[test]
    fn interpolate_vjp_nonempty_leading_axis_with_overflowing_spatial_product_returns_error() {
        // 空間軸 2 本の積 `(1<<32) * (1<<32) == 1<<64` は 64bit `usize`
        // の範囲（`usize::MAX == (1<<64) - 1`）をちょうど 1 超え
        // overflow する。先頭軸は `1`（`outer == 1` で非ゼロ）。
        let input_shape = vec![1usize, 1usize << 32, 1usize << 32];
        let dummy_value = Tensor::scalar(0.0f32);
        let node = TapeNode {
            op: Op::Leaf,
            shape: input_shape.clone(),
            value: std::cell::OnceCell::from(dummy_value),
            lazy_chain_size: 0,
            recompute: false,
            recompute_failed: std::cell::Cell::new(false),
            requires_grad: true,
            fp32_strict: false,
            low_precision: false,
            no_create_graph: false,
            ticket: None,
        };
        let nodes = vec![node];
        let op = Op::Interpolate {
            input: NodeId(0),
            size: vec![3, 3],
            mode: fandhe_ai_tensor_core::InterpolateMode::Nearest,
        };
        let out_shape = vec![1usize, 3, 3];
        let out_value = build_tensor(vec![0.0f32; 9], &out_shape);
        let upstream = build_tensor(vec![0.0f32; 9], &out_shape);

        let err = vjp(
            &op,
            &out_value,
            &upstream,
            &nodes,
            &test_ops(),
            None,
            TapeId::for_test(0),
            0,
        )
        .expect_err(
            "outer != 0 でも空間軸の部分積 overflow は panic ではなく \
             型付きエラーを返すはず",
        );
        assert!(
            matches!(err, AutodiffError::Shape(ShapeError::ElementCountOverflow)),
            "sp_in_numel の checked_mul overflow は ElementCountOverflow を返すはず（実際: {err:?}）"
        );
    }
}

#[cfg(test)]
mod extremum_mask_tests {
    //! `extremum_first_match_mask`／`extremum_all_match_mask` が 1 階 VJP
    //! （`g = 1`）の非ゼロ位置・`1/k` と一致することの固定（イシュー #3789）。
    use super::*;

    fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
        build_tensor(data, shape)
    }

    fn out_of(input: &Tensor<f32>, dim: Option<usize>, is_max: bool) -> Tensor<f32> {
        let data = dense_vec(input);
        let shape = input.shape().to_vec();
        let pick = |it: &mut dyn Iterator<Item = f32>| -> f32 {
            let mut best: Option<f32> = None;
            for v in it {
                if v.is_nan() {
                    return f32::NAN;
                }
                best = Some(match best {
                    None => v,
                    Some(b) if (is_max && v > b) || (!is_max && v < b) => v,
                    Some(b) => b,
                });
            }
            best.unwrap_or(f32::NAN)
        };
        match dim {
            None => build_tensor(vec![pick(&mut data.iter().copied())], &[]),
            Some(axis) => {
                let outer: usize = shape[..axis].iter().product();
                let len = shape[axis];
                let inner: usize = shape[axis + 1..].iter().product();
                let mut out = Vec::new();
                for o in 0..outer {
                    for i in 0..inner {
                        out.push(pick(&mut (0..len).map(|a| data[(o * len + a) * inner + i])));
                    }
                }
                let mut os = shape.clone();
                os.remove(axis);
                build_tensor(out, &os)
            }
        }
    }

    fn cases() -> Vec<(Vec<f32>, Vec<usize>)> {
        vec![
            (vec![1.0, 3.0, 3.0, -2.0, 3.0, 0.5], vec![2, 3]),
            (vec![0.0, -0.0, 0.0, -0.0], vec![2, 2]),
            (vec![f32::NAN, 1.0, 2.0, 2.0], vec![2, 2]),
            (vec![5.0, 1.0, 5.0, 2.0, 5.0, 5.0, 0.0, 5.0], vec![2, 2, 2]),
        ]
    }

    #[test]
    fn first_match_mask_equals_first_order_nonzero_positions() {
        for (data, shape) in cases() {
            let x = t(data, &shape);
            for dim in std::iter::once(None).chain((0..shape.len()).map(Some)) {
                for is_max in [true, false] {
                    let out = out_of(&x, dim, is_max);
                    let g = build_tensor(vec![1.0; out.numel()], out.shape());
                    let want = dense_vec(&extremum_first_match_vjp(&x, dim, &out, &g));
                    let got = extremum_first_match_mask(&x, dim, &out);
                    let want_mask: Vec<bool> = want.iter().map(|&v| v != 0.0).collect();
                    assert_eq!(
                        got,
                        want_mask,
                        "dim={dim:?} max={is_max} data={:?}",
                        dense_vec(&x)
                    );
                }
            }
        }
    }

    #[test]
    fn all_match_mask_and_k_equal_first_order_shares() {
        for (data, shape) in cases() {
            let x = t(data, &shape);
            for dim in std::iter::once(None).chain((0..shape.len()).map(Some)) {
                for is_max in [true, false] {
                    let out = out_of(&x, dim, is_max);
                    let g = build_tensor(vec![1.0; out.numel()], out.shape());
                    let want = dense_vec(&extremum_even_split_vjp(&x, dim, &out, &g));
                    let (mask, k) = extremum_all_match_mask(&x, dim, &out);
                    for (i, &w) in want.iter().enumerate() {
                        assert_eq!(mask[i], w != 0.0, "mask i={i} dim={dim:?}");
                        let share = if mask[i] { 1.0f32 / k[i] } else { 0.0 };
                        assert_eq!(share.to_bits(), w.to_bits(), "share i={i} dim={dim:?}");
                        assert!(k[i] >= 1.0);
                    }
                }
            }
        }
    }

    /// イシュー #4837: 専用経路が `Unsupported`（`NaiveOps`）のとき汎用経路へ落ち、padding 行が 0 になる。
    #[test]
    fn embedding_backward_falls_back_when_unsupported() {
        let ops = crate::default_ops::NaiveOps;
        let index = Tensor::<i32>::new(vec![1, 1, 1, 1, 0, 0], &[3, 2]).unwrap();
        let up = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let got = embedding_backward_with_fallback(&ops, &index, &up, &[2, 2], Some(0)).unwrap();
        assert_eq!(got.host_slice().as_ref(), &[0.0, 0.0, 4.0, 6.0]);
    }

    /// `embedding_forward` だけを差し替える mock（他の必須メソッドは `NaiveOps` へ委譲）。
    struct FwdMock(fn() -> Result<Tensor<f32>, BackendError>);

    impl BackendOps for FwdMock {
        fn device(&self) -> fandhe_ai_tensor_core::Device {
            fandhe_ai_tensor_core::Device::Cpu
        }
        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.gemm(a, b)
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.add(a, b)
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.mul(a, b)
        }
        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.relu(a)
        }
        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.exp(a)
        }
        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.tanh(a)
        }
        fn sum(&self, a: &Tensor<f32>, d: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.sum(a, d)
        }
        fn max(&self, a: &Tensor<f32>, d: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            crate::default_ops::NaiveOps.max(a, d)
        }
        fn embedding_forward(
            &self,
            _weight: &Tensor<f32>,
            _ids: &Tensor<i32>,
        ) -> Result<Tensor<f32>, BackendError> {
            (self.0)()
        }
    }

    fn fwd_fixture() -> (Tensor<f32>, Tensor<i32>, Tensor<i32>) {
        let w = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let ids = Tensor::<i32>::new(vec![2, 0], &[2]).unwrap();
        let nd = Tensor::<i32>::new(vec![2, 2, 0, 0], &[2, 2]).unwrap();
        (w, ids, nd)
    }

    /// イシュー #4897: 専用経路が `Unsupported`（`NaiveOps`）のとき gather へ落ち、値が正しい。
    #[test]
    fn embedding_forward_falls_back_when_unsupported() {
        let (w, ids, nd) = fwd_fixture();
        let ops = crate::default_ops::NaiveOps;
        let got = embedding_forward_with_fallback(&ops, &w, Some(&ids), &nd, &[2, 2]).unwrap();
        assert_eq!(got.host_slice().as_ref(), &[5.0, 6.0, 1.0, 2.0]);
    }

    /// イシュー #4897: `Unsupported` 以外のエラーは gather へ落とさず伝播する。
    #[test]
    fn embedding_forward_propagates_other_errors() {
        let (w, ids, nd) = fwd_fixture();
        let ops = FwdMock(|| Err(BackendError::InvalidArgument("boom".to_string())));
        assert!(matches!(
            embedding_forward_with_fallback(&ops, &w, Some(&ids), &nd, &[2, 2]),
            Err(AutodiffError::Backend(BackendError::InvalidArgument(_)))
        ));
    }

    /// イシュー #4897: 専用経路が誤った形を返したら `ShapeMismatch`（fail-closed）。
    #[test]
    fn embedding_forward_rejects_wrong_shape() {
        let (w, ids, nd) = fwd_fixture();
        let ops = FwdMock(|| Ok(Tensor::<f32>::zeros(&[1, 2]).unwrap()));
        assert!(matches!(
            embedding_forward_with_fallback(&ops, &w, Some(&ids), &nd, &[2, 2]),
            Err(AutodiffError::Backend(BackendError::ShapeMismatch(_)))
        ));
    }

    /// イシュー #4897: 専用経路が正しい形を返せばその値を採用する（gather に落ちない）。
    #[test]
    fn embedding_forward_uses_specialized_value_and_none_uses_gather() {
        let (w, ids, nd) = fwd_fixture();
        let ops = FwdMock(|| Ok(Tensor::<f32>::zeros(&[2, 2]).unwrap()));
        let got = embedding_forward_with_fallback(&ops, &w, Some(&ids), &nd, &[2, 2]).unwrap();
        assert_eq!(got.host_slice().as_ref(), &[0.0; 4]);
        let got = embedding_forward_with_fallback(&ops, &w, None, &nd, &[2, 2]).unwrap();
        assert_eq!(got.host_slice().as_ref(), &[5.0, 6.0, 1.0, 2.0]);
    }

    fn assert_same_bits(a: &Tensor<f32>, b: &Tensor<f32>) {
        assert_eq!(a.shape(), b.shape());
        for (x, y) in a.host_slice().iter().zip(b.host_slice().iter()) {
            if x.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    /// イシュー #4847: dw の N 軸縮約が旧経路（`reduce_batch_axes_f64`）と bit 一致する。
    #[test]
    fn conv2d_dw_from_col_matches_old_reduce() {
        let ops = crate::default_ops::NaiveOps;
        for &groups in &[1usize, 2] {
            for &k in &[3usize, 5, 7] {
                for &n in &[1usize, 2, 3] {
                    let (cout_g, p) = (3usize, 5usize);
                    let k_g = 2 * k;
                    let mut gv: Vec<f32> = (0..n * groups * cout_g * p)
                        .map(|i| ((i as f32) * 0.37).sin() * 10.0)
                        .collect();
                    let cv: Vec<f32> = (0..n * groups * k_g * p)
                        .map(|i| ((i as f32) * 0.11).cos() * 7.0)
                        .collect();
                    if n == 3 {
                        gv[0] = f32::NAN;
                        gv[1] = f32::INFINITY;
                        gv[2] = -0.0;
                    }
                    let g4 = t(gv, &[n, groups, cout_g, p]);
                    let col = t(cv, &[n, groups, k_g, p]);
                    let wshape = [groups * cout_g, k_g];
                    let got =
                        conv2d_dw_from_col(&ops, &g4, &col, groups, cout_g, k_g, &wshape).unwrap();
                    let full = ops
                        .gemm_batched_fp32_strict(&g4, &transpose_last2(&col))
                        .unwrap();
                    let old = reduce_batch_axes_f64(&full, &[groups, cout_g, k_g])
                        .unwrap()
                        .reshape(&wshape)
                        .unwrap();
                    assert_same_bits(&got, &old);
                }
            }
        }
    }
}
