//! 常駐学習チェーンの MultiheadAttention ノード（イシュー #4390。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! `train_chain::train_step_device_chain_nodes_once` が、`ResidentChainNode::MultiheadAttention` を含む
//! ノード列を受け取ったとき、事前検証（[`DeviceParamStore::plan_mha_train_chain`]）・encode・SGD 更新を
//! ここへ委ねる。Linear・LayerNorm だけの列の経路は一切変えない（`train_chain.rs` 本体の確保再利用・
//! Graph capture・活性化部品とは独立した専用経路）。部品は `BackendOps::multihead_attention_forward_device_tracked`・
//! `multihead_attention_backward_device_tracked`（CPU のみ実装。CUDA・Metal・ROCm は既定の `Unsupported`）。
//! 入出力はデバイスバッファのまま、ホストへ実体化しない。
//!
//! # 範囲（本 issue の線引き）
//! - MHA だけのノード列（連続可）・損失は MSE（mean）・更新は SGD（momentum・nesterov は `step()` と同じ
//!   前提条件）。入力 `x`・目標 `y` は rank 3 `[B, L, E]`。Linear・LayerNorm・Conv2d との混在、CrossEntropy、
//!   Adam 系は `Unsupported`／`InvalidArgument`。
//! - 中間バッファの step 間再利用・`_into` 版・Graph capture は使わない（毎 step 確保。最適化は後続）。
//!   新しい `PART_*`（能力ラッチ）は足さない。
//!
//! # 失敗の境界（A08）
//! - 検査（テープ一致・bias の all-or-none・形状・パラメータの被覆と重複・損失と optimizer の種別）は
//!   デバイス演算の発行前に済ませ、`self` を変えない。
//! - 最初の勾配書き込み（最終層の backward の成功）より前の `Unsupported`（forward・損失・最終層の backward）は
//!   そのまま返し poison しない（facade の Tape 経路への全体フォールバック条件）。書き込み後の
//!   `Unsupported` は `KernelLaunchFailed` へ変換する（書き込み前と区別する。LayerNorm・Conv2d と同じ）。
//!   それ以外の失敗は poison する。encode 済みの GPU 処理が参照しうる中間バッファは `train_chain_hold`
//!   へ退避する。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    BackendOps, MhaBackwardGradOffsets, MhaForwardDeviceParams, MseReduction, SgdStepConfig,
    ShapeError,
};

use crate::grad::mse_loss_scale;
use crate::optim::resident_input::{ResidentInput, TrainStepLoss};
use crate::tape::Tape;
use crate::var::Reduction;

use super::super::DeviceParamStore;
use super::super::train_chain_optim::ResidentChainOptimizer;
use super::{ChainLoss, ChainMode, EncodeFailure, ResidentChainNode, invalid};

/// 検査済みの MHA 1 層分の計画（q・k・v・out の store 内スロットと head 数）。
#[derive(Debug, Clone, Copy)]
struct MhaPlan {
    w: [usize; 4],
    b: Option<[usize; 4]>,
    num_heads: usize,
}

/// encode が生成した中間バッファ（層出力・dPred・層ごとの dx）。成功・失敗とも store が step の完了
/// （次の step の確定）まで保持する（encode 済みの GPU 処理が参照しうるため。CPU では単なる所有）。
#[derive(Default)]
struct MhaScratch {
    outs: Vec<DeviceBuffer<f32>>,
    loss: Option<DeviceBuffer<f32>>,
    dpred: Option<DeviceBuffer<f32>>,
    dxs: Vec<DeviceBuffer<f32>>,
}

impl MhaScratch {
    /// `(loss, 退避する全バッファ)`。
    fn into_parts(self) -> (Option<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>) {
        let mut hold = self.outs;
        hold.extend(self.dpred);
        hold.extend(self.dxs);
        (self.loss, hold)
    }
}

fn unsupported(msg: &str) -> BackendError {
    BackendError::Unsupported(format!("DeviceParamStore::train_step_device_chain: {msg}"))
}

impl DeviceParamStore {
    /// encode より前の事前検証。`self` を変更しない。`x`・`y` は rank 3 `[B, L, E]` で同形。
    fn plan_mha_train_chain<'t>(
        &self,
        tape: &Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
    ) -> Result<Vec<MhaPlan>, BackendError> {
        if mode.loss_kind != ChainLoss::Mse {
            return Err(invalid(
                "a MultiheadAttention chain supports only MSE (CrossEntropy needs rank-2 logits; the token-wise CE semantics is pending an owner decision, #4489)"
                    .to_string(),
            ));
        }
        if !matches!(mode.optimizer, ResidentChainOptimizer::Sgd(_)) {
            return Err(invalid(
                "a MultiheadAttention chain supports only SGD updates".to_string(),
            ));
        }
        let mut plans = Vec::with_capacity(nodes.len());
        let mut seen = vec![false; self.layout.len()];
        for node in nodes {
            let ResidentChainNode::MultiheadAttention {
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                num_heads,
            } = node
            else {
                return Err(unsupported(
                    "mixing MultiheadAttention with other nodes is not supported",
                ));
            };
            let ws = [*q_weight, *k_weight, *v_weight, *out_weight];
            let bs = [*q_bias, *k_bias, *v_bias, *out_bias];
            if ws.iter().any(|w| w.tape_id != tape.id)
                || bs.iter().flatten().any(|b| b.tape_id != tape.id)
            {
                return Err(BackendError::TapeMismatch);
            }
            if bs.iter().any(Option::is_some) != bs.iter().all(Option::is_some) {
                return Err(invalid(
                    "biases must be all present or all absent".to_string(),
                ));
            }
            // store_id とスロット範囲の検査（別 store のリーフ・範囲外は型付きエラー）。
            for w in ws {
                self.checked_resident_buffer(w.store_id, w.slot)?;
            }
            for b in bs.iter().flatten() {
                self.checked_resident_buffer(b.store_id, b.slot)?;
            }
            let w = ws.map(|l| l.slot);
            let b = bs[0].map(|_| bs.map(|l| l.map_or(0, |l| l.slot)));
            for slot in w.into_iter().chain(b.into_iter().flatten()) {
                match seen.get_mut(slot) {
                    Some(flag) if !*flag => *flag = true,
                    Some(_) => {
                        return Err(invalid(format!(
                            "parameter slot {slot} is used more than once (weight tying is \
                             unsupported)"
                        )));
                    }
                    None => {
                        return Err(invalid(format!("parameter slot {slot} is out of range")));
                    }
                }
            }
            plans.push(MhaPlan {
                w,
                b,
                num_heads: *num_heads,
            });
        }
        if plans.is_empty() {
            return Err(invalid("steps must not be empty".to_string()));
        }
        if seen.iter().any(|s| !s) {
            return Err(unsupported(
                "steps do not cover every parameter of the store (the gradient workspace would \
                 keep stale values)",
            ));
        }
        let xs = x.shape();
        if xs.len() != 3 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 3,
                actual: xs.len(),
            }));
        }
        if xs.contains(&0) {
            return Err(unsupported("an empty batch or sequence is not supported"));
        }
        let e = xs[2];
        // `x` の要素数・scores（B*H*L*L）の積が usize に収まること（部品も検査し直すが、書き込み前に拒否する）。
        let numel = xs.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or(
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow),
        )?;
        for p in &plans {
            if p.num_heads == 0 || !e.is_multiple_of(p.num_heads) {
                return Err(invalid(
                    "embed_dim must be a positive multiple of num_heads".to_string(),
                ));
            }
            [xs[0], p.num_heads, xs[1], xs[1]]
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or(BackendError::ShapeMismatch(
                    ShapeError::ElementCountOverflow,
                ))?;
            for &slot in &p.w {
                if self.layout[slot].shape != [e, e] {
                    return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                        lhs: self.layout[slot].shape.clone(),
                        rhs: vec![e, e],
                    }));
                }
            }
            for &slot in p.b.iter().flatten() {
                if self.layout[slot].shape != [e] {
                    return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                        lhs: self.layout[slot].shape.clone(),
                        rhs: vec![e],
                    }));
                }
            }
        }
        if y.shape() != xs {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: y.shape().to_vec(),
                rhs: xs.to_vec(),
            }));
        }
        // MSE（mean）の scale は y の全要素数で割る（rank 3。rank 2 の `m * n_last` と同じ「全要素数」）。
        if numel == 0 {
            return Err(unsupported("an empty batch or sequence is not supported"));
        }
        Ok(plans)
    }

    /// `ResidentChainNode::MultiheadAttention` を含むノード列の 1 回分（待機・再試行なし）。
    /// forward → MSE（mean）→ MSE backward → 最終層から逆順の MHA backward → SGD の順に encode する。
    pub(super) fn train_step_mha_chain_once<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
    ) -> Result<TrainStepLoss, BackendError> {
        self.precheck_train_chain_common(tape, x, y, mode)?;
        let plans = self.plan_mha_train_chain(tape, x, y, nodes, mode)?;
        let ResidentChainOptimizer::Sgd(config) = mode.optimizer else {
            return Err(invalid(
                "a MultiheadAttention chain supports only SGD updates".to_string(),
            ));
        };
        // groups ありはチェーン非対応（最初の確保・書き込みより前に `Unsupported`。facade の Tape 経路へ
        // 全体フォールバックしてそこで group が効く。#3837）。
        if self.has_slot_groups() {
            return Err(unsupported(
                "param groups are not supported on the chain path",
            ));
        }
        let use_momentum = config.momentum != 0.0;
        let is_first_step = !self.sgd_used;
        let ops = tape.ops();
        let mem = ops
            .memory_ops()
            .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
        let numel: usize = x.shape().iter().product();
        let scale = mse_loss_scale(1.0, numel, Reduction::Mean);

        // 勾配バッファを先に確保し、そのあとで velocity を確定する（新規確保した velocity は、poison せず
        // 戻る失敗経路で `None` へ戻す。残すと `sgd_used == false` のまま velocity だけ在り、次回以降の
        // momentum 構成検査が「途中変更」と誤判定してストアが固着する）。
        let mut grad = match self.train_chain_grad.take() {
            Some(g) if g.shape() == [self.total_numel] => g,
            _ => mem.alloc_zeroed(&[self.total_numel])?,
        };
        let velocity_is_new = use_momentum && self.velocity.is_none();
        if velocity_is_new {
            match mem.alloc_zeroed(&[self.total_numel]) {
                Ok(v) => self.velocity = Some(v),
                Err(e) => {
                    self.train_chain_grad = Some(grad);
                    return Err(e);
                }
            }
        }
        // 非 capture チェーンの実行区間を、同じ ordinal の別スレッド capture と排他する（#3596）。関数を
        // 抜けるまで保持する（RAII）。取得は書き込み前なので、一過性の衝突・未対応は何も変えずに返す。
        let _chain_scope = match ops.begin_device_chain_scope() {
            Ok(scope) => scope,
            Err(e) => {
                self.train_chain_grad = Some(grad);
                if matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                ) {
                    if velocity_is_new {
                        self.velocity = None;
                    }
                } else {
                    self.poisoned.store(true, Ordering::SeqCst);
                }
                return Err(e);
            }
        };

        // 直前の loss バッファは捨てずに退避する（managed 配置では drop がイベント完了待ちを伴いうる）。
        // 古い `TrainStepLoss` ハンドルは世代を進めて失効させる（loss バッファを差し替える step の契約）。
        let mut hold: Vec<DeviceBuffer<f32>> = Vec::new();
        if let Some(old) = self.train_chain_loss.take() {
            hold.push(old);
            self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        }
        let mut scratch = MhaScratch::default();
        let encoded = self.encode_mha_chain(ops, (x, y), &plans, &mut grad, scale, &mut scratch);
        self.train_chain_grad = Some(grad);
        if let Err((e, written)) = encoded {
            let (loss, bufs) = scratch.into_parts();
            hold.extend(loss);
            hold.extend(bufs);
            self.train_chain_hold = hold;
            // 書き込み前の `Unsupported`・一時的な capture 衝突だけが「何も変わっていない」ことを保証できる。
            let unchanged = !written
                && matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                );
            if !unchanged {
                self.poisoned.store(true, Ordering::SeqCst);
            } else if velocity_is_new {
                self.velocity = None;
            }
            // 勾配書き込み後の `Unsupported` は実行途中の失敗（store は poison 済み）であり、書き込み前の
            // `Unsupported`（Tape 経路への全体フォールバック条件）と区別するため `KernelLaunchFailed` へ変換する。
            if written && let BackendError::Unsupported(msg) = &e {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "DeviceParamStore::train_step_device_chain: a MultiheadAttention component \
                     reported Unsupported after the gradient write (not a pre-write Unsupported; \
                     do not fall back): {msg}"
                )));
            }
            return Err(e);
        }
        let (loss_opt, bufs) = scratch.into_parts();
        hold.extend(bufs);
        let Some(loss) = loss_opt else {
            self.train_chain_hold = hold;
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(invalid(
                "loss buffer is missing (internal error)".to_string(),
            ));
        };

        // `train_chain_grad` は直前に `Some` を入れたため常に在る。None は内部矛盾として拒否する。
        let grad_ref = self
            .train_chain_grad
            .as_ref()
            .ok_or_else(|| invalid("gradient workspace is missing (internal error)".to_string()))?;
        let step_config = SgdStepConfig {
            lr: config.lr,
            momentum: config.momentum,
            dampening: config.dampening,
            weight_decay: config.weight_decay,
            nesterov: config.nesterov,
            is_first_step,
        };
        let velocity_ref = if use_momentum {
            self.velocity.as_mut()
        } else {
            None
        };
        if let Err(e) = ops.sgd_step_device_tracked(
            &mut self.params,
            grad_ref,
            velocity_ref,
            &step_config,
            &self.failure_token,
        ) {
            // `step()` と同じ: capture 競合は params 未変更の一過性エラーで poison しない。encode 済みの
            // GPU 処理が実行中でありうるため、中間バッファ・loss は解放せず退避する。
            hold.push(loss);
            self.train_chain_hold = hold;
            if !matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                self.poisoned.store(true, Ordering::SeqCst);
            } else if velocity_is_new {
                self.velocity = None;
            }
            // 勾配ワークスペースは書き込み済みのため、`Unsupported` をそのまま返すと書き込み前の
            // `Unsupported` と区別できない。実行時エラーへ変換する。
            if let BackendError::Unsupported(msg) = &e {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "DeviceParamStore::train_step_device_chain: SGD update is unsupported after \
                     the gradient write (not a pre-write Unsupported; do not fall back): {msg}"
                )));
            }
            return Err(e);
        }
        self.sgd_used = true;
        self.step_count += 1;
        self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        // この step の勾配ワークスペースは更新に使われた（`read_train_chain_grads` が返してよい）。
        self.train_chain_grad_fresh = true;
        self.train_chain_loss = Some(loss);
        self.train_chain_host_loss = None;
        self.train_chain_hold = hold;
        Ok(TrainStepLoss::new(
            self.store_id,
            self.train_chain_generation,
        ))
    }

    /// forward → MSE → MSE backward → 逆順の MHA backward を積む。`Err((e, written))` の `written` は
    /// 勾配バッファへ 1 回以上書いたか（部品は all-or-nothing なので、成功した backward 呼び出しの後だけ真）。
    fn encode_mha_chain(
        &self,
        ops: &dyn BackendOps,
        (x, y): (&ResidentInput, &ResidentInput),
        plans: &[MhaPlan],
        grad: &mut DeviceBuffer<f32>,
        scale: f32,
        scratch: &mut MhaScratch,
    ) -> Result<(), EncodeFailure> {
        let token = &self.failure_token;
        let mut written = false;
        // パラメータのビュー（forward・backward で共有）と、勾配バッファ内の offset。
        let views = |p: &MhaPlan| -> Result<MhaForwardDeviceParams<'_>, BackendError> {
            let view = |slot: usize| -> Result<DeviceBufferView<'_>, BackendError> {
                self.checked_resident_buffer(self.store_id, slot)
            };
            let bias = |i: usize| -> Result<Option<DeviceBufferView<'_>>, BackendError> {
                p.b.map(|b| view(b[i])).transpose()
            };
            Ok(MhaForwardDeviceParams {
                q_weight: view(p.w[0])?,
                q_bias: bias(0)?,
                k_weight: view(p.w[1])?,
                k_bias: bias(1)?,
                v_weight: view(p.w[2])?,
                v_bias: bias(2)?,
                out_weight: view(p.w[3])?,
                out_bias: bias(3)?,
                num_heads: p.num_heads,
            })
        };
        let offsets = |p: &MhaPlan| -> MhaBackwardGradOffsets {
            let off = |slot: usize| self.layout[slot].offset;
            let boff = |i: usize| p.b.map(|b| off(b[i]));
            MhaBackwardGradOffsets {
                q_weight: off(p.w[0]),
                q_bias: boff(0),
                k_weight: off(p.w[1]),
                k_bias: boff(1),
                v_weight: off(p.w[2]),
                v_bias: boff(2),
                out_weight: off(p.w[3]),
                out_bias: boff(3),
            }
        };

        // forward。
        for p in plans {
            let params = views(p).map_err(|e| (e, written))?;
            let src = scratch.outs.last().unwrap_or_else(|| x.buffer());
            let out = ops
                .multihead_attention_forward_device_tracked(src, &params, token)
                .map_err(|e| (e, written))?;
            scratch.outs.push(out);
        }
        let n_layers = plans.len();
        let pred = &scratch.outs[n_layers - 1];
        scratch.loss = Some(
            ops.mse_loss_device_tracked(pred, y.buffer(), MseReduction::Mean, token)
                .map_err(|e| (e, written))?,
        );
        scratch.dpred = Some(
            ops.mse_loss_backward_device_tracked(pred, y.buffer(), scale, token)
                .map_err(|e| (e, written))?,
        );
        // backward（最終層から逆順）。上流勾配は最終層なら dPred、それ以外は直後の層の dx。
        for i in (0..n_layers).rev() {
            let params = views(&plans[i]).map_err(|e| (e, written))?;
            let src = if i == 0 {
                x.buffer()
            } else {
                &scratch.outs[i - 1]
            };
            let up = match scratch.dxs.last() {
                Some(dx) => dx,
                None => scratch.dpred.as_ref().ok_or_else(|| {
                    (
                        invalid("dPred is missing (internal error)".to_string()),
                        written,
                    )
                })?,
            };
            let dx = ops
                .multihead_attention_backward_device_tracked(
                    src,
                    up,
                    &params,
                    grad,
                    &offsets(&plans[i]),
                    token,
                )
                .map_err(|e| (e, written))?;
            written = true;
            scratch.dxs.push(dx);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    //! 記録型モックによる CI テスト（イシュー #4390）。数値は検証しない（CPU 部品との bit 一致は
    //! `backend-cpu/tests/mha_backward_device_parity.rs` が担う）。ここでは事前検証の拒否・呼び出しの構造・
    //! 失敗の境界（書き込み前後・poison・退避）を固定する。
    use super::super::ResidentLeaf;
    use super::*;
    use crate::optim::sgd::SgdConfig;
    use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
    use fandhe_ai_tensor_core::{Activation, Device, DispatchFailureCell, Tensor};
    use std::any::Any;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        None,
        /// forward が `Unsupported`（どの書き込みよりも前）。
        FwdUnsupported,
        /// `n` 回目（0 始まり）の backward 呼び出しが `Unsupported`。0 回目は最終層（書き込み前）、
        /// 1 回目以降は書き込み後。
        BwdUnsupported(usize),
        /// SGD 段が `Unsupported`（勾配書き込み後）。
        SgdUnsupported,
    }

    #[derive(Default)]
    struct Counters {
        fwd: AtomicUsize,
        mse: AtomicUsize,
        mse_bwd: AtomicUsize,
        bwd: AtomicUsize,
        sgd: AtomicUsize,
        offsets: Mutex<Vec<MhaBackwardGradOffsets>>,
        /// backward が受けた入力のバッファ形状。
        bwd_shapes: Mutex<Vec<Vec<usize>>>,
    }

    struct Rec {
        c: Arc<Counters>,
        fault: Fault,
    }

    struct H(std::cell::RefCell<Vec<f32>>);
    impl std::fmt::Debug for H {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("H")
        }
    }
    impl BufferHandle for H {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn buf(shape: &[usize], fill: f32) -> DeviceBuffer<f32> {
        let numel: usize = shape.iter().product();
        let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(vec![fill; numel])));
        DeviceBuffer::new(Device::Cpu, shape.to_vec(), h)
    }

    impl MemoryOps for Rec {
        fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
            Ok(buf(shape, 0.0))
        }
        fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
            let d = t.contiguous().as_slice().unwrap_or(&[]).to_vec();
            let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(d)));
            Ok(DeviceBuffer::new(Device::Cpu, t.shape().to_vec(), h))
        }
        fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            let h = b
                .downcast_handle::<H>()
                .ok_or(BackendError::DeviceMismatch)?;
            let d = h.0.borrow().clone();
            Tensor::new(d, b.shape()).map_err(BackendError::ShapeMismatch)
        }
    }

    impl BackendOps for Rec {
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn memory_ops(&self) -> Option<&dyn MemoryOps> {
            Some(self)
        }
        // 必須メソッド（本テストの経路では使わない。ホスト参照へ委譲する）。
        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::matmul(a, b))
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::add(a, b))
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::mul(a, b))
        }
        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::relu(a))
        }
        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::exp(a))
        }
        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::tanh(a))
        }
        fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::sum(a, dim, &s))
        }
        fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::max(a, dim, &s))
        }
        fn multihead_attention_forward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            _params: &MhaForwardDeviceParams<'_>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.fwd.fetch_add(1, Ordering::SeqCst);
            if self.fault == Fault::FwdUnsupported {
                return Err(BackendError::Unsupported("mock mha fwd".into()));
            }
            Ok(buf(input.shape(), 1.0))
        }
        fn multihead_attention_backward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            _upstream: &DeviceBuffer<f32>,
            _params: &MhaForwardDeviceParams<'_>,
            _grads: &mut DeviceBuffer<f32>,
            offsets: &MhaBackwardGradOffsets,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            let n = self.c.bwd.fetch_add(1, Ordering::SeqCst);
            if self.fault == Fault::BwdUnsupported(n) {
                return Err(BackendError::Unsupported("mock mha bwd".into()));
            }
            self.c.offsets.lock().unwrap().push(*offsets);
            self.c
                .bwd_shapes
                .lock()
                .unwrap()
                .push(input.shape().to_vec());
            Ok(buf(input.shape(), 0.5))
        }
        fn mse_loss_device_tracked(
            &self,
            _p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _r: MseReduction,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.mse.fetch_add(1, Ordering::SeqCst);
            Ok(buf(&[], 0.5))
        }
        fn mse_loss_backward_device_tracked(
            &self,
            p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _s: f32,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.mse_bwd.fetch_add(1, Ordering::SeqCst);
            Ok(buf(p.shape(), 1.0))
        }
        fn sgd_step_device_tracked(
            &self,
            _p: &mut DeviceBuffer<f32>,
            _g: &DeviceBuffer<f32>,
            _v: Option<&mut DeviceBuffer<f32>>,
            _c: &SgdStepConfig,
            _t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.sgd.fetch_add(1, Ordering::SeqCst);
            if self.fault == Fault::SgdUnsupported {
                return Err(BackendError::Unsupported("mock sgd".into()));
            }
            Ok(())
        }
    }

    const B: usize = 2;
    const L: usize = 3;
    const E: usize = 4;

    fn t(shape: &[usize]) -> Tensor<f32> {
        let numel: usize = shape.iter().product();
        Tensor::new(vec![0.25; numel], shape).unwrap()
    }

    /// `layers` 層の MHA（各層 `[qw qb kw kb vw vb ow ob]`・E = 4）を持つ tape・store・カウンタ。
    fn setup(fault: Fault, layers: usize) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
        }));
        let mut ps = Vec::new();
        for _ in 0..layers {
            for _ in 0..4 {
                ps.push(t(&[E, E]));
                ps.push(t(&[E]));
            }
        }
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn io(tape: &Tape, store: &DeviceParamStore) -> (ResidentInput, ResidentInput) {
        (
            store.upload_resident_input(tape, &t(&[B, L, E])).unwrap(),
            store.upload_resident_input(tape, &t(&[B, L, E])).unwrap(),
        )
    }

    fn sgd() -> SgdConfig {
        SgdConfig::new(0.1)
    }

    fn mha_nodes<'a, 't>(
        leaves: &'a [ResidentLeaf<'t>],
        layers: usize,
        heads: usize,
    ) -> Vec<ResidentChainNode<'a, 't>> {
        (0..layers)
            .map(|i| {
                let l = |j: usize| &leaves[i * 8 + j];
                ResidentChainNode::MultiheadAttention {
                    q_weight: l(0),
                    q_bias: Some(l(1)),
                    k_weight: l(2),
                    k_bias: Some(l(3)),
                    v_weight: l(4),
                    v_bias: Some(l(5)),
                    out_weight: l(6),
                    out_bias: Some(l(7)),
                    num_heads: heads,
                }
            })
            .collect()
    }

    fn run(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        layers: usize,
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let nodes = mha_nodes(&leaves, layers, 2);
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, y, &nodes, mode, true)
    }

    fn count(a: &AtomicUsize) -> usize {
        a.load(Ordering::SeqCst)
    }

    /// 成功: forward・MSE・MSE backward・backward（最終層から逆順）・SGD が呼ばれ、backward には各層の
    /// `layout` の offset が渡り、`step_count`・勾配の鮮度が更新される。
    #[test]
    fn success_runs_parts_in_order_with_layout_offsets() {
        let (tape, mut store, c) = setup(Fault::None, 2);
        let (x, y) = io(&tape, &store);
        run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap();
        assert_eq!(count(&c.fwd), 2);
        assert_eq!(count(&c.mse), 1);
        assert_eq!(count(&c.mse_bwd), 1);
        assert_eq!(count(&c.bwd), 2);
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(store.step_count, 1);
        assert!(store.sgd_used);
        assert!(store.train_chain_grad_fresh);
        assert!(store.train_chain_loss.is_some());
        store.check_not_poisoned().unwrap();
        // 最終層（slot 8〜15）が先、層 0（slot 0〜7）が後。
        let offs = c.offsets.lock().unwrap().clone();
        let at = |s: usize| store.layout[s].offset;
        assert_eq!(offs.len(), 2);
        assert_eq!(offs[0].q_weight, at(8));
        assert_eq!(offs[0].out_bias, Some(at(15)));
        assert_eq!(offs[1].q_weight, at(0));
        assert_eq!(offs[1].v_bias, Some(at(5)));
        let shapes = c.bwd_shapes.lock().unwrap().clone();
        assert!(shapes.iter().all(|s| s == &[B, L, E]));
        // 2 step 目も通る（loss ハンドルの差し替え・退避）。
        run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// 事前検証の拒否は部品を 1 つも呼ばず、store を変えない。
    #[test]
    fn rejections_happen_before_any_part_and_leave_the_store_unchanged() {
        let (tape, mut store, c) = setup(Fault::None, 2);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = |loss_kind| ChainMode {
            optimizer: &opt,
            loss_kind,
            optimizer_entry: false,
        };
        let go = |store: &mut DeviceParamStore,
                  x: &ResidentInput,
                  y: &ResidentInput,
                  nodes: &[ResidentChainNode<'_, '_>],
                  loss| {
            store.train_step_device_chain_nodes_once(&tape, x, y, nodes, mode(loss), true)
        };
        let all = mha_nodes(&leaves, 2, 2);

        // CrossEntropy。
        let r = go(&mut store, &x, &y, &all, ChainLoss::CrossEntropy);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // E % H != 0。
        let r = go(
            &mut store,
            &x,
            &y,
            &mha_nodes(&leaves, 2, 3),
            ChainLoss::Mse,
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // 被覆漏れ（層 1 を渡さない）。
        let r = go(&mut store, &x, &y, &all[..1], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 重複スロット（同じ層を 2 回）。
        let dup = [all[0], all[0]];
        let r = go(&mut store, &x, &y, &dup, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // bias の不揃い。
        let mut mixed = mha_nodes(&leaves, 2, 2);
        if let ResidentChainNode::MultiheadAttention { q_bias, .. } = &mut mixed[0] {
            *q_bias = None;
        }
        let r = go(&mut store, &x, &y, &mixed, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // Linear との混在。
        let lin = ResidentChainNode::Linear {
            weight: &leaves[0],
            bias: None,
            act: Activation::None,
        };
        let r = go(&mut store, &x, &y, &[all[0], lin], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // MaxPool2d との混在（#4384。MHA を含む列は mha_train が受け、非 MHA ノードとして拒否する）。
        let pp = fandhe_ai_tensor_core::Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let pool = ResidentChainNode::MaxPool2d { params: &pp };
        let r = go(&mut store, &x, &y, &[all[0], pool], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 残差との混在（#4496。MHA を挟む残差は対象外で、非 MHA ノードとして拒否する）。
        let res = ResidentChainNode::Residual { start: 0 };
        let r = go(&mut store, &x, &y, &[all[0], res], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 入力の rank・y の形状・空のバッチ。
        let x2 = store.upload_resident_input(&tape, &t(&[B * L, E])).unwrap();
        let r = go(&mut store, &x2, &y, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let y_bad = store
            .upload_resident_input(&tape, &t(&[B, L + 1, E]))
            .unwrap();
        let r = go(&mut store, &x, &y_bad, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let x0 = store
            .upload_resident_input(&tape, &Tensor::new(vec![], &[0, L, E]).unwrap())
            .unwrap();
        let r = go(&mut store, &x0, &y, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // E の不一致（weight は [4, 4] だが入力の E は 5。head 数 2 では 5 % 2 != 0）。
        let x5 = store.upload_resident_input(&tape, &t(&[B, L, 5])).unwrap();
        let y5 = store.upload_resident_input(&tape, &t(&[B, L, 5])).unwrap();
        let r = go(&mut store, &x5, &y5, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");

        assert_eq!(
            count(&c.fwd) + count(&c.mse) + count(&c.bwd) + count(&c.sgd),
            0
        );
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        store.check_not_poisoned().unwrap();
    }

    /// forward の `Unsupported` は書き込み前の失敗: そのまま返り、poison せず何も変わらない。
    #[test]
    fn forward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup(Fault::FwdUnsupported, 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.bwd) + count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert!(!store.train_chain_grad_fresh);
    }

    /// 最終層の backward（最初の勾配書き込みより前）の `Unsupported` も書き込み前の失敗。
    #[test]
    fn trailing_backward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup(Fault::BwdUnsupported(0), 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        // forward 出力 2・loss・dPred が退避される。
        assert!(store.train_chain_hold.len() >= 3);
    }

    /// 2 回目以降の backward の `Unsupported` は書き込み後: `KernelLaunchFailed` へ変換して区別し、poison する。
    #[test]
    fn later_backward_unsupported_after_write_is_converted_and_poisons() {
        let (tape, mut store, c) = setup(Fault::BwdUnsupported(1), 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_grad_fresh);
    }

    /// SGD 段の `Unsupported` は書き込み後: `KernelLaunchFailed` へ変換し、poison する。
    #[test]
    fn sgd_unsupported_after_write_is_converted_and_poisons() {
        let (tape, mut store, c) = setup(Fault::SgdUnsupported, 1);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 1, ChainLoss::Mse).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(store.step_count, 0);
    }

    /// 失敗トークンが立っていれば、次の step は事前検証で `StorePoisoned` になる（Tape 経路へ黙って落ちない）。
    #[test]
    fn a_set_failure_token_poisons_the_next_attempt() {
        let (tape, mut store, c) = setup(Fault::None, 1);
        let (x, y) = io(&tape, &store);
        run(&tape, &mut store, &x, &y, 1, ChainLoss::Mse).unwrap();
        // リーフの取得は poison 検査を通るので、トークンを立てる前に用意する。
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = mha_nodes(&leaves, 1, 2);
        store
            .failure_token
            .set(BackendError::KernelLaunchFailed("late".into()));
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        let err = store
            .train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true)
            .unwrap_err();
        assert!(matches!(err, BackendError::StorePoisoned), "{err:?}");
        assert_eq!(count(&c.fwd), 1, "2 回目は部品を呼ばない");
    }
}
