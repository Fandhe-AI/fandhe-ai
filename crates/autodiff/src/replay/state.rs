//! 再生の常駐状態: 平坦な params・m・v・grads、AdamW のスカラー、予備バッファ、計画ごとの中間値。
//!
//! - すべて `!Send`。`DeviceParamStore` には触れず、補正あり・なしの両方をこの型で扱う。
//! - AdamW の係数はホストの `AdamW` と同じ関数（`bias_terms`・`slot_scalars`）で導出する。
//! - 検査は書き込みより前に済ませる。書き込み途中の失敗は `poisoned` にして以後の操作を拒否する。
//! - スカラーは `prepare_adamw`（`&self`）→ `encode_adamw` → 待ちと失敗トークンの検査 → `commit_adamw` の順で
//!   呼び出し元（#5175）が確定する。step を捨てるときは `commit_adamw` を呼ばず `restore_reserve` で戻す。
//! - 予備からの復元は `transpose_copy_tracked` 経由のため NaN のペイロードは保証の外（有限値は bit 一致）。

use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use fandhe_ai_tensor_core::{
    AdamStepConfig, AdamStepKind, AdamStepSegment, BackendError, BackendOps, Device, DeviceBuffer,
    DeviceBufferView, DispatchFailureCell, LambMoments, RowFill, Tensor,
};

use super::OptimizerKey;
use super::key::StructKey;
use super::lower::{ReplayPlan, SlotId, SlotKind};
use crate::error::AutodiffError;
use crate::eval::dense_vec_ref;
use crate::nn::optim::state_dict::{
    BETA1_POW_T_KEY, BETA2_POW_T_KEY, FORMAT_VERSION, NUM_SLOTS_KEY, STEP_COUNT_KEY,
    decode_state_dict, encode_f64_tensor, encode_u16x4_tensor, marker_key, slot_key,
};
use crate::nn::optim::{AdamW, OptimizerStateDict, bias_terms, slot_scalars};

fn invalid(msg: String) -> AutodiffError {
    AutodiffError::InvalidArgument(msg)
}

fn checked_numel(shape: &[usize]) -> Result<usize, AutodiffError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid(format!("replay state: numel of {shape:?} overflows usize")))
}

/// 平坦バッファ上の params の並び（`ReplayPlan::params` から作る）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParamLayout {
    shapes: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    total: usize,
}

impl ParamLayout {
    /// offset が 0 から隙間なく昇順に並ぶことと numel の和（checked）を検査する。
    pub(crate) fn from_plan(plan: &ReplayPlan) -> Result<Self, AutodiffError> {
        let mut shapes = Vec::with_capacity(plan.params.len());
        let mut offsets = Vec::with_capacity(plan.params.len());
        let mut running = 0usize;
        for p in &plan.params {
            if p.offset != running {
                return Err(invalid(format!(
                    "replay state: param offset {} is not contiguous (expected {running})",
                    p.offset
                )));
            }
            let n = checked_numel(&p.shape)?;
            running = running
                .checked_add(n)
                .ok_or_else(|| invalid("replay state: total param numel overflows".to_string()))?;
            shapes.push(p.shape.clone());
            offsets.push(p.offset);
        }
        Ok(Self {
            shapes,
            offsets,
            total: running,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_shapes(shapes: &[Vec<usize>]) -> Self {
        let mut offsets = Vec::new();
        let mut total = 0;
        for s in shapes {
            offsets.push(total);
            total += s.iter().product::<usize>();
        }
        Self {
            shapes: shapes.to_vec(),
            offsets,
            total,
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }

    fn len(&self) -> usize {
        self.shapes.len()
    }

    fn numel(&self, i: usize) -> usize {
        let end = self.offsets.get(i + 1).copied().unwrap_or(self.total);
        end - self.offsets[i]
    }

    fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.offsets[i]..self.offsets[i] + self.numel(i)
    }
}

/// AdamW のスカラー状態（ホストの `step_count`・`beta*_pow_t` と同じ意味）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AdamWScalars {
    pub(crate) step_count: u64,
    pub(crate) beta1_pow_t: f64,
    pub(crate) beta2_pow_t: f64,
}

/// 次の step のスカラーと AdamW への引数（未確定。`commit_adamw` で確定する）。
#[derive(Debug)]
pub(crate) struct PendingAdamW {
    config: AdamStepConfig,
    segments: Vec<AdamStepSegment>,
    base_step: u64,
    next: AdamWScalars,
    /// 生成元の状態 ID と import 世代。別状態・import 後の pending を拒否する。
    state_id: u64,
    import_rev: u64,
}

impl PendingAdamW {
    #[allow(dead_code, reason = "Metal の encode-only 結線が読む")]
    pub(crate) fn config(&self) -> &AdamStepConfig {
        &self.config
    }

    #[allow(dead_code, reason = "Metal の encode-only 結線が読む")]
    pub(crate) fn segments(&self) -> &[AdamStepSegment] {
        &self.segments
    }

    #[allow(dead_code, reason = "Metal の encode-only 結線が読む")]
    pub(crate) fn next(&self) -> AdamWScalars {
        self.next
    }
}

static NEXT_STATE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct Reserve {
    /// 予備を取った時点の `step_count`。ずれた予備は復元しない。
    step_count: u64,
    params: DeviceBuffer<f32>,
    m: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
}

/// 形ごとの計画で共有する常駐状態。
#[derive(Debug)]
pub(crate) struct ResidentState {
    /// `PlanBuffers` が自分の確保元の状態かを照合するための識別子。
    id: u64,
    device: Device,
    generation: u64,
    key: OptimizerKey,
    layout: ParamLayout,
    scalars: AdamWScalars,
    params: DeviceBuffer<f32>,
    m: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    grads: DeviceBuffer<f32>,
    reserve: Option<Reserve>,
    /// 失敗の検出（export の遅延失敗を含む）で立て、以後の操作を拒否する。
    poisoned: Cell<bool>,
    /// import ごとに増やす世代（`PendingAdamW` の照合用）。
    import_rev: u64,
    _not_send: PhantomData<*const ()>,
}

fn flat_zeroed(ops: &dyn BackendOps, n: usize) -> Result<DeviceBuffer<f32>, AutodiffError> {
    let mem = ops.memory_ops().ok_or_else(|| {
        BackendError::Unsupported("replay state: backend has no MemoryOps".into())
    })?;
    Ok(mem.alloc_zeroed(&[n])?)
}

/// `src` を `dst` へ d2d コピーする（`[1, n, 1]` → `[1, 1, n]` の転置コピーは平坦順のコピーになる）。
fn copy_flat(
    ops: &dyn BackendOps,
    token: &DispatchFailureCell,
    src: &DeviceBuffer<f32>,
    dst: &mut DeviceBuffer<f32>,
) -> Result<(), AutodiffError> {
    let n = src.numel();
    if n != dst.numel() {
        return Err(invalid(format!(
            "replay state: copy length mismatch ({n} vs {})",
            dst.numel()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let shape = [1usize, n, 1];
    let view = DeviceBufferView::new(src, 0, &shape)?;
    ops.transpose_copy_tracked(view, dst, 0, token)?;
    Ok(())
}

impl ResidentState {
    /// 常駐バッファを確保する。`MemoryOps` か grouped AdamW が無いバックエンドは `Unsupported`（fail-closed）。
    pub(crate) fn new(
        ops: &dyn BackendOps,
        layout: ParamLayout,
        key: OptimizerKey,
    ) -> Result<Self, AutodiffError> {
        if !ops.supports_grouped_optimizer_step() {
            return Err(BackendError::Unsupported(
                "replay state: grouped optimizer step is not supported".into(),
            )
            .into());
        }
        let n = layout.total();
        let params = flat_zeroed(ops, n)?;
        let m = flat_zeroed(ops, n)?;
        let v = flat_zeroed(ops, n)?;
        let grads = flat_zeroed(ops, n)?;
        Ok(Self {
            id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed),
            device: params.device(),
            generation: params.generation(),
            key,
            layout,
            scalars: AdamWScalars {
                step_count: 0,
                beta1_pow_t: 1.0,
                beta2_pow_t: 1.0,
            },
            params,
            m,
            v,
            grads,
            reserve: None,
            poisoned: Cell::new(false),
            import_rev: 0,
            _not_send: PhantomData,
        })
    }

    fn check_pending(&self, pending: &PendingAdamW) -> Result<(), AutodiffError> {
        if pending.state_id != self.id
            || pending.import_rev != self.import_rev
            || pending.base_step != self.scalars.step_count
        {
            return Err(invalid("replay state: stale PendingAdamW".to_string()));
        }
        Ok(())
    }

    /// `RecordSpec::device_generation` の取得元。
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub(crate) fn scalars(&self) -> AdamWScalars {
        self.scalars
    }

    pub(crate) fn params(&self) -> &DeviceBuffer<f32> {
        &self.params
    }

    /// 更新後の非有限検査用に m・v を読む。
    pub(crate) fn moments(&self) -> (&DeviceBuffer<f32>, &DeviceBuffer<f32>) {
        (&self.m, &self.v)
    }

    pub(crate) fn grads(&self) -> &DeviceBuffer<f32> {
        &self.grads
    }

    pub(crate) fn grads_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.grads
    }

    /// params（読み）と grads（書き）を同時に借りる。
    pub(crate) fn split_params_grads(
        &mut self,
    ) -> Result<(&DeviceBuffer<f32>, &mut DeviceBuffer<f32>), AutodiffError> {
        self.check_not_poisoned()?;
        Ok((&self.params, &mut self.grads))
    }

    /// 以後の操作を拒否する（再生ループが書き込み後の失敗で使う）。
    pub(crate) fn poison(&self) {
        self.poisoned.set(true);
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned.get()
    }

    /// 計画のデバイス・世代・optimizer 構成・params の並びがこの状態と一致するか。
    pub(crate) fn accepts_plan(&self, plan: &ReplayPlan) -> bool {
        plan.key.device == self.device
            && plan.key.device_generation == self.generation
            && plan.key.optimizer == self.key
            && ParamLayout::from_plan(plan).is_ok_and(|l| l == self.layout)
    }

    /// 平坦バッファ上の `i` 番目の params の先頭位置。範囲外は `None`。
    pub(crate) fn param_offset(&self, i: usize) -> Option<usize> {
        self.layout.offsets.get(i).copied()
    }

    /// `i` 番目の params の形。範囲外は `None`。
    pub(crate) fn param_shape(&self, i: usize) -> Option<&[usize]> {
        self.layout.shapes.get(i).map(Vec::as_slice)
    }

    /// params の行範囲を定数で上書きする encode。待たない。呼び出し後の失敗は呼び出し元が `poison` する。
    pub(crate) fn encode_fill_rows(
        &mut self,
        ops: &dyn BackendOps,
        rows: RowFill,
        token: &DispatchFailureCell,
    ) -> Result<(), AutodiffError> {
        self.usable(ops)?;
        ops.fill_rows_tracked(&mut self.params, rows, token)?;
        Ok(())
    }

    fn check_not_poisoned(&self) -> Result<(), AutodiffError> {
        if self.poisoned.get() {
            return Err(invalid(
                "replay state: poisoned by a failed write".to_string(),
            ));
        }
        Ok(())
    }

    fn usable(&self, ops: &dyn BackendOps) -> Result<(), AutodiffError> {
        self.check_not_poisoned()?;
        if ops.device() != self.device {
            return Err(BackendError::DeviceMismatch.into());
        }
        Ok(())
    }

    fn check_key(&self, opt: &AdamW) -> Result<(), AutodiffError> {
        if OptimizerKey::from_adamw(opt) != self.key {
            return Err(invalid(
                "replay state: optimizer configuration (beta1/beta2/eps/bias_correction) differs"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// ホストの `AdamW` と params を常駐状態へ書く。検査はすべて書き込みより前に行う。
    pub(crate) fn import_from_host(
        &mut self,
        ops: &dyn BackendOps,
        opt: &AdamW,
        params: &[Tensor<f32>],
    ) -> Result<(), AutodiffError> {
        self.usable(ops)?;
        self.check_key(opt)?;
        let n = self.layout.len();
        if params.len() != n {
            return Err(invalid(format!(
                "replay state import: expected {n} params, got {}",
                params.len()
            )));
        }
        for (i, p) in params.iter().enumerate() {
            if p.shape() != self.layout.shapes[i].as_slice() {
                return Err(invalid(format!(
                    "replay state import: param {i} shape {:?} != {:?}",
                    p.shape(),
                    self.layout.shapes[i]
                )));
            }
        }
        let sd = opt.state_dict()?;
        let decoded = decode_state_dict("adamw", &sd, &["m", "v"], true, true, false)?;
        if !decoded.slots.is_empty() && decoded.slots.len() != n {
            return Err(invalid(format!(
                "replay state import: state has {} slots, expected {n}",
                decoded.slots.len()
            )));
        }
        let total = self.layout.total();
        let mut flat_p = Vec::with_capacity(total);
        for p in params {
            flat_p.extend_from_slice(&dense_vec_ref(p));
        }
        let mut flat_m = vec![0.0f32; total];
        let mut flat_v = vec![0.0f32; total];
        for (i, (shape, bufs)) in decoded.slots.iter().enumerate() {
            if shape != &self.layout.shapes[i] {
                return Err(invalid(format!(
                    "replay state import: slot {i} shape {shape:?} != {:?}",
                    self.layout.shapes[i]
                )));
            }
            let r = self.layout.range(i);
            for (name, dst) in [("m", &mut flat_m), ("v", &mut flat_v)] {
                let src = bufs
                    .get(name)
                    .filter(|b| b.len() == r.len())
                    .ok_or_else(|| invalid(format!("replay state import: slot {i} `{name}` is missing or has a wrong length")))?;
                dst[r.clone()].copy_from_slice(src);
            }
        }
        let scalars = AdamWScalars {
            step_count: decoded.step_count,
            beta1_pow_t: decoded.beta1_pow_t.unwrap_or(1.0),
            beta2_pow_t: decoded.beta2_pow_t.unwrap_or(1.0),
        };

        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported("replay state: backend has no MemoryOps".into())
        })?;
        if total > 0 {
            let write =
                |data: Vec<f32>, dst: &mut DeviceBuffer<f32>| -> Result<(), AutodiffError> {
                    let t = Tensor::new(data, &[total])
                        .map_err(|e| invalid(format!("replay state import: {e:?}")))?;
                    mem.upload_into(&t, dst, 0)?;
                    Ok(())
                };
            // 同期失敗が遅延して観測されうるため、どの書き込みの失敗も poisoned にする。
            let all = write(flat_p, &mut self.params)
                .and_then(|()| write(flat_m, &mut self.m))
                .and_then(|()| write(flat_v, &mut self.v));
            if let Err(e) = all {
                self.poisoned.set(true);
                return Err(e);
            }
        }
        self.scalars = scalars;
        self.import_rev += 1;
        // import 前の予備は新しい状態と食い違うため無効化する。
        self.reserve = None;
        Ok(())
    }

    /// 常駐状態をホストの `AdamW` と params へ戻す（eager へ戻るとき）。
    /// 待ちと失敗トークンの検査を先に行い、失敗していれば黙ってホストへ落とさず Err にする。
    pub(crate) fn export_to_host(
        &self,
        ops: &dyn BackendOps,
        token: &DispatchFailureCell,
        opt: &mut AdamW,
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.usable(ops)?;
        self.check_key(opt)?;
        if let Err(e) = ops.synchronize_device() {
            // 待ちの失敗は遅延失敗の表面化であり、同じ状態からの再 export で不完全な更新を取り出せないよう封じる。
            self.poisoned.set(true);
            return Err(e.into());
        }
        if let Some(e) = token.take() {
            // 失敗を消費したので、同じ状態からの再 export で失敗済みの更新を取り出せないよう封じる。
            self.poisoned.set(true);
            return Err(e.into());
        }
        if token.is_set() {
            self.poisoned.set(true);
            return Err(invalid(
                "replay state export: failure token is poisoned".to_string(),
            ));
        }
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported("replay state: backend has no MemoryOps".into())
        })?;
        let host_p = mem.download(&self.params)?;
        let host_m = mem.download(&self.m)?;
        let host_v = mem.download(&self.v)?;
        let (p, m, v) = (
            dense_vec_ref(&host_p),
            dense_vec_ref(&host_m),
            dense_vec_ref(&host_v),
        );
        let total = self.layout.total();
        if p.len() != total || m.len() != total || v.len() != total {
            return Err(invalid(
                "replay state export: downloaded length mismatch".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(self.layout.len());
        for i in 0..self.layout.len() {
            let r = self.layout.range(i);
            out.push(Tensor::new(p[r].to_vec(), &self.layout.shapes[i])?);
        }

        // step 前（t = 0）のホストは slot を持たない（m・v は初回 step で遅延初期化）。
        let slots = if self.scalars.step_count == 0 {
            0
        } else {
            self.layout.len()
        };
        let mut sd: HashMap<String, Tensor<f32>> = HashMap::with_capacity(5 + slots * 2);
        sd.insert(
            marker_key("adamw"),
            Tensor::new(vec![FORMAT_VERSION], &[1])?,
        );
        sd.insert(
            STEP_COUNT_KEY.to_string(),
            encode_u16x4_tensor(self.scalars.step_count)?,
        );
        sd.insert(
            NUM_SLOTS_KEY.to_string(),
            encode_u16x4_tensor(slots as u64)?,
        );
        sd.insert(
            BETA1_POW_T_KEY.to_string(),
            encode_f64_tensor(self.scalars.beta1_pow_t)?,
        );
        sd.insert(
            BETA2_POW_T_KEY.to_string(),
            encode_f64_tensor(self.scalars.beta2_pow_t)?,
        );
        for i in 0..slots {
            let r = self.layout.range(i);
            sd.insert(
                slot_key(i, "m"),
                Tensor::new(m[r.clone()].to_vec(), &self.layout.shapes[i])?,
            );
            sd.insert(
                slot_key(i, "v"),
                Tensor::new(v[r].to_vec(), &self.layout.shapes[i])?,
            );
        }
        opt.load_state_dict(sd)?;
        Ok(out)
    }

    /// 次の step の AdamW 引数を求める。状態は変えない（`DeviceParamStore::next_adam_state` と同じ二相）。
    pub(crate) fn prepare_adamw(
        &self,
        lr: f32,
        weight_decay: f32,
    ) -> Result<PendingAdamW, AutodiffError> {
        self.check_not_poisoned()?;
        if !(lr.is_finite() && lr >= 0.0) || !(weight_decay.is_finite() && weight_decay >= 0.0) {
            return Err(invalid(format!(
                "replay state: lr and weight_decay must be finite and >= 0.0, got {lr}, {weight_decay}"
            )));
        }
        let step_count = self
            .scalars
            .step_count
            .checked_add(1)
            .ok_or_else(|| invalid("replay state: AdamW step_count overflow".to_string()))?;
        let beta1 = f32::from_bits(self.key.beta1_bits);
        let beta2 = f32::from_bits(self.key.beta2_bits);
        let next = AdamWScalars {
            step_count,
            beta1_pow_t: self.scalars.beta1_pow_t * beta1 as f64,
            beta2_pow_t: self.scalars.beta2_pow_t * beta2 as f64,
        };
        let (bias_correction1, bias_correction2_sqrt) =
            bias_terms(self.key.bias_correction, next.beta1_pow_t, next.beta2_pow_t);
        let (step_size, decay_factor) = slot_scalars(lr, weight_decay, bias_correction1);
        let segments = (0..self.layout.len())
            .map(|i| AdamStepSegment {
                numel: self.layout.numel(i),
                step_size,
                weight_decay,
                decay_factor,
            })
            .collect();
        Ok(PendingAdamW {
            config: AdamStepConfig {
                beta1,
                beta2,
                eps: f32::from_bits(self.key.eps_bits),
                weight_decay,
                decay_factor,
                step_size,
                bias_correction2_sqrt,
                kind: AdamStepKind::Decoupled,
            },
            segments,
            base_step: self.scalars.step_count,
            next,
            state_id: self.id,
            import_rev: self.import_rev,
        })
    }

    /// 全 params（conv bias を含む）を grouped AdamW の 1 回で更新する encode。待たない。
    pub(crate) fn encode_adamw(
        &mut self,
        ops: &dyn BackendOps,
        pending: &PendingAdamW,
        token: &DispatchFailureCell,
    ) -> Result<(), AutodiffError> {
        self.usable(ops)?;
        self.check_pending(pending)?;
        ops.adam_step_device_grouped_tracked(
            &mut self.params,
            &self.grads,
            LambMoments {
                m: &mut self.m,
                v: &mut self.v,
            },
            &pending.config,
            &pending.segments,
            token,
        )?;
        Ok(())
    }

    /// 待ちと失敗トークンの検査が通った後にだけ呼ぶ。
    pub(crate) fn commit_adamw(&mut self, pending: PendingAdamW) -> Result<(), AutodiffError> {
        self.check_not_poisoned()?;
        self.check_pending(&pending)?;
        self.scalars = pending.next;
        // 確定した step より前の予備は、戻すと params・m・v とスカラーが食い違うので捨てる。
        self.reserve = None;
        Ok(())
    }

    /// params・m・v をデバイス上で予備へコピーする。コピー部品が無いバックエンドは Err（再生しない）。
    pub(crate) fn snapshot_reserve(
        &mut self,
        ops: &dyn BackendOps,
        token: &DispatchFailureCell,
    ) -> Result<(), AutodiffError> {
        self.usable(ops)?;
        if self.reserve.is_none() {
            let n = self.layout.total();
            self.reserve = Some(Reserve {
                step_count: self.scalars.step_count,
                params: flat_zeroed(ops, n)?,
                m: flat_zeroed(ops, n)?,
                v: flat_zeroed(ops, n)?,
            });
        }
        let step_count = self.scalars.step_count;
        let Self {
            params,
            m,
            v,
            reserve,
            ..
        } = self;
        let Some(r) = reserve.as_mut() else {
            return Err(invalid("replay state: reserve is missing".to_string()));
        };
        r.step_count = step_count;
        let res = copy_flat(ops, token, params, &mut r.params)
            .and_then(|()| copy_flat(ops, token, m, &mut r.m))
            .and_then(|()| copy_flat(ops, token, v, &mut r.v));
        if res.is_err() {
            // 途中で失敗した予備は params・m・v の世代が揃わないので無効化する。
            *reserve = None;
        }
        res
    }

    /// 予備から params・m・v を戻す。スカラーは `commit_adamw` を呼ばない限り step 前のまま。
    pub(crate) fn restore_reserve(
        &mut self,
        ops: &dyn BackendOps,
        token: &DispatchFailureCell,
    ) -> Result<(), AutodiffError> {
        self.usable(ops)?;
        let step_count = self.scalars.step_count;
        let Self {
            params,
            m,
            v,
            reserve,
            poisoned,
            ..
        } = self;
        let Some(r) = reserve.as_ref() else {
            return Err(invalid(
                "replay state: no reserve to restore from".to_string(),
            ));
        };
        if r.step_count != step_count {
            return Err(invalid(
                "replay state: reserve is stale (taken at a different step)".to_string(),
            ));
        }
        let res = copy_flat(ops, token, &r.params, params)
            .and_then(|()| copy_flat(ops, token, &r.m, m))
            .and_then(|()| copy_flat(ops, token, &r.v, v));
        if res.is_err() {
            poisoned.set(true);
        }
        res
    }
}

/// 計画ごとの中間値。`Params`／`Grads` の種類は `ResidentState` を指すので確保しない。
#[derive(Debug)]
pub(crate) struct PlanBuffers {
    state_id: u64,
    key: StructKey,
    kinds: Vec<SlotKind>,
    lens: Vec<usize>,
    bufs: Vec<Option<DeviceBuffer<f32>>>,
    _not_send: PhantomData<*const ()>,
}

impl PlanBuffers {
    pub(crate) fn alloc(
        ops: &dyn BackendOps,
        plan: &ReplayPlan,
        state: &ResidentState,
    ) -> Result<Self, AutodiffError> {
        state.usable(ops)?;
        if plan.key.device != state.device
            || plan.key.device_generation != state.generation
            || plan.key.optimizer != state.key
        {
            return Err(invalid(
                "replay state: plan device, generation or optimizer differs from the state"
                    .to_string(),
            ));
        }
        if ParamLayout::from_plan(plan)? != state.layout {
            return Err(invalid(
                "replay state: plan params differ from the resident layout".to_string(),
            ));
        }
        for (slot, kind, what) in [
            (plan.params_slot, SlotKind::Params, "params"),
            (plan.grads_slot, SlotKind::Grads, "grads"),
        ] {
            let b = plan.buffers.get(slot.0).ok_or_else(|| {
                invalid(format!(
                    "replay state: {what} slot {} is out of range",
                    slot.0
                ))
            })?;
            if b.kind != kind || b.len != state.layout.total() {
                return Err(invalid(format!(
                    "replay state: {what} slot does not match the resident layout"
                )));
            }
        }
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported("replay state: backend has no MemoryOps".into())
        })?;
        let mut kinds = Vec::with_capacity(plan.buffers.len());
        let mut bufs = Vec::with_capacity(plan.buffers.len());
        for b in &plan.buffers {
            kinds.push(b.kind);
            match b.kind {
                SlotKind::Params | SlotKind::Grads => bufs.push(None),
                SlotKind::Value | SlotKind::Grad | SlotKind::Aux => {
                    let buf = mem.alloc_zeroed(&[b.len])?;
                    if buf.device() != state.device || buf.generation() != state.generation {
                        return Err(BackendError::DeviceMismatch.into());
                    }
                    bufs.push(Some(buf));
                }
            }
        }
        let lens = plan.buffers.iter().map(|b| b.len).collect();
        Ok(Self {
            state_id: state.id,
            key: plan.key.clone(),
            kinds,
            lens,
            bufs,
            _not_send: PhantomData,
        })
    }

    /// 確保元の状態であり、使える（poison でない）ことを確かめる。
    fn check_state(&self, state: &ResidentState) -> Result<(), AutodiffError> {
        if state.id != self.state_id {
            return Err(invalid(
                "replay state: buffers belong to a different resident state".to_string(),
            ));
        }
        state.check_not_poisoned()
    }

    fn index(&self, slot: SlotId) -> Result<usize, AutodiffError> {
        if slot.0 < self.kinds.len() {
            Ok(slot.0)
        } else {
            Err(invalid(format!(
                "replay state: slot {} is out of range",
                slot.0
            )))
        }
    }

    /// 出力バッファを取り出す（`Params`／`Grads` は状態側にあるため不可）。戻し忘れた slot は次の
    /// `get` が Err になる（fail-closed）。取り出している間も、ほかの slot は `get` で借りられる。
    pub(crate) fn take(&mut self, slot: SlotId) -> Result<DeviceBuffer<f32>, AutodiffError> {
        let i = self.index(slot)?;
        if matches!(self.kinds[i], SlotKind::Params | SlotKind::Grads) {
            return Err(invalid(
                "replay state: params and grads slots cannot be taken".to_string(),
            ));
        }
        self.bufs[i]
            .take()
            .ok_or_else(|| invalid("replay state: slot has no buffer".to_string()))
    }

    /// `take` したバッファを戻す。要素数が slot と違うバッファ、または空でない slot への書き込みは拒否する。
    pub(crate) fn put(
        &mut self,
        slot: SlotId,
        buf: DeviceBuffer<f32>,
    ) -> Result<(), AutodiffError> {
        let i = self.index(slot)?;
        if matches!(self.kinds[i], SlotKind::Params | SlotKind::Grads) || self.bufs[i].is_some() {
            return Err(invalid(
                "replay state: slot is not empty (put without take)".to_string(),
            ));
        }
        if buf.numel() != self.lens[i] {
            return Err(invalid(
                "replay state: put buffer length differs from the slot".to_string(),
            ));
        }
        self.bufs[i] = Some(buf);
        Ok(())
    }

    /// 確保元の状態で、poison でないことを確かめる（`slot`・`slot_mut`・`take` は状態を引数に取らないため、
    /// 呼び出し元が使う前にこれで確かめる）。
    pub(crate) fn validate(&self, state: &ResidentState) -> Result<(), AutodiffError> {
        self.check_state(state)
    }

    /// この確保が `plan` と `state` に対応することを確かめる（別計画・別状態のバッファを拒否する）。
    pub(crate) fn validate_for(
        &self,
        plan: &ReplayPlan,
        state: &ResidentState,
    ) -> Result<(), AutodiffError> {
        self.check_state(state)?;
        let same_shape = self.kinds.len() == plan.buffers.len()
            && plan
                .buffers
                .iter()
                .zip(self.kinds.iter().zip(&self.lens))
                .all(|(b, (&k, &l))| b.kind == k && b.len == l);
        if self.key != plan.key || !same_shape {
            return Err(invalid(
                "replay state: buffers were allocated for a different plan".to_string(),
            ));
        }
        if plan.key.device != state.device
            || plan.key.device_generation != state.generation
            || plan.key.optimizer != state.key
            || ParamLayout::from_plan(plan)? != state.layout
        {
            return Err(invalid(
                "replay state: plan differs from the resident state".to_string(),
            ));
        }
        Ok(())
    }

    /// 計画の中間値（`Value`／`Grad`／`Aux`）の読み取り。状態を借りない。
    pub(crate) fn slot(&self, slot: SlotId) -> Result<&DeviceBuffer<f32>, AutodiffError> {
        let i = self.index(slot)?;
        self.bufs[i]
            .as_ref()
            .ok_or_else(|| invalid("replay state: slot has no buffer".to_string()))
    }

    pub(crate) fn slot_mut(
        &mut self,
        slot: SlotId,
    ) -> Result<&mut DeviceBuffer<f32>, AutodiffError> {
        let i = self.index(slot)?;
        self.bufs[i]
            .as_mut()
            .ok_or_else(|| invalid("replay state: slot has no buffer".to_string()))
    }

    #[cfg(test)]
    pub(crate) fn get<'a>(
        &'a self,
        state: &'a ResidentState,
        slot: SlotId,
    ) -> Result<&'a DeviceBuffer<f32>, AutodiffError> {
        self.check_state(state)?;
        let i = self.index(slot)?;
        match self.kinds[i] {
            SlotKind::Params => Ok(&state.params),
            SlotKind::Grads => Ok(&state.grads),
            _ => self.bufs[i]
                .as_ref()
                .ok_or_else(|| invalid("replay state: slot has no buffer".to_string())),
        }
    }

    #[cfg(test)]
    pub(crate) fn get_mut<'a>(
        &'a mut self,
        state: &'a mut ResidentState,
        slot: SlotId,
    ) -> Result<&'a mut DeviceBuffer<f32>, AutodiffError> {
        self.check_state(state)?;
        let i = self.index(slot)?;
        match self.kinds[i] {
            SlotKind::Params => Ok(&mut state.params),
            SlotKind::Grads => Ok(&mut state.grads),
            _ => self.bufs[i]
                .as_mut()
                .ok_or_else(|| invalid("replay state: slot has no buffer".to_string())),
        }
    }
}
