//! 再生ループの単体テスト（合成 `BackendOps`。eager との突き合わせは別イシュー）。

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
use fandhe_ai_tensor_core::conv_pool_ref::sparse_backward_ref;
use fandhe_ai_tensor_core::replay_parts::{NONFINITE_RAN_BIT, NonFiniteRange};
use fandhe_ai_tensor_core::replay_ref::{
    concat_dropout_ref, split_dropout_backward_ref, transpose_copy_ref,
};
use fandhe_ai_tensor_core::{
    AdamStepConfig, AdamStepSegment, BackendError, BackendOps, ColumnBlock,
    ConvPoolBackwardDeviceArgs, ConvPoolForwardDeviceArgs, Device, DeviceBuffer, DeviceBufferView,
    DeviceMatrixLayout, DispatchFailureCell, EmbeddingCsr, EmbeddingGradTarget, GemmNnDims,
    LambMoments, RowFill, Tensor,
};

use super::lower::try_build_plan;
use super::run::{
    DivergePoint, MaskInput, NonFiniteMode, PostUpdate, ReplayRunner, ReplayStepError, StepInput,
    StepOutcome, ZeroRows,
};
use super::state::{ParamLayout, PlanBuffers, ResidentState};
use super::tests::{Cfg, Spec, adamw, build, tape_of};
use crate::nn::optim::{AdamW, OptimizerStateDict};
use crate::var::Reduction;

pub(super) type Snapshot = (Vec<u32>, HashMap<String, Vec<u32>>);
type Edit = Box<dyn Fn(&mut Fixture)>;

#[derive(Debug)]
struct Handle {
    data: Vec<f32>,
}

impl BufferHandle for Handle {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn data(b: &DeviceBuffer<f32>) -> Result<&Vec<f32>, BackendError> {
    Ok(&b
        .downcast_handle::<Handle>()
        .ok_or(BackendError::DeviceMismatch)?
        .data)
}

fn data_mut(b: &mut DeviceBuffer<f32>) -> Result<&mut Vec<f32>, BackendError> {
    Ok(&mut b
        .downcast_handle_mut::<Handle>()
        .ok_or(BackendError::DeviceMismatch)?
        .data)
}

fn slice<'a>(v: &DeviceBufferView<'a>) -> Result<&'a [f32], BackendError> {
    let d = data(v.buffer())?;
    d.get(v.offset()..v.offset() + v.numel())
        .ok_or_else(|| BackendError::InvalidArgument("view range".into()))
}

fn mk(data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    let h: Box<dyn BufferHandle> = Box::new(Handle { data });
    DeviceBuffer::new(Device::Cpu, shape.to_vec(), h)
}

fn invalid(m: &str) -> BackendError {
    BackendError::InvalidArgument(m.into())
}

/// 論理行列（行優先）へ並べ直す。
fn logical(
    v: &DeviceBufferView<'_>,
    l: DeviceMatrixLayout,
) -> Result<(usize, usize, Vec<f32>), BackendError> {
    let &[r, c] = v.shape() else {
        return Err(invalid("rank"));
    };
    let s = slice(v)?;
    Ok(match l {
        DeviceMatrixLayout::Transposed => {
            let mut o = vec![0.0; r * c];
            for i in 0..r {
                for j in 0..c {
                    o[j * r + i] = s[i * c + j];
                }
            }
            (c, r, o)
        }
        _ => (r, c, s.to_vec()),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// 書き込み前に Err。
    Err,
    /// 実行したうえでトークンに失敗を登録する。
    Token,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Inject {
    Pooled,
    Upstream,
    Params,
    Moments,
}

/// 部品ごとの呼び出しを記録し、待ちを数える合成バックエンド。
pub(super) struct ReplayTestOps {
    pub(super) sync_calls: Cell<usize>,
    implicit_waits: Cell<usize>,
    dirty: Cell<bool>,
    pub(super) calls: RefCell<Vec<&'static str>>,
    fail: Cell<Option<(&'static str, usize, Kind)>>,
    pub(super) inject: Cell<Option<Inject>>,
    pub(super) fail_sync_at: Cell<Option<usize>>,
    /// `synchronize_device_spin` の呼び出し回数（`synchronize_device` は数えない）。
    pub(super) spin_calls: Cell<usize>,
    /// 待ち（wait と spin を通した通し番号）のこの回で失敗させる。
    pub(super) fail_any_wait_at: Cell<Option<usize>>,
    /// 待ち（`sync`）と早期投入（`submit`）の呼び出し順。
    pub(super) log: RefCell<Vec<&'static str>>,
    /// 検査部品を未対応にする（空の呼び出しを含む）。
    nonfinite_unsupported: Cell<bool>,
    /// この語への検査を何も書かずに飛ばす（部品が走らなかった step の再現）。
    nonfinite_skip: Cell<Option<usize>>,
}

impl ReplayTestOps {
    pub(super) fn new() -> Self {
        Self {
            sync_calls: Cell::new(0),
            implicit_waits: Cell::new(0),
            dirty: Cell::new(false),
            calls: RefCell::new(Vec::new()),
            fail: Cell::new(None),
            inject: Cell::new(None),
            fail_sync_at: Cell::new(None),
            spin_calls: Cell::new(0),
            fail_any_wait_at: Cell::new(None),
            log: RefCell::new(Vec::new()),
            nonfinite_unsupported: Cell::new(false),
            nonfinite_skip: Cell::new(None),
        }
    }

    pub(super) fn part_calls(&self) -> usize {
        self.calls.borrow().len()
    }

    /// 部品の入口。`Err` は書き込み前の失敗、`Ok(true)` は実行後にトークンへ登録する。
    fn enter(&self, name: &'static str) -> Result<bool, BackendError> {
        self.calls.borrow_mut().push(name);
        self.dirty.set(true);
        let nth = self.calls.borrow().iter().filter(|&&n| n == name).count();
        match self.fail.get() {
            Some((n, k, kind)) if n == name && k == nth => {
                self.fail.set(None);
                match kind {
                    Kind::Err => Err(BackendError::KernelLaunchFailed(format!("{name} failed"))),
                    Kind::Token => Ok(true),
                }
            }
            _ => Ok(false),
        }
    }

    fn leave(&self, token_fail: bool, token: &DispatchFailureCell) {
        if token_fail {
            token.set(BackendError::KernelLaunchFailed("deferred failure".into()));
        }
    }

    fn touch(&self) {
        if self.dirty.replace(false) {
            self.implicit_waits.set(self.implicit_waits.get() + 1);
        }
    }

    fn take_inject(&self, want: Inject) -> bool {
        if self.inject.get() == Some(want) {
            self.inject.set(None);
            true
        } else {
            false
        }
    }
}

impl MemoryOps for ReplayTestOps {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        Ok(mk(vec![0.0; shape.iter().product()], shape))
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        self.touch();
        Ok(mk(
            t.contiguous().as_slice().unwrap_or(&[]).to_vec(),
            t.shape(),
        ))
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        self.touch();
        Tensor::new(data(b)?.clone(), b.shape()).map_err(BackendError::ShapeMismatch)
    }
    fn upload_into(
        &self,
        t: &Tensor<f32>,
        dst: &mut DeviceBuffer<f32>,
        off: usize,
    ) -> Result<(), BackendError> {
        self.touch();
        let src = t.contiguous();
        let src = src.as_slice().unwrap_or(&[]);
        let d = data_mut(dst)?;
        let end = off
            .checked_add(src.len())
            .filter(|&e| e <= d.len())
            .ok_or_else(|| invalid("range"))?;
        d[off..end].copy_from_slice(src);
        Ok(())
    }
}

fn unsupported<T>() -> Result<T, BackendError> {
    Err(BackendError::Unsupported("ReplayTestOps".into()))
}

impl BackendOps for ReplayTestOps {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        Some(self)
    }
    fn synchronize_device(&self) -> Result<(), BackendError> {
        let n = self.sync_calls.get() + 1;
        self.sync_calls.set(n);
        self.log.borrow_mut().push("sync");
        self.dirty.set(false);
        if self.fail_any_wait_at.get() == Some(n + self.spin_calls.get()) {
            return Err(BackendError::KernelLaunchFailed("sync failed".into()));
        }
        if self.fail_sync_at.get() == Some(n) {
            return Err(BackendError::KernelLaunchFailed("sync failed".into()));
        }
        Ok(())
    }
    fn synchronize_device_spin(&self) -> Result<(), BackendError> {
        let n = self.spin_calls.get() + 1;
        self.spin_calls.set(n);
        self.log.borrow_mut().push("spin");
        self.dirty.set(false);
        let any = self.sync_calls.get() + n;
        if self.fail_any_wait_at.get() == Some(any) {
            return Err(BackendError::KernelLaunchFailed("spin failed".into()));
        }
        Ok(())
    }
    fn submit_device_work(&self) -> Result<(), BackendError> {
        self.log.borrow_mut().push("submit");
        Ok(())
    }
    fn supports_grouped_optimizer_step(&self) -> bool {
        true
    }
    fn adam_step_device_grouped_tracked(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &AdamStepConfig,
        segments: &[AdamStepSegment],
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("adam")?;
        let g = data(grad)?.clone();
        let p = data_mut(param)?;
        let m = data_mut(moments.m)?;
        let v = data_mut(moments.v)?;
        let mut off = 0;
        for s in segments {
            for j in off..off + s.numel {
                let gj = g[j];
                let p_eff = p[j] * s.decay_factor;
                let m_new = f32::mul_add(config.beta1, m[j], (1.0 - config.beta1) * gj);
                let v_new = f32::mul_add(config.beta2, v[j], (1.0 - config.beta2) * gj * gj);
                m[j] = m_new;
                v[j] = v_new;
                let denom = v_new.sqrt() / config.bias_correction2_sqrt + config.eps;
                p[j] = p_eff - s.step_size * m_new / denom;
            }
            off += s.numel;
        }
        if self.take_inject(Inject::Params) {
            p[0] = f32::NAN;
        }
        if self.take_inject(Inject::Moments) {
            // 有限な params のまま v だけが overflow した状態。
            v[0] = f32::INFINITY;
        }
        self.leave(tf, token);
        Ok(())
    }
    fn transpose_copy_tracked(
        &self,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let &[b, p, q] = src.shape() else {
            return Err(invalid("rank"));
        };
        let copy = b == 1 && q == 1;
        let tf = self.enter(if copy { "copy" } else { "transpose" })?;
        transpose_copy_ref(slice(&src)?, [b, p, q], data_mut(out)?, out_offset)?;
        self.leave(tf, token);
        Ok(())
    }
    fn conv1d_relu_add_max_forward_tracked(
        &self,
        a: ConvPoolForwardDeviceArgs<'_>,
        pooled: &mut DeviceBuffer<f32>,
        arg: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("conv_fwd")?;
        let (&[n, c, t], &[o, _, k]) = (a.x.shape(), a.w.shape()) else {
            return Err(invalid("rank"));
        };
        let t_out = t + 2 * a.padding + 1 - k;
        let (x, w, mask) = (slice(&a.x)?, slice(&a.w)?, slice(&a.mask)?);
        let bias = a.b.as_ref().map(slice).transpose()?;
        let mdim = a.mask.shape()[1];
        let (pd, ad) = (data_mut(pooled)?, data_mut(arg)?);
        for ni in 0..n {
            for oi in 0..o {
                let (mut best, mut idx, mut y_at) = (f32::NEG_INFINITY, -1i32, 0.0f32);
                for tp in 0..t_out {
                    let mut y = bias.map_or(0.0, |b| b[oi]);
                    for ci in 0..c {
                        for kk in 0..k {
                            let pos = (tp + kk) as isize - a.padding as isize;
                            if pos >= 0 && (pos as usize) < t {
                                y = f32::mul_add(
                                    w[(oi * c + ci) * k + kk],
                                    x[(ni * c + ci) * t + pos as usize],
                                    y,
                                );
                            }
                        }
                    }
                    let m = mask[(ni * mdim + if mdim == 1 { 0 } else { oi }) * t_out + tp];
                    let r = y.max(0.0) + m;
                    if r > best {
                        best = r;
                        idx = tp as i32;
                        y_at = y;
                    }
                }
                pd[ni * o + oi] = best;
                ad[ni * o + oi] = f32::from_bits((if y_at > 0.0 { idx } else { -1 }) as u32);
            }
        }
        if self.take_inject(Inject::Pooled) {
            pd[0] = f32::NAN;
        }
        self.leave(tf, token);
        Ok(())
    }
    fn concat_dropout_tracked(
        &self,
        src: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: ColumnBlock,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("concat")?;
        let &[rows, w] = src.shape() else {
            return Err(invalid("rank"));
        };
        concat_dropout_ref(
            slice(&src)?,
            rows,
            w,
            slice(&mask)?,
            block,
            data_mut(out)?,
            out_offset,
        )?;
        self.leave(tf, token);
        Ok(())
    }
    fn gemm_nn_auto_tracked(
        &self,
        a: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        dims: GemmNnDims,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("gemm_nn")?;
        let (_, _, am) = logical(&a, DeviceMatrixLayout::RowMajor)?;
        let (_, _, bm) = logical(&b, DeviceMatrixLayout::RowMajor)?;
        gemm_into(&am, &bm, dims.m, dims.n, dims.k, data_mut(out)?, out_offset)?;
        self.leave(tf, token);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        al: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        bl: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _bias: Option<(usize, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        let tf = self.enter("gemm_strict")?;
        let (m, k, am) = logical(&a, al)?;
        let (k2, n, bm) = logical(&b, bl)?;
        if k != k2 {
            return Err(invalid("k"));
        }
        gemm_into(&am, &bm, m, n, k, data_mut(out)?, out_offset)?;
        self.leave(tf, token);
        Ok(false)
    }
    fn split_dropout_backward_tracked(
        &self,
        g: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: ColumnBlock,
        width: usize,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("split")?;
        let rows = g.shape()[0];
        let od = data_mut(out)?;
        split_dropout_backward_ref(
            slice(&g)?,
            slice(&mask)?,
            rows,
            block,
            width,
            od,
            out_offset,
        )?;
        if self.take_inject(Inject::Upstream) {
            od[out_offset] = f32::INFINITY;
        }
        self.leave(tf, token);
        Ok(())
    }
    fn conv1d_relu_add_max_backward_tracked(
        &self,
        a: ConvPoolBackwardDeviceArgs<'_>,
        grad: &mut DeviceBuffer<f32>,
        dx: Option<(&mut DeviceBuffer<f32>, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("conv_bwd")?;
        let t = |v: &DeviceBufferView<'_>| {
            Tensor::new(slice(v)?.to_vec(), v.shape()).map_err(BackendError::ShapeMismatch)
        };
        let arg: Vec<i32> = slice(&a.arg)?.iter().map(|v| v.to_bits() as i32).collect();
        let arg = Tensor::new(arg, a.arg.shape()).map_err(BackendError::ShapeMismatch)?;
        let r = sparse_backward_ref(&t(&a.x)?, &t(&a.w)?, &arg, &t(&a.g)?, a.padding, a.need)?;
        let put =
            |dst: &mut Vec<f32>, off: usize, v: Option<Tensor<f32>>| -> Result<(), BackendError> {
                let v = v.ok_or_else(|| invalid("missing grad"))?;
                let s = v.contiguous();
                let s = s.as_slice().unwrap_or(&[]);
                dst.get_mut(off..off + s.len())
                    .ok_or_else(|| invalid("grad range"))?
                    .copy_from_slice(s);
                Ok(())
            };
        if let Some(off) = a.dw_offset {
            put(data_mut(grad)?, off, r.dw)?;
        }
        if let Some(off) = a.db_offset {
            put(data_mut(grad)?, off, r.db)?;
        }
        if let Some((buf, off)) = dx {
            put(data_mut(buf)?, off, r.dx)?;
        }
        self.leave(tf, token);
        Ok(())
    }
    fn residual_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        al: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        bl: DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let tf = self.enter("residual")?;
        let (m, n, am) = logical(&a, al)?;
        let (_, _, bm) = logical(&b, bl)?;
        let out = am.iter().zip(&bm).map(|(x, y)| x + y).collect();
        self.leave(tf, token);
        Ok(mk(out, &[m, n]))
    }
    fn embedding_forward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let tf = self.enter("embedding")?;
        let d = weight.shape()[1];
        let (w, ids) = (slice(&weight)?, slice(&ids)?);
        let mut out = Vec::with_capacity(ids.len() * d);
        for &i in ids {
            out.extend_from_slice(&w[i as usize * d..(i as usize + 1) * d]);
        }
        self.leave(tf, token);
        Ok(mk(out, &[ids.len(), d]))
    }
    fn embedding_forward_device_into_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        if out.shape() != [ids.numel(), weight.shape()[1]] {
            return Err(invalid("out shape"));
        }
        let fresh = self.embedding_forward_device_tracked(ids, weight, token)?;
        data_mut(out)?.copy_from_slice(data(&fresh)?);
        Ok(())
    }
    fn embedding_backward_csr_tracked(
        &self,
        csr: EmbeddingCsr<'_>,
        g: DeviceBufferView<'_>,
        target: EmbeddingGradTarget,
        grad: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("emb_csr")?;
        let d = g.shape()[1];
        let gs = slice(&g)?;
        let dst = data_mut(grad)?;
        for r in 0..target.num_embeddings {
            for j in 0..d {
                let mut acc = 0f64;
                if target.padding_idx != Some(r) {
                    for &i in &csr.perm[csr.offsets[r] as usize..csr.offsets[r + 1] as usize] {
                        acc += f64::from(gs[i as usize * d + j]);
                    }
                }
                dst[target.offset + r * d + j] = acc as f32;
            }
        }
        self.leave(tf, token);
        Ok(())
    }
    fn fill_rows_tracked(
        &self,
        dst: &mut DeviceBuffer<f32>,
        rows: RowFill,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let tf = self.enter("fill_rows")?;
        let d = data_mut(dst)?;
        for r in rows.row_start..rows.row_start + rows.row_count {
            let s = rows.offset + r * rows.row_len;
            d[s..s + rows.row_len].fill(rows.value);
        }
        self.leave(tf, token);
        Ok(())
    }
    fn nonfinite_flags_or_tracked(
        &self,
        ranges: &[NonFiniteRange<'_>],
        flags: &mut DeviceBuffer<f32>,
        word: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        if self.nonfinite_unsupported.get() {
            return unsupported();
        }
        if ranges.iter().all(|r| r.src.numel() == 0) {
            return Ok(());
        }
        let tf = self.enter("nonfinite")?;
        if self.nonfinite_skip.get() != Some(word) {
            let mut bits = 0u32;
            for r in ranges {
                if slice(&r.src)?.iter().any(|v| !v.is_finite()) {
                    bits |= r.bits;
                }
            }
            let cur = data(flags)?
                .get(word)
                .ok_or_else(|| invalid("flag word"))?
                .to_bits();
            data_mut(flags)?[word] = f32::from_bits(cur | bits | NONFINITE_RAN_BIT);
        }
        self.leave(tf, token);
        Ok(())
    }
    fn gemm(&self, _: &Tensor<f32>, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn add(&self, _: &Tensor<f32>, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn mul(&self, _: &Tensor<f32>, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn relu(&self, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn exp(&self, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn tanh(&self, _: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn sum(&self, _: &Tensor<f32>, _: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
    fn max(&self, _: &Tensor<f32>, _: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        unsupported()
    }
}

fn gemm_into(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    off: usize,
) -> Result<(), BackendError> {
    let dst = out
        .get_mut(off..off + m * n)
        .ok_or_else(|| invalid("gemm out range"))?;
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc = f32::mul_add(a[i * k + p], b[p * n + j], acc);
            }
            dst[i * n + j] = acc;
        }
    }
    Ok(())
}

pub(super) struct Fixture {
    pub(super) ops: ReplayTestOps,
    pub(super) state: ResidentState,
    pub(super) runner: ReplayRunner,
    pub(super) opt: AdamW,
    pub(super) ids: Tensor<i32>,
    pub(super) masks: Vec<Tensor<f32>>,
    pub(super) targets: Tensor<i32>,
    shapes: Vec<Vec<usize>>,
}

pub(super) fn fixture(bias_correction: bool, post: PostUpdate) -> Fixture {
    try_fixture(bias_correction, post, NonFiniteMode::Host, |_| {}).expect("fixture")
}

fn gpu_fixture(bias_correction: bool, post: PostUpdate) -> Fixture {
    try_fixture(bias_correction, post, NonFiniteMode::Gpu, |_| {}).expect("gpu fixture")
}

/// `prep` は runner の構築より前に合成バックエンドを調整する。
pub(super) fn try_fixture(
    bias_correction: bool,
    post: PostUpdate,
    mode: NonFiniteMode,
    prep: impl FnOnce(&ReplayTestOps),
) -> Result<Fixture, crate::AutodiffError> {
    let c = Cfg::default();
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, &c);
    let mut spec = Spec::new(params.clone(), loss, &c);
    spec.opt = crate::replay::OptimizerKey::from_adamw(&adamw(bias_correction, 1e-2, 0.01));
    let plan = try_build_plan(&tape, &spec.rec()).expect("plan");
    let host_params: Vec<Tensor<f32>> = {
        let nodes = tape.nodes.borrow();
        params
            .iter()
            .map(|id| nodes[id.0].value.get().expect("param value").clone())
            .collect()
    };
    let masks: Vec<Tensor<f32>> = {
        let nodes = tape.nodes.borrow();
        nodes
            .iter()
            .filter(|n| matches!(n.op, crate::tape::Op::Leaf) && !n.requires_grad)
            .map(|n| n.value.get().expect("mask value").clone())
            .collect()
    };
    let ids: Vec<i32> = (0..c.b * c.t)
        .map(|i| ((i * 3 + c.seed) % c.vocab) as i32)
        .collect();
    let targets: Vec<i32> = (0..c.b).map(|i| (i % c.classes) as i32).collect();
    let ops = ReplayTestOps::new();
    prep(&ops);
    let shapes: Vec<Vec<usize>> = plan.params.iter().map(|p| p.shape.clone()).collect();
    let mut state = ResidentState::new(
        &ops,
        ParamLayout::from_plan(&plan).unwrap(),
        plan.key.optimizer,
    )
    .unwrap();
    let opt = adamw(bias_correction, 1e-2, 0.01);
    state.import_from_host(&ops, &opt, &host_params).unwrap();
    let bufs = PlanBuffers::alloc(&ops, &plan, &state).unwrap();
    let runner = ReplayRunner::new_with_mode(&ops, plan, bufs, &state, post, mode)?;
    Ok(Fixture {
        ops,
        state,
        runner,
        opt,
        ids: Tensor::new(ids, &[c.b, c.t]).unwrap(),
        masks,
        targets: Tensor::new(targets, &[c.b]).unwrap(),
        shapes,
    })
}

impl Fixture {
    fn step(&mut self) -> Result<StepOutcome, ReplayStepError> {
        let input = StepInput {
            ids: &self.ids,
            masks: MaskInput::Additive(&self.masks),
            targets: &self.targets,
            lr: 1e-2,
            weight_decay: 0.01,
        };
        self.runner.step(&self.ops, &mut self.state, &input)
    }

    /// params・m・v・スカラーのビット列（`export_to_host` 経由）。
    fn snapshot(&mut self) -> Result<Snapshot, crate::AutodiffError> {
        snapshot_of(&self.ops, &self.state, &mut self.opt)
    }
}

/// params・m・v・スカラーのビット列（`export_to_host` 経由）。
pub(super) fn snapshot_of(
    ops: &ReplayTestOps,
    state: &ResidentState,
    opt: &mut AdamW,
) -> Result<Snapshot, crate::AutodiffError> {
    let token = DispatchFailureCell::new();
    let out = state.export_to_host(ops, &token, opt)?;
    let p = out
        .iter()
        .flat_map(|t| {
            t.contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        })
        .collect();
    let sd = opt
        .state_dict()?
        .into_iter()
        .map(|(k, t)| {
            (
                k,
                t.contiguous()
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            )
        })
        .collect();
    Ok((p, sd))
}

fn applied(o: Result<StepOutcome, ReplayStepError>) -> f32 {
    match o {
        Ok(StepOutcome::Applied { loss }) => loss,
        Ok(StepOutcome::Diverged { at }) => panic!("diverged at {at:?}"),
        Err(e) => panic!("step failed: {e:?}"),
    }
}

#[test]
fn each_step_waits_exactly_twice() {
    for bc in [true, false] {
        let post = PostUpdate {
            zero_rows: vec![ZeroRows {
                param: 0,
                rows: 0..1,
            }],
        };
        let mut f = fixture(bc, post);
        for _ in 0..5 {
            let (s0, i0) = (f.ops.sync_calls.get(), f.ops.implicit_waits.get());
            let loss = applied(f.step());
            assert!(loss.is_finite());
            assert_eq!(f.runner.counters().waits_last_step, 2);
            assert_eq!(f.ops.sync_calls.get() - s0, 2);
            assert_eq!(f.ops.implicit_waits.get(), i0, "no implicit waits");
        }
        assert_eq!(f.runner.counters().steps_applied, 5);
        assert_eq!(f.runner.counters().waits_total, 10);
        assert_eq!(f.state.scalars().step_count, 5);
    }
}

#[test]
fn non_finite_values_diverge_and_restore_the_state() {
    for (mode, inject, at, waits) in [NonFiniteMode::Host, NonFiniteMode::Gpu]
        .into_iter()
        .flat_map(|m| {
            [
                (m, Inject::Pooled, DivergePoint::AfterWait1Pooled, 1),
                (m, Inject::Upstream, DivergePoint::AfterWait2Upstream, 3),
                (m, Inject::Params, DivergePoint::AfterWait2Params, 3),
                (m, Inject::Moments, DivergePoint::AfterWait2Moments, 3),
            ]
        })
    {
        let mut f = try_fixture(true, PostUpdate::default(), mode, |_| {}).unwrap();
        applied(f.step());
        let before = f.snapshot().unwrap();
        f.ops.inject.set(Some(inject));
        match f.step() {
            Ok(StepOutcome::Diverged { at: got }) => assert_eq!(got, at),
            other => panic!("expected Diverged, got {other:?}"),
        }
        assert_eq!(
            f.runner.counters().waits_last_step,
            waits,
            "{mode:?} {at:?}"
        );
        assert_eq!(f.runner.counters().steps_diverged, 1);
        assert_eq!(f.snapshot().unwrap(), before, "{mode:?} {at:?}");
        assert!(!f.runner.is_poisoned() && !f.state.is_poisoned());
        applied(f.step());
        assert_eq!(f.state.scalars().step_count, 2);
    }
}

#[test]
fn failures_before_and_after_the_first_part() {
    // 最初の部品で失敗: 無傷で NotRun。
    let mut f = fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("embedding", 1, Kind::Err)));
    assert!(matches!(f.step(), Err(ReplayStepError::NotRun(_))));
    assert!(!f.runner.is_poisoned() && !f.state.is_poisoned());
    applied(f.step());

    // cb1 の途中（conv の token 失敗）: 計画だけ poison し、以後は何も積まない。
    let mut f = fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("conv_fwd", 1, Kind::Token)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    let n = f.ops.part_calls();
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert_eq!(f.ops.part_calls(), n);
    assert!(f.snapshot().is_ok());

    // cb2 の更新前の失敗: 計画だけ poison。
    let mut f = fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("split", 1, Kind::Err)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    assert!(f.snapshot().is_ok());
}

#[test]
fn failures_after_the_update_poison_the_state() {
    let post = || PostUpdate {
        zero_rows: vec![ZeroRows {
            param: 0,
            rows: 0..1,
        }],
    };
    for case in 0..3 {
        let mut f = fixture(true, post());
        match case {
            0 => f.ops.fail.set(Some(("adam", 1, Kind::Err))),
            1 => f.ops.fail.set(Some(("fill_rows", 1, Kind::Err))),
            _ => f.ops.fail_sync_at.set(Some(2)),
        }
        assert!(
            matches!(f.step(), Err(ReplayStepError::Poisoned(_))),
            "{case}"
        );
        assert!(f.runner.is_poisoned() && f.state.is_poisoned(), "{case}");
        assert!(f.snapshot().is_err(), "{case}");
    }
}

#[test]
fn a_failed_wait_one_poisons_the_plan_only() {
    let mut f = fixture(true, PostUpdate::default());
    f.ops.fail_sync_at.set(Some(1));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
}

#[test]
fn invalid_inputs_are_rejected_before_any_part() {
    let mut f = fixture(true, PostUpdate::default());
    let ok_ids = f.ids.clone();
    let ok_targets = f.targets.clone();
    let ok_masks = f.masks.clone();
    let cases: Vec<Edit> = vec![
        Box::new(|f| f.ids = Tensor::new(vec![99; 48], &[4, 12]).unwrap()),
        Box::new(|f| f.ids = Tensor::new(vec![0; 40], &[4, 10]).unwrap()),
        Box::new(|f| f.targets = Tensor::new(vec![0, 1, 2, 9], &[4]).unwrap()),
        Box::new(|f| f.targets = Tensor::new(vec![0, 1, -1, 2], &[4]).unwrap()),
        Box::new(|f| {
            let s = f.masks[0].shape().to_vec();
            f.masks[0] = Tensor::new(vec![0.5; s.iter().product()], &s).unwrap();
        }),
        Box::new(|f| {
            let s = f.masks[0].shape().to_vec();
            f.masks[0] = Tensor::new(vec![-1.0e9; s.iter().product()], &s).unwrap();
        }),
        Box::new(|f| f.masks.truncate(2)),
    ];
    for (i, edit) in cases.iter().enumerate() {
        edit(&mut f);
        assert!(
            matches!(f.step(), Err(ReplayStepError::NotRun(_))),
            "case {i}"
        );
        assert_eq!(f.ops.part_calls(), 0, "case {i}");
        assert_eq!(f.ops.sync_calls.get(), 0, "case {i}");
        assert!(!f.runner.is_poisoned());
        f.ids = ok_ids.clone();
        f.targets = ok_targets.clone();
        f.masks = ok_masks.clone();
    }
    applied(f.step());
}

#[test]
fn valid_mask_input_matches_the_additive_form() {
    let mut f = fixture(true, PostUpdate::default());
    let input = StepInput {
        ids: &f.ids,
        masks: MaskInput::Valid(None),
        targets: &f.targets,
        lr: 1e-2,
        weight_decay: 0.01,
    };
    assert!(matches!(
        f.runner.step(&f.ops, &mut f.state, &input),
        Ok(StepOutcome::Applied { .. })
    ));
    let bad = Tensor::new(vec![true; 7], &[7]).unwrap();
    let input = StepInput {
        ids: &f.ids,
        masks: MaskInput::Valid(Some(&bad)),
        targets: &f.targets,
        lr: 1e-2,
        weight_decay: 0.01,
    };
    assert!(matches!(
        f.runner.step(&f.ops, &mut f.state, &input),
        Err(ReplayStepError::NotRun(_))
    ));
}

#[test]
fn loss_and_bias_grad_come_from_the_existing_functions() {
    let mut f = fixture(true, PostUpdate::default());
    let loss = applied(f.step());
    let (mm, bias) = f.runner.read_mm_and_bias(&f.ops).unwrap();
    let logits = crate::eval::add(&mm, &bias);
    let l = crate::eval::cross_entropy_loss(&logits, &f.targets, 1, Reduction::Mean);
    assert_eq!(loss.to_bits(), l.host_slice()[0].to_bits());
    let seed = Tensor::full(l.shape(), 1.0f32).unwrap();
    let d = crate::grad::cross_entropy_loss_vjp(&logits, &f.targets, 1, Reduction::Mean, &seed);
    let want = crate::eval::reduce_bias_grad_rows(&d);
    let mem = f.ops.memory_ops().unwrap();
    let grads = mem.download(f.state.grads()).unwrap();
    let off = f.shapes[..8]
        .iter()
        .map(|s| s.iter().product::<usize>())
        .sum::<usize>();
    let got = &grads.host_slice()[off..off + want.len()];
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn post_update_zeroes_rows_but_keeps_the_moments() {
    let post = PostUpdate {
        zero_rows: vec![ZeroRows {
            param: 0,
            rows: 1..2,
        }],
    };
    let mut f = fixture(true, post);
    applied(f.step());
    let (p, sd) = f.snapshot().unwrap();
    let d = f.shapes[0][1];
    assert!(p[d..2 * d].iter().all(|&b| b == 0.0f32.to_bits()));
    let m = &sd["state.0.m"];
    assert!(m[d..2 * d].iter().any(|&b| b != 0));
    assert!(p[2 * d..3 * d].iter().any(|&b| b != 0));
}

#[test]
fn buffers_of_another_plan_are_rejected() {
    let plan_for = |c: &Cfg| {
        let tape = tape_of(c.mode);
        let (params, loss) = build(&tape, c);
        let spec = Spec::new(params, loss, c);
        try_build_plan(&tape, &spec.rec()).expect("plan")
    };
    let plan_a = plan_for(&Cfg::default());
    let plan_b = plan_for(&Cfg {
        t: 14,
        ..Cfg::default()
    });
    let ops = ReplayTestOps::new();
    let state = ResidentState::new(
        &ops,
        ParamLayout::from_plan(&plan_a).unwrap(),
        plan_a.key.optimizer,
    )
    .unwrap();
    let bufs_a = PlanBuffers::alloc(&ops, &plan_a, &state).unwrap();
    let r = ReplayRunner::new(&ops, plan_b, bufs_a, &state, PostUpdate::default());
    assert!(r.is_err());
}

#[test]
fn parts_and_batches_counters_match_the_encoded_work() {
    let mut f = fixture(true, PostUpdate::default());
    let before = f.ops.part_calls();
    applied(f.step());
    let c = f.runner.counters();
    assert_eq!(c.parts_last_step, f.ops.part_calls() - before);
    assert_eq!((c.batches_last_step, c.waits_last_step), (2, 2));
    assert_eq!(c.shadow_runs, 0);
}

fn calls_named(f: &Fixture, name: &str) -> usize {
    f.ops.calls.borrow().iter().filter(|&&n| n == name).count()
}

#[test]
fn host_mode_never_calls_the_check_part_or_allocates_flags() {
    let mut f = fixture(true, PostUpdate::default());
    applied(f.step());
    assert_eq!(f.runner.nonfinite_mode(), NonFiniteMode::Host);
    assert_eq!(calls_named(&f, "nonfinite"), 0);
    // 既定の検査は構築時に部品へ触れない（未対応のバックエンドでも構築できる）。
    assert!(
        try_fixture(true, PostUpdate::default(), NonFiniteMode::Host, |o| {
            o.nonfinite_unsupported.set(true)
        })
        .is_ok()
    );
}

#[test]
fn gpu_mode_waits_twice_and_places_each_check_after_the_last_writer() {
    let post = PostUpdate {
        zero_rows: vec![ZeroRows {
            param: 0,
            rows: 0..1,
        }],
    };
    let mut f = gpu_fixture(true, post);
    for _ in 0..3 {
        let (s0, i0) = (f.ops.sync_calls.get(), f.ops.implicit_waits.get());
        let before = f.ops.part_calls();
        let n0 = calls_named(&f, "nonfinite");
        applied(f.step());
        let c = f.runner.counters();
        assert_eq!((c.waits_last_step, c.batches_last_step), (2, 2));
        assert_eq!(f.ops.sync_calls.get() - s0, 2);
        assert_eq!(f.ops.implicit_waits.get(), i0, "no implicit waits");
        assert_eq!(c.parts_last_step, f.ops.part_calls() - before);
        assert_eq!(calls_named(&f, "nonfinite") - n0, 2);
        // cb2 の検査は fill_rows の後（最後の書き手の後）。
        let calls = f.ops.calls.borrow();
        assert_eq!(&calls[calls.len() - 2..], ["fill_rows", "nonfinite"]);
    }
    assert_eq!(f.state.scalars().step_count, 3);
}

#[test]
fn gpu_mode_without_the_part_fails_closed_instead_of_checking_on_the_host() {
    // 構築できない（計画は作られず、ホスト検査の再生にもならない）。
    let r = try_fixture(true, PostUpdate::default(), NonFiniteMode::Gpu, |o| {
        o.nonfinite_unsupported.set(true)
    });
    assert!(r.is_err());

    // 構築後に部品が使えなくなったら、cb1 の最後で Poisoned（計画のみ）。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.nonfinite_unsupported.set(true);
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
}

#[test]
fn gpu_mode_never_reads_a_step_as_finite_when_the_check_did_not_run() {
    // 待ち 1 側だけ飛ばす: 待ち 1 の直後に Poisoned（cb2 は積まない）。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.nonfinite_skip.set(Some(0));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    assert_eq!(f.runner.counters().waits_last_step, 1);

    // cb1 側だけ走り cb2 側を飛ばす: 語ごとに「走った」ビットを持つので隠れない。状態も poison。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.nonfinite_skip.set(Some(1));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && f.state.is_poisoned());
    assert!(f.snapshot().is_err());
}

#[test]
fn gpu_mode_check_failures_are_poisoned_like_other_parts() {
    // cb1 の検査の積み込みが失敗: 計画のみ。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("nonfinite", 1, Kind::Err)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    // cb2 の検査の積み込みが失敗: AdamW の後なので状態も poison。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("nonfinite", 2, Kind::Err)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && f.state.is_poisoned());
    // 実行後にトークンへ失敗が載る場合は、待ちで回収して Poisoned。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.fail.set(Some(("nonfinite", 1, Kind::Token)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
}

#[test]
fn gpu_mode_flags_are_reset_every_step() {
    // 待ち 2 側で Diverged した次の step が、古いビットで誤検出されない。
    let mut f = gpu_fixture(true, PostUpdate::default());
    f.ops.inject.set(Some(Inject::Params));
    assert!(matches!(
        f.step(),
        Ok(StepOutcome::Diverged {
            at: DivergePoint::AfterWait2Params
        })
    ));
    applied(f.step());
    applied(f.step());
    // 待ち 1 側で Diverged した次の step（cb2 を積んでいないので語 1 は古いまま）も同様。
    f.ops.inject.set(Some(Inject::Pooled));
    assert!(matches!(
        f.step(),
        Ok(StepOutcome::Diverged {
            at: DivergePoint::AfterWait1Pooled
        })
    ));
    applied(f.step());
}

#[test]
fn flag_words_are_validated_before_the_categories_are_read() {
    use super::run::read_flag_word as read;
    let t = |bits: u32| Tensor::new(vec![f32::from_bits(bits), 0.0], &[2]).unwrap();
    // 走った印が無ければ、カテゴリが立っていなくても Err。
    assert!(read(&t(0), (0, 7), true).is_err());
    assert!(read(&t(0), (1, 7), true).is_err());
    // 対象の無い側は印を要求せず有限として扱う。
    assert_eq!(read(&t(0), (0, 7), false).unwrap(), 0);
    // 既知のカテゴリだけを返し、未知のビットは Err。
    assert_eq!(read(&t(NONFINITE_RAN_BIT | 5), (0, 7), true).unwrap(), 5);
    assert!(read(&t(NONFINITE_RAN_BIT | 8), (0, 7), true).is_err());
    // 語が足りなければ Err。
    assert!(read(&t(NONFINITE_RAN_BIT), (2, 7), true).is_err());
}

// 待ち方（wait｜spin）。spin は待ちの primitive だけを替え、確認・検査・commit の順序は変えない。

fn spin_fixture(mode: NonFiniteMode) -> Fixture {
    let mut f = try_fixture(true, PostUpdate::default(), mode, |_| {}).unwrap();
    f.runner = f.runner.with_wait_spin(true);
    f
}

/// 部品の呼び出しと、待ち（`sync`・`spin`）・`submit` の並び。
fn calls_and_waits(f: &Fixture) -> (Vec<&'static str>, Vec<&'static str>) {
    (f.ops.calls.borrow().clone(), f.ops.log.borrow().clone())
}

#[test]
fn wait_mode_never_calls_the_spin_primitive() {
    let mut f = fixture(true, PostUpdate::default());
    for _ in 0..3 {
        applied(f.step());
    }
    assert_eq!(f.ops.spin_calls.get(), 0);
    assert_eq!(f.ops.sync_calls.get(), 6);
    assert!(!f.runner.wait_spin());
}

#[test]
fn spin_mode_replaces_both_waits_and_keeps_the_count() {
    for mode in [NonFiniteMode::Host, NonFiniteMode::Gpu] {
        let mut f = spin_fixture(mode);
        for _ in 0..4 {
            let (s0, p0, i0) = (
                f.ops.sync_calls.get(),
                f.ops.spin_calls.get(),
                f.ops.implicit_waits.get(),
            );
            assert!(applied(f.step()).is_finite());
            assert_eq!(f.ops.spin_calls.get() - p0, 2, "{mode:?}");
            assert_eq!(f.ops.sync_calls.get(), s0, "{mode:?}");
            assert_eq!(f.ops.implicit_waits.get(), i0, "{mode:?}");
            assert_eq!(f.runner.counters().waits_last_step, 2);
        }
        assert_eq!(f.runner.counters().waits_total, 8);
        assert_eq!(f.state.scalars().step_count, 4);
    }
}

#[test]
fn spin_mode_keeps_the_order_of_wait_mode() {
    for mode in [NonFiniteMode::Host, NonFiniteMode::Gpu] {
        let mut w = try_fixture(true, PostUpdate::default(), mode, |_| {}).unwrap();
        let mut s = spin_fixture(mode);
        for _ in 0..3 {
            // dropout 乱数がプロセス共有のため、値の bit 一致は見ない（eager との一致は実機の verify-replay）。
            applied(w.step());
            applied(s.step());
        }
        let (wc, wl) = calls_and_waits(&w);
        let (sc, sl) = calls_and_waits(&s);
        assert_eq!(wc, sc, "{mode:?}: part calls");
        let spun: Vec<_> = wl
            .iter()
            .map(|&e| if e == "sync" { "spin" } else { e })
            .collect();
        assert_eq!(spun, sl, "{mode:?}: wait order");
    }
}

#[test]
fn spin_failure_at_wait_one_poisons_the_plan_only() {
    let mut f = spin_fixture(NonFiniteMode::Host);
    f.ops.fail_any_wait_at.set(Some(1));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    assert_eq!(f.runner.counters().waits_last_step, 1);
    assert_eq!(f.state.scalars().step_count, 0);
    assert!(f.snapshot().is_ok());
}

#[test]
fn spin_failure_at_wait_two_poisons_the_state_without_commit() {
    for mode in [NonFiniteMode::Host, NonFiniteMode::Gpu] {
        let mut f = spin_fixture(mode);
        applied(f.step());
        f.ops.fail_any_wait_at.set(Some(f.ops.spin_calls.get() + 2));
        assert!(
            matches!(f.step(), Err(ReplayStepError::Poisoned(_))),
            "{mode:?}"
        );
        assert!(f.runner.is_poisoned() && f.state.is_poisoned(), "{mode:?}");
        assert_eq!(f.state.scalars().step_count, 1, "{mode:?}");
        assert!(f.snapshot().is_err(), "{mode:?}");
    }
}

#[test]
fn a_deferred_token_failure_is_collected_after_the_spin() {
    let mut f = spin_fixture(NonFiniteMode::Host);
    f.ops.fail.set(Some(("conv_fwd", 1, Kind::Token)));
    assert!(matches!(f.step(), Err(ReplayStepError::Poisoned(_))));
    assert!(f.runner.is_poisoned() && !f.state.is_poisoned());
    assert_eq!(f.ops.spin_calls.get(), 1);
    assert_eq!(f.ops.sync_calls.get(), 0);
}

#[test]
fn non_finite_values_diverge_and_restore_under_spin() {
    for (mode, inject, at, waits) in [NonFiniteMode::Host, NonFiniteMode::Gpu]
        .into_iter()
        .flat_map(|m| {
            [
                (m, Inject::Pooled, DivergePoint::AfterWait1Pooled, 1),
                (m, Inject::Upstream, DivergePoint::AfterWait2Upstream, 3),
                (m, Inject::Params, DivergePoint::AfterWait2Params, 3),
                (m, Inject::Moments, DivergePoint::AfterWait2Moments, 3),
            ]
        })
    {
        let mut f = spin_fixture(mode);
        applied(f.step());
        let before = f.snapshot().unwrap();
        let p0 = f.ops.spin_calls.get();
        f.ops.inject.set(Some(inject));
        match f.step() {
            Ok(StepOutcome::Diverged { at: got }) => assert_eq!(got, at),
            other => panic!("expected Diverged, got {other:?}"),
        }
        assert_eq!(
            f.runner.counters().waits_last_step,
            waits,
            "{mode:?} {at:?}"
        );
        assert_eq!(f.ops.spin_calls.get() - p0, waits, "{mode:?} {at:?}");
        assert_eq!(f.state.scalars().step_count, 1, "{mode:?} {at:?}");
        assert_eq!(f.snapshot().unwrap(), before, "{mode:?} {at:?}");
        assert!(!f.runner.is_poisoned() && !f.state.is_poisoned());
        applied(f.step());
        assert_eq!(f.state.scalars().step_count, 2);
    }
}

#[test]
fn submit_and_finish_spin_each_wait_and_submit_comes_before_the_second() {
    let mut f = spin_fixture(NonFiniteMode::Gpu);
    let input = StepInput {
        ids: &f.ids,
        masks: MaskInput::Additive(&f.masks),
        targets: &f.targets,
        lr: 1e-2,
        weight_decay: 0.01,
    };
    let launched = f
        .runner
        .submit(&f.ops, &mut f.state, &input, None, true)
        .unwrap();
    assert!(matches!(launched, super::run::Launched::InFlight));
    assert_eq!(f.ops.spin_calls.get(), 1);
    assert!(f.ops.log.borrow().last() == Some(&"submit"));
    assert_eq!(f.state.scalars().step_count, 0);
    f.runner.finish(&f.ops, &mut f.state).unwrap();
    assert_eq!(f.ops.log.borrow().as_slice(), ["spin", "submit", "spin"]);
    assert_eq!(f.ops.sync_calls.get(), 0);
    assert_eq!(f.state.scalars().step_count, 1);
}
