//! 常駐状態の単体テスト（合成 `BackendOps`。実物の CPU カーネルとの突き合わせは backend-cpu 側）。

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
use fandhe_ai_tensor_core::replay_ref::transpose_copy_ref;
use fandhe_ai_tensor_core::{
    AdamStepConfig, AdamStepKind, AdamStepSegment, BackendError, BackendOps, Device, DeviceBuffer,
    DeviceBufferView, DispatchFailureCell, LambMoments, Tensor,
};

use super::OptimizerKey;
use super::state::{ParamLayout, ResidentState};
use crate::nn::optim::{AdamW, AdamWConfig, OptimizerStateDict};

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

fn unsupported<T>() -> Result<T, BackendError> {
    Err(BackendError::Unsupported("StateTestOps".into()))
}

/// ホストの `Vec` をハンドルに持つ合成バックエンド。grouped AdamW は CPU 実装と同じ演算列。
pub(super) struct StateTestOps {
    pub(super) has_mem: bool,
    pub(super) grouped: bool,
    pub(super) transpose: bool,
    pub(super) adam_calls: RefCell<Vec<(AdamStepConfig, Vec<AdamStepSegment>)>>,
    pub(super) sync_calls: Cell<usize>,
    pub(super) fail_sync: Cell<bool>,
    pub(super) fail_upload: Cell<bool>,
}

impl StateTestOps {
    pub(super) fn new() -> Self {
        Self {
            has_mem: true,
            grouped: true,
            transpose: true,
            adam_calls: RefCell::new(Vec::new()),
            sync_calls: Cell::new(0),
            fail_sync: Cell::new(false),
            fail_upload: Cell::new(false),
        }
    }
}

impl MemoryOps for StateTestOps {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        let n: usize = shape.iter().product();
        let h: Box<dyn BufferHandle> = Box::new(Handle { data: vec![0.0; n] });
        Ok(DeviceBuffer::new(Device::Cpu, shape.to_vec(), h))
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        let h: Box<dyn BufferHandle> = Box::new(Handle {
            data: t.contiguous().as_slice().unwrap_or(&[]).to_vec(),
        });
        Ok(DeviceBuffer::new(Device::Cpu, t.shape().to_vec(), h))
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        let d = data(b)?.clone();
        Tensor::new(d, b.shape()).map_err(BackendError::ShapeMismatch)
    }
    fn upload_into(
        &self,
        t: &Tensor<f32>,
        dst: &mut DeviceBuffer<f32>,
        off: usize,
    ) -> Result<(), BackendError> {
        if self.fail_upload.get() {
            return Err(BackendError::Unsupported("upload failed".into()));
        }
        let src = t.contiguous();
        let src = src.as_slice().unwrap_or(&[]);
        let d = data_mut(dst)?;
        let end = off
            .checked_add(src.len())
            .filter(|&e| e <= d.len())
            .ok_or_else(|| BackendError::InvalidArgument("range".into()))?;
        d[off..end].copy_from_slice(src);
        Ok(())
    }
}

impl BackendOps for StateTestOps {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        self.has_mem.then_some(self as &dyn MemoryOps)
    }
    fn synchronize_device(&self) -> Result<(), BackendError> {
        self.sync_calls.set(self.sync_calls.get() + 1);
        if self.fail_sync.get() {
            return Err(BackendError::Unsupported("sync failed".into()));
        }
        Ok(())
    }
    fn supports_grouped_optimizer_step(&self) -> bool {
        self.grouped
    }
    fn adam_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &AdamStepConfig,
        segments: &[AdamStepSegment],
    ) -> Result<(), BackendError> {
        self.adam_calls
            .borrow_mut()
            .push((*config, segments.to_vec()));
        let total: usize = segments.iter().map(|s| s.numel).sum();
        let g = data(grad)?.clone();
        let p = data_mut(param)?;
        if total != p.len() || g.len() != p.len() {
            return Err(BackendError::InvalidArgument("segments".into()));
        }
        let m = data_mut(moments.m)?;
        let v = data_mut(moments.v)?;
        let mut off = 0;
        for s in segments {
            for j in off..off + s.numel {
                let (pj, gj) = (p[j], g[j]);
                let p_eff = pj * s.decay_factor;
                let m_new = f32::mul_add(config.beta1, m[j], (1.0 - config.beta1) * gj);
                let v_new = f32::mul_add(config.beta2, v[j], (1.0 - config.beta2) * gj * gj);
                m[j] = m_new;
                v[j] = v_new;
                let denom = v_new.sqrt() / config.bias_correction2_sqrt + config.eps;
                p[j] = p_eff - s.step_size * m_new / denom;
            }
            off += s.numel;
        }
        Ok(())
    }
    fn transpose_copy_tracked(
        &self,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        if !self.transpose {
            return unsupported();
        }
        let &[b, p, q] = src.shape() else {
            return Err(BackendError::InvalidArgument("rank".into()));
        };
        let s = &data(src.buffer())?[src.offset()..src.offset() + src.numel()];
        transpose_copy_ref(s, [b, p, q], data_mut(out)?, out_offset)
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

const SHAPES: [&[usize]; 4] = [&[3, 2], &[4], &[1, 5], &[2]];

fn layout() -> ParamLayout {
    ParamLayout::for_shapes(&SHAPES.map(|s| s.to_vec()))
}

fn adamw(bias_correction: bool, lr: f32, wd: f32) -> AdamW {
    AdamW::new(AdamWConfig {
        lr,
        weight_decay: wd,
        ..AdamWConfig::default()
    })
    .unwrap()
    .with_bias_correction(bias_correction)
}

fn init_params() -> Vec<Tensor<f32>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let n: usize = s.iter().product();
            let d = (0..n)
                .map(|j| 0.3 * (j as f32) - 0.1 * i as f32 + 0.05)
                .collect();
            Tensor::new(d, s).unwrap()
        })
        .collect()
}

fn grads(step: usize) -> Vec<Tensor<f32>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let n: usize = s.iter().product();
            let d = (0..n)
                .map(|j| 0.01 * (step as f32 + 1.0) * ((j + i) as f32 - 2.0) + 0.003 * j as f32)
                .collect();
            Tensor::new(d, s).unwrap()
        })
        .collect()
}

fn flat(ts: &[Tensor<f32>]) -> Vec<f32> {
    ts.iter()
        .flat_map(|t| t.contiguous().as_slice().unwrap().to_vec())
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn sd_bits(opt: &AdamW) -> HashMap<String, Vec<u32>> {
    opt.state_dict()
        .unwrap()
        .into_iter()
        .map(|(k, t)| (k, bits(t.contiguous().as_slice().unwrap())))
        .collect()
}

fn state(ops: &StateTestOps, bc: bool) -> ResidentState {
    let key = OptimizerKey::from_adamw(&adamw(bc, 1e-3, 0.01));
    ResidentState::new(ops, layout(), key).unwrap()
}

fn write_grads(ops: &StateTestOps, st: &mut ResidentState, g: &[Tensor<f32>]) {
    let t = Tensor::new(flat(g), &[st.grads().numel()]).unwrap();
    ops.memory_ops()
        .unwrap()
        .upload_into(&t, st.grads_mut(), 0)
        .unwrap();
}

fn device_step(ops: &StateTestOps, st: &mut ResidentState, lr: f32, wd: f32, g: &[Tensor<f32>]) {
    let token = DispatchFailureCell::new();
    write_grads(ops, st, g);
    let pending = st.prepare_adamw(lr, wd).unwrap();
    st.encode_adamw(ops, &pending, &token).unwrap();
    ops.synchronize_device().unwrap();
    assert!(!token.is_set());
    st.commit_adamw(pending).unwrap();
}

fn host_step(opt: &mut AdamW, params: &mut Vec<Tensor<f32>>, g: &[Tensor<f32>]) {
    let pg: Vec<_> = params.iter().zip(g.iter()).collect();
    *params = opt.step(&pg).unwrap();
}

#[test]
fn matches_host_adamw_for_20_steps() {
    for bc in [true, false] {
        for (lr, wd) in [(1e-3f32, 0.01f32), (3e-3, 0.0)] {
            let ops = StateTestOps::new();
            let mut st = state(&ops, bc);
            let mut host = adamw(bc, lr, wd);
            let mut host_params = init_params();
            let dev_opt = adamw(bc, lr, wd);
            st.import_from_host(&ops, &dev_opt, &host_params).unwrap();
            let mut cur_lr = lr;
            for step in 0..20 {
                if step == 10 {
                    cur_lr = lr * 0.5;
                    host.set_lr(cur_lr).unwrap();
                }
                let g = grads(step);
                host_step(&mut host, &mut host_params, &g);
                device_step(&ops, &mut st, cur_lr, wd, &g);
            }
            let token = DispatchFailureCell::new();
            let mut out_opt = adamw(bc, lr, wd);
            let out = st.export_to_host(&ops, &token, &mut out_opt).unwrap();
            assert_eq!(
                bits(&flat(&out)),
                bits(&flat(&host_params)),
                "bc={bc} lr={lr} wd={wd}"
            );
            assert_eq!(sd_bits(&out_opt), sd_bits(&host), "bc={bc} lr={lr} wd={wd}");
            assert_eq!(out_opt.step_count(), 20);
            assert_eq!(ops.adam_calls.borrow().len(), 20);
        }
    }
}

#[test]
fn passes_expected_coefficients() {
    let ops = StateTestOps::new();
    let (lr, wd) = (2e-3f32, 0.01f32);
    // 補正なし: step_size == lr・bias_correction2_sqrt == 1.0。
    let mut st = state(&ops, false);
    device_step(&ops, &mut st, lr, wd, &grads(0));
    {
        let calls = ops.adam_calls.borrow();
        let (c, segs) = &calls[0];
        assert_eq!(c.kind, AdamStepKind::Decoupled);
        assert_eq!(c.step_size.to_bits(), lr.to_bits());
        assert_eq!(c.bias_correction2_sqrt.to_bits(), 1.0f32.to_bits());
        assert_eq!(
            segs.iter().map(|s| s.numel).sum::<usize>(),
            st.params().numel()
        );
        assert!(
            segs.iter()
                .all(|s| s.decay_factor.to_bits() == (1.0 - lr * wd).to_bits())
        );
    }
    // 補正あり: ホストと同じ式。
    let mut st = state(&ops, true);
    device_step(&ops, &mut st, lr, wd, &grads(0));
    let calls = ops.adam_calls.borrow();
    let (c, _) = &calls[1];
    let cfg = AdamWConfig::default();
    let (b1, b2) = (cfg.beta1 as f64, cfg.beta2 as f64);
    assert_eq!(
        c.step_size.to_bits(),
        ((lr as f64 / (1.0 - b1)) as f32).to_bits()
    );
    assert_eq!(
        c.bias_correction2_sqrt.to_bits(),
        ((1.0 - b2).sqrt() as f32).to_bits()
    );
}

#[test]
fn import_export_round_trip() {
    for k in [0usize, 1, 5] {
        for bc in [true, false] {
            let mut host = adamw(bc, 1e-3, 0.01);
            let mut hp = init_params();
            for s in 0..k {
                host_step(&mut host, &mut hp, &grads(s));
            }
            let ops = StateTestOps::new();
            let mut st = state(&ops, bc);
            st.import_from_host(&ops, &host, &hp).unwrap();
            let mut out_opt = adamw(bc, 1e-3, 0.01);
            let out = st
                .export_to_host(&ops, &DispatchFailureCell::new(), &mut out_opt)
                .unwrap();
            assert_eq!(bits(&flat(&out)), bits(&flat(&hp)));
            assert_eq!(sd_bits(&out_opt), sd_bits(&host), "k={k} bc={bc}");
        }
    }
}

fn snapshot(st: &ResidentState, ops: &StateTestOps) -> Vec<u32> {
    let sd = adamw(true, 1e-3, 0.01);
    let mut o = sd;
    let out = st
        .export_to_host(ops, &DispatchFailureCell::new(), &mut o)
        .unwrap();
    let mut v = bits(&flat(&out));
    let mut keys: Vec<_> = sd_bits(&o).into_iter().collect();
    keys.sort();
    for (_, b) in keys {
        v.extend(b);
    }
    v
}

#[test]
fn rejects_bad_import_without_changing_state() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let mut host = adamw(true, 1e-3, 0.01);
    let mut hp = init_params();
    host_step(&mut host, &mut hp, &grads(0));
    st.import_from_host(&ops, &host, &hp).unwrap();
    let before = snapshot(&st, &ops);

    // 形の不一致。
    let mut bad = hp.clone();
    bad[1] = Tensor::new(vec![0.0; 5], &[5]).unwrap();
    assert!(st.import_from_host(&ops, &host, &bad).is_err());
    // params 数の不一致。
    assert!(st.import_from_host(&ops, &host, &hp[..3]).is_err());
    // slot 数の不一致（別の形で 1 step した optimizer）。
    let mut other = adamw(true, 1e-3, 0.01);
    let one = Tensor::new(vec![1.0, 2.0], &[2]).unwrap();
    other.step(&[(&one, &one)]).unwrap();
    assert!(st.import_from_host(&ops, &other, &hp).is_err());
    // 補正の有無・β の不一致（key 不一致）。
    assert!(
        st.import_from_host(&ops, &adamw(false, 1e-3, 0.01), &hp)
            .is_err()
    );
    let beta = AdamW::new(AdamWConfig {
        beta1: 0.8,
        ..AdamWConfig::default()
    })
    .unwrap();
    assert!(st.import_from_host(&ops, &beta, &hp).is_err());
    assert_eq!(snapshot(&st, &ops), before);
}

#[test]
fn restore_reserve_returns_to_pre_step_state() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let mut host = adamw(true, 1e-3, 0.01);
    let mut hp = init_params();
    host_step(&mut host, &mut hp, &grads(0));
    st.import_from_host(&ops, &host, &hp).unwrap();
    let before = snapshot(&st, &ops);
    let scalars = st.scalars();

    let token = DispatchFailureCell::new();
    assert!(st.restore_reserve(&ops, &token).is_err(), "予備なしは Err");
    st.snapshot_reserve(&ops, &token).unwrap();
    write_grads(&ops, &mut st, &grads(1));
    let pending = st.prepare_adamw(1e-3, 0.01).unwrap();
    st.encode_adamw(&ops, &pending, &token).unwrap();
    assert_ne!(snapshot(&st, &ops), before);
    st.restore_reserve(&ops, &token).unwrap();
    drop(pending);
    assert_eq!(snapshot(&st, &ops), before);
    assert_eq!(st.scalars(), scalars);
}

#[test]
fn stale_pending_is_rejected() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let p1 = st.prepare_adamw(1e-3, 0.0).unwrap();
    let p2 = st.prepare_adamw(1e-3, 0.0).unwrap();
    st.commit_adamw(p1).unwrap();
    assert!(st.commit_adamw(p2).is_err());
    assert!(st.prepare_adamw(f32::NAN, 0.0).is_err());
    assert!(st.prepare_adamw(1e-3, -1.0).is_err());
}

#[test]
fn first_import_transfer_failure_poisons_state() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    ops.fail_upload.set(true);
    assert!(
        st.import_from_host(&ops, &adamw(true, 1e-3, 0.01), &init_params())
            .is_err()
    );
    ops.fail_upload.set(false);
    // 失敗済みの状態は、空トークンでの再 export・prepare・再 import も拒否する。
    let mut o = adamw(true, 1e-3, 0.01);
    assert!(
        st.export_to_host(&ops, &DispatchFailureCell::new(), &mut o)
            .is_err()
    );
    assert!(st.prepare_adamw(1e-3, 0.0).is_err());
    assert!(
        st.import_from_host(&ops, &adamw(true, 1e-3, 0.01), &init_params())
            .is_err()
    );
}

#[test]
fn pending_is_bound_to_state_and_import_revision() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let mut other = state(&ops, true);
    let token = DispatchFailureCell::new();
    let pending = st.prepare_adamw(1e-3, 0.0).unwrap();
    assert!(other.encode_adamw(&ops, &pending, &token).is_err());
    assert!(other.commit_adamw(pending).is_err());
    // import 後は、step_count が同じでも旧 pending を拒否する。
    let pending = st.prepare_adamw(1e-3, 0.0).unwrap();
    st.import_from_host(&ops, &adamw(true, 1e-3, 0.01), &init_params())
        .unwrap();
    assert!(st.encode_adamw(&ops, &pending, &token).is_err());
    assert!(st.commit_adamw(pending).is_err());
}

#[test]
fn export_fails_when_token_is_set() {
    let ops = StateTestOps::new();
    let st = state(&ops, true);
    let token = DispatchFailureCell::new();
    token.set(BackendError::Unsupported("x".into()));
    let mut o = adamw(true, 1e-3, 0.01);
    assert!(st.export_to_host(&ops, &token, &mut o).is_err());
}

#[test]
fn export_failure_poisons_state() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let token = DispatchFailureCell::new();
    token.set(BackendError::Unsupported("x".into()));
    let mut o = adamw(true, 1e-3, 0.01);
    assert!(st.export_to_host(&ops, &token, &mut o).is_err());
    // 失敗は消費済みでも、再 export・prepare・commit・restore は拒否される。
    assert!(!token.is_set());
    assert!(
        st.export_to_host(&ops, &DispatchFailureCell::new(), &mut o)
            .is_err()
    );
    assert!(st.prepare_adamw(1e-3, 0.0).is_err());
    assert!(st.snapshot_reserve(&ops, &token).is_err());
}

#[test]
fn export_sync_failure_poisons_state() {
    let ops = StateTestOps::new();
    let st = state(&ops, true);
    let mut o = adamw(true, 1e-3, 0.01);
    ops.fail_sync.set(true);
    assert!(
        st.export_to_host(&ops, &DispatchFailureCell::new(), &mut o)
            .is_err()
    );
    // 同期が回復し別の空トークンでも、poison 済みのため export は拒否される。
    ops.fail_sync.set(false);
    assert!(
        st.export_to_host(&ops, &DispatchFailureCell::new(), &mut o)
            .is_err()
    );
    assert!(st.prepare_adamw(1e-3, 0.0).is_err());
}

#[test]
fn commit_rejects_poisoned_state() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let pending = st.prepare_adamw(1e-3, 0.0).unwrap();
    let token = DispatchFailureCell::new();
    token.set(BackendError::Unsupported("x".into()));
    let mut o = adamw(true, 1e-3, 0.01);
    assert!(st.export_to_host(&ops, &token, &mut o).is_err());
    let before = st.scalars();
    assert!(st.commit_adamw(pending).is_err());
    assert_eq!(st.scalars(), before);
}

#[test]
fn committed_step_invalidates_reserve() {
    let ops = StateTestOps::new();
    let mut st = state(&ops, true);
    let token = DispatchFailureCell::new();
    st.snapshot_reserve(&ops, &token).unwrap();
    let pending = st.prepare_adamw(1e-3, 0.0).unwrap();
    st.encode_adamw(&ops, &pending, &token).unwrap();
    st.commit_adamw(pending).unwrap();
    assert!(st.restore_reserve(&ops, &token).is_err());
}

#[test]
fn fails_closed_without_required_capabilities() {
    let key = OptimizerKey::from_adamw(&adamw(true, 1e-3, 0.01));
    let no_mem = StateTestOps {
        has_mem: false,
        ..StateTestOps::new()
    };
    assert!(ResidentState::new(&no_mem, layout(), key).is_err());
    let no_grouped = StateTestOps {
        grouped: false,
        ..StateTestOps::new()
    };
    assert!(ResidentState::new(&no_grouped, layout(), key).is_err());

    let no_copy = StateTestOps {
        transpose: false,
        ..StateTestOps::new()
    };
    let mut st = ResidentState::new(&no_copy, layout(), key).unwrap();
    assert!(
        st.snapshot_reserve(&no_copy, &DispatchFailureCell::new())
            .is_err()
    );
}
