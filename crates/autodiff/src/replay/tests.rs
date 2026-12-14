//! 構造キーと再生計画の単体テスト（CPU・合成 `BackendOps`）。

use std::sync::Arc;

use fandhe_ai_tensor_core::Tensor;

use super::key::StructKey;
use super::lower::{Part, build_plan, try_build_plan};
use super::{Lowering, OptimizerKey, RecordSpec, UnsupportedReason as R};
use crate::conv_pool_fused::__conv1d_relu_add_max;
use crate::custom::CustomFunction;
use crate::error::AutodiffError;
use crate::nn::optim::{AdamW, AdamWConfig};
use crate::tape::{NodeId, Tape};
use crate::test_support::{FusedBwdMode, FusedFwdMode, fused_pool_test_ops};
use crate::var::{Reduction, Var};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Extra {
    None,
    Relu,
    Custom,
    Checkpoint,
    Hook,
    DerivedMask,
}

#[derive(Clone)]
pub(super) struct Cfg {
    pub(super) b: usize,
    pub(super) t: usize,
    pub(super) d: usize,
    pub(super) o: usize,
    pub(super) ks: Vec<usize>,
    pub(super) vocab: usize,
    pub(super) classes: usize,
    pub(super) p: f32,
    pub(super) padding_idx: Option<usize>,
    pub(super) seed: usize,
    pub(super) mode: FusedFwdMode,
    pub(super) extra: Extra,
    pub(super) public_first: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg {
            b: 4,
            t: 12,
            d: 8,
            o: 3,
            ks: vec![3, 5, 3],
            vocab: 10,
            classes: 4,
            p: 0.5,
            padding_idx: Some(0),
            seed: 1,
            mode: FusedFwdMode::Ok,
            extra: Extra::None,
            public_first: false,
        }
    }
}

fn vals(len: usize, seed: usize) -> Vec<f32> {
    const TABLE: [f32; 9] = [0.5, -0.5, 1.0, 2.0, -1.0, 1.5, 0.25, -0.25, 0.75];
    (0..len)
        .map(|i| TABLE[(i * 7 + i / 3 + seed * 5) % TABLE.len()])
        .collect()
}

fn tensor(len: usize, shape: &[usize], seed: usize) -> Tensor<f32> {
    Tensor::new(vals(len, seed), shape).unwrap()
}

struct Ident;

impl CustomFunction for Ident {
    fn name(&self) -> &str {
        "ident"
    }
    fn output_shape(&self, s: &[&[usize]]) -> Result<Vec<usize>, AutodiffError> {
        Ok(s[0].to_vec())
    }
    fn forward(&self, i: &[&Tensor<f32>]) -> Result<Tensor<f32>, AutodiffError> {
        Ok(i[0].clone())
    }
    fn backward(
        &self,
        _: &[&Tensor<f32>],
        _: &Tensor<f32>,
        up: &Tensor<f32>,
        _: &[bool],
    ) -> Result<Vec<Option<Tensor<f32>>>, AutodiffError> {
        Ok(vec![Some(up.clone())])
    }
}

pub(super) fn tape_of(mode: FusedFwdMode) -> Tape {
    Tape::new_with_ops(fused_pool_test_ops(mode, FusedBwdMode::Ref))
}

/// 縮小した C3 型の step を積み、逆伝播まで流す。返り値は (params, loss)。
pub(super) fn build(tape: &Tape, c: &Cfg) -> (Vec<NodeId>, NodeId) {
    let mut params = Vec::new();
    let mut leaf = |t: &Tensor<f32>| {
        let v = tape.var(t);
        params.push(v.node_id());
        v
    };
    let emb_w = leaf(&tensor(c.vocab * c.d, &[c.vocab, c.d], c.seed));
    let mut convs = Vec::new();
    for (i, &k) in c.ks.iter().enumerate() {
        let w = leaf(&tensor(c.o * c.d * k, &[c.o, c.d, k], c.seed + 10 * i + 1));
        let b = leaf(&tensor(c.o, &[c.o], c.seed + 10 * i + 2));
        convs.push((w, b, k));
    }
    let hidden = c.o * c.ks.len();
    let fc_w = leaf(&tensor(
        hidden * c.classes,
        &[hidden, c.classes],
        c.seed + 3,
    ));
    let fc_b = leaf(&tensor(c.classes, &[c.classes], c.seed + 4));

    let ids: Vec<i32> = (0..c.b * c.t)
        .map(|i| ((i * 3 + c.seed) % c.vocab) as i32)
        .collect();
    let ids = Tensor::new(ids, &[c.b, c.t]).unwrap();
    let e = emb_w.embedding(&ids, c.padding_idx).unwrap();
    if c.extra == Extra::Hook {
        tape.register_backward_hook(&e, |_| Ok(())).unwrap();
    }
    let x = e.transpose(1, 2).unwrap();
    let mut pooled = Vec::new();
    for (i, (w, b, k)) in convs.iter().enumerate() {
        let pad = k / 2;
        let t_out = c.t + 2 * pad + 1 - k;
        let mut m = vec![0.0f32; c.b * t_out];
        for (j, v) in m.iter_mut().enumerate() {
            if !j.is_multiple_of(t_out) && (j * 5 + c.seed).is_multiple_of(3) {
                *v = -1e9;
            }
        }
        let out = if i == 0 && c.public_first {
            let valid: Vec<bool> = m.iter().map(|&v| v == 0.0).collect();
            let valid = Tensor::new(valid, &[c.b, t_out]).unwrap();
            x.conv1d_relu_masked_max(w, Some(b), pad, Some(&valid))
                .unwrap()
        } else {
            let mask = if c.extra == Extra::DerivedMask {
                let flat = tape.var_no_grad(&Tensor::new(m, &[c.b, t_out]).unwrap());
                flat.reshape(&[c.b, 1, t_out]).unwrap()
            } else {
                tape.var_no_grad(&Tensor::new(m, &[c.b, 1, t_out]).unwrap())
            };
            __conv1d_relu_add_max(&x, w, Some(b), &mask, pad).unwrap()
        };
        pooled.push(out);
    }
    let cat = Var::cat(&pooled, 1).unwrap();
    let mut h = cat.dropout(c.p, true).unwrap();
    match c.extra {
        Extra::Relu => h = h.relu(),
        Extra::Custom => h = tape.custom(Arc::new(Ident), &[h]).unwrap(),
        _ => {}
    }
    let mm = if c.extra == Extra::Checkpoint {
        tape.checkpoint(|| h.matmul(&fc_w)).unwrap()
    } else {
        h.matmul(&fc_w).unwrap()
    };
    let logits = mm.add(&fc_b).unwrap();
    let targets: Vec<i32> = (0..c.b).map(|i| (i % c.classes) as i32).collect();
    let targets = Tensor::new(targets, &[c.b]).unwrap();
    let loss = logits
        .cross_entropy_loss(&targets, 1, Reduction::Mean)
        .unwrap();
    tape.backward(&loss).unwrap();
    (params, loss.node_id())
}

pub(super) fn adamw(bias_correction: bool, lr: f32, wd: f32) -> AdamW {
    AdamW::new(AdamWConfig {
        lr,
        weight_decay: wd,
        ..AdamWConfig::default()
    })
    .unwrap()
    .with_bias_correction(bias_correction)
}

pub(super) struct Spec {
    pub(super) params: Vec<NodeId>,
    pub(super) loss: NodeId,
    pub(super) opt: OptimizerKey,
    pub(super) p: Option<f32>,
    pub(super) lowering: Lowering,
    pub(super) generation: u64,
    pub(super) create_graph: bool,
}

impl Spec {
    pub(super) fn new(params: Vec<NodeId>, loss: NodeId, c: &Cfg) -> Self {
        Spec {
            params,
            loss,
            opt: OptimizerKey::from_adamw(&adamw(true, 1e-3, 0.01)),
            p: Some(c.p),
            lowering: Lowering::A,
            generation: 0,
            create_graph: false,
        }
    }
    pub(super) fn rec(&self) -> RecordSpec<'_> {
        RecordSpec {
            params: &self.params,
            loss: self.loss,
            optimizer: self.opt,
            dropout_p: self.p,
            lowering: self.lowering,
            device_generation: self.generation,
            create_graph: self.create_graph,
        }
    }
}

fn reason(c: &Cfg, edit: impl FnOnce(&mut Spec)) -> R {
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, c);
    let mut s = Spec::new(params, loss, c);
    edit(&mut s);
    assert!(try_build_plan(&tape, &s.rec()).is_none());
    build_plan(&tape, &s.rec()).unwrap_err()
}

fn key_of(c: &Cfg, edit: impl FnOnce(&mut Spec)) -> StructKey {
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, c);
    let mut s = Spec::new(params, loss, c);
    edit(&mut s);
    StructKey::from_tape(&tape, &s.rec()).unwrap()
}

#[test]
fn builds_plan_for_c3_like_tape() {
    for public_first in [false, true] {
        let c = Cfg {
            public_first,
            ..Cfg::default()
        };
        let tape = tape_of(c.mode);
        let (params, loss) = build(&tape, &c);
        let s = Spec::new(params, loss, &c);
        let plan = try_build_plan(&tape, &s.rec()).expect("plan");
        let k = c.ks.len();
        assert_eq!(plan.forward.len(), 2 + k + 3);
        assert_eq!(plan.update.len(), 1);
        assert_eq!(plan.params.len(), 1 + 2 * k + 2);
        assert!(plan.params.windows(2).all(|w| w[0].offset < w[1].offset));
        // 合流は eager の逆走査（id 降順）と同じ順 `(d2 + d1) + d0`。
        let sources = plan
            .backward
            .iter()
            .find_map(|p| match p {
                Part::MergeAdd { sources, .. } => Some(sources.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(sources.len(), k);
        let dx_order: Vec<usize> = plan
            .backward
            .iter()
            .filter_map(|p| match p {
                Part::ConvPoolBackward { branch, .. } => Some(*branch),
                _ => None,
            })
            .collect();
        assert_eq!(dx_order, vec![2, 1, 0]);
        assert!(matches!(
            plan.forward.last(),
            Some(Part::HostBiasAddCe { .. })
        ));
    }
}

#[test]
fn rejects_unsupported_shapes() {
    let c = Cfg::default();
    assert!(matches!(
        reason(
            &Cfg {
                extra: Extra::Relu,
                ..c.clone()
            },
            |_| {}
        ),
        R::UnsupportedOp("relu")
    ));
    assert_eq!(
        reason(
            &Cfg {
                extra: Extra::Hook,
                ..c.clone()
            },
            |_| {}
        ),
        R::Hook
    );
    assert_eq!(
        reason(
            &Cfg {
                extra: Extra::Checkpoint,
                ..c.clone()
            },
            |_| {}
        ),
        R::Checkpoint
    );
    assert_eq!(
        reason(
            &Cfg {
                extra: Extra::Custom,
                ..c.clone()
            },
            |_| {}
        ),
        R::Custom
    );
    // 葉でない mask（導出ノード）は黙って落とさず拒否する。
    assert_eq!(
        reason(
            &Cfg {
                extra: Extra::DerivedMask,
                ..c.clone()
            },
            |_| {}
        ),
        R::PatternMismatch
    );
    assert_eq!(
        reason(
            &Cfg {
                mode: FusedFwdMode::DenseFlag,
                ..c.clone()
            },
            |_| {}
        ),
        R::DenseBwd
    );
    for mode in [FusedFwdMode::QueryFalse, FusedFwdMode::Unsupported] {
        assert!(matches!(
            reason(&Cfg { mode, ..c.clone() }, |_| {}),
            R::UnsupportedOp(_)
        ));
    }
    // N = 1 は precheck 不成立で eager 合成に戻る。
    assert!(matches!(
        reason(&Cfg { b: 1, ..c.clone() }, |_| {}),
        R::UnsupportedOp(_)
    ));
    assert_eq!(reason(&c, |s| s.create_graph = true), R::CreateGraph);
    assert_eq!(
        reason(&c, |s| {
            s.params.pop();
        }),
        R::ParamMismatch
    );
    assert_eq!(reason(&c, |s| s.params[1] = s.params[0]), R::ParamMismatch);
    assert_eq!(reason(&c, |s| s.p = Some(0.25)), R::DropoutMismatch);
    assert_eq!(reason(&c, |s| s.p = None), R::DropoutMismatch);
    assert_eq!(
        reason(&c, |s| s.lowering = Lowering::B),
        R::LoweringNotImplemented
    );
    assert_eq!(R::Hook.as_str(), "hook");
}

#[test]
fn key_ignores_values_and_lr_but_not_structure() {
    let c = Cfg::default();
    let base = key_of(&c, |_| {});
    // 値（ids・重み・mask・targets）と dropout の乱数だけが違う。
    assert_eq!(
        base,
        key_of(
            &Cfg {
                seed: 7,
                ..c.clone()
            },
            |_| {}
        )
    );
    // lr・weight_decay は入れない。
    let opt = OptimizerKey::from_adamw(&adamw(true, 5e-2, 0.3));
    assert_eq!(base, key_of(&c, |s| s.opt = opt));

    let diff = |k: StructKey| assert_ne!(base, k);
    diff(key_of(&Cfg { t: 14, ..c.clone() }, |_| {}));
    diff(key_of(&Cfg { b: 5, ..c.clone() }, |_| {}));
    diff(key_of(
        &Cfg {
            ks: vec![3, 3, 3],
            ..c.clone()
        },
        |_| {},
    ));
    diff(key_of(
        &Cfg {
            padding_idx: Some(1),
            ..c.clone()
        },
        |_| {},
    ));
    let nb = OptimizerKey::from_adamw(&adamw(false, 1e-3, 0.01));
    diff(key_of(&c, |s| s.opt = nb));
    diff(key_of(
        &Cfg {
            p: 0.25,
            ..c.clone()
        },
        |s| s.p = Some(0.25),
    ));
    diff(key_of(&c, |s| s.lowering = Lowering::B));
    diff(key_of(&c, |s| s.generation = 1));
}

#[test]
fn building_a_plan_does_not_touch_the_tape() {
    let c = Cfg::default();
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, &c);
    let snap = |tape: &Tape| {
        let nodes = tape.nodes.borrow();
        let state: Vec<(Option<Vec<u32>>, bool, bool)> = nodes
            .iter()
            .map(|n| {
                (
                    n.value
                        .get()
                        .map(|v| v.host_slice().iter().map(|x| x.to_bits()).collect()),
                    n.recompute,
                    n.recompute_failed.get(),
                )
            })
            .collect();
        (nodes.len(), tape.epoch(), state)
    };
    let s = Spec::new(params, loss, &c);
    let grads_of = |tape: &Tape| -> Vec<Vec<u32>> {
        let loss_var = Var::from_raw(tape, loss);
        let g = tape.backward(&loss_var).unwrap();
        s.params
            .iter()
            .map(|&id| {
                let v = Var::from_raw(tape, id);
                let t = g.get(&v).unwrap().unwrap();
                t.host_slice().iter().map(|x| x.to_bits()).collect()
            })
            .collect()
    };
    let grads_before = grads_of(&tape);
    let before = snap(&tape);
    assert!(build_plan(&tape, &s.rec()).is_ok());
    assert_eq!(before, snap(&tape));
    assert_eq!(grads_before, grads_of(&tape));
}

#[test]
fn plan_buffers_follow_plan_slots() {
    use super::state::{ParamLayout, PlanBuffers, ResidentState};
    use super::state_tests::StateTestOps;
    use crate::replay::lower::SlotKind;

    let c = Cfg::default();
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, &c);
    let s = Spec::new(params, loss, &c);
    let plan = try_build_plan(&tape, &s.rec()).expect("plan");
    let ops = StateTestOps::new();
    let layout = ParamLayout::from_plan(&plan).unwrap();
    assert_eq!(layout.total(), plan.buffers[plan.params_slot.0].len);
    let mut st = ResidentState::new(&ops, layout, s.opt).unwrap();
    assert_eq!(st.generation(), 0);
    let mut bufs = PlanBuffers::alloc(&ops, &plan, &st).unwrap();
    for (i, b) in plan.buffers.iter().enumerate() {
        let slot = super::lower::SlotId(i);
        let got = bufs.get(&st, slot).unwrap();
        assert_eq!(got.numel(), b.len);
        match b.kind {
            SlotKind::Params => assert!(std::ptr::eq(got, st.params())),
            SlotKind::Grads => assert!(std::ptr::eq(got, st.grads())),
            _ => {}
        }
        assert!(bufs.get_mut(&mut st, slot).is_ok());
    }
    assert!(
        bufs.get(&st, super::lower::SlotId(plan.buffers.len()))
            .is_err()
    );

    // 別の形の layout の状態には確保しない。
    let other = ResidentState::new(&ops, ParamLayout::for_shapes(&[vec![3]]), s.opt).unwrap();
    assert!(PlanBuffers::alloc(&ops, &plan, &other).is_err());

    // 同じ layout でも別の状態では取り出せない。
    let mut st2 = ResidentState::new(&ops, ParamLayout::from_plan(&plan).unwrap(), s.opt).unwrap();
    assert!(bufs.get(&st2, plan.params_slot).is_err());
    assert!(bufs.get_mut(&mut st2, plan.params_slot).is_err());

    // optimizer 構成が違う状態には確保しない。
    let mut other_opt = s.opt;
    other_opt.eps_bits ^= 1;
    let st3 = ResidentState::new(&ops, ParamLayout::from_plan(&plan).unwrap(), other_opt).unwrap();
    assert!(PlanBuffers::alloc(&ops, &plan, &st3).is_err());
}
