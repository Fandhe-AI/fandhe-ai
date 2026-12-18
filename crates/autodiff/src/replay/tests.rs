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
    // B は 4 枝以上を受けない（A は同じ Tape から計画を作れる）。
    let four = Cfg {
        ks: vec![3, 5, 3, 3],
        ..c.clone()
    };
    assert_eq!(
        reason(&four, |s| s.lowering = Lowering::B),
        R::LoweringUnsupported
    );
    // B は N < 2 を受けない（A と同じく precheck 不成立で eager 合成へ戻る）。
    assert!(matches!(
        reason(&Cfg { b: 1, ..c.clone() }, |s| s.lowering = Lowering::B),
        R::UnsupportedOp(_)
    ));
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

fn plan_of(c: &Cfg, lowering: Lowering) -> super::lower::ReplayPlan {
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, c);
    let mut s = Spec::new(params, loss, c);
    s.lowering = lowering;
    try_build_plan(&tape, &s.rec()).expect("plan")
}

#[test]
fn lowering_a_and_b_have_distinct_keys() {
    use std::collections::HashSet;
    let c = Cfg::default();
    let (a, b) = (plan_of(&c, Lowering::A), plan_of(&c, Lowering::B));
    assert_eq!(a.key.lowering, Lowering::A);
    assert_eq!(b.key.lowering, Lowering::B);
    assert_ne!(a.key, b.key);
    // 値だけが違う Tape の B どうしは同じキー。
    let b2 = plan_of(
        &Cfg {
            seed: 7,
            ..c.clone()
        },
        Lowering::B,
    );
    assert_eq!(b.key, b2.key);
    let a2 = plan_of(
        &Cfg {
            seed: 7,
            ..c.clone()
        },
        Lowering::A,
    );
    assert_eq!(a.key, a2.key);
    let set_a: HashSet<_> = [a.key.clone()].into();
    let set_b: HashSet<_> = [b.key.clone()].into();
    assert!(!set_a.contains(&b.key));
    assert!(!set_b.contains(&a.key));
    // B でも構造の違いはキーに出る。
    for other in [
        Cfg { t: 14, ..c.clone() },
        Cfg { b: 5, ..c.clone() },
        Cfg {
            ks: vec![3, 3, 3],
            ..c.clone()
        },
        Cfg {
            padding_idx: Some(1),
            ..c.clone()
        },
    ] {
        assert_ne!(b.key, plan_of(&other, Lowering::B).key);
    }
}

#[test]
fn lowering_b_plan_has_fused_parts_and_no_transposed_intermediate() {
    use fandhe_ai_tensor_core::replay_parts::multi_forward_layout;
    let c = Cfg::default();
    let plan = plan_of(&c, Lowering::B);
    let k = c.ks.len();
    assert_eq!(plan.forward.len(), 4);
    assert_eq!(plan.backward.len(), 5);
    assert_eq!(plan.update.len(), 1);
    let (bits, info, merge) = match (&plan.forward[0], &plan.backward[3]) {
        (
            Part::EmbedConvPoolMultiForward {
                branches,
                info,
                bits,
                pooled3,
                ..
            },
            Part::ConvPoolMultiBackward { merge_order, .. },
        ) => {
            assert_eq!(branches.len(), k);
            assert_eq!(plan.buffers[pooled3.0].len, c.b * c.o * k);
            (*bits, *info, merge_order.clone())
        }
        _ => panic!("unexpected parts"),
    };
    assert_eq!(merge, vec![2, 1, 0]);
    let shapes: Vec<(usize, usize)> =
        c.ks.iter()
            .map(|&kk| (c.o, c.t + 2 * (kk / 2) + 1 - kk))
            .collect();
    let l = multi_forward_layout(c.b, &shapes).unwrap();
    assert_eq!(plan.buffers[info.0].len, l.info_len);
    assert_eq!(plan.buffers[bits.0].len, l.bits_len);
    let banned = plan.forward.iter().chain(&plan.backward).any(|p| {
        matches!(
            p,
            Part::TransposeCopy { .. }
                | Part::MergeAdd { .. }
                | Part::TransposeBackward { .. }
                | Part::EmbeddingForward { .. }
                | Part::ConvPoolForward { .. }
                | Part::ConvPoolBackward { .. }
        )
    });
    assert!(!banned);
    // `[B,C,T]` の転置中間値のノード（Transpose）は値も勾配も持たない。
    let tape = tape_of(c.mode);
    build(&tape, &c);
    let nodes = tape.nodes.borrow();
    let t_ix = nodes
        .iter()
        .position(|n| matches!(n.op, crate::tape::Op::Transpose { .. }))
        .unwrap();
    assert!(plan.node_value[t_ix].is_none());
    assert!(plan.node_grad[t_ix].is_none());
}

#[test]
fn default_lowering_is_auto_and_explicit_is_fixed() {
    use super::diag::__ReplayLowering;
    use super::set::{LoweringChoice, ReplaySet};
    assert_eq!(
        ReplaySet::with_default_plans().lowering_for_test(),
        LoweringChoice::Auto
    );
    assert_eq!(
        ReplaySet::new(2).unwrap().lowering_for_test(),
        LoweringChoice::Auto
    );
    for l in [Lowering::A, Lowering::B] {
        assert_eq!(
            ReplaySet::with_lowering(2, l).unwrap().lowering_for_test(),
            LoweringChoice::Fixed(l)
        );
    }
    assert!(super::diag::__ReplayTrainer::with_lowering(0, __ReplayLowering::A).is_err());
    assert!(super::diag::__ReplayTrainer::with_lowering(1, __ReplayLowering::B).is_ok());
}

#[test]
fn auto_picks_a_except_on_metal() {
    use super::set::LoweringChoice::{Auto, Fixed};
    use fandhe_ai_tensor_core::Device;
    assert_eq!(Auto.first(Device::Cpu), Lowering::A);
    assert_eq!(Auto.first(Device::Cuda(0)), Lowering::A);
    #[cfg(target_os = "macos")]
    assert_eq!(Auto.first(Device::Metal), Lowering::B);
    for d in [Device::Cpu, Device::Cuda(0)] {
        assert_eq!(Fixed(Lowering::A).first(d), Lowering::A);
        assert_eq!(Fixed(Lowering::B).first(d), Lowering::B);
    }
}

#[test]
fn nonfinite_auto_is_gpu_only_on_metal_and_explicit_is_fixed() {
    use super::nonfinite_switch::NonFiniteChoice::{Auto, Fixed};
    use super::run::NonFiniteMode::{Gpu, Host};
    use fandhe_ai_tensor_core::Device;
    assert_eq!(Auto.resolve(Device::Cpu), Host);
    assert_eq!(Auto.resolve(Device::Cuda(0)), Host);
    #[cfg(target_os = "macos")]
    assert_eq!(Auto.resolve(Device::Metal), Gpu);
    for d in [Device::Cpu, Device::Cuda(0)] {
        assert_eq!(Fixed(Host).resolve(d), Host);
        assert_eq!(Fixed(Gpu).resolve(d), Gpu);
    }
    #[cfg(target_os = "macos")]
    {
        assert_eq!(Fixed(Host).resolve(Device::Metal), Host);
        assert_eq!(Fixed(Gpu).resolve(Device::Metal), Gpu);
    }
}

#[test]
fn auto_falls_back_to_a_when_b_cannot_lower_the_shape() {
    use super::set::{LoweringChoice, build_plan_with_fallback};
    let fallback = |c: &Cfg, choice, first| {
        let tape = tape_of(c.mode);
        let (params, loss) = build(&tape, c);
        let mut s = Spec::new(params, loss, c);
        s.lowering = first;
        let mut rec = s.rec();
        build_plan_with_fallback(&tape, &mut rec, choice).map(|p| p.key.lowering)
    };
    let four = Cfg {
        ks: vec![3, 5, 3, 3],
        ..Cfg::default()
    };
    let (auto, fixed_b) = (LoweringChoice::Auto, LoweringChoice::Fixed(Lowering::B));
    // 自動の B は A で作り直し、キーは実際に使った A になる。
    assert_eq!(fallback(&four, auto, Lowering::B), Ok(Lowering::A));
    // 明示した B は従来どおり拒否する。A の明示はそのまま A。
    assert_eq!(
        fallback(&four, fixed_b, Lowering::B),
        Err(R::LoweringUnsupported)
    );
    assert_eq!(
        fallback(&four, LoweringChoice::Fixed(Lowering::A), Lowering::A),
        Ok(Lowering::A)
    );
    // B が扱える形は自動でも B のまま。
    let c = Cfg::default();
    assert_eq!(fallback(&c, auto, Lowering::B), Ok(Lowering::B));
    // N < 2 は A でも作れない（前提検査で落ちる）。自動でも同じ理由を返す。
    let one = Cfg { b: 1, ..c };
    for (choice, first) in [
        (auto, Lowering::B),
        (LoweringChoice::Fixed(Lowering::A), Lowering::A),
    ] {
        assert!(matches!(
            fallback(&one, choice, first),
            Err(R::UnsupportedOp(_))
        ));
    }
}
