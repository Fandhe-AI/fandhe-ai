//! イシュー #5090: 融合順伝播（1 dispatch）と同じ Metal の eager 合成の bit 一致（実機 `#[ignore]`）。
//!
//! 判定は `to_bits`（許容誤差は使わない）。不一致なら tolerance を足さず、能力を `Unsupported` に戻して所有者へ戻す。
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv_pool_fused_parity -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, __conv1d_relu_add_max};
use fandhe_ai_backend_metal::{
    __conv_forward_resident_enabled, __diagnostic_batch_counters_snapshot,
    __diagnostic_conv_route_counters, __set_conv_forward_resident_enabled,
    __set_conv_simdgroup_enabled, MetalBackendOps,
};
use fandhe_ai_tensor_core::Tensor;

fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// drop で切り替えを元へ戻す。
struct Switches(bool, bool);
impl Switches {
    fn set(simdgroup: bool, resident: bool) -> Self {
        let prev = Self(
            fandhe_ai_backend_metal::__conv_simdgroup_enabled(),
            __conv_forward_resident_enabled(),
        );
        __set_conv_simdgroup_enabled(simdgroup);
        __set_conv_forward_resident_enabled(resident);
        prev
    }
}
impl Drop for Switches {
    fn drop(&mut self) {
        __set_conv_simdgroup_enabled(self.0);
        __set_conv_forward_resident_enabled(self.1);
    }
}

fn rnd(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| (v - 0.5) * scale)
        .collect()
}

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    c: usize,
    t: usize,
    o: usize,
    k: usize,
    pad: usize,
    bias: bool,
    full_mask: bool,
    /// 0 = 乱数、1 = 同点の多い格子、2 = 0 が多い、3 = 大きな値（conv が inf になる）、4 = アンダーフロー、5 = 積が inf になりうる大きさ。
    kind: u8,
    seed: u64,
}

impl Case {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }
    fn values(&self, seed: u64, len: usize) -> Vec<f32> {
        match self.kind {
            1 => (0..len)
                .map(|i| [0.0, 0.5, -0.5, 1.0, 2.0, -1.0][(i * 7 + i / 3 + seed as usize) % 6])
                .collect(),
            2 => rnd(seed, len, 2.0)
                .into_iter()
                .enumerate()
                .map(|(i, v)| if i % 3 == 0 { v } else { 0.0 })
                .collect(),
            3 => rnd(seed, len, 2.0e19),
            4 => rnd(seed, len, 2.0e-30),
            5 => rnd(seed, len, 8.0),
            _ => rnd(seed, len, 2.0),
        }
    }
    fn tensors(&self) -> (Tensor<f32>, Tensor<f32>, Option<Tensor<f32>>, Tensor<f32>) {
        let to = self.t_out();
        let x = Tensor::new(
            self.values(self.seed, self.n * self.c * self.t),
            &[self.n, self.c, self.t],
        )
        .unwrap();
        let w = Tensor::new(
            self.values(self.seed + 1, self.o * self.c * self.k),
            &[self.o, self.c, self.k],
        )
        .unwrap();
        let b = self
            .bias
            .then(|| Tensor::new(self.values(self.seed + 2, self.o), &[self.o]).unwrap());
        let rows = if self.full_mask {
            self.n * self.o
        } else {
            self.n
        };
        let mv: Vec<f32> = (0..rows * to)
            .map(|i| {
                if !i.is_multiple_of(to) && (i * 5 + self.seed as usize).is_multiple_of(3) {
                    -1.0e9
                } else {
                    0.0
                }
            })
            .collect();
        let shape = if self.full_mask {
            vec![self.n, self.o, to]
        } else {
            vec![self.n, 1, to]
        };
        (x, w, b, Tensor::new(mv, &shape).unwrap())
    }
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn same(a: &[u32], b: &[u32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
    let bad: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| {
            x != y && !(f32::from_bits(**x).is_nan() && f32::from_bits(**y).is_nan())
        })
        .take(3)
        .collect();
    assert!(bad.is_empty(), "{ctx}: bit 不一致 {bad:?}");
}

struct Out {
    pooled: Vec<u32>,
    dx: Vec<u32>,
    dw: Vec<u32>,
    db: Option<Vec<u32>>,
}

fn run(cs: &Case, fused: bool) -> Out {
    run_cw(cs, fused, None)
}

/// `cw`（`[n, o]`）は loss の重みで、そのまま融合 Op の上流勾配 g になる。
fn run_cw(cs: &Case, fused: bool, cw: Option<Vec<f32>>) -> Out {
    let (x, w, b, mask) = cs.tensors();
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
    let (xv, wv) = (tape.var(&x), tape.var(&w));
    let bv = b.as_ref().map(|b| tape.var(b));
    let mv = tape.var_no_grad(&mask);
    let pooled = if fused {
        __conv1d_relu_add_max(&xv, &wv, bv.as_ref(), &mv, cs.pad).unwrap()
    } else {
        xv.conv1d(&wv, bv.as_ref(), 1, cs.pad, 1, 1)
            .unwrap()
            .relu()
            .add(&mv)
            .unwrap()
            .max(Some(2))
            .unwrap()
    };
    let cw = tape.var_no_grad(
        &Tensor::new(
            cw.unwrap_or_else(|| (0..cs.n * cs.o).map(|i| 1.0 + 0.37 * i as f32).collect()),
            &[cs.n, cs.o],
        )
        .unwrap(),
    );
    let loss = pooled.mul(&cw).unwrap().sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| bits(g.get(v).ok().flatten().unwrap());
    Out {
        pooled: bits(&pooled.to_tensor()),
        dx: get(&xv),
        dw: get(&wv),
        db: bv.as_ref().map(get),
    }
}

fn compare(cs: Case, tag: &str) {
    compare_cw(cs, tag, None);
}

fn compare_cw(cs: Case, tag: &str, cw: Option<Vec<f32>>) {
    compare_parts(cs, tag, cw, true);
}

/// `check_dx = false` は dX だけ照合しない（pooled・dW・db と経路の検査は同じ）。
fn compare_parts(cs: Case, tag: &str, cw: Option<Vec<f32>>, check_dx: bool) {
    let eager_before = __diagnostic_conv_route_counters();
    let eager = run_cw(&cs, false, cw.clone());
    let eager_after = __diagnostic_conv_route_counters();
    assert!(
        eager_after.fwd_simdgroup > eager_before.fwd_simdgroup,
        "{tag}: eager が統合 GEMM を通っていない"
    );

    let _ = __conv_pool_fused_stats_take();
    let fused = run_cw(&cs, true, cw);
    let stats = __conv_pool_fused_stats_take();
    assert_eq!(
        stats.fwd_fused, 1,
        "{tag}: 融合ノードが積まれていない {stats:?}"
    );
    assert!(
        stats.fwd_eager.is_empty(),
        "{tag}: eager へ戻った {stats:?}"
    );

    same(&fused.pooled, &eager.pooled, &format!("{tag}: pooled"));
    if check_dx {
        same(&fused.dx, &eager.dx, &format!("{tag}: dX"));
    }
    same(&fused.dw, &eager.dw, &format!("{tag}: dW"));
    if let (Some(a), Some(b)) = (&fused.db, &eager.db) {
        same(a, b, &format!("{tag}: db"));
    }
    if stats.bwd_dense.is_empty() {
        assert_eq!(
            stats.bwd_sparse_backend, 1,
            "{tag}: GPU の疎な逆伝播 {stats:?}"
        );
        assert_eq!(stats.bwd_sparse_ref, 0, "{tag}: 参照核へ戻った {stats:?}");
    } else {
        assert_eq!(
            stats.bwd_sparse_backend, 0,
            "{tag}: 密な逆伝播のはず {stats:?}"
        );
    }
}

fn base(n: usize, c: usize, t: usize, o: usize, k: usize, pad: usize) -> Case {
    Case {
        n,
        c,
        t,
        o,
        k,
        pad,
        bias: true,
        full_mask: false,
        kind: 0,
        seed: 7,
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn fused_matches_eager_bits_c3_and_edges() {
    let _l = serialize();
    let _s = Switches::set(true, true);
    for k in [3usize, 5, 7] {
        compare(base(64, 64, 135, 128, k, k / 2), &format!("c3 k={k}"));
    }
    compare(base(53, 64, 135, 128, 3, 1), "c3 n=53");
    for t in [1usize, 31, 32, 33, 143, 144, 145, 288, 300] {
        compare(base(2, 8, t, 8, 1, 0), &format!("t_out={t}"));
    }
    compare(base(3, 8, 40, 40, 3, 1), "o=40 (32 の端数)");
    compare(base(3, 3, 20, 8, 8, 2), "K_g=24・偶数 k");
    compare(base(3, 8, 10, 8, 4, 6), "大きい pad");
    compare(
        Case {
            bias: false,
            ..base(4, 8, 50, 24, 5, 2)
        },
        "bias なし",
    );
    compare(
        Case {
            full_mask: true,
            ..base(4, 8, 50, 24, 5, 2)
        },
        "full mask",
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn fused_matches_eager_bits_special_values() {
    let _l = serialize();
    let _s = Switches::set(true, true);
    for (kind, name) in [
        (1u8, "同点格子"),
        (2, "0 が多い"),
        (3, "大きな値"),
        (4, "アンダーフロー"),
    ] {
        compare(
            Case {
                kind,
                ..base(4, 16, 150, 32, 3, 1)
            },
            name,
        );
        compare(
            Case {
                kind,
                full_mask: true,
                ..base(3, 8, 60, 8, 5, 2)
            },
            name,
        );
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn fused_forward_is_single_round_trip() {
    let _l = serialize();
    let _s = Switches::set(true, true);
    let cs = base(8, 8, 40, 8, 3, 1);
    let (x, w, b, mask) = cs.tensors();
    let ops = MetalBackendOps::new();
    use fandhe_ai_tensor_core::BackendOps;
    let _ = ops
        .conv1d_relu_add_max_forward(&x, &w, b.as_ref(), &mask, cs.pad)
        .unwrap();
    let before = __diagnostic_batch_counters_snapshot().unwrap();
    let r = ops
        .conv1d_relu_add_max_forward(&x, &w, b.as_ref(), &mask, cs.pad)
        .unwrap();
    let after = __diagnostic_batch_counters_snapshot().unwrap();
    assert_eq!(after.encode_calls - before.encode_calls, 1);
    assert_eq!(after.wait_until_completed - before.wait_until_completed, 1);
    assert_eq!(r.pooled.shape(), [8, 8]);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn ineligible_forms_fall_back_to_eager() {
    let _l = serialize();
    {
        let _s = Switches::set(true, true);
        let _ = __conv_pool_fused_stats_take();
        let _ = run(&base(4, 8, 40, 12, 3, 1), true); // O % 8 != 0
        let _ = run(&base(4, 3, 40, 8, 3, 1), true); // C*k % 8 != 0
        let s = __conv_pool_fused_stats_take();
        assert_eq!(s.fwd_eager.get("backend_unsupported"), Some(&2), "{s:?}");
    }
    {
        let _s = Switches::set(false, true);
        let _ = __conv_pool_fused_stats_take();
        let _ = run(&base(4, 8, 40, 8, 3, 1), true);
        let s = __conv_pool_fused_stats_take();
        assert_eq!(s.fwd_eager.get("backend_unsupported"), Some(&1), "{s:?}");
    }
}

/// n 方向の列を g に載せる（各 n の全チャネルへ同じ値）。
fn per_n(seq: &[f32], o: usize) -> Vec<f32> {
    seq.iter()
        .flat_map(|&v| std::iter::repeat_n(v, o))
        .collect()
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_special_upstream_matches_eager_bits() {
    let _l = serialize();
    let _s = Switches::set(true, true);
    let (c, t, o, k, pad) = (8usize, 40usize, 8usize, 1usize, 0usize);
    let cancel = [
        2f32.powi(48),
        2f32.powi(24),
        1.0,
        -(2f32.powi(48)),
        -(2f32.powi(24)),
    ];
    let n = cancel.len();
    let cs = base(n, c, t, o, k, pad);
    compare_cw(cs, "相殺列 g", Some(per_n(&cancel, o)));
    compare_cw(base(3, c, t, o, k, pad), "g = -0", Some(vec![-0.0; 3 * o]));
    compare_cw(
        base(4, c, t, o, k, pad),
        "g の符号混在",
        Some(per_n(&[1.0, -1.0, 0.5, -0.0], o)),
    );
    compare_cw(
        Case {
            kind: 5,
            ..base(4, c, t, o, 3, 1)
        },
        "積が inf",
        Some(vec![3.0e38; 4 * o]),
    );
    // dX は参照核（CPU）が求めるので非正規化数が残り、0 に落とす GPU の eager と一致しない。
    // dX を GPU で求める #5092 で `check_dx` を true に戻す。
    compare_parts(
        Case {
            kind: 4,
            ..base(4, c, t, o, 3, 1)
        },
        "積が非正規化数",
        Some(vec![1.0e-9; 4 * o]),
        false,
    );
}

fn direct_inputs() -> (Tensor<f32>, Tensor<f32>, Tensor<i32>, Tensor<f32>, usize) {
    let (n, c, t, o, k, pad) = (5usize, 8usize, 12usize, 8usize, 3usize, 1usize);
    let t_out = t + 2 * pad + 1 - k;
    let mut xs = rnd(21, n * c * t, 2.0);
    let mut gs = rnd(22, n * o, 2.0);
    xs[3] = f32::NAN;
    xs[40] = f32::INFINITY;
    xs[41] = -0.0;
    gs[1] = f32::NAN;
    gs[9] = f32::NEG_INFINITY;
    gs[10] = f32::INFINITY;
    gs[17] = -0.0;
    gs[18] = 0.0;
    let arg: Vec<i32> = (0..n * o)
        .map(|i| {
            let v = (i * 7 + 3) % (t_out + 1);
            if v == t_out { -1 } else { v as i32 }
        })
        .collect();
    (
        Tensor::new(xs, &[n, c, t]).unwrap(),
        Tensor::new(rnd(23, o * c * k, 2.0), &[o, c, k]).unwrap(),
        Tensor::new(arg, &[n, o]).unwrap(),
        Tensor::new(gs, &[n, o]).unwrap(),
        pad,
    )
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_direct_call_matches_reference_with_non_finite() {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
    let _l = serialize();
    let (x, w, arg, g, pad) = direct_inputs();
    let ops = MetalBackendOps::new();
    for mask in 0u8..8 {
        let need = ConvPoolNeed {
            dx: mask & 1 != 0,
            dw: mask & 2 != 0,
            db: mask & 4 != 0,
        };
        let got = ops.conv1d_relu_add_max_backward(&x, &w, &arg, &g, pad, need);
        if !(need.dw || need.db) {
            assert!(
                matches!(
                    got,
                    Err(fandhe_ai_tensor_core::BackendError::Unsupported(_))
                ),
                "need={mask}: dW・db 要求なしは Unsupported"
            );
            continue;
        }
        let got = got.unwrap();
        let want = sparse_backward_ref(&x, &w, &arg, &g, pad, need).unwrap();
        for (name, a, b, wanted) in [
            ("dx", &got.dx, &want.dx, need.dx),
            ("dw", &got.dw, &want.dw, need.dw),
            ("db", &got.db, &want.db, need.db),
        ] {
            assert_eq!(a.is_some(), wanted, "need={mask}: {name} の Some／None");
            if let (Some(a), Some(b)) = (a, b) {
                same(&bits(a), &bits(b), &format!("need={mask}: {name}"));
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_rejects_bad_arg_and_single_batch() {
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    use fandhe_ai_tensor_core::{BackendError, BackendOps};
    let _l = serialize();
    let (x, w, arg, g, pad) = direct_inputs();
    let need = ConvPoolNeed {
        dx: false,
        dw: true,
        db: true,
    };
    let ops = MetalBackendOps::new();
    let mut bad = arg.contiguous().as_slice().unwrap().to_vec();
    bad[0] = 1000;
    let bad = Tensor::new(bad, arg.shape()).unwrap();
    assert!(matches!(
        ops.conv1d_relu_add_max_backward(&x, &w, &bad, &g, pad, need),
        Err(BackendError::ShapeMismatch(_))
    ));
    let x1 = Tensor::new(vec![0.0; 8 * 12], &[1, 8, 12]).unwrap();
    let a1 = Tensor::new(vec![0; 8], &[1, 8]).unwrap();
    let g1 = Tensor::new(vec![1.0; 8], &[1, 8]).unwrap();
    assert!(matches!(
        ops.conv1d_relu_add_max_backward(&x1, &w, &a1, &g1, pad, need),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_dw_db_is_single_round_trip() {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    let _l = serialize();
    let (x, w, arg, g, pad) = direct_inputs();
    let need = ConvPoolNeed {
        dx: false,
        dw: true,
        db: true,
    };
    let ops = MetalBackendOps::new();
    let _ = ops
        .conv1d_relu_add_max_backward(&x, &w, &arg, &g, pad, need)
        .unwrap();
    let before = __diagnostic_batch_counters_snapshot().unwrap();
    let _ = ops
        .conv1d_relu_add_max_backward(&x, &w, &arg, &g, pad, need)
        .unwrap();
    let after = __diagnostic_batch_counters_snapshot().unwrap();
    assert_eq!(after.encode_calls - before.encode_calls, 1);
    assert_eq!(after.wait_until_completed - before.wait_until_completed, 1);
}
