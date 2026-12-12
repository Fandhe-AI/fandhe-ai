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
    /// 0 = 乱数、1 = 同点の多い格子、2 = 0 が多い、3 = 大きな値（conv が inf になる）、4 = アンダーフロー。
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
            (0..cs.n * cs.o).map(|i| 1.0 + 0.37 * i as f32).collect(),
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
    let eager_before = __diagnostic_conv_route_counters();
    let eager = run(&cs, false);
    let eager_after = __diagnostic_conv_route_counters();
    assert!(
        eager_after.fwd_simdgroup > eager_before.fwd_simdgroup,
        "{tag}: eager が統合 GEMM を通っていない"
    );

    let _ = __conv_pool_fused_stats_take();
    let fused = run(&cs, true);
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
    same(&fused.dx, &eager.dx, &format!("{tag}: dX"));
    same(&fused.dw, &eager.dw, &format!("{tag}: dW"));
    if let (Some(a), Some(b)) = (&fused.db, &eager.db) {
        same(a, b, &format!("{tag}: db"));
    }
    assert_eq!(
        stats.bwd_sparse_backend, 0,
        "{tag}: backend の疎な逆伝播は未実装のはず"
    );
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
