//! イシュー #5090・#5092: 融合 Op（順伝播 1 dispatch・疎な逆伝播 dX・dW・db）と同じ Metal の eager 合成の bit 一致（実機 `#[ignore]`）。
//!
//! 判定は `to_bits`（許容誤差は使わない）。不一致なら tolerance を足さず、能力を `Unsupported` に戻して所有者へ戻す。
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv_pool_fused_parity -- --include-ignored --nocapture --test-threads=1`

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
    let cw = cw.unwrap_or_else(|| (0..cs.n * cs.o).map(|i| 1.0 + 0.37 * i as f32).collect());
    run_tensors(&(x, w, b, mask), cs.pad, cw, fused)
}

type Inputs = (Tensor<f32>, Tensor<f32>, Option<Tensor<f32>>, Tensor<f32>);

fn run_tensors((x, w, b, mask): &Inputs, pad: usize, cw: Vec<f32>, fused: bool) -> Out {
    let (n, o) = (x.shape()[0], w.shape()[0]);
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
    let (xv, wv) = (tape.var(x), tape.var(w));
    let bv = b.as_ref().map(|b| tape.var(b));
    let mv = tape.var_no_grad(mask);
    let pooled = if fused {
        __conv1d_relu_add_max(&xv, &wv, bv.as_ref(), &mv, pad).unwrap()
    } else {
        xv.conv1d(&wv, bv.as_ref(), 1, pad, 1, 1)
            .unwrap()
            .relu()
            .add(&mv)
            .unwrap()
            .max(Some(2))
            .unwrap()
    };
    let cw = tape.var_no_grad(&Tensor::new(cw, &[n, o]).unwrap());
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
    compare_with(tag, false, &|fused| run_cw(&cs, fused, cw.clone()));
}

/// eager（`run(false)`）と融合（`run(true)`）の pooled・dX・dW・db が `to_bits` 一致し、融合の疎な逆伝播が
/// GPU で動いたことを確かめる。`expect_dx_route` は eager の dX が統合 GEMM 経路を通ったことの確認
/// （比較の相手が本番の eager の dX 経路である証拠。c3 の形だけで要求する）。
fn compare_with(tag: &str, expect_dx_route: bool, run: &dyn Fn(bool) -> Out) {
    let eager_before = __diagnostic_conv_route_counters();
    let eager = run(false);
    let eager_after = __diagnostic_conv_route_counters();
    assert!(
        eager_after.fwd_simdgroup > eager_before.fwd_simdgroup,
        "{tag}: eager が統合 GEMM を通っていない"
    );
    if expect_dx_route {
        assert!(
            eager_after.dx_simdgroup > eager_before.dx_simdgroup,
            "{tag}: eager の dX が統合 GEMM を通っていない"
        );
    }

    let _ = __conv_pool_fused_stats_take();
    let fused = run(true);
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
        let cs = base(64, 64, 135, 128, k, k / 2);
        compare_with(&format!("c3 k={k}"), true, &|f| run_cw(&cs, f, None));
    }
    compare(base(53, 64, 135, 128, 3, 1), "c3 n=53");
    for t in [1usize, 31, 32, 33, 143, 144, 145, 288, 300] {
        compare(base(2, 8, t, 8, 1, 0), &format!("t_out={t}"));
    }
    compare(base(3, 8, 40, 40, 3, 1), "o=40 (32 の端数)");
    // 1 threadgroup は 64 チャネル（32 チャネルずつ 2 回に分けて後段へ回す）。2 回目が空・半端・満杯の組。
    for o in [8usize, 32, 64, 72, 96, 136] {
        compare(base(3, 8, 150, o, 3, 1), &format!("o={o} (64 ブロック)"));
    }
    compare(base(3, 3, 20, 8, 8, 2), "K_g=24・偶数 k");
    compare(base(3, 8, 10, 8, 4, 6), "大きい pad");
    // dX は 1 スレッドが 4 チャネルを受け持つ。満杯の組と端数の組が混ざる C。
    compare(base(3, 5, 30, 8, 8, 3), "C=5");
    compare(base(3, 6, 30, 16, 4, 2), "C=6");
    compare(base(2, 1, 30, 8, 8, 3), "C=1");
    // dW・db は N <= 256 で threadgroup 版、超えると 1 スレッド 1 要素のカーネル。
    compare(base(256, 2, 12, 8, 4, 1), "N=256（threadgroup 版）");
    compare(base(257, 2, 12, 8, 4, 1), "N=257（旧カーネル）");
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
        assert_eq!(s.fwd_eager.get("backend_query_false"), Some(&2), "{s:?}");
    }
    {
        let _s = Switches::set(false, true);
        let _ = __conv_pool_fused_stats_take();
        let _ = run(&base(4, 8, 40, 8, 3, 1), true);
        let s = __conv_pool_fused_stats_take();
        assert_eq!(s.fwd_eager.get("backend_query_false"), Some(&1), "{s:?}");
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
    compare_cw(
        Case {
            kind: 4,
            ..base(4, c, t, o, 3, 1)
        },
        "積が非正規化数",
        Some(vec![1.0e-9; 4 * o]),
    );
    // 積が正規化数の下限をまたぐ g。
    for gv in [1.0e-8f32, 1.0e-7] {
        compare_cw(
            Case {
                kind: 4,
                ..base(4, c, t, o, 3, 1)
            },
            &format!("積が下限をまたぐ g={gv:e}"),
            Some(vec![gv; 4 * o]),
        );
    }
    compare_cw(
        base(3, c, t, o, 3, 1),
        "k=3 で g = -0",
        Some(vec![-0.0; 3 * o]),
    );
}

/// 各 o の最大位置を `peaks[o]` に固定した入力。チャネル 0 は x = 0 で、w[o, 0, kw] = `w0[o * k + kw]` が
/// dX だけに効く。チャネル `o + 1` に位置 `peaks[o]` の one-hot を置き、w[o, o + 1, pad] = 1 で conv の出力へ写す。
/// `peaks` が足りない o（`o >= peaks.len()`）は出力が全 0 になる。形は C = 8・O = 8（`peaks.len() <= 7`）。
fn onehot_inputs(n: usize, t: usize, k: usize, pad: usize, peaks: &[usize], w0: &[f32]) -> Inputs {
    let (c, o) = (8usize, 8usize);
    assert!(peaks.len() <= 7 && w0.len() == o * k && pad < k);
    let t_out = t + 2 * pad + 1 - k;
    let mut x = vec![0.0f32; n * c * t];
    for ni in 0..n {
        for (j, &p) in peaks.iter().enumerate() {
            x[(ni * c + j + 1) * t + p] = 1.0;
        }
    }
    let mut w = vec![0.0f32; o * c * k];
    for oi in 0..o {
        for kw in 0..k {
            w[(oi * c) * k + kw] = w0[oi * k + kw];
        }
        if oi < peaks.len() {
            w[(oi * c + oi + 1) * k + pad] = 1.0;
        }
    }
    (
        Tensor::new(x, &[n, c, t]).unwrap(),
        Tensor::new(w, &[o, c, k]).unwrap(),
        None,
        Tensor::new(vec![0.0; n * t_out], &[n, 1, t_out]).unwrap(),
    )
}

const CANCEL: [f32; 5] = [
    281_474_976_710_656.0, // 2^48
    16_777_216.0,          // 2^24
    1.0,
    -281_474_976_710_656.0,
    -16_777_216.0,
];

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_dx_cancellation_matches_eager_bits() {
    let _l = serialize();
    let _s = Switches::set(true, true);
    let (n, o) = (2usize, 8usize);
    // kw 方向: s = 4 に、o = kw の tp = 6 - o から 5 項が別々に当たる。
    let (k, pad, t) = (5usize, 2usize, 16usize);
    let peaks: Vec<usize> = (0..5).map(|oi| 6 - oi).collect();
    let mut w0 = vec![0.5f32; o * k];
    for kw in 0..5 {
        w0[kw * k + kw] = CANCEL[kw];
    }
    let inp = onehot_inputs(n, t, k, pad, &peaks, &w0);
    compare_with("dX kw 方向の相殺", false, &|f| {
        run_tensors(&inp, pad, vec![1.0; n * o], f)
    });
    // o 方向: 同じ tp に 5 つの o が当たり、f32 の `fma` 連鎖が o の順序に敏感になる。
    let (k, pad, t) = (1usize, 0usize, 16usize);
    let mut w0 = vec![0.0f32; o];
    w0[..5].copy_from_slice(&CANCEL);
    let inp = onehot_inputs(n, t, k, pad, &[4; 5], &w0);
    compare_with("dX o 方向の相殺", false, &|f| {
        run_tensors(&inp, pad, vec![1.0; n * o], f)
    });
    // 1 つ 1 つの積は非正規化数で、合計は正規化数になる（連鎖の途中の flush の違いを検出する）。
    let mut w0 = vec![0.0f32; o];
    w0[..5].fill(3.0e-20);
    let inp = onehot_inputs(n, t, k, pad, &[4; 5], &w0);
    compare_with(
        "dX 積が非正規化数・合計は正規化数",
        false,
        &|f| run_tensors(&inp, pad, vec![1.0e-19; n * o], f),
    );
}

type DirectInputs = (Tensor<f32>, Tensor<f32>, Tensor<i32>, Tensor<f32>, usize);

fn direct_inputs() -> DirectInputs {
    direct_inputs_with((5, 8, 12, 8, 3, 1))
}

/// 非有限値と当たりなしを混ぜた直接呼び出しの入力。`n * c * t > 41`・`n * o > 18` を前提にする。
fn direct_inputs_with(
    (n, c, t, o, k, pad): (usize, usize, usize, usize, usize, usize),
) -> DirectInputs {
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
        if mask == 0 {
            assert!(
                matches!(
                    got,
                    Err(fandhe_ai_tensor_core::BackendError::Unsupported(_))
                ),
                "need=0: 要求なしは Unsupported"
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

/// dW・db の threadgroup 版と今のカーネルの使い分けの境界（N=256・257）と、1 スレッドが複数要素を
/// 受け持つ `c * k + 1 > 1024` の形で、全ての need の組み合わせを参照核と bit 比較する。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_direct_call_matches_reference_across_dwdb_layouts() {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
    let _l = serialize();
    let ops = MetalBackendOps::new();
    for shape in [
        (256, 2, 12, 8, 4, 1),
        (257, 2, 12, 8, 4, 1),
        (3, 130, 20, 8, 8, 3),
    ] {
        let (x, w, arg, g, pad) = direct_inputs_with(shape);
        for mask in 1u8..8 {
            let need = ConvPoolNeed {
                dx: mask & 1 != 0,
                dw: mask & 2 != 0,
                db: mask & 4 != 0,
            };
            let got = ops
                .conv1d_relu_add_max_backward(&x, &w, &arg, &g, pad, need)
                .unwrap();
            let want = sparse_backward_ref(&x, &w, &arg, &g, pad, need).unwrap();
            for (name, a, b) in [
                ("dx", &got.dx, &want.dx),
                ("dw", &got.dw, &want.dw),
                ("db", &got.db, &want.db),
            ] {
                assert_eq!(a.is_some(), b.is_some(), "{shape:?} need={mask}: {name}");
                if let (Some(a), Some(b)) = (a, b) {
                    same(
                        &bits(a),
                        &bits(b),
                        &format!("{shape:?} need={mask}: {name}"),
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_direct_call_with_no_hits_gives_positive_zero_dx() {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    let _l = serialize();
    let (x, w, arg, g, pad) = direct_inputs();
    let none = Tensor::new(vec![-1i32; arg.shape().iter().product()], arg.shape()).unwrap();
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    let got = MetalBackendOps::new()
        .conv1d_relu_add_max_backward(&x, &w, &none, &g, pad, need)
        .unwrap();
    for (name, t) in [("dx", got.dx), ("dw", got.dw), ("db", got.db)] {
        assert!(
            bits(&t.unwrap()).iter().all(|&b| b == 0),
            "{name} が +0 でない"
        );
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
fn backward_all_grads_is_single_round_trip() {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    let _l = serialize();
    let (x, w, arg, g, pad) = direct_inputs();
    let need = ConvPoolNeed {
        dx: true,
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

/// 形の問い合わせの答えが、順伝播の `Unsupported`／`ShapeMismatch` と食い違わない（切り替え ON・OFF）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn capability_query_agrees_with_forward_rejection() {
    use fandhe_ai_tensor_core::{BackendError, BackendOps};
    let _l = serialize();
    let ops = MetalBackendOps::new();
    let shapes = [
        base(64, 64, 135, 128, 3, 1),
        base(64, 64, 135, 128, 7, 3),
        base(53, 64, 135, 128, 5, 2),
        // N = 1・O % 8・C * k % 8。
        base(1, 64, 135, 128, 3, 1),
        base(8, 64, 135, 12, 3, 1),
        base(8, 3, 135, 128, 3, 1),
    ];
    for (on, label) in [(true, "ON"), (false, "OFF")] {
        let _s = Switches::set(on, on);
        for (i, cs) in shapes.iter().enumerate() {
            let (x, w, b, mask) = cs.tensors();
            let asked = ops.supports_conv1d_relu_add_max_forward(
                x.shape(),
                w.shape(),
                b.as_ref().map(Tensor::shape),
                mask.shape(),
                cs.pad,
            );
            let rejected = matches!(
                ops.conv1d_relu_add_max_forward(&x, &w, b.as_ref(), &mask, cs.pad),
                Err(BackendError::Unsupported(_) | BackendError::ShapeMismatch(_))
            );
            assert_eq!(asked, !rejected, "{label} row {i}");
        }
    }
}

/// 整数経路（`ebc_x_*`）の切り替え・相殺・桁差・非正規化数・±0・非有限を突く 8 項の列（#5153）。
fn exact_sum_probe_sequences() -> Vec<[f32; 8]> {
    let p = |e: i32| 2f32.powi(e);
    let s = f32::from_bits;
    vec![
        [1.0, p(-60), 3.0, -1.0, 0.5, -3.0, p(-60), 1.0],
        [p(48), p(24), 1.0, -p(48), -p(24), 0.25, -1.0, 2.0],
        [1.0, p(-52), p(-53), -1.0, p(-53), 4.0, -4.0, 0.0],
        [
            f32::MAX,
            f32::MAX,
            -f32::MAX,
            -f32::MAX,
            1.0,
            -1.0,
            0.0,
            0.0,
        ],
        [
            s(1),
            s(1),
            s(3),
            -s(5),
            s(0x7F_FFFF),
            s(1),
            -f32::MIN_POSITIVE,
            0.0,
        ],
        [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0],
        [1.5, -1.5, -0.0, 0.0, -0.0, 2.0, -2.0, -0.0],
        [1.0, f32::INFINITY, 2.0, -3.0, 0.0, 1.0, 1.0, 1.0],
        [
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [1.0, f32::NAN, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1e30, 1.0, -1e30, 1e-30, -1.0, 3.0, 1e-20, -3.0],
        [0.1, 0.2, 0.3, -0.6, 1e-8, 7.0, -7.0, 0.1],
        [3.0, 5.0, -8.0, 0.125, 1024.0, -1024.0, 0.0625, -0.1875],
        [1e-10, 1.0, -1.0, 1e-10, 1e10, -1e10, 2e-10, 1.0],
        [-2.5, p(30), p(-30), -p(30), 2.5, -p(-30), 1.0, -1.0],
        [
            f32::MIN_POSITIVE,
            -s(1),
            p(-100),
            p(100),
            -p(100),
            -p(-100),
            1.0,
            0.0,
        ],
    ]
}

/// `keep(name, index)` が true の要素だけを参照核と bit 比較する（全要素が外れた出力は比べない）。
fn check_against_ref(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    arg: &Tensor<i32>,
    g: &Tensor<f32>,
    pad: usize,
    tag: &str,
    keep: &dyn Fn(&str, usize) -> bool,
) {
    use fandhe_ai_tensor_core::BackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    let got = MetalBackendOps::new()
        .conv1d_relu_add_max_backward(x, w, arg, g, pad, need)
        .unwrap();
    let want = sparse_backward_ref(x, w, arg, g, pad, need).unwrap();
    for (name, a, b) in [
        ("dx", &got.dx, &want.dx),
        ("dw", &got.dw, &want.dw),
        ("db", &got.db, &want.db),
    ] {
        let pick = |t: &Tensor<f32>| -> Vec<u32> {
            bits(t)
                .into_iter()
                .enumerate()
                .filter(|(i, _)| keep(name, *i))
                .map(|(_, v)| v)
                .collect()
        };
        let (a, b) = (pick(a.as_ref().unwrap()), pick(b.as_ref().unwrap()));
        if !a.is_empty() {
            same(&a, &b, &format!("{tag}: {name}"));
        }
    }
}

/// 列に非正規化数を含むか。GPU の f32 積（dW の `g * x`・dX の `fma`）は非正規化数を 0 に落としうるため、
/// 積を通る dW・dX ではこの列を参照核（CPU）と比べない（設計記録 §9。db と embedding は積を通らず全件比べる）。
fn has_subnormal(s: &[f32; 8]) -> bool {
    s.iter().any(|v| v.is_subnormal())
}

/// dW・db: n 方向の和（x = 1 なので項は g）に、列ごとに切り替え・相殺・非有限の列を当てる。
/// dX: kw 方向の和に同じ列を当てる（o_j が kw = j にだけ当たり、w[o_j, ci, j] が列の j 番目）。
/// N = 8 は threadgroup 版、N = 300 は旧カーネル（列を繰り返す）。非正規化数の列は db だけで比べる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn backward_exact_sum_switch_sequences_match_reference() {
    let _l = serialize();
    let seqs = exact_sum_probe_sequences();
    let o = seqs.len();
    for n in [8usize, 300] {
        let (c, t, k, pad) = (8usize, 4usize, 1usize, 0usize);
        let x = Tensor::new(vec![1.0f32; n * c * t], &[n, c, t]).unwrap();
        let w = Tensor::new(rnd(31, o * c * k, 2.0), &[o, c, k]).unwrap();
        let arg = Tensor::new(vec![0i32; n * o], &[n, o]).unwrap();
        let mut gv = vec![0.0f32; n * o];
        for ni in 0..n {
            for (oi, s) in seqs.iter().enumerate() {
                gv[ni * o + oi] = s[ni % 8];
            }
        }
        let g = Tensor::new(gv, &[n, o]).unwrap();
        // dX は列を当てていない（o 方向の f32 fma に非正規化数の g が入る）ので比べない。
        let keep = |name: &str, i: usize| match name {
            "db" => true,
            "dw" => !has_subnormal(&seqs[i / (c * k)]),
            _ => false,
        };
        check_against_ref(&x, &w, &arg, &g, pad, &format!("dW・db n={n}"), &keep);
    }
    let (n, c, t, o, k, pad) = (2usize, seqs.len(), 16usize, 8usize, 8usize, 3usize);
    let s0 = 6usize;
    let mut wv = vec![0.0f32; o * c * k];
    for (ci, s) in seqs.iter().enumerate() {
        for j in 0..k {
            wv[(j * c + ci) * k + j] = s[j];
        }
    }
    let arg: Vec<i32> = (0..n * o).map(|i| (s0 + pad - i % o) as i32).collect();
    check_against_ref(
        &Tensor::new(rnd(32, n * c * t, 2.0), &[n, c, t]).unwrap(),
        &Tensor::new(wv, &[o, c, k]).unwrap(),
        &Tensor::new(arg, &[n, o]).unwrap(),
        &Tensor::new(vec![1.0f32; n * o], &[n, o]).unwrap(),
        pad,
        "dX",
        &|name, i| name == "dx" && !has_subnormal(&seqs[(i / t) % c]),
    );
}
