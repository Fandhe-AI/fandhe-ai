//! C3 の `relu → マスク → 時間方向 max` の融合カーネル（`ew_relu_mask_max_f32`。イシュー #5059）の
//! 実機検証と内訳計測（`#[ignore]`）。
//!
//! - `fused_matches_three_dispatch_bits`: 本番入口（`run_fused_then_max`・`run_relu_masked_fill_max`）の
//!   y・max を、旧 3 dispatch（`relu` → `add_bcast`／`masked_fill` → `reduce_max_axis`。テスト内の写し）と
//!   bit 比較する（y は NaN クラス一致、max は完全 bit 一致。tolerance は使わない）。融合できない形
//!   （3 dispatch へ戻る経路）も同じ網羅で比べる。
//! - `c3_breakdown_diag`: C3 形（B=64・C=128・T=135）の本番入口・旧 3 dispatch 入口の壁時計と、融合 1 dispatch・
//!   旧 3 dispatch の GPU 時間（record-only。時間は assert しない）。
//!
//! 実行: `cargo test --release -p fandhe-ai-backend-metal --lib relu_mask_max_diag_tests_5059 -- --ignored --nocapture --test-threads=1`

use std::sync::Arc;
use std::time::Instant;

use fandhe_ai_tensor_core::{BackendOps, DType, FusedOpKind, FusionPlan, Tensor};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;

use crate::broadcast_elementwise_model::{BroadcastBinaryPlan, plan_broadcast_binary};
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::context_cache::{cached_context, cached_elementwise, cached_reduce};
use crate::elementwise::{MetalElementwise, ReluMaskMaxArgs};
use crate::ops::MetalBackendOps;
use crate::reduce::MetalReduce;

type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;

const B: usize = 64;
const C: usize = 128;
const T: usize = 135;
const FILL_VALUE: f32 = -1e9;
const ROUNDS: usize = 5;
const WARMUP: usize = 5;
const MEASURE: usize = 30;

struct Env {
    ctx: Arc<MetalContext>,
    ew: Arc<MetalElementwise>,
    red: Arc<MetalReduce>,
}

fn env() -> Env {
    let ctx = cached_context().expect("context");
    let ew = cached_elementwise(&ctx).expect("elementwise");
    let red = cached_reduce(&ctx).expect("reduce");
    assert!(
        ew.relu_mask_max_available(),
        "融合カーネルが使えない（simdgroup 幅・threadgroup 幅）"
    );
    Env { ctx, ew, red }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// `mask + relu(x)`。
    AddMaskLhs,
    /// `relu(x) + mask`。
    AddMaskRhs,
    /// `masked_fill(relu(x), mask, value)`。
    Fill,
}

impl Kind {
    fn is_fill(self) -> bool {
        self == Kind::Fill
    }
}

struct Work {
    b: usize,
    c: usize,
    t: usize,
    kind: Kind,
    value: f32,
    x: Vec<f32>,
    m_shape: Vec<usize>,
    x_t: Tensor<f32>,
    m_t: Tensor<f32>,
}

impl Work {
    fn full(&self) -> [usize; 3] {
        [self.b, self.c, self.t]
    }
    fn lanes(&self) -> usize {
        self.b * self.c
    }
    fn numel(&self) -> usize {
        self.b * self.c * self.t
    }
    /// 全形状へ展開した連続 mask。
    fn m_full(&self) -> Vec<f32> {
        self.m_t
            .broadcast_to(&self.full())
            .expect("broadcast")
            .contiguous()
            .as_slice()
            .expect("contiguous")
            .to_vec()
    }
}

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

const X_SPECIAL: [f32; 9] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    0.0,
    1.0e-40,
    -1.0e-40,
    1.0e30,
    -1.0e30,
];

/// `special = false`: C3 に近い現実的な形（各行の末尾の一部が詰め物）。
/// `special = true`: NaN・±inf・±0・非正規化数・全部マスクされた lane・全 NaN の lane を混ぜる。
fn make_work(
    (b, c, t): (usize, usize, usize),
    m_shape: &[usize],
    kind: Kind,
    value: f32,
    special: bool,
    seed: u64,
) -> Work {
    let mut s = seed;
    let mut x: Vec<f32> = (0..b * c * t)
        .map(|_| ((lcg(&mut s) % 2001) as f32 - 1000.0) * 1.0e-2)
        .collect();
    let (pad_pool, ok_pool): (&[f32], &[f32]) = if kind.is_fill() {
        (&[1.0, f32::NAN, 1.0e-40, 2.0], &[0.0, -0.0])
    } else {
        (
            &[
                f32::NEG_INFINITY,
                -1.0e9,
                f32::NAN,
                f32::INFINITY,
                -0.0,
                1.0e-40,
                -1.0e-40,
            ],
            &[0.0, -0.0, 1.0e-40, 3.0],
        )
    };
    let pad_default = if kind.is_fill() {
        1.0
    } else {
        f32::NEG_INFINITY
    };
    let tm = *m_shape.last().expect("rank");
    let n: usize = m_shape.iter().product();
    let mut m = vec![0.0f32; n];
    let mut len = 0;
    for (i, slot) in m.iter_mut().enumerate() {
        if i % tm == 0 {
            len = tm / 4 + (lcg(&mut s) as usize) % (tm - tm / 4 + 1);
        }
        *slot = if i % tm < len {
            if special && lcg(&mut s).is_multiple_of(7) {
                ok_pool[lcg(&mut s) as usize % ok_pool.len()]
            } else {
                0.0
            }
        } else if special && lcg(&mut s).is_multiple_of(3) {
            pad_pool[lcg(&mut s) as usize % pad_pool.len()]
        } else {
            pad_default
        };
    }
    if special {
        for v in x.iter_mut() {
            if lcg(&mut s).is_multiple_of(9) {
                *v = X_SPECIAL[lcg(&mut s) as usize % X_SPECIAL.len()];
            }
        }
        // lane (0, 0) は全部 NaN。mask の 2 行目（あれば）は全位置がマスクされる。
        x[..t].fill(f32::NAN);
        if n >= 2 * tm {
            m[tm..2 * tm].fill(pad_default);
        }
    }
    let x_t = Tensor::from_slice(&x, &[b, c, t]).expect("x");
    let m_t = Tensor::from_slice(&m, m_shape).expect("mask");
    Work {
        b,
        c,
        t,
        kind,
        value,
        x,
        m_shape: m_shape.to_vec(),
        x_t,
        m_t,
    }
}

// ---- 旧 3 dispatch（本番の旧入口と同じカーネル列・同じ引数順）----

struct Bufs {
    x: MetalBuffer,
    m: MetalBuffer,
    tmp: MetalBuffer,
    y: MetalBuffer,
    mx: MetalBuffer,
}

impl Bufs {
    fn new(env: &Env, w: &Work, mask: &[f32]) -> Self {
        Self {
            x: MetalBuffer::new_with_data(&env.ctx, &w.x).expect("x"),
            m: MetalBuffer::new_with_data(&env.ctx, mask).expect("mask"),
            tmp: MetalBuffer::alloc_uninit_pooled(&env.ctx, w.numel()).expect("tmp"),
            y: MetalBuffer::alloc_uninit_pooled(&env.ctx, w.numel()).expect("y"),
            mx: MetalBuffer::alloc_uninit_pooled(&env.ctx, w.lanes()).expect("max"),
        }
    }
}

struct Three<'a> {
    env: &'a Env,
    w: &'a Work,
    bcast: Option<BroadcastBinaryPlan>,
}

impl<'a> Three<'a> {
    fn new(env: &'a Env, w: &'a Work) -> Self {
        let bcast = match w.kind {
            Kind::AddMaskLhs => plan_broadcast_binary(&w.m_shape, &w.full()),
            Kind::AddMaskRhs => plan_broadcast_binary(&w.full(), &w.m_shape),
            Kind::Fill => None,
        };
        assert_eq!(bcast.is_some(), !w.kind.is_fill());
        Self { env, w, bcast }
    }
    /// add は mask を元の形のまま、fill は展開済みの全形状で渡す。
    fn mask_data(&self) -> Vec<f32> {
        if self.w.kind.is_fill() {
            self.w.m_full()
        } else {
            self.w.m_t.as_slice().expect("mask").to_vec()
        }
    }
    fn encode_three(&self, e: &Enc, b: &Bufs) {
        let (ew, w) = (&self.env.ew, self.w);
        ew.encode_relu(e, &b.x, &b.tmp, w.numel() as u32);
        match (w.kind, &self.bcast) {
            (Kind::AddMaskLhs, Some(p)) => ew.encode_add_bcast(e, &b.m, &b.tmp, &b.y, p),
            (Kind::AddMaskRhs, Some(p)) => ew.encode_add_bcast(e, &b.tmp, &b.m, &b.y, p),
            _ => ew.encode_masked_fill(e, &b.tmp, &b.m, &b.y, w.value, w.numel() as u32),
        }
        self.env
            .red
            .encode_max_axis(e, &b.y, &b.mx, w.lanes() as u32, w.t as u32, 1);
    }
    /// 旧入口（確保・upload・1 cb の `dispatch_sync`・readback）。
    fn entry(&self) -> (Vec<f32>, Vec<f32>) {
        let b = Bufs::new(self.env, self.w, &self.mask_data());
        self.env
            .ctx
            .dispatch_sync(|e| self.encode_three(e, &b))
            .expect("dispatch_sync");
        (b.y.read_to_vec(), b.mx.read_to_vec())
    }
}

/// 本番の公開入口。fill は mask を x と同じ形の view（stride 0）にして渡す（本番の呼び方）。
fn prod_entry(w: &Work) -> (Vec<f32>, Vec<f32>) {
    let ops = MetalBackendOps::new();
    let (y, m) = match w.kind {
        Kind::Fill => {
            let view = w.m_t.broadcast_to(&w.full()).expect("broadcast");
            ops.run_relu_masked_fill_max(&w.x_t, &view, w.value, Some(2))
                .expect("run_relu_masked_fill_max")
        }
        Kind::AddMaskLhs | Kind::AddMaskRhs => {
            let (lhs, rhs) = if w.kind == Kind::AddMaskLhs {
                (1, 2)
            } else {
                (2, 1)
            };
            let plan = FusionPlan::from_ops(
                vec![
                    FusedOpKind::Input { leaf_index: 0 },
                    FusedOpKind::Input { leaf_index: 1 },
                    FusedOpKind::Relu { input: 0 },
                    FusedOpKind::Add { lhs, rhs },
                ],
                w.full().to_vec(),
                DType::F32,
                2,
            )
            .expect("plan");
            ops.run_fused_then_max(&plan, &[&w.x_t, &w.m_t], Some(2))
                .expect("run_fused_then_max")
        }
    };
    (
        y.as_slice().expect("y").to_vec(),
        m.as_slice().expect("max").to_vec(),
    )
}

fn assert_same(label: &str, got: &(Vec<f32>, Vec<f32>), want: &(Vec<f32>, Vec<f32>)) {
    assert_eq!(got.0.len(), want.0.len(), "{label}: y の長さ");
    let bad_y = got
        .0
        .iter()
        .zip(&want.0)
        .position(|(p, q)| !(p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan())));
    assert!(
        bad_y.is_none(),
        "{label}: y が不一致 at {bad_y:?}: got={:?} want={:?}",
        bad_y.map(|i| got.0[i]),
        bad_y.map(|i| want.0[i])
    );
    let bad = got
        .1
        .iter()
        .zip(&want.1)
        .position(|(p, q)| p.to_bits() != q.to_bits());
    assert!(
        bad.is_none() && got.1.len() == want.1.len(),
        "{label}: max が bit 不一致 at {bad:?}: got={:?} want={:?}",
        bad.map(|i| got.1[i]),
        bad.map(|i| want.1[i])
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn fused_matches_three_dispatch_bits() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let env = env();
    let nan = f32::NAN;
    // (b, c, t): T=1・T<32・T=32・T=33・大きい T・lane 数が端数・C3 形。
    let shapes = [
        (2, 3, 1),
        (3, 5, 31),
        (2, 4, 32),
        (3, 3, 33),
        (1, 1, 200),
        (4, 7, 135),
        (B, C, T),
    ];
    let values = [FILL_VALUE, -0.0, 0.0, nan, f32::INFINITY, f32::NEG_INFINITY];
    let mut checked = 0usize;
    for (si, &(b, c, t)) in shapes.iter().enumerate() {
        // mask の形: [b,1,t]（融合）・[1,1,t]・[t]（融合・mask_div 大）・[1,c,t]・[b,c,1]（3 dispatch へ戻る）・
        // 全形状（fill は連続 mask で融合。add は本番照合が拒否するので除く）。
        let m_shapes: Vec<Vec<usize>> = vec![
            vec![b, 1, t],
            vec![1, 1, t],
            vec![t],
            vec![1, c, t],
            vec![b, c, 1],
            vec![b, c, t],
        ];
        for (mi, m_shape) in m_shapes.iter().enumerate() {
            // 巨大形状は組み合わせを絞る（C3 形は融合形 2 種と戻り形 1 種だけ）。
            if (b, c, t) == (B, C, T) && mi > 1 && mi != 3 {
                continue;
            }
            for kind in [Kind::AddMaskLhs, Kind::AddMaskRhs, Kind::Fill] {
                if !kind.is_fill() && *m_shape == [b, c, t] {
                    continue;
                }
                let vals: &[f32] = if kind.is_fill() { &values } else { &[0.0] };
                for (vi, &value) in vals.iter().enumerate() {
                    for special in [false, true] {
                        let seed =
                            1000 + (si * 1000 + mi * 100 + vi * 10) as u64 + u64::from(special);
                        let w = make_work((b, c, t), m_shape, kind, value, special, seed);
                        let want = Three::new(&env, &w).entry();
                        let got = prod_entry(&w);
                        assert_same(
                            &format!(
                                "{kind:?} {b}x{c}x{t} mask={m_shape:?} value={value} special={special}"
                            ),
                            &got,
                            &want,
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    println!("fused_matches_three_dispatch_bits: {checked} 組を bit 比較して一致");
}

// ---- 計測 ----

fn median_of(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// warmup 5 のあと 30 回を 5 round。各 round の中央値の中央値。
fn med5<F: FnMut() -> f64>(mut one: F) -> f64 {
    let rounds: Vec<f64> = (0..ROUNDS)
        .map(|_| {
            let s: Vec<f64> = (0..WARMUP + MEASURE).map(|_| one()).skip(WARMUP).collect();
            median_of(s)
        })
        .collect();
    median_of(rounds)
}

/// 壁時計（us）。
fn wall<F: FnMut()>(mut f: F) -> f64 {
    med5(|| {
        let t0 = Instant::now();
        f();
        t0.elapsed().as_secs_f64() * 1e6
    })
}

/// 1 cb に積んで `kernel_gpu_secs()`（us）。
fn gpu<F: FnMut(&Enc)>(env: &Env, label: &'static str, mut f: F) -> f64 {
    med5(|| {
        env.ctx.synchronize().expect("sync");
        env.ctx.encode(label, &[], None, |e| f(e)).expect("encode");
        let batches = env
            .ctx
            .synchronize_with_gpu_timestamps()
            .expect("timestamps");
        assert_eq!(batches.len(), 1, "{label}: 1 バッチのはず");
        batches[0]
            .kernel_gpu_secs()
            .expect("GPU タイムスタンプが取れない")
            * 1e6
    })
}

fn breakdown(env: &Env, kind: Kind) {
    let w = make_work((B, C, T), &[B, 1, T], kind, FILL_VALUE, false, 7);
    let three = Three::new(env, &w);
    let want = three.entry();
    assert_same("prod", &prod_entry(&w), &want);

    let prod = wall(|| {
        std::hint::black_box(prod_entry(&w));
    });
    let old = wall(|| {
        std::hint::black_box(three.entry());
    });

    // GPU 時間: 旧 3 dispatch（1 cb）と融合 1 dispatch（mask は [B,1,T] のまま）。
    let old_bufs = Bufs::new(env, &w, &three.mask_data());
    env.ctx
        .dispatch_sync(|e| three.encode_three(e, &old_bufs))
        .expect("prime");
    let old_gpu = gpu(env, "diag5059_three", |e| three.encode_three(e, &old_bufs));
    let small: Vec<f32> = w.m_t.as_slice().expect("mask").to_vec();
    let fb = Bufs::new(env, &w, &small);
    let args = ReluMaskMaxArgs {
        lanes: w.lanes() as u32,
        axis_len: T as u32,
        mask_div: C as u32,
        mask_len: small.len() as u32,
        mode: match kind {
            Kind::AddMaskLhs => 0,
            Kind::AddMaskRhs => 1,
            Kind::Fill => 2,
        },
        fill_value: FILL_VALUE,
    };
    let fused_gpu = gpu(env, "diag5059_fused", |e| {
        env.ew
            .encode_relu_mask_max(e, &fb.x, &fb.m, &fb.y, &fb.mx, &args);
    });
    println!(
        "{kind:?} (B={B} C={C} T={T}, us, 中央値): 本番入口 {prod:.1} / 旧 3 dispatch 入口 {old:.1} / GPU 旧 {old_gpu:.1} → 融合 {fused_gpu:.1}"
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存（診断）"]
fn c3_breakdown_diag() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let env = env();
    breakdown(&env, Kind::AddMaskRhs);
    breakdown(&env, Kind::Fill);
}
