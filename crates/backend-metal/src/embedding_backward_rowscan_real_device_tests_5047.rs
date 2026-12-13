//! Embedding backward の行走査カーネル（`embedding_bwd_rowscan_f32`）と旧カーネル（`embedding_bwd_f32`）の
//! bit 一致 A/B と C3 形の GPU 時間（実機 `#[ignore]`。イシュー #5047）。
//! 判定は bit 一致（NaN はクラス一致）。tolerance は使わない。GPU 時間は診断値で baseline にしない。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib embedding_backward_rowscan_real_device_tests_5047 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::DispatchFailureCell;

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_embedding_resident};
use crate::embedding_device_model::EmbBackwardPlan;
use crate::embedding_resident::EmbBackwardBuffers;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn values(n: usize, seed: u64) -> Vec<f32> {
    let sp = [
        -0.0f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        16_777_216.0,
        -16_777_216.0,
        1.0,
    ];
    let mut s = seed;
    (0..n)
        .map(|i| {
            let r = lcg(&mut s);
            if r.is_multiple_of(17) {
                sp[(r as usize / 17) % sp.len()]
            } else {
                ((r % 20_001) as f32 - 10_000.0) * 1.0e-3 + i as f32 * 1.0e-7
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
enum IdPattern {
    Random,
    AllSame,
    InvalidAt(usize),
}

fn make_ids(m: usize, v: usize, pat: IdPattern, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut ids: Vec<f32> = (0..m)
        .map(|_| match pat {
            IdPattern::AllSame => (v / 2) as f32,
            _ => (lcg(&mut s) as usize % v) as f32,
        })
        .collect();
    if let IdPattern::InvalidAt(p) = pat {
        ids[p % m.max(1)] = f32::NAN;
    }
    ids
}

struct Case {
    label: &'static str,
    m: usize,
    v: usize,
    d: usize,
    transposed: bool,
    padding: Option<usize>,
    pat: IdPattern,
    ids_off: usize,
    g_off: usize,
    grad_off: usize,
}

const fn case(label: &'static str, m: usize, v: usize, d: usize) -> Case {
    Case {
        label,
        m,
        v,
        d,
        transposed: false,
        padding: None,
        pat: IdPattern::Random,
        ids_off: 0,
        g_off: 0,
        grad_off: 0,
    }
}

fn cases() -> Vec<Case> {
    vec![
        case("c3 m=8640 v=257 d=64", 8640, 257, 64),
        Case {
            transposed: true,
            padding: Some(0),
            ..case("c3 transposed pad", 8640, 257, 64)
        },
        case("d=33 (非 32 倍数)", 100, 17, 33),
        case("d=1", 70, 5, 1),
        case("m=1", 1, 9, 40),
        case("m=31", 31, 9, 40),
        case("m=33", 33, 9, 40),
        case("大きな V 小さな m", 50, 50_000, 8),
        Case {
            pat: IdPattern::AllSame,
            ..case("全 id が同一行", 500, 16, 37)
        },
        Case {
            padding: Some(3),
            ..case("padding", 200, 8, 35)
        },
        Case {
            transposed: true,
            ids_off: 3,
            g_off: 5,
            grad_off: 7,
            ..case("offset ビュー transposed", 90, 6, 33)
        },
        Case {
            pat: IdPattern::InvalidAt(45),
            padding: Some(1),
            ..case("不正 id", 90, 6, 33)
        },
        Case {
            pat: IdPattern::InvalidAt(0),
            ..case("不正 id 先頭", 64, 6, 32)
        },
    ]
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn rowscan_matches_reference_kernel_bits() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = cached_context().expect("context");
    let emb = cached_embedding_resident(&ctx).expect("embedding");
    for c in cases() {
        let plan = EmbBackwardPlan {
            m: c.m,
            d: c.d,
            v: c.v,
            ids_off: c.ids_off,
            g_off: c.g_off,
            grad_off: c.grad_off,
            transposed: c.transposed,
            padding: c.padding,
            total: c.v * c.d,
        };
        let mut ids = vec![9.0f32; c.ids_off];
        ids.extend(make_ids(c.m, c.v, c.pat, 21));
        let mut g = vec![-3.5f32; c.g_off];
        g.extend(values(c.m * c.d, 22));
        let grad_init = vec![123.5f32; c.grad_off + c.v * c.d + 5];
        let ib = MetalBuffer::new_with_data(&ctx, &ids).expect("ids");
        let gb = MetalBuffer::new_with_data(&ctx, &g).expect("g");
        let new_grad = MetalBuffer::new_with_data(&ctx, &grad_init).expect("grad new");
        let old_grad = MetalBuffer::new_with_data(&ctx, &grad_init).expect("grad old");
        let (tn, to) = (DispatchFailureCell::new(), DispatchFailureCell::new());
        let bufs = |grad| EmbBackwardBuffers {
            ids: &ib,
            g: &gb,
            grad,
        };
        emb.encode_backward_tracked(&ctx, &plan, bufs(&new_grad), &tn)
            .expect("rowscan");
        emb.encode_backward_reference_tracked(&ctx, &plan, bufs(&old_grad), &to)
            .expect("reference");
        ctx.synchronize().expect("sync");
        assert!(
            same_bits(&new_grad.read_to_vec(), &old_grad.read_to_vec()),
            "{}: 出力が新旧で bit 不一致",
            c.label
        );
        assert_eq!(
            tn.is_set(),
            to.is_set(),
            "{}: status が新旧で不一致",
            c.label
        );
    }
}

/// 診断（記録のみ・時間は assert しない）: C3 形の新旧 GPU 時間。5 round × （warmup 5・計測 30）の中央値。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存（診断）"]
fn gpu_time_c3_diag() {
    let _gpu = crate::test_gpu_lock::exclusive();
    const ROUNDS: usize = 5;
    const WARMUP: usize = 5;
    const MEASURE: usize = 30;
    let ctx = cached_context().expect("context");
    let emb = cached_embedding_resident(&ctx).expect("embedding");
    let (m, v, d) = (64 * 135, 257usize, 64usize);
    let plan = EmbBackwardPlan {
        m,
        d,
        v,
        ids_off: 0,
        g_off: 0,
        grad_off: 0,
        transposed: false,
        padding: None,
        total: v * d,
    };
    let ib = MetalBuffer::new_with_data(&ctx, &make_ids(m, v, IdPattern::Random, 1)).expect("ids");
    let gb = MetalBuffer::new_with_data(&ctx, &values(m * d, 2)).expect("g");
    let grad = MetalBuffer::new_with_data(&ctx, &vec![0.0f32; v * d]).expect("grad");
    let token = DispatchFailureCell::new();
    let median = |mut x: Vec<f64>| {
        x.sort_by(|a, b| a.total_cmp(b));
        x[x.len() / 2]
    };
    let run = |reference: bool| -> f64 {
        let one = || -> f64 {
            let bufs = EmbBackwardBuffers {
                ids: &ib,
                g: &gb,
                grad: &grad,
            };
            if reference {
                emb.encode_backward_reference_tracked(&ctx, &plan, bufs, &token)
            } else {
                emb.encode_backward_tracked(&ctx, &plan, bufs, &token)
            }
            .expect("encode");
            let batches = ctx.synchronize_with_gpu_timestamps().expect("sync");
            batches
                .iter()
                .map(|t| t.kernel_gpu_secs().expect("GPU タイムスタンプが取れない"))
                .sum::<f64>()
                * 1e6
        };
        let rounds: Vec<f64> = (0..ROUNDS)
            .map(|_| {
                let s: Vec<f64> = (0..WARMUP + MEASURE).map(|_| one()).skip(WARMUP).collect();
                median(s)
            })
            .collect();
        median(rounds)
    };
    let old = run(true);
    let new = run(false);
    println!("embedding_bwd c3 m={m} v={v} d={d}: old={old:.1} us, rowscan={new:.1} us");
}
