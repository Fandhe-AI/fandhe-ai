//! conv 順伝播（C3 形）の常駐経路（#4917）を、従来の合成経路（C0）・常駐 bias 融合（A）・常駐 bias なし + 別加算（B）で
//! A/B 計時する診断。時間は `Var::conv1d` 呼び出し（読み戻しを含む）の wall。`#[ignore]`（Metal 実機のみ）。
//! 規則は `docs/perf/logs/conv-fwd-resident-ab-4918/RULE.txt`、結果は設計記録 §10.3。
//!
//! 実行は `scripts/bench/framework-compare/run_conv_fwd_resident_ab_metal_4918.sh`。
//! 環境変数: `CONVFWD_4918_OUT`（JSONL 出力先）・`CONVFWD_4918_REVERSE`（`1` で腕を逆順）。
//!
//! # 契約
//! 値の大小は assert しない。経路の証拠（常駐経路が `Some`・`bias_batch()` が `Some`）と有限性だけ assert する。
//! bit 一致は行ごとに記録し、判定は集計側が行う。

use std::io::Write;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_forward_resident::conv2d_forward_resident_unchecked;
use fandhe_ai_tensor_core::{Activation, Conv2dParams, Tensor, conv2d_out_shape};

use crate::conv_forward_model::{ViewSpec, plan_conv2d_forward_device};
use crate::{
    __conv_forward_resident_enabled, __set_conv_forward_resident_enabled, MetalBackendOps,
};

const WARMUP: usize = 10;
const MEASURE: usize = 60;
const N: usize = 64;
const CIN: usize = 64;
const COUT: usize = 128;
const L: usize = 256;

fn serialize() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// drop でスイッチを元の値へ戻す。
struct SwitchGuard(bool);
impl SwitchGuard {
    fn new() -> Self {
        Self(__conv_forward_resident_enabled())
    }
}
impl Drop for SwitchGuard {
    fn drop(&mut self) {
        __set_conv_forward_resident_enabled(self.0);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    C0,
    A,
    B,
}

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Arm::C0 => "C0",
            Arm::A => "A",
            Arm::B => "B",
        }
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

/// 1 反復分の 1 腕。tape・葉の作成は計時の外、`conv1d` から読み戻しまでが計時の中。
fn run_arm(
    arm: Arm,
    k: usize,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: &Tensor<f32>,
) -> (f64, Vec<f32>) {
    __set_conv_forward_resident_enabled(arm != Arm::C0);
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
    let xv = tape.var(x);
    let wv = tape.var(w);
    let bv = tape.var(b);
    let t0 = Instant::now();
    let y = match arm {
        Arm::C0 | Arm::A => xv.conv1d(&wv, Some(&bv), 1, k / 2, 1, 1).expect("conv1d"),
        Arm::B => {
            let y = xv.conv1d(&wv, None, 1, k / 2, 1, 1).expect("conv1d");
            let br = bv.reshape(&[1, COUT, 1]).expect("reshape bias");
            y.add(&br).expect("add bias")
        }
    };
    let out = y.value().contiguous().as_slice().expect("slice").to_vec();
    (t0.elapsed().as_secs_f64() * 1e6, out)
}

fn median_of_samples(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn run(k: usize) {
    let _s = serialize();
    let _g = SwitchGuard::new();
    let reverse = std::env::var("CONVFWD_4918_REVERSE").is_ok_and(|v| v == "1");
    let mut out_file = std::env::var("CONVFWD_4918_OUT").ok().map(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("open out")
    });
    let mut emit = |line: String| {
        println!("{line}");
        if let Some(f) = out_file.as_mut() {
            writeln!(f, "{line}").expect("write");
        }
    };

    let seed = 0x4918 + k as u64;
    let x = Tensor::new(rand_vec(seed, N * CIN * L), &[N, CIN, L]).expect("x");
    let w = Tensor::new(rand_vec(seed + 1, COUT * CIN * k), &[COUT, CIN, k]).expect("w");
    let b = Tensor::new(rand_vec(seed + 2, COUT), &[COUT]).expect("b");

    // 経路の証拠: 常駐経路が Some を返し、bias 融合のバッチ 1 dispatch が組める（A が A/A でないこと）。
    let p = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).expect("params");
    let x4 = x.reshape(&[N, CIN, 1, L]).expect("x4");
    let w4 = w.reshape(&[COUT, CIN, 1, k]).expect("w4");
    let out_shape = conv2d_out_shape(x4.shape(), w4.shape(), &p).expect("out shape");
    let resident_some = conv2d_forward_resident_unchecked(
        &MetalBackendOps::new(),
        &x4.contiguous(),
        &w4.contiguous(),
        Some(&b),
        &p,
        &out_shape,
    )
    .expect("resident")
    .is_some();
    let bias_batch_some = plan_conv2d_forward_device(
        x4.shape(),
        N * CIN * L,
        ViewSpec {
            shape: w4.shape(),
            offset: 0,
            buf_len: COUT * CIN * k,
        },
        Some(ViewSpec {
            shape: &[COUT],
            offset: 0,
            buf_len: COUT,
        }),
        &p,
        Activation::None,
    )
    .expect("plan")
    .bias_batch()
    .is_some();
    assert!(resident_some, "k={k}: 常駐経路が None（従来経路へ戻る）");
    assert!(bias_batch_some, "k={k}: bias_batch() が None");
    emit(format!(
        "{{\"type\":\"header\",\"k\":{k},\"round_reverse\":{},\"resident_some\":{resident_some},\"bias_batch_some\":{bias_batch_some}}}",
        u8::from(reverse)
    ));

    let mut arms = [Arm::C0, Arm::A, Arm::B];
    if reverse {
        arms.reverse();
    }
    let mut rows = Vec::new();
    for it in 0..WARMUP + MEASURE {
        let mut results: Vec<(Arm, f64, Vec<f32>)> = Vec::new();
        for arm in arms {
            let (us, out) = run_arm(arm, k, &x, &w, &b);
            results.push((arm, us, out));
        }
        if it < WARMUP {
            continue;
        }
        let reference = results
            .iter()
            .find(|(a, _, _)| *a == Arm::C0)
            .map(|(_, _, o)| o.clone())
            .expect("C0");
        for (arm, us, out) in &results {
            let finite = out.iter().all(|v| v.is_finite());
            assert!(finite, "k={k} arm={}: 非有限の出力", arm.label());
            rows.push((*arm, it - WARMUP, *us, same(out, &reference), finite));
        }
    }
    for (arm, i, us, bit_equal, finite) in &rows {
        emit(format!(
            "{{\"type\":\"row\",\"k\":{k},\"round_reverse\":{},\"arm\":\"{}\",\"iter\":{i},\"wall_us\":{us:.1},\"bit_equal\":{bit_equal},\"finite\":{finite}}}",
            u8::from(reverse),
            arm.label()
        ));
    }
    for arm in [Arm::C0, Arm::A, Arm::B] {
        let t: Vec<f64> = rows.iter().filter(|r| r.0 == arm).map(|r| r.2).collect();
        println!(
            "k={k} {} median_us={:.1}",
            arm.label(),
            median_of_samples(t)
        );
    }
}

#[test]
#[ignore = "Metal 実機のみ（診断）"]
fn conv_fwd_resident_ab_4918_k3() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(3);
}

#[test]
#[ignore = "Metal 実機のみ（診断）"]
fn conv_fwd_resident_ab_4918_k5() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(5);
}

#[test]
#[ignore = "Metal 実機のみ（診断）"]
fn conv_fwd_resident_ab_4918_k7() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(7);
}
