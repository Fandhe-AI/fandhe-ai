//! G1: soft-f64 ホストモデルの全数照合（イシュー #4576・親 #4488。承認記録
//! `docs/backend-metal-resident-stage23-unsafe-audit.md` §23）。GPU を使わない（`#[ignore]`・OS 非依存）。
//!
//! # 判定
//! f32 の全 2^32 ビット列について、新設 `exp`（soft-f64）を使うモデル（[`Native`] 実装。[`Soft`] とは
//! 単体テストで bit 一致を固定済み）が、**実行している OS のホスト libm** を使う Tape の関数
//! （`tensor_core::scalar_op::sigmoid_scalar`・`gelu_erf_grad`）と bit 一致する（NaN はクラス一致）こと。
//! 不一致の件数と最初の数件の入力を出力する。**GELU の係数は 1 件でも不一致なら落ちる**。例外表の追加などで
//! 黙って埋めない（不一致は所有者判断。監査記録 §23.8）。Sigmoid forward のホスト `expf` との照合は件数の
//! 記録だけで合否に使わない（所有者決定 2026-11-28。Tape が使う macOS の `expf` は正しく丸められない入力を
//! 持つため。Sigmoid は実機テストで REQ-2 判定にする）。Tanh の全数照合は本ファイルにない。
//!
//! # 結果の読み方
//! 一致は「測った OS・libm の版に限る」。Linux（glibc）の結果は参考値で、Tape の基準である Mac mini
//! （macOS の libm）での実行が G1 の合否を決める。ホスト `exp` を差し込んだモデルの全数照合
//! （`model_with_host_exp_matches_tape_over_all_f32`）は演算列・演算順の再現の全数証明で、どの OS でも
//! 不一致 0 になるはず。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test activation_soft_model_exhaustive -- --ignored --nocapture --test-threads=1`

use fandhe_ai_backend_metal::activation_soft_model::{
    Native, exp_f64_bits, expf_bits, gelu_erf_grad_bits, gelu_erf_grad_with, sigmoid_bits,
    sigmoid_with,
};
use fandhe_ai_tensor_core::scalar_op::{gelu_erf_grad, sigmoid_scalar};

fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

/// 全 2^32 を並列に走査する。`f` は `(入力ビット列) -> 一致したか`。不一致件数と最初の数件を返す。
fn sweep(f: impl Fn(u32) -> bool + Sync) -> (u64, Vec<u32>) {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1) as u64;
    let total = 1u64 << 32;
    let chunk = total.div_ceil(threads);
    let f = &f;
    let results: Vec<(u64, Vec<u32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(total));
                    let mut bad = 0u64;
                    let mut firsts = Vec::new();
                    for v in lo..hi {
                        let x = v as u32;
                        if !f(x) {
                            bad += 1;
                            if firsts.len() < 8 {
                                firsts.push(x);
                            }
                        }
                    }
                    (bad, firsts)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let bad = results.iter().map(|r| r.0).sum();
    let mut firsts: Vec<u32> = results.into_iter().flat_map(|r| r.1).collect();
    firsts.sort_unstable();
    firsts.truncate(8);
    (bad, firsts)
}

fn report(name: &str, bad: u64, firsts: &[u32]) {
    let list: Vec<String> = firsts.iter().map(|b| format!("{b:#010x}")).collect();
    println!("[{name}] mismatches={bad}/{} first={list:?}", 1u64 << 32);
}

/// 新設 `exp` を使うモデル vs ホスト libm の Tape 関数。**合否は GELU の係数（`gelu_erf_grad`）だけ**で決める。
/// Sigmoid forward は、ホストの `expf`（macOS では正しく丸められない入力が約 0.05% ある）と正しく丸める
/// `exp` の食い違いが原因で不一致が出うるため、件数の記録だけにして合否に使わない（所有者決定 2026-11-28。
/// facade・backend の実機テストが Sigmoid を REQ-2 統一複合判定で比べる。監査記録 §23.10）。
#[test]
#[ignore = "全 2^32 入力の照合（数分〜数十分）。Mac mini で実行する"]
fn new_exp_model_matches_tape_over_all_f32() {
    let (bad_s, first_s) = sweep(|x| {
        same(
            sigmoid_bits::<Native>(x),
            sigmoid_scalar(f32::from_bits(x)).to_bits(),
        )
    });
    report("sigmoid forward (record only)", bad_s, &first_s);
    let (bad_g, first_g) = sweep(|x| {
        same(
            gelu_erf_grad_bits::<Native>(x),
            gelu_erf_grad(f32::from_bits(x)).to_bits(),
        )
    });
    report("gelu_erf_grad", bad_g, &first_g);
    // 診断: `expf` 単体の不一致数（Sigmoid の不一致がここに由来するかの切り分け）。
    let (bad_e, first_e) =
        sweep(|x| same(expf_bits::<Native>(x), f32::from_bits(x).exp().to_bits()));
    report("expf (diagnostic)", bad_e, &first_e);
    assert_eq!(
        bad_g, 0,
        "GELU の係数が Tape と bit 一致しない入力があります（所有者判断。§23.8）"
    );
}

/// ホストの `exp` を差し込んだモデル vs Tape の関数（演算列・演算順の再現の全数証明。どの OS でも 0 件）。
#[test]
#[ignore = "全 2^32 入力の照合（数分）"]
fn model_with_host_exp_matches_tape_over_all_f32() {
    let host_expf = |b: u32| f32::from_bits(b).exp().to_bits();
    let host_exp64 = |b: u64| f64::from_bits(b).exp().to_bits();
    let (bad_s, first_s) = sweep(|x| {
        same(
            sigmoid_with::<Native>(x, &host_expf),
            sigmoid_scalar(f32::from_bits(x)).to_bits(),
        )
    });
    report("sigmoid (host expf)", bad_s, &first_s);
    let (bad_g, first_g) = sweep(|x| {
        same(
            gelu_erf_grad_with::<Native>(x, &host_exp64),
            gelu_erf_grad(f32::from_bits(x)).to_bits(),
        )
    });
    report("gelu_erf_grad (host exp)", bad_g, &first_g);
    assert_eq!(bad_s + bad_g, 0);
}

/// 診断: GELU が使う f64 `exp` の引数域（`-ax*ax`・`-0.5*x*x`）での、新設 `exp` とホスト `f64::exp` の
/// narrow 後の一致（記録用。合否には使わない）。
#[test]
#[ignore = "診断（数分）"]
fn exp_f64_vs_host_after_narrowing_diagnostic() {
    let (bad, firsts) = sweep(|x| {
        let xf = f64::from(f32::from_bits(x));
        let arg = (-0.5 * xf * xf).to_bits();
        let a = exp_f64_bits::<Native>(arg);
        let b = f64::from_bits(arg).exp().to_bits();
        // f64 のまま 1 ulp 以内なら一致扱い（最終の f32 丸めで一致するかは G1 本体が見る）。
        a == b || a.abs_diff(b) <= 1 || (f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan())
    });
    report("exp64 within 1ulp (diagnostic)", bad, &firsts);
}
