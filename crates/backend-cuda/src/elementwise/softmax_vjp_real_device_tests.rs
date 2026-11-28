//! `softmax_vjp.rs::CudaSoftmaxVjp` の実機検証（イシュー #4578）。`softmax_vjp.rs` 末尾から
//! `#[cfg(test)] #[path]` で登録する（`CudaSoftmaxVjp` が非公開のため `tests/` から到達できない。
//! `pooling_real_device_tests.rs` と同じ配置理由）。
//!
//! 比較先は CPU 核 `fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows`。受入基準は
//! **bit 完全一致**（NaN はクラス一致）。一致しない場合は実測を記録したうえで REQ-2 統一複合判定へ
//! 切り替える（定数・判定式は変えない）。
//!
//! 実行コマンド（CUDA 実機。`--ignored` のみ）:
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --lib \
//!     elementwise::softmax_vjp::real_device_tests -- --ignored --nocapture
//! ```
//!
//! 属性なしの [`softmax_vjp_smoke_environment_adaptive`] は CUDA 非搭載の CI でも実行され、
//! 初期化が `Err` なら skip して panic しないことだけを確かめる。

use super::{CudaSoftmaxVjp, plan_softmax_vjp};
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::memory::{CudaArg, CudaArgMut, readback};
use bench_harness::rng::Xorshift64Star;
use fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows;

fn print_fold_bits(label: &str, data: &[f32]) {
    let mut acc: u64 = 0xcbf29ce484222325;
    for &v in data {
        acc ^= v.to_bits() as u64;
        acc = acc.wrapping_mul(0x100000001b3);
    }
    println!("{label}.fold_bits={acc:#018x}");
}

fn assert_bits_eq(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: 要素数が一致しない");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a.is_nan() || e.is_nan() {
            assert!(
                a.is_nan() && e.is_nan(),
                "{label}: 要素 {i} が NaN クラス一致しない（actual={a}, expected={e}）"
            );
        } else {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}: 要素 {i} が bit 一致しない（actual={a:?}, expected={e:?}）"
            );
        }
    }
}

fn setup() -> (CudaDevice, CudaSoftmaxVjp) {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let k = CudaSoftmaxVjp::new(&device).expect("CudaSoftmaxVjp::new");
    (device, k)
}

fn random_pair(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    (rng.fill_vec(n), rng.fill_vec(n))
}

/// デバイスで 1 回実行して読み戻す（全体バッファ）。
fn run_on_device(
    device: &CudaDevice,
    k: &CudaSoftmaxVjp,
    y: &[f32],
    g: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let stream = device.stream();
    let y_dev = stream.clone_htod(y).expect("htod y");
    let g_dev = stream.clone_htod(g).expect("htod g");
    let mut dx_dev = stream.alloc_zeros::<f32>(rows * cols).expect("alloc dx");
    let plan = plan_softmax_vjp(rows, cols).expect("plan");
    k.launch_device_f32(
        &CudaArg::Slice(&y_dev),
        &CudaArg::Slice(&g_dev),
        &mut CudaArgMut::SliceMut(&mut dx_dev),
        plan,
    )
    .expect("launch");
    stream.synchronize().expect("sync");
    readback::<f32, _>(stream, &dx_dev).expect("readback")
}

fn check_case(label: &str, rows: usize, cols: usize, y: &[f32], g: &[f32], shape: &[usize]) {
    let (device, k) = setup();
    let actual = run_on_device(&device, &k, y, g, rows, cols);
    let expected = softmax_vjp_rows(y, g, shape, shape.len() - 1);
    assert_bits_eq(label, &actual, &expected);
    // 同じ入力で 2 回実行して決定性を確かめる。
    let again = run_on_device(&device, &k, y, g, rows, cols);
    assert_bits_eq(&format!("{label}.rerun"), &again, &actual);
    print_fold_bits(label, &actual);
}

#[test]
fn softmax_vjp_smoke_environment_adaptive() {
    match CudaDevice::new(0) {
        Err(_) => println!("softmax_vjp_smoke_environment_adaptive: CUDA unavailable, skipping"),
        Ok(device) => match CudaSoftmaxVjp::new(&device) {
            Err(_) => println!(
                "softmax_vjp_smoke_environment_adaptive: CudaSoftmaxVjp::new unavailable, skipping"
            ),
            Ok(k) => {
                let y = [0.25f32, 0.75];
                let g = [1.0f32, 2.0];
                let out = run_on_device(&device, &k, &y, &g, 1, 2);
                let expected = softmax_vjp_rows(&y, &g, &[1, 2], 1);
                assert_bits_eq("smoke", &out, &expected);
            }
        },
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn softmax_vjp_matches_cpu_core_on_general_shapes() {
    for (rows, cols, seed) in [
        (1usize, 1usize, 11u64),
        (3, 7, 12),
        (257, 33, 13),
        (513, 17, 14),
        (1, 4096, 15),
    ] {
        let (y, g) = random_pair(seed, rows * cols);
        check_case(
            &format!("softmax_vjp_{rows}x{cols}"),
            rows,
            cols,
            &y,
            &g,
            &[rows, cols],
        );
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn softmax_vjp_matches_cpu_core_in_mha_layout() {
    let (b, h, l) = (2usize, 4usize, 33usize);
    let (y, g) = random_pair(21, b * h * l * l);
    check_case("softmax_vjp_mha", b * h * l, l, &y, &g, &[b, h, l, l]);
}

#[test]
#[ignore = "CUDA 実機必須"]
fn softmax_vjp_matches_cpu_core_on_special_values() {
    let (rows, cols) = (6usize, 5usize);
    let mut y = vec![0.2f32; rows * cols];
    let mut g = vec![0.5f32; rows * cols];
    y[0] = f32::NAN;
    g[cols + 1] = f32::INFINITY;
    y[2 * cols + 2] = f32::NEG_INFINITY;
    y[3 * cols] = -0.0;
    g[3 * cols + 1] = -0.0;
    y[4 * cols] = 1e-40;
    g[4 * cols] = 1e-40;
    for j in 0..cols {
        g[5 * cols + j] = if j % 2 == 0 { 3e38 } else { -3e38 };
    }
    check_case("softmax_vjp_special", rows, cols, &y, &g, &[rows, cols]);
}

/// 非 0 offset の部分ビュー（入出力とも `View`）で、範囲外へ書かないこと。
#[test]
#[ignore = "CUDA 実機必須"]
fn softmax_vjp_partial_views_with_offset() {
    let (device, k) = setup();
    let stream = device.stream();
    let (rows, cols, pad) = (5usize, 9usize, 7usize);
    let n = rows * cols;
    let (y, g) = random_pair(31, n);
    let mut y_full = vec![9.0f32; pad];
    y_full.extend_from_slice(&y);
    y_full.extend(std::iter::repeat_n(9.0, pad));
    let mut g_full = vec![8.0f32; pad];
    g_full.extend_from_slice(&g);
    g_full.extend(std::iter::repeat_n(8.0, pad));
    let y_dev = stream.clone_htod(&y_full).unwrap();
    let g_dev = stream.clone_htod(&g_full).unwrap();
    let sentinel = vec![-7.0f32; n + 2 * pad];
    let mut dx_dev = stream.clone_htod(&sentinel).unwrap();
    let plan = plan_softmax_vjp(rows, cols).unwrap();
    {
        k.launch_device_f32(
            &CudaArg::View(y_dev.slice(pad..pad + n)),
            &CudaArg::View(g_dev.slice(pad..pad + n)),
            &mut CudaArgMut::View(dx_dev.slice_mut(pad..pad + n)),
            plan,
        )
        .expect("launch");
    }
    stream.synchronize().unwrap();
    let out = readback::<f32, _>(stream, &dx_dev).unwrap();
    let expected = softmax_vjp_rows(&y, &g, &[rows, cols], 1);
    assert_bits_eq("views.body", &out[pad..pad + n], &expected);
    assert!(out[..pad].iter().all(|&v| v == -7.0), "前方が書き換わった");
    assert!(
        out[pad + n..].iter().all(|&v| v == -7.0),
        "後方が書き換わった"
    );
}

/// 長さが食い違う出力は起動前に拒否され、出力は書き換わらない。
#[test]
#[ignore = "CUDA 実機必須"]
fn softmax_vjp_rejects_length_mismatch_without_writing() {
    let (device, k) = setup();
    let stream = device.stream();
    let (rows, cols) = (3usize, 4usize);
    let n = rows * cols;
    let (y, g) = random_pair(41, n);
    let y_dev = stream.clone_htod(&y).unwrap();
    let g_dev = stream.clone_htod(&g).unwrap();
    let plan = plan_softmax_vjp(rows, cols).unwrap();
    for bad_len in [n - 1, n + 1] {
        let mut dx_dev = stream.clone_htod(&vec![-7.0f32; bad_len]).unwrap();
        let r = k.launch_device_f32(
            &CudaArg::Slice(&y_dev),
            &CudaArg::Slice(&g_dev),
            &mut CudaArgMut::SliceMut(&mut dx_dev),
            plan,
        );
        assert!(matches!(r, Err(CudaError::InvalidElementwiseShape { .. })));
        stream.synchronize().unwrap();
        let out = readback::<f32, _>(stream, &dx_dev).unwrap();
        assert!(out.iter().all(|&v| v == -7.0), "出力が書き換わった");
    }
}
