//! イシュー #4364: `CudaBackendOps` の CrossEntropy（mean）デバイス版 4 入口
//! （`cross_entropy_loss_device_tracked`／`..._backward_device_tracked`／`..._into_tracked` 2 本）の
//! 実機 parity（`#[ignore]` 分離。CUDA 実機必須）。決定記録 `docs/compat-gpu-fit-entry-decision.md` §10。
//!
//! 判定:
//! - CPU 部品（`CpuBackendOps` の同名フック。Tape 参照と演算順が同一）との **REQ-2 統一複合判定**
//!   （`fandhe_ai_backend_cpu::parity::compare` の `passes()`。tolerance は変更しない）。
//! - bit 不一致の件数・最大差は `--nocapture` で出力する（成否は決定記録へ実測として記録する。
//!   bit 一致は ホスト libm と CUDA `expf`／`logf` の一致しだいで、成立を前提にしない）。
//! - 確保版と `_into` 版は同じカーネルなので bit 一致。`_into` 先の既存値は結果へ影響しない。
//! - 不正 target（-1・C・0.5・NaN・inf）は forward が NaN、backward は該当行だけ全要素 NaN。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test cross_entropy_device_parity -- --ignored --nocapture --test-threads=1
//! ```

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::parity::compare;
use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::{BackendOps, DeviceBuffer, DispatchFailureCell, Tensor};

/// 形状 `(m, C)`。m はチャンク境界（256）の前後、C は 1・2・10・1000 を含める。
const SHAPES: [(usize, usize); 12] = [
    (1, 10),
    (1, 1),
    (64, 10),
    (255, 2),
    (256, 10),
    (257, 10),
    (256, 1000),
    (257, 1000),
    (1025, 10),
    (1025, 1),
    (64, 1000),
    (512, 2),
];

fn logits_pattern(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + salt * 17) % 97) as f32 - 48.0) * 0.11)
        .collect()
}

fn targets_pattern(m: usize, c: usize) -> Vec<f32> {
    (0..m).map(|i| ((i * 7 + 3) % c) as f32).collect()
}

fn cuda() -> CudaBackendOps {
    let device =
        CudaDevice::new(0).expect("CUDA device 0 must be available on ignored test runner");
    CudaBackendOps::new(device.ordinal())
}

fn tensor(data: &[f32], shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data.to_vec(), shape).expect("tensor")
}

fn upload_cuda(ops: &CudaBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&tensor(data, shape))
        .expect("upload")
}

fn upload_cpu(ops: &CpuBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("cpu memory_ops")
        .upload(&tensor(data, shape))
        .expect("cpu upload")
}

fn download(ops: &impl BackendOps, buf: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .download(buf)
        .expect("download")
        .as_slice()
        .expect("contiguous")
        .to_vec()
}

fn bit_mismatches(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut n = 0;
    let mut max_abs = 0f32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()) {
            n += 1;
            max_abs = max_abs.max((x - y).abs());
        }
    }
    (n, max_abs)
}

/// NaN は NaN クラス、非有限は同値、有限は bit 一致で比べる（NaN の payload は比べない）。
fn assert_same_class(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: len");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{what} idx {i}: expected NaN, got {a}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{what} idx {i}: {a} vs {e}");
        }
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn forward_and_backward_match_cpu_parts_under_req2_judgement() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    let (mut total_bit_mismatch, mut total_elems) = (0usize, 0usize);
    for (m, c) in SHAPES {
        let x = logits_pattern(m * c, 1);
        let t = targets_pattern(m, c);
        let scale = 1.0 / m as f32;
        let (xc, tc) = (upload_cuda(&cu, &x, &[m, c]), upload_cuda(&cu, &t, &[m]));
        let (xh, th) = (upload_cpu(&cpu, &x, &[m, c]), upload_cpu(&cpu, &t, &[m]));
        let what = format!("m={m} C={c}");

        let want = download(
            &cpu,
            &cpu.cross_entropy_loss_device_tracked(&xh, &th, &token)
                .expect("cpu loss"),
        );
        let got_buf = cu
            .cross_entropy_loss_device_tracked(&xc, &tc, &token)
            .expect("cuda loss");
        assert_eq!(got_buf.shape(), &[] as &[usize], "{what}: shape");
        let got = download(&cu, &got_buf);
        let report = compare(&got, &want).expect("compare");
        let (bm, ma) = bit_mismatches(&got, &want);
        println!(
            "[CE fwd] {what}: cuda={} cpu={} bit_mismatch={bm}/1 max_abs={ma:e} req2_fail={}",
            got[0], want[0], report.fail_count
        );
        assert!(report.passes(), "{what}: forward REQ-2 判定 FAIL");
        total_bit_mismatch += bm;
        total_elems += 1;

        let want_d = download(
            &cpu,
            &cpu.cross_entropy_loss_backward_device_tracked(&xh, &th, scale, &token)
                .expect("cpu backward"),
        );
        let got_d = download(
            &cu,
            &cu.cross_entropy_loss_backward_device_tracked(&xc, &tc, scale, &token)
                .expect("cuda backward"),
        );
        let report = compare(&got_d, &want_d).expect("compare");
        let (bm, ma) = bit_mismatches(&got_d, &want_d);
        println!(
            "[CE bwd] {what}: bit_mismatch={bm}/{} max_abs={ma:e} req2_fail={}",
            got_d.len(),
            report.fail_count
        );
        assert!(report.passes(), "{what}: backward REQ-2 判定 FAIL");
        total_bit_mismatch += bm;
        total_elems += got_d.len();
    }
    println!("[CE total] bit_mismatch={total_bit_mismatch}/{total_elems}");
}

#[test]
#[ignore = "CUDA 実機必須"]
fn into_variants_are_bit_identical_and_ignore_prior_contents() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    for (m, c) in [(1usize, 10usize), (257, 10), (64, 1000)] {
        let x = logits_pattern(m * c, 2);
        let t = targets_pattern(m, c);
        let (xc, tc) = (upload_cuda(&cu, &x, &[m, c]), upload_cuda(&cu, &t, &[m]));
        let want = download(
            &cu,
            &cu.cross_entropy_loss_device_tracked(&xc, &tc, &token)
                .expect("alloc loss"),
        );
        let mut out = upload_cuda(&cu, &[f32::NAN], &[]);
        cu.cross_entropy_loss_device_into_tracked(&xc, &tc, &mut out, &token)
            .expect("into loss");
        assert_same_class(&download(&cu, &out), &want, &format!("loss into {m}x{c}"));

        let want_d = download(
            &cu,
            &cu.cross_entropy_loss_backward_device_tracked(&xc, &tc, 0.5, &token)
                .expect("alloc bwd"),
        );
        let mut dout = upload_cuda(&cu, &vec![f32::NAN; m * c], &[m, c]);
        cu.cross_entropy_loss_backward_device_into_tracked(&xc, &tc, 0.5, &mut dout, &token)
            .expect("into bwd");
        assert_same_class(&download(&cu, &dout), &want_d, &format!("bwd into {m}x{c}"));
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn non_finite_logits_match_cpu_class() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    let (m, c) = (4usize, 5usize);
    for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = logits_pattern(m * c, 3);
        x[7] = special;
        let t = targets_pattern(m, c);
        let (xc, tc) = (upload_cuda(&cu, &x, &[m, c]), upload_cuda(&cu, &t, &[m]));
        let (xh, th) = (upload_cpu(&cpu, &x, &[m, c]), upload_cpu(&cpu, &t, &[m]));
        let want = download(
            &cpu,
            &cpu.cross_entropy_loss_device_tracked(&xh, &th, &token)
                .expect("cpu"),
        );
        let got = download(
            &cu,
            &cu.cross_entropy_loss_device_tracked(&xc, &tc, &token)
                .expect("cuda"),
        );
        // 非有限入力は NaN／inf のクラス一致で見る（有限値の bit は要求しない）。
        assert_eq!(got[0].is_nan(), want[0].is_nan(), "{special}: NaN class");
        assert_eq!(got[0].is_finite(), want[0].is_finite(), "{special}: finite");
    }
}

/// 非有限値を行の正解クラス位置へ置き、forward は無限大の符号まで、独立 backward カーネルは
/// 要素ごとに（NaN は NaN、無限大は符号一致、有限値は REQ-2 統一複合判定）CPU 参照と比べる。
/// 上のテストの `x[7]` は行 1 のクラス 2（正解は 0）で、正解クラスの `-inf` で loss が `+inf`
/// になる経路を踏まないため、正解位置を `targets_pattern` から算出して置く。
#[test]
#[ignore = "CUDA 実機必須"]
fn non_finite_target_class_logits_match_cpu_elementwise() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    let (m, c) = (4usize, 5usize);
    let t = targets_pattern(m, c);
    for special in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        for row in 0..m {
            let mut x = logits_pattern(m * c, 3);
            x[row * c + t[row] as usize] = special;
            let (xc, tc) = (upload_cuda(&cu, &x, &[m, c]), upload_cuda(&cu, &t, &[m]));
            let (xh, th) = (upload_cpu(&cpu, &x, &[m, c]), upload_cpu(&cpu, &t, &[m]));
            let what = format!("{special} at target of row {row}");
            let want = download(
                &cpu,
                &cpu.cross_entropy_loss_device_tracked(&xh, &th, &token)
                    .expect("cpu fwd"),
            );
            let got = download(
                &cu,
                &cu.cross_entropy_loss_device_tracked(&xc, &tc, &token)
                    .expect("cuda fwd"),
            );
            assert_eq!(got[0].is_nan(), want[0].is_nan(), "{what}: fwd NaN class");
            if !want[0].is_nan() {
                assert_eq!(
                    got[0].is_infinite(),
                    want[0].is_infinite(),
                    "{what}: fwd inf"
                );
                if want[0].is_infinite() {
                    assert_eq!(
                        got[0].is_sign_positive(),
                        want[0].is_sign_positive(),
                        "{what}: fwd sign"
                    );
                }
            }
            let want_d = download(
                &cpu,
                &cpu.cross_entropy_loss_backward_device_tracked(&xh, &th, 0.5, &token)
                    .expect("cpu bwd"),
            );
            let got_d = download(
                &cu,
                &cu.cross_entropy_loss_backward_device_tracked(&xc, &tc, 0.5, &token)
                    .expect("cuda bwd"),
            );
            assert_eq!(got_d.len(), want_d.len(), "{what}: bwd len");
            for (i, (a, e)) in got_d.iter().zip(&want_d).enumerate() {
                if e.is_nan() {
                    assert!(a.is_nan(), "{what} bwd idx {i}: expected NaN, got {a}");
                } else if e.is_infinite() {
                    assert_eq!(a, e, "{what} bwd idx {i}: inf");
                } else {
                    assert!(
                        fandhe_ai_tensor_core::tolerance::composite_close_f32(*a, *e),
                        "{what} bwd idx {i}: {a} vs {e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn invalid_targets_yield_nan_without_out_of_range_access() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let (m, c) = (5usize, 4usize);
    let x = logits_pattern(m * c, 4);
    let good_t = targets_pattern(m, c);
    let xc = upload_cuda(&cu, &x, &[m, c]);
    let good = upload_cuda(&cu, &good_t, &[m]);
    let good_d = download(
        &cu,
        &cu.cross_entropy_loss_backward_device_tracked(&xc, &good, 1.0, &token)
            .expect("good bwd"),
    );
    for bad in [-1.0f32, c as f32, 0.5, f32::NAN, f32::INFINITY, 1.0e30] {
        let mut t = good_t.clone();
        t[2] = bad;
        let tc = upload_cuda(&cu, &t, &[m]);
        let loss = download(
            &cu,
            &cu.cross_entropy_loss_device_tracked(&xc, &tc, &token)
                .expect("loss"),
        );
        assert!(loss[0].is_nan(), "target {bad}: forward must be NaN");
        let d = download(
            &cu,
            &cu.cross_entropy_loss_backward_device_tracked(&xc, &tc, 1.0, &token)
                .expect("bwd"),
        );
        for s in 0..m {
            let row = &d[s * c..(s + 1) * c];
            if s == 2 {
                assert!(
                    row.iter().all(|v| v.is_nan()),
                    "target {bad}: row 2 all NaN"
                );
            } else {
                assert_same_class(
                    row,
                    &good_d[s * c..(s + 1) * c],
                    &format!("target {bad} row {s}"),
                );
            }
        }
    }
}

/// 有限 `scale` の境界値（負値・符号付きゼロ・最小の非正規化数・`f32::MAX`・`-f32::MAX`）を、
/// ゼロ logits で期待 bit が決まる入力（softmax は全要素 0.25 ちょうど・target 位置は -0.75）で
/// bit 比較する（確保版・`_into` 版。CPU 側 `ops_train_chain_parts.rs` の
/// `non_finite_scale_is_rejected_and_finite_extremes_compute` と同型。#4362・#4364 P2）。
///
/// 成立の見込み（未実測。決定記録 `docs/compat-gpu-fit-entry-decision.md` §10 の #4362 P2 を参照）:
/// NVRTC は `--ftz` を明示せず既定（`ftz=false`）のため非正規化数は保たれ、`0.25 * tiny` は
/// 最近接偶数丸めで +0、`-0.75 * tiny` は `-tiny` になり CPU と同じ。`expf(0) = 1` は厳密で
/// `1 / 4` は IEEE 除算（`prec-div` 既定）、`-= 1.0f` と `*= scale` は別文で積和は現れない。
#[test]
#[ignore = "CUDA 実機必須（未実測）"]
fn finite_extreme_scales_match_expected_bits() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let lg = upload_cuda(&cu, &[0.0; 8], &[2, 4]);
    let tg = upload_cuda(&cu, &[0.0, 1.0], &[2]);
    let tiny = f32::from_bits(1);
    // (scale, 非 target 位置の期待値, target 位置の期待値)。CPU テストと同じ表。
    let cases: [(f32, f32, f32); 6] = [
        (0.0, 0.0, -0.0),
        (-0.0, -0.0, 0.0),
        (f32::MAX, f32::MAX * 0.25, f32::MAX * -0.75),
        (tiny, 0.0, -tiny),
        (-0.5, -0.125, 0.375),
        (-f32::MAX, -f32::MAX * 0.25, f32::MAX * 0.75),
    ];
    for (scale, off, hit) in cases {
        let expect: Vec<f32> = (0..2)
            .flat_map(|row| (0..4).map(move |j| (row, j)))
            .map(|(row, j)| if j == row { hit } else { off })
            .collect();
        let alloc = cu
            .cross_entropy_loss_backward_device_tracked(&lg, &tg, scale, &token)
            .expect("alloc bwd");
        let mut out = upload_cuda(&cu, &[7.0; 8], &[2, 4]);
        cu.cross_entropy_loss_backward_device_into_tracked(&lg, &tg, scale, &mut out, &token)
            .expect("into bwd");
        for (name, got) in [
            ("alloc", download(&cu, &alloc)),
            ("into", download(&cu, &out)),
        ] {
            assert_eq!(got.len(), 8, "{name}");
            for (i, (u, v)) in got.iter().zip(&expect).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "{name} scale={scale} idx {i}: got={u} want={v}"
                );
            }
        }
    }
}
