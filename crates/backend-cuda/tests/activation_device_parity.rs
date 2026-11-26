//! イシュー #4371: `CudaBackendOps` の常駐チェーン活性化部品 4 入口
//! （`activation_forward_device_tracked`／`..._backward_device_tracked`／`..._into_tracked` 2 本。
//! Sigmoid・Tanh・Gelu。#4372 で Gelu を追加。Gelu の backward の `src` は前活性値）の実機 parity（`#[ignore]` 分離。CUDA 実機必須）。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §10 の #4371 記録。
//!
//! 判定:
//! - CPU 部品（`CpuBackendOps` の同名フック。Tape 参照と式が同一）との **REQ-2 統一複合判定**
//!   （`fandhe_ai_backend_cpu::parity::compare` の `passes()`。tolerance は変更しない）。forward は
//!   CUDA の `expf`／`tanhf` とホスト libm の最終桁差があり得るため bit 一致を前提にしない
//!   （bit 不一致の件数・最大差は `--nocapture` で出力し、決定記録へ実測として記録する）。
//! - backward は forward の出力値 `v` を与えて `factor` を f32 で確定してから 1 回だけ掛ける契約で、
//!   同じ入力なら CPU 部品と **bit 一致**する（`__fmul_rn`／`__fsub_rn` で FMA 縮約を防いでいる）。
//!   forward と異なり、Sigmoid／Tanh の backward の合格条件は REQ-2 判定に加えて **bit 一致そのもの**
//!   （`assert_bits_eq`。不一致は件数を出力したうえで失敗にする）。Gelu の backward も同じ
//!   （RTX 3060 で 0/33000 の bit 一致を実測済み。GB10 は未実測）。判定の切り替えは構成ごとで、機材を問わない
//!   （不一致を記録した構成は REQ-2、記録していない構成は bit 一致が既定。#4369・#4371 と同じ。
//!   `docs/train-step-resident-parts-design.md` §4。tolerance は変えない）。
//! - 確保版と `_into` 版は同じカーネルなので bit 一致。`_into` 先の既存値（NaN）は結果へ影響しない。
//! - 非有限入力（NaN・±inf）は CPU 部品とクラス一致（NaN は NaN、inf は同値）。
//! - `None`／`Relu` は書き込み前に `Unsupported`。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test activation_device_parity -- --ignored --nocapture --test-threads=1
//! ```

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::parity::compare;
use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, DeviceBuffer, DeviceMatrixLayout, DispatchFailureCell,
    Tensor,
};

/// 形状 `(rows, cols)`。256 のブロック境界の前後・1 要素・転置読みで行と列が異なる形を含める。
const SHAPES: [(usize, usize); 8] = [
    (1, 1),
    (1, 7),
    (3, 5),
    (16, 16),
    (17, 15),
    (64, 4),
    (255, 3),
    (257, 10),
];

const ACTS: [Activation; 3] = [Activation::Sigmoid, Activation::Tanh, Activation::Gelu];

fn pattern(n: usize, salt: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + salt * 17) % 97) as f32 - 48.0) * scale)
        .collect()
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

/// バッファ全体の view（offset 0・バッファ自身の形）。
fn view(buf: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(buf, 0, buf.shape()).expect("view")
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

/// bit 一致（NaN は両方 NaN ならクラス一致）。
fn same(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// 要素ごとの bit 一致（`same`。`assert_eq!` の `==` は +0.0 と -0.0 を区別しない）。
fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same(*x, *y), "{what}: idx {i}: {x:?} vs {y:?}");
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn forward_matches_cpu_part_under_req2_judgement() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    for act in ACTS {
        let (mut bits, mut total) = (0usize, 0usize);
        for (r, c) in SHAPES {
            let x = pattern(r * c, 1, 0.37);
            let (xc, xh) = (upload_cuda(&cu, &x, &[r, c]), upload_cpu(&cpu, &x, &[r, c]));
            let want = download(
                &cpu,
                &cpu.activation_forward_device_tracked(act, view(&xh), &token)
                    .expect("cpu fwd"),
            );
            let got_buf = cu
                .activation_forward_device_tracked(act, view(&xc), &token)
                .expect("cuda fwd");
            assert_eq!(got_buf.shape(), &[r, c], "{act:?} {r}x{c}: shape");
            let got = download(&cu, &got_buf);
            let report = compare(&got, &want).expect("compare");
            let (bm, ma) = bit_mismatches(&got, &want);
            println!(
                "[act fwd {act:?}] {r}x{c}: bit_mismatch={bm}/{} max_abs={ma:e} req2_fail={}",
                got.len(),
                report.fail_count
            );
            assert!(report.passes(), "{act:?} {r}x{c}: forward REQ-2 判定 FAIL");
            bits += bm;
            total += got.len();

            // `_into`: 既存値（NaN）を上書きし、確保版と bit 一致する。
            let mut out = upload_cuda(&cu, &vec![f32::NAN; r * c], &[r, c]);
            cu.activation_forward_device_into_tracked(act, view(&xc), &mut out, &token)
                .expect("cuda fwd into");
            assert_bits_eq(
                &download(&cu, &out),
                &got,
                &format!("{act:?} {r}x{c}: into == alloc"),
            );
        }
        println!("[act fwd {act:?}] total bit_mismatch={bits}/{total}");
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn backward_matches_cpu_part_for_both_g_layouts() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    for act in ACTS {
        let (mut bits, mut total) = (0usize, 0usize);
        for (r, c) in SHAPES {
            // v は forward の出力値（Sigmoid は (0,1)、Tanh は (-1,1)）を模した値。
            // 規則的な値に加え、仮数の全桁が埋まる値（`1 - v*v`／`v*(1-v)` が FMA 縮約されると
            // 丸め結果が変わる入力）も使う。
            let full_mantissa: Vec<f32> = (0..r * c)
                .map(|i| {
                    let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(12_345);
                    ((h >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
                })
                .collect();
            // Gelu の前活性値を想定した広い範囲（約 ±5.8・±6）も加える（Sigmoid／Tanh でも同じ式で比べる）。
            let wide: Vec<f32> = full_mantissa.iter().map(|x| x * 6.0).collect();
            for v in [
                pattern(r * c, 2, 0.0103),
                full_mantissa,
                pattern(r * c, 5, 0.12),
                wide,
            ] {
                for layout in [DeviceMatrixLayout::RowMajor, DeviceMatrixLayout::Transposed] {
                    let g_shape = match layout {
                        DeviceMatrixLayout::Transposed => [c, r],
                        _ => [r, c],
                    };
                    let g = pattern(r * c, 3, 0.29);
                    let (gc, vc) = (
                        upload_cuda(&cu, &g, &g_shape),
                        upload_cuda(&cu, &v, &[r, c]),
                    );
                    let (gh, vh) = (
                        upload_cpu(&cpu, &g, &g_shape),
                        upload_cpu(&cpu, &v, &[r, c]),
                    );
                    let want = download(
                        &cpu,
                        &cpu.activation_backward_device_tracked(
                            act,
                            view(&gh),
                            layout,
                            view(&vh),
                            &token,
                        )
                        .expect("cpu bwd"),
                    );
                    let got_buf = cu
                        .activation_backward_device_tracked(
                            act,
                            view(&gc),
                            layout,
                            view(&vc),
                            &token,
                        )
                        .expect("cuda bwd");
                    assert_eq!(
                        got_buf.shape(),
                        &[r, c],
                        "{act:?} {layout:?} {r}x{c}: shape"
                    );
                    let got = download(&cu, &got_buf);
                    let report = compare(&got, &want).expect("compare");
                    let (bm, ma) = bit_mismatches(&got, &want);
                    println!(
                        "[act bwd {act:?} {layout:?}] {r}x{c}: bit_mismatch={bm}/{} max_abs={ma:e} \
                     req2_fail={}",
                        got.len(),
                        report.fail_count
                    );
                    assert!(
                        report.passes(),
                        "{act:?} {layout:?} {r}x{c}: backward REQ-2 判定 FAIL"
                    );
                    // backward は `g * factor(v)` の丸め順序まで CPU 部品と bit 一致する契約（Gelu も含む）。
                    // Gelu は RTX 3060（sm_86）で全 8 形状・g の 2 レイアウト・33000 要素が bit 一致と実測済み
                    // （`docs/compat-gpu-fit-entry-decision.md` の #4372 実測記録）。GB10 は未実測のため、
                    // そこで不一致が出た場合は件数・デバイス・入力条件を実測として決定記録へ残してから、
                    // その構成だけ REQ-2 統一複合判定に戻す（tolerance は変更しない）。
                    assert_bits_eq(
                        &got,
                        &want,
                        &format!("{act:?} {layout:?} {r}x{c}: cuda == cpu bits"),
                    );
                    bits += bm;
                    total += got.len();

                    let mut out = upload_cuda(&cu, &vec![f32::NAN; r * c], &[r, c]);
                    cu.activation_backward_device_into_tracked(
                        act,
                        view(&gc),
                        layout,
                        view(&vc),
                        &mut out,
                        &token,
                    )
                    .expect("cuda bwd into");
                    assert_bits_eq(
                        &download(&cu, &out),
                        &got,
                        &format!("{act:?} {layout:?} {r}x{c}: into == alloc"),
                    );
                }
            }
        }
        println!("[act bwd {act:?}] total bit_mismatch={bits}/{total}");
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn non_finite_inputs_keep_the_cpu_class() {
    let cu = cuda();
    let cpu = CpuBackendOps::new();
    let token = DispatchFailureCell::default();
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-40,
        -1e-40,
        88.0,
        -104.0,
        30.0,
        -30.0,
    ];
    let n = specials.len();
    for act in ACTS {
        let (xc, xh) = (
            upload_cuda(&cu, &specials, &[1, n]),
            upload_cpu(&cpu, &specials, &[1, n]),
        );
        let got = download(
            &cu,
            &cu.activation_forward_device_tracked(act, view(&xc), &token)
                .expect("cuda fwd"),
        );
        let want = download(
            &cpu,
            &cpu.activation_forward_device_tracked(act, view(&xh), &token)
                .expect("cpu fwd"),
        );
        for (i, (&a, &e)) in got.iter().zip(&want).enumerate() {
            if e.is_nan() || e.is_infinite() {
                assert!(same(a, e), "{act:?} fwd idx {i}: {a} vs {e}");
            } else {
                // 有限値は REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）。
                assert!(
                    compare(&[a], &[e]).expect("compare").passes(),
                    "{act:?} fwd idx {i} ({}): {a} vs {e}",
                    specials[i]
                );
            }
        }

        // backward: g・v に非有限を混ぜる。積は IEEE の同じ演算なので CPU 部品と bit 一致（NaN はクラス一致）。
        let g = [
            f32::NAN,
            1.0,
            f32::INFINITY,
            -2.0,
            0.5,
            f32::NEG_INFINITY,
            3.0,
            -0.0,
            7.0,
            1e30,
            -1e30,
        ];
        let v = [
            0.5,
            f32::NAN,
            0.25,
            f32::INFINITY,
            0.0,
            1.0,
            -1.0,
            0.5,
            f32::NEG_INFINITY,
            0.75,
            -0.75,
        ];
        let (gc, vc) = (upload_cuda(&cu, &g, &[1, n]), upload_cuda(&cu, &v, &[1, n]));
        let (gh, vh) = (upload_cpu(&cpu, &g, &[1, n]), upload_cpu(&cpu, &v, &[1, n]));
        let got = download(
            &cu,
            &cu.activation_backward_device_tracked(
                act,
                view(&gc),
                DeviceMatrixLayout::RowMajor,
                view(&vc),
                &token,
            )
            .expect("cuda bwd"),
        );
        let want = download(
            &cpu,
            &cpu.activation_backward_device_tracked(
                act,
                view(&gh),
                DeviceMatrixLayout::RowMajor,
                view(&vh),
                &token,
            )
            .expect("cpu bwd"),
        );
        for (i, (&a, &e)) in got.iter().zip(&want).enumerate() {
            assert!(same(a, e), "{act:?} bwd idx {i}: {a} vs {e}");
        }
    }
}

#[test]
#[ignore = "CUDA 実機必須"]
fn unsupported_kinds_and_bad_shapes_are_rejected_before_writing() {
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let x = upload_cuda(&cu, &[0.5; 6], &[2, 3]);
    for act in [Activation::None, Activation::Relu] {
        let err = cu
            .activation_forward_device_tracked(act, view(&x), &token)
            .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        let err = cu
            .activation_backward_device_tracked(
                act,
                view(&x),
                DeviceMatrixLayout::RowMajor,
                view(&x),
                &token,
            )
            .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
    }
    // v の形が g の論理形と合わない。
    let v = upload_cuda(&cu, &[0.5; 6], &[3, 2]);
    let err = cu
        .activation_backward_device_tracked(
            Activation::Tanh,
            view(&x),
            DeviceMatrixLayout::RowMajor,
            view(&v),
            &token,
        )
        .unwrap_err();
    assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
    // `_into` の出力形が合わない。
    let mut bad = upload_cuda(&cu, &[0.0; 6], &[3, 2]);
    let err = cu
        .activation_forward_device_into_tracked(Activation::Sigmoid, view(&x), &mut bad, &token)
        .unwrap_err();
    assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
    assert_eq!(
        download(&cu, &bad),
        vec![0.0; 6],
        "形状不一致 fwd into が出力を書いた"
    );

    // 書き込み前拒否: `_into_tracked` が拒否した後、出力の番兵値が全要素で不変であること。
    const SENTINEL: f32 = 123.5;
    for act in [Activation::None, Activation::Relu] {
        let mut out = upload_cuda(&cu, &[SENTINEL; 6], &[2, 3]);
        let err = cu
            .activation_forward_device_into_tracked(act, view(&x), &mut out, &token)
            .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        assert_eq!(
            download(&cu, &out),
            vec![SENTINEL; 6],
            "{act:?} fwd into が出力を書いた"
        );

        let mut out = upload_cuda(&cu, &[SENTINEL; 6], &[2, 3]);
        let err = cu
            .activation_backward_device_into_tracked(
                act,
                view(&x),
                DeviceMatrixLayout::RowMajor,
                view(&x),
                &mut out,
                &token,
            )
            .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        assert_eq!(
            download(&cu, &out),
            vec![SENTINEL; 6],
            "{act:?} bwd into が出力を書いた"
        );
    }
    // backward `_into` の v 形状不一致・出力形状不一致。
    let mut out = upload_cuda(&cu, &[SENTINEL; 6], &[2, 3]);
    let err = cu
        .activation_backward_device_into_tracked(
            Activation::Tanh,
            view(&x),
            DeviceMatrixLayout::RowMajor,
            view(&v),
            &mut out,
            &token,
        )
        .unwrap_err();
    assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
    assert_eq!(
        download(&cu, &out),
        vec![SENTINEL; 6],
        "v 形状不一致 bwd into が出力を書いた"
    );
    let mut out = upload_cuda(&cu, &[SENTINEL; 6], &[3, 2]);
    let err = cu
        .activation_backward_device_into_tracked(
            Activation::Tanh,
            view(&x),
            DeviceMatrixLayout::RowMajor,
            view(&x),
            &mut out,
            &token,
        )
        .unwrap_err();
    assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
    assert_eq!(
        download(&cu, &out),
        vec![SENTINEL; 6],
        "出力形状不一致 bwd into が出力を書いた"
    );
}

/// イシュー #4372: Gelu の forward 部品は、CUDA 上の Tape 経路（`scalar_unary(ScalarUnaryOp::Gelu)` の
/// NVRTC カーネル）と同じ式・同じ評価順で、**bit 一致**する。CPU 部品（ホスト `f64` の Abramowitz–Stegun
/// 近似）との差は `forward_matches_cpu_part_under_req2_judgement` が REQ-2 判定で扱う（`erff` との差のため
/// bit 一致は前提にしない）。両者を別軸として検査する。
#[test]
#[ignore = "CUDA 実機必須"]
fn gelu_forward_matches_cuda_scalar_unary_kernel_bits() {
    use fandhe_ai_tensor_core::scalar_op::ScalarUnaryOp;
    let cu = cuda();
    let token = DispatchFailureCell::default();
    for (r, c) in SHAPES {
        let wide: Vec<f32> = (0..r * c)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(12_345);
                (((h >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 6.0
            })
            .collect();
        for x in [pattern(r * c, 1, 0.37), wide] {
            let xc = upload_cuda(&cu, &x, &[r, c]);
            let got = download(
                &cu,
                &cu.activation_forward_device_tracked(Activation::Gelu, view(&xc), &token)
                    .expect("cuda gelu fwd"),
            );
            let tape = cu
                .scalar_unary(ScalarUnaryOp::Gelu, &tensor(&x, &[r, c]))
                .expect("cuda scalar_unary gelu");
            let want = tape.as_slice().expect("contiguous").to_vec();
            let (bm, ma) = bit_mismatches(&got, &want);
            println!(
                "[gelu fwd vs scalar_unary] {r}x{c}: bit_mismatch={bm}/{} max_abs={ma:e}",
                got.len()
            );
            assert_bits_eq(&got, &want, &format!("gelu {r}x{c}: chain == scalar_unary"));
        }
    }
}

/// イシュー #4372: Gelu の forward 部品の境界値（±0・非正規化数・±inf・NaN）も、同一デバイスの
/// `scalar_unary(ScalarUnaryOp::Gelu)` と bit 一致する（NaN はクラス一致。`assert_bits_eq` が `same` で判定）。
#[test]
#[ignore = "CUDA 実機必須"]
fn gelu_forward_boundary_values_match_cuda_scalar_unary_kernel_bits() {
    use fandhe_ai_tensor_core::scalar_op::ScalarUnaryOp;
    let cu = cuda();
    let token = DispatchFailureCell::default();
    let x: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN,
    ];
    let n = x.len();
    let xc = upload_cuda(&cu, &x, &[1, n]);
    let got = download(
        &cu,
        &cu.activation_forward_device_tracked(Activation::Gelu, view(&xc), &token)
            .expect("cuda gelu fwd"),
    );
    let tape = cu
        .scalar_unary(ScalarUnaryOp::Gelu, &tensor(&x, &[1, n]))
        .expect("cuda scalar_unary gelu");
    let want = tape.as_slice().expect("contiguous").to_vec();
    assert_bits_eq(&got, &want, "gelu boundary: chain == scalar_unary");
}
