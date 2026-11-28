//! `CudaBackendOps::conv2d_forward_device_tracked`（イシュー #4502。親 #4487）の実機必須テスト。
//! `linear_forward_device_real_device.rs` と同じ構成方針（`#[ignore]` 分離）。
//!
//! 比較先は同一 `CudaBackendOps` 上の Tape 参照（`autodiff::grad::conv2d_with_fallback` と同じ合成:
//! `im2col` → `gemm_batched`〈`w_mat [G, Cout_g, K_g]` × `col [N, G, K_g, P]`〉→ `[1, Cout, 1, 1]` へ
//! reshape した bias の `add` →（Relu のとき）`relu`）。判定は bit 一致（NaN のみクラス一致）。
//! **未検証**: 本テストは CI で実行しない。実機（GB10・RTX 3060）での結果は #4509 で記録する。
//! bit 不一致が出ても判定を緩めない（`BitOrComposite` への切り替えは実機で測ったうえで所有者が判断する）。
//! 精度は既定の FP32 strict で回す（TF32 系の opt-in は bit 一致の対象外）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test conv2d_forward_device_real_device -- --ignored --nocapture
//! ```

use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, BackendOps, Conv2dParams, DispatchFailureCell, Tensor};

fn xorshift_fill(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
        })
        .collect()
}

/// bit 一致（NaN のみクラス一致）。
fn assert_bits_or_nan(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let ok = if w.is_nan() {
            g.is_nan()
        } else {
            g.to_bits() == w.to_bits()
        };
        assert!(
            ok,
            "{what}: index {i}: got {g:?} ({:#x}) want {w:?} ({:#x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// 1 ケースの形状。
struct Case {
    name: &'static str,
    input: [usize; 4],
    cout: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
    bias: bool,
    relu: bool,
    /// 連結バッファで重みの前に置く要素数（重みの view の offset を 4 の倍数からずらす）。
    pre_pad: usize,
    /// 特殊値を入れるか。
    special: bool,
    /// 重みの整列（Pipeline の形状で offset が 4 の倍数でない）により、起動前に `Unsupported` で拒否される
    /// 構成か（重みのステージングは採らない。所有者決定 2026-11-28）。
    rejected: bool,
}

fn cases() -> Vec<Case> {
    let base = |name| Case {
        name,
        input: [2, 4, 5, 5],
        cout: 3,
        kernel: [2, 2],
        stride: [1, 1],
        pad: [0, 0],
        dil: [1, 1],
        groups: 1,
        bias: true,
        relu: true,
        pre_pad: 0,
        special: false,
        rejected: false,
    };
    vec![
        // Pipeline が選ばれる形状（K_g = 16・P = 16）。
        base("pipeline bias+relu"),
        Case {
            bias: false,
            relu: false,
            ..base("pipeline plain")
        },
        Case {
            bias: false,
            relu: true,
            ..base("pipeline relu only")
        },
        Case {
            bias: true,
            relu: false,
            ..base("pipeline bias only")
        },
        // bias なし・Pipeline の形状で重みの view の offset が 4 の倍数でない（起動前に `Unsupported`）。
        Case {
            pre_pad: 1,
            bias: false,
            rejected: true,
            ..base("pipeline misaligned offset 1")
        },
        Case {
            pre_pad: 3,
            bias: false,
            relu: false,
            rejected: true,
            ..base("pipeline misaligned offset 3")
        },
        // bias あり経路は重みを転置で写すので offset に依らない。
        Case {
            pre_pad: 2,
            ..base("pipeline misaligned offset 2 + bias")
        },
        // Classic になる形状（K_g = 27）。
        Case {
            input: [2, 3, 6, 6],
            kernel: [3, 3],
            ..base("classic bias+relu")
        },
        Case {
            input: [2, 3, 6, 6],
            kernel: [3, 3],
            bias: false,
            pre_pad: 1,
            ..base("classic misaligned")
        },
        // groups。
        Case {
            input: [2, 4, 6, 6],
            cout: 4,
            groups: 2,
            ..base("groups 2")
        },
        Case {
            input: [2, 4, 6, 6],
            cout: 4,
            groups: 4,
            kernel: [3, 3],
            pad: [1, 1],
            ..base("depthwise")
        },
        Case {
            input: [3, 4, 6, 6],
            cout: 6,
            groups: 2,
            bias: false,
            pre_pad: 1,
            ..base("groups 2 misaligned")
        },
        // その他の形状。
        Case {
            kernel: [1, 1],
            ..base("1x1")
        },
        Case {
            input: [2, 2, 7, 8],
            kernel: [1, 3],
            ..base("asymmetric kernel")
        },
        Case {
            input: [2, 2, 12, 11],
            stride: [3, 3],
            ..base("stride > kernel")
        },
        Case {
            input: [1, 1, 3, 3],
            cout: 2,
            ..base("N=1 tiny")
        },
        Case {
            special: true,
            ..base("special values")
        },
        Case {
            special: true,
            bias: false,
            pre_pad: 1,
            rejected: true,
            ..base("special values no bias")
        },
    ]
}

fn run_case(ops: &CudaBackendOps, c: &Case) {
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new(c.kernel, c.stride, c.pad, c.dil, c.groups).unwrap();
    let cin_g = c.input[1] / c.groups;
    let w_shape = [c.cout, cin_g, c.kernel[0], c.kernel[1]];
    let w_numel: usize = w_shape.iter().product();
    let x_numel: usize = c.input.iter().product();
    let mut x_data = xorshift_fill(0xA1 ^ x_numel as u64, x_numel);
    let mut w_data = xorshift_fill(0xB2 ^ w_numel as u64, w_numel);
    let b_data = xorshift_fill(0xC3 ^ c.cout as u64, c.cout);
    if c.special {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
        ];
        for (i, v) in specials.iter().enumerate() {
            x_data[(i * 7) % x_numel] = *v;
        }
        w_data[0] = -0.0;
    }
    let x = Tensor::new(x_data, &c.input).unwrap();
    let w = Tensor::new(w_data.clone(), &w_shape).unwrap();
    let bias_t = Tensor::new(b_data.clone(), &[c.cout]).unwrap();

    // Tape 参照（同一 `CudaBackendOps` の `conv2d_with_fallback` と同じ合成）。
    let col = ops.im2col(&x, &params).unwrap();
    let col_shape = col.shape().to_vec();
    let (groups, k_g) = (col_shape[1], col_shape[2]);
    let w_mat = w
        .contiguous()
        .reshape(&[groups, c.cout / groups, k_g])
        .unwrap();
    let out_mat = ops.gemm_batched(&w_mat, &col).unwrap();
    // out_mat は `[N, G, Cout_g, P]`。空間長 `P` は col の最終軸（`Cout_g` を含む積にしない）。
    // 要素の並びは `[N, Cout, P]`（= `[N, Cout, Ho, Wo]` を平坦化したもの）で、bias は `[1, Cout, 1]` で加算する。
    let p_len = col_shape[3];
    let out_shape = [c.input[0], c.cout, p_len];
    let mut y = out_mat.reshape(&out_shape).unwrap();
    if c.bias {
        let bt = bias_t.reshape(&[1, c.cout, 1]).unwrap();
        y = ops.add(&y, &bt).unwrap();
    }
    if c.relu {
        y = ops.relu(&y).unwrap();
    }
    let want = y.contiguous();
    let want = want.as_slice().unwrap();

    // 常駐版。重み・bias は 1 本の連結バッファ（`pre_pad` 要素 + 重み + bias）の部分 view。
    let mut flat = vec![0.25f32; c.pre_pad];
    flat.extend_from_slice(&w_data);
    flat.extend_from_slice(&b_data);
    let flat_t = Tensor::new(flat.clone(), &[flat.len()]).unwrap();
    let flat_buf = mem.upload(&flat_t).unwrap();
    let w_view = DeviceBufferView::new(&flat_buf, c.pre_pad, &w_shape).unwrap();
    let b_shape = [c.cout];
    let b_view = c
        .bias
        .then(|| DeviceBufferView::new(&flat_buf, c.pre_pad + w_numel, &b_shape).unwrap());
    let x_buf = mem.upload(&x).unwrap();
    let act = if c.relu {
        Activation::Relu
    } else {
        Activation::None
    };
    let token = DispatchFailureCell::default();
    let r = ops.conv2d_forward_device_tracked(&x_buf, w_view, b_view, &params, act, &token);
    if c.rejected {
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "{}: 整列を満たさない重みは Unsupported のはず: {r:?}",
            c.name
        );
        return;
    }
    let out = r.unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
    let got = mem.download(&out).unwrap();
    let got = got.contiguous();
    assert_bits_or_nan(got.as_slice().unwrap(), want, c.name);
}

/// (a) bias あり・なし／Relu あり・なし／groups／offset の非整列（Pipeline 形状・bias なしは `Unsupported`）／特殊値を、Tape 参照と bit 比較する。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_forward_device_matches_tape_composition_bitwise_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    for c in cases() {
        run_case(&ops, &c);
        println!("#4502 conv2d forward ok: {}", c.name);
    }
}

/// (b) 未対応の活性化は、書き込み前に `Unsupported` で拒否する。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_forward_device_rejects_unsupported_activation_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let x = mem
        .upload(&Tensor::new(vec![0.5f32; 9], &[1, 1, 3, 3]).unwrap())
        .unwrap();
    let w = mem
        .upload(&Tensor::new(vec![0.5f32; 4], &[1, 1, 2, 2]).unwrap())
        .unwrap();
    let w_view = DeviceBufferView::new(&w, 0, &[1, 1, 2, 2]).unwrap();
    let token = DispatchFailureCell::default();
    let r = ops.conv2d_forward_device_tracked(&x, w_view, None, &params, Activation::Gelu, &token);
    assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
}

/// (c) 出力が 0 要素（N = 0）のとき、空の出力を返す（起動しない）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_forward_device_returns_empty_output_for_zero_batch_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let x = mem
        .upload(&Tensor::new(Vec::<f32>::new(), &[0, 1, 3, 3]).unwrap())
        .unwrap();
    let w = mem
        .upload(&Tensor::new(vec![0.5f32; 4], &[1, 1, 2, 2]).unwrap())
        .unwrap();
    let w_view = DeviceBufferView::new(&w, 0, &[1, 1, 2, 2]).unwrap();
    let token = DispatchFailureCell::default();
    let out = ops
        .conv2d_forward_device_tracked(&x, w_view, None, &params, Activation::None, &token)
        .expect("empty output");
    assert_eq!(out.shape(), [0, 1, 2, 2]);
}
