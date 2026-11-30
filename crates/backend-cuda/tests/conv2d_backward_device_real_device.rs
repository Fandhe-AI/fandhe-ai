//! `CudaBackendOps::conv2d_backward_weight_device_tracked`・`conv2d_backward_input_device_tracked`
//! （イシュー #4503。親 #4487。常駐チェーンの Conv2d backward）の実機必須テスト。
//! `conv2d_forward_device_real_device.rs`（#4502）・Metal 版 `conv2d_backward_device_real_device.rs`
//! （#4514）と同じ構成方針（`#[ignore]` 分離）。
//!
//! 比較先は同一 `CudaBackendOps` 上の Tape 参照（`autodiff::grad` の `Op::Conv2d` VJP と同じ合成）:
//! - dW: `im2col` → `gemm_batched_fp32_strict(g4, colᵀ)` → N 軸の f64 縮約
//!   （`grad_reduce_ref::reduce_axes_to_target_f64`。Tape の `reduce_batch_axes_f64` と同じ核）
//! - db: `permute([0,2,3,1])` → `[N·P, Cout]` → `grad_reduce_ref::bias_grad_rows_f64`
//! - dX: `gemm_batched_fp32_strict(w_matᵀ, g4)` → `col2im`
//!
//! 判定は bit 一致（NaN のみクラス一致）。bit 不一致が出ても判定を緩めない（REQ-2 統一複合判定への
//! 切り替えは、実機で測ったうえで所有者が判断する。決定 #4361 の 2・3）。精度は既定の FP32 strict
//! （TF32 系の opt-in は対象外）。**実機（GB10・RTX 3060）での結果は #4509 で記録する**。
//!
//! 末尾の #4592 のテスト（`*_cout_*`）は、bias なし dW で `Cout_g` が大きいとき GEMM の grid.y 上限
//! （`65_535 * 64`）を超える形状の実挙動を確かめる（観測記録は
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §27）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test conv2d_backward_device_real_device -- --ignored --nocapture --test-threads=1
//! ```

use fandhe_ai_backend_cuda::{CudaBackendOps, CudaDevice};
use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::grad_reduce_ref::{bias_grad_rows_f64, reduce_axes_to_target_f64};
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, DispatchFailureCell, Tensor};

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

/// 1 ケースの形状と配置。
struct Case {
    name: &'static str,
    input: [usize; 4],
    cout: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
    /// db も求めるか（`db_offset: Some`）。
    bias: bool,
    /// 連結バッファで `g` の前に置く要素数（`g` の view の offset。4 の倍数からずらすと整列拒否の対象）。
    g_pre: usize,
    /// 勾配連結バッファで dW の前に置く要素数。
    grad_pre: usize,
    /// db を dW の前に置くか。
    db_first: bool,
    /// 特殊値（±0・NaN・Inf・相殺列）を入れるか。
    special: bool,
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
        g_pre: 0,
        grad_pre: 5,
        db_first: false,
        special: false,
    };
    vec![
        // dW が Pipeline になる形状（P = 16・K_g = 16）。dX は Cout_g = 3 で Classic。
        base("dW pipeline / dX classic"),
        Case {
            bias: false,
            ..base("no bias")
        },
        // dX も Pipeline になる形状（Cout_g = 4）。
        Case {
            cout: 4,
            ..base("dW + dX pipeline")
        },
        Case {
            cout: 4,
            db_first: true,
            grad_pre: 0,
            ..base("db before dW, offset 0")
        },
        // Classic になる形状（K_g = 27）。
        Case {
            input: [2, 3, 6, 6],
            kernel: [3, 3],
            ..base("classic")
        },
        // N = 1（縮約軸長 1 は和を取らずコピー。-0.0 を保つ）。
        Case {
            input: [1, 4, 5, 5],
            cout: 4,
            special: true,
            ..base("N=1")
        },
        // N·P == 1（db の縮約軸長 1）。
        Case {
            input: [1, 1, 2, 2],
            cout: 2,
            special: true,
            ..base("N=1 P=1 tiny")
        },
        Case {
            input: [3, 4, 6, 6],
            cout: 4,
            ..base("N=3")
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
            cout: 8,
            groups: 2,
            kernel: [3, 3],
            pad: [1, 1],
            ..base("groups 2 cout_g 4")
        },
        Case {
            input: [2, 4, 6, 6],
            cout: 4,
            groups: 4,
            kernel: [3, 3],
            pad: [1, 1],
            ..base("depthwise")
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
            input: [2, 3, 9, 9],
            kernel: [3, 3],
            pad: [2, 2],
            dil: [2, 2],
            ..base("padding + dilation")
        },
        // 特殊値（±0・NaN・Inf・相殺列）。
        Case {
            special: true,
            ..base("special values")
        },
        Case {
            cout: 4,
            special: true,
            bias: false,
            ..base("special values no bias")
        },
        // `g` の offset が 4 の倍数でない。Pipeline になる形状は起動前に `Unsupported`（staging しない。
        // 所有者決定 2026-11-28）、Classic のままの形状はホストと一致するため通る。
        Case {
            g_pre: 1,
            ..base("g misaligned 1")
        },
        Case {
            g_pre: 3,
            cout: 4,
            ..base("g misaligned 3 pipeline both")
        },
        Case {
            g_pre: 2,
            input: [2, 3, 6, 6],
            kernel: [3, 3],
            ..base("g misaligned 2 classic")
        },
        Case {
            g_pre: 1,
            input: [3, 4, 6, 6],
            cout: 6,
            groups: 2,
            ..base("g misaligned groups")
        },
    ]
}

/// dW の GEMM（`m = Cout_g`・`n = K_g`・`k = P`）が Pipeline になり、`g` の offset が整列しない構成か。
/// 製品側の拒否規則（`check_conv_backward_g_alignment`）の仕様をここにも明記する。
fn rejected_weight(c: &Case, p: usize, k_g: usize) -> bool {
    !c.g_pre.is_multiple_of(4) && p.is_multiple_of(4) && k_g.is_multiple_of(4)
}

/// dX の GEMM（`m = K_g`・`n = P`・`k = Cout_g`）が Pipeline になり、`g` の offset が整列しない構成か。
fn rejected_input(c: &Case, p: usize, cout_g: usize) -> bool {
    !c.g_pre.is_multiple_of(4) && p.is_multiple_of(4) && cout_g.is_multiple_of(4)
}

fn run_case(ops: &CudaBackendOps, c: &Case) {
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new(c.kernel, c.stride, c.pad, c.dil, c.groups).unwrap();
    let cin_g = c.input[1] / c.groups;
    let cout_g = c.cout / c.groups;
    let w_shape = [c.cout, cin_g, c.kernel[0], c.kernel[1]];
    let w_numel: usize = w_shape.iter().product();
    let x_numel: usize = c.input.iter().product();
    let mut x_data = xorshift_fill(0xA1 ^ x_numel as u64, x_numel);
    let w_data = xorshift_fill(0xB2 ^ w_numel as u64, w_numel);
    let x = Tensor::new(x_data.clone(), &c.input).unwrap();
    let col = ops.im2col(&x, &params).unwrap();
    let col_shape = col.shape().to_vec();
    let (n_batch, groups, k_g, p) = (c.input[0], col_shape[1], col_shape[2], col_shape[3]);
    let ho_wo = {
        let [kh, kw] = c.kernel;
        let h = (c.input[2] + 2 * c.pad[0] - c.dil[0] * (kh - 1) - 1) / c.stride[0] + 1;
        let w = (c.input[3] + 2 * c.pad[1] - c.dil[1] * (kw - 1) - 1) / c.stride[1] + 1;
        [h, w]
    };
    assert_eq!(ho_wo[0] * ho_wo[1], p, "{}: P", c.name);
    let g_shape = [n_batch, c.cout, ho_wo[0], ho_wo[1]];
    let g_numel: usize = g_shape.iter().product();
    let mut g_data = xorshift_fill(0xD4 ^ g_numel as u64, g_numel);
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
            g_data[(i * 5) % g_numel] = *v;
        }
        // 先頭の要素は -0.0（縮約軸長 1 のコピー経路が -0.0 を保つことの確認）。
        g_data[0] = -0.0;
        // 相殺列。db の同じ列（チャネル 0）へ `[2^48, 2^24, 1, -2^48, -2^24]` を (n, p) の順に並べる。
        let series = [
            (1u64 << 48) as f32,
            (1u64 << 24) as f32,
            1.0,
            -((1u64 << 48) as f32),
            -((1u64 << 24) as f32),
        ];
        for (i, v) in series.iter().enumerate() {
            let flat_row = i; // 行 (n, p) の通し番号
            if flat_row < n_batch * p {
                let (n, pp) = (flat_row / p, flat_row % p);
                g_data[(n * c.cout) * p + pp] = *v;
            }
        }
        x_data[0] = -0.0;
    }
    let x = Tensor::new(x_data, &c.input).unwrap();
    let g = Tensor::new(g_data.clone(), &g_shape).unwrap();
    let w = Tensor::new(w_data.clone(), &w_shape).unwrap();

    // Tape 参照（`autodiff::grad` の `Op::Conv2d` VJP と同じ関数・同じ順）。
    let col = ops.im2col(&x, &params).unwrap();
    let g4 = g
        .contiguous()
        .reshape(&[n_batch, groups, cout_g, p])
        .unwrap();
    let col_t = col.transpose(2, 3).unwrap();
    let dw_full = ops.gemm_batched_fp32_strict(&g4, &col_t).unwrap();
    let dw_full = dw_full.contiguous();
    let want_dw = reduce_axes_to_target_f64(
        dw_full.as_slice().unwrap(),
        dw_full.shape(),
        &[groups, cout_g, k_g],
    )
    .unwrap();
    let rows = g
        .permute(&[0, 2, 3, 1])
        .unwrap()
        .contiguous()
        .reshape(&[n_batch * p, c.cout])
        .unwrap();
    let want_db = bias_grad_rows_f64(rows.as_slice().unwrap(), n_batch * p, c.cout).unwrap();
    let w_mat = w.contiguous().reshape(&[groups, cout_g, k_g]).unwrap();
    let w_mat_t = w_mat.transpose(1, 2).unwrap();
    let d_col = ops.gemm_batched_fp32_strict(&w_mat_t, &g4).unwrap();
    let want_dx = ops.col2im(&d_col, &c.input, &params).unwrap().contiguous();

    // 常駐版。`g` は連結バッファ（`g_pre` 要素 + g）の部分 view、勾配は番兵で埋めた連結バッファ。
    let mut g_flat = vec![0.25f32; c.g_pre];
    g_flat.extend_from_slice(&g_data);
    let g_buf = mem
        .upload(&Tensor::new(g_flat.clone(), &[g_flat.len()]).unwrap())
        .unwrap();
    let g_view = DeviceBufferView::new(&g_buf, c.g_pre, &g_shape).unwrap();
    let x_buf = mem.upload(&x).unwrap();
    let x_view = DeviceBufferView::new(&x_buf, 0, &c.input).unwrap();

    const SENTINEL: f32 = 7.5;
    let (dw_off, db_off, grad_len) = if c.db_first {
        let db_off = c.grad_pre;
        let dw_off = db_off + c.cout + 2;
        (dw_off, db_off, dw_off + w_numel + 3)
    } else {
        let dw_off = c.grad_pre;
        let db_off = dw_off + w_numel + 2;
        (dw_off, db_off, db_off + c.cout + 3)
    };
    let grad_init = vec![SENTINEL; grad_len];
    let mut grad_buf = mem
        .upload(&Tensor::new(grad_init.clone(), &[grad_len]).unwrap())
        .unwrap();
    let token = DispatchFailureCell::default();
    let offsets = (dw_off, c.bias.then_some(db_off));
    let r = ops.conv2d_backward_weight_device_tracked(
        x_view,
        g_view,
        &params,
        &mut grad_buf,
        offsets,
        &token,
    );
    let grad_now = mem.download(&grad_buf).unwrap();
    let grad_now = grad_now.contiguous();
    let grad_now = grad_now.as_slice().unwrap();
    if rejected_weight(c, p, k_g) {
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "{}: 整列を満たさない g は Unsupported のはず: {r:?}",
            c.name
        );
        assert_bits_or_nan(grad_now, &grad_init, &format!("{}: grad untouched", c.name));
    } else {
        r.unwrap_or_else(|e| panic!("{}: dW {e:?}", c.name));
        assert_bits_or_nan(
            &grad_now[dw_off..dw_off + w_numel],
            &want_dw,
            &format!("{}: dW", c.name),
        );
        if c.bias {
            assert_bits_or_nan(
                &grad_now[db_off..db_off + c.cout],
                &want_db,
                &format!("{}: db", c.name),
            );
        }
        // dW・db 以外の領域（番兵）は変えない。
        let mut touched = vec![false; grad_len];
        touched[dw_off..dw_off + w_numel].fill(true);
        if c.bias {
            touched[db_off..db_off + c.cout].fill(true);
        }
        for (i, t) in touched.iter().enumerate() {
            if !t {
                assert_eq!(
                    grad_now[i].to_bits(),
                    SENTINEL.to_bits(),
                    "{}: grad[{i}] outside dW/db must stay untouched",
                    c.name
                );
            }
        }
    }

    // dX。
    let w_buf = mem.upload(&w).unwrap();
    let w_view = DeviceBufferView::new(&w_buf, 0, &w_shape).unwrap();
    let g_view = DeviceBufferView::new(&g_buf, c.g_pre, &g_shape).unwrap();
    let r = ops.conv2d_backward_input_device_tracked(w_view, g_view, &c.input, &params, &token);
    if rejected_input(c, p, cout_g) {
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "{}: 整列を満たさない g は Unsupported のはず: {r:?}",
            c.name
        );
    } else {
        let dx = r.unwrap_or_else(|e| panic!("{}: dX {e:?}", c.name));
        assert_eq!(dx.shape(), c.input, "{}: dX shape", c.name);
        let got = mem.download(&dx).unwrap().contiguous();
        assert_bits_or_nan(
            got.as_slice().unwrap(),
            want_dx.as_slice().unwrap(),
            &format!("{}: dX", c.name),
        );
    }
}

/// (a) dW・db・dX を Tape 参照と bit 比較する（形状・groups・offset・特殊値・整列拒否）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_backward_device_matches_tape_composition_bitwise_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    for c in cases() {
        run_case(&ops, &c);
        println!("#4503 conv2d backward ok: {}", c.name);
    }
}

/// (b) 同じワークスペースを再利用する連続呼び出し（小さい形状 → 大きい形状 → 小さい形状）でも bit 一致する。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_backward_device_workspace_reuse_keeps_results_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mut all = cases();
    let mut take = |name: &str| {
        let i = all.iter().position(|c| c.name == name).expect("case");
        all.remove(i)
    };
    let small = take("N=1 P=1 tiny");
    let big = take("groups 2 cout_g 4");
    for c in [&small, &big, &small, &big] {
        run_case(&ops, c);
    }
}

/// (c) `N = 0` は dW・db を +0.0 で埋め、dX は +0.0 の確保を返す（起動しない）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn conv2d_backward_device_handles_zero_batch_on_real_device() {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let x = mem
        .upload(&Tensor::new(Vec::<f32>::new(), &[0, 1, 3, 3]).unwrap())
        .unwrap();
    let g = mem
        .upload(&Tensor::new(Vec::<f32>::new(), &[0, 2, 2, 2]).unwrap())
        .unwrap();
    let w = mem
        .upload(&Tensor::new(vec![0.5f32; 8], &[2, 1, 2, 2]).unwrap())
        .unwrap();
    let token = DispatchFailureCell::default();
    let mut grad = mem
        .upload(&Tensor::new(vec![3.0f32; 16], &[16]).unwrap())
        .unwrap();
    let x_view = DeviceBufferView::new(&x, 0, &[0, 1, 3, 3]).unwrap();
    let g_view = DeviceBufferView::new(&g, 0, &[0, 2, 2, 2]).unwrap();
    ops.conv2d_backward_weight_device_tracked(
        x_view,
        g_view,
        &params,
        &mut grad,
        (1, Some(10)),
        &token,
    )
    .expect("zero batch dW/db");
    let got = mem.download(&grad).unwrap().contiguous();
    let got = got.as_slice().unwrap();
    for (i, v) in got.iter().enumerate() {
        let zeroed = (1..9).contains(&i) || (10..12).contains(&i);
        let want = if zeroed { 0.0f32 } else { 3.0 };
        assert_eq!(v.to_bits(), want.to_bits(), "grad[{i}]");
    }
    let w_view = DeviceBufferView::new(&w, 0, &[2, 1, 2, 2]).unwrap();
    let g_view = DeviceBufferView::new(&g, 0, &[0, 2, 2, 2]).unwrap();
    let dx = ops
        .conv2d_backward_input_device_tracked(w_view, g_view, &[0, 1, 3, 3], &params, &token)
        .expect("zero batch dX");
    assert_eq!(dx.shape(), [0, 1, 3, 3]);
}

// ---------------------------------------------------------------------------
// #4592: bias なし dW で GEMM の grid.y 上限（`Cout_g` が大きい形状）を実機で確かめる。
// ---------------------------------------------------------------------------

/// dW の GEMM（`m = Cout_g`）の grid.y 上限。tiled GEMM（Classic・Pipeline 64×64）の BM は 64 で、
/// grid.y = `m.div_ceil(64)` が CUDA の 65_535 を超えると起動できない。`src/im2col.rs` の GPU を使わない
/// テスト `dw_gemm_grid_y_limit_constants_4592` がこの定数の根拠（BM・上限）を固定している。定数が
/// 変わったらそのテストが落ちるので、ここの形状を見直す。
const GEMM_GRID_Y_LIMIT_M: usize = 65_535 * 64;
/// 転置（tile 32）の grid.y 上限。bias ありの dW はこの値を超えると起動前に拒否される（#4573）。
/// タイル一辺は `kernels_transpose::TRANSPOSE_TILE`（32）の写し（統合テストから非公開モジュールを
/// 参照できないため）。`src/im2col.rs` の `dw_gemm_grid_y_limit_constants_4592` が実定数との一致を固定する。
const TRANSPOSE_TILE_MIRROR: usize = 32;
const TRANSPOSE_ROWS_LIMIT: usize = 65_535 * TRANSPOSE_TILE_MIRROR;

const BIG_SENTINEL: f32 = 7.5;

/// `run_big_cout_dw` の結果。
struct BigRun {
    result: Result<(), BackendError>,
    after: Vec<f32>,
    init: Vec<f32>,
    dw_off: usize,
    g: Vec<f32>,
    x: Vec<f32>,
}

/// `1 x 1` カーネル・`N = 1`・`groups = 1` の dW（任意で db）を、番兵で挟んだ連結バッファへ書かせる。
/// `input = [1, cin, h, w]`（`P = h * w`・`K_g = cin`）。
fn run_big_cout_dw(ops: &CudaBackendOps, input: [usize; 4], cout: usize, bias: bool) -> BigRun {
    let mem = ops.memory_ops().expect("MemoryOps");
    let params = Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let (h, w) = (input[2], input[3]);
    let x_numel: usize = input.iter().product();
    // 0 を含まない値（[0.5, 1.5)）。
    let x: Vec<f32> = xorshift_fill(0x4592, x_numel)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let g_shape = [1, cout, h, w];
    let g: Vec<f32> = xorshift_fill(0x5921, cout * h * w)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let x_buf = mem
        .upload(&Tensor::new(x.clone(), &input).unwrap())
        .unwrap();
    let g_buf = mem
        .upload(&Tensor::new(g.clone(), &g_shape).unwrap())
        .unwrap();
    let x_view = DeviceBufferView::new(&x_buf, 0, &input).unwrap();
    let g_view = DeviceBufferView::new(&g_buf, 0, &g_shape).unwrap();
    let w_numel = cout * input[1];
    // [前置き 3][dW][後置き 2]（bias ありは続けて [db][後置き 2]）
    let dw_off = 3;
    let db_off = dw_off + w_numel + 2;
    let grad_len = if bias {
        db_off + cout + 2
    } else {
        dw_off + w_numel + 2
    };
    let init = vec![BIG_SENTINEL; grad_len];
    let mut grad_buf = mem
        .upload(&Tensor::new(init.clone(), &[grad_len]).unwrap())
        .unwrap();
    let token = DispatchFailureCell::default();
    let result = ops.conv2d_backward_weight_device_tracked(
        x_view,
        g_view,
        &params,
        &mut grad_buf,
        (dw_off, bias.then_some(db_off)),
        &token,
    );
    let after = mem.download(&grad_buf).unwrap().contiguous();
    BigRun {
        result,
        after: after.as_slice().unwrap().to_vec(),
        init,
        dw_off,
        g,
        x,
    }
}

/// dW の期待値（`N = 1`・`1 x 1`）。`dW[c][k] = Σ_p g[c][p] * x[k][p]` を p 昇順の `mul_add` で積む
/// （カーネルの FMA 契約。`P = 1` は単一丸めと同じ）。
fn expect_dw_1x1(g: &[f32], x: &[f32], cout: usize, cin: usize, p: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cout * cin];
    for c in 0..cout {
        for k in 0..cin {
            let mut acc = 0.0f32;
            for pp in 0..p {
                acc = g[c * p + pp].mul_add(x[k * p + pp], acc);
            }
            out[c * cin + k] = acc;
        }
    }
    out
}

fn assert_ok_big(input: [usize; 4], cout: usize, what: &str) {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let run = run_big_cout_dw(&ops, input, cout, false);
    println!("#4592 observed {what}: cout={cout} -> {:?}", run.result);
    run.result
        .unwrap_or_else(|e| panic!("{what}: cout={cout} は通るはず: {e:?}"));
    let want = expect_dw_1x1(&run.g, &run.x, cout, input[1], input[2] * input[3]);
    let n = want.len();
    assert_bits_or_nan(
        &run.after[run.dw_off..run.dw_off + n],
        &want,
        &format!("{what}: dW"),
    );
    for (i, v) in run.after.iter().enumerate() {
        if i < run.dw_off || i >= run.dw_off + n {
            assert_eq!(
                v.to_bits(),
                run.init[i].to_bits(),
                "{what}: grad[{i}] 番兵が変わった"
            );
        }
    }
}

/// `Err` になり grad 全体が変わらず、続く小さいケースが通る（context が poison されていない）ことを確かめる。
fn assert_rejected_big(input: [usize; 4], cout: usize, bias: bool, what: &str) {
    let device = CudaDevice::new(0).expect("CUDA device 0 must be available");
    let ops = CudaBackendOps::new(device.ordinal());
    let run = run_big_cout_dw(&ops, input, cout, bias);
    // 観測値の記録用。variant の固定は契約ではない（起動前検査を足すかは所有者判断。#4592）。
    println!(
        "#4592 observed {what}: cout={cout} bias={bias} -> {:?}",
        run.result
    );
    assert!(run.result.is_err(), "{what}: cout={cout} は Err のはず");
    assert_bits_or_nan(&run.after, &run.init, &format!("{what}: grad 全体が不変"));
    let c = cases().into_iter().find(|c| c.name == "no bias").unwrap();
    run_case(&ops, &c);
}

/// #4592 A（Classic）: 転置の上限を超えても bias なしなら通る。§25.8 の「200 万超」は転置（tile 32）の上限。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_over_transpose_limit_classic_on_real_device() {
    assert_ok_big([1, 1, 1, 1], TRANSPOSE_ROWS_LIMIT + 1, "A classic");
}

/// #4592 A（Pipeline 64×64）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_over_transpose_limit_pipeline_on_real_device() {
    assert_ok_big([1, 4, 2, 2], TRANSPOSE_ROWS_LIMIT + 1, "A pipeline");
}

/// #4592 B（Classic）: GEMM の grid.y 上限ちょうど。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_at_gemm_grid_y_limit_classic_on_real_device() {
    assert_ok_big([1, 1, 1, 1], GEMM_GRID_Y_LIMIT_M, "B classic");
}

/// #4592 B（Pipeline 64×64）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_at_gemm_grid_y_limit_pipeline_on_real_device() {
    assert_ok_big([1, 4, 2, 2], GEMM_GRID_Y_LIMIT_M, "B pipeline");
}

/// #4592 C（Classic）: GEMM の grid.y 上限 +1。`Err`・grad 不変・poison なし（観測値は stdout に出す）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_over_gemm_grid_y_limit_classic_on_real_device() {
    assert_rejected_big([1, 1, 1, 1], GEMM_GRID_Y_LIMIT_M + 1, false, "C classic");
}

/// #4592 C（Pipeline 64×64）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_no_bias_cout_over_gemm_grid_y_limit_pipeline_on_real_device() {
    assert_rejected_big([1, 4, 2, 2], GEMM_GRID_Y_LIMIT_M + 1, false, "C pipeline");
}

/// #4592 D（対照）: bias ありは転置の上限 +1 で起動前に拒否される（#4573）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須・大きい形状（数百 MB）"]
fn conv2d_backward_weight_with_bias_rejects_cout_over_transpose_limit_on_real_device() {
    assert_rejected_big([1, 1, 1, 1], TRANSPOSE_ROWS_LIMIT + 1, true, "D bias");
}
