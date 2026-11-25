//! `CpuBackendOps::activation_{forward,backward}_device_*`（常駐チェーンの Sigmoid／Tanh／Gelu 部品。
//! イシュー #4371・#4372。Gelu の backward の `src` は前活性値）の受け入れ基準対応テスト。
//!
//! 参照式は Tape 経路（`autodiff::eval::sigmoid_scalar`・`f32::tanh`・`grad.rs` の
//! `sigmoid_grad_factor`／`tanh_grad_factor` + `eval::mul`）の逐語で、bit 一致（NaN はクラス一致）を
//! 検査する。Tape 全体との step 単位の一致は facade の `train_step_chain_activation_tests_4371` が担う。

use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{BufferHandle, DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

/// 別バックエンド相当のハンドル（CPU のハンドル型ではない）。
#[derive(Debug)]
struct ForeignHandle;

impl BufferHandle for ForeignHandle {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn foreign(shape: &[usize]) -> DeviceBuffer<f32> {
    DeviceBuffer::new(
        fandhe_ai_tensor_core::Device::Cpu,
        shape.to_vec(),
        Box::new(ForeignHandle),
    )
}

fn dev(mem: &CpuMemory, v: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    mem.upload(&Tensor::new(v, shape).unwrap()).unwrap()
}

fn host(mem: &CpuMemory, b: &DeviceBuffer<f32>) -> Vec<f32> {
    mem.download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

/// bit 一致（NaN は両方 NaN ならクラス一致）。
fn same(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn sigmoid_ref(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn fwd_ref(act: Activation, x: f32) -> f32 {
    match act {
        Activation::Sigmoid => sigmoid_ref(x),
        Activation::Gelu => fandhe_ai_tensor_core::scalar_op::ScalarUnaryOp::Gelu.apply(x),
        _ => x.tanh(),
    }
}

fn factor_ref(act: Activation, v: f32) -> f32 {
    match act {
        Activation::Sigmoid => v * (1.0 - v),
        Activation::Gelu => fandhe_ai_tensor_core::scalar_op::gelu_erf_grad(v),
        _ => 1.0 - v * v,
    }
}

fn specials(len: usize, salt: usize) -> Vec<f32> {
    let pool = [
        f32::NAN,
        -0.0,
        0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-40,
        -1e-40,
        0.5,
        -0.5,
        3.25,
        -17.0,
        88.0,
        -104.0,
    ];
    (0..len)
        .map(|i| pool[(i * 5 + salt) % pool.len()])
        .collect()
}

const ACTS: [Activation; 3] = [Activation::Sigmoid, Activation::Tanh, Activation::Gelu];

#[test]
fn forward_matches_reference_bits_including_specials() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for act in ACTS {
        for &(r, c) in &[(1usize, 1usize), (3, 5), (8, 8), (65, 33)] {
            let x = specials(r * c, 1);
            let xd = dev(&mem, x.clone(), &[r, c]);
            let sh = [r, c];
            let v = DeviceBufferView::new(&xd, 0, &sh).unwrap();
            let out = ops
                .activation_forward_device_tracked(act, v, &token)
                .unwrap();
            assert_eq!(out.shape(), &[r, c]);
            let got = host(&mem, &out);
            for (i, (&g, &xv)) in got.iter().zip(&x).enumerate() {
                assert!(same(g, fwd_ref(act, xv)), "{act:?} {r}x{c} [{i}] x={xv}");
            }
            // _into は汚した out の全要素を上書きする。
            let mut o = dev(&mem, vec![f32::from_bits(0xdead_beef); r * c], &[r, c]);
            ops.activation_forward_device_into_tracked(act, v, &mut o, &token)
                .unwrap();
            let got2 = host(&mem, &o);
            assert!(got.iter().zip(&got2).all(|(&a, &b)| same(a, b)));
        }
    }
    assert!(!token.is_set());
}

#[test]
fn backward_matches_reference_bits_row_major_transposed_and_offset() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for act in ACTS {
        for &(r, c) in &[(1usize, 1usize), (3, 5), (8, 8), (64, 33)] {
            let g = specials(r * c, 2);
            let vv = specials(r * c, 4);
            let vd = dev(&mem, vv.clone(), &[r, c]);
            let vsh = [r, c];
            let vview = DeviceBufferView::new(&vd, 0, &vsh).unwrap();

            // RowMajor: g も [r, c]。
            let gd = dev(&mem, g.clone(), &[r, c]);
            let gview = DeviceBufferView::new(&gd, 0, &vsh).unwrap();
            let out = ops
                .activation_backward_device_tracked(
                    act,
                    gview,
                    DeviceMatrixLayout::RowMajor,
                    vview,
                    &token,
                )
                .unwrap();
            let got = host(&mem, &out);
            for i in 0..r * c {
                assert!(
                    same(got[i], g[i] * factor_ref(act, vv[i])),
                    "{act:?} rm {r}x{c} [{i}]"
                );
            }

            // Transposed: 格納 [c, r]・論理 [r, c]。
            let gt = dev(&mem, g.clone(), &[c, r]);
            let gtsh = [c, r];
            let gtview = DeviceBufferView::new(&gt, 0, &gtsh).unwrap();
            let mut o = dev(&mem, vec![f32::from_bits(0xdead_beef); r * c], &[r, c]);
            ops.activation_backward_device_into_tracked(
                act,
                gtview,
                DeviceMatrixLayout::Transposed,
                vview,
                &mut o,
                &token,
            )
            .unwrap();
            let got_t = host(&mem, &o);
            for i in 0..r {
                for j in 0..c {
                    let want = g[j * r + i] * factor_ref(act, vv[i * c + j]);
                    assert!(same(got_t[i * c + j], want), "{act:?} tr {r}x{c} ({i},{j})");
                }
            }
        }
    }
}

#[test]
fn view_offset_is_honoured() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let x = specials(10, 3);
    let xd = dev(&mem, x.clone(), &[10]);
    let sh = [2usize, 3];
    let v = DeviceBufferView::new(&xd, 4, &sh).unwrap();
    let out = ops
        .activation_forward_device_tracked(Activation::Tanh, v, &token)
        .unwrap();
    let got = host(&mem, &out);
    for (i, &g) in got.iter().enumerate() {
        assert!(same(g, x[4 + i].tanh()));
    }
}

#[test]
fn unsupported_kinds_and_bad_shapes_leave_out_untouched() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let x = dev(&mem, vec![1.0; 6], &[2, 3]);
    let sh = [2usize, 3];
    let v = DeviceBufferView::new(&x, 0, &sh).unwrap();
    let sentinel = f32::from_bits(0xdead_beef);
    for act in [Activation::None, Activation::Relu] {
        let mut o = dev(&mem, vec![sentinel; 6], &[2, 3]);
        let r = ops.activation_forward_device_into_tracked(act, v, &mut o, &token);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        assert!(
            host(&mem, &o)
                .iter()
                .all(|b| b.to_bits() == sentinel.to_bits())
        );
        assert!(matches!(
            ops.activation_backward_device_tracked(act, v, DeviceMatrixLayout::RowMajor, v, &token),
            Err(BackendError::Unsupported(_))
        ));
    }
    // 形状違い（src の論理形が g と合わない）は out 不変でエラー。
    let g = dev(&mem, vec![1.0; 6], &[3, 2]);
    let gsh = [3usize, 2];
    let gv = DeviceBufferView::new(&g, 0, &gsh).unwrap();
    let mut o = dev(&mem, vec![sentinel; 6], &[2, 3]);
    let r = ops.activation_backward_device_into_tracked(
        Activation::Tanh,
        gv,
        DeviceMatrixLayout::RowMajor,
        v,
        &mut o,
        &token,
    );
    assert!(r.is_err());
    assert!(
        host(&mem, &o)
            .iter()
            .all(|b| b.to_bits() == sentinel.to_bits())
    );
    // out の shape 違いも out 不変。
    let mut bad = dev(&mem, vec![sentinel; 6], &[3, 2]);
    let r = ops.activation_forward_device_into_tracked(Activation::Sigmoid, v, &mut bad, &token);
    assert!(r.is_err());
    assert!(
        host(&mem, &bad)
            .iter()
            .all(|b| b.to_bits() == sentinel.to_bits())
    );
}

#[test]
fn empty_shape_into_is_unsupported_and_allocating_returns_empty() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let x = dev(&mem, vec![], &[0, 3]);
    let sh = [0usize, 3];
    let v = DeviceBufferView::new(&x, 0, &sh).unwrap();
    let mut o = dev(&mem, vec![], &[0, 3]);
    assert!(matches!(
        ops.activation_forward_device_into_tracked(Activation::Tanh, v, &mut o, &token),
        Err(BackendError::Unsupported(_))
    ));
    let out = ops
        .activation_forward_device_tracked(Activation::Tanh, v, &token)
        .unwrap();
    assert_eq!(out.shape(), &[0, 3]);
}

/// 確保版の逆伝播は論理形が `[rows, 0]` の転置入力でも行ループを回さず空バッファを返す
/// （`_into` 版は従来どおり `Unsupported`）。
#[test]
fn empty_cols_backward_transposed_returns_empty_without_looping() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let rows = 1_000_000usize;
    let g = dev(&mem, vec![], &[0, rows]);
    let v = dev(&mem, vec![], &[rows, 0]);
    let gs = [0usize, rows];
    let vs = [rows, 0usize];
    let gv = DeviceBufferView::new(&g, 0, &gs).unwrap();
    let vv = DeviceBufferView::new(&v, 0, &vs).unwrap();
    let out = ops
        .activation_backward_device_tracked(
            Activation::Sigmoid,
            gv,
            DeviceMatrixLayout::Transposed,
            vv,
            &token,
        )
        .unwrap();
    assert_eq!(out.shape(), &[rows, 0]);
    let mut o = dev(&mem, vec![], &[rows, 0]);
    assert!(matches!(
        ops.activation_backward_device_into_tracked(
            Activation::Sigmoid,
            gv,
            DeviceMatrixLayout::Transposed,
            vv,
            &mut o,
            &token,
        ),
        Err(BackendError::Unsupported(_))
    ));
}

/// 空形状でも、別型ハンドルの入力（src・g・v）と出力 `out` は `DeviceMismatch` で拒否する
/// （空形状の `Unsupported` や空バッファの成功で隠さない。PR #4454 Codex P1・設計 §3）。
#[test]
fn foreign_handle_buffers_are_rejected_even_for_empty_shapes() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let sh = [0usize, 3];
    let good = dev(&mem, vec![], &sh);
    let bad = foreign(&sh);
    let (gv, bv) = (
        DeviceBufferView::new(&good, 0, &sh).unwrap(),
        DeviceBufferView::new(&bad, 0, &sh).unwrap(),
    );
    let mismatch = |r: Result<(), BackendError>, what: &str| {
        assert!(
            matches!(r, Err(BackendError::DeviceMismatch)),
            "{what}: {r:?}"
        );
    };
    let rm = DeviceMatrixLayout::RowMajor;
    for act in ACTS {
        // 入力側（確保版・`_into` 版とも）。
        mismatch(
            ops.activation_forward_device_tracked(act, bv, &token)
                .map(|_| ()),
            "fwd src",
        );
        let mut o = dev(&mem, vec![], &sh);
        mismatch(
            ops.activation_forward_device_into_tracked(act, bv, &mut o, &token),
            "fwd into src",
        );
        mismatch(
            ops.activation_backward_device_tracked(act, bv, rm, gv, &token)
                .map(|_| ()),
            "bwd g",
        );
        mismatch(
            ops.activation_backward_device_tracked(act, gv, rm, bv, &token)
                .map(|_| ()),
            "bwd v",
        );
        // 出力側。
        let mut fo = foreign(&sh);
        mismatch(
            ops.activation_forward_device_into_tracked(act, gv, &mut fo, &token),
            "fwd out",
        );
        mismatch(
            ops.activation_backward_device_into_tracked(act, gv, rm, gv, &mut fo, &token),
            "bwd out",
        );
    }
}
