//! `CpuBackendOps::max_pool2d_forward_device_tracked`・`max_pool2d_backward_device_tracked` の
//! 受け入れ基準対応テスト（イシュー #4384。決定記録 `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape（`Var::max_pool2d` → `backward`。`Op::MaxPool2d` の VJP）の値と dX。
//! `loss = sum(max_pool2d(x).0 * G)` とすると上流勾配がちょうど `G` になるので、部品へ同じ `G` を渡して
//! `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。tolerance・baseline は変えない。
//! 検査エラーでは panic せず型付きエラーを返し、出力を作らない（REQ-8・OWASP A03）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, Pool2dParams, Tensor, pool2d_out_shape,
};

fn dev(mem: &CpuMemory, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    mem.upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(mem: &CpuMemory, b: &DeviceBuffer<f32>) -> Vec<f32> {
    mem.download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
    }
}

/// 決定的な擬似乱数列（xorshift。`[-0.5, 0.5)`）。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    stride: Option<[usize; 2]>,
    pad: [usize; 2],
    dil: [usize; 2],
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    // 非重なり
    Case { n: 2, c: 3, h: 8, w: 8, k: [2, 2], stride: Some([2, 2]), pad: [0, 0], dil: [1, 1] },
    // 重なり（scatter の加算順が効く）
    Case { n: 2, c: 2, h: 7, w: 6, k: [3, 3], stride: Some([1, 1]), pad: [0, 0], dil: [1, 1] },
    Case { n: 1, c: 3, h: 9, w: 9, k: [3, 3], stride: Some([2, 2]), pad: [1, 1], dil: [1, 1] },
    // dilation 2
    Case { n: 2, c: 2, h: 9, w: 9, k: [2, 2], stride: Some([1, 1]), pad: [0, 0], dil: [2, 2] },
    // 非対称
    Case { n: 3, c: 2, h: 10, w: 7, k: [3, 2], stride: Some([2, 1]), pad: [1, 1], dil: [1, 2] },
    // stride 省略（= kernel）
    Case { n: 1, c: 1, h: 6, w: 6, k: [3, 3], stride: None, pad: [0, 0], dil: [1, 1] },
    // 出力 1x1
    Case { n: 2, c: 4, h: 3, w: 3, k: [3, 3], stride: Some([1, 1]), pad: [0, 0], dil: [1, 1] },
];

impl Case {
    fn params(&self) -> Pool2dParams {
        Pool2dParams::new(self.k, self.stride, self.pad, self.dil).unwrap()
    }
    fn x_shape(&self) -> Vec<usize> {
        vec![self.n, self.c, self.h, self.w]
    }
    fn g_shape(&self) -> Vec<usize> {
        pool2d_out_shape(&self.x_shape(), &self.params()).unwrap()
    }
}

/// Tape の forward 値と dX（上流勾配は `g`）。
fn tape_run(c: &Case, x: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &c.x_shape()).unwrap());
    let (y, _idx) = xv.max_pool2d(c.k, c.stride, c.pad, c.dil, false).unwrap();
    let yv = y.value().contiguous().as_slice().unwrap().to_vec();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &c.g_shape()).unwrap());
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads
        .get(&xv)
        .unwrap()
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec();
    (yv, dx)
}

/// 部品の forward 値と dX。
fn part_run(c: &Case, x: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let p = c.params();
    let xd = dev(&mem, x, &c.x_shape());
    let gd = dev(&mem, g, &c.g_shape());
    let y = ops
        .max_pool2d_forward_device_tracked(&xd, &p, &token)
        .unwrap();
    assert_eq!(y.shape(), c.g_shape().as_slice());
    let dx = ops
        .max_pool2d_backward_device_tracked(view(&xd), view(&gd), &p, &token)
        .unwrap();
    assert_eq!(dx.shape(), c.x_shape().as_slice());
    (read(&mem, &y), read(&mem, &dx))
}

fn check(c: &Case, x: &[f32], g: &[f32], what: &str) {
    let (ty, tdx) = tape_run(c, x, g);
    let (py, pdx) = part_run(c, x, g);
    assert_bits(&py, &ty, &format!("{what} forward"));
    assert_bits(&pdx, &tdx, &format!("{what} dX"));
}

#[test]
fn random_cases_match_tape_bits() {
    for (i, c) in CASES.iter().enumerate() {
        let xn: usize = c.x_shape().iter().product();
        let gn: usize = c.g_shape().iter().product();
        check(
            c,
            &fill(10 + i as u64, xn),
            &fill(50 + i as u64, gn),
            &format!("case {i}"),
        );
    }
}

/// 同値（先勝ち）・NaN・±inf・-0.0 を含む入力と勾配。
#[test]
fn ties_nan_inf_signed_zero_match_tape_bits() {
    for (i, c) in CASES.iter().enumerate() {
        let xn: usize = c.x_shape().iter().product();
        let gn: usize = c.g_shape().iter().product();
        // 大半が同値、ところどころに特殊値。
        let mut x = vec![0.25f32; xn];
        let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1.0];
        for (j, v) in x.iter_mut().enumerate() {
            if j % 5 == 0 {
                *v = specials[(j / 5) % specials.len()];
            }
        }
        let mut g = fill(90 + i as u64, gn);
        for (j, v) in g.iter_mut().enumerate() {
            if j % 4 == 0 {
                *v = if j % 8 == 0 { -0.0 } else { 0.0 };
            }
        }
        check(c, &x, &g, &format!("special case {i}"));
        // 全同値（先勝ちだけで決まる）。
        check(
            c,
            &vec![1.5; xn],
            &fill(7, gn),
            &format!("all-tie case {i}"),
        );
    }
}

#[test]
fn rejects_invalid_shapes_without_panic() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    // rank 不一致
    let x3 = dev(&mem, &[0.0; 8], &[2, 2, 2]);
    assert!(
        ops.max_pool2d_forward_device_tracked(&x3, &p, &token)
            .is_err()
    );
    assert!(
        ops.max_pool2d_backward_device_tracked(view(&x3), view(&x3), &p, &token)
            .is_err()
    );
    // g の shape 不一致
    let x = dev(&mem, &[0.0; 16], &[1, 1, 4, 4]);
    let g_bad = dev(&mem, &[0.0; 9], &[1, 1, 3, 3]);
    let r = ops.max_pool2d_backward_device_tracked(view(&x), view(&g_bad), &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
    // 窓が入力より大きい（空窓）
    let p_big = Pool2dParams::new([5, 5], None, [0, 0], [1, 1]).unwrap();
    assert!(
        ops.max_pool2d_forward_device_tracked(&x, &p_big, &token)
            .is_err()
    );
    let g_ok = dev(&mem, &[0.0; 4], &[1, 1, 2, 2]);
    assert!(
        ops.max_pool2d_backward_device_tracked(view(&x), view(&g_ok), &p_big, &token)
            .is_err()
    );
}
