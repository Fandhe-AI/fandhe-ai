//! `CpuBackendOps::conv2d_backward_weight_device_tracked`・`conv2d_backward_input_device_tracked` の
//! 受け入れ基準対応テスト（イシュー #4381。決定記録 `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape（`Var::conv2d` → `backward`。`Op::Conv2d` の VJP）の dX・dW・db。
//! `loss = sum(conv2d(x, w, b) * G)` とすると上流勾配がちょうど `G` になるので、部品へ同じ `G` を渡して
//! `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。部品は `grad_reduce_ref` の核と同じ BLAS 呼び出し
//! 順を共有するため、数式が同一である。tolerance・baseline は変えない。
//! 検査エラーでは `grad`・出力が一切変わらない（panic しない。REQ-8・OWASP A03）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, DispatchFailureCell, Tensor, conv2d_out_shape,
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
    cin: usize,
    h: usize,
    w: usize,
    cout: usize,
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { n: 1, cin: 1, h: 5, w: 5, cout: 1, k: [3, 3], stride: [1, 1], pad: [0, 0], dil: [1, 1], groups: 1 },
    Case { n: 2, cin: 3, h: 9, w: 7, cout: 5, k: [3, 2], stride: [2, 1], pad: [1, 2], dil: [1, 2], groups: 1 },
    Case { n: 3, cin: 4, h: 8, w: 11, cout: 6, k: [2, 3], stride: [1, 3], pad: [2, 0], dil: [2, 1], groups: 2 },
    Case { n: 1, cin: 4, h: 6, w: 6, cout: 4, k: [3, 3], stride: [1, 1], pad: [1, 1], dil: [1, 1], groups: 4 },
    // N·P == 1（db の直接コピー分岐）。
    Case { n: 1, cin: 2, h: 3, w: 3, cout: 3, k: [3, 3], stride: [1, 1], pad: [0, 0], dil: [1, 1], groups: 1 },
    Case { n: 4, cin: 2, h: 13, w: 10, cout: 7, k: [5, 4], stride: [3, 2], pad: [2, 1], dil: [1, 1], groups: 1 },
];

impl Case {
    fn params(&self) -> Conv2dParams {
        Conv2dParams::new(self.k, self.stride, self.pad, self.dil, self.groups).unwrap()
    }
    fn x_shape(&self) -> Vec<usize> {
        vec![self.n, self.cin, self.h, self.w]
    }
    fn w_shape(&self) -> Vec<usize> {
        vec![self.cout, self.cin / self.groups, self.k[0], self.k[1]]
    }
    fn g_shape(&self) -> Vec<usize> {
        conv2d_out_shape(&self.x_shape(), &self.w_shape(), &self.params()).unwrap()
    }
}

/// Tape の Conv2d VJP（dX・dW・db）。上流勾配は `g`。
fn tape_backward(
    c: &Case,
    x: &[f32],
    w: &[f32],
    g: &[f32],
    bias: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &c.x_shape()).unwrap());
    let wv = tape.var(&Tensor::new(w.to_vec(), &c.w_shape()).unwrap());
    let bv = bias.map(|b| tape.var(&Tensor::new(b.to_vec(), &[c.cout]).unwrap()));
    let y = xv
        .conv2d(&wv, bv.as_ref(), c.stride, c.pad, c.dil, c.groups)
        .unwrap();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &c.g_shape()).unwrap());
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| {
        grads
            .get(v)
            .unwrap()
            .map(|t| t.contiguous().as_slice().unwrap().to_vec())
    };
    (
        get(&xv).unwrap(),
        get(&wv).unwrap(),
        bv.as_ref().and_then(get),
    )
}

/// 部品で dX・dW・db を求める。`dw_off`・`db_off` は勾配連結バッファ内の位置。
fn part_backward(
    c: &Case,
    x: &[f32],
    w: &[f32],
    g: &[f32],
    has_bias: bool,
) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let p = c.params();
    let xd = dev(&mem, x, &c.x_shape());
    let wd = dev(&mem, w, &c.w_shape());
    let gd = dev(&mem, g, &c.g_shape());
    let w_numel = w.len();
    // 前後に番兵を置き、offset 範囲の外が変わらないことも確かめる。
    let (dw_off, db_off) = (3usize, w_numel + 5);
    let total = w_numel + c.cout + 9;
    let sentinel = 7.25f32;
    let mut grad = dev(&mem, &vec![sentinel; total], &[total]);
    ops.conv2d_backward_weight_device_tracked(
        view(&xd),
        view(&gd),
        &p,
        &mut grad,
        (dw_off, has_bias.then_some(db_off)),
        &token,
    )
    .unwrap();
    let gh = read(&mem, &grad);
    assert!(gh[..dw_off].iter().all(|v| *v == sentinel));
    assert!(gh[dw_off + w_numel..db_off].iter().all(|v| *v == sentinel));
    if has_bias {
        assert!(gh[db_off + c.cout..].iter().all(|v| *v == sentinel));
    } else {
        assert!(gh[db_off..].iter().all(|v| *v == sentinel));
    }
    let dx = ops
        .conv2d_backward_input_device_tracked(view(&wd), view(&gd), &c.x_shape(), &p, &token)
        .unwrap();
    assert!(!token.is_set());
    (
        read(&mem, &dx),
        gh[dw_off..dw_off + w_numel].to_vec(),
        has_bias.then(|| gh[db_off..db_off + c.cout].to_vec()),
    )
}

fn check_case(ci: usize, c: &Case, x: &[f32], w: &[f32], g: &[f32], has_bias: bool, tag: &str) {
    let b = fill(41 + c.cout as u64, c.cout);
    let (rdx, rdw, rdb) = tape_backward(c, x, w, g, has_bias.then_some(&b[..]));
    let (pdx, pdw, pdb) = part_backward(c, x, w, g, has_bias);
    let ctx = format!("case={ci} bias={has_bias} {tag}");
    assert_bits(&pdx, &rdx, &format!("{ctx} dX"));
    assert_bits(&pdw, &rdw, &format!("{ctx} dW"));
    match (pdb, rdb) {
        (Some(a), Some(b)) => assert_bits(&a, &b, &format!("{ctx} db")),
        (None, None) => {}
        other => panic!("{ctx}: db presence mismatch {:?}", other.0.is_some()),
    }
}

#[test]
fn backward_matches_tape_conv2d_vjp_bit_exact() {
    for (ci, c) in CASES.iter().enumerate() {
        let x = fill(11 + ci as u64, c.x_shape().iter().product());
        let w = fill(23 + ci as u64, c.w_shape().iter().product());
        let g = fill(31 + ci as u64, c.g_shape().iter().product());
        for has_bias in [false, true] {
            check_case(ci, c, &x, &w, &g, has_bias, "random");
        }
    }
}

/// f64 縮約が効く相殺列（f32 の逐次和なら結果が変わる並び）と、NaN・inf・±0 を含む勾配。
#[test]
fn backward_special_values_match_tape() {
    for (ci, c) in CASES.iter().enumerate() {
        let x = fill(51 + ci as u64, c.x_shape().iter().product());
        let w = fill(61 + ci as u64, c.w_shape().iter().product());
        let n_g: usize = c.g_shape().iter().product();
        // 相殺列。
        let mut g = vec![0.0f32; n_g];
        for (i, v) in g.iter_mut().enumerate() {
            *v = match i % 5 {
                0 => 16_777_216.0,
                1 => 1.0,
                2 => -16_777_216.0,
                3 => 1.0,
                _ => -0.0,
            };
        }
        check_case(ci, c, &x, &w, &g, true, "cancelling");
        // NaN・inf・±0。
        let mut g = fill(71 + ci as u64, n_g);
        g[0] = f32::NAN;
        if n_g > 2 {
            g[1] = f32::INFINITY;
            g[2] = -0.0;
        }
        check_case(ci, c, &x, &w, &g, true, "nan-inf");
        // -0.0 のみ（N·P == 1 の直接コピー分岐で符号が保たれるか）。
        let g = vec![-0.0f32; n_g];
        check_case(ci, c, &x, &w, &g, true, "neg-zero");
    }
}

/// 上書きであること（前の `grad` の値に依らない）。
#[test]
fn backward_weight_overwrites_previous_grad() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[1];
    let p = c.params();
    let x = fill(1, c.x_shape().iter().product());
    let g = fill(2, c.g_shape().iter().product());
    let w_numel: usize = c.w_shape().iter().product();
    let total = w_numel + c.cout;
    let xd = dev(&mem, &x, &c.x_shape());
    let gd = dev(&mem, &g, &c.g_shape());
    let mut results = Vec::new();
    for init in [0.0f32, 123.0, f32::NAN] {
        let mut grad = dev(&mem, &vec![init; total], &[total]);
        ops.conv2d_backward_weight_device_tracked(
            view(&xd),
            view(&gd),
            &p,
            &mut grad,
            (0, Some(w_numel)),
            &token,
        )
        .unwrap();
        results.push(read(&mem, &grad));
    }
    assert_bits(&results[0], &results[1], "init 0 vs 123");
    assert_bits(&results[0], &results[2], "init 0 vs NaN");
}

/// 検査エラーでは `grad`・出力が変わらず、panic しない。
#[test]
fn backward_rejects_bad_inputs_without_touching_grad() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[1];
    let p = c.params();
    let w_numel: usize = c.w_shape().iter().product();
    let total = w_numel + c.cout;
    let sentinel = 9.5f32;
    let x = dev(&mem, &fill(1, c.x_shape().iter().product()), &c.x_shape());
    let w = dev(&mem, &fill(3, w_numel), &c.w_shape());
    let g = dev(&mem, &fill(2, c.g_shape().iter().product()), &c.g_shape());
    let mk_grad = || dev(&mem, &vec![sentinel; total], &[total]);

    let cases: Vec<(&str, usize, Option<usize>)> = vec![
        ("dw out of range", total - w_numel + 1, None),
        ("db out of range", 0, Some(total)),
        ("dw offset overflow", usize::MAX, None),
        ("db offset overflow", 0, Some(usize::MAX - 1)),
        ("dw/db overlap", 0, Some(w_numel - 1)),
    ];
    for (name, dw, db) in cases {
        let mut grad = mk_grad();
        let r = ops.conv2d_backward_weight_device_tracked(
            view(&x),
            view(&g),
            &p,
            &mut grad,
            (dw, db),
            &token,
        );
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "{name}: {r:?}"
        );
        assert!(read(&mem, &grad).iter().all(|v| *v == sentinel), "{name}");
    }

    // g の shape が conv2d_out_shape と合わない。
    let bad_g = dev(&mem, &[1.0; 6], &[1, 1, 2, 3]);
    let mut grad = mk_grad();
    let r = ops.conv2d_backward_weight_device_tracked(
        view(&x),
        view(&bad_g),
        &p,
        &mut grad,
        (0, Some(w_numel)),
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    assert!(read(&mem, &grad).iter().all(|v| *v == sentinel));
    // g の rank 違い。
    let g3 = dev(&mem, &[1.0; 6], &[2, 3, 1]);
    let r = ops.conv2d_backward_weight_device_tracked(
        view(&x),
        view(&g3),
        &p,
        &mut grad,
        (0, None),
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    // Cout が groups で割り切れない（groups 2 の case に Cout 奇数の g）。
    let c2 = &CASES[2];
    let p2 = c2.params();
    let x2 = dev(&mem, &fill(1, c2.x_shape().iter().product()), &c2.x_shape());
    let mut gs = c2.g_shape();
    gs[1] = 3;
    let g_odd = dev(&mem, &fill(5, gs.iter().product()), &gs);
    let r = ops.conv2d_backward_weight_device_tracked(
        view(&x2),
        view(&g_odd),
        &p2,
        &mut grad,
        (0, None),
        &token,
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    assert!(read(&mem, &grad).iter().all(|v| *v == sentinel));

    // dX: weight の kernel が params と違う・g の shape 不一致・input_shape の rank 違い。
    let bad_w = dev(&mem, &fill(3, 2 * c.cin * 9), &[2, c.cin, 3, 3]);
    let r =
        ops.conv2d_backward_input_device_tracked(view(&bad_w), view(&g), &c.x_shape(), &p, &token);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let r =
        ops.conv2d_backward_input_device_tracked(view(&w), view(&bad_g), &c.x_shape(), &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    let r = ops.conv2d_backward_input_device_tracked(view(&w), view(&g), &[1, 2, 3], &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    assert!(!token.is_set());
}
