//! conv の統合 GEMM 経路（k-major im2col → 本番 simdgroup GEMM → 並べ替え。fwd・dX）の実機テスト（`#[ignore]`）。
//!
//! # 判定
//! - 新経路と旧経路を同じバイナリで切り替え関数により比べ、`to_bits()` で bit 一致を見る（NaN のみクラス一致）。
//!   一致は M4・macOS 27.0.1 での観測であり構成からの保証ではない。不一致でも判定は緩めず所有者へ戻す。
//! - 契約上の判定は、K 昇順 `mul_add` のホスト参照（dX は co 昇順の d_col → `col2im_soft_f64`）との REQ-2
//!   （`assert_parity`）。tolerance・baseline は不変。
//! - ルートカウンタで「新経路を通った／戻った」を確かめる。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib conv_simdgroup_real_device_tests_5040 -- --ignored --nocapture --test-threads=1`
//! 診断（記録のみ。時間は assert しない）: `gpu_time_per_dispatch_diag`。環境変数 `CONV5040_OUT`（JSONL 出力先）。

use std::io::Write;
use std::sync::{Mutex, MutexGuard};

use fandhe_ai_backend_cpu::assert_parity;
use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DeviceBuffer, DispatchFailureCell, Tensor,
};

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_gemm, cached_im2col};
use crate::conv_backward_model::plan_conv2d_backward_input_device;
use crate::conv_forward_model::test_inputs::{cancel, unit};
use crate::conv_forward_model::{ConvSimdgroupGate, ViewSpec, plan_conv2d_forward_device};
use crate::conv_simdgroup_runtime::{self as rt, ConvRouteCounters};
use crate::im2col::ConvReorderShape;
use crate::{MetalBackendOps, im2col_model};

fn serialize() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// drop で切り替えを元の値へ戻す。
struct SwitchGuard(bool);
impl SwitchGuard {
    fn new() -> Self {
        Self(rt::enabled())
    }
}
impl Drop for SwitchGuard {
    fn drop(&mut self) {
        rt::set_enabled(self.0);
    }
}

fn upload(ops: &MetalBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data.to_vec(), shape).expect("tensor"))
        .expect("upload")
}

fn download(ops: &MetalBackendOps, buf: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.synchronize_device().expect("synchronize_device");
    ops.memory_ops()
        .expect("memory_ops")
        .download(buf)
        .expect("download")
        .contiguous()
        .as_slice()
        .expect("slice")
        .to_vec()
}

/// 連結バッファ内の `[pad, pad + len)` を view にするための前置き付きアップロード。
fn upload_at(ops: &MetalBackendOps, data: &[f32], pad: usize) -> DeviceBuffer<f32> {
    let mut v = vec![f32::NAN; pad];
    v.extend_from_slice(data);
    v.extend_from_slice(&[f32::NAN; 2]);
    let len = v.len();
    upload(ops, &v, &[len])
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn delta(before: ConvRouteCounters, after: ConvRouteCounters) -> [u64; 4] {
    [
        after.fwd_simdgroup - before.fwd_simdgroup,
        after.fwd_fallback - before.fwd_fallback,
        after.dx_simdgroup - before.dx_simdgroup,
        after.dx_fallback - before.dx_fallback,
    ]
}

#[derive(Clone, Copy)]
struct Shape {
    label: &'static str,
    n: usize,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    kernel: [usize; 2],
    pad: [usize; 2],
    groups: usize,
}

impl Shape {
    fn params(&self) -> Conv2dParams {
        Conv2dParams::new(self.kernel, [1, 1], self.pad, [1, 1], self.groups).expect("params")
    }
    fn x_shape(&self) -> [usize; 4] {
        [self.n, self.cin, self.h, self.w]
    }
    fn w_shape(&self) -> [usize; 4] {
        [
            self.cout,
            self.cin / self.groups,
            self.kernel[0],
            self.kernel[1],
        ]
    }
    fn x_len(&self) -> usize {
        self.x_shape().iter().product()
    }
    fn w_len(&self) -> usize {
        self.w_shape().iter().product()
    }
    fn g_shape(&self) -> [usize; 4] {
        fandhe_ai_tensor_core::conv2d_out_shape(&self.x_shape(), &self.w_shape(), &self.params())
            .expect("out shape")
            .try_into()
            .expect("rank 4")
    }
    fn g_len(&self) -> usize {
        self.g_shape().iter().product()
    }
}

fn c3(label: &'static str, n: usize, k: usize) -> Shape {
    Shape {
        label,
        n,
        cin: 64,
        cout: 128,
        h: 1,
        w: 135,
        kernel: [1, k],
        pad: [0, k / 2],
        groups: 1,
    }
}

/// 新経路を通る小さな形（Cin・Cout・K_g が 8 の倍数。B=3・T=10 で pad 列あり）。
const SMALL: Shape = Shape {
    label: "small",
    n: 3,
    cin: 8,
    cout: 16,
    h: 1,
    w: 10,
    kernel: [1, 3],
    pad: [0, 1],
    groups: 1,
};

/// dX の GEMM K（= Cout）が 8 の倍数だが 16 の倍数でない形（`-0` の符号例外を K 端の 8 要素で踏む）。
const COUT24: Shape = Shape {
    label: "cout24",
    n: 3,
    cin: 8,
    cout: 24,
    h: 1,
    w: 10,
    kernel: [1, 3],
    pad: [0, 1],
    groups: 1,
};

#[derive(Clone, Copy, PartialEq)]
enum Input {
    Unit,
    Cancel,
}

fn make_input(kind: Input, len: usize, salt: u64) -> Vec<f32> {
    match kind {
        Input::Unit => unit(len, salt),
        Input::Cancel => cancel(len, salt),
    }
}

/// fwd を指定の経路で 1 回実行する。戻りは (出力, ルートカウンタの差分)。
#[allow(clippy::too_many_arguments)]
fn run_fwd(
    ops: &MetalBackendOps,
    s: &Shape,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    w_off: usize,
    act: Activation,
    simdgroup: bool,
) -> (Vec<f32>, [u64; 4]) {
    rt::set_enabled(simdgroup);
    let token = DispatchFailureCell::new();
    let xd = upload(ops, x, &s.x_shape());
    let wd = upload_at(ops, w, w_off);
    let bd = bias.map(|b| upload(ops, b, &[s.cout]));
    let bshape = [s.cout];
    let before = rt::snapshot();
    let y = ops
        .conv2d_forward_device_tracked(
            &xd,
            DeviceBufferView::new(&wd, w_off, &s.w_shape()).expect("w view"),
            bd.as_ref()
                .map(|b| DeviceBufferView::new(b, 0, &bshape).expect("b view")),
            &s.params(),
            act,
            &token,
        )
        .unwrap_or_else(|e| panic!("{}: fwd {e:?}", s.label));
    let after = rt::snapshot();
    let out = download(ops, &y);
    assert!(token.take().is_none(), "{}: token が set された", s.label);
    (out, delta(before, after))
}

fn run_dx(
    ops: &MetalBackendOps,
    s: &Shape,
    w: &[f32],
    g: &[f32],
    w_off: usize,
    simdgroup: bool,
) -> (Vec<f32>, [u64; 4]) {
    rt::set_enabled(simdgroup);
    let token = DispatchFailureCell::new();
    let wd = upload_at(ops, w, w_off);
    let gd = upload(ops, g, &s.g_shape());
    let before = rt::snapshot();
    let dx = ops
        .conv2d_backward_input_device_tracked(
            DeviceBufferView::new(&wd, w_off, &s.w_shape()).expect("w view"),
            DeviceBufferView::new(&gd, 0, &s.g_shape()).expect("g view"),
            &s.x_shape(),
            &s.params(),
            &token,
        )
        .unwrap_or_else(|e| panic!("{}: dx {e:?}", s.label));
    let after = rt::snapshot();
    let out = download(ops, &dx);
    assert!(token.take().is_none(), "{}: token が set された", s.label);
    (out, delta(before, after))
}

/// K 昇順 `mul_add` → bias → ReLU のホスト参照（groups == 1）。
fn host_fwd(s: &Shape, x: &[f32], w: &[f32], bias: Option<&[f32]>, relu: bool) -> Vec<f32> {
    let wshape = s.w_shape();
    let plan = plan_conv2d_forward_device(
        &s.x_shape(),
        x.len(),
        ViewSpec {
            shape: &wshape,
            offset: 0,
            buf_len: w.len(),
        },
        None,
        &s.params(),
        Activation::None,
    )
    .expect("plan");
    let col = im2col_model::im2col_model(x, &plan.dims).expect("im2col");
    let mut out = vec![0.0f32; plan.out_numel];
    for n in 0..plan.n_batch {
        for co in 0..plan.cout {
            for p in 0..plan.p {
                let mut acc = 0.0f32;
                for kk in 0..plan.k_g {
                    acc = w[co * plan.k_g + kk].mul_add(col[(n * plan.k_g + kk) * plan.p + p], acc);
                }
                let mut v = acc;
                if let Some(b) = bias {
                    v += b[co];
                }
                if relu {
                    v = if v > 0.0 { v } else { 0.0 };
                }
                out[(n * plan.cout + co) * plan.p + p] = v;
            }
        }
    }
    out
}

/// co 昇順 `mul_add` の d_col → `col2im_soft_f64` のホスト参照（groups == 1）。
fn host_dx(s: &Shape, w: &[f32], g: &[f32]) -> Vec<f32> {
    let (wshape, gshape) = (s.w_shape(), s.g_shape());
    let plan = plan_conv2d_backward_input_device(
        ViewSpec {
            shape: &wshape,
            offset: 0,
            buf_len: w.len(),
        },
        ViewSpec {
            shape: &gshape,
            offset: 0,
            buf_len: g.len(),
        },
        &s.x_shape(),
        &s.params(),
    )
    .expect("plan");
    let mut d_col = vec![0.0f32; plan.col_numel];
    for n in 0..plan.n_batch {
        for k in 0..plan.k_g {
            for p in 0..plan.p {
                let mut acc = 0.0f32;
                for co in 0..plan.cout {
                    acc = w[co * plan.k_g + k].mul_add(g[(n * plan.cout + co) * plan.p + p], acc);
                }
                d_col[(n * plan.k_g + k) * plan.p + p] = acc;
            }
        }
    }
    im2col_model::col2im_soft_f64(&d_col, &plan.dims).expect("col2im")
}

fn c3_shapes() -> Vec<Shape> {
    let mut v = Vec::new();
    for (n, nl) in [(64usize, "B=64"), (53, "B=53")] {
        for (k, kl) in [(3usize, "k=3"), (5, "k=5"), (7, "k=7")] {
            let label: &'static str = Box::leak(format!("c3 {nl} {kl}").into_boxed_str());
            v.push(c3(label, n, k));
        }
    }
    v
}

/// (a)(b)(c): C3 形の fwd を新旧で bit 比較し、CPU 参照と REQ-2 で比べ、ルートカウンタを確かめる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn c3_fwd_new_matches_old_and_host_reference() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let _s = serialize();
    let _g = SwitchGuard::new();
    let ops = MetalBackendOps::new();
    for s in c3_shapes() {
        for kind in [Input::Unit, Input::Cancel] {
            let x = make_input(kind, s.x_len(), 1);
            let w = make_input(kind, s.w_len(), 2);
            let b = make_input(kind, s.cout, 3);
            for has_bias in [true, false] {
                for act in [Activation::None, Activation::Relu] {
                    let ctx = format!(
                        "{} bias={has_bias} act={act:?} cancel={}",
                        s.label,
                        kind == Input::Cancel
                    );
                    let bias = has_bias.then_some(b.as_slice());
                    let (new, d_new) = run_fwd(&ops, &s, &x, &w, bias, 0, act, true);
                    let (old, d_old) = run_fwd(&ops, &s, &x, &w, bias, 0, act, false);
                    assert_eq!(d_new, [1, 0, 0, 0], "{ctx}: 新経路を通っていない");
                    assert_eq!(d_old, [0, 1, 0, 0], "{ctx}: 旧経路へ戻っていない");
                    assert!(same(&new, &old), "{ctx}: 新旧が bit 不一致");
                    let reference = host_fwd(&s, &x, &w, bias, act == Activation::Relu);
                    assert_parity(&ctx, &new, &reference);
                }
            }
        }
    }
}

/// (a)(b)(c): C3 形の dX を新旧で bit 比較し、CPU 参照と REQ-2 で比べる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn c3_dx_new_matches_old_and_host_reference() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let _s = serialize();
    let _g = SwitchGuard::new();
    let ops = MetalBackendOps::new();
    for s in c3_shapes() {
        for kind in [Input::Unit, Input::Cancel] {
            let w = make_input(kind, s.w_len(), 4);
            let g = make_input(kind, s.g_len(), 5);
            let ctx = format!("{} cancel={}", s.label, kind == Input::Cancel);
            let (new, d_new) = run_dx(&ops, &s, &w, &g, 0, true);
            let (old, d_old) = run_dx(&ops, &s, &w, &g, 0, false);
            assert_eq!(d_new, [0, 0, 1, 0], "{ctx}: 新経路を通っていない");
            assert_eq!(d_old, [0, 0, 0, 1], "{ctx}: 旧経路へ戻っていない");
            assert!(same(&new, &old), "{ctx}: 新旧が bit 不一致");
            assert_parity(&ctx, &new, &host_dx(&s, &w, &g));
        }
    }
}

/// (c): 条件を 1 つずつ外した形は fwd・dX とも旧経路へ戻る。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn ineligible_shapes_fall_back_for_fwd_and_dx() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let _s = serialize();
    let _g = SwitchGuard::new();
    let ops = MetalBackendOps::new();
    let cout12 = Shape {
        label: "cout=12",
        cout: 12,
        ..SMALL
    };
    let kg_not8 = Shape {
        label: "k_g=9",
        cin: 3,
        ..SMALL
    };
    let groups2 = Shape {
        label: "groups=2",
        cin: 16,
        groups: 2,
        ..SMALL
    };
    for (s, w_off, why) in [
        (cout12, 0, "Cout が 8 の倍数でない"),
        (kg_not8, 0, "K_g が 8 の倍数でない"),
        (groups2, 0, "groups 2"),
        (SMALL, 2, "weight の offset が 4 の倍数でない"),
    ] {
        let x = unit(s.x_len(), 1);
        let w = unit(s.w_len(), 2);
        let g = unit(s.g_len(), 3);
        let (_, d) = run_fwd(&ops, &s, &x, &w, None, w_off, Activation::None, true);
        assert_eq!(d, [0, 1, 0, 0], "fwd {why}");
        let (_, d) = run_dx(&ops, &s, &w, &g, w_off, true);
        assert_eq!(d, [0, 0, 0, 1], "dX {why}");
    }
    // 対照: 同じ形で offset が 4 の倍数なら新経路。
    let x = unit(SMALL.x_len(), 1);
    let w = unit(SMALL.w_len(), 2);
    let (_, d) = run_fwd(&ops, &SMALL, &x, &w, None, 4, Activation::None, true);
    assert_eq!(d, [1, 0, 0, 0]);
}

/// (d): 特殊値（-0.0・NaN・inf・最小の非正規数）を K の端・T の端・サンプルの境目に置いた形と、
/// acc が -0 になる形（K_g = 24 は 8 の倍数で 16 の倍数でない）。新旧の bit 一致と REQ-2。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存"]
fn special_values_and_negative_zero_new_matches_old() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let _s = serialize();
    let _g = SwitchGuard::new();
    let ops = MetalBackendOps::new();
    let s = SMALL;
    let (t, k_g) = (s.w, s.cin * s.kernel[1]);
    let minsub = f32::from_bits(1);
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        minsub,
        -minsub,
    ];
    for (si, sp) in specials.iter().enumerate() {
        let mut x = unit(s.x_len(), 10);
        let mut w = unit(s.w_len(), 11);
        let mut g = unit(s.g_len(), 12);
        // T の端（t = 0・T-1）・サンプルの境目（n = 1 の先頭）・K の端（行の先頭と末尾）。
        x[si] = *sp;
        x[t - 1] = *sp;
        x[s.cin * t] = *sp;
        w[0] = *sp;
        w[k_g - 1] = *sp;
        w[(s.cout - 1) * k_g + k_g - 1] = *sp;
        g[0] = *sp;
        g[t - 1] = *sp;
        g[s.cout * t] = *sp;
        let ctx = format!("special#{si}");
        let (new, _) = run_fwd(&ops, &s, &x, &w, None, 0, Activation::None, true);
        let (old, _) = run_fwd(&ops, &s, &x, &w, None, 0, Activation::None, false);
        assert!(same(&new, &old), "{ctx}: fwd 新旧が bit 不一致");
        let (new, _) = run_dx(&ops, &s, &w, &g, 0, true);
        let (old, _) = run_dx(&ops, &s, &w, &g, 0, false);
        assert!(same(&new, &old), "{ctx}: dX 新旧が bit 不一致");
    }
    // acc が -0 になる入力: 最小の非正規数の負 × 0.5 は厳密に -0.5 ulp で -0 へ丸まる。以降の 0 詰めの項で符号が変わりうる。
    let mut x = vec![0.0f32; s.x_len()];
    let mut w = vec![0.0f32; s.w_len()];
    for i in (0..x.len()).step_by(7) {
        x[i] = 0.5;
    }
    for i in (0..w.len()).step_by(5) {
        w[i] = -minsub;
    }
    let (new, _) = run_fwd(&ops, &s, &x, &w, None, 0, Activation::None, true);
    let (old, _) = run_fwd(&ops, &s, &x, &w, None, 0, Activation::None, false);
    assert!(same(&new, &old), "neg-zero: fwd 新旧が bit 不一致");
    assert_parity("neg-zero fwd", &new, &host_fwd(&s, &x, &w, None, false));
    let g: Vec<f32> = (0..s.g_len())
        .map(|i| if i % 3 == 0 { 0.5 } else { 0.0 })
        .collect();
    let (new, _) = run_dx(&ops, &s, &w, &g, 0, true);
    let (old, _) = run_dx(&ops, &s, &w, &g, 0, false);
    assert!(same(&new, &old), "neg-zero: dX 新旧が bit 不一致");
    assert_parity("neg-zero dX", &new, &host_dx(&s, &w, &g));

    // dX の符号例外（`fma(0, 0, -0) = +0`）: Cout = 24（K が 8 の倍数・16 の倍数でない）で、
    // g の 0 と w の -0 を混ぜ、GEMM の積和が -0 を保つ列と +0 に変わる列を作る。
    let s = COUT24;
    let mut w = vec![0.0f32; s.w_len()];
    for i in (0..w.len()).step_by(3) {
        w[i] = -0.0;
    }
    for i in (1..w.len()).step_by(7) {
        w[i] = -minsub;
    }
    let g: Vec<f32> = (0..s.g_len())
        .map(|i| match i % 5 {
            0 => 0.5,
            1 => -0.0,
            _ => 0.0,
        })
        .collect();
    let (new, _) = run_dx(&ops, &s, &w, &g, 0, true);
    let (old, _) = run_dx(&ops, &s, &w, &g, 0, false);
    assert!(same(&new, &old), "neg-zero cout24: dX 新旧が bit 不一致");
    assert_parity("neg-zero cout24 dX", &new, &host_dx(&s, &w, &g));
    let (new, _) = run_dx(
        &ops,
        &s,
        &unit(s.w_len(), 21),
        &unit(s.g_len(), 22),
        0,
        true,
    );
    let (old, _) = run_dx(
        &ops,
        &s,
        &unit(s.w_len(), 21),
        &unit(s.g_len(), 22),
        0,
        false,
    );
    assert!(same(&new, &old), "cout24: dX 新旧が bit 不一致");
}

/// 診断（記録のみ・時間は assert しない）: 新経路の各 dispatch の GPU 時間と、新旧の全体の GPU 時間。
/// GPU 時間は `synchronize_with_gpu_timestamps` の `GPUEndTime - GPUStartTime`（1 dispatch ずつ commit）。
/// 5 round × （warmup 10・計測 60）の round 中央値と、その中央値。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存（診断）"]
fn gpu_time_per_dispatch_diag() {
    let _gpu = crate::test_gpu_lock::exclusive();
    const ROUNDS: usize = 5;
    const WARMUP: usize = 10;
    const MEASURE: usize = 60;
    let _s = serialize();
    let _g = SwitchGuard::new();
    let ctx = cached_context().expect("context");
    let ic = cached_im2col(&ctx).expect("im2col");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let ops = MetalBackendOps::new();
    let out_file = std::cell::RefCell::new(std::env::var("CONV5040_OUT").ok().map(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("open out")
    }));
    let emit = |line: String| {
        println!("{line}");
        if let Some(f) = out_file.borrow_mut().as_mut() {
            writeln!(f, "{line}").expect("write");
        }
    };
    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    // `f` が積んだ dispatch を commit し、GPU 時間（µs）の合計とラベル列を返す。
    let gpu_us = |f: &dyn Fn()| -> (f64, Vec<&'static str>) {
        f();
        let batches = ctx.synchronize_with_gpu_timestamps().expect("sync");
        let secs: f64 = batches
            .iter()
            .map(|t| t.kernel_gpu_secs().expect("GPU タイムスタンプが取れない"))
            .sum();
        let labels = batches.iter().flat_map(|t| t.labels().to_vec()).collect();
        (secs * 1e6, labels)
    };
    let measure = |name: &str, tag: &str, f: &dyn Fn()| -> f64 {
        let mut rounds = Vec::new();
        let mut labels = Vec::new();
        for _ in 0..ROUNDS {
            let mut samples = Vec::new();
            for it in 0..WARMUP + MEASURE {
                let (us, l) = gpu_us(f);
                if it >= WARMUP {
                    samples.push(us);
                }
                labels = l;
            }
            rounds.push(median(samples));
        }
        let m = median(rounds.clone());
        emit(format!(
            "{{\"stage\":\"{name}\",\"shape\":\"{tag}\",\"round_medians_us\":{rounds:?},\"median_us\":{m:.1},\"labels\":{labels:?}}}"
        ));
        m
    };

    for s in c3_shapes() {
        let tag = s.label;
        let x = unit(s.x_len(), 1);
        let w = unit(s.w_len(), 2);
        let b = unit(s.cout, 3);
        let g = unit(s.g_len(), 4);
        let token = DispatchFailureCell::new();

        // ---- fwd の 3 dispatch ----
        let wshape = s.w_shape();
        let bshape = [s.cout];
        let plan = plan_conv2d_forward_device(
            &s.x_shape(),
            x.len(),
            ViewSpec {
                shape: &wshape,
                offset: 0,
                buf_len: w.len(),
            },
            Some(ViewSpec {
                shape: &bshape,
                offset: 0,
                buf_len: b.len(),
            }),
            &s.params(),
            Activation::Relu,
        )
        .expect("plan");
        let sg = plan
            .simdgroup(ConvSimdgroupGate {
                apple7: ctx.caps().metal_apple7_supported,
                enabled: true,
            })
            .expect("C3 は適格");
        let geo = sg.geometry;
        let x_buf = MetalBuffer::new_with_data(&ctx, &x).expect("x");
        let w_buf = MetalBuffer::new_with_data(&ctx, &w).expect("w");
        let b_buf = MetalBuffer::new_with_data(&ctx, &b).expect("b");
        let col = MetalBuffer::new_zeroed(&ctx, geo.col_numel()).expect("col");
        let cmat = MetalBuffer::new_zeroed(&ctx, geo.cout_cols_numel()).expect("cmat");
        let nchw = MetalBuffer::new_zeroed(&ctx, plan.out_numel).expect("nchw");
        let c = sg.gemm;
        let planned = gemm
            .plan_strided_tiled(
                &ctx,
                w_buf.len(),
                c.a_offset,
                c.a_layout,
                col.len(),
                c.b_offset,
                c.b_layout,
                cmat.len(),
                c.m,
                c.n,
                c.k,
            )
            .expect("plan gemm");
        let shape = ConvReorderShape {
            n_batch: geo.n_batch,
            cout: geo.cout,
            k_g: geo.k_g,
            p: geo.p,
            col_ld: geo.col_ld,
        };
        let t_im = measure("fwd_kmajor_im2col", tag, &|| {
            ic.encode_im2col_kmajor_tracked(&ctx, &x_buf, &col, &sg.dims, geo.col_ld, &token)
                .expect("im2col");
        });
        let t_gemm = measure("fwd_simdgroup_gemm", tag, &|| {
            gemm.encode_strided_tiled_planned_tracked(
                &ctx,
                "conv_fwd_simdgroup_gemm",
                &planned,
                &w_buf,
                &col,
                &cmat,
                &token,
            )
            .expect("gemm");
        });
        let reorder = ic
            .prepare_conv_cols_to_nchw(&cmat, &nchw, Some((&b_buf, 0)), shape)
            .expect("prepare reorder");
        let t_re = measure("fwd_cols_to_nchw_bias_relu", tag, &|| {
            ic.encode_conv_cols_to_nchw_tracked(&ctx, &reorder, true, &token)
                .expect("reorder");
        });
        emit(format!(
            "{{\"stage\":\"fwd_three_dispatch_sum\",\"shape\":\"{tag}\",\"sum_us\":{:.1}}}",
            t_im + t_gemm + t_re
        ));

        // ---- dX の 3 dispatch ----
        let gshape = s.g_shape();
        let bplan = plan_conv2d_backward_input_device(
            ViewSpec {
                shape: &wshape,
                offset: 0,
                buf_len: w.len(),
            },
            ViewSpec {
                shape: &gshape,
                offset: 0,
                buf_len: g.len(),
            },
            &s.x_shape(),
            &s.params(),
        )
        .expect("bplan");
        let bsg = bplan
            .simdgroup(ConvSimdgroupGate {
                apple7: ctx.caps().metal_apple7_supported,
                enabled: true,
            })
            .expect("C3 dX は適格");
        let bgeo = bsg.geometry;
        let g_buf = MetalBuffer::new_with_data(&ctx, &g).expect("g");
        let g_cols = MetalBuffer::new_zeroed(&ctx, bgeo.cout_cols_numel()).expect("g_cols");
        let d_col = MetalBuffer::new_zeroed(&ctx, bgeo.col_numel()).expect("d_col");
        let dx = MetalBuffer::new_zeroed(&ctx, bplan.in_numel).expect("dx");
        let bc = bsg.gemm;
        let bplanned = gemm
            .plan_strided_tiled(
                &ctx,
                w_buf.len(),
                bc.a_offset,
                bc.a_layout,
                g_cols.len(),
                bc.b_offset,
                bc.b_layout,
                d_col.len(),
                bc.m,
                bc.n,
                bc.k,
            )
            .expect("plan gemm dx");
        let bshape_r = ConvReorderShape {
            n_batch: bgeo.n_batch,
            cout: bgeo.cout,
            k_g: bgeo.k_g,
            p: bgeo.p,
            col_ld: bgeo.col_ld,
        };
        let g_reorder = ic
            .prepare_conv_nchw_to_cols(&g_buf, 0, &g_cols, bshape_r)
            .expect("prepare g reorder");
        let d_re = measure("dx_nchw_to_cols", tag, &|| {
            ic.encode_conv_nchw_to_cols_tracked(&ctx, &g_reorder, &token)
                .expect("g reorder");
        });
        let d_gemm = measure("dx_simdgroup_gemm", tag, &|| {
            gemm.encode_strided_tiled_planned_tracked(
                &ctx,
                "conv_dx_simdgroup_gemm",
                &bplanned,
                &w_buf,
                &g_cols,
                &d_col,
                &token,
            )
            .expect("gemm dx");
        });
        let d_c2i = measure("dx_kmajor_col2im", tag, &|| {
            ic.encode_col2im_kmajor_tracked(&ctx, &d_col, &dx, &bsg.dims, bgeo.col_ld, &token)
                .expect("col2im");
        });
        emit(format!(
            "{{\"stage\":\"dx_three_dispatch_sum\",\"shape\":\"{tag}\",\"sum_us\":{:.1}}}",
            d_re + d_gemm + d_c2i
        ));

        // ---- 全体の新旧（同じバイナリで切り替え。conv だけの encode の GPU 時間の合計）----
        for (arm, on) in [("new", true), ("old", false)] {
            rt::set_enabled(on);
            let xd = upload(&ops, &x, &s.x_shape());
            let wd = upload(&ops, &w, &s.w_shape());
            let bd = upload(&ops, &b, &[s.cout]);
            let gd = upload(&ops, &g, &s.g_shape());
            measure(&format!("fwd_whole_{arm}"), tag, &|| {
                let y = ops
                    .conv2d_forward_device_tracked(
                        &xd,
                        DeviceBufferView::new(&wd, 0, &s.w_shape()).expect("w"),
                        Some(DeviceBufferView::new(&bd, 0, &[s.cout]).expect("b")),
                        &s.params(),
                        Activation::Relu,
                        &token,
                    )
                    .expect("fwd");
                drop(y);
            });
            measure(&format!("dx_whole_{arm}"), tag, &|| {
                let d = ops
                    .conv2d_backward_input_device_tracked(
                        DeviceBufferView::new(&wd, 0, &s.w_shape()).expect("w"),
                        DeviceBufferView::new(&gd, 0, &s.g_shape()).expect("g"),
                        &s.x_shape(),
                        &s.params(),
                        &token,
                    )
                    .expect("dx");
                drop(d);
            });
        }
        rt::set_enabled(true);
    }
}
