//! `CudaBackendOps::max_pool2d_forward_device_tracked`・`max_pool2d_backward_device_tracked` の
//! 実機必須テスト（イシュー #4504。親 #4487。承認済み移設 CU-9・CU-7。
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md`）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test max_pool2d_device_real_device -- --ignored --nocapture
//! ```
//!
//! # 判定
//! 比較先は同じ `CudaBackendOps` を使う Tape（`Var::max_pool2d` → `backward`。`Op::MaxPool2d` の VJP）の
//! 値と dX。`loss = sum(max_pool2d(x).0 * G)` で上流勾配がちょうど `G` になるので、部品へ同じ `G` を
//! 渡し `to_bits()` の完全一致（NaN はクラス一致）で比べる。tolerance・baseline は変えない。
//! 本テストは部品単体の同一デバイス比較で、Conv→Pool チェーン全体の比較は #4503・#4509（`fit_on` 側は #4510）に委ねる。
//! ローカル GPU での参考実行は「実機検証済み」とは扱わない（正式な記録は #4509）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, Pool2dParams, Tensor, pool2d_out_shape,
};

fn ops() -> CudaBackendOps {
    CudaBackendOps::new(0)
}

fn dev(ops: &CudaBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(ops: &CudaBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.memory_ops()
        .unwrap()
        .download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn same(x: &f32, y: &f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same(x, y), "{what} idx {i}: {x} vs {y}");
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
    // N=1, C>1
    Case { n: 1, c: 5, h: 8, w: 8, k: [2, 2], stride: Some([2, 2]), pad: [0, 0], dil: [1, 1] },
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

/// 同一デバイスの Tape の forward 値と dX（上流勾配は `g`）。
fn tape_run(c: &Case, x: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let tape = Tape::new_with_ops(Box::new(ops()));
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
    let o = ops();
    let token = DispatchFailureCell::new();
    let p = c.params();
    let xd = dev(&o, x, &c.x_shape());
    let gd = dev(&o, g, &c.g_shape());
    // 形状配列は step の外で用意する（未準備の backward は転送せず拒否される）。
    o.prepare_max_pool2d_device(&c.x_shape(), &p).unwrap();
    let y = o
        .max_pool2d_forward_device_tracked(&xd, &p, &token)
        .unwrap();
    assert_eq!(y.shape(), c.g_shape().as_slice());
    let dx = o
        .max_pool2d_backward_device_tracked(view(&xd), view(&gd), &p, &token)
        .unwrap();
    assert_eq!(dx.shape(), c.x_shape().as_slice());
    (read(&o, &y), read(&o, &dx))
}

fn check(c: &Case, x: &[f32], g: &[f32], what: &str) {
    let (ty, tdx) = tape_run(c, x, g);
    let (py, pdx) = part_run(c, x, g);
    assert_bits(&py, &ty, &format!("{what} forward"));
    assert_bits(&pdx, &tdx, &format!("{what} dX"));
}

#[test]
#[ignore = "CUDA 実機必須"]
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

/// 同値（先勝ち）・NaN・±inf・-0.0 を含む入力と勾配、全同値。
#[test]
#[ignore = "CUDA 実機必須"]
fn ties_nan_inf_signed_zero_match_tape_bits() {
    for (i, c) in CASES.iter().enumerate() {
        let xn: usize = c.x_shape().iter().product();
        let gn: usize = c.g_shape().iter().product();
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
        check(
            c,
            &vec![1.5; xn],
            &fill(7, gn),
            &format!("all-tie case {i}"),
        );
    }
}

/// backward の `input`・`g` を、offset ≠ 0 の部分ビュー（大きいバッファの中）で渡す。
#[test]
#[ignore = "CUDA 実機必須"]
fn backward_accepts_offset_views() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for (i, c) in CASES.iter().enumerate() {
        let xn: usize = c.x_shape().iter().product();
        let gn: usize = c.g_shape().iter().product();
        let x = fill(200 + i as u64, xn);
        let g = fill(300 + i as u64, gn);
        let (_, tdx) = tape_run(c, &x, &g);

        let (x_pad, g_pad) = (13usize, 7usize);
        let mut xb = vec![9.0f32; x_pad];
        xb.extend_from_slice(&x);
        xb.extend(std::iter::repeat_n(9.0, 5));
        let mut gb = vec![-3.0f32; g_pad];
        gb.extend_from_slice(&g);
        gb.extend(std::iter::repeat_n(-3.0, 3));
        let xd = dev(&o, &xb, &[xb.len()]);
        let gd = dev(&o, &gb, &[gb.len()]);
        let (xs, gs) = (c.x_shape(), c.g_shape());
        let xv = DeviceBufferView::new(&xd, x_pad, &xs).unwrap();
        let gv = DeviceBufferView::new(&gd, g_pad, &gs).unwrap();
        o.prepare_max_pool2d_device(&xs, &c.params()).unwrap();
        let dx = o
            .max_pool2d_backward_device_tracked(xv, gv, &c.params(), &token)
            .unwrap();
        assert_bits(&read(&o, &dx), &tdx, &format!("offset view case {i}"));
    }
}

/// 形状の異なる呼び出しを交互・増加順・減少順に繰り返し、同期前に複数回積んでから読む
/// （scratch の拡張・退避・形状配列キャッシュのヒット／ミス・fence の経路）。
#[test]
#[ignore = "CUDA 実機必須"]
fn interleaved_shapes_reuse_workspace_and_match_tape_bits() {
    let o = ops();
    let token = DispatchFailureCell::new();
    // 増加 → 交互 → 減少。
    let order: Vec<usize> = [
        0, 1, 2, 3, 4, 5, 6, 7, 6, 0, 7, 1, 2, 1, 0, 5, 4, 3, 2, 1, 0,
    ]
    .into_iter()
    .collect();
    // 先に全ケースの Tape 参照結果と入力バッファを用意する（tape_run は同じ ordinal で
    // ホスト同期するため、常駐呼び出しの間に挟むと「同期前に積む」状況が崩れる）。
    let mut prepared = Vec::new();
    for (step, &ci) in order.iter().enumerate() {
        let c = &CASES[ci];
        let xn: usize = c.x_shape().iter().product();
        let gn: usize = c.g_shape().iter().product();
        let x = fill(400 + step as u64, xn);
        let g = fill(500 + step as u64, gn);
        let (ty, tdx) = tape_run(c, &x, &g);
        let xd = dev(&o, &x, &c.x_shape());
        let gd = dev(&o, &g, &c.g_shape());
        prepared.push((c, xd, gd, ty, tdx, step));
    }
    // 形状配列は step の外で全ケース分を先に用意する（以降の積み込みは H2D を作らない）。
    // 冪等: 同じ形状を 2 回準備しても害がない。
    for c in CASES {
        o.prepare_max_pool2d_device(&c.x_shape(), &c.params())
            .unwrap();
        o.prepare_max_pool2d_device(&c.x_shape(), &c.params())
            .unwrap();
    }
    // 読み戻しを挟まず常駐呼び出しだけを積む。
    let mut pending = Vec::new();
    for (c, xd, gd, ty, tdx, step) in prepared {
        let p = c.params();
        let y = o
            .max_pool2d_forward_device_tracked(&xd, &p, &token)
            .unwrap();
        let dx = o
            .max_pool2d_backward_device_tracked(view(&xd), view(&gd), &p, &token)
            .unwrap();
        pending.push((y, dx, xd, gd, ty, tdx, step));
    }
    // 同期前に積んだ全結果を最後にまとめて読む。
    for (y, dx, _xd, _gd, ty, tdx, step) in pending {
        assert_bits(&read(&o, &y), &ty, &format!("step {step} forward"));
        assert_bits(&read(&o, &dx), &tdx, &format!("step {step} dX"));
    }
}

/// 感度テスト（空振り防止）: 結果の 1 要素を変えると比較が必ず落ちる。
#[test]
#[ignore = "CUDA 実機必須"]
fn comparison_detects_single_element_change() {
    let c = &CASES[1];
    let xn: usize = c.x_shape().iter().product();
    let gn: usize = c.g_shape().iter().product();
    let x = fill(1, xn);
    let g = fill(2, gn);
    let (_, tdx) = tape_run(c, &x, &g);
    let (_, pdx) = part_run(c, &x, &g);
    assert!(tdx.iter().zip(&pdx).all(|(a, b)| same(a, b)));
    let mut bad = pdx.clone();
    bad[3] = f32::from_bits(bad[3].to_bits() ^ 1);
    assert!(!tdx.iter().zip(&bad).all(|(a, b)| same(a, b)));
}

/// N=0 の空出力は空バッファを返す。
#[test]
#[ignore = "CUDA 実機必須"]
fn empty_batch_returns_empty_buffers() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    let x = dev(&o, &[], &[0, 3, 4, 4]);
    let y = o.max_pool2d_forward_device_tracked(&x, &p, &token).unwrap();
    assert_eq!(y.shape(), &[0, 3, 2, 2]);
    let g = dev(&o, &[], &[0, 3, 2, 2]);
    let dx = o
        .max_pool2d_backward_device_tracked(view(&x), view(&g), &p, &token)
        .unwrap();
    assert_eq!(dx.shape(), &[0, 3, 4, 4]);
}

/// 書き込み前の型付きエラー（panic しない）。
#[test]
#[ignore = "CUDA 実機必須"]
fn rejects_invalid_shapes_without_panic() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    // rank 不一致
    let x3 = dev(&o, &[0.0; 8], &[2, 2, 2]);
    assert!(
        o.max_pool2d_forward_device_tracked(&x3, &p, &token)
            .is_err()
    );
    assert!(
        o.max_pool2d_backward_device_tracked(view(&x3), view(&x3), &p, &token)
            .is_err()
    );
    // g の shape 不一致
    let x = dev(&o, &[0.0; 16], &[1, 1, 4, 4]);
    let g_bad = dev(&o, &[0.0; 9], &[1, 1, 3, 3]);
    let r = o.max_pool2d_backward_device_tracked(view(&x), view(&g_bad), &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
    // 窓が入力より大きい（空窓）
    let p_big = Pool2dParams::new([5, 5], None, [0, 0], [1, 1]).unwrap();
    assert!(
        o.max_pool2d_forward_device_tracked(&x, &p_big, &token)
            .is_err()
    );
    let g_ok = dev(&o, &[0.0; 4], &[1, 1, 2, 2]);
    assert!(
        o.max_pool2d_backward_device_tracked(view(&x), view(&g_ok), &p_big, &token)
            .is_err()
    );
    // 別デバイス序数のバッファ（ordinal 違い）は DeviceMismatch 相当の型付きエラー。
    // （ordinal 1 が存在しない環境でも backend 構築だけで panic しない。）
    let o1 = CudaBackendOps::new(1);
    let r = o1.max_pool2d_forward_device_tracked(&x, &p, &token);
    assert!(matches!(r, Err(BackendError::DeviceMismatch)));
}

/// 未準備の形状の backward は step 中に転送せず型付きエラーで拒否し、準備後は成功する
/// （16 件超の形状を準備しても追い出されず、後続の呼び出しで再転送が起きない構造）。
#[test]
#[ignore = "CUDA 実機必須"]
fn unprepared_shape_is_rejected_and_many_shapes_stay_prepared() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    // 他のテストと共有しない形状（ホスト・デバイスのキャッシュはプロセス内で共有される）。
    let xs = [1, 1, 62, 62];
    let x = dev(&o, &vec![0.5; 62 * 62], &xs);
    let gs = pool2d_out_shape(&xs, &p).unwrap();
    let g = dev(&o, &vec![1.0; gs.iter().product()], &gs);
    let r = o.max_pool2d_backward_device_tracked(view(&x), view(&g), &p, &token);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    o.prepare_max_pool2d_device(&xs, &p).unwrap();
    // 20 種類（旧キャッシュ上限 16 超）の形状を準備しても、最初の形状は準備済みのまま。
    for w in 20..40usize {
        o.prepare_max_pool2d_device(&[1, 1, w, w], &p).unwrap();
    }
    o.max_pool2d_backward_device_tracked(view(&x), view(&g), &p, &token)
        .unwrap();
}
