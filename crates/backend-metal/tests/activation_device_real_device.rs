//! `MetalBackendOps::activation_forward_device_tracked`・`activation_backward_device_tracked`
//! （Sigmoid・Tanh・GELU 誤差関数版）の実機必須テスト（イシュー #4522。親 #4488。承認記録
//! `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15）。macOS 実機（Apple Silicon）でのみ
//! コンパイル・実行する（`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は同じ `MetalBackendOps` を使う Tape（`Var::sigmoid`／`tanh`／`gelu`）の forward 値と dX。
//! `loss = sum(act(x) * G)` で上流勾配がちょうど `G` になるので、部品へ同じ `G` を渡し `to_bits()` の
//! 完全一致（NaN はクラス一致）で比べる。不一致数と最大絶対差は標準出力へ出す（`--nocapture`）。
//!
//! 既定は bit 一致。**Mac で bit 不一致を実測して記録した（機材, 活性化, 形状）だけ** REQ-2 統一複合判定
//! （`composite_close_f32`。全要素合格が必須。非有限は不合格）へ切り替える（イシュー #4576・所有者決定
//! 2026-11-28。tolerance・判定式は不変）。対象は Sigmoid の forward と、それに由来する dX だけで、Tanh・GELU・
//! `special_values_match_tape_bits`・`offset_views`・`many_calls` は bit 一致のまま。原因は、Tape が macOS の
//! `expf`（正しく丸められない入力が約 0.05% ある）を使い、常駐チェーンは正しく丸める `exp`
//! （`activation_soft_model`・`shaders/activation_chain_soft_f64.metal`）を使うこと。
//! 全構成の集計を 1 回の実行で出し切るため、`check` は落とさず集計を返し、各テストが最後に判定する。
//! 記録は `docs/backend-metal-resident-stage23-unsafe-audit.md` §23.10。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test activation_device_real_device -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::tolerance::composite_close_f32;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, Device, DeviceMatrixLayout, DeviceProvider,
    DispatchFailureCell, Tensor,
};

fn ops() -> MetalBackendOps {
    MetalBackendOps::new()
}

fn dev(ops: &MetalBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.synchronize_device().expect("synchronize_device");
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

/// 比較結果の集計。bit 不一致数・最大絶対差・最大相対誤差・REQ-2 統一複合判定の外れ件数。
/// 非有限（NaN・inf）の食い違いは誤差を無限大として数え、同じ NaN・同符号の inf も REQ-2 では不合格。
#[derive(Default, Clone, Debug)]
struct Tally {
    n: usize,
    bit_mismatch: usize,
    max_abs: f64,
    max_rel: f64,
    req2_fail: usize,
}

impl Tally {
    fn merge(&mut self, o: &Tally) {
        self.n += o.n;
        self.bit_mismatch += o.bit_mismatch;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.max_rel = self.max_rel.max(o.max_rel);
        self.req2_fail += o.req2_fail;
    }
}

/// 不一致の集計を出力して返す（落とさない）。
fn count_bits(a: &[f32], b: &[f32], what: &str) -> Tally {
    assert_eq!(a.len(), b.len(), "{what}: len");
    let mut t = Tally {
        n: a.len(),
        ..Tally::default()
    };
    for (x, y) in a.iter().zip(b) {
        if !same(x, y) {
            t.bit_mismatch += 1;
            let d = (f64::from(*x) - f64::from(*y)).abs();
            if d.is_finite() {
                t.max_abs = t.max_abs.max(d);
                t.max_rel = t
                    .max_rel
                    .max(d / f64::from(x.abs()).max(f64::from(y.abs())).max(1e-12));
            } else {
                t.max_abs = f64::INFINITY;
                t.max_rel = f64::INFINITY;
            }
        }
        if !(x.is_finite() && y.is_finite() && composite_close_f32(*x, *y)) {
            t.req2_fail += 1;
        }
    }
    println!(
        "[{what}] n={} mismatches={} max_abs_diff={:e} max_rel_err={:e} req2_fail={}",
        t.n, t.bit_mismatch, t.max_abs, t.max_rel, t.req2_fail
    );
    t
}

/// Mac で bit 不一致を実測して記録した（機材キー, 活性化名, 形状）。ここに無い組は bit 一致を要求する
/// （未実測の機材・構成を緩めない。別機材の実測を流用しない）。キーは `"metal:<MTLDevice.name>"`。
/// 対象は Sigmoid の forward と、その `y` のずれに由来する dX（同じ構成として扱う。#4576・所有者決定
/// 2026-11-28）。判定式・tolerance は変えない。実測値は監査記録 §23.10。
const REQ2_MEASURED: &[(&str, &str, (usize, usize))] = &[
    // Mac mini（Apple M4）の実測: bit 不一致 42 件（n=17920）・REQ-2 外れ 0。ほかの形状は bit 一致。
    ("metal:Apple M4", "sigmoid", (64, 70)),
];

/// 機材キー（`MetalDeviceProvider::select` → `DeviceInfo::name`）。取れないときは `"metal:unknown"`。
fn device_key() -> String {
    match fandhe_ai_backend_metal::MetalDeviceProvider::new().select(Device::Metal) {
        Ok(info) => format!("metal:{}", info.name),
        Err(_) => "metal:unknown".to_string(),
    }
}

/// 1 要素でも bit が違えば落とす（`Cmp::BitExact`）。
fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(
        count_bits(a, b, what).bit_mismatch,
        0,
        "{what}: bit mismatch"
    );
}

/// 決定的な擬似乱数列（xorshift）。`[-4, 4)`。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 8.0
        })
        .collect()
}

const ACTS: [(Activation, &str); 3] = [
    (Activation::Sigmoid, "sigmoid"),
    (Activation::Tanh, "tanh"),
    (Activation::Gelu, "gelu"),
];

const SHAPES: [(usize, usize); 4] = [(1, 1), (3, 5), (16, 33), (64, 70)];

/// 同一デバイスの Tape の forward 値と dX（上流勾配は `g`。論理形 `[rows, cols]` 行優先）。
fn tape_run(act: Activation, x: &[f32], g: &[f32], shape: (usize, usize)) -> (Vec<f32>, Vec<f32>) {
    let dims = [shape.0, shape.1];
    let tape = Tape::new_with_ops(Box::new(ops()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &dims).unwrap());
    let y = match act {
        Activation::Sigmoid => xv.sigmoid(),
        Activation::Tanh => xv.tanh(),
        Activation::Gelu => xv.gelu().unwrap(),
        _ => unreachable!(),
    };
    let yv = y.value().contiguous().as_slice().unwrap().to_vec();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &dims).unwrap());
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

/// `g`（論理 `[rows, cols]` 行優先）を転置して格納形 `[cols, rows]` にする。
fn transpose_store(g: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; g.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = g[r * cols + c];
        }
    }
    t
}

/// backward の `src`: Sigmoid・Tanh は forward 出力、GELU は前活性値。
fn bwd_src<'a>(act: Activation, x: &'a [f32], y: &'a [f32]) -> &'a [f32] {
    if matches!(act, Activation::Gelu) {
        x
    } else {
        y
    }
}

/// 部品の forward 値と dX（`g_transposed` なら `g` を転置格納して `Transposed` で渡す）。
fn part_run(
    act: Activation,
    x: &[f32],
    g: &[f32],
    shape: (usize, usize),
    g_transposed: bool,
) -> (Vec<f32>, Vec<f32>) {
    let o = ops();
    let token = DispatchFailureCell::new();
    let dims = [shape.0, shape.1];
    let xd = dev(&o, x, &dims);
    let y = o
        .activation_forward_device_tracked(act, view(&xd), &token)
        .unwrap();
    assert_eq!(y.shape(), &dims);
    let yv = read(&o, &y);
    let src = if matches!(act, Activation::Gelu) {
        xd
    } else {
        y
    };
    let (gd, layout) = if g_transposed {
        (
            dev(
                &o,
                &transpose_store(g, shape.0, shape.1),
                &[shape.1, shape.0],
            ),
            DeviceMatrixLayout::Transposed,
        )
    } else {
        (dev(&o, g, &dims), DeviceMatrixLayout::RowMajor)
    };
    let dx = o
        .activation_backward_device_tracked(act, view(&gd), layout, view(&src), &token)
        .unwrap();
    assert_eq!(dx.shape(), &dims);
    (yv, read(&o, &dx))
}

/// 全構成を走査して集計を返す（落とさない。1 回の Mac 実行で全活性化・全形状・forward と dX の
/// 不一致を出し切るため。合否は呼び出し側が最後に判定する）。
fn check(
    act: Activation,
    name: &str,
    x: &[f32],
    g: &[f32],
    shape: (usize, usize),
    what: &str,
) -> Tally {
    let (ty, tdx) = tape_run(act, x, g, shape);
    let mut total = Tally::default();
    for g_transposed in [false, true] {
        let (py, pdx) = part_run(act, x, g, shape, g_transposed);
        let tag = format!("{name} {what} {shape:?} gT={g_transposed}");
        total.merge(&count_bits(&py, &ty, &format!("{tag} forward")));
        total.merge(&count_bits(&pdx, &tdx, &format!("{tag} dX")));
    }
    total
}

#[test]
#[ignore = "Metal 実機必須"]
fn random_cases_match_tape_bits() {
    let key = device_key();
    let mut failures = Vec::new();
    for (act, name) in ACTS {
        for (i, &shape) in SHAPES.iter().enumerate() {
            let n = shape.0 * shape.1;
            let t = check(
                act,
                name,
                &fill(10 + i as u64, n),
                &fill(50 + i as u64, n),
                shape,
                "random",
            );
            let req2 = REQ2_MEASURED.contains(&(key.as_str(), name, shape));
            println!(
                "[random {name} {shape:?}] key={key} judge={} n={} bit_mismatch={} max_abs={:e} max_rel={:e} req2_fail={}",
                if req2 { "Req2" } else { "Bits" },
                t.n,
                t.bit_mismatch,
                t.max_abs,
                t.max_rel,
                t.req2_fail
            );
            let (bad, what) = if req2 {
                (t.req2_fail, "REQ-2 外れ")
            } else {
                (t.bit_mismatch, "bit 不一致")
            };
            if bad != 0 {
                failures.push(format!("{name} {shape:?} ({key}): {what} {bad} 件"));
            }
        }
    }
    assert!(failures.is_empty(), "random: 判定外れ {failures:#?}");
}

/// 飽和域（Sigmoid の符号分岐）・0・NaN・±inf を含む入力。
#[test]
#[ignore = "Metal 実機必須"]
fn special_values_match_tape_bits() {
    let specials = [
        0.0f32,
        -0.0,
        20.0,
        -20.0,
        90.0,
        -90.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-3,
    ];
    let mut total = 0;
    for (act, name) in ACTS {
        let shape = (4, 5);
        let n = shape.0 * shape.1;
        let x: Vec<f32> = (0..n).map(|i| specials[i % specials.len()]).collect();
        total += check(act, name, &x, &fill(77, n), shape, "special").bit_mismatch;
    }
    assert_eq!(total, 0, "special: bit mismatch の合計");
}

/// forward・backward の入力を offset ≠ 0 の部分ビュー（大きいバッファの中）で渡す。
#[test]
#[ignore = "Metal 実機必須"]
fn offset_views_match_tape_bits() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for (act, name) in ACTS {
        let shape = (3, 5);
        let dims = [shape.0, shape.1];
        let n = shape.0 * shape.1;
        let x = fill(200, n);
        let g = fill(300, n);
        let (ty, tdx) = tape_run(act, &x, &g, shape);

        let (x_pad, g_pad, s_pad) = (13usize, 7usize, 5usize);
        let mut xb = vec![9.0f32; x_pad];
        xb.extend_from_slice(&x);
        xb.extend(std::iter::repeat_n(9.0, 5));
        let xd = dev(&o, &xb, &[xb.len()]);
        let xv = DeviceBufferView::new(&xd, x_pad, &dims).unwrap();
        let y = o
            .activation_forward_device_tracked(act, xv, &token)
            .unwrap();
        let yv = read(&o, &y);
        assert_bits(&yv, &ty, &format!("{name} offset forward"));

        let src_host = bwd_src(act, &x, &yv);
        let mut sb = vec![-2.0f32; s_pad];
        sb.extend_from_slice(src_host);
        sb.extend(std::iter::repeat_n(-2.0, 3));
        let mut gb = vec![-3.0f32; g_pad];
        gb.extend_from_slice(&g);
        gb.extend(std::iter::repeat_n(-3.0, 3));
        let sd = dev(&o, &sb, &[sb.len()]);
        let gd = dev(&o, &gb, &[gb.len()]);
        let sv = DeviceBufferView::new(&sd, s_pad, &dims).unwrap();
        let gv = DeviceBufferView::new(&gd, g_pad, &dims).unwrap();
        let dx = o
            .activation_backward_device_tracked(act, gv, DeviceMatrixLayout::RowMajor, sv, &token)
            .unwrap();
        assert_bits(&read(&o, &dx), &tdx, &format!("{name} offset dX"));
    }
}

/// 同期前に複数回積んでから読む（encode のみ・待たない契約）。
#[test]
#[ignore = "Metal 実機必須"]
fn many_calls_before_synchronize_match_tape_bits() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let mut prepared = Vec::new();
    for (step, &shape) in SHAPES.iter().enumerate() {
        let n = shape.0 * shape.1;
        let x = fill(400 + step as u64, n);
        let g = fill(500 + step as u64, n);
        let (ty, _) = tape_run(Activation::Tanh, &x, &g, shape);
        prepared.push((dev(&o, &x, &[shape.0, shape.1]), shape, ty));
    }
    let mut pending = Vec::new();
    for (xd, shape, ty) in prepared {
        let y = o
            .activation_forward_device_tracked(Activation::Tanh, view(&xd), &token)
            .unwrap();
        pending.push((y, xd, shape, ty));
    }
    for (y, _xd, shape, ty) in pending {
        assert_bits(&read(&o, &y), &ty, &format!("batched tanh {shape:?}"));
    }
}

/// 感度テスト（空振り防止）: 結果の 1 要素を変えると比較が必ず落ちる。
#[test]
#[ignore = "Metal 実機必須"]
fn comparison_detects_single_element_change() {
    let shape = (3, 5);
    let x = fill(1, 15);
    let g = fill(2, 15);
    let (ty, _) = tape_run(Activation::Tanh, &x, &g, shape);
    let (py, _) = part_run(Activation::Tanh, &x, &g, shape, false);
    assert!(ty.iter().zip(&py).all(|(a, b)| same(a, b)));
    let mut bad = py.clone();
    bad[3] = f32::from_bits(bad[3].to_bits() ^ 1);
    assert!(!ty.iter().zip(&bad).all(|(a, b)| same(a, b)));
}

/// 対応外の種別は書き込み前に `Unsupported`、`_into_tracked` は既定の `Unsupported`（フォールバックの合図）、
/// 空形状は空の出力を返す。
#[test]
#[ignore = "Metal 実機必須"]
fn rejects_unsupported_kinds_and_handles_empty() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let x = dev(&o, &[0.5; 6], &[2, 3]);
    for act in [Activation::None, Activation::Relu] {
        assert!(matches!(
            o.activation_forward_device_tracked(act, view(&x), &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            o.activation_backward_device_tracked(
                act,
                view(&x),
                DeviceMatrixLayout::RowMajor,
                view(&x),
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
    }
    let mut out = dev(&o, &[0.0; 6], &[2, 3]);
    assert!(matches!(
        o.activation_forward_device_into_tracked(Activation::Tanh, view(&x), &mut out, &token),
        Err(BackendError::Unsupported(_))
    ));
    // 形状不一致（src の論理形が g と違う）は型付きエラー。
    let bad = dev(&o, &[0.5; 6], &[3, 2]);
    assert!(
        o.activation_backward_device_tracked(
            Activation::Tanh,
            view(&x),
            DeviceMatrixLayout::RowMajor,
            view(&bad),
            &token
        )
        .is_err()
    );
    let empty = dev(&o, &[], &[0, 4]);
    let y = o
        .activation_forward_device_tracked(Activation::Gelu, view(&empty), &token)
        .unwrap();
    assert_eq!(y.shape(), &[0, 4]);
}
// ---- G2: GPU カーネルとホストモデルの全数照合（イシュー #4576） ----

/// `f(i) -> 一致したか` を並列に走査し、不一致数と最初の不一致位置を返す。
fn par_mismatches(n: usize, f: impl Fn(usize) -> bool + Sync) -> (usize, Option<usize>) {
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1);
    let chunk = n.div_ceil(threads);
    let f = &f;
    let res: Vec<(usize, Option<usize>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
                    let mut bad = 0;
                    let mut first = None;
                    for i in lo..hi {
                        if !f(i) {
                            bad += 1;
                            first.get_or_insert(i);
                        }
                    }
                    (bad, first)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        res.iter().map(|r| r.0).sum(),
        res.iter().filter_map(|r| r.1).min(),
    )
}

/// 全 2^32 の f32 ビット列（2^24 要素ずつ 256 回）を GPU の Sigmoid forward・3 種の backward へ通し、
/// ホストモデル（`activation_soft_model` の `Native`。`Soft` と bit 一致を単体テストで固定済み）と
/// bit 一致することを確かめる。GPU カーネルの MSL 転記ミス・コンパイラ最適化による差を検出する。
/// 上流勾配 `g` は固定の擬似乱数ビット列（NaN・inf・非正規数を含む全域）。
#[test]
#[ignore = "Metal 実機必須（全 2^32 入力。数分〜）"]
fn gpu_matches_soft_model_over_all_f32() {
    use fandhe_ai_backend_metal::activation_soft_model::{
        Native, gelu_bwd_bits, sigmoid_bits, sigmoid_bwd_bits, tanh_bwd_bits,
    };
    const CHUNK: usize = 1 << 24;
    let o = ops();
    let token = DispatchFailureCell::new();
    let dims = [4096usize, 4096];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let g_bits: Vec<u32> = (0..CHUNK)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        })
        .collect();
    let g_f32: Vec<f32> = g_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let gd = dev(&o, &g_f32, &dims);
    let mut totals = [0usize; 4];
    let names = ["sigmoid fwd", "sigmoid bwd", "tanh bwd", "gelu bwd"];
    for c in 0..256u64 {
        let x_bits: Vec<u32> = (0..CHUNK as u64).map(|i| ((c << 24) | i) as u32).collect();
        let x_f32: Vec<f32> = x_bits.iter().map(|&b| f32::from_bits(b)).collect();
        let xd = dev(&o, &x_f32, &dims);
        let y = o
            .activation_forward_device_tracked(Activation::Sigmoid, view(&xd), &token)
            .unwrap();
        let yv = read(&o, &y);
        let (bad, first) = par_mismatches(CHUNK, |i| {
            let want = sigmoid_bits::<Native>(x_bits[i]);
            yv[i].to_bits() == want || (yv[i].is_nan() && f32::from_bits(want).is_nan())
        });
        totals[0] += bad;
        if let Some(i) = first {
            println!("[{}] chunk {c} first bad x={:#010x}", names[0], x_bits[i]);
        }
        for (k, act) in [Activation::Sigmoid, Activation::Tanh, Activation::Gelu]
            .into_iter()
            .enumerate()
        {
            let dx = o
                .activation_backward_device_tracked(
                    act,
                    view(&gd),
                    DeviceMatrixLayout::RowMajor,
                    view(&xd),
                    &token,
                )
                .unwrap();
            let dv = read(&o, &dx);
            let (bad, first) = par_mismatches(CHUNK, |i| {
                let (g, v) = (g_bits[i], x_bits[i]);
                let want = match k {
                    0 => sigmoid_bwd_bits::<Native>(g, v),
                    1 => tanh_bwd_bits::<Native>(g, v),
                    _ => gelu_bwd_bits::<Native>(g, v),
                };
                dv[i].to_bits() == want || (dv[i].is_nan() && f32::from_bits(want).is_nan())
            });
            totals[k + 1] += bad;
            if let Some(i) = first {
                println!(
                    "[{}] chunk {c} first bad g={:#010x} v={:#010x}",
                    names[k + 1],
                    g_bits[i],
                    x_bits[i]
                );
            }
        }
    }
    for (n, t) in names.iter().zip(totals) {
        println!("[{n}] mismatches vs model = {t} / {}", 1u64 << 32);
    }
    assert_eq!(totals, [0; 4], "GPU とホストモデルの bit 不一致");
}
