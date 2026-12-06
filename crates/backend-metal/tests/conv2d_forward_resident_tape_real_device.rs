//! tape の `Var::conv1d`／`Var::conv2d` 順伝播を常駐経路（`__set_conv_forward_resident_enabled(true)`）へ
//! 回したときの実機テスト（設計 `docs/metal-conv-backward-tape-resident-design.md` §15）。macOS 実機でのみ
//! コンパイル・実行する（`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は同じ `Tape` 上のスイッチ OFF（従来合成）の出力。`to_bits()` で比べる（NaN はクラス一致）。
//! bit 不一致でも tolerance は緩めない（所有者へ戻す）。常駐経路が黙って従来経路へ戻っていないことも確認する。
//!
//! # 未検証
//! 作成時点で Metal 実機では実行していない（Mac mini で別途実行する）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv2d_forward_resident_tape_real_device -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_forward_resident::conv2d_forward_resident_unchecked;
use fandhe_ai_backend_metal::{
    __conv_forward_resident_enabled, __set_conv_forward_resident_enabled, MetalBackendOps,
};
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor, conv2d_out_shape};

fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// drop でスイッチを設定前の値へ戻す。
struct ResidentGuard(bool);
impl ResidentGuard {
    fn set(on: bool) -> Self {
        let prev = __conv_forward_resident_enabled();
        __set_conv_forward_resident_enabled(on);
        Self(prev)
    }
}
impl Drop for ResidentGuard {
    fn drop(&mut self) {
        __set_conv_forward_resident_enabled(self.0);
    }
}

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

fn assert_bits(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
    let bad: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| !(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())))
        .map(|(i, (x, y))| (i, *x, *y))
        .collect();
    assert!(
        bad.is_empty(),
        "{ctx}: {} 要素が bit 不一致（最初の 3 件: {:?}）",
        bad.len(),
        &bad[..bad.len().min(3)]
    );
}

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    cin: usize,
    h: usize,
    w: usize,
    cout: usize,
    k: [usize; 2],
    pad: [usize; 2],
    groups: usize,
}

fn tape_forward(c: &Case, x: &Tensor<f32>, w: &Tensor<f32>, bias: &[f32]) -> Vec<f32> {
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
    let xv = tape.var(x);
    let wv = tape.var(w);
    let bv = tape.var(&Tensor::new(bias.to_vec(), &[c.cout]).unwrap());
    let y = xv
        .conv2d(&wv, Some(&bv), [1, 1], c.pad, [1, 1], c.groups)
        .unwrap();
    y.value().contiguous().as_slice().unwrap().to_vec()
}

fn compare(c: &Case, seed: u64, special: bool, ctx: &str) {
    let p = Conv2dParams::new(c.k, [1, 1], c.pad, [1, 1], c.groups).unwrap();
    let x = Tensor::new(
        rand_vec(seed, c.n * c.cin * c.h * c.w),
        &[c.n, c.cin, c.h, c.w],
    )
    .unwrap();
    let w_shape = [c.cout, c.cin / c.groups, c.k[0], c.k[1]];
    let mut wd = rand_vec(seed + 1, w_shape.iter().product());
    let mut bias = rand_vec(seed + 2, c.cout);
    if special {
        wd[0] = -0.0;
        wd[1] = f32::NAN;
        wd[2] = f32::INFINITY;
        wd[3] = f32::from_bits(1);
        bias[0] = f32::NEG_INFINITY;
        bias[1] = -0.0;
    }
    let w = Tensor::new(wd, &w_shape).unwrap();

    let reference = {
        let _g = ResidentGuard::set(false);
        tape_forward(c, &x, &w, &bias)
    };
    let resident = {
        let _g = ResidentGuard::set(true);
        tape_forward(c, &x, &w, &bias)
    };
    assert_bits(&resident, &reference, ctx);

    // 常駐経路が黙って従来経路へ戻っていないこと（`Some` を返す）。
    let ops = MetalBackendOps::new();
    let out_shape = conv2d_out_shape(x.shape(), &w_shape, &p).unwrap();
    let b = Tensor::new(bias.clone(), &[c.cout]).unwrap();
    let direct = conv2d_forward_resident_unchecked(&ops, &x, &w, Some(&b), &p, &out_shape)
        .unwrap()
        .unwrap_or_else(|| panic!("{ctx}: 常駐経路が Ok(None)（従来経路へ戻る）"));
    assert_bits(
        direct.contiguous().as_slice().unwrap(),
        &reference,
        &format!("{ctx} unchecked"),
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn gate_defaults_on_and_switch_toggles() {
    let _s = serialize();
    assert!(MetalBackendOps::new().conv2d_forward_prefers_resident());
    let _g = ResidentGuard::set(false);
    assert!(!MetalBackendOps::new().conv2d_forward_prefers_resident());
}

/// C3 形（N=64・Cin=64・Cout=128・L=256。conv1d は `[N, C, 1, L]` の conv2d と同じ経路）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn c3_shapes_resident_matches_tape_bitwise() {
    let _s = serialize();
    for k in [3usize, 5, 7] {
        let c = Case {
            n: 64,
            cin: 64,
            h: 1,
            w: 256,
            cout: 128,
            k: [1, k],
            pad: [0, k / 2],
            groups: 1,
        };
        compare(&c, 100 + k as u64, false, &format!("C3 k={k}"));
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn special_values_and_groups_resident_matches_tape_bitwise() {
    let _s = serialize();
    #[rustfmt::skip]
    let cases = [
        Case { n: 3, cin: 4, h: 1, w: 37, cout: 6, k: [1, 5], pad: [0, 2], groups: 1 },
        Case { n: 2, cin: 4, h: 9, w: 7, cout: 6, k: [3, 3], pad: [1, 1], groups: 2 },
        Case { n: 5, cin: 3, h: 1, w: 70, cout: 70, k: [1, 3], pad: [0, 1], groups: 1 },
    ];
    for (i, c) in cases.iter().enumerate() {
        compare(c, 7 + i as u64, true, &format!("special case={i}"));
    }
}
