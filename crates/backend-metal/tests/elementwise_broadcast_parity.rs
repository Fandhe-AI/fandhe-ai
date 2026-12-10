//! `MetalBackendOps::add`／`mul` の GPU 側 broadcast 経路の実機 parity。
//! 参照は `fandhe_ai_tensor_core` の `broadcast_with` → `contiguous()` → 要素ごと演算。
//! 加算・乗算は IEEE f32 の 1 演算なので bit 一致（NaN はクラス一致）で判定する。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --test elementwise_broadcast_parity -- --ignored`
#![cfg(target_os = "macos")]

use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

fn fill(n: usize, salt: usize) -> Vec<f32> {
    const SPECIAL: [f32; 5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0];
    (0..n)
        .map(|i| {
            if (i + salt).is_multiple_of(13) {
                SPECIAL[(i / 13 + salt) % SPECIAL.len()]
            } else {
                ((i * 31 + salt * 7) % 97) as f32 * 0.25 - 12.0
            }
        })
        .collect()
}

fn check(a_shape: &[usize], b_shape: &[usize]) {
    let ops = MetalBackendOps::new();
    let a = Tensor::new(fill(a_shape.iter().product(), 1), a_shape).unwrap();
    let b = Tensor::new(fill(b_shape.iter().product(), 2), b_shape).unwrap();
    let (ab, bb) = a.broadcast_with(&b).unwrap();
    let (ac, bc) = (ab.contiguous(), bb.contiguous());
    let (xs, ys) = (ac.as_slice().unwrap(), bc.as_slice().unwrap());

    for is_add in [true, false] {
        let got = if is_add {
            ops.add(&a, &b)
        } else {
            ops.mul(&a, &b)
        }
        .unwrap();
        assert_eq!(got.shape(), ab.shape());
        let got = got.contiguous();
        for (i, g) in got.as_slice().unwrap().iter().enumerate() {
            let w = if is_add { xs[i] + ys[i] } else { xs[i] * ys[i] };
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "a={a_shape:?} b={b_shape:?} add={is_add} i={i}: {g} vs {w}"
            );
        }
    }
}

#[test]
#[ignore = "Metal 実機が必要"]
fn broadcast_matches_host_materialization() {
    check(&[64, 128, 256], &[64, 1, 256]);
    check(&[5, 7], &[7]);
    check(&[5, 7], &[1, 7]);
    check(&[5, 1], &[1, 9]);
    check(&[], &[11]);
    check(&[2, 3, 4], &[4]);
    check(&[0, 3], &[3]);
    // #5042（32bit 添字）: C3 形・stride 0 の軸・rank 4・numel 1・rank 8。
    // 参照（ホストで実体化して 1 演算）は IEEE f32 1 演算の bit 値。添字が選ぶ要素以外は
    // 旧 64bit 版 MSL と同一なので、参照と bit 一致なら旧版とも bit 一致する。
    check(&[64, 128, 135], &[64, 1, 135]);
    check(&[64, 128, 135], &[135]);
    check(&[64, 1, 135], &[64, 128, 1]);
    check(&[3, 4, 5, 6], &[4, 1, 6]);
    check(&[2, 1, 3, 5], &[1, 4, 1, 1]);
    check(&[1], &[1, 1, 1, 1]);
    check(&[1, 1, 1], &[1]);
    check(&[2, 1, 3, 1, 2, 1, 3, 2], &[1, 5, 1, 4, 1, 3, 1, 1]);
}
