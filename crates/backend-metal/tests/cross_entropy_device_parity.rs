//! イシュー #4365: `MetalBackendOps::cross_entropy_loss_device_tracked`／
//! `cross_entropy_loss_backward_device_tracked` の実機 parity。macOS 実機（Apple Silicon）でのみ
//! コンパイル・実行する（`#![cfg(target_os = "macos")]` + `#[ignore]`）。
//!
//! 参照は CPU 部品（`CpuBackendOps::cross_entropy_loss_device_tracked` 等。演算順は Tape 参照と同じ）。
//! 判定は REQ-2 統一複合判定（`fandhe_ai_backend_cpu::parity::compare` の `fail_count == 0`・
//! 非有限は fail）だけで、独自の許容式は書かない。bit 不一致の件数・最大差は出力するだけで判定に使わない
//! （`exp`／`log` がホスト libm と bit 一致する保証はないため。tolerance・baseline は不変）。
//! 非有限 logits は有限値と分けて比べる（無限大は符号まで、NaN はクラスで一致を要求）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test cross_entropy_device_parity -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::parity::compare;
use fandhe_ai_backend_metal::{__diagnostic_batch_counters_snapshot, MetalBackendOps};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;
use fandhe_ai_tensor_core::{BackendOps, DeviceBuffer, DispatchFailureCell, Tensor};

/// 診断カウンタ・共有 context を使うため、ファイル内のテストを直列化する。
fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn upload(ops: &dyn BackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data.to_vec(), shape).unwrap())
        .expect("upload")
}

fn download(ops: &dyn BackendOps, buf: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.memory_ops()
        .unwrap()
        .download(buf)
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec()
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Finite,
    Large,
}

fn logits_pattern(n: usize, salt: usize, kind: Kind) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let base = ((i * 31 + salt * 17) % 23) as f32 - 11.0;
            match kind {
                Kind::Finite => base * 0.37 + 1e-3,
                Kind::Large => base * 7.5,
            }
        })
        .collect()
}

fn targets_for(m: usize, c: usize, salt: usize) -> Vec<f32> {
    (0..m).map(|s| ((s * 7 + salt) % c) as f32).collect()
}

const MS: [usize; 7] = [1, 64, 255, 256, 257, 512, 1025];
const CS: [usize; 4] = [1, 2, 10, 1000];

/// 同期して token が set されたかを返す（`take` で中身も取り出す）。
fn sync_and_take(ops: &MetalBackendOps, token: &DispatchFailureCell) -> Option<BackendError> {
    ops.synchronize_device().expect("synchronize_device");
    token.take()
}

fn bit_stats(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut mismatch = 0;
    let mut max_abs = 0f32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            mismatch += 1;
        }
        let d = (x - y).abs();
        if d.is_finite() && d > max_abs {
            max_abs = d;
        }
    }
    (mismatch, max_abs)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn forward_and_backward_match_cpu_under_req2() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let cpu = CpuBackendOps::new();
    let (mut total_cases, mut fwd_bit_mismatch, mut bwd_bit_mismatch) = (0usize, 0usize, 0usize);
    let (mut fwd_max_abs, mut bwd_max_abs) = (0f32, 0f32);
    for &m in &MS {
        for &c in &CS {
            for kind in [Kind::Finite, Kind::Large] {
                let x = logits_pattern(m * c, 1, kind);
                let t = targets_for(m, c, 3);
                let what = format!("m={m} c={c} {kind:?}");
                let (xd_m, td_m) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));
                let (xd_c, td_c) = (upload(&cpu, &x, &[m, c]), upload(&cpu, &t, &[m]));

                let tok_c = DispatchFailureCell::new();
                let want_l = download(
                    &cpu,
                    &cpu.cross_entropy_loss_device_tracked(&xd_c, &td_c, &tok_c)
                        .unwrap(),
                );
                let token = DispatchFailureCell::new();
                let out = ops
                    .cross_entropy_loss_device_tracked(&xd_m, &td_m, &token)
                    .unwrap();
                assert_eq!(out.shape(), Vec::<usize>::new(), "{what}: shape");
                let got_l = download(&ops, &out);
                assert!(sync_and_take(&ops, &token).is_none(), "{what}: token");
                let rep = compare(&got_l, &want_l).unwrap();
                assert_eq!(rep.fail_count, 0, "{what}: forward REQ-2 {rep:?}");
                // forward の bit 不一致件数・最大絶対差も backward と分けて出力する（記録用。判定は REQ-2）。
                let (mm, max_abs) = bit_stats(&got_l, &want_l);
                println!(
                    "[ce-parity] forward {what}: bit_mismatch={mm}/{} max_abs_diff={max_abs:e}",
                    got_l.len()
                );
                fwd_bit_mismatch += mm;
                fwd_max_abs = fwd_max_abs.max(max_abs);
                total_cases += 1;

                for scale in [1.0 / m as f32, 0.5] {
                    let want_g = download(
                        &cpu,
                        &cpu.cross_entropy_loss_backward_device_tracked(
                            &xd_c, &td_c, scale, &tok_c,
                        )
                        .unwrap(),
                    );
                    let token = DispatchFailureCell::new();
                    let out = ops
                        .cross_entropy_loss_backward_device_tracked(&xd_m, &td_m, scale, &token)
                        .unwrap();
                    assert_eq!(out.shape(), [m, c], "{what}: grad shape");
                    let got_g = download(&ops, &out);
                    assert!(sync_and_take(&ops, &token).is_none(), "{what}: token");
                    let rep = compare(&got_g, &want_g).unwrap();
                    assert_eq!(
                        rep.fail_count, 0,
                        "{what} scale={scale}: backward REQ-2 {rep:?}"
                    );
                    let (mm, max_abs) = bit_stats(&got_g, &want_g);
                    println!(
                        "[ce-parity] backward {what} scale={scale}: bit_mismatch={mm}/{} max_abs_diff={max_abs:e}",
                        got_g.len()
                    );
                    bwd_bit_mismatch += mm;
                    bwd_max_abs = bwd_max_abs.max(max_abs);
                    total_cases += 1;
                }
            }
        }
    }
    println!(
        "[ce-parity] cases={total_cases} forward_bit_mismatch={fwd_bit_mismatch} forward_max_abs_diff={fwd_max_abs:e} \
         backward_bit_mismatch={bwd_bit_mismatch} backward_max_abs_diff={bwd_max_abs:e} (記録のみ・判定は REQ-2)"
    );
}

/// 1 バッチ（`[m, c]`）の forward／backward を CPU 部品と比べる。無限大は符号まで、NaN はクラスで一致、
/// 有限は REQ-2 複合判定（`composite_close_f32`。tolerance は不変）。`what` は失敗時の識別用。
fn assert_batch_matches_cpu(what: &str, x: &[f32], t: &[f32], m: usize, c: usize, scale: f32) {
    let ops = MetalBackendOps::new();
    let cpu = CpuBackendOps::new();
    let (xd_m, td_m) = (upload(&ops, x, &[m, c]), upload(&ops, t, &[m]));
    let (xd_c, td_c) = (upload(&cpu, x, &[m, c]), upload(&cpu, t, &[m]));
    let tok = DispatchFailureCell::new();
    let class_eq = |g: f32, w: f32, label: &str| {
        if w.is_nan() {
            assert!(g.is_nan(), "{what} {label}: want NaN got {g}");
        } else if w.is_infinite() {
            assert_eq!(g, w, "{what} {label}: infinity sign");
        } else {
            assert!(composite_close_f32(g, w), "{what} {label}: {g} vs {w}");
        }
    };
    let want_l = download(
        &cpu,
        &cpu.cross_entropy_loss_device_tracked(&xd_c, &td_c, &tok)
            .unwrap(),
    )[0];
    let got_l = download(
        &ops,
        &ops.cross_entropy_loss_device_tracked(&xd_m, &td_m, &tok)
            .unwrap(),
    )[0];
    class_eq(got_l, want_l, "loss");
    let want_g = download(
        &cpu,
        &cpu.cross_entropy_loss_backward_device_tracked(&xd_c, &td_c, scale, &tok)
            .unwrap(),
    );
    let got_g = download(
        &ops,
        &ops.cross_entropy_loss_backward_device_tracked(&xd_m, &td_m, scale, &tok)
            .unwrap(),
    );
    for (i, (g, w)) in got_g.iter().zip(&want_g).enumerate() {
        class_eq(*g, *w, &format!("grad[{i}]"));
    }
    assert!(
        sync_and_take(&ops, &tok).is_none(),
        "{what}: 非有限 logits・大きな scale は検査失敗ではない"
    );
}

/// 非有限 logits は 1 ケース 1 行のバッチに分けて個別に比べる（別の行の誤りを平均で隠さない）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn non_finite_logits_match_cpu_per_element() {
    let _g = serialize();
    let c = 5usize;
    let finite = logits_pattern(c, 2, Kind::Finite);
    let scale = 1.0f32;
    // (名前, logits 行, target)
    let mut cases: Vec<(&str, Vec<f32>, f32)> = Vec::new();
    cases.push(("finite", finite.clone(), 1.0));
    let mut r = finite.clone();
    r[1] = f32::NAN;
    cases.push(("nan", r, 0.0));
    let mut r = finite.clone();
    r[2] = f32::INFINITY;
    cases.push(("+inf", r, 0.0));
    let mut r = finite.clone();
    r[3] = f32::NEG_INFINITY;
    cases.push(("-inf 非正解", r, 0.0));
    cases.push(("全 -inf", vec![f32::NEG_INFINITY; c], 2.0));
    let mut r = finite.clone();
    r[1] = f32::NEG_INFINITY;
    cases.push(("正解 -inf（行損失 +inf）", r, 1.0));
    for (name, row, t) in &cases {
        assert_batch_matches_cpu(name, row, &[*t], 1, c, scale);
    }
}

/// 逆伝播で `exp(x - mx)` が f32 の非正規化数になる要素へ大きな有限 `scale` を掛けるケース
/// （CPU は `(e / sum) * scale`。非正規化数を 0 へ潰すと 0 になる。tolerance は緩めない）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn large_finite_scale_keeps_denormal_intermediates() {
    let _g = serialize();
    for scale in [1e38f32, -1e38, 1e30, 3.0e38] {
        assert_batch_matches_cpu("denormal-exp", &[0.0, -90.0], &[0.0], 1, 2, scale);
        assert_batch_matches_cpu(
            "denormal-exp-wide",
            &[0.0, -90.0, -88.0, -100.0, -87.0],
            &[2.0],
            1,
            5,
            scale,
        );
    }
}

/// 非有限 `scale`（NaN・±inf）は encode の前に `InvalidArgument` で拒否する（契約: 所有者承認 2026-11-24。
/// #4365 コメント 7125569393）。CPU 部品と同じ型付きエラーで、token は立たず、バッチへ何も積まない
/// （wait・encode・dispatch の診断カウンタが不変）。検査順序は既存の検査のあと:
/// 空形状は `Unsupported`、rank 不一致は `ShapeMismatch`、device 違いは `DeviceMismatch` が先。
/// 不正 target と非有限 scale の同居は（target はカーネル内でしか検査できないため）scale の拒否が先に返る。
/// `_into_tracked` は既定の `Unsupported`（`scale` を見ない。確保版へ移った呼び出し元が検証される）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn non_finite_scale_is_rejected_before_encode() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let cpu = CpuBackendOps::new();
    let (m, c) = (3usize, 4usize);
    let x = logits_pattern(m * c, 1, Kind::Finite);
    let t = targets_for(m, c, 1);
    let (xd, td) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));
    let (xd_c, td_c) = (upload(&cpu, &x, &[m, c]), upload(&cpu, &t, &[m]));
    ops.synchronize_device().expect("synchronize_device");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let token = DispatchFailureCell::new();
        let before = __diagnostic_batch_counters_snapshot().unwrap();
        let r = ops.cross_entropy_loss_backward_device_tracked(&xd, &td, bad, &token);
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "scale={bad}: {:?}",
            r.as_ref().err()
        );
        assert_eq!(
            before,
            __diagnostic_batch_counters_snapshot().unwrap(),
            "scale={bad}: 拒否は encode・dispatch・wait を作らない"
        );
        assert!(
            sync_and_take(&ops, &token).is_none(),
            "scale={bad}: token は立たない"
        );
        // CPU 部品と同じ種別で拒否される。
        let rc = cpu.cross_entropy_loss_backward_device_tracked(&xd_c, &td_c, bad, &token);
        assert!(
            matches!(rc, Err(BackendError::InvalidArgument(_))),
            "cpu scale={bad}"
        );

        // 不正 target と非有限 scale の同居: scale の拒否が先（encode されず token も立たない）。
        let td_bad = upload(&ops, &[0.0, 99.0, 1.0], &[m]);
        let r = ops.cross_entropy_loss_backward_device_tracked(&xd, &td_bad, bad, &token);
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "bad target + scale={bad}"
        );
        assert!(
            sync_and_take(&ops, &token).is_none(),
            "bad target + scale={bad}: token"
        );

        // 既存の検査が先: 空形状は Unsupported、rank 違いは ShapeMismatch。
        let (xe, te) = (upload(&ops, &[], &[0, c]), upload(&ops, &[], &[0]));
        let r = ops.cross_entropy_loss_backward_device_tracked(&xe, &te, bad, &token);
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "empty + scale={bad}"
        );
        let x1 = upload(&ops, &x[..c], &[c]);
        let r = ops.cross_entropy_loss_backward_device_tracked(&x1, &td, bad, &token);
        assert!(
            matches!(r, Err(BackendError::ShapeMismatch(_))),
            "rank + scale={bad}"
        );
        // device 違い（CPU バッファ）は DeviceMismatch が先。
        let r = ops.cross_entropy_loss_backward_device_tracked(&xd_c, &td_c, bad, &token);
        assert!(
            matches!(r, Err(BackendError::DeviceMismatch)),
            "device + scale={bad}"
        );

        // `_into_tracked` は scale を見ず既定の Unsupported（NaN でも同じ）。
        let mut out = upload(&ops, &vec![7.0; m * c], &[m, c]);
        let r =
            ops.cross_entropy_loss_backward_device_into_tracked(&xd, &td, bad, &mut out, &token);
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "into + scale={bad}"
        );
        assert_eq!(
            download(&ops, &out),
            vec![7.0; m * c],
            "into は出力を触らない"
        );
    }
    // 有限の極端な値は拒否されず計算される。
    for ok in [f32::MAX, -f32::MAX, f32::from_bits(1), 0.0, -0.5] {
        let token = DispatchFailureCell::new();
        let out = ops
            .cross_entropy_loss_backward_device_tracked(&xd, &td, ok, &token)
            .unwrap_or_else(|e| panic!("scale={ok}: {e:?}"));
        assert_eq!(download(&ops, &out).len(), m * c);
        assert!(sync_and_take(&ops, &token).is_none(), "scale={ok}");
    }
}

/// 指数は正規数（exp(-80) ≈ 1.8e-35）だが、`sum` が大きく `e / sum` だけが非正規化数になる行
/// （2048 個の 0.0 + 非目標 -80.0）へ大きな有限 `scale` を掛けるケース。CPU 勾配は ≈ 0.88。
/// tolerance は緩めない。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn large_finite_scale_keeps_denormal_quotient_with_large_sum() {
    let _g = serialize();
    let mut row = vec![0.0f32; 2048];
    row.push(-80.0);
    let c = row.len();
    for scale in [1e38f32, -1e38, 1e30, 3.0e38] {
        assert_batch_matches_cpu("denormal-quotient", &row, &[0.0], 1, c, scale);
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn invalid_targets_register_failure_on_token_and_write_nan() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let (m, c) = (4usize, 5usize);
    let x = logits_pattern(m * c, 4, Kind::Finite);
    let invalid: [f32; 8] = [
        -1.0,
        c as f32,
        0.5,
        f32::NAN,
        f32::INFINITY,
        1e30,
        f32::from_bits(1), // 正の非正規化数（GPU の比較では 0 に潰れるが bit 復号では不正）
        -2.0,
    ];
    for bad in invalid {
        let mut t = targets_for(m, c, 0);
        t[2] = bad;
        let (xd, td) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));

        // forward: Ok を返し、同期後に token が InvalidArgument、出力は NaN。
        let token = DispatchFailureCell::new();
        let out = ops
            .cross_entropy_loss_device_tracked(&xd, &td, &token)
            .expect("_tracked は encode のみで Ok を返す");
        let err = sync_and_take(&ops, &token);
        assert!(
            matches!(err, Some(BackendError::InvalidArgument(_))),
            "target={bad}: forward token = {err:?}"
        );
        assert!(
            download(&ops, &out)[0].is_nan(),
            "target={bad}: forward は NaN"
        );

        // backward: 該当行だけ NaN、他行は正常値。
        let token = DispatchFailureCell::new();
        let out = ops
            .cross_entropy_loss_backward_device_tracked(&xd, &td, 0.25, &token)
            .unwrap();
        let err = sync_and_take(&ops, &token);
        assert!(
            matches!(err, Some(BackendError::InvalidArgument(_))),
            "target={bad}: backward token = {err:?}"
        );
        let g = download(&ops, &out);
        for s in 0..m {
            for j in 0..c {
                let v = g[s * c + j];
                if s == 2 {
                    assert!(v.is_nan(), "target={bad}: 不正行 [{s},{j}] は NaN");
                } else {
                    assert!(v.is_finite(), "target={bad}: 正常行 [{s},{j}] = {v}");
                }
            }
        }
    }
    // -0.0 は 0 として受理される（CPU 契約と同じ）。
    let mut t = targets_for(m, c, 0);
    t[1] = -0.0;
    let (xd, td) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));
    let token = DispatchFailureCell::new();
    let out = ops
        .cross_entropy_loss_device_tracked(&xd, &td, &token)
        .unwrap();
    assert!(sync_and_take(&ops, &token).is_none());
    assert!(download(&ops, &out)[0].is_finite());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn failure_is_isolated_to_the_failing_token() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let (m, c) = (4usize, 5usize);
    let x = logits_pattern(m * c, 5, Kind::Finite);
    let good_t = targets_for(m, c, 0);
    let mut bad_t = good_t.clone();
    bad_t[0] = -1.0;
    let xd = upload(&ops, &x, &[m, c]);
    let (gd, bd) = (upload(&ops, &good_t, &[m]), upload(&ops, &bad_t, &[m]));

    let good_tok = DispatchFailureCell::new();
    let bad_tok = DispatchFailureCell::new();
    let _g1 = ops
        .cross_entropy_loss_device_tracked(&xd, &gd, &good_tok)
        .unwrap();
    let _b = ops
        .cross_entropy_loss_device_tracked(&xd, &bd, &bad_tok)
        .unwrap();
    let _g2 = ops
        .cross_entropy_loss_backward_device_tracked(&xd, &gd, 0.5, &good_tok)
        .unwrap();
    // 別スレッドが先に synchronize しても、失敗は bad_tok に残る。
    std::thread::scope(|s| {
        s.spawn(|| ops.synchronize_device().unwrap());
    });
    assert!(good_tok.take().is_none(), "正常な token は set されない");
    assert!(matches!(
        bad_tok.take(),
        Some(BackendError::InvalidArgument(_))
    ));
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn failure_survives_auto_flush_boundary() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let (m, c) = (2usize, 3usize);
    let x = logits_pattern(m * c, 6, Kind::Finite);
    let mut t = targets_for(m, c, 0);
    t[1] = 99.0;
    let (xd, td) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));
    let bad_tok = DispatchFailureCell::new();
    let _ = download(&ops, &xd); // open バッチを残さない（以降の command buffer 数を数えるため）。
    let before = __diagnostic_batch_counters_snapshot().unwrap();
    let _ = ops
        .cross_entropy_loss_backward_device_tracked(&xd, &td, 0.5, &bad_tok)
        .unwrap();
    // 256 dispatch の自動 flush をまたぐ（1 回の forward = 2 dispatch）。
    let good_t = targets_for(m, c, 0);
    let gd = upload(&ops, &good_t, &[m]);
    let filler = DispatchFailureCell::new();
    for _ in 0..200 {
        let _ = ops
            .cross_entropy_loss_device_tracked(&xd, &gd, &filler)
            .unwrap();
    }
    // 明示的な同期の前に自動 flush が起きたこと（最初のバッチが閉じ、新規 command buffer が開いた）。
    let mid = __diagnostic_batch_counters_snapshot().unwrap();
    assert!(
        mid.command_buffers - before.command_buffers >= 2,
        "同期前に自動 flush が起きていない（command buffer 増分 {}）",
        mid.command_buffers - before.command_buffers
    );
    assert_eq!(
        mid.wait_until_completed, before.wait_until_completed,
        "tracked 版は同期前に wait を出さない"
    );
    assert!(matches!(
        sync_and_take(&ops, &bad_tok),
        Some(BackendError::InvalidArgument(_))
    ));
    assert!(filler.take().is_none());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tracked_calls_issue_no_wait_and_are_deterministic() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let (m, c) = (257usize, 10usize);
    let x = logits_pattern(m * c, 7, Kind::Finite);
    let t = targets_for(m, c, 2);
    let (xd, td) = (upload(&ops, &x, &[m, c]), upload(&ops, &t, &[m]));
    let _ = download(&ops, &xd); // open バッチを残さない。
    let token = DispatchFailureCell::new();
    let before = __diagnostic_batch_counters_snapshot().unwrap();
    let loss1 = ops
        .cross_entropy_loss_device_tracked(&xd, &td, &token)
        .unwrap();
    let grad1 = ops
        .cross_entropy_loss_backward_device_tracked(&xd, &td, 1.0 / m as f32, &token)
        .unwrap();
    let after = __diagnostic_batch_counters_snapshot().unwrap();
    assert_eq!(
        after.wait_until_completed - before.wait_until_completed,
        0,
        "tracked 版は wait を出さない"
    );
    assert_eq!(
        after.encode_calls - before.encode_calls,
        3,
        "forward 2 + backward 1"
    );

    let loss2 = ops
        .cross_entropy_loss_device_tracked(&xd, &td, &token)
        .unwrap();
    let grad2 = ops
        .cross_entropy_loss_backward_device_tracked(&xd, &td, 1.0 / m as f32, &token)
        .unwrap();
    assert_eq!(
        download(&ops, &loss1)[0].to_bits(),
        download(&ops, &loss2)[0].to_bits()
    );
    let (g1, g2) = (download(&ops, &grad1), download(&ops, &grad2));
    assert!(g1.iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(sync_and_take(&ops, &token).is_none());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn entry_checks_are_typed() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let tok = DispatchFailureCell::new();
    let x = upload(&ops, &[0.1; 6], &[2, 3]);
    // targets shape 不一致。
    let t_bad = upload(&ops, &[0.0; 3], &[3]);
    assert!(matches!(
        ops.cross_entropy_loss_device_tracked(&x, &t_bad, &tok),
        Err(BackendError::ShapeMismatch(_))
    ));
    // rank 不一致。
    let x1 = upload(&ops, &[0.1; 6], &[6]);
    let t2 = upload(&ops, &[0.0; 2], &[2]);
    assert!(matches!(
        ops.cross_entropy_loss_backward_device_tracked(&x1, &t2, 1.0, &tok),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 空形状は Unsupported（呼び出し元へ伝播する。Tape への自動フォールバックはしない）。
    let xe = upload(&ops, &[], &[0, 3]);
    let te = upload(&ops, &[], &[0]);
    assert!(matches!(
        ops.cross_entropy_loss_device_tracked(&xe, &te, &tok),
        Err(BackendError::Unsupported(_))
    ));
    // device 不一致。
    let cpu = CpuBackendOps::new();
    let xc = upload(&cpu, &[0.1; 6], &[2, 3]);
    let tm = upload(&ops, &[0.0; 2], &[2]);
    assert!(matches!(
        ops.cross_entropy_loss_device_tracked(&xc, &tm, &tok),
        Err(BackendError::DeviceMismatch)
    ));
    assert!(!tok.is_set());
}
