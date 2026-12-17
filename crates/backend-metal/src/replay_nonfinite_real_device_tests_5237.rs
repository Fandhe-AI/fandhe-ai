//! 再生の非有限検査部品 `nonfinite_flags_or_tracked` の実機確認（`#[ignore]`）。判定は `f32::is_finite()` との照合で、
//! tolerance は使わない。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_nonfinite_real_device_tests_5237 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::replay_parts::{NONFINITE_RAN_BIT, NonFiniteRange, RowFill};
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;

fn up(ops: &MetalBackendOps, data: Vec<f32>) -> DeviceBuffer<f32> {
    let n = data.len();
    let mem = ops.memory_ops().expect("memory_ops");
    mem.upload(&Tensor::new(data, &[n]).unwrap())
        .expect("upload")
}

fn flags2(ops: &MetalBackendOps) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .alloc_zeroed(&[2])
        .expect("flags")
}

/// フラグの 2 語をビット列で読む（完了を待つ）。
fn read_flags(ops: &MetalBackendOps, f: &DeviceBuffer<f32>) -> [u32; 2] {
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("sync");
    let t = ops.memory_ops().unwrap().download(f).expect("download");
    let v = t.contiguous();
    let s = v.as_slice().unwrap();
    [s[0].to_bits(), s[1].to_bits()]
}

fn view(b: &DeviceBuffer<f32>, offset: usize, len: usize) -> DeviceBufferView<'_> {
    // `DeviceBufferView` は形を借りるので、テスト内に限りリークさせて寿命を揃える。
    let shape: &'static [usize] = Box::leak(vec![len].into_boxed_slice());
    DeviceBufferView::new(b, offset, shape).expect("view")
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

fn specials() -> Vec<f32> {
    vec![
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_0001),
        f32::from_bits(0x7fff_ffff),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]
}

fn finites() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1.0e-40,
        -1.0e-40,
        f32::from_bits(1),
        f32::from_bits(0x807f_ffff),
        f32::from_bits(0x7f7f_ffff),
    ]
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn every_value_class_at_every_position_matches_is_finite() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    for len in [1usize, 2, 255, 256, 257, 1000, 65_537] {
        for pos in [0, len / 2, len - 1] {
            for (v, bad) in specials()
                .into_iter()
                .map(|v| (v, true))
                .chain(finites().into_iter().map(|v| (v, false)))
            {
                let mut data = vec![0.5f32; len];
                data[pos] = v;
                assert_eq!(!v.is_finite(), bad);
                let buf = up(&ops, data);
                let mut flags = flags2(&ops);
                let token = DispatchFailureCell::new();
                ops.nonfinite_flags_or_tracked(
                    &[NonFiniteRange {
                        src: view(&buf, 0, len),
                        bits: 2,
                    }],
                    &mut flags,
                    1,
                    &token,
                )
                .expect("check");
                let got = read_flags(&ops, &flags);
                assert!(!token.is_set());
                let want = if bad { 2 } else { 0 } | NONFINITE_RAN_BIT;
                assert_eq!(
                    got,
                    [0, want],
                    "len {len} pos {pos} value {:#x}",
                    v.to_bits()
                );
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn many_ranges_and_offsets_match_the_host_check() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let mut st = 7u64;
    for round in 0..40 {
        let nbuf = 1 + (lcg(&mut st) % 3) as usize;
        let bufs: Vec<(Vec<f32>, DeviceBuffer<f32>)> = (0..nbuf)
            .map(|_| {
                let n = 300 + (lcg(&mut st) % 2000) as usize;
                let mut d: Vec<f32> = (0..n).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();
                // 低確率で非有限・非正規化数を混ぜる。
                if lcg(&mut st).is_multiple_of(3) {
                    let sp = specials();
                    let at = (lcg(&mut st) as usize) % n;
                    d[at] = sp[(lcg(&mut st) as usize) % sp.len()];
                }
                if lcg(&mut st).is_multiple_of(2) {
                    let at = (lcg(&mut st) as usize) % n;
                    d[at] = 1.0e-40;
                }
                let b = up(&ops, d.clone());
                (d, b)
            })
            .collect();
        let nr = 1 + (lcg(&mut st) % 9) as usize;
        let mut want = 0u32;
        let mut ranges = Vec::new();
        for k in 0..nr {
            let (d, b) = &bufs[(lcg(&mut st) as usize) % nbuf];
            let off = (lcg(&mut st) as usize) % d.len();
            let len = (lcg(&mut st) as usize) % (d.len() - off + 1);
            let bits = 1u32 << k;
            if d[off..off + len].iter().any(|v| !v.is_finite()) {
                want |= bits;
            }
            ranges.push(NonFiniteRange {
                src: view(b, off, len),
                bits,
            });
        }
        if ranges.iter().any(|r| r.src.numel() > 0) {
            want |= NONFINITE_RAN_BIT;
        }
        let mut flags = flags2(&ops);
        let token = DispatchFailureCell::new();
        ops.nonfinite_flags_or_tracked(&ranges, &mut flags, 0, &token)
            .expect("check");
        assert_eq!(read_flags(&ops, &flags), [want, 0], "round {round}");
        assert!(!token.is_set());
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn large_buffers_are_scanned_to_the_last_element() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let n = 5_000_001usize;
    for bad_in in [
        None,
        Some((0usize, 0usize)),
        Some((1, n - 1)),
        Some((2, n / 3)),
    ] {
        let mut datas: Vec<Vec<f32>> = (0..3).map(|_| vec![1.0e-40f32; n]).collect();
        if let Some((b, at)) = bad_in {
            datas[b][at] = f32::NEG_INFINITY;
        }
        let bufs: Vec<DeviceBuffer<f32>> = datas.into_iter().map(|d| up(&ops, d)).collect();
        let ranges: Vec<NonFiniteRange<'_>> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| NonFiniteRange {
                src: view(b, 0, n),
                bits: 1 << i,
            })
            .collect();
        let mut flags = flags2(&ops);
        let token = DispatchFailureCell::new();
        ops.nonfinite_flags_or_tracked(&ranges, &mut flags, 0, &token)
            .expect("check");
        let want = bad_in.map_or(0, |(b, _)| 1u32 << b) | NONFINITE_RAN_BIT;
        assert_eq!(read_flags(&ops, &flags), [want, 0], "{bad_in:?}");
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn the_check_waits_for_earlier_writers_in_the_same_batch_and_does_not_wait() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("drain");
    let buf = up(&ops, vec![1.0f32; 4096]);
    let mut buf = buf;
    let mut flags = flags2(&ops);
    let token = DispatchFailureCell::new();
    let before = ctx.diagnostic_batch_counters();
    // 書き手（fill）と検査を同じバッチへ積み、待たずに順序だけで NaN を見つける。
    ops.fill_rows_tracked(
        &mut buf,
        RowFill {
            offset: 100,
            row_len: 8,
            row_start: 3,
            row_count: 2,
            value: f32::NAN,
        },
        &token,
    )
    .expect("fill");
    ops.nonfinite_flags_or_tracked(
        &[NonFiniteRange {
            src: view(&buf, 0, 4096),
            bits: 4,
        }],
        &mut flags,
        0,
        &token,
    )
    .expect("check");
    let after = ctx.diagnostic_batch_counters();
    assert_eq!(after.wait_until_completed, before.wait_until_completed);
    assert_eq!(after.encode_calls, before.encode_calls + 2);
    assert_eq!(read_flags(&ops, &flags), [4 | NONFINITE_RAN_BIT, 0]);
    assert!(!token.is_set());
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn empty_calls_encode_nothing_and_invalid_calls_leave_the_flags_untouched() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    let buf = up(&ops, vec![f32::NAN; 16]);
    let mut flags = flags2(&ops);
    let token = DispatchFailureCell::new();
    ctx.synchronize().expect("drain");
    let before = ctx.diagnostic_batch_counters();
    // 対応の探り（空）と、長さ 0 だけの呼び出しは何も積まない。
    ops.nonfinite_flags_or_tracked(&[], &mut flags, 0, &token)
        .expect("probe");
    ops.nonfinite_flags_or_tracked(
        &[NonFiniteRange {
            src: view(&buf, 16, 0),
            bits: 1,
        }],
        &mut flags,
        1,
        &token,
    )
    .expect("zero length");
    assert_eq!(
        ctx.diagnostic_batch_counters().encode_calls,
        before.encode_calls
    );
    assert_eq!(read_flags(&ops, &flags), [0, 0]);

    let r = |bits| NonFiniteRange {
        src: view(&buf, 0, 16),
        bits,
    };
    assert!(
        ops.nonfinite_flags_or_tracked(&[r(0)], &mut flags, 0, &token)
            .is_err()
    );
    assert!(
        ops.nonfinite_flags_or_tracked(&[r(NONFINITE_RAN_BIT)], &mut flags, 0, &token)
            .is_err()
    );
    assert!(
        ops.nonfinite_flags_or_tracked(&[r(1)], &mut flags, 2, &token)
            .is_err()
    );
    // 1 つでも不正なら、先頭の正しい区間も含めて何も積まない。
    assert!(
        ops.nonfinite_flags_or_tracked(&[r(1), r(0)], &mut flags, 0, &token)
            .is_err()
    );
    assert_eq!(
        ctx.diagnostic_batch_counters().encode_calls,
        before.encode_calls
    );
    assert_eq!(read_flags(&ops, &flags), [0, 0]);
    assert!(!token.is_set());
}
