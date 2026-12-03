//! 借用ビュー readout（`scripts/bench/framework-compare` `bench-fandhe`。#1335／#1336／#1337／#1438）有効時の
//! CUDA reuse N=1024/2048 後退（15.04 倍・1.20 倍。`docs/perf/cuda-gemm-candle-gate-remeasurement.md`
//! §12.3／§12.4／§13）を D2H 読み出し方式別に再現・分解する診断テスト（イシュー #1436・親 #1435）。
//!
//! - 背景: off 腕は `Var::to_tensor()` → `.contiguous().as_slice().to_vec()` で反復ごとに新規 `Vec` を確保・free し、
//!   on 腕（借用ビュー）は追加確保・free が無い。出力元は同一（`memory::readback` = `clone_dtoh` + `synchronize`）で、
//!   `MemoryOps::with_host_view` はこの経路に到達しない（`docs/perf/cuda-host-view-staging-readout.md` §7）。
//!   実質差は「`clone_dtoh` の宛先 `Vec<f32>` を反復ごとに確保・free するか keep-alive するか」。glibc malloc は
//!   free された領域のサイズへ動的 mmap 閾値を適応させるため、off 腕は定常状態で brk ヒープ（既タッチ）から
//!   確保され、on 腕は宛先が毎回 fresh mmap ページになりうる（`docs/perf/cuda-large-buffer-percall-alloc-
//!   transfer-threshold.md` #1146 §4）。2 要因（新規確保の有無・宛先ページの事前タッチ有無）を 5 腕に分離して
//!   `d2h`／`host_read` 区間を実測し、後退フェーズを特定する。
//! - 配置: `context_cache::{cached_device, cached_gemm, cached_allocator}`・`CudaGemm::launch_tiled_f32_pooled`
//!   （いずれも `pub(crate)`）へ到達するため `lib.rs` の兄弟モジュールに置く。**診断専用**で本番経路は変更しない。
//! - 5 腕: `LegacyToVec`（off 腕の再現。`clone_dtoh` の 1 本目を保持し `to_vec()` の 2 本目を読み出して drop）・
//!   `BorrowedKeepAlive`（on 腕の再現。追加確保なしで `keep_alive` へ積む）・`BorrowedWithDummyAllocFree`
//!   （読み出し後に同サイズ `Vec` を確保・全ページ書き込み・即 drop する対照腕）・`PretouchedReusedDest`
//!   （事前タッチ済みの宛先へ `memcpy_dtoh` し `copy_from_slice` する。#1437 の是正候補 A の先取り）・
//!   `PretouchedFreshDest`（反復ごとに `crate::memory::pretouched_host_vec::<f32>` で fresh 確保。#1437 採用候補 B の先取り）。
//! - 方針: `#[test]` は各腕が例外なく完了し有限・非ゼロの出力を返すことと腕間の checksum 一致のみ `assert!` し、
//!   大小・絶対値は flaky 化を避けるため検証しない（数値は `println!` に残し
//!   `docs/perf/cuda-host-view-readout-small-shape-regression.md` へ転記）。実行は必ず `--test-threads=1`。
//! - プロセス分離: `*_all_arms`／`*_n1024`／`*_n2048`／`*_n4096` は 5 腕を同一プロセスで順に実行し、アロケータ状態が
//!   後続の腕へ引き継がれうる。独立性が必要なら、ファイル末尾の単一腕専用テスト
//!   （`readout_regression_diag_n{1024,2048,4096}_{legacy_to_vec,borrowed_keep_alive,
//!   borrowed_with_dummy_alloc_free,pretouched_reused_dest,pretouched_fresh_dest}`）を個別に呼ぶ。
//! - メモリ: keep-alive は N=4096・1 腕あたり (20 warmup + 20 測定) × 4096² × 4 bytes ≈ 2.7 GiB。腕ごとに次の腕へ
//!   進む前に `keep_alive` を drop する。

use std::time::Instant;

use bench_harness::{Quartiles, median_q1_q3, rng::Xorshift64Star};

use crate::context_cache::{cached_allocator, cached_device, cached_gemm};
use crate::gemm::DiagTiledF32Kernel;

const WARMUP_TRIALS: usize = 20;
const MEASURED_TRIALS: usize = 20;

/// `docs/perf/cuda-gemm-candle-gate-remeasurement.md` §12/§13 が後退を
/// 報告した対象形状（N=1024/2048）に、比較対照として改善方向の
/// N=4096 を加える。
const SIZES: [usize; 3] = [1024, 2048, 4096];

/// 読み出し方式 5 腕（本ファイル冒頭「5 腕の定義」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadoutArm {
    LegacyToVec,
    BorrowedKeepAlive,
    BorrowedWithDummyAllocFree,
    PretouchedReusedDest,
    PretouchedFreshDest,
}

impl ReadoutArm {
    const ALL: [ReadoutArm; 5] = [
        ReadoutArm::LegacyToVec,
        ReadoutArm::BorrowedKeepAlive,
        ReadoutArm::BorrowedWithDummyAllocFree,
        ReadoutArm::PretouchedReusedDest,
        ReadoutArm::PretouchedFreshDest,
    ];

    fn label(self) -> &'static str {
        match self {
            ReadoutArm::LegacyToVec => "LegacyToVec",
            ReadoutArm::BorrowedKeepAlive => "BorrowedKeepAlive",
            ReadoutArm::BorrowedWithDummyAllocFree => "BorrowedWithDummyAllocFree",
            ReadoutArm::PretouchedReusedDest => "PretouchedReusedDest",
            ReadoutArm::PretouchedFreshDest => "PretouchedFreshDest",
        }
    }
}

fn gen_square_ab(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let a = rng.fill_vec(n * n);
    let b = rng.fill_vec(n * n);
    (a, b)
}

fn median_of(samples: &[f64]) -> Quartiles {
    median_q1_q3(samples)
        .expect("samples collected from successful trials must be non-empty and NaN-free")
}

fn print_quartiles_ms(label: &str, q: Quartiles) {
    println!(
        "    {label}: median={:.4} ms  q1={:.4} ms  q3={:.4} ms  (q3-q1)={:.4} ms",
        q.median * 1e3,
        q.q1 * 1e3,
        q.q3 * 1e3,
        (q.q3 - q.q1) * 1e3
    );
}

fn checksum_f64(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum()
}

/// `d2h`（`clone_dtoh`／`memcpy_dtoh` 発行 + 完了同期）・`host_read`
/// （腕別の読み出し・追加確保・copy-out）の 2 区間を計測した 1 反復分。
struct ArmSample {
    d2h_secs: f64,
    host_read_secs: f64,
    checksum: f64,
}

/// 1 反復分を計測する。`c_dev`（プール確保済みデバイス出力）は呼び出し
/// 元がカーネル投入・同期まで済ませた状態で渡す（D2H 以降のみを本関数
/// が計測する。H2D／カーネルの計測は `gemm_reuse_phase_diag_tests.rs`
/// が既に行っているため本ファイルでは対象外）。
///
/// `pretouched_dest` は `ReadoutArm::PretouchedReusedDest` 専用の
/// 事前タッチ済み再利用宛先（呼び出し元がループ外で 1 回だけ確保する）。
#[allow(clippy::too_many_arguments)]
fn measure_one_readout_trial(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    c_dev: &crate::pool::PooledCudaHandle<f32>,
    arm: ReadoutArm,
    keep_alive: &mut Vec<Vec<f32>>,
    pretouched_dest: &mut Vec<f32>,
) -> ArmSample {
    match arm {
        ReadoutArm::LegacyToVec => {
            // off 腕（`readout_var` 既定経路）の再現: `clone_dtoh` で
            // 1 本目を受け取り keep-alive し、`to_vec()` の 2 本目を
            // host_read 区間として計測してから即 drop する。
            let t = Instant::now();
            let out = stream
                .clone_dtoh(&c_dev.as_view())
                .expect("D2H download must succeed");
            stream
                .synchronize()
                .expect("stream synchronize after D2H must succeed");
            let d2h_secs = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let copied = out.to_vec();
            let checksum = checksum_f64(&copied);
            let host_read_secs = t.elapsed().as_secs_f64();
            drop(copied);

            keep_alive.push(out);
            ArmSample {
                d2h_secs,
                host_read_secs,
                checksum,
            }
        }
        ReadoutArm::BorrowedKeepAlive => {
            // on 腕（借用ビュー readout 有効時〈#1438 で既定経路〉の `Var::host_view()`）の
            // 再現: `clone_dtoh` の `Vec` を直接読み出し、追加確保・free
            // なしで keep-alive へ積む。
            let t = Instant::now();
            let out = stream
                .clone_dtoh(&c_dev.as_view())
                .expect("D2H download must succeed");
            stream
                .synchronize()
                .expect("stream synchronize after D2H must succeed");
            let d2h_secs = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let checksum = checksum_f64(&out);
            let host_read_secs = t.elapsed().as_secs_f64();

            keep_alive.push(out);
            ArmSample {
                d2h_secs,
                host_read_secs,
                checksum,
            }
        }
        ReadoutArm::BorrowedWithDummyAllocFree => {
            // `BorrowedKeepAlive` と同じ D2H・読み出しに加え、読み出し後
            // に同サイズ `Vec` を確保・全ページへ書き込み・即 drop する。
            // アロケータへ free を発生させる副作用のみを追加した対照腕。
            let t = Instant::now();
            let out = stream
                .clone_dtoh(&c_dev.as_view())
                .expect("D2H download must succeed");
            stream
                .synchronize()
                .expect("stream synchronize after D2H must succeed");
            let d2h_secs = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let checksum = checksum_f64(&out);
            // ゼロ初期化（`vec![0.0f32; n]`）だけでは、glibc の mmap
            // 経由確保がカーネルのゼロページ（COW）で応答しうるため
            // 物理ページへの実書き込みを保証できない。全要素へ非ゼロ
            // 値を明示的に書き込むことで実際のページフォールト・
            // コミットを発生させる。加えて、書き込み結果を一度も
            // 読み出さない dead store は最適化で除去されうるため、
            // 確保・書き込みの両方を `std::hint::black_box` で観測
            // 境界に包み、コンパイラによる除去を防ぐ（#1442 レビュー
            // 指摘対応）。
            let mut dummy: Vec<f32> = std::hint::black_box(vec![0.0f32; out.len()]);
            for (i, x) in dummy.iter_mut().enumerate() {
                *x = std::hint::black_box(i as f32 + 1.0);
            }
            std::hint::black_box(&dummy);
            let host_read_secs = t.elapsed().as_secs_f64();
            drop(dummy);

            keep_alive.push(out);
            ArmSample {
                d2h_secs,
                host_read_secs,
                checksum,
            }
        }
        ReadoutArm::PretouchedReusedDest => {
            // #1437 是正候補 A の先取り対照腕: 事前タッチ済み宛先へ
            // `memcpy_dtoh` し、読み出し後に keep-alive 用の別 `Vec` へ
            // copy-out する（reuse tape がノード storage として D2H
            // 結果を所有する契約を模す）。
            let t = Instant::now();
            stream
                .memcpy_dtoh(&c_dev.as_view(), pretouched_dest)
                .expect("D2H download into pretouched dest must succeed");
            stream
                .synchronize()
                .expect("stream synchronize after D2H must succeed");
            let d2h_secs = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let checksum = checksum_f64(pretouched_dest);
            let mut owned = Vec::with_capacity(pretouched_dest.len());
            owned.extend_from_slice(pretouched_dest);
            let host_read_secs = t.elapsed().as_secs_f64();

            keep_alive.push(owned);
            ArmSample {
                d2h_secs,
                host_read_secs,
                checksum,
            }
        }
        ReadoutArm::PretouchedFreshDest => {
            // #1437 採用候補 B（`ReadbackDest::PretouchedFresh`）の先取り
            // 対照腕: 反復ごとに `crate::memory::pretouched_host_vec` で
            // 新規確保した非ゼロ埋め済み宛先へ `memcpy_dtoh` する。
            // fill 費用を `d2h_secs` に含める（本番 `readback_with` の
            // `PretouchedFresh` 分岐と同じ区間構成で計測するため。fill を
            // 計測外に出すと本番経路の費用を過小評価する）。
            let t = Instant::now();
            let mut dest = crate::memory::pretouched_host_vec::<f32>(c_dev.as_view().len());
            stream
                .memcpy_dtoh(&c_dev.as_view(), &mut dest)
                .expect("D2H download into pretouched-fresh dest must succeed");
            stream
                .synchronize()
                .expect("stream synchronize after D2H must succeed");
            let d2h_secs = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let checksum = checksum_f64(&dest);
            let host_read_secs = t.elapsed().as_secs_f64();

            keep_alive.push(dest);
            ArmSample {
                d2h_secs,
                host_read_secs,
                checksum,
            }
        }
    }
}

fn run_size_arm(n: usize, arm: ReadoutArm) {
    let device = cached_device(0).expect("CUDA device (ordinal 0) must be available");
    let gemm = cached_gemm(&device).expect("CudaGemm construction must succeed");
    let allocator = cached_allocator(&device).expect("CudaAllocator construction must succeed");
    let stream = device.stream().clone();

    let (a, b) = gen_square_ab(0x1436_a000 ^ (n as u64), n);
    let numel = n * n;
    let a_dev = stream.clone_htod(&a).expect("H2D A upload must succeed");
    let b_dev = stream.clone_htod(&b).expect("H2D B upload must succeed");

    // 腕間・プロセス分離実行間で共通に使う参照 checksum。計測ループに含めない独立実行で 1 回だけ求める。
    // `a`／`b` は `n` から決定的に生成されるため、どの腕をどのプロセスで単体実行しても同じ入力に対する
    // 同じカーネル出力という不変量に基づき、腕間の checksum 一致・非ゼロを独立に検証できる基準になる
    // （同一腕内の先頭値との比較だけでは、ある腕が一貫してゼロ・誤値を返しても検出できない）。
    // `clone_dtoh` が確保した host `Vec`（`reference_out`）はここでは drop せず関数末尾まで保持する:
    // `BorrowedKeepAlive` 腕が検証する対照条件は「D2H 宛先 `Vec` の free が一切発生しない」状態で、
    // ここで drop すると同サイズの free が glibc 動的 mmap 閾値を適応させ、単独プロセスでも測定ループが
    // 「free 済みの定常状態」から始まって H1（オンアーム固有の free 欠如がヒープ汚染を招く）を隔離できない。
    let (reference_checksum, reference_out) = {
        let mut c_dev = allocator
            .alloc_uninit_f32(numel)
            .expect("pooled output buffer allocation must succeed (reference run)");
        gemm.launch_tiled_f32_pooled(
            &a_dev,
            &b_dev,
            &mut c_dev,
            n as u32,
            n as u32,
            n as u32,
            DiagTiledF32Kernel::Select,
        )
        .expect("launch_tiled_f32_pooled must succeed (reference run)");
        stream
            .synchronize()
            .expect("stream synchronize (kernel completion wait) must succeed (reference run)");
        let out = stream
            .clone_dtoh(&c_dev.as_view())
            .expect("D2H download must succeed (reference run)");
        stream
            .synchronize()
            .expect("stream synchronize after D2H must succeed (reference run)");
        drop(c_dev);
        let checksum = checksum_f64(&out);
        (checksum, out)
    };
    assert!(
        reference_checksum.is_finite() && reference_checksum != 0.0,
        "reference checksum must be finite and non-zero (n={n}, arm={arm:?})"
    );

    // `PretouchedReusedDest` 専用の事前タッチ済み再利用宛先（ループの
    // 外で 1 回だけ確保・全要素書き込み。§冒頭「5 腕の定義」参照）。
    //
    // `vec![0.0f32; numel]` は glibc の `alloc_zeroed` 経由で、大きいサイズでは mmap の COW ゼロページ
    // （実ページ未コミット）を返しうる。「事前タッチ済み」（ページフォールトを計測区間の外で起こす）を
    // 満たすため、確保直後に全要素へ非ゼロ値を書き込んで実ページをコミットしてから 0.0 へ戻す
    // （`fresh_overhead_diag_tests.rs` の dummy 腕と同種の懸念）。
    let mut pretouched_dest = vec![0.0f32; numel];
    for v in pretouched_dest.iter_mut() {
        *v = 1.0;
    }
    for v in pretouched_dest.iter_mut() {
        *v = 0.0;
    }

    let mut keep_alive: Vec<Vec<f32>> = Vec::with_capacity(WARMUP_TRIALS + MEASURED_TRIALS);

    let mut run_trial = |keep_alive: &mut Vec<Vec<f32>>| -> ArmSample {
        let mut c_dev = allocator
            .alloc_uninit_f32(numel)
            .expect("pooled output buffer allocation must succeed");
        gemm.launch_tiled_f32_pooled(
            &a_dev,
            &b_dev,
            &mut c_dev,
            n as u32,
            n as u32,
            n as u32,
            DiagTiledF32Kernel::Select,
        )
        .expect("launch_tiled_f32_pooled must succeed");
        stream
            .synchronize()
            .expect("stream synchronize (kernel completion wait) must succeed");
        let sample =
            measure_one_readout_trial(&stream, &c_dev, arm, keep_alive, &mut pretouched_dest);
        drop(c_dev);
        sample
    };

    for _ in 0..WARMUP_TRIALS {
        let _ = run_trial(&mut keep_alive);
    }

    let mut d2h = Vec::with_capacity(MEASURED_TRIALS);
    let mut host_read = Vec::with_capacity(MEASURED_TRIALS);
    let mut checksums = Vec::with_capacity(MEASURED_TRIALS);

    for _ in 0..MEASURED_TRIALS {
        let s = run_trial(&mut keep_alive);
        d2h.push(s.d2h_secs);
        host_read.push(s.host_read_secs);
        checksums.push(s.checksum);
    }

    // sanity: 全反復で有限・非ゼロ・かつ計測外で独立に求めた
    // `reference_checksum`（腕間で共通）と一致すること（大小関係への
    // assert は行わない。gating しない方針参照）。同一腕内の先頭値との
    // 比較のみでは、ある腕が一貫してゼロ・誤値を返しても自己無矛盾の
    // ため検出できないため、腕間・プロセス分離実行間でも共通に働く
    // 外部参照（`reference_checksum`）との比較へ統一する（#1442 レビュー
    // 指摘対応）。
    assert!(
        checksums.iter().all(|c| c.is_finite() && *c != 0.0),
        "checksum must be finite and non-zero (n={n}, arm={arm:?})"
    );
    assert!(
        checksums
            .iter()
            .all(|&c| (c - reference_checksum).abs() <= reference_checksum.abs() * 1e-9 + 1e-6),
        "checksum must match the arm-independent reference checksum \
         (n={n}, arm={arm:?}, reference={reference_checksum})"
    );
    let first = checksums[0];

    let total: f64 = [&d2h, &host_read].iter().map(|v| median_of(v).median).sum();

    println!(
        "  N={n} arm={} (median over {MEASURED_TRIALS} trials, {WARMUP_TRIALS} warmup) checksum={:.6}:",
        arm.label(),
        first
    );
    print_quartiles_ms("d2h", median_of(&d2h));
    print_quartiles_ms("host_read", median_of(&host_read));
    println!("    sum of medians: {:.4} ms", total * 1e3);

    // `reference_out` を明示的にここまで生かす（測定ループ全体を
    // 通じて free させない）。コンパイラの早期 drop 最適化（NLL）に
    // 委ねると `reference_checksum` 読み出し後の最終使用点まで生存が
    // 縮む可能性があるため、`drop` 呼び出しをこの位置に固定して
    // 生存区間を機構として保証する。
    drop(reference_out);

    let _ = allocator.release_cached();
}

/// 実機（CUDA）依存の診断テスト。全 5 腕 × N=1024/2048/4096 を順に計測
/// する（`--test-threads=1` 必須。ファイル冒頭コメント参照）。
#[test]
#[ignore]
fn readout_regression_diag_all_arms() {
    for n in SIZES {
        for arm in ReadoutArm::ALL {
            run_size_arm(n, arm);
        }
    }
}

/// N=1024 単体（15.04 倍後退の対象形状）を素早く再実行するための分割
/// テスト（フル計測が長時間になるため個別再計測を可能にする）。
#[test]
#[ignore]
fn readout_regression_diag_n1024() {
    for arm in ReadoutArm::ALL {
        run_size_arm(1024, arm);
    }
}

/// N=2048 単体（1.20 倍後退・135 ms スパイクの対象形状）。
#[test]
#[ignore]
fn readout_regression_diag_n2048() {
    for arm in ReadoutArm::ALL {
        run_size_arm(2048, arm);
    }
}

/// N=4096 単体（改善方向の対照形状）。
#[test]
#[ignore]
fn readout_regression_diag_n4096() {
    for arm in ReadoutArm::ALL {
        run_size_arm(4096, arm);
    }
}

/// 単一腕・単一サイズ限定の分離実行エントリ。
///
/// `*_n1024`／`*_n2048`／`*_n4096` は 5 腕を同一プロセスで順に実行するため、glibc の動的 mmap 閾値適応・
/// `keep_alive` の一括解放が後続の腕へ引き継がれうる（例: `LegacyToVec` の free で以降の腕が既タッチ
/// ページを再利用できてしまう）。H1「free がないため閾値が適応しない」の検証は腕ごとに独立した
/// プロセス状態で行うべきなので、腕単体を新規プロセスで起動できる入口を用意する。
/// `cargo test --release -p fandhe-ai-backend-cuda --lib
/// readout_regression_diag_n2048_borrowed_keep_alive -- --ignored --test-threads=1` のように
/// 単一テスト名で filter すれば、他腕のアロケータ状態を引き継がない計測になる。
macro_rules! single_arm_test {
    ($fn_name:ident, $n:expr, $arm:expr) => {
        #[test]
        #[ignore]
        fn $fn_name() {
            run_size_arm($n, $arm);
        }
    };
}

single_arm_test!(
    readout_regression_diag_n1024_legacy_to_vec,
    1024,
    ReadoutArm::LegacyToVec
);
single_arm_test!(
    readout_regression_diag_n1024_borrowed_keep_alive,
    1024,
    ReadoutArm::BorrowedKeepAlive
);
single_arm_test!(
    readout_regression_diag_n1024_borrowed_with_dummy_alloc_free,
    1024,
    ReadoutArm::BorrowedWithDummyAllocFree
);
single_arm_test!(
    readout_regression_diag_n1024_pretouched_reused_dest,
    1024,
    ReadoutArm::PretouchedReusedDest
);
single_arm_test!(
    readout_regression_diag_n1024_pretouched_fresh_dest,
    1024,
    ReadoutArm::PretouchedFreshDest
);

single_arm_test!(
    readout_regression_diag_n2048_legacy_to_vec,
    2048,
    ReadoutArm::LegacyToVec
);
single_arm_test!(
    readout_regression_diag_n2048_borrowed_keep_alive,
    2048,
    ReadoutArm::BorrowedKeepAlive
);
single_arm_test!(
    readout_regression_diag_n2048_borrowed_with_dummy_alloc_free,
    2048,
    ReadoutArm::BorrowedWithDummyAllocFree
);
single_arm_test!(
    readout_regression_diag_n2048_pretouched_reused_dest,
    2048,
    ReadoutArm::PretouchedReusedDest
);
single_arm_test!(
    readout_regression_diag_n2048_pretouched_fresh_dest,
    2048,
    ReadoutArm::PretouchedFreshDest
);

single_arm_test!(
    readout_regression_diag_n4096_legacy_to_vec,
    4096,
    ReadoutArm::LegacyToVec
);
single_arm_test!(
    readout_regression_diag_n4096_borrowed_keep_alive,
    4096,
    ReadoutArm::BorrowedKeepAlive
);
single_arm_test!(
    readout_regression_diag_n4096_borrowed_with_dummy_alloc_free,
    4096,
    ReadoutArm::BorrowedWithDummyAllocFree
);
single_arm_test!(
    readout_regression_diag_n4096_pretouched_reused_dest,
    4096,
    ReadoutArm::PretouchedReusedDest
);
single_arm_test!(
    readout_regression_diag_n4096_pretouched_fresh_dest,
    4096,
    ReadoutArm::PretouchedFreshDest
);

#[cfg(test)]
mod pure_unit_tests {
    use super::*;

    #[test]
    fn arm_labels_are_distinct() {
        let labels: Vec<&str> = ReadoutArm::ALL.iter().map(|a| a.label()).collect();
        let mut sorted = labels.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            labels.len(),
            sorted.len(),
            "arm labels must be pairwise distinct for log parsing"
        );
    }

    #[test]
    fn checksum_f64_matches_manual_sum_for_small_vector() {
        let v = vec![1.0f32, 2.0f32, 3.5f32];
        assert!((checksum_f64(&v) - 6.5).abs() < 1e-9);
    }
}
