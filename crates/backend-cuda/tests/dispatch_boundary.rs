//! CUDA GEMM 経路選択（`fandhe_ai_tensor_core::dispatch::select_gemm_kernel`）の境界形状の実測記録。
//!
//! `docs/dispatch-rules-design.md` §3.2 の「形状下限なし」と「TMA 選好は Tensor Core 経路内部の調整」を
//! v2 自作カーネルの実測で裏付ける。閾値（`CUDA_WMMA_MIN_CC`・複合判定の許容誤差）と規則は変えない。
//! 実測が規則を裏付けなければ緩和せず後続レビューへ回す。
//!
//! - [`small_shape_matrix_unit_has_no_floor_tflops_record`]: 小形状 128/256/384/512 で WMMA f16（opt）対 tiled f16、
//!   WMMA TF32（opt）対 tiled f32 を `bench_harness::protocol::run`（warmup 20・計測 20）で計測する。
//!   f32 と f16 の転送バイト数差が比較を歪めるため、dtype ごとの転送のみ計測を差し引いた「計算のみ」の TFLOPS で比べる。
//! - [`large_shape_mma_pipeline_vs_wmma_tflops_record`]: 大形状 2048/4096 で `CudaMmaGemm` と WMMA f16（opt）を比較する。
//!   第 1 層は両者を同じ `KernelKind::MatrixUnit` に写像するため、優劣は経路選択でなくカーネル内部の調整として記録する。
//!   常駐バッファ計測（`upload_f16`／`alloc_output_f16`／`launch_f16`／`synchronize`）を使い転送差し引きは行わない。
//!   大容量バッファの per-call 確保＋転送が二峰性を示すため（`docs/perf/cuda-wmma-f16-perf-triage.md`）。
//!
//! 前提: 実機（compute capability 8.0 以降〈より厳しい `CudaMmaGemm` の下限に両テストを揃える〉・NVRTC 搭載）必須の `#[ignore]` テストで、通常 CI では走らない。
//! opt カーネルは `wmma_f16_opt_available`／`wmma_tf32_opt_available` で可用性を断定してから計測する（黙った基本版フォールバックを防ぐ）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda -- --ignored --nocapture
//! ```

use bench_harness::rng::Xorshift64Star;
use bench_harness::{BenchReport, Measurement, MeasurementConfig};
use fandhe_ai_backend_cuda::{CudaDevice, CudaGemm, CudaMmaGemm, CudaWmmaGemm};
use half::f16;

/// 小形状（`min(M,N,K)` 下限なし検証用。128/256/384/512。「小形状でも
/// MatrixUnit が有利」という v1 参考値を v2 自作カーネルで再確認する
/// 解像度として 128 刻みを採用する）。
const SMALL_DIMS: [u32; 4] = [128, 256, 384, 512];

/// 大形状（mma パイプライン対 WMMA 基本比較用。`tests/
/// tensor_core_real_device.rs` の 4096 に加え、パイプライン化の効果が
/// 出やすい中間点として 2048 も計測する）。
const LARGE_DIMS: [u32; 2] = [2048, 4096];

fn flops(dim: u32) -> f64 {
    2.0 * (dim as f64).powi(3)
}

/// ホスト⇔デバイス転送のみ（`clone_htod`／`alloc_zeros`／`synchronize`／
/// `clone_dtoh`。カーネル起動を含まない）を計測する
/// （`tests/tensor_core_real_device.rs::transfer_only_measurement` と
/// 同一の実装・同一の補正目的。本ファイル冒頭コメント「転送バイト数差の
/// 補正」参照。ローカル複製ではなくコピーになる点は、`backend-cuda` の
/// 統合テスト間でヘルパを共有する `tests/common/` 等の仕組みが本クレート
/// に存在しないための已知の重複であり、複合判定・閾値のような regulated
/// な値の複製ではないため許容する）。
fn transfer_only_measurement<T>(
    device: &CudaDevice,
    config: &MeasurementConfig,
    a: &[T],
    b: &[T],
    out_len: usize,
) -> Measurement
where
    T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
{
    bench_harness::run(config, || {
        let a_dev = device
            .stream()
            .clone_htod(a)
            .expect("clone_htod must succeed on CUDA-equipped test runner");
        let b_dev = device
            .stream()
            .clone_htod(b)
            .expect("clone_htod must succeed on CUDA-equipped test runner");
        let c_dev = device
            .stream()
            .alloc_zeros::<T>(out_len)
            .expect("alloc_zeros must succeed on CUDA-equipped test runner");
        device
            .stream()
            .synchronize()
            .expect("synchronize must succeed on CUDA-equipped test runner");
        let _c_host = device
            .stream()
            .clone_dtoh(&c_dev)
            .expect("clone_dtoh must succeed on CUDA-equipped test runner");
        drop(a_dev);
        drop(b_dev);
    })
    .expect("transfer-only measurement must satisfy TASK-8.1 protocol")
}

/// 「CUDA は形状下限を設けない」規則（`docs/dispatch-rules-design.md`
/// §3.2）の実測根拠。小形状 128/256/384/512 で WMMA（opt）が tiled を
/// 下回らないかを記録する。
///
/// `CudaGemm`（naive/tiled/WMMA TF32）と `CudaWmmaGemm`（WMMA f16）の
/// 両方を使う。opt カーネルの可用性は事前に断定する（本ファイル冒頭
/// コメント参照）。
#[test]
#[ignore = "CUDA 実機（compute capability 8.0 以上・NVRTC 搭載）必須。実測記録は docs/perf/dispatch-boundary-measurement.md"]
fn small_shape_matrix_unit_has_no_floor_tflops_record() {
    let device = CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
    println!(
        "environment: name={:?} compute_capability={:?} arch={:?}",
        device.name(),
        device.compute_capability(),
        device.arch()
    );

    let gemm = CudaGemm::new(&device).expect("CudaGemm::new (tiled/WMMA TF32) must succeed");
    assert!(
        gemm.wmma_tf32_opt_available(),
        "WMMA TF32 opt kernel must be available on this ignored test runner so that the \
         small-shape record actually exercises the optimized kernel (reason: {:?})",
        gemm.wmma_tf32_opt_unavailable_reason()
    );
    let wmma_gemm = CudaWmmaGemm::new(&device).expect("CudaWmmaGemm::new (WMMA f16) must succeed");
    assert!(
        wmma_gemm.wmma_f16_opt_available(),
        "WMMA f16 opt kernel must be available on this ignored test runner (reason: {:?})",
        wmma_gemm.wmma_f16_opt_unavailable_reason()
    );

    let config = MeasurementConfig::new(20, 20).expect("20/20 must satisfy TASK-8.1 minimums");

    for &dim in &SMALL_DIMS {
        let (m, n, k) = (dim, dim, dim);
        let out_len = (m as usize) * (n as usize);

        let mut rng_f32 = Xorshift64Star::new(0xA000 + u64::from(dim));
        let a_f32 = rng_f32.fill_vec((m as usize) * (k as usize));
        let b_f32 = rng_f32.fill_vec((k as usize) * (n as usize));
        let mut rng_f16 = Xorshift64Star::new(0xB000 + u64::from(dim));
        let a_f16: Vec<f16> = rng_f16.fill_vec_f16((m as usize) * (k as usize));
        let b_f16: Vec<f16> = rng_f16.fill_vec_f16((k as usize) * (n as usize));

        let f32_transfer =
            transfer_only_measurement::<f32>(&device, &config, &a_f32, &b_f32, out_len);
        let f16_transfer =
            transfer_only_measurement::<f16>(&device, &config, &a_f16, &b_f16, out_len);

        // tiled f32 vs WMMA TF32(opt)。
        let tiled_f32_measurement = bench_harness::run(&config, || {
            let _ = gemm
                .run_tiled_f32(&a_f32, &b_f32, m, n, k)
                .expect("run_tiled_f32 must succeed on CUDA-equipped test runner");
        })
        .expect("tiled f32 measurement must satisfy TASK-8.1 protocol");
        let tf32_measurement = bench_harness::run(&config, || {
            let _ = gemm
                .run_wmma_tf32(&a_f32, &b_f32, m, n, k)
                .expect("run_wmma_tf32 must succeed on CUDA-equipped test runner");
        })
        .expect("WMMA TF32 measurement must satisfy TASK-8.1 protocol");
        let tiled_f32_compute = tiled_f32_measurement.median_secs - f32_transfer.median_secs;
        let tf32_compute = tf32_measurement.median_secs - f32_transfer.median_secs;
        // 転送のみ計測が合算計測を下回ること（=計算のみ時間が正）を保証する。
        // `tests/tensor_core_real_device.rs` と同じガード。小形状（dim=128 等）では
        // 計算時間が転送時間と同程度以下になり、負値・`inf` の TFLOPS が出うる。
        assert!(
            tiled_f32_compute > 0.0 && tf32_compute > 0.0,
            "転送のみ計測（f32: {:.6}s）が合算計測（tiled_f32: {:.6}s, wmma_tf32: {:.6}s）を \
             下回りませんでした（dim={dim}）。計測がプロトコル前提（転送・カーネル実行の直列化）\
             を満たしていない可能性があります",
            f32_transfer.median_secs,
            tiled_f32_measurement.median_secs,
            tf32_measurement.median_secs,
        );
        let tiled_f32_tflops = (flops(dim) / tiled_f32_compute) / 1e12;
        let tf32_tflops = (flops(dim) / tf32_compute) / 1e12;

        // tiled f16 vs WMMA f16(opt)。
        let tiled_f16_measurement = bench_harness::run(&config, || {
            let _ = gemm
                .run_tiled_f16(&a_f16, &b_f16, m, n, k)
                .expect("run_tiled_f16 must succeed on CUDA-equipped test runner");
        })
        .expect("tiled f16 measurement must satisfy TASK-8.1 protocol");
        let wmma_f16_measurement = bench_harness::run(&config, || {
            let _ = wmma_gemm
                .run_f16(&a_f16, &b_f16, m, n, k)
                .expect("run_f16 must succeed on CUDA-equipped test runner");
        })
        .expect("WMMA f16 measurement must satisfy TASK-8.1 protocol");
        let tiled_f16_compute = tiled_f16_measurement.median_secs - f16_transfer.median_secs;
        let wmma_f16_compute = wmma_f16_measurement.median_secs - f16_transfer.median_secs;
        // 上記 f32 系と同じ理由の正値ガード（`tests/tensor_core_real_device.rs:235-239`）。
        assert!(
            tiled_f16_compute > 0.0 && wmma_f16_compute > 0.0,
            "転送のみ計測（f16: {:.6}s）が合算計測（tiled_f16: {:.6}s, wmma_f16: {:.6}s）を \
             下回りませんでした（dim={dim}）。計測がプロトコル前提（転送・カーネル実行の直列化）\
             を満たしていない可能性があります",
            f16_transfer.median_secs,
            tiled_f16_measurement.median_secs,
            wmma_f16_measurement.median_secs,
        );
        let tiled_f16_tflops = (flops(dim) / tiled_f16_compute) / 1e12;
        let wmma_f16_tflops = (flops(dim) / wmma_f16_compute) / 1e12;

        let tf32_report = BenchReport::from_measurement(
            format!("gemm_wmma_tf32_opt_dim{dim}"),
            "cuda",
            &tf32_measurement,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");
        let wmma_f16_report = BenchReport::from_measurement(
            format!("gemm_wmma_f16_opt_dim{dim}"),
            "cuda",
            &wmma_f16_measurement,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");

        println!("dispatch_boundary_record dim={dim} path=tiled_f32 tflops={tiled_f32_tflops:.3}");
        println!(
            "dispatch_boundary_record dim={dim} path=wmma_tf32_opt tflops={tf32_tflops:.3} \
             matrix_unit_over_tiled={:.3} report={}",
            tf32_tflops / tiled_f32_tflops,
            tf32_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );
        println!("dispatch_boundary_record dim={dim} path=tiled_f16 tflops={tiled_f16_tflops:.3}");
        println!(
            "dispatch_boundary_record dim={dim} path=wmma_f16_opt tflops={wmma_f16_tflops:.3} \
             matrix_unit_over_tiled={:.3} report={}",
            wmma_f16_tflops / tiled_f16_tflops,
            wmma_f16_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );
    }
}

/// v1「GB10 世代での TMA 選好」を v2 設計ではディスパッチ条件に含めず
/// Tensor Core 経路内部のチューニング材料として扱う整理
/// （`docs/dispatch-rules-design.md` §3.2「TMA の扱い」）の実測根拠。
/// 大形状 2048/4096 で `mma.sync`/`ldmatrix`/`cp.async` パイプライン
/// （`CudaMmaGemm`）と基本 WMMA f16（opt。`CudaWmmaGemm`）を比較する。
///
/// 両カーネルとも `select_gemm_kernel`（第 1 層）上は同じ
/// `KernelKind::MatrixUnit` に写像される。第 2 層（`CudaGemmAuto` 内部。
/// `crates/backend-cuda/src/gemm_auto.rs::select_f16_matrix_unit_impl`）の
/// 判定ロジックは #1156 で整列形状・cc>=8.0 時に `CudaMmaGemm` を優先する
/// 設計どおり実装済み。この優先順位を有効化する `gemm_auto::
/// MMA_PRIORITY_PRODUCTION_ENABLED` は #1160 の GB10 実機実測（本テストの
/// カーネル単体計測値を判別証跡の一つとして使用）で非後退を確認した
/// うえ、K=4096 非後退ゲートの `MmaF16` baseline ceiling も #1190
/// （PR #1207）でユーザー承認・反映されたため、#1191 で本番既定
/// （`true`。mma 優先）として有効化済み。本テストは経路選択の妥当性
/// ではなく「パイプライン差はカーネル内部チューニング材料であり、
/// 第 1 層の分岐条件にはしない」という設計判断の実測裏付けに限定する
/// （計測ロジック自体は変更しない）。
#[test]
#[ignore = "CUDA 実機（compute capability 8.0 以上・NVRTC 搭載）必須。実測記録は docs/perf/dispatch-boundary-measurement.md"]
fn large_shape_mma_pipeline_vs_wmma_tflops_record() {
    let device = CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");

    let wmma_gemm = CudaWmmaGemm::new(&device).expect("CudaWmmaGemm::new (WMMA f16) must succeed");
    assert!(
        wmma_gemm.wmma_f16_opt_available(),
        "WMMA f16 opt kernel must be available on this ignored test runner (reason: {:?})",
        wmma_gemm.wmma_f16_opt_unavailable_reason()
    );
    // `CudaMmaGemm::new` は cc>=8.0 かつ NVRTC 搭載が必須（`gemm_mma.rs`
    // `MIN_COMPUTE_CAPABILITY_MAJOR = 8`）。本テストの `#[ignore]` 前提
    // （cc>=8.0・NVRTC 搭載）と一致するため、失敗時はテスト全体を
    // 失敗させる（サイレントスキップしない。`tests/gemm_mma.rs` の
    // 環境適応テストとは異なり、本テストは実測記録専用のため前提を
    // 断定してよい）。
    let mma_gemm = CudaMmaGemm::new(&device).expect(
        "CudaMmaGemm::new must succeed on the ignored test runner (cc>=8.0・NVRTC 搭載が前提)",
    );

    let config = MeasurementConfig::new(20, 20).expect("20/20 must satisfy TASK-8.1 minimums");

    for &dim in &LARGE_DIMS {
        let (m, n, k) = (dim, dim, dim);

        let mut rng = Xorshift64Star::new(0xC000 + u64::from(dim));
        let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
        let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

        // カーネル単体（H2D/D2H・バッファ確保を計測区間の外に置く）計測。
        // イシュー #1123 是正: 旧プロトコル（`run_f16` 合算計測から
        // 転送のみ計測を差し引く）は大容量バッファの per-call
        // アロケーション＋転送の二峰性により破綻するため、常駐バッファ
        // API（`upload_f16`／`alloc_output_f16`／`launch_f16`／
        // `synchronize`）による「launch → synchronize」区間のみの計測へ
        // 切り替える（本ファイル冒頭コメント参照）。
        let (a_wmma_dev, b_wmma_dev) = wmma_gemm
            .upload_f16(&a, &b)
            .expect("upload_f16 must succeed on CUDA-equipped test runner");
        let mut c_wmma_dev = wmma_gemm
            .alloc_output_f16(m, n)
            .expect("alloc_output_f16 must succeed on CUDA-equipped test runner");
        let wmma_kernel_only = bench_harness::run(&config, || {
            wmma_gemm
                .launch_f16(&a_wmma_dev, &b_wmma_dev, &mut c_wmma_dev, m, n, k)
                .expect("WMMA launch_f16 must succeed on CUDA-equipped test runner");
            wmma_gemm
                .synchronize()
                .expect("synchronize must succeed on CUDA-equipped test runner");
        })
        .expect("WMMA f16 kernel-only measurement must satisfy TASK-8.1 protocol");

        let (a_mma_dev, b_mma_dev) = mma_gemm
            .upload_f16(&a, &b)
            .expect("upload_f16 must succeed on CUDA-equipped test runner");
        let mut c_mma_dev = mma_gemm
            .alloc_output_f16(m, n)
            .expect("alloc_output_f16 must succeed on CUDA-equipped test runner");
        let mma_kernel_only = bench_harness::run(&config, || {
            mma_gemm
                .launch_f16(&a_mma_dev, &b_mma_dev, &mut c_mma_dev, m, n, k)
                .expect("mma.sync launch_f16 must succeed on CUDA-equipped test runner");
            mma_gemm
                .synchronize()
                .expect("synchronize must succeed on CUDA-equipped test runner");
        })
        .expect("mma.sync pipeline kernel-only measurement must satisfy TASK-8.1 protocol");

        let wmma_tflops = (flops(dim) / wmma_kernel_only.median_secs) / 1e12;
        let mma_tflops = (flops(dim) / mma_kernel_only.median_secs) / 1e12;

        let wmma_report = BenchReport::from_measurement(
            format!("gemm_wmma_f16_opt_kernel_only_dim{dim}"),
            "cuda",
            &wmma_kernel_only,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");
        let mma_report = BenchReport::from_measurement(
            format!("gemm_mma_f16_kernel_only_dim{dim}"),
            "cuda",
            &mma_kernel_only,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");

        println!(
            "dispatch_boundary_record_kernel_only dim={dim} path=wmma_f16_opt tflops={wmma_tflops:.3} \
             report={}",
            wmma_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );
        println!(
            "dispatch_boundary_record_kernel_only dim={dim} path=mma_sync_f16 tflops={mma_tflops:.3} \
             mma_over_wmma={:.3} report={}",
            mma_tflops / wmma_tflops,
            mma_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );
    }
}
