//! CUDA JIT キャッシュ（`nvrtc.rs`）の実機ベンチ: 初回コンパイル時間（キャッシュミス）・2 回目ロード時間
//! （キャッシュヒット）・スループット（キャッシュ経由 PTX とフレッシュ PTX の GEMM が bit 一致・同等性能であること）
//! を計測する（イシュー #534。親 #503 の効果実測）。キャッシュ I/O API（[`super::store_cache_entry_in`]・
//! [`super::load_cache_entry_in`]・[`super::compile_ptx`] 等）は module-private で integration test から到達できない
//! ため、[`jit_cache_regression_tests`]（兄弟モジュール。`nvrtc.rs` 末尾の `#[path]` 登録参照）と同じく `nvrtc` の
//! 子モジュールに置く。
//!
//! # 「コンパイル+store 対 warm load」の hard assert を撤去した理由
//!
//! [`jit_cache_bench_cold_compile_vs_warm_load_latency`] のタイミング比較は、TFLOPS と同様に環境揺らぎ（GPU クロック・
//! 他プロセス競合・ディスク I/O 遅延）で逆転しうるため記録のみ（`speedup_x` を `println!` し
//! `docs/perf/cuda-jit-cache-benchmark.md` へ転記）で gating しない。一方 [`measure_cold_warm_trial`] の
//! `assert_eq!(loaded.kernel_ptx, ptx_src, ...)` は決定的なキャッシュ正当性の検証であり維持する。
//!
//! - 未結線（スコープ外。追跡: C-4 #511）: 本番 GEMM 経路（`gemm_auto.rs::CudaGemmAuto::run_f16`）へのキャッシュ結線は
//!   未実装のため、キャッシュ I/O プリミティブを [`jit_cache_regression_tests::get_or_compile`] と同型の直叩きで計測する（本番経路での実効果は結線後の再計測事項）。
//! - 実プロダクションカーネルソース 1 種類: `kernels_mma::RenderedMmaKernel` は生ソース文字列を `kernels_mma` 外へ
//!   返さず shape 特化ソースを取得できないため、[`jit_cache_regression_tests::sample_source`] と同じ既定構成の
//!   [`crate::kernels_mma::mma_f16_source`] を共通に使い、`descriptor`（[`super::CudaKernelDescriptor`]）の
//!   `shape`／`CompiledDims` だけを変えてキャッシュキーを区別する（時間差は shape 特化の有無に依存しない）。

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cudarc::driver::PushKernelArg;
use fandhe_ai_tensor_core::dispatch::{DType, GemmShape};
use half::f16;

use bench_harness::{MeasurementConfig, median_q1_q3, rng::Xorshift64Star};

use super::*;

use crate::device::CudaDevice;
use crate::gemm::validate_gemm_dims;
use crate::gemm_mma::{
    check_min_compute_capability, validate_mma_alignment, validate_mma_grid_bounds,
};
use crate::kernels_mma::{MmaKernelConfig, mma_f16_source};

/// 実機必須ベンチの計測回数（実装計画 §4.1「各 descriptor につき 5 trial」・
/// REQ-8 の 5 回計測中央値方針。`bench_harness::protocol::run` の
/// warmup/iters 下限〈20 回〉とは別に、コンパイル・キャッシュ I/O 自体は
/// 1 回ごとのコストが大きいため、`protocol::run` ではなく本ファイル内で
/// [`median_q1_q3`] を直接使う独自ループとする）。
const TRIALS: usize = 5;

/// [`fresh_temp_dir`] が払い出した一時ディレクトリを `Drop` で確実に片付ける RAII ガード
/// （関数末尾でのみ `fs::remove_dir_all` すると、途中の `expect()` で panic した際に `/tmp` 配下へ
/// リークが蓄積するため）。`path()` で内側の `PathBuf` を借用する。
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        // ベンチ用一時ディレクトリの片付けであり、CI／実機ランナー上の
        // 通常経路では既に空か削除済みのことが多い。削除失敗（他プロセス
        // との競合等）はベンチ自体の成否に関わらないため無視する
        // （`fs::remove_dir_all` の戻り値を握りつぶす既存方針を踏襲）。
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `jit_cache_regression_tests::fresh_temp_dir`・`nvrtc::tests::fresh_temp_dir` と作成方式
/// （PID＋seq＋ナノ秒・`create_dir` の排他作成・最大 8 回再試行）は同じ。違いは名前の接頭辞と戻り値のみ。
/// モジュール境界をまたいだ結合を避けるため独立して定義する（`jit_cache_regression_tests.rs` 冒頭
/// コメント参照）。戻り値は [`TempDirGuard`] で、スコープを抜けるとき panic 経路も含めて自動的に片付く。
///
/// # PID 再利用時の衝突対策
///
/// SIGKILL・ホスト停止等で [`TempDirGuard::drop`] が走らず一時ディレクトリが残ると、PID 再利用後の
/// プロセス（`seq` は 0 から再開）が同名ディレクトリへ書き込みうる。そこで新規であることを 2 点で保証する:
/// - 名前に `SystemTime::now()` のナノ秒成分を加え、PID 再利用でも同名になる確率を実用上無視できる水準へ下げる
/// - `create_dir_all`（既存を黙って受け入れる）ではなく `create_dir`（既存なら `AlreadyExists`）を使い、
///   衝突したら新しい名前で再試行する（最大 [`CREATE_DIR_RETRIES`] 回）
fn fresh_temp_dir(label: &str) -> TempDirGuard {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    const CREATE_DIR_RETRIES: u32 = 8;

    // `std::env::temp_dir()` 自体が未作成の環境（コンテナ等）でも
    // 以降の排他的 `create_dir` が失敗しないよう、親ディレクトリの存在は
    // 通常の `create_dir_all` で保証しておく（衝突検出には関与しない）。
    fs::create_dir_all(std::env::temp_dir()).expect("failed to ensure system temp dir exists");

    let pid = std::process::id();
    for attempt in 0..CREATE_DIR_RETRIES {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock must be after UNIX_EPOCH")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rust-ai-library-cache-bench.c12.{label}.{pid}.{seq}.{nanos}"
        ));
        match fs::create_dir(&dir) {
            Ok(()) => return TempDirGuard(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // PID 再利用等による稀な名前衝突。新しい seq・nanos で
                // 作り直す（最大 CREATE_DIR_RETRIES 回まで）。
                continue;
            }
            Err(e) => {
                panic!("failed to create bench temp dir on attempt {attempt}: {e}")
            }
        }
    }
    panic!(
        "failed to create a fresh bench temp dir after {CREATE_DIR_RETRIES} retries \
         (persistent AlreadyExists collisions)"
    );
}

/// 決定的シードで GEMM 入力（A・B、f16）を生成する（`specialized_mma_parity.rs::gen_ab`
/// と同じ生成方法）。
fn gen_ab(seed: u64, m: u32, n: u32, k: u32) -> (Vec<f16>, Vec<f16>) {
    let mut rng = Xorshift64Star::new(seed);
    let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
    let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));
    (a, b)
}

/// ベンチ対象 1 ケース分の `CudaKernelDescriptor` を構築する。ブロック
/// タイル値（64/128/32）・段数（3）は `MmaKernelConfig::default()`
/// （現行本番構成。`kernels_mma.rs` `MMA_BM`/`MMA_BN`/`MMA_BK`/`MMA_STAGES`）
/// と揃える（実際にコンパイルするソースが `mma_f16_source()`＝この既定
/// 構成の展開結果であるため、descriptor 側の記述と実体を一致させる）。
fn bench_descriptor(
    label: &'static str,
    shape: GemmShape,
    compiled: CompiledDims,
) -> CudaKernelDescriptor {
    CudaKernelDescriptor::new_with_compiled_dims(label, shape, 64, 128, 32, 3, DType::F16, compiled)
        .expect("bench descriptor parameters must satisfy CudaKernelDescriptor invariants")
}

/// `device`・`descriptor`・実カーネルソースからキャッシュキーを構築する。
fn bench_key(
    device: &CudaDevice,
    descriptor: CudaKernelDescriptor,
    source: &str,
) -> CudaKernelCacheKey {
    CudaKernelCacheKey::from_device(
        descriptor,
        device,
        vec![format!("--gpu-architecture={}", device.arch())],
        source.to_string(),
    )
    .expect("CudaKernelCacheKey::from_device must succeed on a real, initialized CUDA device")
}

/// 1 descriptor・1 trial 分の「ミス→コンパイル→store→2 回目ロード」計測。
///
/// [`jit_cache_regression_tests::get_or_compile`] のミス経路（compile_fn
/// 呼び出し→store）と同じ手順を、実際の `compile_ptx`（NVRTC 実コンパイル）
/// を使って実行し区間別に計測する。trial ごとに新規キャッシュルートを
/// 使う（root を跨いだ状態の持ち越しを避け、各 trial を独立したコールド
/// スタートとして扱うため）。
struct ColdWarmSample {
    compile_secs: f64,
    store_secs: f64,
    warm_load_secs: f64,
}

fn measure_cold_warm_trial(
    device: &CudaDevice,
    key: &CudaKernelCacheKey,
    source: &str,
) -> ColdWarmSample {
    // `_root_guard` は関数を抜ける際（panic 経路含む）に一時ディレクトリを
    // 自動で片付ける（`TempDirGuard` の `Drop` 実装参照）。以降の `root` 参照はすべて `.path()` 経由。
    let _root_guard = fresh_temp_dir("cold-warm");
    let root = _root_guard.path();

    let t_compile = Instant::now();
    let ptx = compile_ptx(source, device.arch()).expect(
        "NVRTC compile of the production mma_f16 kernel source must succeed on the bench runner",
    );
    let compile_secs = t_compile.elapsed().as_secs_f64();
    let ptx_src = ptx.to_src();

    let t_store = Instant::now();
    store_cache_entry_in(root, key, source, &ptx_src)
        .expect("store_cache_entry_in must succeed against a fresh, writable temp root");
    let store_secs = t_store.elapsed().as_secs_f64();

    let t_load = Instant::now();
    let loaded = load_cache_entry_in(root, key, source)
        .expect("load_cache_entry_in must not error against the entry just stored")
        .expect("a cache hit is expected immediately after store_cache_entry_in in a single-writer trial");
    let warm_load_secs = t_load.elapsed().as_secs_f64();

    assert_eq!(
        loaded.kernel_ptx, ptx_src,
        "cache-loaded PTX must byte-match the freshly compiled PTX (single-writer trial, no race)"
    );

    ColdWarmSample {
        compile_secs,
        store_secs,
        warm_load_secs,
    }
}

/// 受け入れ基準 1（初回コンパイル時間・2 回目ロード時間を 5 回計測中央値
/// で記録する）の本体。`STATIC_MNK`（1024³・4096³）・`DYNAMIC_ALL`
/// （4096³。既定プリセット）の 3 descriptor を対象とする（実装計画
/// §4.1）。`descriptor` の shape/CompiledDims が変わってもコンパイル対象
/// ソースは共通（本ファイル冒頭コメント参照）だが、[`bench_key`] が
/// `descriptor` をハッシュへ含めるため各ケースは独立したキャッシュ
/// エントリとして計測される。
///
/// `docs/perf/startup-cost-measurement.md` の CUDA 実測（`CUDA_CACHE_PATH`
/// ドライバ側 JIT キャッシュ制御下の first_kernel cold/warm 差）とは別
/// レイヤの計測であり、本テストの標準出力は `docs/perf/
/// cuda-jit-cache-benchmark.md` へ転記する一次情報とする。
#[test]
#[ignore = "CUDA 実機（NVRTC 搭載・compute capability 8.0 以上）必須。#534"]
fn jit_cache_bench_cold_compile_vs_warm_load_latency() {
    let device =
        CudaDevice::new(0).expect("CUDA device must be available on the ignored bench runner");
    check_min_compute_capability(&device).expect(
        "compute capability must satisfy the mma.sync/ldmatrix/cp.async minimum for this bench",
    );

    let source = mma_f16_source();

    let cases: &[(&'static str, GemmShape, CompiledDims)] = &[
        (
            "c12-static-mnk-1024",
            GemmShape::new(1024, 1024, 1024),
            CompiledDims::STATIC_MNK,
        ),
        (
            "c12-static-mnk-4096",
            GemmShape::new(4096, 4096, 4096),
            CompiledDims::STATIC_MNK,
        ),
        (
            "c12-dynamic-all-4096",
            GemmShape::new(4096, 4096, 4096),
            CompiledDims::DYNAMIC_ALL,
        ),
    ];

    for &(label, shape, compiled) in cases {
        let descriptor = bench_descriptor(label, shape, compiled);
        let key = bench_key(&device, descriptor, source);

        let mut compile_samples = Vec::with_capacity(TRIALS);
        let mut store_samples = Vec::with_capacity(TRIALS);
        let mut warm_samples = Vec::with_capacity(TRIALS);
        // trial ごとの「compile + store」合計（cold 合計）を独立にサンプル化する（中央値は線形でない
        // ため、区間別中央値の和ではなく、trial 単位で対にした和の配列へ `median_q1_q3` を適用する）。
        let mut cold_total_samples = Vec::with_capacity(TRIALS);

        for _ in 0..TRIALS {
            let sample = measure_cold_warm_trial(&device, &key, source);
            compile_samples.push(sample.compile_secs);
            store_samples.push(sample.store_secs);
            warm_samples.push(sample.warm_load_secs);
            cold_total_samples.push(sample.compile_secs + sample.store_secs);
        }

        let compile_q = median_q1_q3(&compile_samples)
            .expect("5 non-NaN compile-time samples must yield quartiles");
        let store_q = median_q1_q3(&store_samples)
            .expect("5 non-NaN store-time samples must yield quartiles");
        let warm_q = median_q1_q3(&warm_samples)
            .expect("5 non-NaN warm-load-time samples must yield quartiles");
        let cold_total_q = median_q1_q3(&cold_total_samples)
            .expect("5 non-NaN cold-total-time samples must yield quartiles");
        let cold_total_median = cold_total_q.median;

        // `--nocapture` 実行時のみ観測される構造化出力（実装計画 §4.1）。
        // 実測値は `docs/perf/cuda-jit-cache-benchmark.md` へ転記する。
        // `warm_faster`／`speedup_x` は記録のみ（本ファイル冒頭ドキュメン
        // テーションコメント「hard assert を撤去した理由」参照）。GPU
        // クロック挙動・他プロセス競合等の環境揺らぎを hard assert に
        // 持ち込まないための safety-side な判断であり TFLOPS の非 gating
        // 方針（[`jit_cache_bench_module_load_and_throughput_parity`]）と
        // 対称にしている。
        println!(
            "[jit_cache_bench:cold_vs_warm] descriptor={label} \
             compile_median_s={:.6} (q1={:.6}, q3={:.6}) \
             store_median_s={:.6} (q1={:.6}, q3={:.6}) \
             cold_total_median_s={cold_total_median:.6} (q1={:.6}, q3={:.6}) \
             warm_load_median_s={:.6} (q1={:.6}, q3={:.6}) \
             speedup_x={:.2} warm_faster={} \
             — record only, non-gating (see module doc comment)",
            compile_q.median,
            compile_q.q1,
            compile_q.q3,
            store_q.median,
            store_q.q1,
            store_q.q3,
            cold_total_q.q1,
            cold_total_q.q3,
            warm_q.median,
            warm_q.q1,
            warm_q.q3,
            cold_total_median / warm_q.median.max(f64::EPSILON),
            warm_q.median < cold_total_median,
        );
    }
}

/// 受け入れ基準 1 の「スループット」節（実装計画 §4.2）: (a) フレッシュコンパイル PTX と
/// (b) キャッシュ経由でロードした PTX それぞれのモジュールロード時間（5 回計測中央値）を記録し、
/// 両者から起動した GEMM（f16・4096³）が bit 一致することを検証する。TFLOPS は記録のみで
/// hard assert にしない（環境揺らぎを含む数値をゲート条件にしない。実装計画 §8）。
///
/// TFLOPS の計測区間は kernel launch + sync のみ（出力バッファ確保・H2D/D2H を含まない）。正当性
/// 確認用の D2H は計測区間の外で 1 回だけ別途実行する（兄弟ベンチ
/// `examples/gemm_mma_bench.rs::measure_mma_f16`・`gemm_mma.rs::CudaMmaGemm::launch_f16` と
/// 計測境界を揃える）。
#[test]
#[ignore = "CUDA 実機（NVRTC 搭載・compute capability 8.0 以上）必須。#534"]
fn jit_cache_bench_module_load_and_throughput_parity() {
    let device =
        CudaDevice::new(0).expect("CUDA device must be available on the ignored bench runner");
    check_min_compute_capability(&device).expect(
        "compute capability must satisfy the mma.sync/ldmatrix/cp.async minimum for this bench",
    );

    let source = mma_f16_source();
    let (m, n, k) = (4096u32, 4096u32, 4096u32);
    let shape = GemmShape::new(m, n, k);
    let descriptor = bench_descriptor("c12-throughput-4096", shape, CompiledDims::DYNAMIC_ALL);
    let key = bench_key(&device, descriptor, source);

    let ptx_fresh = compile_ptx(source, device.arch()).expect(
        "NVRTC compile of the production mma_f16 kernel source must succeed on the bench runner",
    );

    // `_root_guard` は関数を抜ける際（panic 経路含む）に一時ディレクトリを
    // 自動で片付ける（`TempDirGuard` の `Drop` 実装参照）。以降の `root` 参照はすべて `.path()` 経由。
    let _root_guard = fresh_temp_dir("throughput");
    let root = _root_guard.path();
    store_cache_entry_in(root, &key, source, &ptx_fresh.to_src())
        .expect("store_cache_entry_in must succeed against a fresh, writable temp root");
    let cached = load_cache_entry_in(root, &key, source)
        .expect("load_cache_entry_in must not error against the entry just stored")
        .expect("a cache hit is expected immediately after store_cache_entry_in in a single-writer trial");
    assert_eq!(
        cached.kernel_ptx,
        ptx_fresh.to_src(),
        "cache-loaded PTX must byte-match the freshly compiled PTX before the module-load comparison"
    );
    let ptx_cached = Ptx::from_src(cached.kernel_ptx);

    // モジュールロード+シンボル解決時間（5 回計測中央値）。`load_module`
    // （`cuModuleLoadData`。PTX→SASS JIT はここで実行される）に加えて
    // `load_function("gemm_mma_f16")`（`cuModuleGetFunction`。シンボル
    // 解決）まで計測区間に含める。`load_module` はロードごとに独立した
    // `CUmodule` を作るため、同じ `Ptx` を複数回ロードしても直前のロード
    // 結果を再利用しない。区間を `load_module` のみに絞らないのは、
    // cudarc（`cudarc-0.19.8` `driver/safe/core.rs`）の実装上
    // `load_function` の `cuModuleGetFunction` コストが `load_module` と
    // 独立した別ステップであり、「起動可能な `CudaFunction` を得るまで」
    // の実測を優先するため（狭めると `load_function` の寄与が計測から
    // 漏れ、`docs/perf/cuda-jit-cache-benchmark.md` へ転記する一次データ
    // が実際の起動コストを過小評価してしまう）。
    let module_load_and_resolve_secs = |ptx: &Ptx| -> f64 {
        let t = Instant::now();
        let _func = device
            .context()
            .load_module(ptx.clone())
            .expect("load_module must succeed for a PTX this test just compiled/cache-loaded")
            .load_function("gemm_mma_f16")
            .expect("gemm_mma_f16 entry point must be present in the compiled module");
        t.elapsed().as_secs_f64()
    };

    let mut fresh_load_samples = Vec::with_capacity(TRIALS);
    let mut cached_load_samples = Vec::with_capacity(TRIALS);
    // trial 内 ABBA カウンターバランスでロード順バイアスを相殺する: 各 trial 内で
    // fresh→cached→cached→fresh の 4 回を測り、各経路の代表値を「同一 trial 内 2 計測の平均」とする
    // （経路ごとに先行 1 回・後行 1 回が対になり、ドライバの PTX→SASS キャッシュ・初回初期化コスト等の
    // 順序依存コストが相殺される）。外側は `TRIALS`（5）回のまま
    // （`.claude/rules/coding-rust.md`「ベンチは 5 回計測の中央値」規約。乱数は使わない決定的手順）。
    for _ in 0..TRIALS {
        let a = module_load_and_resolve_secs(&ptx_fresh);
        let b = module_load_and_resolve_secs(&ptx_cached);
        let c = module_load_and_resolve_secs(&ptx_cached);
        let d = module_load_and_resolve_secs(&ptx_fresh);
        fresh_load_samples.push((a + d) / 2.0);
        cached_load_samples.push((b + c) / 2.0);
    }
    let fresh_load_q = median_q1_q3(&fresh_load_samples)
        .expect("5 non-NaN fresh-PTX module-load samples must yield quartiles");
    let cached_load_q = median_q1_q3(&cached_load_samples)
        .expect("5 non-NaN cached-PTX module-load samples must yield quartiles");

    // ラベルは `load_module`（PTX→SASS JIT）+ `load_function`
    // （シンボル解決）の合算区間であることを明示する（上の
    // `module_load_and_resolve_secs` コメント参照）。
    println!(
        "[jit_cache_bench:module_load] fresh_ptx_load_and_resolve_median_s={:.6} (q1={:.6}, q3={:.6}) \
         cached_ptx_load_and_resolve_median_s={:.6} (q1={:.6}, q3={:.6})",
        fresh_load_q.median,
        fresh_load_q.q1,
        fresh_load_q.q3,
        cached_load_q.median,
        cached_load_q.q1,
        cached_load_q.q3,
    );

    // スループット比較用に、それぞれの PTX から起動可能な `CudaFunction`
    // を 1 個ずつ確保する（上のループはロード時間の計測のみが目的で、
    // ロードした `CudaFunction` を保持しないため別途ロードし直す）。
    let func_fresh = device
        .context()
        .load_module(ptx_fresh.clone())
        .expect("load_module must succeed for the freshly compiled PTX")
        .load_function("gemm_mma_f16")
        .expect("gemm_mma_f16 entry point must be present in the freshly compiled module");
    let func_cached = device
        .context()
        .load_module(ptx_cached.clone())
        .expect("load_module must succeed for the cache-loaded PTX")
        .load_function("gemm_mma_f16")
        .expect("gemm_mma_f16 entry point must be present in the cache-loaded module");

    // 起動前検証: `MmaKernelConfig::default()` は `mma_f16_source()` の
    // 展開元 config（本ファイル冒頭コメント）と一致するため、その
    // `validate_launch_shape`／既存の `validate_mma_alignment`・
    // `validate_mma_grid_bounds`（`gemm_mma.rs`。判定ロジックを複製
    // しない）をそのまま再利用する。
    let cfg = MmaKernelConfig::default();
    cfg.validate_launch_shape(m, n, k)
        .expect("shape (4096,4096,4096) must satisfy the all-Dynamic default config's launch shape contract");
    validate_mma_alignment(n, k).expect("n・k=4096 are both multiples of 8 by construction");
    validate_mma_grid_bounds(m).expect("m=4096 is far below the CUDA grid_dim.y limit");

    let (a, b) = gen_ab(534, m, n, k);
    validate_gemm_dims(a.len(), b.len(), m, n, k)
        .expect("gen_ab must produce host buffers whose lengths match (m,n,k)");

    let stream = device.stream();
    let a_dev = stream
        .clone_htod(&a)
        .expect("H2D transfer of A must succeed on the bench runner");
    let b_dev = stream
        .clone_htod(&b)
        .expect("H2D transfer of B must succeed on the bench runner");
    let launch_config = cfg.launch_config(m, n);
    let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

    // `func`（cache-loaded／fresh いずれの経路でも、起動引数の並び・個数は
    // `kernels_mma.rs::CompiledMmaKernel::launch_f16` と同一契約）を起動し完了を待つ（H2D/D2H・
    // 出力バッファ確保を含まない「GPU 実行のみ」の区間。`gemm_mma.rs::CudaMmaGemm::launch_f16` と
    // 同型の SAFETY 根拠・同じ計測境界で、兄弟ベンチ `examples/gemm_mma_bench.rs::measure_mma_f16`
    // も `launch_f16` のみを反復対象にする）。D2H は本関数の外で一度だけ行い TFLOPS の計測区間に
    // 含めない（反復ごとの `alloc_zeros`・出力 `clone_dtoh` は end-to-end 値になり比較できない）。
    let launch_gemm = |func: &cudarc::driver::CudaFunction,
                       c_dev: &mut cudarc::driver::CudaSlice<f16>| {
        // SAFETY: 引数は a_dev/b_dev/c_dev（上で m*k/k*n/m*n 要素として
        // 確保・検証済み）と m_i/n_i/k_i の 5 個・型・個数が、上記
        // `validate_gemm_dims`／`validate_mma_alignment`／
        // `validate_mma_grid_bounds`／`cfg.validate_launch_shape` で
        // 検証済みの m/n/k と 1:1 対応する。grid/block は同じく検証済みの
        // m/n から `cfg.launch_config` が導出したもののみを使う。これは
        // `CompiledMmaKernel::launch_f16`（`kernels_mma.rs`）の SAFETY 根拠
        // と同型であり、本関数はそれを「キャッシュ経由でロードした
        // `CudaFunction` を安全に起動する」ためだけに手動で再現している
        // （`CompiledMmaKernel` はコンパイル経路を自身の `RenderedMmaKernel::
        // compile` に固定しており、外部から得た `Ptx`／`CudaFunction` を
        // 受け付ける構築経路を持たないため。本ファイル冒頭コメント参照）。
        // カーネル内の手動境界チェック（REQ-8）は fresh／cached いずれの
        // 経路でロードしても同一 PTX 内容（本テストが上で bit 一致を
        // assert 済み）のため同一に働く。カーネルのエピローグは C の
        // 各要素へガード付き store を行う（累積しない）ため、`c_dev` を
        // 計測反復間で使い回しても書き込み結果は反復ごとに独立する。
        unsafe {
            stream
                .launch_builder(func)
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(c_dev)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(launch_config)
                .expect("kernel launch must succeed for a shape validated just above");
        }
        stream
            .synchronize()
            .expect("stream synchronize must succeed on the bench runner");
    };

    // 正当性確認（bit 一致）専用の 1 回限りの実行: 出力バッファを新規
    // 確保し、起動+sync 後に D2H で回収する。TFLOPS 計測区間の外で行う
    // ため、この D2H は絶対 TFLOPS 値には影響しない。
    let run_gemm_and_download = |func: &cudarc::driver::CudaFunction| -> Vec<f16> {
        let mut c_dev = stream
            .alloc_zeros::<f16>((m as usize) * (n as usize))
            .expect("device output buffer allocation must succeed on the bench runner");
        launch_gemm(func, &mut c_dev);
        stream
            .clone_dtoh(&c_dev)
            .expect("D2H transfer of C must succeed on the bench runner")
    };

    let c_fresh = run_gemm_and_download(&func_fresh);
    let c_cached = run_gemm_and_download(&func_cached);
    assert_eq!(
        c_fresh, c_cached,
        "GEMM output launched from the freshly compiled PTX and from the cache-loaded PTX must \
         bit-match (both PTX byte-identical; identical instruction stream must yield identical \
         accumulation order)"
    );

    // スループット（TFLOPS）は記録のみに留め、hard assert の対象にしない
    // （本ファイル冒頭コメント・実装計画 §8「スループット差の flaky 化」
    // への安全側判断）。`bench_harness::protocol::run` の warmup/iters 下限
    // （20 回以上。TASK-8.1）をそのまま満たす既定 `MeasurementConfig` を使う。
    // 計測区間は `launch_gemm`（kernel launch + sync のみ）に限定し、
    // 出力バッファは `bench_run` の外で 1 回だけ確保して反復間で使い回す
    // （`examples/gemm_mma_bench.rs::measure_mma_f16` と同じ設計。上記参照）。
    let measurement_cfg = MeasurementConfig::default();
    let flops = 2.0_f64 * f64::from(m) * f64::from(n) * f64::from(k);

    let mut c_dev_fresh = stream
        .alloc_zeros::<f16>((m as usize) * (n as usize))
        .expect("device output buffer allocation must succeed on the bench runner");
    let mut c_dev_cached = stream
        .alloc_zeros::<f16>((m as usize) * (n as usize))
        .expect("device output buffer allocation must succeed on the bench runner");

    // TFLOPS 計測を round 内 ABBA カウンターバランスで行う: 各 round 内で fresh→cached→cached→fresh
    // の 4 回 `bench_harness::run` を実行し、各経路の round 代表値を「同一 round 内 2 run の
    // `median_secs` の平均」とする（経路ごとに先行 1 回・後行 1 回が対になり、GPU クロック・温度・
    // 電力制限の時間変動〈DVFS 等〉による順序バイアスが相殺される）。TFLOPS は平均後の secs から
    // 算出する。外側は `ROUNDS`（5）回のまま（coding-rust.md の 5 回規約。偶数化は規約逸脱のため
    // 採らない）。gating 方針（TFLOPS は non-gating）は本関数冒頭コメント参照。
    const ROUNDS: usize = 5;
    let mut fresh_tflops_samples = Vec::with_capacity(ROUNDS);
    let mut cached_tflops_samples = Vec::with_capacity(ROUNDS);
    let mut fresh_secs_samples = Vec::with_capacity(ROUNDS);
    let mut cached_secs_samples = Vec::with_capacity(ROUNDS);

    for _ in 0..ROUNDS {
        let run_a = bench_harness::run(&measurement_cfg, || {
            launch_gemm(&func_fresh, &mut c_dev_fresh);
        })
        .expect("protocol::run must succeed with the default (20/20) measurement config");
        let run_b = bench_harness::run(&measurement_cfg, || {
            launch_gemm(&func_cached, &mut c_dev_cached);
        })
        .expect("protocol::run must succeed with the default (20/20) measurement config");
        let run_c = bench_harness::run(&measurement_cfg, || {
            launch_gemm(&func_cached, &mut c_dev_cached);
        })
        .expect("protocol::run must succeed with the default (20/20) measurement config");
        let run_d = bench_harness::run(&measurement_cfg, || {
            launch_gemm(&func_fresh, &mut c_dev_fresh);
        })
        .expect("protocol::run must succeed with the default (20/20) measurement config");

        let fresh_secs = (run_a.median_secs + run_d.median_secs) / 2.0;
        let cached_secs = (run_b.median_secs + run_c.median_secs) / 2.0;
        fresh_tflops_samples.push(flops / fresh_secs / 1e12);
        cached_tflops_samples.push(flops / cached_secs / 1e12);
        fresh_secs_samples.push(fresh_secs);
        cached_secs_samples.push(cached_secs);
    }

    let fresh_tflops_q = median_q1_q3(&fresh_tflops_samples)
        .expect("ROUNDS non-NaN fresh-PTX TFLOPS round samples must yield quartiles");
    let cached_tflops_q = median_q1_q3(&cached_tflops_samples)
        .expect("ROUNDS non-NaN cached-PTX TFLOPS round samples must yield quartiles");
    let fresh_secs_q = median_q1_q3(&fresh_secs_samples)
        .expect("ROUNDS non-NaN fresh-PTX median_secs round samples must yield quartiles");
    let cached_secs_q = median_q1_q3(&cached_secs_samples)
        .expect("ROUNDS non-NaN cached-PTX median_secs round samples must yield quartiles");

    println!(
        "[jit_cache_bench:throughput] shape=(4096,4096,4096) \
         fresh_tflops={:.2} (median_s={:.6}) \
         cached_tflops={:.2} (median_s={:.6}) \
         — kernel launch + sync only (excludes buffer alloc/D2H; comparable with \
         gemm_mma_bench::measure_mma_f16), record only, non-gating (see module doc comment), \
         ABBA counter-balanced order within each round (ROUNDS={ROUNDS}, see comment above)",
        fresh_tflops_q.median, fresh_secs_q.median, cached_tflops_q.median, cached_secs_q.median,
    );

    // `root`（`_root_guard`）は関数終了時に `Drop` で自動的に片付けられる。
}
