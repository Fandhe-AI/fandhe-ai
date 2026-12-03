//! sm_121 実機のデバイス属性・L1/L2 実効帯域を実測記録するための spike バイナリ（#482）。
//!
//! 後続の CUDA GEMM 最適化（共有メモリ予算からのパイプライン段数逆算・タイル候補列挙・L2 スウィズル等）は
//! DeepGEMM 型の「SMEM 予算逆算」「L1/L2 帯域コストモデル」を前提とするが、その定数は Hopper（SM90）固有値
//! （DeepGEMM `csrc/jit_kernels/heuristics/sm90.hpp`）で、DGX Spark GB10（sm_121）へ流用できない。
//! 本バイナリは実装変更を伴わない計測で、`docs/perf/sm121-device-attributes.md` へ記録する材料を出力する。
//!
//! - 構成: (1) デバイス属性ダンプ（SMEM/SM・SM 数・レジスタ・L2 サイズ・クロック等）、
//!   (2) L1/L2/global の実効帯域マイクロベンチ（grid-stride コピーカーネル。5 回以上計測の中央値。
//!   `.claude/rules/coding-rust.md`）。
//! - 配置: `examples/` に置くのは、通常の `cargo test`／CI では実行せずビルド検証だけを走らせるため
//!   （`cuda_floor_bench.rs` と同じ判断。`.claude/rules/ci.md`）。CUDA 非搭載環境では `CudaDevice::new` の
//!   失敗を検出した時点でスキップ終了する。
//! - 実行: 出力を上記ドキュメントの表へ転記する（実機接続不能な環境では「skipping」のみ。
//!   実測記録は別途実機実行が必要）。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example device_attributes_dump --release
//! ```
//!
//! - L1 帯域の限界: SM 単体を占有して L1 のみを計測するマイクロベンチは実装コストが高いため、global／L2 相当
//!   （L2 サイズ未満のバッファへの繰り返しアクセス）の 2 段のみを実測し、L1 はスペック由来の値（出典明記）で記録する。

use bench_harness::{MeasurementConfig, run as bench_run};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use fandhe_ai_backend_cuda::{CudaDevice, CudaError, compile_ptx};

/// grid-stride の単純コピー（+1）カーネル。1 反復で 2N 要素分のメモリトラフィックを生成する（STREAM の `copy` 相当）。
///
/// - `repeats`: カーネル内部の外側ループで繰り返す。呼び出し側の起動は 1 回のみで、起動オーバーヘッドを
///   `repeats` に依らない定数にして希釈する（`measure_bandwidth_secs` の doc 参照）。
/// - ping-pong: `a`/`b` を反復ごとに読み出し役・書き込み役として入れ替える（r=0: b=a+1、r=1: a=b+1）。
///   同じアドレスへ同じ値を書くだけだと NVRTC の冗長ストア除去が最後の 1 回を残して消しうるが、
///   各反復が前反復の書き込みに依存するため除去できない（除去されると帯域が最大 64 倍過大評価される）。
/// - 境界検査: 内側ループの `i < n` は計測目的でも省略しない（REQ-8。`.claude/rules/coding-rust.md`）。
/// - 64 bit インデックス: `idx`/`stride`/`i` と引数 `n` は `unsigned long long`。32 bit だと最終反復の
///   `i += stride` が符号付きオーバーフロー（UB）になりうる。`unsigned int` でもラップして `i < n` を
///   再び満たし無限ループ化しうる。
/// - `volatile`: ping-pong の依存は同一スレッドの同一アドレスだけなので、NVRTC がレジスタ昇格して最後の
///   1 回分しか global メモリへ到達させないことがありうる（L2 計測ケースで起きやすい）。`a`/`b` を
///   `volatile` 経由にして各反復を実メモリアクセスとして強制する。
/// - トレードオフ: `volatile` はベクトル化・L1 経由も禁止するため、`global` 行は過小評価寄り、`l2` 行は
///   向きが一意でない（`docs/perf/sm121-device-attributes.md`「限界・注意」）。実測値は保守的な参考値。
///   実機で `volatile` を外した版と比較し（`nvdisasm` でロード／ストアが反復ごとに残るか）、外せるなら
///   本コメントごと更新する（#482）。
const BW_COPY_F32: &str = r#"
extern "C" __global__ void bw_copy_f32(float* __restrict__ a, float* __restrict__ b, unsigned long long n, unsigned int repeats) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    volatile float* va = a;
    volatile float* vb = b;
    for (unsigned int r = 0; r < repeats; ++r) {
        for (unsigned long long i = idx; i < n; i += stride) {
            if ((r & 1) == 0) {
                vb[i] = va[i] + 1.0f;
            } else {
                va[i] = vb[i] + 1.0f;
            }
        }
    }
}
"#;

/// 起動 1 回あたりのブロック内スレッド数（帯域計測カーネルは演算特性が
/// 単純なため、GEMM カーネル群〈`gemm.rs`〉のようなタイルサイズ制約を
/// 持たない。一般的な occupancy 確保値として 256 を用いる）。
const BW_BLOCK_THREADS: u32 = 256;

/// 1 計測サンプルあたりの「カーネル内部での」コピー繰り返し回数（`bw_copy_f32` の `repeats` 引数）。
///
/// L2 常駐サイズの小バッファはカーネル実行が数マイクロ秒程度で、起動・同期のオーバーヘッドが支配的に
/// なり帯域ではなくオーバーヘッドを測ってしまう。呼び出し側の起動を常に 1 回にして `repeats` を
/// カーネル内部の外側ループへ渡し、起動コストを `repeats` に依らない定数にして転送時間を `repeats` 倍に
/// 伸ばす（`measure_bandwidth_secs` の返す秒数は `BW_LAUNCH_REPEATS` で割った反復 1 回あたりの値）。
/// 起動を `repeats` 回連続で行う方式は、`synchronize()` の固定コストしか償却できず起動コストが回数に
/// 比例するため採らない。global（256 MiB）側は転送時間が支配的で影響は小さいが、両区分で同一の
/// 計測境界を使い比較可能性を保つ。
const BW_LAUNCH_REPEATS: u32 = 64;

/// grid-stride ループでバッファ全体を確実にカバーしつつ、SM 数に応じて
/// 十分な並列度（1 SM あたり複数ブロック）を確保するグリッド次元を返す。
/// `n` 要素を `BW_BLOCK_THREADS` で割った必要ブロック数と、SM 数ベースの
/// 占有率目安（`sm_count * 32`）の小さい方を採る
/// （バッファが小さい L2 計測時にブロック数だけが過大になるのを防ぐ）。
///
/// **`n: usize` を直接 `u32` へキャストしない（イシュー #482 Review 指摘）**:
/// 呼び出し元の `global_n`/`l2_n`（現状はそれぞれ 64 MiB 要素・
/// `L2_CACHE_SIZE/16` 要素相当）はいずれも `u32::MAX` を大きく下回るため
/// 現在の値では顕在化しないが、`n as u32` は `n >= 2^32` で暗黙に切り詰め、
/// `needed` が 0 になりうる（`bw_copy_f32` の起動が空グリッドになる、
/// または見かけ上の計測になる）。`measure_bandwidth_secs` がカーネル
/// 側インデックス演算を 64 bit 化した際に払った同種の慎重さ
/// （`u64::try_from` によるオーバーフロー検証。`measure_bandwidth_secs`
/// ドキュメンテーションコメント参照）とこの関数の契約を非対称にしない
/// ため、除算は `u64` で行い、`u32` へは `min(u32::MAX)` で飽和させて
/// から変換する（後続の `sm_count` ベースの上限 `min` により、
/// 実際に採用される値は通常はるかに小さい占有率目安側になるため、
/// この飽和が最終結果へ影響することはない）。
fn bw_grid_dim(n: usize, sm_count: u32) -> u32 {
    let needed_u64 = (n as u64).div_ceil(u64::from(BW_BLOCK_THREADS));
    let needed = u32::try_from(needed_u64).unwrap_or(u32::MAX);
    needed.min(sm_count.saturating_mul(32).max(1))
}

/// `BW_COPY_F32` を `arch` 向けにコンパイル・ロードする。
fn compile_bw_copy(device: &CudaDevice, arch: &str) -> Result<CudaFunction, CudaError> {
    let ptx = compile_ptx(BW_COPY_F32, arch)?;
    let func = device
        .context()
        .load_module(ptx)?
        .load_function("bw_copy_f32")?;
    Ok(func)
}

/// `n` 要素（f32）の src/dst バッファに対して `bw_copy_f32` を `bench_harness::run`
/// （warmup 20 回・計測 20 回以上・中央値/Q1/Q3。`.claude/rules/coding-rust.md`「ベンチは 5 回計測の中央値」）
/// で計測する。1 サンプルはカーネル起動 1 回（`repeats` に `BW_LAUNCH_REPEATS` を渡す）+ 1 回同期で、
/// 返す秒数は中央値を `BW_LAUNCH_REPEATS` で割った反復 1 回あたりの値（`bandwidth_gbps` が前提とする
/// 「1 反復で 2N 要素分のトラフィック」に揃えるため）。起動オーバーヘッドは `repeats` に依らない定数で、
/// 反復を増やすほど相対比率が小さくなる（`BW_LAUNCH_REPEATS` の doc 参照）。
/// バッファの初期値は計測に無関係なので `alloc_zeros` で確保し、ホスト⇔デバイス転送は計測区間の外に置く
/// （`cuda_floor_bench.rs` と同じ計測境界）。
fn measure_bandwidth_secs(
    device: &CudaDevice,
    func: &CudaFunction,
    n: usize,
    sm_count: u32,
) -> Result<f64, CudaError> {
    let stream = device.stream();
    // `a`/`b` は共にカーネル内で読み出し役・書き込み役を ping-pong で
    // 入れ替えるため両方 `mut`（`BW_COPY_F32` ドキュメンテーションコメント
    // 「`a`/`b` 間の ping-pong で `repeats` 反復を最適化から保護する」参照）。
    let mut a = stream.alloc_zeros::<f32>(n)?;
    let mut b = stream.alloc_zeros::<f32>(n)?;
    // カーネル側のインデックス演算（`idx`/`stride`/`i`）は 64 bit のため、host 側の検証も
    // `u64::try_from` に揃える（`BW_COPY_F32` の doc 参照）。64 bit ターゲットでは失敗しえないが、
    // `try_from` で特定の語長を暗黙に仮定しない。`unsafe` 起動の安全性根拠を本関数自身で強制する方針で、
    // 失敗時は `CudaError::InvalidShape`（GPU 起動前に外部由来の形状値へ境界チェックを課す A03 対策。
    // `.claude/rules/security.md`）。
    let n_u64 = u64::try_from(n).map_err(|_| CudaError::InvalidShape {
        detail: format!(
            "measure_bandwidth_secs: n={n} exceeds u64::MAX; \
             cannot pass as bw_copy_f32 kernel argument"
        ),
    })?;
    // `BW_LAUNCH_REPEATS` は既に `u32` 定数であり、カーネル側 `repeats`
    // 引数（`unsigned int`。`BW_COPY_F32` ドキュメンテーションコメント
    // 「grid-stride のインデックス演算を 64 bit にする」参照。`repeats`
    // 自体は小さい定数のため 32 bit のまま）と型・幅が一致するため
    // 変換不要でそのまま渡す。
    let repeats_u32 = BW_LAUNCH_REPEATS;
    let cfg = LaunchConfig {
        grid_dim: (bw_grid_dim(n, sm_count), 1, 1),
        block_dim: (BW_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };

    // `bench_run` のクロージャは `FnMut()`（戻り値なし）のため、`launch`/`synchronize` の失敗を
    // 直接伝播できない。最初のエラーをクロージャ外の `first_launch_err` へ退避し、`bench_run`
    // から戻った直後に `?` で合流させる（`.expect()` を使わず `Result` 契約を保つ。
    // `.claude/rules/coding-rust.md`）。
    let mut first_launch_err: Option<CudaError> = None;
    let measurement = bench_run(&MeasurementConfig::default(), || {
        // カーネル起動は 1 回のみ行い、コピーの `BW_LAUNCH_REPEATS` 回反復は
        // カーネル内部の外側ループ（`repeats` 引数）に委ねる。呼び出し側で
        // 複数回 `launch` する旧方式は起動コストそのものを償却できなかった
        // ため（定数 `BW_LAUNCH_REPEATS` のドキュメンテーションコメント
        // 参照）、起動 1 回・同期 1 回に統一する。
        //
        // SAFETY: `a`/`b` は直前に `n` 要素で確保済みで `n_u64 == n`
        // （usize→u64 変換は同一値の再表現であり切り詰めなし。上記
        // `n_u64` 算出コメント参照）。カーネル側の内側ループは 64 bit の
        // `i < n` を毎回検査するため（`BW_COPY_F32` 定義参照）、起動側の
        // グリッド構成に関わらず OOB アクセスは発生せず、`i += stride` の
        // インデックス演算も 64 bit のためオーバーフローしない（同ドキュ
        // メンテーションコメント「grid-stride のインデックス演算を
        // 64 bit にする」参照）。`repeats` 回のカーネル内反復は `a`/`b` を
        // 読み出し役・書き込み役として交互に入れ替えるだけで、各反復内
        // では常に一方から読み一方へ書く（同一反復内での読み書き対象は
        // 別バッファのため read-after-write ハザードはない。
        // `BW_COPY_F32` ドキュメンテーションコメント参照）。
        let launch_result = unsafe {
            stream
                .launch_builder(func)
                .arg(&mut a)
                .arg(&mut b)
                .arg(&n_u64)
                .arg(&repeats_u32)
                .launch(cfg)
        };
        if let Err(e) = launch_result {
            first_launch_err.get_or_insert(CudaError::from(e));
            return;
        }
        // カーネル起動は非同期のため、`synchronize()` を計測区間（このクロージャ）
        // 内に含めないと `Instant` の計測が起動オーバーヘッドのみを捉え、実行完了を
        // 待たない見かけ上の帯域（実測で 1 桁以上過大な値）になる
        // （`gemm.rs::launch_tiled_f32` 等の GEMM 起動 API が内部で同期する契約と
        // 同じ理由。PyTorch 参照計測境界を踏襲する `cuda_floor_bench.rs` の
        // 「計測境界の統一」と同様、GPU 実行完了までを計測区間に含める）。
        if let Err(e) = stream.synchronize() {
            first_launch_err.get_or_insert(CudaError::from(e));
        }
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    // `MeasurementConfig::default` の下限（warmup/計測とも 20 回）を
    // 満たせないケース（`bench_run` 自体の設定エラー）とは別に、CUDA
    // 実行時エラーはここで検査し、あれば本関数の `Result` として返す
    // （上記クロージャのコメント参照）。
    if let Some(e) = first_launch_err {
        return Err(e);
    }
    // カーネル内で `BW_LAUNCH_REPEATS` 回分の反復を実行した 1 起動分の
    // 秒数を計測しているため、反復 1 回あたり（= `bandwidth_gbps` が
    // 前提とする 2N 要素分のトラフィック 1 回分）の秒数へ正規化して返す。
    Ok(measurement.median_secs / f64::from(BW_LAUNCH_REPEATS))
}

/// 2N 要素分（読み出し N・書き込み N）の f32 トラフィックから実効帯域
/// （GB/s）を算出する。
fn bandwidth_gbps(n: usize, secs: f64) -> f64 {
    let bytes = 2.0 * (n as f64) * (std::mem::size_of::<f32>() as f64);
    bytes / secs / 1e9
}

/// clock_rate（kHz。`CU_DEVICE_ATTRIBUTE_CLOCK_RATE`）を用いて GB/s を
/// bytes/cycle へ換算する（DeepGEMM の `*_bandwidth_per_cycle` 定数群と
/// 同じ単位に揃えるため。イシュー #482 実装計画 §4 Step 2）。
///
/// **単位はデバイス全体（device-wide）であり per-SM ではない（イシュー
/// #482 Review 指摘）**: 引数 `gbps` は `bandwidth_gbps` が返すデバイス
/// 全体の実効帯域（global/L2 計測の合計トラフィック）をそのままクロックで
/// 割った値のため、本関数の戻り値も「デバイス全体の 1 サイクルあたり
/// バイト数」である。`docs/perf/sm121-device-attributes.md` のコストモデル
/// 定数表で L1 行が明示する `bytes/cycle/SM`（per-SM 単位）とは基準が
/// 異なるため、両者を同一列で比較・転記する際は per-SM 換算
/// （`device_wide_value / sm_count`）が必要（本関数はその換算を行わない。
/// 呼び出し側の `println!` ラベルに `device-wide` と明記して混同を防ぐ）。
fn bytes_per_cycle(gbps: f64, clock_khz: i32) -> f64 {
    let hz = (clock_khz as f64) * 1e3;
    if hz <= 0.0 {
        return f64::NAN;
    }
    (gbps * 1e9) / hz
}

fn print_attr(device: &CudaDevice, label: &str, attr: CUdevice_attribute) {
    match device.context().attribute(attr) {
        Ok(v) => println!("  {label} = {v}"),
        Err(e) => println!("  {label} = <error: {e:?}>"),
    }
}

fn main() {
    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            println!(
                "backend-cuda device_attributes_dump: CUDA driver unavailable ({detail}); skipping."
            );
            return;
        }
        Err(other) => {
            println!(
                "backend-cuda device_attributes_dump: CudaDevice::new failed ({other}); skipping."
            );
            return;
        }
    };

    println!(
        "device: name={} compute_capability={:?} arch={}",
        device.name(),
        device.compute_capability(),
        device.arch()
    );
    if let Ok(total) = device.context().total_mem() {
        println!(
            "  total_memory_bytes = {total} ({:.2} GiB)",
            total as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    println!("--- device attributes (docs/perf/sm121-device-attributes.md へ転記) ---");
    use CUdevice_attribute as A;
    print_attr(
        &device,
        "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
        A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    );
    print_attr(
        &device,
        "MAX_SHARED_MEMORY_PER_BLOCK",
        A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    );
    print_attr(
        &device,
        "MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
        A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    );
    print_attr(
        &device,
        "RESERVED_SHARED_MEMORY_PER_BLOCK",
        A::CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
    );
    print_attr(
        &device,
        "MULTIPROCESSOR_COUNT",
        A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    );
    print_attr(
        &device,
        "MAX_REGISTERS_PER_MULTIPROCESSOR",
        A::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    );
    print_attr(
        &device,
        "MAX_REGISTERS_PER_BLOCK",
        A::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
    );
    print_attr(
        &device,
        "L2_CACHE_SIZE",
        A::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    );
    print_attr(&device, "CLOCK_RATE", A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
    print_attr(
        &device,
        "MEMORY_CLOCK_RATE",
        A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    );
    print_attr(
        &device,
        "GLOBAL_MEMORY_BUS_WIDTH",
        A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    );
    print_attr(
        &device,
        "MAX_THREADS_PER_MULTIPROCESSOR",
        A::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
    );
    print_attr(
        &device,
        "MAX_THREADS_PER_BLOCK",
        A::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    );

    let sm_count = device
        .context()
        .attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(1);
    let l2_cache_bytes = device
        .context()
        .attribute(A::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        .ok()
        .and_then(|v| u32::try_from(v).ok());
    let clock_khz = device
        .context()
        .attribute(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)
        .unwrap_or(0);

    println!("--- L1/L2/global 実効帯域マイクロベンチ ---");
    let func = match compile_bw_copy(&device, device.arch()) {
        Ok(f) => f,
        Err(e) => {
            println!(
                "bw_copy_f32 kernel unavailable ({e}); bandwidth measurements skipped. \
                 See module doc \"L1 帯域計測の限界\" for the spec-value fallback policy."
            );
            return;
        }
    };

    // global: L2 サイズを大きく超えるバッファ（256 MiB/バッファ、src+dst
    // 合計 512 MiB）で計測し、L2 非依存の参照帯域とする。
    let global_n: usize = 64 * 1024 * 1024; // 256 MiB (f32 4 bytes)
    match measure_bandwidth_secs(&device, &func, global_n, sm_count) {
        Ok(secs) => {
            let gbps = bandwidth_gbps(global_n, secs);
            println!(
                "global: n={global_n} secs_per_iter={secs:.6} bandwidth={gbps:.2} GB/s \
                 bytes_per_cycle_device_wide={:.4}",
                bytes_per_cycle(gbps, clock_khz)
            );
        }
        Err(e) => println!("global bandwidth measurement failed: {e}"),
    }

    // L2: L2_CACHE_SIZE 未満に src+dst の合計が収まるようバッファを
    // `l2_bytes / 4 / size_of::<f32>()`（= L2_CACHE_SIZE/16 要素。src・dst
    // 双方を L2 に収めるため 1/2 ではなくさらに余裕を持たせる）に抑える。
    // 属性取得に失敗した場合は global より 1 桁小さい固定値へフォールバック
    // する（fail-soft。属性ダンプ自体の失敗は上のセクションで既に可視化済み
    // のため、ここでは帯域計測を継続する）。
    let (l2_n, l2_size_is_fallback): (usize, bool) = match l2_cache_bytes {
        Some(bytes) if bytes > 0 => (
            ((bytes as usize) / 4 / std::mem::size_of::<f32>()).max(1024),
            false,
        ),
        _ => {
            println!(
                "WARNING: L2_CACHE_SIZE attribute unavailable; falling back to a fixed small \
                 buffer size for the L2 measurement (result may not reflect actual L2 residency)."
            );
            (global_n / 16, true)
        }
    };
    match measure_bandwidth_secs(&device, &func, l2_n, sm_count) {
        Ok(secs) => {
            let gbps = bandwidth_gbps(l2_n, secs);
            // `l2_size_is_fallback` の場合、バッファサイズは L2_CACHE_SIZE
            // 実測値ではなく固定フォールバック値（`global_n / 16`）であり
            // L2 常駐を保証しない。そのままラベル "l2:" で出力すると
            // `docs/perf/sm121-device-attributes.md` の表へ誤って L2 実測値
            // として転記される危険があるため（イシュー #482 Review 指摘）、
            // ラベルを明確に区別し転記不可であることを明示する。
            let label = if l2_size_is_fallback {
                "l2_FALLBACK_SIZE_UNRELIABLE_DO_NOT_TRANSCRIBE"
            } else {
                "l2"
            };
            println!(
                "{label}: n={l2_n} (src+dst={} bytes, L2_CACHE_SIZE={:?} bytes) \
                 secs_per_iter={secs:.6} bandwidth={gbps:.2} GB/s \
                 bytes_per_cycle_device_wide={:.4}",
                2 * l2_n * std::mem::size_of::<f32>(),
                l2_cache_bytes,
                bytes_per_cycle(gbps, clock_khz)
            );
        }
        Err(e) => println!("L2 bandwidth measurement failed: {e}"),
    }

    println!(
        "NOTE: L1 実効帯域は本バイナリでは実測しない（モジュール冒頭ドキュメンテーション\
         コメント「L1 帯域計測の限界」参照）。docs/perf/sm121-device-attributes.md 側で\
         スペック値＋出典として記録すること。"
    );
    println!(
        "NOTE: 上記の実測値は docs/perf/sm121-device-attributes.md の実測記録表へ転記する\
         こと（イシュー #482）。コストモデル定数へのコード組み込みは C-8/C-9（#521・#524 等）\
         のスコープであり本バイナリでは行わない。"
    );
}

#[cfg(test)]
mod tests {
    use super::{bandwidth_gbps, bw_grid_dim, bytes_per_cycle};

    // `bw_grid_dim` は grid-stride ループでのカバレッジ確保が目的のため
    // 厳密な一致は不要だが、少なくとも 1 以上を返し、SM 数ベースの
    // 占有率目安を超えない（過大なブロック数でスケジューラを圧迫しない）
    // ことを回帰確認する。
    #[test]
    fn bw_grid_dim_is_bounded_by_sm_occupancy_estimate() {
        let g = bw_grid_dim(1_000_000, 16);
        assert!(g >= 1);
        assert!(g <= 16 * 32);
    }

    #[test]
    fn bw_grid_dim_covers_small_buffers_without_over_allocating() {
        // n=100, block=256 なら 1 ブロックで足りる。
        let g = bw_grid_dim(100, 16);
        assert_eq!(g, 1);
    }

    // 回帰確認: `n = 2^32` を `n as u32` で切り詰めると 0 に縮退し、`bw_grid_dim` が
    // 0 を返しえた（空グリッド起動）。`1usize << 32` は 32 bit ターゲットで無効な shift
    // のため、64 bit プラットフォーム限定で実行する。
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn bw_grid_dim_does_not_truncate_n_beyond_u32_max() {
        let g = bw_grid_dim(1usize << 32, 16);
        // 修正後は u64 で除算してから u32 へ飽和させるため、SM 数ベースの
        // 占有率目安（16 * 32 = 512）が採用される。
        assert_eq!(g, 512);
        assert!(g >= 1, "grid_dim が 0 だと bw_copy_f32 の起動が空になる");
    }

    #[test]
    fn bandwidth_gbps_computes_read_plus_write_traffic() {
        // n=1e9/8 要素・1 秒 → bytes = 2 * n * 4 = 1e9 bytes → 1 GB/s。
        let n = 125_000_000usize;
        let gbps = bandwidth_gbps(n, 1.0);
        assert!((gbps - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bytes_per_cycle_converts_gbps_and_clock_khz() {
        // 1 GB/s @ 1 GHz(=1_000_000 kHz) -> 1 byte/cycle。
        let v = bytes_per_cycle(1.0, 1_000_000);
        assert!((v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn bytes_per_cycle_handles_non_positive_clock_as_nan() {
        assert!(bytes_per_cycle(1.0, 0).is_nan());
    }
}
