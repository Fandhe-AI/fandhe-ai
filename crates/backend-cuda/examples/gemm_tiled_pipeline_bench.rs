//! tiled f32（本番既定）・tiled pipeline（cp.async 3 stage・4 stage）・TMA 各腕の比較ベンチ実測バイナリ。
//!
//! 「N=4096 での改善値（5 回計測中央値）」の実測手段。計測コアは `bench-harness::run`
//! （warmup・計測各 20 回以上、中央値/Q1/Q3）で、`gemm_mma_bench.rs` と同じ。
//! `examples/` に置くのは、通常の `cargo test`／CI ではビルド検証のみにするため。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example gemm_tiled_pipeline_bench --release
//! ```
//!
//! CUDA・NVRTC 非搭載や sm_80 未満（cp.async 非対応）では経路ごとにスキップし理由を表示する。
//! 実測値は `docs/perf/cuda-gemm-tiled-pipeline.md` へ転記する。形状は pipeline 経路の整列制約
//! （`n`/`k` が 4 の倍数。`kernels_tiled_pipeline.rs` 冒頭）を満たす正方形のみ。
//!
//! 転送込み同士（`tiled_f32` vs `pipeline3`）と、GPU-only 同士（`launch_tiled_pipeline_f32` 等で
//! H2D/D2H・出力確保を計測外にした `*_gpu_only` 列）を分けて比べる。区間の違う TFLOPS を 1 つの比率へ
//! 混ぜると転送有無の差が改善として誤計上される。TMA 腕はテンソルマップ生成を計測ループ外で 1 回だけ行い、
//! ロード命令の実行時間のみを測る。主判定は同一タイル・同一 stage 数の cp.async 版との比。
//! 比率列は転送込みの `pipeline3_over_tiled`、GPU-only の `pipeline4_over_pipeline3_gpu_only`
//! （stage 数増の効果）・`pipeline128x64_over_pipeline3_gpu_only`（128×64×16 の演算密度 2 倍化の効果）、
//! 主判定 `tma_none_over_pipeline3_gpu_only`（64×64 の TMA 対 cp.async）と、同一 128×64 タイル・3 stage 同士の
//! `tma128_*_over_pipeline128x64_gpu_only`（`tma128_none`・`tma128_strided`）。
//! `tma_none_over_pipeline128x64_gpu_only` はタイル構成が異なるため参考値。
//! `B64` swizzle 腕は仮説段階で本番結線しない（`docs/backend-cuda-tma-gemm-load-design.md` §6）。
//! 列は起動＋同期の wall 時計で純カーネル時間ではない（`docs/perf/opp-kernel-gb10.md`）。ADOPT／REJECT の判定は #3215。

use bench_harness::rng::Xorshift64Star;
use bench_harness::{MeasurementConfig, run as bench_run};
use fandhe_ai_backend_cuda::{
    CudaDevice, CudaError, CudaGemm, TiledPipelineFunction, TmaRowMap, TmaSwizzleA,
    TmaTiledPipelineFunction,
};

/// 128×64×16 pipeline カーネル（イシュー #1343）の既定ステージ数。
/// `kernels_tiled_pipeline_128x64::TP128_DEFAULT_STAGES` と同値（本クレート
/// 内部定数は非公開のためベンチ側で値を複製する。`STAGE_3` と同じ判断）。
const STAGE_128X64_DEFAULT: u32 = 3;

/// 決定的シード（`gemm_mma_bench.rs` と同一値。過去 PoC・他ベンチと同じ
/// 入力分布に揃える）。
const SEED: u64 = 0xC0FFEE;

/// 既定（本番オブジェクトが保持する）ステージ数。GPU-only 比較用に
/// `CudaGemm::compile_tiled_pipeline_variant` で同一段数のハンドルを
/// 別途オンデマンドコンパイルする（`kernels_tiled_pipeline.rs::
/// TP_DEFAULT_STAGES` と同値。本クレート内部定数は非公開のためベンチ側で
/// 値を複製する）。
const STAGE_3: u32 = 3;

/// 4 stage 変種の比較対象ステージ数。
const STAGE_4: u32 = 4;

fn tflops(size: usize, median_secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / median_secs / 1e12
}

/// tiled f32（本番既定経路。転送込み）を計測する。イシュー #1137 以降、
/// 本ベンチが使う形状（すべて 4 の倍数の正方形状）では内部で cp.async
/// パイプライン版へ分岐するため、この列は「本番ディスパッチが実際に
/// 呼び出し元へ返す性能」を表す（`measure_tiled_f32_classic` が固定
/// classic 版のベースラインを別途提供する）。
fn measure_tiled_f32(gemm: &CudaGemm, size: usize, config: &MeasurementConfig) -> f64 {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let measurement = bench_run(config, || {
        gemm.run_tiled_f32(&a, &b, size as u32, size as u32, size as u32)
            .expect("tiled f32 GEMM must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops(size, measurement.median_secs)
}

/// tiled f32 classic 版（`kernels::TILED_F32` 固定・パイプライン非経由。
/// イシュー #1137）を、`measure_tiled_f32` と同じ計測区間（転送込み）で
/// 計測する。`#1137` 本番結線の before 値・A/B ベースラインとして使う
/// （`CudaGemm::run_tiled_f32_classic`。診断専用 API）。
fn measure_tiled_f32_classic(gemm: &CudaGemm, size: usize, config: &MeasurementConfig) -> f64 {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let measurement = bench_run(config, || {
        gemm.run_tiled_f32_classic(&a, &b, size as u32, size as u32, size as u32)
            .expect("tiled f32 classic GEMM must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops(size, measurement.median_secs)
}

/// tiled pipeline（既定 3 stage。転送込み）を計測する。`tiled_f32` と
/// 同じ計測区間（H2D/D2H 込み）のため `pipeline3_over_tiled` の分子として
/// 使ってよい。
fn measure_tiled_pipeline_default(gemm: &CudaGemm, size: usize, config: &MeasurementConfig) -> f64 {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let measurement = bench_run(config, || {
        gemm.run_tiled_pipeline_f32(&a, &b, size as u32, size as u32, size as u32)
            .expect("tiled pipeline GEMM must succeed on cp.async-capable runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops(size, measurement.median_secs)
}

/// tiled pipeline（任意ステージ数。オンデマンドコンパイル済みハンドル経由。
/// GPU 実行のみを計測——H2D/D2H・出力バッファ確保は計測区間外。
/// `gemm_mma_bench.rs::measure_mma_f16` と同じ計測方針）を計測する。
/// 3 stage・4 stage いずれの比較にもこの関数を使い、計測区間を揃える
/// （モジュールコメント「計測区間の統一」参照）。
fn measure_tiled_pipeline_gpu_only(
    gemm: &CudaGemm,
    func: &TiledPipelineFunction,
    size: usize,
    config: &MeasurementConfig,
) -> Result<f64, CudaError> {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let (a_dev, b_dev) = gemm.upload_f32(&a, &b)?;
    let mut c_dev = gemm.alloc_output_f32(size as u32, size as u32)?;

    // `bench_run` のクロージャは `FnMut()` （非 fallible）契約のため、
    // 計測中の CUDA 起動失敗をここで捕捉し、計測終了後に `Err` として
    // 返す（`gemm_wmma_tf32_staged_stages_bench.rs::measure_dyn_staged`
    // と同じ理由・同じ契約）。
    let mut first_err: Option<CudaError> = None;
    let measurement = bench_run(config, || {
        if first_err.is_some() {
            return;
        }
        if let Err(e) = gemm.launch_tiled_pipeline_f32(
            func,
            &a_dev,
            &b_dev,
            &mut c_dev,
            size as u32,
            size as u32,
            size as u32,
        ) {
            first_err = Some(e);
            return;
        }
        if let Err(e) = gemm.synchronize() {
            first_err = Some(e);
        }
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(tflops(size, measurement.median_secs))
}

/// TMA 版（`CudaGemm::launch_tiled_pipeline_tma_f32`。イシュー #1976）を
/// GPU 実行のみで計測する。[`measure_tiled_pipeline_gpu_only`] と同一の
/// 計測コア（`bench_run`・warmup/計測回数は同じ `MeasurementConfig`・
/// H2D/D2H と出力バッファ確保は計測区間外）を使い、GPU-only 列同士の
/// 比較が「転送有無の違い」を含まないようにする（モジュールコメント
/// 「計測区間の統一」参照）。テンソルマップ生成（`encode_tensor_map_2d_
/// f32`。ホスト側 driver 接触・ストリーム待機を伴う）は
/// `CudaGemm::prepare_tiled_pipeline_tma_maps` で計測ループの**外**に
/// 1 回だけ行い、ループ内は `launch_tiled_pipeline_tma_f32_prepared` の
/// カーネル起動＋`synchronize` のみとする（cp.async 版の GPU-only 列と
/// 同じく「起動＋同期」だけを測る。事前 encode の bit 同一性は
/// `tiled_pipeline_tma_prepared_matches_one_shot_launch_bit_exact` で担保。
/// tensor map キャッシュ自体は #1975／#1976 のスコープ外のまま）。
fn measure_tiled_pipeline_tma_gpu_only(
    gemm: &CudaGemm,
    func: &TmaTiledPipelineFunction,
    size: usize,
    config: &MeasurementConfig,
) -> Result<f64, CudaError> {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let (a_dev, b_dev) = gemm.upload_f32(&a, &b)?;
    let mut c_dev = gemm.alloc_output_f32(size as u32, size as u32)?;

    // テンソルマップの事前 encode（`encode_tensor_map_2d_f32`。ストリーム
    // 順序上の待機・`SyncOnDrop` によるイベント記録を伴う driver 接触）は
    // 計測ループの外で 1 回だけ行う（イシュー #1976。他の GPU-only 列
    // 〈`measure_tiled_pipeline_gpu_only`〉と同じく「ロード命令の実行時間
    // のみ」を計測するため）。
    let maps = gemm.prepare_tiled_pipeline_tma_maps(
        func,
        &a_dev,
        &b_dev,
        (size as u32, size as u32, size as u32),
    )?;

    // `bench_run` のクロージャは `FnMut()`（非 fallible）契約のため、
    // 計測中の CUDA 起動失敗をここで捕捉し、計測終了後に `Err` として
    // 返す（`measure_tiled_pipeline_gpu_only` と同じ理由・同じ契約）。
    let mut first_err: Option<CudaError> = None;
    let measurement = bench_run(config, || {
        if first_err.is_some() {
            return;
        }
        if let Err(e) = gemm.launch_tiled_pipeline_tma_f32_prepared(func, &maps, &mut c_dev) {
            first_err = Some(e);
            return;
        }
        if let Err(e) = gemm.synchronize() {
            first_err = Some(e);
        }
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(tflops(size, measurement.median_secs))
}

fn main() {
    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_bench: CUDA driver unavailable ({detail}); \
                 skipping."
            );
            return;
        }
        Err(other) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_bench: CudaDevice::new failed ({other}); \
                 skipping."
            );
            return;
        }
    };

    let gemm = match CudaGemm::new(&device) {
        Ok(g) => g,
        Err(e) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_bench: CudaGemm::new failed ({e}); nothing \
                 to measure. See docs/perf/cuda-gemm-tiled-pipeline.md."
            );
            return;
        }
    };

    if !gemm.tiled_pipeline_available() {
        println!(
            "tiled pipeline kernel unavailable ({:?}); pipeline columns will be skipped. \
             tiled_f32 column is still measured below for reference.",
            gemm.tiled_pipeline_unavailable_reason()
        );
    }

    // 3 stage・4 stage いずれも GPU-only 比較用にオンデマンドコンパイルする
    // （本番オブジェクトの初期化コストには影響しない独立経路。
    // `kernels_tiled_pipeline.rs` 冒頭コメント「stages=4 版はベンチ用途に
    // 限りオンデマンドでコンパイルする」参照。3 stage 側も同一経路で
    // コンパイルし直すのは、GPU-only 計測区間を 4 stage 側と厳密に揃える
    // ため——`CudaGemm::new` が保持する既定ハンドルへは `&self` 経由でしか
    // 到達できず、safe API の型で GPU-only 用途に流用できないため）。
    let stage3_func = match CudaGemm::compile_tiled_pipeline_variant(&device, STAGE_3) {
        Ok(f) => Some(f),
        Err(e) => {
            println!(
                "tiled pipeline (stages={STAGE_3}) on-demand compilation failed ({e}); \
                 GPU-only stage3 column will be skipped."
            );
            None
        }
    };
    let stage4_func = match CudaGemm::compile_tiled_pipeline_variant(&device, STAGE_4) {
        Ok(f) => Some(f),
        Err(e) => {
            println!(
                "tiled pipeline (stages={STAGE_4}) compilation failed ({e}); stage4 column \
                 will be skipped."
            );
            None
        }
    };

    // イシュー #1343: 128×64×16 pipeline カーネル（opt-in・#1344 の GB10
    // 実機比較用導線）。`measure_tiled_pipeline_gpu_only` は
    // `TiledPipelineFunction` の内部タイル構成タグ（`TiledPipelineTile`）を
    // 見て自身の grid/block 構成を導出するため、64×64 版と同じ関数を
    // そのまま再利用できる（計測区間は GPU-only 同士で統一。モジュール
    // コメント「計測区間の統一」参照）。
    let pipeline128x64_func =
        match CudaGemm::compile_tiled_pipeline_128x64_variant(&device, STAGE_128X64_DEFAULT) {
            Ok(f) => Some(f),
            Err(e) => {
                println!(
                    "tiled pipeline 128x64 (stages={STAGE_128X64_DEFAULT}) compilation failed \
                     ({e}); pipeline128x64 column will be skipped."
                );
                None
            }
        };

    // イシュー #1976: TMA 版（`None`／`B64` swizzle）を GPU-only 比較用に
    // オンデマンドコンパイルする（本番オブジェクトの初期化コストには
    // 影響しない独立経路。上記 `stage3_func`／`pipeline128x64_func` と
    // 同じ判断）。compute capability 9.0 未満（TMA 前提）や NVRTC
    // コンパイル失敗時は `CudaError::TiledPipelineUnavailable` 等を返し、
    // その旨を表示して該当列を skip する。
    let tma_none_func =
        match CudaGemm::compile_tiled_pipeline_tma_variant(&device, TmaSwizzleA::None) {
            Ok(f) => Some(f),
            Err(e) => {
                println!(
                    "tiled pipeline TMA (swizzle=None) compilation failed ({e}); tma_none column \
                 will be skipped."
                );
                None
            }
        };
    let tma_b64_func = match CudaGemm::compile_tiled_pipeline_tma_variant(&device, TmaSwizzleA::B64)
    {
        Ok(f) => Some(f),
        Err(e) => {
            println!(
                "tiled pipeline TMA (swizzle=B64) compilation failed ({e}); tma_b64 column \
                 will be skipped."
            );
            None
        }
    };

    // イシュー #3214: 128×64 TMA 版（Stage 2。候補 C1）の 2 腕。swizzle は
    // 128×64 では `None` のみ（B64 は fail-closed で拒否される）。
    let tma128_none_func = match CudaGemm::compile_tiled_pipeline_tma_128x64_variant(
        &device,
        TmaSwizzleA::None,
        TmaRowMap::Contiguous,
    ) {
        Ok(f) => Some(f),
        Err(e) => {
            println!(
                "tiled pipeline TMA 128x64 (rows=Contiguous) compilation failed ({e}); \
                 tma128_none column will be skipped."
            );
            None
        }
    };
    let tma128_strided_func = match CudaGemm::compile_tiled_pipeline_tma_128x64_variant(
        &device,
        TmaSwizzleA::None,
        TmaRowMap::Strided,
    ) {
        Ok(f) => Some(f),
        Err(e) => {
            println!(
                "tiled pipeline TMA 128x64 (rows=Strided) compilation failed ({e}); \
                 tma128_strided column will be skipped."
            );
            None
        }
    };

    for size in [256usize, 512, 1024, 2048, 4096] {
        let config = MeasurementConfig::default();

        let tiled = measure_tiled_f32(&gemm, size, &config);
        let tiled_classic = measure_tiled_f32_classic(&gemm, size, &config);
        let pipeline3 = gemm
            .tiled_pipeline_available()
            .then(|| measure_tiled_pipeline_default(&gemm, size, &config));
        let pipeline3_gpu_only = stage3_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!("size={size}: stage3 GPU-only measurement failed ({e}); skipping.");
                    None
                }
            }
        });
        let pipeline4_gpu_only = stage4_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!("size={size}: stage4 GPU-only measurement failed ({e}); skipping.");
                    None
                }
            }
        });
        let pipeline128x64_gpu_only = pipeline128x64_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!(
                        "size={size}: pipeline128x64 GPU-only measurement failed ({e}); \
                         skipping."
                    );
                    None
                }
            }
        });
        // イシュー #1976: TMA 版（`None`／`B64` swizzle）の GPU-only 列。
        let tma_none_gpu_only = tma_none_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_tma_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!("size={size}: tma_none GPU-only measurement failed ({e}); skipping.");
                    None
                }
            }
        });
        let tma_b64_gpu_only = tma_b64_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_tma_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!("size={size}: tma_b64 GPU-only measurement failed ({e}); skipping.");
                    None
                }
            }
        });

        // イシュー #3214: 128×64 TMA 版の GPU-only 列（計測コアは 64×64 の
        // TMA 列と共通。func がタイルを保持するため同じ関数を使える）。
        let tma128_none_gpu_only = tma128_none_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_tma_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!(
                        "size={size}: tma128_none GPU-only measurement failed ({e}); skipping."
                    );
                    None
                }
            }
        });
        let tma128_strided_gpu_only = tma128_strided_func.as_ref().and_then(|func| {
            match measure_tiled_pipeline_tma_gpu_only(&gemm, func, size, &config) {
                Ok(v) => Some(v),
                Err(e) => {
                    println!(
                        "size={size}: tma128_strided GPU-only measurement failed ({e}); skipping."
                    );
                    None
                }
            }
        });
        let ratio_over_p128 = |num: Option<f64>| match (pipeline128x64_gpu_only, num) {
            (Some(p128), Some(v)) if p128 != 0.0 => format!("{:.4}", v / p128),
            _ => "n/a".to_string(),
        };
        let tma128_none_over_pipeline128x64_gpu_only = ratio_over_p128(tma128_none_gpu_only);
        let tma128_strided_over_pipeline128x64_gpu_only = ratio_over_p128(tma128_strided_gpu_only);

        let fmt = |v: Option<f64>| v.map_or("n/a".to_string(), |x| format!("{x:.4}"));
        // 転送込み同士（`tiled_f32` vs `pipeline3`）の比率。
        let ratio_over_tiled = |num: Option<f64>| match num {
            Some(n) if tiled != 0.0 => format!("{:.4}", n / tiled),
            _ => "n/a".to_string(),
        };
        // イシュー #1137: 本番ディスパッチ（`tiled`。整列形状ではパイプライン
        // 版へ分岐）と固定 classic 版（`tiled_classic`）の比率。#1137 の
        // 採否判断における「同一プロトコルの before/after」に相当する。
        let dispatch_over_classic = if tiled_classic != 0.0 {
            format!("{:.4}", tiled / tiled_classic)
        } else {
            "n/a".to_string()
        };
        // GPU-only 同士（`pipeline3_gpu_only` vs `pipeline4_gpu_only`）の
        // 比率。stage 数増加そのものの効果を転送有無の差から切り離して表す。
        let pipeline4_over_pipeline3_gpu_only = match (pipeline3_gpu_only, pipeline4_gpu_only) {
            (Some(p3), Some(p4)) if p3 != 0.0 => format!("{:.4}", p4 / p3),
            _ => "n/a".to_string(),
        };
        // イシュー #1343: 128×64 版（GPU-only）と既定 3 stage の 64×64 版
        // （GPU-only）の比率。演算密度 2 倍化そのものの効果を、#1344 が
        // GB10 実機で結線可否を判断するための一次データとして記録する
        // （本イシューでは未実測であることを README・docs 側に明記する）。
        let pipeline128x64_over_pipeline3_gpu_only =
            match (pipeline3_gpu_only, pipeline128x64_gpu_only) {
                (Some(p3), Some(p128)) if p3 != 0.0 => format!("{:.4}", p128 / p3),
                _ => "n/a".to_string(),
            };
        // イシュー #1976: TMA 版（GPU-only）と cp.async pipeline 版
        // （GPU-only）の比率。`tma_*_over_pipeline3_gpu_only` が主判定
        // （同一 64×64 タイル・同一 stage 数との比較。ロード命令の違いの
        // みを表す）、`tma_*_over_pipeline128x64_gpu_only` は参考値
        // （タイル構成が異なる）。
        let tma_none_over_pipeline3_gpu_only = match (pipeline3_gpu_only, tma_none_gpu_only) {
            (Some(p3), Some(tma)) if p3 != 0.0 => format!("{:.4}", tma / p3),
            _ => "n/a".to_string(),
        };
        let tma_none_over_pipeline128x64_gpu_only =
            match (pipeline128x64_gpu_only, tma_none_gpu_only) {
                (Some(p128), Some(tma)) if p128 != 0.0 => format!("{:.4}", tma / p128),
                _ => "n/a".to_string(),
            };
        let tma_b64_over_pipeline3_gpu_only = match (pipeline3_gpu_only, tma_b64_gpu_only) {
            (Some(p3), Some(tma)) if p3 != 0.0 => format!("{:.4}", tma / p3),
            _ => "n/a".to_string(),
        };
        let tma_b64_over_pipeline128x64_gpu_only = match (pipeline128x64_gpu_only, tma_b64_gpu_only)
        {
            (Some(p128), Some(tma)) if p128 != 0.0 => format!("{:.4}", tma / p128),
            _ => "n/a".to_string(),
        };

        println!(
            "size={size} tiled_f32_tflops={:.4} tiled_f32_classic_tflops={:.4} \
             dispatch_over_classic={} pipeline3_tflops={} \
             pipeline3_over_tiled={} | pipeline3_gpu_only_tflops={} \
             pipeline4_gpu_only_tflops={} pipeline4_over_pipeline3_gpu_only={} | \
             pipeline128x64_gpu_only_tflops={} pipeline128x64_over_pipeline3_gpu_only={} | \
             tma_none_gpu_only_tflops={} tma_none_over_pipeline3_gpu_only={} \
             tma_none_over_pipeline128x64_gpu_only={} | tma_b64_gpu_only_tflops={} \
             tma_b64_over_pipeline3_gpu_only={} tma_b64_over_pipeline128x64_gpu_only={} | \
             tma128_none_gpu_only_tflops={} tma128_none_over_pipeline128x64_gpu_only={} \
             tma128_strided_gpu_only_tflops={} \
             tma128_strided_over_pipeline128x64_gpu_only={}",
            tiled,
            tiled_classic,
            dispatch_over_classic,
            fmt(pipeline3),
            ratio_over_tiled(pipeline3),
            fmt(pipeline3_gpu_only),
            fmt(pipeline4_gpu_only),
            pipeline4_over_pipeline3_gpu_only,
            fmt(pipeline128x64_gpu_only),
            pipeline128x64_over_pipeline3_gpu_only,
            fmt(tma_none_gpu_only),
            tma_none_over_pipeline3_gpu_only,
            tma_none_over_pipeline128x64_gpu_only,
            fmt(tma_b64_gpu_only),
            tma_b64_over_pipeline3_gpu_only,
            tma_b64_over_pipeline128x64_gpu_only,
            fmt(tma128_none_gpu_only),
            tma128_none_over_pipeline128x64_gpu_only,
            fmt(tma128_strided_gpu_only),
            tma128_strided_over_pipeline128x64_gpu_only,
        );
    }
}
