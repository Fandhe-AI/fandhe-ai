//! persistent タイルキュー版 pipeline カーネルと既定（非 persistent）3 stage
//! pipeline カーネルの GPU-only 性能比較ベンチ（64×64・128×64 を `--tile` で選択）。
//! 実測手段・採否判断は `docs/perf/cuda-gemm-tiled-pipeline-persistent.md`。
//!
//! 計測コアは `gemm_tiled_pipeline_bench.rs` と同一。区間は H2D/D2H・出力バッファ確保を
//! 外に置く GPU-only で、persistent 版のタイルキューカウンタのゼロ化（`memset_zeros`）は
//! 起動コストとして区間に含める（`docs/perf/cuda-gemm-tiled-pipeline.md`「ゲート C の解釈注記」）。
//!
//! ## 実行手順
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example gemm_tiled_pipeline_persistent_bench \
//!   --release --features internal-diagnostics -- --tile both --blocks-per-sm auto
//! ```
//!
//! オプション（括弧内は既定）: `--sizes`（1024,2048,4096）・`--stages`（3。128×64 は
//! 2〜3 の範囲外だとそのタイルをスキップして理由を表示）・`--blocks-per-sm auto|<n>`
//! （auto。占有率実測）・`--tile 64x64|128x64|both`（both）。
//!
//! `--streamk on|off`（既定 `off`）で 64×64 タイルの Stream-K 版
//! （`CudaGemm::launch_tiled_pipeline_streamk_f32`）も同一区間（fixup 起動を含む GPU-only）で
//! 計測し、`streamk_gpu_only_tflops`・`streamk_over_pipeline3`・配布計画要約
//! （`remainder_tiles`/`q`/`sk_units`/`max_contributors`/`grid_blocks`）を追加出力する
//! （`docs/perf/cuda-gemm-tiled-pipeline-streamk.md` §5）。128×64 では未実装のため `n/a`。`off` では出力列を変えない。

use bench_harness::rng::Xorshift64Star;
use bench_harness::{MeasurementConfig, run as bench_run};
use fandhe_ai_backend_cuda::{
    CudaDevice, CudaError, CudaGemm, PersistentTiledPipelineFunction, StreamKPlan,
    StreamKTiledPipelineFunction, TiledPipelineFunction,
};

/// 決定的シード（`gemm_tiled_pipeline_bench.rs::SEED` と同一値。過去
/// PoC・他ベンチと同じ入力分布に揃える）。
const SEED: u64 = 0xC0FFEE;

/// 本ベンチが扱うタイル構成の選択（`--tile` 引数。イシュー #1347）。
/// `gemm.rs::TiledPipelineTile` と 1:1 対応するが、`--tile both` を表現
/// するため列挙を分ける（起動側は選択されたタイルごとに `TiledPipelineTile`
/// へ変換して各 API を呼ぶ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileSelect {
    Bm64Bn64,
    Bm128Bn64,
}

impl TileSelect {
    fn label(self) -> &'static str {
        match self {
            TileSelect::Bm64Bn64 => "64x64",
            TileSelect::Bm128Bn64 => "128x64",
        }
    }
}

fn tflops(size: usize, median_secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / median_secs / 1e12
}

/// 既定（非 persistent）pipeline カーネルの GPU-only 計測
/// （`gemm_tiled_pipeline_bench.rs::measure_tiled_pipeline_gpu_only` と
/// 同一実装。本ファイル単体で自己完結させるため複製する。64×64・128×64
/// どちらのタイルでコンパイルされた `func` でも `TiledPipelineFunction`
/// が内部でタグ経由に起動 config を導出するため呼び出し側は変わらない）。
fn measure_pipeline_gpu_only(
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

/// persistent タイルキュー版カーネルの GPU-only 計測（`&mut` ハンドル
/// 経由。タイルキューカウンタのゼロ化はモジュールコメント「計測区間の
/// 統一」参照）。
fn measure_persistent_gpu_only(
    gemm: &CudaGemm,
    func: &mut PersistentTiledPipelineFunction,
    size: usize,
    config: &MeasurementConfig,
) -> Result<f64, CudaError> {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let (a_dev, b_dev) = gemm.upload_f32(&a, &b)?;
    let mut c_dev = gemm.alloc_output_f32(size as u32, size as u32)?;

    let mut first_err: Option<CudaError> = None;
    let measurement = bench_run(config, || {
        if first_err.is_some() {
            return;
        }
        if let Err(e) = gemm.launch_tiled_pipeline_persistent_f32(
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

/// Stream-K 版（イシュー #1358）の GPU-only 計測（`&mut` ハンドル経由。
/// fixup 起動を含む区間。`measure_persistent_gpu_only` と同じ「タイル
/// キューカウンタのゼロ化を計測区間に含める」判断を踏襲する）。実際に
/// 使った [`StreamKPlan`]（最終起動分）も返す（出力列「配布計画要約」の
/// ため）。
fn measure_streamk_gpu_only(
    gemm: &CudaGemm,
    func: &mut StreamKTiledPipelineFunction,
    size: usize,
    config: &MeasurementConfig,
) -> Result<(f64, StreamKPlan), CudaError> {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f32> = rng.fill_vec(size * size);
    let b: Vec<f32> = rng.fill_vec(size * size);

    let (a_dev, b_dev) = gemm.upload_f32(&a, &b)?;
    let mut c_dev = gemm.alloc_output_f32(size as u32, size as u32)?;

    let mut first_err: Option<CudaError> = None;
    let mut last_plan: Option<StreamKPlan> = None;
    let measurement = bench_run(config, || {
        if first_err.is_some() {
            return;
        }
        match gemm.launch_tiled_pipeline_streamk_f32(
            func,
            &a_dev,
            &b_dev,
            &mut c_dev,
            size as u32,
            size as u32,
            size as u32,
        ) {
            Ok(plan) => last_plan = Some(plan),
            Err(e) => {
                first_err = Some(e);
                return;
            }
        }
        if let Err(e) = gemm.synchronize() {
            first_err = Some(e);
        }
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok((
        tflops(size, measurement.median_secs),
        last_plan.expect("bench_run must invoke the closure at least once"),
    ))
}

/// `--sizes`／`--stages`／`--blocks-per-sm`／`--tile`／`--streamk` の 5
/// 引数のみを扱う最小限のパーサ（外部依存を増やさない。値は整数パース・
/// 固定語彙照合のみ行い、シェル呼び出し等へは渡さない。
/// `.claude/rules/security.md` A03）。
struct Args {
    sizes: Vec<usize>,
    stages: u32,
    blocks_per_sm: Option<u32>,
    tiles: Vec<TileSelect>,
    streamk: bool,
}

fn parse_args() -> Args {
    let mut sizes = vec![1024usize, 2048, 4096];
    let mut stages = 3u32;
    let mut blocks_per_sm: Option<u32> = None;
    let mut tiles = vec![TileSelect::Bm64Bn64, TileSelect::Bm128Bn64];
    let mut streamk = false;

    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--sizes" if i + 1 < raw.len() => {
                sizes = raw[i + 1]
                    .split(',')
                    .map(|s| {
                        s.trim().parse::<usize>().unwrap_or_else(|_| {
                            panic!("--sizes に整数以外の値が含まれています: {s}")
                        })
                    })
                    .collect();
                i += 2;
            }
            "--stages" if i + 1 < raw.len() => {
                stages = raw[i + 1]
                    .trim()
                    .parse::<u32>()
                    .unwrap_or_else(|_| panic!("--stages に整数以外の値です: {}", raw[i + 1]));
                i += 2;
            }
            "--blocks-per-sm" if i + 1 < raw.len() => {
                let v = raw[i + 1].trim();
                blocks_per_sm = if v.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(v.parse::<u32>().unwrap_or_else(|_| {
                        panic!("--blocks-per-sm に auto/整数以外の値です: {v}")
                    }))
                };
                i += 2;
            }
            "--tile" if i + 1 < raw.len() => {
                let v = raw[i + 1].trim();
                tiles = match v {
                    "64x64" => vec![TileSelect::Bm64Bn64],
                    "128x64" => vec![TileSelect::Bm128Bn64],
                    "both" => vec![TileSelect::Bm64Bn64, TileSelect::Bm128Bn64],
                    other => panic!(
                        "--tile は 64x64|128x64|both のいずれかである必要があります: {other}"
                    ),
                };
                i += 2;
            }
            "--streamk" if i + 1 < raw.len() => {
                let v = raw[i + 1].trim();
                streamk = match v {
                    "on" => true,
                    "off" => false,
                    other => panic!("--streamk は on|off のいずれかである必要があります: {other}"),
                };
                i += 2;
            }
            other => {
                println!("unknown argument `{other}`; ignoring.");
                i += 1;
            }
        }
    }

    Args {
        sizes,
        stages,
        blocks_per_sm,
        tiles,
        streamk,
    }
}

/// 1 タイル構成分の非 persistent／persistent ハンドルをコンパイルし、
/// `args.sizes` 全形状を計測して 1 行ずつ出力する。`--tile` で選ばれた
/// タイルごとに `main` から呼ばれる（イシュー #1347）。
fn run_tile(gemm: &CudaGemm, device: &CudaDevice, args: &Args, tile: TileSelect) {
    let label = tile.label();

    let non_persistent_func = match tile {
        TileSelect::Bm64Bn64 => CudaGemm::compile_tiled_pipeline_variant(device, args.stages),
        TileSelect::Bm128Bn64 => {
            CudaGemm::compile_tiled_pipeline_128x64_variant(device, args.stages)
        }
    };
    let non_persistent_func = match non_persistent_func {
        Ok(f) => f,
        Err(e) => {
            println!(
                "tile={label} tiled pipeline (stages={}) compilation failed ({e}); nothing to \
                 measure for this tile.",
                args.stages
            );
            return;
        }
    };

    let persistent_func = match tile {
        TileSelect::Bm64Bn64 => CudaGemm::compile_tiled_pipeline_persistent_variant(
            device,
            args.stages,
            args.blocks_per_sm,
        ),
        TileSelect::Bm128Bn64 => CudaGemm::compile_tiled_pipeline_persistent_128x64_variant(
            device,
            args.stages,
            args.blocks_per_sm,
        ),
    };
    let mut persistent_func = match persistent_func {
        Ok(f) => f,
        Err(e) => {
            println!(
                "tile={label} persistent tiled pipeline (stages={}, blocks_per_sm={:?}) \
                 compilation failed ({e}); persistent column will be skipped for this tile.",
                args.stages, args.blocks_per_sm
            );
            for size in &args.sizes {
                let config = MeasurementConfig::default();
                match measure_pipeline_gpu_only(gemm, &non_persistent_func, *size, &config) {
                    Ok(v) => println!(
                        "size={size} tile={label} pipeline3_gpu_only_tflops={v:.4} \
                         persistent_gpu_only_tflops=n/a"
                    ),
                    Err(e) => {
                        println!(
                            "size={size} tile={label}: non-persistent measurement failed ({e})"
                        )
                    }
                }
            }
            return;
        }
    };

    // 解決済み grid 構成（`--blocks-per-sm auto` の実測値・128×64 が
    // 「smem 制約で 2 block/SM」と主張するモジュールコメントの実測確認・
    // 反証に使う。§3.2(e) 判定基準の分母。イシュー #1347）。
    let num_sms = persistent_func.num_sms();
    let blocks_per_sm = persistent_func.blocks_per_sm();
    println!(
        "tile={label} num_sms={num_sms} blocks_per_sm={blocks_per_sm} \
         grid_capacity={}",
        num_sms.saturating_mul(blocks_per_sm)
    );

    // イシュー #1358: `--streamk on` かつ 64×64 タイルの場合のみ Stream-K
    // 版ハンドルを追加コンパイルする（128×64 版は実装対象外。実装計画
    // §2「対象外」）。既定 `off` では本節に到達せず既存出力・挙動は不変。
    let mut streamk_func: Option<StreamKTiledPipelineFunction> = None;
    if args.streamk && tile == TileSelect::Bm64Bn64 {
        match CudaGemm::compile_tiled_pipeline_streamk_variant(
            device,
            args.stages,
            args.blocks_per_sm,
        ) {
            Ok(f) => streamk_func = Some(f),
            Err(e) => {
                println!(
                    "tile={label} streamk tiled pipeline (stages={}, blocks_per_sm={:?}) \
                     compilation failed ({e}); streamk column will be skipped for this tile.",
                    args.stages, args.blocks_per_sm
                );
            }
        }
    }

    for size in &args.sizes {
        let config = MeasurementConfig::default();
        let non_persistent = measure_pipeline_gpu_only(gemm, &non_persistent_func, *size, &config);
        let persistent = measure_persistent_gpu_only(gemm, &mut persistent_func, *size, &config);

        let fmt = |v: &Result<f64, CudaError>| match v {
            Ok(x) => format!("{x:.4}"),
            Err(e) => {
                println!("size={size} tile={label}: measurement failed ({e})");
                "n/a".to_string()
            }
        };
        let ratio = match (&non_persistent, &persistent) {
            (Ok(np), Ok(p)) if *np != 0.0 => format!("{:.4}", p / np),
            _ => "n/a".to_string(),
        };

        println!(
            "size={size} tile={label} pipeline3_gpu_only_tflops={} \
             persistent_gpu_only_tflops={} persistent_over_pipeline3={}",
            fmt(&non_persistent),
            fmt(&persistent),
            ratio,
        );

        // イシュー #1358: Stream-K 列（既存 3 列とは別行。既存出力の
        // パース互換性を壊さないため追加行にする）。
        if let Some(func) = streamk_func.as_mut() {
            let streamk_result = measure_streamk_gpu_only(gemm, func, *size, &config);
            let (streamk_str, plan_str) = match &streamk_result {
                Ok((v, plan)) => (
                    format!("{v:.4}"),
                    format!(
                        "remainder_tiles={} q={} sk_units={} max_contributors={} \
                         grid_blocks={} active={}",
                        plan.remainder_tiles,
                        plan.q,
                        plan.sk_units,
                        plan.max_contributors,
                        plan.grid_blocks,
                        plan.is_active(),
                    ),
                ),
                Err(e) => {
                    println!("size={size} tile={label}: streamk measurement failed ({e})");
                    ("n/a".to_string(), "n/a".to_string())
                }
            };
            let streamk_ratio = match (&non_persistent, &streamk_result) {
                (Ok(np), Ok((v, _))) if *np != 0.0 => format!("{:.4}", v / np),
                _ => "n/a".to_string(),
            };
            println!(
                "size={size} tile={label} streamk_gpu_only_tflops={streamk_str} \
                 streamk_over_pipeline3={streamk_ratio} streamk_plan=[{plan_str}]"
            );
        } else if args.streamk && tile == TileSelect::Bm64Bn64 {
            println!(
                "size={size} tile={label} streamk_gpu_only_tflops=n/a \
                 streamk_over_pipeline3=n/a streamk_plan=[n/a]"
            );
        } else if args.streamk {
            println!(
                "size={size} tile={label} streamk_gpu_only_tflops=n/a \
                 (streamk not implemented for this tile)"
            );
        }
    }
}

fn main() {
    let args = parse_args();

    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_persistent_bench: CUDA driver unavailable \
                 ({detail}); skipping."
            );
            return;
        }
        Err(other) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_persistent_bench: CudaDevice::new failed \
                 ({other}); skipping."
            );
            return;
        }
    };

    let gemm = match CudaGemm::new(&device) {
        Ok(g) => g,
        Err(e) => {
            println!(
                "backend-cuda gemm_tiled_pipeline_persistent_bench: CudaGemm::new failed ({e}); \
                 nothing to measure."
            );
            return;
        }
    };

    for tile in &args.tiles {
        run_tile(&gemm, &device, &args, *tile);
    }
}
