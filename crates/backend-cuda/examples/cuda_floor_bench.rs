//! CUDA 最適化後下限（暫定 40%）の再実測バイナリ（TASK-8.3c）。
//!
//! REQ-8 の CUDA f32/f16 最適化後下限 40% は、tensor core 実装完了後の実測で再確定する
//! 暫定値である（`docs/spec/archive/04-requirements.pre-behavior.md`・`docs/spec/05-tasks.md`
//! TASK-8.3）。
//! 本バイナリは tiled f32・WMMA(TF32) opt・WMMA f16 opt・`mma.sync` f16 を PoC-v2-3 と同一形状
//! （M=N=K=512/2048/4096）で再計測し、丸め規則（10% 以上は 5% 刻み・10% 未満は 1% 刻みの切り下げ・条件付き追加ステップなし。
//! [`bench_harness::rounding::floor_lower_bound`]）を適用した候補下限値を出力する。
//! 下限の最終確定は人間の判断で、出力は `docs/perf/cuda-floor-remeasurement.md` のテンプレへ
//! 転記して #158（TASK-8.3d）に引き継ぐ。判定対象は演算律速域の 2048・4096 で、512 と 1024 は
//! 参考値（候補下限の算出に使わない）。`examples/` に置くのは、CI でベンチを実行せずビルド検証
//! だけを走らせ、self-hosted runner を占有しないため（`ci.md`）。
//!
//! ## 実行手順
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example cuda_floor_bench --release
//! ```
//!
//! CUDA・NVRTC 非搭載や cc 非対応の環境では、初期化に失敗した経路をスキップして理由を表示する。
//!
//! ## PyTorch 参照値の再計測
//!
//! REQ-8 の同一ハードウェア比較のため、`gemm_bench_torch_cuda.py`
//! （`docs/spec/03-poc/poc-v2-3-cuda-gemm/code/pytorch/`）を本バイナリと同一実機で実行し、
//! 環境変数で注入できる。
//!
//! - `CUDA_FLOOR_BENCH_PYTORCH_F32_{512,1024,2048,4096}` / `_F16_{...}`: 再計測した TFLOPS 値
//!   （正の有限値。下記「計測境界の統一」と同じ境界で測る）。1024 は固定値が無く、注入が無い限り
//!   対 PyTorch 比は `n/a`（`pytorch_f32_fixed` 参照）。
//! - `CUDA_FLOOR_BENCH_PYTORCH_SOURCE`: 再計測値の出所を表す文字列。非空でない限り注入値は無視し、
//!   組み込み固定値へフォールバックする。
//!
//! 2048/4096 の f32・f16 それぞれで env が両サイズとも有効なときだけ、同一実機再計測を根拠とする
//! 正式な `candidate optimized floor` を出す。それ以外は GPU 名が GB10 系でも `n/a` にして参考比率
//! のみ表示する（GB10 名一致は WARNING 抑制だけに使う）。
//!
//! ## 計測境界の統一
//!
//! PyTorch 参照計測は入力を GPU 上に事前配置し、同期付きの `matmul` だけを測る。本バイナリも
//! 4 経路すべてを、H2D/D2H・バッファ確保をループ外に出した「入力事前配置＋カーネル起動＋同期のみ」
//! に揃える（`measure_*` が `upload_*`／`alloc_output_*`／`launch_*` の分割 API を使う）。
//! 境界が揃うため f16 candidate floor は `wmma_f16` と `mma_f16` の実測比較（[`best_of`]）で選ぶ。
//!
//! ## 中央値・Q1・Q3 の出力
//!
//! `bench_harness::run` の四分位値を捨てず、各経路の TFLOPS を
//! `<中央値>(q1=<Q1由来値>,q3=<Q3由来値>)` で並記する（[`TflopsSample`]）。経路選択と候補下限の
//! 算出は中央値だけを根拠とする。

//! ## `mma_tf32`（TF32 生 `mma.sync` 経路）の参考計測（#802）
//!
//! `gemm_mma_tf32.rs::CudaMmaTf32Gemm`（ディスパッチからは呼ばれない直接指定 API）を
//! [`measure_mma_tf32`] で他 4 経路と同じ launch-only 境界で計測し、`wmma_tf32` との A/B 比較用の
//! 参考列として出力する。`best_f32`（f32 候補下限）には組み込まない。組み込みは採否判断
//! （`docs/perf/cuda-gemm-mma-tf32-ab.md`）が出た後の別スコープで、実測値・A/B 判定・本番結線は
//! GB10 実機で未実施（#802）。

use bench_harness::floor_lower_bound;
use bench_harness::rng::Xorshift64Star;
use bench_harness::{Measurement, MeasurementConfig, run as bench_run};
use fandhe_ai_backend_cuda::{
    CudaDevice, CudaError, CudaGemm, CudaMmaGemm, CudaMmaTf32Gemm, CudaWmmaGemm,
};
use half::f16;

/// 決定的シード（`gemm_mma_bench.rs`・PoC-v2-3 と同一値。過去実測・他
/// バックエンドベンチと同じ入力分布に揃える）。
const SEED: u64 = 0xC0FFEE;

/// 判定対象形状（REQ-8「判定対象形状は演算律速域〈M=N=K=2048・4096〉」）。
/// 512・1024 は参考値としてのみ計測し、候補下限値の算出には使わない。
const JUDGED_SIZES: [usize; 2] = [2048, 4096];
/// 参考値のみを計測する形状。1024 は PoC-v2-3 の固定値が無い中間形状（PoC-v2-3 は
/// 512/2048/4096 のみ）で、`CUDA_FLOOR_BENCH_PYTORCH_{F32,F16}_1024` の同一実機再計測を注入した
/// ときだけ対 PyTorch 比を表示する。無ければ固定値関数が返す NaN が `is_finite()` フィルタで
/// `n/a` になる。
const REFERENCE_ONLY_SIZES: [usize; 2] = [512, 1024];

/// PoC-v2-3 実測の PyTorch CUDA 実効値（TFLOPS、5〜20 回中央値。DGX Spark GB10・
/// PyTorch 2.13.0+cu130）。`docs/spec/03-poc/poc-v2-3-cuda-gemm/README.md`「計測結果」節の
/// 2 表から転記した過去実測固定値。GPU 名一致だけでは同一実機比較を保証できないため、この
/// 固定値を根拠に正式な candidate floor は出さず、参考比率の分母としてだけ使う。
/// 1024 は PoC-v2-3 で未計測のため NaN を返し、env override（`source` 非空時）があれば
/// `pytorch_f32_ref`/`pytorch_f16_ref` がそれを優先する。無ければ `is_finite()` フィルタで
/// `n/a` になる。
fn pytorch_f32_fixed(size: usize) -> f64 {
    match size {
        512 => 7.8803,
        2048 => 17.4241,
        4096 => 17.7774,
        _ => f64::NAN,
    }
}

fn pytorch_f16_fixed(size: usize) -> f64 {
    match size {
        512 => 17.1898,
        2048 => 91.2115,
        4096 => 97.6308,
        _ => f64::NAN,
    }
}

/// 同一実機再計測値の出所文字列（`CUDA_FLOOR_BENCH_PYTORCH_SOURCE`）。
/// 非空でない限り注入値は使わない（数値だけでは根拠不足。モジュール冒頭
/// ドキュメンテーションコメント「PyTorch 参照値の再計測」参照）。
fn measured_source() -> Option<String> {
    std::env::var("CUDA_FLOOR_BENCH_PYTORCH_SOURCE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// `CUDA_FLOOR_BENCH_PYTORCH_{F32,F16}_{size}` を読み、正の有限値として
/// パースできればそれを返す。未設定なら `None`。設定されているのに
/// パース不能な場合は診断のためのフォールバックではなく警告を出す
/// （無音フォールバックはゲートが閉じた理由を追いにくい）。
fn env_override(kind: &str, size: usize) -> Option<f64> {
    let key = format!("CUDA_FLOOR_BENCH_PYTORCH_{kind}_{size}");
    match std::env::var(&key) {
        Ok(raw) => match raw.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Some(v),
            _ => {
                println!(
                    "WARNING: env var {key}='{raw}' is set but not a positive finite number; \
                     ignoring override for this size."
                );
                None
            }
        },
        Err(_) => None,
    }
}

/// PyTorch 参照値と、それが「本バイナリと同一実機で今回再計測された値」
/// かどうかのフラグを返す。`measured` が `true` のときのみ REQ-8 の
/// 同一実機比較要件を満たす（`source` が非空の場合に限り env override を
/// 採用する。`measured_source` 参照）。
fn pytorch_f32_ref(size: usize, source: &Option<String>) -> (f64, bool) {
    if source.is_some()
        && let Some(v) = env_override("F32", size)
    {
        return (v, true);
    }
    (pytorch_f32_fixed(size), false)
}

fn pytorch_f16_ref(size: usize, source: &Option<String>) -> (f64, bool) {
    if source.is_some()
        && let Some(v) = env_override("F16", size)
    {
        return (v, true);
    }
    (pytorch_f16_fixed(size), false)
}

fn tflops(size: usize, secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / secs / 1e12
}

/// 単一形状・単一経路の計測結果を TFLOPS 換算した中央値・Q1・Q3。
///
/// `bench_harness::run`（warmup 20 回・計測 20 回・中央値/Q1/Q3）が返す `Measurement` の
/// 時間ドメイン値を `tflops` で TFLOPS ドメインへ変換して保持する。Q1/Q3 を捨てると実測の
/// ばらつき・再現性を記録できないため、`main` の出力行と
/// `docs/perf/cuda-floor-remeasurement.md` への転記の両方で 3 値を保持する。
///
/// `tflops` は時間について単調減少のため、時間ドメインの Q1（速い方）は TFLOPS では中央値より
/// 大きく、Q3（遅い方）は小さくなりうる。フィールド名は変換元（`q1_secs`/`q3_secs`）に揃え、
/// 時間ドメインの由来を追えるようにする。
#[derive(Clone, Copy, Debug, PartialEq)]
struct TflopsSample {
    median: f64,
    tflops_from_q1_secs: f64,
    tflops_from_q3_secs: f64,
}

/// `bench_harness::run` が返す時間ドメインの `Measurement` を
/// `TflopsSample`（TFLOPS ドメイン）へ変換する唯一の変換経路。
/// 4 経路すべての `measure_*` 関数がこの関数を経由することで、
/// 変換ロジックの重複（コピー漏れによる変換忘れ）を防ぐ
/// （4 箇所へインライン展開すると回帰時の抜け漏れの
/// 温床になる）。
fn tflops_sample(size: usize, measurement: &Measurement) -> TflopsSample {
    TflopsSample {
        median: tflops(size, measurement.median_secs),
        tflops_from_q1_secs: tflops(size, measurement.q1_secs),
        tflops_from_q3_secs: tflops(size, measurement.q3_secs),
    }
}

/// tiled f32 経路を計測する。H2D 転送・出力バッファ確保はループ外で
/// 済ませ、`gemm.rs::CudaGemm::launch_tiled_f32`（GPU 実行 + 同期のみ）を
/// 計測対象とする（PyTorch 参照計測〈`gemm_bench_torch_cuda.py`〉と同一
/// の境界に揃える。モジュール冒頭ドキュメンテーションコメント「計測境界
/// の統一」参照）。
fn measure_tiled_f32(gemm: &CudaGemm, size: usize, config: &MeasurementConfig) -> TflopsSample {
    let mut rng = Xorshift64Star::new(SEED);
    let a = rng.fill_vec(size * size);
    let b = rng.fill_vec(size * size);
    let (m, n, k) = (size as u32, size as u32, size as u32);

    let (a_dev, b_dev) = gemm
        .upload_f32(&a, &b)
        .expect("tiled f32 upload must succeed on CUDA-equipped runner");
    let mut c_dev = gemm
        .alloc_output_f32(m, n)
        .expect("tiled f32 output allocation must succeed on CUDA-equipped runner");

    let measurement = bench_run(config, || {
        gemm.launch_tiled_f32(&a_dev, &b_dev, &mut c_dev, m, n, k)
            .expect("tiled f32 GEMM must succeed on CUDA-equipped runner");
        // イシュー #1013 で `launch_tiled_f32` は非同期投入のみに契約
        // 変更されたため、「GPU 実行 + 同期」の計測境界（本関数
        // ドキュメンテーションコメント）を維持するには明示的な
        // `synchronize` が必要（PyTorch 参照計測との境界整合）。
        gemm.synchronize()
            .expect("stream synchronize must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops_sample(size, &measurement)
}

/// f32 最良経路（WMMA(TF32) opt。opt が使えないときは `CudaGemm::run_wmma_tf32` 内部で基本版
/// WMMA(TF32) へ自動フォールバックする。`gemm.rs::run_wmma_tf32` のフォールバック方針参照）。
///
/// `CudaGemm::new` の成功は tiled/naive カーネルの準備だけを保証し、WMMA(TF32) はオプション
/// （cc<8.0 や `mma.h` 非搭載では `CudaError::WmmaUnavailable`、opt 版では形状検証・起動由来の
/// 他エラーもありうる）。エラーで panic すると動作中の tiled 計測結果まで失われるため、まず
/// 1 回 `run_wmma_tf32`（転送込みの通常経路）で probe し、エラー時は本計測せず `None` を返して
/// この経路だけ skip する（呼び出し側 `main` は `Option::and_then` で受ける）。probe の経路は
/// `launch_wmma_tf32` が同じ判定式（`wmma_tf32_opt.is_some()`）で選ぶ経路と一致する。
///
/// H2D 転送・出力バッファ確保はループ外に出し、`launch_wmma_tf32`（GPU 実行 + 同期のみ）を
/// 計測する（PyTorch 参照計測と同じ境界。モジュール冒頭「計測境界の統一」参照）。
fn measure_wmma_tf32(
    gemm: &CudaGemm,
    size: usize,
    config: &MeasurementConfig,
) -> Option<TflopsSample> {
    let mut rng = Xorshift64Star::new(SEED);
    let a = rng.fill_vec(size * size);
    let b = rng.fill_vec(size * size);
    let (m, n, k) = (size as u32, size as u32, size as u32);

    if let Err(e) = gemm.run_wmma_tf32(&a, &b, m, n, k) {
        println!("WMMA(TF32) unavailable for size={size} ({e}); wmma_tf32 skipped for this size.");
        return None;
    }

    let (a_dev, b_dev) = gemm.upload_f32(&a, &b).expect(
        "WMMA(TF32) upload must succeed on CUDA-equipped runner (availability probed above)",
    );
    let mut c_dev = gemm.alloc_output_f32(m, n).expect(
        "WMMA(TF32) output allocation must succeed on CUDA-equipped runner (availability probed above)",
    );

    let measurement = bench_run(config, || {
        gemm.launch_wmma_tf32(&a_dev, &b_dev, &mut c_dev, m, n, k)
            .expect(
                "WMMA(TF32) GEMM must succeed on CUDA-equipped runner (availability probed above)",
            );
        // #1013: 非同期投入契約への変更に伴う計測境界維持（上記と同じ理由）。
        gemm.synchronize()
            .expect("stream synchronize must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    Some(tflops_sample(size, &measurement))
}

/// H2D 転送・出力バッファ確保はループ外で済ませ、
/// `gemm_wmma.rs::CudaWmmaGemm::launch_f16`（GPU 実行 + 同期のみ）を
/// 計測対象とする（PyTorch 参照計測と同一の境界に揃える。モジュール冒頭
/// ドキュメンテーションコメント「計測境界の統一」参照）。
fn measure_wmma_f16(gemm: &CudaWmmaGemm, size: usize, config: &MeasurementConfig) -> TflopsSample {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f16> = rng.fill_vec_f16(size * size);
    let b: Vec<f16> = rng.fill_vec_f16(size * size);
    let (m, n, k) = (size as u32, size as u32, size as u32);

    let (a_dev, b_dev) = gemm
        .upload_f16(&a, &b)
        .expect("WMMA f16 upload must succeed on CUDA-equipped runner");
    let mut c_dev = gemm
        .alloc_output_f16(m, n)
        .expect("WMMA f16 output allocation must succeed on CUDA-equipped runner");

    let measurement = bench_run(config, || {
        gemm.launch_f16(&a_dev, &b_dev, &mut c_dev, m, n, k)
            .expect("WMMA f16 GEMM must succeed on CUDA-equipped runner");
        // #1013: 非同期投入契約への変更に伴う計測境界維持（上記と同じ理由）。
        gemm.synchronize()
            .expect("stream synchronize must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops_sample(size, &measurement)
}

/// H2D/D2H 転送・出力バッファ確保を計測区間の外に出し、GPU 実行（カーネル起動 + 同期）だけを
/// 計測する（`gemm_mma_bench.rs::measure_mma_f16` と同じ判断）。4 経路が同じ launch-only
/// 境界で揃うため、`mma_over_wmma_f16` 比は apples-to-apples になる
/// （モジュール冒頭「計測境界の統一」参照）。
fn measure_mma_f16(gemm: &CudaMmaGemm, size: usize, config: &MeasurementConfig) -> TflopsSample {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f16> = rng.fill_vec_f16(size * size);
    let b: Vec<f16> = rng.fill_vec_f16(size * size);

    let (a_dev, b_dev) = gemm
        .upload_f16(&a, &b)
        .expect("mma.sync f16 upload must succeed on CUDA-equipped runner");
    let mut c_dev = gemm
        .alloc_output_f16(size as u32, size as u32)
        .expect("mma.sync f16 output allocation must succeed on CUDA-equipped runner");

    let measurement = bench_run(config, || {
        gemm.launch_f16(
            &a_dev,
            &b_dev,
            &mut c_dev,
            size as u32,
            size as u32,
            size as u32,
        )
        .expect("mma.sync f16 GEMM must succeed on CUDA-equipped runner");
        // #1013: 非同期投入契約への変更に伴う計測境界維持（上記と同じ理由）。
        gemm.synchronize()
            .expect("stream synchronize must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops_sample(size, &measurement)
}

/// H2D/D2H 転送・出力バッファ確保を計測区間の外に出し、GPU 実行（カーネル起動 + 同期）だけを
/// 計測する（`measure_mma_f16` と同じ launch-only 境界。モジュール冒頭「`mma_tf32`（TF32 生
/// `mma.sync` 経路）の参考計測」参照）。
///
/// `CudaMmaTf32Gemm`（`gemm_mma_tf32.rs`）は opt/staged/basic の 3 段フォールバックを持たず、
/// `new` の成功はカーネルコンパイルだけを保証する。`launch_tf32` は形状ごとに
/// `validate_mma_tf32_alignment`（`n%4==0 && k%4==0`）・`validate_mma_tf32_grid_bounds`・
/// `validate_mma_tf32_k_bound` を追加検証する。この参考列は `best_f32` に組み込まれない付随情報で、
/// 失敗しても既存 4 経路（候補下限の根拠）の計測を失わせてはならない。そのため `measure_wmma_tf32`
/// と同じく、バッファ準備・probe の失敗は `.expect()` せず `match` で `Option` に縮退させ、
/// 呼び出し側 `main` は `and_then` で平坦化する。probe の成功は形状検証の通過だけを保証し、
/// 反復中の一時的な CUDA エラー・デバイス障害は防げない。`bench_run` のクロージャは `FnMut()`
/// （非 fallible）のため、反復中の `launch_tf32` も最初のエラーを捕捉して計測後に `None` へ縮退させる
/// （`measure_dyn_staged`／`measure_production_wmma_tf32`〈`gemm_wmma_tf32_staged_stages_bench.rs`〉
/// と同じ契約）。
fn measure_mma_tf32(
    gemm: &CudaMmaTf32Gemm,
    size: usize,
    config: &MeasurementConfig,
) -> Option<TflopsSample> {
    let mut rng = Xorshift64Star::new(SEED);
    let a = rng.fill_vec(size * size);
    let b = rng.fill_vec(size * size);
    let (m, n, k) = (size as u32, size as u32, size as u32);

    let (a_dev, b_dev) = match gemm.upload_f32(&a, &b) {
        Ok(bufs) => bufs,
        Err(e) => {
            println!(
                "mma.sync TF32 unavailable for size={size} (upload failed: {e}); mma_tf32 skipped for this size."
            );
            return None;
        }
    };
    let mut c_dev = match gemm.alloc_output_f32(m, n) {
        Ok(buf) => buf,
        Err(e) => {
            println!(
                "mma.sync TF32 unavailable for size={size} (output allocation failed: {e}); mma_tf32 skipped for this size."
            );
            return None;
        }
    };

    // probe: 1 回起動して形状固有の検証（整列・grid 上限・K 上限）を
    // 通過するか確認する。失敗時はこの経路のみ skip し、他経路の計測は
    // 継続する（本関数ドキュメンテーションコメント参照）。
    if let Err(e) = gemm.launch_tf32(&a_dev, &b_dev, &mut c_dev, m, n, k) {
        println!(
            "mma.sync TF32 unavailable for size={size} ({e}); mma_tf32 skipped for this size."
        );
        return None;
    }

    // probe の成功は形状検証を 1 回通過したことだけを保証し、ウォームアップ／反復中の一時的な
    // CUDA エラー・デバイス障害は防げない。`bench_run` のクロージャは `FnMut()`（非 fallible）で、
    // ここで `.expect()` すると後続サイズを含むベンチ全体が落ちる。`measure_dyn_staged`／
    // `measure_production_wmma_tf32`（`gemm_wmma_tf32_staged_stages_bench.rs`）と同じ契約で、
    // 最初のエラーを捕捉して計測後にこの参考経路だけ `None` へ縮退させる
    // （2 回目以降の呼び出しは無駄な起動を避けて no-op にする）。
    let mut first_err = None;
    let measurement = bench_run(config, || {
        if first_err.is_some() {
            return;
        }
        if let Err(e) = gemm.launch_tf32(&a_dev, &b_dev, &mut c_dev, m, n, k) {
            first_err = Some(e);
            return;
        }
        // #1013: 非同期投入契約への変更に伴う計測境界維持（本ファイル
        // 冒頭の「計測境界の統一」参照）。
        if let Err(e) = gemm.synchronize() {
            first_err = Some(e);
        }
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    if let Some(e) = first_err {
        println!(
            "mma.sync TF32 unavailable for size={size} (launch failed during measurement: {e}); mma_tf32 skipped for this size."
        );
        return None;
    }
    Some(tflops_sample(size, &measurement))
}

/// 2 経路の実測値のうち大きい方（実際に速い方）を選ぶ。両方存在する場合は非有限値
/// （NaN・Inf。`gemm.rs` 側の理論上ありえない返り値に対する防御）を除外して最大値を採り、
/// 片方だけ存在する場合はそちらへフォールバックする。固定優先順位は計測環境によっては遅い経路を
/// 「最良」として候補下限へ反映してしまうため使わない。
///
/// 返り値の第 2 要素はどちらが選ばれたかのラベル（ログ・
/// `docs/perf/cuda-floor-remeasurement.md` への転記時の由来表示用）。
fn best_of(
    label_a: &'static str,
    a: Option<f64>,
    label_b: &'static str,
    b: Option<f64>,
) -> Option<(f64, &'static str)> {
    let a = a.filter(|v| v.is_finite());
    let b = b.filter(|v| v.is_finite());
    match (a, b) {
        (Some(x), Some(y)) => {
            if x >= y {
                Some((x, label_a))
            } else {
                Some((y, label_b))
            }
        }
        (Some(x), None) => Some((x, label_a)),
        (None, Some(y)) => Some((y, label_b)),
        (None, None) => None,
    }
}

/// f32 最良値（tiled と WMMA(TF32) opt のうち実測 TFLOPS が大きい方）を
/// 選ぶ。`gemm_auto.rs::CudaGemmAuto` は現状 f32 を常に tiled へ
/// ディスパッチする決定表を採用しているが（TF32 経路は #62/#186 の
/// 実測・承認まで既定採用を保留）、本バイナリは REQ-8 の「最適化後下限」
/// 候補算出が目的のため、既定ディスパッチとは独立に到達可能な最良経路を
/// 実測比較で直接選ぶ。
fn best_f32(tiled: Option<f64>, wmma_tf32: Option<f64>) -> Option<(f64, &'static str)> {
    best_of("tiled", tiled, "wmma_tf32", wmma_tf32)
}

/// f16 最良値（`wmma_f16` と `mma_f16` のうち実測 TFLOPS が大きい方）を選ぶ。`best_f32` の
/// f16 側鏡写し。
///
/// 両経路とも launch-only 計測で境界が揃っているため（モジュール冒頭「計測境界の統一」参照）、
/// `best_f32` と対称に実測比較で選ぶ（固定で片方を選ぶ誤りは `best_of` 参照）。
fn f16_candidate_floor_value(wmma: Option<f64>, mma: Option<f64>) -> Option<(f64, &'static str)> {
    best_of("wmma_f16", wmma, "mma_f16", mma)
}

fn main() {
    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            println!(
                "backend-cuda cuda_floor_bench: CUDA driver unavailable ({detail}); skipping."
            );
            return;
        }
        Err(other) => {
            println!("backend-cuda cuda_floor_bench: CudaDevice::new failed ({other}); skipping.");
            return;
        }
    };

    // REQ-8 は同一ハードウェア上の同一バックエンド比較を要求する。PoC-v2-3 の PyTorch 参照値は
    // DGX Spark GB10 実測のため、実行機が GB10 系でなければ比率は参考値に留まると明示する。
    // この GPU 名一致判定は WARNING 表示の要否だけに使い、正式な candidate optimized floor の
    // 許可条件にはしない（部分一致では同一実機比較を保証できない。許可条件は
    // `measured_source` / `pytorch_f32_ref` / `pytorch_f16_ref` 参照）。
    let gpu_name = device.name().to_string();
    if !gpu_name.to_ascii_uppercase().contains("GB10") {
        println!(
            "WARNING: GPU name '{gpu_name}' does not match PoC-v2-3 measurement \
             machine (DGX Spark GB10). PyTorch reference ratios below are \
             REFERENCE VALUES ONLY, not a same-hardware comparison \
             (REQ-8 requires same-hardware comparison for floor confirmation)."
        );
    }
    println!(
        "device: name={gpu_name} compute_capability={:?}",
        device.compute_capability()
    );

    // 同一実機再計測値の出所（非空文字列）が与えられていれば、判定対象
    // サイズについて env override を候補下限算出の根拠として使いうる
    // （モジュール冒頭ドキュメンテーションコメント「PyTorch 参照値の
    // 再計測」参照）。
    let measured_source = measured_source();
    match &measured_source {
        Some(s) => println!("pytorch reference provenance: measured this run ({s})"),
        None => println!(
            "pytorch reference provenance: PoC-v2-3 fixed values (no \
             CUDA_FLOOR_BENCH_PYTORCH_SOURCE provided; same-hardware re-measurement \
             not confirmed for this run)."
        ),
    }

    let tiled_gemm = match CudaGemm::new(&device) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("tiled/WMMA(TF32) f32 kernel unavailable ({e}); f32 columns will be skipped.");
            None
        }
    };
    let wmma_gemm = match CudaWmmaGemm::new(&device) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("WMMA f16 kernel unavailable ({e}); wmma_f16 column will be skipped.");
            None
        }
    };
    let mma_gemm = match CudaMmaGemm::new(&device) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("mma.sync f16 kernel unavailable ({e}); mma_f16 column will be skipped.");
            None
        }
    };
    // TF32 生 `mma.sync`(m16n8k8) 経路（イシュー #801・#802）。本番結線
    // なしの直接指定 API のため `run_wmma_tf32` のような opt/staged/basic
    // フォールバックは持たず、`new` の成否だけが利用可否を決める
    // （`measure_mma_tf32` ドキュメンテーションコメント参照）。
    let mma_tf32_gemm = match CudaMmaTf32Gemm::new(&device) {
        Ok(g) => Some(g),
        Err(e) => {
            println!(
                "mma.sync TF32 kernel unavailable ({e}); mma_tf32 (reference-only) column will \
                 be skipped."
            );
            None
        }
    };
    // `CudaMmaGemm::new`（本バイナリが使う本番既定コンストラクタ）は L2 再利用のための
    // タイル→SM 割り当てスウィズルを結線済み（`docs/perf/cuda-gemm-swizzle-ab.md` §6.2）。
    // `swizzle_group_width()` は SM 数取得に成功すれば動的選択幅の `Some(_)` を返し、失敗・
    // 変種コンパイル失敗時は `None` に縮退する（fail-soft）。形状ごとの適用有無は
    // `swizzle_applies(m, n, k)` で確認でき、総ブロックタイル数 `>= 2048` かつ M/N の各軸のブロック数と K が
    // 実測点 M=N=K=4096 相当以上のときだけ適用される（`swizzle::should_apply_swizzle` 参照）。
    // 本バイナリは M=N=K の正方形だけを計測するため、`swizzle_applies` の `k` にも `size_u32` を渡す。
    if let Some(g) = &mma_gemm {
        // 実測値をそのまま出力する（固定文字列だと `new` の内部実装が
        // 変わった場合に出力だけは追従せず実態と乖離するおそれがあるため、
        // `swizzle_group_width()` の実測結果を明示的に埋め込む）。
        println!(
            "mma_f16 kernel: threadblock swizzle variant wired into the production \
             constructor (CudaMmaGemm::new; issue #782); size-conditional dispatch \
             applies for shapes with total block-tile count >= 2048 \
             (observed swizzle_group_width() = {:?}) \
             — see docs/perf/cuda-gemm-swizzle-ab.md §2/§6.2.",
            g.swizzle_group_width()
        );
        // 判定対象サイズ（512/1024/2048/4096）ごとの実際の適用有無も
        // 出力する（fail-soft 縮退時〈swizzle_group_width()==None〉は
        // 全サイズ base 選択となることを可観測にする）。
        for &size in JUDGED_SIZES.iter().chain(REFERENCE_ONLY_SIZES.iter()) {
            let size_u32 = size as u32;
            println!(
                "  mma_f16 swizzle_applies({size}, {size}, {size}) = {}",
                g.swizzle_applies(size_u32, size_u32, size_u32)
            );
        }
    }

    // `mma_f16` の上記ブロックと同型の起動時診断を `wmma_tf32_staged`（TF32 opt-staged 経路）にも
    // 出す。`CudaGemm::new`（`tiled_gemm` がこの経路）が
    // `wmma_tf32_staged_swizzle_group_width()`／`wmma_tf32_staged_swizzle_applies(m, n, k)` の
    // 唯一の呼び出し元になる。
    if let Some(g) = &tiled_gemm {
        println!(
            "wmma_tf32_staged kernel: threadblock swizzle variant wired into the production \
             constructor (CudaGemm::new; issue #856); size-conditional dispatch applies for \
             M=N square shapes with M=N>=4096 and K>=4096 \
             (observed wmma_tf32_staged_swizzle_group_width() = {:?}) \
             — see docs/perf/cuda-gemm-swizzle-ab.md §7.2/§7.7.6.",
            g.wmma_tf32_staged_swizzle_group_width()
        );
        for &size in JUDGED_SIZES.iter().chain(REFERENCE_ONLY_SIZES.iter()) {
            let size_u32 = size as u32;
            println!(
                "  wmma_tf32_staged swizzle_applies({size}, {size}, {size}) = {}",
                g.wmma_tf32_staged_swizzle_applies(size_u32, size_u32, size_u32)
            );
        }
    }

    // `run_wmma_tf32`/`run_f16` は opt カーネルが `new` 時点で使えないと基本版へ自動フォールバック
    // し、戻り値の成否だけでは opt の実行有無が分からない（`gemm.rs::CudaGemm::run_wmma_tf32`
    // のフォールバック方針参照）。そこで `wmma_tf32_opt_available`／`wmma_f16_opt_available` を
    // 明示的に確認し、使えない場合は候補下限が REQ-8 の最適化後下限を代表しない旨を警告する。
    // この真偽値は `*_opt_confirmed` として追跡し、`confirmed_candidate_floor` の gate に
    // `same_hardware` と同様に合成する（`docs/perf/cuda-floor-remeasurement.md`「実測バイナリ」節）。
    // f32 経路 provenance 診断: `launch_wmma_tf32` の 3 段選択（staged → opt → basic）に沿い、
    // 判定対象形状（512〜4096。すべて cp.async 整列条件 n%4==0 && k%4==0 を満たす）で wmma_tf32
    // 計測が通る経路を 1 本のメッセージに統合して出力する（staged と opt の個別報告は併記で
    // 矛盾するため）。REQ-8 CudaF32 最適化後下限 50% の根拠実測と parity ベースライン（#726）は
    // staged 経路のもので、staged 不能時の実測は経路が異なる。`f32_opt_confirmed` は 3 段選択を
    // 再現する `wmma_tf32_routed_path_available`（staged×整列 or opt）で最適化経路が選ばれる
    // ことを確認する（staged は REQ-8 の根拠経路そのもので、staged-only 環境の実測を n/a にしない）。
    let f32_opt_confirmed = match &tiled_gemm {
        Some(g) => {
            let opt_av = g.wmma_tf32_opt_available();
            match (g.wmma_tf32_staged_available(), opt_av) {
                (true, true) => println!(
                    "f32 optimized kernel: WMMA(TF32) staged AVAILABLE, opt AVAILABLE \
                     (wmma_tf32 measurements below route to the staged kernel for \
                     cp.async-aligned shapes [n%4==0 && k%4==0], which includes all judged \
                     sizes; the opt kernel is available but not used for these shapes. Same \
                     path as the REQ-8 CudaF32 optimized-floor basis and the #726 parity \
                     baseline)."
                ),
                (true, false) => println!(
                    "f32 optimized kernel: WMMA(TF32) staged AVAILABLE, opt UNAVAILABLE ({}) \
                     (wmma_tf32 measurements below route to the staged kernel for \
                     cp.async-aligned shapes, which includes all judged sizes; same path as \
                     the REQ-8 CudaF32 optimized-floor basis and the #726 parity baseline. \
                     The candidate-floor confirmation gate treats the staged path as a \
                     confirmed optimized path for the judged sizes).",
                    g.wmma_tf32_opt_unavailable_reason()
                        .unwrap_or("unknown reason")
                ),
                (false, true) => println!(
                    "NOTE: f32 WMMA(TF32) staged kernel UNAVAILABLE ({}); wmma_tf32 \
                     measurements in this run use the opt (non-staged) kernel path. The REQ-8 \
                     CudaF32 optimized-floor basis and the #726 parity baseline were measured \
                     on the staged path, so the path provenance of this run's f32 measurements \
                     differs from them.",
                    g.wmma_tf32_staged_unavailable_reason()
                        .unwrap_or("unknown reason")
                ),
                // 全段不能側: basic の可用性は `CudaGemm::new` の成功だけでは保証されない
                // （全 WMMA カーネル不能なら計測は `WmmaUnavailable` で skip される）ため、
                // basic と断定せず「basic を試行し、不能なら skip」と表現する。
                (false, false) => println!(
                    "WARNING: f32 WMMA(TF32) staged kernel UNAVAILABLE ({}), opt kernel \
                     UNAVAILABLE ({}); wmma_tf32 measurements in this run fall back to the \
                     basic (non-optimized) WMMA(TF32) kernel if available \
                     (`gemm.rs::CudaGemm::run_wmma_tf32` フォールバック方針参照; if the \
                     basic WMMA kernel is unavailable too, the wmma_tf32 measurements are \
                     skipped as WmmaUnavailable), so they do NOT represent the REQ-8 \
                     post-optimization floor. The f32 candidate floor below will be reported \
                     as n/a for this reason.",
                    g.wmma_tf32_staged_unavailable_reason()
                        .unwrap_or("unknown reason"),
                    g.wmma_tf32_opt_unavailable_reason()
                        .unwrap_or("unknown reason")
                ),
            }
            // 判定対象形状ごとに 3 段選択を再現し、staged（整列条件込み）
            // または opt の最適化経路が実際に選ばれることを確認する。
            JUDGED_SIZES
                .iter()
                .all(|&s| g.wmma_tf32_routed_path_available(s as u32, s as u32))
        }
        // tiled_gemm 自体が利用不能な場合は f32 列全体が skip されるため
        // opt 未確認として扱う（後続の f32_judged_count が 0 のまま残り、
        // `print_candidate_floor` は「n/a（判定対象サイズ欠測）」を出す）。
        None => false,
    };
    let f16_opt_confirmed = match &wmma_gemm {
        Some(g) if g.wmma_f16_opt_available() => {
            println!(
                "f16 optimized kernel: WMMA f16 opt AVAILABLE (used for wmma_f16 measurements below)."
            );
            true
        }
        Some(g) => {
            println!(
                "WARNING: f16 WMMA opt kernel UNAVAILABLE ({}); wmma_f16 measurements in this \
                 run silently fall back to the basic (non-optimized) WMMA f16 kernel \
                 (`gemm_wmma.rs::CudaWmmaGemm::run_f16` フォールバック方針参照). \
                 `mma.sync` f16 (`mma_f16`) is a separate always-optimized pipeline and is \
                 unaffected, so the f16 candidate floor may still confirm via `mma_f16` if it \
                 wins the `best_of` comparison; otherwise it will be reported as n/a.",
                g.wmma_f16_opt_unavailable_reason()
                    .unwrap_or("unknown reason")
            );
            false
        }
        None => false,
    };

    // 判定対象は本番 4 経路（tiled/wmma/mma/wmma_f16 相当）の可用性のみ。
    // mma_tf32_gemm は参考列専用（best_f32・候補下限には一切組み込まない。
    // 下記コメント参照）であり、このガードに含めると「本番経路が 1 つも
    // 使えない」状況でも mma_tf32 のみコンパイル成功した環境で計測ループへ
    // 入ってしまい、ガードの意図（本番経路の可用性で早期終了を決める）と
    // ずれる。
    if tiled_gemm.is_none() && wmma_gemm.is_none() && mma_gemm.is_none() {
        println!(
            "backend-cuda cuda_floor_bench: no kernel path available in this environment \
             (NVRTC unavailable or device unsupported); nothing to measure. \
             See docs/perf/cuda-floor-remeasurement.md."
        );
        return;
    }

    // 判定対象形状（2048/4096）の f32/f16 最良経路比率の最小値を追跡する（REQ-8「演算律速域の
    // 実測比率の最小値を採る」）。`*_same_hardware` は判定対象サイズすべてが同一実機再計測値を
    // 根拠とする場合だけ `true` を保つ（固定値が 1 つでも混じれば正式な candidate floor を出さない）。
    // `*_judged_count` は比率が `Some` だった判定対象サイズの個数で、`JUDGED_SIZES.len()` に
    // 満たない（一部欠測）場合に残りの形状だけで確定させないため、`print_candidate_floor` には
    // 全形状が揃ったときだけ「確定可能」として渡す（`same_hardware` に
    // `judged_count == JUDGED_SIZES.len()` を合成した値）。
    let mut min_f32_ratio_percent: Option<f64> = None;
    let mut min_f16_ratio_percent: Option<f64> = None;
    let mut f32_same_hardware = true;
    let mut f16_same_hardware = true;
    let mut f32_judged_count: usize = 0;
    let mut f16_judged_count: usize = 0;
    // opt カーネルが実際に使われた経路だけを候補下限の根拠として認める（`f32_opt_confirmed`／
    // `f16_opt_confirmed` は起動時に一度確認した opt カーネル可用性。`tiled`／`mma_f16` は
    // opt-vs-basic フォールバックの対象外〈常時最適化済み〉のため、選出ラベルが
    // `wmma_tf32`／`wmma_f16` のときだけゲートする）。
    let mut f32_opt_ok = true;
    let mut f16_opt_ok = true;

    for size in REFERENCE_ONLY_SIZES.into_iter().chain(JUDGED_SIZES) {
        let config = MeasurementConfig::default();

        let tiled = tiled_gemm
            .as_ref()
            .map(|g| measure_tiled_f32(g, size, &config));
        // `measure_wmma_tf32` は `CudaError::WmmaUnavailable`（cc<8.0 や `mma.h` 非搭載環境）を
        // probe した場合 `None` を返す（`and_then` でネストした `Option<Option<f64>>` を平坦化する。
        // `measure_wmma_tf32` の doc 参照）。
        let wmma_tf32 = tiled_gemm
            .as_ref()
            .and_then(|g| measure_wmma_tf32(g, size, &config));
        let wmma_f16 = wmma_gemm
            .as_ref()
            .map(|g| measure_wmma_f16(g, size, &config));
        let mma_f16 = mma_gemm.as_ref().map(|g| measure_mma_f16(g, size, &config));
        // 参考列のみ（`best_f32`／候補下限には組み込まない。モジュール冒頭「`mma_tf32`（TF32 生
        // `mma.sync` 経路）の参考計測」参照）。
        let mma_tf32 = mma_tf32_gemm
            .as_ref()
            .and_then(|g| measure_mma_tf32(g, size, &config));

        // 経路選択・候補下限の算出は中央値（`TflopsSample::median`）だけを根拠とする。Q1/Q3 は
        // 選択に使わず、出力行・ドキュメント転記用の付随情報として `fmt_sample` で別途出す。
        let f32_best = best_f32(tiled.map(|s| s.median), wmma_tf32.map(|s| s.median));
        // f16 candidate floor は `wmma_f16`・`mma_f16` の実測比較（両者とも launch-only 計測。
        // モジュール冒頭「計測境界の統一」参照）で最良経路を選ぶ（`f16_candidate_floor_value` 参照）。
        let f16_candidate =
            f16_candidate_floor_value(wmma_f16.map(|s| s.median), mma_f16.map(|s| s.median));

        let (pytorch_f32, f32_measured) = pytorch_f32_ref(size, &measured_source);
        let (pytorch_f16, f16_measured) = pytorch_f16_ref(size, &measured_source);

        // 中央値・時間ドメイン Q1/Q3 由来の TFLOPS 値を並記する
        // （`TflopsSample` ドキュメンテーションコメント参照。実測の
        // ばらつき・再現性を出力行・ドキュメント転記の両方で追跡可能に
        // する）。
        let fmt_sample = |v: Option<TflopsSample>| {
            v.map_or("n/a".to_string(), |s| {
                format!(
                    "{:.4}(q1={:.4},q3={:.4})",
                    s.median, s.tflops_from_q1_secs, s.tflops_from_q3_secs
                )
            })
        };
        let f32_ratio_percent = f32_best
            .map(|(v, _)| v / pytorch_f32 * 100.0)
            .filter(|r| r.is_finite());
        let f16_ratio_percent = f16_candidate
            .map(|(v, _)| v / pytorch_f16 * 100.0)
            .filter(|r| r.is_finite());
        let fmt_ratio = |v: Option<f64>| v.map_or("n/a".to_string(), |x| format!("{x:.2}%"));
        let fmt_path = |v: Option<(f64, &'static str)>| v.map_or("n/a", |(_, p)| p);
        // `mma_f16` は `f16_candidate` の算出（`best_of`）にも使われるため
        // （モジュール冒頭ドキュメンテーションコメント「計測境界の統一」
        // 参照）、この比は候補下限とは独立した補足情報として `wmma_f16`
        // との相対値を併記する。両経路とも launch-only 計測のため
        // apples-to-apples の比較である（中央値同士の比較。Q1/Q3 は選択・
        // 比較には使わず付随情報に留める）。
        let mma_over_wmma_f16_percent = match (mma_f16, wmma_f16) {
            (Some(m), Some(w))
                if w.median.is_finite() && w.median > 0.0 && m.median.is_finite() =>
            {
                Some(m.median / w.median * 100.0)
            }
            _ => None,
        };
        // `mma_tf32` vs `wmma_tf32`（f32 最良経路の候補。staged/opt）の A/B 比。両方とも
        // launch-only 計測のため apples-to-apples（モジュール冒頭参照）。採否判断
        // （`docs/perf/cuda-gemm-mma-tf32-ab.md` §5）は比較対象を明示的に `wmma_tf32`（staged）
        // とするため、この比は staged 経路が実際に選ばれた形状でだけ算出する。`wmma_tf32` は内部で
        // staged → opt → basic の 3 段フォールバックを持つ（`gemm.rs::run_wmma_tf32` 参照）ため、
        // staged が使えない形状の実測値を staged 扱いで比率化すると A/B 結果と誤認して本番結線の
        // 採否判断を誤らせる。`wmma_tf32_routed_path_is_staged` で staged 選択を確認できない場合は
        // `n/a` に落とし、採否判断が staged 実測に限定されることを出力からも担保する。
        let wmma_tf32_staged_routed = tiled_gemm
            .as_ref()
            .is_some_and(|g| g.wmma_tf32_routed_path_is_staged(size as u32, size as u32));
        let mma_tf32_over_wmma_tf32_percent = match (mma_tf32, wmma_tf32) {
            (Some(m), Some(w))
                if wmma_tf32_staged_routed
                    && w.median.is_finite()
                    && w.median > 0.0
                    && m.median.is_finite() =>
            {
                Some(m.median / w.median * 100.0)
            }
            _ => None,
        };

        println!(
            "size={size} tiled_f32_tflops={} wmma_tf32_tflops={} wmma_f16_tflops={} \
             mma_f16_tflops={} mma_tf32_tflops={} f32_best_path={} f16_candidate_path={} \
             f32_best_over_pytorch={} f16_candidate_over_pytorch={} (pytorch_f32={:.4} \
             pytorch_f16={:.4}, f32_ref_measured={f32_measured} f16_ref_measured={f16_measured}, \
             mma_over_wmma_f16(apples-to-apples, launch-only, median-based)={}, \
             mma_tf32_over_wmma_tf32(reference-only, not part of f32 candidate floor, \
             apples-to-apples, launch-only, median-based, n/a unless wmma_tf32 routed to the \
             staged kernel for this shape)={})",
            fmt_sample(tiled),
            fmt_sample(wmma_tf32),
            fmt_sample(wmma_f16),
            fmt_sample(mma_f16),
            fmt_sample(mma_tf32),
            fmt_path(f32_best),
            fmt_path(f16_candidate),
            fmt_ratio(f32_ratio_percent),
            fmt_ratio(f16_ratio_percent),
            pytorch_f32,
            pytorch_f16,
            fmt_ratio(mma_over_wmma_f16_percent),
            fmt_ratio(mma_tf32_over_wmma_tf32_percent),
        );

        if JUDGED_SIZES.contains(&size) {
            if let Some(r) = f32_ratio_percent {
                min_f32_ratio_percent = Some(min_f32_ratio_percent.map_or(r, |m: f64| m.min(r)));
                f32_same_hardware &= f32_measured;
                f32_judged_count += 1;
                // `wmma_tf32` が最良経路として選ばれた判定対象サイズが
                // 1 つでも opt カーネル未確認（基本版へフォールバック済み）
                // なら、その回の候補下限は REQ-8「最適化後下限」を代表
                // しないため確定させない。`tiled` が選ばれた場合は
                // opt 可用性と無関係（tiled は opt-vs-basic フォール
                // バックの対象外）なのでゲートしない。
                if matches!(f32_best, Some((_, "wmma_tf32"))) {
                    f32_opt_ok &= f32_opt_confirmed;
                }
            }
            if let Some(r) = f16_ratio_percent {
                min_f16_ratio_percent = Some(min_f16_ratio_percent.map_or(r, |m: f64| m.min(r)));
                f16_same_hardware &= f16_measured;
                f16_judged_count += 1;
                // f32 側と対称のゲート。`mma_f16`（`mma.sync` パイプライン）
                // は wmma opt フォールバックと無関係の別実装のため対象外。
                if matches!(f16_candidate, Some((_, "wmma_f16"))) {
                    f16_opt_ok &= f16_opt_confirmed;
                }
            }
        }
    }

    println!(
        "---\n\
         judged shapes (REQ-8): M=N=K in {JUDGED_SIZES:?} (sizes {REFERENCE_ONLY_SIZES:?} are \
         reference-only, excluded from candidate floor)"
    );
    print_candidate_floor(
        "f32",
        "staged (for cp.async-aligned shapes) or opt",
        min_f32_ratio_percent,
        f32_same_hardware,
        f32_judged_count,
        f32_opt_ok,
    );
    print_candidate_floor(
        "f16",
        "opt",
        min_f16_ratio_percent,
        f16_same_hardware,
        f16_judged_count,
        f16_opt_ok,
    );
    println!(
        "NOTE: candidate floor values are NOT final. Final floor confirmation is a human \
         decision (TASK-8.3 担当: 共同（計測実行は Claude Code、下限値の最終確定は人間）). \
         Transcribe this output into docs/perf/cuda-floor-remeasurement.md and hand off to #158 \
         (TASK-8.3d)."
    );
}

/// 判定対象形状（`JUDGED_SIZES`）すべての比率が揃い（`judged_count == JUDGED_SIZES.len()`）、
/// 同一実機再計測値のみを根拠とし（`same_hardware == true`）、かつ最適化経路の選択が確認済みで
/// フォールバックに依っていない（`opt_ok == true`。f32 は staged〈整列条件込み〉または opt、
/// f16 は opt）ときだけ、正式な candidate floor を確定値として返す。1 つでも欠ければ `None`
/// （`n/a` 扱い。REQ-8「2048・4096 の実測比率の最小値」契約）。`print_candidate_floor` から
/// 呼ばれ、単体でも回帰テストする。
fn confirmed_candidate_floor(
    min_ratio_percent: Option<f64>,
    same_hardware: bool,
    judged_count: usize,
    opt_ok: bool,
) -> Option<f64> {
    if same_hardware && opt_ok && judged_count == JUDGED_SIZES.len() {
        min_ratio_percent
    } else {
        None
    }
}

/// 判定対象形状の最小比率から候補下限値を出力する。`confirmed_candidate_floor` が `None` を返す
/// 場合（`same_hardware == false`・`opt_ok == false`・`judged_count` が `JUDGED_SIZES.len()`
/// 未満）は、GPU 名が GB10 系でも正式な candidate floor を出さず `n/a` とし、参考比率のみ表示する
/// （詳細はモジュール冒頭「PyTorch 参照値の再計測」参照）。
fn print_candidate_floor(
    label: &str,
    // ラベルの精度で利用しうる最適化 WMMA 経路の説明（f32 は staged/opt、f16 は opt のみ。
    // f16 に存在しない staged を共用文へ出さないための呼び出し側指定）。
    optimized_paths_desc: &str,
    min_ratio_percent: Option<f64>,
    same_hardware: bool,
    judged_count: usize,
    opt_ok: bool,
) {
    let all_judged_sizes_present = judged_count == JUDGED_SIZES.len();
    match confirmed_candidate_floor(min_ratio_percent, same_hardware, judged_count, opt_ok) {
        // `floor_lower_bound` (bench-harness, TASK-8.2b/#153) fail-closed に NaN・負値・
        // 異常大値を拒否する。`r` はここまでの `confirmed_candidate_floor` ゲート
        // （same_hardware/opt_ok/judged_count 検証済み）を通過した実測比率であり通常は
        // 有限・非負のはずだが、判定を迂回して不正値を候補下限として確定させない
        // fail-closed 契約を守るため Err も明示的に扱う（`.claude/rules/security.md` A08）。
        Some(r) => match floor_lower_bound(r) {
            Ok(floor) => println!(
                "CUDA {label} candidate optimized floor (rounding rule applied to min ratio \
                 {r:.2}%) = {floor}% (current provisional REQ-8 value: 40%)"
            ),
            Err(e) => println!(
                "CUDA {label} candidate optimized floor: n/a (rounding rejected the measured \
                 ratio {r:.2}%: {e}; treated as a fail-closed measurement anomaly rather than a \
                 candidate floor)"
            ),
        },
        // 判定対象サイズが欠測している場合は、実機フォールバック起因の
        // n/a よりも「そもそも全形状を評価し切れていない」欠陥のほうが
        // 根本的なため、`same_hardware`／`opt_ok` の真偽によらずこの分岐を
        // 優先する。
        None if !all_judged_sizes_present => println!(
            "CUDA {label} candidate optimized floor: n/a (one or more judged sizes \
             {JUDGED_SIZES:?} were missing/non-finite in this run; reference-only min ratio over \
             measured judged sizes was {}, but REQ-8 requires the minimum ratio across ALL \
             judged sizes to confirm a candidate floor)",
            min_ratio_percent.map_or("n/a".to_string(), |r| format!("{r:.2}%"))
        ),
        None if !opt_ok => println!(
            "CUDA {label} candidate optimized floor: n/a (no optimized WMMA path \
             [{optimized_paths_desc}] was available for one or more judged sizes, \
             so the measurements fall back to the basic kernel if available; reference-only \
             ratio {} does NOT represent the REQ-8 post-optimization floor. See the \
             \"f32/f16 optimized kernel\" warning above for the unavailability reason.)",
            min_ratio_percent.map_or("n/a".to_string(), |r| format!("{r:.2}%"))
        ),
        None if !same_hardware => println!(
            "CUDA {label} candidate optimized floor: n/a (same-hardware re-measured PyTorch \
             baseline not confirmed for all judged sizes; reference-only ratio {} uses \
             PoC-v2-3 fixed values, see CUDA_FLOOR_BENCH_PYTORCH_SOURCE in module doc)",
            min_ratio_percent.map_or("n/a".to_string(), |r| format!("{r:.2}%"))
        ),
        None => println!(
            "CUDA {label} candidate optimized floor: n/a (no judged-size measurement available \
             in this environment)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        JUDGED_SIZES, REFERENCE_ONLY_SIZES, best_of, confirmed_candidate_floor,
        f16_candidate_floor_value, tflops_sample,
    };
    use bench_harness::Measurement;
    use bench_harness::floor_lower_bound;

    // `REFERENCE_ONLY_SIZES`（参考計測のみで候補下限に寄与しない形状）が `JUDGED_SIZES`
    // （候補下限算出ループの `if JUDGED_SIZES.contains(&size)` ゲート対象。2048/4096）と重複
    // しないことを検査する。両定数は main() のハードコード配列走査でのみ参照され、その走査自体は
    // GPU を要して単体テストで駆動できないため、誤って 1024 を `JUDGED_SIZES` にも追加した場合は
    // この定数レベルの不変条件検査が最初に検知する。
    #[test]
    fn reference_only_sizes_are_disjoint_from_judged_sizes() {
        for size in REFERENCE_ONLY_SIZES {
            assert!(
                !JUDGED_SIZES.contains(&size),
                "REFERENCE_ONLY_SIZES と JUDGED_SIZES が重複している（size={size}）: \
                 参考計測専用の形状は候補下限算出ゲート（JUDGED_SIZES.contains）から \
                 除外され続ける必要がある"
            );
        }
    }

    // `tflops_sample`（4 経路すべての `measure_*` が経由する唯一の変換経路）が `Measurement` の
    // 時間ドメイン 3 値を漏れなく TFLOPS ドメインへ変換し、`tflops` が時間について単調減少のため
    // `q1_secs < median_secs < q3_secs` のとき TFLOPS ドメインでは大小関係が反転することを確認する
    // （`TflopsSample` の doc 参照）。
    #[test]
    fn tflops_sample_converts_all_three_quartiles_and_inverts_time_domain_ordering() {
        let measurement = Measurement {
            median_secs: 2.0,
            q1_secs: 1.0,
            q3_secs: 4.0,
            samples_secs: vec![1.0, 2.0, 4.0],
            warmup: 20,
            iters: 20,
        };
        let sample = tflops_sample(512, &measurement);
        // 時間ドメインでは q1_secs(1.0) < median_secs(2.0) < q3_secs(4.0)。
        // TFLOPS ドメインでは短い時間ほど高 TFLOPS のため大小関係が反転する。
        assert!(sample.tflops_from_q1_secs > sample.median);
        assert!(sample.median > sample.tflops_from_q3_secs);
        // 変換元 secs から独立に算出した期待値とも一致することを確認する
        // （`tflops` を経由した換算そのものが正しいことの担保）。
        let flops = 2.0 * 512.0_f64.powi(3);
        assert_eq!(sample.median, flops / measurement.median_secs / 1e12);
        assert_eq!(
            sample.tflops_from_q1_secs,
            flops / measurement.q1_secs / 1e12
        );
        assert_eq!(
            sample.tflops_from_q3_secs,
            flops / measurement.q3_secs / 1e12
        );
    }

    // `measure_wmma_f16`・`measure_mma_f16` がともに launch-only 計測のため、
    // `f16_candidate_floor_value` が `best_f32` と対称に実測比較で最良経路を選ぶことを確認する
    // （モジュール冒頭「計測境界の統一」参照）。
    #[test]
    fn f16_candidate_floor_value_picks_larger_of_wmma_and_mma() {
        assert_eq!(
            f16_candidate_floor_value(Some(20.0), Some(10.0)),
            Some((20.0, "wmma_f16"))
        );
        assert_eq!(
            f16_candidate_floor_value(Some(10.0), Some(20.0)),
            Some((20.0, "mma_f16"))
        );
    }

    #[test]
    fn f16_candidate_floor_value_falls_back_to_the_only_available_path() {
        assert_eq!(
            f16_candidate_floor_value(Some(42.0), None),
            Some((42.0, "wmma_f16"))
        );
        assert_eq!(
            f16_candidate_floor_value(None, Some(7.0)),
            Some((7.0, "mma_f16"))
        );
        assert_eq!(f16_candidate_floor_value(None, None), None);
    }

    #[test]
    fn f16_candidate_floor_value_excludes_non_finite() {
        assert_eq!(
            f16_candidate_floor_value(Some(f64::NAN), Some(10.0)),
            Some((10.0, "mma_f16"))
        );
        assert_eq!(
            f16_candidate_floor_value(Some(10.0), Some(f64::INFINITY)),
            Some((10.0, "wmma_f16"))
        );
        assert_eq!(
            f16_candidate_floor_value(Some(f64::NAN), Some(f64::INFINITY)),
            None
        );
    }

    // 判定対象形状（2048・4096）の一部が欠測（比率が非有限値等で `None`）しても、残りの形状だけで
    // 正式な candidate floor が確定しないこと（`judged_count == 1` は `None`）。
    #[test]
    fn confirmed_candidate_floor_requires_all_judged_sizes_present() {
        // 両サイズとも計測済み・同一実機根拠・opt カーネル確認済み → 確定できる。
        assert_eq!(
            confirmed_candidate_floor(Some(45.0), true, 2, true),
            Some(45.0)
        );
        // 1 サイズのみ計測（もう 1 サイズは比率が非有限値等で欠測）
        // → 確定できない（本回帰の主眼）。
        assert_eq!(confirmed_candidate_floor(Some(45.0), true, 1, true), None);
        // 同一実機根拠が確認できない → 確定できない（既存 P1 対応の維持）。
        assert_eq!(confirmed_candidate_floor(Some(45.0), false, 2, true), None);
        // どのサイズも計測できていない → 確定できない。
        assert_eq!(confirmed_candidate_floor(None, true, 2, true), None);
    }

    // 未解決スレッド「Opt kernel use not verified」の回帰確認: 選出経路が
    // opt カーネル未確認のフォールバックに依っていた場合（`opt_ok ==
    // false`）、他の条件（全判定対象サイズ計測済み・同一実機根拠）が揃って
    // いても candidate floor を確定させない。
    #[test]
    fn confirmed_candidate_floor_requires_opt_kernel_confirmed() {
        assert_eq!(confirmed_candidate_floor(Some(45.0), true, 2, false), None);
        assert_eq!(
            confirmed_candidate_floor(Some(45.0), true, 2, true),
            Some(45.0)
        );
    }

    // 固定優先順位ではなく実測 TFLOPS が大きい方を、両方向で選ぶことを確認する。
    #[test]
    fn best_of_picks_larger_value_either_direction() {
        assert_eq!(best_of("a", Some(20.0), "b", Some(10.0)), Some((20.0, "a")));
        assert_eq!(best_of("a", Some(10.0), "b", Some(20.0)), Some((20.0, "b")));
    }

    #[test]
    fn best_of_falls_back_to_the_only_available_value() {
        assert_eq!(best_of("a", Some(5.0), "b", None), Some((5.0, "a")));
        assert_eq!(best_of("a", None, "b", Some(5.0)), Some((5.0, "b")));
    }

    #[test]
    fn best_of_returns_none_when_both_absent() {
        assert_eq!(best_of("a", None, "b", None), None);
    }

    #[test]
    fn best_of_excludes_non_finite_values() {
        // `gemm.rs` 側の理論上ありえない返り値（NaN/Inf）に対する防御。
        // 非有限値は「未計測」と同様に扱い、有限な側へフォールバックする。
        assert_eq!(
            best_of("a", Some(f64::NAN), "b", Some(10.0)),
            Some((10.0, "b"))
        );
        assert_eq!(
            best_of("a", Some(10.0), "b", Some(f64::INFINITY)),
            Some((10.0, "a"))
        );
        assert_eq!(best_of("a", Some(f64::NAN), "b", Some(f64::INFINITY)), None);
    }

    // `docs/spec/archive/04-requirements.pre-behavior.md`「丸め規則の統一（旧 #4 の解消）」節の
    // 例（10.3%→10%・26.6%→25%・境界 10%→10%）との突合。丸め規則の実装は
    // #158（TASK-8.3d）で `bench_harness::rounding::floor_lower_bound` へ
    // 一本化済みだが、本ファイルからの呼び出し経路でも仕様例との突合が
    // 成立することを回帰確認する（`docs/perf/performance-floor-decision.md` §6）。
    #[test]
    fn floor_lower_bound_matches_spec_examples() {
        assert_eq!(floor_lower_bound(10.3), Ok(10));
        assert_eq!(floor_lower_bound(26.6), Ok(25));
        assert_eq!(floor_lower_bound(1.9), Ok(1));
        assert_eq!(floor_lower_bound(10.0), Ok(10));
        assert_eq!(floor_lower_bound(9.9999), Ok(9));
        assert_eq!(floor_lower_bound(5.3), Ok(5));
        assert_eq!(floor_lower_bound(23.2), Ok(20));
    }

    #[test]
    fn floor_lower_bound_is_non_decreasing_across_the_10_percent_boundary() {
        // v1 の非単調性（16.9%→15%、17.0%→10% のような逆転）が v2 で
        // 解消されていることの回帰確認（`04-requirements.md` 該当節）。
        let mut prev = 0_u32;
        let mut r = 0.0_f64;
        while r <= 50.0 {
            let floored = floor_lower_bound(r).expect("0.0〜50.0 は非負・有限なので成功するはず");
            assert!(
                floored >= prev,
                "floor_lower_bound は非減少であるべき: r={r} floored={floored} prev={prev}"
            );
            prev = floored;
            r += 0.1;
        }
    }

    #[test]
    fn floor_lower_bound_rejects_non_finite_and_negative_input() {
        // `floor_lower_bound` は旧 `floor_round`（0.0 へフォールバックする fail-open 実装）
        // と異なり fail-closed（Err）で拒否する（`rounding.rs::RoundingError` ドキュメント
        // コメント参照）。本バイナリの呼び出し側（`print_candidate_floor`）も Err を
        // 「候補下限を確定させず n/a とする」経路として明示的に扱う。
        assert!(floor_lower_bound(f64::NAN).is_err());
        assert!(floor_lower_bound(f64::INFINITY).is_err());
        assert!(floor_lower_bound(-5.0).is_err());
    }
}
