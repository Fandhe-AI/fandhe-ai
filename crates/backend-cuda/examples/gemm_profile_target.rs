//! M=N=K=4096 での CUDA GEMM データ再利用崩壊を `nsight-compute`（ncu）で定量診断する
//! プロファイル対象バイナリ（#486）。
//!
//! `docs/perf/cuda-floor-remeasurement.md` では、f32 最良経路（WMMA(TF32) opt）は 2048→4096 で
//! 約 29%、f16 の `mma.sync` 経路も約 4.8% 低下する。この主因（L2 ミス／SMEM バンクコンフリクト／
//! occupancy／命令発行）を ncu で特定するため、単一経路・単一形状をカーネル起動のみ計測する
//! 最小構成とし、カーネル本体（`kernels_wmma_opt.rs`／`kernels_mma.rs`）は変更しない。
//!
//! `examples/` に置く理由は `cuda_floor_bench.rs` と同じ（CI ではビルド検証だけ。`ci.md`）。ncu は
//! プロセス単位でカーネル起動をプロファイルするため、`bench_harness::run`（20 回以上を強制する
//! TASK-8.1 プロトコル）ではなく、`--warmup`／`--iters` で起動回数を制御できる素朴な手動ループを
//! 使う。TFLOPS 出力は ncu 実測値との突合用の参考値。`diagnostics`（内部カーネルのタイル定数を
//! 返す診断専用関数群）は `internal-diagnostics` feature（既定 off）でのみコンパイルされるため、
//! `Cargo.toml` の `[[example]] required-features` で要求する。
//!
//! ## 実行手順
//!
//! ```sh
//! cargo build -p fandhe-ai-backend-cuda --example gemm_profile_target --release \
//!     --features internal-diagnostics
//! ncu --launch-skip <warmup 起動数> --launch-count <iters> \
//!     --metrics <確定メトリクス名, カンマ区切り> \
//!     ./target/release/examples/gemm_profile_target \
//!     --path wmma_tf32 --size 4096
//! ```
//!
//! `--launch-skip` には `<warmup 起動数>` をそのまま指定する（`+ 1` の調整は不要）。
//! `alloc_output_*` が呼ぶ cudarc の `alloc_zeros` は `cuMemsetD*Async` 系で `cuLaunchKernel` を
//! 経由せず、ncu の「カーネル起動」の通し番号に含まれない。ただしカウント仕様は cudarc バージョン・
//! compute capability に依存しうるため、実機の ncu 出力で対象カーネル名と採取回数の一致を事前確認する
//! （`docs/perf/cuda-gemm-bottleneck-diagnosis.md` §3.3.1）。実行時に出力される
//! `ncu --launch-skip <値>` をそのまま使う。
//!
//! - `--path`（`wmma_tf32`｜`mma_f16`｜`tiled_f32`｜`tiled_f32_swizzle`。必須）・
//!   `--size`（`1024`｜`2048`｜`4096`。必須）は固定 allowlist との完全一致のみ受理する
//!   （`.claude/rules/security.md` A03）。`--iters`（既定 5）・`--warmup`（既定 2）は正の整数のみ。
//! - `--b-pad <N>`（`--path wmma_tf32` 限定・任意）は、本番経路の代わりに static 共有メモリ変種
//!   `diagnostics::render_wmma_tf32_staged`（`b_pad: N`）でコンパイル・起動する。本番カーネルと
//!   同一の occupancy のため、`b_pad` の差分だけを ncu で切り分けられる（動的共有メモリ変種は
//!   occupancy が交絡する）。SMEM バンクコンフリクト対策候補
//!   （`docs/perf/cuda-gemm-wmma-tf32-staged-bank-conflict.md` §3）の実測用。
//! - 静的共有メモリ予算（48KiB）超過、`validate_wmma_tf32_staged_padding` の制約
//!   （4 要素倍数・タイル幅以上・余剰 32 要素以下）違反、`--path mma_f16` との併用は、いずれも
//!   fail-closed で非 0 終了する。予算を超える `b_pad` は
//!   `gemm_wmma_tf32_staged_stages_bench.rs` 側で測る（dyn 変種へ静かにフォールバックしない）。
//!
//! `CudaDevice::new`／`CudaGemm::new`／`CudaMmaGemm::new` の失敗と選択カーネル不在
//! （`wmma_tf32` は `--b-pad` 未指定時の `wmma_tf32_staged_available() == false`、`mma_f16` は
//! mma.sync f16 カーネル不在）は、理由を表示して `std::process::exit(1)` する（`panic!` は使わない。
//! §3.3 の採取ループが `set -o pipefail` で非 0 終了を検知する fail-closed 契約）。CUDA 非搭載環境
//! として意図的にスキップしたいときだけ `--allow-missing-driver` で、`CudaError::DriverUnavailable`
//! に限り終了コード 0 でスキップする（`Args::allow_missing_driver` 参照）。

use std::time::Instant;

use bench_harness::rng::Xorshift64Star;
use cudarc::driver::sys::CUdevice_attribute;
use fandhe_ai_backend_cuda::{CudaDevice, CudaError, CudaGemm, CudaMmaGemm, diagnostics};
use half::f16;

/// 決定的シード（`cuda_floor_bench.rs`・`gemm_mma_bench.rs` と同一値。
/// 過去実測・他バックエンドベンチと同じ入力分布に揃える）。
const SEED: u64 = 0xC0FFEE;

/// `Path::WmmaTf32`／`Path::MmaF16` の各分岐が warmup ループの直前に呼ぶ
/// `gemm.alloc_output_f32`／`alloc_output_f16`（`gemm.rs`／`gemm_wmma.rs`／
/// `gemm_mma.rs`）は cudarc の `alloc_zeros` を経由するが、内部で呼ぶのは
/// `cuMemsetD*Async` 系のドライバ API（`memset_zeros`）であり、
/// `cuLaunchKernel` を経由しない別経路のため ncu の `--launch-skip` が
/// 数える「プロファイル対象カーネル起動」には含まれない。よって
/// `--launch-skip` の算出に加算は不要（値は常に 0）。定数として残すのは
/// 過去（PR #637 時点）に「memset も 1 回のカーネル起動として数える」と
/// 誤って前提し `--launch-skip` を `warmup + 1` にしていた経緯を記録し、
/// 将来同じ誤りを繰り返さないためのコメント錨点として。モジュール冒頭
/// ドキュメンテーションコメント「実行手順」・
/// `docs/perf/cuda-gemm-bottleneck-diagnosis.md` §3.3／§3.3.1 参照。
const ALLOC_ZEROS_LAUNCHES: usize = 0;

/// 対象経路（CLI `--path` の allowlist）。
///
/// `TiledF32`（イシュー #1030。#1032 のレジスタブロッキング適用後の
/// 本番既定 f32 経路そのもの・`CudaGemm::new` + `launch_tiled_f32`）は
/// swizzle 等の診断用変種を一切構築しない基準経路であり、#1030 の ncu
/// 再診断における主対象。`TiledF32Swizzle`（イシュー #1034）は同じ
/// `launch_tiled_f32` を呼ぶが、構築時にブロック実行順スウィズルを
/// 適用した診断用変種（`CudaGemm::new_with_tiled_f32_swizzle`。
/// `internal-diagnostics` feature 限定・本番未結線）を経由する点のみが
/// 異なる（対照条件）。旧版（#1030 起票時点）は base 計測経路を意図的に
/// 用意していなかった（tiled f32 base は常に利用可能なため対象外と
/// 判断していた）が、#1032 のレジスタブロッキング適用で本番既定経路
/// 自体が ncu 実測未実施のまま変化したため、#1030 で `TiledF32` を
/// 追加し base 自体を主対象に格上げする（実装計画 §2）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    WmmaTf32,
    MmaF16,
    TiledF32,
    TiledF32Swizzle,
}

impl Path {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "wmma_tf32" => Some(Self::WmmaTf32),
            "mma_f16" => Some(Self::MmaF16),
            "tiled_f32" => Some(Self::TiledF32),
            "tiled_f32_swizzle" => Some(Self::TiledF32Swizzle),
            _ => None,
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::WmmaTf32 => "wmma_tf32",
            Self::MmaF16 => "mma_f16",
            Self::TiledF32 => "tiled_f32",
            Self::TiledF32Swizzle => "tiled_f32_swizzle",
        }
    }
}

/// CLI から確定した実行設定。`--path`／`--size` は固定 allowlist との
/// 完全一致のみ受理し、シェル呼び出し・文字列展開は一切行わない
/// （`.claude/rules/security.md` A03 対応）。
struct Args {
    path: Path,
    size: u32,
    iters: usize,
    warmup: usize,
    /// `warmup + iters`（`checked_add` 済み）。`main` が未検査の再加算をせず、検証済みの値を
    /// そのまま消費するためのフィールド（`parse_args` を唯一の `Args` 構築点にする）。
    total_launches: usize,
    /// `warmup + ALLOC_ZEROS_LAUNCHES`（`checked_add` 済み。
    /// `ALLOC_ZEROS_LAUNCHES` は常に 0 のため実質 `warmup` と同値だが、
    /// `--launch-skip` 算出の唯一の構築点を `parse_args` に保つ意図で
    /// フィールドとして残す）。`--launch-skip` 値の算出に使う（同上）。
    launch_skip: usize,
    /// `--b-pad` 指定値（イシュー #743。`--path wmma_tf32` 限定）。`None`
    /// （既定）は本番経路（`gemm.launch_wmma_tf32`）を、`Some(v)` は
    /// `WmmaTf32StagedKernelConfig { b_pad: v, .. }` の **static** 共有
    /// メモリ変種（本番と同一レイアウト・同一 occupancy）を起動する
    /// （モジュール冒頭ドキュメンテーションコメント参照）。
    b_pad: Option<u32>,
    /// `--group-width` 指定値（イシュー #1034。`--path tiled_f32_swizzle`
    /// 限定）。`None`（既定）は `device.multiprocessor_count()` からの
    /// 動的選択（`diagnostics::tiled_f32_swizzle_group_width`）を、
    /// `Some(v)` は明示指定の幅を `CudaGemm::new_with_tiled_f32_swizzle`
    /// へ渡す。
    group_width: Option<u32>,
    /// `CudaDevice::new` が `CudaError::DriverUnavailable`（CUDA 非搭載環境）を返した場合に
    /// 終了コード 0 でスキップすることを明示的に許可するフラグ。既定は `false`（非 0 終了）。
    /// `docs/perf/cuda-gemm-bottleneck-diagnosis.md` §3.3 の採取ループは非 0 終了で失敗を検知する
    /// fail-closed 契約のため、既定でドライバ不在を成功扱いにすると 6 条件すべてが空ログのまま
    /// 見逃される。CI はこの example をビルドするのみで実行しないため、手元検証等で意図的に
    /// スキップしたい場合だけ明示指定する。
    allow_missing_driver: bool,
}

/// `Path::parse` が受理する値の表示用一覧（`|` 区切り）。USAGE 文言と不正 `--path` 時の
/// エラーメッセージの双方がこの単一の文字列リテラルから生成され、`Path::parse` の受理値との
/// 乖離を構造的に防ぐ。`USAGE` 側は `concat!` が const 識別子を展開できないため `usage()` で
/// `format!` して埋め込む。`path_allowlist_display_matches_usage_and_parse` が両表示と
/// `Path::parse` の整合を検証する。
const PATH_ALLOWLIST_DISPLAY: &str = "wmma_tf32|mma_f16|tiled_f32|tiled_f32_swizzle";

/// USAGE 文言を組み立てる（`PATH_ALLOWLIST_DISPLAY` を唯一の入力源とする。
/// 上記コメント参照）。
fn usage() -> String {
    format!(
        "usage: gemm_profile_target --path {{{PATH_ALLOWLIST_DISPLAY}}} --size {{1024|2048|4096}} \
         [--iters N] [--warmup N] [--b-pad N (wmma_tf32 only)] \
         [--group-width N (tiled_f32_swizzle only)] [--allow-missing-driver]"
    )
}

/// `--group-width` は `CudaGemm::new_with_tiled_f32_swizzle`（イシュー
/// #1034）でのみ意味を持つ tiled f32 swizzle 固有のパラメータのため、
/// `--path tiled_f32_swizzle` 以外との併用を拒否する
/// （`validate_b_pad_requires_wmma_tf32` と同じ理由・同じ検査方式。
/// `.claude/rules/security.md` A03「外部入力の検証」）。
fn validate_group_width_requires_tiled_f32_swizzle(
    group_width: Option<u32>,
    path: Option<Path>,
) -> Result<(), String> {
    if group_width.is_some() && path != Some(Path::TiledF32Swizzle) {
        return Err("--group-width は --path tiled_f32_swizzle の場合のみ指定できる".to_string());
    }
    Ok(())
}

/// `--b-pad` は static 共有メモリ変種（`render_wmma_tf32_staged`。イシュー
/// #743）でのみ意味を持つ TF32 staged 固有のパラメータのため、
/// `--path mma_f16` との併用を拒否する（イシュー #743。`.claude/rules/
/// security.md` A03「外部入力の検証」。無視して静かに no-op にすると、
/// オペレーターが指定した候補値が計測に反映されない誤計測を fail-closed
/// に検知できない）。`parse_args` 本体は `std::env::args` を直接読むため
/// 単体テストから差し替えられない（`Path::parse` と同じ理由）が、この
/// 純粋な検査ロジックは分離することで直接テストできる。
fn validate_b_pad_requires_wmma_tf32(b_pad: Option<u32>, path: Option<Path>) -> Result<(), String> {
    if b_pad.is_some() && path != Some(Path::WmmaTf32) {
        return Err("--b-pad は --path wmma_tf32 の場合のみ指定できる".to_string());
    }
    Ok(())
}

/// `std::env::args` のみで CLI 引数をパースする（依存追加なし。実装計画
/// §3 Step 1「CLI 引数を `std::env::args` のみでパースする」）。
/// allowlist 完全一致以外・数値パース失敗・想定外形状はいずれも `Err` で
/// 拒否し、呼び出し側（`main`）が usage を表示して非 0 終了する
/// （fail-closed。`.claude/rules/security.md` A03）。
fn parse_args() -> Result<Args, String> {
    let mut path: Option<Path> = None;
    let mut size: Option<u32> = None;
    let mut iters: usize = 5;
    let mut warmup: usize = 2;
    let mut allow_missing_driver = false;
    let mut b_pad: Option<u32> = None;
    let mut group_width: Option<u32> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--path" => {
                let v = it.next().ok_or("--path には値が必要")?;
                path = Some(Path::parse(&v).ok_or_else(|| {
                    format!(
                        "--path は '{PATH_ALLOWLIST_DISPLAY}' のいずれかのみ受理する \
                         （指定値: '{v}'）"
                    )
                })?);
            }
            "--size" => {
                let v = it.next().ok_or("--size には値が必要")?;
                let parsed: u32 = v
                    .parse()
                    .map_err(|_| format!("--size は正の整数のみ受理する（指定値: '{v}'）"))?;
                if !matches!(parsed, 1024 | 2048 | 4096) {
                    return Err(format!(
                        "--size は 1024/2048/4096 のみ受理する（指定値: '{v}'）"
                    ));
                }
                size = Some(parsed);
            }
            "--iters" => {
                let v = it.next().ok_or("--iters には値が必要")?;
                iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("--iters は正の整数のみ受理する（指定値: '{v}'）"))?;
                if iters == 0 {
                    return Err("--iters は 1 以上を指定する".to_string());
                }
            }
            "--warmup" => {
                let v = it.next().ok_or("--warmup には値が必要")?;
                warmup = v.parse::<usize>().map_err(|_| {
                    format!("--warmup は 0 以上の整数のみ受理する（指定値: '{v}'）")
                })?;
            }
            "--allow-missing-driver" => {
                allow_missing_driver = true;
            }
            "--b-pad" => {
                let v = it.next().ok_or("--b-pad には値が必要")?;
                b_pad = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("--b-pad は正の整数のみ受理する（指定値: '{v}'）"))?,
                );
            }
            "--group-width" => {
                let v = it.next().ok_or("--group-width には値が必要")?;
                group_width = Some(v.parse::<u32>().map_err(|_| {
                    format!("--group-width は正の整数のみ受理する（指定値: '{v}'）")
                })?);
            }
            other => return Err(format!("未知の引数: '{other}'")),
        }
    }

    validate_b_pad_requires_wmma_tf32(b_pad, path)?;
    validate_group_width_requires_tiled_f32_swizzle(group_width, path)?;

    // `--warmup`／`--iters` の極端な入力で `args.warmup + args.iters`（total_launches）や
    // `args.warmup + ALLOC_ZEROS_LAUNCHES`（`--launch-skip` 値）の未検査加算が debug では panic、
    // release では wrap して表示・起動有無判定を不正にしうる。CLI 境界で `checked_add` により
    // オーバーフローを入力エラーとして拒否し、fail-closed に非 0 終了させる
    // （`.claude/rules/security.md` A03: 外部入力の検証）。
    let total_launches = warmup
        .checked_add(iters)
        .ok_or_else(|| "--warmup と --iters の合計が usize の範囲を超える".to_string())?;
    let launch_skip = warmup.checked_add(ALLOC_ZEROS_LAUNCHES).ok_or_else(|| {
        "--warmup が大きすぎて --launch-skip 値（+alloc_zeros memset 起動分）を算出できない"
            .to_string()
    })?;

    Ok(Args {
        path: path.ok_or("--path は必須")?,
        size: size.ok_or("--size は必須")?,
        iters,
        warmup,
        total_launches,
        launch_skip,
        b_pad,
        group_width,
        allow_missing_driver,
    })
}

fn tflops(size: u32, secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / secs / 1e12
}

/// MFA（`GEMMDescriptor.swift:255-321`）流の occupancy 判定式
/// 「actualGroups = ceil(M/タイル) × ceil(N/タイル) vs idealGroups =
/// コア数 × 係数」を CUDA 向けに読み替えた「実測 occupancy 事前計算の
/// 材料」。ncu の `sm__warps_active.avg.pct_of_peak_sustained_active`
/// 実測値との突合用に、ブロック単位のタイル分割数と SM 数から求まる
/// blocks/SM 比を起動時に print する（実装計画 §3 Step 3）。
fn print_occupancy_estimate(path: Path, size: u32, sm_count: Option<u32>) {
    // タイル定数はハードコード転記ではなく `fandhe_ai_backend_cuda::diagnostics` の診断専用の
    // 安定関数（`wmma_tf32_opt_block_tile`／`mma_f16_block_tile`。`lib.rs` 参照）経由で取得する。
    // カーネル側モジュール・生の内部定数は非公開のままにし（公開すると内部実装詳細が公開 API
    // 互換性の対象になる）、`diagnostics` が唯一の公開境界となる。出典側の値変更がコンパイル時に
    // ここへ反映され、occupancy estimate が静かに誤った参考値を出し続けない。
    let (block_m, block_n): (u32, u32) = match path {
        Path::WmmaTf32 => diagnostics::wmma_tf32_opt_block_tile(),
        Path::MmaF16 => diagnostics::mma_f16_block_tile(),
        Path::TiledF32 | Path::TiledF32Swizzle => diagnostics::tiled_f32_block_tile(),
    };
    let actual_blocks = size.div_ceil(block_m) as u64 * size.div_ceil(block_n) as u64;
    match sm_count {
        Some(sm) if sm > 0 => {
            let blocks_per_sm = actual_blocks as f64 / sm as f64;
            println!(
                "occupancy estimate: path={} size={size} block_tile={block_m}x{block_n} \
                 actual_blocks={actual_blocks} sm_count={sm} blocks_per_sm={blocks_per_sm:.3} \
                 (MFA-derived actualGroups/idealGroups 読み替え。実測値は ncu \
                 sm__warps_active.avg.pct_of_peak_sustained_active と突合する)",
                path.as_str()
            );
        }
        _ => {
            println!(
                "occupancy estimate: path={} size={size} block_tile={block_m}x{block_n} \
                 actual_blocks={actual_blocks} sm_count=n/a（デバイス属性取得失敗のため \
                 blocks_per_sm は算出できない）",
                path.as_str()
            );
        }
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n{}", usage());
            std::process::exit(1);
        }
    };

    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) if args.allow_missing_driver => {
            println!(
                "backend-cuda gemm_profile_target: CUDA driver unavailable ({detail}); \
                 skipping because --allow-missing-driver was specified."
            );
            return;
        }
        Err(CudaError::DriverUnavailable { detail }) => {
            // 既定では非 0 終了させる（fail-closed）。終了コード 0 にすると
            // `docs/perf/cuda-gemm-bottleneck-diagnosis.md` §3.3 の採取ループ（`set -o pipefail` で
            // 非 0 終了を検知する契約）がドライバ不在による未起動を見逃し、6 条件すべてがカーネル未起動・
            // 空ログのまま正常終了扱いになる。CUDA 非搭載環境で意図的にスキップしたい場合だけ
            // `--allow-missing-driver` を明示指定させる。
            eprintln!(
                "backend-cuda gemm_profile_target: CUDA driver unavailable ({detail}); \
                 aborting because the target kernel never launched. Pass \
                 --allow-missing-driver to skip intentionally in CUDA-less environments."
            );
            std::process::exit(1);
        }
        Err(other) => {
            // `DriverUnavailable`（上の分岐参照）以外の `CudaDevice::new` 失敗（ドライバ不整合・
            // コンテキスト生成失敗等）は「CUDA 実行環境自体が無い」わけではない異常系で、
            // `--allow-missing-driver` の対象外。対象カーネルは未起動のため、`CudaGemm::new` 失敗時と
            // 同じ理由（採取ループが未起動を見逃さない）で非 0 終了させる。
            eprintln!(
                "backend-cuda gemm_profile_target: CudaDevice::new failed ({other}); \
                 aborting because the target kernel never launched (this is not an \
                 environment-not-present skip)."
            );
            std::process::exit(1);
        }
    };
    println!(
        "device: name={} compute_capability={:?}",
        device.name(),
        device.compute_capability()
    );

    // SM 数（`docs/spec` A-2/#482 の実測が未完了でも、本バイナリ単独で
    // occupancy 概算材料を出せるようにする。実装計画 §3 Step 1「デバイス
    // 属性（SM あたり最大スレッド数・SMEM 容量・レジスタ数）」の SM 数部分。
    // 取得失敗時は `None` にフォールバックし occupancy 出力は n/a とする
    // （panic させない。`device.rs::compute_units` と同じ fail-soft 方針）。
    let sm_count = device
        .context()
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .ok()
        .and_then(|v| u32::try_from(v).ok());
    print_occupancy_estimate(args.path, args.size, sm_count);

    println!(
        "path={} size={} warmup={} iters={}",
        args.path.as_str(),
        args.size,
        args.warmup,
        args.iters
    );
    // `alloc_output_f32`／`alloc_output_f16`（各 `Path` 分岐で warmup
    // ループ直前に 1 回呼ばれる）の `alloc_zeros` memset は `cuLaunchKernel`
    // を経由しないため `--launch-skip` に含めない（`ALLOC_ZEROS_LAUNCHES`
    // 定義コメント参照）。手計算による転記ミスを防ぐため、実行時にそのまま
    // 使える値を出力する。
    println!(
        "ncu --launch-skip {} --launch-count {} \
         (warmup={} + alloc_zeros memset launches={})",
        args.launch_skip, args.iters, args.warmup, ALLOC_ZEROS_LAUNCHES
    );

    let mut rng = Xorshift64Star::new(SEED);
    let (m, n, k) = (args.size, args.size, args.size);
    // `args.total_launches`（`warmup + iters`）が 0 になる分岐は存在しない。`parse_args` が
    // `--iters == 0` を `Err` で拒否するため、`warmup` の値に関わらず常に 1 以上になる。この不変条件が
    // 将来の `parse_args` 変更で崩れないことを `debug_assert!` で検査する（release では除去される）。
    debug_assert!(
        args.total_launches >= 1,
        "parse_args が --iters==0 を拒否する契約が崩れている"
    );

    match args.path {
        Path::WmmaTf32 => {
            let gemm = match CudaGemm::new(&device) {
                Ok(g) => g,
                Err(e) => {
                    // `CudaDevice::new` 成功後に `CudaGemm::new` が失敗するのは NVRTC コンパイル失敗・
                    // 対象 compute capability 非対応等の異常系で、「CUDA 実行環境自体が無い」ケース
                    // （上の `CudaDevice::new` 失敗 skip）とは区別する。exit 0 にすると §3.3 の採取ループ
                    // （`docs/perf/cuda-gemm-bottleneck-diagnosis.md`。`set -o pipefail` で非 0 終了を検知する
                    // 契約）が対象カーネル未起動を見逃すため、非 0 終了させる。
                    eprintln!(
                        "backend-cuda gemm_profile_target: tiled/WMMA(TF32) kernel unavailable ({e}); \
                         aborting because the target kernel never launched (this is not an \
                         environment-adaptive skip)."
                    );
                    std::process::exit(1);
                }
            };
            // 実測時に誤ってフォールバック版（基本 WMMA(TF32)）をプロファイルしないよう、opt カーネルの
            // 可用性を明示する（`cuda_floor_bench.rs` と同じ判断）。
            //
            // `CudaGemm::launch_wmma_tf32` は opt カーネル未ロード時に基本カーネルへ自動フォールバックする
            // （`gemm.rs::launch_wmma_tf32` 参照）が、本バイナリはこの経路に依存しない。「単一経路・単一
            // 形状のみを計測する」契約上、黙ってフォールバックすると診断対象と異なるカーネルの ncu 結果を
            // 正常計測として生成してしまう。
            //
            // ここへ到達するのは、デバイスと `CudaGemm::new` が成立した上で opt カーネルの NVRTC ロード
            // だけが失敗した異常系（理由は `wmma_tf32_opt_unavailable_reason()`）で、終了コードは上の
            // `CudaDevice::new`／`CudaGemm::new` 失敗時と揃えて非 0 にする。exit 0 にすると ncu 実行
            // スクリプトが失敗を検知できず、基本カーネルの結果を opt の正常計測として記録表へ転記して
            // しまう。§3.3 の採取ループ（`docs/perf/cuda-gemm-bottleneck-diagnosis.md`）の
            // `set -o pipefail` と組み合わせて誤計測を検知させる。
            let a = rng.fill_vec((m as usize) * (k as usize));
            let b = rng.fill_vec((k as usize) * (n as usize));
            let (a_dev, b_dev) = gemm
                .upload_f32(&a, &b)
                .expect("wmma_tf32 upload must succeed on CUDA-equipped runner");
            // `alloc_output_f32`（`gemm.rs`）は cudarc `alloc_zeros` 経由で
            // memset を行うが、`cuLaunchKernel` を経由しない別経路の
            // ドライバ API のため ncu の起動通し番号には含まれず
            // `--launch-skip` は `args.warmup` のみでよい
            // （`ALLOC_ZEROS_LAUNCHES` 定義コメント・実行時出力・
            // モジュール冒頭「実行手順」参照）。
            let mut c_dev = gemm
                .alloc_output_f32(m, n)
                .expect("wmma_tf32 output allocation must succeed on CUDA-equipped runner");

            // `--b-pad` 未指定（既定）は本番経路（`gemm.launch_wmma_tf32`。固定 `WMMA_TF32_STAGED_B_PAD`）を
            // 計測する。指定時は `render_wmma_tf32_staged` 経由の **static** 共有メモリ変種をコンパイル・
            // 起動し、SMEM バンクコンフリクト対策候補を ncu で実測できるようにする（モジュール冒頭参照）。
            //
            // static 変種は本番と同一の `__shared__` 宣言・occupancy を持つため、`b_pad` だけを変数化して
            // 切り分けられる（動的共有メモリ変種は occupancy が交絡する）。`render_wmma_tf32_staged` は
            // `validate_wmma_tf32_staged_config` で 48KiB の静的 SMEM 予算を fail-closed 検査するため、
            // 予算を超える `b_pad` は dyn 変種へ静かにフォールバックせず、ここで非 0 終了させる
            // （予算超過の候補は `gemm_wmma_tf32_staged_stages_bench.rs`〈#742〉側の専用計測コードを使う）。
            if let Some(b_pad) = args.b_pad {
                let cfg = diagnostics::WmmaTf32StagedKernelConfig {
                    b_pad,
                    ..diagnostics::WmmaTf32StagedKernelConfig::default_tf32_staged()
                };
                let compiled = match diagnostics::render_wmma_tf32_staged(&cfg)
                    .and_then(|rendered| rendered.compile(&device))
                {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!(
                            "backend-cuda gemm_profile_target: --b-pad {b_pad} static-SMEM \
                             variant unavailable ({e}); aborting because the target kernel \
                             never launched (this is not an environment-adaptive skip). If \
                             this b_pad exceeds the 48KiB static shared memory budget, use \
                             gemm_wmma_tf32_staged_stages_bench.rs (#742) instead, which is \
                             purpose-built for the dynamic-SMEM variant."
                        );
                        std::process::exit(1);
                    }
                };
                println!(
                    "wmma_tf32 staged (static, b_pad={b_pad}) kernel: compiled (used for this \
                     run's launches; production-identical __shared__ layout/occupancy, so this \
                     result is directly comparable to a separate --b-pad-less run of this same \
                     binary)."
                );

                let stream = device.stream();
                for _ in 0..args.warmup {
                    compiled
                        .launch_tf32_staged(stream, &a_dev, &b_dev, &mut c_dev, m, n, k)
                        .expect(
                            "wmma_tf32 staged (static) warmup launch must succeed on \
                             CUDA-equipped runner",
                        );
                }
                // #1013: ウォームアップの投入分が測定区間へ漏れ込まない
                // よう、計測開始前に一度だけ完了を待つ（下記の測定ループ
                // 末尾コメント参照）。
                stream
                    .synchronize()
                    .expect("stream synchronize must succeed on CUDA-equipped runner");
                let start = Instant::now();
                for _ in 0..args.iters {
                    compiled
                        .launch_tf32_staged(stream, &a_dev, &b_dev, &mut c_dev, m, n, k)
                        .expect(
                            "wmma_tf32 staged (static) measured launch must succeed on \
                             CUDA-equipped runner",
                        );
                }
                // `launch_tf32_staged` は非同期投入のみで同期を内包しない（#1013）。明示同期なしでは
                // `start.elapsed()` が enqueue コストしか測らず、ncu 実測値との突合という目的が崩れる。
                // ループ末尾で 1 回だけ同期し、「N 回連続投入 + 1 回完了待ち」の総時間を計測する。
                stream
                    .synchronize()
                    .expect("stream synchronize must succeed on CUDA-equipped runner");
                let elapsed = start.elapsed().as_secs_f64();
                let per_iter_secs = elapsed / args.iters as f64;
                println!(
                    "wall-clock (wmma_tf32 static b_pad={b_pad}, launch-only, {} iters): \
                     total={elapsed:.6}s per_iter={per_iter_secs:.6}s tflops={:.4} \
                     (ncu 実測値との突合用の参考値。ncu 実行中は計測区間にプロファイラの \
                     オーバーヘッドが乗るため単体実行時の数値とは一致しない)",
                    args.iters,
                    tflops(args.size, per_iter_secs)
                );
            } else {
                // 実測時に誤ってフォールバック版（opt／基本 WMMA(TF32)）をプロファイルしないよう、
                // staged カーネルの可用性を明示する（`cuda_floor_bench.rs` と同じ判断）。
                //
                // `CudaGemm::launch_wmma_tf32` は staged → opt → basic の 3 段選択（`gemm.rs::launch_wmma_tf32`
                // 参照）で、staged は `wmma_tf32_staged_available() && wmma_tf32_staged_alignment_ok(n, k)`
                // のときだけ選ばれる。本バイナリの `--size` は `m == n == k` かつ 4 の倍数の allowlist なので
                // alignment 条件は常に成立し、`wmma_tf32_staged_available()` だけを fail-closed 条件にすれば
                // staged 選択を保証できる。opt だけ使える環境で `--b-pad` 未指定側が opt へ静かにフォール
                // バックすると、常に static staged 変種を使う `--b-pad` 指定側との差分を `b_pad` の効果と
                // 誤認しうる（`docs/perf/cuda-gemm-wmma-tf32-staged-bank-conflict.md` の採否基準が誤る）。
                // そのため staged 不在時は opt へフォールバックせず非 0 終了し、両側を同一の static staged
                // 実装で比較する。
                //
                // 終了コードは上の `CudaDevice::new`／`CudaGemm::new` 失敗時と揃える。ここへ到達するのは
                // デバイスと `CudaGemm::new` が成立した上で staged カーネルの NVRTC ロードだけが失敗した
                // 異常系（理由は `wmma_tf32_staged_unavailable_reason()`）で、exit 0 にすると採取スクリプトが
                // 失敗を検知できず、フォールバックカーネルの結果を staged の正常計測として記録表へ転記して
                // しまう。非 0 終了させ、§3.3 の採取ループ（`docs/perf/cuda-gemm-bottleneck-diagnosis.md`）の
                // `set -o pipefail` で検知させる。
                if gemm.wmma_tf32_staged_available() {
                    println!(
                        "wmma_tf32 staged kernel: AVAILABLE (used for this run's launches; \
                         same static __shared__ layout/occupancy as a --b-pad run of this \
                         binary)."
                    );
                } else {
                    eprintln!(
                        "backend-cuda gemm_profile_target: wmma_tf32 staged kernel unavailable \
                         ({}); aborting instead of falling back to the opt/basic (non-staged) \
                         WMMA(TF32) kernel, because ncu results for the fallback kernel would \
                         not be directly comparable to a --b-pad run (which always uses the \
                         static staged variant), and could be misattributed to b_pad's effect.",
                        gemm.wmma_tf32_staged_unavailable_reason()
                            .unwrap_or("unknown reason")
                    );
                    std::process::exit(1);
                }

                // ncu は `--launch-skip <warmup 起動数 + alloc_zeros memset
                // 起動数> --launch-count <iters>` でこのループ内のカーネル
                // 起動番号を直接指定してプロファイルする（モジュール冒頭
                // ドキュメンテーションコメント「実行手順」参照）。
                // イシュー #1013 で `launch_wmma_tf32` の契約が「呼び出し
                // ごとに内部で `stream.synchronize()` する」から「非同期
                // 投入のみ」へ変更されたため、ここでは明示的な
                // `synchronize` を挟む。`synchronize` 自体は
                // `cuLaunchKernel` を経由しないため ncu の起動通し番号
                // （`--launch-skip`/`--launch-count`）には影響しない。
                for _ in 0..args.warmup {
                    gemm.launch_wmma_tf32(&a_dev, &b_dev, &mut c_dev, m, n, k)
                        .expect("wmma_tf32 warmup launch must succeed on CUDA-equipped runner");
                }
                gemm.synchronize()
                    .expect("stream synchronize must succeed on CUDA-equipped runner");
                let start = Instant::now();
                for _ in 0..args.iters {
                    gemm.launch_wmma_tf32(&a_dev, &b_dev, &mut c_dev, m, n, k)
                        .expect("wmma_tf32 measured launch must succeed on CUDA-equipped runner");
                }
                gemm.synchronize()
                    .expect("stream synchronize must succeed on CUDA-equipped runner");
                let elapsed = start.elapsed().as_secs_f64();
                let per_iter_secs = elapsed / args.iters as f64;
                println!(
                    "wall-clock (wmma_tf32, launch-only, {} iters): total={elapsed:.6}s \
                     per_iter={per_iter_secs:.6}s tflops={:.4} (ncu 実測値との突合用の参考値。\
                     ncu 実行中は計測区間にプロファイラのオーバーヘッドが乗るため単体実行時の \
                     数値とは一致しない)",
                    args.iters,
                    tflops(args.size, per_iter_secs)
                );
            }
        }
        Path::MmaF16 => {
            let gemm = match CudaMmaGemm::new(&device) {
                Ok(g) => g,
                Err(e) => {
                    // 上の `Path::WmmaTf32` 分岐と同じ理由（`CudaDevice::new` 成立後の
                    // `CudaMmaGemm::new` 失敗は NVRTC コンパイル失敗等の異常系。fail-closed 採取ループが
                    // 検知できるよう非 0 終了させる）。
                    eprintln!(
                        "backend-cuda gemm_profile_target: mma.sync f16 kernel unavailable ({e}); \
                         aborting because the target kernel never launched (this is not an \
                         environment-adaptive skip)."
                    );
                    std::process::exit(1);
                }
            };

            let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
            let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));
            let (a_dev, b_dev) = gemm
                .upload_f16(&a, &b)
                .expect("mma_f16 upload must succeed on CUDA-equipped runner");
            // `alloc_output_f16`（`gemm_mma.rs`）も `alloc_zeros` 経由の
            // memset だが `cuLaunchKernel` を経由しないため ncu の起動
            // 通し番号に含まれない（`ALLOC_ZEROS_LAUNCHES` 定義コメント・
            // 上の `Path::WmmaTf32` 分岐と同じ理由）。
            let mut c_dev = gemm
                .alloc_output_f16(m, n)
                .expect("mma_f16 output allocation must succeed on CUDA-equipped runner");

            // #1013: `launch_f16` の非同期投入契約への変更に伴い、上の
            // `Path::WmmaTf32` 分岐と同じ理由で明示的な同期を挟む
            // （ncu の起動通し番号には影響しない）。
            for _ in 0..args.warmup {
                gemm.launch_f16(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect("mma_f16 warmup launch must succeed on CUDA-equipped runner");
            }
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let start = Instant::now();
            for _ in 0..args.iters {
                gemm.launch_f16(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect("mma_f16 measured launch must succeed on CUDA-equipped runner");
            }
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let elapsed = start.elapsed().as_secs_f64();
            let per_iter_secs = elapsed / args.iters as f64;
            println!(
                "wall-clock (mma_f16, launch-only, {} iters): total={elapsed:.6}s \
                 per_iter={per_iter_secs:.6}s tflops={:.4} (ncu 実測値との突合用の参考値。\
                 ncu 実行中は計測区間にプロファイラのオーバーヘッドが乗るため単体実行時の \
                 数値とは一致しない)",
                args.iters,
                tflops(args.size, per_iter_secs)
            );
        }
        Path::TiledF32 => {
            // イシュー #1030: 診断用変種を一切構築しない本番既定 f32 経路
            // そのもの（`CudaGemm::new` + `launch_tiled_f32`。#1032 の
            // レジスタブロッキング適用後のカーネル）。`Path::TiledF32Swizzle`
            // 分岐と対照させるための基準条件であり、group_width 等の
            // opt-in パラメータは持たない。
            let gemm = match CudaGemm::new(&device) {
                Ok(g) => g,
                Err(e) => {
                    // 上の `Path::WmmaTf32` 分岐と同じ理由（`CudaDevice::new`
                    // 成立後の `CudaGemm::new` 失敗は異常系。fail-closed
                    // 採取ループが検知できるよう非 0 終了させる）。
                    eprintln!(
                        "backend-cuda gemm_profile_target: tiled f32 (base) kernel unavailable \
                         ({e}); aborting because the target kernel never launched (this is not \
                         an environment-adaptive skip)."
                    );
                    std::process::exit(1);
                }
            };

            let a = rng.fill_vec((m as usize) * (k as usize));
            let b = rng.fill_vec((k as usize) * (n as usize));
            let (a_dev, b_dev) = gemm
                .upload_f32(&a, &b)
                .expect("tiled_f32 upload must succeed on CUDA-equipped runner");
            // `alloc_output_f32`（`gemm.rs`）は上の `Path::WmmaTf32` 分岐と
            // 同じ理由（`ALLOC_ZEROS_LAUNCHES` 定義コメント参照）で ncu の
            // 起動通し番号に含まれない。
            let mut c_dev = gemm
                .alloc_output_f32(m, n)
                .expect("tiled_f32 output allocation must succeed on CUDA-equipped runner");

            for _ in 0..args.warmup {
                gemm.launch_tiled_f32_classic(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect("tiled_f32 warmup launch must succeed on CUDA-equipped runner");
            }
            // イシュー #1137: `launch_tiled_f32`（無印）は整列形状で
            // cp.async パイプライン版へ分岐しうるため、`TiledF32`
            // プロファイル対象（classic 版のみを狙う基準経路）では
            // `launch_tiled_f32_classic`（診断専用の強制 classic 入口）を
            // 使い、ncu が実際に classic 版を計測することを保証する。
            // `launch_tiled_f32_classic` は非同期投入契約（#1013 と同型）
            // のため、上の各分岐と同じ理由で明示的な同期を挟む
            // （ncu の起動通し番号には影響しない）。
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let start = Instant::now();
            for _ in 0..args.iters {
                gemm.launch_tiled_f32_classic(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect("tiled_f32 measured launch must succeed on CUDA-equipped runner");
            }
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let elapsed = start.elapsed().as_secs_f64();
            let per_iter_secs = elapsed / args.iters as f64;
            println!(
                "wall-clock (tiled_f32, launch-only, {} iters): total={elapsed:.6}s \
                 per_iter={per_iter_secs:.6}s tflops={:.4} (ncu 実測値との突合用の参考値。\
                 ncu 実行中は計測区間にプロファイラのオーバーヘッドが乗るため単体実行時の \
                 数値とは一致しない)",
                args.iters,
                tflops(args.size, per_iter_secs)
            );
        }
        Path::TiledF32Swizzle => {
            // イシュー #1034: `--group-width` 未指定時は
            // `device.multiprocessor_count()` 実測値からの動的選択
            // （`gemm_tiled_f32_swizzle_bench.rs` と同じ既定）を使う。
            let num_sms = sm_count.unwrap_or(1).max(1);
            let group_width = args
                .group_width
                .unwrap_or_else(|| diagnostics::tiled_f32_swizzle_group_width(num_sms));
            println!("tiled_f32_swizzle group_width={group_width} (num_sms={num_sms})");

            let gemm = match CudaGemm::new_with_tiled_f32_swizzle(&device, group_width) {
                Ok(g) => g,
                Err(e) => {
                    // 上の `Path::WmmaTf32`／`Path::MmaF16` 分岐と同じ理由
                    // （`CudaDevice::new` 成立後の変種コンパイル失敗は
                    // NVRTC コンパイル失敗等の異常系。fail-closed 採取
                    // ループが検知できるよう非 0 終了させる）。
                    eprintln!(
                        "backend-cuda gemm_profile_target: tiled f32 swizzle variant \
                         unavailable (group_width={group_width}, {e}); aborting because the \
                         target kernel never launched (this is not an environment-adaptive \
                         skip)."
                    );
                    std::process::exit(1);
                }
            };

            let a = rng.fill_vec((m as usize) * (k as usize));
            let b = rng.fill_vec((k as usize) * (n as usize));
            let (a_dev, b_dev) = gemm
                .upload_f32(&a, &b)
                .expect("tiled_f32_swizzle upload must succeed on CUDA-equipped runner");
            // `alloc_output_f32`（`gemm.rs`）は上の `Path::WmmaTf32` 分岐と
            // 同じ理由（`ALLOC_ZEROS_LAUNCHES` 定義コメント参照）で ncu の
            // 起動通し番号に含まれない。
            let mut c_dev = gemm
                .alloc_output_f32(m, n)
                .expect("tiled_f32_swizzle output allocation must succeed on CUDA-equipped runner");

            for _ in 0..args.warmup {
                gemm.launch_tiled_f32(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect("tiled_f32_swizzle warmup launch must succeed on CUDA-equipped runner");
            }
            // `launch_tiled_f32` は非同期投入契約（#1013 と同型）のため、
            // 上の各分岐と同じ理由で明示的な同期を挟む
            // （ncu の起動通し番号には影響しない）。
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let start = Instant::now();
            for _ in 0..args.iters {
                gemm.launch_tiled_f32(&a_dev, &b_dev, &mut c_dev, m, n, k)
                    .expect(
                        "tiled_f32_swizzle measured launch must succeed on CUDA-equipped runner",
                    );
            }
            gemm.synchronize()
                .expect("stream synchronize must succeed on CUDA-equipped runner");
            let elapsed = start.elapsed().as_secs_f64();
            let per_iter_secs = elapsed / args.iters as f64;
            println!(
                "wall-clock (tiled_f32_swizzle, launch-only, {} iters): total={elapsed:.6}s \
                 per_iter={per_iter_secs:.6}s tflops={:.4} (ncu 実測値との突合用の参考値。\
                 ncu 実行中は計測区間にプロファイラのオーバーヘッドが乗るため単体実行時の \
                 数値とは一致しない)",
                args.iters,
                tflops(args.size, per_iter_secs)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PATH_ALLOWLIST_DISPLAY, Path, tflops, usage, validate_b_pad_requires_wmma_tf32,
        validate_group_width_requires_tiled_f32_swizzle,
    };

    // CLI 引数は固定 allowlist との完全一致のみ受理する
    // （`.claude/rules/security.md` A03「シェル呼び出しでユーザー入力を
    // 直接展開しない」・「外部入力の検証」）。`parse_args` 本体は
    // `std::env::args()` を直接読むため単体テストから差し替えられない
    // （テスト専用に `std::env::args` を注入可能にするリファクタリングは
    // 本イシューのスコープ外。カーネル側の入力検証と異なりプロファイル
    // 対象バイナリの CLI パースであるため、allowlist 判定の核心
    // ロジックである `Path::parse` を個別に直接検証する）。

    #[test]
    fn path_parse_accepts_only_allowlisted_values() {
        assert_eq!(Path::parse("wmma_tf32"), Some(Path::WmmaTf32));
        assert_eq!(Path::parse("mma_f16"), Some(Path::MmaF16));
        assert_eq!(Path::parse("tiled_f32"), Some(Path::TiledF32));
        assert_eq!(
            Path::parse("tiled_f32_swizzle"),
            Some(Path::TiledF32Swizzle)
        );
        assert_eq!(Path::parse("wmma_f16"), None);
        assert_eq!(Path::parse(""), None);
        assert_eq!(Path::parse("wmma_tf32; rm -rf /"), None);
    }

    #[test]
    fn path_as_str_round_trips_through_parse() {
        for p in [
            Path::WmmaTf32,
            Path::MmaF16,
            Path::TiledF32,
            Path::TiledF32Swizzle,
        ] {
            assert_eq!(Path::parse(p.as_str()), Some(p));
        }
    }

    // `PATH_ALLOWLIST_DISPLAY` は `usage()`（`format!` 経由）とエラーメッセージ双方の唯一の入力源だが、
    // `Path::parse` の受理値集合とは別に手書きされている。`Path` へバリアントを追加したとき片方だけ
    // 更新される回帰を検知するため、`|` 区切り各要素が `Path::parse` で受理され、`usage()` の
    // 表示文言にそのまま現れることを検証する。
    #[test]
    fn path_allowlist_display_matches_usage_and_parse() {
        let entries: Vec<&str> = PATH_ALLOWLIST_DISPLAY.split('|').collect();

        // Path::parse が受理する全バリアントと allowlist 表示が過不足なく
        // 一致することを、既知の全バリアント集合との突合で検証する
        // （`path_as_str_round_trips_through_parse` は逆方向＝各バリアント
        // が表示に現れることまでは検証しないため独立して必要）。
        let all_variants = [
            Path::WmmaTf32,
            Path::MmaF16,
            Path::TiledF32,
            Path::TiledF32Swizzle,
        ];
        assert_eq!(entries.len(), all_variants.len());
        for variant in all_variants {
            assert!(
                entries.contains(&variant.as_str()),
                "allowlist 表示 '{PATH_ALLOWLIST_DISPLAY}' に '{}' が含まれない",
                variant.as_str()
            );
        }

        // 各表示要素は Path::parse で実際に受理される（乖離があれば
        // 表示だけ存在して実際は拒否される値が生まれる）。
        for entry in &entries {
            assert!(
                Path::parse(entry).is_some(),
                "'{entry}' は表示に含まれるが Path::parse に拒否される"
            );
        }

        // usage() 文言に allowlist 表示がそのまま埋め込まれている
        // （USAGE 側だけ別リテラルへドリフトする回帰を検知する）。
        assert!(usage().contains(PATH_ALLOWLIST_DISPLAY));
    }

    #[test]
    fn tflops_matches_flop_count_definition() {
        // 2*size^3 FLOPs を secs で割って TFLOPS 換算する定義どおりの値。
        let size = 4096u32;
        let secs = 1.0;
        let expected = 2.0 * (size as f64).powi(3) / secs / 1e12;
        assert_eq!(tflops(size, secs), expected);
    }

    // イシュー #743: `--b-pad` は `--path wmma_tf32` 限定（動的 SMEM 診断
    // 変種は TF32 staged 専用のため）。

    #[test]
    fn b_pad_without_path_wmma_tf32_is_rejected() {
        assert!(validate_b_pad_requires_wmma_tf32(Some(72), None).is_err());
        assert!(validate_b_pad_requires_wmma_tf32(Some(72), Some(Path::MmaF16)).is_err());
    }

    #[test]
    fn b_pad_with_path_wmma_tf32_or_absent_is_accepted() {
        assert!(validate_b_pad_requires_wmma_tf32(Some(72), Some(Path::WmmaTf32)).is_ok());
        assert!(validate_b_pad_requires_wmma_tf32(None, Some(Path::MmaF16)).is_ok());
        assert!(validate_b_pad_requires_wmma_tf32(None, None).is_ok());
    }

    // イシュー #1034: `--group-width` は `--path tiled_f32_swizzle` 限定
    // （`validate_b_pad_requires_wmma_tf32` と同じ検査方式・同じ理由）。

    #[test]
    fn group_width_without_path_tiled_f32_swizzle_is_rejected() {
        assert!(validate_group_width_requires_tiled_f32_swizzle(Some(8), None).is_err());
        assert!(
            validate_group_width_requires_tiled_f32_swizzle(Some(8), Some(Path::WmmaTf32)).is_err()
        );
        assert!(
            validate_group_width_requires_tiled_f32_swizzle(Some(8), Some(Path::MmaF16)).is_err()
        );
    }

    #[test]
    fn group_width_with_path_tiled_f32_swizzle_or_absent_is_accepted() {
        assert!(
            validate_group_width_requires_tiled_f32_swizzle(Some(8), Some(Path::TiledF32Swizzle))
                .is_ok()
        );
        assert!(validate_group_width_requires_tiled_f32_swizzle(None, Some(Path::MmaF16)).is_ok());
        assert!(validate_group_width_requires_tiled_f32_swizzle(None, None).is_ok());
    }
}
