//! Metal GEMM の size=1024 以降スループット頭打ち（`docs/perf/metal-gemm-dynamic-tile.md`）を定量診断するバイナリ。
//! 結果は D-2（#533 staged 協調ロードの float4 化）・D-7（#541 occupancy 目標のタイル選択への組み込み）の優先順位確定に使う。
//! 実装変更を伴わない計測・記録のみで、算出式は [`analytics`] にローカル実装する（`tile.rs` への恒久実装は D-7 側）。
//! 手順・判定基準は `docs/perf/metal-gemm-bottleneck-diagnosis.md`。解析値は FFI に触れず非 macOS でも算出でき、
//! 壁時計計測・TFLOPS/ロード下限（`wall_ms` 以降の列）は macOS 実機限定。
//! ```sh
//! cargo run -p fandhe-ai-backend-metal --example gemm_diagnosis --release
//! ```
//! macOS では `--gpu-core-count`・`--ideal-groups-multiplier` の両方の明示指定が必須（未指定は fail-closed。
//! GPU コア数の取得 API が無く、機種識別子では構成差異〈binned 版等〉を保証できないため）。非 macOS は未指定なら M4 Max 既定で警告する:
//! ```sh
//! cargo run -p fandhe-ai-backend-metal --example gemm_diagnosis --release -- \
//!     --gpu-core-count=40 --ideal-groups-multiplier=6
//! ```
//! `--iters=<N>`（20 以上。`MeasurementConfig::new` が fail-closed で検証）は warmup・計測回数を引き上げ、
//! 1 size の区間を伸ばして ioreg サンプリング（0.5 秒間隔）の取得数を確保する。未指定は既定 20/20（opt-in）:
//! ```sh
//! cargo run -p fandhe-ai-backend-metal --example gemm_diagnosis --release -- \
//!     --gpu-core-count=40 --ideal-groups-multiplier=6 --iters=200
//! ```
//! 実測は `MetalGemm::dispatch_auto` の壁時計（`bench-harness::protocol::run`。A・B アップロード + カーネル +
//! C readback の end-to-end）。`make_pipeline_with_constants` が `pub(crate)` で GPU タイムスタンプ直採取はできず
//! 転送分離もスコープ外のため、指標は `wall_secs ≥ kernel_secs` だけで成立する下限値（`tflops_lower_bound`・
//! `logical_load_gbs_lower_bound`。[`macos_impl`] 参照）に限る。ロード律速の判定は [`analytics`] を主に用いる。

/// 実効帯域・並列度〈concurrency/saturation〉ヒューリスティック等の解析値
/// （`ideal_groups` は真の occupancy を表さない。[`DeviceProfile`] のドキュメント
/// 参照）。`objc2` 系 FFI に触れない純粋関数の
/// ため `cfg(target_os = "macos")` を付けず、Linux（本実装環境・CI）でも
/// コンパイル・実行できる（`crate::tile`・`crate::pad` と同じ設計判断）。
mod analytics {
    use fandhe_ai_backend_metal::TileConfig;

    /// GPU デバイスプロファイル（並列度〈concurrency/saturation〉飽和度ヒューリスティック
    /// `idealGroups = gpu_core_count * ideal_groups_multiplier`〈MFA の FP32 系経験式〉のパラメータ）。
    ///
    /// 限界: `idealGroups` は「コアあたり `ideal_groups_multiplier` 個の threadgroup でコアを飽和させられる」
    /// という proxy に過ぎず、レジスタ・threadgroup memory 使用量・`threads-per-threadgroup` 上限といった
    /// 真の occupancy を決める資源制約を表さない。`actual_groups`（[`SizeAnalytics::actual_groups`]）との
    /// 比較から occupancy の過不足は断定できず、一次指標として扱う
    /// （`docs/perf/metal-gemm-bottleneck-diagnosis.md` §5.1）。
    ///
    /// `MTLDevice` に GPU コア数取得 API は無いため、既定値（[`Self::M4_MAX`]）を他 Mac 実機へ無警告で
    /// 流用しないよう、`main` が macOS 実行時に `--gpu-core-count`・`--ideal-groups-multiplier` の明示指定を
    /// 必須化する（機種識別子では構成差異を保証できず自動判定しない。モジュール doc「GPU デバイスプロファイル」）。
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct DeviceProfile {
        pub gpu_core_count: u64,
        pub ideal_groups_multiplier: u64,
    }

    impl DeviceProfile {
        /// M4 Max（実機検証環境。`docs/real-hardware-verification-env.md` §1）の既定プロファイル。
        /// 出典は `docs/perf/metal-gemm-dynamic-tile.md:53` の実測記録（`sysctl -n hw.model` = `Mac16,6`・GPU コア 40）。
        /// `ideal_groups_multiplier` は `fandhe_ai_backend_metal::tile::IDEAL_GROUPS_MULTIPLIER_F32`
        /// （MFA 経験則の f32 系係数）を参照し、診断経路とライブラリ経路で係数値が食い違わないようにする（単一真実源）。
        // macOS 実行時は `resolve_device_profile`（`macos_impl`）が CLI 引数の
        // 明示指定を必須化し `M4_MAX` を既定値として使わない（fail-closed。
        // 上記ドキュメンテーションコメント参照）ため、macOS ビルドでは
        // 参照元が存在しない。唯一の参照元は非 macOS フォールバック
        // （本ファイル末尾の `#[cfg(not(target_os = "macos"))] fn main`）
        // のため、それに合わせて `cfg` を付ける。
        #[cfg(not(target_os = "macos"))]
        pub const M4_MAX: DeviceProfile = DeviceProfile {
            gpu_core_count: 40,
            ideal_groups_multiplier: fandhe_ai_backend_metal::tile::IDEAL_GROUPS_MULTIPLIER_F32
                as u64,
        };
    }

    /// `size×size×size` 正方 GEMM 1 件分の解析値
    /// （`gemm.metal` の staged 経路・`tile::select` の選択結果を前提に
    /// 算出。並列度〈concurrency/saturation〉ヒューリスティック・
    /// バリア回数・理論トラフィックはすべて `k` を
    /// パディング前の実サイズとして計算するため、8 の倍数でない `size`
    /// を渡した場合はカーネル側パディング後の実効値と厳密には一致しない
    /// 点に注意。本診断が対象とする 4 サイズ〈512/1024/2048/4096〉は
    /// すべて 8 の倍数のため実運用上の乖離はない）。
    #[derive(Debug, Clone, Copy)]
    pub struct SizeAnalytics {
        pub size: usize,
        pub tile: TileConfig,
        /// 実際に発行される threadgroup 数（`ceil(size/bm) * ceil(size/bn)`）。
        pub actual_groups: u64,
        /// MFA 経験式によるコア飽和目標 threadgroup 数。
        /// [`DeviceProfile`] のドキュメント「本ヒューリスティックの限界」
        /// 節参照 — レジスタ・threadgroup memory 等の資源制約を表さない
        /// concurrency/saturation の proxy であり、真の occupancy ではない。
        pub ideal_groups: u64,
        /// 1 threadgroup が K 方向ループで通過する `threadgroup_barrier`
        /// 回数（staged 経路: `gemm.metal:427,441` の 2 回 × K タイル数。
        /// direct 経路〈`staged=false`〉はバリアなし）。
        pub barriers_per_tg: u64,
        /// A・B タイルの device→threadgroup 共有メモリロード総量
        /// （全 threadgroup・全 K タイル合計。`TileConfig::shared_mem_bytes`
        /// を K タイル数・threadgroup 数倍したもの。threadgroup 間・K タイル
        /// 間のキャッシュ再利用は考慮しない下限値であり、実効 arithmetic
        /// intensity の下限を与える）。
        pub load_bytes_total: u64,
        /// C の書き込み総量（`size*size*4` バイト）。
        pub store_bytes_total: u64,
        /// 総浮動小数点演算数（`2*size^3`）。
        pub flops: u64,
        /// `flops / (load_bytes_total + store_bytes_total)`
        /// （FLOP/byte。ロード・演算のどちらが律速かの一次指標）。
        pub arithmetic_intensity: f64,
    }

    fn ceil_div(a: usize, b: u32) -> u64 {
        (a as u64).div_ceil(b as u64)
    }

    /// [`SizeAnalytics`] を算出する。`tile::select` を正方形状
    /// （`m=n=k=size`）で呼び出し、その選択結果に基づいて
    /// 並列度〈concurrency/saturation〉ヒューリスティック・バリア回数・
    /// 理論トラフィックを求める（真の occupancy ではない点は
    /// [`DeviceProfile`] のドキュメント参照）。
    pub fn analyze(size: usize, profile: DeviceProfile) -> SizeAnalytics {
        // `probe_gpu_core_count`（イシュー #1039 の厳密一致テーブルの機種
        // ゲート）は `cfg(target_os = "macos")` 限定。本関数は Linux（CI）
        // でも算出できる純粋関数の設計を保つため機種ゲートは常に `None`
        // （M4 Max 実測テーブル不使用）で評価する（`tile::select`
        // ドキュメンテーションコメント参照）。
        let tile = fandhe_ai_backend_metal::tile::select(size, size, size);

        let groups_m = ceil_div(size, tile.bm);
        let groups_n = ceil_div(size, tile.bn);
        let actual_groups = groups_m * groups_n;
        let ideal_groups = profile.gpu_core_count * profile.ideal_groups_multiplier;

        let k_tile_count = ceil_div(size, tile.bk);
        let barriers_per_tg = if tile.staged { 2 * k_tile_count } else { 0 };

        // `staged=false`（direct load）の場合も総ロード量自体は同一
        // （device メモリから同じ要素数を読む）と仮定し、
        // `shared_mem_bytes()` の代わりに直接算出する。
        let bytes_per_group_per_ktile =
            (tile.bm as u64 * tile.bk as u64 + tile.bk as u64 * tile.bn as u64) * 4;
        let load_bytes_total = actual_groups * k_tile_count * bytes_per_group_per_ktile;
        let store_bytes_total = (size as u64) * (size as u64) * 4;

        let flops = 2 * (size as u64).pow(3);
        let arithmetic_intensity = flops as f64 / (load_bytes_total + store_bytes_total) as f64;

        SizeAnalytics {
            size,
            tile,
            actual_groups,
            ideal_groups,
            barriers_per_tg,
            load_bytes_total,
            store_bytes_total,
            flops,
            arithmetic_intensity,
        }
    }
}

/// `--gpu-core-count=<N>` `--ideal-groups-multiplier=<M>` を解析し、明示指定された
/// [`analytics::DeviceProfile`] を返す（macOS・非 macOS 双方の `main` から呼ばれる）。既定の M4 Max
/// プロファイルを他デバイスへ無警告で流用しないための CLI 上書き経路（モジュール doc「GPU デバイスプロファイル」）。
///
/// 片方だけの指定・ゼロ値・`ideal_groups = gpu_core_count * ideal_groups_multiplier` の乗算オーバーフローは
/// `Err` で拒否する（fail-closed）。両方未指定なら `Ok(None)`（呼び出し側が既定の解決方法
/// 〈macOS: 明示指定必須・非 macOS: M4 Max 既定 + 警告〉を判断する）。
fn parse_device_profile_override() -> Result<Option<analytics::DeviceProfile>, String> {
    let mut gpu_core_count: Option<u64> = None;
    let mut ideal_groups_multiplier: Option<u64> = None;

    for arg in std::env::args().skip(1) {
        if let Some(v) = arg.strip_prefix("--gpu-core-count=") {
            gpu_core_count = Some(
                v.parse()
                    .map_err(|_| format!("--gpu-core-count の値が不正: '{v}'"))?,
            );
        } else if let Some(v) = arg.strip_prefix("--ideal-groups-multiplier=") {
            ideal_groups_multiplier = Some(
                v.parse()
                    .map_err(|_| format!("--ideal-groups-multiplier の値が不正: '{v}'"))?,
            );
        }
    }

    match (gpu_core_count, ideal_groups_multiplier) {
        (Some(gpu_core_count), Some(ideal_groups_multiplier)) => {
            if gpu_core_count == 0 || ideal_groups_multiplier == 0 {
                return Err(
                    "--gpu-core-count と --ideal-groups-multiplier はいずれも正数を \
                     指定する必要がある（ゼロは ideal_groups=0 という成立しない \
                     occupancy 基準を生むため拒否する）"
                        .to_string(),
                );
            }
            gpu_core_count
                .checked_mul(ideal_groups_multiplier)
                .ok_or_else(|| {
                    format!(
                        "--gpu-core-count={gpu_core_count} と \
                         --ideal-groups-multiplier={ideal_groups_multiplier} の積が \
                         u64 の範囲を超える（ideal_groups の算出でオーバーフローする）"
                    )
                })?;
            Ok(Some(analytics::DeviceProfile {
                gpu_core_count,
                ideal_groups_multiplier,
            }))
        }
        (None, None) => Ok(None),
        _ => Err(
            "--gpu-core-count と --ideal-groups-multiplier は両方同時に指定する必要がある \
             （片方のみの指定は不正な occupancy 判定を招くため拒否する）"
                .to_string(),
        ),
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::analytics::{self, DeviceProfile, SizeAnalytics};
    use bench_harness::rng::Xorshift64Star;
    use bench_harness::{Measurement, MeasurementConfig, run as bench_run};
    use fandhe_ai_backend_metal::{MetalContext, MetalGemm};

    /// 決定的シード（`gemm_bench.rs::SEED` と同一値。過去 PoC・既存ベンチと
    /// 同じ入力分布に揃える）。
    const SEED: u64 = 0xC0FFEE;

    /// UNIX epoch ミリ秒。`docs/perf/metal-gemm-bottleneck-diagnosis.md` §2 の GPU 使用率サンプリング
    /// ループが記録するミリ秒精度タイムスタンプと単位を揃え、別ターミナルの ioreg ログと本 example の
    /// stdout を size 別に対応付けられるようにする。
    ///
    /// 秒精度では 1 size の総実行区間が 1 秒未満になり隣接 size と同一エポック秒に丸められて ioreg との
    /// 紐付けが崩れるため、ミリ秒精度にしている。衝突の完全排除ではなく、`--iters` で区間を伸ばす運用と
    /// 組み合わせる前提（同 §2「サンプル数下限」節）。システムクロックが UNIX epoch より前を返しても
    /// panic させず `0` にフォールバックする（診断用の付随情報）。
    fn epoch_millis() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// `m×n×k` の `dispatch_auto` を計測し [`Measurement`]（中央値・Q1・Q3 秒。`bench_harness::protocol::run` の
    /// 出力）をそのまま返す（`gemm_bench.rs::measure_auto` と同型。呼び出しごとに A・B のアップロード・
    /// C の readback を含む壁時計計測）。中央値のみでなく全体を返すのは、計測手順
    /// （`docs/perf/metal-gemm-bottleneck-diagnosis.md` §1「中央値/Q1/Q3」）と出力・§4 記録表を整合させ、
    /// 分布のばらつきを記録から失わないため。
    fn wall_measurement(
        gemm: &MetalGemm,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
        config: &MeasurementConfig,
    ) -> Measurement {
        let mut rng = Xorshift64Star::new(SEED);
        let a = rng.fill_vec(m * k);
        let b = rng.fill_vec(k * n);

        bench_run(config, || {
            gemm.dispatch_auto(ctx, &a, &b, m, n, k)
                .expect("Metal GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
        })
        .expect("MeasurementConfig::default は下限（20/20）を満たすため失敗しない")
    }

    /// 実行対象デバイスの [`DeviceProfile`] を解決する。CLI 明示指定
    /// （`super::parse_device_profile_override`）を**必須**とする。
    ///
    /// `MTLDevice` に GPU コア数取得 API は無く、機種識別子（`sysctl -n hw.model`）だけでは同一機種内の
    /// 構成差異（binned 版等）まで保証できず誤った occupancy 判定を許すため、自動判定は行わず
    /// 未指定は fail-closed でエラー終了する。
    fn resolve_device_profile() -> Result<DeviceProfile, String> {
        match super::parse_device_profile_override()? {
            Some(profile) => Ok(profile),
            None => Err(
                "GPU デバイスプロファイルの自動判定は行わない（機種識別子だけでは \
                 GPU コア数の一致を保証できないため。codex-review 指摘 P1・PR #649）。\
                 `--gpu-core-count=<N> --ideal-groups-multiplier=<M>` を明示指定して \
                 再実行すること（`docs/real-hardware-verification-env.md` §1 記載の \
                 実機検証環境〈M4 Max〉であれば `--gpu-core-count=40 \
                 --ideal-groups-multiplier=6`）。"
                    .to_string(),
            ),
        }
    }

    /// `--iters=<N>` で warmup・計測回数（`MeasurementConfig::{warmup,iters}`）
    /// を両方 `N` へ引き上げる。未指定なら [`MeasurementConfig::default`]
    /// （20/20。TASK-8.1 下限）を使う。
    ///
    /// `epoch_millis` 化（本関数の docs 参照）だけでは、ioreg 側の外部
    /// サンプリング間隔（`docs/perf/metal-gemm-bottleneck-diagnosis.md` §2 =
    /// 0.5 秒間隔）そのものは変わらないため、1 size あたりの実行区間が
    /// サンプリング間隔の数倍程度なければ「その size の区間に収まる ioreg
    /// サンプル」が 0〜1 個しか得られず median/max の算出が意味を持たない
    /// （cursor[bot] 指摘 Medium・PR #649）。`--iters` は
    /// `MeasurementConfig::new` を経由し TASK-8.1 の 20 回下限を下回る指定を
    /// fail-closed で拒否する（`warmup`・`iters` は `pub` フィールドのため
    /// 構造体リテラル経由だとこの下限検証をバイパスしうる。下限検証を
    /// 迂回しない）。既定を引き上げない（4096 size は 137 GFLOP/回であり、
    /// 既定 20/20 を超えて全呼び出し側の実行時間を伸ばさないよう opt-in に
    /// 限定する）。
    fn parse_iters_override() -> Result<Option<usize>, String> {
        for arg in std::env::args().skip(1) {
            if let Some(v) = arg.strip_prefix("--iters=") {
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("--iters の値が不正: '{v}'"))?;
                return Ok(Some(n));
            }
        }
        Ok(None)
    }

    /// [`MeasurementConfig`] を解決する。`--iters` 未指定なら既定
    /// （20/20）、指定時は warmup・iters とも `N` へ引き上げる
    /// （`parse_iters_override` docs 参照。TASK-8.1 の 20 回下限は
    /// `MeasurementConfig::new` が fail-closed で検証する）。
    fn resolve_measurement_config() -> Result<MeasurementConfig, String> {
        match parse_iters_override()? {
            Some(n) => MeasurementConfig::new(n, n).map_err(|e| e.to_string()),
            None => Ok(MeasurementConfig::default()),
        }
    }

    pub fn main() {
        let profile = match resolve_device_profile() {
            Ok(profile) => profile,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };
        let config = match resolve_measurement_config() {
            Ok(config) => config,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };

        let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        for size in [512usize, 1024, 2048, 4096] {
            let a: SizeAnalytics = analytics::analyze(size, profile);

            // size 別開始マーカー（`epoch_millis`）。別ターミナルで並走させる ioreg 継続サンプリング
            // （`docs/perf/metal-gemm-bottleneck-diagnosis.md` §2。同じくミリ秒精度）と付き合わせ、size ごとの
            // 実行区間を特定できるようにする。秒精度では 1 size の区間が 1 秒未満だと隣接 size と同一秒に
            // 丸められ紐付けられないため、ミリ秒精度にしている（`epoch_millis` の doc 参照）。
            println!("size={size} phase=start epoch_ms={}", epoch_millis());

            // `measurement.{median,q1,q3}_secs` は A・B アップロード + カーネル実行 + C readback を含む
            // end-to-end 壁時計時間（モジュール doc 参照）。転送だけを差し引く手段はクレート内部アクセスを要し
            // スコープ外のため分離せず、`wall_measurement` の `Measurement` をそのまま報告する。
            // q1/q3 を破棄すると計測手順〈§1「中央値/Q1/Q3」〉と出力・§4 記録表が不整合になる。
            let measurement = wall_measurement(&gemm, &ctx, size, size, size, &config);
            let wall = measurement.median_secs;

            // `tflops_lower_bound`: 転送時間は非負（`wall` ≥ `kernel_secs`）という不等式だけから導く健全な
            // 下限値で、実際のカーネル TFLOPS はこれ以上。転送を分離しないため `_approx` ではなく
            // `_lower_bound` と明示する。中央値秒を基準にし、Q1/Q3 秒はばらつきの記録用に別途出力する。
            let tflops_lower_bound = a.flops as f64 / wall / 1e12;
            // `logical_load_gbs_lower_bound`: `load_bytes_total + store_bytes_total`（`analytics::analyze` 参照。
            // threadgroup 間・K タイル間のキャッシュ再利用を考慮しない論理ロード量）を `wall` で割った値。
            // DRAM 実効帯域ではない（キャッシュヒットで実 DRAM トラフィックはこれより少なく、`wall` が
            // `kernel_secs` 以上なので論理ロードスループットの下限でもある）。M4 Max 公称帯域 546GB/s との
            // 比較には使わない。
            let logical_load_gbs_lower_bound =
                (a.load_bytes_total + a.store_bytes_total) as f64 / wall / 1e9;

            println!(
                "size={} phase=result epoch_ms={} tile={}x{}x{}({}x{}, staged={}) \
                 actual_groups={} ideal_groups={} barriers_per_tg={} \
                 arithmetic_intensity={:.4} wall_ms={:.4} wall_q1_ms={:.4} wall_q3_ms={:.4} \
                 tflops_lower_bound={:.4} logical_load_gbs_lower_bound={:.4}",
                a.size,
                epoch_millis(),
                a.tile.bm,
                a.tile.bn,
                a.tile.bk,
                a.tile.wm,
                a.tile.wn,
                a.tile.staged,
                a.actual_groups,
                a.ideal_groups,
                a.barriers_per_tg,
                a.arithmetic_intensity,
                wall * 1e3,
                measurement.q1_secs * 1e3,
                measurement.q3_secs * 1e3,
                tflops_lower_bound,
                logical_load_gbs_lower_bound,
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn main() {
    macos_impl::main();
}

/// 非 macOS 環境向け: 解析値のみ出力する（`objc2` 系は
/// `cfg(target_os = "macos")` 限定のため実測部分はコンパイル対象外だが、
/// [`analytics`] は純粋関数のため Linux でも算出できる。Linux CI の
/// `cargo build --workspace --all-targets`／`cargo clippy --all-targets`
/// をこの example も含めて通しつつ、`docs/perf/metal-gemm-bottleneck-diagnosis.md`
/// の事前計算表を再生成する手段としても使える）。
#[cfg(not(target_os = "macos"))]
fn main() {
    // 非 macOS には実機検出手段がなく、この経路は実測（GPU 実行）を行わない解析専用パスのため、CLI 明示指定が
    // なければ M4 Max 既定プロファイルを使い stderr へ警告する（macOS 側の fail-closed 拒否と異なり、
    // 実機ではないため誤った実機診断を招くリスクがない）。
    let profile = match parse_device_profile_override() {
        Ok(Some(profile)) => profile,
        Ok(None) => {
            eprintln!(
                "--gpu-core-count/--ideal-groups-multiplier 未指定のため既定の M4 Max プロファイル \
                 (gpu_core_count=40, ideal_groups_multiplier=6) を使う。"
            );
            analytics::DeviceProfile::M4_MAX
        }
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };

    println!(
        "backend-metal gemm_diagnosis example: wall_ms/tflops_lower_bound/logical_load_gbs_lower_bound \
         measurement requires macOS (Apple Silicon). Analytical values (actual_groups/ideal_groups \
         parallelism-saturation heuristic — not true occupancy; see analytics::DeviceProfile docs — \
         barriers / arithmetic intensity) below are computed on any platform.\n"
    );
    for size in [512usize, 1024, 2048, 4096] {
        let a = analytics::analyze(size, profile);
        println!(
            "size={} tile={}x{}x{}({}x{}, staged={}) actual_groups={} ideal_groups={} \
             barriers_per_tg={} load_bytes_total={} store_bytes_total={} flops={} \
             arithmetic_intensity={:.4}",
            a.size,
            a.tile.bm,
            a.tile.bn,
            a.tile.bk,
            a.tile.wm,
            a.tile.wn,
            a.tile.staged,
            a.actual_groups,
            a.ideal_groups,
            a.barriers_per_tg,
            a.load_bytes_total,
            a.store_bytes_total,
            a.flops,
            a.arithmetic_intensity,
        );
    }
}
