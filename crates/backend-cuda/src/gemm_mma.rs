//! f16 `mma.sync`/`ldmatrix`/`cp.async` GEMM の起動 API（TASK-11.1h・#187）。
//!
//! `CudaMmaGemm` は `kernels_mma::mma_f16_source()`（`m16n8k16` mma・3 ステージ
//! `cp.async` パイプライン）をコンパイル・保持し、以降はホスト側スライスを
//! 渡すだけで GPU 実行できる境界を担う（`gemm_wmma.rs::CudaWmmaGemm` と
//! 同じ責務分割。独立ファイルに分離している）。
//!
//! ホスト側形状検証は `gemm.rs::validate_gemm_dims`（`pub(crate)`）を
//! そのまま再利用し、判定ロジックを複製しない。加えて本経路固有の
//! `cp.async` 16 バイト整列制約（[`validate_mma_alignment`]）を追加で
//! 検証する（`kernels_mma.rs` 冒頭ドキュメントコメント「整列制約」参照）。

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
// イシュー #2299: `CudaSlice` は診断専用入口（`launch_f16_c_raw`／
// `download_f16_raw`。`internal-diagnostics` feature 限定）でのみ型として
// 現れる。feature 無効時は import 自体が dead code になるため import を
// feature で個別に gate する（他の import と同じ `use` 文にまとめると
// feature 無効時に import 全体を dead code 扱いできず解消できない）。
#[cfg(feature = "internal-diagnostics")]
use cudarc::driver::CudaSlice;
use half::f16;

use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::gemm::validate_gemm_dims;
use crate::kernels_mma;
use crate::memory::GuardedSlice;
use crate::nvrtc::compile_ptx;

/// `mma.sync`/`ldmatrix`/`cp.async` 経路が要求する compute capability の
/// 下限（major）。
///
/// `cp.async`・`ldmatrix` は LDGSTS（compute capability 8.0+）を要求する
/// （`nvidia-cuda` スキル `references/advanced/features/async-copies.md`
/// 「LDGSTS (CC 8.0+)」。`kernels_mma.rs` 冒頭コメント「命令選定・sm_80+
/// ゲート」）。WMMA 経路（cc>=7.0・`gemm_wmma.rs::MIN_COMPUTE_CAPABILITY_MAJOR`）
/// より厳しい下限であり、独立した定数として保持する。
const MIN_COMPUTE_CAPABILITY_MAJOR: i32 = 8;

/// `kernels_mma::MMA_BLOCK_THREADS` に 1:1 対応するブロック次元。
const MMA_BLOCK_DIM: (u32, u32, u32) = (kernels_mma::MMA_BLOCK_THREADS, 1, 1);

/// `swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS`/`SWIZZLE_APPLY_MIN_N_BLOCKS`（軸別ガード。実測点
/// M=N=K=4096 を `kernels_mma::MMA_BM`/`MMA_BN` で割った値）は `swizzle.rs` 側で `kernels_mma` に
/// 依存しない独立定数として焼き込まれている（`swizzle.rs::SWIZZLE_APPLY_MIN_M_BLOCKS` doc 参照）。
/// これがこの本番結線側からの再導出値（`4096 / MMA_BM`・`4096 / MMA_BN`）と乖離していないことを
/// コンパイル時に検証する（`kernels_mma.rs:352`/`:387` の `const` アサートと同型。GPU 実機に依存せず
/// 通常ビルドで常時検査されるため、`MMA_BM`/`MMA_BN` の将来変更時に軸別ガードの更新漏れを
/// fail-closed で検知する）。
///
/// `swizzle::SWIZZLE_APPLY_MIN_K`（K ガード）は K がグリッド分割軸ではなく再導出できないが、
/// 実測承認点の生の K 値（4096）からの乖離がないことも同じ assert で検査する
/// （M/N と別々の値に静かに更新されるのを防ぐ多層防御）。
const _: () = assert!(
    crate::swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS == 4096 / kernels_mma::MMA_BM
        && crate::swizzle::SWIZZLE_APPLY_MIN_N_BLOCKS == 4096 / kernels_mma::MMA_BN
        && crate::swizzle::SWIZZLE_APPLY_MIN_K == 4096
        && crate::swizzle::SWIZZLE_APPLY_MIN_SQUARE_DIM == 4096,
    "swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS/SWIZZLE_APPLY_MIN_N_BLOCKS/SWIZZLE_APPLY_MIN_K/ \
     SWIZZLE_APPLY_MIN_SQUARE_DIM が実測点 M=N=K=4096 相当の軸別ブロック数・K 値・raw \
     次元下限と乖離しています（PR #784 codex-review P1 是正で SWIZZLE_APPLY_MIN_SQUARE_DIM \
     を追加。swizzle.rs を更新すること）"
);

/// `cp.async.cg.shared.global` の 16 バイト転送粒度が要求するグローバル側
/// 整列制約を検証する（`kernels_mma.rs` 冒頭コメント「整列制約」参照）。
///
/// A の行ストライドは `k`、B の行ストライドは `n` であり、共有メモリ側の
/// タイル幅（`MMA_BK`/`MMA_BN`）が共に 8 の倍数であることと合わせて
/// `k % 8 == 0 && n % 8 == 0` を満たさない限り、行境界をまたぐ列オフセット
/// が 16 バイト境界からずれうる。`gemm.rs::validate_tiled_k_bound`
/// （tiled 経路の K 追加検証）と同種の「経路固有の追加検証」パターンで
/// あり、`validate_gemm_dims` の一般契約（`CudaError::InvalidShape`）を
/// 再利用する。
///
/// `pub(crate)`: `tests/gemm_mma.rs` から実機非依存の単体テストとして
/// 直接呼べるようにする（`validate_gemm_dims` と同じ公開範囲方針）。
pub(crate) fn validate_mma_alignment(n: u32, k: u32) -> Result<(), CudaError> {
    if !k.is_multiple_of(8) || !n.is_multiple_of(8) {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "mma.sync/cp.async path requires k % 8 == 0 && n % 8 == 0 \
                 (cp.async 16-byte transfer granularity; kernels_mma.rs \
                 doc comment \"整列制約\"), but got n={n}, k={k}"
            ),
        });
    }
    Ok(())
}

/// CUDA の grid 次元 y/z 成分の上限（65,535。全 compute capability 共通。
/// x 成分の上限は 2^31-1 と大きく実用的に問題にならないため x は検証
/// しない）。
const MAX_GRID_DIM_Y: u32 = 65_535;

/// `mma_launch_config` が構築するグリッドの y 成分（`m.div_ceil(MMA_BM)`）が CUDA の上限
/// （65,535）を超えないことを検証する（超過するとホスト側の形状・整列検証を通過した上で
/// ドライバのカーネル起動が失敗する。`validate_mma_alignment` と同種の「経路固有の追加検証」）。
///
/// `pub(crate)`: `tests/gemm_mma.rs` から実機非依存の単体テストとして
/// 直接呼べるようにする（`validate_mma_alignment` と同じ公開範囲方針）。
pub(crate) fn validate_mma_grid_bounds(m: u32) -> Result<(), CudaError> {
    let grid_y = m.div_ceil(kernels_mma::MMA_BM);
    if grid_y > MAX_GRID_DIM_Y {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "mma.sync path grid_dim.y (m.div_ceil(MMA_BM)={grid_y}) exceeds CUDA's \
                 {MAX_GRID_DIM_Y} limit for grid dimensions y/z (MMA_BM={}); m={m} is too large",
                kernels_mma::MMA_BM
            ),
        });
    }
    Ok(())
}

/// f16 `mma.sync`/`ldmatrix`/`cp.async` GEMM カーネルのコンパイル済みハンドルを保持する。
///
/// `stream` は `CudaDevice` から `Arc` クローンで受け取る（`gemm_wmma.rs` と同じ共有契約）。
///
/// - `mma_f16`: 常時保持する起動カーネル。[`new`](Self::new)・`new_without_swizzle` では swizzle 無適用の
///   base、`new_with_swizzle` では swizzle 変種そのもの。
/// - `mma_f16_swizzle`: [`new`](Self::new) がサイズ条件付き適用のために追加コンパイルする変種。
///   `Some(_)` は SM 数を取得でき変種をコンパイルできた場合（`launch_f16` が形状ごとに
///   `crate::swizzle::should_apply_swizzle` で `mma_f16`／`mma_f16_swizzle` を選ぶ）。`None` は
///   `new_without_swizzle`・`new_with_swizzle`（単一カーネルを強制非適用／適用する診断用入口）、または
///   `new` が SM 数を取得できず base のみを保持した場合（fail-soft）。
/// - `swizzle_group_width`: タイル→SM 割り当てスウィズルの幅。`Some(_)` は `mma_f16`／`mma_f16_swizzle` の
///   いずれかが swizzle 変種を保持していることを意味し、[`swizzle_group_width`](Self::swizzle_group_width)
///   で起動時診断に使える（`examples/cuda_floor_bench.rs`）。個別呼び出しの適用有無は
///   [`swizzle_applies`](Self::swizzle_applies)。
/// - `swizzle_compile_error`: SM 数実測に成功したのに変種の生成・NVRTC コンパイルが失敗した場合の理由
///   （swizzle は性能最適化に過ぎないため `new` 全体は `Err` にしない。
///   [`swizzle_unavailable_reason`](Self::swizzle_unavailable_reason) で読める）。
pub struct CudaMmaGemm {
    stream: Arc<CudaStream>,
    /// capture 排他（`with_driver_call`）に使うデバイス ordinal
    /// （`gemm.rs::CudaGemm::ordinal` と同じ役割）。
    ordinal: usize,
    mma_f16: CudaFunction,
    mma_f16_swizzle: Option<CudaFunction>,
    swizzle_group_width: Option<u32>,
    swizzle_compile_error: Option<String>,
    /// `pool.rs::CudaAllocator` へのプロセスワイド共有ハンドル
    /// （イシュー #1153。`gemm.rs::CudaGemm` と同じ取得経路
    /// 〈`context_cache::cached_allocator`〉。`upload_f16_pooled`／
    /// `alloc_output_f16_pooled`（`internal-diagnostics` feature 限定の
    /// 診断専用入口。本番結線は見送った。本構造体ドキュメンテーション
    /// コメント「pooled API」節参照）が使う。本ハンドルを保持し続ける
    /// ことが `cached_allocator` の Weak 参照方式のもとで実質的な
    /// singleton 維持条件になる〈`pool.rs::CudaAllocator` ドキュメン
    /// テーションコメント参照〉。
    #[cfg(feature = "internal-diagnostics")]
    allocator: Arc<crate::pool::CudaAllocator>,
}

/// [`check_min_compute_capability`] のゲート検査後、`source` を NVRTC コンパイルし
/// `gemm_mma_f16` 関数ハンドルをロードする共通手順（[`CudaMmaGemm::new`]・
/// [`new_with_swizzle`](CudaMmaGemm::new_with_swizzle)・
/// [`new_without_swizzle`](CudaMmaGemm::new_without_swizzle) が base カーネルのコンパイルに共有する）。
/// [`new`](CudaMmaGemm::new) は swizzle 変種ソース（コンパイル対象文字列のみが異なる）の
/// コンパイルにも再利用する。
fn compile_mma_f16(
    device: &CudaDevice,
    source: &str,
) -> Result<(Arc<CudaStream>, CudaFunction), CudaError> {
    let arch = device.arch();
    let ptx = compile_ptx(source, arch)?;
    let mma_f16 = device
        .context()
        .load_module(ptx)?
        .load_function("gemm_mma_f16")?;
    Ok((device.stream().clone(), mma_f16))
}

/// [`MIN_COMPUTE_CAPABILITY_MAJOR`]（8.0）のゲート検査を行う（[`CudaMmaGemm::new`]・
/// [`CudaMmaGemm::new_with_swizzle`] 共通の前段）。両コンストラクタはコンパイルするカーネルソースが
/// 異なるが、使う命令セット（`MMA_M`/`MMA_N`/`MMA_K`/`cp.async`/`ldmatrix`）が同じため cc ゲートも
/// 同一で、重複を避けて切り出している。
///
/// `pub(crate)`: `gemm_auto.rs::SpecializedMmaKernelHandle::compile` も同じ命令セットを NVRTC
/// コンパイルするため同一ゲートを再利用する（欠くと旧世代 GPU で `CudaError::TensorCoreUnsupported`
/// ではなく不透明な NVRTC コンパイル／起動失敗になる）。
pub(crate) fn check_min_compute_capability(device: &CudaDevice) -> Result<(), CudaError> {
    let (major, minor) = device.compute_capability();
    if major < MIN_COMPUTE_CAPABILITY_MAJOR {
        return Err(CudaError::TensorCoreUnsupported {
            detail: format!(
                "mma.sync/ldmatrix/cp.async path requires compute capability \
                 >= {MIN_COMPUTE_CAPABILITY_MAJOR}.0 (cp.async/ldmatrix are \
                 LDGSTS-only, sm_80+), but device reports {major}.{minor}"
            ),
        });
    }
    Ok(())
}

impl CudaMmaGemm {
    /// `device` 上で `mma.sync`/`ldmatrix`/`cp.async` GEMM カーネルを NVRTC コンパイルし保持する
    /// ハンドルを構築する（**本番既定コンストラクタ**。base カーネルに加え、**サイズ条件付き適用**の
    /// L2 再利用スウィズル変種を結線する）。
    ///
    /// 手順: (1) `compute_capability()` が `MIN_COMPUTE_CAPABILITY_MAJOR`（8.0）未満なら NVRTC 呼び出しを
    /// 避けて `CudaError::TensorCoreUnsupported`。(2) base `kernels_mma::mma_f16_source()` を
    /// `nvrtc::compile_ptx` でコンパイルし `gemm_mma_f16` をロードする（`libnvrtc` 不在時は panic せず
    /// `CudaError::NvrtcUnavailable`。`kernels_mma.rs` 冒頭「検証状態」）。(3) `multiprocessor_count()` が
    /// 実測 SM 数を返せた場合、`crate::swizzle::select_swizzle_group_width` で幅を決め、
    /// `kernels_mma::mma_f16_source_with_swizzle` 変種を追加コンパイルして `mma_f16_swizzle` に保持する。
    ///
    /// **fail-soft 契約**: SM 数を取得できない場合、または変種のコンパイルが失敗した場合は `Err` に
    /// せず base のみを保持する（swizzle は base の可用性と独立な性能最適化のため。
    /// `gemm_wmma.rs::CudaWmmaGemm::new` の `wmma_f16_opt` 分岐と同型）。失敗理由は
    /// [`swizzle_unavailable_reason`](Self::swizzle_unavailable_reason) から読める。
    ///
    /// `launch_f16` は形状ごとに `crate::swizzle::should_apply_swizzle` で base／変種を選ぶ。適用条件は
    /// 総ブロックタイル数 `>= 2048` **かつ** M/N 各軸のブロック数が実測点 M=N=K=4096 級以上
    /// （`swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS`/`SWIZZLE_APPLY_MIN_N_BLOCKS`）**かつ** K も同級以上
    /// （`swizzle::SWIZZLE_APPLY_MIN_K`）で、未検証の非正方形形状（例: M=32768, N=512）・極端な K 形状
    /// （例: M=N=4096, K=8）への外挿を防ぐ（`docs/perf/cuda-gemm-swizzle-ab.md` §4・§6.3）。適用有無は
    /// [`swizzle_applies`](Self::swizzle_applies)、明示幅指定・強制適用は `new_with_swizzle`。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        // カーネル定数の内部整合性（静的共有メモリの 48KiB 上限・`MMA_BK` の `MMA_K` 整除性・
        // `MMA_STAGES >= 2`）は `kernels_mma.rs` の `const _: () = assert!(...)` でコンパイル時に検査済み。
        // `MMA_K_STEPS_PER_STAGE` はカーネル内 `for (int kstep = 0; kstep < BK / MMA_K; ++kstep)` に
        // 対応する Rust 側唯一の真実源のため、ここで固定値を確認する
        // （`kernels_mma.rs` 冒頭ドキュメントコメント参照）。
        debug_assert_eq!(kernels_mma::MMA_K_STEPS_PER_STAGE, 2);

        check_min_compute_capability(device)?;

        let (stream, mma_f16) = compile_mma_f16(device, kernels_mma::mma_f16_source())?;

        // SM 数が実測できた場合のみ swizzle 変種を追加コンパイルする。swizzle は L2 再利用の性能最適化で
        // base カーネルの可用性とは独立なため、対応外 capability・NVRTC コンパイル失敗・operation-local な
        // `CudaError::Driver`（`context_cache::is_sticky_driver_error` が `false`）は `new` 全体の `Err` へ
        // 波及させず `(mma_f16_swizzle: None, swizzle_group_width: None)` へ縮退する
        // （`gemm_wmma.rs::CudaWmmaGemm::new` の `wmma_f16_opt` 分岐と同型）。失敗理由は
        // [`swizzle_unavailable_reason`](Self::swizzle_unavailable_reason) で参照できる。
        // **sticky な `CudaError::Driver` だけはフォールバック対象外**で、base カーネル `mma_f16` の構築失敗と
        // 同じく `Self::new` の `Err` として呼び出し元（`gemm_auto.rs::CudaGemmAuto::new`）へ伝播する
        // （`with_driver_call` が観測できないまま先へ進む抜け道を塞ぐ）。
        let (mma_f16_swizzle, swizzle_group_width, swizzle_compile_error) =
            match device.multiprocessor_count() {
                Some(num_sms) => {
                    let group_width = crate::swizzle::select_swizzle_group_width(
                        num_sms,
                        kernels_mma::MMA_BM,
                        kernels_mma::MMA_BN,
                    );
                    match kernels_mma::mma_f16_source_with_swizzle(group_width)
                        .and_then(|swizzle_src| compile_mma_f16(device, &swizzle_src))
                    {
                        Ok((_swizzle_stream, swizzle_func)) => {
                            (Some(swizzle_func), Some(group_width), None)
                        }
                        Err(CudaError::Driver(e)) if context_cache::is_sticky_driver_error(&e) => {
                            return Err(CudaError::Driver(e));
                        }
                        Err(err) => (None, None, Some(err.to_string())),
                    }
                }
                None => (None, None, None),
            };

        #[cfg(feature = "internal-diagnostics")]
        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream,
            ordinal: device.ordinal(),
            mma_f16,
            mma_f16_swizzle,
            swizzle_group_width,
            swizzle_compile_error,
            #[cfg(feature = "internal-diagnostics")]
            allocator,
        })
    }

    /// `device` 上で、swizzle 変種と同じ `check_min_compute_capability`・
    /// NVRTC コンパイル手順で、**swizzle remap を適用しない base カーネル**
    /// （`kernels_mma::mma_f16_source()`）を NVRTC コンパイルし保持する
    /// ハンドルを構築する。
    ///
    /// A/B 計測（`examples/gemm_mma_swizzle_bench.rs`）・bit 一致検証
    /// （本ファイル `mod tests` の swizzle 変種比較テスト）が、
    /// [`new`](Self::new)（デバイス依存で `mma_f16_swizzle` が
    /// `Some`/`None` いずれにもなりうる。イシュー #782 でサイズ条件付き
    /// 適用を結線済み）とは独立に、**常に**swizzle 無適用の base カーネル
    /// へアクセスするための明示的な入口。`mma_f16_swizzle` は持たない
    /// （`launch_f16` は常に `mma_f16`〈base〉を起動する）。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （`new_with_swizzle` と同じ理由・同じ
    /// feature ゲート方針。通常ビルドの公開 API 面からは除外する）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_without_swizzle(device: &CudaDevice) -> Result<Self, CudaError> {
        check_min_compute_capability(device)?;

        let (stream, mma_f16) = compile_mma_f16(device, kernels_mma::mma_f16_source())?;
        #[cfg(feature = "internal-diagnostics")]
        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream,
            ordinal: device.ordinal(),
            mma_f16,
            mma_f16_swizzle: None,
            swizzle_group_width: None,
            swizzle_compile_error: None,
            #[cfg(feature = "internal-diagnostics")]
            allocator,
        })
    }

    /// `device` 上で、L2 再利用のためのタイル→SM 割り当てスウィズル
    /// （`kernels_mma::mma_f16_source_with_swizzle`）を明示指定の `group_width` で**強制適用**した
    /// 変種カーネルを NVRTC コンパイルし保持するハンドルを構築する（**診断用・明示幅指定の入口**）。
    /// [`new`](Self::new)（本番既定。サイズ条件付き適用）と異なり、形状・SM 数の判定を経ずに指定幅を
    /// 全サイズへ強制適用し、A/B 計測・bit 一致検証で候補幅 `{8, 16}` を個別に指定する用途に限る。
    /// `mma_f16_swizzle` は持たず、swizzle 変種そのものを `mma_f16` に格納する。
    ///
    /// cc ゲート・コンパイル手順・型・API・SAFETY 根拠は [`new`](Self::new) と共有し、ソースだけが
    /// 変わる（swizzle はブロックの `(m_block, n_block)` 割り当てだけを変え、累積順序は変えない）。
    /// 任意ソースを受ける公開 API は作らず `group_width: u32` だけを受ける（`kernels_mma.rs` が固定
    /// 文字列アンカーの `replacen` と数値 `format!` 埋め込みだけを行う契約を保ち、外部入力が直接
    /// カーネルソースへ流れる経路を作らない。`.claude/rules/security.md` A03）。`group_width < 2` は
    /// `CudaError::InvalidShape` で拒否される。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**: 未計測の実験カーネル変種を
    /// 通常ビルドの公開 API 面から除外するため（`lib.rs::diagnostics` と同じ方針）。
    /// `examples/gemm_mma_swizzle_bench.rs`（`Cargo.toml` の `required-features`）専用の入口
    /// （`docs/perf/cuda-gemm-swizzle-ab.md`）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_swizzle(device: &CudaDevice, group_width: u32) -> Result<Self, CudaError> {
        check_min_compute_capability(device)?;

        let src = kernels_mma::mma_f16_source_with_swizzle(group_width)?;
        let (stream, mma_f16) = compile_mma_f16(device, &src)?;
        #[cfg(feature = "internal-diagnostics")]
        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream,
            ordinal: device.ordinal(),
            mma_f16,
            mma_f16_swizzle: None,
            swizzle_group_width: Some(group_width),
            swizzle_compile_error: None,
            #[cfg(feature = "internal-diagnostics")]
            allocator,
        })
    }

    /// L2 再利用スウィズル（イシュー #499・#740・#775・#782）の適用
    /// グルーピング幅を返す（構造体ドキュメンテーションコメント参照）。
    /// `Some(_)` はこのハンドルが swizzle 変種カーネルを保持していることを
    /// 意味する: [`new`](Self::new)（本番既定コンストラクタ。`device.
    /// multiprocessor_count()` の実測に成功した場合。サイズ条件付き適用の
    /// ためこの `Some` は「その形状で必ず適用される」ことまでは意味しない
    /// — 個別呼び出しでの適用有無は
    /// [`swizzle_applies`](Self::swizzle_applies) を使う）・
    /// `new_with_swizzle`（診断用・明示幅指定・
    /// 強制適用。`internal-diagnostics` feature 限定）のいずれか。`None`
    /// は [`new`](Self::new) が SM 数を取得できず安全側で base のみを
    /// 保持した場合（fail-soft）、または
    /// `new_without_swizzle`（診断用・
    /// 強制非適用）を意味する。
    ///
    /// `examples/cuda_floor_bench.rs` の起動時診断（#733 の
    /// `wmma_tf32_staged` 可用性出力と同型）が、現在選択されている値を
    /// 可観測にするために呼ぶ。feature 非依存の常時公開 API（`new` 自体が
    /// feature 非依存のため）。
    pub fn swizzle_group_width(&self) -> Option<u32> {
        self.swizzle_group_width
    }

    /// [`new`](Self::new)（本番既定コンストラクタ）が
    /// `device.multiprocessor_count()` の実測に成功した（＝ swizzle 変種を
    /// 試みた）にもかかわらず、ソース生成・NVRTC コンパイルに失敗し
    /// swizzle 変種を保持できなかった場合の理由文字列
    /// （構造体ドキュメンテーションコメント「swizzle_compile_error」参照。
    /// `gemm_wmma.rs::CudaWmmaGemm::wmma_f16_opt_unavailable_reason` と
    /// 同型）。swizzle 変種を保持している場合・SM 数自体が取得できず
    /// 試みなかった場合は `None`。
    pub fn swizzle_unavailable_reason(&self) -> Option<&str> {
        self.swizzle_compile_error.as_deref()
    }

    /// `run_f16`/`launch_f16` が形状 `(m, n, k)` に対して実際に swizzle 変種カーネルを起動するかを返す
    /// （構造体 doc「mma_f16_swizzle」参照）。判定は `should_launch_swizzle_kernel` と単一の真実源を共有する:
    /// - [`new`](Self::new) 経由で `mma_f16_swizzle` が `Some`: `crate::swizzle::should_apply_swizzle` を
    ///   `(m, n)`（正方形条件 `m == n` の判定用）・ブロックタイル数（`MMA_BM`/`MMA_BN` 単位の
    ///   `div_ceil`。`mma_launch_config` と同じ導出）・`k`（グリッド分割軸でないため生の値）へ適用した結果
    /// - `new_with_swizzle` 経由（強制適用。`mma_f16_swizzle` は `None` で `swizzle_group_width` が
    ///   `Some`）: 常に `true`
    /// - `new_without_swizzle`・SM 数未取得時の [`new`](Self::new)（強制非適用。両フィールド `None`）:
    ///   常に `false`
    ///
    /// `examples/cuda_floor_bench.rs` の起動時診断が、判定対象サイズごとの適用有無を出力するために呼ぶ。
    pub fn swizzle_applies(&self, m: u32, n: u32, k: u32) -> bool {
        self.should_launch_swizzle_kernel(m, n, k)
    }

    /// raw 次元 `(m, n)`（正方形条件 `m == n` の判定用）と `k`（グリッド分割軸でない生の K 値）から、
    /// `launch_f16` が起動すべきカーネルが swizzle 変種か base かを判定する共通ロジック
    /// （[`swizzle_applies`](Self::swizzle_applies) と `launch_f16` が参照する単一の真実源）。
    ///
    /// `mma_f16_swizzle` が `Some` の場合は `(m, n)` からブロックタイル数を導出して
    /// `crate::swizzle::should_apply_swizzle` で判定し、`None` の場合は `swizzle_group_width` の
    /// 有無で強制適用（[`new_with_swizzle`](Self::new_with_swizzle)。`mma_f16` 自体が swizzle 変種）／
    /// 強制非適用（`new_without_swizzle`・SM 数未取得時の `new`。`mma_f16` は base）を返す。
    fn should_launch_swizzle_kernel(&self, m: u32, n: u32, k: u32) -> bool {
        match &self.mma_f16_swizzle {
            Some(_) => {
                let num_m_blocks = m.div_ceil(kernels_mma::MMA_BM);
                let num_n_blocks = n.div_ceil(kernels_mma::MMA_BN);
                crate::swizzle::should_apply_swizzle(m, n, num_m_blocks, num_n_blocks, k)
            }
            None => self.swizzle_group_width.is_some(),
        }
    }

    /// `Self` の公開 driver 呼び出し系メソッド（H2D 転送・確保・カーネル起動・D2H readback）を
    /// CUDA Graph capture 排他へ参加させる（実体は `context_cache::with_driver_call`。
    /// `gemm.rs::CudaGemm::with_driver_call` 参照）。
    ///
    /// 注: 以下は直後の [`Self::run_f16`] の doc（関数の並びの都合で本関数に付いている）。
    ///
    /// f16 `mma.sync`/`ldmatrix`/`cp.async` GEMM を実行する。C = A @ B（`m x k` @ `k x n`）。
    /// 入出力は `half::f16`、GPU 内部アキュムレートは f32（数値契約は `CudaWmmaGemm::run_f16` と同一）。
    /// **本番経路の唯一の入口**（`CudaGemmAuto::run_f16` の `MatrixUnit`/`Mma` 分岐から呼ばれる）で、
    /// per-call の H2D・出力確保は [`Self::upload_f16`]・[`Self::alloc_output_f16`] を使う。
    /// `pool.rs::CudaAllocator` 経由のプール確保（`internal-diagnostics` feature 限定）は GB10 実機で
    /// dim4096 が後退したため本番結線を見送った（`docs/perf/cuda-gemm-mma-f16-pool-wiring.md` §7）。
    ///
    /// ホスト側形状検証は `validate_gemm_dims` → no-op 形状（`m==0 || n==0 || k==0`）の早期 return →
    /// `validate_mma_alignment`／`validate_mma_grid_bounds`（本経路固有の整列・grid_dim.y 上限）の順。
    /// 整列・grid 上限はカーネル起動時にのみ意味を持つため、有効な no-op 形状（例 `(8,7,0)`）を
    /// 誤って `CudaError::InvalidShape` にしないよう no-op 判定より後に置く。グリッドは
    /// `MMA_BM`/`MMA_BN` 単位の `div_ceil` で構築し、末尾タイルの余剰はカーネル内の REQ-8 境界
    /// チェックに委ねる。
    fn with_driver_call<T>(
        &self,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        context_cache::with_driver_call(self.ordinal, f)
    }

    pub fn run_f16(
        &self,
        a: &[f16],
        b: &[f16],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f16>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;

        // m==0/n==0（0 次元 grid はドライバが拒否する。`gemm.rs::run_f32_kernel`
        // ・`gemm_wmma.rs::run_f16` と同じ根拠）は起動自体を回避する。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        // k==0 は A/B が空スライスになるため起動を回避し C = 全 0 を返す
        // （`gemm_wmma.rs::run_f16` の k==0 早期 return と同一契約）。
        if k == 0 {
            return Ok(vec![f16::ZERO; (m as usize) * (n as usize)]);
        }

        validate_mma_alignment(n, k)?;
        validate_mma_grid_bounds(m)?;

        // イシュー #1153: `SizeClassPool` 経由のプール API
        // （`upload_f16_pooled`／`alloc_output_f16_pooled`／
        // `launch_f16_pooled`／`download_f16_pooled`。`internal-diagnostics`
        // feature 限定）を実装したが、GB10 実機の before/after 計測
        // （`docs/perf/cuda-gemm-mma-f16-pool-wiring.md` §6〜§7）で
        // dim4096（本経路の主要形状）が明確に後退したため、**本番結線は
        // 見送る**。生 API（下記）のまま維持する。
        let (a_dev, b_dev) = self.upload_f16(a, b)?;
        let mut c_dev = self.alloc_output_f16(m, n)?;
        self.launch_f16(&a_dev, &b_dev, &mut c_dev, m, n, k)?;
        self.download_f16(&c_dev)
    }

    /// A・B をホスト→デバイスへ転送する（`stream.clone_htod` 直呼びで per-call 確保する。
    /// [`Self::run_f16`]（本番経路）が使う唯一の H2D 手段。プール経由化
    /// （`upload_f16_pooled`。`internal-diagnostics` feature 限定）は GB10 実機計測で
    /// dim4096 が後退したため本番結線を見送った〈`docs/perf/cuda-gemm-mma-f16-pool-wiring.md` §7〉）。
    /// ベンチマークが GPU 実行時間だけを計測できるよう、転送とカーネル実行を分離する目的でも公開する
    /// （`examples/gemm_mma_bench.rs`・`examples/cuda_floor_bench.rs`・
    /// `tests/tensor_core_real_device.rs`・`tests/dispatch_boundary.rs`・
    /// `tests/large_buffer_percall_alloc_ab_1149.rs` が利用）。
    ///
    /// 戻り値は生の `CudaSlice<f16>` ではなく [`GuardedSlice<f16>`]（理由は
    /// `gemm.rs::CudaGemm::upload_f32` ドキュメンテーションコメント参照）。
    pub fn upload_f16(
        &self,
        a: &[f16],
        b: &[f16],
    ) -> Result<(GuardedSlice<f16>, GuardedSlice<f16>), CudaError> {
        self.with_driver_call(|| {
            let a_dev = self.stream.clone_htod(a)?;
            let b_dev = self.stream.clone_htod(b)?;
            Ok((
                GuardedSlice::new(self.ordinal, a_dev),
                GuardedSlice::new(self.ordinal, b_dev),
            ))
        })
    }

    /// C 用のゼロ初期化デバイスバッファを確保する（`upload_f16` と同じ
    /// 理由・同じ位置づけで per-call `alloc_zeros` のまま維持する）。
    /// 戻り値の型については [`Self::upload_f16`] ドキュメンテーション
    /// コメント参照。
    pub fn alloc_output_f16(&self, m: u32, n: u32) -> Result<GuardedSlice<f16>, CudaError> {
        self.with_driver_call(|| {
            let c_dev = self
                .stream
                .alloc_zeros::<f16>((m as usize) * (n as usize))?;
            Ok(GuardedSlice::new(self.ordinal, c_dev))
        })
    }

    /// A・B をプール経由でホスト→デバイスへ転送する（イシュー #1153。
    /// `pool.rs::CudaAllocator::upload_f16` の薄い wrapper）。
    ///
    /// **`internal-diagnostics` feature（既定 off）限定の診断専用入口**。
    /// GB10 実機の before/after 計測（`docs/perf/
    /// cuda-gemm-mma-f16-pool-wiring.md` §6〜§7）で dim4096（[`Self::
    /// run_f16`] の主要形状）が明確に後退したため、[`Self::run_f16`]
    /// への本番結線は見送った。[`Self::run_f16`] は生 API
    /// （[`Self::upload_f16`] 等）を使い続ける。本 API は後続の再調査
    /// （`docs/perf/cuda-gemm-mma-f16-pool-wiring.md` §8 の引き継ぎ事項）
    /// 向けに、計測入口としてのみ残す（`new_with_swizzle` と同じ判断）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn upload_f16_pooled(
        &self,
        a: &[f16],
        b: &[f16],
    ) -> Result<(crate::pool::PooledF16Buffer, crate::pool::PooledF16Buffer), CudaError> {
        let a_dev = self.allocator.upload_f16(a)?;
        let b_dev = self.allocator.upload_f16(b)?;
        Ok((
            crate::pool::PooledF16Buffer(a_dev),
            crate::pool::PooledF16Buffer(b_dev),
        ))
    }

    /// C 用の出力バッファをプール経由で確保する（イシュー #1153。
    /// `pool.rs::CudaAllocator::alloc_uninit_f16` の薄い wrapper。
    /// `kernels_mma.rs` エピローグが `0..m*n` を必ず書き切り C を読まない
    /// ことを確認済みのため `alloc_uninit`（前利用データをゼロクリア
    /// しない）を使う〈`docs/backend-cuda-pool-allocator-decision.md`
    /// §4「`mma_f16` 適用確認」〉）。[`Self::upload_f16_pooled`] と同じ
    /// feature ゲート方針。
    #[cfg(feature = "internal-diagnostics")]
    pub fn alloc_output_f16_pooled(
        &self,
        m: u32,
        n: u32,
    ) -> Result<crate::pool::PooledF16Buffer, CudaError> {
        self.allocator
            .alloc_uninit_f16((m as usize) * (n as usize))
            .map(crate::pool::PooledF16Buffer)
    }

    /// デバイス常駐済みの A/B/C バッファに対してカーネルを起動し、完了を
    /// 待つ（H2D/D2H を含まない「GPU 実行のみ」の区間。`upload_f16`・
    /// `alloc_output_f16` と組み合わせてベンチマークの計測対象を絞る
    /// ために公開する）。
    ///
    /// safe な公開 API であるため、呼び出し元（`run_f16` あるいはベンチマーク）の事前検証に依存せず、
    /// 本関数自身が `run_f16` と同じ形状検証（`validate_gemm_dims`・`validate_mma_alignment`・
    /// `validate_mma_grid_bounds`）およびデバイスバッファ長検証（`a_dev`/`b_dev`/`c_dev`）を行う
    /// （`gemm.rs::launch_tiled_f32` の doc 参照）。
    ///
    /// 本体は `launch_f16_views`（view ベースの単一実装。イシュー
    /// #1153 で raw `CudaSlice` 版・プール版の両方から共有できるよう
    /// 集約）へ委譲する薄い wrapper。
    ///
    /// `Self::with_driver_call` で本体（`launch_f16_views` への委譲）を capture 排他へ参加させる。
    pub fn launch_f16(
        &self,
        a_dev: &GuardedSlice<f16>,
        b_dev: &GuardedSlice<f16>,
        c_dev: &mut GuardedSlice<f16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        // `GuardedSlice::as_raw`／`as_raw_mut`（crate 内部限定）で内部の `CudaSlice` へアクセスする
        // （`memory.rs::GuardedSlice` ドキュメンテーションコメント「公開アクセス面」参照）。
        self.with_driver_call(|| {
            self.launch_f16_views(
                &a_dev.as_raw().slice(..),
                &b_dev.as_raw().slice(..),
                &mut c_dev.as_raw_mut().slice_mut(..),
                m,
                n,
                k,
            )
        })
    }

    /// [`Self::launch_f16`] の C バッファのみ生 `CudaSlice` を受け取る版（`internal-diagnostics`
    /// feature 限定の診断専用入口）。`tests/large_buffer_percall_alloc_ab_1149.rs` の A/B 計測
    /// （共有の `upload_f16`〈`GuardedSlice`〉で確保した a_dev/b_dev はそのままに、C 出力バッファだけ
    /// `SyncDeviceBuffer`〈同期割当〉と `alloc_output_f16`〈`GuardedSlice` 経由のプール確保〉を
    /// 切り替えて比較する）専用。[`Self::launch_f16`] は `&GuardedSlice<f16>` を取り、
    /// `GuardedSlice::new` が `pub(crate)` で crate 外の `SyncDeviceBuffer` 由来バッファを包めない
    /// ため新設した。本体は `Self::launch_f16_views` を共有し、検証・SAFETY 根拠は
    /// [`Self::launch_f16`] と同一。
    #[cfg(feature = "internal-diagnostics")]
    pub fn launch_f16_c_raw(
        &self,
        a_dev: &GuardedSlice<f16>,
        b_dev: &GuardedSlice<f16>,
        c_dev: &mut CudaSlice<f16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        self.with_driver_call(|| {
            self.launch_f16_views(
                &a_dev.as_raw().slice(..),
                &b_dev.as_raw().slice(..),
                &mut c_dev.slice_mut(..),
                m,
                n,
                k,
            )
        })
    }

    /// [`Self::launch_f16`]／[`Self::launch_f16_pooled`] が共有する起動
    /// 実装本体（イシュー #1153。view（`CudaView`/`CudaViewMut`）ベースに
    /// 統一することで、raw `CudaSlice<f16>` （`.slice(..)` で全域 view 化）
    /// とプール `PooledCudaHandle<f16>`（`as_view`/`as_view_mut` が返す
    /// 論理長 view）の双方から同一の検証・カーネル選択・起動コードを
    /// 呼べる）。
    ///
    /// カーネル選択（イシュー #775）: `should_launch_swizzle_kernel`
    /// の判定に従い、`mma_f16`
    /// （base）または `mma_f16_swizzle`（swizzle 変種。`Some` の場合の
    /// み）のいずれかを起動する（[`swizzle_applies`](Self::swizzle_applies)
    /// と単一の真実源を共有）。base／swizzle いずれの変種もブロックタイル
    /// 定数・引数構成・カーネル内 REQ-8 境界チェックを共有しており
    /// （swizzle はブロックがどの `(m_block, n_block)` を担当するかの
    /// 割り当てのみを変える。`kernels_mma.rs::mma_f16_source_with_swizzle`
    /// ドキュメンテーションコメント参照）、下記 SAFETY 根拠は両者で共通。
    fn launch_f16_views(
        &self,
        a_dev: &CudaView<'_, f16>,
        b_dev: &CudaView<'_, f16>,
        c_dev: &mut CudaViewMut<'_, f16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.len(), b_dev.len(), m, n, k)?;
        validate_mma_alignment(n, k)?;
        validate_mma_grid_bounds(m)?;
        crate::gemm::validate_output_len(c_dev.len(), m, n)?;

        let cfg = mma_launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // カーネル選択（構造体 doc「mma_f16_swizzle」・`should_launch_swizzle_kernel` 参照）。
        // `should_launch_swizzle_kernel` は正方形条件 `m == n` の判定に raw 値が要るため raw 次元
        // (m, n) を直接受け取り、ブロックタイル数への変換は内部で行う（`mma_launch_config` の
        // grid 次元導出式と同一）。
        let kernel = if self.should_launch_swizzle_kernel(m, n, k) {
            // `mma_f16_swizzle` が `None`（`new_with_swizzle` 経由。
            // `mma_f16` 自体が swizzle 変種）の場合は `mma_f16` へ
            // フォールバックする（`should_launch_swizzle_kernel` の
            // ドキュメンテーションコメント参照）。
            self.mma_f16_swizzle.as_ref().unwrap_or(&self.mma_f16)
        } else {
            &self.mma_f16
        };

        // SAFETY: カーネル引数は a_dev/b_dev/c_dev（それぞれ a.len()/
        // b.len()/(m*n) 要素の確保済みデバイスバッファ〈raw `CudaSlice`
        // の全域 view、またはプール割当ハンドルの論理長 view〉）と
        // m_i/n_i/k_i の 5 個・型・個数が、上記で検証済みの m/n/k と
        // 1:1 対応する。カーネル内の手動境界チェック
        // （cp.async src-size ゼロ充填・エピローグ guarded store。
        // kernels_mma.rs 参照、REQ-8）と合わせて OOB 読み書きが起きない
        // 根拠とする。グリッド次元は MMA_BM/MMA_BN 単位の div_ceil で
        // m/n を包含するよう構築しており（mma_launch_config）、末尾タイル
        // の余剰はカーネル内境界チェックで弾かれる。共有メモリは静的
        // `__shared__` 配列のみを使用するため `shared_mem_bytes` は 0 の
        // ままでよい（`kernels_mma.rs` 冒頭コメント「タイル構成」の
        // 41,472B〈#494 のブロックタイル拡大後・#498 のバンクコンフリクト
        // 対策パディング適用後の値〉は per-block 静的上限 48KiB 内であり
        // 動的共有メモリの追加確保・`cudaFuncSetAttribute` opt-in は
        // 不要）。上記のカーネル選択は `blockIdx`→`(m_block, n_block)`
        // remap の有無のみが異なり、引数構成・境界チェック契約は base・
        // swizzle 変種間で同一（本関数ドキュメンテーションコメント参照）。
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(a_dev)
                .arg(b_dev)
                .arg(c_dev)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点へ
        // 委ねる。
        Ok(())
    }

    /// プール割当済みの A/B/C ハンドルに対してカーネルを起動する（イシュー
    /// #1153。`launch_f16_views` の薄い wrapper）。[`Self::
    /// upload_f16_pooled`] と同じ feature ゲート方針（本番未結線・
    /// 診断専用入口）。
    ///
    /// **context 一致検証**: `PooledF16Buffer` は不透明な公開ラッパーのため、別 `CudaDevice`／
    /// `CudaContext` 上で構築された `CudaMmaGemm` が確保したバッファも、この `self` へ safe Rust から
    /// 渡せてしまう。`gemm.rs::CudaGemm::launch_tiled_pipeline_f32` の「バッファ生成元 context の検証」
    /// と同じ脅威モデルのため同じ対処を適用する: 起動前に 3 バッファそれぞれの確保元
    /// `Arc<CudaContext>`（`PooledCudaHandle::context`）が `self.stream` の context と一致するかを
    /// ポインタ同一性で fail-closed に検証し、不一致なら `CudaError::PooledBufferContextMismatch` を
    /// 返して `unsafe` launch（`launch_f16_views`）へ到達させない。
    #[cfg(feature = "internal-diagnostics")]
    pub fn launch_f16_pooled(
        &self,
        a_dev: &crate::pool::PooledF16Buffer,
        b_dev: &crate::pool::PooledF16Buffer,
        c_dev: &mut crate::pool::PooledF16Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        let self_ctx = self.stream.context();
        for (name, buf_ctx) in [
            ("a_dev", a_dev.0.context()),
            ("b_dev", b_dev.0.context()),
            ("c_dev", c_dev.0.context()),
        ] {
            if !Arc::ptr_eq(buf_ctx, self_ctx) {
                return Err(CudaError::PooledBufferContextMismatch {
                    detail: format!(
                        "{name} was allocated on a different CudaContext (different \
                         CudaDevice/GPU) than this CudaMmaGemm instance's stream; \
                         refusing to launch across mismatched CUDA contexts"
                    ),
                });
            }
        }
        self.with_driver_call(|| {
            self.launch_f16_views(
                &a_dev.0.as_view(),
                &b_dev.0.as_view(),
                &mut c_dev.0.as_view_mut(),
                m,
                n,
                k,
            )
        })
    }

    /// C をデバイス→ホストへ転送する（`run_f16` の D2H 部分の切り出し。
    /// `upload_f16` と同じ理由で公開する）。
    ///
    /// 同期点: 常駐 `launch_f16` は非同期投入のみで完了を待たないため、本関数が readback ヘルパー
    /// 経由で完了を確定する。`Self::with_driver_call` で capture 排他へ参加させる。
    pub fn download_f16(&self, c_dev: &GuardedSlice<f16>) -> Result<Vec<f16>, CudaError> {
        self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev.as_raw()))
    }

    /// [`Self::download_f16`] の生 `CudaSlice` 版（`internal-diagnostics`
    /// feature 限定の診断専用入口）。`Self::launch_f16_c_raw` と同じ理由
    /// （`tests/large_buffer_percall_alloc_ab_1149.rs` の `SyncDeviceBuffer`
    /// A/B 計測）で新設した。
    #[cfg(feature = "internal-diagnostics")]
    pub fn download_f16_raw(&self, c_dev: &CudaSlice<f16>) -> Result<Vec<f16>, CudaError> {
        self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev))
    }

    /// プール割当済みの C をデバイス→ホストへ転送する（イシュー #1153。
    /// `download_f16` と同じ理由・同じ同期契約〈#1013〉）。[`Self::
    /// upload_f16_pooled`] と同じ feature ゲート方針（本番未結線・
    /// 診断専用入口）。
    ///
    /// **context 一致検証**: [`Self::launch_f16_pooled`] と同じ理由・同じ対処。`c_dev` が
    /// `self.stream` と異なる `CudaContext` 由来だと、別 context のデバイスポインタをこの `stream`
    /// で readback する不正アクセスに到達しうるため、readback 前にポインタ同一性を fail-closed に
    /// 検証する。
    #[cfg(feature = "internal-diagnostics")]
    pub fn download_f16_pooled(
        &self,
        c_dev: &crate::pool::PooledF16Buffer,
    ) -> Result<Vec<f16>, CudaError> {
        if !Arc::ptr_eq(c_dev.0.context(), self.stream.context()) {
            return Err(CudaError::PooledBufferContextMismatch {
                detail: "c_dev was allocated on a different CudaContext (different \
                         CudaDevice/GPU) than this CudaMmaGemm instance's stream; \
                         refusing to read back across mismatched CUDA contexts"
                    .to_string(),
            });
        }
        self.with_driver_call(|| crate::memory::readback(&self.stream, &c_dev.0.as_view()))
    }

    /// ストリームの完了を明示的に待つ（イシュー #1013。
    /// `gemm.rs::CudaGemm::synchronize` と同じ理由の公開 API）。
    /// `Self::with_driver_call` で capture 排他へ参加させる。
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.with_driver_call(|| Ok(self.stream.synchronize()?))
    }
}

/// mma カーネル専用のグリッド次元計算。1 ブロック = C の `MMA_BM x MMA_BN`
/// タイル 1 個を担当するため、`div_ceil(n, MMA_BN)` x `div_ceil(m, MMA_BM)`
/// のグリッドを構築する（`gemm_wmma.rs::wmma_launch_config` と同じ設計。
/// `gemm.rs::launch_config` の「1 スレッド = C の 1 要素」前提とは異なる
/// ため独立関数とする）。
fn mma_launch_config(m: u32, n: u32) -> LaunchConfig {
    let grid_dim = (
        n.div_ceil(kernels_mma::MMA_BN),
        m.div_ceil(kernels_mma::MMA_BM),
        1,
    );
    LaunchConfig {
        grid_dim,
        block_dim: MMA_BLOCK_DIM,
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mma_launch_config_grid_dim_covers_m_and_n_via_div_ceil() {
        // #494 でブロックタイルを MMA_BM=64/MMA_BN=128 へ拡大。
        // 65x129 を覆うには grid (2, 2) が必要
        // （div_ceil(129,128)=2, div_ceil(65,64)=2）。
        let cfg = mma_launch_config(65, 129);
        assert_eq!(cfg.grid_dim, (2, 2, 1));
        assert_eq!(cfg.block_dim, MMA_BLOCK_DIM);
        assert_eq!(cfg.shared_mem_bytes, 0);
    }

    #[test]
    fn mma_launch_config_exact_multiple_shape_has_no_extra_tile() {
        // MMA_BM=64/MMA_BN=128 のちょうど 2 倍（128, 256）で余剰タイルが
        // 出ないことを検査する。
        let cfg = mma_launch_config(128, 256);
        assert_eq!(cfg.grid_dim, (2, 2, 1));
    }

    #[test]
    fn validate_mma_alignment_accepts_multiples_of_eight() {
        assert!(validate_mma_alignment(64, 32).is_ok());
        assert!(validate_mma_alignment(8, 8).is_ok());
    }

    #[test]
    fn validate_mma_alignment_rejects_non_multiple_n() {
        let err = validate_mma_alignment(9, 32).expect_err("n=9 is not a multiple of 8");
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_mma_alignment_rejects_non_multiple_k() {
        let err = validate_mma_alignment(64, 17).expect_err("k=17 is not a multiple of 8");
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_mma_grid_bounds_accepts_shapes_within_limit() {
        // MMA_BM（#494 時点で 64）単位: div_ceil(65_535 * MMA_BM, MMA_BM)
        // = 65_535（上限ちょうど）。定数参照のためタイル値変更時も自動追従。
        assert!(validate_mma_grid_bounds(65_535 * kernels_mma::MMA_BM).is_ok());
    }

    #[test]
    fn validate_mma_grid_bounds_rejects_m_exceeding_grid_y_limit() {
        // MMA_BM（#494 時点で 64）単位: div_ceil(65_535*MMA_BM + 1, MMA_BM)
        // = 65_536 > 65_535。
        let err = validate_mma_grid_bounds(65_535 * kernels_mma::MMA_BM + 1)
            .expect_err("grid_dim.y must exceed CUDA's 65,535 limit");
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    /// `validate_mma_alignment` 単体では k=0/n=7 は整列制約違反として
    /// 拒否される（この関数自体は no-op 形状かどうかを考慮しない）。
    /// `run_f16` が no-op 早期 return をこの検証より前に行うことで
    /// `(m,n,k)=(8,7,0)` のような有効な no-op 形状を誤って拒否しない
    /// 契約は、実機依存の統合テスト
    /// `tests/gemm_mma.rs::mma_f16_accepts_noop_shape_with_misaligned_n_when_k_is_zero`
    /// （`#[ignore]`）で確認する。
    #[test]
    fn validate_mma_alignment_rejects_misaligned_n_independent_of_noop_shape() {
        assert!(validate_mma_alignment(7, 0).is_err());
    }

    /// `#define STAGES <kernels_mma::MMA_STAGES>` 行のみを `stages` へ
    /// 書き換えたソースを NVRTC コンパイル・実行する（#492 §5-5 の
    /// 実機必須テスト専用ヘルパー。`kernels_mma.rs::tests::
    /// mma_f16_source_with_stages` と同じ置換方針だが、こちらは
    /// NVRTC コンパイル・カーネル起動まで踏み込む点が異なる）。
    ///
    /// `CudaMmaGemm::new`/`run_f16` を再利用しない理由: それらは常に
    /// `kernels_mma::mma_f16_source()`（`STAGES=3` 固定の文字列）をコンパイル
    /// する ため、段数を差し替えた変種を実行するには本関数のように NVRTC
    /// コンパイル・モジュールロード・起動を直接組み立てる必要がある。
    /// 形状検証（`validate_gemm_dims`・[`validate_mma_alignment`]・
    /// [`validate_mma_grid_bounds`]）・グリッド構築（[`mma_launch_config`]）・
    /// SAFETY 根拠は `launch_f16` と同一（段数はブロックタイル形状・
    /// grid/block 次元に影響しないため）。
    fn run_f16_with_stages(
        device: &CudaDevice,
        stages: u32,
        a: &[f16],
        b: &[f16],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f16>, CudaError> {
        let base_src = kernels_mma::mma_f16_source();
        let from = format!("#define STAGES {}\n", kernels_mma::MMA_STAGES);
        let to = format!("#define STAGES {stages}\n");
        assert_eq!(
            base_src.matches(&from).count(),
            1,
            "kernels_mma::mma_f16_source() 中の `{from:?}` の出現数が 1 ではありません \
             （run_f16_with_stages の前提が崩れています）"
        );
        let src = base_src.replacen(&from, &to, 1);

        let ptx = compile_ptx(&src, device.arch())
            .expect("stage-swapped MMA_F16 source must compile via NVRTC on real hardware");
        let func = device
            .context()
            .load_module(ptx)
            .expect("stage-swapped module load must succeed")
            .load_function("gemm_mma_f16")
            .expect("gemm_mma_f16 must be present in the stage-swapped module");

        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_mma_alignment(n, k)?;
        validate_mma_grid_bounds(m)?;

        let stream = device.stream();
        let a_dev = stream.clone_htod(a)?;
        let b_dev = stream.clone_htod(b)?;
        let mut c_dev = stream.alloc_zeros::<f16>((m as usize) * (n as usize))?;

        let cfg = mma_launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `launch_f16` と同一の引数構成（a_dev/b_dev/c_dev + m/n/k）
        // であり、段数の違いはカーネル内部の共有メモリ・パイプライン深さ
        // のみに影響し、引数の型・個数・対応関係は変わらない。REQ-8 の
        // 手動境界チェックも段数非依存（本ファイル冒頭コメント・
        // `kernels_mma.rs` 参照）。
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&mut c_dev)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        // 同期点は readback ヘルパーへ集約（#1013）。
        crate::memory::readback(stream, &c_dev)
    }

    /// #492 受け入れ基準（段数可変化）の実機検証: `stages ∈ {2, 3, 4}` の
    /// 各カーネル変種が、小形状・タイル端形状・大形状の全てで**ビット
    /// 一致**の出力を返すことを確認する。段数（パイプライン深さ）は
    /// cp.async の同期タイミングのみを変え、mma/ldmatrix の実行順序・
    /// アキュムレート順序は変えないため（`kernels_mma.rs` の `MMA_STAGES`
    /// 定数直下のドキュメンテーションコメント「正しさ」参照）、
    /// tolerance を使わない bit 等値で主張できる
    /// （`.claude/rules/coding-rust.md` の「バックエンド間数値一致テストの
    /// 許容誤差を単独で緩和しない」契約に抵触しない。段数間比較は
    /// バックエンド間比較ではなく同一バックエンド内の実装詳細比較の
    /// ため、tolerance の対象外）。
    ///
    /// `#[ignore]`: 本セッション（本ファイル冒頭コメント「検証状態」）は
    /// NVRTC 非搭載のため実行できない。DGX Spark GB10 等の実機で
    /// `cargo test -p fandhe-ai-backend-cuda --lib -- --ignored` から実行する
    /// （`gemm.rs::tests::wmma_tf32_basic_kernel_parity_does_not_regress`
    /// と同じ実行方法）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn mma_f16_stage_count_does_not_change_bit_exact_output() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");

        // (m, n, k): 小形状（16x8x16。単一 mma タイル）・タイル端形状
        // （40x72x160。#494 時点の MMA_BM=64/MMA_BN=128/MMA_BK=32 の
        // 非整数倍）・
        // 大形状（256x256x4096。B-0/#491 parity 非後退契約の mma_f16 行と
        // 同一形状。docs/perf/cuda-parity-baseline.md 参照）を横断する
        // （#492 実装計画 §5-5）。
        let shapes: [(u32, u32, u32); 3] = [(16, 8, 16), (40, 72, 160), (256, 256, 4096)];
        let seed: u64 = 9999;

        for &(m, n, k) in &shapes {
            let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
            let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
            let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

            let mut outputs: Vec<(u32, Vec<f16>)> = Vec::new();
            for stages in [2u32, 3u32, 4u32] {
                let c =
                    run_f16_with_stages(&device, stages, &a, &b, m, n, k).unwrap_or_else(|err| {
                        panic!(
                            "stages={stages} run_f16_with_stages failed for shape \
                             (m={m}, n={n}, k={k}): {err}"
                        )
                    });
                outputs.push((stages, c));
            }

            let (base_stages, base_c) = &outputs[0];
            for (stages, c) in &outputs[1..] {
                assert_eq!(
                    c, base_c,
                    "shape (m={m}, n={n}, k={k}): stages={stages} の出力が \
                     stages={base_stages} と bit 一致しません（段数変更が \
                     mma/ldmatrix の実行順序に影響していないか確認すること）"
                );
            }
        }
    }

    /// イシュー #782（GB10 実機ゲート通過を根拠にサイズ条件付き swizzle
    /// 選択機構を本番既定コンストラクタへ結線）の契約ピン留め: 本番既定
    /// コンストラクタ [`CudaMmaGemm::new`] は、旧 `new_with_size_
    /// conditional_swizzle`（`internal-diagnostics` feature 限定・実機検証
    /// 専用入口。本 PR で `new` へ統合・廃止）が持っていた fail-soft 3
    /// 分岐（SM 数取得失敗／取得成功&コンパイル成功／取得成功&コンパイル
    /// 失敗）と同一の契約を持つことを検査する（構造体ドキュメンテーション
    /// コメント「mma_f16_swizzle」参照）。いずれの分岐でも `new` 全体が
    /// `Err` へ波及しないこと（swizzle は base カーネルの可用性とは独立な
    /// 性能最適化であるという fail-soft 方針。`new` doc comment 参照）を
    /// `swizzle_group_width()`／`swizzle_unavailable_reason()` の組み合わせ
    /// で直接 assert する。`internal-diagnostics` feature 非依存（`new`・
    /// `swizzle_group_width`／`swizzle_unavailable_reason` はどちらも常時
    /// 公開 API）で成立するテストのため feature ゲートしない。
    ///
    /// `#[ignore]`: `CudaDevice::new` が CUDA 実機を要求するため
    /// （本ファイル冒頭コメント「検証状態」）。DGX Spark GB10 等の実機で
    /// `cargo test -p fandhe-ai-backend-cuda --lib -- --ignored` から実行する。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn mma_f16_new_wires_size_conditional_swizzle_into_production_constructor() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let production = CudaMmaGemm::new(&device)
            .expect("CudaMmaGemm::new must succeed on ignored test runner");

        let expected_group_width_if_compile_succeeds =
            device.multiprocessor_count().map(|num_sms| {
                crate::swizzle::select_swizzle_group_width(
                    num_sms,
                    kernels_mma::MMA_BM,
                    kernels_mma::MMA_BN,
                )
            });

        match (
            device.multiprocessor_count(),
            production.swizzle_group_width(),
            production.swizzle_unavailable_reason(),
        ) {
            (None, actual_group_width, reason) => {
                // 分岐 (a): SM 数取得失敗。
                assert_eq!(
                    actual_group_width, None,
                    "分岐 (a)（SM 数取得失敗）では swizzle_group_width は None のはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (a)（SM 数取得失敗）では swizzle_unavailable_reason は None の \
                     はずです（コンパイル自体を試みていないため）"
                );
            }
            (Some(_), Some(actual_group_width), reason) => {
                // 分岐 (b): SM 数取得成功・コンパイル成功。
                assert_eq!(
                    Some(actual_group_width),
                    expected_group_width_if_compile_succeeds,
                    "分岐 (b)（SM 数取得成功・コンパイル成功）では swizzle_group_width が \
                     select_swizzle_group_width の動的選択幅と一致するはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (b)（コンパイル成功）では swizzle_unavailable_reason は None の \
                     はずです"
                );
            }
            (Some(_), None, reason) => {
                // 分岐 (c): SM 数取得成功・コンパイル失敗（fail-soft 縮退）。
                assert!(
                    reason.is_some(),
                    "分岐 (c)（SM 数取得成功・コンパイル失敗）では \
                     swizzle_unavailable_reason に失敗理由が記録されているはずです"
                );
            }
        }
    }

    /// 実機検証: [`CudaMmaGemm::new_with_swizzle`] が生成する各 `group_width` の変種が、swizzle 無適用の
    /// [`CudaMmaGemm::new_without_swizzle`]（base）と**ビット一致**の出力を返すことを確認する。
    /// [`CudaMmaGemm::new`]（本番既定）についても `should_launch_swizzle_kernel` の契約
    /// （`swizzle_group_width()` は SM 数実測に成功すれば `Some(_)`・閾値未満の形状は base・閾値以上は
    /// swizzle を選択）をピン留めする。
    ///
    /// swizzle はブロックの `(m_block, n_block)` 割り当てだけを変え、ブロック内部の計算順序は変えない
    /// （`kernels_mma.rs::mma_f16_source_with_swizzle` 参照）ため、
    /// `mma_f16_stage_count_does_not_change_bit_exact_output` と同じく tolerance を使わない bit 等値で
    /// 主張できる（同一バックエンド内の実装詳細比較で、`.claude/rules/coding-rust.md` の許容誤差契約の
    /// 対象外）。`group_width` は [`crate::swizzle::select_swizzle_group_width`] の動的選択結果に加え、
    /// 固定候補 `8`/`16` も検査する。
    ///
    /// `#[ignore]`: NVRTC 搭載の実機（DGX Spark GB10 等）で
    /// `cargo test -p fandhe-ai-backend-cuda --lib --features internal-diagnostics -- --ignored` から
    /// 実行する（`--features internal-diagnostics` を欠くと本テスト自体がコンパイルされず green と
    /// 誤認する）。[`CudaMmaGemm::new_with_swizzle`] と同じく `internal-diagnostics` feature
    /// （既定 off）でのみコンパイルされ、`Makefile` の `test` は `--all-features` のため有効。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn mma_f16_swizzle_variant_matches_base_bit_exact_output() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let base = CudaMmaGemm::new_without_swizzle(&device)
            .expect("base CudaMmaGemm::new_without_swizzle must succeed on ignored test runner");
        let production = CudaMmaGemm::new(&device)
            .expect("CudaMmaGemm::new must succeed on ignored test runner");

        // `new`（本番既定コンストラクタ）の fail-soft 3 分岐（3255823 で
        // 導入・イシュー #782 で `new` 自身へ統合）を、`swizzle_unavailable_
        // reason()`（doc comment「テストから参照できるようにする」の唯一の
        // 参照元）を使って明示的にピン留めする:
        //   (a) SM 数取得失敗                       → group_width=None・reason=None
        //   (b) SM 数取得成功 かつ 変種コンパイル成功 → group_width=Some(_)・reason=None
        //   (c) SM 数取得成功 かつ 変種コンパイル失敗 → group_width=None・reason=Some(_)
        // 旧テストは (a)/(b) のみを想定し
        // `production.swizzle_group_width() == expected_group_width`
        // （`expected_group_width` はコンパイル成否を考慮しない
        // `select_swizzle_group_width` の純計算）を assert していたため、
        // 実機で (c) が起きた場合に誤って失敗する契約になっていた
        // （Review 指摘）。
        let expected_group_width_if_compile_succeeds =
            device.multiprocessor_count().map(|num_sms| {
                crate::swizzle::select_swizzle_group_width(
                    num_sms,
                    kernels_mma::MMA_BM,
                    kernels_mma::MMA_BN,
                )
            });
        match (
            device.multiprocessor_count(),
            production.swizzle_group_width(),
            production.swizzle_unavailable_reason(),
        ) {
            (None, actual_group_width, reason) => {
                // 分岐 (a)
                assert_eq!(
                    actual_group_width, None,
                    "分岐 (a)（SM 数取得失敗）では swizzle_group_width は None のはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (a)（SM 数取得失敗）では swizzle_unavailable_reason は None の \
                     はずです（コンパイル自体を試みていないため）"
                );
            }
            (Some(_), Some(actual_group_width), reason) => {
                // 分岐 (b)
                assert_eq!(
                    Some(actual_group_width),
                    expected_group_width_if_compile_succeeds,
                    "分岐 (b)（SM 数取得成功・コンパイル成功）では swizzle_group_width が \
                     select_swizzle_group_width の動的選択幅と一致するはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (b)（コンパイル成功）では swizzle_unavailable_reason は None の \
                     はずです"
                );
            }
            (Some(_), None, reason) => {
                // 分岐 (c): 実機の NVRTC 状態次第で発生しうる縮退。
                // fail-soft 契約どおり Err へ波及していないこと・理由が
                // 記録されていることのみを検査する（コンパイル失敗の
                // 発生自体を本テストで強制はできないため）。
                assert!(
                    reason.is_some(),
                    "分岐 (c)（SM 数取得成功・コンパイル失敗）では \
                     swizzle_unavailable_reason に失敗理由が記録されているはずです"
                );
            }
        }

        let num_sms = device.multiprocessor_count().unwrap_or(1).max(1);
        let dynamic_group_width = crate::swizzle::select_swizzle_group_width(
            num_sms,
            kernels_mma::MMA_BM,
            kernels_mma::MMA_BN,
        );

        // (m, n, k): 小形状（16x8x16。単一 mma タイルで grid 1x1・remap は自明）・タイル端形状
        // （80x136x160。grid=(2, 2) で両軸に端数タイルを含み remap が非自明に効く）・
        // full_groups 分岐形状（1088x256x2048。`swizzled_block_idx`〈`swizzle.rs`〉は `num_m_blocks` を
        // `group_width` 単位でグルーピングし、`full_groups` と末尾の縮小 `remainder` の 2 分岐を持つ。
        // 1088=17*MMA_BM で num_m_blocks=17 となり、候補幅 8／16 のどちらでも両分岐を経由する）。
        // k=2048 は A/B 計測の k 値と揃える（4096 は bit 一致の確認には過大）。
        let shapes: [(u32, u32, u32); 3] = [(16, 8, 16), (80, 136, 160), (1088, 256, 2048)];
        let seed: u64 = 424_242;

        // group_width=8/16 は候補表（swizzle.rs::select_swizzle_group_width
        // の候補）そのもの。dynamic_group_width が候補と一致する場合は
        // 重複計測になるが、テストの単純さを優先し de-dup はしない。
        for group_width in [dynamic_group_width, 8, 16] {
            let variant =
                CudaMmaGemm::new_with_swizzle(&device, group_width).unwrap_or_else(|err| {
                    panic!("group_width={group_width}: new_with_swizzle failed: {err}")
                });

            for &(m, n, k) in &shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
                let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
                let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

                let base_c = base.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                    panic!("base run_f16 failed for shape (m={m}, n={n}, k={k}): {err}")
                });
                let variant_c = variant.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                    panic!(
                        "group_width={group_width} run_f16 failed for shape \
                         (m={m}, n={n}, k={k}): {err}"
                    )
                });

                assert_eq!(
                    variant_c, base_c,
                    "shape (m={m}, n={n}, k={k}) group_width={group_width}: swizzle \
                     変種の出力が base と bit 一致しません（remap がブロック内部の \
                     計算・アキュムレート順序に影響していないか確認すること）"
                );

                // production（CudaMmaGemm::new）が base と bit 一致する
                // ことを検査する（本テストの 3 形状はいずれも総ブロック
                // タイル数が `should_apply_swizzle` の閾値〈2048〉未満
                // ——16x8x16: 1・80x136x160: 2x2=4・1088x256x2048:
                // 17x2=34——のため常に base カーネルを選択する契約。
                // `swizzle_applies` の閾値未満側の分岐を検証する）。
                if group_width == dynamic_group_width {
                    assert!(
                        !production.swizzle_applies(m, n, k),
                        "shape (m={m}, n={n}, k={k}): 総ブロックタイル数が \
                         閾値未満のため swizzle_applies は false のはずです"
                    );
                    let production_c = production.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                        panic!(
                            "CudaMmaGemm::new (production) run_f16 failed \
                             for shape (m={m}, n={n}, k={k}): {err}"
                        )
                    });
                    assert_eq!(
                        production_c, base_c,
                        "shape (m={m}, n={n}, k={k}): CudaMmaGemm::new（本番既定 \
                         コンストラクタ）の出力が base と bit 一致しません"
                    );
                }
            }
        }

        // 閾値以上（総ブロックタイル数 >= 2048 かつ M/N/K いずれも実測承認点 M=N=K=4096 相当以上）の
        // 形状で production（CudaMmaGemm::new）が実際に swizzle 変種へディスパッチすることを、K ガードを
        // 含めて下記 2 段に分けて検証する。m=n=4096 で num_m_blocks=4096.div_ceil(MMA_BM=64)=64・
        // num_n_blocks=4096.div_ceil(MMA_BN=128)=32 → 総タイル数 64*32=2048
        // （`SWIZZLE_APPLY_TILE_COUNT_THRESHOLD` ちょうど）。`production.swizzle_group_width()` が `Some`
        // （fail-soft 分岐 (b)：SM 数取得成功・変種コンパイル成功）の場合のみ `mma_f16_swizzle` が使え
        // 本チェックが意味を持つため、それ以外（分岐 (a)/(c)）はスキップする。
        if production.swizzle_group_width().is_some() {
            let (m, n) = (4096u32, 4096u32);

            // 段 1: dispatch 判定（K ガード込み）そのものの検証。
            // `swizzle_applies` はブロックタイル数・K の純粋な比較のみで
            // カーネル起動を伴わないため安価に検査できる（境界値の網羅は
            // `swizzle.rs::should_apply_swizzle` のホスト側ユニットテストが
            // 担うため、ここでは production 経由でその判定へ正しく到達する
            // ことのみ確認する）。
            //
            // K が実測承認点（`SWIZZLE_APPLY_MIN_K`）以上の場合のみ適用。
            assert!(
                production.swizzle_applies(m, n, crate::swizzle::SWIZZLE_APPLY_MIN_K),
                "shape (m={m}, n={n}, k={}): 総ブロックタイル数・K いずれも \
                 閾値以上のため swizzle_applies は true のはずです",
                crate::swizzle::SWIZZLE_APPLY_MIN_K
            );
            // K が実測承認点未満（旧テストが bit 一致検証に使っていた
            // 省メモリ用 k=32 を含む）では、M/N 軸が閾値以上でも K ガードに
            // より未適用へ縮退することを検査する（本 PR の主眼である K
            // ガード追加の直接的な回帰検知）。
            assert!(
                !production.swizzle_applies(m, n, 32),
                "shape (m={m}, n={n}, k=32): K が SWIZZLE_APPLY_MIN_K 未満のため \
                 swizzle_applies は false のはずです（PR #784 codex-review \
                 追加指摘の是正）"
            );

            // 段 2: swizzle 変種カーネル自体（M=N=4096 スケールでの remap）が base と bit 一致する
            // ことの実機検証。K を 4096 まで膨らませると計算量が過大なため、production の dispatch
            // 判定は経由せず、強制適用の診断入口（`new_with_swizzle`）で省メモリ用の k=32 を保つ
            // （production はこの k=32 では base を選ぶ契約）。
            //
            // **同一ソース契約**: この結果が production（`new`）の swizzle 分岐にも転用できる根拠は、
            // `new` が `mma_f16_swizzle` に保持するソースと `new_with_swizzle(group_width)` のソースが
            // 同一の生成関数 `kernels_mma::mma_f16_source_with_swizzle(group_width)` の結果で、生成に
            // SM 数以外の実行時状態が関与しない点にある。`production.swizzle_group_width()` が `Some` の
            // 分岐では、`new` が選んだ幅と `dynamic_group_width` の一致を pin テスト
            // （`mma_f16_new_wires_size_conditional_swizzle_into_production_constructor`）が検証済み。
            let (m, n, k) = (4096u32, 4096u32, 32u32);
            let forced_variant = CudaMmaGemm::new_with_swizzle(&device, dynamic_group_width)
                .unwrap_or_else(|err| {
                    panic!("group_width={dynamic_group_width}: new_with_swizzle failed: {err}")
                });

            let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
            let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
            let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

            let base_c = base.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                panic!("base run_f16 failed for shape (m={m}, n={n}, k={k}): {err}")
            });
            let forced_variant_c = forced_variant
                .run_f16(&a, &b, m, n, k)
                .unwrap_or_else(|err| {
                    panic!(
                        "group_width={dynamic_group_width} run_f16 failed for \
                     shape (m={m}, n={n}, k={k}): {err}"
                    )
                });
            assert_eq!(
                forced_variant_c, base_c,
                "shape (m={m}, n={n}, k={k}): M=N=4096 スケールで強制適用した \
                 swizzle 変種の出力が base と bit 一致しません（remap ロジック \
                 の正しさを production の dispatch 判定とは独立に確認する）"
            );

            // 段 3: 段 1（dispatch 判定のみ）・段 2（強制適用ハンドル・k=32）は、`production`
            // （`CudaMmaGemm::new` 経由）自身が swizzle カーネルを実際に起動する経路を検証していない。
            // `should_apply_swizzle` の全ガード（タイル数閾値・K 閾値・M=N 正方形制約）を満たす
            // m=n=k=4096 で `production.run_f16` を実行し、swizzle へ分岐した結果が base と bit 一致する
            // ことを検証する。`swizzle_applies` の assert が実ディスパッチの根拠になるのは、
            // `run_f16` が `k` をそのまま `launch_f16` へ渡し、`launch_f16` が
            // `should_launch_swizzle_kernel(m, n, k)` を条件式に直接使い、
            // `swizzle_applies` がそれを呼ぶだけの薄いラッパーで単一の真実源を共有するため。
            // 4096^3 は計算量が大きいので反復は 1 回、入力は決定的シードで生成する（f16 32MiB x3）。
            let (m, n, k) = (4096u32, 4096u32, 4096u32);
            assert!(
                production.swizzle_applies(m, n, k),
                "shape (m={m}, n={n}, k={k}): 本段の前提（swizzle 実ディスパッチ \
                 の検証）が成立するには swizzle_applies が true である必要が \
                 あります"
            );

            let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
            let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
            let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

            let base_c = base.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                panic!("base run_f16 failed for shape (m={m}, n={n}, k={k}): {err}")
            });
            let production_c = production.run_f16(&a, &b, m, n, k).unwrap_or_else(|err| {
                panic!(
                    "CudaMmaGemm::new (production) run_f16 failed for full-scale \
                     shape (m={m}, n={n}, k={k}): {err}"
                )
            });
            assert_eq!(
                production_c, base_c,
                "shape (m={m}, n={n}, k={k}): swizzle が実際に適用される本番 \
                 ディスパッチ（CudaMmaGemm::new・run_f16）の出力が base と \
                 bit 一致しません（PR #784 codex-review P1 是正: 本番ハンドル \
                 が適用形状で実際に swizzle カーネルを起動した結果を検証する）"
            );
        }
    }

    /// C-8（#521）受け入れ基準「B-1（#492）可変化カーネルとの接続実証」の実機検証:
    /// 実デバイスの SMEM 予算から `gemm_auto::derive_stages_for_device` で導出した段数を
    /// `run_f16_with_stages` に渡して実行し、既定の `MMA_STAGES=3` 構成と bit 一致することを確認する。
    /// `mma_f16_stage_count_does_not_change_bit_exact_output` が固定リテラルの段数を横断するのに対し、
    /// 本テストは**導出ロジックが返した値**をカーネル起動へ結線できることを検証する。
    ///
    /// `#[ignore]`: NVRTC 搭載の実機（DGX Spark GB10 等）で
    /// `cargo test -p fandhe-ai-backend-cuda --lib -- --ignored` から実行する。
    ///
    /// 現行タイル構成（`MMA_BM=64`/`MMA_BN=128`/`MMA_BK=32`・f16）の導出段数 4 は静的 SMEM 予算
    /// 49,152 バイトを使い切る（余裕ゼロ。`docs/perf/sm121-device-attributes.md` の検算参照）。
    /// ドライバが per-block の予約領域（同ドキュメントの `RESERVED_SHARED_MEMORY_PER_BLOCK`）を上乗せして
    /// コンパイル・起動エラーになる場合は、`derive_stages_for_device`／`derive_pipeline_stages` の結線では
    /// なく予算値（クランプ上限 49,152）自体を先に疑うこと。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn mma_f16_derived_stage_count_matches_default_stage_count_bit_exact() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");

        let block_m = std::num::NonZeroU32::new(kernels_mma::MMA_BM)
            .expect("kernels_mma::MMA_BM must be non-zero");
        let block_n = std::num::NonZeroU32::new(kernels_mma::MMA_BN)
            .expect("kernels_mma::MMA_BN must be non-zero");
        let block_k = std::num::NonZeroU32::new(kernels_mma::MMA_BK)
            .expect("kernels_mma::MMA_BK must be non-zero");
        let derived_stages = crate::gemm_auto::derive_stages_for_device(
            &device,
            block_m,
            block_n,
            block_k,
            fandhe_ai_tensor_core::dispatch::DType::F16,
        )
        .expect("derive_stages_for_device must succeed for the current tile configuration");

        let (m, n, k) = (256u32, 256u32, 4096u32);
        let seed: u64 = 9999;
        let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
        let a: Vec<f16> = rng.fill_vec_f16((m as usize) * (k as usize));
        let b: Vec<f16> = rng.fill_vec_f16((k as usize) * (n as usize));

        let derived_c = run_f16_with_stages(&device, derived_stages.get(), &a, &b, m, n, k)
            .expect("derived stage count must compile and execute");
        let default_c = run_f16_with_stages(&device, kernels_mma::MMA_STAGES, &a, &b, m, n, k)
            .expect("MMA_STAGES-default kernel must compile and execute");

        assert_eq!(
            derived_c,
            default_c,
            "derived stage count {} の出力が既定 MMA_STAGES={} と \
             bit 一致しません（段数導出値とカーネル起動の結線に問題がないか \
             確認すること）",
            derived_stages,
            kernels_mma::MMA_STAGES
        );
    }
}
