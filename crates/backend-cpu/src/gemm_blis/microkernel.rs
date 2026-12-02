//! マイクロカーネル契約と ISA ごとの実装への配線。
//!
//! [`super`] の 5-loop ドライバから呼ばれる。契約は共通: packed A（`ap`、`MR * kc_len`、p-major）・packed B
//! （`bp`、`kc_len * NR`、p-major）から MR×NR の C タイル（`c_tile`、row-major・ld=NR）へ `kc_len` ぶんの寄与を
//! p 昇順の `mul_add`（SIMD は FMA）で加算する。C の現在値ロード・書き戻しは呼び出し元（ドライバ）の責務。
//!
//! ## ISA 選択（実行時ディスパッチ）
//!
//! コンパイル時 cfg のみで ISA を固定すると、x86_64 の既定ビルドで AVX2/AVX-512 を持つ CPU でも
//! スカラーへ落ち REQ-8 の CPU 性能下限（対 PyTorch CPU 比 20%）を妨げる。faer の `pulp` 方式
//! （検出済みトークン型による dispatch）を依存追加なしで自前実装し、[`Isa::detect`] の実行時 CPU 機能検出で選ぶ:
//! aarch64 は NEON が baseline のため無条件で `neon`、x86_64 は `avx512f` → `avx2`＋`fma` → 非対応の順に
//! 検出して `Avx512Kernel` / `Avx2Kernel` / [`ScalarKernel`] を選び、その他 arch は常に [`ScalarKernel`]。
//!
//! ### 健全性契約・公開 API
//!
//! - `Avx2Kernel`／`Avx512Kernel` は `try_new`（検出成功時のみ `Some`）が唯一の生成経路。トークンの存在が
//!   「実行 CPU が当該 ISA をサポートする」証明となり、[`Microkernel::run`] 内の `unsafe { kernel_unchecked(...) }`
//!   の SAFETY 根拠になる。環境変数等による dispatch 上書きは設けない（外部入力が `unsafe` カーネル選択を
//!   制御できると SIGILL・未定義動作の攻撃面になる。OWASP A03・`.claude/rules/security.md`）。
//! - 公開の `pub use {neon,avx2,scalar}::{MR, NR, kernel}`（コンパイル時 cfg 選択）は既存呼び出し元互換で残すが、
//!   [`super::gemm_blis`]／[`super::gemm_blis_parallel`] の駆動経路は [`Isa::detect`] 経由で、この経路は使わない。
//! - `avx2`／`avx512` は `cfg(target_arch = "x86_64")` のみでコンパイルし `target_feature` ではゲートしない
//!   （ゲートすると既定ビルドで本体がコンパイルされず、実行時検出ガード付きの直接検証ができない）。
//!   `avx512` のみ `avx512_stable` cfg（`build.rs` が AVX-512F の probe をコンパイルして発行）でもゲートする。

pub mod scalar;

#[cfg(target_arch = "aarch64")]
pub mod neon;

// イシュー #1587: Arm SME（Scalable Matrix Extension）`fmopa` マイクロ
// カーネル。NEON と同じく `cfg(target_arch = "aarch64")` 限定だが、NEON
// と異なり実行時検出（[`SmeKernel::try_new`]）を経由しなければ安全に
// 呼べない（`avx2`／`avx512` と同型の「検出済みトークンのみ構築可能」
// パターン。本モジュール doc 冒頭参照）。
#[cfg(target_arch = "aarch64")]
pub mod sme;
// m=64 専用 4 タイル SME カーネル（#3235。既定 OFF ゲートの先で `SmeKernel::run_thin_m64_block` から呼ぶ）。
#[cfg(target_arch = "aarch64")]
pub mod sme_thin_m64;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(all(target_arch = "x86_64", avx512_stable))]
pub mod avx512;

use std::fmt;
use std::sync::OnceLock;

/// `check_c_tile_bounds` が検出する `ldc`／`c` 長の契約違反を表す型付きエラー。
///
/// [`Microkernel::run_with_ldc`] 既定実装・各 ISA の `kernel_with_ldc`／`kernel_unchecked_with_ldc` 入口は
/// 外部の `Microkernel` 実装からも到達可能な**公開**入口のため、契約違反は panic ではなく `Result::Err` として
/// 公開入口まで伝播させる（AGENTS.md「本番経路の panic 禁止」・`.claude/rules/coding-rust.md`）。
/// 検査ロジック自体は REQ-8 境界検査規約に基づく呼び出し元契約違反の早期検出。
///
/// `#[non_exhaustive]` を付与するのは、バリアント追加（[`NonPositiveNr`](Self::NonPositiveNr) 等）が
/// 既存の外部利用者の網羅的 `match` を静かに壊さないため（`GemmError`〈`mod.rs`〉と同じ方針）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileBoundsError {
    /// `ldc` が `NR` 未満。
    LdcTooSmall {
        /// 呼び出し元が渡した `ldc`。
        ldc: usize,
        /// マイクロカーネルタイルの列数（[`Microkernel::NR`]）。
        nr: usize,
    },
    /// `MR` が 0、または `(MR-1)*ldc` がオーバーフローする（[`Microkernel::MR`]
    /// の「1 以上」契約違反を含む）。
    NonPositiveMrOrOverflow {
        /// マイクロカーネルタイルの行数（[`Microkernel::MR`]）。
        mr: usize,
        /// 呼び出し元が渡した `ldc`。
        ldc: usize,
    },
    /// `c` の長さが必要長（`(MR-1)*ldc+NR`）未満。
    CBufferTooSmall {
        /// `(MR-1)*ldc+NR` で求まる必要長。
        required: usize,
        /// 呼び出し元が渡した `c` の実際の長さ。
        actual: usize,
    },
    /// `NR` が 0（[`Microkernel::NR`] の「1 以上」契約違反）。
    ///
    /// `nr == 0` では `ldc < nr` 判定が恒偽（`usize` は負にならない）で、`required = (mr-1)*ldc+nr` も
    /// そのまま許容するため、`MR=1, NR=0, ldc=0, c=[]` が検査を素通りして `Self::run` へ到達しうる
    /// （REQ-8 境界検査規約違反）。本バリアントで `NR == 0` を明示的に拒否する。
    NonPositiveNr {
        /// 呼び出し元が渡した `nr`（常に 0）。
        nr: usize,
    },
    /// `ap`／`bp`（packed A／B パネル）の長さが `MR * kc_len`／`kc_len * NR` と一致しない、
    /// またはその積が `usize` でオーバーフローする（`check_panel_lengths` 参照）。
    /// 素朴な乗算は release でラップして短い `ap`／`bp` を境界検査に素通りさせ、後続の `unsafe`
    /// SIMD ロードを未定義動作へ導きうるため、`checked_mul` で判定しオーバーフロー自体も不一致として扱う。
    PanelLengthMismatch {
        /// 検証対象のパネル種別（`"ap"` または `"bp"`）。
        panel: &'static str,
        /// 呼び出し元が渡した実際の長さ。
        actual: usize,
    },
}

impl fmt::Display for TileBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LdcTooSmall { ldc, nr } => {
                write!(f, "ldc must be at least NR (ldc={ldc}, NR={nr})")
            }
            Self::NonPositiveMrOrOverflow { mr, ldc } => write!(
                f,
                "MR must be positive, or ldc*MR overflow (MR={mr}, ldc={ldc})"
            ),
            Self::CBufferTooSmall { required, actual } => write!(
                f,
                "C tile buffer too small for MR*ldc access pattern (required={required}, actual={actual})"
            ),
            Self::NonPositiveNr { nr } => write!(f, "NR must be positive (NR={nr})"),
            Self::PanelLengthMismatch { panel, actual } => write!(
                f,
                "packed {panel} panel length mismatch (or overflow computing the expected length): actual={actual}"
            ),
        }
    }
}

impl std::error::Error for TileBoundsError {}

/// `actual == factor_a * factor_b` を `checked_mul` で判定する。
///
/// 各 ISA の `kernel`／`kernel_unchecked`／`kernel_with_ldc`／`kernel_unchecked_with_ldc` は入口で
/// `ap.len() == MR * kc_len`・`bp.len() == kc_len * NR` を検証するが、`kc_len` は呼び出し元
/// （5-loop ドライバ）が渡す任意の `usize` でありうる。素朴な乗算は release（`overflow-checks` 無効）で
/// ラップし、極端に大きい `kc_len` と短い `ap`／`bp` が偶然一致して検査を素通りしうる。
/// その状態で `compute` 内の `unsafe` SIMD ロード（範囲チェックを経ない生ポインタ読み出し）へ進むと
/// 未定義動作になるため、全 ISA 共通の本関数へ集約し、オーバーフロー自体を「不一致」として扱う。
pub(crate) fn panel_len_matches(actual: usize, factor_a: usize, factor_b: usize) -> bool {
    factor_a.checked_mul(factor_b) == Some(actual)
}

/// `ap`／`bp` の長さ契約（[`panel_len_matches`]）を検査し、違反時は
/// [`TileBoundsError::PanelLengthMismatch`] を返す。
///
/// 各 ISA の `kernel_with_ldc`／`kernel_unchecked_with_ldc`（`Result` を返す公開入口）が
/// [`check_c_tile_bounds`] の直前に呼ぶ。`()` を返す必須シグネチャの後方互換ラッパー
/// （`scalar`／`neon`／`avx2`／`avx512` 各 ISA の `kernel`／`kernel_unchecked`／`kernel_12x8`）は
/// `Result` を返せないため、[`panel_len_matches`] を直接使う `assert!` のまま維持する
/// （`assert!` は release でも有効で、オーバーフロー起因の検査素通りは起きない）。
///
/// **例外**: `sme::kernel_unchecked` は内部で `sme::kernel_unchecked_with_ldc`（`Result` を返す）へ
/// `ldc = NR` で委譲するため、本関数を経由して `Result<(), TileBoundsError>` を返す（`assert!` を持たない）。
/// [`Microkernel::run`] とは別の `pub unsafe fn`（外部から直接呼びうる公開入口）で、`SmeKernel::run` 側は
/// 呼び出し元契約により実際には到達しない `Err` 分岐として戻り値を明示的に破棄する。
pub(crate) fn check_panel_lengths(
    mr: usize,
    nr: usize,
    kc_len: usize,
    ap_len: usize,
    bp_len: usize,
) -> Result<(), TileBoundsError> {
    if !panel_len_matches(ap_len, mr, kc_len) {
        return Err(TileBoundsError::PanelLengthMismatch {
            panel: "ap",
            actual: ap_len,
        });
    }
    if !panel_len_matches(bp_len, kc_len, nr) {
        return Err(TileBoundsError::PanelLengthMismatch {
            panel: "bp",
            actual: bp_len,
        });
    }
    Ok(())
}

/// `ldc`／`c` 長の契約検査（scalar・neon・avx2・avx512 の各 ISA 実装間で重複していたロジックを集約）。
///
/// `mr == 0`・`ldc < NR`・`(MR-1)*ldc+NR` のオーバーフロー・`c` の長さ不足のいずれかであれば
/// [`TileBoundsError`] を返す（呼び出し元契約違反を早期検出する REQ-8 境界検査規約に基づく検証で、
/// 実行時外部入力の検証ではない。各 ISA の `kernel_with_ldc`／`kernel_unchecked_with_ldc` 入口から呼ばれる）。
///
/// - `mr > 0`: [`Microkernel::MR`] は 1 以上が契約。`mr - 1` の減算が境界検査より先に起きると、
///   debug では減算オーバーフローで panic、release ではラップして偶発的な結果になるため、
///   `mr.checked_sub(1)` を計算チェーンに含め、`mr == 0` を [`TileBoundsError::NonPositiveMrOrOverflow`] で返す。
/// - `nr > 0`: `nr == 0` では `ldc < nr` が `usize` の性質上恒偽になり素通りする
///   （例: `mr=1, nr=0, ldc=0, c_len=0` が `required=0` で `Ok(())` になる）。
///   [`Microkernel::NR`] の「1 以上」契約違反をここで [`TileBoundsError::NonPositiveNr`] として返す。
pub(crate) fn check_c_tile_bounds(
    mr: usize,
    nr: usize,
    ldc: usize,
    c_len: usize,
) -> Result<(), TileBoundsError> {
    if nr == 0 {
        return Err(TileBoundsError::NonPositiveNr { nr });
    }
    if ldc < nr {
        return Err(TileBoundsError::LdcTooSmall { ldc, nr });
    }
    match mr
        .checked_sub(1)
        .and_then(|mr_minus_1| mr_minus_1.checked_mul(ldc))
        .and_then(|v| v.checked_add(nr))
    {
        Some(required) if c_len >= required => Ok(()),
        Some(required) => Err(TileBoundsError::CBufferTooSmall {
            required,
            actual: c_len,
        }),
        None => Err(TileBoundsError::NonPositiveMrOrOverflow { mr, ldc }),
    }
}

/// thin SME カーネル（`sme_thin_m64`）が asm へ渡すバイト単位のストライド（検査済み）。
///
/// [`check_thin_m64_bounds`] だけが生成する。`b_stride`／`ldc` を `size_of::<f32>()` 倍した値を
/// `checked_mul` で作るため、asm のオペランドに未検査の乗算結果が渡らない（イシュー #4279）。
#[cfg(any(target_arch = "aarch64", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThinM64StrideBytes {
    /// `b_stride * 4`（bp の行間隔。バイト）。
    pub(crate) b_stride: usize,
    /// `ldc * 4`（C の行間隔。バイト）。
    pub(crate) ldc: usize,
}

/// thin SME カーネル（m=64 専用）の長さ・ストライド検査と、バイト換算ストライドの生成（REQ-8）。
///
/// `sme_thin_m64::check_bounds` から呼ばれる。検査本体を arch 非依存のここへ置くのは、x86_64 の CI
/// でも境界値テストを実行するため（`sme_thin_m64` は `cfg(target_arch = "aarch64")` 限定）。
/// 本番では aarch64 だけが使うので `cfg(any(target_arch = "aarch64", test))` で dead_code を避ける。
///
/// `b_stride` のバイト換算は `k` に関係なく asm のオペランドとして渡るため、`k > 0` の長さ検査の
/// 外で無条件に `checked_mul` する（`k` が 0 か 1 だと `(k-1)*b_stride` の検査が上限を課さない）。
/// 桁あふれは既存の積オーバーフローと同じ [`TileBoundsError::PanelLengthMismatch`]（`bp`）で返す。
#[cfg(any(target_arch = "aarch64", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_thin_m64_bounds(
    m: usize,
    nr: usize,
    ap_len: usize,
    bp_len: usize,
    b_stride: usize,
    c_len: usize,
    ldc: usize,
    k: usize,
) -> Result<ThinM64StrideBytes, TileBoundsError> {
    match m.checked_mul(k) {
        Some(expected) if expected == ap_len => {}
        _ => {
            return Err(TileBoundsError::PanelLengthMismatch {
                panel: "ap",
                actual: ap_len,
            });
        }
    }
    if b_stride < nr {
        return Err(TileBoundsError::LdcTooSmall { ldc: b_stride, nr });
    }
    let Some(b_stride_bytes) = b_stride.checked_mul(size_of::<f32>()) else {
        return Err(TileBoundsError::PanelLengthMismatch {
            panel: "bp",
            actual: bp_len,
        });
    };
    if k > 0 {
        let need = (k - 1)
            .checked_mul(b_stride)
            .and_then(|v| v.checked_add(nr));
        match need {
            Some(need) if bp_len >= need => {}
            _ => {
                return Err(TileBoundsError::PanelLengthMismatch {
                    panel: "bp",
                    actual: bp_len,
                });
            }
        }
    }
    check_c_tile_bounds(m, nr, ldc, c_len)?;
    let Some(ldc_bytes) = ldc.checked_mul(size_of::<f32>()) else {
        return Err(TileBoundsError::NonPositiveMrOrOverflow { mr: m, ldc });
    };
    Ok(ThinM64StrideBytes {
        b_stride: b_stride_bytes,
        ldc: ldc_bytes,
    })
}

// デフォルト経路の選択（コンパイル時 cfg。公開 API 非破壊のため残すが、
// [`gemm_blis`]／[`gemm_blis_parallel`] の駆動経路は本モジュールの
// 実行時ディスパッチへ切り替わっている。モジュールドキュメント参照）。

#[cfg(target_arch = "aarch64")]
pub use neon::{MR, NR, kernel};

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
pub use avx2::{MR, NR, kernel};

#[cfg(not(any(
    target_arch = "aarch64",
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )
)))]
pub use scalar::{MR, NR, kernel};

/// 実行時 ISA ディスパッチが選択可能なマイクロカーネルの共通契約。
///
/// `super::gemm_blis_region` はこの trait をジェネリック境界に取り、
/// `K::MR`／`K::NR` でタイル形状を、[`Microkernel::run`] で累積計算を
/// 行う。各実装（[`ScalarKernel`]／`NeonKernel`／`Avx2Kernel`／
/// `Avx512Kernel`）は `Copy + Sync` な ZST（サイズ 0 の型）であり、
/// rayon のクロージャへそのまま値渡しできる。
pub trait Microkernel: Copy + Sync {
    /// マイクロカーネルタイルの行数。**契約: 1 以上でなければならない**
    /// （`MR == 0` は `check_c_tile_bounds` の `mr.checked_sub(1)` 経由で
    /// [`TileBoundsError::NonPositiveMrOrOverflow`] を返すが、`0` を許容する設計ではない。
    /// 実装がこの契約を破ると [`Microkernel::run_with_ldc`] 既定実装・各 ISA の
    /// `kernel`／`kernel_unchecked` は正しい結果を返さない）。
    const MR: usize;
    /// マイクロカーネルタイルの列数。**契約: 1 以上でなければならない**（[`Self::MR`] 同様。
    /// `NR == 0` は `check_c_tile_bounds` が `nr == 0` を明示的に検出して
    /// [`TileBoundsError::NonPositiveNr`] を返す。`usize` では `ldc < nr` 判定が `nr == 0` で恒偽になり
    /// 後続の算術検査も素通りするため、明示検査で担保する）。
    const NR: usize;

    /// `ap`（packed A）・`bp`（packed B）から `c_tile`（MR×NR、row-major・ld=NR）へ `kc_len` ぶんの
    /// 寄与を加算する。安全な呼び出し専用の入口で、内部の `unsafe`（intrinsics 呼び出し）は
    /// トークンの生成経路（検出済みの場合のみ構築可能）によって健全性が保証される。
    ///
    /// ## 公開 API 非破壊
    ///
    /// 本メソッドは**必須メソッド（デフォルト実装なし）として維持**し、`ldc` 拡張は
    /// [`Self::run_with_ldc`] 側にのみデフォルト実装を持たせる非対称な形にしている。
    /// 本メソッドへデフォルト実装を与えて `run_with_ldc` を必須にすると、`run` のみを実装する
    /// クレート外部の `Microkernel` 実装が `E0046` でコンパイル不能になる破壊的変更になるため。
    /// 既存の外部実装は無変更でコンパイルでき、`run_with_ldc` のデフォルト実装が `run` へ
    /// フォールバックする（[`Self::run_with_ldc`] 参照）。組み込み実装（[`ScalarKernel`] 等）は
    /// `run` を `run_with_ldc(..., Self::NR, ...)` への委譲として与え、`run_with_ldc` 自体は
    /// ISA ごとの直接 C 経路（#557）を実装する。
    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize);

    /// `ldc` 契約版（完全タイルの C 直接ロード/ストア。#557）。`c` は要素 `c[i * ldc + j]`
    /// （`i in 0..MR`・`j in 0..NR`）のみを読み書きする。呼び出し元（`super::gemm_blis_region`）は、
    /// 完全タイル（`mr_eff == MR && nr_eff == NR`）では C の実バッファのサブスライスを `ldc = n` で直接渡し、
    /// 端タイルでは `MAX_TILE` スタックバッファの先頭 `MR*NR` 要素を `ldc = NR` で渡す。
    ///
    /// ## デフォルト実装（公開 API 非破壊）
    ///
    /// 必須にすると [`Self::run`] のみを実装する既存の外部実装を壊すため、デフォルト実装を持たせる:
    ///
    /// - `ldc == Self::NR`（密パッキング契約）: 追加コピーなしで [`Self::run`] へ委譲する
    /// - `ldc != Self::NR`: ヒープ確保した `MR*NR` のスクラッチタイルへ `c` を `ldc` ストライドで
    ///   ギャザーし、[`Self::run`] を呼んだ後 `c` へスキャッタし直す（正しさ優先のフォールバック）。
    ///   組み込みカーネル（[`ScalarKernel`]／`NeonKernel`／`Avx2Kernel`／`Avx512Kernel`）は
    ///   本メソッドを直接オーバーライドしており、本番の駆動経路はこの経路を通らない
    ///
    /// ## 型付きエラー
    ///
    /// 契約検査（`check_c_tile_bounds`）は外部実装からも到達可能な**公開**入口のため、検出結果は
    /// panic ではなく `Result::Err(TileBoundsError)` で返す（AGENTS.md「本番経路の panic 禁止」）。
    /// [`Self::run`] は `ldc == Self::NR` でのみ呼ばれ境界検査を経ない。`ap`／`bp` の長さ・オーバーフローも
    /// `check_panel_lengths`（`PanelLengthMismatch`）で併せて検査する。
    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        check_panel_lengths(Self::MR, Self::NR, kc_len, ap.len(), bp.len())?;
        // `ldc == Self::NR` の高速経路も含め、[`Self::run`] へ委譲する前に必ず
        // [`check_c_tile_bounds`] を通す（短い `c` や `Self::MR == 0` を渡す外部 `Microkernel` 実装が
        // `Err(TileBoundsError)` を得られず、`run` 内部の添字アクセスで panic しないように。
        // REQ-8 境界検査契約・AGENTS.md「本番経路の panic 禁止」）。
        check_c_tile_bounds(Self::MR, Self::NR, ldc, c.len())?;
        if ldc == Self::NR {
            // `check_c_tile_bounds` は密パッキング（`ldc == Self::NR`）でも `c.len() >= MR * NR` しか
            // 要求しないため、`c` は検証済みタイル範囲より長いことがある。`Self::run` の契約は
            // 「ちょうど `MR * NR` の密な `c_tile`」で、外部実装が長さの完全一致を検査していると
            // 余剰領域を含む `c` を渡した場合に panic しうる（本番経路 panic 禁止。AGENTS.md）。
            // 検証済みの先頭 `MR * NR` 要素だけを切り出して渡す。
            self.run(ap, bp, &mut c[..Self::MR * Self::NR], kc_len);
            return Ok(());
        }
        let mut tile = vec![0.0f32; Self::MR * Self::NR];
        for i in 0..Self::MR {
            tile[i * Self::NR..(i + 1) * Self::NR].copy_from_slice(&c[i * ldc..i * ldc + Self::NR]);
        }
        self.run(ap, bp, &mut tile, kc_len);
        for i in 0..Self::MR {
            c[i * ldc..i * ldc + Self::NR].copy_from_slice(&tile[i * Self::NR..(i + 1) * Self::NR]);
        }
        Ok(())
    }
}

/// 全 arch 共通のスカラーフォールバックトークン。検出不要のため
/// `ScalarKernel` は常に構築可能（`Default` 相当の unit struct）。
#[derive(Clone, Copy)]
pub struct ScalarKernel;

impl Microkernel for ScalarKernel {
    const MR: usize = scalar::MR;
    const NR: usize = scalar::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // `run` は返り値を持たない必須メソッド（公開 API 非破壊のため）で、境界検査違反を型付き
        // エラーとして返せない。[`Self::run_with_ldc`] へは委譲せず、`ldc = Self::NR` 契約の
        // [`scalar::kernel`] へ直接委譲する（`Result` を `panic!` へ変換する経路を持たない。
        // `scalar::kernel` は通常のスライス添字アクセスで完結し、契約違反時は言語組み込みの
        // 範囲外添字 panic のままで、新規に生んだ panic 経路ではない）。
        scalar::kernel(ap, bp, c_tile, kc_len);
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        scalar::kernel_with_ldc(ap, bp, c, ldc, kc_len)
    }
}

/// aarch64 NEON トークン。NEON は baseline ISA のため実行時検出不要
/// （[`neon`] モジュールドキュメント参照）。
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct NeonKernel;

#[cfg(target_arch = "aarch64")]
impl Microkernel for NeonKernel {
    const MR: usize = neon::MR;
    const NR: usize = neon::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // [`ScalarKernel::run`] のドキュメント参照（`Result` を `panic!`
        // へ変換する経路を持たず [`neon::kernel`] へ直接委譲する）。
        neon::kernel(ap, bp, c_tile, kc_len);
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        neon::kernel_with_ldc(ap, bp, c, ldc, kc_len)
    }
}

/// aarch64 NEON 12×8（firestorm 型）A/B 対抗トークン。[`neon::kernel_12x8`]
/// と同じく NEON は baseline ISA のため実行時検出不要。`super::dispatch_region`
/// の駆動経路には接続せず、`gemm_blis::mod` の `#[cfg(test)]` A/B 計測
/// テスト（`super::gemm_blis_with_kernel` 経由）専用のトークン（#559）。
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct Neon12x8Kernel;

#[cfg(target_arch = "aarch64")]
impl Microkernel for Neon12x8Kernel {
    const MR: usize = neon::MR_12X8;
    const NR: usize = neon::NR_12X8;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        neon::kernel_12x8(ap, bp, c_tile, kc_len);
    }

    /// `run_with_ldc` の override。`super::gemm_blis_region` の完全タイル経路は `ldc = n`（C の実列数）で
    /// 常に `run_with_ldc` を呼ぶ。デフォルト実装（`ldc != NR` でヒープ確保 `Vec` によるギャザー/スキャッタ）
    /// に頼ると、[`NeonKernel`]（8×12 側。直接ロード/ストア）との A/B 計測（#559）で
    /// 12×8 側だけ毎呼び出しヒープ確保が乗り公平性を損なう。
    ///
    /// [`neon::kernel_12x8`] 自体は `ldc` 一般化を持たないため、ここではスタック固定長バッファ
    /// （ヒープ確保なし）へのギャザー/スキャッタでデフォルト実装と同じ正当性を保ちつつ `Vec` 確保のみを除く
    /// （本番駆動経路に接続しないテスト専用トークンのため、strided 直接アクセスまでは実装しない）。
    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        // `ldc == Self::NR` の高速経路も含め、`run` へ委譲する前に必ず境界検査（`ap`／`bp` 長検査
        // [`check_panel_lengths`] を含む）を通す（[`Microkernel::run_with_ldc`] デフォルト実装と同じ）。
        check_panel_lengths(Self::MR, Self::NR, kc_len, ap.len(), bp.len())?;
        check_c_tile_bounds(Self::MR, Self::NR, ldc, c.len())?;
        if ldc == Self::NR {
            // `check_c_tile_bounds` は `c.len() >= Self::MR * Self::NR` しか要求せず、`c` は検証済み
            // タイル範囲より長いことがある。`run` の契約はちょうど `MR * NR` の密な `c_tile` のため、
            // 検証済みの先頭 `MR * NR` 要素だけを切り出して渡す（デフォルト実装と同じ）。
            self.run(ap, bp, &mut c[..Self::MR * Self::NR], kc_len);
            return Ok(());
        }
        // ヒープ確保（`Vec`）を避けるため MR_12X8*NR_12X8（=96）固定長のスタック配列を使う
        // （`super::MAX_TILE`〈256〉以内。デフォルト実装との差分はここのみ）。
        let mut tile = [0.0f32; neon::MR_12X8 * neon::NR_12X8];
        for i in 0..Self::MR {
            tile[i * Self::NR..(i + 1) * Self::NR].copy_from_slice(&c[i * ldc..i * ldc + Self::NR]);
        }
        neon::kernel_12x8(ap, bp, &mut tile, kc_len);
        for i in 0..Self::MR {
            c[i * ldc..i * ldc + Self::NR].copy_from_slice(&tile[i * Self::NR..(i + 1) * Self::NR]);
        }
        Ok(())
    }
}

/// aarch64 NEON B 側レーン参照 FMA 変種トークン（イシュー #748）。
/// [`neon::kernel_b_laneq_with_ldc`] へ委譲する。MR/NR は [`NeonKernel`]（既定 8×12）と同一だが、
/// `vfmaq_laneq_f32` のレーン参照オペランドを B 側に割り当て、アキュムレータを列優先で保持する
/// （[`neon`] モジュール冒頭 #748 節参照）。ヒープ確保するデフォルト実装に頼らず、
/// strided 直接ロード/ストア経路を `run_with_ldc` で直接呼ぶ。
/// `super::dispatch_region` の既定駆動経路には接続せず、`gemm_blis::mod` の `#[cfg(test)]` A/B 計測テスト専用
/// （実機での bit 一致・非劣化確認後に既定接続を判断する fail-closed 方針）。
///
/// ## `#[cfg(test)]` 限定
///
/// 本番駆動経路（`Isa::detect` 経由の実行時 dispatch）に接続されないトークンと委譲先
/// （[`neon::kernel_b_laneq`]）が本番ビルドへコンパイルされると、`run` が `assert!` で `panic!` する経路を
/// 本番コードが抱え、「本番経路の panic 禁止」規約（`.claude/rules/coding-rust.md`・AGENTS.md）の
/// 対象として誤用されうるため `#[cfg(test)]` を付ける。本番で当該変種を使う場合は
/// [`neon::kernel_b_laneq_with_ldc`]（`Result` を返す境界検査版）を直接呼ぶ（`assert!` 版へ戻さない）。
#[cfg(all(target_arch = "aarch64", test))]
#[derive(Clone, Copy)]
pub struct NeonBLaneqKernel;

#[cfg(all(target_arch = "aarch64", test))]
impl Microkernel for NeonBLaneqKernel {
    const MR: usize = neon::MR;
    const NR: usize = neon::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // [`ScalarKernel::run`] のドキュメント参照（`Result` を `panic!`
        // へ変換する経路を持たず、`assert!` 検査版の
        // [`neon::kernel_b_laneq`] へ直接委譲する）。両者とも
        // `#[cfg(test)]` 限定（本コメント冒頭参照）。
        neon::kernel_b_laneq(ap, bp, c_tile, kc_len);
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        neon::kernel_b_laneq_with_ldc(ap, bp, c, ldc, kc_len)
    }
}

/// aarch64 NEON B 側 laneq ベクトル転置版トークン（イシュー #1317）。
/// [`NeonBLaneqKernel`]（スカラー gather/scatter 転置）の C タイル転置を `neon::transpose_4x4` による
/// ベクトル化転置へ置き換えた候補で、[`neon::kernel_b_laneq_vec_with_ldc`] へ委譲する。
/// MR/NR・累積契約は [`NeonBLaneqKernel`] と同一（[`neon`] モジュール冒頭 #1317 節参照）。
/// ヒープ確保のギャザー/スキャッタに頼らず、strided 直接ロード/ストア経路を `run_with_ldc` で直接呼ぶ。
/// `super::dispatch_region` の既定駆動経路には接続せず、`gemm_blis::mod` の `#[cfg(test)]` A/B 計測テスト専用。
///
/// ## `#[cfg(test)]` 限定
///
/// [`NeonBLaneqKernel`] と同じ理由（本番ビルドの到達可能経路を持たないトークンに対応する
/// `assert!` 検査版委譲先を本番へコンパイルさせないため）で `#[cfg(test)]` を付ける。
#[cfg(all(target_arch = "aarch64", test))]
#[derive(Clone, Copy)]
pub struct NeonBLaneqVecKernel;

#[cfg(all(target_arch = "aarch64", test))]
impl Microkernel for NeonBLaneqVecKernel {
    const MR: usize = neon::MR;
    const NR: usize = neon::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        neon::kernel_b_laneq_vec(ap, bp, c_tile, kc_len);
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        neon::kernel_b_laneq_vec_with_ldc(ap, bp, c, ldc, kc_len)
    }
}

/// aarch64 SME（Scalable Matrix Extension）`fmopa` トークン（イシュー #1587）。
/// `SmeKernel::try_new` 経由でのみ構築でき、これが「**構築したスレッド**の実行 CPU が SME・非拡張 FP32 外積
/// （`SME_F32F32`）に対応し SVL=512 bit である」ことを保証する（`Avx2Kernel` と同型の
/// 「検出済みトークンのみ構築可能」パターン）。
///
/// ## SVL はスレッドごとに異なりうる
///
/// Arm SME の SVL は Linux では `prctl(PR_SME_SET_VL)` でスレッドごとに変更可能で、`Avx2Kernel`／
/// `Avx512Kernel` の CPUID ベース検出（プロセス内で不変）とは異なる。本トークンは `Copy` のため
/// 構築スレッドとは別のスレッド（Rayon worker 等）へ渡されうる。そのため [`Microkernel::run`]／
/// [`Microkernel::run_with_ldc`] は **実際に `fmopa` を発行するスレッド自身で**
/// [`crate::sme_detect::sme_report`] を呼び直し、SVL の一致を確認してから `unsafe { sme::kernel_unchecked… }`
/// を呼ぶ。SVL 不一致、または実行スレッドの `TPIDR2_EL0` が非零（保留中 lazy save がある。
/// `current_thread_capable` doc 参照）の場合は `panic!` ではなく `sme::scalar_fallback_kernel`／
/// `sme::scalar_fallback_with_ldc`（`pub(crate)`。`compute` と同一の演算列を安全な Rust で再現し、
/// 有限値入力で bit 完全一致する）へ切り替える。パック済みバッファは MR=16×NR=16 固定形状のまま
/// フォールバック側でも共有でき、ZA に一切触れない意味で fail-closed を維持する
/// （`.claude/rules/security.md`）。
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct SmeKernel {
    /// 外部からの直接構築を禁止する非公開フィールド（`Avx2Kernel`〈x86_64
    /// 限定のためコードスパン表記〉と同じ封止パターン）。
    _private: (),
}

#[cfg(target_arch = "aarch64")]
impl SmeKernel {
    /// 実行 CPU が SME・非拡張 FP32 外積（`SME_F32F32`）に対応し
    /// SVL=512 bit（64 バイト）の場合のみ `Some` を返す
    /// （[`crate::sme_detect::sme_report`] が fail-closed に判定する。
    /// モジュール doc「検出との関係」節参照）。**この判定は呼び出した
    /// スレッド上でのみ有効**（構造体 doc「SVL はスレッドごとに異なり
    /// うる」節参照）であり、`run`／`run_with_ldc` は実行スレッド自身で
    /// 再確認する。
    pub(crate) fn try_new() -> Option<Self> {
        if crate::sme_detect::sme_report().kernel_enabled {
            Some(Self { _private: () })
        } else {
            None
        }
    }

    /// `run`／`run_with_ldc` が `unsafe` 呼び出し直前に共通で行う
    /// **実行スレッド自身の** SVL 再確認（構造体 doc 参照）。
    /// `sme_detect::sme_report()` の SVL 読み取り部分はキャッシュせず
    /// 毎回 `rdsvl`（メモリアクセスを伴わない読み取り専用の 1 命令）を
    /// 発行するため、呼び出しのたびに再検証しても計測に有意な影響を
    /// 与えない（`sme_detect` モジュール doc 参照）。
    ///
    /// ## panic ではなく bool を返す（codex-review P1 再指摘
    /// `PRRT_kwDOTuUCJc6h0ZMD` への対応）
    ///
    /// 以前は本メソッドが `assert!` で判定していたため、`SmeKernel` を
    /// 構築したスレッドと実際に `fmopa` を発行するスレッド（Rayon
    /// worker 等）の SVL が異なる場合、正常な形状の入力でも panic して
    /// いた。`run_with_ldc` は `Result` を返す入口である一方 `run` は
    /// トレイトの必須メソッド（`#691` レビュー再指摘により非破壊のため
    /// 非 `Result`。[`Microkernel::run`] doc 参照）で `Result` 化でき
    /// ないため、両者で共通に扱えるよう本メソッド自体は `bool` を返す
    /// 判定のみに留め、呼び出し元（`run`／`run_with_ldc`）が非対応時に
    /// [`sme::scalar_fallback_kernel`]／[`sme::scalar_fallback_with_ldc`]
    /// （`compute` と同一の演算列を安全な Rust で再現し、有限値入力で
    /// bit 完全一致するフォールバック。`sme` モジュール該当関数 doc
    /// 参照）へ切り替える。`.claude/rules/security.md`／AGENTS.md
    /// 「本番経路の panic 禁止」への抵触を解消しつつ、実行スレッドでの
    /// SVL 再確認自体は維持する。
    ///
    /// ## 保留中 lazy ZA save の検査（codex-review P0 指摘
    /// `PRRT_kwDOTuUCJc6h0ZMD` 対応。[`sme::has_pending_lazy_za_save`]
    /// doc 参照）
    ///
    /// SVL 一致に加え、実行スレッド自身の `TPIDR2_EL0` が非ゼロ（呼び出し
    /// 元が ZA を dormant のまま本関数を呼んだ＝AAPCS64 の保留中 lazy
    /// save が存在する）でないことも確認する。非ゼロの場合は SME 対応・
    /// SVL 一致であっても `false` を返し、`compute` を一切呼ばせない
    /// （`smstart`／`mova` による ZA0 上書きが呼び出し元の保留中 save を
    /// 破壊するのを防ぐ fail-closed 方針）。
    fn current_thread_capable(&self) -> bool {
        if !crate::sme_detect::sme_report().kernel_enabled {
            return false;
        }
        // SAFETY: 直前の `kernel_enabled` 確認により実行 CPU は SME 対応
        // （`TPIDR2_EL0` へのアクセスが安全。`has_pending_lazy_za_save`
        // の `# Safety` 契約を満たす）。
        let pending_lazy_save = unsafe { sme::has_pending_lazy_za_save() };
        !pending_lazy_save
    }

    /// m=64 専用カーネル（#3235）を 1 ブロック分実行する。`current_thread_capable` を**実行スレッド
    /// 自身**で確認し、真なら `sme_thin_m64::kernel_unchecked`、偽（非対応・SVL 不一致・保留中 lazy
    /// save）なら ZA に触れず bit 一致の `sme_thin_m64::scalar_fallback` へ切り替える。
    /// `gemm_blis/mod.rs` の m=64 ドライバ（rayon worker 上）から呼ばれる。
    pub(crate) fn run_thin_m64_block(
        &self,
        ap: &[f32],
        bp: &[f32],
        b_stride: usize,
        c: &mut [f32],
        ldc: usize,
        k: usize,
    ) -> Result<(), TileBoundsError> {
        if self.current_thread_capable() {
            // SAFETY: 実行スレッド自身で SME 対応・SVL=64 を確認済み
            // （`sme_thin_m64::kernel_unchecked` の `# Safety` 契約）。
            unsafe { sme_thin_m64::kernel_unchecked(ap, bp, b_stride, c, ldc, k) }
        } else {
            sme_thin_m64::scalar_fallback(ap, bp, b_stride, c, ldc, k)
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Microkernel for SmeKernel {
    const MR: usize = sme::MR;
    const NR: usize = sme::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // [`ScalarKernel::run`] のドキュメント参照（`Result` を `panic!`
        // へ変換する経路を持たず、非対応時は
        // [`sme::scalar_fallback_kernel`] へ委譲する。`current_thread_capable`
        // doc 参照）。
        //
        // `sme::kernel_unchecked`／`sme::scalar_fallback_kernel` は
        // codex-review P1 再指摘（`crates/backend-cpu/src/gemm_blis/
        // microkernel/sme.rs` doc 参照）により `Result<(), TileBoundsError>`
        // を返すよう変更済みだが、本メソッドは [`Microkernel::run`]
        // トレイトの必須メソッド（#691 レビューにより非破壊のため非
        // `Result`。同 doc 参照）で `Result` 化できない。本メソッドの
        // 呼び出し元（`super::gemm_blis_region`）は常に
        // `ap.len() == MR*kc_len`・`bp.len() == kc_len*NR`・
        // `c_tile.len() == MR*NR` を満たす呼び出ししか行わないため
        // （[`Microkernel::run`] の呼び出し元契約）、`Err` は実際には
        // 到達しない。`Err` を `panic!`／`unwrap`／`expect` へ変換する
        // 経路は持たせず（AGENTS.md「本番経路の panic 禁止」）、
        // 明示的に破棄する（[`ScalarKernel::run`]／[`NeonKernel::run`]
        // 等の他 ISA トークンも同じ呼び出し元契約に依拠する）。
        if self.current_thread_capable() {
            // SAFETY: `current_thread_capable` が **この呼び出しを実行
            // しているスレッド自身**で SME 対応・SVL=64 バイトを確認済み
            // （`SmeKernel` 構造体 doc「SVL はスレッドごとに異なりうる」
            // 節。`Self` が try_new() 経由でのみ構築可能という事実だけ
            // では、構築スレッドと実行スレッドが異なりうる Rayon worker
            // 分配のもとでは不十分なため、ここで実行スレッド自身の確認
            // を必須とする）。`sme::kernel_unchecked` の `# Safety` 契約
            // を満たす。戻り値は release では破棄し、debug では到達不能
            // （検証済み入力のため Err にならない）の表明に使う（#3231）。
            let res = unsafe { sme::kernel_unchecked(ap, bp, c_tile, kc_len) };
            debug_assert!(
                res.is_ok(),
                "sme::kernel_unchecked は検証済み入力で Err を返さない契約"
            );
        } else {
            let _ = sme::scalar_fallback_kernel(ap, bp, c_tile, kc_len);
        }
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        if self.current_thread_capable() {
            // SAFETY: `run` と同じ理由で `current_thread_capable` を
            // 実行スレッド自身で必ず確認してから呼ぶ
            // （`sme::kernel_unchecked_with_ldc` の `# Safety` 契約を
            // 満たす）。
            unsafe { sme::kernel_unchecked_with_ldc(ap, bp, c, ldc, kc_len) }
        } else {
            sme::scalar_fallback_with_ldc(ap, bp, c, ldc, kc_len)
        }
    }
}

/// x86_64 AVX2+FMA トークン。`Avx2Kernel::try_new` 経由でのみ構築でき、
/// これが実行 CPU の AVX2+FMA 対応を保証する（[`Microkernel::run`] 内部の
/// `unsafe { avx2::kernel_unchecked(...) }` の SAFETY 根拠）。
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx2Kernel {
    /// 外部からの直接構築を禁止する非公開フィールド（[`Avx2Kernel::try_new`]
    /// 経由の検出済み構築のみを許可するための封止）。
    _private: (),
}

#[cfg(target_arch = "x86_64")]
impl Avx2Kernel {
    /// 実行 CPU が AVX2+FMA をサポートする場合のみ `Some` を返す。この
    /// 判定こそが [`Microkernel::run`] 内 `unsafe` 呼び出しの安全根拠。
    pub(crate) fn try_new() -> Option<Self> {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Some(Self { _private: () })
        } else {
            None
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Microkernel for Avx2Kernel {
    const MR: usize = avx2::MR;
    const NR: usize = avx2::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // [`ScalarKernel::run`] のドキュメント参照（`Result` を `panic!`
        // へ変換する経路を持たず [`avx2::kernel_unchecked`] へ直接委譲する）。
        //
        // SAFETY: Self は try_new() 経由でのみ構築可能であり、構築時点で
        // is_x86_feature_detected!("avx2") && ("fma") を確認済み
        // （avx2::kernel_unchecked の `# Safety` 契約を満たす）。
        unsafe { avx2::kernel_unchecked(ap, bp, c_tile, kc_len) }
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        // SAFETY: Self は try_new() 経由でのみ構築可能であり、構築時点で
        // is_x86_feature_detected!("avx2") && ("fma") を確認済み
        // （avx2::kernel_unchecked_with_ldc の `# Safety` 契約を満たす）。
        unsafe { avx2::kernel_unchecked_with_ldc(ap, bp, c, ldc, kc_len) }
    }
}

/// x86_64 AVX-512F トークン。`Avx512Kernel::try_new` 経由でのみ構築でき、
/// これが実行 CPU の AVX-512F 対応を保証する。`avx512_stable` cfg
/// （[`avx512`] モジュールドキュメント参照）が立っている rustc（AVX-512F
/// intrinsics が stable 化済みと `build.rs` の probe が確認できた場合）
/// でのみコンパイル対象となる。
#[cfg(all(target_arch = "x86_64", avx512_stable))]
#[derive(Clone, Copy)]
pub struct Avx512Kernel {
    /// [`Avx2Kernel`] と同じ封止パターン。
    _private: (),
}

#[cfg(all(target_arch = "x86_64", avx512_stable))]
impl Avx512Kernel {
    /// 実行 CPU が AVX-512F をサポートする場合のみ `Some` を返す。
    pub(crate) fn try_new() -> Option<Self> {
        if is_x86_feature_detected!("avx512f") {
            Some(Self { _private: () })
        } else {
            None
        }
    }
}

#[cfg(all(target_arch = "x86_64", avx512_stable))]
impl Microkernel for Avx512Kernel {
    const MR: usize = avx512::MR;
    const NR: usize = avx512::NR;

    fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
        // [`ScalarKernel::run`] のドキュメント参照（`Result` を `panic!`
        // へ変換する経路を持たず [`avx512::kernel_unchecked`] へ直接
        // 委譲する）。
        //
        // SAFETY: Self は try_new() 経由でのみ構築可能であり、構築時点で
        // is_x86_feature_detected!("avx512f") を確認済み
        // （avx512::kernel_unchecked の `# Safety` 契約を満たす）。
        unsafe { avx512::kernel_unchecked(ap, bp, c_tile, kc_len) }
    }

    fn run_with_ldc(
        &self,
        ap: &[f32],
        bp: &[f32],
        c: &mut [f32],
        ldc: usize,
        kc_len: usize,
    ) -> Result<(), TileBoundsError> {
        // SAFETY: Self は try_new() 経由でのみ構築可能であり、構築時点で
        // is_x86_feature_detected!("avx512f") を確認済み
        // （avx512::kernel_unchecked_with_ldc の `# Safety` 契約を満たす）。
        unsafe { avx512::kernel_unchecked_with_ldc(ap, bp, c, ldc, kc_len) }
    }
}

/// 実行時に選択された ISA を表す列挙型。[`super::gemm_blis`]／
/// [`super::gemm_blis_parallel`] の公開入口が [`Isa::detect`] の結果で
/// 1 回だけ match し、モノモーフィック化された `gemm_blis_region::<K>`
/// へ分岐する（`K` は対応する ISA トークン型）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Neon,
    Avx2,
    Avx512,
}

/// 検出結果（bool）から選択する ISA を決める純関数。優先順位は
/// Avx512 > Avx2 > Scalar（x86_64）。aarch64 は常に Neon、その他 arch は
/// 常に Scalar（呼び出し元の cfg 分岐が担保する。[`select_isa`] 自体は
/// arch に依存しない純ロジックとして単体テスト可能にする）。
///
/// x86_64 の [`Isa::detect_uncached`] からのみ本番経路で呼ばれる。他 arch
/// では駆動経路から外れるため `cfg(any(target_arch = "x86_64", test))` で
/// dead_code 警告を避けつつ、単体テストは arch に依らず実行できるように
/// 残す（`cargo check --target aarch64-unknown-linux-gnu` のクロス検証で
/// 未使用警告が出ないようにするための cfg）。
#[cfg(any(target_arch = "x86_64", test))]
fn select_isa(has_avx2_fma: bool, has_avx512f: bool) -> Isa {
    if has_avx512f {
        Isa::Avx512
    } else if has_avx2_fma {
        Isa::Avx2
    } else {
        Isa::Scalar
    }
}

impl Isa {
    /// プロセス内で 1 回だけ実行 CPU の機能検出を行い、以降は結果を
    /// キャッシュする（`is_x86_feature_detected!` 自体も std 内部で
    /// キャッシュされるが、dispatch 判定を 1 箇所に固定する意図で
    /// `OnceLock` を用いる）。
    pub fn detect() -> Isa {
        static ISA: OnceLock<Isa> = OnceLock::new();
        *ISA.get_or_init(Self::detect_uncached)
    }

    #[cfg(target_arch = "aarch64")]
    fn detect_uncached() -> Isa {
        Isa::Neon
    }

    #[cfg(target_arch = "x86_64")]
    fn detect_uncached() -> Isa {
        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        // `avx512_stable` cfg が立っていない rustc では `Avx512Kernel` 自体が
        // コンパイル対象外となり `dispatch_region`（`super` モジュール）は
        // AVX-512F 実行 CPU 上でも AVX2/scalar へフォールバックする
        // （`build.rs` のコメント・本モジュール冒頭のドキュメント参照）。
        // ここで実行 CPU の avx512f 対応を無条件採用すると、この
        // introspection API（`Isa::detect`）が実際の dispatch 結果と
        // 食い違う（Bugbot 指摘: PR #337 review 4886262265・comment
        // 3738511491）。`avx512_stable` 未設定時は has_avx512f を常に
        // false とし、実際の dispatch 経路と一致させる。
        #[cfg(avx512_stable)]
        let has_avx512f = is_x86_feature_detected!("avx512f");
        #[cfg(not(avx512_stable))]
        let has_avx512f = false;
        select_isa(has_avx2_fma, has_avx512f)
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn detect_uncached() -> Isa {
        Isa::Scalar
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `run` のみをオーバーライドする「クレート外部実装」を模したトークン
    /// （#691 再指摘への回帰テスト）。`Microkernel::run_with_ldc` は
    /// デフォルト実装のみに頼り、MR=2・NR=2 の単純な mul_add 累積を
    /// 密パッキング（`ldc == NR`）契約でのみ行う。
    #[derive(Clone, Copy)]
    struct LegacyRunOnlyKernel;

    impl Microkernel for LegacyRunOnlyKernel {
        const MR: usize = 2;
        const NR: usize = 2;

        fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
            for i in 0..Self::MR {
                for j in 0..Self::NR {
                    let mut acc = c_tile[i * Self::NR + j];
                    for p in 0..kc_len {
                        acc = ap[p * Self::MR + i].mul_add(bp[p * Self::NR + j], acc);
                    }
                    c_tile[i * Self::NR + j] = acc;
                }
            }
        }
    }

    /// `run` のみを実装するレガシー実装は、密パッキング契約（`ldc == NR`）
    /// では追加コピーなしで `run_with_ldc` のデフォルト実装から呼び出せる
    /// （#691 再指摘: 公開 API 非破壊の核心シナリオ）。
    #[test]
    fn run_with_ldc_default_impl_delegates_to_run_when_ldc_equals_nr() {
        let k = LegacyRunOnlyKernel;
        let ap = [1.0f32, 2.0, 3.0, 4.0]; // kc_len=2, MR=2 (p-major)
        let bp = [5.0f32, 6.0, 7.0, 8.0]; // kc_len=2, NR=2 (p-major)
        let mut via_run = [0.0f32; 4];
        k.run(&ap, &bp, &mut via_run, 2);

        let mut via_default_ldc = [0.0f32; 4];
        k.run_with_ldc(&ap, &bp, &mut via_default_ldc, 2, 2)
            .unwrap();

        assert_eq!(
            via_run, via_default_ldc,
            "ldc == NR では run へ委譲するはず"
        );
    }

    /// `c_tile.len() == Self::MR * Self::NR`（ちょうど密なタイル長）を
    /// 検査する「クレート外部実装」を模したトークン（#691 レビュー P1
    /// 指摘 `PRRT_kwDOTuUCJc6Zr-hh` への回帰テスト専用）。`run` の従来
    /// 契約はちょうど `MR * NR` の密な `c_tile` であるため、この検査自体
    /// は契約に忠実な実装として正当であり、`run_with_ldc` のデフォルト
    /// 実装側が余剰領域を含む `c` を切り詰めずに渡すと panic する。
    #[derive(Clone, Copy)]
    struct ExactLenAssertingKernel;

    impl Microkernel for ExactLenAssertingKernel {
        const MR: usize = 2;
        const NR: usize = 2;

        fn run(&self, ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
            assert_eq!(
                c_tile.len(),
                Self::MR * Self::NR,
                "run は MR*NR ぴったりの密な c_tile のみを受け取る契約"
            );
            for i in 0..Self::MR {
                for j in 0..Self::NR {
                    let mut acc = c_tile[i * Self::NR + j];
                    for p in 0..kc_len {
                        acc = ap[p * Self::MR + i].mul_add(bp[p * Self::NR + j], acc);
                    }
                    c_tile[i * Self::NR + j] = acc;
                }
            }
        }
    }

    /// 密パッキング（`ldc == NR`）でも `check_c_tile_bounds` は
    /// `c.len() >= MR * NR` しか要求しないため、`c` がタイル長より長い
    /// 場合に `run_with_ldc` のデフォルト実装が余剰領域を切り詰めずに
    /// `run` へ渡すと、長さ完全一致を検査する外部実装で panic しうる
    /// （#691 レビュー P1 指摘 `PRRT_kwDOTuUCJc6Zr-hh`）。検証済みの先頭
    /// `MR * NR` 要素だけが渡ることを確認する。
    #[test]
    fn run_with_ldc_default_impl_slices_tile_exactly_for_dense_packing_with_excess_len() {
        let k = ExactLenAssertingKernel;
        let ap = [1.0f32, 2.0, 3.0, 4.0];
        let bp = [5.0f32, 6.0, 7.0, 8.0];

        // MR*NR(=4) より長い c（末尾に余剰領域を含む）を ldc == NR で渡す。
        let mut c = [0.0f32, 0.0, 0.0, 0.0, 9.0, 9.0];
        k.run_with_ldc(&ap, &bp, &mut c, 2, 2).unwrap();

        let mut expected_tile = [0.0f32; 4];
        k.run(&ap, &bp, &mut expected_tile, 2);
        assert_eq!(
            &c[..4],
            &expected_tile[..],
            "タイル範囲の計算結果は run と一致するはず"
        );
        assert_eq!(
            &c[4..],
            &[9.0, 9.0],
            "検証済みタイル範囲外の余剰領域は変更されないはず"
        );
    }

    /// `run` のみを実装するレガシー実装でも、`ldc != NR`（#557 の直接 C
    /// 経路が使うストライド）で呼ばれた場合はギャザー/スキャッタの
    /// フォールバックにより正しい結果を返す（正しさ優先。性能は
    /// 組み込みカーネルほど出ないがコンパイル不能にはならない）。
    #[test]
    fn run_with_ldc_default_impl_gather_scatter_fallback_matches_dense_result() {
        let k = LegacyRunOnlyKernel;
        let ap = [1.0f32, 2.0, 3.0, 4.0];
        let bp = [5.0f32, 6.0, 7.0, 8.0];

        // 密パッキング（ldc = NR = 2）で得られる期待値。
        let mut dense = [0.0f32; 4];
        k.run_with_ldc(&ap, &bp, &mut dense, 2, 2).unwrap();

        // ldc = 3 の広い C バッファ（行間に 1 要素のギャップ）へ同じ演算を行う。
        // 初期値は 0 埋めなので dense と同じ結果になるはず。
        let mut strided = [0.0f32; 6];
        k.run_with_ldc(&ap, &bp, &mut strided, 3, 2).unwrap();

        assert_eq!(strided[0], dense[0]);
        assert_eq!(strided[1], dense[1]);
        assert_eq!(strided[3], dense[2]);
        assert_eq!(strided[4], dense[3]);
        // ギャップ列（各行末尾）には触れない契約であるはず。
        assert_eq!(strided[2], 0.0);
        assert_eq!(strided[5], 0.0);
    }

    /// [`panel_len_matches`] は通常の一致・不一致を `usize` 乗算どおりに
    /// 判定する（オーバーフロー無関係の基本ケース）。
    #[test]
    fn panel_len_matches_basic_cases() {
        assert!(panel_len_matches(12, 3, 4));
        assert!(!panel_len_matches(11, 3, 4));
    }

    /// [`panel_len_matches`] は `factor_a * factor_b` がオーバーフローする
    /// 組み合わせを必ず不一致として扱う（#691 レビュー P0 再指摘
    /// `PRRT_kwDOTuUCJc6ZrXKs` への回帰テスト）。指摘の具体例（NEON の
    /// `MR=8`・`kc_len = 1 << (usize::BITS - 2)`）に基づき、素朴な `usize`
    /// 乗算では `8 * 2^62` が `usize::MAX` を超えラップし `0` になって
    /// 空の `ap`（`actual=0`）と一致してしまうケースを直接検証する。
    #[test]
    fn panel_len_matches_rejects_overflowing_factors() {
        let huge_kc_len = 1usize << (usize::BITS - 2);
        assert!(!panel_len_matches(0, 8, huge_kc_len));
        assert!(!panel_len_matches(usize::MAX, huge_kc_len, huge_kc_len));
    }

    /// [`check_panel_lengths`] は ap/bp 長不一致・オーバーフローいずれも
    /// panic ではなく `Result::Err(TileBoundsError::PanelLengthMismatch)`
    /// として返す（#691 レビュー P0 再指摘 `PRRT_kwDOTuUCJc6ZrXKs` への
    /// 対応: NEON `kernel_with_ldc` 等の公開 `*_with_ldc` 入口はこの関数
    /// 経由で ap/bp 長を検証する）。
    #[test]
    fn check_panel_lengths_rejects_ap_and_bp_mismatch() {
        assert_eq!(
            check_panel_lengths(2, 2, 2, 3, 4),
            Err(TileBoundsError::PanelLengthMismatch {
                panel: "ap",
                actual: 3
            })
        );
        assert_eq!(
            check_panel_lengths(2, 2, 2, 4, 3),
            Err(TileBoundsError::PanelLengthMismatch {
                panel: "bp",
                actual: 3
            })
        );
        assert_eq!(check_panel_lengths(2, 2, 2, 4, 4), Ok(()));
    }

    /// `mr == 0`（[`Microkernel::MR`] の契約違反）を [`check_c_tile_bounds`]
    /// が意図の分かる型付きエラーで検出することの回帰テスト（PR #691
    /// レビュー指摘 `PRRT_kwDOTuUCJc6Zq7vw`）。修正前は `mr - 1` の減算
    /// オーバーフロー由来の panic（debug ビルド）だったが、
    /// `mr.checked_sub(1)` により意図した
    /// `TileBoundsError::NonPositiveMrOrOverflow` へ変わったことを確認
    /// する（さらに #691 P1 再指摘対応で panic ではなく `Result::Err` に
    /// なった）。
    #[test]
    fn check_c_tile_bounds_rejects_mr_zero_with_explicit_message() {
        assert_eq!(
            check_c_tile_bounds(0, 2, 2, 4),
            Err(TileBoundsError::NonPositiveMrOrOverflow { mr: 0, ldc: 2 })
        );
    }

    /// `nr == 0`（[`Microkernel::NR`] の契約違反）を [`check_c_tile_bounds`]
    /// が明示的に拒否することの回帰テスト（PR #691 レビュー P0 再指摘
    /// `PRRT_kwDOTuUCJc6ZrQZE`／`PRRT_kwDOTuUCJc6ZrQZG`）。修正前は
    /// `mr=1, nr=0, ldc=0, c_len=0` が `ldc < nr` 判定（`usize` の恒偽）を
    /// 素通りし `Ok(())` を返していた（境界検査なしで `Self::run` へ到達
    /// しうる REQ-8 違反）。
    #[test]
    fn check_c_tile_bounds_rejects_nr_zero_with_explicit_message() {
        assert_eq!(
            check_c_tile_bounds(1, 0, 0, 0),
            Err(TileBoundsError::NonPositiveNr { nr: 0 })
        );
    }

    /// [`check_c_tile_bounds`] が検出する境界違反は、[`Microkernel::run_with_ldc`]
    /// の公開入口（外部の `Microkernel` 実装からも到達可能）まで panic せず
    /// `Result::Err` として伝播することの回帰テスト（#691 レビュー P1
    /// 再指摘 `PRRT_kwDOTuUCJc6Zq_7u` への対応）。
    #[test]
    fn run_with_ldc_returns_err_instead_of_panicking_on_ldc_too_small() {
        let k = LegacyRunOnlyKernel;
        let ap = [1.0f32, 2.0, 3.0, 4.0];
        let bp = [5.0f32, 6.0, 7.0, 8.0];
        let mut c = [0.0f32; 4];

        // ldc = 1 < NR(=2) は境界検査違反だが、panic せず Err を返す。
        let err = k.run_with_ldc(&ap, &bp, &mut c, 1, 2).unwrap_err();
        assert_eq!(err, TileBoundsError::LdcTooSmall { ldc: 1, nr: 2 });
    }

    /// [`check_c_tile_bounds`] の `c` バッファ不足検出が `Result::Err`
    /// として返ることの回帰テスト（#691 レビュー P1 再指摘への対応）。
    #[test]
    fn check_c_tile_bounds_rejects_c_buffer_too_small() {
        assert_eq!(
            check_c_tile_bounds(2, 2, 3, 4),
            Err(TileBoundsError::CBufferTooSmall {
                required: 5,
                actual: 4
            })
        );
    }

    /// #4279: thin の `b_stride` バイト換算の桁あふれは k=0・k=1 でも `Err`（x86_64 でも実行される）。
    #[test]
    fn check_thin_m64_bounds_rejects_b_stride_byte_overflow() {
        let (m, nr, ldc, c_len) = (64usize, 16usize, 16usize, 63 * 16 + 16);
        for &(k, ap_len, bp_len) in &[(0usize, 0usize, 0usize), (1, 64, 16)] {
            let over = usize::MAX / 4 + 1;
            assert_eq!(
                check_thin_m64_bounds(m, nr, ap_len, bp_len, over, c_len, ldc, k),
                Err(TileBoundsError::PanelLengthMismatch {
                    panel: "bp",
                    actual: bp_len
                }),
                "k={k}"
            );
            let edge = usize::MAX / 4;
            let ok = check_thin_m64_bounds(m, nr, ap_len, bp_len, edge, c_len, ldc, k).unwrap();
            assert_eq!(ok.b_stride, edge * 4, "k={k}");
            assert_eq!(ok.ldc, ldc * 4, "k={k}");
        }
    }

    #[test]
    fn check_thin_m64_bounds_accepts_normal_and_keeps_existing_rejections() {
        let (m, nr) = (64usize, 16usize);
        let (k, bs, ldc) = (9usize, 40usize, 20usize);
        let (ap, bp, c) = (m * k, (k - 1) * bs + nr, 63 * ldc + nr);
        let ok = check_thin_m64_bounds(m, nr, ap, bp, bs, c, ldc, k).unwrap();
        assert_eq!((ok.b_stride, ok.ldc), (40 * 4, 20 * 4));
        let ap_err = |r: Result<ThinM64StrideBytes, TileBoundsError>| {
            matches!(
                r,
                Err(TileBoundsError::PanelLengthMismatch { panel: "ap", .. })
            )
        };
        assert!(ap_err(check_thin_m64_bounds(
            m,
            nr,
            ap + 1,
            bp,
            bs,
            c,
            ldc,
            k
        )));
        assert!(matches!(
            check_thin_m64_bounds(m, nr, ap, bp, nr - 1, c, ldc, k),
            Err(TileBoundsError::LdcTooSmall { .. })
        ));
        assert!(matches!(
            check_thin_m64_bounds(m, nr, ap, bp - 1, bs, c, ldc, k),
            Err(TileBoundsError::PanelLengthMismatch { panel: "bp", .. })
        ));
        assert!(matches!(
            check_thin_m64_bounds(m, nr, ap, bp, bs, c, nr - 1, k),
            Err(TileBoundsError::LdcTooSmall { .. })
        ));
        assert!(matches!(
            check_thin_m64_bounds(m, nr, ap, bp, bs, c - 1, ldc, k),
            Err(TileBoundsError::CBufferTooSmall { .. })
        ));
        assert!(ap_err(check_thin_m64_bounds(
            m,
            nr,
            ap,
            bp,
            bs,
            c,
            ldc,
            usize::MAX
        )));
        assert!(matches!(
            check_thin_m64_bounds(m, nr, 128, 16, usize::MAX, c, ldc, 2),
            Err(TileBoundsError::PanelLengthMismatch { panel: "bp", .. })
        ));
    }

    #[test]
    fn select_isa_prefers_avx512_over_avx2() {
        assert_eq!(select_isa(true, true), Isa::Avx512);
    }

    #[test]
    fn select_isa_prefers_avx2_over_scalar() {
        assert_eq!(select_isa(true, false), Isa::Avx2);
    }

    #[test]
    fn select_isa_falls_back_to_scalar() {
        assert_eq!(select_isa(false, false), Isa::Scalar);
    }

    #[test]
    fn select_isa_avx512_alone_selects_avx512() {
        assert_eq!(select_isa(false, true), Isa::Avx512);
    }

    /// [`Isa::detect`] は実行環境に依らず必ず何らかの ISA を返す
    /// （panic しないこと自体が契約。実測値は環境依存のため固定しない）。
    #[test]
    fn isa_detect_returns_consistent_result() {
        let first = Isa::detect();
        let second = Isa::detect();
        assert_eq!(
            first, second,
            "OnceLock キャッシュにより結果は不変であるはず"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_kernel_try_new_matches_feature_detection() {
        let expected = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        assert_eq!(Avx2Kernel::try_new().is_some(), expected);
    }

    /// [`SmeKernel::try_new`] は [`crate::sme_detect::sme_report`] の
    /// `kernel_enabled` 判定と一致する（イシュー #1587。`avx2` 版と
    /// 同型の回帰テスト。SME 対応・非対応いずれの実行環境でも
    /// 意味のある表明になる）。
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sme_kernel_try_new_matches_feature_detection() {
        let expected = crate::sme_detect::sme_report().kernel_enabled;
        assert_eq!(SmeKernel::try_new().is_some(), expected);
    }

    #[cfg(all(target_arch = "x86_64", avx512_stable))]
    #[test]
    fn avx512_kernel_try_new_matches_feature_detection() {
        let expected = is_x86_feature_detected!("avx512f");
        assert_eq!(Avx512Kernel::try_new().is_some(), expected);
    }

    /// `avx512_stable` cfg 未設定の rustc では `Avx512Kernel` 自体が
    /// コンパイル対象外となり `super::dispatch_region` は実行 CPU の
    /// avx512f 対応に関わらず AVX2/scalar のみを試す。この条件下で
    /// `Isa::detect` が `Isa::Avx512` を返すと、実際の dispatch と
    /// introspection API（`Isa::detect`）が食い違う（PR #337 review
    /// 4886262265・comment 3738511491 の Bugbot 指摘）。本テストは
    /// その食い違いへの回帰を検知する。
    #[cfg(all(target_arch = "x86_64", not(avx512_stable)))]
    #[test]
    fn isa_detect_never_reports_avx512_when_not_stable() {
        assert_ne!(Isa::detect(), Isa::Avx512);
    }
}
