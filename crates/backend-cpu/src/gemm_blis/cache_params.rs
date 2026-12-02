//! MC/KC/NC の実行時キャッシュ検出（イシュー #753・§3.1）。
//!
//! [`super::default_blocks`] は Apple M4 Max 実測（#749）に基づくコンパイル時定数だが、実行環境が変われば
//! L1D／L2 実容量も変わる。本モジュールは `sysctl`（macOS 限定）で実測した L1D／L2 サイズから、
//! BLIS 解析モデル系の技法（L1 に A/B マイクロパネルが共存する条件で KC を、L2 に A パネルが収まる条件で
//! MC を導出。gemm crate `cache.rs` の技法を**参照**するのみでコードは転記しない）で MC/KC/NC を算出する。
//!
//! ## 構成と本番未結線
//!
//! - 算出式は純関数（[`compute_blocks`]）で、全プラットフォームで単体テストできる。
//! - 本モジュールは本番未結線の間 `#[cfg(test)]` のため通常ビルドに含まれず、sysctl FFI 部（[`sysctl_ffi`]）は
//!   Linux の test ジョブでもコンパイルされない。`ci.yml` の build ジョブで
//!   `cargo check -p fandhe-ai-backend-cpu --tests --target aarch64-apple-darwin`
//!   （`Makefile` の `check-cross-cpu-tests` と同一）を回して検証する（`docs/perf/cpu-gemm-runtime-cache-detect.md` §3）。
//! - 公開入口 [`detected_blocks`] は通常ビルドから到達でき、非 macOS・sysctl 失敗時は
//!   [`super::default_blocks`] へフォールバックする。本番 3 公開関数（[`super::gemm_blis`]／
//!   [`super::gemm_blis_parallel`]／[`super::gemm_blis_bias_act_parallel`]）は実機 5 回中央値での
//!   非劣化確認が未了のため呼ばない（fail-closed）。テスト専用入口（[`super::gemm_blis_parallel_with_blocks`] 等）から到達する。
//!
//! ## MC/KC のキャップ・NC の動的算出
//!
//! KC／MC は「L1D／L2 実容量からの理論値」と「実測で非劣化を確認済みの既定（[`super::KC`]＝256・
//! [`super::MC`]＝128。`docs/perf/cpu-gemm-blocking-sweep.md` §7）」の小さい方をとる（単独拡大は全サイズで劣化し、
//! 実測最適点へ係数を合わせると機種固定化になるため。小容量環境では理論値が下回って縮む）。
//! NC は拡大が n>=4096 で改善したためキャップせず、L2 残余からの理論値をそのまま使う。

use std::sync::OnceLock;

use crate::gemm::BlockSizes;

/// f32 要素 1 つのバイト数（GEMM の A/B/C は全て f32。`.claude/rules/coding-rust.md`
/// は本クレートの数値型を f32 に統一しており、本モジュールの容量計算も
/// これに合わせる）。
const F32_BYTES: usize = 4;

/// KC のクランプ下限・上限。下限は極小 L1D（組込み・仮想化環境等）でも
/// マイクロカーネル 1 反復あたりの演算密度を落としすぎないための保守的な
/// 最小値、上限は #749 実測（`docs/perf/cpu-gemm-blocking-sweep.md` §7）の
/// 候補グリッドで検証済みの最大値（KC=4096・firestorm 参照値）に合わせる。
const KC_MIN: usize = 128;
const KC_MAX: usize = 4096;
/// MC のクランプ下限・上限。上限は同じく #749 実測グリッドの firestorm
/// 参照値（MC=480）を上回る余裕を持たせつつ、L2 実効容量の非現実的な
/// 過大評価を防ぐ。
const MC_MIN: usize = 64;
const MC_MAX: usize = 1024;
/// NC のクランプ下限・上限。上限は #749 実測（NC=9600 は n>=4096 でのみ
/// 改善・n=2048 では劣化）を踏まえ、firestorm 参照値（NC=9600）を包含
/// しつつ無制限の拡大を防ぐ値とする。
const NC_MIN: usize = 256;
const NC_MAX: usize = 16384;

/// L1D サイズの正当性検査範囲（バイト）。sysctl の戻り値は外部入力として
/// 扱い、明らかに非現実的な値（0・極小・極大）は算出前に拒否する
/// （OWASP A03・`.claude/rules/security.md`）。下限 4KiB は実在する最小級
/// L1D の下限を大きく下回らない値、上限 8MiB は実在する L1D 実装を
/// 大きく超える安全側の値。
const L1D_SANE_MIN: usize = 4 * 1024;
const L1D_SANE_MAX: usize = 8 * 1024 * 1024;
/// L2 サイズの正当性検査範囲（バイト）。理由は L1D と同じ。
const L2_SANE_MIN: usize = 128 * 1024;
const L2_SANE_MAX: usize = 256 * 1024 * 1024;

/// `x` を `multiple` の倍数へ切り上げる（`multiple == 0` は `x` を素通し）。
///
/// `mr`／`nr`（[`compute_blocks`] 冒頭で 0 のみ検査し上限は未検査）を `multiple` に渡すと、
/// `div_ceil(...) * multiple` が大きな値で `usize` オーバーフローしうる（release ではラップして
/// 誤ったブロックサイズになる）ため `checked_mul` で防御し、オーバーフロー時は `None` を返す
/// （呼び出し元は [`compute_blocks`] を経由し [`super::default_blocks`] へフォールバックする。
/// 受け入れ条件 3 と同じ fail-closed 方針）。
fn round_up_to_multiple(x: usize, multiple: usize) -> Option<usize> {
    if multiple == 0 {
        return Some(x);
    }
    x.div_ceil(multiple).checked_mul(multiple)
}

/// `raw` を `[min, max]` へクランプしたうえで `multiple` の倍数へ丸める。先にクランプしてから
/// 丸めるのは、`MC_MIN=64`／`NC_MIN=256` が NEON `NR=12` 等では倍数にならず、後でクランプすると
/// 結果が `multiple` の倍数であるという契約が破れるため。
///
/// 切り上げた結果が `max` を超える場合（`max` 自体が `multiple` の倍数でないとき）は、`max` 以下で
/// `multiple` の倍数になる最大値へ切り下げる。返り値は常に `multiple` の倍数で `max` を超えない
/// （`min` をわずかに下回りうるが、`multiple` が `min` 以下の通常のマイクロカーネル構成では起こらない）。
///
/// `multiple > max`（切り下げ先が `0` になる）場合は `None` を返す（[`compute_blocks`] の
/// 「算出不能時は `None` で fail-closed にフォールバックする」契約のため。現行のマイクロカーネル定数
/// 〈`ScalarKernel` MR=4/NR=4・`NeonKernel` MR=8/NR=12 等〉は `MC_MAX`／`NC_MAX` を大きく下回り到達しない）。
/// [`round_up_to_multiple`] のオーバーフロー検出も `None` として伝播する。
fn clamp_to_multiple(raw: usize, min: usize, max: usize, multiple: usize) -> Option<usize> {
    let clamped = raw.clamp(min, max);
    let rounded = round_up_to_multiple(clamped, multiple)?;
    if rounded <= max {
        return Some(rounded);
    }
    let floor = (max / multiple) * multiple;
    if floor == 0 {
        return None;
    }
    Some(floor)
}

/// L1D／L2 実測値（バイト）と、対象マイクロカーネルの `MR`／`NR`
/// （[`super::microkernel::Microkernel`] の型定数）から MC/KC/NC を算出する
/// 純関数（全プラットフォームで単体テスト可能。#753 §3.1）。
///
/// - **KC**: A マイクロパネル（`MR × KC` 要素）と B マイクロパネル（`KC × NR` 要素）が L1D に
///   共存し追い出し合わない条件から算出する。L1D の連想度は `sysctl` から取得できないため、
///   保守的に「L1D 実容量の半分」を予算とする（残りは C タイル・他の常駐データ・連想度由来の余裕分）。
/// - **MC**: A パネル（`MC × KC × 4B`）が L2 実容量の半分に収まる条件から算出する
///   （B パネルもコアクラスタ共有の L2 に常駐するため）。`MR` の倍数へ切り上げる。
/// - **NC**: L2 の残余容量から B パネル（`KC × NC × 4B`）が収まる上限を算出し、`NR` の倍数へ
///   切り上げる。NC=9600 は n>=4096 でのみ改善し n=2048 では劣化する実測（#749）と矛盾しないよう
///   [`NC_MAX`] でクランプする。
///
/// 各値は [`KC_MIN`]〜[`NC_MAX`] の範囲へクランプする。`None`（呼び出し元は
/// [`super::default_blocks`] へフォールバックする。受け入れ条件 3）を返す場合:
/// - `l1d_bytes`／`l2_bytes` が正当性検査範囲外、または `mr`／`nr` が 0。
/// - `mr`／`nr` に起因する中間計算（`mr + nr`・`F32_BYTES * (mr + nr)`・[`clamp_to_multiple`] 内の丸め）が
///   `usize` オーバーフローする。
/// - `mr`／`nr` が [`MC_MAX`]／[`NC_MAX`] を超え、[`clamp_to_multiple`] の切り下げ先が `0` になる。
pub(crate) fn compute_blocks(
    l1d_bytes: usize,
    l2_bytes: usize,
    mr: usize,
    nr: usize,
) -> Option<BlockSizes> {
    if mr == 0 || nr == 0 {
        return None;
    }
    if !(L1D_SANE_MIN..=L1D_SANE_MAX).contains(&l1d_bytes) {
        return None;
    }
    if !(L2_SANE_MIN..=L2_SANE_MAX).contains(&l2_bytes) {
        return None;
    }

    let l1_budget = l1d_bytes / 2;
    // `checked_add`／`checked_mul` で防御する（`mr`／`nr` の 0 排除だけでは
    // 上限未検証のため大きな値でオーバーフローしうる。オーバーフロー時は
    // `None` を返し呼び出し元のフォールバックへ委ねる）。
    let per_k_bytes = F32_BYTES.checked_mul(mr.checked_add(nr)?)?;
    if per_k_bytes == 0 {
        // `mr`／`nr` を 0 排除済みのため理論上到達しないが、`compute_blocks`
        // 全体の fail-closed 方針（0 除算防止）に合わせ明示的に拒否する。
        return None;
    }
    // KC は「L1D 実容量から算出できる理論上限」と「#749 実測で非劣化を確認済みの `super::KC`
    // （コンパイル時既定 256）」の小さい方をとる。KC の単独拡大は全サイズで劣化し、理論値
    // （M4 Max 代表値では KC≈1228）はその劣化域に張り付く。実測値へ係数を逆算すると機種固定化に
    // なるため、実測済みの上限をキャップとして課すだけに留める（小容量 L1D 環境では理論値が下回って縮む。
    // 実測未確認の「拡大」方向にのみキャップをかける）。
    let kc_theoretical = l1_budget / per_k_bytes;
    let kc = kc_theoretical.min(super::KC).clamp(KC_MIN, KC_MAX);

    let l2_budget = l2_bytes / 2;
    let kc_bytes = F32_BYTES.checked_mul(kc)?;
    if kc_bytes == 0 {
        return None;
    }
    // MC も KC と同じ理由（#749: 単独拡大が全サイズで劣化）で `super::MC`（現行既定 128）をキャップとする。
    // キャップは `clamp_to_multiple` の `max` 引数へ直接渡す: `mr` が `super::MC` の約数でない場合
    // （例: `Avx2Kernel` の `MR=6`）、`mc_raw` を先にキャップしてから `mr` の倍数へ丸めると
    // 丸め上げが `super::MC` を超えて着地する（132）。`max` として渡せば「丸め上げが `max` を超えたら
    // `max` 以下の倍数へ切り下げ、不可能なら `None`」の安全策が働き、`mc % mr == 0` と
    // `mc <= super::MC` が両立する（`MC_MAX` との `min` で `super::MC` の設定ミスにも安全側に倒す）。
    let mc_cap = super::MC.min(MC_MAX);
    let mc_raw = l2_budget / kc_bytes;
    let mc = clamp_to_multiple(mc_raw, MC_MIN, mc_cap, mr)?;

    // NC は MC/KC と異なり、NC 拡大（NC=9600）が n>=4096 で改善する実測（#749）のためキャップせず、
    // L2 残余（`l2_budget` は A 側の予算のため、B 側は残りの半分＝`l2_budget` 自体）から算出した
    // 理論値をそのまま採用する。`kc` が `super::KC`（256）へキャップされるため `kc_bytes` は固定され、
    // L2 実容量に比例して `nc_raw` が大きくなる（M4 Max 代表値では ≈ 8192）。n=2048 での NC 拡大の
    // 劣化（#749 §7 (iv)）とは非両立の可能性があるが、本番未結線のため形状（n）依存の扱いは実機計測で判断する。
    let nc_raw = l2_budget / kc_bytes;
    let nc = clamp_to_multiple(nc_raw, NC_MIN, NC_MAX, nr)?;

    Some(BlockSizes { mc, kc, nc })
}

/// `sysctlbyname` の書き戻し長 `len` と 8 バイトのゼロ初期化バッファ `buf` から `usize` を組み立てる
/// 純関数（FFI 呼び出し [`sysctl_ffi::read_usize`] から切り離し、全プラットフォームで単体テストできる。
/// `compute_blocks` と同じ設計方針。`mod tests` 参照）。
///
/// - 受理: 書き戻し長 `4`（`CTLTYPE_INT` 相当。`u32` として解釈し `usize` へ拡張）と `8`
///   （`CTLTYPE_QUAD` 相当。`u64`）のみ。それ以外は `compute_blocks` と同じ fail-closed 方針で `None`。
/// - 前提: 対象は Darwin/aarch64（リトルエンディアン）のみのため `from_le_bytes` で組み立てる。
///   `4` の分岐では未使用の上位 4 バイトが `0` である前提に依らず、先頭 4 バイトのみを読む。
fn assemble_cache_value_le(buf: [u8; 8], len: usize) -> Option<usize> {
    match len {
        4 => {
            let mut b4 = [0u8; 4];
            b4.copy_from_slice(&buf[..4]);
            Some(u32::from_le_bytes(b4) as usize)
        }
        8 => Some(u64::from_le_bytes(buf) as usize),
        _ => None,
    }
}

/// `sysctlbyname`（macOS/BSD 系 libSystem が提供する標準 API）による
/// L1D／L2 実測値の読み取り（`cfg(target_os = "macos")` 限定）。
///
/// 追加クレート依存を使わない理由: `libc` は許容 9 区分
/// （`.claude/rules/deps-policy.md`）外であり、`sysctlbyname` は macOS
/// 実行環境に常にリンクされている libSystem の C ABI 関数のため、
/// `objc2` 系（`cfg(target_os = "macos")` 限定の許容依存）と同様に
/// `extern "C"` の自前宣言で足りる（#749 時点の実装〈PR #766・撤去済み〉
/// と同方式）。
#[cfg(target_os = "macos")]
mod sysctl_ffi {
    use std::ffi::{CString, c_char, c_int, c_void};

    // SAFETY: この `extern "C"` 宣言は macOS/BSD 系 libSystem が公開する
    // 標準 API `sysctlbyname`（`<sys/sysctl.h>`、`man 3 sysctlbyname`）の
    // シグネチャと一致させている: 戻り値は `c_int`（0 は成功、非 0 はエラー。
    // errno 相当）、引数は `name: *const c_char`（NUL 終端文字列）・
    // `oldp: *mut c_void`／`oldlenp: *mut usize`（読み取り先バッファと
    // その長さ、in/out）・`newp: *mut c_void`／`newlen: usize`（書き込み
    // 値、本モジュールでは常に null／0 で読み取り専用呼び出しに限定）で、
    // C ABI 上の型幅・呼び出し規約（`extern "C"`）は libSystem のヘッダ
    // 定義と 1:1 対応する。シンボルは全 macOS 実行環境に常にリンクされる
    // libSystem が提供するため動的ロード不要で解決可能（`cfg(target_os =
    // "macos")` 限定でのみコンパイルされ、他 OS では宣言自体が存在しない）。
    // 個々の呼び出し引数の安全性（ポインタ有効性・長さ整合）は呼び出し側
    // `read_usize` の SAFETY コメントを参照。
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    /// 指定した sysctl 名の `usize` 値を読む。取得失敗（戻り値 != 0）・書き戻し長が 4／8 バイト
    /// いずれでもない・値 0 は `None`（外部入力の検証。OWASP A03・`.claude/rules/security.md`）。
    ///
    /// `hw.perflevel0.*cachesize` 系ノードは `CTLTYPE_INT`（4 バイト）でありうるため、8 バイトの
    /// ゼロ初期化バッファへ読み、書き戻し長 4／8 双方を [`super::assemble_cache_value_le`]
    /// （FFI から独立した純関数。単体テスト対象）で解釈する。
    pub(super) fn read_usize(name: &str) -> Option<usize> {
        // `sysctlbyname` は NUL 終端 C 文字列を要求する契約
        // （`man 3 sysctlbyname`）。`name` に埋め込み NUL が含まれる
        // 呼び出しは本モジュール内の固定文字列のみのため到達しないが、
        // `CString::new` は防御的に検査してから変換する。
        let cname = CString::new(name).ok()?;
        let mut buf = [0u8; 8];
        let mut len = buf.len();
        // SAFETY: `cname` はこの呼び出しの生存期間中有効な NUL 終端 C
        // 文字列。`oldp` は `buf.len()`（8 バイト）ちょうどの有効な書き込み
        // 先（ローカル配列 `buf` の先頭アドレス）で、`oldlenp` にその長さを
        // 渡す（`sysctlbyname` の「呼び出し前に `*oldlenp` へバッファ長を
        // 設定する」契約）。ノードが `CTLTYPE_INT`（4 バイト）でも
        // `CTLTYPE_QUAD`（8 バイト）でも `oldp` の書き込み先は 8 バイト
        // 分確保済みのため書き込み超過は起こらない。`newp` は null・
        // `newlen` は 0 とし「値を変更しない読み取り専用呼び出し」の契約を
        // 満たす。戻り値・書き戻された `len` は呼び出し直後に検査する。
        // FFI 境界の `unsafe` はこの 1 箇所に限定する
        // （`.claude/rules/coding-rust.md`「`unsafe` は FFI 境界等の必要
        // 最小限に留め、理由をコメントで明記」）。
        let ret = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                buf.as_mut_ptr() as *mut c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if ret != 0 {
            return None;
        }
        let value = super::assemble_cache_value_le(buf, len)?;
        if value == 0 {
            return None;
        }
        Some(value)
    }
}

/// Apple Silicon の P コア（`hw.perflevel0`。高性能クラスタ）の L1D／L2
/// 実測値（バイト）を読む。E コア（`hw.perflevel1`）は対象外
/// （`gemm_blis` の実行時 ISA ディスパッチ〈#185〉・マイクロカーネル選定は
/// P コア想定でチューニングされている。#481 §3 と同じ前提）。
#[cfg(target_os = "macos")]
fn read_cache_sizes() -> Option<(usize, usize)> {
    let l1d = sysctl_ffi::read_usize("hw.perflevel0.l1dcachesize")?;
    let l2 = sysctl_ffi::read_usize("hw.perflevel0.l2cachesize")?;
    Some((l1d, l2))
}

/// macOS 以外は sysctl 経路自体を持たないため常に `None`
/// （[`detected_blocks`] が [`super::default_blocks`] へフォールバックする）。
#[cfg(not(target_os = "macos"))]
fn read_cache_sizes() -> Option<(usize, usize)> {
    None
}

/// プロセス内で 1 回だけ [`read_cache_sizes`] を評価しキャッシュする
/// （`sysctl` はプロセス生存期間中不変のため呼び出しごとの再取得は不要）。
static CACHE_SIZES: OnceLock<Option<(usize, usize)>> = OnceLock::new();

fn detected_cache_sizes() -> Option<(usize, usize)> {
    *CACHE_SIZES.get_or_init(read_cache_sizes)
}

/// 実行時検出した L1D／L2 実測値から [`compute_blocks`] で MC/KC/NC を
/// 算出する（非 macOS・sysctl 失敗・算出不能時は [`super::default_blocks`]
/// へフォールバック。受け入れ条件 3）。
///
/// 本番未結線（モジュールドキュメント参照）。テスト専用パラメータ化入口・
/// 実機 A/B ハーネスから `mr`／`nr` に対象マイクロカーネルの
/// [`super::microkernel::Microkernel::MR`]／`NR` を渡して呼ぶ想定。
pub(crate) fn detected_blocks(mr: usize, nr: usize) -> BlockSizes {
    detected_cache_sizes()
        .and_then(|(l1d, l2)| compute_blocks(l1d, l2, mr, nr))
        .unwrap_or_else(super::default_blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_blocks_apple_m4_max_like_values_stays_within_clamp_bounds() {
        // Apple M4 Max P コア相当の代表値（L1D=192KiB・L2=16MiB。#481 §3）。
        // NEON 既定カーネル（MR=8・NR=12。#559）で算出する。
        let blocks = compute_blocks(192 * 1024, 16 * 1024 * 1024, 8, 12)
            .expect("正当な範囲の値は Some を返すはず");
        assert!((KC_MIN..=KC_MAX).contains(&blocks.kc));
        assert!((MC_MIN..=MC_MAX).contains(&blocks.mc));
        assert!((NC_MIN..=NC_MAX).contains(&blocks.nc));
        // MC は MR（8）の倍数へ丸めている。
        assert_eq!(blocks.mc % 8, 0);
        assert_eq!(blocks.nc % 12, 0);
    }

    #[test]
    fn compute_blocks_m4_max_like_values_kc_mc_cap_to_current_defaults() {
        // M4 Max P コア相当（L1D=192KiB・L2=16MiB・NEON MR=8/NR=12）では理論値（KC≈1228・MC≈1024 相当）が
        // キャップを上回るため、`.min(super::KC)`／`.min(super::MC)` が効いて `kc == super::KC`（256）・
        // `mc == super::MC`（128）へ一致することを明示的に固定する
        // （range 内であることしか見ない上のテストは、キャップを削除しても pass する）。
        let blocks = compute_blocks(192 * 1024, 16 * 1024 * 1024, 8, 12)
            .expect("正当な範囲の値は Some を返すはず");
        // `mod tests` は `cache_params` の子モジュールのため、`super` は
        // `cache_params` を指す（`KC`／`MC` の定義元 `gemm_blis` ではない）。
        // `cache_params` 本体（`mod tests` の外）の `super::KC` と異なり、
        // ここでは `super::super::KC` で `gemm_blis::KC` を参照する。
        assert_eq!(
            blocks.kc,
            super::super::KC,
            "kc は super::KC へキャップされるはず"
        );
        assert_eq!(
            blocks.mc,
            super::super::MC,
            "mc は super::MC へキャップされるはず"
        );
    }

    #[test]
    fn compute_blocks_nc_grows_monotonically_with_l2_capacity() {
        // NC はキャップなしで L2 実容量に比例して動的に算出される。L2 サイズが異なる 2 ケース
        // （4 MiB と 16 MiB。KC/MC は上記キャップで両ケースとも `super::KC`／`super::MC` に
        // 収束するため、NC の差分のみが L2 容量差を反映する）で NC が単調増加することを固定する。
        let small_l2 = compute_blocks(192 * 1024, 4 * 1024 * 1024, 8, 12)
            .expect("正当な範囲の値は Some を返すはず");
        let large_l2 = compute_blocks(192 * 1024, 16 * 1024 * 1024, 8, 12)
            .expect("正当な範囲の値は Some を返すはず");
        assert!(
            large_l2.nc > small_l2.nc,
            "L2 実容量が大きいほど nc も大きくなるはず（small={}, large={}）",
            small_l2.nc,
            large_l2.nc
        );
    }

    #[test]
    fn compute_blocks_rejects_zero_mr_or_nr() {
        assert!(compute_blocks(192 * 1024, 16 * 1024 * 1024, 0, 12).is_none());
        assert!(compute_blocks(192 * 1024, 16 * 1024 * 1024, 8, 0).is_none());
    }

    #[test]
    fn compute_blocks_rejects_zero_cache_sizes() {
        assert!(compute_blocks(0, 16 * 1024 * 1024, 8, 12).is_none());
        assert!(compute_blocks(192 * 1024, 0, 8, 12).is_none());
    }

    #[test]
    fn compute_blocks_rejects_implausibly_small_cache_sizes() {
        // 正当性検査範囲（[`L1D_SANE_MIN`]／[`L2_SANE_MIN`]）を下回る値は
        // sysctl の異常値（破損・不正取得）とみなし拒否する。
        assert!(compute_blocks(64, 16 * 1024 * 1024, 8, 12).is_none());
        assert!(compute_blocks(192 * 1024, 4096, 8, 12).is_none());
    }

    #[test]
    fn compute_blocks_rejects_implausibly_large_cache_sizes() {
        // 正当性検査範囲（[`L1D_SANE_MAX`]／[`L2_SANE_MAX`]）を超える値は
        // 非現実的（sysctl の異常値・将来の桁違いなハードウェア変化）と
        // みなし拒否する（0 値検査だけでは捉えられない fail-closed 契約）。
        assert!(compute_blocks(64 * 1024 * 1024, 16 * 1024 * 1024, 8, 12).is_none());
        assert!(compute_blocks(192 * 1024, 1024 * 1024 * 1024, 8, 12).is_none());
    }

    #[test]
    fn compute_blocks_clamped_mc_nc_stay_multiples_for_non_divisor_mr_nr() {
        // `MC_MIN`／`NC_MIN`（64／256）は `mr`／`nr` が 7 のような非自明な値のとき倍数にならない。
        // クランプが効く状況（L2 実容量を極端に大きくし `mc_raw`／`nc_raw` を `MC_MAX`／`NC_MAX` へ
        // 張り付かせる）でも `mc`／`nc` が `mr`／`nr` の倍数であるという契約が成立し続けることを検証する
        // （M4 Max 相当値〈MR=8・NR=12〉は上限がたまたま倍数のため、非自明な `mr`／`nr` でないと検出できない）。
        let blocks = compute_blocks(192 * 1024, 1024 * 1024 * 1024 / 8, 7, 13)
            .or_else(|| compute_blocks(192 * 1024, L2_SANE_MAX, 7, 13))
            .expect("正当な範囲の値は Some を返すはず");
        assert_eq!(blocks.mc % 7, 0, "mc={} は mr=7 の倍数ではない", blocks.mc);
        assert_eq!(
            blocks.nc % 13,
            0,
            "nc={} は nr=13 の倍数ではない",
            blocks.nc
        );
        assert!((MC_MIN..=MC_MAX).contains(&blocks.mc));
        assert!((NC_MIN..=NC_MAX).contains(&blocks.nc));
    }

    /// 回帰: `mr` が `super::MC`（128）の約数でない場合（`Avx2Kernel` の `MR=6`。丸め上げで 132 になり
    /// 非劣化キャップを超えうる）でも `mc <= super::MC` が常に成立することを、L2 実容量を
    /// 極端に大きくして `mc_raw` をキャップへ張り付かせた状態で検証する。
    #[test]
    fn compute_blocks_mc_never_exceeds_non_degradation_cap_for_non_divisor_mr() {
        // AVX2 マイクロカーネル実値（MR=6・NR=16）を使う。L2 を
        // `L2_SANE_MAX` まで大きくし `mc_raw` が確実に `super::MC` へ
        // 張り付く（キャップされる）状況を作る。
        let blocks = compute_blocks(192 * 1024, L2_SANE_MAX, 6, 16)
            .expect("正当な範囲の値は Some を返すはず");
        assert!(
            blocks.mc <= super::super::MC,
            "mc={} は非劣化キャップ super::MC={} を超えている（#794 レビュー指摘の回帰）",
            blocks.mc,
            super::super::MC
        );
        assert_eq!(blocks.mc % 6, 0, "mc={} は mr=6 の倍数ではない", blocks.mc);
        assert!((MC_MIN..=MC_MAX).contains(&blocks.mc));
    }

    #[test]
    fn compute_blocks_small_l1d_clamps_kc_to_minimum() {
        // L1D 実容量が小さいほど算出 KC は縮むが、KC_MIN を下回らない
        // （マイクロカーネル 1 反復あたりの演算密度を落としすぎない下限）。
        let blocks = compute_blocks(L1D_SANE_MIN, 16 * 1024 * 1024, 8, 12).unwrap();
        assert_eq!(blocks.kc, KC_MIN);
    }

    #[test]
    fn compute_blocks_rejects_mr_nr_overflowing_intermediate_arithmetic() {
        // `mr`／`nr` は 0 のみ検査で上限を検査しないため、`mr + nr`（`checked_add`）・
        // `F32_BYTES * (mr + nr)`（`checked_mul`）が `usize` オーバーフローする組み合わせがありうる。
        // `usize::MAX` に近い `mr`／`nr` で `None`（fail-closed。呼び出し元は `default_blocks()` へ
        // フォールバック）を返すことを検証する。
        assert!(compute_blocks(192 * 1024, 16 * 1024 * 1024, usize::MAX, 1).is_none());
        assert!(
            compute_blocks(
                192 * 1024,
                16 * 1024 * 1024,
                usize::MAX / 2,
                usize::MAX / 2 + 2
            )
            .is_none()
        );
        // `clamp_to_multiple` 側（`round_up_to_multiple` の `checked_mul`）
        // も同様に防御されていることを、`mc_raw`／`nc_raw` が確実にクランプ
        // される極端に大きな L2 実容量と、それ自体は `mr + nr` を
        // オーバーフローさせない範囲の巨大な `mr` の組み合わせで検証する。
        assert!(compute_blocks(192 * 1024, L2_SANE_MAX, usize::MAX / 4, 12).is_none());
    }

    #[test]
    fn compute_blocks_rejects_mr_exceeding_mc_max_without_overflow() {
        // `mr = 2048` は `usize` オーバーフローを起こさないが `MC_MAX = 1024` を超え、
        // `(MC_MAX / mr) * mr == 0` を `Some(mc = 0)` として返すと「0 以外の MR/NR と正当な容量なら
        // 有効なブロックサイズを返す」契約に反する。将来より大きな MR/NR を足した際の回帰を防ぐため
        // `None`（fail-closed）を返すことを固定する。
        assert!(compute_blocks(192 * 1024, 16 * 1024 * 1024, 2048, 12).is_none());
        // 同じ理由で NC 側（`nr` が `NC_MAX = 16384` を超える場合）も
        // `None` を返すことを検証する。
        assert!(compute_blocks(192 * 1024, 16 * 1024 * 1024, 8, 32768).is_none());
    }

    /// [`detected_blocks`] は非 macOS・sysctl 失敗時に必ず [`super::default_blocks`] 相当の
    /// 非ゼロ値を返す（受け入れ条件 3。Linux CI 上でこのフォールバック経路を実行し続け、
    /// 本モジュールが常に不活性なデッドコードに陥っていないことを検証する）。
    #[test]
    fn detected_blocks_returns_valid_block_sizes_on_any_platform() {
        let blocks = detected_blocks(8, 12);
        assert!(blocks.mc > 0 && blocks.kc > 0 && blocks.nc > 0);
    }

    /// `hw.perflevel0.*cachesize` 系ノードが `CTLTYPE_INT`（4 バイト）で書き戻された場合でも
    /// 正しく解釈できることを FFI を経由せず検証する。
    #[test]
    fn assemble_cache_value_le_accepts_4_byte_ctltype_int() {
        // 192 * 1024 = 196608 (0x00030000) を 4 バイト・リトルエンディアンで格納。
        let mut buf = [0u8; 8];
        buf[..4].copy_from_slice(&192u32.wrapping_mul(1024).to_le_bytes());
        assert_eq!(assemble_cache_value_le(buf, 4), Some(192 * 1024));
    }

    /// 8 バイト（`CTLTYPE_QUAD` 相当）の書き戻しは受理する。
    #[test]
    fn assemble_cache_value_le_accepts_8_byte_ctltype_quad() {
        let value: usize = 16 * 1024 * 1024;
        let buf = (value as u64).to_le_bytes();
        assert_eq!(assemble_cache_value_le(buf, 8), Some(value));
    }

    /// 4／8 以外の書き戻し長は fail-closed で `None`（`compute_blocks` と
    /// 同じ方針。異常値をそのまま数値として解釈しない）。
    #[test]
    fn assemble_cache_value_le_rejects_other_lengths() {
        let buf = [0u8; 8];
        assert!(assemble_cache_value_le(buf, 0).is_none());
        assert!(assemble_cache_value_le(buf, 1).is_none());
        assert!(assemble_cache_value_le(buf, 3).is_none());
        assert!(assemble_cache_value_le(buf, 5).is_none());
        assert!(assemble_cache_value_le(buf, 7).is_none());
    }
}
