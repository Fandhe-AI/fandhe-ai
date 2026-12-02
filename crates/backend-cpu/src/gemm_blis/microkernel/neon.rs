//! aarch64 NEON マイクロカーネル（既定 MR=8×NR=12・24 accumulator、`vfmaq_laneq_f32`）。
//!
//! `cfg(target_arch = "aarch64")` 限定。NEON は aarch64 のベースライン ISA で常時利用できるため、`super::avx2` と
//! 異なり `target_feature` によるコンパイル時分岐は不要。x86_64 開発環境では `cargo check --target
//! aarch64-unknown-linux-gnu` のコンパイル検証に留め、実機実行は `#[ignore]` テストへ委ねる
//! （`.claude/rules/coding-rust.md` 実機分離方針）。
//!
//! ## 構成
//!
//! - MR=8×NR=12: acc 24 本 + B 3 本 + A 2 本 = 29 本で v0〜v31 に収まる（BLIS armv8a sgemm の 8×12）。
//!   A/B 実測用に firestorm 型変種 [`kernel_12x8`] を併設する。
//! - A オペランドはレーン選択 FMA（`FMLA v.4s, v.4s, v.s[lane]`）: `super::super::pack::pack_a` が A パネルを
//!   p-major・mr 方向連続で packing するため、p ごとに `vld1q_f32` 2 回（8 行）でロードしレーンを直接 FMA へ渡せ、
//!   DUP とスカラーロードを省ける。
//! - k=4 アンロール＋ソフトウェアパイプライン: [`kernel`]・[`kernel_12x8`] は主ループ（`k_iter = k/4`）と
//!   端数ループ（`k_left = k%4`）に分け、次ステップのロードを直前ステップの FMA 列の合間へ先出し発行する。
//!   先読みはチャンク内（p〜p+3）に限り `p + 3 <= k_main - 1 < kc_len` が常に成り立つため `kc_len` 範囲を超えない
//!   （REQ-8）。先読みで一時的に 32 本を超えてスピルしうる（スピル有無・実効性能は実機でのみ計測できる）。
//!
//! ## 数値契約（REQ-2）
//!
//! `vfmaq_laneq_f32(acc, b, a, LANE)` は `acc + b * a[LANE]` の単一 fused multiply-add。C 各要素の演算順序
//! （p 昇順の FMA 連鎖・レーン間縮約なし・行 i 昇順）はタイル形状・アンロール・ロード発行位置に依らず不変で、
//! [`super::scalar::kernel`]・`super::avx2` と丸めが同一になる。`gemm_blis_parity` テストで bit 完全一致を検証する
//! （実機の環境ゲートは `docs/perf/cpu-gemm-neon-mr8-nr12.md`・`cpu-gemm-neon-k4-unroll.md`）。

//! ## B 側レーン参照 FMA 変種
//!
//! [`kernel`]（既定）・[`kernel_12x8`] は `vfmaq_laneq_f32` のレーン参照オペランドを **A 側**に割り当てる
//! （`acc + b * a[LANE]`、acc は行優先）。gemm crate・matrixmultiply が採る **B 側**参照
//! （`acc + a * b[LANE]`）では、アキュムレータは列優先（`acc[j][h]` = C の列 j・行 4h..4h+4）へ転置される。
//!
//! - `compute_b_laneq` の `compute`（既定）との bit 完全一致は**有限値の乗数に限る**: 両オペランドが NaN の
//!   とき、どちらの NaN を返すかは実装依存（IEEE-754-2008 §6.2）で、乗数順を入れ替える本変種が同じ規則に
//!   従う保証はない。NaN 入力の一致は主張せず、`compute_b_laneq_nan_input_does_not_panic` が
//!   パニックしないことだけを確認する。呼び出し元（`super::NeonBLaneqKernel` 経由の A/B 計測専用）が
//!   NaN を含むタイルで bit 一致を前提にしてはならない。
//! - C は row-major、acc は列優先のため入口ロード・出口ストアで転置が要る。`compute_b_laneq` はスカラーの
//!   gather/scatter（スタック上 `[f32; 4]` 経由）、`compute_b_laneq_vec`は
//!   `vtrn1q_f32`/`vtrn2q_f32`/`vtrn1q_f64`/`vtrn2q_f64` による in-register 4×4 転置（`transpose_4x4`）で行う。
//!   転置はデータ移動のみ（丸めなし）のため、両者は NaN を含む全入力で bit 完全一致する。
//! - k ループ本体は `b_laneq_k_loop` を共有し、A/B ロードは `vld1q_f32_x2`（A: 8 行）・`vld1q_f32_x3`
//!   （B: 12 列）の複数レジスタ同時ロード、k=4 アンロール＋ソフトウェアパイプラインは `compute` と同型。
//! - [`kernel`]・[`kernel_with_ldc`]・[`kernel_12x8`] は本変種で変更しない（A/B 比較の基準）。
//!   既定ディスパッチ（[`super::NeonKernel`]）には接続せず（`super::NeonBLaneqKernel`／
//!   `super::NeonBLaneqVecKernel` 経由の A/B 計測専用）、実機での bit 一致・非劣化確認後に採否を判断する
//!   （fail-closed）。設計は `docs/perf/cpu-gemm-b-laneq-vec-transpose.md`。

use std::arch::aarch64::{
    float32x4_t, vfmaq_laneq_f32, vld1q_f32, vld1q_f32_x2, vld1q_f32_x3, vreinterpretq_f32_f64,
    vreinterpretq_f64_f32, vst1q_f32, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64,
};

/// マイクロカーネルタイルの行数（既定カーネル。BLIS armv8a 型）。
pub const MR: usize = 8;
/// マイクロカーネルタイルの列数（f32x4 レジスタ 3 本ぶん）。
pub const NR: usize = 12;

// [`super::super::gemm_blis_region`] の C タイルスタックバッファは
// `MAX_TILE`（256 要素）固定長で確保するため、コンパイル時に検査する
// （8*12=96 <= 256）。
const _: () = assert!(MR * NR <= 256);

// k ループのレーン展開（`fma_row!` 8 回展開）は MR=8（a0/a1 の 2 レジスタ・レーン 0..3 固定）・
// NR=12（b0/b1/b2 の 3 レジスタ固定）を前提にハードコードされている。この前提は暗黙のため、
// MR/NR を変更した場合にコンパイルエラーで検知できるようにする（検査を怠ると `assert_eq!(ap.len(), MR * kc_len)` は
// 通過したまま行の一部が計算から欠落し、実行時パニックなしに誤った結果を返しうる）。
const _: () = assert!(MR == 8 && NR == 12);

/// [`super::scalar::kernel`] と同一の累積契約（p 昇順・mul_add 連鎖）を NEON `vfmaq_laneq_f32`
/// （レーン選択 FMA）で実装する。C タイルをレーンごとに独立したレジスタへロードし、レーン間縮約を
/// 一切行わないため、`p` ごとの `a[p][i]・b[p][j]` への乗算順序はスカラー版と bit 完全一致する。
///
/// # `ldc` 契約
///
/// `c` は要素 `c[i*ldc+j]`（`i in 0..MR`・`j in 0..NR`）のみを読み書きする。完全タイル呼び出しでは
/// `ldc = n`（C の実列数）で C バッファへ直接、端タイル呼び出しでは `ldc = NR` で密パッキングされた
/// スタックバッファへアクセスする（[`super::Microkernel::run`] 契約と同一）。
///
/// # エラー
///
/// `ap.len() != MR * kc_len`／`bp.len() != kc_len * NR`（その積のオーバーフローを含む）・
/// `ldc < NR`／`c.len() < (MR - 1) * ldc + NR` はいずれも [`super::TileBoundsError`] として
/// `Result::Err` を返す（panic しない。本関数は外部の `Microkernel` 実装からも到達しうる公開入口のため）。
/// 以降の `unsafe` ロード／ストアはこの検査済み長さの範囲内でのみ行う。
///
/// # 公開 API
///
/// [`super::scalar::kernel_with_ldc`] 参照。本モジュールも同じ理由で `ldc = NR` 固定のシグネチャを
/// [`kernel`] として残す。
pub fn kernel_with_ldc(
    ap: &[f32],
    bp: &[f32],
    c: &mut [f32],
    ldc: usize,
    kc_len: usize,
) -> Result<(), super::TileBoundsError> {
    super::check_panel_lengths(MR, NR, kc_len, ap.len(), bp.len())?;
    super::check_c_tile_bounds(MR, NR, ldc, c.len())?;
    compute(ap, bp, c, ldc, kc_len);
    Ok(())
}

/// [`kernel_with_ldc`]／[`kernel`] 共通の演算本体（境界検査は呼び出し元の責務。
/// `Result` を `panic!` へ変換する経路をなくすため、検査ロジックと演算を分離している）。
fn compute(ap: &[f32], bp: &[f32], c: &mut [f32], ldc: usize, kc_len: usize) {
    // 入口検査により、ap・bp は panel 長ちょうど、c は最大アクセスオフセット `(MR-1)*ldc+NR-1` を含む長さが
    // 保証されている（完全タイルは `ldc = n` で C バッファへ直接、端タイルは `ldc = NR` でスタックバッファへ
    // アクセスする）。以下のロード／ストアはいずれもこの範囲内のオフセットに限定される:
    // - bp: p*NR, p*NR+4, p*NR+8..+12 の最大は p=kc_len-1 でも (kc_len-1)*NR+12 = bp.len() を超えない。
    // - ap: p*MR, p*MR+4..+8 の最大は p=kc_len-1 でも (kc_len-1)*MR+8 = ap.len() を超えない。
    // - c: i*ldc, i*ldc+4, i*ldc+8..+12 の最大は i=MR-1 でも (MR-1)*ldc+12 <= (MR-1)*ldc+NR
    //   （`ldc >= NR` を入口で保証済み）で c.len() 上界を超えない。
    // k=4 アンロール: 主ループは 4 刻みのチャンク内（p..p+3）のみ先読みし、チャンク先頭 p は 4 の倍数で
    // p+3 <= k_main-1 < kc_len が常に成り立つ。よって先読みロードも上記の上界証明の内側に収まる
    // （端数ループ k_main..kc_len も同一の 1 ステップ構造）。
    // NEON は aarch64 のベースライン機能で実行時検出は不要（本モジュールは `cfg(target_arch = "aarch64")` 限定）。
    unsafe {
        let mut acc: [[float32x4_t; 3]; MR] = std::array::from_fn(|i| {
            [
                vld1q_f32(c[i * ldc..].as_ptr()),
                vld1q_f32(c[i * ldc + 4..].as_ptr()),
                vld1q_f32(c[i * ldc + 8..].as_ptr()),
            ]
        });

        // レーン対応表: pack_a（`dst[p * mr + i]`。p-major・mr 方向連続）
        // により、a0 は行 0..3（レーン k = 行 k）・a1 は行 4..7（レーン
        // k = 行 4+k）を保持する。`vfmaq_laneq_f32::<LANE>(acc, b, a)` は
        // `acc + b * a[LANE]` のため、行 i (<4) は `(a0, i)`、行 i (>=4)
        // は `(a1, i-4)` を参照する。行 i 昇順・`[0]` → `[1]` → `[2]` の
        // 順・p 昇順の FMA 連鎖はいずれも旧 8×8 版・`vdupq_n_f32` 版と
        // 同一に保つ（bit 完全一致契約の前提。冒頭モジュールコメント参照）。
        macro_rules! fma_row {
            ($acc_i:expr, $a:expr, $lane:literal, $b0:expr, $b1:expr, $b2:expr) => {{
                $acc_i[0] = vfmaq_laneq_f32::<$lane>($acc_i[0], $b0, $a);
                $acc_i[1] = vfmaq_laneq_f32::<$lane>($acc_i[1], $b1, $a);
                $acc_i[2] = vfmaq_laneq_f32::<$lane>($acc_i[2], $b2, $a);
            }};
        }

        // ステップ p の A/B オペランドをまとめてロードする（k=4 アンロールの各段で共通利用）。
        // A の 8 行ぶんは 2 回の vld1q_f32 で一括ロードする（行 0..4 は a0、行 4..8 は a1）。
        macro_rules! load_step {
            ($p:expr) => {
                (
                    vld1q_f32(bp[$p * NR..].as_ptr()),
                    vld1q_f32(bp[$p * NR + 4..].as_ptr()),
                    vld1q_f32(bp[$p * NR + 8..].as_ptr()),
                    vld1q_f32(ap[$p * MR..].as_ptr()),
                    vld1q_f32(ap[$p * MR + 4..].as_ptr()),
                )
            };
        }

        // 主ループ（k_main = kc_len - kc_len%4）: 4 ステップ（p..p+3）を 1 チャンクとして展開する。
        // FMA 呼び出し順（p 昇順・行 0..8 昇順・[0]→[1]→[2]）は端数ループと完全に同一（bit 完全一致契約）。
        // 次ステップのロードは直前ステップの FMA 列の合間へ先出しし、ロードレイテンシを隠蔽する
        // （2 段ソフトウェアパイプライン。冒頭モジュールコメント参照）。
        let k_main = kc_len - (kc_len % 4);
        let mut p = 0;
        while p < k_main {
            let (b0_0, b1_0, b2_0, a0_0, a1_0) = load_step!(p);
            fma_row!(acc[0], a0_0, 0, b0_0, b1_0, b2_0);
            fma_row!(acc[1], a0_0, 1, b0_0, b1_0, b2_0);
            fma_row!(acc[2], a0_0, 2, b0_0, b1_0, b2_0);
            fma_row!(acc[3], a0_0, 3, b0_0, b1_0, b2_0);

            let (b0_1, b1_1, b2_1, a0_1, a1_1) = load_step!(p + 1);
            fma_row!(acc[4], a1_0, 0, b0_0, b1_0, b2_0);
            fma_row!(acc[5], a1_0, 1, b0_0, b1_0, b2_0);
            fma_row!(acc[6], a1_0, 2, b0_0, b1_0, b2_0);
            fma_row!(acc[7], a1_0, 3, b0_0, b1_0, b2_0);

            let (b0_2, b1_2, b2_2, a0_2, a1_2) = load_step!(p + 2);
            fma_row!(acc[0], a0_1, 0, b0_1, b1_1, b2_1);
            fma_row!(acc[1], a0_1, 1, b0_1, b1_1, b2_1);
            fma_row!(acc[2], a0_1, 2, b0_1, b1_1, b2_1);
            fma_row!(acc[3], a0_1, 3, b0_1, b1_1, b2_1);

            let (b0_3, b1_3, b2_3, a0_3, a1_3) = load_step!(p + 3);
            fma_row!(acc[4], a1_1, 0, b0_1, b1_1, b2_1);
            fma_row!(acc[5], a1_1, 1, b0_1, b1_1, b2_1);
            fma_row!(acc[6], a1_1, 2, b0_1, b1_1, b2_1);
            fma_row!(acc[7], a1_1, 3, b0_1, b1_1, b2_1);

            fma_row!(acc[0], a0_2, 0, b0_2, b1_2, b2_2);
            fma_row!(acc[1], a0_2, 1, b0_2, b1_2, b2_2);
            fma_row!(acc[2], a0_2, 2, b0_2, b1_2, b2_2);
            fma_row!(acc[3], a0_2, 3, b0_2, b1_2, b2_2);
            fma_row!(acc[4], a1_2, 0, b0_2, b1_2, b2_2);
            fma_row!(acc[5], a1_2, 1, b0_2, b1_2, b2_2);
            fma_row!(acc[6], a1_2, 2, b0_2, b1_2, b2_2);
            fma_row!(acc[7], a1_2, 3, b0_2, b1_2, b2_2);

            fma_row!(acc[0], a0_3, 0, b0_3, b1_3, b2_3);
            fma_row!(acc[1], a0_3, 1, b0_3, b1_3, b2_3);
            fma_row!(acc[2], a0_3, 2, b0_3, b1_3, b2_3);
            fma_row!(acc[3], a0_3, 3, b0_3, b1_3, b2_3);
            fma_row!(acc[4], a1_3, 0, b0_3, b1_3, b2_3);
            fma_row!(acc[5], a1_3, 1, b0_3, b1_3, b2_3);
            fma_row!(acc[6], a1_3, 2, b0_3, b1_3, b2_3);
            fma_row!(acc[7], a1_3, 3, b0_3, b1_3, b2_3);

            p += 4;
        }

        // 端数ループ（k_left = kc_len - k_main < 4）: 1 ステップ構造（REQ-8: 手動境界検査の省略禁止。
        // p < kc_len の範囲内であることは主ループ終了条件から自明）。
        while p < kc_len {
            let b0 = vld1q_f32(bp[p * NR..].as_ptr());
            let b1 = vld1q_f32(bp[p * NR + 4..].as_ptr());
            let b2 = vld1q_f32(bp[p * NR + 8..].as_ptr());
            let a0 = vld1q_f32(ap[p * MR..].as_ptr());
            let a1 = vld1q_f32(ap[p * MR + 4..].as_ptr());

            fma_row!(acc[0], a0, 0, b0, b1, b2);
            fma_row!(acc[1], a0, 1, b0, b1, b2);
            fma_row!(acc[2], a0, 2, b0, b1, b2);
            fma_row!(acc[3], a0, 3, b0, b1, b2);
            fma_row!(acc[4], a1, 0, b0, b1, b2);
            fma_row!(acc[5], a1, 1, b0, b1, b2);
            fma_row!(acc[6], a1, 2, b0, b1, b2);
            fma_row!(acc[7], a1, 3, b0, b1, b2);

            p += 1;
        }

        for (i, acc_i) in acc.iter().enumerate() {
            vst1q_f32(c[i * ldc..].as_mut_ptr(), acc_i[0]);
            vst1q_f32(c[i * ldc + 4..].as_mut_ptr(), acc_i[1]);
            vst1q_f32(c[i * ldc + 8..].as_mut_ptr(), acc_i[2]);
        }
    }
}

/// [`compute`] の B 側レーン参照変種（モジュール冒頭コメント参照）。境界検査は呼び出し元
/// （[`kernel_b_laneq_with_ldc`]）の責務で、本関数は検査済み長さの範囲内でのみ `unsafe` ロード／ストアを行う
/// （[`compute`] と同じ分離方針）。
fn compute_b_laneq(ap: &[f32], bp: &[f32], c: &mut [f32], ldc: usize, kc_len: usize) {
    // SAFETY: オフセット上界の証明は [`compute`] と同一の入口契約（呼び出し元が
    // `check_panel_lengths`／`check_c_tile_bounds` を通す）に基づく:
    // - bp: p*NR..p*NR+12 の最大は p=kc_len-1 でも (kc_len-1)*NR+12 = bp.len() を超えない
    //   （panel 長 = kc_len*NR 以上を `check_panel_lengths` が保証）。
    // - ap: p*MR..p*MR+8 の最大は p=kc_len-1 でも (kc_len-1)*MR+8 = ap.len() を超えない（同様に保証）。
    // - c: `(MR-1)*ldc+NR <= c.len()` が入口で保証済み。列優先アクセス `(4*h+r)*ldc+j`
    //   （r in 0..4・h in 0..2・j in 0..NR）の最大オフセットは r=3,h=1,j=NR-1 のとき
    //   `(MR-1)*ldc+NR-1 < c.len()` で、行優先の [`compute`] と同じ要素集合を走査するだけである。
    // - k=4 アンロールの先読み: 主ループはチャンク内（p..p+3、p は 4 の倍数）のみ先読みし、
    //   `k_main = kc_len - kc_len%4` のとき p+3 <= k_main-1 < kc_len が常に成り立つため上記上界の内側に収まる。
    // - intrinsic のポインタ: 入口の C ロードと主／端数ループの `vld1q_f32`／`vld1q_f32_x2`／`vld1q_f32_x3` は
    //   `.as_ptr()` から連続 4／8／12 要素を読むのみで、読み取り元は範囲内が証明済みの `ap`／`bp` か、
    //   スタック上の固定長配列 `lane: [f32; 4]` である。出口の `vst1q_f32` も `lane` への書き込みのみで、
    //   `c` へはスカラー代入で書き戻す（添字は上記 `(MR-1)*ldc+NR-1 < c.len()` の証明と同一集合）。
    //   `vfmaq_laneq_f32` はポインタを取らずレジスタのみを扱うため対象外。
    unsafe {
        // C タイルロード＋転置: acc[j][h] = C の列 j・行 4h..4h+4（[`compute`] の行優先 acc[i][g] =
        // C の行 i・列 4g..4g+4 とは転置の関係。冒頭コメント参照）。c は row-major で列方向が連続しないため、
        // スカラー gather で一時 `[f32; 4]` へ集めてから `vld1q_f32` する（unsafe 面を広げないための安全策）。
        let mut acc: [[float32x4_t; 2]; NR] = std::array::from_fn(|j| {
            std::array::from_fn(|h| {
                let mut lane = [0.0f32; 4];
                for (r, slot) in lane.iter_mut().enumerate() {
                    *slot = c[(4 * h + r) * ldc + j];
                }
                vld1q_f32(lane.as_ptr())
            })
        });

        b_laneq_k_loop(&mut acc, ap, bp, kc_len);

        // 出口ストア＋転置: acc[j][h]（列 j・行 4h..4h+4）を row-major の
        // `c[i*ldc+j]` へスカッタで書き戻す（入口ロードと対の転置）。
        for j in 0..NR {
            for h in 0..2 {
                let mut lane = [0.0f32; 4];
                vst1q_f32(lane.as_mut_ptr(), acc[j][h]);
                for (r, &v) in lane.iter().enumerate() {
                    c[(4 * h + r) * ldc + j] = v;
                }
            }
        }
    }
}

/// [`compute_b_laneq`]・[`compute_b_laneq_vec`] が共有する k ループ本体（FMA 連鎖・k=4 アンロール＋
/// ソフトウェアパイプライン・端数ループ）。両関数は C タイルの入口転置（row-major ↔ 列優先 acc）方式のみが
/// 異なり、`acc` を受け取った後は完全に同一のコードパスを通る（レジスタへ移された時点で acc の由来は
/// 区別されないため、この共有により両者の bit 完全一致契約〈冒頭モジュールコメント〉が構造的に保証される）。
///
/// # SAFETY
///
/// 呼び出し元（[`compute_b_laneq`]・[`compute_b_laneq_vec`]）がそれぞれの
/// 入口で証明済みの `ap`/`bp` オフセット上界（`p*MR..p*MR+8`・
/// `p*NR..p*NR+12`、最大 p=kc_len-1 でも各スライス長を超えない）を
/// そのまま引き継ぐ。`acc` はレジスタ内のみで完結し境界検査の対象外。
#[inline(always)]
unsafe fn b_laneq_k_loop(acc: &mut [[float32x4_t; 2]; NR], ap: &[f32], bp: &[f32], kc_len: usize) {
    // SAFETY: edition 2024 は `unsafe fn` 内であっても `#[target_feature]`
    // 付き intrinsic 呼び出しに明示 `unsafe {}` を要求するため本関数全体を包む（呼び出し元
    // [`compute_b_laneq`]／[`compute_b_laneq_vec`] の SAFETY 契約をそのまま引き継ぐのみで、
    // 追加の安全性条件はない）。
    unsafe {
        // レーン対応表: b0 は列 0..3（レーン k = 列 k）・b1 は列 4..7
        // （レーン k = 列 4+k）・b2 は列 8..11（レーン k = 列 8+k）。
        // `vfmaq_laneq_f32::<LANE>(acc, a, b)` は `acc + a * b[LANE]` の
        // ため、列 j (<4) は `(b0, j)`、列 j (4..8) は `(b1, j-4)`、
        // 列 j (8..12) は `(b2, j-8)` を参照する。列 j 昇順・行グループ
        // h 昇順（`[0]`→`[1]`）・p 昇順の FMA 連鎖を主・端数ループ通じて
        // 一貫させ、bit 完全一致契約（冒頭モジュールコメント）を保つ
        // （この契約は有限値の入力に限る。NaN 入力での [`compute`] との
        // bit 一致は主張しない。冒頭モジュールコメント §748 節参照）。
        macro_rules! fma_col {
            ($acc_j:expr, $b:expr, $lane:literal, $a0:expr, $a1:expr) => {{
                $acc_j[0] = vfmaq_laneq_f32::<$lane>($acc_j[0], $a0, $b);
                $acc_j[1] = vfmaq_laneq_f32::<$lane>($acc_j[1], $a1, $b);
            }};
        }

        // ステップ p の A/B オペランドをまとめてロードする。A の 8 行ぶんは `vld1q_f32_x2` の 1 命令
        // （`.0` = 行 0..4、`.1` = 行 4..8）、B の 12 列ぶんは `vld1q_f32_x3` の 1 命令
        // （`.0`/`.1`/`.2` = 列 0..4/4..8/8..12）で一括ロードする（複数レジスタ同時ロード）。
        macro_rules! load_step {
            ($p:expr) => {{
                let b = vld1q_f32_x3(bp[$p * NR..].as_ptr());
                let a = vld1q_f32_x2(ap[$p * MR..].as_ptr());
                (b.0, b.1, b.2, a.0, a.1)
            }};
        }

        // 主ループ（k_main = kc_len - kc_len%4）: [`compute`] と同型の
        // 4 ステップチャンク展開・先読みインターリーブ（2 段ソフトウェア
        // パイプライン。モジュール冒頭コメント参照）。FMA 呼び出し順
        // （p 昇順・列 0..12 昇順・[0]→[1]）は端数ループ・[`compute`] の
        // 行優先版と要素ごとの p 昇順連鎖という点で同一。
        let k_main = kc_len - (kc_len % 4);
        let mut p = 0;
        while p < k_main {
            let (b0_0, b1_0, b2_0, a0_0, a1_0) = load_step!(p);
            fma_col!(acc[0], b0_0, 0, a0_0, a1_0);
            fma_col!(acc[1], b0_0, 1, a0_0, a1_0);
            fma_col!(acc[2], b0_0, 2, a0_0, a1_0);
            fma_col!(acc[3], b0_0, 3, a0_0, a1_0);

            let (b0_1, b1_1, b2_1, a0_1, a1_1) = load_step!(p + 1);
            fma_col!(acc[4], b1_0, 0, a0_0, a1_0);
            fma_col!(acc[5], b1_0, 1, a0_0, a1_0);
            fma_col!(acc[6], b1_0, 2, a0_0, a1_0);
            fma_col!(acc[7], b1_0, 3, a0_0, a1_0);

            let (b0_2, b1_2, b2_2, a0_2, a1_2) = load_step!(p + 2);
            fma_col!(acc[8], b2_0, 0, a0_0, a1_0);
            fma_col!(acc[9], b2_0, 1, a0_0, a1_0);
            fma_col!(acc[10], b2_0, 2, a0_0, a1_0);
            fma_col!(acc[11], b2_0, 3, a0_0, a1_0);

            fma_col!(acc[0], b0_1, 0, a0_1, a1_1);
            fma_col!(acc[1], b0_1, 1, a0_1, a1_1);
            fma_col!(acc[2], b0_1, 2, a0_1, a1_1);
            fma_col!(acc[3], b0_1, 3, a0_1, a1_1);

            let (b0_3, b1_3, b2_3, a0_3, a1_3) = load_step!(p + 3);
            fma_col!(acc[4], b1_1, 0, a0_1, a1_1);
            fma_col!(acc[5], b1_1, 1, a0_1, a1_1);
            fma_col!(acc[6], b1_1, 2, a0_1, a1_1);
            fma_col!(acc[7], b1_1, 3, a0_1, a1_1);
            fma_col!(acc[8], b2_1, 0, a0_1, a1_1);
            fma_col!(acc[9], b2_1, 1, a0_1, a1_1);
            fma_col!(acc[10], b2_1, 2, a0_1, a1_1);
            fma_col!(acc[11], b2_1, 3, a0_1, a1_1);

            fma_col!(acc[0], b0_2, 0, a0_2, a1_2);
            fma_col!(acc[1], b0_2, 1, a0_2, a1_2);
            fma_col!(acc[2], b0_2, 2, a0_2, a1_2);
            fma_col!(acc[3], b0_2, 3, a0_2, a1_2);
            fma_col!(acc[4], b1_2, 0, a0_2, a1_2);
            fma_col!(acc[5], b1_2, 1, a0_2, a1_2);
            fma_col!(acc[6], b1_2, 2, a0_2, a1_2);
            fma_col!(acc[7], b1_2, 3, a0_2, a1_2);
            fma_col!(acc[8], b2_2, 0, a0_2, a1_2);
            fma_col!(acc[9], b2_2, 1, a0_2, a1_2);
            fma_col!(acc[10], b2_2, 2, a0_2, a1_2);
            fma_col!(acc[11], b2_2, 3, a0_2, a1_2);

            fma_col!(acc[0], b0_3, 0, a0_3, a1_3);
            fma_col!(acc[1], b0_3, 1, a0_3, a1_3);
            fma_col!(acc[2], b0_3, 2, a0_3, a1_3);
            fma_col!(acc[3], b0_3, 3, a0_3, a1_3);
            fma_col!(acc[4], b1_3, 0, a0_3, a1_3);
            fma_col!(acc[5], b1_3, 1, a0_3, a1_3);
            fma_col!(acc[6], b1_3, 2, a0_3, a1_3);
            fma_col!(acc[7], b1_3, 3, a0_3, a1_3);
            fma_col!(acc[8], b2_3, 0, a0_3, a1_3);
            fma_col!(acc[9], b2_3, 1, a0_3, a1_3);
            fma_col!(acc[10], b2_3, 2, a0_3, a1_3);
            fma_col!(acc[11], b2_3, 3, a0_3, a1_3);

            p += 4;
        }

        // 端数ループ（k_left = kc_len - k_main < 4）: [`compute`] と同型
        // の 1 ステップ構造（REQ-8: 手動境界検査の省略禁止。p < kc_len の
        // 範囲内であることは主ループ終了条件から自明）。
        while p < kc_len {
            let b = vld1q_f32_x3(bp[p * NR..].as_ptr());
            let a = vld1q_f32_x2(ap[p * MR..].as_ptr());
            let (b0, b1, b2, a0, a1) = (b.0, b.1, b.2, a.0, a.1);

            fma_col!(acc[0], b0, 0, a0, a1);
            fma_col!(acc[1], b0, 1, a0, a1);
            fma_col!(acc[2], b0, 2, a0, a1);
            fma_col!(acc[3], b0, 3, a0, a1);
            fma_col!(acc[4], b1, 0, a0, a1);
            fma_col!(acc[5], b1, 1, a0, a1);
            fma_col!(acc[6], b1, 2, a0, a1);
            fma_col!(acc[7], b1, 3, a0, a1);
            fma_col!(acc[8], b2, 0, a0, a1);
            fma_col!(acc[9], b2, 1, a0, a1);
            fma_col!(acc[10], b2, 2, a0, a1);
            fma_col!(acc[11], b2, 3, a0, a1);

            p += 1;
        }
    }
}

/// 4×4 の in-register 転置（NEON 標準技法。`vtrn1q_f32`/`vtrn2q_f32` で
/// 32 bit 単位のペア転置を行い、`f64` へ bit-cast してから
/// `vtrn1q_f64`/`vtrn2q_f64` で 64 bit（= f32 2 個ぶん）単位のペア転置を
/// 行うことで 4×4 全体の転置を得る。`vreinterpretq_*` は純粋な bit-cast、
/// `vtrn*` は要素の並べ替えのみで丸め演算を一切含まないため、入力が
/// 有限値・NaN・inf のいずれであっても全 32 bit を保存する（`compute_b_laneq_vec` の
/// bit 完全一致契約の基盤）。
///
/// `r0..r3` を行 0..4 とみなすと `[o0, o1, o2, o3]`（戻り値）は列
/// 0..4（各要素 `oj = (r0[j], r1[j], r2[j], r3[j])`）を返す。転置は
/// 対合（自己逆写像）であるため、同じ関数を [`compute_b_laneq_vec`] の
/// 入口（行→列）・出口（列→行）の両方へ適用できる。
#[inline(always)]
unsafe fn transpose_4x4(
    r0: float32x4_t,
    r1: float32x4_t,
    r2: float32x4_t,
    r3: float32x4_t,
) -> [float32x4_t; 4] {
    // SAFETY: edition 2024 は `unsafe fn` の内部であっても `#[target_feature]`
    // 付き intrinsic 呼び出しに明示 `unsafe {}` を要求する（呼び出し元の
    // unsafe fn 境界だけでは暗黙に許可されない）。本関数自体は呼び出し元
    // （[`compute_b_laneq_vec`]）が保証する SAFETY 契約をそのまま引き継ぐ
    // だけで、以下のブロック内に追加の安全性条件はない。
    unsafe {
        // 32 bit 単位のペア転置: t0=(a0,b0,a2,b2)・t1=(a1,b1,a3,b3)・
        // t2=(c0,d0,c2,d2)・t3=(c1,d1,c3,d3)（a=r0,b=r1,c=r2,d=r3）。
        let t0 = vtrn1q_f32(r0, r1);
        let t1 = vtrn2q_f32(r0, r1);
        let t2 = vtrn1q_f32(r2, r3);
        let t3 = vtrn2q_f32(r2, r3);

        // 64 bit（f32 ペア）単位のペア転置で残りの軸を揃える。f64 への
        // bit-cast は値の解釈を変えず、レーン幅を 32→64 bit にするための
        // 型変換に過ぎない（丸めなし）。
        let t0d = vreinterpretq_f64_f32(t0);
        let t1d = vreinterpretq_f64_f32(t1);
        let t2d = vreinterpretq_f64_f32(t2);
        let t3d = vreinterpretq_f64_f32(t3);

        let o0 = vreinterpretq_f32_f64(vtrn1q_f64(t0d, t2d));
        let o1 = vreinterpretq_f32_f64(vtrn1q_f64(t1d, t3d));
        let o2 = vreinterpretq_f32_f64(vtrn2q_f64(t0d, t2d));
        let o3 = vreinterpretq_f32_f64(vtrn2q_f64(t1d, t3d));

        [o0, o1, o2, o3]
    }
}

/// [`compute_b_laneq`] の C タイル転置をスカラー gather/scatter から `transpose_4x4` による
/// ベクトル化転置へ置き換えた候補（`docs/perf/cpu-gemm-b-laneq-vec-transpose.md`）。k ループ
/// （FMA 連鎖・アンロール・端数処理）は [`b_laneq_k_loop`] を通じて [`compute_b_laneq`] と完全に共有し、
/// 両関数の差分は C タイルの入口/出口転置方式のみである。
///
/// 転置はデータ移動のみ（丸めなし・NaN payload/符号も保存する bit-cast・置換のみ）のため、
/// [`compute_b_laneq`] とは NaN を含む全入力で bit 完全一致する
/// （`compute_b_laneq_vec_matches_compute_b_laneq_bit_exact_including_nan` で検証）。
/// [`compute`]（既定・A レーン参照）との bit 一致は `compute_b_laneq` と同じ乗数可換性の理由により
/// 有限値入力に限る（冒頭モジュールコメント参照）。
fn compute_b_laneq_vec(ap: &[f32], bp: &[f32], c: &mut [f32], ldc: usize, kc_len: usize) {
    // SAFETY: オフセット上界の証明は [`compute_b_laneq`] と同一
    // （呼び出し元が `check_panel_lengths`／`check_c_tile_bounds` を
    // 通す入口契約）。C タイルアクセスは 4 要素連続の行セグメント
    // `c[(4h+r)*ldc + 4g .. +4]`（h∈0..2・r∈0..4・g∈0..3）単位で、
    // 最大オフセットは r=3,h=1,g=2 のとき `(MR-1)*ldc + NR-1` に一致し、
    // [`compute`]／[`compute_b_laneq`] と同じ上界（`c.len()` 以内である
    // ことが `check_c_tile_bounds` 済み）に収まる。各 4 要素は row-major
    // レイアウトで連続しているため `vld1q_f32`／`vst1q_f32` で直接
    // ロード/ストアでき、スタック経由のスカラー gather/scatter を経ない
    // （[`compute_b_laneq`] からの差分）。k ループの上界は
    // [`b_laneq_k_loop`] の SAFETY コメントを参照。
    unsafe {
        // `acc[j][h]` は [`compute_b_laneq`] と同じ列優先レイアウト
        // （列 j・行 4h..4h+4）。ゼロ初期化してから入口転置ループで
        // 埋める（`vdupq_n_f32` 等の追加 intrinsic を避けるため
        // `float32x4_t` の 0 埋めは transpose 経由で得る代わりに、
        // 単純に転置結果をそのまま代入するループのみで済ませる）。
        let mut acc: [[float32x4_t; 2]; NR] =
            std::array::from_fn(|_| std::array::from_fn(|_| vld1q_f32([0.0f32; 4].as_ptr())));

        // 入口転置: 行グループ h（4 行単位。MR=8 固定につき h∈{0,1}が
        // モジュール冒頭 `assert!(MR == 8 && NR == 12)` で保証されるため
        // ループではなく明示 2 回展開とする）× 列グループ g（4 列単位）の
        // 6 ブロックそれぞれについて、row-major の 4 行（各 4 要素連続）
        // を直接ロードし `transpose_4x4` で列ベクトル 4 本へ変換して
        // `acc[4g+j][h]` へ格納する。
        for &h in &[0usize, 1] {
            let row_base = 4 * h;
            for g in 0..3 {
                let col_base = 4 * g;
                let r0 = vld1q_f32(c[row_base * ldc + col_base..].as_ptr());
                let r1 = vld1q_f32(c[(row_base + 1) * ldc + col_base..].as_ptr());
                let r2 = vld1q_f32(c[(row_base + 2) * ldc + col_base..].as_ptr());
                let r3 = vld1q_f32(c[(row_base + 3) * ldc + col_base..].as_ptr());
                let cols = transpose_4x4(r0, r1, r2, r3);
                acc[col_base][h] = cols[0];
                acc[col_base + 1][h] = cols[1];
                acc[col_base + 2][h] = cols[2];
                acc[col_base + 3][h] = cols[3];
            }
        }

        b_laneq_k_loop(&mut acc, ap, bp, kc_len);

        // 出口転置: 入口と対の変換（転置は対合のため同一関数を適用する
        // だけで列優先 acc → row-major C へ戻せる）。
        for &h in &[0usize, 1] {
            let row_base = 4 * h;
            for g in 0..3 {
                let col_base = 4 * g;
                let rows = transpose_4x4(
                    acc[col_base][h],
                    acc[col_base + 1][h],
                    acc[col_base + 2][h],
                    acc[col_base + 3][h],
                );
                vst1q_f32(c[row_base * ldc + col_base..].as_mut_ptr(), rows[0]);
                vst1q_f32(c[(row_base + 1) * ldc + col_base..].as_mut_ptr(), rows[1]);
                vst1q_f32(c[(row_base + 2) * ldc + col_base..].as_mut_ptr(), rows[2]);
                vst1q_f32(c[(row_base + 3) * ldc + col_base..].as_mut_ptr(), rows[3]);
            }
        }
    }
}

/// `compute_b_laneq_vec` の検査つき公開入口（[`kernel_b_laneq_with_ldc`] と同型・同じ `ldc` 契約）。
/// `super::super::dispatch_region` の既定駆動経路には接続しない（採否・実機実測は未決。
/// 未接続の間は `super::NeonBLaneqVecKernel` 経由の A/B 計測専用）。
pub fn kernel_b_laneq_vec_with_ldc(
    ap: &[f32],
    bp: &[f32],
    c: &mut [f32],
    ldc: usize,
    kc_len: usize,
) -> Result<(), super::TileBoundsError> {
    super::check_panel_lengths(MR, NR, kc_len, ap.len(), bp.len())?;
    super::check_c_tile_bounds(MR, NR, ldc, c.len())?;
    compute_b_laneq_vec(ap, bp, c, ldc, kc_len);
    Ok(())
}

/// [`kernel_b_laneq_vec_with_ldc`] の `ldc = NR` 密パッキング契約固定版
/// （[`kernel_b_laneq`] と同型。`#[cfg(test)]` 限定の理由も同一 —
/// [`super::NeonBLaneqVecKernel`] は `dispatch_region` の既定駆動経路に
/// 接続しない `gemm_blis::mod` の `#[cfg(test)]` A/B 計測テスト専用
/// トークンであり、本番ビルドへの到達可能経路を持たないため、対になる
/// 本関数も本番ビルドから完全に除外する）。
#[cfg(test)]
pub fn kernel_b_laneq_vec(ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
    assert!(
        super::panel_len_matches(ap.len(), MR, kc_len),
        "packed A panel length mismatch (or MR*kc_len overflow): ap.len()={}, MR={MR}, kc_len={kc_len}",
        ap.len()
    );
    assert!(
        super::panel_len_matches(bp.len(), kc_len, NR),
        "packed B panel length mismatch (or kc_len*NR overflow): bp.len()={}, kc_len={kc_len}, NR={NR}",
        bp.len()
    );
    assert_eq!(c_tile.len(), MR * NR, "C tile length mismatch");
    compute_b_laneq_vec(ap, bp, c_tile, NR, kc_len);
}

/// `compute_b_laneq` の検査つき公開入口（[`kernel_with_ldc`] と同型・同じ `ldc` 契約）。
/// `super::super::dispatch_region` の既定駆動経路には接続しない（実機での bit 一致・非劣化確認後に判断。
/// モジュール冒頭コメント参照）。`super::NeonBLaneqKernel` からのみ呼ばれる。
pub fn kernel_b_laneq_with_ldc(
    ap: &[f32],
    bp: &[f32],
    c: &mut [f32],
    ldc: usize,
    kc_len: usize,
) -> Result<(), super::TileBoundsError> {
    super::check_panel_lengths(MR, NR, kc_len, ap.len(), bp.len())?;
    super::check_c_tile_bounds(MR, NR, ldc, c.len())?;
    compute_b_laneq(ap, bp, c, ldc, kc_len);
    Ok(())
}

/// [`kernel_b_laneq_with_ldc`] の `ldc = NR` 密パッキング契約固定版（[`kernel`] と同型の `assert!` 検査。
/// `Result` を `panic!` へ変換する経路を作らないための独立関数。[`super::NeonBLaneqKernel::run`] から
/// 直接委譲される）。
///
/// ## `#[cfg(test)]` 限定
///
/// [`super::NeonBLaneqKernel`] は `gemm_blis::mod` の `#[cfg(test)]` A/B 計測専用で、本番の駆動経路
/// （`super::super::dispatch_region`）には接続されない。本関数が本番ビルドへコンパイルされると、
/// `assert!` で `panic!` する関数が「本番経路の panic 禁止」規約（`.claude/rules/coding-rust.md`・AGENTS.md）の
/// 対象として誤用されうるため、唯一の呼び出し元 [`super::NeonBLaneqKernel::run`] と対にして
/// `#[cfg(test)]` を付け、本番ビルドから除外する。
#[cfg(test)]
pub fn kernel_b_laneq(ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
    assert!(
        super::panel_len_matches(ap.len(), MR, kc_len),
        "packed A panel length mismatch (or MR*kc_len overflow): ap.len()={}, MR={MR}, kc_len={kc_len}",
        ap.len()
    );
    assert!(
        super::panel_len_matches(bp.len(), kc_len, NR),
        "packed B panel length mismatch (or kc_len*NR overflow): bp.len()={}, kc_len={kc_len}, NR={NR}",
        bp.len()
    );
    assert_eq!(c_tile.len(), MR * NR, "C tile length mismatch");
    compute_b_laneq(ap, bp, c_tile, NR, kc_len);
}

/// マイクロカーネルタイルの行数（12×8 変種。firestorm 型 A/B 対抗）。
pub const MR_12X8: usize = 12;
/// マイクロカーネルタイルの列数（12×8 変種。f32x4 レジスタ 2 本ぶん）。
pub const NR_12X8: usize = 8;

const _: () = assert!(MR_12X8 * NR_12X8 <= 256);
const _: () = assert!(MR_12X8 == 12 && NR_12X8 == 8);

/// Apple M1 系 firestorm コア向け A/B 対抗変種（12 行 × 8 列、acc 24 本
/// = 12 行 × 2 レジスタ、A 3 本・B 2 本 = 計 29 本で v0〜v31 に収まる）。
///
/// [`kernel`]（既定・8×12）との実機 A/B 計測専用であり、`super::super::dispatch_region` の駆動経路には
/// 接続しない（`crates/backend-cpu/src/gemm_blis/mod.rs` の `#[cfg(test)]` `mod tests` 経由の
/// A/B 計測テストからのみ呼ばれる）。
/// 累積契約（p 昇順・レーン間縮約なし）は [`kernel`] と同一であり、
/// `gemm_naive` との bit 完全一致が理論上成立する（実機未実測。
/// `docs/perf/cpu-gemm-neon-mr8-nr12.md` 参照）。
///
/// # Panics
///
/// `ap.len() != MR_12X8 * kc_len`／`bp.len() != kc_len * NR_12X8`／
/// `c_tile.len() != MR_12X8 * NR_12X8` のいずれかであればパニックする
/// （REQ-8 境界検査規約。[`kernel`] と同じ契約）。
pub fn kernel_12x8(ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
    // `ap`／`bp` の長さ検査は `checked_mul` 判定の [`super::panel_len_matches`] 経由に統一する
    // （未検査の乗算オーバーフローを防ぐ）。
    assert!(
        super::panel_len_matches(ap.len(), MR_12X8, kc_len),
        "packed A panel length mismatch (or MR_12X8*kc_len overflow): ap.len()={}, MR_12X8={MR_12X8}, kc_len={kc_len}",
        ap.len()
    );
    assert!(
        super::panel_len_matches(bp.len(), kc_len, NR_12X8),
        "packed B panel length mismatch (or kc_len*NR_12X8 overflow): bp.len()={}, kc_len={kc_len}, NR_12X8={NR_12X8}",
        bp.len()
    );
    assert_eq!(c_tile.len(), MR_12X8 * NR_12X8, "C tile length mismatch");

    // SAFETY: 直前の assert により ap は MR_12X8*kc_len 要素、bp は
    // kc_len*NR_12X8 要素、c_tile は MR_12X8*NR_12X8(=96) 要素ちょうど
    // であることが保証されている。以下のロード／ストアはいずれもこの
    // 範囲内のオフセットに限定される:
    // - bp: p*NR_12X8, p*NR_12X8+4 の最大は p=kc_len-1 でも
    //   (kc_len-1)*NR_12X8+8 = bp.len() を超えない。
    // - ap: p*MR_12X8, +4, +8..+12 の最大は p=kc_len-1 でも
    //   (kc_len-1)*MR_12X8+12 = ap.len() を超えない。
    // - c_tile: i*NR_12X8, i*NR_12X8+4 の最大は i=MR_12X8-1 でも
    //   (MR_12X8-1)*NR_12X8+8 = c_tile.len() を超えない。
    // k=4 アンロール: [`kernel`] と同一の理由で、主ループはチャンク内（p..p+3、p は 4 の倍数）のみ先読みし
    // p+3 <= k_main-1 < kc_len が常に成り立つため上記オフセット上界証明の内側に収まる（冒頭コメント参照）。
    // NEON は aarch64 のベースライン機能であり実行時検出は不要（本モジュール
    // が `cfg(target_arch = "aarch64")` 限定コンパイルであることが前提）。
    unsafe {
        let mut acc: [[float32x4_t; 2]; MR_12X8] = std::array::from_fn(|i| {
            [
                vld1q_f32(c_tile[i * NR_12X8..].as_ptr()),
                vld1q_f32(c_tile[i * NR_12X8 + 4..].as_ptr()),
            ]
        });

        // レーン対応表: a0 は行 0..3（レーン k = 行 k）・a1 は行 4..7
        // （レーン k = 行 4+k）・a2 は行 8..11（レーン k = 行 8+k）。
        // 行 i 昇順・`[0]` → `[1]` の順・p 昇順の FMA 連鎖は [`kernel`]
        // と同じ契約を保つ。
        macro_rules! fma_row {
            ($acc_i:expr, $a:expr, $lane:literal, $b0:expr, $b1:expr) => {{
                $acc_i[0] = vfmaq_laneq_f32::<$lane>($acc_i[0], $b0, $a);
                $acc_i[1] = vfmaq_laneq_f32::<$lane>($acc_i[1], $b1, $a);
            }};
        }

        // ステップ p の A/B オペランドをまとめてロードする（[`kernel`]
        // の `load_step!` と同型。A の 12 行ぶんは 3 回の vld1q_f32 で
        // 一括ロード（行 0..4 は a0、行 4..8 は a1、行 8..12 は a2）。
        macro_rules! load_step {
            ($p:expr) => {
                (
                    vld1q_f32(bp[$p * NR_12X8..].as_ptr()),
                    vld1q_f32(bp[$p * NR_12X8 + 4..].as_ptr()),
                    vld1q_f32(ap[$p * MR_12X8..].as_ptr()),
                    vld1q_f32(ap[$p * MR_12X8 + 4..].as_ptr()),
                    vld1q_f32(ap[$p * MR_12X8 + 8..].as_ptr()),
                )
            };
        }

        // 主ループ: [`kernel`] と同型の 4 ステップチャンク展開・先読みインターリーブ（冒頭モジュールコメント参照）。
        // FMA 呼び出し順（p 昇順・行 0..12 昇順・[0]→[1]）は端数ループと完全に同一。
        let k_main = kc_len - (kc_len % 4);
        let mut p = 0;
        while p < k_main {
            let (b0_0, b1_0, a0_0, a1_0, a2_0) = load_step!(p);
            fma_row!(acc[0], a0_0, 0, b0_0, b1_0);
            fma_row!(acc[1], a0_0, 1, b0_0, b1_0);
            fma_row!(acc[2], a0_0, 2, b0_0, b1_0);
            fma_row!(acc[3], a0_0, 3, b0_0, b1_0);

            let (b0_1, b1_1, a0_1, a1_1, a2_1) = load_step!(p + 1);
            fma_row!(acc[4], a1_0, 0, b0_0, b1_0);
            fma_row!(acc[5], a1_0, 1, b0_0, b1_0);
            fma_row!(acc[6], a1_0, 2, b0_0, b1_0);
            fma_row!(acc[7], a1_0, 3, b0_0, b1_0);

            let (b0_2, b1_2, a0_2, a1_2, a2_2) = load_step!(p + 2);
            fma_row!(acc[8], a2_0, 0, b0_0, b1_0);
            fma_row!(acc[9], a2_0, 1, b0_0, b1_0);
            fma_row!(acc[10], a2_0, 2, b0_0, b1_0);
            fma_row!(acc[11], a2_0, 3, b0_0, b1_0);

            fma_row!(acc[0], a0_1, 0, b0_1, b1_1);
            fma_row!(acc[1], a0_1, 1, b0_1, b1_1);
            fma_row!(acc[2], a0_1, 2, b0_1, b1_1);
            fma_row!(acc[3], a0_1, 3, b0_1, b1_1);

            let (b0_3, b1_3, a0_3, a1_3, a2_3) = load_step!(p + 3);
            fma_row!(acc[4], a1_1, 0, b0_1, b1_1);
            fma_row!(acc[5], a1_1, 1, b0_1, b1_1);
            fma_row!(acc[6], a1_1, 2, b0_1, b1_1);
            fma_row!(acc[7], a1_1, 3, b0_1, b1_1);
            fma_row!(acc[8], a2_1, 0, b0_1, b1_1);
            fma_row!(acc[9], a2_1, 1, b0_1, b1_1);
            fma_row!(acc[10], a2_1, 2, b0_1, b1_1);
            fma_row!(acc[11], a2_1, 3, b0_1, b1_1);

            fma_row!(acc[0], a0_2, 0, b0_2, b1_2);
            fma_row!(acc[1], a0_2, 1, b0_2, b1_2);
            fma_row!(acc[2], a0_2, 2, b0_2, b1_2);
            fma_row!(acc[3], a0_2, 3, b0_2, b1_2);
            fma_row!(acc[4], a1_2, 0, b0_2, b1_2);
            fma_row!(acc[5], a1_2, 1, b0_2, b1_2);
            fma_row!(acc[6], a1_2, 2, b0_2, b1_2);
            fma_row!(acc[7], a1_2, 3, b0_2, b1_2);
            fma_row!(acc[8], a2_2, 0, b0_2, b1_2);
            fma_row!(acc[9], a2_2, 1, b0_2, b1_2);
            fma_row!(acc[10], a2_2, 2, b0_2, b1_2);
            fma_row!(acc[11], a2_2, 3, b0_2, b1_2);

            fma_row!(acc[0], a0_3, 0, b0_3, b1_3);
            fma_row!(acc[1], a0_3, 1, b0_3, b1_3);
            fma_row!(acc[2], a0_3, 2, b0_3, b1_3);
            fma_row!(acc[3], a0_3, 3, b0_3, b1_3);
            fma_row!(acc[4], a1_3, 0, b0_3, b1_3);
            fma_row!(acc[5], a1_3, 1, b0_3, b1_3);
            fma_row!(acc[6], a1_3, 2, b0_3, b1_3);
            fma_row!(acc[7], a1_3, 3, b0_3, b1_3);
            fma_row!(acc[8], a2_3, 0, b0_3, b1_3);
            fma_row!(acc[9], a2_3, 1, b0_3, b1_3);
            fma_row!(acc[10], a2_3, 2, b0_3, b1_3);
            fma_row!(acc[11], a2_3, 3, b0_3, b1_3);

            p += 4;
        }

        // 端数ループ: [`kernel`] と同型の 1 ステップ構造。
        while p < kc_len {
            let b0 = vld1q_f32(bp[p * NR_12X8..].as_ptr());
            let b1 = vld1q_f32(bp[p * NR_12X8 + 4..].as_ptr());
            let a0 = vld1q_f32(ap[p * MR_12X8..].as_ptr());
            let a1 = vld1q_f32(ap[p * MR_12X8 + 4..].as_ptr());
            let a2 = vld1q_f32(ap[p * MR_12X8 + 8..].as_ptr());

            fma_row!(acc[0], a0, 0, b0, b1);
            fma_row!(acc[1], a0, 1, b0, b1);
            fma_row!(acc[2], a0, 2, b0, b1);
            fma_row!(acc[3], a0, 3, b0, b1);
            fma_row!(acc[4], a1, 0, b0, b1);
            fma_row!(acc[5], a1, 1, b0, b1);
            fma_row!(acc[6], a1, 2, b0, b1);
            fma_row!(acc[7], a1, 3, b0, b1);
            fma_row!(acc[8], a2, 0, b0, b1);
            fma_row!(acc[9], a2, 1, b0, b1);
            fma_row!(acc[10], a2, 2, b0, b1);
            fma_row!(acc[11], a2, 3, b0, b1);

            p += 1;
        }

        for (i, acc_i) in acc.iter().enumerate() {
            vst1q_f32(c_tile[i * NR_12X8..].as_mut_ptr(), acc_i[0]);
            vst1q_f32(c_tile[i * NR_12X8 + 4..].as_mut_ptr(), acc_i[1]);
        }
    }
}

/// [`kernel_with_ldc`] の後方互換ラッパー（`ldc = NR` 固定・密パッキング契約）。新規呼び出し元は
/// `ldc` を明示できる [`kernel_with_ldc`] を使うこと。
///
/// ## 戻り値
///
/// [`super::scalar::kernel`] 参照。`()` を返す必須シグネチャのため、`check_c_tile_bounds` の `Result` を
/// `panic!` へ変換する経路は持たず `compute` へ直接委譲する。`ap`／`bp` の長さは
/// `super::panel_len_matches`（`checked_mul` でオーバーフローも不一致として扱う）で検査し、
/// `c_tile.len() == MR * NR` の検査も `compute` への委譲前に行う（`compute` は生ポインタの NEON
/// ロード/ストアで範囲チェックを経ず、検査なしでは未定義動作に到達しうる）。
pub fn kernel(ap: &[f32], bp: &[f32], c_tile: &mut [f32], kc_len: usize) {
    assert!(
        super::panel_len_matches(ap.len(), MR, kc_len),
        "packed A panel length mismatch (or MR*kc_len overflow): ap.len()={}, MR={MR}, kc_len={kc_len}",
        ap.len()
    );
    assert!(
        super::panel_len_matches(bp.len(), kc_len, NR),
        "packed B panel length mismatch (or kc_len*NR overflow): bp.len()={}, kc_len={kc_len}, NR={NR}",
        bp.len()
    );
    assert_eq!(c_tile.len(), MR * NR, "C tile length mismatch");
    compute(ap, bp, c_tile, NR, kc_len);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift32 による疑似乱数ベクトル生成（テスト専用・本体非依存。
    /// [`super::avx2`] の同名関数のドキュメントコメント参照）。
    fn xorshift32_vec(seed: u32, len: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f64 / u32::MAX as f64) as f32
            })
            .collect()
    }

    /// 手計算 2x2（MR/NR=8 タイルの左上 2x2 のみ使用・残りはゼロ）で
    /// FMA 累積が正しいことを確認する（scalar.rs の同種テストと同じ
    /// ケース。aarch64 実機／エミュレーションでのみ実行される）。
    #[test]
    fn kernel_matches_hand_computed_subset() {
        let kc_len = 2;
        let mut ap = vec![0.0f32; MR * kc_len];
        let mut bp = vec![0.0f32; kc_len * NR];
        ap[0] = 1.0;
        ap[1] = 3.0;
        ap[MR] = 2.0;
        ap[MR + 1] = 4.0;
        bp[0] = 5.0;
        bp[1] = 6.0;
        bp[NR] = 7.0;
        bp[NR + 1] = 8.0;

        let mut c_tile = vec![0.0f32; MR * NR];
        kernel(&ap, &bp, &mut c_tile, kc_len);

        assert_eq!(c_tile[0], 19.0);
        assert_eq!(c_tile[1], 22.0);
        assert_eq!(c_tile[NR], 43.0);
        assert_eq!(c_tile[NR + 1], 50.0);
    }

    /// `ldc > NR`（完全タイル C 直接経路の想定）でも `ldc = NR` と bit 完全一致し、ギャップ列を
    /// 破壊しないことを検証する（scalar.rs／avx2.rs の同種テストと同一パターン）。
    #[test]
    fn kernel_with_larger_ldc_matches_tight_packing_and_preserves_gap() {
        let kc_len = 5;
        let ap = xorshift32_vec(0xE0FF_EE01, MR * kc_len);
        let bp = xorshift32_vec(0xE0FF_EE02, kc_len * NR);
        let c_init = xorshift32_vec(0xE0FF_EE03, MR * NR);

        let mut c_tight = c_init.clone();
        kernel_with_ldc(&ap, &bp, &mut c_tight, NR, kc_len).unwrap();

        let ldc = NR + 5;
        let sentinel = -777.0f32;
        let mut c_gapped = vec![sentinel; (MR - 1) * ldc + ldc];
        for i in 0..MR {
            c_gapped[i * ldc..i * ldc + NR].copy_from_slice(&c_init[i * NR..i * NR + NR]);
        }
        kernel_with_ldc(&ap, &bp, &mut c_gapped, ldc, kc_len).unwrap();

        for i in 0..MR {
            for j in 0..NR {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    c_tight[i * NR + j],
                    "ldc={ldc} 経路と ldc=NR 経路は bit 完全一致するはず（i={i}, j={j}）"
                );
            }
            for j in NR..ldc {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    sentinel,
                    "ギャップ列（i={i}, j={j}）は直接ストアで破壊されてはならない"
                );
            }
        }
    }

    /// `ldc < NR` は panic ではなく `Result::Err` として返る。
    #[test]
    fn kernel_rejects_ldc_smaller_than_nr() {
        let ap = vec![0.0f32; MR * 2];
        let bp = vec![0.0f32; 2 * NR];
        let mut c_tile = vec![0.0f32; MR * NR];
        let err = kernel_with_ldc(&ap, &bp, &mut c_tile, NR - 1, 2).unwrap_err();
        assert_eq!(
            err,
            super::super::TileBoundsError::LdcTooSmall {
                ldc: NR - 1,
                nr: NR
            }
        );
    }

    // --- B 側レーン参照 FMA 変種のローカル検証 ---
    //
    // 最重要ローカル検証は [`kernel_with_ldc`]（A レーン参照・既定）との bit 完全一致
    // （`compute_b_laneq_matches_compute_bit_exact`）である。既定カーネルは変更しないため、
    // 既存 3 テスト（手計算・ldc 拡張・ldc 過小エラー）は上にそのまま残す。

    /// 手計算 2x2（[`kernel_matches_hand_computed_subset`] と同一ケース）で
    /// [`kernel_b_laneq_with_ldc`] の FMA 累積が正しいことを確認する。
    #[test]
    fn kernel_b_laneq_matches_hand_computed_subset() {
        let kc_len = 2;
        let mut ap = vec![0.0f32; MR * kc_len];
        let mut bp = vec![0.0f32; kc_len * NR];
        ap[0] = 1.0;
        ap[1] = 3.0;
        ap[MR] = 2.0;
        ap[MR + 1] = 4.0;
        bp[0] = 5.0;
        bp[1] = 6.0;
        bp[NR] = 7.0;
        bp[NR + 1] = 8.0;

        let mut c_tile = vec![0.0f32; MR * NR];
        kernel_b_laneq_with_ldc(&ap, &bp, &mut c_tile, NR, kc_len).unwrap();

        assert_eq!(c_tile[0], 19.0);
        assert_eq!(c_tile[1], 22.0);
        assert_eq!(c_tile[NR], 43.0);
        assert_eq!(c_tile[NR + 1], 50.0);
    }

    /// [`kernel_b_laneq_with_ldc`]（B 側レーン参照・列優先 acc）は
    /// [`kernel_with_ldc`]（既定・A 側レーン参照・行優先 acc）と
    /// bit 完全一致する（冒頭モジュールコメント・[`compute_b_laneq`] のドキュメントで述べた
    /// FMA 乗数可換性による契約のローカル検証）。
    /// k%4 の剰余（0/1/2/3）を網羅する kc_len を用いる。
    #[test]
    fn compute_b_laneq_matches_compute_bit_exact() {
        for (i, &kc_len) in [4usize, 5, 6, 7, 32, 33, 34, 35].iter().enumerate() {
            let ap = xorshift32_vec(0xB1A2_0001 + i as u32, MR * kc_len);
            let bp = xorshift32_vec(0xB1A2_0002 + i as u32, kc_len * NR);
            let c_init = xorshift32_vec(0xB1A2_0003 + i as u32, MR * NR);

            let mut c_default = c_init.clone();
            kernel_with_ldc(&ap, &bp, &mut c_default, NR, kc_len).unwrap();

            let mut c_b_laneq = c_init.clone();
            kernel_b_laneq_with_ldc(&ap, &bp, &mut c_b_laneq, NR, kc_len).unwrap();

            assert_eq!(
                c_default, c_b_laneq,
                "kernel_b_laneq_with_ldc（B レーン参照・kc_len={kc_len}）は \
                 kernel_with_ldc（既定・A レーン参照）と bit 完全一致するはず"
            );
        }
    }

    /// NaN を含む入力に対し [`kernel_b_laneq_with_ldc`] がパニックせず完了することのみを確認する。
    /// 冒頭モジュールコメントのとおり、NaN 入力に対する [`kernel_with_ldc`]（A レーン参照）との
    /// bit 完全一致は主張しない（両オペランドが NaN のとき返す NaN payload/符号は実装依存で、
    /// 乗数順序を交換する本変種が同一の選択規則に従う保証がないため。IEEE-754-2008 §6.2）。
    /// よって `assert_eq!` による bit 一致比較は行わず、NaN 伝播により C タイルの該当要素が NaN に
    /// なること（非 NaN へ「消える」誤り方はしないこと）のみを検査する。
    #[test]
    fn compute_b_laneq_nan_input_does_not_panic() {
        let kc_len = 4;
        let mut ap = vec![1.0f32; MR * kc_len];
        let bp = vec![1.0f32; kc_len * NR];
        ap[0] = f32::NAN;
        let mut c_tile = vec![0.0f32; MR * NR];

        // パニックしないことが本テストの主目的（ldc=NR の密パッキング契約）。
        kernel_b_laneq_with_ldc(&ap, &bp, &mut c_tile, NR, kc_len).unwrap();

        // ap[0] は A の行 0・p=0 に対応し、B レーン参照変種では列優先 acc へ
        // 転置されるため C の行 0・全列（j=0..NR）が p=0 の FMA で NaN に
        // 汚染される。NaN が汚染前提の要素へ伝播していること（消失しない
        // こと）のみを確認し、payload/符号の bit 一致は検査しない。
        for (j, &v) in c_tile.iter().enumerate().take(NR) {
            assert!(
                v.is_nan(),
                "NaN 入力（ap[0]）は C の行 0・列 {j} へ伝播するはず"
            );
        }
    }

    /// [`kernel_b_laneq_with_ldc`] も `ldc > NR`（完全タイル C 直接経路）で
    /// `ldc = NR` と bit 完全一致し、ギャップ列を破壊しないことを検証する
    /// （[`kernel_with_larger_ldc_matches_tight_packing_and_preserves_gap`]
    /// と同一パターン）。
    #[test]
    fn kernel_b_laneq_with_larger_ldc_matches_tight_packing_and_preserves_gap() {
        let kc_len = 5;
        let ap = xorshift32_vec(0xB1A2_1001, MR * kc_len);
        let bp = xorshift32_vec(0xB1A2_1002, kc_len * NR);
        let c_init = xorshift32_vec(0xB1A2_1003, MR * NR);

        let mut c_tight = c_init.clone();
        kernel_b_laneq_with_ldc(&ap, &bp, &mut c_tight, NR, kc_len).unwrap();

        let ldc = NR + 5;
        let sentinel = -777.0f32;
        let mut c_gapped = vec![sentinel; (MR - 1) * ldc + ldc];
        for i in 0..MR {
            c_gapped[i * ldc..i * ldc + NR].copy_from_slice(&c_init[i * NR..i * NR + NR]);
        }
        kernel_b_laneq_with_ldc(&ap, &bp, &mut c_gapped, ldc, kc_len).unwrap();

        for i in 0..MR {
            for j in 0..NR {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    c_tight[i * NR + j],
                    "ldc={ldc} 経路と ldc=NR 経路は bit 完全一致するはず（i={i}, j={j}）"
                );
            }
            for j in NR..ldc {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    sentinel,
                    "ギャップ列（i={i}, j={j}）は直接ストアで破壊されてはならない"
                );
            }
        }
    }

    /// [`kernel_b_laneq_with_ldc`] も `ldc < NR` を panic ではなく
    /// `Result::Err` として返す（[`kernel_rejects_ldc_smaller_than_nr`]
    /// と同一パターン）。
    #[test]
    fn kernel_b_laneq_rejects_ldc_smaller_than_nr() {
        let ap = vec![0.0f32; MR * 2];
        let bp = vec![0.0f32; 2 * NR];
        let mut c_tile = vec![0.0f32; MR * NR];
        let err = kernel_b_laneq_with_ldc(&ap, &bp, &mut c_tile, NR - 1, 2).unwrap_err();
        assert_eq!(
            err,
            super::super::TileBoundsError::LdcTooSmall {
                ldc: NR - 1,
                nr: NR
            }
        );
    }

    // --- B 側 laneq ベクトル転置版のローカル検証 ---
    //
    // 最重要検証は [`compute_b_laneq`]（スカラー転置版）との NaN 込み bit 完全一致
    // （`compute_b_laneq_vec_matches_compute_b_laneq_bit_exact_including_nan`）である。k ループは
    // [`b_laneq_k_loop`] を共有するため、この一致は転置方式（`transpose_4x4` vs スカラー gather/scatter）が
    // データ移動のみであることの直接検証になる。

    /// [`transpose_4x4`] を 2 回適用すると恒等（元の 16 要素へ戻る）こと、
    /// および NaN payload（符号・仮数部）が bit 単位で保存されることを
    /// 検証する（`vtrn`/`vreinterpretq_*` は置換・bit-cast のみで丸めを
    /// 含まないという §1317 節の前提を裏付ける）。
    #[test]
    fn transpose_4x4_roundtrip_preserves_bits() {
        let nan1 = f32::from_bits(0x7fc0_1234);
        let nan2 = f32::from_bits(0xffc0_5678);
        let vals: [f32; 16] = [
            1.0,
            -2.0,
            3.5,
            nan1,
            f32::INFINITY,
            -0.0,
            0.0,
            nan2,
            42.0,
            -42.0,
            1e30,
            -1e-30,
            7.0,
            8.0,
            9.0,
            10.0,
        ];
        // SAFETY: `vals` は 16 要素の固定長配列で `i` は `0..4` の範囲しか
        // 取らないため、各 `vals[i * 4..]` スライスには `vld1q_f32` が読む
        // 4 要素（`i * 4 + 3` まで）が必ず残っている。ストア先 `out` も
        // 4 要素の固定長配列（`[0.0f32; 4]`）であり `vst1q_f32` の書き込み
        // 幅と一致する。
        unsafe {
            let rows: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(vals[i * 4..].as_ptr()));
            let transposed = transpose_4x4(rows[0], rows[1], rows[2], rows[3]);
            let roundtrip =
                transpose_4x4(transposed[0], transposed[1], transposed[2], transposed[3]);

            for (i, &r) in roundtrip.iter().enumerate() {
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), r);
                for (j, &v) in out.iter().enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        vals[i * 4 + j].to_bits(),
                        "2 回転置後は bit 単位で恒等のはず（i={i}, j={j}）"
                    );
                }
            }
        }
    }

    /// 手計算 2x2（[`kernel_b_laneq_matches_hand_computed_subset`] と
    /// 同一ケース）で [`kernel_b_laneq_vec_with_ldc`] の FMA 累積が
    /// 正しいことを確認する。
    #[test]
    fn kernel_b_laneq_vec_matches_hand_computed_subset() {
        let kc_len = 2;
        let mut ap = vec![0.0f32; MR * kc_len];
        let mut bp = vec![0.0f32; kc_len * NR];
        ap[0] = 1.0;
        ap[1] = 3.0;
        ap[MR] = 2.0;
        ap[MR + 1] = 4.0;
        bp[0] = 5.0;
        bp[1] = 6.0;
        bp[NR] = 7.0;
        bp[NR + 1] = 8.0;

        let mut c_tile = vec![0.0f32; MR * NR];
        kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_tile, NR, kc_len).unwrap();

        assert_eq!(c_tile[0], 19.0);
        assert_eq!(c_tile[1], 22.0);
        assert_eq!(c_tile[NR], 43.0);
        assert_eq!(c_tile[NR + 1], 50.0);
    }

    /// [`kernel_b_laneq_vec_with_ldc`]（ベクトル転置版）は
    /// [`kernel_with_ldc`]（既定・A 側レーン参照）と有限値入力で
    /// bit 完全一致する（`compute_b_laneq` と同じ乗数可換性の理由。冒頭モジュールコメント参照）。
    /// k%4 の剰余（0/1/2/3）を網羅する kc_len を用いる。
    #[test]
    fn compute_b_laneq_vec_matches_compute_bit_exact() {
        for (i, &kc_len) in [4usize, 5, 6, 7, 32, 33, 34, 35].iter().enumerate() {
            let ap = xorshift32_vec(0xB1A2_2001 + i as u32, MR * kc_len);
            let bp = xorshift32_vec(0xB1A2_2002 + i as u32, kc_len * NR);
            let c_init = xorshift32_vec(0xB1A2_2003 + i as u32, MR * NR);

            let mut c_default = c_init.clone();
            kernel_with_ldc(&ap, &bp, &mut c_default, NR, kc_len).unwrap();

            let mut c_b_laneq_vec = c_init.clone();
            kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_b_laneq_vec, NR, kc_len).unwrap();

            assert_eq!(
                c_default, c_b_laneq_vec,
                "kernel_b_laneq_vec_with_ldc（ベクトル転置・kc_len={kc_len}）は \
                 kernel_with_ldc（既定・A レーン参照）と bit 完全一致するはず"
            );
        }
    }

    /// [`compute_b_laneq_vec`]（ベクトル転置版）は [`compute_b_laneq`]（スカラー gather/scatter 転置版）と、
    /// NaN（複数 payload・符号違いを含む）を混ぜた入力でも bit 完全一致する。両者は [`b_laneq_k_loop`] を
    /// 共有し FMA 連鎖が同一で、転置はデータ移動のみであるため、この一致が bit 完全一致契約の
    /// 直接検証になる（冒頭モジュールコメント参照）。
    #[test]
    fn compute_b_laneq_vec_matches_compute_b_laneq_bit_exact_including_nan() {
        let nan_variants = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_5678),
        ];
        for (i, &kc_len) in [4usize, 5, 6, 7, 32, 33, 34, 35].iter().enumerate() {
            let mut ap = xorshift32_vec(0xB1A2_3001 + i as u32, MR * kc_len);
            let mut bp = xorshift32_vec(0xB1A2_3002 + i as u32, kc_len * NR);
            let mut c_init = xorshift32_vec(0xB1A2_3003 + i as u32, MR * NR);

            // 決定的な位置へ NaN を混入する（xorshift32_vec は有限値のみ
            // 生成するため）。A/B/C いずれにも撒き、伝播経路を網羅する。
            let (ap_len, bp_len, c_init_len) = (ap.len(), bp.len(), c_init.len());
            for (j, &nan) in nan_variants.iter().enumerate() {
                ap[(i + j) % ap_len] = nan;
                bp[(i + j + 1) % bp_len] = nan;
                c_init[(i + j + 2) % c_init_len] = nan;
            }

            let mut c_b_laneq = c_init.clone();
            kernel_b_laneq_with_ldc(&ap, &bp, &mut c_b_laneq, NR, kc_len).unwrap();

            let mut c_b_laneq_vec = c_init.clone();
            kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_b_laneq_vec, NR, kc_len).unwrap();

            for idx in 0..MR * NR {
                assert_eq!(
                    c_b_laneq_vec[idx].to_bits(),
                    c_b_laneq[idx].to_bits(),
                    "kc_len={kc_len}, idx={idx}: ベクトル転置版はスカラー転置版と \
                     NaN 込みで bit 完全一致するはず"
                );
            }
        }
    }

    /// NaN を含む入力に対し [`kernel_b_laneq_vec_with_ldc`] がパニック
    /// せず完了することのみを確認する（[`compute_b_laneq_nan_input_does_not_panic`]
    /// と同一パターン。[`compute`]（既定）との NaN 一致は主張しない）。
    #[test]
    fn compute_b_laneq_vec_nan_input_does_not_panic() {
        let kc_len = 4;
        let mut ap = vec![1.0f32; MR * kc_len];
        let bp = vec![1.0f32; kc_len * NR];
        ap[0] = f32::NAN;
        let mut c_tile = vec![0.0f32; MR * NR];

        kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_tile, NR, kc_len).unwrap();

        for (j, &v) in c_tile.iter().enumerate().take(NR) {
            assert!(
                v.is_nan(),
                "NaN 入力（ap[0]）は C の行 0・列 {j} へ伝播するはず"
            );
        }
    }

    /// [`kernel_b_laneq_vec_with_ldc`] も `ldc > NR`（完全タイル C 直接
    /// 経路）で `ldc = NR` と bit 完全一致し、ギャップ列を破壊しない
    /// ことを検証する（
    /// [`kernel_b_laneq_with_larger_ldc_matches_tight_packing_and_preserves_gap`]
    /// と同一パターン）。
    #[test]
    fn kernel_b_laneq_vec_with_larger_ldc_matches_tight_packing_and_preserves_gap() {
        let kc_len = 5;
        let ap = xorshift32_vec(0xB1A2_4001, MR * kc_len);
        let bp = xorshift32_vec(0xB1A2_4002, kc_len * NR);
        let c_init = xorshift32_vec(0xB1A2_4003, MR * NR);

        let mut c_tight = c_init.clone();
        kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_tight, NR, kc_len).unwrap();

        let ldc = NR + 5;
        let sentinel = -777.0f32;
        let mut c_gapped = vec![sentinel; (MR - 1) * ldc + ldc];
        for i in 0..MR {
            c_gapped[i * ldc..i * ldc + NR].copy_from_slice(&c_init[i * NR..i * NR + NR]);
        }
        kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_gapped, ldc, kc_len).unwrap();

        for i in 0..MR {
            for j in 0..NR {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    c_tight[i * NR + j],
                    "ldc={ldc} 経路と ldc=NR 経路は bit 完全一致するはず（i={i}, j={j}）"
                );
            }
            for j in NR..ldc {
                assert_eq!(
                    c_gapped[i * ldc + j],
                    sentinel,
                    "ギャップ列（i={i}, j={j}）は直接ストアで破壊されてはならない"
                );
            }
        }
    }

    /// [`kernel_b_laneq_vec_with_ldc`] も `ldc < NR` を panic ではなく
    /// `Result::Err` として返す（[`kernel_b_laneq_rejects_ldc_smaller_than_nr`]
    /// と同一パターン）。
    #[test]
    fn kernel_b_laneq_vec_rejects_ldc_smaller_than_nr() {
        let ap = vec![0.0f32; MR * 2];
        let bp = vec![0.0f32; 2 * NR];
        let mut c_tile = vec![0.0f32; MR * NR];
        let err = kernel_b_laneq_vec_with_ldc(&ap, &bp, &mut c_tile, NR - 1, 2).unwrap_err();
        assert_eq!(
            err,
            super::super::TileBoundsError::LdcTooSmall {
                ldc: NR - 1,
                nr: NR
            }
        );
    }
}
