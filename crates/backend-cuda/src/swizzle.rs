//! タイル→SM 割り当てスウィズル（#499）のホスト側純関数群。
//!
//! GEMM ブロックグリッド（`kernels_mma::MMA_F16` の `blockIdx.y x blockIdx.x` = `num_m_blocks x
//! num_n_blocks`）を、CUDA が既定で割り当てる線形順序（`blockIdx.y * gridDim.x + blockIdx.x`。行優先で
//! N 方向を先に辿る）から「M 方向を `group_width` 個ずつグルーピングし、各グループ内で N を先に全走査
//! してから次の M グループへ移る」順序へ並べ替える。同一グループ内の `group_width` 個の SM ブロックが
//! 同じ B タイル（N 位置固定）を短時間のうちに読むため、L2 上の B タイル再利用が高まる
//! （DeepGEMM `get_swizzled_block_idx` 同型。MLX にも shift/mask 式の同種機構があるが classic 経路では
//! 無効化されたままで未実証。実装計画 1 節「背景・目的」参照）。
//!
//! 本モジュールはホスト側の**参照実装**であり、`kernels_mma.rs::mma_f16_source_with_swizzle` が生成する
//! CUDA C++ 側の同一整数式とは単一真実源の関係にない（カーネル側は独立した文字列として保持するため、
//! 不一致は `kernels_mma.rs` のソース検査・`gemm_mma.rs` の実機 bit 一致テストで機械検出する）。
//! [`swizzled_block_idx`] は本ファイルの単体テストだけが呼ぶ参照実装で、GPU 実行には到達しない。
//!
//! [`select_swizzle_group_width`] は、サイズ条件付き適用ロジック（[`should_apply_swizzle`]。総タイル数
//! `num_m_blocks * num_n_blocks >= SWIZZLE_APPLY_TILE_COUNT_THRESHOLD` の場合のみ）とともに
//! `gemm_mma.rs::CudaMmaGemm::new`（本番既定コンストラクタ）へ結線済みで、通常ビルド（feature 指定なし）でも
//! `new` から到達可能である。根拠は GB10 実機の A/B 計測（4096 で ×1.578。512/1024/2048 は ×0.979〜0.992）と、
//! 結線済みコード自身に対するマージ前検証（A/B 実測・bit 一致・parity 非後退・`cuda_floor_bench` 実測・
//! レジスタスピル確認）で、`docs/perf/cuda-gemm-swizzle-ab.md` §6.3 に記録されている。

/// グルーピング幅の選択候補（DeepGEMM 同型の 2 候補。実装計画 1 節）。
///
/// 呼び出し元（[`select_swizzle_group_width`]）は `gemm_mma.rs::CudaMmaGemm::new`（本番既定コンストラクタ・
/// feature 非依存）から到達可能なため、通常ビルド（feature 指定なし）でも到達する（本ファイル冒頭コメント参照）。
const GROUP_WIDTH_CANDIDATES: [u32; 2] = [8, 16];

/// グルーピング幅 `g` を仮定した場合の L2 footprint 近似コスト
/// （`usage = g * block_m + ceil_div(num_sms, g) * block_n`）。
///
/// 本モジュールの remap（[`swizzled_block_idx`]）は **M 方向**を `group_width` 個ずつグルーピングし、
/// 各グループ内で N を先に全走査する。1 グループの連続 `group_width` 個の SM ブロックは同じ N
/// （B タイル。`block_n` 幅）を共有し M（A タイル。`block_m` 幅）だけが異なるため、footprint は
/// 「1 グループ内で異なる `group_width` 個の A タイル」= `g * block_m` と「同時に活性な
/// `ceil_div(num_sms, g)` グループそれぞれが専有する 1 個の B タイル」= `ceil_div(num_sms, g) * block_n`
/// の和になる。DeepGEMM の `get_swizzled_block_idx` 選択式はグルーピング軸が逆（N 方向。
/// `g * block_n + ceil_div(num_sms, g) * block_m`）なので、そのまま流用すると軸が入れ替わる点に注意。
///
/// 全項を `u64` で計算し、`u32` 同士の乗算オーバーフローを事前に排除して呼び出し側の追加検証を不要にする
/// （REQ-8 の「境界検査を省略しない」精神を数値計算側にも適用した安全側の実装）。
///
/// 呼び出し元（[`select_swizzle_group_width`]）は `gemm_mma.rs::CudaMmaGemm::new`（本番既定コンストラクタ・
/// feature 非依存）から到達可能なため、通常ビルド（feature 指定なし）でも到達する。
fn swizzle_group_usage(num_sms: u32, block_m: u32, block_n: u32, group_width: u32) -> u64 {
    let (num_sms, block_m, block_n, group_width) = (
        u64::from(num_sms),
        u64::from(block_m),
        u64::from(block_n),
        u64::from(group_width),
    );
    group_width * block_m + num_sms.div_ceil(group_width.max(1)) * block_n
}

/// `num_sms`（SM 数）・ブロックタイル寸法（`block_m`/`block_n`）からグルーピング幅を動的に選ぶ
/// （候補 `{8, 16}` に対し [`swizzle_group_usage`] を最小化する候補を採用）。
///
/// 同値の場合は小さい方（`8`）を採用する（グルーピング幅が小さいほど 1 グループが専有する SM 数・
/// L2 footprint が小さく、効果が過大に振れるリスクが低い安全側）。
///
/// 呼び出し文脈: 本番既定コンストラクタ `gemm_mma.rs::CudaMmaGemm::new`（feature 非依存・常時到達可能）が
/// `device.multiprocessor_count()` の実測値でこの関数を直接呼ぶ。診断用ラッパー
/// `lib.rs::diagnostics::mma_swizzle_group_width`（`internal-diagnostics` feature 経由。
/// `examples/gemm_mma_swizzle_bench.rs` の A/B 計測用）からも呼ばれる。
pub fn select_swizzle_group_width(num_sms: u32, block_m: u32, block_n: u32) -> u32 {
    let mut best = GROUP_WIDTH_CANDIDATES[0];
    let mut best_usage = swizzle_group_usage(num_sms, block_m, block_n, best);
    for &candidate in &GROUP_WIDTH_CANDIDATES[1..] {
        let usage = swizzle_group_usage(num_sms, block_m, block_n, candidate);
        if usage < best_usage {
            best = candidate;
            best_usage = usage;
        }
    }
    best
}

/// 線形ブロック index（CUDA の既定順序 `blockIdx.y * gridDim.x + blockIdx.x`）を、`group_width` 個の M ブロック
/// ごとにグルーピングした順序へ remap し、`(m_block, n_block)` を返す（本ファイル冒頭コメント参照）。
///
/// # 全単射性・端数処理
///
/// `num_m_blocks` が `group_width` で割り切れない場合、末尾グループは `num_m_blocks % group_width`（`remainder`）
/// 個の M ブロックだけを持つ縮小グループとして処理する。これで整除性の事前条件なしに、任意の
/// `num_m_blocks`/`num_n_blocks`/`group_width`（いずれも `>= 1`）で `0..num_m_blocks*num_n_blocks` から
/// `(0..num_m_blocks) x (0..num_n_blocks)` への全単射が成立する（`swizzle_remap_is_bijective_over_grid` が検査）。
///
/// # panic 契約
///
/// `debug_assert!` のみで境界を検査する（外部入力を直接受けず、呼び出し元が妥当な値だけを渡すため）。
///
/// # 呼び出し文脈（生産経路からは到達しない参照実装）
///
/// `kernels_mma.rs::mma_f16_source_with_swizzle` が生成する CUDA C++ 側の remap 式と同一設計を Rust で独立に
/// 再実装したもので、GPU 実行経路からは呼ばれない。呼び出し元は本ファイル末尾の全単射性検査テストのみで、
/// カーネル側の式との不一致は `kernels_mma.rs` のソース検査・`gemm_mma.rs` の実機 bit 一致テストで検出する。
#[allow(dead_code)]
// 上記のとおり生産経路からの呼び出しを持たない意図的な設計（remap
// アルゴリズムの正しさをテストで独立検証するための参照実装）のため、
// `#[cfg(test)]` テストのみが呼び出し元となる。`cargo build`（テスト cfg
// なし）では未使用と判定されるため明示的に許可する
// （`kernels_mma.rs::MMA_SHARED_MEM_BYTES` の `#[allow(dead_code)]` と同じ
// 判断パターン）。
pub fn swizzled_block_idx(
    linear_idx: u32,
    num_m_blocks: u32,
    num_n_blocks: u32,
    group_width: u32,
) -> (u32, u32) {
    debug_assert!(num_m_blocks >= 1 && num_n_blocks >= 1);
    debug_assert!(group_width >= 1);
    debug_assert!(linear_idx < num_m_blocks * num_n_blocks);

    let full_groups = num_m_blocks / group_width;
    let remainder = num_m_blocks % group_width;
    let full_group_blocks = group_width * num_n_blocks;
    let full_groups_total_blocks = full_groups * full_group_blocks;

    if linear_idx < full_groups_total_blocks {
        let group_idx = linear_idx / full_group_blocks;
        let idx_in_group = linear_idx % full_group_blocks;
        let m_in_group = idx_in_group % group_width;
        let n_block = idx_in_group / group_width;
        let m_block = group_idx * group_width + m_in_group;
        (m_block, n_block)
    } else {
        // 末尾の縮小グループ（サイズ `remainder`。`remainder > 0` が
        // 上記 `if` の否定から保証される: `linear_idx <
        // num_m_blocks*num_n_blocks` かつ `linear_idx >=
        // full_groups_total_blocks` が両立するのは `remainder > 0` の
        // ときのみ）。
        let idx_in_group = linear_idx - full_groups_total_blocks;
        let m_in_group = idx_in_group % remainder;
        let n_block = idx_in_group / remainder;
        let m_block = full_groups * group_width + m_in_group;
        (m_block, n_block)
    }
}

/// swizzle 適用の閾値（総ブロックタイル数。`num_m_blocks * num_n_blocks`）。
///
/// GB10 実機 A/B 計測（`docs/perf/cuda-gemm-swizzle-ab.md` §6）で、M=N=K=4096（`num_m_blocks=64・
/// num_n_blocks=32`。`kernels_mma::MMA_BM=64`/`MMA_BN=128` 単位。総タイル数 2048）は ×1.578
/// （base 34.4089 → swizzle 54.3055 TFLOPS）の改善を安定再現した一方、M=N=K=2048（総タイル数 512）は
/// ×0.992（中立〜微減）だった。改善を確認した点（総タイル数 2048）以上のみ適用する保守的な閾値とし、
/// 実測点未満へは外挿しない（`should_apply_swizzle` 参照）。
///
/// 本閾値は総タイル数のみで判定しアスペクト比を考慮しないため、単独では非正方形形状を判定できない。
/// M=32768, N=512（総タイル数 2048。閾値ちょうど）のような縦長・横長形状は 4096 正方形とは異なる
/// メモリアクセスパターン・L2 再利用特性を持ちうる。この外挿は未検証（`docs/perf/cuda-gemm-swizzle-ab.md`
/// §6.2「未検証のまま残る事項」）であり、承認記録（#775。同 §2）が前提とする正方形実測を超えて適用しては
/// ならない。そのため [`should_apply_swizzle`] は本閾値に加えて [`SWIZZLE_APPLY_MIN_M_BLOCKS`]/
/// [`SWIZZLE_APPLY_MIN_N_BLOCKS`]（両軸とも実測点級以上を要求する軸別ガード）を課し、未検証の非正方形
/// 形状を base 経路へフォールバックさせる。非正方形形状の A/B 計測で改善を確認できたら、軸別ガードを
/// アスペクト比考慮の判定式へ改訂することを検討すること。
pub const SWIZZLE_APPLY_TILE_COUNT_THRESHOLD: u64 = 2048;

/// M 方向ブロック数の適用下限（イシュー #775 実測点 M=N=K=4096 由来。
/// `4096 / kernels_mma::MMA_BM(64) = 64`）。[`SWIZZLE_APPLY_TILE_COUNT_THRESHOLD`]
/// ドキュメンテーションコメント「非正方形形状は本閾値だけでは判定しない」
/// 参照。`kernels_mma::MMA_BM` を直接参照せず定数値へ焼き込むのは、本
/// モジュールが `kernels_mma` に依存しない参照実装として独立性を保つ既存
/// 方針（本ファイル冒頭コメント「ホスト側の参照実装」節）に揃えるため。
/// 値の一致は `kernels_mma::MMA_BM`/`MMA_BN` からの再導出値との
/// `const` アサート（`gemm_mma.rs` 冒頭。`kernels_mma.rs:352`/`:387` と
/// 同型の設計時契約検査）で機械検証する（コンパイル時に評価されるため
/// 通常ビルドで常時検査される。GPU 実機テストの到達可否に依存しない）。
pub const SWIZZLE_APPLY_MIN_M_BLOCKS: u32 = 64;

/// N 方向ブロック数の適用下限（イシュー #775 実測点 M=N=K=4096 由来。
/// `4096 / kernels_mma::MMA_BN(128) = 32`）。導出根拠・独立性の理由は
/// [`SWIZZLE_APPLY_MIN_M_BLOCKS`] と同様。
pub const SWIZZLE_APPLY_MIN_N_BLOCKS: u32 = 32;

/// K 方向の適用下限（実測点 M=N=K=4096 由来。K の生値をそのまま下限とする）。
///
/// [`SWIZZLE_APPLY_MIN_M_BLOCKS`]/[`SWIZZLE_APPLY_MIN_N_BLOCKS`] はグリッド分割軸のブロック数であるのに
/// 対し、K は `mma_launch_config` のグリッド構築に現れず（カーネル内 `for` ループで `MMA_BK` 単位に
/// 消費されるのみ）、ブロック数に換算できない。そのため `kernels_mma::MMA_BK` からは再導出せず、実測承認点
/// M=N=K=4096 の K 値をそのまま定数化する（`should_apply_swizzle` 参照）。K ガードが無いと、M=N=4096,
/// K=8 のようにメモリアクセス量・L2 再利用特性が承認点と大きく異なる形状にも本番 swizzle が適用される。
pub const SWIZZLE_APPLY_MIN_K: u32 = 4096;

/// M/N の raw 次元（`m`/`n`）に対する正方形（`m == n`）レイ上の下限。実測点 M=N=K=4096 由来
/// （[`SWIZZLE_APPLY_MIN_M_BLOCKS`]/[`SWIZZLE_APPLY_MIN_N_BLOCKS`] が `kernels_mma::MMA_BM`/`MMA_BN` 単位の
/// ブロック数下限であるのに対し、本定数は raw 次元の下限）。
///
/// 軸別ブロック数ガードは両軸それぞれの下限しか課さないため、M=8192, N=4096, K=4096 のような
/// 「両軸とも下限以上だが正方形ではない」形状を通してしまう。実測承認
/// （`docs/perf/cuda-gemm-swizzle-ab.md` §2/§6.3）は M=N=K=4096 の正方形のみが対象のため、
/// [`should_apply_swizzle`] は `m == n`（要素次元での厳密一致）を AND 条件に加え、適用範囲を
/// 「正方形レイ上（M=N かつ M=N>=4096 かつ K>=4096）」に絞る。
pub const SWIZZLE_APPLY_MIN_SQUARE_DIM: u32 = 4096;

/// グリッド形状（`num_m_blocks x num_n_blocks`。`gemm_mma.rs::mma_launch_config` の grid_dim.y/x に対応）と
/// raw 次元（`m`/`n`）から、swizzle remap を適用すべきかを判定する
/// （[`SWIZZLE_APPLY_TILE_COUNT_THRESHOLD`] 参照）。
///
/// 次の 5 条件すべてを満たす場合のみ `true`、1 つでも未達なら base 経路へフォールバックする。
/// - 正方形（`m == n`）かつ `m >= SWIZZLE_APPLY_MIN_SQUARE_DIM`: 実測承認
///   （`docs/perf/cuda-gemm-swizzle-ab.md` §2/§6.3）は M=N=K=4096 の正方形のみが対象のため。
/// - 総タイル数 `>= SWIZZLE_APPLY_TILE_COUNT_THRESHOLD`。
/// - M/N 各軸のブロック数が [`SWIZZLE_APPLY_MIN_M_BLOCKS`]/[`SWIZZLE_APPLY_MIN_N_BLOCKS`] 以上
///   （総タイル数だけでは M=32768, N=512 のような未検証の非正方形形状にも適用してしまうため）。
/// - `k`（呼び出し元の実 K 値）が [`SWIZZLE_APPLY_MIN_K`] 以上（M=N=4096, K=8 のような形状を除くため）。
///
/// 呼び出し元が `mma_launch_config` と同一の `div_ceil` で `num_m_blocks`/`num_n_blocks` を導出する限り
/// （責務は呼び出し元。`gemm_mma.rs::should_launch_swizzle_kernel` が保証する）、総タイル数・軸別ブロック数
/// の条件は正方形条件と `m >= SWIZZLE_APPLY_MIN_SQUARE_DIM`（4096）から常に成立し冗長になる
/// （`div_ceil` の単調性から `num_m_blocks`/`num_n_blocks` は各軸の下限以上になり、両下限の積で総タイル数も
/// 閾値 2048 以上になる。導出済みブロック数での含意は `should_apply_swizzle_min_square_dim_implies_axis_and_tile_guards`
/// が検証し、述語としての一般性は `should_apply_swizzle_boundary_at_threshold` が意図的に非対応の組で検査する）。
/// それでも残すのは、承認記録がこれらを根拠としているため、将来正方形条件だけを緩和する変更が承認済みの下限を
/// 静かに割り込むのを防ぐ多層防御である（整合は `should_apply_swizzle_axis_and_tile_thresholds_stay_consistent`
/// が機械検証する）。
///
/// 呼び出し元: `gemm_mma.rs::CudaMmaGemm::launch_f16` と
/// `gemm.rs::CudaGemm::should_launch_wmma_tf32_staged_swizzle`（TF32 opt-staged 経路。ブロックタイルは
/// `WMMA_TF32_STAGED_BLOCK_M`/`_N`=64×64 で f16 側の 64×128 と異なり、`num_m_blocks`/`num_n_blocks` を
/// 独立に導出する。計測は `docs/perf/cuda-gemm-swizzle-ab.md` §7.6/§7.7.6）。`u64` 積でオーバーフローを避ける。
pub fn should_apply_swizzle(m: u32, n: u32, num_m_blocks: u32, num_n_blocks: u32, k: u32) -> bool {
    let square_ok = m == n;
    let dim_ok = m >= SWIZZLE_APPLY_MIN_SQUARE_DIM;
    let tile_count_ok =
        u64::from(num_m_blocks) * u64::from(num_n_blocks) >= SWIZZLE_APPLY_TILE_COUNT_THRESHOLD;
    let axis_ok =
        num_m_blocks >= SWIZZLE_APPLY_MIN_M_BLOCKS && num_n_blocks >= SWIZZLE_APPLY_MIN_N_BLOCKS;
    let k_ok = k >= SWIZZLE_APPLY_MIN_K;
    square_ok && dim_ok && tile_count_ok && axis_ok && k_ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// `usage` 式の手計算ケース（`docs/perf/cuda-gemm-swizzle-ab.md` の
    /// 設計根拠と対応）。B-3（#494）時点の `MMA_BM=64`/`MMA_BN=128` を
    /// 使い、`num_sms` を数種類振って期待候補が固定されることを検査する。
    #[test]
    fn select_swizzle_group_width_matches_hand_computed_usage() {
        // usage(g) = g*block_m + ceil(num_sms/g)*block_n（`swizzle_group_usage` doc 参照。M 方向グルーピング
        // のため block_m/block_n の役割は DeepGEMM の N-grouping 式と入れ替わる）。
        // block_m=64, block_n=128 のとき:
        //
        // num_sms=1: usage(8) = 8*64 + ceil(1/8)*128 = 512 + 128 = 640
        //            usage(16) = 16*64 + ceil(1/16)*128 = 1024 + 128 = 1152
        // -> 8 が最小。
        assert_eq!(select_swizzle_group_width(1, 64, 128), 8);

        // num_sms=132（DGX Spark GB10 級の SM 数を想定した仮値）:
        // usage(8) = 8*64 + ceil(132/8)*128 = 512 + 17*128 = 512+2176=2688
        // usage(16) = 16*64 + ceil(132/16)*128 = 1024 + 9*128 = 1024+1152=2176
        // -> 16 が最小。
        assert_eq!(select_swizzle_group_width(132, 64, 128), 16);

        // num_sms を極端に大きくしても group_width=16 側が有利であり続ける
        // ことを確認する（block_n の係数が ceil_div 側に付くため num_sms
        // が増えるほど大きい g が漸近的に有利になる。num_sms=100000):
        // usage(8) = 512 + ceil(100000/8)*128 = 512 + 12500*128 = 1600512
        // usage(16) = 1024 + ceil(100000/16)*128 = 1024 + 6250*128 = 801024
        // -> 16 が最小。
        assert_eq!(select_swizzle_group_width(100_000, 64, 128), 16);
    }

    /// この `28` は GB10（sm_121）の実測 SM 数ではない。`docs/perf/sm121-device-attributes.md`
    /// §「動作検証」の出力例にある `MULTIPROCESSOR_COUNT = 28` は RTX 3060（compute capability 8.6）の
    /// 例示ダンプの値で、同「デバイス属性実測表」節の GB10 の SM 数は 48（`gemm_mma_swizzle_bench` の
    /// `num_sms=48` 出力でも確認済み）。本テストは GB10 実機値のピン留めではなく、
    /// `select_swizzle_group_width` の入力 `28`（代表値の一つ）に対する回帰検知として、入力・assert を
    /// 変更せず維持する（#777 の受け入れ条件）。なお実測値 48 でも usage(8) = 8*64 + ceil(48/8)*128 = 1280 <
    /// usage(16) = 16*64 + ceil(48/16)*128 = 1408 で g8 が選ばれ、本テストの結論と整合する。
    #[test]
    fn select_swizzle_group_width_pins_example_sm_count_28_to_g8() {
        // usage(8)  = 8*64  + ceil(28/8)*128  = 512  + 4*128 = 512+512=1024
        // usage(16) = 16*64 + ceil(28/16)*128 = 1024 + 2*128 = 1024+256=1280
        // -> 8 が最小。
        assert_eq!(select_swizzle_group_width(28, 64, 128), 8);
    }

    /// 同値のときは小さい方（8）を採用する（本ファイル
    /// `select_swizzle_group_width` ドキュメンテーションコメント
    /// 「安全側」参照）。
    #[test]
    fn select_swizzle_group_width_prefers_smaller_candidate_on_tie() {
        // usage(8) == usage(16) となる真の同値ケース: block_m=block_n=64,
        // num_sms=128 のとき
        //   usage(8)  = 8*64  + ceil(128/8)*64  = 512  + 16*64 = 512+1024=1536
        //   usage(16) = 16*64 + ceil(128/16)*64 = 1024 + 8*64  = 1024+512=1536
        // で両者が一致する。候補配列の順序（8 が先）と `<` 比較
        // （`<=` ではない）により同値時は先に見た 8 が残ることをこの
        // 組で直接検査する。
        assert_eq!(select_swizzle_group_width(128, 64, 64), 8);
    }

    /// イシュー #1139: GB10（sm_121）実測 SM 数 48・`TILED_F32_BM`/`BN`
    /// （#1032 以降 64。`kernels.rs` 参照）の組を直接ピン留めする。
    /// `lib.rs::Diagnostics::tiled_f32_swizzle_group_width` が #1139 是正
    /// 前は `kernels::TILE`（32）を単位として渡しており本組と食い違って
    /// いたため、単位是正後の呼び出し値がこれまでの実測（32×32 単位。
    /// `select_swizzle_group_width_pins_example_sm_count_28_to_g8` 系）と
    /// 同じ g8 に帰着することを機械的に固定する。
    ///
    ///   usage(8)  = 8*64  + ceil(48/8)*64  = 512  + 6*64 = 512+384=896
    ///   usage(16) = 16*64 + ceil(48/16)*64 = 1024 + 3*64 = 1024+192=1216
    ///
    /// -> 8 が最小。
    #[test]
    fn select_swizzle_group_width_pins_gb10_sm_count_48_tiled_f32_bm_bn_64_to_g8() {
        assert_eq!(select_swizzle_group_width(48, 64, 64), 8);
    }

    /// **全単射性の網羅テスト**（実装計画 1 節受け入れ基準 2 項）:
    /// `num_m_blocks, num_n_blocks ∈ 1..=17` x `group_width ∈ {1, 3, 8,
    /// 16}` の全組合せで、`0..num_m_blocks*num_n_blocks` の remap 結果が
    /// 重複なく全タイルを被覆し、かつ常にグリッド内に収まることを検査
    /// する（REQ-8 の被覆・範囲根拠を数値計算側に適用したもの）。
    #[test]
    fn swizzle_remap_is_bijective_over_grid() {
        for num_m_blocks in 1..=17u32 {
            for num_n_blocks in 1..=17u32 {
                for group_width in [1u32, 3, 8, 16] {
                    let total = num_m_blocks * num_n_blocks;
                    let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(total as usize);
                    for linear_idx in 0..total {
                        let (m, n) =
                            swizzled_block_idx(linear_idx, num_m_blocks, num_n_blocks, group_width);
                        assert!(
                            m < num_m_blocks && n < num_n_blocks,
                            "num_m_blocks={num_m_blocks} num_n_blocks={num_n_blocks} \
                             group_width={group_width} linear_idx={linear_idx}: \
                             remap 結果 (m={m}, n={n}) がグリッド範囲外です"
                        );
                        assert!(
                            seen.insert((m, n)),
                            "num_m_blocks={num_m_blocks} num_n_blocks={num_n_blocks} \
                             group_width={group_width} linear_idx={linear_idx}: \
                             remap 結果 (m={m}, n={n}) が重複しています（全単射性違反）"
                        );
                    }
                    assert_eq!(
                        seen.len(),
                        total as usize,
                        "num_m_blocks={num_m_blocks} num_n_blocks={num_n_blocks} \
                         group_width={group_width}: 被覆したタイル数が総タイル数と \
                         一致しません"
                    );
                }
            }
        }
    }

    /// `group_width == 1` は各グループがちょうど 1 個の M ブロックのみを
    /// 持つ退化ケースであり、恒等写像
    /// （`linear_idx = m_block * num_n_blocks + n_block`。既定の行優先
    /// 順序と一致）になることを検査する（`kernels_mma.rs::
    /// mma_f16_source_with_swizzle` はこの退化ケースをカーネルソース
    /// 生成側では拒否するが、本関数自体は入力として受理する。両者の
    /// 責務分離は本ファイル冒頭コメント参照）。
    #[test]
    fn swizzle_remap_group_width_one_is_identity_mapping() {
        let num_m_blocks = 5;
        let num_n_blocks = 4;
        for linear_idx in 0..(num_m_blocks * num_n_blocks) {
            let (m, n) = swizzled_block_idx(linear_idx, num_m_blocks, num_n_blocks, 1);
            assert_eq!(m, linear_idx / num_n_blocks);
            assert_eq!(n, linear_idx % num_n_blocks);
        }
    }

    /// グループ内の走査順（N を先に全走査してから次の M グループへ）を
    /// 小さな具体例で固定する（`num_m_blocks=5, num_n_blocks=2,
    /// group_width=2`。グループは `{0,1}`（フル）・`{2,3}`（フル）・
    /// `{4}`（remainder=1 の縮小グループ）の 3 個）。
    #[test]
    fn swizzle_remap_matches_hand_traced_group_order() {
        let num_m_blocks = 5;
        let num_n_blocks = 2;
        let group_width = 2;
        // グループ 0（m=0,1）: (m=0,n=0),(m=1,n=0),(m=0,n=1),(m=1,n=1)
        // グループ 1（m=2,3）: (m=2,n=0),(m=3,n=0),(m=2,n=1),(m=3,n=1)
        // グループ 2（m=4 のみ・remainder=1）: (m=4,n=0),(m=4,n=1)
        let expected: [(u32, u32); 10] = [
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
            (2, 0),
            (3, 0),
            (2, 1),
            (3, 1),
            (4, 0),
            (4, 1),
        ];
        for (linear_idx, &want) in expected.iter().enumerate() {
            let got =
                swizzled_block_idx(linear_idx as u32, num_m_blocks, num_n_blocks, group_width);
            assert_eq!(got, want, "linear_idx={linear_idx}");
        }
    }

    /// [`should_apply_swizzle`] の境界値検査（実装計画 2 節「swizzle.rs」）。
    /// M=N=K=4096（`num_m_blocks=64・num_n_blocks=32`。総タイル数 2048）は
    /// 閾値ちょうど・M=N=K=2048（`num_m_blocks=32・num_n_blocks=16`。総タイル数
    /// 512）は明確に未達（`docs/perf/cuda-gemm-swizzle-ab.md` §6 実測値と
    /// 対応する具体的な形状で検査する。閾値定数直下のドキュメンテーション
    /// コメント参照）。
    #[test]
    fn should_apply_swizzle_matches_4096_and_2048_measured_shapes() {
        // M=N=K=4096 相当: num_m_blocks=64, num_n_blocks=32, k=4096 → 総タイル数 2048。
        assert!(should_apply_swizzle(4096, 4096, 64, 32, 4096));
        // M=N=K=2048 相当: num_m_blocks=32, num_n_blocks=16, k=2048 → 総タイル数 512。
        assert!(!should_apply_swizzle(2048, 2048, 32, 16, 2048));
    }

    /// 閾値の丁度・1 個未満の境界を直接検査する（`SWIZZLE_APPLY_TILE_COUNT_
    /// THRESHOLD = 2048`。軸別ガード `SWIZZLE_APPLY_MIN_M_BLOCKS=64`/
    /// `SWIZZLE_APPLY_MIN_N_BLOCKS=32` を両方満たす形状のみで検査する。K は
    /// いずれのケースも `SWIZZLE_APPLY_MIN_K`（4096）以上を渡し、M/N 軸の
    /// 判定のみを分離して検査する）。
    ///
    /// **注意**: ここで渡す `m`/`n`（raw 次元）と `num_m_blocks`/
    /// `num_n_blocks`（ブロック数）は意図的に非対応の組（`m=n=
    /// SWIZZLE_APPLY_MIN_SQUARE_DIM` 固定・ブロック数のみをケースごとに
    /// 振る）にしている。本関数は純粋な述語であり、ブロック数が
    /// `mma_launch_config`／`should_launch_swizzle_kernel` の `div_ceil`
    /// 導出と整合しない引数を渡すこと自体は許容される（本番経路は
    /// `should_launch_swizzle_kernel` が常に `m`/`n` から一貫して
    /// ブロック数を導出するため、この非対応の組は生産経路には現れない）。
    /// `square_ok`/`dim_ok` を固定して他 3 条件（`tile_count_ok`/
    /// `axis_ok`）だけを単独で振ることで、この境界テストが検査したい
    /// 対象（軸別ガード・総タイル数ガード）を正しく分離する（`m=n=1` を
    /// 渡すと `dim_ok` で早期に短絡し、ブロック数側の条件が到達不能になる
    /// ため避ける）。
    #[test]
    fn should_apply_swizzle_boundary_at_threshold() {
        const M: u32 = SWIZZLE_APPLY_MIN_SQUARE_DIM;
        const N: u32 = SWIZZLE_APPLY_MIN_SQUARE_DIM;
        // 2047 タイル相当（89 x 23）は総タイル数・軸ガードいずれも未達で未適用。
        assert!(!should_apply_swizzle(M, N, 89, 23, 4096));
        // 2048 タイル（64 x 32）は総タイル数ちょうど・軸ガードも両方ちょうど満たし、
        // かつ正方形（m=n=SWIZZLE_APPLY_MIN_SQUARE_DIM）のため適用。
        assert!(should_apply_swizzle(M, N, 64, 32, 4096));
        // 総タイル数は 2048 以上（2048 x 1）だが N 軸ブロック数 1 が
        // SWIZZLE_APPLY_MIN_N_BLOCKS(32) 未達のため未適用（PR #784 是正）。
        assert!(!should_apply_swizzle(M, N, 2048, 1, 4096));
        // 同様に M 方向のみ大きい非正方形状（総タイル数 4096 は閾値以上）も
        // N 軸ブロック数 1 が未達のため未適用。
        assert!(!should_apply_swizzle(M, N, 4096, 1, 4096));
        assert!(!should_apply_swizzle(M, N, 1, 2047, 4096));
    }

    /// 非正方形形状（M 軸のみ実測水準・N 軸は小さい／逆に N 軸のみ実測水準・M 軸は小さい）は、総タイル数が
    /// 閾値 2048 以上でも軸別ガードにより未適用（base フォールバック）になることを検査する（実測承認範囲
    /// 〈M=N=K=4096 正方形〉を超える外挿を防ぐ）。K はいずれも `SWIZZLE_APPLY_MIN_K` 以上を渡し、M/N 軸の
    /// 判定のみを分離する。
    #[test]
    fn should_apply_swizzle_rejects_unverified_skewed_shapes_even_when_tile_count_is_sufficient() {
        // 指摘に挙げられた具体例そのもの: M=32768, N=512
        // （num_m_blocks=32768/64=512, num_n_blocks=512/128=4）。
        // 総タイル数 512*4=2048（閾値ちょうど）だが N 軸ブロック数 4 が
        // SWIZZLE_APPLY_MIN_N_BLOCKS(32) 未達のため未適用（かつ非正方形）。
        assert!(!should_apply_swizzle(32768, 512, 512, 4, 4096));
        // 逆方向（N 軸のみ大きい・M 軸が小さい）: num_m_blocks=4,
        // num_n_blocks=512 → 総タイル数 2048 だが M 軸ブロック数 4 が
        // SWIZZLE_APPLY_MIN_M_BLOCKS(64) 未達のため未適用（かつ非正方形）。
        assert!(!should_apply_swizzle(512, 32768, 4, 512, 4096));
    }

    /// 核心テスト: M/N 各軸のブロック数ガード・総タイル数ガードを両方満たすが、raw 次元が正方形でない
    /// （`m != n`）形状は base 経路へフォールバックすることを検査する。具体例は M=8192, N=4096, K=4096
    /// （両軸とも下限以上）とその転置形状。
    #[test]
    fn should_apply_swizzle_rejects_non_square_shapes_even_when_both_axis_guards_pass() {
        // M=8192, N=4096, K=4096: num_m_blocks=8192/64=128 (>=64),
        // num_n_blocks=4096/128=32 (>=32) と両軸ガードを満たすが m != n。
        assert!(!should_apply_swizzle(8192, 4096, 128, 32, 4096));
        // 転置形状 M=4096, N=8192: num_m_blocks=4096/64=64 (>=64),
        // num_n_blocks=8192/128=64 (>=32) と両軸ガードを満たすが m != n。
        assert!(!should_apply_swizzle(4096, 8192, 64, 64, 4096));
    }

    /// 正方形形状で軸別ガードの境界を直接検査する: 実測水準ちょうど（M=N=K=4096 相当）は適用、実測水準未満
    /// （M=N=K=2048 相当）は不適用（総タイル数基準の判定と一致）。承認点を超える正方形レイ上の形状
    /// （M=N=K=8192）も適用対象になることを検査する（適用範囲は「正方形レイ上〈M=N かつ M=N>=4096〉」）。
    #[test]
    fn should_apply_swizzle_axis_guard_matches_measured_square_shapes() {
        // M=N=K=4096 相当: num_m_blocks=64, num_n_blocks=32, k=4096（軸ガードちょうど）。
        assert!(should_apply_swizzle(4096, 4096, 64, 32, 4096));
        // M=N=K=2048 相当: num_m_blocks=32, num_n_blocks=16, k=2048（総タイル数・軸ガード共に未達）。
        assert!(!should_apply_swizzle(2048, 2048, 32, 16, 2048));
        // M=N=K=8192（実測承認点 4096 を超える正方形レイ上）: num_m_blocks=128,
        // num_n_blocks=64, k=4096。正方形かつ全ガード超過のため適用。
        assert!(should_apply_swizzle(8192, 8192, 128, 64, 4096));
    }

    /// K ガードの境界値検査: M/N 軸は実測承認点ちょうど（`num_m_blocks=64, num_n_blocks=32`。総タイル数
    /// 2048）を満たすが K が承認点未満の形状（例: M=N=4096, K=8）は未適用へフォールバックし、K が
    /// [`SWIZZLE_APPLY_MIN_K`]（=4096）ちょうど・以上のときだけ適用されることを検査する。
    #[test]
    fn should_apply_swizzle_rejects_shapes_with_k_below_measured_point() {
        // 指摘に挙げられた具体例そのもの: M=N=4096, K=8。
        assert!(!should_apply_swizzle(4096, 4096, 64, 32, 8));
        // 従来 (m,n,k)=(4096,4096,32) の bit 一致検証で使っていた
        // 省メモリ用 k=32 も、K ガード追加後は未適用になる
        // （`gemm_mma.rs` の実機 bit 一致テスト再構成と対応）。
        assert!(!should_apply_swizzle(4096, 4096, 64, 32, 32));
        // SWIZZLE_APPLY_MIN_K ちょうど 1 個未満。
        assert!(!should_apply_swizzle(
            4096,
            4096,
            64,
            32,
            SWIZZLE_APPLY_MIN_K - 1
        ));
    }

    /// K が実測承認点ちょうど・それ以上の場合は M/N 軸ガードと合わせて
    /// 適用されることを検査する（[`should_apply_swizzle_rejects_shapes_
    /// with_k_below_measured_point`] の裏側）。
    #[test]
    fn should_apply_swizzle_accepts_shapes_with_k_at_or_above_measured_point() {
        assert!(should_apply_swizzle(
            4096,
            4096,
            64,
            32,
            SWIZZLE_APPLY_MIN_K
        ));
        assert!(should_apply_swizzle(
            4096,
            4096,
            64,
            32,
            SWIZZLE_APPLY_MIN_K + 1
        ));
    }

    /// `u32::MAX` 同士の積で `u64` 計算がオーバーフローしないことを検査する
    /// （閾値定数直下ドキュメンテーションコメント「REQ-8 の境界検査を数値
    /// 計算側にも適用」参照）。`m == n == u32::MAX` を渡し正方形条件も
    /// 満たしたうえでオーバーフローしないことを確認する。
    #[test]
    fn should_apply_swizzle_does_not_overflow_on_large_inputs() {
        assert!(should_apply_swizzle(
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX
        ));
    }

    /// 軸別ガード（`SWIZZLE_APPLY_MIN_M_BLOCKS`/`SWIZZLE_APPLY_MIN_N_BLOCKS`）
    /// の積が承認済みの総タイル数閾値（`SWIZZLE_APPLY_TILE_COUNT_THRESHOLD`）
    /// 以上であることを検査する（`should_apply_swizzle` ドキュメンテーション
    /// コメント「`tile_count_ok`・`axis_ok` は `square_ok && dim_ok` の下では
    /// 常に冗長」節参照。将来どちらかの軸下限のみを緩和する変更が、承認済み
    /// の総タイル数下限を静かに割り込むのを防ぐ回帰検知）。
    #[test]
    fn should_apply_swizzle_axis_and_tile_thresholds_stay_consistent() {
        assert!(
            u64::from(SWIZZLE_APPLY_MIN_M_BLOCKS) * u64::from(SWIZZLE_APPLY_MIN_N_BLOCKS)
                >= SWIZZLE_APPLY_TILE_COUNT_THRESHOLD
        );
    }

    /// 実測承認済みの下限形状（M=N=K=4096）で `should_apply_swizzle` の
    /// ドキュメンテーションコメントが主張する「`square_ok && dim_ok` が
    /// 成立すれば `tile_count_ok`/`axis_ok` も自動的に成立する」を機械検証
    /// する（advisor 指摘: 縮小のみであることをコメントで主張するだけでなく
    /// テストで裏付ける）。`kernels_mma::MMA_BM`/`MMA_BN` 値をここへ焼き込む
    /// のは、本モジュールが `kernels_mma` に依存しない独立性を保つ既存方針
    /// （本ファイル冒頭コメント）に揃えるため（値の一致は `gemm_mma.rs` 冒頭
    /// の `const` アサートが別途検証する）。
    #[test]
    fn should_apply_swizzle_min_square_dim_implies_axis_and_tile_guards() {
        const MMA_BM: u32 = 64;
        const MMA_BN: u32 = 128;
        let m = SWIZZLE_APPLY_MIN_SQUARE_DIM;
        let n = SWIZZLE_APPLY_MIN_SQUARE_DIM;
        let num_m_blocks = m.div_ceil(MMA_BM);
        let num_n_blocks = n.div_ceil(MMA_BN);
        assert!(num_m_blocks >= SWIZZLE_APPLY_MIN_M_BLOCKS);
        assert!(num_n_blocks >= SWIZZLE_APPLY_MIN_N_BLOCKS);
        assert!(
            u64::from(num_m_blocks) * u64::from(num_n_blocks) >= SWIZZLE_APPLY_TILE_COUNT_THRESHOLD
        );
        // 上記が成立する具体形状に対し `should_apply_swizzle` 自体も適用と
        // 判定することを確認する（ドキュメンテーションコメントの主張と
        // 実装が整合していることの直接検証）。
        assert!(should_apply_swizzle(
            m,
            n,
            num_m_blocks,
            num_n_blocks,
            SWIZZLE_APPLY_MIN_K
        ));
    }
}
