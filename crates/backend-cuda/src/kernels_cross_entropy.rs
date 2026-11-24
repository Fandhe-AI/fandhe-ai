//! 常駐チェーンの CrossEntropy（mean）の CUDA C カーネルソース（NVRTC 実行時コンパイル用の
//! 静的文字列。イシュー #4364・親 #4363。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§10、
//! 設計 `docs/train-step-resident-parts-design.md` §3）。
//!
//! `elementwise/cross_entropy.rs`（呼び出し元）が本モジュールの 2 定数を `nvrtc::compile_ptx` に渡し、
//! `ops.rs::CudaBackendOps` の `cross_entropy_loss*_device*_tracked` 4 フックから使われる。
//!
//! # 演算順は CPU 参照へ逐語で揃える（bit 一致の可能性を構造的に残す）
//!
//! 比較先は同一デバイス（CUDA）の Tape 経路（ホストの `eval::cross_entropy_loss`・`softmax_along`）
//! と、CPU 部品（`backend-cpu::ops_train_chain_parts`）。MSE カーネルの butterfly・並列縮約は
//! 結合順序が変わり bit 一致の可能性を失うため使わない。次の順序を CPU と同一にする:
//! NaN 伝播 max の左畳み込み（初期値 -inf。`fmaxf` 単独は使わない）→ `sum += expf(v - mx)` を列順に
//! 逐次 → `lse = mx + logf(sum)` → 行ごとの `lse - row[t]` を **行順に f32 で逐次加算** →
//! `total / (float)m`（逆数乗算にしない）。`float` の積和は現れないため FMA 契約・NVRTC の `fmad`
//! 既定は変えない。`expf`／`logf` は CUDA の f32 数学関数で、ホスト libm と bit 一致するかは実機でしか
//! 決まらない（成否は決定記録 §10 に実測として記録する。判定は REQ-2 統一複合判定）。
//! `atomicAdd` は使わない（スケジューリング順に依存する非決定的加算を避ける）。
//!
//! # forward（`ce_loss_f32`）
//!
//! 1 ブロック 256 スレッド。256 行ごとのチャンクで、各スレッドが 1 行の loss を共有メモリへ書き、
//! thread 0 が行順に逐次加算する。永続ワークスペース・2 段起動・プールは不要で、Graph capture との
//! race も生じない。**既知の制約**: 1 ブロック実行なので m×C が大きいと並列度が頭打ちになる
//! （性能ゲートは本イシューにない。多ブロック化は別イシュー）。
//!
//! # backward（`ce_loss_backward_f32`）
//!
//! 1 スレッド 1 行（`grid = ceil(m/256)`）。`e = expf(v-mx)` を書きながら逐次和 → 各要素を `/= sum`
//! → `dlogits[t] -= 1.0f` → `*= scale`（CPU と同順）。
//!
//! # target 検査と失敗の扱い（REQ-8・OWASP A03）
//!
//! 復号前に `tf >= 0 && tf < 2^31 && floorf(tf) == tf`（NaN・inf はここで落ちる）を確かめ、`int` へ
//! 変換した後に **整数で** `t < c` を比べる（`(float)c` との比較は C > 2^24 の丸めで壊れる。CPU の
//! `class_index_above_f32_exact_range_is_accepted` と同じ理由）。不正値のときは `t` で索引せず、
//! forward はその行の loss を NaN（全体の loss が NaN）、backward はその行の全要素へ NaN を書く
//! （未書き込みを残さない）。CUDA はストリーム順序契約で `DispatchFailureCell` を使わないため
//! （設計 §5）、失敗を値で表す多層防御であり、正規経路は `upload_class_targets` のホスト検証と
//! チェーンの事前検証が先に止める。`__trap()` は sticky error で同 context の他 store まで壊すため採らない。
//! 添字と行起点は `long long`。`idx < (long long)m * c`・`s < m`・`j < c` の手動境界チェックを残す
//! （REQ-8。性能を理由に省略しない）。warp 幅に依存しないので `WarpGeometry` の注入は不要。

/// 1 スレッドブロックあたりのスレッド数（forward のチャンク幅・backward の行数/ブロック）。
pub const CE_BLOCK_DIM: u32 = 256;

/// forward・backward が共有する device 関数群（NaN/inf の生成・NaN 伝播 max・target 復号）。
/// ヘッダ非依存にするため NaN/inf は `__uint_as_float` で作る。
const CE_COMMON: &str = r#"
__device__ __forceinline__ float ce_nan() { return __uint_as_float(0x7fc00000u); }
__device__ __forceinline__ float ce_neg_inf() { return __uint_as_float(0xff800000u); }

// `autodiff::eval::nan_propagating_max` と同じ定義（片方でも NaN なら NaN）。
__device__ __forceinline__ float ce_nan_max(float a, float b) {
    if (a != a || b != b) { return ce_nan(); }
    return a > b ? a : b;
}

// f32 符号化されたクラス添字の復号。不正（非有限・非整数・負・範囲外）は -1。
// 範囲判定は整数同士の比較（c を float へ変換した比較は丸めで壊れるため使わない）。
__device__ __forceinline__ int ce_decode_target(float tf, int c) {
    if (!(tf >= 0.0f && tf < 2147483648.0f)) { return -1; }
    if (floorf(tf) != tf) { return -1; }
    int t = (int)tf;
    return t < c ? t : -1;
}
"#;

/// forward: `out[0] = (Σ_s (lse_s − logits[s, t_s])) / m`。1 ブロック・256 スレッド起動前提。
const CE_LOSS_F32_BODY: &str = r#"
extern "C" __global__ void ce_loss_f32(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    float* __restrict__ out,
    int m,
    int c)
{
    // 共有配列長はホストの起動ブロック幅と同じ定数 `CE_BLOCK_DIM`（`render_*` が `#define` する）から導く。
    // 想定外のブロック幅で起動されても `row_loss` を超えて書かないよう、ブロック一様の早期 return で止める。
    if (blockDim.x != CE_BLOCK_DIM) { return; }
    __shared__ float row_loss[CE_BLOCK_DIM];
    float total = 0.0f;
    for (long long base = 0; base < (long long)m; base += (long long)blockDim.x) {
        long long s = base + (long long)threadIdx.x;
        float rl = 0.0f;
        if (0 <= s && s < (long long)m) {
            long long off = s * (long long)c;
            int t = ce_decode_target(targets[s], c);
            if (t < 0) {
                rl = ce_nan();
            } else {
                float mx = ce_neg_inf();
                for (int j = 0; j < c; ++j) {
                    mx = ce_nan_max(mx, logits[off + j]);
                }
                float sum = 0.0f;
                for (int j = 0; j < c; ++j) {
                    sum += expf(logits[off + j] - mx);
                }
                float lse = mx + logf(sum);
                rl = lse - logits[off + t];
            }
        }
        row_loss[threadIdx.x] = rl;
        __syncthreads();
        if (threadIdx.x == 0) {
            long long rem = (long long)m - base;
            long long cntl = rem < (long long)blockDim.x ? rem : (long long)blockDim.x;
            int cnt = (int)cntl;
            for (int i = 0; i < cnt; ++i) {
                total += row_loss[i];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = total / (float)m;
    }
}
"#;

/// backward: `dlogits = (softmax(logits) − onehot(t)) · scale`。1 スレッド 1 行。
const CE_LOSS_BACKWARD_F32_BODY: &str = r#"
extern "C" __global__ void ce_loss_backward_f32(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    float* __restrict__ dlogits,
    int m,
    int c,
    float scale)
{
    long long sl = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sl >= (long long)m) { return; }
    int s = (int)sl;
    long long off = (long long)s * c;
    int t = ce_decode_target(targets[s], c);
    if (t < 0) {
        for (int j = 0; j < c; ++j) {
            dlogits[off + j] = ce_nan();
        }
        return;
    }
    float mx = ce_neg_inf();
    for (int j = 0; j < c; ++j) {
        mx = ce_nan_max(mx, logits[off + j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < c; ++j) {
        float e = expf(logits[off + j] - mx);
        dlogits[off + j] = e;
        sum += e;
    }
    for (int j = 0; j < c; ++j) {
        dlogits[off + j] = dlogits[off + j] / sum;
    }
    dlogits[off + t] -= 1.0f;
    for (int j = 0; j < c; ++j) {
        dlogits[off + j] *= scale;
    }
}
"#;

/// forward カーネルの完全なソース（共通 device 関数 + 本体）。
pub fn render_ce_loss_f32() -> String {
    format!("#define CE_BLOCK_DIM {CE_BLOCK_DIM}u\n{CE_COMMON}{CE_LOSS_F32_BODY}")
}

/// backward カーネルの完全なソース（共通 device 関数 + 本体）。
pub fn render_ce_loss_backward_f32() -> String {
    format!("{CE_COMMON}{CE_LOSS_BACKWARD_F32_BODY}")
}

/// target 復号のホストモデル（`ce_decode_target` の逐語写し。CUDA なしでカーネルの契約を検査する）。
/// 不正（非有限・非整数・負・範囲外）は `None`。範囲判定は整数比較。
#[cfg(test)]
pub(crate) fn decode_target_host_model(tf: f32, c: i32) -> Option<i32> {
    if !(0.0..2_147_483_648.0).contains(&tf) || tf.floor() != tf {
        return None;
    }
    let t = tf as i32;
    (t < c).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_keep_manual_bounds_checks_and_wide_indices() {
        let f = render_ce_loss_f32();
        let b = render_ce_loss_backward_f32();
        // REQ-8: 手動境界チェックの維持。
        assert!(f.contains("0 <= s && s < (long long)m"));
        assert!(f.contains("long long base"));
        // 共有配列長・ブロック幅の検査は同じ定数（`CE_BLOCK_DIM`）から導出する。
        assert!(f.contains(&format!("#define CE_BLOCK_DIM {CE_BLOCK_DIM}u")));
        assert!(f.contains("row_loss[CE_BLOCK_DIM]"));
        assert!(f.contains("blockDim.x != CE_BLOCK_DIM"));
        assert!(!f.contains("row_loss[256]"));
        assert!(f.contains("j < c"));
        assert!(b.contains("if (sl >= (long long)m) { return; }"));
        assert!(b.contains("j < c"));
        // 行起点・添字は long long。
        assert!(f.contains("long long off = s * (long long)c;"));
        assert!(b.contains("long long off = (long long)s * c;"));
    }

    #[test]
    fn sources_follow_cpu_reference_order() {
        let f = render_ce_loss_f32();
        let b = render_ce_loss_backward_f32();
        for src in [&f, &b] {
            assert!(!src.contains("atomicAdd"), "決定性: atomicAdd は使わない");
            assert!(!src.contains("fmaxf"), "NaN 伝播 max は自前の左畳み込み");
            assert!(!src.contains("__expf") && !src.contains("__logf"));
            assert!(src.contains("ce_nan_max"));
            assert!(src.contains("expf("));
        }
        // 逆数乗算にしない（CPU は `total / m as f32`）。
        assert!(f.contains("total / (float)m"));
        // backward の演算順: 除算 → -1 → scale。
        let div = b.find("/ sum;").expect("div");
        let sub = b.find("-= 1.0f").expect("sub");
        let mul = b.find("*= scale").expect("mul");
        assert!(div < sub && sub < mul);
    }

    #[test]
    fn target_decode_uses_integer_range_comparison() {
        assert!(CE_COMMON.contains("t < c ? t : -1"));
        assert!(!CE_COMMON.contains("(float)c"));
    }

    #[test]
    fn decode_host_model_rejects_invalid_targets() {
        assert_eq!(decode_target_host_model(0.0, 3), Some(0));
        assert_eq!(decode_target_host_model(2.0, 3), Some(2));
        assert_eq!(decode_target_host_model(3.0, 3), None);
        assert_eq!(decode_target_host_model(-1.0, 3), None);
        assert_eq!(decode_target_host_model(0.5, 3), None);
        assert_eq!(decode_target_host_model(f32::NAN, 3), None);
        assert_eq!(decode_target_host_model(f32::INFINITY, 3), None);
        assert_eq!(decode_target_host_model(f32::NEG_INFINITY, 3), None);
        assert_eq!(decode_target_host_model(4_294_967_296.0, i32::MAX), None);
        // C > 2^24: f32 では 16777217 を表せないが、整数比較なので 16777216 は範囲内。
        assert_eq!(
            decode_target_host_model(16_777_216.0, 16_777_217),
            Some(16_777_216)
        );
    }
}
