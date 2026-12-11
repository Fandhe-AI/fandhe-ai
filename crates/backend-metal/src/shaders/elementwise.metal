// elementwise（二項 `add`／`mul`、単項 `relu`／`exp`／`tanh`）の MSL カーネル
// ソース（イシュー #605。CUDA 側 `backend-cuda::kernels_elementwise`〈#599〉
// の Metal 対応版）。
//
// `crate::elementwise` が `include_str!` で本ファイルを取り込み、
// `MTLCompileOptions`（Safe/Precise。`crate::pipeline::compile_options`。
// `shaders/gemm.metal`・`shaders/rmsnorm.metal` と同一設定）で実行時
// コンパイルする。1 スレッド = 1 要素の 1 次元グリッドで、5 カーネルとも
// `if (idx < numel)` の手動境界チェックを維持する（REQ-8。
// `.claude/rules/coding-rust.md`「カーネル実装の境界検査」）。
//
// # 意味論の正
//
// `backend-cpu::elementwise`（`crates/backend-cpu/src/elementwise.rs`）が
// 意味論の正である。`add`／`mul`／`relu` は加減乗算・比較のみで
// libm を経由せず、`relu` は CPU 参照実装と同じ比較演算子の向き
// （`x > 0.0f ? x : 0.0f`）で NaN 入力時に NaN を伝播せず 0.0 を返す
// （CUDA 側 `kernels_elementwise.rs` と同じ論拠）。`exp`／`tanh` は
// リポジトリの precise math 方針（`docs/backend-matrix.md` §数値一致
// (b)）に従い `metal::precise::exp`／`metal::precise::tanh` を明示使用する
// （`MTLMathFloatingPointFunctions::Precise` を指定しても標準ライブラリ
// 関数がすべて precise 経路を通るとは限らないため、GPU 精度契約の遵守を
// コンパイルオプションだけに委ねず呼び出し側でも明示する）。GPU 側の
// 丸めが CPU の `f32::exp`／`f32::tanh`（libm）と厳密一致する保証はない
// ため、backend 間の数値突合は統一複合判定「相対誤差 1e-3 未満 または
// 絶対誤差 1e-5 未満」（`.claude/rules/coding-rust.md`）で検証する。
//
// `ew_relu_mask_select_f32`（イシュー #3218）の意味論の正は
// `autodiff::grad::elementwise_mul_mask`（選択。末尾コメント参照）。
//
// # ブロードキャスト
//
// `ew_add_f32` 等は同一長の 1 次元化済みバッファのみを扱う。shape が異なる
// 連続入力の `add`／`mul` は `ew_{add,mul}_bcast_f32` が元バッファのまま
// broadcast stride（大きさ 1 の軸・欠けた軸は 0）で読む。添字計算は
// `broadcast_elementwise_model.rs` のホストモデルと逐語で同一。それ以外の
// 入力は呼び出し元（`ops.rs`）が `broadcast_with` → `contiguous()` で
// 実体化してから同一長カーネルへ渡す。

#include <metal_stdlib>
using namespace metal;

kernel void ew_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = a[idx] + b[idx];
    }
}

kernel void ew_mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = a[idx] * b[idx];
    }
}

// broadcast 付き二項演算。`rank` は 1..=8、`shape`／`a_st`／`b_st` は先頭 `rank`
// 要素が有効（ホスト側が検証済みの計画のみ渡し、読み出し位置は元バッファ長に収まる）。
// 手動境界チェックは `idx < numel`（REQ-8）。
// 分解（`rem`・`s`・`c`）は `uint` で足りる: 計画（`plan_broadcast_binary`）が
// `numel <= u32::MAX`・各軸 `u32` を保証し、収まらない形は計画が `None` を返す。
// 添字の積と和は `ulong` のまま残す。
#define EW_BCAST_BODY(OP)                                              \
    if (idx < numel) {                                                 \
        uint rem = idx;                                                \
        ulong ai = 0, bi = 0;                                          \
        for (uint d = rank; d > 0u; --d) {                             \
            uint s = shape[d - 1u];                                    \
            uint c = rem % s;                                          \
            rem /= s;                                                  \
            ai += c * (ulong)a_st[d - 1u];                             \
            bi += c * (ulong)b_st[d - 1u];                             \
        }                                                              \
        out[idx] = a[ai] OP b[bi];                                     \
    }

kernel void ew_add_bcast_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rank [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    constant uint* a_st [[buffer(6)]],
    constant uint* b_st [[buffer(7)]],
    uint idx [[thread_position_in_grid]]
) {
    EW_BCAST_BODY(+)
}

kernel void ew_mul_bcast_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rank [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    constant uint* a_st [[buffer(6)]],
    constant uint* b_st [[buffer(7)]],
    uint idx [[thread_position_in_grid]]
) {
    EW_BCAST_BODY(*)
}

// ReLU（`max(x, 0)`）。CPU 参照実装（`backend-cpu::elementwise::relu`）と
// 同じ比較演算子の向き（`x > 0.0f`）を用いるため、NaN 入力時は Rust の
// `f32::max` と同様 NaN を無視し `relu(NaN) == 0.0` を返す（本ファイル
// 冒頭コメント「意味論の正」参照）。
kernel void ew_relu_f32(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        float x = a[idx];
        out[idx] = x > 0.0f ? x : 0.0f;
    }
}

// `exp(x)`（`metal::precise::exp`。上記コメント「意味論の正」参照）。
kernel void ew_exp_f32(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = metal::precise::exp(a[idx]);
    }
}

// `tanh(x)`（`metal::precise::tanh`。上記コメント「意味論の正」参照）。
kernel void ew_tanh_f32(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = metal::precise::tanh(a[idx]);
    }
}

// 条件テンソルによる要素選択（`torch.where` 相当。イシュー #1637）。
// 真偽判定は `c != 0.0f`（`backend-cpu::elementwise::where_slice`・CUDA
// 側 `ew_where_f32` と同一契約。比較のみで libm 非経由）。3 入力とも
// 同長（ブロードキャスト非対応。本ファイル冒頭「ブロードキャスト」
// 節と同じ役割分担）。
kernel void ew_where_f32(
    device const float* cond [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& numel [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = (cond[idx] != 0.0f) ? a[idx] : b[idx];
    }
}

// マスク位置を定数で置換する（`torch.masked_fill` 相当。イシュー
// #1637）。真偽判定は `m != 0.0f`（`ew_where_f32` と同一契約）。
kernel void ew_masked_fill_f32(
    device const float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float& value [[buffer(3)]],
    constant uint& numel [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel) {
        out[idx] = (mask[idx] != 0.0f) ? value : x[idx];
    }
}

// ReLU backward マスクの選択（`BackendOps::relu_backward_mask_device`。
// イシュー #3218・設計 `docs/train-step-resident-parts-design.md` §3 行 3）。
// `out[i] = (mask[i] > 0.0) ? g[i] : +0.0f`。意味論の正は
// `autodiff::grad::elementwise_mul_mask(.., |v| v > 0.0)`。**乗算ではなく選択**
// （NaN×0・−x×0 で bit がずれるのを避ける）。`g`／`out` は `uint` として
// ビットをそのままコピーし、GPU 側での NaN payload 正規化や −0.0 の揺れを
// 構造的に排除する。mask が NaN のとき比較は偽で `+0.0`（ビット 0）を返す。
//
// マスクの正負は float 比較ではなく**ビット列（uint）で判定**する（イシュー
// #3218 reopen。Mac mini 実機で float 比較が正の非正規化数を 0 へ flush〈FTZ〉し
// CPU の `m > 0.0` と不一致だった。`docs/perf/logs/train-step-resident-parts-parity-3224/README.md`）。
// `mb != 0u`（±0 を除外。+0 は 0 ビット）かつ `mb <= 0x7F800000u`（符号ビット 0
// ＝負値・−0・負 NaN を除外し、+inf までを真・0x7F800001 以上の正 NaN を偽に
// する）は、全ビット列で FTZ なしの `as_float(mb) > 0.0` と同値。正の非正規化数
// （0x00000001..0x007FFFFF）は真になる。ホスト逐語モデルは
// `relu_mask_model::relu_mask_is_positive_bits`。
//
// 添字は `ulong`（`uint` 積の wraparound で境界検査を迂回されないため）。
// `g_transposed != 0` のとき `g` は格納 `[cols_l, rows_l]` を転置して読む
// （論理 `[rows_l, cols_l]` の `(r_l, c_l)` → 格納 `c_l * rows_l + r_l`）。
// `g_off`／`mask_off` は要素単位の view 起点で、`setBuffer` のバイトオフセット
// は使わない（ホスト側で `offset + numel <= u32::MAX` を検証済み）。
// 手動境界チェック（REQ-8）: `idx < numel` に加え view 終端（`g_end`／
// `mask_end`）も検査する。範囲外は書き込まず、出力は事前ゼロ確保のため
// `+0.0` のまま残る。
kernel void ew_relu_mask_select_f32(
    device const uint* g [[buffer(0)]],
    device const uint* mask [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rows_l [[buffer(4)]],
    constant uint& cols_l [[buffer(5)]],
    constant uint& g_transposed [[buffer(6)]],
    constant uint& g_off [[buffer(7)]],
    constant uint& mask_off [[buffer(8)]],
    constant uint& g_end [[buffer(9)]],
    constant uint& mask_end [[buffer(10)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < numel && cols_l != 0u) {
        ulong i = (ulong)idx;
        ulong gi;
        if (g_transposed != 0u) {
            ulong r_l = i / (ulong)cols_l;
            ulong c_l = i % (ulong)cols_l;
            gi = (ulong)g_off + c_l * (ulong)rows_l + r_l;
        } else {
            gi = (ulong)g_off + i;
        }
        ulong mi = (ulong)mask_off + i;
        if (gi < (ulong)g_end && mi < (ulong)mask_end) {
            uint mb = mask[mi];
            out[idx] = (mb != 0u && mb <= 0x7F800000u) ? g[gi] : 0u;
        }
    }
}

// ---- relu → マスク → 最終軸 max の融合（イシュー #5059）----
//
// `relu → add_bcast／masked_fill → reduce_max_axis` の 3 dispatch を 1 dispatch にまとめ、
// y（マスク適用後）と max を書く。意味論の正と bit 一致の対象:
//   - relu: `ew_relu_f32`（`x > 0.0f ? x : 0.0f`。NaN・-0 は +0）
//   - add: `ew_add_bcast_f32`（mode 0 = `mask + relu`、mode 1 = `relu + mask`）
//   - fill: `ew_masked_fill_f32`（mode 2 = `mask != 0.0f ? fill_value : relu`。NaN の mask は真）
//   - max: `reduce_max_axis_f32`（NaN は読み飛ばし・±0 は +0 優先・全部 NaN なら -inf）
// 対象は最終軸の縮約（inner = 1）。x は `[lanes, axis_len]` の連続行列で、mask の添字は
// `(row / mask_div) * axis_len + a`（`mask_div = 1`: x と同形、`mask_div = C`: `[B, 1, T]` のまま）。
// 1 simdgroup が 1 行を担当し、各 thread が `a = lane, lane + W, ...` を読み書きする（連続）。
// grid 位置の属性は `thread_position_in_grid`・`thread_index_in_simdgroup`・
// `threads_per_simdgroup`（いずれもスカラー uint）だけで、ベクトル型と混ぜない。
// 前提: threadgroup 幅は `threads_per_simdgroup` の倍数。ホスト側（`MetalElementwise`）が
// `threadExecutionWidth == 32` と最大 threadgroup 幅を確認した場合だけ起動する。
// `reduce.metal` の逐語コピー（NaN 判定・±0 を区別する全順序キー・-inf）。
inline bool rmm_is_nan(uint bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

inline uint rmm_max_key(uint bits) {
    return (bits >> 31) == 1u ? ~bits : (bits | 0x80000000u);
}

#define RMM_NEG_INF_BITS 0xFF800000u

// mode: 0 = add（mask が左オペランド）・1 = add（mask が右オペランド）・2 = fill。
inline float rmm_elem(float xv, float mv, uint mode, float fill_value) {
    float r = xv > 0.0f ? xv : 0.0f;
    if (mode == 0u) {
        return mv + r;
    }
    if (mode == 1u) {
        return r + mv;
    }
    return (mv != 0.0f) ? fill_value : r;
}

// 1 simdgroup = 1 lane。simdgroup の各 thread が a = lane, lane + W, ... を担当し（x・y・mask の
// 読み書きが連続 = coalesced）、最後に `simd_max` で全順序キーを縮約する。キーの全順序は max の
// 結合順に依存しない（同キー = 同 bit）ため、逐次版と bit 一致する。
// 前提: threadgroup 幅は `threads_per_simdgroup` の倍数（simdgroup が行をまたがない）。
kernel void ew_relu_mask_max_f32(
    device const float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* out_max [[buffer(3)]],
    constant uint& lanes [[buffer(4)]],
    constant uint& axis_len [[buffer(5)]],
    constant uint& mask_div [[buffer(6)]],
    constant uint& mask_len [[buffer(7)]],
    constant uint& mode [[buffer(8)]],
    constant float& fill_value [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_w [[threads_per_simdgroup]])
{
    uint row = gid / sg_w;
    // row・mask_div は simdgroup 内で一様なので、早期 return は simd_max の一様性を壊さない。
    if (row >= lanes || mask_div == 0u) {
        return;
    }
    ulong numel = (ulong)lanes * (ulong)axis_len;
    ulong base = (ulong)row * (ulong)axis_len;
    ulong mbase = ((ulong)row / (ulong)mask_div) * (ulong)axis_len;
    uint best_key = rmm_max_key(RMM_NEG_INF_BITS);
    // 64bit で回し、axis_len が u32 の上限付近でも a += sg_w が折り返さないようにする。
    for (ulong a = (ulong)lane; a < (ulong)axis_len; a += (ulong)sg_w) {
        ulong xi = base + a;
        ulong mi = mbase + a;
        float mv = (mi < (ulong)mask_len) ? mask[mi] : 0.0f;
        float xv = (xi < numel) ? x[xi] : 0.0f;
        float v = rmm_elem(xv, mv, mode, fill_value);
        if (xi < numel) {
            y[xi] = v;
        }
        uint bits = as_type<uint>(v);
        if (rmm_is_nan(bits)) {
            continue;
        }
        uint key = rmm_max_key(bits);
        if (key > best_key) {
            best_key = key;
        }
    }
    uint k = simd_max(best_key);
    if (lane == 0u) {
        // rmm_max_key の逆変換（上位ビットが立っていれば元は符号 0）。
        uint bits = (k >> 31) == 1u ? (k & 0x7FFFFFFFu) : ~k;
        out_max[row] = as_type<float>(bits);
    }
}
