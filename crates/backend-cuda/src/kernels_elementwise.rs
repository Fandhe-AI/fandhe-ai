//! elementwise（二項 `add`／`mul`、単項 `relu`／`exp`／`tanh`、ほか where・
//! masked_fill・ReLU マスク選択）の CUDA C
//! カーネルソース（NVRTC 実行時コンパイル用の静的文字列。イシュー #599）。
//!
//! `elementwise.rs`（呼び出し元）は本モジュールの定数を
//! `nvrtc::compile_ptx` に渡し `CudaFunction` を得る。`kernels.rs`
//! （GEMM カーネル）と同じ理由でソースを `nvcc` 事前コンパイルせず文字列の
//! まま埋め込む（ビルド時に nvcc/CUDA ヘッダを一切要求しない。「CUDA
//! toolkit 非搭載環境でも `cargo build --workspace` が成立する」契約を
//! 維持する。`.claude/rules/deps-policy.md`）。
//!
//! # 意味論の正
//!
//! `backend-cpu::elementwise`（`crates/backend-cpu/src/elementwise.rs`）が
//! 意味論の正である。全カーネルとも加減乗算・比較のみで libm を経由せず
//! （`add`／`mul`／`relu`）、`relu` は `f32::max` 相当（`x > 0.0f ? x :
//! 0.0f`）で NaN 入力時に CPU 版と同じ扱い（NaN を伝播せず 0.0 を返す）に
//! なるよう比較演算子の向きを揃えている。`exp`／`tanh` は CUDA 組み込みの
//! `expf`／`tanhf`（単精度版。`double` 版 `exp`／`tanh` への暗黙昇格を避ける）
//! を用いる。GPU 側の丸めが CPU の `f32::exp`／`f32::tanh`（libm）と厳密
//! 一致する保証はないため、backend 間の数値突合は統一複合判定「相対誤差
//! 1e-3 未満 または 絶対誤差 1e-5 未満」（`.claude/rules/coding-rust.md`）で
//! 検証する（`tests/gemm_bias_act_parity.rs` の
//! `elementwise_matches_cpu_across_ops`（`#[ignore]`）で add／mul／relu／
//! exp／tanh の 5 演算を検証する）。
//!
//! # ブロードキャスト
//!
//! 本カーネルは同一長の 1 次元化済みバッファのみを扱う（ブロードキャスト
//! 非対応）。ブロードキャスト対応は呼び出し元（`ops.rs`）が
//! `Tensor::broadcast_with` → `contiguous()` で同一 shape へ実体化して
//! から本カーネルへ渡す契約とする（`backend-cpu::elementwise` の「2 層
//! 構成」における「スライスカーネル層」と同じ役割分担）。
//!
//! # REQ-8（カーネル境界検査規約）
//!
//! 全カーネルは `if (idx < numel)` の手動境界チェックを維持する。1
//! スレッド = 1 要素でグリッドを `div_ceil` により切り上げ生成するため、
//! 末尾ブロックでは `idx` が `numel` を超えるスレッドが必ず発生する
//! （`kernels.rs` の naive/tiled カーネルと同じ理由。
//! `.claude/rules/coding-rust.md` の REQ-8 規約）。`numel` はホスト側
//! （`elementwise.rs::validate_elementwise_dims`）で `i32::MAX` に収まる
//! ことを起動前に検証しており（`gemm.rs::validate_gemm_dims` の i32 積
//! ガードと同じ考え方）、カーネル内の `int` 算術（`idx`／`numel`）が
//! オーバーフローしないことをホスト側検証と合わせて保証する。

/// 1 スレッドブロックあたりのスレッド数（1 次元）。
///
/// GEMM の `TILE`（2 次元・共有メモリタイル境界）とは無関係の独立した
/// パラメータ（elementwise カーネルは共有メモリを使わないため、ブロック
/// サイズはオキュパンシ最適化のみが関心事）。PoC 実測なしの保守的な固定値
/// （256 = warp サイズ 32 の倍数でよく使われる値）とし、チューニングは
/// 別イシューのスコープとする（out-of-scope-tracking.md 対象）。
pub const EW_BLOCK_DIM: u32 = 256;

/// 二項加算 `out[i] = a[i] + b[i]`（f32）。
pub const EW_ADD_F32: &str = r#"
extern "C" __global__ void ew_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = a[idx] + b[idx];
    }
}
"#;

/// 二項乗算 `out[i] = a[i] * b[i]`（f32）。
pub const EW_MUL_F32: &str = r#"
extern "C" __global__ void ew_mul_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = a[idx] * b[idx];
    }
}
"#;

/// ReLU（`max(x, 0)`）。CPU 参照実装（`backend-cpu::elementwise::relu`）と
/// 同じ比較演算子の向き（`x > 0.0f`）を用いるため、NaN 入力時は Rust の
/// `f32::max` と同様 NaN を無視し `relu(NaN) == 0.0` を返す（本ファイル
/// 冒頭ドキュメントコメント「意味論の正」参照）。
pub const EW_RELU_F32: &str = r#"
extern "C" __global__ void ew_relu_f32(
    const float* __restrict__ a,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float x = a[idx];
        out[idx] = x > 0.0f ? x : 0.0f;
    }
}
"#;

/// `exp(x)`（単精度 `expf`）。
pub const EW_EXP_F32: &str = r#"
extern "C" __global__ void ew_exp_f32(
    const float* __restrict__ a,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = expf(a[idx]);
    }
}
"#;

/// `tanh(x)`（単精度 `tanhf`）。
pub const EW_TANH_F32: &str = r#"
extern "C" __global__ void ew_tanh_f32(
    const float* __restrict__ a,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = tanhf(a[idx]);
    }
}
"#;

/// 条件テンソルによる要素選択（`torch.where` 相当。イシュー #1637）。
/// 真偽判定は `c != 0.0f`（`backend-cpu::elementwise::where_slice` と
/// 同一契約。比較のみで libm 非経由）。3 入力とも同長（ブロードキャスト
/// 非対応。呼び出し元が事前に同一 shape へ実体化する契約は本モジュール
/// 冒頭の「ブロードキャスト」節と同じ）。
pub const EW_WHERE_F32: &str = r#"
extern "C" __global__ void ew_where_f32(
    const float* __restrict__ cond,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = (cond[idx] != 0.0f) ? a[idx] : b[idx];
    }
}
"#;

/// マスク位置を定数で置換する（`torch.masked_fill` 相当。イシュー
/// #1637）。真偽判定は `m != 0.0f`（`where_slice` と同一契約）。
pub const EW_MASKED_FILL_F32: &str = r#"
extern "C" __global__ void ew_masked_fill_f32(
    const float* __restrict__ x,
    const float* __restrict__ mask,
    float value,
    float* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = (mask[idx] != 0.0f) ? value : x[idx];
    }
}
"#;

/// ReLU マスク選択 `out[i] = (mask[i] > 0) ? g_logical[i] : +0.0`（f32。
/// イシュー #3221。`BackendOps::relu_backward_mask_device` の CUDA 実装）。
///
/// **乗算ではなく選択**: `g * (m > 0)` は NaN×0・負値×0 で bit がずれるため、
/// `g` は `__float_as_uint`／`__uint_as_float` でビットのまま通す（NaN の
/// payload・−0.0・inf を保存）。mask が NaN なら比較が偽で `+0.0`。
/// `g_transposed` が真なら `g` を格納 `[cols, rows]` として転置して読む
/// （論理 `[rows, cols]` の `(r, c)` は格納の `c * rows + r`）。`mask` は論理
/// 形の行優先。NVRTC 既定（`--ftz` なし）のため正の非正規化数の mask は
/// CPU の `v > 0.0` と同じく真になる。REQ-8: `idx < numel` に加え `gi < numel`
/// の手動境界検査を維持する。`numel == 0` はホスト側で起動しないため
/// `cols` の 0 除算は起きない。
pub const EW_RELU_MASK_SELECT_F32: &str = r#"
extern "C" __global__ void ew_relu_mask_select_f32(
    const float* __restrict__ g,
    const float* __restrict__ mask,
    float* __restrict__ out,
    int numel,
    int rows,
    int cols,
    int g_transposed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        int gi = idx;
        if (g_transposed) {
            int r_l = idx / cols;
            int c_l = idx - r_l * cols;
            gi = c_l * rows + r_l;
        }
        unsigned int bits = 0u;
        if (gi >= 0 && gi < numel && mask[idx] > 0.0f) {
            bits = __float_as_uint(g[gi]);
        }
        out[idx] = __uint_as_float(bits);
    }
}
"#;

/// 常駐学習チェーンの中間層活性化 forward `out[i] = act(pre[i])`（f32。イシュー #4371。
/// `BackendOps::activation_forward_device_tracked` の CUDA 実装）。`act` は 0 = Sigmoid・1 = Tanh・2 = Gelu（誤差関数版。#4372）
/// （ホスト側 `ops.rs::chain_act_code` が写す。未知の値は NaN を書き、黙った誤計算を避ける）。
///
/// 引数は二項カーネルの形 `(a, b, out, numel, tail..)` に合わせた共通起動経路
/// （`launch_binary_resident_with`）へ載せるため `b_unused` を取る（呼び出し側は `a` と同じバッファを
/// 渡す。本カーネルは読まない）。Sigmoid は CPU 参照（`eval::sigmoid_scalar`）と同じ符号分岐形
/// （`x >= 0` は `1 / (1 + exp(-x))`、負は `e / (1 + e)`。大きな負値での `exp` オーバーフロー回避）。
/// 加算・除算は `__f*_rn` で丸めを固定する。Gelu は Tape 経路の `scalar_unary` カーネル
/// （`kernels_scalar_op.rs` の `0.5f * x * (1.0f + erff(x * 0.70710678118654752f))`）と同じ式・同じ評価順で、
/// 積・和を `__fmul_rn`／`__fadd_rn` で固定して Tape 側と bit 一致させる。`expf`・`tanhf`・`erff` は CUDA の実装でホスト libm と最終桁が
/// ずれうる（REQ-2 統一複合判定の範囲。bit 一致は前提にしない）。
/// REQ-8: `idx < numel` の手動境界検査を維持する。NaN 入力は `x >= 0` が偽で else 枝へ入り NaN になる。
pub const EW_ACTIVATION_FWD_F32: &str = r#"
extern "C" __global__ void ew_activation_fwd_f32(
    const float* __restrict__ a,
    const float* __restrict__ b_unused,
    float* __restrict__ out,
    int numel,
    int act
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float x = a[idx];
        float y;
        if (act == 0) {
            if (x >= 0.0f) {
                y = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
            } else {
                float e = expf(x);
                y = __fdiv_rn(e, __fadd_rn(1.0f, e));
            }
        } else if (act == 1) {
            y = tanhf(x);
        } else if (act == 2) {
            float t = __fmul_rn(x, 0.70710678118654752f);
            y = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, erff(t)));
        } else {
            y = __uint_as_float(0x7fc00000u);
        }
        out[idx] = y;
    }
}
"#;

/// 常駐学習チェーンの中間層活性化 backward `out[i] = g_logical[i] * factor(v[i])`（f32。
/// イシュー #4371・#4372）。`v` は Sigmoid・Tanh では forward の**出力値**、Gelu では**前活性値** `x`
/// （いずれも行優先の論理形）、`act` は 0 = Sigmoid（`factor = v * (1 - v)`）・1 = Tanh
/// （`factor = 1 - v * v`）・2 = Gelu（`factor = Φ(x) + x·φ(x)`）。
///
/// Gelu の `factor` は Tape 経路（ホストの `tensor_core::scalar_op::gelu_erf_grad`）の逐語写し:
/// `f64` の Abramowitz–Stegun 近似 `erf`（最大絶対誤差 1.5e-7）と `exp` を使い、最後に 1 回だけ `f32` へ
/// 丸める。`erff` ベースの別式は Tape と最終桁がずれるため使わない。`f64` の積・和は `__d*_rn` で縮約を
/// 防ぐ（`exp` は CUDA の倍精度実装でホスト libm と最終桁がずれうる。bit 一致の成否は実測で記録する）。
///
/// CPU 参照（`autodiff::grad` の `*_grad_factor` ＋ `eval::mul`）と同じく **`factor` を f32 で確定してから
/// 1 回だけ `g` を掛ける**。`__fmul_rn`／`__fsub_rn` で丸めを固定し、`1 - v*v` の FMA 縮約を防ぐ
/// （縮約すると CPU 参照と bit がずれる）。`g_transposed` の添字式と `gi < numel` の手動境界検査は
/// `ew_relu_mask_select_f32` と同じ（`numel == 0` はホスト側で起動しないため `cols` の 0 除算は起きない）。
/// 未知の `act` は NaN を書く。
pub const EW_ACTIVATION_BWD_F32: &str = r#"
// `tensor_core::scalar_op::erf_f64` の逐語写し（A-S 7.1.26）。
__device__ double chain_erf_f64(double x) {
    const double A1 = 0.254829592;
    const double A2 = -0.284496736;
    const double A3 = 1.421413741;
    const double A4 = -1.453152027;
    const double A5 = 1.061405429;
    const double P = 0.3275911;
    double sign = (x < 0.0) ? -1.0 : 1.0;
    double ax = fabs(x);
    double t = __ddiv_rn(1.0, __dadd_rn(1.0, __dmul_rn(P, ax)));
    double poly = __dmul_rn(__dadd_rn(__dmul_rn(__dadd_rn(__dmul_rn(__dadd_rn(__dmul_rn(__dadd_rn(__dmul_rn(A5, t), A4), t), A3), t), A2), t), A1), t);
    double y = __dadd_rn(1.0, -__dmul_rn(poly, exp(__dmul_rn(-ax, ax))));
    return __dmul_rn(sign, y);
}

// `tensor_core::scalar_op::gelu_erf_grad` の逐語写し。結果は 1 回だけ f32 へ丸める。
__device__ float chain_gelu_erf_grad(float x) {
    double xf = (double)x;
    double cdf = __dmul_rn(0.5, __dadd_rn(1.0, chain_erf_f64(__dmul_rn(xf, 0.7071067811865476))));
    double pdf = __dmul_rn(0.3989422804014327, exp(__dmul_rn(__dmul_rn(-0.5, xf), xf)));
    return (float)__dadd_rn(cdf, __dmul_rn(xf, pdf));
}

extern "C" __global__ void ew_activation_bwd_f32(
    const float* __restrict__ g,
    const float* __restrict__ v,
    float* __restrict__ out,
    int numel,
    int rows,
    int cols,
    int g_transposed,
    int act
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        int gi = idx;
        if (g_transposed) {
            int r_l = idx / cols;
            int c_l = idx - r_l * cols;
            gi = c_l * rows + r_l;
        }
        float y = 0.0f;
        if (gi >= 0 && gi < numel) {
            float vv = v[idx];
            float factor;
            if (act == 0) {
                factor = __fmul_rn(vv, __fsub_rn(1.0f, vv));
            } else if (act == 1) {
                factor = __fsub_rn(1.0f, __fmul_rn(vv, vv));
            } else if (act == 2) {
                factor = chain_gelu_erf_grad(vv);
            } else {
                factor = __uint_as_float(0x7fc00000u);
            }
            y = __fmul_rn(g[gi], factor);
        }
        out[idx] = y;
    }
}
"#;
