//! `ScalarUnaryOp`／`ScalarBinaryOp` の CUDA C カーネルソース生成（式テンプレート）。
//!
//! `kernels_elementwise.rs`（固定 7 カーネルの静的文字列）と違い、任意 kind から NVRTC 実行時コンパイル用の
//! ソースを生成する。1 kind = 1 独立コンパイル単位（関数名は `scalar_unary_<kind_name>`／
//! `scalar_binary_<kind_name>`。`kind_name` は [`ScalarOpKind::kind_name`]）。NVRTC キャッシュキー・関数名は
//! `kind_name` のみに依存し（`scalar_op.rs` モジュール doc「#1635 への申し送り」）、`f32` ペイロードはソースへ埋め込まず
//! 起動引数で渡す（`unary_kernel_source` が `numel` の後ろへ `float p0, float p1` を宣言し、`elementwise.rs::run_unary`／
//! `run_scalar_unary_f32` が [`unary_payload`] の値をその順序で渡す）。
//!
//! - forward 数式の正: `tensor-core::scalar_op::{ScalarUnaryOp, ScalarBinaryOp}::apply` が単一情報源。
//!   `unary_expr`／`binary_expr` は言語境界のための意図的な CUDA C 版の複製（`docs/scalar-op-dispatch-design.md` §9）。
//! - 数値契約: NVRTC は `prec-div`／`prec-sqrt` が既定 true で IEEE 754 丸めのため、`Sub`・`Div`・`Sqrt`（`rsqrtf` は
//!   使わない）・`Neg`・`Abs` はホスト `f32` と bit 同一の想定（`NaN` の payload は処理系依存のためクラス一致）。
//!   `Pow`・`Log` 系・三角関数・`Gelu`／`GeluTanh` は CUDA libm とホスト glibc の ulp 一致が保証されず、REQ-2 複合判定のみで
//!   検証する。近似 intrinsic（`__logf` 等）と `double` 版への暗黙昇格は使わない。
//! - 対象 kind: binary は `Sub`・`Div`・`Pow`・比較（`Gt`／`Ge`／`Lt`／`Le`／`Eq`／`Ne`）、unary は `Sqrt`・`Neg`・`Abs`・`Log` 系・三角関数・`Clamp`・`Silu`・`Hardswish`・`LeakyRelu`・`Elu`・
//!   `Gelu`・`GeluTanh`・`Softplus`。ペイロードは `LeakyRelu`／`Elu` が [`UnaryPayload::One`]、`Clamp`／`Softplus`
//!   （ホスト `apply` の `ln_1p` 形を `log1pf`／`expf` へ逐語で写す）が [`UnaryPayload::Two`]。
//! - 対象外: 上記以外は `None` を返し、`ops::CudaBackendOps::scalar_unary`／`scalar_binary` が `BackendError::Unsupported` で
//!   ホスト参照実装へフォールバックする。`PowScalar`・`Relu`／`Exp`／`Tanh`／`Sigmoid`・`Add`／`Mul`／`Maximum`／`Minimum`・
//!   `Floor`〜`Erf` の 7 kind（#2145）・逆三角／双曲線関数 9 kind（`Atan`〜`Atanh`・`Atan2`。#2634）は GPU 専用カーネルが別イシューのスコープ外（`.claude/rules/out-of-scope-tracking.md`）で、
//!   `unary_expr` に明示 `None` arm を持つ。

use fandhe_ai_tensor_core::{ScalarBinaryOp, ScalarOpKind, ScalarUnaryOp};

/// GELU（誤差関数版）順伝播の CUDA C 式（`x` は入力 float）の単一定義。
///
/// Tape 経路（本ファイルの `unary_expr`）と常駐チェーン経路
/// （`kernels_elementwise.rs::EW_ACTIVATION_FWD_F32`。イシュー #4372）の双方が
/// `concat!` で同じ定数・演算順を取り込み、両経路の bit 一致が契約のため
/// 片側だけの変更によるずれを構造的に防ぐ（`concat!` に渡せるようマクロで
/// リテラルを返す）。積・和は `1.0f + erff(..)` のように乗算結果を直接加算へ
/// 渡さない形のため、NVRTC の FMA 縮約は起きない。
macro_rules! gelu_erf_fwd_expr {
    () => {
        "0.5f * x * (1.0f + erff(x * 0.70710678118654752f))"
    };
}
pub(crate) use gelu_erf_fwd_expr;

/// [`ScalarUnaryOp`] の CUDA C 式（変数名は `x`。ペイロードあり kind は
/// `p0`／`p1` も使う。[`unary_payload`] 参照）。未実装 kind は
/// `None`（呼び出し元がホスト参照実装へフォールバックする）。
fn unary_expr(op: ScalarUnaryOp) -> Option<&'static str> {
    match op {
        ScalarUnaryOp::Sqrt => Some("sqrtf(x)"),
        // `Neg`／`Abs` はホスト `f32` 演算（`-x`／`f32::abs`）と bit
        // 同一（モジュール doc「NVRTC 既定オプションと数値契約」参照）。
        ScalarUnaryOp::Neg => Some("-x"),
        ScalarUnaryOp::Abs => Some("fabsf(x)"),
        // 超越関数系（`Log`／`Log2`／`Log10`／`Sin`／`Cos`／`Tan`）は
        // 単精度 libm 名のみを使う（`__` プレフィックス付き近似
        // intrinsic・`double` 版への暗黙昇格は使わない）。
        ScalarUnaryOp::Log => Some("logf(x)"),
        ScalarUnaryOp::Log2 => Some("log2f(x)"),
        ScalarUnaryOp::Log10 => Some("log10f(x)"),
        ScalarUnaryOp::Sin => Some("sinf(x)"),
        ScalarUnaryOp::Cos => Some("cosf(x)"),
        ScalarUnaryOp::Tan => Some("tanf(x)"),
        // `ScalarUnaryOp::apply` の `Clamp` 分岐（`scalar_op.rs`）を
        // 逐語で写す（`isnan(x)` → `NaN` を伝播 / `p0 > p1`（min > max）
        // → 常に `p1`（max） / `x < p0` → `p0` / `x > p1` → `p1` /
        // それ以外 → `x`。`fminf`／`fmaxf`〈IEEE minNum/maxNum は非 NaN
        // 側を優先し `is_nan` 明示分岐と異なる〉は使わない。モジュール
        // doc「forward 数式の正」参照）。
        ScalarUnaryOp::Clamp { .. } => {
            Some("isnan(x) ? x : (p0 > p1 ? p1 : (x < p0 ? p0 : (x > p1 ? p1 : x)))")
        }
        // `ScalarUnaryOp::apply` の `LeakyRelu` 分岐（`scalar_op.rs`）を
        // 逐語で写す（`x >= 0` は `x`、それ以外は `p0 * x`。選択と乗算
        // のみのためホスト `f32` 演算と bit 同一になる想定。モジュール
        // doc「forward 数式の正」参照）。
        ScalarUnaryOp::LeakyRelu { .. } => Some("(x >= 0.0f) ? x : (p0 * x)"),
        // `ScalarUnaryOp::apply` の `Hardswish` 分岐を逐語で写す
        // （`x * (relu6(x + 3.0) / 6.0)`。乗算より先に `relu6(...) /
        // 6.0` を評価する演算順序を保つ——`scalar_op.rs` の該当分岐
        // コメント参照。`fminf`／`fmaxf`〈IEEE minNum/maxNum は非 NaN
        // 側を優先し `is_nan` 明示分岐と異なる〉は使わず、`+ / *` の
        // 三項演算のみで書くため `NaN` は比較が常に false で自然に
        // 伝播する）。
        ScalarUnaryOp::Hardswish => {
            Some("x * ((x + 3.0f < 0.0f) ? 0.0f : ((x + 3.0f > 6.0f) ? 6.0f : (x + 3.0f)) / 6.0f)")
        }
        // `ScalarUnaryOp::apply` の `Silu` 分岐（`x * sigmoid_stable(x)`。
        // `scalar_op.rs::sigmoid_stable` の符号分岐を鏡写しにし、大きな
        // `|x|` での `exp` overflow 挙動をホストと揃える）。超越関数
        // （`expf`）を含むため bit 同一を主張せず REQ-2 複合判定のみで
        // 検証する（モジュール doc「NVRTC 既定オプションと数値契約」と
        // 同じ扱い）。
        ScalarUnaryOp::Silu => Some(
            "(x >= 0.0f) ? (x * (1.0f / (1.0f + expf(-x)))) : (x * (expf(x) / (1.0f + expf(x))))",
        ),
        // `ScalarUnaryOp::apply` の `Elu` 分岐（`x > 0` は `x`、それ以外
        // は `p0 * expm1f(x)`。ホスト `f32::exp_m1` に対応する
        // `expm1f`）。超越関数のため REQ-2 複合判定のみで検証する。
        ScalarUnaryOp::Elu { .. } => Some("(x > 0.0f) ? x : (p0 * expm1f(x))"),
        // GELU（誤差関数版）: `ScalarUnaryOp::apply` の `Gelu` 分岐
        // （`gelu_erf` → `apply` が `f64` 精度の自作 `erf_f64` 近似を
        // 呼ぶ）とは異なり、CUDA 側は組み込み単精度 intrinsic `erff`
        // を使う（モジュール doc「forward 数式の正」参照。超越関数の
        // ため bit 同一は主張しない）。`1/sqrt(2)` は定数畳み込み。
        ScalarUnaryOp::Gelu => Some(gelu_erf_fwd_expr!()),
        // GELU（tanh 近似版）: `gelu_tanh_approx`（`scalar_op.rs`）と
        // 同じ演算順序（`x + 0.044715*x^3` → `0.7978846*(...)` →
        // `tanhf` → `0.5*x*(1+...)`）を単精度 `tanhf` で逐語再現する。
        ScalarUnaryOp::GeluTanh => {
            Some("0.5f * x * (1.0f + tanhf(0.7978846f * (x + 0.044715f * x * x * x)))")
        }
        // Softplus: `ScalarUnaryOp::apply` の `Softplus` 分岐
        // （`x*beta > threshold` で恒等・それ以外は `ln_1p(exp(beta*x))
        // / beta`）を `log1pf`／`expf` で逐語再現する（`f32::ln_1p` の
        // 桁落ち回避特性〈PR #1686 是正〉を維持）。`p0`＝`beta`・
        // `p1`＝`threshold`（`unary_payload` 参照）。
        ScalarUnaryOp::Softplus { .. } => Some("(x * p0 > p1) ? x : (log1pf(expf(p0 * x)) / p0)"),
        // イシュー #2145: `Floor`／`Ceil`／`Round`／`Sign`／
        // `Reciprocal`／`Rsqrt`／`Erf`（`PowScalar` は元から未実装）の
        // GPU 専用カーネルは別イシューのスコープ。`None` を明示し
        // `Unsupported` → ホスト参照実装（`ScalarUnaryOp::apply`）への
        // フォールバックへ委ねる（末尾ワイルドカードに任せず、新 kind
        // 追加の都度この match を見直すことを強制する）。
        ScalarUnaryOp::Floor
        | ScalarUnaryOp::Ceil
        | ScalarUnaryOp::Round
        | ScalarUnaryOp::Sign
        | ScalarUnaryOp::Reciprocal
        | ScalarUnaryOp::Rsqrt
        | ScalarUnaryOp::Erf => None,
        // イシュー #2634: 逆三角関数・双曲線関数 8 kind の GPU 専用カーネル
        // も別イシューのスコープ。明示 `None` でホスト参照実装
        // （`ScalarUnaryOp::apply`）へフォールバックする。
        ScalarUnaryOp::Atan
        | ScalarUnaryOp::Asin
        | ScalarUnaryOp::Acos
        | ScalarUnaryOp::Sinh
        | ScalarUnaryOp::Cosh
        | ScalarUnaryOp::Asinh
        | ScalarUnaryOp::Acosh
        | ScalarUnaryOp::Atanh => None,
        // イシュー #2635: 非有限値の判定 3 種と `NanToNum`（3 値ペイロード）の
        // GPU 専用カーネルも別イシューのスコープ。明示 `None` でホスト参照実装
        // （`ScalarUnaryOp::apply`）へフォールバックする。
        ScalarUnaryOp::IsNan
        | ScalarUnaryOp::IsInf
        | ScalarUnaryOp::IsFinite
        | ScalarUnaryOp::NanToNum { .. } => None,
        // イシュー #2649: SELU・CELU・Softsign・Hardsigmoid・LogSigmoid の GPU
        // 専用カーネルは別イシューのスコープ。明示 `None` でホスト参照実装
        // （`ScalarUnaryOp::apply`）へフォールバックする。`Celu` のペイロード
        // （`alpha`）はカーネル未実装のため `unary_payload` では使われない。
        ScalarUnaryOp::Selu
        | ScalarUnaryOp::Celu { .. }
        | ScalarUnaryOp::Softsign
        | ScalarUnaryOp::Hardsigmoid
        | ScalarUnaryOp::LogSigmoid => None,
        _ => None,
    }
}

/// [`ScalarBinaryOp`] の CUDA C 式（変数名は `a_v`／`b_v`）。比較演算は
/// `bool_to_f32`（`scalar_op.rs`）と同じ `0.0f`／`1.0f` を返す（`docs/
/// scalar-op-dispatch-design.md` §3.2「bool 出力」契約）。未実装 kind
/// は `None`。
fn binary_expr(op: ScalarBinaryOp) -> Option<&'static str> {
    match op {
        ScalarBinaryOp::Sub => Some("a_v - b_v"),
        ScalarBinaryOp::Div => Some("a_v / b_v"),
        ScalarBinaryOp::Pow => Some("powf(a_v, b_v)"),
        ScalarBinaryOp::Gt => Some("(a_v > b_v) ? 1.0f : 0.0f"),
        ScalarBinaryOp::Ge => Some("(a_v >= b_v) ? 1.0f : 0.0f"),
        ScalarBinaryOp::Lt => Some("(a_v < b_v) ? 1.0f : 0.0f"),
        ScalarBinaryOp::Le => Some("(a_v <= b_v) ? 1.0f : 0.0f"),
        ScalarBinaryOp::Eq => Some("(a_v == b_v) ? 1.0f : 0.0f"),
        ScalarBinaryOp::Ne => Some("(a_v != b_v) ? 1.0f : 0.0f"),
        // イシュー #2634: `Atan2` の GPU 専用カーネルは別イシューのスコープ。
        // 明示 `None` でホスト参照実装へフォールバックする。
        ScalarBinaryOp::Atan2 => None,
        _ => None,
    }
}

/// [`ScalarUnaryOp`] のカーネル起動引数として渡す `f32` ペイロード
/// （ソース文字列へは埋め込まない。モジュール doc「スコープ」参照）。
/// `None` はペイロードなし kind（起動引数列は既存 `numel` までで不変＝
/// bit 同一）、`Two([p0, p1])` は 2 引数ペイロード kind（現状 `Clamp`
/// のみ）。
pub(crate) enum UnaryPayload {
    None,
    /// 1 引数ペイロード（`LeakyRelu { negative_slope }`／
    /// `Elu { alpha }`。イシュー #1714）。
    One([f32; 1]),
    Two([f32; 2]),
}

impl UnaryPayload {
    /// カーネル起動引数として `numel` の後ろへ渡す順序どおりのスライス
    /// （空スライスは追加引数なし＝既存 kind と同じ起動引数列）。
    pub(crate) fn as_slice(&self) -> &[f32] {
        match self {
            Self::None => &[],
            Self::One(v) => v,
            Self::Two(v) => v,
        }
    }
}

/// `op` のカーネル起動ペイロードを返す（[`unary_kernel_source`] が
/// 宣言する `p0`／`p1` パラメータへ対応する値。呼び出し順は
/// `elementwise.rs::run_scalar_unary_f32` → `run_unary` が
/// `as_slice()` の順序で `numel` の後ろへ追加起動引数として渡す）。
pub(crate) fn unary_payload(op: ScalarUnaryOp) -> UnaryPayload {
    match op {
        ScalarUnaryOp::Clamp { min, max } => UnaryPayload::Two([min, max]),
        ScalarUnaryOp::LeakyRelu { negative_slope } => UnaryPayload::One([negative_slope]),
        ScalarUnaryOp::Elu { alpha } => UnaryPayload::One([alpha]),
        ScalarUnaryOp::Softplus { beta, threshold } => UnaryPayload::Two([beta, threshold]),
        _ => UnaryPayload::None,
    }
}

/// カーネル起動関数名（`load_function`／NVRTC キャッシュキーへ渡す。
/// `kind_name()` のみに依存しペイロード値を含まない。モジュール doc
/// 「#1635 への申し送り」参照）。
pub(crate) fn unary_function_name(op: ScalarUnaryOp) -> String {
    format!("scalar_unary_{}", op.kind_name())
}

/// [`unary_function_name`] の 2 項版。
pub(crate) fn binary_function_name(op: ScalarBinaryOp) -> String {
    format!("scalar_binary_{}", op.kind_name())
}

/// `op` の単項カーネルソースを生成する（未実装 kind は `None`）。
///
/// REQ-8（`.claude/rules/coding-rust.md`）: `if (idx < numel)` の手動
/// 境界チェックを維持する（`kernels_elementwise.rs` と同じ理由。1
/// スレッド = 1 要素でグリッドを `div_ceil` により切り上げ生成するため、
/// 末尾ブロックでは `idx` が `numel` を超えるスレッドが必ず発生する）。
pub(crate) fn unary_kernel_source(op: ScalarUnaryOp) -> Option<String> {
    let expr = unary_expr(op)?;
    let name = unary_function_name(op);
    // ペイロードあり kind（`Clamp` 等）は `numel` の後ろへ `float p0,
    // float p1` を追加宣言する（モジュール doc「スコープ」参照）。
    // ペイロード値自体はここへ埋め込まず、常に固定パラメータ名
    // （`p0`／`p1`）のみを使うため、`kind_name()` が同じ限り payload
    // 値が異なってもソース文字列は完全一致する（NVRTC キャッシュキーが
    // payload 非依存であることの根拠。単体テスト
    // `clamp_source_declares_payload_params_and_omits_values` 参照）。
    let payload_params = match unary_payload(op) {
        UnaryPayload::None => String::new(),
        UnaryPayload::One(_) => ", float p0".to_string(),
        UnaryPayload::Two(_) => ", float p0, float p1".to_string(),
    };
    Some(format!(
        r#"
extern "C" __global__ void {name}(
    const float* __restrict__ a,
    float* __restrict__ out,
    int numel{payload_params})
{{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {{
        float x = a[idx];
        out[idx] = {expr};
    }}
}}
"#
    ))
}

/// `op` の 2 項カーネルソースを生成する（[`unary_kernel_source`] と同型。
/// 未実装 kind は `None`）。
pub(crate) fn binary_kernel_source(op: ScalarBinaryOp) -> Option<String> {
    let expr = binary_expr(op)?;
    let name = binary_function_name(op);
    Some(format!(
        r#"
extern "C" __global__ void {name}(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int numel)
{{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {{
        float a_v = a[idx];
        float b_v = b[idx];
        out[idx] = {expr};
    }}
}}
"#
    ))
}

#[cfg(test)]
mod tests {
    //! 実機不要：生成ソースが REQ-8 の境界チェックを含み、未実装 kind は
    //! `None` を返すことをホスト側のみで固定する回帰テスト
    //! （`kernels_rmsnorm.rs::forward_kernels_do_not_use_approximate_rsqrtf`
    //! と同型の「静的ソース内容検査」）。

    use super::*;

    #[test]
    fn implemented_unary_kind_includes_bounds_check() {
        let src = unary_kernel_source(ScalarUnaryOp::Sqrt).expect("Sqrt must be implemented");
        assert!(src.contains("if (idx < numel)"));
        assert!(src.contains("scalar_unary_sqrt"));
        assert!(!src.contains("rsqrtf("));
    }

    /// イシュー #2145: 新 7 kind の GPU 専用カーネルはスコープ外で、
    /// `unary_kernel_source` は明示的に `None` を返す（末尾ワイルド
    /// カードへの依存を確認するのではなく、新 kind ごとの明示 arm が
    /// 存在することを固定する。`kind_name()` の申し送り「`_ => None`
    /// のみに頼らない」方針の回帰テスト）。
    #[test]
    fn new_2145_unary_kinds_are_unsupported() {
        for op in [
            ScalarUnaryOp::Floor,
            ScalarUnaryOp::Ceil,
            ScalarUnaryOp::Round,
            ScalarUnaryOp::Sign,
            ScalarUnaryOp::Reciprocal,
            ScalarUnaryOp::Rsqrt,
            ScalarUnaryOp::Erf,
        ] {
            assert!(
                unary_kernel_source(op).is_none(),
                "{op:?}: GPU カーネル未実装のため None のはず"
            );
        }
    }

    /// イシュー #2635: 非有限値の判定 3 種と `NanToNum` の GPU 専用カーネルは
    /// スコープ外で、`unary_kernel_source` は明示的に `None` を返す。
    #[test]
    fn new_2635_unary_kinds_are_unsupported() {
        for op in [
            ScalarUnaryOp::IsNan,
            ScalarUnaryOp::IsInf,
            ScalarUnaryOp::IsFinite,
            ScalarUnaryOp::NanToNum {
                nan: 0.0,
                posinf: f32::MAX,
                neginf: f32::MIN,
            },
        ] {
            assert!(
                unary_kernel_source(op).is_none(),
                "{op:?}: GPU カーネル未実装のため None のはず"
            );
        }
    }

    /// イシュー #2634: 逆三角関数・双曲線関数 9 kind の GPU 専用カーネルは
    /// スコープ外で、`unary_kernel_source`／`binary_kernel_source` は明示的に
    /// `None` を返す。
    #[test]
    fn new_2634_kinds_are_unsupported() {
        for op in [
            ScalarUnaryOp::Atan,
            ScalarUnaryOp::Asin,
            ScalarUnaryOp::Acos,
            ScalarUnaryOp::Sinh,
            ScalarUnaryOp::Cosh,
            ScalarUnaryOp::Asinh,
            ScalarUnaryOp::Acosh,
            ScalarUnaryOp::Atanh,
        ] {
            assert!(
                unary_kernel_source(op).is_none(),
                "{op:?}: GPU カーネル未実装のため None のはず"
            );
        }
        assert!(binary_kernel_source(ScalarBinaryOp::Atan2).is_none());
    }

    /// イシュー #2649: 活性化 5 kind の GPU 専用カーネルはスコープ外で、
    /// `unary_kernel_source` は明示的に `None` を返す。
    #[test]
    fn new_2649_unary_kinds_are_unsupported() {
        for op in [
            ScalarUnaryOp::Selu,
            ScalarUnaryOp::Celu { alpha: 1.0 },
            ScalarUnaryOp::Softsign,
            ScalarUnaryOp::Hardsigmoid,
            ScalarUnaryOp::LogSigmoid,
        ] {
            assert!(
                unary_kernel_source(op).is_none(),
                "{op:?}: GPU カーネル未実装のため None のはず"
            );
        }
    }

    #[test]
    fn implemented_binary_kinds_include_bounds_check() {
        for op in [
            ScalarBinaryOp::Sub,
            ScalarBinaryOp::Div,
            ScalarBinaryOp::Pow,
            ScalarBinaryOp::Gt,
            ScalarBinaryOp::Ge,
            ScalarBinaryOp::Lt,
            ScalarBinaryOp::Le,
            ScalarBinaryOp::Eq,
            ScalarBinaryOp::Ne,
        ] {
            let src = binary_kernel_source(op).expect("must be implemented");
            assert!(src.contains("if (idx < numel)"));
            assert!(src.contains(&binary_function_name(op)));
        }
    }

    /// #1701 の対象 8 kind が REQ-8 境界チェックを含み、単精度 libm のみ
    /// を使う（近似 intrinsic・`double` 版への暗黙昇格を含まない）ことを
    /// 静的ソース検査で固定する（`kernels_rmsnorm.rs` の同型契約）。
    #[test]
    fn transcendental_unary_kinds_include_bounds_check_and_use_precise_libm() {
        for op in [
            ScalarUnaryOp::Neg,
            ScalarUnaryOp::Abs,
            ScalarUnaryOp::Log,
            ScalarUnaryOp::Log2,
            ScalarUnaryOp::Log10,
            ScalarUnaryOp::Sin,
            ScalarUnaryOp::Cos,
            ScalarUnaryOp::Tan,
        ] {
            let src = unary_kernel_source(op)
                .unwrap_or_else(|| panic!("{} must be implemented by #1701", op.kind_name()));
            assert!(src.contains("if (idx < numel)"));
            assert!(src.contains(&unary_function_name(op)));
            // 近似 intrinsic（`__` プレフィックス）は使わない。
            assert!(!src.contains("__logf("));
            assert!(!src.contains("__log2f("));
            assert!(!src.contains("__log10f("));
            assert!(!src.contains("__sinf("));
            assert!(!src.contains("__cosf("));
            assert!(!src.contains("__tanf("));
            // `double` 版（`logf` ではなく `log` 等）への暗黙昇格も
            // 使わない（`sinf(` 等の単精度名のみを許容）。
            assert!(!src.contains(" log("));
            assert!(!src.contains(" log2("));
            assert!(!src.contains(" log10("));
            assert!(!src.contains(" sin("));
            assert!(!src.contains(" cos("));
            assert!(!src.contains(" tan("));
            assert!(!src.contains(" fabs("));
        }
    }

    #[test]
    fn comparison_ops_return_zero_or_one_literals() {
        // 比較 6 種は `bool_to_f32`（`scalar_op.rs`）と同じ `0.0f`／
        // `1.0f` を返す（`docs/scalar-op-dispatch-design.md` §3.2「bool
        // 出力」契約）。式に浮動小数点数以外の値（整数 `1`／`0` 等）が
        // 紛れていないことをソース内容で固定する。
        for op in [
            ScalarBinaryOp::Gt,
            ScalarBinaryOp::Ge,
            ScalarBinaryOp::Lt,
            ScalarBinaryOp::Le,
            ScalarBinaryOp::Eq,
            ScalarBinaryOp::Ne,
        ] {
            let src = binary_kernel_source(op).expect("must be implemented");
            assert!(src.contains("1.0f"), "{op:?} source must contain 1.0f");
            assert!(src.contains("0.0f"), "{op:?} source must contain 0.0f");
        }
    }

    #[test]
    fn clamp_source_declares_payload_params_and_omits_values() {
        let src = unary_kernel_source(ScalarUnaryOp::Clamp {
            min: 0.123,
            max: 4.567,
        })
        .expect("Clamp must be implemented");
        assert!(src.contains("float p0, float p1"));
        assert!(!src.contains("0.123"));
        assert!(!src.contains("4.567"));
        assert!(src.contains("if (idx < numel)"));
        assert!(src.contains("scalar_unary_clamp"));
    }

    #[test]
    fn clamp_source_is_payload_value_independent() {
        // NVRTC キャッシュキーが `kind_name()` のみに依存する契約
        // （`context_cache::cached_scalar_unary_kernel` doc 参照）の
        // 前提: 異なる payload 値でも生成ソースは完全一致する。
        let src_a = unary_kernel_source(ScalarUnaryOp::Clamp { min: 0.0, max: 1.0 })
            .expect("Clamp must be implemented");
        let src_b = unary_kernel_source(ScalarUnaryOp::Clamp {
            min: -5.0,
            max: 5.0,
        })
        .expect("Clamp must be implemented");
        assert_eq!(src_a, src_b);
    }

    #[test]
    fn clamp_source_does_not_use_fminf_fmaxf() {
        // `fminf`／`fmaxf`（IEEE minNum/maxNum。非 NaN 側を優先）は
        // `ScalarUnaryOp::apply` の `Clamp` 分岐（明示 `is_nan` 分岐）と
        // 数値契約が異なるため使わない（`kernels_rmsnorm.rs` の
        // `rsqrtf` 不在テストと同型）。
        let src = unary_kernel_source(ScalarUnaryOp::Clamp { min: 0.0, max: 1.0 })
            .expect("Clamp must be implemented");
        assert!(!src.contains("fminf("));
        assert!(!src.contains("fmaxf("));
    }

    #[test]
    fn payload_param_count_matches_source_for_all_implemented_unary_kinds() {
        // 実装済み unary kind すべてについて、ソース中の `float p`
        // パラメータ宣言数が `unary_payload(op).as_slice().len()` と
        // 一致することを固定する（引数個数の不一致はカーネル起動時
        // にしか露見しないため事前にホスト側で検出する）。
        for op in [
            ScalarUnaryOp::Sqrt,
            ScalarUnaryOp::Clamp { min: 0.0, max: 1.0 },
            ScalarUnaryOp::LeakyRelu {
                negative_slope: 0.1,
            },
            ScalarUnaryOp::Elu { alpha: 1.0 },
            ScalarUnaryOp::Gelu,
            ScalarUnaryOp::GeluTanh,
            ScalarUnaryOp::Softplus {
                beta: 1.0,
                threshold: 20.0,
            },
        ] {
            let src = unary_kernel_source(op).expect("must be implemented");
            let declared = src.matches("float p").count();
            let expected = unary_payload(op).as_slice().len();
            assert_eq!(
                declared, expected,
                "{op:?}: declared payload params ({declared}) != unary_payload len ({expected})"
            );
        }
    }

    #[test]
    fn unimplemented_kinds_return_none() {
        // `Log`（#1701）・`Silu`／`Hardswish`／`LeakyRelu`／`Elu`
        // （#1714）は実装済みになったため、番兵 kind を未実装のまま残る
        // kind（`Relu`／`Sigmoid`〈活性化系〉・`Add`／`Maximum`〈比較・
        // 算術以外の残り binary kind〉）へ付け替える（残すと未実装 kind
        // への `None` フォールバック契約の検証が消えてしまう）。
        assert!(unary_kernel_source(ScalarUnaryOp::Relu).is_none());
        assert!(unary_kernel_source(ScalarUnaryOp::Sigmoid).is_none());
        assert!(binary_kernel_source(ScalarBinaryOp::Add).is_none());
        assert!(binary_kernel_source(ScalarBinaryOp::Maximum).is_none());
    }

    #[test]
    fn function_names_are_kind_name_derived_and_stable() {
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Sqrt),
            "scalar_unary_sqrt"
        );
        assert_eq!(unary_function_name(ScalarUnaryOp::Neg), "scalar_unary_neg");
        assert_eq!(unary_function_name(ScalarUnaryOp::Abs), "scalar_unary_abs");
        assert_eq!(unary_function_name(ScalarUnaryOp::Log), "scalar_unary_log");
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Log2),
            "scalar_unary_log2"
        );
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Log10),
            "scalar_unary_log10"
        );
        assert_eq!(unary_function_name(ScalarUnaryOp::Sin), "scalar_unary_sin");
        assert_eq!(unary_function_name(ScalarUnaryOp::Cos), "scalar_unary_cos");
        assert_eq!(unary_function_name(ScalarUnaryOp::Tan), "scalar_unary_tan");
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Clamp { min: 0.0, max: 1.0 }),
            "scalar_unary_clamp"
        );
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Gelu),
            "scalar_unary_gelu"
        );
        assert_eq!(
            unary_function_name(ScalarUnaryOp::GeluTanh),
            "scalar_unary_gelu_tanh"
        );
        assert_eq!(
            unary_function_name(ScalarUnaryOp::Softplus {
                beta: 1.0,
                threshold: 20.0
            }),
            "scalar_unary_softplus"
        );
        assert_eq!(
            binary_function_name(ScalarBinaryOp::Sub),
            "scalar_binary_sub"
        );
        assert_eq!(
            binary_function_name(ScalarBinaryOp::Div),
            "scalar_binary_div"
        );
        assert_eq!(
            binary_function_name(ScalarBinaryOp::Pow),
            "scalar_binary_pow"
        );
        assert_eq!(binary_function_name(ScalarBinaryOp::Gt), "scalar_binary_gt");
        assert_eq!(binary_function_name(ScalarBinaryOp::Ge), "scalar_binary_ge");
        assert_eq!(binary_function_name(ScalarBinaryOp::Lt), "scalar_binary_lt");
        assert_eq!(binary_function_name(ScalarBinaryOp::Le), "scalar_binary_le");
        assert_eq!(binary_function_name(ScalarBinaryOp::Eq), "scalar_binary_eq");
        assert_eq!(binary_function_name(ScalarBinaryOp::Ne), "scalar_binary_ne");
    }

    /// `Neg`（`-x`）／`Abs`（`fabsf`）はホスト `f32` 演算と bit 同一に
    /// なる想定（モジュール doc 参照）。特殊値（`-0.0`／`NaN`）でも
    /// ホスト側の符号規約と一致することをここで明示しておく（NVRTC 実機
    /// 経由の parity テストは `tests/scalar_op_parity.rs` を参照）。
    #[test]
    fn neg_and_abs_host_reference_matches_documented_bit_contract() {
        assert_eq!(
            ScalarUnaryOp::Neg.apply(0.0_f32).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(
            ScalarUnaryOp::Neg.apply(-0.0_f32).to_bits(),
            (0.0_f32).to_bits()
        );
        assert_eq!(
            ScalarUnaryOp::Abs.apply(-0.0_f32).to_bits(),
            (0.0_f32).to_bits()
        );
        assert!(ScalarUnaryOp::Neg.apply(f32::NAN).is_nan());
        assert!(ScalarUnaryOp::Abs.apply(f32::NAN).is_nan());
    }

    /// イシュー #1714 の対象 4 kind（`Silu`／`Hardswish`／`LeakyRelu`／
    /// `Elu`）が REQ-8 境界チェック・関数名を含むことを固定する
    /// （CUDA 側「静的ソース内容検査」の方針を踏襲）。
    #[test]
    fn silu_hardswish_leaky_relu_elu_include_bounds_check() {
        for op in [
            ScalarUnaryOp::Silu,
            ScalarUnaryOp::Hardswish,
            ScalarUnaryOp::LeakyRelu {
                negative_slope: 0.1,
            },
            ScalarUnaryOp::Elu { alpha: 1.0 },
        ] {
            let src = unary_kernel_source(op)
                .unwrap_or_else(|| panic!("{} must be implemented by #1714", op.kind_name()));
            assert!(src.contains("if (idx < numel)"));
            assert!(src.contains(&unary_function_name(op)));
        }
    }

    /// `LeakyRelu`／`Elu` はペイロード値をソース文字列へ埋め込まない
    /// （NVRTC キャッシュキーが `kind_name()` のみに依存する契約。
    /// `clamp_source_is_payload_value_independent` と同型）。
    #[test]
    fn leaky_relu_and_elu_sources_are_payload_value_independent() {
        let lr_a = unary_kernel_source(ScalarUnaryOp::LeakyRelu {
            negative_slope: 0.01,
        })
        .expect("LeakyRelu must be implemented");
        let lr_b = unary_kernel_source(ScalarUnaryOp::LeakyRelu {
            negative_slope: 0.5,
        })
        .expect("LeakyRelu must be implemented");
        assert_eq!(lr_a, lr_b);
        assert!(!lr_a.contains("0.01"));
        assert!(!lr_a.contains("0.5"));

        let elu_a = unary_kernel_source(ScalarUnaryOp::Elu { alpha: 1.0 })
            .expect("Elu must be implemented");
        let elu_b = unary_kernel_source(ScalarUnaryOp::Elu { alpha: 2.5 })
            .expect("Elu must be implemented");
        assert_eq!(elu_a, elu_b);
        assert!(!elu_a.contains("2.5"));
    }

    /// `Silu`／`Elu` は超越関数（`expf`／`expm1f`）を単精度 libm 名の
    /// みで呼ぶ（近似 intrinsic・`double` 版への暗黙昇格を使わない。
    /// `transcendental_unary_kinds_include_bounds_check_and_use_precise_libm`
    /// と同方針）。
    #[test]
    fn silu_and_elu_use_precise_single_precision_libm() {
        let silu_src = unary_kernel_source(ScalarUnaryOp::Silu).expect("Silu must be implemented");
        assert!(silu_src.contains("expf("));
        assert!(!silu_src.contains("__expf("));
        assert!(!silu_src.contains(" exp("));

        let elu_src = unary_kernel_source(ScalarUnaryOp::Elu { alpha: 1.0 })
            .expect("Elu must be implemented");
        assert!(elu_src.contains("expm1f("));
        assert!(!elu_src.contains("__expm1f("));
        assert!(!elu_src.contains(" expm1("));
    }

    /// `Hardswish`／`LeakyRelu` は選択・算術のみで `fminf`／`fmaxf`
    /// （IEEE minNum/maxNum。`ScalarUnaryOp::apply` の明示分岐と数値
    /// 契約が異なる）を使わない（`clamp_source_does_not_use_fminf_fmaxf`
    /// と同方針）。
    #[test]
    fn hardswish_and_leaky_relu_do_not_use_fminf_fmaxf() {
        let hs_src =
            unary_kernel_source(ScalarUnaryOp::Hardswish).expect("Hardswish must be implemented");
        assert!(!hs_src.contains("fminf("));
        assert!(!hs_src.contains("fmaxf("));

        let lr_src = unary_kernel_source(ScalarUnaryOp::LeakyRelu {
            negative_slope: 0.1,
        })
        .expect("LeakyRelu must be implemented");
        assert!(!lr_src.contains("fminf("));
        assert!(!lr_src.contains("fmaxf("));
    }

    /// GELU（誤差関数版・tanh 近似版）のソースが REQ-8 境界チェックを
    /// 含み、単精度 intrinsic（`erff`／`tanhf`）のみを使うことを固定
    /// する（イシュー #1713）。
    #[test]
    fn gelu_kinds_include_bounds_check_and_use_single_precision_intrinsics() {
        let erf_src = unary_kernel_source(ScalarUnaryOp::Gelu).expect("Gelu must be implemented");
        assert!(erf_src.contains("if (idx < numel)"));
        assert!(erf_src.contains("scalar_unary_gelu("));
        assert!(erf_src.contains("erff("));
        assert!(!erf_src.contains("erf("));

        let tanh_src =
            unary_kernel_source(ScalarUnaryOp::GeluTanh).expect("GeluTanh must be implemented");
        assert!(tanh_src.contains("if (idx < numel)"));
        assert!(tanh_src.contains("scalar_unary_gelu_tanh("));
        assert!(tanh_src.contains("tanhf("));
    }

    /// GELU 2 kind はペイロードを持たないため生成ソースは `op` に
    /// 依存しない（`sqrt_source_is_payload_independent` と同型）。
    #[test]
    fn gelu_sources_are_payload_independent() {
        let a = unary_kernel_source(ScalarUnaryOp::Gelu).expect("Gelu implemented");
        let b = unary_kernel_source(ScalarUnaryOp::Gelu).expect("Gelu implemented");
        assert_eq!(a, b);
        assert!(!a.contains("float p"));
    }

    /// Softplus のソースが REQ-8 境界チェック・`p0`／`p1` ペイロード
    /// 宣言（値は埋め込まない）・`log1pf`／`expf` を含むことを固定する
    /// （`clamp_source_declares_payload_params_and_omits_values` と同型。
    /// イシュー #1713）。
    #[test]
    fn softplus_source_declares_payload_params_and_uses_log1pf_expf() {
        let src = unary_kernel_source(ScalarUnaryOp::Softplus {
            beta: 0.123,
            threshold: 4.567,
        })
        .expect("Softplus must be implemented");
        assert!(src.contains("float p0, float p1"));
        assert!(!src.contains("0.123"));
        assert!(!src.contains("4.567"));
        assert!(src.contains("if (idx < numel)"));
        assert!(src.contains("scalar_unary_softplus("));
        assert!(src.contains("log1pf("));
        assert!(src.contains("expf("));
    }

    #[test]
    fn softplus_source_is_payload_value_independent() {
        let src_a = unary_kernel_source(ScalarUnaryOp::Softplus {
            beta: 1.0,
            threshold: 20.0,
        })
        .expect("Softplus must be implemented");
        let src_b = unary_kernel_source(ScalarUnaryOp::Softplus {
            beta: 2.0,
            threshold: 1.0,
        })
        .expect("Softplus must be implemented");
        assert_eq!(src_a, src_b);
    }
}
