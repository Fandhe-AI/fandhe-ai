//! 常駐学習チェーンの活性化部品（`BackendOps::activation_forward_device_tracked`／
//! `activation_backward_device_tracked` の Metal 実装。イシュー #4522・親 #4488）の、GPU 非依存な
//! 検証・計画モデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::activation_{forward,backward}_device_impl`（macOS 限定）が、最初の確保・
//! encode より前に [`chain_kind`]・[`plan_activation_forward`]・[`plan_activation_backward`] を呼んで
//! 全検査（A03・A04）を済ませ、返った計画を `activation_chain.rs` の encode 入口へ渡す。
//! `relu_mask_model`・`layer_norm_device_model` と同じ設計判断で `objc2` 系 FFI に触れないため
//! `cfg(target_os)` を付けず、Linux（CI）で検証できる。
//!
//! # 構成（承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15）
//! - 種別: Sigmoid・Tanh・Gelu のみ。`None`・`Relu`・未知の variant は `Unsupported`
//!   （ホストや恒等写像へ黙って落とさない。A08）。
//! - forward: 入力 view を行優先の連続とみなし、同 shape の新規バッファへ要素ごとに書く。
//! - backward: `g` の格納形・転置・`src` の論理形一致は [`crate::relu_mask_model::plan_relu_mask`] を
//!   流用する（ReLU マスク部品と同じ契約）。加えて両バッファの論理長が view 終端を覆うことを検査する。
//!
//! # 範囲
//! 新規 `unsafe` は持たない。

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, DeviceMatrixLayout};

use crate::relu_mask_model::{ReluMaskPlan, plan_relu_mask};

/// 常駐チェーンの活性化部品が受け付ける種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainActKind {
    /// 符号分岐形シグモイド。
    Sigmoid,
    /// `tanh`。
    Tanh,
    /// GELU 誤差関数版。
    Gelu,
}

/// [`Activation`] を部品種別へ写す。対応外（`None`・`Relu`・未知 variant）は `Unsupported`。
/// デバイス取得や確保より前に呼ぶ（書き込み前の拒否。store を poison しない）。
pub fn chain_kind(act: Activation) -> Result<ChainActKind, BackendError> {
    match act {
        Activation::Sigmoid => Ok(ChainActKind::Sigmoid),
        Activation::Tanh => Ok(ChainActKind::Tanh),
        Activation::Gelu => Ok(ChainActKind::Gelu),
        other => Err(BackendError::Unsupported(format!(
            "activation chain part: unsupported activation {other:?} (Sigmoid/Tanh/Gelu only)"
        ))),
    }
}

/// forward の検証済み起動パラメータ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActForwardPlan {
    /// 要素数（`shape` の積）。
    pub numel: usize,
    /// 入力の連結バッファ内先頭要素位置。
    pub src_off: usize,
    /// 入力の view 終端（`src_off + numel`）。
    pub src_end: usize,
    /// 出力 shape（入力 shape と同じ）。
    pub out_shape: Vec<usize>,
}

fn u32_ok(v: usize) -> bool {
    u32::try_from(v).is_ok()
}

/// forward の形状・offset・バッファ長を検証する（encode より前。A03・REQ-8）。
///
/// 要素数は `checked_mul`。カーネル引数は `uint` のため `numel`・`src_off + numel` が `u32::MAX`
/// 以下であること、`src_off + numel <= buf_len` を要求する（違反は `InvalidArgument`。fail-closed）。
pub fn plan_activation_forward(
    shape: &[usize],
    src_off: usize,
    buf_len: usize,
) -> Result<ActForwardPlan, BackendError> {
    let invalid = |msg: String| BackendError::InvalidArgument(format!("activation_forward: {msg}"));
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid("shape product overflows usize".to_string()))?;
    let end = src_off
        .checked_add(numel)
        .ok_or_else(|| invalid("src_offset + numel overflows usize".to_string()))?;
    if !u32_ok(numel) || !u32_ok(end) {
        return Err(invalid(format!(
            "numel={numel}, src_offset={src_off} exceed the u32 kernel-argument range"
        )));
    }
    if end > buf_len {
        return Err(invalid(format!(
            "view end {end} exceeds buffer length {buf_len}"
        )));
    }
    Ok(ActForwardPlan {
        numel,
        src_off,
        src_end: end,
        out_shape: shape.to_vec(),
    })
}

/// backward の検証済み起動パラメータ（ReLU マスク部品の計画に view 終端を足したもの）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActBackwardPlan {
    /// `g`・`src` の形状・offset の計画（`mask_off` は `src` の offset）。
    pub mask: ReluMaskPlan,
    /// `g` の view 終端（`g_off + numel`）。
    pub g_end: usize,
    /// `src` の view 終端（`src_off + numel`）。
    pub v_end: usize,
}

/// backward の形状・layout・offset・バッファ長を検証する（encode より前）。
/// backward カーネルは view の範囲外で status を返さず 0 を書くだけなので、範囲（`g_end`・`v_end` が
/// 論理長に収まること）の防御はこの plan だけが担う。plan を通さずに起動してはならない（#4564）。
/// 形状契約は [`plan_relu_mask`] と同じ（`g` は格納形 rank 2、`src` は論理形と一致）。
pub fn plan_activation_backward(
    g_shape: &[usize],
    g_off: usize,
    g_layout: DeviceMatrixLayout,
    g_buf_len: usize,
    src_shape: &[usize],
    src_off: usize,
    src_buf_len: usize,
) -> Result<ActBackwardPlan, BackendError> {
    let mask = plan_relu_mask(g_shape, g_off, g_layout, src_shape, src_off)?;
    // `plan_relu_mask` が offset + numel の u32 範囲を保証済みなので加算は overflow しない。
    let g_end = g_off + mask.numel;
    let v_end = src_off + mask.numel;
    if g_end > g_buf_len || v_end > src_buf_len {
        return Err(BackendError::InvalidArgument(format!(
            "activation_backward: view end exceeds buffer length (g_end={g_end}, g_len={g_buf_len}, \
             src_end={v_end}, src_len={src_buf_len})"
        )));
    }
    Ok(ActBackwardPlan { mask, g_end, v_end })
}

/// `shaders/activation_chain_backward.metal::chain_g_index` の逐語ホストモデル（論理要素 `idx` に
/// 対応する `g` の連結バッファ内位置）。`plan` は全フィールド公開で未検証の値が渡りうるため、
/// `cols == 0` と添字計算の overflow を checked 演算で拒否し `InvalidArgument` を返す（panic しない）。
pub fn backward_g_index(plan: &ReluMaskPlan, idx: usize) -> Result<usize, BackendError> {
    let invalid = |msg: &str| BackendError::InvalidArgument(format!("backward_g_index: {msg}"));
    if plan.g_transposed {
        if plan.cols == 0 {
            return Err(invalid("cols == 0"));
        }
        let r_l = idx / plan.cols;
        let c_l = idx % plan.cols;
        c_l.checked_mul(plan.rows)
            .and_then(|v| v.checked_add(r_l))
            .and_then(|v| v.checked_add(plan.g_off))
            .ok_or_else(|| invalid("index computation overflows usize"))
    } else {
        plan.g_off
            .checked_add(idx)
            .ok_or_else(|| invalid("g_off + idx overflows usize"))
    }
}

/// backward カーネルの添字計算・境界検査・`g * factor` を再現するホストモデル。`factor` は種別ごとの
/// 係数関数（カーネル内の式の写し。テストが渡す）。view 終端を超える添字は `+0.0` を書く。
pub fn activation_backward_host_model(
    plan: &ActBackwardPlan,
    g_storage: &[f32],
    v_storage: &[f32],
    factor: impl Fn(f32) -> f32,
) -> Result<Vec<f32>, BackendError> {
    let invalid =
        |msg: &str| BackendError::InvalidArgument(format!("activation_backward_host_model: {msg}"));
    // 公開フィールドの計画値は信頼せず再検証する（不正計画で添字加算が overflow し panic しないよう、
    // `relu_mask_select_host_model` と同じく checked 演算で numel・終端を突合する）。
    let numel = plan
        .mask
        .rows
        .checked_mul(plan.mask.cols)
        .ok_or_else(|| invalid("rows * cols overflows usize"))?;
    if numel != plan.mask.numel {
        return Err(invalid("plan.numel != rows * cols"));
    }
    let g_end = plan
        .mask
        .g_off
        .checked_add(numel)
        .ok_or_else(|| invalid("g_off + numel overflows usize"))?;
    let v_end = plan
        .mask
        .mask_off
        .checked_add(numel)
        .ok_or_else(|| invalid("mask_off + numel overflows usize"))?;
    if g_end != plan.g_end || v_end != plan.v_end {
        return Err(invalid("stored view end != offset + numel"));
    }
    if g_storage.len() < g_end || v_storage.len() < v_end {
        return Err(invalid("storage shorter than view end"));
    }
    let mut out = vec![0.0f32; numel];
    if plan.mask.cols == 0 {
        return Ok(out);
    }
    for (idx, slot) in out.iter_mut().enumerate() {
        let gi = backward_g_index(&plan.mask, idx)?;
        let vi = plan.mask.mask_off + idx;
        if gi < plan.g_end && vi < plan.v_end {
            *slot = g_storage[gi] * factor(v_storage[vi]);
        }
    }
    Ok(out)
}

/// forward カーネルの関数名（種別ごとに 1 本。実行時の種別コードは持たない）。
pub fn forward_kernel_name(kind: ChainActKind) -> &'static str {
    match kind {
        ChainActKind::Sigmoid => "chain_sigmoid_fwd_f32",
        ChainActKind::Tanh => "chain_tanh_fwd_f32",
        ChainActKind::Gelu => "chain_gelu_fwd_f32",
    }
}

/// backward カーネルの関数名（`shaders/activation_chain_backward.metal` の宣言と一致させる）。
pub fn backward_kernel_name(kind: ChainActKind) -> &'static str {
    match kind {
        ChainActKind::Sigmoid => "chain_sigmoid_bwd_f32",
        ChainActKind::Tanh => "chain_tanh_bwd_f32",
        ChainActKind::Gelu => "chain_gelu_bwd_f32",
    }
}

/// soft-f64 ヘルパー群の MSL ソース（`act_f64_*`・`act_f32_*`・`act_sigmoid`・`act_*_bwd`。先頭に
/// `#include <metal_stdlib>` を持つ。イシュー #4576）。Sigmoid forward と backward 3 本の先頭へ連結する。
pub const SOFT_F64_MSL_SRC: &str = include_str!("shaders/activation_chain_soft_f64.metal");

/// backward の MSL ソース（soft-f64 ヘルパー群 + 静的ファイル。`#pragma clang fp contract(off)` つき）。
/// `activation_chain_backward.metal` 単体では `act_*_bwd` が未定義なので、必ず本定数（連結後）を
/// コンパイルする。連結は固定の `&'static str` 同士で、外部入力は入らない（A03）。
pub const BACKWARD_MSL_SRC: &str = concat!(
    include_str!("shaders/activation_chain_soft_f64.metal"),
    "\n",
    include_str!("shaders/activation_chain_backward.metal")
);

/// Tanh・GELU の forward ソースの先頭（Tape の `scalar_unary`／`ew_tanh_f32` と同じ。pragma なし）。
const FORWARD_HEAD: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// forward の MSL ソースを生成する（Tape 参照との bit 一致を狙うため、Tape が使う式を共有する）。
///
/// - Gelu: `scalar_op_source` の prelude（`scalar_erf_f32`）と式の**同じ文字列**から作る
///   （Tape の `scalar_unary_gelu` と同じ式・同じ `compile_options()`。pragma は付けない）。
/// - Tanh: Tape の `ew_tanh_f32` と同じ `metal::precise::tanh`。
/// - Sigmoid: Tape はホストの `eval::sigmoid_scalar`（符号分岐形・ホスト libm の `expf`）で計算する。
///   `metal::precise::exp` はホスト libm と最終桁がずれる（#4520 で最大 5.96e-8 を実測）ため、
///   soft-f64 の `act_sigmoid`（ホストモデル `activation_soft_model::sigmoid_bits`。正しく丸める `exp`）を使う
///   （イシュー #4576）。macOS の `expf` は正しく丸められない入力を持つため Tape と bit 一致しない入力が
///   あり、Mac で実測した構成だけ REQ-2 統一複合判定で比べる（所有者決定 2026-11-28。監査記録 §23.10）。
///
/// 外部入力は埋め込まず、固定の `&'static str` だけを連結する（A03）。
pub fn forward_kernel_source(kind: ChainActKind) -> String {
    use fandhe_ai_tensor_core::ScalarUnaryOp;
    // Sigmoid は soft-f64 ヘルパー（自前の `#include` を持つ）を先頭に置く。他は従来どおりの先頭。
    let (head, prelude, expr): (&str, &str, &str) = match kind {
        ChainActKind::Sigmoid => (
            SOFT_F64_MSL_SRC,
            "",
            "as_type<float>(act_sigmoid(as_type<uint>(x)))",
        ),
        ChainActKind::Tanh => (FORWARD_HEAD, "", "metal::precise::tanh(x)"),
        ChainActKind::Gelu => (
            FORWARD_HEAD,
            crate::scalar_op_source::unary_prelude(ScalarUnaryOp::Gelu),
            crate::scalar_op_source::unary_expr(ScalarUnaryOp::Gelu)
                .unwrap_or("0.0f /* unreachable: Gelu is implemented */"),
        ),
    };
    let name = forward_kernel_name(kind);
    format!(
        r#"{head}
{prelude}kernel void {name}(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    constant uint& src_off [[buffer(3)]],
    constant uint& src_end [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {{
    if (gid >= numel) {{
        return;
    }}
    ulong si = (ulong)src_off + (ulong)gid;
    if (si < (ulong)src_end) {{
        float x = a[si];
        out[(ulong)gid] = {expr};
    }} else {{
        out[(ulong)gid] = 0.0f;
    }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// コメント行（`//`）を除いた本文（soft-f64 ヘルパーの説明コメントが禁止語を含むため）。
    fn code_only(s: &str) -> String {
        s.lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    const KINDS: [ChainActKind; 3] = [
        ChainActKind::Sigmoid,
        ChainActKind::Tanh,
        ChainActKind::Gelu,
    ];

    #[test]
    fn forward_sources_have_bounds_and_no_cross_thread_ops() {
        for kind in KINDS {
            let src = code_only(&forward_kernel_source(kind));
            assert!(src.contains(&format!("kernel void {}(", forward_kernel_name(kind))));
            assert!(src.contains("if (gid >= numel)"));
            assert!(src.contains("(ulong)src_off + (ulong)gid"));
            assert!(src.contains("si < (ulong)src_end"));
            for banned in [
                "threadgroup_barrier",
                "simd_",
                "threadgroup float",
                "pragma",
            ] {
                assert!(!src.contains(banned), "{kind:?} contains {banned}");
            }
        }
    }

    #[test]
    fn gelu_forward_shares_scalar_op_source_prelude_and_expr() {
        use fandhe_ai_tensor_core::ScalarUnaryOp;
        let src = forward_kernel_source(ChainActKind::Gelu);
        let tape = crate::scalar_op_source::unary_kernel_source(ScalarUnaryOp::Gelu).unwrap();
        let prelude = crate::scalar_op_source::unary_prelude(ScalarUnaryOp::Gelu);
        let expr = crate::scalar_op_source::unary_expr(ScalarUnaryOp::Gelu).unwrap();
        assert!(!prelude.is_empty());
        assert!(src.contains(prelude) && src.contains(expr));
        assert!(tape.contains(prelude) && tape.contains(expr));
    }

    #[test]
    fn tanh_forward_uses_same_precise_tanh_as_tape() {
        assert!(forward_kernel_source(ChainActKind::Tanh).contains("metal::precise::tanh(x)"));
    }

    #[test]
    fn backward_source_declares_kernels_with_guards() {
        for kind in KINDS {
            assert!(
                BACKWARD_MSL_SRC.contains(&format!("kernel void {}(", backward_kernel_name(kind)))
            );
        }
        assert!(BACKWARD_MSL_SRC.contains("#pragma clang fp contract(off)"));
        assert!(BACKWARD_MSL_SRC.contains("gid >= numel"));
        assert!(BACKWARD_MSL_SRC.contains("gi < (ulong)g_end && vi < (ulong)v_end"));
        let code: String = BACKWARD_MSL_SRC
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for banned in [
            "threadgroup_barrier",
            "simd_",
            "threadgroup float",
            "atomic",
        ] {
            assert!(!code.contains(banned), "backward contains {banned}");
        }
    }

    /// Sigmoid forward と backward は `metal::precise::exp`・f32 の erf・浮動小数点の係数計算を使わない
    /// （Tape とのずれの原因。イシュー #4576）。soft-f64 ヘルパーを連結している。
    #[test]
    fn sigmoid_and_backward_use_soft_f64_not_precise_exp() {
        let sig = code_only(&forward_kernel_source(ChainActKind::Sigmoid));
        let bwd = code_only(BACKWARD_MSL_SRC);
        for (name, src) in [("sigmoid forward", &sig), ("backward", &bwd)] {
            assert!(src.contains("inline ulong act_f64_exp("), "{name}");
            assert!(!src.contains("metal::precise::exp"), "{name}");
            assert!(!src.contains("fast::"), "{name}");
            assert!(!src.contains("scalar_erf_f32"), "{name}");
        }
        assert!(sig.contains("act_sigmoid(as_type<uint>(x))"));
        for f in ["act_sigmoid_bwd", "act_tanh_bwd", "act_gelu_bwd"] {
            assert!(bwd.contains(&format!("{f}(as_type<uint>(g[gi])")), "{f}");
        }
        // 連結後の先頭は `#include <metal_stdlib>`（ヘルパーより前に宣言が来る）。
        assert!(BACKWARD_MSL_SRC.contains("#include <metal_stdlib>"));
        assert!(
            BACKWARD_MSL_SRC.find("act_f64_exp").unwrap()
                < BACKWARD_MSL_SRC
                    .find("kernel void chain_sigmoid_bwd_f32(")
                    .unwrap()
        );
    }

    #[test]
    fn chain_kind_accepts_only_three_kinds() {
        assert_eq!(
            chain_kind(Activation::Sigmoid).unwrap(),
            ChainActKind::Sigmoid
        );
        assert_eq!(chain_kind(Activation::Tanh).unwrap(), ChainActKind::Tanh);
        assert_eq!(chain_kind(Activation::Gelu).unwrap(), ChainActKind::Gelu);
        for act in [Activation::None, Activation::Relu] {
            assert!(matches!(chain_kind(act), Err(BackendError::Unsupported(_))));
        }
    }

    #[test]
    fn forward_plan_checks_range_and_u32() {
        let p = plan_activation_forward(&[3, 4], 5, 17).unwrap();
        assert_eq!((p.numel, p.src_off, p.src_end), (12, 5, 17));
        assert_eq!(p.out_shape, vec![3, 4]);
        // view 終端がバッファ長を超える。
        assert!(plan_activation_forward(&[3, 4], 6, 17).is_err());
        // usize overflow。
        assert!(plan_activation_forward(&[usize::MAX, 2], 0, usize::MAX).is_err());
        // u32 超過。
        let big = u32::MAX as usize;
        assert!(plan_activation_forward(&[big], 1, usize::MAX).is_err());
        // 空形状は numel 0（呼び出し側は encode しない）。
        let e = plan_activation_forward(&[0, 4], 0, 0).unwrap();
        assert_eq!(e.numel, 0);
    }

    #[test]
    fn backward_plan_checks_shapes_and_lengths() {
        // Transposed: 格納 [4, 3] → 論理 [3, 4]。
        let p = plan_activation_backward(
            &[4, 3],
            2,
            DeviceMatrixLayout::Transposed,
            14,
            &[3, 4],
            1,
            13,
        )
        .unwrap();
        assert_eq!((p.mask.rows, p.mask.cols, p.mask.numel), (3, 4, 12));
        assert_eq!((p.g_end, p.v_end), (14, 13));
        // src の論理形不一致。
        assert!(
            plan_activation_backward(&[4, 3], 0, DeviceMatrixLayout::RowMajor, 12, &[3, 4], 0, 12)
                .is_err()
        );
        // view 終端超過。
        assert!(
            plan_activation_backward(&[3, 4], 1, DeviceMatrixLayout::RowMajor, 12, &[3, 4], 0, 12)
                .is_err()
        );
        // rank 不一致。
        assert!(
            plan_activation_backward(&[12], 0, DeviceMatrixLayout::RowMajor, 12, &[3, 4], 0, 12)
                .is_err()
        );
    }

    #[test]
    fn backward_host_model_transposed_index_matches_kernel() {
        // 格納 g は [cols=3, rows=2]（Transposed）。論理 (r, c) の g は格納 c*rows + r。
        let g: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let v = vec![1.0f32; 6];
        let plan =
            plan_activation_backward(&[3, 2], 0, DeviceMatrixLayout::Transposed, 6, &[2, 3], 0, 6)
                .unwrap();
        let out = activation_backward_host_model(&plan, &g, &v, |_| 1.0).unwrap();
        // 論理 [2, 3] 行優先: (0,0)=g[0],(0,1)=g[2],(0,2)=g[4],(1,0)=g[1],...
        assert_eq!(out, vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
    }

    #[test]
    fn backward_host_model_respects_offsets_and_ends() {
        let g: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let v: Vec<f32> = vec![2.0; 8];
        let plan =
            plan_activation_backward(&[2, 2], 3, DeviceMatrixLayout::RowMajor, 8, &[2, 2], 4, 8)
                .unwrap();
        let out = activation_backward_host_model(&plan, &g, &v, |x| x).unwrap();
        assert_eq!(out, vec![6.0, 8.0, 10.0, 12.0]);
        // storage が view 終端より短ければ型付きエラー。
        assert!(activation_backward_host_model(&plan, &g[..5], &v, |x| x).is_err());
    }

    #[test]
    fn backward_host_model_rejects_inconsistent_plan_without_panic() {
        let base = ActBackwardPlan {
            mask: ReluMaskPlan {
                rows: 2,
                cols: 1,
                numel: 2,
                g_transposed: false,
                g_off: usize::MAX,
                mask_off: 0,
            },
            g_end: 0,
            v_end: 0,
        };
        // g_off + numel が overflow する不正計画は panic せず InvalidArgument。
        let e = activation_backward_host_model(&base, &[], &[], |x| x).unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        // numel 不一致。
        let mut p = base;
        p.mask.g_off = 0;
        p.mask.numel = 3;
        assert!(matches!(
            activation_backward_host_model(&p, &[0.0; 4], &[0.0; 4], |x| x),
            Err(BackendError::InvalidArgument(_))
        ));
        // 保存終端が offset + numel と不一致。
        let mut p = base;
        p.mask.g_off = 0;
        assert!(matches!(
            activation_backward_host_model(&p, &[], &[], |x| x),
            Err(BackendError::InvalidArgument(_))
        ));
        // rows * cols が overflow。
        let mut p = base;
        p.mask.rows = usize::MAX;
        p.mask.cols = 2;
        assert!(matches!(
            activation_backward_host_model(&p, &[], &[], |x| x),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    #[test]
    fn backward_g_index_rejects_overflow_and_zero_cols_without_panic() {
        let p = ReluMaskPlan {
            rows: 1,
            cols: 1,
            numel: 1,
            g_transposed: false,
            g_off: usize::MAX,
            mask_off: 0,
        };
        assert!(matches!(
            backward_g_index(&p, 1),
            Err(BackendError::InvalidArgument(_))
        ));
        let mut t = p;
        t.g_transposed = true;
        t.rows = usize::MAX;
        t.cols = 2;
        t.g_off = 0;
        assert!(matches!(
            backward_g_index(&t, 3),
            Err(BackendError::InvalidArgument(_))
        ));
        t.cols = 0;
        assert!(matches!(
            backward_g_index(&t, 0),
            Err(BackendError::InvalidArgument(_))
        ));
        assert_eq!(
            backward_g_index(&ReluMaskPlan { g_off: 3, ..p }, 2).unwrap(),
            5
        );
    }

    #[test]
    fn backward_host_model_empty_shape_is_empty() {
        let plan =
            plan_activation_backward(&[0, 4], 0, DeviceMatrixLayout::RowMajor, 0, &[0, 4], 0, 0)
                .unwrap();
        assert!(
            activation_backward_host_model(&plan, &[], &[], |x| x)
                .unwrap()
                .is_empty()
        );
    }
}
