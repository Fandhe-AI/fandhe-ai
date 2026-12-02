//! ONNX `Conv`（1 次元・2 次元畳み込み。opset-13 系）オペ。
//!
//! `onnx::export_nn` が `fandhe_ai_autodiff::nn::Conv2d` を `ExportOp::Conv` へ写像する
//! 際の逆写像（interp 側）。import 専用の `MaxPool`／`AveragePool`（`pool.rs`）は export
//! allowlist と非対称（`docs/onnx-export-op-mapping.md` §2・§7）。
//!
//! `X: [N, Cin, H, W]`（2D）／`[N, Cin, L]`（1D）・`W: [Cout, Cin/group, kH, kW]`／
//! `[Cout, Cin/group, k]`（PyTorch `nn.Conv2d.weight`／`nn.Conv1d.weight` と同レイアウト）・
//! `B`（省略可）: `[Cout]`。1D は `conv_1d`（private）が 1D 長の属性（`kernel_shape`／
//! `strides`／`dilations` 長 1・`pads` 長 2 の対称のみ）を検証して 2D 経路（`conv_2d`）へ
//! 持ち上げる。**2D 経路の検証順序・`reason` 文字列はバイト単位で不変**
//! （`model_zoo_parity.rs`・`interop_onnx_model_zoo.rs` が `auto_pad` 等の文言を完全一致で照合）。
//!
//! 形状検査は [`fandhe_ai_tensor_core::Conv2dParams::new`] と
//! [`fandhe_ai_tensor_core::conv2d_out_shape`] へ委譲する（二重実装しない）。
//!
//! 数値契約: 直接ループ（`K_g` 軸は `(c_in_g, kh, kw)` の row-major）を `f32::mul_add` で
//! 累積する。autodiff の im2col+GEMM と結合順序が異なるため bit 完全一致は主張せず、
//! REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満。`.claude/rules/coding-rust.md`）
//! で検証する。境界検査（REQ-8）: 範囲外参照は範囲検査でゼロパディング扱いとし、`unsafe` な無検査アクセスは行わない。

use fandhe_ai_tensor_core::{Conv2dParams, ShapeError, Tensor, conv2d_out_shape};

use super::error::OpError;
use super::{MAX_UNTRUSTED_OUTPUT_ELEMENTS, output_elements_within_bound};

/// `Conv` が確保する出力バッファの総要素数（`n * cout * hout * wout`）を
/// [`MAX_UNTRUSTED_OUTPUT_ELEMENTS`] で上限検査する（DoS 対策。`pool.rs::ensure_pool_out_bound`
/// と同じ定数を使う）。
///
/// [`Conv2dParams::new`] は `padding` に上限を課さないため、`kernel_shape` が小さくても
/// テンソルを伴わない整数属性 `pads` だけで `hout`／`wout` を任意に増幅できる。
/// [`checked_conv_out_buffer_len`] は `usize` オーバーフローしか拒否しないため、
/// [`conv2d_out_shape`] で `hout`／`wout` を得た直後・確保や計算ループへ進む前に呼ぶ
/// （`Conv2dParams::new`／`conv2d_out_shape` の検査順序・`reason` 文字列には影響しない位置）。
fn ensure_conv_out_bound(n: usize, cout: usize, hout: usize, wout: usize) -> Result<(), OpError> {
    if output_elements_within_bound(&[n, cout, hout, wout]) {
        Ok(())
    } else {
        Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: 出力バッファの総要素数（n={n} * cout={cout} * hout={hout} * \
                 wout={wout}）が上限 {MAX_UNTRUSTED_OUTPUT_ELEMENTS} を超える \
                 （`pads` に起因する巨大な出力サイズは DoS 対策として拒否する）"
            ),
        })
    }
}

/// 出力バッファ長 `n * cout * hout * wout` を `checked_mul` の連鎖で検査する。
///
/// [`conv2d_out_shape`] は同じ積を検査済みだが、`conv` 本体はその結果を信頼して素の `*` で
/// 再計算しており、計算式が将来ズレると debug の overflow panic／release の wraparound
/// （小さいバッファを確保する境界外書き込みの引き金）へ倒れうる。そのため
/// `matmul.rs::checked_matmul_element_counts` と同じく、確保の直前でも独立に検査する。
fn checked_conv_out_buffer_len(
    n: usize,
    cout: usize,
    hout: usize,
    wout: usize,
) -> Result<usize, OpError> {
    n.checked_mul(cout)
        .and_then(|v| v.checked_mul(hout))
        .and_then(|v| v.checked_mul(wout))
        .ok_or(OpError::Shape(ShapeError::ElementCountOverflow))
}

/// `Conv` の属性。ONNX Conv-13 仕様の `auto_pad`／`dilations`／`group`／
/// `kernel_shape`／`pads`／`strides`（`AttributeProto` から後続の decode 層
/// が変換する想定。本モジュール自体は decode 層に依存しないプレーンな
/// 構造体で受け取る。`gemm.rs`／`layer_norm.rs` と同じ設計）。
///
/// `kernel_shape`／`strides`／`dilations`／`pads` は ONNX 仕様上省略可
/// （空 `Vec` で「未指定」を表す。[`conv`] が未指定時の既定値を適用する）。
/// `auto_pad` は本クレートが `"NOTSET"`（または欠落相当の空文字列）のみ
/// 対応する（`SAME_UPPER`／`SAME_LOWER`／`VALID` は `docs/onnx-export-op-
/// mapping.md` §7 に記載のとおり未対応。`.claude/rules/security.md` A03
/// に従い黙って `NOTSET` 扱いにはせず拒否する）。
#[derive(Debug, Clone)]
pub struct ConvAttrs {
    /// `kernel_shape`（`[kH, kW]`）。空なら重み shape から導出するため
    /// 検査をスキップする（ONNX 仕様の「省略時は W から推論」相当）。
    pub kernel_shape: Vec<i64>,
    /// `strides`（`[sH, sW]`）。空なら `[1, 1]`。
    pub strides: Vec<i64>,
    /// `pads`（`[h_begin, w_begin, h_end, w_end]`。ONNX 仕様の軸順）。
    /// 空なら `[0, 0, 0, 0]`。本クレートは対称パディング（`h_begin ==
    /// h_end` かつ `w_begin == w_end`）のみ対応する（`Conv2dParams` が
    /// 軸ごとの対称パディングのみ表現できるため）。
    pub pads: Vec<i64>,
    /// `dilations`（`[dH, dW]`）。空なら `[1, 1]`。
    pub dilations: Vec<i64>,
    /// `group`。
    pub group: i64,
    /// `auto_pad`。空文字列または `"NOTSET"` のみ受理する。空文字列は decode 層に依存しない
    /// Rust API の「未指定」sentinel（`Default::default()` の既定値）で、直接構築用の
    /// 受理条件。ONNX ワイヤ側では `interp.rs::attr_string` が「属性が存在して値が空」を
    /// 省略と同一視せず拒否し、`export_ops.rs::to_node_proto` も空なら属性を書き出さない。
    /// 属性欠落時の fallback は `"NOTSET"` のため、decode 層経由で空文字列になることはない。
    pub auto_pad: String,
}

impl Default for ConvAttrs {
    fn default() -> Self {
        ConvAttrs {
            kernel_shape: Vec::new(),
            strides: Vec::new(),
            pads: Vec::new(),
            dilations: Vec::new(),
            group: 1,
            auto_pad: String::new(),
        }
    }
}

/// `attrs` の `[usize; 2]` 属性（`strides`／`dilations`）を読む。空なら
/// `default`、長さ 2 以外または `i64 -> usize` 変換に失敗する要素があれば
/// [`OpError::InvalidConvAttribute`]。
fn parse_pair(
    name: &'static str,
    values: &[i64],
    default: [usize; 2],
) -> Result<[usize; 2], OpError> {
    if values.is_empty() {
        return Ok(default);
    }
    if values.len() != 2 {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `{name}` の長さは 2 でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    let mut out = [0usize; 2];
    for (i, &v) in values.iter().enumerate() {
        out[i] = usize::try_from(v).map_err(|_| OpError::InvalidConvAttribute {
            reason: format!("Conv: `{name}[{i}]` は非負でなければならない（実際 {v}）"),
        })?;
    }
    Ok(out)
}

/// `pads` 属性（ONNX 軸順 `[h_begin, w_begin, h_end, w_end]`）を読み、
/// `Conv2dParams` が表現できる対称パディング `[pH, pW]` へ変換する。空
/// なら `[0, 0]`。非負性・長さ 4・対称性（`h_begin == h_end`・`w_begin ==
/// w_end`）を検査する。
fn parse_pads(values: &[i64]) -> Result<[usize; 2], OpError> {
    if values.is_empty() {
        return Ok([0, 0]);
    }
    if values.len() != 4 {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `pads` の長さは 4 でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    let mut v = [0usize; 4];
    for (i, &x) in values.iter().enumerate() {
        v[i] = usize::try_from(x).map_err(|_| OpError::InvalidConvAttribute {
            reason: format!("Conv: `pads[{i}]` は非負でなければならない（実際 {x}）"),
        })?;
    }
    if v[0] != v[2] || v[1] != v[3] {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `pads` は対称（h_begin == h_end かつ w_begin == w_end）のみ対応する（実際 {v:?}）"
            ),
        });
    }
    Ok([v[0], v[1]])
}

/// `Conv(X, W, [B])` を計算する。`X` の rank で 1D（`conv_1d`。private のため
/// コードスパンで参照。`rank == 3`）／2D（`conv_2d`。それ以外）へディスパッチする。
/// rank 5 以上・rank 0〜2 は 2D 経路（`RankMismatch { op: "Conv(X)", expected: 4, .. }`）へ
/// そのまま流し、無言 fallback をしない（`W` の rank 検査は各経路が個別に行う）。
pub fn conv(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    attrs: &ConvAttrs,
) -> Result<Tensor<f32>, OpError> {
    if x.rank() == 3 {
        conv_1d(x, w, b, attrs)
    } else {
        conv_2d(x, w, b, attrs)
    }
}

/// `Conv` の 1D（`[N, Cin, L]`）入力を受理する。属性を 1D 長
/// （`kernel_shape`／`strides`／`dilations` 長 1・`pads` 長 2〈対称の
/// み〉）で検証してから `[N,Cin,1,L]`／`[Cout,Cin/g,1,k]` へ持ち上げ、
/// 2D 経路（`conv_2d`。intra-doc link ではなくコードスパンで参照する）を
/// 再利用する（モジュール doc 参照）。検証順序:
/// `W` の rank（3）→ `kernel_shape` 長・一致検査（指定されている場合）
/// → `strides`／`dilations`／`pads`（1D 長）→ 持ち上げ → `conv_2d`
/// 呼び出し → 出力を `[N,Cout,Lout]` へ戻す。
fn conv_1d(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    attrs: &ConvAttrs,
) -> Result<Tensor<f32>, OpError> {
    if w.rank() != 3 {
        return Err(OpError::RankMismatch {
            op: "Conv(W)",
            expected: 3,
            actual: w.rank(),
        });
    }
    let w_shape = w.shape();
    let (cout, cin_g, k) = (w_shape[0], w_shape[1], w_shape[2]);

    if !attrs.kernel_shape.is_empty() {
        if attrs.kernel_shape.len() != 1 {
            return Err(OpError::InvalidConvAttribute {
                reason: format!(
                    "Conv: `kernel_shape`（1D）の長さは 1 でなければならない（実際 {}）",
                    attrs.kernel_shape.len()
                ),
            });
        }
        let given =
            usize::try_from(attrs.kernel_shape[0]).map_err(|_| OpError::InvalidConvAttribute {
                reason: format!(
                    "Conv: `kernel_shape[0]`（1D）は非負でなければならない（実際 {}）",
                    attrs.kernel_shape[0]
                ),
            })?;
        if given != k {
            return Err(OpError::InvalidConvAttribute {
                reason: format!(
                    "Conv: `kernel_shape` [{given}]（1D）が重み shape [k]={k} と一致しない"
                ),
            });
        }
    }

    let stride = parse_scalar_1d("strides", &attrs.strides, 1)?;
    let dilation = parse_scalar_1d("dilations", &attrs.dilations, 1)?;
    let pad = parse_pads_1d(&attrs.pads)?;

    let x_shape = x.shape();
    let (n, cin, l) = (x_shape[0], x_shape[1], x_shape[2]);
    let x4 = x
        .contiguous()
        .reshape(&[n, cin, 1, l])
        .map_err(OpError::from)?;
    let w4 = w
        .contiguous()
        .reshape(&[cout, cin_g, 1, k])
        .map_err(OpError::from)?;

    let to_i64 = |name: &'static str, v: usize| {
        i64::try_from(v).map_err(|_| OpError::InvalidConvAttribute {
            reason: format!("Conv: `{name}`（1D 持ち上げ）が i64 範囲を超える（実際 {v}）"),
        })
    };
    let k_i64 = to_i64("kernel_shape", k)?;
    let stride_i64 = to_i64("strides", stride)?;
    let dilation_i64 = to_i64("dilations", dilation)?;
    let pad_i64 = to_i64("pads", pad)?;

    let attrs2d = ConvAttrs {
        kernel_shape: vec![1, k_i64],
        strides: vec![1, stride_i64],
        pads: vec![0, pad_i64, 0, pad_i64],
        dilations: vec![1, dilation_i64],
        group: attrs.group,
        auto_pad: attrs.auto_pad.clone(),
    };
    let y4 = conv_2d(&x4, &w4, b, &attrs2d)?;
    let y_shape = y4.shape().to_vec();
    let (yn, ycout, ylout) = (y_shape[0], y_shape[1], y_shape[3]);
    y4.reshape(&[yn, ycout, ylout]).map_err(OpError::from)
}

/// `strides`／`dilations`（1D。長さ 1）を読む。空なら `default`、長さ
/// 1 以外または `i64 -> usize` 変換に失敗する要素があれば
/// [`OpError::InvalidConvAttribute`]（`parse_pair` の 1D 版。intra-doc
/// link ではなくコードスパンで参照する。2D 経路
/// の `reason` 文字列を変更しないため独立した関数にする）。
fn parse_scalar_1d(name: &'static str, values: &[i64], default: usize) -> Result<usize, OpError> {
    if values.is_empty() {
        return Ok(default);
    }
    if values.len() != 1 {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `{name}`（1D）の長さは 1 でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    usize::try_from(values[0]).map_err(|_| OpError::InvalidConvAttribute {
        reason: format!(
            "Conv: `{name}[0]`（1D）は非負でなければならない（実際 {}）",
            values[0]
        ),
    })
}

/// `pads`（1D。ONNX 軸順 `[begin, end]`）を読み、対称パディングの単一
/// 値を返す（`parse_pads` の 1D 版。intra-doc link ではなくコードスパン
/// で参照する）。空なら `0`。長さ 2・非負性・
/// 対称性（`begin == end`）を検査する。
fn parse_pads_1d(values: &[i64]) -> Result<usize, OpError> {
    if values.is_empty() {
        return Ok(0);
    }
    if values.len() != 2 {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `pads`（1D）の長さは 2 でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    let mut v = [0usize; 2];
    for (i, &x) in values.iter().enumerate() {
        v[i] = usize::try_from(x).map_err(|_| OpError::InvalidConvAttribute {
            reason: format!("Conv: `pads[{i}]`（1D）は非負でなければならない（実際 {x}）"),
        })?;
    }
    if v[0] != v[1] {
        return Err(OpError::InvalidConvAttribute {
            reason: format!("Conv: `pads`（1D）は対称（begin == end）のみ対応する（実際 {v:?}）"),
        });
    }
    Ok(v[0])
}

/// `Conv(X, W, [B])` の 2D（`[N, Cin, H, W]`）本体。
///
/// 検証順序: `auto_pad` → `X`／`W` の rank（4）→ `strides`／`dilations`／
/// `pads` の属性検査（`parse_pair`／`parse_pads`。本モジュール内 private
/// 関数のため intra-doc link ではなくコードスパンで参照する）→ `kernel_shape`
/// 一致検査（指定されている場合）→ `group` の `i64 -> usize` 変換 →
/// [`Conv2dParams::new`]（0・オーバーフロー検査）→ [`conv2d_out_shape`]
/// （`Cin`／`Cout`／`groups` 整合・出力要素数検査）→ `B` の rank／長さ
/// 検査 → 直接ループでの計算。1 つでも失敗すれば以降の計算を行わない
/// （`.claude/rules/security.md` A08 の部分実行禁止と同じ規律）。
fn conv_2d(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    attrs: &ConvAttrs,
) -> Result<Tensor<f32>, OpError> {
    if !attrs.auto_pad.is_empty() && attrs.auto_pad != "NOTSET" {
        return Err(OpError::InvalidConvAttribute {
            reason: format!(
                "Conv: `auto_pad` は \"NOTSET\"（または省略）のみ対応する（実際 \"{}\"）",
                attrs.auto_pad
            ),
        });
    }
    if x.rank() != 4 {
        return Err(OpError::RankMismatch {
            op: "Conv(X)",
            expected: 4,
            actual: x.rank(),
        });
    }
    if w.rank() != 4 {
        return Err(OpError::RankMismatch {
            op: "Conv(W)",
            expected: 4,
            actual: w.rank(),
        });
    }

    let w_shape = w.shape();
    let (cout, cin_g, kh, kw) = (w_shape[0], w_shape[1], w_shape[2], w_shape[3]);

    if !attrs.kernel_shape.is_empty() {
        if attrs.kernel_shape.len() != 2 {
            return Err(OpError::InvalidConvAttribute {
                reason: format!(
                    "Conv: `kernel_shape` の長さは 2 でなければならない（実際 {}）",
                    attrs.kernel_shape.len()
                ),
            });
        }
        let given = parse_pair("kernel_shape", &attrs.kernel_shape, [kh, kw])?;
        if given != [kh, kw] {
            return Err(OpError::InvalidConvAttribute {
                reason: format!(
                    "Conv: `kernel_shape` {given:?} が重み shape [kH, kW]={:?} と一致しない",
                    [kh, kw]
                ),
            });
        }
    }

    let strides = parse_pair("strides", &attrs.strides, [1, 1])?;
    let dilations = parse_pair("dilations", &attrs.dilations, [1, 1])?;
    let pads = parse_pads(&attrs.pads)?;
    let group = usize::try_from(attrs.group).map_err(|_| OpError::InvalidConvAttribute {
        reason: format!(
            "Conv: `group` は 1 以上でなければならない（実際 {}）",
            attrs.group
        ),
    })?;

    let params = Conv2dParams::new([kh, kw], strides, pads, dilations, group).map_err(|e| {
        OpError::ConvParamsInvalid {
            reason: e.to_string(),
        }
    })?;

    let out_shape = conv2d_out_shape(x.shape(), w_shape, &params).map_err(OpError::from)?;
    let (n, _cin, _h, _w) = (out_shape[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (out_cout, hout, wout) = (out_shape[1], out_shape[2], out_shape[3]);
    debug_assert_eq!(out_cout, cout);

    if let Some(bias) = b {
        if bias.rank() != 1 {
            return Err(OpError::RankMismatch {
                op: "Conv(B)",
                expected: 1,
                actual: bias.rank(),
            });
        }
        if bias.shape()[0] != cout {
            return Err(OpError::LengthMismatch {
                op: "Conv",
                name: "bias",
                expected: cout,
                actual: bias.shape()[0],
            });
        }
    }

    let x_c = x.contiguous();
    let w_c = w.contiguous();
    let x_slice = x_c
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("Conv(X)"))?;
    let w_slice = w_c
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("Conv(W)"))?;
    let bias_slice = match b {
        Some(bias) => {
            let bc = bias.contiguous();
            let data = bc
                .as_slice()
                .ok_or(OpError::NonContiguousInternal("Conv(B)"))?
                .to_vec();
            Some(data)
        }
        None => None,
    };

    let (cin_total, h, w_in) = (x.shape()[1], x.shape()[2], x.shape()[3]);
    let cout_g = cout / group;
    let [sh, sw] = strides;
    let [ph, pw] = pads;
    let [dh, dw] = dilations;

    // `hout`／`wout` は `pads`（非信頼な ONNX 属性）で増幅されうるため、
    // `checked_conv_out_buffer_len`（オーバーフロー検査のみ）・直接計算
    // ループ・出力バッファ確保へ進む前に総出力要素数を上限検査する
    // （DoS 対策。`ensure_conv_out_bound` doc 参照）。
    ensure_conv_out_bound(n, cout, hout, wout)?;
    let out_buf_len = checked_conv_out_buffer_len(n, cout, hout, wout)?;
    let mut out = vec![0f32; out_buf_len];
    for ni in 0..n {
        for co in 0..cout {
            let g = co / cout_g;
            for oh in 0..hout {
                for ow in 0..wout {
                    let mut acc = 0f32;
                    for cg in 0..cin_g {
                        let cin = g * cin_g + cg;
                        // 境界検査（REQ-8）: パディング由来の範囲外参照はゼロパディングとし、
                        // `ih`／`iw` を `[0, h)`／`[0, w_in)` へ範囲検査してからのみ読む。
                        //
                        // `strides`／`dilations`／`pads` は非信頼な ONNX 属性で `usize::MAX`
                        // 近傍まで受理されうる（`Conv2dParams::new` は stride／dilation の上限を
                        // 課さない）。`oh * sh + khi * dh` を無検査で `i64` へ `as` キャストすると
                        // 負値へ折り返し、続く `- ph` が panic か誤判定になる（A03）。そのため
                        // `checked_mul`／`checked_add`／`checked_sub` を `usize` のまま連鎖させ、
                        // 表現不能（オーバーフロー・`ph`／`pw` 減算で負）な座標は範囲外として
                        // `continue` する。符号付き整数への `as` キャストは行わない。
                        for khi in 0..kh {
                            let ih = match oh
                                .checked_mul(sh)
                                .and_then(|a| khi.checked_mul(dh).map(|b| (a, b)))
                                .and_then(|(a, b)| a.checked_add(b))
                                .and_then(|unpadded| unpadded.checked_sub(ph))
                            {
                                Some(v) if v < h => v,
                                _ => continue,
                            };
                            for kwi in 0..kw {
                                let iw = match ow
                                    .checked_mul(sw)
                                    .and_then(|a| kwi.checked_mul(dw).map(|b| (a, b)))
                                    .and_then(|(a, b)| a.checked_add(b))
                                    .and_then(|unpadded| unpadded.checked_sub(pw))
                                {
                                    Some(v) if v < w_in => v,
                                    _ => continue,
                                };
                                let x_idx = ((ni * cin_total + cin) * h + ih) * w_in + iw;
                                let w_idx = ((co * cin_g + cg) * kh + khi) * kw + kwi;
                                let x_val = *x_slice
                                    .get(x_idx)
                                    .ok_or(OpError::NonContiguousInternal("Conv(X read)"))?;
                                let w_val = *w_slice
                                    .get(w_idx)
                                    .ok_or(OpError::NonContiguousInternal("Conv(W read)"))?;
                                acc = w_val.mul_add(x_val, acc);
                            }
                        }
                    }
                    if let Some(bias) = &bias_slice {
                        acc += bias.get(co).copied().unwrap_or(0.0);
                    }
                    let out_idx = ((ni * cout + co) * hout + oh) * wout + ow;
                    if let Some(slot) = out.get_mut(out_idx) {
                        *slot = acc;
                    } else {
                        return Err(OpError::NonContiguousInternal("Conv(out write)"));
                    }
                }
            }
        }
    }

    Tensor::new(out, &out_shape).map_err(OpError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_1x1_kernel_no_padding() {
        // 1x1 kernel・stride 1・padding 0 は per-pixel の線形結合になる。
        // X: [1,1,2,2], W: [1,1,1,1] = [2.0] -> Y = 2*X。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::new(vec![2.0], &[1, 1, 1, 1]).unwrap();
        let y = conv(&x, &w, None, &ConvAttrs::default()).unwrap();
        assert_eq!(y.shape(), &[1, 1, 2, 2]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 2.0);
        assert_eq!(y.get(&[0, 0, 1, 1]).unwrap(), 8.0);
    }

    #[test]
    fn known_value_3x3_input_2x2_kernel() {
        // X: [1,1,3,3] = [[1,2,3],[4,5,6],[7,8,9]], W: [1,1,2,2] = [[1,0],[0,1]]
        // (対角のみ 1)。padding 0, stride 1 -> Y: [1,1,2,2].
        // Y[0,0] = X[0,0]*1 + X[0,1]*0 + X[1,0]*0 + X[1,1]*1 = 1 + 5 = 6
        // Y[0,1] = X[0,1] + X[1,2] = 2 + 6 = 8
        // Y[1,0] = X[1,0] + X[2,1] = 4 + 8 = 12
        // Y[1,1] = X[1,1] + X[2,2] = 5 + 9 = 14
        let x = Tensor::<f32>::new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[1, 1, 3, 3],
        )
        .unwrap();
        let w = Tensor::<f32>::new(vec![1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]).unwrap();
        let y = conv(&x, &w, None, &ConvAttrs::default()).unwrap();
        assert_eq!(y.shape(), &[1, 1, 2, 2]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 6.0);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 8.0);
        assert_eq!(y.get(&[0, 0, 1, 0]).unwrap(), 12.0);
        assert_eq!(y.get(&[0, 0, 1, 1]).unwrap(), 14.0);
    }

    #[test]
    fn small_spatial_but_large_cout_and_pads_rejected() {
        // `Conv` の `pads` は `Conv2dParams::new` が上限を課さない属性のため、
        // `kernel_shape` が小さくても `pads` だけで `hout`／`wout` を増幅できる。
        // `hout * wout` は上限を下回るが、`n * cout` を掛けた実際の確保サイズ
        // （`ensure_conv_out_bound` の検査対象）は上限を超える組み合わせを選ぶ。
        //
        // kernel=1x1・pad=512 対称 -> hout=wout=1+2*512=1025
        // （1025^2=1,050,625 は上限 2^26=67,108,864 を大きく下回るが、
        // cout=64 を掛けた 67,240,000 は上限を超える）。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let w = Tensor::<f32>::zeros(&[64, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            pads: vec![512, 512, 512, 512],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn ensure_conv_out_bound_accepts_at_cap_and_rejects_over_cap() {
        assert!(ensure_conv_out_bound(1, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS).is_ok());
        assert!(ensure_conv_out_bound(1, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1).is_err());
        // オーバーフローも上限超過として拒否する。
        assert!(ensure_conv_out_bound(1, 1, usize::MAX, 2).is_err());
    }

    #[test]
    fn asymmetric_kernel_catches_transposed_pads() {
        // `ph != pw`（非対称 kernel_shape を伴う入力）で pads 順を検証する。
        // X: [1,1,1,4] (H=1, W=4), kernel [1,3] (kH=1, kW=3), padding [0,1] (pH=0, pW=1).
        // pads(ONNX順) = [0,1,0,1] -> parse_pads は [pH=0, pW=1] へ変換される。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 1, 4]).unwrap();
        let w = Tensor::<f32>::new(vec![1.0, 1.0, 1.0], &[1, 1, 1, 3]).unwrap();
        let attrs = ConvAttrs {
            pads: vec![0, 1, 0, 1],
            ..ConvAttrs::default()
        };
        let y = conv(&x, &w, None, &attrs).unwrap();
        // pW=1・kW=3・stride=1 -> Wout = (4 + 2*1 - 3) + 1 = 4
        assert_eq!(y.shape(), &[1, 1, 1, 4]);
        // padded input: [0, 1, 2, 3, 4, 0]
        // Y[0]=0+1+2=3, Y[1]=1+2+3=6, Y[2]=2+3+4=9, Y[3]=3+4+0=7
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 3.0);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 6.0);
        assert_eq!(y.get(&[0, 0, 0, 2]).unwrap(), 9.0);
        assert_eq!(y.get(&[0, 0, 0, 3]).unwrap(), 7.0);
    }

    #[test]
    fn groups_split_channels() {
        // Cin=2, Cout=2, groups=2 -> 各グループは独立した 1x1 の Cin=1 -> Cout=1。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 2, 1, 2]).unwrap();
        // W: [Cout=2, Cin/g=1, 1, 1] = [10, 100]
        let w = Tensor::<f32>::new(vec![10.0, 100.0], &[2, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            group: 2,
            ..ConvAttrs::default()
        };
        let y = conv(&x, &w, None, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 2, 1, 2]);
        // channel 0 (group0): x=[1,2] * 10 = [10, 20]
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 10.0);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 20.0);
        // channel 1 (group1): x=[3,4] * 100 = [300, 400]
        assert_eq!(y.get(&[0, 1, 0, 0]).unwrap(), 300.0);
        assert_eq!(y.get(&[0, 1, 0, 1]).unwrap(), 400.0);
    }

    #[test]
    fn bias_is_added_per_out_channel() {
        let x = Tensor::<f32>::new(vec![1.0], &[1, 1, 1, 1]).unwrap();
        let w = Tensor::<f32>::new(vec![2.0], &[1, 1, 1, 1]).unwrap();
        let bias = Tensor::<f32>::new(vec![5.0], &[1]).unwrap();
        let y = conv(&x, &w, Some(&bias), &ConvAttrs::default()).unwrap();
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 2.0 * 1.0 + 5.0);
    }

    #[test]
    fn rank_mismatch_rejected() {
        // `X` rank 3 は 1D 経路（`conv_1d`）へ進むため、期待エラーは `Conv(W)`
        // （1D は `W` rank 3 を要求する）になる。
        let x = Tensor::<f32>::zeros(&[1, 1, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let err = conv(&x, &w, None, &ConvAttrs::default()).unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "Conv(W)",
                expected: 3,
                actual: 4,
            }
        ));
    }

    #[test]
    fn rank5_input_rejected_via_2d_path() {
        // rank 5 は 1D（rank 3）にも該当しないため 2D 経路へ流れ、既存の
        // `Conv(X)` rank 検査で拒否される。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let err = conv(&x, &w, None, &ConvAttrs::default()).unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "Conv(X)",
                expected: 4,
                actual: 5,
            }
        ));
    }

    #[test]
    fn conv1d_identity_kernel_no_padding() {
        // X: [1,1,4] = [1,2,3,4], W: [1,1,1] = [2.0] -> Y = 2*X
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap();
        let w = Tensor::<f32>::new(vec![2.0], &[1, 1, 1]).unwrap();
        let y = conv(&x, &w, None, &ConvAttrs::default()).unwrap();
        assert_eq!(y.shape(), &[1, 1, 4]);
        assert_eq!(y.get(&[0, 0, 0]).unwrap(), 2.0);
        assert_eq!(y.get(&[0, 0, 3]).unwrap(), 8.0);
    }

    #[test]
    fn conv1d_matches_2d_lift_with_same_weights() {
        // Conv1d(X,W) と、同じ重みを 2D へ持ち上げた Conv2d(X',W') が
        // bit 一致することを確認する（実装計画 §3.3 の bit 一致主張の 1 つ）。
        let x1d = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5]).unwrap();
        let w1d = Tensor::<f32>::new(vec![1.0, 0.0, -1.0], &[1, 1, 3]).unwrap();
        let attrs1d = ConvAttrs {
            pads: vec![1, 1],
            ..ConvAttrs::default()
        };
        let y1d = conv(&x1d, &w1d, None, &attrs1d).unwrap();

        let x2d = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 1, 5]).unwrap();
        let w2d = Tensor::<f32>::new(vec![1.0, 0.0, -1.0], &[1, 1, 1, 3]).unwrap();
        let attrs2d = ConvAttrs {
            pads: vec![0, 1, 0, 1],
            ..ConvAttrs::default()
        };
        let y2d = conv(&x2d, &w2d, None, &attrs2d).unwrap();

        assert_eq!(y1d.shape(), &[1, 1, 5]);
        assert_eq!(y2d.shape(), &[1, 1, 1, 5]);
        for i in 0..5 {
            assert_eq!(
                y1d.get(&[0, 0, i]).unwrap(),
                y2d.get(&[0, 0, 0, i]).unwrap()
            );
        }
    }

    #[test]
    fn conv1d_bias_stride_dilation_group() {
        // group=2 で Cin=2,Cout=2, stride=2, dilation=1, bias あり。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3]).unwrap();
        let w = Tensor::<f32>::new(vec![10.0, 100.0], &[2, 1, 1]).unwrap();
        let bias = Tensor::<f32>::new(vec![1.0, 2.0], &[2]).unwrap();
        let attrs = ConvAttrs {
            strides: vec![2],
            group: 2,
            ..ConvAttrs::default()
        };
        let y = conv(&x, &w, Some(&bias), &attrs).unwrap();
        // channel0 (group0): x=[1,2,3] stride2 -> taps [1,3]*10 + bias1 = [11, 31]
        assert_eq!(y.shape(), &[1, 2, 2]);
        assert_eq!(y.get(&[0, 0, 0]).unwrap(), 1.0 * 10.0 + 1.0);
        assert_eq!(y.get(&[0, 0, 1]).unwrap(), 3.0 * 10.0 + 1.0);
        // channel1 (group1): x=[4,5,6] stride2 -> taps [4,6]*100 + bias2
        assert_eq!(y.get(&[0, 1, 0]).unwrap(), 4.0 * 100.0 + 2.0);
        assert_eq!(y.get(&[0, 1, 1]).unwrap(), 6.0 * 100.0 + 2.0);
    }

    #[test]
    fn conv1d_asymmetric_pads_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            pads: vec![0, 1],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn conv1d_kernel_shape_length_mismatch_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            kernel_shape: vec![1, 1],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn conv1d_weight_rank_mismatch_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let err = conv(&x, &w, None, &ConvAttrs::default()).unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "Conv(W)",
                expected: 3,
                actual: 4,
            }
        ));
    }

    #[test]
    fn non_notset_auto_pad_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            auto_pad: "SAME_UPPER".to_string(),
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn asymmetric_pads_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            pads: vec![0, 0, 1, 0],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn negative_pads_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            pads: vec![-1, 0, -1, 0],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn kernel_shape_mismatch_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 3, 3]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let attrs = ConvAttrs {
            kernel_shape: vec![3, 3],
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidConvAttribute { .. }));
    }

    #[test]
    fn cin_group_mismatch_rejected_via_conv2d_out_shape() {
        // Cin=3, groups=2 -> 3 % 2 != 0 -> conv2d_out_shape が Shape エラーを返す。
        let x = Tensor::<f32>::zeros(&[1, 3, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[2, 1, 1, 1]).unwrap();
        let attrs = ConvAttrs {
            group: 2,
            ..ConvAttrs::default()
        };
        let err = conv(&x, &w, None, &attrs).unwrap_err();
        assert!(matches!(err, OpError::Shape(_)));
    }

    #[test]
    fn bias_length_mismatch_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let w = Tensor::<f32>::zeros(&[2, 1, 1, 1]).unwrap();
        let bias = Tensor::<f32>::zeros(&[3]).unwrap();
        let err = conv(&x, &w, Some(&bias), &ConvAttrs::default()).unwrap_err();
        assert!(matches!(err, OpError::LengthMismatch { op: "Conv", .. }));
    }

    // 回帰テスト: 非信頼な `pads`／`strides` の巨大値が `Conv2dParams::new`／
    // `conv2d_out_shape` の事前検査を通っても、座標計算が panic しないことを確認する
    // （`x: [1,1,3,3]`・`w: [1,1,2,2]`・`pads = [2^62; 4]`・`strides = [i64::MAX; 2]`）。
    // - `2 * 2^62` は `usize` で `checked_mul` を通り、`hout = wout = 2` になる。
    // - `oh=1, khi=1` の `oh*sh + khi*dh = 2^63` を `as i64` すると `i64::MIN` へ折り返し、
    //   続く `- ph` が debug build で panic する。`checked_*` 連鎖は `2^63 - 2^62 = 2^62 >= h`
    //   で範囲外として `continue` する。
    // - 全入力位置がパディング領域内になるため出力は全ゼロの `Ok`。
    #[test]
    fn huge_pads_and_strides_no_longer_panic_and_yield_zero_output() {
        let x = Tensor::<f32>::zeros(&[1, 1, 3, 3]).unwrap();
        let w = Tensor::<f32>::zeros(&[1, 1, 2, 2]).unwrap();
        let huge_pad = 1i64 << 62;
        let attrs = ConvAttrs {
            pads: vec![huge_pad, huge_pad, huge_pad, huge_pad],
            strides: vec![i64::MAX, i64::MAX],
            dilations: vec![1, 1],
            ..ConvAttrs::default()
        };
        let out = conv(&x, &w, None, &attrs).expect(
            "巨大な pads/strides は範囲外として fail-closed に continue し、panic せず Ok を返す",
        );
        assert_eq!(out.shape(), &[1, 1, 2, 2]);
        let out_c = out.contiguous();
        let out_slice = out_c.as_slice().unwrap();
        assert!(
            out_slice.iter().all(|&v| v == 0.0),
            "全入力位置がパディング領域内のため出力は全ゼロのはず: {out_slice:?}"
        );
    }

    // 左結合の中間積 `n * cout` がオーバーフローするが後段の `hout` が 0 で最終積は 0 になる
    // 境界値でも、`checked_conv_out_buffer_len` が途中でオーバーフローを検出し
    // `OpError::Shape(ElementCountOverflow)` を返すことを確認する。
    #[test]
    fn conv_out_buffer_len_overflow_detected_even_when_trailing_dim_is_zero() {
        let n = usize::MAX;
        let cout = 2usize;
        // n * cout はオーバーフローするが、hout=0（最終積は 0 になりうる形）。
        let err = checked_conv_out_buffer_len(n, cout, 0, 5).unwrap_err();
        assert!(matches!(
            err,
            OpError::Shape(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn conv_out_buffer_len_normal_shape_ok() {
        assert_eq!(checked_conv_out_buffer_len(1, 3, 4, 4).unwrap(), 48);
    }
}
