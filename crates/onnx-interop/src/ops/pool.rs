//! ONNX `MaxPool`／`AveragePool`（opset-13 系）オペ。`conv.rs` の 1D 対応と対になり、
//! Conv→Pool 型の CNN（Model Zoo の mnist／squeezenet／resnet 等）の import を可能にする。
//!
//! `X: [N, C, L]`（1D）または `[N, C, H, W]`（2D）を受け取り、同じ rank の出力を返す。
//! `MaxPool` の任意 2 番目の出力 `Indices` は非対応（[`crate::onnx::interp`] の
//! `require_single_output` が複数出力ノードを fail-closed に拒否する）。`storage_order` は
//! 検証のみで走査順へは影響しない。
//!
//! `fandhe_ai_tensor_core::Pool2dParams`（PyTorch 由来の `padding <= kernel/2` 上限・
//! `ceil_mode` 非対応）は ONNX の非対称 `pads`・`ceil_mode` を表現できないため使わず、
//! 検証・出力長計算・直接ループを独自に実装する。
//!
//! 数値契約: ceil_mode=0・対称 pads・avg の dilation=1 の範囲では [`fandhe_ai_backend_cpu`] の
//! `max_pool2d`／`avg_pool2d` と `fandhe_ai_autodiff::nn::{MaxPool1d,MaxPool2d,AvgPool1d,AvgPool2d}`
//! と bit 完全一致する走査順・タイ規則・NaN 規則・f64 縮約規約を踏襲する
//! （`.claude/rules/coding-rust.md`）。`AveragePool` の `count_include_pad=1` かつ
//! `ceil_mode=1` ではみ出す窓の divisor は、仕様が曖昧なため PyTorch／ONNX Runtime 準拠の
//! 「padded 座標でのクリップ」規則を採る。
//! 境界検査（REQ-8）: 入力 index は [`window_input_pos`]（`checked_*` の連鎖）経由でのみ
//! 参照し、`unsafe` な無検査アクセスは行わない。

use fandhe_ai_tensor_core::Tensor;

use super::auto_pad::{AutoPad, auto_pad_axis};
use super::error::OpError;
use super::{MAX_UNTRUSTED_OUTPUT_ELEMENTS, output_elements_within_bound};

/// `MaxPool`／`AveragePool` の属性。ONNX Pool-13 系仕様の
/// `auto_pad`／`ceil_mode`／`dilations`／`kernel_shape`／`pads`／
/// `strides`（`MaxPool`）・`count_include_pad`（`AveragePool`）・
/// `storage_order`（`MaxPool`。検証のみ）を、`conv.rs::ConvAttrs` と
/// 同じ「decode 層に依存しないプレーンな構造体」設計で受け取る。
#[derive(Debug, Clone, Default)]
pub struct PoolAttrs {
    /// `kernel_shape`。ONNX 仕様上必須（`conv.rs::ConvAttrs::kernel_shape`
    /// と異なり省略時の重み shape 由来の推論元が無いため）。
    pub kernel_shape: Vec<i64>,
    /// `strides`。空なら全軸 1。
    pub strides: Vec<i64>,
    /// `pads`（ONNX 軸順 `[x1_begin, ..., xN_begin, x1_end, ..., xN_end]`）。
    /// 空なら全軸 0。`conv.rs::ConvAttrs::pads` と異なり非対称パディング
    /// （`xi_begin != xi_end`）も受理する（ONNX 仕様上合法）。
    pub pads: Vec<i64>,
    /// `dilations`。空なら全軸 1。`AveragePool` は全要素 1 のみ受理する
    /// （PyTorch に dilated average pooling が無く、divisor の意味論を
    /// 曖昧にしないため。`MaxPool` は任意の dilation を受理する）。
    pub dilations: Vec<i64>,
    /// `ceil_mode`。`{0, 1}` のみ受理する。
    pub ceil_mode: i64,
    /// `count_include_pad`（`AveragePool` のみ）。`{0, 1}` のみ受理する。
    /// ONNX 仕様の既定は `0`（PyTorch の既定 `true` とは異なる。
    /// `interp::compute_average_pool` が呼び出し時に既定値を適用する）。
    pub count_include_pad: i64,
    /// `storage_order`（`MaxPool` のみ）。`{0, 1}` のみ受理する。本クレートは
    /// 単一出力（`values`）のみを返すため計算結果には影響しないが、値の
    /// 妥当性は検証する（未知の列挙値を無言で無視しない。OWASP A03）。
    pub storage_order: i64,
    /// `auto_pad`。[`super::conv::ConvAttrs::auto_pad`] と同じ受理条件・規則
    /// （`NOTSET`・空文字列・`VALID`・`SAME_UPPER`・`SAME_LOWER`。`NOTSET` 以外では `pads` 併用不可）。
    pub auto_pad: String,
}

/// 窓添字 `k` から入力座標を符号安全に逆算する（`out_idx*stride +
/// k*dilation - pad_begin`。`fandhe_ai_backend_cpu::pooling::
/// window_input_pos`・`conv.rs` の座標計算と同型。`pad_begin` を超える
/// 減算はアンダーフローとして `None`（パディング領域）を返す。`strides`／
/// `dilations`／`pads` は非信頼な ONNX 属性から `usize::MAX` 近傍まで
/// 受理されうるため、`checked_mul`／`checked_add`／`checked_sub` の連鎖
/// のみを用い `as` キャストは一切行わない。OWASP A03。
/// `.claude/rules/security.md`）。
fn window_input_pos(
    out_idx: usize,
    stride: usize,
    k: usize,
    dilation: usize,
    pad_begin: usize,
) -> Option<usize> {
    let base = out_idx.checked_mul(stride)?;
    let offset = k.checked_mul(dilation)?;
    let unpadded = base.checked_add(offset)?;
    unpadded.checked_sub(pad_begin)
}

/// [`pool_out_axis_len`] の軸ごとのパラメータ（`kernel`／`stride`／
/// `dilation`／`pad_begin`／`pad_end`）をまとめた小構造体。
/// clippy::too_many_arguments 回避のための引数集約であり、呼び出し元
/// （[`max_pool`]／[`average_pool`]）の H／W 軸それぞれで組み立てる。
struct PoolAxisParams {
    k: usize,
    s: usize,
    d: usize,
    pb: usize,
    pe: usize,
}

/// 1 軸分の出力長を ONNX Pool 系仕様の式で計算する。
///
/// `eff = dilation·(kernel-1)+1`（実効カーネル幅）・`padded = in_len + pb + pe`。
/// `padded >= eff` なら `floor` 時は `(padded-eff)/stride + 1`、`ceil` 時は
/// `ceil((padded-eff)/stride) + 1` を求め、`(out-1)·stride >= in_len + pb` なら `out -= 1`
/// （最後の窓が入力内または左パディング内で始まらない場合は除外する。PyTorch・新しい
/// ONNX 仕様の規則）。
/// `padded < eff`（完全な窓が 1 個も収まらない）場合は `deficit = eff - padded > 0` とする。
/// `floor` モードは常に無効だが、**`ceil` モードは `deficit < stride` なら出力長 1 の部分窓を
/// 許容する**（`ceil(-deficit/stride) + 1 = 1 - floor(deficit/stride)`。`deficit >= stride`
/// なら出力長 0 以下で無効）。PyTorch `pooling_output_shape_pad_lr` と同値の式変形で、
/// 例: `in_len=2・kernel=3・stride=2・pads=0・ceil_mode=1` は `deficit=1<stride=2` のため
/// 出力長 1。この経路は `usize` の `checked_sub` のみを使い、符号付き型・`as` キャストは
/// 使わない（`.claude/rules/security.md` A03）。
///
/// いずれの経路でも `in_len == 0`・オーバーフロー・（調整後の）出力長 0 は
/// [`OpError::InvalidPoolAttribute`] で拒否する。
///
/// 引数は軸ごとに [`PoolAxisParams`] で受け取る（`kernel`／`stride`／`dilation`／
/// `pad_begin`／`pad_end` をまとめた小構造体。clippy::too_many_arguments
/// 回避）。
fn pool_out_axis_len(
    op: &'static str,
    in_len: usize,
    axis: PoolAxisParams,
    ceil_mode: bool,
) -> Result<usize, OpError> {
    let PoolAxisParams { k, s, d, pb, pe } = axis;
    let overflow = |what: &str| OpError::InvalidPoolAttribute {
        reason: format!("{op}: 出力長計算が {what} でオーバーフローした"),
    };
    if in_len == 0 {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!("{op}: 入力の空間長は 1 以上でなければならない（実際 0）"),
        });
    }
    let eff = k
        .checked_sub(1)
        .and_then(|km1| km1.checked_mul(d))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| overflow("実効カーネル幅"))?;
    let padded = in_len
        .checked_add(pb)
        .and_then(|v| v.checked_add(pe))
        .ok_or_else(|| overflow("padded 入力長"))?;
    let mut out = if padded >= eff {
        let numerator = padded - eff;
        if ceil_mode {
            let q = numerator / s;
            let r = numerator % s;
            let ceil_q = if r == 0 {
                q
            } else {
                q.checked_add(1).ok_or_else(|| overflow("ceil 商"))?
            };
            ceil_q.checked_add(1).ok_or_else(|| overflow("出力長"))?
        } else {
            (numerator / s)
                .checked_add(1)
                .ok_or_else(|| overflow("出力長"))?
        }
    } else if ceil_mode {
        // `padded < eff`: floor モードは常に無効（下の `!ceil_mode` 分岐で
        // 拒否）だが、ceil モードは `deficit = eff - padded` が `stride`
        // 未満なら出力長 1 の部分窓を許容する（関数 doc の符号付き公式の
        // 導出を参照）。`deficit >= stride` の場合は 0 を返し、後続の
        // `out == 0` 検査に委ねる（`checked_sub` は `padded < eff` により
        // 必ず成功する）。
        let deficit = eff.checked_sub(padded).ok_or_else(|| overflow("deficit"))?;
        if deficit < s { 1 } else { 0 }
    } else {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!(
                "{op}: 実効カーネル幅 {eff} が padded 入力長 {padded} を超える \
                 （floor モードでは完全な窓が 1 個も収まらないため無効）"
            ),
        });
    };
    if ceil_mode {
        let bound = in_len.checked_add(pb).ok_or_else(|| overflow("境界"))?;
        if let Some(lhs) = out.checked_sub(1).and_then(|v| v.checked_mul(s))
            && lhs >= bound
        {
            out -= 1;
        }
    }
    if out == 0 {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!("{op}: 属性の組み合わせにより出力長が 0 になる"),
        });
    }
    Ok(out)
}

/// 1 出力位置 `out_idx` について、有効タップ（パディング領域外の入力位置）を持つ窓添字 `ki` の
/// 連続範囲 `(ki_min, ki_max)`（両端含む）を算術的に求める。有効タップが無ければ `None`。
///
/// `window_input_pos` は `ih = out_idx*s + ki*d - pb` を計算し、`0 <= ih < in_len` を満たす
/// `ki` は `d > 0` である限り常に連続範囲になる。これを使い、**`kernel_shape` に依存しない
/// `O(1)` の範囲計算**へ数式変形する（`checked_*` 演算の連鎖のみで `as` キャストは行わない。
/// REQ-8・OWASP A03。`window_input_pos` と同型の安全側フォールバック）。
///
/// 外部属性由来の巨大な `kernel_shape`・`pads` を与えても、[`axis_windows_nonempty`] や
/// 直接ループ（[`max_pool`]／[`average_pool`]）の反復は `kernel_shape` に比例しない
/// （DoS 対策）。返す範囲を `ki_min..=ki_max` として昇順走査すれば、`0..k` 走査と同じ
/// row-major 順序・タイ規則・NaN 規則を保つ（モジュール doc の bit 完全一致契約は不変）。
fn valid_tap_range(
    out_idx: usize,
    stride: usize,
    kernel: usize,
    dilation: usize,
    pad_begin: usize,
    in_len: usize,
) -> Option<(usize, usize)> {
    let base = out_idx.checked_mul(stride)?;
    // 上限: base + ki*dilation - pad_begin < in_len
    //   ⇔ ki*dilation < pad_begin + in_len - base
    // base が `pad_begin + in_len` を超える場合は全タップが入力より
    // 右側に外れるため有効タップなし（`checked_sub` の `None` で表現）。
    let hi_exclusive = pad_begin.checked_add(in_len)?.checked_sub(base)?;
    if hi_exclusive == 0 {
        return None;
    }
    let ki_max_by_hi = (hi_exclusive - 1) / dilation;
    // 下限: base + ki*dilation >= pad_begin ⇔ ki*dilation >= pad_begin - base
    // base >= pad_begin なら ki=0 から既に条件を満たす。
    let ki_min = match pad_begin.checked_sub(base) {
        None | Some(0) => 0,
        Some(lo) => lo.div_ceil(dilation),
    };
    if ki_min > ki_max_by_hi || ki_min >= kernel {
        return None;
    }
    let ki_max = ki_max_by_hi.min(kernel - 1);
    Some((ki_min, ki_max))
}

/// 軸 `out_len` の全出力位置が少なくとも 1 つの有効タップ（パディング領域外の入力位置）を
/// 持つことを検証する（空窓の `max` を未定義にせず、`count_include_pad=0` の
/// `AveragePool` の 0 除算を未然に防ぐ）。`count_include_pad=1` の `AveragePool` は対象外
/// （[`average_pool`] 参照。空窓でも divisor は padded 座標基準で 0 除算にならず、全タップが
/// padding の窓は ONNX 上正当な `0` 平均）。
///
/// [`valid_tap_range`] の `O(1)` 判定のため、反復回数は `kernel_shape` ではなく `out_len`
/// のみに依存する。`out_len` は `pads`／`kernel_shape` 属性から導出され、`MaxPool`／
/// `AveragePool` には実データサイズによる上限が無く任意の大きさを指定できる。そのため
/// 呼び出し元（[`max_pool`]／[`average_pool`]）は本関数の前に [`ensure_pool_out_bound`] で
/// 総出力要素数を上限検査する。
fn axis_windows_nonempty(
    out_len: usize,
    k: usize,
    s: usize,
    d: usize,
    pb: usize,
    in_len: usize,
) -> bool {
    (0..out_len).all(|out_idx| valid_tap_range(out_idx, s, k, d, pb, in_len).is_some())
}

/// `MaxPool`／`AveragePool` が確保する出力バッファの総要素数（`n * c * h_out * w_out`）を
/// [`super::MAX_UNTRUSTED_OUTPUT_ELEMENTS`] で上限検査し、超える属性の組み合わせを
/// [`OpError::InvalidPoolAttribute`] で拒否する（DoS 対策の安全弁）。
///
/// `kernel_shape`／`pads` は重みテンソルを伴わない整数属性のため任意の大きさを与えられる
/// （例: `kernel_shape=[1_000_000_000]`・`pads=[999_999_999; 2]`・`strides=[1]`・`in_len=1`
/// → `out_len` ≈ 10 億）。[`axis_windows_nonempty`] の `O(out_len)` 走査、直接計算ループ、
/// 出力バッファ確保が同じ `out_len` に比例するため、出力規模そのものを計算の入口で制限する。
///
/// - 全軸の積: `h_out * w_out` だけでは `[1, 64, 1, 1]` のような小さい入力でも `n * c` 倍
///   （例: 約 16 GiB）の確保を見逃すため、`n * c * h_out * w_out` を検査する。
/// - 軸長単体: 積のみだと `n == 0` または `c == 0` で 0 になり、`h_out`／`w_out` が巨大でも
///   通過する。`X=[0, 1, 1]`・`kernel_shape=[1_000_000_001]` では確保は不要でも、直後の
///   [`axis_windows_nonempty`]（`n`／`c` に関わらず呼ばれる。[`max_pool`]／[`average_pool`]
///   参照）が `out_len` に比例して長時間停止する。そのため `h_out`／`w_out` も個別に同じ
///   上限で検査し、ゼロ次元バイパスを閉じる（閾値は [`MAX_UNTRUSTED_OUTPUT_ELEMENTS`] を流用）。
fn ensure_pool_out_bound(
    op: &'static str,
    n: usize,
    c: usize,
    h_out: usize,
    w_out: usize,
) -> Result<(), OpError> {
    let within_bound = output_elements_within_bound(&[n, c, h_out, w_out])
        && output_elements_within_bound(&[h_out])
        && output_elements_within_bound(&[w_out]);
    if within_bound {
        Ok(())
    } else {
        Err(OpError::InvalidPoolAttribute {
            reason: format!(
                "{op}: 出力バッファの総要素数（n={n} * c={c} * h_out={h_out} * \
                 w_out={w_out}）または軸ごとの出力長（h_out={h_out}／\
                 w_out={w_out}）が上限 {MAX_UNTRUSTED_OUTPUT_ELEMENTS} を超える \
                 （`kernel_shape`／`pads` に起因する巨大な出力サイズは DoS \
                 対策として拒否する。`n`／`c` が 0 の場合でも軸ごとの上限は \
                 独立に適用する）"
            ),
        })
    }
}

/// `[usize; 2]` 属性（`kernel_shape`／`strides`／`dilations`）を軸数
/// `spatial_rank` 分読む。空なら `default` を全軸に適用し、長さ不一致・
/// 非負性違反・0 要素（`kernel_shape` は 0 を許さない。`strides`／
/// `dilations` も ONNX 仕様上 1 以上）は
/// [`OpError::InvalidPoolAttribute`] で拒否する。
fn parse_axis_list(
    op: &'static str,
    name: &str,
    values: &[i64],
    spatial_rank: usize,
    default: usize,
) -> Result<Vec<usize>, OpError> {
    if values.is_empty() {
        return Ok(vec![default; spatial_rank]);
    }
    if values.len() != spatial_rank {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!(
                "{op}: `{name}` の長さは {spatial_rank} でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    values
        .iter()
        .map(|&v| {
            let u = usize::try_from(v).map_err(|_| OpError::InvalidPoolAttribute {
                reason: format!("{op}: `{name}` の要素は非負でなければならない（実際 {v}）"),
            })?;
            if u == 0 {
                return Err(OpError::InvalidPoolAttribute {
                    reason: format!("{op}: `{name}` の要素は 1 以上でなければならない（実際 0）"),
                });
            }
            Ok(u)
        })
        .collect()
}

/// `pads` 属性（ONNX 軸順 `[x1_begin, ..., xN_begin, x1_end, ..., xN_end]`）を軸数
/// `spatial_rank` 分読む。空なら全軸 0。長さは `2 * spatial_rank` でなければならない。
/// `conv.rs::parse_pads` と異なり非対称（`begin != end`）を許容する。`(begins, ends)` を返す。
fn parse_pool_pads(
    op: &'static str,
    values: &[i64],
    spatial_rank: usize,
) -> Result<(Vec<usize>, Vec<usize>), OpError> {
    if values.is_empty() {
        return Ok((vec![0; spatial_rank], vec![0; spatial_rank]));
    }
    let expected_len = spatial_rank * 2;
    if values.len() != expected_len {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!(
                "{op}: `pads` の長さは {expected_len} でなければならない（実際 {}）",
                values.len()
            ),
        });
    }
    let mut parsed = Vec::with_capacity(expected_len);
    for &v in values {
        let u = usize::try_from(v).map_err(|_| OpError::InvalidPoolAttribute {
            reason: format!("{op}: `pads` の要素は非負でなければならない（実際 {v}）"),
        })?;
        parsed.push(u);
    }
    let begins = parsed[..spatial_rank].to_vec();
    let ends = parsed[spatial_rank..].to_vec();
    Ok((begins, ends))
}

/// `{0, 1}` のみを許す整数フラグ（`ceil_mode`／`count_include_pad`／
/// `storage_order`）を検証する。
fn parse_bool_flag(op: &'static str, name: &str, value: i64) -> Result<bool, OpError> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(OpError::InvalidPoolAttribute {
            reason: format!("{op}: `{name}` は 0 または 1 でなければならない（実際 {other}）"),
        }),
    }
}

/// 1D（`[N,C,L]`）または 2D（`[N,C,H,W]`）の入力を受け取り、常に 2D
/// 相当の `(h, w)` 軸パラメータへ正規化する。1D の場合は `H` 軸を
/// `k=1・s=1・pb=0・pe=0・d=1`（恒等写像）に固定する
/// （`conv.rs` モジュール doc の 1D 持ち上げ方針・`nn::MaxPool1d::
/// forward_host` の `[N,C,1,L]` reshape 併合と同型）。
///
/// 戻り値: `(x4, kh, kw, sh, sw, dh, dw, ph_b, ph_e, pw_b, pw_e,
/// is_1d)`。`x4` は rank 4 へ持ち上げた（2D の場合はそのまま）
/// contiguous テンソル。
#[allow(clippy::type_complexity)]
fn validate_and_lift(
    op: &'static str,
    x: &Tensor<f32>,
    attrs: &PoolAttrs,
    require_unit_dilation: bool,
) -> Result<
    (
        Tensor<f32>,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
    ),
    OpError,
> {
    let auto_pad = AutoPad::parse(&attrs.auto_pad).map_err(|m| OpError::InvalidPoolAttribute {
        reason: format!("{op}: {m}"),
    })?;
    let rank = x.rank();
    let is_1d = match rank {
        4 => false,
        3 => true,
        actual => {
            return Err(OpError::RankMismatch {
                op,
                expected: 4,
                actual,
            });
        }
    };
    let spatial_rank = if is_1d { 1 } else { 2 };

    if attrs.kernel_shape.is_empty() {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!("{op}: `kernel_shape` は必須である"),
        });
    }
    let kernel = parse_axis_list(op, "kernel_shape", &attrs.kernel_shape, spatial_rank, 1)?;
    let strides = parse_axis_list(op, "strides", &attrs.strides, spatial_rank, 1)?;
    let dilations = parse_axis_list(op, "dilations", &attrs.dilations, spatial_rank, 1)?;
    if require_unit_dilation && dilations.iter().any(|&d| d != 1) {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!(
                "{op}: `dilations` はすべて 1 でなければならない（dilated average pooling 非対応）"
            ),
        });
    }
    let (pad_begins, pad_ends) = if auto_pad.is_auto() {
        if !attrs.pads.is_empty() {
            return Err(OpError::InvalidPoolAttribute {
                reason: format!(
                    "{op}: `auto_pad` が \"NOTSET\" 以外のとき `pads` は併用できない（`pads` の長さ {}）",
                    attrs.pads.len()
                ),
            });
        }
        let mut begins = Vec::with_capacity(spatial_rank);
        let mut ends = Vec::with_capacity(spatial_rank);
        for axis in 0..spatial_rank {
            let in_len = x.shape()[2 + axis];
            let (kernel_len, stride, dilation) = (kernel[axis], strides[axis], dilations[axis]);
            let (b, e) =
                auto_pad_axis(auto_pad, in_len, kernel_len, stride, dilation).ok_or_else(|| {
                    OpError::InvalidPoolAttribute {
                        reason: format!(
                            "{op}: `auto_pad` の補完パディングを計算できない（入力長 {in_len}・\
                         kernel {kernel_len}・stride {stride}・dilation {dilation}。\
                         入力長 0・stride 0・オーバーフローのいずれか）"
                        ),
                    }
                })?;
            begins.push(b);
            ends.push(e);
        }
        (begins, ends)
    } else {
        parse_pool_pads(op, &attrs.pads, spatial_rank)?
    };
    let _ceil_mode = parse_bool_flag(op, "ceil_mode", attrs.ceil_mode)?;
    let _storage_order = parse_bool_flag(op, "storage_order", attrs.storage_order)?;

    let (kh, kw) = if is_1d {
        (1, kernel[0])
    } else {
        (kernel[0], kernel[1])
    };
    let (sh, sw) = if is_1d {
        (1, strides[0])
    } else {
        (strides[0], strides[1])
    };
    let (dh, dw) = if is_1d {
        (1, dilations[0])
    } else {
        (dilations[0], dilations[1])
    };
    let (ph_b, pw_b) = if is_1d {
        (0, pad_begins[0])
    } else {
        (pad_begins[0], pad_begins[1])
    };
    let (ph_e, pw_e) = if is_1d {
        (0, pad_ends[0])
    } else {
        (pad_ends[0], pad_ends[1])
    };

    let x4 = if is_1d {
        let s = x.shape();
        let (n, c, l) = (s[0], s[1], s[2]);
        x.contiguous()
            .reshape(&[n, c, 1, l])
            .map_err(OpError::from)?
    } else {
        x.contiguous()
    };

    Ok((x4, kh, kw, sh, sw, dh, dw, ph_b, ph_e, pw_b, pw_e, is_1d))
}

/// `MaxPool(X)` を計算する。検証順序: `auto_pad`（値の解釈）→ `X` の rank（3 または 4）→
/// `kernel_shape`（必須）／`strides`／`dilations`／`pads`（`auto_pad` 補完を含む）の属性検査 →
/// `ceil_mode`／`storage_order` の `{0,1}` 検査 → 出力長計算（`pool_out_axis_len`）→
/// 空間出力規模の上限検査（`ensure_pool_out_bound`。DoS 対策）→ 空窓検査
/// （`axis_windows_nonempty`）→ 直接ループでの計算。1 つでも失敗すれば以降の計算を行わない
/// （`.claude/rules/security.md` A08）。
///
/// 数値契約: `kh` 外側・`kw` 内側の row-major で走査し、`v > best ||
/// (v.is_nan() && !best.is_nan())` の場合のみ更新する（先勝ち決定的・
/// NaN 伝播。`fandhe_ai_backend_cpu::pooling::max_pool2d` と同一規則）。
pub fn max_pool(x: &Tensor<f32>, attrs: &PoolAttrs) -> Result<Tensor<f32>, OpError> {
    const OP: &str = "MaxPool";
    let (x4, kh, kw, sh, sw, dh, dw, ph_b, ph_e, pw_b, pw_e, is_1d) =
        validate_and_lift(OP, x, attrs, false)?;
    let ceil_mode = parse_bool_flag(OP, "ceil_mode", attrs.ceil_mode)?;

    let s4 = x4.shape().to_vec();
    let (n, c, h_in, w_in) = (s4[0], s4[1], s4[2], s4[3]);
    let h_out = pool_out_axis_len(
        OP,
        h_in,
        PoolAxisParams {
            k: kh,
            s: sh,
            d: dh,
            pb: ph_b,
            pe: ph_e,
        },
        ceil_mode,
    )?;
    let w_out = pool_out_axis_len(
        OP,
        w_in,
        PoolAxisParams {
            k: kw,
            s: sw,
            d: dw,
            pb: pw_b,
            pe: pw_e,
        },
        ceil_mode,
    )?;
    // `axis_windows_nonempty`／直接計算ループ・出力バッファ確保のいずれも
    // `n * c * h_out * w_out` に比例するため、それらへ進む前に総出力
    // 要素数を上限検査する（DoS 対策。関数群 doc の「検証順序」・
    // `ensure_pool_out_bound` doc 参照）。
    ensure_pool_out_bound(OP, n, c, h_out, w_out)?;
    if !axis_windows_nonempty(h_out, kh, sh, dh, ph_b, h_in) {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!("{OP}: H 軸に有効タップを持たない出力窓が存在する"),
        });
    }
    if !axis_windows_nonempty(w_out, kw, sw, dw, pw_b, w_in) {
        return Err(OpError::InvalidPoolAttribute {
            reason: format!("{OP}: W 軸に有効タップを持たない出力窓が存在する"),
        });
    }

    let x_slice = x4
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("MaxPool(X)"))?;

    let out_len = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(h_out))
        .and_then(|v| v.checked_mul(w_out))
        .ok_or(OpError::Shape(
            fandhe_ai_tensor_core::ShapeError::ElementCountOverflow,
        ))?;
    let mut out = vec![0f32; out_len];
    for ni in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                // H 軸の有効タップ範囲は `ow` に依存しないため `oh` ループの
                // 外で 1 度だけ求める（[`valid_tap_range`] は `O(1)`）。
                let h_range = valid_tap_range(oh, sh, kh, dh, ph_b, h_in);
                for ow in 0..w_out {
                    let mut best: Option<f32> = None;
                    if let Some((h_lo, h_hi)) = h_range
                        && let Some((w_lo, w_hi)) = valid_tap_range(ow, sw, kw, dw, pw_b, w_in)
                    {
                        // 反復回数は `h_hi-h_lo+1`／`w_hi-w_lo+1`（高々 `in_len/dilation + 1`）で
                        // 決まり、外部 ONNX 属性の `kernel_shape` には依存しない（DoS 対策）。
                        for khi in h_lo..=h_hi {
                            let Some(ih) =
                                window_input_pos(oh, sh, khi, dh, ph_b).filter(|&v| v < h_in)
                            else {
                                continue;
                            };
                            for kwi in w_lo..=w_hi {
                                let Some(iw) =
                                    window_input_pos(ow, sw, kwi, dw, pw_b).filter(|&v| v < w_in)
                                else {
                                    continue;
                                };
                                let x_idx = ((ni * c + ci) * h_in + ih) * w_in + iw;
                                let v = *x_slice
                                    .get(x_idx)
                                    .ok_or(OpError::NonContiguousInternal("MaxPool(X read)"))?;
                                best = Some(match best {
                                    None => v,
                                    Some(b) => {
                                        if v > b || (v.is_nan() && !b.is_nan()) {
                                            v
                                        } else {
                                            b
                                        }
                                    }
                                });
                            }
                        }
                    }
                    // `axis_windows_nonempty` の事前検査により到達しないはず
                    // だが、契約違反時に panic せず型付きエラーで拒否する
                    // （REQ-8・A08。`fandhe_ai_backend_cpu::pooling::max_pool2d`
                    // と同じ安全側フォールバック）。
                    let v = best.ok_or(OpError::Shape(
                        fandhe_ai_tensor_core::ShapeError::ElementCountOverflow,
                    ))?;
                    let out_idx = ((ni * c + ci) * h_out + oh) * w_out + ow;
                    if let Some(slot) = out.get_mut(out_idx) {
                        *slot = v;
                    } else {
                        return Err(OpError::NonContiguousInternal("MaxPool(out write)"));
                    }
                }
            }
        }
    }

    let out_shape: Vec<usize> = if is_1d {
        vec![n, c, w_out]
    } else {
        vec![n, c, h_out, w_out]
    };
    Tensor::new(out, &out_shape).map_err(OpError::from)
}

/// `AveragePool(X)` を計算する。検証は [`max_pool`] とほぼ同順序だが、`dilations` は
/// すべて 1 のみ受理し、空窓検査（`axis_windows_nonempty`）は `count_include_pad=0` の
/// 場合のみ行う。`count_include_pad=1` では全タップが padding の窓も ONNX 上正当
/// （divisor は padded 座標基準で `0` 除算にならず、`acc=0` のまま `0` を返す）なため、
/// 一律拒否すると import 全体を誤って拒否する。
///
/// 数値契約: 有効タップを `kh` 外側・`kw` 内側の row-major で `f64` へ逐次加算し
/// `(acc / divisor as f64) as f32` で 1 回だけ downcast する
/// （`fandhe_ai_backend_cpu::pooling::avg_pool2d`・`.claude/rules/coding-rust.md` の
/// f64 縮約規約と同型）。divisor は `count_include_pad=0` なら有効タップ数、`=1` なら
/// 軸ごとの `min(out_idx*stride + kernel, in_len+pad_begin+pad_end) - out_idx*stride` の積
/// （ceil モードのはみ出し分を含めない）。走査は `valid_tap_range` の `O(1)` 範囲に限り
/// `kernel_shape` の値に依存しない。`h_out * w_out` も `ensure_pool_out_bound` で
/// 上限検査する（`max_pool` と同型の DoS 対策）。
pub fn average_pool(x: &Tensor<f32>, attrs: &PoolAttrs) -> Result<Tensor<f32>, OpError> {
    const OP: &str = "AveragePool";
    let (x4, kh, kw, sh, sw, dh, dw, ph_b, ph_e, pw_b, pw_e, is_1d) =
        validate_and_lift(OP, x, attrs, true)?;
    let ceil_mode = parse_bool_flag(OP, "ceil_mode", attrs.ceil_mode)?;
    let count_include_pad = parse_bool_flag(OP, "count_include_pad", attrs.count_include_pad)?;

    let s4 = x4.shape().to_vec();
    let (n, c, h_in, w_in) = (s4[0], s4[1], s4[2], s4[3]);
    let h_out = pool_out_axis_len(
        OP,
        h_in,
        PoolAxisParams {
            k: kh,
            s: sh,
            d: dh,
            pb: ph_b,
            pe: ph_e,
        },
        ceil_mode,
    )?;
    let w_out = pool_out_axis_len(
        OP,
        w_in,
        PoolAxisParams {
            k: kw,
            s: sw,
            d: dw,
            pb: pw_b,
            pe: pw_e,
        },
        ceil_mode,
    )?;
    // `count_include_pad` の値に関わらず、後続の直接計算ループ・出力
    // バッファ確保は `n * c * h_out * w_out` に比例するため、空窓検査の
    // 分岐より前に総出力要素数を上限検査する（DoS 対策。
    // `ensure_pool_out_bound` doc 参照）。
    ensure_pool_out_bound(OP, n, c, h_out, w_out)?;
    // `count_include_pad=1` では divisor が padded 座標基準で空窓でも 0 除算にならないため、
    // 空窓検査は `count_include_pad=0`（divisor=valid_count のため空窓が 0 除算に直結する）
    // の場合のみ行う（関数 doc 参照）。
    if !count_include_pad {
        if !axis_windows_nonempty(h_out, kh, sh, dh, ph_b, h_in) {
            return Err(OpError::InvalidPoolAttribute {
                reason: format!("{OP}: H 軸に有効タップを持たない出力窓が存在する"),
            });
        }
        if !axis_windows_nonempty(w_out, kw, sw, dw, pw_b, w_in) {
            return Err(OpError::InvalidPoolAttribute {
                reason: format!("{OP}: W 軸に有効タップを持たない出力窓が存在する"),
            });
        }
    }

    let x_slice = x4
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("AveragePool(X)"))?;

    let padded_h = h_in
        .checked_add(ph_b)
        .and_then(|v| v.checked_add(ph_e))
        .ok_or(OpError::InvalidPoolAttribute {
            reason: format!("{OP}: H 軸の padded 長がオーバーフローした"),
        })?;
    let padded_w = w_in
        .checked_add(pw_b)
        .and_then(|v| v.checked_add(pw_e))
        .ok_or(OpError::InvalidPoolAttribute {
            reason: format!("{OP}: W 軸の padded 長がオーバーフローした"),
        })?;

    let out_len = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(h_out))
        .and_then(|v| v.checked_mul(w_out))
        .ok_or(OpError::Shape(
            fandhe_ai_tensor_core::ShapeError::ElementCountOverflow,
        ))?;
    let mut out = vec![0f32; out_len];
    for ni in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                // `count_include_pad=1` の H 軸 divisor 寄与
                // （padded 座標でのクリップ。ceil モードのはみ出しのみ除外する）。
                let h_start = oh.checked_mul(sh).ok_or(OpError::InvalidPoolAttribute {
                    reason: format!("{OP}: H 軸の窓開始位置計算がオーバーフローした"),
                })?;
                let h_divisor_incl = h_start
                    .checked_add(kh)
                    .map(|end| end.min(padded_h))
                    .and_then(|end| end.checked_sub(h_start))
                    .ok_or(OpError::InvalidPoolAttribute {
                        reason: format!("{OP}: H 軸の divisor 計算がオーバーフローした"),
                    })?;
                // H 軸の有効タップ範囲（`ow` に依存しないため `oh` ループの
                // 外で 1 度だけ求める。`count_include_pad=1` では空窓
                // （`None`）もありうる。[`valid_tap_range`] doc 参照）。
                let h_range = valid_tap_range(oh, sh, kh, dh, ph_b, h_in);
                for ow in 0..w_out {
                    let w_start = ow.checked_mul(sw).ok_or(OpError::InvalidPoolAttribute {
                        reason: format!("{OP}: W 軸の窓開始位置計算がオーバーフローした"),
                    })?;
                    let w_divisor_incl = w_start
                        .checked_add(kw)
                        .map(|end| end.min(padded_w))
                        .and_then(|end| end.checked_sub(w_start))
                        .ok_or(OpError::InvalidPoolAttribute {
                            reason: format!("{OP}: W 軸の divisor 計算がオーバーフローした"),
                        })?;

                    let mut acc: f64 = 0.0;
                    let mut valid_count: usize = 0;
                    // 反復回数は `kernel_shape` の値ではなく `h_range`／`w_range` の幅
                    // （高々 `in_len/dilation+1`）で決まる（DoS 対策）。
                    if let Some((h_lo, h_hi)) = h_range
                        && let Some((w_lo, w_hi)) = valid_tap_range(ow, sw, kw, dw, pw_b, w_in)
                    {
                        for khi in h_lo..=h_hi {
                            let Some(ih) =
                                window_input_pos(oh, sh, khi, dh, ph_b).filter(|&v| v < h_in)
                            else {
                                continue;
                            };
                            for kwi in w_lo..=w_hi {
                                let Some(iw) =
                                    window_input_pos(ow, sw, kwi, dw, pw_b).filter(|&v| v < w_in)
                                else {
                                    continue;
                                };
                                let x_idx = ((ni * c + ci) * h_in + ih) * w_in + iw;
                                let v = *x_slice
                                    .get(x_idx)
                                    .ok_or(OpError::NonContiguousInternal("AveragePool(X read)"))?;
                                acc += f64::from(v);
                                valid_count += 1;
                            }
                        }
                    }
                    let divisor = if count_include_pad {
                        h_divisor_incl.checked_mul(w_divisor_incl).ok_or(
                            OpError::InvalidPoolAttribute {
                                reason: format!("{OP}: divisor 計算がオーバーフローした"),
                            },
                        )?
                    } else {
                        valid_count
                    };
                    // `count_include_pad=0` では `axis_windows_nonempty` の
                    // 事前検査により到達しないはずだが、契約違反時に panic
                    // せず型付きエラーで拒否する（REQ-8・A08）。
                    // `count_include_pad=1` では空窓自体は正当（`acc=0`）
                    // だが、`divisor` が 0 になるのは [`pool_out_axis_len`]
                    // の出力長調整規則違反時のみで理論上到達しない
                    // フォールバックである。
                    if divisor == 0 {
                        return Err(OpError::InvalidPoolAttribute {
                            reason: format!("{OP}: divisor が 0 になった（空窓）"),
                        });
                    }
                    let v = (acc / divisor as f64) as f32;
                    let out_idx = ((ni * c + ci) * h_out + oh) * w_out + ow;
                    if let Some(slot) = out.get_mut(out_idx) {
                        *slot = v;
                    } else {
                        return Err(OpError::NonContiguousInternal("AveragePool(out write)"));
                    }
                }
            }
        }
    }

    let out_shape: Vec<usize> = if is_1d {
        vec![n, c, w_out]
    } else {
        vec![n, c, h_out, w_out]
    };
    Tensor::new(out, &out_shape).map_err(OpError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs(kernel: Vec<i64>) -> PoolAttrs {
        PoolAttrs {
            kernel_shape: kernel,
            ..PoolAttrs::default()
        }
    }

    #[test]
    fn max_pool_2x2_stride2_no_padding() {
        // X: [1,1,2,2] = [[1,2],[3,4]] -> single window -> max=4
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let y = max_pool(&x, &attrs(vec![2, 2])).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 4.0);
    }

    #[test]
    fn max_pool_overlapping_windows() {
        // X: [1,1,1,4] = [1,3,2,4], kernel=2, stride=1 -> windows: max(1,3)=3, max(3,2)=3, max(2,4)=4
        let x = Tensor::<f32>::new(vec![1.0, 3.0, 2.0, 4.0], &[1, 1, 1, 4]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 1],
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 3]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 3.0);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 3.0);
        assert_eq!(y.get(&[0, 0, 0, 2]).unwrap(), 4.0);
    }

    #[test]
    fn max_pool_tie_first_match_wins() {
        // 同値タイでは走査順で先に見つかった値が残る（NaN 以外は同値なので
        // 実質どちらでも同じだが、更新条件 `v > best` を明示的に固定する）。
        let x = Tensor::<f32>::new(vec![5.0, 5.0], &[1, 1, 1, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 5.0);
    }

    #[test]
    fn max_pool_nan_propagates() {
        let x = Tensor::<f32>::new(vec![1.0, f32::NAN, 2.0], &[1, 1, 1, 3]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 3],
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        assert!(y.get(&[0, 0, 0, 0]).unwrap().is_nan());
    }

    #[test]
    fn max_pool_1d_matches_2d_lift() {
        let x1d = Tensor::<f32>::new(vec![1.0, 3.0, 2.0, 4.0], &[1, 1, 4]).unwrap();
        let x2d = Tensor::<f32>::new(vec![1.0, 3.0, 2.0, 4.0], &[1, 1, 1, 4]).unwrap();
        let attrs1d = PoolAttrs {
            kernel_shape: vec![2],
            strides: vec![2],
            ..PoolAttrs::default()
        };
        let attrs2d = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 2],
            ..PoolAttrs::default()
        };
        let y1d = max_pool(&x1d, &attrs1d).unwrap();
        let y2d = max_pool(&x2d, &attrs2d).unwrap();
        assert_eq!(y1d.shape(), &[1, 1, 2]);
        assert_eq!(y2d.shape(), &[1, 1, 1, 2]);
        for i in 0..2 {
            assert_eq!(
                y1d.get(&[0, 0, i]).unwrap(),
                y2d.get(&[0, 0, 0, i]).unwrap()
            );
        }
    }

    #[test]
    fn max_pool_ceil_mode_adjusts_output_length() {
        // L=5, k=2, s=2, p=1: floor -> (5+2-2)/2+1 = 3。ceil (padded=7)
        // -> ceil(5/2)+1=4 だが調整規則で最後の窓が (4-1)*2=6 >= 5+1=6 の
        // ため 3 に戻る（調整規則が発火するケース。実装計画 §4 記載）。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 1, 5]).unwrap();
        let floor_attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 2],
            pads: vec![0, 1, 0, 1],
            ..PoolAttrs::default()
        };
        let ceil_attrs = PoolAttrs {
            ceil_mode: 1,
            ..floor_attrs.clone()
        };
        let y_floor = max_pool(&x, &floor_attrs).unwrap();
        let y_ceil = max_pool(&x, &ceil_attrs).unwrap();
        assert_eq!(y_floor.shape(), &[1, 1, 1, 3]);
        assert_eq!(y_ceil.shape(), &[1, 1, 1, 3]);
    }

    #[test]
    fn max_pool_ceil_mode_accepts_partial_window_when_kernel_exceeds_padded() {
        // 再現ケース: L=2, k=3, s=2, pad=0。
        // eff=(3-1)*1+1=3 > padded=2（`padded < eff`）だが、ceil モードでは
        // deficit=eff-padded=1 < stride=2 のため出力長 1 の部分窓を許容
        // する（`pool_out_axis_len` doc の符号付き公式導出を参照）。
        // 有効タップは ki=0,1（ih=0,1）のみで ki=2 は `ih=2 >= in_len=2`
        // のため窓外（`valid_tap_range` が `ki_max=1` に切り詰める）。
        // PyTorch 参照: `F.max_pool2d(torch.tensor([[[[1.,2.]]]]),
        // kernel_size=(1,3), stride=(1,2), ceil_mode=True)` は
        // `tensor([[[[2.]]]])`（出力 shape `[1,1,1,1]`）を返す。
        let x = Tensor::<f32>::new(vec![1.0, 2.0], &[1, 1, 1, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 3],
            strides: vec![1, 2],
            ceil_mode: 1,
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 2.0);
    }

    #[test]
    fn average_pool_ceil_mode_accepts_partial_window_when_kernel_exceeds_padded() {
        // `max_pool_ceil_mode_accepts_partial_window_when_kernel_exceeds_padded`
        // と同一形状。`count_include_pad=0`（既定）では divisor=有効タップ数
        // (2) のため (1+2)/2=1.5。PyTorch 参照:
        // `F.avg_pool2d(torch.tensor([[[[1.,2.]]]]), kernel_size=(1,3),
        // stride=(1,2), ceil_mode=True, count_include_pad=False)` は
        // `tensor([[[[1.5]]]])` を返す。
        let x = Tensor::<f32>::new(vec![1.0, 2.0], &[1, 1, 1, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 3],
            strides: vec![1, 2],
            ceil_mode: 1,
            count_include_pad: 0,
            ..PoolAttrs::default()
        };
        let y = average_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 1.5);
    }

    #[test]
    fn max_pool_floor_mode_rejects_kernel_exceeding_padded() {
        // 同じ属性（L=2, k=3, s=2, pad=0）でも `ceil_mode=0`（既定）では無効
        // （floor モードは完全な窓が 1 個も収まらない `padded < eff` を常に拒否する。
        // `pool_out_axis_len` doc 参照）。
        // PyTorch 参照: 同形状で `ceil_mode=False` は
        // `RuntimeError: Given input size: (1x1x2). Calculated output
        // size: (1x1x0). Output size is too small` を送出する。
        let x = Tensor::<f32>::new(vec![1.0, 2.0], &[1, 1, 1, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 3],
            strides: vec![1, 2],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn max_pool_ceil_mode_rejects_when_deficit_reaches_stride() {
        // L=2, k=4, s=2, pad=0: eff=4, padded=2, deficit=2 == stride=2。
        // `deficit < stride` を満たさないため ceil モードでも無効
        // （`pool_out_axis_len` doc: `deficit >= stride` は
        // `floor(deficit/stride) >= 1` となり出力長 0 以下）。
        let x = Tensor::<f32>::new(vec![1.0, 2.0], &[1, 1, 1, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 4],
            strides: vec![1, 2],
            ceil_mode: 1,
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn max_pool_asymmetric_pads_accepted() {
        // pads=[0,1] だが h/w にそれぞれ begin/end が異なるケース。
        // pads (ONNX順, spatial_rank=2): [h_b, w_b, h_e, w_e] = [0,0,0,1]
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[1, 1, 1, 3]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 2],
            pads: vec![0, 0, 0, 1],
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        // padded (asym end only): [1,2,3,0] -> windows: max(1,2)=2, max(3,0)=3
        assert_eq!(y.shape(), &[1, 1, 1, 2]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 2.0);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 3.0);
    }

    #[test]
    fn average_pool_count_include_pad_false() {
        // X:[1,1,1,3]=[1,2,3], kernel=2, stride=1, pad=[0,1] (w only, symmetric via [0,0,0,1]? use begin=0,end=1)
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[1, 1, 1, 3]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 1],
            pads: vec![0, 0, 0, 1],
            count_include_pad: 0,
            ..PoolAttrs::default()
        };
        let y = average_pool(&x, &attrs).unwrap();
        // windows: (1,2)/2=1.5, (2,3)/2=2.5, (3,pad)/1=3.0 (count_include_pad=0)
        assert_eq!(y.shape(), &[1, 1, 1, 3]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 1.5);
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 2.5);
        assert_eq!(y.get(&[0, 0, 0, 2]).unwrap(), 3.0);
    }

    #[test]
    fn average_pool_count_include_pad_true() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[1, 1, 1, 3]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 1],
            pads: vec![0, 0, 0, 1],
            count_include_pad: 1,
            ..PoolAttrs::default()
        };
        let y = average_pool(&x, &attrs).unwrap();
        // count_include_pad=1: last window divisor=kernel(2) not clipped since
        // padded_w = 3+0+1=4, window [2,4) end=4 == padded_w -> divisor=2.
        assert_eq!(y.get(&[0, 0, 0, 2]).unwrap(), 1.5); // (3+0)/2
    }

    #[test]
    fn average_pool_f64_accumulation_order() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![2, 2],
            ..PoolAttrs::default()
        };
        let y = average_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 2.5);
    }

    #[test]
    fn average_pool_1d_matches_2d_lift() {
        let x1d = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap();
        let x2d = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 1, 4]).unwrap();
        let attrs1d = PoolAttrs {
            kernel_shape: vec![2],
            strides: vec![2],
            ..PoolAttrs::default()
        };
        let attrs2d = PoolAttrs {
            kernel_shape: vec![1, 2],
            strides: vec![1, 2],
            ..PoolAttrs::default()
        };
        let y1d = average_pool(&x1d, &attrs1d).unwrap();
        let y2d = average_pool(&x2d, &attrs2d).unwrap();
        assert_eq!(y1d.shape(), &[1, 1, 2]);
        for i in 0..2 {
            assert_eq!(
                y1d.get(&[0, 0, i]).unwrap(),
                y2d.get(&[0, 0, 0, i]).unwrap()
            );
        }
    }

    #[test]
    fn average_pool_dilation_not_one_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![2, 2],
            dilations: vec![2, 2],
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn kernel_shape_missing_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let err = max_pool(&x, &PoolAttrs::default()).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn kernel_shape_length_mismatch_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let err = max_pool(&x, &attrs(vec![2, 2, 2])).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn negative_kernel_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let err = max_pool(&x, &attrs(vec![-1, 2])).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn zero_kernel_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let err = max_pool(&x, &attrs(vec![0, 2])).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn zero_stride_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![2, 2],
            strides: vec![0, 1],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn ceil_mode_out_of_range_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![2, 2],
            ceil_mode: 2,
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    fn auto_attrs(kernel: Vec<i64>, mode: &str) -> PoolAttrs {
        PoolAttrs {
            kernel_shape: kernel,
            auto_pad: mode.to_string(),
            ..PoolAttrs::default()
        }
    }

    fn flat(y: &Tensor<f32>) -> Vec<f32> {
        y.contiguous().as_slice().unwrap().to_vec()
    }

    #[test]
    fn unknown_auto_pad_value_rejected_without_fallback() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        for bad in ["SAME", "same_upper", "FULL"] {
            for run in [max_pool, average_pool] {
                let err = run(&x, &auto_attrs(vec![2, 2], bad)).unwrap_err();
                let OpError::InvalidPoolAttribute { reason } = err else {
                    panic!("InvalidPoolAttribute を期待した");
                };
                assert!(reason.contains(&format!("\"{bad}\"")), "{reason}");
            }
        }
    }

    #[test]
    fn auto_pad_with_explicit_pads_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        for mode in ["VALID", "SAME_UPPER", "SAME_LOWER"] {
            let attrs = PoolAttrs {
                pads: vec![0, 0, 0, 0],
                ..auto_attrs(vec![2, 2], mode)
            };
            assert!(matches!(
                max_pool(&x, &attrs).unwrap_err(),
                OpError::InvalidPoolAttribute { .. }
            ));
            assert!(matches!(
                average_pool(&x, &attrs).unwrap_err(),
                OpError::InvalidPoolAttribute { .. }
            ));
        }
    }

    #[test]
    fn same_with_zero_stride_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 4, 4]).unwrap();
        let attrs = PoolAttrs {
            strides: vec![0, 1],
            ..auto_attrs(vec![2, 2], "SAME_UPPER")
        };
        assert!(matches!(
            max_pool(&x, &attrs).unwrap_err(),
            OpError::InvalidPoolAttribute { .. }
        ));
    }

    #[test]
    fn max_pool_same_1d_remainder_direction() {
        // in=5・k=2・s=1: total=1。UPPER は末尾、LOWER は先頭がパディング。
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5]).unwrap();
        let up = max_pool(&x, &auto_attrs(vec![2], "SAME_UPPER")).unwrap();
        assert_eq!(up.shape(), &[1, 1, 5]);
        assert_eq!(flat(&up), vec![2.0, 3.0, 4.0, 5.0, 5.0]);
        let lo = max_pool(&x, &auto_attrs(vec![2], "SAME_LOWER")).unwrap();
        assert_eq!(flat(&lo), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        // in=5・k=3・s=2: out=3・total=2（対称）。
        let strided = PoolAttrs {
            strides: vec![2],
            ..auto_attrs(vec![3], "SAME_UPPER")
        };
        let y = max_pool(&x, &strided).unwrap();
        assert_eq!(y.shape(), &[1, 1, 3]);
        assert_eq!(flat(&y), vec![2.0, 4.0, 5.0]);
    }

    #[test]
    fn max_pool_valid_has_no_padding() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5]).unwrap();
        let y = max_pool(&x, &auto_attrs(vec![2], "VALID")).unwrap();
        assert_eq!(y.shape(), &[1, 1, 4]);
        assert_eq!(flat(&y), vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn average_pool_same_respects_count_include_pad() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap();
        // k=3・s=1: total=2（対称）。
        let sym = |cip| PoolAttrs {
            count_include_pad: cip,
            ..auto_attrs(vec![3], "SAME_UPPER")
        };
        let excl = average_pool(&x, &sym(0)).unwrap();
        assert_eq!(flat(&excl), vec![1.5, 2.0, 3.0, 3.5]);
        let incl = average_pool(&x, &sym(1)).unwrap();
        assert_eq!(flat(&incl), vec![1.0, 2.0, 3.0, 7.0 / 3.0]);
        // k=2・s=1: total=1（UPPER は末尾、LOWER は先頭）。
        let odd = |mode: &str, cip| PoolAttrs {
            count_include_pad: cip,
            ..auto_attrs(vec![2], mode)
        };
        assert_eq!(
            flat(&average_pool(&x, &odd("SAME_UPPER", 0)).unwrap()),
            vec![1.5, 2.5, 3.5, 4.0]
        );
        assert_eq!(
            flat(&average_pool(&x, &odd("SAME_UPPER", 1)).unwrap()),
            vec![1.5, 2.5, 3.5, 2.0]
        );
        assert_eq!(
            flat(&average_pool(&x, &odd("SAME_LOWER", 0)).unwrap()),
            vec![1.0, 1.5, 2.5, 3.5]
        );
    }

    /// 独立の oracle: 期待パディングを i64 の式で別に求め、明示 `pads`（`NOTSET`）の同じ
    /// プールと一致することを調べる。出力長は `ceil(in / stride)`。
    fn expected_pads(upper: bool, n: i64, k: i64, s: i64, d: i64) -> (i64, i64) {
        let eff = d * (k - 1) + 1;
        let out = (n + s - 1) / s;
        let total = ((out - 1) * s + eff - n).max(0);
        let (small, large) = (total / 2, total - total / 2);
        if upper {
            (small, large)
        } else {
            (large, small)
        }
    }

    #[test]
    fn same_matches_explicit_pads_over_a_parameter_grid() {
        let mut checked = 0;
        for &(h, w) in &[(5usize, 6usize), (6, 5), (7, 7), (4, 9)] {
            let x = Tensor::<f32>::new(
                (0..2 * h * w)
                    .map(|v| ((v * 7 + 3) % 13) as f32 - 6.0)
                    .collect(),
                &[1, 2, h, w],
            )
            .unwrap();
            for &(kh, kw) in &[(1usize, 1usize), (2, 3), (3, 2), (3, 3)] {
                for &(sh, sw) in &[(1usize, 1usize), (2, 1), (2, 2), (3, 2)] {
                    for &(dh, dw) in &[(1usize, 1usize), (2, 1), (2, 2)] {
                        for ceil_mode in [0i64, 1] {
                            for upper in [true, false] {
                                let mode = if upper { "SAME_UPPER" } else { "SAME_LOWER" };
                                let (hb, he) =
                                    expected_pads(upper, h as i64, kh as i64, sh as i64, dh as i64);
                                let (wb, we) =
                                    expected_pads(upper, w as i64, kw as i64, sw as i64, dw as i64);
                                let base = PoolAttrs {
                                    kernel_shape: vec![kh as i64, kw as i64],
                                    strides: vec![sh as i64, sw as i64],
                                    dilations: vec![dh as i64, dw as i64],
                                    ceil_mode,
                                    count_include_pad: 1,
                                    ..PoolAttrs::default()
                                };
                                let auto = PoolAttrs {
                                    auto_pad: mode.to_string(),
                                    ..base.clone()
                                };
                                let explicit = PoolAttrs {
                                    pads: vec![hb, wb, he, we],
                                    ..base.clone()
                                };
                                let got = max_pool(&x, &auto).unwrap();
                                let want = max_pool(&x, &explicit).unwrap();
                                let ctx = format!(
                                    "{mode} h={h} w={w} k=({kh},{kw}) s=({sh},{sw}) d=({dh},{dw}) ceil={ceil_mode}"
                                );
                                assert_eq!(
                                    got.shape(),
                                    &[1, 2, h.div_ceil(sh), w.div_ceil(sw)],
                                    "{ctx}"
                                );
                                assert_eq!(got.shape(), want.shape(), "{ctx}");
                                assert_eq!(flat(&got), flat(&want), "{ctx}");
                                if dh == 1 && dw == 1 {
                                    let got = average_pool(&x, &auto).unwrap();
                                    let want = average_pool(&x, &explicit).unwrap();
                                    assert_eq!(flat(&got), flat(&want), "avg {ctx}");
                                }
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 4 * 4 * 4 * 3 * 2 * 2);
    }

    #[test]
    fn rank5_rejected() {
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 4, 4]).unwrap();
        let err = max_pool(&x, &attrs(vec![2, 2])).unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "MaxPool",
                expected: 4,
                actual: 5,
            }
        ));
    }

    #[test]
    fn empty_window_rejected() {
        // W 軸: kernel=1・pad_begin=1 のため out_idx=0 の窓が padding のみとなり空になる
        // （padded_w=1+1+0=2 -> out_w=2、out_idx=0 は window_input_pos(0,1,0,1,1)=0-1 で
        // アンダーフロー -> 無効）。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1],
            pads: vec![0, 1, 0, 0],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_empty_window_count_include_pad_false_rejected() {
        // `empty_window_rejected` と同じ空窓（W 軸 out_idx=0）。
        // `count_include_pad=0` では divisor=valid_count のため 0 除算に
        // 直結する空窓を事前検査で拒否する。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1],
            pads: vec![0, 1, 0, 0],
            count_include_pad: 0,
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_empty_window_count_include_pad_true_accepted() {
        // `count_include_pad=1` では全タップが padding の窓も ONNX 上正当（divisor は
        // padded 座標基準・acc=0 のため結果は 0）であり、一律拒否は誤り。
        let x = Tensor::<f32>::new(vec![5.0], &[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1],
            pads: vec![0, 1, 0, 0],
            count_include_pad: 1,
            ..PoolAttrs::default()
        };
        let y = average_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 2]);
        // out_idx=0: 完全 padding 窓 -> 0/divisor(1) = 0。
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 0.0);
        // out_idx=1: window_input_pos(1,1,0,1,1)=0 -> 有効タップ 1 個 (5.0)。
        assert_eq!(y.get(&[0, 0, 0, 1]).unwrap(), 5.0);
    }

    #[test]
    fn max_pool_huge_kernel_shape_with_single_valid_tap_completes_fast() {
        // kernel_shape が約 10 億でも、事前検査（`axis_windows_nonempty`）と直接ループの
        // 双方が `kernel_shape` に比例した反復を行わない（`O(1)` の `valid_tap_range`
        // 経由）ため、実用時間で完了する。
        // W: k=1_000_000_000, pad_begin=999_999_999, in_len=1
        // -> padded_w = 1_000_000_000 = eff_w のため出力長 1、
        //    有効タップは ki=999_999_999 のみ。
        let x = Tensor::<f32>::new(vec![7.0], &[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1_000_000_000],
            pads: vec![0, 999_999_999, 0, 0],
            ..PoolAttrs::default()
        };
        let y = max_pool(&x, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1]);
        assert_eq!(y.get(&[0, 0, 0, 0]).unwrap(), 7.0);
    }

    #[test]
    fn max_pool_huge_pads_producing_huge_out_len_rejected_fast() {
        // 前段のテストは `out_len == 1` で DoS を再現しない。本テストは
        // in_len=1・kernel_shape=1_000_000_000・pad_begin=pad_end=999_999_999・stride=1 で
        // `out_len` が約 10 億に達する組み合わせを使い、`ensure_pool_out_bound` が
        // `axis_windows_nonempty`／直接計算ループへ進む前に拒否して、既定タイムアウト内に
        // 完了することを確認する。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1_000_000_000],
            pads: vec![0, 999_999_999, 0, 999_999_999],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_huge_pads_producing_huge_out_len_rejected_fast() {
        // 上記 `max_pool` 版と同型。`count_include_pad=1`（既定）は
        // `axis_windows_nonempty` を呼ばないが、直接計算ループ・出力
        // バッファ確保が `out_len` に比例するため、こちらも
        // `ensure_pool_out_bound` で同じ属性を拒否できることを検証する。
        let x = Tensor::<f32>::zeros(&[1, 1, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, 1_000_000_000],
            pads: vec![0, 999_999_999, 0, 999_999_999],
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn ensure_pool_out_bound_accepts_at_cap_and_rejects_over_cap() {
        // `ensure_pool_out_bound` の境界値検査（pool 計算経路から独立）。
        // `n * c` を 1 に固定すると「空間軸のみ」の検査と一致する。
        assert!(ensure_pool_out_bound("Test", 1, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS).is_ok());
        assert!(ensure_pool_out_bound("Test", 1, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1).is_err());
        // オーバーフローも上限超過として拒否する。
        assert!(ensure_pool_out_bound("Test", 1, 1, usize::MAX, 2).is_err());
    }

    #[test]
    fn max_pool_small_spatial_but_large_channel_count_rejected() {
        // `h_out * w_out`（空間軸のみの積）は上限を大きく下回るが、`n * c` を掛けた実際の
        // 確保サイズ（`ensure_pool_out_bound` の検査対象）は上限を超える。全出力窓が入力の
        // 唯一の実データを含むよう `kernel_shape`／`pads` を対称に選び、空窓検査
        // （`axis_windows_nonempty`）に先に拒否されない構成にしている（確保サイズは約 256 MiB）。
        const P: usize = 1 << 20; // 1_048_576
        const K: usize = P + 1;
        let x = Tensor::<f32>::zeros(&[1, 64, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, K as i64],
            pads: vec![0, P as i64, 0, P as i64],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_small_spatial_but_large_channel_count_rejected() {
        // `max_pool_small_spatial_but_large_channel_count_rejected` と同型で
        // `count_include_pad=1`（空窓も正当な `0` 平均として受理）を使う。空窓検査を
        // 経由しない経路でも `ensure_pool_out_bound` が確保前に拒否することを確認する。
        const P: usize = 1 << 20; // 1_048_576
        const K: usize = P + 1;
        let x = Tensor::<f32>::zeros(&[1, 64, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1, K as i64],
            pads: vec![0, P as i64, 0, P as i64],
            count_include_pad: 1,
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn ensure_pool_out_bound_rejects_huge_axis_even_when_n_or_c_is_zero() {
        // `n * c * h_out * w_out` の積のみの検査では `n == 0`（または `c == 0`）のとき積が 0 に
        // なり、軸長が巨大でも通過してしまう。軸長単体の検査を直接検証する。
        assert!(ensure_pool_out_bound("Test", 0, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1).is_err());
        assert!(ensure_pool_out_bound("Test", 1, 0, MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1, 1).is_err());
        // n・c がともに 0 でも同様に軸長単体で拒否される。
        assert!(ensure_pool_out_bound("Test", 0, 0, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1).is_err());
        // 上限ちょうどは `n`／`c` が 0 でも通過する（fail-closed の過剰拒否
        // ではないことの確認）。
        assert!(ensure_pool_out_bound("Test", 0, 1, 1, MAX_UNTRUSTED_OUTPUT_ELEMENTS).is_ok());
    }

    #[test]
    fn max_pool_zero_batch_with_huge_pads_rejected_fast() {
        // `X=[0, 1, 1]`（N=0）・`kernel_shape=[1_000_000_001]`・`pads=[1_000_000_000; 2]`・
        // `stride=1`。確保は不要だが、`axis_windows_nonempty` が `w_out`（約 10 億）に比例する
        // 反復を行わないよう、`ensure_pool_out_bound` が軸長単体を検査して fail-closed に拒否する。
        let x = Tensor::<f32>::zeros(&[0, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1_000_000_001],
            pads: vec![1_000_000_000, 1_000_000_000],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn max_pool_zero_channel_with_huge_pads_rejected_fast() {
        // 上記の `C == 0` 版（`X=[1, 0, 1]`）。`n * c` は同じく 0 になる。
        let x = Tensor::<f32>::zeros(&[1, 0, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1_000_000_001],
            pads: vec![1_000_000_000, 1_000_000_000],
            ..PoolAttrs::default()
        };
        let err = max_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_zero_batch_with_huge_pads_rejected_fast_count_include_pad_false() {
        // `AveragePool`（`count_include_pad=0`。既定）版。この分岐は
        // `axis_windows_nonempty` を `n`／`c` の値に関わらず必ず呼ぶため
        // `max_pool` と同じ穴を持つ。
        let x = Tensor::<f32>::zeros(&[0, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1_000_000_001],
            pads: vec![1_000_000_000, 1_000_000_000],
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn average_pool_zero_batch_with_huge_pads_rejected_fast_count_include_pad_true() {
        // `count_include_pad=1` 版。この分岐は `axis_windows_nonempty` を
        // 呼ばないが、`ensure_pool_out_bound` の軸長単体検査は分岐に
        // 関わらず先に評価されるため、こちらも fail-closed に拒否される
        // ことを確認する（`n * c * h_out * w_out == 0` のため後続の直接
        // ループ自体は本来無害だが、検査自体は分岐前に走る設計を保つ）。
        let x = Tensor::<f32>::zeros(&[0, 1, 1]).unwrap();
        let attrs = PoolAttrs {
            kernel_shape: vec![1_000_000_001],
            pads: vec![1_000_000_000, 1_000_000_000],
            count_include_pad: 1,
            ..PoolAttrs::default()
        };
        let err = average_pool(&x, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidPoolAttribute { .. }));
    }

    #[test]
    fn huge_pads_and_strides_no_panic() {
        let x = Tensor::<f32>::zeros(&[1, 1, 3, 3]).unwrap();
        let huge_pad = 1i64 << 62;
        let attrs = PoolAttrs {
            kernel_shape: vec![2, 2],
            pads: vec![huge_pad, huge_pad, huge_pad, huge_pad],
            strides: vec![i64::MAX, i64::MAX],
            ..PoolAttrs::default()
        };
        // padded は 3 + 2*huge_pad ≈ 2^63 で checked_add がオーバーフロー
        // し得るため、fail-closed に拒否されることのみ確認する（panic しない）。
        let _ = max_pool(&x, &attrs);
    }
}
