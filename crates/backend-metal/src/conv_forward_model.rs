//! 常駐チェーンの Conv2d forward（`BackendOps::conv2d_forward_device_tracked` の Metal 実装）が積む
//! dispatch 列を、GPU に触れずに決める純関数モデル。新しいシェーダーは作らず既存カーネルだけを使う。
//! 数値の基準は Tape 経路 `autodiff::grad::conv2d_with_fallback`
//! （`im2col` → `(n, g)` ごとの `gemm_batched`〈NN〉→ bias の `add` → `relu`）。
//!
//! - 呼び出し: `ops.rs::MetalBackendOps::conv2d_forward_device_impl`（macOS 限定）が最初の encode より前に
//!   [`plan_conv2d_forward_device`] で全検査（A03・A04）を済ませ、[`ConvForwardPlan::call`] を順に
//!   `gemm.rs::encode_strided_bias_act_prepared_with_c_offset` へ渡す。`objc2` 系 FFI に触れないため
//!   `cfg(target_os)` を付けず、offset・layout の写像と範囲検査を Linux（CI）で検証できる。
//! - [`ConvForwardRoute::NoBias`]: Tape と同じ `(n, g)` ごとの NN の GEMM。ReLU は epilogue へ融合する
//!   （`gemm.metal` 冒頭の数値契約が、非融合の `gemm → add → relu` と bit 一致すると明記している）。
//! - [`ConvForwardRoute::BiasPerChannel`]: 出力チャネル `(n, co)` ごとの `n = 1` の TN GEMM
//!   （A = colᵀ、B = weight の `co` 行、bias は要素 offset で 1 要素）。epilogue の bias は列方向なので、
//!   チャネルを「列」に置けば転置も broadcast 加算カーネルも作らずに `v += bias[col]` を使える。
//!   出力 `[P, 1]` はメモリ上 `[1, P]` と同じで NCHW へ直接書ける。
//! - bit 一致の根拠（実機は未検証）: `gemm_tiled_bias_act` は NN・TN とも TILE 順の `fma` 累積で各出力要素の
//!   k 順・丸めが同じ。epilogue の `v += bias[col]`・relu は Tape の `ew_add_f32`・`ew_relu_f32` と同一式。
//!   im2col は Tape と同じカーネル。単体テストは offset・layout の写像だけをホスト模型で検証する。
//! - 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4・MT-16。新規 `unsafe` は持たない。
//! - 統合 GEMM 経路（イシュー #5040）: [`ConvForwardPlan::simdgroup`] が適格なときだけ、k-major の im2col →
//!   本番の simdgroup GEMM 1 dispatch → 並べ替え＋bias＋ReLU の 3 dispatch の計画を返す。適格でなければ `None`
//!   で、呼び出し側は上の `bias_batch()`／`call(i)` の経路へ戻る（数値の契約は同じ）。適格判定は最初の
//!   encode より前に済み、GEMM 側の検査（`validate_strided_dims`・`strided_tiled_eligibility`）より厳しい
//!   （積んだ後に GEMM が拒否して戻れなくなる事態を作らない）。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    Activation, Conv2dParams, ShapeError, conv2d_out_shape, im2col_out_shape,
};

use crate::gemm_batch_model::{BatchStrides, StridedBatchedGemmCall};
use crate::im2col_model::{self, Im2colDims, Im2colKind, Im2colPrepareError};
use crate::layout::MatrixLayout;

/// dispatch の組み立て方（モジュール doc「構成」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvForwardRoute {
    /// bias なし。`(n, g)` ごとの NN の GEMM（`N * G` 回）。
    NoBias,
    /// bias あり。`(n, co)` ごとの `n = 1` の TN GEMM（`N * Cout` 回）。
    BiasPerChannel,
}

/// bias の view（`DeviceBufferView` の shape・要素 offset・裏のバッファの論理長）。
#[derive(Debug, Clone, Copy)]
pub struct ViewSpec<'a> {
    pub shape: &'a [usize],
    pub offset: usize,
    pub buf_len: usize,
}

/// `encode_strided_bias_act_prepared_with_c_offset` への 1 回ぶんの引数。a・b・c は要素単位の offset。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedGemmCall {
    pub a_offset: usize,
    pub a_layout: MatrixLayout,
    pub b_offset: usize,
    pub b_layout: MatrixLayout,
    /// bias の要素 offset（`None` なら bias なし）。epilogue は `bias[0]` だけを読む（`n = 1`）か、
    /// bias なしのとき使わない。
    pub bias_offset: Option<usize>,
    pub c_offset: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// bias あり経路を `(n, g)` の NN バッチ 1 dispatch にまとめた引数（行方向 bias を epilogue で足す）。
/// バッチ `z` の bias は `bias_offset + (z % groups) * bias_sg + row`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiasBatchedCall {
    pub gemm: StridedBatchedGemmCall,
    pub bias_offset: usize,
    pub bias_sg: usize,
}

/// [`plan_conv2d_forward_device`] の結果。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct ConvForwardPlan {
    pub out_shape: Vec<usize>,
    pub out_numel: usize,
    /// `[N, G, K_g, P]` の col の形状と要素数（im2col のスクラッチ）。
    pub col_shape: Vec<usize>,
    pub col_numel: usize,
    pub dims: Im2colDims,
    pub route: ConvForwardRoute,
    pub act_relu: bool,
    pub weight_offset: usize,
    pub bias_offset: Option<usize>,
    pub n_batch: usize,
    pub groups: usize,
    pub cout: usize,
    pub cout_g: usize,
    pub k_g: usize,
    pub p: usize,
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn numel(shape: &[usize]) -> Result<usize, BackendError> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))
}

fn map_prepare_error(err: Im2colPrepareError) -> BackendError {
    match err {
        // 常駐経路にホストフォールバックはない。黙って別経路へ落とさず `Unsupported` で拒否する。
        Im2colPrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(format!("conv2d_forward_device: {err}"))
        }
        Im2colPrepareError::InvalidShape { .. } => {
            BackendError::InvalidArgument(format!("conv2d_forward_device: {err}"))
        }
    }
}

/// 検査と dispatch 計画の導出（最初の encode より前に呼ぶ。A03・A04）。
///
/// - `input_len`: 入力 `DeviceBuffer` の論理長（要素数）。`input_shape` の要素数と等しいこと
/// - `weight_*`: weight の view（`shape` は `[Cout, Cin/groups, kH, kW]`）
/// - `act`: [`Activation::None`]・[`Activation::Relu`] のみ
///
/// 空出力（`N = 0` 等）は `out_numel == 0` の計画を返す（呼び出し側は起動せずゼロ確保だけ行う）。
/// `K_g == 0`（`Cin == 0`）は Tape が `gemm_batched` の k = 0 分岐の後に bias を足す非自明な経路なので、
/// 書き込み前に `InvalidArgument` で拒否する（`linear_forward_device_impl` の `k == 0` 拒否と同じ方針）。
pub fn plan_conv2d_forward_device(
    input_shape: &[usize],
    input_len: usize,
    weight: ViewSpec<'_>,
    bias: Option<ViewSpec<'_>>,
    params: &Conv2dParams,
    act: Activation,
) -> Result<ConvForwardPlan, BackendError> {
    let act_relu = match act {
        Activation::None => false,
        Activation::Relu => true,
        // `Activation` は `#[non_exhaustive]`。未知 variant を恒等として扱わず拒否する。
        _ => {
            return Err(BackendError::Unsupported(format!(
                "conv2d_forward_device: unsupported activation {act:?}"
            )));
        }
    };
    let w_shape = weight.shape;
    if w_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: w_shape.len(),
        }));
    }
    if [w_shape[2], w_shape[3]] != params.kernel_size() {
        return Err(invalid(format!(
            "conv2d_forward_device: weight kernel {:?} != params.kernel_size {:?}",
            [w_shape[2], w_shape[3]],
            params.kernel_size()
        )));
    }
    let out_shape =
        conv2d_out_shape(input_shape, w_shape, params).map_err(BackendError::ShapeMismatch)?;
    let col_shape = im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
    let cout = w_shape[0];
    if let Some(b) = bias
        && b.shape != [cout]
    {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: b.shape.to_vec(),
            rhs: vec![cout],
        }));
    }

    let in_numel = numel(input_shape)?;
    if input_len != in_numel {
        return Err(invalid(format!(
            "conv2d_forward_device: input buffer length {input_len} != numel(input) {in_numel}"
        )));
    }
    let w_numel = numel(w_shape)?;
    let w_end = weight
        .offset
        .checked_add(w_numel)
        .ok_or_else(|| invalid("conv2d_forward_device: weight view range overflows".into()))?;
    if w_end > weight.buf_len {
        return Err(invalid(format!(
            "conv2d_forward_device: weight view range [{}, {w_end}) exceeds backing buffer length {}",
            weight.offset, weight.buf_len
        )));
    }
    if let Some(b) = bias {
        let b_end = b
            .offset
            .checked_add(cout)
            .ok_or_else(|| invalid("conv2d_forward_device: bias view range overflows".into()))?;
        if b_end > b.buf_len {
            return Err(invalid(format!(
                "conv2d_forward_device: bias view range [{}, {b_end}) exceeds backing buffer length {}",
                b.offset, b.buf_len
            )));
        }
    }

    let n_batch = out_shape[0];
    let groups = col_shape[1];
    let k_g = col_shape[2];
    let p = col_shape[3];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(invalid(format!(
            "conv2d_forward_device: Cout {cout} is not divisible by groups {groups}"
        )));
    }
    let cout_g = cout / groups;
    let out_numel = numel(&out_shape)?;
    let col_numel = numel(&col_shape)?;
    if k_g == 0 {
        return Err(invalid(
            "conv2d_forward_device: K_g == 0 (Cin == 0) is not supported on the resident path"
                .to_string(),
        ));
    }
    // GEMM の m・n・k・ld は u32 に収まること（`validate_strided_dims_impl` の二重防御の前に確定させる）。
    for (what, v) in [("Cout_g", cout_g), ("K_g", k_g), ("P", p)] {
        if u32::try_from(v).is_err() {
            return Err(BackendError::Unsupported(format!(
                "conv2d_forward_device: {what}={v} exceeds the u32 kernel argument limit"
            )));
        }
    }

    // `derive_im2col_dims` が 19 値の u32 収容と col 形状の 4 軸照合を再検査する。
    let dims = im2col_model::derive_im2col_dims(input_shape, &col_shape, params, col_numel)
        .map_err(map_prepare_error)?;

    let route = if bias.is_some() {
        ConvForwardRoute::BiasPerChannel
    } else {
        ConvForwardRoute::NoBias
    };
    // 各 dispatch の範囲は、weight view（上で検査済み）・col スクラッチ（`col_numel` ちょうどを確保）・
    // 出力（`out_numel` ちょうどを確保）に収まる。closed form の根拠は `call` の doc と単体テスト
    // （全 call を列挙して範囲を検算する）を参照。
    mul(mul(n_batch, groups)?, mul(k_g, p)?)?;
    Ok(ConvForwardPlan {
        out_shape,
        out_numel,
        col_shape,
        col_numel,
        dims,
        route,
        act_relu,
        weight_offset: weight.offset,
        bias_offset: bias.map(|b| b.offset),
        n_batch,
        groups,
        cout,
        cout_g,
        k_g,
        p,
    })
}

impl ConvForwardPlan {
    /// 積む GEMM の回数（`out_numel == 0` なら 0）。
    pub fn call_count(&self) -> usize {
        if self.out_numel == 0 {
            return 0;
        }
        match self.route {
            ConvForwardRoute::NoBias => self.n_batch * self.groups,
            ConvForwardRoute::BiasPerChannel => self.n_batch * self.cout,
        }
    }

    /// `i`（`0 <= i < call_count()`）番目の GEMM の引数。
    ///
    /// - `NoBias`（`i = n * G + g`）: A = weight の `g` 群ぶん `[Cout_g, K_g]`、B = col の `(n, g)` ぶん
    ///   `[K_g, P]`、C = 出力の `(n, g)` ぶん `[Cout_g, P]`（NCHW の `(n, g * Cout_g)` 行頭と一致）
    /// - `BiasPerChannel`（`i = n * Cout + co`）: A = col の `(n, g)` ぶんの転置 `[P, K_g]`、
    ///   B = weight の `co` 行 `[K_g, 1]`、bias = `bias_offset + co`、C = 出力の `(n, co)` ぶん `[P, 1]`
    pub fn call(&self, i: usize) -> StridedGemmCall {
        let (g_stride_w, col_stride) = (self.cout_g * self.k_g, self.k_g * self.p);
        match self.route {
            ConvForwardRoute::NoBias => {
                let (n, g) = (i / self.groups, i % self.groups);
                let ng = n * self.groups + g;
                StridedGemmCall {
                    a_offset: self.weight_offset + g * g_stride_w,
                    a_layout: MatrixLayout {
                        rows: self.cout_g,
                        cols: self.k_g,
                        ld: self.k_g,
                        transposed: false,
                    },
                    b_offset: ng * col_stride,
                    b_layout: MatrixLayout {
                        rows: self.k_g,
                        cols: self.p,
                        ld: self.p,
                        transposed: false,
                    },
                    bias_offset: None,
                    c_offset: ng * self.cout_g * self.p,
                    m: self.cout_g,
                    n: self.p,
                    k: self.k_g,
                }
            }
            ConvForwardRoute::BiasPerChannel => {
                let (n, co) = (i / self.cout, i % self.cout);
                let g = co / self.cout_g;
                let ng = n * self.groups + g;
                StridedGemmCall {
                    a_offset: ng * col_stride,
                    a_layout: MatrixLayout {
                        rows: self.p,
                        cols: self.k_g,
                        ld: self.p,
                        transposed: true,
                    },
                    b_offset: self.weight_offset + co * self.k_g,
                    b_layout: MatrixLayout {
                        rows: self.k_g,
                        cols: 1,
                        ld: 1,
                        transposed: false,
                    },
                    bias_offset: self.bias_offset.map(|o| o + co),
                    c_offset: (n * self.cout + co) * self.p,
                    m: self.p,
                    n: 1,
                    k: self.k_g,
                }
            }
        }
    }
}

impl ConvForwardPlan {
    /// bias あり経路の GEMM 全体を `(n, g)` の NN バッチ 1 dispatch で積む引数。
    /// A = weight（`a_sn = 0`・`a_sg = Cout_g * K_g`）、B = col、C = 出力、bias は行（`Cout_g`）方向。
    /// route が `BiasPerChannel` 以外・空出力・stride が検査（`u32` 収容・C の非重複）に通らないときは
    /// `None`（呼び出し側は `call` のループへ落ちる。数値は同一）。
    pub fn bias_batch(&self) -> Option<BiasBatchedCall> {
        if self.route != ConvForwardRoute::BiasPerChannel || self.out_numel == 0 {
            return None;
        }
        let bias_offset = self.bias_offset?;
        let col_stride = self.k_g.checked_mul(self.p)?;
        let ng_out = self.cout_g.checked_mul(self.p)?;
        let batch = BatchStrides {
            count_n: self.n_batch,
            groups: self.groups,
            a_sn: 0,
            a_sg: self.cout_g.checked_mul(self.k_g)?,
            b_sn: self.groups.checked_mul(col_stride)?,
            b_sg: col_stride,
            c_sn: self.cout.checked_mul(self.p)?,
            c_sg: ng_out,
        };
        batch.check(self.cout_g, self.p).ok()?;
        Some(BiasBatchedCall {
            gemm: StridedBatchedGemmCall {
                a_offset: self.weight_offset,
                a_layout: MatrixLayout {
                    rows: self.cout_g,
                    cols: self.k_g,
                    ld: self.k_g,
                    transposed: false,
                },
                b_offset: 0,
                b_layout: MatrixLayout {
                    rows: self.k_g,
                    cols: self.p,
                    ld: self.p,
                    transposed: false,
                },
                c_offset: 0,
                m: self.cout_g,
                n: self.p,
                k: self.k_g,
                batch,
            },
            bias_offset,
            bias_sg: self.cout_g,
        })
    }
}

/// 統合 GEMM 経路の採否に使う実行時の条件（装置と切り替え。形の条件は計画側が見る）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvSimdgroupGate {
    /// `MTLGPUFamily::Apple7` 以上（`ctx.caps().metal_apple7_supported`）。
    pub apple7: bool,
    /// `__set_conv_simdgroup_enabled` の現在値（既定 ON）。
    pub enabled: bool,
}

/// 並べ替えカーネル 1 次元あたりのスレッドグループ数の上限（Metal の grid 次元に対する安全側の上限）。
pub const CONV_REORDER_MAX_GROUPS_PER_DIM: usize = 65_535;

/// 並べ替えカーネルの x 方向のスレッドグループ幅（grid の x は `ceil(max(p, pad 列) / 幅)`）。
pub const CONV_REORDER_TG_X: usize = 64;

/// 統合 GEMM 経路（fwd・dX 共通）の列の幾何。col・GEMM 出力・並べ替え後の g は
/// `[行, col_ld]` の row-major で、列 `j = n * P + p`（`j < valid_cols`）が有効列、残りが pad 列。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvSimdgroupGeometry {
    pub n_batch: usize,
    pub cout: usize,
    pub k_g: usize,
    pub p: usize,
    /// `n_batch * p`。
    pub valid_cols: usize,
    /// `valid_cols` を 8 の倍数へ切り上げた 1 行の列数（GEMM の N・B／C の ld）。
    pub col_ld: usize,
}

impl ConvSimdgroupGeometry {
    /// 桁あふれ・0 次元・`i32` 添字に収まらない形は `None`。
    /// 検査対象は GEMM の `m`・`n`・`k`（`u32`）と、並べ替えカーネルが作る添字
    /// （`n_batch * cout * p`・`cout * col_ld`・`k_g * col_ld`。すべて `i32::MAX` 以下）と、grid の各次元。
    pub fn new(n_batch: usize, cout: usize, k_g: usize, p: usize) -> Option<Self> {
        let valid_cols = n_batch.checked_mul(p)?;
        let col_ld = valid_cols.checked_add(7)? / 8 * 8;
        if !Self::dims_valid(n_batch, cout, k_g, p, col_ld) {
            return None;
        }
        Some(Self {
            n_batch,
            cout,
            k_g,
            p,
            valid_cols,
            col_ld,
        })
    }

    /// 並べ替え・k-major の encode 入口が再検査する共通の判定（[`Self::new`] と同じ式）。
    /// - 0 次元でない・`col_ld >= n_batch * p`
    /// - `n_batch * cout * p`・`cout * col_ld`・`k_g * col_ld`・各次元が `i32::MAX` 以下
    /// - grid: `ceil(p / CONV_REORDER_TG_X)`・`cout`・`n_batch + 1`（dX の pad 層ぶん）が
    ///   [`CONV_REORDER_MAX_GROUPS_PER_DIM`] 以下
    pub fn dims_valid(n_batch: usize, cout: usize, k_g: usize, p: usize, col_ld: usize) -> bool {
        if n_batch == 0 || cout == 0 || k_g == 0 || p == 0 {
            return false;
        }
        let lim = i32::MAX as usize;
        let Some(valid_cols) = n_batch.checked_mul(p) else {
            return false;
        };
        if col_ld < valid_cols {
            return false;
        }
        let (Some(nchw), Some(c_numel), Some(col_numel)) = (
            valid_cols.checked_mul(cout),
            cout.checked_mul(col_ld),
            k_g.checked_mul(col_ld),
        ) else {
            return false;
        };
        if [nchw, c_numel, col_numel, col_ld, cout, k_g]
            .iter()
            .any(|&v| v > lim)
        {
            return false;
        }
        // 並べ替えカーネルの grid（x は p か pad 列、y は cout、z は n_batch（dX は pad 層ぶん +1））。
        // pad 列は 7 以下なので x は `ceil(p / 幅)` で決まる。
        p.div_ceil(CONV_REORDER_TG_X) <= CONV_REORDER_MAX_GROUPS_PER_DIM
            && cout <= CONV_REORDER_MAX_GROUPS_PER_DIM
            && n_batch
                .checked_add(1)
                .is_some_and(|z| z <= CONV_REORDER_MAX_GROUPS_PER_DIM)
    }

    /// pad 列の数（0〜7）。
    pub fn pad_cols(&self) -> usize {
        self.col_ld - self.valid_cols
    }

    /// k-major の col（fwd）・d_col（dX）の要素数 `K_g * col_ld`。
    pub fn col_numel(&self) -> usize {
        self.k_g * self.col_ld
    }

    /// GEMM 出力（fwd の `[Cout, col_ld]`）・並べ替え後の g（dX の `[Cout, col_ld]`）の要素数。
    pub fn cout_cols_numel(&self) -> usize {
        self.cout * self.col_ld
    }
}

/// 統合 GEMM 1 本の引数（要素単位の offset。C は新規スクラッチの先頭から密に書く）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedGemmCall {
    pub a_offset: usize,
    pub a_layout: MatrixLayout,
    pub b_offset: usize,
    pub b_layout: MatrixLayout,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// 統合 GEMM 経路が要る共通の形の条件（fwd・dX 共通。groups == 1・Cout と K_g が 8 の倍数・
/// A の offset が 4 の倍数）。
pub fn simdgroup_shape_eligible(groups: usize, cout: usize, k_g: usize, a_offset: usize) -> bool {
    groups == 1
        && cout > 0
        && k_g > 0
        && cout.is_multiple_of(8)
        && k_g.is_multiple_of(8)
        && a_offset.is_multiple_of(4)
}

/// fwd の統合 GEMM 経路の計画（[`ConvForwardPlan::simdgroup`]）。
///
/// dispatch は 3 本: (1) k-major im2col（`dims`・`col_ld`）で `[K_g, col_ld]` の col を全要素（pad 列は 0）
/// 書く → (2) `gemm` の統合 GEMM で `[Cout, col_ld]` を書く（A = weight、B = col。K 昇順の単一ループで
/// `should_split_k` を通らない）→ (3) 並べ替え＋bias＋ReLU で `[N, Cout, P]` へ書く。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvFwdSimdgroupPlan {
    pub geometry: ConvSimdgroupGeometry,
    /// `numel = K_g * col_ld`（pad 列を含む起動数）へ差し替えた k-major im2col 用の dims。
    pub dims: Im2colDims,
    pub gemm: UnifiedGemmCall,
    pub bias_offset: Option<usize>,
    pub act_relu: bool,
}

impl ConvForwardPlan {
    /// 統合 GEMM 経路の計画。次のどれかが外れると `None`（呼び出し側は従来の経路へ戻る）。
    /// - 装置（Apple7 以上）・切り替え（`gate`）
    /// - 形（[`simdgroup_shape_eligible`]。weight の offset が 4 の倍数）
    /// - 幾何（[`ConvSimdgroupGeometry::new`]）と、k-major im2col の `i32` 添字の収容
    ///   （[`im2col_model::kmajor_index_fits_i32`]）
    pub fn simdgroup(&self, gate: ConvSimdgroupGate) -> Option<ConvFwdSimdgroupPlan> {
        if !gate.apple7 || !gate.enabled || self.out_numel == 0 {
            return None;
        }
        if !simdgroup_shape_eligible(self.groups, self.cout, self.k_g, self.weight_offset) {
            return None;
        }
        let geometry = ConvSimdgroupGeometry::new(self.n_batch, self.cout, self.k_g, self.p)?;
        let mut dims = self.dims;
        if dims.n_batch as usize != geometry.n_batch || dims.p as usize != geometry.p {
            return None;
        }
        dims.numel = u32::try_from(geometry.col_numel()).ok()?;
        let in_numel = [dims.n_batch, dims.cin, dims.h_in, dims.w_in]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize))?;
        if !im2col_model::kmajor_index_fits_i32(
            &dims,
            Im2colKind::Im2col,
            in_numel,
            geometry.col_ld,
        ) {
            return None;
        }
        Some(ConvFwdSimdgroupPlan {
            geometry,
            dims,
            gemm: UnifiedGemmCall {
                a_offset: self.weight_offset,
                a_layout: MatrixLayout {
                    rows: self.cout,
                    cols: self.k_g,
                    ld: self.k_g,
                    transposed: false,
                },
                b_offset: 0,
                b_layout: MatrixLayout {
                    rows: self.k_g,
                    cols: geometry.col_ld,
                    ld: geometry.col_ld,
                    transposed: false,
                },
                m: self.cout,
                n: geometry.col_ld,
                k: self.k_g,
            },
            bias_offset: self.bias_offset,
            act_relu: self.act_relu,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::required_span;

    fn params(
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        g: usize,
    ) -> Conv2dParams {
        Conv2dParams::new(k, s, p, d, g).unwrap()
    }

    struct Case {
        x: Vec<usize>,
        w: Vec<usize>,
        p: Conv2dParams,
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                x: vec![2, 4, 6, 6],
                w: vec![6, 4, 3, 3],
                p: params([3, 3], [1, 1], [1, 1], [1, 1], 1),
            },
            Case {
                x: vec![2, 4, 7, 5],
                w: vec![6, 2, 2, 3],
                p: params([2, 3], [2, 1], [0, 1], [1, 2], 2),
            },
            Case {
                x: vec![3, 4, 5, 5],
                w: vec![4, 1, 3, 3],
                p: params([3, 3], [1, 2], [2, 0], [1, 1], 4),
            },
            Case {
                x: vec![1, 3, 4, 4],
                w: vec![5, 3, 1, 1],
                p: params([1, 1], [1, 1], [0, 0], [1, 1], 1),
            },
        ]
    }

    fn plan_for(c: &Case, w_off: usize, bias_off: Option<usize>) -> ConvForwardPlan {
        let wn: usize = c.w.iter().product();
        let xn: usize = c.x.iter().product();
        let cout = c.w[0];
        let bshape = [cout];
        let bias = bias_off.map(|o| ViewSpec {
            shape: &bshape,
            offset: o,
            buf_len: o + cout + 2,
        });
        plan_conv2d_forward_device(
            &c.x,
            xn,
            ViewSpec {
                shape: &c.w,
                offset: w_off,
                buf_len: w_off + wn + 1,
            },
            bias,
            &c.p,
            Activation::Relu,
        )
        .unwrap()
    }

    /// カーネル `gemm_tiled_bias_act` の添字式と TILE 順 `f32::mul_add` のホスト模型（offset・layout の
    /// 写像の検証用。GPU の挙動の検証ではない）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_model(
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        call: &StridedGemmCall,
        relu: bool,
        c: &mut [f32],
    ) {
        let at = |r: usize, kk: usize| {
            let l = call.a_layout;
            call_at(a, call.a_offset, l, r, kk)
        };
        let bt = |kk: usize, col: usize| call_at(b, call.b_offset, call.b_layout, kk, col);
        for row in 0..call.m {
            for col in 0..call.n {
                let mut acc = 0.0f32;
                for kk in 0..call.k {
                    acc = at(row, kk).mul_add(bt(kk, col), acc);
                }
                let mut v = acc;
                if let (Some(bs), Some(o)) = (bias, call.bias_offset) {
                    v += bs[o + col];
                }
                if relu {
                    v = if v > 0.0 { v } else { 0.0 };
                }
                c[call.c_offset + row * call.n + col] = v;
            }
        }
    }

    fn call_at(d: &[f32], off: usize, l: MatrixLayout, r: usize, c: usize) -> f32 {
        if l.transposed {
            d[off + c * l.ld + r]
        } else {
            d[off + r * l.ld + c]
        }
    }

    fn special(i: usize) -> f32 {
        match i % 11 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            5 => f32::from_bits(1),
            6 => -f32::from_bits(3),
            _ => ((i * 2654435761usize) % 1000) as f32 / 97.0 - 5.0,
        }
    }

    fn vals(n: usize, special_values: bool, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                if special_values && (i + salt).is_multiple_of(7) {
                    special(i + salt)
                } else {
                    (((i + salt) * 40503usize) % 997) as f32 / 61.0 - 8.0
                }
            })
            .collect()
    }

    fn same(a: f32, b: f32) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }

    /// 全 call の範囲が weight view・col・出力・bias に収まり、出力は重ならず全体をちょうど覆う。
    #[test]
    fn calls_stay_in_bounds_and_cover_output_exactly() {
        for c in cases() {
            for (w_off, bias_off) in [(0, None), (3, None), (0, Some(1)), (3, Some(5))] {
                let plan = plan_for(&c, w_off, bias_off);
                let w_numel: usize = c.w.iter().product();
                let mut covered = vec![0u8; plan.out_numel];
                for i in 0..plan.call_count() {
                    let call = plan.call(i);
                    let a_span = required_span(&call.a_layout).unwrap();
                    let b_span = required_span(&call.b_layout).unwrap();
                    match plan.route {
                        ConvForwardRoute::NoBias => {
                            assert!(call.a_offset + a_span <= w_off + w_numel);
                            assert!(call.a_offset >= w_off);
                            assert!(call.b_offset + b_span <= plan.col_numel);
                        }
                        ConvForwardRoute::BiasPerChannel => {
                            assert!(call.a_offset + a_span <= plan.col_numel);
                            assert!(call.b_offset >= w_off);
                            assert!(call.b_offset + b_span <= w_off + w_numel);
                            assert!(call.bias_offset.unwrap() < bias_off.unwrap() + plan.cout);
                        }
                    }
                    for slot in covered.iter_mut().skip(call.c_offset).take(call.m * call.n) {
                        *slot += 1;
                    }
                }
                assert!(covered.iter().all(|&n| n == 1), "出力が重複または欠落");
            }
        }
    }

    /// プランの dispatch 列（NN または n = 1 の TN）が、Tape の合成（im2col → (n, g) ごとの NN →
    /// bias add → relu）とホスト模型上で bit 一致する（NaN はクラス一致）。
    #[test]
    fn plan_matches_tape_composition_on_host_model() {
        for special_values in [false, true] {
            for c in cases() {
                for (w_off, bias_off) in [(0, None), (3, None), (0, Some(1)), (3, Some(5))] {
                    let plan = plan_for(&c, w_off, bias_off);
                    let xn: usize = c.x.iter().product();
                    let w_numel: usize = c.w.iter().product();
                    let cout = c.w[0];
                    let x = vals(xn, special_values, 1);
                    let w_buf = vals(w_off + w_numel + 1, special_values, 2);
                    let b_buf = vals(bias_off.unwrap_or(0) + cout + 2, special_values, 3);
                    let col = im2col_model::im2col_model(&x, &plan.dims).unwrap();
                    assert_eq!(col.len(), plan.col_numel);

                    // Tape: (n, g) ごとの NN → [N, Cout, P] → bias を足す → relu。
                    let mut tape = vec![0.0f32; plan.out_numel];
                    for n in 0..plan.n_batch {
                        for g in 0..plan.groups {
                            let ng = n * plan.groups + g;
                            for co_g in 0..plan.cout_g {
                                for pp in 0..plan.p {
                                    let mut acc = 0.0f32;
                                    for kk in 0..plan.k_g {
                                        let wv =
                                            w_buf[w_off + (g * plan.cout_g + co_g) * plan.k_g + kk];
                                        let cv = col[ng * plan.k_g * plan.p + kk * plan.p + pp];
                                        acc = wv.mul_add(cv, acc);
                                    }
                                    tape[(n * plan.cout + g * plan.cout_g + co_g) * plan.p + pp] =
                                        acc;
                                }
                            }
                        }
                    }
                    for n in 0..plan.n_batch {
                        for co in 0..plan.cout {
                            for pp in 0..plan.p {
                                let e = &mut tape[(n * plan.cout + co) * plan.p + pp];
                                if let Some(o) = bias_off {
                                    *e += b_buf[o + co];
                                }
                                *e = if *e > 0.0 { *e } else { 0.0 };
                            }
                        }
                    }

                    let mut got = vec![f32::from_bits(0xdead_beef); plan.out_numel];
                    for i in 0..plan.call_count() {
                        let call = plan.call(i);
                        let (a, b): (&[f32], &[f32]) = match plan.route {
                            ConvForwardRoute::NoBias => (&w_buf, &col),
                            ConvForwardRoute::BiasPerChannel => (&col, &w_buf),
                        };
                        let bias = bias_off.map(|_| b_buf.as_slice());
                        gemm_model(a, b, bias, &call, plan.act_relu, &mut got);
                    }
                    for (e, (g, t)) in got.iter().zip(&tape).enumerate() {
                        assert!(same(*g, *t), "要素 {e}: {g:?} vs {t:?} ({:?})", plan.route);
                    }
                }
            }
        }
    }

    fn base() -> (Vec<usize>, Vec<usize>, Conv2dParams) {
        (
            vec![2, 4, 6, 6],
            vec![6, 4, 3, 3],
            params([3, 3], [1, 1], [1, 1], [1, 1], 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_plan(
        x: &[usize],
        x_len: usize,
        w: &[usize],
        w_off: usize,
        w_len: usize,
        bias: Option<(&[usize], usize, usize)>,
        p: &Conv2dParams,
        act: Activation,
    ) -> Result<ConvForwardPlan, BackendError> {
        plan_conv2d_forward_device(
            x,
            x_len,
            ViewSpec {
                shape: w,
                offset: w_off,
                buf_len: w_len,
            },
            bias.map(|(shape, offset, buf_len)| ViewSpec {
                shape,
                offset,
                buf_len,
            }),
            p,
            act,
        )
    }

    #[test]
    fn rejects_bad_inputs_before_any_dispatch() {
        let (x, w, p) = base();
        let xn: usize = x.iter().product();
        let wn: usize = w.iter().product();
        // 未対応 act。
        assert!(matches!(
            try_plan(&x, xn, &w, 0, wn, None, &p, Activation::Sigmoid),
            Err(BackendError::Unsupported(_))
        ));
        // weight の rank。
        assert!(matches!(
            try_plan(&x, xn, &[6, 4, 3], 0, wn, None, &p, Activation::None),
            Err(BackendError::ShapeMismatch(_))
        ));
        // kernel 不一致。
        assert!(try_plan(&x, xn, &[6, 4, 2, 2], 0, wn, None, &p, Activation::None).is_err());
        // bias の shape 不一致。
        assert!(try_plan(&x, xn, &w, 0, wn, Some((&[5], 0, 9)), &p, Activation::None).is_err());
        // input 長の不一致。
        assert!(try_plan(&x, xn - 1, &w, 0, wn, None, &p, Activation::None).is_err());
        // weight view が範囲外。
        assert!(try_plan(&x, xn, &w, 1, wn, None, &p, Activation::None).is_err());
        assert!(try_plan(&x, xn, &w, usize::MAX, wn, None, &p, Activation::None).is_err());
        // bias view が範囲外。
        assert!(try_plan(&x, xn, &w, 0, wn, Some((&[6], 1, 6)), &p, Activation::None).is_err());
        assert!(
            try_plan(
                &x,
                xn,
                &w,
                0,
                wn,
                Some((&[6], usize::MAX, 6)),
                &p,
                Activation::None
            )
            .is_err()
        );
        // Cin == 0（K_g == 0）。
        let p1 = params([3, 3], [1, 1], [1, 1], [1, 1], 1);
        assert!(
            try_plan(
                &[2, 0, 6, 6],
                0,
                &[6, 0, 3, 3],
                0,
                0,
                None,
                &p1,
                Activation::None
            )
            .is_err()
        );
        // 正常系。
        assert!(try_plan(&x, xn, &w, 0, wn, None, &p, Activation::Relu).is_ok());
    }

    #[test]
    fn empty_batch_yields_empty_plan() {
        let (_, w, p) = base();
        let wn: usize = w.iter().product();
        let plan = try_plan(&[0, 4, 6, 6], 0, &w, 0, wn, None, &p, Activation::None).unwrap();
        assert_eq!(plan.out_numel, 0);
        assert_eq!(plan.call_count(), 0);
    }

    /// バッチ版（`z = n * G + g`・行方向 bias）の写像を全 z で展開した結果が、Tape の合成と bit 一致する。
    #[test]
    fn bias_batch_matches_tape_composition_on_host_model() {
        for special_values in [false, true] {
            for c in cases() {
                for (w_off, bias_off) in [(0, Some(1)), (3, Some(5))] {
                    let plan = plan_for(&c, w_off, bias_off);
                    let bb = plan.bias_batch().unwrap();
                    let g = bb.gemm;
                    let xn: usize = c.x.iter().product();
                    let w_numel: usize = c.w.iter().product();
                    let x = vals(xn, special_values, 1);
                    let w_buf = vals(w_off + w_numel + 1, special_values, 2);
                    let b_buf = vals(bias_off.unwrap() + plan.cout + 2, special_values, 3);
                    let col = im2col_model::im2col_model(&x, &plan.dims).unwrap();
                    let b = g.batch;
                    let count = b.count().unwrap();
                    // 範囲検算: 先頭・末尾バッチが各バッファに収まる。
                    let (da, db, dc) = b.last_deltas().unwrap();
                    assert!(
                        g.a_offset + da + required_span(&g.a_layout).unwrap() <= w_off + w_numel
                    );
                    assert!(
                        g.b_offset + db + required_span(&g.b_layout).unwrap() <= plan.col_numel
                    );
                    assert!(g.c_offset + dc + g.m * g.n <= plan.out_numel);
                    assert!(bb.bias_offset + (plan.groups - 1) * bb.bias_sg + g.m <= b_buf.len());
                    let mut got = vec![f32::from_bits(0xdead_beef); plan.out_numel];
                    let mut covered = vec![0u8; plan.out_numel];
                    for z in 0..count {
                        let (ni, gi) = (z / b.groups, z % b.groups);
                        let ao = g.a_offset + ni * b.a_sn + gi * b.a_sg;
                        let bo = g.b_offset + ni * b.b_sn + gi * b.b_sg;
                        let co = g.c_offset + ni * b.c_sn + gi * b.c_sg;
                        for row in 0..g.m {
                            for colx in 0..g.n {
                                let mut acc = 0.0f32;
                                for kk in 0..g.k {
                                    acc = w_buf[ao + row * g.a_layout.ld + kk]
                                        .mul_add(col[bo + kk * g.b_layout.ld + colx], acc);
                                }
                                let mut v = acc + b_buf[bb.bias_offset + gi * bb.bias_sg + row];
                                v = if v > 0.0 { v } else { 0.0 };
                                got[co + row * g.n + colx] = v;
                                covered[co + row * g.n + colx] += 1;
                            }
                        }
                    }
                    assert!(covered.iter().all(|&n| n == 1));
                    // Tape の合成と比べる（(n, g) ごとの NN → bias add → relu）。
                    for n in 0..plan.n_batch {
                        for co in 0..plan.cout {
                            for pp in 0..plan.p {
                                let gi = co / plan.cout_g;
                                let ng = n * plan.groups + gi;
                                let mut acc = 0.0f32;
                                for kk in 0..plan.k_g {
                                    acc = w_buf[w_off + co * plan.k_g + kk].mul_add(
                                        col[ng * plan.k_g * plan.p + kk * plan.p + pp],
                                        acc,
                                    );
                                }
                                let mut v = acc + b_buf[bias_off.unwrap() + co];
                                v = if v > 0.0 { v } else { 0.0 };
                                let e = (n * plan.cout + co) * plan.p + pp;
                                assert!(same(got[e], v), "要素 {e}: {:?} vs {v:?}", got[e]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// C3 形（N=64・Cin=64・Cout=128・L=256・k=3/5/7）の dispatch 数: GEMM は 64 バッチ 1 dispatch
    /// （従来は `N * Cout = 8192` 回）。
    #[test]
    fn c3_bias_batch_is_single_dispatch() {
        use crate::gemm_batch_model::{MAX_BATCH_PER_DISPATCH, batch_chunks};
        for k in [3usize, 5, 7] {
            let p = params([1, k], [1, 1], [0, k / 2], [1, 1], 1);
            let x = [64usize, 64, 1, 256];
            let w = [128usize, 64, 1, k];
            let bshape = [128usize];
            let plan = plan_conv2d_forward_device(
                &x,
                x.iter().product(),
                ViewSpec {
                    shape: &w,
                    offset: 0,
                    buf_len: w.iter().product(),
                },
                Some(ViewSpec {
                    shape: &bshape,
                    offset: 0,
                    buf_len: 128,
                }),
                &p,
                Activation::None,
            )
            .unwrap();
            assert_eq!(plan.call_count(), 64 * 128);
            let bb = plan.bias_batch().unwrap();
            let count = bb.gemm.batch.count().unwrap();
            assert_eq!(count, 64);
            assert_eq!(batch_chunks(count, MAX_BATCH_PER_DISPATCH).len(), 1);
            assert_eq!((bb.gemm.m, bb.gemm.n), (128, 256));
        }
    }

    #[test]
    fn bias_batch_is_none_without_bias_or_on_overflow() {
        let c = &cases()[0];
        assert!(plan_for(c, 0, None).bias_batch().is_none());
        let mut plan = plan_for(c, 0, Some(0));
        assert!(plan.bias_batch().is_some());
        plan.p = u32::MAX as usize;
        assert!(plan.bias_batch().is_none());
    }
}
/// 統合 GEMM 経路のテスト入力（Linux の模型テストと macOS 実機テストが同じ生成器を使う）。
#[cfg(test)]
pub(crate) mod test_inputs {
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// `[-0.5, 0.5)` の一様乱数（決定的）。
    pub(crate) fn unit(len: usize, salt: u64) -> Vec<f32> {
        let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ salt.wrapping_mul(0x1000_0000_01B3) | 1;
        (0..len)
            .map(|_| (next(&mut st) >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
            .collect()
    }

    /// 桁の大きく違う正負の値（和の結合順が結果の bit を変える相殺列）。
    pub(crate) fn cancel(len: usize, salt: u64) -> Vec<f32> {
        let mut st = 0xC2B2_AE3D_27D4_EB4Fu64 ^ salt.wrapping_mul(0x1000_0000_01B3) | 1;
        (0..len)
            .map(|_| {
                let h = next(&mut st);
                let mag = 2f32.powi(((h >> 8) % 24) as i32 - 12);
                let mant = 1.0 + ((h >> 40) & 0xFFFF) as f32 / 65536.0;
                let sign = if h & 1 == 0 { 1.0 } else { -1.0 };
                sign * mag * mant
            })
            .collect()
    }
}

#[cfg(test)]
mod simdgroup_tests {
    use super::test_inputs::{cancel, unit};
    use super::*;

    const GATE: ConvSimdgroupGate = ConvSimdgroupGate {
        apple7: true,
        enabled: true,
    };
    /// 書き込み前の目印（どの入力にも現れない payload の NaN）。
    const SENTINEL: u32 = 0x7FC0_DEAD;

    fn c3_plan(n: usize, k: usize, w_off: usize, bias: bool, relu: bool) -> ConvForwardPlan {
        let p = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
        let (cin, cout) = (64usize, 128usize);
        let wshape = [cout, cin, 1, k];
        let bshape = [cout];
        plan_conv2d_forward_device(
            &[n, cin, 1, 135],
            n * cin * 135,
            ViewSpec {
                shape: &wshape,
                offset: w_off,
                buf_len: w_off + cout * cin * k,
            },
            bias.then_some(ViewSpec {
                shape: &bshape,
                offset: 5,
                buf_len: 5 + cout,
            }),
            &p,
            if relu {
                Activation::Relu
            } else {
                Activation::None
            },
        )
        .unwrap()
    }

    fn small_plan(
        x: [usize; 4],
        w: [usize; 4],
        p: &Conv2dParams,
        w_off: usize,
        bias: bool,
    ) -> ConvForwardPlan {
        let bshape = [w[0]];
        plan_conv2d_forward_device(
            &x,
            x.iter().product(),
            ViewSpec {
                shape: &w,
                offset: w_off,
                buf_len: w_off + w.iter().product::<usize>(),
            },
            bias.then_some(ViewSpec {
                shape: &bshape,
                offset: 0,
                buf_len: w[0],
            }),
            p,
            Activation::Relu,
        )
        .unwrap()
    }

    #[test]
    fn c3_shapes_take_the_unified_gemm_route() {
        for (n, col_ld, pad) in [(64usize, 8640usize, 0usize), (53, 7160, 5)] {
            for k in [3usize, 5, 7] {
                let plan = c3_plan(n, k, 0, true, true);
                let sg = plan.simdgroup(GATE).expect("C3 は適格");
                let g = sg.geometry;
                assert_eq!(
                    (g.valid_cols, g.col_ld, g.pad_cols()),
                    (n * 135, col_ld, pad)
                );
                assert_eq!(g.col_numel(), 64 * k * col_ld);
                assert_eq!(sg.dims.numel as usize, g.col_numel());
                let c = sg.gemm;
                assert_eq!((c.m, c.n, c.k), (128, col_ld, 64 * k));
                assert_eq!((c.a_layout.ld, c.b_layout.ld), (64 * k, col_ld));
                assert_eq!(sg.bias_offset, Some(5));
                assert!(sg.act_relu);
            }
        }
    }

    #[test]
    fn each_failed_condition_returns_none() {
        let base = c3_plan(64, 5, 0, true, true);
        assert!(base.simdgroup(GATE).is_some());
        // 装置・切り替え。
        assert!(
            base.simdgroup(ConvSimdgroupGate {
                apple7: false,
                ..GATE
            })
            .is_none()
        );
        assert!(
            base.simdgroup(ConvSimdgroupGate {
                enabled: false,
                ..GATE
            })
            .is_none()
        );
        // weight の offset が 4 の倍数でない。
        assert!(c3_plan(64, 5, 2, true, true).simdgroup(GATE).is_none());
        assert!(c3_plan(64, 5, 4, true, true).simdgroup(GATE).is_some());
        // groups != 1。
        let p2 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 2).unwrap();
        assert!(
            small_plan([2, 16, 1, 9], [16, 8, 1, 3], &p2, 0, true)
                .simdgroup(GATE)
                .is_none()
        );
        // Cout が 8 の倍数でない。
        let p = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        assert!(
            small_plan([2, 8, 1, 9], [12, 8, 1, 3], &p, 0, true)
                .simdgroup(GATE)
                .is_none()
        );
        assert!(
            small_plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, true)
                .simdgroup(GATE)
                .is_some()
        );
        // K_g が 8 の倍数でない（Cin = 3、kernel 3 で K_g = 9）。
        assert!(
            small_plan([2, 3, 1, 9], [16, 3, 1, 3], &p, 0, true)
                .simdgroup(GATE)
                .is_none()
        );
        // 空出力。
        let mut empty = base.clone();
        empty.out_numel = 0;
        assert!(empty.simdgroup(GATE).is_none());
    }

    #[test]
    fn geometry_rejects_overflow_and_unfit_shapes() {
        assert!(ConvSimdgroupGeometry::new(1, 8, 8, 1).is_some());
        assert!(ConvSimdgroupGeometry::new(0, 8, 8, 1).is_none());
        assert!(ConvSimdgroupGeometry::new(1, 8, 8, 0).is_none());
        assert!(ConvSimdgroupGeometry::new(usize::MAX, 8, 8, 2).is_none());
        // i32 添字に収まらない（Cout * col_ld > i32::MAX）。
        assert!(ConvSimdgroupGeometry::new(1, 1 << 20, 8, 1 << 12).is_none());
        // grid の次元上限。
        assert!(ConvSimdgroupGeometry::new(65_535, 8, 8, 1).is_none());
        assert!(ConvSimdgroupGeometry::new(65_534, 8, 8, 1).is_some());
        assert!(ConvSimdgroupGeometry::new(1, 65_536, 8, 1).is_none());
        // pad 列は 0〜7。
        for valid in 1..=40usize {
            let g = ConvSimdgroupGeometry::new(1, 8, 8, valid).unwrap();
            assert_eq!(g.col_ld % 8, 0);
            assert!(g.pad_cols() < 8 && g.col_ld >= valid);
        }
    }

    /// `im2col.metal` の k-major im2col（`KMAJOR = true`）のホスト模型。全要素を目印で埋めてから書く。
    fn kmajor_im2col_model(input: &[f32], sg: &ConvFwdSimdgroupPlan) -> Vec<f32> {
        let (d, ld) = (&sg.dims, sg.geometry.col_ld);
        let mut out = vec![f32::from_bits(SENTINEL); d.numel as usize];
        for (gid, slot) in out.iter_mut().enumerate() {
            let (k_idx, j) = (gid / ld, gid % ld);
            let n = j / d.p as usize;
            let p_idx = j % d.p as usize;
            if n >= d.n_batch as usize {
                *slot = 0.0;
                continue;
            }
            let kw_ = k_idx % d.kw as usize;
            let rest = k_idx / d.kw as usize;
            let kh_ = rest % d.kh as usize;
            let c = rest / d.kh as usize;
            let (ow, oh) = (p_idx % d.w_out as usize, p_idx / d.w_out as usize);
            let h = (oh * d.sh as usize + kh_ * d.dh as usize) as i64 - d.ph as i64;
            let w = (ow * d.sw as usize + kw_ * d.dw as usize) as i64 - d.pw as i64;
            *slot = if h >= 0 && h < d.h_in as i64 && w >= 0 && w < d.w_in as i64 {
                let idx = ((n * d.cin as usize + c) * d.h_in as usize + h as usize)
                    * d.w_in as usize
                    + w as usize;
                input[idx]
            } else {
                0.0
            };
        }
        out
    }

    /// 統合 GEMM の K 昇順 `mul_add`（`reverse` なら K 逆順の陰性対照）。
    fn gemm_k_order(sg: &ConvFwdSimdgroupPlan, w: &[f32], col: &[f32], reverse: bool) -> Vec<f32> {
        let c = sg.gemm;
        let mut out = vec![f32::from_bits(SENTINEL); c.m * c.n];
        for row in 0..c.m {
            for j in 0..c.n {
                let mut acc = 0.0f32;
                let mut step = |kk: usize| {
                    acc = w[c.a_offset + row * c.k + kk].mul_add(col[kk * c.n + j], acc);
                };
                if reverse {
                    (0..c.k).rev().for_each(&mut step);
                } else {
                    (0..c.k).for_each(&mut step);
                }
                out[row * c.n + j] = acc;
            }
        }
        out
    }

    /// `conv_cols_to_nchw_f32` のホスト模型（grid = (p, cout, n_batch)）。
    fn cols_to_nchw_model(
        cols: &[f32],
        bias: Option<&[f32]>,
        sg: &ConvFwdSimdgroupPlan,
    ) -> Vec<f32> {
        let g = sg.geometry;
        let mut out = vec![f32::from_bits(SENTINEL); g.n_batch * g.cout * g.p];
        for z in 0..g.n_batch {
            for y in 0..g.cout {
                for x in 0..g.p {
                    let mut v = cols[y * g.col_ld + z * g.p + x];
                    if let (Some(b), Some(off)) = (bias, sg.bias_offset) {
                        v += b[off + y];
                    }
                    if sg.act_relu {
                        v = if v > 0.0 { v } else { 0.0 };
                    }
                    out[(z * g.cout + y) * g.p + x] = v;
                }
            }
        }
        out
    }

    /// 参照: 標準配置の col（`im2col_model`）に対する K 昇順 `mul_add` → bias → ReLU。
    fn reference(
        plan: &ConvForwardPlan,
        input: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let col = im2col_model::im2col_model(input, &plan.dims).unwrap();
        let mut out = vec![0.0f32; plan.out_numel];
        for n in 0..plan.n_batch {
            for co in 0..plan.cout {
                for p in 0..plan.p {
                    let mut acc = 0.0f32;
                    for kk in 0..plan.k_g {
                        acc = w[plan.weight_offset + co * plan.k_g + kk]
                            .mul_add(col[(n * plan.k_g + kk) * plan.p + p], acc);
                    }
                    let mut v = acc;
                    if let (Some(b), Some(off)) = (bias, plan.bias_offset) {
                        v += b[off + co];
                    }
                    if plan.act_relu {
                        v = if v > 0.0 { v } else { 0.0 };
                    }
                    out[(n * plan.cout + co) * plan.p + p] = v;
                }
            }
        }
        out
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    fn with_specials(mut v: Vec<f32>) -> Vec<f32> {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::from_bits(1),
        ];
        for (i, s) in specials.iter().enumerate() {
            let at = (i * 37 + 3) % v.len();
            v[at] = *s;
        }
        v
    }

    /// 3 段（k-major im2col → K 昇順 GEMM → 並べ替え）が標準配置の参照と bit 一致し、
    /// どの段も目印を残さず全要素（pad 列を含む）を書く。
    #[test]
    fn host_model_of_three_dispatches_matches_reference_and_covers_everything() {
        let p33 = Conv2dParams::new([3, 3], [2, 1], [1, 1], [1, 1], 1).unwrap();
        let p13 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let cases = [
            // pad 列あり（3 * 10 = 30 → 32）。
            small_plan([3, 8, 1, 10], [16, 8, 1, 3], &p13, 0, true),
            // pad 列なし（1 * 8 = 8）。
            small_plan([1, 8, 1, 8], [8, 8, 1, 3], &p13, 4, true),
            // 2 次元・stride 2・端数バッチ。
            small_plan([5, 8, 5, 6], [8, 8, 3, 3], &p33, 0, false),
        ];
        for (ci, plan) in cases.iter().enumerate() {
            let sg = plan.simdgroup(GATE).expect("適格");
            let in_numel: usize = [
                plan.dims.n_batch,
                plan.dims.cin,
                plan.dims.h_in,
                plan.dims.w_in,
            ]
            .iter()
            .map(|&d| d as usize)
            .product();
            let w_len = plan.weight_offset + plan.cout * plan.k_g;
            for special in [false, true] {
                let (mut x, mut w) = (cancel(in_numel, ci as u64), unit(w_len, 7 + ci as u64));
                let b = unit(plan.bias_offset.unwrap_or(0) + plan.cout, 11);
                if special {
                    x = with_specials(x);
                    w = with_specials(w);
                }
                let bias = plan.bias_offset.map(|_| b.as_slice());
                let col = kmajor_im2col_model(&x, &sg);
                assert!(
                    col.iter().all(|v| v.to_bits() != SENTINEL),
                    "case {ci}: col"
                );
                // pad 列は 0。
                let g = sg.geometry;
                for k in 0..g.k_g {
                    for j in g.valid_cols..g.col_ld {
                        assert_eq!(col[k * g.col_ld + j].to_bits(), 0);
                    }
                }
                let cmat = gemm_k_order(&sg, &w, &col, false);
                assert!(cmat.iter().all(|v| v.to_bits() != SENTINEL));
                let got = cols_to_nchw_model(&cmat, bias, &sg);
                assert!(
                    got.iter().all(|v| v.to_bits() != SENTINEL),
                    "case {ci}: out"
                );
                let want = reference(plan, &x, &w, bias);
                assert!(bits_eq(&got, &want), "case {ci} special={special}");
            }
        }
    }

    /// 陰性対照: K 逆順の参照は K 昇順と bit が異なる（入力が結合順の違いを検出できる）。
    #[test]
    fn negative_control_reversed_k_order_differs_in_bits() {
        let p13 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let plan = small_plan([3, 8, 1, 10], [16, 8, 1, 3], &p13, 0, false);
        let sg = plan.simdgroup(GATE).unwrap();
        let x = cancel(3 * 8 * 10, 1);
        let w = cancel(16 * 8 * 3, 2);
        let col = kmajor_im2col_model(&x, &sg);
        let fwd = gemm_k_order(&sg, &w, &col, false);
        let rev = gemm_k_order(&sg, &w, &col, true);
        let differ = fwd
            .iter()
            .zip(&rev)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(differ * 4 > fwd.len(), "differ={differ}/{}", fwd.len());
    }

    /// 並べ替え・k-major の encode 入口が再検査する `dims_valid` は、条件を 1 つずつ外すと `false` になる。
    #[test]
    fn dims_valid_rejects_each_broken_condition() {
        let ok = |n, c, k, p, ld| ConvSimdgroupGeometry::dims_valid(n, c, k, p, ld);
        assert!(ok(3, 16, 24, 10, 32));
        // 0 次元。
        assert!(!ok(0, 16, 24, 10, 32));
        assert!(!ok(3, 0, 24, 10, 32));
        assert!(!ok(3, 16, 0, 10, 32));
        assert!(!ok(3, 16, 24, 0, 32));
        // col_ld < n_batch * p。
        assert!(!ok(3, 16, 24, 10, 24));
        assert!(ok(3, 16, 24, 10, 30));
        // i32 添字（cout * col_ld・n_batch * cout * p・k_g * col_ld）。
        let big = i32::MAX as usize;
        assert!(!ok(1, 1 << 16, 8, 1 << 15, 1 << 15));
        assert!(!ok(1, 8, 1 << 20, 1 << 12, 1 << 12));
        assert!(!ok(1, 2, 8, big, big));
        assert!(!ok(usize::MAX, 8, 8, 2, 8));
        // grid の上限。
        assert!(!ok(65_535, 8, 8, 1, 65_536));
        assert!(ok(65_534, 8, 8, 1, 65_536));
        assert!(!ok(2, 65_536, 8, 1, 8));
        assert!(!ok(usize::MAX, 8, 8, 1, 8));
        // grid の x（`ceil(p / 64)`）。
        let p_max = CONV_REORDER_MAX_GROUPS_PER_DIM * CONV_REORDER_TG_X;
        assert!(ok(1, 8, 8, p_max, p_max));
        assert!(!ok(1, 8, 8, p_max + 1, p_max + 8));
    }

    /// `kmajor_index_fits_i32` の失敗（座標の到達値が i32 を超える形）が `plan.simdgroup` を通しても `None`。
    #[test]
    fn plan_returns_none_when_kmajor_index_does_not_fit() {
        // 小さな出力のまま `k * dilation + padding` が i32::MAX を超える（出力 10・K_g = 24）。
        let p =
            Conv2dParams::new([1, 3], [1, 1], [0, 1_000_000_000], [1, 1_000_000_000], 1).unwrap();
        let plan = small_plan([1, 8, 1, 10], [8, 8, 1, 3], &p, 0, false);
        assert!(ConvSimdgroupGeometry::new(plan.n_batch, plan.cout, plan.k_g, plan.p).is_some());
        assert!(plan.simdgroup(GATE).is_none());
    }

    /// `ConvSimdgroupGeometry::new` の失敗（grid 上限・桁あふれ）が `plan.simdgroup` を通しても `None`。
    /// 巨大な形は計画の段階で拒否されるため、適格な計画のフィールドを書き換えて作る。
    #[test]
    fn plan_returns_none_when_geometry_does_not_fit() {
        let p = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let ok = small_plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, false);
        assert!(ok.simdgroup(GATE).is_some());
        let mut grid = ok.clone();
        grid.cout = 8 * 65_536;
        assert!(grid.simdgroup(GATE).is_none());
        let mut overflow = ok;
        overflow.p = usize::MAX / 2;
        assert!(overflow.simdgroup(GATE).is_none());
    }

    /// `dims` と幾何の `n_batch`・`p` が食い違う計画は `None`（`debug_assert` ではなく判定）。
    #[test]
    fn plan_returns_none_when_dims_disagree_with_geometry() {
        let p = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let ok = small_plan([2, 8, 1, 9], [16, 8, 1, 3], &p, 0, false);
        assert!(ok.simdgroup(GATE).is_some());
        let mut bad = ok.clone();
        bad.dims.n_batch += 1;
        assert!(bad.simdgroup(GATE).is_none());
        let mut bad = ok;
        bad.dims.p += 1;
        assert!(bad.simdgroup(GATE).is_none());
    }

    /// bias なしでは `+ 0.0` を足さない（`-0.0` の符号を保つ）。
    #[test]
    fn no_bias_keeps_negative_zero() {
        let p13 = Conv2dParams::new([1, 3], [1, 1], [0, 1], [1, 1], 1).unwrap();
        let mut plan = small_plan([1, 8, 1, 8], [8, 8, 1, 3], &p13, 0, false);
        plan.act_relu = false;
        let sg = plan.simdgroup(GATE).unwrap();
        let cols = vec![-0.0f32; sg.geometry.cout_cols_numel()];
        let out = cols_to_nchw_model(&cols, None, &sg);
        assert!(out.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }
}
