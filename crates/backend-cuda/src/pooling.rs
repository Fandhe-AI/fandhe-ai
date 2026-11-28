//! MaxPool／AvgPool／AdaptiveAvgPool（2d。イシュー #1729・親 #1607・
//! 設計 `docs/pooling-ops-design.md`）の起動 API（NVRTC コンパイル・
//! 保持・実行）。
//!
//! `im2col.rs::CudaIm2col`・`sort.rs::CudaSort` と同じ構成方針を
//! 踏襲する: [`CudaPooling::new`] が `CudaDevice` から 3 カーネル
//! （`kernels_pooling.rs`）を NVRTC コンパイルして保持し、以降は
//! [`CudaPooling::run_max_pool2d_f32`]／
//! [`CudaPooling::run_avg_pool2d_f32`]／
//! [`CudaPooling::run_adaptive_avg_pool2d_f32`]
//! へホスト側スライスを渡すだけで GPU 実行できる。
//!
//! **`ops.rs::CudaBackendOps` への配線（イシュー #1729・追従イシュー。
//! #1607 ツリー）**: イシュー #1729 実装時点（2026-09-15）では兄弟
//! イシュー #1728（`backend-cpu`。設計 doc §9 が指す共有基盤
//! `fandhe_ai_tensor_core::backend_ops::BackendOps::max_pool2d`／
//! `avg_pool2d`／`adaptive_avg_pool2d`・`Pool2dParams`・出力 shape
//! 関数）が `main` に未マージだったため、本モジュールは
//! `Pool2dParams` へ依存せずプリミティブ引数（`[usize; 2]`・`bool`）
//! で shape・パラメータを受け取り、**自己完結**で検査・出力 shape
//! 導出を行う設計（`pool_out_len`／`validate_*` 関数群。設計 doc §3／
//! §4 の式をクレート内へ複製）を維持したまま、追従イシューで
//! `ops.rs::CudaBackendOps::max_pool2d`／`avg_pool2d`／
//! `adaptive_avg_pool2d`（`Pool2dParams` を受け取り [`pool2d_out_shape`]
//! 等で shape を再検査してから本モジュールの `run_*` へ委譲する
//! `im2col.rs` と同じ二重検査方針）・`context_cache::cached_pooling`
//! を追加した。本モジュール自体は `Pool2dParams` に非依存のまま
//! （`ops.rs` 側が `Pool2dParams` の getter で分解してから渡す）。
//!
//! [`pool2d_out_shape`]: fandhe_ai_tensor_core::pool2d_out_shape

use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg,
};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::gather_scatter::{CudaGatherScatter, ScatterDeviceShape, validate_scatter_dims};
use crate::kernels_pooling::{self, POOLING_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut, readback};
use crate::nvrtc::compile_ptx;
use fandhe_ai_tensor_core::{ScatterReduce, ShapeError};

/// 索引の表現可能範囲検査（`H·W <= i32::MAX`。`BackendOps::
/// max_pool2d` の索引は `Tensor<i32>` のため。イシュー #2297）。
/// [`validate_index_domain`] は同じ条件を `CudaError::
/// PoolingSizeLimitExceeded` へ写像し `ops.rs::map_pooling_error` 経由
/// で `BackendError::Unsupported`（ホストフォールバック向け）へ落とす
/// のに対し、本関数は `backend-cpu::pooling::check_max_index_range`・
/// tape 経路（`Var::max_pool2d`）と同じ `ShapeError`（`ElementCountOverflow`／
/// `IndexRangeOverflow`）をそのまま返す。`ops.rs::max_pool2d` が
/// `pool2d_out_shape` の直後・出力が空（`out_shape.contains(&0)`）
/// かどうかの早期 return より前で呼ぶことで、空バッチ（`N=0`）でも
/// `H·W` が `i32::MAX` を超える契約違反を見逃さない（`out_shape` の
/// 積は `N=0` のとき `0` になり `pool2d_out_shape` の
/// `checked_numel_for` では検出できないため。`crate::pooling`
/// モジュール doc・`docs/pooling-ops-design.md` §17 参照）。
/// `validate_index_domain`（カーネル API 層）はそのまま残し多層防御
/// とする。本クレートは `backend-cpu` へ依存しないため単一情報源に
/// できず、同一ロジックを意図的に複製する
/// （`.claude/rules/delegation-impl.md` のクレート境界に従う）。
pub(crate) fn check_max_index_range(h: usize, w: usize) -> Result<(), ShapeError> {
    let hw = h.checked_mul(w).ok_or(ShapeError::ElementCountOverflow)?;
    if hw > i32::MAX as usize {
        return Err(ShapeError::IndexRangeOverflow { index: hw });
    }
    Ok(())
}

/// `value` が `i32::MAX` に収まることを検証する（カーネル引数 `int` は
/// C の 32bit 符号付き整数のため。`im2col.rs::validate_i32_bound` と
/// 同じ理由の複製——モジュールごとに専用の検証関数を持つ既存方針を
/// 踏襲する）。
fn validate_i32_bound(value: usize, name: &str) -> Result<i32, CudaError> {
    i32::try_from(value).map_err(|_| CudaError::PoolingSizeLimitExceeded {
        detail: format!("pooling dimension must fit in i32 (kernel argument type): {name}={value}"),
    })
}

/// shape の要素数積を `checked_mul` の畳み込みで検査する
/// （`im2col.rs::checked_numel` と同型の複製）。
fn checked_numel(shape: &[usize; 4]) -> Result<usize, CudaError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| CudaError::InvalidPoolingShape {
            detail: "checked_numel: element count overflow".to_string(),
        })
}

/// `docs/pooling-ops-design.md` §4 の `pool_out_len` を実装する。
/// 分子（`in + 2p − d(k−1) − 1`）が負の場合は floor 除算を行わず直ちに
/// 拒否する（設計 doc §4「実装契約」。Rust の符号付き整数 `/` は
/// ゼロ方向丸めのため、分子が負のまま素通しすると誤った出力長を
/// 返しうる）。全項を `usize` の `checked_*` 演算で連鎖する
/// （`tensor_core::ops_shape::conv_out_len` と同型。呼び出し元
/// `validate_and_shape` は本関数の呼び出し前に `validate_ge_one` で
/// `kernel`／`stride`／`dilation` が `>= 1` であることを保証するが、
/// `padding` は上限のみ検査され巨大な `usize` 値をそのまま受け取り
/// うるため、生の `i64` 演算〈本関数の旧実装〉では `2 * padding` や
/// `dilation * (kernel - 1)` が i64 乗算オーバーフローしうる。
/// `checked_mul`／`checked_add`／`checked_sub` の連鎖により、
/// オーバーフローは `usize` の桁あふれとして `None` に写像され
/// `InvalidPoolingShape` へ fail-closed で変換される）。
fn pool_out_len(
    in_len: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize, CudaError> {
    let overflow_err = || CudaError::InvalidPoolingShape {
        detail: format!(
            "pool_out_len: element count overflow (in={in_len}, kernel={kernel}, \
             stride={stride}, padding={padding}, dilation={dilation})"
        ),
    };

    let two_p = padding.checked_mul(2).ok_or_else(overflow_err)?;
    let in_plus_2p = in_len.checked_add(two_p).ok_or_else(overflow_err)?;
    // `validate_ge_one` により `kernel >= 1` が呼び出し前に保証されて
    // いるため `kernel - 1` は桁あふれしない。
    let k_minus_1 = kernel - 1;
    let dk = dilation.checked_mul(k_minus_1).ok_or_else(overflow_err)?;

    let numerator = match in_plus_2p.checked_sub(dk).and_then(|v| v.checked_sub(1)) {
        Some(numerator) => numerator,
        None => {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "pool_out_len: negative numerator (in={in_len}, kernel={kernel}, \
                     stride={stride}, padding={padding}, dilation={dilation})"
                ),
            });
        }
    };
    // `stride >= 1` は呼び出し前の `validate_ge_one` により保証済み。
    let out = numerator / stride + 1;
    if out < 1 {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!("pool_out_len: computed non-positive output length {out}"),
        });
    }
    Ok(out)
}

/// `kernel`／`stride`／`dilation` の各成分が `>= 1` であることを検査
/// する（設計 doc §3）。
fn validate_ge_one(name: &str, values: [usize; 2]) -> Result<(), CudaError> {
    if values[0] == 0 || values[1] == 0 {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!("{name} components must be >= 1: {values:?}"),
        });
    }
    Ok(())
}

/// `padding <= floor(kernel / 2)`（dilation に依存しない。設計 doc §3
/// の導出済み結論）を検査する。
fn validate_padding(kernel: [usize; 2], padding: [usize; 2]) -> Result<(), CudaError> {
    for i in 0..2 {
        let limit = kernel[i] / 2;
        if padding[i] > limit {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "padding[{i}]={} exceeds floor(kernel[{i}]/2)={limit}",
                    padding[i]
                ),
            });
        }
    }
    Ok(())
}

/// 空間軸（`H`／`W`）を `>= 1` に限定する（設計 doc §3。`N`／`C` は
/// 対象外）。
fn validate_spatial_nonzero(h_in: usize, w_in: usize) -> Result<(), CudaError> {
    if h_in == 0 || w_in == 0 {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!("spatial axes must be >= 1: h_in={h_in}, w_in={w_in}"),
        });
    }
    Ok(())
}

/// `dilation` による空窓（`kernel=2 かつ dilation > H`）を拒否する
/// （設計 doc §3「導出（証明のスケッチ）」）。
fn validate_no_dilation_empty_window(
    kernel: [usize; 2],
    dilation: [usize; 2],
    h_in: usize,
    w_in: usize,
) -> Result<(), CudaError> {
    if kernel[0] == 2 && dilation[0] > h_in {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!(
                "dilation[0]={} exceeds h_in={h_in} with kernel[0]=2 (empty window)",
                dilation[0]
            ),
        });
    }
    if kernel[1] == 2 && dilation[1] > w_in {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!(
                "dilation[1]={} exceeds w_in={w_in} with kernel[1]=2 (empty window)",
                dilation[1]
            ),
        });
    }
    Ok(())
}

/// `MaxPool2d`／`AvgPool2d` 共通の shape・パラメータ検査（設計 doc
/// §3・§4）。検査を通過した場合、出力 shape `[N, C, Hout, Wout]` を
/// 返す。`AvgPool` は呼び出し元が `dilation=[1,1]` を渡す契約
/// （設計 doc §3「Avg は `dilation=1` 固定」）。
fn validate_and_shape(
    in_shape: [usize; 4],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
) -> Result<[usize; 4], CudaError> {
    let [n, c, h_in, w_in] = in_shape;
    validate_ge_one("kernel", kernel)?;
    validate_ge_one("stride", stride)?;
    validate_ge_one("dilation", dilation)?;
    validate_padding(kernel, padding)?;
    validate_spatial_nonzero(h_in, w_in)?;
    validate_no_dilation_empty_window(kernel, dilation, h_in, w_in)?;
    let h_out = pool_out_len(h_in, kernel[0], stride[0], padding[0], dilation[0])?;
    let w_out = pool_out_len(w_in, kernel[1], stride[1], padding[1], dilation[1])?;
    Ok([n, c, h_out, w_out])
}

/// `AdaptiveAvgPool2d` の shape 検査（設計 doc §3「adaptive の
/// `output_size >= 1`」・空間軸ゼロ拒否）。
fn validate_and_shape_adaptive(
    in_shape: [usize; 4],
    output_size: [usize; 2],
) -> Result<[usize; 4], CudaError> {
    let [n, c, h_in, w_in] = in_shape;
    validate_spatial_nonzero(h_in, w_in)?;
    if output_size[0] == 0 || output_size[1] == 0 {
        return Err(CudaError::InvalidPoolingShape {
            detail: format!("adaptive output_size components must be >= 1: {output_size:?}"),
        });
    }
    Ok([n, c, output_size[0], output_size[1]])
}

/// MaxPool の索引値域が `Tensor<i32>` に収まること（`H * W <=
/// i32::MAX`。設計 doc §3「MaxPool の索引値域は `H・W ≤ i32::MAX`」）
/// を検査する。
fn validate_index_domain(h_in: usize, w_in: usize) -> Result<(), CudaError> {
    let hw = h_in
        .checked_mul(w_in)
        .ok_or_else(|| CudaError::PoolingSizeLimitExceeded {
            detail: format!("h_in*w_in overflow: h_in={h_in}, w_in={w_in}"),
        })?;
    validate_i32_bound(hw, "h_in*w_in")?;
    Ok(())
}

/// `MaxPool2d`／`AvgPool2d`／`AdaptiveAvgPool2d` の起動引数（[N, C,
/// H_in, W_in, H_out, W_out] と該当する kernel/stride/padding/dilation
/// 成分）を `i32` 範囲検査済みで保持する共通構造体（`im2col.rs::
/// LaunchShape` と同型）。
#[derive(Debug)]
struct LaunchShape {
    n_batch: i32,
    c: i32,
    h_in: i32,
    w_in: i32,
    h_out: i32,
    w_out: i32,
}

impl LaunchShape {
    fn derive(in_shape: [usize; 4], out_shape: [usize; 4]) -> Result<Self, CudaError> {
        let [n, c, h_in, w_in] = in_shape;
        let [_, _, h_out, w_out] = out_shape;
        Ok(Self {
            n_batch: validate_i32_bound(n, "n_batch")?,
            c: validate_i32_bound(c, "c")?,
            h_in: validate_i32_bound(h_in, "h_in")?,
            w_in: validate_i32_bound(w_in, "w_in")?,
            h_out: validate_i32_bound(h_out, "h_out")?,
            w_out: validate_i32_bound(w_out, "w_out")?,
        })
    }
}

/// [`CudaPooling::run_max_pool2d_f32`] の戻り値（値・索引・出力
/// shape）。clippy `type_complexity` 回避のための型エイリアス
/// （3 要素タプルの意味は関数 doc を参照）。
type MaxPool2dOutput = (Vec<f32>, Vec<i32>, [usize; 4]);

/// MaxPool2d の窓パラメータ `(kernel, stride, padding, dilation)`（各 `[h, w]`）。
pub(crate) type PoolWindow = ([usize; 2], [usize; 2], [usize; 2], [usize; 2]);

/// MaxPool2d カーネルへ渡す寸法・窓引数を `i32` 範囲検査済みで保持する（`LaunchShape` +
/// `[kh, kw, sh, sw, ph, pw, dh, dw]`）。ホスト経路・常駐経路の両方が起動前に必ず通す。
struct MaxPoolArgs {
    shape: LaunchShape,
    params: [i32; 8],
}

impl MaxPoolArgs {
    /// `validate_and_shape`・`validate_index_domain`・各 `i32` 検査を行い、出力 shape も返す。
    fn new(
        in_shape: [usize; 4],
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
    ) -> Result<(Self, [usize; 4]), CudaError> {
        let out_shape = validate_and_shape(in_shape, kernel, stride, padding, dilation)?;
        validate_index_domain(in_shape[2], in_shape[3])?;
        let shape = LaunchShape::derive(in_shape, out_shape)?;
        let params = [
            validate_i32_bound(kernel[0], "kh")?,
            validate_i32_bound(kernel[1], "kw")?,
            validate_i32_bound(stride[0], "sh")?,
            validate_i32_bound(stride[1], "sw")?,
            validate_i32_bound(padding[0], "ph")?,
            validate_i32_bound(padding[1], "pw")?,
            validate_i32_bound(dilation[0], "dh")?,
            validate_i32_bound(dilation[1], "dw")?,
        ];
        Ok((Self { shape, params }, out_shape))
    }
}

/// 退避した scratch を「同期点の後にだけ」解放するためのキュー（承認条件 5(g)。純粋な
/// 状態機械で GPU なしにテストできる）。`release_if(true)` は、退避時に積んだ全ての
/// 起動が完了したと確認できたときだけ呼ぶ。
struct RetireQueue<T> {
    items: Vec<T>,
}

impl<T> RetireQueue<T> {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    fn retire(&mut self, item: T) {
        self.items.push(item);
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn release_if(&mut self, completed: bool) {
        if completed {
            self.items.clear();
        }
    }
}

/// 退避対象（形状配列は内部の `CudaSlice<i32>` ごと退避する）。
enum Retired {
    F32(#[allow(dead_code)] CudaSlice<f32>),
    I32(#[allow(dead_code)] CudaSlice<i32>),
}

/// 準備済み形状配列の上限。形状配列は 1 件 12 要素程度の `i32` で小さい。**追い出しはしない**
/// （追い出すと後続 step で再転送が起きるため）。溢れたら準備を型付きエラーで拒否する。
const SHAPE_CACHE_CAPACITY: usize = 256;

/// 常駐 MaxPool2d の scratch（イシュー #4504。承認条件 5(g)）。
///
/// すべて grow-only で offset 0 から使う。拡張で外した旧領域・追い出した形状配列は
/// [`RetireQueue`] へ退避し、退避直後に記録した fence（`CudaEvent`）が完了したとき
/// だけ解放する（旧領域を読む起動が積まれている間に解放しない）。fence を記録できない
/// ときは `synchronize` に成功した場合だけ解放し、同期も失敗なら保持し続ける。
struct PoolDeviceWorkspace {
    idx: Option<CudaSlice<i32>>,
    val: Option<CudaSlice<f32>>,
    zeros: Option<CudaSlice<f32>>,
    /// キー `(N·C, H·W, Hout·Wout)`。学習 step の外で
    /// [`CudaPooling::prepare_max_pool2d_backward_shape`] が追加する。追い出さない。
    shapes: Vec<((usize, usize, usize), ScatterDeviceShape)>,
    retired: RetireQueue<Retired>,
    fence: Option<CudaEvent>,
    /// 今回の呼び出しで新たに退避したか（fence の再記録が要る）。`finish_retire` に
    /// 到達せず true のまま次の `begin_call` を迎えた場合は、既存 fence を stale とみなす。
    retired_this_call: bool,
}

impl Default for PoolDeviceWorkspace {
    fn default() -> Self {
        Self {
            idx: None,
            val: None,
            zeros: None,
            shapes: Vec::new(),
            retired: RetireQueue::new(),
            fence: None,
            retired_this_call: false,
        }
    }
}

fn ws_missing(what: &str) -> CudaError {
    CudaError::ContextCacheUnavailable {
        detail: format!("max_pool2d workspace buffer missing after ensure: {what}"),
    }
}

impl PoolDeviceWorkspace {
    /// 呼び出しの冒頭: 前回までに退避した領域が、fence の完了（または同期の成功）を確認できれば解放する。
    fn begin_call(&mut self, stream: &Arc<CudaStream>) {
        // 前回の呼び出しが ensure_* の途中エラーで finish_retire に到達しなかった場合
        // （retired_this_call が true のまま）、既存 fence は新たに退避した領域を覆わない。
        // 古い fence を信用せず破棄し、同期に成功したときだけ解放する。
        let fence_stale = self.retired_this_call;
        self.retired_this_call = false;
        if self.retired.len() == 0 {
            self.fence = None;
            return;
        }
        if fence_stale {
            self.fence = None;
        }
        let completed = match self.fence.as_ref() {
            Some(f) => f.is_complete(),
            // fence を記録できなかった・信用できない退避分は、同期に成功したときだけ解放する。
            None => stream.synchronize().is_ok(),
        };
        self.retired.release_if(completed);
        if completed {
            self.fence = None;
        }
    }

    /// 今回の呼び出しで退避した領域があれば、起動を積む前に fence を記録する。
    fn finish_retire(&mut self, stream: &Arc<CudaStream>) {
        if !self.retired_this_call || self.retired.len() == 0 {
            return;
        }
        // 以降の fence はこの退避分を覆う（stale ではない）。
        self.retired_this_call = false;
        match stream.record_event(None) {
            Ok(ev) => self.fence = Some(ev),
            Err(_) => {
                // fence を記録できない: 同期に成功したときだけ解放する。失敗なら保持する。
                self.fence = None;
                let ok = stream.synchronize().is_ok();
                self.retired.release_if(ok);
            }
        }
    }

    fn ensure_idx(&mut self, stream: &Arc<CudaStream>, n: usize) -> Result<(), CudaError> {
        if self.idx.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = stream.alloc_zeros::<i32>(n)?;
        if let Some(old) = self.idx.replace(fresh) {
            self.retired.retire(Retired::I32(old));
            self.retired_this_call = true;
        }
        Ok(())
    }

    fn ensure_val(&mut self, stream: &Arc<CudaStream>, n: usize) -> Result<(), CudaError> {
        if self.val.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = stream.alloc_zeros::<f32>(n)?;
        if let Some(old) = self.val.replace(fresh) {
            self.retired.retire(Retired::F32(old));
            self.retired_this_call = true;
        }
        Ok(())
    }

    fn ensure_zeros(&mut self, stream: &Arc<CudaStream>, n: usize) -> Result<(), CudaError> {
        if self.zeros.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = stream.alloc_zeros::<f32>(n)?;
        if let Some(old) = self.zeros.replace(fresh) {
            self.retired.retire(Retired::F32(old));
            self.retired_this_call = true;
        }
        Ok(())
    }

    /// `key` の形状配列を準備する（学習 step の外で呼ぶ。未準備のときだけ H2D 1 回。冪等）。
    /// 上限に達したら追い出さず型付きエラーで拒否する（H2D が後続 step に漏れない構造）。
    fn prepare_shape(
        &mut self,
        gs: &CudaGatherScatter,
        key: (usize, usize, usize),
        in_shape: &[usize],
        index_shape: &[usize],
    ) -> Result<(), CudaError> {
        if self.shapes.iter().any(|(k, _)| *k == key) {
            return Ok(());
        }
        if self.shapes.len() >= SHAPE_CACHE_CAPACITY {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "max_pool2d backward: prepared shape capacity ({SHAPE_CACHE_CAPACITY}) exceeded"
                ),
            });
        }
        let shape = gs.upload_scatter_shape(in_shape, index_shape)?;
        self.shapes.push((key, shape));
        Ok(())
    }

    /// `key` の準備済み形状配列の添字。未準備なら **転送せず**型付きエラー（step 中の H2D を作らない）。
    fn find_prepared_shape(&self, key: (usize, usize, usize)) -> Result<usize, CudaError> {
        self.shapes
            .iter()
            .position(|(k, _)| *k == key)
            .ok_or_else(|| CudaError::InvalidPoolingShape {
                detail: format!(
                    "max_pool2d backward: shape {key:?} was not prepared before the step \
                     (call BackendOps::prepare_max_pool2d_device outside the step)"
                ),
            })
    }
}
/// `max_pool2d_f32`／`avg_pool2d_f32`／`adaptive_avg_pool2d_f32`
/// カーネルのコンパイル済みハンドルを保持する。
pub struct CudaPooling {
    stream: Arc<CudaStream>,
    /// `im2col.rs::CudaIm2col::ordinal` と同じ役割（[`Self::
    /// with_driver_call`] が `context_cache::with_driver_call` を呼ぶ
    /// 際のキー）。
    ordinal: usize,
    max_pool2d_f32: CudaFunction,
    avg_pool2d_f32: CudaFunction,
    adaptive_avg_pool2d_f32: CudaFunction,
    /// 常駐チェーン（MaxPool2d forward／backward）の scratch（イシュー #4504）。
    ws: Mutex<PoolDeviceWorkspace>,
}

impl CudaPooling {
    /// `device` 上で 3 カーネルを NVRTC コンパイルし保持するハンドルを
    /// 構築する（`im2col.rs::CudaIm2col::new` と同一手順）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();

        macro_rules! compile_and_load {
            ($src:expr, $name:literal) => {{
                let ptx = compile_ptx($src, arch)?;
                device.context().load_module(ptx)?.load_function($name)?
            }};
        }

        let max_pool2d_f32 = compile_and_load!(kernels_pooling::MAX_POOL2D_F32, "max_pool2d_f32");
        let avg_pool2d_f32 = compile_and_load!(kernels_pooling::AVG_POOL2D_F32, "avg_pool2d_f32");
        let adaptive_avg_pool2d_f32 = compile_and_load!(
            kernels_pooling::ADAPTIVE_AVG_POOL2D_F32,
            "adaptive_avg_pool2d_f32"
        );

        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            max_pool2d_f32,
            avg_pool2d_f32,
            adaptive_avg_pool2d_f32,
            ws: Mutex::new(PoolDeviceWorkspace::default()),
        })
    }

    /// `CudaPooling` の driver 呼び出しを CUDA Graph capture 排他へ
    /// 参加させる共通ヘルパー（`im2col.rs::CudaIm2col::
    /// with_driver_call` と同じ設計）。
    fn with_driver_call<T>(
        &self,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        context_cache::with_driver_call(self.ordinal, f)
    }

    /// MaxPool2d（設計 doc §5・§6。索引は (n, c) 平面内の flat 添字
    /// `h * w_in + w`）。`in_shape: [N, Cin, H, W]`。戻り値は
    /// `(values, indices, out_shape)`。
    ///
    /// `out_shape` の要素数が 0 の場合（`N=0`／`C=0`。空間軸ゼロは
    /// `validate_and_shape` が事前に拒否する）、`input` を読む必要が
    /// 一切ないため空 `Vec` を早期に返す（`im2col.rs::
    /// run_im2col_f32` と同じ理由）。
    pub fn run_max_pool2d_f32(
        &self,
        input: &[f32],
        in_shape: [usize; 4],
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
    ) -> Result<MaxPool2dOutput, CudaError> {
        let out_shape = validate_and_shape(in_shape, kernel, stride, padding, dilation)?;
        validate_index_domain(in_shape[2], in_shape[3])?;

        let numel_out = checked_numel(&out_shape)?;
        if numel_out == 0 {
            return Ok((Vec::new(), Vec::new(), out_shape));
        }

        let numel_in = checked_numel(&in_shape)?;
        if input.len() != numel_in {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "max_pool2d: input.len()={} does not match in numel={numel_in}",
                    input.len()
                ),
            });
        }

        // 引数検査は `launch_max_pool2d_f32_into` が（ホスト経路・常駐経路共通で）再実行する。
        self.with_driver_call(|| {
            let in_dev = self.stream.clone_htod(input)?;
            let mut out_dev = self.stream.alloc_zeros::<f32>(numel_out)?;
            let mut idx_dev = self.stream.alloc_zeros::<i32>(numel_out)?;
            self.launch_max_pool2d_f32_into(
                &CudaArg::Slice(&in_dev),
                &mut CudaArgMut::SliceMut(&mut out_dev),
                &mut idx_dev.as_view_mut(),
                in_shape,
                (kernel, stride, padding, dilation),
            )?;
            let values = readback::<f32, _>(&self.stream, &out_dev)?;
            let indices = readback::<i32, _>(&self.stream, &idx_dev)?;
            Ok((values, indices, out_shape))
        })
    }

    /// MaxPool2d のカーネル起動だけを行う（H2D・D2H・同期なし。イシュー #4504。承認済み移設
    /// CU-9: `run_max_pool2d_f32` の unsafe ブロックを本関数へ移しただけで、到達カーネル
    /// `max_pool2d_f32`・引数列は不変）。host 経路（`run_max_pool2d_f32`）と常駐経路
    /// （[`Self::launch_max_pool2d_forward`]／[`Self::launch_max_pool2d_backward`]）が共有する。
    ///
    /// 呼び出し側は `CudaFunction`・起動 config を渡せない。起動前に `validate_and_shape`・
    /// `validate_index_domain` を再実行し、`input.len() == numel_in`・`out.len() == idx_out.len()
    /// == numel_out` を等値で検査する（承認条件 4）。出力が空（N=0／C=0）なら何も起動せず Ok。
    /// `input` と `out` は別バッファでなければならない（カーネルの `__restrict__`）。
    ///
    /// 別バッファの根拠（#4563）: カーネルの `__restrict__` が要る「入力と出力が別の確保」は、実行時の
    /// ポインタ比較ではなく静的に保証する（`device_ptr` は multi-stream mode でストリーム待ち・イベント記録を
    /// 伴い「待ちなし」契約を崩すため）。`&`（入力）と `&mut`（出力）の同時借用（借用規則）と、呼び出し元の
    /// 確保方式（新規確保・ワークスペースの別スロット・`with_view_mut_pair` の `split_at_mut`）が根拠で、
    /// 破れる経路は unsafe の `upgrade_device_ptr` だけ。新しい呼び出し元を足すときは別バッファであることを
    /// 確かめる（呼び出し元の表は監査記録 §23）。
    pub(crate) fn launch_max_pool2d_f32_into(
        &self,
        input: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        idx_out: &mut CudaViewMut<'_, i32>,
        in_shape: [usize; 4],
        (kernel, stride, padding, dilation): PoolWindow,
    ) -> Result<(), CudaError> {
        let (args, out_shape) = MaxPoolArgs::new(in_shape, kernel, stride, padding, dilation)?;
        let numel_out = checked_numel(&out_shape)?;
        if numel_out == 0 {
            return Ok(());
        }
        let numel_in = checked_numel(&in_shape)?;
        if input.len() != numel_in || out.len() != numel_out || idx_out.len() != numel_out {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "max_pool2d: buffer lengths (input={}, out={}, idx={}) do not match \
                     (in numel={numel_in}, out numel={numel_out})",
                    input.len(),
                    out.len(),
                    idx_out.len()
                ),
            });
        }
        let cfg = LaunchConfig {
            grid_dim: ((numel_out as u32).div_ceil(POOLING_BLOCK_DIM), 1, 1),
            block_dim: (POOLING_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        let shape = &args.shape;
        let [kh, kw, sh, sw, ph, pw, dh, dw] = args.params;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;
        // SAFETY: 承認済み移設 CU-9（`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md`）。
        // `input` は `numel_in` 要素、`out`／`idx_out` は `numel_out` 要素であることを上で等値検査済み。
        // カーネルは `idx < numel`（REQ-8）を維持したまま各出力要素を 1 回だけ書き、`in` への読み出し
        // 添字はカーネル内で `0 <= h < h_in`・`0 <= w < w_in` を検査してから計算する
        // （`kernels_pooling.rs::MAX_POOL2D_F32`）。寸法・窓の引数は `MaxPoolArgs::new` が
        // `i32` 範囲検査済み。呼び出し側は関数・起動 config を差し替えられない。
        unsafe {
            let mut builder = self.stream.launch_builder(&self.max_pool2d_f32);
            input.push(&mut builder);
            out.push(&mut builder);
            builder
                .arg(idx_out)
                .arg(&shape.n_batch)
                .arg(&shape.c)
                .arg(&shape.h_in)
                .arg(&shape.w_in)
                .arg(&shape.h_out)
                .arg(&shape.w_out)
                .arg(&kh)
                .arg(&kw)
                .arg(&sh)
                .arg(&sw)
                .arg(&ph)
                .arg(&pw)
                .arg(&dh)
                .arg(&dw)
                .arg(&numel_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// 常駐チェーンの MaxPool2d forward（イシュー #4504）。CU-9 を、捨てる索引 scratch
    /// と出力 `out` で起動するだけ（H2D・D2H・同期なし）。CUDA Graph capture 中は拒否する。
    pub(crate) fn launch_max_pool2d_forward(
        &self,
        input: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        in_shape: [usize; 4],
        params: PoolWindow,
    ) -> Result<(), CudaError> {
        let (kernel, stride, padding, dilation) = params;
        let (_, out_shape) = MaxPoolArgs::new(in_shape, kernel, stride, padding, dilation)?;
        let numel_out = checked_numel(&out_shape)?;
        if numel_out == 0 {
            return Ok(());
        }
        self.reject_during_capture()?;
        let mut guard = self.lock_ws()?;
        let ws = &mut *guard;
        ws.begin_call(&self.stream);
        ws.ensure_idx(&self.stream, numel_out)?;
        ws.finish_retire(&self.stream);
        let Some(idx) = ws.idx.as_mut() else {
            return Err(ws_missing("idx"));
        };
        let mut idx_view = idx.slice_mut(0..numel_out);
        self.launch_max_pool2d_f32_into(input, out, &mut idx_view, in_shape, params)
    }

    /// 常駐チェーンの MaxPool2d backward（イシュー #4504）。入力 `input` から勝者の索引を
    /// 再計算し（CU-9。値と索引は scratch へ。値は捨てる）、ゼロ領域へ `g` を scatter-add
    /// して dX を作る（CU-7。`input` = ゼロ scratch、`out` = `dx`）。Tape の VJP
    /// （`[N·C, H·W]` 上の `scatter(Add)`）と同じカーネル・同じ index 順を使うため
    /// 同一デバイスで bit 一致する。H2D・D2H・同期なし（形状配列は step の外で
    /// [`Self::prepare_max_pool2d_backward_shape`] が準備済みでなければならず、未準備なら転送せず型付きエラー）。
    ///
    /// 検査・確保（両段の検証、scratch の確保・拡張、形状配列の用意）はすべて最初の起動より前に済ませる。
    /// scratch を保持するロックは起動を積み終えるまで保持する（idx の書き込みと読み出しの間に他スレッドの
    /// 書き込みが割り込まないようにするため。同一ストリームの FIFO が前提）。
    pub(crate) fn launch_max_pool2d_backward(
        &self,
        gs: &CudaGatherScatter,
        (input, g): (&CudaArg<'_>, &CudaArg<'_>),
        dx: &mut CudaArgMut<'_>,
        in_shape: [usize; 4],
        params: PoolWindow,
    ) -> Result<(), CudaError> {
        let (kernel, stride, padding, dilation) = params;
        let (_, out_shape) = MaxPoolArgs::new(in_shape, kernel, stride, padding, dilation)?;
        let numel_out = checked_numel(&out_shape)?;
        let numel_in = checked_numel(&in_shape)?;
        if numel_out == 0 {
            return Ok(());
        }
        if input.len() != numel_in || g.len() != numel_out || dx.len() != numel_in {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "max_pool2d backward: buffer lengths (input={}, g={}, dx={}) do not match \
                     (in numel={numel_in}, out numel={numel_out})",
                    input.len(),
                    g.len(),
                    dx.len()
                ),
            });
        }
        // CU-7 側の形状（`[N·C, H·W]` ← `[N·C, Hout·Wout]`、dim = 1）を最初の起動より前に検査する。
        // 各積は `numel_in`／`numel_out` の部分積で、上の `checked_numel` が overflow を除外済み。
        let nc = in_shape[0] * in_shape[1];
        let hw = in_shape[2] * in_shape[3];
        let how = out_shape[2] * out_shape[3];
        let scatter_in = [nc, hw];
        let scatter_index = [nc, how];
        validate_scatter_dims(&scatter_in, &scatter_index, 1).map_err(|e| match e {
            CudaError::InvalidGatherScatterShape { detail } => {
                CudaError::InvalidPoolingShape { detail }
            }
            other => other,
        })?;
        validate_i32_bound(numel_in, "numel_in")?;
        self.reject_during_capture()?;

        let mut guard = self.lock_ws()?;
        let ws = &mut *guard;
        // 形状配列は準備済みでなければならない（未準備なら転送せず、最初の確保・起動より前に拒否）。
        let shape_pos = ws.find_prepared_shape((nc, hw, how))?;
        ws.begin_call(&self.stream);
        ws.ensure_idx(&self.stream, numel_out)?;
        ws.ensure_val(&self.stream, numel_out)?;
        ws.ensure_zeros(&self.stream, numel_in)?;
        ws.finish_retire(&self.stream);

        let PoolDeviceWorkspace {
            idx,
            val,
            zeros,
            shapes,
            ..
        } = ws;
        let (Some(idx), Some(val), Some(zeros)) = (idx.as_mut(), val.as_mut(), zeros.as_mut())
        else {
            return Err(ws_missing("idx/val/zeros"));
        };
        {
            let mut val_arg = CudaArgMut::View(val.slice_mut(0..numel_out));
            let mut idx_view = idx.slice_mut(0..numel_out);
            self.launch_max_pool2d_f32_into(input, &mut val_arg, &mut idx_view, in_shape, params)?;
        }
        {
            // 毎回使う範囲を memset（H2D ではない）。scatter の `input` は読み取り専用で、
            // どのカーネルもこの領域へ書かないが、縦深防御として毎回ゼロにする。
            let mut z = zeros.slice_mut(0..numel_in);
            self.stream.memset_zeros(&mut z)?;
        }
        let zero_arg = CudaArg::View(zeros.slice(0..numel_in));
        let idx_view: CudaView<'_, i32> = idx.slice(0..numel_out);
        let shape = &shapes[shape_pos].1;
        gs.launch_scatter_f32_into(
            &zero_arg,
            &idx_view,
            g,
            dx,
            shape,
            (&scatter_in, &scatter_index),
            1,
            ScatterReduce::Add,
        )
    }

    /// 常駐 MaxPool2d backward の形状配列を、学習 step の外で用意する（イシュー #4504。冪等。
    /// 未準備のときだけ H2D 1 回）。`launch_max_pool2d_backward` は準備済みの形状しか使わず、
    /// 未準備なら転送せず型付きエラーを返す。capture 中は拒否する。
    pub(crate) fn prepare_max_pool2d_backward_shape(
        &self,
        gs: &CudaGatherScatter,
        in_shape: [usize; 4],
        params: PoolWindow,
    ) -> Result<(), CudaError> {
        let (kernel, stride, padding, dilation) = params;
        let (_, out_shape) = MaxPoolArgs::new(in_shape, kernel, stride, padding, dilation)?;
        let numel_out = checked_numel(&out_shape)?;
        let numel_in = checked_numel(&in_shape)?;
        if numel_out == 0 || numel_in == 0 {
            return Ok(());
        }
        let nc = in_shape[0] * in_shape[1];
        let hw = in_shape[2] * in_shape[3];
        let how = out_shape[2] * out_shape[3];
        let scatter_in = [nc, hw];
        let scatter_index = [nc, how];
        validate_scatter_dims(&scatter_in, &scatter_index, 1).map_err(|e| match e {
            CudaError::InvalidGatherScatterShape { detail } => {
                CudaError::InvalidPoolingShape { detail }
            }
            other => other,
        })?;
        validate_i32_bound(numel_in, "numel_in")?;
        self.reject_during_capture()?;
        let mut guard = self.lock_ws()?;
        guard.prepare_shape(gs, (nc, hw, how), &scatter_in, &scatter_index)
    }

    fn reject_during_capture(&self) -> Result<(), CudaError> {
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "max_pool2d resident launch is not supported during CUDA Graph capture \
                         (scratch workspace and shape upload must not be baked into a graph)"
                    .to_string(),
            });
        }
        Ok(())
    }

    fn lock_ws(&self) -> Result<std::sync::MutexGuard<'_, PoolDeviceWorkspace>, CudaError> {
        self.ws
            .lock()
            .map_err(|_| CudaError::ContextCacheUnavailable {
                detail: "CudaPooling workspace mutex poisoned".to_string(),
            })
    }

    /// AvgPool2d（設計 doc §7。`dilation` は常に `[1, 1]`）。
    /// `in_shape: [N, Cin, H, W]`。戻り値は `(values, out_shape)`。
    pub fn run_avg_pool2d_f32(
        &self,
        input: &[f32],
        in_shape: [usize; 4],
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
    ) -> Result<(Vec<f32>, [usize; 4]), CudaError> {
        let out_shape = validate_and_shape(in_shape, kernel, stride, padding, [1, 1])?;

        let numel_out = checked_numel(&out_shape)?;
        if numel_out == 0 {
            return Ok((Vec::new(), out_shape));
        }

        let numel_in = checked_numel(&in_shape)?;
        if input.len() != numel_in {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "avg_pool2d: input.len()={} does not match in numel={numel_in}",
                    input.len()
                ),
            });
        }

        let shape = LaunchShape::derive(in_shape, out_shape)?;
        let kh = validate_i32_bound(kernel[0], "kh")?;
        let kw = validate_i32_bound(kernel[1], "kw")?;
        let sh = validate_i32_bound(stride[0], "sh")?;
        let sw = validate_i32_bound(stride[1], "sw")?;
        let ph = validate_i32_bound(padding[0], "ph")?;
        let pw = validate_i32_bound(padding[1], "pw")?;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;
        let count_include_pad_i: i32 = i32::from(count_include_pad);

        self.with_driver_call(|| {
            let in_dev = self.stream.clone_htod(input)?;
            let mut out_dev = self.stream.alloc_zeros::<f32>(numel_out)?;

            let cfg = LaunchConfig {
                grid_dim: ((numel_out as u32).div_ceil(POOLING_BLOCK_DIM), 1, 1),
                block_dim: (POOLING_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `in_dev` は `numel_in` 要素の H2D 済みバッファ・
            // `out_dev` は `numel_out` 要素確保済み。カーネルは
            // `idx < numel`（REQ-8）を維持し、`in` への読み出しは
            // `0 <= h < h_in`・`0 <= w < w_in` を検査してから行う
            // （`kernels_pooling.rs::AVG_POOL2D_F32` 参照）。
            unsafe {
                self.stream
                    .launch_builder(&self.avg_pool2d_f32)
                    .arg(&in_dev)
                    .arg(&mut out_dev)
                    .arg(&shape.n_batch)
                    .arg(&shape.c)
                    .arg(&shape.h_in)
                    .arg(&shape.w_in)
                    .arg(&shape.h_out)
                    .arg(&shape.w_out)
                    .arg(&kh)
                    .arg(&kw)
                    .arg(&sh)
                    .arg(&sw)
                    .arg(&ph)
                    .arg(&pw)
                    .arg(&count_include_pad_i)
                    .arg(&numel_i)
                    .launch(cfg)?;
            }
            let values = readback::<f32, _>(&self.stream, &out_dev)?;
            Ok((values, out_shape))
        })
    }

    /// AdaptiveAvgPool2d（設計 doc §4／§7。padding は存在しない）。
    /// `in_shape: [N, Cin, H, W]`。戻り値は `(values, out_shape)`。
    pub fn run_adaptive_avg_pool2d_f32(
        &self,
        input: &[f32],
        in_shape: [usize; 4],
        output_size: [usize; 2],
    ) -> Result<(Vec<f32>, [usize; 4]), CudaError> {
        let out_shape = validate_and_shape_adaptive(in_shape, output_size)?;

        let numel_out = checked_numel(&out_shape)?;
        if numel_out == 0 {
            return Ok((Vec::new(), out_shape));
        }

        let numel_in = checked_numel(&in_shape)?;
        if input.len() != numel_in {
            return Err(CudaError::InvalidPoolingShape {
                detail: format!(
                    "adaptive_avg_pool2d: input.len()={} does not match in numel={numel_in}",
                    input.len()
                ),
            });
        }

        let shape = LaunchShape::derive(in_shape, out_shape)?;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;

        self.with_driver_call(|| {
            let in_dev = self.stream.clone_htod(input)?;
            let mut out_dev = self.stream.alloc_zeros::<f32>(numel_out)?;

            let cfg = LaunchConfig {
                grid_dim: ((numel_out as u32).div_ceil(POOLING_BLOCK_DIM), 1, 1),
                block_dim: (POOLING_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `in_dev` は `numel_in` 要素の H2D 済みバッファ・
            // `out_dev` は `numel_out` 要素確保済み。カーネルは
            // `idx < numel`（REQ-8）を維持し、`in` への読み出しは
            // 窓 `[h_start, h_end) x [w_start, w_end)` が常に
            // `[0, h_in) x [0, w_in)` の部分集合であること（`§4` の
            // 窓式の性質）を根拠に境界内に収まる
            // （`kernels_pooling.rs::ADAPTIVE_AVG_POOL2D_F32` 参照）。
            unsafe {
                self.stream
                    .launch_builder(&self.adaptive_avg_pool2d_f32)
                    .arg(&in_dev)
                    .arg(&mut out_dev)
                    .arg(&shape.n_batch)
                    .arg(&shape.c)
                    .arg(&shape.h_in)
                    .arg(&shape.w_in)
                    .arg(&shape.h_out)
                    .arg(&shape.w_out)
                    .arg(&numel_i)
                    .launch(cfg)?;
            }
            let values = readback::<f32, _>(&self.stream, &out_dev)?;
            Ok((values, out_shape))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 退避した scratch は、完了を確認できたときだけ解放する（承認条件 5(g)）。
    #[test]
    fn retire_queue_releases_only_when_completed() {
        let mut q = RetireQueue::new();
        q.retire(1u32);
        q.retire(2u32);
        q.release_if(false);
        assert_eq!(q.len(), 2, "未完了なら保持し続ける");
        q.release_if(true);
        assert_eq!(q.len(), 0);
    }

    /// `MaxPoolArgs::new` は検査をすべて通してから出力 shape を返す（起動前検査の共有点）。
    #[test]
    fn max_pool_args_validates_shapes_and_limits() {
        let ok = MaxPoolArgs::new([2, 3, 8, 8], [2, 2], [2, 2], [0, 0], [1, 1]);
        assert_eq!(ok.expect("valid").1, [2, 3, 4, 4]);
        assert!(MaxPoolArgs::new([1, 1, 4, 4], [0, 2], [1, 1], [0, 0], [1, 1]).is_err());
        // H·W が i32 を超える索引値域は PoolingSizeLimitExceeded。
        let err = MaxPoolArgs::new([1, 1, 1 << 16, 1 << 16], [2, 2], [2, 2], [0, 0], [1, 1])
            .err()
            .expect("index domain");
        assert!(matches!(err, CudaError::PoolingSizeLimitExceeded { .. }));
    }

    #[test]
    fn validate_i32_bound_rejects_exceeding_i32_max() {
        let err = validate_i32_bound(i32::MAX as usize + 1, "h_in").unwrap_err();
        assert!(matches!(err, CudaError::PoolingSizeLimitExceeded { .. }));
    }

    #[test]
    fn validate_i32_bound_accepts_i32_max() {
        assert!(validate_i32_bound(i32::MAX as usize, "h_in").is_ok());
    }

    #[test]
    fn checked_numel_rejects_overflow() {
        let err = checked_numel(&[usize::MAX, 2, 1, 1]).unwrap_err();
        assert!(matches!(err, CudaError::InvalidPoolingShape { .. }));
    }

    #[test]
    fn checked_numel_computes_product() {
        assert_eq!(checked_numel(&[1, 2, 3, 4]).unwrap(), 24);
    }

    #[test]
    fn check_max_index_range_accepts_i32_max() {
        // `H*W == i32::MAX` ちょうどは境界内。
        assert!(check_max_index_range(1, i32::MAX as usize).is_ok());
    }

    #[test]
    fn check_max_index_range_rejects_i32_max_plus_one() {
        let err = check_max_index_range(1, i32::MAX as usize + 1).unwrap_err();
        assert!(matches!(err, ShapeError::IndexRangeOverflow { .. }));
    }

    #[test]
    fn check_max_index_range_rejects_element_count_overflow() {
        // `h*w` 自体が `usize` の乗算で overflow するケース
        // （`i32::MAX` 超過とは別のエラー variant で拒否する）。
        let err = check_max_index_range(usize::MAX, 2).unwrap_err();
        assert!(matches!(err, ShapeError::ElementCountOverflow));
    }

    /// 設計 doc §13 の境界例: `kernel=2, dilation=1, padding=1`
    /// （許可）／`padding=2`（拒否）。
    #[test]
    fn padding_boundary_kernel2_dilation1() {
        assert!(validate_padding([2, 2], [1, 1]).is_ok());
        assert!(validate_padding([2, 2], [2, 2]).is_err());
    }

    /// 設計 doc §13 の境界例: `kernel=3, dilation=2, padding=1`
    /// （許可）／`padding=2`（拒否。`effective_kernel_size` のみの
    /// 検査だけでは許可されてしまう反例）。
    #[test]
    fn padding_boundary_kernel3_dilation2() {
        // padding は dilation に依存しないため kernel のみで決まる。
        assert!(validate_padding([3, 3], [1, 1]).is_ok());
        assert!(validate_padding([3, 3], [2, 2]).is_err());
    }

    /// 設計 doc §4 の負分子拒否: `in=1, k=2, s=2, p=0, d=1` は
    /// `ShapeError` 相当（ゼロ方向丸めで誤った出力長 1 を返さない）。
    #[test]
    fn pool_out_len_rejects_negative_numerator() {
        let err = pool_out_len(1, 2, 2, 0, 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidPoolingShape { .. }));
    }

    #[test]
    fn pool_out_len_computes_expected_value() {
        // in=9, k=3, s=2, p=1, d=2 -> floor((9+2-2*2-1)/2)+1 = floor(6/2)+1=4.
        assert_eq!(pool_out_len(9, 3, 2, 1, 2).unwrap(), 4);
    }

    /// Review 指摘（イシュー #1729）: `pool_out_len` が生の `i64` 演算
    /// （`2 * padding_i` 等）を使っていた旧実装では、`validate_padding`
    /// による上限検査を経ない巨大な `padding`（`usize` としては有効な
    /// 値）を渡すと `i64` 乗算オーバーフローで panic
    /// （debug ビルド）／誤った出力長へサイレントにラップ
    /// （release ビルド）しうった。`checked_mul`／`checked_add` へ
    /// 是正した後は、同じ巨大 `padding` に対して panic せず
    /// `InvalidPoolingShape` を fail-closed に返すことを検証する
    /// （`tensor_core::ops_shape::conv_out_len` と同じ `checked_*`
    /// 連鎖の複製であることの回帰）。
    #[test]
    fn pool_out_len_rejects_overflowing_padding_without_panicking() {
        let err = pool_out_len(4, 3, 1, usize::MAX / 2, 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidPoolingShape { .. }));
    }

    /// 上記と対称に、`dilation * (kernel - 1)` 側の乗算オーバーフロー
    /// も fail-closed に検出することを検証する。
    #[test]
    fn pool_out_len_rejects_overflowing_dilation_kernel_product_without_panicking() {
        let err = pool_out_len(4, usize::MAX, 1, 0, usize::MAX / 2).unwrap_err();
        assert!(matches!(err, CudaError::InvalidPoolingShape { .. }));
    }

    /// 設計 doc §3 の空間軸ゼロ拒否（Max／Avg 一律。`N`／`C` は対象外）。
    #[test]
    fn validate_spatial_nonzero_rejects_zero_h_or_w() {
        assert!(validate_spatial_nonzero(0, 4).is_err());
        assert!(validate_spatial_nonzero(4, 0).is_err());
        assert!(validate_spatial_nonzero(4, 4).is_ok());
    }

    /// 設計 doc §3 の `dilation` 空窓拒否: `in=1, kernel=2, stride=1,
    /// padding=1, dilation=2` と `in=1, kernel=2, stride=2, padding=1,
    /// dilation=2` はともに拒否・`in=2` は許可される境界。
    #[test]
    fn validate_and_shape_rejects_dilation_empty_window() {
        let err1 = validate_and_shape([1, 1, 1, 1], [2, 2], [1, 1], [1, 1], [2, 2]).unwrap_err();
        assert!(matches!(err1, CudaError::InvalidPoolingShape { .. }));
        let err2 = validate_and_shape([1, 1, 1, 1], [2, 2], [2, 2], [1, 1], [2, 2]).unwrap_err();
        assert!(matches!(err2, CudaError::InvalidPoolingShape { .. }));

        // 境界の反例: H = dilation (=2) では検査対象外・許可される。
        let out = validate_and_shape([1, 1, 2, 2], [2, 2], [1, 1], [1, 1], [2, 2]).unwrap();
        assert_eq!(out, [1, 1, 2, 2]);
    }

    /// N=0（空バッチ）は拒否されず出力 shape `[0,C,out_h,out_w]` が
    /// 得られる（設計 doc §3 の N/C 対象外方針）。
    #[test]
    fn validate_and_shape_allows_empty_batch() {
        let out = validate_and_shape([0, 3, 4, 4], [2, 2], [2, 2], [0, 0], [1, 1]).unwrap();
        assert_eq!(out, [0, 3, 2, 2]);
    }

    /// adaptive の `output_size` は入力より大きくてもよい（拡大側も
    /// 成立。設計 doc §3）。
    #[test]
    fn validate_and_shape_adaptive_allows_upsampling() {
        let out = validate_and_shape_adaptive([1, 1, 2, 2], [4, 4]).unwrap();
        assert_eq!(out, [1, 1, 4, 4]);
    }

    #[test]
    fn validate_and_shape_adaptive_rejects_zero_output_size() {
        assert!(validate_and_shape_adaptive([1, 1, 2, 2], [0, 4]).is_err());
    }

    /// 1d 併合形状（`[N, C, 1, L]`。`kernel=[1, k]`）でも 2d と同じ経路
    /// で正しく検査・shape 導出される（設計 doc §2）。
    #[test]
    fn validate_and_shape_handles_1d_merged_shape() {
        // L=9, k=3, s=2, p=1, d=2 -> lout=4（H 軸は kernel=1/stride=1/
        // padding=0/dilation=1 で常に 1）。
        let out = validate_and_shape([1, 1, 1, 9], [1, 3], [1, 2], [0, 1], [1, 2]).unwrap();
        assert_eq!(out, [1, 1, 1, 4]);
    }
}

/// `CudaPooling` の実機（DGX Spark GB10 等）検証（イシュー #1729）。
/// `context_cache.rs::poison_recovery_real_device_tests` と同じ配置
/// 理由: `CudaPooling`（本モジュール private）へ `tests/`（統合
/// テスト・クレート外部扱い）からは到達できないため、本ファイルを
/// `#[cfg(test)] #[path]` で子モジュールとして登録する
/// （`pooling_real_device_tests.rs` モジュール doc 参照）。
#[cfg(test)]
#[path = "pooling_real_device_tests.rs"]
mod pooling_real_device_tests;
