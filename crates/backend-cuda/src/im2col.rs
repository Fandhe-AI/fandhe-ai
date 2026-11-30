//! Conv2d の im2col／col2im 起動 API（NVRTC コンパイル・保持・実行。
//! イシュー #1766・親 #1643・設計 `docs/conv-ops-design.md`）。
//!
//! `constant_pad.rs::CudaConstantPad`・`scan.rs::CudaScan` と同じ構成
//! 方針を踏襲する: [`CudaIm2col::new`] が `CudaDevice` から
//! `im2col_f32`／`col2im_f32`（`kernels_im2col.rs`）を NVRTC
//! コンパイルして保持し、以降は [`CudaIm2col::run_im2col_f32`]／
//! [`CudaIm2col::run_col2im_f32`] へホスト側スライスを渡すだけで GPU
//! 実行できる。`ops.rs::CudaBackendOps::im2col`／`col2im` から
//! `BackendOps` の実装として呼ばれる。
//!
//! **shape 検証の責務分担**（`gather_scatter.rs`／`constant_pad.rs`
//! モジュール doc・`.claude/rules/security.md` A08 と同じ二重検査
//! 方針）: 呼び出し元 `ops.rs` が
//! [`fandhe_ai_tensor_core::im2col_out_shape`] で `input.shape()`／
//! `params`（`im2col`）または `d_col.shape()`／`input_shape`／`params`
//! （`col2im`）の rank・整合を再検査してから本モジュールへ委譲する
//! 契約のため、本モジュール自身は `in_shape`／`out_shape` の rank を
//! `debug_assert!` でのみ確認する（release ビルドでは無効化される
//! 内部契約検証）。一方でホストスライスの**要素数**（`in_shape`／
//! `out_shape` から導出した期待長との一致）とカーネル引数 `int`
//! 上限（`i32::MAX`）は release ビルドでも独立に検証する
//! （`scan.rs::validate_i32_bound` と同じ理由: ホストスライスが短いと
//! GPU 側で未定義動作になりうるため、H2D 転送前に必須の独立した
//! 安全策）。
//!
//! `kernels_gather_scatter.rs`／`kernels_constant_pad.rs` と異なり
//! rank 可変の shape を配列 H2D で渡す必要がない（`Conv2dParams` は
//! rank 固定 4D NCHW）ため、すべての形状パラメータをスカラー `int`
//! 引数として渡す（`kernels_im2col.rs` モジュール doc 参照）。

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use fandhe_ai_tensor_core::{
    Conv2dParams, UnaryElementwiseOp, conv_out_len, conv2d_out_shape, im2col_out_shape,
};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::elementwise::CudaElementwise;
use crate::error::CudaError;
use crate::gemm::{CudaGemm, validate_tiled_k_bound};
use crate::kernels_im2col::{self, IM2COL_BLOCK_DIM};
use crate::memory::{BasedArg, CudaArg, CudaArgMut, CudaStorage, readback};
use crate::nvrtc::compile_ptx;
use crate::pool::CudaAllocator;
use crate::reduce::CudaReduce;
use crate::scratch::FencedRetire;

/// `value` が `i32::MAX` に収まることを検証する（カーネル引数 `int` は
/// C の 32bit 符号付き整数のため。`scan.rs::validate_i32_bound` と同じ
/// 理由の複製——モジュールごとに専用の検証関数を持つ既存方針を踏襲
/// する）。値が上限を超える場合は [`CudaError::Im2colSizeLimitExceeded`]
/// （バックエンド固有サイズ上限の超過。`ops.rs` が `Unsupported` へ
/// 写像しホストフォールバックへ委ねる。`InvalidIm2colShape`〈内部契約
/// 違反〉とは区別する）を返す。
fn validate_i32_bound(value: usize, name: &str) -> Result<i32, CudaError> {
    i32::try_from(value).map_err(|_| CudaError::Im2colSizeLimitExceeded {
        detail: format!(
            "im2col/col2im dimension must fit in i32 (kernel argument type): {name}={value}"
        ),
    })
}

/// shape の要素数積を `checked_mul` の畳み込みで検査する
/// （`constant_pad.rs::checked_numel` と同型。クレート内で `pub(crate)`
/// 共有できないため専用に複製する。理由は同モジュールの doc を参照）。
fn checked_numel(shape: &[usize]) -> Result<usize, CudaError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| CudaError::InvalidIm2colShape {
            detail: "checked_numel: element count overflow".to_string(),
        })
}

/// im2col 起動前の形状再検査（rank 4・groups の整除・`k_g`・`P`・`N` の整合）と起動引数の導出。
/// ホスト版・常駐版の両入口が同じ関数を通る（監査記録 §3 (k)・承認条件 4）。`LaunchShape::derive` の
/// 添字アクセスより前に rank を確かめ、panic 経路を作らない。`groups`・`cin_g` が 0 の形状は拒否する。
fn validate_im2col_launch(
    in_shape: &[usize],
    out_shape: &[usize],
    params: &Conv2dParams,
) -> Result<LaunchShape, CudaError> {
    if in_shape.len() != 4 || out_shape.len() != 4 {
        return Err(CudaError::InvalidIm2colShape {
            detail: format!(
                "im2col: rank must be 4 (in rank {}, out rank {})",
                in_shape.len(),
                out_shape.len()
            ),
        });
    }
    let (n, cin) = (in_shape[0], in_shape[1]);
    let (groups, k_g, p) = (out_shape[1], out_shape[2], out_shape[3]);
    if groups == 0 || cin % groups != 0 || cin / groups == 0 {
        return Err(CudaError::InvalidIm2colShape {
            detail: format!("im2col: groups={groups} must divide cin={cin} with cin/groups >= 1"),
        });
    }
    let [kh, kw] = params.kernel_size();
    let expect_k_g = (cin / groups)
        .checked_mul(kh)
        .and_then(|v| v.checked_mul(kw))
        .ok_or_else(|| CudaError::InvalidIm2colShape {
            detail: "im2col: k_g overflow".to_string(),
        })?;
    if k_g != expect_k_g {
        return Err(CudaError::InvalidIm2colShape {
            detail: format!("im2col: k_g={k_g} != cin_g*kh*kw={expect_k_g}"),
        });
    }
    if out_shape[0] != n {
        return Err(CudaError::InvalidIm2colShape {
            detail: format!("im2col: out N={} != in N={n}", out_shape[0]),
        });
    }
    LaunchShape::derive(in_shape, groups, k_g, p, params)
}

/// im2col／col2im カーネルのコンパイル済みハンドルを保持する。
pub struct CudaIm2col {
    stream: Arc<CudaStream>,
    /// `constant_pad.rs::CudaConstantPad::ordinal` と同じ役割
    /// （[`Self::with_driver_call`] が `context_cache::with_driver_call`
    /// を呼ぶ際のキー）。
    ordinal: usize,
    allocator: Arc<CudaAllocator>,
    im2col_f32: CudaFunction,
    col2im_f32: CudaFunction,
    /// 常駐チェーンの Conv2d forward（[`Self::launch_conv2d_forward`]。イシュー #4502）が使う
    /// backend 内の永続ワークスペース。起動を積み終えるまで `Mutex` を保持する。
    conv_ws: Mutex<ConvDeviceWorkspace>,
}

/// [`im2col_out_shape`] 相当の形状パラメータを 1 呼び出し分にまとめた
/// 内部構造体（`run_im2col_f32`／`run_col2im_f32` 双方の起動引数を
/// 共有するための集約。`kernels_im2col.rs` の 19 個のスカラー引数と
/// 1:1 対応する）。
#[derive(Debug)]
struct LaunchShape {
    n_batch: i32,
    cin: i32,
    groups: i32,
    cin_g: i32,
    h_in: i32,
    w_in: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    sh: i32,
    sw: i32,
    ph: i32,
    pw: i32,
    dh: i32,
    dw: i32,
    k_g: i32,
    p: i32,
}

impl LaunchShape {
    /// `in_shape: [N, Cin, H, W]`・`groups`／`k_g`／`p`（`out_shape`
    /// `[N, G, K_g, P]` から）・`params` から起動引数一式を導出し、
    /// すべて `i32` 範囲検査する。`h_out`／`w_out` は `conv_out_len`
    /// で独立に再計算する（`im2col`／`col2im` いずれも `out_shape`／
    /// `d_col` の `P` 軸だけでは `h_out`／`w_out` 個別の値が復元
    /// できないため。`backend-cpu::im2col::im2col` の
    /// `debug_assert_eq!` と同じ再計算だが、本モジュールはカーネル
    /// 引数として実際に使うため release ビルドでも必ず計算する）。
    fn derive(
        in_shape: &[usize],
        groups: usize,
        k_g: usize,
        p: usize,
        params: &Conv2dParams,
    ) -> Result<Self, CudaError> {
        let (n_batch, cin, h_in, w_in) = (in_shape[0], in_shape[1], in_shape[2], in_shape[3]);
        let cin_g = cin / groups.max(1);
        let [kh, kw] = params.kernel_size();
        let [sh, sw] = params.stride();
        let [ph, pw] = params.padding();
        let [dh, dw] = params.dilation();
        let h_out =
            conv_out_len(h_in, kh, sh, ph, dh).map_err(|e| CudaError::InvalidIm2colShape {
                detail: format!("conv_out_len(h) failed: {e:?}"),
            })?;
        let w_out =
            conv_out_len(w_in, kw, sw, pw, dw).map_err(|e| CudaError::InvalidIm2colShape {
                detail: format!("conv_out_len(w) failed: {e:?}"),
            })?;
        if h_out.checked_mul(w_out) != Some(p) {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "P axis mismatch: h_out*w_out={} p={p}",
                    h_out.saturating_mul(w_out)
                ),
            });
        }

        Ok(Self {
            n_batch: validate_i32_bound(n_batch, "n_batch")?,
            cin: validate_i32_bound(cin, "cin")?,
            groups: validate_i32_bound(groups, "groups")?,
            cin_g: validate_i32_bound(cin_g, "cin_g")?,
            h_in: validate_i32_bound(h_in, "h_in")?,
            w_in: validate_i32_bound(w_in, "w_in")?,
            h_out: validate_i32_bound(h_out, "h_out")?,
            w_out: validate_i32_bound(w_out, "w_out")?,
            kh: validate_i32_bound(kh, "kh")?,
            kw: validate_i32_bound(kw, "kw")?,
            sh: validate_i32_bound(sh, "sh")?,
            sw: validate_i32_bound(sw, "sw")?,
            ph: validate_i32_bound(ph, "ph")?,
            pw: validate_i32_bound(pw, "pw")?,
            dh: validate_i32_bound(dh, "dh")?,
            dw: validate_i32_bound(dw, "dw")?,
            k_g: validate_i32_bound(k_g, "k_g")?,
            p: validate_i32_bound(p, "p")?,
        })
    }
}

impl CudaIm2col {
    /// `device` 上で im2col／col2im 2 カーネルを NVRTC コンパイルし
    /// 保持するハンドルを構築する（`scan.rs::CudaScan::new` と同一
    /// 手順）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();

        macro_rules! compile_and_load {
            ($src:expr, $name:literal) => {{
                let ptx = compile_ptx($src, arch)?;
                device.context().load_module(ptx)?.load_function($name)?
            }};
        }

        let im2col_f32 = compile_and_load!(kernels_im2col::IM2COL_F32, "im2col_f32");
        let col2im_f32 = compile_and_load!(kernels_im2col::COL2IM_F32, "col2im_f32");

        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            allocator,
            im2col_f32,
            col2im_f32,
            conv_ws: Mutex::new(ConvDeviceWorkspace::default()),
        })
    }

    /// `CudaIm2col` の driver 呼び出しを CUDA Graph capture 排他へ
    /// 参加させる共通ヘルパー（`constant_pad.rs::CudaConstantPad::
    /// with_driver_call` と同じ設計）。
    fn with_driver_call<T>(
        &self,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        context_cache::with_driver_call(self.ordinal, f)
    }

    /// Conv2d の im2col（`kernels_im2col.rs` モジュール doc 参照）。
    /// `in_shape: [N, Cin, H, W]`・`out_shape: [N, G, K_g, P]`
    /// （呼び出し元 `ops.rs` が `im2col_out_shape` で検査・確定済み）。
    ///
    /// `out_shape` の要素数が 0 の場合、それは `in_shape` のいずれかの
    /// 軸が 0（`N`／`Cin`。空間軸 `H`／`W` は `im2col_out_shape` が
    /// 事前に拒否する契約）であることに起因し `input` を読む必要が
    /// 一切ないため、空 `Vec` を早期に返す（GPU 計算を伴わない。
    /// `gather_scatter.rs::run_gather_f32` の空出力早期リターンと同じ
    /// 理由）。
    pub fn run_im2col_f32(
        &self,
        input: &[f32],
        in_shape: &[usize],
        out_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Vec<f32>, CudaError> {
        debug_assert_eq!(
            in_shape.len(),
            4,
            "run_im2col_f32: caller must pre-validate rank via im2col_out_shape"
        );
        debug_assert_eq!(
            out_shape.len(),
            4,
            "run_im2col_f32: caller must pre-validate rank via im2col_out_shape"
        );

        let numel_out = checked_numel(out_shape)?;
        if numel_out == 0 {
            return Ok(Vec::new());
        }

        let numel_in = checked_numel(in_shape)?;
        if input.len() != numel_in {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "im2col: input.len()={} does not match in numel={numel_in}",
                    input.len()
                ),
            });
        }

        let shape = validate_im2col_launch(in_shape, out_shape, params)?;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;

        self.with_driver_call(|| {
            let in_dev = self.stream.clone_htod(input)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel_out)?;
            // `in_dev`／`out_dev` の実長は直上までの検証済みの `numel_in`／`numel_out` と一致する。
            self.launch_im2col_kernel(
                &CudaArg::Slice(&in_dev),
                &mut CudaArgMut::View(out_dev.as_view_mut()),
                &shape,
                numel_in,
                numel_out,
                numel_i,
            )?;
            readback(&self.stream, &out_dev.as_view())
        })
    }

    /// im2col カーネルの起動を 1 か所へ集約した非公開プリミティブ（監査記録
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` の CU-1。イシュー #4502）。
    /// ホスト入力版 [`Self::run_im2col_f32`] と常駐版 [`Self::launch_im2col_f32_into`] の両方が
    /// 通る。`func` と起動 config は引数で受けず、常に `self.im2col_f32` と固定の 1 次元グリッドを
    /// 使う（起動先を呼び出し元から差し替えられない。承認条件 3）。
    ///
    /// 呼び出し元は `input.len() == numel_in`・`out.len() == numel_out`（等値）・
    /// `numel_i == numel_out as i32` を検査済みであること（両呼び出し元とも自身で検査し、本関数も
    /// 起動の直前に同じ等値を再検査する）。
    fn launch_im2col_kernel(
        &self,
        input: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        shape: &LaunchShape,
        numel_in: usize,
        numel_out: usize,
        numel_i: i32,
    ) -> Result<(), CudaError> {
        // `i32` 検査（`numel_i`）を `as u32` より前に済ませた呼び出し元の契約。入出力の長さ（等値）とあわせ、
        // unsafe 起動の直前でも二重に確かめる。
        if usize::try_from(numel_i).ok() != Some(numel_out)
            || out.len() != numel_out
            || input.len() != numel_in
        {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "im2col launch: input.len()={} (expected {numel_in}) out.len()={} \
                     numel_out={numel_out} numel_i={numel_i}",
                    input.len(),
                    out.len()
                ),
            });
        }
        let cfg = LaunchConfig {
            grid_dim: ((numel_out as u32).div_ceil(IM2COL_BLOCK_DIM), 1, 1),
            block_dim: (IM2COL_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `input` は呼び出し元が `numel_in` 要素と等値検査済みのバッファ、`out` は上で
        // `numel_out` 要素と等値検査したバッファで、カーネルは `idx < numel`（REQ-8）を維持した
        // まま各出力要素を 1 回だけ書く。`in` への読み出し添字（`in_idx`）はカーネル内で
        // `0 <= h < h_in`・`0 <= w < w_in` を検査してから計算するため範囲外読み出しはない
        // （`kernels_im2col.rs::IM2COL_F32` 参照）。`shape` は `validate_im2col_launch` 由来で
        // 全値が `i32` 範囲。入出力は別バッファ（`__restrict__` 前提。呼び出し元が分ける）。
        // 監査記録 CU-1（承認 #4501）の移設で、`unsafe` の個数は増やしていない。
        unsafe {
            let mut builder = self.stream.launch_builder(&self.im2col_f32);
            input.push(&mut builder);
            out.push(&mut builder);
            builder
                .arg(&shape.n_batch)
                .arg(&shape.cin)
                .arg(&shape.groups)
                .arg(&shape.cin_g)
                .arg(&shape.h_in)
                .arg(&shape.w_in)
                .arg(&shape.h_out)
                .arg(&shape.w_out)
                .arg(&shape.kh)
                .arg(&shape.kw)
                .arg(&shape.sh)
                .arg(&shape.sw)
                .arg(&shape.ph)
                .arg(&shape.pw)
                .arg(&shape.dh)
                .arg(&shape.dw)
                .arg(&shape.k_g)
                .arg(&shape.p)
                .arg(&numel_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// 常駐版の im2col 入口（イシュー #4502。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md`
    /// CU-1・§3 (k)）。`input`（`[N, Cin, H, W]`）・`out`（`[N, G, K_g, P]`）はともにデバイス上の
    /// バッファで、H2D・D2H・同期はしない。`ops.rs` の事前検査には頼らず、rank・groups 整除・
    /// `k_g`・`P`・`N` の整合と、バッファ長の**等値**をここで検査する（`>=` に緩めない）。
    /// `out` 要素数 0 は何もせず `Ok`。
    ///
    /// 別バッファの根拠（#4563）: カーネルの `__restrict__` が要る「入力と出力が別の確保」は、実行時の
    /// ポインタ比較ではなく静的に保証する（`device_ptr` は multi-stream mode でストリーム待ち・イベント記録を
    /// 伴い「待ちなし」契約を崩すため）。`&`（入力）と `&mut`（出力）の同時借用（借用規則）と、呼び出し元の
    /// 確保方式（新規確保・ワークスペースの別スロット・`with_view_mut_pair` の `split_at_mut`）が根拠で、
    /// 破れる経路は unsafe の `upgrade_device_ptr` だけ。新しい呼び出し元を足すときは別バッファであることを
    /// 確かめる（呼び出し元の表は監査記録 §23）。
    pub(crate) fn launch_im2col_f32_into(
        &self,
        input: &CudaArg<'_>,
        in_shape: &[usize],
        out: &mut CudaArgMut<'_>,
        out_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<(), CudaError> {
        let shape = validate_im2col_launch(in_shape, out_shape, params)?;
        let numel_out = checked_numel(out_shape)?;
        let numel_in = checked_numel(in_shape)?;
        // `numel_i` の `i32` 検査は `numel_out as u32`（起動 config）より前に置く。
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;
        if numel_out == 0 {
            return Ok(());
        }
        if input.len() != numel_in || out.len() != numel_out {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "im2col(device): input.len()={} (expected {numel_in}) out.len()={} \
                     (expected {numel_out})",
                    input.len(),
                    out.len()
                ),
            });
        }
        self.launch_im2col_kernel(input, out, &shape, numel_in, numel_out, numel_i)
    }

    /// Conv2d の col2im（[`Self::run_im2col_f32`] の随伴。
    /// `kernels_im2col.rs` モジュール doc 参照）。`d_col: [N, G, K_g,
    /// P]`・`input_shape: [N, Cin, H, W]`（呼び出し元 `ops.rs` が
    /// `d_col.shape()` との完全一致を再検査済み）。
    ///
    /// `input_shape` の要素数が 0 の場合、空 `Vec` を早期に返す
    /// （`d_col` を読む必要が一切ない。`backend-cpu::im2col::col2im`
    /// と同じ早期リターン契約）。
    pub fn run_col2im_f32(
        &self,
        d_col: &[f32],
        col_shape: &[usize],
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Vec<f32>, CudaError> {
        debug_assert_eq!(
            col_shape.len(),
            4,
            "run_col2im_f32: caller must pre-validate rank via im2col_out_shape"
        );
        debug_assert_eq!(
            input_shape.len(),
            4,
            "run_col2im_f32: caller must pre-validate rank"
        );

        let numel_out = checked_numel(input_shape)?;
        if numel_out == 0 {
            return Ok(Vec::new());
        }

        let numel_col = checked_numel(col_shape)?;
        if d_col.len() != numel_col {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "col2im: d_col.len()={} does not match col numel={numel_col}",
                    d_col.len()
                ),
            });
        }

        // 常駐版 `launch_col2im_f32_into` と同じ再検査（rank・groups 整除・`cin_g >= 1`・`k_g`・`N`・`P`）を
        // 通す（監査記録 §3 (k)・承認条件 4。`debug_assert` だけに頼る経路を作らない）。
        let shape = validate_im2col_launch(input_shape, col_shape, params)?;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;

        self.with_driver_call(|| {
            let col_dev = self.stream.clone_htod(d_col)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel_out)?;
            // `col_dev`／`out_dev` の実長は直上までの検証済みの `numel_col`／`numel_out` と一致する。
            self.launch_col2im_kernel(
                &CudaArg::Slice(&col_dev),
                &mut CudaArgMut::View(out_dev.as_view_mut()),
                &shape,
                numel_col,
                numel_out,
                numel_i,
            )?;
            readback(&self.stream, &out_dev.as_view())
        })
    }

    /// col2im カーネルの起動を 1 か所へ集約した非公開プリミティブ（監査記録
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` の CU-2。イシュー #4503）。
    /// ホスト入力版 [`Self::run_col2im_f32`] と常駐版 [`Self::launch_col2im_f32_into`] の両方が通る。
    /// `func` と起動 config は引数で受けず、常に `self.col2im_f32` と固定の 1 次元グリッドを使う
    /// （起動先を呼び出し元から差し替えられない。承認条件 3）。
    ///
    /// 呼び出し元は `d_col.len() == numel_col`・`out.len() == numel_out`（等値）・
    /// `numel_i == numel_out as i32`（`i32` 検査は `as u32` より前）を検査済みであること。本関数も
    /// 起動の直前に同じ等値を再検査する。
    fn launch_col2im_kernel(
        &self,
        d_col: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        shape: &LaunchShape,
        numel_col: usize,
        numel_out: usize,
        numel_i: i32,
    ) -> Result<(), CudaError> {
        if usize::try_from(numel_i).ok() != Some(numel_out)
            || out.len() != numel_out
            || d_col.len() != numel_col
        {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "col2im launch: d_col.len()={} (expected {numel_col}) out.len()={} \
                     numel_out={numel_out} numel_i={numel_i}",
                    d_col.len(),
                    out.len()
                ),
            });
        }
        let cfg = LaunchConfig {
            grid_dim: ((numel_out as u32).div_ceil(IM2COL_BLOCK_DIM), 1, 1),
            block_dim: (IM2COL_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `d_col` は呼び出し元が `numel_col` 要素と等値検査済み（上でも再検査）、`out` は
        // `numel_out` 要素と等値検査したバッファで、カーネルは `idx < numel`（REQ-8）を維持したまま
        // 各出力要素を 1 回だけ書く（atomic 不使用・1 スレッド 1 出力要素の入力位置定常走査）。
        // `d_col` への読み出し添字（`col_idx`）はカーネル内で `0 <= oh < h_out`・`0 <= ow < w_out` を
        // 検査してから計算するため範囲外読み出しはない（`kernels_im2col.rs::COL2IM_F32` 参照）。
        // `shape` は `validate_im2col_launch` 由来で全値が `i32` 範囲。入出力は別バッファ
        // （`__restrict__` 前提。呼び出し元が分ける）。監査記録 CU-2（承認 #4501）の移設で、`unsafe` の
        // 個数は増やしていない（`run_col2im_f32` にあったブロックを本関数へ移しただけ）。
        unsafe {
            let mut builder = self.stream.launch_builder(&self.col2im_f32);
            d_col.push(&mut builder);
            out.push(&mut builder);
            builder
                .arg(&shape.n_batch)
                .arg(&shape.cin)
                .arg(&shape.groups)
                .arg(&shape.cin_g)
                .arg(&shape.h_in)
                .arg(&shape.w_in)
                .arg(&shape.h_out)
                .arg(&shape.w_out)
                .arg(&shape.kh)
                .arg(&shape.kw)
                .arg(&shape.sh)
                .arg(&shape.sw)
                .arg(&shape.ph)
                .arg(&shape.pw)
                .arg(&shape.dh)
                .arg(&shape.dw)
                .arg(&shape.k_g)
                .arg(&shape.p)
                .arg(&numel_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// 常駐版の col2im 入口（イシュー #4503。監査記録 CU-2・§3 (k)）。`d_col`（`[N, G, K_g, P]`）・
    /// `out`（`[N, Cin, H, W]`）はともにデバイス上のバッファで、H2D・D2H・同期はしない。`ops.rs` の
    /// 事前検査には頼らず、rank・groups 整除・`cin_g >= 1`・`k_g`・`P`・`N` の整合と、バッファ長の
    /// **等値**をここで検査する。`out` 要素数 0 は何もせず `Ok`。出力は全要素を書く（`acc = 0` から
    /// 始めるため、確保時の内容は読まれない）。
    pub(crate) fn launch_col2im_f32_into(
        &self,
        d_col: &CudaArg<'_>,
        col_shape: &[usize],
        out: &mut CudaArgMut<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<(), CudaError> {
        let shape = validate_im2col_launch(input_shape, col_shape, params)?;
        let numel_col = checked_numel(col_shape)?;
        let numel_out = checked_numel(input_shape)?;
        // `numel_i` の `i32` 検査は `numel_out as u32`（起動 config）より前に置く。
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;
        if numel_out == 0 {
            return Ok(());
        }
        if d_col.len() != numel_col || out.len() != numel_out {
            return Err(CudaError::InvalidIm2colShape {
                detail: format!(
                    "col2im(device): d_col.len()={} (expected {numel_col}) out.len()={} \
                     (expected {numel_out})",
                    d_col.len(),
                    out.len()
                ),
            });
        }
        self.launch_col2im_kernel(d_col, out, &shape, numel_col, numel_out, numel_i)
    }
}

/// 常駐チェーンの Conv2d forward 専用の永続ワークスペース（イシュー #4502。
/// `CudaIm2col::conv_ws`）。いずれも offset 0 から使い、必要長を超えるときだけ作り直す
/// （grow-only）。プール由来の [`crate::pool::PooledCudaHandle`] は drop 時にストリーム順序なしで
/// プールへ戻るため、ストリームへ積んだだけで同期しない本入口の scratch には使わない
/// （`gemm.rs::GemmDeviceWorkspace` と同じ判断。監査記録 §3 (g)）。作り直しで置き換えた旧領域の
/// 退避・fence・解放は `scratch.rs::FencedRetire`（LayerNorm・MHA と共通の状態機械）に任せる
/// （承認条件 5 (g)「旧 scratch の drop は同期点の後」）。
struct ConvDeviceWorkspace {
    /// 旧領域の退避キューと fence。
    retire: FencedRetire,
    /// im2col の結果 `[N, G, K_g, P]`。
    col: Option<CudaSlice<f32>>,
    /// bias あり経路: 1 つの `(n, g)` の `colᵀ [P, K_g]`。
    col_t: Option<CudaSlice<f32>>,
    /// bias あり経路: 全 group の `W_gᵀ [K_g, Cout_g]`（group ごとに連結）。
    w_t: Option<CudaSlice<f32>>,
    /// bias あり経路: 1 つの `(n, g)` の `C_gᵀ [P, Cout_g]`。
    c_t: Option<CudaSlice<f32>>,
    /// bias なし・Relu 経路: 活性化前の出力 `[N, Cout, Hout, Wout]`。
    out_pre: Option<CudaSlice<f32>>,
    /// backward dW（イシュー #4503）: `(n, g)` ごとの dW 部分和 `[N, G, Cout_g, K_g]`（N 軸の縮約前）。
    dw_full: Option<CudaSlice<f32>>,
    /// backward db（イシュー #4503）: `g` を `[N·P, Cout]` へ並べ替えた行（`permute([0,2,3,1])` と同じ配置）。
    rows: Option<CudaSlice<f32>>,
}

impl Default for ConvDeviceWorkspace {
    fn default() -> Self {
        Self {
            retire: FencedRetire::new(),
            col: None,
            col_t: None,
            w_t: None,
            c_t: None,
            out_pre: None,
            dw_full: None,
            rows: None,
        }
    }
}

/// `ensure_slot` 済みのスロットを取り出す（未確保は内部契約違反）。
fn slot_ref(slot: &mut Option<CudaSlice<f32>>) -> Result<&mut CudaSlice<f32>, CudaError> {
    slot.as_mut().ok_or_else(|| CudaError::InvalidKernelConfig {
        detail: "conv device workspace slot unavailable".to_string(),
    })
}

/// 重みの view の offset が GEMM の `cp.async` 整列を満たさないために常駐 Conv2d forward が受けられない
/// 構成かを判定する（driver 非接触の純関数。`ops.rs::conv2d_forward_device_core` が確保より前に、
/// `launch_conv2d_forward` が最初の起動より前に呼ぶ）。
///
/// bias なしでは重みを GEMM の A 引数へ view のまま渡す。ホストの Tape 経路が Pipeline を選ぶ形状
/// （`P % 4 == 0 && K_g % 4 == 0`）で view の offset が 4 要素境界でないと、`tiled_f32_kernel_kind` は
/// Classic を選び、ホストと異なるカーネルになって bit 一致が崩れる。所有者の決定（2026-11-28）により
/// 整列コピー（staging）は採らず、この構成は起動前に `Unsupported` で拒否する。bias あり経路は重みを
/// 転置カーネルで写してから使うため offset の整列に依らず、対象外。
pub(crate) fn check_conv_weight_alignment(
    has_bias: bool,
    weight_offset: usize,
    p: usize,
    k_g: usize,
) -> Result<(), CudaError> {
    if !has_bias && !weight_offset.is_multiple_of(4) && p.is_multiple_of(4) && k_g.is_multiple_of(4)
    {
        return Err(CudaError::UnsupportedLaunchLayout {
            detail: format!(
                "conv2d forward (no bias): weight view offset={weight_offset} is not a multiple of 4 elements while P={p} and K_g={k_g} select the Pipeline GEMM; the resident path does not stage the weight"
            ),
        });
    }
    Ok(())
}

/// [`CudaIm2col::launch_conv2d_forward`] の入力束（`clippy::too_many_arguments` を避ける）。
pub(crate) struct ConvForwardArgs<'a> {
    pub gemm: &'a CudaGemm,
    pub elementwise: &'a CudaElementwise,
    /// 入力 `[N, Cin, H, W]` の全体バッファ（長さは要素数と等値）。
    pub input: &'a CudaArg<'a>,
    pub in_shape: &'a [usize],
    /// 重み `[Cout, Cin/G, kH, kW]` の裏のバッファと、その上の要素 offset。
    pub weight: &'a CudaStorage,
    pub weight_offset: usize,
    pub weight_shape: &'a [usize],
    /// bias `[Cout]` の裏のバッファと offset。
    pub bias: Option<(&'a CudaStorage, usize)>,
    pub params: &'a Conv2dParams,
    pub relu: bool,
}

impl CudaIm2col {
    /// 常駐チェーンの Conv2d forward（イシュー #4502。親 #4487）。
    /// `out = act(conv2d(input, weight) + bias)`（`[N, Cout, Hout, Wout]`）を、H2D・D2H・同期なしで
    /// ストリームへ積む。起動列は Tape 経路 `conv2d_with_fallback` の合成に対応する:
    /// im2col（CU-1）→ `(n, g)` ごとの GEMM → bias → Relu。
    ///
    /// # bit 一致の根拠（静的。実機の bit 比較は #4509）
    /// - **bias なし**: GEMM は Tape の `gemm_batched`（`run_tiled_f32_batched`）と同じ
    ///   `launch_tiled_f32_resident` を `(n, g)` ごとに呼ぶ。ホストが Pipeline を選ぶ形状で重みの view の
    ///   offset が 4 要素境界でないときは、ホストと異なる Classic が選ばれてしまうため、整列コピーはせず
    ///   起動前に `UnsupportedLaunchLayout` で拒否する（[`check_conv_weight_alignment`]。所有者決定
    ///   2026-11-28）。拒否に当たらない構成では Pipeline／Classic の選択がホスト側
    ///   （offset `(n*G+g)*Cout_g*K_g`）と一致する（`tiled_f32_kernel_kind` は A の offset と `n`・`k` の
    ///   4 の倍数性だけを見る）。Relu は Tape と同じ `ew_relu_f32`。
    /// - **bias あり**（監査記録 §6 N-3 の代替案「GEMM の出力レイアウトで吸収」）: bias はチャネル
    ///   （GEMM の行）方向で、常駐 GEMM の epilogue は列方向なので、`Cᵀ [P, Cout_g] = colᵀ · W_gᵀ + bias`
    ///   を epilogue 融合の GEMM で求め、転置して戻す。各出力の積和は同じ k 順・同じ乗数の fma で、
    ///   `+ bias` は Tape の `ew_add_f32` と同じ単一の IEEE 加算、Relu の式も同一、転置は丸めのない
    ///   コピーである。残る未確認点は、ホストが Pipeline を選ぶ形状（`P % 4 == 0 && K_g % 4 == 0`）で
    ///   Classic 構造の epilogue 版と bit 一致するか（`Linear` の常駐 forward と同じ前提）で、
    ///   実機での確認は #4509 に回す。
    /// - 精度は常に FP32 strict の tiled 経路（`linear_forward_device` と同じ）。`gemm_precision()` が
    ///   TF32 系の opt-in のときの Tape 側（per-batch TF32）とは bit 一致の対象外。
    ///
    /// # 検査
    /// rank・groups・`k_g`・`P`・長さ（等値）・`i32` 上限・転置の grid.y 上限はすべて最初の起動より前に
    /// 済ませる（途中で失敗して一部だけ書く状態を作らない）。CUDA Graph capture 中は拒否する
    /// （ワークスペースのアドレスを Graph へ焼き込む設計は別 issue。#4503 の backward も同じ理由で拒否する）。
    pub(crate) fn launch_conv2d_forward(
        &self,
        args: ConvForwardArgs<'_>,
        out: &mut CudaStorage,
    ) -> Result<(), CudaError> {
        let ConvForwardArgs {
            gemm,
            elementwise,
            input,
            in_shape,
            weight,
            weight_offset,
            weight_shape,
            bias,
            params,
            relu,
        } = args;
        let bad = |detail: String| CudaError::InvalidIm2colShape { detail };

        if in_shape.len() != 4 || weight_shape.len() != 4 {
            return Err(bad(
                "conv2d forward: input and weight must be rank 4".to_string()
            ));
        }
        let col_shape =
            im2col_out_shape(in_shape, params).map_err(|e| bad(format!("im2col shape: {e:?}")))?;
        let (n_batch, g, k_g, p) = (col_shape[0], col_shape[1], col_shape[2], col_shape[3]);
        let cout = weight_shape[0];
        if g == 0 || cout % g != 0 {
            return Err(bad(format!(
                "conv2d forward: cout={cout} % groups={g} != 0"
            )));
        }
        let cout_g = cout / g;
        let [kh, kw] = params.kernel_size();
        if weight_shape[1] != in_shape[1] / g || [weight_shape[2], weight_shape[3]] != [kh, kw] {
            return Err(bad(format!(
                "conv2d forward: weight shape {weight_shape:?} does not match input {in_shape:?} \
                 groups={g} kernel=[{kh}, {kw}]"
            )));
        }
        let numel_in = checked_numel(in_shape)?;
        let numel_w = checked_numel(weight_shape)?;
        let numel_col = checked_numel(&col_shape)?;
        let numel_out = n_batch
            .checked_mul(cout)
            .and_then(|v| v.checked_mul(p))
            .ok_or_else(|| bad("conv2d forward: output element count overflow".to_string()))?;
        if Some(numel_w) != cout_g.checked_mul(g).and_then(|v| v.checked_mul(k_g)) {
            return Err(bad(format!(
                "conv2d forward: weight numel {numel_w} != cout*k_g"
            )));
        }
        // `k_g == 0`（出力は空でない）の拒否は、長さ・範囲・`i32`・転置 grid.y・`k` 上限・転置カーネルの
        // 各検査より前に置く（直接の呼び出し元にも、構成として未対応という理由が先に返る。#4573）。
        check_forward_k_g_nonempty(numel_out, k_g)?;
        // 長さは等値で確かめる（`>=` に緩めない）。重み・bias は裏のバッファ上の範囲を確かめる。
        if input.len() != numel_in || out.len() != numel_out {
            return Err(bad(format!(
                "conv2d forward: input.len()={} (expected {numel_in}), out.len()={} (expected \
                 {numel_out})",
                input.len(),
                out.len()
            )));
        }
        if weight_offset
            .checked_add(numel_w)
            .is_none_or(|e| e > weight.len())
        {
            return Err(bad(
                "conv2d forward: weight range exceeds backing buffer".to_string()
            ));
        }
        if let Some((b, b_off)) = bias
            && b_off.checked_add(cout).is_none_or(|e| e > b.len())
        {
            return Err(bad(
                "conv2d forward: bias range exceeds backing buffer".to_string()
            ));
        }
        // カーネル引数・起動 config の整数範囲（`numel_i` は `as u32` より前）。
        validate_i32_bound(numel_col, "numel_col")?;
        validate_i32_bound(numel_out, "numel_out")?;
        validate_i32_bound(numel_in, "numel_in")?;
        let (p_u, cout_g_u, k_g_u) = (
            u32::try_from(p).map_err(|_| bad("conv2d forward: P exceeds u32".to_string()))?,
            u32::try_from(cout_g)
                .map_err(|_| bad("conv2d forward: cout_g exceeds u32".to_string()))?,
            u32::try_from(k_g).map_err(|_| bad("conv2d forward: k_g exceeds u32".to_string()))?,
        );
        if bias.is_some() {
            for (rows, what) in [(k_g_u, "k_g"), (cout_g_u, "cout_g"), (p_u, "P")] {
                if !crate::transpose::transpose_rows_fit_grid_y_limit(rows) {
                    return Err(CudaError::InvalidKernelConfig {
                        detail: format!(
                            "conv2d forward: transpose rows {what}={rows} exceed grid.y limit"
                        ),
                    });
                }
            }
        }
        // 後続の GEMM（tiled）・転置が最初の起動の後で失敗しないよう、`k` 上限と転置カーネルの有無、
        // 重み view の整列もここで確かめる（一部だけ書いた状態を作らない。監査記録 §3 (a)）。
        validate_tiled_k_bound(k_g_u)?;
        if bias.is_some() {
            gemm.check_transpose_entry()?;
        }
        if numel_out == 0 {
            return Ok(());
        }
        check_conv_weight_alignment(bias.is_some(), weight_offset, p, k_g)?;
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "conv2d forward device workspace is not graph-capturable".to_string(),
            });
        }

        let mut guard = self
            .conv_ws
            .lock()
            .map_err(|_| CudaError::InvalidKernelConfig {
                detail: "conv device workspace mutex poisoned".to_string(),
            })?;
        let ConvDeviceWorkspace {
            retire,
            col,
            col_t,
            w_t,
            c_t,
            out_pre,
            ..
        } = &mut *guard;
        // 前回までに退避した旧領域は、fence の完了（同期点を越えた）を確認できればここで解放する。
        retire.begin_call(&self.stream);
        let ensured: Result<(), CudaError> = (|| {
            retire.grow_f32(&self.stream, col, numel_col)?;
            if bias.is_some() {
                retire.grow_f32(&self.stream, col_t, k_g * p)?;
                retire.grow_f32(&self.stream, w_t, numel_w)?;
                retire.grow_f32(&self.stream, c_t, p * cout_g)?;
            } else if relu {
                retire.grow_f32(&self.stream, out_pre, numel_out)?;
            }
            Ok(())
        })();
        // 退避した旧領域を使う作業はすべてこの記録より前に積まれている（確保が途中で失敗しても記録する）。
        retire.finish_retire(&self.stream);
        ensured?;

        // (1) im2col（CU-1）。
        {
            let col_slot = slot_ref(col)?;
            let mut col_arg = CudaArgMut::View(col_slot.slice_mut(0..numel_col));
            self.launch_im2col_f32_into(input, in_shape, &mut col_arg, &col_shape, params)?;
        }
        let col_slot = slot_ref(col)?;

        let w_g_len = cout_g * k_g;
        let col_ng_len = k_g * p;
        let out_ng_len = cout_g * p;

        if let Some((b_store, b_off)) = bias {
            // 全 group の `W_gᵀ` を先に作る（転置のみ。丸めなし）。
            {
                let w_t_slot = slot_ref(w_t)?;
                for gi in 0..g {
                    let src = weight
                        .view(weight_offset + gi * w_g_len..weight_offset + (gi + 1) * w_g_len);
                    let mut dst =
                        CudaArgMut::View(w_t_slot.slice_mut(gi * w_g_len..(gi + 1) * w_g_len));
                    gemm.launch_transpose_f32_into(&src, &mut dst, cout_g_u, k_g_u)?;
                }
            }
            let w_t_slot = slot_ref(w_t)?;
            let col_t_slot = slot_ref(col_t)?;
            let c_t_slot = slot_ref(c_t)?;
            for ni in 0..n_batch {
                for gi in 0..g {
                    let ng = ni * g + gi;
                    {
                        let src =
                            CudaArg::View(col_slot.slice(ng * col_ng_len..(ng + 1) * col_ng_len));
                        let mut dst = CudaArgMut::View(col_t_slot.slice_mut(0..col_ng_len));
                        gemm.launch_transpose_f32_into(&src, &mut dst, k_g_u, p_u)?;
                    }
                    {
                        let a = CudaArg::View(col_t_slot.slice(0..col_ng_len));
                        let w = CudaArg::View(w_t_slot.slice(gi * w_g_len..(gi + 1) * w_g_len));
                        let b = b_store.view(b_off + gi * cout_g..b_off + (gi + 1) * cout_g);
                        let mut c = CudaArgMut::View(c_t_slot.slice_mut(0..out_ng_len));
                        gemm.launch_tiled_bias_act_f32_resident(
                            &a,
                            &w,
                            Some(&b),
                            relu,
                            &mut c,
                            p_u,
                            cout_g_u,
                            k_g_u,
                        )?;
                    }
                    {
                        let src = CudaArg::View(c_t_slot.slice(0..out_ng_len));
                        let mut dst = out.view_mut(ng * out_ng_len..(ng + 1) * out_ng_len);
                        gemm.launch_transpose_f32_into(&src, &mut dst, p_u, cout_g_u)?;
                    }
                }
            }
            return Ok(());
        }

        // bias なし。重みは裏のバッファの view のまま A 引数へ渡す（整列は上の検査で保証済み）。
        // A は確保全体（offset 0）から `sub` で切り出し、ビューと offset を一体で運ぶ（#4573）。範囲は
        // 上の `weight_offset + numel_w <= weight.len()` で検査済みのため、ループ内の `sub` は `Err` に
        // ならない（最初の起動より後に失敗して部分書き込みを残さない）。
        let weight_origin = BasedArg::storage(weight);
        let mut out_pre_slot = if relu { Some(slot_ref(out_pre)?) } else { None };
        // 各 `(n, g)` の GEMM。Relu ありは活性化前の値を `out_pre` へ書き、最後にまとめて Relu。
        for ni in 0..n_batch {
            for gi in 0..g {
                let ng = ni * g + gi;
                let w_lo = gi * w_g_len;
                let a = weight_origin.sub(weight_offset + w_lo, w_g_len)?;
                let b = CudaArg::View(col_slot.slice(ng * col_ng_len..(ng + 1) * col_ng_len));
                let range = ng * out_ng_len..(ng + 1) * out_ng_len;
                let mut c = match out_pre_slot.as_deref_mut() {
                    Some(s) => CudaArgMut::View(s.slice_mut(range)),
                    None => out.view_mut(range),
                };
                gemm.launch_tiled_f32_resident(&a, &b, &mut c, cout_g_u, p_u, k_g_u)?;
            }
        }
        if let Some(pre) = out_pre_slot.as_deref() {
            // `__restrict__` のため入出力は別バッファ（`out_pre` → `out`）。
            let src = CudaArg::View(pre.slice(0..numel_out));
            let mut dst = out.view_mut(0..numel_out);
            elementwise.launch_unary_resident(
                UnaryElementwiseOp::Relu,
                &src,
                &mut dst,
                numel_out,
            )?;
        }
        Ok(())
    }
}
/// dW の転置の行数（grid.y 上限）を検査する純関数（driver 非接触。#4573）。col スライス `[K_g, P]`
/// （行数 `k_g`）は常に転置する。`g` の n 番目 `[Cout, P]` の転置（行数 `cout`）は **db を書くときだけ**
/// 使う（dW の GEMM は `m = Cout_g`、縮約は `numel_w`。`N*P*Cout` の上限は `validate_i32_bound` が別に見る）ため、
/// `has_db == false` では `cout` を検査しない（従来は db なしでも大きな `Cout` を不要に拒否していた）。
pub(crate) fn check_backward_weight_transpose_rows(
    k_g: u32,
    cout: u32,
    has_db: bool,
) -> Result<(), CudaError> {
    let checks: &[(u32, &str)] = if has_db {
        &[(k_g, "k_g"), (cout, "cout")]
    } else {
        &[(k_g, "k_g")]
    };
    for &(rows, what) in checks {
        if !crate::transpose::transpose_rows_fit_grid_y_limit(rows) {
            return Err(CudaError::InvalidKernelConfig {
                detail: format!(
                    "conv2d backward weight: transpose rows {what}={rows} exceed grid.y limit"
                ),
            });
        }
    }
    Ok(())
}

/// `k_g == 0`（出力は空でない）の常駐 Conv2d forward を拒否する純関数（driver 非接触。#4563 R6・#4573）。
///
/// Tape・CPU では k=0 の GEMM（ゼロ＋bias）だが、本経路は k=0 の起動列を持たない。ワークスペース確保・
/// 最初の起動より前に `UnsupportedLaunchLayout` で拒否する（`ops.rs::conv2d_forward_device_core` と同じ
/// 判定の多層防御）。空出力（`numel_out == 0`）は従来どおり拒否しない（呼び出し側が `Ok` で戻る）。
/// `launch_conv2d_forward` は他の検査より前にこれを呼ぶ。
pub(crate) fn check_forward_k_g_nonempty(numel_out: usize, k_g: usize) -> Result<(), CudaError> {
    if numel_out != 0 && k_g == 0 {
        return Err(CudaError::UnsupportedLaunchLayout {
            detail: "conv2d forward: K_g == 0 with non-empty output is not supported".to_string(),
        });
    }
    Ok(())
}

/// backward の対象（[`check_conv_backward_g_alignment`] が GEMM の Pipeline 選択条件を切り替える）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConvBackwardPart {
    /// dW・db。GEMM は `m = Cout_g`・`n = K_g`・`k = P`（A が `g`）。
    Weight,
    /// dX。GEMM は `m = K_g`・`n = P`・`k = Cout_g`（B が `g`）。
    Input,
}

/// `g` の view の offset が GEMM の `cp.async` 整列を満たさないために常駐 Conv2d backward が受けられない
/// 構成かを判定する（driver 非接触の純関数。`ops.rs` が確保より前に、`launch_conv2d_backward_*` が最初の
/// 起動より前に呼ぶ。[`check_conv_weight_alignment`] の backward 版）。
///
/// ホストの Tape 経路が Pipeline を選ぶ形状（dW: `P % 4 == 0 && K_g % 4 == 0`、dX: `P % 4 == 0 &&
/// Cout_g % 4 == 0`）で `g` の offset が 4 要素境界でないと、dW では `tiled_f32_kernel_kind` が Classic を
/// 選んで（dX では B の `cp.async` 整列が崩れ）ホストと異なる結果になりうる。所有者の決定（2026-11-28）により
/// 整列コピー（staging）は採らず、起動前に `Unsupported` で拒否する。チェーン（`conv_train.rs`）は `g` を
/// 常に offset 0 の view で渡すため、チェーンからは当たらない。
pub(crate) fn check_conv_backward_g_alignment(
    part: ConvBackwardPart,
    g_offset: usize,
    p: usize,
    k_g: usize,
    cout_g: usize,
) -> Result<(), CudaError> {
    let other = match part {
        ConvBackwardPart::Weight => k_g,
        ConvBackwardPart::Input => cout_g,
    };
    if !g_offset.is_multiple_of(4) && p.is_multiple_of(4) && other.is_multiple_of(4) {
        return Err(CudaError::UnsupportedLaunchLayout {
            detail: format!(
                "conv2d backward ({part:?}): g view offset={g_offset} is not a multiple of 4 elements while P={p}, K_g={k_g}, Cout_g={cout_g} select the Pipeline GEMM; the resident path does not stage g"
            ),
        });
    }
    Ok(())
}

/// backward の形状一式（検査済み）。
struct ConvBackwardDims {
    n_batch: usize,
    groups: usize,
    k_g: usize,
    p: usize,
    cout: usize,
    cout_g: usize,
    numel_w: usize,
    numel_in: usize,
    numel_g: usize,
    col_shape: [usize; 4],
    numel_col: usize,
}

/// dW・dX 共通の形状検査（CPU 部品 `conv2d_backward_shapes` と同じ連鎖: `im2col_out_shape` → rank 4 →
/// `Cout % groups` → weight の shape〈`w_shape` が `None` なら導く〉→ `conv2d_out_shape == g_shape`）。
/// 要素数の overflow と `i32` 上限（カーネル引数・縮約の添字）もここで確かめる。driver に触れない。
fn derive_backward_dims(
    in_shape: &[usize],
    g_shape: &[usize],
    w_shape: Option<&[usize]>,
    params: &Conv2dParams,
) -> Result<ConvBackwardDims, CudaError> {
    let bad = |detail: String| CudaError::InvalidIm2colShape { detail };
    if in_shape.len() != 4 || g_shape.len() != 4 {
        return Err(bad(
            "conv2d backward: input and g must be rank 4".to_string()
        ));
    }
    let col_vec =
        im2col_out_shape(in_shape, params).map_err(|e| bad(format!("im2col shape: {e:?}")))?;
    let col_shape: [usize; 4] = col_vec
        .as_slice()
        .try_into()
        .map_err(|_| bad("conv2d backward: im2col shape must be rank 4".to_string()))?;
    let (n_batch, groups, k_g, p) = (col_shape[0], col_shape[1], col_shape[2], col_shape[3]);
    let cout = g_shape[1];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(bad(format!(
            "conv2d backward: cout={cout} % groups={groups} != 0"
        )));
    }
    let cout_g = cout / groups;
    let [kh, kw] = params.kernel_size();
    let expect_w = [cout, in_shape[1] / groups, kh, kw];
    if let Some(w) = w_shape
        && w != expect_w
    {
        return Err(bad(format!(
            "conv2d backward: weight shape {w:?} != expected {expect_w:?}"
        )));
    }
    let out_shape = conv2d_out_shape(in_shape, &expect_w, params)
        .map_err(|e| bad(format!("conv2d_out_shape: {e:?}")))?;
    if out_shape != g_shape {
        return Err(bad(format!(
            "conv2d backward: g shape {g_shape:?} != conv output shape {out_shape:?}"
        )));
    }
    let numel_w = checked_numel(&expect_w)?;
    let numel_in = checked_numel(in_shape)?;
    let numel_g = checked_numel(g_shape)?;
    let numel_col = checked_numel(&col_shape)?;
    // dW の部分和 `N * numel(W)` と db の行 `N * P * Cout`（縮約カーネルの添字は `int`）。
    let dw_full = n_batch
        .checked_mul(numel_w)
        .ok_or_else(|| bad("conv2d backward: N*numel(W) overflow".to_string()))?;
    let rows = n_batch
        .checked_mul(p)
        .and_then(|v| v.checked_mul(cout))
        .ok_or_else(|| bad("conv2d backward: N*P*Cout overflow".to_string()))?;
    for (v, name) in [
        (numel_col, "numel_col"),
        (numel_in, "numel_in"),
        (numel_g, "numel_g"),
        (dw_full, "N*numel(W)"),
        (rows, "N*P*Cout"),
    ] {
        validate_i32_bound(v, name)?;
    }
    Ok(ConvBackwardDims {
        n_batch,
        groups,
        k_g,
        p,
        cout,
        cout_g,
        numel_w,
        numel_in,
        numel_g,
        col_shape,
        numel_col,
    })
}

/// [`CudaIm2col::launch_conv2d_backward_weight`] の入力束（`clippy::too_many_arguments` を避ける）。
pub(crate) struct ConvBackwardWeightArgs<'a> {
    pub gemm: &'a CudaGemm,
    pub reduce: &'a CudaReduce,
    /// 層の入力 `[N, Cin, H, W]` の全体バッファ（長さは要素数と等値）。
    pub input: &'a CudaArg<'a>,
    pub in_shape: &'a [usize],
    /// 前活性値の勾配 `g [N, Cout, Hout, Wout]` の裏のバッファと、その上の要素 offset。
    pub g: &'a CudaStorage,
    pub g_offset: usize,
    pub g_shape: &'a [usize],
    pub params: &'a Conv2dParams,
}

/// [`CudaIm2col::launch_conv2d_backward_input`] の入力束。
pub(crate) struct ConvBackwardInputArgs<'a> {
    pub gemm: &'a CudaGemm,
    /// 重み `[Cout, Cin/G, kH, kW]` の裏のバッファと offset・shape。
    pub weight: &'a CudaStorage,
    pub weight_offset: usize,
    pub weight_shape: &'a [usize],
    pub g: &'a CudaStorage,
    pub g_offset: usize,
    pub g_shape: &'a [usize],
    /// dX の shape `[N, Cin, H, W]`。
    pub input_shape: &'a [usize],
    pub params: &'a Conv2dParams,
}

impl CudaIm2col {
    /// 常駐チェーンの Conv2d backward の dW・db（イシュー #4503。親 #4487）。dW を `dw`、`db` が `Some` なら
    /// db を `db` へ**上書き**する（H2D・D2H・同期なしでストリームへ積む）。起動列は Tape 経路
    /// （`autodiff::grad` の `Op::Conv2d` VJP）の合成に対応する:
    /// im2col（CU-1）→ `(n, g)` ごとの GEMM（`g4 · colᵀ`）→ N 軸の f64 縮約、db は `g` を `[N·P, Cout]` へ
    /// 並べ替えて 1 回の f64 縮約。
    ///
    /// # bit 一致の根拠（静的。実機の bit 比較は #4509）
    /// - GEMM は Tape の `gemm_batched_fp32_strict`（`run_tiled_f32_batched`）と同じ
    ///   `launch_tiled_f32_resident` を `(n, g)` ごとに、実際の offset を `a_offset` に渡して呼ぶ。
    ///   `g` の offset が整列せずホストと異なるカーネルになる構成は起動前に拒否する
    ///   （[`check_conv_backward_g_alignment`]）。
    /// - 縮約は `launch_sum_axis_generic_into`（`double acc = 0.0` から軸を昇順に逐次加算し 1 回だけ f32 へ）
    ///   で、ホストの f64 逐次和（`reduce_axes_to_target_f64`・`bias_grad_rows_f64`）と同じ順序。軸長 1 は
    ///   ホストが和を取らない（`-0.0` を保つ）ため D2D コピーにする。db は 2 段に分けず 1 回で縮約する
    ///   （丸めが 2 回にならない）。転置・並べ替えは丸めのないコピー。
    ///
    /// # 検査
    /// 形状・長さ（等値）・`i32` 上限・転置の grid.y 上限・整列は最初の起動より前に済ませる。`N == 0`・`P == 0` や
    /// `Cout == 0` は呼び出し元（`ops.rs`）が分岐する前提で拒否する。CUDA Graph capture 中は拒否する。
    pub(crate) fn launch_conv2d_backward_weight(
        &self,
        args: ConvBackwardWeightArgs<'_>,
        dw: &mut CudaArgMut<'_>,
        db: Option<&mut CudaArgMut<'_>>,
    ) -> Result<(), CudaError> {
        let ConvBackwardWeightArgs {
            gemm,
            reduce,
            input,
            in_shape,
            g,
            g_offset,
            g_shape,
            params,
        } = args;
        let bad = |detail: String| CudaError::InvalidIm2colShape { detail };
        let ConvBackwardDims {
            n_batch,
            groups,
            k_g,
            p,
            cout,
            cout_g,
            numel_w,
            numel_in,
            numel_g,
            col_shape,
            numel_col,
        } = derive_backward_dims(in_shape, g_shape, None, params)?;
        if n_batch == 0 || cout == 0 || p == 0 {
            return Err(bad(
                "conv2d backward weight: empty N/Cout/P must be handled by the caller".to_string(),
            ));
        }
        if input.len() != numel_in {
            return Err(bad(format!(
                "conv2d backward weight: input.len()={} (expected {numel_in})",
                input.len()
            )));
        }
        if g_offset.checked_add(numel_g).is_none_or(|e| e > g.len()) {
            return Err(bad(
                "conv2d backward weight: g range exceeds backing buffer".to_string(),
            ));
        }
        if dw.len() != numel_w || db.as_ref().is_some_and(|v| v.len() != cout) {
            return Err(bad(format!(
                "conv2d backward weight: dw.len()={} (expected {numel_w}), db.len() mismatch (expected {cout})",
                dw.len()
            )));
        }
        let (p_u, cout_g_u, k_g_u, cout_u) = (
            u32::try_from(p).map_err(|_| bad("conv2d backward: P exceeds u32".to_string()))?,
            u32::try_from(cout_g)
                .map_err(|_| bad("conv2d backward: cout_g exceeds u32".to_string()))?,
            u32::try_from(k_g).map_err(|_| bad("conv2d backward: k_g exceeds u32".to_string()))?,
            u32::try_from(cout)
                .map_err(|_| bad("conv2d backward: cout exceeds u32".to_string()))?,
        );
        // 転置の行数（grid.y 上限）: col スライス `[K_g, P]`（行数 K_g）、db は `g` の n 番目 `[Cout, P]`（行数 Cout）。
        check_backward_weight_transpose_rows(k_g_u, cout_u, db.is_some())?;
        // 後続の GEMM（tiled。`k = P`）・転置・縮約が最初の起動の後で失敗しないよう先に確かめる。
        validate_tiled_k_bound(p_u)?;
        gemm.check_transpose_entry()?;
        check_conv_backward_g_alignment(ConvBackwardPart::Weight, g_offset, p, k_g, cout_g)?;
        if !Arc::ptr_eq(reduce.stream(), &self.stream) || !Arc::ptr_eq(gemm.stream(), &self.stream)
        {
            return Err(CudaError::InvalidKernelConfig {
                detail: "conv2d backward weight: CudaIm2col, CudaGemm and CudaReduce must share one stream"
                    .to_string(),
            });
        }
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "conv2d backward device workspace is not graph-capturable".to_string(),
            });
        }
        let np = n_batch * p;

        let mut guard = self
            .conv_ws
            .lock()
            .map_err(|_| CudaError::InvalidKernelConfig {
                detail: "conv device workspace mutex poisoned".to_string(),
            })?;
        let ConvDeviceWorkspace {
            retire,
            col,
            col_t,
            dw_full,
            rows,
            ..
        } = &mut *guard;
        retire.begin_call(&self.stream);
        let ensured: Result<(), CudaError> = (|| {
            retire.grow_f32(&self.stream, col, numel_col)?;
            retire.grow_f32(&self.stream, col_t, k_g * p)?;
            retire.grow_f32(&self.stream, dw_full, n_batch * numel_w)?;
            if db.is_some() {
                retire.grow_f32(&self.stream, rows, np * cout)?;
            }
            Ok(())
        })();
        retire.finish_retire(&self.stream);
        ensured?;

        // (1) im2col（CU-1）。
        {
            let col_slot = slot_ref(col)?;
            let mut col_arg = CudaArgMut::View(col_slot.slice_mut(0..numel_col));
            self.launch_im2col_f32_into(input, in_shape, &mut col_arg, &col_shape, params)?;
        }
        let col_slot = slot_ref(col)?;
        let col_t_slot = slot_ref(col_t)?;
        let dw_full_slot = slot_ref(dw_full)?;

        // (2) `(n, g)` ごとに `dW_ng [Cout_g, K_g] = g_ng [Cout_g, P] · col_ngᵀ [P, K_g]`。
        let col_ng_len = k_g * p;
        let g_ng_len = cout_g * p;
        let w_ng_len = cout_g * k_g;
        // A（`g`）は確保全体（offset 0）から `sub` で切り出し、ビューと offset を一体で運ぶ（#4573）。範囲は
        // 上の `g_offset + numel_g <= g.len()` で検査済みのため、ループ内の `sub` は `Err` にならない
        // （最初の起動より後に失敗して部分書き込みを残さない）。
        let g_origin = BasedArg::storage(g);
        for ni in 0..n_batch {
            for gi in 0..groups {
                let ng = ni * groups + gi;
                {
                    let src = CudaArg::View(col_slot.slice(ng * col_ng_len..(ng + 1) * col_ng_len));
                    let mut dst = CudaArgMut::View(col_t_slot.slice_mut(0..col_ng_len));
                    gemm.launch_transpose_f32_into(&src, &mut dst, k_g_u, p_u)?;
                }
                let a = g_origin.sub(g_offset + ng * g_ng_len, g_ng_len)?;
                let b = CudaArg::View(col_t_slot.slice(0..col_ng_len));
                let mut c =
                    CudaArgMut::View(dw_full_slot.slice_mut(ng * w_ng_len..(ng + 1) * w_ng_len));
                gemm.launch_tiled_f32_resident(&a, &b, &mut c, cout_g_u, k_g_u, p_u)?;
            }
        }

        // (3) N 軸の縮約（`N == 1` は和を取らずコピー。ホストの `-0.0` 保存と一致）。
        let src = CudaArg::View(dw_full_slot.slice(0..n_batch * numel_w));
        if n_batch == 1 {
            dw.copy_from_dtod(&self.stream, &src)?;
        } else {
            reduce.launch_sum_axis_generic_into(&src, dw, 1, n_batch, numel_w)?;
        }

        // (4) db: `g` の n 番目 `[Cout, P]` を `[P, Cout]` へ並べ替えて `[N·P, Cout]` を作り、1 回で縮約する。
        if let Some(db) = db {
            let rows_slot = slot_ref(rows)?;
            for ni in 0..n_batch {
                let g_lo = g_offset + ni * cout * p;
                let src = g.view(g_lo..g_lo + cout * p);
                let mut dst =
                    CudaArgMut::View(rows_slot.slice_mut(ni * p * cout..(ni + 1) * p * cout));
                gemm.launch_transpose_f32_into(&src, &mut dst, cout_u, p_u)?;
            }
            let rows_arg = CudaArg::View(rows_slot.slice(0..np * cout));
            if np == 1 {
                db.copy_from_dtod(&self.stream, &rows_arg)?;
            } else {
                reduce.launch_sum_axis_generic_into(&rows_arg, db, 1, np, cout)?;
            }
        }
        Ok(())
    }

    /// 常駐チェーンの Conv2d backward の dX（イシュー #4503）。`out`（`[N, Cin, H, W]`）へ書く。
    /// 起動列は Tape 経路に対応する: 重みの転置（`W_gᵀ [K_g, Cout_g]`）→ `(n, g)` ごとの GEMM
    /// （`W_gᵀ · g_ng` → d_col）→ col2im（CU-2）。転置は丸めのないコピー、col2im は Tape と同じカーネルで、
    /// GEMM は dW と同じ根拠（`launch_tiled_f32_resident` を実際の offset で）。d_col はワークスペースの
    /// `col` スロットを再利用する（dX では im2col を使わない）。`g` の整列（[`check_conv_backward_g_alignment`]）・
    /// capture・長さの扱いは [`Self::launch_conv2d_backward_weight`] と同じ。
    pub(crate) fn launch_conv2d_backward_input(
        &self,
        args: ConvBackwardInputArgs<'_>,
        out: &mut CudaStorage,
    ) -> Result<(), CudaError> {
        let ConvBackwardInputArgs {
            gemm,
            weight,
            weight_offset,
            weight_shape,
            g,
            g_offset,
            g_shape,
            input_shape,
            params,
        } = args;
        let bad = |detail: String| CudaError::InvalidIm2colShape { detail };
        let ConvBackwardDims {
            n_batch,
            groups,
            k_g,
            p,
            cout,
            cout_g,
            numel_w,
            numel_in,
            numel_g,
            col_shape,
            numel_col,
        } = derive_backward_dims(input_shape, g_shape, Some(weight_shape), params)?;
        if n_batch == 0 || cout == 0 || numel_in == 0 || p == 0 {
            return Err(bad(
                "conv2d backward input: empty shapes must be handled by the caller".to_string(),
            ));
        }
        if out.len() != numel_in {
            return Err(bad(format!(
                "conv2d backward input: out.len()={} (expected {numel_in})",
                out.len()
            )));
        }
        if weight_offset
            .checked_add(numel_w)
            .is_none_or(|e| e > weight.len())
            || g_offset.checked_add(numel_g).is_none_or(|e| e > g.len())
        {
            return Err(bad(
                "conv2d backward input: weight/g range exceeds backing buffer".to_string(),
            ));
        }
        let (p_u, cout_g_u, k_g_u) = (
            u32::try_from(p).map_err(|_| bad("conv2d backward: P exceeds u32".to_string()))?,
            u32::try_from(cout_g)
                .map_err(|_| bad("conv2d backward: cout_g exceeds u32".to_string()))?,
            u32::try_from(k_g).map_err(|_| bad("conv2d backward: k_g exceeds u32".to_string()))?,
        );
        // 重みの転置 `W_g [Cout_g, K_g]` の行数は Cout_g。
        if !crate::transpose::transpose_rows_fit_grid_y_limit(cout_g_u) {
            return Err(CudaError::InvalidKernelConfig {
                detail: format!(
                    "conv2d backward input: transpose rows cout_g={cout_g_u} exceed grid.y limit"
                ),
            });
        }
        validate_tiled_k_bound(cout_g_u)?;
        gemm.check_transpose_entry()?;
        check_conv_backward_g_alignment(ConvBackwardPart::Input, g_offset, p, k_g, cout_g)?;
        if !Arc::ptr_eq(gemm.stream(), &self.stream) {
            return Err(CudaError::InvalidKernelConfig {
                detail: "conv2d backward input: CudaIm2col and CudaGemm must share one stream"
                    .to_string(),
            });
        }
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "conv2d backward device workspace is not graph-capturable".to_string(),
            });
        }

        let mut guard = self
            .conv_ws
            .lock()
            .map_err(|_| CudaError::InvalidKernelConfig {
                detail: "conv device workspace mutex poisoned".to_string(),
            })?;
        let ConvDeviceWorkspace {
            retire, col, w_t, ..
        } = &mut *guard;
        retire.begin_call(&self.stream);
        let ensured: Result<(), CudaError> = (|| {
            retire.grow_f32(&self.stream, col, numel_col)?;
            retire.grow_f32(&self.stream, w_t, numel_w)?;
            Ok(())
        })();
        retire.finish_retire(&self.stream);
        ensured?;

        let w_g_len = cout_g * k_g;
        // (1) 全 group の `W_gᵀ`（転置のみ。丸めなし）。
        {
            let w_t_slot = slot_ref(w_t)?;
            for gi in 0..groups {
                let src =
                    weight.view(weight_offset + gi * w_g_len..weight_offset + (gi + 1) * w_g_len);
                let mut dst =
                    CudaArgMut::View(w_t_slot.slice_mut(gi * w_g_len..(gi + 1) * w_g_len));
                gemm.launch_transpose_f32_into(&src, &mut dst, cout_g_u, k_g_u)?;
            }
        }
        let w_t_slot = slot_ref(w_t)?;
        let d_col_slot = slot_ref(col)?;
        // A（`W_gᵀ`）はワークスペースのスロット（確保の先頭 = offset 0）から `sub` で切り出す（#4573）。範囲は
        // `grow_f32(w_t, numel_w)` 済みで `gi * w_g_len + w_g_len <= numel_w`、ループ内の `sub` は `Err` にならない。
        let w_t_origin = BasedArg::whole(w_t_slot);

        // (2) `d_col_ng [K_g, P] = W_gᵀ [K_g, Cout_g] · g_ng [Cout_g, P]`。
        let g_ng_len = cout_g * p;
        let col_ng_len = k_g * p;
        for ni in 0..n_batch {
            for gi in 0..groups {
                let ng = ni * groups + gi;
                let a = w_t_origin.sub(gi * w_g_len, w_g_len)?;
                let b_off = g_offset + ng * g_ng_len;
                let b = g.view(b_off..b_off + g_ng_len);
                let mut c =
                    CudaArgMut::View(d_col_slot.slice_mut(ng * col_ng_len..(ng + 1) * col_ng_len));
                gemm.launch_tiled_f32_resident(&a, &b, &mut c, k_g_u, p_u, cout_g_u)?;
            }
        }

        // (3) col2im（CU-2）。
        let d_col = CudaArg::View(d_col_slot.slice(0..numel_col));
        let mut out_arg = out.as_arg_mut();
        self.launch_col2im_f32_into(&d_col, &col_shape, &mut out_arg, input_shape, params)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// #4573: `k_g == 0` かつ出力が空でない場合だけ拒否する（空出力は従来どおり拒否しない）。
    #[test]
    fn forward_k_g_nonempty_rejects_only_nonempty_output() {
        assert!(matches!(
            check_forward_k_g_nonempty(8, 0),
            Err(CudaError::UnsupportedLaunchLayout { .. })
        ));
        assert!(check_forward_k_g_nonempty(0, 0).is_ok());
        assert!(check_forward_k_g_nonempty(8, 4).is_ok());
    }

    /// #4573: `k_g == 0` の拒否が、長さ検査・`i32` 上限・転置 grid.y・`k` 上限・転置カーネル検査より前に
    /// 呼ばれていること（ソース上の呼び出し位置の棚卸し。直接の呼び出し元に別のエラーが先に返らない）。
    #[test]
    fn forward_k_g_check_precedes_other_launch_checks() {
        let src = include_str!("im2col.rs");
        let start = src.find("fn launch_conv2d_forward(").expect("fn");
        let body = &src[start..];
        let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let k_g = at("check_forward_k_g_nonempty(numel_out");
        for later in [
            "if input.len() != numel_in",
            "validate_i32_bound(numel_col",
            "validate_tiled_k_bound(k_g_u)",
            "gemm.check_transpose_entry()",
        ] {
            assert!(k_g < at(later), "k_g check must precede `{later}`");
        }
    }

    /// #4573: db なしの dW は大きな `cout`（転置 grid.y 上限を 1 超える行数）を拒否しない。db ありは拒否する。
    /// `k_g` の超過は db に関係なく拒否する。
    #[test]
    fn backward_weight_transpose_rows_checks_cout_only_with_db() {
        let over = 2_097_121u32; // 65_535 * 32 + 1（grid.y 上限を 1 超える）
        assert!(check_backward_weight_transpose_rows(8, over, false).is_ok());
        assert!(matches!(
            check_backward_weight_transpose_rows(8, over, true),
            Err(CudaError::InvalidKernelConfig { .. })
        ));
        for has_db in [false, true] {
            assert!(matches!(
                check_backward_weight_transpose_rows(over, 8, has_db),
                Err(CudaError::InvalidKernelConfig { .. })
            ));
            assert!(check_backward_weight_transpose_rows(8, 8, has_db).is_ok());
        }
    }

    /// bias なしで重みの offset が 4 要素境界でなく、ホストが Pipeline を選ぶ形状（`P`・`K_g` とも 4 の倍数）の
    /// ときだけ、起動前に `UnsupportedLaunchLayout` で拒否する（staging は採らない。所有者決定 2026-11-28）。
    #[test]
    fn check_conv_weight_alignment_rejects_only_unaligned_pipeline_no_bias() {
        let rejected = |bias, off, p, k| {
            matches!(
                check_conv_weight_alignment(bias, off, p, k),
                Err(CudaError::UnsupportedLaunchLayout { .. })
            )
        };
        for off in [1usize, 2, 3, 5, 1023] {
            assert!(rejected(false, off, 8, 4), "off={off}");
        }
        // 4 の倍数の offset は通す。
        for off in [0usize, 4, 8, 1024] {
            assert!(!rejected(false, off, 8, 4), "off={off}");
        }
        // Pipeline を選ばない形状（Classic のまま）はホストと一致するため通す。
        assert!(!rejected(false, 3, 6, 4));
        assert!(!rejected(false, 3, 8, 6));
        // bias あり経路は重みを転置で写すため offset に依らない。
        assert!(!rejected(true, 3, 8, 4));
    }

    #[test]
    fn validate_i32_bound_rejects_exceeding_i32_max() {
        let err = validate_i32_bound(i32::MAX as usize + 1, "h_in").unwrap_err();
        assert!(matches!(err, CudaError::Im2colSizeLimitExceeded { .. }));
    }

    #[test]
    fn validate_i32_bound_accepts_i32_max() {
        assert!(validate_i32_bound(i32::MAX as usize, "h_in").is_ok());
    }

    #[test]
    fn checked_numel_rejects_overflow() {
        let err = checked_numel(&[usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, CudaError::InvalidIm2colShape { .. }));
    }

    #[test]
    fn checked_numel_computes_product() {
        assert_eq!(checked_numel(&[2, 3, 4]).unwrap(), 24);
    }

    #[test]
    fn launch_shape_derive_rejects_p_axis_mismatch() {
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // in_shape [1,1,4,4] -> h_out=w_out=3 -> P=9 (kernel=2,stride=1).
        // p=1 を渡して意図的に不一致を起こす。
        let err = LaunchShape::derive(&[1, 1, 4, 4], 1, 4, 1, &params).unwrap_err();
        assert!(matches!(err, CudaError::InvalidIm2colShape { .. }));
    }

    #[test]
    fn launch_shape_derive_accepts_consistent_shape() {
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // in_shape [1,1,4,4] -> h_out=w_out=3 -> P=9.
        let shape = LaunchShape::derive(&[1, 1, 4, 4], 1, 4, 9, &params).unwrap();
        assert_eq!(shape.h_out, 3);
        assert_eq!(shape.w_out, 3);
        assert_eq!(shape.p, 9);
    }

    /// イシュー #1767: 1d 形状（`Var::conv1d` が reshape する
    /// `[N, Cin, 1, L]`・`kernel=[1, k]`）でも `h_out=1`（`H` 軸自体が
    /// 1・`kh=1`・`sh=1`・`dh=1` のため `conv_out_len` は常に 1 を
    /// 返す）・`w_out=lout`・`P=w_out` が正しく導出されることを、
    /// stride／padding／dilation を伴う非自明な値で確認する
    /// （driver 非接触）。
    #[test]
    fn launch_shape_derive_handles_1d_shape() {
        let params = Conv2dParams::new([1, 3], [1, 2], [0, 1], [1, 2], 1).unwrap();
        // L=9, k=3, stride=2, padding=1, dilation=2 ->
        // lout = floor((9 + 2*1 - 2*(3-1) - 1) / 2) + 1 = floor(6/2)+1 = 4.
        let in_shape = [1usize, 1, 1, 9];
        let shape = LaunchShape::derive(&in_shape, 1, 3, 4, &params).unwrap();
        assert_eq!(shape.h_out, 1);
        assert_eq!(shape.w_out, 4);
        assert_eq!(shape.p, 4);
        assert_eq!(shape.h_in, 1);
        assert_eq!(shape.kh, 1);
        assert_eq!(shape.sh, 1);
        assert_eq!(shape.ph, 0);
        assert_eq!(shape.dh, 1);
    }

    /// 1d 形状でも `P` 軸不整合（`h_out*w_out != p`）は 2d と同じ経路で
    /// 拒否される（`launch_shape_derive_rejects_p_axis_mismatch` の 1d
    /// 版。driver 非接触）。
    #[test]
    fn launch_shape_derive_rejects_1d_p_axis_mismatch() {
        let params = Conv2dParams::new([1, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // in_shape [1,1,1,4] -> w_out=3 -> 正しい p=3 のところに 1 を渡す。
        let err = LaunchShape::derive(&[1, 1, 1, 4], 1, 4, 1, &params).unwrap_err();
        assert!(matches!(err, CudaError::InvalidIm2colShape { .. }));
    }

    // 常駐入口 `launch_im2col_f32_into`／`launch_conv2d_forward` が使う再検査（イシュー #4502）。
    // driver に触れない（CI で実行可能）。

    fn p22() -> Conv2dParams {
        Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap()
    }

    #[test]
    fn validate_im2col_launch_accepts_consistent_shapes() {
        // in [1,1,3,3], k=2 -> out [1,1,4,4]（k_g=1*2*2, P=2*2）。
        assert!(validate_im2col_launch(&[1, 1, 3, 3], &[1, 1, 4, 4], &p22()).is_ok());
    }

    #[test]
    fn validate_im2col_launch_rejects_wrong_rank_without_panicking() {
        let e = validate_im2col_launch(&[1, 1, 3], &[1, 1, 4, 4], &p22()).unwrap_err();
        assert!(matches!(e, CudaError::InvalidIm2colShape { .. }));
        let e = validate_im2col_launch(&[1, 1, 3, 3], &[1, 4, 4], &p22()).unwrap_err();
        assert!(matches!(e, CudaError::InvalidIm2colShape { .. }));
    }

    #[test]
    fn validate_im2col_launch_rejects_group_and_axis_mismatches() {
        // groups が cin を割り切らない / groups == 0 / cin_g == 0。
        for out in [[1usize, 2, 4, 4], [1, 0, 4, 4]] {
            let e = validate_im2col_launch(&[1, 3, 3, 3], &out, &p22()).unwrap_err();
            assert!(matches!(e, CudaError::InvalidIm2colShape { .. }), "{out:?}");
        }
        let e = validate_im2col_launch(&[1, 0, 3, 3], &[1, 1, 0, 4], &p22()).unwrap_err();
        assert!(matches!(e, CudaError::InvalidIm2colShape { .. }));
        // k_g 不一致 / N 不一致 / P 不一致。
        for out in [[1usize, 1, 5, 4], [2, 1, 4, 4], [1, 1, 4, 5]] {
            let e = validate_im2col_launch(&[1, 1, 3, 3], &out, &p22()).unwrap_err();
            assert!(matches!(e, CudaError::InvalidIm2colShape { .. }), "{out:?}");
        }
    }
    // 常駐 backward（イシュー #4503）が使う driver 非接触の検査。

    #[test]
    fn check_conv_backward_g_alignment_rejects_only_unaligned_pipeline_shapes() {
        use ConvBackwardPart::{Input, Weight};
        let rejected = |part, off, p, k_g, cout_g| {
            matches!(
                check_conv_backward_g_alignment(part, off, p, k_g, cout_g),
                Err(CudaError::UnsupportedLaunchLayout { .. })
            )
        };
        // dW は P・K_g、dX は P・Cout_g が 4 の倍数のときだけ Pipeline。
        for off in [1usize, 2, 3, 5, 1023] {
            assert!(rejected(Weight, off, 8, 4, 3), "dW off={off}");
            assert!(rejected(Input, off, 8, 3, 4), "dX off={off}");
        }
        for off in [0usize, 4, 8, 1024] {
            assert!(!rejected(Weight, off, 8, 4, 3), "dW off={off}");
            assert!(!rejected(Input, off, 8, 3, 4), "dX off={off}");
        }
        // Pipeline を選ばない形状（Classic のまま）はホストと一致するため通す。
        assert!(!rejected(Weight, 3, 6, 4, 4));
        assert!(!rejected(Weight, 3, 8, 6, 4));
        assert!(!rejected(Input, 3, 6, 4, 4));
        assert!(!rejected(Input, 3, 8, 4, 6));
        // dW の判定は Cout_g に、dX の判定は K_g に依らない。
        assert!(!rejected(Weight, 3, 8, 6, 4));
        assert!(!rejected(Input, 3, 8, 4, 6));
    }

    #[test]
    fn derive_backward_dims_accepts_consistent_shapes_and_rejects_mismatches() {
        // in [2, 4, 3, 3]・k=2・groups=2・Cout=6 → g [2, 6, 2, 2]（P=4・K_g=2*2*2=8・Cout_g=3）。
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 2).unwrap();
        let d = derive_backward_dims(&[2, 4, 3, 3], &[2, 6, 2, 2], Some(&[6, 2, 2, 2]), &params)
            .unwrap();
        assert_eq!(
            (d.n_batch, d.groups, d.k_g, d.p, d.cout, d.cout_g, d.numel_w),
            (2, 2, 8, 4, 6, 3, 48)
        );
        assert_eq!(d.col_shape, [2, 2, 8, 4]);
        assert_eq!(d.numel_col, 2 * 2 * 8 * 4);
        // weight の shape 不一致 / g の shape 不一致 / Cout が groups で割れない / rank。
        let bad = |in_s: &[usize], g_s: &[usize], w: Option<&[usize]>| {
            matches!(
                derive_backward_dims(in_s, g_s, w, &params),
                Err(CudaError::InvalidIm2colShape { .. })
            )
        };
        assert!(bad(&[2, 4, 3, 3], &[2, 6, 2, 2], Some(&[6, 4, 2, 2])));
        assert!(bad(&[2, 4, 3, 3], &[2, 6, 3, 3], None));
        assert!(bad(&[2, 4, 3, 3], &[2, 5, 2, 2], None));
        assert!(bad(&[2, 4, 3], &[2, 6, 2, 2], None));
        assert!(bad(&[2, 4, 3, 3], &[2, 6, 2], None));
    }

    /// カーネルがパディング後の入力より大きい形状・空間 0 は shape 導出（`im2col_out_shape`）が拒否するため、
    /// `P == 0` は通常は到達しない。`ops.rs` の `P == 0` 早期 return は多層防御（PR #4570 指摘）。
    #[test]
    fn derive_backward_dims_rejects_oversized_kernel_and_empty_spatial() {
        let params = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
        for (in_s, g_s) in [([1, 1, 2, 2], [1, 2, 0, 0]), ([1, 1, 0, 4], [1, 2, 0, 2])] {
            let r = derive_backward_dims(&in_s, &g_s, Some(&[2, 1, 3, 3]), &params);
            assert!(matches!(r, Err(CudaError::InvalidIm2colShape { .. })));
        }
    }

    /// col2im の常駐入口・ホスト入口が共有する再検査（`cin_g == 0` を含む。CU-2 の監査条件）。
    #[test]
    fn validate_im2col_launch_covers_col2im_shape_checks() {
        // col2im では `col_shape` が `out_shape` 側、`input_shape` が `in_shape` 側。
        assert!(validate_im2col_launch(&[1, 1, 3, 3], &[1, 1, 4, 4], &p22()).is_ok());
        let e = validate_im2col_launch(&[1, 0, 3, 3], &[1, 1, 0, 4], &p22()).unwrap_err();
        assert!(matches!(e, CudaError::InvalidIm2colShape { .. }));
        let e = validate_im2col_launch(&[1, 1, 3], &[1, 1, 4, 4], &p22()).unwrap_err();
        assert!(matches!(e, CudaError::InvalidIm2colShape { .. }));
    }

    /// #4592: dW の GEMM（`m = Cout_g`）が grid.y 上限を超える `Cout_g` の閾値を固定する（GPU を使わない）。
    /// tiled GEMM（Classic・Pipeline 64×64）の BM は 64 で、grid.y = `m.div_ceil(64)` が 65_535 を
    /// 超えるのは `Cout_g >= 65_535 * 64 + 1`。Pipeline 128×64 は `n, k >= 1024` のときだけ選ばれ、
    /// `m * k <= i32::MAX` により m が上限に届かないので到達不能。§25.8 の「200 万超」は転置（tile 32）の
    /// 上限 `65_535 * 32` で、GEMM の上限ではない。`tests/conv2d_backward_device_real_device.rs` の
    /// #4592 のテストの定数（`GEMM_GRID_Y_LIMIT_M`・`TRANSPOSE_ROWS_LIMIT`）はこの値に対応する。
    /// 定数が変わってここが落ちたら、実機テストの形状を見直す。
    #[test]
    fn dw_gemm_grid_y_limit_constants_4592() {
        use crate::gemm::{TILED_PIPELINE_128X64_MIN_K, TILED_PIPELINE_128X64_MIN_N};
        use crate::kernels::TILED_F32_BM;
        use crate::kernels_tiled_pipeline::TP_BM;
        use crate::kernels_tiled_pipeline_128x64::TP128_BM;
        use crate::kernels_transpose::TRANSPOSE_TILE;
        use crate::transpose::MAX_GRID_DIM_Y;
        assert_eq!(MAX_GRID_DIM_Y, 65_535);
        assert_eq!(TILED_F32_BM, 64);
        assert_eq!(TP_BM, 64);
        let limit_m = (MAX_GRID_DIM_Y * TILED_F32_BM) as usize;
        assert_eq!(limit_m, 4_194_240);
        assert_eq!(
            limit_m.div_ceil(TILED_F32_BM as usize) as u32,
            MAX_GRID_DIM_Y
        );
        assert!((limit_m + 1).div_ceil(TILED_F32_BM as usize) as u32 > MAX_GRID_DIM_Y);
        // 転置の上限（bias あり dW の起動前検査）。実際に使うタイル定数から導く。実機テストの
        // `TRANSPOSE_TILE`（32）・`TRANSPOSE_ROWS_LIMIT` はこの値の写しなので、タイルが変わると
        // ここが落ちる。
        assert_eq!(TRANSPOSE_TILE, 32);
        assert_eq!((MAX_GRID_DIM_Y * TRANSPOSE_TILE) as usize, 2_097_120);
        // 128×64 は m*k <= i32::MAX から上限に届かない。
        let min_k = TILED_PIPELINE_128X64_MIN_K.expect("128x64 は k 下限を持つ") as usize;
        assert!(TILED_PIPELINE_128X64_MIN_N.is_some());
        assert!(
            (i32::MAX as usize) / min_k < (MAX_GRID_DIM_Y * TP128_BM) as usize,
            "128x64 の grid.y が上限に届く構成が生じた。#4592 の実機テストに 128x64 を足す"
        );
    }
}
