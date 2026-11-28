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
use fandhe_ai_tensor_core::{Conv2dParams, UnaryElementwiseOp, conv_out_len, im2col_out_shape};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::elementwise::CudaElementwise;
use crate::error::CudaError;
use crate::gemm::{CudaGemm, validate_tiled_k_bound};
use crate::kernels_im2col::{self, IM2COL_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut, CudaStorage, readback};
use crate::nvrtc::compile_ptx;
use crate::pool::CudaAllocator;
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

        let groups = col_shape[1];
        let k_g = col_shape[2];
        let p = col_shape[3];
        let shape = LaunchShape::derive(input_shape, groups, k_g, p, params)?;
        let numel_i = validate_i32_bound(numel_out, "numel_out")?;

        self.with_driver_call(|| {
            let col_dev = self.stream.clone_htod(d_col)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel_out)?;

            let cfg = LaunchConfig {
                grid_dim: ((numel_out as u32).div_ceil(IM2COL_BLOCK_DIM), 1, 1),
                block_dim: (IM2COL_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `col_dev` は `numel_col` 要素の H2D 済みバッファ
            // （直上の長さ検証でホストスライスと一致することを確認
            // 済み）。`out_dev` は `numel_out` 要素確保済みでカーネルは
            // `idx < numel`（REQ-8）を維持したまま各出力要素を 1 回
            // だけ書く（atomic 不使用・1 スレッド 1 出力要素の入力位置
            // 定常走査）。`d_col` への読み出し添字（`col_idx`）は
            // カーネル内で `0 <= oh < h_out`・`0 <= ow < w_out` を
            // 検査してから計算するため範囲外読み出しはない
            // （`kernels_im2col.rs::COL2IM_F32` 参照）。
            unsafe {
                self.stream
                    .launch_builder(&self.col2im_f32)
                    .arg(&col_dev)
                    .arg(&mut out_dev.as_view_mut())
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
            readback(&self.stream, &out_dev.as_view())
        })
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
    /// （ワークスペースのアドレスを Graph へ焼き込む設計は #4503 以降）。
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
        // `k_g == 0`（出力は空でない）は Tape・CPU では k=0 の GEMM（ゼロ＋bias）だが、本経路は k=0 の
        // 起動列を持たない。ワークスペース確保・最初の起動より前に `UnsupportedLaunchLayout` で拒否する
        // （`ops.rs::conv2d_forward_device_core` と同じ判定の多層防御。#4563 R6）。
        if k_g == 0 {
            return Err(CudaError::UnsupportedLaunchLayout {
                detail: "conv2d forward: K_g == 0 with non-empty output is not supported"
                    .to_string(),
            });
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
        let mut out_pre_slot = if relu { Some(slot_ref(out_pre)?) } else { None };
        // 各 `(n, g)` の GEMM。Relu ありは活性化前の値を `out_pre` へ書き、最後にまとめて Relu。
        for ni in 0..n_batch {
            for gi in 0..g {
                let ng = ni * g + gi;
                let w_lo = gi * w_g_len;
                let a = weight.view(weight_offset + w_lo..weight_offset + w_lo + w_g_len);
                let b = CudaArg::View(col_slot.slice(ng * col_ng_len..(ng + 1) * col_ng_len));
                let range = ng * out_ng_len..(ng + 1) * out_ng_len;
                let mut c = match out_pre_slot.as_deref_mut() {
                    Some(s) => CudaArgMut::View(s.slice_mut(range)),
                    None => out.view_mut(range),
                };
                gemm.launch_tiled_f32_resident(
                    &a,
                    weight_offset + w_lo,
                    &b,
                    &mut c,
                    cout_g_u,
                    p_u,
                    k_g_u,
                )?;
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
#[cfg(test)]
mod tests {
    use super::*;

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
}
