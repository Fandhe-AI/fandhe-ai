//! elementwise（`add`／`mul`／`relu`／`exp`／`tanh`）の起動 API（NVRTC
//! コンパイル・保持・実行。イシュー #599）。
//!
//! `gemm.rs::CudaGemm` と同じ構成方針を踏襲する: `CudaElementwise::new` が
//! `CudaDevice` から全カーネル（add／mul／relu／exp／tanh に加え where・
//! masked_fill・ReLU マスク選択）を一括 NVRTC コンパイルして保持し、以降は
//! `run_*_f32` へホスト側スライスを渡すだけで GPU 実行できる（H2D 転送 →
//! 起動 → 同期 → D2H 転送を内部で完結させる）。カーネルソース自体は
//! `kernels_elementwise.rs`（NVRTC 文字列埋め込み）に閉じ込め、本モジュール
//! はコンパイル結果（`CudaFunction`）の保持とメモリ転送・起動手続きのみを
//! 扱う（`gemm.rs` 冒頭コメントと同じ責務分離）。
//!
//! `ops.rs::CudaBackendOps` から `BackendOps::add`／`mul`／`relu`／`exp`／
//! `tanh` の実装として呼ばれる。ブロードキャスト対応（NumPy 互換）は
//! `ops.rs` 側が `Tensor::broadcast_with` → `contiguous()` で同一 shape の
//! 密なバッファへ実体化してから本モジュールへ渡す契約（本モジュール自体は
//! 同一長バッファの 1:1 演算のみを扱う。`kernels_elementwise.rs` 冒頭
//! コメント「ブロードキャスト」参照）。

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use fandhe_ai_tensor_core::{BinaryElementwiseOp, UnaryElementwiseOp};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::kernels_elementwise::{self, EW_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut};
use crate::nvrtc::compile_ptx;
use crate::pool::CudaAllocator;

// 常駐チェーンの CrossEntropy（イシュー #4364）。非公開の起動プリミティブ `launch_three_buffer_resident`
// を使うため子モジュールにしている（`cross_entropy.rs` 冒頭参照）。
pub(crate) mod cross_entropy;
// 常駐チェーンの Embedding（イシュー #4506）。同じく非公開の起動プリミティブを使う子モジュール。
pub(crate) mod embedding;
// 常駐チェーンの softmax VJP（イシュー #4578。MHA backward 用）。同じく非公開の起動プリミティブを使う
// 子モジュール。本番の呼び出し元（ops.rs）は #4579 で入るため、それまで dead code にならないよう
// `cfg(test)` で外している（`#[allow(dead_code)]` で黙らせない）。#4579 で結線するときに外す。
#[cfg(test)]
pub(crate) mod softmax_vjp;

/// elementwise 演算 1 回あたりのブロック次元（1 次元、`EW_BLOCK_DIM` 幅）。
const EW_BLOCK: (u32, u32, u32) = (EW_BLOCK_DIM, 1, 1);

/// `a_len`／`b_len` が一致し、かつ `i32::MAX` に収まることを検証する
/// （二項演算向け）。
///
/// カーネル引数 `int numel` は C の 32bit 符号付き整数のため、GEMM の
/// `gemm.rs::validate_gemm_dims` と同じ理由で起動前に上限を検査する
/// （OWASP A03。`.claude/rules/security.md`）。`pub(crate)`:
/// 実機非依存の単体テスト（本ファイル末尾 `#[cfg(test)]`）から直接呼べる
/// よう公開範囲をクレート内に限定する。
pub(crate) fn validate_elementwise_binary_dims(
    a_len: usize,
    b_len: usize,
) -> Result<(), CudaError> {
    if a_len != b_len {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!("elementwise length mismatch: a_len={a_len}, b_len={b_len}"),
        });
    }
    validate_elementwise_len(a_len)
}

/// `cond_len`／`a_len`／`b_len` が全て一致し、かつ `i32::MAX` に収まる
/// ことを検証する（3 入力演算〈`where_cond`〉向け。イシュー #1637）。
/// `validate_elementwise_binary_dims` の 3 項版。
pub(crate) fn validate_elementwise_ternary_dims(
    cond_len: usize,
    a_len: usize,
    b_len: usize,
) -> Result<(), CudaError> {
    if cond_len != a_len || cond_len != b_len {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!(
                "elementwise length mismatch: cond_len={cond_len}, a_len={a_len}, b_len={b_len}"
            ),
        });
    }
    validate_elementwise_len(cond_len)
}

/// 単項演算向け: 長さが `i32::MAX` に収まることのみを検証する。
pub(crate) fn validate_elementwise_len(len: usize) -> Result<(), CudaError> {
    if len > i32::MAX as usize {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!(
                "elementwise numel must fit in i32 (kernel argument type): numel={len}"
            ),
        });
    }
    Ok(())
}

/// `numel` に対し `EW_BLOCK` を `div_ceil` で包含するグリッド次元を構築する
/// （`gemm.rs::launch_config` と同じ「末尾ブロックの余剰スレッドはカーネル
/// 内境界チェックに委ねる」契約。REQ-8）。
pub(crate) fn elementwise_launch_config(numel: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (numel.div_ceil(EW_BLOCK.0), 1, 1),
        block_dim: EW_BLOCK,
        shared_mem_bytes: 0,
    }
}

/// 活性化 forward／backward カーネルの遅延キャッシュ（`activation_kernels` が埋める。
/// 片方の失敗で成功済みの側を捨てないよう別々に保持する）。
struct ActivationKernels<T = CudaFunction> {
    fwd: Option<T>,
    bwd: Option<T>,
}

impl<T> Default for ActivationKernels<T> {
    fn default() -> Self {
        Self {
            fwd: None,
            bwd: None,
        }
    }
}

impl<T: Clone> ActivationKernels<T> {
    /// 未初期化の側だけ `init_*` で初期化し、組を返す。成功済みの側は再初期化しない
    /// （コンパイル・ロードの注入点。実機なしで呼び出し回数をテストできるよう分離）。
    fn get_or_init(
        &mut self,
        init_fwd: impl FnOnce() -> Result<T, CudaError>,
        init_bwd: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<(T, T), CudaError> {
        if self.fwd.is_none() {
            self.fwd = Some(init_fwd()?);
        }
        if self.bwd.is_none() {
            self.bwd = Some(init_bwd()?);
        }
        match (self.fwd.as_ref(), self.bwd.as_ref()) {
            (Some(f), Some(b)) => Ok((f.clone(), b.clone())),
            _ => Err(CudaError::InvalidElementwiseShape {
                detail: "activation kernels cache is incomplete".to_string(),
            }),
        }
    }
}

/// elementwise 5 カーネル（`add`／`mul`／`relu`／`exp`／`tanh`。いずれも
/// f32）のコンパイル済みハンドルを保持する。
///
/// `stream` は [`CudaDevice`] から `Arc` クローンで受け取る（`gemm.rs` の
/// 共有契約どおり）。`new` 時に 5 カーネルを一括コンパイルするのは
/// `nvrtc::compile_ptx` の呼び出し契約（`gemm.rs::CudaGemm` のドキュメント
/// コメント参照）を守るためであり、`run_*` 呼び出しのたびに再コンパイル
/// しない。
pub struct CudaElementwise {
    stream: Arc<CudaStream>,
    /// 構築元 `CudaDevice` の ordinal（イシュー #1349・codex-review P0
    /// 指摘・PR #1390 是正）。`Self::with_driver_call` が
    /// `context_cache::with_driver_call` を呼ぶ際のキーとして使う
    /// （`gemm.rs::CudaGemm::ordinal` と同じ役割）。
    ordinal: usize,
    /// 出力バッファのサイズクラス別プール（イシュー #1020・REQ-14）。
    /// `gemm.rs::CudaGemm::allocator` と同一の設計（`crate::pool` 冒頭
    /// コメント参照）。`context_cache::cached_allocator` 経由で
    /// `CudaGemm` と同じ `(ordinal, 既定 stream)` 単位プールを共有する。
    allocator: Arc<CudaAllocator>,
    add_f32: CudaFunction,
    mul_f32: CudaFunction,
    relu_f32: CudaFunction,
    exp_f32: CudaFunction,
    tanh_f32: CudaFunction,
    /// `torch.where` 相当（イシュー #1637）。`add_f32` 等と同じ NVRTC
    /// コンパイル済みハンドルを `new` 時に一括保持する。
    where_f32: CudaFunction,
    /// `torch.masked_fill` 相当（イシュー #1637）。
    masked_fill_f32: CudaFunction,
    /// ReLU マスク選択 `out = (mask > 0) ? g : +0.0`（イシュー #3221。
    /// `launch_relu_mask_select_resident` 専用。シグネチャは二項カーネルの
    /// `(a, b, out, numel)` の後ろへ `rows`・`cols`・`g_transposed` を足した形）。
    relu_mask_select_f32: CudaFunction,
    /// 常駐チェーンの活性化 forward／backward（イシュー #4371。`launch_activation_*_resident` 専用）。
    /// 初回利用（`activation_kernels`）まで NVRTC コンパイルを遅らせる。常駐 Sigmoid／Tanh を
    /// 使わない add・relu 等が初期化費用と初期化失敗の影響を受けないため。失敗は保持せず次回再試行する。
    activation_kernels: std::sync::Mutex<ActivationKernels>,
    /// 遅延コンパイル用（`activation_kernels` が使う）。
    lazy_context: Arc<cudarc::driver::CudaContext>,
    lazy_arch: String,
}

impl CudaElementwise {
    /// `device` 上で elementwise 5 カーネルを NVRTC コンパイルし保持する
    /// ハンドルを構築する。
    ///
    /// 手順: `kernels_elementwise::{EW_ADD_F32,EW_MUL_F32,EW_RELU_F32,
    /// EW_EXP_F32,EW_TANH_F32}` を `device.arch()` 向けに
    /// `nvrtc::compile_ptx` でコンパイル → `device.context().load_module()`
    /// → `load_function(...)`（`gemm.rs::CudaGemm::new` の naive/tiled
    /// 4 カーネルと同一手順）。コンパイル失敗（NVRTC 不在・構文エラー等）は
    /// `CudaError` として早期 return する（naive/tiled の 4 カーネルと同じ
    /// く `#include` を使わず全 compute capability で成立するため、
    /// WMMA(TF32) 系カーネルのような `Option` フィールド化・失敗の退避は
    /// 不要と判断した）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();

        let add_ptx = compile_ptx(kernels_elementwise::EW_ADD_F32, arch)?;
        let mul_ptx = compile_ptx(kernels_elementwise::EW_MUL_F32, arch)?;
        let relu_ptx = compile_ptx(kernels_elementwise::EW_RELU_F32, arch)?;
        let exp_ptx = compile_ptx(kernels_elementwise::EW_EXP_F32, arch)?;
        let tanh_ptx = compile_ptx(kernels_elementwise::EW_TANH_F32, arch)?;
        let where_ptx = compile_ptx(kernels_elementwise::EW_WHERE_F32, arch)?;
        let masked_fill_ptx = compile_ptx(kernels_elementwise::EW_MASKED_FILL_F32, arch)?;
        let relu_mask_select_ptx = compile_ptx(kernels_elementwise::EW_RELU_MASK_SELECT_F32, arch)?;

        let add_f32 = device
            .context()
            .load_module(add_ptx)?
            .load_function("ew_add_f32")?;
        let mul_f32 = device
            .context()
            .load_module(mul_ptx)?
            .load_function("ew_mul_f32")?;
        let relu_f32 = device
            .context()
            .load_module(relu_ptx)?
            .load_function("ew_relu_f32")?;
        let exp_f32 = device
            .context()
            .load_module(exp_ptx)?
            .load_function("ew_exp_f32")?;
        let tanh_f32 = device
            .context()
            .load_module(tanh_ptx)?
            .load_function("ew_tanh_f32")?;
        let where_f32 = device
            .context()
            .load_module(where_ptx)?
            .load_function("ew_where_f32")?;
        let masked_fill_f32 = device
            .context()
            .load_module(masked_fill_ptx)?
            .load_function("ew_masked_fill_f32")?;
        let relu_mask_select_f32 = device
            .context()
            .load_module(relu_mask_select_ptx)?
            .load_function("ew_relu_mask_select_f32")?;

        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            allocator,
            add_f32,
            mul_f32,
            relu_f32,
            exp_f32,
            tanh_f32,
            where_f32,
            masked_fill_f32,
            relu_mask_select_f32,
            activation_kernels: std::sync::Mutex::new(ActivationKernels::default()),
            lazy_context: device.context().clone(),
            lazy_arch: arch.to_string(),
        })
    }

    /// 活性化 forward／backward カーネルを初回のみコンパイルして返す（`new` では compile しない）。
    fn activation_kernels(&self) -> Result<(CudaFunction, CudaFunction), CudaError> {
        let mut g =
            self.activation_kernels
                .lock()
                .map_err(|_| CudaError::InvalidElementwiseShape {
                    detail: "activation kernels cache mutex poisoned".to_string(),
                })?;
        // forward・backward を別々にキャッシュする（後段失敗時も成功済みの側を保持。
        // [`ActivationKernels::get_or_init`]）。
        let ctx = &self.lazy_context;
        let arch = &self.lazy_arch;
        g.get_or_init(
            || {
                let ptx = compile_ptx(kernels_elementwise::EW_ACTIVATION_FWD_F32, arch)?;
                Ok(ctx
                    .load_module(ptx)?
                    .load_function("ew_activation_fwd_f32")?)
            },
            || {
                let ptx = compile_ptx(kernels_elementwise::EW_ACTIVATION_BWD_F32, arch)?;
                Ok(ctx
                    .load_module(ptx)?
                    .load_function("ew_activation_bwd_f32")?)
            },
        )
    }

    /// `CudaElementwise` の driver 呼び出し（H2D 転送・カーネル起動・
    /// D2H readback）を CUDA Graph capture 排他へ参加させる共通ヘルパー
    /// （`gemm.rs::CudaGemm::with_driver_call` と同じ設計。codex-review
    /// P0 指摘対応・PR #1390 是正）。
    ///
    /// `run_add_f32`／`run_relu_f32` 等の公開低レベル API は
    /// `CudaBackendOps`（`ops.rs`）を経由せず crate 外から直接呼び出せる
    /// ため、従来はこれらの呼び出しが `context_cache::begin_driver_call`
    /// の capture 排他検査を一切通らず、共有ストリームへ直接転送・確保・
    /// カーネル起動を発行していた（別スレッドが SGD capture 中でも
    /// 拒否されず、drain・拒否を迂回して一時バッファ等の無関係な操作が
    /// graph に混入しうる欠陥。codex-review 指摘）。本ヘルパーを
    /// `run_binary`／`run_unary`（全公開エントリの共通実装）の本体先頭で
    /// 呼ぶことで、直接構築・`ops.rs` 経由いずれの呼び出し経路でも同じ
    /// 排他区間を通るようにする。
    ///
    /// `ops.rs` 経由の呼び出しは外側の `with_driver_call` と二重に排他
    /// 区間へ入るが、`begin_driver_call` は同一スレッドからの再入を
    /// 拒否しない設計（`context_cache::begin_driver_call` doc コメント
    /// 参照）のため、二重の排他は安全側の重複であり挙動を変えない。
    fn with_driver_call<T>(
        &self,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        context_cache::with_driver_call(self.ordinal, f)
    }

    /// 二項演算共通の起動手続き（H2D → 起動 → 同期 → D2H）。
    ///
    /// `a.len() == 0`（呼び出し元の shape が空要素）の場合は `gemm.rs`
    /// の `m == 0 || n == 0` 早期 return と同じ理由（0 バイトデバイス確保を
    /// 一部 CUDA driver が拒否しうる）でカーネル起動自体を回避し、空の
    /// 結果を返す。
    fn run_binary(&self, func: &CudaFunction, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        validate_elementwise_binary_dims(a.len(), b.len())?;
        let numel = a.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // で本体（H2D・確保・起動・readback）全体を capture 排他へ参加
        // させる（`gemm_wmma.rs::CudaWmmaGemm::launch_f16_kernel` と同じ
        // 「1 回の呼び出しにまとめて包む」方式）。
        self.with_driver_call(|| {
            let a_dev = self.stream.clone_htod(a)?;
            let b_dev = self.stream.clone_htod(b)?;
            // イシュー #1020: 全カーネル（`ew_add_f32` 等）が
            // `if (idx < numel)` ガード内で `out[idx]` を必ず埋める
            // （`kernels_elementwise.rs` 参照）ため `alloc_uninit_f32` を使う。
            let mut out_dev = self.allocator.alloc_uninit_f32(numel)?;

            let cfg = elementwise_launch_config(numel as u32);
            let numel_i = numel as i32;

            // SAFETY: カーネル引数（a_dev/b_dev/out_dev・numel_i）は上記で
            // 検証済みの numel と 1:1 対応するデバイスバッファ長・値であり、
            // カーネル内の手動境界チェック（`if (idx < numel)`。
            // `kernels_elementwise.rs` 参照、REQ-8）と合わせて OOB 読み書きが
            // 起きない根拠とする。グリッド次元は `div_ceil` で numel を包含
            // するよう構築しており（`elementwise_launch_config`）、末尾ブロック
            // の余剰スレッドはカーネル内境界チェックで弾かれる。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut out_dev.as_view_mut())
                    .arg(&numel_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。プール割当ハンドル
            // （`PooledCudaHandle`。イシュー #1020）は `DevicePtr` を直接実装しない
            // ため、論理長ビュー（`as_view()`）を渡す。
            crate::memory::readback(&self.stream, &out_dev.as_view())
        })
    }

    /// 3 項演算共通の起動手続き（`where_cond` 専用。イシュー #1637）。
    /// [`Self::run_binary`] と同一構造で入力が 1 本増えただけ。
    fn run_ternary(
        &self,
        func: &CudaFunction,
        cond: &[f32],
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        validate_elementwise_ternary_dims(cond.len(), a.len(), b.len())?;
        let numel = cond.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        self.with_driver_call(|| {
            let cond_dev = self.stream.clone_htod(cond)?;
            let a_dev = self.stream.clone_htod(a)?;
            let b_dev = self.stream.clone_htod(b)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel)?;

            let cfg = elementwise_launch_config(numel as u32);
            let numel_i = numel as i32;

            // SAFETY: run_binary と同一の根拠（デバイスバッファ長は
            // numel と 1:1 対応・カーネル内 `if (idx < numel)` 境界検査。
            // REQ-8）。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&cond_dev)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut out_dev.as_view_mut())
                    .arg(&numel_i)
                    .launch(cfg)?;
            }
            crate::memory::readback(&self.stream, &out_dev.as_view())
        })
    }

    /// 二項＋スカラー演算共通の起動手続き（`masked_fill` 専用。イシュー
    /// #1637）。`value`（`f32` スカラー）はカーネル引数として `x`／
    /// `mask` の後・`out` の前に渡す（`kernels_elementwise::
    /// EW_MASKED_FILL_F32` の引数順と一致させる）。
    fn run_binary_scalar(
        &self,
        func: &CudaFunction,
        x: &[f32],
        mask: &[f32],
        value: f32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_elementwise_binary_dims(x.len(), mask.len())?;
        let numel = x.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        self.with_driver_call(|| {
            let x_dev = self.stream.clone_htod(x)?;
            let mask_dev = self.stream.clone_htod(mask)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel)?;

            let cfg = elementwise_launch_config(numel as u32);
            let numel_i = numel as i32;

            // SAFETY: run_binary と同一の根拠。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&x_dev)
                    .arg(&mask_dev)
                    .arg(&value)
                    .arg(&mut out_dev.as_view_mut())
                    .arg(&numel_i)
                    .launch(cfg)?;
            }
            crate::memory::readback(&self.stream, &out_dev.as_view())
        })
    }

    /// 条件テンソルによる要素選択（`torch.where` 相当。イシュー #1637）。
    /// `cond`／`a`／`b` は同一長であること。
    pub fn run_where_f32(&self, cond: &[f32], a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_ternary(&self.where_f32, cond, a, b)
    }

    /// マスク位置を定数で置換する（`torch.masked_fill` 相当。イシュー
    /// #1637）。`x`／`mask` は同一長であること。
    pub fn run_masked_fill_f32(
        &self,
        x: &[f32],
        mask: &[f32],
        value: f32,
    ) -> Result<Vec<f32>, CudaError> {
        self.run_binary_scalar(&self.masked_fill_f32, x, mask, value)
    }

    /// 単項演算共通の起動手続き。[`Self::run_binary`] と同一構造。
    ///
    /// `payload`: `numel` の後ろへ順序どおり追加するスカラー起動引数
    /// （イシュー #1702。`kernels_scalar_op::UnaryPayload::as_slice`
    /// 参照）。既存呼び出し（`run_relu_f32`／`run_exp_f32`／
    /// `run_tanh_f32`・`run_scalar_unary_f32` のペイロードなし kind）は
    /// 空スライス `&[]` を渡すため起動引数列は変更前と不変（bit 同一）。
    fn run_unary(
        &self,
        func: &CudaFunction,
        a: &[f32],
        payload: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        validate_elementwise_len(a.len())?;
        let numel = a.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `run_binary` と同じ
        // 理由で `Self::with_driver_call` へ参加させる。
        self.with_driver_call(|| {
            let a_dev = self.stream.clone_htod(a)?;
            let mut out_dev = self.allocator.alloc_uninit_f32(numel)?;

            let cfg = elementwise_launch_config(numel as u32);
            let numel_i = numel as i32;
            // `out_dev.as_view_mut()` の一時値をローカルへ束縛する
            // （文を分けず式チェーンのまま `.arg(&mut out_dev.as_view_mut())`
            // と書くと、`payload` 分の `.arg(p)` 呼び出しを間に挟む際に
            // 一時値の生存期間が途中で終わり借用エラーになるため）。
            let mut out_view = out_dev.as_view_mut();

            // SAFETY: run_binary と同一の根拠（上記コメント参照）。
            // `payload` の各要素はカーネル引数列の末尾（`numel` の後ろ）
            // へ `kernels_scalar_op::unary_kernel_source` が宣言する
            // `p0`／`p1`（あれば）の順で対応し、スカラー値渡しのため
            // デバイスメモリの境界外アクセスとは無関係。
            unsafe {
                let mut builder = self.stream.launch_builder(func);
                builder.arg(&a_dev).arg(&mut out_view).arg(&numel_i);
                for p in payload {
                    builder.arg(p);
                }
                builder.launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。プール割当ハンドル
            // （`PooledCudaHandle`。イシュー #1020）は `DevicePtr` を直接実装しない
            // ため、論理長ビュー（`as_view()`）を渡す。
            crate::memory::readback(&self.stream, &out_dev.as_view())
        })
    }

    /// `out[i] = a[i] + b[i]`（f32・同一長）。
    pub fn run_add_f32(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_binary(&self.add_f32, a, b)
    }

    /// `out[i] = a[i] * b[i]`（f32・同一長）。
    pub fn run_mul_f32(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_binary(&self.mul_f32, a, b)
    }

    /// `out[i] = max(a[i], 0)`（f32）。
    pub fn run_relu_f32(&self, a: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_unary(&self.relu_f32, a, &[])
    }

    /// `out[i] = exp(a[i])`（f32、単精度 `expf`）。
    pub fn run_exp_f32(&self, a: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_unary(&self.exp_f32, a, &[])
    }

    /// `out[i] = tanh(a[i])`（f32、単精度 `tanhf`）。
    pub fn run_tanh_f32(&self, a: &[f32]) -> Result<Vec<f32>, CudaError> {
        self.run_unary(&self.tanh_f32, a, &[])
    }

    /// テンプレート生成された [`fandhe_ai_tensor_core::ScalarUnaryOp`]
    /// カーネルの起動（イシュー #1700。ペイロード対応は #1702）。
    /// `run_relu_f32` 等と異なり `func` を `new` 時の固定フィールドでは
    /// なく呼び出し元（`context_cache::cached_scalar_unary_kernel`）から
    /// 都度受け取る点が違うだけで、H2D／確保／起動／readback の手続きは
    /// 既存 `run_unary`（境界検査・`numel == 0` 早期 return・CUDA Graph
    /// capture 排他を含む）をそのまま再利用する。`payload`: `Clamp` 等
    /// ペイロードあり kind の起動引数（`kernels_scalar_op::unary_payload`
    /// が返す値をそのまま渡す。呼び出し元 `ops.rs::scalar_unary_dispatch`
    /// 参照）。ペイロードなし kind（`Sqrt` 等）は空スライスを渡す。
    pub(crate) fn run_scalar_unary_f32(
        &self,
        func: &CudaFunction,
        a: &[f32],
        payload: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        self.run_unary(func, a, payload)
    }

    /// [`Self::run_scalar_unary_f32`] の 2 項版
    /// （[`fandhe_ai_tensor_core::ScalarBinaryOp`]。イシュー #1700）。
    pub(crate) fn run_scalar_binary_f32(
        &self,
        func: &CudaFunction,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        self.run_binary(func, a, b)
    }

    /// `op` に対応するコンパイル済みカーネルを返す（`launch_binary_resident`
    /// の内部選択専用。ホスト版 `run_add_f32`／`run_mul_f32` と同一
    /// カーネルを再利用するため bit 同一契約が成立する）。
    ///
    /// `BinaryElementwiseOp` は `#[non_exhaustive]`。未知 variant を
    /// `_ =>` で `add_f32` 等へフォールバックすると、将来 variant が
    /// 追加された際に「別の演算を代わりに計算して黙って成功する」
    /// fail-open になる（advisor 指摘。イシュー #1584）。`gemm_bias_act`
    /// の `Activation` 未知 variant 拒否と同方針で `Err` を返す。
    fn function_for_binary(&self, op: BinaryElementwiseOp) -> Result<&CudaFunction, CudaError> {
        match op {
            BinaryElementwiseOp::Add => Ok(&self.add_f32),
            BinaryElementwiseOp::Mul => Ok(&self.mul_f32),
            _ => Err(CudaError::UnsupportedElementwiseOp {
                detail: format!("unknown BinaryElementwiseOp variant: {op:?}"),
            }),
        }
    }

    /// [`Self::function_for_binary`] の単項版。
    fn function_for_unary(&self, op: UnaryElementwiseOp) -> Result<&CudaFunction, CudaError> {
        match op {
            UnaryElementwiseOp::Relu => Ok(&self.relu_f32),
            UnaryElementwiseOp::Exp => Ok(&self.exp_f32),
            UnaryElementwiseOp::Tanh => Ok(&self.tanh_f32),
            _ => Err(CudaError::UnsupportedElementwiseOp {
                detail: format!("unknown UnaryElementwiseOp variant: {op:?}"),
            }),
        }
    }

    /// `a op b` を [`crate::memory::DeviceBuffer`] 常駐のまま計算する
    /// （イシュー #1584。`tensor-core::BackendOps::
    /// binary_elementwise_device` の CUDA 実装が呼ぶ）。[`Self::
    /// run_binary`] と異なり H2D／D2H・`readback`（同期）を一切行わない:
    /// `a`／`b`／`out` はいずれも呼び出し元（`ops.rs`）がデバイス常駐
    /// バッファから取り出した [`CudaArg`]／[`CudaArgMut`] で、カーネル
    /// 起動をストリームへ積むだけに留める（同期点は呼び出し元の
    /// `download` へ集約する契約。`docs/backend-cuda-async-execution-
    /// design.md`）。`a.len() == b.len() == out.len() == numel` は
    /// 呼び出し元が検証済みの前提とする（本関数はカーネル引数の `int`
    /// 上限のみ再検証する）。
    pub(crate) fn launch_binary_resident(
        &self,
        op: BinaryElementwiseOp,
        a: &CudaArg<'_>,
        b: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        numel: usize,
    ) -> Result<(), CudaError> {
        let func = self.function_for_binary(op)?;
        // 追加引数なし（`tail = &[]`）なので起動引数列は #1584 導入時と同一。
        self.launch_binary_resident_with(func, a, b, out, numel, &[])
    }

    /// ReLU マスク選択 `out[i] = (mask[i] > 0.0) ? g_logical[i] : +0.0` を
    /// デバイス常駐のまま起動する（イシュー #3221。
    /// `BackendOps::relu_backward_mask_device` の CUDA 実装が呼ぶ）。
    ///
    /// `g` は格納形、`mask` は論理形・行優先。`g_transposed` が真なら `g` を
    /// 格納 `[cols, rows]` として転置して読む（カーネルの添字式は
    /// `relu_mask_model::relu_mask_select_host_model` が逐語再現する）。
    /// 同期・H2D・D2H はしない（同期点は呼び出し元の `download` へ集約）。
    /// `numel = rows * cols`。`rows`・`cols`・`numel` が `i32` に収まらなければ
    /// [`CudaError::InvalidElementwiseShape`]。
    pub(crate) fn launch_relu_mask_select_resident(
        &self,
        g: &CudaArg<'_>,
        mask: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        rows: usize,
        cols: usize,
        g_transposed: bool,
    ) -> Result<(), CudaError> {
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| CudaError::InvalidElementwiseShape {
                detail: format!("relu mask select: rows * cols overflows usize: {rows}x{cols}"),
            })?;
        let to_i32 = |name: &str, v: usize| {
            i32::try_from(v).map_err(|_| CudaError::InvalidElementwiseShape {
                detail: format!("relu mask select: {name} must fit in i32: {name}={v}"),
            })
        };
        let tail = [
            to_i32("rows", rows)?,
            to_i32("cols", cols)?,
            i32::from(g_transposed),
        ];
        self.launch_binary_resident_with(&self.relu_mask_select_f32, g, mask, out, numel, &tail)
    }

    /// 常駐チェーンの活性化 forward `out = act(src)` を起動する（イシュー #4371。
    /// `BackendOps::activation_forward_device_tracked` の CUDA 実装が呼ぶ）。`act_code` は
    /// `ops.rs::chain_act_code` の値（0 = Sigmoid・1 = Tanh）。カーネルは二項形の共通起動経路に合わせ
    /// 第 2 引数を取るが読まないため `src` を重ねて渡す（同期・H2D・D2H はしない）。
    pub(crate) fn launch_activation_forward_resident(
        &self,
        act_code: i32,
        src: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        numel: usize,
    ) -> Result<(), CudaError> {
        let (fwd, _) = self.activation_kernels()?;
        self.launch_binary_resident_with(&fwd, src, src, out, numel, &[act_code])
    }

    /// 常駐チェーンの活性化 backward `out = g_logical * factor(v)` を起動する（イシュー #4371）。
    /// `dims = (rows, cols)` は論理形。`g` は格納形、`v`（forward の出力値）は論理形・行優先。`g_transposed` の意味と添字式は
    /// [`Self::launch_relu_mask_select_resident`] と同じ。`rows`・`cols`・`numel` が `i32` に収まらなければ
    /// [`CudaError::InvalidElementwiseShape`]。
    pub(crate) fn launch_activation_backward_resident(
        &self,
        act_code: i32,
        g: &CudaArg<'_>,
        v: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        (rows, cols): (usize, usize),
        g_transposed: bool,
    ) -> Result<(), CudaError> {
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| CudaError::InvalidElementwiseShape {
                detail: format!("activation backward: rows * cols overflows usize: {rows}x{cols}"),
            })?;
        let to_i32 = |name: &str, x: usize| {
            i32::try_from(x).map_err(|_| CudaError::InvalidElementwiseShape {
                detail: format!("activation backward: {name} must fit in i32: {name}={x}"),
            })
        };
        let tail = [
            to_i32("rows", rows)?,
            to_i32("cols", cols)?,
            i32::from(g_transposed),
            act_code,
        ];
        let (_, bwd) = self.activation_kernels()?;
        self.launch_binary_resident_with(&bwd, g, v, out, numel, &tail)
    }

    /// 二項形シグネチャ `(a, b, out, int numel, int tail...)` のカーネルを
    /// 起動する共通プリミティブ（`launch_binary_resident`／
    /// `launch_relu_mask_select_resident`／`launch_activation_forward_resident`／
    /// `launch_activation_backward_resident` の 4 経路だけが呼ぶ。非公開）。
    /// 経路ごとの `tail`（整数引数）は、二項 elementwise が空、ReLU マスク選択が
    /// `[rows, cols, g_transposed]`、活性化 forward が `[act_code]`、活性化 backward が
    /// `[rows, cols, g_transposed, act_code]`（整数 4 個）。
    /// `a.len()==b.len()==out.len()==numel` の検証と `numel == 0` の早期
    /// return、`unsafe` の起動ブロックをここへ 1 か所に集約する（#3221 で
    /// `launch_binary_resident` から移設。`unsafe` ブロック数は不変）。
    fn launch_binary_resident_with(
        &self,
        func: &CudaFunction,
        a: &CudaArg<'_>,
        b: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        numel: usize,
        tail: &[i32],
    ) -> Result<(), CudaError> {
        validate_elementwise_binary_dims(a.len(), b.len())?;
        validate_elementwise_len(out.len())?;
        // `a.len()==b.len()==out.len()==numel` を明示検証する（advisor
        // 指摘: 是正前は `a.len()==b.len()` と `out.len()` の i32 上限
        // しか見ておらず、SAFETY コメントが主張する「`numel` 要素と
        // 1:1 対応」を実際には担保していなかった。ここで fail-closed に
        // 拒否することで SAFETY コメントの前提を実装が満たすようにする）。
        if a.len() != numel || out.len() != numel {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "elementwise buffer length must equal numel: a_len={}, b_len={}, \
                     out_len={}, numel={numel}",
                    a.len(),
                    b.len(),
                    out.len()
                ),
            });
        }
        if numel == 0 {
            return Ok(());
        }

        let cfg = elementwise_launch_config(numel as u32);
        // 引数列は固定長配列で組む（非空起動ごとのヒープ確保を避ける。`tail` は現状 4 個以下）。
        let mut ints_buf = [0i32; 8];
        if tail.len() + 1 > ints_buf.len() {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!("elementwise tail too long: {}", tail.len()),
            });
        }
        ints_buf[0] = numel as i32;
        ints_buf[1..=tail.len()].copy_from_slice(tail);
        let ints = &ints_buf[..=tail.len()];
        // 前提（本関数では検査できない）: `func` のシグネチャは
        // `(a, b, out, int numel, int tail...)`（`tail.len()` 個の `int`）である。本関数は
        // 非公開で、`func` は `self` が保持するコンパイル済みハンドルだけが渡る（呼び出し元は
        // `launch_binary_resident`〈`tail = &[]`〉と `launch_relu_mask_select_resident`〈`tail` 3 個〉の
        // 2 経路のみ）。起動ブロック自体は [`launch_three_buffer_resident`] へ移設した（#4364。
        // `unsafe` ブロックを CE と共有し、新規の `unsafe` を増やさないため）。
        launch_three_buffer_resident(
            ThreeBufferLaunch {
                stream: &self.stream,
                func,
                lens: [numel; 3],
                cfg,
                ints,
                floats: &[],
            },
            a,
            b,
            out,
        )
    }

    /// [`Self::launch_binary_resident`] の単項版。
    pub(crate) fn launch_unary_resident(
        &self,
        op: UnaryElementwiseOp,
        a: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        numel: usize,
    ) -> Result<(), CudaError> {
        validate_elementwise_len(a.len())?;
        validate_elementwise_len(out.len())?;
        // `a.len()==out.len()==numel` を明示検証する（`launch_binary_
        // resident` と同じ是正。advisor 指摘）。
        if a.len() != numel || out.len() != numel {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "elementwise buffer length must equal numel: a_len={}, out_len={}, numel={numel}",
                    a.len(),
                    out.len()
                ),
            });
        }
        if numel == 0 {
            return Ok(());
        }

        let func = self.function_for_unary(op)?;
        let cfg = elementwise_launch_config(numel as u32);
        let numel_i = numel as i32;

        // SAFETY: `a.len()`／`out.len()` を上で `numel` と一致検証済み（二項版の起動は
        // `launch_three_buffer_resident` へ移設済みで、本関数は単項カーネル専用の独立した
        // 起動ブロックを持つ）。
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            a.push(&mut builder);
            out.push(&mut builder);
            builder.arg(&numel_i).launch(cfg)?;
        }
        Ok(())
    }
}

/// [`launch_three_buffer_resident`] の起動側の引数（バッファ以外）をまとめる非公開の束
/// （`clippy::too_many_arguments` の `#[allow]` を外すため。値の意味は起動関数の doc を参照）。
struct ThreeBufferLaunch<'a> {
    stream: &'a Arc<CudaStream>,
    func: &'a CudaFunction,
    /// `a`／`b`／`out` の期待長（非 0・`i32::MAX` 以下）。
    lens: [usize; 3],
    cfg: LaunchConfig,
    ints: &'a [i32],
    floats: &'a [f32],
}

/// 3 本のデバイスバッファ `(a, b, out)` と `int` 引数列・`float` 引数列を取るカーネルの起動を
/// 1 か所へ集約した共通プリミティブ（非公開。イシュー #4364 で
/// `CudaElementwise::launch_binary_resident_with` の起動ブロックから移設。`unsafe` の総数は不変）。
///
/// 二項 elementwise（3 本とも同長）に加え、CrossEntropy（`logits [m*C]`・`targets [m]`・出力）のように
/// 3 本の長さが異なるカーネルも通せるよう、期待長を `lens` で明示して受ける。呼び出し元は
/// 本モジュールと子モジュール（`cross_entropy`・`embedding`・`softmax_vjp`）だけで、`pub(crate)` には広げない
/// （カーネルのシグネチャ一致〈`(a, b, out, int.., float..)`〉は本関数では検査できないため、
/// 到達範囲を増やさない）。
///
/// 引数列は `a, b, out, ints..., floats...` の順。各バッファの実長が `lens` と一致し、いずれも
/// 0 でなく `i32::MAX` 以下であることを自身で検査する（SAFETY の前提を実装で担保）。
/// `ints` の値（寸法）と `lens` の整合は検査しない（呼び出し元の責務。SAFETY 参照）。
fn launch_three_buffer_resident(
    launch: ThreeBufferLaunch<'_>,
    a: &CudaArg<'_>,
    b: &CudaArg<'_>,
    out: &mut CudaArgMut<'_>,
) -> Result<(), CudaError> {
    let ThreeBufferLaunch {
        stream,
        func,
        lens,
        cfg,
        ints,
        floats,
    } = launch;
    let actual = [a.len(), b.len(), out.len()];
    for (&got, &want) in actual.iter().zip(lens.iter()) {
        validate_elementwise_len(got)?;
        if got != want || want == 0 {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "three-buffer launch: buffer lengths {actual:?} must equal the expected \
                     non-zero lengths {lens:?}"
                ),
            });
        }
    }

    // SAFETY: 不変条件は寸法引数・バッファ長・起動構成の対応で、次のとおり満たされる。
    // - 実長: `a`／`b`／`out` の実長が `lens`（非 0・`i32::MAX` 以下）と一致することを上で本関数自身が
    //   検査している。呼び出し元は `lens` を検査済みの値から作る。elementwise 二項は 3 本とも `numel`。
    //   CrossEntropy は `CrossEntropyPlan`（非公開フィールド・`revalidate` 済みで `m*c == numel`）から
    //   `logits = [m*c]`・`targets = [m]` を作り、カーネルが `targets[s]`（`s < m`）と
    //   `logits[s*c + j]`（`j < c`、行起点は `long long`）で読む範囲は、ちょうどこの 2 本の長さに収まる。
    //   `ints = [m, c]` は同じ plan から `i32` へ checked 変換した値で、実長との食い違いは起こらない。
    //   ただし `ints` の値と `lens` の整合（`ints = [m, c]` と `lens = [m*c, m, ..]` の対応）は本関数では
    //   検査しない。整合は呼び出し元（`CrossEntropyPlan`・`revalidate` 済み）の責務で、カーネル側の
    //   手動境界チェックは `ints` を信頼して `lens` との食い違いを検出できない。
    // - 起動構成: CE forward の共有配列 `row_loss[CE_BLOCK_DIM]` の長さと起動ブロック幅
    //   （`block_dim.x = CE_BLOCK_DIM`）は同じ定数 `kernels_cross_entropy::CE_BLOCK_DIM` から導かれ
    //   （カーネルも `blockDim.x != CE_BLOCK_DIM` なら何も書かず return する）、チャンクの
    //   スレッド添字は `row_loss` の範囲に収まる。backward は 1 スレッド 1 行で `grid = ceil(m / 256)`、
    //   余剰スレッドは `sl >= m` で戻る。
    // - softmax VJP（`softmax_vjp`。イシュー #4578）: `SoftmaxVjpPlan`（非公開フィールド・`revalidate`
    //   済みで `rows*cols == numel`）から `lens = [numel; 3]`・`ints = [rows, cols]` を作る。カーネルが
    //   読み書きする `off + j`（`off = r*cols`、`r < rows`、`j < cols`、`long long`）は `numel` 未満に
    //   収まり、3 本の長さはちょうど `numel`。起動は 1 スレッド 1 行・`grid = ceil(rows/256)`・共有メモリなしで、
    //   余剰スレッドは `r >= rows` で戻る。この呼び出し元の追加で到達カーネルが 1 本増える
    //   （`softmax_vjp_f32`。監査記録 §13・§21.3 (A)）。`unsafe` ブロック自体は増えない。
    // - Embedding（`embedding`。イシュー #4506）: forward は `EmbeddingFwdPlan`（非公開フィールド・
    //   `revalidate` 済みで `out_numel == m*D`・`weight_numel == V*D`・全寸法 `i32::MAX` 以下）から
    //   `lens = [m, V*D, m*D]`・`ints = [m, V, D]` を作る。カーネルが読む `ids[i]`（`i < m`）・
    //   `weight[t*D + d]`（`0 <= t < V` を復号で確かめた後。`d < D`、`long long`）と書く `out[idx]`
    //   （`idx < m*D`）は、この 3 本の長さに収まる。backward は `EmbeddingBwdPlan`（同様）から
    //   `lens = [m, m*D, V*D]`・`ints = [m, V, D, transposed, padding_idx]` を作り、読む `ids[i]`・
    //   `g[i*D + d]` または `g[d*m + i]`（`i < m`・`d < D`）と書く `out[idx]`（`idx < V*D`。grad 範囲の部分
    //   ビュー）は同様に収まる。起動は 1 スレッド 1 出力要素・`grid = ceil(要素数/256)`・共有メモリなしで、
    //   余剰スレッドは `idx >= 要素数` で戻る。`ints` の値と `lens` の整合は plan が同じ値から作ることで
    //   担保する（本関数は検査しない）。この呼び出し元の追加で到達カーネルが 2 本増える
    //   （`embedding_fwd_f32`・`embedding_bwd_f32`。承認記録 §19）。`unsafe` ブロック自体は増えない。
    // カーネル側は各呼び出し元の手動境界チェック（REQ-8。`kernels_elementwise.rs`・
    // `kernels_cross_entropy.rs` 参照）で OOB を防ぐ。前提（本関数では検査できない）: `func` の
    // シグネチャは `(a, b, out, int × ints.len(), float × floats.len())`。`ints`／`floats` は
    // スカラー値渡しでデバイスメモリの境界とは無関係。`CudaArg`／`CudaArgMut` は配置ごとの cudarc
    // 型へ委譲するだけで、カーネル・起動 config は配置に依らず共有する。
    unsafe {
        let mut builder = stream.launch_builder(func);
        a.push(&mut builder);
        b.push(&mut builder);
        out.push(&mut builder);
        for i in ints {
            builder.arg(i);
        }
        for f in floats {
            builder.arg(f);
        }
        builder.launch(cfg)?;
    }
    Ok(())
}

/// N 引数起動ヘルパー（GPU `run_fused` の elementwise allowlist 融合
/// カーネル専用。区分 B-1・イシュー #2085）。`run_binary`／`run_unary`
/// と同型の手続き（H2D → 起動 → 同期 → D2H）だが、葉入力の本数
/// （`leaves.len()`）が呼び出しごとに可変なため `CudaElementwise` の
/// メソッドではなく独立した自由関数として提供する（直接の呼び出し元
/// `fused_elementwise.rs::launch_program_f32` は融合プラン
/// ごとに動的コンパイルされる [`CudaFunction`] を
/// `context_cache::cached_fused_elementwise_kernel` から都度受け取る
/// ため、`CudaElementwise::new` のような固定カーネル保持構造を持たない）。
///
/// `leaves` は全て同一長であること（不一致は
/// [`CudaError::InvalidElementwiseShape`]）。呼び出し元
/// （`ops.rs::CudaBackendOps::run_fused` の融合分岐）が
/// `plan.output_shape()` との shape 一致・contiguous 性を先に検証した
/// 上で本関数へスライスを渡す契約（`run_binary`／`run_unary` が
/// `ops.rs::elementwise_binary`／`elementwise_unary` から同種の検証済み
/// スライスを受け取るのと同じ責務分担）。
pub(crate) fn launch_nary(
    stream: &Arc<CudaStream>,
    allocator: &CudaAllocator,
    ordinal: usize,
    func: &CudaFunction,
    leaves: &[&[f32]],
) -> Result<Vec<f32>, CudaError> {
    let numel = leaves.first().map_or(0, |s| s.len());
    for (i, l) in leaves.iter().enumerate() {
        if l.len() != numel {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "fused elementwise leaf length mismatch: leaf[{i}].len()={}, expected \
                     {numel} (leaf[0])",
                    l.len()
                ),
            });
        }
    }
    validate_elementwise_len(numel)?;
    if numel == 0 {
        return Ok(Vec::new());
    }

    // `run_binary`／`run_unary` と同じ理由（codex-review P0 指摘対応・
    // PR #1390 是正の踏襲）で本体全体を CUDA Graph capture 排他へ
    // 参加させる。
    context_cache::with_driver_call(ordinal, || {
        let mut dev_bufs = Vec::with_capacity(leaves.len());
        for l in leaves {
            dev_bufs.push(stream.clone_htod(*l)?);
        }
        let mut out_dev = allocator.alloc_uninit_f32(numel)?;
        let cfg = elementwise_launch_config(numel as u32);
        let numel_i = numel as i32;
        let mut out_view = out_dev.as_view_mut();

        // SAFETY: `dev_bufs` の各バッファ長は上で検証済みの `numel` と
        // 1:1 対応するデバイスバッファであり、生成カーネル本体の
        // `if (idx < numel)` 手動境界チェック（`kernels_fused_elementwise
        // .rs::generate_source`。REQ-8）と合わせて OOB 読み書きが起きない
        // 根拠とする（`run_binary` の SAFETY コメントと同一の論拠）。
        // グリッド次元は `elementwise_launch_config` が `div_ceil` で
        // numel を包含するよう構築するため、末尾ブロックの余剰スレッドは
        // カーネル内境界チェックで弾かれる。
        // 前提（本関数では検査できない）: `func` は「`leaves.len()` 個の葉
        // ポインタ + out ポインタ + `numel`（i32）」のシグネチャでコンパイル
        // されている。引数個数・型の不一致は FFI 境界で UB となるが、
        // 現行経路では次の 2 段で担保する: カーネルは
        // `fused_elementwise.rs::compile_program` が `program.leaf_count`
        // 個の葉を持つシグネチャで生成し（キャッシュキーにも `leaf_count`
        // を含む）、`leaves.len() == program.leaf_count` は
        // `ops.rs::CudaBackendOps::run_fused_elementwise_allowlist` が
        // 起動前に検証する。本関数の直接の呼び出し元は
        // `fused_elementwise.rs::launch_program_f32` のみ
        // （独立監査 P2。`docs/facade-graph-tier-b-optin-exposure-decision.md`
        // §13.4）。
        unsafe {
            let mut builder = stream.launch_builder(func);
            for d in &dev_bufs {
                builder.arg(d);
            }
            builder.arg(&mut out_view).arg(&numel_i);
            builder.launch(cfg)?;
        }
        crate::memory::readback(stream, &out_dev.as_view())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn init_err() -> CudaError {
        CudaError::InvalidElementwiseShape {
            detail: "injected".to_string(),
        }
    }

    /// forward 成功 → backward 失敗 → 再試行で backward だけを初期化して成功する
    /// （forward は再初期化しない）。以後の呼び出しはどちらも初期化しない。
    #[test]
    fn activation_cache_retries_only_the_failed_side() {
        let mut cache = ActivationKernels::<u32>::default();
        let (fwd_calls, bwd_calls) = (Cell::new(0), Cell::new(0));
        let init_fwd = || {
            fwd_calls.set(fwd_calls.get() + 1);
            Ok(1)
        };
        let fail_bwd = || {
            bwd_calls.set(bwd_calls.get() + 1);
            Err(init_err())
        };
        assert!(cache.get_or_init(init_fwd, fail_bwd).is_err());
        assert_eq!((fwd_calls.get(), bwd_calls.get()), (1, 1));

        let ok_bwd = || {
            bwd_calls.set(bwd_calls.get() + 1);
            Ok(2)
        };
        assert_eq!(cache.get_or_init(init_fwd, ok_bwd).unwrap(), (1, 2));
        assert_eq!(
            (fwd_calls.get(), bwd_calls.get()),
            (1, 2),
            "fwd は再初期化しない"
        );

        assert_eq!(cache.get_or_init(init_fwd, ok_bwd).unwrap(), (1, 2));
        assert_eq!(
            (fwd_calls.get(), bwd_calls.get()),
            (1, 2),
            "成功後は初期化しない"
        );
    }

    #[test]
    fn validate_elementwise_binary_dims_accepts_matching_lengths() {
        assert!(validate_elementwise_binary_dims(4, 4).is_ok());
    }

    #[test]
    fn validate_elementwise_binary_dims_rejects_length_mismatch() {
        let err = validate_elementwise_binary_dims(4, 5).unwrap_err();
        assert!(matches!(err, CudaError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_len_rejects_exceeding_i32_max() {
        let err = validate_elementwise_len(i32::MAX as usize + 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_len_accepts_i32_max() {
        assert!(validate_elementwise_len(i32::MAX as usize).is_ok());
    }

    #[test]
    fn validate_elementwise_ternary_dims_accepts_matching_lengths() {
        assert!(validate_elementwise_ternary_dims(4, 4, 4).is_ok());
    }

    #[test]
    fn validate_elementwise_ternary_dims_rejects_cond_mismatch() {
        let err = validate_elementwise_ternary_dims(4, 4, 5).unwrap_err();
        assert!(matches!(err, CudaError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_ternary_dims_rejects_a_mismatch() {
        let err = validate_elementwise_ternary_dims(4, 5, 4).unwrap_err();
        assert!(matches!(err, CudaError::InvalidElementwiseShape { .. }));
    }
}
