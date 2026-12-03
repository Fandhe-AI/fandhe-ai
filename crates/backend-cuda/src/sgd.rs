//! デバイス上パラメータ更新（SGD in-place）の起動 API（NVRTC コンパイル・保持・実行。
//! `docs/device-resident-update-design.md` §3.2）。
//!
//! `CudaSgd::new` が `CudaDevice` から 1 カーネルを NVRTC コンパイルして保持し、
//! [`CudaSgd::run`] へ配置非依存の `crate::memory::CudaArgMut`／`CudaArg`（既定は
//! device-only の `CudaSlice<f32>`、opt-in 時は managed の `UnifiedSlice<f32>`）を渡して
//! GPU 実行する。`elementwise.rs::CudaElementwise` と違い、ホスト常駐 `&[f32]` ではなく
//! デバイス上のバッファを直接読み書きする（param のホスト往復を排除する）。
//!
//! `ops.rs::CudaBackendOps::sgd_step_device` が `BackendOps::sgd_step_device` の実装として呼ぶ。

use std::sync::Arc;

use cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::kernels_sgd::{self, SGD_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut};
use crate::nvrtc::compile_ptx;

/// SGD カーネル 1 個あたりのブロック次元（1 次元、`SGD_BLOCK_DIM` 幅）。
const SGD_BLOCK: (u32, u32, u32) = (SGD_BLOCK_DIM, 1, 1);

/// 長さが `i32::MAX` に収まることを検証する（`elementwise.rs::
/// validate_elementwise_len` と同じ理由。カーネル引数 `int numel` は C の
/// 32bit 符号付き整数のため）。
pub(crate) fn validate_sgd_len(len: usize) -> Result<(), CudaError> {
    if len > i32::MAX as usize {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!(
                "sgd_step_device numel must fit in i32 (kernel argument type): numel={len}"
            ),
        });
    }
    Ok(())
}

fn sgd_launch_config(numel: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (numel.div_ceil(SGD_BLOCK.0), 1, 1),
        block_dim: SGD_BLOCK,
        shared_mem_bytes: 0,
    }
}

/// `sgd_step_f32`（`kernels_sgd.rs`）のコンパイル済みハンドルを保持する。
pub struct CudaSgd {
    stream: Arc<CudaStream>,
    sgd_step_f32: cudarc::driver::CudaFunction,
}

/// `SgdStepConfig`（`tensor-core::backend_ops`）と同一のハイパー
/// パラメータをカーネル起動用にまとめたもの（`CudaSgd::run` の引数を
/// 減らすための内部用ビュー）。
pub struct SgdKernelParams {
    pub lr: f32,
    pub momentum: f32,
    pub dampening: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
    pub is_first_step: bool,
}

impl CudaSgd {
    /// `device` 上で `sgd_step_f32` カーネルを NVRTC コンパイルし保持する
    /// ハンドルを構築する（`elementwise.rs::CudaElementwise::new` と同一
    /// 手順）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();
        let ptx = compile_ptx(kernels_sgd::SGD_STEP_F32, arch)?;
        let sgd_step_f32 = device
            .context()
            .load_module(ptx)?
            .load_function("sgd_step_f32")?;
        Ok(Self {
            stream: device.stream().clone(),
            sgd_step_f32,
        })
    }

    /// SGD 1 ステップを in-place で実行する（H2D／D2H なし）。
    ///
    /// - 非同期投入: カーネルをストリームへ投入するのみで完了を待たない。呼び出し元が
    ///   `param`／`grad` をホストで読むなら `MemoryOps::download`（`memory.rs::readback`
    ///   経由で同期）を別途呼ぶ。
    /// - 前提: `param`／`grad` は同じ `numel`（呼び出し元 `ops.rs::CudaBackendOps::
    ///   sgd_step_device` が shape 検証済み）。`velocity` は `params.momentum != 0.0` の
    ///   ときだけ `Some`。`None` は `use_momentum = 0` で起動し、カーネルが `velocity` を
    ///   読み書きしないため `param` 自身をダミーとして渡す（`kernels_sgd.rs` 冒頭）。
    /// - `numel == 0` はカーネル起動自体を回避する。
    /// - 配置非依存: `param`／`grad`／`velocity` は [`CudaArgMut`]／[`CudaArg`]。managed 配置
    ///   （`crate::placement`）と device-only 配置は同一カーネル・同一起動 config で、
    ///   出力は配置に依らず bit 同一。
    pub(crate) fn run(
        &self,
        mut param: CudaArgMut<'_>,
        grad: CudaArg<'_>,
        mut velocity: Option<CudaArgMut<'_>>,
        params: &SgdKernelParams,
    ) -> Result<(), CudaError> {
        let numel = param.len();
        validate_sgd_len(numel)?;
        if numel == 0 {
            return Ok(());
        }
        if grad.len() != numel {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "sgd_step_device length mismatch: param={numel}, grad={}",
                    grad.len()
                ),
            });
        }

        let use_momentum = if velocity.is_some() { 1i32 } else { 0i32 };
        let numel_i = numel as i32;
        let lr = params.lr;
        let momentum = params.momentum;
        let dampening = params.dampening;
        let weight_decay = params.weight_decay;
        let nesterov = if params.nesterov { 1i32 } else { 0i32 };
        let is_first_step = if params.is_first_step { 1i32 } else { 0i32 };

        // SAFETY: `param`／`grad`（存在すれば `velocity`）はいずれも呼び
        // 出し元がこの `numel` に対応する長さで確保済みのデバイスバッファ
        // であり、カーネル内の手動境界チェック（`if (idx < numel)`。
        // `kernels_sgd.rs` 参照、REQ-8）と合わせて OOB 読み書きが起きない
        // 根拠とする。`use_momentum == 0` の場合は `velocity` 引数として
        // `grad` 自身の別名エイリアスを渡すが、カーネル側は
        // `use_momentum` が真の場合しか `velocity` を読み書きしないため
        // エイリアシングによる未定義動作は発生しない。グリッド次元は
        // `div_ceil` で numel を包含するよう構築しており
        // （`sgd_launch_config`）、末尾ブロックの余剰スレッドはカーネル内
        // 境界チェックで弾かれる。
        unsafe {
            let mut builder = self.stream.launch_builder(&self.sgd_step_f32);
            param.push(&mut builder);
            grad.push(&mut builder);
            match velocity.as_mut() {
                Some(v) => {
                    v.push(&mut builder);
                }
                None => {
                    // `grad.push` は `&self` を取るのみで消費しないため
                    // 再度呼べる（`CudaArg::push` ドキュメンテーション
                    // コメント参照）。カーネル側は `use_momentum == 0` の
                    // 場合この引数を読み書きしない（`kernels_sgd.rs`
                    // 冒頭コメント「velocity 引数」参照）。
                    grad.push(&mut builder);
                }
            }
            builder
                .arg(&numel_i)
                .arg(&lr)
                .arg(&momentum)
                .arg(&dampening)
                .arg(&weight_decay)
                .arg(&nesterov)
                .arg(&is_first_step)
                .arg(&use_momentum)
                .launch(sgd_launch_config(numel as u32))?;
        }
        // launch 成功をここで計数する（graph capture 中・外のいずれもここを通る。
        // `graph::step_graph_stats()` の `sgd_kernel_launches` の実体は
        // `graph.rs::SGD_KERNEL_LAUNCH_COUNT`）。
        crate::graph::record_sgd_kernel_launch();
        // `synchronize()` は呼ばない。SGD は D2H を伴わない唯一の常駐経路で、カーネルは
        // ストリームへ非同期投入されるのみ。完了は次の同期点（`MemoryOps::download`／
        // `readback` 経由の読み戻し、または `bench_harness::sync::CudaStreamSync::wait_idle`）
        // で保証される（`docs/backend-cuda-async-execution-design.md` §3〜§4）。
        Ok(())
    }
}
