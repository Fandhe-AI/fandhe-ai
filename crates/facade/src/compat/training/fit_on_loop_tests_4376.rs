//! イシュー #4376: `Sequential::fit_on` 系の学習ループ（epoch ループ・shuffle・バッチ転送・
//! `History`・終了時の書き戻し）のテスト。正は `docs/compat-gpu-fit-entry-decision.md` §4・§12。
//!
//! # 構成
//! - (a) CPU の `fit` と同じシード・データの短い学習で、`History.loss`・`val_loss` が REQ-2 統一複合判定
//!   （`composite_close_f32`。tolerance は変えない）を満たす
//! - (b) 計数つき CPU デバイス（`cfg(test)` の注入点。公開しない）で、転送・待ちの回数が §12 の上限式以下
//!   になり、1 step・終了時の個別の期待値と一致する
//! - (c) `Err` のとき呼び出し前のモデル重み・optimizer 状態・学習率が残る（E2）
//! - (d) epoch ごとに変えた学習率が、その epoch 開始時の値として更新へ渡る
//!
//! 計数ラッパーは `CpuBackendOps` を包み、チェーン・推論チェーンが呼ぶ部品を転送する。転送し忘れた部品は
//! 既定の `Unsupported` になりテストが落ちる（fail-closed）。

use super::fit_on_loop::{FitOnChainRunner, FitOnHooks, HOOKS_OVERRIDE, TRAIN_BATCH_LOG};
use super::*;
use crate::compat::callbacks::{CsvLogger, EarlyStopping, LambdaCallback, LrSchedule, Monitor};
use crate::optim::{AdamConfig, AdamWConfig, SgdConfig};
use fandhe_ai_autodiff::optim::resident_input::{ResidentInput, TrainStepLoss};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainOptimizer, train_step_device_chain_with_optimizer,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::tolerance::composite_close_f32;
use fandhe_ai_tensor_core::{
    Activation, AdamStepConfig, BackendOps, DeviceMatrixLayout, DispatchFailureCell, MseReduction,
    SgdStepConfig,
};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------- 計数つきバックエンド

#[derive(Default)]
pub(super) struct Counts {
    h2d: AtomicUsize,
    d2h: AtomicUsize,
    waits: AtomicUsize,
    /// #4377 の注入: params だけの `download_many`（1 本・rank 1 のテンソル = 連結 params バッファ。
    /// スナップショットと SGD の終了時の書き戻し）の通算回数。
    pub(super) params_downloads: AtomicUsize,
    /// #4377 の注入: `params_downloads` が通算でこの値（1 始まり。0 は無効）になった呼び出しを、
    /// **計数した後に**失敗させる（失敗した試行も D2H・待ちに計上する。§12 の c_e）。
    pub(super) fail_params_download_at: AtomicUsize,
    /// #4377 の注入: `params_downloads` が通算でこの値になった呼び出しを **`Ok` で返しつつ**、ストアの
    /// 失敗トークン（遅れて表面化する GPU 仕事の失敗）を立てる（0 は無効。`token_probe` が必要）。
    pub(super) set_token_at_params_download: AtomicUsize,
    /// 学習中の tracked 演算（`mse_loss_device_into_tracked`）が受け取ったストアの失敗トークンの複製。
    pub(super) token_probe: Mutex<Option<DispatchFailureCell>>,
    /// `download_many` 1 回ごとの取得テンソルの形状列（転送量が C に比例しないことの検査用。PR #4470）。
    pub(super) many_shapes: Mutex<Vec<Vec<Vec<usize>>>>,
    /// テスト専用の覗き穴: `argmax_rows_device_tracked` に渡った検証 logits `[N, C]`（呼び出し順）。
    /// 本番経路は logits をホストへ転送しない。ここでの読み出しは `inner` の非計数の `download` で行い、
    /// 転送・待ちの計数には入れない（両経路の logits を §10 (iii) の前提検査へ使うためだけの記録）。
    pub(super) probe_logits: Mutex<Vec<Tensor<f32>>>,
}

impl Counts {
    pub(super) fn snap(&self) -> (usize, usize, usize) {
        (
            self.h2d.load(Ordering::SeqCst),
            self.d2h.load(Ordering::SeqCst),
            self.waits.load(Ordering::SeqCst),
        )
    }
}

fn bump(a: &AtomicUsize, n: usize) {
    a.fetch_add(n, Ordering::SeqCst);
}

struct CountMem {
    inner: CpuBackendOps,
    c: Arc<Counts>,
    /// `download_many` を失敗させる（終了時の同期の失敗の注入）。
    fail_many: bool,
}

impl MemoryOps for CountMem {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        MemoryOps::alloc_zeroed(&self.inner, shape)
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        bump(&self.c.h2d, 1);
        MemoryOps::upload(&self.inner, t)
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        bump(&self.c.d2h, 1);
        bump(&self.c.waits, 1);
        MemoryOps::download(&self.inner, b)
    }
    fn download_many(&self, bs: &[&DeviceBuffer<f32>]) -> Result<Vec<Tensor<f32>>, BackendError> {
        if self.fail_many {
            return Err(BackendError::InvalidArgument(
                "test: final sync failed".to_string(),
            ));
        }
        // 契約: 全バッファの読み出しを発行して 1 回だけ待つ。D2H はバッファ数、待ちは 1。
        bump(&self.c.d2h, bs.len());
        bump(&self.c.waits, 1);
        let out: Vec<Tensor<f32>> = bs
            .iter()
            .map(|b| MemoryOps::download(&self.inner, b))
            .collect::<Result<_, _>>()?;
        if let Ok(mut g) = self.c.many_shapes.lock() {
            g.push(out.iter().map(|t| t.shape().to_vec()).collect());
        }
        if out.len() == 1 && out[0].shape().len() == 1 {
            let n = self.c.params_downloads.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.c.fail_params_download_at.load(Ordering::SeqCst) {
                return Err(BackendError::InvalidArgument(
                    "test: params download failed".to_string(),
                ));
            }
            if n == self.c.set_token_at_params_download.load(Ordering::SeqCst)
                && let Ok(g) = self.c.token_probe.lock()
                && let Some(t) = g.as_ref()
            {
                t.set(BackendError::InvalidArgument(
                    "test: deferred dispatch failure".to_string(),
                ));
            }
        }
        Ok(out)
    }
    fn upload_into(
        &self,
        t: &Tensor<f32>,
        dst: &mut DeviceBuffer<f32>,
        off: usize,
    ) -> Result<(), BackendError> {
        bump(&self.c.h2d, 1);
        MemoryOps::upload_into(&self.inner, t, dst, off)
    }
}

struct CountOps {
    inner: CpuBackendOps,
    mem: CountMem,
    c: Arc<Counts>,
}

impl CountOps {
    fn new(c: Arc<Counts>, fail_many: bool) -> Self {
        CountOps {
            inner: CpuBackendOps::new(),
            mem: CountMem {
                inner: CpuBackendOps::new(),
                c: Arc::clone(&c),
                fail_many,
            },
            c,
        }
    }
}

impl BackendOps for CountOps {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        Some(&self.mem)
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.max(a, dim)
    }
    fn synchronize_device(&self) -> Result<(), BackendError> {
        bump(&self.c.waits, 1);
        self.inner.synchronize_device()
    }
    fn sgd_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        velocity: Option<&mut DeviceBuffer<f32>>,
        config: &SgdStepConfig,
    ) -> Result<(), BackendError> {
        self.inner.sgd_step_device(param, grad, velocity, config)
    }
    fn adam_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        m: &mut DeviceBuffer<f32>,
        v: &mut DeviceBuffer<f32>,
        config: &AdamStepConfig,
    ) -> Result<(), BackendError> {
        self.inner.adam_step_device(param, grad, m, v, config)
    }
    fn linear_forward_device(
        &self,
        a: &DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.linear_forward_device(a, w, bias, act)
    }
    fn linear_forward_device_into_tracked(
        &self,
        a: &DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .linear_forward_device_into_tracked(a, w, bias, act, out, token)
    }
    fn mse_loss_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.mse_loss_device(pred, target, reduction)
    }
    fn mse_loss_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        if let Ok(mut g) = self.c.token_probe.lock() {
            *g = Some(token.clone());
        }
        self.inner
            .mse_loss_device_into_tracked(pred, target, reduction, out, token)
    }
    fn mse_loss_backward_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.mse_loss_backward_device(pred, target, scale)
    }
    fn mse_loss_backward_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .mse_loss_backward_device_into_tracked(pred, target, scale, out, token)
    }
    fn cross_entropy_loss_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner
            .cross_entropy_loss_device_tracked(logits, targets, token)
    }
    fn argmax_rows_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        // 覗き穴（非計数）。本番経路が logits を転送しないことは計数・形状の検査が別に担保する。
        if let Ok(t) = MemoryOps::download(&self.inner, logits)
            && let Ok(mut g) = self.c.probe_logits.lock()
        {
            g.push(t);
        }
        self.inner.argmax_rows_device_tracked(logits, token)
    }
    fn cross_entropy_loss_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .cross_entropy_loss_device_into_tracked(logits, targets, out, token)
    }
    fn cross_entropy_loss_backward_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner
            .cross_entropy_loss_backward_device_tracked(logits, targets, scale, token)
    }
    fn cross_entropy_loss_backward_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .cross_entropy_loss_backward_device_into_tracked(logits, targets, scale, out, token)
    }
    fn relu_backward_mask_device(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.relu_backward_mask_device(g, g_layout, mask_src)
    }
    fn relu_backward_mask_device_into_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .relu_backward_mask_device_into_tracked(g, g_layout, mask_src, out, token)
    }
    fn activation_forward_device_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner
            .activation_forward_device_tracked(act, src, token)
    }
    fn activation_forward_device_into_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .activation_forward_device_into_tracked(act, src, out, token)
    }
    fn activation_backward_device_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner
            .activation_backward_device_tracked(act, g, g_layout, src, token)
    }
    fn activation_backward_device_into_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .activation_backward_device_into_tracked(act, g, g_layout, src, out, token)
    }
    fn gemm_fp32_strict_into_device(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        self.inner
            .gemm_fp32_strict_into_device(a, a_layout, b, b_layout, out, out_offset, bias)
    }
    fn gemm_resident_lhs_device(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.gemm_resident_lhs_device(w, b, b_layout)
    }
    fn gemm_resident_lhs_device_into_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .gemm_resident_lhs_device_into_tracked(w, b, b_layout, out, token)
    }
    fn gemm_device(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.gemm_device(a, b)
    }
}

// ---------------------------------------------------------------- 注入の道具

/// `run_chain` 入口の記録（学習率, 計数 (H2D, D2H, 待ち)）。
type ChainLogEntry = (f32, (usize, usize, usize));

thread_local! {
    /// `run_chain` に渡った optimizer の学習率と、そのときの計数（step 入口の履歴）。
    static CHAIN_LOG: RefCell<Vec<ChainLogEntry>> = const { RefCell::new(Vec::new()) };
    static CHAIN_COUNTS: RefCell<Option<Arc<Counts>>> = const { RefCell::new(None) };
    /// 注入した `run_chain` が `Unsupported` を返す（書き込み前の `Unsupported` のシミュレーション）。
    static FORCE_UNSUPPORTED: RefCell<bool> = const { RefCell::new(false) };
}

pub(super) fn recording_runner<'a, 't>(
    store: &mut DeviceParamStore,
    tape: &'t fandhe_ai_autodiff::Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[(
        &'a ResidentLeaf<'t>,
        Option<&'a ResidentLeaf<'t>>,
        Activation,
    )],
    opt: &ResidentChainOptimizer,
    loss: ResidentChainLoss,
) -> Result<TrainStepLoss, BackendError> {
    let lr = match opt {
        ResidentChainOptimizer::Sgd(c) => c.lr,
        ResidentChainOptimizer::Adam(c) => c.lr,
        ResidentChainOptimizer::AdamW(c) => c.lr,
        _ => f32::NAN,
    };
    let snap = CHAIN_COUNTS.with(|c| c.borrow().as_ref().map(|c| c.snap()).unwrap_or_default());
    CHAIN_LOG.with(|l| l.borrow_mut().push((lr, snap)));
    if FORCE_UNSUPPORTED.with(|f| *f.borrow()) {
        return Err(BackendError::Unsupported("test: parts missing".to_string()));
    }
    train_step_device_chain_with_optimizer(store, tape, x, y, steps, opt, loss)
}

/// 計数つき CPU を注入するガード。`Drop` で上書きを外す。
pub(super) struct Inject {
    pub(super) counts: Arc<Counts>,
}

impl Inject {
    pub(super) fn new(runner: FitOnChainRunner) -> Self {
        let counts = Arc::new(Counts::default());
        let c2 = Arc::clone(&counts);
        CHAIN_COUNTS.with(|c| *c.borrow_mut() = Some(Arc::clone(&counts)));
        CHAIN_LOG.with(|l| l.borrow_mut().clear());
        FORCE_UNSUPPORTED.with(|f| *f.borrow_mut() = false);
        HOOKS_OVERRIDE.with(|h| {
            *h.borrow_mut() = Some(FitOnHooks {
                make_tape: Rc::new(move |_d| {
                    Ok(crate::Tape(fandhe_ai_autodiff::Tape::new_with_ops(
                        Box::new(CountOps::new(Arc::clone(&c2), false)),
                    )))
                }),
                run_chain: runner,
            })
        });
        Inject { counts }
    }
}

impl Drop for Inject {
    fn drop(&mut self) {
        HOOKS_OVERRIDE.with(|h| *h.borrow_mut() = None);
        CHAIN_COUNTS.with(|c| *c.borrow_mut() = None);
        FORCE_UNSUPPORTED.with(|f| *f.borrow_mut() = false);
    }
}

// ---------------------------------------------------------------- フィクスチャ

pub(super) fn data(rows: usize, cols: usize, salt: f32) -> Tensor<f32> {
    let v = (0..rows * cols)
        .map(|k| ((k as f32) * 0.37 + salt).sin())
        .collect();
    Tensor::new(v, &[rows, cols]).expect("fixture")
}

pub(super) fn labels(n: usize, classes: i32) -> Tensor<i32> {
    Tensor::new((0..n as i32).map(|i| (i * 7 + 3) % classes).collect(), &[n]).expect("labels")
}

/// 2 層 MLP（bias あり。P = 4 パラメータ）。
pub(super) fn mlp(out: usize) -> Sequential {
    Sequential::new()
        .add_linear(4, 6, 11)
        .unwrap()
        .add_relu()
        .add_linear(6, out, 12)
        .unwrap()
}

pub(super) fn compiled(mut m: Sequential, opt: Optimizer, loss: Loss) -> Sequential {
    m.compile(opt, loss).expect("compile");
    m
}

pub(super) fn params_bits(m: &Sequential) -> Vec<Vec<u32>> {
    m.trainable_parameters()
        .iter()
        .map(|t| {
            t.contiguous()
                .as_slice()
                .expect("slice")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

pub(super) fn state_bits(m: &Sequential) -> Vec<(String, Vec<u32>)> {
    let mut v: Vec<_> = m
        .optimizer_state_for_test()
        .into_iter()
        .map(|(k, t)| {
            (
                k,
                t.contiguous()
                    .as_slice()
                    .expect("slice")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            )
        })
        .collect();
    v.sort();
    v
}

impl Sequential {
    /// テスト用: optimizer の `state_dict()`（Adam 系だけ）。SGD は空。
    pub(super) fn optimizer_state_for_test(&self) -> HashMap<String, Tensor<f32>> {
        let c = self.compiled.as_ref().expect("compiled");
        host_state(&c.optimizer)
    }

    pub(super) fn lr_for_test(&self) -> f32 {
        self.compiled.as_ref().expect("compiled").optimizer.lr()
    }
}

fn host_state(o: &OptimizerState) -> HashMap<String, Tensor<f32>> {
    match o {
        OptimizerState::Adam(a) => a.state_dict().unwrap(),
        OptimizerState::AdamW(a) => a.state_dict().unwrap(),
        _ => HashMap::new(),
    }
}

/// `DEVICE_LOCK` と両方取るときは DEVICE を先に取る（4378 の定義を参照。#4649）。
pub(super) fn rng_lock() -> std::sync::MutexGuard<'static, ()> {
    crate::compat::global_rng_test_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

pub(super) fn sgd() -> Optimizer {
    Optimizer::Sgd(SgdConfig::new(0.05))
}

/// 公開メソッド名だけが違う本文を揃える（`Sequential::fit_on` → `Sequential::fit`）。
fn norm(e: AutodiffError) -> String {
    format!("{e:?}").replace("Sequential::fit_on:", "Sequential::fit:")
}

// ---------------------------------------------------------------- (a) CPU の fit との比較

struct Case {
    label: &'static str,
    opt: Optimizer,
    ce: bool,
    shuffle: bool,
    drop_last: bool,
    validation: bool,
    metrics: bool,
    /// 検証 x の倍率（分類は logits の首位余裕を広げるため大きくする。§10 (iii) の前提を満たす入力にする）。
    val_scale: f32,
    /// 分類 metrics の離散結果（`val_metrics`）の完全一致を要求する。要求するときは §10 (iii) の前提
    /// （各 epoch の検証 logits の統一複合判定の合格・首位の許容区間の分離）をテストが assert する。
    require_discrete: bool,
}

/// 1 回の比較の結果。`Interfered` は、他テストのグローバル RNG 消費で両経路の**実際の学習バッチ列**が
/// そろわなかった（比較の対象外）。`Compared` は同じバッチ列で比べた数値の合否で、再試行しない。
enum PairOutcome {
    Interfered,
    Compared {
        /// `History` の数値（loss・val_loss・lr・件数）が REQ-2 統一複合判定を満たす。
        numeric_ok: bool,
        /// §10 (iii) の前提（検証 logits の合格・首位の分離）を満たし、離散結果が一致した（要求しない
        /// 場合は `true` 固定）。
        discrete_ok: bool,
        /// 前提そのものが満たされたか（`require_discrete` のときの入力選びの検証に使う）。
        precondition_ok: bool,
    },
}

/// 決定記録 §10 (iii)「許容幅の定義」の保守的な半幅 `w(v) = max(1e-5, 1.002e-3·|v|)`。
fn tol_half_width(v: f32) -> f64 {
    f64::max(1e-5, 1.002e-3 * (v as f64).abs())
}

/// CPU 側 logits の各行で、首位の許容区間の下端が他のすべての候補の許容区間の上端を厳密に上回る
/// （`v₁ − w(v₁) > v_j + w(v_j)`）。首位は NaN を除いた最大値の最初の添字（`argmax` と同じタイブレーク）。
pub(super) fn rows_have_separated_top(logits: &Tensor<f32>) -> bool {
    let [_, c] = logits.shape() else {
        return false;
    };
    let host = logits.contiguous();
    let data = host.as_slice().expect("contiguous");
    data.chunks_exact(*c).all(|row| {
        if row.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let top = row
            .iter()
            .enumerate()
            .fold(0usize, |b, (j, v)| if *v > row[b] { j } else { b });
        let lower = row[top] as f64 - tol_half_width(row[top]);
        row.iter()
            .enumerate()
            .filter(|(j, _)| *j != top)
            .all(|(_, v)| lower > *v as f64 + tol_half_width(*v))
    })
}

/// 2 本の logits が REQ-2 統一複合判定で全要素一致する（形状も一致）。
pub(super) fn logits_composite_close(a: &Tensor<f32>, b: &Tensor<f32>) -> bool {
    if a.shape() != b.shape() {
        return false;
    }
    let (a, b) = (a.contiguous(), b.contiguous());
    a.as_slice()
        .expect("contiguous")
        .iter()
        .zip(b.as_slice().expect("contiguous"))
        .all(|(x, y)| composite_close_f32(*x, *y))
}

/// 行方向に連結する（同じ列数の `[n_i, c]` を `[Σn_i, c]` へ）。
pub(super) fn concat_rows(parts: &[Tensor<f32>]) -> Tensor<f32> {
    let c = parts[0].shape()[1];
    let mut v = Vec::new();
    let mut rows = 0usize;
    for p in parts {
        v.extend_from_slice(p.contiguous().as_slice().expect("contiguous"));
        rows += p.shape()[0];
    }
    Tensor::new(v, &[rows, c]).expect("concat")
}

/// `run_pair` の 1 回の実行結果: `History`・実際に処理された学習バッチ列（x の bit 列）・検証 logits の覗き穴の
/// 記録（device のみ）・学習後の検証 x に対する `predict`。
type RunOut = (History, Vec<Vec<u32>>, Vec<Tensor<f32>>, Tensor<f32>);

fn run_pair(c: &Case) -> PairOutcome {
    let rows = 11usize; // 端数バッチあり（batch_size 4 → 4,4,3）
    let epochs = 3usize;
    let x = data(rows, 4, 0.1);
    let xv = scale(&data(6, 4, 0.7), c.val_scale);
    let (y_f, yv_f) = (data(rows, 2, 0.2), data(6, 2, 0.3));
    let (y_i, yv_i) = (labels(rows, 3), labels(6, 3));
    let cfg_for = |e: usize| {
        FitConfig::new(e, 4)
            .shuffle(c.shuffle)
            .drop_last(c.drop_last)
    };
    let metrics: Vec<Metrics> = if c.metrics {
        vec![Metrics::Accuracy, Metrics::Precision]
    } else {
        vec![]
    };
    let seed = 20260126;
    // 1 回の実行。`device` なら計数つき CPU デバイス（検証 logits の覗き穴つき）を注入する。戻り値は
    // `History`・実際に処理された学習バッチ列（x の bit 列）・（device のとき）検証 logits の覗き穴の記録・
    // （host のとき）学習後の検証 x に対する `predict`。
    let run = |device: bool, e: usize| -> RunOut {
        TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
        crate::manual_seed(seed);
        let inj = device.then(|| Inject::new(recording_runner));
        let mut model;
        let h = if c.ce {
            model = compiled(mlp(3), c.opt, Loss::CrossEntropy);
            let v = c.validation.then_some((&xv, &yv_i));
            if device {
                model
                    .fit_on_with_callbacks(Device::Cpu, &x, &y_i, cfg_for(e), v, &mut [], &metrics)
                    .expect("fit_on")
            } else {
                model
                    .fit_with_metrics(&x, &y_i, cfg_for(e), v, &mut [], &metrics)
                    .expect("fit")
            }
        } else {
            model = compiled(mlp(2), c.opt, Loss::Mse);
            let v = c.validation.then_some((&xv, &yv_f));
            if device {
                model
                    .fit_on_with_callbacks(Device::Cpu, &x, &y_f, cfg_for(e), v, &mut [], &[])
                    .expect("fit_on")
            } else {
                model
                    .fit_with_callbacks(&x, &y_f, cfg_for(e), v, &mut [])
                    .expect("fit")
            }
        };
        let batches = TRAIN_BATCH_LOG
            .with(|l| l.borrow_mut().take())
            .unwrap_or_default();
        let probes = inj
            .map(|i| i.counts.probe_logits.lock().expect("lock").clone())
            .unwrap_or_default();
        let predicted = model.predict(&xv).expect("predict");
        (h, batches, probes, predicted)
    };
    let (host, host_batches, _, _) = run(false, epochs);
    let (dev, dev_batches, probes, _) = run(true, epochs);
    // 両経路が `manual_seed(seed)` から**実際に処理した学習バッチ列**（x の bit 列）が一致したときだけ
    // 比較する。`global_rng_test_lock` を取らない他テストがグローバル RNG を消費すると順列がずれうる。
    // 実行後の RNG 位置の一致ではバッチ順の一致を保証できないため、バッチ列そのものを突き合わせる
    // （PR #4470 レビュー指摘）。食い違えば比較の対象外とし（呼び出し側が最大 8 回まで撮り直す）、
    // 一致した比較は結果をそのまま判定する（数値の回帰を再試行で隠さない）。
    if host_batches != dev_batches {
        return PairOutcome::Interfered;
    }
    let numeric_ok = host.loss.len() == dev.loss.len()
        && host
            .loss
            .iter()
            .zip(&dev.loss)
            .all(|(a, b)| composite_close_f32(*a, *b))
        && host.val_loss.len() == dev.val_loss.len()
        && host
            .val_loss
            .iter()
            .zip(&dev.val_loss)
            .all(|(a, b)| composite_close_f32(*a, *b))
        && host.lr == dev.lr
        && host.val_metrics.len() == dev.val_metrics.len()
        && host.stopped_epoch.is_some() == dev.stopped_epoch.is_some();
    if !numeric_ok {
        eprintln!(
            "{}: host loss {:?} / dev loss {:?} / host val {:?} / dev val {:?}",
            c.label, host.loss, dev.loss, host.val_loss, dev.val_loss
        );
    }

    // 離散結果（分類 metrics・停止 epoch）は、決定記録 §10 (iii) の前提（各 epoch の**実際の検証バッチの
    // logits**）を assert できたときだけ完全一致を要求する。val_loss や最終 predict の合格では代用しない。
    // 両経路の epoch k の検証 logits: device は覗き穴（`argmax_rows_device_tracked` に渡った logits。
    // 検証バッチ順に epoch ごと 2 バッチ）、host は同じシードで k epoch だけ学習し直した `predict`
    // （epoch k 末の重みでの検証 x の logits）。host の再学習のバッチ列が本体の先頭 k epoch 分と
    // 一致することも確かめる（一致しなければ比較しない）。
    let mut precondition_ok = false;
    let mut discrete_ok = true;
    if c.ce && c.validation && c.metrics {
        let val_batches_per_epoch = 6usize.div_ceil(4);
        let train_batches_per_epoch = if c.drop_last {
            rows / 4
        } else {
            rows.div_ceil(4)
        };
        let mut all_close = probes.len() == epochs * val_batches_per_epoch;
        let mut all_separated = all_close;
        for k in 1..=epochs {
            if !all_close {
                break;
            }
            let (_, rerun_batches, _, host_logits) = run(false, k);
            if rerun_batches[..] != host_batches[..k * train_batches_per_epoch] {
                return PairOutcome::Interfered;
            }
            let dev_logits =
                concat_rows(&probes[(k - 1) * val_batches_per_epoch..k * val_batches_per_epoch]);
            all_close &= logits_composite_close(&host_logits, &dev_logits);
            all_separated &= rows_have_separated_top(&host_logits);
        }
        precondition_ok = all_close && all_separated;
        if precondition_ok {
            discrete_ok =
                host.val_metrics == dev.val_metrics && host.stopped_epoch == dev.stopped_epoch;
            if !discrete_ok {
                eprintln!(
                    "{}: 離散結果が不一致 host {:?} {:?} / dev {:?} {:?}",
                    c.label,
                    host.val_metrics,
                    host.stopped_epoch,
                    dev.val_metrics,
                    dev.stopped_epoch
                );
            }
        } else {
            eprintln!(
                "{}: §10 (iii) の前提を満たさない（logits 合格 {all_close}・首位分離 {all_separated}）。\
                 離散結果の一致は要求せず記録だけにする: host {:?} / dev {:?}",
                c.label, host.val_metrics, dev.val_metrics
            );
        }
    }
    PairOutcome::Compared {
        numeric_ok,
        discrete_ok,
        precondition_ok,
    }
}

pub(super) fn scale(t: &Tensor<f32>, k: f32) -> Tensor<f32> {
    let v = t
        .contiguous()
        .as_slice()
        .expect("contiguous")
        .iter()
        .map(|x| x * k)
        .collect();
    Tensor::new(v, t.shape()).expect("scale")
}

#[test]
fn history_matches_the_cpu_fit_within_req2_composite() {
    let _g = rng_lock();
    let adam = Optimizer::Adam(AdamConfig::default());
    let adamw = Optimizer::AdamW(AdamWConfig::default());
    let case = |label, opt, ce, shuffle, drop_last, validation, metrics| Case {
        label,
        opt,
        ce,
        shuffle,
        drop_last,
        validation,
        metrics,
        val_scale: if ce { 20.0 } else { 1.0 },
        require_discrete: metrics,
    };
    let cases = [
        case("mse sgd", sgd(), false, false, false, false, false),
        case("mse sgd shuffle", sgd(), false, true, false, true, false),
        case("mse adam drop_last", adam, false, true, true, true, false),
        case("ce adamw val metrics", adamw, true, true, false, true, true),
        case("ce sgd", sgd(), true, false, true, true, true),
    ];
    for c in &cases {
        let mut outcome = None;
        for _ in 0..8 {
            match run_pair(c) {
                PairOutcome::Interfered => {}
                done @ PairOutcome::Compared { .. } => {
                    outcome = Some(done);
                    break;
                }
            }
        }
        let Some(PairOutcome::Compared {
            numeric_ok,
            discrete_ok,
            precondition_ok,
        }) = outcome
        else {
            panic!(
                "{}: 8 回とも両経路の実際のバッチ列がそろわず比較できなかった",
                c.label
            );
        };
        assert!(
            numeric_ok,
            "{}: CPU の fit と REQ-2 統一複合判定で一致しない（同じバッチ列での比較）",
            c.label
        );
        if c.require_discrete {
            // 入力選びの検証: 前提（各 epoch の検証 logits の合格・首位の分離）が満たされない入力では
            // 離散結果の一致を要求できず、テストが意味を失うため失敗させる。
            assert!(
                precondition_ok,
                "{}: §10 (iii) の前提を満たす入力になっていない（val_scale を見直す）",
                c.label
            );
            assert!(
                discrete_ok,
                "{}: 前提を満たしたのに離散結果が不一致",
                c.label
            );
        }
    }
}
// ---------------------------------------------------------------- (b) 転送・待ちの計数

/// E = 2・B_t = 3・B_v = 2。バッチ 2 行で学習 6 行・検証 4 行。分類のクラス数は 2。
fn count_run(opt: Optimizer, ce: bool, metrics: bool) -> (Arc<Counts>, Vec<ChainLogEntry>) {
    count_run_classes(opt, ce, metrics, 2)
}

/// [`count_run`] のクラス数を変えられる版（`ce` のとき出力幅 = `classes`）。
fn count_run_classes(
    opt: Optimizer,
    ce: bool,
    metrics: bool,
    classes: usize,
) -> (Arc<Counts>, Vec<ChainLogEntry>) {
    let x = data(6, 4, 0.1);
    let xv = data(4, 4, 0.7);
    let (y_f, yv_f) = (data(6, 2, 0.2), data(4, 2, 0.3));
    let (y_i, yv_i) = (labels(6, classes as i32), labels(4, classes as i32));
    let inj = Inject::new(recording_runner);
    let cfg = FitConfig::new(2, 2);
    let ms: Vec<Metrics> = if metrics {
        vec![Metrics::Accuracy]
    } else {
        vec![]
    };
    if ce {
        let mut m = compiled(mlp(classes), opt, Loss::CrossEntropy);
        m.fit_on_with_callbacks(Device::Cpu, &x, &y_i, cfg, Some((&xv, &yv_i)), &mut [], &ms)
            .expect("fit_on");
    } else {
        let mut m = compiled(mlp(2), opt, Loss::Mse);
        m.fit_on_with_callbacks(Device::Cpu, &x, &y_f, cfg, Some((&xv, &yv_f)), &mut [], &[])
            .expect("fit_on");
    }
    let log = CHAIN_LOG.with(|l| l.borrow().clone());
    (Arc::clone(&inj.counts), log)
}

/// 検証 1 バッチの取得テンソルの形状列（`download_many` が 2 本取った呼び出し = loss + 予測クラス）。
fn validation_download_shapes(c: &Counts) -> Vec<Vec<Vec<usize>>> {
    c.many_shapes
        .lock()
        .expect("lock")
        .iter()
        .filter(|call| call.len() == 2)
        .cloned()
        .collect()
}

/// 分類 metrics の検証 1 バッチで取得するのは loss スカラー（`[]`）と予測クラス（`[N]`）だけで、
/// logits `[N, C]` 全体ではない。クラス数 C を変えても取得テンソルの形状が変わらない（転送量が C に
/// 比例しない。決定記録 §12 の方式 (a2)・PR #4470 レビュー指摘）。
#[test]
fn validation_downloads_loss_and_classes_only_independent_of_the_class_count() {
    let adam = Optimizer::Adam(AdamConfig::default());
    let per_classes: Vec<Vec<Vec<Vec<usize>>>> = [2usize, 5, 9]
        .iter()
        .map(|&c| validation_download_shapes(&count_run_classes(adam, true, true, c).0))
        .collect();
    // E = 2・B_v = 2 バッチ（各 2 行）= 4 回。取得するのは `[]` と `[2]`。
    let expected: Vec<Vec<Vec<usize>>> = vec![vec![vec![], vec![2]]; 4];
    for (c, shapes) in [2usize, 5, 9].iter().zip(&per_classes) {
        assert_eq!(shapes, &expected, "C = {c}: 取得テンソルの形状");
    }
    // metrics なしは loss スカラーだけ（1 本の `download_many`）で、`[N, C]` も `[N]` も取らない。
    let c = count_run_classes(adam, true, false, 5).0;
    let shapes = c.many_shapes.lock().expect("lock");
    assert!(
        shapes.iter().all(|call| call.iter().all(|s| s.len() <= 1)),
        "metrics なし: 2 次元の取得（logits 全体）が無い: {shapes:?}"
    );
}

#[test]
fn transfers_and_waits_stay_within_the_section_12_bounds() {
    const E: usize = 2;
    const B_T: usize = 3;
    const B_V: usize = 2;
    const P: usize = 4;
    let adam = Optimizer::Adam(AdamConfig::default());
    // (名前, optimizer, ce, metrics, S（Adam 系の m・v の数）)。
    let cases = [
        ("mse sgd", sgd(), false, false, 0usize),
        ("mse adam", adam, false, false, 2 * P),
        ("ce adam metrics", adam, true, true, 2 * P),
    ];
    for (name, opt, ce, metrics, s_buf) in cases {
        let (c, log) = count_run(opt, ce, metrics);
        let (h2d, d2h, waits) = c.snap();
        // 学習 step の入口の履歴から、同じ epoch 内の連続 2 step の差が H2D 2・D2H 1・待ち 1 であること
        // （B_T とログの添字から同一 epoch の区間だけを選び、各区間で 3 つを一緒に検査する。epoch をまたぐ
        // 区間は検証が入るため対象外）。
        assert_eq!(log.len(), E * B_T, "{name}: step 数");
        let mut checked = 0usize;
        for i in 0..log.len() - 1 {
            if i / B_T != (i + 1) / B_T {
                continue;
            }
            let (a, b) = (log[i].1, log[i + 1].1);
            assert_eq!(
                (b.0 - a.0, b.1 - a.1, b.2 - a.2),
                (2, 1, 1),
                "{name}: 区間 {i}→{} は H2D 2・D2H 1・待ち 1",
                i + 1
            );
            checked += 1;
        }
        assert_eq!(
            checked,
            E * (B_T - 1),
            "{name}: 検査した同一 epoch 区間の数"
        );
        let first = log[0].1;
        // 開始時: store 1 回（SGD）。Adam 系の持ち越し分は fresh のため取り込まない（H2D 0 の no-op）。
        assert_eq!(
            first.0,
            1 + 2,
            "{name}: 開始 H2D（store 1）+ 最初の step の x・y"
        );
        assert_eq!(first.1, 0, "{name}: 開始 D2H 0");
        assert_eq!(first.2, 0, "{name}: 開始の待ち 0");
        // 検証 1 バッチ: H2D 2（x・y）・待ち 1。D2H は metrics なしで 1（loss スカラーのみ。m = 1）、
        // ありで 2（loss スカラーとデバイス上で求めた予測クラス `[N]` を 1 回の `download_many` で取得。
        // 方式 (a2)・m = 2。待ちは 1。logits `[N, C]` は転送しない。形状は別のテストで検査する）。
        let m = if metrics { 2usize } else { 1 };
        // 上限式（§12）。c_e = 0。
        let h2d_bound = (P + s_buf) + E * 2 * (B_T + B_V);
        let d2h_bound = E * (B_T + B_V * m) + P + s_buf;
        assert!(h2d <= h2d_bound, "{name}: H2D {h2d} > {h2d_bound}");
        assert!(d2h <= d2h_bound, "{name}: D2H {d2h} > {d2h_bound}");
        // 待ち: 学習 1 + 検証 1 を E・バッチ数分 + 終了時 1。
        assert_eq!(
            waits,
            E * (B_T + B_V) + 1,
            "{name}: 待ちの合計（終了時は 1 回）"
        );
        // 等値: H2D = store 1 + 学習 2·B_t·E + 検証 2·B_v·E。D2H = 学習 1·B_t·E + 検証 m·B_v·E + 終了時。
        assert_eq!(h2d, 1 + E * 2 * B_T + E * 2 * B_V, "{name}: H2D");
        let end_d2h = if s_buf == 0 { 1 } else { 3 };
        assert_eq!(d2h, E * B_T + E * m * B_V + end_d2h, "{name}: D2H");
    }
}

/// 検証あり・metrics ありの分類で、複数の検証バッチ（B_v = 3）を集計した metrics の**値**を検査する
/// （設計 §10。件数だけを見ない）。学習率 0 で重みを動かさず、検証 logits の首位と次点の差が十分に大きい
/// データだけを使うので、予測クラスの離散結果は経路によらず決まる（差の下限をテスト内で確かめる）。期待値は
/// ホストの `predict`（同じ重み）から手計算の混同行列で求める。
#[test]
fn validation_metrics_values_aggregate_over_multiple_batches() {
    let classes = 3usize;
    let x = data(4, 4, 0.1);
    let y = labels(4, classes as i32);
    // 検証 6 行・バッチ 2 → 3 バッチ。入力を大きくして logits の首位余裕を広げる。
    let xv_small = data(6, 4, 0.7);
    let xv = Tensor::new(
        xv_small
            .contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .map(|v| v * 40.0)
            .collect(),
        &[6, 4],
    )
    .unwrap();
    let yv = labels(6, classes as i32);
    let mut m = compiled(
        mlp(classes),
        Optimizer::Sgd(SgdConfig::new(0.0)),
        Loss::CrossEntropy,
    );
    // 期待値: 同じ重み（lr = 0）のホスト forward から、予測クラス・首位余裕・混同行列を求める。
    let logits = m.predict(&xv).expect("predict");
    let lg = logits.contiguous();
    let lg = lg.as_slice().unwrap();
    let truth = yv.contiguous();
    let truth = truth.as_slice().unwrap();
    let mut confusion = vec![0u64; classes * classes];
    let mut correct = 0usize;
    for (r, &t) in truth.iter().enumerate() {
        let row = &lg[r * classes..(r + 1) * classes];
        let mut idx: Vec<usize> = (0..classes).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        let margin = row[idx[0]] - row[idx[1]];
        assert!(
            margin > 1e-2,
            "行 {r} の首位と次点の差が小さすぎる: {margin}"
        );
        confusion[t as usize * classes + idx[0]] += 1;
        if idx[0] == t as usize {
            correct += 1;
        }
    }
    let expected_acc = correct as f32 / truth.len() as f32;
    let h = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 2),
            Some((&xv, &yv)),
            &mut [],
            &[Metrics::Accuracy, Metrics::ConfusionMatrix],
        )
        .expect("fit_on");
    assert_eq!(h.val_metrics.len(), 1);
    let r = &h.val_metrics[0];
    assert_eq!(r.num_classes, classes);
    assert_eq!(
        r.confusion_matrix.as_deref(),
        Some(confusion.as_slice()),
        "3 つの検証バッチを集計した混同行列"
    );
    assert_eq!(
        r.confusion_matrix.as_ref().unwrap().iter().sum::<u64>(),
        6,
        "全検証サンプルが 1 回ずつ数えられる"
    );
    assert!(
        (r.accuracy.expect("accuracy") - expected_acc).abs() < 1e-6,
        "accuracy {:?} != {expected_acc}",
        r.accuracy
    );
}

// ---------------------------------------------------------------- (c) E2

fn adam_with_state() -> (Sequential, Tensor<f32>, Tensor<f32>) {
    let x = data(8, 4, 0.1);
    let y = data(8, 2, 0.2);
    let mut m = compiled(mlp(2), Optimizer::Adam(AdamConfig::default()), Loss::Mse);
    m.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 4))
        .expect("事前学習で状態を持たせる");
    (m, x, y)
}

#[test]
fn an_error_keeps_weights_optimizer_state_and_lr() {
    // Lambda が 2 epoch 目末に Err を返す。
    let (mut m, x, y) = adam_with_state();
    let (w0, s0, lr0) = (params_bits(&m), state_bits(&m), m.lr_for_test());
    let mut cbs = vec![
        Callback::LrSchedule(LrSchedule::per_epoch(
            crate::optim::StepLr::new(0.1, 1, 0.5).unwrap(),
        )),
        Callback::Lambda(LambdaCallback::on_epoch_end(|e, _| {
            if e == 1 {
                Err(AutodiffError::InvalidArgument("test: stop".to_string()))
            } else {
                Ok(())
            }
        })),
    ];
    let r = m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(3, 4),
        None,
        &mut cbs,
        &[],
    );
    assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
    assert_eq!(params_bits(&m), w0, "重み");
    assert_eq!(state_bits(&m), s0, "optimizer 状態");
    assert_eq!(m.lr_for_test().to_bits(), lr0.to_bits(), "学習率");

    // 後続バッチの範囲外のクラス添字（ホストの fit と同じ InvalidArgument）。
    let xi = data(8, 4, 0.5);
    let mut bad = labels(8, 3);
    {
        let mut v = bad.contiguous().as_slice().unwrap().to_vec();
        v[7] = 9;
        bad = Tensor::new(v, &[8]).unwrap();
    }
    let mut mc = compiled(
        mlp(3),
        Optimizer::Adam(AdamConfig::default()),
        Loss::CrossEntropy,
    );
    let ok = labels(8, 3);
    mc.fit_on(Device::Cpu, &xi, &ok, FitConfig::new(1, 4))
        .unwrap();
    let (w1, s1, lr1) = (params_bits(&mc), state_bits(&mc), mc.lr_for_test());
    let r = mc.fit_on(Device::Cpu, &xi, &bad, FitConfig::new(2, 4));
    assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
    let host = compiled(
        mlp(3),
        Optimizer::Adam(AdamConfig::default()),
        Loss::CrossEntropy,
    )
    .fit(&xi, &bad, FitConfig::new(2, 4));
    assert!(
        matches!(host, Err(AutodiffError::InvalidArgument(_))),
        "{host:?}"
    );
    assert_eq!(params_bits(&mc), w1);
    assert_eq!(state_bits(&mc), s1);
    assert_eq!(mc.lr_for_test().to_bits(), lr1.to_bits());
}

/// 終了時の `download_many` 失敗を注入する（書き戻しの前に失敗する場合）。重み・Adam の状態・学習率が
/// 呼び出し前のまま残る（E2）。
#[test]
fn a_failure_at_the_final_sync_keeps_the_pre_call_state() {
    let (mut m, x, y) = adam_with_state();
    let (w0, s0, lr0) = (params_bits(&m), state_bits(&m), m.lr_for_test());
    let c = Arc::new(Counts::default());
    HOOKS_OVERRIDE.with(|h| {
        *h.borrow_mut() = Some(FitOnHooks {
            make_tape: Rc::new(move |_| {
                Ok(crate::Tape(fandhe_ai_autodiff::Tape::new_with_ops(
                    Box::new(CountOps::new(Arc::clone(&c), true)),
                )))
            }),
            run_chain: train_step_device_chain_with_optimizer,
        })
    });
    let r = m.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 4));
    HOOKS_OVERRIDE.with(|h| *h.borrow_mut() = None);
    assert!(
        matches!(
            r,
            Err(AutodiffError::Backend(BackendError::InvalidArgument(_)))
        ),
        "{r:?}"
    );
    assert_eq!(params_bits(&m), w0);
    assert_eq!(state_bits(&m), s0);
    assert_eq!(m.lr_for_test().to_bits(), lr0.to_bits());
}

#[test]
fn unsupported_before_the_first_write_is_returned_as_is_without_the_tape_path() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let (w0, lr0) = (params_bits(&m), m.lr_for_test());
    let _inj = Inject::new(recording_runner);
    FORCE_UNSUPPORTED.with(|f| *f.borrow_mut() = true);
    let r = m.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 3));
    assert!(
        matches!(r, Err(AutodiffError::Backend(BackendError::Unsupported(_)))),
        "{r:?}"
    );
    // チェーンは 1 回だけ試され（Tape 経路・再試行なし）、ホストは不変。
    assert_eq!(CHAIN_LOG.with(|l| l.borrow().len()), 1);
    assert_eq!(params_bits(&m), w0);
    assert_eq!(m.lr_for_test().to_bits(), lr0.to_bits());
}

// ---------------------------------------------------------------- (d) 学習率

#[test]
fn per_epoch_lr_is_passed_as_the_value_at_epoch_start() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    for opt in [sgd(), Optimizer::Adam(AdamConfig::default())] {
        let mut m = compiled(mlp(2), opt, Loss::Mse);
        let _inj = Inject::new(recording_runner);
        let mut cbs = vec![Callback::LrSchedule(LrSchedule::per_epoch(
            crate::optim::StepLr::new(0.1, 1, 0.5).unwrap(),
        ))];
        let h = m
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                FitConfig::new(3, 3),
                None,
                &mut cbs,
                &[],
            )
            .expect("fit_on");
        let log = CHAIN_LOG.with(|l| l.borrow().clone());
        assert_eq!(log.len(), 6, "2 step × 3 epoch");
        for (epoch, lr) in h.lr.iter().enumerate() {
            for step in 0..2 {
                assert_eq!(
                    log[epoch * 2 + step].0.to_bits(),
                    lr.to_bits(),
                    "epoch {epoch} の更新に渡る学習率は History.lr と同じ（epoch 開始時の値）"
                );
            }
        }
        assert!(h.lr[0] > h.lr[1] && h.lr[1] > h.lr[2], "{:?}", h.lr);
        // 終了時に optimizer に残るのは最終 epoch で使った値。
        assert_eq!(m.lr_for_test().to_bits(), h.lr[2].to_bits());
    }
}

// ---------------------------------------------------------------- その他

#[test]
fn two_calls_equal_one_call_with_double_the_epochs_for_adam_carry_over() {
    let x = data(8, 4, 0.1);
    let y = data(8, 2, 0.2);
    for opt in [
        Optimizer::Adam(AdamConfig::default()),
        Optimizer::AdamW(AdamWConfig::default()),
    ] {
        let mut a = compiled(mlp(2), opt, Loss::Mse);
        a.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 4)).unwrap();
        a.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 4)).unwrap();
        let mut b = compiled(mlp(2), opt, Loss::Mse);
        b.fit_on(Device::Cpu, &x, &y, FitConfig::new(4, 4)).unwrap();
        assert_eq!(params_bits(&a), params_bits(&b), "重みが bit 一致する");
        assert_eq!(state_bits(&a), state_bits(&b), "Adam の状態が bit 一致する");
        assert!(!state_bits(&a).is_empty());
    }
}

#[test]
fn written_back_adam_state_loads_into_the_host_optimizer_and_continues_in_host_fit() {
    let (mut m, x, y) = adam_with_state();
    // ホストの fit が書き戻された状態を受け取って学習を続けられる。
    m.fit(&x, &y, FitConfig::new(1, 4)).expect("host fit");
}

#[test]
fn host_forward_shape_errors_match_the_host_fit() {
    // x の列数不一致・Dropout2d（p = 0）の rank 要求は、ホストの fit と同じ型・variant で返る。
    let y = data(6, 2, 0.2);
    let x_bad = data(6, 3, 0.1);
    let h = compiled(mlp(2), sgd(), Loss::Mse).fit(&x_bad, &y, FitConfig::new(1, 3));
    let d =
        compiled(mlp(2), sgd(), Loss::Mse).fit_on(Device::Cpu, &x_bad, &y, FitConfig::new(1, 3));
    assert_eq!(
        format!("{:?}", h.unwrap_err()),
        format!("{:?}", d.unwrap_err())
    );

    let x = data(6, 4, 0.1);
    let with_d2 = || {
        Sequential::new()
            .add_linear(4, 2, 3)
            .unwrap()
            .add_dropout2d(0.0)
            .unwrap()
    };
    let h = compiled(with_d2(), sgd(), Loss::Mse).fit(&x, &y, FitConfig::new(1, 3));
    let d = compiled(with_d2(), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 3));
    assert_eq!(
        format!("{:?}", h.unwrap_err()),
        format!("{:?}", d.unwrap_err())
    );
}

#[test]
fn loss_target_mismatch_and_zero_batches_match_the_host_fit() {
    let x = data(6, 4, 0.1);
    let y_f = data(6, 2, 0.2);
    let y_i = labels(6, 2);
    // CE × f32 の target と MSE × i32 の target。
    let h = compiled(mlp(2), sgd(), Loss::CrossEntropy).fit(&x, &y_f, FitConfig::new(1, 3));
    let d = compiled(mlp(2), sgd(), Loss::CrossEntropy).fit_on(
        Device::Cpu,
        &x,
        &y_f,
        FitConfig::new(1, 3),
    );
    assert_eq!(norm(h.unwrap_err()), norm(d.unwrap_err()));
    let h = compiled(mlp(2), sgd(), Loss::Mse).fit(&x, &y_i, FitConfig::new(1, 3));
    let d = compiled(mlp(2), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y_i, FitConfig::new(1, 3));
    assert_eq!(norm(h.unwrap_err()), norm(d.unwrap_err()));
    // drop_last で全バッチが落ちる（count == 0）。
    let cfg = FitConfig::new(1, 8).drop_last(true);
    let h = compiled(mlp(2), sgd(), Loss::Mse).fit(&x, &y_f, cfg);
    let d = compiled(mlp(2), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y_f, cfg);
    assert_eq!(norm(h.unwrap_err()), norm(d.unwrap_err()));
}

/// 許容区間 `[lo, hi]`: 参照値 `v` に対し `composite_close_f32` を満たしうる値の集合を、保守的な半幅
/// `w(v)`（決定記録 §10 (iii)）で外側から覆う。端点は f64 で求め f32 へ**外向き**に丸める。
pub(super) fn tolerance_interval(v: f32) -> (f32, f32) {
    let w = tol_half_width(v);
    let (lo, hi) = (v as f64 - w, v as f64 + w);
    let mut lo32 = lo as f32;
    if (lo32 as f64) > lo {
        lo32 = lo32.next_down();
    }
    let mut hi32 = hi as f32;
    if (hi32 as f64) < hi {
        hi32 = hi32.next_up();
    }
    (lo32, hi32)
}

/// `EarlyStopping`（`callbacks.rs::MonitorMode::is_improvement` の `Min`）の比較式の f32 での写し。
pub(super) fn early_stopping_improves(value: f32, best: f32, min_delta: f32) -> bool {
    value < best - min_delta
}

#[test]
fn early_stopping_without_restore_stops_and_records_the_epoch() {
    let x = data(8, 4, 0.1);
    let y = data(8, 2, 0.2);
    // 正の `min_delta` を使い、判定を比較境界（差 0）から離す。
    let min_delta = 0.01f32;
    let early = || {
        vec![Callback::EarlyStopping(
            EarlyStopping::new(1)
                .monitor(Monitor::Loss)
                .min_delta(min_delta)
                .expect("min_delta"),
        )]
    };
    let mut m = compiled(mlp(2), Optimizer::Sgd(SgdConfig::new(0.0)), Loss::Mse);
    // lr 0 では loss が改善しない → patience 1 で停止する。
    let mut cbs = early();
    let h = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(10, 4),
            None,
            &mut cbs,
            &[],
        )
        .expect("fit_on");
    assert!(h.stopped_epoch.is_some(), "{h:?}");
    assert!(h.loss.len() < 10);
    let mut hm = compiled(mlp(2), Optimizer::Sgd(SgdConfig::new(0.0)), Loss::Mse);
    let mut cbs = early();
    let hh = hm
        .fit_with_callbacks(&x, &y, FitConfig::new(10, 4), None, &mut cbs)
        .expect("fit");
    // §10 (iii) の前提 1: 各 epoch の両経路の監視値（loss）が統一複合判定で一致する。
    assert_eq!(h.loss.len(), hh.loss.len());
    for (a, b) in h.loss.iter().zip(&hh.loss) {
        assert!(composite_close_f32(*a, *b), "loss が一致しない: {a} {b}");
    }
    // 前提 2（必須条件）: 比較式の f32 角点評価。CPU 側の各 epoch の値の許容区間の端点
    // （`value` と `best` の下端・上端の 2×2 = 4 点）に実装と同じ f32 の式を適用し、4 点すべてで結果が
    // CPU 側の実値の結果と同じになる。最良値の初期値（+∞）は両経路で共通の固定値なので区間を作らない。
    // 最良値は、改善と判定された epoch の値（lr = 0 では epoch 0 のみ）。
    let mut best_ref: Option<f32> = None;
    for (e, v) in hh.loss.iter().enumerate() {
        let expected = early_stopping_improves(*v, best_ref.unwrap_or(f32::INFINITY), min_delta);
        let (v_lo, v_hi) = tolerance_interval(*v);
        let best_corners: Vec<f32> = match best_ref {
            Some(b) => {
                let (lo, hi) = tolerance_interval(b);
                vec![lo, hi]
            }
            None => vec![f32::INFINITY],
        };
        for value in [v_lo, v_hi] {
            for best in &best_corners {
                assert_eq!(
                    early_stopping_improves(value, *best, min_delta),
                    expected,
                    "epoch {e}: 角点 (value {value}, best {best}) で改善判定が CPU の実値と食い違う"
                );
            }
        }
        if expected {
            best_ref = Some(*v);
        }
    }
    // 上で全角点が揃うことを確かめたので、停止 epoch の一致を要求する。
    assert_eq!(hh.stopped_epoch, h.stopped_epoch);
}

#[test]
fn logger_and_progress_line_run_in_the_host_order() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let tmp = TmpDir::new();
    let path = tmp.path("log.csv");
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let mut cbs = vec![Callback::CsvLogger(CsvLogger::new(&path))];
    let cfg = FitConfig::new(2, 3).verbose(Verbosity::Epoch);
    let mut out: Vec<u8> = Vec::new();
    m.fit_with_callbacks_named_path_to(
        "fit_on_with_callbacks",
        &x,
        &y,
        cfg,
        &FitWeights::default(),
        None,
        &mut cbs,
        &[],
        None,
        None,
        FitPath::Device(Device::Cpu),
        &mut out,
    )
    .expect("device path with writer");
    let lines = String::from_utf8(out).unwrap().lines().count();
    let log = std::fs::read_to_string(&path).unwrap();
    assert_eq!(log.lines().count(), 3);
    assert_eq!(lines, 2, "epoch ごとに進捗 1 行");
}

/// テスト専用の一時ディレクトリ（排他作成・0700・Drop で削除）。#4375・#4376・#4377 のテストが共有する
/// 唯一の実装。共有 tmp の予測可能なパスへ書くとシンボリックリンク経由で別ファイルを削除・上書きしうる
/// ため、`create`（既存なら失敗）で新規に作ったディレクトリだけを使う。
pub(super) struct TmpDir(std::path::PathBuf);

impl TmpDir {
    pub(super) fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..64 {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("fit_on_tests_{}_{nanos}_{n}", std::process::id()));
            #[cfg(unix)]
            let b = {
                use std::os::unix::fs::DirBuilderExt;
                let mut b = std::fs::DirBuilder::new();
                b.mode(0o700);
                b
            };
            #[cfg(not(unix))]
            let b = std::fs::DirBuilder::new();
            if b.create(&dir).is_ok() {
                return TmpDir(dir);
            }
        }
        panic!("一時ディレクトリを排他作成できない");
    }

    /// ディレクトリ内のパス。
    pub(super) fn path(&self, name: &str) -> std::path::PathBuf {
        self.0.join(name)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
