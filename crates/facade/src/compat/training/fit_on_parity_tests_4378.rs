//! イシュー #4378: `Sequential::fit_on` 系（GPU の fit）を、同一デバイスの Tape 参照と CPU の `fit` の
//! 両方と比べるテスト。正は `docs/compat-gpu-fit-entry-decision.md` §10・§13・§17。
//!
//! # 役割と既存テストとの分担
//! - #4376（`fit_on_loop_tests_4376`）・#4377（`fit_on_callbacks_tests_4377`）は `Device::Cpu` の
//!   `fit_on` と CPU の `fit` の `History`・callback の判断を比べる。本ファイルはそこに無い
//!   **同一デバイスの Tape 参照**（§10 (ii)(a)）、**最終パラメータ・`predict`・保存重み**の比較、
//!   **CUDA・Metal 実機の `#[ignore]` テスト**を足す。
//! - 参照経路はテスト内だけで組む（実行時の経路にはしない。`fit_on` は実行時に Tape・CPU へ落とさない。§9）。
//!   使うのは facade の公開 Tape API（`init_device_param_store`・`forward_resident`・損失・
//!   `backward_device_param_store`・`step_device_param_store*`）だけで、`tests/api_surface.rs` が監視する
//!   内部名は書かない。
//!
//! # 判定（§10）
//! - Tape 参照との比較: bit 一致（NaN はクラス一致）を既定にする。bit 一致が成り立たないと**実測で記録された**
//!   構成（[`REQ2_MEASURED`] に名前で列挙）だけを、決定記録 §13 判断 2 に従って [`Judge::Req2`] で緩める
//!   （判定式・tolerance・baseline は変えない。REQ-2 統一複合判定は `composite_close_f32` をそのまま使い、
//!   同じ NaN・同符号の無限大でも合格にしない）。記録の無い構成は GPU でも [`Judge::Bits`] を既定にする。
//! - CE × Adam／AdamW（追加の決定 11）は [`Judge::LossGrad`]: 合否は loss と**更新前の勾配**（各 step。
//!   fit_on 側は Adam の 1 次モーメントの差分から復元する）の REQ-2 で決め、更新後のパラメータ・それに由来する
//!   量（`val_loss`・`predict`・保存重み等）は合否に使わず観測として出力する。
//! - 離散結果（予測クラス・`stopped_epoch`）は、§10 (iii) の前提条件（対象 logits／監視値が REQ-2 に合格し、
//!   首位クラスの許容区間が他候補と分離している／`EarlyStopping` の判断が f32 の全角点で変わらない）が成り立つ
//!   入力でだけ完全一致を要求し、成り立たない入力は記録に留める。
//! - 比較できなかった入力（バッチ列の不一致・保存物の欠落）は成功にしない。デバイスを解決できない
//!   （`BackendError::DeviceUnavailable`）ときだけ判定不能として戻る。
//! - CPU の `fit` との比較: REQ-2 統一複合判定。短い学習の `val_loss` が不合格なら失敗にする
//!   （#4361 持ち越し 3）。離散結果（`best_epoch`・`val_metrics`）は数値が合格した入力で記録し、
//!   CPU との停止 epoch・保存 epoch が分かれた入力では保存重みの一致を要求しない（持ち越し 2）。
//!   長い学習は合否に使わず、離散結果を含めすべて観測として記録する（§13 判断 4）。
//! - すべての比較は量ごとに `FIT_ON_PARITY ...` の 1 行を出力する（実機実測 #4392・#4394・#4395 で集計する）。
//!
//! # 実行
//! - CPU（CI）: `cargo test -p fandhe-ai --lib fit_on_parity_tests_4378`
//! - CUDA 実機: `cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1`
//! - Metal 実機: 同じコマンドを macOS 実機で実行する。
//!
//! 形状は小さく（入力 4・隠れ 6・出力 2〜3・学習 11 行・バッチ 4）、CUDA の Tensor Core 経路（TF32 は既定
//! OFF）・Metal の split-K 経路の対象外にして baseline 方式（`coding-rust.md`）を使わない。
//! `set_cuda_gemm_precision`・`FANDHE_AI_CUDA_GRAPH_TRAIN` は使わない（既定の設定で回す）。

use super::fit_on_callbacks_tests_4377::sd_bits;
use super::fit_on_loop::{FitOnHooks, HOOKS_OVERRIDE, TRAIN_BATCH_LOG};
use super::fit_on_loop_tests_4376::{TmpDir, compiled, data, labels, rng_lock};
use super::*;
use crate::compat::callbacks::{EarlyStopping, LrSchedule, ModelCheckpoint, Monitor};
use crate::optim::{AdamConfig, AdamWConfig, LrScheduler, SgdConfig, StepLr};
use fandhe_ai_autodiff::optim::resident_input::{ResidentInput, TrainStepLoss};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainOptimizer, sync_params_and_optimizer_state_to_host,
    train_step_device_chain_with_optimizer,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_tensor_core::Activation;
use fandhe_ai_tensor_core::tolerance::{
    ABSOLUTE_RESCUE_THRESHOLD, RELATIVE_TOLERANCE, composite_close_f32,
};
use std::cell::RefCell;
use std::sync::Mutex;

/// 実機（GPU）を使うテストの直列化。グローバル RNG は `rng_lock()` が別に直列化する。
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

const SEED: u64 = 20261126;

// ---------------------------------------------------------------- 判定

/// 構成ごとの判定方式（表 B。デバイスと構成から [`judge_for`] が固定する）。
#[derive(Clone, Copy, Debug, PartialEq)]
enum Judge {
    /// bit 一致（NaN はクラス一致。`+0.0`／`-0.0` は区別）。
    Bits,
    /// 同一デバイスの Tape 参照と REQ-2 統一複合判定（bit 一致が成り立たない構成。§13 判断 2）。
    Req2,
    /// CE × Adam／AdamW（決定 11）: loss と更新前の勾配だけ REQ-2。更新後の量は観測。
    LossGrad,
}

/// 量ごとの合否の扱い。
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Bits,
    Req2,
    /// 記録だけ（合否に使わない）。
    Observe,
}

/// 比較結果の集約。全量を出力してから `finish` でまとめて判定する。
struct Rec {
    case: String,
    device: String,
    failures: Vec<String>,
    /// 長い学習の観測用。`exact` も合否に使わず出力だけにする（§13 判断 4）。
    observe: bool,
}

impl Rec {
    fn new(case: &str, device: &str) -> Self {
        Rec {
            case: case.to_string(),
            device: device.to_string(),
            failures: Vec::new(),
            observe: false,
        }
    }

    fn observing(mut self, observe: bool) -> Self {
        self.observe = observe;
        self
    }

    /// 2 本の f32 列を比べて 1 行出力し、合否を集約する。
    fn cmp(&mut self, quantity: &str, mode: Mode, a: &[f32], b: &[f32]) {
        let mut bit_mismatch = 0usize;
        let mut req2_fail = 0usize;
        let (mut max_abs, mut max_rel) = (0.0f64, 0.0f64);
        let len_ok = a.len() == b.len();
        if len_ok {
            for (x, y) in a.iter().zip(b) {
                let same = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
                if !same {
                    bit_mismatch += 1;
                }
                // REQ-2 は NaN・無限大のクラス一致で救済しない（クラス一致は bit 判定だけ）。
                if !(x.is_finite() && y.is_finite() && composite_close_f32(*x, *y)) {
                    req2_fail += 1;
                }
                if x.is_finite() && y.is_finite() {
                    let d = (*x as f64 - *y as f64).abs();
                    max_abs = max_abs.max(d);
                    let scale = (*x as f64).abs().max((*y as f64).abs()).max(1e-12);
                    max_rel = max_rel.max(d / scale);
                }
            }
        }
        let pass = len_ok
            && match mode {
                Mode::Bits => bit_mismatch == 0,
                Mode::Req2 => req2_fail == 0,
                Mode::Observe => true,
            };
        let verdict = match (mode, pass) {
            (Mode::Observe, _) => "observed",
            (_, true) => "pass",
            (_, false) => "FAIL",
        };
        let judge = match mode {
            Mode::Bits => "bits",
            Mode::Req2 => "req2",
            Mode::Observe => "observe",
        };
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge={judge} total={} \
             bit_mismatch={bit_mismatch} req2_fail={req2_fail} max_abs={max_abs:e} \
             max_rel={max_rel:e} verdict={verdict}{}",
            self.case,
            self.device,
            a.len(),
            if len_ok { "" } else { " (length-mismatch)" }
        );
        if !pass {
            self.failures.push(format!("{} / {quantity}", self.case));
        }
    }

    /// 完全一致を要求する離散結果。
    fn exact<T: PartialEq + std::fmt::Debug>(&mut self, quantity: &str, a: &T, b: &T) {
        let pass = a == b;
        let verdict = match (self.observe, pass) {
            (true, _) => "observed",
            (false, true) => "pass",
            (false, false) => "FAIL",
        };
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge=exact verdict={verdict}",
            self.case, self.device,
        );
        if !pass && !self.observe {
            self.failures
                .push(format!("{} / {quantity}: {a:?} != {b:?}", self.case));
        }
    }

    /// 離散結果の記録（合否に使わない。前提条件が成り立たない入力用）。
    fn record<T: PartialEq + std::fmt::Debug>(&mut self, quantity: &str, a: &T, b: &T) {
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge=record verdict=recorded \
             equal={} left={a:?} right={b:?}",
            self.case,
            self.device,
            a == b
        );
    }

    fn finish(self) {
        assert!(
            self.failures.is_empty(),
            "FIT_ON_PARITY の不合格: {:?}",
            self.failures
        );
    }
}

// ---------------------------------------------------------------- 構成・フィクスチャ

#[derive(Clone, Copy, PartialEq, Debug)]
enum Act {
    Relu,
    Tanh,
    Sigmoid,
    Gelu,
}

#[derive(Clone, Copy)]
struct Cfg {
    label: &'static str,
    ce: bool,
    opt: Optimizer,
    act: Act,
    shuffle: bool,
    drop_last: bool,
    validation: bool,
    metrics: bool,
    step_lr: bool,
    checkpoint: bool,
    /// `EarlyStopping`（`restore_best_weights`）を足し、最良 epoch ≠ 最終 epoch の復元を検査する。
    restore: bool,
}

fn opt_lr(o: &Optimizer) -> f32 {
    match o {
        Optimizer::Sgd(c) => c.lr,
        Optimizer::Adam(c) => c.lr,
        Optimizer::AdamW(c) => c.lr,
        _ => panic!("本テストが使わない optimizer"),
    }
}

/// bit 一致が成り立たないと**実測で記録された**構成（GPU）。ここに無い構成は bit 一致を要求する
/// （未記録を緩めない。PR #4473 レビュー）。根拠: CE × SGD は #4364・#4365（Metal で bit 不一致・REQ-2 合格）、
/// Sigmoid は #4371・#4372 の記録。CE × Adam／AdamW は `Judge::LossGrad`（決定 11）で別に扱う。
/// CE × SGD の restore 構成（`h_…`）は未記録のため載せない。
const REQ2_MEASURED: &[&str] = &["d_ce_sgd_relu_droplast_steplr", "e2_mse_sgd_sigmoid"];

fn is_adam_family(o: &Optimizer) -> bool {
    matches!(o, Optimizer::Adam(_) | Optimizer::AdamW(_))
}

/// 表 B: デバイス × 構成から判定方式を固定する（実測前にコード内の定数で決める）。
/// CPU は全量 bit 一致（#4363・#4368 の実測）。GPU は CE × Adam／AdamW が決定 11 の `LossGrad`、
/// [`REQ2_MEASURED`] の構成が `Req2`、それ以外（未記録）は `Bits`。
fn judge_for(device: Device, cfg: &Cfg) -> Judge {
    if device == Device::Cpu {
        return Judge::Bits;
    }
    if cfg.ce && is_adam_family(&cfg.opt) {
        return Judge::LossGrad;
    }
    if REQ2_MEASURED.contains(&cfg.label) {
        return Judge::Req2;
    }
    Judge::Bits
}

/// REQ-2 の複合判定で「同じ値」とみなす区間の半幅（保守的に 1% 広げる）。
fn tol_half_width(x: f32) -> f64 {
    (RELATIVE_TOLERANCE * (x as f64).abs()).max(ABSOLUTE_RESCUE_THRESHOLD) * 1.01
}

/// 2 本の列が全要素で REQ-2 統一複合判定に合格し、長さが等しいか（NaN・無限大は不合格）。
fn req2_all(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && y.is_finite() && composite_close_f32(*x, *y))
}

/// §10 (iii) の分類の前提: 各行で首位クラスの許容区間の下端が、他候補の許容区間の上端より上にある。
fn top_class_separated(logits: &Tensor<f32>) -> bool {
    let t = logits.contiguous();
    let c = *t.shape().last().expect("shape");
    t.as_slice().expect("slice").chunks_exact(c).all(|row| {
        let top = row
            .iter()
            .enumerate()
            .fold(0usize, |bi, (j, v)| if *v > row[bi] { j } else { bi });
        row.iter().all(|v| v.is_finite())
            && row.iter().enumerate().all(|(j, v)| {
                j == top
                    || (row[top] as f64 - tol_half_width(row[top]))
                        > (*v as f64 + tol_half_width(*v))
            })
    })
}

/// 予測クラスの完全一致を要求できる入力か（§10 (iii)。logits 同士が REQ-2 合格かつ両側とも首位が分離）。
fn classes_decidable(a: &Tensor<f32>, b: &Tensor<f32>) -> bool {
    req2_all(&flat(a), &flat(b)) && top_class_separated(a) && top_class_separated(b)
}

/// `EarlyStopping`（Min・patience・min_delta。`Monitor::Loss`）の停止 epoch を、監視値の列から求める。
/// `callbacks.rs::try_observe` と同じ判定式（改善は `value < best - min_delta`、`wait >= patience` で停止）。
fn es_stop(values: &[f32], patience: usize, min_delta: f32) -> Option<usize> {
    let (mut best, mut wait) = (f32::INFINITY, 0usize);
    for (e, v) in values.iter().enumerate() {
        if *v < best - min_delta {
            best = *v;
            wait = 0;
        } else {
            wait += 1;
            if wait >= patience {
                return Some(e);
            }
        }
    }
    None
}

/// 監視値の列 `values` を、各値の REQ-2 許容区間の両端（2^n 個の角点）へ動かしても停止 epoch が変わらないか。
/// 角点が多すぎる（n > 12）ときは確認できないものとして `false`。
fn es_stable_at_corners(values: &[f32], patience: usize, min_delta: f32) -> bool {
    if values.len() > 12 || values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let base = es_stop(values, patience, min_delta);
    (0u32..1 << values.len()).all(|mask| {
        let moved: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let w = tol_half_width(*v);
                let sign = if mask >> i & 1 == 1 { 1.0 } else { -1.0 };
                (*v as f64 + sign * w) as f32
            })
            .collect();
        es_stop(&moved, patience, min_delta) == base
    })
}

/// `stopped_epoch` の完全一致を要求できる入力か（§10 (iii)）。`EarlyStopping` を持たない構成は常に `None` で
/// 一致するため要求できる。持つ構成は両側の監視値が REQ-2 合格で、両側とも全角点で判断が変わらないときだけ。
fn stopped_epoch_decidable(cfg: &Cfg, a_loss: &[f32], b_loss: &[f32]) -> bool {
    !cfg.restore
        || (req2_all(a_loss, b_loss)
            && es_stable_at_corners(a_loss, ES_PATIENCE, ES_MIN_DELTA)
            && es_stable_at_corners(b_loss, ES_PATIENCE, ES_MIN_DELTA))
}

const ES_PATIENCE: usize = 2;
/// 値の大きな min_delta（最初の epoch だけが改善になる）。
const ES_MIN_DELTA: f32 = 1.0e6;

struct Fx {
    x: Tensor<f32>,
    y_f: Tensor<f32>,
    y_i: Tensor<i32>,
    xv: Tensor<f32>,
    yv_f: Tensor<f32>,
    yv_i: Tensor<i32>,
}

/// 学習 11 行（バッチ 4・4・3 の端数あり）・検証 6 行（4・2）。
fn fixture() -> Fx {
    Fx {
        x: data(11, 4, 0.1),
        y_f: data(11, 2, 0.2),
        y_i: labels(11, 3),
        xv: data(6, 4, 0.7),
        yv_f: data(6, 2, 0.3),
        yv_i: labels(6, 3),
    }
}

fn mk_model(act: Act, out: usize) -> Sequential {
    let m = Sequential::new().add_linear(4, 6, 11).unwrap();
    let m = match act {
        Act::Relu => m.add_relu(),
        Act::Tanh => m.add_tanh(),
        Act::Sigmoid => m.add_sigmoid(),
        Act::Gelu => m.add_gelu(),
    };
    m.add_linear(6, out, 12).unwrap()
}

fn cfg_base(label: &'static str) -> Cfg {
    Cfg {
        label,
        ce: false,
        opt: Optimizer::Sgd(SgdConfig::new(0.05)),
        act: Act::Relu,
        shuffle: false,
        drop_last: false,
        validation: true,
        metrics: false,
        step_lr: false,
        checkpoint: true,
        restore: false,
    }
}

/// 表 A（ReLU 構成。Metal でも使える）。
fn relu_cases() -> Vec<Cfg> {
    vec![
        // a: 端数バッチ（3）・val_loss・保存重み
        cfg_base("a_mse_sgd_relu_tail"),
        // b: shuffle・drop_last
        Cfg {
            opt: Optimizer::Adam(AdamConfig::default()),
            shuffle: true,
            drop_last: true,
            ..cfg_base("b_mse_adam_relu_shuffle_droplast")
        },
        // c: CE × AdamW・Accuracy
        Cfg {
            ce: true,
            opt: Optimizer::AdamW(AdamWConfig::default()),
            shuffle: true,
            metrics: true,
            ..cfg_base("c_ce_adamw_relu_metrics")
        },
        // d: CE × SGD・drop_last・学習率スケジュール
        Cfg {
            ce: true,
            drop_last: true,
            metrics: true,
            step_lr: true,
            ..cfg_base("d_ce_sgd_relu_droplast_steplr")
        },
        // f: MSE × SGD・学習率スケジュール
        Cfg {
            step_lr: true,
            ..cfg_base("f_mse_sgd_relu_steplr")
        },
        // g: ModelCheckpoint + restore 付き EarlyStopping（最良 epoch 0・最終 epoch 2。§10 (ii)(a)）
        Cfg {
            restore: true,
            ..cfg_base("g_mse_sgd_relu_restore_best")
        },
        // h: CE × SGD の restore（予測クラスの比較を含む）
        Cfg {
            ce: true,
            metrics: true,
            restore: true,
            ..cfg_base("h_ce_sgd_relu_restore_best")
        },
    ]
}

/// 表 A の e（Sigmoid・Tanh・GELU。E1 が Metal を拒否するため CPU・CUDA だけ）。
fn act_cases() -> Vec<Cfg> {
    vec![
        Cfg {
            act: Act::Tanh,
            shuffle: true,
            ..cfg_base("e1_mse_sgd_tanh")
        },
        Cfg {
            act: Act::Sigmoid,
            ..cfg_base("e2_mse_sgd_sigmoid")
        },
        Cfg {
            ce: true,
            opt: Optimizer::Adam(AdamConfig::default()),
            act: Act::Gelu,
            shuffle: true,
            ..cfg_base("e3_ce_adam_gelu")
        },
    ]
}

fn flat(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().expect("slice").to_vec()
}

fn flat_all(ts: &[Tensor<f32>]) -> Vec<f32> {
    ts.iter().flat_map(flat).collect()
}

/// state_dict をキー順に並べて平坦化する。呼び出し側は先に [`sd_layout`] の一致を確かめる。
fn flat_sd(sd: &HashMap<String, Tensor<f32>>) -> Vec<f32> {
    let mut keys: Vec<&String> = sd.keys().collect();
    keys.sort();
    keys.into_iter().flat_map(|k| flat(&sd[k])).collect()
}

/// state_dict のキー集合とテンソル形状（キー順）。平坦化比較の前に一致を確かめる（取り違え・欠落を
/// 値の比較へ持ち込まない）。
fn sd_layout(sd: &HashMap<String, Tensor<f32>>) -> Vec<(String, Vec<usize>)> {
    let mut v: Vec<(String, Vec<usize>)> = sd
        .iter()
        .map(|(k, t)| (k.clone(), t.shape().to_vec()))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------- `fit_on`／CPU `fit` の 1 回

struct Out {
    hist: History,
    stopped_epoch: Option<usize>,
    batches: Vec<Vec<u32>>,
    params: Vec<Tensor<f32>>,
    predict: Tensor<f32>,
    ckpt_epoch: Option<usize>,
    ckpt_state: Option<HashMap<String, Tensor<f32>>>,
    ckpt_file: Option<HashMap<String, Tensor<f32>>>,
    /// 各 step の更新前の勾配（`gradprobe` を有効にした CE × Adam／AdamW の `fit_on` だけ。平坦化して連結）。
    grads: Vec<f32>,
}

thread_local! {
    /// [`gradprobe_runner`] が復元した更新前の勾配を step 順に連結する。
    static GRAD_LOG: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Adam 系の 1 次モーメント `m`（slot 順に連結）を host へ読む。Adam の step が無い store は空。
fn host_adam_m(store: &DeviceParamStore, tape: &fandhe_ai_autodiff::Tape) -> Vec<f32> {
    let (_, state) = sync_params_and_optimizer_state_to_host(store, tape).expect("sync state");
    let Some(sd) = state else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(m) = sd.get(&format!("state.{i}.m")) {
        out.extend(flat(m));
        i += 1;
    }
    out
}

/// テスト専用の `FitOnChainRunner`: 本番のチェーンへ委譲し、step の前後の `m` から更新前の勾配を復元する
/// （`m_t = β1·m_(t-1) + (1-β1)·g` より `g = (m_t - β1·m_(t-1)) / (1-β1)`。決定 11 の「更新前の勾配」。
/// 公開面に勾配の取得経路が無いための測定手段で、`fit_on` の挙動は変えない）。
fn gradprobe_runner<'a, 't>(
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
    let beta1 = match opt {
        ResidentChainOptimizer::Adam(c) => c.beta1,
        ResidentChainOptimizer::AdamW(c) => c.beta1,
        _ => return train_step_device_chain_with_optimizer(store, tape, x, y, steps, opt, loss),
    };
    let before = host_adam_m(store, tape);
    let handle = train_step_device_chain_with_optimizer(store, tape, x, y, steps, opt, loss)?;
    let after = host_adam_m(store, tape);
    let b = beta1 as f64;
    GRAD_LOG.with(|l| {
        let mut l = l.borrow_mut();
        for (i, a) in after.iter().enumerate() {
            let prev = before.get(i).copied().unwrap_or(0.0) as f64;
            l.push(((*a as f64 - b * prev) / (1.0 - b)) as f32);
        }
    });
    Ok(handle)
}

/// [`gradprobe_runner`] を差し替え点へ入れるガード（`Drop` で外す）。
struct GradProbe;

impl GradProbe {
    fn new() -> Self {
        GRAD_LOG.with(|l| l.borrow_mut().clear());
        HOOKS_OVERRIDE.with(|h| {
            *h.borrow_mut() = Some(FitOnHooks {
                make_tape: std::rc::Rc::new(crate::tape_for),
                run_chain: gradprobe_runner,
            })
        });
        GradProbe
    }
}

impl Drop for GradProbe {
    fn drop(&mut self) {
        HOOKS_OVERRIDE.with(|h| *h.borrow_mut() = None);
    }
}

/// `fit_once` の失敗。デバイス解決失敗（機材なし）だけを判定不能として区別する。
enum FitErr {
    /// `BackendError::DeviceUnavailable`（型で判別する。文字列の部分一致にしない）。
    Unavailable(String),
    Failed(String),
}

impl FitErr {
    fn from_autodiff(e: AutodiffError) -> Self {
        match e {
            AutodiffError::Backend(BackendError::DeviceUnavailable(m)) => FitErr::Unavailable(m),
            other => FitErr::Failed(format!("{other:?}")),
        }
    }
}

/// `device = Some` なら `fit_on_with_callbacks`、`None` なら CPU の `fit`。同じシード・同じ callback。
///
/// `probe_grads` が真で `device = Some`・CE × Adam／AdamW のとき、各 step の更新前の勾配を復元して `Out.grads` へ入れる。
fn fit_once(
    device: Option<Device>,
    cfg: &Cfg,
    fx: &Fx,
    epochs: usize,
    probe_grads: bool,
) -> Result<Out, FitErr> {
    let probe = (probe_grads && device.is_some() && cfg.ce && is_adam_family(&cfg.opt))
        .then(GradProbe::new);
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    crate::manual_seed(SEED);
    let tmp = TmpDir::new();
    let path = tmp.path("ckpt.safetensors");
    let mut cbs: Vec<Callback> = Vec::new();
    if cfg.step_lr {
        cbs.push(Callback::LrSchedule(LrSchedule::per_epoch(
            StepLr::new(0.1, 1, 0.5).expect("StepLr"),
        )));
    }
    if cfg.restore {
        // 値の大きな min_delta で最初の epoch だけが改善になる（最良 epoch 0・patience 2 で epoch 2 に停止）。
        cbs.push(Callback::EarlyStopping(
            EarlyStopping::new(ES_PATIENCE)
                .monitor(Monitor::Loss)
                .min_delta(ES_MIN_DELTA)
                .expect("min_delta")
                .restore_best_weights(true),
        ));
    }
    let ckpt_at = (cfg.checkpoint && cfg.validation).then(|| {
        cbs.push(Callback::ModelCheckpoint(
            ModelCheckpoint::new().to_file(&path),
        ));
        cbs.len() - 1
    });
    let metrics: Vec<Metrics> = if cfg.metrics {
        vec![Metrics::Accuracy]
    } else {
        vec![]
    };
    let fc = FitConfig::new(epochs, 4)
        .shuffle(cfg.shuffle)
        .drop_last(cfg.drop_last);
    let mut model;
    let res = if cfg.ce {
        model = compiled(mk_model(cfg.act, 3), cfg.opt, Loss::CrossEntropy);
        let v = cfg.validation.then_some((&fx.xv, &fx.yv_i));
        match device {
            Some(d) => model.fit_on_with_callbacks(d, &fx.x, &fx.y_i, fc, v, &mut cbs, &metrics),
            None => model.fit_with_metrics(&fx.x, &fx.y_i, fc, v, &mut cbs, &metrics),
        }
    } else {
        model = compiled(mk_model(cfg.act, 2), cfg.opt, Loss::Mse);
        let v = cfg.validation.then_some((&fx.xv, &fx.yv_f));
        match device {
            Some(d) => model.fit_on_with_callbacks(d, &fx.x, &fx.y_f, fc, v, &mut cbs, &[]),
            None => model.fit_with_callbacks(&fx.x, &fx.y_f, fc, v, &mut cbs),
        }
    };
    let batches = TRAIN_BATCH_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let hist = res.map_err(FitErr::from_autodiff)?;
    let (ckpt_epoch, ckpt_state, ckpt_file) = match ckpt_at.map(|i| &cbs[i]) {
        Some(Callback::ModelCheckpoint(m)) => {
            // 保存済み（best_epoch あり）なのにファイルが読めないのは失敗（`.ok()` で捨てない）。
            let file = match m.best_epoch() {
                Some(_) => Some(
                    crate::interop::safetensors::load_safetensors_f32(&path).map_err(|e| {
                        FitErr::Failed(format!("チェックポイントの読込に失敗: {e:?}"))
                    })?,
                ),
                None => None,
            };
            (m.best_epoch(), m.best_state_dict().cloned(), file)
        }
        _ => (None, None, None),
    };
    let params: Vec<Tensor<f32>> = model.trainable_parameters().into_iter().cloned().collect();
    let predict = model.predict(&fx.xv).expect("predict");
    let stopped_epoch = hist.stopped_epoch;
    let grads = if probe.is_some() {
        GRAD_LOG.with(|l| l.borrow().clone())
    } else {
        Vec::new()
    };
    Ok(Out {
        grads,
        stopped_epoch,
        hist,
        batches,
        params,
        predict,
        ckpt_epoch,
        ckpt_state,
        ckpt_file,
    })
}

// ---------------------------------------------------------------- 同一デバイスの Tape 参照

struct RefRun {
    loss: Vec<f32>,
    val_loss: Vec<f32>,
    lr: Vec<f32>,
    val_metrics: Vec<MetricsResult>,
    batches: Vec<Vec<u32>>,
    epoch_params: Vec<Vec<Tensor<f32>>>,
    final_params: Vec<Tensor<f32>>,
    predict: Tensor<f32>,
    /// 各 step の更新前の勾配（CE × Adam／AdamW だけ。`param_grads_to_host` を平坦化して連結）。
    grads: Vec<f32>,
}

fn scalar(t: &Tensor<f32>) -> f32 {
    t.get(&[]).expect("scalar")
}

/// 1 バッチ分の損失 `Var` を作る（`fit` と同じ `FitTarget::loss_for`。参照経路の公開 API 組み立て）。
fn ref_loss<'t, T: FitTarget>(
    cfg: &Cfg,
    tape: &'t crate::Tape,
    pred: &crate::Var<'t>,
    y: &Tensor<T>,
) -> crate::Var<'t> {
    let loss = if cfg.ce {
        Loss::CrossEntropy
    } else {
        Loss::Mse
    };
    T::loss_for(loss, tape, pred, y).expect("loss_for")
}

/// 参照の検証: 現在の重み（学習 store は読み取り専用。D2H は同期専用）から評価用モデルを作り、
/// 同じデバイスに別 store を置いて `forward_resident` → 損失を求める。`forward_from_flat_leaves` は
/// `sequential` モジュールの private で、`predict_resident` はデバイスチェーンを優先して独立した Tape 参照に
/// ならないため、この組み方にする（§17）。
fn ref_eval<T: FitTarget>(
    device: Device,
    cfg: &Cfg,
    synced: &[Tensor<f32>],
    xv: &Tensor<f32>,
    yv: &Tensor<T>,
) -> (f32, Option<MetricsResult>) {
    let mut m = mk_model(cfg.act, if cfg.ce { 3 } else { 2 });
    m.apply_parameters(synced.to_vec()).expect("apply");
    let ds = (
        TensorDataset::new(xv.clone()).expect("ds"),
        TensorDataset::new(yv.clone()).expect("ds"),
    );
    let loader = DataLoader::new(ds, DataLoaderConfig::new(4)).expect("loader");
    let (mut wsum, mut count) = (0.0f64, 0usize);
    let mut acc: Option<ConfusionAccumulator> = None;
    for b in &loader {
        let (xb, yb) = b.expect("batch");
        let n = xb.shape()[0];
        let tape = crate::tape_for(device).expect("tape");
        let mut store = m.init_device_param_store(&tape).expect("store");
        let xvar = tape.var_no_grad(&xb);
        let pred = m.forward_resident(&tape, &xvar, &mut store).expect("fwd");
        let loss = ref_loss(cfg, &tape, &pred, &yb);
        wsum += scalar(&loss.to_tensor()) as f64 * n as f64;
        count += n;
        if cfg.metrics {
            let logits = pred.to_tensor().contiguous();
            let c = logits.shape()[1];
            let classes: Vec<i32> = logits
                .as_slice()
                .expect("slice")
                .chunks_exact(c)
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .fold(0usize, |bi, (j, v)| if *v > row[bi] { j } else { bi })
                        as i32
                })
                .collect();
            let pc = Tensor::new(classes, &[n]).expect("classes");
            let tgt = T::as_class_targets(&yb).expect("class targets");
            acc.get_or_insert_with(|| ConfusionAccumulator::new(c).expect("acc"))
                .observe(&pc, tgt)
                .expect("observe");
        }
    }
    let metrics = acc.map(|a| a.finish(&[Metrics::Accuracy]).expect("finish"));
    ((wsum / count as f64) as f32, metrics)
}

/// 同一デバイスの Tape 参照の学習。`Err(reason)` は `DeviceUnavailable`（デバイスを解決できない。判定不能）だけ。
fn tape_reference<T: FitTarget>(
    device: Device,
    cfg: &Cfg,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    xv: &Tensor<f32>,
    yv: &Tensor<T>,
    epochs: usize,
) -> Result<RefRun, String> {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = None);
    crate::manual_seed(SEED);
    let init_tape = match crate::tape_for(device) {
        Ok(t) => t,
        Err(BackendError::DeviceUnavailable(m)) => return Err(m),
        Err(e) => panic!("tape_for が機材不足以外で失敗: {e:?}"),
    };
    let out = if cfg.ce { 3 } else { 2 };
    let model = mk_model(cfg.act, out);
    let mut store = model
        .init_device_param_store(&init_tape)
        .expect("init_device_param_store（利用可能なデバイスの初期化失敗は fail）");
    drop(init_tape);
    let ds = (
        TensorDataset::new(x.clone()).expect("ds"),
        TensorDataset::new(y.clone()).expect("ds"),
    );
    let loader = DataLoader::new(
        ds,
        DataLoaderConfig::new(4)
            .shuffle(cfg.shuffle)
            .drop_last(cfg.drop_last),
    )
    .expect("loader");
    let sched = StepLr::new(0.1, 1, 0.5).expect("StepLr");
    let mut run = RefRun {
        loss: vec![],
        val_loss: vec![],
        lr: vec![],
        val_metrics: vec![],
        batches: vec![],
        epoch_params: vec![],
        final_params: vec![],
        predict: Tensor::new(vec![0.0], &[1]).expect("t"),
        grads: vec![],
    };
    for e in 0..epochs {
        // 各 epoch の開始時の学習率を、その epoch のすべての step へ渡す（§4 学習率）。
        let lr = if cfg.step_lr {
            sched.lr_at(e)
        } else {
            opt_lr(&cfg.opt)
        };
        run.lr.push(lr);
        let (mut wsum, mut count) = (0.0f64, 0usize);
        for b in loader.iter() {
            let (xb, yb) = b.expect("batch");
            run.batches.push(
                xb.contiguous()
                    .as_slice()
                    .expect("slice")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            );
            let n = xb.shape()[0];
            let tape = crate::tape_for(device).expect("tape");
            let xvar = tape.var_no_grad(&xb);
            let pred = model
                .forward_resident(&tape, &xvar, &mut store)
                .expect("forward_resident");
            let loss = ref_loss(cfg, &tape, &pred, &yb);
            wsum += scalar(&loss.to_tensor()) as f64 * n as f64;
            count += n;
            let grads = tape
                .backward_device_param_store(&loss, &store)
                .expect("backward");
            if cfg.ce && is_adam_family(&cfg.opt) {
                // 更新前の勾配（step の前に読む。決定 11）。
                let g = tape
                    .param_grads_to_host(&store, &grads)
                    .expect("param_grads_to_host");
                run.grads.extend(flat_all(&g));
            }
            match cfg.opt {
                Optimizer::Sgd(mut c) => {
                    c.lr = lr;
                    tape.step_device_param_store(&mut store, &grads, &c)
                }
                Optimizer::Adam(mut c) => {
                    c.lr = lr;
                    tape.step_device_param_store_adam(&mut store, &grads, &c)
                }
                Optimizer::AdamW(mut c) => {
                    c.lr = lr;
                    tape.step_device_param_store_adamw(&mut store, &grads, &c)
                }
                _ => panic!("本テストが使わない optimizer"),
            }
            .expect("step");
        }
        run.loss.push((wsum / count as f64) as f32);
        let t = crate::tape_for(device).expect("tape");
        let synced = t
            .sync_device_param_store_to_host(&store)
            .expect("sync_to_host");
        if cfg.validation {
            let (l, m) = ref_eval(device, cfg, &synced, xv, yv);
            run.val_loss.push(l);
            if let Some(m) = m {
                run.val_metrics.push(m);
            }
        }
        run.epoch_params.push(synced);
    }
    run.final_params = run.epoch_params.last().cloned().unwrap_or_default();
    let mut fin = mk_model(cfg.act, out);
    fin.apply_parameters(run.final_params.clone())
        .expect("apply");
    run.predict = fin.predict(xv).expect("predict");
    Ok(run)
}

/// 参照の `ModelCheckpoint`（監視 `ValLoss`・Min・`save_best_only`）の最良 epoch。実装と同じ f32 の比較式。
fn ref_best_epoch(val_loss: &[f32]) -> Option<usize> {
    let mut best = f32::INFINITY;
    let mut at = None;
    for (e, v) in val_loss.iter().enumerate() {
        if *v < best {
            best = *v;
            at = Some(e);
        }
    }
    at
}

fn undetermined(device: Device, reason: &str) {
    println!(
        "FIT_ON_PARITY device={device:?} verdict=undetermined reason=device-unavailable: {reason}"
    );
}

/// 検証行ごとの予測クラス（argmax。同値は先頭）。サンプル単位の比較用（§10 (iii)）。
fn pred_classes(t: &Tensor<f32>) -> Vec<i32> {
    let t = t.contiguous();
    let c = *t.shape().last().expect("shape");
    t.as_slice()
        .expect("slice")
        .chunks_exact(c)
        .map(|row| {
            row.iter()
                .enumerate()
                .fold(0usize, |bi, (j, v)| if *v > row[bi] { j } else { bi }) as i32
        })
        .collect()
}

/// 指定パラメータを載せたモデルの `predict`（参照側の復元後・保存 epoch の重みの予測）。
fn predict_from(cfg: &Cfg, params: &[Tensor<f32>], xv: &Tensor<f32>) -> Tensor<f32> {
    let mut m = mk_model(cfg.act, if cfg.ce { 3 } else { 2 });
    m.apply_parameters(params.to_vec()).expect("apply");
    m.predict(xv).expect("predict")
}

/// 同一デバイスの Tape 参照との比較。
fn run_tape_parity(device: Device, cases: &[Cfg], epochs: usize) {
    let _g = rng_lock();
    let _d = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let fx = fixture();
    let dname = format!("{device:?}");
    for cfg in cases {
        let judge = judge_for(device, cfg);
        // 両経路が `manual_seed(SEED)` から処理した学習バッチ列が一致したときだけ比べる（他テストの RNG 消費で
        // ずれうる。数値の不一致では撮り直さない）。一致しないまま上限に達したら比較できていないので失敗にする。
        let mut pair = None;
        for _ in 0..16 {
            let dev = match fit_once(Some(device), cfg, &fx, epochs, true) {
                Ok(o) => o,
                Err(FitErr::Unavailable(e)) => {
                    undetermined(device, &e);
                    return;
                }
                Err(FitErr::Failed(e)) => panic!("{}: fit_on が Err: {e}", cfg.label),
            };
            let r = if cfg.ce {
                tape_reference(device, cfg, &fx.x, &fx.y_i, &fx.xv, &fx.yv_i, epochs)
            } else {
                tape_reference(device, cfg, &fx.x, &fx.y_f, &fx.xv, &fx.yv_f, epochs)
            };
            let r = match r {
                Ok(r) => r,
                Err(e) => {
                    undetermined(device, &e);
                    return;
                }
            };
            if dev.batches == r.batches {
                pair = Some((dev, r));
                break;
            }
        }
        let Some((dev, r)) = pair else {
            panic!(
                "{}: 16 回撮り直しても学習バッチ列が Tape 参照と一致せず比較できなかった（成功にしない）",
                cfg.label
            );
        };
        let mut rec = Rec::new(cfg.label, &dname);
        // `m`: 更新後のパラメータ（とそれに由来する量）の扱い。`LossGrad` は観測だけ（決定 11）。
        // `m_loss`: loss（と勾配）の扱い。`LossGrad` でも REQ-2 で合否に使う。
        let (m, m_loss) = match judge {
            Judge::Bits => (Mode::Bits, Mode::Bits),
            Judge::Req2 => (Mode::Req2, Mode::Req2),
            Judge::LossGrad => (Mode::Observe, Mode::Req2),
        };
        let best = ref_best_epoch(&r.val_loss);
        // restore 付きなら最終パラメータは最良 epoch（0。min_delta 大で最初の epoch だけが改善）の重み。
        let (want_params, want_predict) = if cfg.restore {
            (
                r.epoch_params[0].clone(),
                predict_from(cfg, &r.epoch_params[0], &fx.xv),
            )
        } else {
            (r.final_params.clone(), r.predict.clone())
        };
        rec.cmp("loss", m_loss, &dev.hist.loss, &r.loss);
        if cfg.ce && is_adam_family(&cfg.opt) {
            // 更新前の勾配（各 step）。fit_on 側は 1 次モーメントの差分から復元した値（決定 11）。
            rec.cmp("grad_pre_update", Mode::Req2, &dev.grads, &r.grads);
        }
        if cfg.validation {
            rec.cmp("val_loss", m, &dev.hist.val_loss, &r.val_loss);
        }
        rec.cmp(
            "final_params",
            m,
            &flat_all(&dev.params),
            &flat_all(&want_params),
        );
        rec.cmp("predict", m, &flat(&dev.predict), &flat(&want_predict));
        if cfg.ce {
            // サンプル単位の予測クラス（Accuracy に集約すると入れ替わりを見逃す。§10 (iii)）。
            // Bits では logits が bit 一致するため無条件に一致する。Req2 は前提（logits の REQ-2 合格と首位の
            // 分離）を確かめた入力でだけ完全一致を要求し、LossGrad は更新後の量なので記録に留める。
            let (dc, wc) = (pred_classes(&dev.predict), pred_classes(&want_predict));
            let decidable = match judge {
                Judge::Bits => true,
                Judge::Req2 => classes_decidable(&dev.predict, &want_predict),
                Judge::LossGrad => false,
            };
            if decidable {
                rec.exact("predict_classes", &dc, &wc);
            } else {
                rec.record("predict_classes", &dc, &wc);
            }
        }
        // 離散結果: 学習率の列・History の長さは常に完全一致。
        rec.exact("lr", &dev.hist.lr, &r.lr);
        rec.exact("history_len", &dev.hist.loss.len(), &r.loss.len());
        // 停止 epoch は、EarlyStopping の判断が f32 の全角点で変わらないと確認した入力でだけ完全一致を要求する。
        let want_stop = cfg
            .restore
            .then(|| es_stop(&r.loss, ES_PATIENCE, ES_MIN_DELTA))
            .flatten();
        if judge == Judge::Bits || stopped_epoch_decidable(cfg, &dev.hist.loss, &r.loss) {
            rec.exact("stopped_epoch", &dev.stopped_epoch, &want_stop);
        } else {
            rec.record("stopped_epoch", &dev.stopped_epoch, &want_stop);
        }
        if cfg.metrics {
            if judge == Judge::Bits {
                rec.exact("val_metrics", &dev.hist.val_metrics, &r.val_metrics);
            } else {
                rec.record("val_metrics", &dev.hist.val_metrics, &r.val_metrics);
            }
            // 監視値の欠落（None）を詰めずに epoch ごとに必須にし、REQ-2 で比べる。
            let acc = |ms: &[MetricsResult]| -> Vec<f32> {
                ms.iter().map(|m| m.accuracy.unwrap_or(f32::NAN)).collect()
            };
            rec.exact("val_accuracy_len", &dev.hist.val_metrics.len(), &epochs);
            rec.cmp(
                "val_accuracy",
                m,
                &acc(&dev.hist.val_metrics),
                &acc(&r.val_metrics),
            );
        }
        if cfg.checkpoint && cfg.validation {
            // 保存されたこと自体を必須にする（保存物なしを成功にしない）。
            rec.exact("ckpt_saved", &dev.ckpt_epoch.is_some(), &best.is_some());
            if judge == Judge::Bits {
                rec.exact("ckpt_best_epoch", &dev.ckpt_epoch, &best);
            } else {
                rec.record("ckpt_best_epoch", &dev.ckpt_epoch, &best);
            }
            // 実際に保存した epoch の参照の重みと、保存重み（メモリ内・ファイルの読み戻し）を比べる
            // （参照の最良 epoch と保存 epoch が分かれても保存物の比較は飛ばさない。§10 (ii)(a)・§13 P2-8）。
            if let Some(e) = dev.ckpt_epoch {
                let state = dev.ckpt_state.as_ref().expect("保存重み（メモリ内）が無い");
                let file = dev
                    .ckpt_file
                    .as_ref()
                    .expect("保存ファイルの読込結果が無い");
                let saved_ref = r
                    .epoch_params
                    .get(e)
                    .unwrap_or_else(|| panic!("{}: 保存 epoch {e} の参照が無い", cfg.label));
                let mut rm = mk_model(cfg.act, if cfg.ce { 3 } else { 2 });
                rm.apply_parameters(saved_ref.clone()).expect("apply");
                let want_sd = rm.state_dict();
                // キー集合・形状を先に確かめる（値の平坦化比較へ取り違えを持ち込まない）。
                rec.exact("ckpt_state_layout", &sd_layout(state), &sd_layout(&want_sd));
                rec.exact("ckpt_file_layout", &sd_layout(file), &sd_layout(&want_sd));
                let want = flat_sd(&want_sd);
                rec.cmp("ckpt_state", m, &flat_sd(state), &want);
                rec.cmp("ckpt_file", m, &flat_sd(file), &want);
                rec.exact("ckpt_memory_eq_file", &sd_bits(state), &sd_bits(file));
            }
        }
        rec.finish();
    }
}

// ---------------------------------------------------------------- CPU の `fit` との比較

/// CPU の `fit` との比較（REQ-2）。`epochs` が短い学習なら合否に使い、長い学習は観測だけ（§13 判断 4）。
fn run_cpu_fit_parity(device: Device, cases: &[Cfg], epochs: usize, observe_only: bool) {
    let _g = rng_lock();
    let _d = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let fx = fixture();
    let dname = format!("{device:?}");
    for cfg in cases {
        let mut pair = None;
        for _ in 0..16 {
            let host = match fit_once(None, cfg, &fx, epochs, false) {
                Ok(o) => o,
                Err(FitErr::Unavailable(e) | FitErr::Failed(e)) => {
                    panic!("{}: fit: {e}", cfg.label)
                }
            };
            let dev = match fit_once(Some(device), cfg, &fx, epochs, false) {
                Ok(o) => o,
                Err(FitErr::Unavailable(e)) => {
                    undetermined(device, &e);
                    return;
                }
                Err(FitErr::Failed(e)) => panic!("{}: fit_on が Err: {e}", cfg.label),
            };
            if host.batches == dev.batches {
                pair = Some((host, dev));
                break;
            }
        }
        let Some((host, dev)) = pair else {
            panic!(
                "{}: 16 回撮り直しても学習バッチ列が CPU の fit と一致せず比較できなかった（成功にしない）",
                cfg.label
            );
        };
        let mode = if observe_only {
            Mode::Observe
        } else {
            Mode::Req2
        };
        let mut rec =
            Rec::new(&format!("{}/cpu-fit/e{epochs}", cfg.label), &dname).observing(observe_only);
        rec.cmp("loss", mode, &dev.hist.loss, &host.hist.loss);
        if cfg.validation {
            // 持ち越し 3: 短い学習で監視値（val_loss）が REQ-2 不合格なら失敗にする。
            rec.cmp("val_loss", mode, &dev.hist.val_loss, &host.hist.val_loss);
        }
        rec.cmp(
            "final_params",
            mode,
            &flat_all(&dev.params),
            &flat_all(&host.params),
        );
        rec.cmp("predict", mode, &flat(&dev.predict), &flat(&host.predict));
        if cfg.ce {
            // §10 (iii): logits が REQ-2 合格かつ両側の首位クラスが許容区間で他候補と分離した入力でだけ
            // 完全一致を要求する。成り立たない入力は記録に留める。
            let (dc, hc) = (pred_classes(&dev.predict), pred_classes(&host.predict));
            if classes_decidable(&dev.predict, &host.predict) {
                rec.exact("predict_classes", &dc, &hc);
            } else {
                rec.record("predict_classes", &dc, &hc);
            }
        }
        rec.exact("lr", &dev.hist.lr, &host.hist.lr);
        rec.exact("history_len", &dev.hist.loss.len(), &host.hist.loss.len());
        // 停止 epoch は、EarlyStopping の判断が f32 の全角点で変わらないと確認できた入力でだけ完全一致を要求する。
        if stopped_epoch_decidable(cfg, &dev.hist.loss, &host.hist.loss) {
            rec.exact("stopped_epoch", &dev.stopped_epoch, &host.stopped_epoch);
        } else {
            rec.record("stopped_epoch", &dev.stopped_epoch, &host.stopped_epoch);
        }
        if cfg.metrics {
            // `Monitor::ValMetric` の監視値に当たる正解率。欠落（None）を詰めず epoch ごとに必須にし、
            // 件数だけ必須にする（§10・§13 P2-7）。
            let acc = |h: &History| -> Vec<f32> {
                h.val_metrics
                    .iter()
                    .map(|m| m.accuracy.unwrap_or(f32::NAN))
                    .collect()
            };
            rec.exact(
                "val_accuracy_len",
                &dev.hist.val_metrics.len(),
                &host.hist.val_metrics.len(),
            );
            // 正解率は離散値（k / N）で、epoch ごとのサンプル別 logits を持たないため合否に使わず記録する
            // （最終 `predict` の分類は上の前提つきの完全一致で見る。§10 (iii)）。
            rec.cmp(
                "val_accuracy",
                Mode::Observe,
                &acc(&dev.hist),
                &acc(&host.hist),
            );
            // 最終 epoch は最終 `predict` と同じ重みで評価されるため（restore なしのとき）、その logits が §10 (iii) の
            // 前提を満たす入力に限り、最終 epoch の正解率の完全一致を要求する。
            if !cfg.restore && !observe_only && classes_decidable(&dev.predict, &host.predict) {
                let last = |h: &History| h.val_metrics.last().map(|m| m.accuracy.map(f32::to_bits));
                rec.exact("val_accuracy_last", &last(&dev.hist), &last(&host.hist));
            }
            rec.record("val_metrics", &dev.hist.val_metrics, &host.hist.val_metrics);
        }
        if cfg.checkpoint && cfg.validation {
            // 持ち越し 2: 保存 epoch が CPU と一致した入力だけ保存重みの数値を合否に使う。分かれた入力は
            // 重みの一致を要求せず、保存 epoch・最良値の差を記録するだけにする。
            rec.exact(
                "ckpt_saved",
                &dev.ckpt_epoch.is_some(),
                &host.ckpt_epoch.is_some(),
            );
            rec.record("ckpt_best_epoch", &dev.ckpt_epoch, &host.ckpt_epoch);
            if dev.ckpt_epoch.is_some() && dev.ckpt_epoch == host.ckpt_epoch {
                let d = dev.ckpt_state.as_ref().expect("保存重み（メモリ内）が無い");
                let f = dev
                    .ckpt_file
                    .as_ref()
                    .expect("保存ファイルの読込結果が無い");
                let h = host.ckpt_state.as_ref().expect("CPU 側の保存重みが無い");
                // キー集合・形状を先に確かめてから値を比べる。
                rec.exact("ckpt_state_layout", &sd_layout(d), &sd_layout(h));
                rec.exact("ckpt_file_layout", &sd_layout(f), &sd_layout(h));
                rec.cmp("ckpt_state", mode, &flat_sd(d), &flat_sd(h));
                rec.cmp("ckpt_file", mode, &flat_sd(f), &flat_sd(h));
            } else {
                println!(
                    "FIT_ON_PARITY case={}/cpu-fit/e{epochs} device={dname} quantity=ckpt_state \
                     judge=none verdict=skipped reason=best-epoch-differs",
                    cfg.label
                );
            }
        }
        rec.finish();
    }
}
// ---------------------------------------------------------------- テスト（CPU。CI で実行）

#[test]
fn cpu_fit_on_matches_same_device_tape_reference_bit_exact() {
    let mut cases = relu_cases();
    cases.extend(act_cases());
    run_tape_parity(Device::Cpu, &cases, 3);
}

#[test]
fn cpu_fit_on_matches_cpu_fit_within_req2_composite_short_run() {
    let mut cases = relu_cases();
    cases.extend(act_cases());
    run_cpu_fit_parity(Device::Cpu, &cases, 3, false);
}

/// 長い学習（30 epoch）は観測だけ（合否に使わない）。`Ok` で完了することだけを assert する。
/// 決定記録 §13 判断 4: 長い学習の外れは合否に使わず、判定は緩めていない。
#[test]
fn cpu_long_run_observation() {
    run_cpu_fit_parity(Device::Cpu, &relu_cases()[..1], 30, true);
}

// ---------------------------------------------------------------- 実機テスト（#[ignore]）

// 実機テストは `#[ignore]`。理由は ignore 文字列として cargo の出力に出る。
mod cuda {
    use super::*;

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_same_device_tape_reference() {
        let mut cases = relu_cases();
        cases.extend(act_cases());
        run_tape_parity(Device::Cuda(0), &cases, 3);
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_cpu_fit_short_run() {
        let mut cases = relu_cases();
        cases.extend(act_cases());
        run_cpu_fit_parity(Device::Cuda(0), &cases, 3, false);
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn long_run_observation() {
        run_cpu_fit_parity(Device::Cuda(0), &relu_cases()[..1], 30, true);
    }
}

// `Device::Metal` は macOS 限定の variant（`tensor-core::device`）のため Linux では Metal のテストを持たない。
// E1 が Metal の Sigmoid・Tanh・GELU を拒否するため ReLU の構成だけ。
#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_same_device_tape_reference() {
        let cases = relu_cases();
        run_tape_parity(Device::Metal, &cases, 3);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_cpu_fit_short_run() {
        let cases = relu_cases();
        run_cpu_fit_parity(Device::Metal, &cases, 3, false);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn long_run_observation() {
        run_cpu_fit_parity(Device::Metal, &relu_cases()[..1], 30, true);
    }
}
