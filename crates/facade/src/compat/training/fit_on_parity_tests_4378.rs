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
//!   構成（[`REQ2_MEASURED`] に（機材キー, 構成名）の組で列挙）だけを、決定記録 §13 判断 2 に従って [`Judge::Req2`] で緩める
//!   （判定式・tolerance・baseline は変えない。REQ-2 統一複合判定は `composite_close_f32` をそのまま使い、
//!   同じ NaN・同符号の無限大でも合格にしない）。記録の無い構成は GPU でも [`Judge::Bits`] を既定にする。
//!   [`REQ2_MEASURED`] は実測した機材の構成だけを持つ: RTX 3060（sm_86）の d・h・e2、GB10（sm_121）の d・h・e2、
//!   Apple M4（Mac mini）の d・h（c・e3 は上の `LossGrad`。実測値は決定記録 §17）。キーは機材（CUDA は
//!   compute capability まで、Metal は `MTLDevice.name`）を識別するため、測っていない機材（M4 Max 等）は
//!   `Bits` のまま。
//! - CE × Adam／AdamW（c・e3）は機材によらず [`Judge::LossGrad`]（決定記録 §13 追加の決定 11。条件〈Mac mini の
//!   全構成の実測〉は §17 の #4367 の節で満たし済み）。合否は**全 step の loss と、各 step で更新に使った勾配**の
//!   REQ-2 統一複合判定（`fit_on` 側はチェーンの optimizer 段が読んだ勾配ワークスペース〈`cfg(test)` の
//!   `TRAIN_STEP_GRAD_LOG`〉、Tape 参照側は `step_device_param_store_adam*` へ渡す `Gradients` を更新の直前に
//!   `param_grads_to_host` で読んだもの）。更新後のパラメータと、それに由来する量（final_params・ckpt の重み・
//!   val_logits・val_loss・predict）は観測で、bit 不一致件数・最大の絶対誤差・相対誤差・REQ-2 外れ件数を
//!   出力するだけ（合否に使わない）。CUDA の CE × Adam／AdamW の実測は RTX 3060 だけで、GB10 は未実測。
//! - 離散結果（予測クラス・`stopped_epoch`）は、§10 (iii) の前提条件（対象 logits／監視値が REQ-2 に合格し、
//!   首位クラスの許容区間が他候補と分離している／`EarlyStopping` の判断が f32 の全角点で変わらない）が成り立つ
//!   入力でだけ完全一致を要求し、成り立たない入力は記録に留める。
//! - 比較できなかった入力（バッチ列の不一致・保存物の欠落・検証バッチ件数の不一致）は成功にしない。判定不能に
//!   してよいのは、学習の前の事前検出（[`device_unavailable`]）で機材の不在（CUDA ドライバ・デバイスの検出失敗）
//!   を確かめたときだけ。存在を確かめた後の初期化（`tape_for`）・学習・検証のエラーは、`select` が `CudaUnavailable`
//!   へ畳む型であってもテスト失敗にする。
//! - 各 epoch の検証は、**実際の検証バッチの logits・予測クラス**（テスト専用の `VAL_BATCH_LOG`。`fit_on` 側は
//!   autodiff の観測入口 `evaluate_device_chain_loss_observed` が同じ forward の logits を返す）を両経路から取り、
//!   logits を `Mode` で、予測クラスを前提（§10 (iii)。logits の REQ-2 合格と首位クラスの分離）が成り立つ
//!   バッチでだけ完全一致にする。Accuracy は有限値と件数を全 epoch で必須にし、一致は**その epoch の全検証
//!   バッチで前提が成り立つ epoch**だけ要求する（成り立たない epoch は記録のみ）。
//! - 保存 epoch（`ModelCheckpoint`）・停止 epoch（`EarlyStopping`）は、監視値の REQ-2 許容区間（f32 へ外向きに
//!   丸めた端点）の角点すべてで、epoch ごとの改善判定の列と最終結果が変わらない入力でだけ完全一致を要求する
//!   （§10 (iii)）。保存が必須の構成では、比較の前に保存 epoch・メモリ内の重み・読み戻したファイルの存在を確かめる。
//!   実際の `ModelCheckpoint` が epoch ごとに保存したかの列も、`ModelCheckpoint` の直後に置いた Lambda callback が
//!   チェックポイントファイルの更新から観測し、判断が安定した入力では参照（またはCPU の `fit`）の列と一致させる。
//! - 同一デバイス比較は epoch 加重平均だけでなく**step ごとの loss** も比べる（平均に隠れる不一致を見逃さない）。
//! - CPU の `fit` との比較: REQ-2 統一複合判定。短い学習の `val_loss` が不合格なら失敗にする
//!   （#4361 持ち越し 3）。離散結果（`best_epoch`・`val_metrics`）は数値が合格した入力で記録し、
//!   CPU との停止 epoch・保存 epoch が分かれた入力では保存重みの一致を要求しない（持ち越し 2）。
//!   長い学習は合否に使わず、離散結果を含めすべて観測として記録する（§13 判断 4）。
//! - すべての比較は量ごとに `FIT_ON_PARITY ...` の 1 行を出力する（実機実測 #4392・#4394・#4395 で集計する）。
//!
//! # イシュー #4393 の追記（MLP の合否基準の事前登録）
//! - 各 `FIT_ON_PARITY` 行に `class=ii|iii|pre`（浮動小数点値・離散結果・前提。[`quantity_class`]）を出す。
//!   合否のゲートは変えない。合否基準は `docs/perf/logs/gpu-fit-parity-4392/RULE-mlp-4393.txt`。
//! - 実機テストは冒頭で既定設定（`FANDHE_AI_CUDA_GRAPH_TRAIN` 未設定・`Fp32Strict`）を fail-closed で確かめる。
//! - Metal は `fit_on_transfer_counts_are_recorded` が `fit_on_with_callbacks` 1 回の転送・待ち回数を `FIT_ON_TRANSFER`
//!   行で記録する（記録専用。CUDA は backend-cuda の `fit_on_transfer_diag_tests_4393` が呼び出し列の再現で数える）。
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
use super::fit_on_loop::{
    TRAIN_BATCH_LOG, TRAIN_STEP_GRAD_LOG, TRAIN_STEP_LOSS_LOG, VAL_BATCH_LOG, ValBatchRecord,
};
use super::fit_on_loop_tests_4376::{TmpDir, compiled, data, labels, rng_lock};
use super::*;
use crate::compat::callbacks::{CALLBACK_OBSERVED, ObservedKind, ObservedValue};
use crate::compat::callbacks::{
    EarlyStopping, LambdaCallback, LrSchedule, ModelCheckpoint, Monitor, MonitorMode,
};
use crate::optim::{AdamConfig, AdamWConfig, LrScheduler, SgdConfig, StepLr};
use fandhe_ai_tensor_core::tolerance::{ABSOLUTE_RESCUE_THRESHOLD, composite_close_f32};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;

/// 実機（GPU）を使うテストの直列化。グローバル RNG は `rng_lock()` が別に直列化する。
///
/// 両方を取るときの順番は **`DEVICE_LOCK` → `rng_lock()`** の 1 つに固定する（#4649。逆順が混在すると
/// 並列実行で ABBA デッドロックする）。`on_metal` 系のラッパーは DEVICE を持ったまま、自分で rng を取る
/// 共有本体を呼ぶため、std の `Mutex` が再入できない以上 rng を外側にはできない。rng を持ったまま
/// DEVICE を取らないこと、同一スレッドで同じロックを二重に取らない（ラッパーと本体の両方で取らない）こと。
pub(super) static DEVICE_LOCK: Mutex<()> = Mutex::new(());

const SEED: u64 = 20261126;

// ---------------------------------------------------------------- 判定

/// 構成ごとの判定方式（表 B。デバイスと構成から [`judge_for`] が固定する）。
#[derive(Clone, Copy, Debug, PartialEq)]
enum Judge {
    /// bit 一致（NaN はクラス一致。`+0.0`／`-0.0` は区別）。
    Bits,
    /// 同一デバイスの Tape 参照と REQ-2 統一複合判定（bit 一致が成り立たない構成。§13 判断 2）。
    Req2,
    /// CE × Adam／AdamW 専用（決定記録 §13 追加の決定 11）。合否は**各 step の loss と更新に使った勾配**の
    /// REQ-2 統一複合判定で決め、更新後のパラメータとそれに由来する量（final_params・ckpt の重み・
    /// val_logits・val_loss・predict など）は観測として出力するだけで合否に使わない
    /// （[`Judge::modes`]）。SGD・MSE の構成には使えない（[`Judge::modes`] が panic）。
    LossGrad,
}

/// 構成が CE × Adam／AdamW か（`Judge::LossGrad` の対象。決定 11）。
fn is_ce_adam(cfg: &Cfg) -> bool {
    cfg.ce && matches!(cfg.opt, Optimizer::Adam(_) | Optimizer::AdamW(_))
}

impl Judge {
    /// 量の種類ごとの `Mode`（`(更新後のパラメータ由来の量, loss・勾配)`）。`LossGrad` は前者が
    /// `Observe`・後者が `Req2`。`LossGrad` を CE × Adam／AdamW 以外へ使うのは誤用で panic にする
    /// （#4368 の `compare_ce_chain_with_tape` と同じ。緩和を決定 11 の範囲に閉じる）。
    fn modes(self, cfg: &Cfg) -> (Mode, Mode) {
        match self {
            Judge::Bits => (Mode::Bits, Mode::Bits),
            Judge::Req2 => (Mode::Req2, Mode::Req2),
            Judge::LossGrad => {
                assert!(
                    is_ce_adam(cfg),
                    "{}: Judge::LossGrad は CE × Adam／AdamW 専用（SGD・MSE の判定は変えない）",
                    cfg.label
                );
                (Mode::Observe, Mode::Req2)
            }
        }
    }
}

/// 量の分類（#4393。`docs/perf/logs/gpu-fit-parity-4392/RULE-mlp-4393.txt` の判定表と同じ）。
/// 決定記録 §10 の (ii) 浮動小数点値・(iii) 離散結果・前提を `FIT_ON_PARITY` 行の `class=` 欄へ出す。
/// 出力と文書のための欄で、合否のゲートは変えない。`kind` は比較の入口（`cmp`／`exact`／`record`／`require`）。
/// `cmp`（値の比較）は常に (ii)、`require` は常に前提、`exact`／`record` は離散結果（(iii)）を既定とし、
/// 比較できることの確認（形状・配置・長さ・履歴との同一性・保存の有無）に当たる名前だけ前提へ振る。
fn quantity_class(quantity: &str, kind: &str) -> &'static str {
    match kind {
        "cmp" => "ii",
        "require" => "pre",
        _ => {
            let pre = quantity.ends_with("_layout")
                || quantity.ends_with("_shape")
                || quantity.contains("_is_history")
                || quantity.contains("_len_")
                || matches!(
                    quantity,
                    "history_len" | "ckpt_saved" | "ckpt_memory_eq_file"
                );
            if pre { "pre" } else { "iii" }
        }
    }
}

/// 量ごとの合否の扱い。
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Mode {
    Bits,
    Req2,
    /// 記録だけ（合否に使わない）。
    Observe,
}

/// 比較結果の集約。全量を出力してから `finish` でまとめて判定する。
pub(super) struct Rec {
    case: String,
    device: String,
    failures: Vec<String>,
    /// 長い学習の観測用。`exact` も合否に使わず出力だけにする（§13 判断 4）。
    observe: bool,
}

impl Rec {
    pub(super) fn new(case: &str, device: &str) -> Self {
        Rec {
            case: case.to_string(),
            device: device.to_string(),
            failures: Vec::new(),
            observe: false,
        }
    }

    pub(super) fn observing(mut self, observe: bool) -> Self {
        self.observe = observe;
        self
    }

    /// 2 本の f32 列を比べて 1 行出力し、合否を集約する。
    pub(super) fn cmp(&mut self, quantity: &str, mode: Mode, a: &[f32], b: &[f32]) {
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
        // 記録だけの量（`Mode::Observe`）と観測モードの Rec は、長さの不一致も含めて合否に使わない
        // （`exact`／`require` と同じ。§13 判断 4）。
        let record_only = mode == Mode::Observe || self.observe;
        let pass = record_only
            || (len_ok
                && match mode {
                    Mode::Bits => bit_mismatch == 0,
                    Mode::Req2 => req2_fail == 0,
                    Mode::Observe => true,
                });
        let verdict = match (record_only, pass) {
            (true, _) => "observed",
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
             max_rel={max_rel:e} verdict={verdict}{} class={}",
            self.case,
            self.device,
            a.len(),
            if len_ok { "" } else { " (length-mismatch)" },
            quantity_class(quantity, "cmp")
        );
        if !pass {
            self.failures.push(format!("{} / {quantity}", self.case));
        }
    }

    /// 完全一致を要求する離散結果。
    pub(super) fn exact<T: PartialEq + std::fmt::Debug>(&mut self, quantity: &str, a: &T, b: &T) {
        let pass = a == b;
        let verdict = match (self.observe, pass) {
            (true, _) => "observed",
            (false, true) => "pass",
            (false, false) => "FAIL",
        };
        // 観測モードでも一致・不一致と（不一致時の）値を残す（合否には影響させない）。
        let detail = if pass {
            String::new()
        } else {
            format!(" left={a:?} right={b:?}")
        };
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge=exact verdict={verdict} \
             equal={pass}{detail} class={}",
            self.case,
            self.device,
            quantity_class(quantity, "exact"),
        );
        if !pass && !self.observe {
            self.failures
                .push(format!("{} / {quantity}: {a:?} != {b:?}", self.case));
        }
    }

    /// 成立が必須の事実（保存物の存在・検証値の有限性・件数など）。成立しなければ失敗にする
    /// （長い学習の観測では合否に使わず出力だけ）。
    pub(super) fn require(&mut self, quantity: &str, ok: bool) {
        let verdict = match (self.observe, ok) {
            (true, _) => "observed",
            (false, true) => "pass",
            (false, false) => "FAIL",
        };
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge=require verdict={verdict} \
             holds={ok} class={}",
            self.case,
            self.device,
            quantity_class(quantity, "require"),
        );
        if !ok && !self.observe {
            self.failures
                .push(format!("{} / {quantity}: 成立していない", self.case));
        }
    }

    /// 離散判断の比較の**唯一の入口**。完全一致を要求するのは、bit 一致構成（`bits`。bit 一致なら判断は
    /// 必ず一致する）か、§10 (iii) の前提（両経路の監視値が REQ-2 合格で、全角点で判断が変わらない等。
    /// `premise`）が成り立つときだけ。成り立たない入力は記録に留める。ゲートの書き方をここへ集め、
    /// 判断ごとに条件が食い違わないようにする（PR #4473 レビュー）。
    pub(super) fn judged<T: PartialEq + std::fmt::Debug>(
        &mut self,
        quantity: &str,
        bits: bool,
        premise: impl FnOnce() -> bool,
        a: &T,
        b: &T,
    ) {
        if bits || premise() {
            self.exact(quantity, a, b);
        } else {
            self.record(quantity, a, b);
        }
    }

    /// 離散結果の記録（合否に使わない。前提条件が成り立たない入力用）。
    pub(super) fn record<T: PartialEq + std::fmt::Debug>(&mut self, quantity: &str, a: &T, b: &T) {
        println!(
            "FIT_ON_PARITY case={} device={} quantity={quantity} judge=record verdict=recorded \
             equal={} left={a:?} right={b:?} class={}",
            self.case,
            self.device,
            a == b,
            quantity_class(quantity, "record")
        );
    }

    /// この構成の不合格を返す。全構成のログを出し切ってから `assert_no_failures` で失敗させる。
    pub(super) fn finish(self) -> Vec<String> {
        self.failures
    }
}

/// 全構成分の不合格をまとめて判定する（途中の構成の失敗で後続構成のログが欠けないようにする）。
pub(super) fn assert_no_failures(failures: &[String]) {
    assert!(failures.is_empty(), "FIT_ON_PARITY の不合格: {failures:?}");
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

/// bit 一致が成り立たないと**この `fit_on` の構成で実測して記録された**（機材キー, 構成名）の組（GPU）。
/// ここに無い組は bit 一致を要求する（未記録を緩めない。別デバイスの実測を流用しない。PR #4473 レビュー）。
/// キーは [`device_key`] の文字列（`"cuda:NVIDIA GeForce RTX 3060:sm_86"`・`"metal:Apple M4"` 等。機材単位）。#4364・#4365・#4371・#4372 の実測は別形状
/// （`train_step_resident` 等）のもので、設計記録 §10 に従い、この `fit_on` の構成で bit 不一致を記録してから
/// 載せる。現在は RTX 3060（sm_86）3 構成・GB10（sm_121）3 構成・Apple M4 2 構成（決定記録 §17。CE × Adam／AdamW は `LossGrad` で別扱い）。
const REQ2_MEASURED: &[(&str, &str)] = &[
    // RTX 3060（sm_86）の実測（#4473 修正時。決定記録 §17）。同一デバイスの Tape 参照と bit 不一致・REQ-2 は全量合格。
    // CE × Adam／AdamW（c・e3）は機材によらず `Judge::LossGrad`（決定 11。[`judge_for_key`]）なので登録しない。
    (
        "cuda:NVIDIA GeForce RTX 3060:sm_86",
        "d_ce_sgd_relu_droplast_steplr",
    ),
    (
        "cuda:NVIDIA GeForce RTX 3060:sm_86",
        "h_ce_sgd_relu_restore_best",
    ),
    ("cuda:NVIDIA GeForce RTX 3060:sm_86", "e2_mse_sgd_sigmoid"),
    // GB10（sm_121）の実測（2026-11-28・#4395。決定記録 §17）。d・h・e2 が bit 不一致・REQ-2 は全量合格。
    ("cuda:NVIDIA GB10:sm_121", "d_ce_sgd_relu_droplast_steplr"),
    ("cuda:NVIDIA GB10:sm_121", "h_ce_sgd_relu_restore_best"),
    ("cuda:NVIDIA GB10:sm_121", "e2_mse_sgd_sigmoid"),
    // Metal（Mac mini・Apple M4）の実測（2026-11-28・#4394。決定記録 §17）。d・h が bit 不一致・REQ-2 は全量合格。
    // キーは機材単位（`MTLDevice.name`）で、M4 Max 等の未実測機には効かない。
    ("metal:Apple M4", "d_ce_sgd_relu_droplast_steplr"),
    ("metal:Apple M4", "h_ce_sgd_relu_restore_best"),
];

/// [`REQ2_MEASURED`] のキー（機材を識別できる文字列）。CUDA は GPU のモデル名と compute capability の
/// 両方を含む（`"cuda:NVIDIA GeForce RTX 3060:sm_86"`。実測した機材だけに登録を効かせ、同じ sm_86 の
/// RTX 3070 等へ流用しない。PR #4473 レビュー）。名前・capability を取れないときは `"cuda:unknown"`
/// （どの登録にも一致せず `Bits`）。Metal も `MTLDevice.name` を含む `"metal:<name>"`（例 `"metal:Apple M4"`。
/// M4 Max 等の未実測機へ流用しない）。名前を取れないときは `"metal:unknown"`。
pub(super) fn device_key(device: Device) -> String {
    match device {
        Device::Cpu => "cpu".to_string(),
        Device::Cuda(ordinal) => match fandhe_ai_backend_cuda::CudaDevice::new(ordinal) {
            Ok(d) => {
                let (major, minor) = d.compute_capability();
                format!("cuda:{}:sm_{major}{minor}", d.name())
            }
            Err(_) => "cuda:unknown".to_string(),
        },
        Device::Rocm(_) => "rocm".to_string(),
        #[cfg(target_os = "macos")]
        Device::Metal => {
            use fandhe_ai_tensor_core::DeviceProvider;
            // 既存の公開 API（`MetalDeviceProvider::select` → `DeviceInfo::name` = `MTLDevice.name`）だけで取る。
            match fandhe_ai_backend_metal::MetalDeviceProvider::new().select(Device::Metal) {
                Ok(info) => format!("metal:{}", info.name),
                Err(_) => "metal:unknown".to_string(),
            }
        }
        _ => "other".to_string(),
    }
}

/// 表 B: デバイス × 構成から判定方式を固定する（実機の結果で切り替えず、コード内の定数で決める）。
/// CPU は全量 bit 一致（#4363・#4368 の実測）。GPU は [`REQ2_MEASURED`] の（機材キー, 構成）が `Req2`、
/// それ以外（未記録・未測定の機材。CE × Adam／AdamW を含む）は `Bits`。
fn judge_for(device: Device, cfg: &Cfg) -> Judge {
    if device == Device::Cpu {
        return Judge::Bits;
    }
    judge_for_key(&device_key(device), cfg)
}

/// [`judge_for`] の GPU 側（機材キーから判定を決める純関数。CPU の自己テストで固定できるよう分離）。
/// CE × Adam／AdamW は機材によらず `LossGrad`（決定 11。REQ2_MEASURED への登録は要らない）、それ以外は
/// [`REQ2_MEASURED`] の（機材キー, 構成）が `Req2`、未記録は `Bits`。
fn judge_for_key(key: &str, cfg: &Cfg) -> Judge {
    if is_ce_adam(cfg) {
        return Judge::LossGrad;
    }
    if REQ2_MEASURED.contains(&(key, cfg.label)) {
        return Judge::Req2;
    }
    Judge::Bits
}

/// §10 (iii) の許容区間の相対側の係数（`RELATIVE_TOLERANCE` 1e-3 を 0.2% 広げた 1.002e-3）。
const INTERVAL_RELATIVE_COEFF: f64 = 1.002e-3;

/// REQ-2 の複合判定で「同じ値」とみなす区間の半幅 `max(1e-5, 1.002e-3 × |x|)`（§10 (iii)）。
fn tol_half_width(x: f32) -> f64 {
    (INTERVAL_RELATIVE_COEFF * (x as f64).abs()).max(ABSOLUTE_RESCUE_THRESHOLD)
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

/// 予測クラスの完全一致を要求できる入力か（§10 (iii)。logits 同士が REQ-2 合格かつ**参照側**の首位が分離）。
/// `reference` は CPU の `fit` との比較では CPU 側、同一デバイスの Tape 参照との比較では Tape 側。
/// 実測側（`actual`）の分離は求めない（決定記録 §10 (iii) の前提 (2) は参照側のみ）。
pub(super) fn classes_decidable(actual: &Tensor<f32>, reference: &Tensor<f32>) -> bool {
    req2_all(&flat(actual), &flat(reference)) && top_class_separated(reference)
}

/// f64 の下端を f32 へ**外向き（下向き）**に丸める（最近接丸めは区間の内側へ入りうるため。§10 (iii)）。
fn f32_down(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x { f.next_down() } else { f }
}

/// f64 の上端を f32 へ外向き（上向き）に丸める。
fn f32_up(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x { f.next_up() } else { f }
}

/// 値 `v` の REQ-2 許容区間の両端点 `[lo, hi]`（f64 で端点を求め、f32 へ外向きに丸める。§10 (iii)）。
fn interval_f32(v: f32) -> (f32, f32) {
    let w = tol_half_width(v);
    (f32_down(v as f64 - w), f32_up(v as f64 + w))
}

/// `EarlyStopping`（Min・patience・min_delta。`Monitor::Loss`）の epoch ごとの改善判定の列と停止 epoch。
/// `callbacks.rs::try_observe` と同じ判定式（改善は `value < best - min_delta`、`wait >= patience` で停止）。
/// 停止した epoch より後は評価しない。
fn es_trace(values: &[f32], patience: usize, min_delta: f32) -> (Vec<bool>, Option<usize>) {
    let (mut best, mut wait) = (f32::INFINITY, 0usize);
    let mut improved = Vec::new();
    for (e, v) in values.iter().enumerate() {
        if *v < best - min_delta {
            best = *v;
            wait = 0;
            improved.push(true);
        } else {
            wait += 1;
            improved.push(false);
            if wait >= patience {
                return (improved, Some(e));
            }
        }
    }
    (improved, None)
}

/// `EarlyStopping` の停止 epoch。
fn es_stop(values: &[f32], patience: usize, min_delta: f32) -> Option<usize> {
    es_trace(values, patience, min_delta).1
}

/// 監視値の列 `values` の各値を、REQ-2 許容区間の外向きに丸めた両端点（2^n 個の角点）へ動かしても、
/// `decide` の**離散結果全体**（epoch ごとの改善判定の列と最終結果。最良 epoch・停止 epoch だけでなく
/// 途中 epoch の改善判定の反転も含む）が変わらないか。各 epoch の値は直前までの最良値との比較に入るため、
/// 全 epoch を同時に動かす全角点が「各値と全候補の組合せ」を覆う（実装の比較式は単調）。角点が多すぎる
/// （n > 12）・非有限があるときは確認できないものとして `false`。
fn stable_at_corners<T: PartialEq>(values: &[f32], decide: impl Fn(&[f32]) -> T) -> bool {
    if values.len() > 12 || values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let base = decide(values);
    let ends: Vec<(f32, f32)> = values.iter().map(|v| interval_f32(*v)).collect();
    (0u32..1 << values.len()).all(|mask| {
        let moved: Vec<f32> = ends
            .iter()
            .enumerate()
            .map(|(i, (lo, hi))| if mask >> i & 1 == 1 { *hi } else { *lo })
            .collect();
        decide(&moved) == base
    })
}

/// callback の判断（`decide`）の完全一致を要求できる入力か（§10 (iii)）。両側の**実際に callback が受け取った
/// 監視値**が REQ-2 合格で、両側とも全角点で判断が変わらないときだけ（監視値は `History` ではなく
/// `try_observe` の観測値を渡す）。
fn corners_decidable<T: PartialEq>(a: &[f32], b: &[f32], decide: impl Fn(&[f32]) -> T) -> bool {
    req2_all(a, b) && stable_at_corners(a, &decide) && stable_at_corners(b, &decide)
}

/// `ModelCheckpoint`（`ValLoss`・Min・`save_best_only`）の保存 epoch の完全一致を要求できる入力か（§10 (iii)）。
fn best_epoch_decidable(a: &[f32], b: &[f32]) -> bool {
    corners_decidable(a, b, best_trace)
}

/// `Monitor::ValMetric`（Max・厳密 `>`）の最良 epoch の完全一致を要求できる入力か（§10 (iii)）。
fn max_best_decidable(a: &[f32], b: &[f32]) -> bool {
    corners_decidable(a, b, max_trace)
}

/// `EarlyStopping` の最良 epoch（最後に改善した epoch）。`es_trace` と同じ判定式。
fn es_best_epoch_of(values: &[f32], patience: usize, min_delta: f32) -> Option<usize> {
    es_trace(values, patience, min_delta)
        .0
        .iter()
        .rposition(|improved| *improved)
}

/// `stopped_epoch` の完全一致を要求できる入力か（§10 (iii)）。`EarlyStopping` を持たない構成は常に `None` で
/// 一致するため要求できる。持つ構成は両側の監視値が REQ-2 合格で、両側とも全角点で判断が変わらないときだけ。
fn stopped_epoch_decidable(cfg: &Cfg, a_loss: &[f32], b_loss: &[f32]) -> bool {
    !cfg.restore || corners_decidable(a_loss, b_loss, |v| es_trace(v, ES_PATIENCE, ES_MIN_DELTA))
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

/// 表 A の e（Sigmoid・Tanh・GELU。Tanh を含むため CPU・CUDA だけ。Metal の Sigmoid・GELU は [`metal_act_cases`]）。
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

/// 表 A の Metal 向け活性化構成（#4606。Sigmoid・GELU だけ。Tanh は所有者決定 #4602 で E1 が拒否する）。
/// すべて SGD（momentum = 0）・validation つき・checkpoint つきで、CE × Adam（`e3`）は含めない
/// （[`Judge::LossGrad`] は更新後の重みを合否に使わず、受け入れ条件〈学習後の重みの比較〉と合わないため）。
/// 既存の M1〜M5（`relu_cases`）と事前登録の RULE は変えず、別の名前の構成として足す。
fn metal_act_cases() -> Vec<Cfg> {
    vec![
        Cfg {
            act: Act::Sigmoid,
            ..cfg_base("e2_mse_sgd_sigmoid")
        },
        Cfg {
            act: Act::Gelu,
            shuffle: true,
            ..cfg_base("m1_mse_sgd_gelu_shuffle")
        },
        Cfg {
            ce: true,
            act: Act::Sigmoid,
            metrics: true,
            step_lr: true,
            ..cfg_base("m2_ce_sgd_sigmoid_metrics_steplr")
        },
        Cfg {
            ce: true,
            act: Act::Gelu,
            metrics: true,
            restore: true,
            ..cfg_base("m3_ce_sgd_gelu_restore")
        },
    ]
}

/// [`metal_act_cases`] の判定（純関数。機材キーから決める）。浮動小数点値は bit 一致を既定とし、CE の構成に
/// 限って `CE_REQ2_MEASURED_KEYS` に登録された機材だけ REQ-2 統一複合判定にする。`LossGrad` は返さない
/// （表は SGD だけ）。どの登録表へも新規登録しない（RULE-mlp-4393 §6）。
fn judge_for_metal_act_key(key: &str, cfg: &Cfg) -> Judge {
    assert!(
        !is_ce_adam(cfg),
        "{}: metal_act_cases は SGD だけ（LossGrad にしない）",
        cfg.label
    );
    if cfg.ce && super::fit_on_cnn_tests_4494::ce_req2_allowed_for_key(key) {
        Judge::Req2
    } else {
        Judge::Bits
    }
}

/// [`judge_for_metal_act_key`] のデバイス版。CPU は常に bit 一致。
fn judge_for_metal_act(device: Device, cfg: &Cfg) -> Judge {
    if device == Device::Cpu {
        return Judge::Bits;
    }
    judge_for_metal_act_key(&device_key(device), cfg)
}

/// [`metal_act_cases`] を構成ごとに同一デバイスの Tape 参照と比べる。構成ごとに呼び出して判定を固定し、
/// 1 構成の FAIL がほかの構成の測定を隠さないようにする（ロックは呼び出しごとに取り直す）。
fn run_metal_act_parity(device: Device, label: &str) {
    let cfg = metal_act_cases()
        .into_iter()
        .find(|c| c.label == label)
        .expect("構成名");
    run_tape_parity_with(
        device,
        std::slice::from_ref(&cfg),
        3,
        Some(judge_for_metal_act(device, &cfg)),
    );
}

fn flat(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().expect("slice").to_vec()
}

/// テンソル列の形状（本数と各形状）。平坦化比較の前に一致を確かめる。
fn shapes_of(ts: &[Tensor<f32>]) -> Vec<Vec<usize>> {
    ts.iter().map(|t| t.shape().to_vec()).collect()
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
    /// `fit_on` の step ごとの loss（バッチ順。CPU の `fit` では空）。
    step_loss: Vec<f32>,
    /// `fit_on` の step ごとに、チェーンの optimizer 段が更新に使った勾配（各パラメータを連結。
    /// `fit_once` の `want_grads` が真のときだけ。それ以外は空）。
    step_grad: Vec<Vec<f32>>,
    /// 検証バッチごとの実際の logits と予測クラス（epoch 順・バッチ順。検証なしなら空）。
    val_log: Vec<ValBatchRecord>,
    /// 実際の `ModelCheckpoint` が各 epoch 末にチェックポイントファイルを更新したか（epoch 順。
    /// `ModelCheckpoint` の直後に置いた Lambda callback が、ファイルの内容の変化を観測する。保存なしなら空）。
    save_trace: Vec<bool>,
    /// `Monitor::ValMetric(Accuracy)` を監視する `ModelCheckpoint`（Max・メモリ内）の最良 epoch。
    /// 分類構成（Accuracy を集計する構成）だけ。callback 自身の結果（§10・§13 P2-7）。
    vm_best_epoch: Option<usize>,
    /// 上の `ModelCheckpoint` が保持した重み（メモリ内）。
    vm_state: Option<HashMap<String, Tensor<f32>>>,
    /// 上の `ModelCheckpoint` が判定に**実際に受け取った**監視値（`cfg(test)` の `CALLBACK_OBSERVED` が
    /// `try_observe` の引数を記録。History の読み直しではない）。分類構成だけ。
    monitor_vals: Vec<Option<f32>>,
    /// `EarlyStopping`（`Monitor::Loss`・Min）が実際に受け取った値（`restore` 構成だけ）。
    es_obs: Vec<f32>,
    /// 同 `EarlyStopping` の最良 epoch（callback 自身の結果）。
    es_best_epoch: Option<usize>,
    /// `ModelCheckpoint`（`Monitor::ValLoss`・Min・ファイル保存）が実際に受け取った値（検証あり構成だけ）。
    ckpt_obs: Vec<f32>,
}

/// 機材（ドライバ・デバイス）の有無を**事前に**確かめる。判定不能にしてよいのは、ここで機材の不在を
/// 検出したときだけ。CUDA で不在とみなすのは (1) `CudaError::DriverUnavailable`（libcuda を読み込めない）、
/// (2) `cuInit` 等が `CUDA_ERROR_NO_DEVICE` を返した `CudaError::Driver`、(3) デバイス 0 件・範囲外 ordinal
/// の 3 つだけ。それ以外の初期化・列挙の障害（ドライババージョン不一致など）は**テスト失敗（panic）**にする。
/// `cudarc` の `DriverError` は facade から型として参照できないため、(2) はエラーコード名（Debug 表記）で
/// 判別し、判別できないものは失敗側に倒す。検出で存在を確かめた後の `tape_for`（コンテキスト初期化）の失敗も、
/// `CudaDeviceProvider::select` が `CudaUnavailable` へ畳む型であっても**テスト失敗**にする。Metal 等は
/// `available_devices`（列挙で probe の失敗を除外する実装）で検出するため、Linux で確かめられない Metal の
/// 同種の穴は未確認（機材があるのに初期化できないことを判定不能へ流さない。PR #4473 レビュー）。
/// 本番の `select` の挙動は変えず、テスト側で検出を分ける。
pub(super) fn device_unavailable(device: Device) -> Option<String> {
    match device {
        Device::Cpu => {}
        Device::Cuda(ordinal) => match fandhe_ai_backend_cuda::CudaDevice::device_count() {
            Err(e @ fandhe_ai_backend_cuda::CudaError::DriverUnavailable { .. }) => {
                return Some(format!("CUDA ドライバを読み込めない: {e}"));
            }
            Err(fandhe_ai_backend_cuda::CudaError::Driver(e))
                if format!("{e:?}").contains("CUDA_ERROR_NO_DEVICE") =>
            {
                return Some(format!(
                    "CUDA デバイスが無い（CUDA_ERROR_NO_DEVICE）: {e:?}"
                ));
            }
            Err(e) => {
                panic!("CUDA の初期化・列挙に失敗（機材の不在ではないため判定不能にしない）: {e}")
            }
            Ok(n) if ordinal >= n => {
                return Some(format!(
                    "ordinal {ordinal} は範囲外（CUDA デバイス {n} 件）"
                ));
            }
            Ok(_) => {}
        },
        other => {
            if !crate::available_devices().contains(&other) {
                return Some(format!("{other:?} は available_devices に無い"));
            }
        }
    }
    match crate::tape_for(device) {
        Ok(_) => None,
        Err(e) => panic!("{device:?} は存在するのに tape_for が失敗（判定不能にしない）: {e:?}"),
    }
}

/// 計数の窓の端で呼ぶフック（引数は「窓に入る」か）。
type WindowHook = Box<dyn FnMut(bool)>;

thread_local! {
    /// 計数の窓（#4393）。`fit_once` が学習の呼び出し（`fit_on_with_callbacks`／`fit`）だけを囲んで
    /// `true`（直前）・`false`（直後）を渡す。実機の転送・待ち回数の記録テストが、前後のカウンタ差分を取るために使う
    /// （後続の `predict` など窓の外のデバイス呼び出しを数えに入れない）。通常のテストは `None`。
    static FIT_WINDOW: RefCell<Option<WindowHook>> = const { RefCell::new(None) };
}

fn fit_window_edge(entering: bool) {
    FIT_WINDOW.with(|w| {
        if let Some(f) = w.borrow_mut().as_mut() {
            f(entering);
        }
    });
}

/// `device = Some` なら `fit_on_with_callbacks`、`None` なら CPU の `fit`。同じシード・同じ callback。
/// 失敗はすべて panic（デバイス解決の可否は呼び出し側が [`device_unavailable`] で先に確かめる）。
///
/// `observe_val` が `false` のとき `VAL_BATCH_LOG` を無効にし、本番と同じ読み戻し構成
/// （`[loss]`・`[loss, classes]`。logits を足さない）で検証する。`val_log` は空になる。
fn fit_once(
    device: Option<Device>,
    cfg: &Cfg,
    fx: &Fx,
    epochs: usize,
    observe_val: bool,
    want_grads: bool,
) -> Out {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    CALLBACK_OBSERVED.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_LOSS_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    // `want_grads`: step ごとに更新に使った勾配を読む（`Judge::LossGrad` の比較専用。`fit_on` だけが記録する）。
    TRAIN_STEP_GRAD_LOG.with(|l| *l.borrow_mut() = (want_grads && device.is_some()).then(Vec::new));
    VAL_BATCH_LOG.with(|l| *l.borrow_mut() = observe_val.then(Vec::new));
    crate::manual_seed(SEED);
    let tmp = TmpDir::new();
    let path = tmp.path("ckpt.safetensors");
    // 各 epoch 末に保存物を退避する先（最後に保存された物が残る。保存の有無の直接記録用）。
    let saved_path = tmp.path("ckpt-saved.safetensors");
    let mut cbs: Vec<Callback> = Vec::new();
    if cfg.step_lr {
        cbs.push(Callback::LrSchedule(LrSchedule::per_epoch(
            StepLr::new(0.1, 1, 0.5).expect("StepLr"),
        )));
    }
    let es_at = cfg.restore.then(|| {
        // 値の大きな min_delta で最初の epoch だけが改善になる（最良 epoch 0・patience 2 で epoch 2 に停止）。
        cbs.push(Callback::EarlyStopping(
            EarlyStopping::new(ES_PATIENCE)
                .monitor(Monitor::Loss)
                .min_delta(ES_MIN_DELTA)
                .expect("min_delta")
                .restore_best_weights(true),
        ));
        cbs.len() - 1
    });
    let save_trace = Rc::new(RefCell::new(Vec::<bool>::new()));
    let ckpt_at = (cfg.checkpoint && cfg.validation).then(|| {
        cbs.push(Callback::ModelCheckpoint(
            ModelCheckpoint::new().to_file(&path),
        ));
        let at = cbs.len() - 1;
        // callback はスライス順に走るため、`ModelCheckpoint` の直後の Lambda が同じ epoch の保存結果を見る。
        // 各 epoch 末に保存先ファイルの有無を確かめ、あれば退避先へ rename して取り除く。次の epoch で
        // ファイルが現れたなら、その epoch に実際に（同じバイト列でも）書かれた証拠になる。退避先は最後に
        // 保存された物で、fit 後の読み戻し検証に使う。有無の判定で NotFound 以外のエラーは失敗（panic）。
        let (trace, file, kept) = (Rc::clone(&save_trace), path.clone(), saved_path.clone());
        cbs.push(Callback::Lambda(LambdaCallback::on_epoch_end(
            move |_, _| {
                let exists = match std::fs::metadata(&file) {
                    Ok(_) => true,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
                    Err(e) => panic!("チェックポイントの状態を確認できない: {e}"),
                };
                if exists {
                    std::fs::rename(&file, &kept)
                        .unwrap_or_else(|e| panic!("チェックポイントの退避に失敗: {e}"));
                }
                trace.borrow_mut().push(exists);
                Ok(())
            },
        )));
        at
    });
    // 分類構成には `Monitor::ValMetric(Accuracy)` を監視する callback を足す（§10・§13 P2-7）。
    // 改善は Max の厳密な `>`。メモリ内だけで保存し、学習・他の callback の挙動を変えない。
    let vm_at = (cfg.metrics && cfg.validation).then(|| {
        cbs.push(Callback::ModelCheckpoint(
            ModelCheckpoint::new()
                .monitor(Monitor::ValMetric(Metrics::Accuracy))
                .mode(MonitorMode::Max),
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
    // 窓の外で作り、`fit` の呼び出しだけを囲む（モデル構築はホスト処理）。
    model = if cfg.ce {
        compiled(mk_model(cfg.act, 3), cfg.opt, Loss::CrossEntropy)
    } else {
        compiled(mk_model(cfg.act, 2), cfg.opt, Loss::Mse)
    };
    fit_window_edge(true);
    let res = if cfg.ce {
        let v = cfg.validation.then_some((&fx.xv, &fx.yv_i));
        match device {
            Some(d) => model.fit_on_with_callbacks(d, &fx.x, &fx.y_i, fc, v, &mut cbs, &metrics),
            None => model.fit_with_metrics(&fx.x, &fx.y_i, fc, v, &mut cbs, &metrics),
        }
    } else {
        let v = cfg.validation.then_some((&fx.xv, &fx.yv_f));
        match device {
            Some(d) => model.fit_on_with_callbacks(d, &fx.x, &fx.y_f, fc, v, &mut cbs, &[]),
            None => model.fit_with_callbacks(&fx.x, &fx.y_f, fc, v, &mut cbs),
        }
    };
    fit_window_edge(false);
    let batches = TRAIN_BATCH_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let step_loss = TRAIN_STEP_LOSS_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let step_grad = TRAIN_STEP_GRAD_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let val_log = VAL_BATCH_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let hist = res.unwrap_or_else(|e| panic!("{}: fit が Err: {e:?}", cfg.label));
    let (ckpt_epoch, ckpt_state, ckpt_file) = match ckpt_at.map(|i| &cbs[i]) {
        Some(Callback::ModelCheckpoint(m)) => {
            // 保存済み（best_epoch あり）なのにファイルが読めないのは失敗（`.ok()` で捨てない）。
            let file = m.best_epoch().map(|_| {
                crate::interop::safetensors::load_safetensors_f32(&saved_path)
                    .unwrap_or_else(|e| panic!("チェックポイントの読込に失敗: {e:?}"))
            });
            (m.best_epoch(), m.best_state_dict().cloned(), file)
        }
        _ => (None, None, None),
    };
    let (vm_best_epoch, vm_state) = match vm_at.map(|i| &cbs[i]) {
        Some(Callback::ModelCheckpoint(m)) => (m.best_epoch(), m.best_state_dict().cloned()),
        _ => (None, None),
    };
    let es_best_epoch = match es_at.map(|i| &cbs[i]) {
        Some(Callback::EarlyStopping(e)) => e.best_epoch(),
        _ => None,
    };
    // 各 callback が判定に実際に受け取った監視値（`try_observe` の引数。History の読み直しではない）。
    // インスタンスはアドレス（fit のあいだ callback 列は動かない）と種別・Monitor で選ぶ。
    let observed = CALLBACK_OBSERVED
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let es_obs = es_at
        .and_then(|i| match &cbs[i] {
            Callback::EarlyStopping(e) => Some(fed(
                &observed,
                ObservedKind::EarlyStopping,
                Monitor::Loss,
                e as *const EarlyStopping as usize,
            )),
            _ => None,
        })
        .unwrap_or_default();
    let ckpt_obs = ckpt_at
        .and_then(|i| match &cbs[i] {
            Callback::ModelCheckpoint(m) => Some(fed(
                &observed,
                ObservedKind::ModelCheckpoint,
                Monitor::ValLoss,
                m as *const ModelCheckpoint as usize,
            )),
            _ => None,
        })
        .unwrap_or_default();
    let monitor_vals: Vec<Option<f32>> = vm_at
        .and_then(|i| match &cbs[i] {
            Callback::ModelCheckpoint(m) => Some(fed(
                &observed,
                ObservedKind::ModelCheckpoint,
                Monitor::ValMetric(Metrics::Accuracy),
                m as *const ModelCheckpoint as usize,
            )),
            _ => None,
        })
        .unwrap_or_default()
        .into_iter()
        .map(Some)
        .collect();
    let params: Vec<Tensor<f32>> = model.trainable_parameters().into_iter().cloned().collect();
    let predict = model.predict(&fx.xv).expect("predict");
    let stopped_epoch = hist.stopped_epoch;
    let save_trace = save_trace.borrow().clone();
    Out {
        vm_best_epoch,
        vm_state,
        monitor_vals,
        es_obs,
        es_best_epoch,
        ckpt_obs,
        save_trace,
        step_loss,
        step_grad,
        val_log,
        stopped_epoch,
        hist,
        batches,
        params,
        predict,
        ckpt_epoch,
        ckpt_state,
        ckpt_file,
    }
}

/// 観測記録から、指定した callback インスタンス（種別・Monitor・アドレス）の値を呼び出し順に取り出す。
fn fed(obs: &[ObservedValue], kind: ObservedKind, monitor: Monitor, instance: usize) -> Vec<f32> {
    obs.iter()
        .filter(|o| o.kind == kind && o.monitor == monitor && o.instance == instance)
        .map(|o| o.value)
        .collect()
}

/// callback が `try_observe` で**実際に受け取った**値の件数と値が、同じ経路の `History` の列と一致するか
/// （渡る値の取り違え・欠落を検出する。件数は実行した epoch 数）。`ValMetric` は `compare_val_batches` が担う。
fn check_feed(rec: &mut Rec, who: &str, cfg: &Cfg, o: &Out) {
    if cfg.restore {
        rec.require(
            &format!("es_fed_len_{who}"),
            o.es_obs.len() == o.hist.loss.len(),
        );
        rec.exact(
            &format!("es_fed_is_history_{who}"),
            &sd_f32_bits(&o.es_obs),
            &sd_f32_bits(&o.hist.loss),
        );
    }
    if cfg.checkpoint && cfg.validation {
        rec.require(
            &format!("ckpt_fed_len_{who}"),
            o.ckpt_obs.len() == o.hist.val_loss.len(),
        );
        rec.exact(
            &format!("ckpt_fed_is_history_{who}"),
            &sd_f32_bits(&o.ckpt_obs),
            &sd_f32_bits(&o.hist.val_loss),
        );
    }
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
    /// step ごとの loss（バッチ順）。
    step_loss: Vec<f32>,
    /// step ごとに更新へ渡した勾配（各パラメータを連結。`tape_reference` の `want_grads` が真のときだけ）。
    step_grad: Vec<Vec<f32>>,
    /// 検証バッチごとの logits と予測クラス（epoch 順・バッチ順）。
    val_log: Vec<ValBatchRecord>,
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
) -> (f32, Option<MetricsResult>, Vec<ValBatchRecord>) {
    let mut m = mk_model(cfg.act, if cfg.ce { 3 } else { 2 });
    m.apply_parameters(synced.to_vec()).expect("apply");
    let ds = (
        TensorDataset::new(xv.clone()).expect("ds"),
        TensorDataset::new(yv.clone()).expect("ds"),
    );
    let loader = DataLoader::new(ds, DataLoaderConfig::new(4)).expect("loader");
    let (mut wsum, mut count) = (0.0f64, 0usize);
    let mut acc: Option<ConfusionAccumulator> = None;
    let mut log = Vec::new();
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
        let logits = pred.to_tensor().contiguous();
        if cfg.metrics {
            let c = logits.shape()[1];
            let classes: Vec<i32> = pred_classes(&logits);
            log.push(ValBatchRecord {
                logits: logits.clone(),
                classes: Some(classes.clone()),
            });
            let pc = Tensor::new(classes, &[n]).expect("classes");
            let tgt = T::as_class_targets(&yb).expect("class targets");
            acc.get_or_insert_with(|| ConfusionAccumulator::new(c).expect("acc"))
                .observe(&pc, tgt)
                .expect("observe");
        } else {
            log.push(ValBatchRecord {
                logits,
                classes: None,
            });
        }
    }
    let metrics = acc.map(|a| a.finish(&[Metrics::Accuracy]).expect("finish"));
    ((wsum / count as f64) as f32, metrics, log)
}

/// 同一デバイスの Tape 参照の学習。デバイスを解決できるかは呼び出し側が [`device_unavailable`] で先に確かめる
/// （ここでの失敗はすべて panic）。
fn tape_reference<T: FitTarget>(
    device: Device,
    cfg: &Cfg,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    (xv, yv): (&Tensor<f32>, &Tensor<T>),
    epochs: usize,
    want_grads: bool,
) -> RefRun {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = None);
    CALLBACK_OBSERVED.with(|l| *l.borrow_mut() = None);
    crate::manual_seed(SEED);
    let init_tape = crate::tape_for(device).expect("tape_for（事前確認済みのデバイスで失敗）");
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
        step_loss: vec![],
        step_grad: vec![],
        val_log: vec![],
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
            let step = scalar(&loss.to_tensor());
            run.step_loss.push(step);
            wsum += step as f64 * n as f64;
            count += n;
            let grads_dev = tape
                .backward_device_param_store(&loss, &store)
                .expect("backward");
            // LossGrad: 更新に渡す `Gradients` と同じ勾配を、更新の直前に読み戻す（#4368 の
            // `compare_ce_chain_with_tape` と同じ。Adam の m からの復元はしない）。
            if want_grads {
                let host = tape
                    .param_grads_to_host(&store, &grads_dev)
                    .expect("param_grads_to_host");
                run.step_grad.push(flat_all(&host));
            }
            let grads = grads_dev;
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
            let (l, m, log) = ref_eval(device, cfg, &synced, xv, yv);
            run.val_loss.push(l);
            run.val_log.extend(log);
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
    run
}

/// `ModelCheckpoint`（監視 `ValLoss`・Min・`save_best_only`）の epoch ごとの保存判定の列と最良 epoch。
/// 実装と同じ f32 の比較式。
fn best_trace(val_loss: &[f32]) -> (Vec<bool>, Option<usize>) {
    let mut best = f32::INFINITY;
    let mut at = None;
    let mut improved = Vec::new();
    for (e, v) in val_loss.iter().enumerate() {
        if *v < best {
            best = *v;
            at = Some(e);
            improved.push(true);
        } else {
            improved.push(false);
        }
    }
    (improved, at)
}

/// 参照の `ModelCheckpoint` の最良 epoch。
fn ref_best_epoch(val_loss: &[f32]) -> Option<usize> {
    best_trace(val_loss).1
}

/// 保存が必須の構成で、保存 epoch・メモリ内の重み・読み戻したファイルの 3 つが揃っているか。
fn saved(o: &Out) -> bool {
    o.ckpt_epoch.is_some() && o.ckpt_state.is_some() && o.ckpt_file.is_some()
}

/// 計測ログ `FIT_ON_PARITY` の device 欄。判定の選択に使う [`device_key`] と同じ機材キーで、空白を含む
/// モデル名は `_` へ置き換える（ログは空白区切りの `key=value` 列のため。集計側が 1 欄として読める）。
pub(super) fn log_device(device: Device) -> String {
    device_key(device).replace(char::is_whitespace, "_")
}

pub(super) fn undetermined(device: Device, reason: &str) {
    println!(
        "FIT_ON_PARITY device={} verdict=undetermined reason=device-unavailable: {reason}",
        log_device(device)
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

/// 検証 Accuracy の列。欠落（`None`）・非有限が 1 つでもあれば `None`（詰めない・NaN に置き換えない）。
fn accuracy_series(ms: &[MetricsResult]) -> Option<Vec<f32>> {
    ms.iter()
        .map(|m| m.accuracy.filter(|a| a.is_finite()))
        .collect()
}

/// 比較先（Tape 参照または CPU の `fit`）の検証 metrics 側の値。
struct BMetricRef<'a> {
    val_metrics: &'a [MetricsResult],
    /// 比較先の各 epoch の `Monitor::ValMetric(Accuracy)` の監視値。
    monitor: Vec<Option<f32>>,
    /// 比較先で `Monitor::ValMetric(Accuracy)`（Max・厳密 `>`）の callback が選ぶ最良 epoch。
    vm_best: Option<usize>,
}

/// `Monitor::ValMetric` を Max で監視する `ModelCheckpoint` の epoch ごとの改善判定の列と最良 epoch
/// （厳密な `>`。初期値は -inf）。角点評価（[`stable_at_corners`]）の `decide` に使う。
fn max_trace(values: &[f32]) -> (Vec<bool>, Option<usize>) {
    let mut best = f32::NEG_INFINITY;
    let mut at = None;
    let mut improved = Vec::new();
    for (e, v) in values.iter().enumerate() {
        if *v > best {
            best = *v;
            at = Some(e);
            improved.push(true);
        } else {
            improved.push(false);
        }
    }
    (improved, at)
}

/// `Monitor::ValMetric` を Max で監視する `ModelCheckpoint` の最良 epoch（厳密な `>`。初期値は -inf）。
fn max_best_epoch(values: &[Option<f32>]) -> Option<usize> {
    let mut best = f32::NEG_INFINITY;
    let mut at = None;
    for (e, v) in values.iter().enumerate() {
        if let Some(v) = v
            && *v > best
        {
            best = *v;
            at = Some(e);
        }
    }
    at
}

/// 検証バッチごとの実際の logits・予測クラス・Accuracy の比較（§10 (iii)。PR #4473 レビュー）。
/// `a`（`fit_on`）と `b`（比較先）は、各 epoch の検証バッチを実行順に記録した列。
/// - 件数が `epochs × バッチ数` と一致しなければ失敗（欠落を成功にしない）
/// - logits は `mode`（Bits／Req2／Observe）で全バッチを比べる
/// - 予測クラスは、バッチごとに `bits_judge`（logits の bit 一致を要求する構成）または
///   [`classes_decidable`]（logits が REQ-2 合格かつ参照側 `b` の首位クラスが分離）が成り立つバッチだけ完全一致を要求し、
///   他は記録に留める
/// - Accuracy は各 epoch に有限値があることを全 epoch で必須にし、一致（`mode`）は**その epoch の全検証
///   バッチで前提が成り立つ epoch だけ**要求する（成り立たない epoch は記録のみ。首位が分離していない
///   バッチでは正当な argmax の反転で Accuracy が変わりうる）
/// - 分類構成は `Monitor::ValMetric(Accuracy)`（Max）を監視する `ModelCheckpoint` を持つ。各 epoch の実測の
///   監視値（callback が見た値）を比較先と比べ（前提が成り立つ epoch だけ）、全 epoch で前提が成り立つ入力では
///   callback の結果（最良 epoch）も完全一致させる
fn compare_val_batches(
    rec: &mut Rec,
    cfg: &Cfg,
    (logits_mode, mode): (Mode, Mode),
    bits_judge: bool,
    (a, b): (&Out, &[ValBatchRecord]),
    (per_epoch, epochs_run): (usize, usize),
    b_ref: BMetricRef,
) {
    let b_val_metrics = b_ref.val_metrics;
    let want = epochs_run * per_epoch;
    rec.require("val_batches_len_dev", a.val_log.len() == want);
    rec.require("val_batches_len_other", b.len() == want);
    if a.val_log.len() != want || b.len() != want {
        return;
    }
    let shapes_ok = a
        .val_log
        .iter()
        .zip(b)
        .all(|(x, y)| x.logits.shape() == y.logits.shape());
    rec.require("val_logits_shape", shapes_ok);
    if !shapes_ok {
        return;
    }
    let la: Vec<f32> = a.val_log.iter().flat_map(|r| flat(&r.logits)).collect();
    let lb: Vec<f32> = b.iter().flat_map(|r| flat(&r.logits)).collect();
    rec.cmp("val_logits", logits_mode, &la, &lb);
    if !cfg.metrics {
        return;
    }
    let (mut ca, mut cb, mut ra, mut rb) = (vec![], vec![], vec![], vec![]);
    // epoch ごとに、全検証バッチで §10 (iii) の前提（logits の REQ-2 合格と参照側の首位クラスの分離）が成り立つか。
    let mut epoch_decidable = vec![true; epochs_run];
    for (k, (x, y)) in a.val_log.iter().zip(b).enumerate() {
        let (Some(xc), Some(yc)) = (&x.classes, &y.classes) else {
            rec.require("val_classes_present", false);
            return;
        };
        if bits_judge || classes_decidable(&x.logits, &y.logits) {
            ca.push((k, xc.clone()));
            cb.push((k, yc.clone()));
        } else {
            epoch_decidable[k / per_epoch] = false;
            ra.push((k, xc.clone()));
            rb.push((k, yc.clone()));
        }
    }
    rec.exact("val_classes", &ca, &cb);
    if !ra.is_empty() {
        rec.record("val_classes_undecidable", &ra, &rb);
    }
    let (Some(acc_a), Some(acc_b)) = (
        accuracy_series(&a.hist.val_metrics),
        accuracy_series(b_val_metrics),
    ) else {
        rec.require("val_accuracy_finite", false);
        return;
    };
    // 有限値と件数は全 epoch で必須にする。
    rec.require(
        "val_accuracy_finite",
        acc_a.len() == epochs_run && acc_b.len() == epochs_run,
    );
    if acc_a.len() != epochs_run || acc_b.len() != epochs_run {
        return;
    }
    // Accuracy の一致は、その epoch の全検証バッチで前提が成り立つ epoch だけ要求する（成り立たない epoch
    // では正当な argmax の反転で Accuracy が 1/サンプル数以上変わりうる。許容誤差は緩めず、記録に留める）。
    let pick = |v: &[f32], want: bool| -> Vec<f32> {
        v.iter()
            .zip(&epoch_decidable)
            .filter(|(_, d)| **d == want)
            .map(|(x, _)| *x)
            .collect()
    };
    let (da, db) = (pick(&acc_a, true), pick(&acc_b, true));
    if !da.is_empty() {
        rec.cmp("val_accuracy", mode, &da, &db);
    }
    let (ua, ub) = (pick(&acc_a, false), pick(&acc_b, false));
    if !ua.is_empty() {
        rec.record("val_accuracy_undecidable_epochs", &ua, &ub);
    }
    // `Monitor::ValMetric(Accuracy)` を監視する callback が実際に見た値（§10・§13 P2-7）。両側とも全 epoch で
    // 有限値が必須。一致は Accuracy と同じく、前提が成り立つ epoch だけ要求する。
    let finite_all = |v: &[Option<f32>]| {
        v.len() == epochs_run && v.iter().all(|x| x.is_some_and(f32::is_finite))
    };
    rec.require(
        "val_metric_monitor_finite",
        finite_all(&a.monitor_vals) && finite_all(&b_ref.monitor),
    );
    if !(finite_all(&a.monitor_vals) && finite_all(&b_ref.monitor)) {
        return;
    }
    let mon = |v: &[Option<f32>]| -> Vec<f32> { v.iter().flatten().copied().collect() };
    // callback の監視値は History の Accuracy と同じ値（`Monitor::value_at` の読み先）であること。
    rec.exact(
        "val_metric_monitor_is_history",
        &sd_f32_bits(&mon(&a.monitor_vals)),
        &sd_f32_bits(&acc_a),
    );
    // 比較先も同じ（CPU の `fit` は callback が実際に受け取った値、Tape 参照は History 由来）。
    rec.exact(
        "val_metric_monitor_ref_is_history",
        &sd_f32_bits(&mon(&b_ref.monitor)),
        &sd_f32_bits(&acc_b),
    );
    let (ma, mb) = (mon(&a.monitor_vals), mon(&b_ref.monitor));
    let (dma, dmb) = (pick(&ma, true), pick(&mb, true));
    if !dma.is_empty() {
        rec.cmp("val_metric_monitor", mode, &dma, &dmb);
    }
    // callback の結果（最良 epoch）。bit 一致構成（`bits_judge`）では監視値が bit 一致するので、Accuracy に同値の
    // epoch があっても判断は一致する。直接完全一致させる（角点評価を要求しない。Max の `>` が `>=` に変わる回帰も
    // 同値 epoch で検出できる）。bit 一致でない構成は、両経路の実際の監視値が REQ-2 合格（Accuracy は
    // 1/検証件数刻みの離散値で、合格すれば等しい）で、f32 の全角点で厳密 `>` の判断が変わらない入力だけ要求する
    // （§10 (iii)。他の判断と同じ `Rec::judged`）。
    rec.judged(
        "val_metric_best_epoch",
        bits_judge,
        || max_best_decidable(&ma, &mb),
        &a.vm_best_epoch,
        &b_ref.vm_best,
    );
}

/// f32 列を bit 列にする（`exact` で NaN を含めて厳密に比べる用）。
fn sd_f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 同一デバイスの Tape 参照との比較。判定は [`judge_for`]。
fn run_tape_parity(device: Device, cases: &[Cfg], epochs: usize) {
    run_tape_parity_with(device, cases, epochs, None);
}

/// [`run_tape_parity`] の本体。`force` が `Some` なら [`judge_for`] の代わりにその判定を使う（CPU の CI で
/// `Judge::LossGrad` の経路〈勾配の読み戻しを含む〉を通すためのテスト専用。実機は `None`）。
fn run_tape_parity_with(device: Device, cases: &[Cfg], epochs: usize, force: Option<Judge>) {
    let _d = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _g = rng_lock();
    let fx = fixture();
    let dname = log_device(device);
    if let Some(reason) = device_unavailable(device) {
        undetermined(device, &reason);
        return;
    }
    let per_epoch = fx.xv.shape()[0].div_ceil(4);
    let mut failures: Vec<String> = Vec::new();
    for cfg in cases {
        let judge = force.unwrap_or_else(|| judge_for(device, cfg));
        let lossgrad = judge == Judge::LossGrad;
        // 両経路が `manual_seed(SEED)` から処理した学習バッチ列が一致したときだけ比べる（他テストの RNG 消費で
        // ずれうる。数値の不一致では撮り直さない）。一致しないまま上限に達したら比較できていないので失敗にする。
        let mut pair = None;
        for _ in 0..16 {
            let dev = fit_once(Some(device), cfg, &fx, epochs, true, lossgrad);
            let r = if cfg.ce {
                tape_reference(
                    device,
                    cfg,
                    &fx.x,
                    &fx.y_i,
                    (&fx.xv, &fx.yv_i),
                    epochs,
                    lossgrad,
                )
            } else {
                tape_reference(
                    device,
                    cfg,
                    &fx.x,
                    &fx.y_f,
                    (&fx.xv, &fx.yv_f),
                    epochs,
                    lossgrad,
                )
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
        // `m_loss`: step loss・epoch loss・各 step の勾配の扱い。`LossGrad` でも REQ-2 で合否に使う。
        let (m, m_loss) = judge.modes(cfg);
        let bits = judge == Judge::Bits;
        let best = ref_best_epoch(&r.val_loss);
        // restore 付きなら最終パラメータは、参照の `EarlyStopping` 判定列から導いた最良 epoch の重み
        // （固定の epoch 0 を書かない。min_delta 大では最初の epoch だけが改善）。
        let es_best = cfg
            .restore
            .then(|| es_best_epoch_of(&r.loss, ES_PATIENCE, ES_MIN_DELTA))
            .flatten();
        let (want_params, want_predict) = match es_best {
            Some(e) => (
                r.epoch_params[e].clone(),
                predict_from(cfg, &r.epoch_params[e], &fx.xv),
            ),
            None => (r.final_params.clone(), r.predict.clone()),
        };
        // callback が実際に受け取った値（`try_observe` の引数）は History の列と bit 一致し、同一デバイスの
        // 参照の列（Tape 参照には callback が無く、参照自身の列が「受け取るはずの値」）と比べる。
        check_feed(&mut rec, "dev", cfg, &dev);
        if cfg.restore {
            rec.cmp("es_fed_loss", m_loss, &dev.es_obs, &r.loss);
        }
        if cfg.checkpoint && cfg.validation {
            rec.cmp("ckpt_fed_val_loss", m, &dev.ckpt_obs, &r.val_loss);
        }
        // step ごとの loss も比べる（epoch 加重平均だけだと、バッチごとの不一致が平均に隠れる）。
        rec.cmp("step_loss", m_loss, &dev.step_loss, &r.step_loss);
        rec.cmp("loss", m_loss, &dev.hist.loss, &r.loss);
        if lossgrad {
            // 各 step で両経路が実際に更新に使った勾配。step 数の一致・非空・非ゼロを必須にし、
            // 空列同士・全ゼロ同士の自明な一致を合格にしない。
            let nz = dev.step_grad.iter().flatten().any(|v| *v != 0.0);
            rec.require(
                "step_grad_steps",
                !dev.step_grad.is_empty()
                    && dev.step_grad.len() == dev.step_loss.len()
                    && r.step_grad.len() == r.step_loss.len(),
            );
            rec.require("step_grad_nonzero", nz);
            rec.exact(
                "step_grad_layout",
                &dev.step_grad.iter().map(Vec::len).collect::<Vec<_>>(),
                &r.step_grad.iter().map(Vec::len).collect::<Vec<_>>(),
            );
            let flat_steps = |v: &[Vec<f32>]| -> Vec<f32> { v.iter().flatten().copied().collect() };
            rec.cmp(
                "step_grad",
                m_loss,
                &flat_steps(&dev.step_grad),
                &flat_steps(&r.step_grad),
            );
        }
        if cfg.validation {
            rec.cmp("val_loss", m, &dev.hist.val_loss, &r.val_loss);
            // 各 epoch の実際の検証バッチの logits・予測クラス・Accuracy（val_loss・最終 predict で代用しない）。
            compare_val_batches(
                &mut rec,
                cfg,
                // logits は更新後のパラメータ由来（`LossGrad` では観測）。Accuracy・監視値は離散結果で、
                // 前提（logits の REQ-2 合格と首位の分離）が成り立つ epoch だけ判定する。
                (m, if lossgrad { Mode::Req2 } else { m }),
                bits,
                (&dev, &r.val_log),
                (per_epoch, dev.hist.loss.len()),
                {
                    let monitor: Vec<Option<f32>> =
                        r.val_metrics.iter().map(|m| m.accuracy).collect();
                    BMetricRef {
                        vm_best: max_best_epoch(&monitor),
                        monitor,
                        val_metrics: &r.val_metrics,
                    }
                },
            );
        }
        rec.exact(
            "final_params_layout",
            &shapes_of(&dev.params),
            &shapes_of(&want_params),
        );
        rec.exact(
            "predict_shape",
            &dev.predict.shape().to_vec(),
            &want_predict.shape().to_vec(),
        );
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
            // 分離）を確かめた入力でだけ完全一致を要求する。
            let (dc, wc) = (pred_classes(&dev.predict), pred_classes(&want_predict));
            rec.judged(
                "predict_classes",
                bits,
                || classes_decidable(&dev.predict, &want_predict),
                &dc,
                &wc,
            );
        }
        // 離散結果: 学習率の列・History の長さは常に完全一致。
        rec.exact("lr", &dev.hist.lr, &r.lr);
        rec.exact("history_len", &dev.hist.loss.len(), &r.loss.len());
        // 停止 epoch は、EarlyStopping の判断が f32 の全角点で変わらないと確認した入力でだけ完全一致を要求する。
        let want_stop = cfg
            .restore
            .then(|| es_stop(&r.loss, ES_PATIENCE, ES_MIN_DELTA))
            .flatten();
        // 判断の前提には History ではなく callback が実際に受け取った値（`dev.es_obs`）を使う。
        let es_ok = || stopped_epoch_decidable(cfg, &dev.es_obs, &r.loss);
        rec.judged("stopped_epoch", bits, es_ok, &dev.stopped_epoch, &want_stop);
        // `EarlyStopping` 自身の最良 epoch（停止 epoch と同じ前提）。
        rec.judged("es_best_epoch", bits, es_ok, &dev.es_best_epoch, &es_best);
        if cfg.metrics {
            // Accuracy の epoch ごとの比較は `compare_val_batches`。構造体全体の完全一致は bit 一致構成だけ。
            rec.judged(
                "val_metrics",
                bits,
                || false,
                &dev.hist.val_metrics,
                &r.val_metrics,
            );
            // 件数は必須（各 epoch の有限な Accuracy の比較は `compare_val_batches`）。
            rec.exact(
                "val_metrics_len",
                &dev.hist.val_metrics.len(),
                &dev.hist.loss.len(),
            );
        }
        if cfg.checkpoint && cfg.validation {
            // 保存されたこと自体と保存物（メモリ内の重み・読み戻したファイル）の存在を、比較の前に必須にする
            // （保存物が欠落した入力を成功にしない。参照側も保存対象があることを確かめる）。
            rec.require("ckpt_saved_ref", best.is_some());
            rec.require("ckpt_saved_dev", saved(&dev));
            rec.exact("ckpt_saved", &dev.ckpt_epoch.is_some(), &best.is_some());
            // 保存 epoch は、`ModelCheckpoint` の比較式（epoch ごとの保存判定の列を含む）を許容区間の
            // 外向き丸めの全角点で評価して変わらない入力でだけ完全一致を要求する（§10 (iii)）。
            let want_trace = best_trace(&r.val_loss).0;
            // 前提には callback が実際に受け取った値（`dev.ckpt_obs`）を使う。実際の `ModelCheckpoint` が各 epoch に
            // 保存したかの列（最終 best_epoch だけでは見えない途中の改善判断）も同じゲートで比べる。
            let ckpt_ok = || best_epoch_decidable(&dev.ckpt_obs, &r.val_loss);
            rec.judged("ckpt_best_epoch", bits, ckpt_ok, &dev.ckpt_epoch, &best);
            rec.judged(
                "ckpt_save_trace",
                bits,
                ckpt_ok,
                &dev.save_trace,
                &want_trace,
            );
            // 実際に保存した epoch の参照の重みと、保存重み（メモリ内・ファイルの読み戻し）を比べる
            // （参照の最良 epoch と保存 epoch が分かれても保存物の比較は飛ばさない。§10 (ii)(a)・§13 P2-8）。
            if let (Some(e), Some(state), Some(file)) =
                (dev.ckpt_epoch, &dev.ckpt_state, &dev.ckpt_file)
            {
                let saved_ref = r.epoch_params.get(e);
                rec.require("ckpt_ref_epoch_present", saved_ref.is_some());
                if let Some(saved_ref) = saved_ref {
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
        }
        // `Monitor::ValMetric` の `ModelCheckpoint` がメモリ内に保持した重みも、実際に保存した epoch の参照の重みと比べる。
        if let (Some(e), Some(state)) = (dev.vm_best_epoch, &dev.vm_state) {
            let saved_ref = r.epoch_params.get(e);
            rec.require("vm_ref_epoch_present", saved_ref.is_some());
            if let Some(saved_ref) = saved_ref {
                let mut rm = mk_model(cfg.act, 3);
                rm.apply_parameters(saved_ref.clone()).expect("apply");
                let want_sd = rm.state_dict();
                rec.exact("vm_state_layout", &sd_layout(state), &sd_layout(&want_sd));
                rec.cmp("vm_state", m, &flat_sd(state), &flat_sd(&want_sd));
            }
        }
        failures.extend(rec.finish());
    }
    assert_no_failures(&failures);
}

// ---------------------------------------------------------------- CPU の `fit` との比較

/// CPU の `fit` との比較（REQ-2）。`epochs` が短い学習なら合否に使い、長い学習は観測だけ（§13 判断 4）。
fn run_cpu_fit_parity(device: Device, cases: &[Cfg], epochs: usize, observe_only: bool) {
    let _d = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _g = rng_lock();
    let fx = fixture();
    let dname = log_device(device);
    if let Some(reason) = device_unavailable(device) {
        undetermined(device, &reason);
        return;
    }
    let per_epoch = fx.xv.shape()[0].div_ceil(4);
    let mut failures: Vec<String> = Vec::new();
    for cfg in cases {
        let mut pair = None;
        for _ in 0..16 {
            let host = fit_once(None, cfg, &fx, epochs, true, false);
            let dev = fit_once(Some(device), cfg, &fx, epochs, true, false);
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
        rec.exact(
            "final_params_layout",
            &shapes_of(&dev.params),
            &shapes_of(&host.params),
        );
        rec.exact(
            "predict_shape",
            &dev.predict.shape().to_vec(),
            &host.predict.shape().to_vec(),
        );
        rec.cmp(
            "final_params",
            mode,
            &flat_all(&dev.params),
            &flat_all(&host.params),
        );
        rec.cmp("predict", mode, &flat(&dev.predict), &flat(&host.predict));
        if cfg.ce {
            // §10 (iii): logits が REQ-2 合格かつ参照側の首位クラスが許容区間で他候補と分離した入力でだけ
            // 完全一致を要求する。成り立たない入力は記録に留める。
            let (dc, hc) = (pred_classes(&dev.predict), pred_classes(&host.predict));
            rec.judged(
                "predict_classes",
                false,
                || classes_decidable(&dev.predict, &host.predict),
                &dc,
                &hc,
            );
        }
        rec.exact("lr", &dev.hist.lr, &host.hist.lr);
        rec.exact("history_len", &dev.hist.loss.len(), &host.hist.loss.len());
        // callback が実際に受け取った値を各経路の History と照合し、両経路の列を比べる（長さが違えば
        // 停止 epoch が分かれており、`history_len` も落ちる）。
        check_feed(&mut rec, "dev", cfg, &dev);
        check_feed(&mut rec, "host", cfg, &host);
        if cfg.restore {
            rec.cmp("es_fed_loss", mode, &dev.es_obs, &host.es_obs);
        }
        if cfg.checkpoint && cfg.validation {
            rec.cmp("ckpt_fed_val_loss", mode, &dev.ckpt_obs, &host.ckpt_obs);
        }
        // CPU の `fit` との比較に bit 一致の契約はない（`bits = false`）ため、判断は §10 (iii) の前提つき。
        // 前提には callback が実際に受け取った値（`es_obs`・`ckpt_obs`）を使う。
        let es_ok = || stopped_epoch_decidable(cfg, &dev.es_obs, &host.es_obs);
        rec.judged(
            "stopped_epoch",
            false,
            es_ok,
            &dev.stopped_epoch,
            &host.stopped_epoch,
        );
        rec.judged(
            "es_best_epoch",
            false,
            es_ok,
            &dev.es_best_epoch,
            &host.es_best_epoch,
        );
        if cfg.validation {
            // 各 epoch の実際の検証バッチの logits・予測クラス・Accuracy（Accuracy は有限値を全 epoch で必須、
            // 一致は前提が成り立つ epoch だけ。§10 (iii)）。長い学習は mode が Observe で、合否に使わない。
            // 分類構成の `Monitor::ValMetric(Accuracy)` callback の監視値・結果（最良 epoch）も比べる（§13 P2-7）。
            compare_val_batches(
                &mut rec,
                cfg,
                (mode, mode),
                false,
                (&dev, &host.val_log),
                (per_epoch, dev.hist.loss.len()),
                BMetricRef {
                    monitor: host.monitor_vals.clone(),
                    vm_best: host.vm_best_epoch,
                    val_metrics: &host.hist.val_metrics,
                },
            );
            rec.exact(
                "val_metrics_len",
                &dev.hist.val_metrics.len(),
                &host.hist.val_metrics.len(),
            );
        }
        if cfg.checkpoint && cfg.validation {
            // 持ち越し 2: 保存 epoch が CPU と一致した入力だけ保存重みの数値を合否に使う。分かれた入力は
            // 重みの一致を要求せず、保存 epoch・最良値の差を記録するだけにする。
            // 保存物（保存 epoch・メモリ内の重み・読み戻したファイル）は両経路とも必須（欠落を成功にしない）。
            rec.require("ckpt_saved_dev", saved(&dev));
            rec.require("ckpt_saved_host", saved(&host));
            rec.exact(
                "ckpt_saved",
                &dev.ckpt_epoch.is_some(),
                &host.ckpt_epoch.is_some(),
            );
            // 角点評価で判断が安定する入力では保存 epoch の完全一致を要求する（長い学習は観測のみ）。
            let ckpt_ok = || best_epoch_decidable(&dev.ckpt_obs, &host.ckpt_obs);
            rec.judged(
                "ckpt_best_epoch",
                false,
                ckpt_ok,
                &dev.ckpt_epoch,
                &host.ckpt_epoch,
            );
            rec.judged(
                "ckpt_save_trace",
                false,
                ckpt_ok,
                &dev.save_trace,
                &host.save_trace,
            );
            if let (true, Some(d), Some(f), Some(h)) = (
                dev.ckpt_epoch.is_some() && dev.ckpt_epoch == host.ckpt_epoch,
                &dev.ckpt_state,
                &dev.ckpt_file,
                &host.ckpt_state,
            ) {
                // キー集合・形状を先に確かめてから値を比べる。
                rec.exact("ckpt_state_layout", &sd_layout(d), &sd_layout(h));
                rec.exact("ckpt_file_layout", &sd_layout(f), &sd_layout(h));
                rec.cmp("ckpt_state", mode, &flat_sd(d), &flat_sd(h));
                rec.cmp("ckpt_file", mode, &flat_sd(f), &flat_sd(h));
            } else {
                println!(
                    "FIT_ON_PARITY case={}/cpu-fit/e{epochs} device={dname} quantity=ckpt_state \
                     judge=none verdict=skipped reason=best-epoch-differs class=ii",
                    cfg.label
                );
            }
        }
        // `Monitor::ValMetric` の `ModelCheckpoint` がメモリ内に保持した重み（保存 epoch が一致した入力だけ）。
        if let (true, Some(d), Some(h)) = (
            dev.vm_best_epoch.is_some() && dev.vm_best_epoch == host.vm_best_epoch,
            &dev.vm_state,
            &host.vm_state,
        ) {
            rec.exact("vm_state_layout", &sd_layout(d), &sd_layout(h));
            rec.cmp("vm_state", mode, &flat_sd(d), &flat_sd(h));
        }
        failures.extend(rec.finish());
    }
    assert_no_failures(&failures);
}

// ---------------------------------------------------------------- 本番と同じ読み戻し構成（観測なし）

/// 検証バッチの logits を観測しない（`VAL_BATCH_LOG` 無効）実行を、同じデバイスの観測あり実行と CPU の `fit` に
/// 比べる（PR #4473 レビュー。観測ありだと logits を足した `download_many` の分岐しか通らないため、本番と同じ
/// `[loss]`・`[loss, classes]` だけを読み戻す分岐も検証する）。
/// - 観測あり実行との比較: 同じ学習・同じ読み戻しの値で、検証の戻り値（`val_loss`・metrics）と callback の
///   判断が bit 一致する（`Mode::Bits`。分岐が違っても検証の値は変わらない契約）。外れたら緩めず失敗にする。
/// - CPU の `fit` との比較: `val_loss`・Accuracy を REQ-2 で比べる。Accuracy の一致は、観測あり実行の logits で
///   前提（§10 (iii)）が成り立つ epoch だけ要求する（観測なし実行は logits を持たないため）。
fn run_readback_parity(device: Device, cases: &[Cfg], epochs: usize) {
    let _d = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _g = rng_lock();
    let fx = fixture();
    let dname = log_device(device);
    if let Some(reason) = device_unavailable(device) {
        undetermined(device, &reason);
        return;
    }
    let per_epoch = fx.xv.shape()[0].div_ceil(4);
    let mut failures: Vec<String> = Vec::new();
    for cfg in cases {
        let mut trio = None;
        for _ in 0..16 {
            let host = fit_once(None, cfg, &fx, epochs, true, false);
            let obs = fit_once(Some(device), cfg, &fx, epochs, true, false);
            let prod = fit_once(Some(device), cfg, &fx, epochs, false, false);
            if host.batches == obs.batches && obs.batches == prod.batches {
                trio = Some((host, obs, prod));
                break;
            }
        }
        let Some((host, obs, prod)) = trio else {
            panic!(
                "{}: 16 回撮り直しても学習バッチ列が一致せず比較できなかった（成功にしない）",
                cfg.label
            );
        };
        let mut rec = Rec::new(&format!("{}/readback", cfg.label), &dname);
        // 観測なしの分岐を実際に通ったこと（logits の記録が空）と、観測ありが記録したこと。
        rec.require("readback_unobserved_log_empty", prod.val_log.is_empty());
        rec.require("readback_observed_log_present", !obs.val_log.is_empty());
        // (1) 観測あり実行との bit 一致（検証の戻り値・callback の判断・学習結果）。
        rec.cmp(
            "rb_val_loss",
            Mode::Bits,
            &prod.hist.val_loss,
            &obs.hist.val_loss,
        );
        rec.cmp("rb_loss", Mode::Bits, &prod.hist.loss, &obs.hist.loss);
        rec.exact(
            "rb_val_metrics",
            &prod.hist.val_metrics,
            &obs.hist.val_metrics,
        );
        rec.exact(
            "rb_val_metrics_len",
            &prod.hist.val_metrics.len(),
            &if cfg.metrics { epochs } else { 0 },
        );
        rec.exact("rb_lr", &prod.hist.lr, &obs.hist.lr);
        rec.exact("rb_stopped_epoch", &prod.stopped_epoch, &obs.stopped_epoch);
        rec.exact("rb_es_best_epoch", &prod.es_best_epoch, &obs.es_best_epoch);
        rec.exact("rb_ckpt_best_epoch", &prod.ckpt_epoch, &obs.ckpt_epoch);
        rec.exact("rb_ckpt_save_trace", &prod.save_trace, &obs.save_trace);
        rec.exact("rb_vm_best_epoch", &prod.vm_best_epoch, &obs.vm_best_epoch);
        rec.cmp("rb_es_fed", Mode::Bits, &prod.es_obs, &obs.es_obs);
        rec.cmp("rb_ckpt_fed", Mode::Bits, &prod.ckpt_obs, &obs.ckpt_obs);
        rec.exact(
            "rb_vm_fed",
            &sd_f32_bits(
                &prod
                    .monitor_vals
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            ),
            &sd_f32_bits(
                &obs.monitor_vals
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            ),
        );
        rec.cmp(
            "rb_final_params",
            Mode::Bits,
            &flat_all(&prod.params),
            &flat_all(&obs.params),
        );
        rec.cmp(
            "rb_predict",
            Mode::Bits,
            &flat(&prod.predict),
            &flat(&obs.predict),
        );
        // callback が受け取った値は、観測なし実行自身の History と一致する。
        check_feed(&mut rec, "prod", cfg, &prod);
        // (2) CPU の `fit` との比較（REQ-2）。
        rec.cmp(
            "rb_cpu_val_loss",
            Mode::Req2,
            &prod.hist.val_loss,
            &host.hist.val_loss,
        );
        rec.exact(
            "rb_cpu_val_metrics_len",
            &prod.hist.val_metrics.len(),
            &host.hist.val_metrics.len(),
        );
        if cfg.metrics {
            let flags = decidable_epochs(&obs.val_log, &host.val_log, per_epoch, epochs);
            match (
                accuracy_series(&prod.hist.val_metrics),
                accuracy_series(&host.hist.val_metrics),
            ) {
                (Some(pa), Some(ha)) if pa.len() == epochs && ha.len() == epochs => {
                    let pick = |v: &[f32]| -> Vec<f32> {
                        v.iter()
                            .zip(&flags)
                            .filter(|(_, d)| **d)
                            .map(|(x, _)| *x)
                            .collect()
                    };
                    rec.cmp("rb_cpu_accuracy", Mode::Req2, &pick(&pa), &pick(&ha));
                }
                _ => rec.require("rb_cpu_accuracy_finite", false),
            }
        }
        failures.extend(rec.finish());
    }
    assert_no_failures(&failures);
}

/// epoch ごとに、全検証バッチで §10 (iii) の前提（logits の REQ-2 合格と参照側の首位クラスの分離）が成り立つか。
/// 検証バッチ数が `epochs × per_epoch` と一致しないときは全 epoch で不成立。
fn decidable_epochs(
    a: &[ValBatchRecord],
    b: &[ValBatchRecord],
    per_epoch: usize,
    epochs: usize,
) -> Vec<bool> {
    let mut flags = vec![true; epochs];
    if a.len() != epochs * per_epoch || b.len() != epochs * per_epoch {
        return vec![false; epochs];
    }
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if !classes_decidable(&x.logits, &y.logits) {
            flags[k / per_epoch] = false;
        }
    }
    flags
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

/// 観測なし（本番と同じ読み戻し）の検証が、観測あり・CPU の `fit` と一致する（P2。PR #4473 レビュー）。
/// 分類構成（c・d・h。`[loss, classes]`）と非分類構成（それ以外。`[loss]`）の両方を含む。
#[test]
fn cpu_unobserved_readback_matches_observed_and_cpu_fit() {
    let mut cases = relu_cases();
    cases.extend(act_cases());
    run_readback_parity(Device::Cpu, &cases, 3);
}

/// 長い学習（30 epoch）は観測だけ（合否に使わない）。`Ok` で完了することだけを assert する。
/// 決定記録 §13 判断 4: 長い学習の外れは合否に使わず、判定は緩めていない。回帰を持つ MSE 構成（a）に加え、
/// 分類・`Monitor::ValMetric` の callback を持つ構成（d）も観測する。
#[test]
fn cpu_long_run_observation() {
    run_cpu_fit_parity(Device::Cpu, &long_run_cases(), 30, true);
}

fn long_run_cases() -> Vec<Cfg> {
    let c = relu_cases();
    vec![c[0], c[3]]
}

// ---------------------------------------------------------------- `Judge::LossGrad` の自己テスト（CPU。CI で実行）

fn ce_adam_cfgs() -> Vec<Cfg> {
    let mut v: Vec<Cfg> = relu_cases()
        .into_iter()
        .chain(act_cases())
        .filter(is_ce_adam)
        .collect();
    v.sort_by_key(|c| c.label);
    v
}

/// CPU でも `Judge::LossGrad` の経路（`fit_on` 側のチェーン勾配の読み出し・Tape 参照側の勾配の読み戻しを含む）を
/// 通す。実機で使う比較経路が CI で動くことの担保。CPU は両経路とも同じカーネルのため全量 bit 一致のはず。
#[test]
fn cpu_ce_adam_loss_grad_judge_path_runs() {
    let cases = ce_adam_cfgs();
    assert_eq!(
        cases.iter().map(|c| c.label).collect::<Vec<_>>(),
        ["c_ce_adamw_relu_metrics", "e3_ce_adam_gelu"]
    );
    run_tape_parity_with(Device::Cpu, &cases, 3, Some(Judge::LossGrad));
}

/// 判定の割り当て: CE × Adam／AdamW は機材（未知の機材も）によらず `LossGrad`、ほかは従来どおり
/// （実測済みの機材の d・h・e2〈M4 は d・h〉だけ `Req2`、それ以外は `Bits`、CPU は常に `Bits`）。
#[test]
fn judge_assignment_confines_loss_grad_to_ce_adam() {
    const RTX: &str = "cuda:NVIDIA GeForce RTX 3060:sm_86";
    const GB10: &str = "cuda:NVIDIA GB10:sm_121";
    const M4: &str = "metal:Apple M4";
    let all: Vec<Cfg> = relu_cases().into_iter().chain(act_cases()).collect();
    for cfg in &all {
        for key in [
            RTX,
            GB10,
            M4,
            "metal:Apple M4 Max",
            "metal:unknown",
            "cuda:unknown",
        ] {
            let got = judge_for_key(key, cfg);
            if matches!(cfg.label, "c_ce_adamw_relu_metrics" | "e3_ce_adam_gelu") {
                assert_eq!(got, Judge::LossGrad, "{key} {}", cfg.label);
            } else if (matches!(key, RTX | GB10)
                && matches!(
                    cfg.label,
                    "d_ce_sgd_relu_droplast_steplr"
                        | "h_ce_sgd_relu_restore_best"
                        | "e2_mse_sgd_sigmoid"
                ))
                || (key == M4
                    && matches!(
                        cfg.label,
                        "d_ce_sgd_relu_droplast_steplr" | "h_ce_sgd_relu_restore_best"
                    ))
            {
                assert_eq!(got, Judge::Req2, "{key} {}", cfg.label);
            } else {
                assert_eq!(got, Judge::Bits, "{key} {}", cfg.label);
            }
        }
        assert_eq!(judge_for(Device::Cpu, cfg), Judge::Bits, "{}", cfg.label);
    }
}

/// `LossGrad` は SGD・MSE の構成へ使えない（panic）。`Bits`・`Req2` は従来どおり全構成で使える。
#[test]
fn loss_grad_rejects_non_ce_adam_cfgs() {
    let panics = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
    let all: Vec<Cfg> = relu_cases().into_iter().chain(act_cases()).collect();
    for cfg in &all {
        assert_eq!(
            panics(&|| {
                Judge::LossGrad.modes(cfg);
            }),
            !is_ce_adam(cfg),
            "{}",
            cfg.label
        );
        assert_eq!(Judge::Bits.modes(cfg), (Mode::Bits, Mode::Bits));
        assert_eq!(Judge::Req2.modes(cfg), (Mode::Req2, Mode::Req2));
        if is_ce_adam(cfg) {
            assert_eq!(Judge::LossGrad.modes(cfg), (Mode::Observe, Mode::Req2));
        }
    }
}

/// `LossGrad` の合否: loss・勾配（`m_loss`）の REQ-2 外れ・NaN・inf は落とし、パラメータ由来（`m`）の外れ・
/// bit 不一致・NaN は落とさず出力だけ。1 ulp の差の loss・勾配は合格。
#[test]
fn loss_grad_fails_on_loss_or_grad_but_not_on_params() {
    let cfg = ce_adam_cfgs()[0];
    let (m, m_loss) = Judge::LossGrad.modes(&cfg);
    let fails = |loss: (f32, f32), grad: (f32, f32), param: (f32, f32)| -> usize {
        let mut rec = Rec::new("self-test", "cpu");
        rec.cmp("step_loss", m_loss, &[loss.0], &[loss.1]);
        rec.cmp("step_grad", m_loss, &[grad.0], &[grad.1]);
        rec.cmp("final_params", m, &[param.0], &[param.1]);
        rec.finish().len()
    };
    // パラメータだけの外れ・NaN・inf は合格（観測）。
    for param in [(1.0f32, 2.0f32), (f32::NAN, 1.0), (1.0, f32::INFINITY)] {
        assert_eq!(fails((1.0, 1.0), (0.5, 0.5), param), 0, "{param:?}");
    }
    // loss・勾配の外れ（非有限・NaN 同士・同符号の inf を含む）は不合格。
    for bad in [
        (1.0f32, 1.1f32),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
    ] {
        assert_eq!(fails(bad, (0.5, 0.5), (1.0, 1.0)), 1, "loss {bad:?}");
        assert_eq!(fails((1.0, 1.0), bad, (1.0, 1.0)), 1, "grad {bad:?}");
    }
    let near = f32::from_bits(1.0f32.to_bits() + 1);
    assert_eq!(fails((1.0, near), (1.0, near), (1.0, 1.0)), 0);
    // 従来の判定はパラメータの差で落ちる（緩和は LossGrad に閉じる）。
    for judge in [Judge::Bits, Judge::Req2] {
        let (pm, _) = judge.modes(&cfg);
        let mut rec = Rec::new("self-test", "cpu");
        rec.cmp("final_params", pm, &[1.0], &[2.0]);
        assert_eq!(rec.finish().len(), 1, "{judge:?}");
    }
}

/// 既定設定の fail-closed 前提検査（#4393。決定記録 §10）。GPU の実機テストは、TF32 等の opt-in と
/// CUDA Graph 学習の環境変数を使わない既定の設定で回す。設定されていれば（値が `0` でも）panic にし、
/// 別の設定で測った値を既定の parity として記録しない。
pub(super) fn assert_default_gpu_settings() {
    assert!(
        std::env::var_os("FANDHE_AI_CUDA_GRAPH_TRAIN").is_none(),
        "FANDHE_AI_CUDA_GRAPH_TRAIN が設定されている。既定の設定でのみ parity を測る"
    );
    assert_eq!(
        crate::cuda_gemm_precision(),
        crate::CudaGemmPrecision::Fp32Strict,
        "CUDA GEMM 精度が既定（Fp32Strict）ではない。既定の設定でのみ parity を測る"
    );
}

#[test]
fn quantity_class_separates_float_discrete_and_premise() {
    assert_eq!(quantity_class("loss", "cmp"), "ii");
    assert_eq!(quantity_class("final_params", "cmp"), "ii");
    assert_eq!(quantity_class("stopped_epoch", "exact"), "iii");
    assert_eq!(quantity_class("val_classes", "exact"), "iii");
    assert_eq!(quantity_class("ckpt_best_epoch", "record"), "iii");
    assert_eq!(quantity_class("history_len", "exact"), "pre");
    assert_eq!(quantity_class("ckpt_state_layout", "exact"), "pre");
    assert_eq!(quantity_class("predict_shape", "exact"), "pre");
    assert_eq!(quantity_class("es_fed_is_history_dev", "exact"), "pre");
    assert_eq!(quantity_class("val_accuracy_finite", "require"), "pre");
}

/// #4606: Sigmoid・GELU の構成を CPU の `fit_on` と同一デバイスの Tape 参照で全量 bit 一致させる
/// （Metal の構成表を CI で回す）。
#[test]
fn cpu_metal_act_cases_match_same_device_tape_reference_bit_exact() {
    for cfg in metal_act_cases() {
        run_metal_act_parity(Device::Cpu, cfg.label);
    }
}

/// #4606: Metal の活性化構成の判定。REQ-2 は CE かつ登録機材だけで、`LossGrad` にはならない。
#[test]
fn judge_for_metal_act_key_limits_req2_to_ce_on_registered_keys() {
    for cfg in metal_act_cases() {
        for key in [
            "metal:Apple M4",
            "metal:Apple M4 Max",
            "metal:unknown",
            "cpu",
        ] {
            let j = judge_for_metal_act_key(key, &cfg);
            assert_ne!(j, Judge::LossGrad, "{} {key}", cfg.label);
            let want = if cfg.ce && key == "metal:Apple M4" {
                Judge::Req2
            } else {
                Judge::Bits
            };
            assert_eq!(j, want, "{} {key}", cfg.label);
        }
    }
}

// ---------------------------------------------------------------- 実機テスト（#[ignore]）

// 実機テストは `#[ignore]`。理由は ignore 文字列として cargo の出力に出る。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(not(target_os = "macos"))]
mod cuda {
    use super::*;

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_same_device_tape_reference() {
        assert_default_gpu_settings();
        let mut cases = relu_cases();
        cases.extend(act_cases());
        run_tape_parity(Device::Cuda(0), &cases, 3);
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_cpu_fit_short_run() {
        assert_default_gpu_settings();
        let mut cases = relu_cases();
        cases.extend(act_cases());
        run_cpu_fit_parity(Device::Cuda(0), &cases, 3, false);
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn unobserved_readback_matches_observed_and_cpu_fit() {
        assert_default_gpu_settings();
        let mut cases = relu_cases();
        cases.extend(act_cases());
        run_readback_parity(Device::Cuda(0), &cases, 3);
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn long_run_observation() {
        assert_default_gpu_settings();
        run_cpu_fit_parity(Device::Cuda(0), &long_run_cases(), 30, true);
    }
}

// `Device::Metal` は macOS 限定の variant（`tensor-core::device`）のため Linux では Metal のテストを持たない。
// M1〜M5 は ReLU の構成だけ（事前登録の RULE を動かさない）。#4606 の Sigmoid・GELU は `act_` で始まる別の関数が見る
// （Tanh は所有者決定 #4602 で E1 が拒否する）。
#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    /// #4606: Sigmoid・GELU の Metal の `fit_on`（Dense 経路）を同一デバイスの Tape 参照と比べる。構成ごとに
    /// 関数を分け、1 構成の FAIL がほかの構成の測定を隠さないようにする。
    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::act_ -- --ignored --nocapture --test-threads=1"]
    fn act_fit_on_matches_same_device_tape_reference_sigmoid_mse() {
        assert_default_gpu_settings();
        run_metal_act_parity(Device::Metal, "e2_mse_sgd_sigmoid");
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::act_ -- --ignored --nocapture --test-threads=1"]
    fn act_fit_on_matches_same_device_tape_reference_gelu_mse() {
        assert_default_gpu_settings();
        run_metal_act_parity(Device::Metal, "m1_mse_sgd_gelu_shuffle");
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::act_ -- --ignored --nocapture --test-threads=1"]
    fn act_fit_on_matches_same_device_tape_reference_sigmoid_ce() {
        assert_default_gpu_settings();
        run_metal_act_parity(Device::Metal, "m2_ce_sgd_sigmoid_metrics_steplr");
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::act_ -- --ignored --nocapture --test-threads=1"]
    fn act_fit_on_matches_same_device_tape_reference_gelu_ce() {
        assert_default_gpu_settings();
        run_metal_act_parity(Device::Metal, "m3_ce_sgd_gelu_restore");
    }

    /// 補助: Sigmoid・GELU の構成の CPU `fit` との REQ-2 比較（M2 と同じ扱い）。
    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::act_ -- --ignored --nocapture --test-threads=1"]
    fn act_fit_on_matches_cpu_fit_short_run() {
        assert_default_gpu_settings();
        run_cpu_fit_parity(Device::Metal, &metal_act_cases(), 3, false);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_same_device_tape_reference() {
        assert_default_gpu_settings();
        let cases = relu_cases();
        run_tape_parity(Device::Metal, &cases, 3);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn fit_on_matches_cpu_fit_short_run() {
        assert_default_gpu_settings();
        let cases = relu_cases();
        run_cpu_fit_parity(Device::Metal, &cases, 3, false);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn unobserved_readback_matches_observed_and_cpu_fit() {
        assert_default_gpu_settings();
        run_readback_parity(Device::Metal, &relu_cases(), 3);
    }

    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378 -- --ignored --nocapture --test-threads=1"]
    fn long_run_observation() {
        assert_default_gpu_settings();
        run_cpu_fit_parity(Device::Metal, &long_run_cases(), 30, true);
    }

    /// `fit_on_with_callbacks` 1 回の転送・待ち回数の記録（#4393・§12。記録専用）。
    /// 窓は学習の呼び出しだけ（`FIT_WINDOW`）。`VAL_BATCH_LOG`・`TRAIN_STEP_GRAD_LOG`（デバイスの読み出しを
    /// 増やす観測）は無効にし、本番と同じ読み戻し構成で数える。上限との比較（`within`）は合否に使わない
    /// （新しい baseline にしない）。Metal は統合メモリのため回数とバイト数だけを出し、H2D の所要時間は出さない。
    #[test]
    #[ignore = "Metal 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4378::metal::fit_on_transfer_counts_are_recorded -- --ignored --exact --nocapture --test-threads=1"]
    fn fit_on_transfer_counts_are_recorded() {
        assert_default_gpu_settings();
        let _dev = DEVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _rng = rng_lock();
        if let Some(reason) = device_unavailable(Device::Metal) {
            undetermined(Device::Metal, &reason);
            return;
        }
        let fx = fixture();
        let picks = [
            "a_mse_sgd_relu_tail",
            "c_ce_adamw_relu_metrics",
            "g_mse_sgd_relu_restore_best",
        ];
        for cfg in relu_cases()
            .into_iter()
            .filter(|c| picks.contains(&c.label))
        {
            // (encode, command_buffers, waits, host_uploads, upload_bytes, host_downloads, download_bytes)
            type Snap = (usize, usize, usize, u64, u64, u64, u64);
            let snaps: Rc<RefCell<Vec<Snap>>> = Rc::new(RefCell::new(Vec::new()));
            let s2 = Rc::clone(&snaps);
            FIT_WINDOW.with(|w| {
                *w.borrow_mut() = Some(Box::new(move |_entering| {
                    let b = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
                        .expect("batch counters");
                    let f = fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot();
                    s2.borrow_mut().push((
                        b.encode_calls,
                        b.command_buffers,
                        b.wait_until_completed,
                        f.host_uploads,
                        f.upload_bytes,
                        f.host_downloads,
                        f.download_bytes,
                    ));
                }));
            });
            let o = fit_once(Some(Device::Metal), &cfg, &fx, 3, false, false);
            FIT_WINDOW.with(|w| *w.borrow_mut() = None);
            let snaps = snaps.borrow();
            assert_eq!(
                snaps.len(),
                2,
                "{}: 計数の窓の端が 2 回記録されていない",
                cfg.label
            );
            let (a, z) = (snaps[0], snaps[1]);
            let (encode, cmdbuf, waits) = (z.0 - a.0, z.1 - a.1, z.2 - a.2);
            let (h2d, d2h) = (z.3 - a.3, z.5 - a.5);
            let (upload_bytes, download_bytes) = (z.4 - a.4, z.6 - a.6);
            // 健全性だけを合否にする（カウンタが常に 0 を返す壊れ方の検出）。
            assert!(
                h2d > 0 && waits > 0,
                "{}: 転送・待ちが 1 回も数えられていない",
                cfg.label
            );
            // §12 の記号。
            let e = o.hist.loss.len();
            let bt = if cfg.drop_last {
                11 / 4
            } else {
                11usize.div_ceil(4)
            };
            let bv = if cfg.validation {
                6usize.div_ceil(4)
            } else {
                0
            };
            let p = o.params.len();
            let s_state = match cfg.opt {
                Optimizer::Sgd(_) => 0,
                _ => 2 * p,
            };
            let m = if cfg.metrics { 2 } else { 1 };
            // c_e: いずれかの callback が改善した epoch の数（和集合）。run_fit_on は shared_epoch_snapshot で
            // epoch ごとに 1 つのスナップショットを全 callback で共有するため、callback ごとの和では過大になる。
            let es_t: Vec<bool> = if cfg.restore {
                es_trace(&o.hist.loss, ES_PATIENCE, ES_MIN_DELTA).0
            } else {
                Vec::new()
            };
            let ck_t: Vec<bool> = o.save_trace.clone();
            let vm_t: Vec<bool> =
                accuracy_series(&o.hist.val_metrics).map_or_else(Vec::new, |a| max_trace(&a).0);
            let ce = (0..es_t.len().max(ck_t.len()).max(vm_t.len()))
                .filter(|&i| {
                    [&es_t, &ck_t, &vm_t]
                        .iter()
                        .any(|t| t.get(i).copied().unwrap_or(false))
                })
                .count();
            let bound_h2d = (p + s_state) + e * 2 * (bt + bv);
            let bound_d2h = e * (bt + bv * m) + p * ce + p + s_state;
            let bound_waits = e * (bt + bv * m) + ce + 1;
            let within =
                h2d as usize <= bound_h2d && d2h as usize <= bound_d2h && waits <= bound_waits;
            println!(
                "FIT_ON_TRANSFER case={} device={} section=total h2d={h2d} d2h={d2h} waits={waits} \
                 encode={encode} cmdbuf={cmdbuf} upload_bytes={} download_bytes={} bound_h2d={bound_h2d} \
                 bound_d2h={bound_d2h} bound_waits={bound_waits} E={e} Bt={bt} Bv={bv} P={p} S={s_state} \
                 m={m} ce={ce} within={within} verdict=observed",
                cfg.label,
                log_device(Device::Metal),
                upload_bytes,
                download_bytes,
            );
        }
    }
}
