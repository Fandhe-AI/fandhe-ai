//! CNN・Transformer の GPU `fit_on` parity テスト（決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §10・§12・§13・§17）。
//!
//! # 役割
//! `fit_on_cnn_tests_4494`・`fit_on_seq_layers_tests_4495`・`fit_on_mha_mix_tests_4536`・
//! `fit_on_cuda_seq_tests_4510` の独立した参照経路（A6: 4494 の `ref_run`、A7/M8: 4495 の
//! `tape_reference`）を呼び、`fit_on_parity_tests_4378` と同じ `Rec`（`FIT_ON_PARITY ... class=ii|iii|pre` 行）
//! で CNN・Transformer を 1 か所にまとめて比べる。合否基準（事前登録）は
//! `docs/perf/logs/gpu-fit-parity-4392/RULE-cnn-transformer-4523.txt`。実測値を持たない。
//!
//! # 構成
//! - 同一デバイスの Tape 参照との比較（既定 bit 一致。`REQ2_MEASURED_4523` に載った（機材キー, 構成）だけ REQ-2）。
//!   系列モデルは検証データつきで `val_loss`・検証 logits・step loss まで比べる。
//! - ホストの CPU `fit` との比較（短い学習は REQ-2 が合否、長い学習は観測のみ。決定 4）。
//! - 拒否の固定（CUDA の TEL・Mean・CNN／ノード経路の Adam・MHA／TEL 列の CE・TEL の Adam・Flatten→TEL・
//!   TEL／Flatten 計画の検証データ・Metal の Tanh）。
//!   GPU の部品がなく parity を測れないため、E1 が store 生成前に `Unsupported` で拒否し、パラメータが
//!   bit 不変であることだけを固定する。
//! - Metal の転送・待ち回数の記録（記録のみ。合否にしない）。CUDA の転送記録は本ファイルの範囲外（RULE 8）で、
//!   `crates/backend-cuda/src/fit_on_transfer_diag_tests_4601.rs` が記録する。
//!
//! CPU 版（CI で実行）と GPU 版（`#[ignore]`）は同じ本体を対象デバイスだけ替えて回す。公開の `fit_on` と
//! 観測用 `cfg(test)` ログだけを使い、`api_surface` が固定する内部入口名は書かない。
//!
//! 実行: `cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4523 -- --ignored --test-threads=1 --nocapture`

use super::fit_on_cnn_tests_4494::{
    BATCH, COMPOSITE, N_TRAIN, N_VAL, RefTarget, SEED as CNN_SEED, Setup, TEST_DEVICE, cnn,
    fit_on_run, images, loss_kind, mse_target, out_dim, ref_run,
};
use super::fit_on_loop::{TRAIN_BATCH_LOG, VAL_BATCH_LOG};
use super::fit_on_loop_tests_4376::{compiled, labels, rng_lock};
use super::fit_on_parity_tests_4378::{
    DEVICE_LOCK, Mode, Rec, assert_default_gpu_settings, assert_no_failures, classes_decidable,
    device_key, device_unavailable, log_device, undetermined,
};
use super::fit_on_seq_layers_tests_4495::{
    RefLayer, SEQ_TEST_DEVICE, fdata, flat, ids, model_a, model_b, params_bits_of, run,
    tape_reference,
};
use super::*;
use crate::optim::{AdamConfig, SgdConfig};

/// 学習バッチ列がそろわないときの撮り直し上限（他テストの RNG 消費で乱れうる。そろわなければ失敗）。
const RETRIES: usize = 16;

/// bit 一致が成り立たないと**この構成で実測して記録された**（機材キー, 構成名）の組。決定記録 §17 に
/// 「その機材・その構成（モデル・データ・シード・callback）で bit 不一致・REQ-2 全量合格」の記録があるものだけを
/// 人間の承認を経て足す。別機材・別構成の実測を流用しない（RULE 3）。
///
/// 登録根拠: 下の組は GB10・M4 の実測で `judge=bits` が FAIL、REQ-2 統一複合判定では外れ 0
/// （RULE `docs/perf/logs/gpu-fit-parity-4392/RULE-cnn-transformer-4523.txt` §6。CE が Tape と bit 一致しない場合は
/// 同一デバイスの Tape 参照と REQ-2 統一複合判定）。機材キーは `device_key()`（`fit_on_parity_tests_4378.rs`）の
/// 書式（ログ中の `_` 区切りは表示用）。MSE 構成は全量 bit 一致だったため登録しない。
///
/// 実測値（bit 不一致件数 / 総数・最大絶対誤差。REQ-2 外れはすべて 0）:
/// - GB10 `cnn_ce_val_acc_shuffle=false`: step_loss 5/9・final_params 7/116・val_logits 9/45、最大絶対誤差 1.19e-7（step_loss）。
/// - GB10 `seq_a_..._ce_val_shuffle=false`: step_loss 3/9・loss 1/3・val_loss 2/3・final_params 16/153・val_logits 3/54、最大絶対誤差 1.79e-7（val_logits）。
/// - M4 `cnn_ce_val_acc_shuffle=false`: step_loss 4/9・loss 1/3・val_loss 2/3・final_params 6/116・val_logits 12/45、最大絶対誤差 1.19e-7。
/// - M4 `seq_a_..._ce_val_shuffle=false`: step_loss 3/9・loss 1/3・val_loss 1/3・final_params 18/153・val_logits 5/54、最大絶対誤差 1.19e-7（val_logits）。
/// - GB10 `cnn_ce_val_acc_shuffle=true`: step_loss 3/9・loss 1/3・final_params 14/116・val_logits 20/45、最大絶対誤差 1.19e-7（step_loss・loss）。
/// - GB10 `seq_a_..._ce_val_shuffle=true`: step_loss 1/9・val_loss 1/3・final_params 24/153・val_logits 28/54、最大絶対誤差 1.34e-7（val_logits）。
/// - M4 `cnn_ce_val_acc_shuffle=true`: step_loss 7/9・loss 3/3・val_loss 2/3・final_params 11/116・val_logits 20/45、最大絶対誤差 1.19e-7。
/// - M4 `seq_a_..._ce_val_shuffle=true`: step_loss 3/9・loss 1/3・val_loss 3/3・final_params 28/153・val_logits 29/54、最大絶対誤差 1.49e-7（val_logits）。
///
/// TEL（#5319）: M4 の `tel_emb_flat_lin`・`tel_x2`・`tel_ln_tel`（各 `_mse_shuffle=false|true`）は、所有者承認
/// （#5319）の範囲で、Mac mini の実測で裏付けてからマージする前提の登録。CPU で同じ構成が REQ-2 だった
/// （skip 元より前にパラメータがあり、残差の勾配の結合順が Tape と違う。
/// `backend-cpu/tests/transformer_encoder_train_chain_parity.rs`）ことは根拠にしない。
/// Mac mini（M4）の実測（commit d947d1ed8・`--release`・`--test-threads=1`）で、いずれも `req2_fail = 0`。
/// final_params の bit 不一致件数（shuffle=false / true）と最大絶対誤差:
/// - `tel_emb_flat_lin`: 46 / 13・5.96e-8 / 1.49e-8
/// - `tel_x2`: 26 / 7・5.96e-8 / 7.45e-9
/// - `tel_ln_tel`: 1 / 4・4.66e-10 / 1.86e-9
///
/// 全量 bit 一致だった構成は登録から外す。
const REQ2_MEASURED_4523: &[(&str, &str)] = &[
    ("cuda:NVIDIA GB10:sm_121", "cnn_ce_val_acc_shuffle=false"),
    (
        "cuda:NVIDIA GB10:sm_121",
        "seq_a_emb_lin_ln_lin_ce_val_shuffle=false",
    ),
    ("metal:Apple M4", "cnn_ce_val_acc_shuffle=false"),
    (
        "metal:Apple M4",
        "seq_a_emb_lin_ln_lin_ce_val_shuffle=false",
    ),
    ("cuda:NVIDIA GB10:sm_121", "cnn_ce_val_acc_shuffle=true"),
    (
        "cuda:NVIDIA GB10:sm_121",
        "seq_a_emb_lin_ln_lin_ce_val_shuffle=true",
    ),
    ("metal:Apple M4", "cnn_ce_val_acc_shuffle=true"),
    ("metal:Apple M4", "seq_a_emb_lin_ln_lin_ce_val_shuffle=true"),
    ("metal:Apple M4", "tel_emb_flat_lin_mse_shuffle=false"),
    ("metal:Apple M4", "tel_emb_flat_lin_mse_shuffle=true"),
    ("metal:Apple M4", "tel_x2_mse_shuffle=false"),
    ("metal:Apple M4", "tel_x2_mse_shuffle=true"),
    ("metal:Apple M4", "tel_ln_tel_mse_shuffle=false"),
    ("metal:Apple M4", "tel_ln_tel_mse_shuffle=true"),
];

fn mode_for_key(key: &str, label: &str) -> Mode {
    mode_in(REQ2_MEASURED_4523, key, label)
}

/// 登録表 `table` に（機材キー, case ラベル）があれば Req2、なければ Bits。CNN・系列の両系統がこの 1 規則で引く。
fn mode_in(table: &[(&str, &str)], key: &str, label: &str) -> Mode {
    if table.contains(&(key, label)) {
        Mode::Req2
    } else {
        Mode::Bits
    }
}

fn mode_for(device: Device, label: &str) -> Mode {
    if device == Device::Cpu {
        return Mode::Bits;
    }
    mode_for_key(&device_key(device), label)
}

// ---------------------------------------------------------------- 正規化した結果

/// 参照・`fit_on`・ホスト `fit` の結果を同じ形に揃えたもの（比較器を 1 つにするため）。
struct Norm {
    batches: Vec<Vec<u32>>,
    step_loss: Vec<f32>,
    loss: Vec<f32>,
    val_loss: Vec<f32>,
    params: Vec<f32>,
    val_logits: Vec<Tensor<f32>>,
    /// epoch ごとの検証 accuracy（`Metrics::Accuracy` を指定した構成だけ `Some`。決定記録 §10 (iii)）。
    val_acc: Option<Vec<f32>>,
}

/// `History::val_metrics` から epoch ごとの accuracy を取り出す（指標なしなら `None`。未記録は NaN にして不一致で落とす）。
fn hist_accuracy(h: &History) -> Option<Vec<f32>> {
    (!h.val_metrics.is_empty()).then(|| {
        h.val_metrics
            .iter()
            .map(|m| m.accuracy.unwrap_or(f32::NAN))
            .collect()
    })
}

/// Tape 参照側の accuracy。実装の集計に頼らず、epoch ごとの検証 logits と検証ラベルから独立に求める
/// （検証は shuffle しないので、各 epoch の logits バッチを順に連結した行順がラベル順に一致する）。
fn independent_accuracy(logits: &[Tensor<f32>], labels: &[i32], epochs: usize) -> Vec<f32> {
    let per_epoch = logits.len() / epochs.max(1);
    logits
        .chunks(per_epoch.max(1))
        .map(|chunk| {
            let classes: Vec<i32> = chunk.iter().flat_map(argmax_classes).collect();
            let correct = classes.iter().zip(labels).filter(|(c, l)| c == l).count();
            (correct as f64 / labels.len().max(1) as f64) as f32
        })
        .collect()
}

fn flat_all(ts: &[Tensor<f32>]) -> Vec<f32> {
    ts.iter().flat_map(flat).collect()
}

fn argmax_classes(t: &Tensor<f32>) -> Vec<i32> {
    super::fit_on_cnn_tests_4494::argmax_rows(t)
}

/// 2 つの結果を量ごとに比べる。`same_device` が真のとき step loss も比べる（ホスト `fit` は step loss を持たない）。
/// `ce` が真のとき検証 logits の予測クラスを (iii) として比べる（`classes_decidable` が前提）。
fn compare(rec: &mut Rec, mode: Mode, same_device: bool, ce: bool, a: &Norm, b: &Norm) {
    rec.exact("train_batches_layout", &a.batches, &b.batches);
    rec.require("history_len", a.loss.len() == b.loss.len());
    rec.require(
        "val_batches_len_match",
        a.val_logits.len() == b.val_logits.len(),
    );
    rec.require(
        "val_loss_finite",
        a.val_loss.iter().chain(&b.val_loss).all(|v| v.is_finite()),
    );
    if same_device {
        rec.require(
            "step_loss_finite",
            !a.step_loss.is_empty() && a.step_loss.iter().all(|v| v.is_finite()),
        );
        rec.cmp("step_loss", mode, &a.step_loss, &b.step_loss);
    }
    rec.cmp("loss", mode, &a.loss, &b.loss);
    rec.cmp("val_loss", mode, &a.val_loss, &b.val_loss);
    rec.cmp("final_params", mode, &a.params, &b.params);
    let (la, lb) = (flat_all(&a.val_logits), flat_all(&b.val_logits));
    rec.cmp("val_logits", mode, &la, &lb);
    if ce && !a.val_logits.is_empty() && a.val_logits.len() == b.val_logits.len() {
        let premise = || {
            a.val_logits
                .iter()
                .zip(&b.val_logits)
                .all(|(x, r)| classes_decidable(x, r))
        };
        match (&a.val_acc, &b.val_acc) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                rec.require("val_accuracy_len", x.len() == y.len());
                if x.len() == y.len() {
                    // accuracy は epoch 集計なので、判定可能性も epoch ごとに見る（MLP ハーネスと同じ。
                    // 1 バッチでも判定不能な epoch だけ記録に留め、ほかの epoch の不一致は落とす）。
                    let epochs = x.len().max(1);
                    let per_epoch = (a.val_logits.len() / epochs).max(1);
                    let decidable = |k: usize| {
                        let lo = (k * per_epoch).min(a.val_logits.len());
                        let hi = (lo + per_epoch).min(a.val_logits.len());
                        a.val_logits[lo..hi]
                            .iter()
                            .zip(&b.val_logits[lo..hi])
                            .all(|(p, r)| classes_decidable(p, r))
                    };
                    let (mut da, mut db, mut ua, mut ub) = (vec![], vec![], vec![], vec![]);
                    for k in 0..x.len() {
                        if mode == Mode::Bits || decidable(k) {
                            da.push(x[k]);
                            db.push(y[k]);
                        } else {
                            ua.push(x[k]);
                            ub.push(y[k]);
                        }
                    }
                    rec.exact("val_accuracy", &da, &db);
                    if !ua.is_empty() {
                        rec.record("val_accuracy_undecidable_epochs", &ua, &ub);
                    }
                }
            }
            _ => rec.require("val_accuracy_presence", false),
        }
        let ca: Vec<Vec<i32>> = a.val_logits.iter().map(argmax_classes).collect();
        let cb: Vec<Vec<i32>> = b.val_logits.iter().map(argmax_classes).collect();
        rec.judged("val_classes", mode == Mode::Bits, premise, &ca, &cb);
    }
}

// ---------------------------------------------------------------- 実行ラッパー

/// このテストが切り替える thread-local（デバイス・比較モード）を抜けるときに既定へ戻す。
/// `--test-threads=1` では全テストが同一スレッドで動くため、戻さないと判定の緩みが後続へ漏れる（RULE 8 の根拠は #4510）。
struct DeviceGuard;

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        TEST_DEVICE.with(|d| d.set(Device::Cpu));
        SEQ_TEST_DEVICE.with(|d| d.set(Device::Cpu));
        COMPOSITE.with(|c| c.set(false));
    }
}

/// `device` で `f` を回す。GPU は機材の不在を事前に検出したときだけ判定不能として戻る（成功にしない）。
fn on_device(device: Device, f: impl FnOnce()) {
    // ロック順は 4378 の `DEVICE_LOCK` の定義どおり DEVICE → rng に固定する（#4649。逆順が混在すると
    // 並列実行で ABBA デッドロックする）。RNG ロックは std の Mutex で再入できないため、
    // 内側（`cnn_case` 等）では取らず、ここで 1 回だけ取る。
    let _l = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _r = rng_lock();
    if device != Device::Cpu {
        assert_default_gpu_settings();
        if let Some(reason) = device_unavailable(device) {
            undetermined(device, &reason);
            return;
        }
    }
    let _g = DeviceGuard;
    // 4494・4510 の比較モードは使わない（判定は `Mode` で `Rec` に渡す）。常に bit 一致の既定へ固定する。
    COMPOSITE.with(|c| c.set(false));
    TEST_DEVICE.with(|d| d.set(device));
    SEQ_TEST_DEVICE.with(|d| d.set(device));
    f();
}

fn current() -> Device {
    TEST_DEVICE.with(|d| d.get())
}

// ---------------------------------------------------------------- CNN

fn cnn_dev_norm(d: &super::fit_on_cnn_tests_4494::DevRun) -> Norm {
    Norm {
        batches: d.batches.clone(),
        step_loss: d.step_loss.clone(),
        loss: d.hist.loss.clone(),
        val_loss: d.hist.val_loss.clone(),
        params: flat_all(
            &d.model
                .trainable_parameters()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
        ),
        val_logits: d.val_log.iter().map(|v| v.logits.contiguous()).collect(),
        val_acc: hist_accuracy(&d.hist),
    }
}

fn cnn_ref_norm(r: &super::fit_on_cnn_tests_4494::RefRun) -> Norm {
    Norm {
        batches: r.batches.clone(),
        step_loss: r.step_loss.clone(),
        loss: r.loss.clone(),
        val_loss: r.val_loss.clone(),
        params: r
            .epoch_params
            .last()
            .map(|p| flat_all(p))
            .unwrap_or_default(),
        val_logits: r.val_logits.clone(),
        val_acc: None,
    }
}

/// ホストの CPU `fit` を `Setup` と同じ条件（StepLr なし）で回す。
fn cnn_host_norm<T: RefTarget>(s: &Setup<'_, T>, metrics: &[Metrics]) -> Norm {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    VAL_BATCH_LOG.with(|l| *l.borrow_mut() = s.val.is_some().then(Vec::new));
    crate::manual_seed(CNN_SEED);
    let mut model = compiled(
        cnn(out_dim::<T>()),
        Optimizer::Sgd(SgdConfig::new(0.05)),
        loss_kind::<T>(),
    );
    let cfg = FitConfig::new(s.epochs, BATCH).shuffle(s.shuffle);
    let hist = model
        .fit_with_metrics(s.x, s.y, cfg, s.val, &mut [], metrics)
        .expect("host fit");
    let val_acc = hist_accuracy(&hist);
    Norm {
        batches: TRAIN_BATCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        step_loss: Vec::new(),
        loss: hist.loss,
        val_loss: hist.val_loss,
        params: flat_all(
            &model
                .trainable_parameters()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
        ),
        val_logits: VAL_BATCH_LOG
            .with(|l| l.borrow_mut().take().unwrap_or_default())
            .iter()
            .map(|v| v.logits.contiguous())
            .collect(),
        val_acc,
    }
}

/// CNN の 1 構成。`kind` は比較の相手（同一デバイス参照・ホスト fit・長い学習の観測）。
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Tape,
    CpuFit,
    LongRun,
}

fn cnn_case<T: RefTarget>(
    label: &str,
    s: &Setup<'_, T>,
    metrics: &[Metrics],
    val_labels: Option<&[i32]>,
    kind: Kind,
) {
    let device = current();
    for _ in 0..RETRIES {
        let d = fit_on_run(s, vec![], metrics).expect("fit_on");
        let (mode, same, other) = match kind {
            Kind::Tape => {
                let mut r = cnn_ref_norm(&ref_run(s));
                // Tape 参照の accuracy は、検証ラベルと logits から独立に求める。
                if let Some(l) = val_labels.filter(|_| metrics.contains(&Metrics::Accuracy)) {
                    r.val_acc = Some(independent_accuracy(&r.val_logits, l, s.epochs));
                }
                (mode_for(device, label), true, r)
            }
            Kind::CpuFit | Kind::LongRun => (Mode::Req2, false, cnn_host_norm(s, metrics)),
        };
        let dn = cnn_dev_norm(&d);
        if dn.batches != other.batches {
            continue;
        }
        let mut rec = Rec::new(label, &log_device(device)).observing(kind == Kind::LongRun);
        compare(&mut rec, mode, same, T::CE, &dn, &other);
        assert_no_failures(&rec.finish());
        return;
    }
    panic!("{label}: {RETRIES} 回撮り直しても学習バッチ列がそろわなかった（比較できていない）");
}

fn run_cnn_cases(kind: Kind) {
    let epochs = if kind == Kind::LongRun { 15 } else { 3 };
    let x = images(N_TRAIN, 0.0);
    let xv = images(N_VAL, 2.5);
    let (ym, yvm) = (mse_target(N_TRAIN, 2, 0.3), mse_target(N_VAL, 2, 0.9));
    let (yc, yvc) = (labels(N_TRAIN, 3), labels(N_VAL, 3));
    for shuffle in [false, true] {
        let tag = format!("shuffle={shuffle}");
        let mk = |val: bool| Setup::<f32> {
            x: &x,
            y: &ym,
            val: val.then_some((&xv, &yvm)),
            shuffle,
            step_lr: false,
            epochs,
        };
        cnn_case(&format!("cnn_mse_{tag}"), &mk(false), &[], None, kind);
        cnn_case(&format!("cnn_mse_val_{tag}"), &mk(true), &[], None, kind);
        let sc = Setup::<i32> {
            x: &x,
            y: &yc,
            val: Some((&xv, &yvc)),
            shuffle,
            step_lr: false,
            epochs,
        };
        cnn_case(
            &format!("cnn_ce_val_acc_{tag}"),
            &sc,
            &[Metrics::Accuracy],
            Some(yvc.as_slice().expect("labels contiguous")),
            kind,
        );
    }
}

// ---------------------------------------------------------------- 系列（Transformer 段階 3）

fn seq_dev_norm(o: &super::fit_on_seq_layers_tests_4495::Out) -> Norm {
    Norm {
        batches: o.batches.clone(),
        step_loss: o.step_losses.clone(),
        loss: o.history.loss.clone(),
        val_loss: o.history.val_loss.clone(),
        params: flat_all(&o.params),
        val_logits: o.val.iter().map(|v| v.logits.contiguous()).collect(),
        val_acc: hist_accuracy(&o.history),
    }
}

fn seq_tape_norm(r: &super::fit_on_seq_layers_tests_4495::TapeRunResult) -> Norm {
    Norm {
        batches: r.batches.clone(),
        step_loss: r.step_loss.clone(),
        loss: r.loss.clone(),
        val_loss: r.val_loss.clone(),
        params: flat_all(&r.params),
        val_logits: r.val_logits.iter().map(|t| t.contiguous()).collect(),
        val_acc: None,
    }
}

/// 系列の 1 構成を `kind` の相手と比べる。`label` は shuffle 修飾つきで REQ2 登録の鍵にもなる。`ce` は CE（予測クラスを (iii) として比べる）か。
#[allow(clippy::too_many_arguments)]
fn seq_case<T: FitTarget>(
    label: &str,
    build: fn() -> Sequential,
    spec: &[RefLayer],
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: Option<(&Tensor<f32>, &Tensor<T>)>,
    cfg: FitConfig,
    kind: Kind,
) {
    let device = current();
    let ce = loss == Loss::CrossEntropy;
    for _ in 0..RETRIES {
        let d = run(true, build, loss, x, y, val, cfg, &mut [], &[]).expect("fit_on");
        let (mode, same, other) = match kind {
            Kind::Tape => (
                mode_for(device, label),
                true,
                seq_tape_norm(&tape_reference(build, spec, loss, x, y, val, cfg)),
            ),
            Kind::CpuFit | Kind::LongRun => (
                Mode::Req2,
                false,
                seq_dev_norm(&run(false, build, loss, x, y, val, cfg, &mut [], &[]).expect("fit")),
            ),
        };
        let dn = seq_dev_norm(&d);
        if dn.batches != other.batches {
            continue;
        }
        let mut rec = Rec::new(label, &log_device(device)).observing(kind == Kind::LongRun);
        compare(&mut rec, mode, same, ce, &dn, &other);
        assert_no_failures(&rec.finish());
        return;
    }
    panic!("{label}: {RETRIES} 回撮り直しても学習バッチ列がそろわなかった（比較できていない）");
}

fn emb_mha_layer_norm() -> Sequential {
    super::fit_on_mha_mix_tests_4536::emb_mha_layer_norm()
}

fn emb_mha_flatten_linear() -> Sequential {
    super::fit_on_mha_mix_tests_4536::emb_mha_flatten_linear()
}

fn mha_mha() -> Sequential {
    Sequential::new()
        .add_multihead_attention(4, 2, 131)
        .unwrap()
        .add_multihead_attention(4, 2, 132)
        .unwrap()
}

fn run_seq_cases(kind: Kind) {
    use RefLayer::*;
    let epochs = if kind == Kind::LongRun { 15 } else { 3 };
    for shuffle in [false, true] {
        let cfg = FitConfig::new(epochs, 4).shuffle(shuffle);
        let tag = format!("shuffle={shuffle}");
        // A: Embedding → Linear(ReLU) → LayerNorm → Linear の CE・検証つき。
        seq_case(
            &format!("seq_a_emb_lin_ln_lin_ce_val_{tag}"),
            model_a,
            &[Emb(None), Lin, Relu, Ln(1e-5), Lin],
            Loss::CrossEntropy,
            &ids(&[11], 0),
            &labels(11, 3),
            Some((&ids(&[6], 3), &labels(6, 3))),
            cfg,
            kind,
        );
        // B: Embedding → LayerNorm → LayerNorm の系列 MSE・検証つき。
        seq_case(
            &format!("seq_b_emb_ln_ln_mse_val_{tag}"),
            model_b,
            &[Emb(Some(0)), Ln(1e-5), Ln(1e-3)],
            Loss::Mse,
            &ids(&[11, 3], 2),
            &fdata(&[11, 3, 4], 0.2),
            Some((&ids(&[6, 3], 4), &fdata(&[6, 3, 4], 0.6))),
            cfg,
            kind,
        );
        // D: MHA → MHA の MSE・検証つき。
        seq_case(
            &format!("seq_d_mha_mha_mse_val_{tag}"),
            mha_mha,
            &[Mha(2), Mha(2)],
            Loss::Mse,
            &fdata(&[11, 3, 4], 0.1),
            &fdata(&[11, 3, 4], 0.2),
            Some((&fdata(&[6, 3, 4], 0.3), &fdata(&[6, 3, 4], 0.4))),
            cfg,
            kind,
        );
        // 4536: Embedding → MHA → LayerNorm の MSE・検証つき。
        seq_case(
            &format!("mix_emb_mha_ln_mse_val_{tag}"),
            emb_mha_layer_norm,
            &[Emb(None), Mha(2), Ln(1e-5)],
            Loss::Mse,
            &ids(&[11, 3], 2),
            &fdata(&[11, 3, 4], 0.2),
            Some((&ids(&[6, 3], 3), &fdata(&[6, 3, 4], 0.3))),
            cfg,
            kind,
        );
        // 4536: Embedding → MHA → Flatten → Linear の MSE（Flatten を含むため検証データなし）。
        seq_case(
            &format!("mix_emb_mha_flat_lin_mse_{tag}"),
            emb_mha_flatten_linear,
            &[Emb(Some(0)), Mha(2), Flatten, Lin],
            Loss::Mse,
            &ids(&[11, 3], 0),
            &fdata(&[11, 4], 0.1),
            None,
            cfg,
            kind,
        );
    }
}

// ---------------------------------------------------------------- 系列（TransformerEncoderLayer）

fn tel_only() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(4, 2, 8, 401)
        .unwrap()
}

fn tel_flat_linear() -> Sequential {
    tel_only().add_flatten(1, 2).add_linear(12, 2, 406).unwrap()
}

fn tel_flat_mlp() -> Sequential {
    tel_only()
        .add_flatten(1, 2)
        .add_linear(12, 6, 452)
        .unwrap()
        .add_relu()
        .add_linear(6, 2, 453)
        .unwrap()
}

fn emb_tel_flat_linear() -> Sequential {
    Sequential::new()
        .add_embedding(9, 4, None, 461)
        .unwrap()
        .add_transformer_encoder(4, 2, 8, 462)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(12, 2, 463)
        .unwrap()
}

fn tel_tel() -> Sequential {
    tel_only().add_transformer_encoder(4, 2, 8, 472).unwrap()
}

fn layer_norm_tel() -> Sequential {
    Sequential::new()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_transformer_encoder(4, 2, 8, 481)
        .unwrap()
}

/// TEL の構成名。先頭 3 つは skip 元より前にパラメータがなく、CPU では Tape と bit 一致する
/// （`backend-cpu/tests/transformer_encoder_train_chain_parity.rs`）。残りは skip 元より前にパラメータがあり、
/// 残差の勾配の結合順が Tape と違うため CPU でも bit 一致しない（REQ-2 で比べる）。
const TEL_LEADING: [&str; 3] = ["tel_only", "tel_flat_lin", "tel_flat_mlp"];
const TEL_UPSTREAM: [&str; 3] = ["tel_emb_flat_lin", "tel_x2", "tel_ln_tel"];

/// TEL の構成のうち `names` に載るものを、MSE・SGD・検証データなし（残差を eval チェーンが受けないため）で
/// shuffle あり・なしの両方、`kind` の相手と比べる。ラベルは `{name}_mse_shuffle=..` で REQ2 登録の鍵にもなる。
fn run_tel_cases(kind: Kind, names: &[&str]) {
    use RefLayer::*;
    let epochs = if kind == Kind::LongRun { 15 } else { 3 };
    let seq = fdata(&[11, 3, 4], 0.1);
    let seq_y = fdata(&[11, 3, 4], 0.2);
    let cls_y = fdata(&[11, 2], 0.3);
    type Case<'a> = (
        &'static str,
        fn() -> Sequential,
        Vec<RefLayer>,
        Tensor<f32>,
        &'a Tensor<f32>,
    );
    let ids_x = ids(&[11, 3], 0);
    let cases: Vec<Case<'_>> = vec![
        ("tel_only", tel_only, vec![Tel(2)], seq.clone(), &seq_y),
        (
            "tel_flat_lin",
            tel_flat_linear,
            vec![Tel(2), Flatten, Lin],
            seq.clone(),
            &cls_y,
        ),
        (
            "tel_flat_mlp",
            tel_flat_mlp,
            vec![Tel(2), Flatten, Lin, Relu, Lin],
            seq.clone(),
            &cls_y,
        ),
        (
            "tel_emb_flat_lin",
            emb_tel_flat_linear,
            vec![Emb(None), Tel(2), Flatten, Lin],
            ids_x,
            &cls_y,
        ),
        ("tel_x2", tel_tel, vec![Tel(2), Tel(2)], seq.clone(), &seq_y),
        (
            "tel_ln_tel",
            layer_norm_tel,
            vec![Ln(1e-5), Tel(2)],
            seq.clone(),
            &seq_y,
        ),
    ];
    for (name, build, spec, x, y) in &cases {
        if !names.contains(name) {
            continue;
        }
        for shuffle in [false, true] {
            seq_case(
                &format!("{name}_mse_shuffle={shuffle}"),
                *build,
                spec,
                Loss::Mse,
                x,
                y,
                None,
                FitConfig::new(epochs, 4).shuffle(shuffle),
                kind,
            );
        }
    }
}

// ---------------------------------------------------------------- 拒否の固定

/// 1 件の拒否: モデル・損失・optimizer・入力・検証データの有無と、期待する拒否が GPU 限定か。
struct Reject {
    name: &'static str,
    /// CPU が受理する構成（CPU の CI 版では回さない）。
    gpu_only: bool,
    /// Metal だけが拒否する構成（CUDA では回さない）。
    metal_only: bool,
    /// CUDA（・ROCm）だけが拒否する構成（Metal では回さない。Metal は受理する）。
    cuda_only: bool,
    model: Sequential,
    opt: Optimizer,
    loss: Loss,
    x: Tensor<f32>,
    y: RejectY,
    val: bool,
}

enum RejectY {
    F(Tensor<f32>),
    I(Tensor<i32>),
}

fn reject_table() -> Vec<Reject> {
    let sgd = || Optimizer::Sgd(SgdConfig::new(0.05));
    let seq_x = fdata(&[8, 3, 4], 0.1);
    let tel = tel_only;
    let tel_flat_lin = tel_flat_linear;
    let mha_flat = || {
        Sequential::new()
            .add_multihead_attention(4, 2, 411)
            .unwrap()
            .add_flatten(1, 2)
            .add_linear(12, 3, 412)
            .unwrap()
    };
    vec![
        Reject {
            name: "rejected_transformer_encoder",
            gpu_only: true,
            metal_only: false,
            cuda_only: true,
            model: tel(),
            opt: sgd(),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 3, 4], 0.2)),
            val: false,
        },
        Reject {
            name: "rejected_mean",
            gpu_only: true,
            metal_only: false,
            cuda_only: false,
            model: Sequential::new()
                .add_multihead_attention(4, 2, 421)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_linear(4, 2, 422)
                .unwrap(),
            opt: sgd(),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 2], 0.2)),
            val: false,
        },
        Reject {
            name: "rejected_cnn_adam",
            gpu_only: true,
            metal_only: false,
            cuda_only: false,
            model: cnn(2),
            opt: Optimizer::Adam(AdamConfig::default()),
            loss: Loss::Mse,
            x: images(8, 0.0),
            y: RejectY::F(mse_target(8, 2, 0.3)),
            val: false,
        },
        Reject {
            name: "rejected_mha_ce",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: mha_flat(),
            opt: sgd(),
            loss: Loss::CrossEntropy,
            x: seq_x.clone(),
            y: RejectY::I(labels(8, 3)),
            val: false,
        },
        Reject {
            name: "rejected_flatten_val",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: mha_flat(),
            opt: sgd(),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 3], 0.2)),
            val: true,
        },
        Reject {
            name: "rejected_tel_val",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: tel(),
            opt: sgd(),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 3, 4], 0.2)),
            val: true,
        },
        Reject {
            name: "rejected_tel_ce",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: tel_flat_lin(),
            opt: sgd(),
            loss: Loss::CrossEntropy,
            x: seq_x.clone(),
            y: RejectY::I(labels(8, 2)),
            val: false,
        },
        Reject {
            name: "rejected_tel_adam",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: tel_flat_lin(),
            opt: Optimizer::Adam(AdamConfig::default()),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 2], 0.2)),
            val: false,
        },
        Reject {
            name: "rejected_flatten_tel",
            gpu_only: false,
            metal_only: false,
            cuda_only: false,
            model: Sequential::new()
                .add_multihead_attention(4, 2, 441)
                .unwrap()
                .add_flatten(1, 2)
                .add_transformer_encoder(12, 2, 8, 442)
                .unwrap(),
            opt: sgd(),
            loss: Loss::Mse,
            x: seq_x.clone(),
            y: RejectY::F(fdata(&[8, 12], 0.2)),
            val: false,
        },
        Reject {
            name: "rejected_metal_activation",
            gpu_only: true,
            metal_only: true,
            cuda_only: false,
            model: Sequential::new()
                .add_layer_norm(4, 1e-5)
                .unwrap()
                .add_linear(4, 6, 431)
                .unwrap()
                .add_tanh()
                .add_linear(6, 2, 432)
                .unwrap(),
            opt: sgd(),
            loss: Loss::Mse,
            x: fdata(&[8, 3, 4], 0.4),
            y: RejectY::F(fdata(&[8, 3, 2], 0.5)),
            val: false,
        },
    ]
}

/// `device` で表の拒否が store 生成前に `Unsupported` となり、パラメータが bit 不変であることを固定する。
fn run_rejections(device: Device) {
    let mut failures = Vec::new();
    for r in reject_table() {
        if device == Device::Cpu && r.gpu_only {
            continue;
        }
        if r.metal_only && !device_name_is_metal(device) {
            continue;
        }
        if r.cuda_only && device_name_is_metal(device) {
            continue;
        }
        let Reject {
            name,
            model,
            opt,
            loss,
            x,
            y,
            val,
            ..
        } = r;
        let mut m = compiled(model, opt, loss);
        let before = params_bits_of(&m);
        let cfg = FitConfig::new(1, 4);
        let res = match &y {
            RejectY::F(y) => {
                let v = val.then(|| (x.clone(), y.clone()));
                m.fit_on_with_callbacks(
                    device,
                    &x,
                    y,
                    cfg,
                    v.as_ref().map(|(a, b)| (a, b)),
                    &mut [],
                    &[],
                )
            }
            RejectY::I(y) => {
                let v = val.then(|| (x.clone(), y.clone()));
                m.fit_on_with_callbacks(
                    device,
                    &x,
                    y,
                    cfg,
                    v.as_ref().map(|(a, b)| (a, b)),
                    &mut [],
                    &[],
                )
            }
        };
        let rejected = matches!(
            res,
            Err(AutodiffError::Backend(BackendError::Unsupported(_)))
        );
        let unchanged = params_bits_of(&m) == before;
        println!(
            "FIT_ON_PARITY case={name} device={} quantity={name} judge=require verdict={} holds={} class=pre",
            log_device(device),
            if rejected && unchanged {
                "pass"
            } else {
                "FAIL"
            },
            rejected && unchanged
        );
        if !(rejected && unchanged) {
            failures.push(format!("{name}: rejected={rejected} unchanged={unchanged}"));
        }
    }
    assert_no_failures(&failures);
}

fn device_name_is_metal(device: Device) -> bool {
    #[cfg(target_os = "macos")]
    {
        device == Device::Metal
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = device;
        false
    }
}

// ---------------------------------------------------------------- 転送回数の上限（§12）

/// §12 の記号から転送・待ち回数の上限を求める（記録の参考。合否に使わない）。`(bound_h2d, bound_d2h, bound_waits)`。
/// 式は #4378 の Metal 転送記録と同じ（e=epoch 数・bt/bv=学習／検証バッチ数・p=パラメータ数・
/// s=optimizer 状態数・m=検証 1 バッチあたりの読み出し回数・ce=いずれかの callback が改善した epoch 数）。
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn transfer_bounds(
    e: usize,
    bt: usize,
    bv: usize,
    p: usize,
    s: usize,
    m: usize,
    ce: usize,
) -> (usize, usize, usize) {
    (
        (p + s) + e * 2 * (bt + bv),
        e * (bt + bv * m) + p * ce + p + s,
        e * (bt + bv * m) + ce + 1,
    )
}

// ---------------------------------------------------------------- CPU（CI で実行）

#[test]
fn cpu_cnn_fit_on_matches_same_device_tape_reference_bit_exact() {
    on_device(Device::Cpu, || run_cnn_cases(Kind::Tape));
}

#[test]
fn cpu_seq_fit_on_matches_same_device_tape_reference_bit_exact() {
    on_device(Device::Cpu, || run_seq_cases(Kind::Tape));
}

/// TEL の Tape 参照（`RefLayer::Tel`）の結線を CI で固定する: skip 元より前にパラメータがない 3 構成は bit 一致。
#[test]
fn cpu_tel_fit_on_matches_same_device_tape_reference_bit_exact() {
    on_device(Device::Cpu, || run_tel_cases(Kind::Tape, &TEL_LEADING));
}

#[test]
fn cpu_tel_fit_on_matches_cpu_fit_short_run() {
    on_device(Device::Cpu, || {
        run_tel_cases(Kind::CpuFit, &TEL_LEADING);
        run_tel_cases(Kind::CpuFit, &TEL_UPSTREAM);
    });
}

#[test]
fn cpu_cnn_fit_on_matches_cpu_fit_short_run() {
    on_device(Device::Cpu, || run_cnn_cases(Kind::CpuFit));
}

#[test]
fn cpu_seq_fit_on_matches_cpu_fit_short_run() {
    on_device(Device::Cpu, || run_seq_cases(Kind::CpuFit));
}

#[test]
fn cpu_long_run_observation() {
    on_device(Device::Cpu, || {
        run_cnn_cases(Kind::LongRun);
        run_seq_cases(Kind::LongRun);
    });
}

#[test]
fn cpu_rejections_that_hold_on_every_device_are_fixed() {
    on_device(Device::Cpu, || run_rejections(Device::Cpu));
}

#[test]
fn req2_measured_table_is_fixed_to_recorded_pairs_and_other_keys_default_to_bits() {
    // 登録は実測記録済みの 8 組と、TEL（#5319）の M4 の 6 組だけ（足す・外すは人間の承認。RULE 6）。
    let expected: [(&str, &str); 14] = [
        ("cuda:NVIDIA GB10:sm_121", "cnn_ce_val_acc_shuffle=false"),
        (
            "cuda:NVIDIA GB10:sm_121",
            "seq_a_emb_lin_ln_lin_ce_val_shuffle=false",
        ),
        ("metal:Apple M4", "cnn_ce_val_acc_shuffle=false"),
        (
            "metal:Apple M4",
            "seq_a_emb_lin_ln_lin_ce_val_shuffle=false",
        ),
        ("cuda:NVIDIA GB10:sm_121", "cnn_ce_val_acc_shuffle=true"),
        (
            "cuda:NVIDIA GB10:sm_121",
            "seq_a_emb_lin_ln_lin_ce_val_shuffle=true",
        ),
        ("metal:Apple M4", "cnn_ce_val_acc_shuffle=true"),
        ("metal:Apple M4", "seq_a_emb_lin_ln_lin_ce_val_shuffle=true"),
        ("metal:Apple M4", "tel_emb_flat_lin_mse_shuffle=false"),
        ("metal:Apple M4", "tel_emb_flat_lin_mse_shuffle=true"),
        ("metal:Apple M4", "tel_x2_mse_shuffle=false"),
        ("metal:Apple M4", "tel_x2_mse_shuffle=true"),
        ("metal:Apple M4", "tel_ln_tel_mse_shuffle=false"),
        ("metal:Apple M4", "tel_ln_tel_mse_shuffle=true"),
    ];
    assert_eq!(REQ2_MEASURED_4523, &expected[..]);
    for (key, label) in expected {
        assert_eq!(mode_for_key(key, label), Mode::Req2, "{key} {label}");
    }
    // MSE 構成は全量 bit 一致のため登録しない。
    // TEL は skip 元より前にパラメータがない 3 構成を登録しない（CPU で bit 一致）。GB10 も登録しない。
    for label in ["tel_only", "tel_flat_lin", "tel_flat_mlp"] {
        for shuffle in [false, true] {
            let label = format!("{label}_mse_shuffle={shuffle}");
            assert_eq!(
                mode_for_key("metal:Apple M4", &label),
                Mode::Bits,
                "{label}"
            );
        }
    }
    for label in ["tel_emb_flat_lin", "tel_x2", "tel_ln_tel"] {
        for shuffle in [false, true] {
            let label = format!("{label}_mse_shuffle={shuffle}");
            assert_eq!(
                mode_for_key("metal:Apple M4", &label),
                Mode::Req2,
                "{label}"
            );
            assert_eq!(
                mode_for_key("cuda:NVIDIA GB10:sm_121", &label),
                Mode::Bits,
                "{label}"
            );
        }
    }
    for key in ["cuda:NVIDIA GB10:sm_121", "metal:Apple M4"] {
        assert_eq!(mode_for_key(key, "cnn_mse_shuffle=false"), Mode::Bits);
        assert_eq!(mode_for_key(key, "cnn_mse_val_shuffle=false"), Mode::Bits);
    }
    // 未実測の機材（RTX 3060・M4 Max・unknown）は全構成で Bits のまま。
    for key in [
        "cuda:NVIDIA GeForce RTX 3060:sm_86",
        "cuda:unknown",
        "metal:Apple M4 Max",
        "metal:unknown",
    ] {
        for (_, label) in expected {
            assert_eq!(mode_for_key(key, label), Mode::Bits, "{key} {label}");
        }
    }
    assert_eq!(
        mode_for(Device::Cpu, "cnn_ce_val_acc_shuffle=false"),
        Mode::Bits
    );
    // 登録表に載せた鍵だけが Req2 になる（鍵の食い違いで黙って Bits に留まらない）。
    assert_eq!(mode_in(&[("k", "l")], "k", "l"), Mode::Req2);
}

#[test]
fn comparator_fails_on_a_single_bit_difference_in_bits_mode() {
    let base = Norm {
        batches: vec![vec![1]],
        step_loss: vec![0.5],
        loss: vec![0.5],
        val_loss: vec![0.25],
        params: vec![1.0, 2.0],
        val_logits: vec![Tensor::new(vec![0.1, 0.9], &[1, 2]).unwrap()],
        val_acc: Some(vec![1.0]),
    };
    let same = Norm {
        batches: base.batches.clone(),
        step_loss: base.step_loss.clone(),
        loss: base.loss.clone(),
        val_loss: base.val_loss.clone(),
        params: base.params.clone(),
        val_logits: base.val_logits.clone(),
        val_acc: base.val_acc.clone(),
    };
    let mut ok = Rec::new("self_test_same", "cpu");
    compare(&mut ok, Mode::Bits, true, true, &base, &same);
    assert!(ok.finish().is_empty());
    let mut off = same;
    off.params[1] = f32::from_bits(2.0f32.to_bits() + 1);
    let mut bad = Rec::new("self_test_bit", "cpu");
    compare(&mut bad, Mode::Bits, true, true, &base, &off);
    assert!(
        !bad.finish().is_empty(),
        "1 bit の差が bits 判定で不合格にならない"
    );
    // accuracy の 1 値の差も bits 判定で不合格になる（val_metrics を直接比べている）。
    let mut acc_off = Norm {
        batches: base.batches.clone(),
        step_loss: base.step_loss.clone(),
        loss: base.loss.clone(),
        val_loss: base.val_loss.clone(),
        params: base.params.clone(),
        val_logits: base.val_logits.clone(),
        val_acc: Some(vec![0.5]),
    };
    let mut acc = Rec::new("self_test_acc", "cpu");
    compare(&mut acc, Mode::Bits, true, true, &base, &acc_off);
    assert!(!acc.finish().is_empty(), "accuracy の差が検出されない");
    acc_off.val_acc = None;
    let mut missing = Rec::new("self_test_acc_missing", "cpu");
    compare(&mut missing, Mode::Bits, true, true, &base, &acc_off);
    assert!(
        !missing.finish().is_empty(),
        "accuracy の欠落が検出されない"
    );
    // 同じ差でも Req2 なら通る（判定の使い分けが効いている）。
    let mut req2 = Rec::new("self_test_req2", "cpu");
    compare(&mut req2, Mode::Req2, true, true, &base, &off);
    assert!(req2.finish().is_empty());
}

#[test]
fn transfer_bounds_follow_section_12() {
    // e=3・bt=3・bv=2・p=4・s=0・m=2・ce=1。
    assert_eq!(
        transfer_bounds(3, 3, 2, 4, 0, 2, 1),
        (4 + 30, 3 * 7 + 4 + 4, 3 * 7 + 2)
    );
}

// ---------------------------------------------------------------- CUDA 実機（#[ignore]）

// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(not(target_os = "macos"))]
mod cuda {
    use super::*;

    const RUN: &str = "cargo test -p fandhe-ai --release --lib compat::training::fit_on_parity_tests_4523::cuda -- --ignored --nocapture --test-threads=1";

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4523::cuda -- --ignored --test-threads=1"]
    fn same_device_tape_cnn() {
        let _ = RUN;
        on_device(Device::Cuda(0), || run_cnn_cases(Kind::Tape));
    }

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。"]
    fn same_device_tape_seq() {
        on_device(Device::Cuda(0), || run_seq_cases(Kind::Tape));
    }

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。"]
    fn cpu_fit_short_run() {
        on_device(Device::Cuda(0), || {
            run_cnn_cases(Kind::CpuFit);
            run_seq_cases(Kind::CpuFit);
        });
    }

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。"]
    fn long_run_observation() {
        on_device(Device::Cuda(0), || {
            run_cnn_cases(Kind::LongRun);
            run_seq_cases(Kind::LongRun);
        });
    }

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。"]
    fn rejections_are_fixed() {
        on_device(Device::Cuda(0), || run_rejections(Device::Cuda(0)));
    }
}

// ---------------------------------------------------------------- Metal 実機（#[ignore]）

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use std::cell::RefCell;

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_parity_tests_4523::metal -- --ignored --test-threads=1"]
    fn same_device_tape_cnn() {
        on_device(Device::Metal, || run_cnn_cases(Kind::Tape));
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn same_device_tape_seq() {
        on_device(Device::Metal, || run_seq_cases(Kind::Tape));
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn cpu_fit_short_run() {
        on_device(Device::Metal, || {
            run_cnn_cases(Kind::CpuFit);
            run_seq_cases(Kind::CpuFit);
        });
    }

    /// TEL: skip 元より前にパラメータがない 3 構成。CPU は Tape と bit 一致するため bit 一致を期待する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn same_device_tape_tel_leading() {
        on_device(Device::Metal, || run_tel_cases(Kind::Tape, &TEL_LEADING));
    }

    /// TEL: skip 元より前にパラメータがある 3 構成（CPU は REQ-2）。構成ごとに別テストにして、
    /// 1 構成が失敗しても残りの実測ログ（`FIT_ON_PARITY ...`）を取れるようにする。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn same_device_tape_tel_emb_flat_lin() {
        on_device(Device::Metal, || {
            run_tel_cases(Kind::Tape, &["tel_emb_flat_lin"])
        });
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn same_device_tape_tel_x2() {
        on_device(Device::Metal, || run_tel_cases(Kind::Tape, &["tel_x2"]));
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn same_device_tape_tel_ln_tel() {
        on_device(Device::Metal, || run_tel_cases(Kind::Tape, &["tel_ln_tel"]));
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn cpu_fit_short_run_tel() {
        on_device(Device::Metal, || {
            run_tel_cases(Kind::CpuFit, &TEL_LEADING);
            run_tel_cases(Kind::CpuFit, &TEL_UPSTREAM);
        });
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn long_run_observation_tel() {
        on_device(Device::Metal, || {
            run_tel_cases(Kind::LongRun, &TEL_LEADING);
            run_tel_cases(Kind::LongRun, &TEL_UPSTREAM);
        });
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn long_run_observation() {
        on_device(Device::Metal, || {
            run_cnn_cases(Kind::LongRun);
            run_seq_cases(Kind::LongRun);
        });
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn rejections_are_fixed() {
        on_device(Device::Metal, || run_rejections(Device::Metal));
    }

    /// `fit_on_with_callbacks` 1 回の転送・待ち回数の記録（記録専用。callback なし・ce=0）。
    /// 窓は学習の呼び出しだけ。`VAL_BATCH_LOG`・`TRAIN_STEP_GRAD_LOG` は無効（本番と同じ読み戻し）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない。"]
    fn fit_on_transfer_counts_are_recorded() {
        on_device(Device::Metal, || {
            let x = images(N_TRAIN, 0.0);
            let xv = images(N_VAL, 2.5);
            let (yc, yvc) = (labels(N_TRAIN, 3), labels(N_VAL, 3));
            let mut m = compiled(
                cnn(3),
                Optimizer::Sgd(SgdConfig::new(0.05)),
                Loss::CrossEntropy,
            );
            crate::manual_seed(CNN_SEED);
            record(
                "cnn_ce_val_acc",
                &mut m,
                &x,
                &yc,
                Some((&xv, &yvc)),
                N_TRAIN,
                N_VAL,
                &[Metrics::Accuracy],
            );
            let (xs, ys) = (ids(&[11], 0), labels(11, 3));
            let (xsv, ysv) = (ids(&[6], 3), labels(6, 3));
            let mut a = compiled(
                model_a(),
                Optimizer::Sgd(SgdConfig::new(0.05)),
                Loss::CrossEntropy,
            );
            record(
                "seq_a_ce_val",
                &mut a,
                &xs,
                &ys,
                Some((&xsv, &ysv)),
                11,
                6,
                &[],
            );
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn record<T: FitTarget>(
        label: &str,
        m: &mut Sequential,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        val: Option<(&Tensor<f32>, &Tensor<T>)>,
        n_train: usize,
        n_val: usize,
        metrics: &[Metrics],
    ) {
        // (encode, command_buffers, waits, host_uploads, upload_bytes, host_downloads, download_bytes)
        type Snap = (usize, usize, usize, u64, u64, u64, u64);
        let snap = || -> Snap {
            let b = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
                .expect("batch counters");
            let f =
                fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot(
                );
            (
                b.encode_calls,
                b.command_buffers,
                b.wait_until_completed,
                f.host_uploads,
                f.upload_bytes,
                f.host_downloads,
                f.download_bytes,
            )
        };
        let snaps: RefCell<Vec<Snap>> = RefCell::new(Vec::new());
        snaps.borrow_mut().push(snap());
        let hist = m
            .fit_on_with_callbacks(
                Device::Metal,
                x,
                y,
                FitConfig::new(3, 4),
                val,
                &mut [],
                metrics,
            )
            .expect("fit_on");
        snaps.borrow_mut().push(snap());
        let s = snaps.borrow();
        let (a, z) = (s[0], s[1]);
        let (encode, cmdbuf, waits) = (z.0 - a.0, z.1 - a.1, z.2 - a.2);
        let (h2d, d2h) = (z.3 - a.3, z.5 - a.5);
        // 健全性だけを合否にする（カウンタが常に 0 を返す壊れ方の検出）。
        assert!(
            h2d > 0 && waits > 0,
            "{label}: 転送・待ちが 1 回も数えられていない"
        );
        let e = hist.loss.len();
        let bt = n_train.div_ceil(4);
        let bv = if val.is_some() { n_val.div_ceil(4) } else { 0 };
        let p = m.trainable_parameters().len();
        let mm = if metrics.is_empty() { 1 } else { 2 };
        let (bound_h2d, bound_d2h, bound_waits) = transfer_bounds(e, bt, bv, p, 0, mm, 0);
        let within = h2d as usize <= bound_h2d && d2h as usize <= bound_d2h && waits <= bound_waits;
        println!(
            "FIT_ON_TRANSFER case={label} device={} section=total h2d={h2d} d2h={d2h} waits={waits} \
             encode={encode} cmdbuf={cmdbuf} upload_bytes={} download_bytes={} bound_h2d={bound_h2d} \
             bound_d2h={bound_d2h} bound_waits={bound_waits} E={e} Bt={bt} Bv={bv} P={p} S=0 m={mm} \
             ce=0 within={within} verdict=observed",
            log_device(Device::Metal),
            z.4 - a.4,
            z.6 - a.6,
        );
    }
}
