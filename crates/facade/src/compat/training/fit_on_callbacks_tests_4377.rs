//! イシュー #4377: `Sequential::fit_on` 系の callbacks（`ModelCheckpoint`・`restore_best_weights = true` の
//! `EarlyStopping` を含む）・スナップショットの転送・検証の評価経路（Sigmoid・Tanh・GELU）のテスト。
//! 正は `docs/compat-gpu-fit-entry-decision.md` §4・§9・§12・§17。
//!
//! # 構成
//! - T1（AC2・AC3）: `ModelCheckpoint` が保存した重み（メモリ内・ファイル）が学習中の現在の重みで、
//!   `load_state_dict` で復元できる（学習前の重みではない）
//! - T2（AC3）: `restore_best_weights` の復元後の重みが、最良 epoch の保存重みと bit 一致する
//! - T3（AC1）: CPU の `fit` と離散結果（best_epoch・stopped_epoch）・保存重みが REQ-2 統一複合判定で一致する
//! - T4（AC4）: 取得・保存の失敗が `Err` で伝播し、最良値を確定しない（E2 も維持する）
//! - T5（AC5・AC6）: スナップショット分の D2H・待ちが §12 の上限以下で、1 回の取得は 1 本・待ち 1
//! - T7: Sigmoid・Tanh・GELU を含むモデルの検証（val_loss・metrics）が CPU の `fit` と一致する
//!
//! 計数つき CPU デバイスと失敗の注入は #4376 のテスト基盤（`fit_on_loop_tests_4376`）を共有する。
//! tolerance・判定式は変えない（`composite_close_f32`）。

use super::fit_on_loop_tests_4376::{
    Inject, TmpDir, compiled, concat_rows, data, early_stopping_improves, labels,
    logits_composite_close, mlp, params_bits, recording_runner, rng_lock, rows_have_separated_top,
    scale, sgd, state_bits, tolerance_interval,
};
use super::*;
use crate::compat::callbacks::{
    CsvLogger, EarlyStopping, JsonLogger, LambdaCallback, LrSchedule, ModelCheckpoint, Monitor,
};
use crate::optim::{AdamConfig, StepLr};
use fandhe_ai_tensor_core::tolerance::composite_close_f32;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

pub(super) fn sd_bits(sd: &HashMap<String, Tensor<f32>>) -> BTreeMap<String, Vec<u32>> {
    sd.iter()
        .map(|(k, t)| {
            (
                k.clone(),
                t.contiguous()
                    .as_slice()
                    .expect("slice")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            )
        })
        .collect()
}

fn sd_close(a: &HashMap<String, Tensor<f32>>, b: &HashMap<String, Tensor<f32>>) -> bool {
    a.len() == b.len()
        && a.iter().all(|(k, ta)| {
            b.get(k).is_some_and(|tb| {
                ta.shape() == tb.shape()
                    && ta
                        .contiguous()
                        .as_slice()
                        .expect("slice")
                        .iter()
                        .zip(tb.contiguous().as_slice().expect("slice"))
                        .all(|(x, y)| composite_close_f32(*x, *y))
            })
        })
}

fn mc_of(cbs: &[Callback], i: usize) -> &ModelCheckpoint {
    match &cbs[i] {
        Callback::ModelCheckpoint(m) => m,
        _ => panic!("ModelCheckpoint を期待"),
    }
}

fn es_of(cbs: &[Callback], i: usize) -> &EarlyStopping {
    match &cbs[i] {
        Callback::EarlyStopping(e) => e,
        _ => panic!("EarlyStopping を期待"),
    }
}

/// 学習 8 行・検証 4 行（バッチ 4・2）。
fn fixture() -> (Tensor<f32>, Tensor<f32>, Tensor<f32>, Tensor<f32>) {
    (
        data(8, 4, 0.1),
        data(8, 2, 0.2),
        data(4, 4, 0.7),
        data(4, 2, 0.3),
    )
}

/// 決定記録 §10 (iii) の前提（改善判定の f32 角点）。`values`（CPU 側＝参照値の列）を順に監視値として
/// 比較式 `value < best - min_delta` へ通し、各 epoch で `value` の許容区間の下端・上端と、持ち越し最良値
/// （`init_best`・以後は参照側で改善と判定された値）の許容区間の下端・上端の 2×2 = 4 点すべてで、
/// 実装と同じ f32 の式の結果が参照値の結果と一致することを assert する（最良値が未確定の間は +∞ の 1 点）。
/// 戻り値は（最後の最良値・最後に改善した列内の添字）。呼び出し側はこれを確かめてから離散結果を比較する。
pub(super) fn assert_improvement_stable(
    label: &str,
    values: &[f32],
    init_best: Option<f32>,
    min_delta: f32,
) -> (Option<f32>, Option<usize>) {
    let mut best_ref = init_best;
    let mut last = None;
    for (e, v) in values.iter().enumerate() {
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
                    "{label} epoch {e}: 角点 (value {value}, best {best}) で改善判定が参照値の結果と食い違う"
                );
            }
        }
        if expected {
            best_ref = Some(*v);
            last = Some(e);
        }
    }
    (best_ref, last)
}

fn unsupported_text(r: Result<History, AutodiffError>) -> String {
    format!("{:?}", r.expect_err("Err を期待"))
}

// ---------------------------------------------------------------- T1

#[test]
fn checkpoint_saves_the_current_resident_weights_in_memory_and_in_file() {
    let (x, y, xv, yv) = fixture();
    let tmp = TmpDir::new();
    let path = tmp.path("ckpt.safetensors");
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let initial = m.state_dict();
    let untrained = mlp(2);
    let mut cbs = vec![Callback::ModelCheckpoint(
        ModelCheckpoint::new()
            .monitor(Monitor::Loss)
            .save_best_only(false)
            .to_file(&path),
    )];
    let h = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            Some((&xv, &yv)),
            &mut cbs,
            &[],
        )
        .expect("fit_on");
    let after = m.state_dict();
    assert_ne!(sd_bits(&after), sd_bits(&initial), "学習で重みが動いたはず");

    // メモリ内: キー・形状は state_dict() と同じで、値は学習後の（= 最終 epoch の）重み。
    let saved = mc_of(&cbs, 0).best_state_dict().expect("保存済み");
    assert_eq!(
        saved.keys().collect::<std::collections::BTreeSet<_>>(),
        after.keys().collect::<std::collections::BTreeSet<_>>()
    );
    assert_eq!(sd_bits(saved), sd_bits(&after), "学習前の重みではない");
    assert_ne!(sd_bits(saved), sd_bits(&initial));
    // ファイル: 読み戻した値も同じ。
    let from_file = crate::interop::safetensors::load_safetensors_f32(&path).expect("読み戻し");
    assert_eq!(sd_bits(&from_file), sd_bits(&after));

    // AC2: 保存した重みを新しいモデルへ戻すと、学習後のモデルと同じ predict になり、学習前とは異なる。
    let mut restored = mlp(2);
    restored.load_state_dict(from_file).expect("復元");
    let p_after = m.predict(&xv).expect("predict");
    assert_eq!(
        sd_bits(&HashMap::from([(
            "p".to_string(),
            restored.predict(&xv).unwrap()
        )])),
        sd_bits(&HashMap::from([("p".to_string(), p_after)]))
    );
    assert_ne!(
        sd_bits(&HashMap::from([(
            "p".to_string(),
            untrained.predict(&xv).unwrap()
        )])),
        sd_bits(&HashMap::from([(
            "p".to_string(),
            restored.predict(&xv).unwrap()
        )]))
    );

    // 検証つき: 学習後のホストの evaluate が、最終 epoch の val_loss と REQ-2 判定で一致する。
    let ev = m.evaluate(&xv, &yv, 2).expect("evaluate");
    assert!(
        composite_close_f32(ev, *h.val_loss.last().expect("val_loss")),
        "evaluate {ev} / val_loss {:?}",
        h.val_loss
    );
}

// ---------------------------------------------------------------- T2

#[test]
fn restored_best_weights_match_the_saved_best_epoch_and_keep_optimizer_state_and_lr() {
    let (x, y, _, _) = fixture();
    // 値の大きな min_delta で最初の epoch だけが改善になる（best_epoch = 0・patience 2 で epoch 2 に停止）。
    let make = || -> Vec<Callback> {
        vec![
            Callback::EarlyStopping(
                EarlyStopping::new(2)
                    .monitor(Monitor::Loss)
                    .min_delta(1.0e6)
                    .unwrap()
                    .restore_best_weights(true),
            ),
            Callback::ModelCheckpoint(ModelCheckpoint::new().monitor(Monitor::Loss)),
            // 学習率が epoch ごとに変わる（最良 epoch 0 では 0.05、最終 epoch 2 では 0.0125）。
            Callback::LrSchedule(LrSchedule::per_epoch(StepLr::new(0.05, 1, 0.5).unwrap())),
        ]
    };
    let sched = || {
        vec![Callback::LrSchedule(LrSchedule::per_epoch(
            StepLr::new(0.05, 1, 0.5).unwrap(),
        ))]
    };
    let adam = Optimizer::Adam(AdamConfig::default());
    let mut m = compiled(mlp(2), adam, Loss::Mse);
    let mut cbs = make();
    let h = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(6, 4),
            None,
            &mut cbs,
            &[],
        )
        .expect("fit_on");
    assert_eq!(h.stopped_epoch, Some(2));
    assert_eq!(h.loss.len(), 3);
    assert_eq!(es_of(&cbs, 0).best_epoch(), Some(0));
    // 復元後の重み = 最良 epoch（0）の重み。最終 epoch の重みとは異なる。
    let restored = m.state_dict();
    // 同じ条件で restore なし・epoch 0 だけの学習: 最良 epoch の重み。
    let mut m0 = compiled(mlp(2), adam, Loss::Mse);
    m0.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(1, 4),
        None,
        &mut sched(),
        &[],
    )
    .expect("1 epoch");
    assert_eq!(sd_bits(&restored), sd_bits(&m0.state_dict()));
    // restore なしの 3 epoch の学習結果（最終 epoch の重み）とは異なる。
    let mut m3 = compiled(mlp(2), adam, Loss::Mse);
    m3.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(3, 4),
        None,
        &mut sched(),
        &[],
    )
    .expect("3 epoch");
    assert_ne!(sd_bits(&restored), sd_bits(&m3.state_dict()));
    // 併用した ModelCheckpoint（min_delta 0・損失は毎 epoch 改善）は最終 epoch の重みを保存している
    // （最良 epoch の復元とは独立。2 つの callback が別々に取得する）。
    assert_eq!(mc_of(&cbs, 1).best_epoch(), Some(2));
    assert_eq!(
        sd_bits(mc_of(&cbs, 1).best_state_dict().expect("保存")),
        sd_bits(&m3.state_dict())
    );
    // optimizer の状態と学習率は最終 epoch のまま（重みだけを戻す。restore なしの 3 epoch と同じ）。
    assert_eq!(state_bits(&m), state_bits(&m3));
    // 学習率: 復元ありの最終値が、対照（同じスケジュール・restore なし）の最終値と一致し、最良 epoch の値
    // （epoch 0 の 0.05）に巻き戻らない。
    let lr_end = m.compiled.as_ref().unwrap().optimizer.lr();
    let lr_ctl = m3.compiled.as_ref().unwrap().optimizer.lr();
    assert_eq!(lr_end.to_bits(), lr_ctl.to_bits());
    assert_ne!(lr_end.to_bits(), 0.05f32.to_bits());
    let _ = params_bits(&m);
}

// ---------------------------------------------------------------- T3

#[test]
fn callbacks_match_the_cpu_fit_in_discrete_results_and_saved_weights() {
    let _g = rng_lock();
    let (x, y, xv, yv) = fixture();
    let tmp = TmpDir::new();
    let (p_host, p_dev) = (tmp.path("host.safetensors"), tmp.path("dev.safetensors"));
    let make = |file: &std::path::Path| -> Vec<Callback> {
        vec![
            Callback::EarlyStopping(
                EarlyStopping::new(2)
                    .monitor(Monitor::ValLoss)
                    .min_delta(1.0e6)
                    .unwrap()
                    .restore_best_weights(true),
            ),
            Callback::ModelCheckpoint(ModelCheckpoint::new().monitor(Monitor::Loss).to_file(file)),
            Callback::LrSchedule(LrSchedule::per_epoch(StepLr::new(0.05, 1, 0.5).unwrap())),
        ]
    };
    // 1 回目は 1 epoch だけ回す: 持ち越す最良値が「学習前の重みでの loss」になり、2 回目（EarlyStopping が
    // 復元した 1 回目の重みから始まる）の最初の epoch で確実に改善する（1 回目を長くすると、2 回目の開始点
    // は復元済みの epoch 0 の重みで、持ち越した最良値より悪くなりうる。PR #4471 Bugbot 指摘）。
    let cfg = |call: usize| FitConfig::new(if call == 0 { 1 } else { 6 }, 4);
    let mut first_len = 0usize;
    let mut host = compiled(mlp(2), sgd(), Loss::Mse);
    let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
    let (mut cb_h, mut cb_d) = (make(&p_host), make(&p_dev));
    // ModelCheckpoint の持ち越し最良値・通算 epoch 番号の参照（host 側の値から求める）。
    let mut ck_best_ref: Option<f32> = None;
    let mut ck_epoch_ref: Option<usize> = None;
    let mut offset = 0usize;
    // 2 回続けて呼ぶ（`ModelCheckpoint`・`LrSchedule` は呼び出しをまたいで継続し、`EarlyStopping` だけ
    // リセットされる。既存の `fit_with_callbacks` と同じ規則）。
    for call in 0..2 {
        let h_h = host
            .fit_with_callbacks(&x, &y, cfg(call), Some((&xv, &yv)), &mut cb_h)
            .expect("host fit");
        let h_d = dev
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                cfg(call),
                Some((&xv, &yv)),
                &mut cb_d,
                &[],
            )
            .expect("fit_on");
        // §10 (iii) の前提 1: 各 epoch の監視値（EarlyStopping は val_loss、ModelCheckpoint は loss）が
        // 両経路で統一複合判定に合格する。
        assert_eq!(h_h.loss.len(), h_d.loss.len());
        assert_eq!(h_h.val_loss.len(), h_d.val_loss.len());
        for (a, b) in h_h.val_loss.iter().zip(&h_d.val_loss) {
            assert!(
                composite_close_f32(*a, *b),
                "val_loss が一致しない: {:?} / {:?}",
                h_h.val_loss,
                h_d.val_loss
            );
        }
        for (a, b) in h_h.loss.iter().zip(&h_d.loss) {
            assert!(
                composite_close_f32(*a, *b),
                "{:?} / {:?}",
                h_h.loss,
                h_d.loss
            );
        }
        // 前提 2: 呼び出しをまたいで持ち越す ModelCheckpoint の最良値は、各周回の末尾で両経路の
        // 統一複合判定を確かめ、次の周回の角点評価（`ck_best_ref`）の起点にする。
        // 前提 3: 比較式の f32 角点（許容区間の端点）で順位が反転しない。
        // EarlyStopping（val_loss・min_delta = 1e6・呼び出しごとにリセット → 最良値は +∞ から）。
        assert_improvement_stable("EarlyStopping(val_loss)", &h_h.val_loss, None, 1.0e6);
        // ModelCheckpoint（loss・min_delta 0・前回呼び出しの最良値から持ち越し）。
        let (best, last) =
            assert_improvement_stable("ModelCheckpoint(loss)", &h_h.loss, ck_best_ref, 0.0);
        ck_best_ref = best;
        if let Some(l) = last {
            ck_epoch_ref = Some(offset + l);
        }
        if call == 0 {
            first_len = h_h.loss.len();
        }
        offset += h_h.loss.len();
        // 前提が揃ったので離散結果を比較する。
        assert_eq!(h_h.stopped_epoch, h_d.stopped_epoch);
        assert_eq!(h_h.lr, h_d.lr, "学習率の列");
        assert_eq!(es_of(&cb_h, 0).best_epoch(), es_of(&cb_d, 0).best_epoch());
        assert_eq!(
            es_of(&cb_h, 0).stopped_epoch(),
            es_of(&cb_d, 0).stopped_epoch()
        );
        // ModelCheckpoint: 通算 epoch 番号の best_epoch・best_value・保存重み・ファイル。
        let (mh, md) = (mc_of(&cb_h, 1), mc_of(&cb_d, 1));
        assert_eq!(mh.best_epoch(), md.best_epoch());
        // 通算 epoch 番号 = それまでの呼び出しで実行した epoch 数 + 今回の最良のローカル epoch。
        assert_eq!(
            md.best_epoch(),
            ck_epoch_ref,
            "通算 epoch 番号（call {call}）"
        );
        assert_eq!(mh.best_value(), ck_best_ref);
        assert!(composite_close_f32(
            mh.best_value().unwrap(),
            md.best_value().unwrap()
        ));
        assert!(sd_close(
            mh.best_state_dict().unwrap(),
            md.best_state_dict().unwrap()
        ));
        let (fh, fd) = (
            crate::interop::safetensors::load_safetensors_f32(&p_host).unwrap(),
            crate::interop::safetensors::load_safetensors_f32(&p_dev).unwrap(),
        );
        assert!(sd_close(&fh, &fd));
        // restore 後の重み。
        assert!(sd_close(&host.state_dict(), &dev.state_dict()));
    }
    // 構成の前提: 2 回目の呼び出しで最良が更新され、通算 epoch 番号が 1 回目の epoch 数以上になる
    // （崩れたら offset の検証が空振りになるため明示的に失敗させる）。
    assert!(
        ck_epoch_ref.is_some_and(|e| e >= first_len),
        "2 回目の呼び出しで最良が更新されていない: {ck_epoch_ref:?} / 1 回目の epoch 数 {first_len}"
    );
}

// ---------------------------------------------------------------- T4

#[test]
fn a_failed_snapshot_propagates_and_does_not_commit_the_best_value() {
    let (x, y, _, _) = fixture();
    // (1) ModelCheckpoint: 2 回目（epoch 1）の取得が失敗する。
    {
        let tmp = TmpDir::new();
        let path = tmp.path("ckpt.safetensors");
        let inj = Inject::new(recording_runner);
        inj.counts
            .fail_params_download_at
            .store(2, Ordering::SeqCst);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&m);
        let lr0 = m.lr_for_test();
        let mut cbs = vec![Callback::ModelCheckpoint(
            ModelCheckpoint::new()
                .monitor(Monitor::Loss)
                .save_best_only(false)
                .to_file(&path),
        )];
        let r = m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut cbs,
            &[],
        );
        assert!(r.is_err(), "取得の失敗が Err で伝播する");
        // epoch 0 は確定済みで、epoch 1 は確定されていない（best_epoch は 0 のまま）。
        let mc = mc_of(&cbs, 0);
        assert_eq!(mc.best_epoch(), Some(0));
        let file = crate::interop::safetensors::load_safetensors_f32(&path).expect("epoch 0");
        assert_eq!(
            sd_bits(&file),
            sd_bits(mc.best_state_dict().expect("state"))
        );
        // E2: ホストのモデルと学習率は呼び出し前のまま。
        assert_eq!(params_bits(&m), w0);
        assert_eq!(m.lr_for_test(), lr0);
        // 失敗した試行も D2H・待ちに数える（c_e）: 学習 2 epoch × 2 step + 取得 2 回。終了時の書き戻しは 0。
        let (_, d2h, waits) = inj.counts.snap();
        assert_eq!((d2h, waits), (2 * 2 + 2, 2 * 2 + 2));
    }
    // (2) restore ありの EarlyStopping: 最初の改善 epoch の取得が失敗する。
    {
        let inj = Inject::new(recording_runner);
        inj.counts
            .fail_params_download_at
            .store(1, Ordering::SeqCst);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&m);
        let mut cbs = vec![Callback::EarlyStopping(
            EarlyStopping::new(3)
                .monitor(Monitor::Loss)
                .restore_best_weights(true),
        )];
        let r = m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut cbs,
            &[],
        );
        assert!(r.is_err());
        let es = es_of(&cbs, 0);
        assert_eq!((es.best_value(), es.best_epoch()), (None, None));
        assert_eq!(params_bits(&m), w0, "Err のときベスト重みを適用しない");
    }
    // (3) 永続化の失敗（親パスが通常ファイル）: ホストと同じ本文の InvalidArgument で、確定しない。
    {
        let tmp = TmpDir::new();
        let blocker = tmp.path("blocker");
        std::fs::write(&blocker, b"x").expect("通常ファイル");
        let bad = blocker.join("ckpt.safetensors");
        let mk = || {
            vec![Callback::ModelCheckpoint(
                ModelCheckpoint::new().monitor(Monitor::Loss).to_file(&bad),
            )]
        };
        let _inj = Inject::new(recording_runner);
        let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&dev);
        let mut cb_d = mk();
        let e_dev = unsupported_text(dev.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(2, 4),
            None,
            &mut cb_d,
            &[],
        ));
        let mut host = compiled(mlp(2), sgd(), Loss::Mse);
        let mut cb_h = mk();
        let e_host = unsupported_text(host.fit_with_callbacks(
            &x,
            &y,
            FitConfig::new(2, 4),
            None,
            &mut cb_h,
        ));
        assert!(
            e_dev.contains("ModelCheckpoint::to_file の保存に失敗した"),
            "{e_dev}"
        );
        assert_eq!(
            e_dev.replace("fit_on_with_callbacks", "fit_with_callbacks"),
            e_host
        );
        let mc = mc_of(&cb_d, 0);
        assert_eq!((mc.best_value(), mc.best_epoch()), (None, None));
        assert!(mc.best_state_dict().is_none());
        assert_eq!(params_bits(&dev), w0);
    }
    // (4) E2（Adam・学習率スケジュール）: 状態を持ち越す Adam と、取得失敗までに学習率を実際に変える
    //     スケジュールで、失敗後に重み・optimizer 状態・学習率がすべて呼び出し前の値に戻る。
    {
        let adam = Optimizer::Adam(AdamConfig::default());
        let make = || -> Vec<Callback> {
            vec![
                Callback::LrSchedule(LrSchedule::per_epoch(StepLr::new(0.05, 1, 0.5).unwrap())),
                Callback::ModelCheckpoint(
                    ModelCheckpoint::new()
                        .monitor(Monitor::Loss)
                        .save_best_only(false),
                ),
            ]
        };
        let warmed = || {
            let mut m = compiled(mlp(2), adam, Loss::Mse);
            m.fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                FitConfig::new(1, 4),
                None,
                &mut [],
                &[],
            )
            .expect("warm");
            m
        };
        // 対照（失敗なし）: スケジュールが学習率・重み・Adam 状態を実際に変える。
        let mut ctl = warmed();
        let (w_c, s_c, lr_c) = (params_bits(&ctl), state_bits(&ctl), ctl.lr_for_test());
        assert!(!s_c.is_empty(), "Adam の状態が空");
        ctl.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut make(),
            &[],
        )
        .expect("control");
        assert_ne!(ctl.lr_for_test(), lr_c, "スケジュールが学習率を変える");
        assert_ne!(state_bits(&ctl), s_c);
        assert_ne!(params_bits(&ctl), w_c);
        // 失敗する実行: 2 回目の取得（epoch 1 の末尾）が失敗する。
        let mut m = warmed();
        let (w0, s0, lr0) = (params_bits(&m), state_bits(&m), m.lr_for_test());
        let inj = Inject::new(recording_runner);
        inj.counts
            .fail_params_download_at
            .store(2, Ordering::SeqCst);
        let r = m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut make(),
            &[],
        );
        assert!(r.is_err(), "取得の失敗が Err で伝播する");
        assert_eq!(params_bits(&m), w0, "重みが呼び出し前のまま");
        assert_eq!(state_bits(&m), s0, "Adam 状態が呼び出し前のまま");
        assert_eq!(m.lr_for_test(), lr0, "学習率が呼び出し前のまま");
    }
    // (5) restore ありの EarlyStopping: 先に確定した最良スナップショットがあるとき、次の改善 epoch の
    //     取得が失敗しても先の最良値・スナップショットが残り、ホストの重みは呼び出し前のまま。
    {
        let make = || {
            vec![Callback::EarlyStopping(
                EarlyStopping::new(5)
                    .monitor(Monitor::Loss)
                    .restore_best_weights(true),
            )]
        };
        // 対照 1: 失敗なしなら epoch 1 以降も改善する（失敗の取得は「次の改善」に当たる）。
        let mut ctl = compiled(mlp(2), sgd(), Loss::Mse);
        let mut cbs = make();
        ctl.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut cbs,
            &[],
        )
        .expect("control");
        assert!(
            es_of(&cbs, 0).best_epoch() > Some(0),
            "epoch 1 以降も改善する"
        );
        // 対照 2: epoch 0 末の重みと損失（先に確定する最良の参照値）。
        let mut one = compiled(mlp(2), sgd(), Loss::Mse);
        let h1 = one
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                FitConfig::new(1, 4),
                None,
                &mut [],
                &[],
            )
            .expect("1 epoch");
        let inj = Inject::new(recording_runner);
        inj.counts
            .fail_params_download_at
            .store(2, Ordering::SeqCst);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&m);
        let mut cbs = make();
        let r = m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut cbs,
            &[],
        );
        assert!(r.is_err(), "2 回目の取得の失敗が Err で伝播する");
        assert_eq!(params_bits(&m), w0, "Err のときベスト重みを適用しない");
        let es = match &mut cbs[0] {
            Callback::EarlyStopping(e) => e,
            _ => panic!("EarlyStopping を期待"),
        };
        assert_eq!(es.best_epoch(), Some(0), "先に確定した最良 epoch が残る");
        assert!(composite_close_f32(es.best_value().unwrap(), h1.loss[0]));
        let kept = es
            .take_restore_state()
            .expect("先に確定したスナップショット");
        assert_eq!(sd_bits(&kept), sd_bits(&one.state_dict()));
    }
    // (6) 取得は Ok で返るが、遅れて表面化する GPU 仕事の失敗（失敗トークン）が立つ: StorePoisoned が
    //     伝播し、最良値・保存済みの checkpoint ファイルを更新しない（E2: ホストの重みも呼び出し前のまま）。
    {
        let tmp = TmpDir::new();
        let path = tmp.path("ckpt.safetensors");
        let inj = Inject::new(recording_runner);
        inj.counts
            .set_token_at_params_download
            .store(2, Ordering::SeqCst);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&m);
        let mut cbs = vec![Callback::ModelCheckpoint(
            ModelCheckpoint::new()
                .monitor(Monitor::Loss)
                .save_best_only(false)
                .to_file(&path),
        )];
        let r = m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(3, 4),
            None,
            &mut cbs,
            &[],
        );
        assert!(
            matches!(r, Err(AutodiffError::Backend(BackendError::StorePoisoned))),
            "{r:?}"
        );
        assert!(
            inj.counts.token_probe.lock().unwrap().is_some(),
            "失敗トークンを捕捉できている"
        );
        let mc = mc_of(&cbs, 0);
        assert_eq!(mc.best_epoch(), Some(0), "epoch 1 の最良値を確定しない");
        let file = crate::interop::safetensors::load_safetensors_f32(&path).expect("epoch 0");
        assert_eq!(
            sd_bits(&file),
            sd_bits(mc.best_state_dict().expect("state")),
            "既存の checkpoint ファイルが epoch 1 で更新されない"
        );
        assert_eq!(params_bits(&m), w0);
    }
}

// ---------------------------------------------------------------- T5

/// 計数: epoch 数 E = 3・学習バッチ B_t = 3・検証バッチ B_v = 2・P = 4。
#[test]
fn snapshot_transfers_stay_within_the_section_12_bounds() {
    const E: usize = 3;
    const B_T: usize = 3;
    const B_V: usize = 2;
    const P: usize = 4;
    let (x, y, xv, yv) = (
        data(6, 4, 0.1),
        data(6, 2, 0.2),
        data(4, 4, 0.7),
        data(4, 2, 0.3),
    );
    let adam = Optimizer::Adam(AdamConfig::default());
    for (name, opt, end_d2h, end_params_only) in
        [("sgd", sgd(), 1usize, 1usize), ("adam", adam, 3, 0)]
    {
        let inj = Inject::new(recording_runner);
        let mut m = compiled(mlp(2), opt, Loss::Mse);
        let mut cbs = vec![
            Callback::ModelCheckpoint(
                ModelCheckpoint::new()
                    .monitor(Monitor::Loss)
                    .save_best_only(false),
            ),
            Callback::EarlyStopping(
                EarlyStopping::new(E + 1)
                    .monitor(Monitor::Loss)
                    .restore_best_weights(true),
            ),
        ];
        let h = m
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                FitConfig::new(E, 2),
                Some((&xv, &yv)),
                &mut cbs,
                &[],
            )
            .expect("fit_on");
        // 取得は epoch ごとに高々 1 回（ModelCheckpoint が毎 epoch 要るので E 回。EarlyStopping の
        // 改善 epoch の取得は同じ epoch のスナップショットを共有する）。
        assert!(h.loss.len() == E);
        let sum_c = E;
        let (h2d, d2h, waits) = inj.counts.snap();
        assert_eq!(
            h2d,
            1 + E * 2 * B_T + E * 2 * B_V,
            "{name}: H2D は #4376 と同じ"
        );
        assert_eq!(d2h, E * B_T + E * B_V + sum_c + end_d2h, "{name}: D2H");
        assert_eq!(waits, E * (B_T + B_V) + sum_c + 1, "{name}: 待ち");
        // 上限式（§12）: スナップショット分の D2H ≤ Σc_e·P、待ち ≤ Σc_e。
        assert!(sum_c <= sum_c * P);
        // 1 回の取得は連結 params バッファ 1 本（形状 [44]）・待ち 1。
        let total = 4 * 6 + 6 + 6 * 2 + 2;
        let one_param_calls = inj
            .counts
            .many_shapes
            .lock()
            .expect("lock")
            .iter()
            .filter(|call| call.len() == 1 && call[0].len() == 1)
            .cloned()
            .collect::<Vec<_>>();
        assert!(
            one_param_calls.iter().all(|c| c[0] == vec![total]),
            "{name}"
        );
        assert_eq!(one_param_calls.len(), sum_c + end_params_only, "{name}");
    }
}

/// c_e > P の構成（ModelCheckpoint 3 個 + restore 有効の EarlyStopping）でも、同じ epoch の
/// スナップショットは共有され、callback 区間の D2H は毎 epoch 1 回（≤ P = 4）。
#[test]
fn snapshot_is_shared_across_callbacks_within_an_epoch() {
    const E: usize = 3;
    const B_T: usize = 3;
    const P: usize = 4;
    let (x, y) = (data(6, 4, 0.1), data(6, 2, 0.2));
    let tmp = TmpDir::new();
    let inj = Inject::new(recording_runner);
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let mut cbs: Vec<Callback> = (0..3)
        .map(|i| {
            Callback::ModelCheckpoint(
                ModelCheckpoint::new()
                    .monitor(Monitor::Loss)
                    .save_best_only(false)
                    .to_file(tmp.path(&format!("ck{i}.safetensors"))),
            )
        })
        .collect();
    cbs.push(Callback::EarlyStopping(
        EarlyStopping::new(E + 1)
            .monitor(Monitor::Loss)
            .restore_best_weights(true),
    ));
    m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(E, 2),
        None,
        &mut cbs,
        &[],
    )
    .expect("fit_on");
    let (_, d2h, waits) = inj.counts.snap();
    let cb_d2h = d2h - (E * B_T + 1);
    eprintln!("shared snapshot: callback D2H = {cb_d2h} (E = {E})");
    assert_eq!(cb_d2h, E, "毎 epoch 1 回だけ共有して取得する");
    assert!(cb_d2h <= E * P);
    assert_eq!(waits, E * B_T + E + 1);
}

#[test]
fn callbacks_without_weights_transfer_nothing() {
    const E: usize = 3;
    const B_T: usize = 3;
    let (x, y) = (data(6, 4, 0.1), data(6, 2, 0.2));
    let tmp = TmpDir::new();
    let inj = Inject::new(recording_runner);
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let mut cbs = vec![
        Callback::LrSchedule(LrSchedule::per_epoch(StepLr::new(0.05, 1, 0.5).unwrap())),
        Callback::CsvLogger(CsvLogger::new(tmp.path("log.csv"))),
        Callback::JsonLogger(JsonLogger::new(tmp.path("log.jsonl"))),
        Callback::Lambda(LambdaCallback::on_epoch_end(|_, _| Ok(()))),
        Callback::EarlyStopping(EarlyStopping::new(10).monitor(Monitor::Loss)),
    ];
    m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(E, 2),
        None,
        &mut cbs,
        &[],
    )
    .expect("fit_on");
    let (_, d2h, waits) = inj.counts.snap();
    // 学習 1 step が D2H 1・待ち 1、終了時の書き戻しが D2H 1・待ち 1（SGD）。callback 分は 0。
    assert_eq!((d2h, waits), (E * B_T + 1, E * B_T + 1));
}

// ---------------------------------------------------------------- T7

#[test]
fn validation_with_sigmoid_tanh_and_gelu_matches_the_cpu_fit() {
    let _g = rng_lock();
    let (x, y, xv, yv) = fixture();
    type ModelBuilder = fn() -> Sequential;
    let models: Vec<(&str, ModelBuilder)> = vec![
        ("sigmoid・gelu", || {
            Sequential::new()
                .add_linear(4, 6, 21)
                .unwrap()
                .add_sigmoid()
                .add_linear(6, 6, 22)
                .unwrap()
                .add_gelu()
                .add_linear(6, 2, 23)
                .unwrap()
        }),
        ("tanh・末尾 sigmoid", || {
            Sequential::new()
                .add_linear(4, 6, 24)
                .unwrap()
                .add_tanh()
                .add_linear(6, 2, 25)
                .unwrap()
                .add_sigmoid()
        }),
    ];
    for (name, build) in &models {
        let mut host = compiled(build(), sgd(), Loss::Mse);
        let mut dev = compiled(build(), sgd(), Loss::Mse);
        let h = host
            .fit_with_callbacks(&x, &y, FitConfig::new(3, 4), Some((&xv, &yv)), &mut [])
            .expect("host fit");
        let d = dev
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                FitConfig::new(3, 4),
                Some((&xv, &yv)),
                &mut [],
                &[],
            )
            .expect("fit_on");
        assert_eq!(h.val_loss.len(), d.val_loss.len(), "{name}");
        for (a, b) in h.val_loss.iter().zip(&d.val_loss) {
            assert!(
                composite_close_f32(*a, *b),
                "{name}: {:?} / {:?}",
                h.val_loss,
                d.val_loss
            );
        }
    }
    // 分類（CrossEntropy）と metrics: Sigmoid を含む検証を CPU の `fit` と直接比較する。離散結果
    // （accuracy）は、§10 (iii) の前提（各 epoch の実際の検証 logits の統一複合判定の合格と、首位の
    // 許容区間の分離）を assert したうえで完全一致を要求する。shuffle なしで学習バッチ列は決定的。
    let epochs = 2usize;
    let xvs = scale(&xv, 20.0);
    let (yc, yvc) = (labels(8, 3), labels(4, 3));
    let build = || {
        compiled(
            Sequential::new()
                .add_linear(4, 6, 31)
                .unwrap()
                .add_sigmoid()
                .add_linear(6, 3, 32)
                .unwrap(),
            sgd(),
            Loss::CrossEntropy,
        )
    };
    let cfg = |e: usize| FitConfig::new(e, 4).shuffle(false);
    let metrics = [Metrics::Accuracy];
    let host_run = |e: usize| {
        let mut m = build();
        let h = m
            .fit_with_metrics(&x, &yc, cfg(e), Some((&xvs, &yvc)), &mut [], &metrics)
            .expect("host fit");
        (h, m.predict(&xvs).expect("predict"))
    };
    let (h, _) = host_run(epochs);
    let inj = Inject::new(recording_runner);
    let mut dev = build();
    let d = dev
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &yc,
            cfg(epochs),
            Some((&xvs, &yvc)),
            &mut [],
            &metrics,
        )
        .expect("fit_on");
    let probes = inj.counts.probe_logits.lock().expect("lock").clone();
    let val_batches = 1usize; // 検証 4 行・バッチ 4 → 1 バッチ
    assert_eq!(probes.len(), epochs * val_batches, "検証 logits の覗き穴");
    for k in 1..=epochs {
        let (_, host_logits) = host_run(k);
        let dev_logits = concat_rows(&probes[(k - 1) * val_batches..k * val_batches]);
        assert!(
            logits_composite_close(&host_logits, &dev_logits),
            "epoch {k}: 検証 logits が統一複合判定を外れる"
        );
        assert!(
            rows_have_separated_top(&host_logits),
            "epoch {k}: 首位の許容区間が分離していない（入力選びを見直す）"
        );
    }
    assert_eq!(h.val_loss.len(), d.val_loss.len());
    for (a, b) in h.val_loss.iter().zip(&d.val_loss) {
        assert!(
            composite_close_f32(*a, *b),
            "{:?} / {:?}",
            h.val_loss,
            d.val_loss
        );
    }
    assert_eq!(d.val_metrics.len(), epochs);
    assert_eq!(h.val_metrics, d.val_metrics, "各 epoch の accuracy");
}
