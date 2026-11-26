//! イシュー #4375: `Sequential::fit_on`／`fit_on_with_callbacks` の公開入口を通すテスト。
//!
//! # 役割
//! - E1 の拒否一覧が「型付き `Unsupported`」を返し、かつ `EarlyStopping` のリセット・ロガーの
//!   `begin_fit`・モデルの重み・モード・`compiled` に**触れる前**に止まること（位置の証明）。
//! - 既存の引数・組合せの検証群のエラーが E1 より先に、既存入口と同じ variant・同じ本文で返ること。
//! - E1 を通る構成が #4376 の学習ループ（常駐チェーン）へ進み、`Ok(History)` を返すこと
//!   （#4375 の暫定スタブの `Unsupported` は #4376 で置き換えた）。
//!
//! 正は `docs/compat-gpu-fit-entry-decision.md` §4（E1・エラー表）・§6・§17。

use super::*;
use crate::compat::callbacks::{
    CsvLogger, EarlyStopping, EmaCallback, LambdaCallback, LrSchedule, Monitor, SwaCallback,
};
use crate::optim::{
    AdadeltaConfig, AdagradConfig, AdamConfig, AdamWConfig, AdamaxConfig, LambConfig, LbfgsConfig,
    NAdamConfig, ParamGroup, RAdamConfig, RmsPropConfig, SgdConfig, SwaAnneal,
};

fn data(rows: usize, cols: usize, salt: f32) -> Tensor<f32> {
    let v = (0..rows * cols)
        .map(|k| ((k as f32) * 0.37 + salt).sin())
        .collect();
    Tensor::new(v, &[rows, cols]).expect("fixture")
}

fn mlp() -> Sequential {
    Sequential::new()
        .add_linear(4, 8, 1)
        .unwrap()
        .add_relu()
        .add_linear(8, 2, 2)
        .unwrap()
}

fn sgd() -> Optimizer {
    Optimizer::Sgd(SgdConfig::new(0.05))
}

fn compiled(mut m: Sequential, opt: Optimizer, loss: Loss) -> Sequential {
    m.compile(opt, loss).expect("compile");
    m
}

fn bits(m: &Sequential) -> Vec<Vec<u32>> {
    m.trainable_parameters()
        .iter()
        .map(|t| {
            t.as_slice()
                .expect("slice")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

fn unsupported_msg(r: Result<History, AutodiffError>) -> String {
    match r {
        Err(AutodiffError::Backend(BackendError::Unsupported(m))) => m,
        Err(e) => panic!("Backend(Unsupported) を期待: {e:?}"),
        Ok(_) => panic!("Err を期待"),
    }
}

/// 拒否ケース 1 件の定義。
struct Case {
    label: &'static str,
    model: Sequential,
    config: FitConfig,
    /// 検証データを渡すか。
    with_validation: bool,
    /// 先頭（`EarlyStopping`・`CsvLogger`）の後ろへ足す callbacks。
    extra: Vec<Callback>,
    /// 理由文に含まれるべき項目固有の語。
    word: &'static str,
}

fn case(label: &'static str, model: Sequential, word: &'static str) -> Case {
    Case {
        label,
        model,
        config: FitConfig::new(2, 3),
        with_validation: false,
        extra: Vec::new(),
        word,
    }
}

fn rejection_cases() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mse = |m: Sequential| compiled(m, sgd(), Loss::Mse);
    // 層。
    v.push(case("未対応層", mse(mlp().add_silu()), "Silu"));
    v.push(case(
        "gelu_tanh",
        mse(Sequential::new()
            .add_linear(4, 2, 1)
            .unwrap()
            .add_gelu_tanh()),
        "GeluTanh",
    ));
    v.push(case(
        "TransformerEncoder",
        mse(Sequential::new()
            .add_transformer_encoder(4, 2, 8, 1)
            .unwrap()),
        "TransformerEncoder",
    ));
    v.push(case(
        "p>0 Dropout",
        mse(Sequential::new()
            .add_linear(4, 2, 1)
            .unwrap()
            .add_dropout(0.5)
            .unwrap()),
        "p > 0",
    ));
    v.push(case("空モデル", mse(Sequential::new()), "空モデル"));
    // 損失（Mse・CrossEntropy 以外）。
    for loss in [
        Loss::L1,
        Loss::Bce,
        Loss::BceWithLogits,
        Loss::Nll,
        Loss::KlDiv,
        Loss::Huber,
        Loss::SmoothL1,
    ] {
        v.push(case("損失", compiled(mlp(), sgd(), loss), "損失"));
    }
    // optimizer（Sgd・Adam・AdamW 以外）。
    for opt in [
        Optimizer::RmsProp(RmsPropConfig::default()),
        Optimizer::Adagrad(AdagradConfig::default()),
        Optimizer::Lamb(LambConfig::default()),
        Optimizer::Lbfgs(LbfgsConfig::default()),
        Optimizer::Adadelta(AdadeltaConfig::default()),
        Optimizer::Adamax(AdamaxConfig::default()),
        Optimizer::NAdam(NAdamConfig::default()),
        Optimizer::RAdam(RAdamConfig::default()),
    ] {
        v.push(case(
            "optimizer",
            compiled(mlp(), opt, Loss::Mse),
            "optimizer",
        ));
    }
    // チェーンの静的検証（`plan_train_chain` と同じ述語。PR #4469 Codex P1）。
    v.push(case(
        "活性化のない中間 Linear",
        mse(Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_linear(8, 2, 2)
            .unwrap()),
        "activation None",
    ));
    v.push(case(
        "3 層の途中が活性化なし",
        mse(Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_relu()
            .add_linear(8, 8, 2)
            .unwrap()
            .add_linear(8, 2, 3)
            .unwrap()),
        "layer 1 activation None",
    ));
    v.push(case(
        "恒等 Dropout を外すと活性化のない中間 Linear",
        mse(Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_dropout(0.0)
            .unwrap()
            .add_linear(8, 2, 2)
            .unwrap()),
        "activation None",
    ));
    v.push(case(
        "最終出力幅 0",
        mse(Sequential::new().add_linear(4, 0, 1).unwrap()),
        "zero-width",
    ));
    v.push(case(
        "活性化つきで最終出力幅 0",
        mse(Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_relu()
            .add_linear(8, 0, 2)
            .unwrap()),
        "zero-width",
    ));
    // optimizer の設定: momentum != 0 の SGD（速度バッファの書き戻し経路がない）。
    for (momentum, nesterov) in [(0.9f32, false), (0.9, true)] {
        let mut cfg = SgdConfig::new(0.05);
        cfg.momentum = momentum;
        cfg.nesterov = nesterov;
        v.push(case(
            "momentum 付き SGD",
            compiled(mlp(), Optimizer::Sgd(cfg), Loss::Mse),
            "momentum",
        ));
    }
    // 組合せ。
    let mut amp = mlp();
    amp.compile_with_amp(sgd(), Loss::Mse, AmpConfig::new(AmpDType::F16))
        .unwrap();
    v.push(case("AMP", amp, "AMP"));
    let mut groups = mlp();
    groups
        .compile_with_param_groups(sgd(), Loss::Mse, &[ParamGroup::new(vec![0], 0.1, 0.0)])
        .unwrap();
    v.push(case("param groups", groups, "param groups"));
    let mut c = case("累積", mse(mlp()), "accumulate_steps");
    c.config = FitConfig::new(2, 3).accumulate_steps(2);
    v.push(c);
    let mut c = case("Ema", mse(mlp()), "Ema");
    c.extra = vec![Callback::Ema(EmaCallback::new(0.9).unwrap())];
    v.push(c);
    let mut c = case("Swa", mse(mlp()), "Swa");
    c.extra = vec![Callback::Swa(
        SwaCallback::new(1, 0.05, 1, SwaAnneal::Linear).unwrap(),
    )];
    v.push(c);
    let mut c = case("validation_split", mse(mlp()), "validation_split");
    c.config = FitConfig::new(2, 3).validation_split(0.25);
    v.push(c);
    // eval 経路: 検証つきで Sigmoid を含むモデル。
    let mut c = case(
        "eval 経路",
        mse(Sequential::new()
            .add_linear(4, 8, 1)
            .unwrap()
            .add_sigmoid()
            .add_linear(8, 2, 2)
            .unwrap()),
        "評価経路",
    );
    c.with_validation = true;
    v.push(c);
    v
}

/// テスト専用の一時ディレクトリ（排他作成・0700・Drop で削除）。
/// 予測可能な共有 tmp パスへ `std::fs::write` するとシンボリックリンクをたどって別ファイルを
/// 上書きしうるため、`create_dir`（既存なら失敗）で新規作成したディレクトリの中だけを使う。
struct TmpDir(std::path::PathBuf);

impl TmpDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..64 {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("fit_on_4375_{}_{nanos}_{n}", std::process::id()));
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

    fn csv(&self, name: &str) -> std::path::PathBuf {
        self.0.join(name)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rejects_every_item_before_any_side_effect() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let xv = data(4, 4, 0.3);
    let yv = data(4, 2, 0.4);
    let mut stateful = 0usize;
    for (idx, mut c) in rejection_cases().into_iter().enumerate() {
        // 事前に CPU の fit で EarlyStopping に状態を持たせる（リセットされれば best_value が変わる）。
        let tmp = TmpDir::new();
        let csv_path = tmp.csv(&format!("log_{idx}.csv"));
        let mut cbs = vec![Callback::EarlyStopping(
            EarlyStopping::new(3).monitor(Monitor::Loss),
        )];
        // 事前走行できないモデル（AMP・空モデル等）があるため、可能なときだけ温める。
        let warmed = c
            .model
            .fit_with_callbacks(&x, &y, FitConfig::new(1, 3), None, &mut cbs)
            .is_ok();
        cbs.push(Callback::CsvLogger(CsvLogger::new(&csv_path)));
        cbs.append(&mut c.extra);
        let best_before = match &cbs[0] {
            Callback::EarlyStopping(es) => es.best_value(),
            _ => unreachable!(),
        };
        // 損失が非有限になる構成では best が付かないため、状態を持てた件数を最後にまとめて確認する。
        if warmed && best_before.is_some() {
            stateful += 1;
        }
        let w_before = bits(&c.model);
        let training_before = c.model.training();

        let r = c.model.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            c.config,
            c.with_validation.then_some((&xv, &yv)),
            &mut cbs,
            &[],
        );
        let msg = unsupported_msg(r);
        assert!(
            msg.contains(c.word),
            "{}: 語 {} が出ない: {msg}",
            c.label,
            c.word
        );
        assert!(
            msg.contains("Sequential::fit_on_with_callbacks"),
            "{}: {msg}",
            c.label
        );
        assert!(
            !msg.contains("#4376"),
            "{}: 暫定本体の理由と区別できない: {msg}",
            c.label
        );
        // 位置の証明: リセット前・begin_fit 前・モード変更前に止まっている。
        let best_after = match &cbs[0] {
            Callback::EarlyStopping(es) => es.best_value(),
            _ => unreachable!(),
        };
        assert_eq!(
            best_before, best_after,
            "{}: EarlyStopping がリセットされた",
            c.label
        );
        assert!(
            !csv_path.exists(),
            "{}: ロガーの begin_fit が走った",
            c.label
        );
        assert_eq!(bits(&c.model), w_before, "{}: 重みが変わった", c.label);
        assert!(
            c.model.is_compiled(),
            "{}: compiled が戻っていない",
            c.label
        );
        assert_eq!(c.model.training(), training_before, "{}", c.label);
    }
    assert!(
        stateful >= 10,
        "EarlyStopping の状態を持てたケースが少ない: {stateful}"
    );
}

#[test]
fn zero_validation_split_and_lambda_and_drop_last_are_not_rejected() {
    // 通る構成は E1 を抜けて #4376 の学習ループへ進む（`Ok(History)`）。
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let mut m = compiled(mlp(), sgd(), Loss::Mse);
    let w0 = bits(&m);
    let cfg = FitConfig::new(2, 3).validation_split(0.0).drop_last(true);
    let mut cbs = vec![Callback::Lambda(LambdaCallback::on_epoch_end(
        |_, _| Ok(()),
    ))];
    let h = m
        .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg, None, &mut cbs, &[])
        .expect("E1 を通る構成は学習できる");
    assert_eq!(h.loss.len(), 2);
    // 終了時にホストへ書き戻される（重みが更新される）。
    assert_ne!(bits(&m), w0);
    assert!(m.is_compiled());
}

#[test]
fn supported_configs_pass_e1_for_all_stage1_variants() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    for opt in [
        sgd(),
        Optimizer::Adam(AdamConfig::default()),
        Optimizer::AdamW(AdamWConfig::default()),
    ] {
        let mut m = compiled(mlp(), opt, Loss::Mse);
        let h = m
            .fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 3))
            .expect("学習できる");
        assert_eq!(h.loss.len(), 1);
    }
    // CrossEntropy（i32 ラベル）と p = 0 の Dropout 系。
    let labels = Tensor::new(vec![0i32, 1, 0, 1, 0, 1], &[6]).unwrap();
    let m = Sequential::new()
        .add_dropout(0.0)
        .unwrap()
        .add_linear(4, 2, 1)
        .unwrap();
    let mut m = compiled(m, sgd(), Loss::CrossEntropy);
    let h = m
        .fit_on(Device::Cpu, &x, &labels, FitConfig::new(1, 3))
        .expect("学習できる");
    assert_eq!(h.loss.len(), 1);
}

#[test]
fn device_errors_are_backend_errors_identical_to_tape_for() {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let mut m = compiled(mlp(), sgd(), Loss::Mse);
    let w0 = bits(&m);
    let mut cbs = vec![Callback::EarlyStopping(
        EarlyStopping::new(3).monitor(Monitor::Loss),
    )];
    let expected = format!("{:?}", crate::tape_for(Device::Rocm(1)).unwrap_err());
    let r = m.fit_on_with_callbacks(
        Device::Rocm(1),
        &x,
        &y,
        FitConfig::new(1, 3),
        None,
        &mut cbs,
        &[],
    );
    match r {
        Err(AutodiffError::Backend(e)) => assert_eq!(format!("{e:?}"), expected),
        other => panic!("Backend(e) を期待: {other:?}"),
    }
    assert_eq!(bits(&m), w0);
    assert!(m.is_compiled());
}

/// 既存の検証群のエラーが E1 より先に、既存入口（`fit_with_metrics`）と同じ variant・本文で返る。
/// 土台のモデルは E1 で拒否される構成（SiLU・L1）にして、E1 が先に走れば `Unsupported` になる状態にする。
fn assert_existing_error_wins(
    label: &str,
    build: impl Fn() -> Sequential,
    config: FitConfig,
    validation: bool,
    cbs: impl Fn() -> Vec<Callback>,
    metrics: &[Metrics],
) {
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let xv = data(4, 4, 0.3);
    let yv = data(4, 2, 0.4);
    let val = validation.then_some((&xv, &yv));
    let mut host_cbs = cbs();
    let host = build()
        .fit_with_metrics(&x, &y, config, val, &mut host_cbs, metrics)
        .expect_err(label);
    let mut dev_cbs = cbs();
    let dev = build()
        .fit_on_with_callbacks(Device::Cpu, &x, &y, config, val, &mut dev_cbs, metrics)
        .expect_err(label);
    assert!(
        !matches!(dev, AutodiffError::Backend(_)),
        "{label}: E1 が先に走った: {dev:?}"
    );
    let norm = |e: &AutodiffError, _m: &str| {
        format!("{e:?}")
            .replace("fit_with_metrics", "M")
            .replace("fit_on_with_callbacks", "M")
    };
    assert_eq!(
        norm(&host, "Sequential::fit_with_metrics"),
        norm(&dev, "Sequential::fit_on_with_callbacks"),
        "{label}"
    );
}

#[derive(Debug)]
struct ParamLayer {
    w: Tensor<f32>,
}

impl crate::nn::Module for ParamLayer {
    fn forward<'t>(
        &self,
        _tape: crate::TapeRef<'t>,
        input: &crate::Var<'t>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        Ok(*input)
    }
    fn named_parameters(&self) -> Vec<(String, &Tensor<f32>)> {
        vec![("w".to_string(), &self.w)]
    }
}

#[test]
fn existing_validation_errors_come_before_e1() {
    let unsupported = || compiled(mlp().add_silu(), sgd(), Loss::L1);
    let none = Vec::new;
    // 未 compile。
    assert_existing_error_wins(
        "未 compile",
        || mlp().add_silu(),
        FitConfig::new(1, 3),
        false,
        none,
        &[],
    );
    assert_existing_error_wins(
        "epochs == 0",
        unsupported,
        FitConfig::new(0, 3),
        false,
        none,
        &[],
    );
    assert_existing_error_wins(
        "パラメータ持ち add_module",
        || {
            compiled(
                mlp().add_silu().add_module(ParamLayer {
                    w: Tensor::new(vec![0.0f32; 2], &[2]).unwrap(),
                }),
                sgd(),
                Loss::L1,
            )
        },
        FitConfig::new(1, 3),
        false,
        none,
        &[],
    );
    assert_existing_error_wins(
        "batch_first=false の MHA",
        || {
            compiled(
                Sequential::new()
                    .add_multihead_attention_with_config(
                        crate::compat::MultiheadAttentionConfig::new(4, 2).with_batch_first(false),
                        1,
                    )
                    .unwrap(),
                sgd(),
                Loss::L1,
            )
        },
        FitConfig::new(1, 3),
        false,
        none,
        &[],
    );
    assert_existing_error_wins(
        "accumulate_steps == 0",
        unsupported,
        FitConfig::new(1, 3).accumulate_steps(0),
        false,
        none,
        &[],
    );
    assert_existing_error_wins(
        "Ema の重複",
        unsupported,
        FitConfig::new(1, 3),
        false,
        || {
            vec![
                Callback::Ema(EmaCallback::new(0.9).unwrap()),
                Callback::Ema(EmaCallback::new(0.9).unwrap()),
            ]
        },
        &[],
    );
    assert_existing_error_wins(
        "validation_split と明示 validation の併用",
        unsupported,
        FitConfig::new(1, 3).validation_split(0.25),
        true,
        none,
        &[],
    );
    assert_existing_error_wins(
        "Monitor::ValLoss で validation なし",
        unsupported,
        FitConfig::new(1, 3),
        false,
        || {
            vec![Callback::EarlyStopping(
                EarlyStopping::new(2).monitor(Monitor::ValLoss),
            )]
        },
        &[],
    );
    assert_existing_error_wins(
        "metrics 非空で validation なし",
        unsupported,
        FitConfig::new(1, 3),
        false,
        none,
        &[Metrics::Accuracy],
    );
    assert_existing_error_wins(
        "T = f32 で metrics",
        unsupported,
        FitConfig::new(1, 3),
        true,
        none,
        &[Metrics::Accuracy],
    );
    assert_existing_error_wins(
        "RmsProp と LrSchedule",
        || {
            compiled(
                mlp().add_silu(),
                Optimizer::RmsProp(RmsPropConfig::default()),
                Loss::L1,
            )
        },
        FitConfig::new(1, 3),
        false,
        || {
            vec![Callback::LrSchedule(LrSchedule::per_epoch(
                crate::optim::StepLr::new(0.1, 1, 0.5).unwrap(),
            ))]
        },
        &[],
    );
}

#[test]
fn checks_after_e1_keep_existing_errors_and_unsupported_wins_for_bad_models() {
    let x = data(6, 4, 0.1);
    let y_short = data(5, 2, 0.2);
    let y = data(6, 2, 0.2);
    // E1 を通る構成: batch_size == 0・行数不一致は既存 `fit` と同じ InvalidArgument。
    let host_bs = compiled(mlp(), sgd(), Loss::Mse)
        .fit(&x, &y, FitConfig::new(1, 0))
        .unwrap_err();
    let dev_bs = compiled(mlp(), sgd(), Loss::Mse)
        .fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 0))
        .unwrap_err();
    assert!(
        matches!(dev_bs, AutodiffError::InvalidArgument(_)),
        "{dev_bs:?}"
    );
    let norm = |e: &AutodiffError, m: &str| format!("{e:?}").replace(m, "Sequential::M");
    assert_eq!(
        norm(&host_bs, "Sequential::fit"),
        norm(&dev_bs, "Sequential::fit_on")
    );
    let host_rows = compiled(mlp(), sgd(), Loss::Mse)
        .fit(&x, &y_short, FitConfig::new(1, 3))
        .unwrap_err();
    let dev_rows = compiled(mlp(), sgd(), Loss::Mse)
        .fit_on(Device::Cpu, &x, &y_short, FitConfig::new(1, 3))
        .unwrap_err();
    assert_eq!(
        norm(&host_rows, "Sequential::fit"),
        norm(&dev_rows, "Sequential::fit_on")
    );
    // 決定記録 §4 E1 は既存の検査を前倒ししない: 未対応モデルかつ batch_size == 0 は
    // ローダー構築（E1 より後）に届く前に E1 の Unsupported になる。
    let mut bad = compiled(mlp().add_silu(), sgd(), Loss::Mse);
    let msg = unsupported_msg(bad.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 0)));
    assert!(msg.contains("Silu"), "{msg}");
}

#[test]
fn e1_rejection_keeps_existing_log_and_early_stopping_but_passing_runs_begin_fit() {
    // 処理順の復元（#4376。決定記録 §4）: E1 が拒否する構成（ModelCheckpoint の併用）は
    // begin_fit（ロガーの truncate）・EarlyStopping のリセットより前に返すため、既存ログと
    // EarlyStopping の状態は保たれる。E1 を通る構成は Host と同じ順で begin_fit が走り、ログを書き直す。
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let mut m = compiled(mlp(), sgd(), Loss::Mse);
    let tmp = TmpDir::new();
    let path = tmp.csv("stub.csv");
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("既存ログの排他作成");
        f.write_all(b"keep,me\n1,2\n").expect("既存ログ");
    }
    let mut cbs = vec![
        Callback::EarlyStopping(EarlyStopping::new(3).monitor(Monitor::Loss)),
        Callback::CsvLogger(CsvLogger::new(&path)),
        Callback::ModelCheckpoint(
            crate::compat::callbacks::ModelCheckpoint::new().monitor(Monitor::Loss),
        ),
    ];
    let mut warm = vec![Callback::EarlyStopping(
        EarlyStopping::new(3).monitor(Monitor::Loss),
    )];
    m.fit_with_callbacks(&x, &y, FitConfig::new(1, 3), None, &mut warm)
        .expect("事前学習");
    cbs[0] = warm.remove(0);
    let best_before = match &cbs[0] {
        Callback::EarlyStopping(es) => es.best_value(),
        _ => unreachable!(),
    };
    assert!(best_before.is_some(), "事前学習で best_value が付かない");
    let w0 = bits(&m);
    let msg = unsupported_msg(m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(1, 3),
        None,
        &mut cbs,
        &[],
    ));
    assert!(msg.contains("#4377"), "{msg}");
    let kept = std::fs::read_to_string(&path).expect("既存ログ");
    assert_eq!(kept, "keep,me\n1,2\n", "既存ログが上書きされた");
    let best_after = match &cbs[0] {
        Callback::EarlyStopping(es) => es.best_value(),
        _ => unreachable!(),
    };
    assert_eq!(
        best_before, best_after,
        "E1 拒否で EarlyStopping がリセットされた"
    );
    assert_eq!(bits(&m), w0);

    // ModelCheckpoint を外すと E1 を通り、begin_fit がログを書き直して epoch 行を足す。
    cbs.pop();
    m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(2, 3),
        None,
        &mut cbs,
        &[],
    )
    .expect("学習できる");
    let log = std::fs::read_to_string(&path).expect("ログ");
    assert!(
        log.starts_with("epoch,"),
        "begin_fit がヘッダを書いていない: {log}"
    );
    assert!(!log.contains("keep,me"), "既存ログが残っている: {log}");
    assert_eq!(log.lines().count(), 3, "ヘッダ + 2 epoch: {log}");
}

#[test]
fn zero_p_dropout_with_validation_passes_e1_for_eval_path() {
    // P1 指摘: Linear -> Dropout(p=0) は検証データ付きでも学習・評価の両方で恒等として通す
    // （決定記録 §9）。#4376 で検証付きの学習が `Ok` で完了する（計画側で ChainStep を組む）。
    let x = data(6, 4, 0.1);
    let y = data(6, 2, 0.2);
    let m0 = Sequential::new()
        .add_linear(4, 2, 1)
        .unwrap()
        .add_dropout(0.0)
        .unwrap();
    let mut m = compiled(m0, sgd(), Loss::Mse);
    let h = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 3),
            Some((&x, &y)),
            &mut [],
            &[],
        )
        .expect("検証付きでも学習できる");
    assert_eq!(h.val_loss.len(), 1);
}

#[test]
fn empty_model_with_existing_fit_is_observed_and_fit_on_rejects_it() {
    // 事実の確認（決定記録 §17 の #4375 の節に記録する）: 空モデルは compile も既存 `fit` の検証群も
    // 拒否しない。x と y が同形状なら重みのない MSE として学習が `Ok` で完了する。
    let x = data(6, 2, 0.1);
    let y = data(6, 2, 0.2);
    let mut m = compiled(Sequential::new(), sgd(), Loss::Mse);
    match m.fit(&x, &y, FitConfig::new(2, 3)) {
        Ok(h) => assert_eq!(h.loss.len(), 2),
        Err(e) => panic!("空モデルの既存 fit は Ok のはず: {e:?}"),
    }
    let mut m = compiled(Sequential::new(), sgd(), Loss::Mse);
    let msg = unsupported_msg(m.fit_on(Device::Cpu, &x, &y, FitConfig::new(2, 3)));
    assert!(msg.contains("空モデル"), "{msg}");
}
