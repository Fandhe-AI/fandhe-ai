//! `transformer_encoder` を含むモデルの `Sequential::fit_on`（GPU 学習入口）の結合テスト。
//! 正は `docs/compat-gpu-fit-entry-decision.md` §9・§10・§13 判断 9・§17。公開 API のみを使う。
//!
//! # 分岐
//! - **CPU・TEL（Mean あり・なし）**（M1 ハンズオン形・M2・M2'）: `fit_on`（MSE・SGD・検証データなし）が通り、
//!   パラメータが更新される。MHA 列の CrossEntropy（#4537）・Adam 系・検証データは E1 が `Unsupported` で拒否する
//!   （パラメータは bit 不変）。ハンズオンは分類器の形だが、CE での学習は開かない。CPU の `fit` との
//!   比較・バッチ列の一致は `compat/training/fit_on_{transformer_encoder_tests_4498,mean_tests_4499}.rs`
//!   （lib 内テスト）が担う。
//! - **CUDA**: `DeviceFitCaps::transformer_encoder`・`mean` が false のまま E1 が拒否する（残差・Mean 部品なし）。
//! - **Metal**: 残差部品があり TEL は受理する（M2'。MSE・SGD・検証データなし）。Mean 部品はないため Mean を含む
//!   M1・M2 は拒否のまま。CE・Adam・検証データは CPU と同じく拒否する。
//!
//! - CI で実行: `Device::Cpu` での受理（M1・M2・M2'）・拒否（CE・Adam・検証データ）
//! - `#[ignore]`: CUDA 実機での拒否、Metal 実機での M2' の受理と Mean 入りの拒否。ROCm は `memory_ops()` が `None` で
//!   モデル判定の前に別の理由で止まり本件の証明にならないため置かない。
//!   CUDA 版は `fandhe_ai::available_devices()` に `Device::Cuda(0)` が無ければスキップする。
//!
//! 実機: `cargo test -p fandhe-ai --test compat_sequential_fit_on_transformer_encoder -- --ignored --test-threads=1`

use fandhe_ai::compat::{Callback, EarlyStopping, FitConfig, Loss, Optimizer, Sequential};
use fandhe_ai::optim::{AdamConfig, SgdConfig};
use fandhe_ai::{AutodiffError, BackendError, Device, Tensor};

const VOCAB: usize = 10;
const D_MODEL: usize = 8;
const SEQ: usize = 5;
const BATCH: usize = 6;
const CLASSES: usize = 3;

fn tensor(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は一致させている")
}

fn ramp(shape: &[usize], scale: f32) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    tensor(
        (0..n)
            .map(|v| ((v * 31 % 17) as f32) * scale - 1.3)
            .collect(),
        shape,
    )
}

/// 全学習可能パラメータの bit 列（拒否がモデルを変えないことの確認用）。
fn bits(model: &Sequential) -> Vec<Vec<u32>> {
    model
        .trainable_parameters()
        .iter()
        .map(|t| {
            t.contiguous()
                .as_slice()
                .expect("contiguous() 後は as_slice が Some")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

fn token_ids() -> Tensor<f32> {
    tensor(
        (0..BATCH * SEQ)
            .map(|i| ((i * 7 + 3) % VOCAB) as f32)
            .collect(),
        &[BATCH, SEQ],
    )
}

fn class_ids() -> Tensor<i32> {
    Tensor::new((0..BATCH).map(|i| (i % CLASSES) as i32).collect(), &[BATCH]).expect("fixture")
}

/// M1: ハンズオン形（embedding → transformer_encoder → 系列平均 → linear）。
fn handson_model() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, D_MODEL, None, 1)
        .unwrap()
        .add_transformer_encoder(D_MODEL, 2, 16, 2)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D_MODEL, CLASSES, 3)
        .unwrap()
}

/// M2' （#4498）: TransformerEncoder → Flatten → Linear。Mean を含まない受け入れ形（入力は f32 の rank 3）。
fn encoder_flatten_model() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D_MODEL, 2, 16, 2)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(SEQ * D_MODEL, CLASSES, 3)
        .unwrap()
}

/// M2: 層 0 が TransformerEncoder で Mean を含む（入力は f32 の rank 3）。
fn encoder_only_model() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D_MODEL, 2, 16, 2)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D_MODEL, CLASSES, 3)
        .unwrap()
}

fn unsupported_reason(err: AutodiffError) -> String {
    match err {
        AutodiffError::Backend(BackendError::Unsupported(m)) => m,
        other => panic!("Unsupported のはずが {other:?}"),
    }
}

/// `words` のいずれかを含む（`None` は語を固定しない）。実機では `MemoryOps` 由来の拒否と区別する。
fn check_reason(reason: &str, words: Option<&[&str]>, device: Device) {
    if let Some(ws) = words {
        assert!(
            ws.iter().any(|w| reason.contains(w)),
            "層の語 {ws:?} を含むはず: {reason}"
        );
    }
    // CPU（CI）では能力判定の語を問わない。実機（CUDA・Metal）では MemoryOps 由来の拒否と区別する。
    if !matches!(device, Device::Cpu) {
        assert!(
            !reason.contains("MemoryOps"),
            "能力判定ではなくモデル判定で止まるはず: {reason}"
        );
    }
}

/// 3 つの損失・optimizer の組と `fit_on_with_callbacks` で拒否され、副作用がないことを確かめる。
fn assert_rejected(
    device: Device,
    build: fn() -> Sequential,
    x: &Tensor<f32>,
    words: Option<&[&str]>,
) {
    let y_mse = ramp(&[BATCH, CLASSES], 0.3);
    let y_ce = class_ids();
    let cfg = || FitConfig::new(2, 2).shuffle(false);

    for (name, ce, adam) in [
        ("Mse+Sgd", false, false),
        ("CE+Adam", true, true),
        ("CE+Sgd", true, false),
    ] {
        let mut m = build();
        let opt = if adam {
            Optimizer::Adam(AdamConfig {
                lr: 0.01,
                ..AdamConfig::default()
            })
        } else {
            Optimizer::Sgd(SgdConfig::new(0.05))
        };
        m.compile(opt, if ce { Loss::CrossEntropy } else { Loss::Mse })
            .unwrap();

        let before = bits(&m);
        let res = if ce {
            m.fit_on(device, x, &y_ce, cfg())
        } else {
            m.fit_on(device, x, &y_mse, cfg())
        };
        // Ok なら CPU へ黙ってフォールバックしたことになる（fail-closed 契約違反）。
        let err = res.expect_err(&format!("{name}: fit_on は拒否されるはず"));
        check_reason(&unsupported_reason(err), words, device);
        assert_eq!(before, bits(&m), "{name}: 拒否でパラメータは変わらない");

        // 対照: 同じモデルにホストの fit は通り、先頭パラメータが更新される。
        let h = if ce {
            m.fit(x, &y_ce, cfg())
        } else {
            m.fit(x, &y_mse, cfg())
        }
        .unwrap_or_else(|e| panic!("{name}: ホストの fit は通るはず: {e:?}"));
        assert!(h.loss.iter().all(|l| l.is_finite()), "{name}: {:?}", h.loss);
        assert_ne!(before[0], bits(&m)[0], "{name}: ホスト fit で更新される");
    }

    // fit_on_with_callbacks でも同じ型で拒否される（検証データ・EarlyStopping 付き）。
    let mut m = build();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let mut cbs = [Callback::EarlyStopping(EarlyStopping::new(3))];
    let err = m
        .fit_on_with_callbacks(device, x, &y_mse, cfg(), Some((x, &y_mse)), &mut cbs, &[])
        .expect_err("fit_on_with_callbacks も拒否されるはず");
    check_reason(&unsupported_reason(err), words, device);
}

/// Mse+Sgd の `fit_on` が `device` で `Unsupported`（`words` のいずれかを含む）になり、副作用がないこと。
fn assert_mse_sgd_rejected(
    device: Device,
    build: fn() -> Sequential,
    x: &Tensor<f32>,
    words: &[&str],
) {
    let y = ramp(&[BATCH, CLASSES], 0.3);
    let mut m = build();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let before = bits(&m);
    let err = m
        .fit_on(device, x, &y, FitConfig::new(2, 2).shuffle(false))
        .expect_err("fit_on は拒否されるはず");
    check_reason(&unsupported_reason(err), Some(words), device);
    assert_eq!(before, bits(&m), "拒否でパラメータは変わらない");
}

fn assert_all_models_rejected(device: Device) {
    // CUDA は #4510 で Embedding が開いたため、TransformerEncoder・Mean（残差・Mean の部品なし）の層フラグで拒否される。
    let layer_words = ["Embedding", "TransformerEncoder", "Mean"];
    assert_rejected(device, handson_model, &token_ids(), Some(&layer_words));
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    assert_rejected(device, encoder_only_model, &x3, Some(&layer_words));
    assert_mse_sgd_rejected(device, encoder_flatten_model, &x3, &["TransformerEncoder"]);
}

/// #4499: Mean を含む M1（ハンズオン形）・M2 は CPU の `fit_on` で学習できる（MSE・SGD・検証データなし）。
/// CrossEntropy・Adam・検証データは E1 が拒否し、パラメータは bit 不変。
#[test]
fn fit_on_cpu_trains_models_with_mean() {
    let cfg = || FitConfig::new(2, 2).shuffle(false);
    let y = ramp(&[BATCH, CLASSES], 0.3);
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    let x_ids = token_ids();
    for (name, build, x) in [
        ("M1", handson_model as fn() -> Sequential, &x_ids),
        ("M2", encoder_only_model as fn() -> Sequential, &x3),
    ] {
        let mut m = build();
        m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
            .unwrap();
        let before = bits(&m);
        let h = m
            .fit_on(Device::Cpu, x, &y, cfg())
            .unwrap_or_else(|e| panic!("{name}: Mean を含むモデルは CPU の fit_on が通る: {e:?}"));
        assert!(h.loss.iter().all(|l| l.is_finite()), "{name}: {:?}", h.loss);
        assert_ne!(before[0], bits(&m)[0], "{name}: 先頭パラメータが更新される");

        // CrossEntropy（#4537）・Adam・検証データは E1 が拒否し、パラメータは bit 不変。
        let mut m = build();
        m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
            .unwrap();
        let before = bits(&m);
        let err = m
            .fit_on(Device::Cpu, x, &class_ids(), cfg())
            .expect_err("CE は拒否");
        unsupported_reason(err);
        assert_eq!(before, bits(&m), "{name}: CE");

        let mut m = build();
        m.compile(
            Optimizer::Adam(AdamConfig {
                lr: 0.01,
                ..AdamConfig::default()
            }),
            Loss::Mse,
        )
        .unwrap();
        let before = bits(&m);
        let err = m
            .fit_on(Device::Cpu, x, &y, cfg())
            .expect_err("Adam は拒否");
        unsupported_reason(err);
        assert_eq!(before, bits(&m), "{name}: Adam");

        let mut m = build();
        m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
            .unwrap();
        let before = bits(&m);
        let mut cbs = [Callback::EarlyStopping(EarlyStopping::new(3))];
        let err = m
            .fit_on_with_callbacks(Device::Cpu, x, &y, cfg(), Some((x, &y)), &mut cbs, &[])
            .expect_err("検証データ付きは拒否");
        unsupported_reason(err);
        assert_eq!(before, bits(&m), "{name}: 検証データ");
    }
}

/// Mean を含まない TEL 入りモデルが `device` の `fit_on` で学習でき、CE・Adam 系・検証データは拒否される
/// （拒否ではパラメータは bit 不変）ことを確かめる。
fn assert_trains_transformer_encoder_without_mean(device: Device) {
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    let y = ramp(&[BATCH, CLASSES], 0.3);
    let cfg = || FitConfig::new(2, 2).shuffle(false);

    let mut m = encoder_flatten_model();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let before = bits(&m);
    let h = m
        .fit_on(device, &x3, &y, cfg())
        .expect("Mean を含まない TEL は fit_on が通る");
    assert!(h.loss.iter().all(|l| l.is_finite()), "{:?}", h.loss);
    assert_ne!(before[0], bits(&m)[0], "先頭パラメータが更新される");

    // CrossEntropy（MHA 列は #4537）・Adam 系・検証データは E1 が拒否し、パラメータは bit 不変。
    let mut m = encoder_flatten_model();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::CrossEntropy)
        .unwrap();
    let before = bits(&m);
    let err = m
        .fit_on(device, &x3, &class_ids(), cfg())
        .expect_err("CE は拒否");
    unsupported_reason(err);
    assert_eq!(before, bits(&m));

    let mut m = encoder_flatten_model();
    m.compile(
        Optimizer::Adam(AdamConfig {
            lr: 0.01,
            ..AdamConfig::default()
        }),
        Loss::Mse,
    )
    .unwrap();
    let before = bits(&m);
    let err = m.fit_on(device, &x3, &y, cfg()).expect_err("Adam は拒否");
    unsupported_reason(err);
    assert_eq!(before, bits(&m));

    let mut m = encoder_flatten_model();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.05)), Loss::Mse)
        .unwrap();
    let before = bits(&m);
    let mut cbs = [Callback::EarlyStopping(EarlyStopping::new(3))];
    let err = m
        .fit_on_with_callbacks(device, &x3, &y, cfg(), Some((&x3, &y)), &mut cbs, &[])
        .expect_err("検証データ付きは拒否");
    unsupported_reason(err);
    assert_eq!(before, bits(&m));
}

/// #4498: Mean を含まない TEL 入りモデルは CPU の `fit_on` で学習できる。
#[test]
fn fit_on_cpu_trains_transformer_encoder_without_mean() {
    assert_trains_transformer_encoder_without_mean(Device::Cpu);
}

/// CUDA 機材の不在だけを理由文で返す（`fit_on_parity_tests_4378.rs::device_unavailable` と同じ 3 条件）。
/// 不在とみなすのは (1) `DriverUnavailable`（libcuda を読み込めない）、(2) `CUDA_ERROR_NO_DEVICE`、
/// (3) デバイス 0 件の 3 つだけ。それ以外の列挙・初期化エラーは機材があるのに壊れた回帰なので panic で失敗にする
/// （`available_devices()` は初期化障害も空列挙へ畳むためスキップ判定に使わない）。
fn cuda_absent_reason() -> Option<String> {
    match fandhe_ai_backend_cuda::CudaDevice::device_count() {
        Err(e @ fandhe_ai_backend_cuda::CudaError::DriverUnavailable { .. }) => {
            Some(format!("CUDA ドライバを読み込めない: {e}"))
        }
        Err(fandhe_ai_backend_cuda::CudaError::Driver(e))
            if format!("{e:?}").contains("CUDA_ERROR_NO_DEVICE") =>
        {
            Some(format!(
                "CUDA デバイスが無い（CUDA_ERROR_NO_DEVICE）: {e:?}"
            ))
        }
        Err(e) => panic!("CUDA の初期化・列挙に失敗（機材の不在ではないためスキップしない）: {e}"),
        Ok(0) => Some("CUDA デバイス 0 件".to_string()),
        Ok(_) => None,
    }
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
fn cuda_fit_on_rejects_transformer_encoder_models() {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // CUDA がない環境では fit_on がモデル判定（E1）より前に CudaUnavailable を返す（本体の正しい挙動）。
    // その場合は Unsupported の判定に届かず本件の証明にならないため、失敗ではなくスキップにする（#4650）。
    if let Some(reason) = cuda_absent_reason() {
        eprintln!("CUDA 機材なしのためスキップ（実機依存テスト）: {reason}");
        return;
    }
    assert_all_models_rejected(Device::Cuda(0));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn metal_fit_on_trains_transformer_encoder_and_rejects_mean() {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // Mean を含む M1・M2 は Mean 部品がないため、層名つきで拒否のまま（CPU の fit は通る）。
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    assert_rejected(Device::Metal, handson_model, &token_ids(), Some(&["Mean"]));
    assert_rejected(Device::Metal, encoder_only_model, &x3, Some(&["Mean"]));
    // Mean を含まない TEL は MSE・SGD で学習でき、CE・Adam 系・検証データは拒否される。
    assert_trains_transformer_encoder_without_mean(Device::Metal);
}
