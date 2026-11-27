//! `transformer_encoder` を含むモデルの `Sequential::fit_on`（GPU 学習入口）の結合テスト（イシュー #4391・親 #4386）。
//! 正は `docs/compat-gpu-fit-entry-decision.md` §9・§10・§13 判断 9・§17。公開 API のみを使う。
//!
//! # 適用した分岐
//! #4391 の受け入れ条件は、#4386 での `add_transformer_encoder` の扱いで範囲が決まる。2026-11-27 時点で
//! #4386 にその決定は記録されておらず、E1（静的事前検査）も `Embedding`・`LayerNorm`・
//! `MultiheadAttention`・`TransformerEncoder` を拒否したままである。承認記録の決定 9 に従い
//! 「`Unsupported` のまま段階 3 を完了扱い」とし、本ファイルは **型付きの `Unsupported` で止まり、
//! CPU へ黙ってフォールバックせず、モデルも壊さない**ことの確認にとどめる。
//!
//! - CI で実行: `Device::Cpu` での拒否（M1 ハンズオン形・M2 TransformerEncoder 単独）
//! - `#[ignore]`: CUDA・Metal 実機での拒否（実機は未実測）。ROCm は `memory_ops()` が `None` で
//!   モデル判定の前に別の理由で止まり本件の証明にならないため置かない。
//!
//! 同一デバイスの独立参照との bit 一致・CPU の `fit` との REQ-2 比較・離散結果の直接比較は、
//! 対応が決まった後の後続 issue へ申し送る（起票は所有者の確認事項）。tolerance・判定式は変えない。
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

/// M2: 層 0 が TransformerEncoder（入力は f32 の rank 3）。拒否要因が TE 自身であることを示す。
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

fn assert_both_models(device: Device) {
    // M1 は現状層 0 の Embedding で止まる。E1 解除で壊れないよう、層の語は広めに取る。
    assert_rejected(
        device,
        handson_model,
        &token_ids(),
        Some(&["Embedding", "TransformerEncoder"]),
    );
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    assert_rejected(
        device,
        encoder_only_model,
        &x3,
        Some(&["TransformerEncoder"]),
    );
}

#[test]
fn fit_on_cpu_rejects_handson_transformer_model() {
    // CPU では語を固定しない（理由文の層名は E1 の解除状況で変わる）。
    assert_rejected(Device::Cpu, handson_model, &token_ids(), None);
}

#[test]
fn fit_on_cpu_rejects_transformer_encoder_layer() {
    let x3 = ramp(&[BATCH, SEQ, D_MODEL], 0.1);
    assert_rejected(
        Device::Cpu,
        encoder_only_model,
        &x3,
        Some(&["TransformerEncoder"]),
    );
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
fn cuda_fit_on_rejects_transformer_encoder_models() {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    assert_both_models(Device::Cuda(0));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn metal_fit_on_rejects_transformer_encoder_models() {
    assert_both_models(Device::Metal);
}
