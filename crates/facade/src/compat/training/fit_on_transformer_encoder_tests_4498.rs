//! イシュー #4498: `fit_on` の E1 が TransformerEncoderLayer（Mean を含まない構成。Mean は #4499 の
//! `fit_on_mean_tests_4499.rs`）を CPU で受理することの
//! 結合テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§17 の #4498 の節。内部合成の 7 ノード列は
//! #4497 の常駐チェーン側が実装済み）。
//!
//! # 構成
//! - (a) 受理する構成で、`fit_on(Device::Cpu)` がホストの CPU `fit` と同じシード・同じデータで、`History`・
//!   実際の学習バッチ列・最終パラメータを REQ-2 統一複合判定（tolerance は変えない）で満たす。葉の取り違え
//!   （norm1・norm2 の γ・β や q・k・v の入れ替え）は、複数 epoch の学習後のパラメータ比較で検出する。
//!   skip 元より前にパラメータがある構成（Embedding・LayerNorm・TEL の前置）はチェーンが bit 一致しない
//!   （#4497 の実測。REQ-2 で比べる）。
//! - (b) 拒否: 検証データ・`validation_split`・CrossEntropy・Adam・momentum != 0 の SGD・
//!   Flatten → TEL は store 生成前に `Unsupported`（パラメータは bit 不変）。CUDA・ROCm は
//!   `DeviceFitCaps::transformer_encoder` が false のまま E1 が拒否し、Metal は true（残差部品あり）で受理する。
//! - (c) ホストと同じ形状エラー・P5 の公開入口は TEL を拒否したまま。
//!
//! # 範囲外
//! 同一デバイスの独立参照との bit 一致は `backend-cpu/tests/transformer_encoder_train_chain_parity.rs`
//! （チェーン直呼び）が担う。本ファイルは公開の `fit_on` だけを呼び、`api_surface` が固定する内部入口名を
//! 一切書かない。

use super::fit_on_loop_tests_4376::{compiled, labels, sgd};
use super::fit_on_seq_layers_tests_4495::{compare_retry, fdata, ids, norm, params_bits_of};
use super::*;
use crate::optim::{AdamConfig, SgdConfig};

const D: usize = 4;
const SEQ: usize = 3;
const CLASSES: usize = 2;

/// TEL 単独（`[B, L, D]` → `[B, L, D]`。系列出力の MSE）。
fn tel_only() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 301)
        .unwrap()
}

/// 受け入れ形: TEL → Flatten(1, 2) → Linear（Mean を含まない）。
fn tel_flatten_linear() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 311)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(SEQ * D, CLASSES, 312)
        .unwrap()
}

/// TEL → Flatten → Linear(ReLU) → Linear。
fn tel_flatten_mlp() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 321)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(SEQ * D, 6, 322)
        .unwrap()
        .add_relu()
        .add_linear(6, CLASSES, 323)
        .unwrap()
}

/// Embedding → TEL → Flatten → Linear（ids 入力。skip 元より前にパラメータがある）。
fn emb_tel_flatten_linear() -> Sequential {
    Sequential::new()
        .add_embedding(9, D, None, 331)
        .unwrap()
        .add_transformer_encoder(D, 2, 8, 332)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(SEQ * D, CLASSES, 333)
        .unwrap()
}

/// TEL → TEL（2 層積み。2 層目の skip 元より前にパラメータがある）。
fn tel_tel() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 341)
        .unwrap()
        .add_transformer_encoder(D, 2, 8, 342)
        .unwrap()
}

/// LayerNorm → TEL（先頭 LayerNorm は rank 3 の x を受ける）。
fn layer_norm_tel() -> Sequential {
    Sequential::new()
        .add_layer_norm(D, 1e-5)
        .unwrap()
        .add_transformer_encoder(D, 2, 8, 351)
        .unwrap()
}

// ---------------------------------------------------------------- (a) 受理する構成

#[test]
fn a_tel_only_sequence_mse_matches_host_fit() {
    let x = fdata(&[11, SEQ, D], 0.1);
    let y = fdata(&[11, SEQ, D], 0.2);
    for shuffle in [false, true] {
        compare_retry(
            "4498-tel",
            tel_only,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

/// 受け入れ形（Mean を含まない）。端数バッチ・shuffle・`drop_last` を含む。
#[test]
fn b_tel_flatten_linear_mse_matches_host_fit() {
    let x = fdata(&[11, SEQ, D], 0.3);
    let y = fdata(&[11, CLASSES], 0.4);
    for shuffle in [false, true] {
        compare_retry(
            "4498-tel-flat-lin",
            tel_flatten_linear,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(4, 4).shuffle(shuffle),
            &[],
        );
    }
    compare_retry(
        "4498-tel-flat-lin-drop_last",
        tel_flatten_linear,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(2, 4).drop_last(true),
        &[],
    );
}

#[test]
fn c_tel_flatten_mlp_mse_matches_host_fit() {
    let x = fdata(&[10, SEQ, D], 0.5);
    let y = fdata(&[10, CLASSES], 0.6);
    for shuffle in [false, true] {
        compare_retry(
            "4498-tel-flat-mlp",
            tel_flatten_mlp,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

#[test]
fn d_embedding_tel_flatten_linear_mse_matches_host_fit() {
    let x = ids(&[10, SEQ], 0);
    let y = fdata(&[10, CLASSES], 0.7);
    for shuffle in [false, true] {
        compare_retry(
            "4498-emb-tel-flat-lin",
            emb_tel_flatten_linear,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

#[test]
fn e_tel_tel_and_layer_norm_tel_match_host_fit() {
    let x = fdata(&[9, SEQ, D], 0.8);
    let y = fdata(&[9, SEQ, D], 0.9);
    compare_retry(
        "4498-tel-tel",
        tel_tel,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(3, 4),
        &[],
    );
    compare_retry(
        "4498-ln-tel",
        layer_norm_tel,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(3, 4).shuffle(true),
        &[],
    );
}

// ---------------------------------------------------------------- (b) 拒否

fn assert_unsupported<T: std::fmt::Debug>(r: Result<T, AutodiffError>, what: &str) -> String {
    match r {
        Err(AutodiffError::Backend(BackendError::Unsupported(m))) => m,
        other => panic!("{what}: Unsupported を期待したが {other:?}"),
    }
}

/// 検証データ・`validation_split` は eval チェーンが残差を受けないため E1 が store 生成前に拒否する。
#[test]
fn validation_data_and_split_are_rejected_before_any_update() {
    let x = fdata(&[8, SEQ, D], 0.1);
    let y = fdata(&[8, CLASSES], 0.2);
    let (xv, yv) = (fdata(&[4, SEQ, D], 0.3), fdata(&[4, CLASSES], 0.4));
    let mut m = compiled(tel_flatten_linear(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let r = m.fit_on_with_callbacks(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(1, 4),
        Some((&xv, &yv)),
        &mut [],
        &[],
    );
    assert_unsupported(r, "validation data");
    assert_eq!(params_bits_of(&m), before);
    let r = m.fit_on(
        Device::Cpu,
        &x,
        &y,
        FitConfig::new(1, 4).validation_split(0.25),
    );
    assert_unsupported(r, "validation_split");
    assert_eq!(params_bits_of(&m), before);
    // 検証データなしなら学習できる。
    m.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 4))
        .expect("fit without validation data");
    assert_ne!(params_bits_of(&m), before);
}

/// CrossEntropy・Adam・AdamW・momentum != 0 の SGD は E1 の `Unsupported`（パラメータは bit 不変）。
#[test]
fn ce_adam_and_momentum_are_rejected_by_e1() {
    let cfg = FitConfig::new(1, 3);
    let x = fdata(&[6, SEQ, D], 0.1);

    let yc = labels(6, CLASSES as i32);
    let mut m = compiled(tel_flatten_linear(), sgd(), Loss::CrossEntropy);
    let before = params_bits_of(&m);
    assert_unsupported(m.fit_on(Device::Cpu, &x, &yc, cfg), "CE");
    assert_eq!(params_bits_of(&m), before);

    let yf = fdata(&[6, CLASSES], 0.2);
    for opt in [
        Optimizer::Adam(AdamConfig::default()),
        Optimizer::AdamW(Default::default()),
        Optimizer::Sgd(SgdConfig::new(0.05).with_momentum(0.9)),
    ] {
        let mut m = compiled(tel_flatten_linear(), opt, Loss::Mse);
        let before = params_bits_of(&m);
        assert_unsupported(m.fit_on(Device::Cpu, &x, &yf, cfg), "optimizer");
        assert_eq!(params_bits_of(&m), before);
    }
}

/// Flatten の後ろの TEL は拒否する（チェーンの残差は Flatten より後ろを受けない）。
#[test]
fn tel_after_flatten_is_rejected() {
    let model = Sequential::new()
        .add_embedding(9, D, None, 371)
        .unwrap()
        .add_multihead_attention(D, 2, 372)
        .unwrap()
        .add_flatten(1, 2)
        .add_transformer_encoder(SEQ * D, 2, 8, 373)
        .unwrap();
    let plan = model.fit_on_layer_plan("Sequential::fit_on");
    assert!(plan.is_err(), "{plan:?}");
}

/// CUDA・ROCm は `DeviceFitCaps::transformer_encoder` が false のまま、層名つきで拒否する
/// （CI で実機なしでも純関数として固定する）。
#[test]
fn cuda_and_rocm_reject_transformer_encoder_by_caps() {
    let model = tel_flatten_linear();
    let plan = model
        .fit_on_layer_plan("Sequential::fit_on")
        .expect("TEL → Flatten → Linear は E1 の層判定を通る");
    assert!(plan.check_device_layers(Device::Cpu, "ctx").is_ok());
    let msg = match plan.check_device_layers(Device::Cuda(0), "ctx") {
        Err(BackendError::Unsupported(m)) => m,
        other => panic!("CUDA: Unsupported を期待したが {other:?}"),
    };
    assert!(msg.contains("TransformerEncoder"), "{msg}");
    let caps = crate::compat::sequential::fit_on_precheck::device_fit_caps(Device::Cuda(0));
    assert!(!caps.transformer_encoder);
    // 未登録のデバイス（ROCm 等）は fail-closed の既定。
    let caps = crate::compat::sequential::fit_on_precheck::device_fit_caps(Device::Rocm(0));
    assert!(!caps.transformer_encoder);
}

/// Metal は残差部品があるため TEL を受理する（能力表を `metal_fit_caps` で Linux CI でも固定する）。
/// 別判定の拒否（Adam・CE・検証データ）は他デバイスと同じで、Mean は能力表で拒否のまま。
#[test]
fn metal_caps_accept_transformer_encoder_and_keep_other_rejections() {
    use crate::compat::sequential::fit_on_precheck::metal_fit_caps;
    let caps = metal_fit_caps();
    assert!(caps.transformer_encoder && !caps.mean && !caps.node_chain_adam);
    for (name, model) in [
        ("TEL", tel_only()),
        ("TEL→Flatten→Linear", tel_flatten_linear()),
        ("TEL→Flatten→MLP", tel_flatten_mlp()),
        ("Embedding→TEL→Flatten→Linear", emb_tel_flatten_linear()),
        ("TEL→TEL", tel_tel()),
        ("LayerNorm→TEL", layer_norm_tel()),
    ] {
        let plan = model
            .fit_on_layer_plan("Sequential::fit_on")
            .unwrap_or_else(|e| panic!("{name}: 計画は通るはず: {e:?}"));
        assert!(
            plan.check_device_layers_with_caps(caps, "ctx").is_ok(),
            "{name}"
        );
        // 検証データ付きは残差を eval チェーンが受けないため拒否のまま。
        assert!(!plan.eval_chain_is_buildable(), "{name}");
        // Adam 系は MHA・TEL の更新段が SGD 専用のため caps によらず拒否。
        let adam = plan.check_device_optimizer_with_caps(caps, true, "ctx");
        assert!(
            matches!(adam, Err(BackendError::Unsupported(_))),
            "{name}: Adam は拒否のはず: {adam:?}"
        );
        assert!(
            plan.check_device_optimizer_with_caps(caps, false, "ctx")
                .is_ok(),
            "{name}: SGD は通るはず"
        );
    }
    // Mean は Metal に部品がなく、TEL が開いても層名つきで拒否のまま。
    let tel_mean = Sequential::new()
        .add_transformer_encoder(D, 2, 8, 361)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, CLASSES, 362)
        .unwrap();
    let plan = tel_mean.fit_on_layer_plan("Sequential::fit_on").unwrap();
    match plan.check_device_layers_with_caps(caps, "ctx") {
        Err(BackendError::Unsupported(msg)) => assert!(msg.contains("Mean"), "{msg}"),
        other => panic!("Mean の拒否を期待: {other:?}"),
    }
}

/// Metal の能力表で静的事前検査の入口を通し、MSE・SGD・検証データなしだけが通ることを固定する
/// （CE・Adam・検証データは Metal でも拒否のまま）。
#[test]
fn metal_static_check_accepts_only_mse_sgd_without_validation() {
    use crate::compat::sequential::fit_on_precheck::{FitOnInputShapes, metal_fit_caps};
    let check = |opt: Optimizer, loss: Loss, val: bool| {
        let m = compiled(tel_flatten_linear(), opt, loss);
        let c = m.compiled.as_ref().expect("compile 済み");
        m.fit_on_static_check(
            metal_fit_caps(),
            "fit_on",
            &FitConfig::new(1, 4),
            c,
            &[],
            FitOnInputShapes {
                train_x: &[8, SEQ, D],
                validation_x: val.then_some(&[4, SEQ, D][..]),
            },
            false,
        )
        .map(|_| ())
    };
    assert!(check(sgd(), Loss::Mse, false).is_ok());
    for (what, r) in [
        ("validation", check(sgd(), Loss::Mse, true)),
        ("CE", check(sgd(), Loss::CrossEntropy, false)),
        (
            "Adam",
            check(Optimizer::Adam(AdamConfig::default()), Loss::Mse, false),
        ),
    ] {
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "{what}: Unsupported を期待したが {r:?}"
        );
    }
}

// ---------------------------------------------------------------- (c) 形状エラー・P5 の入口

/// ホストが拒否する shape（rank 2 の x・最終軸が d_model と違う x）は host の `fit` と同じ variant・payload で、
/// 最初の更新より前に返る（パラメータは bit 不変）。
#[test]
fn host_rejected_shapes_return_the_host_error() {
    let cfg = FitConfig::new(1, 3);
    let y = fdata(&[6, CLASSES], 0.1);
    for x in [fdata(&[6, D], 0.1), fdata(&[6, SEQ, D + 1], 0.2)] {
        let h = compiled(tel_flatten_linear(), sgd(), Loss::Mse).fit(&x, &y, cfg);
        let mut m = compiled(tel_flatten_linear(), sgd(), Loss::Mse);
        let before = params_bits_of(&m);
        let d = m.fit_on(Device::Cpu, &x, &y, cfg);
        let (h, d) = (h.expect_err("host"), d.expect_err("device"));
        assert!(matches!(h, AutodiffError::Shape(_)), "{h:?}");
        assert_eq!(norm(h), norm(d));
        assert_eq!(params_bits_of(&m), before);
    }
}

/// P5 の公開入口（`init_device_param_store`）は TEL を含むモデルを引き続き拒否する。
#[test]
fn p5_public_entry_still_rejects_transformer_encoder() {
    let m = tel_flatten_linear();
    let tape = crate::tape_for(Device::Cpu).expect("cpu tape");
    assert!(m.init_device_param_store(&tape).is_err());
}
