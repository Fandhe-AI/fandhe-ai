//! イシュー #4499: `fit_on` の E1 が Mean（系列軸の平均 `Mean(1, false)`）を含む MHA 系列の構成（ハンズオン形
//! Embedding → TransformerEncoder → Mean → Linear を含む）を CPU で受理することの結合テスト
//! （決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 段階 3・§17 の #4499 の節）。
//!
//! # 構成
//! - (a) bit 比較: ホストの CPU `fit`（同一デバイス・同一シード・同一データの独立した Tape 経路）と、
//!   `fit_on(Device::Cpu)` の `History.loss`・`lr`・最終パラメータが `to_bits()` 完全一致（NaN はクラス一致）。
//!   対象は TEL→Mean→Linear・MHA→Mean→Linear・TEL→Mean（末尾）・TEL→Mean→LayerNorm→Linear に加え、
//!   #4498 の PR #4585 から持ち越した P2（TEL 単独・TEL→Flatten→Linear を公開の `fit_on` 経由で bit 比較する）。
//!   `TRAIN_STEP_LOSS_LOG` は `fit_on` 側にしか記録されないので step ごとの loss は比べない。実際の学習バッチ列が
//!   そろわない（他テストの RNG 消費）ときは撮り直す（最大 8 回）。
//! - (b) ハンズオン構成: skip 元より前に Embedding のパラメータがあるため TEL 内の残差合流の結合順が Tape と違い、
//!   bit 一致しない（`backend-cpu/tests/transformer_encoder_train_chain_parity.rs` の実測。#4497 と同じ）。
//!   ホストの `fit` と REQ-2 統一複合判定（tolerance は変えない）で比べる。shuffle あり・なし・端数バッチ・`drop_last`。
//! - (c) 拒否（store 生成前・パラメータは bit 不変）: 検証データ・`validation_split`・CrossEntropy・Adam・AdamW・
//!   momentum != 0 の SGD・`Mean(dim = 2)`・`keepdim = true`・MHA を含まない列の Mean・Mean → TEL・
//!   Flatten と Mean の同居。CUDA は `DeviceFitCaps::mean` が false のまま層名つきで拒否する。
//! - (d) ホストが拒否する shape はホストの `fit` と同じ variant・payload のエラーが最初の更新より前に返る。
//!
//! 公開の `fit_on` だけを呼び、`api_surface` が固定する内部入口名は一切書かない（P5 の公開入口が Mean を
//! 拒否したままであることは `tests/compat_sequential_mean.rs` が無変更で固定する）。

use super::fit_on_loop_tests_4376::{compiled, labels, rng_lock, sgd};
use super::fit_on_seq_layers_tests_4495::{
    bits, compare_retry, fdata, flat, ids, norm, params_bits_of, run,
};
use super::*;
use crate::optim::{AdamConfig, SgdConfig};

const D: usize = 4;
const SEQ: usize = 3;
const CLASSES: usize = 3;

fn tel_mean_linear() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 401)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, CLASSES, 402)
        .unwrap()
}

fn mha_mean_linear() -> Sequential {
    Sequential::new()
        .add_multihead_attention(D, 2, 411)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, CLASSES, 412)
        .unwrap()
}

/// 末尾が Mean（y は `[N, D]`）。
fn tel_mean() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 421)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
}

fn tel_mean_layer_norm_linear() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 431)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_layer_norm(D, 1e-5)
        .unwrap()
        .add_linear(D, CLASSES, 432)
        .unwrap()
}

/// ハンズオン形: Embedding → TEL → Mean → Linear（ids 入力）。
fn handson() -> Sequential {
    Sequential::new()
        .add_embedding(9, D, None, 441)
        .unwrap()
        .add_transformer_encoder(D, 2, 8, 442)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, CLASSES, 443)
        .unwrap()
}

/// 持ち越しの P2（#4498）: TEL 単独・TEL→Flatten→Linear。
fn tel_only() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 451)
        .unwrap()
}

fn tel_flatten_linear() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 452)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(SEQ * D, CLASSES, 453)
        .unwrap()
}

fn same_bits_f32(a: f32, b: f32) -> bool {
    if a.is_nan() || b.is_nan() {
        a.is_nan() && b.is_nan()
    } else {
        a.to_bits() == b.to_bits()
    }
}

/// ホストの `fit` と `fit_on(Device::Cpu)` を bit で比べる（他テストの RNG 消費で実バッチ列がそろわないときは
/// 撮り直す。最大 8 回）。判定に落ちたら panic する（回帰を再試行で隠さない）。
fn bit_compare(
    label: &str,
    build: fn() -> Sequential,
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    cfg: FitConfig,
) {
    let _g = rng_lock();
    for _ in 0..8 {
        let host = run(false, build, Loss::Mse, x, y, None, cfg, &mut [], &[]).expect("host fit");
        let dev = run(true, build, Loss::Mse, x, y, None, cfg, &mut [], &[]).expect("fit_on");
        if host.batches != dev.batches {
            continue;
        }
        assert!(!host.batches.is_empty(), "{label}: 学習バッチが 0 件");
        assert_eq!(host.history.loss.len(), dev.history.loss.len(), "{label}");
        for (i, (a, b)) in host.history.loss.iter().zip(&dev.history.loss).enumerate() {
            assert!(same_bits_f32(*a, *b), "{label}: loss[{i}] {a} / {b}");
        }
        assert_eq!(host.history.lr, dev.history.lr, "{label}: lr");
        assert!(
            dev.history.loss.iter().all(|v| v.is_finite()),
            "{label}: 非有限 loss {:?}",
            dev.history.loss
        );
        assert_eq!(host.params.len(), dev.params.len(), "{label}");
        for (i, (a, b)) in host.params.iter().zip(&dev.params).enumerate() {
            assert_eq!(a.shape(), b.shape(), "{label}: param {i} の形状");
            for (k, (u, v)) in flat(a).iter().zip(flat(b).iter()).enumerate() {
                assert!(same_bits_f32(*u, *v), "{label}: param {i}[{k}] {u} / {v}");
            }
        }
        let _ = bits(&host.params);
        return;
    }
    panic!("{label}: 8 回撮り直しても学習バッチ列がそろわなかった");
}

// ---------------------------------------------------------------- (a) bit 比較

#[test]
fn a_mean_after_attention_matches_host_fit_bit_exact() {
    let x = fdata(&[11, SEQ, D], 0.1);
    let y_cls = fdata(&[11, CLASSES], 0.2);
    let y_d = fdata(&[11, D], 0.3);
    for shuffle in [false, true] {
        let cfg = FitConfig::new(3, 4).shuffle(shuffle);
        bit_compare("4499-tel-mean-lin", tel_mean_linear, &x, &y_cls, cfg);
        bit_compare("4499-mha-mean-lin", mha_mean_linear, &x, &y_cls, cfg);
        bit_compare("4499-tel-mean", tel_mean, &x, &y_d, cfg);
        bit_compare(
            "4499-tel-mean-ln-lin",
            tel_mean_layer_norm_linear,
            &x,
            &y_cls,
            cfg,
        );
    }
    bit_compare(
        "4499-tel-mean-lin-drop_last",
        tel_mean_linear,
        &x,
        &y_cls,
        FitConfig::new(2, 4).drop_last(true),
    );
}

/// 持ち越しの P2（#4498・PR #4585 の Codex 指摘）: TEL 単独・TEL→Flatten→Linear を、公開の `fit_on` 経由で
/// ホストの `fit` と bit で比べる（TEL が先頭で skip 元の前にパラメータがなく、結合順の差が出ない構成）。
#[test]
fn a2_tel_alone_and_tel_flatten_linear_match_host_fit_bit_exact() {
    let x = fdata(&[11, SEQ, D], 0.4);
    let y_seq = fdata(&[11, SEQ, D], 0.5);
    let y_cls = fdata(&[11, CLASSES], 0.6);
    for shuffle in [false, true] {
        let cfg = FitConfig::new(3, 4).shuffle(shuffle);
        bit_compare("4499-p2-tel", tel_only, &x, &y_seq, cfg);
        bit_compare("4499-p2-tel-flat-lin", tel_flatten_linear, &x, &y_cls, cfg);
    }
}

/// 感度確認: 入力を 1 要素替えると学習結果が変わる（比較が「何を入れても通る」ものではない）。
#[test]
fn a3_sensitivity_changing_one_input_changes_the_result() {
    let _g = rng_lock();
    let x0 = fdata(&[8, SEQ, D], 0.1);
    let y = fdata(&[8, CLASSES], 0.2);
    let mut v = flat(&x0);
    v[5] += 0.5;
    let x1 = Tensor::new(v, &[8, SEQ, D]).unwrap();
    let cfg = FitConfig::new(2, 4);
    let a = run(
        true,
        tel_mean_linear,
        Loss::Mse,
        &x0,
        &y,
        None,
        cfg,
        &mut [],
        &[],
    )
    .unwrap();
    let b = run(
        true,
        tel_mean_linear,
        Loss::Mse,
        &x1,
        &y,
        None,
        cfg,
        &mut [],
        &[],
    )
    .unwrap();
    assert_ne!(bits(&a.params), bits(&b.params));
}

// ---------------------------------------------------------------- (b) ハンズオン構成

#[test]
fn b_handson_embedding_tel_mean_linear_matches_host_fit() {
    let x = ids(&[10, SEQ], 0);
    let y = fdata(&[10, CLASSES], 0.7);
    for shuffle in [false, true] {
        compare_retry(
            "4499-handson",
            handson,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
    compare_retry(
        "4499-handson-drop_last",
        handson,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(2, 4).drop_last(true),
        &[],
    );
}

// ---------------------------------------------------------------- (c) 拒否

fn assert_unsupported<T: std::fmt::Debug>(r: Result<T, AutodiffError>, what: &str) -> String {
    match r {
        Err(AutodiffError::Backend(BackendError::Unsupported(m))) => m,
        other => panic!("{what}: Unsupported を期待したが {other:?}"),
    }
}

/// 検証データ・`validation_split` は eval チェーンが Mean を受けないため E1 が store 生成前に拒否する。
#[test]
fn c_validation_data_and_split_are_rejected_before_any_update() {
    // 末尾の学習は既定のシャッフルでグローバル RNG を消費するため、他テストの実バッチ列比較と干渉しないようロックする。
    let _g = rng_lock();
    let x = fdata(&[8, SEQ, D], 0.1);
    let y = fdata(&[8, CLASSES], 0.2);
    let (xv, yv) = (fdata(&[4, SEQ, D], 0.3), fdata(&[4, CLASSES], 0.4));
    let mut m = compiled(tel_mean_linear(), sgd(), Loss::Mse);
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
    // 検証データなしなら学習できる（パラメータが更新される）。
    m.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 4))
        .expect("fit without validation data");
    assert_ne!(params_bits_of(&m), before);
}

/// CrossEntropy（#4537）・Adam・AdamW・momentum != 0 の SGD は E1 の `Unsupported`（パラメータは bit 不変）。
/// ハンズオンは分類器の形だが、CE での学習は本 issue では開かない。
#[test]
fn c_ce_adam_and_momentum_are_rejected_by_e1() {
    let cfg = FitConfig::new(1, 3);
    let x = fdata(&[6, SEQ, D], 0.1);
    let yc = labels(6, CLASSES as i32);
    let mut m = compiled(tel_mean_linear(), sgd(), Loss::CrossEntropy);
    let before = params_bits_of(&m);
    assert_unsupported(m.fit_on(Device::Cpu, &x, &yc, cfg), "CE");
    assert_eq!(params_bits_of(&m), before);

    let yf = fdata(&[6, CLASSES], 0.2);
    for opt in [
        Optimizer::Adam(AdamConfig::default()),
        Optimizer::AdamW(Default::default()),
        Optimizer::Sgd(SgdConfig::new(0.05).with_momentum(0.9)),
    ] {
        let mut m = compiled(tel_mean_linear(), opt, Loss::Mse);
        let before = params_bits_of(&m);
        assert_unsupported(m.fit_on(Device::Cpu, &x, &yf, cfg), "optimizer");
        assert_eq!(params_bits_of(&m), before);
    }
}

/// 範囲外の Mean 構成は理由に層名を含む `Unsupported` で、パラメータは bit 不変。
#[test]
fn c_unsupported_mean_structures_are_rejected_before_store_creation() {
    let x = fdata(&[6, SEQ, D], 0.1);
    let y = fdata(&[6, D], 0.2);
    let cases: Vec<(&str, &str, Sequential)> = vec![
        (
            "dim = 2",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(D, 2, 8, 461)
                .unwrap()
                .add_mean(2, false)
                .unwrap(),
        ),
        (
            "keepdim",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(D, 2, 8, 462)
                .unwrap()
                .add_mean(1, true)
                .unwrap(),
        ),
        (
            "Linear→Mean（MHA なし）",
            "Mean",
            Sequential::new()
                .add_linear(D, D, 463)
                .unwrap()
                .add_mean(1, false)
                .unwrap(),
        ),
        (
            "Mean→TEL",
            "TransformerEncoder",
            Sequential::new()
                .add_transformer_encoder(D, 2, 8, 464)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_transformer_encoder(D, 2, 8, 465)
                .unwrap(),
        ),
        (
            "Flatten と Mean の同居",
            "Mean",
            Sequential::new()
                .add_transformer_encoder(D, 2, 8, 466)
                .unwrap()
                .add_mean(1, false)
                .unwrap()
                .add_flatten(1, 2)
                .add_linear(D, D, 467)
                .unwrap(),
        ),
    ];
    for (name, kind, model) in cases {
        let mut m = compiled(model, sgd(), Loss::Mse);
        let before = params_bits_of(&m);
        let msg = assert_unsupported(m.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 3)), name);
        assert!(msg.contains(kind), "{name}: {msg}");
        assert_eq!(params_bits_of(&m), before, "{name}");
    }
}

/// CUDA（・Metal）は `DeviceFitCaps::mean` が false のまま、層名つきで拒否する（CI では純関数で固定する）。
#[test]
fn c_non_cpu_devices_reject_mean_by_caps() {
    let model = tel_mean_linear();
    let plan = model
        .fit_on_layer_plan("Sequential::fit_on")
        .expect("TEL→Mean→Linear は E1 の層判定を通る");
    assert!(plan.check_device_layers(Device::Cpu, "ctx").is_ok());
    let caps = crate::compat::sequential::fit_on_precheck::device_fit_caps(Device::Cuda(0));
    assert!(!caps.mean);
    // CUDA は #4510 で MHA が開いたが、Mean の部品がないため `MHA→Mean→Linear` も Mean で拒否する。
    let mha_mean = Sequential::new()
        .add_multihead_attention(4, 2, 1)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(4, 2, 2)
        .unwrap();
    let mha_plan = mha_mean.fit_on_layer_plan("ctx").unwrap();
    match mha_plan.check_device_layers(Device::Cuda(0), "ctx") {
        Err(BackendError::Unsupported(msg)) => assert!(msg.contains("Mean"), "{msg}"),
        other => panic!("Unsupported を期待: {other:?}"),
    }
    // Mean だけが false のデバイス（MHA・TEL が先に開いた状況）でも黙って開かないことを、能力表を写して確かめる。
    let nodes = plan.nodes.as_ref().expect("node route");
    assert!(nodes.iter().any(|n| matches!(
        n,
        crate::compat::sequential::fit_on_nodes::FitOnNode::Mean { .. }
    )));
}

// ---------------------------------------------------------------- (d) 形状エラー

/// ホストが拒否する shape（rank 2 の x・最終軸が d_model と違う x）はホストの `fit` と同じ variant・payload で、
/// 最初の更新より前に返る（パラメータは bit 不変）。
#[test]
fn d_host_rejected_shapes_return_the_host_error() {
    let cfg = FitConfig::new(1, 3);
    let y = fdata(&[6, CLASSES], 0.1);
    for x in [fdata(&[6, D], 0.1), fdata(&[6, SEQ, D + 1], 0.2)] {
        let h = compiled(tel_mean_linear(), sgd(), Loss::Mse).fit(&x, &y, cfg);
        let mut m = compiled(tel_mean_linear(), sgd(), Loss::Mse);
        let before = params_bits_of(&m);
        let d = m.fit_on(Device::Cpu, &x, &y, cfg);
        let (h, d) = (h.expect_err("host"), d.expect_err("device"));
        assert!(matches!(h, AutodiffError::Shape(_)), "{h:?}");
        assert_eq!(norm(h), norm(d));
        assert_eq!(params_bits_of(&m), before);
    }
}

/// Mean 自身の判定（軸範囲外・縮約長 0）はホストの `Mean::forward` と同じ variant・payload を、最初の更新より前に返す。
/// 系列長 0 の入力（`[N, 0, D]`）では TEL より前に別のエラーが先に出うるため、E1 の静的再現（`ForwardCheck::Mean`）を
/// 直接固定する。
#[test]
fn d_mean_forward_check_matches_the_host_mean_layer() {
    use crate::compat::sequential::fit_on_precheck::ForwardCheck;
    let plan = Sequential::new()
        .add_mean(1, false)
        .unwrap()
        .fit_on_layer_plan("Sequential::fit_on");
    // MHA を含まない列は E1 が先に拒否する（ForwardCheck は MHA 列の計画でだけ作られる）。
    assert!(plan.is_err());
    let plan = tel_mean_linear()
        .fit_on_layer_plan("Sequential::fit_on")
        .unwrap();
    assert!(plan.forward_checks.contains(&ForwardCheck::Mean {
        dim: 1,
        keepdim: false
    }));
    // 正常: [B, L, D] → Linear 通過後 [B, CLASSES]。
    assert_eq!(
        plan.host_forward_shape_check(&[5, SEQ, D]).unwrap(),
        vec![5, CLASSES]
    );
    // 縮約長 0: ホストの `Mean::forward_host` と同じ `InvalidArgument`（TEL は shape だけ見るので通る）。
    let host = fandhe_ai_autodiff::nn::Mean::new(1, false)
        .unwrap()
        .forward_host(
            &fandhe_ai_backend_cpu::CpuBackendOps::new(),
            &Tensor::new(vec![], &[2, 0, D]).unwrap(),
        )
        .expect_err("host rejects an empty reduction");
    let dev = plan
        .host_forward_shape_check(&[2, 0, D])
        .expect_err("E1 rejects an empty reduction");
    assert_eq!(format!("{host:?}"), format!("{dev:?}"));
}
