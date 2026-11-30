//! イシュー #4536: `fit_on` の E1 が、MHA と Linear・LayerNorm・Embedding・Flatten の混在モデルを CPU で受理する
//! ことの結合テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md` §17 の #4536 の節。#4495 の受け入れ条件
//! 「embedding→MHA→linear 系の `fit_on` 結合テスト」の未達分）。
//!
//! # 構成
//! - (a) 受理する構成で、`fit_on(Device::Cpu)` がホストの CPU `fit` と同じシード・同じデータで、`History`・
//!   実際の学習バッチ列・最終パラメータを REQ-2 統一複合判定（`composite_close_f32`。tolerance は変えない）で
//!   満たす。shuffle なし・あり・端数バッチ・`drop_last` を含む。`Embedding → MHA → Flatten(1, 2) → Linear` が
//!   受け入れ形（ホストの `Linear` は rank 3 を拒否するため、Flatten で行へ畳む）。
//! - (b) 拒否: ROCm・Metal は層フラグ false のまま（CUDA は #4510 で解放）、Flatten を含むモデルへの検証データは E1 が store 生成前に
//!   `Unsupported`（eval チェーンは MHA と Flatten の混在を受けない）、MHA 列の CE・Adam も `Unsupported`で、
//!   いずれもパラメータは bit 不変。
//!
//! # 同一デバイスの Tape 参照（#4600）
//! `tape_reference_with_validation_and_callbacks_cases` が、validation つき（Flatten なしの Embedding→MHA→LayerNorm
//! だけ。Flatten を含むモデルは E1 が検証データを拒否する）の `val_loss`・検証 logits と、全 4 構成の `predict`・
//! callback（`EarlyStopping(restore_best_weights)`・`ModelCheckpoint`）の保存・復元重みを同一デバイスの Tape 参照と
//! 比べる。MHA 列の CE は E1 が拒否するため構成は MSE だけで、判定は bit 一致（`req2` は CE かつ登録機材のときだけ
//! 真になる式を 4495 と共有するが、本構成では常に偽）。
//!
//! # 範囲外
//! 同一デバイスの Tape 参照との bit 一致は `backend-cpu/tests/mha_mixed_train_chain_parity.rs`（チェーン直呼び）が
//! 担う。本ファイルは公開の `fit_on` だけを呼び、`api_surface` が固定する内部入口名を一切書かない。

use super::fit_on_cnn_tests_4494::{ce_req2_allowed, state_dicts_same};
use super::fit_on_loop_tests_4376::{TmpDir, compiled, labels, rng_lock, sgd};
use super::fit_on_seq_layers_tests_4495::{
    RefLayer, compare_retry, compare_tape_retry, dev, fdata, ids, norm, params_bits_of, run,
    same_bits_or_both_nan, tape_reference,
};
use super::*;
use crate::compat::callbacks::{EarlyStopping, ModelCheckpoint, Monitor};
use crate::optim::AdamConfig;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

const VOCAB: usize = 9;

/// Embedding → MHA → Flatten(1, 2) → Linear（`L = 3`・`E = 4`）。MSE の回帰（y は `[B, 4]`）。
pub(super) fn emb_mha_flatten_linear() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 4, Some(0), 201)
        .unwrap()
        .add_multihead_attention(4, 2, 202)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(12, 4, 203)
        .unwrap()
}

/// Embedding → MHA → Flatten → Linear(ReLU) → Linear。
pub(super) fn emb_mha_flatten_mlp() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 4, None, 211)
        .unwrap()
        .add_multihead_attention(4, 2, 212)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(12, 6, 213)
        .unwrap()
        .add_relu()
        .add_linear(6, 2, 214)
        .unwrap()
}

/// Embedding → MHA → LayerNorm（系列出力の MSE。Flatten なしなので検証データも使える）。
pub(super) fn emb_mha_layer_norm() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 4, None, 221)
        .unwrap()
        .add_multihead_attention(4, 2, 222)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap()
}

/// 先頭 LayerNorm（rank 3 の x）→ MHA → Flatten → Linear(ReLU) → Linear。
pub(super) fn layer_norm_mha_flatten_mlp() -> Sequential {
    Sequential::new()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_multihead_attention(4, 2, 232)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(12, 5, 233)
        .unwrap()
        .add_relu()
        .add_linear(5, 2, 234)
        .unwrap()
}

// ---------------------------------------------------------------- (a) 受理する構成

/// 受け入れ形: `Embedding → MHA → Flatten(1, 2) → Linear`。
#[test]
pub(super) fn a_embedding_mha_flatten_linear_mse_matches_host_fit() {
    let x = ids(&[11, 3], 0);
    let y = fdata(&[11, 4], 0.2);
    for shuffle in [false, true] {
        compare_retry(
            "4536-emb-mha-flat-lin",
            emb_mha_flatten_linear,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
    // 端数なし・drop_last。
    compare_retry(
        "4536-emb-mha-flat-lin-drop_last",
        emb_mha_flatten_linear,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(2, 4).drop_last(true),
        &[],
    );
}

#[test]
pub(super) fn b_embedding_mha_flatten_mlp_mse_matches_host_fit() {
    let x = ids(&[10, 3], 1);
    let y = fdata(&[10, 2], 0.3);
    for shuffle in [false, true] {
        compare_retry(
            "4536-emb-mha-flat-mlp",
            emb_mha_flatten_mlp,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

/// Flatten なし: 系列出力の MSE と検証データ（eval チェーンが受ける範囲）。
#[test]
pub(super) fn c_embedding_mha_layer_norm_sequence_mse_matches_host_fit() {
    let x = ids(&[11, 3], 2);
    let xv = ids(&[6, 3], 3);
    let (y, yv) = (fdata(&[11, 3, 4], 0.2), fdata(&[6, 3, 4], 0.3));
    for shuffle in [false, true] {
        compare_retry(
            "4536-emb-mha-ln",
            emb_mha_layer_norm,
            Loss::Mse,
            &x,
            &y,
            Some((&xv, &yv)),
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

#[test]
pub(super) fn d_layer_norm_mha_flatten_mlp_mse_matches_host_fit() {
    let x = fdata(&[11, 3, 4], 0.1);
    let y = fdata(&[11, 2], 0.2);
    for shuffle in [false, true] {
        compare_retry(
            "4536-ln-mha-flat-mlp",
            layer_norm_mha_flatten_mlp,
            Loss::Mse,
            &x,
            &y,
            None,
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

// ---------------------------------------------------------------- 同一デバイスの Tape 参照（#4521）

/// `fit_on` と同一デバイスの Tape 参照を bit 一致で比べる 4 構成（決定記録 §10 (ii)(a)。CPU でも回し、Metal は
/// `metal` モジュールが `dev()` を差し替えて同じ本体を呼ぶ）。
pub(super) fn tape_reference_cases() {
    use RefLayer::*;
    let cfgs = [FitConfig::new(3, 4), FitConfig::new(3, 4).shuffle(true)];
    for cfg in cfgs {
        compare_tape_retry(
            "4536-emb-mha-flat-lin-tape",
            emb_mha_flatten_linear,
            &[Emb(Some(0)), Mha(2), Flatten, Lin],
            Loss::Mse,
            &ids(&[11, 3], 0),
            &fdata(&[11, 4], 0.2),
            cfg,
            false,
        );
        compare_tape_retry(
            "4536-emb-mha-flat-mlp-tape",
            emb_mha_flatten_mlp,
            &[Emb(None), Mha(2), Flatten, Lin, Relu, Lin],
            Loss::Mse,
            &ids(&[10, 3], 1),
            &fdata(&[10, 2], 0.3),
            cfg,
            false,
        );
        compare_tape_retry(
            "4536-emb-mha-ln-tape",
            emb_mha_layer_norm,
            &[Emb(None), Mha(2), Ln(1e-5)],
            Loss::Mse,
            &ids(&[11, 3], 2),
            &fdata(&[11, 3, 4], 0.2),
            cfg,
            false,
        );
        compare_tape_retry(
            "4536-ln-mha-flat-mlp-tape",
            layer_norm_mha_flatten_mlp,
            &[Ln(1e-5), Mha(2), Flatten, Lin, Relu, Lin],
            Loss::Mse,
            &fdata(&[11, 3, 4], 0.1),
            &fdata(&[11, 2], 0.2),
            cfg,
            false,
        );
    }
}

#[test]
fn mha_mix_fit_on_matches_the_same_device_tape_reference() {
    tape_reference_cases();
}

// ---------------------------------------------------------------- validation・predict・callback 重み（#4600）

/// 構成ごとの callback 組。`monitor_val` が真なら `ModelCheckpoint` は既定の `ValLoss`、偽なら `Loss` を監視する。
fn fresh_callbacks(path: &std::path::Path, monitor_val: bool) -> Vec<Callback> {
    let ckpt = ModelCheckpoint::new().to_file(path);
    let ckpt = if monitor_val {
        ckpt
    } else {
        ckpt.monitor(Monitor::Loss)
    };
    vec![
        // 値の大きな min_delta で最初の epoch だけが改善になる（最良 epoch 0・patience 2 で epoch 2 に停止）。
        Callback::EarlyStopping(
            EarlyStopping::new(2)
                .monitor(Monitor::Loss)
                .min_delta(1.0e6)
                .expect("min_delta")
                .restore_best_weights(true),
        ),
        Callback::ModelCheckpoint(ckpt),
    ]
}

/// 先頭から最小（厳密に小さいときだけ更新）の epoch index。`ModelCheckpoint`（Min）の最良 epoch と同じ規則。
fn first_min_index(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::INFINITY), |(bi, bv), (i, x)| {
            if *x < bv { (i, *x) } else { (bi, bv) }
        })
        .0
}

fn all_bits_equal(a: &Tensor<f32>, b: &Tensor<f32>) -> bool {
    let (a, b) = (a.contiguous(), b.contiguous());
    let (a, b) = (a.as_slice().expect("slice"), b.as_slice().expect("slice"));
    a.len() == b.len() && a.iter().zip(b).all(|(u, w)| same_bits_or_both_nan(*u, *w))
}

fn params_all_equal(a: &[Tensor<f32>], b: &[Tensor<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(u, w)| all_bits_equal(u, w))
}

/// `fit_on`（`dev()`）と同一デバイスの Tape 参照を、validation・callback つきで bit 一致比較する（#4600）。
/// `x_probe` は `predict` 用の別データ。他テストの RNG 消費でバッチ列がそろわないときだけ撮り直す（最大 8 回）。
#[allow(clippy::too_many_arguments)]
fn compare_tape_with_val_and_callbacks(
    label: &str,
    build: fn() -> Sequential,
    spec: &[RefLayer],
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    val: Option<(&Tensor<f32>, &Tensor<f32>)>,
    cfg: FitConfig,
    x_probe: &Tensor<f32>,
) {
    let loss = Loss::Mse;
    // MHA 列の CE は E1 が拒否するため loss は MSE 固定で、req2 は常に偽（bit 一致のみ）。
    let req2 = loss == Loss::CrossEntropy && ce_req2_allowed(dev());
    let eq = |a: f32, b: f32| same_bits_or_both_nan(a, b) || (req2 && composite_close_f32(a, b));
    let _g = rng_lock();
    for _ in 0..8 {
        let tmp = TmpDir::new();
        let path = tmp.path("ckpt.safetensors");
        let mut cbs = fresh_callbacks(&path, val.is_some());
        let d = run(true, build, loss, x, y, val, cfg, &mut cbs, &[]).expect("fit_on");
        let r = tape_reference(build, spec, loss, x, y, val, cfg);
        let n = d.history.loss.len();
        // 離散: 停止 epoch 2 で 3 epoch。バッチ列は参照の先頭部分と一致しなければ撮り直す。
        let steps = d.batches.len();
        if n == 0 || steps > r.batches.len() || d.batches[..] != r.batches[..steps] {
            continue;
        }
        assert_eq!(n, 3, "{label}: 実行 epoch 数");
        assert_eq!(d.history.stopped_epoch, Some(2), "{label}: {:?}", d.history);
        // min_delta の余裕（参照・device のどちらでも epoch 0 以外は改善にならない前提）。
        for v in d.history.loss.iter().chain(&r.loss[..n]) {
            assert!(v.is_finite() && v.abs() < 1.0e3, "{label}: loss {v}");
        }
        let (mut total, mut mismatch, mut max_abs) = (0usize, 0usize, 0f64);
        let mut check = |what: &str, a: f32, b: f32| {
            total += 1;
            if !same_bits_or_both_nan(a, b) {
                mismatch += 1;
                max_abs = max_abs.max((f64::from(a) - f64::from(b)).abs());
            }
            assert!(eq(a, b), "{label}: {what} {a} / {b}");
        };
        for (e, (a, b)) in d.history.loss.iter().zip(&r.loss).enumerate() {
            check(&format!("epoch {e} loss"), *a, *b);
        }
        // 参照は全 epoch 分を回すため、1 epoch あたりの件数 × 実行 epoch 数が期待件数（完全一致）。
        let ref_epochs = r.loss.len();
        assert_eq!(r.batches.len() % ref_epochs, 0, "{label}: 参照バッチ件数");
        assert_eq!(
            steps,
            r.batches.len() / ref_epochs * n,
            "{label}: 学習バッチ件数"
        );
        assert_eq!(
            d.step_losses.len(),
            r.step_loss.len() / ref_epochs * n,
            "{label}: step_loss 件数"
        );
        for (a, b) in d.step_losses.iter().zip(&r.step_loss) {
            check("step_loss", *a, *b);
        }
        // 検証: val_loss・検証バッチ件数・検証 logits。
        if val.is_some() {
            assert_eq!(d.history.val_loss.len(), n, "{label}: val_loss 件数");
            for (a, b) in d.history.val_loss.iter().zip(&r.val_loss) {
                check("val_loss", *a, *b);
            }
            assert_eq!(r.val_logits.len() % ref_epochs, 0, "{label}: 参照検証件数");
            assert_eq!(
                d.val.len(),
                r.val_logits.len() / ref_epochs * n,
                "{label}: 検証バッチ件数"
            );
            assert!(!d.val.is_empty(), "{label}: 検証バッチが空");
            for (a, b) in d.val.iter().zip(&r.val_logits) {
                let (la, lb) = (a.logits.contiguous(), b.contiguous());
                let (sa, sb) = (la.as_slice().expect("slice"), lb.as_slice().expect("slice"));
                assert_eq!(sa.len(), sb.len(), "{label}: 検証 logits 要素数");
                for (u, w) in sa.iter().zip(sb) {
                    check("val logits", *u, *w);
                }
            }
        } else {
            assert!(d.history.val_loss.is_empty() && d.val.is_empty(), "{label}");
        }
        // restore_best_weights: 最良 epoch 0 の重みへ戻る（実際に効いた証拠として epoch 2 とは異なる）。
        assert!(
            !params_all_equal(&r.epoch_params[0], &r.epoch_params[2]),
            "{label}: epoch 0 と 2 の重みが同じで復元が検証にならない"
        );
        let initial: Vec<Tensor<f32>> = build()
            .trainable_parameters()
            .into_iter()
            .cloned()
            .collect();
        assert!(
            !params_all_equal(&r.epoch_params[0], &initial),
            "{label}: 学習で params が変わっていない"
        );
        assert!(
            params_all_equal(&d.params, &r.epoch_params[0]),
            "{label}: restore_best_weights の重みが参照の epoch 0 と一致しない"
        );
        // ModelCheckpoint: 監視列（検証ありは val_loss、なしは loss）の最良 epoch が参照と device で同じ。
        let (mon_d, mon_r) = if val.is_some() {
            (&d.history.val_loss[..], &r.val_loss[..n])
        } else {
            (&d.history.loss[..], &r.loss[..n])
        };
        let best = first_min_index(mon_r);
        assert_eq!(
            first_min_index(mon_d),
            best,
            "{label}: ModelCheckpoint の最良 epoch"
        );
        let mut refm = build();
        refm.apply_parameters(r.epoch_params[best].clone()).unwrap();
        let saved =
            crate::interop::safetensors::load_safetensors_f32(&path).expect("保存物の読み戻し");
        assert!(
            state_dicts_same(&saved, &refm.state_dict()),
            "{label}: 保存ファイルの重みが参照の最良 epoch と一致しない"
        );
        let Callback::ModelCheckpoint(mc) = &cbs[1] else {
            unreachable!("callbacks[1] は ModelCheckpoint")
        };
        assert!(
            state_dicts_same(
                mc.best_state_dict().expect("in-memory 保存物"),
                &refm.state_dict()
            ),
            "{label}: in-memory の保存重みが参照の最良 epoch と一致しない"
        );
        // predict: fit_on 後の実モデルと、参照の epoch 0 重みを載せたモデル。
        let mut refm0 = build();
        refm0.apply_parameters(r.epoch_params[0].clone()).unwrap();
        let (pd, pr) = (
            d.model.predict(x_probe).unwrap(),
            refm0.predict(x_probe).unwrap(),
        );
        assert!(
            pd.numel() > 0
                && pd
                    .contiguous()
                    .as_slice()
                    .expect("slice")
                    .iter()
                    .all(|v| v.is_finite()),
            "{label}: predict が空または非有限"
        );
        assert!(
            all_bits_equal(&pd, &pr),
            "{label}: predict が参照と bit 一致しない"
        );
        total += pd.numel();
        // 感度: 検証データの salt を替えた参照は val_loss が変わる。
        if let Some((xv, yv)) = val {
            let xv2 = ids(xv.shape(), 7);
            let r2 = tape_reference(build, spec, loss, x, y, Some((&xv2, yv)), cfg);
            assert!(
                r.val_loss
                    .iter()
                    .zip(&r2.val_loss)
                    .any(|(a, b)| !same_bits_or_both_nan(*a, *b)),
                "{label}: 検証データを替えても val_loss が変わらない"
            );
        }
        println!(
            "FIT_ON_MHA_MIX_4600 tape {label}: elems={total} bit_mismatch={mismatch} max_abs_diff={max_abs:e} verdict={}",
            if req2 {
                "bit-or-composite"
            } else {
                "bit-exact"
            }
        );
        return;
    }
    panic!("{label}: 8 回撮り直しても学習バッチ列がそろわなかった");
}

/// validation・predict・callback 重みの同一デバイス Tape 参照比較（#4600。CPU でも回し、Metal は `metal` が同じ本体を呼ぶ）。
pub(super) fn tape_reference_with_validation_and_callbacks_cases() {
    use RefLayer::*;
    // Emb→MHA→LN は Flatten なしなので検証データを渡せる。
    let (x, y) = (ids(&[11, 3], 2), fdata(&[11, 3, 4], 0.2));
    let (xv, yv) = (ids(&[6, 3], 3), fdata(&[6, 3, 4], 0.3));
    for shuffle in [false, true] {
        compare_tape_with_val_and_callbacks(
            "4600-emb-mha-ln-val",
            emb_mha_layer_norm,
            &[Emb(None), Mha(2), Ln(1e-5)],
            &x,
            &y,
            Some((&xv, &yv)),
            FitConfig::new(5, 4).shuffle(shuffle),
            &ids(&[5, 3], 6),
        );
    }
    // Flatten を含む構成は検証データなし（E1 が拒否）。predict と callback の重みを比べる。
    let cfg = FitConfig::new(5, 4);
    compare_tape_with_val_and_callbacks(
        "4600-emb-mha-flat-lin",
        emb_mha_flatten_linear,
        &[Emb(Some(0)), Mha(2), Flatten, Lin],
        &ids(&[11, 3], 0),
        &fdata(&[11, 4], 0.2),
        None,
        cfg,
        &ids(&[5, 3], 6),
    );
    compare_tape_with_val_and_callbacks(
        "4600-emb-mha-flat-mlp",
        emb_mha_flatten_mlp,
        &[Emb(None), Mha(2), Flatten, Lin, Relu, Lin],
        &ids(&[10, 3], 1),
        &fdata(&[10, 2], 0.3),
        None,
        cfg,
        &ids(&[5, 3], 6),
    );
    compare_tape_with_val_and_callbacks(
        "4600-ln-mha-flat-mlp",
        layer_norm_mha_flatten_mlp,
        &[Ln(1e-5), Mha(2), Flatten, Lin, Relu, Lin],
        &fdata(&[11, 3, 4], 0.1),
        &fdata(&[11, 2], 0.2),
        None,
        cfg,
        &fdata(&[5, 3, 4], 0.5),
    );
}

#[test]
fn mha_mix_fit_on_with_validation_and_callbacks_matches_the_same_device_tape_reference() {
    tape_reference_with_validation_and_callbacks_cases();
}

// ---------------------------------------------------------------- (b) 拒否

/// 解放していないデバイス（ROCm。CUDA は #4510 で解放済みのため対象外）は公開入口でも拒否する（`resolve_ops` が先に落ちても通す。
/// 拒否の本体は `fit_on_precheck_tests_4375` が純関数で固定している）。
#[test]
fn unopened_devices_never_reach_the_mha_mix_chain() {
    let x = ids(&[6, 3], 0);
    let y = fdata(&[6, 4], 0.1);
    let mut m = compiled(emb_mha_flatten_linear(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let r = m.fit_on(Device::Rocm(0), &x, &y, FitConfig::new(1, 3));
    assert!(r.is_err());
    assert_eq!(params_bits_of(&m), before);
}

/// Flatten を含むモデルは検証データ付きを E1 が store 生成前に拒否する（eval チェーンが MHA と Flatten の
/// 混在を受けない）。パラメータは bit 不変。検証データなしなら通る。
#[test]
fn flatten_models_reject_validation_data_before_any_update() {
    let x = ids(&[8, 3], 0);
    let y = fdata(&[8, 4], 0.1);
    let (xv, yv) = (ids(&[4, 3], 1), fdata(&[4, 4], 0.2));
    let mut m = compiled(emb_mha_flatten_linear(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 4),
            Some((&xv, &yv)),
            &mut [],
            &[],
        )
        .expect_err("validation data with a Flatten model");
    assert!(
        matches!(e, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{e:?}"
    );
    assert_eq!(params_bits_of(&m), before);
    // 検証データなしなら学習できる。
    m.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 4))
        .expect("fit without validation data");
    assert_ne!(params_bits_of(&m), before);
}

/// MHA 列の CrossEntropy・Adam は E1 の `Unsupported`（パラメータは bit 不変）。
#[test]
fn mha_mix_cross_entropy_and_adam_are_rejected_by_e1() {
    let cfg = FitConfig::new(1, 3);
    let x = ids(&[6, 3], 0);
    let yc = labels(6, 2);
    let mut m = compiled(emb_mha_flatten_mlp(), sgd(), Loss::CrossEntropy);
    let before = params_bits_of(&m);
    let e = m.fit_on(Device::Cpu, &x, &yc, cfg).expect_err("MHA × CE");
    assert!(
        matches!(e, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{e:?}"
    );
    assert_eq!(params_bits_of(&m), before);

    let yf = fdata(&[6, 2], 0.1);
    let mut m = compiled(
        emb_mha_flatten_mlp(),
        Optimizer::Adam(AdamConfig::default()),
        Loss::Mse,
    );
    let before = params_bits_of(&m);
    let e = m.fit_on(Device::Cpu, &x, &yf, cfg).expect_err("Adam");
    assert!(
        matches!(e, AutodiffError::Backend(BackendError::Unsupported(_))),
        "{e:?}"
    );
    assert_eq!(params_bits_of(&m), before);
}

/// ホストが拒否する shape は host の `fit` と同じ variant（最初の更新より前。パラメータは bit 不変）。
#[test]
fn host_rejected_shapes_return_the_host_error_for_the_flatten_model() {
    // Flatten の後の Linear の入力幅（12 = L·E）と、実際の系列長（L = 4 → 16）が合わない。
    let x = ids(&[6, 4], 0);
    let y = fdata(&[6, 4], 0.1);
    let cfg = FitConfig::new(1, 3);
    let h = compiled(emb_mha_flatten_linear(), sgd(), Loss::Mse).fit(&x, &y, cfg);
    let mut m = compiled(emb_mha_flatten_linear(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let d = m.fit_on(Device::Cpu, &x, &y, cfg);
    let (h, d) = (h.expect_err("host"), d.expect_err("device"));
    assert!(matches!(h, AutodiffError::Shape(_)), "{h:?}");
    assert_eq!(norm(h), norm(d));
    assert_eq!(params_bits_of(&m), before);
}

// ---------------------------------------------------------------- Metal 実機（#4521）

/// Metal 実機の結合テスト（`#[ignore]`。CI では実行しない）。受理する 4 構成を、Metal の `fit_on` とホストの
/// CPU `fit` で REQ-2 統一複合判定（tolerance 不変）で比べ、拒否（Flatten + 検証・CE・Adam）が store 生成前に
/// 効きパラメータが bit 不変であることを確かめる。同一デバイスの Tape 参照との bit 一致は
/// `tape_reference_cases` が見る（実測は Mac 側。bit 不一致なら記録して所有者の決定で REQ-2 統一複合判定へ）。MHA の GEMM が split-K へ振り向けられる形状は書き込み前の `Unsupported`
/// （E5 扱い）になりうるが、ここの小さな形状は入らない想定。
/// 実行: `cargo test -p fandhe-ai --release --lib fit_on_mha_mix_tests_4536::metal -- --ignored --nocapture --test-threads=1`
#[cfg(target_os = "macos")]
mod metal {
    use super::super::fit_on_loop_tests_4376::rng_lock;
    use super::super::fit_on_seq_layers_tests_4495::metal::on_metal;
    use super::*;

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mha_mix_models_match_host_fit() {
        on_metal(a_embedding_mha_flatten_linear_mse_matches_host_fit);
        on_metal(b_embedding_mha_flatten_mlp_mse_matches_host_fit);
        on_metal(c_embedding_mha_layer_norm_sequence_mse_matches_host_fit);
        on_metal(d_layer_norm_mha_flatten_mlp_mse_matches_host_fit);
    }

    /// 拒否: Flatten + 検証データ、MHA 列の CE・Adam。パラメータは bit 不変。
    /// 同一デバイス（Metal）の Tape 参照との bit 一致（NaN はクラス一致。判定は緩めない）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mha_mix_models_match_tape_reference() {
        on_metal(tape_reference_cases);
    }

    /// validation・predict・callback の保存・復元重みの同一デバイス Tape 参照比較（#4600。合否は上と独立）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mha_mix_validation_and_callbacks_match_tape_reference() {
        on_metal(tape_reference_with_validation_and_callbacks_cases);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mha_mix_rejections_keep_params_bit_identical() {
        on_metal(|| {
            let _g = rng_lock();
            let x = ids(&[8, 3], 0);
            let y = fdata(&[8, 4], 0.1);
            let (xv, yv) = (ids(&[4, 3], 1), fdata(&[4, 4], 0.2));
            let mut m = compiled(emb_mha_flatten_linear(), sgd(), Loss::Mse);
            let before = params_bits_of(&m);
            let e = m
                .fit_on_with_callbacks(
                    Device::Metal,
                    &x,
                    &y,
                    FitConfig::new(1, 4),
                    Some((&xv, &yv)),
                    &mut [],
                    &[],
                )
                .expect_err("Flatten + 検証データは E1 が拒否");
            assert!(format!("{e:?}").contains("Unsupported"), "{e:?}");
            assert_eq!(params_bits_of(&m), before);

            let mut m = compiled(
                emb_mha_flatten_linear(),
                Optimizer::Adam(AdamConfig::default()),
                Loss::Mse,
            );
            let before = params_bits_of(&m);
            let e = m
                .fit_on(Device::Metal, &x, &y, FitConfig::new(1, 4))
                .expect_err("MHA 列の Adam は E1 が拒否");
            assert!(format!("{e:?}").contains("Unsupported"), "{e:?}");
            assert_eq!(params_bits_of(&m), before);
        });
    }
}
