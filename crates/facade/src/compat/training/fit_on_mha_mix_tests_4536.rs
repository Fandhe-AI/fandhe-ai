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
//! # 範囲外
//! 同一デバイスの Tape 参照との bit 一致は `backend-cpu/tests/mha_mixed_train_chain_parity.rs`（チェーン直呼び）が
//! 担う。本ファイルは公開の `fit_on` だけを呼び、`api_surface` が固定する内部入口名を一切書かない。

use super::fit_on_loop_tests_4376::{compiled, labels, sgd};
use super::fit_on_seq_layers_tests_4495::{
    RefLayer, compare_retry, compare_tape_retry, fdata, ids, norm, params_bits_of,
};
use super::*;
use crate::optim::AdamConfig;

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
