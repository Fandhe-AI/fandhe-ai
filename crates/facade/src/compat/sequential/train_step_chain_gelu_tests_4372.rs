//! イシュー #4372: 常駐チェーンの中間層 GELU（誤差関数版）を、同一デバイスの Tape 参照と突き合わせる
//! facade 側テスト（`train_step_chain_activation_tests_4371` と同型。比較ヘルパーはそちらを再利用する）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain` を `cfg(test)` から直接呼ぶ。公開入口 `train_step_resident`
//! の範囲（ReLU のみ）は変えない。`fit_on` の層判別と結線は #4375／#4376 の担当。
//!
//! # `gelu_tanh` は含めない（決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 の #4372 の決定）
//! チェーンの種別選択子（`Activation`）に tanh 近似版は無く、構造上表現できない。本ファイルは
//! 現行の公開入口が `add_gelu_tanh` を含むモデルを `Unsupported` で拒否しパラメータを変えないこと、
//! および層判別に使う `Module::as_gelu` が `Gelu` でだけ true になること（`GeluTanh` を GELU と
//! 取り違えない前提）を固定する。
//!
//! # 判定
//! - CPU（CI で実行）: step ごとの loss と全パラメータの bit 一致（NaN のみクラス一致）。
//! - CUDA（`#[ignore]`・実機）: `Cmp::BitExact` を既定とし、実機で bit 不一致を記録した構成だけ
//!   `Cmp::BitOrComposite`（bit 一致、または不一致要素がすべて REQ-2 統一複合判定に合格。判定式・定数は不変）
//!   へ切り替える（#4369 の方針）。実測は RTX 3060（sm_86）で、GB10 は未実測。
//! - Metal（`#[ignore]`・実機）: 部品は #4522 で実装済み。Tape 参照と突き合わせ、既定は bit 一致。Mac で
//!   bit 不一致を実測して記録した（機材, 構成）だけ REQ-2 統一複合判定（全量合格が必須。#4371 の
//!   `METAL_REQ2_MEASURED`・`Cmp::Tally`）へ切り替える（#4576・所有者決定 2026-11-28。判定式・tolerance は不変）。
//!
//! 成否の記録は `docs/compat-gpu-fit-entry-decision.md` §10（#4372）。

#[cfg(target_os = "macos")]
use super::train_step_chain_activation_tests_4371::Verdicts;
use super::train_step_chain_activation_tests_4371::{
    Cmp, Loss, bits, compare_switching_with_tape_path, compare_with_tape_path, momentum_config,
    nesterov_config,
};
use super::train_step_chain_tests_3251::xorshift_fill;
use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_tensor_core::Device;

use Activation::{Gelu, Relu, Sigmoid};

#[test]
fn cpu_gelu_chain_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        for config in [SgdConfig::new(0.05), momentum_config()] {
            compare_with_tape_path(
                Device::Cpu,
                &[6, 8, 5],
                &[Gelu],
                4,
                &config,
                4,
                loss,
                Cmp::BitExact,
            );
        }
        compare_with_tape_path(
            Device::Cpu,
            &[7, 9, 6, 4],
            &[Gelu, Gelu],
            5,
            &nesterov_config(),
            4,
            loss,
            Cmp::BitExact,
        );
    }
}

#[test]
fn cpu_mixed_gelu_relu_sigmoid_chain_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[5, 7, 6, 4, 3],
            &[Gelu, Relu, Sigmoid],
            4,
            &momentum_config(),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[7, 9, 6, 4],
            &[Relu, Gelu],
            5,
            &SgdConfig::new(0.05),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

#[test]
fn cpu_gelu_chain_matches_tape_path_batch_one_and_odd_shapes() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[5, 7, 3],
            &[Gelu],
            1,
            &SgdConfig::new(0.05),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[3, 11, 7],
            &[Gelu],
            9,
            &momentum_config(),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

/// 活性化列だけを step ごとに切り替える（Gelu ↔ Sigmoid／ReLU）。前活性値のスロットを引き継ぐ経路が
/// 古い値を読まないこと（Gelu の backward は前活性値を読むため、スロットの取り違えが直接出る）。
#[test]
fn cpu_switching_gelu_activation_sequence_matches_tape_path_bit_exact() {
    let seqs: Vec<Vec<Activation>> = vec![
        vec![Relu, Relu],
        vec![Gelu, Gelu],
        vec![Gelu, Sigmoid],
        vec![Relu, Gelu],
        vec![Sigmoid, Relu],
        vec![Gelu, Relu],
        vec![Relu, Relu],
    ];
    for loss in [Loss::Mse, Loss::Ce] {
        for config in [SgdConfig::new(0.05), momentum_config()] {
            compare_switching_with_tape_path(
                Device::Cpu,
                &[6, 8, 7, 5],
                &seqs,
                4,
                &config,
                loss,
                Cmp::BitExact,
            );
        }
    }
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_gelu_chain_trains_and_loss_decreases() {
    let (losses, _) = compare_with_tape_path(
        Device::Cpu,
        &[6, 12, 4],
        &[Gelu],
        8,
        &SgdConfig::new(0.5),
        8,
        Loss::Mse,
        Cmp::BitExact,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// 公開入口 `train_step_resident` は `gelu`・`gelu_tanh` とも従来どおり拒否する（範囲は広げない）。
/// 有効な常駐入力で実際に入口を呼び、`Unsupported` が返ってパラメータが bit 単位で不変であることまで確認する。
/// `gelu_tanh` は本 issue の決定でチェーンに含めない（種別選択子を持たない）ため、将来 #4375 が層判別を
/// 結線しても拒否が残ることの前提（`as_gelu` は `GeluTanh` で false）も別テストで固定する。
#[test]
fn public_entry_still_rejects_gelu_and_gelu_tanh() {
    for tanh_variant in [false, true] {
        let model = {
            let m = Sequential::new().add_linear(4, 6, 7400).unwrap();
            let m = if tanh_variant {
                m.add_gelu_tanh()
            } else {
                m.add_gelu()
            };
            m.add_linear(6, 3, 7401).unwrap()
        };
        let tape = crate::tape_for(Device::Cpu).unwrap();
        let mut store = model.init_device_param_store(&tape).unwrap();
        let before: Vec<Vec<u32>> = tape
            .sync_device_param_store_to_host(&store)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        let x = Tensor::new(xorshift_fill(41, 5 * 4), &[5, 4]).unwrap();
        let y = Tensor::new(xorshift_fill(42, 5 * 3), &[5, 3]).unwrap();
        let x_res = tape.upload_resident(&store, &x).unwrap();
        let y_res = tape.upload_resident(&store, &y).unwrap();
        let r = model.train_step_resident(&mut store, &x_res, &y_res, &SgdConfig::new(0.05));
        assert!(
            matches!(r, Err(AutodiffError::Backend(BackendError::Unsupported(_)))),
            "tanh_variant={tanh_variant}: 公開入口は Unsupported で拒否するはず"
        );
        let after: Vec<Vec<u32>> = tape
            .sync_device_param_store_to_host(&store)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        assert_eq!(
            before, after,
            "tanh_variant={tanh_variant}: 拒否時は params 不変"
        );
    }
}

/// 層判別フック `Module::as_gelu` は誤差関数版の `Gelu` でだけ true（`GeluTanh` を GELU と取り違えない。
/// チェーンは `Activation::Gelu` しか持たないため、取り違えると近似式の層を erf 版として学習してしまう）。
#[test]
fn as_gelu_is_true_only_for_the_erf_variant() {
    use fandhe_ai_autodiff::nn::Module;
    assert!(Module::as_gelu(&fandhe_ai_autodiff::nn::activation::Gelu));
    assert!(!Module::as_gelu(
        &fandhe_ai_autodiff::nn::activation::GeluTanh
    ));
}

// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda {
    use super::*;

    /// bit 不一致が実測で出た構成の判定（RTX 3060・sm_86 の実測は決定記録 §10 の #4372 記録）。Gelu・MSE は bit 一致が
    /// 成立したため `BitExact` で固定し、CE と Sigmoid を含む構成（Tape 側がホストの `eval::sigmoid`）は REQ-2 判定にする。
    /// 切り替えは構成ごとで機材を問わない（#4369・#4371 と同じ。不一致を記録していない構成は bit 一致が既定）。
    const CMP: Cmp = Cmp::BitOrComposite;

    fn run(hidden: &[Activation], dims: &[usize], loss: Loss, config: &SgdConfig, cmp: Cmp) {
        // CUDA コンテキストはプロセス共有のため、他の CUDA テストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let (_, stats) =
            compare_with_tape_path(Device::Cuda(0), dims, hidden, 16, config, 4, loss, cmp);
        println!(
            "#4372 cuda {hidden:?} {dims:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_gelu_chain_matches_tape_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            run(&[Gelu], &[32, 24, 10], loss, &SgdConfig::new(0.05), cmp);
            run(&[Gelu], &[32, 24, 10], loss, &momentum_config(), cmp);
            run(
                &[Gelu, Gelu],
                &[32, 24, 16, 10],
                loss,
                &nesterov_config(),
                cmp,
            );
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_mixed_gelu_chain_matches_tape_path() {
        for loss in [Loss::Mse, Loss::Ce] {
            run(
                &[Gelu, Relu, Sigmoid],
                &[32, 24, 20, 16, 10],
                loss,
                &momentum_config(),
                CMP,
            );
        }
    }

    /// 活性化列を切り替える step（永続バッファと前活性値のスロットを引き継ぐ）が、各 step で新しく組んだ
    /// Tape 参照と判定内で一致する。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_switching_gelu_activation_sequence_matches_tape_path() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let seqs: Vec<Vec<Activation>> = vec![
            vec![Relu, Relu],
            vec![Gelu, Gelu],
            vec![Gelu, Sigmoid],
            vec![Relu, Gelu],
            vec![Gelu, Relu],
            vec![Relu, Relu],
        ];
        for loss in [Loss::Mse, Loss::Ce] {
            let (_, stats) = compare_switching_with_tape_path(
                Device::Cuda(0),
                &[32, 24, 20, 10],
                &seqs,
                16,
                &momentum_config(),
                loss,
                CMP,
            );
            println!(
                "#4372 cuda switching {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
                stats.total, stats.bit_mismatch, stats.max_abs_diff
            );
        }
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    /// Metal の GELU 部品（#4522）を Tape 参照と突き合わせる。判定は構成ごとに決める（#4576・所有者決定
    /// 2026-11-28）。実測して記録した（機材, 構成）だけ REQ-2 統一複合判定（全量合格が必須）、GELU 自体は
    /// bit 一致のまま。REQ-2 にした構成は、CE の部品（`exp`／`log`。#4365）または Sigmoid（Tape が macOS の
    /// `expf` を使う）が原因で、GELU の差ではない。tolerance・判定式は不変。
    const CMP: Cmp = Cmp::Tally;

    fn run(
        v: &mut Verdicts,
        label: &str,
        hidden: &[Activation],
        dims: &[usize],
        loss: Loss,
        config: &SgdConfig,
    ) {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let (_, stats) =
            compare_with_tape_path(Device::Metal, dims, hidden, 16, config, 4, loss, CMP);
        println!(
            "#4372 metal {hidden:?} {dims:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
        v.record(label, &stats);
    }

    fn name(base: &str, loss: Loss) -> String {
        format!("4372:{base}:{}", format!("{loss:?}").to_lowercase())
    }

    fn gelu_chain(loss: Loss) {
        let mut v = Verdicts::default();
        let dims = [32, 24, 10];
        run(
            &mut v,
            &name("gelu_plain", loss),
            &[Gelu],
            &dims,
            loss,
            &SgdConfig::new(0.05),
        );
        run(
            &mut v,
            &name("gelu_momentum", loss),
            &[Gelu],
            &dims,
            loss,
            &momentum_config(),
        );
        run(
            &mut v,
            &name("gelu2_nesterov", loss),
            &[Gelu, Gelu],
            &[32, 24, 16, 10],
            loss,
            &nesterov_config(),
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_gelu_chain_matches_tape_path_mse() {
        gelu_chain(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_gelu_chain_matches_tape_path_ce() {
        gelu_chain(Loss::Ce);
    }

    fn mixed_gelu_chain(loss: Loss) {
        let mut v = Verdicts::default();
        run(
            &mut v,
            &name("mixed_gelu", loss),
            &[Gelu, Relu, Sigmoid],
            &[32, 24, 20, 16, 10],
            loss,
            &momentum_config(),
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mixed_gelu_chain_matches_tape_path_mse() {
        mixed_gelu_chain(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mixed_gelu_chain_matches_tape_path_ce() {
        mixed_gelu_chain(Loss::Ce);
    }

    /// 活性化列を切り替える step が、各 step で新しく組んだ Tape 参照と一致する。
    fn switching_sequence(loss: Loss) {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let seqs: Vec<Vec<Activation>> = vec![
            vec![Relu, Relu],
            vec![Gelu, Gelu],
            vec![Gelu, Sigmoid],
            vec![Relu, Gelu],
            vec![Gelu, Relu],
            vec![Relu, Relu],
        ];
        let (_, stats) = compare_switching_with_tape_path(
            Device::Metal,
            &[32, 24, 20, 10],
            &seqs,
            16,
            &momentum_config(),
            loss,
            CMP,
        );
        println!(
            "#4372 metal switching {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
        let mut v = Verdicts::default();
        v.record(&name("switching_gelu", loss), &stats);
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_switching_gelu_activation_sequence_matches_tape_path_mse() {
        switching_sequence(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_switching_gelu_activation_sequence_matches_tape_path_ce() {
        switching_sequence(Loss::Ce);
    }
}
