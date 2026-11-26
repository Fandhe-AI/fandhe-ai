//! イシュー #4373: 常駐チェーンの末尾活性化（ReLU・Sigmoid・Tanh）を、同一デバイスの Tape 参照
//! （`forward_resident` → 損失 → `backward_device_param_store` → `step_device_param_store*`）と
//! 突き合わせる facade 側テスト（`train_step_chain_activation_tests_4371` と同型）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain` を `cfg(test)` から直接呼ぶ。`build_device_chain_steps` は
//! predict 系と共用で末尾の `Linear + ReLU` を `act = Relu` の step として出すが、公開入口
//! `train_step_resident` は末尾活性化を従来どおり拒否する（決定記録 §5・§14。末尾 ReLU は公開の事前検証の
//! 層ループ、末尾 Sigmoid／Tanh は `build_device_chain_steps` が拒否する）。ここでは leaves と明示した `Activation` 列（末尾が非 `None`）から `ChainStep` を直接組む
//! （`fit_on` の層判別・結線は #4375／#4376 の担当）。
//!
//! # 判定（決定記録 §13 判断 2・§17 の #4373）
//! - CPU（CI で実行）: step ごとの loss と全パラメータの bit 一致（NaN のみクラス一致）。
//! - CUDA（`#[ignore]`・実機）: 未実測の構成は `Cmp::BitExact` を既定とし、実機で bit 不一致を記録した
//!   構成だけ「bit 一致、または不一致要素がすべて REQ-2 統一複合判定 `composite_close_f32` に合格」
//!   （`Cmp::BitOrComposite`。判定式・定数は不変）へ切り替える。bit 不一致数・最大差は標準出力へ出す。
//! - Metal（`#[ignore]`・実機）: 末尾 ReLU は Tape 参照と突き合わせる（未実測）。末尾 Sigmoid／Tanh は
//!   活性化部品が未実装のため、書き込み前の `Unsupported` とパラメータ不変だけを検証する。
//!
//! 成否の記録は `docs/compat-gpu-fit-entry-decision.md` §17 の #4373 の節。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, train_step_device_chain_with_loss, upload_class_targets,
};
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_activation_tests_4371::{
    Cmp, Loss, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_ce_tests_4363::class_indices;
use super::train_step_chain_tests_3251::xorshift_fill;

/// 更新則は SGD に限る（Adam・AdamW の内部入口 `train_step_device_chain_with_optimizer` を参照してよい
/// facade ファイルは `api_surface` の承認形で #4368 の数値テスト 1 件に固定されている。末尾活性化 ×
/// Adam 系の経路は autodiff の mock テストで検査する）。
type Opt = SgdConfig;

/// 層ごとの活性化列 `acts`（長さ = 層数。末尾は `None` 以外も可）からモデルを組む。
fn build_model(dims: &[usize], acts: &[Activation]) -> Sequential {
    assert_eq!(acts.len(), dims.len() - 1);
    let mut model = Sequential::new();
    for (i, w) in dims.windows(2).enumerate() {
        model = model.add_linear(w[0], w[1], 7600 + i as u64).unwrap();
        model = match acts[i] {
            Activation::None => model,
            Activation::Relu => model.add_relu(),
            Activation::Sigmoid => model.add_sigmoid(),
            Activation::Tanh => model.add_tanh(),
            Activation::Gelu => model.add_gelu(),
            other => panic!("unsupported activation {other:?}"),
        };
    }
    model
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は Tape 参照で step ごとの活性化列 `acts_per_step` に
/// 従って学習し、step ごとの loss と全パラメータを比較する。戻り値は各 step の loss（A）。
/// A は同じ store・同じ永続バッファのまま列だけが変わり、B は各 step でその列のモデルを使う。
fn compare_with_tape_path(
    device: Device,
    dims: &[usize],
    acts_per_step: &[Vec<Activation>],
    batch: usize,
    opt: Opt,
    loss_kind: Loss,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let model = build_model(dims, &acts_per_step[0]);
    let d_in = dims[0];
    let d_out = *dims.last().unwrap();
    let x = Tensor::new(xorshift_fill(31, batch * d_in), &[batch, d_in]).unwrap();
    let y = Tensor::new(xorshift_fill(32, batch * d_out), &[batch, d_out]).unwrap();
    let targets = class_indices(33, batch, d_out);
    let tape = crate::tape_for(device).expect("実機が必要");
    let mut store_a = model.init_device_param_store(&tape).unwrap();
    let mut store_b = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store_a, &x).unwrap();
    let (y_res, resident_loss) = match loss_kind {
        Loss::Mse => (
            tape.upload_resident(&store_a, &y).unwrap().0,
            ResidentChainLoss::Mse,
        ),
        Loss::Ce => (
            upload_class_targets(&store_a, &tape.0, &targets, d_out, batch).unwrap(),
            ResidentChainLoss::CrossEntropyMean,
        ),
    };

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for (step, acts) in acts_per_step.iter().enumerate() {
        let model = build_model(dims, acts);
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let chain_steps: Vec<_> = acts
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let handle = train_step_device_chain_with_loss(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &chain_steps,
            &opt,
            resident_loss,
        )
        .unwrap();
        drop(chain_steps);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);

        let tape_b = crate::tape_for(device).unwrap();
        let xv = tape_b.var_no_grad(&x);
        let pred = model.forward_resident(&tape_b, &xv, &mut store_b).unwrap();
        let loss = match loss_kind {
            Loss::Mse => pred.mse_loss(&tape_b.var_no_grad(&y)).unwrap(),
            Loss::Ce => pred
                .cross_entropy_loss(&targets, 1, Reduction::Mean)
                .unwrap(),
        };
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        tape_b
            .step_device_param_store(&mut store_b, &grads, &opt)
            .unwrap();

        let tag = format!("{device:?} {dims:?} {acts:?} {loss_kind:?} {opt:?} step {step}");
        check(
            &[loss_a.to_bits()],
            &[loss_b.to_bits()],
            &format!("{tag} loss"),
            cmp,
            &mut stats,
        );
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            check(
                &bits(a),
                &bits(b),
                &format!("{tag} param {i}"),
                cmp,
                &mut stats,
            );
        }
    }
    (losses, stats)
}

/// 全 step で同じ活性化列を使う版。
#[allow(clippy::too_many_arguments)]
fn compare_fixed(
    device: Device,
    dims: &[usize],
    acts: &[Activation],
    batch: usize,
    opt: Opt,
    steps: usize,
    loss_kind: Loss,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let seq = vec![acts.to_vec(); steps];
    compare_with_tape_path(device, dims, &seq, batch, opt, loss_kind, cmp)
}

use Activation::{Gelu, None as Nn, Relu, Sigmoid, Tanh};

fn sgd() -> Opt {
    SgdConfig::new(0.05)
}

/// 末尾が ReLU・Sigmoid・Tanh の 2 層モデル（中間は ReLU／Sigmoid／Tanh の各種）が Tape 参照と bit 一致する。
#[test]
fn cpu_final_activation_matches_tape_path_bit_exact() {
    for last in [Relu, Sigmoid, Tanh] {
        for mid in [Relu, Sigmoid, Tanh] {
            for loss in [Loss::Mse, Loss::Ce] {
                for opt in [sgd(), momentum_config()] {
                    compare_fixed(
                        Device::Cpu,
                        &[6, 8, 5],
                        &[mid, last],
                        4,
                        opt,
                        4,
                        loss,
                        Cmp::BitExact,
                    );
                }
            }
        }
    }
}

/// 1 層のみ（第 1 層の d_input を作らず、末尾活性化の勾配だけが dW に渡る）。
#[test]
fn cpu_single_layer_final_activation_matches_tape_path_bit_exact() {
    for last in [Relu, Sigmoid, Tanh] {
        for loss in [Loss::Mse, Loss::Ce] {
            compare_fixed(
                Device::Cpu,
                &[6, 5],
                &[last],
                4,
                sgd(),
                3,
                loss,
                Cmp::BitExact,
            );
        }
    }
}

/// 3〜4 層・混在・nesterov・batch 1・端数形状。
#[test]
fn cpu_final_activation_deep_mixed_batch_one_and_odd_shapes() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_fixed(
            Device::Cpu,
            &[5, 7, 6, 4, 3],
            &[Relu, Sigmoid, Tanh, Sigmoid],
            4,
            nesterov_config(),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_fixed(
            Device::Cpu,
            &[5, 7, 3],
            &[Sigmoid, Relu],
            1,
            sgd(),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_fixed(
            Device::Cpu,
            &[3, 11, 7],
            &[Tanh, Tanh],
            9,
            momentum_config(),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

/// 末尾活性化の有無・種別だけを step ごとに切り替える（鍵 `(m, 各層の幅)` は不変）。永続バッファと
/// `dact` スロットを引き継ぐ経路が古い値を読まず、新しい store で同じ step を行った Tape 参照と一致する。
#[test]
fn cpu_switching_final_activation_sequence_matches_tape_path_bit_exact() {
    let seqs: Vec<Vec<Activation>> = vec![
        vec![Relu, Nn],
        vec![Relu, Relu],
        vec![Sigmoid, Sigmoid],
        vec![Relu, Nn],
        vec![Tanh, Tanh],
        vec![Sigmoid, Relu],
        vec![Relu, Nn],
        vec![Tanh, Sigmoid],
    ];
    for loss in [Loss::Mse, Loss::Ce] {
        for opt in [sgd(), momentum_config()] {
            compare_with_tape_path(Device::Cpu, &[6, 8, 5], &seqs, 4, opt, loss, Cmp::BitExact);
        }
    }
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_final_activation_chain_trains_and_loss_decreases() {
    for last in [Sigmoid, Tanh] {
        let (losses, _) = compare_fixed(
            Device::Cpu,
            &[6, 12, 4],
            &[Relu, last],
            8,
            SgdConfig::new(0.5),
            8,
            Loss::Mse,
            Cmp::BitExact,
        );
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "{last:?}: {losses:?}"
        );
    }
}

/// 末尾が GELU（誤差関数版）のモデル。末尾 backward の `src` は最終層の前活性値 `pre[last]`（中間層の GELU と
/// 同じ規約。出力値から係数を作れないため。#4372・決定記録 §9 の段階 1）。Tape 参照と bit 一致する。
#[test]
fn cpu_final_gelu_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        for opt in [sgd(), momentum_config()] {
            for acts in [[Relu, Gelu], [Gelu, Gelu], [Sigmoid, Gelu]] {
                compare_fixed(
                    Device::Cpu,
                    &[6, 8, 5],
                    &acts,
                    4,
                    opt,
                    4,
                    loss,
                    Cmp::BitExact,
                );
            }
        }
        // 1 層のみ・3 層混在・batch 1・端数形状。
        compare_fixed(
            Device::Cpu,
            &[6, 5],
            &[Gelu],
            4,
            sgd(),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_fixed(
            Device::Cpu,
            &[5, 7, 6, 3],
            &[Gelu, Tanh, Gelu],
            1,
            nesterov_config(),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

/// 末尾 GELU を含む活性化列の切り替え（`dact`・`pre` スロットを引き継ぐ経路）。
#[test]
fn cpu_switching_final_gelu_sequence_matches_tape_path_bit_exact() {
    let seqs: Vec<Vec<Activation>> = vec![
        vec![Relu, Gelu],
        vec![Relu, Nn],
        vec![Gelu, Gelu],
        vec![Sigmoid, Sigmoid],
        vec![Relu, Gelu],
        vec![Tanh, Relu],
    ];
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[6, 8, 5],
            &seqs,
            4,
            sgd(),
            loss,
            Cmp::BitExact,
        );
    }
}

/// 末尾 GELU で学習が進む（有限な loss が下がる）。
#[test]
fn cpu_final_gelu_chain_trains_and_loss_decreases() {
    let (losses, _) = compare_fixed(
        Device::Cpu,
        &[6, 12, 4],
        &[Relu, Gelu],
        8,
        SgdConfig::new(0.5),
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

/// 公開入口 `train_step_resident` は従来どおり末尾活性化を `Unsupported` で拒否し（範囲は広げない。
/// 決定記録 §5・§14）、パラメータは bit 単位で不変。
#[test]
fn public_entry_still_rejects_final_activation() {
    for last in [Relu, Sigmoid, Tanh] {
        let model = build_model(&[4, 6, 3], &[Relu, last]);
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
            "{last:?}: 公開入口は Unsupported で拒否するはず"
        );
        let after: Vec<Vec<u32>> = tape
            .sync_device_param_store_to_host(&store)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        assert_eq!(before, after, "{last:?}: 拒否時は params 不変");
    }
}

/// 末尾活性化の拒否は未消費 forward の検査より後に判定する。未消費 forward が残る状態で
/// 末尾活性化のモデルを渡しても、従来どおり `PendingForwardUnconsumed` が返る（エラー優先順位の固定）。
#[test]
fn final_activation_guard_does_not_mask_pending_forward() {
    let model = build_model(&[4, 6, 3], &[Relu, Relu]);
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let mut store = model.init_device_param_store(&tape).unwrap();
    let x = Tensor::new(xorshift_fill(51, 5 * 4), &[5, 4]).unwrap();
    let y = Tensor::new(xorshift_fill(52, 5 * 3), &[5, 3]).unwrap();
    let x_res = tape.upload_resident(&store, &x).unwrap();
    let y_res = tape.upload_resident(&store, &y).unwrap();
    // forward を 1 回走らせて消費しない（leaf 登録が未消費のまま残る）。
    let xv = tape.var_no_grad(&x);
    let _pred = model.forward_resident(&tape, &xv, &mut store).unwrap();
    let r = model.train_step_resident(&mut store, &x_res, &y_res, &SgdConfig::new(0.05));
    assert!(
        matches!(
            r,
            Err(AutodiffError::Backend(
                BackendError::PendingForwardUnconsumed
            ))
        ),
        "未消費 forward が末尾活性化の拒否に隠れてはならない: {:?}",
        r.err()
    );
}

/// 幅の合わない `y` と末尾 ReLU が同居しても、従来どおり `Unsupported`（末尾活性化の拒否が形状検査より
/// 先。エラーの優先順位の固定）。`ShapeMismatch` に後退してはならない。
#[test]
fn final_activation_rejection_precedes_y_shape_mismatch() {
    for last in [Relu, Sigmoid, Tanh] {
        let model = build_model(&[4, 6, 3], &[Relu, last]);
        let tape = crate::tape_for(Device::Cpu).unwrap();
        let mut store = model.init_device_param_store(&tape).unwrap();
        let x = Tensor::new(xorshift_fill(61, 5 * 4), &[5, 4]).unwrap();
        // 最終層の幅は 3 だが y は 2 列。
        let y = Tensor::new(xorshift_fill(62, 5 * 2), &[5, 2]).unwrap();
        let x_res = tape.upload_resident(&store, &x).unwrap();
        let y_res = tape.upload_resident(&store, &y).unwrap();
        let r = model.train_step_resident(&mut store, &x_res, &y_res, &SgdConfig::new(0.05));
        assert!(
            matches!(r, Err(AutodiffError::Backend(BackendError::Unsupported(_)))),
            "{last:?}: Unsupported のはず: {:?}",
            r.err()
        );
    }
}

#[cfg(unix)]
mod cuda {
    use super::*;

    /// bit 不一致が実測で出た構成の判定（RTX 3060・sm_86。決定記録 §17 の #4373 の節）。未実測の構成は
    /// `Cmp::BitExact` を既定とし、実機で不一致を記録した構成だけ複合判定へ切り替える。Sigmoid は Tape 側が
    /// ホストの `eval::sigmoid` で最終桁が異なる。CE は #4364・#4371 で同一デバイス Tape との bit 一致が
    /// 成立しなかった実測と同じ傾向（MSE は ReLU・Tanh とも bit 一致）。
    const CMP: Cmp = Cmp::BitOrComposite;

    fn run(acts: &[Activation], dims: &[usize], loss: Loss, opt: Opt, cmp: Cmp) {
        // CUDA コンテキストはプロセス共有のため、他の CUDA テストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let (_, stats) = compare_fixed(Device::Cuda(0), dims, acts, 16, opt, 4, loss, cmp);
        println!(
            "#4373 cuda {acts:?} {dims:?} {loss:?} {opt:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_final_relu_matches_tape_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            run(&[Relu, Relu], &[32, 24, 10], loss, sgd(), cmp);
            run(
                &[Sigmoid, Relu],
                &[32, 24, 10],
                loss,
                momentum_config(),
                // 中間層が Sigmoid（Tape 側がホストの `eval::sigmoid`）のため MSE でも複合判定。
                CMP,
            );
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_final_sigmoid_matches_tape_path() {
        for loss in [Loss::Mse, Loss::Ce] {
            run(&[Relu, Sigmoid], &[32, 24, 10], loss, sgd(), CMP);
            run(
                &[Sigmoid, Sigmoid],
                &[32, 24, 10],
                loss,
                momentum_config(),
                CMP,
            );
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_final_tanh_matches_tape_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            run(&[Relu, Tanh], &[32, 24, 10], loss, sgd(), cmp);
            run(&[Tanh, Tanh], &[32, 24, 10], loss, nesterov_config(), cmp);
        }
    }

    /// 末尾 GELU（`src` = `pre[last]`）。判定は構成ごとに実測で選ぶ（RTX 3060・sm_86。GB10 は未実測。
    /// 決定記録 §10 の #4372「末尾 GELU の CUDA 実測」）:
    /// - MSE（`[Relu, Gelu]`・`[Gelu, Gelu]`）: bit 一致（0/4172）のため `Cmp::BitExact`。
    /// - CE `[Relu, Gelu]`: bit 不一致 29/4172（最大絶対差 1.49e-8）、CE `[Gelu, Gelu]`: 42/4172（同 2.38e-7）。
    ///   いずれも統一複合判定に合格するため、この 2 構成だけ `Cmp::BitOrComposite`（判定式・定数は不変）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_final_gelu_matches_tape_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            run(&[Relu, Gelu], &[32, 24, 10], loss, sgd(), cmp);
            run(&[Gelu, Gelu], &[32, 24, 10], loss, nesterov_config(), cmp);
        }
    }

    /// 末尾活性化の有無・種別を切り替える step 列（永続バッファと `dact` を引き継ぐ）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_switching_final_activation_matches_tape_path() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let seqs: Vec<Vec<Activation>> = vec![
            vec![Relu, Nn],
            vec![Relu, Relu],
            vec![Relu, Tanh],
            vec![Relu, Nn],
            vec![Tanh, Tanh],
            vec![Relu, Relu],
        ];
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            let (_, stats) = compare_with_tape_path(
                Device::Cuda(0),
                &[32, 24, 10],
                &seqs,
                16,
                momentum_config(),
                loss,
                cmp,
            );
            println!(
                "#4373 cuda switching {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
                stats.total, stats.bit_mismatch, stats.max_abs_diff
            );
        }
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    /// 末尾 ReLU は Metal に ReLU 部品があるため Tape 参照と比べる（未実測。判定は bit 一致を既定とする）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_final_relu_matches_tape_path() {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let (_, stats) = compare_fixed(
            Device::Metal,
            &[32, 24, 10],
            &[Relu, Relu],
            16,
            sgd(),
            4,
            Loss::Mse,
            Cmp::BitExact,
        );
        println!(
            "#4373 metal final relu: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    /// Metal の Sigmoid／Tanh 部品は未実装（既定の `Unsupported`）。チェーンは最初の書き込み前に
    /// `Unsupported` で止まり、パラメータが bit 単位で不変であることを確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_final_sigmoid_and_tanh_reject_before_writing() {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        for last in [Sigmoid, Tanh] {
            let dims = [32usize, 24, 10];
            let acts = [Relu, last];
            let model = build_model(&dims, &acts);
            let batch = 16;
            let x = Tensor::new(xorshift_fill(31, batch * dims[0]), &[batch, dims[0]]).unwrap();
            let y = Tensor::new(xorshift_fill(32, batch * dims[2]), &[batch, dims[2]]).unwrap();
            let tape = crate::tape_for(Device::Metal).expect("実機が必要");
            let mut store = model.init_device_param_store(&tape).unwrap();
            let x_res = tape.upload_resident(&store, &x).unwrap();
            let y_res = tape.upload_resident(&store, &y).unwrap().0;
            let before: Vec<Vec<u32>> = tape
                .sync_device_param_store_to_host(&store)
                .unwrap()
                .iter()
                .map(bits)
                .collect();
            let leaves = store.snapshot_resident_params(&tape.0).unwrap();
            let chain_steps: Vec<_> = acts
                .iter()
                .enumerate()
                .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                .collect();
            let r = train_step_device_chain_with_loss(
                &mut store,
                &tape.0,
                &x_res.0,
                &y_res,
                &chain_steps,
                &sgd(),
                ResidentChainLoss::Mse,
            );
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{last:?}: Metal の活性化部品は未実装なので Unsupported のはず"
            );
            drop(chain_steps);
            drop(leaves);
            let after: Vec<Vec<u32>> = tape
                .sync_device_param_store_to_host(&store)
                .unwrap()
                .iter()
                .map(bits)
                .collect();
            assert_eq!(before, after, "{last:?}: 拒否時は params 不変");
        }
    }
}
