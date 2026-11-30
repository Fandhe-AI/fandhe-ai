//! イシュー #4371: 常駐チェーンの中間層 Sigmoid・Tanh を、同一デバイスの Tape 参照
//! （`forward_resident` → 損失 → `backward_device_param_store` → `step_device_param_store`）と
//! 突き合わせる facade 側テスト（`train_step_chain_ce_tests_4363` と同型）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain` を `cfg(test)` から直接呼ぶ。`build_device_chain_steps`
//! は公開入口 `train_step_resident` の範囲（ReLU のみ）を守るため Sigmoid／Tanh を拒否するので、
//! ここでは leaves と明示した `Activation` 列から `ChainStep` を直接組む（`fit_on` の層判別・結線は
//! #4375／#4376 の担当）。
//!
//! # 判定
//! - CPU（CI で実行）: step ごとの loss と全パラメータの bit 一致（NaN のみクラス一致）。
//! - CUDA（`#[ignore]`・実機）: 未実測の構成は `Cmp::BitExact` を既定とし、実機で bit 不一致を記録した
//!   構成だけ「bit 一致、または不一致要素がすべて REQ-2 統一複合判定 `composite_close_f32` に合格」
//!   （`Cmp::BitOrComposite`。判定式・定数は不変）へ切り替える（#4369 の方針）。bit 不一致数・最大差は
//!   標準出力へ出す。実測は RTX 3060（sm_86）で、GB10 は未実測。
//! - Metal（`#[ignore]`・実機）: 部品は #4522 で実装済み。Tape 参照と突き合わせ、既定は bit 一致。Mac で
//!   bit 不一致を実測して記録した（機材, 構成）だけ REQ-2 統一複合判定（全量合格が必須。`METAL_REQ2_MEASURED`・
//!   `Cmp::Tally`）へ切り替える（#4576・所有者決定 2026-11-28。判定式・tolerance は不変）。
//!
//! 成否の記録は `docs/compat-gpu-fit-entry-decision.md` §10（#4371）。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, train_step_device_chain_with_loss, upload_class_targets,
};
use fandhe_ai_tensor_core::Device;
#[cfg(all(unix, not(target_os = "macos")))]
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

use super::train_step_chain_adam_tests_4368::{Judge, Req2Tally};
use super::train_step_chain_tests_3251::xorshift_fill;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Loss {
    Mse,
    Ce,
}

/// 比較の合否方式。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cmp {
    /// 全要素 bit 一致（NaN のみクラス一致）。CPU。
    BitExact,
    /// bit 一致、または不一致要素がすべて統一複合判定に合格。GPU 実機。
    /// CUDA 実機テスト（`cfg(all(unix, not(target_os = "macos")))`）だけが構築する。非 unix・macOS では未構築で dead_code になるため cfg で外す。
    #[cfg(all(unix, not(target_os = "macos")))]
    BitOrComposite,
    /// 落とさずに集計だけする（Metal 実機。#4576・所有者決定 2026-11-28）。bit 不一致・最大誤差・REQ-2 外れを
    /// `Stats::req2`（`Req2Tally`。非有限は不合格で、同じ NaN も合格にしない）へ溜め、合否は呼び出し側が
    /// 構成ごとの判定（[`judge_for_metal_key`]）で全構成の集計を出力し終えてから決める。
    #[cfg(target_os = "macos")]
    Tally,
}

/// 比較結果の集計（GPU 実機の記録用に標準出力へ出す）。
#[derive(Default, Debug)]
pub(super) struct Stats {
    pub(super) total: usize,
    /// 比較した要素のうち両側とも有限だった件数（NaN 同士の一致で比較が空振りしていないことの確認用。#4382）。
    pub(super) finite: usize,
    pub(super) bit_mismatch: usize,
    pub(super) max_abs_diff: f32,
    /// `Cmp::Tally` のときの REQ-2 集計（最大相対誤差・外れ件数を含む）。
    #[cfg(target_os = "macos")]
    pub(super) req2: Req2Tally,
}

pub(super) fn build_model(dims: &[usize], hidden: &[Activation]) -> Sequential {
    assert_eq!(hidden.len(), dims.len() - 2);
    let mut model = Sequential::new();
    for (i, w) in dims.windows(2).enumerate() {
        if i > 0 {
            model = match hidden[i - 1] {
                Activation::Relu => model.add_relu(),
                Activation::Sigmoid => model.add_sigmoid(),
                Activation::Tanh => model.add_tanh(),
                Activation::Gelu => model.add_gelu(),
                other => panic!("unsupported hidden activation {other:?}"),
            };
        }
        model = model.add_linear(w[0], w[1], 7400 + i as u64).unwrap();
    }
    model
}

pub(super) fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous() 直後は必ず as_slice() が Some を返す")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// `actual` と `expected`（bit 列）を比較して集計し、方式に従って合否を判定する。
pub(super) fn check(actual: &[u32], expected: &[u32], what: &str, cmp: Cmp, stats: &mut Stats) {
    assert_eq!(actual.len(), expected.len(), "{what}: len");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let (fa, fe) = (f32::from_bits(*a), f32::from_bits(*e));
        #[cfg(target_os = "macos")]
        if cmp == Cmp::Tally {
            stats.req2.add(&[fa], &[fe], what);
        }
        stats.total += 1;
        if fa.is_finite() && fe.is_finite() {
            stats.finite += 1;
        }
        if a == e || (fa.is_nan() && fe.is_nan()) {
            continue;
        }
        stats.bit_mismatch += 1;
        if fa.is_finite() && fe.is_finite() {
            stats.max_abs_diff = stats.max_abs_diff.max((fa - fe).abs());
        }
        match cmp {
            Cmp::BitExact => panic!("{what} idx {i}: {fa} vs {fe} (bit mismatch)"),
            #[cfg(target_os = "macos")]
            Cmp::Tally => {}
            // 長さ・有限性の食い違いは複合判定が不合格にする（非有限は false）。
            #[cfg(all(unix, not(target_os = "macos")))]
            Cmp::BitOrComposite => assert!(
                composite_close_f32(fa, fe),
                "{what} idx {i}: {fa} vs {fe} (outside the unified composite judgement)"
            ),
        }
    }
}

/// Tape 参照と bit 一致しないと**Mac で実測して記録された** Metal の（機材キー, 構成名）の組（#4576・#4371・#4372）。
/// ここに無い組は bit 一致を要求する（未実測の機材・構成を緩めない。別機材の実測を流用しない）。
/// キーは `"metal:<MTLDevice.name>"`（例 `"metal:Apple M4"`。M4 Max 等の未実測機には効かない）。
/// 原因は 2 つ。(1) Sigmoid: Tape（ホスト）は macOS の `expf`（正しく丸められない入力が約 0.05% ある）を使い、
/// 常駐チェーンは正しく丸める `exp` を使う。(2) CE: Metal の CE 部品の `exp`／`log` が Tape のホスト計算と違う
/// （#4365 と同じ）。判定式・tolerance・baseline は変えない（REQ-2 統一複合判定の `composite_close_f32`）。
/// 登録は Mac mini（Apple M4）の実測で bit 不一致を確かめた 21 構成だけ。内訳は活性化の 14 構成（Sigmoid 由来の
/// MSE 3・CE 11。うち CE は Tanh・GELU・混在・切替を含む。§23.10）と、Embedding チェーン（#4388・#4517）の CE 7 構成
/// （MSE と不一致 0 の CE 3 構成は bit 一致のまま。#4520・所有者決定 2026-11-29。§20.9）。REQ-2 は全量合格が必須。
/// 実測値は `docs/backend-metal-resident-stage23-unsafe-audit.md` §23.10・§20.9。
pub(super) const METAL_REQ2_MEASURED: &[(&str, &str)] = &[
    ("metal:Apple M4", "4371:sigmoid_plain:ce"),
    ("metal:Apple M4", "4371:sigmoid_momentum:ce"),
    ("metal:Apple M4", "4371:sigmoid_momentum:mse"),
    ("metal:Apple M4", "4371:tanh_plain:ce"),
    ("metal:Apple M4", "4371:tanh2_nesterov:ce"),
    ("metal:Apple M4", "4371:mixed:ce"),
    ("metal:Apple M4", "4371:switching:ce"),
    ("metal:Apple M4", "4371:switching:mse"),
    ("metal:Apple M4", "4372:gelu_plain:ce"),
    ("metal:Apple M4", "4372:gelu_momentum:ce"),
    ("metal:Apple M4", "4372:gelu2_nesterov:ce"),
    ("metal:Apple M4", "4372:mixed_gelu:ce"),
    ("metal:Apple M4", "4372:mixed_gelu:mse"),
    ("metal:Apple M4", "4372:switching_gelu:ce"),
    ("metal:Apple M4", "4388:metal:emb_only_1:ce"),
    ("metal:Apple M4", "4388:metal:emb_linear:ce"),
    ("metal:Apple M4", "4388:metal:emb_mlp_relu:ce"),
    ("metal:Apple M4", "4388:metal:emb_mlp_tanh:ce"),
    ("metal:Apple M4", "4388:metal:emb_ln:ce"),
    ("metal:Apple M4", "4388:metal:emb_padding:ce"),
    ("metal:Apple M4", "4388:metal:emb_fraction:ce"),
];

/// 機材キーと構成名から Metal の判定方式を決める純関数（Linux の単体テストで固定できるよう実機から分離）。
/// 登録済みの組だけ `Judge::Req2`、それ以外は `Judge::Bits`。
pub(super) fn judge_for_metal_key(key: &str, label: &str) -> Judge {
    if METAL_REQ2_MEASURED.contains(&(key, label)) {
        Judge::Req2
    } else {
        Judge::Bits
    }
}

/// 集計から合否を決める純関数。`Bits` は bit 不一致 0、`Req2` は統一複合判定の外れ 0 が合格
/// （非有限は不合格・同じ NaN も合格にしない）。`LossGrad` はこの経路では使わない。
pub(super) fn verdict(judge: Judge, t: &Req2Tally) -> Result<(), String> {
    match judge {
        Judge::Bits if t.bit_mismatch == 0 => Ok(()),
        Judge::Bits => Err(format!(
            "bit 不一致 {} 件 {:?}",
            t.bit_mismatch, t.first_bit_mismatch
        )),
        Judge::Req2 if t.fails == 0 => Ok(()),
        Judge::Req2 => Err(format!("REQ-2 外れ {} 件 {:?}", t.fails, t.first_fail)),
        Judge::LossGrad => Err("Judge::LossGrad は Metal の活性化構成では使わない".to_string()),
    }
}

/// Metal 実機の機材キー（`MetalDeviceProvider::select` → `DeviceInfo::name` = `MTLDevice.name`）。
/// 取れないときは `"metal:unknown"`（どの登録にも一致せず `Bits`）。
#[cfg(target_os = "macos")]
pub(super) fn metal_device_key() -> String {
    use fandhe_ai_tensor_core::DeviceProvider;
    match fandhe_ai_backend_metal::MetalDeviceProvider::new().select(Device::Metal) {
        Ok(info) => format!("metal:{}", info.name),
        Err(_) => "metal:unknown".to_string(),
    }
}

/// Metal 実機テストの構成別判定の集約。各構成の集計を判定より先に出力し、全構成を出し切ってから
/// `finish` で合否を決める（最初の外れで打ち切らない）。
#[cfg(target_os = "macos")]
#[derive(Default)]
pub(super) struct Verdicts {
    failures: Vec<String>,
}

#[cfg(target_os = "macos")]
impl Verdicts {
    pub(super) fn record(&mut self, label: &str, stats: &Stats) {
        let key = metal_device_key();
        let judge = judge_for_metal_key(&key, label);
        stats.req2.report(
            "[metal-activation]",
            &format!("{label} key={key} judge={judge:?}"),
        );
        if let Err(e) = verdict(judge, &stats.req2) {
            self.failures
                .push(format!("{label} ({key}, {judge:?}): {e}"));
        }
    }

    pub(super) fn finish(self) {
        assert!(self.failures.is_empty(), "判定外れ: {:#?}", self.failures);
    }
}

fn class_indices(seed: u64, batch: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = xorshift_fill(seed, batch)
        .iter()
        .map(|f| (((f + 0.5) * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[batch]).unwrap()
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は Tape 参照で `steps` 回学習し、step ごとの
/// loss と全パラメータを比較する。戻り値は各 step の loss（A）。
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_with_tape_path(
    device: Device,
    dims: &[usize],
    hidden: &[Activation],
    batch: usize,
    config: &SgdConfig,
    steps: usize,
    loss_kind: Loss,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let seq = vec![hidden.to_vec(); steps];
    compare_switching_with_tape_path(device, dims, &seq, batch, config, loss_kind, cmp)
}

/// [`compare_with_tape_path`] の step ごとに中間層の活性化列を変えられる版（`hidden_per_step.len()` が
/// step 数）。A（チェーン）は同じ store・同じ永続バッファのまま列だけが変わり、B（Tape 参照）は各 step で
/// その列のモデルを使うため、引き継いだバッファの古い値を読む経路があれば bit 不一致で検出される。
pub(super) fn compare_switching_with_tape_path(
    device: Device,
    dims: &[usize],
    hidden_per_step: &[Vec<Activation>],
    batch: usize,
    config: &SgdConfig,
    loss_kind: Loss,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let model = build_model(dims, &hidden_per_step[0]);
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
    for (step, hidden) in hidden_per_step.iter().enumerate() {
        let mut acts: Vec<Activation> = hidden.to_vec();
        acts.push(Activation::None);
        let model = build_model(dims, hidden);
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
            config,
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
            .step_device_param_store(&mut store_b, &grads, config)
            .unwrap();

        let tag = format!("{device:?} {dims:?} {hidden:?} {loss_kind:?} step {step}");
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

pub(super) fn momentum_config() -> SgdConfig {
    SgdConfig {
        lr: 0.05,
        momentum: 0.9,
        dampening: 0.1,
        weight_decay: 1e-3,
        nesterov: false,
    }
}

pub(super) fn nesterov_config() -> SgdConfig {
    SgdConfig {
        lr: 0.05,
        momentum: 0.9,
        dampening: 0.0,
        weight_decay: 1e-3,
        nesterov: true,
    }
}

use Activation::{Relu, Sigmoid, Tanh};

/// 同じバッチ・層幅のまま活性化列だけを step ごとに切り替える（ReLU→Sigmoid→Tanh→ReLU→…）。永続バッファを
/// 引き継ぐ経路（前活性値のスロット含む）が古い値を読まず、新しい store で同じ step を行った Tape 参照と
/// bit 一致する（PR #4454 Codex P1）。
#[test]
fn cpu_switching_activation_sequence_matches_tape_path_bit_exact() {
    let seqs: Vec<Vec<Activation>> = vec![
        vec![Relu, Relu],
        vec![Sigmoid, Tanh],
        vec![Tanh, Sigmoid],
        vec![Relu, Tanh],
        vec![Sigmoid, Relu],
        vec![Relu, Relu],
        vec![Tanh, Tanh],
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

#[test]
fn cpu_sigmoid_chain_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[6, 8, 5],
            &[Sigmoid],
            4,
            &SgdConfig::new(0.05),
            4,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[6, 8, 5],
            &[Sigmoid],
            4,
            &momentum_config(),
            4,
            loss,
            Cmp::BitExact,
        );
    }
}

#[test]
fn cpu_tanh_chain_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[6, 8, 5],
            &[Tanh],
            4,
            &SgdConfig::new(0.05),
            4,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[7, 9, 6, 4],
            &[Tanh, Tanh],
            5,
            &nesterov_config(),
            4,
            loss,
            Cmp::BitExact,
        );
    }
}

#[test]
fn cpu_mixed_relu_sigmoid_tanh_chain_matches_tape_path_bit_exact() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[5, 7, 6, 4, 3],
            &[Relu, Sigmoid, Tanh],
            4,
            &momentum_config(),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[7, 9, 6, 4],
            &[Sigmoid, Relu],
            5,
            &SgdConfig::new(0.05),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

#[test]
fn cpu_activation_chain_matches_tape_path_batch_one_and_odd_shapes() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare_with_tape_path(
            Device::Cpu,
            &[5, 7, 3],
            &[Sigmoid],
            1,
            &SgdConfig::new(0.05),
            3,
            loss,
            Cmp::BitExact,
        );
        compare_with_tape_path(
            Device::Cpu,
            &[3, 11, 7],
            &[Tanh],
            9,
            &momentum_config(),
            3,
            loss,
            Cmp::BitExact,
        );
    }
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_activation_chain_trains_and_loss_decreases() {
    for hidden in [[Sigmoid], [Tanh]] {
        let (losses, _) = compare_with_tape_path(
            Device::Cpu,
            &[6, 12, 4],
            &hidden,
            8,
            &SgdConfig::new(0.5),
            8,
            Loss::Mse,
            Cmp::BitExact,
        );
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "{hidden:?}: {losses:?}"
        );
    }
}

/// 公開入口 `train_step_resident` は従来どおり Sigmoid／Tanh を拒否する（範囲は広げない）。
/// `build_device_chain_steps` の `None` だけでなく、有効な常駐入力・ターゲットで実際に入口を呼び、
/// `Unsupported` が返ってパラメータが bit 単位で不変であることまで確認する。
#[test]
fn public_entry_still_rejects_sigmoid_and_tanh() {
    for hidden in [Sigmoid, Tanh] {
        let model = build_model(&[4, 6, 3], &[hidden]);
        let tape = crate::tape_for(Device::Cpu).unwrap();
        let mut store = model.init_device_param_store(&tape).unwrap();
        {
            let leaves = store.snapshot_resident_params(&tape.0).unwrap();
            assert!(
                model.build_device_chain_steps(&leaves).is_none(),
                "{hidden:?} must stay unsupported on the public chain entry"
            );
        }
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
            "{hidden:?}: 公開入口は Unsupported で拒否するはず"
        );
        let after: Vec<Vec<u32>> = tape
            .sync_device_param_store_to_host(&store)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        assert_eq!(before, after, "{hidden:?}: 拒否時は params 不変");
    }
}

// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda {
    use super::*;

    /// bit 不一致が実測で出た構成の判定（RTX 3060・sm_86 の実測は決定記録 §10 の #4371 記録）。未実測の構成は
    /// `Cmp::BitExact` を既定とし、実機で不一致を記録した後にだけこちらへ切り替える（#4369 の方針）。
    /// Sigmoid は Tape 側がどのデバイスでもホストの `eval::sigmoid`、CUDA 部品は `expf` で最終桁が異なる。
    const CMP: Cmp = Cmp::BitOrComposite;

    fn run(hidden: &[Activation], dims: &[usize], loss: Loss, config: &SgdConfig, cmp: Cmp) {
        // CUDA コンテキストはプロセス共有のため、`train_step_chain_tests_3251`・#4369 の Adam テストと同じ
        // ロックで直列化する（独自のロックだと別ファイルの CUDA テストと並走する）。
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let (_, stats) =
            compare_with_tape_path(Device::Cuda(0), dims, hidden, 16, config, 4, loss, cmp);
        println!(
            "#4371 cuda {hidden:?} {dims:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_sigmoid_chain_matches_tape_path() {
        for loss in [Loss::Mse, Loss::Ce] {
            run(&[Sigmoid], &[32, 24, 10], loss, &SgdConfig::new(0.05), CMP);
            run(&[Sigmoid], &[32, 24, 10], loss, &momentum_config(), CMP);
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_tanh_chain_matches_tape_path() {
        // MSE は bit 一致が実測で成立した（Tape 側の Tanh も CUDA の `tanhf`・backward は factor を f32 で
        // 確定してから掛ける同じ式）ため `BitExact` で固定する。CE は #4364 で同一デバイス Tape との bit
        // 一致が成立しなかった実測があり、本構成でも不一致が出たため REQ-2 判定にする。
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, CMP)] {
            run(&[Tanh], &[32, 24, 10], loss, &SgdConfig::new(0.05), cmp);
            run(
                &[Tanh, Tanh],
                &[32, 24, 16, 10],
                loss,
                &nesterov_config(),
                cmp,
            );
        }
    }

    /// 同じバッチ・層幅のまま活性化列を切り替える（永続バッファと前活性値のスロットを引き継ぐ）step が、
    /// 各 step で新しく組んだ Tape 参照と判定内で一致する。引き継ぎ経路が古い前活性値を読まないことの
    /// 実機確認。**切替 step の同期回数 0 は未実測**（CUDA 側に同期回数の観測手段が無いため、
    /// 本テストは数値の確認だけで同期の確認はしない）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_switching_activation_sequence_matches_tape_path() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let seqs: Vec<Vec<Activation>> = vec![
            vec![Relu, Relu],
            vec![Sigmoid, Tanh],
            vec![Tanh, Sigmoid],
            vec![Relu, Tanh],
            vec![Sigmoid, Relu],
            vec![Relu, Relu],
            vec![Tanh, Tanh],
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
                "#4371 cuda switching {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
                stats.total, stats.bit_mismatch, stats.max_abs_diff
            );
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_mixed_chain_matches_tape_path() {
        for loss in [Loss::Mse, Loss::Ce] {
            run(
                &[Relu, Sigmoid, Tanh],
                &[32, 24, 20, 16, 10],
                loss,
                &momentum_config(),
                CMP,
            );
        }
    }
}

#[cfg(test)]
mod judge_tests {
    use super::*;

    #[test]
    fn unregistered_metal_keys_and_unknown_machines_stay_bit_exact() {
        // 未実測の機材（M4 Max 等）・名前を取れない機材は、登録済みの構成名でも bit 一致のまま。
        for (key, label) in METAL_REQ2_MEASURED {
            assert_eq!(judge_for_metal_key(key, label), Judge::Req2);
            assert_eq!(
                judge_for_metal_key("metal:Apple M4 Max", label),
                Judge::Bits
            );
            assert_eq!(judge_for_metal_key("metal:unknown", label), Judge::Bits);
        }
        assert_eq!(
            judge_for_metal_key("metal:Apple M4", "no-such-config"),
            Judge::Bits
        );
    }

    #[test]
    fn verdict_never_accepts_non_finite_or_same_nan() {
        let mut t = Req2Tally::default();
        t.add(&[f32::NAN], &[f32::NAN], "nan");
        assert!(verdict(Judge::Req2, &t).is_err());
        // NaN のクラス一致は bit 判定では不一致に数えない（既存の判定どおり）。
        assert!(verdict(Judge::Bits, &t).is_ok());
        let mut t = Req2Tally::default();
        t.add(&[1.0, 2.0], &[1.0, 2.0], "eq");
        assert!(verdict(Judge::Bits, &t).is_ok());
        assert!(verdict(Judge::Req2, &t).is_ok());
        let mut t = Req2Tally::default();
        t.add(&[1.0], &[1.0000001], "one ulp");
        assert!(verdict(Judge::Bits, &t).is_err());
        assert!(verdict(Judge::Req2, &t).is_ok());
        let mut t = Req2Tally::default();
        t.add(&[1.0], &[1.1], "far");
        assert!(verdict(Judge::Req2, &t).is_err());
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    /// Metal の活性化部品（#4522。`activation_forward_device_tracked`／`activation_backward_device_tracked`）の
    /// 実機検証。判定は構成ごとに決める（#4576・所有者決定 2026-11-28）。実測して記録した（機材, 構成）
    /// （[`METAL_REQ2_MEASURED`]。Sigmoid と CE の構成）だけ REQ-2 統一複合判定（`composite_close_f32`。
    /// 全量合格が必須）、それ以外は bit 一致（Tanh・GELU・ReLU は bit 一致のまま）。tolerance・判定式は不変。
    /// 原因は、Tape が macOS の `expf`（正しく丸められない入力が約 0.05% ある）を使い常駐チェーンは正しく
    /// 丸める `exp` を使うこと（Sigmoid）と、Metal の CE 部品の `exp`／`log` がホスト計算と違うこと（CE。#4365）。
    /// 1 回の実行で全構成の集計を出し切ってから合否を決める（[`Verdicts`]）。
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
            "#4371 metal {hidden:?} {dims:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
        v.record(label, &stats);
    }

    fn name(base: &str, loss: Loss) -> String {
        format!("4371:{base}:{}", format!("{loss:?}").to_lowercase())
    }

    fn sigmoid_chain(loss: Loss) {
        let mut v = Verdicts::default();
        run(
            &mut v,
            &name("sigmoid_plain", loss),
            &[Sigmoid],
            &[32, 24, 10],
            loss,
            &SgdConfig::new(0.05),
        );
        run(
            &mut v,
            &name("sigmoid_momentum", loss),
            &[Sigmoid],
            &[32, 24, 10],
            loss,
            &momentum_config(),
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_sigmoid_chain_matches_tape_path_mse() {
        sigmoid_chain(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_sigmoid_chain_matches_tape_path_ce() {
        sigmoid_chain(Loss::Ce);
    }

    fn tanh_chain(loss: Loss) {
        let mut v = Verdicts::default();
        run(
            &mut v,
            &name("tanh_plain", loss),
            &[Tanh],
            &[32, 24, 10],
            loss,
            &SgdConfig::new(0.05),
        );
        run(
            &mut v,
            &name("tanh2_nesterov", loss),
            &[Tanh, Tanh],
            &[32, 24, 16, 10],
            loss,
            &nesterov_config(),
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_tanh_chain_matches_tape_path_mse() {
        tanh_chain(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_tanh_chain_matches_tape_path_ce() {
        tanh_chain(Loss::Ce);
    }

    /// 同じバッチ・層幅のまま活性化列を切り替える step が、各 step で新しく組んだ Tape 参照と一致する
    /// （永続バッファと前活性値のスロットの引き継ぎ経路の実機確認。切替 step の同期回数は未実測）。
    fn switching_sequence(loss: Loss) {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let seqs: Vec<Vec<Activation>> = vec![
            vec![Relu, Relu],
            vec![Sigmoid, Tanh],
            vec![Tanh, Sigmoid],
            vec![Relu, Tanh],
            vec![Sigmoid, Relu],
            vec![Relu, Relu],
            vec![Tanh, Tanh],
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
            "#4371 metal switching {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
        let mut v = Verdicts::default();
        v.record(&name("switching", loss), &stats);
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_switching_activation_sequence_matches_tape_path_mse() {
        switching_sequence(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_switching_activation_sequence_matches_tape_path_ce() {
        switching_sequence(Loss::Ce);
    }

    fn mixed_chain(loss: Loss) {
        let mut v = Verdicts::default();
        run(
            &mut v,
            &name("mixed", loss),
            &[Relu, Sigmoid, Tanh],
            &[32, 24, 20, 16, 10],
            loss,
            &momentum_config(),
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mixed_chain_matches_tape_path_mse() {
        mixed_chain(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mixed_chain_matches_tape_path_ce() {
        mixed_chain(Loss::Ce);
    }
}
