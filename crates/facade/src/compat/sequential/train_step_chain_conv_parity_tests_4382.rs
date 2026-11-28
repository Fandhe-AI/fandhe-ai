//! イシュー #4382: 常駐チェーンの Conv2d（forward・backward〈dX・dW・db〉・SGD 更新）を、**同一デバイス上の
//! 独立した参照経路（Tape）**と網羅的に比べる facade 側テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md`
//! §10・§13・§17 の #4382 の節。承認記録〈#4361 の所有者承認〉の判断 2・3）。
//!
//! # 役割と範囲
//! - #4380（forward）・#4381（backward・SGD 更新）は代表構成だけを CPU で bit 比較した。本ファイルは
//!   その残りを埋める: depthwise・中間 groups・1x1・非対称 kernel・stride > kernel・padding ≥ kernel − 1・
//!   非対称 padding・層ごとの bias 混在・ReLU 全遮断・N の大きい構成・相殺列・非正方入力・特殊値
//!   （NaN・±inf・±0・非正規化数）。
//! - 入口は #4381 と同じ（学習は `train_step_device_chain_nodes_with_loss`）。forward の入口呼び出しは #4380 のファイルの
//!   `chain_forward` に置く（`api_surface` の許可リストを変えないため）。
//!   学習の比較は #4381 の `compare_on` を共有し、forward の比較だけ本ファイルに置く。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves` → Tape の `Var::conv2d`・`relu`・`mse_loss` →
//! `backward_device_param_store` → `step_device_param_store`。比較先は同一デバイスの Tape に限り、別の
//! oracle や新しい tolerance は置かない。
//!
//! # 判定（承認記録 判断 2）
//! CPU はすべて `Cmp::BitExact`（NaN のみクラス一致）。**bit 不一致が出ても `BitOrComposite` へ切り替えない**
//! （止めて所有者へ戻す）。tolerance・REQ-2 の判定式・baseline は変えない。
//!
//! # 空振り防止
//! `check` は NaN 同士を一致とみなすため、特殊値のケースは `Stats::finite`（両側とも有限だった要素数）の
//! 下限を assert する。比較そのものの感度は `*_is_sensitive_*` で確かめる。
//!
//! # GPU（`#[ignore]`）
//! CUDA の Conv2d forward（#4502）と Metal の Conv2d forward（#4513）・backward（dW・db・dX。#4514）は実装済みで、
//! **forward の同一デバイス比較**（`cuda_conv_chain_forward_matches_tape_bitwise`・
//! `metal_conv_chain_forward_matches_tape_bitwise`）と、**Metal の学習の同一デバイス比較**
//! （`metal_conv_chain_training_matches_tape_bitwise`）を CPU と同じケース表で行う（実機・`#[ignore]`）。
//! **Metal 実機での実行結果はまだない**（#4520 で測る）。CUDA の backward・SGD 更新（#4503）は未実装
//! （既定の `Unsupported`）なので、CUDA の学習の比較はまだ成立せず、書き込み前の `Unsupported` と
//! パラメータの bit 不変だけを確かめる。ROCm の Conv2d 常駐部品は未実装。部品を実装したら、対応するテストを
//! Tape 参照との比較へ置き換える。bit 不一致が出た構成を `BitOrComposite` へ切り替えるかどうかは、実機で測った
//! うえで所有者（CUDA は #4509）が判断し、本ファイルでは切り替えない。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（#4381 と同じ理由）。

use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_tensor_core::Device;

use super::resident_conv_forward_tests_4380::chain_forward;
use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_conv_tests_4381::{
    ConvCase, Spec, compare_on, init_params, out_shape_of, spec, tensor,
};

/// 1 ケースぶんの入力一式（所有版の `ConvCase`）。
struct Owned {
    x: Tensor<f32>,
    y: Tensor<f32>,
    params: Vec<Tensor<f32>>,
    specs: Vec<Spec>,
}

impl Owned {
    /// seed から x・初期パラメータを作り、y は Tape で求めた出力形状に合わせて作る。
    fn build(input_shape: &[usize], specs: Vec<Spec>) -> Self {
        let params = init_params(input_shape[1], &specs);
        let x = tensor(1, input_shape);
        let y = tensor(9, &out_shape_of(Device::Cpu, &x, &params, &specs));
        Self {
            x,
            y,
            params,
            specs,
        }
    }

    fn case(&self) -> ConvCase<'_> {
        ConvCase {
            x: &self.x,
            y: &self.y,
            params: &self.params,
            specs: &self.specs,
        }
    }

    /// 学習（forward・勾配・更新）を SGD・momentum・nesterov で比べる。`steps` 回。集計は全 optimizer の合算。
    fn train_all(&self, steps: usize) -> Stats {
        self.train_all_on(Device::Cpu, steps)
    }

    /// [`Self::train_all`] の対象デバイス指定版（Metal の同一デバイス比較〈#4514〉が使う）。
    fn train_all_on(&self, device: Device, steps: usize) -> Stats {
        let mut total = Stats::default();
        for opt in [SgdConfig::new(0.05), momentum_config(), nesterov_config()] {
            let (_, s) = compare_on(device, &self.case(), opt, steps, Cmp::BitExact);
            total.total += s.total;
            total.finite += s.finite;
        }
        total
    }

    /// forward（loss・logits）を bit で比べる。
    fn forward(&self) -> Stats {
        forward_on(
            Device::Cpu,
            &self.x,
            &self.x,
            &self.y,
            &self.params,
            &self.specs,
        )
    }
}

fn set_at(t: &mut Tensor<f32>, idx: usize, v: f32) {
    let mut data = t.contiguous().as_slice().unwrap().to_vec();
    data[idx] = v;
    *t = Tensor::new(data, t.shape()).unwrap();
}

fn fill(t: &mut Tensor<f32>, f: impl Fn(usize) -> f32) {
    let n: usize = t.shape().iter().product();
    *t = Tensor::new((0..n).map(f).collect(), t.shape()).unwrap();
}

/// 常駐チェーン（`chain_forward`）と Tape 参照の loss・logits を bit で比べる。
/// `x_chain` と `x_ref` を分けているのは感度確認のためで、通常は同じ入力を渡す。
fn forward_on(
    device: Device,
    x_chain: &Tensor<f32>,
    x_ref: &Tensor<f32>,
    y: &Tensor<f32>,
    params: &[Tensor<f32>],
    specs: &[Spec],
) -> Stats {
    let tape = crate::tape_for(device).expect("device");
    // Tape 参照。
    let leaves: Vec<_> = params.iter().map(|p| tape.0.var(p)).collect();
    let mut cur = tape.0.var_no_grad(x_ref);
    let mut li = 0;
    for s in specs {
        let b = s.bias.then(|| &leaves[li + 1]);
        cur = cur
            .conv2d(&leaves[li], b, s.stride, s.pad, s.dil, s.groups)
            .expect("Tape の Conv2d");
        if s.relu {
            cur = cur.relu();
        }
        li += 1 + usize::from(s.bias);
    }
    let logits_ref = cur.value().clone();
    let loss_ref = cur
        .mse_loss(&tape.0.var_no_grad(y))
        .expect("Tape の MSE")
        .value()
        .clone();

    // 常駐チェーン（内部入口の呼び出しは承認済みの #4380 のファイルに置く。api_surface の許可リスト参照）。
    let (loss, logits) = chain_forward(device, x_chain, y, params, specs).unwrap();
    assert_eq!(logits.shape(), logits_ref.shape());
    let mut stats = Stats::default();
    check(
        &bits(&logits),
        &bits(&logits_ref),
        "forward logits",
        Cmp::BitExact,
        &mut stats,
    );
    check(
        &[loss.to_bits()],
        &bits(&loss_ref),
        "forward loss",
        Cmp::BitExact,
        &mut stats,
    );
    stats
}

/// 変種ごとのケース表（名前・入力）。形状は小さく、各ケースは数十 ms 以内。
fn variant_cases() -> Vec<(&'static str, Owned)> {
    let dw = Spec {
        groups: 4,
        pad: [1, 1],
        ..spec(4, 3, true, true)
    };
    let mid_groups = Spec {
        groups: 3,
        ..spec(6, 2, true, true)
    };
    let strided_k2 = Spec {
        stride: [3, 3],
        ..spec(2, 2, false, true)
    };
    let big_pad0 = Spec {
        pad: [2, 2],
        ..spec(3, 2, true, true)
    };
    let big_pad1 = Spec {
        pad: [3, 2],
        ..spec(2, 3, false, true)
    };
    let asym_pad0 = Spec {
        pad: [0, 2],
        ..spec(3, 3, true, true)
    };
    let asym_pad1 = Spec {
        pad: [2, 0],
        stride: [2, 1],
        ..spec(2, 3, false, true)
    };
    let grouped_strided_dil = Spec {
        cout: 4,
        k: [3, 2],
        stride: [2, 1],
        pad: [1, 0],
        dil: [2, 1],
        groups: 2,
        relu: true,
        bias: true,
    };
    let kernel_1x3 = Spec {
        k: [1, 3],
        ..spec(3, 3, true, true)
    };
    let kernel_3x1 = Spec {
        k: [3, 1],
        ..spec(2, 3, false, true)
    };

    let mut blocked_mid = Owned::build(
        &[3, 2, 6, 6],
        vec![spec(3, 3, true, true), spec(2, 3, false, true)],
    );
    // 層 0 の bias を大きな負値にして前活性をすべて負にする（ReLU が全遮断。dW0・db0 が 0 勾配になる）。
    fill(&mut blocked_mid.params[1], |_| -100.0);
    let mut blocked_last = Owned::build(&[2, 2, 6, 6], vec![spec(3, 3, true, true)]);
    fill(&mut blocked_last.params[1], |_| -100.0);

    // 相殺列（2^24 と 1 と -2^24）を x・y に置き、dW の N 軸縮約と db の行縮約の f64 契約を効かせる。
    let mut cancel = Owned::build(&[4, 2, 6, 6], vec![spec(3, 3, false, true)]);
    let pattern = [16_777_216.0f32, 1.0, -16_777_216.0, 3.0, -1.0, 16_777_216.0];
    fill(&mut cancel.x, |i| pattern[i % pattern.len()]);
    fill(&mut cancel.y, |i| pattern[(i + 2) % pattern.len()]);

    vec![
        (
            "depthwise（先頭以外の層）",
            Owned::build(
                &[2, 2, 7, 6],
                vec![spec(4, 3, true, true), dw, spec(3, 1, false, true)],
            ),
        ),
        (
            "中間 groups（Cout_g = 2）",
            Owned::build(
                &[2, 4, 6, 6],
                vec![spec(6, 3, true, true), mid_groups, spec(3, 1, false, true)],
            ),
        ),
        (
            "1x1 単独",
            Owned::build(&[3, 3, 5, 5], vec![spec(4, 1, false, true)]),
        ),
        (
            "1x1 + 3x3",
            Owned::build(
                &[2, 3, 6, 5],
                vec![spec(4, 1, true, true), spec(3, 3, false, true)],
            ),
        ),
        (
            "非対称 kernel [1,3]・[3,1]",
            Owned::build(&[2, 2, 7, 8], vec![kernel_1x3, kernel_3x1]),
        ),
        (
            "stride > kernel（dX に 0 の領域）",
            Owned::build(&[2, 2, 12, 11], vec![spec(3, 3, true, true), strided_k2]),
        ),
        (
            "padding ≥ kernel − 1（出力が入力より大きい）",
            Owned::build(&[2, 2, 4, 5], vec![big_pad0, big_pad1]),
        ),
        (
            "非対称 padding",
            Owned::build(&[3, 2, 7, 6], vec![asym_pad0, asym_pad1]),
        ),
        (
            "先頭以外の groups + stride + dilation",
            Owned::build(
                &[2, 2, 11, 9],
                vec![
                    Spec {
                        pad: [1, 1],
                        ..spec(4, 3, true, true)
                    },
                    grouped_strided_dil,
                ],
            ),
        ),
        (
            "bias の有無が混在する 3 層（あり・なし・あり）",
            Owned::build(
                &[2, 2, 8, 8],
                vec![
                    spec(3, 3, true, true),
                    spec(3, 3, true, false),
                    spec(2, 2, false, true),
                ],
            ),
        ),
        ("ReLU が中間層で全遮断", blocked_mid),
        ("ReLU が最終層で全遮断", blocked_last),
        (
            "N = 7",
            Owned::build(
                &[7, 2, 6, 6],
                vec![spec(3, 3, true, true), spec(2, 2, false, true)],
            ),
        ),
        ("相殺列（dW の N 軸・db の行縮約）", cancel),
        (
            "非正方・奇数サイズ・N = 1",
            Owned::build(
                &[1, 3, 7, 5],
                vec![spec(2, 3, true, true), spec(2, 2, false, true)],
            ),
        ),
        (
            "N = 1・最終出力 1x1（3x3 → 1x1 の 2 層で空間 1x1）",
            Owned::build(
                &[1, 1, 3, 3],
                vec![spec(2, 3, true, true), spec(2, 1, false, true)],
            ),
        ),
    ]
}

/// 変種ごとの forward（loss・logits）が Tape と bit 一致する。
#[test]
fn cpu_variant_forward_matches_tape_bitwise() {
    for (name, case) in variant_cases() {
        let s = case.forward();
        assert!(s.total > 0, "{name}");
        println!(
            "#4382 forward {name}: total={} finite={}",
            s.total, s.finite
        );
    }
}

/// 変種ごとの学習（step ごとの loss・勾配・全パラメータ）が Tape 参照と bit 一致する。
#[test]
fn cpu_variant_training_matches_tape_bitwise() {
    for (name, case) in variant_cases() {
        let s = case.train_all(3);
        assert!(s.total > 0, "{name}");
        // 相殺列と全遮断以外は有限値が主体のはず（比較が NaN 同士の一致で空振りしていないことの確認）。
        assert!(s.finite * 2 >= s.total, "{name}: {s:?}");
        println!("#4382 train {name}: total={} finite={}", s.total, s.finite);
    }
}

// ---- 特殊値 ----

/// ±0・非正規化数だけを入れたケース（すべて有限なので、全量が有限のまま bit 一致する）。
#[test]
fn cpu_signed_zero_and_denormal_inputs_match_tape_bitwise() {
    let denorm = f32::from_bits(1);
    let mut case = Owned::build(
        &[2, 2, 6, 5],
        vec![spec(3, 3, true, true), spec(2, 2, false, true)],
    );
    set_at(&mut case.x, 0, -0.0);
    set_at(&mut case.x, 1, 0.0);
    set_at(&mut case.x, 2, denorm);
    set_at(&mut case.x, 3, -denorm);
    set_at(&mut case.params[0], 0, denorm);
    set_at(&mut case.params[0], 1, -0.0);
    set_at(&mut case.params[1], 0, -0.0);
    set_at(&mut case.y, 0, -0.0);
    set_at(&mut case.y, 1, denorm);
    let f = case.forward();
    assert_eq!(f.finite, f.total, "forward は全量が有限: {f:?}");
    let t = case.train_all(1);
    assert_eq!(t.finite, t.total, "学習は全量が有限: {t:?}");
}

/// NaN を x の 1 画素に置く: forward は NaN の窓の外で logits が有限のまま残る。
#[test]
fn cpu_nan_in_input_forward_matches_tape_bitwise() {
    let mut case = Owned::build(&[1, 1, 9, 9], vec![spec(2, 3, false, true)]);
    set_at(&mut case.x, 4 * 9 + 4, f32::NAN);
    let f = case.forward();
    // logits 2 ch × 49 画素のうち NaN の窓は 9 画素 × 2 ch。loss は NaN。
    assert!(f.finite >= 2 * (49 - 9), "{f:?}");
}

/// NaN を y の 1 要素（チャンネル 0）に置く単層の学習: dW・db・更新後の weight は他チャンネルが有限のまま残る。
#[test]
fn cpu_nan_in_target_training_matches_tape_bitwise() {
    let mut case = Owned::build(&[2, 2, 6, 6], vec![spec(3, 3, false, true)]);
    set_at(&mut case.y, 0, f32::NAN);
    let t = case.train_all(1);
    assert!(t.finite > 0 && t.finite * 2 >= t.total, "{t:?}");
}

/// +inf を x の 1 画素に置く: forward は inf の窓の外で logits が有限のまま残る。
#[test]
fn cpu_infinity_in_input_forward_matches_tape_bitwise() {
    let mut case = Owned::build(&[1, 1, 9, 9], vec![spec(2, 3, false, true)]);
    set_at(&mut case.x, 4 * 9 + 4, f32::INFINITY);
    set_at(&mut case.x, 0, f32::NEG_INFINITY);
    let f = case.forward();
    // logits 2 ch × 49 画素のうち、±inf の窓は高々 (9 + 1) 画素 × 2 ch。
    assert!(f.finite >= 2 * (49 - 10), "{f:?}");
}

/// ±inf を y の 1 要素（チャンネル 0）に置く単層の学習: 他チャンネルの dW・db・weight が有限のまま残る。
#[test]
fn cpu_infinity_in_target_training_matches_tape_bitwise() {
    for v in [f32::INFINITY, f32::NEG_INFINITY] {
        let mut case = Owned::build(&[2, 2, 6, 6], vec![spec(3, 3, false, true)]);
        set_at(&mut case.y, 0, v);
        let t = case.train_all(1);
        assert!(t.finite > 0 && t.finite * 2 >= t.total, "{t:?}");
    }
}

// ---- 感度確認（比較が空振りしていないこと） ----

/// forward の入力を 1 要素だけ変えると不一致で落ちる（1 ulp の変化は丸めに吸収されうるので 1.0 を足す）。
#[test]
#[should_panic(expected = "bit mismatch")]
fn cpu_forward_comparison_is_sensitive_to_a_single_element_change() {
    let case = Owned::build(&[2, 2, 6, 6], vec![spec(3, 3, true, true)]);
    let mut x_chain = case.x.clone();
    let v = case.x.contiguous().as_slice().unwrap()[5];
    set_at(&mut x_chain, 5, v + 1.0);
    forward_on(
        Device::Cpu,
        &x_chain,
        &case.x,
        &case.y,
        &case.params,
        &case.specs,
    );
}

/// `check` 自体が +0 と −0 を区別し、NaN 同士は一致とみなす（前提の固定）。
#[test]
fn check_distinguishes_signed_zero_but_not_nan_payload() {
    let mut s = Stats::default();
    check(
        &[f32::NAN.to_bits()],
        &[f32::NAN.to_bits() | 1],
        "nan",
        Cmp::BitExact,
        &mut s,
    );
    assert_eq!((s.total, s.finite), (1, 0));
    let r = std::panic::catch_unwind(|| {
        let mut s = Stats::default();
        check(
            &[0.0f32.to_bits()],
            &[(-0.0f32).to_bits()],
            "zero",
            Cmp::BitExact,
            &mut s,
        );
    });
    assert!(r.is_err());
}

// ---- GPU（`#[ignore]`・実機）。Metal は forward・学習を Tape と比べ、CUDA は forward を Tape と比べて backward が未実装の学習は拒否だけを確かめる ----

/// CUDA の学習チェーンが `Unsupported`（Conv2d backward〈#4503〉が未実装）で止まり、パラメータが bit 単位で不変であることを
/// 確かめる。forward は #4502 で実装済みなので、forward の評価は成功することを要求する。想定外の結果（`Ok` を含む）は
/// 失敗にする（スキップ・合格にはしない）。backward を実装したら、このテストを Tape 参照との比較へ置き換える
/// （Metal は #4513・#4514 で置き換え済み）。
/// ROCm は `memory_ops()` が `None` で `DeviceParamStore` を作れないため対象外。
#[cfg(unix)]
fn gpu_conv_chain_rejects_before_writing(device: Device) {
    use fandhe_ai_autodiff::optim::resident_train_chain::ResidentChainLoss;
    use fandhe_ai_tensor_core::Conv2dParams;
    let case = Owned::build(
        &[2, 2, 6, 6],
        vec![spec(3, 3, true, true), spec(2, 2, false, true)],
    );
    let tape = crate::tape_for(device).expect("実機が必要");
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store, &case.x).unwrap();
    let y_res = tape.upload_resident(&store, &case.y).unwrap().0;
    let before: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let cps: Vec<Conv2dParams> = case
        .specs
        .iter()
        .map(|s| Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap())
        .collect();
    let mut nodes = Vec::new();
    let mut li = 0;
    for (s, cp) in case.specs.iter().zip(&cps) {
        nodes.push(
            fandhe_ai_autodiff::optim::resident_train_chain::ResidentChainNode::Conv2d {
                weight: &leaves[li],
                bias: s.bias.then(|| &leaves[li + 1]),
                params: cp,
                act: if s.relu {
                    Activation::Relu
                } else {
                    Activation::None
                },
            },
        );
        li += 1 + usize::from(s.bias);
    }
    let train =
        fandhe_ai_autodiff::optim::resident_train_chain::train_step_device_chain_nodes_with_loss(
            &mut store,
            &tape.0,
            &x_res.0,
            &y_res,
            &nodes,
            &SgdConfig::new(0.05),
            ResidentChainLoss::Mse,
        );
    assert!(
        matches!(train, Err(BackendError::Unsupported(_))),
        "GPU の Conv2d backward（CUDA は #4503）は未実装なので Unsupported のはず: {train:?}"
    );
    // forward は train 側と同じ store・leaves で評価する（別 store では不変性の検証にならない）。
    // 内部入口の参照は許可済みの #4380 ファイルのヘルパーへ閉じる。
    let eval = super::resident_conv_forward_tests_4380::chain_forward_with_leaves(
        &store,
        &tape.0,
        &x_res.0,
        &y_res,
        &leaves,
        &case.specs,
    );
    assert!(
        eval.is_ok(),
        "forward は実装済み（#4502）なので成功するはず: {eval:?}"
    );
    drop(nodes);
    drop(leaves);
    let after: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    assert_eq!(before, after, "拒否時は params 不変");
}

#[cfg(unix)]
mod cuda {
    use super::*;

    /// CUDA の Conv2d forward（#4502）が、同一デバイスの Tape 参照（層ごとの `Var::conv2d`・`relu`）と
    /// bit 一致する（NaN のみクラス一致。`forward_on`）。代表構成と変種表（depthwise・中間 groups・1x1・
    /// 非対称 kernel・stride > kernel・特殊値ほか）を回し、bias あり・なし／ReLU あり・なしを含む。
    /// **未検証**: 実機（GB10・RTX 3060）で実行した結果はまだない（#4509）。bit 不一致が出ても本テストでは
    /// `BitOrComposite` へ切り替えず、実機で測って所有者へ戻す。学習は backward〈#4503〉が未実装なので
    /// `Unsupported` で止まり、パラメータは bit 不変であることだけを確かめる。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_conv_chain_forward_matches_tape_bitwise() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let dev = Device::Cuda(0);
        let rep = Owned::build(
            &[2, 2, 6, 6],
            vec![spec(3, 3, true, true), spec(2, 2, false, true)],
        );
        let s = forward_on(dev, &rep.x, &rep.x, &rep.y, &rep.params, &rep.specs);
        assert!(s.finite > 0, "代表構成は有限値を含むはず: {s:?}");
        for (name, case) in variant_cases() {
            let s = forward_on(dev, &case.x, &case.x, &case.y, &case.params, &case.specs);
            assert!(s.total > 0, "{name}");
            println!(
                "#4502 cuda forward {name}: total={} finite={}",
                s.total, s.finite
            );
        }
        gpu_conv_chain_rejects_before_writing(dev);
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    /// Metal の Conv2d forward（#4513）が、同一デバイスの Tape 参照（層ごとの `Var::conv2d`・`relu`）と
    /// bit 一致する（NaN のみクラス一致。`forward_on`）。代表構成と変種表（depthwise・中間 groups・1x1・
    /// 非対称 kernel・stride > kernel・特殊値ほか）を回し、bias あり・なし／ReLU あり・なしを含む。
    /// **未検証**: Metal 実機で実行した結果はまだない。bit 不一致が出ても本テストでは `BitOrComposite` へ
    /// 切り替えず、実機で測って所有者へ戻す。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_conv_chain_forward_matches_tape_bitwise() {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let dev = Device::Metal;
        let rep = Owned::build(
            &[2, 2, 6, 6],
            vec![spec(3, 3, true, true), spec(2, 2, false, true)],
        );
        let s = forward_on(dev, &rep.x, &rep.x, &rep.y, &rep.params, &rep.specs);
        assert!(s.finite > 0, "代表構成は有限値を含むはず: {s:?}");
        for (name, case) in variant_cases() {
            let s = forward_on(dev, &case.x, &case.x, &case.y, &case.params, &case.specs);
            assert!(s.total > 0, "{name}");
            println!(
                "#4513 metal forward {name}: total={} finite={}",
                s.total, s.finite
            );
        }
    }

    /// Metal の Conv2d 学習（forward・dW・db・dX・SGD 更新。#4514）が、同一デバイスの Tape 参照
    /// （層ごとの `Var::conv2d`・`relu`・`mse_loss` → `backward_device_param_store` → `step_device_param_store`）と
    /// step ごとの loss・勾配・全パラメータで bit 一致する（NaN のみクラス一致。`compare_on`）。
    /// 代表構成と変種表を SGD・momentum・nesterov で回し、第 1 層（dX なし）・2 層目以降（dX あり）の両方を通す。
    /// **未検証**: Metal 実機で実行した結果はまだない（#4520 で測る）。bit 不一致が出ても本テストでは
    /// `BitOrComposite` へ切り替えず、実機で測って所有者へ戻す。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_conv_chain_training_matches_tape_bitwise() {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let dev = Device::Metal;
        let rep = Owned::build(
            &[2, 2, 6, 6],
            vec![spec(3, 3, true, true), spec(2, 2, false, true)],
        );
        let s = rep.train_all_on(dev, 3);
        assert!(s.finite > 0, "代表構成は有限値を含むはず: {s:?}");
        for (name, case) in variant_cases() {
            let s = case.train_all_on(dev, 2);
            assert!(s.total > 0, "{name}");
            println!(
                "#4514 metal train {name}: total={} finite={}",
                s.total, s.finite
            );
        }
    }
}
