//! イシュー #4659: Adam・AdamW の拒否理由が、空の名前や内部用語（「結線計画」「更新段」）を出さず、
//! モデルが何を含んでも optimizer の行を 1 件にまとめることのテスト。
//!
//! 拒否する構成の集合は変えない。判定不変は、旧式 `adam && (mha || (non_dense && !node_chain_adam))` を
//! 手で展開した期待表を直書きして固定する（新しいヘルパーで期待値を作らない）。

use super::fit_on_loop_tests_4376::rng_lock;
use super::fit_on_seq_layers_tests_4495::fdata;
use super::*;
use crate::compat::sequential::fit_on_precheck::{
    DeviceFitCaps, FitOnInputShapes, device_fit_caps, metal_fit_caps,
};
use crate::optim::{AdamConfig, AdamWConfig, SgdConfig};

const D: usize = 4;

fn compile(mut m: Sequential, opt: Optimizer, loss: Loss) -> Sequential {
    m.compile(opt, loss).expect("compile");
    m
}

fn run_check(m: &Sequential, caps: DeviceFitCaps, train_x: &[usize]) -> Result<(), BackendError> {
    let compiled = m.compiled.as_ref().expect("compile 済み");
    m.fit_on_static_check(
        caps,
        "fit_on",
        &FitConfig::new(1, 4),
        compiled,
        &[],
        FitOnInputShapes {
            train_x,
            validation_x: None,
        },
        false,
    )
    .map(|_| ())
}

/// 報告の本文行（先頭の字下げと番号を外したもの）。
fn body_lines(msg: &str) -> Vec<String> {
    msg.lines()
        .filter_map(|l| {
            let t = l.trim_start();
            let (n, rest) = t.split_once(". ")?;
            n.chars()
                .all(|c| c.is_ascii_digit())
                .then(|| rest.to_string())
        })
        .collect()
}

fn optimizer_lines(msg: &str) -> Vec<String> {
    body_lines(msg)
        .into_iter()
        .filter(|l| l.contains("Adam・AdamW は"))
        .collect()
}

fn header_count(m: &str) -> usize {
    m.split("未対応の構成が ")
        .nth(1)
        .and_then(|a| a.split(' ').next())
        .and_then(|n| n.parse().ok())
        .expect("件数")
}

fn cnn() -> Sequential {
    Sequential::new()
        .add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 21)
        .unwrap()
        .add_relu()
        .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
        .unwrap()
        .add_flatten(1, 3)
        .add_linear(8, 3, 23)
        .unwrap()
}

fn mha() -> Sequential {
    Sequential::new()
        .add_multihead_attention(D, 2, 31)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 32)
        .unwrap()
}

fn tel() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 41)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 42)
        .unwrap()
}

fn emb_mha() -> Sequential {
    Sequential::new()
        .add_embedding(9, D, None, 51)
        .unwrap()
        .add_multihead_attention(D, 2, 52)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 53)
        .unwrap()
}

fn emb_ln() -> Sequential {
    Sequential::new()
        .add_embedding(9, D, None, 61)
        .unwrap()
        .add_layer_norm(D, 1e-5)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 62)
        .unwrap()
}

/// 計画が作れない構成（MHA の後ろに未対応の活性化）。
fn no_plan() -> Sequential {
    Sequential::new()
        .add_multihead_attention(D, 2, 71)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 72)
        .unwrap()
        .add_silu()
}

fn dense() -> Sequential {
    Sequential::new()
        .add_linear(D, D, 81)
        .unwrap()
        .add_relu()
        .add_linear(D, 3, 82)
        .unwrap()
}

fn adam() -> Optimizer {
    Optimizer::Adam(AdamConfig::default())
}

fn assert_clean_single(msg: &str) {
    assert!(!msg.contains("結線計画"), "{msg}");
    assert!(!msg.contains("更新段"), "{msg}");
    for l in body_lines(msg) {
        assert!(!l.contains("  "), "連続した空白: {l}");
        assert!(!l.contains("（ "), "{l}");
    }
    let opt = optimizer_lines(msg);
    assert_eq!(opt.len(), 1, "{msg}");
    assert!(
        opt[0].contains("SGD") && opt[0].contains("CPU の `fit`"),
        "{msg}"
    );
    assert_eq!(header_count(msg), body_lines(msg).len(), "{msg}");
}

fn msg_of(m: &Sequential, caps: DeviceFitCaps, x: &[usize]) -> String {
    match run_check(m, caps, x) {
        Err(BackendError::Unsupported(s)) => s,
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

#[test]
fn cnn_adam_on_cuda_and_metal_names_kinds_without_internal_words() {
    for caps in [device_fit_caps(Device::Cuda(0)), metal_fit_caps()] {
        let m = compile(cnn(), adam(), Loss::Mse);
        let msg = msg_of(&m, caps, &[8, 1, 6, 6]);
        assert_clean_single(&msg);
        assert!(msg.contains("CNN（Conv2d・MaxPool2d）"), "{msg}");
    }
}

#[test]
fn mha_and_tel_adam_are_one_line_on_cuda_and_cpu() {
    for (m, kind) in [(mha(), "MultiheadAttention"), (tel(), "TransformerEncoder")] {
        let m = compile(m, adam(), Loss::Mse);
        for caps in [
            device_fit_caps(Device::Cuda(0)),
            device_fit_caps(Device::Cpu),
        ] {
            let msg = msg_of(&m, caps, &[8, 3, D]);
            assert_clean_single(&msg);
            assert!(optimizer_lines(&msg)[0].contains(kind), "{msg}");
        }
    }
}

#[test]
fn cpu_lists_only_mha_kinds_even_with_embedding() {
    let m = compile(emb_mha(), adam(), Loss::Mse);
    let msg = msg_of(&m, device_fit_caps(Device::Cpu), &[8, 3]);
    assert_clean_single(&msg);
    let l = &optimizer_lines(&msg)[0];
    assert!(
        l.contains("MultiheadAttention") && !l.contains("Embedding"),
        "{l}"
    );
}

#[test]
fn no_plan_adam_is_one_line_too() {
    let m = compile(no_plan(), adam(), Loss::Mse);
    let msg = msg_of(&m, device_fit_caps(Device::Cuda(0)), &[8, 3, D]);
    assert_clean_single(&msg);
    assert!(
        optimizer_lines(&msg)[0].contains("MultiheadAttention"),
        "{msg}"
    );
}

/// 期待表: 旧式を手で展開した「optimizer の行が出るか」。各行は [CPU, CUDA, Metal, ROCm]（Adam・AdamW 共通）。
#[test]
fn rejection_set_is_unchanged() {
    type Build = fn() -> Sequential;
    let cases: [(&str, Build, &[usize], [bool; 4]); 6] = [
        ("dense", dense, &[8, D], [false, false, false, false]),
        ("cnn", cnn, &[8, 1, 6, 6], [false, true, true, true]),
        ("emb_ln", emb_ln, &[8, 3], [false, true, true, true]),
        ("mha", mha, &[8, 3, D], [true, true, true, true]),
        ("tel", tel, &[8, 3, D], [true, true, true, true]),
        ("no_plan", no_plan, &[8, 3, D], [true, true, true, true]),
    ];
    let devices = [
        device_fit_caps(Device::Cpu),
        device_fit_caps(Device::Cuda(0)),
        metal_fit_caps(),
        device_fit_caps(Device::Rocm(0)),
    ];
    let opts: [(&str, Optimizer, bool); 3] = [
        ("Adam", adam(), true),
        ("AdamW", Optimizer::AdamW(AdamWConfig::default()), true),
        ("Sgd", Optimizer::Sgd(SgdConfig::new(0.05)), false),
    ];
    for (name, build, x, want) in cases {
        for (oname, opt, is_adam) in &opts {
            for (i, caps) in devices.iter().enumerate() {
                let m = compile(build(), *opt, Loss::Mse);
                let got = match run_check(&m, *caps, x) {
                    Err(BackendError::Unsupported(s)) => optimizer_lines(&s).len(),
                    _ => 0,
                };
                let expect = usize::from(*is_adam && want[i]);
                assert_eq!(got, expect, "{name} x {oname} x device#{i}");
            }
        }
    }
}

/// 文面の「CPU の `fit` では使える」の根拠: MHA 列 + Adam はホストの `fit` で通る。
#[test]
fn host_fit_accepts_mha_with_adam() {
    let _g = rng_lock();
    let mut m = mha();
    m.compile(adam(), Loss::Mse).unwrap();
    let x = fdata(&[8, 3, D], 0.1);
    let y = fdata(&[8, 3], 0.2);
    let h = m
        .fit(&x, &y, FitConfig::new(2, 4).shuffle(false))
        .expect("fit");
    assert!(h.loss.iter().all(|l| l.is_finite()), "{:?}", h.loss);
}
