//! イシュー #4660: `fit_on` の静的事前検査（E1）が返す理由文のうち、MHA を含むモデルの CrossEntropy と
//! 層をデバイスが受けないときの文を、矛盾せずガイド（`site/guides/gpu-training.md`「対応範囲」）の言葉で
//! 書くことのテスト。
//!
//! 拒否する構成の集合は変えない。判定不変は期待値を直書きした表で固定する（新しいヘルパーで期待値を作らない）。
//! どのテストも能力表を直接渡すので、実機なしの Linux CI で走る。

use super::*;
use crate::compat::sequential::fit_on_precheck::{
    DeviceFitCaps, FitOnInputShapes, device_fit_caps, layer_device_support, metal_fit_caps,
};
use crate::optim::SgdConfig;

const D: usize = 4;

fn compile(mut m: Sequential, loss: Loss) -> Sequential {
    m.compile(Optimizer::Sgd(SgdConfig::new(0.1)), loss)
        .expect("compile");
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

/// 報告全体と、`needle` を含む本文行を返す。
fn lines_with(
    m: &Sequential,
    caps: DeviceFitCaps,
    x: &[usize],
    needle: &str,
) -> (String, Vec<String>) {
    let msg = match run_check(m, caps, x) {
        Err(BackendError::Unsupported(s)) => s,
        other => panic!("Unsupported を期待: {other:?}"),
    };
    let ls = body_lines(&msg)
        .into_iter()
        .filter(|l| l.contains(needle))
        .collect();
    (msg, ls)
}

fn all_caps() -> Vec<DeviceFitCaps> {
    vec![
        device_fit_caps(Device::Cuda(0)),
        metal_fit_caps(),
        device_fit_caps(Device::Cpu),
    ]
}

fn mha() -> Sequential {
    Sequential::new()
        .add_multihead_attention(D, 2, 31)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 32)
        .unwrap()
}

fn mha_only() -> Sequential {
    Sequential::new().add_multihead_attention(D, 2, 33).unwrap()
}

fn tel() -> Sequential {
    Sequential::new()
        .add_transformer_encoder(D, 2, 8, 41)
        .unwrap()
        .add_flatten(1, 2)
        .add_linear(D * 3, 3, 42)
        .unwrap()
}

fn mha_mean() -> Sequential {
    Sequential::new()
        .add_multihead_attention(D, 2, 43)
        .unwrap()
        .add_mean(1, false)
        .unwrap()
        .add_linear(D, 3, 44)
        .unwrap()
}

fn ln_only() -> Sequential {
    Sequential::new().add_layer_norm(D, 1e-5).unwrap()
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

/// 計画が作れない構成（MHA の後ろに未対応の活性化）。
fn no_plan() -> Sequential {
    mha().add_silu()
}

#[test]
fn mha_cross_entropy_leads_with_the_real_reason() {
    for caps in all_caps() {
        let m = compile(mha(), Loss::CrossEntropy);
        let (msg, ls) = lines_with(&m, caps, &[8, 3, D], "CrossEntropy");
        assert_eq!(ls.len(), 1, "{msg}");
        let l = &ls[0];
        assert!(l.contains("MultiheadAttention"), "{l}");
        assert!(!l.contains("このモデルの出力 shape"), "{l}");
        assert!(!l.contains("のモデルだけ対応する"), "{l}");
        assert!(l.contains("Mse"), "{l}");
        let mha_at = l.find("MultiheadAttention").unwrap();
        let rank_at = l.find("rank").unwrap();
        assert!(mha_at < rank_at, "{l}");
    }
}

#[test]
fn tel_cross_entropy_names_only_the_actual_kind() {
    let m = compile(tel(), Loss::CrossEntropy);
    for caps in all_caps() {
        let (msg, ls) = lines_with(&m, caps, &[8, 3, D], "CrossEntropy");
        assert_eq!(ls.len(), 1, "{msg}");
        assert!(ls[0].contains("TransformerEncoder"), "{msg}");
        assert!(!ls[0].contains("MultiheadAttention"), "{msg}");
    }
}

#[test]
fn mha_with_rank3_output_gives_one_mha_line_not_two() {
    let m = compile(mha_only(), Loss::CrossEntropy);
    for caps in all_caps() {
        let (msg, ls) = lines_with(&m, caps, &[8, 3, D], "CrossEntropy");
        assert_eq!(ls.len(), 1, "{msg}");
        assert!(ls[0].contains("MultiheadAttention"), "{msg}");
        assert!(!ls[0].contains("のモデルだけ対応する"), "{msg}");
    }
}

#[test]
fn rank3_output_without_mha_keeps_the_rank_sentence() {
    let m = compile(ln_only(), Loss::CrossEntropy);
    for caps in all_caps() {
        let (msg, ls) = lines_with(&m, caps, &[8, 3, D], "CrossEntropy");
        assert_eq!(ls.len(), 1, "{msg}");
        assert!(ls[0].contains("rank 2"), "{msg}");
        assert!(ls[0].contains("のモデルだけ対応する"), "{msg}");
        assert!(!ls[0].contains("MultiheadAttention"), "{msg}");
    }
}

#[test]
fn mean_says_cpu_only_and_tel_says_cpu_metal_without_internal_words() {
    let bad_words = ["常駐チェーン", "開いていない", "部品", "実装しない"];
    // Mean は CUDA・Metal とも CPU だけ。
    let m = compile(mha_mean(), Loss::Mse);
    for caps in [device_fit_caps(Device::Cuda(0)), metal_fit_caps()] {
        let (msg, ls) = lines_with(&m, caps, &[8, 3, D], "層 1（Mean）");
        assert_eq!(ls.len(), 1, "{msg}");
        let l = &ls[0];
        assert!(l.contains("CPU だけ"), "{l}");
        assert!(l.contains("fit_on(Device::Cpu)"), "{l}");
        for bad in bad_words {
            assert!(!l.contains(bad), "{bad}: {l}");
        }
    }
    // TransformerEncoder は Metal が受けるため、拒否される CUDA の文だけが CPU・Metal を挙げる。
    let m = compile(tel(), Loss::Mse);
    let (msg, ls) = lines_with(
        &m,
        device_fit_caps(Device::Cuda(0)),
        &[8, 3, D],
        "層 0（TransformerEncoder）",
    );
    assert_eq!(ls.len(), 1, "{msg}");
    let l = &ls[0];
    assert!(l.contains("CPU・Metal で対応"), "{l}");
    assert!(!l.contains("CPU だけ"), "{l}");
    for bad in bad_words {
        assert!(!l.contains(bad), "{bad}: {l}");
    }
    assert!(run_check(&m, metal_fit_caps(), &[8, 3, D]).is_ok());
}

#[test]
fn no_plan_path_shares_the_mha_cross_entropy_sentence() {
    let m = compile(no_plan(), Loss::CrossEntropy);
    let (msg, ls) = lines_with(
        &m,
        device_fit_caps(Device::Cuda(0)),
        &[8, 3, D],
        "CrossEntropy",
    );
    assert_eq!(ls.len(), 1, "{msg}");
    assert!(ls[0].contains("MultiheadAttention"), "{msg}");
    assert!(ls[0].contains("Mse"), "{msg}");
    assert!(!ls[0].contains("このモデルの出力 shape"), "{msg}");
}

#[test]
fn rocm_says_cpu_cuda_metal_for_layers_those_devices_support() {
    let caps = device_fit_caps(Device::Rocm(0));
    let cases = [
        (emb_ln(), vec![8, 3], "層 0（Embedding）"),
        (emb_ln(), vec![8, 3], "層 1（LayerNorm）"),
        (mha(), vec![8, 3, D], "層 0（MultiheadAttention）"),
        (cnn(), vec![8, 1, 6, 6], "層 0（Conv2d）"),
    ];
    for (m, x, want) in cases {
        let m = compile(m, Loss::Mse);
        let (msg, ls) = lines_with(&m, caps, &x, want);
        assert_eq!(ls.len(), 1, "{want}: {msg}");
        assert!(ls[0].contains("CPU・CUDA・Metal で対応"), "{}", ls[0]);
        assert!(!ls[0].contains("CPU だけ"), "{}", ls[0]);
        assert!(!ls[0].contains("常駐チェーン"), "{}", ls[0]);
    }
}

#[test]
fn layer_device_support_matches_the_capability_tables() {
    let cpu = device_fit_caps(Device::Cpu);
    let cuda = device_fit_caps(Device::Cuda(0));
    let metal = metal_fit_caps();
    let rocm = device_fit_caps(Device::Rocm(0));
    type Flag = fn(&DeviceFitCaps) -> bool;
    let flags: [(&str, Flag); 6] = [
        ("TransformerEncoder", |c| c.transformer_encoder),
        ("Mean", |c| c.mean),
        ("LayerNorm", |c| c.layer_norm),
        ("Embedding", |c| c.embedding),
        ("MultiheadAttention", |c| c.multihead_attention),
        ("Conv2d", |c| c.cnn_layers),
    ];
    for (kind, f) in flags {
        match layer_device_support(kind) {
            Some("CPU だけ") => {
                assert!(f(&cpu) && !f(&cuda) && !f(&metal), "{kind}");
            }
            Some("CPU・Metal") => {
                assert!(f(&cpu) && !f(&cuda) && f(&metal) && !f(&rocm), "{kind}");
            }
            Some("CPU・CUDA・Metal") => {
                assert!(f(&cpu) && f(&cuda) && f(&metal) && !f(&rocm), "{kind}");
            }
            other => panic!("{kind}: {other:?}"),
        }
    }
    assert_eq!(layer_device_support("Unknown"), None);
}

#[test]
fn verdicts_are_unchanged() {
    let cuda = device_fit_caps(Device::Cuda(0));
    let cpu = device_fit_caps(Device::Cpu);
    let mha_ce = compile(mha(), Loss::CrossEntropy);
    let mha_mse = compile(mha(), Loss::Mse);
    let tel_mse = compile(tel(), Loss::Mse);
    let ln_ce = compile(ln_only(), Loss::CrossEntropy);
    let ln_mse = compile(emb_ln(), Loss::Mse);
    assert!(run_check(&mha_ce, cuda, &[8, 3, D]).is_err());
    assert!(run_check(&mha_ce, cpu, &[8, 3, D]).is_err());
    assert!(run_check(&mha_mse, cuda, &[8, 3, D]).is_ok());
    assert!(run_check(&mha_mse, cpu, &[8, 3, D]).is_ok());
    assert!(run_check(&tel_mse, cuda, &[8, 3, D]).is_err());
    assert!(run_check(&tel_mse, cpu, &[8, 3, D]).is_ok());
    assert!(run_check(&tel_mse, metal_fit_caps(), &[8, 3, D]).is_ok());
    assert!(run_check(&ln_ce, cuda, &[8, 3, D]).is_err());
    assert!(run_check(&ln_mse, device_fit_caps(Device::Rocm(0)), &[8, 3]).is_err());
}
