//! `TextCnn` の設定の検査・初期化・予測の試験。

use super::*;

pub(super) fn config() -> TextCnnConfig {
    TextCnnConfig {
        vocab_size: 11,
        embed_dim: 4,
        channels: 5,
        kernel_sizes: vec![3, 5, 7],
        num_classes: 3,
        dropout: 0.3,
        padding_idx: Some(0),
    }
}

/// `new` の既定と `with_*` が、全項目を書いた値と一致すること。
#[test]
fn config_new_matches_every_field() {
    let base = TextCnnConfig::new(11, 4, 5, vec![3, 5, 7], 3);
    let plain = TextCnnConfig {
        dropout: 0.0,
        padding_idx: None,
        ..config()
    };
    assert_eq!(base, plain);
    assert_eq!(base.with_dropout(0.3).with_padding_idx(0), config());
}

/// 末尾が詰め物（番号 0）の `[b, t]` の番号と、その有効マスク。
pub(super) fn ids_and_valid(b: usize, t: usize, vocab: usize) -> (Tensor<i32>, Tensor<bool>) {
    let len = |row: usize| 1 + (row * 3 + t / 2) % t;
    let ids: Vec<i32> = (0..b * t)
        .map(|i| {
            if i % t < len(i / t) {
                (1 + (i * 7 + i / t) % (vocab - 1)) as i32
            } else {
                0
            }
        })
        .collect();
    let valid = ids.iter().map(|&v| v != 0).collect();
    (
        Tensor::new(ids, &[b, t]).unwrap(),
        Tensor::new(valid, &[b, t]).unwrap(),
    )
}

pub(super) fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .host_slice()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// 融合演算を使わず、公開メソッドで手組みした logits。
pub(super) fn composed_logits<'t>(
    tape: &'t Tape,
    leaves: &[Var<'t>],
    kernels: &[usize],
    (ids, valid): (&Tensor<i32>, &Tensor<bool>),
    padding_idx: Option<usize>,
    dropout: Option<f32>,
) -> Var<'t> {
    let &[b, t] = ids.shape() else { panic!() };
    let mask: Vec<f32> = valid
        .host_slice()
        .iter()
        .map(|&ok| if ok { 0.0 } else { -1e9 })
        .collect();
    let mask = tape.var_no_grad(&Tensor::new(mask, &[b, 1, t]).unwrap());
    let x = leaves[0]
        .embedding(ids, padding_idx)
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let pooled: Vec<Var<'_>> = kernels
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            x.conv1d(&leaves[1 + 2 * i], Some(&leaves[2 + 2 * i]), 1, k / 2, 1, 1)
                .unwrap()
                .relu()
                .add(&mask)
                .unwrap()
                .max(Some(2))
                .unwrap()
        })
        .collect();
    let mut h = Var::cat(&pooled, 1).unwrap();
    if let Some(p) = dropout {
        h = h.dropout(p, true).unwrap();
    }
    let n = leaves.len();
    h.matmul(&leaves[n - 2])
        .unwrap()
        .add(&leaves[n - 1])
        .unwrap()
}

pub(super) fn assert_invalid<T>(r: Result<T, AutodiffError>, part: &str) {
    match r {
        Err(AutodiffError::InvalidArgument(m)) => assert!(m.contains(part), "{m}"),
        Err(e) => panic!("別の種類のエラー: {e}"),
        Ok(_) => panic!("{part}: 断られなかった"),
    }
}

#[test]
fn rejects_configs_outside_the_supported_shapes() {
    let check = |edit: fn(&mut TextCnnConfig), part: &str| {
        let mut c = config();
        edit(&mut c);
        assert_invalid(TextCnn::new(c.clone(), 0), part);
        assert_invalid(TextCnn::from_parameters(c, Vec::new()), part);
    };
    check(|c| c.vocab_size = 0, "1 以上");
    check(|c| c.embed_dim = 0, "1 以上");
    check(|c| c.channels = 0, "1 以上");
    check(|c| c.num_classes = 0, "1 以上");
    check(|c| c.kernel_sizes.clear(), "kernel_sizes");
    check(|c| c.kernel_sizes = vec![3, 5, 7, 9], "kernel_sizes");
    check(|c| c.kernel_sizes = vec![3, 4], "奇数");
    check(|c| c.kernel_sizes = vec![0], "奇数");
    check(|c| c.dropout = 1.0, "dropout");
    check(|c| c.dropout = -0.1, "dropout");
    check(|c| c.dropout = f32::NAN, "dropout");
    check(|c| c.padding_idx = Some(11), "padding_idx");
    check(|c| c.channels = usize::MAX / 2, "上限");
}

#[test]
fn new_is_deterministic_and_zeroes_the_padding_row() {
    let (a, b) = (
        TextCnn::new(config(), 7).unwrap(),
        TextCnn::new(config(), 7).unwrap(),
    );
    let other = TextCnn::new(config(), 8).unwrap();
    let names: Vec<String> = a.named_parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(
        names,
        [
            "embedding.weight",
            "convs.0.weight",
            "convs.0.bias",
            "convs.1.weight",
            "convs.1.bias",
            "convs.2.weight",
            "convs.2.bias",
            "fc.weight",
            "fc.bias"
        ]
    );
    for ((name, shape), (_, p)) in config().param_specs().iter().zip(a.named_parameters()) {
        assert_eq!(p.shape(), shape.as_slice(), "{name}");
    }
    for ((x, y), z) in a.params.iter().zip(&b.params).zip(&other.params) {
        assert_eq!(bits(x), bits(y));
        assert_ne!(bits(x), bits(z));
    }
    assert!(bits(&a.params[0])[..4].iter().all(|&v| v == 0));
}

#[test]
fn from_parameters_keeps_values_and_rejects_mismatches() {
    let m = TextCnn::new(config(), 1).unwrap();
    let copy = TextCnn::from_parameters(config(), m.params.clone()).unwrap();
    for (x, y) in m.params.iter().zip(&copy.params) {
        assert_eq!(bits(x), bits(y));
    }
    let mut short = m.params.clone();
    short.pop();
    assert_invalid(TextCnn::from_parameters(config(), short), "9 個");
    let mut swapped = m.params.clone();
    swapped.swap(1, 3);
    assert_invalid(
        TextCnn::from_parameters(config(), swapped),
        "convs.0.weight",
    );
}

/// `forward` はパラメータの数が `1 + 2 × 枝の数 + 2` と違えば断り、合えば logits を返す。
#[test]
fn forward_rejects_wrong_parameter_counts() {
    let (ids, valid) = ids_and_valid(4, 9, 11);
    let run = |c: &TextCnnConfig, params: &[Tensor<f32>]| {
        let tape = crate::tape_for(Device::Cpu).unwrap();
        let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var_no_grad(p)).collect();
        forward(c, &leaves, &ids, Some(&valid), false).map(|v| v.to_tensor().shape().to_vec())
    };
    let branches = |kernel_sizes: Vec<usize>| TextCnnConfig {
        kernel_sizes,
        ..config()
    };

    let two = TextCnn::new(branches(vec![3, 5]), 3).unwrap().params;
    let full = TextCnn::new(config(), 3).unwrap().params;
    // `fc.weight` の直前に `extra` 個を足す。
    let widen = |params: &[Tensor<f32>], extra: usize| {
        let mut out = params.to_vec();
        let at = out.len() - 2;
        for _ in 0..extra {
            out.insert(at, params[at - 1].clone());
        }
        out
    };
    for params in [
        two.clone(),
        widen(&two, 1),
        widen(&full, 1),
        widen(&full, 2),
        full[..2].to_vec(),
        Vec::new(),
    ] {
        assert_invalid(run(&config(), &params), "9 個");
    }

    for kernels in [vec![3], vec![3, 5], vec![3, 5, 7]] {
        let c = branches(kernels);
        let params = TextCnn::new(c.clone(), 3).unwrap().params;
        assert_eq!(run(&c, &params).unwrap(), [4, 3]);
    }
}

#[test]
fn predict_rejects_bad_inputs() {
    let m = TextCnn::new(config(), 1).unwrap();
    let ids = |v: Vec<i32>, s: &[usize]| Tensor::new(v, s).unwrap();
    let p = |ids: &Tensor<i32>, valid: Option<&Tensor<bool>>| m.predict(Device::Cpu, ids, valid);
    assert_invalid(p(&ids(vec![1, 2], &[2]), None), "[B, T]");
    assert_invalid(p(&ids(vec![], &[0, 3]), None), "空");
    assert_invalid(p(&ids(vec![1, 11], &[1, 2]), None), "番号 11");
    assert_invalid(p(&ids(vec![1, -1], &[1, 2]), None), "番号 -1");
    let two = ids(vec![1, 2, 3, 4], &[2, 2]);
    let valid = Tensor::new(vec![true, false], &[1, 2]).unwrap();
    assert_invalid(p(&two, Some(&valid)), "valid");
    let valid = Tensor::new(vec![true, true, false, false], &[2, 2]).unwrap();
    assert_invalid(p(&two, Some(&valid)), "有効な位置");
}

/// 予測が、融合演算を使わない手組みと bit 一致する。
fn predict_matches_composition(device: Device) {
    for (kernels, t) in [(vec![3, 5, 7], 9), (vec![1], 1), (vec![5, 3], 2)] {
        let c = TextCnnConfig {
            kernel_sizes: kernels.clone(),
            ..config()
        };
        let m = TextCnn::new(c, 3).unwrap();
        let (ids, valid) = ids_and_valid(4, t, 11);
        let got = m.predict(device, &ids, Some(&valid)).unwrap();
        assert_eq!(got.shape(), [4, 3]);
        let tape = crate::tape_for(device).unwrap();
        let leaves: Vec<Var<'_>> = m.params.iter().map(|p| tape.var_no_grad(p)).collect();
        let want = composed_logits(&tape, &leaves, &kernels, (&ids, &valid), Some(0), None);
        assert_eq!(
            bits(&got),
            bits(&want.to_tensor()),
            "核 {kernels:?} 長さ {t}"
        );
    }
}

#[test]
fn predict_matches_composition_cpu() {
    predict_matches_composition(Device::Cpu);
}

/// `valid = None` の予測が、全要素 `true` のマスクを渡した予測と bit 一致する。
#[test]
fn predict_without_valid_matches_all_true_mask() {
    let m = TextCnn::new(config(), 3).unwrap();
    let (ids, padded) = ids_and_valid(4, 9, 11);
    let all = Tensor::new(vec![true; 4 * 9], &[4, 9]).unwrap();
    let predict = |valid| bits(&m.predict(Device::Cpu, &ids, valid).unwrap());
    let none = predict(None);
    assert_eq!(none, predict(Some(&all)));
    // マスクの効く入力であること（詰め物を外すと値が変わる）。
    assert_ne!(none, predict(Some(&padded)));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn predict_matches_composition_metal() {
    predict_matches_composition(Device::Metal);
}
