//! `TextCnnTrainer` の試験。比べる相手は、融合演算を使わず公開メソッドで手組みした学習。

use super::super::tests::{assert_invalid, bits, composed_logits, config, ids_and_valid};
use super::*;
use crate::optim::AdamWConfig;

/// dropout はプロセス全体の乱数を引くので、比べる試験は直列にする。
pub(super) fn rng_lock() -> std::sync::MutexGuard<'static, ()> {
    crate::compat::global_rng_test_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

pub(super) fn adamw(lr: f32) -> AdamW {
    AdamW::new(AdamWConfig {
        lr,
        weight_decay: 1e-2,
        ..AdamWConfig::default()
    })
    .unwrap()
}

pub(super) struct Batch {
    pub(super) ids: Tensor<i32>,
    pub(super) valid: Tensor<bool>,
    pub(super) targets: Tensor<i32>,
}

pub(super) fn batch(c: &TextCnnConfig, b: usize, t: usize, shift: usize) -> Batch {
    let (ids, valid) = ids_and_valid(b, t, c.vocab_size);
    let targets = (0..b).map(|i| ((i + shift) % c.num_classes) as i32);
    Batch {
        ids,
        valid,
        targets: Tensor::new(targets.collect(), &[b]).unwrap(),
    }
}

/// 公開メソッドだけで手組みした学習。
struct Reference {
    config: TextCnnConfig,
    device: Device,
    params: Vec<Tensor<f32>>,
    opt: AdamW,
}

impl Reference {
    fn step(&mut self, b: &Batch) -> f32 {
        let c = &self.config;
        let tape = crate::tape_for(self.device).unwrap();
        let leaves: Vec<Var<'_>> = self.params.iter().map(|p| tape.var(p)).collect();
        let logits = composed_logits(
            &tape,
            &leaves,
            &c.kernel_sizes,
            (&b.ids, &b.valid),
            c.padding_idx,
            Some(c.dropout),
        );
        let loss = logits
            .cross_entropy_loss(&b.targets, 1, Reduction::Mean)
            .unwrap();
        let grads = tape.backward(&loss).unwrap();
        let pairs: Vec<_> = self
            .params
            .iter()
            .zip(leaves.iter().map(|v| grads.get(v).unwrap().unwrap()))
            .collect();
        let mut new = self.opt.step(&pairs).unwrap();
        if let Some(row) = c.padding_idx {
            let mut emb = new[0].host_slice().into_owned();
            emb[row * c.embed_dim..(row + 1) * c.embed_dim].fill(0.0);
            new[0] = Tensor::new(emb, new[0].shape()).unwrap();
        }
        self.params = new;
        loss.to_tensor().host_slice()[0]
    }
}

fn assert_same_params(got: &TextCnn, want: &[Tensor<f32>], at: &str) {
    for ((name, g), w) in got.named_parameters().iter().zip(want) {
        assert_eq!(bits(g), bits(w), "{at}: {name}");
    }
}

/// `shapes` の形のバッチを順に流し、loss・途中と最後の重み・予測が手組みと bit 一致することを確かめる。
pub(super) fn assert_training_matches(
    c: TextCnnConfig,
    device: Device,
    bias_correction: bool,
    shapes: &[(usize, usize)],
) -> TextCnnTrainer {
    let model = TextCnn::new(c.clone(), 5).unwrap();
    let opt = || adamw(3e-2).with_bias_correction(bias_correction);
    let mut want = Reference {
        config: c.clone(),
        device,
        params: model.params.clone(),
        opt: opt(),
    };
    let mut got = model.into_trainer(device, opt()).unwrap();
    let batches: Vec<Batch> = (0..shapes.len())
        .map(|i| batch(&c, shapes[i].0, shapes[i].1, i))
        .collect();
    let half = shapes.len() / 2;
    let new_lr = 7e-3;

    crate::manual_seed(11);
    let mut losses = Vec::new();
    let mut middle = Vec::new();
    for (i, b) in batches.iter().enumerate() {
        if i == half {
            middle = want.params.clone();
            want.opt.set_lr(new_lr).unwrap();
        }
        losses.push(want.step(b).to_bits());
    }

    crate::manual_seed(11);
    for (i, b) in batches.iter().enumerate() {
        if i == half {
            assert_same_params(&got.snapshot().unwrap(), &middle, "途中");
            got.set_lr(new_lr).unwrap();
        }
        let loss = got.step(&b.ids, Some(&b.valid), &b.targets).unwrap();
        assert_eq!(loss.to_bits(), losses[i], "step {i}");
    }
    let end = got.snapshot().unwrap();
    assert_same_params(&end, &want.params, "最後");

    let b = &batches[0];
    let tape = crate::tape_for(device).unwrap();
    let leaves: Vec<Var<'_>> = want.params.iter().map(|p| tape.var_no_grad(p)).collect();
    let logits = composed_logits(
        &tape,
        &leaves,
        &c.kernel_sizes,
        (&b.ids, &b.valid),
        c.padding_idx,
        None,
    );
    let pred = end.predict(device, &b.ids, Some(&b.valid)).unwrap();
    assert_eq!(bits(&pred), bits(&logits.to_tensor()), "予測");
    got
}

/// `f` が断られ、重みも optimizer の状態も変わらないことを確かめる。
pub(super) fn assert_step_is_dropped(tr: &mut TextCnnTrainer, b: &Batch, part: &str) {
    let state = |tr: &mut TextCnnTrainer| {
        let params: Vec<_> = tr.snapshot().unwrap().params.iter().map(bits).collect();
        let mut opt: Vec<_> = tr.opt.state_dict().unwrap().into_iter().collect();
        opt.sort_by(|a, b| a.0.cmp(&b.0));
        let opt: Vec<_> = opt.into_iter().map(|(k, v)| (k, bits(&v))).collect();
        (params, opt)
    };
    let before = state(tr);
    assert_invalid(tr.step(&b.ids, Some(&b.valid), &b.targets), part);
    assert!(before == state(tr), "{part}: 断った step が反映された");
}

const SHAPES: [(usize, usize); 6] = [(4, 9), (4, 9), (3, 9), (4, 9), (1, 6), (4, 9)];

#[test]
fn training_matches_composition_cpu() {
    let _g = rng_lock();
    assert_training_matches(config(), Device::Cpu, true, &SHAPES);
    assert_training_matches(config(), Device::Cpu, false, &SHAPES);
    let c = TextCnnConfig {
        kernel_sizes: vec![1],
        dropout: 0.0,
        padding_idx: None,
        ..config()
    };
    assert_training_matches(c, Device::Cpu, true, &SHAPES);
}

#[test]
fn valid_none_means_every_position_is_valid() {
    let _g = rng_lock();
    let b = batch(&config(), 4, 9, 0);
    let all = Tensor::new(vec![true; 36], &[4, 9]).unwrap();
    let run = |valid: Option<&Tensor<bool>>| {
        let m = TextCnn::new(config(), 5).unwrap();
        let mut tr = m.into_trainer(Device::Cpu, adamw(1e-2)).unwrap();
        crate::manual_seed(3);
        let loss = tr.step(&b.ids, valid, &b.targets).unwrap();
        (loss.to_bits(), tr.snapshot().unwrap())
    };
    let (none, some) = (run(None), run(Some(&all)));
    assert_eq!(none.0, some.0);
    assert_same_params(&none.1, &some.1.params, "None と全部有効");
}

#[test]
fn step_rejects_bad_batches_without_advancing() {
    let _g = rng_lock();
    let c = config();
    let m = TextCnn::new(c.clone(), 5).unwrap();
    let mut tr = m.into_trainer(Device::Cpu, adamw(1e-2)).unwrap();
    let ok = || batch(&c, 2, 5, 0);
    let targets = |v: Vec<i32>| {
        let n = v.len();
        Batch {
            targets: Tensor::new(v, &[n]).unwrap(),
            ..ok()
        }
    };
    // 1 step も進めていない状態と、進めた後の状態の両方で確かめる。
    for _ in 0..2 {
        assert_step_is_dropped(&mut tr, &targets(vec![0]), "targets");
        assert_step_is_dropped(&mut tr, &targets(vec![0, 3]), "クラス番号 3");
        assert_step_is_dropped(&mut tr, &targets(vec![0, -1]), "クラス番号 -1");
        let ids = Tensor::new(vec![99; 10], &[2, 5]).unwrap();
        assert_step_is_dropped(&mut tr, &Batch { ids, ..ok() }, "番号 99");
        let b = ok();
        tr.step(&b.ids, Some(&b.valid), &b.targets).unwrap();
    }
    assert!(tr.set_lr(-1.0).is_err());
}

#[test]
fn step_drops_non_finite_results() {
    let _g = rng_lock();
    let c = config();
    let b = batch(&c, 2, 5, 0);
    // 更新前: 重みが非有限で loss も非有限。
    let mut params = TextCnn::new(c.clone(), 5).unwrap().params;
    let last = params.len() - 1;
    params[last] = Tensor::new(vec![f32::INFINITY; 3], &[3]).unwrap();
    let m = TextCnn::from_parameters(c.clone(), params).unwrap();
    let mut tr = m.into_trainer(Device::Cpu, adamw(1e-2)).unwrap();
    assert_step_is_dropped(&mut tr, &b, "有限でない");
    // 更新後: loss と勾配は有限だが、更新で桁があふれる。戻したあとは続けられる。
    let m = TextCnn::new(c, 5).unwrap();
    let mut tr = m.into_trainer(Device::Cpu, adamw(1e-2)).unwrap();
    tr.step(&b.ids, Some(&b.valid), &b.targets).unwrap();
    tr.set_lr(f32::MAX).unwrap();
    assert_step_is_dropped(&mut tr, &b, "有限でない");
    tr.set_lr(1e-2).unwrap();
    tr.step(&b.ids, Some(&b.valid), &b.targets).unwrap();
}

#[test]
fn into_trainer_rejects_unsupported_devices() {
    for device in [Device::Cuda(0), Device::Rocm(0)] {
        let m = TextCnn::new(config(), 5).unwrap();
        assert_invalid(m.into_trainer(device, adamw(1e-2)), "into_trainer");
    }
}

#[test]
fn snapshot_after_failed_rewrite_returns_weights() {
    let _g = rng_lock();
    let c = config();
    let b = batch(&c, 2, 5, 0);
    let model = TextCnn::new(c, 5).unwrap();
    let mut tr = model.into_trainer(Device::Cpu, adamw(1e-2)).unwrap();
    tr.step(&b.ids, Some(&b.valid), &b.targets).unwrap();
    let want = tr.params.clone();
    // Metal がなくても走るよう、CPU の演算で作った再生の状態を差し込む。
    let mut replay = Replay::new(Device::Cpu).unwrap();
    replay.plan_without_state([2, 5]);
    tr.replay = Some(replay);
    assert_invalid(tr.snapshot(), "no resident state");
    assert_same_params(&tr.snapshot().unwrap(), &want, "2 回目");
}

#[test]
fn empty_loss_is_an_error() {
    let empty = Tensor::<f32>::new(Vec::new(), &[0]).unwrap();
    assert_invalid(scalar_loss(&empty), "loss が空");
}

#[test]
fn embedding_param_points_at_the_embedding() {
    let m = TextCnn::new(config(), 5).unwrap();
    assert_eq!(m.named_parameters()[EMBEDDING_PARAM].0, "embedding.weight");
}
