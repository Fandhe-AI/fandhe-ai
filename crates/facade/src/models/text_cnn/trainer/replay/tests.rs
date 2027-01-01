//! Metal 実機で、記録と再生を使う学習が手組みと bit 一致することと、断る形の試験。
//! `cargo test -p fandhe-ai --release --lib text_cnn -- --ignored` で流す。

use super::super::super::tests::{assert_invalid, bits, config as small};
use super::super::super::{TextCnn, TextCnnConfig};
use super::super::TextCnnTrainer;
use super::super::tests::{
    adamw, assert_step_is_dropped, assert_training_matches, batch, rng_lock,
};
use super::*;

/// Metal で再生できる最小に近い構成。
fn config() -> TextCnnConfig {
    TextCnnConfig {
        embed_dim: 8,
        channels: 16,
        ..small()
    }
}

fn trainer(c: &TextCnnConfig) -> TextCnnTrainer {
    let m = TextCnn::new(c.clone(), 5).unwrap();
    m.into_trainer(Device::Metal, adamw(1e-2)).unwrap()
}

fn step(tr: &mut TextCnnTrainer, b: usize, t: usize) -> Result<f32, AutodiffError> {
    let b = batch(&tr.config.clone(), b, t, 0);
    tr.step(&b.ids, Some(&b.valid), &b.targets)
}

fn replayed(tr: &TextCnnTrainer) -> usize {
    tr.replay
        .as_ref()
        .unwrap()
        .trainer
        .counters()
        .steps_replayed
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn training_matches_composition_metal() {
    let _g = rng_lock();
    // 途中（半分の所）で重みを読み、学習率を変える。その後に新しい形が来る。
    let shapes = [
        (4, 9),
        (4, 9),
        (3, 9),
        (4, 9),
        (3, 9),
        (4, 9),
        (2, 6),
        (4, 9),
        (2, 6),
        (5, 1),
    ];
    for bias_correction in [true, false] {
        let tr = assert_training_matches(config(), Device::Metal, bias_correction, &shapes);
        assert_eq!(replayed(&tr), shapes.len() - 4);
    }
    // 枝の数・核の幅・詰め物の番号・寸法を変える。
    let base = config();
    let variants = [
        TextCnnConfig {
            kernel_sizes: vec![1],
            padding_idx: None,
            ..base.clone()
        },
        TextCnnConfig {
            kernel_sizes: vec![5, 3],
            padding_idx: Some(4),
            ..base.clone()
        },
        TextCnnConfig {
            kernel_sizes: vec![3, 3, 3],
            embed_dim: 24,
            channels: 8,
            ..base.clone()
        },
        TextCnnConfig {
            vocab_size: 257,
            embed_dim: 64,
            channels: 128,
            num_classes: 9,
            ..base.clone()
        },
        TextCnnConfig {
            vocab_size: 1000,
            embed_dim: 40,
            channels: 24,
            num_classes: 1,
            ..base
        },
    ];
    for c in variants {
        let shapes = [(4, 9), (4, 9), (4, 9), (3, 2), (3, 2), (4, 9)];
        let tr = assert_training_matches(c.clone(), Device::Metal, true, &shapes);
        assert_eq!(replayed(&tr), shapes.len() - 2, "{c:?}");
    }
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn valid_can_appear_after_recording_without_it() {
    let _g = rng_lock();
    let run = |explicit: bool| {
        let mut tr = trainer(&config());
        crate::manual_seed(3);
        let b = batch(&config(), 4, 9, 0);
        let all = Tensor::new(vec![true; 36], &[4, 9]).unwrap();
        let none = explicit.then_some(&all);
        let mut out = Vec::new();
        for valid in [none, Some(&b.valid), none, Some(&b.valid)] {
            out.push(tr.step(&b.ids, valid, &b.targets).unwrap().to_bits());
        }
        assert_eq!(replayed(&tr), 3);
        out
    };
    assert_eq!(run(false), run(true));
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn unsupported_forms_are_refused_not_run_slowly() {
    let _g = rng_lock();
    let c = config();
    let refuse = |edit: fn(&mut TextCnnConfig), part: &str| {
        let mut c = config();
        edit(&mut c);
        let m = TextCnn::new(c, 5).unwrap();
        assert_invalid(m.into_trainer(Device::Metal, adamw(1e-2)), part);
    };
    refuse(|c| c.dropout = 0.0, "dropout");
    refuse(|c| c.embed_dim = 12, "8 の倍数");
    refuse(|c| c.channels = 12, "8 の倍数");

    let mut tr = trainer(&c);
    assert_step_is_dropped(&mut tr, &batch(&c, 1, 9, 0), "1 行だけ");
    for t in 1..=MAX_SHAPES {
        step(&mut tr, 2, t).unwrap();
    }
    assert_step_is_dropped(&mut tr, &batch(&c, 3, 9, 0), "5 種類目");
    assert_step_is_dropped(&mut tr, &batch(&c, 1, 9, 0), "1 行だけ");
    // 記録済みの形は、断った後も再生で続く。
    let before = replayed(&tr);
    for t in 1..=MAX_SHAPES {
        step(&mut tr, 2, t).unwrap();
    }
    assert_eq!(replayed(&tr), before + MAX_SHAPES);
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn a_form_that_cannot_be_recorded_is_refused_and_rolled_back() {
    let _g = rng_lock();
    let c = config();
    let mut tr = trainer(&c);
    step(&mut tr, 4, 9).unwrap();
    // `into_trainer` の検査を通さずに、記録できない形（dropout のない順伝播）を作る。
    tr.config.dropout = 0.0;
    assert_step_is_dropped(&mut tr, &batch(&c, 3, 9, 0), "再生できない");
    tr.config.dropout = c.dropout;
    step(&mut tr, 4, 9).unwrap();
    step(&mut tr, 4, 9).unwrap();
    assert_eq!(replayed(&tr), 1);
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn non_finite_steps_are_dropped_while_replaying() {
    let _g = rng_lock();
    let c = config();
    let mut tr = trainer(&c);
    step(&mut tr, 4, 9).unwrap();
    step(&mut tr, 4, 9).unwrap();
    tr.set_lr(f32::MAX).unwrap();
    // 再生中の形と、これから記録する形の両方。
    assert_step_is_dropped(&mut tr, &batch(&c, 4, 9, 0), "有限でない");
    assert_step_is_dropped(&mut tr, &batch(&c, 3, 9, 0), "有限でない");
    tr.set_lr(1e-2).unwrap();
    step(&mut tr, 4, 9).unwrap();
    step(&mut tr, 4, 9).unwrap();
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn a_trainer_that_lost_its_weights_keeps_failing() {
    let _g = rng_lock();
    let mut tr = trainer(&config());
    step(&mut tr, 4, 9).unwrap();
    // GPU 側の状態が失われた場合の代わりに、状態を持たない実行器へ差し替える。
    tr.replay.as_mut().unwrap().trainer = new_trainer().unwrap();
    assert!(step(&mut tr, 4, 9).is_err());
    assert_invalid(step(&mut tr, 4, 9), "もう使えない");
    assert_invalid(tr.snapshot(), "もう使えない");
}

#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --lib text_cnn -- --ignored"]
fn training_continues_after_a_failed_rewrite() {
    let _g = rng_lock();
    let c = config();
    let weights =
        |m: TextCnn| -> Vec<_> { m.named_parameters().iter().map(|(_, p)| bits(p)).collect() };
    let two_steps = |tr: &mut TextCnnTrainer| -> Vec<u32> {
        (0..2).map(|_| step(tr, 4, 9).unwrap().to_bits()).collect()
    };

    let mut control = trainer(&c);
    crate::manual_seed(3);
    let first = two_steps(&mut control);
    let middle = weights(control.snapshot().unwrap());
    let second = two_steps(&mut control);
    let end = weights(control.snapshot().unwrap());

    let mut tr = trainer(&c);
    crate::manual_seed(3);
    assert_eq!(two_steps(&mut tr), first);
    // 読み戻した後で GPU 側の状態を失わせ、書き直しだけを失敗させる。
    let r = tr.replay.as_mut().unwrap();
    r.pull(&mut tr.params, &mut tr.opt).unwrap();
    r.trainer = new_trainer().unwrap();
    assert_invalid(tr.snapshot(), "no resident state");
    assert_eq!(weights(tr.snapshot().unwrap()), middle);
    assert_eq!(two_steps(&mut tr), second);
    assert_eq!(weights(tr.snapshot().unwrap()), end);
    assert_eq!(replayed(&tr), 1);
}
