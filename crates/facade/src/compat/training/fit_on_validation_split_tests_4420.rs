//! イシュー #4420: `Sequential::fit_on` 系で `FitConfig::validation_split` の初期拒否（E1 の 6) 組合せ）を
//! 解除したことのテスト。正は `docs/compat-gpu-fit-entry-decision.md` §6・§9・§17。
//!
//! 分割はホスト側の (1.9)（`resolve_validation_split` → `split_for_validation`。`narrow` の zero-copy view）が
//! DataLoader 構築より前に済ませるため、GPU 固有の新機構はない。ここでは CPU デバイス（`Device::Cpu`）で
//! 次を固定する（実機 parity は #4392・`tests/compat_sequential_fit_on_validation_split.rs` の `#[ignore]`）。
//!
//! - T1: 手で切った明示 validation と bit 一致（offset のある view を DataLoader が扱える）
//! - T2: CPU の `fit` と `loss`・`val_loss` が REQ-2 統一複合判定で一致
//! - T3: `EarlyStopping(ValLoss)` が `validation: None` ＋ split で受理され、離散結果が CPU と一致
//! - T4: 不正な split は既存の `InvalidArgument`（E1 より先）。副作用なし
//! - T5: 転送・待ちの回数が明示 validation と等しい
//!
//! tolerance・判定式は変えない（`composite_close_f32`）。共通部品は #4376 のテスト基盤を共有する。

use super::fit_on_callbacks_tests_4377::assert_improvement_stable;
use super::fit_on_loop_tests_4376::{
    Inject, compiled, data, labels, mlp, params_bits, recording_runner, rng_lock, sgd,
};
use super::*;
use crate::compat::callbacks::{EarlyStopping, Monitor};
use crate::optim::AdamConfig;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

const N: usize = 10;
const SEED: u64 = 4420;

fn same_class(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| composite_close_f32(*p, *q))
}

/// `split_at` で手で切る（`narrow` view を介さない実体コピー）。
fn manual_split(t: &Tensor<f32>, at: usize) -> (Tensor<f32>, Tensor<f32>) {
    let cols = t.shape()[1];
    let v = t.as_slice().expect("contiguous");
    let a = Tensor::new(v[..at * cols].to_vec(), &[at, cols]).expect("head");
    let b = Tensor::new(v[at * cols..].to_vec(), &[N - at, cols]).expect("tail");
    (a, b)
}

#[test]
fn split_is_bit_identical_to_a_hand_split_explicit_validation() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    let (s, at) = (0.25f32, 7usize);
    let (xt, xv) = manual_split(&x, at);
    let (yt, yv) = manual_split(&y, at);
    let cfg = || FitConfig::new(3, 3).shuffle(true);

    crate::manual_seed(SEED);
    let mut m1 = compiled(mlp(2), sgd(), Loss::Mse);
    let a = m1
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            cfg().validation_split(s),
            None,
            &mut [],
            &[],
        )
        .expect("split");
    crate::manual_seed(SEED);
    let mut m2 = compiled(mlp(2), sgd(), Loss::Mse);
    let b = m2
        .fit_on_with_callbacks(Device::Cpu, &xt, &yt, cfg(), Some((&xv, &yv)), &mut [], &[])
        .expect("explicit");
    assert_eq!(a.val_loss.len(), 3);
    assert!(same_class(&a.loss, &b.loss), "{:?} / {:?}", a.loss, b.loss);
    assert!(
        same_class(&a.val_loss, &b.val_loss),
        "{:?} / {:?}",
        a.val_loss,
        b.val_loss
    );
    assert!(same_class(&a.lr, &b.lr));
    assert_eq!(params_bits(&m1), params_bits(&m2), "最終パラメータ");

    // CrossEntropy × Adam（Tensor<i32> のラベル）でも同じ。
    let yc = labels(N, 3);
    let ycv = yc.as_slice().expect("contiguous");
    let ytc = Tensor::new(ycv[..at].to_vec(), &[at]).expect("yt");
    let yvc = Tensor::new(ycv[at..].to_vec(), &[N - at]).expect("yv");
    let build = || {
        compiled(
            mlp(3),
            Optimizer::Adam(AdamConfig::default()),
            Loss::CrossEntropy,
        )
    };
    crate::manual_seed(SEED);
    let mut m3 = build();
    let h1 = m3
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &yc,
            cfg().validation_split(s),
            None,
            &mut [],
            &[Metrics::Accuracy, Metrics::ConfusionMatrix],
        )
        .expect("ce split");
    crate::manual_seed(SEED);
    let mut m4 = build();
    let h2 = m4
        .fit_on_with_callbacks(
            Device::Cpu,
            &xt,
            &ytc,
            cfg(),
            Some((&xv, &yvc)),
            &mut [],
            &[Metrics::Accuracy, Metrics::ConfusionMatrix],
        )
        .expect("ce explicit");
    assert!(same_class(&h1.loss, &h2.loss));
    assert!(same_class(&h1.val_loss, &h2.val_loss));
    assert!(same_class(&h1.lr, &h2.lr), "{:?} / {:?}", h1.lr, h2.lr);
    // 分割で得た検証データから分類 metrics を集計する経路。混同行列の総和は検証件数（N - at）。
    assert_eq!(h1.val_metrics.len(), h2.val_metrics.len());
    assert!(!h1.val_metrics.is_empty());
    for (r1, r2) in h1.val_metrics.iter().zip(&h2.val_metrics) {
        assert_eq!(r1.num_classes, r2.num_classes);
        assert_eq!(r1.confusion_matrix, r2.confusion_matrix);
        assert_eq!(r1.accuracy.map(f32::to_bits), r2.accuracy.map(f32::to_bits));
        assert_eq!(
            r1.confusion_matrix
                .as_ref()
                .expect("confusion")
                .iter()
                .sum::<u64>(),
            (N - at) as u64,
            "検証側の件数"
        );
    }
    assert_eq!(params_bits(&m3), params_bits(&m4));
}

#[test]
fn split_matches_the_cpu_fit_under_the_unified_composite_judgment() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    for (shuffle, drop_last) in [(false, false), (true, false), (false, true)] {
        let cfg = || {
            FitConfig::new(2, 3)
                .shuffle(shuffle)
                .drop_last(drop_last)
                .validation_split(0.25)
        };
        crate::manual_seed(SEED);
        let mut host = compiled(mlp(2), sgd(), Loss::Mse);
        let h = host
            .fit_with_callbacks(&x, &y, cfg(), None, &mut [])
            .expect("host");
        crate::manual_seed(SEED);
        let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
        let d = dev
            .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg(), None, &mut [], &[])
            .expect("fit_on");
        let tag = format!("shuffle={shuffle} drop_last={drop_last}");
        assert_eq!(h.val_loss.len(), 2, "{tag}");
        assert!(
            close(&h.val_loss, &d.val_loss),
            "{tag}: {:?} / {:?}",
            h.val_loss,
            d.val_loss
        );
        assert!(
            close(&h.loss, &d.loss),
            "{tag}: {:?} / {:?}",
            h.loss,
            d.loss
        );
    }
}

/// 検証側が 4 行・バッチ 3 になる構成（16 行・split 0.25）で、`drop_last` の有無にかかわらず
/// 検証側の端数バッチ（末尾 1 行）を含む `val_loss` が CPU 版と一致することを固定する。
/// 設計記録 §4（検証時のバッチ分割と集計を CPU 版と揃える）の対応。
#[test]
fn split_validation_remainder_batch_matches_the_cpu_fit() {
    let _g = rng_lock();
    let n = 16;
    let x = data(n, 4, 0.1);
    let y = data(n, 2, 0.2);
    for drop_last in [false, true] {
        let cfg = || {
            FitConfig::new(2, 3)
                .shuffle(false)
                .drop_last(drop_last)
                .validation_split(0.25)
        };
        crate::manual_seed(SEED);
        let mut host = compiled(mlp(2), sgd(), Loss::Mse);
        let h = host
            .fit_with_callbacks(&x, &y, cfg(), None, &mut [])
            .expect("host");
        crate::manual_seed(SEED);
        let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
        let d = dev
            .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg(), None, &mut [], &[])
            .expect("fit_on");
        let tag = format!("drop_last={drop_last}");
        assert_eq!(h.val_loss.len(), 2, "{tag}");
        assert!(
            close(&h.val_loss, &d.val_loss),
            "{tag}: {:?} / {:?}",
            h.val_loss,
            d.val_loss
        );
        assert!(
            close(&h.loss, &d.loss),
            "{tag}: {:?} / {:?}",
            h.loss,
            d.loss
        );
    }
}

#[test]
fn early_stopping_on_val_loss_accepts_the_split_and_matches_the_cpu_fit() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    // min_delta が極端に大きく、2 epoch 目以降は改善しない → 離散結果が浮動小数の揺れに依らない。
    let make = || {
        vec![Callback::EarlyStopping(
            EarlyStopping::new(1)
                .monitor(Monitor::ValLoss)
                .min_delta(1.0e6)
                .unwrap(),
        )]
    };
    let cfg = || FitConfig::new(5, 3).shuffle(false).validation_split(0.25);
    let mut host = compiled(mlp(2), sgd(), Loss::Mse);
    let h = host
        .fit_with_callbacks(&x, &y, cfg(), None, &mut make())
        .expect("host");
    let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
    let d = dev
        .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg(), None, &mut make(), &[])
        .expect("fit_on（ValLoss の EarlyStopping と split）");
    // 決定記録 §4 (iii)・§10 (iii) の前提 1: 各 epoch の実測 val_loss が両経路で統一複合判定に合格する
    // （各 epoch の最良値の候補は host 側の val_loss と同じ列。両者が許容内なら候補も許容区間内）。
    assert_eq!(h.val_loss.len(), d.val_loss.len());
    assert!(
        close(&h.val_loss, &d.val_loss),
        "val_loss が一致しない: {:?} / {:?}",
        h.val_loss,
        d.val_loss
    );
    // 前提 2: 改善判定の f32 角点（許容区間の全角点）で結果が反転しない（EarlyStopping は呼び出しごとに
    // 最良値がリセットされるため +∞ から）。停止 epoch の比較は、この前提を確かめてから行う。
    assert_improvement_stable("EarlyStopping(val_loss, split)", &h.val_loss, None, 1.0e6);
    assert!(h.stopped_epoch.is_some(), "早期停止が起きる前提");
    assert_eq!(h.stopped_epoch, d.stopped_epoch);
    assert_eq!(h.val_loss.len(), d.val_loss.len());
}

#[test]
fn invalid_splits_return_the_existing_invalid_argument_before_unsupported() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    for s in [f32::NAN, -0.1, 1.0, 0.99] {
        let cfg = || FitConfig::new(1, 3).validation_split(s);
        let mut host = compiled(mlp(2), sgd(), Loss::Mse);
        let eh = host
            .fit_with_callbacks(&x, &y, cfg(), None, &mut [])
            .unwrap_err();
        let mut dev = compiled(mlp(2), sgd(), Loss::Mse);
        let w0 = params_bits(&dev);
        let ed = dev
            .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg(), None, &mut [], &[])
            .unwrap_err();
        assert!(
            matches!(ed, AutodiffError::InvalidArgument(_)),
            "s={s}: {ed:?}"
        );
        assert!(
            matches!(eh, AutodiffError::InvalidArgument(_)),
            "s={s}: {eh:?}"
        );
        assert!(
            format!("{ed:?}").contains("Sequential::fit_on_with_callbacks"),
            "{ed:?}"
        );
        assert_eq!(params_bits(&dev), w0, "s={s}: 拒否で重みが変わらない");
    }
    // 未対応モデル（SiLU）と不正な split の併用: 既存の InvalidArgument が先に返る（§6 の優先順位）。
    let mut m = compiled(
        Sequential::new()
            .add_linear(4, 6, 1)
            .unwrap()
            .add_silu()
            .add_linear(6, 2, 2)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 3).validation_split(1.0),
            None,
            &mut [],
            &[],
        )
        .unwrap_err();
    assert!(matches!(e, AutodiffError::InvalidArgument(_)), "{e:?}");
}

/// 自動分割（有効な正の `validation_split`）で x と y の行数が異なる場合は、未対応モデル（E1 の
/// `Unsupported`）より先に行数不一致の `InvalidArgument` が返ることを固定する（§6 の優先順位）。
#[test]
fn row_mismatch_with_a_valid_split_returns_invalid_argument_before_unsupported() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N - 2, 2, 0.2);
    let mut m = compiled(
        Sequential::new()
            .add_linear(4, 6, 1)
            .unwrap()
            .add_silu()
            .add_linear(6, 2, 2)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let w0 = params_bits(&m);
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 3).validation_split(0.25),
            None,
            &mut [],
            &[],
        )
        .unwrap_err();
    assert!(matches!(e, AutodiffError::InvalidArgument(_)), "{e:?}");
    assert_eq!(params_bits(&m), w0, "拒否で重みが変わらない");
}

#[test]
fn transfer_counts_equal_those_of_an_explicit_validation_of_the_same_rows() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    let at = 7usize;
    let (xt, xv) = manual_split(&x, at);
    let (yt, yv) = manual_split(&y, at);
    let cfg = || FitConfig::new(2, 3).shuffle(false);

    let split_counts = {
        let inj = Inject::new(recording_runner);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        m.fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            cfg().validation_split(0.25),
            None,
            &mut [],
            &[],
        )
        .expect("split");
        inj.counts.snap()
    };
    let explicit_counts = {
        let inj = Inject::new(recording_runner);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        m.fit_on_with_callbacks(Device::Cpu, &xt, &yt, cfg(), Some((&xv, &yv)), &mut [], &[])
            .expect("explicit");
        inj.counts.snap()
    };
    assert_eq!(split_counts, explicit_counts, "(H2D, D2H, 待ち)");
    // #4376 の等式: H2D = store 1 + 2·B_t·E + 2·B_v·E（学習 7 行・B=3 → 3 バッチ、検証 3 行 → 1 バッチ）。
    let (b_t, b_v, e) = (3usize, 1usize, 2usize);
    assert_eq!(split_counts.0, 1 + 2 * b_t * e + 2 * b_v * e);
}

/// 明示 validation と分割率の併用（公開 API が明記する契約）。有効な正の分割率は未対応モデル（E1 の
/// `Unsupported`）より先に `InvalidArgument` で拒否され、0.0／-0.0 は「分割なし」として明示 validation が
/// そのまま使われる（分割率なしの呼び出しと bit 一致）。
#[test]
fn explicit_validation_with_split_is_rejected_for_positive_and_used_for_zero() {
    let _g = rng_lock();
    let x = data(N, 4, 0.1);
    let y = data(N, 2, 0.2);
    let xv = data(3, 4, 0.3);
    let yv = data(3, 2, 0.4);

    // 有効な正の分割率 + 明示 validation: 未対応モデルでも InvalidArgument が先。重みは不変。
    let mut m = compiled(
        Sequential::new()
            .add_linear(4, 6, 1)
            .unwrap()
            .add_silu()
            .add_linear(6, 2, 2)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let w0 = params_bits(&m);
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 3).validation_split(0.25),
            Some((&xv, &yv)),
            &mut [],
            &[],
        )
        .unwrap_err();
    assert!(matches!(e, AutodiffError::InvalidArgument(_)), "{e:?}");
    assert!(format!("{e:?}").contains("併用できない"), "{e:?}");
    assert_eq!(params_bits(&m), w0, "拒否で重みが変わらない");

    // 対応モデルでも同様に拒否される。
    let mut m = compiled(mlp(2), sgd(), Loss::Mse);
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &x,
            &y,
            FitConfig::new(1, 3).validation_split(0.25),
            Some((&xv, &yv)),
            &mut [],
            &[],
        )
        .unwrap_err();
    assert!(matches!(e, AutodiffError::InvalidArgument(_)), "{e:?}");

    // 0.0 / -0.0: 分割なし扱い。明示 validation が使われ、分割率なしと bit 一致する。
    let cfg = || FitConfig::new(2, 3).shuffle(false);
    crate::manual_seed(SEED);
    let mut base = compiled(mlp(2), sgd(), Loss::Mse);
    let b = base
        .fit_on_with_callbacks(Device::Cpu, &x, &y, cfg(), Some((&xv, &yv)), &mut [], &[])
        .expect("baseline");
    assert_eq!(b.val_loss.len(), 2);
    for s in [0.0f32, -0.0f32] {
        crate::manual_seed(SEED);
        let mut m = compiled(mlp(2), sgd(), Loss::Mse);
        let h = m
            .fit_on_with_callbacks(
                Device::Cpu,
                &x,
                &y,
                cfg().validation_split(s),
                Some((&xv, &yv)),
                &mut [],
                &[],
            )
            .expect("zero split with explicit validation");
        assert!(same_class(&h.loss, &b.loss), "s={s}");
        assert!(same_class(&h.val_loss, &b.val_loss), "s={s}");
        assert_eq!(params_bits(&m), params_bits(&base), "s={s}");
    }
}
