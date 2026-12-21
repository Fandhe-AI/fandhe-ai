//! イシュー #4495: `fit_on` の E1 を LayerNorm・Embedding・MHA について CPU で解除したことの結合テスト
//! （決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 段階 3・§17 の #4495 の節）。
//!
//! # 構成
//! - (a) 受理する構成（A: Embedding→Linear→LayerNorm→Linear の CE、B: Embedding→LayerNorm→LayerNorm の
//!   系列 MSE、C: 先頭 LayerNorm→Linear→Linear の MSE、D: MHA→MHA の MSE）で、`fit_on(Device::Cpu)` が
//!   ホストの CPU `fit` と同じシード・同じデータで、`History`・実際の学習バッチ列・最終パラメータ・
//!   検証 logits を REQ-2 統一複合判定（`composite_close_f32`。tolerance は変えない）で満たす。
//!   shuffle なし・ありの両方、端数バッチ、検証つき・metrics つきを含める。
//! - (b) 離散結果（予測クラス・EarlyStopping の `stopped_epoch`）は `val_loss` や `predict` の合格から導かず、
//!   決定記録 §10 (iii) の前提（検証 logits の合格と首位の許容区間の分離）が成り立つ入力でだけ完全一致を要求する。
//! - (c) 拒否とエラーの対応表: ids の不正値・範囲外は `fit` と同じエラー、ホストが拒否する shape は同じ
//!   variant、ホストは通るがチェーンが受けない構成〈系列出力 × CE・MHA の混在・Adam〉は E1 の `Unsupported` で、
//!   E1 の拒否ではパラメータが bit 不変。
//!
//! # 範囲外（本テストが主張しないこと）
//! - `fit_on` の結線（バッチ処理・書き戻し）は、同一デバイスの Tape 参照との bit 一致を `tape_reference` 系で
//!   見る（チェーン直呼びの `train_step_chain_*_tests_4387・4388・4390・4491` と合わせて担う）。ホストの CPU `fit` とは
//!   REQ-2 判定で比べる。
//! - CUDA は #4510 で解放済み（実機テストは `fit_on_cuda_seq_tests_4510`）。Metal は #4521 で解除。ROCm は層フラグ false のまま拒否する。

use super::fit_on_cnn_tests_4494::ce_req2_allowed;
use super::fit_on_loop::{TRAIN_BATCH_LOG, TRAIN_STEP_LOSS_LOG, VAL_BATCH_LOG, ValBatchRecord};
use super::fit_on_loop_tests_4376::{
    compiled, labels, logits_composite_close, rng_lock, rows_have_separated_top, sgd,
};
use super::*;
use crate::compat::callbacks::EarlyStopping;
use crate::optim::AdamConfig;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

const VOCAB: usize = 9;
const SEED: u64 = 20261127;

/// 決定的な f32 データ（`[n, cols]` 以外の shape も指定できる）。
pub(super) fn fdata(shape: &[usize], salt: f32) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    let v = (0..n).map(|k| ((k as f32) * 0.37 + salt).sin()).collect();
    Tensor::new(v, shape).expect("fixture")
}

/// ids（f32 の整数値）`shape`。語彙 `VOCAB` の範囲内。
pub(super) fn ids(shape: &[usize], salt: usize) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    let v = (0..n)
        .map(|k| ((k * 5 + salt * 3 + 1) % VOCAB) as f32)
        .collect();
    Tensor::new(v, shape).expect("ids")
}

/// A: Embedding → Linear(ReLU) → LayerNorm → Linear（CE の分類）。
pub(super) fn model_a() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 6, None, 101)
        .unwrap()
        .add_linear(6, 8, 102)
        .unwrap()
        .add_relu()
        .add_layer_norm(8, 1e-5)
        .unwrap()
        .add_linear(8, 3, 103)
        .unwrap()
}

/// B: Embedding（padding_idx あり）→ LayerNorm → LayerNorm（系列出力の MSE）。
pub(super) fn model_b() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 4, Some(0), 111)
        .unwrap()
        .add_layer_norm(4, 1e-5)
        .unwrap()
        .add_layer_norm(4, 1e-3)
        .unwrap()
}

/// C: 先頭 LayerNorm → Linear(Tanh) → Linear（MSE）。
fn model_c() -> Sequential {
    Sequential::new()
        .add_layer_norm(5, 1e-5)
        .unwrap()
        .add_linear(5, 6, 121)
        .unwrap()
        .add_tanh()
        .add_linear(6, 2, 122)
        .unwrap()
}

/// A の ReLU を Sigmoid へ差し替えた形（#4606。CE）。
fn model_a_sigmoid() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 6, None, 101)
        .unwrap()
        .add_linear(6, 8, 102)
        .unwrap()
        .add_sigmoid()
        .add_layer_norm(8, 1e-5)
        .unwrap()
        .add_linear(8, 3, 103)
        .unwrap()
}

/// A の ReLU を GELU へ差し替えた形（#4606。CE）。
fn model_a_gelu() -> Sequential {
    Sequential::new()
        .add_embedding(VOCAB, 6, None, 101)
        .unwrap()
        .add_linear(6, 8, 102)
        .unwrap()
        .add_gelu()
        .add_layer_norm(8, 1e-5)
        .unwrap()
        .add_linear(8, 3, 103)
        .unwrap()
}

/// C の Tanh を Sigmoid へ差し替えた形（#4606。MSE）。
fn model_c_sigmoid() -> Sequential {
    Sequential::new()
        .add_layer_norm(5, 1e-5)
        .unwrap()
        .add_linear(5, 6, 121)
        .unwrap()
        .add_sigmoid()
        .add_linear(6, 2, 122)
        .unwrap()
}

/// C の Tanh を GELU へ差し替えた形（#4606。MSE）。
fn model_c_gelu() -> Sequential {
    Sequential::new()
        .add_layer_norm(5, 1e-5)
        .unwrap()
        .add_linear(5, 6, 121)
        .unwrap()
        .add_gelu()
        .add_linear(6, 2, 122)
        .unwrap()
}

/// D: MHA → MHA（MSE）。
fn model_d() -> Sequential {
    Sequential::new()
        .add_multihead_attention(4, 2, 131)
        .unwrap()
        .add_multihead_attention(4, 2, 132)
        .unwrap()
}

thread_local! {
    /// `run` の `device = true` が使うデバイス（既定 CPU。CUDA 実機テスト〈#4510〉と Metal 実機テスト
    /// 〈`mod metal`。#4521〉が切り替える。テストごとに別スレッドで動くため他のテストへ漏れない）。
    pub(super) static SEQ_TEST_DEVICE: std::cell::Cell<Device> = const { std::cell::Cell::new(Device::Cpu) };
}

pub(super) fn dev() -> Device {
    SEQ_TEST_DEVICE.with(|d| d.get())
}

/// 1 回の実行結果。
pub(super) struct Out {
    pub(super) history: History,
    pub(super) batches: Vec<Vec<u32>>,
    pub(super) val: Vec<ValBatchRecord>,
    pub(super) params: Vec<Tensor<f32>>,
    pub(super) step_losses: Vec<f32>,
    /// 学習後のモデル（`restore_best_weights` 適用後。predict を `fit_on` 後の実モデルで取る #4600）。
    pub(super) model: Sequential,
}

/// 同じシードで host の `fit` か `fit_on(SEQ_TEST_DEVICE。既定 CPU)` を 1 回走らせる。
#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: FitTarget>(
    device: bool,
    build: fn() -> Sequential,
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: Option<(&Tensor<f32>, &Tensor<T>)>,
    cfg: FitConfig,
    callbacks: &mut [Callback],
    metrics: &[Metrics],
) -> Result<Out, AutodiffError> {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    VAL_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_LOSS_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    crate::manual_seed(SEED);
    let mut model = compiled(build(), sgd(), loss);
    let r = if device {
        model.fit_on_with_callbacks(
            SEQ_TEST_DEVICE.with(|d| d.get()),
            x,
            y,
            cfg,
            val,
            callbacks,
            metrics,
        )
    } else {
        model.fit_with_metrics(x, y, cfg, val, callbacks, metrics)
    };
    let batches = TRAIN_BATCH_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let vals = VAL_BATCH_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let step_losses = TRAIN_STEP_LOSS_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    let history = r?;
    let params = model.trainable_parameters().into_iter().cloned().collect();
    Ok(Out {
        history,
        batches,
        val: vals,
        params,
        step_losses,
        model,
    })
}

pub(super) fn flat(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().expect("contiguous").to_vec()
}

pub(super) fn bits(ts: &[Tensor<f32>]) -> Vec<Vec<u32>> {
    ts.iter()
        .map(|t| flat(t).iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// host と device の比較結果。`Interfered` は他テストのグローバル RNG 消費で実バッチ列がそろわなかった
/// （比較の対象外。再試行する）。
enum Compared {
    Interfered,
    Done,
}

/// 両経路を走らせて REQ-2 判定で突き合わせる。判定に落ちたら panic（回帰を再試行で隠さない）。
#[allow(clippy::too_many_arguments)]
fn compare<T: FitTarget>(
    label: &str,
    build: fn() -> Sequential,
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: Option<(&Tensor<f32>, &Tensor<T>)>,
    cfg: FitConfig,
    metrics: &[Metrics],
) -> Compared {
    let host = run(false, build, loss, x, y, val, cfg, &mut [], metrics).expect("host fit");
    let dev = run(true, build, loss, x, y, val, cfg, &mut [], metrics).expect("fit_on");
    if host.batches != dev.batches {
        return Compared::Interfered;
    }
    assert!(!host.batches.is_empty(), "{label}: 学習バッチが 0 件");
    // History（loss・val_loss・lr・件数）。
    assert_eq!(host.history.loss.len(), dev.history.loss.len(), "{label}");
    for (a, b) in host.history.loss.iter().zip(&dev.history.loss) {
        assert!(composite_close_f32(*a, *b), "{label}: loss {a} / {b}");
    }
    assert_eq!(
        host.history.val_loss.len(),
        dev.history.val_loss.len(),
        "{label}"
    );
    for (a, b) in host.history.val_loss.iter().zip(&dev.history.val_loss) {
        assert!(composite_close_f32(*a, *b), "{label}: val_loss {a} / {b}");
    }
    assert_eq!(host.history.lr, dev.history.lr, "{label}");
    // 有限性: 学習が NaN に発散して比較がクラス一致に潜らないようにする。
    assert!(
        dev.history.loss.iter().all(|v| v.is_finite()),
        "{label}: loss が非有限 {:?}",
        dev.history.loss
    );
    assert!(dev.step_losses.iter().all(|v| v.is_finite()), "{label}");
    // 最終パラメータ。
    assert_eq!(host.params.len(), dev.params.len(), "{label}");
    for (i, (a, b)) in host.params.iter().zip(&dev.params).enumerate() {
        assert_eq!(a.shape(), b.shape(), "{label}: param {i} の形状");
        for (u, v) in flat(a).iter().zip(flat(b).iter()) {
            assert!(composite_close_f32(*u, *v), "{label}: param {i} {u} / {v}");
        }
    }
    // 検証バッチごとの logits（実際の検証 forward）。
    assert_eq!(host.val.len(), dev.val.len(), "{label}: 検証バッチ件数");
    for (k, (h, d)) in host.val.iter().zip(&dev.val).enumerate() {
        assert!(
            logits_composite_close(&h.logits, &d.logits),
            "{label}: 検証バッチ {k} の logits"
        );
        // 離散結果（予測クラス）: 首位の許容区間が分離しているバッチだけ完全一致を要求する（§10 (iii)）。
        if h.logits.shape().len() == 2 && rows_have_separated_top(&h.logits) {
            assert_eq!(h.classes, d.classes, "{label}: 検証バッチ {k} の予測クラス");
        }
    }
    // 観測（合否に使わない）: bit 一致した最終パラメータ数。
    let exact = bits(&host.params)
        .iter()
        .zip(bits(&dev.params).iter())
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "FIT_ON_SEQ_4495 {label}: params bit 一致 {exact}/{} 件・step 数 {}",
        host.params.len(),
        dev.step_losses.len()
    );
    Compared::Done
}

/// 他テストの RNG 消費による撮り直しを最大 8 回許す。
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_retry<T: FitTarget>(
    label: &str,
    build: fn() -> Sequential,
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: Option<(&Tensor<f32>, &Tensor<T>)>,
    cfg: FitConfig,
    metrics: &[Metrics],
) {
    let _g = rng_lock();
    for _ in 0..8 {
        if matches!(
            compare(label, build, loss, x, y, val, cfg, metrics),
            Compared::Done
        ) {
            return;
        }
    }
    panic!("{label}: 8 回撮り直しても学習バッチ列がそろわなかった");
}

// ---------------------------------------------------------------- (a) 受理する構成

#[test]
pub(super) fn a_embedding_linear_layer_norm_linear_ce_matches_host_fit() {
    let x = ids(&[11], 0);
    let xv = ids(&[6], 1);
    let (y, yv) = (labels(11, 3), labels(6, 3));
    for shuffle in [false, true] {
        let cfg = FitConfig::new(3, 4).shuffle(shuffle);
        compare_retry(
            "A",
            model_a,
            Loss::CrossEntropy,
            &x,
            &y,
            Some((&xv, &yv)),
            cfg,
            &[Metrics::Accuracy],
        );
    }
    // drop_last と検証なし。
    compare_retry(
        "A-drop_last",
        model_a,
        Loss::CrossEntropy,
        &x,
        &y,
        None,
        FitConfig::new(2, 4).drop_last(true),
        &[],
    );
}

#[test]
pub(super) fn b_embedding_layer_norm_sequence_mse_matches_host_fit() {
    let x = ids(&[11, 3], 2);
    let xv = ids(&[6, 3], 3);
    let (y, yv) = (fdata(&[11, 3, 4], 0.2), fdata(&[6, 3, 4], 0.3));
    for shuffle in [false, true] {
        compare_retry(
            "B",
            model_b,
            Loss::Mse,
            &x,
            &y,
            Some((&xv, &yv)),
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

#[test]
pub(super) fn c_first_layer_norm_linear_mse_matches_host_fit() {
    let x = fdata(&[11, 5], 0.1);
    let xv = fdata(&[6, 5], 0.7);
    let (y, yv) = (fdata(&[11, 2], 0.2), fdata(&[6, 2], 0.3));
    for shuffle in [false, true] {
        compare_retry(
            "C",
            model_c,
            Loss::Mse,
            &x,
            &y,
            Some((&xv, &yv)),
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

#[test]
pub(super) fn c_rank3_first_layer_norm_sequence_mse_matches_host_fit() {
    // 先頭 LayerNorm の rank 3 入力は、直後の Linear をホストが拒否するため LayerNorm だけのモデルで見る。
    fn only_ln() -> Sequential {
        Sequential::new().add_layer_norm(4, 1e-5).unwrap()
    }
    let x = fdata(&[10, 3, 4], 0.4);
    let y = fdata(&[10, 3, 4], 0.5);
    compare_retry(
        "C-rank3",
        only_ln,
        Loss::Mse,
        &x,
        &y,
        None,
        FitConfig::new(2, 4),
        &[],
    );
}

#[test]
pub(super) fn d_mha_mha_mse_matches_host_fit() {
    let x = fdata(&[11, 3, 4], 0.1);
    let xv = fdata(&[6, 3, 4], 0.7);
    let (y, yv) = (fdata(&[11, 3, 4], 0.2), fdata(&[6, 3, 4], 0.3));
    for shuffle in [false, true] {
        compare_retry(
            "D",
            model_d,
            Loss::Mse,
            &x,
            &y,
            Some((&xv, &yv)),
            FitConfig::new(3, 4).shuffle(shuffle),
            &[],
        );
    }
}

/// (b) EarlyStopping の `stopped_epoch` は、`val_loss` の REQ-2 合格だけでなく実際の判断（改善の有無）を
/// host と device で直接比べる。両経路の val_loss 列が REQ-2 で一致し、かつ改善判定の列が一致するとき、
/// 停止 epoch も一致する（判断の分岐が許容幅の内側にまたがる入力では比較しない）。
#[test]
pub(super) fn early_stopping_decision_matches_host_for_embedding_model() {
    let _g = rng_lock();
    let x = ids(&[11], 0);
    let xv = ids(&[6], 1);
    let (y, yv) = (labels(11, 3), labels(6, 3));
    let cfg = FitConfig::new(6, 4);
    let mut cb_h = [Callback::EarlyStopping(EarlyStopping::new(1))];
    let mut cb_d = [Callback::EarlyStopping(EarlyStopping::new(1))];
    let h = run(
        false,
        model_a,
        Loss::CrossEntropy,
        &x,
        &y,
        Some((&xv, &yv)),
        cfg,
        &mut cb_h,
        &[],
    )
    .unwrap();
    let d = run(
        true,
        model_a,
        Loss::CrossEntropy,
        &x,
        &y,
        Some((&xv, &yv)),
        cfg,
        &mut cb_d,
        &[],
    )
    .unwrap();
    // shuffle は無効（`FitConfig` の既定）で、バッチ列は乱数に依らず決まる。実バッチ列の不一致を
    // 「他テストの RNG 消費」とみなして正常 return すると、片方が早く停止する EarlyStopping の回帰を
    // 見逃す。全 epoch 分の `TRAIN_BATCH_LOG` は停止 epoch が違えば長さが違うため、全体の一致は求めず、
    // 両経路が実際に走った共通 epoch の入力列（バッチごとの添字）を比べる。
    assert!(!h.batches.is_empty() && !d.batches.is_empty());
    let common = h.batches.len().min(d.batches.len());
    assert_eq!(
        h.batches[..common],
        d.batches[..common],
        "共通 epoch の学習バッチ列（入力列）が両経路で一致しない"
    );
    // 改善判定（min_delta = 0・patience = 1）の列。
    let improves = |v: &[f32]| -> Vec<bool> {
        let mut best = f32::INFINITY;
        v.iter()
            .map(|x| {
                let better = *x < best;
                if better {
                    best = *x;
                }
                better
            })
            .collect()
    };
    let n = h.history.val_loss.len().min(d.history.val_loss.len());
    assert!(n > 0);
    // 共通 epoch の val_loss は REQ-2 判定で一致する。
    for (a, b) in h.history.val_loss[..n].iter().zip(&d.history.val_loss[..n]) {
        assert!(composite_close_f32(*a, *b), "val_loss {a} / {b}");
    }
    // 共通 epoch の改善判定が一致するなら、実行 epoch 数（val_loss の件数）と停止 epoch も一致しなければ
    // ならない（一方だけが早く止まる回帰をここで検出する）。判定が許容幅の内側で分かれた入力だけは
    // 比較せず記録にとどめる。
    if improves(&h.history.val_loss[..n]) == improves(&d.history.val_loss[..n]) {
        assert_eq!(
            h.history.val_loss.len(),
            d.history.val_loss.len(),
            "実行 epoch 数が両経路で異なる"
        );
        assert_eq!(h.history.stopped_epoch, d.history.stopped_epoch);
        assert_eq!(
            h.batches, d.batches,
            "実行 epoch 数が同じなのにバッチ列が異なる"
        );
    } else {
        eprintln!(
            "FIT_ON_SEQ_4495 early_stopping: 改善判定が分かれたため停止 epoch は記録のみ host {:?} / dev {:?}",
            h.history.stopped_epoch, d.history.stopped_epoch
        );
    }
}

// ---------------------------------------------------------------- 葉の順序・写像

#[test]
fn leaf_order_maps_every_model_onto_chain_nodes() {
    use super::fit_on_loop::{chain_layers, chain_nodes};
    for (name, model) in [
        ("A", model_a()),
        ("B", model_b()),
        ("C", model_c()),
        ("D", model_d()),
        // Flatten（パラメータなし）を挟む MHA 列（#4536）。
        (
            "E",
            Sequential::new()
                .add_embedding(VOCAB, 4, None, 1)
                .unwrap()
                .add_multihead_attention(4, 2, 2)
                .unwrap()
                .add_flatten(1, 2)
                .add_linear(12, 3, 3)
                .unwrap(),
        ),
    ] {
        let plan = model.fit_on_layer_plan("ctx").expect("plan");
        let nodes = plan.nodes.as_ref().expect("node plan");
        let tape = crate::tape_for(Device::Cpu).unwrap();
        let store = model.init_fit_on_param_store(&tape, &plan).expect("store");
        let leaves = store.snapshot_resident_params(&tape.0).unwrap();
        assert_eq!(leaves.len(), model.trainable_parameters().len(), "{name}");
        assert!(chain_nodes(nodes, &leaves).is_some(), "{name}");
        // Flatten を含む計画は eval チェーンの層記述へ写せない（E1 が検証データ付きを拒否する）。
        assert_eq!(
            chain_layers(nodes, &leaves).is_some(),
            name != "E",
            "{name}"
        );
        // 1 つ余らせる・足りなくすると写像は None（過不足は内部契約違反として検出される）。
        assert!(chain_nodes(nodes, &leaves[1..]).is_none(), "{name}");
        // P5 の公開入口は変わらず拒否する。
        assert!(
            matches!(
                model.init_device_param_store(&tape),
                Err(BackendError::Unsupported(_))
            ),
            "{name}"
        );
    }
}

// ---------------------------------------------------------------- (c) 拒否とエラーの対応表

pub(super) fn params_bits_of(m: &Sequential) -> Vec<Vec<u32>> {
    bits(
        &m.trainable_parameters()
            .into_iter()
            .cloned()
            .collect::<Vec<_>>(),
    )
}

pub(super) fn norm(e: AutodiffError) -> String {
    format!("{e:?}").replace("Sequential::fit_on:", "Sequential::fit:")
}

/// 不正な ids は host の `fit` と同じ variant・同じ文言のエラー（同じバッチ位置）。
#[test]
fn invalid_ids_error_like_the_host_fit() {
    let y = labels(6, 3);
    for bad in [1.5f32, -1.0, f32::NAN, f32::INFINITY, VOCAB as f32, 3.0e9] {
        let mut v: Vec<f32> = (0..6).map(|k| (k % VOCAB) as f32).collect();
        v[4] = bad;
        let x = Tensor::new(v, &[6]).unwrap();
        let cfg = FitConfig::new(1, 3);
        let h = compiled(model_a(), sgd(), Loss::CrossEntropy).fit(&x, &y, cfg);
        let mut m = compiled(model_a(), sgd(), Loss::CrossEntropy);
        let before = params_bits_of(&m);
        let d = m.fit_on(Device::Cpu, &x, &y, cfg);
        assert_eq!(
            norm(h.expect_err("host")),
            norm(d.expect_err("device")),
            "bad id {bad}"
        );
        assert_eq!(params_bits_of(&m), before, "E2: パラメータ不変 ({bad})");
    }
}

/// ホストが拒否する shape は、host の `fit` と同じ variant。
#[test]
fn host_rejected_shapes_return_the_host_error() {
    // 系列の Embedding の直後の Linear は、ホストの Linear が rank 3 を拒否する（RankMismatch）。
    fn emb_linear() -> Sequential {
        Sequential::new()
            .add_embedding(VOCAB, 4, None, 1)
            .unwrap()
            .add_linear(4, 2, 2)
            .unwrap()
    }
    let x = ids(&[6, 3], 0);
    let y = fdata(&[6, 3, 2], 0.1);
    let cfg = FitConfig::new(1, 3);
    let h = compiled(emb_linear(), sgd(), Loss::Mse).fit(&x, &y, cfg);
    let d = compiled(emb_linear(), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y, cfg);
    let (h, d) = (h.expect_err("host"), d.expect_err("device"));
    assert!(matches!(h, AutodiffError::Shape(_)), "{h:?}");
    assert_eq!(norm(h), norm(d));

    // LayerNorm の幅と x の最終軸の不一致。
    let x = fdata(&[6, 4], 0.1);
    let y = fdata(&[6, 2], 0.2);
    let h = compiled(model_c(), sgd(), Loss::Mse).fit(&x, &y, cfg);
    let d = compiled(model_c(), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y, cfg);
    assert!(matches!(h.expect_err("host"), AutodiffError::Shape(_)));
    assert!(matches!(d.expect_err("device"), AutodiffError::Shape(_)));

    // MHA は rank 3 が必要。
    let x = fdata(&[6, 4], 0.1);
    let y = fdata(&[6, 4], 0.2);
    let h = compiled(model_d(), sgd(), Loss::Mse).fit(&x, &y, cfg);
    let d = compiled(model_d(), sgd(), Loss::Mse).fit_on(Device::Cpu, &x, &y, cfg);
    assert!(h.is_err() && d.is_err());
}

/// ホストは通るがチェーンが受けない構成は E1 の `Unsupported`（store を作る前。パラメータは bit 不変）。
#[test]
fn chain_unsupported_configs_are_rejected_by_e1_before_any_write() {
    fn is_unsupported(e: &AutodiffError) -> bool {
        matches!(e, AutodiffError::Backend(BackendError::Unsupported(_)))
    }
    let cfg = FitConfig::new(1, 3);

    // 系列出力 × CrossEntropy（ids `[B, L]` → LayerNorm → `[B, L, D]`）。
    fn emb_ln() -> Sequential {
        Sequential::new()
            .add_embedding(VOCAB, 4, None, 1)
            .unwrap()
            .add_layer_norm(4, 1e-5)
            .unwrap()
    }
    let x = ids(&[6, 3], 0);
    let yi = labels(6, 4);
    let mut m = compiled(emb_ln(), sgd(), Loss::CrossEntropy);
    let before = params_bits_of(&m);
    let e = m.fit_on(Device::Cpu, &x, &yi, cfg).expect_err("seq × CE");
    assert!(is_unsupported(&e), "{e:?}");
    assert_eq!(params_bits_of(&m), before);

    // ids が rank 3 の Embedding。
    let x3 = ids(&[6, 3, 2], 0);
    let y3 = fdata(&[6, 3, 2, 4], 0.1);
    let mut m = compiled(emb_ln(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let e = m
        .fit_on(Device::Cpu, &x3, &y3, cfg)
        .expect_err("ids rank 3");
    assert!(is_unsupported(&e), "{e:?}");
    assert_eq!(params_bits_of(&m), before);

    // MHA × CE（意味論が未定）。
    let xm = fdata(&[6, 3, 4], 0.1);
    let mut m = compiled(model_d(), sgd(), Loss::CrossEntropy);
    let e = m.fit_on(Device::Cpu, &xm, &yi, cfg).expect_err("MHA × CE");
    assert!(is_unsupported(&e), "{e:?}");

    // Embedding → MHA → Linear（Flatten なし。#4536 で常駐チェーンは混在を受けるようになった）: E1 は通るが、
    // ホストの Linear は rank 3 を拒否する（`gemm_out_shape`）。ホストの `fit` と同じ `Shape` エラーを、
    // 最初の更新より前に返す（パラメータは bit 不変）。受け入れ形は Flatten(1, 2) を挟む
    // `fit_on_mha_mix_tests_4536` が担う。
    let mixed = || {
        Sequential::new()
            .add_embedding(VOCAB, 4, None, 1)
            .unwrap()
            .add_multihead_attention(4, 2, 2)
            .unwrap()
            .add_linear(4, 2, 3)
            .unwrap()
    };
    let (xi, yf) = (ids(&[6, 3], 0), fdata(&[6, 3, 2], 0.1));
    let h = compiled(mixed(), sgd(), Loss::Mse).fit(&xi, &yf, cfg);
    let mut m = compiled(mixed(), sgd(), Loss::Mse);
    let before = params_bits_of(&m);
    let e = m
        .fit_on(Device::Cpu, &xi, &yf, cfg)
        .expect_err("Embedding → MHA → Linear");
    assert!(matches!(e, AutodiffError::Shape(_)), "{e:?}");
    assert_eq!(norm(h.expect_err("host")), norm(e));
    assert_eq!(params_bits_of(&m), before);

    // MHA 列の範囲外は E1 の `Unsupported`（パラメータは bit 不変）: Flatten の次元・2 回目の Flatten・
    // Linear の Sigmoid。
    let mha_flat = |dims: (usize, usize), twice: bool, act_sigmoid: bool| {
        let mut s = Sequential::new()
            .add_embedding(VOCAB, 4, None, 1)
            .unwrap()
            .add_multihead_attention(4, 2, 2)
            .unwrap()
            .add_flatten(dims.0, dims.1);
        if twice {
            s = s.add_flatten(1, 2);
        }
        s = s.add_linear(12, 2, 3).unwrap();
        if act_sigmoid { s.add_sigmoid() } else { s }
    };
    for (name, model) in [
        ("Flatten(1, 3)", mha_flat((1, 3), false, false)),
        ("Flatten twice", mha_flat((1, 2), true, false)),
        ("Sigmoid Linear", mha_flat((1, 2), false, true)),
    ] {
        let mut m = compiled(model, sgd(), Loss::Mse);
        let before = params_bits_of(&m);
        let e = m
            .fit_on(Device::Cpu, &xi, &fdata(&[6, 2], 0.1), cfg)
            .expect_err(name);
        assert!(is_unsupported(&e), "{name}: {e:?}");
        assert_eq!(params_bits_of(&m), before, "{name}");
    }

    // MHA を含む計画 × Adam・AdamW は E1 が store 生成前に拒否する（#4490。`mha_train` の更新段が
    // SGD 専用）。Embedding・LayerNorm のノード版 Adam は下の
    // `adam_family_node_chain_matches_host_fit` が受理を固定する。
    for opt in [
        Optimizer::Adam(AdamConfig::default()),
        Optimizer::AdamW(crate::optim::AdamWConfig::default()),
    ] {
        let mut m = compiled(model_d(), opt, Loss::Mse);
        let before = params_bits_of(&m);
        let ym = fdata(&[6, 3, 4], 0.2);
        let e = m
            .fit_on(Device::Cpu, &xm, &ym, cfg)
            .expect_err("MHA × Adam");
        assert!(is_unsupported(&e), "{e:?}");
        assert!(format!("{e:?}").contains("SGD"), "{e:?}");
        assert_eq!(params_bits_of(&m), before);
    }

    // 検証データ側の rank も同じ検査を受ける。
    let mut m = compiled(emb_ln(), sgd(), Loss::Mse);
    let e = m
        .fit_on_with_callbacks(
            Device::Cpu,
            &ids(&[6, 3], 0),
            &fdata(&[6, 3, 4], 0.1),
            cfg,
            Some((&x3, &y3)),
            &mut [],
            &[],
        )
        .expect_err("validation ids rank 3");
    assert!(is_unsupported(&e), "{e:?}");
}

/// #4490: Embedding→Linear→LayerNorm→Linear のノード経路は Adam・AdamW でも `fit_on(Device::Cpu)` で学習でき、
/// 同じシードのホスト `fit` と REQ-2 統一複合判定で履歴・パラメータが合う（tolerance は不変）。
#[test]
fn adam_family_node_chain_matches_host_fit() {
    let _g = rng_lock();
    let x = ids(&[8], 0);
    let y = labels(8, 3);
    let cfg = FitConfig::new(3, 4);
    for (name, mk) in [
        (
            "Adam",
            (|| Optimizer::Adam(AdamConfig::default())) as fn() -> Optimizer,
        ),
        ("AdamW", || {
            Optimizer::AdamW(crate::optim::AdamWConfig::default())
        }),
    ] {
        crate::manual_seed(SEED);
        let mut dev = compiled(model_a(), mk(), Loss::CrossEntropy);
        let hd = dev.fit_on(Device::Cpu, &x, &y, cfg).expect(name);
        crate::manual_seed(SEED);
        let mut host = compiled(model_a(), mk(), Loss::CrossEntropy);
        let hh = host.fit(&x, &y, cfg).expect("host");
        let close = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(p, q)| composite_close_f32(*p, *q))
        };
        assert!(
            close(&hd.loss, &hh.loss),
            "{name}: {:?} / {:?}",
            hd.loss,
            hh.loss
        );
        let pd: Vec<f32> = dev
            .trainable_parameters()
            .iter()
            .flat_map(|t| flat(t))
            .collect();
        let ph: Vec<f32> = host
            .trainable_parameters()
            .iter()
            .flat_map(|t| flat(t))
            .collect();
        assert!(close(&pd, &ph), "{name}: パラメータが REQ-2 を満たさない");
        assert_ne!(pd, flat_all_initial(), "{name}: 学習で動いている");
    }
}

/// 学習前の初期パラメータ（同じシード・同じ構築順）。
fn flat_all_initial() -> Vec<f32> {
    crate::manual_seed(SEED);
    let m = compiled(model_a(), sgd(), Loss::CrossEntropy);
    m.trainable_parameters()
        .iter()
        .flat_map(|t| flat(t))
        .collect()
}

/// 解放していないデバイス（ROCm。CUDA は #4510 で解放済みのため対象外）は公開入口でも拒否する（`resolve_ops` が先に落ちても通す。
/// 拒否の本体は `fit_on_precheck_tests_4375` が純関数で固定している）。
#[test]
fn unopened_devices_never_reach_the_node_chain() {
    let x = ids(&[6], 0);
    let y = labels(6, 3);
    let mut m = compiled(model_a(), sgd(), Loss::CrossEntropy);
    let before = params_bits_of(&m);
    let r = m.fit_on(Device::Rocm(0), &x, &y, FitConfig::new(1, 3));
    assert!(r.is_err());
    assert_eq!(params_bits_of(&m), before);
}

/// 感度確認: 入力 ids を 1 つ替えると結果が変わる（比較が「何を入れても通る」ものではないこと）。
#[test]
fn sensitivity_changing_one_id_changes_the_trained_params() {
    let _g = rng_lock();
    let y = labels(8, 3);
    let x0 = ids(&[8], 0);
    let mut v = flat(&x0);
    v[3] = ((v[3] as usize + 1) % VOCAB) as f32;
    let x1 = Tensor::new(v, &[8]).unwrap();
    let cfg = FitConfig::new(2, 4);
    let a = run(
        true,
        model_a,
        Loss::CrossEntropy,
        &x0,
        &y,
        None,
        cfg,
        &mut [],
        &[],
    )
    .unwrap();
    let b = run(
        true,
        model_a,
        Loss::CrossEntropy,
        &x1,
        &y,
        None,
        cfg,
        &mut [],
        &[],
    )
    .unwrap();
    assert_ne!(bits(&a.params), bits(&b.params));
}

// ---------------------------------------------------------------- 同一デバイスの Tape 参照（#4521）

/// Tape 参照経路が層ごとに組む演算。葉の消費数は Emb 1・Lin 2（重み・bias）・Ln 2（γ・β）・Mha 8
/// （q・k・v・out の各 重み・bias）・Tel 16（self_attn 8・linear1 2・linear2 2・norm1 2・norm2 2。
/// `named_parameters` の順）・Relu／Flatten 0（`trainable_parameters` の層順と同じ）。
#[derive(Clone, Copy)]
pub(super) enum RefLayer {
    Emb(Option<usize>),
    Lin,
    Relu,
    Sigmoid,
    Gelu,
    Ln(f32),
    Mha(usize),
    /// TransformerEncoderLayer（post-norm・FFN は ReLU・dropout なし。引数は head 数）。
    Tel(usize),
    Flatten,
}

/// Tape 参照の学習結果。`val` を渡したときだけ `val_loss`・`val_logits` が埋まる（#4523 持ち越し P2）。
pub(super) struct TapeRunResult {
    /// epoch ごとの加重平均 loss。
    pub(super) loss: Vec<f32>,
    pub(super) params: Vec<Tensor<f32>>,
    pub(super) batches: Vec<Vec<u32>>,
    /// 学習 step ごとの loss（`fit_on` の `TRAIN_STEP_LOSS_LOG` と同じ並び）。
    pub(super) step_loss: Vec<f32>,
    /// epoch 末の検証 loss（検証データなしなら空）。
    pub(super) val_loss: Vec<f32>,
    /// 検証バッチごとの logits（epoch 順・バッチ順）。
    pub(super) val_logits: Vec<Tensor<f32>>,
    /// epoch 末にホストへ戻した重み（`ModelCheckpoint`・`restore_best_weights` の期待値の元）。
    pub(super) epoch_params: Vec<Vec<Tensor<f32>>>,
}

/// 層列 `spec` を Tape の `Var` 演算で 1 回 forward する（参照経路の共通部。学習と検証の両方が使う）。
fn ref_forward_spec<'t>(
    t: &'t crate::Tape,
    v: &[crate::Var<'t>],
    spec: &[RefLayer],
    xb: &Tensor<f32>,
) -> crate::Var<'t> {
    use crate::LinearVars;
    use fandhe_ai_autodiff::nn::MultiheadAttentionVars;
    let mut slot = 0;
    // 先頭が Emb のときは ids から始め、それ以外は入力 Var（勾配なし）から始める。
    let mut h = match spec.first() {
        Some(RefLayer::Emb(_)) => None,
        _ => Some(t.var_no_grad(xb)),
    };
    for l in spec {
        let cur = match (*l, h.take()) {
            (RefLayer::Emb(pad), None) => {
                let ids: Vec<i32> = flat(xb).iter().map(|f| *f as i32).collect();
                let ids = Tensor::new(ids, xb.shape()).expect("ids");
                slot += 1;
                v[slot - 1].embedding(&ids, pad).expect("embedding")
            }
            (_, None) => unreachable!("Embedding 以外の層は入力 Var を受ける"),
            (RefLayer::Emb(_), Some(_)) => unreachable!("Embedding は先頭だけ"),
            (RefLayer::Lin, Some(h)) => {
                slot += 2;
                h.matmul(&v[slot - 2])
                    .expect("matmul")
                    .add(&v[slot - 1])
                    .expect("bias")
            }
            (RefLayer::Relu, Some(h)) => h.relu(),
            // Var の演算だけを呼ぶ（チェーンの部品 `activation_forward_device_tracked` は使わない。#4606）。
            (RefLayer::Sigmoid, Some(h)) => h.sigmoid(),
            (RefLayer::Gelu, Some(h)) => h.gelu().expect("gelu"),
            (RefLayer::Ln(eps), Some(h)) => {
                slot += 2;
                h.layer_norm(Some(&v[slot - 2]), Some(&v[slot - 1]), eps)
                    .expect("layer_norm")
            }
            (RefLayer::Mha(heads), Some(h)) => {
                let lin = |i: usize| LinearVars {
                    weight: v[slot + i],
                    bias: Some(v[slot + i + 1]),
                };
                let mha = MultiheadAttentionVars::new(heads, lin(0), lin(2), lin(4), lin(6))
                    .expect("mha vars");
                slot += 8;
                mha.forward(&h, &h, &h, None, false).expect("mha forward")
            }
            (RefLayer::Tel(heads), Some(h)) => {
                let lin = |i: usize| LinearVars {
                    weight: v[slot + i],
                    bias: Some(v[slot + i + 1]),
                };
                let mha = MultiheadAttentionVars::new(heads, lin(0), lin(2), lin(4), lin(6))
                    .expect("mha vars");
                let eps = fandhe_ai_autodiff::nn::LAYER_NORM_DEFAULT_EPS;
                // MHA → 残差（skip が左辺）→ LayerNorm → FFN（reshape→matmul→add→ReLU→…）→ 残差 → LayerNorm。
                let attn = mha.forward(&h, &h, &h, None, false).expect("mha forward");
                let x1 = h
                    .add(&attn)
                    .expect("residual 1")
                    .layer_norm(Some(&v[slot + 12]), Some(&v[slot + 13]), eps)
                    .expect("norm1");
                let shape = x1.to_tensor().shape().to_vec();
                let rows: usize = shape[..2].iter().product();
                // FFN の Linear は `[B*L, 入力幅]` へ reshape してから matmul → bias（rank 3 の matmul を避ける）。
                let project = |x: &crate::Var<'t>, w: usize| {
                    let width = *x.to_tensor().shape().last().expect("rank >= 1");
                    x.reshape(&[rows, width])
                        .expect("reshape")
                        .matmul(&v[w])
                        .expect("matmul")
                        .add(&v[w + 1])
                        .expect("bias")
                };
                let activated = project(&x1, slot + 8).relu();
                let out = project(&activated, slot + 10)
                    .reshape(&shape)
                    .expect("reshape back");
                let y = x1
                    .add(&out)
                    .expect("residual 2")
                    .layer_norm(Some(&v[slot + 14]), Some(&v[slot + 15]), eps)
                    .expect("norm2");
                slot += 16;
                y
            }
            (RefLayer::Flatten, Some(h)) => h.flatten(1, 2).expect("flatten"),
        };
        h = Some(cur);
    }
    h.expect("pred")
}

/// 同一デバイス（`dev()`）の独立した Tape 参照経路で SGD 学習する。チェーンの部品を共有せず、
/// `DeviceParamStore::new` → `register_resident_leaves` → `Var` の演算 → `backward_device_param_store` →
/// `step_device_param_store` を公開入口のまま組む（決定記録 §10 (ii)(a)。#4378・`fit_on_cnn_tests_4494::ref_run`
/// と同じ方式。MHA は `MultiheadAttentionVars`、Embedding は `Var::embedding` を使う）。
/// `val` を渡すと epoch 末に、ホストへ戻した重みで別 store を作って検証 loss・logits を求める（学習 store は
/// 読み取り専用。`fit_on_cnn_tests_4494::ref_run` と同じ方式。#4523 持ち越し P2）。`None` なら学習の結線だけを比べる。
#[allow(deprecated)] // `register_resident_leaves` は非推奨だが、独立した参照経路として意図的に使う。
pub(super) fn tape_reference<T: FitTarget>(
    build: fn() -> Sequential,
    spec: &[RefLayer],
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: Option<(&Tensor<f32>, &Tensor<T>)>,
    cfg: FitConfig,
) -> TapeRunResult {
    use crate::data::{DataLoader, DataLoaderConfig, TensorDataset};
    use fandhe_ai_autodiff::optim::DeviceParamStore;
    crate::manual_seed(SEED);
    let model = build();
    let device = dev();
    let tape = crate::tape_for(device).expect("tape_for");
    let params = model.trainable_parameters();
    let mut store = DeviceParamStore::new(&tape.0, &params).expect("store");
    let ds = (
        TensorDataset::new(x.clone()).expect("ds"),
        TensorDataset::new(y.clone()).expect("ds"),
    );
    let loader = DataLoader::new(
        ds,
        DataLoaderConfig::new(cfg.batch_size)
            .shuffle(cfg.shuffle)
            .drop_last(cfg.drop_last),
    )
    .expect("loader");
    let sgd_cfg = SgdConfig::new(0.05);
    let mut out = TapeRunResult {
        loss: vec![],
        params: vec![],
        batches: vec![],
        step_loss: vec![],
        val_loss: vec![],
        val_logits: vec![],
        epoch_params: vec![],
    };
    for _ in 0..cfg.epochs {
        let (mut wsum, mut count) = (0.0f64, 0usize);
        for b in loader.iter() {
            let (xb, yb) = b.expect("batch");
            out.batches
                .push(flat(&xb).iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
            let n = xb.shape()[0];
            let t = crate::tape_for(device).expect("tape");
            let v = store.register_resident_leaves(&t.0).expect("leaves");
            let pred = ref_forward_spec(&t, &v, spec, &xb);
            let lv = T::loss_for(loss, &t, &pred, &yb).expect("loss_for");
            let l = lv.to_tensor().get(&[]).expect("scalar");
            out.step_loss.push(l);
            wsum += l as f64 * n as f64;
            count += n;
            let g = t
                .backward_device_param_store(&lv, &store)
                .expect("backward");
            t.step_device_param_store(&mut store, &g, &sgd_cfg)
                .expect("step");
        }
        out.loss.push((wsum / count as f64) as f32);
        let synced = tape
            .sync_device_param_store_to_host(&store)
            .expect("sync_to_host");
        if let Some((xv, yv)) = val {
            let refs: Vec<&Tensor<f32>> = synced.iter().collect();
            let vstore_src = DeviceParamStore::new(&tape.0, &refs).expect("vstore");
            let vds = (
                TensorDataset::new(xv.clone()).expect("ds"),
                TensorDataset::new(yv.clone()).expect("ds"),
            );
            let vloader =
                DataLoader::new(vds, DataLoaderConfig::new(cfg.batch_size)).expect("vloader");
            let (mut vw, mut vc) = (0.0f64, 0usize);
            for b in &vloader {
                let (xb, yb) = b.expect("vbatch");
                let n = xb.shape()[0];
                let mut vs = super::fit_on_cnn_tests_4494::vstore_src_clone(&vstore_src, &tape);
                let t = crate::tape_for(device).expect("tape");
                let vars = vs.register_resident_leaves(&t.0).expect("vleaves");
                let pred = ref_forward_spec(&t, &vars, spec, &xb);
                let lv = T::loss_for(loss, &t, &pred, &yb).expect("loss_for");
                vw += lv.to_tensor().get(&[]).expect("scalar") as f64 * n as f64;
                vc += n;
                out.val_logits.push(pred.to_tensor().contiguous());
            }
            out.val_loss.push((vw / vc as f64) as f32);
        }
        out.epoch_params.push(synced);
    }
    out.params = tape
        .sync_device_param_store_to_host(&store)
        .expect("sync_to_host");
    out
}

/// bit 一致（NaN はクラス一致）で 2 つの f32 列を比べる。
pub(super) fn same_bits_or_both_nan(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// `fit_on`（`dev()`）と同一デバイスの Tape 参照を、同じシード・同じデータで走らせて bit 一致で突き合わせる
/// （決定記録 §10 (ii)(a)。`History.loss`・最終パラメータ・実際の学習バッチ列）。判定は緩めない: bit 不一致が
/// 出たら実測を記録してから所有者の決定で REQ-2 統一複合判定へ切り替える（承認記録の決定 2・3）。
/// `req2` が true のときだけ浮動小数点値（loss・パラメータ）を bit 一致または REQ-2 統一複合判定
/// （`composite_close_f32`。tolerance・判定式は不変）で比べる。CE の Metal（Apple M4 実測で bit 不一致）に限る適用で、
/// 決定 2（#4361 issuecomment-7088709078）に基づく。バッチ列・件数は常に完全一致。
/// 他テストの RNG 消費で実バッチ列がそろわないときだけ撮り直す（最大 8 回）。
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_tape_retry<T: FitTarget>(
    label: &str,
    build: fn() -> Sequential,
    spec: &[RefLayer],
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    cfg: FitConfig,
    req2: bool,
) {
    let eq = |a: f32, b: f32| same_bits_or_both_nan(a, b) || (req2 && composite_close_f32(a, b));
    let _g = rng_lock();
    for _ in 0..8 {
        let (mut total, mut mismatch, mut max_abs) = (0usize, 0usize, 0f64);
        let dev_run = run(true, build, loss, x, y, None, cfg, &mut [], &[]).expect("fit_on");
        let r = tape_reference(build, spec, loss, x, y, None, cfg);
        if dev_run.batches != r.batches {
            continue;
        }
        assert!(!r.batches.is_empty(), "{label}: 学習バッチが 0 件");
        assert_eq!(dev_run.history.loss.len(), r.loss.len(), "{label}");
        for (e, (a, b)) in dev_run.history.loss.iter().zip(&r.loss).enumerate() {
            total += 1;
            if !same_bits_or_both_nan(*a, *b) {
                mismatch += 1;
                max_abs = max_abs.max((f64::from(*a) - f64::from(*b)).abs());
            }
            assert!(eq(*a, *b), "{label}: epoch {e} loss {a} / {b}");
        }
        assert_eq!(dev_run.params.len(), r.params.len(), "{label}");
        for (i, (a, b)) in dev_run.params.iter().zip(&r.params).enumerate() {
            assert_eq!(a.shape(), b.shape(), "{label}: param {i} の形状");
            for (u, w) in flat(a).iter().zip(flat(b).iter()) {
                total += 1;
                if !same_bits_or_both_nan(*u, *w) {
                    mismatch += 1;
                    max_abs = max_abs.max((f64::from(*u) - f64::from(*w)).abs());
                }
                assert!(eq(*u, *w), "{label}: param {i} {u} / {w}");
            }
        }
        println!(
            "FIT_ON_SEQ_4495 tape {label}: elems={total} bit_mismatch={mismatch} max_abs_diff={max_abs:e} verdict={}",
            if req2 {
                "bit-or-composite"
            } else {
                "bit-exact"
            }
        );
        return;
    }
    panic!("{label}: 8 回撮り直しても学習バッチ列がそろわなかった");
}

/// 量ごとの bit 不一致件数・総数・最大絶対差・REQ-2 外れ件数の集計（#4606 の `FIT_ON_SEQ_4606` 行。全量を
/// 集計してから最後に assert する。1 つの外れで残りの測定が隠れないようにするため）。
#[derive(Default)]
struct Tally {
    total: usize,
    bit_mismatch: usize,
    req2_fail: usize,
    max_abs: f64,
}

impl Tally {
    fn add(&mut self, a: f32, b: f32) {
        self.total += 1;
        if !same_bits_or_both_nan(a, b) {
            self.bit_mismatch += 1;
            self.max_abs = self.max_abs.max((f64::from(a) - f64::from(b)).abs());
            if !composite_close_f32(a, b) {
                self.req2_fail += 1;
            }
        }
    }

    fn add_all(&mut self, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "要素数が一致しない");
        for (u, w) in a.iter().zip(b) {
            self.add(*u, *w);
        }
    }

    /// `req2` が偽なら bit 不一致が 0、真なら REQ-2 外れが 0 のときだけ合格。
    fn ok(&self, req2: bool) -> bool {
        if req2 {
            self.req2_fail == 0
        } else {
            self.bit_mismatch == 0
        }
    }
}

/// 学習バッチ列・`history.loss`・`step_losses`・検証 loss・検証 logits・最終パラメータ・`predict`（CE は予測クラスも）を
/// `fit_on`（`dev()`）と同一デバイスの Tape 参照で比べる（#4606。`compare_tape_retry` は loss とパラメータだけを
/// 見るため、既存の判定を変えずに別の入口として足す）。浮動小数点値は bit 一致（NaN はクラス一致）で、`req2` が真の
/// ときだけ REQ-2 統一複合判定（`composite_close_f32`。tolerance・判定式は不変）。バッチ列・件数・予測クラスは
/// 完全一致（予測クラスは参照側の首位が分離している入力だけ。§10 (iii)）。bit 一致を外れたら構成・量・件数を
/// `FIT_ON_SEQ_4606` 行へ出して失敗にし、RULE-mlp-4393 §6 に従って所有者へ戻す（登録・緩和はしない）。
#[allow(clippy::too_many_arguments)]
fn compare_tape_full_retry<T: FitTarget>(
    label: &str,
    build: fn() -> Sequential,
    spec: &[RefLayer],
    loss: Loss,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    val: (&Tensor<f32>, &Tensor<T>),
    xp: &Tensor<f32>,
    cfg: FitConfig,
    req2: bool,
    ce: bool,
) {
    let _g = rng_lock();
    for _ in 0..8 {
        let d = run(true, build, loss, x, y, Some(val), cfg, &mut [], &[]).expect("fit_on");
        let r = tape_reference(build, spec, loss, x, y, Some(val), cfg);
        if d.batches != r.batches {
            continue;
        }
        assert!(!r.batches.is_empty(), "{label}: 学習バッチが 0 件");
        let mut rec: Vec<(&str, Tally)> = Vec::new();
        let mut t = Tally::default();
        assert_eq!(d.history.loss.len(), r.loss.len(), "{label}: loss 件数");
        t.add_all(&d.history.loss, &r.loss);
        rec.push(("loss", t));
        let mut t = Tally::default();
        assert_eq!(d.step_losses.len(), r.step_loss.len(), "{label}: step 件数");
        t.add_all(&d.step_losses, &r.step_loss);
        rec.push(("step_loss", t));
        let mut t = Tally::default();
        assert_eq!(
            d.history.val_loss.len(),
            r.val_loss.len(),
            "{label}: val 件数"
        );
        t.add_all(&d.history.val_loss, &r.val_loss);
        rec.push(("val_loss", t));
        let mut t = Tally::default();
        assert_eq!(d.val.len(), r.val_logits.len(), "{label}: 検証バッチ件数");
        for (a, b) in d.val.iter().zip(&r.val_logits) {
            assert_eq!(a.logits.shape(), b.shape(), "{label}: val logits 形状");
            t.add_all(&flat(&a.logits), &flat(b));
        }
        rec.push(("val_logits", t));
        let mut t = Tally::default();
        assert_eq!(d.params.len(), r.params.len(), "{label}: パラメータ本数");
        for (i, (a, b)) in d.params.iter().zip(&r.params).enumerate() {
            assert_eq!(a.shape(), b.shape(), "{label}: param {i} の形状");
            t.add_all(&flat(a), &flat(b));
        }
        rec.push(("final_params", t));
        // predict: fit_on 後のモデルと、参照の最終重みを載せた同じ構造のモデル。
        let mut refm = build();
        refm.apply_parameters(r.params.clone()).expect("apply");
        let pa = d.model.predict(xp).expect("predict");
        let pb = refm.predict(xp).expect("predict ref");
        assert_eq!(pa.shape(), pb.shape(), "{label}: predict 形状");
        let mut t = Tally::default();
        t.add_all(&flat(&pa), &flat(&pb));
        rec.push(("predict", t));
        let mut classes_ok = true;
        if ce && super::fit_on_parity_tests_4378::classes_decidable(&pa, &pb) {
            let c = *pa.shape().last().expect("shape");
            let arg = |v: &[f32]| -> Vec<usize> {
                v.chunks(c)
                    .map(|row| {
                        (0..c)
                            .max_by(|i, j| row[*i].total_cmp(&row[*j]))
                            .expect("row")
                    })
                    .collect()
            };
            classes_ok = arg(&flat(&pa)) == arg(&flat(&pb));
        }
        let mut all_ok = classes_ok;
        for (name, t) in &rec {
            println!(
                "FIT_ON_SEQ_4606 case={label} quantity={name} elems={} bit_mismatch={} max_abs_diff={:e} req2_fail={} verdict={}",
                t.total,
                t.bit_mismatch,
                t.max_abs,
                t.req2_fail,
                if t.bit_mismatch == 0 {
                    "bit-exact"
                } else if req2 && t.req2_fail == 0 {
                    "bit-or-composite"
                } else {
                    "FAIL"
                }
            );
            all_ok &= t.ok(req2);
        }
        println!("FIT_ON_SEQ_4606 case={label} quantity=predict_classes exact={classes_ok}");
        assert!(
            all_ok,
            "{label}: Tape 参照との一致を外れた（RULE-mlp-4393 §6: 所有者へ戻す。上の FIT_ON_SEQ_4606 行を参照）"
        );
        return;
    }
    panic!("{label}: 8 回撮り直しても学習バッチ列がそろわなかった");
}

fn only_ln_4() -> Sequential {
    Sequential::new().add_layer_norm(4, 1e-5).unwrap()
}

/// #4523 持ち越し P2: 検証つきの `fit_on` が、検証を拡張した Tape 参照と `val_loss`・検証 logits・epoch ごとの重みまで
/// 一致する。参照側の検証データを 1 行変えると不一致になること（感度）も確かめる。`dev()` を差し替えた
/// Metal 版は `fit_on_parity_tests_4523` の Metal 行が回す。
pub(super) fn a_with_validation_matches_tape_reference() {
    // CE は CPU では bit 一致のまま。CPU 以外（Metal・CUDA）は bit 一致または REQ-2 統一複合判定（`a_matches_tape_reference` と同じ）。
    // 根拠: 承認記録 #4361 issuecomment-7088709078 の決定 2、実測は M4 で `val_loss 0.94240046 / 0.9424005`
    // （所有者承認。RULE-cnn-transformer-4523 §6）。離散結果（バッチ列・件数）は完全一致のまま。
    a_with_validation_matches_tape_reference_with(ce_req2_allowed(dev()));
}

/// `req2` は既定 false（bit 一致）。true にしてよいのは、同じ機材・構成の実測と人間承認が決定記録にあるときだけ（RULE 3・6）。
pub(super) fn a_with_validation_matches_tape_reference_with(req2: bool) {
    use RefLayer::*;
    let spec = [Emb(None), Lin, Relu, Ln(1e-5), Lin];
    let (x, y) = (ids(&[11], 0), labels(11, 3));
    let (xv, yv) = (ids(&[6], 3), labels(6, 3));
    let cfg = FitConfig::new(3, 4);
    let eq = |a: f32, b: f32| same_bits_or_both_nan(a, b) || (req2 && composite_close_f32(a, b));
    let _g = rng_lock();
    for _ in 0..8 {
        let d = run(
            true,
            model_a,
            Loss::CrossEntropy,
            &x,
            &y,
            Some((&xv, &yv)),
            cfg,
            &mut [],
            &[],
        )
        .expect("fit_on");
        let r = tape_reference(
            model_a,
            &spec,
            Loss::CrossEntropy,
            &x,
            &y,
            Some((&xv, &yv)),
            cfg,
        );
        if d.batches != r.batches {
            continue;
        }
        assert_eq!(d.history.val_loss.len(), r.val_loss.len());
        for (a, b) in d.history.val_loss.iter().zip(&r.val_loss) {
            assert!(eq(*a, *b), "val_loss {a} / {b}");
        }
        assert_eq!(d.step_losses.len(), r.step_loss.len());
        for (a, b) in d.step_losses.iter().zip(&r.step_loss) {
            assert!(eq(*a, *b), "step_loss {a} / {b}");
        }
        assert_eq!(d.val.len(), r.val_logits.len());
        for (a, b) in d.val.iter().zip(&r.val_logits) {
            for (u, w) in flat(&a.logits).iter().zip(flat(b).iter()) {
                assert!(eq(*u, *w), "val logits {u} / {w}");
            }
        }
        assert_eq!(r.epoch_params.len(), cfg.epochs);
        let last = r.epoch_params.last().expect("epoch_params");
        for (a, b) in last.iter().zip(&r.params) {
            assert_eq!(bits(std::slice::from_ref(a)), bits(std::slice::from_ref(b)));
        }
        // 感度: 検証データを替えた参照は val_loss が変わる。
        let xv2 = ids(&[6], 5);
        let r2 = tape_reference(
            model_a,
            &spec,
            Loss::CrossEntropy,
            &x,
            &y,
            Some((&xv2, &yv)),
            cfg,
        );
        assert!(
            r.val_loss
                .iter()
                .zip(&r2.val_loss)
                .any(|(a, b)| !same_bits_or_both_nan(*a, *b)),
            "検証データを替えても val_loss が変わらない（参照が検証を見ていない）"
        );
        return;
    }
    panic!("8 回撮り直しても学習バッチ列がそろわなかった");
}

#[test]
fn a_with_validation_fit_on_matches_the_same_device_tape_reference() {
    a_with_validation_matches_tape_reference();
}

/// `fit_on` と同一デバイスの Tape 参照の bit 一致（#4521。CPU でも回し、Metal は `metal` モジュールが
/// `dev()` を差し替えて同じ本体を呼ぶ）。
pub(super) fn a_matches_tape_reference() {
    use RefLayer::*;
    let (x, y) = (ids(&[11], 0), labels(11, 3));
    for shuffle in [false, true] {
        compare_tape_retry(
            "A-tape",
            model_a,
            &[Emb(None), Lin, Relu, Ln(1e-5), Lin],
            Loss::CrossEntropy,
            &x,
            &y,
            FitConfig::new(3, 4).shuffle(shuffle),
            // CE は CPU では bit 一致のまま。実測済みの GPU 機材キーだけ REQ-2（決定 2）。未登録機材は bit 一致。
            ce_req2_allowed(dev()),
        );
    }
}

pub(super) fn b_matches_tape_reference() {
    use RefLayer::*;
    let (x, y) = (ids(&[11, 3], 2), fdata(&[11, 3, 4], 0.2));
    for shuffle in [false, true] {
        compare_tape_retry(
            "B-tape",
            model_b,
            &[Emb(Some(0)), Ln(1e-5), Ln(1e-3)],
            Loss::Mse,
            &x,
            &y,
            FitConfig::new(3, 4).shuffle(shuffle),
            false,
        );
    }
}

pub(super) fn c_rank3_matches_tape_reference() {
    let (x, y) = (fdata(&[10, 3, 4], 0.4), fdata(&[10, 3, 4], 0.5));
    compare_tape_retry(
        "C-rank3-tape",
        only_ln_4,
        &[RefLayer::Ln(1e-5)],
        Loss::Mse,
        &x,
        &y,
        FitConfig::new(2, 4),
        false,
    );
}

pub(super) fn d_matches_tape_reference() {
    use RefLayer::*;
    let (x, y) = (fdata(&[11, 3, 4], 0.1), fdata(&[11, 3, 4], 0.2));
    for shuffle in [false, true] {
        compare_tape_retry(
            "D-tape",
            model_d,
            &[Mha(2), Mha(2)],
            Loss::Mse,
            &x,
            &y,
            FitConfig::new(3, 4).shuffle(shuffle),
            false,
        );
    }
}

#[test]
fn a_fit_on_matches_the_same_device_tape_reference() {
    a_matches_tape_reference();
}

#[test]
fn b_fit_on_matches_the_same_device_tape_reference() {
    b_matches_tape_reference();
}

#[test]
fn c_rank3_fit_on_matches_the_same_device_tape_reference() {
    c_rank3_matches_tape_reference();
}

#[test]
fn d_fit_on_matches_the_same_device_tape_reference() {
    d_matches_tape_reference();
}

/// #4606 のノード経路（Linear 直後の Sigmoid・GELU）の MSE で、同一デバイスの Tape 参照との比較を REQ-2 統一複合判定へ
/// 切り替えてよい（機材キー, case ラベル）。機材キーは `fit_on_parity_tests_4378::device_key` の書式。
/// 登録は所有者承認の 1 構成だけ（RULE-mlp-4393 §6）。tolerance 定数・判定式・他の登録表は不変。
///
/// 実測（2026-11-30・Mac mini Apple M4・測ったツリー `7179cb2ab`〈main + #4610 + #4611〉・
/// `--release --ignored --test-threads=1`）: `C-sigmoid-tape` の `final_params` 60 要素のうち 1 要素が bit 不一致、
/// 最大絶対誤差 5.820766091346741e-11（REQ-2 内）。loss・step_loss・val_loss・val_logits・predict・予測クラスは
/// bit 一致。3 回測って 3 回とも同じ。`C-gelu-tape` は bit 一致。
///
/// 所有者承認の記録: <https://github.com/Fandhe-AI/fandhe-ai/issues/4606#issuecomment-7267755361>。
///
/// 登録しないもの: `C-gelu-tape` と、4378 の Dense 経路 `act_*` の MSE 2 構成（いずれも bit 一致）。
/// CE（`A-*-tape`）は本表ではなく `CE_REQ2_MEASURED_KEYS` で判定する。
const REQ2_MEASURED_4606_NODE_MSE: &[(&str, &str)] = &[("metal:Apple M4", "C-sigmoid-tape")];

/// 登録表 `table` に（機材キー, ラベル）が完全一致で載っているか（純関数。CPU の CI で固定する）。
fn node_mse_req2_in(table: &[(&str, &str)], key: &str, label: &str) -> bool {
    table.contains(&(key, label))
}

/// 実行中のデバイスと case ラベルが登録表に当たるか。CPU は常に bit 一致。
fn node_mse_req2_allowed(device: Device, label: &str) -> bool {
    device != Device::Cpu
        && node_mse_req2_in(
            REQ2_MEASURED_4606_NODE_MSE,
            &super::fit_on_parity_tests_4378::device_key(device),
            label,
        )
}

/// #4606: Sigmoid・GELU の Linear 直後の活性化を含むノード経路（LayerNorm 先頭の MSE。Embedding 先頭の CE）を
/// 同一デバイスの Tape 参照と比べる。MSE は bit 一致（`REQ2_MEASURED_4606_NODE_MSE` の 1 構成だけ REQ-2）。CE は `CE_REQ2_MEASURED_KEYS` の機材だけ REQ-2。
/// Metal は `mod metal` が `dev()` を差し替えて同じ本体を呼ぶ。
pub(super) fn act_node_mse_matches_tape_reference() {
    use RefLayer::*;
    let (x, y) = (fdata(&[11, 5], 0.4), fdata(&[11, 2], 0.5));
    let (xv, yv) = (fdata(&[6, 5], 0.9), fdata(&[6, 2], 0.3));
    let xp = fdata(&[6, 5], 1.7);
    for (label, build, act) in [
        (
            "C-sigmoid-tape",
            model_c_sigmoid as fn() -> Sequential,
            Sigmoid,
        ),
        ("C-gelu-tape", model_c_gelu as fn() -> Sequential, Gelu),
    ] {
        compare_tape_full_retry(
            label,
            build,
            &[Ln(1e-5), Lin, act, Lin],
            Loss::Mse,
            &x,
            &y,
            (&xv, &yv),
            &xp,
            FitConfig::new(3, 4),
            node_mse_req2_allowed(dev(), label),
            false,
        );
    }
}

pub(super) fn act_node_ce_matches_tape_reference() {
    use RefLayer::*;
    let (x, y) = (ids(&[11], 0), labels(11, 3));
    let (xv, yv) = (ids(&[6], 3), labels(6, 3));
    let xp = ids(&[6], 7);
    for (label, build, act) in [
        (
            "A-sigmoid-tape",
            model_a_sigmoid as fn() -> Sequential,
            Sigmoid,
        ),
        ("A-gelu-tape", model_a_gelu as fn() -> Sequential, Gelu),
    ] {
        compare_tape_full_retry(
            label,
            build,
            &[Emb(None), Lin, act, Ln(1e-5), Lin],
            Loss::CrossEntropy,
            &x,
            &y,
            (&xv, &yv),
            &xp,
            FitConfig::new(3, 4),
            // CE は CPU では bit 一致のまま。実測済みの GPU 機材キーだけ REQ-2。未登録機材は bit 一致。
            ce_req2_allowed(dev()),
            true,
        );
    }
}

#[test]
fn node_mse_req2_table_is_exactly_the_owner_approved_entry() {
    assert_eq!(
        REQ2_MEASURED_4606_NODE_MSE,
        &[("metal:Apple M4", "C-sigmoid-tape")][..]
    );
    let t = REQ2_MEASURED_4606_NODE_MSE;
    assert!(node_mse_req2_in(t, "metal:Apple M4", "C-sigmoid-tape"));
    // 別の機材キー・別ラベル・部分一致は bit 一致側。
    assert!(!node_mse_req2_in(t, "metal:Apple M4 Max", "C-sigmoid-tape"));
    assert!(!node_mse_req2_in(t, "metal:Apple M4", "C-gelu-tape"));
    assert!(!node_mse_req2_in(t, "metal:unknown", "C-sigmoid-tape"));
    assert!(!node_mse_req2_in(
        t,
        "cuda:NVIDIA GB10:sm_121",
        "C-sigmoid-tape"
    ));
    assert!(!node_mse_req2_in(t, "metal:Apple M4", "C-sigmoid"));
    // CPU は表に当たらず bit 一致のまま。
    assert!(!node_mse_req2_allowed(Device::Cpu, "C-sigmoid-tape"));
}

#[test]
fn act_node_fit_on_matches_the_same_device_tape_reference() {
    act_node_mse_matches_tape_reference();
    act_node_ce_matches_tape_reference();
}

// ---------------------------------------------------------------- Metal 実機（#4521）

/// Metal 実機の結合テスト（`#[ignore]`。CI では実行しない）。CPU 版と同じ本体を `dev()` だけ Metal に
/// 差し替えて回し、ホストの CPU `fit` と REQ-2 統一複合判定（tolerance 不変）で比べる。離散結果は
/// §10 (iii) の前提が成り立つ入力でだけ完全一致を要求する（`compare` 内）。
/// 同一デバイスの Tape 参照との bit 一致（決定記録 §10 (ii)(a)）は `*_matches_tape_reference` が見る（実測は Mac 側）。
/// 実行: `cargo test -p fandhe-ai --release --lib fit_on_seq_layers_tests_4495::metal -- --ignored --nocapture --test-threads=1`
#[cfg(target_os = "macos")]
pub(super) mod metal {
    use super::*;
    use crate::compat::training::fit_on_parity_tests_4378::{
        DEVICE_LOCK, assert_default_gpu_settings, device_unavailable,
    };

    /// `dev()` を Metal にして `f` を回し、終わったら CPU に戻す。機材が無いときだけ判定不能として返す。
    pub(in crate::compat::training) fn on_metal(f: impl FnOnce()) {
        let _l = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert_default_gpu_settings();
        if let Some(reason) = device_unavailable(Device::Metal) {
            println!("FIT_ON_PARITY_STAGE23 device=metal verdict=undetermined reason={reason}");
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SEQ_TEST_DEVICE.with(|d| d.set(Device::Cpu));
            }
        }
        let _r = Reset;
        SEQ_TEST_DEVICE.with(|d| d.set(Device::Metal));
        f();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_embedding_linear_layer_norm_linear_ce_matches_host_fit() {
        on_metal(a_embedding_linear_layer_norm_linear_ce_matches_host_fit);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_embedding_layer_norm_sequence_mse_matches_host_fit() {
        on_metal(b_embedding_layer_norm_sequence_mse_matches_host_fit);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_first_layer_norm_linear_mse_matches_host_fit() {
        // `model_c` は Linear の後に Tanh を置く。Metal の Tanh は所有者決定（#4602）で E1 が訓練前に拒否するため、
        // Metal では LayerNorm だけの rank 3 構成だけを見る（Sigmoid・GELU は #4606 の `metal_node_activation_*`）。
        on_metal(c_rank3_first_layer_norm_sequence_mse_matches_host_fit);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_mha_mha_mse_matches_host_fit() {
        on_metal(d_mha_mha_mse_matches_host_fit);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_seq_layers_match_the_same_device_tape_reference() {
        // `model_c`（Tanh を含む）は Metal の E1 が拒否する（所有者決定 #4602）ため、LayerNorm だけの rank 3 構成で見る。
        on_metal(a_matches_tape_reference);
        on_metal(b_matches_tape_reference);
        on_metal(c_rank3_matches_tape_reference);
        on_metal(d_matches_tape_reference);
        // #4523 持ち越し P2: 検証つき（val_loss・検証 logits・step loss）も同一デバイス参照と比べる。
        on_metal(a_with_validation_matches_tape_reference);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_early_stopping_decision_matches_host_for_embedding_model() {
        on_metal(early_stopping_decision_matches_host_for_embedding_model);
    }

    /// #4606: Sigmoid・GELU のノード経路（LayerNorm 先頭の MSE）を同一デバイスの Tape 参照と比べる。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_node_activation_mse_matches_the_same_device_tape_reference() {
        on_metal(act_node_mse_matches_tape_reference);
    }

    /// #4606: Sigmoid・GELU のノード経路（Embedding 先頭の CE）。CE は登録機材だけ REQ-2。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_node_activation_ce_matches_the_same_device_tape_reference() {
        on_metal(act_node_ce_matches_tape_reference);
    }
}
