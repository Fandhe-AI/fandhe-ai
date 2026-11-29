//! イシュー #4510: `fit_on` の E1 を CUDA で段階 2・3 の層（Embedding・LayerNorm・MHA。CNN は
//! `fit_on_cnn_tests_4494::cuda`）について開いたことの CUDA 実機結合テスト（親 #4487。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §17 の #4510 の節。承認記録 #4361 コメント 7088709078 の決定 2・3・4）。
//!
//! # 構成（すべて `#[ignore]`。CUDA 実機が要る。CI では実行しない）
//! 1. 同一デバイス（CUDA）の独立した Tape 参照経路との比較。参照経路はテスト内で層ごとに Tape の演算を組む
//!    （チェーンの部品を共有しない）。比べる量: step ごとの loss・勾配、`History`、最終パラメータ、検証の
//!    logits と予測クラス（離散結果は直接比較。§10 (iii)）。既定は bit 一致（NaN はクラス一致）。
//!    実測で bit 一致しない構成（CrossEntropy を含むもの）だけを BitOrComposite（bit 一致、または REQ-2 統一複合判定）
//!    に切り替える。tolerance 定数・判定式・baseline は変えない。REQ-2 でも外れた構成は緩めず失敗にする。
//! 2. CPU 版 `fit` との比較（REQ-2 統一複合判定。短い学習だけを合否に使う。長い学習は観測。決定 4）。既存の
//!    CPU 用本体テスト（`fit_on_seq_layers_tests_4495`・`fit_on_mha_mix_tests_4536`）を、デバイスだけ CUDA に
//!    替えて呼ぶ。
//! 3. CUDA に部品がない構成（TransformerEncoder・Mean）と、CNN・ノード経路の Adam・AdamW は、実機の `Device` を
//!    解決したうえでも E1 が store 生成前に拒否する（パラメータは bit 不変）。
//!
//! # 範囲外
//! TransformerEncoder・Mean・MHA × CrossEntropy・検証データつきの Flatten 入り計画・Adam 系（A2 の承認後）。
//! `tests/api_surface.rs` が監視する内部入口名はここに書かない（4494・4536 と同じ方針）。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（#4385 と同じ理由）。

use super::fit_on_cnn_tests_4494::{
    CMP_STATS, COMPOSITE, RefTarget, SEED, argmax_rows, bits_of, ce_req2_allowed, composite_mode,
    flat, same_bits, tensors_same, vstore_src_clone,
};
use super::fit_on_loop::{
    TRAIN_BATCH_LOG, TRAIN_STEP_GRAD_LOG, TRAIN_STEP_LOSS_LOG, VAL_BATCH_LOG, ValBatchRecord,
};
use super::fit_on_loop_tests_4376::{compiled, labels, rng_lock, sgd};
use super::fit_on_mha_mix_tests_4536::{
    emb_mha_flatten_linear, emb_mha_flatten_mlp, emb_mha_layer_norm,
};
use super::fit_on_seq_layers_tests_4495::{SEQ_TEST_DEVICE, fdata, ids, model_a, model_b};
use super::*;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_autodiff::optim::DeviceParamStore;
use std::cell::Cell;

const CUDA: Device = Device::Cuda(0);

/// 既定の設定（Graph capture なし・GEMM 精度 `Fp32Strict`）でだけ parity を測る。
fn on_cuda(composite: bool) {
    assert!(
        std::env::var_os("FANDHE_AI_CUDA_GRAPH_TRAIN").is_none(),
        "FANDHE_AI_CUDA_GRAPH_TRAIN が設定されている。既定の設定でのみ parity を測る"
    );
    assert_eq!(
        crate::cuda_gemm_precision(),
        crate::CudaGemmPrecision::Fp32Strict,
        "CUDA GEMM 精度が既定（Fp32Strict）ではない。既定の設定でのみ parity を測る"
    );
    SEQ_TEST_DEVICE.with(|d| d.set(CUDA));
    // CE の REQ-2 判定は実測済み機材キーに限る。未登録機材は bit 一致のまま。
    COMPOSITE.with(|c| c.set(composite && ce_req2_allowed(CUDA)));
}

// ---------------------------------------------------------------- 参照経路（Tape の演算を層ごとに組む）

/// 参照経路の層の記述。葉（パラメータ）は `trainable_parameters` の順に消費する。
#[derive(Clone, Copy)]
enum RefLayer {
    /// 先頭の Embedding（ids は f32 の整数値。weight 1 個）。
    Embedding(Option<usize>),
    /// self-attention（q・k・v・out の weight・bias の順で 8 個）。
    Mha(usize),
    /// `flatten(1, 2)`（葉なし）。
    Flatten,
    /// Linear（weight・bias の 2 個）と直後の ReLU の有無。
    Linear { relu: bool },
    /// LayerNorm（weight・bias の 2 個）。
    LayerNorm(f32),
}

fn ids_i32(x: &Tensor<f32>) -> Tensor<i32> {
    let v: Vec<i32> = x
        .contiguous()
        .as_slice()
        .expect("slice")
        .iter()
        .map(|f| *f as i32)
        .collect();
    Tensor::new(v, x.shape()).expect("ids")
}

fn ref_forward<'t>(
    tape: &'t crate::Tape,
    leaves: &[crate::Var<'t>],
    layers: &[RefLayer],
    x: &Tensor<f32>,
) -> crate::Var<'t> {
    let mut k = 0usize;
    let mut next = || {
        let v = leaves[k];
        k += 1;
        v
    };
    let mut h: Option<crate::Var<'t>> = None;
    for l in layers {
        h = Some(match *l {
            RefLayer::Embedding(pad) => next().embedding(&ids_i32(x), pad).expect("embedding"),
            RefLayer::Mha(heads) => {
                let cur = h.expect("MHA は先頭ではない");
                let mut lin = || LinearVars {
                    weight: next(),
                    bias: Some(next()),
                };
                let (q, kk, v, o) = (lin(), lin(), lin(), lin());
                let vars = MultiheadAttentionVars::new(heads, q, kk, v, o).expect("mha vars");
                vars.forward(&cur, &cur, &cur, None, false).expect("mha")
            }
            RefLayer::Flatten => h.expect("flatten").flatten(1, 2).expect("flatten"),
            RefLayer::Linear { relu } => {
                let cur = h.expect("linear");
                let (w, b) = (next(), next());
                let y = cur.matmul(&w).expect("matmul").add(&b).expect("add");
                if relu { y.relu() } else { y }
            }
            RefLayer::LayerNorm(eps) => {
                let cur = h.expect("layer_norm");
                let (w, b) = (next(), next());
                cur.layer_norm(Some(&w), Some(&b), eps).expect("layer_norm")
            }
        });
    }
    assert_eq!(k, leaves.len(), "参照経路が全ての葉を消費していない");
    let _ = tape;
    h.expect("空の層列")
}

struct Case<'a, T: fandhe_ai_tensor_core::Element> {
    build: fn() -> Sequential,
    layers: &'a [RefLayer],
    x: &'a Tensor<f32>,
    y: &'a Tensor<T>,
    val: Option<(&'a Tensor<f32>, &'a Tensor<T>)>,
    shuffle: bool,
    epochs: usize,
    batch: usize,
}

struct DevRun {
    hist: History,
    model: Sequential,
    step_loss: Vec<f32>,
    step_grad: Vec<Vec<f32>>,
    batches: Vec<Vec<u32>>,
    val_log: Vec<ValBatchRecord>,
}

fn loss_of<T: RefTarget>() -> Loss {
    if T::CE { Loss::CrossEntropy } else { Loss::Mse }
}

fn fit_on_run<T: RefTarget>(c: &Case<'_, T>, metrics: &[Metrics]) -> DevRun {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_LOSS_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_GRAD_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    VAL_BATCH_LOG.with(|l| *l.borrow_mut() = c.val.is_some().then(Vec::new));
    crate::manual_seed(SEED);
    let mut model = compiled((c.build)(), sgd(), loss_of::<T>());
    let cfg = FitConfig::new(c.epochs, c.batch).shuffle(c.shuffle);
    let hist = model
        .fit_on_with_callbacks(CUDA, c.x, c.y, cfg, c.val, &mut [], metrics)
        .expect("fit_on");
    DevRun {
        hist,
        model,
        step_loss: TRAIN_STEP_LOSS_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        step_grad: TRAIN_STEP_GRAD_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        batches: TRAIN_BATCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        val_log: VAL_BATCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
    }
}

struct RefRun {
    step_loss: Vec<f32>,
    step_grad: Vec<Vec<f32>>,
    batches: Vec<Vec<u32>>,
    loss: Vec<f32>,
    val_loss: Vec<f32>,
    val_logits: Vec<Tensor<f32>>,
    final_params: Vec<Tensor<f32>>,
}

fn ref_run<T: RefTarget>(c: &Case<'_, T>) -> RefRun {
    crate::manual_seed(SEED);
    let model = (c.build)();
    let tape = crate::tape_for(CUDA).unwrap();
    let params = model.trainable_parameters();
    let mut store = DeviceParamStore::new(&tape.0, &params).unwrap();
    let ds = (
        TensorDataset::new(c.x.clone()).unwrap(),
        TensorDataset::new(c.y.clone()).unwrap(),
    );
    let loader = DataLoader::new(
        ds,
        DataLoaderConfig::new(c.batch)
            .shuffle(c.shuffle)
            .drop_last(false),
    )
    .unwrap();
    let cfg = SgdConfig::new(0.05);
    let mut out = RefRun {
        step_loss: vec![],
        step_grad: vec![],
        batches: vec![],
        loss: vec![],
        val_loss: vec![],
        val_logits: vec![],
        final_params: vec![],
    };
    for _ in 0..c.epochs {
        let (mut wsum, mut count) = (0.0f64, 0usize);
        for b in loader.iter() {
            let (xb, yb) = b.unwrap();
            out.batches.push(bits_of(&xb));
            let n = xb.shape()[0];
            let t = crate::tape_for(CUDA).unwrap();
            let vars = store.register_resident_leaves(&t.0).unwrap();
            let pred = ref_forward(&t, &vars, c.layers, &xb);
            let loss = T::loss(&t, &pred, &yb);
            let l = loss.to_tensor().get(&[]).unwrap();
            out.step_loss.push(l);
            wsum += l as f64 * n as f64;
            count += n;
            let grads = t.backward_device_param_store(&loss, &store).unwrap();
            out.step_grad
                .push(flat(&t.param_grads_to_host(&store, &grads).unwrap()));
            t.step_device_param_store(&mut store, &grads, &cfg).unwrap();
        }
        out.loss.push((wsum / count as f64) as f32);
        let synced = tape.sync_device_param_store_to_host(&store).unwrap();
        if let Some((xv, yv)) = c.val {
            let refs: Vec<&Tensor<f32>> = synced.iter().collect();
            let vstore_src = DeviceParamStore::new(&tape.0, &refs).unwrap();
            let vds = (
                TensorDataset::new(xv.clone()).unwrap(),
                TensorDataset::new(yv.clone()).unwrap(),
            );
            let vloader = DataLoader::new(vds, DataLoaderConfig::new(c.batch)).unwrap();
            let (mut vw, mut vc) = (0.0f64, 0usize);
            for b in &vloader {
                let (xb, yb) = b.unwrap();
                let n = xb.shape()[0];
                let mut vs = vstore_src_clone(&vstore_src, &tape);
                let t = crate::tape_for(CUDA).unwrap();
                let vars = vs.register_resident_leaves(&t.0).unwrap();
                let pred = ref_forward(&t, &vars, c.layers, &xb);
                let loss = T::loss(&t, &pred, &yb);
                vw += loss.to_tensor().get(&[]).unwrap() as f64 * n as f64;
                vc += n;
                out.val_logits.push(pred.to_tensor().contiguous());
            }
            out.val_loss.push((vw / vc as f64) as f32);
        }
        out.final_params = synced;
    }
    out
}

/// 1 構成を `fit_on(CUDA)` と同一デバイスの Tape 参照で走らせ、量ごとに比べる。
fn compare_with_tape<T: RefTarget>(label: &str, c: &Case<'_, T>, metrics: &[Metrics]) {
    let _g = rng_lock();
    CMP_STATS.with(|s| s.set((0, 0, 0.0)));
    let dev = fit_on_run::<T>(c, metrics);
    let r = ref_run::<T>(c);
    let tag = |q: &str| format!("{label} / {q}");

    assert_eq!(dev.batches, r.batches, "{}", tag("バッチ列"));
    assert!(
        same_bits(&dev.step_loss, &r.step_loss),
        "{}",
        tag("step loss")
    );
    assert!(!dev.step_loss.is_empty() && dev.step_loss.iter().all(|v| v.is_finite()));
    assert_eq!(dev.step_grad.len(), r.step_grad.len());
    for (i, (a, b)) in dev.step_grad.iter().zip(&r.step_grad).enumerate() {
        assert!(same_bits(a, b), "{} step {i}", tag("step 勾配"));
        assert!(
            a.iter().filter(|v| v.is_finite()).count() * 2 > a.len(),
            "比較の空振り防止（有限値が少ない）"
        );
    }
    assert!(
        same_bits(&dev.hist.loss, &r.loss),
        "{}",
        tag("History.loss")
    );
    let dev_params: Vec<Tensor<f32>> = dev
        .model
        .trainable_parameters()
        .into_iter()
        .cloned()
        .collect();
    assert!(
        same_bits(&flat(&dev_params), &flat(&r.final_params)),
        "{}",
        tag("最終パラメータ")
    );
    if c.val.is_some() {
        assert!(
            same_bits(&dev.hist.val_loss, &r.val_loss),
            "{}",
            tag("val_loss")
        );
        assert_eq!(
            dev.val_log.len(),
            r.val_logits.len(),
            "{}",
            tag("検証バッチ件数")
        );
        for (i, (rec, lg)) in dev.val_log.iter().zip(&r.val_logits).enumerate() {
            assert!(
                tensors_same(&rec.logits, lg),
                "{} batch {i}",
                tag("val logits")
            );
            if !metrics.is_empty() && lg.shape().len() == 2 {
                // 離散結果（予測クラス）は直接比較する（§10 (iii)）。
                assert_eq!(
                    rec.classes.as_deref(),
                    Some(argmax_rows(lg).as_slice()),
                    "{} batch {i}",
                    tag("予測クラス")
                );
            }
        }
    }
    let (total, mismatch, max_abs) = CMP_STATS.with(Cell::get);
    println!(
        "FIT_ON_PARITY_CUDA_SEQ case={label} step_loss={} epochs={} elems={total} bit_mismatch={mismatch} max_abs_diff={max_abs:e} verdict={}",
        dev.step_loss.len(),
        dev.hist.loss.len(),
        if composite_mode() {
            "bit-or-composite"
        } else {
            "bit-exact"
        }
    );
}

// ---------------------------------------------------------------- モデルと参照の層記述

const EMB_PAD0: RefLayer = RefLayer::Embedding(Some(0));
const EMB: RefLayer = RefLayer::Embedding(None);

fn mha_flatten_linear_layers() -> [RefLayer; 4] {
    [
        EMB_PAD0,
        RefLayer::Mha(2),
        RefLayer::Flatten,
        RefLayer::Linear { relu: false },
    ]
}

fn mha_flatten_mlp_layers() -> [RefLayer; 5] {
    [
        EMB,
        RefLayer::Mha(2),
        RefLayer::Flatten,
        RefLayer::Linear { relu: true },
        RefLayer::Linear { relu: false },
    ]
}

fn mha_layer_norm_layers() -> [RefLayer; 3] {
    [EMB, RefLayer::Mha(2), RefLayer::LayerNorm(1e-5)]
}

/// `model_a`: Embedding → Linear(ReLU) → LayerNorm → Linear（CE の分類）。
fn model_a_layers() -> [RefLayer; 4] {
    [
        EMB,
        RefLayer::Linear { relu: true },
        RefLayer::LayerNorm(1e-5),
        RefLayer::Linear { relu: false },
    ]
}

/// `model_b`: Embedding（padding_idx = 0）→ LayerNorm（eps 1e-5）→ LayerNorm（eps 1e-3）（系列出力の MSE）。
fn model_b_layers() -> [RefLayer; 3] {
    [
        EMB_PAD0,
        RefLayer::LayerNorm(1e-5),
        RefLayer::LayerNorm(1e-3),
    ]
}

// ---------------------------------------------------------------- 1. 同一デバイス Tape との比較

/// Embedding → MHA → Flatten(1, 2) → Linear の MSE（SGD・検証データなし）。shuffle なし・あり・端数バッチ。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn emb_mha_flatten_linear_mse_matches_same_device_tape() {
    on_cuda(false);
    let x = ids(&[11, 3], 0);
    let y = fdata(&[11, 4], 0.2);
    let layers = mha_flatten_linear_layers();
    for shuffle in [false, true] {
        let c = Case {
            build: emb_mha_flatten_linear,
            layers: &layers,
            x: &x,
            y: &y,
            val: None,
            shuffle,
            epochs: 3,
            batch: 4,
        };
        compare_with_tape::<f32>(&format!("emb-mha-flat-lin shuffle={shuffle}"), &c, &[]);
    }
}

/// Linear(ReLU) を含む MHA 列。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn emb_mha_flatten_mlp_mse_matches_same_device_tape() {
    on_cuda(false);
    let x = ids(&[10, 3], 1);
    let y = fdata(&[10, 2], 0.3);
    let layers = mha_flatten_mlp_layers();
    for shuffle in [false, true] {
        let c = Case {
            build: emb_mha_flatten_mlp,
            layers: &layers,
            x: &x,
            y: &y,
            val: None,
            shuffle,
            epochs: 3,
            batch: 4,
        };
        compare_with_tape::<f32>(&format!("emb-mha-flat-mlp shuffle={shuffle}"), &c, &[]);
    }
}

/// Flatten なしの系列出力 MSE と検証データ（eval チェーン〈MHA〉を通す）。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn emb_mha_layer_norm_mse_with_validation_matches_same_device_tape() {
    on_cuda(false);
    let x = ids(&[11, 3], 2);
    let xv = ids(&[6, 3], 3);
    let (y, yv) = (fdata(&[11, 3, 4], 0.2), fdata(&[6, 3, 4], 0.3));
    let layers = mha_layer_norm_layers();
    for shuffle in [false, true] {
        let c = Case {
            build: emb_mha_layer_norm,
            layers: &layers,
            x: &x,
            y: &y,
            val: Some((&xv, &yv)),
            shuffle,
            epochs: 3,
            batch: 4,
        };
        compare_with_tape::<f32>(&format!("emb-mha-ln shuffle={shuffle}"), &c, &[]);
    }
}

/// 非 MHA のノード経路 `Embedding → Linear(ReLU) → LayerNorm → Linear` の CE（検証データ・accuracy つき。
/// CUDA の eval チェーンを通す）。CE は実測で bit 一致しないため BitOrComposite で判定する。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn node_chain_ce_with_validation_matches_same_device_tape() {
    on_cuda(true);
    let x = ids(&[11], 0);
    let xv = ids(&[6], 1);
    let (y, yv) = (labels(11, 3), labels(6, 3));
    let layers = model_a_layers();
    for shuffle in [false, true] {
        let c = Case {
            build: model_a,
            layers: &layers,
            x: &x,
            y: &y,
            val: Some((&xv, &yv)),
            shuffle,
            epochs: 3,
            batch: 4,
        };
        compare_with_tape::<i32>(
            &format!("node-chain-ce shuffle={shuffle}"),
            &c,
            &[Metrics::Accuracy],
        );
    }
}

/// `Embedding → LayerNorm → LayerNorm` の系列 MSE（検証データつき）。MSE は bit 一致を既定とする。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn node_chain_sequence_mse_matches_same_device_tape() {
    on_cuda(false);
    let x = ids(&[11, 3], 2);
    let xv = ids(&[6, 3], 3);
    let (y, yv) = (fdata(&[11, 3, 4], 0.2), fdata(&[6, 3, 4], 0.3));
    let layers = model_b_layers();
    let c = Case {
        build: model_b,
        layers: &layers,
        x: &x,
        y: &y,
        val: Some((&xv, &yv)),
        shuffle: true,
        epochs: 3,
        batch: 4,
    };
    compare_with_tape::<f32>("node-chain-seq-mse", &c, &[]);
}

// ---------------------------------------------------------------- 2. CPU 版 fit との比較

/// 既存の CPU 用本体テストのデバイスだけを CUDA に替え、ホストの CPU `fit` との REQ-2 統一複合判定を回す
/// （短い学習が合否。予測クラス・停止 epoch は首位の許容区間が分離する入力でだけ完全一致を要求する。§10 (iii)）。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn node_and_mha_chains_match_cpu_fit_short_run() {
    on_cuda(false);
    super::fit_on_seq_layers_tests_4495::a_embedding_linear_layer_norm_linear_ce_matches_host_fit();
    super::fit_on_seq_layers_tests_4495::b_embedding_layer_norm_sequence_mse_matches_host_fit();
    super::fit_on_seq_layers_tests_4495::c_first_layer_norm_linear_mse_matches_host_fit();
    super::fit_on_seq_layers_tests_4495::c_rank3_first_layer_norm_sequence_mse_matches_host_fit();
    super::fit_on_seq_layers_tests_4495::d_mha_mha_mse_matches_host_fit();
    super::fit_on_seq_layers_tests_4495::early_stopping_decision_matches_host_for_embedding_model();
    super::fit_on_mha_mix_tests_4536::a_embedding_mha_flatten_linear_mse_matches_host_fit();
    super::fit_on_mha_mix_tests_4536::b_embedding_mha_flatten_mlp_mse_matches_host_fit();
    super::fit_on_mha_mix_tests_4536::c_embedding_mha_layer_norm_sequence_mse_matches_host_fit();
    super::fit_on_mha_mix_tests_4536::d_layer_norm_mha_flatten_mlp_mse_matches_host_fit();
}

// ---------------------------------------------------------------- 3. CUDA でも拒否する構成

/// CUDA に残差・Mean の部品がない構成（TransformerEncoder・Mean）と、ノード経路・MHA の Adam・AdamW は、
/// 実機の `Device` を解決したうえでも E1 が store 生成前に拒否する（パラメータは bit 不変）。
#[test]
#[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cuda_seq_tests_4510 -- --ignored --nocapture --test-threads=1"]
fn unopened_parts_stay_rejected_on_cuda_before_any_update() {
    on_cuda(false);
    let words = |e: &AutodiffError| format!("{e:?}");
    let params = |m: &Sequential| -> Vec<Vec<u32>> {
        m.trainable_parameters()
            .iter()
            .map(|t| bits_of(t))
            .collect()
    };
    let x3 = fdata(&[6, 3, 4], 0.1);
    let y3 = fdata(&[6, 3, 4], 0.2);
    // TransformerEncoder（残差部品なし）。
    let mut m = compiled(
        Sequential::new()
            .add_transformer_encoder(4, 2, 8, 1)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let before = params(&m);
    let e = m
        .fit_on(CUDA, &x3, &y3, FitConfig::new(1, 3))
        .expect_err("TEL は拒否");
    assert!(words(&e).contains("TransformerEncoder"), "{e:?}");
    assert_eq!(params(&m), before);
    // Mean（部品なし。MHA は開いたが Mean で拒否）。
    let mut m = compiled(
        Sequential::new()
            .add_multihead_attention(4, 2, 1)
            .unwrap()
            .add_mean(1, false)
            .unwrap()
            .add_linear(4, 2, 2)
            .unwrap(),
        sgd(),
        Loss::Mse,
    );
    let before = params(&m);
    let e = m
        .fit_on(CUDA, &x3, &fdata(&[6, 2], 0.2), FitConfig::new(1, 3))
        .expect_err("Mean は拒否");
    assert!(words(&e).contains("Mean"), "{e:?}");
    assert_eq!(params(&m), before);
    // ノード経路の Adam・AdamW（SGD だけ対応）。
    for opt in [
        Optimizer::Adam(crate::optim::AdamConfig::default()),
        Optimizer::AdamW(crate::optim::AdamWConfig::default()),
    ] {
        let mut m = compiled(model_a(), opt, Loss::CrossEntropy);
        let before = params(&m);
        let e = m
            .fit_on(CUDA, &ids(&[8], 0), &labels(8, 3), FitConfig::new(1, 4))
            .expect_err("ノード経路の Adam は拒否");
        assert!(words(&e).contains("SGD"), "{e:?}");
        assert_eq!(params(&m), before);
    }
}
