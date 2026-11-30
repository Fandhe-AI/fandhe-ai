//! イシュー #4601（親 #4523）: CNN・Transformer（段階 2・3）構成の `Sequential::fit_on`（CUDA）1 回ぶんの
//! **ホスト⇔デバイス転送・待ちの回数**を、診断カウンタ（`gemm.rs` の `GemmLaunchDiagCounters`。`cfg(test)` で
//! 有効）で記録する実機診断テスト。MLP 構成の `fit_on_transfer_diag_tests_4393` の兄弟で、数え方・出力形式
//! （`FIT_ON_TRANSFER` 行）・§12 の上限式は同じ。Metal 側の同種記録は facade の
//! `fit_on_parity_tests_4523::metal::fit_on_transfer_counts_are_recorded`（M6）で、ケースのラベルを揃える。
//! 合否基準の正は `docs/perf/logs/gpu-fit-parity-4392/RULE-cnn-transformer-4523.txt`（§5・§8）。
//!
//! # 再現であること
//! facade の `fit_on` からは診断カウンタへ届かない（4393 と同じ判断）。そこで
//! `crates/facade/src/compat/training/fit_on_loop.rs` のデバイス呼び出しの順序を 1 スレッド上で再現して数える。
//! **facade から直接数えた値ではない**。順序は経路で異なる点を揃える:
//! - CNN 経路（`fit_on_train_step` の Conv 分岐）: 学習・検証とも **y が先**（`upload_class_targets`）→ x。
//! - ノード経路（`fit_on_train_step_nodes`・`fit_on_eval_nodes`）: **x が先**（先頭が Embedding なら
//!   `upload_embedding_ids`）→ y。
//!
//! 開始時は store 構築 → 葉の取得、学習 1 step は upload → `train_step_device_chain_nodes_with_optimizer` →
//! loss の読み出し、検証 1 バッチは upload → `evaluate_device_chain_layers`（本番どおり `logits: false`）、
//! epoch 末は callback なしのためスナップショットなし、終了時は一括同期 1 回。
//!
//! # 構成（Metal M6 と同じ形）
//! - `cnn_ce_val_acc`: conv(1→2,3×3)+ReLU → conv(2→3,3×3,pad1)+ReLU → max_pool(2) → flatten → linear(12→3)。
//!   CE・SGD・Accuracy あり（m=2）、学習 10 行・検証 5 行（`[n,1,6,6]`）、バッチ 4（B_t=3・B_v=2）、E=3、P=6。
//! - `seq_a_ce_val`: Embedding(9→6) → Linear(6→8)+ReLU → LayerNorm(8) → Linear(8→3)。CE・SGD・metrics なし
//!   （m=1）、学習 11 行・検証 6 行（ids は rank 1）、バッチ 4、P=7。
//! - `seq_d_mha_mha_mse_val`: MHA(E=4, heads=2) → MHA。MSE・SGD・検証つき（m=1）、入力 `[11,3,4]`・検証
//!   `[6,3,4]`、P=16。4523 の `seq_d` と同じ形。
//!
//! # 観測できない範囲（コード監査。`mha_backward_transfer_diag_tests_4579` と同じ限界）
//! 診断カウンタが数えるのは `MemoryOps::upload`・`upload_h2d_new`・D2H・`stream_syncs` だけで、次は**数えない**:
//! - `stream.clone_htod`／`memcpy_dtoh`／`synchronize` の直接呼び出し。`mse.rs`・`reduce.rs`・`im2col.rs`・
//!   `gather_scatter.rs`・`layer_norm.rs`・`norm_backward.rs`・`pooling.rs` の `run_*`（ホスト入力経路）に
//!   あるが、常駐（device）経路の本体ではなくこれらは本テストの呼び出し列では通らない見込み（未検証）。
//! - `pooling.rs` の `begin_call`／`finish_retire`（解放リングの `stream.synchronize()`）。max_pool2d の
//!   常駐経路が通る場合の同期は数えられない可能性がある。
//! - `mha.rs` の `prepare_multihead_attention_device` が初回に行うスケール定数の `clone_htod`。
//!
//! したがって `seq_d` と `cnn` の値は**過少計数の可能性があり**、行の `within` を合否として解釈しない。
//!
//! # 判定
//! - 健全性だけ: 各呼び出しが `Ok`・loss が有限・初回 step で `mem_allocs > 0`・upload 区間で H2D が数えられる・
//!   待ちが 1 回以上数えられる（カウンタが常に 0 を返す壊れ方でないことの対照）。
//! - §12 の上限との比較（`within`）は出力するだけで、合否に使わない。新しい baseline にしない。超過は事実として
//!   記録し、所有者へ戻す（上限・式・RULE は変えない）。
//!
//! 既定の設定でのみ回す。ビルドモードは debug・`--release` のどちらでも回る（記録専用。RULE の行ではない）。
//! 実行: `cargo test -p fandhe-ai-backend-cuda [--release] --lib fit_on_transfer_diag_tests_4601 -- --ignored --nocapture --test-threads=1`
//! （GB10 での実行条件と結果は `docs/compat-gpu-fit-entry-decision.md` §17「#4601 の実装結果」）

use std::time::{Duration, Instant};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::optim::resident_input::ResidentInput;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentChainNode, ResidentChainOptimizer,
    ResidentEvalWant, evaluate_device_chain_layers, sync_params_and_optimizer_state_to_host,
    train_step_device_chain_nodes_with_optimizer, upload_class_targets, upload_embedding_ids,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf, SgdConfig};
use fandhe_ai_tensor_core::{Activation, Conv2dParams, Pool2dParams, Tensor};

use super::fit_on_transfer_diag_tests_4393::{Sec, assert_default_settings, measure, tensor};
use crate::gemm::{gemm_launch_diag_reset, gemm_launch_diag_snapshot};
use crate::ops::CudaBackendOps;

const EPOCHS: usize = 3;
const BATCH: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Cnn,
    SeqA,
    SeqMha,
}

struct Case {
    label: &'static str,
    kind: Kind,
    train_rows: usize,
    val_rows: usize,
    /// metrics（Accuracy）あり: 検証で予測クラスも読む（§12 の m=2）。
    metrics: bool,
    /// パラメータの shape（`trainable_parameters()` の順）。
    shapes: Vec<Vec<usize>>,
}

fn cases() -> Vec<Case> {
    let mha_layer = || -> Vec<Vec<usize>> {
        // q・k・v・out の (weight, bias)。
        (0..4).flat_map(|_| [vec![4, 4], vec![4]]).collect()
    };
    vec![
        Case {
            label: "cnn_ce_val_acc",
            kind: Kind::Cnn,
            train_rows: 10,
            val_rows: 5,
            metrics: true,
            shapes: vec![
                vec![2, 1, 3, 3],
                vec![2],
                vec![3, 2, 3, 3],
                vec![3],
                vec![12, 3],
                vec![3],
            ],
        },
        Case {
            label: "seq_a_ce_val",
            kind: Kind::SeqA,
            train_rows: 11,
            val_rows: 6,
            metrics: false,
            shapes: vec![
                vec![9, 6],
                vec![6, 8],
                vec![8],
                vec![8],
                vec![8],
                vec![8, 3],
                vec![3],
            ],
        },
        Case {
            label: "seq_d_mha_mha_mse_val",
            kind: Kind::SeqMha,
            train_rows: 11,
            val_rows: 6,
            metrics: false,
            shapes: mha_layer().into_iter().chain(mha_layer()).collect(),
        },
    ]
}

/// facade の `labels` と同じ式のクラス添字（行 `i` → `(i*7+3) % classes`）。
fn class_labels(start: usize, n: usize, classes: usize) -> Tensor<i32> {
    Tensor::new(
        (start..start + n)
            .map(|i| ((i * 7 + 3) % classes) as i32)
            .collect(),
        &[n],
    )
    .expect("labels")
}

fn embedding_ids(start: usize, n: usize, salt: usize) -> Tensor<i32> {
    Tensor::new(
        (start..start + n)
            .map(|k| ((k * 5 + salt * 3 + 1) % 9) as i32)
            .collect(),
        &[n],
    )
    .expect("ids")
}

/// 計測つきの upload（H2D の壁時計と呼び出し回数を `*_time`・`*_n` に積む）。
struct Timer {
    time: Duration,
    n: u64,
}

impl Timer {
    fn run<R>(&mut self, f: impl FnOnce() -> R) -> R {
        let t0 = Instant::now();
        let r = f();
        self.time += t0.elapsed();
        self.n += 1;
        r
    }
}

/// 1 バッチぶんの (x, y) の upload。経路ごとの順序（CNN は y→x・ノード経路は x→y）を再現する。
fn upload_pair(
    kind: Kind,
    store: &DeviceParamStore,
    tape: &Tape,
    start: usize,
    n: usize,
    val: bool,
    t: &mut Timer,
) -> (ResidentInput, ResidentInput) {
    let salt = if val { 30 } else { 10 };
    match kind {
        Kind::Cnn => {
            let y = t.run(|| {
                upload_class_targets(store, tape, &class_labels(start, n, 3), 3, n).expect("y")
            });
            let x = t.run(|| {
                store
                    .upload_resident_input(tape, &tensor(salt + start, &[n, 1, 6, 6]))
                    .expect("x")
            });
            (x, y)
        }
        Kind::SeqA => {
            let x = t.run(|| {
                upload_embedding_ids(store, tape, &embedding_ids(start, n, salt), 9, n).expect("x")
            });
            let y = t.run(|| {
                upload_class_targets(store, tape, &class_labels(start, n, 3), 3, n).expect("y")
            });
            (x, y)
        }
        Kind::SeqMha => {
            let x = t.run(|| {
                store
                    .upload_resident_input(tape, &tensor(salt + start, &[n, 3, 4]))
                    .expect("x")
            });
            let y = t.run(|| {
                store
                    .upload_resident_input(tape, &tensor(salt + 50 + start, &[n, 3, 4]))
                    .expect("y")
            });
            (x, y)
        }
    }
}

struct ConvCfg {
    c1: Conv2dParams,
    c2: Conv2dParams,
    pool: Pool2dParams,
}

fn mha_node<'a, 't>(l: &'a [ResidentLeaf<'t>]) -> ResidentChainNode<'a, 't> {
    ResidentChainNode::MultiheadAttention {
        q_weight: &l[0],
        q_bias: Some(&l[1]),
        k_weight: &l[2],
        k_bias: Some(&l[3]),
        v_weight: &l[4],
        v_bias: Some(&l[5]),
        out_weight: &l[6],
        out_bias: Some(&l[7]),
        num_heads: 2,
    }
}

fn mha_layer<'a, 't>(l: &'a [ResidentLeaf<'t>]) -> ResidentChainLayer<'a, 't> {
    ResidentChainLayer::MultiheadAttention {
        q_weight: &l[0],
        q_bias: Some(&l[1]),
        k_weight: &l[2],
        k_bias: Some(&l[3]),
        v_weight: &l[4],
        v_bias: Some(&l[5]),
        out_weight: &l[6],
        out_bias: Some(&l[7]),
        num_heads: 2,
    }
}

type Built<'a, 't> = (
    Vec<ResidentChainNode<'a, 't>>,
    Vec<ResidentChainLayer<'a, 't>>,
);

/// 葉（`trainable_parameters()` の順）から学習のノード列と検証の層列を組む。
fn build<'a, 't>(kind: Kind, l: &'a [ResidentLeaf<'t>], cfg: &'a ConvCfg) -> Built<'a, 't> {
    match kind {
        Kind::Cnn => (
            vec![
                ResidentChainNode::Conv2d {
                    weight: &l[0],
                    bias: Some(&l[1]),
                    params: &cfg.c1,
                    act: Activation::Relu,
                },
                ResidentChainNode::Conv2d {
                    weight: &l[2],
                    bias: Some(&l[3]),
                    params: &cfg.c2,
                    act: Activation::Relu,
                },
                ResidentChainNode::MaxPool2d { params: &cfg.pool },
                ResidentChainNode::Flatten {
                    start_dim: 1,
                    end_dim: 3,
                },
                ResidentChainNode::Linear {
                    weight: &l[4],
                    bias: Some(&l[5]),
                    act: Activation::None,
                },
            ],
            vec![
                ResidentChainLayer::Conv2d {
                    weight: &l[0],
                    bias: Some(&l[1]),
                    params: cfg.c1.clone(),
                    act: Activation::Relu,
                },
                ResidentChainLayer::Conv2d {
                    weight: &l[2],
                    bias: Some(&l[3]),
                    params: cfg.c2.clone(),
                    act: Activation::Relu,
                },
                ResidentChainLayer::MaxPool2d {
                    params: cfg.pool.clone(),
                },
                ResidentChainLayer::Flatten {
                    start_dim: 1,
                    end_dim: 3,
                },
                ResidentChainLayer::Linear {
                    weight: &l[4],
                    bias: Some(&l[5]),
                    act: Activation::None,
                },
            ],
        ),
        Kind::SeqA => (
            vec![
                ResidentChainNode::Embedding {
                    weight: &l[0],
                    padding_idx: None,
                },
                ResidentChainNode::Linear {
                    weight: &l[1],
                    bias: Some(&l[2]),
                    act: Activation::Relu,
                },
                ResidentChainNode::LayerNorm {
                    weight: Some(&l[3]),
                    bias: Some(&l[4]),
                    eps: 1e-5,
                },
                ResidentChainNode::Linear {
                    weight: &l[5],
                    bias: Some(&l[6]),
                    act: Activation::None,
                },
            ],
            vec![
                ResidentChainLayer::Embedding {
                    weight: &l[0],
                    padding_idx: None,
                },
                ResidentChainLayer::Linear {
                    weight: &l[1],
                    bias: Some(&l[2]),
                    act: Activation::Relu,
                },
                ResidentChainLayer::LayerNorm {
                    weight: Some(&l[3]),
                    bias: Some(&l[4]),
                    eps: 1e-5,
                },
                ResidentChainLayer::Linear {
                    weight: &l[5],
                    bias: Some(&l[6]),
                    act: Activation::None,
                },
            ],
        ),
        Kind::SeqMha => (
            vec![mha_node(&l[0..8]), mha_node(&l[8..16])],
            vec![mha_layer(&l[0..8]), mha_layer(&l[8..16])],
        ),
    }
}

fn run_case(case: &Case) {
    let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let params: Vec<Tensor<f32>> = case
        .shapes
        .iter()
        .enumerate()
        .map(|(i, s)| tensor(5 + i, s))
        .collect();
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let p = refs.len();
    // Metal M6 と同じ構成であることの固定（前提の検査。合否ではない）。
    let elems: usize = params
        .iter()
        .map(|t| t.shape().iter().product::<usize>())
        .sum();
    match case.kind {
        Kind::Cnn => assert_eq!((p, elems), (6, 116), "{}: 構成が M6 と異なる", case.label),
        Kind::SeqA => assert_eq!((p, elems), (7, 153), "{}: 構成が M6 と異なる", case.label),
        Kind::SeqMha => assert_eq!(
            (p, elems),
            (16, 160),
            "{}: 構成が seq_d と異なる",
            case.label
        ),
    }
    let cfg = ConvCfg {
        c1: Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).expect("conv params"),
        c2: Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).expect("conv params"),
        pool: Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).expect("pool params"),
    };
    let opt = ResidentChainOptimizer::Sgd(SgdConfig::new(0.05));
    let loss_kind = match case.kind {
        Kind::SeqMha => ResidentChainLoss::Mse,
        _ => ResidentChainLoss::CrossEntropyMean,
    };
    let want = ResidentEvalWant {
        classes: case.metrics,
        logits: false,
    };

    gemm_launch_diag_reset();
    let total_before = gemm_launch_diag_snapshot();
    let mut timer = Timer {
        time: Duration::ZERO,
        n: 0,
    };

    // 開始時: store 構築（初期 upload も H2D 全体に含める）と葉の取得。
    let t_store = Instant::now();
    let (mut store, sec_start) = measure(|| DeviceParamStore::new(&tape, &refs).expect("store"));
    timer.time += t_store.elapsed();
    timer.n += 1;
    let leaves: Vec<ResidentLeaf<'_>> = store.snapshot_resident_params(&tape).expect("leaves");
    let (nodes, layers) = build(case.kind, &leaves, &cfg);

    let (mut sec_step, mut sec_val) = (Sec::default(), Sec::default());
    let (mut max_step, mut max_val) = (Sec::default(), Sec::default());
    let (mut n_steps, mut n_vals) = (0u64, 0u64);
    let mut first_step_allocs = 0u64;
    let mut upload_h2d_seen = 0u64;

    for _epoch in 0..EPOCHS {
        let mut start = 0;
        while start < case.train_rows {
            let n = BATCH.min(case.train_rows - start);
            let (loss_v, sec_one) = measure(|| {
                let (x, y) = upload_pair(case.kind, &store, &tape, start, n, false, &mut timer);
                let handle = train_step_device_chain_nodes_with_optimizer(
                    &mut store, &tape, &x, &y, &nodes, &opt, loss_kind,
                )
                .expect("train step");
                store.read_train_step_loss(&tape, &handle).expect("loss")
            });
            assert!(loss_v.is_finite(), "{}: loss が有限でない", case.label);
            if n_steps == 0 {
                first_step_allocs = sec_one.allocs;
            }
            upload_h2d_seen += sec_one.h2d;
            sec_step.add(sec_one);
            max_step.h2d = max_step.h2d.max(sec_one.h2d);
            max_step.d2h = max_step.d2h.max(sec_one.d2h);
            max_step.waits = max_step.waits.max(sec_one.waits);
            n_steps += 1;
            start += n;
        }
        let mut vstart = 0;
        while vstart < case.val_rows {
            let n = BATCH.min(case.val_rows - vstart);
            let (res, sec_one) = measure(|| {
                let (x, y) = upload_pair(case.kind, &store, &tape, vstart, n, true, &mut timer);
                evaluate_device_chain_layers(&store, &tape, &x, &y, &layers, loss_kind, want)
                    .expect("evaluate")
            });
            assert!(res.0.is_finite(), "{}: val loss が有限でない", case.label);
            sec_val.add(sec_one);
            max_val.h2d = max_val.h2d.max(sec_one.h2d);
            max_val.d2h = max_val.d2h.max(sec_one.d2h);
            max_val.waits = max_val.waits.max(sec_one.waits);
            n_vals += 1;
            vstart += n;
        }
        // epoch 末: callback なしのためスナップショットなし（c_e = 0）。
    }

    let (_synced, sec_final) =
        measure(|| sync_params_and_optimizer_state_to_host(&store, &tape).expect("sync"));
    let total = Sec::of(gemm_launch_diag_snapshot().since(total_before));

    assert!(
        first_step_allocs > 0,
        "{}: 初回 step で確保が数えられていない",
        case.label
    );
    assert!(
        upload_h2d_seen > 0,
        "{}: upload の H2D が数えられていない",
        case.label
    );
    assert!(
        total.waits > 0,
        "{}: 待ちが 1 回も数えられていない",
        case.label
    );

    // §12 の上限（k=0・S=0・c_e=0）。
    let (e, bt, bv) = (
        EPOCHS as u64,
        n_steps / EPOCHS as u64,
        n_vals / EPOCHS as u64,
    );
    let m = if case.metrics { 2 } else { 1 };
    let (pu, su, ce_sum) = (p as u64, 0u64, 0u64);
    let bound_h2d = (pu + su) + e * 2 * (bt + bv);
    let bound_d2h = e * (bt + bv * m) + pu * ce_sum + pu + su;
    let bound_waits = e * (bt + bv * m) + ce_sum + 1;
    let within = total.h2d <= bound_h2d && total.d2h <= bound_d2h && total.waits <= bound_waits;
    let dev = "cuda-repro";
    for (section, s) in [
        ("start", sec_start),
        ("train_steps", sec_step),
        ("train_step_max", max_step),
        ("val_batches", sec_val),
        ("val_batch_max", max_val),
        ("epoch_end", Sec::default()),
        ("final_sync", sec_final),
    ] {
        println!(
            "FIT_ON_TRANSFER case={} device={dev} section={section} h2d={} d2h={} waits={} allocs={} verdict=observed",
            case.label, s.h2d, s.d2h, s.waits, s.allocs
        );
    }
    println!(
        "FIT_ON_TRANSFER case={} device={dev} section=total h2d={} d2h={} waits={} allocs={} \
         h2d_upload_calls={} h2d_wall_us={} bound_h2d={bound_h2d} bound_d2h={bound_d2h} \
         bound_waits={bound_waits} E={e} Bt={bt} Bv={bv} P={p} S={su} m={m} ce={ce_sum} \
         within={within} verdict=observed",
        case.label,
        total.h2d,
        total.d2h,
        total.waits,
        total.allocs,
        timer.n,
        timer.time.as_micros()
    );
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn fit_on_transfer_counts_are_recorded_cnn_transformer() {
    assert_default_settings();
    for case in cases() {
        run_case(&case);
    }
}
