//! 常駐学習チェーンの MultiheadAttention 混在列（`ResidentChainNode`。イシュー #4580。親 #4508。
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §21.11）の CUDA 実機必須テスト。
//! CPU 版（`backend-cpu/tests/mha_mixed_train_chain_parity.rs`）・Metal 版と同型で、#4579 で入れた
//! `CudaBackendOps::multihead_attention_backward_device_tracked` が autodiff のノード列
//! （`train_step_device_chain_nodes_with_loss`）の中で forward・backward・SGD 更新まで通ることを固める。
//! autodiff → backend の依存は `architecture_boundaries.rs` が禁じるため、実機テストは backend-cuda 側に置く。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test mha_train_chain_real_device -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # 判定
//! 比較先は**同一デバイス（CUDA）の Tape 経路**（チェーンの部品を共有しない独立経路。Embedding は
//! `Var::embedding`、Linear は `reshape → matmul → add → 活性化`、LayerNorm は `Var::layer_norm`、MHA は
//! `MultiheadAttentionVars::forward`、最後は `mse_loss`〈mean〉→ `DeviceParamStore::backward` → `step`〈SGD〉）。
//! step ごとの loss・全パラメータ勾配・更新後パラメータを `to_bits()` の完全一致（NaN はクラス一致）で比べる。
//! **bit 不一致が出ても本ファイルでは REQ-2 統一複合判定へ切り替えない**。実測値を記録して所有者へ戻す
//! （tolerance・`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`・baseline は不変）。
//! ローカル GPU での参考実行は「実機検証済み」とは扱わない（GB10 の正式な記録は #4509）。
//!
//! # 契約テスト
//! - Residual を含む列: CUDA の `residual_add_device_tracked` は未実装（既定の `Unsupported`）のため、書き込み前に
//!   `Unsupported` が返り、store は poison せずパラメータも変わらない。
//! - `B*L` が転置の grid.y 上限を超える形: MHA backward の `Unsupported` は、MHA が末尾なら書き込み前
//!   （poison しない）、後ろに Linear があれば書き込み後（`KernelLaunchFailed` へ変換して poison）。

// Tape 側の参照で非推奨の `DeviceParamStore::register_resident_leaves`（D2H を伴う旧経路）を使うため。
// 比較用の参照を `register_resident_params` 系へ移したら外す。
#![allow(deprecated)]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, read_train_chain_grads, snapshot_params_to_host,
    train_step_device_chain_nodes_with_loss, upload_embedding_ids_seq,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf, SgdConfig};
use fandhe_ai_autodiff::{Tape, Var};
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::{Activation, BackendError, Tensor};

const EPS: f32 = 1e-5;

/// 共有 context を使うため、ファイル内のテストを直列化する（`compare`・契約テストの冒頭で取る）。
fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}
fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

/// 学習テストが発散して NaN 同士の比較（クラス一致）に潜らないよう、weight は fan-in で割って小さめにする。
fn scaled(seed: u64, shape: &[usize], fan_in: usize) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    let s = 1.0 / (fan_in as f32).sqrt();
    let d: Vec<f32> = rand_vec(seed, n).iter().map(|v| v * s).collect();
    Tensor::new(d, shape).unwrap()
}

fn tensor(seed: u64, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(rand_vec(seed, n), shape).unwrap()
}

fn ids_tensor(seed: u64, shape: &[usize], vocab: usize) -> Tensor<i32> {
    let n: usize = shape.iter().product();
    let v: Vec<i32> = Xorshift64Star::new(seed)
        .fill_vec(n)
        .iter()
        .map(|r| ((r * vocab as f32) as usize).min(vocab - 1) as i32)
        .collect();
    Tensor::new(v, shape).unwrap()
}

fn same_bits(x: f32, y: f32) -> bool {
    if x.is_nan() || y.is_nan() {
        x.is_nan() && y.is_nan()
    } else {
        x.to_bits() == y.to_bits()
    }
}

fn slice_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(*x, *y), "{ctx}: index {i}: {x} vs {y}");
    }
}

fn data(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().unwrap().to_vec()
}

/// 層の仕様。
#[derive(Clone, Copy)]
enum S {
    /// `(語彙数, 次元, padding_idx)`。
    Emb(usize, usize, Option<usize>),
    /// `(γ を持つか, β を持つか)`。
    Ln(bool, bool),
    /// `(head 数, bias を持つか)`。
    Mha(usize, bool),
    Flat,
    /// `(出力幅, 活性化, bias を持つか)`。
    Lin(usize, Activation, bool),
}

/// 層の記述（パラメータの slot 付き）。
#[derive(Clone, Copy)]
enum D {
    Emb {
        w: usize,
        pad: Option<usize>,
    },
    Ln {
        g: Option<usize>,
        b: Option<usize>,
    },
    Mha {
        w: [usize; 4],
        b: [Option<usize>; 4],
        h: usize,
    },
    Flat,
    Lin {
        w: usize,
        b: Option<usize>,
        act: Activation,
    },
}

struct Built {
    ps: Vec<Tensor<f32>>,
    ds: Vec<D>,
    /// 最終出力の幅（Flatten 後なら `L*d` を経た値）。
    n_last: usize,
    flat: bool,
    vocab: Option<usize>,
}

/// `e`: x を直接受ける列の最終軸（Embedding 先頭では使わない）。`l`: 系列長（Flatten の幅の計算に使う）。
fn build(e: usize, l: usize, layers: &[S], seed: u64) -> Built {
    let mut ps: Vec<Tensor<f32>> = Vec::new();
    let mut ds = Vec::new();
    let mut width = e;
    let mut flat = false;
    let mut vocab = None;
    let mut sd = seed;
    let mut next = || {
        sd += 17;
        sd
    };
    for s in layers {
        match *s {
            S::Emb(v, dim, pad) => {
                ds.push(D::Emb { w: ps.len(), pad });
                ps.push(scaled(next(), &[v, dim], 4));
                width = dim;
                vocab = Some(v);
            }
            S::Ln(g, b) => {
                let gi = g.then(|| {
                    ps.push(tensor(next(), &[width]));
                    ps.len() - 1
                });
                let bi = b.then(|| {
                    ps.push(tensor(next(), &[width]));
                    ps.len() - 1
                });
                ds.push(D::Ln { g: gi, b: bi });
            }
            S::Mha(h, bias) => {
                let mut w = [0usize; 4];
                let mut b = [None; 4];
                for i in 0..4 {
                    w[i] = ps.len();
                    ps.push(scaled(next(), &[width, width], width));
                    if bias {
                        b[i] = Some(ps.len());
                        ps.push(scaled(next(), &[width], width));
                    }
                }
                ds.push(D::Mha { w, b, h });
            }
            S::Flat => {
                ds.push(D::Flat);
                width *= l;
                flat = true;
            }
            S::Lin(n, act, bias) => {
                let w = ps.len();
                ps.push(scaled(next(), &[width, n], width));
                let b = bias.then(|| {
                    ps.push(scaled(next(), &[n], width));
                    ps.len() - 1
                });
                ds.push(D::Lin { w, b, act });
                width = n;
            }
        }
    }
    Built {
        ps,
        ds,
        n_last: width,
        flat,
        vocab,
    }
}

/// 1 step 分の入力（ids か x のどちらか）と目標。
struct StepData {
    ids: Option<Tensor<i32>>,
    x: Option<Tensor<f32>>,
    y: Tensor<f32>,
    b: usize,
    l: usize,
}

/// `data_seed` は入力（ids / x）の種、`y_seed` は目標 y の種。通常は同値で、感度確認だけ y を固定して ids を替える。
fn make_steps(
    built: &Built,
    e: usize,
    steps: &[(usize, usize)],
    data_seed: u64,
    y_seed: u64,
) -> Vec<StepData> {
    steps
        .iter()
        .enumerate()
        .map(|(i, &(b, l))| {
            let sd = data_seed + 1000 * i as u64;
            let y_shape: Vec<usize> = if built.flat {
                vec![b, built.n_last]
            } else {
                vec![b, l, built.n_last]
            };
            let (ids, x) = match built.vocab {
                Some(v) if matches!(built.ds[0], D::Emb { .. }) => {
                    (Some(ids_tensor(sd, &[b, l], v)), None)
                }
                _ => (None, Some(tensor(sd, &[b, l, e]))),
            };
            StepData {
                ids,
                x,
                y: tensor(y_seed + 1000 * i as u64 + 500, &y_shape),
                b,
                l,
            }
        })
        .collect()
}

fn act_var<'t>(v: &Var<'t>, act: Activation) -> Var<'t> {
    match act {
        Activation::None => *v,
        Activation::Relu => v.relu(),
        other => panic!("unexpected activation {other:?}"),
    }
}

/// Tape 参照の結果（step ごとの loss・全パラメータ勾配・更新後パラメータ）。
struct TapeRun {
    losses: Vec<f32>,
    grads: Vec<Vec<Vec<f32>>>,
    params: Vec<Tensor<f32>>,
}

fn tape_run(built: &Built, steps: &[StepData], sgd: &SgdConfig) -> TapeRun {
    let tape0 = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let refs: Vec<&Tensor<f32>> = built.ps.iter().collect();
    let mut store = DeviceParamStore::new(&tape0, &refs).unwrap();
    let mut run = TapeRun {
        losses: Vec::new(),
        grads: Vec::new(),
        params: Vec::new(),
    };
    for st in steps {
        let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
        let leaves = store.register_resident_leaves(&tape).unwrap();
        let mut cur: Var<'_> = match built.ds[0] {
            D::Emb { w, pad } => leaves[w].embedding(st.ids.as_ref().unwrap(), pad).unwrap(),
            _ => tape.var_no_grad(st.x.as_ref().unwrap()),
        };
        for d in &built.ds {
            match *d {
                D::Emb { .. } => {}
                D::Lin { w, b, act } => {
                    let shape = cur.to_tensor().shape().to_vec();
                    let (k, n) = (shape[shape.len() - 1], built.ps[w].shape()[1]);
                    let rows: usize = shape[..shape.len() - 1].iter().product();
                    let mut o = cur.reshape(&[rows, k]).unwrap().matmul(&leaves[w]).unwrap();
                    if let Some(b) = b {
                        o = o.add(&leaves[b]).unwrap();
                    }
                    let mut back = shape[..shape.len() - 1].to_vec();
                    back.push(n);
                    cur = act_var(&o, act).reshape(&back).unwrap();
                }
                D::Ln { g, b } => {
                    cur = cur
                        .layer_norm(g.map(|i| &leaves[i]), b.map(|i| &leaves[i]), EPS)
                        .unwrap();
                }
                D::Mha { w, b, h } => {
                    let lv = |i: usize| LinearVars {
                        weight: leaves[w[i]],
                        bias: b[i].map(|j| leaves[j]),
                    };
                    let mha = MultiheadAttentionVars::new(h, lv(0), lv(1), lv(2), lv(3)).unwrap();
                    cur = mha.forward(&cur, &cur, &cur, None, false).unwrap();
                }
                D::Flat => cur = cur.flatten(1, 2).unwrap(),
            }
        }
        let loss = cur.mse_loss(&tape.var_no_grad(&st.y)).unwrap();
        run.losses
            .push(loss.to_tensor().contiguous().as_slice().unwrap()[0]);
        let grads = store.backward(&tape, &loss).unwrap();
        run.grads.push(
            leaves
                .iter()
                .map(|leaf| data(grads.get(leaf).unwrap().expect("勾配がある")))
                .collect(),
        );
        store.step(&tape, &grads, sgd).unwrap();
    }
    run.params = snapshot_params_to_host(&store, &tape0).unwrap();
    run
}

/// チェーン側を `steps` 回回し、Tape 参照と step ごとに bit で比べる。戻り値は step ごとの loss。
fn compare(
    ctx: &str,
    (e, layers): (usize, &[S]),
    steps: &[(usize, usize)],
    sgd: &SgdConfig,
    data_seed: u64,
) -> Vec<f32> {
    compare_with_y_seed(ctx, (e, layers), steps, sgd, data_seed, data_seed)
}

/// `compare` の本体。目標 y の種を入力の種と別に指定できる。
fn compare_with_y_seed(
    ctx: &str,
    (e, layers): (usize, &[S]),
    steps: &[(usize, usize)],
    sgd: &SgdConfig,
    data_seed: u64,
    y_seed: u64,
) -> Vec<f32> {
    let _guard = serialize();
    let l0 = steps[0].1;
    if layers.iter().any(|s| matches!(s, S::Flat)) {
        assert!(
            steps.iter().all(|s| s.1 == l0),
            "Flatten は系列長を固定する"
        );
    }
    let built = build(e, l0, layers, 100);
    let step_data = make_steps(&built, e, steps, data_seed, y_seed);
    let want = tape_run(&built, &step_data, sgd);
    assert!(
        want.losses.iter().all(|v| v.is_finite()),
        "{ctx}: reference diverged: {:?}",
        want.losses
    );

    let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let refs: Vec<&Tensor<f32>> = built.ps.iter().collect();
    let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let nodes: Vec<ResidentChainNode<'_, '_>> = built
        .ds
        .iter()
        .map(|d| match *d {
            D::Emb { w, pad } => ResidentChainNode::Embedding {
                weight: &leaves[w],
                padding_idx: pad,
            },
            D::Ln { g, b } => ResidentChainNode::LayerNorm {
                weight: g.map(|i| &leaves[i]),
                bias: b.map(|i| &leaves[i]),
                eps: EPS,
            },
            D::Mha { w, b, h } => ResidentChainNode::MultiheadAttention {
                q_weight: &leaves[w[0]],
                q_bias: b[0].map(|i| &leaves[i]),
                k_weight: &leaves[w[1]],
                k_bias: b[1].map(|i| &leaves[i]),
                v_weight: &leaves[w[2]],
                v_bias: b[2].map(|i| &leaves[i]),
                out_weight: &leaves[w[3]],
                out_bias: b[3].map(|i| &leaves[i]),
                num_heads: h,
            },
            D::Flat => ResidentChainNode::Flatten {
                start_dim: 1,
                end_dim: 2,
            },
            D::Lin { w, b, act } => ResidentChainNode::Linear {
                weight: &leaves[w],
                bias: b.map(|i| &leaves[i]),
                act,
            },
        })
        .collect();
    let mut losses = Vec::new();
    for (step, st) in step_data.iter().enumerate() {
        let x_res = match (&st.ids, &st.x) {
            (Some(ids), _) => {
                upload_embedding_ids_seq(&store, &tape, ids, built.vocab.unwrap(), st.b, st.l)
                    .unwrap()
            }
            (_, Some(x)) => store.upload_resident_input(&tape, x).unwrap(),
            _ => unreachable!(),
        };
        let y_res = store.upload_resident_input(&tape, &st.y).unwrap();
        let loss = train_step_device_chain_nodes_with_loss(
            &mut store,
            &tape,
            &x_res,
            &y_res,
            &nodes,
            sgd,
            ResidentChainLoss::Mse,
        )
        .unwrap();
        let got = store.read_train_step_loss(&tape, &loss).unwrap();
        assert!(
            same_bits(got, want.losses[step]),
            "{ctx}: loss[{step}] {got} vs {}",
            want.losses[step]
        );
        losses.push(got);
        let g = read_train_chain_grads(&store, &tape)
            .unwrap()
            .expect("成功した step の直後は勾配が読める");
        assert_eq!(g.len(), built.ps.len(), "{ctx}: grad count");
        for (i, t) in g.iter().enumerate() {
            slice_bits_eq(
                &data(t),
                &want.grads[step][i],
                &format!("{ctx}: step {step} grad[{i}]"),
            );
        }
    }
    let params = snapshot_params_to_host(&store, &tape).unwrap();
    for (i, (a, w)) in params.iter().zip(&want.params).enumerate() {
        assert_eq!(a.shape(), w.shape(), "{ctx}: param[{i}] shape");
        slice_bits_eq(&data(a), &data(w), &format!("{ctx}: param[{i}]"));
    }
    losses
}

fn plain_sgd() -> SgdConfig {
    SgdConfig::new(5e-2)
}

const E: usize = 8;

/// (a) トークンごと: Embedding → MHA → Linear。step ごとに `(B, L)` を替える（端の `B=1・L=1` を含む）。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn embedding_mha_linear_token_wise_matches_tape() {
    compare(
        "emb-mha-lin",
        (
            E,
            &[
                S::Emb(7, E, None),
                S::Mha(2, true),
                S::Lin(5, Activation::None, true),
            ],
        ),
        &[(2, 3), (2, 3), (3, 4), (1, 1), (2, 5)],
        &plain_sgd(),
        1,
    );
}

/// (b) Embedding → MHA → Flatten → Linear(Relu) → Linear（`fit_on` の受け入れ形）。momentum・nesterov も回す。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn embedding_mha_flatten_linear_matches_tape() {
    let layers = [
        S::Emb(7, E, Some(1)),
        S::Mha(2, true),
        S::Flat,
        S::Lin(10, Activation::Relu, true),
        S::Lin(4, Activation::None, true),
    ];
    let steps = [(2, 3), (3, 3), (1, 3), (2, 3)];
    compare("emb-mha-flat-lin", (E, &layers), &steps, &plain_sgd(), 2);
    for (momentum, nesterov) in [(0.9f32, false), (0.9, true)] {
        let mut sgd = SgdConfig::new(2e-2)
            .with_momentum(momentum)
            .with_weight_decay(0.001);
        if nesterov {
            sgd = sgd.with_nesterov(true);
        }
        compare(
            &format!("emb-mha-flat-lin momentum={momentum} nesterov={nesterov}"),
            (E, &layers),
            &steps,
            &sgd,
            3,
        );
    }
}

/// (c) 先頭 LayerNorm（rank 3 の x）→ MHA → LayerNorm → Linear。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn layer_norm_mha_layer_norm_linear_matches_tape() {
    compare(
        "ln-mha-ln-lin",
        (
            E,
            &[
                S::Ln(true, true),
                S::Mha(4, true),
                S::Ln(true, true),
                S::Lin(6, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        4,
    );
}

/// (d) Embedding → Linear(Relu・幅 E) → MHA → LayerNorm（γ のみ）: Linear の dX が MHA の上流を経由する。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn embedding_linear_mha_layer_norm_matches_tape() {
    compare(
        "emb-lin-mha-ln",
        (
            E,
            &[
                S::Emb(9, 6, None),
                S::Lin(E, Activation::Relu, true),
                S::Mha(2, true),
                S::Ln(true, false),
            ],
        ),
        &[(2, 3), (2, 3), (3, 2)],
        &plain_sgd(),
        5,
    );
}

/// (e) MHA → MHA → Flatten → LayerNorm → Linear: Flatten の直後が LayerNorm（幅 `L*E`）。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn mha_mha_flatten_layer_norm_linear_matches_tape() {
    compare(
        "mha-mha-flat-ln-lin",
        (
            E,
            &[
                S::Mha(2, true),
                S::Mha(4, false),
                S::Flat,
                S::Ln(true, true),
                S::Lin(3, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 3), (1, 3)],
        &plain_sgd(),
        6,
    );
}

/// (f) Embedding(padding_idx) → LayerNorm → bias なしの MHA → Flatten → bias なしの Linear。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn embedding_layer_norm_mha_flatten_matches_tape() {
    compare(
        "emb-ln-mha-flat-lin",
        (
            E,
            &[
                S::Emb(6, E, Some(0)),
                S::Ln(true, true),
                S::Mha(2, false),
                S::Flat,
                S::Lin(5, Activation::None, false),
            ],
        ),
        &[(2, 4), (3, 4), (2, 4)],
        &plain_sgd(),
        7,
    );
}

/// (g) 末尾が Linear(Relu)（`allow_final_activation = true` の内部入口）。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn trailing_relu_linear_matches_tape() {
    compare(
        "emb-mha-flat-lin-relu",
        (
            E,
            &[
                S::Emb(7, E, None),
                S::Mha(2, true),
                S::Flat,
                S::Lin(6, Activation::Relu, true),
            ],
        ),
        &[(2, 3), (2, 3)],
        &plain_sgd(),
        8,
    );
}

/// 感度確認: 目標 y とパラメータを固定して入力 ids だけを替えると loss が変わる（入力に依存しない定数を比べていない）。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn the_comparison_is_sensitive_to_the_input_ids() {
    let layers = [
        S::Emb(7, E, None),
        S::Mha(2, true),
        S::Flat,
        S::Lin(4, Activation::None, true),
    ];
    let a = compare_with_y_seed("sens-a", (E, &layers), &[(2, 3)], &plain_sgd(), 11, 11);
    let b = compare_with_y_seed("sens-b", (E, &layers), &[(2, 3)], &plain_sgd(), 12, 11);
    assert_ne!(a[0].to_bits(), b[0].to_bits());
}
/// (h) MHA だけの列（bias あり・なし × head 数 1・2・4）。step ごとに `(B, L)` を替える。momentum・nesterov・
/// weight_decay も回す。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn mha_only_matches_tape() {
    let steps = [(2, 3), (3, 4), (1, 1), (2, 5)];
    for (h, bias) in [(1, true), (2, false), (4, true)] {
        compare(
            &format!("mha-only h={h} bias={bias}"),
            (E, &[S::Mha(h, bias)]),
            &steps,
            &plain_sgd(),
            20 + h as u64,
        );
    }
    let sgd = SgdConfig::new(2e-2)
        .with_momentum(0.9)
        .with_nesterov(true)
        .with_weight_decay(0.001);
    compare(
        "mha-only momentum",
        (E, &[S::Mha(2, true)]),
        &steps,
        &sgd,
        30,
    );
}

/// (i) MHA → Linear(Relu) → Linear（token-wise。Flatten なし）。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn mha_token_wise_linears_match_tape() {
    compare(
        "mha-lin-relu-lin",
        (
            E,
            &[
                S::Mha(2, true),
                S::Lin(12, Activation::Relu, true),
                S::Lin(3, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        40,
    );
}

/// 契約テストの入力（MHA は `[B, L, E]`、x と y は同形）。
fn contract_inputs(e: usize, b: usize, l: usize, seed: u64) -> (Tensor<f32>, Tensor<f32>) {
    (tensor(seed, &[b, l, e]), tensor(seed + 1, &[b, l, e]))
}

fn mha_params(e: usize, extra_linear: bool) -> Vec<Tensor<f32>> {
    let mut ps: Vec<Tensor<f32>> = (0..4).map(|i| scaled(200 + i, &[e, e], e.max(1))).collect();
    if extra_linear {
        ps.push(scaled(300, &[e, e], e.max(1)));
    }
    ps
}

fn mha_node<'a, 't>(leaves: &'a [ResidentLeaf<'t>], h: usize) -> ResidentChainNode<'a, 't> {
    ResidentChainNode::MultiheadAttention {
        q_weight: &leaves[0],
        q_bias: None,
        k_weight: &leaves[1],
        k_bias: None,
        v_weight: &leaves[2],
        v_bias: None,
        out_weight: &leaves[3],
        out_bias: None,
        num_heads: h,
    }
}

/// 契約 a: Residual を含む列は CUDA に `residual_add_device_tracked` がなく、forward の書き込み前に
/// `Unsupported` となる。store は poison せず、パラメータも変わらず、続く MHA だけの列の step は成功する。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn residual_chain_is_rejected_before_any_write_and_does_not_poison() {
    let _guard = serialize();
    let e = 8;
    let ps = mha_params(e, false);
    let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let (x, y) = contract_inputs(e, 2, 3, 50);
    let xr = store.upload_resident_input(&tape, &x).unwrap();
    let yr = store.upload_resident_input(&tape, &y).unwrap();
    let before = snapshot_params_to_host(&store, &tape).unwrap();

    let nodes = [
        mha_node(&leaves, 2),
        ResidentChainNode::Residual { start: 0 },
    ];
    let err = train_step_device_chain_nodes_with_loss(
        &mut store,
        &tape,
        &xr,
        &yr,
        &nodes,
        &plain_sgd(),
        ResidentChainLoss::Mse,
    )
    .expect_err("CUDA の Residual は未実装");
    assert!(
        matches!(err, BackendError::Unsupported(_)),
        "書き込み前の Unsupported のまま返る: {err:?}"
    );
    let after = snapshot_params_to_host(&store, &tape).unwrap();
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        slice_bits_eq(&data(a), &data(b), &format!("param[{i}] は不変"));
    }
    let nodes = [mha_node(&leaves, 2)];
    train_step_device_chain_nodes_with_loss(
        &mut store,
        &tape,
        &xr,
        &yr,
        &nodes,
        &plain_sgd(),
        ResidentChainLoss::Mse,
    )
    .expect("poison していなければ MHA だけの列は通る");
}

/// 1 回の step の結果と、続く小さい形の step が通るか（poison していないか）。
///
/// `with_tail`: `true` なら MHA の後ろに Flatten → Linear（`[l * 1, 1]`）を置く。この Linear の dW は MHA backward
/// より前に書かれ、行数は `B`（`B*L` より小さい）なので、MHA 側だけが grid.y 上限に当たる形を作れる
/// （Linear が MHA の直前の行数を持つと、Linear の GEMM が先に同じ上限で拒否してしまうため）。
fn grid_limit_run(with_tail: bool, b: usize, l: usize) -> (Result<(), BackendError>, bool) {
    let mut ps = mha_params(1, with_tail);
    if with_tail {
        ps[4] = scaled(300, &[l, 1], l);
    }
    let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let mut nodes = vec![mha_node(&leaves, 1)];
    if with_tail {
        nodes.push(ResidentChainNode::Flatten {
            start_dim: 1,
            end_dim: 2,
        });
        nodes.push(ResidentChainNode::Linear {
            weight: &leaves[4],
            bias: None,
            act: Activation::None,
        });
    }
    let step = |store: &mut DeviceParamStore, b: usize, seed: u64| -> Result<(), BackendError> {
        let x = tensor(seed, &[b, l, 1]);
        let y = if with_tail {
            tensor(seed + 1, &[b, 1])
        } else {
            tensor(seed + 1, &[b, l, 1])
        };
        let xr = store
            .upload_resident_input(&tape, &x)
            .map_err(|e| BackendError::Unsupported(format!("upload: {e:?}")))?;
        let yr = store
            .upload_resident_input(&tape, &y)
            .map_err(|e| BackendError::Unsupported(format!("upload: {e:?}")))?;
        train_step_device_chain_nodes_with_loss(
            store,
            &tape,
            &xr,
            &yr,
            &nodes,
            &plain_sgd(),
            ResidentChainLoss::Mse,
        )
        .map(|_| ())
    };
    let r = step(&mut store, b, 60);
    let next_ok = step(&mut store, 2, 62).is_ok();
    (r, next_ok)
}

/// 契約 b: `B*L` が転置の grid.y 上限（`65_535 * 32 = 2_097_120` 行）を 1 超える形。`E = 1`・`h = 1` なので
/// メモリは小さい。MHA が末尾なら backward の `Unsupported` は書き込み前（poison しない）、後ろに Flatten → Linear が
/// あれば書き込み後（`KernelLaunchFailed` へ変換して poison する）。境界の `B*L = 2_097_120` は通る。
#[test]
#[ignore = "CUDA 実機必須（GB10 の正式記録は #4509）"]
fn transpose_grid_limit_is_pre_write_for_trailing_mha_and_poisons_after_a_write() {
    let _guard = serialize();
    const LIMIT: usize = 65_535 * 32;

    let (r, next_ok) = grid_limit_run(false, LIMIT + 1, 1);
    let err = r.expect_err("上限超過は MHA backward が拒否する");
    assert!(
        matches!(err, BackendError::Unsupported(_)),
        "MHA が末尾なら書き込み前の Unsupported: {err:?}"
    );
    assert!(next_ok, "書き込み前の拒否は store を poison しない");

    // B*L = 2 * 1_048_561 = 2_097_122 > LIMIT。Linear の行数は B = 1_048_561 で上限内。
    let (r, next_ok) = grid_limit_run(true, 1_048_561, 2);
    let err = r.expect_err("上限超過は MHA backward が拒否する");
    assert!(
        matches!(err, BackendError::KernelLaunchFailed(_)),
        "Linear の dW 書き込み後なら KernelLaunchFailed へ変換される: {err:?}"
    );
    assert!(!next_ok, "書き込み後の失敗は store を poison する");

    let (r, next_ok) = grid_limit_run(false, LIMIT, 1);
    r.expect("境界の B*L = 2_097_120 は通る");
    assert!(next_ok);
}
