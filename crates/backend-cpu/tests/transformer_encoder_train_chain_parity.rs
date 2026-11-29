//! 常駐学習チェーンの `TransformerEncoderLayer` 内部合成（イシュー #4497。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）の受け入れ基準対応テスト。
//!
//! # 対象
//! TEL 1 層を `MultiheadAttention → Residual{start=k} → LayerNorm → Linear(Relu) → Linear(None) →
//! Residual{start=k+3} → LayerNorm`（dropout = 0・post-norm）の 7 ノードへ展開した列を、常駐チェーン
//! （`mha_train.rs` の残差ノード）で forward・backward・SGD 更新する。
//!
//! # 判定
//! 比較先は同じ CPU の Tape 経路。参照経路はこのテストの中だけで組み、チェーンの部品を一切共有しない独立経路
//! である（MHA は `MultiheadAttentionVars::forward(cur, cur, cur)`、残差は `Var::add`〈skip が左辺〉、
//! Linear は `[rows, k]` へ `reshape` → `matmul` → `add` → 活性化、LayerNorm は `Var::layer_norm`。最後は
//! `mse_loss`〈mean〉→ `DeviceParamStore::backward` → `step`〈SGD〉）。参照経路が TEL の意味論と同じ計算である
//! ことは、`TransformerEncoderLayer::bind(..).forward` との bit 一致（別テスト）で固定する。
//!
//! 既定は `to_bits()` の bit 完全一致（NaN はクラス一致）。tolerance・`RELATIVE_TOLERANCE`・
//! `ABSOLUTE_RESCUE_THRESHOLD` は変えない。実測で bit 一致しなかった構成だけ、同一デバイスの Tape 参照との
//! REQ-2 統一複合判定へ切り替える（下の「bit 一致の構成」「REQ-2 に切り替えた構成」を参照）。
//!
//! # 置き場
//! facade の `src/` にテストを置くと `api_surface` の承認済みファイル一覧を広げることになるため、
//! `src/` を走査しない本ファイル（backend-cpu の統合テスト）に置く（`mha_mixed_train_chain_parity.rs` と同じ）。
//! 実機（CUDA・Metal・ROCm）の残差部品は実装しないので、実機依存のテスト（`#[ignore]`）はない。
//!
//! # bit 一致の構成・REQ-2 に切り替えた構成
//! - bit 一致: TEL 単独・TEL→Linear・TEL→Flatten→Linear・momentum／nesterov（TEL が先頭で、最初の残差は
//!   `start == 0` で合流せず、FFN 側の残差の skip 元〈linear1〉の勾配は Tape と同じ 2 項・同じ順になる）。
//! - bit 一致（#4499。Mean）: MHA→Mean→Linear・TEL→Mean（末尾）・TEL→Mean→Linear・TEL→Mean→LayerNorm→Linear・
//!   momentum／nesterov。Embedding→TEL→Mean→Linear（ハンズオン形）は Embedding の勾配が REQ-2（下と同じ理由）。
//! - REQ-2: MHA を先頭に持つブロックの skip 元より前にパラメータがある列（Embedding→TEL・LayerNorm→TEL・TEL×2）。
//!   Tape は skip 元の勾配を `((g_R + dv) + dk) + dq` の順に累積し、チェーンは MHA backward 部品の内部の
//!   `(dv + dk) + dq` へ `g_R` を足す（`g_R + ((dv + dk) + dq)`）ので結合順が違う。skip 元より前のパラメータの
//!   勾配と 2 step 目以降だけ `fandhe_ai_backend_cpu::compare` の fail 0 で比べ、step 0 の loss と skip 元より後ろの
//!   勾配・更新後の値は bit で比べ続ける。実測値は決定記録 `docs/compat-gpu-fit-entry-decision.md` §17 の #4497。

#![allow(deprecated)]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::nn::{
    FeedForwardActivation, LayerNorm, Linear, LinearVars, MultiheadAttention,
    MultiheadAttentionVars, TransformerEncoderLayer,
};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, read_train_chain_grads, snapshot_params_to_host,
    train_step_device_chain_nodes_with_loss, upload_embedding_ids_seq,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, SgdConfig};
use fandhe_ai_autodiff::{Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{Activation, Tensor};

const EPS: f32 = 1e-5;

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
    Flat,
    /// 系列軸の平均 `Mean(dim = 1, keepdim = false)`（#4499）。
    Mean,
    /// MHA 単体（残差・LayerNorm なし）: `(head 数, bias を持つか)`（#4499）。
    Mha(usize, bool),
    /// `(出力幅, 活性化, bias を持つか)`。
    Lin(usize, Activation, bool),
    /// TEL 1 層（7 ノード）: `(head 数, FFN の中間幅, MHA・Linear が bias を持つか)`。
    Tel(usize, usize, bool),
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
    Mean,
    Lin {
        w: usize,
        b: Option<usize>,
        act: Activation,
    },
    /// 残差ノード（`start` はノード列の添字）。
    Res {
        start: usize,
    },
}

/// γ・β をもつ LayerNorm のパラメータを積み、その記述を返す。
fn push_ln(ps: &mut Vec<Tensor<f32>>, width: usize, sg: u64, sb: u64) -> D {
    ps.push(tensor(sg, &[width]));
    let g = ps.len() - 1;
    ps.push(tensor(sb, &[width]));
    D::Ln {
        g: Some(g),
        b: Some(ps.len() - 1),
    }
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
            S::Flat => {
                ds.push(D::Flat);
                width *= l;
                flat = true;
            }
            S::Mean => {
                // 系列軸が消えるので y は `[B, n]`（`flat` と同じ扱い）。
                ds.push(D::Mean);
                flat = true;
            }
            S::Mha(h, bias) => {
                let d = width;
                let mut w = [0usize; 4];
                let mut b = [None; 4];
                for i in 0..4 {
                    w[i] = ps.len();
                    ps.push(scaled(next(), &[d, d], d));
                    if bias {
                        b[i] = Some(ps.len());
                        ps.push(scaled(next(), &[d], d));
                    }
                }
                ds.push(D::Mha { w, b, h });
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
            S::Tel(h, ff, bias) => {
                let d = width;
                let k = ds.len();
                let mut w = [0usize; 4];
                let mut b = [None; 4];
                for i in 0..4 {
                    w[i] = ps.len();
                    ps.push(scaled(next(), &[d, d], d));
                    if bias {
                        b[i] = Some(ps.len());
                        ps.push(scaled(next(), &[d], d));
                    }
                }
                ds.push(D::Mha { w, b, h });
                ds.push(D::Res { start: k });
                ds.push(push_ln(&mut ps, d, next(), next()));
                let w1 = ps.len();
                ps.push(scaled(next(), &[d, ff], d));
                let b1 = bias.then(|| {
                    ps.push(scaled(next(), &[ff], d));
                    ps.len() - 1
                });
                ds.push(D::Lin {
                    w: w1,
                    b: b1,
                    act: Activation::Relu,
                });
                let w2 = ps.len();
                ps.push(scaled(next(), &[ff, d], ff));
                let b2 = bias.then(|| {
                    ps.push(scaled(next(), &[d], ff));
                    ps.len() - 1
                });
                ds.push(D::Lin {
                    w: w2,
                    b: b2,
                    act: Activation::None,
                });
                ds.push(D::Res { start: k + 3 });
                ds.push(push_ln(&mut ps, d, next(), next()));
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

fn make_steps(built: &Built, e: usize, steps: &[(usize, usize)], data_seed: u64) -> Vec<StepData> {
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
                y: tensor(sd + 500, &y_shape),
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

fn tape_run(built: &Built, steps: &[StepData], sgd: &SgdConfig, drop_res: bool) -> TapeRun {
    let tape0 = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let refs: Vec<&Tensor<f32>> = built.ps.iter().collect();
    let mut store = DeviceParamStore::new(&tape0, &refs).unwrap();
    let mut run = TapeRun {
        losses: Vec::new(),
        grads: Vec::new(),
        params: Vec::new(),
    };
    for st in steps {
        let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
        let leaves = store.register_resident_leaves(&tape).unwrap();
        let mut cur: Var<'_> = match built.ds[0] {
            D::Emb { w, pad } => leaves[w].embedding(st.ids.as_ref().unwrap(), pad).unwrap(),
            _ => tape.var_no_grad(st.x.as_ref().unwrap()),
        };
        // 各ノードの入力（残差の skip 側）。`ins[i]` はノード `i` が読む値。
        let mut ins: Vec<Var<'_>> = Vec::new();
        for d in &built.ds {
            ins.push(cur);
            match *d {
                D::Emb { .. } => {}
                D::Res { start } => {
                    // 参照の感度確認用（`drop_res`）: 残差を 1 本落とす。
                    if !drop_res {
                        cur = ins[start].add(&cur).unwrap();
                    }
                }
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
                D::Mean => cur = cur.mean_dims(&[1], false).unwrap(),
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
/// 判定方式。
#[derive(Clone, Copy)]
enum Judge {
    /// すべて bit 一致。
    Bit,
    /// skip 元に勾配が要る構成（MHA を先頭に持つブロックの skip 元より前にパラメータがある列）。skip 元より前の
    /// パラメータ（slot `< upstream_slots`）の勾配は、チェーンが `g_R + ((dv + dk) + dq)` と合流するのに対し Tape は
    /// `((g_R + dv) + dk) + dq` と累積するため結合順が違い、bit 一致しない。その勾配・以後の step の loss・勾配・
    /// パラメータだけ REQ-2 統一複合判定（`fandhe_ai_backend_cpu::compare`）で比べ、step 0 の loss と
    /// skip 元より後ろのパラメータの勾配・更新後値は bit で比べ続ける。
    Req2 { upstream_slots: usize },
}

/// REQ-2 判定で比べた要素の集計（§17 の実測値）。
#[derive(Default)]
struct Req2Stats {
    total: usize,
    differing: usize,
    max_abs: f64,
    max_rel: f64,
}

/// `strict` なら bit 一致、そうでなければ REQ-2 統一複合判定（fail 0）で比べて `stats` へ集計する。
fn check(ctx: &str, got: &[f32], want: &[f32], strict: bool, stats: &mut Req2Stats) {
    if strict {
        slice_bits_eq(got, want, ctx);
        return;
    }
    let report = fandhe_ai_backend_cpu::compare(got, want).unwrap();
    assert_eq!(report.fail_count, 0, "{ctx}: REQ-2 fail {report:?}");
    stats.total += got.len();
    stats.differing += got
        .iter()
        .zip(want)
        .filter(|(x, y)| !same_bits(**x, **y))
        .count();
    stats.max_abs = stats.max_abs.max(report.max_abs_diff);
    stats.max_rel = stats.max_rel.max(report.max_rel_err);
}

fn compare(
    ctx: &str,
    (e, layers): (usize, &[S]),
    steps: &[(usize, usize)],
    sgd: &SgdConfig,
    data_seed: u64,
    (drop_res, judge): (bool, Judge),
) -> Vec<f32> {
    // `strict(step, slot)`: bit 一致で比べるか。
    let strict = |step: usize, slot: usize| match judge {
        Judge::Bit => true,
        Judge::Req2 { upstream_slots } => step == 0 && slot >= upstream_slots,
    };
    let mut stats = Req2Stats::default();
    let l0 = steps[0].1;
    if layers.iter().any(|s| matches!(s, S::Flat)) {
        assert!(
            steps.iter().all(|s| s.1 == l0),
            "Flatten は系列長を固定する"
        );
    }
    let built = build(e, l0, layers, 100);
    let step_data = make_steps(&built, e, steps, data_seed);
    let want = tape_run(&built, &step_data, sgd, drop_res);
    assert!(
        want.losses.iter().all(|v| v.is_finite()),
        "{ctx}: reference diverged: {:?}",
        want.losses
    );

    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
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
            D::Mean => ResidentChainNode::Mean {
                dim: 1,
                keepdim: false,
            },
            D::Lin { w, b, act } => ResidentChainNode::Linear {
                weight: &leaves[w],
                bias: b.map(|i| &leaves[i]),
                act,
            },
            D::Res { start } => ResidentChainNode::Residual { start },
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
        // loss は全パラメータに依存するので、step 0 の loss（forward は skip 元より前でも同じ演算）は bit、
        // 以後（更新後のパラメータが ulp で違う）は REQ-2。
        check(
            &format!("{ctx}: loss[{step}]"),
            &[got],
            &[want.losses[step]],
            matches!(judge, Judge::Bit) || step == 0,
            &mut stats,
        );
        losses.push(got);
        let g = read_train_chain_grads(&store, &tape)
            .unwrap()
            .expect("成功した step の直後は勾配が読める");
        assert_eq!(g.len(), built.ps.len(), "{ctx}: grad count");
        for (i, t) in g.iter().enumerate() {
            check(
                &format!("{ctx}: step {step} grad[{i}]"),
                &data(t),
                &want.grads[step][i],
                strict(step, i),
                &mut stats,
            );
        }
    }
    let params = snapshot_params_to_host(&store, &tape).unwrap();
    for (i, (a, w)) in params.iter().zip(&want.params).enumerate() {
        assert_eq!(a.shape(), w.shape(), "{ctx}: param[{i}] shape");
        // 最終の更新後パラメータ: 1 step だけなら skip 元より後ろは bit、複数 step なら REQ-2。
        check(
            &format!("{ctx}: param[{i}]"),
            &data(a),
            &data(w),
            strict(steps.len() - 1, i),
            &mut stats,
        );
    }
    if matches!(judge, Judge::Req2 { .. }) {
        eprintln!(
            "REQ2-STATS {ctx}: compared={} differing_bits={} max_abs_diff={:e} max_rel_err={:e}",
            stats.total, stats.differing, stats.max_abs, stats.max_rel
        );
    }
    losses
}

fn plain_sgd() -> SgdConfig {
    SgdConfig::new(5e-2)
}

const E: usize = 8;

/// 残差を落とさない通常の比較（bit 一致）。
fn cmp(
    ctx: &str,
    spec: (usize, &[S]),
    steps: &[(usize, usize)],
    sgd: &SgdConfig,
    data_seed: u64,
) -> Vec<f32> {
    compare(ctx, spec, steps, sgd, data_seed, (false, Judge::Bit))
}

/// skip 元より前に `upstream_slots` 個のパラメータがある構成の比較（上の [`Judge::Req2`]）。
fn cmp_req2(
    ctx: &str,
    spec: (usize, &[S]),
    steps: &[(usize, usize)],
    sgd: &SgdConfig,
    data_seed: u64,
    upstream_slots: usize,
) -> Vec<f32> {
    compare(
        ctx,
        spec,
        steps,
        sgd,
        data_seed,
        (false, Judge::Req2 { upstream_slots }),
    )
}

/// (a) TEL 単独（x → TEL）。head 数 1・2・4、bias あり・なし。step ごとに `(B, L)` を替える（端の `B=1・L=1` を含む）。
#[test]
fn encoder_layer_alone_matches_tape() {
    for (h, bias) in [(2, true), (1, true), (4, false)] {
        cmp(
            &format!("tel h={h} bias={bias}"),
            (E, &[S::Tel(h, 16, bias)]),
            &[(2, 3), (2, 3), (3, 4), (1, 1), (2, 5)],
            &plain_sgd(),
            1,
        );
    }
}

/// (b) TEL → Linear（トークンごと）／TEL → Flatten → Linear（`fit_on` の想定形）。
#[test]
fn encoder_layer_then_linear_matches_tape() {
    cmp(
        "tel-lin",
        (E, &[S::Tel(2, 12, true), S::Lin(5, Activation::None, true)]),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        2,
    );
    cmp(
        "tel-flat-lin",
        (
            E,
            &[
                S::Tel(2, 12, true),
                S::Flat,
                S::Lin(6, Activation::Relu, true),
                S::Lin(3, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 3), (1, 3)],
        &plain_sgd(),
        3,
    );
}

/// (c) 先頭が Embedding（padding_idx あり・なし）・LayerNorm の列の後ろに TEL を置く。MHA を先頭に持つブロックの
/// skip 元に勾配が要る構成（Tape の累積順と結合順が違いうる）。
#[test]
fn encoder_layer_after_embedding_or_layer_norm_matches_tape() {
    for pad in [None, Some(1)] {
        cmp_req2(
            &format!("emb-tel pad={pad:?}"),
            (E, &[S::Emb(7, E, pad), S::Tel(2, 12, true)]),
            &[(2, 3), (3, 4), (1, 2)],
            &plain_sgd(),
            4,
            1,
        );
    }
    cmp_req2(
        "ln-tel",
        (E, &[S::Ln(true, true), S::Tel(2, 12, true)]),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        5,
        2,
    );
}

/// (d) TEL を 2 層重ねる（2 層目の最初の残差は `start == 7`）。
#[test]
fn two_encoder_layers_match_tape() {
    cmp_req2(
        "tel-tel",
        (E, &[S::Tel(2, 12, true), S::Tel(4, 12, true)]),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        6,
        16,
    );
    cmp_req2(
        "emb-tel-tel-flat-lin",
        (
            E,
            &[
                S::Emb(7, E, Some(0)),
                S::Tel(2, 12, true),
                S::Tel(2, 12, false),
                S::Flat,
                S::Lin(4, Activation::None, true),
            ],
        ),
        &[(2, 3), (2, 3)],
        &plain_sgd(),
        7,
        17,
    );
}

/// (e) momentum・nesterov・weight decay の SGD。
#[test]
fn encoder_layer_with_momentum_matches_tape() {
    for nesterov in [false, true] {
        let mut sgd = SgdConfig::new(2e-2)
            .with_momentum(0.9)
            .with_weight_decay(0.001);
        if nesterov {
            sgd = sgd.with_nesterov(true);
        }
        cmp(
            &format!("tel momentum nesterov={nesterov}"),
            (
                E,
                &[
                    S::Tel(2, 12, true),
                    S::Flat,
                    S::Lin(3, Activation::None, true),
                ],
            ),
            &[(2, 3), (3, 3), (1, 3), (2, 3)],
            &sgd,
            8,
        );
    }
}

/// 感度確認: 参照側だけ残差を落とすと比較が失敗する（残差の結線そのものを比べている）。
#[test]
fn dropping_a_residual_in_the_reference_is_detected() {
    let r = std::panic::catch_unwind(|| {
        compare(
            "dropped-residual",
            (E, &[S::Tel(2, 12, true)]),
            &[(2, 3)],
            &plain_sgd(),
            9,
            (true, Judge::Bit),
        )
    });
    assert!(r.is_err(), "参照から残差を落としても一致してしまった");
}

/// 参照経路（手組みの Tape）が `TransformerEncoderLayer` の意味論と同じ計算であることの固定:
/// 同じパラメータから作った `TransformerEncoderLayer::bind(..).forward` の loss と全 16 パラメータ勾配が、
/// 参照経路と bit 一致する（1 step 目）。
#[test]
fn reference_path_equals_the_transformer_encoder_layer_module() {
    let (b, l) = (2usize, 3usize);
    let built = build(E, l, &[S::Tel(2, 12, true)], 100);
    let steps = make_steps(&built, E, &[(b, l)], 21);
    let want = tape_run(&built, &steps, &plain_sgd(), false);

    // ds = [Mha, Res, Ln, Lin, Lin, Res, Ln]
    let (D::Mha { w, b: mb, h }, D::Ln { g: g1, b: b1 }, D::Lin { w: w1, b: lb1, .. }) =
        (built.ds[0], built.ds[2], built.ds[3])
    else {
        panic!("unexpected layout");
    };
    let (D::Lin { w: w2, b: lb2, .. }, D::Ln { g: g2, b: b2 }) = (built.ds[4], built.ds[6]) else {
        panic!("unexpected layout");
    };
    let t = |i: usize| built.ps[i].clone();
    let lin = |wi: usize, bi: Option<usize>| Linear::from_parameters(t(wi), bi.map(t)).unwrap();
    let attn = MultiheadAttention::from_parameters(
        h,
        lin(w[0], mb[0]),
        lin(w[1], mb[1]),
        lin(w[2], mb[2]),
        lin(w[3], mb[3]),
    )
    .unwrap();
    let ln = |g: Option<usize>, bi: Option<usize>| {
        LayerNorm::from_parameters(g.map(t), bi.map(t), EPS).unwrap()
    };
    let layer = TransformerEncoderLayer::from_parameters(
        attn,
        lin(w1, lb1),
        lin(w2, lb2),
        ln(g1, b1),
        ln(g2, b2),
        FeedForwardActivation::Relu,
    )
    .unwrap();

    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let vars = layer.bind(&tape);
    let x = tape.var_no_grad(steps[0].x.as_ref().unwrap());
    let out = vars.forward(&x, None, false).unwrap();
    let loss = out.mse_loss(&tape.var_no_grad(&steps[0].y)).unwrap();
    let got_loss = loss.to_tensor().contiguous().as_slice().unwrap()[0];
    assert!(same_bits(got_loss, want.losses[0]), "loss");
    let grads = tape.backward(&loss).unwrap();
    let mut pairs: Vec<(usize, Var<'_>)> = Vec::new();
    for (i, proj) in [
        &vars.self_attn.q,
        &vars.self_attn.k,
        &vars.self_attn.v,
        &vars.self_attn.out,
    ]
    .into_iter()
    .enumerate()
    {
        pairs.push((w[i], proj.weight));
        if let (Some(bi), Some(bv)) = (mb[i], proj.bias) {
            pairs.push((bi, bv));
        }
    }
    for (lv, wi, bi) in [(&vars.linear1, w1, lb1), (&vars.linear2, w2, lb2)] {
        pairs.push((wi, lv.weight));
        if let (Some(bi), Some(bv)) = (bi, lv.bias) {
            pairs.push((bi, bv));
        }
    }
    for (nv, gi, bi) in [(&vars.norm1, g1, b1), (&vars.norm2, g2, b2)] {
        if let (Some(gi), Some(gv)) = (gi, nv.weight) {
            pairs.push((gi, gv));
        }
        if let (Some(bi), Some(bv)) = (bi, nv.bias) {
            pairs.push((bi, bv));
        }
    }
    assert_eq!(pairs.len(), built.ps.len(), "全パラメータを突き合わせる");
    for (slot, var) in pairs {
        let g = data(grads.get(&var).unwrap().expect("勾配がある"));
        slice_bits_eq(&g, &want.grads[0][slot], &format!("grad[{slot}]"));
    }
}

/// (f) Mean（#4499）。TEL・MHA の後ろの系列平均をチェーンで通し、Tape（`mean_dims(&[1], false)`）と bit で比べる。
/// 対象: MHA→Mean→Linear・TEL→Mean（末尾）・TEL→Mean→Linear・TEL→Mean→LayerNorm→Linear・
/// TEL→Flatten→Linear とは別に Mean を含む momentum／nesterov。
#[test]
fn mean_after_attention_matches_tape() {
    cmp(
        "mha-mean-lin",
        (
            E,
            &[S::Mha(2, true), S::Mean, S::Lin(5, Activation::None, true)],
        ),
        &[(2, 3), (3, 4), (1, 1), (2, 5)],
        &plain_sgd(),
        31,
    );
    cmp(
        "tel-mean",
        (E, &[S::Tel(2, 12, true), S::Mean]),
        &[(2, 3), (3, 4), (1, 1)],
        &plain_sgd(),
        32,
    );
    cmp(
        "tel-mean-lin",
        (
            E,
            &[
                S::Tel(2, 12, true),
                S::Mean,
                S::Lin(6, Activation::Relu, true),
                S::Lin(3, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 4), (1, 2)],
        &plain_sgd(),
        33,
    );
    cmp(
        "tel-mean-ln-lin",
        (
            E,
            &[
                S::Tel(2, 12, true),
                S::Mean,
                S::Ln(true, true),
                S::Lin(4, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 4)],
        &plain_sgd(),
        34,
    );
    let sgd = SgdConfig::new(2e-2).with_momentum(0.9).with_nesterov(true);
    cmp(
        "tel-mean-lin momentum",
        (
            E,
            &[
                S::Tel(2, 12, true),
                S::Mean,
                S::Lin(3, Activation::None, true),
            ],
        ),
        &[(2, 3), (3, 3), (1, 3)],
        &sgd,
        35,
    );
}

/// (g) ハンズオン形: Embedding → TEL → Mean → Linear（skip 元より前に Embedding のパラメータがあるため、
/// TEL 内の残差合流の結合順が Tape と違い REQ-2 で比べる。#4497 と同じ分割）。
#[test]
fn handson_shape_embedding_tel_mean_linear_matches_tape() {
    for pad in [None, Some(1)] {
        cmp_req2(
            &format!("emb-tel-mean-lin pad={pad:?}"),
            (
                E,
                &[
                    S::Emb(7, E, pad),
                    S::Tel(2, 12, true),
                    S::Mean,
                    S::Lin(3, Activation::None, true),
                ],
            ),
            &[(2, 3), (3, 4), (1, 2)],
            &plain_sgd(),
            36,
            1,
        );
    }
}
