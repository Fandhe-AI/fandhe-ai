//! `Sequential::fit_on` 系の GPU 学習ループ本体（イシュー #4376。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §4・§6・§9・§12。親 #4357）。
//!
//! # 役割
//! E1（`fit_on_precheck`）を通ったモデルを、常駐 store 上のチェーン
//! （`optim::resident_train_chain`。facade は再エクスポートしない内部入口）で epoch ループとして回す。
//! `run_fit`（CPU の Tape 経路）と同じ学習のバッチ分割・端数バッチ・shuffle（`manual_seed` のグローバル
//! RNG の消費順）・`History` の集計式を使い、実行時に Tape 経路・CPU へ落ちない（書き込み前の
//! `Unsupported` もそのまま返す）。
//!
//! # 呼び出し元
//! `training.rs` の `fit_with_callbacks_named_path_to`（E1 → `EarlyStopping` のリセット → ロガーの
//! `begin_fit` → `set_training(true)` の後に [`Sequential::run_fit_on`] を呼ぶ。`FitPath::Device` のとき）。
//!
//! # 契約の要点
//! - **E2（`Err` のとき呼び出し前の状態が残る）**: ホストのモデルと optimizer の状態は終了時の書き戻しまで
//!   変更しない。例外は学習率で、epoch ごとに `set_lr` を呼ぶため、開始時の値を控えて `Err` の全経路で戻す。
//!   終了時の書き戻しが途中で失敗したときは、控えた重み・optimizer 状態を戻してから `Err` にする
//! - **E4（書き戻しは終了時だけ）**: `sync_params_and_optimizer_state_to_host` が 1 回の同期でパラメータと
//!   Adam 系の `m`・`v` をまとめて取り出す（`MemoryOps::download_many`。待ち ≤ 1）。キー・形状は
//!   `state_dict()` と同じ。Adam 系の状態は呼び出し開始時に `import_adam_state` で取り込み、持ち越す
//! - **学習率**: その epoch 開始時の値を、その epoch のすべての更新へ渡す（`History.lr` と同じ値）
//! - **転送（§12）**: 学習 1 step は H2D 2・D2H 1・待ち 1（x・y の upload と loss の読み出し）。
//!   検証 1 バッチは H2D 2（x・y）・待ち 1。D2H は metrics なしで 1（loss スカラー `[]` のみ）、metrics ありで 2
//!   （loss スカラーと、デバイス行 argmax の予測クラス `[N]`。1 回の `download_many` にまとめるため待ちは 1）
//! - **検証の損失・metrics**: 検証の forward と損失（mean）はデバイス上で行い（`evaluate_device_chain_loss`。
//!   学習 step と同じ損失部品。Tape 経路は使わない・§9）、loss スカラーを読み出す。metrics があるときは
//!   logits `[N, C]` をホストへ転送せず、`argmax_rows_device_tracked`（`BackendOps::argmax` の
//!   `dim = Some(1)` と同じタイブレーク）で予測クラス `[N]`（`f32` の添字）をデバイス上で求め、loss と同じ
//!   `download_many` で取る（転送量は C に比例しない）。metrics の方式は決定記録 §12 の (a2)
//!   （loss と予測クラスの別取得。m = 2）。ホストへ戻す際に有限・整数・範囲内を検査して `i32` にし、
//!   混同行列のカウントは `u64` のままホストが持つため f32 の丸めを通さない
//! - **callbacks**: `LrSchedule`・`CsvLogger`・`JsonLogger`・`Lambda`・`EarlyStopping`・`ModelCheckpoint` は
//!   `run_fit` と同じ順・同じ回数で処理する（`Ema`・`Swa` は E1 が拒否する）。重みのスナップショットを要する
//!   `ModelCheckpoint`・`restore_best_weights = true` の `EarlyStopping`（#4377）は、ホストの `state_dict()`
//!   （終了時まで学習前の重み）ではなく、常駐 store の現在の重みを epoch 末に取り出す
//!   （[`Sequential::snapshot_state_dict`]。連結 params バッファ 1 本の取得で D2H 1・待ち 1。同じ epoch では
//!   最初に要した callback が 1 回だけ取得し後続と共有する。取得に失敗しうる epoch も c_e に数える）。取得条件の判定 → 取得 → 保存 → 確定の順で、
//!   失敗は `Err` として伝播し最良値を確定しない。`restore_best_weights` の復元は正常終了時の書き戻しの後に
//!   だけ行い（`Err` では適用しない。E2）、optimizer の状態と学習率は最終 epoch のまま

use super::*;
use crate::compat::callbacks::CheckpointObserveError;
use crate::compat::sequential::fit_on_nodes::{self, FitOnNode};
use crate::compat::sequential::fit_on_precheck::{FitOnConvNode, FitOnLayerPlan, FitOnRoute};
use fandhe_ai_autodiff::nn::optim::{AdamConfig, AdamWConfig};
use fandhe_ai_autodiff::optim::resident_input::{ResidentInput, TrainStepLoss};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentChainNode, ResidentChainOptimizer,
    ResidentEvalWant, evaluate_device_chain_layers, evaluate_device_chain_loss, import_adam_state,
    snapshot_params_to_host, sync_params_and_optimizer_state_to_host,
    train_step_device_chain_nodes_with_optimizer, train_step_device_chain_with_optimizer,
    upload_class_targets, upload_embedding_ids, upload_embedding_ids_seq,
};
#[cfg(test)]
use fandhe_ai_autodiff::optim::resident_train_chain::{
    evaluate_device_chain_loss_observed, read_train_chain_grads,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_tensor_core::Activation;

/// チェーン実行部分の型（本番は `train_step_device_chain_with_optimizer`。テストだけが差し替える）。
///
/// **契約**: 実行入口が、書き込み前に層の事前検証（`validate_train_step_device_chain_with_optimizer`
/// 相当。副作用なし）を必ず 1 回通す。呼び出し側（`fit_on_train_step`）は検証を重ねない。
/// 差し替え用ランナーは検証を省かず、本番入口へ委譲するか同じ検証を通すこと。
pub(in crate::compat) type FitOnChainRunner = for<'a, 't> fn(
    &mut DeviceParamStore,
    &'t fandhe_ai_autodiff::Tape,
    &ResidentInput,
    &ResidentInput,
    &[(
        &'a ResidentLeaf<'t>,
        Option<&'a ResidentLeaf<'t>>,
        Activation,
    )],
    &ResidentChainOptimizer,
    ResidentChainLoss,
)
    -> Result<TrainStepLoss, BackendError>;

/// `run_fit_on` の差し替え点（公開面には出さない）。本番は `crate::tape_for` と
/// `train_step_device_chain_with_optimizer`。テストは転送・待ちを数える Tape と、chain へ渡った
/// optimizer（学習率）を記録するランナーを、スレッドローカルの上書き
/// （[`FitOnHooks::current`]）で注入する。
pub(in crate::compat) struct FitOnHooks {
    pub(in crate::compat) make_tape:
        std::rc::Rc<dyn Fn(Device) -> Result<crate::Tape, BackendError>>,
    pub(in crate::compat) run_chain: FitOnChainRunner,
}

#[cfg(test)]
thread_local! {
    /// テスト専用の上書き（`cfg(test)` のみ。本番ビルドには存在しない）。
    pub(in crate::compat) static HOOKS_OVERRIDE: std::cell::RefCell<Option<FitOnHooks>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// テスト専用（`cfg(test)` のみ。本番ビルドには存在しない）: 学習バッチの x を、`Some` のあいだ
    /// 実際に処理された順に記録する。CPU の `fit`（`training.rs` のバッチループ）と `fit_on` が同じ
    /// shuffle 順で走ったことを、グローバル RNG の消費位置の一致ではなく**実際のバッチ列**で確かめる
    /// （PR #4470 レビュー指摘）。`None` のときは何もしない。
    pub(in crate::compat) static TRAIN_BATCH_LOG: std::cell::RefCell<Option<Vec<Vec<u32>>>> =
        const { std::cell::RefCell::new(None) };
}

/// [`TRAIN_BATCH_LOG`] が `Some` のとき、学習バッチ `x`（f32 の bit 列）を末尾へ追加する。
#[cfg(test)]
pub(in crate::compat) fn record_train_batch(x: &Tensor<f32>) {
    TRAIN_BATCH_LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            let bits = x
                .contiguous()
                .as_slice()
                .map(|s| s.iter().map(|f| f.to_bits()).collect())
                .unwrap_or_default();
            v.push(bits);
        }
    });
}

/// 1 epoch 分の計時（#4622。記録専用。`cfg(test)` のみで本番ビルドには存在しない）。
#[cfg(test)]
pub(in crate::compat) struct EpochTiming {
    /// (2) バッチループの開始から終了まで（分母。分子の Σread と同じ窓）。
    pub(in crate::compat) train_loop: std::time::Duration,
    /// epoch 先頭（LR 同期の前）から callback 処理の後まで（参考値）。
    pub(in crate::compat) epoch_total: std::time::Duration,
    /// 学習 step ごとの計時。
    pub(in crate::compat) steps: Vec<StepTiming>,
}

/// 学習 1 step の計時（#4622）。
#[cfg(test)]
pub(in crate::compat) struct StepTiming {
    /// `fit_on_train_step` 全体（upload・チェーンの積み込み・loss の読み出し）。
    pub(in crate::compat) step: std::time::Duration,
    /// `read_train_step_loss`（GPU の実行待ちと D2H。純粋な D2H だけではない）。
    pub(in crate::compat) read: std::time::Duration,
}

#[cfg(test)]
thread_local! {
    /// テスト専用: `Some` のあいだ epoch・step ごとの壁時計を記録する（#4622。決定記録 §17・#4435 の判断材料）。
    /// `None`（既定）では `Instant::now()` もデバイス呼び出しも足さず、§12 の転送・待ちの回数は変わらない。
    pub(in crate::compat) static FIT_ON_TIMING_LOG: std::cell::RefCell<Option<Vec<EpochTiming>>> =
        const { std::cell::RefCell::new(None) };
    /// 直近の `read_step_loss` の所要時間（`fit_on_epochs` が step の計時と組にして取り出す）。
    static LAST_STEP_READ: std::cell::Cell<Option<std::time::Duration>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn timing_enabled() -> bool {
    FIT_ON_TIMING_LOG.with(|l| l.borrow().is_some())
}

/// 学習 step の loss の読み出し（`fit_on_train_step`・`fit_on_train_step_nodes` の 3 経路が共有する）。
/// 本番では `DeviceParamStore::read_train_step_loss` への委譲だけ。`cfg(test)` で計時ログが有効なときだけ
/// 前後の時間を `LAST_STEP_READ` に残す（#4622）。
fn read_step_loss(
    store: &DeviceParamStore,
    tape: &crate::Tape,
    handle: &TrainStepLoss,
) -> Result<f32, BackendError> {
    #[cfg(test)]
    if timing_enabled() {
        let t0 = Instant::now();
        let r = store.read_train_step_loss(&tape.0, handle);
        LAST_STEP_READ.with(|c| c.set(Some(t0.elapsed())));
        return r;
    }
    store.read_train_step_loss(&tape.0, handle)
}

#[cfg(test)]
thread_local! {
    /// テスト専用（`cfg(test)` のみ。本番ビルドには存在しない）: 学習 step ごとの loss を、`Some` のあいだ
    /// 実際に読み出した順に記録する（#4378。epoch 加重平均に隠れるバッチごとの不一致を比べるため）。
    pub(in crate::compat) static TRAIN_STEP_LOSS_LOG: std::cell::RefCell<Option<Vec<f32>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// テスト専用（`cfg(test)` のみ。本番ビルドには存在しない）: 学習 step ごとに、チェーンの optimizer 段が
    /// 実際に読んだ勾配ワークスペース（各パラメータの勾配を連結した f32 列。`read_train_chain_grads`）を、
    /// `Some` のあいだ step 順に記録する（#4378。決定記録 §13 追加の決定 11: CE × Adam／AdamW は
    /// 各 step の loss と更新に使った勾配を REQ-2 で判定する）。`None` のときは何も読まない。
    pub(in crate::compat) static TRAIN_STEP_GRAD_LOG: std::cell::RefCell<Option<Vec<Vec<f32>>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// テスト専用（`cfg(test)` のみ。本番ビルドには存在しない）: 検証バッチごとの実際の logits と、
    /// metrics 計算に使われた予測クラスを、`Some` のあいだ実行順に記録する（#4378。PR #4473 レビュー:
    /// `val_loss`・最終 `predict` では各 epoch の分類結果を代用できないため）。CPU の `fit`
    /// （`run_evaluate_with_metrics`）と `fit_on`（`fit_on_evaluate`）の両方が同じ形式で追加する。
    pub(in crate::compat) static VAL_BATCH_LOG: std::cell::RefCell<Option<Vec<ValBatchRecord>>> =
        const { std::cell::RefCell::new(None) };
}

/// [`VAL_BATCH_LOG`] の 1 要素（1 検証バッチ）。
#[cfg(test)]
#[derive(Clone, Debug)]
pub(in crate::compat) struct ValBatchRecord {
    /// そのバッチの logits（`[n, C]` または MSE の出力）。
    pub(in crate::compat) logits: Tensor<f32>,
    /// metrics の計算に実際に使われた予測クラス（metrics が空のとき `None`）。
    pub(in crate::compat) classes: Option<Vec<i32>>,
}

/// [`VAL_BATCH_LOG`] が `Some` のとき、1 検証バッチ分を末尾へ追加する。
#[cfg(test)]
pub(in crate::compat) fn record_val_batch(logits: Tensor<f32>, classes: Option<Vec<i32>>) {
    VAL_BATCH_LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            v.push(ValBatchRecord { logits, classes });
        }
    });
}

/// 学習チェーンのノード列へ葉を割り当てる。`leaves` は `trainable_parameters()` と同じ順。
pub(in crate::compat) fn chain_nodes<'a, 't>(
    nodes: &[FitOnNode],
    leaves: &'a [ResidentLeaf<'t>],
) -> Option<Vec<ResidentChainNode<'a, 't>>> {
    let mut cur = leaves.iter();
    let mut out: Vec<ResidentChainNode<'a, 't>> = Vec::with_capacity(nodes.len());
    for n in nodes {
        // TransformerEncoder（#4498）は 7 ノードへ展開して追加し、次のノードへ進む。
        if let FitOnNode::TransformerEncoder {
            num_heads,
            mha_bias,
            linear1_bias,
            linear2_bias,
            norm1_weight,
            norm1_bias,
            norm1_eps,
            norm2_weight,
            norm2_bias,
            norm2_eps,
            ..
        } = *n
        {
            // 葉は `TransformerEncoderLayer::named_parameters` の順（self_attn → linear1 → linear2 →
            // norm1 → norm2）に並ぶが、チェーンのノード順は MHA → Residual → norm1 → linear1 → linear2 →
            // Residual → norm2 で異なる。先に葉を名前付きで取り出してからノードを組む。
            let q_weight = cur.next()?;
            let q_bias = if mha_bias { Some(cur.next()?) } else { None };
            let k_weight = cur.next()?;
            let k_bias = if mha_bias { Some(cur.next()?) } else { None };
            let v_weight = cur.next()?;
            let v_bias = if mha_bias { Some(cur.next()?) } else { None };
            let out_weight = cur.next()?;
            let out_bias = if mha_bias { Some(cur.next()?) } else { None };
            let l1_weight = cur.next()?;
            let l1_bias = if linear1_bias {
                Some(cur.next()?)
            } else {
                None
            };
            let l2_weight = cur.next()?;
            let l2_bias = if linear2_bias {
                Some(cur.next()?)
            } else {
                None
            };
            let n1_weight = if norm1_weight {
                Some(cur.next()?)
            } else {
                None
            };
            let n1_bias = if norm1_bias { Some(cur.next()?) } else { None };
            let n2_weight = if norm2_weight {
                Some(cur.next()?)
            } else {
                None
            };
            let n2_bias = if norm2_bias { Some(cur.next()?) } else { None };
            // skip 元は「この層への入力」＝展開前に出力済みのノード数（Flatten より後ろの TEL は
            // `validate_flatten` が拒否するため、チェーンのノード添字と一致する）。
            let k = out.len();
            out.push(ResidentChainNode::MultiheadAttention {
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                num_heads,
            });
            out.push(ResidentChainNode::Residual { start: k });
            out.push(ResidentChainNode::LayerNorm {
                weight: n1_weight,
                bias: n1_bias,
                eps: norm1_eps,
            });
            out.push(ResidentChainNode::Linear {
                weight: l1_weight,
                bias: l1_bias,
                act: Activation::Relu,
            });
            out.push(ResidentChainNode::Linear {
                weight: l2_weight,
                bias: l2_bias,
                act: Activation::None,
            });
            out.push(ResidentChainNode::Residual { start: k + 3 });
            out.push(ResidentChainNode::LayerNorm {
                weight: n2_weight,
                bias: n2_bias,
                eps: norm2_eps,
            });
            continue;
        }
        out.push(match *n {
            FitOnNode::Embedding { padding_idx, .. } => ResidentChainNode::Embedding {
                weight: cur.next()?,
                padding_idx,
            },
            FitOnNode::LayerNorm {
                eps,
                has_weight,
                has_bias,
                ..
            } => {
                let weight = if has_weight { Some(cur.next()?) } else { None };
                let bias = if has_bias { Some(cur.next()?) } else { None };
                ResidentChainNode::LayerNorm { weight, bias, eps }
            }
            FitOnNode::Linear {
                has_bias,
                activation,
                ..
            } => {
                let weight = cur.next()?;
                let bias = if has_bias { Some(cur.next()?) } else { None };
                ResidentChainNode::Linear {
                    weight,
                    bias,
                    act: activation,
                }
            }
            FitOnNode::Mha {
                num_heads,
                has_bias,
                ..
            } => {
                let q_weight = cur.next()?;
                let q_bias = if has_bias { Some(cur.next()?) } else { None };
                let k_weight = cur.next()?;
                let k_bias = if has_bias { Some(cur.next()?) } else { None };
                let v_weight = cur.next()?;
                let v_bias = if has_bias { Some(cur.next()?) } else { None };
                let out_weight = cur.next()?;
                let out_bias = if has_bias { Some(cur.next()?) } else { None };
                ResidentChainNode::MultiheadAttention {
                    q_weight,
                    q_bias,
                    k_weight,
                    k_bias,
                    v_weight,
                    v_bias,
                    out_weight,
                    out_bias,
                    num_heads,
                }
            }
            // Flatten はパラメータを持たない（葉を消費しない。#4536）。
            FitOnNode::Flatten {
                start_dim, end_dim, ..
            } => ResidentChainNode::Flatten { start_dim, end_dim },
            // Mean はパラメータを持たない（葉を消費しない。#4499）。
            FitOnNode::Mean { dim, keepdim, .. } => ResidentChainNode::Mean { dim, keepdim },
            // 上の `if let` で処理済み。
            FitOnNode::TransformerEncoder { .. } => return None,
        });
    }
    cur.next().is_none().then_some(out)
}

/// 検証（eval）チェーンの層記述へ葉を割り当てる（[`chain_nodes`] と同じ消費順）。
pub(in crate::compat) fn chain_layers<'a, 't>(
    nodes: &[FitOnNode],
    leaves: &'a [ResidentLeaf<'t>],
) -> Option<Vec<ResidentChainLayer<'a, 't>>> {
    let mapped = chain_nodes(nodes, leaves)?;
    mapped
        .into_iter()
        .map(|n| match n {
            ResidentChainNode::Linear { weight, bias, act } => {
                Some(ResidentChainLayer::Linear { weight, bias, act })
            }
            ResidentChainNode::LayerNorm { weight, bias, eps } => {
                Some(ResidentChainLayer::LayerNorm { weight, bias, eps })
            }
            ResidentChainNode::Embedding {
                weight,
                padding_idx,
            } => Some(ResidentChainLayer::Embedding {
                weight,
                padding_idx,
            }),
            ResidentChainNode::MultiheadAttention {
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                num_heads,
            } => Some(ResidentChainLayer::MultiheadAttention {
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                num_heads,
            }),
            // `chain_nodes` が作らない種別。Flatten の入る計画（MHA 列。#4536）は eval チェーンが受けない
            // ため、E1 の `eval_chain_is_buildable` が検証データ付きを store 生成前に拒否し、ここへは届かない
            // （届いたら内部契約違反として呼び出し側の `ok_or_else` が型付きエラーにする）。
            _ => None,
        })
        .collect()
}

impl FitOnHooks {
    /// 本番の差し替え点（`tape_for`・内部入口そのまま）。
    fn production() -> Self {
        FitOnHooks {
            make_tape: std::rc::Rc::new(crate::tape_for),
            run_chain: train_step_device_chain_with_optimizer,
        }
    }

    /// 現在有効な差し替え点。`cfg(test)` でテストが上書きしていればそれ、なければ本番。
    pub(in crate::compat) fn current() -> Self {
        #[cfg(test)]
        {
            let overridden = HOOKS_OVERRIDE.with(|h| {
                h.borrow().as_ref().map(|o| FitOnHooks {
                    make_tape: std::rc::Rc::clone(&o.make_tape),
                    run_chain: o.run_chain,
                })
            });
            if let Some(h) = overridden {
                return h;
            }
        }
        Self::production()
    }
}

/// CNN 経路の計画（[`FitOnConvNode`] 列）と常駐パラメータの葉から、学習チェーンのノード列を組む。
/// 葉は `trainable_parameters()` と同じ順（層順に weight → bias〈ある場合のみ〉）で消費し、過不足は `None`
/// （呼び出し元は内部契約違反の `InvalidArgument` にする。黙って別 slot を更新しない）。
/// 内部入口の型（`ResidentChainNode`）の参照はこのファイルに閉じる（`api_surface` の許可リスト対象）。
fn conv_chain_nodes<'a, 't>(
    nodes: &'a [FitOnConvNode],
    leaves: &'a [ResidentLeaf<'t>],
) -> Option<Vec<ResidentChainNode<'a, 't>>> {
    let mut cursor = leaves.iter();
    let mut out = Vec::with_capacity(nodes.len());
    for n in nodes {
        out.push(match n {
            FitOnConvNode::Conv2d {
                has_bias,
                params,
                act,
                ..
            } => {
                let weight = cursor.next()?;
                let bias = if *has_bias {
                    Some(cursor.next()?)
                } else {
                    None
                };
                ResidentChainNode::Conv2d {
                    weight,
                    bias,
                    params,
                    act: *act,
                }
            }
            FitOnConvNode::MaxPool2d { params, .. } => ResidentChainNode::MaxPool2d { params },
            FitOnConvNode::Flatten { .. } => ResidentChainNode::Flatten {
                start_dim: 1,
                end_dim: 3,
            },
            FitOnConvNode::Linear { has_bias, act, .. } => {
                let weight = cursor.next()?;
                let bias = if *has_bias {
                    Some(cursor.next()?)
                } else {
                    None
                };
                ResidentChainNode::Linear {
                    weight,
                    bias,
                    act: *act,
                }
            }
        });
    }
    cursor.next().is_none().then_some(out)
}

/// [`conv_chain_nodes`] の検証（eval）版。`ResidentChainLayer` の列を組む（葉の消費規則は同じ）。
fn conv_eval_layers<'a, 't>(
    nodes: &'a [FitOnConvNode],
    leaves: &'a [ResidentLeaf<'t>],
) -> Option<Vec<ResidentChainLayer<'a, 't>>> {
    let mut cursor = leaves.iter();
    let mut out = Vec::with_capacity(nodes.len());
    for n in nodes {
        out.push(match n {
            FitOnConvNode::Conv2d {
                has_bias,
                params,
                act,
                ..
            } => {
                let weight = cursor.next()?;
                let bias = if *has_bias {
                    Some(cursor.next()?)
                } else {
                    None
                };
                ResidentChainLayer::Conv2d {
                    weight,
                    bias,
                    params: params.clone(),
                    act: *act,
                }
            }
            FitOnConvNode::MaxPool2d { params, .. } => ResidentChainLayer::MaxPool2d {
                params: params.clone(),
            },
            FitOnConvNode::Flatten { .. } => ResidentChainLayer::Flatten {
                start_dim: 1,
                end_dim: 3,
            },
            FitOnConvNode::Linear { has_bias, act, .. } => {
                let weight = cursor.next()?;
                let bias = if *has_bias {
                    Some(cursor.next()?)
                } else {
                    None
                };
                ResidentChainLayer::Linear {
                    weight,
                    bias,
                    act: *act,
                }
            }
        });
    }
    cursor.next().is_none().then_some(out)
}

/// 損失と target 型の不整合（`T::loss_for` と同じ本文。E1 が損失を Mse／CrossEntropy に絞っている）。
fn loss_target_mismatch(loss: Loss, target_is_f32: bool) -> AutodiffError {
    if target_is_f32 {
        AutodiffError::InvalidArgument(format!(
            "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<i32> の \
             target（クラス添字）が必要（Tensor<f32> が渡された）"
        ))
    } else {
        AutodiffError::InvalidArgument(format!(
            "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<f32> の target が必要\
             （Tensor<i32> が渡された）"
        ))
    }
}

fn as_f32_targets<T: FitTarget>(y: &Tensor<T>) -> Option<&Tensor<f32>> {
    (y as &dyn std::any::Any).downcast_ref::<Tensor<f32>>()
}

/// 現在の学習率をチェーンの optimizer 指定へ写す（E1 が Sgd〈momentum = 0〉・Adam・AdamW に絞っている）。
fn resident_optimizer(
    opt: &OptimizerState,
    lr: f32,
) -> Result<ResidentChainOptimizer, AutodiffError> {
    Ok(match opt {
        OptimizerState::Sgd(s) => ResidentChainOptimizer::Sgd(SgdConfig { lr, ..*s.config() }),
        OptimizerState::Adam(a) => {
            let c: AdamConfig = *a.config();
            ResidentChainOptimizer::Adam(AdamConfig { lr, ..c })
        }
        OptimizerState::AdamW(a) => {
            let c: AdamWConfig = *a.config();
            ResidentChainOptimizer::AdamW(AdamWConfig { lr, ..c })
        }
        _ => {
            return Err(AutodiffError::Backend(BackendError::Unsupported(
                "Sequential::fit_on: optimizer は GPU の学習ループでは未対応（内部契約違反）"
                    .to_string(),
            )));
        }
    })
}

/// ホスト optimizer の `state_dict()`（Adam 系だけ。SGD〈momentum = 0〉は持ち越す状態がない）。
fn host_optimizer_state(
    opt: &OptimizerState,
) -> Result<Option<HashMap<String, Tensor<f32>>>, AutodiffError> {
    match opt {
        OptimizerState::Adam(a) => a.state_dict().map(Some),
        OptimizerState::AdamW(a) => a.state_dict().map(Some),
        _ => Ok(None),
    }
}

fn load_host_optimizer_state(
    opt: &mut OptimizerState,
    state: HashMap<String, Tensor<f32>>,
) -> Result<(), AutodiffError> {
    match opt {
        OptimizerState::Adam(a) => a.load_state_dict(state),
        OptimizerState::AdamW(a) => a.load_state_dict(state),
        _ => Ok(()),
    }
}

impl Sequential {
    /// `fit_on` 系の本体。`Err` の全経路で学習率を呼び出し前へ戻す（E2）。ホストのモデル・optimizer の
    /// 状態は [`Self::fit_on_epochs`] が終了時の書き戻しまで触らない。
    #[allow(clippy::too_many_arguments)]
    pub(in crate::compat) fn run_fit_on<T: FitTarget>(
        &mut self,
        method: &'static str,
        compiled: &mut Compiled,
        device: Device,
        plan: &FitOnLayerPlan,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        progress: &mut dyn Write,
        hooks: &FitOnHooks,
    ) -> Result<History, AutodiffError> {
        let lr0 = compiled.optimizer.lr();
        let result = self.fit_on_epochs(
            method, compiled, device, plan, x, y, config, validation, callbacks, metrics, progress,
            hooks,
        );
        if result.is_err() {
            // 失敗時にも optimizer の学習率を呼び出し前へ戻す。`set_lr` は開始時に成功した値の再設定で、
            // 失敗しない（失敗しても元のエラーを優先する）。
            let _ = compiled.optimizer.set_lr(lr0);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_on_epochs<T: FitTarget>(
        &mut self,
        method: &'static str,
        compiled: &mut Compiled,
        device: Device,
        plan: &FitOnLayerPlan,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        progress: &mut dyn Write,
        hooks: &FitOnHooks,
    ) -> Result<History, AutodiffError> {
        let to_invalid_arg = |e: fandhe_ai_tensor_core::data::DataError| {
            AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
        };
        let x_dataset = TensorDataset::new(x.clone()).map_err(to_invalid_arg)?;
        let y_dataset = TensorDataset::new(y.clone()).map_err(to_invalid_arg)?;
        let loader_config = DataLoaderConfig::new(config.batch_size)
            .shuffle(config.shuffle)
            .drop_last(config.drop_last);
        let loader =
            DataLoader::new((x_dataset, y_dataset), loader_config).map_err(to_invalid_arg)?;

        let mut loss_hist = Vec::new();
        loss_hist
            .try_reserve_exact(config.epochs)
            .map_err(|_| crate::compat::alloc_failed())?;
        let mut val_loss = Vec::new();
        let mut val_metrics = Vec::new();
        let mut lr_hist = Vec::new();
        lr_hist
            .try_reserve_exact(config.epochs)
            .map_err(|_| crate::compat::alloc_failed())?;
        if validation.is_some() {
            val_loss
                .try_reserve_exact(config.epochs)
                .map_err(|_| crate::compat::alloc_failed())?;
            if !metrics.is_empty() {
                val_metrics
                    .try_reserve_exact(config.epochs)
                    .map_err(|_| crate::compat::alloc_failed())?;
            }
        }
        let mut history = History {
            loss: loss_hist,
            val_loss,
            lr: lr_hist,
            val_metrics,
            stopped_epoch: None,
        };

        // store の生成（H2D 1 回）と、ホストの Adam 系の状態の取り込み（持ち越し。状態がなければ no-op）。
        let tape = (hooks.make_tape)(device).map_err(AutodiffError::Backend)?;
        let mut store = self.init_fit_on_param_store(&tape, plan)?;
        if matches!(
            compiled.optimizer,
            OptimizerState::Adam(_) | OptimizerState::AdamW(_)
        ) {
            let opt = resident_optimizer(&compiled.optimizer, compiled.optimizer.lr())?;
            if let Some(state) = host_optimizer_state(&compiled.optimizer)? {
                import_adam_state(&mut store, &tape.0, &opt, &state)?;
            }
        }

        let verbose_cols: Vec<&'static str> = if config.verbose == Verbosity::Silent {
            Vec::new()
        } else {
            crate::compat::logger_io::columns(validation.is_some(), metrics)
        };

        // 常駐パラメータの葉は slot への参照だけを持ち、全 epoch・学習・検証で共用できる。
        // epoch ごとに取り直すと Tape のノードが epoch 数に比例して蓄積する。
        let leaves = store.snapshot_resident_params(&tape.0)?;

        for epoch_local in 0..config.epochs {
            let epoch_start = (config.verbose != Verbosity::Silent).then(Instant::now);
            #[cfg(test)]
            let timing_on = timing_enabled();
            #[cfg(test)]
            let epoch_t0 = timing_on.then(Instant::now);
            #[cfg(test)]
            let mut step_timings: Vec<StepTiming> = Vec::new();
            // (1) epoch 開始 LR 同期（`run_fit` と同じ。`history.lr` は常に記録する）。
            for cb in callbacks.iter() {
                if let Callback::LrSchedule(ls) = cb {
                    compiled.optimizer.set_lr(ls.lr_for_epoch_begin())?;
                }
            }
            let epoch_lr = compiled.optimizer.lr();
            history.lr.push(epoch_lr);
            let opt = resident_optimizer(&compiled.optimizer, epoch_lr)?;

            // (2) バッチループ。
            #[cfg(test)]
            let loop_t0 = timing_on.then(Instant::now);
            let mut weighted_sum = 0.0f64;
            let mut count = 0usize;
            for batch in loader.iter() {
                let (x_batch, y_batch) = batch.map_err(|e| {
                    AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
                })?;
                #[cfg(test)]
                record_train_batch(&x_batch);
                let n_batch = x_batch.shape().first().copied().unwrap_or(0);
                #[cfg(test)]
                let step_t0 = timing_on.then(Instant::now);
                let loss_scalar = self.fit_on_train_step::<T>(
                    &mut store,
                    &tape,
                    plan,
                    &leaves,
                    compiled.loss,
                    &opt,
                    &x_batch,
                    &y_batch,
                    hooks.run_chain,
                )?;
                #[cfg(test)]
                if let Some(t0) = step_t0 {
                    // 読み出しが記録されない経路は 0 で隠さず fail-closed にする（テスト専用）。
                    let read = LAST_STEP_READ
                        .with(|c| c.take())
                        .expect("loss の読み出し時間が記録されていない（経路の取りこぼし）");
                    step_timings.push(StepTiming {
                        step: t0.elapsed(),
                        read,
                    });
                }
                #[cfg(test)]
                TRAIN_STEP_GRAD_LOG.with(|l| {
                    if let Some(v) = l.borrow_mut().as_mut() {
                        // 直前の step が更新に使った勾配（loss の読み出し後も勾配ワークスペースは有効）。
                        let grads = read_train_chain_grads(&store, &tape.0)
                            .expect("read_train_chain_grads（テスト専用の観測）")
                            .expect("チェーンを 1 step 走らせた直後は勾配ワークスペースがある");
                        v.push(
                            grads
                                .iter()
                                .flat_map(|g| g.contiguous().as_slice().expect("slice").to_vec())
                                .collect(),
                        );
                    }
                });
                #[cfg(test)]
                TRAIN_STEP_LOSS_LOG.with(|l| {
                    if let Some(v) = l.borrow_mut().as_mut() {
                        v.push(loss_scalar);
                    }
                });
                weighted_sum += loss_scalar as f64 * n_batch as f64;
                count += n_batch;
            }
            if count == 0 {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: この epoch で処理されたサンプルが 0 件\
                     （drop_last により全バッチが切り捨てられた可能性がある）"
                )));
            }
            #[cfg(test)]
            let train_loop = loop_t0.map(|t| t.elapsed());
            history.loss.push((weighted_sum / count as f64) as f32);

            // (3) validation（`run_evaluate_with_metrics` と同じ分割・集計・エラー順）。
            if let Some((x_val, y_val)) = validation {
                let (loss_v, metrics_v) = self.fit_on_evaluate::<T>(
                    &store,
                    &tape,
                    plan,
                    &leaves,
                    x_val,
                    y_val,
                    config.batch_size,
                    compiled.loss,
                    metrics,
                    method,
                )?;
                history.val_loss.push(loss_v);
                if let Some(m) = metrics_v {
                    history.val_metrics.push(m);
                }
            }

            // 進捗 1 行（`run_fit` と同じ位置・形式）。
            if let Some(t0) = epoch_start {
                let elapsed = t0.elapsed();
                if let Ok(values) =
                    crate::compat::logger_io::collect_values(&verbose_cols, &history, epoch_local)
                {
                    let line = format_epoch_line(
                        epoch_local,
                        config.epochs,
                        elapsed,
                        &verbose_cols,
                        &values,
                    );
                    emit_epoch_line(progress, &line);
                }
            }

            // (4) epoch 末 callbacks（スライス順。停止要求は全 callback を処理してから）。
            let mut stop = false;
            // 同じ epoch の重みスナップショットは最初に要した callback が 1 回だけ取得し、後続は共有する
            // （決定記録 §12: 一括取得できるので D2H ≤ P。取得の失敗は `Err` で即座に伝播するため、
            // 失敗した結果をキャッシュして別 callback が成功扱いにすることはない）。
            let mut epoch_snapshot: Option<HashMap<String, Tensor<f32>>> = None;
            for cb in callbacks.iter_mut() {
                match cb {
                    Callback::LrSchedule(ls) => {
                        let value = ls.monitor_value_at(&history, epoch_local);
                        ls.advance(value)?;
                    }
                    Callback::CsvLogger(l) => l.write_epoch(method, &history, epoch_local)?,
                    Callback::JsonLogger(l) => l.write_epoch(method, &history, epoch_local)?,
                    Callback::Lambda(l) => l.invoke(epoch_local, &history)?,
                    Callback::EarlyStopping(es) => {
                        if let Some(value) = es.monitor_value_at(&history, epoch_local)
                            // `restore_best_weights = true` のときだけ、改善 epoch に常駐 store の
                            // 現在の重みを取得する（ホストの `state_dict()` は終了時まで古いので使わない）。
                            // 取得の失敗は `Err` で伝播し、最良値を確定しない（AC4）。
                            && es.try_observe(value, epoch_local, || {
                                self.shared_epoch_snapshot(&mut epoch_snapshot, &store, &tape)
                            })?
                        {
                            stop = true;
                        }
                    }
                    Callback::ModelCheckpoint(mc) => {
                        if let Some(value) = mc.monitor_value_at(&history, epoch_local) {
                            mc.try_observe(value, || {
                                self.shared_epoch_snapshot(&mut epoch_snapshot, &store, &tape)
                            })
                            .map_err(|e| match e {
                                CheckpointObserveError::Snapshot(e) => e,
                                CheckpointObserveError::Save(e) => {
                                    AutodiffError::InvalidArgument(format!(
                                        "Sequential::{method}: ModelCheckpoint::to_file の\
                                             保存に失敗した: {e}"
                                    ))
                                }
                            })?;
                        }
                    }
                    // E1 が拒否する構成。到達したら内部契約違反として fail-closed。
                    Callback::Ema(_) | Callback::Swa(_) => {
                        return Err(AutodiffError::Backend(BackendError::Unsupported(format!(
                            "Sequential::{method}: この callback は GPU の学習ループでは未対応\
                             （E1 が拒否する構成。内部契約違反）"
                        ))));
                    }
                }
            }
            #[cfg(test)]
            if let (Some(t0), Some(train_loop)) = (epoch_t0, train_loop) {
                FIT_ON_TIMING_LOG.with(|l| {
                    if let Some(v) = l.borrow_mut().as_mut() {
                        v.push(EpochTiming {
                            train_loop,
                            epoch_total: t0.elapsed(),
                            steps: std::mem::take(&mut step_timings),
                        });
                    }
                });
            }
            if stop {
                history.stopped_epoch = Some(epoch_local);
                break;
            }
        }

        // (5) 終了時の書き戻し（E4。D2H・待ちは `download_many` の 1 回）。
        let (params, adam_state) = sync_params_and_optimizer_state_to_host(&store, &tape.0)?;
        let param_backup: Vec<Tensor<f32>> =
            self.trainable_parameters().into_iter().cloned().collect();
        let opt_backup = host_optimizer_state(&compiled.optimizer)?;
        self.apply_parameters(params)?;
        let restore = |this: &mut Self,
                       compiled: &mut Compiled,
                       param_backup: Vec<Tensor<f32>>,
                       opt_backup: Option<HashMap<String, Tensor<f32>>>,
                       e: AutodiffError| {
            // 重みだけ新しくならないよう、控えから戻す（戻しの失敗は元のエラーを優先して握る）。
            let _ = this.apply_parameters(param_backup);
            if let Some(b) = opt_backup {
                let _ = load_host_optimizer_state(&mut compiled.optimizer, b);
            }
            e
        };
        if let Some(state) = adam_state
            && let Err(e) = load_host_optimizer_state(&mut compiled.optimizer, state)
        {
            return Err(restore(self, compiled, param_backup, opt_backup, e));
        }
        // `restore_best_weights = true` の `EarlyStopping`（イシュー #4377）: 終了時の書き戻しの後に、
        // ホストと同じくスライス順・後勝ちで最良 epoch の重みを `load_state_dict` する（重みだけ。optimizer の
        // 状態と学習率は最終 epoch のまま）。`Err` で終わった経路ではここへ来ないため適用しない（E2）。
        // 復元が失敗したら重み・optimizer 状態を呼び出し前へ戻して `Err` にする。
        for cb in callbacks.iter_mut() {
            if let Callback::EarlyStopping(es) = cb
                && let Some(state) = es.take_restore_state()
                && let Err(e) = self.load_state_dict(state)
            {
                return Err(restore(self, compiled, param_backup, opt_backup, e));
            }
        }
        Ok(history)
    }

    /// 同じ epoch 内のスナップショットを共有する（未取得なら [`Self::snapshot_state_dict`] で 1 回だけ
    /// 取得してキャッシュし、取得済みなら複製を返す。複製はホスト側のコピーで D2H は増えない）。
    /// 取得に失敗したらキャッシュは空のまま `Err` を返す。
    fn shared_epoch_snapshot(
        &self,
        cache: &mut Option<HashMap<String, Tensor<f32>>>,
        store: &DeviceParamStore,
        tape: &crate::Tape,
    ) -> Result<HashMap<String, Tensor<f32>>, AutodiffError> {
        if let Some(sd) = cache {
            return Ok(sd.clone());
        }
        let sd = self.snapshot_state_dict(store, tape)?;
        *cache = Some(sd.clone());
        Ok(sd)
    }

    /// 常駐 store の**現在の重み**を `state_dict()` と同じキー・形状でホストへ取り出す
    /// （`ModelCheckpoint`・`restore_best_weights = true` の `EarlyStopping` のスナップショット。#4377）。
    ///
    /// 取得は params の連結バッファ 1 本の `download_many`（D2H 1・待ち 1。`snapshot_params_to_host`。
    /// 取得後に poison・失敗トークンを再検査する〈A08〉）。ホストモデルの値は使わない（終了時まで古い）。
    /// キーはホストの `named_parameters()`（`state_dict()` の導出元）と zip し、件数・形状の不一致は
    /// 内部契約違反として fail-closed の `InvalidArgument` にする。同じ epoch では [`Self::shared_epoch_snapshot`] 経由で callback 間に共有する。
    fn snapshot_state_dict(
        &self,
        store: &DeviceParamStore,
        tape: &crate::Tape,
    ) -> Result<HashMap<String, Tensor<f32>>, AutodiffError> {
        let params = snapshot_params_to_host(store, &tape.0)?;
        let named = self.named_parameters();
        if params.len() != named.len() {
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit_on: スナップショットのパラメータ数 {} が state_dict のキー数 {} と\
                 一致しない（内部契約違反）",
                params.len(),
                named.len()
            )));
        }
        let mut out = HashMap::with_capacity(params.len());
        for ((name, host), device) in named.into_iter().zip(params) {
            if host.shape() != device.shape() {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::fit_on: スナップショットの形状 {:?} が state_dict の {name} の形状 \
                     {:?} と一致しない（内部契約違反）",
                    device.shape(),
                    host.shape()
                )));
            }
            out.insert(name, device);
        }
        Ok(out)
    }

    /// 損失ごとの目標 y の検証と常駐 upload（学習 step と検証で共有）。MSE は出力 shape との一致 → f32 の
    /// upload。CE は rank 2 の出力と `Tensor<i32>` の整合 → 範囲検証 → E5 → H2D（`upload_class_targets`）。
    /// 対応外の損失は H2D の前に `Unsupported`。
    fn fit_on_prepare_targets<T: FitTarget>(
        store: &DeviceParamStore,
        tape: &crate::Tape,
        loss: Loss,
        out_shape: &[usize],
        n_batch: usize,
        y_batch: &Tensor<T>,
    ) -> Result<(ResidentInput, ResidentChainLoss), AutodiffError> {
        match loss {
            Loss::Mse => {
                let y = as_f32_targets(y_batch).ok_or_else(|| loss_target_mismatch(loss, false))?;
                fandhe_ai_tensor_core::require_same_shape(out_shape, y.shape())?;
                Ok((
                    store.upload_resident_input(&tape.0, y)?,
                    ResidentChainLoss::Mse,
                ))
            }
            Loss::CrossEntropy => {
                let cls =
                    T::as_class_targets(y_batch).ok_or_else(|| loss_target_mismatch(loss, true))?;
                let [_, c] = out_shape else {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::fit_on: CrossEntropy には出力が rank 2 [N, C] である必要が\
                         ある (実際は {out_shape:?})"
                    )));
                };
                Ok((
                    upload_class_targets(store, &tape.0, cls, *c, n_batch)?,
                    ResidentChainLoss::CrossEntropyMean,
                ))
            }
            other => Err(AutodiffError::Backend(BackendError::Unsupported(format!(
                "Sequential::fit_on: 損失 {other:?} は GPU の学習ループでは未対応"
            )))),
        }
    }

    /// 学習 1 step（H2D 2・D2H 1・待ち 1）。ホスト forward と同じ形状エラー → 損失と `T` の整合 →
    /// y の upload（CE は範囲検証 → E5 → H2D）→ 事前検証 → チェーン → loss の読み出し。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_train_step<T: FitTarget>(
        &self,
        store: &mut DeviceParamStore,
        tape: &crate::Tape,
        plan: &FitOnLayerPlan,
        leaves: &[ResidentLeaf<'_>],
        loss: Loss,
        opt: &ResidentChainOptimizer,
        x_batch: &Tensor<f32>,
        y_batch: &Tensor<T>,
        run_chain: FitOnChainRunner,
    ) -> Result<f32, AutodiffError> {
        if let Some(nodes) = &plan.nodes {
            // ノード経路（LayerNorm・Embedding・MHA。#4495）は本番入口を直接呼ぶ（`FitOnChainRunner` は
            // Linear 経路の差し替え点で、型を変えない）。
            return Self::fit_on_train_step_nodes::<T>(
                store, tape, plan, nodes, leaves, loss, opt, x_batch, y_batch,
            );
        }
        let out_shape = plan.host_forward_shape_check(x_batch.shape())?;
        let n_batch = x_batch.shape().first().copied().unwrap_or(0);
        let (y_res, chain_loss) =
            Self::fit_on_prepare_targets(store, tape, loss, &out_shape, n_batch, y_batch)?;
        let x_res = store.upload_resident_input(&tape.0, x_batch)?;
        if let FitOnRoute::Conv(conv) = &plan.route {
            // CNN 経路（#4494・#4490）: ノード列の常駐チェーン（SGD・Adam・AdamW。optimizer 選択入口）。
            let nodes = conv_chain_nodes(conv, leaves).ok_or_else(|| {
                AutodiffError::InvalidArgument(
                    "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                        .to_string(),
                )
            })?;
            let handle = train_step_device_chain_nodes_with_optimizer(
                store, &tape.0, &x_res, &y_res, &nodes, opt, chain_loss,
            )?;
            return Ok(read_step_loss(store, tape, &handle)?);
        }
        let steps = plan.chain_steps(leaves).ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                    .to_string(),
            )
        })?;
        // 事前検証（層の検査・チェーン計画の構築）は `run_chain` の入口が行う（本番の
        // `train_step_device_chain_with_optimizer` は書き込み前に同じ検証を必ず通す）。facade 側で
        // 先に同じ検証を呼ぶと毎バッチ 2 回走るため集約した（PR #4470 レビュー指摘）。差し替え用ランナーも
        // [`FitOnChainRunner`] の契約どおり同じ事前検証を通すこと。
        // 書き込み前の `Unsupported` もそのまま返す（Tape 経路・CPU へ落とさない。§6・§9）。
        let handle = run_chain(store, &tape.0, &x_res, &y_res, &steps, opt, chain_loss)?;
        Ok(read_step_loss(store, tape, &handle)?)
    }

    /// ノード経路の入力 x の常駐化。先頭が Embedding のときは x（f32）を ids（i32）へ厳密に変換し
    /// （ホストの `Embedding::forward_from_var` と同じ判定・文言）、`upload_embedding_ids`（rank 1）
    /// または `upload_embedding_ids_seq`（rank 2）で置く（範囲検査もそこで行う）。それ以外は従来どおり
    /// f32 の入力として置く。
    fn fit_on_upload_nodes_x(
        store: &DeviceParamStore,
        tape: &crate::Tape,
        nodes: &[FitOnNode],
        x: &Tensor<f32>,
    ) -> Result<ResidentInput, AutodiffError> {
        let Some(FitOnNode::Embedding { num_embeddings, .. }) = nodes.first() else {
            return Ok(store.upload_resident_input(&tape.0, x)?);
        };
        let ids = fit_on_nodes::ids_from_f32(x)?;
        match x.shape() {
            [b] => upload_embedding_ids(store, &tape.0, &ids, *num_embeddings, *b),
            [b, l] => upload_embedding_ids_seq(store, &tape.0, &ids, *num_embeddings, *b, *l),
            other => Err(AutodiffError::Backend(BackendError::Unsupported(format!(
                "Sequential::fit_on: Embedding の ids は rank 1・2 だけ対応（実際は {other:?}。E1 が\
                 拒否する構成。内部契約違反）"
            )))),
        }
    }

    /// ノード経路の学習 1 step。ホスト forward と同じ形状エラー → x の常駐化（Embedding は ids の変換と
    /// 範囲検査）→ 損失と `T` の整合・y の upload → チェーン → loss の読み出し。更新は optimizer 選択入口で SGD・Adam・AdamW
    /// （MHA を含む計画の Adam 系は E1 が拒否する。#4490）。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_train_step_nodes<T: FitTarget>(
        store: &mut DeviceParamStore,
        tape: &crate::Tape,
        plan: &FitOnLayerPlan,
        nodes: &[FitOnNode],
        leaves: &[ResidentLeaf<'_>],
        loss: Loss,
        opt: &ResidentChainOptimizer,
        x_batch: &Tensor<f32>,
        y_batch: &Tensor<T>,
    ) -> Result<f32, AutodiffError> {
        let out_shape = plan.host_forward_shape_check(x_batch.shape())?;
        let n_batch = x_batch.shape().first().copied().unwrap_or(0);
        let x_res = Self::fit_on_upload_nodes_x(store, tape, nodes, x_batch)?;
        let (y_res, chain_loss) =
            Self::fit_on_prepare_targets(store, tape, loss, &out_shape, n_batch, y_batch)?;
        let chain = chain_nodes(nodes, leaves).ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                    .to_string(),
            )
        })?;
        let handle = train_step_device_chain_nodes_with_optimizer(
            store, &tape.0, &x_res, &y_res, &chain, opt, chain_loss,
        )?;
        Ok(read_step_loss(store, tape, &handle)?)
    }

    /// ノード経路の検証 1 バッチ（`evaluate_device_chain_layers`）。戻りは `(loss, 予測クラス)`。
    /// テストで `VAL_BATCH_LOG` が有効なときだけ logits も同じ読み戻しで受け取り記録する。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_eval_nodes<T: FitTarget>(
        store: &DeviceParamStore,
        tape: &crate::Tape,
        nodes: &[FitOnNode],
        leaves: &[ResidentLeaf<'_>],
        loss: Loss,
        want_classes: bool,
        x_batch: &Tensor<f32>,
        y_batch: &Tensor<T>,
        out_shape: &[usize],
        n_batch: usize,
    ) -> Result<(f32, Option<Tensor<i32>>), AutodiffError> {
        let x_res = Self::fit_on_upload_nodes_x(store, tape, nodes, x_batch)?;
        let (y_res, chain_loss) =
            Self::fit_on_prepare_targets(store, tape, loss, out_shape, n_batch, y_batch)?;
        let layers = chain_layers(nodes, leaves).ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                    .to_string(),
            )
        })?;
        #[cfg(test)]
        let want_logits = VAL_BATCH_LOG.with(|l| l.borrow().is_some());
        #[cfg(not(test))]
        let want_logits = false;
        let (loss_scalar, classes, _logits) = evaluate_device_chain_layers(
            store,
            &tape.0,
            &x_res,
            &y_res,
            &layers,
            chain_loss,
            ResidentEvalWant {
                classes: want_classes,
                logits: want_logits,
            },
        )?;
        #[cfg(test)]
        if let Some(logits) = _logits {
            record_val_batch(
                logits,
                classes
                    .as_ref()
                    .and_then(|t| t.contiguous().as_slice().map(<[i32]>::to_vec)),
            );
        }
        Ok((loss_scalar, classes))
    }

    /// 検証（`run_evaluate_with_metrics` と同じ分割・集計・エラー順）。forward・損失（mean）・（metrics が
    /// あるときの）予測クラス（行 argmax）はデバイス上のチェーン（`evaluate_device_chain_loss`）で行い、
    /// loss スカラーと予測クラス `[N]` だけを 1 回の待ちで読み出す（logits `[N, C]` 全体は転送しない・
    /// ホストの Tape も使わない。決定記録 §9・§12 の方式 (a2)）。store は読み取り専用で使う
    /// （params・Adam の状態・`step_count` を変えない）。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_evaluate<T: FitTarget>(
        &self,
        store: &DeviceParamStore,
        tape: &crate::Tape,
        plan: &FitOnLayerPlan,
        leaves: &[ResidentLeaf<'_>],
        x: &Tensor<f32>,
        y: &Tensor<T>,
        batch_size: usize,
        loss: Loss,
        metrics: &[Metrics],
        method: &str,
    ) -> Result<(f32, Option<MetricsResult>), AutodiffError> {
        self.reject_seq_first_layer_for_fit(&format!("Sequential::{method}"))?;
        let to_invalid_arg = |e: fandhe_ai_tensor_core::data::DataError| {
            AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
        };
        let x_dataset = TensorDataset::new(x.clone()).map_err(to_invalid_arg)?;
        let y_dataset = TensorDataset::new(y.clone()).map_err(to_invalid_arg)?;
        let loader = DataLoader::new((x_dataset, y_dataset), DataLoaderConfig::new(batch_size))
            .map_err(to_invalid_arg)?;

        let mut weighted_sum = 0.0f64;
        let mut count = 0usize;
        let mut accumulator: Option<ConfusionAccumulator> = None;
        for batch in &loader {
            let (x_batch, y_batch) = batch.map_err(|e| {
                AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
            })?;
            let n_batch = x_batch.shape().first().copied().unwrap_or(0);
            let out_shape = plan.host_forward_shape_check(x_batch.shape())?;
            let (loss_scalar, pred_classes) = if let Some(nodes) = &plan.nodes {
                // ノード経路（LayerNorm・Embedding・MHA。#4495）。
                Self::fit_on_eval_nodes::<T>(
                    store,
                    tape,
                    nodes,
                    leaves,
                    loss,
                    !metrics.is_empty(),
                    &x_batch,
                    &y_batch,
                    &out_shape,
                    n_batch,
                )?
            } else {
                let (y_res, chain_loss) =
                    Self::fit_on_prepare_targets(store, tape, loss, &out_shape, n_batch, &y_batch)?;
                let x_res = store.upload_resident_input(&tape.0, &x_batch)?;
                match &plan.route {
                    // CNN 経路（#4494）: 層記述の検証入口。学習と同じ範囲（Conv2d・MaxPool2d・Flatten・Linear）。
                    FitOnRoute::Conv(conv) => {
                        let layers = conv_eval_layers(conv, leaves).ok_or_else(|| {
                        AutodiffError::InvalidArgument(
                            "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                                .to_string(),
                        )
                    })?;
                        // テスト専用の観測（#4378）: `VAL_BATCH_LOG` が有効なときだけ logits も同じ読み戻しで受け取る。
                        #[cfg(test)]
                        let want_logits = VAL_BATCH_LOG.with(|l| l.borrow().is_some());
                        #[cfg(not(test))]
                        let want_logits = false;
                        let want = ResidentEvalWant {
                            classes: !metrics.is_empty(),
                            logits: want_logits,
                        };
                        let (l, c, logits) = evaluate_device_chain_layers(
                            store, &tape.0, &x_res, &y_res, &layers, chain_loss, want,
                        )?;
                        #[cfg(test)]
                        if let Some(logits) = logits {
                            record_val_batch(
                                logits,
                                c.as_ref()
                                    .and_then(|t| t.contiguous().as_slice().map(<[i32]>::to_vec)),
                            );
                        }
                        #[cfg(not(test))]
                        let _ = logits;
                        (l, c)
                    }
                    FitOnRoute::Dense => {
                        let steps = plan.chain_steps(leaves).ok_or_else(|| {
                    AutodiffError::InvalidArgument(
                        "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                            .to_string(),
                    )
                })?;
                        // テスト専用の観測（#4378）: `VAL_BATCH_LOG` が有効なときだけ、同じ forward の logits も同じ
                        // 読み戻しで受け取って記録する。損失・クラスの値は本番の入口と同じ経路で求まる。
                        #[cfg(test)]
                        let (loss_scalar, pred_classes) = if VAL_BATCH_LOG
                            .with(|l| l.borrow().is_some())
                        {
                            let (l, c, logits) = evaluate_device_chain_loss_observed(
                                store,
                                &tape.0,
                                &x_res,
                                &y_res,
                                &steps,
                                chain_loss,
                                !metrics.is_empty(),
                            )?;
                            record_val_batch(
                                logits,
                                c.as_ref()
                                    .and_then(|t| t.contiguous().as_slice().map(<[i32]>::to_vec)),
                            );
                            (l, c)
                        } else {
                            evaluate_device_chain_loss(
                                store,
                                &tape.0,
                                &x_res,
                                &y_res,
                                &steps,
                                chain_loss,
                                !metrics.is_empty(),
                            )?
                        };
                        #[cfg(not(test))]
                        let (loss_scalar, pred_classes) = evaluate_device_chain_loss(
                            store,
                            &tape.0,
                            &x_res,
                            &y_res,
                            &steps,
                            chain_loss,
                            !metrics.is_empty(),
                        )?;
                        (loss_scalar, pred_classes)
                    }
                }
            };
            weighted_sum += loss_scalar as f64 * n_batch as f64;
            count += n_batch;

            if !metrics.is_empty() {
                let target_batch = T::as_class_targets(&y_batch).ok_or_else(|| {
                    AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: metrics はクラス添字 target（Loss::CrossEntropy／\
                         Loss::Nll・Tensor<i32>）でのみ計算できる"
                    ))
                })?;
                let pred_classes = pred_classes.ok_or_else(|| {
                    AutodiffError::InvalidArgument(
                        "Sequential::fit_on: 検証の予測クラスが取得されていない（内部契約違反）"
                            .to_string(),
                    )
                })?;
                // クラス数は出力の形状 `[N, C]`（`host_forward_shape_check` が検査済み）から取る。
                let num_classes = match out_shape.as_slice() {
                    [_, c] => *c,
                    other => {
                        return Err(AutodiffError::InvalidArgument(format!(
                            "Sequential::{method}: metrics には pred（logits）が rank 2 [N, C] \
                             である必要がある (実際は {other:?})"
                        )));
                    }
                };
                match accumulator.as_mut() {
                    Some(acc) => acc.observe(&pred_classes, target_batch)?,
                    None => {
                        let mut acc = ConfusionAccumulator::new(num_classes)?;
                        acc.observe(&pred_classes, target_batch)?;
                        accumulator = Some(acc);
                    }
                }
            }
        }
        if count == 0 {
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: 処理されたサンプルが 0 件"
            )));
        }
        let avg_loss = (weighted_sum / count as f64) as f32;
        let metrics_result = match accumulator {
            Some(acc) => Some(acc.finish(metrics)?),
            None => None,
        };
        Ok((avg_loss, metrics_result))
    }
}
