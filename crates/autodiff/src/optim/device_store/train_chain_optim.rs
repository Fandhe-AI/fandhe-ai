//! 常駐学習チェーン（[`super::train_chain`]）の更新段に optimizer（SGD／Adam／AdamW）を
//! 選ばせる内部入口と、Adam 系の状態のホストへの書き出し・取り込み（決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9 段階 1・§17 項目 1／7／11）。
//!
//! # 役割と呼び出し元
//! - 呼ぶ: facade の学習入口（`Sequential::fit` 系）と、CPU／実機の比較テスト。公開面ではない
//!   （facade は再エクスポートしない。`DeviceParamStore` の inherent `pub fn` は facade が型ごと
//!   再エクスポートして公開面になるため、入口は **フリー関数**として `optim::resident_train_chain` にだけ出す。
//!   `tests/api_surface.rs` が宣言位置と facade 非再エクスポートを機械検査する）
//! - 呼ぶ先: [`super::train_chain`] の本体（SGD の既存入口と同じ待機・再試行ループ）。損失は
//!   [`ResidentChainLoss`]（MSE／CrossEntropy）の引数で選び、CE の事前検証・capture 不使用は
//!   CE 入口と同じ本体が担う
//!
//! # Adam 系の更新段
//! 更新式・状態種別ガード・`beta^t` の `f64` 逐次積は Tape 経路（`DeviceParamStore::step_adam`／
//! `step_adamw`）と同じ関数（`validate_adam_hyperparams`・`check_adam_state_guard`・
//! `next_adam_state`）を共有する。bit 一致のため式を二重に書かない。部品の呼び出しは
//! `BackendOps::adam_step_device_tracked` の 1 回で、チェーン区間に同期・転送を足さない。
//! 学習率はチェーンが保持せず、呼び出しごとの `config.lr` をそのまま使う（epoch 開始時の値を
//! 渡すのは呼び出し側の責務）。CUDA Graph capture は SGD 専用のため Adam 系では試さない
//! （Tape 経路の Adam も capture しない）。
//!
//! # ホスト状態の書き戻し（§17 項目 7）
//! [`export_adam_state`] は Adam／AdamW の `m`・`v`・`step_count`・`beta*_pow_t` を、ホスト
//! `nn::optim::Adam`／`AdamW` の `OptimizerStateDict::state_dict()` と同じキー・符号化で返す
//! （`load_state_dict` がそのまま受け取れる。新しい形式は作らない）。[`import_adam_state`] は
//! その逆で、次の fit 呼び出しへ状態を持ち越すための入口（`adam_m` 等が private で facade
//! からは足せないため本ツリーで用意する）。外部由来になりうる state は、キー集合の件数・存在
//! （借用参照。`decode_state_dict` の前）→ `layout` との slot 数・shape 突合 → `decode_state_dict`
//! （kind・値域）を通し、デバイスの確保・H2D は検証後にだけ行う（OWASP A03）。いずれも成功時だけ
//! store を確定し、失敗時は store を変えない。

use std::collections::HashMap;

use fandhe_ai_tensor_core::{BackendError, Tensor};

use crate::error::AutodiffError;
use crate::nn::optim::state_dict::{
    BETA1_POW_T_KEY, BETA2_POW_T_KEY, FORMAT_VERSION, NUM_SLOTS_KEY, STEP_COUNT_KEY,
    decode_state_dict, decode_u16x4_tensor, encode_f64_tensor, encode_u16x4_tensor, marker_key,
    slot_key,
};
use crate::nn::optim::{AdamConfig, AdamWConfig};
use crate::optim::resident_input::{ResidentInput, TrainStepLoss};
use crate::optim::sgd::SgdConfig;
use crate::tape::Tape;

use super::train_chain::{ChainMode, ResidentChainLoss, ResidentChainNode};
use super::{
    AdamHyperparams, AdamStepKind, AdamStoreState, ChainInput, ChainOutcome, ChainStep, ChainTail,
    DeviceParamStore, PREDICT_CAPTURE_WAIT_TIMEOUT,
};

/// 常駐学習チェーンの更新段（イシュー #4368）。損失の種別とは直交する軸。
///
/// 内部入口の引数であり facade の公開型ではない。`#[non_exhaustive]` なので将来の optimizer
/// 追加は後方互換（範囲外の RmsProp・Adagrad・Lamb・Lbfgs は決定記録 §9 で対象外）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResidentChainOptimizer {
    /// SGD（momentum・nesterov・weight decay 対応。従来のチェーンと同一）。
    Sgd(SgdConfig),
    /// Adam（coupled L2 weight decay。ホスト `nn::optim::Adam` と同じ演算列）。
    Adam(AdamConfig),
    /// AdamW（decoupled weight decay。ホスト `nn::optim::AdamW` と同じ演算列）。
    AdamW(AdamWConfig),
}

impl ResidentChainOptimizer {
    /// Adam 系の場合だけ、`step_adam_impl` と共有するハイパーパラメータ組を返す。
    pub(super) fn adam_hyperparams(&self) -> Option<AdamHyperparams> {
        match self {
            Self::Sgd(_) => None,
            Self::Adam(c) => Some(AdamHyperparams {
                kind: AdamStepKind::Coupled,
                lr: c.lr,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: c.weight_decay,
                bias_correction: true,
            }),
            Self::AdamW(c) => Some(AdamHyperparams {
                kind: AdamStepKind::Decoupled,
                lr: c.lr,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: c.weight_decay,
                bias_correction: c.bias_correction,
            }),
        }
    }
}

/// [`DeviceParamStore::train_step_device_chain`] の optimizer・損失選択版（内部入口。損失は
/// [`ResidentChainLoss`] の MSE mean または CrossEntropy mean。CE の y は `upload_class_targets` の
/// ハンドルに限り、クラス数と最終層の幅の照合・capture を使わない扱いは CE 入口
/// `train_step_device_chain_with_loss`〈#4363〉と同じ事前検証・実行が働く）。
/// forward・損失・backward・更新を encode-only で 1 区間に積み loss ハンドルを返す。待機・再試行ループ
/// と前提条件は SGD の既存入口と共有するが、挙動は次の 2 点で異なる（既存入口は変えない）。
/// - Adam 履歴つき store への SGD を拒否する（既存入口は従来どおり受理する）
/// - 勾配書き込み後に部品（dW 以降・SGD 段・Adam 段）が返した `Unsupported` を `KernelLaunchFailed` へ
///   変換する（書き込み前の `Unsupported`〈Tape 経路へのフォールバック条件。決定記録 §6・§17 項目 2〉と
///   区別するため）。Adam 段の `Unsupported` は params・`m`・`v` 未変更のため poison しない
///
/// 失敗の境界・loss ハンドルの寿命は SGD の入口と同じ（`train_chain.rs` モジュール doc）。事前検証を
/// 通った試行は、書き込み前の `Unsupported` でも直前の loss ハンドルを失効させうる。
pub fn train_step_device_chain_with_optimizer<'t>(
    store: &mut DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    optimizer: &ResidentChainOptimizer,
    loss: ResidentChainLoss,
) -> Result<TrainStepLoss, BackendError> {
    // 新入口は Adam 履歴つき store への SGD を拒否し、書き込み後の `Unsupported` を区別する
    // （`optimizer_entry`）。既存の SGD・CE 入口は従来の検証・失敗の型を保つ。
    let mode = ChainMode {
        optimizer,
        loss_kind: loss.into(),
        optimizer_entry: true,
    };
    store.train_step_device_chain_with(tape, x, y, steps, mode, true)
}

/// [`train_step_device_chain_with_optimizer`] のノード列版（内部入口。イシュー #4490。所有者承認は
/// 同 issue のコメントで取得済み）。Conv2d・MaxPool2d・Flatten・LayerNorm・Embedding・Residual を含む列を
/// SGD／Adam／AdamW のどれでも 1 step 積む。facade の `fit_on`（`fit_on_loop.rs`）が CNN 経路・ノード経路で
/// 呼ぶ。本体は SGD 版の `train_step_device_chain_nodes_with_loss` と同じ（Adam の更新段・状態種別ガードは
/// `train_chain` の共通の尾部を共有し、式を二重に書かない）。ChainStep 版と同じく Adam 履歴つき store への
/// SGD を拒否し、勾配書き込み後の `Unsupported` を `KernelLaunchFailed` へ変換する（`optimizer_entry`）。
///
/// MultiheadAttention を含む列は Adam 系に未対応（`mha_train` の更新段が SGD 専用）で、`InvalidArgument` を
/// 書き込み前に返す。失敗の境界・loss ハンドルの寿命は ChainStep 版と同じ。検証専用の入口は足さない。
pub fn train_step_device_chain_nodes_with_optimizer<'t>(
    store: &mut DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    nodes: &[ResidentChainNode<'_, 't>],
    optimizer: &ResidentChainOptimizer,
    loss: ResidentChainLoss,
) -> Result<TrainStepLoss, BackendError> {
    let mode = ChainMode {
        optimizer,
        loss_kind: loss.into(),
        optimizer_entry: true,
    };
    store.train_step_device_chain_nodes_with(tape, x, y, nodes, mode, true)
}

/// 常駐チェーンの検証（読み取り専用）: forward → **デバイス上の損失（mean）** →
/// loss スカラー（と `want_classes` のときだけ**デバイス上で求めた予測クラス `[m]`**）を 1 回の
/// `download_many`（待ち 1）で取り出す（イシュー #4376。決定記録
/// `docs/compat-gpu-fit-entry-decision.md` §9「実行時の検証に Tape を使わない」・§12「検証 1 バッチ」の
/// 転送上限）。logits `[m, C]` 全体の D2H と Tape 経由のホスト argmax・ホスト損失を避けるための入口で、
/// 転送は loss スカラー（と metrics があるときの `[m]` のクラス添字）だけ。予測クラスは
/// `BackendOps::argmax_rows_device_tracked`（タイは最初の添字・NaN は無視。`C <= 2^24`）で求める。
///
/// 損失部品は学習 step と同じ `mse_loss_device_tracked`／`cross_entropy_loss_device_tracked`
/// （mean）。params・Adam の状態・`step_count` は変えない（`predict_device_chain_resident` と同じ。
/// capture 衝突は同じ待ち上限で再試行する）。`y` は MSE が `[m, n]` の常駐入力、CE は
/// [`super::upload_class_targets`] が置いた `[m]` のクラス添字ハンドル。別 store・別デバイスの
/// ハンドルは型付きエラー。`Unsupported` はそのまま返す（ホスト経路へ落とさない）。
pub fn evaluate_device_chain_loss<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    loss: ResidentChainLoss,
    want_classes: bool,
) -> Result<(f32, Option<Tensor<i32>>), BackendError> {
    evaluate_device_chain_loss_inner(store, tape, x, y, steps, loss, (want_classes, false))
        .map(|(l, c, _)| (l, c))
}

/// [`evaluate_device_chain_loss`] と同じ検証に加え、**最終出力（logits `[m, C]`）も同じ `download_many` で
/// 読んで返す観測専用の入口**（イシュー #4378。`#[doc(hidden)]`）。fit の検証が使う
/// 損失・予測クラスと同じ forward の出力そのものを、テストが各 epoch・各検証バッチで比べるためのもので、
/// 実行時の fit は呼ばない（logits 全体の D2H は決定記録 §12 の転送上限の対象外にしておく必要がある）。
#[doc(hidden)]
pub fn evaluate_device_chain_loss_observed<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    loss: ResidentChainLoss,
    want_classes: bool,
) -> Result<ObservedEval, BackendError> {
    let (l, c, logits) =
        evaluate_device_chain_loss_inner(store, tape, x, y, steps, loss, (want_classes, true))?;
    let logits = logits.ok_or_else(|| {
        BackendError::InvalidArgument(
            "evaluate_device_chain_loss_observed: logits were not returned".to_string(),
        )
    })?;
    Ok((l, c, logits))
}

/// [`evaluate_device_chain_loss_observed`] の戻り値 `(loss, 予測クラス, logits)`。
type ObservedEval = (f32, Option<Tensor<i32>>, Tensor<f32>);

/// 共通本体の戻り値 `(loss, 予測クラス, logits)`（logits は `want_logits` のときだけ `Some`）。
pub(super) type InnerEval = (f32, Option<Tensor<i32>>, Option<Tensor<f32>>);

/// 検証入口が共有する前提検査（poison・デバイス・`x`／`y` が同じ store とデバイスのハンドルか）。
/// 層記述を受け取る入口（`conv_eval.rs`。#4380）と同じ検査・同じエラー本文にそろえる。
pub(super) fn check_eval_handles(
    store: &DeviceParamStore,
    tape: &Tape,
    x: &ResidentInput,
    y: &ResidentInput,
) -> Result<(), BackendError> {
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    for h in [x, y] {
        if h.store_id() != store.store_id {
            return Err(BackendError::InvalidArgument(
                "evaluate_device_chain_loss: input belongs to a different DeviceParamStore \
                 (store_id mismatch)"
                    .to_string(),
            ));
        }
        if h.device() != store.device {
            return Err(BackendError::DeviceMismatch);
        }
    }
    Ok(())
}

/// 2 本の入口の共通本体。`want` は `(want_classes, want_logits)`。
pub(super) fn evaluate_device_chain_loss_inner<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    loss: ResidentChainLoss,
    want: (bool, bool),
) -> Result<InnerEval, BackendError> {
    let (want_classes, want_logits) = want;
    check_eval_handles(store, tape, x, y)?;
    // CrossEntropy の目標ハンドルは forward の発行前に学習側と同じ検査（検証済みハンドルか・クラス数が
    // 最終層の出力幅に一致するか）に通す。通さないと、同じ store の生の f32 入力や幅違いのハンドルが損失
    // 部品へ届き、CUDA では不正な添字が NaN の損失になりうる。
    if matches!(loss, ResidentChainLoss::CrossEntropyMean) {
        store.check_eval_class_targets(x, y, steps)?;
    }
    let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
    loop {
        let tail = ChainTail::Loss {
            y: y.buffer(),
            kind: loss.into(),
            want_classes,
            want_logits,
        };
        match store.predict_device_chain_core(tape, ChainInput::Resident(x.buffer()), steps, tail) {
            Ok(ChainOutcome::Loss {
                loss,
                classes,
                logits,
            }) => return Ok((loss, classes, logits)),
            Ok(ChainOutcome::Logits(_)) => {
                return Err(BackendError::InvalidArgument(
                    "evaluate_device_chain_loss: internal tail mismatch".to_string(),
                ));
            }
            Err(BackendError::DeviceContextCaptureInProgress { ordinal }) => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                }
                tape.ops().wait_device_capture_idle(remaining)?;
            }
            Err(e) => return Err(e),
        }
    }
}

/// [`train_step_device_chain_with_optimizer`] の事前検証だけを行う（副作用なし。`loss` も同じ検証に通す）。facade の
/// 第 1 段（範囲外はフォールバックしない）が、チェーンを積む前に呼ぶ。
pub fn validate_train_step_device_chain_with_optimizer<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    optimizer: &ResidentChainOptimizer,
    loss: ResidentChainLoss,
) -> Result<(), BackendError> {
    let mode = ChainMode {
        optimizer,
        loss_kind: loss.into(),
        optimizer_entry: true,
    };
    store.validate_train_step_device_chain_with(tape, x, y, steps, mode, true)
}

fn invalid(who: &str, msg: &str) -> AutodiffError {
    AutodiffError::InvalidArgument(format!("{who}: {msg}"))
}

fn unsupported(who: &str, msg: &str) -> AutodiffError {
    AutodiffError::Backend(BackendError::Unsupported(format!("{who}: {msg}")))
}

/// `BackendError::InvalidArgument` だけを `AutodiffError::InvalidArgument` へ写す（文書化した
/// 契約どおり、引数・履歴の違反を `AutodiffError::Backend` に包まない）。他の種別は `Backend` のまま。
fn map_backend_invalid(e: BackendError) -> AutodiffError {
    match e {
        BackendError::InvalidArgument(msg) => AutodiffError::InvalidArgument(msg),
        other => AutodiffError::Backend(other),
    }
}

/// `beta*_pow_t` の逐次再現で、少なくとも再現する回数（2^26。これ以降は `cur < POW_NEGLIGIBLE` になるまで続ける）。
const POW_REPLAY_LIMIT: u64 = 1 << 26;

/// 更新に影響しない大きさ（2^-54）。更新係数は `bias_correction = 1.0 - pow`（f64。
/// `DeviceParamStore::next_adam_state`）だけを通して `pow` に依存する。`pow < 2^-54` なら `1.0 - pow`
/// は厳密に `1.0` に丸まる（`1.0` の直下の隣接値との中点は `1 - 2^-54`、`1.0` との距離が半 ulp
/// `2^-54` 未満。`pow == 2^-54` でも tie は偶数丸めで `1.0`）。逐次積は単調非増加なので以後の全 step でも
/// `1.0` のままで、`pow < 2^-54` の領域の値の違いは再開後の更新を変えない。
const POW_NEGLIGIBLE: f64 = 1.0 / 18_014_398_509_481_984.0; // 2^-54

/// `beta*_pow_t` の整合検査の本体。ホスト `Adam`／`AdamW` と共有する更新（`pow_t *= beta as f64`。
/// `next_adam_state`）を `1.0` から `step_count` 回までそのまま再現して検査し、受理した場合は store へ
/// 取り込む**確定値**を返す。`limit = (min_replay, negligible)` はテストから差し替えられる。
/// - `step_count == 0` は `1.0`（bit 一致）
/// - `beta == ±0.0`（`step_count >= 1`）: 累乗は `±0.0` で、bias correction は `1 - (±0.0) == 1.0` なので
///   ゼロの符号は更新値に影響しない。`restored == 0.0`（`+0.0`・`-0.0` のどちらも可。非ゼロ・NaN は
///   拒否）なら受理し、復元先の beta と `step_count` から求めた符号のゼロ（閉形式。`-0.0` は奇数回で
///   `-0.0`・偶数回で `+0.0`。ホストの逐次積と bit 一致）へ**正規化して返す**
/// - それ以外は、再現の前に O(1) で拒否する: NaN・符号ビットが負（`-0.0` を含む）・`restored > beta`
///   （`S_n <= S_1 = beta`）・`restored < from_bits(K)`（[`terminal_k`]。逐次積は `K` を下回らない）
/// - 続けて逐次再現し、**`step_count` に達する・固定点（`next.to_bits() == cur.to_bits()`）に達する・
///   「`min_replay` 回以上 かつ `cur < negligible`」になる**のいずれかで止める。前 2 つで止まったら
///   **bit 単位の厳密一致**（許容誤差なし）を要求する。再現回数の**最悪値**は beta の設定が決める
///   （`cur < 2^-54` に達するまで。f32 の beta < 1 では最大で約 37.4 * 2^24 ≒ 6.3e8 回。`step_count` が
///   小さければその回数で止まる）。入力の `step_count` と `restored` は、この最悪値の範囲内で**実際の
///   回数を決める**（beta は optimizer の設定〈信頼側〉だが、外部の state が回数を最悪値まで増やしうる。
///   もっともらしい値〈区間内、または真値より小さい値〉は再現中の単調性による早期拒否に当たらず、最悪値の
///   回数まで回る。下側の O(1) 拒否は誤差解析が要るため採らない）
/// - 3 つ目で止まった（`cur` が更新に影響しない領域に入った）場合は、`restored` が固定区間
///   `[from_bits(K), p_cut]`（`p_cut` は打ち切り時点の厳密値 `cur`）に入れば受理し、値はそのまま返す。
///   区間は `step_count` によらず beta だけで決まる。根拠:
///   (a) 真値を拒否しない — 逐次積は単調非増加で、`K` を下回らない。
///   (b) 1 step 進めても閉じている — `x ∈ [K, p_cut]` なら `fl(x*b) <= x <= p_cut`、`fl` の単調性で
///   `fl(x*b) >= fl(K*b) = K`（受理した state を export して再 import できる）。
///   (c) 更新は不変 — 区間内はすべて `2^-54` 未満で `1.0 - pow == 1.0`（[`POW_NEGLIGIBLE`]）。
///   区間内なら到達不能な値も受理する。再開後の更新は連続実行と bit 一致するが、取り込んだ `pow` と再度
///   export した `beta*_pow_t` のビット列は連続実行と一致するとは限らない
///
/// ホストの `set_lr` 以外に途中で `beta` を変える経路は無い（`Adam`／`AdamW` の config は `lr` のみ
/// 可変）。復元先 `optimizer` の `beta` が元の設定と同じであることは呼び出し側の前提（状態形式は
/// `beta` を持たないため検出できない）。
#[cfg(test)]
fn check_beta_pow_t_with_limit(
    who: &str,
    name: &str,
    beta: f32,
    step_count: u64,
    restored: f64,
    limit: (u64, f64),
) -> Result<f64, AutodiffError> {
    match pow_precheck(who, name, beta, step_count, restored)? {
        PowPrecheck::Final(v) => Ok(v),
        PowPrecheck::Replay => {
            let rep = replay_pow(f64::from(beta), step_count, limit, restored);
            judge_pow(who, name, step_count, restored, &rep)
        }
    }
}

/// [`pow_precheck`] の結果。
enum PowPrecheck {
    /// 逐次再現なしで確定した値（`step_count == 0`・`beta == ±0.0`）。
    Final(f64),
    /// O(1) の拒否を通過した。逐次再現が必要。
    Replay,
}

// 逐次再現の呼び出し回数（テスト専用。同一 beta の再現共有を数える。スレッドごと）。
#[cfg(test)]
thread_local! {
    static REPLAY_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`replay_pow`] の結果。
enum PowReplay {
    /// 逐次積が `restored` を下回った（`cur` はその時点の値）。逐次積は単調非増加なので、
    /// 厳密一致の `S_n` も打ち切り領域の `p_cut` も `cur` 以下であり、受理される値ではありえない
    /// （正当な値を拒否しない）。再現を最後まで回さずに拒否する。
    Above { cur: f64, done: u64 },
    /// 再現が止まった。`cut` は「更新に影響しない領域で打ち切った」（`restored` は区間判定）。
    Reached { cur: f64, cut: bool },
}

fn reject_pow(
    who: &str,
    name: &str,
    step_count: u64,
    restored: f64,
    expected: &str,
) -> AutodiffError {
    invalid(
        who,
        &format!(
            "{name} is not reachable from the optimizer's beta at step_count {step_count} \
             ({expected}, got {restored})"
        ),
    )
}

/// 再現の前の O(1) の検査（`step_count == 0`・`beta == ±0.0` の確定と、NaN・負・`beta` 超・`K` 未満の拒否）。
/// 両 beta に対して先に呼び、明白な不整合のために逐次再現を走らせない（[`import_adam_state`]）。
fn pow_precheck(
    who: &str,
    name: &str,
    beta: f32,
    step_count: u64,
    restored: f64,
) -> Result<PowPrecheck, AutodiffError> {
    let beta = f64::from(beta);
    let reject = |expected: &str| reject_pow(who, name, step_count, restored, expected);
    if step_count == 0 {
        return if restored.to_bits() == 1.0f64.to_bits() {
            Ok(PowPrecheck::Final(1.0))
        } else {
            Err(reject("expected 1"))
        };
    }
    if beta == 0.0 {
        // `restored == 0.0` は `±0.0` を受理し NaN・非ゼロを拒否する。
        return if restored == 0.0 {
            Ok(PowPrecheck::Final(
                if beta.is_sign_negative() && step_count % 2 == 1 {
                    -0.0
                } else {
                    0.0
                },
            ))
        } else {
            Err(reject("expected a zero"))
        };
    }
    // `terminal_k` が `None`（探索が見つからない）になるのは `0 < beta < 1` の f32 由来では起きない
    // （`K` は候補 `floor(0.5/(1-b)) + 2` の 3 以内にある。`terminal_k` の証明）。起きても正当な状態を
    // 拒否しない側（下端 0）へ倒す。
    let floor_k = terminal_k(beta).unwrap_or(0.0);
    if restored.is_nan() || restored.is_sign_negative() || restored > beta || restored < floor_k {
        return Err(reject("outside [terminal value, beta]"));
    }
    Ok(PowPrecheck::Replay)
}

/// `1.0` から `pow *= beta`（ホストと同じ f64 の逐次積）を、`step_count` に達する・固定点に達する・
/// 「`min_replay` 回以上 かつ `cur < negligible`」になる、のいずれかまで回す。`max_restored`（検査する
/// 復元値のうち最大のもの）が `cur` を上回った時点で [`PowReplay::Above`] を返して止める。
fn replay_pow(beta: f64, step_count: u64, limit: (u64, f64), max_restored: f64) -> PowReplay {
    #[cfg(test)]
    REPLAY_CALLS.with(|c| c.set(c.get() + 1));
    let (min_replay, negligible) = limit;
    let mut cur = 1.0f64;
    let mut done = 0u64;
    let mut cut = false;
    while done < step_count {
        let next = cur * beta;
        if next.to_bits() == cur.to_bits() {
            // 固定点。以後は不変なので `step_count` まで届いたのと同じ（厳密一致）。
            break;
        }
        cur = next;
        done += 1;
        if max_restored > cur {
            return PowReplay::Above { cur, done };
        }
        if done >= min_replay && cur < negligible {
            cut = done < step_count;
            break;
        }
    }
    PowReplay::Reached { cur, cut }
}

/// [`replay_pow`] の結果で `restored` を判定し、受理なら store へ取り込む確定値を返す。
fn judge_pow(
    who: &str,
    name: &str,
    step_count: u64,
    restored: f64,
    rep: &PowReplay,
) -> Result<f64, AutodiffError> {
    match *rep {
        PowReplay::Above { cur, done } => Err(reject_pow(
            who,
            name,
            step_count,
            restored,
            &format!("above the running product {cur:e} after {done} steps"),
        )),
        PowReplay::Reached { cur, cut: false } => {
            if restored.to_bits() == cur.to_bits() {
                Ok(restored)
            } else {
                Err(reject_pow(
                    who,
                    name,
                    step_count,
                    restored,
                    &format!("expected {cur}"),
                ))
            }
        }
        // 更新に影響しない領域。固定区間 `[K, p_cut]` に入れば受理する（値はそのまま）。
        PowReplay::Reached { cur, cut: true } => {
            if restored <= cur {
                Ok(restored)
            } else {
                Err(reject_pow(
                    who,
                    name,
                    step_count,
                    restored,
                    &format!("above the cut value {cur:e}"),
                ))
            }
        }
    }
}

/// `beta1_pow_t`・`beta2_pow_t` を `step_count` に対して検査し、確定値 `(beta1_pow_t, beta2_pow_t)` を返す
/// （[`import_adam_state`] から。本番の打ち切り条件）。次の順で処理量を抑える。
/// 1. 両 beta の O(1) の拒否（[`pow_precheck`]）を先に適用し、beta2 側の明白な不整合のために beta1 の
///    逐次再現を走らせない
/// 2. 2 つの beta の bit が同じなら逐次再現は 1 回にまとめ、同じ再現結果で 2 つの値を判定する
///    （早期拒否の閾値は 2 値の大きい方）
/// 3. 再現中の単調性による早期拒否（[`PowReplay::Above`]）
///
/// 受理集合は変えない（[`check_beta_pow_t_with_limit`] と同じ）。
#[cfg(test)]
fn check_beta_pow_pair(
    who: &str,
    betas: (f32, f32),
    step_count: u64,
    restored: (f64, f64),
    limit: (u64, f64),
) -> Result<(f64, f64), AutodiffError> {
    let pre = precheck_beta_pow_pair(who, betas, step_count, restored)?;
    replay_beta_pow_pair(who, betas, step_count, restored, limit, pre)
}

/// [`import_adam_state`] が最初に呼ぶ検査（両 beta の O(1) の拒否）。逐次再現も `v` の全走査も要らないため、
/// `v` の全走査より前に呼び、逐次再現は [`replay_beta_pow_pair`] が最後に担う。
fn precheck_beta_pow_pair(
    who: &str,
    betas: (f32, f32),
    step_count: u64,
    restored: (f64, f64),
) -> Result<(PowPrecheck, PowPrecheck), AutodiffError> {
    let pre1 = pow_precheck(who, "beta1_pow_t", betas.0, step_count, restored.0)?;
    let pre2 = pow_precheck(who, "beta2_pow_t", betas.1, step_count, restored.1)?;
    Ok((pre1, pre2))
}

/// [`import_adam_state`] が `v` の全走査の後に呼ぶ検査（逐次再現と判定）。[`precheck_beta_pow_pair`] の結果を受ける。
fn replay_beta_pow_pair(
    who: &str,
    betas: (f32, f32),
    step_count: u64,
    restored: (f64, f64),
    limit: (u64, f64),
    pre: (PowPrecheck, PowPrecheck),
) -> Result<(f64, f64), AutodiffError> {
    let (name1, name2) = ("beta1_pow_t", "beta2_pow_t");
    match pre {
        (PowPrecheck::Final(a), PowPrecheck::Final(b)) => Ok((a, b)),
        (PowPrecheck::Replay, PowPrecheck::Replay) if betas.0.to_bits() == betas.1.to_bits() => {
            let rep = replay_pow(
                f64::from(betas.0),
                step_count,
                limit,
                restored.0.max(restored.1),
            );
            // `Above` のとき、拒否メッセージが実際に上回った値を指すよう大きい方から判定する。
            if restored.0 >= restored.1 {
                let a = judge_pow(who, name1, step_count, restored.0, &rep)?;
                let b = judge_pow(who, name2, step_count, restored.1, &rep)?;
                Ok((a, b))
            } else {
                let b = judge_pow(who, name2, step_count, restored.1, &rep)?;
                let a = judge_pow(who, name1, step_count, restored.0, &rep)?;
                Ok((a, b))
            }
        }
        (p1, p2) => {
            let a = match p1 {
                PowPrecheck::Final(v) => v,
                PowPrecheck::Replay => {
                    let rep = replay_pow(f64::from(betas.0), step_count, limit, restored.0);
                    judge_pow(who, name1, step_count, restored.0, &rep)?
                }
            };
            let b = match p2 {
                PowPrecheck::Final(v) => v,
                PowPrecheck::Replay => {
                    let rep = replay_pow(f64::from(betas.1), step_count, limit, restored.1);
                    judge_pow(who, name2, step_count, restored.1, &rep)?
                }
            };
            Ok((a, b))
        }
    }
}

/// `0 < b < 1` の逐次積 `S <- fl(S * b)` の**終着点**（最終的に止まる値）`from_bits(K)` を返す。
/// `b` が `0 < b < 1` でなければ `None`。`b <= 0.5` は `0.0`（最小の非正規数 `2^-1074` に `b` を掛けると
/// 最近接偶数丸めで 0 になる）。
///
/// # `0.5 < b < 1` の終着点 K
/// 非正規数域の値を整数 `k`（値 `k * 2^-1074`）で表すと、`S <- fl(k * b)` は実数 `k*b` の最近接偶数丸め。
/// `fl(k*b) == k` となる最大の `k` を `K(b)` とする。`fl` は単調なので `S >= K` なら
/// `fl(S*b) >= fl(K*b) = K`（`K` を下回らない）。`k > K` は固定点でないので `fl(k*b) <= k - 1` と
/// 狭義に減る。したがって逐次積は有限回で必ず `K` に達して止まる（`K` 未満へは行かない）。
///
/// 候補は `k*(1-b) > 0.5` なら `k*b < k - 0.5` で `fl(k*b) <= k - 1`（固定点でない）なので、
/// `K <= floor(0.5/(1-b)) + 1`。逆に `k*(1-b) < 0.5` なら `fl(k*b) == k` なので `K >= ceil(0.5/(1-b)) - 1`
/// （したがって `K` は候補の 3 以内にあり、`b` が f32 由来なら探索は必ず見つかる）。実演算 `from_bits(k) * b == from_bits(k)`（tie の偶数丸めを含む）で
/// 候補 `floor(0.5/(1-b)) + 2` から下へ確かめて最大の `k` を取る（`1-b` は f32 由来なら f64 で厳密）。
fn terminal_k(b: f64) -> Option<f64> {
    if !(b > 0.0 && b < 1.0) {
        return None;
    }
    if b <= 0.5 {
        return Some(0.0);
    }
    let cand = (0.5 / (1.0 - b)).floor() as u64 + 2;
    // `K` は候補の 3 以内にある。余裕を見て 64 回まで下がる（無ければ `None`。呼び出し側は下端 0 に倒す）。
    (cand.saturating_sub(64)..=cand).rev().find_map(|k| {
        let v = f64::from_bits(k);
        (k > 0 && (v * b).to_bits() == v.to_bits()).then_some(v)
    })
}

fn kind_name(kind: AdamStepKind) -> &'static str {
    match kind {
        AdamStepKind::Coupled => "adam",
        // `AdamStepKind` は non_exhaustive。現状は 2 種のみで、種別は `ResidentChainOptimizer` から
        // しか作られない。
        _ => "adamw",
    }
}

/// store が持つ Adam／AdamW の状態を、ホスト `Adam`／`AdamW` の `state_dict()` と同じ
/// キー・符号化で書き出す（`load_state_dict` がそのまま受け取れる）。
///
/// - Adam 系の step が 1 回も無い（`adam_state` が無い）store は `Ok(None)`
/// - poison 済みは `StorePoisoned`、別デバイスは `DeviceMismatch`
/// - 途中で SGD（`step()`）を使った store は `m`／`v` が古いため `InvalidArgument`
/// - param groups つき・`MemoryOps` なしのバックエンドは `Unsupported`
///
/// `adam_m`・`adam_v` の連結バッファを各 1 回 download し、`layout` で分割する（D2H はこの
/// 2 回だけ。学習区間の外で呼ぶ）。download の後に poison と失敗トークンを再検査する
/// （`sync_to_host`・`read_train_step_loss` と同じ A08）。
///
/// beta の `+0.0`⇄`-0.0` を切り替えた store（Tape 入口でもチェーンでも可）の状態も書き出せる。
/// ゼロの符号は更新値に影響しない（`1 - (±0.0) == 1.0`）ため、[`import_adam_state`] は照合せず、復元先の
/// beta と `step_count` から求めた符号へ正規化して取り込む。
pub fn export_adam_state(
    store: &DeviceParamStore,
    tape: &Tape,
) -> Result<Option<HashMap<String, Tensor<f32>>>, AutodiffError> {
    const WHO: &str = "export_adam_state";
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    let Some(state) = store.adam_state else {
        return Ok(None);
    };
    if store.sgd_used {
        return Err(invalid(
            WHO,
            "this store has SGD step() history after Adam steps; the Adam moments are stale",
        ));
    }
    if store.has_slot_groups() {
        return Err(unsupported(
            WHO,
            "param groups are not supported on the chain path",
        ));
    }
    let mem = tape
        .ops()
        .memory_ops()
        .ok_or_else(|| unsupported(WHO, "backend does not implement MemoryOps"))?;
    let (Some(m_buf), Some(v_buf)) = (store.adam_m.as_ref(), store.adam_v.as_ref()) else {
        return Err(invalid(
            WHO,
            "Adam moment buffers are missing (internal error)",
        ));
    };
    let download = |buf| match mem.download(buf) {
        Ok(t) => Ok(t.contiguous()),
        // `sync_to_host` と同じ: 読み出しエラーはそのまま伝播する。download 自体の事前拒否
        // （呼び出しスレッドの Graph capture 中の `Unsupported`・capture 競合など）は GPU 仕事の
        // 失敗ではないため、正常なストアを poison しない。失敗トークンで実行失敗が確認された
        // 場合だけ poison する。
        Err(e) => {
            if store.failure_token.is_set() {
                store
                    .poisoned
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            Err(e)
        }
    };
    let m_host = download(m_buf)?;
    let v_host = download(v_buf)?;
    store.check_not_poisoned()?;
    if store.failure_token.is_set() {
        store
            .poisoned
            .store(true, std::sync::atomic::Ordering::SeqCst);
        return Err(AutodiffError::Backend(BackendError::StorePoisoned));
    }
    let (Some(m_all), Some(v_all)) = (m_host.as_slice(), v_host.as_slice()) else {
        return Err(invalid(WHO, "downloaded moment buffer is not contiguous"));
    };
    if m_all.len() != store.total_numel || v_all.len() != store.total_numel {
        return Err(invalid(
            WHO,
            "moment buffer length does not match the layout",
        ));
    }

    build_adam_state_dict(store, &state, m_all, v_all).map(Some)
}

/// `export_adam_state`／[`sync_params_and_optimizer_state_to_host`] が共有する、連結済みの
/// `m`・`v`（ホスト）からホスト optimizer の `state_dict()` 形式を組み立てる部分。
/// 形式を 1 か所に保ち、2 つの書き出し入口が食い違わないようにする。
fn build_adam_state_dict(
    store: &DeviceParamStore,
    state: &AdamStoreState,
    m_all: &[f32],
    v_all: &[f32],
) -> Result<HashMap<String, Tensor<f32>>, AutodiffError> {
    const WHO: &str = "export_adam_state";
    let mut out = HashMap::with_capacity(5 + store.layout.len() * 2);
    out.insert(
        marker_key(kind_name(state.kind)),
        Tensor::new(vec![FORMAT_VERSION], &[1])?,
    );
    out.insert(
        STEP_COUNT_KEY.to_string(),
        encode_u16x4_tensor(store.step_count)?,
    );
    out.insert(
        NUM_SLOTS_KEY.to_string(),
        encode_u16x4_tensor(store.layout.len() as u64)?,
    );
    out.insert(
        BETA1_POW_T_KEY.to_string(),
        encode_f64_tensor(state.beta1_pow_t)?,
    );
    out.insert(
        BETA2_POW_T_KEY.to_string(),
        encode_f64_tensor(state.beta2_pow_t)?,
    );
    for (i, l) in store.layout.iter().enumerate() {
        let range = l.offset..l.offset.saturating_add(l.numel);
        let (Some(m), Some(v)) = (m_all.get(range.clone()), v_all.get(range)) else {
            return Err(invalid(
                WHO,
                "parameter layout exceeds the moment buffer (internal error)",
            ));
        };
        out.insert(slot_key(i, "m"), Tensor::new(m.to_vec(), &l.shape)?);
        out.insert(slot_key(i, "v"), Tensor::new(v.to_vec(), &l.shape)?);
    }
    Ok(out)
}

/// [`sync_params_and_optimizer_state_to_host`] の戻り値（パラメータ列, Adam 系の `state_dict()` 形式の状態）。
type SyncedHostState = (Vec<Tensor<f32>>, Option<HashMap<String, Tensor<f32>>>);

/// 常駐 store のパラメータ（Adam 系なら `m`・`v` も）を、**1 回の同期**でホストへ書き出す
/// （イシュー #4376。決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の「正常終了時のホスト待ち ≤ 1」）。
///
/// `Tape::sync_device_param_store_to_host`（params を 1 回 download）と [`export_adam_state`]（`m`・`v` を
/// 各 1 回 download）を続けて呼ぶと待ちが 3 回になるため、`MemoryOps::download_many` で全バッファの読み出しを
/// まとめて発行する。戻り値は `(パラメータ〈スロット順・`sync_to_host` と同じ並び〉, Adam 系の状態〈
/// `export_adam_state` と同じキー・値。Adam 系の step が無い store は `None`〉)`。
///
/// 検査は両入口と同じ（poison・デバイス・SGD 履歴つき Adam・slot groups・`MemoryOps`）で、download の後に
/// poison と失敗トークンを再検査する（A08）。公開面ではない（`optim::resident_train_chain` にだけ出す）。
pub fn sync_params_and_optimizer_state_to_host(
    store: &DeviceParamStore,
    tape: &Tape,
) -> Result<SyncedHostState, AutodiffError> {
    const WHO: &str = "sync_params_and_optimizer_state_to_host";
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    let adam = store.adam_state;
    if adam.is_some() {
        if store.sgd_used {
            return Err(invalid(
                WHO,
                "this store has SGD step() history after Adam steps; the Adam moments are stale",
            ));
        }
        if store.has_slot_groups() {
            return Err(unsupported(
                WHO,
                "param groups are not supported on the chain path",
            ));
        }
    }
    let mem = tape
        .ops()
        .memory_ops()
        .ok_or_else(|| unsupported(WHO, "backend does not implement MemoryOps"))?;
    let mut bufs = vec![&store.params];
    if adam.is_some() {
        let (Some(m_buf), Some(v_buf)) = (store.adam_m.as_ref(), store.adam_v.as_ref()) else {
            return Err(invalid(
                WHO,
                "Adam moment buffers are missing (internal error)",
            ));
        };
        bufs.push(m_buf);
        bufs.push(v_buf);
    }
    let hosts = match mem.download_many(&bufs) {
        Ok(h) => h,
        // `export_adam_state` と同じ: 事前拒否では poison せず、失敗トークンで実行失敗が確認された
        // 場合だけ poison する。
        Err(e) => {
            if store.failure_token.is_set() {
                store
                    .poisoned
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            return Err(e.into());
        }
    };
    store.check_not_poisoned()?;
    if store.failure_token.is_set() {
        store
            .poisoned
            .store(true, std::sync::atomic::Ordering::SeqCst);
        return Err(AutodiffError::Backend(BackendError::StorePoisoned));
    }
    if hosts.len() != bufs.len() {
        return Err(invalid(
            WHO,
            "download_many returned an unexpected number of tensors",
        ));
    }
    let contiguous: Vec<Tensor<f32>> = hosts.iter().map(|t| t.contiguous()).collect();
    let slices: Vec<&[f32]> = contiguous
        .iter()
        .map(|t| t.as_slice().unwrap_or(&[]))
        .collect();
    if slices.iter().any(|s| s.len() != store.total_numel) {
        return Err(invalid(
            WHO,
            "downloaded buffer length does not match the layout",
        ));
    }
    let params = split_params_by_layout(store, slices[0])?;
    let state = match adam {
        Some(st) => Some(build_adam_state_dict(store, &st, slices[1], slices[2])?),
        None => None,
    };
    Ok((params, state))
}

/// 連結済みのパラメータバッファ（ホスト）を `layout` の slot ごとのテンソルへ切り分ける。
/// [`sync_params_and_optimizer_state_to_host`] と [`snapshot_params_to_host`] が共有し、
/// 切り分けの検査と並び（スロット順）を 1 か所に保つ。
fn split_params_by_layout(
    store: &DeviceParamStore,
    all: &[f32],
) -> Result<Vec<Tensor<f32>>, AutodiffError> {
    store
        .layout
        .iter()
        .map(|l| {
            let range = l.offset..l.offset.saturating_add(l.numel);
            let part = all.get(range).ok_or_else(|| {
                AutodiffError::Backend(BackendError::InvalidArgument(
                    "parameter layout exceeds the parameter buffer (internal error)".to_string(),
                ))
            })?;
            Tensor::new(part.to_vec(), &l.shape)
                .map_err(|e| AutodiffError::Backend(BackendError::ShapeMismatch(e)))
        })
        .collect()
}

/// 常駐 store の**パラメータだけ**を、連結バッファ 1 本の読み出し（D2H 1・待ち 1）でホストへ取り出す
/// （イシュー #4377。決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 のスナップショット転送）。
///
/// `ModelCheckpoint`・`restore_best_weights = true` の `EarlyStopping` が epoch 末に「現在の常駐重み」を
/// 取るための入口で、Adam の `m`・`v` は読まない（[`sync_params_and_optimizer_state_to_host`] を流用すると
/// 3 本取得になり P < 3 で転送上限を破るため分ける）。戻り値は `trainable_parameters()` 順（スロット順）。
///
/// 検査は同入口と同じ（poison・デバイス・`MemoryOps`）で、download の後に poison と失敗トークンを
/// 再検査する（A08。遅延失敗した batch の重みを最良値として確定・永続化しない）。Adam の履歴
/// （`sgd_used`・slot groups）は params だけなので見ない。公開面ではない
/// （`optim::resident_train_chain` にだけ出し、facade は再エクスポートしない）。
pub fn snapshot_params_to_host(
    store: &DeviceParamStore,
    tape: &Tape,
) -> Result<Vec<Tensor<f32>>, AutodiffError> {
    const WHO: &str = "snapshot_params_to_host";
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    let mem = tape
        .ops()
        .memory_ops()
        .ok_or_else(|| unsupported(WHO, "backend does not implement MemoryOps"))?;
    let hosts = match mem.download_many(&[&store.params]) {
        Ok(h) => h,
        Err(e) => {
            if store.failure_token.is_set() {
                store
                    .poisoned
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            return Err(e.into());
        }
    };
    store.check_not_poisoned()?;
    if store.failure_token.is_set() {
        store
            .poisoned
            .store(true, std::sync::atomic::Ordering::SeqCst);
        return Err(AutodiffError::Backend(BackendError::StorePoisoned));
    }
    let [host] = hosts.as_slice() else {
        return Err(invalid(
            WHO,
            "download_many returned an unexpected number of tensors",
        ));
    };
    let host = host.contiguous();
    let Some(all) = host.as_slice() else {
        return Err(invalid(
            WHO,
            "downloaded parameter buffer is not contiguous",
        ));
    };
    if all.len() != store.total_numel {
        return Err(invalid(
            WHO,
            "downloaded buffer length does not match the layout",
        ));
    }
    split_params_by_layout(store, all)
}

/// 直前に常駐チェーンが更新に使った勾配を、`layout` の slot ごとにホストへ読み出す（実機比較テスト専用。
/// イシュー #4367。決定記録 `docs/compat-gpu-fit-entry-decision.md` §13 追加の決定 11）。
///
/// 勾配ワークスペース（`train_chain_grad`）は optimizer 段が読み取り専用で受ける同じバッファで、
/// 戻り値は**その step で optimizer が実際に使った勾配**（その時点のこの store のパラメータから
/// 計算したもの）。チェーンを 1 回も走らせていない store、および直近の step が更新に成功していない
/// store（直近の試行が `Err` だった後。事前検証の拒否を含む）は `Ok(None)`。成功した step の後に
/// `step()` 等のチェーン以外の更新が走っても返すのは直近に成功したチェーン step の勾配のまま
/// （その後のパラメータ更新は反映しない）。poison 済みは
/// `StorePoisoned`、別デバイスは `DeviceMismatch`、`MemoryOps` なしは `Unsupported`。
///
/// 公開面ではない。`DeviceParamStore` の inherent `pub fn` にすると facade が型ごと再エクスポートして
/// 公開面になるため、[`export_adam_state`] と同じフリー関数として `optim::resident_train_chain` にだけ出す
/// （facade は再エクスポートしない。宣言位置・非再エクスポートは `tests/api_surface.rs` が検査する）。
/// download の後に poison と失敗トークンを再検査する（`export_adam_state` と同じ A08）。学習区間の外で呼ぶ。
#[doc(hidden)]
pub fn read_train_chain_grads(
    store: &DeviceParamStore,
    tape: &Tape,
) -> Result<Option<Vec<Tensor<f32>>>, AutodiffError> {
    const WHO: &str = "read_train_chain_grads";
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    // 直近のチェーン step 試行が成功した場合だけ返す（試行の開始時に落とし、成功の確定時に立てる
    // `train_chain_grad_fresh`。loss の世代とは独立）。
    if !store.train_chain_grad_fresh {
        return Ok(None);
    }
    let Some(grad) = store.train_chain_grad.as_ref() else {
        return Ok(None);
    };
    let mem = tape
        .ops()
        .memory_ops()
        .ok_or_else(|| unsupported(WHO, "backend does not implement MemoryOps"))?;
    let host = match mem.download(grad) {
        Ok(t) => t.contiguous(),
        Err(e) => {
            if store.failure_token.is_set() {
                store
                    .poisoned
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            return Err(e.into());
        }
    };
    store.check_not_poisoned()?;
    if store.failure_token.is_set() {
        store
            .poisoned
            .store(true, std::sync::atomic::Ordering::SeqCst);
        return Err(AutodiffError::Backend(BackendError::StorePoisoned));
    }
    let Some(all) = host.as_slice() else {
        return Err(invalid(WHO, "downloaded gradient buffer is not contiguous"));
    };
    if all.len() != store.total_numel {
        return Err(invalid(
            WHO,
            "gradient buffer length does not match the layout",
        ));
    }
    let mut out = Vec::with_capacity(store.layout.len());
    for l in &store.layout {
        let range = l.offset..l.offset.saturating_add(l.numel);
        let Some(g) = all.get(range) else {
            return Err(invalid(
                WHO,
                "parameter layout exceeds the gradient buffer (internal error)",
            ));
        };
        out.push(Tensor::new(g.to_vec(), &l.shape)?);
    }
    Ok(Some(out))
}

/// `import_adam_state` の入力のキー集合を、`decode_state_dict`（キー名を複製する）の前に借用参照で検証する。
/// 期待キーは マーカー・`step_count`・`num_slots`・`beta1_pow_t`・`beta2_pow_t` の 5 個と、スロット
/// `0..n` の `m`・`v`（`2 * n` 個）。`state.len()` が期待数と**等しく**、期待キーがすべて存在すれば、
/// 集合は一致する（余剰キーも欠落キーも通らない）。拒否のメッセージには件数だけを入れ、外部のキー文字列は
/// 並べない。生成するキー文字列は `n`（`layout` 長以下）で有界。
fn check_state_key_set(
    who: &str,
    kind: &str,
    state: &HashMap<String, Tensor<f32>>,
    n: usize,
) -> Result<(), AutodiffError> {
    let expected = n
        .checked_mul(2)
        .and_then(|v| v.checked_add(5))
        .ok_or_else(|| invalid(who, "slot count is too large"))?;
    if state.len() != expected {
        return Err(invalid(
            who,
            &format!(
                "state has {} keys but {expected} are expected for {n} slots",
                state.len()
            ),
        ));
    }
    let fixed = [
        marker_key(kind),
        STEP_COUNT_KEY.to_string(),
        NUM_SLOTS_KEY.to_string(),
        BETA1_POW_T_KEY.to_string(),
        BETA2_POW_T_KEY.to_string(),
    ];
    let all_present = fixed.iter().all(|k| state.contains_key(k))
        && (0..n).all(|i| {
            ["m", "v"]
                .iter()
                .all(|buf| state.contains_key(&slot_key(i, buf)))
        });
    if !all_present {
        return Err(invalid(
            who,
            &format!("state keys do not match the expected {expected}-key set for {kind}"),
        ));
    }
    Ok(())
}

/// [`export_adam_state`] の逆。ホスト `Adam`／`AdamW` の `state_dict()` 形式の state から、
/// Adam 系の `m`・`v`・`step_count`・`beta*_pow_t` を store へ取り込む（次の fit 呼び出しへの
/// 持ち越し用）。
///
/// - 対象は optimizer 履歴の無い store（`adam_state`・SGD・RmsProp／Adagrad／LAMB の履歴なし、
///   pending なし）。違反は `InvalidArgument`。`Sgd` を渡しても `InvalidArgument`
/// - param groups つき・`MemoryOps` なしは `Unsupported`
/// - **契約（符号付きゼロ）**: `beta == ±0.0` の累乗は `±0.0` で、bias correction は `1 - (±0.0) == 1.0` なので
///   ゼロの符号は更新値に影響しない。そのため `beta*_pow_t` のゼロの符号は照合せず（`+0.0`・`-0.0` のどちらも
///   受理。非ゼロ・NaN は拒否）、復元先の beta と `step_count` から求めた符号に正規化して取り込む。
///   既存の Tape 入口・チェーンのどちらで beta の符号を切り替えた store の状態も import できる
/// - **呼び出し側の保証前提**: `m`・`v` はスロット番号（ホスト optimizer のパラメータ登録順）で
///   対応付ける。ホスト optimizer の呼び出し順と、復元先 store の登録順が同じパラメータを指して
///   いることは呼び出し側が保証する（shape が同じパラメータ同士の入れ替えは検証を通過し、
///   `m`・`v` が取り違えられる）
/// - 検証の順: キー集合の件数（期待数と**等しい**）と期待キーの存在を借用参照で
///   確認（`decode_state_dict` がキー名を複製する前。拒否メッセージには件数だけを入れ、外部のキー文字列は
///   並べない）→ `num_slots`（0 か `layout` 長）と各テンソルの shape を `layout` と突合 →
///   `decode_state_dict`（kind・値域・ホスト側の稠密化。大きさは上の突合で `layout` に有界）→
///   バッファ長 → 両 beta の O(1) 拒否（`beta*_pow_t` と `step_count` の事前検査）→ 二次モーメント `v` の符号
///   （全要素の走査。処理量は要素数に比例）→ 逐次再現（最も重いので最後）。**デバイスの確保・転送はすべての
///   検証の後**。確保サイズは受け取った state ではなく `layout` から決める
/// - **`beta*_pow_t` の整合**: `step_count` 回の逐次積（`pow_t *= beta as f64`。ホストと同じ丸め）を
///   `1.0` から再現して検査する。再現の前に O(1) で、NaN・符号ビットが負（`-0.0` を含む）・`beta` 超・
///   終着点 `from_bits(K)` 未満を拒否する。再現は、`step_count` に達する・固定点（アンダーフロー等で値が
///   変わらなくなる）に達する・「2^26 回以上 かつ `pow < 2^-54`」になる、のいずれかで止める。前 2 つで
///   止まったら **bit 単位の厳密一致**（許容誤差なし）を要求する。`2^-54` 未満では `1.0 - pow == 1.0` が
///   厳密に成り立つ（以後の全 step でも）ため更新に影響しない。再現回数の**最悪値**は beta の設定が決め
///   （f32 の beta < 1 で beta ごとに最大約 6.3e8 回。beta1・beta2 が同じ bit なら再現は 1 回に
///   まとめる。入力の `step_count` と `pow` の値が、その範囲内で実際の回数を決める。逐次積が `pow` を
///   下回った時点で止める早期拒否は、単調非増加性だけに基づき正当な値を拒否しない）。release の実測は
///   1 未満で最大の f32 で約 1 秒（通常の beta では数ミリ秒以下）。`beta == ±0.0` は閉形式
/// - **更新に影響しない領域（3 つ目で止まった場合）**: `pow` が固定区間 `[from_bits(K), p_cut]`（`p_cut` は
///   打ち切り時点の厳密値。区間は `step_count` によらず beta だけで決まる）に入れば受理し、値はそのまま
///   保持する。区間内なら**到達不能な値も受理する**。再開後の更新は連続実行と bit 一致するが、取り込んだ
///   `pow` と再度 export した `beta*_pow_t` のビット列は連続実行と一致するとは限らない
/// - **二次モーメント `v` の値**: 負の要素（`-inf` を含む）は `InvalidArgument`。`-0.0` は
///   `sqrt(-0.0) == -0.0` で無害なため受理する。NaN・`+inf` は、ホスト `load_state_dict` がバッファ値
///   （`m`・`v`）を検証せず bit 単位で復元する契約（`nn::optim::state_dict` モジュール doc）に
///   合わせて受理する（受理後の更新は Tape 経路・ホストと同じ式で NaN／`inf` を伝播する）。`m` は符号を
///   問わない。AMSGrad 等の追加状態は `Adam`／`AdamW` に無い
/// - 検証と 2 回の upload が全部成功し、確定の直前の `check_not_poisoned()`（失敗トークンの再確認）を
///   通ってから一括で確定する。失敗時は store 不変
/// - **設定の前提**: state 形式は `lr` 以外のハイパーパラメータ（`beta1`・`beta2`・`eps`・
///   `weight_decay`）を持たない。復元先 `optimizer` の設定は元の optimizer と一致させることを
///   呼び出し側が保証する。`beta*_pow_t` は `optimizer` の beta に対する `step_count` 回の逐次積と
///   照合するため、beta が元と違うと（多くの場合）拒否されるが、一致する偶然の組までは区別できない
/// - 未 step の state（`num_slots == 0`・`step_count == 0`・`beta*_pow_t == 1.0`）は何もしない
/// - **対応範囲外**: ホスト `Adam`／`AdamW` を空のパラメータ列で `step` した状態（スロットを
///   作らず `step_count`・`beta*_pow_t` だけが進んだもの）は取り込まない（`InvalidArgument`）。
///   常駐チェーンは 1 個以上のパラメータを前提とし、スロット無しで進んだカウンタを復元しても
///   `m`・`v` が無いため意味のある再開にならない。この場合は新しい store から fit を始める
pub fn import_adam_state(
    store: &mut DeviceParamStore,
    tape: &Tape,
    optimizer: &ResidentChainOptimizer,
    state: &HashMap<String, Tensor<f32>>,
) -> Result<(), AutodiffError> {
    const WHO: &str = "import_adam_state";
    let Some(hp) = optimizer.adam_hyperparams() else {
        return Err(invalid(WHO, "optimizer must be Adam or AdamW"));
    };
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    DeviceParamStore::validate_adam_hyperparams(WHO, &hp).map_err(map_backend_invalid)?;
    store
        .check_adam_state_guard(WHO, &hp)
        .map_err(map_backend_invalid)?;
    if store.adam_state.is_some() || store.pending.is_some() {
        return Err(invalid(
            WHO,
            "the store already has Adam step history or a pending forward; import into a fresh store",
        ));
    }
    if store.has_slot_groups() {
        return Err(unsupported(
            WHO,
            "param groups are not supported on the chain path",
        ));
    }
    let mem = tape
        .ops()
        .memory_ops()
        .ok_or_else(|| unsupported(WHO, "backend does not implement MemoryOps"))?;

    // `decode_state_dict` は余剰キーを拒否する前に全キー名を複製し、エラー文字列にも並べる。長大な
    // キーや大量の余剰キーで確保量が決まらないよう、複製の前に借用参照でキー集合を検証する
    // （件数の一致 + 期待キーの存在 = 集合の一致。OWASP A03）。続いてスロット数と各テンソルの論理形状を
    // `layout` と突合し、稠密化（`dense_vec`）の大きさも `layout` で有界にする。
    let Some(num_slots) = state.get(NUM_SLOTS_KEY) else {
        return Err(invalid(WHO, "state is missing the slot count key"));
    };
    let n = decode_u16x4_tensor(NUM_SLOTS_KEY, num_slots)?;
    if n != 0 && n != store.layout.len() as u64 {
        return Err(invalid(
            WHO,
            "slot count does not match the parameter layout",
        ));
    }
    // `n` は 0 か `layout.len()`（`usize` に収まる）。
    let n = usize::try_from(n).map_err(|_| invalid(WHO, "slot count does not fit in usize"))?;
    check_state_key_set(WHO, kind_name(hp.kind), state, n)?;
    for (i, l) in store.layout.iter().enumerate().take(n) {
        for buf in ["m", "v"] {
            if let Some(t) = state.get(&slot_key(i, buf))
                && t.shape() != l.shape.as_slice()
            {
                return Err(invalid(
                    WHO,
                    &format!("slot {i} {buf} shape does not match the parameter layout"),
                ));
            }
        }
    }
    let decoded = decode_state_dict(kind_name(hp.kind), state, &["m", "v"], true, true, false)?;
    let beta1_pow_t = decoded.beta1_pow_t.unwrap_or(1.0);
    let beta2_pow_t = decoded.beta2_pow_t.unwrap_or(1.0);
    if decoded.slots.is_empty() {
        if decoded.step_count == 0 && beta1_pow_t == 1.0 && beta2_pow_t == 1.0 {
            return Ok(());
        }
        return Err(invalid(
            WHO,
            "state has no slots but a non-initial step_count / beta_pow_t",
        ));
    }
    if decoded.slots.len() != store.layout.len() {
        return Err(invalid(
            WHO,
            "slot count does not match the parameter layout",
        ));
    }
    if decoded.step_count == 0 {
        return Err(invalid(WHO, "state has slots but step_count is 0"));
    }
    // 形状・長さを `layout` と照合し、二次モーメント `v` の符号を検査する（確保・転送より前）。
    // `v` は `beta2 * v + (1 - beta2) * g^2`（非負）で更新される量で、負値は次回更新の `sqrt(v)` が
    // NaN になり重みを NaN に上書きしうる（A03）。`-0.0` は `sqrt(-0.0) == -0.0` で無害なため受理する。
    // NaN・`inf` はホスト `load_state_dict` がバッファ値を検証せず bit 単位で復元する契約
    // （`nn::optim::state_dict` モジュール doc）に合わせて受理する（学習が生んだ値の往復を壊さない。
    // `-inf` は負のため拒否）。比較は `v < 0.0` で、NaN は偽になり受理される。
    for (i, ((shape, buffers), l)) in decoded.slots.iter().zip(&store.layout).enumerate() {
        if *shape != l.shape {
            return Err(invalid(
                WHO,
                &format!("slot {i} shape does not match the parameter layout"),
            ));
        }
        let (Some(m), Some(v)) = (buffers.get("m"), buffers.get("v")) else {
            return Err(invalid(WHO, &format!("slot {i} is missing m or v")));
        };
        if m.len() != l.numel || v.len() != l.numel {
            return Err(invalid(
                WHO,
                &format!("slot {i} buffer length does not match the parameter layout"),
            ));
        }
    }
    // 両 beta の O(1) の拒否（定数時間）を `v` の全走査より前に済ませる。逐次再現は最後（下）に置く。
    let pre = precheck_beta_pow_pair(
        WHO,
        (hp.beta1, hp.beta2),
        decoded.step_count,
        (beta1_pow_t, beta2_pow_t),
    )?;
    for (i, (_, buffers)) in decoded.slots.iter().enumerate() {
        if buffers.get("v").is_some_and(|v| v.iter().any(|&x| x < 0.0)) {
            return Err(invalid(
                WHO,
                &format!("slot {i} second moment v has a negative element"),
            ));
        }
    }
    // `beta*_pow_t` は `step_count` 回の逐次積と一致する値だけを受理する（upload より前）。一致しない値を
    // 取り込むと、再開直後の bias correction が連続実行と変わる。`beta == ±0.0` のゼロの符号は更新値に
    // 影響しない（`1 - (±0.0) == 1.0`）ため照合せず、復元先の beta と `step_count` から求めた符号へ
    // 正規化した確定値を取り込む（受理した state を、その設定で連続実行した値と bit 一致させる）。
    // 逐次再現は最も重い検査なので、軽い検査（キー・shape・バッファ長・両 beta の O(1) 拒否・
    // 全要素走査の `v` の符号）をすべて終えた後に置き、両 beta の O(1) 拒否 → 同一 beta の再現共有 → 単調性による早期拒否の順で絞る。
    let (beta1_pow_t, beta2_pow_t) = replay_beta_pow_pair(
        WHO,
        (hp.beta1, hp.beta2),
        decoded.step_count,
        (beta1_pow_t, beta2_pow_t),
        (POW_REPLAY_LIMIT, POW_NEGLIGIBLE),
        pre,
    )?;
    let mut flat_m = vec![0.0f32; store.total_numel];
    let mut flat_v = vec![0.0f32; store.total_numel];
    for (i, ((_, buffers), l)) in decoded.slots.iter().zip(&store.layout).enumerate() {
        let range = l.offset..l.offset.saturating_add(l.numel);
        let (Some(m), Some(v)) = (buffers.get("m"), buffers.get("v")) else {
            return Err(invalid(WHO, &format!("slot {i} is missing m or v")));
        };
        let (Some(dst_m), Some(dst_v)) = (flat_m.get_mut(range.clone()), flat_v.get_mut(range))
        else {
            return Err(invalid(
                WHO,
                &format!("slot {i} range exceeds the moment buffer (internal error)"),
            ));
        };
        dst_m.copy_from_slice(m);
        dst_v.copy_from_slice(v);
    }
    let total = [store.total_numel];
    let m_buf = mem.upload(&Tensor::new(flat_m, &total)?)?;
    let v_buf = mem.upload(&Tensor::new(flat_v, &total)?)?;
    // 確定の直前に poison・失敗トークンを再確認する。入口の `check_not_poisoned` の後に、tracked な処理
    // （別スレッドの学習・復元中の upload 等）が `failure_token` を立てうる。立っていれば store を
    // 変えずに返す（upload 済みのバッファは drop される）。
    store.check_not_poisoned()?;

    store.adam_m = Some(m_buf);
    store.adam_v = Some(v_buf);
    store.adam_state = Some(AdamStoreState {
        kind: hp.kind,
        beta1: hp.beta1,
        beta2: hp.beta2,
        eps: hp.eps,
        weight_decay: hp.weight_decay,
        bias_correction: hp.bias_correction,
        beta1_pow_t,
        beta2_pow_t,
    });
    store.step_count = decoded.step_count;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ホストの更新（`pow_t *= beta as f64`）を `n` 回そのまま回した値（固定点の打ち切りなし）。
    fn host_pow(beta: f32, n: u64) -> f64 {
        let mut p = 1.0f64;
        for _ in 0..n {
            p *= beta as f64;
        }
        p
    }

    type Limit = (u64, f64);

    /// 本番の打ち切り条件での単一 beta の検査。
    fn check_beta_pow_t(
        who: &str,
        name: &str,
        beta: f32,
        n: u64,
        restored: f64,
    ) -> Result<f64, AutodiffError> {
        check_beta_pow_t_with_limit(who, name, beta, n, restored, PROD)
    }

    /// 本番の打ち切り条件。
    const PROD: Limit = (POW_REPLAY_LIMIT, POW_NEGLIGIBLE);

    /// 打ち切りの条件 `limit = (min_replay, negligible)` を差し替えた検査。
    fn check_v(beta: f32, n: u64, restored: f64, limit: Limit) -> Result<f64, AutodiffError> {
        check_beta_pow_t_with_limit("t", "beta1_pow_t", beta, n, restored, limit)
    }

    fn check(beta: f32, n: u64, restored: f64, limit: Limit) -> Result<(), AutodiffError> {
        check_v(beta, n, restored, limit).map(|_| ())
    }

    /// 本番と同じ `negligible = 2^-54` で `min_replay` だけ小さくした設定（打ち切りまで数百〜数千回で
    /// 済む beta 向け）。
    fn replay_from(min_replay: u64) -> Limit {
        (min_replay, POW_NEGLIGIBLE)
    }

    /// 1 未満で最大の f32 など打ち切りが遠い beta でも debug で速く回せるよう、`negligible` を大きくした
    /// 設定。区間 `[K, p_cut]` の閉性・端の拒否は `negligible` の値に依らない。
    const FAST: Limit = (50, 1e-3);

    /// 打ち切りが最も遠い beta（1 未満で最大の f32。`2^-54` まで約 6.3e8 回）用の、さらに緩い設定。
    const FASTER: Limit = (50, 0.99);

    /// `beta` に応じた高速な設定（最大の f32 と 0.9999999 は `FASTER`、他は `FAST`）。
    fn fast_for(beta: f32) -> Limit {
        if beta > 0.999_999 { FASTER } else { FAST }
    }

    /// 実際の逐次積を回した終着点。
    fn host_terminal(beta: f32) -> f64 {
        let b = beta as f64;
        let mut p = 1.0f64;
        loop {
            let n = p * b;
            if n.to_bits() == p.to_bits() {
                return p;
            }
            p = n;
        }
    }

    /// 打ち切り時点の値 `p_cut`（`min_replay` 回以上 かつ `cur < negligible`）と、その step 数。
    fn cut_point(beta: f32, limit: Limit) -> (f64, u64) {
        let b = beta as f64;
        let (mut cur, mut done) = (1.0f64, 0u64);
        while !(done >= limit.0 && cur < limit.1) {
            cur *= b;
            done += 1;
        }
        (cur, done)
    }

    /// 逐次積と bit 一致する値だけを受理し、1 ulp のずれは拒否する（打ち切り前の厳密領域）。
    #[test]
    fn exact_match_is_bitwise_before_the_cut() {
        for beta in [0.9f32, 0.999, 0.5] {
            for n in [1u64, 2, 7, 100] {
                let want = host_pow(beta, n);
                assert!(
                    check(beta, n, want, replay_from(1 << 20)).is_ok(),
                    "beta {beta} n {n}"
                );
                for off in [want.to_bits() + 1, want.to_bits() - 1] {
                    assert!(check(beta, n, f64::from_bits(off), replay_from(1 << 20)).is_err());
                }
            }
        }
        assert_eq!(
            check_v(0.9, 0, 1.0, replay_from(10)).unwrap().to_bits(),
            1.0f64.to_bits()
        );
        assert!(check(0.9, 0, 0.5, replay_from(10)).is_err());
    }

    /// `beta = ±0.0`: ゼロの符号は更新値に影響しないため照合せず（`±0.0` のどちらも受理、非ゼロ・NaN は
    /// 拒否）、復元先の beta と step_count から求めた符号（ホストの逐次積と bit 一致。`-0.0` は符号が
    /// 交互）へ正規化した値を返す。
    #[test]
    fn zero_beta_normalizes_the_zero_sign_to_the_host_sequence() {
        for beta in [0.0f32, -0.0f32] {
            for n in [0u64, 1, 2, 3, 4, 5, 1_000_001, 1_000_002] {
                let host_n = if n > 8 { 8 + n % 2 } else { n };
                let want = host_pow(beta, host_n);
                if n == 0 {
                    assert_eq!(
                        check_v(beta, 0, 1.0, replay_from(4)).unwrap().to_bits(),
                        want.to_bits()
                    );
                    continue;
                }
                for given in [0.0f64, -0.0] {
                    let got = check_v(beta, n, given, replay_from(4)).unwrap();
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "beta {beta:?} n {n} {given:?}"
                    );
                }
                for bad in [f64::MIN_POSITIVE, 1e-300, 0.5, 1.0, f64::NAN] {
                    assert!(
                        check(beta, n, bad, replay_from(4)).is_err(),
                        "beta {beta:?} n {n} {bad}"
                    );
                }
            }
        }
    }

    /// 終着点 K: 実際の逐次積を回した固定点と `terminal_k` が一致する。1 未満で最大の f32 は K = 2^23。
    /// 非正規数域だけを 1 未満で最大の f32 とその 2・3・17・1000 個下の f32 で回し、K + 数千から K で止まる。
    #[test]
    fn terminal_k_matches_the_real_fixed_point() {
        for beta in [0.51f32, 0.6, 0.75, 0.9, 0.99, 0.999, 0.9999, 0.99995] {
            assert_eq!(
                terminal_k(beta as f64).unwrap().to_bits(),
                host_terminal(beta).to_bits(),
                "beta {beta}"
            );
        }
        for (beta, k) in [
            (0.6f32, 1u64),
            (0.75, 2),
            (0.9, 4),
            (0.99, 50),
            (0.999, 500),
            (0.9999, 4999),
            (0.99995, 9998),
        ] {
            assert_eq!(terminal_k(beta as f64).unwrap().to_bits(), k, "beta {beta}");
        }
        let max_below_one = 1.0f32.to_bits() - 1;
        for down in [0u32, 1, 2, 16, 999] {
            let beta = f32::from_bits(max_below_one - down);
            let b = beta as f64;
            let k = terminal_k(b).unwrap();
            if down == 0 {
                assert_eq!(k.to_bits(), 1 << 23);
            }
            let mut p = f64::from_bits(k.to_bits() + 5000);
            let mut steps = 0u64;
            loop {
                let n = p * b;
                if n.to_bits() == p.to_bits() {
                    break;
                }
                p = n;
                steps += 1;
                assert!(steps < 1 << 22, "beta {beta}: 止まらない");
            }
            assert_eq!(p.to_bits(), k.to_bits(), "beta {beta}");
        }
        assert_eq!(terminal_k(0.5), Some(0.0));
        assert_eq!(terminal_k(1e-30), Some(0.0));
        assert!(
            terminal_k(1.0).is_none()
                && terminal_k(0.0).is_none()
                && terminal_k(f64::NAN).is_none()
        );
    }

    /// `terminal_k` の探索が見つかること（`None` にならない）を、f32 の `(0.5, 1)` を粗く網羅して確かめる
    /// （`K` は候補の 3 以内にある。`None` になっても呼び出し側は下端 0 に倒す）。
    #[test]
    fn terminal_k_is_always_found_for_f32_betas() {
        let mut bits = 0.5f32.to_bits() + 1;
        let end = 1.0f32.to_bits();
        while bits < end {
            let b = f32::from_bits(bits) as f64;
            assert!(terminal_k(b).is_some(), "beta bits {bits}");
            bits += 1 + (bits - 0.5f32.to_bits()) / 1000 + 997;
        }
        for d in 1..2000u32 {
            assert!(terminal_k(f32::from_bits(end - d) as f64).is_some());
        }
    }

    /// 閉じていること: 打ち切り後の受理値 `x`（下端 K・上端 `p_cut`・中間・真値）について、`fl(x*b)` を
    /// `step_count + 1` で受理する。厳密領域と打ち切り領域の境目（打ち切り step の前後）、
    /// `step_count = 2^40` の前後、`u64::MAX` の手前を含む。
    #[test]
    fn accepted_set_is_closed_under_one_more_step() {
        let max_below_one = f32::from_bits(1.0f32.to_bits() - 1);
        for beta in [max_below_one, 0.999_999_9, 0.99999, 0.9, 0.51] {
            let b = beta as f64;
            let fast = fast_for(beta);
            let (p_cut, done) = cut_point(beta, fast);
            let k = terminal_k(b).unwrap();
            let steps = [
                done - 1,
                done,
                done + 1,
                done + 1000,
                (1u64 << 40) - 1,
                1 << 40,
                (1 << 40) + 1,
                u64::MAX / 2,
                u64::MAX - 1,
            ];
            for &n in &steps {
                // 受理される値の候補（`n` が打ち切り前なら真値のみ）。
                let mid = f64::from_bits((k.to_bits() + p_cut.to_bits()) / 2);
                let cands: Vec<f64> = if n < done {
                    vec![host_pow(beta, n)]
                } else if n == done {
                    vec![p_cut]
                } else {
                    vec![k, p_cut, mid, p_cut * b]
                };
                for x in cands {
                    assert!(check(beta, n, x, fast).is_ok(), "beta {beta} n {n} x {x:e}");
                    let next = x * b;
                    assert!(
                        check(beta, n + 1, next, fast).is_ok(),
                        "beta {beta} n {n}+1 x {x:e} next {next:e}"
                    );
                }
            }
        }
    }

    /// 区間外の拒否: 上端の 1 ulp 上・K-1・+0.0・最小の非正規数（K > 1）・NaN・負、および上端より大きい
    /// 0.01・1e-3（本番定数での 0.0183 等は別テスト）。
    #[test]
    fn values_outside_the_interval_are_rejected() {
        let max_below_one = f32::from_bits(1.0f32.to_bits() - 1);
        for beta in [max_below_one, 0.999_999_9, 0.99999, 0.9999] {
            let b = beta as f64;
            let fast = fast_for(beta);
            let (p_cut, done) = cut_point(beta, fast);
            let k = terminal_k(b).unwrap();
            for n in [done + 1, (1u64 << 40) + 5, u64::MAX / 2, u64::MAX] {
                let mut bad = vec![
                    f64::from_bits(p_cut.to_bits() + 1),
                    p_cut * 1.01,
                    f64::from_bits(k.to_bits() - 1),
                    0.0,
                    f64::NAN,
                    -p_cut,
                    -0.0,
                ];
                bad.extend([0.01, 1e-3].into_iter().filter(|x| *x > p_cut));
                if k.to_bits() > 1 {
                    bad.push(f64::from_bits(1));
                }
                for x in bad {
                    assert!(
                        check(beta, n, x, fast).is_err(),
                        "beta {beta} n {n} x {x:e}"
                    );
                }
            }
        }
    }

    /// 再現の前に O(1) で拒否される（NaN・負・`beta` 超・`K` 未満）。`min_replay = u64::MAX` でも
    /// 即座に返る（再現に入らない）ので、時間ではなく経路で確かめる。
    #[test]
    fn cheap_rejection_happens_before_the_replay() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let k = terminal_k(beta as f64).unwrap();
        for n in [1u64, 1 << 20, u64::MAX / 2, u64::MAX] {
            for bad in [
                1.0,
                f64::NAN,
                -1e-3,
                -0.0,
                beta as f64 * (1.0 + 1e-9),
                f64::from_bits(k.to_bits() - 1),
            ] {
                let t = std::time::Instant::now();
                let r = check(beta, n, bad, (u64::MAX, f64::NEG_INFINITY));
                assert!(r.is_err(), "n {n} bad {bad}");
                assert!(
                    t.elapsed().as_millis() < 200,
                    "再現に入った疑い: n {n} bad {bad}"
                );
            }
        }
        // `beta` 自身（1 step 後の値）は再現前の拒否に当たらない。
        assert!(check(beta, 1, beta as f64, replay_from(10)).is_ok());
    }

    /// `next_adam_state` と同じ式で、`pow1`・`pow2` から `steps` step 分の `(step_size, bias_correction2_sqrt)`
    /// の bit 列を作る。
    fn update_coeffs(
        pow1: f64,
        pow2: f64,
        b1: f32,
        b2: f32,
        lr: f32,
        steps: usize,
    ) -> Vec<(u32, u32)> {
        let (mut p1, mut p2) = (pow1, pow2);
        (0..steps)
            .map(|_| {
                p1 *= b1 as f64;
                p2 *= b2 as f64;
                let bc1 = 1.0 - p1;
                let bc2 = 1.0 - p2;
                let step_size = (lr as f64 / bc1) as f32;
                let bc2_sqrt = bc2.sqrt() as f32;
                (step_size.to_bits(), bc2_sqrt.to_bits())
            })
            .collect()
    }

    /// 例（beta1 = 1-2^-24、step_count = 2^26+1）: 本番の定数で、正しい値は受理され、
    /// `0.018315635613614777` は拒否される（`cur >= 2^-54` の間は厳密一致）。
    #[test]
    fn production_constants_reject_a_wrong_value_near_two_pow_26() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let n = (1u64 << 26) + 1;
        let exact = host_pow(beta, n);
        assert!((exact - 0.018_315_635_613_64).abs() < 1e-12, "{exact}");
        let got = check_beta_pow_t("t", "beta1_pow_t", beta, n, exact).unwrap();
        assert_eq!(got.to_bits(), exact.to_bits());
        let wrong = 0.018_315_635_613_614_777f64;
        assert_ne!(wrong.to_bits(), exact.to_bits());
        assert!(check_beta_pow_t("t", "beta1_pow_t", beta, n, wrong).is_err());
        for bad in [0.01, 1e-3, 0.0] {
            assert!(check_beta_pow_t("t", "beta1_pow_t", beta, n, bad).is_err());
        }
        assert_ne!(1.0 - wrong * beta as f64, 1.0 - exact * beta as f64);
    }

    /// `cur >= 2^-54` の領域では、再現回数 `min_replay` を超えても 1 ulp 差が全て拒否される。
    #[test]
    fn above_the_negligible_threshold_every_ulp_difference_is_rejected() {
        for (beta, min_replay, n) in [
            (0.999f32, 50u64, 4_000u64),
            (0.9999, 100, 20_000),
            (0.999_999, 100, 30_000),
        ] {
            let exact = host_pow(beta, n);
            assert!(exact >= POW_NEGLIGIBLE, "beta {beta}: 前提");
            assert!(check(beta, n, exact, replay_from(min_replay)).is_ok());
            for off in [exact.to_bits() + 1, exact.to_bits() - 1] {
                assert!(check(beta, n, f64::from_bits(off), replay_from(min_replay)).is_err());
            }
        }
    }

    /// 区間の端（下端 K・中間・上端 `p_cut`・真値）で、以後 10 step の `step_size`・
    /// `bias_correction2_sqrt` が連続実行と bit 一致する。
    #[test]
    fn values_in_the_interval_do_not_change_the_updates() {
        let (b1, b2) = (0.9f32, 0.99f32);
        let lr = 0.1f32;
        let (p_cut, done) = cut_point(b1, replay_from(100));
        let k = terminal_k(b1 as f64).unwrap();
        for n in [done + 1, 1_000, 50_000, 10_000_000] {
            let (e1, e2) = (host_pow(b1, n), host_pow(b2, n));
            let mid = f64::from_bits((k.to_bits() + p_cut.to_bits()) / 2);
            for cand in [k, mid, p_cut, e1] {
                let got = check_v(b1, n, cand, replay_from(100)).unwrap();
                assert!(got < POW_NEGLIGIBLE);
                assert_eq!(
                    update_coeffs(got, e2, b1, b2, lr, 10),
                    update_coeffs(e1, e2, b1, b2, lr, 10),
                    "n {n} cand {cand:e}"
                );
            }
        }
    }

    /// `1.0 - x == 1.0` が `x < 2^-54`（その 1 ulp 下を含む）で成り立つ。
    #[test]
    fn one_minus_x_is_one_below_two_pow_minus_54() {
        let below = f64::from_bits(POW_NEGLIGIBLE.to_bits() - 1);
        assert_eq!(1.0 - below, 1.0);
        assert_eq!(1.0 - POW_NEGLIGIBLE, 1.0, "tie は偶数丸めで 1.0");
        assert_eq!(1.0 - 0.0, 1.0);
        let above = f64::from_bits(POW_NEGLIGIBLE.to_bits() + 1);
        assert_ne!(1.0 - above, 1.0);
    }

    /// 総当たり寄り: beta 十数種 × 小さい `min_replay`・2 種の `negligible` で、実際の逐次積の全 step の値を
    /// 検査に通す。正当値は全 step で受理され、さらに 1 step 進めた値も受理される（閉じている）。打ち切り前は
    /// 1 ulp 差を拒否する。
    #[test]
    fn exhaustive_sweep_accepts_genuine_values_and_stays_closed() {
        let betas = [
            0.0f32,
            -0.0,
            1e-38,
            1e-10,
            0.3,
            0.5,
            0.51,
            0.6,
            0.9,
            0.99,
            0.999,
            0.9999,
            0.999_999_9,
            f32::from_bits(1.0f32.to_bits() - 1),
        ];
        for beta in betas {
            let b = beta as f64;
            for limit in [(1u64, POW_NEGLIGIBLE), (7, 1e-2), (64, 1e-2)] {
                let upto = if b > 0.9 { 1_200 } else { 700 };
                let mut p = 1.0f64;
                let mut cut_step: Option<u64> = None;
                for n in 1..=upto {
                    p *= b;
                    if cut_step.is_none() && n >= limit.0 && p < limit.1 {
                        cut_step = Some(n);
                    }
                    assert!(
                        check(beta, n, p, limit).is_ok(),
                        "beta {beta} n {n} p {p:e}"
                    );
                    assert!(
                        check(beta, n + 1, p * b, limit).is_ok(),
                        "closed: beta {beta} n {n}"
                    );
                    if b != 0.0 && p > 0.0 && cut_step.is_none_or(|c| n < c) {
                        for off in [p.to_bits() + 1, p.to_bits() - 1] {
                            assert!(
                                check(beta, n, f64::from_bits(off), limit).is_err(),
                                "beta {beta} n {n}: 1ulp"
                            );
                        }
                    }
                }
            }
        }
    }

    /// 1 未満で最大の f32 でも、`cur < 2^-54` までの再現回数は上界（約 6.3e8）以内。release で実行する
    /// 重いテスト（`cargo test --release -- --ignored`）。本番定数で `step_count = 2^40` と `2^40 - 1`
    /// の往復（区間の下端 K を受理）も確かめる。
    #[test]
    #[ignore = "release で約 1 秒かかる（debug では数十秒）"]
    fn replay_count_for_the_largest_beta_stays_within_the_bound() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let b = beta as f64;
        let (mut cur, mut n) = (1.0f64, 0u64);
        while cur >= POW_NEGLIGIBLE {
            cur *= b;
            n += 1;
        }
        println!("replay count to 2^-54 = {n}");
        assert!(n < 630_000_000, "{n}");
        let k = terminal_k(b).unwrap();
        let t = std::time::Instant::now();
        assert!(check_beta_pow_t_with_limit("t", "beta1_pow_t", beta, 1 << 40, k, PROD).is_ok());
        assert!(
            check_beta_pow_t_with_limit("t", "beta1_pow_t", beta, (1 << 40) - 1, k, PROD).is_ok()
        );
        println!("check time (2 checks) = {:?}", t.elapsed());
    }

    // ---- イシュー #4369: 逐次再現の処理量（受理集合は変えない） ----

    /// 早期拒否・順序・共有を入れる前の素朴な参照実装（#4368 の実装と同じ判定）。
    fn naive_pow(beta: f32, n: u64, restored: f64, limit: Limit) -> Result<f64, ()> {
        let b = f64::from(beta);
        if n == 0 {
            return if restored.to_bits() == 1.0f64.to_bits() {
                Ok(1.0)
            } else {
                Err(())
            };
        }
        if b == 0.0 {
            return if restored == 0.0 {
                Ok(if b.is_sign_negative() && n % 2 == 1 {
                    -0.0
                } else {
                    0.0
                })
            } else {
                Err(())
            };
        }
        let floor_k = terminal_k(b).unwrap_or(0.0);
        if restored.is_nan() || restored.is_sign_negative() || restored > b || restored < floor_k {
            return Err(());
        }
        let (mut cur, mut done, mut cut) = (1.0f64, 0u64, false);
        while done < n {
            let next = cur * b;
            if next.to_bits() == cur.to_bits() {
                break;
            }
            cur = next;
            done += 1;
            if done >= limit.0 && cur < limit.1 {
                cut = done < n;
                break;
            }
        }
        if !cut {
            if restored.to_bits() == cur.to_bits() {
                Ok(restored)
            } else {
                Err(())
            }
        } else if restored <= cur {
            Ok(restored)
        } else {
            Err(())
        }
    }

    /// 早期拒否・共有つきの実装が、素朴な参照実装と受理／拒否・返す値まで全一致する
    /// （beta 多数 × step 数 × 候補値 = 真値・±1 ulp・K・K-1・p_cut とその前後・到達不能値）。
    #[test]
    fn early_rejection_and_sharing_keep_the_accepted_set() {
        let betas = [
            0.0f32,
            -0.0,
            1e-3,
            0.5,
            0.9,
            0.999,
            0.9999,
            0.99999,
            f32::from_bits(1.0f32.to_bits() - 1),
            f32::MIN_POSITIVE,
        ];
        for &b1 in &betas {
            for &b2 in &betas {
                let limit = if b1.max(b2) > 0.999_999 { FASTER } else { FAST };
                // 長い逐次再現（n = 1<<20）は直積の内側で繰り返すと重いため、代表の組
                // （1 未満で最大の f32 を 0.9・0.0 と組んだもの）だけに絞る。短い n は全組で維持する。
                let long_ok = [b1, b2].iter().any(|&b| b == betas[8])
                    && [b1, b2]
                        .iter()
                        .all(|&b| b == betas[8] || b == 0.9 || b == 0.0);
                let ns: &[u64] = if long_ok {
                    &[0, 1, 2, 7, 100, 5_000, 1 << 20]
                } else {
                    &[0, 1, 2, 7, 100, 5_000]
                };
                for &n in ns {
                    let mut cands1 = vec![0.5f64, 1.0, 0.0, -0.0, f64::NAN];
                    let mut cands2 = cands1.clone();
                    for (b, cands) in [(b1, &mut cands1), (b2, &mut cands2)] {
                        let hp = host_pow(b, n.min(5_000));
                        cands.push(hp);
                        cands.push(f64::from_bits(hp.to_bits().wrapping_add(1)));
                        cands.push(f64::from_bits(hp.to_bits().wrapping_sub(1)));
                        if let Some(k) = terminal_k(f64::from(b)) {
                            cands.push(k);
                            cands.push(f64::from_bits(k.to_bits().wrapping_sub(1)));
                            cands.push(f64::from_bits(k.to_bits() + 1));
                        }
                        let (pc, _) = cut_point(b, limit);
                        cands.push(pc);
                        cands.push(f64::from_bits(pc.to_bits() + 1));
                        cands.push(f64::from_bits(pc.to_bits().wrapping_sub(1)));
                    }
                    // 各候補の参照結果は直積の外側で一度だけ求める。
                    let w1: Vec<_> = cands1.iter().map(|&r| naive_pow(b1, n, r, limit)).collect();
                    let w2: Vec<_> = cands2.iter().map(|&r| naive_pow(b2, n, r, limit)).collect();
                    for (i1, &r1) in cands1.iter().enumerate() {
                        for (i2, &r2) in cands2.iter().enumerate() {
                            let (want1, want2) = (w1[i1], w2[i2]);
                            let got = check_beta_pow_pair("t", (b1, b2), n, (r1, r2), limit);
                            match (want1, want2) {
                                (Ok(a), Ok(b)) => {
                                    let (ga, gb) = got.unwrap_or_else(|e| {
                                        panic!("b {b1} {b2} n {n} r {r1} {r2}: {e:?}")
                                    });
                                    assert_eq!(
                                        (ga.to_bits(), gb.to_bits()),
                                        (a.to_bits(), b.to_bits()),
                                        "b {b1} {b2} n {n} r {r1} {r2}"
                                    );
                                }
                                _ => assert!(got.is_err(), "b {b1} {b2} n {n} r {r1} {r2}"),
                            }
                        }
                    }
                }
            }
        }
    }

    /// 1 未満で最大の f32 と巨大な `step_count` でも、`0.5` のような値は逐次積が `0.5` を下回った時点
    /// （約 1.2e7 回）で拒否される。最悪値（約 6.3e8 回）までは回らない。時間ではなく回数で判定する。
    #[test]
    fn a_value_below_the_running_product_is_rejected_early() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let rep = replay_pow(
            f64::from(beta),
            1 << 40,
            (POW_REPLAY_LIMIT, POW_NEGLIGIBLE),
            0.5,
        );
        match rep {
            PowReplay::Above { done, .. } => {
                assert!(done > 1_000_000 && done < 20_000_000, "{done}");
            }
            PowReplay::Reached { .. } => panic!("早期拒否されなかった"),
        }
        let r = check_beta_pow_pair(
            "t",
            (beta, beta),
            1 << 40,
            (0.5, 0.5),
            (POW_REPLAY_LIMIT, POW_NEGLIGIBLE),
        );
        assert!(r.is_err());
    }

    /// 同一 beta は再現 1 回にまとめる。片方だけ不正なら拒否し、打ち切り領域で 2 値が異なっても両方が
    /// 区間内なら受理する。beta が違えば再現は 2 回。
    #[test]
    fn identical_betas_share_one_replay() {
        let beta = 0.9f32;
        let b = f64::from(beta);
        let n = 5_000u64;
        let limit = FAST;
        let (pc, _) = cut_point(beta, limit);
        let calls = || REPLAY_CALLS.with(|c| c.get());
        let c0 = calls();
        // 打ち切り前（厳密一致）になる小さい step で 1 回の再現を確かめる。
        let r = check_beta_pow_pair(
            "t",
            (beta, beta),
            3,
            (host_pow(beta, 3), host_pow(beta, 3)),
            limit,
        );
        assert!(r.is_ok());
        assert_eq!(calls() - c0, 1, "同一 beta は再現 1 回");
        let c1 = calls();
        let _ = check_beta_pow_pair(
            "t",
            (beta, 0.8f32),
            3,
            (host_pow(beta, 3), host_pow(0.8, 3)),
            limit,
        );
        assert_eq!(calls() - c1, 2, "beta が違えば再現 2 回");
        // 片方だけ不正（beta1 側は真値、beta2 側は 1 ulp ずれ）。
        let bad = f64::from_bits(host_pow(beta, 3).to_bits() + 1);
        assert!(
            check_beta_pow_pair("t", (beta, beta), 3, (host_pow(beta, 3), bad), limit).is_err()
        );
        assert!(
            check_beta_pow_pair("t", (beta, beta), 3, (bad, host_pow(beta, 3)), limit).is_err()
        );
        // 打ち切り領域: 2 値が異なっても `[K, p_cut]` 内なら両方受理。
        let k = terminal_k(b).unwrap();
        let inside = if k < pc { (k, pc) } else { (pc, pc) };
        let r = check_beta_pow_pair("t", (beta, beta), n, inside, limit).unwrap();
        assert_eq!(
            (r.0.to_bits(), r.1.to_bits()),
            (inside.0.to_bits(), inside.1.to_bits())
        );
        // 片方が区間の外（p_cut 超）なら拒否。
        let above = f64::from_bits(pc.to_bits() + 1);
        assert!(check_beta_pow_pair("t", (beta, beta), n, (inside.0, above), limit).is_err());
    }

    /// beta2 側の明白な不整合（O(1) で拒否される値）では、beta1 の逐次再現を走らせない。
    #[test]
    fn an_obviously_bad_beta2_value_skips_the_beta1_replay() {
        let (b1, b2) = (0.9f32, 0.999f32);
        let c0 = REPLAY_CALLS.with(|c| c.get());
        let r = check_beta_pow_pair(
            "t",
            (b1, b2),
            100,
            (host_pow(b1, 100), f64::NAN),
            replay_from(10),
        );
        assert!(r.is_err());
        assert_eq!(REPLAY_CALLS.with(|c| c.get()) - c0, 0, "再現に入らない");
    }
}
