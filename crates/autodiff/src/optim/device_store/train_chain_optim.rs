//! 常駐学習チェーン（[`super::train_chain`]）の更新段に optimizer（SGD／Adam／AdamW）を
//! 選ばせる内部入口と、Adam 系の状態のホストへの書き出し・取り込み（イシュー #4368。親 #4367・
//! ルート #4357。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 段階 1・§17 項目 1／7／11）。
//!
//! # 役割と呼び出し元
//! - 呼ぶ: facade の学習入口（`Sequential::fit` 系・#4375 以降）と、CPU／実機の比較テスト
//!   （#4369）。公開面ではない（facade は再エクスポートしない。`DeviceParamStore` の inherent
//!   `pub fn` は facade が型ごと再エクスポートして公開面になるため、入口は **フリー関数**として
//!   `optim::resident_train_chain` にだけ出す。`tests/api_surface.rs` が宣言位置と
//!   facade 非再エクスポートを機械検査する）
//! - 呼ぶ先: [`super::train_chain`] の本体（SGD の既存入口と同じ待機・再試行ループ）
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
//! からは足せないため本ツリーで用意する）。外部由来になりうる state は `decode_state_dict`
//! （キー集合・`num_slots` 上限・値域）と `layout` との shape 突合を通し、確保・H2D は検証後にだけ
//! 行う（OWASP A03）。いずれも成功時だけ store を確定し、失敗時は store を変えない。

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

use super::train_chain::{ChainLoss, ChainMode};
use super::{AdamHyperparams, AdamStepKind, AdamStoreState, ChainStep, DeviceParamStore};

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
            }),
            Self::AdamW(c) => Some(AdamHyperparams {
                kind: AdamStepKind::Decoupled,
                lr: c.lr,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: c.weight_decay,
            }),
        }
    }
}

/// [`DeviceParamStore::train_step_device_chain`] の optimizer 選択版（内部入口。損失は MSE の mean）。
/// forward・MSE・backward・更新を encode-only で 1 区間に積み loss ハンドルを返す。待機・再試行ループ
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
) -> Result<TrainStepLoss, BackendError> {
    // 新入口は Adam 履歴つき store への SGD を拒否し、書き込み後の `Unsupported` を区別する
    // （`optimizer_entry`）。既存の SGD・CE 入口は従来の検証・失敗の型を保つ。
    let mode = ChainMode {
        optimizer,
        loss_kind: ChainLoss::Mse,
        optimizer_entry: true,
    };
    store.train_step_device_chain_with(tape, x, y, steps, mode)
}

/// [`train_step_device_chain_with_optimizer`] の事前検証だけを行う（副作用なし）。facade の
/// 第 1 段（範囲外はフォールバックしない）が、チェーンを積む前に呼ぶ。
pub fn validate_train_step_device_chain_with_optimizer<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    optimizer: &ResidentChainOptimizer,
) -> Result<(), BackendError> {
    let mode = ChainMode {
        optimizer,
        loss_kind: ChainLoss::Mse,
        optimizer_entry: true,
    };
    store.validate_train_step_device_chain_with(tape, x, y, steps, mode)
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

/// `beta*_pow_t` の逐次再現の上限回数。大きな `step_count` でも検証時間を有界にする。
const POW_REPLAY_LIMIT: u64 = 1 << 20;

/// 復元する `beta*_pow_t`（`restored`）を `step_count` に対して検査する。ホスト `Adam`／`AdamW`
/// と共有する更新（`pow_t *= beta as f64`。`next_adam_state`）を `1.0` から `step_count` 回、上限
/// [`POW_REPLAY_LIMIT`] つきでそのまま再現し、厳密一致（許容誤差なし）を要求する。
/// - 固定点（`next == cur`。アンダーフロー・`beta == 0` 等）に達したら打ち切る。以後の値は固定点の
///   まま不変のため、`step_count` が上限を超えても固定点との厳密一致を要求する
/// - 上限内に固定点が無く `step_count` が上限を超える場合は、上限時点の値以下・`0.0` 以上かだけを
///   検査する（`beta < 1` の逐次積は単調非増加。再現の費用を上限で打ち切る代わりの緩和）
/// - `step_count == 0` は `1.0`
///
/// ホストの `set_lr` 以外に途中で `beta` を変える経路は無い（`Adam`／`AdamW` の config は `lr` のみ
/// 可変）。復元先 `optimizer` の `beta` が元の設定と同じであることは呼び出し側の前提（状態形式は
/// `beta` を持たないため検出できない）。
fn check_beta_pow_t(
    who: &str,
    name: &str,
    beta: f32,
    step_count: u64,
    restored: f64,
) -> Result<(), AutodiffError> {
    let beta = f64::from(beta);
    let replay = step_count.min(POW_REPLAY_LIMIT);
    let mut expected = 1.0f64;
    let mut fixed_point = false;
    for _ in 0..replay {
        let next = expected * beta;
        if next == expected {
            fixed_point = true;
            break;
        }
        expected = next;
    }
    let exact = step_count <= POW_REPLAY_LIMIT || fixed_point;
    let ok = if exact {
        restored == expected
    } else {
        (0.0..=expected).contains(&restored)
    };
    if ok {
        return Ok(());
    }
    Err(invalid(
        who,
        &format!(
            "{name} is not reachable from the optimizer's beta at step_count {step_count} \
             (expected {}{expected}, got {restored})",
            if exact { "" } else { "at most " }
        ),
    ))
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
    Ok(Some(out))
}

/// [`export_adam_state`] の逆。ホスト `Adam`／`AdamW` の `state_dict()` 形式の state から、
/// Adam 系の `m`・`v`・`step_count`・`beta*_pow_t` を store へ取り込む（次の fit 呼び出しへの
/// 持ち越し用。#4376 が呼ぶ）。
///
/// - 対象は optimizer 履歴の無い store（`adam_state`・SGD・RmsProp／Adagrad／LAMB の履歴なし、
///   pending なし）。違反は `InvalidArgument`。`Sgd` を渡しても `InvalidArgument`
/// - param groups つき・`MemoryOps` なしは `Unsupported`
/// - **呼び出し側の保証前提**: `m`・`v` はスロット番号（ホスト optimizer のパラメータ登録順）で
///   対応付ける。ホスト optimizer の呼び出し順と、復元先 store の登録順が同じパラメータを指して
///   いることは呼び出し側が保証する（shape が同じパラメータ同士の入れ替えは検証を通過し、
///   `m`・`v` が取り違えられる）
/// - 検証は `decode_state_dict`（kind・キー集合・`num_slots` 上限・値域）→ スロット数・shape を
///   `layout` と突合（稠密化より前）→ `beta*_pow_t` と `step_count` の整合 → shape・バッファ長・
///   二次モーメント `v` の符号、の順で、確保・転送はすべての検証の後。確保サイズは受け取った state
///   ではなく `layout` から決める
/// - **`beta*_pow_t` の整合**: `step_count` 回の逐次積（`pow_t *= beta as f64`。ホストと同じ丸め）を
///   `1.0` から再現した値との**厳密一致**（許容誤差なし）を要求する。再現は 2^20 回で打ち切り、
///   固定点（アンダーフロー・`beta == 0` 等で `next == cur`）に達したらその値と厳密一致を要求する。
///   固定点が無いまま `step_count` が 2^20 を超える場合だけ、上限時点の値以下・`0.0` 以上かを検査する
///   （検証時間を有界にするための緩和）。違反は `InvalidArgument`
/// - **二次モーメント `v` の値**: 負の要素（`-inf` を含む）は `InvalidArgument`。`-0.0` は
///   `sqrt(-0.0) == -0.0` で無害なため受理する。NaN・`+inf` は、ホスト `load_state_dict` がバッファ値
///   （`m`・`v`）を検証せず bit 単位で復元する契約（`nn::optim::state_dict` モジュール doc）に
///   合わせて受理する（学習が生んだ値の往復を壊さない。受理後の更新は Tape 経路・ホストと同じ式で
///   NaN／`inf` を伝播する）。`m` は符号を問わない。AMSGrad 等の追加状態は `Adam`／`AdamW` に無い
/// - 検証と 2 回の upload が全部成功してから一括で確定する。失敗時は store 不変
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

    // 稠密化（`decode_state_dict` 内の `dense_vec`）より前に、スロット数と各テンソルの論理形状を
    // `layout` と突合する。受け取った state の大きさで確保量が決まらないようにする（OWASP A03）。
    // 欠落キー・余剰キー等は続く `decode_state_dict` が拒否する。
    if let Some(t) = state.get(NUM_SLOTS_KEY) {
        let n = decode_u16x4_tensor(NUM_SLOTS_KEY, t)?;
        if n != 0 {
            if n != store.layout.len() as u64 {
                return Err(invalid(
                    WHO,
                    "slot count does not match the parameter layout",
                ));
            }
            for (i, l) in store.layout.iter().enumerate() {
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
    // `beta*_pow_t` は `step_count` 回の逐次積と厳密一致する値だけを受理する（upload より前）。
    // 一致しない値を取り込むと、再開直後の bias correction が連続実行と変わる。
    check_beta_pow_t(
        WHO,
        "beta1_pow_t",
        hp.beta1,
        decoded.step_count,
        beta1_pow_t,
    )?;
    check_beta_pow_t(
        WHO,
        "beta2_pow_t",
        hp.beta2,
        decoded.step_count,
        beta2_pow_t,
    )?;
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
        if v.iter().any(|&x| x < 0.0) {
            return Err(invalid(
                WHO,
                &format!("slot {i} second moment v has a negative element"),
            ));
        }
    }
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

    store.adam_m = Some(m_buf);
    store.adam_v = Some(v_buf);
    store.adam_state = Some(AdamStoreState {
        kind: hp.kind,
        beta1: hp.beta1,
        beta2: hp.beta2,
        eps: hp.eps,
        weight_decay: hp.weight_decay,
        beta1_pow_t,
        beta2_pow_t,
    });
    store.step_count = decoded.step_count;
    Ok(())
}
