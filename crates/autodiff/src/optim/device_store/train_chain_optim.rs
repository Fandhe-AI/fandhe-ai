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
//! - 呼ぶ先: [`super::train_chain`] の本体（SGD の既存入口と同じ待機・再試行ループ）。損失は
//!   [`ResidentChainLoss`]（MSE／CrossEntropy。#4363）の引数で選び、CE の事前検証・capture 不使用は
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
//! （kind・値域）を通し、デバイスの確保・H2D は検証後にだけ行う（OWASP A03）。いずれも成功時だけ store を確定し、失敗時は store を変えない。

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

use super::train_chain::{ChainMode, ResidentChainLoss};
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
    store.train_step_device_chain_with(tape, x, y, steps, mode)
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

/// `beta*_pow_t` の逐次再現で、少なくとも再現する回数（2^26。これ以降は `cur < POW_NEGLIGIBLE` になるまで続ける）。
const POW_REPLAY_LIMIT: u64 = 1 << 26;

/// 更新に影響しない大きさ（2^-54）。更新係数は `bias_correction = 1.0 - pow`（f64。
/// `DeviceParamStore::next_adam_state`）だけを通して `pow` に依存する。`pow < 2^-54` なら `1.0 - pow`
/// は厳密に `1.0` に丸まる（`1.0` の直下の隣接値との中点は `1 - 2^-54`、`1.0` との距離が半 ulp
/// `2^-54` 未満。`pow == 2^-54` でも tie は偶数丸めで `1.0`）。逐次積は単調非増加なので以後の全 step でも
/// `1.0` のままで、`pow < 2^-54` の領域の値の違いは再開後の更新を変えない。
const POW_NEGLIGIBLE: f64 = 1.0 / 18_014_398_509_481_984.0; // 2^-54

/// 復元する `beta*_pow_t`（`restored`）を `step_count` に対して検査し、**確定値**を返す
/// （[`POW_REPLAY_LIMIT`]・[`POW_NEGLIGIBLE`]）。本体は [`check_beta_pow_t_with_limit`]。
fn check_beta_pow_t(
    who: &str,
    name: &str,
    beta: f32,
    step_count: u64,
    restored: f64,
) -> Result<f64, AutodiffError> {
    check_beta_pow_t_with_limit(
        who,
        name,
        beta,
        step_count,
        restored,
        (POW_REPLAY_LIMIT, POW_NEGLIGIBLE),
    )
}

/// `beta*_pow_t` の整合検査の本体。ホスト `Adam`／`AdamW` と共有する更新（`pow_t *= beta as f64`。
/// `next_adam_state`）を `1.0` から `step_count` 回までそのまま再現して検査し、受理した場合は store へ
/// 取り込む**確定値**を返す。`limit = (min_replay, negligible)` はテストから差し替えられる。
/// - `step_count == 0` は `1.0`（bit 一致）
/// - `beta == ±0.0`（`step_count >= 1`）: 累乗は `±0.0` で、bias correction は `1 - (±0.0) == 1.0` なので
///   ゼロの符号は更新値に影響しない。`restored == 0.0`（`+0.0`・`-0.0` のどちらも可。非ゼロ・NaN は
///   拒否）なら受理し、復元先の beta と `step_count` から求めた符号のゼロ（閉形式。`-0.0` は奇数回で
///   `-0.0`・偶数回で `+0.0`。ホストの逐次積と bit 一致）へ**正規化して返す**
/// - それ以外は逐次再現する。再現は、**`step_count` に達する・固定点（`next.to_bits() == cur.to_bits()`）に
///   達する・「`min_replay` 回以上 かつ `cur < negligible`」になる**のいずれかで止める。前 2 つで止まったら
///   **bit 単位の厳密一致**（許容誤差なし）を要求する。再現回数は `step_count` によらず beta だけで決まる
///   上界を持つ（`cur < 2^-54` に達するまで。f32 の beta < 1 では最大で約 37.4 * 2^24 ≒ 6.3e8 回）。beta は
///   optimizer の設定（信頼側）で、外部の state は回数を増やせない
/// - 3 つ目で止まった（`cur` が更新に影響しない領域に入った）場合だけ、残りの回数 `r` について、
///   `step_count >= UPPER_CAP`（2^40）なら終着点 `from_bits(K)`（[`terminal_k`]）との bit 一致、それ未満なら
///   丸め誤差の上界から導いた**到達可能範囲**（[`reachable_range`]。許容誤差ではない。下端は `K` 以上）に
///   入る値を受理する。この領域の値は更新を変えない（[`POW_NEGLIGIBLE`]）ので範囲検査で足りる
///
/// ホストの `set_lr` 以外に途中で `beta` を変える経路は無い（`Adam`／`AdamW` の config は `lr` のみ
/// 可変）。復元先 `optimizer` の `beta` が元の設定と同じであることは呼び出し側の前提（状態形式は
/// `beta` を持たないため検出できない）。
fn check_beta_pow_t_with_limit(
    who: &str,
    name: &str,
    beta: f32,
    step_count: u64,
    restored: f64,
    limit: (u64, f64),
) -> Result<f64, AutodiffError> {
    let (min_replay, negligible) = limit;
    let beta = f64::from(beta);
    let reject = |expected: &str| {
        invalid(
            who,
            &format!(
                "{name} is not reachable from the optimizer's beta at step_count {step_count} \
                 ({expected}, got {restored})"
            ),
        )
    };
    if step_count == 0 {
        return if restored.to_bits() == 1.0f64.to_bits() {
            Ok(1.0)
        } else {
            Err(reject("expected 1"))
        };
    }
    if beta == 0.0 {
        // `restored == 0.0` は `±0.0` を受理し NaN・非ゼロを拒否する。
        return if restored == 0.0 {
            Ok(if beta.is_sign_negative() && step_count % 2 == 1 {
                -0.0
            } else {
                0.0
            })
        } else {
            Err(reject("expected a zero"))
        };
    }
    let mut cur = 1.0f64;
    let mut done = 0u64;
    let mut cut = false;
    while done < step_count {
        let next = cur * beta;
        if next.to_bits() == cur.to_bits() {
            // 固定点。以後は不変なので `step_count` まで届いたのと同じ（厳密一致）。
            done = step_count;
            break;
        }
        cur = next;
        done += 1;
        if done >= min_replay && cur < negligible {
            cut = done < step_count;
            break;
        }
    }
    if !cut {
        return if restored.to_bits() == cur.to_bits() {
            Ok(restored)
        } else {
            Err(reject(&format!("expected {cur}")))
        };
    }
    // `cur`（= `S_done`）は更新に影響しない領域。以降の `r` 回は終着点・範囲で検査する。
    if step_count >= UPPER_CAP
        && let Some(k) = terminal_k(beta)
    {
        return if restored.to_bits() == k.to_bits() {
            Ok(restored)
        } else {
            Err(reject(&format!("expected the terminal value {k:e}")))
        };
    }
    match reachable_range(beta, cur, step_count - done) {
        Some((lo, hi)) if !restored.is_sign_negative() && (lo..=hi).contains(&restored) => {
            Ok(restored)
        }
        _ => Err(reject("outside the reachable range")),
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
/// `K <= floor(0.5/(1-b)) + 1`。実演算 `from_bits(k) * b == from_bits(k)`（tie の偶数丸めを含む）で
/// 候補 `floor(0.5/(1-b)) + 2` から下へ確かめて最大の `k` を取る（`1-b` は f32 由来なら f64 で厳密）。
fn terminal_k(b: f64) -> Option<f64> {
    if !(b > 0.0 && b < 1.0) {
        return None;
    }
    if b <= 0.5 {
        return Some(0.0);
    }
    let cand = (0.5 / (1.0 - b)).floor() as u64 + 2;
    // `K` は候補の 2 以内にある。余裕を見て 64 回まで下がる（無ければ `None` で範囲検査へ倒す）。
    (cand.saturating_sub(64)..=cand).rev().find_map(|k| {
        let v = f64::from_bits(k);
        (k > 0 && (v * b).to_bits() == v.to_bits()).then_some(v)
    })
}

/// 逐次積 `S_{k+1} = fl(S_k * b)`（`0 < b < 1`）の、`p_l`（厳密に再現済みの値 `S_L`）から `r` 回後の
/// 値 `S_{L+r}` が必ず入る範囲 `(lo, hi)` を返す。`b` が `0 < b < 1` でなければ `None`
/// （呼び出し側は拒否する）。NaN・inf・panic を出さず、`r` に対し `O(log r)` 時間。
///
/// # 導出（なぜ上界・下界になるか）
/// `u = 2^-53`。f64 の乗算は結果が正規数の範囲なら相対誤差が `u` 以下。
/// - 逐次積: `S_{k+1} = S_k * b * (1 + d_k)`, `|d_k| <= u` なので、途中がすべて正規数なら
///   `S_{L+r} = p_l * b^r * Π_{k=1..r}(1 + d_k)`（`r` 個）
/// - 二乗法の計算値 `c`: 二乗は相対誤差を倍にするため、展開すると `r` 枚の葉 `b` と `r-1` 回の乗算の
///   木と同じで、`c = b^r * Π_{i=1..r-1}(1 + e_i)`, `|e_i| <= u`（乗算 127 回ではなく `r-1` 回分の誤差）。
///   途中値（`acc`・`base`）が `2^-900` 以上である間は全中間値が正規数で、この式が成り立つ
/// - 両者から `S / (p_l * c) = Π(1+d_k) / Π(1+e_i)`。よって
///   上側 `<= (1+u)^r / (1-u)^(r-1) <= exp(r*u + (r-1)*u/(1-u)) <= exp(2*r*u/(1-u))`、
///   下側 `>= (1-u)^r / (1+u)^(r-1) >= exp(-r*u/(1-u) - (r-1)*u) >= exp(-2*r*u/(1-u))`
///   （`ln(1+x) <= x`、`ln(1-x) >= -x/(1-x)` を使う）
/// - 安全係数 `SAFE`（`2^-40`）が吸収するのは `r as f64` の変換誤差・`exp` の誤差・`c` を `acc` から
///   取り出す最後の丸めだけ（`r*u` 由来の項は上の指数に含めてある）。`r*u` が巨大でも `exp` は
///   `inf`／`0` に飽和するだけで NaN にならない（`hi` は後述の単調性で `p_l` に、`lo` は 0 に抑える）
/// - 単調性: `0 < b < 1` の逐次積は丸めを含めても単調非増加（`fl` は単調）なので `hi <= p_l`、`lo >= 0`
/// - **上界は `r' = min(r, UPPER_CAP)`（`UPPER_CAP = 2^40`）で計算する**: 単調性から `r' <= r` なら
///   `S_{L+r} <= S_{L+r'} <= hi(r')`。`r` が巨大だと指数 `2*r*u/(1-u)` が大きくなり、`exp` が `inf` に
///   飽和する前に（`r ~ 2.8e18` 付近で）上界が `p_l` を超えて `min(p_l)` に戻り、上界が緩む。`r'` なら
///   `r'*u = 2^-13`、指数は約 `2^-12`（`growth ≈ 1 + 2^-12`）で飽和しない。`2^40` を選んだ理由: 1 未満の
///   f32 の `b` は `b <= 1 - 2^-24` なので `b^(2^40) <= exp(-2^16)` は f64 の最小の正規数より遥かに小さく、
///   `r >= 2^40` の上界はどの `b` でも「アンダーフロー打ち切り側」に揃う。下界は全 `r` で計算する
///   （`r` が大きいと `decay` が 0 に飽和して `lo = 0` になるだけで、正当な値は拒否しない）
/// - 非正規数: 相対誤差の上界は結果が正規数のときだけ成り立つ。(a) 上界側: 値が正規数ならそこまで全て
///   正規数なので上の式が成り立ち、非正規数なら `MIN_POSITIVE` 未満なので `hi = max(hi, MIN_POSITIVE)`。
///   (b) 下界側: 最初に非正規数になる step `m` では真の積 `S_{m-1}*b < MIN_POSITIVE`（`fl` が単調で
///   `MIN_POSITIVE` は表現可能）。`lo` は `m` 以前では `S_{m-1}*b` 以下なので `lo(n) <= lo(m) <
///   MIN_POSITIVE` となる。よって `lo < MIN_POSITIVE` なら `lo = 0` に広げれば、非正規数領域に入る
///   経路も取りこぼさない。ただし逐次積は終着点 `K`（[`terminal_k`]）を下回らないので、呼び出し側
///   （`reachable_range`）は下端を `max(lo, K)` に引き上げる
/// - `b^r` の途中値が `2^-900` を下回ったら、結果は `2^-899` 以下で下界は 0 とする（途中の
///   アンダーフローで二乗法の誤差評価が崩れるのを避ける。結果は途中値以下のため）。この打ち切りの
///   境目（`acc` が `2^-900` を跨ぐ `r`）では `hi` は厳密には `r` について非増加ではない（`2^-899` と
///   二乗法の値の切り替えで微増しうる）が、どちらも上界として正しい
fn reachable_range(b: f64, p_l: f64, r: u64) -> Option<(f64, f64)> {
    if !(b > 0.0 && b < 1.0) || !(p_l.is_finite() && p_l > 0.0) {
        return None;
    }
    let hi = upper_bound(b, p_l, r.min(UPPER_CAP));
    // 下端は終着点以上（逐次積は終着点 K を下回らない。`terminal_k` の証明）。`lower_bound` が
    // 非正規数域で 0 に広げた分は、到達不能な `K` 未満なので切り落とせる。
    let floor = terminal_k(b).unwrap_or(0.0);
    let lo = lower_bound(b, p_l, r).max(floor).min(hi);
    Some((lo, hi))
}

/// 上界の計算に使う `r` の上限（`reachable_range` の導出コメント参照）。
const UPPER_CAP: u64 = 1 << 40;
const REL_U: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
const REL_SAFE: f64 = 1.0 / 1_099_511_627_776.0; // 2^-40

/// `b^r` の二乗法での計算値に安全係数を掛けた `(下側, 上側)`。途中値が `2^-900` 未満になったら
/// `(0, 2^-899)`（結果は途中値以下のため）。
fn power_bounds(b: f64, r: u64) -> (f64, f64) {
    let tiny = f64::from_bits(((1023 - 900) as u64) << 52); // 2^-900
    let (mut acc, mut base, mut rem) = (1.0f64, b, r);
    while rem > 0 {
        if rem & 1 == 1 {
            acc *= base;
            if acc < tiny {
                return (0.0, tiny * 2.0);
            }
        }
        rem >>= 1;
        if rem > 0 {
            base *= base;
            if base < tiny {
                return (0.0, tiny * 2.0);
            }
        }
    }
    (acc * (1.0 - REL_SAFE), acc * (1.0 + REL_SAFE))
}

/// `S_{L+r}` の上界（`r` は呼び出し側が `UPPER_CAP` 以下に丸める）。`max(MIN_POSITIVE)`・`min(p_l)`。
fn upper_bound(b: f64, p_l: f64, r: u64) -> f64 {
    let (_, pow_hi) = power_bounds(b, r);
    // 指数の係数は `2*r*u/(1-u)`（導出コメント参照）。`r <= UPPER_CAP` なので飽和しない。
    let k = 2.0 * (r as f64 * REL_U) / (1.0 - REL_U);
    let growth = (k * (1.0 + REL_SAFE)).exp() * (1.0 + REL_SAFE);
    (p_l * pow_hi * growth).max(f64::MIN_POSITIVE).min(p_l)
}

/// `S_{L+r}` の下界（全 `r`）。`MIN_POSITIVE` 未満は 0 に広げる（呼び出し側が終着点で引き上げる）。
fn lower_bound(b: f64, p_l: f64, r: u64) -> f64 {
    let (pow_lo, _) = power_bounds(b, r);
    let k = 2.0 * (r as f64 * REL_U) / (1.0 - REL_U);
    let decay = (-k * (1.0 + REL_SAFE)).exp() * (1.0 - REL_SAFE);
    let lo = p_l * pow_lo * decay;
    if lo.is_nan() || lo < f64::MIN_POSITIVE {
        0.0
    } else {
        lo
    }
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
/// 持ち越し用。#4376 が呼ぶ）。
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
/// - 検証の順（実コードどおり）: キー集合の件数（期待数と**等しい**）と期待キーの存在を借用参照で
///   確認（`decode_state_dict` がキー名を複製する前。拒否メッセージには件数だけを入れ、外部のキー文字列は
///   並べない）→ `num_slots`（0 か `layout` 長）と各テンソルの shape を `layout` と突合 →
///   `decode_state_dict`（kind・値域・ホスト側の稠密化。大きさは上の突合で `layout` に有界）→
///   `beta*_pow_t` と `step_count` の整合 → バッファ長・二次モーメント `v` の符号。**デバイスの確保・転送は
///   すべての検証の後**。確保サイズは受け取った state ではなく `layout` から決める
/// - **`beta*_pow_t` の整合**: `step_count` 回の逐次積（`pow_t *= beta as f64`。ホストと同じ丸め）を
///   `1.0` から再現し、**bit 単位の厳密一致**（許容誤差なし）を要求する。再現は、`step_count` に達する・
///   固定点（アンダーフロー等で値が変わらなくなる）に達する・「2^26 回以上 かつ `pow < 2^-54`」になる、の
///   いずれかで止める。`2^-54` 未満では `1.0 - pow == 1.0` が厳密に成り立つ（以後の全 step でも）ため、
///   更新に影響しない。再現回数は `step_count` によらず beta だけで決まり（外部の state は増やせない）、
///   f32 の beta < 1 で最大約 6.3e8 回（beta1・beta2 合計で約 1.26e9 回）。release の実測は 1 未満で最大の
///   f32 で約 1 秒（通常の beta では数ミリ秒以下）。`beta == ±0.0` は閉形式。更新に影響しない領域に入った
///   後の残り回数だけは、終着点（`step_count >= 2^40`）または丸め誤差の上界から導いた**到達可能範囲**
///   （`reachable_range`。許容誤差ではない）で検査し、範囲外は `InvalidArgument`
///   （この領域では再開後の更新は連続実行と bit 一致するが、取り込んだ `pow` 自体は与えた値のままで、
///   再度 export した `beta*_pow_t` のビット列が連続実行と一致するとは限らない）
/// - **二次モーメント `v` の値**: 負の要素（`-inf` を含む）は `InvalidArgument`。`-0.0` は
///   `sqrt(-0.0) == -0.0` で無害なため受理する。NaN・`+inf` は、ホスト `load_state_dict` がバッファ値
///   （`m`・`v`）を検証せず bit 単位で復元する契約（`nn::optim::state_dict` モジュール doc）に
///   合わせて受理する（学習が生んだ値の往復を壊さない。受理後の更新は Tape 経路・ホストと同じ式で
///   NaN／`inf` を伝播する）。`m` は符号を問わない。AMSGrad 等の追加状態は `Adam`／`AdamW` に無い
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
    // `beta*_pow_t` は `step_count` 回の逐次積と一致する値だけを受理する（upload より前）。一致しない値を
    // 取り込むと、再開直後の bias correction が連続実行と変わる。`beta == ±0.0` のゼロの符号は更新値に
    // 影響しない（`1 - (±0.0) == 1.0`）ため照合せず、復元先の beta と `step_count` から求めた符号へ
    // 正規化した確定値を取り込む（受理した state を、その設定で連続実行した値と bit 一致させる）。
    let beta1_pow_t = check_beta_pow_t(
        WHO,
        "beta1_pow_t",
        hp.beta1,
        decoded.step_count,
        beta1_pow_t,
    )?;
    let beta2_pow_t = check_beta_pow_t(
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

    /// `limit` 回の再現の後は常に範囲検査へ移る設定（`negligible = inf`）。範囲・終着点の検査を小さい
    /// `limit` で試すために使う。更新に影響しない領域の判定は `check_neg` で別に試す。
    fn check_v(beta: f32, n: u64, restored: f64, limit: u64) -> Result<f64, AutodiffError> {
        check_beta_pow_t_with_limit(
            "t",
            "beta1_pow_t",
            beta,
            n,
            restored,
            (limit, f64::INFINITY),
        )
    }

    /// 本番と同じ `negligible = 2^-54` で、`min_replay` だけを小さくした検査。
    fn check_neg(beta: f32, n: u64, restored: f64, min_replay: u64) -> Result<f64, AutodiffError> {
        check_beta_pow_t_with_limit(
            "t",
            "beta1_pow_t",
            beta,
            n,
            restored,
            (min_replay, POW_NEGLIGIBLE),
        )
    }

    fn check(beta: f32, n: u64, restored: f64, limit: u64) -> Result<(), AutodiffError> {
        check_v(beta, n, restored, limit).map(|_| ())
    }

    /// 実際の逐次積を回した終着点（`step_count` を十分大きくして止まった値）。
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

    /// 逐次積と bit 一致する値だけを受理し、1 ulp のずれは拒否する。
    #[test]
    fn exact_match_is_bitwise() {
        for beta in [0.9f32, 0.999, 0.5] {
            for n in [0u64, 1, 2, 7, 100] {
                let want = host_pow(beta, n);
                assert!(check(beta, n, want, 1 << 10).is_ok(), "beta {beta} n {n}");
                if n > 0 {
                    let off = f64::from_bits(want.to_bits() + 1);
                    assert!(check(beta, n, off, 1 << 10).is_err());
                }
            }
        }
    }

    /// `beta = ±0.0`: ゼロの符号は更新値に影響しないため照合せず（`±0.0` のどちらも受理、非ゼロ・NaN は
    /// 拒否）、復元先の beta と step_count から求めた符号（ホストの逐次積と bit 一致。`-0.0` は符号が
    /// 交互）へ正規化した値を返す。
    #[test]
    fn zero_beta_normalizes_the_zero_sign_to_the_host_sequence() {
        for beta in [0.0f32, -0.0f32] {
            for n in [0u64, 1, 2, 3, 4, 5, 1_000_001, 1_000_002] {
                // 大きな n は偶奇だけで求まるため、ホストは小さい n に畳んで照合する。
                let host_n = if n > 8 { 8 + n % 2 } else { n };
                let want = host_pow(beta, host_n);
                if n == 0 {
                    assert_eq!(check_v(beta, 0, 1.0, 4).unwrap().to_bits(), want.to_bits());
                    continue;
                }
                for given in [0.0f64, -0.0] {
                    let got = check_v(beta, n, given, 4).unwrap();
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "beta {beta:?} n {n} given {given:?}"
                    );
                }
                // 非ゼロ・NaN は拒否（ゼロ以外の累乗は到達不能）。
                for bad in [f64::MIN_POSITIVE, 1e-300, 0.5, 1.0, f64::NAN] {
                    assert!(
                        check(beta, n, bad, 4).is_err(),
                        "beta {beta:?} n {n} bad {bad}"
                    );
                }
            }
        }
    }

    /// 固定点（最小の非正規数）に達した後は、上限を超える `step_count` でも固定点と一致する値だけを
    /// 受理する。
    #[test]
    fn fixed_point_requires_the_exact_value_beyond_the_limit() {
        let beta = 0.9f32;
        let fixed = host_pow(beta, 20_000);
        assert!(fixed > 0.0);
        let limit = 20_000u64; // 固定点には 8000 回ほどで達する。
        assert!(check(beta, 5_000_000, fixed, limit).is_ok());
        assert!(check(beta, 5_000_000, 0.0, limit).is_err());
    }

    /// 上限（小さい値）の数倍まで実際の逐次積を回し、全 step の正当な値が受理される（正当な状態を
    /// 拒否しない）。非正規数領域・固定点（0 を含む）に入る設定も含む。
    #[test]
    fn every_genuine_state_beyond_the_limit_is_accepted() {
        let cases: [(f32, u64, u64); 6] = [
            (0.999_999_9, 300, 3000),
            (0.999_999, 300, 3000),
            (0.9999, 500, 20_000),
            (0.9, 500, 9_000), // 非正規数領域を経て固定点へ
            (0.5, 100, 2_500), // 0 へ落ちる
            (0.99, 1_000, 90_000),
        ];
        for (beta, limit, upto) in cases {
            let mut p = 1.0f64;
            for n in 1..=upto {
                p *= beta as f64;
                assert!(
                    check(beta, n, p, limit).is_ok(),
                    "beta {beta} n {n} p {p:e}"
                );
            }
        }
    }

    /// 範囲外（0.0・1% ずれ・上限時点の値）は拒否する。
    #[test]
    fn values_far_from_the_true_product_are_rejected_beyond_the_limit() {
        for (beta, limit, n) in [(0.9999f32, 500u64, 2_000u64), (0.999_999, 300, 1_500)] {
            let p = host_pow(beta, n);
            assert!(check(beta, n, p, limit).is_ok());
            for bad in [0.0, p * 1.01, p * 0.99, -0.0, host_pow(beta, limit), 1.0] {
                assert!(
                    check(beta, n, bad, limit).is_err(),
                    "beta {beta} bad {bad:e}"
                );
            }
        }
    }

    /// 1 未満で最大の f32・極端な `step_count` でも panic せず有界時間で終わる。範囲は NaN にならず、
    /// 単調性の上界（上限時点の値）と 0 の間に収まる。
    #[test]
    fn extreme_step_counts_do_not_panic() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let limit = 1000u64;
        let p_l = host_pow(beta, limit);
        for n in [
            limit + 1,
            limit + 5,
            1 << 26,
            (1 << 26) + 3,
            u64::MAX / 2,
            u64::MAX,
        ] {
            let (lo, hi) = reachable_range(beta as f64, p_l, n - limit).unwrap();
            assert!(lo.is_finite() && hi.is_finite() && 0.0 <= lo && lo <= hi && hi <= p_l);
            let _ = check(beta, n, p_l, limit);
            let _ = check(beta, n, 0.0, limit);
        }
        // 範囲外の beta は範囲を返さない（呼び出し側は拒否する）。
        assert!(reachable_range(1.0, 0.5, 10).is_none());
        assert!(reachable_range(f64::NAN, 0.5, 10).is_none());
        assert!(reachable_range(0.5, 0.0, 10).is_none());
    }

    /// 二乗法の計算値 `c`（`reachable_range` と同じ手順）。
    fn squaring(b: f64, mut r: u64) -> f64 {
        let (mut acc, mut base) = (1.0f64, b);
        while r > 0 {
            if r & 1 == 1 {
                acc *= base;
            }
            r >>= 1;
            if r > 0 {
                base *= base;
            }
        }
        acc
    }

    /// 二乗法の誤差が `r*u` 規模になる領域（`r` が 2^13 を超え、旧式の `SAFE = 2^-40` では吸収できない）で、
    /// 実際の逐次積の値が範囲に入る。beta は 1 未満で最大の f32。逐次積と二乗法の計算値 `c` の相対差が
    /// 旧式の見積もり幅（127 回分の `u` ≒ `2^-40`）を超える `r` が実在することを確認する。なお旧式の
    /// 範囲は `exp(r*u)` の余裕（約 2e-10）も持つため、この `r` では旧式でも偶然通る（旧式で落ちる例は
    /// 見つかっていない。上の導出が示すのは、誤差が `2*r*u` まで育ちうるため旧式は上界として不十分、
    /// という点）。
    #[test]
    fn squaring_error_beyond_the_old_safe_margin_is_covered() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let b = beta as f64;
        let limit = 100u64;
        let p_l = host_pow(beta, limit);
        let old_width = 1.0 / 1_099_511_627_776.0; // 旧式の幅 2^-40
        let mut beyond_old_width = 0;
        for r in [
            1u64 << 20,
            (1 << 20) + 12_345,
            1 << 21,
            (1 << 21) + 777,
            3 << 20,
        ] {
            let mut seq = p_l;
            for _ in 0..r {
                seq *= b;
            }
            let (lo, hi) = reachable_range(b, p_l, r).unwrap();
            assert!(lo <= seq && seq <= hi, "r {r}: {lo:e} {seq:e} {hi:e}");
            assert!(check(beta, limit + r, seq, limit).is_ok());
            // 1e-6 ずれた値は拒否される（範囲は幅が 2^-20 程度以内に収まる）。
            assert!(check(beta, limit + r, seq * (1.0 + 1e-6), limit).is_err());
            let c = p_l * squaring(b, r);
            if (seq / c - 1.0).abs() > old_width {
                beyond_old_width += 1;
            }
        }
        assert!(
            beyond_old_width > 0,
            "二乗法の誤差が 2^-40 を超える r を含める"
        );
    }

    /// 巨大な `r` で上界が緩まない（`p_l` へ戻らない）。`r >= 2^36` では上界は 1e-100 未満、どの `r` でも
    /// 有限・非 NaN で `lo <= hi <= p_l`。`p_l` 自身・0.01・1e-3 は拒否する。`step_count >= 2^40` では終着点
    /// `from_bits(K)` だけを受理し、`0.0`・最小の非正規数・`K - 1` は到達不能なので拒否する（`K + 1` は
    /// `2^41` 以上で拒否）。
    #[test]
    fn upper_bound_stays_tight_for_huge_step_counts() {
        let max_below_one = f32::from_bits(1.0f32.to_bits() - 1);
        for (beta, limit) in [
            (max_below_one, 1000u64),
            (0.99999f32, 1000),
            (0.9999999, 1000),
        ] {
            let p_l = host_pow(beta, limit);
            let k = terminal_k(beta as f64).unwrap();
            let kb = k.to_bits();
            let rs = [
                1u64 << 30,
                1 << 36,
                1 << 40,
                1_000_000_000_000_000_000,
                2_700_000_000_000_000_000,
                2_800_000_000_000_000_000,
                3_000_000_000_000_000_000,
                u64::MAX / 2,
                u64::MAX - limit,
            ];
            for r in rs {
                let (lo, hi) = reachable_range(beta as f64, p_l, r).unwrap();
                assert!(lo.is_finite() && hi.is_finite() && k <= lo && lo <= hi && hi <= p_l);
                if r >= 1 << 36 {
                    assert!(hi < 1e-100, "beta {beta} r {r}: hi {hi:e}");
                }
                let n = limit + r;
                for bad in [p_l, 0.01, 1e-3, 0.0, f64::from_bits(1)] {
                    assert!(
                        check(beta, n, bad, limit).is_err(),
                        "beta {beta} n {n} bad {bad}"
                    );
                }
                if n >= 1 << 40 {
                    assert!(check(beta, n, k, limit).is_ok(), "beta {beta} n {n}: K");
                    assert!(check(beta, n, f64::from_bits(kb - 1), limit).is_err());
                }
                if n >= 1 << 41 {
                    assert!(check(beta, n, f64::from_bits(kb + 1), limit).is_err());
                }
            }
            for n in [1u64 << 36, 1 << 41, u64::MAX / 2, u64::MAX] {
                assert!(check(beta, n, p_l, limit).is_err());
                assert!(check(beta, n, 0.01, limit).is_err());
                assert!(check(beta, n, 0.0, limit).is_err());
                assert!(check(beta, n, f64::from_bits(1), limit).is_err());
                assert!(check(beta, n, f64::from_bits(kb - 1), limit).is_err());
                if n >= 1 << 40 {
                    assert!(check(beta, n, k, limit).is_ok(), "n {n}");
                }
            }
        }
    }

    /// 終着点 K: 実際の逐次積を回した固定点と `terminal_k` が一致する（0.6〜0.9999 等。1 未満で最大の
    /// f32 は K = 2^23）。非正規数域だけを 1 未満で最大の f32 とその 2・3・17・1000 個下の f32 で回し、
    /// K + 数千から K で止まる。
    #[test]
    fn terminal_k_matches_the_real_fixed_point() {
        for beta in [0.51f32, 0.6, 0.75, 0.9, 0.99, 0.999, 0.9999, 0.99995] {
            assert_eq!(
                terminal_k(beta as f64).unwrap().to_bits(),
                host_terminal(beta).to_bits(),
                "beta {beta}"
            );
        }
        // 既知値（0.6→1、0.75→2、0.9→4、0.99→50、0.999→500、0.9999f32→4999、0.99995f32→9998）。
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
            // 非正規数域だけを K + 数千から回す。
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
        // `b <= 0.5` は 0。範囲外は None。
        assert_eq!(terminal_k(0.5), Some(0.0));
        assert_eq!(terminal_k(1e-30), Some(0.0));
        assert!(
            terminal_k(1.0).is_none()
                && terminal_k(0.0).is_none()
                && terminal_k(f64::NAN).is_none()
        );
    }

    /// 総当たり寄り: beta 十数種 × 小さい limit で、実際の逐次積の全 step の値を `check` に通す。
    /// 正当値は全 step で受理され、exact 領域（`step <= limit` または固定点到達後）では 1 ulp 差が全て
    /// 拒否される。
    #[test]
    fn exhaustive_small_limit_sweep_accepts_genuine_and_rejects_off_by_one_ulp() {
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
            for limit in [1u64, 7, 64] {
                let upto = if b > 0.9 { 6_000 } else { 3_000 };
                let mut p = 1.0f64;
                // 固定点を検出する step（`check` の再現ループが `limit` 回以内に検出できるか）。
                let mut fixed_step: Option<u64> = None;
                for n in 1..=upto {
                    let next = p * b;
                    if next.to_bits() == p.to_bits() && fixed_step.is_none() {
                        fixed_step = Some(n);
                    }
                    p = next;
                    let got = check_v(beta, n, p, limit);
                    assert!(got.is_ok(), "beta {beta} limit {limit} n {n} p {p:e}");
                    let exact = n <= limit || fixed_step.is_some_and(|f| f <= limit) || b == 0.0;
                    if exact && b != 0.0 && p > 0.0 {
                        for off in [p.to_bits() + 1, p.to_bits() - 1] {
                            assert!(
                                check(beta, n, f64::from_bits(off), limit).is_err(),
                                "beta {beta} limit {limit} n {n}: 1ulp"
                            );
                        }
                    }
                }
            }
        }
    }

    /// 極端値の境界: `limit` ちょうど・`limit + 1`・`r = 1`・`u64::MAX`（panic・NaN なし）。
    #[test]
    fn boundary_step_counts_are_exact_or_in_range() {
        let beta = 0.999f32;
        let limit = 50u64;
        let p_l = host_pow(beta, limit);
        assert!(check(beta, limit, p_l, limit).is_ok());
        assert!(check(beta, limit, p_l * (1.0 + 1e-12), limit).is_err());
        let next = p_l * beta as f64;
        assert!(check(beta, limit + 1, next, limit).is_ok());
        assert!(check(beta, limit + 1, p_l * 0.99, limit).is_err());
        let (lo, hi) = reachable_range(beta as f64, p_l, 1).unwrap();
        assert!(lo <= next && next <= hi && hi / lo - 1.0 < 1e-9);
        assert!(check(beta, u64::MAX, p_l, limit).is_err());
        assert!(check(beta, u64::MAX, f64::NAN, limit).is_err());
        assert!(check(beta, u64::MAX, f64::INFINITY, limit).is_err());
    }

    /// `next_adam_state` と同じ式で、`pow1`・`pow2` から `steps` step 分の `(step_size, bias_correction2_sqrt)`
    /// の bit 列を作る（`lr`・betas は設定）。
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

    /// (1) 指摘の例（beta1 = 1-2^-24、step_count = 2^26+1）: 本番の定数で、正しい値（約 0.0183156356136428）
    /// は受理され、`0.018315635613614777`（旧範囲検査が受理した値）は拒否される。逐次積が 2^26 回を超えても
    /// `cur >= 2^-54` の間は厳密一致を要求する。
    #[test]
    fn production_constants_reject_the_range_accepted_value_near_two_pow_26() {
        let beta = f32::from_bits(1.0f32.to_bits() - 1);
        let n = (1u64 << 26) + 1;
        let exact = host_pow(beta, n);
        assert!((exact - 0.018_315_635_613_64).abs() < 1e-12, "{exact}");
        let got = check_beta_pow_t("t", "beta1_pow_t", beta, n, exact).unwrap();
        assert_eq!(got.to_bits(), exact.to_bits());
        let wrong = 0.018_315_635_613_614_777f64;
        assert_ne!(wrong.to_bits(), exact.to_bits());
        assert!(check_beta_pow_t("t", "beta1_pow_t", beta, n, wrong).is_err());
        // 受理されれば `bias_correction1 = 1 - pow` が連続実行と食い違う（更新に影響する領域）。
        assert_ne!(1.0 - wrong * beta as f64, 1.0 - exact * beta as f64);
    }

    /// (2) `cur >= 2^-54` の領域では、再現回数 `min_replay` を超えても 1 ulp 差が全て拒否され、
    /// 正しい値は受理される（範囲検査へ移らない）。
    #[test]
    fn above_the_negligible_threshold_every_ulp_difference_is_rejected() {
        for (beta, min_replay, n) in [
            (0.999f32, 50u64, 4_000u64),
            (0.9999, 100, 20_000),
            (0.999_999, 100, 30_000),
        ] {
            let exact = host_pow(beta, n);
            assert!(exact >= POW_NEGLIGIBLE, "beta {beta}: 前提");
            assert!(check_neg(beta, n, exact, min_replay).is_ok());
            for off in [exact.to_bits() + 1, exact.to_bits() - 1] {
                assert!(check_neg(beta, n, f64::from_bits(off), min_replay).is_err());
            }
        }
    }

    /// (3) 打ち切り後（`cur < 2^-54`）に範囲検査で受理される値（下端・上端・中間）で、以後 10 step の
    /// `step_size`・`bias_correction2_sqrt` が連続実行の値と bit 一致する。
    #[test]
    fn values_accepted_by_the_range_check_do_not_change_the_updates() {
        let (b1, b2) = (0.9f32, 0.99f32);
        let lr = 0.1f32;
        for n in [400u64, 1_000, 50_000, 10_000_000] {
            let (e1, e2) = (host_pow(b1, n), host_pow(b2, n));
            // 範囲の端を取り出す（打ち切りは `min_replay = 100` のあと `cur < 2^-54`）。
            let mut cur = 1.0f64;
            let mut done = 0u64;
            while !(done >= 100 && cur < POW_NEGLIGIBLE) {
                cur *= b1 as f64;
                done += 1;
            }
            if done >= n {
                continue;
            }
            let (lo, hi) = reachable_range(b1 as f64, cur, n - done).unwrap();
            for cand in [lo, (lo + hi) / 2.0, hi, e1] {
                if check_neg(b1, n, cand, 100).is_err() {
                    continue;
                }
                assert!(cand < POW_NEGLIGIBLE);
                assert_eq!(
                    update_coeffs(cand, e2, b1, b2, lr, 10),
                    update_coeffs(e1, e2, b1, b2, lr, 10),
                    "n {n} cand {cand:e}"
                );
            }
            // 2^-54 の境界: `1.0 - x == 1.0` は `x < 2^-54` で成り立つ（(4)）。
        }
    }

    /// (4) `1.0 - x == 1.0` が `x < 2^-54`（その 1 ulp 下を含む）で成り立つ。
    #[test]
    fn one_minus_x_is_one_below_two_pow_minus_54() {
        let below = f64::from_bits(POW_NEGLIGIBLE.to_bits() - 1);
        assert_eq!(1.0 - below, 1.0);
        assert_eq!(1.0 - POW_NEGLIGIBLE, 1.0, "tie は偶数丸めで 1.0");
        assert_eq!(1.0 - 0.0, 1.0);
        let above = f64::from_bits(POW_NEGLIGIBLE.to_bits() + 1);
        assert_ne!(1.0 - above, 1.0);
    }

    /// (5) 1 未満で最大の f32 でも、`cur < 2^-54` までの再現回数は上界（約 6.3e8）以内。release で実行する
    /// 重いテスト（`cargo test --release -- --ignored`）。step_count = 2^40 では終着点 K が受理される。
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
        assert!(check_beta_pow_t("t", "beta1_pow_t", beta, 1 << 40, k).is_ok());
        println!("check time = {:?}", t.elapsed());
    }
}
