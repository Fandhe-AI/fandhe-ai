//! C3（バイト入力の小型 CNN）の学習 1 step の時間内訳を測る診断用 example（イシュー #4701）。
//!
//! 役割: `fandhe_ai` の公開面だけで C3 相当の学習ループを組み、CPU／Metal それぞれで
//! 1 step の壁時計（層 0）・区間別の内訳（層 A）・op 単体の順伝播／逆伝播（層 B）・逆伝播の
//! tape 走査の段別内訳（層 d。イシュー #4922）を JSONL で出す。
//! 実行は `scripts/bench/framework-compare/run_breakdown_train_c3_4701.sh` が呼ぶ。
//! 記録は `docs/perf/train-c3-step-breakdown.md`、事前登録規則は
//! `docs/perf/logs/train-c3-breakdown-4701/RULE.txt`。
//!
//! - 学習データは合成（決定的 xorshift）。本文は含めない。
//! - 層 A は区間境界ごとに結果をホストへ読み出して同期するため、層 0 より遅くなる
//!   （観測負荷。`sum_of_sections_us` と `step_us` の差で併記する）。
//! - 層 0/A/B の計時はこの example の呼び出し側だけで行う。層 d だけが、autodiff／tensor-core／
//!   backend-metal の既定 OFF の診断フック（`#[doc(hidden)]`）を逆伝播の間だけ有効にする。
//!
//! 使い方: `cargo run --release -p fandhe-ai --example c3_train_breakdown -- \
//!   --device cpu|cuda|metal --layer 0|a|b|d --seq-len 128 --steps 70 --warmup 10 \
//!   [--mask-mode add|fill] [--fused-pool off|on|public] [--channels N] \
//!   [--verify-fused N [--verify-expect fused|fallback]] --out <jsonl>`
//!
//! `--mask-mode`（既定 add）: 詰め物の書き方。add は `relu + mask → max`、fill は
//! `masked_fill(pad, -1e9) → amax`。出力の全行に `mask_mode` を載せる。
//!
//! `--fused-pool`（既定 off）: on は 3 枝の「conv1d → relu → マスク加算 → 時間方向 max」を
//! 内部の融合入口で計算する。public は公開メソッド `Var::conv1d_relu_masked_max` に bool の
//! 有効マスクを渡す（どちらも add 専用・層 B とは併用不可）。`kind:"step"` 行に融合入口の
//! 発火・eager へ戻した回数・逆伝播の経路別回数（`fused_*` キー）を載せる。
//! マスクの作成は 3 経路とも計測区間の内側（`data_prep`）。public の bool マスクもそこで作る。
//!
//! `--channels N`（既定 128）: conv の出力チャネル数。既定以外のときだけ出力へ `channels` を載せる。
//!
//! `--verify-fused N`: N step のあいだ各 step で融合と eager を同じ params・バッチ・dropout
//! シードで回し、loss・勾配 9 個・更新後 params 9 個を `to_bits` で比べる（軌跡は eager 側）。
//! `--fused-pool public` のときは on・public の 2 経路を eager と比べる。
//! `--steps`・`--warmup` は使わず、fill・層 a/b/d とは併用しない。
//! `--verify-expect`（既定 fused）: fused は発火 3 回/step・戻り 0、fallback は発火 0・戻り 3 回/step。
//! 集計行 `kind:"verify_fused"` を書いた後、不一致、または期待に届かないとき非 0 で終わる。
//!
//! `--replay off|on`（既定 off）: on は学習 step を診断入口 `__ReplayTrainer` の記録と再生で回す
//! （待ち 2 回）。`--fused-pool public --mask-mode add --layer 0` かつ `--device cpu|metal` 限定で、
//! `--verify-fused` とは併用しない。再生した step は融合入口を通らないため `fused_*` は eager と変わる。
//! on のとき `kind:"step"` 行へ `replay*` キーを足す（off は出力不変）。環境変数は読まない。
//!
//! `--verify-replay N`（`--replay on` が必要・N は 2 以上）: N step、再生側と純 eager を同じシード・バッチで回し、
//! loss・勾配・更新後 params・AdamW 状態を `to_bits` で比べる。集計行 `kind:"verify_replay"` の
//! pass が偽（不一致・再生されない・待ちが 2 回でない・影の不一致など）なら非 0 で終わる。
//!
//! `--replay-lowering a|b`（既定 a。`--replay on` が必要・`--verify-replay` でも効く）: 再生計画の下ろし方。
//! 診断入口 `__ReplayTrainer::new` は記録時に下ろし方を自動で決める（Metal は b）が、この CLI は常に明示し、既定は過去の計測手順の再現のため a のまま。
//! b のときだけ `kind:"step"`・`kind:"verify_replay"` 行へ `"replay_lowering":"b"` を足す（a は出力不変）。
//!
//! `--replay-encode lean|legacy`（既定 lean。`--replay on` が必要）: Metal の再生の encode の削減（R1〜R4。
//! `docs/metal-replay-encode-reduction-design.md`）の有無。指定は `--replay on` 時に限るが、切り替えはプロセス全体の
//! 設定で、再生以外の区間版 AdamW の dispatch（R4）にも効く。CPU では経路が変わらない。legacy のときだけ
//! `kind:"step"`・`kind:"verify_replay"` 行へ `"replay_encode":"legacy"` を足す（lean は出力不変）。
//!
//! `--replay-nonfinite host|gpu`（未指定は Metal が gpu・ほかは host。`--replay on` が必要。gpu の明示は `--device metal` 専用）:
//! 再生の非有限検査を、待ちの後のホスト検査（host）にするか、cb の最後に積む検査部品とフラグ読み出し（gpu。
//! `docs/metal-replay-nonfinite-gpu-check-design.md`）にするか。切り替えはプロセス全体で、これから作る計画に効く。
//! 部品が未対応の経路はホスト検査へ戻らず、計画を作れない（再生されず `--verify-replay` は不合格になる）。
//! 実際に GPU 検査の計画が使われたときだけ（既定の Metal を含む）`kind:"step"`・`kind:"verify_replay"` 行へ
//! `"replay_nonfinite":"gpu"` を足す（host の計画は出力不変）。
//!
//! `--replay-prefetch off|l1|l2`（既定 off。`--replay on` が必要）: 次 step の準備を GPU の実行中に前倒しする
//! （`docs/metal-replay-next-step-prefetch-design.md`）。l1 は次の入力を渡して先読み、l2 は submit と finish の間に
//! 先読み・次のバッチと seed の準備も行う。切り替えはこれから作る trainer に効く。off 以外のときだけ
//! `kind:"step"`・`kind:"verify_replay"` 行へ `replay_prefetch*` キー（モードと置き場の使用回数）を足す（off は出力不変）。
//! `--verify-replay` では毎 step の export が置き場を捨てるため、import の後に先読みし直して使用経路も通す。
//!
//! 先読み（l1・l2）は次 step の dropout マスクも、グローバル RNG の写しから作っておく（ホストの置き場だけ。
//! デバイスへのアップロードは今の位置のまま）。次の step の入口で RNG の状態が写しと一致したときだけ使うので、
//! 乱数列・消費順は変わらない。l2 の窓は「次の seed を設定 → 先読み」の順にして一致させる（l1 は先読みの後に
//! seed を設定するため毎回捨てる）。`replay_prefetch_mask*` キー（載せた・使った・捨てた回数）を足す。
//!
//! `--replay-wait wait|spin`（既定 wait。`--replay on` が必要。spin は `--device metal` 専用）: 再生の 2 回の待ちを
//! `waitUntilCompleted`（wait）にするか、status の spin（spin。`docs/metal-replay-wait-spin-design.md` 段階 1）にするか。
//! 確認・非有限検査・状態の commit の順序は変わらない。切り替えはこれから作る trainer に効く。実際に spin の計画が
//! 使われたときだけ `kind:"step"`・`kind:"verify_replay"` 行へ `"replay_wait":"spin"` を足す（wait は出力不変。
//! Metal では spin で待った cb 数・予算超過でフォールバックした cb 数も `replay_spin_waits`・`replay_spin_fallbacks` に出す）。

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use fandhe_ai::Device;
use fandhe_ai::nn::loss::Reduction;
use fandhe_ai::optim::{AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai::{Tape, Tensor, Var};
use fandhe_ai_autodiff::backward_breakdown::BackwardPhase;
use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, ConvPoolFusedStats};
use fandhe_ai_autodiff::{
    __RecordArgs, __RecordOutcome, __ReplayCounters, __ReplayLowering, __ReplayMasks,
    __ReplayPrefetchCounters, __ReplayStep, __ReplayStepInput, __ReplaySubmit, __ReplayTrainer,
};
use fandhe_ai_tensor_core::BackendOps;
use fandhe_ai_tensor_core::diag_timer::{DiagKind, DiagTimerSnapshot};

type Err = Box<dyn std::error::Error>;

const BATCH: usize = 64;
const VOCAB: usize = 257;
const EMB: usize = 64;
const DEFAULT_CH: usize = 128;
const KERNELS: [usize; 3] = [3, 5, 7];
const CLASSES: usize = 9;
const DROPOUT: f32 = 0.3;
const PAD_NEG: f32 = -1e9;
const LR: f32 = 1e-3;
const WD: f32 = 1e-4;

/// 詰め物マスクの書き方。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MaskMode {
    Add,
    Fill,
}
impl MaskMode {
    fn as_str(self) -> &'static str {
        match self {
            MaskMode::Add => "add",
            MaskMode::Fill => "fill",
        }
    }
    fn parse(s: &str) -> Result<Self, Err> {
        match s {
            "add" => Ok(MaskMode::Add),
            "fill" => Ok(MaskMode::Fill),
            _ => Err(format!("未知の --mask-mode {s}（add|fill）").into()),
        }
    }
}

/// 3 枝の計算経路。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FusedPool {
    /// 通常の合成（conv1d → relu → add → max）。
    Off,
    /// 内部の融合入口。
    On,
    /// 公開メソッド。bool の有効マスクを渡す。
    Public,
}
impl FusedPool {
    fn as_str(self) -> &'static str {
        match self {
            FusedPool::Off => "off",
            FusedPool::On => "on",
            FusedPool::Public => "public",
        }
    }
    fn parse(s: &str) -> Result<Self, Err> {
        match s {
            "off" => Ok(FusedPool::Off),
            "on" => Ok(FusedPool::On),
            "public" => Ok(FusedPool::Public),
            _ => Err(format!("未知の --fused-pool {s}（off|on|public）").into()),
        }
    }
}

/// `--verify-fused` が期待する融合の結果。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    /// 発火 3 回/step・戻り 0。
    Fused,
    /// 発火 0・戻り 3 回/step。
    Fallback,
}
impl Expect {
    fn parse(s: &str) -> Result<Self, Err> {
        match s {
            "fused" => Ok(Expect::Fused),
            "fallback" => Ok(Expect::Fallback),
            _ => Err(format!("未知の --verify-expect {s}（fused|fallback）").into()),
        }
    }
    fn holds(self, s: &ConvPoolFusedStats) -> bool {
        let back: u64 = s.fwd_eager.values().sum();
        let k = KERNELS.len() as u64;
        match self {
            Expect::Fused => s.fwd_fused == k && back == 0,
            Expect::Fallback => s.fwd_fused == 0 && back == k,
        }
    }
}

/// マスクの形。Add は加算マスク `[B, 1, T]`（0 か `PAD_NEG`）、Valid は bool `[B, T]`（true = 有効）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskForm {
    Add,
    Valid,
}

/// `mask_max` に渡すマスク。
enum MaskArg<'a, 't> {
    Add(&'a Var<'t>),
    Fill(&'a Tensor<bool>),
}

/// 時間軸（dim 2）のマスク付き最大値。本体・層 B・テストが共通で通る。
fn mask_max<'t>(r: &Var<'t>, m: MaskArg<'_, 't>) -> Result<Var<'t>, Err> {
    Ok(match m {
        MaskArg::Add(mask) => r.add(mask)?.max(Some(2))?,
        MaskArg::Fill(pad) => r.masked_fill(pad, PAD_NEG)?.amax(Some(2))?,
    })
}

/// 加算マスク（0 か `PAD_NEG`）から、0 でない位置を真にした bool マスクを作る。
fn pad_mask(mask: &Tensor<f32>) -> Result<Tensor<bool>, Err> {
    let v: Vec<bool> = mask
        .as_slice()
        .ok_or("mask が非 contiguous")?
        .iter()
        .map(|x| *x != 0.0)
        .collect();
    Ok(Tensor::from_slice(&v, mask.shape())?)
}

/// 決定的な xorshift64*。暗号用途ではない。
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn uniform(rng: &mut Rng, shape: &[usize], bound: f32) -> Result<Tensor<f32>, Err> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * bound).collect();
    Ok(Tensor::from_slice(&v, shape)?)
}

/// C3 の全パラメータ。順序: emb, (conv w, conv b) x3, fc w, fc b。
fn init_params(seed: u64, ch: usize) -> Result<Vec<Tensor<f32>>, Err> {
    let mut rng = Rng(seed);
    let mut p = vec![uniform(&mut rng, &[VOCAB, EMB], 0.1)?];
    for k in KERNELS {
        let bound = 1.0 / ((EMB * k) as f32).sqrt();
        p.push(uniform(&mut rng, &[ch, EMB, k], bound)?);
        p.push(uniform(&mut rng, &[ch], bound)?);
    }
    let fb = 1.0 / ((ch * 3) as f32).sqrt();
    p.push(uniform(&mut rng, &[ch * 3, CLASSES], fb)?);
    p.push(uniform(&mut rng, &[CLASSES], fb)?);
    Ok(p)
}

struct Batch {
    ids: Tensor<i32>,
    /// `MaskForm::Add` のときだけ。
    mask: Option<Tensor<f32>>,
    /// `MaskForm::Valid` のときだけ。
    valid: Option<Tensor<bool>>,
    targets: Tensor<i32>,
}

impl Batch {
    fn add_mask(&self) -> Result<&Tensor<f32>, Err> {
        self.mask.as_ref().ok_or("加算マスクがない".into())
    }
}

/// バイト id（1..=256、詰め物 0）の `[B, T]`、`form` の形の詰め物マスク、ラベル `[B]` を作る。
/// 乱数の消費は `form` によらない。
fn make_batch(rng: &mut Rng, t: usize, form: MaskForm) -> Result<Batch, Err> {
    let mut ids = vec![0i32; BATCH * t];
    let add = form == MaskForm::Add;
    let mut mask = vec![0f32; if add { BATCH * t } else { 0 }];
    let mut valid = vec![true; if add { 0 } else { BATCH * t }];
    let mut targets = vec![0i32; BATCH];
    for b in 0..BATCH {
        let len = t / 4 + rng.below(t - t / 4 + 1);
        for j in 0..t {
            if j < len {
                ids[b * t + j] = 1 + rng.below(256) as i32;
            } else if add {
                mask[b * t + j] = PAD_NEG;
            } else {
                valid[b * t + j] = false;
            }
        }
        targets[b] = rng.below(CLASSES) as i32;
    }
    Ok(Batch {
        ids: Tensor::from_slice(&ids, &[BATCH, t])?,
        mask: if add {
            Some(Tensor::from_slice(&mask, &[BATCH, 1, t])?)
        } else {
            None
        },
        valid: if add {
            None
        } else {
            Some(Tensor::from_slice(&valid, &[BATCH, t])?)
        },
        targets: Tensor::from_slice(&targets, &[BATCH])?,
    })
}

/// 区間の累積時間（マイクロ秒）。層 0 では無効にして計時しない。
struct Prof {
    on: bool,
    acc: BTreeMap<&'static str, f64>,
    t0: Instant,
}
impl Prof {
    fn new(on: bool) -> Self {
        Prof {
            on,
            acc: BTreeMap::new(),
            t0: Instant::now(),
        }
    }
    fn start(&mut self) {
        if self.on {
            self.t0 = Instant::now();
        }
    }
    /// 区間を閉じる。`sync` は結果をホストへ読み出して非同期実行を確定させる。
    fn end(&mut self, name: &'static str, sync: Option<&Var<'_>>) {
        if !self.on {
            return;
        }
        if let Some(v) = sync {
            let _ = v.to_tensor();
        }
        *self.acc.entry(name).or_insert(0.0) += self.t0.elapsed().as_secs_f64() * 1e6;
        self.t0 = Instant::now();
    }
}

struct StepResult {
    step_us: f64,
    loss: f32,
    sections: BTreeMap<&'static str, f64>,
    bd: Option<BdStep>,
    /// `capture` のときだけ: 勾配 9 個と、ゼロ戻し前の更新後 params 9 個。
    grads: Option<Vec<Tensor<f32>>>,
    updated_raw: Option<Vec<Tensor<f32>>>,
    /// 記録した step の採否。
    record: Option<__RecordOutcome>,
    /// 記録にかかった時間（`step_us` には含めない）。
    rec_us: f64,
}

/// 層 d の 1 step ぶん。
struct BdStep {
    snap: fandhe_ai_autodiff::backward_breakdown::BackwardBreakdownSnapshot,
    /// `tape.backward` 呼び出しの壁時計（マイクロ秒）。
    backward_us: f64,
    /// `drop(grads)`・`drop(tape)`（層 A の backward 区間の外）の時間（マイクロ秒）。
    teardown_us: f64,
    /// backward 区間の Metal 転送カウンタ差分（macOS のみ）。
    #[cfg(target_os = "macos")]
    metal: fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot,
}

/// `train_step` の計測設定。
#[derive(Clone, Copy)]
struct StepCfg {
    t: usize,
    prof_on: bool,
    bd_on: bool,
    mask_mode: MaskMode,
    /// 3 枝の計算経路（On・Public は add 専用）。
    fused_pool: FusedPool,
    /// 勾配と更新後 params を結果へ複製する（照合用）。
    capture: bool,
}

/// eager の 1 step 後に再生の記録を行う口（`fused_pool == Public` 専用）。
struct RecordHook<'a> {
    tr: &'a mut __ReplayTrainer,
    ops: &'a dyn BackendOps,
}

/// 1 step（データ準備 → 順伝播 → 逆伝播 → AdamW 更新 → padding 行のゼロ戻し）。
fn train_step(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    params: &mut Vec<Tensor<f32>>,
    opt: &mut AdamW,
    rng: &mut Rng,
    cfg: StepCfg,
    rec: Option<RecordHook<'_>>,
) -> Result<StepResult, Err> {
    let StepCfg {
        t,
        prof_on,
        bd_on,
        mask_mode,
        fused_pool,
        capture,
    } = cfg;
    let mut prof = Prof::new(prof_on);
    let t_start = Instant::now();

    prof.start();
    let form = if fused_pool == FusedPool::Public {
        MaskForm::Valid
    } else {
        MaskForm::Add
    };
    let batch = make_batch(rng, t, form)?;
    let pad = match mask_mode {
        MaskMode::Fill => Some(pad_mask(batch.add_mask()?)?),
        MaskMode::Add => None,
    };
    prof.end("data_prep", None);

    prof.start();
    let tape = mk_tape()?;
    prof.end("tape_create", None);

    prof.start();
    let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var(p)).collect();
    let mask = batch.mask.as_ref().map(|m| tape.var_no_grad(m));
    prof.end("leaf_upload", leaves.last());

    let emb = leaves[0].embedding(&batch.ids, Some(0))?;
    let x = emb.transpose(1, 2)?;
    prof.end("fwd_embedding", Some(&x));

    let mut pooled = Vec::new();
    for (i, k) in KERNELS.iter().enumerate() {
        if fused_pool != FusedPool::Off {
            if pad.is_some() {
                return Err("融合 Op は加算マスク専用".into());
            }
            let (w, b) = (&leaves[1 + 2 * i], Some(&leaves[2 + 2 * i]));
            let mx = match (fused_pool, &mask) {
                (FusedPool::Public, _) => {
                    x.conv1d_relu_masked_max(w, b, k / 2, batch.valid.as_ref())?
                }
                (_, Some(m)) => {
                    fandhe_ai_autodiff::conv_pool_fused::__conv1d_relu_add_max(&x, w, b, m, k / 2)?
                }
                _ => return Err("加算マスクがない".into()),
            };
            prof.end("fwd_conv_relu_mask_max_fused", Some(&mx));
            pooled.push(mx);
            continue;
        }
        let c = x.conv1d(&leaves[1 + 2 * i], Some(&leaves[2 + 2 * i]), 1, k / 2, 1, 1)?;
        prof.end(conv_name(i), Some(&c));
        let r = c.relu();
        let arg = match (&pad, &mask) {
            (Some(p), _) => MaskArg::Fill(p),
            (None, Some(m)) => MaskArg::Add(m),
            _ => return Err("加算マスクがない".into()),
        };
        let mx = mask_max(&r, arg)?;
        prof.end("fwd_relu_mask_max", Some(&mx));
        pooled.push(mx);
    }
    let feat = Var::cat(&pooled, 1)?;
    prof.end("fwd_cat", Some(&feat));
    let feat = feat.dropout(DROPOUT, true)?;
    prof.end("fwd_dropout", Some(&feat));
    let logits = feat.matmul(&leaves[7])?.add(&leaves[8])?;
    prof.end("fwd_linear", Some(&logits));
    let loss = logits.cross_entropy_loss(&batch.targets, 1, Reduction::Mean)?;
    prof.end("fwd_loss", Some(&loss));

    let (grads, bd_part) = if bd_on {
        let _ = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let m0 =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot();
        let guard = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_scope();
        let tb = Instant::now();
        let grads = tape.backward(&loss)?;
        let backward_us = tb.elapsed().as_secs_f64() * 1e6;
        drop(guard);
        let snap = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let metal =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot()
                .delta_since(&m0);
        let part = BdStep {
            snap,
            backward_us,
            teardown_us: 0.0,
            #[cfg(target_os = "macos")]
            metal,
        };
        (grads, Some(part))
    } else {
        (tape.backward(&loss)?, None)
    };
    prof.end("backward", None);

    let mut g: Vec<Tensor<f32>> = Vec::with_capacity(leaves.len());
    for l in &leaves {
        g.push(grads.get(l)?.ok_or("勾配が None")?.clone());
    }
    prof.end("grad_readout", None);

    let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> = params.iter().zip(g.iter()).collect();
    let updated = opt.step(&pairs)?;
    prof.end("adamw_update", None);

    let t_td = Instant::now();
    drop(grads);
    let mut teardown_us = t_td.elapsed().as_secs_f64() * 1e6;
    let loss_value = loss.to_tensor().get(&[]).ok_or("loss がスカラーでない")?;
    // 記録は Tape が生きている間に行う。かかった時間は step_us から除く。
    let mut rec_us = 0.0;
    let record = match rec {
        Some(h) => {
            if fused_pool != FusedPool::Public || mask_mode != MaskMode::Add {
                return Err("再生の記録は --fused-pool public かつ --mask-mode add 専用".into());
            }
            let t_rec = Instant::now();
            let mut post = updated.clone();
            zero_row0(&mut post[0])?;
            let refs: Vec<&Var<'_>> = leaves.iter().collect();
            let out = h.tr.try_record(
                h.ops,
                __RecordArgs {
                    params: &refs,
                    loss: &loss,
                    dropout_p: Some(DROPOUT),
                    eager_loss: loss_value,
                    eager_grads: &g,
                    post_params: &post,
                    opt,
                    input: __ReplayStepInput {
                        ids: &batch.ids,
                        masks: __ReplayMasks::Valid(batch.valid.as_ref()),
                        targets: &batch.targets,
                        lr: LR,
                        weight_decay: WD,
                    },
                    zero_rows: &[(0, 0..1)],
                },
            )?;
            rec_us = t_rec.elapsed().as_secs_f64() * 1e6;
            Some(out)
        }
        None => None,
    };
    drop((loss, logits, feat, pooled, x, emb, mask, leaves));
    let t_td = Instant::now();
    drop(tape);
    teardown_us += t_td.elapsed().as_secs_f64() * 1e6;
    let step_us = t_start.elapsed().as_secs_f64() * 1e6 - rec_us;
    let (grads_cap, updated_cap) = if capture {
        (Some(g.clone()), Some(updated.clone()))
    } else {
        (None, None)
    };

    // 計時の外: 次 step のための更新反映と padding 行のゼロ戻し（compat 側の同等処理）。
    prof.start();
    *params = updated;
    zero_row0(&mut params[0])?;
    prof.end("pad_zero", None);

    Ok(StepResult {
        step_us,
        loss: loss_value,
        sections: prof.acc,
        bd: bd_part.map(|mut b| {
            b.teardown_us = teardown_us;
            b
        }),
        grads: grads_cap,
        updated_raw: updated_cap,
        record,
        rec_us,
    })
}

fn conv_name(i: usize) -> &'static str {
    ["fwd_conv1d_k3", "fwd_conv1d_k5", "fwd_conv1d_k7"][i]
}

fn zero_row0(emb: &mut Tensor<f32>) -> Result<(), Err> {
    let mut v = emb.as_slice().ok_or("emb が非 contiguous")?.to_vec();
    v[..EMB].iter_mut().for_each(|x| *x = 0.0);
    *emb = Tensor::from_slice(&v, &[VOCAB, EMB])?;
    Ok(())
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

struct Args {
    device: String,
    layer: String,
    seq_len: usize,
    steps: usize,
    warmup: usize,
    out: String,
    mask_mode: MaskMode,
    fused_pool: FusedPool,
    verify_fused: Option<usize>,
    verify_expect: Option<Expect>,
    channels: usize,
    replay: bool,
    verify_replay: Option<usize>,
    /// 明示されたときだけ `Some`（`--replay on` が必要）。
    replay_lowering: Option<__ReplayLowering>,
    /// `--replay-encode legacy`（削減なし）。
    replay_encode_legacy: bool,
    /// `--replay-nonfinite` の明示（`true` は gpu・`false` は host）。未指定は `None`（Metal は gpu・ほかは host）。
    replay_nonfinite: Option<bool>,
    /// `--replay-prefetch`（次 step の準備の前倒し）。
    replay_prefetch: Prefetch,
    /// `--replay-wait spin`（待ちを status の spin で行う）。
    replay_wait_spin: bool,
}

/// 次 step の準備の前倒しの仕方。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Prefetch {
    Off,
    /// `step_with_lookahead`（次の入力を渡す）。
    L1,
    /// `step_submit` → 先読み・次のバッチと seed の準備 → `step_finish`。
    L2,
}

impl Prefetch {
    fn parse(v: &str) -> Result<Self, Err> {
        Ok(match v {
            "off" => Self::Off,
            "l1" => Self::L1,
            "l2" => Self::L2,
            _ => return Err(format!("未知の --replay-prefetch {v}（off|l1|l2）").into()),
        })
    }
}

impl Args {
    /// 未指定は A。診断入口の自動選択とは別に据え置き、過去の計測 driver（フラグ無し＝A）を再現できるようにする。
    fn lowering(&self) -> __ReplayLowering {
        self.replay_lowering.unwrap_or(__ReplayLowering::A)
    }
}

fn parse_args() -> Result<Args, Err> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from(mut it: impl Iterator<Item = String>) -> Result<Args, Err> {
    let mut a = Args {
        device: "cpu".into(),
        layer: "0".into(),
        seq_len: 128,
        steps: 70,
        warmup: 10,
        out: String::new(),
        mask_mode: MaskMode::Add,
        fused_pool: FusedPool::Off,
        verify_fused: None,
        verify_expect: None,
        channels: DEFAULT_CH,
        replay: false,
        verify_replay: None,
        replay_lowering: None,
        replay_encode_legacy: false,
        replay_nonfinite: None,
        replay_prefetch: Prefetch::Off,
        replay_wait_spin: false,
    };
    let mut replay_encode_given = false;
    let mut replay_nonfinite_given = false;
    let mut replay_prefetch_given = false;
    let mut replay_wait_given = false;
    while let Some(k) = it.next() {
        let v = it.next().ok_or("引数の値がない")?;
        match k.as_str() {
            "--device" => a.device = v,
            "--layer" => a.layer = v,
            "--seq-len" => a.seq_len = v.parse()?,
            "--steps" => a.steps = v.parse()?,
            "--warmup" => a.warmup = v.parse()?,
            "--out" => a.out = v,
            "--mask-mode" => a.mask_mode = MaskMode::parse(&v)?,
            "--fused-pool" => a.fused_pool = FusedPool::parse(&v)?,
            "--verify-expect" => a.verify_expect = Some(Expect::parse(&v)?),
            "--channels" => {
                a.channels = v.parse()?;
                if a.channels == 0 {
                    return Err("--channels は 1 以上".into());
                }
            }
            "--replay" => {
                a.replay = match v.as_str() {
                    "off" => false,
                    "on" => true,
                    _ => return Err(format!("未知の --replay {v}（off|on）").into()),
                }
            }
            "--replay-lowering" => {
                a.replay_lowering = Some(match v.as_str() {
                    "a" => __ReplayLowering::A,
                    "b" => __ReplayLowering::B,
                    _ => return Err(format!("未知の --replay-lowering {v}（a|b）").into()),
                })
            }
            "--replay-encode" => {
                replay_encode_given = true;
                a.replay_encode_legacy = match v.as_str() {
                    "lean" => false,
                    "legacy" => true,
                    _ => return Err(format!("未知の --replay-encode {v}（lean|legacy）").into()),
                }
            }
            "--replay-nonfinite" => {
                replay_nonfinite_given = true;
                a.replay_nonfinite = Some(match v.as_str() {
                    "host" => false,
                    "gpu" => true,
                    _ => return Err(format!("未知の --replay-nonfinite {v}（host|gpu）").into()),
                })
            }
            "--replay-prefetch" => {
                replay_prefetch_given = true;
                a.replay_prefetch = Prefetch::parse(&v)?;
            }
            "--replay-wait" => {
                replay_wait_given = true;
                a.replay_wait_spin = match v.as_str() {
                    "wait" => false,
                    "spin" => true,
                    _ => return Err(format!("未知の --replay-wait {v}（wait|spin）").into()),
                }
            }
            "--verify-replay" => {
                let n: usize = v.parse()?;
                if n < 2 {
                    return Err(
                        "--verify-replay は 2 以上（1 step 目は記録のため再生が 0 回になる）"
                            .into(),
                    );
                }
                a.verify_replay = Some(n);
            }
            "--verify-fused" => {
                let n: usize = v.parse()?;
                if n == 0 {
                    return Err("--verify-fused は 1 以上".into());
                }
                a.verify_fused = Some(n);
            }
            _ => return Err(format!("未知の引数 {k}").into()),
        }
    }
    if a.out.is_empty() {
        return Err("--out が必要".into());
    }
    if a.mask_mode == MaskMode::Fill && (a.fused_pool != FusedPool::Off || a.verify_fused.is_some())
    {
        return Err("融合 Op は --mask-mode add 専用".into());
    }
    if a.fused_pool != FusedPool::Off && a.layer == "b" {
        return Err("--fused-pool on|public は --layer b と併用できない".into());
    }
    if a.verify_expect.is_some() && a.verify_fused.is_none() {
        return Err("--verify-expect は --verify-fused と併用する".into());
    }
    if a.verify_fused.is_some() && a.layer != "0" {
        return Err("--verify-fused は --layer 0 専用".into());
    }
    if a.verify_replay.is_some() && !a.replay {
        return Err("--verify-replay は --replay on と併用する".into());
    }
    if a.replay_lowering.is_some() && !a.replay {
        return Err("--replay-lowering は --replay on と併用する".into());
    }
    if replay_encode_given && !a.replay {
        return Err("--replay-encode は --replay on と併用する".into());
    }
    if replay_nonfinite_given && !a.replay {
        return Err("--replay-nonfinite は --replay on と併用する".into());
    }
    if replay_prefetch_given && !a.replay {
        return Err("--replay-prefetch は --replay on と併用する".into());
    }
    if replay_wait_given && !a.replay {
        return Err("--replay-wait は --replay on と併用する".into());
    }
    if a.replay_wait_spin && a.device != "metal" {
        return Err(
            "--replay-wait spin は --device metal 専用（spin の待ちは Metal だけが実装する）"
                .into(),
        );
    }
    if a.replay_prefetch != Prefetch::Off && a.verify_replay.is_some_and(|n| n < 3) {
        return Err(
            "--replay-prefetch off 以外と併用する --verify-replay は 3 以上（2 では置き場が一度も使われず不合格になる）"
                .into(),
        );
    }
    if a.replay_nonfinite == Some(true) && a.device != "metal" {
        return Err(
            "--replay-nonfinite gpu は --device metal 専用（部品は Metal だけが実装する）".into(),
        );
    }
    if a.replay {
        if a.fused_pool != FusedPool::Public || a.mask_mode != MaskMode::Add {
            return Err("--replay on は --fused-pool public かつ --mask-mode add 専用".into());
        }
        if a.layer != "0" {
            return Err("--replay on は --layer 0 専用".into());
        }
        if a.device != "cpu" && a.device != "metal" {
            return Err("--replay on は --device cpu|metal 専用".into());
        }
        if a.verify_fused.is_some() {
            return Err("--replay on は --verify-fused と併用できない".into());
        }
    }
    Ok(a)
}

fn make_tape_fn(device: &str) -> Result<Box<dyn Fn() -> Result<Tape, Err>>, Err> {
    match device {
        "cpu" => Ok(Box::new(|| Ok(fandhe_ai::tape()))),
        #[cfg(target_os = "macos")]
        "metal" => {
            fandhe_ai::tape_for(Device::Metal)?;
            Ok(Box::new(|| Ok(fandhe_ai::tape_for(Device::Metal)?)))
        }
        "cuda" => {
            fandhe_ai::tape_for(Device::Cuda(0))?;
            Ok(Box::new(|| Ok(fandhe_ai::tape_for(Device::Cuda(0))?)))
        }
        other => Err(format!("このビルドで使えない device: {other}").into()),
    }
}

/// 再生用の backend ops。Tape の ops とは別インスタンスで、同じ device を指す。
fn make_replay_ops(device: &str) -> Result<Box<dyn BackendOps>, Err> {
    match device {
        "cpu" => Ok(Box::new(fandhe_ai_backend_cpu::CpuBackendOps::new())),
        #[cfg(target_os = "macos")]
        "metal" => Ok(Box::new(fandhe_ai_backend_metal::MetalBackendOps::new())),
        other => Err(format!("--replay on で使えない device: {other}").into()),
    }
}

/// op 単体（層 B）の順伝播と逆伝播を別々に `reps` 回測り、中央値（マイクロ秒）を返す。
fn bench_op<F>(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    reps: usize,
    build: F,
) -> Result<(f64, f64), Err>
where
    F: for<'t> Fn(&'t Tape) -> Result<(Vec<Var<'t>>, Var<'t>), Err>,
{
    let (mut fw, mut bw) = (Vec::new(), Vec::new());
    for i in 0..reps + 3 {
        let tape = mk_tape()?;
        // 順伝播は eager のため build 内で実行される。葉の登録を含めて計り、出力を読み出して確定する。
        let t0 = Instant::now();
        let (leaves, out) = build(&tape)?;
        let _ = out.to_tensor();
        let f = t0.elapsed().as_secs_f64() * 1e6;
        let loss = out.sum(None)?;
        let t1 = Instant::now();
        let grads = tape.backward(&loss)?;
        for l in &leaves {
            let _ = grads.get(l)?.map(|g| g.numel());
        }
        let b = t1.elapsed().as_secs_f64() * 1e6;
        if i >= 3 {
            fw.push(f);
            bw.push(b);
        }
    }
    fw.sort_by(|a, b| a.total_cmp(b));
    bw.sort_by(|a, b| a.total_cmp(b));
    Ok((pct(&fw, 0.5), pct(&bw, 0.5)))
}

fn layer_b(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    t: usize,
    w: &mut dyn Write,
    device: &str,
    mode: MaskMode,
    ch: usize,
) -> Result<(), Err> {
    let mut rng = Rng(7);
    let chj = channels_json(ch);
    let reps = 30;
    let mut emit = |name: &str, r: (f64, f64)| -> Result<(), Err> {
        writeln!(
            w,
            "{{\"kind\":\"op\",\"device\":\"{device}\",\"seq_len\":{t},\"op\":\"{name}\",\"fwd_us\":{:.1},\"bwd_us\":{:.1},\"mask_mode\":\"{}\",\"fused_pool\":\"off\"{chj}}}",
            r.0,
            r.1,
            mode.as_str()
        )?;
        Ok(())
    };
    let ids = make_batch(&mut rng, t, MaskForm::Add)?.ids;
    let emb_w = uniform(&mut rng, &[VOCAB, EMB], 0.1)?;
    emit(
        "embedding",
        bench_op(mk_tape, reps, |tp| {
            let w = tp.var(&emb_w);
            let o = w.embedding(&ids, Some(0))?;
            Ok((vec![w], o))
        })?,
    )?;
    let x = uniform(&mut rng, &[BATCH, EMB, t], 1.0)?;
    for k in KERNELS {
        let cw = uniform(&mut rng, &[ch, EMB, k], 0.1)?;
        let cb = uniform(&mut rng, &[ch], 0.1)?;
        let name = format!("conv1d_k{k}");
        emit(
            &name,
            bench_op(mk_tape, reps, |tp| {
                let (xv, wv, bv) = (tp.var(&x), tp.var(&cw), tp.var(&cb));
                let o = xv.conv1d(&wv, Some(&bv), 1, k / 2, 1, 1)?;
                Ok((vec![xv, wv, bv], o))
            })?,
        )?;
    }
    let c = uniform(&mut rng, &[BATCH, ch, t], 1.0)?;
    let mk = make_batch(&mut rng, t, MaskForm::Add)?
        .mask
        .ok_or("加算マスクがない")?;
    let pad = match mode {
        MaskMode::Fill => Some(pad_mask(&mk)?),
        MaskMode::Add => None,
    };
    emit(
        "relu_mask_max",
        bench_op(mk_tape, reps, |tp| {
            let cv = tp.var(&c);
            let o = match &pad {
                Some(p) => mask_max(&cv.relu(), MaskArg::Fill(p))?,
                None => {
                    let mv = tp.var_no_grad(&mk);
                    mask_max(&cv.relu(), MaskArg::Add(&mv))?
                }
            };
            Ok((vec![cv], o))
        })?,
    )?;
    let p = uniform(&mut rng, &[BATCH, ch], 1.0)?;
    emit(
        "cat3",
        bench_op(mk_tape, reps, |tp| {
            let (a, b, c) = (tp.var(&p), tp.var(&p), tp.var(&p));
            let o = Var::cat(&[a, b, c], 1)?;
            Ok((vec![a, b, c], o))
        })?,
    )?;
    let f = uniform(&mut rng, &[BATCH, ch * 3], 1.0)?;
    let fw = uniform(&mut rng, &[ch * 3, CLASSES], 0.1)?;
    let fb = uniform(&mut rng, &[CLASSES], 0.1)?;
    emit(
        "linear",
        bench_op(mk_tape, reps, |tp| {
            let (fv, wv, bv) = (tp.var(&f), tp.var(&fw), tp.var(&fb));
            let o = fv.matmul(&wv)?.add(&bv)?;
            Ok((vec![fv, wv, bv], o))
        })?,
    )?;
    Ok(())
}

/// 既定以外のチャネル数だけ出力へ載せる（先頭にカンマ）。
fn channels_json(ch: usize) -> String {
    if ch == DEFAULT_CH {
        String::new()
    } else {
        format!(",\"channels\":{ch}")
    }
}

fn make_opt() -> Result<AdamW, Err> {
    Ok(AdamW::new(AdamWConfig {
        lr: LR,
        weight_decay: WD,
        ..AdamWConfig::default()
    })?)
}

fn map_json(m: &BTreeMap<&'static str, u64>) -> String {
    let parts: Vec<String> = m.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    format!("{{{}}}", parts.join(","))
}

/// 融合入口の診断カウンタの累計。
#[derive(Default)]
struct FusedAgg {
    total: ConvPoolFusedStats,
    fwd_min: Option<u64>,
    fwd_max: u64,
}
impl FusedAgg {
    fn add(&mut self, s: &ConvPoolFusedStats) {
        self.fwd_min = Some(self.fwd_min.map_or(s.fwd_fused, |m| m.min(s.fwd_fused)));
        self.fwd_max = self.fwd_max.max(s.fwd_fused);
        self.total.fwd_fused += s.fwd_fused;
        self.total.bwd_sparse_backend += s.bwd_sparse_backend;
        self.total.bwd_sparse_ref += s.bwd_sparse_ref;
        for (k, v) in &s.fwd_eager {
            *self.total.fwd_eager.entry(k).or_insert(0) += v;
        }
        for (k, v) in &s.bwd_dense {
            *self.total.bwd_dense.entry(k).or_insert(0) += v;
        }
    }
    /// `step` 行へ足すキー（先頭にカンマ）。
    fn json(&self, fused_pool: FusedPool) -> String {
        let t = &self.total;
        format!(
            ",\"fused_pool\":\"{}\",\"fused_fwd_total\":{},\"fused_fwd_per_step_min\":{},\"fused_fwd_per_step_max\":{},\"fused_fwd_eager_total\":{},\"fused_fwd_eager\":{},\"fused_bwd_sparse_backend\":{},\"fused_bwd_sparse_ref\":{},\"fused_bwd_dense\":{}",
            fused_pool.as_str(),
            t.fwd_fused,
            self.fwd_min.unwrap_or(0),
            self.fwd_max,
            t.fwd_eager.values().sum::<u64>(),
            map_json(&t.fwd_eager),
            t.bwd_sparse_backend,
            t.bwd_sparse_ref,
            map_json(&t.bwd_dense),
        )
    }
}

/// 2 つのテンソルの `to_bits` 照合結果。
#[derive(Debug, Default, PartialEq)]
struct BitsDiff {
    shape_ok: bool,
    mismatched: usize,
    max_abs: f64,
    max_ulp: u64,
}

fn ulp_ord(bits: u32) -> i64 {
    let i = bits as i32 as i64;
    if i < 0 { i64::from(i32::MIN) - i } else { i }
}

/// bit 単位で比べる。形が違えば全要素不一致として数える。
fn bits_diff(a: &Tensor<f32>, b: &Tensor<f32>) -> Result<BitsDiff, Err> {
    let (xa, xb) = (
        a.as_slice().ok_or("非 contiguous")?,
        b.as_slice().ok_or("非 contiguous")?,
    );
    if a.shape() != b.shape() {
        return Ok(BitsDiff {
            shape_ok: false,
            mismatched: xa.len().max(xb.len()),
            max_abs: f64::INFINITY,
            max_ulp: u64::MAX,
        });
    }
    let mut d = BitsDiff {
        shape_ok: true,
        ..BitsDiff::default()
    };
    for (x, y) in xa.iter().zip(xb) {
        if x.to_bits() == y.to_bits() {
            continue;
        }
        d.mismatched += 1;
        let abs = (f64::from(*x) - f64::from(*y)).abs();
        d.max_abs = d
            .max_abs
            .max(if abs.is_nan() { f64::INFINITY } else { abs });
        d.max_ulp = d
            .max_ulp
            .max((ulp_ord(x.to_bits()) - ulp_ord(y.to_bits())).unsigned_abs());
    }
    Ok(d)
}

const VERIFY_SEED_BASE: u64 = 1234;

/// eager との照合で、融合経路 1 つぶんの 1 step の結果。
struct Cand {
    loss_equal: bool,
    grad_mismatch: Vec<usize>,
    param_mismatch: Vec<usize>,
    max_abs: f64,
    max_ulp: u64,
    stats: ConvPoolFusedStats,
    loss_finite: bool,
}
impl Cand {
    fn mismatches(&self) -> usize {
        usize::from(!self.loss_equal)
            + self.grad_mismatch.iter().sum::<usize>()
            + self.param_mismatch.iter().sum::<usize>()
    }
}

/// verify の 1 step ぶん。`on` は内部の融合入口、`public` は `--fused-pool public` のときだけ。
struct VerifyStep {
    on: Cand,
    public: Option<Cand>,
    /// eager 側が融合入口を通らなかった（診断カウンタが 0）。
    plain_clean: bool,
}
impl VerifyStep {
    fn cands(&self) -> impl Iterator<Item = &Cand> {
        std::iter::once(&self.on).chain(self.public.as_ref())
    }
    fn mismatches(&self) -> usize {
        self.cands().map(Cand::mismatches).sum()
    }
    /// すべての経路が期待どおり（融合する形は発火 3・戻り 0、しない形は発火 0・戻り 3）。
    fn fired_all(&self, expect: Expect) -> bool {
        self.plain_clean && self.cands().all(|c| expect.holds(&c.stats))
    }
    fn max_abs(&self) -> f64 {
        self.cands().fold(0.0, |m, c| f64::max(m, c.max_abs))
    }
    fn max_ulp(&self) -> u64 {
        self.cands().map(|c| c.max_ulp).max().unwrap_or(0)
    }
    fn finite(&self) -> bool {
        self.cands().all(|c| c.loss_finite)
    }
}

struct VerifyReport {
    steps: Vec<VerifyStep>,
    expect: Expect,
    /// 集計で「融合入口」として数える経路。
    public: bool,
}
impl VerifyReport {
    fn bits_equal(&self) -> bool {
        self.steps.iter().all(|s| s.mismatches() == 0)
    }
    fn k3_ok(&self) -> bool {
        self.steps.iter().all(|s| s.fired_all(self.expect))
    }
    fn agg(&self) -> FusedAgg {
        let mut a = FusedAgg::default();
        for s in &self.steps {
            let c = if self.public {
                s.public.as_ref().unwrap_or(&s.on)
            } else {
                &s.on
            };
            a.add(&c.stats);
        }
        a
    }
}

fn usize_arr(v: &[usize]) -> String {
    let p: Vec<String> = v.iter().map(ToString::to_string).collect();
    format!("[{}]", p.join(","))
}

fn compare_sets(a: &[Tensor<f32>], b: &[Tensor<f32>]) -> Result<(Vec<usize>, f64, u64), Err> {
    if a.len() != b.len() {
        return Err("テンソル数が違う".into());
    }
    let (mut mm, mut abs, mut ulp) = (Vec::new(), 0f64, 0u64);
    for (x, y) in a.iter().zip(b) {
        let d = bits_diff(x, y)?;
        mm.push(d.mismatched);
        abs = abs.max(d.max_abs);
        ulp = ulp.max(d.max_ulp);
    }
    Ok((mm, abs, ulp))
}

/// 照合の入力（各 step の起点）。
struct VerifyCtx<'a> {
    mk_tape: &'a dyn Fn() -> Result<Tape, Err>,
    t: usize,
    seed: u64,
}

/// 起点の状態を複製して融合経路 `fp` を 1 step 回し、診断カウンタを添えて返す。
fn run_cand_step(
    ctx: &VerifyCtx<'_>,
    fp: FusedPool,
    params: &[Tensor<f32>],
    opt: &AdamW,
    rng: &Rng,
) -> Result<(StepResult, Vec<Tensor<f32>>, ConvPoolFusedStats), Err> {
    let (mut rng, mut params) = (rng.clone(), params.to_vec());
    let mut shadow = make_opt()?;
    if opt.step_count() > 0 {
        shadow.load_state_dict(opt.state_dict()?)?;
    }
    let _ = __conv_pool_fused_stats_take();
    fandhe_ai::manual_seed(ctx.seed);
    let r = train_step(
        ctx.mk_tape,
        &mut params,
        &mut shadow,
        &mut rng,
        verify_cfg(ctx.t, fp),
        None,
    )?;
    Ok((r, params, __conv_pool_fused_stats_take()))
}

fn verify_cfg(t: usize, fused_pool: FusedPool) -> StepCfg {
    StepCfg {
        t,
        prof_on: false,
        bd_on: false,
        mask_mode: MaskMode::Add,
        fused_pool,
        capture: true,
    }
}

/// 融合経路の結果 `rf`・更新後 `params_f` を eager 側 `re`・`params` と照合する。
fn make_cand(
    rf: &StepResult,
    params_f: &[Tensor<f32>],
    stats: ConvPoolFusedStats,
    re: &StepResult,
    params: &[Tensor<f32>],
) -> Result<Cand, Err> {
    let (grad_mm, a1, u1) = compare_sets(
        rf.grads.as_deref().ok_or("grads なし")?,
        re.grads.as_deref().ok_or("grads なし")?,
    )?;
    let (upd_mm, a2, u2) = compare_sets(
        rf.updated_raw.as_deref().ok_or("updated なし")?,
        re.updated_raw.as_deref().ok_or("updated なし")?,
    )?;
    let (par_mm, a3, u3) = compare_sets(params_f, params)?;
    Ok(Cand {
        loss_equal: rf.loss.to_bits() == re.loss.to_bits(),
        grad_mismatch: grad_mm,
        param_mismatch: upd_mm.iter().zip(&par_mm).map(|(a, b)| a + b).collect(),
        max_abs: a1.max(a2).max(a3),
        max_ulp: u1.max(u2).max(u3),
        stats,
        loss_finite: rf.loss.is_finite() && re.loss.is_finite(),
    })
}

/// 経路ごとの JSON キー（先頭にカンマ）。`pre` は鍵の接頭辞。
fn cand_json(pre: &str, c: &Cand, loss_fused: f32, loss_eager: f32) -> String {
    format!(
        ",\"{pre}loss_bits_equal\":{},\"{pre}loss_fused_bits\":\"{:08x}\",\"{pre}loss_eager_bits\":\"{:08x}\",\"{pre}grad_mismatch\":{},\"{pre}param_mismatch\":{},\"{pre}max_abs_diff\":{},\"{pre}max_ulp_diff\":{},\"{pre}fwd_fused\":{},\"{pre}fwd_eager\":{},\"{pre}bwd_sparse_backend\":{},\"{pre}bwd_sparse_ref\":{},\"{pre}bwd_dense\":{}",
        c.loss_equal,
        loss_fused.to_bits(),
        loss_eager.to_bits(),
        usize_arr(&c.grad_mismatch),
        usize_arr(&c.param_mismatch),
        json_f64(c.max_abs),
        c.max_ulp,
        c.stats.fwd_fused,
        map_json(&c.stats.fwd_eager),
        c.stats.bwd_sparse_backend,
        c.stats.bwd_sparse_ref,
        map_json(&c.stats.bwd_dense),
    )
}

/// 各 step で融合と eager を同じ状態・シードで回して `to_bits` で照合し、JSONL を書く。
/// 軌跡は eager 側で進める。`public` のときは内部入口と公開メソッドの両方を eager と照合する。
fn run_verify_core(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    n: usize,
    t: usize,
    device: &str,
    opts: VerifyOpts,
    w: &mut dyn Write,
) -> Result<VerifyReport, Err> {
    let VerifyOpts {
        public,
        expect,
        channels,
    } = opts;
    let mut params = init_params(42, channels)?;
    zero_row0(&mut params[0])?;
    let mut opt = make_opt()?;
    let mut rng = Rng(99);
    let head = format!(
        "\"device\":\"{device}\",\"seq_len\":{t},\"mask_mode\":\"add\",\"mode\":\"verify\"{}",
        channels_json(channels)
    );
    let expect_json = if expect == Expect::Fused {
        String::new()
    } else {
        ",\"expect\":\"fallback\"".to_string()
    };
    let mut steps = Vec::with_capacity(n);
    for s in 0..n {
        let seed = VERIFY_SEED_BASE + s as u64;
        let ctx = VerifyCtx { mk_tape, t, seed };
        let (r_on, p_on, st_on) = run_cand_step(&ctx, FusedPool::On, &params, &opt, &rng)?;
        let pub_run = if public {
            Some(run_cand_step(&ctx, FusedPool::Public, &params, &opt, &rng)?)
        } else {
            None
        };
        let _ = __conv_pool_fused_stats_take();
        fandhe_ai::manual_seed(seed);
        let re = train_step(
            mk_tape,
            &mut params,
            &mut opt,
            &mut rng,
            verify_cfg(t, FusedPool::Off),
            None,
        )?;
        let plain_clean = __conv_pool_fused_stats_take() == ConvPoolFusedStats::default();

        let on = make_cand(&r_on, &p_on, st_on, &re, &params)?;
        let mut line = cand_json("", &on, r_on.loss, re.loss);
        let public_cand = match pub_run {
            Some((r, p, st)) => {
                let c = make_cand(&r, &p, st, &re, &params)?;
                line.push_str(&cand_json("public_", &c, r.loss, re.loss));
                Some(c)
            }
            None => None,
        };
        let st = VerifyStep {
            on,
            public: public_cand,
            plain_clean,
        };
        writeln!(
            w,
            "{{\"kind\":\"verify_fused_step\",{head},\"step\":{s},\"seed\":{seed}{line}}}"
        )?;
        steps.push(st);
    }
    let rep = VerifyReport {
        steps,
        expect,
        public,
    };
    let agg = rep.agg();
    let sum = |f: fn(&Cand) -> usize| {
        rep.steps
            .iter()
            .flat_map(VerifyStep::cands)
            .map(f)
            .sum::<usize>()
    };
    let (bits_equal, k3_ok) = (rep.bits_equal(), rep.k3_ok());
    let fp = if public {
        FusedPool::Public
    } else {
        FusedPool::On
    };
    writeln!(
        w,
        "{{\"kind\":\"verify_fused\",{head},\"steps\":{n},\"mismatch_steps\":{},\"loss_mismatch_steps\":{},\"grad_mismatch_elems\":{},\"param_mismatch_elems\":{},\"max_abs_diff\":{},\"max_ulp_diff\":{},\"bits_equal\":{bits_equal},\"k3_ok\":{k3_ok},\"all_finite\":{},\"pass\":{}{}{expect_json}}}",
        rep.steps.iter().filter(|s| s.mismatches() > 0).count(),
        rep.steps
            .iter()
            .filter(|s| s.cands().any(|c| !c.loss_equal))
            .count(),
        sum(|c| c.grad_mismatch.iter().sum()),
        sum(|c| c.param_mismatch.iter().sum()),
        json_f64(rep.steps.iter().fold(0.0, |m, s| f64::max(m, s.max_abs()))),
        rep.steps.iter().map(VerifyStep::max_ulp).max().unwrap_or(0),
        rep.steps.iter().all(VerifyStep::finite),
        bits_equal && k3_ok,
        agg.json(fp),
    )?;
    w.flush()?;
    Ok(rep)
}

/// `run_verify_core` の指定。
#[derive(Clone, Copy)]
struct VerifyOpts {
    /// 公開メソッドの経路も照合する。
    public: bool,
    expect: Expect,
    channels: usize,
}

fn json_f64(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".into()
    }
}

fn run_verify(args: &Args, n: usize, mk_tape: &dyn Fn() -> Result<Tape, Err>) -> Result<(), Err> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args.out)?);
    let opts = VerifyOpts {
        public: args.fused_pool == FusedPool::Public,
        expect: args.verify_expect.unwrap_or(Expect::Fused),
        channels: args.channels,
    };
    let rep = run_verify_core(mk_tape, n, args.seq_len, &args.device, opts, &mut out)?;
    drop(out);
    if !rep.bits_equal() {
        let n_mm: usize = rep.steps.iter().map(VerifyStep::mismatches).sum();
        return Err(format!("to_bits 不一致 {n_mm} 件").into());
    }
    if !rep.k3_ok() {
        let t = rep.agg().total;
        return Err(format!(
            "期待（{}）に届かない（融合 {} 回・戻り {}・通常の合成が融合入口を通った step あり: {}）",
            if opts.expect == Expect::Fused {
                "発火 3 回/step・戻り 0"
            } else {
                "発火 0・戻り 3 回/step"
            },
            t.fwd_fused,
            map_json(&t.fwd_eager),
            rep.steps.iter().any(|s| !s.plain_clean)
        )
        .into());
    }
    Ok(())
}

/// 計画数の上限は 4。下ろし方は常に明示する（`new` の既定には頼らない）。
/// 前倒しの切り替えは、この trainer を作る時点の値で決まる。
fn new_trainer(lowering: __ReplayLowering, prefetch: Prefetch) -> Result<__ReplayTrainer, Err> {
    fandhe_ai_autodiff::__set_replay_prefetch(prefetch != Prefetch::Off);
    Ok(__ReplayTrainer::with_lowering(4, lowering)?)
}

/// 先に作った次 step のバッチ。`rng_before` はこのバッチを作る前の乱数の状態。
struct Lookahead {
    batch: Batch,
    rng_before: Rng,
}

/// 再生の実行状態。`host_stale` は常駐状態が host の params より新しいとき真。
struct ReplayRt {
    tr: __ReplayTrainer,
    ops: Box<dyn BackendOps>,
    host_stale: bool,
    prefetch: Prefetch,
    /// 前の step が先に作った次のバッチ（再生で進んだときだけ持ち越す）。
    carry: Option<Lookahead>,
    /// 前の step の窓で設定済みの dropout seed（`--replay on` の計測ループ専用）。
    pre_seeded: Option<u64>,
}

fn replay_input(b: &Batch) -> __ReplayStepInput<'_> {
    __ReplayStepInput {
        ids: &b.ids,
        masks: __ReplayMasks::Valid(b.valid.as_ref()),
        targets: &b.targets,
        lr: LR,
        weight_decay: WD,
    }
}

/// 前倒しの有無に応じて再生 1 step を呼ぶ。次の step があれば（`next_seed`）そのバッチも先に作って返す。
/// 呼び出し元は、再生で進まなかったとき返された `Lookahead` を捨て、`rng` を `rng_before` へ戻す。
fn replay_call(
    rt: &mut ReplayRt,
    batch: &Batch,
    rng: &mut Rng,
    t: usize,
    next_seed: Option<u64>,
) -> Result<(__ReplayStep, Option<Lookahead>), Err> {
    let mk_next = |rng: &mut Rng| -> Result<Option<Lookahead>, Err> {
        next_seed
            .map(|_| {
                let rng_before = rng.clone();
                Ok(Lookahead {
                    batch: make_batch(rng, t, MaskForm::Valid)?,
                    rng_before,
                })
            })
            .transpose()
    };
    let input = replay_input(batch);
    match rt.prefetch {
        Prefetch::Off => Ok((rt.tr.step(&*rt.ops, &input)?, None)),
        Prefetch::L1 => {
            let next = mk_next(rng)?;
            let ni = next.as_ref().map(|l| replay_input(&l.batch));
            let step = rt.tr.step_with_lookahead(&*rt.ops, &input, ni.as_ref())?;
            Ok((step, next))
        }
        Prefetch::L2 => match rt.tr.step_submit(&*rt.ops, &input)? {
            __ReplaySubmit::Done(step) => Ok((step, None)),
            __ReplaySubmit::InFlight => {
                // GPU の実行中に、次の入力の先読み・次のバッチ・次の seed を用意する。
                // 次の seed を先に設定する（マスクの先読みはこの状態を写す。先読みは RNG を進めない）。
                let next = mk_next(rng)?;
                if let Some(sd) = next_seed {
                    fandhe_ai::manual_seed(sd);
                    rt.pre_seeded = Some(sd);
                }
                if let Some(l) = &next {
                    rt.tr.prefetch(&replay_input(&l.batch))?;
                }
                Ok((rt.tr.step_finish(&*rt.ops)?, next))
            }
        },
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ReplayPath {
    /// 再生で進めた。
    Replayed,
    /// eager で進めて記録した（再生できなかった）。
    Recorded,
}

struct ReplayStepOut {
    step_us: f64,
    loss: f32,
    path: ReplayPath,
    record: Option<__RecordOutcome>,
    waits: usize,
    batches: usize,
}

fn replay_fallback_needs_export(s: &__ReplayStep) -> Option<&'static str> {
    match s {
        __ReplayStep::Unsupported("state_not_imported") | __ReplayStep::Applied { .. } => None,
        __ReplayStep::Unsupported(why) => Some(why),
        __ReplayStep::Diverged => Some("diverged"),
    }
}

/// 再生を 1 step 試み、戻りなら export → eager でやり直して記録する。エラーは eager に倒さない。
/// 戻りのときは `rng` を起点へ戻し、グローバル dropout RNG は `seed` で再設定してから eager を流す
/// （グローバル RNG の状態は読み出せないため、step 別シードで再生試行の消費を打ち消す）。
fn replay_train_step(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    rt: &mut ReplayRt,
    params: &mut Vec<Tensor<f32>>,
    opt: &mut AdamW,
    rng: &mut Rng,
    cfg: StepCfg,
    (seed, next_seed): (u64, Option<u64>),
) -> Result<ReplayStepOut, Err> {
    let t_start = Instant::now();
    let (batch, rng0) = match rt.carry.take() {
        Some(l) => (l.batch, l.rng_before),
        None => {
            let rng0 = rng.clone();
            (make_batch(rng, cfg.t, MaskForm::Valid)?, rng0)
        }
    };
    // 前の step の窓で設定済みなら、呼び出しの前に設定し直さない。
    if rt.pre_seeded.take() != Some(seed) {
        fandhe_ai::manual_seed(seed);
    }
    let (step, next) = replay_call(rt, &batch, rng, cfg.t, next_seed)?;
    if let __ReplayStep::Applied { loss } = step {
        rt.carry = next;
        let c = rt.tr.counters();
        rt.host_stale = true;
        return Ok(ReplayStepOut {
            step_us: t_start.elapsed().as_secs_f64() * 1e6,
            loss,
            path: ReplayPath::Replayed,
            record: None,
            waits: c.waits_last_step,
            batches: c.batches_last_step,
        });
    }
    if replay_fallback_needs_export(&step).is_some() {
        *params = rt.tr.export(&*rt.ops, opt)?;
        rt.host_stale = false;
    }
    rt.pre_seeded = None;
    *rng = rng0;
    fandhe_ai::manual_seed(seed);
    let r = train_step(
        mk_tape,
        params,
        opt,
        rng,
        cfg,
        Some(RecordHook {
            tr: &mut rt.tr,
            ops: &*rt.ops,
        }),
    )?;
    Ok(ReplayStepOut {
        step_us: t_start.elapsed().as_secs_f64() * 1e6 - r.rec_us,
        loss: r.loss,
        path: ReplayPath::Recorded,
        record: r.record,
        waits: 0,
        batches: 0,
    })
}

/// `--replay on` の集計。
#[derive(Default)]
struct ReplayAgg {
    applied: usize,
    eager: usize,
    waits: Option<(usize, usize)>,
    batches: Option<(usize, usize)>,
    records: BTreeMap<String, u64>,
    counters: __ReplayCounters,
    lowering_b: bool,
    encode_legacy: bool,
    prefetch: Option<(Prefetch, __ReplayPrefetchCounters)>,
}

fn widen(r: &mut Option<(usize, usize)>, v: usize) {
    *r = Some(r.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v))));
}

fn rec_key(o: __RecordOutcome) -> String {
    match o {
        __RecordOutcome::Accepted => "accepted".into(),
        __RecordOutcome::Imported => "imported".into(),
        __RecordOutcome::Rejected(w) => format!("rejected_{w}"),
    }
}

impl ReplayAgg {
    fn add_record(&mut self, o: Option<__RecordOutcome>) {
        if let Some(o) = o {
            *self.records.entry(rec_key(o)).or_insert(0) += 1;
        }
    }
    /// 計測区間の step を数える。
    fn add_measured(&mut self, o: &ReplayStepOut) {
        match o.path {
            ReplayPath::Replayed => {
                self.applied += 1;
                widen(&mut self.waits, o.waits);
                widen(&mut self.batches, o.batches);
            }
            ReplayPath::Recorded => self.eager += 1,
        }
    }
}

fn kv_json<K: std::fmt::Display>(it: impl Iterator<Item = (K, u64)>) -> String {
    let p: Vec<String> = it.map(|(k, v)| format!("\"{k}\":{v}")).collect();
    format!("{{{}}}", p.join(","))
}

/// 下ろし方 b のときだけ足すキー（先頭にカンマ）。a は空文字で出力を変えない。
fn lowering_json(l: __ReplayLowering) -> &'static str {
    match l {
        __ReplayLowering::A => "",
        __ReplayLowering::B => ",\"replay_lowering\":\"b\"",
    }
}

/// `--replay-encode legacy` のときだけ足すキー（先頭にカンマ）。lean は空文字で出力を変えない。
fn encode_json(legacy: bool) -> &'static str {
    if legacy {
        ",\"replay_encode\":\"legacy\""
    } else {
        ""
    }
}

/// GPU 検査の計画が使われたときだけ足すキー（先頭にカンマ）。host の計画は空文字で出力を変えない。
fn nonfinite_json(gpu: bool) -> &'static str {
    if gpu {
        ",\"replay_nonfinite\":\"gpu\""
    } else {
        ""
    }
}

/// spin の待ちを使う計画があるときだけ足すキー（先頭にカンマ）。wait は空文字で出力を変えない。
/// `spin` は Metal の spin 待ちの診断カウンタ（spin で待った cb 数・フォールバックした cb 数）。
fn wait_json(spin_plans: usize, spin: Option<(usize, usize)>) -> String {
    if spin_plans == 0 {
        return String::new();
    }
    let mut out = String::from(",\"replay_wait\":\"spin\"");
    if let Some((waits, fallbacks)) = spin {
        out.push_str(&format!(
            ",\"replay_spin_waits\":{waits},\"replay_spin_fallbacks\":{fallbacks}"
        ));
    }
    out
}

/// Metal の spin 待ちの診断カウンタ。Metal 以外・取得できない環境は `None`。
fn spin_counters() -> Option<(usize, usize)> {
    #[cfg(target_os = "macos")]
    {
        let c = fandhe_ai_backend_metal::__diagnostic_spin_counters_snapshot().ok()?;
        Some((c.spin_waits, c.spin_fallbacks))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// `--replay-prefetch` が off 以外のときだけ足すキー（先頭にカンマ）。モードと置き場の使用回数を出す。
fn prefetch_json(p: &Option<(Prefetch, __ReplayPrefetchCounters)>) -> String {
    match p {
        Some((m, c)) if *m != Prefetch::Off => {
            format!(
                ",\"replay_prefetch\":\"{}\",\"replay_prefetch_staged\":{},\"replay_prefetch_hits\":{},\"replay_prefetch_discarded\":{}",
                if *m == Prefetch::L1 { "l1" } else { "l2" },
                c.staged,
                c.hits,
                kv_json(c.discarded.iter().map(|(k, v)| (*k, *v as u64))),
            ) + &prefetch_mask_json(c)
        }
        _ => String::new(),
    }
}

/// 先読みのときに足すキー（先頭にカンマ）。マスクを載せた・使った・捨てた回数。
fn prefetch_mask_json(c: &__ReplayPrefetchCounters) -> String {
    format!(
        ",\"replay_prefetch_mask_staged\":{},\"replay_prefetch_mask_used\":{},\"replay_prefetch_mask_discarded\":{}",
        c.mask_staged,
        c.mask_used,
        kv_json(c.mask_discarded.iter().map(|(k, v)| (*k, *v as u64))),
    )
}

/// `step` 行へ足すキー（先頭にカンマ）。off（`None`）は空文字で出力を変えない。
fn replay_json(a: Option<&ReplayAgg>) -> String {
    let Some(a) = a else {
        return String::new();
    };
    let (w, b) = (a.waits.unwrap_or((0, 0)), a.batches.unwrap_or((0, 0)));
    let c = &a.counters;
    format!(
        ",\"replay\":\"on\",\"replay_applied_steps\":{},\"replay_eager_steps\":{},\"replay_waits_per_step_min\":{},\"replay_waits_per_step_max\":{},\"replay_batches_per_step_min\":{},\"replay_batches_per_step_max\":{},\"replay_steps_diverged\":{},\"replay_plans\":{},\"replay_shadows_matched\":{},\"replay_shadows_mismatched\":{},\"replay_fallbacks\":{},\"replay_record\":{}{}",
        a.applied,
        a.eager,
        w.0,
        w.1,
        b.0,
        b.1,
        c.steps_diverged,
        c.plans,
        c.shadows_matched,
        c.shadows_mismatched,
        kv_json(c.fallbacks.iter().map(|(k, v)| (*k, *v as u64))),
        kv_json(a.records.iter().map(|(k, v)| (k.as_str(), *v))),
        format_args!(
            "{}{}{}{}{}",
            lowering_json(if a.lowering_b {
                __ReplayLowering::B
            } else {
                __ReplayLowering::A
            }),
            encode_json(a.encode_legacy),
            nonfinite_json(a.counters.nonfinite_gpu_plans > 0),
            prefetch_json(&a.prefetch),
            wait_json(a.counters.spin_wait_plans, spin_counters())
        ),
    )
}

/// `--verify-replay` の 1 step ぶん。
struct ReplayVerifyStep {
    path: ReplayPath,
    why: Option<&'static str>,
    record: Option<__RecordOutcome>,
    waits: usize,
    batches: usize,
    loss_equal: bool,
    grad_mismatch: Vec<usize>,
    param_mismatch: Vec<usize>,
    opt_mismatch: usize,
    max_abs: f64,
    max_ulp: u64,
    finite: bool,
    /// 比較側が融合入口を一度も通らなかった（純 eager だった）。
    eager_pure: bool,
}
impl ReplayVerifyStep {
    fn mismatches(&self) -> usize {
        usize::from(!self.loss_equal)
            + self.grad_mismatch.iter().sum::<usize>()
            + self.param_mismatch.iter().sum::<usize>()
            + self.opt_mismatch
    }
}

struct ReplayVerifyReport {
    steps: Vec<ReplayVerifyStep>,
    counters: __ReplayCounters,
    /// off 以外のときだけ。使用回数が 0 なら、前倒しの経路を通っていないので不合格にする。
    prefetch: Option<(Prefetch, __ReplayPrefetchCounters)>,
}
impl ReplayVerifyReport {
    fn mismatches(&self) -> usize {
        self.steps.iter().map(ReplayVerifyStep::mismatches).sum()
    }
    /// 合格の述語。eager だけで走った場合や、待ちが 2 回でない場合は偽（fail-closed）。
    fn pass(&self) -> bool {
        // 先頭は記録なので、再生を 1 回以上含むには 2 step 以上が要る。
        let Some(first) = self.steps.first().filter(|_| self.steps.len() >= 2) else {
            return false;
        };
        let c = &self.counters;
        let fb_ok = c.fallbacks.len() == 1 && c.fallbacks[0] == ("state_not_imported", 1);
        let replayed_ok = self
            .steps
            .iter()
            .skip(1)
            .all(|s| s.path == ReplayPath::Replayed && s.waits == 2 && s.batches == 2);
        let prefetch_ok = self
            .prefetch
            .as_ref()
            .is_none_or(|(m, p)| *m == Prefetch::Off || p.hits > 0);
        prefetch_ok
            && self.mismatches() == 0
            && self.steps.iter().all(|s| s.finite && s.eager_pure)
            && first.path == ReplayPath::Recorded
            && first.record == Some(__RecordOutcome::Accepted)
            && replayed_ok
            && self.steps.iter().any(|s| s.path == ReplayPath::Replayed)
            && c.shadows_mismatched == 0
            && c.steps_diverged == 0
            && fb_ok
    }
}

/// `--verify-replay` の実行条件。
#[derive(Clone, Copy)]
struct VerifyShape<'a> {
    t: usize,
    device: &'a str,
    channels: usize,
    lowering: __ReplayLowering,
    encode_legacy: bool,
    prefetch: Prefetch,
}

/// N step、再生側と純 eager を同じシード・バッチで回して `to_bits` で照合し、JSONL を書く。
/// 再生側は毎 step export → import して host の値を取り出す。
fn run_verify_replay_core(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    ops: Box<dyn BackendOps>,
    n: usize,
    shape: &VerifyShape<'_>,
    w: &mut dyn Write,
) -> Result<ReplayVerifyReport, Err> {
    let VerifyShape {
        t,
        device,
        channels,
        lowering,
        encode_legacy,
        prefetch,
    } = *shape;
    let mut rt = ReplayRt {
        tr: new_trainer(lowering, prefetch)?,
        ops,
        host_stale: false,
        prefetch,
        carry: None,
        pre_seeded: None,
    };
    let mut pr = init_params(42, channels)?;
    zero_row0(&mut pr[0])?;
    let mut pe = pr.clone();
    let (mut opt_r, mut opt_e) = (make_opt()?, make_opt()?);
    let mut rng = Rng(99);
    let head = format!(
        "\"device\":\"{device}\",\"seq_len\":{t},\"mask_mode\":\"add\",\"fused_pool\":\"public\",\"mode\":\"verify_replay\"{}",
        channels_json(channels)
    );
    let cfg = StepCfg {
        t,
        prof_on: false,
        bd_on: false,
        mask_mode: MaskMode::Add,
        fused_pool: FusedPool::Public,
        capture: true,
    };
    let mut steps = Vec::with_capacity(n);
    for s in 0..n {
        let seed = VERIFY_SEED_BASE + s as u64;
        let (batch, start) = match rt.carry.take() {
            Some(l) => (l.batch, l.rng_before),
            None => {
                let start = rng.clone();
                (make_batch(&mut rng, t, MaskForm::Valid)?, start)
            }
        };
        // 再生側。窓で設定した seed は、純 eager の比較が RNG を使うので毎 step 設定し直す。
        fandhe_ai::manual_seed(seed);
        let next_seed = (s + 1 < n).then(|| VERIFY_SEED_BASE + s as u64 + 1);
        let (step, next) = replay_call(&mut rt, &batch, &mut rng, t, next_seed)?;
        let (path, why, record, loss_r, grads_r, waits, batches);
        if let __ReplayStep::Applied { loss } = step {
            let c = rt.tr.counters();
            (waits, batches) = (c.waits_last_step, c.batches_last_step);
            loss_r = loss;
            grads_r = rt.tr.last_grads(&*rt.ops)?;
            pr = rt.tr.export(&*rt.ops, &mut opt_r)?;
            rt.tr.import(&*rt.ops, &opt_r, &pr)?;
            // export・import は置き場を捨てるので、先読みし直して使用経路も通す。
            // マスクの先読みは RNG の状態を写すので、先に次の seed を設定する（次の step の頭で同じ seed を設定し直す）。
            if let Some(l) = &next {
                if let Some(sd) = next_seed {
                    fandhe_ai::manual_seed(sd);
                }
                rt.tr.prefetch(&replay_input(&l.batch))?;
            }
            rt.carry = next;
            (path, why, record) = (ReplayPath::Replayed, None, None);
        } else {
            if let Some(l) = next {
                rng = l.rng_before;
            }
            let w = match step {
                __ReplayStep::Unsupported(w) => w,
                _ => "diverged",
            };
            if replay_fallback_needs_export(&step).is_some() {
                pr = rt.tr.export(&*rt.ops, &mut opt_r)?;
            }
            fandhe_ai::manual_seed(seed);
            let mut rr = start.clone();
            let r = train_step(
                mk_tape,
                &mut pr,
                &mut opt_r,
                &mut rr,
                cfg,
                Some(RecordHook {
                    tr: &mut rt.tr,
                    ops: &*rt.ops,
                }),
            )?;
            loss_r = r.loss;
            grads_r = r.grads.ok_or("grads なし")?;
            (path, why, record) = (ReplayPath::Recorded, Some(w), r.record);
            (waits, batches) = (0, 0);
        }
        // 純 eager。
        fandhe_ai::manual_seed(seed);
        let mut re_rng = start.clone();
        // 比較側は融合入口を使わない純 eager（`fused_pool: Off`）で、統計で通っていないことも確かめる。
        let _ = __conv_pool_fused_stats_take();
        let cfg_e = StepCfg {
            fused_pool: FusedPool::Off,
            ..cfg
        };
        let re = train_step(mk_tape, &mut pe, &mut opt_e, &mut re_rng, cfg_e, None)?;
        let es = __conv_pool_fused_stats_take();
        let eager_pure = es.fwd_fused == 0
            && es.fwd_eager.is_empty()
            && es.bwd_sparse_backend == 0
            && es.bwd_sparse_ref == 0
            && es.bwd_dense.is_empty();

        let (grad_mm, a1, u1) = compare_sets(&grads_r, re.grads.as_deref().ok_or("grads なし")?)?;
        let (par_mm, a2, u2) = compare_sets(&pr, &pe)?;
        let (want, got) = (opt_e.state_dict()?, opt_r.state_dict()?);
        let (mut opt_mm, mut a3, mut u3) = (0usize, 0f64, 0u64);
        if want.len() != got.len() {
            opt_mm += want.len().max(got.len());
        }
        for (k, v) in &want {
            match got.get(k) {
                Some(g) => {
                    let d = bits_diff(g, v)?;
                    opt_mm += d.mismatched;
                    a3 = a3.max(d.max_abs);
                    u3 = u3.max(d.max_ulp);
                }
                None => opt_mm += 1,
            }
        }
        let finite = loss_r.is_finite()
            && re.loss.is_finite()
            && pr.iter().chain(&pe).all(tensor_finite)
            && grads_r.iter().all(tensor_finite);
        let st = ReplayVerifyStep {
            path,
            why,
            record,
            waits,
            batches,
            loss_equal: loss_r.to_bits() == re.loss.to_bits(),
            grad_mismatch: grad_mm,
            param_mismatch: par_mm,
            opt_mismatch: opt_mm,
            max_abs: a1.max(a2).max(a3),
            max_ulp: u1.max(u2).max(u3),
            finite,
            eager_pure,
        };
        writeln!(
            w,
            "{{\"kind\":\"verify_replay_step\",{head},\"step\":{s},\"seed\":{seed},\"path\":\"{}\",\"why\":{},\"record\":{},\"waits\":{},\"batches\":{},\"loss_replay_bits\":\"{:08x}\",\"loss_eager_bits\":\"{:08x}\",\"loss_bits_equal\":{},\"grad_mismatch\":{},\"param_mismatch\":{},\"opt_mismatch\":{},\"max_abs_diff\":{},\"max_ulp_diff\":{},\"eager_pure\":{}}}",
            if st.path == ReplayPath::Replayed {
                "replayed"
            } else {
                "recorded"
            },
            st.why.map_or("null".to_string(), |x| format!("\"{x}\"")),
            st.record
                .map_or("null".to_string(), |r| format!("\"{}\"", rec_key(r))),
            st.waits,
            st.batches,
            loss_r.to_bits(),
            re.loss.to_bits(),
            st.loss_equal,
            usize_arr(&st.grad_mismatch),
            usize_arr(&st.param_mismatch),
            st.opt_mismatch,
            json_f64(st.max_abs),
            st.max_ulp,
            st.eager_pure,
        )?;
        steps.push(st);
    }
    let rep = ReplayVerifyReport {
        steps,
        counters: rt.tr.counters(),
        prefetch: Some((prefetch, rt.tr.prefetch_counters())),
    };
    let c = &rep.counters;
    writeln!(
        w,
        "{{\"kind\":\"verify_replay\",{head},\"steps\":{n},\"mismatch_elems\":{},\"replayed_steps\":{},\"max_abs_diff\":{},\"max_ulp_diff\":{},\"all_finite\":{},\"replay_steps_diverged\":{},\"replay_shadows_matched\":{},\"replay_shadows_mismatched\":{},\"replay_plans\":{},\"replay_fallbacks\":{},\"pass\":{}{}}}",
        rep.mismatches(),
        rep.steps
            .iter()
            .filter(|s| s.path == ReplayPath::Replayed)
            .count(),
        json_f64(rep.steps.iter().fold(0.0, |m, s| f64::max(m, s.max_abs))),
        rep.steps.iter().map(|s| s.max_ulp).max().unwrap_or(0),
        rep.steps.iter().all(|s| s.finite),
        c.steps_diverged,
        c.shadows_matched,
        c.shadows_mismatched,
        c.plans,
        kv_json(c.fallbacks.iter().map(|(k, v)| (*k, *v as u64))),
        rep.pass(),
        format_args!(
            "{}{}{}{}{}",
            lowering_json(lowering),
            encode_json(encode_legacy),
            nonfinite_json(c.nonfinite_gpu_plans > 0),
            prefetch_json(&rep.prefetch),
            wait_json(c.spin_wait_plans, spin_counters())
        ),
    )?;
    w.flush()?;
    Ok(rep)
}

fn tensor_finite(t: &Tensor<f32>) -> bool {
    t.as_slice()
        .is_some_and(|s| s.iter().all(|x| x.is_finite()))
}

fn run_verify_replay(
    args: &Args,
    n: usize,
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
) -> Result<(), Err> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args.out)?);
    let ops = make_replay_ops(&args.device)?;
    let rep = run_verify_replay_core(
        mk_tape,
        ops,
        n,
        &VerifyShape {
            t: args.seq_len,
            device: &args.device,
            channels: args.channels,
            lowering: args.lowering(),
            encode_legacy: args.replay_encode_legacy,
            prefetch: args.replay_prefetch,
        },
        &mut out,
    )?;
    drop(out);
    if !rep.pass() {
        return Err(format!(
            "--verify-replay 不合格（to_bits 不一致 {} 件・再生 {}/{} step）",
            rep.mismatches(),
            rep.steps
                .iter()
                .filter(|s| s.path == ReplayPath::Replayed)
                .count(),
            n.saturating_sub(1)
        )
        .into());
    }
    Ok(())
}

fn main() -> Result<(), Err> {
    let args = parse_args()?;
    // backend-metal は macOS だけの依存。他の OS では切り替える経路が無い。
    #[cfg(target_os = "macos")]
    fandhe_ai_backend_metal::__set_replay_encode_lean(!args.replay_encode_legacy);
    fandhe_ai_autodiff::__set_replay_wait(args.replay_wait_spin);
    match args.replay_nonfinite {
        Some(gpu) => fandhe_ai_autodiff::__set_replay_nonfinite_gpu(gpu),
        None => fandhe_ai_autodiff::__reset_replay_nonfinite(),
    }
    let mk_tape = make_tape_fn(&args.device)?;
    if let Some(n) = args.verify_replay {
        return run_verify_replay(&args, n, &*mk_tape);
    }
    if let Some(n) = args.verify_fused {
        return run_verify(&args, n, &*mk_tape);
    }
    let mut out = std::fs::File::create(&args.out)?;
    if args.layer == "b" {
        fandhe_ai::manual_seed(1234);
        return layer_b(
            &*mk_tape,
            args.seq_len,
            &mut out,
            &args.device,
            args.mask_mode,
            args.channels,
        );
    }
    run_train_core(&*mk_tape, &args, &mut out, args.replay)?;
    Ok(())
}

/// 層 0・a・d の計測ループ。最終の params と step ごとの loss を返す。
/// `per_step_seed` は各 step の前にグローバル dropout RNG を step 別シードへ設定する
/// （`--replay on` は再生試行の消費を戻せないため常にこちら。off の既定経路は従来どおり 1 回だけ設定する）。
fn run_train_core(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    args: &Args,
    out: &mut dyn Write,
    per_step_seed: bool,
) -> Result<(Vec<Tensor<f32>>, Vec<f32>), Err> {
    fandhe_ai::manual_seed(1234);
    let prof_on = args.layer == "a";
    let bd_on = args.layer == "d";
    let mut bd_steps: Vec<BdStep> = Vec::new();
    let mut params = init_params(42, args.channels)?;
    zero_row0(&mut params[0])?;
    let mut opt = make_opt()?;
    let mut rng = Rng(99);
    let _ = __conv_pool_fused_stats_take();
    let mut fused = FusedAgg::default();
    let mut times = Vec::new();
    let mut sec_tot: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut losses = Vec::new();
    let mut replay = if args.replay {
        Some((
            ReplayRt {
                tr: new_trainer(args.lowering(), args.replay_prefetch)?,
                ops: make_replay_ops(&args.device)?,
                host_stale: false,
                prefetch: args.replay_prefetch,
                carry: None,
                pre_seeded: None,
            },
            ReplayAgg {
                lowering_b: args.lowering() == __ReplayLowering::B,
                encode_legacy: args.replay_encode_legacy,
                ..ReplayAgg::default()
            },
        ))
    } else {
        None
    };
    for s in 0..args.warmup + args.steps {
        let cfg = StepCfg {
            t: args.seq_len,
            prof_on,
            bd_on,
            mask_mode: args.mask_mode,
            fused_pool: args.fused_pool,
            capture: false,
        };
        if let Some((rt, agg)) = replay.as_mut() {
            let seed = VERIFY_SEED_BASE + s as u64;
            let next_seed = (s + 1 < args.warmup + args.steps).then(|| seed + 1);
            let r = replay_train_step(
                mk_tape,
                rt,
                &mut params,
                &mut opt,
                &mut rng,
                cfg,
                (seed, next_seed),
            )?;
            let stats = __conv_pool_fused_stats_take();
            losses.push(r.loss);
            agg.add_record(r.record);
            if s >= args.warmup {
                fused.add(&stats);
                agg.add_measured(&r);
                times.push(r.step_us);
            }
            continue;
        }
        if per_step_seed {
            fandhe_ai::manual_seed(VERIFY_SEED_BASE + s as u64);
        }
        let r = train_step(mk_tape, &mut params, &mut opt, &mut rng, cfg, None)?;
        let stats = __conv_pool_fused_stats_take();
        losses.push(r.loss);
        if s >= args.warmup {
            fused.add(&stats);
            if let Some(b) = r.bd {
                bd_steps.push(b);
            }
            times.push(r.step_us);
            for (k, v) in r.sections {
                sec_tot.entry(k).or_default().push(v);
            }
        }
    }
    // 計時の外: 常駐状態を host へ戻してから padding 行を判定する。
    if let Some((rt, _)) = replay.as_mut()
        && rt.host_stale
    {
        params = rt.tr.export(&*rt.ops, &mut opt)?;
        rt.host_stale = false;
    }
    let replay_agg = replay.map(|(rt, mut agg)| {
        agg.counters = rt.tr.counters();
        agg.prefetch = Some((rt.prefetch, rt.tr.prefetch_counters()));
        agg
    });
    let pad_ok = params[0].as_slice().ok_or("emb 非 contiguous")?[..EMB]
        .iter()
        .all(|x| *x == 0.0);
    let all_finite = losses.iter().all(|l| l.is_finite());
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut sec_json = String::new();
    let mut sum_med = 0.0;
    for (k, v) in &mut sec_tot {
        v.sort_by(|a, b| a.total_cmp(b));
        let m = pct(v, 0.5);
        sum_med += m;
        sec_json.push_str(&format!("\"{k}\":{m:.1},"));
    }
    let sec_json = sec_json.trim_end_matches(',');
    writeln!(
        out,
        "{{\"kind\":\"step\",\"layer\":\"{}\",\"device\":\"{}\",\"seq_len\":{},\"steps\":{},\"step_us_median\":{:.1},\"step_us_q1\":{:.1},\"step_us_q3\":{:.1},\"sections_us_median\":{{{}}},\"sum_of_sections_us\":{:.1},\"loss_first\":{},\"loss_last\":{},\"all_finite\":{},\"pad_row_zero\":{},\"mask_mode\":\"{}\"{}{}{}}}",
        args.layer,
        args.device,
        args.seq_len,
        times.len(),
        pct(&sorted, 0.5),
        pct(&sorted, 0.25),
        pct(&sorted, 0.75),
        sec_json,
        sum_med,
        losses[0],
        losses[losses.len() - 1],
        all_finite,
        pad_ok,
        args.mask_mode.as_str(),
        fused.json(args.fused_pool),
        channels_json(args.channels),
        replay_json(replay_agg.as_ref())
    )?;
    if bd_on {
        emit_bd(out, args, &bd_steps, pct(&sorted, 0.5))?;
    }
    Ok((params, losses))
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    pct(&v, 0.5)
}

/// 内側種別ごとの中央値（マイクロ秒・回数・バイト）を JSON 断片にする。
fn inner_json(items: &[&DiagTimerSnapshot]) -> String {
    let mut parts = Vec::new();
    for k in DiagKind::ALL {
        let i = k as usize;
        let us = median(items.iter().map(|d| d.ns[i] as f64 / 1e3).collect());
        let c = median(items.iter().map(|d| d.count[i] as f64).collect());
        let b = median(items.iter().map(|d| d.bytes[i] as f64).collect());
        parts.push(format!(
            "\"{}\":{{\"us\":{us:.1},\"count\":{c:.0},\"bytes\":{b:.0}}}",
            k.name()
        ));
    }
    parts.join(",")
}

/// 層 d の集計行。段・op ラベル・内側種別ごとの中央値（マイクロ秒）を 1 行の JSON で出す。
fn emit_bd(
    w: &mut dyn Write,
    args: &Args,
    steps: &[BdStep],
    step_us_median: f64,
) -> Result<(), Err> {
    let n = steps.len();
    let mut phases = Vec::new();
    for ph in BackwardPhase::ALL {
        let i = ph as usize;
        let us = median(
            steps
                .iter()
                .map(|s| s.snap.phase_ns[i] as f64 / 1e3)
                .collect(),
        );
        let c = median(steps.iter().map(|s| s.snap.phase_count[i] as f64).collect());
        let inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.phase_inner[i]).collect();
        phases.push(format!(
            "\"{}\":{{\"us\":{us:.1},\"count\":{c:.0},\"inner\":{{{}}}}}",
            ph.name(),
            inner_json(&inner)
        ));
    }
    let mut labels: Vec<String> = Vec::new();
    for st in steps {
        for l in &st.snap.vjp_by_label {
            if !labels.contains(&l.label) {
                labels.push(l.label.clone());
            }
        }
    }
    let empty = DiagTimerSnapshot::default();
    let mut vjp = Vec::new();
    for lab in &labels {
        let rows: Vec<_> = steps
            .iter()
            .map(|s| {
                s.snap
                    .vjp_by_label
                    .iter()
                    .find(|x| &x.label == lab)
                    .cloned()
            })
            .collect();
        let us = median(
            rows.iter()
                .map(|r| r.as_ref().map_or(0.0, |x| x.ns as f64 / 1e3))
                .collect(),
        );
        let c = median(
            rows.iter()
                .map(|r| r.as_ref().map_or(0.0, |x| x.count as f64))
                .collect(),
        );
        let inner: Vec<&DiagTimerSnapshot> = rows
            .iter()
            .map(|r| r.as_ref().map_or(&empty, |x| &x.inner))
            .collect();
        vjp.push(format!(
            "\"{lab}\":{{\"us\":{us:.1},\"count\":{c:.0},\"inner\":{{{}}}}}",
            inner_json(&inner)
        ));
    }
    let total_inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.total_inner).collect();
    let total = median(steps.iter().map(|s| s.snap.total_ns as f64 / 1e3).collect());
    let sum_ph = median(
        steps
            .iter()
            .map(|s| s.snap.phase_sum_ns() as f64 / 1e3)
            .collect(),
    );
    let resid = median(
        steps
            .iter()
            .map(|s| s.snap.loop_residual_ns() as f64 / 1e3)
            .collect(),
    );
    let wall = median(steps.iter().map(|s| s.backward_us).collect());
    let tear = median(steps.iter().map(|s| s.teardown_us).collect());
    #[cfg(target_os = "macos")]
    let metal = {
        let m =
            |f: fn(&fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot) -> u64| {
                median(steps.iter().map(|s| f(&s.metal) as f64).collect())
            };
        format!(
            ",\"metal_counters\":{{\"host_uploads\":{:.0},\"upload_bytes\":{:.0},\"host_downloads\":{:.0},\"download_bytes\":{:.0}}}",
            m(|c| c.host_uploads),
            m(|c| c.upload_bytes),
            m(|c| c.host_downloads),
            m(|c| c.download_bytes)
        )
    };
    #[cfg(not(target_os = "macos"))]
    let metal = String::new();
    writeln!(
        w,
        "{{\"kind\":\"backward_breakdown\",\"device\":\"{}\",\"seq_len\":{},\"steps\":{n},\"step_us_median_layer_d\":{step_us_median:.1},\"backward_wall_us\":{wall:.1},\"total_us\":{total:.1},\"phase_sum_us\":{sum_ph:.1},\"loop_residual_us\":{resid:.1},\"teardown_outside_backward_us\":{tear:.1},\"total_inner\":{{{}}},\"phases\":{{{}}},\"vjp_by_label\":{{{}}}{metal},\"mask_mode\":\"{}\",\"fused_pool\":\"{}\"{}}}",
        args.device,
        args.seq_len,
        inner_json(&total_inner),
        phases.join(","),
        vjp.join(","),
        args.mask_mode.as_str(),
        args.fused_pool.as_str(),
        channels_json(args.channels)
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// グローバル RNG（dropout）を使うテストを直列にする。
    static RNG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        RNG_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn args(v: &[&str]) -> Result<Args, Err> {
        parse_args_from(v.iter().map(|s| s.to_string()))
    }

    /// 1 step 目の損失を、指定の書き方で計算する（状態を毎回そろえる）。
    fn first_loss(mode: MaskMode, t: usize) -> f32 {
        fandhe_ai::manual_seed(1234);
        let mut params = init_params(42, DEFAULT_CH).unwrap();
        zero_row0(&mut params[0]).unwrap();
        let mut opt = make_opt().unwrap();
        let mut rng = Rng(99);
        let cfg = StepCfg {
            t,
            prof_on: false,
            bd_on: false,
            mask_mode: mode,
            fused_pool: FusedPool::Off,
            capture: false,
        };
        let mk: &dyn Fn() -> Result<Tape, Err> = &|| Ok(fandhe_ai::tape());
        train_step(mk, &mut params, &mut opt, &mut rng, cfg, None)
            .unwrap()
            .loss
    }

    #[test]
    fn fill_loss_matches_add_first_step() {
        let _g = lock();
        for t in [8usize, 13] {
            let a = first_loss(MaskMode::Add, t);
            let f = first_loss(MaskMode::Fill, t);
            assert!(a.is_finite() && f.is_finite());
            assert_eq!(a, f, "t={t}");
        }
    }

    #[test]
    fn mask_max_forward_matches() {
        let mut rng = Rng(5);
        let t = 13;
        let c = uniform(&mut rng, &[BATCH, DEFAULT_CH, t], 1.0).unwrap();
        let mask = make_batch(&mut rng, t, MaskForm::Add)
            .unwrap()
            .mask
            .unwrap();
        let pad = pad_mask(&mask).unwrap();
        let tp = fandhe_ai::tape();
        let cv = tp.var(&c);
        let mv = tp.var_no_grad(&mask);
        let a = mask_max(&cv.relu(), MaskArg::Add(&mv)).unwrap().to_tensor();
        let f = mask_max(&cv.relu(), MaskArg::Fill(&pad))
            .unwrap()
            .to_tensor();
        assert_eq!(a.as_slice().unwrap(), f.as_slice().unwrap());
    }

    fn cpu_tape() -> impl Fn() -> Result<Tape, Err> {
        || Ok(fandhe_ai::tape())
    }

    fn opts(public: bool, expect: Expect, channels: usize) -> VerifyOpts {
        VerifyOpts {
            public,
            expect,
            channels,
        }
    }

    #[test]
    fn verify_fused_bits_equal_cpu() {
        let _g = lock();
        let mk = cpu_tape();
        let o = opts(false, Expect::Fused, DEFAULT_CH);
        let rep = run_verify_core(&mk, 3, 13, "cpu", o, &mut std::io::sink()).unwrap();
        assert_eq!(rep.steps.len(), 3);
        assert!(rep.bits_equal(), "to_bits 不一致");
        for s in &rep.steps {
            // 融合か eager のどちらかで 3 枝すべてが数えられる。
            let back: u64 = s.on.stats.fwd_eager.values().sum();
            assert_eq!(s.on.stats.fwd_fused + back, KERNELS.len() as u64);
            assert!(s.on.loss_finite && s.public.is_none());
        }
    }

    #[test]
    fn verify_public_three_paths_bits_equal_cpu() {
        let _g = lock();
        let mk = cpu_tape();
        let mut buf = Vec::new();
        let o = opts(true, Expect::Fused, DEFAULT_CH);
        let rep = run_verify_core(&mk, 3, 13, "cpu", o, &mut buf).unwrap();
        assert!(rep.bits_equal() && rep.k3_ok());
        for s in &rep.steps {
            let p = s.public.as_ref().unwrap();
            assert_eq!((p.stats.fwd_fused, p.stats.fwd_eager.len()), (3, 0));
            assert_eq!(s.on.stats.fwd_fused, 3);
            assert!(s.plain_clean);
        }
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("\"public_loss_bits_equal\":true"));
        assert!(text.contains("\"fused_pool\":\"public\""));
    }

    #[test]
    fn verify_fallback_expectation() {
        let _g = lock();
        let mk = cpu_tape();
        // CPU は融合するので fallback の期待は満たされず、fused の期待は満たされる。
        let rep = run_verify_core(
            &mk,
            2,
            13,
            "cpu",
            opts(true, Expect::Fallback, DEFAULT_CH),
            &mut std::io::sink(),
        )
        .unwrap();
        assert!(rep.bits_equal() && !rep.k3_ok());
        let fb = ConvPoolFusedStats {
            fwd_eager: BTreeMap::from([("backend_query_false", 3)]),
            ..ConvPoolFusedStats::default()
        };
        assert!(Expect::Fallback.holds(&fb) && !Expect::Fused.holds(&fb));
        let fused = ConvPoolFusedStats {
            fwd_fused: 3,
            ..ConvPoolFusedStats::default()
        };
        assert!(Expect::Fused.holds(&fused) && !Expect::Fallback.holds(&fused));
        assert!(!Expect::Fused.holds(&ConvPoolFusedStats::default()));
    }

    #[test]
    fn public_step_loss_matches_off_and_on() {
        let _g = lock();
        let first = |fp: FusedPool, ch: usize| {
            fandhe_ai::manual_seed(1234);
            let mut params = init_params(42, ch).unwrap();
            zero_row0(&mut params[0]).unwrap();
            let mut opt = make_opt().unwrap();
            let mut rng = Rng(99);
            let cfg = StepCfg {
                t: 13,
                prof_on: false,
                bd_on: false,
                mask_mode: MaskMode::Add,
                fused_pool: fp,
                capture: false,
            };
            let mk: &dyn Fn() -> Result<Tape, Err> = &|| Ok(fandhe_ai::tape());
            train_step(mk, &mut params, &mut opt, &mut rng, cfg, None)
                .unwrap()
                .loss
        };
        for ch in [DEFAULT_CH, 124] {
            let off = first(FusedPool::Off, ch);
            assert_eq!(off.to_bits(), first(FusedPool::On, ch).to_bits());
            assert_eq!(off.to_bits(), first(FusedPool::Public, ch).to_bits());
        }
    }

    #[test]
    fn mask_forms_draw_same_random_numbers() {
        let (mut a, mut b) = (Rng(3), Rng(3));
        let x = make_batch(&mut a, 13, MaskForm::Add).unwrap();
        let y = make_batch(&mut b, 13, MaskForm::Valid).unwrap();
        assert_eq!(x.ids.as_slice(), y.ids.as_slice());
        assert_eq!(a.next(), b.next());
        let add = x.mask.unwrap();
        let valid = y.valid.unwrap();
        assert_eq!(valid.shape(), &[BATCH, 13]);
        for (m, v) in add
            .as_slice()
            .unwrap()
            .iter()
            .zip(valid.as_slice().unwrap())
        {
            assert_eq!(*m == 0.0, *v);
        }
    }

    #[test]
    fn default_output_keys_are_unchanged() {
        let _g = lock();
        let mk = cpu_tape();
        let o = opts(false, Expect::Fused, DEFAULT_CH);
        let mut buf = Vec::new();
        run_verify_core(&mk, 1, 8, "cpu", o, &mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(!text.contains("channels") && !text.contains("public") && !text.contains("expect"));
        assert!(text.contains("\"fused_pool\":\"on\""));
        assert_eq!(channels_json(DEFAULT_CH), "");
        assert_eq!(channels_json(124), ",\"channels\":124");
        let agg = FusedAgg::default().json(FusedPool::Off);
        assert!(agg.starts_with(",\"fused_pool\":\"off\",\"fused_fwd_total\":0"));
    }

    #[test]
    fn bits_diff_detects_differences() {
        let a = Tensor::from_slice(&[1.0f32, 2.0, 0.0], &[3]).unwrap();
        assert_eq!(bits_diff(&a, &a).unwrap().mismatched, 0);
        let b =
            Tensor::from_slice(&[1.0f32, f32::from_bits(2.0f32.to_bits() + 1), 0.0], &[3]).unwrap();
        let d = bits_diff(&a, &b).unwrap();
        assert_eq!((d.mismatched, d.max_ulp), (1, 1));
        let z = Tensor::from_slice(&[1.0f32, 2.0, -0.0], &[3]).unwrap();
        assert_eq!(bits_diff(&a, &z).unwrap().mismatched, 1);
        let c = Tensor::from_slice(&[1.0f32, 2.0], &[2]).unwrap();
        assert!(!bits_diff(&a, &c).unwrap().shape_ok);
    }

    #[test]
    fn fused_off_does_not_touch_fused_entry() {
        let _g = lock();
        let _ = first_loss(MaskMode::Add, 8);
        assert_eq!(
            __conv_pool_fused_stats_take(),
            ConvPoolFusedStats::default()
        );
    }

    const REPLAY_BASE: [&str; 10] = [
        "--fused-pool",
        "public",
        "--replay",
        "on",
        "--seq-len",
        "13",
        "--channels",
        "16",
        "--out",
        "x",
    ];

    fn replay_args(extra: &[&str]) -> Args {
        let mut v: Vec<&str> = REPLAY_BASE.to_vec();
        v.extend_from_slice(extra);
        args(&v).unwrap()
    }

    #[test]
    fn parse_args_validates_replay_flags() {
        let d = args(&["--out", "x"]).unwrap();
        assert!(!d.replay && d.verify_replay.is_none());
        assert!(replay_args(&[]).replay);
        let v = replay_args(&["--verify-replay", "3"]);
        assert!(v.replay && v.verify_replay == Some(3));
        assert!(!args(&["--replay", "off", "--out", "x"]).unwrap().replay);
        for bad in [
            &["--replay", "maybe", "--out", "x"][..],
            &["--replay", "on", "--out", "x"],
            &["--replay", "on", "--fused-pool", "on", "--out", "x"],
            &["--replay", "on", "--fused-pool", "off", "--out", "x"],
            &[
                "--verify-replay",
                "3",
                "--fused-pool",
                "public",
                "--out",
                "x",
            ],
            &[
                "--verify-replay",
                "1",
                "--replay",
                "on",
                "--fused-pool",
                "public",
                "--out",
                "x",
            ],
            &[
                "--verify-replay",
                "abc",
                "--replay",
                "on",
                "--fused-pool",
                "public",
                "--out",
                "x",
            ],
        ] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
        for extra in [
            &["--layer", "a"][..],
            &["--layer", "b"],
            &["--layer", "d"],
            &["--device", "cuda"],
            &["--mask-mode", "fill"],
            &["--verify-fused", "3"],
        ] {
            let mut v: Vec<&str> = REPLAY_BASE.to_vec();
            v.extend_from_slice(extra);
            assert!(args(&v).is_err(), "{extra:?}");
        }
    }

    #[test]
    fn parse_args_validates_replay_lowering() {
        assert_eq!(replay_args(&[]).lowering(), __ReplayLowering::A);
        let b = replay_args(&["--replay-lowering", "b"]);
        assert_eq!(b.lowering(), __ReplayLowering::B);
        let a = replay_args(&["--replay-lowering", "a", "--verify-replay", "3"]);
        assert_eq!(a.lowering(), __ReplayLowering::A);
        assert_eq!(
            replay_args(&["--verify-replay", "3", "--replay-lowering", "b"]).lowering(),
            __ReplayLowering::B
        );
        for bad in [
            &["--replay-lowering", "b", "--out", "x"][..],
            &["--replay", "off", "--replay-lowering", "b", "--out", "x"],
            &["--replay-lowering", "a", "--out", "x"],
        ] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
        assert!(
            args(&[
                "--replay-lowering",
                "c",
                "--replay",
                "on",
                "--fused-pool",
                "public",
                "--out",
                "x"
            ])
            .is_err()
        );
    }

    #[test]
    fn parse_args_validates_replay_encode() {
        assert!(!replay_args(&[]).replay_encode_legacy);
        assert!(!replay_args(&["--replay-encode", "lean"]).replay_encode_legacy);
        assert!(
            replay_args(&["--replay-encode", "legacy", "--verify-replay", "3"])
                .replay_encode_legacy
        );
        assert!(args(&["--replay-encode", "legacy", "--out", "x"]).is_err());
        assert!(args(&["--replay-encode", "lean", "--out", "x"]).is_err());
        let mut v: Vec<&str> = REPLAY_BASE.to_vec();
        v.extend_from_slice(&["--replay-encode", "thin"]);
        assert!(args(&v).is_err());
        assert_eq!(encode_json(false), "");
        assert_eq!(encode_json(true), ",\"replay_encode\":\"legacy\"");
    }

    #[test]
    fn parse_args_validates_replay_nonfinite() {
        let mut v: Vec<&str> = REPLAY_BASE.to_vec();
        assert_eq!(replay_args(&[]).replay_nonfinite, None);
        assert_eq!(
            replay_args(&["--replay-nonfinite", "host"]).replay_nonfinite,
            Some(false)
        );
        // gpu は Metal 専用（CPU の部品は未対応）。--replay on も要る。
        assert!(args(&["--replay-nonfinite", "host", "--out", "x"]).is_err());
        assert!(args(&["--replay-nonfinite", "gpu", "--out", "x"]).is_err());
        v.extend_from_slice(&["--replay-nonfinite", "gpu"]);
        assert!(args(&v).is_err(), "cpu では gpu を選べない");
        let mut m = v.clone();
        m.extend_from_slice(&["--device", "metal"]);
        assert_eq!(args(&m).unwrap().replay_nonfinite, Some(true));
        let mut bad: Vec<&str> = REPLAY_BASE.to_vec();
        bad.extend_from_slice(&["--replay-nonfinite", "both"]);
        assert!(args(&bad).is_err());
        assert_eq!(nonfinite_json(false), "");
        assert_eq!(nonfinite_json(true), ",\"replay_nonfinite\":\"gpu\"");
    }

    #[test]
    fn parse_args_validates_replay_wait() {
        assert!(!replay_args(&[]).replay_wait_spin);
        assert!(!replay_args(&["--replay-wait", "wait"]).replay_wait_spin);
        // --replay on が要る。spin は Metal 専用（wait は CPU でも可）。
        assert!(args(&["--replay-wait", "wait", "--out", "x"]).is_err());
        let mut v: Vec<&str> = REPLAY_BASE.to_vec();
        v.extend_from_slice(&["--replay-wait", "spin"]);
        assert!(args(&v).is_err(), "cpu では spin を選べない");
        v.extend_from_slice(&["--device", "metal"]);
        assert!(args(&v).unwrap().replay_wait_spin);
        let mut bad: Vec<&str> = REPLAY_BASE.to_vec();
        bad.extend_from_slice(&["--replay-wait", "both"]);
        assert!(args(&bad).is_err());
        assert_eq!(wait_json(0, Some((9, 9))), "");
        assert_eq!(wait_json(1, None), ",\"replay_wait\":\"spin\"");
        assert_eq!(
            wait_json(2, Some((4, 1))),
            ",\"replay_wait\":\"spin\",\"replay_spin_waits\":4,\"replay_spin_fallbacks\":1"
        );
    }

    fn core_args(replay: bool) -> Args {
        let mut v = vec![
            "--fused-pool",
            "public",
            "--seq-len",
            "13",
            "--channels",
            "16",
        ];
        v.extend_from_slice(&["--steps", "4", "--warmup", "0", "--out", "x"]);
        if replay {
            v.extend_from_slice(&["--replay", "on"]);
        }
        args(&v).unwrap()
    }

    #[test]
    fn replay_off_output_has_no_replay_keys() {
        let _g = lock();
        let mk = cpu_tape();
        let mut buf = Vec::new();
        run_train_core(&mk, &core_args(false), &mut buf, false).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("\"kind\":\"step\"") && !text.contains("replay"));
        assert_eq!(replay_json(None), "");
    }

    #[test]
    fn replay_on_matches_off_cpu() {
        let _g = lock();
        let mk = cpu_tape();
        let (p_off, l_off) =
            run_train_core(&mk, &core_args(false), &mut std::io::sink(), true).unwrap();
        let mut buf = Vec::new();
        let (p_on, l_on) = run_train_core(&mk, &core_args(true), &mut buf, true).unwrap();
        let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&l_off), bits(&l_on));
        for (a, b) in p_off.iter().zip(&p_on) {
            assert_eq!(bits_diff(a, b).unwrap().mismatched, 0);
        }
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("\"replay\":\"on\""), "{text}");
        assert!(text.contains("\"replay_applied_steps\":3,\"replay_eager_steps\":1"));
        assert!(text.contains("\"replay_waits_per_step_min\":2,\"replay_waits_per_step_max\":2"));
        assert!(text.contains("\"replay_fallbacks\":{\"state_not_imported\":1}"));
    }

    /// 前倒しスイッチを、テストが失敗しても既定へ戻す。
    struct RestorePrefetch;
    impl Drop for RestorePrefetch {
        fn drop(&mut self) {
            fandhe_ai_autodiff::__set_replay_prefetch(false);
        }
    }

    /// l2 の先読みで loss・params・勾配が先読みなしと bit 一致し、次の dropout マスクが実際に使われる。
    #[test]
    fn verify_replay_with_l2_prefetch_is_bit_equal_and_uses_the_mask_cpu() {
        let _g = lock();
        let _restore = RestorePrefetch;
        let mk = cpu_tape();
        let mut counts = Vec::new();
        for prefetch in [Prefetch::Off, Prefetch::L2] {
            let mut buf = Vec::new();
            let ops = make_replay_ops("cpu").unwrap();
            let shape = VerifyShape {
                prefetch,
                ..verify_shape(__ReplayLowering::B)
            };
            let rep = run_verify_replay_core(&mk, ops, 5, &shape, &mut buf).unwrap();
            assert_eq!(rep.mismatches(), 0, "{prefetch:?}");
            assert!(rep.pass(), "{prefetch:?}");
            let text = String::from_utf8(buf).unwrap();
            assert_eq!(
                text.contains("replay_prefetch_mask"),
                prefetch != Prefetch::Off,
                "mask keys only with a prefetch: {text}"
            );
            let (_, pf) = rep.prefetch.as_ref().unwrap();
            counts.push((pf.mask_staged, pf.mask_used, pf.mask_discarded.clone()));
        }
        assert_eq!(counts[0], (0, 0, vec![]), "先読みなしは計数 0");
        let (staged, used, _) = &counts[1];
        assert!(
            *staged >= 3 && *used >= 3,
            "マスクが使われている: {counts:?}"
        );
    }

    #[test]
    fn parse_args_validates_replay_prefetch() {
        assert_eq!(replay_args(&[]).replay_prefetch, Prefetch::Off);
        assert_eq!(
            replay_args(&["--replay-prefetch", "l1"]).replay_prefetch,
            Prefetch::L1
        );
        assert_eq!(
            replay_args(&["--replay-prefetch", "l2", "--verify-replay", "3"]).replay_prefetch,
            Prefetch::L2
        );
        for mode in ["l1", "l2"] {
            let mut v: Vec<&str> = REPLAY_BASE.to_vec();
            v.extend_from_slice(&["--replay-prefetch", mode, "--verify-replay", "2"]);
            let e = args(&v).err().unwrap().to_string();
            assert!(e.contains("3 以上"), "{mode}: {e}");
        }
        assert!(
            replay_args(&["--replay-prefetch", "off", "--verify-replay", "2"])
                .verify_replay
                .is_some()
        );
        assert!(
            replay_args(&["--replay-prefetch", "l1"])
                .verify_replay
                .is_none()
        );
        assert!(args(&["--replay-prefetch", "l1", "--out", "x"]).is_err());
        assert!(args(&["--replay-prefetch", "off", "--out", "x"]).is_err());
        let mut v: Vec<&str> = REPLAY_BASE.to_vec();
        v.extend_from_slice(&["--replay-prefetch", "l3"]);
        assert!(args(&v).is_err());
        assert_eq!(prefetch_json(&None), "");
        let c = __ReplayPrefetchCounters::default();
        assert_eq!(prefetch_json(&Some((Prefetch::Off, c.clone()))), "");
        assert!(prefetch_json(&Some((Prefetch::L2, c))).starts_with(",\"replay_prefetch\":\"l2\""));
    }

    /// 前倒しを有効にしても、loss・params は off と bit 一致し、置き場が実際に使われる。
    #[test]
    fn replay_prefetch_matches_off_cpu() {
        let _g = lock();
        let _restore = RestorePrefetch;
        let mk = cpu_tape();
        let (p_off, l_off) =
            run_train_core(&mk, &core_args(true), &mut std::io::sink(), true).unwrap();
        let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for mode in [Prefetch::L1, Prefetch::L2] {
            let mut a = core_args(true);
            a.replay_prefetch = mode;
            let mut buf = Vec::new();
            let (p_on, l_on) = run_train_core(&mk, &a, &mut buf, true).unwrap();
            assert_eq!(bits(&l_off), bits(&l_on), "{mode:?}");
            for (x, y) in p_off.iter().zip(&p_on) {
                assert_eq!(bits_diff(x, y).unwrap().mismatched, 0, "{mode:?}");
            }
            let text = String::from_utf8(buf).unwrap();
            assert!(text.contains("\"replay_applied_steps\":3"), "{text}");
            assert!(
                text.contains("\"replay_prefetch_hits\":2"),
                "{mode:?} {text}"
            );
        }
    }

    #[test]
    fn verify_replay_with_prefetch_is_bit_equal_and_uses_the_staged_input_cpu() {
        let _g = lock();
        let _restore = RestorePrefetch;
        let mk = cpu_tape();
        for mode in [Prefetch::L1, Prefetch::L2] {
            let mut buf = Vec::new();
            let ops = make_replay_ops("cpu").unwrap();
            let shape = VerifyShape {
                prefetch: mode,
                ..verify_shape(__ReplayLowering::B)
            };
            let rep = run_verify_replay_core(&mk, ops, 4, &shape, &mut buf).unwrap();
            assert_eq!(rep.mismatches(), 0, "{mode:?}");
            assert!(rep.pass(), "{mode:?}");
            let (_, pf) = rep.prefetch.as_ref().unwrap();
            assert!(pf.hits >= 2, "{mode:?}: {pf:?}");
            let text = String::from_utf8(buf).unwrap();
            assert!(text.contains("\"replay_prefetch\":"), "{text}");
        }
    }

    #[test]
    fn verify_replay_bits_equal_cpu() {
        let _g = lock();
        let mk = cpu_tape();
        let mut buf = Vec::new();
        let ops = make_replay_ops("cpu").unwrap();
        let rep = run_verify_replay_core(&mk, ops, 3, &verify_shape(__ReplayLowering::A), &mut buf)
            .unwrap();
        assert_eq!(rep.mismatches(), 0);
        assert!(rep.pass());
        let replayed = rep.steps.iter().filter(|s| s.path == ReplayPath::Replayed);
        assert_eq!(replayed.count(), 2);
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("\"kind\":\"verify_replay\"") && text.contains("\"pass\":true"));
    }

    fn verify_shape(lowering: __ReplayLowering) -> VerifyShape<'static> {
        VerifyShape {
            t: 13,
            device: "cpu",
            channels: 16,
            lowering,
            encode_legacy: false,
            prefetch: Prefetch::Off,
        }
    }

    #[test]
    fn verify_replay_lowering_b_bits_equal_cpu() {
        let _g = lock();
        let mk = cpu_tape();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (l, buf) in [(__ReplayLowering::A, &mut a), (__ReplayLowering::B, &mut b)] {
            let ops = make_replay_ops("cpu").unwrap();
            let rep = run_verify_replay_core(&mk, ops, 3, &verify_shape(l), buf).unwrap();
            assert!(rep.pass() && rep.mismatches() == 0, "{l:?}");
            // 部品数で下ろし方 B の計画が実際に使われたことを確かめる。
            let k = KERNELS.len();
            let parts = match l {
                __ReplayLowering::A => (4 + 2 * k) + (4 + 2 * k + (k - 1)) + 5,
                __ReplayLowering::B => 4 + (4 + k) + 5,
            };
            assert_eq!(rep.counters.parts_last_step, parts, "{l:?}");
        }
        let (a, b) = (String::from_utf8(a).unwrap(), String::from_utf8(b).unwrap());
        assert!(!a.contains("replay_lowering"));
        let key = "\"replay_lowering\":\"b\"";
        let lines = |kind: &str| {
            b.lines()
                .filter(|l| l.contains(&format!("\"kind\":\"{kind}\"")))
                .collect::<Vec<_>>()
        };
        assert_eq!(lines("verify_replay").len(), 1);
        assert!(lines("verify_replay")[0].contains(key));
        assert!(!lines("verify_replay_step").is_empty());
        assert!(lines("verify_replay_step").iter().all(|l| !l.contains(key)));
    }

    #[test]
    fn replay_lowering_b_step_line_has_key() {
        let _g = lock();
        let mk = cpu_tape();
        let mut v = core_args(true);
        v.replay_lowering = Some(__ReplayLowering::B);
        let mut buf = Vec::new();
        run_train_core(&mk, &v, &mut buf, true).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("\"replay_applied_steps\":3"), "{text}");
        assert!(
            text.trim_end().ends_with("\"replay_lowering\":\"b\"}"),
            "{text}"
        );
    }

    fn vstep(path: ReplayPath, waits: usize) -> ReplayVerifyStep {
        let first = path == ReplayPath::Recorded;
        ReplayVerifyStep {
            path,
            why: None,
            record: first.then_some(__RecordOutcome::Accepted),
            waits,
            batches: waits,
            loss_equal: true,
            grad_mismatch: vec![0],
            param_mismatch: vec![0],
            opt_mismatch: 0,
            max_abs: 0.0,
            max_ulp: 0,
            finite: true,
            eager_pure: true,
        }
    }

    fn good_report() -> ReplayVerifyReport {
        ReplayVerifyReport {
            steps: vec![
                vstep(ReplayPath::Recorded, 0),
                vstep(ReplayPath::Replayed, 2),
            ],
            counters: __ReplayCounters {
                fallbacks: vec![("state_not_imported", 1)],
                ..__ReplayCounters::default()
            },
            prefetch: None,
        }
    }

    #[test]
    fn verify_replay_pass_predicate() {
        assert!(good_report().pass());
        let mut r = good_report();
        r.steps[1].waits = 3;
        assert!(!r.pass());
        let mut r = good_report();
        r.steps[1] = vstep(ReplayPath::Recorded, 0);
        assert!(!r.pass());
        let mut r = good_report();
        r.steps[1].loss_equal = false;
        assert!(!r.pass());
        let mut r = good_report();
        r.counters.shadows_mismatched = 1;
        assert!(!r.pass());
        let mut r = good_report();
        r.counters.steps_diverged = 1;
        assert!(!r.pass());
        // 前倒しを指定したのに置き場が一度も使われなければ不合格。
        let mut r = good_report();
        r.prefetch = Some((Prefetch::L1, __ReplayPrefetchCounters::default()));
        assert!(!r.pass());
        r.prefetch = Some((
            Prefetch::L1,
            __ReplayPrefetchCounters {
                hits: 1,
                ..__ReplayPrefetchCounters::default()
            },
        ));
        assert!(r.pass());
        let mut r = good_report();
        r.steps[1].finite = false;
        assert!(!r.pass());
        let mut r = good_report();
        r.steps[1].eager_pure = false;
        assert!(!r.pass());
        let mut r = good_report();
        r.steps.truncate(1);
        assert!(!r.pass());
        let mut r = good_report();
        r.steps[0].record = Some(__RecordOutcome::Rejected("backend"));
        assert!(!r.pass());
        let mut r = good_report();
        r.counters.fallbacks.clear();
        assert!(!r.pass());
    }

    #[test]
    fn parse_args_validates_fused_flags() {
        let ok = args(&[
            "--device",
            "cuda",
            "--fused-pool",
            "on",
            "--verify-fused",
            "60",
            "--out",
            "x",
        ])
        .unwrap();
        assert!(
            ok.fused_pool == FusedPool::On && ok.verify_fused == Some(60) && ok.device == "cuda"
        );
        let p = args(&[
            "--fused-pool",
            "public",
            "--channels",
            "124",
            "--verify-fused",
            "5",
            "--verify-expect",
            "fallback",
            "--out",
            "x",
        ])
        .unwrap();
        assert_eq!(
            (p.fused_pool, p.channels, p.verify_expect),
            (FusedPool::Public, 124, Some(Expect::Fallback))
        );
        let d = args(&["--out", "x"]).unwrap();
        assert_eq!(
            (d.fused_pool, d.channels, d.verify_expect),
            (FusedPool::Off, DEFAULT_CH, None)
        );
        for bad in [
            &["--fused-pool", "on", "--mask-mode", "fill", "--out", "x"][..],
            &["--fused-pool", "on", "--layer", "b", "--out", "x"],
            &["--verify-fused", "3", "--layer", "d", "--out", "x"],
            &["--verify-fused", "3", "--mask-mode", "fill", "--out", "x"],
            &["--verify-fused", "0", "--out", "x"],
            &["--fused-pool", "maybe", "--out", "x"],
            &[
                "--fused-pool",
                "public",
                "--mask-mode",
                "fill",
                "--out",
                "x",
            ],
            &["--fused-pool", "public", "--layer", "b", "--out", "x"],
            &["--verify-expect", "fused", "--out", "x"],
            &[
                "--verify-fused",
                "3",
                "--verify-expect",
                "maybe",
                "--out",
                "x",
            ],
            &["--channels", "0", "--out", "x"],
            &["--channels", "abc", "--out", "x"],
        ] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
    }
}
