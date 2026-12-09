//! 逆伝播の tape 走査を段ごとに計る診断（既定 OFF。`#[doc(hidden)]`・facade へは再公開しない）。
//!
//! - 対象は `Tape::backward_impl`（`backward`・`backward_accumulate`・`backward_with_resident`
//!   の共通実装）のみ。create_graph・f64 autograd の逆伝播は対象外
//! - 有効化は [`__diagnostic_backward_breakdown_scope`] のスコープガードだけ（環境変数等の経路なし）。
//!   有効の間は `tensor-core::diag_timer`（contiguous・転送・待ち）も同時に有効になる
//! - OFF では走査ループが `NoopSink`（ZST・全メソッド空）へ単相化され、計時（時刻取得）は走らない。ただし
//!   `is_enabled()` の TLS 読み 1 回は残る（`backward_impl`・`materialize_fallible`・
//!   tensor-core `contiguous`・Metal 転送経路の `diag_timer::start`）
//! - 計測は値に触れない（勾配は ON/OFF で bit 一致）

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::Discriminant;
use std::time::Instant;

use fandhe_ai_tensor_core::diag_timer::{self, DiagTimerGuard, DiagTimerSnapshot};

use crate::tape::Op;

/// 逆伝播走査の段。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackwardPhase {
    /// loss の実体化と seed 構築。
    LossSeed = 0,
    /// `grads[id].clone()`。
    UpstreamClone = 1,
    /// backward hook。
    Hooks = 2,
    /// ノード値の実体化（`materialize_fallible(..).clone()`）。
    NodeMaterialize = 3,
    /// `grad::vjp` 本体（op ラベル別は `vjp_by_label`）。
    Vjp = 4,
    /// 既存値との加算（fan-out の合算）。
    AccumulateAdd = 5,
    /// 初回の差し込み。
    AccumulateMove = 6,
    /// `requires_grad` による寄与の除外判定。
    RequiresGradFilter = 7,
    /// checkpoint 区間の再解放。
    CheckpointRelease = 8,
    /// 未到達ノードの分岐（clone 後の `None` 判定を含む）。
    UnreachedSkip = 9,
    /// `Gradients` の構築。
    Finalize = 10,
}

/// 段数。
pub const PHASE_COUNT: usize = 11;

impl BackwardPhase {
    /// 全段（添字順）。
    pub const ALL: [BackwardPhase; PHASE_COUNT] = [
        BackwardPhase::LossSeed,
        BackwardPhase::UpstreamClone,
        BackwardPhase::Hooks,
        BackwardPhase::NodeMaterialize,
        BackwardPhase::Vjp,
        BackwardPhase::AccumulateAdd,
        BackwardPhase::AccumulateMove,
        BackwardPhase::RequiresGradFilter,
        BackwardPhase::CheckpointRelease,
        BackwardPhase::UnreachedSkip,
        BackwardPhase::Finalize,
    ];

    /// 出力用の名前。
    pub fn name(self) -> &'static str {
        match self {
            BackwardPhase::LossSeed => "loss_seed",
            BackwardPhase::UpstreamClone => "upstream_clone",
            BackwardPhase::Hooks => "hooks",
            BackwardPhase::NodeMaterialize => "node_materialize",
            BackwardPhase::Vjp => "vjp",
            BackwardPhase::AccumulateAdd => "accumulate_add",
            BackwardPhase::AccumulateMove => "accumulate_move",
            BackwardPhase::RequiresGradFilter => "requires_grad_filter",
            BackwardPhase::CheckpointRelease => "checkpoint_release",
            BackwardPhase::UnreachedSkip => "unreached_skip",
            BackwardPhase::Finalize => "finalize",
        }
    }
}

/// op ラベル別の VJP 時間。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VjpLabelStat {
    /// `Op` の Debug 先頭識別子（例 `MatMul`）。
    pub label: String,
    /// VJP 区間の壁時計（ns。内側種別を含む）。
    pub ns: u64,
    /// 回数。
    pub count: u64,
    /// 区間内の内側種別（排他時間）。
    pub inner: DiagTimerSnapshot,
}

/// 逆伝播 1 回以上ぶんの累積（POD 相当）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BackwardBreakdownSnapshot {
    /// `backward_impl` 走査全体の壁時計（ns）。
    pub total_ns: u64,
    /// 走査全体の内側種別。
    pub total_inner: DiagTimerSnapshot,
    /// 走査した回数。
    pub calls: u64,
    /// 段ごとの壁時計（ns。内側種別を含む）。
    pub phase_ns: [u64; PHASE_COUNT],
    /// 段ごとの回数。
    pub phase_count: [u64; PHASE_COUNT],
    /// 段ごとの内側種別。
    pub phase_inner: [DiagTimerSnapshot; PHASE_COUNT],
    /// op ラベル別の VJP（ns の降順）。
    pub vjp_by_label: Vec<VjpLabelStat>,
}

impl BackwardBreakdownSnapshot {
    /// 全段の壁時計の和。
    pub fn phase_sum_ns(&self) -> u64 {
        self.phase_ns.iter().sum()
    }

    /// 走査全体から段の和を引いた残り（ループ制御・計時自体の負荷）。
    pub fn loop_residual_ns(&self) -> u64 {
        self.total_ns.saturating_sub(self.phase_sum_ns())
    }
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static ACC: RefCell<BackwardBreakdownSnapshot> = RefCell::new(BackwardBreakdownSnapshot::default());
}

/// [`__diagnostic_backward_breakdown_scope`] が返す RAII ガード。
#[doc(hidden)]
#[must_use = "ガードを drop すると計測が止まる"]
pub struct BackwardBreakdownGuard {
    prev: bool,
    _timer: DiagTimerGuard,
    _not_send: PhantomData<*const ()>,
}

impl Drop for BackwardBreakdownGuard {
    fn drop(&mut self) {
        let _ = ENABLED.try_with(|c| c.set(self.prev));
    }
}

/// 現スレッドで逆伝播の段計測と内側計時を有効にする（ネスト可）。
#[doc(hidden)]
pub fn __diagnostic_backward_breakdown_scope() -> BackwardBreakdownGuard {
    let prev = ENABLED.with(|c| c.replace(true));
    BackwardBreakdownGuard {
        prev,
        _timer: diag_timer::override_for_scope(true),
        _not_send: PhantomData,
    }
}

/// 累積を取り出して空に戻す。
#[doc(hidden)]
pub fn __diagnostic_backward_breakdown_take() -> BackwardBreakdownSnapshot {
    ACC.try_with(|a| std::mem::take(&mut *a.borrow_mut()))
        .unwrap_or_default()
}

pub(crate) fn is_enabled() -> bool {
    ENABLED.try_with(|c| c.get()).unwrap_or(false)
}

/// `Op` の Debug 文字列から先頭の識別子を取り出す（`(`・`{`・空白の前まで）。
pub(crate) fn label_from_debug(debug: &str) -> &str {
    let end = debug
        .find(|c: char| c == '(' || c == '{' || c.is_whitespace())
        .unwrap_or(debug.len());
    &debug[..end]
}

/// 走査ループが呼ぶ計測の差し込み口。
pub(crate) trait BreakdownSink {
    type Mark: Copy;
    fn mark(&mut self) -> Self::Mark;
    fn end(&mut self, phase: BackwardPhase, mark: Self::Mark);
    /// `Vjp` 段の終了。op ラベル別にも記録する。
    fn end_vjp(&mut self, op: &Op, mark: Self::Mark);
    /// `end_vjp` と同じ帰属先へ時間と内側計時だけを足す（回数は増やさない。遅延した読み戻し用）。
    fn end_vjp_extra(&mut self, op: &Op, mark: Self::Mark);
    /// 走査の終了。累積へ反映する。
    fn finish(self);
}

/// 無効時。全メソッドが空で、走査ループは従来と同じ命令列になる。
pub(crate) struct NoopSink;

impl BreakdownSink for NoopSink {
    type Mark = ();
    #[inline(always)]
    fn mark(&mut self) {}
    #[inline(always)]
    fn end(&mut self, _phase: BackwardPhase, _mark: ()) {}
    #[inline(always)]
    fn end_vjp(&mut self, _op: &Op, _mark: ()) {}

    #[inline(always)]
    fn end_vjp_extra(&mut self, _op: &Op, _mark: ()) {}
    #[inline(always)]
    fn finish(self) {}
}

#[derive(Clone, Copy)]
pub(crate) struct ActiveMark {
    t0: Instant,
    inner: DiagTimerSnapshot,
}

/// 有効時。段・ラベルごとの累積を持つ。
pub(crate) struct ActiveSink {
    start: ActiveMark,
    snap: BackwardBreakdownSnapshot,
    labels: HashMap<Discriminant<Op>, usize>,
}

impl ActiveSink {
    pub(crate) fn new() -> Self {
        Self {
            start: ActiveMark {
                t0: Instant::now(),
                inner: diag_timer::snapshot(),
            },
            snap: BackwardBreakdownSnapshot::default(),
            labels: HashMap::new(),
        }
    }
}

fn ns_since(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn add_inner(dst: &mut DiagTimerSnapshot, d: &DiagTimerSnapshot) {
    for i in 0..dst.ns.len() {
        dst.ns[i] = dst.ns[i].saturating_add(d.ns[i]);
        dst.count[i] = dst.count[i].saturating_add(d.count[i]);
        dst.bytes[i] = dst.bytes[i].saturating_add(d.bytes[i]);
    }
}

impl BreakdownSink for ActiveSink {
    type Mark = ActiveMark;

    fn mark(&mut self) -> ActiveMark {
        ActiveMark {
            t0: Instant::now(),
            inner: diag_timer::snapshot(),
        }
    }

    fn end(&mut self, phase: BackwardPhase, mark: ActiveMark) {
        let ns = ns_since(mark.t0);
        let inner = diag_timer::snapshot().delta_since(&mark.inner);
        let i = phase as usize;
        self.snap.phase_ns[i] = self.snap.phase_ns[i].saturating_add(ns);
        self.snap.phase_count[i] += 1;
        add_inner(&mut self.snap.phase_inner[i], &inner);
    }

    fn end_vjp(&mut self, op: &Op, mark: ActiveMark) {
        self.add_vjp(op, mark, 1);
    }

    fn end_vjp_extra(&mut self, op: &Op, mark: ActiveMark) {
        self.add_vjp(op, mark, 0);
    }

    fn finish(mut self) {
        self.finish_inner();
    }
}

impl ActiveSink {
    fn add_vjp(&mut self, op: &Op, mark: ActiveMark, count: u64) {
        let ns = ns_since(mark.t0);
        let inner = diag_timer::snapshot().delta_since(&mark.inner);
        let i = BackwardPhase::Vjp as usize;
        self.snap.phase_ns[i] = self.snap.phase_ns[i].saturating_add(ns);
        self.snap.phase_count[i] += count;
        add_inner(&mut self.snap.phase_inner[i], &inner);
        // ラベル解決（Debug 整形）は計時区間の外で行う。
        let key = std::mem::discriminant(op);
        let idx = match self.labels.get(&key) {
            Some(&idx) => idx,
            None => {
                let debug = format!("{op:?}");
                self.snap.vjp_by_label.push(VjpLabelStat {
                    label: label_from_debug(&debug).to_string(),
                    ..VjpLabelStat::default()
                });
                let idx = self.snap.vjp_by_label.len() - 1;
                self.labels.insert(key, idx);
                idx
            }
        };
        let stat = &mut self.snap.vjp_by_label[idx];
        stat.ns = stat.ns.saturating_add(ns);
        stat.count += count;
        add_inner(&mut stat.inner, &inner);
    }

    fn finish_inner(&mut self) {
        self.snap.total_ns = ns_since(self.start.t0);
        self.snap.total_inner = diag_timer::snapshot().delta_since(&self.start.inner);
        self.snap.calls = 1;
        let mut run = std::mem::take(&mut self.snap);
        let _ = ACC.try_with(|a| {
            let mut a = a.borrow_mut();
            a.total_ns = a.total_ns.saturating_add(run.total_ns);
            a.calls += run.calls;
            add_inner(&mut a.total_inner, &run.total_inner);
            for i in 0..PHASE_COUNT {
                a.phase_ns[i] = a.phase_ns[i].saturating_add(run.phase_ns[i]);
                a.phase_count[i] += run.phase_count[i];
                add_inner(&mut a.phase_inner[i], &run.phase_inner[i]);
            }
            for s in run.vjp_by_label.drain(..) {
                match a.vjp_by_label.iter_mut().find(|x| x.label == s.label) {
                    Some(x) => {
                        x.ns = x.ns.saturating_add(s.ns);
                        x.count += s.count;
                        add_inner(&mut x.inner, &s.inner);
                    }
                    None => a.vjp_by_label.push(s),
                }
            }
            a.vjp_by_label.sort_by_key(|x| std::cmp::Reverse(x.ns));
        });
    }
}
