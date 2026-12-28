//! 勾配伝播 API（`Tape::backward`・`Gradients`）。
//!
//! テープ列（`tape::TapeNode`）を発生順とは逆順に走査し、`grad::vjp()` が返す「ノードごとの
//! 入力側勾配寄与」を入力 `NodeId` へ蓄積する。`vjp()` 自身は寄与を返すだけで蓄積しない
//! という責務境界をここで引き継ぐ（`grad.rs` モジュールコメント参照）。
//!
//! API 形状は `docs/public-api-design.md` §3.1。逆走査・蓄積アルゴリズムは PoC-v2-2 参照実装
//! （`docs/spec/03-poc/poc-v2-2-autodiff/code/rust/src/tape.rs` の `backward()`/`accumulate()`）を
//! f32・`vjp()` ディスパッチ経由の形へ productize したもの。
//!
//! **学習ループでの運用**: `Tape` はステップごとに使い捨てる運用、または `Tape::reset()` で
//! 葉プレフィックスまで切り詰めて再利用する運用のいずれにも対応する（`tape.rs` モジュールコメント
//! 「学習ループでの運用」・`docs/public-api-design.md` §3.1.1）。`reset()` を挟んだ後の
//! `Gradients` は世代番号（`Gradients::epoch`）により無効化される（`Gradients::get` 参照）。

use std::rc::Rc;

use fandhe_ai_tensor_core::buffer::DeviceBuffer;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

use crate::backward_breakdown::{ActiveSink, BackwardPhase, BreakdownSink, NoopSink};
use crate::conv_backward_resident::{ConvBackwardPending, conv2d_backward_resident_finish_many};
use crate::conv_pool_backward_defer::{self, FusedBackwardPending};
use crate::error::AutodiffError;
use crate::grad;
use crate::tape::{NodeId, Op, ResidentResolver, Tape, TapeId};
use crate::var::Var;

/// `Tape::backward` が返す勾配の入れ物。`Var` 単位で `get()` から
/// 引ける（`docs/public-api-design.md` §3.1）。
///
/// ノードごとの勾配を `Option` で保持し、loss から到達しないノードは
/// `None` のまま残す（PoC-v2-2 の「None を zeros 埋め」はしない設計。
/// 未到達ノードの勾配を暗黙に 0 とみなすと、呼び出し側が「そもそも
/// loss に寄与していない」ことと「寄与はあるが偶然 0」を区別できなく
/// なるため、`get()` の戻り値を `Option` のまま伝える）。
#[derive(Debug)]
pub struct Gradients {
    tape_id: TapeId,
    /// `backward_impl` 実行時点の `Tape::epoch()`（#1048）。`Gradients` は
    /// `Tape` を借用しない値のため、`Tape::reset()` をまたいで生存しうる
    /// （`Var<'t>`/`ResidentLeaf<'t>` と異なり借用検査による静的排除が
    /// 効かない）。`get()` がこの値と `var.tape_epoch()` を突き合わせ、
    /// reset 後（別 step）の `Var` に対する古い勾配の誤参照を fail-closed
    /// に拒否する（`tape::Tape::epoch` doc 参照）。
    epoch: u64,
    grads: Vec<Option<Tensor<f32>>>,
    /// この `Gradients` を生んだ backward 呼び出しが resident 勾配経路
    /// （[`ResidentResolver::fill_resident_weight_grad`]）を使った場合、
    /// `resolver.resident_backward_fingerprint()`（`(store_id,
    /// backward_serial, pending 世代)`）をそのまま保持する（resolver を
    /// 使わない素の `Tape::backward` では `None`）。`DeviceParamStore::step` が
    /// この値を「渡された `Gradients` が今回のストア・今回の backward
    /// 呼び出し・**今まさに消費しようとしている pending** の結果で
    /// あること」の検査に使う（`Gradients::get` の `tape_id`／`epoch`
    /// 検査は resident 経由でスキップされる slot には適用されない
    /// ため、この専用フィールドで補う。`Gradients::resident_fingerprint`
    /// doc 参照）。
    resident_fingerprint: Option<(u64, u64, Option<u64>)>,
}

/// host arena（#2104・opt-in 既定 OFF）へ勾配バッファを返す回収点。学習ループでは
/// `Tape` より先に `Gradients` が drop されるため、ここで回収しないと勾配バッファを
/// 取りこぼす。無効時は何もしない。
impl Drop for Gradients {
    fn drop(&mut self) {
        if !fandhe_ai_tensor_core::alloc::is_enabled() {
            return;
        }
        for g in self.grads.iter_mut() {
            if let Some(t) = g.take() {
                fandhe_ai_tensor_core::alloc::recycle_tensor_f32(t);
            }
        }
    }
}

impl Gradients {
    /// `var` に対応する勾配を取得する。`var` が別 `Tape` に属する場合、
    /// または `var` が属する `Tape` が本 `Gradients` 計算後に `reset()`
    /// された場合（#1048。同一 `TapeId` のまま世代だけ進んだ場合を含む）
    /// は `Err(TapeMismatch)`（`Var::matmul` 等のクロステープ検査
    /// 〈`var.rs`〉と同じ契約を世代不一致にも拡張）。backward 実行後に
    /// 同一世代内で追加された `Var`（`node_id()` が `grads.len()` 以上）
    /// や、loss から到達しない `Var` は `Ok(None)`（境界外アクセスで
    /// panic しない。`.claude/rules/coding-rust.md` 本番経路 panic
    /// 禁止方針）。
    pub fn get(&self, var: &Var<'_>) -> Result<Option<&Tensor<f32>>, AutodiffError> {
        if var.tape_id() != self.tape_id {
            return Err(AutodiffError::TapeMismatch);
        }
        if var.tape_epoch() != self.epoch {
            return Err(AutodiffError::TapeMismatch);
        }
        // イシュー #1748: 対象ノードが `requires_grad == false`
        // （`Tape::var_no_grad` の葉・`Var::detach` の葉・それらのみを
        // 祖先に持つ非葉ノード）なら `Err(GradientTrackingDisabled)`。
        // 「loss から未到達」（`Ok(None)`。下の分岐）とは型で区別する
        // ——こちらは「そもそも構造的に勾配を持ちえない」ことを表す。
        if !var.requires_grad() {
            return Err(AutodiffError::GradientTrackingDisabled);
        }
        Ok(self.grads.get(var.node_id().0).and_then(|g| g.as_ref()))
    }

    /// 勾配スロット列（添字 = ノード id。到達しなかったノードは `None`）の読み取り専用
    /// ビュー。`anomaly::backward_detect_anomaly`（イシュー #2671）が非有限勾配を
    /// 走査するための内部用途（`pub(crate)`。公開 API 面には出さず、値は書き換えない）。
    pub(crate) fn grad_slots(&self) -> &[Option<Tensor<f32>>] {
        &self.grads
    }

    /// この `Gradients` を生んだ backward 呼び出しの resident
    /// フィンガープリント（`(store_id, backward_serial)`）を返す。`crate::optim::
    /// device_store::DeviceParamStore::step` 限定の内部検査用途
    /// （`pub(crate)`。公開 API 面には出さない）。
    pub(crate) fn resident_fingerprint(&self) -> Option<(u64, u64, Option<u64>)> {
        self.resident_fingerprint
    }

    /// AMP 常駐 step（`crate::optim::device_store::amp`）
    /// 専用の合成コンストラクタ。unscale 済みのホスト勾配から、通常の
    /// `Tape::backward`／`DeviceParamStore::backward` が返す形と同じ
    /// `Gradients` を組み立てる（`pub(crate)` — `backward_impl` を経由
    /// しない合成値のため公開 API 面には出さない）。
    ///
    /// `resident_fingerprint` は常に `None` に固定する: AMP は
    /// `DeviceParamStore::param_grads_to_host` で resident 経由・host
    /// 経由いずれの勾配も一度ホストへ実体化してから unscale する
    /// （unscale はスケールされた値の除算であり、resident 直接書き込み
    /// slot にも均一に適用する必要があるため）。合成後の `Gradients` を
    /// `DeviceParamStore::step`／`step_adam_impl` へ渡すと、
    /// `resident_filled_slots` は `resident_fingerprint` 不一致により
    /// 常に「resident 経由なし」と判定し、host 経由の単一連結
    /// アップロード経路（`any_resident == false`）を強制する。これは
    /// 「既にホストへ実体化済みの値を再度 device 直接書き込み経路へ
    /// 戻す意味がない」という設計上の意図であり、実装計画 §4.1 の
    /// 「AMP では any_resident を forced false にする」契約そのもの。
    pub(crate) fn synthetic(
        tape_id: TapeId,
        epoch: u64,
        grads: Vec<Option<Tensor<f32>>>,
    ) -> Gradients {
        Gradients {
            tape_id,
            epoch,
            grads,
            resident_fingerprint: None,
        }
    }
}

impl Tape {
    /// `loss` を起点に逆伝播し、各ノードへ流入した勾配を `Gradients` へ
    /// まとめて返す。
    ///
    /// 処理は「①クロステープ検査 → ②シード設定 → ③逆走査 → ④蓄積」の
    /// 順（`var.rs` の forward 演算メソッドと対になる構成）。
    ///
    /// **非スカラー loss のセマンティクス**: `loss` が非スカラー
    /// （shape が `[]` でない）の場合、シードは全要素 1 の同 shape
    /// テンソルとする。これは `sum(loss).backward()` と数学的に等価な
    /// 「暗黙の総和射影」であり、エラーにはしない安全側の全域定義
    /// （PyTorch の `Tensor.backward()` がスカラー以外に `gradient`
    /// 引数を要求してエラーにするのとは異なるが、本 API は
    /// `docs/public-api-design.md` §3.1 が `gradient` 引数を持たない
    /// 単純形として確定させているため、全域で定義可能なこの意味論を
    /// 採用する）。
    pub fn backward(&self, loss: &Var<'_>) -> Result<Gradients, AutodiffError> {
        self.backward_impl(loss, None)
    }

    /// 同一 `Tape` 上で `loss` を逆伝播し、その結果を既存の `into`
    /// （同一世代の `Gradients`）へ**加算**する。
    ///
    /// PyTorch の「同一パラメータに対し `loss.backward()` を複数回
    /// 呼ぶと `.grad` に加算される」契約（勾配蓄積によるマイクロ
    /// バッチ・複数損失の学習）の opt-in 版。素の [`Tape::backward`]
    /// は呼び出しごとに独立した `Gradients` を返す。本メソッドは
    /// 利用者が合成先（`into`）を明示したときにのみ蓄積する（`docs/
    /// autodiff-retain-graph-accumulate-decision.md` §2.2）。
    ///
    /// 処理順序（原子的マージ。途中の `Err` は `into` を無変更のまま
    /// 返す）:
    /// 1. `loss` が別 `Tape` に属する、または `into` が別 `Tape`／別
    ///    世代（`Tape::reset` をまたいだ）のものなら `Err(TapeMismatch)`。
    /// 2. `into` が resident 勾配経路（[`Tape::backward_device_param_
    ///    store`] 相当。facade 経由）由来（`resident_fingerprint`
    ///    が `Some`）なら `Err(Backward)`。`DeviceParamStore::step` は
    ///    fingerprint で「今回の backward の結果そのもの」であることを
    ///    検証するため、蓄積結果を渡すとその契約が壊れる
    ///    （`Gradients::resident_fingerprint` doc 参照）。
    /// 3. `self.backward_impl(loss, None)` で新規 `Gradients`
    ///    （`fresh`）を完全に計算する（ここで `Err` なら `into` は
    ///    無変更のまま返す）。
    /// 4. `into.grads` と `fresh.grads` を要素ごとに合算した新しい
    ///    `Vec` を組み立て、**全要素の合算に成功してから** `into` へ
    ///    書き戻す（部分適用を作らない）。同一 fan-out 経路の合算と
    ///    同じ `grad::vjp_elementwise_add`（クレート非公開項目のため
    ///    リンクにはしない）を使うため、加算自体の数値契約は
    ///    `backward.rs::accumulate` と同一。
    pub fn backward_accumulate(
        &self,
        loss: &Var<'_>,
        into: &mut Gradients,
    ) -> Result<(), AutodiffError> {
        if loss.tape_id() != self.id {
            return Err(AutodiffError::TapeMismatch);
        }
        if into.tape_id != self.id || into.epoch != self.epoch() {
            return Err(AutodiffError::TapeMismatch);
        }
        if into.resident_fingerprint.is_some() {
            return Err(AutodiffError::Backward(
                "resident 経路（DeviceParamStore::backward）由来の Gradients は \
                 backward_accumulate の蓄積先にできない（fingerprint 契約と衝突する）"
                    .into(),
            ));
        }

        let fresh = self.backward_impl(loss, None)?;
        into.grads = merge_gradient_vecs(self.ops(), &into.grads, &fresh.grads)?;
        Ok(())
    }

    /// [`Tape::backward`] のデバイス常駐対応版（イシュー #1022）。
    /// `resolver`（`fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore` が実装する [`ResidentResolver`]）を
    /// `grad::vjp` へスレッドし、`Op::LinearResident` の VJP が
    /// weight のデバイスバッファを取得できるようにする。
    /// `DeviceParamStore::backward`（`optim::device_store`）からのみ
    /// 呼ばれる（`tape::Op::LinearResident` doc 参照）。
    pub(crate) fn backward_with_resident(
        &self,
        loss: &Var<'_>,
        resolver: &dyn ResidentResolver,
    ) -> Result<Gradients, AutodiffError> {
        self.backward_impl(loss, Some(resolver))
    }

    /// `backward`／`backward_with_resident` の共通実装（イシュー #1022 で
    /// `resolver` 引数を追加する形へ整理）。
    fn backward_impl(
        &self,
        loss: &Var<'_>,
        resolver: Option<&dyn ResidentResolver>,
    ) -> Result<Gradients, AutodiffError> {
        if loss.tape_id() != self.id {
            return Err(AutodiffError::TapeMismatch);
        }
        // イシュー #1748: `loss` 自身が `requires_grad == false`
        // （`Tape::var_no_grad`／`Var::detach` の葉、またはそれらのみを
        // 祖先に持つノード）なら、逆伝播できる追跡対象の祖先を持たない
        // ため即座に `Err` とする。`materialize_fallible`（次のブロック。
        // 未実体化なら実体化が走る）より**前**に検査することで、
        // 追跡なし loss の拒否のために不要な実体化を走らせない
        // （`TapeNode::requires_grad` doc 参照）。
        if !loss.requires_grad() {
            return Err(AutodiffError::Backward(
                "loss は勾配追跡対象の祖先を持たない（起点ノードの requires_grad が false。\
                 var_no_grad／detach の葉のみで構成されている）"
                    .into(),
            ));
        }

        // 診断が無効なら `NoopSink` へ単相化し、走査は従来と同じ命令列になる。
        if crate::backward_breakdown::is_enabled() {
            self.backward_run(loss, resolver, ActiveSink::new())
        } else {
            self.backward_run(loss, resolver, NoopSink)
        }
    }

    /// `backward_impl` の走査本体。`sink` は段別計測の差し込み口（意味論は変えない）。
    fn backward_run<S: BreakdownSink>(
        &self,
        loss: &Var<'_>,
        resolver: Option<&dyn ResidentResolver>,
        mut sink: S,
    ) -> Result<Gradients, AutodiffError> {
        let m_seed = sink.mark();
        // `backward` はノードを追加しないため、`n` は事前に確定して
        // よい。activation checkpointing の再解放（`release_checkpoints_ending_at`）が
        // 逆走査の途中で `self.nodes.borrow_mut()` を要求するため、借用は**反復ごとに
        // 取得しその反復内で drop する**（`RefCell` の二重可変借用 panic を避ける。
        // `docs/autodiff-checkpoint-design.md` §3.1 点 4・`Tape::
        // release_checkpoints_ending_at` doc 参照）。
        let n = self.nodes.borrow().len();

        let mut grads: Vec<Option<Tensor<f32>>> = vec![None; n];
        // `loss` 自身が forward 記録済みの未実体化ノード（elementwise の
        // 遅延グラフの末端）である場合に備え、`materialize_fallible`
        // （層 1）経由で shape を読む（TASK-12.1d・#164）。
        let loss_shape = {
            let nodes = self.nodes.borrow();
            crate::tape::materialize_fallible(&nodes, self.ops(), loss.node_id())?
                .shape()
                .to_vec()
        };
        // `loss_shape` は既に構築済みの `loss.value`（同 shape のテンソル）から
        // 取得しているため、現行の `tensor-core` 実装では本分岐は到達不能
        // （同 shape での `full()` が失敗する経路が存在しない）。ただし
        // `backward()` は `Result<Gradients, AutodiffError>` を返す設計であり、
        // 契約違反時に「エラーを返さず loss 自身の値を誤って seed に使う」
        // フォールバックは値中立でない（`eval.rs` の値中立フォールバック方針に
        // 反する）。将来の `tensor-core` 実装変更で到達可能になった場合に備え、
        // `debug_assert!` + 暗黙の誤った値ではなく `Err` を返す安全側の実装とする。
        let seed = Tensor::full(&loss_shape, 1.0f32).map_err(|err| {
            AutodiffError::Backward(format!(
                "loss 自身の shape でのシードテンソル構築に失敗した（契約違反）: {err}"
            ))
        })?;
        grads[loss.node_id().0] = Some(seed);
        sink.end(BackwardPhase::LossSeed, m_seed);

        // 発生順とは逆順に走査する（Wengert list の逆伝播。PoC-v2-2の
        // `backward()` と同じ順序）。各ノードの `grads[id]` が `None`
        // のままなら loss から到達しない部分グラフであり、その先の
        // 入力ノードへは勾配を流さない（伝播スキップ）。
        let mut defer = self.defer_state(resolver.is_none(), n);
        for id in (0..n).rev() {
            if let Some(d) = defer.as_mut()
                && self.defer_gate(d, id, &mut grads, resolver, &mut sink)?
            {
                continue;
            }
            self.backward_step(id, &mut grads, resolver, &mut sink, defer.as_mut())?;
        }
        if let Some(d) = defer.as_mut() {
            self.flush_deferred(d, &mut grads, resolver, &mut sink)?;
        }

        let m_fin = sink.mark();
        let result = Gradients {
            tape_id: self.id,
            epoch: self.epoch(),
            grads,
            // `resolver` が `Some` のときのみフィンガープリントを焼き込む
            // （`resolver.resident_backward_fingerprint()` は「今回の
            // 走査で resident 経由の書き込みがあったなら、その識別子」
            // を返す。resolver 自体を使わない素の `Tape::backward` では
            // `resolver` が `None` のため必ず `None` になる）。
            resident_fingerprint: resolver.and_then(|r| r.resident_backward_fingerprint()),
        };
        sink.end(BackwardPhase::Finalize, m_fin);
        sink.finish();
        Ok(result)
    }

    /// ノード `id` 1 個ぶんの逆伝播（勾配の取り出し→hook→VJP→蓄積→checkpoint 再解放）。
    ///
    /// `defer` が `Some` のとき、`Op::Conv2d` と `Op::Conv1dReluAddMax` は積む段だけを行い寄与を保留へ回す。
    fn backward_step<S: BreakdownSink>(
        &self,
        id: usize,
        grads: &mut [Option<Tensor<f32>>],
        resolver: Option<&dyn ResidentResolver>,
        sink: &mut S,
        mut defer: Option<&mut DeferState>,
    ) -> Result<(), AutodiffError> {
        // `grads[id]` は `Gradients::get()` が返す最終値そのものの
        // ため `take()` せず複製する（各ノードは逆走査で高々 1 回
        // しか処理しないが、値自体は結果として保持し続ける必要が
        // ある。取り除くと非葉ノードの `get()` が常に `None` になる）。
        let m_up = sink.mark();
        let upstream_opt = grads[id].clone();
        let Some(upstream) = upstream_opt else {
            // 勾配未到達（loss から辿れない部分グラフ）でも、`id` が
            // いずれかの checkpoint 区間の `lo` に一致する場合は
            // 当該区間の再解放を行う必要がある。
            // 区間内で最初に push されたノード
            // （`lo`）が loss への勾配経路上にない場合（区間内の
            // 使い捨て中間値や `checkpoint_from` の介在ノードが
            // `lo` に来るケース）でも「backward が区間を離れたら
            // 再び捨てる」契約（`docs/autodiff-checkpoint-design.md`
            // §3.1 点 4）を成立させるため、`continue` より前に
            // 呼ぶ（下の通常経路と同じ呼び出しを重複させず一本化
            // する）。
            self.release_checkpoints_ending_at(id)?;
            sink.end(BackwardPhase::UnreachedSkip, m_up);
            return Ok(());
        };
        sink.end(BackwardPhase::UpstreamClone, m_up);
        // backward hook の発火（イシュー #2586・設計記録
        // `docs/autodiff-forward-backward-hooks-design.md` §5.2・§5.5）。
        // 勾配確定の直後・`grad::vjp` の前。登録簿・`nodes` のいずれの借用も
        // 保持せずに呼ぶ（`backward_hooks_for` が `Arc` を複製して返す）。
        // 同一ノード内は登録順、最初の `Err` で打ち切って伝播する。
        // 未到達ノード（上の `continue` 側）では発火しない。
        let m_hook = sink.mark();
        for hook in self.backward_hooks_for(id) {
            hook(&upstream)?;
        }
        sink.end(BackwardPhase::Hooks, m_hook);
        // 本反復専用の借用（ブロック末で drop）。ノード自身の
        // forward 値（`out_value`）を層 1（fallible）経由で実体化
        // する。当該ノードが elementwise の遅延グラフ末端、または
        // checkpoint 解放済み（イシュー #1624）の場合に備える
        // （TASK-12.1d・#164。`Var::value()`〈層 2〉は呼ばず、
        // `Unsupported` 以外の失敗は `?` で伝播する）。
        let contributions = {
            let nodes = self.nodes.borrow();
            let node = &nodes[id];
            // VJP が自ノードの出力値を読まない Op は実体化せずプレースホルダを渡す
            // （`Op::vjp_reads_out_value`）。`ResidentLeaf` はホスト値を持たないため
            // 常に実体化しない。poison 検査だけは従来どおり行う。
            let m_mat = sink.mark();
            let node_value = if matches!(node.op, Op::ResidentLeaf { .. }) {
                Tensor::scalar(f32::NAN)
            } else if !node.op.vjp_reads_out_value() && skip_out_value_enabled() {
                crate::tape::ensure_not_poisoned(&nodes, NodeId(id))?;
                Tensor::scalar(f32::NAN)
            } else {
                crate::tape::materialize_fallible(&nodes, self.ops(), NodeId(id))?.clone()
            };
            sink.end(BackwardPhase::NodeMaterialize, m_mat);
            let m_vjp = sink.mark();
            let begun = match defer.as_deref_mut() {
                Some(d) => {
                    if let Some(p) = conv_pool_backward_defer::begin(
                        &node.op,
                        &nodes,
                        self.ops(),
                        &upstream,
                        |input| d.shared_x(input),
                    )? {
                        d.push(&nodes, id, p.targets, DeferredWork::Fused(p));
                        self.ops().submit_device_work()?;
                        grad::ConvBegin::Composite(Vec::new())
                    } else {
                        grad::conv2d_begin_for_backward(&node.op, &nodes, self.ops(), &upstream)?
                    }
                }
                None => grad::ConvBegin::NotConv,
            };
            let contributions = match begun {
                grad::ConvBegin::Deferred(targets, pending) => {
                    if let Some(d) = defer.as_deref_mut() {
                        d.push(&nodes, id, targets, DeferredWork::Conv(targets, *pending));
                        // 積んだ分を待たずに投入し、次の分岐のホスト処理と GPU 実行を重ねる。
                        self.ops().submit_device_work()?;
                    }
                    Vec::new()
                }
                grad::ConvBegin::Composite(c) => c,
                grad::ConvBegin::NotConv => grad::vjp(
                    &node.op,
                    &node_value,
                    &upstream,
                    &nodes,
                    self.ops(),
                    resolver,
                    // 差分対象テープ自身（`self`）の `id`／`epoch()` を resident 経路
                    // の由来検証用にスレッドする（`grad::vjp` doc 参照）。
                    self.id,
                    self.epoch(),
                )?,
            };
            sink.end_vjp(&node.op, m_vjp);
            contributions
        };
        // イシュー #1748: `requires_grad == false` のノードへの寄与は
        // `accumulate` へ渡さず捨てる（PyTorch が `requires_grad=False`
        // の葉へ勾配を蓄積しないのと同じ意味論）。`grads[target]` は
        // `None` のまま残るため、`target` を主ループが処理する反復
        // （`for id in (0..n).rev()`）では `let Some(upstream) = ..
        // else { ...; continue; }` に乗って VJP 自体もスキップされ、
        // checkpoint 帳簿（`release_checkpoints_ending_at`）は既存の
        // 未到達分岐がそのまま処理する。`nodes` を再借用する
        // （直前のブロックで `Ref` は既に drop 済みのため二重借用に
        // ならない）。
        if let Some(d) = defer {
            // 保留中の寄与は元の順序で先に入れる（f32 加算は結合順に依存する）。
            if contributions.iter().any(|(t, _)| d.is_dirty(*t)) {
                self.flush_deferred(d, grads, resolver, sink)?;
            }
        }
        self.accumulate_contributions(grads, contributions, sink)?;
        // activation checkpointing（イシュー #1624）の再解放:
        // 上のブロックで `nodes`（`Ref`）は既に drop 済みのため、
        // ここで `self.nodes.borrow_mut()`（`Tape::
        // release_checkpoints_ending_at` 内部）を呼んでも二重借用
        // panic にならない。`id` がいずれかの登録済み区間の `lo`
        // と一致する場合のみ実際の解放が起きる（該当なしなら
        // no-op）。
        let m_rel = sink.mark();
        self.release_checkpoints_ending_at(id)?;
        sink.end(BackwardPhase::CheckpointRelease, m_rel);
        Ok(())
    }

    /// 寄与を `requires_grad` で絞って蓄積する（`requires_grad == false` の行き先は捨てる）。
    fn accumulate_contributions<S: BreakdownSink>(
        &self,
        grads: &mut [Option<Tensor<f32>>],
        contributions: Vec<(NodeId, Tensor<f32>)>,
        sink: &mut S,
    ) -> Result<(), AutodiffError> {
        let nodes = self.nodes.borrow();
        for (target, contribution) in contributions {
            let m_filter = sink.mark();
            let tracked = nodes[target.0].requires_grad;
            sink.end(BackwardPhase::RequiresGradFilter, m_filter);
            if !tracked {
                continue;
            }
            let phase = if grads[target.0].is_some() {
                BackwardPhase::AccumulateAdd
            } else {
                BackwardPhase::AccumulateMove
            };
            let m_acc = sink.mark();
            accumulate(self.ops(), grads, target, contribution)?;
            sink.end(phase, m_acc);
        }
        Ok(())
    }

    /// 読み戻しを遅らせてよい走査なら保留状態を作る。
    ///
    /// resolver なし・conv の常駐 backward を使えるバックエンド・hook も checkpoint も無いときだけ。
    /// hook の発火位置と checkpoint の解放位置（id 降順の境界契約）を動かさないための条件。
    fn defer_state(&self, no_resolver: bool, n: usize) -> Option<DeferState> {
        let enabled = no_resolver
            && crate::conv_backward_resident::defer_enabled()
            && self.ops().conv2d_backward_prefers_resident()
            && !self.has_backward_hooks()
            && !self.has_registered_checkpoints();
        enabled.then(|| DeferState::new(n))
    }

    /// 保留中の勾配へ触れるノードの前処理。`true` ならこのノードの処理を保留した。
    ///
    /// - 勾配が未確定の view は保留する（入力側も未確定になる）。
    /// - view 以外の未確定ノード、または未確定の行き先を持つ `Conv2d` の前では先に読み戻す。
    /// - 融合 Op は、行き先へ流れる view を保留しているときだけ先に読み戻す。
    fn defer_gate<S: BreakdownSink>(
        &self,
        d: &mut DeferState,
        id: usize,
        grads: &mut [Option<Tensor<f32>>],
        resolver: Option<&dyn ResidentResolver>,
        sink: &mut S,
    ) -> Result<bool, AutodiffError> {
        if d.pending.is_empty() && d.parked.is_empty() {
            return Ok(false);
        }
        let (park, flush) = {
            let nodes = self.nodes.borrow();
            let node = &nodes[id];
            if d.is_dirty(NodeId(id)) {
                if node.op.is_view() {
                    d.park(&nodes, id);
                    (true, false)
                } else {
                    (false, true)
                }
            } else if let Op::Conv2d {
                input,
                weight,
                bias,
                ..
            } = &node.op
            {
                let hit = [Some(*input), Some(*weight), *bias]
                    .into_iter()
                    .flatten()
                    .any(|t| d.is_dirty(t));
                (false, hit)
            } else if let Op::Conv1dReluAddMax {
                input,
                weight,
                bias,
                ..
            } = &node.op
            {
                // 保留中の寄与どうしは作成順に入るが、保留した view の寄与はその後になる。
                let hit = [Some(*input), Some(*weight), *bias]
                    .into_iter()
                    .flatten()
                    .any(|t| d.parked_feeds(&nodes, t));
                (false, hit)
            } else {
                (false, false)
            }
        };
        if flush {
            self.flush_deferred(d, grads, resolver, sink)?;
        }
        Ok(park)
    }

    /// 保留した conv・融合 Op の読み戻しをまとめ、寄与を作成順に蓄積してから、
    /// 保留した view を id 降順で処理し直す。
    ///
    /// 完了待ちは種類ごとに 1 回。待ちの時間は先頭のノードのラベルへ足す（回数は増やさない）。
    fn flush_deferred<S: BreakdownSink>(
        &self,
        d: &mut DeferState,
        grads: &mut [Option<Tensor<f32>>],
        resolver: Option<&dyn ResidentResolver>,
        sink: &mut S,
    ) -> Result<(), AutodiffError> {
        let pending = std::mem::take(&mut d.pending);
        let parked = std::mem::take(&mut d.parked);
        d.clear_dirty();
        if let Some(first) = pending.first().map(|p| p.node) {
            let m = sink.mark();
            let (mut order, mut convs, mut fused) = (Vec::new(), Vec::new(), Vec::new());
            for p in pending {
                match p.work {
                    DeferredWork::Conv(targets, c) => {
                        order.push(Some(targets));
                        convs.push(c);
                    }
                    DeferredWork::Fused(f) => {
                        order.push(None);
                        fused.push(f);
                    }
                }
            }
            let mut convs = conv2d_backward_resident_finish_many(self.ops(), convs)?.into_iter();
            let mut fused = conv_pool_backward_defer::finish_many(self.ops(), fused, |id| {
                grads[id.0].is_none()
            })?
            .into_iter();
            {
                let nodes = self.nodes.borrow();
                sink.end_vjp_extra(&nodes[first].op, m);
            }
            for conv_targets in order {
                let contributions = match conv_targets {
                    Some(t) => convs
                        .next()
                        .map(|r| grad::conv2d_resident_contributions(t, r)),
                    None => fused.next(),
                };
                let contributions = contributions.ok_or_else(|| {
                    AutodiffError::Backward("保留した逆伝播の読み戻しが足りない".into())
                })?;
                self.accumulate_contributions(grads, contributions, sink)?;
            }
        }
        for id in parked {
            self.backward_step(id, grads, resolver, sink, None)?;
        }
        Ok(())
    }
}

/// 積んだ逆伝播（読み戻し待ち）の中身。
enum DeferredWork {
    Conv(grad::ConvTargets, ConvBackwardPending),
    Fused(FusedBackwardPending),
}

/// 積んだノード 1 個（読み戻し待ち）。
struct Deferred {
    node: usize,
    work: DeferredWork,
}

/// conv・融合 Op の逆伝播の読み戻しを遅らせる走査の保留状態（`backward_run` のローカル。`Tape` へは持たせない）。
///
/// - `dirty[i]`: ノード `i` の勾配が、保留中の寄与を足すまで確定しない。
/// - `parked`: 勾配が未確定のため処理を後回しにした view（id 降順）。
struct DeferState {
    pending: Vec<Deferred>,
    parked: Vec<usize>,
    dirty: Vec<bool>,
}

impl DeferState {
    fn new(n: usize) -> Self {
        Self {
            pending: Vec::new(),
            parked: Vec::new(),
            dirty: vec![false; n],
        }
    }

    fn is_dirty(&self, id: NodeId) -> bool {
        self.dirty.get(id.0).copied().unwrap_or(false)
    }

    /// 勾配を追跡するノードだけを未確定にする。
    fn mark(&mut self, nodes: &[crate::tape::TapeNode], id: NodeId) {
        if let (Some(flag), Some(node)) = (self.dirty.get_mut(id.0), nodes.get(id.0)) {
            *flag |= node.requires_grad;
        }
    }

    fn clear_dirty(&mut self) {
        self.dirty.fill(false);
    }

    fn push(
        &mut self,
        nodes: &[crate::tape::TapeNode],
        node: usize,
        targets: grad::ConvTargets,
        work: DeferredWork,
    ) {
        for t in [Some(targets.input), Some(targets.weight), targets.bias]
            .into_iter()
            .flatten()
        {
            self.mark(nodes, t);
        }
        self.pending.push(Deferred { node, work });
    }

    /// 保留中の融合 Op が同じ入力ノードを読んでいれば、送り済みの入力を返す。
    fn shared_x(&self, input: NodeId) -> Option<Rc<DeviceBuffer<f32>>> {
        self.pending.iter().find_map(|p| match &p.work {
            DeferredWork::Fused(f) if f.targets.input == input => Some(f.x_dev.clone()),
            _ => None,
        })
    }

    /// 保留した view のどれかが `target` へ寄与するか。
    fn parked_feeds(&self, nodes: &[crate::tape::TapeNode], target: NodeId) -> bool {
        let mut hit = false;
        for node in self.parked.iter().filter_map(|&p| nodes.get(p)) {
            node.op.for_each_input(|i| hit |= i == target);
        }
        hit
    }

    fn park(&mut self, nodes: &[crate::tape::TapeNode], id: usize) {
        self.parked.push(id);
        if let Some(node) = nodes.get(id) {
            node.op.for_each_input(|i| self.mark(nodes, i));
        }
    }
}

/// 同一入力ノードへ複数経路から流入した勾配を合算する（PoC-v2-2
/// `accumulate()` 相当）。初回流入は `Some` を差し込むだけ、2 回目以降
/// は既存値と合算する。
///
/// fan-out（同一ノードが複数の下流ノードから
/// 勾配を受け取る）で発生する同 shape 加算を、`grad::ELEMENTWISE_VJP_
/// VIA_BACKEND_OPS` が `true` の場合は `ops.add`（forward の `Var::add`
/// と同じ CPU 並列／CUDA／Metal カーネル経由）で計算する
/// （`grad::vjp_elementwise_add` 経由。`.claude/rules/coding-rust.md`
/// 「バックエンド間数値一致は複合判定」の対象外＝両者とも単一 IEEE
/// 加算で bit 同一）。フォールバックは `crate::eval::add`（ホスト逐次
/// 参照実装。ゲート `false` 時・`BackendError::Unsupported` 時の経路。
/// `grad::vjp_elementwise_add` doc 参照）。
/// [`Tape::backward_accumulate`] 用のマージ本体。`existing`（`into` の
/// 現在値）と `fresh`（今回の backward 結果）を index ごとに合算した
/// 新しい `Vec` を返す（`into` 自体はまだ書き換えない——呼び出し元が
/// 全体の成功を確認してから代入することで、途中の `Err` で `into` が
/// 半端に更新される事故を防ぐ）。
///
/// 片方のみ `Some` の場合は複製、両方 `None` の場合は `None` のまま。
/// `fresh` は同一世代内で `existing` 生成後にノードが追加された場合
/// でも `existing` より短くなることはない（`Tape::reset` を挟まない
/// 限りノード数は単調増加。`Tape::len` 参照）が、`existing` 側が
/// `fresh` より短い可能性に備え、添字越えで panic しない `get()`
/// ベースの走査にする（`.claude/rules/coding-rust.md` 本番経路 panic
/// 禁止方針）。
fn merge_gradient_vecs(
    ops: &dyn BackendOps,
    existing: &[Option<Tensor<f32>>],
    fresh: &[Option<Tensor<f32>>],
) -> Result<Vec<Option<Tensor<f32>>>, AutodiffError> {
    let n = existing.len().max(fresh.len());
    let mut merged: Vec<Option<Tensor<f32>>> = Vec::with_capacity(n);
    for i in 0..n {
        let a = existing.get(i).and_then(|g| g.as_ref());
        let b = fresh.get(i).and_then(|g| g.as_ref());
        let combined = match (a, b) {
            (Some(a), Some(b)) => Some(grad::vjp_elementwise_add(ops, a, b)?),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        merged.push(combined);
    }
    Ok(merged)
}

fn accumulate(
    ops: &dyn BackendOps,
    grads: &mut [Option<Tensor<f32>>],
    target: NodeId,
    contribution: Tensor<f32>,
) -> Result<(), AutodiffError> {
    match grads[target.0].take() {
        Some(existing) => {
            grads[target.0] = Some(grad::vjp_elementwise_add(ops, &existing, &contribution)?);
        }
        None => {
            grads[target.0] = Some(contribution);
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static SKIP_OUT_VALUE_MATERIALIZE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// 出力値の実体化省略が有効か。本番ビルドでは常に `true`。
#[cfg(test)]
fn skip_out_value_enabled() -> bool {
    SKIP_OUT_VALUE_MATERIALIZE.with(|c| c.get())
}

#[cfg(not(test))]
#[inline(always)]
fn skip_out_value_enabled() -> bool {
    true
}

/// テスト用: 省略を一時的に無効化する（Drop で復帰）。
#[cfg(test)]
pub(crate) struct SkipOutValueOffGuard(bool);

#[cfg(test)]
impl SkipOutValueOffGuard {
    pub(crate) fn new() -> Self {
        Self(SKIP_OUT_VALUE_MATERIALIZE.with(|c| c.replace(false)))
    }
}

#[cfg(test)]
impl Drop for SkipOutValueOffGuard {
    fn drop(&mut self) {
        SKIP_OUT_VALUE_MATERIALIZE.with(|c| c.set(self.0));
    }
}
