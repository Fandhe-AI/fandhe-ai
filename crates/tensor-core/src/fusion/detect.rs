//! elementwise 連鎖検出（融合判定）アルゴリズム。
//!
//! `docs/fusion-graph-design.md` §6.1 のスコープ: §2（グラフ表現・ノード種別・メタデータ・fan-out）を用いて、
//! 融合可能連鎖（elementwise のみで閉じた 4〜6 段の連結成分）を検出する。`graph.rs` の [`FusionGraph`] を
//! 読み取り専用で走査するのみで、グラフを変更せずグローバル状態も持たない**副作用なしの純関数**
//! （`dispatch::select_gemm_kernel` と同じ決定性の方針。設計書 §3.4）。
//!
//! [`FusionPlan`]（融合カーネル生成向け公開 DTO）とカーネル実行（`BackendOps::run_fused`）は本モジュールの
//! 範囲外（設計書 §6.1）。本モジュールは「融合すべきか・どこまでか」の判定結果（[`FusionDecision`]）のみを返す。

use super::graph::{FusionGraph, FusionGraphError, FusionNodeId, FusionOp};
use crate::dispatch::DType;

/// elementwise 連鎖長の上限（「4〜6 段程度」の上限値。PoC-9 `ew6` 実測と整合。設計書 §3.2 (d)）。
///
/// 連鎖がこの段数に達すると、それより深いノードへの走査を打ち切り、打ち切り位置のノードの入力を
/// 外部入力（葉）として扱う（`detect_fusion` のドキュメント参照）。実装判断の定数で、
/// 変更にユーザー承認は要さない（実測で見直し可能）。
///
/// 単一真実源: `detect_fusion` に加え `fandhe_ai_autodiff::tape::Tape::push_lazy` の push 時上限適用
/// （設計書 §3.5.4）からも参照され、`crate::fusion::mod.rs` の `pub use` 経由でクレートルート
/// （`fandhe_ai_tensor_core::MAX_FUSED_CHAIN_LEN`）から公開する。遅延評価経路側で同名の定数を再定義しないこと。
///
/// 本定数は **elementwise ノード数のみ**（`FusionOp::is_elementwise()` を満たすノード）に適用し、
/// reduction・broadcast は含まない。softmax パターン（`Max → Broadcast → Sub → Exp → Sum → Broadcast → Div`
/// の 7 ノード）は elementwise が 3 個のため全 7 ノードが単一セグメントに収まる
/// （reduction／broadcast は行スカラー 1 個分のレジスタしか使わず、レジスタ圧のコスト構造が異なる）。
/// 総ノード数の暴走防止は [`MAX_FUSED_SEGMENT_NODES`] が担う。
pub const MAX_FUSED_CHAIN_LEN: usize = 6;

/// 融合セグメントの総ノード数上限。
///
/// [`MAX_FUSED_CHAIN_LEN`] は elementwise ノード数のみに適用されるため、reduction／broadcast を含めた
/// 総数の暴走を防ぐ決定的な打ち切り上限（挿入前判定。`MAX_FUSED_CHAIN_LEN` と同じパターン）。
/// `2 × MAX_FUSED_CHAIN_LEN` は、RMSNorm・softmax のように reduction/broadcast が elementwise と
/// 概ね同数以下で交互に現れる典型パターンを 1 セグメントに収めるための実装判断の定数で、
/// ガードレール閾値ではなく承認は要さない（実測で見直し可能）。
pub const MAX_FUSED_SEGMENT_NODES: usize = 2 * MAX_FUSED_CHAIN_LEN;

/// 融合セグメント成立に要する最小 elementwise ノード数。
///
/// 初期スコープ「elementwise 演算連鎖（4〜6 段程度）」（`docs/fusion-graph-design.md` §1・
/// `docs/spec/05-tasks.md:370`）の下限側に合わせ、[`MAX_FUSED_CHAIN_LEN`] と対になる下限値として 4 を要求する。
/// 2〜3 段の短い連鎖はカーネル呼び出し削減効果が小さく PoC-9 実測の対象外のため、非融合フォールバックとする。
pub(crate) const MIN_FUSED_CHAIN_LEN: usize = 4;

/// [`detect_fusion`] が融合しないと判定した理由。呼び出し側がフォールバック経路を判別できるよう、
/// `Fallback` の中身を理由付き enum として持たせる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FallbackReason {
    /// 走査の起点（root）自体が elementwise 5 演算ではない
    /// （`Input`／`Gemm`／`Sum`／`Max`）。`detect_fusion` は融合境界
    /// ノードそのものを起点に呼ばれるべきではなく、呼び出し側の
    /// 呼び出し方の誤りを表す（設計書 §3.2 (a)(b) の境界ノードは
    /// セグメントに含めない方針の裏返し）。
    RootNotElementwise,
    /// セグメント内に `contiguous == false`（transpose／broadcast view）
    /// のノードを検出した（設計書 §2.3・§3.2 (e)）。
    NonContiguous,
    /// セグメント内に `dtype != F32` のノードを検出した（`BackendOps`
    /// が f32 固定スコープであることに対応する防御的判定。設計書 §2.1）。
    UnsupportedDtype,
    /// 検出された elementwise 連結成分のノード数が [`MIN_FUSED_CHAIN_LEN`]
    /// 未満（融合効果のない単一ノード等）。
    ChainTooShort,
}

/// 検出された融合可能セグメント（設計書 §6.1。`FusionPlan::from_graph` 相当が読む中間結果）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FusionSegment {
    /// セグメントに含まれる elementwise ノード ID（発生順＝トポロジカル
    /// 順に昇順ソート済み）。
    pub(crate) nodes: Vec<FusionNodeId>,
    /// セグメント外部から読み込む葉ノード ID（外部入力。`Input`・融合
    /// 境界ノード〈`Gemm`／`Sum`／`Max`〉・連鎖長上限による打ち切り位置
    /// の入力のいずれか。昇順ソート済み・重複なし）。
    pub(crate) leaves: Vec<FusionNodeId>,
    /// 走査の起点（セグメントの出力ノード）。
    pub(crate) root: FusionNodeId,
}

/// [`detect_fusion`] の判定結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FusionDecision {
    /// 融合可能: 検出されたセグメントを返す。
    Fuse(FusionSegment),
    /// 融合不能: 理由を返す（セグメント全体が非融合フォールバックとなり、`ops` の per-op メソッドを
    /// 記録順に逐次呼び出す経路〈設計書 §2.5〉へ委ねられる想定）。
    Fallback(FallbackReason),
}

/// `root` を出力とする融合可能な elementwise／reduction 連鎖を検出する
/// （設計書 §3.2 の実体化条件・§6.1。reduction〈`Sum`／`Max`〉もセグメントへ組み込める）。
///
/// # アルゴリズム
///
/// 入力 ID は常に自ノードより小さい（`FusionGraph::push` の不変条件）ため、`root.0` から `0` への降順の
/// 線形スキャンで参照済みノードを先に処理できる（探索順の非決定性がなく、純関数・決定的）。
/// 状態は到達可能集合 `reachable`（初期値 `{root}`）、セグメント軸 `segment_axis`
/// （`Option<Option<usize>>`。外側 `None` は reduction／broadcast 未到達）、`elementwise_count`。
///
/// - elementwise: `dtype != F32` または `contiguous == false` なら走査全体を打ち切って [`FusionDecision::Fallback`]
///   （設計書 §3.2 (e)）。`elementwise_count` が [`MAX_FUSED_CHAIN_LEN`]、総数が [`MAX_FUSED_SEGMENT_NODES`] に
///   達していれば追加も展開もせず打ち切り境界（後段で葉）にする。判定は `included` へ挿入する**前**に行う
///   （fan-in で同一ノードが複数経路から `reachable` に入りうるため）。
/// - reduction（`Sum`／`Max`）・`Broadcast`: 同じ `dtype`／`contiguous` 検査を受ける。最初に到達したノードの `dim` が
///   セグメント軸を確定し（降順走査のため softmax では `Broadcast` が先）、一致し総数が上限未満なら組み込む
///   （`elementwise_count` は加算しない）。**不一致なら境界ノードとして葉になる**（軸が異なる連鎖は分断）。
/// - `Gemm`・`Input`: 展開せず葉として扱う。ただし `dtype`／`contiguous` 違反は境界ノードでも打ち切り対象。
/// - 走査後、セグメントが参照する入力のうち含まれないものを葉として集約する（重複除去・昇順）。
///   総数が [`MIN_FUSED_CHAIN_LEN`] 未満なら [`FallbackReason::ChainTooShort`]。
///
/// root は elementwise のみ許可（reduction root は [`FallbackReason::RootNotElementwise`]。RMSNorm／softmax の
/// 実用セグメントは elementwise で終端する）。fan-out は融合不能条件にしない（設計書 §2.4）。
///
/// # エラー
///
/// `root` が範囲外なら [`FusionGraphError::NodeIdOutOfRange`]（`FusionGraph::node` に一元化した検証を `?` で伝播）。
pub(crate) fn detect_fusion(
    graph: &FusionGraph,
    root: FusionNodeId,
) -> Result<FusionDecision, FusionGraphError> {
    if !graph.node(root)?.op.is_elementwise() {
        return Ok(FusionDecision::Fallback(FallbackReason::RootNotElementwise));
    }

    // 到達可能（＝セグメント候補として展開されうる）ノード ID の集合。
    // `BTreeSet` を使うのは走査ロジック自体には無関係（`contains` の
    // みに使う）だが、内部状態も含め非決定的なイテレーション順に依存
    // しない実装であることを明示するため統一する。
    use std::collections::BTreeSet;
    let mut reachable: BTreeSet<usize> = BTreeSet::new();
    reachable.insert(root.0);

    // セグメントに含まれる elementwise／reduction／broadcast ノード
    // （発見順。降順走査のため root に近い側から入る。最終的に昇順へ
    // ソートし直す）。
    let mut included: BTreeSet<usize> = BTreeSet::new();

    // セグメントに含まれる elementwise ノード数（`included.len()`〈総数〉とは別に数える。
    // `MAX_FUSED_CHAIN_LEN` は elementwise 数のみに適用するため）。
    let mut elementwise_count: usize = 0;

    // セグメント軸。`None` は「まだ reduction／broadcast を含んでいない」、`Some(dim)` は確定済みの軸
    // （`dim` は reduction／broadcast 自体の `Option<usize>`）。最初に組み込まれた reduction／broadcast が
    // 確定する（関数doc「アルゴリズム」節参照）。
    let mut segment_axis: Option<Option<usize>> = None;

    for id in (0..=root.0).rev() {
        if !reachable.contains(&id) {
            continue;
        }
        let node = graph.node(FusionNodeId(id))?;

        if node.op.is_elementwise() {
            if node.meta.dtype != DType::F32 {
                return Ok(FusionDecision::Fallback(FallbackReason::UnsupportedDtype));
            }
            if !node.meta.contiguous {
                return Ok(FusionDecision::Fallback(FallbackReason::NonContiguous));
            }

            // 上限判定は `included` へ挿入する**前**に行う。fan-in を含む DAG では同一ノードが複数経路から
            // 先に `reachable` へ入りうるため、挿入後に検査すると上限到達後も処理されて上限を超過する
            // （例: バランス木 fan-in）。挿入前判定なら各カウンタは常に上限以下に収まり、上限到達後のノードは
            // 外部入力（葉）として後段の葉抽出に委ねられる（設計書 §3.2 (d)）。elementwise は
            // [`MAX_FUSED_CHAIN_LEN`]（elementwise 数のみ）と [`MAX_FUSED_SEGMENT_NODES`]（総数）の両方を満たす必要がある。
            if elementwise_count >= MAX_FUSED_CHAIN_LEN || included.len() >= MAX_FUSED_SEGMENT_NODES
            {
                continue;
            }
            included.insert(id);
            elementwise_count += 1;
            for input in node.op.inputs() {
                reachable.insert(input.0);
            }
            continue;
        }

        // reduction（Sum／Max）と broadcast は同じセグメント軸一致判定を共有する。降順走査のため
        // softmax パターンでは root 側の `Broadcast` が先に軸を確定し、深部の `Sum`／`Max` がそれと一致する必要がある。
        // 総数上限のみを適用し、`MAX_FUSED_CHAIN_LEN`（elementwise 数上限）は検査しない。
        let dim = node.op.reduction_dim().or_else(|| node.op.broadcast_dim());
        if let Some(dim) = dim {
            if node.meta.dtype != DType::F32 {
                return Ok(FusionDecision::Fallback(FallbackReason::UnsupportedDtype));
            }
            if !node.meta.contiguous {
                return Ok(FusionDecision::Fallback(FallbackReason::NonContiguous));
            }

            // `get_or_insert` は未確定なら `dim` で確定して `&mut` を返し、
            // 確定済みならその既存値への `&mut` を返す。いずれの場合も
            // 比較先は「確定済みのセグメント軸」になるため、初回は必ず
            // 一致（このノードが軸を確定する）、2 回目以降は既存軸との
            // 一致判定になる。
            let axis_matches = *segment_axis.get_or_insert(dim) == dim;
            if !axis_matches {
                // 軸不一致: セグメントへ組み込まず・入力も展開しない
                // （境界ノードとして葉になる。受け入れ基準「reduction
                // 軸が一致しない連鎖は分断される」の実体。broadcast も
                // 同じ扱い）。
                continue;
            }

            if included.len() >= MAX_FUSED_SEGMENT_NODES {
                continue;
            }
            included.insert(id);
            for input in node.op.inputs() {
                reachable.insert(input.0);
            }
            continue;
        }

        // 融合境界（Gemm）または Input。ここでは展開せず、葉抽出（後段）に委ねる。
        // ただし葉として使われる以上、`graph.rs` が明言する「broadcast view は contiguous: false として
        // 非融合判定側〈本関数〉に委ねる」契約の受け手としてここで検証する。
        if node.meta.dtype != DType::F32 {
            return Ok(FusionDecision::Fallback(FallbackReason::UnsupportedDtype));
        }
        if !node.meta.contiguous {
            return Ok(FusionDecision::Fallback(FallbackReason::NonContiguous));
        }
    }

    if included.len() < MIN_FUSED_CHAIN_LEN {
        return Ok(FusionDecision::Fallback(FallbackReason::ChainTooShort));
    }

    // 葉抽出: セグメントに含まれる各ノードの入力のうち、セグメントに
    // 含まれないものを外部入力として集約する（重複除去は BTreeSet が
    // 兼ねる。昇順は BTreeSet のイテレーション順そのもの）。
    let mut leaves: BTreeSet<usize> = BTreeSet::new();
    for &id in &included {
        let node = graph.node(FusionNodeId(id))?;
        for input in node.op.inputs() {
            if !included.contains(&input.0) {
                leaves.insert(input.0);
            }
        }
    }

    Ok(FusionDecision::Fuse(FusionSegment {
        nodes: included.into_iter().map(FusionNodeId).collect(),
        leaves: leaves.into_iter().map(FusionNodeId).collect(),
        root,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::graph::NodeMeta;

    fn f32_meta(shape: &[usize]) -> NodeMeta {
        NodeMeta::new(shape.to_vec(), true, DType::F32)
    }

    fn non_contiguous_meta(shape: &[usize]) -> NodeMeta {
        NodeMeta::new(shape.to_vec(), false, DType::F32)
    }

    /// PoC-9 `ew4` 相当: 4 段連鎖（Add→Relu→Exp→Tanh）を構成して
    /// 「4〜6 段程度」の下限（[`MIN_FUSED_CHAIN_LEN`]）ちょうどが
    /// 融合可能と判定されることを検証する。
    #[test]
    fn detects_four_stage_elementwise_chain_as_single_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let w = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let n1 = g.push(FusionOp::Add(x, w), f32_meta(&[8])).unwrap();
        let n2 = g.push(FusionOp::Relu(n1), f32_meta(&[8])).unwrap();
        let n3 = g.push(FusionOp::Exp(n2), f32_meta(&[8])).unwrap();
        let n4 = g.push(FusionOp::Tanh(n3), f32_meta(&[8])).unwrap();

        let decision = detect_fusion(&g, n4).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.root, n4);
        assert_eq!(seg.nodes, vec![n1, n2, n3, n4]);
        assert_eq!(seg.leaves, vec![x, w]);
    }

    /// PoC-9 `ew6` 相当: ちょうど上限（6 段）は打ち切りなしで検出される。
    #[test]
    fn detects_six_stage_chain_at_exactly_the_cap() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let mut prev = x;
        let mut chain = Vec::new();
        for _ in 0..6 {
            let n = g.push(FusionOp::Relu(prev), f32_meta(&[8])).unwrap();
            chain.push(n);
            prev = n;
        }
        let root = *chain.last().unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes.len(), MAX_FUSED_CHAIN_LEN);
        assert_eq!(seg.nodes, chain);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 7 段以上は上限で決定的に打ち切られ、打ち切り境界の入力が葉として
    /// 扱われる（設計書 §3.2 (d)）。
    #[test]
    fn seven_stage_chain_is_cut_off_deterministically_at_cap() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let mut prev = x;
        let mut chain = Vec::new();
        for _ in 0..7 {
            let n = g.push(FusionOp::Relu(prev), f32_meta(&[8])).unwrap();
            chain.push(n);
            prev = n;
        }
        let root = *chain.last().unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes.len(), MAX_FUSED_CHAIN_LEN);
        // root から数えて 6 段（chain[1..=6]、末尾 6 要素）のみが
        // セグメントに含まれる。打ち切り境界である chain[0] は
        // chain[1]（セグメントに含まれる）の入力として参照されるため
        // 未使用ノードにはならず、セグメント外部の入力＝葉として
        // 扱われる（これが「6 段ちょうど」を root 側から数える仕様の
        // 帰結）。
        assert_eq!(&seg.nodes, &chain[1..]);
        assert_eq!(seg.leaves, vec![chain[0]]);
    }

    /// PoC-9 `ew_fanout` 相当: `a = x + y; b = a * a; c = b + x; d = relu(c)`。
    /// fan-out（a が 2 回参照される）は融合不能条件にしない
    /// （設計書 §2.4）。`d = relu(c)` はテストのための水増しではなく、
    /// `docs/spec/03-poc/poc-9-kernel-fusion/README.md:46` の `ew_fanout` パターン本体
    /// （`a=x+y; b=a*a; c=b+x; sigmoid(c)`）に対応する（`FusionOp` は `Sigmoid` を持たないため、
    /// 同じく非 fallible な単項 elementwise の `Relu` で代替する）。実パターンは 4 段構成で
    /// [`MIN_FUSED_CHAIN_LEN`] の初期スコープに収まる。3 段版は
    /// [`three_stage_fanout_chain_falls_back_below_minimum_length`] を参照。
    #[test]
    fn fanout_chain_is_detected_as_single_segment_with_correct_use_count() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let y = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let a = g.push(FusionOp::Add(x, y), f32_meta(&[8])).unwrap();
        let b = g.push(FusionOp::Mul(a, a), f32_meta(&[8])).unwrap();
        let c = g.push(FusionOp::Add(b, x), f32_meta(&[8])).unwrap();
        let d = g.push(FusionOp::Relu(c), f32_meta(&[8])).unwrap();

        assert_eq!(
            g.node(a).unwrap().use_count,
            2,
            "a は b と c から参照される"
        );

        let decision = detect_fusion(&g, d).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![a, b, c, d]);
        assert_eq!(seg.leaves, vec![x, y]);
    }

    /// 設計書 §2.4 の `a = x + y; b = a * a; c = b + x`（`sigmoid(c)` を含まない省略引用）を
    /// そのまま 3 段の `Add→Mul→Add` で構成した場合は、[`MIN_FUSED_CHAIN_LEN`]（4）未満で
    /// 非融合フォールバックになることを固定する（初期スコープ「4〜6 段程度」の下限。
    /// `docs/spec/05-tasks.md:370`・`docs/fusion-graph-design.md:15`）。
    /// 実際の PoC-9 `ew_fanout` は `sigmoid(c)` を含む 4 段構成で、
    /// [`fanout_chain_is_detected_as_single_segment_with_correct_use_count`] が融合可能として検証済み。
    #[test]
    fn three_stage_fanout_chain_falls_back_below_minimum_length() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let y = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let a = g.push(FusionOp::Add(x, y), f32_meta(&[8])).unwrap();
        let b = g.push(FusionOp::Mul(a, a), f32_meta(&[8])).unwrap();
        let c = g.push(FusionOp::Add(b, x), f32_meta(&[8])).unwrap();

        let decision = detect_fusion(&g, c).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::ChainTooShort)
        );
    }

    /// fan-in: `(a + b) * (c + d)` 形の合流が単一セグメントとして検出
    /// される（`FusionGraph` は DAG 一般をサポートするため fan-in も通常ケース。設計書 §6.2）。
    /// 初期スコープ（4〜6 段。`docs/fusion-graph-design.md:15`・`docs/spec/05-tasks.md:370`）に収まるよう
    /// `relu(root)` を末尾に追加している（水増しではなくスコープ内の代表例）。
    #[test]
    fn fanin_confluence_is_detected_as_single_segment() {
        let mut g = FusionGraph::new();
        let a = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let b = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let c = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let d = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let left = g.push(FusionOp::Add(a, b), f32_meta(&[8])).unwrap();
        let right = g.push(FusionOp::Add(c, d), f32_meta(&[8])).unwrap();
        let mul = g.push(FusionOp::Mul(left, right), f32_meta(&[8])).unwrap();
        let root = g.push(FusionOp::Relu(mul), f32_meta(&[8])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![left, right, mul, root]);
        assert_eq!(seg.leaves, vec![a, b, c, d]);
    }

    /// バランス木 fan-in で `MAX_FUSED_CHAIN_LEN` が破られないことを検証する
    /// （`x=Input; n1..n4=Relu(x)×4; n5=Add(n1,n2); n6=Add(n3,n4); n7=Add(n5,n6)=root`）。
    ///
    /// 降順走査では n7→n6→n5→n4→n3→n2 の時点で `included.len()==6`
    /// （上限到達）になるが、n1 は n5 処理時点（`included.len()==3`）で
    /// 既に `reachable` へ追加済みのため、挿入後に上限を検査する実装
    /// だと n1 も追加されてしまい `included.len()==7` に達し上限超過と
    /// なる。挿入前判定であれば n1 は上限到達後の処理対象になっても
    /// `included` へ追加されず、外部入力（葉）として扱われる。
    #[test]
    fn fanin_balanced_tree_does_not_exceed_chain_len_cap() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let n1 = g.push(FusionOp::Relu(x), f32_meta(&[8])).unwrap();
        let n2 = g.push(FusionOp::Relu(x), f32_meta(&[8])).unwrap();
        let n3 = g.push(FusionOp::Relu(x), f32_meta(&[8])).unwrap();
        let n4 = g.push(FusionOp::Relu(x), f32_meta(&[8])).unwrap();
        let n5 = g.push(FusionOp::Add(n1, n2), f32_meta(&[8])).unwrap();
        let n6 = g.push(FusionOp::Add(n3, n4), f32_meta(&[8])).unwrap();
        let n7 = g.push(FusionOp::Add(n5, n6), f32_meta(&[8])).unwrap();

        let decision = detect_fusion(&g, n7).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert!(
            seg.nodes.len() <= MAX_FUSED_CHAIN_LEN,
            "MAX_FUSED_CHAIN_LEN を超過した: {} 個",
            seg.nodes.len()
        );
        assert_eq!(seg.nodes, vec![n2, n3, n4, n5, n6, n7]);
        assert_eq!(seg.leaves, vec![x, n1]);
    }

    /// 葉ノード（融合境界／`Input`）の `contiguous` が検証されず、transpose／broadcast view が
    /// そのまま `Fuse` として通過しないことを検証する。`graph.rs` の `FusionGraph::push` が明言する
    /// 「broadcast view は `contiguous: false` として本関数の非融合フォールバックに委ねる」契約を、
    /// セグメント内部ノードだけでなく葉ノードでも満たす。
    #[test]
    fn non_contiguous_leaf_input_falls_back_the_whole_segment() {
        let mut g = FusionGraph::new();
        // transpose/broadcast view 相当（contiguous = false）の葉。
        let x = g.push(FusionOp::Input, non_contiguous_meta(&[4])).unwrap();
        let n1 = g.push(FusionOp::Relu(x), f32_meta(&[4])).unwrap();
        let root = g.push(FusionOp::Exp(n1), f32_meta(&[4])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::NonContiguous)
        );
    }

    /// PoC-9 `ew_matmul_ew` 相当: Gemm 境界でセグメントが分断される（設計書 §3.2 (b)）。
    /// 初期スコープ（4〜6 段。`docs/fusion-graph-design.md:15`・`docs/spec/05-tasks.md:370`）に収まるよう
    /// `tanh`／2 個目の `relu` を末尾に追加している。
    #[test]
    fn gemm_boundary_splits_the_segment() {
        let mut g = FusionGraph::new();
        let a = g.push(FusionOp::Input, f32_meta(&[4, 4])).unwrap();
        let b = g.push(FusionOp::Input, f32_meta(&[4, 4])).unwrap();
        let gemm = g.push(FusionOp::Gemm(a, b), f32_meta(&[4, 4])).unwrap();
        let relu = g.push(FusionOp::Relu(gemm), f32_meta(&[4, 4])).unwrap();
        let exp = g.push(FusionOp::Exp(relu), f32_meta(&[4, 4])).unwrap();
        let tanh = g.push(FusionOp::Tanh(exp), f32_meta(&[4, 4])).unwrap();
        let relu2 = g.push(FusionOp::Relu(tanh), f32_meta(&[4, 4])).unwrap();

        let decision = detect_fusion(&g, relu2).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        // Gemm 自体はセグメントに含まれず、その出力が葉として扱われる。
        assert_eq!(seg.nodes, vec![relu, exp, tanh, relu2]);
        assert_eq!(seg.leaves, vec![gemm]);
    }

    /// 「セグメント軸が一致する reduction」はセグメントへ組み込まれる（`detect_fusion` doc「アルゴリズム」節）。
    /// `relu`→`sum{dim=Some(0)}`→`exp`→`tanh`→`relu2`→`tanh2` の 6 段連鎖が丸ごと 1 セグメントとして検出され、
    /// `MAX_FUSED_CHAIN_LEN` ちょうどで打ち切られることを固定する（打ち切り境界は `relu` の入力 `x`）。
    /// 軸が一致しない反例は [`mismatched_reduction_axis_splits_the_segment`] を参照。
    #[test]
    fn sum_with_matching_segment_axis_is_fused_not_a_boundary() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[4, 4])).unwrap();
        let relu = g.push(FusionOp::Relu(x), f32_meta(&[4, 4])).unwrap();
        let sum = g
            .push(
                FusionOp::Sum {
                    input: relu,
                    dim: Some(0),
                },
                f32_meta(&[4]),
            )
            .unwrap();
        let exp = g.push(FusionOp::Exp(sum), f32_meta(&[4])).unwrap();
        let tanh = g.push(FusionOp::Tanh(exp), f32_meta(&[4])).unwrap();
        let relu2 = g.push(FusionOp::Relu(tanh), f32_meta(&[4])).unwrap();
        let tanh2 = g.push(FusionOp::Tanh(relu2), f32_meta(&[4])).unwrap();

        let decision = detect_fusion(&g, tanh2).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![relu, sum, exp, tanh, relu2, tanh2]);
        assert_eq!(seg.nodes.len(), MAX_FUSED_CHAIN_LEN);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 受け入れ基準: RMSNorm 様連鎖（`Mul(x,x) → Sum{dim} → Rsqrt → Mul`）が単一セグメントとして検出される。
    #[test]
    fn rmsnorm_like_chain_with_full_reduction_is_a_single_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[4])).unwrap();
        let sq = g.push(FusionOp::Mul(x, x), f32_meta(&[4])).unwrap();
        let sum = g
            .push(
                FusionOp::Sum {
                    input: sq,
                    dim: None,
                },
                f32_meta(&[]),
            )
            .unwrap();
        let rsqrt = g.push(FusionOp::Rsqrt(sum), f32_meta(&[])).unwrap();
        let out = g.push(FusionOp::Mul(rsqrt, rsqrt), f32_meta(&[])).unwrap();

        let decision = detect_fusion(&g, out).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![sq, sum, rsqrt, out]);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 受け入れ基準: 同一軸の reduction を 2 個含む連鎖も融合可能
    /// （`Sum{dim=Some(0)}` を 2 回、間に elementwise を挟んで構成）。
    #[test]
    fn two_same_axis_reductions_are_fused_into_one_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[2, 3, 4])).unwrap();
        let n1 = g.push(FusionOp::Relu(x), f32_meta(&[2, 3, 4])).unwrap();
        let r1 = g
            .push(
                FusionOp::Sum {
                    input: n1,
                    dim: Some(0),
                },
                f32_meta(&[3, 4]),
            )
            .unwrap();
        let n2 = g.push(FusionOp::Exp(r1), f32_meta(&[3, 4])).unwrap();
        let r2 = g
            .push(
                FusionOp::Sum {
                    input: n2,
                    dim: Some(0),
                },
                f32_meta(&[4]),
            )
            .unwrap();
        let n3 = g.push(FusionOp::Tanh(r2), f32_meta(&[4])).unwrap();
        let root = g.push(FusionOp::Relu(n3), f32_meta(&[4])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![n1, r1, n2, r2, n3, root]);
        assert_eq!(seg.nodes.len(), MAX_FUSED_CHAIN_LEN);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 「reduction 軸が一致しない連鎖は分断される」の直接固定: セグメント軸を最初に確定する
    /// `r2`（`dim=Some(0)`）と異なる軸を持つ `r1`（`dim=Some(2)`）はセグメントへ組み込まれず境界（葉）になる。
    /// `r1` の手前（`n1`／`x`）は `reachable` に入らないため走査対象にもならない。
    #[test]
    fn mismatched_reduction_axis_splits_the_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[2, 3, 4])).unwrap();
        let n1 = g.push(FusionOp::Relu(x), f32_meta(&[2, 3, 4])).unwrap();
        let r1 = g
            .push(
                FusionOp::Sum {
                    input: n1,
                    dim: Some(2),
                },
                f32_meta(&[2, 3]),
            )
            .unwrap();
        let n2 = g.push(FusionOp::Exp(r1), f32_meta(&[2, 3])).unwrap();
        let r2 = g
            .push(
                FusionOp::Sum {
                    input: n2,
                    dim: Some(0),
                },
                f32_meta(&[3]),
            )
            .unwrap();
        let n3 = g.push(FusionOp::Tanh(r2), f32_meta(&[3])).unwrap();
        let root = g.push(FusionOp::Relu(n3), f32_meta(&[3])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        // r1（軸不一致）は組み込まれず、その手前（n1・x）も未到達のまま
        // セグメント外＝r1 自身が葉になる。
        assert_eq!(seg.nodes, vec![n2, r2, n3, root]);
        assert_eq!(seg.leaves, vec![r1]);
    }

    /// reduction root は `RootNotElementwise` フォールバック（root は elementwise のみ許可）。
    /// `gemm_root_is_rejected_as_not_elementwise` と同型。
    #[test]
    fn reduction_root_is_rejected_as_not_elementwise() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[4])).unwrap();
        let sum = g
            .push(
                FusionOp::Sum {
                    input: x,
                    dim: None,
                },
                f32_meta(&[]),
            )
            .unwrap();

        let decision = detect_fusion(&g, sum).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::RootNotElementwise)
        );
    }

    /// `contiguous == false` が連鎖に混在するとセグメント全体が非融合
    /// フォールバックになる（設計書 §2.3・§3.2 (e)）。
    #[test]
    fn non_contiguous_node_falls_back_the_whole_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[4])).unwrap();
        // transpose/broadcast view 相当（contiguous = false）のノード。
        let view = g
            .push(FusionOp::Relu(x), non_contiguous_meta(&[4]))
            .unwrap();
        let root = g.push(FusionOp::Exp(view), f32_meta(&[4])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::NonContiguous)
        );
    }

    /// 単一 elementwise ノードは最小長未満のため非融合。
    #[test]
    fn single_elementwise_node_is_below_minimum_length() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[4])).unwrap();
        let root = g.push(FusionOp::Relu(x), f32_meta(&[4])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::ChainTooShort)
        );
    }

    /// root 自体が融合境界（Gemm）の場合は呼び出し方の誤りとして
    /// `RootNotElementwise` を返す（呼び出し側は elementwise ノードを
    /// root に選ぶ契約）。
    #[test]
    fn gemm_root_is_rejected_as_not_elementwise() {
        let mut g = FusionGraph::new();
        let a = g.push(FusionOp::Input, f32_meta(&[4, 4])).unwrap();
        let b = g.push(FusionOp::Input, f32_meta(&[4, 4])).unwrap();
        let gemm = g.push(FusionOp::Gemm(a, b), f32_meta(&[4, 4])).unwrap();

        let decision = detect_fusion(&g, gemm).unwrap();
        assert_eq!(
            decision,
            FusionDecision::Fallback(FallbackReason::RootNotElementwise)
        );
    }

    /// 決定性: 同一グラフに対する検出結果は常に同一（純関数性。設計書
    /// §3.4）。複数回呼び出して結果が変わらないことを確認する。
    #[test]
    fn detect_fusion_is_deterministic_across_repeated_calls() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let y = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let a = g.push(FusionOp::Add(x, y), f32_meta(&[8])).unwrap();
        let b = g.push(FusionOp::Mul(a, a), f32_meta(&[8])).unwrap();
        let c = g.push(FusionOp::Add(b, x), f32_meta(&[8])).unwrap();

        let first = detect_fusion(&g, c).unwrap();
        for _ in 0..10 {
            assert_eq!(detect_fusion(&g, c).unwrap(), first);
        }
    }

    /// 範囲外の `root`（まだ push されていないノード ID）を渡しても、release ビルドで panic せず
    /// 型付きエラー [`FusionGraphError::NodeIdOutOfRange`] を返すことを検証する。
    #[test]
    fn out_of_range_root_returns_typed_error_instead_of_panicking() {
        let mut g = FusionGraph::new();
        let _x = g.push(FusionOp::Input, f32_meta(&[4])).unwrap();

        let result = detect_fusion(&g, FusionNodeId(5));
        assert_eq!(
            result,
            Err(FusionGraphError::NodeIdOutOfRange { id: 5, len: 1 })
        );
    }

    /// 受け入れ基準: RMSNorm 行方向パターン（`Mul(x,x) → Sum{None} → Rsqrt → Broadcast{None} → Mul(bc, x)`）が
    /// 単一セグメントとして検出される。[`rmsnorm_like_chain_with_full_reduction_is_a_single_segment`] との違いは、
    /// 正規化係数を `Broadcast` で明示的に元の行 shape へ拡張してから `x` と乗じる点（RMSNorm の実際の計算構造）。
    #[test]
    fn rmsnorm_pattern_with_explicit_broadcast_is_a_single_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[8])).unwrap();
        let sq = g.push(FusionOp::Mul(x, x), f32_meta(&[8])).unwrap();
        let sum = g
            .push(
                FusionOp::Sum {
                    input: sq,
                    dim: None,
                },
                f32_meta(&[]),
            )
            .unwrap();
        let rsqrt = g.push(FusionOp::Rsqrt(sum), f32_meta(&[])).unwrap();
        let bc = g
            .push(
                FusionOp::Broadcast {
                    input: rsqrt,
                    dim: None,
                },
                f32_meta(&[8]),
            )
            .unwrap();
        let out = g.push(FusionOp::Mul(bc, x), f32_meta(&[8])).unwrap();

        let decision = detect_fusion(&g, out).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![sq, sum, rsqrt, bc, out]);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 受け入れ基準: softmax パターン（`Max → Broadcast → Sub → Exp → Sum → Broadcast → Div` の 7 ノード）が
    /// 単一セグメントとして検出される。elementwise は `Sub`／`Exp`／`Div` の 3 個のみで
    /// [`MAX_FUSED_CHAIN_LEN`]（6）以下のため、全 7 ノードが 1 セグメントに収まることを直接検証する。
    #[test]
    fn softmax_pattern_with_seven_nodes_is_a_single_segment() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[2, 8])).unwrap();
        let mx = g
            .push(
                FusionOp::Max {
                    input: x,
                    dim: Some(1),
                },
                f32_meta(&[2]),
            )
            .unwrap();
        let bc1 = g
            .push(
                FusionOp::Broadcast {
                    input: mx,
                    dim: Some(1),
                },
                f32_meta(&[2, 8]),
            )
            .unwrap();
        let sub = g.push(FusionOp::Sub(x, bc1), f32_meta(&[2, 8])).unwrap();
        let exp = g.push(FusionOp::Exp(sub), f32_meta(&[2, 8])).unwrap();
        let sm = g
            .push(
                FusionOp::Sum {
                    input: exp,
                    dim: Some(1),
                },
                f32_meta(&[2]),
            )
            .unwrap();
        let bc2 = g
            .push(
                FusionOp::Broadcast {
                    input: sm,
                    dim: Some(1),
                },
                f32_meta(&[2, 8]),
            )
            .unwrap();
        let div = g.push(FusionOp::Div(exp, bc2), f32_meta(&[2, 8])).unwrap();

        let decision = detect_fusion(&g, div).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes, vec![mx, bc1, sub, exp, sm, bc2, div]);
        assert_eq!(seg.nodes.len(), 7);
        assert_eq!(seg.leaves, vec![x]);
    }

    /// 受け入れ基準: `Broadcast` の軸がセグメント軸（root 側の `Sum{dim:Some(0)}` が確定）と一致しない場合、
    /// `mismatched_reduction_axis_splits_the_segment`（`Sum`／`Sum` 間の軸不一致）と同様に境界（葉）化される。
    #[test]
    fn mismatched_broadcast_axis_splits_the_segment() {
        let mut g = FusionGraph::new();
        let per_row = g.push(FusionOp::Input, f32_meta(&[2])).unwrap();
        // 軸不一致になる Broadcast（root 側で確定するセグメント軸
        // Some(0) とは異なる Some(1) を使う）。
        let bc_wrong = g
            .push(
                FusionOp::Broadcast {
                    input: per_row,
                    dim: Some(1),
                },
                f32_meta(&[2, 3]),
            )
            .unwrap();
        let n2 = g.push(FusionOp::Exp(bc_wrong), f32_meta(&[2, 3])).unwrap();
        let seg_axis_setter = g
            .push(
                FusionOp::Sum {
                    input: n2,
                    dim: Some(0),
                },
                f32_meta(&[3]),
            )
            .unwrap();
        let n3 = g
            .push(FusionOp::Tanh(seg_axis_setter), f32_meta(&[3]))
            .unwrap();
        let root = g.push(FusionOp::Relu(n3), f32_meta(&[3])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        // bc_wrong（軸不一致）は組み込まれず、その手前（per_row）も
        // 未到達のままセグメント外＝bc_wrong 自身が葉になる。
        assert_eq!(seg.nodes, vec![n2, seg_axis_setter, n3, root]);
        assert_eq!(seg.leaves, vec![bc_wrong]);
    }

    /// `MAX_FUSED_SEGMENT_NODES`（総数上限。12）は [`MAX_FUSED_CHAIN_LEN`]（elementwise 数上限。6）とは
    /// 独立に決定的打ち切りを行う。elementwise は root の 1 個のみで、残り全てが `Broadcast{dim:None}`
    /// （scalar 上の恒等写像として連鎖）という、elementwise 数上限を大きく下回るまま総数上限に達する構成で、
    /// 打ち切りが総数上限単独の効果であることを示す。
    #[test]
    fn total_node_cap_truncates_independently_of_elementwise_cap() {
        let mut g = FusionGraph::new();
        let x = g.push(FusionOp::Input, f32_meta(&[])).unwrap();
        let mut prev = x;
        let mut broadcasts = Vec::new();
        for _ in 0..12 {
            let b = g
                .push(
                    FusionOp::Broadcast {
                        input: prev,
                        dim: None,
                    },
                    f32_meta(&[]),
                )
                .unwrap();
            broadcasts.push(b);
            prev = b;
        }
        let root = g.push(FusionOp::Relu(prev), f32_meta(&[])).unwrap();

        let decision = detect_fusion(&g, root).unwrap();
        let FusionDecision::Fuse(seg) = decision else {
            panic!("expected Fuse, got {decision:?}");
        };
        assert_eq!(seg.nodes.len(), MAX_FUSED_SEGMENT_NODES);
        // root（elementwise 1 個）+ broadcasts[1..12]（11 個）で 12 個
        // ちょうど。broadcasts[0] が打ち切り境界となり葉になる
        // （`seven_stage_chain_is_cut_off_deterministically_at_cap` と
        // 同型の「root から数えて上限個」パターン）。
        assert_eq!(&seg.nodes[..11], &broadcasts[1..]);
        assert_eq!(seg.nodes[11], root);
        assert_eq!(seg.leaves, vec![broadcasts[0]]);
    }
}
