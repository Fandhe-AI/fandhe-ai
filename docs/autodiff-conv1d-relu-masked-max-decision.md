# conv1d＋relu＋マスク付き max の公開メソッド（融合 Op 段 1）の決定記録

イシュー #5125（親 #5124）。本書は決定の記録で、コード・依存・CI・`docs/spec`・tolerance・baseline は変えない。ここに書くメソッドの実装は #5126〜#5129、測定は #5130（メソッド本体は #5127 で実装済み・0.18.0 で公開）。段 0 の設計は `docs/autodiff-conv-pool-fused-op-design.md`、測定は `docs/perf/train-c3-step-breakdown.md` §29。

## 1. 所有者の判断（2026-12-12）

出典は #5124 本文の「承認」節（<https://github.com/Fandhe-AI/fandhe-ai/issues/5124>。所有者がチャットで承認したため、承認コメントの URL はない）。

| 項目 | 決定 |
| --- | --- |
| Metal | 実装を残し、段 1 の対象に含める。段 0 の Metal は Δ 4.70 ms（20.90 → 16.20 ms）で、RULE の「所有者の判断」の帯（`docs/perf/train-c3-step-breakdown.md` §29.13） |
| FUSE-6 | この公開は当たらないと読む（§2） |
| API の形 | §3 |
| 実装・測定・文書 | 子 issue #5126〜#5131（実装は #5126〜#5129、測定は #5130、公開サイトは #5131）。内部トレイト `BackendOps` へのメソッド 1 つの追加を含む（公開面には出ない） |

承認しないもの: crates.io への公開と版数、CUDA の専用カーネル、3 枝を 1 回の呼び出しにまとめること、段 2a（#5061）、事前合成（B4）、依存・unsafe・許容誤差・baseline の変更。

## 2. FUSE-6 の読み

FUSE-6（`docs/spec/04-behavior/api-kernel-fusion.md`）は「利用者が明示的に融合を制御する API は提供しない」と定め、注記は「禁じるのは融合を直接制御する手段」とする。

- 当たらないと読む理由: 引数・戻り値・切り替えのどれにも、融合の有無や経路を指定するものがない。融合してもしなくても結果は同じ backend の通常の合成と `to_bits` で一致する。公開するのは計算の意味（conv1d → relu → 有効位置だけの時間方向 max）で、経路ではない。
- 反対側の読み: 通常の合成との違いは速さだけで、利用者がこのメソッドを選ぶ理由は融合経路に入ることにある、とも読める。
- 前例の弱さ: `Var::scaled_dot_product_attention` は専用の Op を持たず、既存カーネル（`matmul`・`transpose`・`mul`・`masked_fill`・`softmax`）の合成だけである（`docs/compat-api-scope.md` の MultiheadAttention 行）。専用 Op と専用カーネルを持つ本メソッドの前例としては弱い。「演算としての公開」という点が似ているだけで、FUSE-6 に当たらない根拠にはしない。
- 所有者は当たらないと読んだ。上の反対側の読みは決定を変えず、記録として残す。仕様側へ注記を足すかは所有者が決める（`docs/spec` はこのリポジトリで編集しない）。
- 守ること: rustdoc・公開サイトのどちらにも、融合を切り替える手段のような書き方（「融合を有効にする」など）をしない。rustdoc には速さの数値を書かない。公開サイトに速さを書くときは、#5130 の実測値だけを機材と条件つきで書く（#5131）。

## 3. API の形

```rust
pub fn conv1d_relu_masked_max(
    &self,                             // [N, C, T]
    weight: &Var<'t>,                  // [O, C, k]
    bias: Option<&Var<'t>>,            // [O]
    padding: usize,
    valid_mask: Option<&Tensor<bool>>, // [N, T_out]。true = 有効。None は全位置が有効
) -> Result<Var<'t>, AutodiffError>    // [N, O]
```

- stride・dilation・groups は引数に入れず 1 に固定する。要る人は通常の合成を使う。
- 有効な位置が 1 つもない行は `InvalidArgument`。
- mask は bool（true = 有効）。値の違いで黙って遅くなることがない。勾配は流れない。
- 名前に「fused」を入れない。

## 4. 数値の契約

- 同じ backend で、mask を `0.0`（有効）・`-1e9`（無効）にした通常の合成（conv1d → relu → add → max）と、出力・dX・dW・db が `to_bits` で一致する（段 0 の等級 1 のまま）。許容誤差は使わない。
- 融合できない形・backend では、同じ結果を通常の合成で返す。
- 限界: 無効な位置は `-1e9` の加算で除く。conv の出力が `1e9` に近い大きさだと、無効な位置が選ばれうる。通常の合成と同じ挙動で、メソッドの rustdoc に書く。

## 5. 二階微分（`create_graph`）をどの形でも拒否に揃える方法

### 5.1 今の挙動

- 融合した形: `Op::Conv1dReluAddMax` は `supports_create_graph` が `false`（`crates/autodiff/src/tape.rs:2714`）。`backward_create_graph` の祖先検査 `validate_ancestors`（`crates/autodiff/src/create_graph.rs:370`）が `AutodiffError::Backward` で拒否する（`create_graph.rs:404-410`。テスト `conv_pool_fused_tests.rs:772`）。
- 合成へ戻った形: 入口が積むのは conv1d・relu・add・max の通常のノードで（`crates/autodiff/src/conv_pool_fused.rs` の `eager`）、いずれも `supports_create_graph` が `true`（`Conv2d` は `tape.rs:2525`、`Max` は `tape.rs:2606`、`Add`・`Relu` は `tape.rs:2500-2502`。conv1d は `Var::conv1d`〈`var.rs:3756`〉が 4 次元の `Conv2d` へ載せる）。**今は二階微分が通る**。同じメソッドが形（N = 1・全位置が mask の行・非有限）や backend によって、通ったり拒否されたりする。
- 二階微分の入口は 1 つにそろう。`jvp_create_graph`（`functional_ops.rs:737`）も `child.backward_create_graph` を呼ぶ（同 `:794`）ため、`create_graph.rs:289` の `validate_ancestors` を通る。

### 5.2 選択肢

- (A) 合成へ戻る形の戻り値ノードにも印を付けて拒否する。
- (B) 文書に「対象外」と書くだけにする。形で通ったり拒否されたりするのは残る。

### 5.3 決定: (A)

(A) は小さく、既存の Op とノードの挙動に影響しない。前例がある。

| 変更 | 場所 | 大きさ |
| --- | --- | --- |
| `TapeNode` に bool のフィールドを 1 つ足す（既定 `false`） | `crates/autodiff/src/tape.rs:2753`（前例: 低精度フラグ `low_precision`、`tape.rs:2838`） | 1 か所 |
| `TapeNode` の構築箇所に `false` を書く | `tape.rs:3685・3722・3745・3774・3818・3895`、テスト補助 `conv_saved_col_tests.rs:22`・`backward_skip_out_value_tests.rs:32`・`grad.rs:12461・14741・15656` | 11 か所（機械的） |
| `validate_ancestors` に、フラグが立つノードを拒否する検査を足す（`AutodiffError::Backward`。`low_precision` の検査 `create_graph.rs:396` の隣） | `create_graph.rs` | 1 か所 |
| 公開メソッドが、戻り値のノードにフラグを立てる（push の後に立てる前例: `var.rs:3616`） | #5127 の公開メソッド | 1 か所 |

- 新しい `Op` variant は足さない。既存の `Op` の挙動も変えない。ノードの値・順伝播・逆伝播の計算は変えない。
- フラグは checkpoint の解放判定（`tape.rs:4125`・`eager_release.rs:117`）に読ませない。`low_precision` と違い、一階の挙動と `to_bits` の契約に触れないため。
- 立てる場所は公開メソッドの戻り値ノード 1 つ。段 0 の入口 `__conv1d_relu_add_max`（挙動を変えないもの）には立てない。#5126 が足す「ホストへ出す前に合成へ進む」経路も、公開メソッドの 1 か所で覆える。内部の conv・relu・add のノードは利用者に露出しない（出力ノードを通らずに loss へ届く経路がない）。
- 受け先: #5127（メソッドの実装）。`gh issue view 5127` の本文は「二階微分の扱いは決定記録のとおりに実装する」としていて、本節がその決定である。#5128 のテスト（`CG_FACADE_REJECT_MAP`）は、融合した形と合成へ戻った形の両方が拒否されることを確かめる。

### 5.4 拒否の範囲（文言の固定）

拒否は `validate_ancestors` の「`requires_grad` でないノードと `Op::Leaf` は飛ばす」の後（`create_graph.rs:384`）にある。したがって保証は次の形に限る。

- 勾配が流れる（`requires_grad` な入力を持つ）とき、融合した形でも合成へ戻った形でも `AutodiffError::Backward` で拒否する。
- どの入力にも勾配が流れないときは、融合した形も今から拒否されない。これは変えない。

(A) は本 issue では実装しない（docs だけ）。実装は #5127、テストは #5128。

## 6. `kernel-fusion.md` との関係

`docs/kernel-fusion.md` §3 表 1 行目（reduction エピローグ）と表 2 行目（matmul を挟む連鎖）は、汎用の融合 IR（`run_fused`）の対象外を述べる。`Op::Conv1dReluAddMax` は `run_fused` を経由せず、MSE・Huber・BCE と同じく専用の `Op` と専用のバックエンド能力として実装する（表 1 行目の「例外」と同型）。表 1・2 の「対象外」は変わらない。同書 §3 に 1 行足した。

## 7. 測定の判定規則

測定の判定規則は `docs/perf/logs/train-c3-breakdown-4701/fused-pool-stage1/RULE.txt` に、測定の前に固定した。融合する行としない行のハード条件の違いも同じ規則に書いた。測定は #5130 で行い、4 行すべて合格した。数値・revision・制約は `docs/perf/train-c3-step-breakdown.md` §30 を正とし、本書には書かない。

## 8. 公開状態

crates.io への公開と版数は別の承認である。利用者が使えるのは、実装を含む版を公開した後になる。`docs/compat-api-scope.md` §5 に公開形を記録した。
