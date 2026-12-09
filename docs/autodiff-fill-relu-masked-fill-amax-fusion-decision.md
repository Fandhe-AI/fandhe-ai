# fill 構成の relu・masked_fill・amax を融合する入口の決定記録

イシュー #5008（親 #5004・ルート #5003）。C3 学習の fill 構成で、分岐ごとに別々の cb で流れる `relu → masked_fill → amax` を 1 つにまとめる入口を決める。**設計のみ**で、コード・公開 API（facade）・依存・unsafe・許容誤差は変えない。

## 1. 位置づけ・境界

- 採否の根拠は #5003 本文の決定事項（既定案 (a)。「比べた結果 (b) が明らかに小さければ (b) にしてよい」）。元に戻せる技術判断であり、**所有者の新規承認は得ていない**（承認済みとは書かない）
- 後続は #5009（backend）と #5010（配線）。効果判定は #5012（Phase 2）
- 参照: `docs/perf/train-c3-step-breakdown.md` §23.3・§24.6・§24.7、`docs/autodiff-metal-vjp-gpu-fusion-decision.md`（#4973。VJP の GPU 化は見送り済みで再提案しない）、#4896（add 構成の `run_fused_then_max`）
- 見込みは §24.6 の推定のまま（fill で 1.9〜2.9 ms／step。下限 = masked_fill と amax の w の和 1.86 ms、上限 = fill − add の周期への寄与差 2.87 ms。cb は 22 → 16 の見込み）。**本記録では再推定も実測もしない**

## 2. 現状の事実

### 2.1 add 構成（融合済み）

- `crates/autodiff/src/fused_max.rs` の `materialize_input_and_try_fused_max` が、未実体化の lazy 連鎖を入力に持つ max で `build_lazy_plan` → `BackendOps::run_fused_then_max`（`crates/tensor-core/src/backend_ops.rs:4894`）を呼ぶ。`Unsupported`／`ShapeMismatch` は `finish_materialize_with_plan` で従来経路へ戻り、契約外 shape は型付きエラー
- Metal は `relu_add_max_model.rs`（GPU 非依存の照合）→ `relu_add_max.rs`（`encode_relu`・`encode_add_bcast`・`encode_max_axis` を 1 つの `dispatch_sync` に積む）

### 2.2 fill 構成（未融合）

- 呼び出し: `crates/facade/examples/c3_train_breakdown.rs` の `r.masked_fill(pad, PAD_NEG)?.amax(Some(2))`。`r = cv.relu()`（conv 出力は実体化済み → lazy な `Op::Relu`）。shape は [64,128,T]、mask は bool の [N,1,T] を `masked_fill_view::bool_mask_to_f32_view` で f32 の stride 0 broadcast view にして `Op::MaskedFill` が保持。fill 値は `-1e9`
- cb は 3 つ: relu（`masked_fill` が入力を実体化するとき）、masked_fill（`MetalBackendOps::masked_fill` → `elementwise_binary_scalar` が x・mask を `contiguous()` して `run_masked_fill_f32`）、amax（`ops.max`）
- 難所 3 点: `Var::masked_fill`（`crates/autodiff/src/var.rs:4462`〜）が `push_eager(Op::MaskedFill)` で即時に値を確定する／`amax`（`crates/autodiff/src/extremum_ops.rs:64`〜）が `ops.max` を直接呼ぶ／`Op::MaskedFill` は遅延プラン対象外（`tape.rs:1958-1961` で checkpoint 非適格）

### 2.3 勾配が読む値

- `Op::Relu` の VJP は入力 x だけを読み `out_value` を読まない（`grad.rs`・`Op::vjp_reads_out_value` が Relu で false）
- `Op::MaskedFill` の VJP は mask だけを読む（`masked_fill_vjp`）
- `Op::Amax` の VJP は入力値（= masked_fill の出力）と自分の出力値を読む（`extremum_even_split_vjp`）

### 2.4 遅延の仕組み

- `Op::is_lazy_elementwise` は Add／Mul／Relu／Exp／Tanh のみ（`tape.rs`）
- 値が空のノードを許すのは view と checkpoint 解放済み（`recompute`）だけで、`recompute_value` は lazy elementwise を辿れない。値が空のノードを読む箇所は `lazy_leaf_value`・`lazy_ancestors_poisoned`・`lazy_leaf_value_fallible`・`materialize_uncached`・`materialize_non_fallible`・`fused_max.rs` の入力判定。`Op::MaskedFill` は解放されないため、値が空の MaskedFill ノードは現状存在しない

## 3. 比べる案

### 案 (a) `Var::masked_fill` を条件つきで遅延し、`amax` 側で融合入口へ回す

- 入力が未実体化の `Op::Relu` で、バックエンドが融合に対応するときだけ `Op::MaskedFill` ノードを値が空のまま push する。**`TapeNode` に新フィールドは足さない**。判定は述語 `Op::is_deferred_eager()`（`matches!(self, Op::MaskedFill { .. })`）と「値が空」の組み合わせで行い、§2.4 の箇所へ同じ形で並べる。`recompute` フラグは流用しない（`recompute_value` が lazy な Relu 入力を辿れず `Err` になるため）
- 遅延ノードの実体化 `materialize_deferred_masked_fill`（新設）: 入力を `materialize_fallible` で実体化 → 既存の `masked_fill_with_fallback` で値を作り自ノードの `OnceCell` へ `set`。non-fallible 側は失敗時にゼロ埋め＋`recompute_failed`（poison）の既存契約に揃える
- 融合: 新規 `crates/autodiff/src/fused_fill_max.rs` の `materialize_input_and_try_fused_fill_max` が、条件を満たすとき `ops.run_relu_masked_fill_max(x, mask, value, dim)` を 1 回呼び、`(masked_fill の出力 y, max m)` を得て MaskedFill ノードに y を `set`、Amax の値に m を使う。契約外 shape は型付きエラー。`Unsupported`／`ShapeMismatch` は遅延ノードの通常実体化（従来と同じ relu → masked_fill → max の per-op 列）へ戻る
- Relu ノードは空のまま残す（add 構成で中間 Relu が空のまま残るのと同じ）。Relu の VJP は x だけを読むので問題ない。`Var::value()` で後から読まれたら lazy 再計算で同じ値になる
- 遅延させる条件: ① `BackendOps::fuses_relu_masked_fill_max()`（§6）が真 ② 入力ノードが値の空の `Op::Relu(x)` で、x が値の空いた view なら先に実体化し、実体化後に x が f32・contiguous ③ mask 変換が成功し shape が入力と一致 ④ numel > 0。1 つでも外れたら現行の eager 経路（挙動不変）

### 案 (b) `Op::MaskedFill` を遅延プランの葉（6 つ目の lazy elementwise 演算）にする

- `FusedOpKind` への variant 追加が要る。`FusedOpKind::` は非テストで 19 ファイルに出現（`tensor-core/src/fusion/plan.rs`、CPU・CUDA・Metal・ROCm の `run_fused` 照合、`row_kernel.rs`・`softmax.rs`・`rmsnorm.rs` の網羅 match、`tape.rs`）。mask が `NodeId` ではなく `Op` の payload の Tensor のため、`build_lazy_plan` の葉収集・`fallback_per_op`・`eval_fallback`・`elementwise_leaves_poisoned`・`effective_subtree_size`・`MAX_FUSED_CHAIN_LEN` の扱いも拡張が要る
- 副作用が全バックエンド・全利用者に及ぶ（masked_fill が常に遅延になる）

## 4. 比較（行数は推定）

| 観点 | (a) | (b) |
|---|---|---|
| autodiff 側の変更 | `tape.rs` +50、`var.rs` +45、`fused_fill_max.rs` 新規 +90、`extremum_ops.rs` +15、`lib.rs` +1。テスト別途 +250 | `fusion/plan.rs`・`tape.rs`・`var.rs` ほか 15 ファイル以上、+600 行以上 |
| backend 側の変更 | `backend_ops.rs` +40（2 メソッド＋単体テスト）。Metal のみ実装、CPU・CUDA・ROCm は無変更 | 全バックエンドの網羅 match・照合に新 variant の拒否処理が要る |
| VJP への影響 | 無し。Tape の Op・NodeId の順序・VJP は同じで、融合後も MaskedFill・Amax の値は set 済み。Relu だけ空だが VJP は読まない | VJP は同じだが、`vjp_reads_out_value` と create_graph 再生の確認範囲が広がる |
| 他の利用者 | 遅延は「入力が lazy Relu」かつ対応判定が真のときだけ。tril／triu・attention のマスク等は入力が Relu でなく従来の eager 経路。CPU・CUDA は対応判定が偽で完全に不変 | 全 masked_fill 利用者が lazy になり、`MAX_FUSED_CHAIN_LEN` による早期実体化の影響も受ける |
| 融合できないとき | 遅延ノードの通常実体化が relu → masked_fill の per-op 列を再現し bit 一致。**エラーの発生時点が masked_fill 呼び出しから最初の読み出しへ移る**（挙動差はここだけ） | `fallback_per_op` に masked_fill を教える必要がある |
| `Tape: Send` | `TapeNode` にフィールドを足さず `Op::MaskedFill` の payload も不変。対応判定は `&self` の trait メソッドで closure・`Rc`・`RefCell` を持ち込まない → 保たれる | 保たれるが変更面が広くレビュー負荷が高い |

**結論: (a) を採る**。既定案どおりで、(b) が明らかに小さいという反証は無い。

## 5. 融合の対象とする形

- 順伝播の列: `Op::Relu(x)`（未実体化・x は実体化済み）→ `Op::MaskedFill { mask, value }`（遅延）→ `Op::Amax { dim }`
- dtype は f32 のみ。x は contiguous、rank 3 の [N,C,T] を主対象。出力 shape は x と同形。numel > 0。u32 に収まること（`relu_add_max_model.rs` と同じ検査）
- dim は `Some(d)` で `plan_reduce_axis`（`reduce_model.rs`）が受理する軸 reduce。C3 は `Some(2)`（最内軸）。`None`（全軸縮約）は対象外で従来経路
- mask は f32 化済み（`!= 0.0` で選択）で x と同形（stride 0 の broadcast view 可）。初版は per-op と同様にホスト側で `contiguous()` に展開して upload する（バイト数も per-op と同じ。コンパクトな [N,1,T] のままカーネルで broadcast する最適化は、測って必要になったら別 issue）
- fill 値は任意の f32（C3 は `-1e9`）。カーネルは値をそのまま書くだけで有限性を仮定しない
- 対象は `amax` のみ。`amin`・`Var::max` は #5010 の範囲外（同じ入口関数で足せるが別 issue）
- x が view（reshape 等）の場合は対象（実体化後に contiguous のとき）。transpose など non-contiguous になる view は従来経路
- 対象外（Relu 以外の入力、入力が lazy 連鎖、非 contiguous、非 f32、`dim: None`）は融合せず従来経路

## 6. 後続 2 件の作業内容

### #5009（backend。`feat(backend-metal)`）

- `BackendOps` に既定付きで 2 メソッドを追加（CPU・CUDA・ROCm は既定のまま）:
  - `fn fuses_relu_masked_fill_max(&self) -> bool`（既定 false。Metal は macOS で true）。遅延を決める時点では `amax` が続くか分からないため、`Unsupported` の事後検出では足りず事前の対応判定が要る
  - `fn run_relu_masked_fill_max(&self, x, mask, value, dim) -> Result<(Tensor<f32>, Tensor<f32>), BackendError>`（既定 `Unsupported`。戻り値は `(masked_fill の出力, 軸 max)`。relu の中間値は返さない）
- Metal: `elementwise.rs` に `encode_masked_fill` を切り出し、同期版 `run_masked_fill_f32` はそれを呼ぶ形に分ける。新規 `relu_masked_fill_max_model.rs`（GPU 非依存の照合。`relu_add_max_model.rs` と同形）と `relu_masked_fill_max.rs`（`encode_relu` → `encode_masked_fill` → `encode_max_axis` を 1 回の `dispatch_sync` に積む）。形が合わなければデバイスに触れる前に `Unsupported`／`ShapeMismatch`。シェーダ側の境界検査は既存カーネルのまま維持（REQ-8）。unsafe は既存の Metal FFI の形の範囲
- 数値: per-op と同じ 3 カーネル・同じ引数順なので bit 一致。CPU 参照（`eval::masked_fill` ＋ `ops.max`）とは REQ-2 複合判定。許容誤差・依存は変えない
- テスト: 既定の単体テスト（`run_fused_then_max_default_returns_unsupported` と同形）、`#[cfg]` 非依存の照合モデルの単体テスト（Linux で実行）、Mac mini（Apple M4）の `#[ignore]` 実機テスト（雛形 `crates/facade/tests/metal_relu_mask_max_fused_real_device.rs`）

### #5010（配線。`perf(autodiff)`）

- `tape.rs`: `Op::is_deferred_eager`、§2.4 の各箇所に遅延ノード分岐、`materialize_deferred_masked_fill`
- `var.rs`: `masked_fill` の遅延条件（§3）と遅延ノードの push（値なしで push する内部関数を足す。`freeze_leaf_prefix`・`requires_grad` 集約・poison 伝播は `push_eager`／`push_lazy` と同じ規則）
- 新規 `fused_fill_max.rs` と `extremum_ops.rs` の `amax` 配線
- 確認項目: checkpoint（MaskedFill は非適格で解放されない）、hooks、`create_graph`（子テープでの再生時に遅延が起きても値が同じ）、`anomaly.rs`（値が空のノードは読み飛ばす。lazy な Add 等と同じ扱いで追加対応不要の見込み。要確認）、`backward_skip_out_value_tests`
- テスト: モックバックエンドの autodiff 統合テスト（`crates/autodiff/tests/fused_then_max.rs` と同型。融合呼び出しが 1 回・Relu ノードが空のまま・`Unsupported` 時に従来と bit 一致・勾配が bit 一致）、Metal 実機の `#[ignore]` テスト `fused_relu_fill_max_matches_materialized_path_bit_exact_metal`（順伝播と入力への勾配が融合あり・なしで bit 一致）、`c3_train_breakdown.rs` の `fill_loss_matches_add_first_step`・`mask_max_forward_matches` が通ること

## 7. 制約・未確認

- 公開 API（facade）は変えない。`c3_train_breakdown.rs` に新しい入口を足す案は採らない
- 未確認: `Var::value()` を融合の前に読むコード（hooks・利用者）では遅延が解除されて融合しない（従来経路と bit 一致）。融合の命中率は #5010 の実機テストで確認する
- checkpoint 区間をまたぐと融合のために `x` を再計算して値が残り、checkpoint の省メモリの利得が消える（値は正しい。挙動は変えない）
- スコープ外（必要になった時点で `out-of-scope-tracking.md` に従い issue で追跡）: `Var::max`／`amin` への展開、mask のコンパクト broadcast カーネル、効果測定（#5012）

## 8. view 入力の実体化（#5022）

conv1d の戻り値は `reshape` の view で、値が空のまま relu に渡るため遅延判定（x の値が必要）が外れ、融合が通っていなかった。`Var::masked_fill` が判定の前に `materialize_view_input_for_fill` で x を実体化する。view の実体化はコピーなしの別解釈で、融合しない場合の追加コストはほぼ無い。`fuses_relu_masked_fill_max` が偽の backend（CPU・CUDA・ROCm）では何もしない。
