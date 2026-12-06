# Metal の relu・マスク加算・時間軸 max を 1 回の往復で実行する（#4896）

C3 学習の順伝播 `relu → [N,1,T] マスク加算 → max(dim=2)` は Metal で 3 往復（各演算が upload・同期・download）だった（`train-c3-step-breakdown.md` §15.2。13.8 ms・step の 10.4%）。

## 方式の選択

- 案 1「Metal の `run_fused` を broadcast leaf に対応させる」は採らない。`Var::max` は入力を実体化してから別に `ops.max` を呼ぶため、`run_fused` を直しても最良で 2 往復になる。elementwise 融合ゲートは既定 OFF で、既定の反転は別の所有者判断（#3227）。
- 案 2「専用エントリ」を採る。`BackendOps::run_fused_then_max`（既定 `Unsupported`）を足し、`Var::max` が未実体化の入力連鎖に対して先に試す。`Unsupported`／`ShapeMismatch` なら同じプランで従来経路へ戻る。
- Metal は構造照合（leaf 添字順・Add オペランド順に非依存）に一致したときだけ、既存の `relu_f32`・`add_bcast_f32`・`reduce_max_axis_f32` を 1 回の `dispatch_sync` に順に積む。新しい MSL・`unsafe` はなく、per-op と同じカーネル列・オペランド順のため bit 一致する。
- 加算結果（Add ノードの値）も同時に読み戻して入力ノードへ set する。`Op::Max` の VJP が読む値は従来と同じ。

## 確認（Mac mini・Apple M4・T=256・5 round・warmup 10・計測 60）

- 一次データ: `docs/perf/logs/relu-mask-max-fused-4896/`（`before-T256/`・`after-T256/`・`summary.txt`・`tests/`・`gate_outer.log`）。改善前は `b2bb2921e`、改善後は本ブランチの実装コミット。ランナーは `run_breakdown_train_c3_fixed_t_4833.sh`（`C3_ROUND_GATE=1`）。
- 実機テスト（`--ignored`・release）pass: `relu_add_max_parity`（出力 bit 一致・1 呼び出しで `waitUntilCompleted` が 1 回・6 形×leaf 順×オペランド順。NaN・±0・−inf・全行パディング含む）、facade `metal_relu_mask_max_fused_real_device`（max 出力と x の勾配が Add 先行実体化の従来経路と bit 一致。CPU とは REQ-2 統一複合判定）。

| 項目（Metal） | 改善前 | 改善後 |
| --- | --- | --- |
| 層 0 の step（ms） | 133.1（133.0–133.3） | 128.6（128.3–128.7） |
| relu＋マスク＋max 順伝播（層 A・ms） | 13.9 | 8.8 |
| 層 B の relu_mask_max 順／逆（ms） | 5.1 / 3.8 | 3.3 / 3.8 |
| backward 全体（ms） | 72.9 | 73.1 |

- hard 条件: 全 run で loss 有限・padding 行ゼロ・最初の step の loss は 2.2082286（一致）。CPU の step は 78.0→78.3 ms（変化なし。CPU は専用エントリ非対応で従来経路）。
- 逆伝播へコストは移っていない（73.1 vs 72.9 ms）。

## 制約

- 対象は f32・rank≤既存 broadcast 上限・両 leaf contiguous・`dim=Some`・0 を含まない形のみ。外れたら従来経路。
- 層 A の relu＋マスク＋max は 8.8 ms 残る。残りの内訳は未分解。
- 他ジョブの確認は ps ゲート（`gate_outer.log`・round ゲート）のみ。Spotlight 待ちは行っていない（展開先を `.noindex` にしていない）。
