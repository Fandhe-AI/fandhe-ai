# conv1d の CPU 経路（im2col・並べ直し・確保）の削減（#4825）

## 変更

- `im2col`／`col2im`（`crates/backend-cpu/src/im2col.rs`）: contiguous 入力は slice の添字で直接読み書きする（要素ごとの `Tensor::get` をやめる）。加算順（`(kh,kw)` row-major の f64 逐次加算）は不変。
- `gemm_batched`（`crates/backend-cpu/src/ops.rs`）: batch 軸の broadcast と末尾 2 軸の転置を実体化せず、既存の NN／NT／TN カーネルへ slice で渡す。TT と一般 stride は従来どおり実体化する。
- `gemm_batched_fp32_strict` を CPU で override する（`gemm_fp32_strict` と `gemm` は同一カーネルのため bit 同一）。逆伝播の GEMM 2 本が既定合成（バッチごとの `Tensor` 確保）を通らなくなる。
- 数値は変えない。`gemm_batched_parity`（conv 形の broadcast・転置・TT・一般 stride）と `im2col` の単体テストで bit 一致を固定した。

## 計測

- 計測器: `crates/backend-cpu/tests/conv1d_cpu_path_perf.rs`（`--release --ignored`）。形は C3 の conv1d（N=64・Cin=64・Cout=128・L=256・k=3/5/7）。各段 5 回の中央値。
- 機体: x86_64 Linux（10 論理コア・他ジョブと共有で雑音が大きい。下の値は 1 回ずつの参考値）。
- 一次データ: `logs/cpu-conv1d-path-4825/before.txt`・`after.txt`。

| k | 変更前 合計 | 変更後 合計 |
|---|---|---|
| 3 | 294 ms | 23 ms |
| 5 | 595 ms | 34 ms |
| 7 | 683 ms | 52 ms |

変更後は別の run（15〜56 ms）でも同程度で、段ごとの桁は変わらない。

## Mac 実機の測定結果と残件

- 受け入れ条件 1・2 は Mac 実機で測定済み（出典: `docs/perf/train-c3-step-breakdown.md` §9・PR #4834。Apple M4・T=256・5 round の中央値・改善後 `da974e005`）。
  - AC1（達成）: conv1d の順伝播＋逆伝播は step の 82.3% → 66.9%（基準 82.6% 未満。順伝播 119.1 → 65.6 ms、逆伝播 242.2 → 92.2 ms）。
  - AC2（達成）: 層 C の標本で `contiguous` は 14.4% → 5.5%、im2col / col2im は 12.5% → 6.1%。
  - 注意: 改善後の測定は #4824・#4825・#4826 をまとめて入れた状態で、PR ごとの寄与は分離していない。
  - 受け入れ条件 3（既存の CPU 数値一致テスト）は PR #4831 の CI（Linux の `cargo test`）で通過。Mac 実機では CPU のテストを流していない。
- `Op::Conv2d` の d_bias の `permute().contiguous()`、`Var::conv1d` の入力 `contiguous()` の重複、`Tensor::contiguous` の汎用高速化は影響が全バックエンドに及ぶため扱っていない。
- `im2col.rs` の rayon 並列化は #4849 で入れた（下記「N 方向並列化の計測」）。strided view 経路は #4868 で追従した。

## N 方向並列化の計測（#4849）

- 実装: contiguous 経路の `im2col`／`col2im` を N 方向（`par_chunks_mut`）で並列化。各出力要素の書き手は 1 チャンクだけで、`col2im` の `(kh, kw)` row-major `f64` 逐次加算は不変。スレッド数に依らず bit 一致（`im2col.rs` の `parallel_matches_serial_bitwise`）。
- 閾値: `N >= 2` かつ仕事量 `>= 1 << 17`（im2col は出力要素数、col2im は出力要素数 × 窓サイズ）。`elementwise.rs` の閾値（`1 << 15`）より大きくしたのは、窓サイズ倍の仕事を持つ col2im と、メモリ律速の im2col の双方で小形状の後退を避けるため。小形状の交差点の精密な掃引は行っていない（参考値）。
- 計測（Linux 10 コア・共有機で雑音大・C3 形 N=64・Cin=64・L=256・`conv1d_cpu_path_stage_timings`・`RAYON_NUM_THREADS=1` が従来の逐次相当）:
  - col2im: 1 スレッド 17〜37 ms → 既定 5〜23 ms（k=5 で 26 → 6〜12 ms）。
  - im2col: 1 スレッド 10〜35 ms → 既定 3〜17 ms。
  - 合計は GEMM の rayon と競合し run ごとの揺れが大きく、有意な比較にならなかった。

## gemm_batched のバッチ方向並列（#4869）

- 実装: `gemm_batched_into`（`ops.rs`）が、バッチ数 `>= max(2, 実効スレッド数)` かつ 1 GEMM の `m*n*k <= 2^24` のときだけ、バッチを rayon で分け各 GEMM を直列（`gemm_blis_serial_with_transpose`）で計算する。それ以外は従来どおり GEMM 内の 2D 並列。
- 数値: 並列版と同じ `dispatch_region`・マイクロカーネルを使い K 方向の縮約順は不変（split-K なし）。変わるのは M・N の分け方だけで、bit 一致する（`ops.rs` の `batch_strategy_tests`・`gemm_batched_parity.rs` の C3 形）。
- aarch64 で SME が選ばれる形（本番 SME 経路の m,n>=256 かつ k>=64、および m=64 専用経路）は対象外で従来の並列経路へ戻す（直列版が NEON になりカーネルが変わるため。`batch_parallel_serial_eligible`）。
- 閾値の根拠: `sweep_batch_strategy`（`#[ignore]`・戦略を強制して交互に 5 回中央値）の x86_64 Linux 10 コア掃引（`logs/cpu-gemm-batched-4869/sweep-x86_64.txt`）。B=2〜256・NN／TN／NT で、256^3 以下は概ね 1.3 倍以上、C3 の 3 形（B=64）は 1.6〜2.9 倍（NN 1.58／2.64／2.95）速い。512^3 は B>=16 で 0.9〜1.6 倍と揺れるため上限 `2^24` で除外した。
- 注意: 計測機は他ジョブと共有（load average 約 23）で比が大きく揺れる。数値は参考値で、掃引の比の絶対値（10 倍超など）は雑音を含む。`conv1d_cpu_path_stage_timings` の前後比較も雑音で有意差を言えなかった。
- Mac mini（Apple M4）の C3 学習での測り直しは `docs/perf/train-c3-step-breakdown.md` §15（#4874）。この形では SME が選ばれずバッチ方向並列が通ったことを `sample` で確認した。SME が選ばれる形での効果と GB10 の affinity プールとの相互作用は未検証。

## stride 読み経路の N 方向並列化と行単位読み（#4868）

- 実装: 転置 view 入力（`as_view_slice` 経路）を contiguous 経路と同じ判定（`use_parallel`）で N 方向に rayon 並列化。有効 ow 区間（`valid_out_range`）を行ごとに 1 回求め、区間外は 0 のまま書かない。読み範囲は行単位で 1 回の `src.get(start..=last)` で検査し、最内ループは `get`・`checked_*` なしの一定 stride 読み（stride 1 は `copy_from_slice`）。算術を含まないコピーのため bit 一致（参照実装・contiguous 経路とのテストあり）。
- 計測（Linux 10 コア・共有機で雑音大・C3 形 N=64・Cin=64・L=256・`conv1d_cpu_path_strided_input_im2col` の `strided_im2col`・各 3 回）:
  - 変更前: k=3 で 7〜15 ms・k=5 で 7〜12 ms・k=7 で 17〜18 ms。
  - 変更後: k=3 で 1.4〜2.1 ms・k=5 で 2.4〜3.2 ms・k=7 で 3.6〜4.6 ms。
  - 並列化と行読みの寄与は分離していない（`RAYON_NUM_THREADS=1` 比較は未実施）。Linux の参考値。Mac mini の C3 学習での測り直しは `docs/perf/train-c3-step-breakdown.md` §15（#4874。3 件の寄与は分離していない）。

## conv 逆伝播の dW・db の f64 縮約の並列化（#5050）

- 実装: `crates/backend-cpu/src/grad_reduce.rs`。dW は inner 軸を 2048 要素ずつ、db はチャネルを 4 つずつの組に分け、出力側だけを rayon で並列化する。要素（チャネル）ごとの加算順・f64 昇格・最後の 1 回の downcast は `grad_reduce_ref` の逐次版と同一で、結果は bit 一致する（`tests/grad_reduce_par_parity.rs`。スレッド数 1・4・既定で確認）。呼び出しは `BackendOps::reduce_leading_axis_f64`／`bias_grad_channels_f64`（既定は逐次版。CPU だけがオーバーライド）経由で、Metal・CUDA は不変。
- 総要素数 `2^17` 未満・実効スレッド 1 以下は逐次版へ委譲する（性能だけの閾値）。
- 計測（x86_64 Linux 10 コア・共有機・`grad_reduce_par_perf`・5 回中央値。N=64・Cout=128・Cin=64）: dW k=3/5/7 が 0.238/0.407/0.522 ms から 0.067/0.122/0.120 ms、db（c=128・p=135）が 0.314 ms から 0.069 ms。Linux の参考値。
- イシュー記載の試作値（Mac mini M4・C3 形）は dW 1.28→0.35 ms・db 0.77→0.45 ms。M4 での 1 step の変化は未検証。再現は同一バイナリで main と本変更を framework-compare の C3 セル（5 round 中央値）で比べる。
