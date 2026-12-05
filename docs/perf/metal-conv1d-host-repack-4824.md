# Metal の conv1d で GEMM 前後のホスト側並べ直しを減らす（イシュー #4824）

`MetalBackendOps::gemm_batched`（`crates/backend-metal/src/ops.rs`）は、転置・バッチ broadcast の view を
ホストで `contiguous()` せず、借用スライスを 1 回 upload して strided カーネルへ渡す。
分類できない view（負 stride・範囲超過・実体化より大きい span）は従来の実体化経路へ落ちる。
数値は変えない（同じ `gemm_tiled_bias_act`。添字のみ異なる）。REQ-2 の判定・tolerance・baseline は不変。

## C3 の形（N=64・Cin=64・Cout=128・L=P=256・G=1・k=3/5/7）での並べ直し箇所

バイト数はコードからの解析値（推定）。実測は未取得。

| # | 箇所 | 並べ直しの内容 | 1 step の量 | 本変更 |
|---|------|--------------|------------|--------|
| F1 | 順伝播 `gemm_batched(w_mat, col)` | `w_mat` を N 回複製 | 約 30 MiB | 解消 |
| B1 | 逆伝播 dw `gemm_batched_fp32_strict(g4, col_t)` | `col_t` の転置コピー | 約 60 MiB | 解消 |
| B2 | 逆伝播 d_input `(w_mat_t, g4)` | 転置＋N 回複製 | 約 30 MiB | 解消 |
| B3 | 逆伝播 bias 勾配 `permute.contiguous()` | `[N,P,Cout]` 転置 | 約 24 MiB | 未対応 |
| X1 | `Var::conv1d` の `self.contiguous()` | 入力の実体化 | 約 12 MiB | 対象外 |
| X2 | 順伝播 bias 加算の broadcast 実体化 | bias を出力形状へ複製 | 約 24 MiB | 対象外 |

## 確認方法

- カウンタ: `GEMM_BATCHED_HOST_MATERIALIZE_COUNT`／`_BYTES`（従来経路で実体化した回数・バイト）と `GEMM_HOST_REPACK_COUNT`。
  view 経路では増えない。
- 実機テスト（`#[ignore]`）: `ops.rs` の `gemm_batched_*_view_*`（事前 contiguous 入力と bit 一致・カウンタ非増加）、
  `tests/gemm_batched_parity.rs`（REQ-2 複合判定）。実行は `make test-ignored-metal`。
- Linux で回る検査: `layout::batched_view_tests`・`make check-cross-metal-tests`。

## Mac 実機の測定結果

出典: `docs/perf/train-c3-step-breakdown.md` §9（PR #4834。Apple M4・T=256・5 round の中央値・改善後 `da974e005`）。

- AC1（達成）: conv1d 逆伝播の step 比は 47.9% → 42.7%（基準 47.7% 未満。141.5 → 73.1 ms）。
- AC2（達成）: メインスレッドの `Tensor::contiguous` は 49.6% → 18.0%（基準 50% から低下）。`gemm_batched` 経由の分は 28.6% → 0.0%。
- AC3（達成）: T=256 の最初の step の loss は Metal・CPU とも `2.2082286`、層 0 の最後の step の loss も全 round で `2.2040832` で一致。

注意: 改善後の測定は #4824・#4825・#4826 をまとめて入れた状態で、PR ごとの寄与は分離していない。

## 対象外・後続候補

- B3（autodiff の bias 勾配の直接縮約）・X1・X2・`Tensor::contiguous` 本体の高速化（CPU 側は #4825）。
