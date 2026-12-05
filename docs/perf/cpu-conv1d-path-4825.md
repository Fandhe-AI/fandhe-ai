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

## 未実施・残件

- 受け入れ条件 1・2（Apple M4 の `c3_train_breakdown --device cpu --seq-len 256` での conv1d 割合・`contiguous`／im2col の割合）は Mac mini での再計測が必要。測定器は本ブランチにない。
- `Op::Conv2d` の d_bias の `permute().contiguous()`、`Var::conv1d` の入力 `contiguous()` の重複、`Tensor::contiguous` の汎用高速化は影響が全バックエンドに及ぶため扱っていない。
- `im2col.rs` の rayon 並列化は `determinism_inventory` の allowlist（決定性の棚卸し）が要るため入れていない。
