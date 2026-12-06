# 学習 1 step フェーズ分解の実機実測と支配項の確定（イシュー #1010）

## 1. 目的・対応

イシュー #1010「CPU / CUDA / Metal の学習 1 step フェーズ分解を実機実測して
支配項を確定する」（親 #1008「学習・推論ループの固定費の診断と除去」）に
対応する実測記録。#1008 は「GEMM 単体差で説明できない 20〜40 倍差の主因は
固定費」と仮定して #1011〜#1028 を並べたが、どの区間が支配的かの実測は
本イシュー以前には存在しなかった。

計測ハーネスはイシュー #1009（PR #1055・2026-08-29 マージ済み）で実装済みの
`scripts/bench/framework-compare/bench-fandhe --task train --device <device>
--mode <fresh|reuse> --phases`。区間定義・JSONL スキーマ・`summarize.py`
(b'') 節の読み方は `scripts/bench/framework-compare/README.md`「`train
--phases`」節を正とし、本ドキュメントでは二重管理しない。

## 2. 計測プロトコル

- モデル: 784→256→10（ReLU）・バッチ 64・MSE・SGD lr=0.01（`--size 64`）
- `warmup=20` / `iters=80`（producer 側の既定値。`bench_common` 参照）
- **5 回計測**（`.claude/rules/coding-rust.md`）: 1 ラン目を表の生成元
  （`results-*-phases-0.4.0.jsonl`）、残り 4 ラン分を
  `results-*-phases-0.4.0-extra.jsonl` へ分離（`run_all.sh`/`run_all_cuda.sh`
  と異なり `results/raw/results*.jsonl` を初期化しないため専用ファイル名を
  用いた。環境 4/5 の既存計測と同じ「1 ラン目固定＋extra 分離」方針）
- 本表の数値は各ランの `median_s` 5 個の中央値（`statistics.median`）と
  範囲（min–max）。summarize.py 生成表（1 ラン目のみ）は §5 に個別記載
- 実行コマンド（両環境共通のループ本体）:

  ```bash
  ./target/release/bench-fandhe --task train --device <cpu|metal|cuda> \
    --size 64 --mode <fresh|reuse> --phases --out <dest.jsonl>
  ```

- 計測環境:
  - 環境 A: Apple M4 Max・macOS 26.6.2 (25G83)・rustc/cargo 1.96.0
    （ローカル直接実行。デバイス cpu・metal）
  - 環境 B: DGX Spark GB10（sm_121）・NVIDIA driver 580.173.02・
    CUDA 13.0 V13.0.88（nvcc）・Ubuntu 24.04 aarch64・rustc/cargo 1.97.0
    （SSH リモート実行。デバイス cuda・cpu。`docs/real-hardware-
    verification-env.md` §2〜4 準拠）
- 計測日: 2026-08-31
- **版差の注記**: `fandhe-ai =0.4.0`（crates.io 公開版。2026-08-29 公開）を
  計測している。現 main（#1055 以降・PR #1078〜#1081 のマージ後）とは
  内訳が異なる。詳細は §7 を参照

## 3. 内訳表（5 ラン中央値・範囲・step_total 比）

生データ: `results/raw/results-m4max-phases-0.4.0.jsonl`（+ `-extra.jsonl`）・
`results/raw/results-dgx-phases-0.4.0.jsonl`（+ `-extra.jsonl`）。両環境とも
`skipped-*-phases-0.4.0.log` は空（全実行成功。捏造していないことの証跡）、
`python3 summarize.py <jsonl> --strict` は exit 0（§5 の 1 ラン目単体で確認）。

「step_total 比」は当該行の 5 ラン中央値 ÷ step_total の 5 ラン中央値。
sub-µs の値（`0.0 µs` 表示）は `_safe_phase_time_s` により有効値として扱う
（9 桁固定小数シリアライズ自体は ns 単位を表現できるため丸まらないが、
sub-100 ns 区間は計時クロックの分解能未満の標本で連続する `Instant::now()`
が同一時刻を返し区間長が 0 と計測されることがあるため。`summarize.py`
`_safe_phase_time_s` docstring 参照）。

### 3.1 CPU / Apple M4 Max

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 0.0 µs [0.0, 0.0] | 0.0% | 0.0 µs [0.0, 0.0] | 0.0% |
| leaf_register | 0.4 µs [0.4, 0.5] | 0.0% | 0.2 µs [0.1, 0.2] | 0.0% |
| forward / forward_resident | 726.5 µs [705.0, 736.7] | 4.5% | 726.4 µs [712.1, 731.3] | 4.5% |
| loss_readout | 0.0 µs [0.0, 0.0] | 0.0% | 0.0 µs [0.0, 0.0] | 0.0% |
| **backward** | **15.413 ms [15.385, 15.457]** | **95.2%** | **15.396 ms [15.374, 15.439]** | **94.9%** |
| param_readout | 19.1 µs [18.9, 21.1] | 0.1% | — | — |
| host_sgd | 29.8 µs [29.0, 30.9] | 0.2% | — | — |
| apply_params | 0.2 µs [0.1, 0.3] | 0.0% | — | — |
| device_update | — | — | 112.6 µs [110.2, 122.8] | 0.7% |
| tape_drop | 0.8 µs [0.7, 0.9] | 0.0% | 0.8 µs [0.7, 0.8] | 0.0% |
| **step_total** | **16.199 ms [16.133, 16.239]** | 100.0% | **16.224 ms [16.172, 16.300]** | 100.0% |
| init_s（reuse のみ） | — | — | 101.9 µs（1 ラン目実測。§5 参照） | — |

### 3.2 Metal / Apple M4 Max

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 17.4 µs [15.9, 19.0] | 0.1% | 18.7 µs [17.6, 21.7] | 0.1% |
| leaf_register | 0.5 µs [0.5, 0.6] | 0.0% | 0.2 µs [0.2, 0.3] | 0.0% |
| forward / forward_resident | 2.233 ms [2.159, 2.268] | 12.3% | 1.776 ms [1.708, 1.838] | 9.5% |
| loss_readout | 0.0 µs [0.0, 0.0] | 0.0% | 0.0 µs [0.0, 0.0] | 0.0% |
| **backward** | **15.812 ms [15.742, 15.903]** | **87.0%** | **15.746 ms [15.726, 15.837]** | **84.1%** |
| param_readout | 20.2 µs [19.5, 20.6] | 0.1% | — | — |
| host_sgd | 30.3 µs [28.8, 30.9] | 0.2% | — | — |
| apply_params | 0.2 µs [0.2, 0.2] | 0.0% | — | — |
| device_update | — | — | 1.253 ms [1.193, 1.282] | 6.7% |
| tape_drop | 0.8 µs [0.7, 0.8] | 0.0% | 1.1 µs [1.0, 1.2] | 0.0% |
| **step_total** | **18.180 ms [18.072, 18.254]** | 100.0% | **18.727 ms [18.713, 18.950]** | 100.0% |
| init_s（reuse のみ） | — | — | 26.199 ms（1 ラン目実測。§5 参照） | — |

### 3.3 CPU / DGX Spark GB10（Ubuntu aarch64）

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 0.2 µs [0.2, 0.2] | 0.0% | 0.1 µs [0.1, 0.1] | 0.0% |
| leaf_register | 1.1 µs [1.1, 1.2] | 0.0% | 0.1 µs [0.1, 0.2] | 0.0% |
| forward / forward_resident | 2.016 ms [1.614, 2.427] | 14.1% | 1.460 ms [1.346, 1.590] | 10.4% |
| loss_readout | 0.1 µs [0.1, 0.2] | 0.0% | 0.0 µs [0.0, 0.1] | 0.0% |
| **backward** | **11.992 ms [11.871, 12.037]** | **84.1%** | **12.478 ms [12.302, 12.492]** | **89.1%** |
| param_readout | 32.7 µs [28.1, 33.6] | 0.2% | — | — |
| host_sgd | 47.1 µs [43.8, 57.2] | 0.3% | — | — |
| apply_params | 0.5 µs [0.4, 0.5] | 0.0% | — | — |
| device_update | — | — | 116.2 µs [115.1, 116.6] | 0.8% |
| tape_drop | 2.2 µs [2.1, 2.3] | 0.0% | 1.7 µs [1.7, 1.7] | 0.0% |
| **step_total** | **14.255 ms [14.001, 14.522]** | 100.0% | **14.010 ms [13.804, 14.182]** | 100.0% |
| init_s（reuse のみ） | — | — | 618.0 µs（1 ラン目実測。§5 参照） | — |

### 3.4 CUDA / DGX Spark GB10（sm_121）

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 3.3 µs [3.3, 3.4] | 0.0% | 2.9 µs [2.8, 3.1] | 0.0% |
| leaf_register | 0.9 µs [0.9, 1.0] | 0.0% | 0.1 µs [0.1, 0.1] | 0.0% |
| forward / forward_resident | 232.3 µs [230.8, 233.3] | 1.9% | 263.5 µs [261.6, 266.4] | 2.2% |
| loss_readout | 0.0 µs [0.0, 0.0] | 0.0% | 0.0 µs [0.0, 0.0] | 0.0% |
| **backward** | **11.884 ms [11.878, 11.916]** | **97.3%** | **11.895 ms [11.778, 11.918]** | **97.3%** |
| param_readout | 34.2 µs [30.7, 39.8] | 0.3% | — | — |
| host_sgd | 53.1 µs [52.7, 53.7] | 0.4% | — | — |
| apply_params | 0.2 µs [0.2, 0.3] | 0.0% | — | — |
| device_update | — | — | 57.8 µs [57.0, 58.4] | 0.5% |
| tape_drop | 2.5 µs [2.4, 2.5] | 0.0% | 3.0 µs [2.9, 3.1] | 0.0% |
| **step_total** | **12.211 ms [12.205, 12.245]** | 100.0% | **12.224 ms [12.108, 12.249]** | 100.0% |
| init_s（reuse のみ） | — | — | 214.073 ms（1 ラン目実測。§5 参照） | — |

## 4. 支配項トップ 3（バックエンド別・確度付き）

判定基準: (i) 5 ラン中の比率のばらつきが小さいか、(ii) fresh/reuse 間で
同じ結論になるか、(iii) 区間の定義上その区間に閉じた API 呼び出しか
（README「実行時間区間の定義」節参照）。3 条件を満たせば「高」、
1〜2 条件のみなら「中」、区間の定義に前提が残る場合は「低」とする。

### CPU（M4 Max・DGX Spark 共通）

1. **backward（確度: 高）**: 83.6〜95.2%。両環境・両 mode で一貫して圧倒的
   多数を占め、5 ラン範囲の幅も相対的に小さい。CPU の backward は
   `crates/backend-cpu` の VJP 経路（matmul 転置・reduction・rayon 分割を
   含む）に完全に閉じており、区間帰属の曖昧さがない
2. **forward / forward_resident（確度: 中）**: 4.5〜14.1%。DGX Spark CPU
   fresh の範囲が [1.614, 2.427] ms と比較的広く（他 20 コア環境の
   スケジューリング揺らぎと推定）、M4 Max ほど安定しない
3. **device_update / param_readout+host_sgd+apply_params（確度: 中）**:
   合計で 0.3〜1.0% 程度。数値自体は小さいが両環境で一貫した順位

### Metal（M4 Max）

1. **backward（確度: 高）**: 84.1〜87.0%。CPU ほど支配的ではないが依然
   最大区間で、5 ラン範囲の幅も小さい
2. **forward / forward_resident（確度: 中）**: 9.5〜12.3%。CPU の同区間
   より比率が高く、Metal のディスパッチオーバーヘッドが上乗せされている
   と推定されるが、本区間はコマンドバッファのエンコード〜完了待ちを含み
   `docs/backend-metal-command-batching-design.md` のバッチング境界と
   厳密には対応しないため「中」とする
3. **device_update（reuse のみ。確度: 低）**: 6.7%。README の制約注記
   （reuse の非同期発行分は次 step の `forward_resident` へ計上されうる）
   により、本区間の実測値は実際の更新コストを過小評価している可能性が
   ある。真の支配項順位は forward_resident との合算で見るべき

### CUDA（DGX Spark GB10）

1. **backward（確度: 高）**: 97.3%（fresh/reuse とも同値）。3 バックエンド
   中最も支配的で、5 ラン範囲も 12.205〜12.249 ms と極めて狭い
2. **forward / forward_resident（確度: 中）**: 1.9〜2.2%。README の制約
   注記（同期待ちは `loss_readout` へ計上）により、CUDA 側の非同期実行
   モデル（`docs/backend-cuda-async-execution-design.md`）下での区間帰属
   には限界がある
3. **device_update（reuse のみ。確度: 低）**: 0.5%。Metal と同じ理由
   （非同期発行分の次 step 計上の可能性）で「低」とする

## 5. summarize.py 生成表（1 ラン目・`--strict` exit 0）

<details>
<summary>M4 Max（<code>results-m4max-phases-0.4.0.jsonl</code>）</summary>

```
$ python3 summarize.py results/raw/results-m4max-phases-0.4.0.jsonl --strict
（exit 0）
```

#### CPU / fresh

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| leaf_register | 0.4 µs | 0.4 µs | 0.4 µs | 0.0% |
| forward | 705.0 µs | 627.0 µs | 752.1 µs | 4.4% |
| loss_readout | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| backward | 15.385 ms | 15.358 ms | 15.413 ms | 95.4% |
| param_readout | 18.9 µs | 18.8 µs | 19.0 µs | 0.1% |
| host_sgd | 29.0 µs | 27.8 µs | 30.1 µs | 0.2% |
| apply_params | 0.1 µs | 0.1 µs | 0.2 µs | 0.0% |
| tape_drop | 0.7 µs | 0.7 µs | 0.8 µs | 0.0% |
| step_total | 16.133 ms | 16.052 ms | 16.197 ms | 100.0% |

#### CPU / reuse（初期化 init_s: 101.9 µs）

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| leaf_register | 0.1 µs | 0.1 µs | 0.2 µs | 0.0% |
| forward_resident | 726.4 µs | 634.8 µs | 768.8 µs | 4.5% |
| loss_readout | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| backward | 15.381 ms | 15.312 ms | 15.424 ms | 94.9% |
| device_update | 110.2 µs | 109.8 µs | 111.8 µs | 0.7% |
| tape_drop | 0.7 µs | 0.7 µs | 0.9 µs | 0.0% |
| step_total | 16.211 ms | 16.054 ms | 16.287 ms | 100.0% |

#### Metal / fresh

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 18.9 µs | 15.4 µs | 25.2 µs | 0.1% |
| leaf_register | 0.5 µs | 0.5 µs | 0.7 µs | 0.0% |
| forward | 2.228 ms | 2.123 ms | 2.374 ms | 12.2% |
| loss_readout | 0.0 µs | 0.0 µs | 0.1 µs | 0.0% |
| backward | 15.812 ms | 15.768 ms | 15.904 ms | 86.8% |
| param_readout | 19.5 µs | 19.3 µs | 20.3 µs | 0.1% |
| host_sgd | 28.8 µs | 28.0 µs | 29.8 µs | 0.2% |
| apply_params | 0.2 µs | 0.2 µs | 0.2 µs | 0.0% |
| tape_drop | 0.7 µs | 0.7 µs | 0.8 µs | 0.0% |
| step_total | 18.212 ms | 18.038 ms | 18.379 ms | 100.0% |

#### Metal / reuse（初期化 init_s: 26.199 ms）

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 18.4 µs | 16.2 µs | 24.2 µs | 0.1% |
| leaf_register | 0.2 µs | 0.2 µs | 0.2 µs | 0.0% |
| forward_resident | 1.776 ms | 1.460 ms | 2.072 ms | 9.5% |
| loss_readout | 0.0 µs | 0.0 µs | 0.1 µs | 0.0% |
| backward | 15.730 ms | 15.517 ms | 15.831 ms | 84.1% |
| device_update | 1.222 ms | 1.097 ms | 1.411 ms | 6.5% |
| tape_drop | 1.1 µs | 1.0 µs | 1.3 µs | 0.0% |
| step_total | 18.713 ms | 18.353 ms | 19.321 ms | 100.0% |

</details>

<details>
<summary>DGX Spark GB10（<code>results-dgx-phases-0.4.0.jsonl</code>）</summary>

```
$ python3 summarize.py results/raw/results-dgx-phases-0.4.0.jsonl --strict
（exit 0）
```

#### CPU / fresh

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 0.2 µs | 0.2 µs | 0.2 µs | 0.0% |
| leaf_register | 1.1 µs | 1.0 µs | 1.3 µs | 0.0% |
| forward | 2.024 ms | 1.374 ms | 2.710 ms | 14.2% |
| loss_readout | 0.1 µs | 0.0 µs | 0.2 µs | 0.0% |
| backward | 11.918 ms | 11.855 ms | 12.006 ms | 83.6% |
| param_readout | 29.7 µs | 27.4 µs | 33.6 µs | 0.2% |
| host_sgd | 57.2 µs | 42.2 µs | 422.9 µs | 0.4% |
| apply_params | 0.4 µs | 0.4 µs | 0.5 µs | 0.0% |
| tape_drop | 2.2 µs | 1.8 µs | 214.1 µs | 0.0% |
| step_total | 14.255 ms | 13.602 ms | 14.879 ms | 100.0% |

#### CPU / reuse（初期化 init_s: 618.0 µs）

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 0.1 µs | 0.1 µs | 0.2 µs | 0.0% |
| leaf_register | 0.1 µs | 0.1 µs | 0.2 µs | 0.0% |
| forward_resident | 1.468 ms | 1.354 ms | 1.763 ms | 10.5% |
| loss_readout | 0.1 µs | 0.0 µs | 0.1 µs | 0.0% |
| backward | 12.463 ms | 12.217 ms | 12.482 ms | 89.0% |
| device_update | 115.9 µs | 114.6 µs | 116.2 µs | 0.8% |
| tape_drop | 1.7 µs | 1.6 µs | 1.9 µs | 0.0% |
| step_total | 14.010 ms | 13.813 ms | 14.376 ms | 100.0% |

#### CUDA / fresh

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 3.3 µs | 3.2 µs | 3.4 µs | 0.0% |
| leaf_register | 0.9 µs | 0.9 µs | 1.0 µs | 0.0% |
| forward | 232.5 µs | 231.4 µs | 233.9 µs | 1.9% |
| loss_readout | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| backward | 11.916 ms | 11.897 ms | 11.961 ms | 97.3% |
| param_readout | 37.8 µs | 32.4 µs | 42.6 µs | 0.3% |
| host_sgd | 53.3 µs | 52.1 µs | 53.9 µs | 0.4% |
| apply_params | 0.2 µs | 0.2 µs | 0.3 µs | 0.0% |
| tape_drop | 2.4 µs | 2.3 µs | 2.5 µs | 0.0% |
| step_total | 12.245 ms | 12.227 ms | 12.295 ms | 100.0% |

#### CUDA / reuse（初期化 init_s: 214.073 ms）

| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |
| --- | --- | --- | --- | --- |
| tape_build | 3.1 µs | 3.0 µs | 3.3 µs | 0.0% |
| leaf_register | 0.1 µs | 0.1 µs | 0.1 µs | 0.0% |
| forward_resident | 266.4 µs | 265.4 µs | 267.9 µs | 2.2% |
| loss_readout | 0.0 µs | 0.0 µs | 0.0 µs | 0.0% |
| backward | 11.918 ms | 11.904 ms | 11.940 ms | 97.3% |
| device_update | 57.0 µs | 56.7 µs | 57.2 µs | 0.5% |
| tape_drop | 2.9 µs | 2.8 µs | 3.0 µs | 0.0% |
| step_total | 12.249 ms | 12.235 ms | 12.273 ms | 100.0% |

</details>

## 6. イシューの候補仮説の採否

イシュー #1010 が挙げていた候補仮説（`to_vec`/`from_slice`/
`apply_parameters` の再確保・小形状での rayon 分割オーバーヘッド・`bind`
の毎 step 再構築）は、3 バックエンド全てで **棄却** される。これらの
候補が該当しうる区間（`param_readout`・`host_sgd`・`apply_params`・
`leaf_register`）は合計しても 0.1〜1.0% に留まり、支配項は一貫して
**backward 単独**（83.6〜97.3%）である。

`bind`（`leaf_register` に含まれる。README「実行時間区間の定義」参照）は
全環境・全 mode で 0.0〜1.3 µs であり、step_total 比 0.0% で計測誤差の
範囲内にとどまる。#1026 で `bind`/`to_vec` 系の最適化が既に main へ
マージ済みだが、今回の 0.4.0 計測（#1026 以前のビルド）時点でも当該区間
はそもそも支配的ではなかったことが確認できる。

**backward 内部の切り分け**: CPU の backward（VJP の転置コピー・小形状
GEMM の rayon 分割・reduction 等）は本ハーネスでは区間分解できない
（0.4.0 は crates.io 公開版のため内部計測点を持たない）。macOS
`sample`/`xctrace`・Linux `perf` によるホットスポット採取は
**未実施**（本セッションが到達できた環境・時間内では実施しなかった。
捏造しない方針により「未実施」と明記する）。

## 7. 版差の注記

本計測は `fandhe-ai =0.4.0`（crates.io 公開版。2026-08-29 公開）を対象と
する。現 main（本ドキュメント作成時点）は以下の PR が既にマージ済みで
あり、0.4.0 とは学習 1 step の内訳が異なりうる:

| PR | 内容 |
|---|---|
| #1078 | MSE loss の reduction を単一カーネルへ融合 |
| #1079 | Linear の epilogue 融合（bias + ReLU）を学習経路へ結線 |
| #1080 | view 系ノード（reshape/transpose）の再計算方式化 |
| #1081 | 学習ループで tape を再利用可能にする（ノードクリア API） |
| #1026・#1027 | `bind`/`to_vec` 系の再確保削減（イシュー本文の候補仮説対象） |

これらは主に forward・tape_build・param 更新経路に効くと想定される
変更であり、本計測が示す「backward が支配的」という結論そのものへの
影響は小さいと考えられるが、実際の比率は再計測でのみ確定できる。次回
crates.io 公開後、同一手順（`--task train --phases`・5 ラン中央値）での
再計測を推奨する（#1083 と同じ枠組み。新規 Issue は起票せず、優先順位
提案として #1008 へコメントする）。

**v0.6.0 ピンでの再計測は §10〜§13（イシュー #1145）を参照。**

## 8. 後続 Issue 優先順位の更新案

#1008 配下の残る open Issue（#1011 CUDA 同期廃止・#1015 Metal コマンド
バッファ統合・#1025 CUDA fresh N=2048 固有オーバーヘッド）は、いずれも
本計測が「支配項ではない」と示した区間（forward・device_update・
loss_readout 付近の同期待ち）に対する最適化である。backward が
83.6〜97.3% を占める現状を踏まえると、これらの相対優先度は当初想定より
下がる可能性がある。一方で backward 自体の内部最適化（matmul VJP の
transpose コピー・小形状閾値・reduction 融合）を対象にした Issue は
#1008 配下に現時点で存在しない。

提案（`out-of-scope-tracking.md` に従い提案に留め、Issue の付け替え・
新規起票は行わない。#1008 へのコメントで提示する）:

1. **最優先候補**: backward 内部（`matmul` VJP・transpose ゼロコピー
   経路の gemm 結線状況・reduction）のプロファイリングと最適化候補の
   洗い出し（新規 Issue 化はユーザー判断に委ねる）
2. #1011（CUDA 同期廃止）・#1015（Metal コマンドバッファ統合）は
   forward/device_update 区間（CUDA 1.9〜2.2%・Metal 6.7〜12.3%）が
   対象であり、backward 最適化と比べ総 step_total 短縮への寄与は小さい
   と推定されるため優先度を下げる候補
3. #1025（CUDA fresh N=2048 固有オーバーヘッド）は GEMM 単体の形状依存
   問題であり、本計測（学習 1 step、size=64 固定）の対象外。優先順位の
   判断材料としては別軸で扱う

### 8.1 更新履歴（2026-09-05・イシュー #1151・v0.6.0 実測反映）

上記の提案 1〜3 は 0.4.0 実測（イシュー #1010）時点のもの。#1008 は
クローズ済み（配下の #1011・#1015・#1025 はいずれも完了）であり、
本節の提案 2・3 が対象とした Issue は既に解消済みである。backward が
支配項であるという結論・提案 1（backward 内部の最適化候補洗い出し）は
v0.6.0 実測（§11・§12）でも変わらない。v0.6.0 実測を踏まえた更新版の
後続 Issue 優先順位・起票案は §15.4・§15.6 を参照。

## 9. 検証結果サマリ

- `scripts/bench/framework-compare/summarize_test.py`: 全 pass（新規
  8 テスト追加。`_safe_phase_time_s` の境界値・phase 行の 0 値許容・
  `step_total`/`init_s` の 0 値は引き続き無効）
- `python3 summarize.py results/raw/results-m4max-phases-0.4.0.jsonl
  --strict`: exit 0
- `python3 summarize.py results/raw/results-dgx-phases-0.4.0.jsonl
  --strict`: exit 0
- `python3 summarize.py --strict`（既存 `results/raw/*.jsonl` 全件。
  回帰確認）: 変更前後で stdout/stderr が完全一致（既存 exit 2 は
  Burn(wgpu) Metal GEMM の既知不一致 `docs/perf/burn-wgpu-metal-gemm-
  zero-result.md` によるもので本 PR と無関係）
- `results/raw/skipped-m4max-phases-0.4.0.log`・
  `results/raw/skipped-dgx-phases-0.4.0.log`: いずれも空（全実行成功）
- `cargo fmt --all --check && cargo clippy --workspace --all-targets --
  -D warnings && cargo test -p bench-common -p bench-fandhe`
  （`scripts/bench/framework-compare/` workspace。Rust 側は無変更のため
  回帰確認のみ）: pass

## 10. v0.6.0 再計測（イシュー #1145）

### 10.1 目的・対応

イシュー #1145「v0.6.0 ピンの学習・推論 1 step を CPU/CUDA/Metal でフェーズ
分解実測し支配項を更新する」に対応する再計測記録。§7 のとおり §1〜9 は
`fandhe-ai =0.4.0`（2026-08-29 公開）時点の実測であり、その後 main へ
マージされた以下の PR は本計測が示す内訳（backward 支配）に影響しうる:

| PR | 内容 |
|---|---|
| #1078 | MSE loss の reduction を単一カーネルへ融合 |
| #1079 | Linear の epilogue 融合（bias + ReLU）を学習経路へ結線 |
| #1080 | view 系ノード（reshape/transpose）の再計算方式化 |
| #1081 | 学習ループで tape を再利用可能にする（ノードクリア API） |
| #1011 | CUDA 都度同期の廃止 |
| #1059 | resident forward/backward 経路の変更（reuse モード） |

対象は `fandhe-ai =0.6.0`（crates.io 公開版。2026-09-02 公開。
`scripts/bench/framework-compare/bench-fandhe/Cargo.toml` の現行ピン）。
**単一系列（registry 解決）のみを対象とし、HEAD path patch の参考系列は
本イシューの対象外とする**。本イシュー実装時点の HEAD の Rust コードは
v0.6.0 タグと同一ではない（`git diff v0.6.0..HEAD -- crates/` は
`crates/backend-cpu/src/gemm_blis/mod.rs`・`crates/backend-cpu/src/rmsnorm.rs`
〈CPU GEMM 本番経路変更 #1174 を含む〉、`crates/backend-cuda`・
`crates/backend-metal` 配下の多数のカーネル・テスト変更を含む差分を
示す）。参考系列を追加しない理由は「HEAD と v0.6.0 のコードが同一だから」
ではなく、本イシューのスコープが registry の `=0.6.0` 版の再計測に限定
されるためである。したがって §10〜§12 の実測値・変化率は
**`fandhe-ai =0.6.0`（registry 解決）というピン留めされたバージョンに
限定された結果**であり、本 PR 時点の HEAD（`main`）における性能を
示すものではない点に注意する。

### 10.2 計測プロトコル

- モデル・warmup/iters・5 回計測方針は §2 と同一（`--size 64`・
  `warmup=20`・`iters=80`・1 ラン目を主表の生成元、残り 4 ラン分を
  `-extra.jsonl` へ分離）
- 実行コマンド（両環境共通）:

  ```bash
  ./target/release/bench-fandhe --task train --device <cpu|metal|cuda> \
    --size 64 --mode <fresh|reuse> --phases --out <dest.jsonl>
  ```

- 計測環境:
  - 環境 18: Apple M4 Max・macOS 26.6.2 (25G83)・rustc/cargo 1.96.0
    （ローカル直接実行。デバイス cpu・metal）
  - 環境 19: DGX Spark GB10（sm_121）・NVIDIA driver 580.173.02・
    CUDA 13.0 V13.0.88（nvcc）・Ubuntu 24.04 aarch64・rustc/cargo 1.97.0
    （SSH リモート実行。デバイス cuda・cpu。イシュー固有の隔離ディレクトリ
    `~/work/rust-ai-library-run-1145`・`CARGO_TARGET_DIR` 分離で他 Issue の
    並行実行との競合を避けた。`docs/real-hardware-verification-env.md`
    §2〜4 準拠）
- 計測日: 2026-09-05
- 実行前後で `nvidia-smi --query-gpu=utilization.gpu`・
  `--query-compute-apps` を確認し、GPU 使用率 0%・既知の常駐プロセス
  （計測に無関係と確認済み）以外のプロセスがないことを確認した。
  M4 Max はローカルマシン上で他
  worktree（別 Issue）の cargo テストが並行実行されており負荷混入が
  あったため §10.4 に記録する（値は平滑化・除外しない）
- `cargo tree -p bench-fandhe --depth 1 --locked` は両環境とも
  `fandhe-ai v0.6.0`（registry 解決・`(path: …)` なし）を確認済み

### 10.3 集計スニペット（再現用）

```python
import json, statistics, collections
rows = [json.loads(l) for f in (
    "results/raw/results-<env>-phases-0.6.0.jsonl",
    "results/raw/results-<env>-phases-0.6.0-extra.jsonl",
) for l in open(f) if l.strip()]
g = collections.defaultdict(list)
for r in rows:
    assert r["task"] == "train_phases" and r["version"] == "0.6.0"
    g[(r["device"], r["mode"], r["phase"])].append(r["median_s"])
for k, v in sorted(g.items()):
    assert len(v) == 5, k
    print(k, statistics.median(v), min(v), max(v))
```

「step_total 比」の定義は §3 と同一（当該行の 5 ラン中央値 ÷ step_total
の 5 ラン中央値）。reuse の `init_s` は 1 ラン目実測値（§3 と同じ扱い）。

### 10.4 計測時の負荷混入について

M4 Max 実測中、同一マシン上で別 worktree（別 Issue の並列実装セッション）
の `cargo test` が CPU を占有する時間帯があった（計測直前に `ps` で
確認・load average 約 5〜7）。DGX Spark GB10 は計測前後とも
`utilization.gpu` 0%・既知の常駐プロセス（計測に無関係と確認済み）
以外のプロセスなしを確認しており、負荷混入は M4 Max 側のみと考えられる。
`min–max` の範囲を平滑化せずそのまま記載することで影響を可視化した
（§11 の範囲列を参照。とくに `forward`/`tape_build` 系の µs オーダーの
フェーズで範囲が広い傾向がある）。値そのものの再計測は行わず、範囲を
含めて実測事実として記録する。

## 11. 内訳表（v0.6.0・5 ラン中央値・範囲・step_total 比）

生データ: `results/raw/results-m4max-phases-0.6.0.jsonl`（+ `-extra.jsonl`）・
`results/raw/results-dgx-phases-0.6.0.jsonl`（+ `-extra.jsonl`）。両環境とも
`skipped-*-phases-0.6.0.log` は空（全実行成功。捏造していないことの証跡）、
`python3 summarize.py <jsonl> --strict` は主表（1 ラン目）で exit 0。
`-extra.jsonl`（2〜5 ラン目・4 ラン分を 1 ファイルへ集約）を単独で
`--strict` に渡すと exit 2 になるが、これは §3 の 0.4.0 実測（
`results-*-phases-0.4.0-extra.jsonl`）と同一の既知挙動であり本計測固有の
不具合ではない（`--strict` の単一ファイル検証は 1 run 1 行を前提とする
ため、同一 phase_index が複数ラン分重複する `-extra.jsonl` は「重複」
として無効行扱いになる。§14 参照）。

### 11.1 CPU / Apple M4 Max

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 0.0 µs [0.0 µs, 0.1 µs] | 0.0% | 0.0 µs [0.0 µs, 0.0 µs] | 0.0% |
| leaf_register | 0.6 µs [0.5 µs, 1.4 µs] | 0.0% | 0.2 µs [0.2 µs, 0.4 µs] | 0.0% |
| forward | 562.7 µs [510.0 µs, 621.4 µs] | 3.3% | 501.3 µs [481.6 µs, 520.7 µs] | 6.3% |
| loss_readout | 0.0 µs [0.0 µs, 0.1 µs] | 0.0% | 0.0 µs [0.0 µs, 0.1 µs] | 0.0% |
| backward | 16.540 ms [16.489 ms, 16.959 ms] | 96.5% | 7.266 ms [7.244 ms, 7.337 ms] | 91.7% |
| param_readout | 21.7 µs [21.3 µs, 25.1 µs] | 0.1% | — | — |
| host_sgd | 33.2 µs [32.1 µs, 34.3 µs] | 0.2% | — | — |
| apply_params | 0.4 µs [0.3 µs, 0.8 µs] | 0.0% | — | — |
| device_update | — | — | 137.7 µs [137.4 µs, 138.8 µs] | 1.7% |
| tape_drop | 0.8 µs [0.8 µs, 1.9 µs] | 0.0% | 0.5 µs [0.4 µs, 0.7 µs] | 0.0% |
| **step_total** | **17.137 ms [17.125 ms, 17.528 ms]** | 100.0% | **7.926 ms [7.911 ms, 7.998 ms]** | 100.0% |
| init_s（reuse のみ） | — | — | 185.0 µs（1 ラン目実測） | — |

### 11.2 Metal / Apple M4 Max

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 38.7 µs [16.7 µs, 71.7 µs] | 0.2% | 33.2 µs [14.2 µs, 54.5 µs] | 0.4% |
| leaf_register | 0.9 µs [0.5 µs, 1.6 µs] | 0.0% | 0.3 µs [0.1 µs, 0.4 µs] | 0.0% |
| forward | 1.985 ms [1.882 ms, 2.013 ms] | 10.5% | 1.375 ms [1.304 ms, 1.426 ms] | 15.3% |
| loss_readout | 0.1 µs [0.0 µs, 0.1 µs] | 0.0% | 0.0 µs [0.0 µs, 0.1 µs] | 0.0% |
| backward | 16.871 ms [16.718 ms, 17.087 ms] | 88.9% | 7.548 ms [7.474 ms, 7.652 ms] | 84.1% |
| param_readout | 22.6 µs [21.1 µs, 25.3 µs] | 0.1% | — | — |
| host_sgd | 31.8 µs [31.2 µs, 34.5 µs] | 0.2% | — | — |
| apply_params | 0.4 µs [0.2 µs, 0.8 µs] | 0.0% | — | — |
| device_update | — | — | 84.5 µs [69.2 µs, 101.3 µs] | 0.9% |
| tape_drop | 1.0 µs [0.7 µs, 1.7 µs] | 0.0% | 0.5 µs [0.3 µs, 0.9 µs] | 0.0% |
| **step_total** | **18.985 ms [18.776 ms, 19.259 ms]** | 100.0% | **8.979 ms [8.918 ms, 9.228 ms]** | 100.0% |
| init_s（reuse のみ） | — | — | 28.878 ms（1 ラン目実測） | — |

### 11.3 CPU / DGX Spark GB10（Ubuntu aarch64）

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 0.2 µs [0.2 µs, 0.3 µs] | 0.0% | 0.3 µs [0.2 µs, 0.3 µs] | 0.0% |
| leaf_register | 1.3 µs [1.2 µs, 1.3 µs] | 0.0% | 0.3 µs [0.2 µs, 0.3 µs] | 0.0% |
| forward | 1.591 ms [1.416 ms, 1.657 ms] | 11.7% | 1.644 ms [1.300 ms, 1.836 ms] | 20.3% |
| loss_readout | 0.1 µs [0.1 µs, 0.1 µs] | 0.0% | 0.1 µs [0.1 µs, 0.2 µs] | 0.0% |
| backward | 11.606 ms [11.538 ms, 11.729 ms] | 85.1% | 6.082 ms [6.043 ms, 6.195 ms] | 75.1% |
| param_readout | 32.4 µs [31.2 µs, 33.4 µs] | 0.2% | — | — |
| host_sgd | 257.8 µs [251.9 µs, 285.4 µs] | 1.9% | — | — |
| apply_params | 0.5 µs [0.4 µs, 0.6 µs] | 0.0% | — | — |
| device_update | — | — | 261.8 µs [176.6 µs, 268.8 µs] | 3.2% |
| tape_drop | 1.7 µs [1.6 µs, 1.8 µs] | 0.0% | 1.5 µs [1.4 µs, 1.6 µs] | 0.0% |
| **step_total** | **13.631 ms [13.539 ms, 13.709 ms]** | 100.0% | **8.093 ms [7.543 ms, 8.374 ms]** | 100.0% |
| init_s（reuse のみ） | — | — | 1.106 ms（1 ラン目実測） | — |

### 11.4 CUDA / DGX Spark GB10（sm_121）

| フェーズ | fresh 中央値 (範囲) | fresh 比 | reuse 中央値 (範囲) | reuse 比 |
|---|---|---|---|---|
| tape_build | 3.9 µs [3.4 µs, 5.0 µs] | 0.0% | 3.0 µs [2.6 µs, 3.1 µs] | 0.1% |
| leaf_register | 1.1 µs [1.0 µs, 1.2 µs] | 0.0% | 0.1 µs [0.1 µs, 0.1 µs] | 0.0% |
| forward | 181.3 µs [177.1 µs, 188.1 µs] | 1.5% | 154.9 µs [149.4 µs, 158.3 µs] | 2.8% |
| loss_readout | 0.0 µs [0.0 µs, 0.0 µs] | 0.0% | 0.0 µs [0.0 µs, 0.0 µs] | 0.0% |
| backward | 11.500 ms [11.393 ms, 12.951 ms] | 97.5% | 5.398 ms [5.395 ms, 5.465 ms] | 96.4% |
| param_readout | 37.8 µs [27.3 µs, 40.9 µs] | 0.3% | — | — |
| host_sgd | 60.7 µs [52.9 µs, 61.4 µs] | 0.5% | — | — |
| apply_params | 0.3 µs [0.2 µs, 0.3 µs] | 0.0% | — | — |
| device_update | — | — | 40.6 µs [40.2 µs, 67.8 µs] | 0.7% |
| tape_drop | 2.2 µs [2.0 µs, 2.2 µs] | 0.0% | 0.9 µs [0.9 µs, 1.0 µs] | 0.0% |
| **step_total** | **11.789 ms [11.658 ms, 13.244 ms]** | 100.0% | **5.598 ms [5.592 ms, 5.670 ms]** | 100.0% |
| init_s（reuse のみ） | — | — | 211.249 ms（1 ラン目実測） | — |

## 12. 0.4.0 → 0.6.0 の差分

`step_total` は 8 系列（4 環境 × fresh/reuse）中 6 系列で短縮した
（-3.5%〜-54.2%）。とくに reuse モード（4 系列全て）は #1078〜#1081・
#1059 の効果で 0.4.0 比 -42.2%〜-54.2% と大幅に短縮している。一方
fresh モードは 4 系列中 2 系列（M4 Max の cpu +5.8%・metal +4.4%）で
増加しており、残り 2 系列（DGX Spark GB10 の cpu -4.4%・cuda -3.5%）の
短縮とは傾向が異なる。M4 Max fresh の増加は §10.4 記載の計測時負荷
混入（同一マシン上の別 worktree の `cargo test` 並行実行）が寄与した
可能性があり、fresh モードでの 0.4.0 → 0.6.0 比較は reuse ほど強い
根拠を持たない（比較上の制約として明記する）。

**支配項トップ 3 の再判定**: backward は全 8 系列（4 環境 × fresh/reuse）
で引き続き 75.1%〜97.5% を占め、支配項であるという §4 の結論は不変。
唯一 DGX CPU reuse で 89.1%→75.1%（-13.9pt）とやや低下し forward_resident
が 10.4%→20.3%（+9.9pt）へ増加した。この変化を §4 の確度基準
（(i) 5 ラン中の比率のばらつきが小さいか、(ii) fresh/reuse 間で同じ
結論になるか、(iii) 区間の定義上その区間に閉じた API 呼び出しか）で
再評価すると、(i) は本計測の DGX CPU reuse の範囲 [7.543 ms, 8.374 ms]
（step_total 比で見て backward 単独の 5 ラン範囲も §11.3 のとおり
[6.043 ms, 6.195 ms] と相対的には安定）で大きな乱れはなく、(ii) は
同環境の fresh（85.1%）と reuse（75.1%）で backward が引き続き最大項
という結論自体は一致するが比率の差が §4 時点（0.4.0）より拡大しており
一致の強さはやや弱まった、(iii) は区間定義（CPU backward は
`crates/backend-cpu` の VJP 経路に閉じる）自体に変更はない。3 条件の
うち (iii) は満たし (i)(ii) は「弱まったが崩れてはいない」というのが
実測に即した評価であり、§4 の「高（3 条件満たす）」から「中
（1〜2 条件のみ）」への格下げが妥当な範囲というのが実測ベースの結論
である。M4 Max Metal reuse の
`device_update` は 6.7%→0.9%（-5.7pt）まで縮小しており、#1015/#1017
（Metal コマンドバッファ統合）以前の計測との単純比較はできないものの、
§8 提案 2（#1011・#1015 の優先度を下げる候補）の妥当性を補強する材料
になりうる。改善提案・原因分析そのものは後続 Issue（#1118 配下）へ
引き継ぐ（下記スコープ外参照）。

### 12.1 cpu / fresh (Apple M4 Max)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +2.4% | -0.0pt |
| leaf_register | 0.4 µs (0.0%) | 0.6 µs (0.0%) | +33.6% | +0.0pt |
| forward | 726.5 µs (4.5%) | 562.7 µs (3.3%) | -22.5% | -1.2pt |
| loss_readout | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +0.0% | -0.0pt |
| backward | 15.413 ms (95.1%) | 16.540 ms (96.5%) | +7.3% | +1.4pt |
| param_readout | 19.1 µs (0.1%) | 21.7 µs (0.1%) | +13.6% | +0.0pt |
| host_sgd | 29.8 µs (0.2%) | 33.2 µs (0.2%) | +11.5% | +0.0pt |
| apply_params | 0.2 µs (0.0%) | 0.4 µs (0.0%) | +100.5% | +0.0pt |
| tape_drop | 0.8 µs (0.0%) | 0.8 µs (0.0%) | +11.2% | +0.0pt |
| **step_total** | 16.199 ms (100.0%) | 17.137 ms (100.0%) | +5.8% | +0.0pt |

### 12.2 cpu / reuse (Apple M4 Max)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +2.4% | +0.0pt |
| leaf_register | 0.2 µs (0.0%) | 0.2 µs (0.0%) | +25.1% | +0.0pt |
| forward_resident | 726.4 µs (4.5%) | 501.3 µs (6.3%) | -31.0% | +1.8pt |
| loss_readout | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +2.4% | +0.0pt |
| backward | 15.396 ms (94.9%) | 7.266 ms (91.7%) | -52.8% | -3.2pt |
| device_update | 112.6 µs (0.7%) | 137.7 µs (1.7%) | +22.3% | +1.0pt |
| tape_drop | 0.8 µs (0.0%) | 0.5 µs (0.0%) | -27.9% | +0.0pt |
| **step_total** | 16.224 ms (100.0%) | 7.926 ms (100.0%) | -51.1% | +0.0pt |

### 12.3 metal / fresh (Apple M4 Max)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 17.4 µs (0.1%) | 38.7 µs (0.2%) | +122.1% | +0.1pt |
| leaf_register | 0.5 µs (0.0%) | 0.9 µs (0.0%) | +69.0% | +0.0pt |
| forward | 2.233 ms (12.3%) | 1.985 ms (10.5%) | -11.1% | -1.8pt |
| loss_readout | 0.0 µs (0.0%) | 0.1 µs (0.0%) | +47.6% | +0.0pt |
| backward | 15.812 ms (87.0%) | 16.871 ms (88.9%) | +6.7% | +1.9pt |
| param_readout | 20.2 µs (0.1%) | 22.6 µs (0.1%) | +11.9% | +0.0pt |
| host_sgd | 30.3 µs (0.2%) | 31.8 µs (0.2%) | +5.0% | +0.0pt |
| apply_params | 0.2 µs (0.0%) | 0.4 µs (0.0%) | +99.5% | +0.0pt |
| tape_drop | 0.8 µs (0.0%) | 1.0 µs (0.0%) | +27.4% | +0.0pt |
| **step_total** | 18.180 ms (100.0%) | 18.985 ms (100.0%) | +4.4% | +0.0pt |

### 12.4 metal / reuse (Apple M4 Max)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 18.7 µs (0.1%) | 33.2 µs (0.4%) | +77.1% | +0.3pt |
| leaf_register | 0.2 µs (0.0%) | 0.3 µs (0.0%) | +59.3% | +0.0pt |
| forward_resident | 1.776 ms (9.5%) | 1.375 ms (15.3%) | -22.6% | +5.8pt |
| loss_readout | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +0.0% | +0.0pt |
| backward | 15.746 ms (84.1%) | 7.548 ms (84.1%) | -52.1% | -0.0pt |
| device_update | 1.253 ms (6.7%) | 84.5 µs (0.9%) | -93.3% | -5.7pt |
| tape_drop | 1.1 µs (0.0%) | 0.5 µs (0.0%) | -58.5% | -0.0pt |
| **step_total** | 18.727 ms (100.0%) | 8.979 ms (100.0%) | -52.1% | +0.0pt |

### 12.5 cpu / fresh (DGX Spark GB10)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 0.2 µs (0.0%) | 0.2 µs (0.0%) | +16.7% | +0.0pt |
| leaf_register | 1.1 µs (0.0%) | 1.3 µs (0.0%) | +14.4% | +0.0pt |
| forward | 2.016 ms (14.1%) | 1.591 ms (11.7%) | -21.1% | -2.5pt |
| loss_readout | 0.1 µs (0.0%) | 0.1 µs (0.0%) | +6.7% | +0.0pt |
| backward | 11.992 ms (84.1%) | 11.606 ms (85.1%) | -3.2% | +1.0pt |
| param_readout | 32.7 µs (0.2%) | 32.4 µs (0.2%) | -0.7% | +0.0pt |
| host_sgd | 47.1 µs (0.3%) | 257.8 µs (1.9%) | +447.5% | +1.6pt |
| apply_params | 0.5 µs (0.0%) | 0.5 µs (0.0%) | +10.0% | +0.0pt |
| tape_drop | 2.2 µs (0.0%) | 1.7 µs (0.0%) | -20.7% | -0.0pt |
| **step_total** | 14.255 ms (100.0%) | 13.631 ms (100.0%) | -4.4% | +0.0pt |

### 12.6 cpu / reuse (DGX Spark GB10)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 0.1 µs (0.0%) | 0.3 µs (0.0%) | +216.7% | +0.0pt |
| leaf_register | 0.1 µs (0.0%) | 0.3 µs (0.0%) | +83.3% | +0.0pt |
| forward_resident | 1.460 ms (10.4%) | 1.644 ms (20.3%) | +12.6% | +9.9pt |
| loss_readout | 0.0 µs (0.0%) | 0.1 µs (0.0%) | +166.7% | +0.0pt |
| backward | 12.478 ms (89.1%) | 6.082 ms (75.1%) | -51.3% | -13.9pt |
| device_update | 116.2 µs (0.8%) | 261.8 µs (3.2%) | +125.4% | +2.4pt |
| tape_drop | 1.7 µs (0.0%) | 1.5 µs (0.0%) | -8.6% | +0.0pt |
| **step_total** | 14.010 ms (100.0%) | 8.093 ms (100.0%) | -42.2% | +0.0pt |

### 12.7 cuda / fresh (DGX Spark GB10)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 3.3 µs (0.0%) | 3.9 µs (0.0%) | +15.8% | +0.0pt |
| leaf_register | 0.9 µs (0.0%) | 1.1 µs (0.0%) | +11.9% | +0.0pt |
| forward | 232.3 µs (1.9%) | 181.3 µs (1.5%) | -22.0% | -0.4pt |
| loss_readout | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +50.0% | +0.0pt |
| backward | 11.884 ms (97.3%) | 11.500 ms (97.5%) | -3.2% | +0.2pt |
| param_readout | 34.2 µs (0.3%) | 37.8 µs (0.3%) | +10.7% | +0.0pt |
| host_sgd | 53.1 µs (0.4%) | 60.7 µs (0.5%) | +14.4% | +0.1pt |
| apply_params | 0.2 µs (0.0%) | 0.3 µs (0.0%) | +13.3% | +0.0pt |
| tape_drop | 2.5 µs (0.0%) | 2.2 µs (0.0%) | -13.2% | -0.0pt |
| **step_total** | 12.211 ms (100.0%) | 11.789 ms (100.0%) | -3.5% | +0.0pt |

### 12.8 cuda / reuse (DGX Spark GB10)

| フェーズ | 0.4.0 中央値 (比) | 0.6.0 中央値 (比) | 変化率 | 比の変化 |
|---|---|---|---|---|
| tape_build | 2.9 µs (0.0%) | 3.0 µs (0.1%) | +4.5% | +0.0pt |
| leaf_register | 0.1 µs (0.0%) | 0.1 µs (0.0%) | -14.3% | +0.0pt |
| forward_resident | 263.5 µs (2.2%) | 154.9 µs (2.8%) | -41.2% | +0.6pt |
| loss_readout | 0.0 µs (0.0%) | 0.0 µs (0.0%) | +0.0% | +0.0pt |
| backward | 11.895 ms (97.3%) | 5.398 ms (96.4%) | -54.6% | -0.9pt |
| device_update | 57.8 µs (0.5%) | 40.6 µs (0.7%) | -29.7% | +0.3pt |
| tape_drop | 3.0 µs (0.0%) | 0.9 µs (0.0%) | -68.0% | -0.0pt |
| **step_total** | 12.224 ms (100.0%) | 5.598 ms (100.0%) | -54.2% | +0.0pt |

## 13. infer について

イシュー #1145 のタイトルは「学習・推論 1 step」だが、**推論のフェーズ
分解は本イシューでは未実施**である。`scripts/bench/framework-compare/
bench-fandhe/src/main.rs` の `phases_with_gemm_fresh_or_infer_is_measure_error`
テスト（`dispatch()` を通した固定回帰。イシュー #1182 で `gemm --mode
reuse` が `--phases` 対象へ追加された際に「`infer`・`gemm --mode fresh`
は引き続き拒否される」ことを固定する目的で維持されている）が示すとおり、
`--phases` フラグは `--task train`（fresh/reuse）と `--task gemm --mode
reuse` に限定されており、`--task infer --phases` は
`MEASURE_ERROR`（fail-fast）となる。ハーネス側にこの制約を外す変更を
加えることは本イシューのスコープ外（下記参照）。

推論の学習経路との対比・要因分析が必要な場合は、以下の既存データを
参照する:

- `results-m4max-0.6.0.jsonl`・`results-dgx-0.6.0.jsonl` の
  `task:"infer"` 行（`scripts/bench/framework-compare/results/raw/`。
  PR #1127 で v0.6.0 について 5 回計測済み）
- PR #1127 の candle 比判定表（親 #1118 で「train/infer とも全バックエンド
  で candle 比未達」と確定した根拠）

推論の未達要因分析・`--phases` の infer 対応拡張は #1118 配下の後続
Issue に引き継ぐ（out-of-scope-tracking.md に従い、本 PR では新規 Issue
起票・既存 Issue への付け替えは行わず、PR 本文に切り出し先として記載
する）。

**追記（イシュー #1217）**: 上記の制約はイシュー #1217 で解消済み。
`bench-fandhe --task infer` に `--mode reuse`（`Sequential::
predict_resident` 経由）と `--phases`（fresh/reuse 双方）を追加し、
`phases_with_gemm_fresh_or_infer_is_measure_error` テストは `gemm --mode
fresh` のみを拒否する `phases_with_gemm_fresh_is_measure_error` へ改名
した（`--task infer --phases` は現在受理される）。M4 Max 実機初回実測は
`docs/perf/infer-reuse-phase-breakdown.md` を参照（DGX Spark GB10 は
未実測のまま記入欄を残している）。

## 14. 検証結果サマリ（v0.6.0 再計測）

- `cargo tree -p bench-fandhe --depth 1 --locked`: 両環境とも
  `fandhe-ai v0.6.0`（registry 解決。`(path: …)` なし）。実行前後で
  `Cargo.lock` に差分なし
- 生データ件数: `results-m4max-phases-0.6.0.jsonl`（36 行）・
  `results-m4max-phases-0.6.0-extra.jsonl`（144 行）・
  `results-dgx-phases-0.6.0.jsonl`（36 行）・
  `results-dgx-phases-0.6.0-extra.jsonl`（144 行）。計 360 行
- `results/raw/skipped-m4max-phases-0.6.0.log`・
  `results/raw/skipped-dgx-phases-0.6.0.log`: いずれも 0 バイト
  （全実行成功。捏造していないことの証跡）
- `python3 summarize.py <file> --strict`: 主表 2 ファイル
  （`results-m4max-phases-0.6.0.jsonl`・`results-dgx-phases-0.6.0.jsonl`）
  は exit 0。`-extra.jsonl` 2 ファイルは exit 2（§11 に記載のとおり
  0.4.0 実測と同一の既知挙動で本計測固有ではない）
- `python3 summarize.py --strict`（既存 `results/raw/*.jsonl` 全件。
  回帰確認）: 新規 4 ファイル分の集計セクションが追加された以外は
  変更前と完全一致（既存の exit 2 は Burn(wgpu) Metal GEMM の既知不一致
  `docs/perf/burn-wgpu-metal-gemm-zero-result.md` によるもので本 PR と
  無関係。新規ファイル自体も同じ理由〈gemm 行なし〉で strict 全体判定を
  変えない）
- `python3 summarize_test.py`: 全 pass（Python 側無変更の回帰確認）
- 決定性: 新規 360 行すべての `checksum` が `0.080541` で一致
  （PR #1127 の `task:"train"` 行・§3 の 0.4.0 phases 行と同一値）
- クロスチェック: 各 (device, mode) の `step_total` 5 ラン中央値が
  PR #1127（`results-*-0.6.0.jsonl` の `task:"train"` 行。M4 Max
  cpu 17.30/8.07 ms・metal 19.14/9.11 ms、DGX cuda 11.69/5.50 ms・
  cpu 13.43/8.00 ms〈fresh/reuse〉）と同オーダー（本計測: cpu
  17.137/7.926 ms・metal 18.985/8.979 ms・cuda 11.789/5.598 ms・
  DGX cpu 13.631/8.093 ms）であることを確認。DGX cpu reuse は
  8.093 ms と #1127 の 8.00 ms よりやや高いが範囲 [7.543, 8.374] 内で
  あり、DGX 側は §10.2/10.4 のとおり常駐プロセス以外のプロセスなし
  （負荷混入なし）を確認済みのため、許容範囲の統計的ばらつきと判断する
- `cargo fmt --all --check`（`scripts/bench/framework-compare/`
  workspace）: pass
- `cargo clippy -p bench-common -p bench-fandhe --all-targets --locked
  -- -D warnings`（candle/burn は対象外。ビルド時間短縮のため
  `--workspace` は使わない）: pass
- `cargo test -p bench-common -p bench-fandhe --locked`: 12 passed
  （実機依存 4 件は `#[ignore]`）。Rust 側は無変更のため回帰確認のみ
- 内部情報漏えい: 新規・変更ファイルを `docs/real-hardware-
  verification-env.local.md` の実値（SSH ホスト名・IP・ユーザー名・
  常駐サービスパス等）で grep し 0 件を確認

## 15. 支配項トップ 3 の確定と改善 issue 起票案（イシュー #1151）

### 15.1 目的・対応

親 #1118（学習・推論の candle 比未達の解消）配下、依存 #1145（本
ドキュメント §10〜§14。v0.6.0 ピンでの学習 1 step フェーズ分解実測）が
完了したことを受け、本節は §11 の実測値から支配項トップ 3 を確定し
（§15.2）、backward 内部のコード事実に基づく推定（§15.3。実測ではない
ことを明記）・infer 未達の仮説（§15.5）・改善 issue 起票案（§15.6）を
記録する。§8.1 のとおり #1008 配下は解消済みであり、本節が v0.6.0
実測を踏まえた後続 Issue 優先順位の更新版（§15.4）を提供する。

### 15.2 train 支配項トップ 3（確定表・v0.6.0・§11 出典）

判定基準は §4 と同一（(i) 5 ラン中の比率のばらつきが小さいか、
(ii) fresh/reuse 間で同じ結論になるか、(iii) 区間の定義上その区間に
閉じた API 呼び出しか。3 条件で「高」・1〜2 条件で「中」・前提が残れば
「低」）。§12 で述べたとおり DGX CPU reuse の backward は 0.4.0 → 0.6.0
で (ii) の一致の強さが弱まったため「高」から「中」へ格下げしている。

| 環境 / mode | 1 位 | 2 位 | 3 位 | 確度（1 位） |
|---|---|---|---|---|
| CPU / M4 Max fresh | backward 96.5% | forward 3.3% | host_sgd 0.2% | 高 |
| CPU / M4 Max reuse | backward 91.7% | forward_resident 6.3% | device_update 1.7% | 高 |
| Metal / M4 Max fresh | backward 88.9% | forward 10.5% | tape_build/host_sgd 各 0.2% | 高 |
| Metal / M4 Max reuse | backward 84.1% | forward_resident 15.3% | device_update 0.9% | 高 |
| CPU / DGX GB10 fresh | backward 85.1% | forward 11.7% | host_sgd 1.9% | 中 |
| CPU / DGX GB10 reuse | backward 75.1% | forward_resident 20.3% | device_update 3.2% | **中**（§12 で高→中に格下げ） |
| CUDA / DGX GB10 fresh | backward 97.5% | forward 1.5% | host_sgd 0.5% | 高 |
| CUDA / DGX GB10 reuse | backward 96.4% | forward_resident 2.8% | device_update 0.7% | 高 |

バックエンド別差異（実測事実）:

- **CUDA は一極集中**（1.5〜2.8% まで 2 位以下が縮小）。非同期実行
  モデル下で forward・device_update の同期待ちが `loss_readout` へ
  計上される §4 の制約注記のとおり、2 位以下の絶対比較には限界がある
- **Metal・DGX CPU は forward 比が相対的に高い**（reuse で 15.3%・
  20.3%）。§12 のとおり DGX CPU reuse は 0.4.0 比 forward_resident が
  +9.9pt・backward が -13.9pt で、支配項の一極集中度が他系列より弱い
- **fresh:reuse の backward 比はおよそ 2:1**（§11 各表参照。例: CPU
  M4 Max 16.540 ms : 7.266 ms ≈ 2.28、CUDA DGX 11.500 ms : 5.398 ms ≈
  2.13）。8 系列全てで同傾向

### 15.3 backward 内部の推定（コード事実 + FLOP 算術。実測ではない）

`crates/autodiff/src/grad.rs::vjp` の VJP 経路（コード事実。origin/main
時点。`git diff v0.6.0..origin/main -- crates/autodiff crates/facade` は
空のため v0.6.0 本番経路にそのまま当たる）:

- `Op::MatMul`・`Op::LinearAct`（fresh 経路。#1044 の epilogue 融合
  ノード）は `matmul_vjp(a, b, g)`（`crates/autodiff/src/grad.rs:410`）
  が `d_input = eval::matmul(g, bᵀ)`・`d_weight = eval::matmul(aᵀ, g)`
  の**両方をホスト参照実装で計算**する（呼び出しは同 327 行）
- `Op::LinearResident`（reuse 経路）は d_input のみ
  `ops.gemm_resident_lhs(w_dev, gᵀ)`（デバイス GEMM。同 263〜266 行）、
  d_weight は `eval::matmul(xᵀ, g)`（同 276 行。ホスト参照実装）
- `crates/autodiff/src/eval.rs::matmul`（218〜242 行）は **scalar 三重
  ループ（`f32::mul_add`・`rayon` なし・`BackendOps` 非経由）** の
  ホスト参照実装。イシュー #1046 で転置 view の repack は除去済みだが
  演算自体は scalar のまま

推定（実測ではなく FLOP 算術に基づく仮説）: 本計測の層 1
（784→256・batch 64）の d_weight（xᵀ·g: [784,64]×[64,256]）は
784×64×256×2 ≈ 25.7 MFLOP、fresh の d_input（g·W1ᵀ: [64,256]×[256,784]）
も同オーダー。reuse backward ≈ scalar GEMM 呼び出し 1 個相当
（d_weight のみホスト scalar）、fresh ≈ 2 個相当（d_input・d_weight とも
ホスト scalar）と仮定すると:

- 3 バックエンドでほぼ同値（§15.2 観察）: backward の支配的コストが
  `eval::matmul`（バックエンド非依存のホスト参照実装）にあるなら、
  CPU/CUDA/Metal で数値が近いことと整合する
- fresh:reuse ≒ 2:1（§15.2 観察）: 呼び出し回数が 2 個 vs 1 個という
  仮定と整合する
- 実測値（reuse 5.4〜7.5 ms・fresh 11.5〜16.9 ms）を層 1 のみの
  25.7 MFLOP に当てはめると scalar 換算で概算 3〜5 GFLOP/s 相当となり
  （層 2〜3 分の追加 FLOP・その他区間内オーバーヘッドを含まない粗い
  概算のため幅を持たせる）、rayon 未使用の scalar 三重ループとして
  桁レベルでは矛盾しない

この推定は §15.2 の 2 つの実測パターン（バックエンド非依存・
fresh:reuse ≒ 2:1）を同時に説明する仮説として提示するものであり、
#1145 のハーネス（`--phases`）は backward 区間の内部をさらに分解
できないため実測による裏付けはない。参考計測（`eval::matmul` を層 1
VJP 形状で単体計時するミクロベンチマーク）は本 PR の作業環境では
実施していない（未計測。実施は起票案 A の実装時に譲る）。

**#1211 で結線・実測済み**: 上記 3 箇所は #1211 で `BackendOps::gemm`
経由へ切り替わり、CPU 実測で `backward`（fresh 11.60×・reuse 8.86×）・
`step_total`（fresh 8.71×・reuse 5.63×）の速度改善を確認した（Apple
M4 Max。fresh・reuse とも before/after 5 run 中央値。
詳細・注記は `docs/perf/train-backward-gemm-wiring.md` §4 を参照。

### 15.4 後続 Issue 優先順位の更新案（v0.6.0 反映後）

§8 の 3 項目（0.4.0 実測時点）は #1008 クローズ（#1011/#1015/#1025
完了）により対象自体が解消済みである。v0.6.0 実測（§11・§12）を踏まえた
更新版:

1. **最優先**: backward 内部の VJP GEMM をホスト scalar 参照実装
   （`eval::matmul`）からバックエンド別 GEMM（`BackendOps::gemm` 系）へ
   切り替える（§15.3 の推定が正しければ 3 バックエンド共通の支配項へ
   直接効く）。起票案 A〜E
2. reuse 経路の勾配のデバイス常駐化（D2H→H2D 往復排除）は 1 の効果測定
   後に評価する（起票案 B）
3. `device_update`／`host_sgd` は全系列で 3% 未満（§11）であり、
   #1015/#1017（Metal コマンドバッファ統合）が既に縮小させている
   （§12: Metal reuse `device_update` 6.7%→0.9%）ことも踏まえ、単独の
   追加最適化としての優先度は低い

### 15.5 infer 未達の仮説（実測不能事項を明記）

§13 のとおり `--task infer --phases` は `MEASURE_ERROR`（ハーネス制約）
のため、infer の内訳は本 issue でも実測できない。以下は既存計測値と
コード事実に基づく仮説であり、内訳比率は実測していない。

**コード事実**（`scripts/bench/framework-compare/bench-fandhe/src/
main.rs::run_infer`。origin/main 時点）:

- CPU 経路は `Sequential::predict`（facade の tape 不要経路。層ごとに
  `forward_host` を直接呼ぶ非融合合成〈`gemm` → `add`〉であり、
  呼び出し毎に `CpuBackendOps::new()` を構築する）
- CUDA/Metal 経路は `make_tape` 後 `tape.var(&x_data)` +
  `model.forward(&tape, &x)`。`Linear::bind`（facade）が `Tape::var` で
  weight/bias を**毎回 clone**するため毎回 H2D が発生し、演算ごとの
  戻り値も D2H される
- `BackendOps::linear_forward_device`（活性化のデバイス常駐チェーン。
  `docs/inference-forward-fixed-cost-design.md` §3.2 段階 B）は **CPU
  のみ実装**（`crates/backend-cpu/src/ops.rs:493`）。CUDA/Metal は
  同 doc §4 のスコープ外項目のまま未実装で、`Sequential::predict_
  resident`（facade）は公開済みだが bench-fandhe の infer 計測では
  使われていない
- 対比として `bench-candle::run_infer` は weight・入力ともデバイス
  常駐で計測外に構築し、計測内は forward + 1 回の readout のみ

**既存計測値**（`results-dgx-0.6.0.jsonl`／`results-m4max-0.6.0.jsonl`。
PR #1127 実測）: DGX CPU 307.0 µs vs candle 248.0 µs（0.81 倍）・CUDA
156.9 vs 42.4 µs（0.27 倍）、M4 Max CPU 567.5 vs 202.8 µs（0.36 倍）・
Metal 805.9 vs 409.8 µs（0.51 倍）

**仮説**: GPU（CUDA/Metal）は毎回の weight clone + H2D + 演算ごとの
D2H が固定費として重く、値が小さい形状（本計測 size=64）ほど相対的な
未達率が大きい（CUDA 0.27 倍が最も未達）ことと整合しうる。CPU は
非融合 3 起動 + 呼び出し毎の `CpuBackendOps::new()` が固定費として
乗るが、train の backward（infer には存在しない区間）が支配項である
という §15.2〜§15.3 の知見は infer には直接適用できない（train と
infer は異なるコード経路であり、backward 最適化が infer の未達を
解消する保証はない）。

**実測不能事項（明記）**: GPU 経路の H2D/D2H が infer 総時間に占める
実際の比率、CPU 経路の非融合合成分と `CpuBackendOps::new()` 構築分の
内訳、CPU 1.24〜2.8 倍差（0.81/0.36 倍の逆数）の具体的な内訳。いずれも
`--phases` の infer 対応拡張（起票案 G）なしには実測できない。

### 15.6 改善 issue 起票案

各 issue 本文に共通で転記する条件・注意（起票時に本文へ含めた）:

- 本番結線は事前承認済み・性能低下の可能性がある変更は結線前後で
  同一プロトコル 5 回計測中央値の比較を PR 本文と `docs/perf` に記録する
- tolerance / baseline / 依存の変更はユーザー承認必須
- 内部ホスト名等を書かない
- (i) `eval::matmul`（scalar・固定 k 順）から BLIS/GPU GEMM へ
  切り替えると累積順序が変わり勾配が bit 一致しなくなりうる。既存の
  `assert_eq!` 系勾配テストを複合判定へ変える必要が生じた場合は
  「許容誤差の新設」としてユーザー承認対象（勝手に緩めない）
- (ii) framework-compare は `fandhe-ai =0.6.0` registry 固定
  （fail-closed）のため HEAD の before/after は同ハーネスで測れない。
  #1142/#1147 の「参考系列」手順（非コミットの一時 path 差し替え）に
  従うか、リポ内 bench（`crates/facade/tests/*bench*` 等）で計測する

| # | タイトル | スコープ | 依存 | 支配項 |
|---|---|---|---|---|
| A | `matmul_vjp`／`Op::LinearResident` d_weight の `eval::matmul` 呼び出しを `BackendOps::gemm` 経由へ切り替える | grad.rs の 3 箇所（LinearResident d_weight・matmul_vjp の d_input/d_weight）を `ops.gemm` へ結線。転置は当面 `contiguous()` 再パックを許容 | なし | backward（fresh・reuse 双方） |
| B | reuse 経路の grad をホストへ落とさずデバイス常駐のまま `device_update` へ渡す | `Op::LinearResident` の d_weight を GPU 計算後 D2H せず grad upload へ直結。A の実測で寄与が小さければ見送り可 | A | backward・device_update（reuse） |
| C | CPU BLIS GEMM に VJP 専用の NT/TN 2 パターン入口を追加する | `matmul-vjp-zero-copy-decision.md` §3.2 項目 1 を NT（d_input）／TN（d_weight）の 2 パターンに限定 | A | backward |
| D | CUDA GEMM に NT/TN 限定の転置入口を追加し VJP 経路へ結線する | 同 §3.2 項目 2 を NT/TN 限定。GB10 実機実測必須 | A | backward（CUDA） |
| E | Metal GEMM の NT/TN strided 結線を VJP 経路へ適用する | 同 §3.2 項目 3・4 を NT/TN 限定。#1187（転置タイル variant 自動ルーティング）を依存先として参照 | A・#1187 | backward（Metal） |
| F | `linear_forward_device`（活性化デバイス常駐チェーン）を CUDA/Metal に実装する | `inference-forward-fixed-cost-design.md` §4 の未実装項目。`#[ignore]` parity + 実機実測 | なし | forward・infer |
| G | bench-fandhe の infer に `predict_resident` 使用の reuse モードと `--phases` 対応を追加する | ハーネス拡張。採否・summary.md への反映方針は当該 issue で判断 | F | infer |
| H | CPU 推論 `predict` 経路をプロファイルし融合 `gemm_bias_act` 適用可否を判断する | ホットスポット採取。bit-exactness 契約の見直しはユーザー判断事項として提示 | なし | infer（CPU） |
| I | 非学習葉（入力 x）への d_input 伝播スキップの設計判断 | fresh の d_input（≈25.7 MFLOP）は入力 x が非学習葉のため学習には不要。`Gradients::get` の葉勾配契約との両立を検討する設計判断 issue（実装は別途） | なし | backward |

起票結果（#1135 配下・`phase:5` ラベル）:

| # | issue 番号 |
|---|---|
| A | #1211 |
| B | #1212 |
| C | #1213 |
| D | #1214 |
| E | #1215 |
| F | #1216 |
| G | #1217 |
| H | #1218 |
| I | #1219 |

I の設計判断は `docs/autodiff-nograd-leaf-dinput-skip-decision.md`（#1219）に記録済み（`requires_grad` 前方伝播案を採用・実装は別イシューへ引き継ぎ）。

### 15.7 spec 整合の確認

- REQ-8（`docs/spec/archive/04-requirements.pre-behavior.md`）は GEMM 5 行の対 PyTorch 下限の
  みを定め、train/infer 自体には下限を置いていない。本節の candle 比
  ゲートは #1051 のハーネス基準であり spec の受け入れ基準ではないため、
  本節の提案は REQ-8 の受け入れ基準と矛盾しない
- 起票案 A〜E は FMA 契約（CPU 参照実装 `f32::mul_add`・GPU 既定 FMA
  契約）・REQ-2 複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5
  未満）を変更しない前提で書かれている（上記 (i) の注意）。tolerance
  定数自体の変更が必要になった場合はユーザー承認必須と明記済み
- カーネル側の手動境界チェック省略はいずれの起票案にも含まれない
- 依存追加は起票案に含まれない（既存の許容依存区分・自作コア方針の
  範囲内での実装を前提とする）
- 以上より本節は spec 変更提案を必要としないと結論する

### 15.8 検証結果サマリ

- §10.3 の集計スニペットを `results/raw/results-{m4max,dgx}-phases-
  0.6.0*.jsonl` に対し再実行し、§15.2 の中央値・比率が §11 の値と
  一致することを確認した（転記元の再計算による裏付け。exit 0）
- `git diff origin/main -- docs/perf/train-step-phase-breakdown.md` で
  §8 本文（既存文言）に削除行がないこと、§9〜§14 の見出し番号が不変
  であることを確認した
- `grep -n "^## \|^### " docs/perf/train-step-phase-breakdown.md` で
  §8.1・§15.1〜§15.8 の見出しが想定順序どおりであることを確認した
- 新規・変更ファイルを内部ホスト名等で grep し 0 件を確認した
  （`docs/real-hardware-verification-env.local.md` は本作業環境に
  存在しないため、`.example` のプレースホルダ名で代替確認した）
- Rust コード・`results/summary.md`・`docs/spec/`・依存・tolerance
  定数はいずれも無変更（本節は docs と GitHub issue 起票のみ）

## 16. CUDA Graph step capture 有無の GB10 A/B（イシュー #1350）

### 16.1 目的・対象

親 #1348（framework-compare train cuda の step_total 前後 5 回中央値と
採否を docs/perf に記録する）の消化として、#1349（PR #1390・
`5a66e11` で main へマージ済み）が opt-in で実装した学習 step の
update 区間（`BackendOps::sgd_step_device_tracked`。
`DeviceParamStore::step`）に対する CUDA Graph capture／replay 経路
（`docs/backend-cuda-graph-step-capture-design.md`）を、DGX Spark
GB10 実機で `bench-fandhe --task train --phases` を graph 有無
（`off`／`stream-only`／`on` の 3 状態）で計測し、`step_total`・
`device_update` の 5 回中央値と launch 回数（capture／replay の
プロセスワイド診断カウンタ）の A/B を記録する。

`stream-only` は API からは選べない中間状態（環境変数
`FANDHE_AI_CUDA_GRAPH_STEP=stream-only` 限定。
`fandhe_ai_backend_cuda::graph` モジュール冒頭コメント）で、「created
stream の event 管理コスト」と「capture 自体の効果」を分離計測する
ための対照系列（design doc §9・実装計画）。

### 16.2 構造上の事前宣言（計測前に確定。事後の枠付けを防ぐ）

- **launch 回数は減らない**: update 区間はカーネル 1 個（SGD カーネル）
  しか含まないため、OFF「カーネル launch 1 回／step」と ON「graph
  launch 1 回（ノード 1 個）／step」で launch 数自体は同数。本計測の
  位置づけは「graph 機構が update 区間の launch 固定費を削減する余地は
  構造的にカーネル 1 個分しかない」ことを実測で裏付けること
- **`device_update` の差分には 2 要因が混在しうる**: (i) graph replay
  による launch 固定費差、(ii) OFF 経路「毎 step 新規バッファ確保 +
  `upload`」→ ON 経路「永続 staging への `upload_into`」の差
  （design doc F9）。`stream-only` は (i)(ii) とも含まない対照
- **`step_total` は中立見込み**（§11.4/§15 実測: `device_update` は
  step_total の 0.7〜1% 程度）。5 回中央値でもノイズ域の差になることを
  前提に、判定は `device_update` 区間・checksum・launch 計数を主とする
- **採否の判定基準（事前宣言）**: 既定は設計上 opt-in OFF のまま
  （design doc §6「後退が観測されても結線撤回は不要」）。「既定 ON
  推奨」と判定する条件は「`step_total` ON/OFF 中央値比 ≤ 0.95 **かつ**
  `device_update` ON/OFF 中央値比 < 1.0（5/5 run 符号一貫）**かつ**
  checksum 完全一致（`compare_graph_ab.py` の丸め後一致判定。後述の
  注記参照）」。いずれか未達なら「既定 OFF 維持
  （中立／後退）」

### 16.3 実行環境

- DGX Spark GB10（sm_121）。rustc 1.97.0・nvcc CUDA 13.0（V13.0.88）
- 対象 HEAD: ローカル `main` 5a66e110ba8fbcd1e32102de83f8436a3de04ef0
  （PR #1390 のマージコミット。ラベル `head-5a66e11`）
- 計測前 `uptime` load average 0.00/0.04/0.38・GPU 使用率 0%（低負荷）。
  計測後 load average 1.00/0.79/0.46（計測プロセス自体の CPU 負荷。
  GPU 使用率は計測後確認でも 0% のまま）
- 詳細は `docs/perf/logs/cuda-graph-step-ab-1350/env_info.txt`

### 16.4 Phase 0（実機実測前提の消化）

| ゲート | 結果 |
|---|---|
| `make test-ignored-cuda` 1 段目（`--all-features`。graph 系 2 テストを `--skip`） | 34 passed・2 failed（`init_cost_diag_gemm_new_lru_cold_vs_warm`・`cuda_gemm_new_second_construction_reuses_module_cache`。いずれも `#[ignore]` テスト並行実行によるモジュールキャッシュ LRU 相互汚染という**既知の非決定性**〈失敗メッセージ自体が明記。イシュー #1107〉で、本イシューの変更とは無関係） |
| `make test-ignored-cuda` 2 段目（`graph_capture_real_device` を `--test-threads=1`） | **2 passed・0 failed**。本イシューで追加した launch カウンタ assert（capture で `captured`+1・`graph_launches`+1・`replayed` 不変／replay で `replayed`+1・`graph_launches`+1・`captured` 不変）を含めて実機で自己検証済み |
| `scripts/verify-cuda-graph-step-bit-identity.sh` | **OK: eager_baseline（opt-in OFF）と graph_capture（opt-in ON）は 2662 行すべて bit 同一** |

capture 機構は GB10 で成立していることを確認済み（「機構未成立時は
判定不可」の停止条件には該当しない）。ログは
`docs/perf/logs/cuda-graph-step-ab-1350/`
（`test-ignored-cuda-first-invocation.log`・
`graph_capture_real_device_optin_off.log`・
`verify-cuda-graph-step-bit-identity.log`）。

### 16.5 A/B 計測

`run_ab_graph_cuda.sh`（`graph-step` feature ＋ 未リリース HEAD
`crates/facade` への path patch）が同一バイナリで
off/stream-only/on を交互起動し、(a) `train cuda 64 reuse`
（`step_total` のみ）× 5 run、(b) `train cuda 64 reuse --phases`
（8 phase）× 5 run、(c) `train cuda 64 fresh`（`DeviceParamStore`
非到達の対照）× 5 run を計測した（計 150 run。sha256 再照合ゲート
全通過・失敗 0 件・`Cargo.lock` 計測前後不変を確認）。

`compare_graph_ab.py` による集計（全 10 セルとも `status: ok`。
判定不能セルなし）:

| cell (task/phase) | off median | stream-only median | on median | stream-only/off | on/off | on/stream-only | checksum | on launch counters (captured/replayed/graph_launches/sgd_launches) |
|---|---|---|---|---|---|---|---|---|
| train（`--phases` なし。reuse） | 446.2 us | 430.3 us | 430.3 us | 0.9644 | 0.9644 | 1.0000 | 完全一致 | 2/98/100/2 |
| train（fresh。対照） | 520.3 us | 502.9 us | 496.9 us | 0.9665 | 0.9550 | 0.9880 | 完全一致 | 0/0/0/0 |
| train_phases: tape_build | 2.6 us | 2.8 us | 2.7 us | 1.0638 | 1.0395 | 0.9771 | 完全一致 | 2/98/100/2 |
| train_phases: leaf_register | 0.1 us | 0.1 us | 0.1 us | 1.0000 | 1.0000 | 1.0000 | 完全一致 | 2/98/100/2 |
| train_phases: forward_resident | 159.2 us | 150.4 us | 149.6 us | 0.9448 | 0.9397 | 0.9947 | 完全一致 | 2/98/100/2 |
| train_phases: loss_readout | 0.0 us | 0.0 us | 0.0 us | 1.0000 | 1.0000 | 1.0000 | 完全一致 | 2/98/100/2 |
| train_phases: backward | 197.2 us | 190.4 us | 190.3 us | 0.9657 | 0.9651 | 0.9994 | 完全一致 | 2/98/100/2 |
| **train_phases: device_update** | **90.9 us** | **89.7 us** | **88.4 us** | **0.9866** | **0.9719** | **0.9851** | 完全一致 | 2/98/100/2 |
| train_phases: tape_drop | 0.9 us | 0.9 us | 0.9 us | 0.9153 | 0.9322 | 1.0185 | 完全一致 | 2/98/100/2 |
| **train_phases: step_total** | **451.1 us** | **432.6 us** | **430.9 us** | **0.9589** | **0.9552** | **0.9962** | 完全一致 | 2/98/100/2 |

（codex-review 指摘・PR #1425・P2）上表の「checksum」列の「完全一致」は
`bench-common::Record::to_json_line` が checksum を `{:.6}`（小数第 6 位）
で丸めて JSON へ emit した後の値どうしの一致（`compare_graph_ab.py::
_check_checksums` の `exact_ok`）であり、丸め前の元の浮動小数点値が
bit 同一であることまでは保証しない。丸め前の値まで含めた bit 同一
検証は §16.4 の `scripts/verify-cuda-graph-step-bit-identity.sh`
（stdout の 2662 行を直接比較）が別途担っている。

launch カウンタ（`on` 状態。5 run 内で完全一致）: `captured=2`
（`is_first_step` 遷移により 1 ではなく 2。design doc の想定範囲内）・
`replayed=98`（100 step のうち capture 分 2 を除いた残り）・
`graph_launches=100`（`captured+replayed`）・`sgd_kernel_launches=2`
（capture 時のウォームアップ launch + capture 内 1 回のみ。B6 の想定
どおり replay では SGD カーネル自体は launch されない）。`stream-only`
の `sgd_kernel_launches=100`（毎 step 1 回）は JSONL に記録された実測値
（`results-dgx-graph-ab-head-5a66e11.jsonl` の `graph_sgd_kernel_launches`
フィールド）。一方 `off`（`--graph` 未指定）は `Record.graph` が `None`
のため `graph_stats` 自体が JSONL に emit されず（`bench-common::Record`
のキー欠損規約）、`sgd_kernel_launches=100` は実測していない。この値は
「毎 step 通常経路で SGD カーネルが 1 回 launch される」という
`DeviceParamStore::step` のコード（`graph_capture_available` 分岐に
入らない通常経路）から導いた期待値であり、codex-review 指摘（PR #1425・
P2）を踏まえ本節でも実測値と区別して明記する。
`train`（fresh・対照）の launch カウンタは 4 系列とも 0（`DeviceParam
Store::step` 非到達・capture 機構に触れていないことの裏付け）。

生ログ・JSONL・集計 md は
`docs/perf/logs/cuda-graph-step-ab-1350/`
（`run_ab_graph_cuda-dgx-head-5a66e11.log`・
`results-dgx-graph-ab-head-5a66e11.jsonl`・
`compare_graph_ab.md`・`env_info.txt`）。

### 16.6 要因分離（F9 との対応）

`device_update` の on/off 比 0.9719（改善方向）は、5 run 個別の比を
見ると 1.0165／0.9576／0.9719／0.9724／0.9733 であり、**5/5 run で
符号一貫していない**（1 run で ON がわずかに後退）。`stream-only`
（created stream 化のみ・capture なし）単独でも on/off 比 0.9866 と
既に改善方向を示しており、`device_update` 全体の改善のうち一定割合は
「created stream 化」（stream 種別自体の event 管理コスト差）に由来
すると考えられる。

（codex-review 指摘・PR #1425・P2）`DeviceParamStore::step`
（`crates/autodiff/src/optim/device_store.rs`）を確認すると、永続
staging バッファへの `upload_into` 切替（要因 ii）は
`graph_capture_available`（`step_graph_enabled() == true` かつ
capturable stream）が成立する `on` 側でのみ発生する分岐に限られる。
`stream-only` は `step_graph_enabled() == false` のため
`graph_capture_available` が常に `false` となり、`off` と同じ
「毎 step 新規バッファ確保 + `mem.upload`」経路（`else` 節）を通る。
したがって on/stream-only 比 0.9851 は capture 自体（要因 i）**単独**
の寄与ではなく、capture（i）と staging 切替（ii）の**複合効果**を
反映した比である（stream-only は i・ii いずれの変更も含まないため、
on と stream-only の差分全体が i と ii の合算になる）。要因 i・ii を
本計測だけで分離することはできない。ただし checksum・launch カウンタ
とも全セル完全一致・整合しており、機構自体の正しさに疑義はない。

### 16.7 採否判定（事前宣言基準に基づく）

| 基準 | 実測 | 判定 |
|---|---|---|
| `step_total` ON/OFF 中央値比 ≤ 0.95 | train_phases: 0.9552／train（非 phases）: 0.9644 | **未達**（いずれも 0.95 超） |
| `device_update` ON/OFF 中央値比 < 1.0（5/5 run 符号一貫） | 中央値 0.9719（< 1.0）だが個別 run は 1/5 が > 1.0 | **未達**（符号非一貫） |
| checksum 完全一致（{:.6} 丸め後の一致。上記注記参照） | 全 10 セルとも `完全一致` | 達成 |

3 条件のうち 2 つが未達のため、**「既定 OFF 維持（中立）」と確定する**
（`docs/backend-cuda-graph-step-capture-design.md` §6 が事前に述べた
とおり、`facade::set_cuda_graph_step_enabled` の既定 OFF は不変。結線
撤回も不要）。`device_update` が `step_total` の約 20%（90.9/451.1）を
占める中で 1〜3% 程度の改善方向シグナルはあるが、事前宣言した「5/5
run 符号一貫」の閾値には届かず、GB10 の計測ノイズ（数 µs オーダーの
区間で ±数 µs の run 間ばらつき）の範囲内と判断する。

### 16.8 launch 削減余地の構造的上限（事前宣言の裏付け）

§16.2 で事前宣言したとおり、update 区間は SGD カーネル 1 個のみを
含むため、launch 回数自体（`graph_launches`〈ON〉対
`sgd_kernel_launches`〈OFF〉）はいずれも 100（step 数）で同数となる
はずである。ON／`stream-only` 側は JSONL 実測値（§16.5 の launch
カウンタ）で 100（`graph_launches`）／100（`sgd_kernel_launches`）を
確認済みだが、OFF 側は `--graph` 未指定のため `graph_stats` が記録
されず（§16.5 訂正済みのとおり）実測していない。OFF 側の 100 は
`DeviceParamStore::step` のコードから導いた期待値であり、本計測が
実測で確認したのは ON／`stream-only` の launch カウンタ一致と、OFF
との構造的な対称性（コード上そのはずである）にとどまる。graph
capture が短絡できるのは「カーネル launch のドライバ側オーバー
ヘッド」のみであり、本計測形状
（BATCH=64・D_IN=784・D_HIDDEN=256・D_OUT=10 の小規模 MLP）では
`device_update` 自体が step_total の一部（約 20%）に留まるため、
launch 固定費削減の効果が `step_total` へ波及する余地は構造的に小さい。
より大きな効果を見込む場合は forward／backward の capture 拡張
（facade 常駐チェーン結線 #1216 Phase 2・CUDA `gemm_fp32_strict_into`・
loss 常駐化が前提。スコープ外・§16.9 参照）が必要と考えられる。

### 16.9 スコープ外（親 #1348 の受け入れ条件行への反映）

- `cuGraphExecUpdate_v2` による exec update（`unsafe` 導入が前提。
  design doc §3.2）は本イシューでも対象外のまま
- forward／backward の capture 拡張は、update 区間のカーネルが 1 個
  である以上 launch 固定費削減の実効性はこの拡張後に再評価する必要が
  あることを本計測で裏付けた（§16.8）。既存の起票案（design doc の
  申し送り）どおり後続イシューへ引き継ぐ
- 実機全体の kernel launch 総数計測（nsys／CUPTI）は GB10 での可用性
  未確認のため引き続き対象外

## 17. v0.9.0 ピン再計測（Apple M4 Max・DGX Spark GB10・2026-09-18。イシュー #1980）

### 17.1 目的・条件

registry `fandhe-ai =0.9.0`（`scripts/bench/framework-compare/` の
承認済みピン）にビルドした `bench-fandhe --task train --phases` を
Apple M4 Max で cpu／metal × fresh／reuse の 4 セル・5 プロセス独立
起動で再計測した。事前登録規則・生ログ・env_info は
`docs/perf/logs/train-infer-phases-0.9.0-1980-1981/`（README 参照）。
**採否判定を伴わない記録**（tolerance・判定規則・本番定数は変更しない）。
DGX Spark GB10 側は 2026-09-18 に別セッションで実測済み（§17.6。専有
ゲート 5/5 通過）で、両実機が揃った。§17.2〜§17.4 は Mac 分（数値・
文言は GB10 実測後も変更していない。§17.5 は GB10 項のみ更新）。

### 17.2 内訳表（5 run 中央値・min–max・step_total 比）

`docs/perf/logs/train-infer-phases-0.9.0-1980-1981/m4max/aggregate.md`
からの転記。単位は µs。

#### train_phases / cpu / fresh

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 0.1 | 0.1–0.1 | 0.0% |
| leaf_register | 0.7 | 0.5–0.7 | 0.1% |
| forward | 235.9 | 223.4–246.8 | 30.0% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 476.3 | 470.0–508.3 | 60.6% |
| param_readout | 23.1 | 23.0–23.3 | 2.9% |
| host_sgd | 33.6 | 33.2–34.7 | 4.3% |
| apply_params | 0.3 | 0.3–0.4 | 0.0% |
| tape_drop | 1.0 | 1.0–1.0 | 0.1% |
| step_total | 785.9 | 780.0–800.8 | 100.0% |

トップ 3: backward（60.6%・476.3 µs）・forward（30.0%・235.9 µs）・
host_sgd（4.3%・33.6 µs）。フェーズ和／合計: 98.1%（差分は各フェーズ中央値の
非加法性を含み、固定費は未測定）。

#### train_phases / cpu / reuse

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 0.1 | 0.1–0.2 | 0.0% |
| leaf_register | 0.2 | 0.1–0.2 | 0.0% |
| forward_resident | 236.8 | 230.6–245.1 | 26.9% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 520.7 | 511.5–564.0 | 59.0% |
| device_update | 122.3 | 121.3–123.0 | 13.9% |
| tape_drop | 0.4 | 0.4–0.5 | 0.0% |
| step_total | 881.9 | 868.1–931.6 | 100.0% |

トップ 3: backward（59.0%・520.7 µs）・forward_resident（26.9%・
236.8 µs）・device_update（13.9%・122.3 µs）。フェーズ和／合計:
99.9%（差分は各フェーズ中央値の非加法性を含み、固定費は未測定）。

#### train_phases / metal / fresh

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 15.7 | 15.2–19.9 | 1.0% |
| leaf_register | 0.5 | 0.5–0.7 | 0.0% |
| forward | 668.4 | 622.6–794.8 | 41.9% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 854.3 | 768.8–1008.9 | 53.5% |
| param_readout | 20.8 | 20.1–21.8 | 1.3% |
| host_sgd | 30.0 | 30.0–34.3 | 1.9% |
| apply_params | 0.2 | 0.2–0.3 | 0.0% |
| tape_drop | 0.6 | 0.6–0.8 | 0.0% |
| step_total | 1596.6 | 1474.2–1914.5 | 100.0% |

トップ 3: backward（53.5%・854.3 µs）・forward（41.9%・668.4 µs）・
host_sgd（1.9%・30.0 µs）。フェーズ和／合計: 99.6%（差分は各フェーズ中央値の
非加法性を含み、固定費は未測定）。

#### train_phases / metal / reuse

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 14.9 | 14.5–16.0 | 1.4% |
| leaf_register | 0.2 | 0.1–0.2 | 0.0% |
| forward_resident | 516.3 | 500.1–522.2 | 48.6% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 524.6 | 505.8–532.3 | 49.4% |
| device_update | 3.4 | 3.4–3.6 | 0.3% |
| tape_drop | 0.4 | 0.4–0.4 | 0.0% |
| step_total | 1061.6 | 1039.1–1077.4 | 100.0% |

トップ 3: backward（49.4%・524.6 µs）・forward_resident（48.6%・
516.3 µs）・tape_build（1.4%・14.9 µs）。フェーズ和／合計: 99.8%
（差分は各フェーズ中央値の非加法性を含み、固定費は未測定）。

### 17.3 所見

- **backward が 4 セルとも最大の残差**（cpu 59.0〜60.6%・metal
  49.4〜53.5%）で、§15 までの結論（backward が支配項）と整合する。
  metal は forward（41.9〜48.6%）の比重が cpu（26.9〜30.0%）より
  高く、backward と forward がほぼ二分する構成になっている
- **cpu reuse は fresh より step_total が遅い**（881.9 µs 対
  785.9 µs）。差分は 2 箇所に分散する: (a) backward 自体が
  520.7 µs 対 476.3 µs（+44.4 µs）、(b) 更新区間が
  `device_update`（122.3 µs）対 `param_readout`＋`host_sgd`＋
  `apply_params`（23.1+33.6+0.3=57.0 µs。+65.3 µs）。`device_update`
  は `docs/perf/train-resident-grad-device-update.md`（#1212。reuse
  経路の resident staging 書き込み）が対象とする区間
- **metal は tape_build が cpu より 2 桁大きい**（14.9〜15.7 µs 対
  0.1 µs）。cpu 側は無視できる規模だが metal では step_total の
  1.0〜1.4% を占める
- フェーズ和／合計は fresh cpu が 98.1%・他の 3 セルが 99.6〜99.9%
  だが、この比は各フェーズの中央値の和を `step_total` の中央値で
  割ったもので加法的ではない（同じ集計で metal fresh の推論は
  100.8% になる）。したがってこの差だけから「計装されていない
  固定費が他セルより大きい」とは判断できず、未確定の所見にとどめる。
  固定費を比較するなら、同一 iteration の `step_total` から各フェーズ
  を引いた残差を iteration ごとに直接集計する必要がある（未実施）

### 17.4 施策の起票案（列挙のみ。起票はしていない。新規 issue 化は
ユーザー承認が必要）

- backward の GEMM／非 GEMM 内訳が未分解のまま（§17.5「限界」）。
  診断計装パッチ（`docs/perf/logs/lowlayer-diagnosis-2026-09-12/
  diag-instrumentation.patch`。`docs/perf/lowlayer-diagnosis-2026-09-12.md`
  §4「backward 非 GEMM 残差 18〜34%」が同パッチを使った既存実測）
  を registry ビルドへ再適用し、v0.9.0 時点での内訳を確認する
- metal train forward（668.4 µs／516.3 µs）の encode-only 化余地の
  確認（`docs/backend-metal-command-batching-design.md` が同型の
  同期境界回収を扱う既存節あり。forward 自体は同 doc の対象外の
  ため要精査）
- cpu reuse の `backward`（+44.4 µs）・更新区間（+65.3 µs）双方の
  fresh 比後退の原因切り分け。`docs/perf/train-resident-grad-
  device-update.md`（#1212）・`docs/perf/train-backward-gemm-wiring.md`
  （#1211）が近縁の既存記録
- metal の tape_build（15 µs 前後）が cpu 比で目立つ点の要否確認
  （size=64 では絶対値として小さいが比率としては非無視）

### 17.5 限界

- backward 内部の GEMM／非 GEMM 内訳は診断計装パッチが必要で、
  registry `fandhe-ai =0.9.0`（cargo を起動しない事前ビルド済み
  バイナリ）では取得不能。本計測では未取得
- DGX Spark GB10 側は §17.6 で実測済み（2026-09-18）。両実機の
  フェーズ表が揃い、#1980 の受け入れ条件「両実機 5 run 中央値の
  フェーズ表」は本節で充足する

### 17.6 DGX Spark GB10 分（2026-09-18。専有ゲート付き系列）

#### 17.6.1 条件

- 実機: NVIDIA GB10（DGX Spark）。GPU driver 580.173.02・compute
  capability 12.1（sm_121）・CUDA 13.0・Ubuntu 24.04.4 LTS aarch64・
  rustc 1.97.0。CPU は registry 既定（GB10 affinity 機構は既定 OFF・
  スレッド数無指定）
- バイナリ: registry `fandhe-ai =0.9.0` をノード上で 2026-09-18 に
  再ビルドした事前ビルド済み `bench-fandhe`（path patch なし。計測中に
  cargo は起動していない）。転送元コミット `536c56a8`（origin/main）
- 計測: cpu／cuda × train／infer × fresh／reuse の 8 セルを 1 run
  = 1 JSONL として 5 プロセス独立起動（`orchestrate_gb10.sh`）。
  UTC 2026-09-18T01:36:32Z〜01:39:42Z
- 負荷ゲート: 各 run 開始前に「load1 < 1.0 かつ GPU utilization 0%」
  （Mac 分の load1 < 8.0 より厳しい専有機向けゲート）。5/5 run 通過
  （load1 0.16〜0.61・gpu_util 0）。常駐 2 プロセス（`compute_apps=2`）
  は停止せず存在のみ記録。`run{1..5}.err` は全 5 本 0 バイト（失敗なし）
- 事前登録規則: `gb10/RULE.txt`（2026-09-18T01:33:53Z 固定）。
  Mac 分と同じ `aggregate.py`（`--devices cpu,cuda --machine
  "DGX Spark GB10"`）で集計し、`gb10/aggregate.md` は再生成で byte
  同一を確認済み
- **採否判定を伴わない記録**（Mac 分と同じ）

#### 17.6.2 内訳表（5 run 中央値・min–max・step_total 比）

`docs/perf/logs/train-infer-phases-0.9.0-1980-1981/gb10/aggregate.md`
からの転記。単位は µs。

##### train_phases / cpu / fresh（GB10）

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 0.3 | 0.3–0.3 | 0.0% |
| leaf_register | 1.9 | 1.8–2.0 | 0.2% |
| forward | 252.0 | 240.6–260.8 | 22.3% |
| loss_readout | 0.1 | 0.1–0.2 | 0.0% |
| backward | 473.2 | 425.3–510.7 | 41.9% |
| param_readout | 40.2 | 37.6–44.2 | 3.6% |
| host_sgd | 65.4 | 61.4–68.5 | 5.8% |
| apply_params | 0.8 | 0.8–0.9 | 0.1% |
| tape_drop | 4.4 | 4.3–5.0 | 0.4% |
| step_total | 1130.5 | 1112.5–1178.3 | 100.0% |

トップ 3: backward（41.9%・473.2 µs）・forward（22.3%・252.0 µs）・
host_sgd（5.8%・65.4 µs）。フェーズ和／合計: 74.2%（差分は各フェーズ
中央値の非加法性を含み、固定費は未測定）。

##### train_phases / cpu / reuse（GB10）

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 0.2 | 0.2–0.3 | 0.0% |
| leaf_register | 0.8 | 0.7–0.9 | 0.1% |
| forward_resident | 256.9 | 223.6–289.9 | 23.8% |
| loss_readout | 0.1 | 0.1–0.2 | 0.0% |
| backward | 482.7 | 406.9–518.0 | 44.7% |
| device_update | 277.5 | 273.8–280.2 | 25.7% |
| tape_drop | 2.0 | 1.9–2.0 | 0.2% |
| step_total | 1080.6 | 970.1–1140.7 | 100.0% |

トップ 3: backward（44.7%・482.7 µs）・device_update（25.7%・
277.5 µs）・forward_resident（23.8%・256.9 µs）。フェーズ和／合計:
94.4%（差分は各フェーズ中央値の非加法性を含み、固定費は未測定）。

##### train_phases / cuda / fresh（GB10）

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 3.0 | 3.0–3.3 | 0.6% |
| leaf_register | 1.6 | 1.6–1.7 | 0.3% |
| forward | 176.5 | 174.9–176.7 | 34.1% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 207.5 | 188.0–216.4 | 40.1% |
| param_readout | 87.0 | 66.8–92.1 | 16.8% |
| host_sgd | 54.4 | 46.2–65.0 | 10.5% |
| apply_params | 0.3 | 0.3–0.3 | 0.1% |
| tape_drop | 2.1 | 1.9–2.1 | 0.4% |
| step_total | 518.0 | 515.0–539.7 | 100.0% |

トップ 3: backward（40.1%・207.5 µs）・forward（34.1%・176.5 µs）・
param_readout（16.8%・87.0 µs）。フェーズ和／合計: 102.8%（差分は各
フェーズ中央値の非加法性を含み、固定費は未測定。個別フェーズの 5 run
中央値の和が合計フェーズの中央値を上回る統計上の事象で、aggregate.md
の値をそのまま転記する）。

##### train_phases / cuda / reuse（GB10）

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 2.5 | 2.4–2.6 | 0.8% |
| leaf_register | 0.3 | 0.3–0.3 | 0.1% |
| forward_resident | 155.9 | 154.2–156.8 | 49.1% |
| loss_readout | 0.0 | 0.0–0.0 | 0.0% |
| backward | 149.1 | 147.2–149.3 | 46.9% |
| device_update | 8.0 | 7.9–8.1 | 2.5% |
| tape_drop | 0.9 | 0.8–1.0 | 0.3% |
| step_total | 317.5 | 313.6–317.7 | 100.0% |

トップ 3: forward_resident（49.1%・155.9 µs）・backward（46.9%・
149.1 µs）・device_update（2.5%・8.0 µs）。フェーズ和／合計: 99.7%
（差分は各フェーズ中央値の非加法性を含み、固定費は未測定）。

#### 17.6.3 所見（数値から言えることのみ）

- **backward が cpu 2 セル・cuda fresh で最大の残差**（cpu 41.9〜
  44.7%・cuda fresh 40.1%）。cuda reuse のみ forward_resident
  （49.1%・155.9 µs）が backward（46.9%・149.1 µs）をわずかに上回り、
  両者がほぼ拮抗する構成になっている。Mac 分（§17.3。backward が
  4 セルとも最大）とは cuda reuse の 1 セルで順位が異なる
- **cpu reuse は fresh より step_total が速い**（1080.6 µs 対
  1130.5 µs）が、更新区間は reuse の `device_update`（277.5 µs・
  25.7%）が fresh の `param_readout`＋`host_sgd`＋`apply_params`
  （40.2+65.4+0.8=106.4 µs・9.4%）より 171.1 µs 大きい。step_total
  の差は forward／backward 側では説明できない（forward_resident
  256.9 対 forward 252.0・backward 482.7 対 473.2 でいずれも reuse が
  僅かに大きい）ため、フェーズ和／合計が fresh 74.2%・reuse 94.4%
  と異なる点（計装されていない区間の差）と併せて未確定の所見に
  とどめる。Mac 分（§17.3。cpu reuse が fresh より遅い）とは方向が
  逆である。`device_update` は `docs/perf/train-resident-grad-
  device-update.md`（#1212）が対象とする区間で、絶対値は Mac の
  122.3 µs の約 2.3 倍
- **cuda fresh は更新区間が step_total の 27.4%**（`param_readout`
  87.0＋`host_sgd` 54.4＋`apply_params` 0.3=141.7 µs）を占める。
  cuda reuse では同区間が `device_update` 8.0 µs（2.5%）に置き換わり、
  fresh→reuse の step_total 差（518.0→317.5 µs・−200.5 µs）の
  大半がこの区間（−133.7 µs）と backward（207.5→149.1 µs・
  −58.4 µs）で構成される
- **cuda の tape_build（2.5〜3.0 µs）は cpu（0.2〜0.3 µs）より 1 桁
  大きい**。Mac の metal（15 µs 前後）ほどの差ではなく step_total の
  0.6〜0.8%
- フェーズ和／合計は cpu fresh が 74.2% と他 3 セル（94.4〜102.8%）
  から離れている。§17.3 と同じく、この比は各フェーズの中央値の和を
  `step_total` の中央値で割ったもので加法的ではなく、この差だけから
  「計装されていない固定費が cpu fresh で大きい」とは判断できない
  （iteration 単位の残差集計は未実施）
- 参考（同一形状 size=64・条件は異なるため断定しない）: §11.3／§11.4
  の v0.6.0 実測は cpu fresh 13.631 ms・cpu reuse 8.093 ms・cuda
  fresh 11.789 ms・cuda reuse 5.598 ms（backward 75.1〜97.5%）で、
  本節の step_total（0.318〜1.131 ms）とは 1〜2 桁異なる。v0.6.0 →
  v0.9.0 の間に backward の GEMM 結線（#1211／#1214）・resident 勾配
  経路（#1212／#1559）等が入っているが、本節は before/after A/B を
  取っていないため原因帰属の判定はしない。#1980 の出典スコアボード
  （リポジトリ外 Artifact。最速相手比）は本節では参照・検証していない

#### 17.6.4 施策の起票案（列挙のみ。起票はしていない。新規 issue 化は
ユーザー承認が必要）

- backward の GEMM／非 GEMM 内訳を診断計装パッチで取得する（§17.4
  第 1 項と重複。GB10 でも同様に未取得）
- cpu reuse の `device_update`（277.5 µs・25.7%。Mac の約 2.3 倍）
  の内訳切り分け（新規。§17.4 第 3 項〈cpu reuse の fresh 比後退〉
  と近縁だが GB10 では step_total は reuse が速く、更新区間単独の
  絶対値が論点）。`docs/perf/train-resident-grad-device-update.md`
  （#1212）が近縁の既存記録。**診断基盤は #2106 で追加済み**
  （`docs/perf/cpu-reuse-device-update.md`。実機 5 run 実測は未実施）
- cuda fresh の `param_readout`＋`host_sgd`＋`apply_params`
  （141.7 µs・27.4%）削減余地の確認（新規。reuse 経路では `device_update` 8.0 µs に
  置き換わっている区間で、fresh 経路にのみ残る D2H 読み出しとホスト
  SGD の固定費）。**診断基盤は #2116 で追加済み**（`docs/perf/cuda-train-forward-resident-diagnosis.md`。
  実機 5 run 実測は未実施）
- cuda reuse で forward_resident（155.9 µs）が backward と拮抗する
  点の内訳確認（新規。forward 側の encode／同期回数の診断カウンタ。
  `docs/backend-cuda-async-execution-design.md` が同期契約の既存記録）。**診断基盤は #2116 で追加済み**（`docs/perf/cuda-train-forward-resident-diagnosis.md`。
  実機 5 run 実測は未実施）
- cpu fresh のフェーズ和／合計 74.2% の残差を iteration 単位で直接
  集計する計装（§17.3 末尾の「未実施」と同じ。Mac 分では列挙して
  いなかったため新規に列挙）
- metal 固有の 2 項（§17.4 第 2・4 項）は GB10 には該当しない

#### 17.6.5 限界

- backward 内部の内訳は Mac 分と同じく未取得（registry ビルド）
- 常駐 2 プロセス（`compute_apps=2`）を停止していないため、完全な
  専有ではない（gpu_util は各 run 開始時 0%。RULE.txt は存在の記録
  のみと事前宣言）
- v0.6.0 実測（§11）との差は条件差（バイナリ・負荷・経路変更）を
  分離していないため参考にとどめる

## 18. v0.11.0 Mac mini 再計測（Apple M4・2026-10-20。イシュー #3180）

### 18.1 目的・条件

Mac mini の 0.11.0 系列 B で fandhe-ai の train Metal（reuse 2.133 ms）が PyTorch（0.689 ms）に大きく劣後し、M4 Max（1.121 ms）の約 2 倍
だったため、どの区間・どの同期が時間を占めるかを測った。**診断のみ**（tolerance・判定規則・相手側ベンチ・ライブラリの `src/` と既定値は不変）。
規則・生ログ・集計は `docs/perf/logs/train-infer-phases-macmini-3180/`（`RULE.txt` は計測前に固定）。

- 腕 A（phase 内訳）: registry `fandhe-ai =0.11.0` の `bench-fandhe --task train|infer --phases`・cpu／metal × fresh／reuse の 8 セル・5 プロセス・
  load1 < 3.0 ゲート 5/5 通過。計測前コミット `b2267d46` の展開ツリー（`.rev-stamp`・ツリー指紋一致）。
- 腕 B（同期回数・同期固定費）: 同ツリーの main workspace（HEAD ソース。v0.11.0 から 95 commit 先）。**腕 A と腕 B はソース版が異なる**
  （bench-fandhe からは同期カウンタを読めず、backend-metal の直接依存追加は承認事項のため行っていない）。

### 18.2 train の区間内訳（Mac mini・5 run 中央値。µs）

出典: `logs/train-infer-phases-macmini-3180/aggregate.md`。

| セル | tape_build | forward(_resident) | backward | 更新区間 | step_total |
|---|---:|---:|---:|---|---:|
| cpu fresh | 0.0 | 210.7 | 440.8 | readout＋host_sgd＋apply 58.1 | 719.1 |
| cpu reuse | 0.0 | 206.4 | 451.5 | device_update 117.6 | 778.4 |
| metal fresh | 14.2 | 958.3 | 1293.1 | readout＋host_sgd＋apply 57.8 | 2324.4 |
| metal reuse | 11.4 | 945.4 | 928.4 | device_update 2.2 | 1885.9 |

- Metal は forward と backward がほぼ二分する（reuse は 50.1%／49.2%）。cpu は backward が 58.0〜61.3%。
- 注意: `phases` の `step_total` は通常ベンチの測定窓より狭く、系列 B の値と一致しない（Metal reuse は 1885.9 µs 対 2132.9 µs。cpu reuse は 778.4 対 1105.9 µs）。差の原因は切り分けていない。
- CPU `device_update`（reuse）は 117.6 µs（M4 Max 0.9.0 は 122.3 µs）。参考: 既存の #2106 診断テスト（HEAD ソース・単発 2 回）の in-situ `device_update` は 28.0〜30.0 µs で、
  bench の区間値と約 4 倍の差がある（原因未調査。cpu-diag は依存版が正式系列と異なりうる参考値。ログ README 参照）。backward 内部（GEMM／非 GEMM）の内訳は
  診断パッチが必要で**未取得**。

### 18.3 同期回数の実測（腕 B・Mac mini）

| 窓 | encode／command_buffer／wait | 設計 doc の机上導出 |
|---|---|---|
| steady-state 1 step 全体 | 11／7／7 | 11／7／7 と一致 |
| backward 窓のみ（5 試行） | 5／3／3（全試行同一） | 5／3／3 と一致 |
| 差し引き（forward＋loss＋update） | 6／4／4 | — |

backward 3 wait・forward 側 4 wait という構成が実機で確認できた（assert は緩めていない）。副系列（v0.11.0 タグのツリー）は未実施。

### 18.4 同期 1 回の固定費（Mac mini）

- 空 dispatch（`MetalContext::dispatch_sync(|_| {})`。cb＋1・wait＋1 の構造検査を全反復で通過）: 5 run 中央値 **14.5 µs**（run 別 11.5〜25.0 µs。`crates/backend-metal/tests/sync_fixed_cost_diag.rs`）。
  従来の推定値（約 0.29 ms）の約 1/20 で、**この推定は空の同期では再現しない**。
- 実カーネルを伴う同期（既存 `infer_fixed_cost_diag`・単発 n=40）: wall 400.3 µs・GPU busy 168.3 µs・`host_fixed`（wall − GPU busy − 転送）208.4 µs。
  同じ wait 1 回でも空 dispatch の約 14 倍で、**同期の固定費は実カーネルを載せた同期のほうが大きい**（原因は切り分けていない。GPU 起床・クロック状態・完了通知の遅延などが候補だが未検証）。
- 同一機体内の外挿: (train Metal reuse 1885.9 − infer Metal reuse 331.0) ÷ (wait 7 − 1) = **259.1 µs／同期**。この値は空 dispatch より実カーネル同期（208.4 µs）と近い。
  infer の wait 数は診断テストが再現する経路の 1 回を仮定した値で、`predict_resident` の実 wait 数は未確認。

### 18.5 M4 Max との差の帰属（版違いの比較。数値のみで原因は断定しない）

M4 Max 0.9.0（§17.2）と Mini 0.11.0 の区間差（Metal・µs）。**版が異なる比較**で、M4 Max の 0.11.0 phase 内訳は無い（新規計測は所有者指示により Mac mini に限る）。

| 区間 | M4 Max 0.9.0 reuse | Mini 0.11.0 reuse | 差 | M4 Max 0.9.0 fresh | Mini 0.11.0 fresh | 差 |
|---|---:|---:|---:|---:|---:|---:|
| tape_build | 14.9 | 11.4 | −3.5 | 15.7 | 14.2 | −1.5 |
| forward(_resident) | 516.3 | 945.4 | +429.1 | 668.4 | 958.3 | +289.9 |
| backward | 524.6 | 928.4 | +403.8 | 854.3 | 1293.1 | +438.8 |
| device_update／更新 3 区間 | 3.4 | 2.2 | −1.2 | 51.0 | 57.8 | +6.8 |
| step_total | 1061.6 | 1885.9 | +824.3 | 1596.6 | 2324.4 | +727.8 |

- 差の大半は forward（reuse で +429.1 µs・52.1%）と backward（+403.8 µs・49.0%）に出ている。tape_build と更新区間は無視できる。
- forward 4 wait・backward 3 wait で割ると 107 µs／wait・135 µs／wait（算術のみ。GPU 計算速度の差〔M4 は M4 Max より GPU コアが少ない〕と同期固定費の差は、この計測だけでは分離できない）。
- 同期で説明できる量（Mini reuse）: wait 7 × 空 dispatch 14.5 µs = 101.8 µs は step_total の **5.4%**（未説明の残差 94.6%）。wait 7 × 実カーネル同期の `host_fixed` 208.4 µs = 1458.8 µs は
  step_total の **77.4%**（残差 22.6%）。M4 Max 側の同期固定費は未測定のため、Mini と M4 Max の差 824.3 µs のうち同期が占める分は**算出できない**。
- 結論の範囲: 空の同期固定費は小さく、同期ゼロ化の効果見積りには使えない。実カーネルを伴う同期の固定費（約 208〜259 µs／同期）が Mini の step_total の大半を説明しうるが、
  GPU 計算時間との分離は未了。同期回数を相手並みへ減らす・ゼロ化する判断（#3195・#3208・#3217）には、実カーネル同期を 1 回減らした A/B が必要。

### 18.6 限界

- 腕 A（0.11.0）と腕 B（HEAD）のソース版が違う。同期カウンタは bench-fandhe から読めていない。
- 実カーネル同期の固定費は `infer_fixed_cost_diag` の単発値（n=40）のみで 5 run 化していない。
- `diag-instrumentation.patch` による backward 内部の内訳は未取得。M4 Max の 0.11.0 phase 内訳は無い。
- checksum の一致は bit 同一の証拠ではない。

## 19. v0.11.0 GB10 再計測（DGX Spark GB10・イシュー #3189）

**状態: GB10 で実測済み（2026-10-21、計測 SHA `ad1d106e4`、負荷ゲート 15/15 pass）。** 数値は `docs/perf/logs/cuda-train-infer-gb10-3189/gb10/aggregate.md`（`aggregate.py` exit 0）の機械出力の転記で、
生ログ一式（5 run・nsys 窓別 csv・env_info・rev-stamp・ツリー指紋 before／after／verify・SHA256SUMS）は同 `gb10/` に置く。推定値・開発機（Mac）の出力・コード読解の約 9 回は実測として使っていない。
規則は `docs/perf/logs/cuda-train-infer-gb10-3189/RULE.txt`（計測前に固定）、実行手順は同 `README.md`。診断のみで本番コード・既定値・tolerance は不変。
CUDA Graph の step capture は #1350（§16）で中立と判定済みで、その判定は覆さない（見込みの数値化だけを行う）。

### 19.1 条件

- 腕 A: `bench-fandhe`（registry `fandhe-ai =0.11.0`）の `--task train|infer --device cuda|cpu --mode fresh|reuse --phases` を 5 run。
- 腕 B: HEAD ソースの main workspace（同期・launch の計数は nsys、固定費は #2109 の診断を借用、forward 内訳は #2116 を無改変で実行）。
- 腕 A と腕 B のソース版が違う（腕をまたぐ比較には版差を含む）。bench-fandhe に backend-cuda の直接依存を足すのは依存 allowlist の変更で所有者承認が要るため行わない。
- 計測ノードは GB10 単独（常駐サービスは停止せず、各計測前に load1 < 1.0 かつ GPU utilization 0% の負荷ゲートを 15 回通過）。

### 19.2 train の区間表（cuda fresh／reuse。腕 A、5 run 中央値）

fresh（step_total 511.1 µs）:

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 3.1 | 2.9–3.7 | 0.6% |
| leaf_register | 1.7 | 1.2–2.0 | 0.3% |
| forward | 176.2 | 174.0–178.2 | 34.5% |
| backward | 207.5 | 190.2–217.6 | 40.6% |
| param_readout | 66.9 | 65.7–91.0 | 13.1% |
| host_sgd | 52.1 | 49.9–64.4 | 10.2% |
| apply_params | 0.3 | 0.3–0.3 | 0.1% |
| tape_drop | 2.1 | 1.7–2.2 | 0.4% |

reuse（step_total 332.3 µs）:

| phase | 中央値 (µs) | min–max (µs) | 合計比 |
|---|---:|---|---:|
| tape_build | 2.4 | 2.3–2.7 | 0.7% |
| leaf_register | 0.3 | 0.3–0.4 | 0.1% |
| forward_resident | 154.8 | 153.2–155.6 | 46.6% |
| backward | 165.0 | 164.7–166.4 | 49.7% |
| device_update | 7.9 | 7.8–8.0 | 2.4% |
| tape_drop | 0.9 | 0.8–0.9 | 0.3% |

0.9.0 の既存値（§17.6.2）は forward_resident 155.9 µs・backward 149.1 µs・device_update 8.0 µs。0.11.0 の forward_resident は 154.8 µs でほぼ同じ、backward は 165.0 µs。
cpu の区間表（参考）は `aggregate.md` を参照（cpu reuse の step_total 970.7 µs、device_update 289.0 µs）。

### 19.3 同期回数・launch 回数（nsys・窓別 K=20／120 の差分法。1 step あたり）

| window | sync | launch | htod | dtoh | htod_sync | dtoh_sync | alloc | free | wait_event | 決定性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fwd | 3 | 4 | 3 | 3 | 0 | 0 | 5 | 5 | 10 | 決定的 |
| fwd_bwd | 8 | 15 | 10 | 6 | 0 | 0 | 14 | 14 | 28 | 決定的 |
| full | 8 | 16 | 10 | 6 | 0 | 0 | 14 | 14 | 28 | 決定的 |
| infer_reuse | 1 | 2 | 1 | 1 | 0 | 0 | 3 | 3 | 6 | 決定的 |

区間への割り当て（RULE 規則 2）: forward 3 同期・4 launch、backward 5 同期・11 launch、update＋tape_drop 0 同期・1 launch、full 8 同期・16 launch。infer reuse は 1 同期・2 launch。
コード読解の推定値「約 9 回」は実測の **8 回**（決定的）に置き換わる。

### 19.4 launch／同期の固定費（N=128・5 run 中央値）

| layer | phase | 中央値 (µs) | min–max (µs) |
|---|---|---:|---|
| E | sync_idle | 0.29 | 0.3–0.3 |
| E | tiny_roundtrip | 6.14 | 5.4–6.2 |
| E | event_create_drop | 0.18 | 0.2–0.2 |
| L2 | launch_issue | 1.82 | 1.7–2.2 |
| L2S | kernel_wait | 9.65 | 9.4–9.7 |

`tiny_roundtrip` は 1×1×1 GEMM の launch＋同期で、引数なしの空カーネルの代替（RULE 規則 5）。

`unified_memory_probe`（腕 B-4。device_name `NVIDIA GB10`。決定的な値・1 回）: MANAGED_MEMORY=1・CONCURRENT_MANAGED_ACCESS=1・PAGEABLE_MEMORY_ACCESS=1・
PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES=1・DIRECT_MANAGED_MEM_ACCESS_FROM_HOST=0・HOST_NATIVE_ATOMIC_SUPPORTED=1・INTEGRATED=1・CAN_MAP_HOST_MEMORY=1・
CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM=1。#2123 側 doc への転記は同イシューの担当で本件では行わない。

### 19.5 帰属と見込み（record-only。原因の断定はしない）

train reuse step_total 332.3 µs、infer reuse iter_total 99.7 µs、差 232.6 µs。同期回数は train full 8・infer 1。

| c の種別 | c (µs) | (n_full−1)×c (µs) | step_total に対する説明率 | 未説明残差 (µs) |
|---|---:|---:|---:|---:|
| sync_idle | 0.29 | 2.0 | 0.6% | 330.3 |
| tiny_roundtrip | 6.14 | 43.0 | 12.9% | 289.3 |
| 実カーネル同期（kernel_wait_derived） | 63.18 | 442.3 | 133.1% | −110.0 |

- 見込みの幅は 2.0〜442.3 µs と極めて広く、c の取り方で step_total を説明できる割合が 0.6%〜133% まで動く。実カーネル同期の 63.18 µs は同期待ちにカーネル実行時間が混じる値で、
  同期 1 回の固定費とは読めない（説明率 133.1% は過大で未説明残差が負になる）。固定費としての下限側（sync_idle・tiny_roundtrip）では説明率は 0.6%〜12.9% で、残りの大半は未説明。
- launch 固定費の上限 (launch_count−1)×launch_issue = (16−1)×1.82 = 27.4 µs（step_total の 8.2%）。
- 1 同期あたりの外挿 (step_total−iter_total)/(n_full−n_infer) = 33.2 µs。実測の固定費（tiny_roundtrip 6.14 µs）と比べて約 5 倍で、約 27 µs の再計算とは一致しない。

### 19.6 後続（#3205・#3217・#3202・#3203）への入力

- 同期は 1 step 8 回（forward 3・backward 5）で決定的。1 回あたりの純固定費（sync_idle 0.29 µs・tiny_roundtrip 6.14 µs）が小さいため、同期回数の削減だけで step_total の大半を取れる見込みは実測では支持されない
  （(n_full−1)×c は 2.0〜43.0 µs＝説明率 0.6%〜12.9%）。同期点ごとに待たされるカーネル実行・D2H 時間（kernel_wait_derived 側）の寄与は未分解で、後続は同期点単位の A/B で確認する。
- launch 集約の上限は 27.4 µs（step_total の 8.2%）。
- H2D 10 回・D2H 6 回・alloc／free 各 14 回が 1 step にある（いずれも非 async 経路は 0）。回数と区間の対応づけは今後の入力。
- GB10 は INTEGRATED=1・PAGEABLE_MEMORY_ACCESS=1 で、ホスト・デバイス間の往復が統一メモリ上にある（施策の可否判断は #2123 の担当）。
- 2116 の forward_resident 内訳は `cuda-train-forward-resident-diagnosis.md` §6。

### 19.7 限界

- 腕 A（registry 0.11.0）と腕 B（HEAD）の版差。腕 A の infer reuse iter_total（99.7 µs）と腕 B の public predict_resident（99.3 µs）は近いが、同一バイナリではない。
- `tiny_roundtrip` は空カーネルの代替（空カーネルの直接計測は新規 `unsafe` が要るため行っていない）。
- nsys は時間を汚すため回数と record-only の用途にだけ使い、区間時間には使っていない。
- checksum の一致は bit 同一の証拠ではない。
- 腕 C（#3203 前後の A/B）は未計測。
