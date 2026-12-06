# CUDA GEMM reuse 計測境界のフェーズ分解（H2D／カーネル／D2H／同期。イシュー #1182）

## §1 位置づけ

`#1142`（`docs/perf/cuda-gemm-candle-gate-remeasurement.md` §4.3・§8）は、N=1024/2048/4096
の `gemm --mode reuse` が candle 比未達（#1031 未達）のまま終わった原因について、
「reuse の計測境界に残る H2D／D2H／同期の固定費が candle 比を押し下げている」と
**推定**したまま確定していなかった。一方 `#1137`（`docs/perf/cuda-wmma-f16-perf-triage.md`
隣接。`cuda_floor_bench`）はカーネル単体（launch-only）計測で candle を上回る TFLOPS を
記録している。本ドキュメントはこの 2 つの計測の間を、`train --phases`（#1009・#1010）と
同じ方法論（公開 API 呼び出し境界でのフェーズ分解 + 非公開 API での内部分解）で埋め、
#1142 §4.3 の推定を実測で検証・精緻化する。

**結論を先に述べる**: #1142 §4.3 の推定は**部分的に不正確**だった。`matmul` 区間
（H2D A/B・カーネル実行・D2H・ストリーム同期を含む）単体は candle の fresh 全体より
**高速**（§7）であり、reuse 総計が candle 比未達になる主因は H2D／D2H そのものではなく、
**ベンチハーネス自身が追加する `host_copy`（二重ホストコピー）と `checksum`（全要素和）
の計算コストが `iter_total` の 40〜58% を占めること**である（§6）。

## §2 計測環境・プロトコル

- 実機: DGX Spark GB10（sm_121）。`docs/perf/logs/cuda-gemm-reuse-phase-1182/env_info.txt`
  参照（実ホスト名は含めない）。計測前後で `nvidia-smi --query-gpu=utilization.gpu` 0% を
  確認（GPU 競合なし）
- driver 580.173.02・CUDA 13.0（nvcc V13.0.88）・rustc/cargo 1.97.0
- 転送元: main コミット `b5a2cb681b9a27d4506c71c612c00d0b2fb96e47` + 本 PR の未コミット
  変更ツリー（`docs/real-hardware-verification-env.md` §3〜4 の rsync 方式。単一コミットは
  本実測の後に作成される。#1025/#1139 と同じパターン）
- 2 層構成:
  - **Layer A**（公開 API 境界。`bench-fandhe gemm --mode reuse --phases`。framework-compare
    ピン `fandhe-ai =0.6.0`〈crates.io 公開版〉固定）: `matmul`／`to_tensor`／`host_copy`／
    `checksum`／`iter_total` の 5 区間。N=1024/2048/4096 × 5 回計測（各 20 warmup + 20 測定
    の中央値）
  - **Layer B**（`crates/backend-cuda` 非公開 API。`gemm_reuse_phase_diag_tests`。HEAD ツリー）:
    `h2d_a`／`h2d_b`／`alloc_c`（プール経由）／`launch_issue`（投入のみ）／`kernel_wait`
    （明示 `stream.synchronize()`）／`d2h`（`clone_dtoh` + `synchronize`）／`host_copy`
    （`to_vec()`）の 7 区間。N × 変種（`Select`＝本番同一の形状条件付き自動選択、
    `Classic`＝常に classic 固定）の 6 組合せ × 5 回計測（各 20 warmup + 20 測定の中央値）
- 参考系列（HEAD path patch によるビルド）は時間の都合で本ラウンドでは未実施
  （§9 AC-3 に記載。0.6.0 と HEAD の `kernels.rs`〈TILED_F32〉に差分があるため
  `Classic` 変種を近似比較用として用意した — §5）
- ログ: `docs/perf/logs/cuda-gemm-reuse-phase-1182/`（`layerA-phases-N{1024,2048,4096}.log`・
  `layerA-ac2.log`・`layerB-run{1..5}.log`・`env_info.txt`）

## §3 Layer A 実測（正式系列 `fandhe-ai =0.6.0`）

N ごとの phase 中央値（5 回計測の中央値。単位 ms、括弧内は 5 回の生値）:

| N | matmul | to_tensor | host_copy | checksum | iter_total |
| --- | --- | --- | --- | --- | --- |
| 1024 | 0.582（0.571, 0.588, 0.581, 0.582, 0.581） | ~0 | 1.272（1.437, 1.272, 1.232, 1.355, 1.102） | 0.535（0.533, 0.540, 0.533, 0.540, 0.535） | 2.402（2.537, 2.402, 2.346, 2.475, 2.235） |
| 2048 | 3.214（3.214, 3.230, 3.206, 3.209, 3.216） | ~0 | 4.148（4.061, 4.033, 4.211, 4.253, 4.148） | 2.131（2.131, 2.134, 2.130, 2.131, 2.129） | 9.514（9.514, 9.457, 9.620, 9.620, 9.506） |
| 4096 | 38.227（32.662, 38.227, 36.881, 39.862, 41.056） | ~0 | 18.545（14.387, 18.545, 16.793, 19.841, 18.566） | 8.635（8.628, 8.605, 8.635, 8.635, 8.649） | 65.088（56.189, 65.088, 62.307, 68.135, 69.254） |

`init_s`（デバイス/tape 初期化。1 回のみ）: N=1024 約 0.40〜0.54 s・N=2048 約 0.41 s・
N=4096 約 0.44〜0.47 s（既存 `run_gemm_reuse` の `init_s` と同オーダー）。

**AC-2（挙動不変）**: `--phases` なしの `gemm --mode reuse` を同一セッションで実行し
（`results-dgx-gemm-nonphases-ac2.jsonl`）、checksum が完全一致することを確認した
（N=1024: `-1855.597736`、N=2048: `-6016.774008`、N=4096: `-25768.747284`。いずれも
phases 版 1 ラン目と bit 単位で一致）。JSONL のキー集合（`gflops` の有無・`phase`/
`phase_index` の有無）も既存スキーマのまま変わらない。`run_gemm_reuse` 関数本体は本
イシューで一切変更していない（`git diff` で確認済み）。要素単位検証（`parity_*`）は
全 N・全反復で `fail_count=0`（厳密ゼロ）。

`summarize.py --strict` を新規節（`(a'')`）付きで実行し exit 0 を確認した
（`docs/perf/logs/cuda-gemm-reuse-phase-1182/` にはログのみを残し、`summary.md` §後述
に生成表を転記）。

## §4 Layer B 実測（`crates/backend-cuda` 内部分解。5 回計測の中央値、単位 ms）

| N | kernel | h2d_a | h2d_b | alloc_c | launch_issue | kernel_wait | d2h | host_copy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | Select | 0.0845 | ≈h2d_a | ~0 | ~0.003 | 0.1908 | 0.0752 | 1.4081 |
| 1024 | Classic | 0.0846 | ≈h2d_a | ~0 | ~0.003 | 0.3191 | 0.0755 | 1.3709 |
| 2048 | Select | 0.3043 | ≈h2d_a | ~0 | ~0.007 | 1.3132 | 0.2823 | 5.7229 |
| 2048 | Classic | 0.3032 | ≈h2d_a | ~0 | ~0.007 | 2.2644 | 0.2826 | 5.5644 |
| 4096 | Select | 1.1634 | ≈h2d_a | ~0 | ~0.008 | **13.6009**（12.24〜16.81 のばらつき） | **495.07**（26.0〜647 の二峰性） | 20.6074 |
| 4096 | Classic | 1.1623 | ≈h2d_a | ~0 | ~0.008 | **20.2845** | **528.77**（24.9〜655 の二峰性） | 20.3596 |

N=4096 の `d2h` は 5 回中 2〜3 回が 500〜650 ms、残り 2〜3 回が 25〜27 ms という**顕著な
二峰性**を示した（各回の生値は `docs/perf/logs/cuda-gemm-reuse-phase-1182/layerB-run{1..5}.log`
参照）。これは既知の「大容量バッファ per-call アロケーション＋転送の閾値サイズと二峰性」
（`docs/perf/cuda-large-buffer-percall-alloc-transfer-threshold.md`。イシュー #1169）と
整合する挙動であり、本ファイルの `d2h` 区間が反復ごとに**新規 `Vec<f32>`（未タッチページ）
を `clone_dtoh` の宛先にする**設計（本番 `readback` と同型）に起因すると考えられる。
N=1024/2048 では顕在化しない（64 MiB 未満のため閾値を下回る）。

## §5 突合

`kernel_wait`（Layer B）と #1137 `cuda_floor_bench`／#1136 classic baseline の
TFLOPS 換算値との比較（2·N³ / TFLOPS）:

| N | 変種 | kernel_wait 実測 | TFLOPS 換算（出典） | 差 |
| --- | --- | --- | --- | --- |
| 1024 | Select | 0.191 ms | 0.191 ms（#1137: 11.23 TFLOPS） | ほぼ一致 |
| 2048 | Select | 1.313 ms | 1.322 ms（#1137: 13.00 TFLOPS） | 1% 未満 |
| 4096 | Select | 13.601 ms | 13.45 ms（#1137: 10.22 TFLOPS） | 1% 程度 |
| 1024 | Classic | 0.319 ms | 0.318 ms（#1136: 6.75 TFLOPS） | ほぼ一致 |
| 2048 | Classic | 2.264 ms | 2.297 ms（#1136: 7.48 TFLOPS） | 1.5% 程度 |
| 4096 | Classic | 20.285 ms | 20.36 ms（#1136: 6.75 TFLOPS） | 1% 未満 |

`kernel_wait` は独立計測（#1136/#1137）と極めて良く一致しており、本診断テストの計時方式
（`launch_issue` の非同期投入直後ではなく明示 `stream.synchronize()` を挟んだ区間を
`kernel_wait` とする設計。ファイル冒頭コメント参照）の妥当性を裏付ける。

`h2d_a + h2d_b + alloc_c + launch_issue + kernel_wait + d2h`（Layer B。`host_copy` を除く
= Layer A `matmul` に対応する区間）と Layer A `matmul` の突合（N=1024/2048。N=4096 は
§4 の d2h 二峰性のため突合に使えない）:

| N | Σ Layer B（matmul 相当） | Layer A `matmul` | 差 |
| --- | --- | --- | --- |
| 1024（Select） | 0.566 ms | 0.582 ms | 3% 程度 |
| 2048（Select） | 3.163 ms | 3.214 ms | 2% 程度 |

N=1024/2048 では 2 層の独立計測が ±3% で一致しており、Layer B の分解が Layer A の
`matmul` 区間の内訳として妥当であることを確認した。N=4096 は Layer B 側の `d2h` 二峰性
（§4）により Σ Layer B（500〜570 ms オーダー）が Layer A `matmul`（38.2 ms）と大きく
乖離する。これは production 経路（`run_f32_kernel`。Layer A が経由する）と診断テスト
（Layer B）とで D2H の挙動が異なることを示唆しており、**N=4096 の D2H 内訳は本ラウンドの
計測方法では確定できない**（§8 スコープ外・§9 ユーザー判断事項）。

`Select` と `Classic` は 0.6.0/HEAD の `kernels.rs`（TILED_F32 ソース）差分（イシュー
#1137 の cp.async パイプライン分岐追加）を反映し、`kernel_wait` が N=2048/4096 で
`Select`（pipeline 経由）の方が `Classic` より 1.5〜1.7 倍速い。Layer A（0.6.0 固定）の
`matmul` は 0.6.0 の `select_tiled_f32_kernel`（pipeline 分岐なし。事実上 `Classic` 相当）
を経由するため、`Classic` 系列との突合がより正確な近似となる。

## §6 固定費の帰属（#1142 §4.3 推定の当否）

Layer A の `iter_total` に対する各区間の比率（N 別。中央値ベース）:

| N | matmul | host_copy | checksum |
| --- | --- | --- | --- |
| 1024 | 24.2% | 53.0% | 22.3% |
| 2048 | 33.8% | 42.7% | 22.4% |
| 4096 | 58.1%〜38.2%（回次でばらつき） | 25.6%〜28.5% | 13.3%〜15.4% |

**#1142 §4.3 の推定「H2D／D2H／同期の固定費が候補比を押し下げている」は部分的に不正確**
である。`matmul`（H2D A/B・カーネル実行・D2H・同期を全て含む区間）単体は §7 のとおり
candle の fresh 全体より高速であり、H2D／D2H／同期自体は candle 比未達の主因ではない。
`iter_total` を押し上げているのは、`matmul` の**外側**でベンチハーネス自身が行う
`host_copy`（`readout_var` の `contiguous().as_slice().to_vec()`。`clone_dtoh` が既に
返した `Vec<f32>` に対する**二重目**のホストコピー）と `checksum`（全要素和。イシュー
#965 の縮退検出のための診断コスト）であり、両者を合計すると `iter_total` の
**約 66〜75%**（N=1024: 75.3%・N=2048: 65.1%・N=4096 は d2h 二峰性の影響で回次により
39〜44%）を占める。これらは fandhe-ai の GEMM 実行そのものではなく**計測ハーネスの
診断コスト**である点が、#1142 §4.3 の推定を精緻化する本ドキュメントの主要な訂正点。

## §7 カーネル専有時間ベースの candle 比（参考値）

分母は候補系列の同一セッション再計測ではなく `#1142`（`docs/perf/
cuda-gemm-candle-gate-remeasurement.md` §表。正式系列・GB10 実機・candle `gemm cuda <N>
fresh` の 5 回計測中央値）を参照する（N=2048 は candle 無効データのため #1142 で判定不能
のまま。本ラウンドでは candle 再計測を実施していない — §9）。

| N | fandhe `matmul` 中央値（本ラウンド） | candle fresh 中央値（#1142 正式系列） | 比（candle/fandhe） |
| --- | --- | --- | --- |
| 1024 | 0.582 ms | 0.9236 ms | **1.59 倍**（fandhe 優位） |
| 2048 | 3.214 ms | 判定不能（candle 無効データ。#1142） | - |
| 4096 | 38.227 ms | 56.324 ms | **1.47 倍**（fandhe 優位） |

参考として `kernel_wait`（Select。転送を一切含まない純カーネル時間）ベースでは:

| N | fandhe `kernel_wait` 中央値 | candle fresh 中央値 | 比（candle/fandhe） |
| --- | --- | --- | --- |
| 1024 | 0.1908 ms | 0.9236 ms | 4.84 倍 |
| 4096 | 13.601 ms | 56.324 ms | 4.14 倍 |

**この参考値は分子分母が非対称**（fandhe 側は転送を除外〈`kernel_wait`〉または同一
セッション内〈`matmul`〉、candle 側は別セッション・転送込みの fresh 全体）であり、
fandhe に有利な方向に偏っている点に注意（§9 の「candle 側 kernel-only 計測」課題参照）。
既存の正式ゲート判定（`compare_gemm_gate.py`。`iter_total` 相当の `gemm --mode reuse`
非 phases 版の median_s を使用）は本ドキュメントでは変更しない（AC-2）。#1031 の
判定結果（N=1024/4096 未達・N=2048 判定不能。#1142 確定）はそのまま維持される。

## §8 スコープ外

- `Tensor<f32>` のデバイス常駐化・公開 API へのホスト転送なし同期 API 追加
- candle `gemm-transfer-split`（#1103 が metal 限定と決定済み）の cuda 拡張
- #1031 判定境界の再定義・spec（REQ-8／REQ-2）変更・tolerance／baseline 追加
- framework-compare ピン `=0.7.0` 更新・`run_all*.sh` への `gemm --mode reuse --phases`
  組み込み（診断専用のため標準スイープには含めない）
- N=4096 の D2H 二峰性の根本原因の特定（#1169 と同一現象の可能性が高いが、本ラウンドでは
  確定判断まで至っていない）
- 参考系列（HEAD path patch によるビルド）の実測

## §9 ユーザー判断事項（AC-3。事実／選択肢／推奨／影響範囲）

### 事実

1. `matmul`（H2D+カーネル+D2H+同期）単体は N=1024/4096 で candle fresh 全体より
   1.47〜1.59 倍高速（§7）。`kernel_wait`（純カーネル）はさらに 4.1〜4.8 倍高速
2. 既存の正式ゲート判定（`iter_total` 相当）が candle 比未達となる主因は `host_copy`
   （二重ホストコピー）＋ `checksum`（診断用全要素和）であり、`iter_total` の
   約 66〜75%（N=4096 は D2H 二峰性次第で変動）を占める（§6）
3. N=4096 の D2H は診断テスト内で顕著な二峰性（25〜27 ms vs 500〜650 ms）を示すが、
   Layer A（production 経路）の `matmul` はこの二峰性の影響を受けていないように見える
   （§5）。原因は本ラウンドでは未確定

### 選択肢

- (i) #1031 の判定境界を `iter_total`（現行。ハーネスの診断コストを含む）から `matmul`
  （production 経路の実測。H2D+カーネル+D2H+同期）へ再定義する。spec（REQ-8／
  `docs/spec/archive/04-requirements.pre-behavior.md`）の変更が必要な場合は spec
  リポジトリ側への提案が必要（`.claude/rules/out-of-scope-tracking.md`）
- (ii) `host_copy`／`checksum` をベンチハーネス側で削減する（例: checksum を全反復ではなく
  末尾反復のみで検証する・要素単位検証〈parity〉のみに統一する）。ただしイシュー #965/#970
  の縮退検出契約（全反復検証）を弱めることになるため、判定ロジックの安全性とのトレード
  オフの検討が必要
- (iii) N=4096 の D2H 二峰性の根本原因を追加調査する（#1169 と同一現象か切り分ける）
- (iv) candle 側の kernel-only 計測（`gemm-transfer-split` の cuda 拡張。#1103 の metal
  限定決定を覆すため要相談）を追加し、§7 の非対称性を解消する
- (v) 現状維持（既存ゲート判定・#1031 未達判定をそのまま確定とする）

### 推奨

即断は避け、まず (iii) の追加診断（D2H 二峰性の原因特定）を先行させることを推奨する
（(i) の判定境界再定義は #1031 の意味を変える重い決定であり、二峰性の原因が
「診断テスト固有のアーティファクト」なのか「production 経路にも潜在する」のかで
判断が変わりうるため）。(ii) はガードレール変更に準じる慎重な検討が要る
（`.claude/rules/security.md` A08・出力の安全性）。

### 影響範囲

- (i) を採用する場合: `compare_gemm_gate.py`・`docs/spec/archive/04-requirements.pre-behavior.md`
  （REQ-8）・`docs/performance-floor-decision.md`・`docs/gemm-optimization-baseline.md` の判定基準
  文言に影響
- (ii) を採用する場合: `scripts/bench/framework-compare/bench-fandhe/src/main.rs`
  （`run_gemm`／`run_gemm_reuse` 双方）・イシュー #965/#970 の契約文書に影響
- 上記いずれもユーザー承認必須（依存追加ではないが判定ロジック・許容誤差に準じる変更の
  ため。`.claude/rules/delegation-impl.md`「禁止事項」参照）

## §10 関連ドキュメント

- `docs/perf/cuda-gemm-candle-gate-remeasurement.md`（#1142。#1031 ゲート判定の確定記録。
  §4.3・§8 に本ドキュメントへの参照を追記済み）
- `docs/perf/cuda-gemm-tiled-pipeline.md`（#1137。cp.async パイプラインの GB10 実測・
  本番結線判断）
- `docs/perf/train-step-phase-breakdown.md`（#1010。同じ方法論の train 版）
- `docs/perf/cuda-large-buffer-percall-alloc-transfer-threshold.md`（#1169。N=4096 D2H
  二峰性と同一現象の可能性がある既知事象）
- `scripts/bench/framework-compare/README.md`「`gemm --mode reuse --phases`」節
- `docs/performance-targets.md` §8.5

## §11 借用ビュー readout の実装（イシュー #1337）

§9 の選択肢 (ii)「`host_copy`／`checksum` をハーネス側で削減する」のうち、
**#965/#970 の縮退検出契約（checksum 全反復計算・要素単位 parity 検証）を
一切弱めずに `host_copy`（`.to_vec()` の memcpy）のみを消す**形を
`scripts/bench/framework-compare/bench-fandhe`（`readout_var`）へ実装した
（cargo feature `host-view-readout`。既定 OFF・`fandhe_ai::VarHostView`／
`Tensor::host_slice`〈#1335・#1336〉利用・crates.io 公開版 `fandhe-ai
=0.7.0` には該当 API が未収録のため `managed-placement` と同じ path patch
分離方式）。詳細な設計・区間再定義・A/B 手順は
`scripts/bench/framework-compare/README.md`「gemm --mode reuse --phases」
節「借用ビュー readout（イシュー #1337）」小節を正とする。

`readout_var` の借用ビュー切替は checksum／parity 契約・legacy 経路との
bit 同一性を `main.rs` の単体テスト（`readout_var_matches_legacy_to_vec_
bit_exact`・`host_view_readout_keeps_tape_usable`）で自己検証済み（feature
有効・無効いずれのビルドでも green）。CUDA/Metal/CPU 3 バックエンド ×
対象形状での切替前後・candle 比の実機実測記録（本 issue の受入条件）は
以下へ記録した:

- CUDA: イシュー #1360・`docs/perf/cuda-gemm-candle-gate-remeasurement.md`
  §12（Phase 4／5 反映後の初回実測）・§13（#1337 独自実行による再現性確認・
  公正性の論点。DGX Spark GB10）
- Metal: イシュー #1337・`docs/perf/metal-gemm-candle-gate-remeasurement.md`
  §12（Apple M4 Max）
- CPU: イシュー #1337・`docs/perf/cpu-gemm-candle-gate-remeasurement.md`
  §15（DGX Spark GB10 Grace CPU・Apple M4 Max 両実機）

`#1336`（CUDA pinned host staging）は本経路に到達しない点（`Var::matmul`
の出力は `gemm` バックエンド内部の readback で既にホスト常駐 `Tensor` に
なっているため）は README 側に明記済み（誤帰属防止）。上記いずれの節でも
`#1336` には帰属しないことを確認しているが、**`#1337`（readout 単独）への
厳密な帰属は off/on 間でライブラリソース（registry ピン対 HEAD path）を
揃えて計測できた比較に限られる**。同一ソースで比較できたのは CUDA
§12（`docs/perf/cuda-gemm-candle-gate-remeasurement.md`）のみであり、
Metal §12・CPU §15 は off 腕が registry・on 腕が HEAD path という
ソース差を含む参考比較のため、readout 単独への帰属は保留のまま各節に
明記している（詳細は各節を参照）。

## §12 `fandhe-ai =0.9.0` ピンでの再計測（イシュー #1973・**2026-09-18 GB10 実測済み**）

### §12.1 位置づけ

§3〜§9 の実測は crates.io 公開版 `fandhe-ai =0.6.0` 時点（2026-09-04
計測）のものであり、その後 §11（#1337 借用ビュー readout の既定経路化・
#1438）・readback 宛先の `PretouchedFresh` 既定化（#1437）・128×64
cp.async pipeline 結線（#1344）等、reuse 経路に影響しうる変更が複数
マージされている（pinned host staging 既定化〈#1478〉は §11 のとおり
本経路に到達しないため対象外）。イシュー #1973（親 #1972）
は、framework-compare の承認ピンが `fandhe-ai =0.9.0`（2026-09-17 公開。
`.claude/rules/deps-policy.md` 参照）へ更新された現時点で §3〜§9 と同じ
2 層方法論（Layer A: `--phases` 公開 API 境界・Layer B: `crates/backend-cuda`
非公開 API 内部分解）を再実行し、candle 比の約 0.5 倍という乖離（出典:
issue #1973 本文のスコアボード参照）がどのフェーズに帰属するかを確定する
目的で起票された。

対象形状は §3 の N=1024／2048／4096 を継承する（issue #1973 は**題名**が
「N=512〜2048」、**受け入れ条件本文**が「N=1024／2048／4096」と表記が揺れて
いる。`gemm_reuse_phase_diag_tests.rs::SIZES` 定数〈`[1024, 2048, 4096]`〉・
#1182 実測範囲・受け入れ条件本文と整合する**スキャフォールド側の N=1024／
2048／4096 を正とした**。N=512 は本ラウンドでは未計測）。判定規則は
`docs/perf/logs/cuda-gemm-reuse-phase-1973/README.md` の事前登録どおり
（緩和なし）。生ログ・集計スクリプト（`aggregate.py`・`aggregate_layer_b.py`）
・`env_info.txt` は同ディレクトリ。

### §12.2 計測環境・系列

- 実機: DGX Spark GB10（driver 580.173.02・CUDA 13.0・Ubuntu 24.04.4
  aarch64・rustc/cargo 1.97.0）。計測前 load average 約 0.2〜0.6・GPU 利用率
  0%・専有環境。計測 UTC 2026-09-18T01:39:45Z〜01:44:29Z（`orchestrate.sh`
  一括実行）。転送元 main `536c56a8`
- **Layer A**: registry ピン `fandhe-ai =0.9.0`（`bench-fandhe gemm --device
  cuda --mode reuse --phases`。5 run × 各 20 warmup + 20 trial の中央値）
- **Layer B**: HEAD ツリー（`536c56a8`）の `gemm_reuse_phase_diag_select`／
  `_classic`。`git diff v0.9.0..HEAD -- crates/backend-cuda/src` は
  arg_reduce／norm_backward／log_softmax_backward の新規ファイルと
  `ops.rs`／`reduce.rs`／`error.rs`／`context_cache.rs`／`lib.rs` のみで、
  GEMM reuse 経路（`gemm.rs`・`memory.rs`・`kernels_*`）に差分はない。
  したがって #1182（§5）と異なり **Layer A と Layer B は同一の CUDA GEMM
  コード**を計測しており、`Classic` を近似比較に使う必要はなく `Select`
  同士で直接突合できる
- candle 参照（診断用・非判定）: `bench-candle gemm --device cuda --mode
  fresh` 5 run 中央値（同一セッション・同一環境）

### §12.3 Layer A 実測（`fandhe-ai =0.9.0`。5 run 中央値、単位 ms）

| N | matmul | to_tensor | host_copy | checksum | iter_total | matmul 比 | checksum 比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 1.6601（1.6432, 1.6601, 1.6847, 1.8868, 1.6321） | 0.0001 | 0.0001 | 0.5280 | 2.1882（2.1836, 2.1882, 2.2114, 2.4206, 2.1662） | 75.9% | 24.1% |
| 2048 | 6.3041（6.3478, 6.1069, 6.3304, 6.3041, 5.9233） | 0.0003 | 0.0002 | 2.1393 | 8.4470（8.4879, 8.2578, 8.4696, 8.4470, 8.0670） | 74.6% | 25.3% |
| 4096 | 30.1819（30.1071, 30.1819, 30.2909, 30.2537, 30.0538） | 0.0005 | 0.0002 | 8.6272 | 38.8332（38.7364, 38.8332, 38.8996, 38.8833, 38.6751） | 77.7% | 22.2% |

`to_tensor`／`host_copy` が ≈0 なのは §11 の借用ビュー readout が既定経路
（#1438）として効いていることの直接確認である（#1182 §3 では `host_copy`
が 1.272／4.148／18.545 ms）。要素単位検証（`parity_*`）は全 N・全 run で
`fail_count=0`。

**AC-2（挙動不変）**: `--phases` なしの `gemm --mode reuse`（`layerA-ac2.log`）
の checksum は N=1024 `-1855.597736`・N=2048 `-6016.774008`・N=4096
`-25768.747284` で phases 版と bit 単位で一致（#1182 の値とも同一）。非
phases の `median_s` は 1.908／8.070／39.080 ms で、phases 版 `iter_total`
（2.188／8.447／38.833 ms）との差 +0.28／+0.38／−0.25 ms は区間計時の
オーバーヘッドとノイズの範囲であり、両者を混同しない。

### §12.4 Layer B 実測（HEAD `536c56a8`。5 run 中央値、単位 ms。生値は `aggregate_layer_b.md`）

| N | kernel | h2d_a | h2d_b | alloc_c | launch_issue | kernel_wait | d2h | host_copy | Σ(matmul 相当) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | Select | 0.0842 | 0.0784 | 0.0002 | 0.0050 | 0.1823 | 0.0750 | 1.3231 | 0.4251 |
| 1024 | Classic | 0.0844 | 0.0791 | 0.0002 | 0.0049 | 0.3189 | 0.0753 | 1.3980 | 0.5628 |
| 2048 | Select | 0.3040 | 0.2910 | 0.0005 | 0.0078 | 1.1652 | 0.2819 | 5.2765 | 2.0504 |
| 2048 | Classic | 0.3036 | 0.2908 | 0.0005 | 0.0079 | 2.2636 | 0.2827 | 6.3346 | 3.1491 |
| 4096 | Select | 1.1618 | 1.1393 | 0.0006 | 0.0083 | 9.8940 | **二峰性**（25.66, 624.07, 618.79, 607.74, 620.13） | 20.4549 | （d2h 除く 12.204） |
| 4096 | Classic | 1.1610 | 1.1422 | 0.0006 | 0.0083 | 20.9149 | **二峰性**（625.32, 635.01, 27.15, 24.41, 24.76） | 20.0126 | （d2h 除く 23.227） |

`Σ(matmul 相当)` は `host_copy` を除く 6 区間の和（§5 と同じ定義）。N=4096
の `d2h` は run 内中央値そのものが約 25 ms／約 620 ms の二峰性を示し、
Select 5 run 中 4 run・Classic 5 run 中 2 run が高モードに落ちた。これは
**標本の偏りであって Select／Classic の差ではない**（#1182 §4 と同じ
#1169 系の挙動。診断テストが反復ごとに未タッチの新規 `Vec<f32>` を
`clone_dtoh` 宛先にする設計に起因すると考えられる）。一方 Layer A の
N=4096 `matmul` は 5 run とも 30.05〜30.29 ms（q1/q3 29.9〜30.4）で二峰性を
示さず、本番 `readback`（#1437 `PretouchedFresh` 既定）には同現象が現れて
いないことを事実として記録する。

`kernel_wait` の TFLOPS 換算（2·N³/t）と既存独立計測との突合:

| N | 変種 | kernel_wait（本ラウンド） | #1182 §4 | 換算 TFLOPS | 所見 |
| --- | --- | --- | --- | --- | --- |
| 1024 | Select | 0.1823 ms | 0.1908 ms | 11.78 | #1137（11.23 TFLOPS）と同水準 |
| 2048 | Select | 1.1652 ms | 1.3132 ms | 14.74 | #1182 比 0.887 倍 |
| 4096 | Select | 9.8940 ms | 13.6009 ms | 13.89 | #1182 比 0.727 倍 |
| 1024 | Classic | 0.3189 ms | 0.3191 ms | 6.73 | 一致 |
| 2048 | Classic | 2.2636 ms | 2.2644 ms | 7.59 | 一致 |
| 4096 | Classic | 20.9149 ms | 20.2845 ms | 6.57 | 3% 程度 |

`Classic`（固定カーネル）が #1182 と一致していることから計測系・GPU 状態は
安定しており、`Select` の N=2048／4096 の短縮はコード側の変更に帰属する
候補として記録する（候補: #1344 の 128×64 cp.async pipeline 結線。同 issue
の純カーネル時間実測 N=2048 1.12 倍・N=4096 1.35 倍と本ラウンドの 1.127／
1.375 倍が整合するが、本ラウンドは切替前後の同一セッション比較ではない
ため帰属は未検証）。
（帰属検証の計装は §13〔イシュー #2107〕。）

### §12.5 突合（Layer A `matmul` 対 Σ Layer B）

| N | Layer A `matmul` | Σ Layer B（Select・matmul 相当） | 差（未説明分） | 差 / iter_total |
| --- | --- | --- | --- | --- |
| 1024 | 1.6601 ms | 0.4251 ms | **1.235 ms** | 56.4% |
| 2048 | 6.3041 ms | 2.0504 ms | **4.254 ms** | 50.4% |
| 4096 | 30.1819 ms | 12.204 ms（d2h 除く） | **17.98 ms**（D2H 転送そのものを含む上界。1024／2048 行とは非可比） | 46.3%（上界） |

#1182 §5 では両層が ±3% で一致していたのに対し、本ラウンドは Layer A
`matmul` が Σ Layer B の 3〜4 倍（N=1024: 3.9 倍・N=2048: 3.1 倍）であり、
**約 1.2／4.3／18 ms の未説明分が本番経路の `matmul` 区間内に存在する**。
Layer A・Layer B は同一 GEMM コード（§12.2）であり、`h2d_a`／`h2d_b`／
`kernel_wait`／`launch_issue`／`alloc_c` はいずれも Layer A `matmul` に
含まれる要素で総和 0.35／2.05／12.2 ms に過ぎないため、未説明分は Layer B
が模していない **本番 readback（D2H 宛先の確保・事前タッチ・読み戻し）**
に帰属する候補が最有力である。

数値上の傍証（帰属は**未検証**）: 未説明分（1.235／4.254／17.98 ms）は
Layer B `host_copy`（未タッチの新規 `Vec<f32>` へ同サイズを memcpy する
コスト: 1.323／5.277／20.45 ms）と同オーダーで一致する。本番 `readback`
は #1437 以降、反復ごとに新規 `Vec` を確保して非ゼロ sentinel で事前
タッチ（`ReadbackDest::PretouchedFresh`。`crates/backend-cuda/src/memory.rs`）
してから `memcpy_dtoh` する設計であり、この事前タッチ 1 回分が Layer B
`host_copy` と同じ「4／16／64 MiB の未タッチページへの書き込み」に相当
する。#1182 時点（v0.6.0）では同じページタッチ費用がハーネス側 `host_copy`
（`.to_vec()`）区間で 1.272／4.148／18.545 ms として観測されており、#1438
で `host_copy` が ≈0 になった代わりに #1437 の事前タッチが `matmul` 区間
の内側へ移った、という**区間帰属の移動**として整合する。したがって
Layer A `matmul` 0.582 → 1.660 ms（N=1024）は GEMM 実行の後退ではなく、
`iter_total` は 2.402 → 2.188（N=1024）・9.514 → 8.447（N=2048）・65.088 →
38.833（N=4096）と全 N で短縮している。ただし本ラウンドは `PretouchedFresh`
と `Fresh` の切替比較を含まないため、上記帰属は #1437 の Layer B 分離計測
（`docs/perf/cuda-host-view-readout-small-shape-regression.md` §13）を
本番 `matmul` 区間で再確認する後続計測を要する（未検証）。

### §12.6 candle 参照（診断用・非判定。同一セッション 5 run 中央値）

| N | candle fresh（ms） | fandhe `iter_total` | fandhe/candle | fandhe `matmul` | matmul/candle | fandhe `kernel_wait`（Select） | kernel_wait/candle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 0.9247（0.9229, 0.9267, 0.9272, 0.9247, 0.9240） | 2.1882 | 2.366 | 1.6601 | 1.795 | 0.1823 | 0.197 |
| 2048 | 4.2145（4.1882, 4.2069, 4.2220, 4.2145, 4.3896） | 8.4470 | 2.004 | 6.3041 | 1.496 | 1.1652 | 0.276 |
| 4096 | 58.2561（57.5679, 58.2561, 58.2787, 58.2247, 58.6186） | 38.8332 | 0.667 | 30.1819 | 0.518 | 9.8940 | 0.170 |

比は fandhe/candle（1 未満で fandhe 優位）。非 phases `median_s` ベースでは
candle/fandhe = 0.485／0.522／1.49 倍であり、issue #1973 本文の「約 0.5 倍」
（N=1024／2048）を同一セッションで再現した。N=1024／2048 は **`matmul`
区間単体でも candle fresh 全体より遅い**（#1182 §7 では 1.59 倍 fandhe
優位だった向きが反転）が、§12.5 のとおり `matmul` 区間には本番 readback
の宛先事前タッチ（推定 1.2／4.3 ms）が含まれる。純カーネル時間
（`kernel_wait`）は candle fresh 全体の 0.17〜0.28 倍。candle 側は所有
`Vec`（`.to_vec2()`）読み出し・fandhe 側は借用ビュー読み出しという非対称
（§11・README）と、candle 側が別プロセス fresh・転送込みである点は #1182
§7 と同じく留意する。正式ゲート判定（`compare_gemm_gate.py`・#1031）は
本節では更新しない。

### §12.7 #1182（v0.6.0）との差分所見

1. `host_copy` 1.272／4.148／18.545 ms → ≈0（#1438 借用ビュー readout）。
   `iter_total` は全 N で短縮（2.402→2.188・9.514→8.447・65.088→38.833 ms）
2. `matmul` 0.582／3.214／38.227 → 1.660／6.304／30.182 ms。N=1024／2048 の
   増加分（+1.08／+3.09 ms）は §12.5 の未説明分と同オーダーで、readback
   宛先の事前タッチが `matmul` 区間へ移動した区間帰属の変化として整合
   （未検証）。N=4096 は #1182 側の `matmul` が d2h 二峰性の影響で回次
   ばらつきが大きく（32.7〜41.1 ms）、直接比較は保留
3. `kernel_wait`（Select）は N=2048／4096 で 0.887／0.727 倍へ短縮・Classic
   は不変（§12.4。候補 #1344・未検証）
4. Layer B の `alloc_c`（0.0002〜0.0006 ms）・`launch_issue`（0.005〜0.008
   ms）・`d2h`（N=1024／2048）・`h2d_*` は #1182 と同水準
5. N=4096 Layer B `d2h` の二峰性は残存（診断テスト側の設計に起因。本番
   Layer A には現れない。§12.4）

### §12.8 削減候補の優先順位（issue 受け入れ条件。根拠は上記の数値のみ）

| 順位 | 候補 | 根拠（N=1024／2048／4096） | 区分 |
| --- | --- | --- | --- |
| 1 | **readback（D2H 宛先の確保・事前タッチ）** | Layer A `matmul` と Σ Layer B の未説明分 1.235／4.254／17.98 ms = `iter_total` の 56.4／50.4／46.3%（N=4096 は D2H 転送そのものを含む上界。§12.5）。N=1024 でこれを除くと `iter_total` 0.95 ms ≈ candle fresh 0.92 ms | ライブラリ側（`crates/backend-cuda::memory::readback`）。帰属は未検証（§12.5） |
| 2 | **checksum（ハーネス診断コスト）** | `iter_total` の 24.1／25.3／22.2%（0.528／2.139／8.627 ms）。#965 縮退検出契約のため削減は候補 3 とは別枠・#1339（デバイス側 checksum）の GPU 実装が対応先 | ハーネス側（ライブラリ側の削減対象外。§6 と同じ結論） |
| 3 | **H2D（A／B の毎反復アップロード）** | `h2d_a+h2d_b` 0.163／0.595／2.301 ms = `iter_total` の 7.4／7.0／5.9%。reuse モードでも葉 `Var` はホスト `Tensor` のため `Var::matmul` ごとに転送される（Layer B が同型で模している事実） | ライブラリ側（デバイス常駐 `Tensor` API は §8 スコープ外のまま） |
| — | 同期（`launch_issue`＋`kernel_wait` 待ち） | `launch_issue` 0.005〜0.008 ms・`kernel_wait` は TFLOPS 換算で独立計測と一致（§12.4）。同期由来の固定費は検出されない | 候補にしない |
| — | アロケータ（`alloc_c`） | 0.0002〜0.0006 ms（プール経由）。`iter_total` の 0.03% 未満 | 候補にしない |

結論: issue 題名の 3 候補（アロケータ・同期・readback）のうち、本ラウンドの
数値で候補として残るのは **readback のみ**であり、アロケータ・同期は
削減対象から外れる。readback の未説明分は `PretouchedFresh` の事前タッチに
帰属する候補が数値上最有力だが未検証であり、後続 sub（#1972 配下）では
(a) 本番 `matmul` 区間での `ReadbackDest` 切替比較、(b) 事前タッチ済み
宛先の反復間再利用（#1336 `HostStagingCache` と同型の設計。§11 のとおり
現状は本経路に到達しない）の A/B を、事前登録規則付きで行うことを入力
として引き継ぐ。tolerance／baseline／本番コードは本イシューで変更しない。

（§12.5・本節の「未検証」の帰属検証計装は §13〔イシュー #2107〕を参照。）

## §13 readback 宛先確保の帰属検証（イシュー #2107・**計装実装済み・GB10 実測は未実施**）

### §13.1 位置づけ

§12.5 は Layer A `matmul` と Σ Layer B の未説明分（N=1024 1.235 ms・
N=2048 4.254 ms・N=4096 約 18 ms〈上界〉）を、本番 `memory::readback`
（既定 `ReadbackDest::PretouchedFresh`・#1437）の「D2H 宛先 `Vec` の新規確保
と非ゼロ sentinel による事前タッチ」へ帰属する候補としたが、Layer B の
`d2h` が `clone_dtoh` を使い本番と宛先確保方式が異なるため**未検証**だった。
本節は、その帰属を定量化する Layer B 計装と事前登録規則を記録する。
修正施策（宛先の反復間再利用・`READBACK_DEST` 既定変更等）は次イシューの
対象であり、本イシューでは本番コード・tolerance・baseline を変更しない。

### §13.2 計装

`crates/backend-cuda/src/readback_attribution_diag_tests_2107.rs`
（`#[cfg(test)]`・実機テストは全て `#[ignore]`・新規 `unsafe` なし）。

- 順序の 2 群（PR #2452 Codex P1）: 直列腕（起動直後に `kernel_wait` で同期してから
  readback を計る 5 腕）は区間内訳の補助診断で、本番 `memory::readback` の順序
  （起動後に同期せず、宛先確保・事前タッチ・D2H 発行・同期）とは異なり、CPU 側の宛先準備と
  GPU カーネル実行の重なりを再現しない。帰属判定には本番順序の 2 腕
  （`prod_order_fresh`＝本番 `readback`／`prod_order_reused`＝計測ループ外で確保・タッチ済みの
  宛先へ D2H）の readback 区間壁時計差（exposed cost）のみを使う。`prod_order_reused` は
  exposed cost を出す計測対照であり、宛先再利用の修正施策の再評価ではない（§13.5）。
- 4 腕（直列群）は `readout_regression_diag_tests_1436.rs` の `ReadoutArm` と 1:1 対応
  （`clone_dtoh_legacy_to_vec`＝`LegacyToVec`、`clone_dtoh_borrowed_keep_alive`＝
  `BorrowedKeepAlive`、`clone_dtoh_borrowed_dummy_alloc_free`＝
  `BorrowedWithDummyAllocFree`、`pretouched_fresh_split`＝`PretouchedFreshDest`）。
  補助対照 `pretouched_fresh_production`（本番 `readback` を分解せず 1 区間）を
  4 腕に数えず追加する。本番順序の 2 腕（`prod_order_fresh`・`prod_order_reused`）も
  4 腕に数えない判定用腕（計 7 腕）。
- 直列腕は Layer B と同じ前半 5 区間（`h2d_a`／`h2d_b`／`alloc_c`／
  `launch_issue`／`kernel_wait`）に腕別 readback を続ける。本番順序腕は
  `kernel_wait` を持たない前半 4 区間に readback（最後の同期でカーネル完了を待つ）を
  続け、区間が連続するため Σ(matmul 相当) が Layer A `matmul` と比べられる壁時計になる。
- readback のサブフェーズ: `pretouched_fresh_split` は `dest_alloc`
  （`Vec::with_capacity`）・`pretouch_fill`（`resize(n, SENTINEL)`）・
  `d2h_issue`（`memcpy_dtoh`）・`d2h_sync`。`clone_dtoh` 系は内部確保と発行を
  分離できない（未初期化 `Vec` に `unsafe` が要る）ため `clone_dtoh`・`d2h_sync`。
  `with_capacity`＋`resize` は本番 `vec![SENTINEL; n]` と同じく `alloc_zeroed`
  を経由せず全要素を書き込む。分解和と補助腕の `readback_total` の一致は直列腕同士の
  整合として記録する（RULE.txt の直列分解の整合〈record_only・判定に使わない〉）。
- 腕単位のテスト（`readback_attribution_2107_n{1024,2048,4096}_{arm}` の 21
  本）を新規プロセスで起動し、JSONL（`DIAG_JSON`。μs・median/q1/q3/min/max・
  checksum の bit 表現）を出力する。腕間の大小関係へは `assert!` しない。
- 実測基盤: `docs/perf/logs/cuda-gemm-readback-attribution-2107/`
  （`RULE.txt`・`orchestrate.sh`・`aggregate.py`・`check_layer_a_path_identity.py`・
  `README.md`）。

### §13.3 事前登録規則（要約。正は `RULE.txt`、実測前に固定・事後緩和なし）

- 5 run（プロセス独立・腕順は run ごとに巡回）・単位 μs・run ごとの中央値の
  5 run 間中央値と min-max。同一セッションで Layer A（`fandhe-ai =0.9.0`）も 5 run。
- checksum は (N, 腕) 内・N 内の全腕・Layer A 既知値で一致（fail-closed）。
- 帰属は本番順序の 2 腕のみで定義する（直列区間の和は使わない）。
  `exposed_alloc_fill = prod_order_fresh.readback_total − (prod_order_reused.d2h_issue +
  d2h_sync)`、`residual = LayerA.matmul − Σ_matmul_equiv(prod_order_reused)`、
  `alloc_fill_share = exposed_alloc_fill / residual`。`≥ 0.80` 支持・`< 0.50` 棄却・
  その間は未確定・`residual ≤ 0` は非再現。閾値・checksum 規則・専有ゲートは不変
  （実機計測前に被演算子のみを再定義。RULE.txt「改訂 2026-09-30」）。Layer A の `matmul`
  区間は `a.matmul(&b)`（H2D・カーネル・D2H・同期を内包。`bench-fandhe` の
  `gemm --mode reuse --phases`）で、Σ_matmul_equiv はそれに対応する Layer B の区間和。
- 判定が示す範囲: 本番順序で表に出た宛先確保・事前タッチ費用が residual に占める割合のみ。
  重なりに隠れた費用・Layer B が再現しない Layer A 側の固定費は検出対象外。記録のみの
  補助指標: 校正（`LayerA.matmul − Σ_matmul_equiv(prod_order_fresh)`）・重なり（直列
  production の Σ − `prod_order_fresh` の Σ）・直列腕の `dest_alloc + pretouch_fill`・
  旧 residual（§12.5 基準）。
- 同一コード確認は**ファイル単位の diff ではなく項目単位**
  （`check_layer_a_path_identity.py`。`orchestrate.sh` が呼び出し `env_info.txt` の
  `layerA_same_code`・`path_item:` 行へ記録）。Layer A（0.9.0）と Layer B（HEAD）で、
  Layer A が通る計測経路の項目（`gemm.rs` の検証・tile 選択〈有効化フラグ・しきい値・
  選択関数〉・起動選択・`run_f32_kernel`、`kernels.rs` の `TILED_F32`、
  `kernels_tiled_pipeline*.rs` の 64x64／128x64 カーネルソース生成一式、`memory.rs` の
  `readback` 系と `READBACK_DEST`）と、生成・起動経路（`CudaGemm::new`・
  `compile_tiled_pipeline*`・`launch_tiled_f32`・Layer B が実際に呼ぶ
  `launch_tiled_f32_pooled`・`module_cache.rs::load_function_cached`）を比較する。
  比較はコメント行と診断 feature ゲート項目〈本番既定ビルド外〉を除いた正規化テキスト。
  `memory.rs`／`gemm.rs`／`kernels*.rs` の**ファイル全体の差分は判定に用いない**
  （#2299 の feature gate・ドキュメント・診断専用機能追加で恒常的に差分が出るため。
  上記項目以外の差分は無効化要因にならない）。
  - 計測経路項目の差分 → `no`。抽出不能 → `unknown`。
  - 生成・起動経路項目の差分 → `unknown`（人手確認要）。ただし人手レビューで本番経路
    等価と確認済みの差分（`new`・`compile_tiled_pipeline*`）は、base／head 双方の
    正規化テキストの sha256 が `REVIEWED_EQUIVALENT` の記録と一致する場合に限り
    reviewed-equivalent として `yes` 判定へ反映し、文面が変われば `unknown` へ戻る。
  - `yes` 以外は帰属判定を「無効（参考扱い）」とする。
- GB10 の専有ゲート（load1 < 1.0・GPU 0%）を全 5 run で通過した系列以外
  （未通過・`load_gate_status.txt` の欠落や run 記録の不足・不明値・x86 smoke の
  `record_only`）は、各 N の判定にも明示して参考扱いとする（fail-closed）。

### §13.4 状態

| 項目 | 状態 |
| --- | --- |
| 計装・事前登録規則・オーケストレータ・集計器（`--self-test` 済み） | 実装済み |
| GB10 での 5 run 実測・帰属判定 | **実施済み（イシュー #3186 の一環。2026-10-20）**。計測コミットは `622594f15`（#2452 のマージコミット。`layerA_same_code: yes`）。生ログと `aggregate.md` は `docs/perf/logs/cuda-gemm-readback-attribution-2107/gb10/`。専有ゲートは 5 run とも pass |

判定（`aggregate.py` の出力。alloc_fill_share = exposed_alloc_fill / residual）:

| N | exposed_alloc_fill (us) | residual (us) | alloc_fill_share | 判定 |
| --- | --- | --- | --- | --- |
| 1024 | 1191.2 | 1116.4 | 1.067 | 宛先確保・事前タッチへの帰属を支持 |
| 2048 | 3836.1 | 4173.4 | 0.919 | 同上 |
| 4096 | 15322.9 | 15630.7 | 0.980 | 同上 |

計測コミットの選択: #2108 の RULE が例に挙げる `8bba6b57` は `check_layer_a_path_identity.py v0.9.0 8bba6b57` が
`gemm.rs::run_f32_kernel` と `memory.rs::readback_with` を DIFFERS にして `layerA_same_code: no`（帰属判定は
参考扱い）になることを実測前に確認した。その直接の親 `622594f15` は `yes`（生成・起動経路の 3 項目は
reviewed-equivalent）で、#2108 の導入コミット `392771151` より前にあり RULE の順序制約も満たす。
RULE の「例」は例示であり、この選択は事後緩和に当たらない。

### §13.5 スコープ外

- 結果に基づく修正施策（事前タッチ済み宛先の再利用・`READBACK_DEST` 既定変更）
- managed memory（ゼロコピー）経路の比較・`PretouchedReusedDest` の再評価
  （`prod_order_reused` 腕は exposed cost 算出の計測対照に限り、採否・性能評価は対象外）
- N=4096 Layer B `d2h` 二峰性の原因究明・M4 Max（Metal）側の対応計測

後続 #2108（readback 宛先の pinned staging 再利用 opt-in と A/B 基盤）は `docs/perf/cuda-gemm-readback-reuse-2108.md` を参照。

## §14 reuse と fresh の差の原因特定（イシュー #3186）

### §14.1 位置づけ

0.11.0 の GB10 再計測（`docs/perf/logs/framework-compare-0.11.0-remeasure/gb10/`）では、gemm CUDA の reuse が
N=512/1024/2048 で fresh の約 2.2〜2.4 倍遅く、N=4096 ではほぼ同じになる。本節はその原因を診断だけで切り分ける
（是正は #3225。本番コード・`READBACK_DEST` 既定 `PretouchedFresh`・tolerance・baseline は不変）。
判定規則は `docs/perf/logs/cuda-gemm-reuse-fresh-gap-3186/RULE.txt`（実測前に固定）が正。

仮説: reuse 窓は結果ノード（readout のホスト `Vec`）を tape に溜め続けるため free が起きず、毎回まだタッチしていない
新規ページへ事前タッチと D2H を行う。fresh 窓は毎反復で宛先を解放するため glibc の動的 mmap 閾値が上がり
（上限 32 MiB）、N=2048 まではタッチ済みの brk ヒープを再利用できる。N=4096（64 MiB）は上限を超えるため
どちらの窓でも常に mmap になる。

### §14.2 計装

`crates/backend-cuda/src/fresh_reuse_window_diag_tests_3186.rs`（`#[ignore]`・新規 `unsafe` なし・依存追加なし）。
窓パターン（`drop`＝宛先を毎反復解放／`keep`＝溜める）× 宛先方式（`pretouched`／`untouched`／`reused`／`pinned`）の
9 腕を本番順序で計測し、`/proc/self/stat` の minflt/majflt と THP 設定を併記する。5 run・腕ごとに独立プロセス・
run ごとに腕順を巡回・warmup 20 + 計測 20。同一セッションで Layer A（bench-fandhe `gemm --mode fresh`／`reuse`。
HEAD の `crates/facade` を path patch で差し込む）も計測した。計測ツリーは `.rev-stamp` で同定済み
（`docs/perf/logs/cuda-gemm-reuse-fresh-gap-3186/rev-stamp-verification-3186.md`）。

### §14.3 結果

生ログ・`aggregate.md`: `docs/perf/logs/cuda-gemm-reuse-fresh-gap-3186/gb10/`。専有ゲート 5 run とも pass、
checksum は全系列で完全一致（既知値とも一致）。

**判定 W（窓の構成＝tape 蓄積の寄与。5 run 中央値、単位 us）**

| N | Layer A fresh | Layer A reuse | gap_A | gap_retention | retention_share | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 512（record_only） | 259.0 | 537.0 | 278.0 | 292.7 | 1.053 | 支持 |
| 1024 | 958.0 | 2171.8 | 1213.8 | 1295.8 | 1.067 | 支持 |
| 2048 | 4195.2 | 8168.4 | 3973.1 | 3909.8 | 0.984 | 支持 |
| 4096 | 38706.5 | 38521.2 | -185.4 | 1213.4 | - | 非再現（reuse−fresh が 0 以下。判定しない） |

機構の裏付け（minflt。計測 20 試行の合計・run 間中央値。付記）: `drop_pretouched` は N=512〜2048 で 1（ヒープ再利用）、
`keep_pretouched` は N=1024 で 20501（= 20 試行 × 1025 ページ）、N=2048 で 81941。N=4096 は `drop`・`keep` とも
327701（= 20 × 16384。毎回 mmap の新規ページ）で、両窓が並ぶ理由と整合する。

**判定 F（N=4096 fresh の未説明分）**: Layer A fresh 38706.5 us − Σ Layer B（`drop_reused`）13462.0 us −
host checksum 8757.7 us = residual 16486.8 us。page_cost = `drop_pretouched` 26914.8 us − `drop_reused` の D2H 11175.5 us
= 15739.4 us（各腕の run 間中央値の差）。share_F = 0.955 で **帰属できた**（事前登録の閾値 0.80 以上）。記録のみ: `drop_reused` の D2H 区間は
11175.5 us で、RULE が置いた帯域下限の推定（約 1100 us）の約 10 倍だった。推定値の方が誤っていた可能性が高く、
帯域の下限は未確定（本イシューの判定には使わない）。

**二峰性の条件（N=4096）**: 高モード（閾値 55877 us）は `drop_untouched` だけに出た（run1〜5 で 2/2/4/5/0 試行。
値は約 0.5〜0.6 s）。`keep_untouched`・`drop_pretouched_split`・`keep_pretouched_split`・`drop_reused` は全 run で 0 件。
RULE の文言どおり判定は「未タッチ宛先が条件」。ただし `keep_untouched` も未タッチ宛先なのに 0 件だったため、
未タッチは必要条件であっても十分条件とは言えない。それ以上の原因は本イシューでは追わない（record_only）。

**前提の判定（#2108）**: #2107 の判定が全 N で「支持」だったため、#2108 の A/B を実施した（HEAD、`AB_ROUNDS=5`、
専有ゲート exclusive 通過）。結果は REJECT（`docs/perf/cuda-gemm-readback-reuse-2108.md` §5）。pinned-reuse は
N=1024/2048/4096 で 1.10/1.13/1.10 倍に後退した。

### §14.4 reuse と fresh の差の分類

| 要因 | 窓の構成／実装差 | ライブラリ側で是正可能か | 推定寄与（実測） | 是正先 |
| --- | --- | --- | --- | --- |
| (a) tape 蓄積による未タッチ宛先 | 窓の構成（reuse は結果ノードを溜め続け free しない） | 新規 `unsafe` なしでは宛先を返却して再利用できない（Tensor の `Arc<Storage{Vec<T>}>` に drop フックがない）。真の再利用／ゼロコピーはストレージ抽象の変更と新規 `unsafe` が要り所有者承認事項 | N=512/1024/2048 の reuse−fresh のほぼ全量（retention_share 1.05/1.07/0.98）。N=4096 は差なし | #3225 |
| (b) 反復ごとの H2D | reuse・fresh 共通 | reuse−fresh には寄与しない。相手（candle は A/B をデバイス常駐）との差に寄与する。デバイス常駐 Tensor API は既存 §8 のスコープ外 | 本イシューでは未測定（Layer B の h2d_a+h2d_b は N=1024 で約 160 us） | スコープ外 |
| (c) readout 方式（借用ビュー vs `to_vec2`） | ハーネス側の窓の構成 | ハーネス側（本イシューは判定対象にしない） | 判定 W の対象外 | ハーネス |
| (d) カーネル・同期の実装差 | §12.4 で候補外 | 対象外 | gap_retention が gap_A とほぼ一致する（N=1024 は gap_retention が 82 us 上回る）ため、(a) 以外の残余は検出されない | なし |

### §14.5 #3225 への入力

- 差は「宛先ページの新規性」で決まる。`drop`（再利用）の 1 回あたり readback は N=1024 で 248 us、`keep` は 1544 us。
  事前タッチ済みの宛先を確保する経路（glibc の mmap 閾値の挙動に依存しない方法）が取れれば、reuse の readback は
  fresh 並み（N=1024 で約 1.3 ms、N=2048 で約 3.9 ms の短縮余地）になる。
- pinned staging 再利用（#2108 の opt-in）は copy-out 1 回が足されて全 N で後退した（REJECT）。copy-out が残る限り
  床は「pinned D2H + memcpy」になる。残る候補はゼロコピー（読み取り専用ビューを呼び出し側へ貸す）で、
  新規 `unsafe` とストレージ抽象の変更を伴うため所有者承認が前提。
- N=4096 は fresh でも readback の事前タッチが約 15 ms（share_F 0.955）残る。64 MiB は glibc の動的閾値上限を
  超えるため、ヒープ再利用では解消せず、確保方式（再利用可能なバッファ）の議論が要る。

### §14.6 スコープ外・限界

- 本節は診断のみ。本番コード・既定値・tolerance・baseline は変更していない（`git diff origin/main -- crates/backend-cuda/src/memory.rs crates/backend-cuda/src/readback_policy.rs` は空）。
- N=512 は record_only（既知 checksum なし・#2107 の対象外）。
- 判定が示すのは宛先の保持の有無で readback 区間に出る差だけで、H2D・readout 方式・カーネル／同期の差は検出対象外。
- 常駐サービスの停止・THP などシステム設定の変更はしていない（THP は `madvise`）。

## §15 #3225 の是正（背景事前タッチ宛先プール）

イシュー #3225。§14.5 の入力（事前タッチ済み宛先を glibc の mmap 閾値に依存せず確保する経路）を、
`readback() -> Vec<T>` の形を変えず新規 `unsafe` なしで実現する opt-in 機構として実装した。

### §15.1 機構（#3225 では既定 OFF・#3227 で既定化）

- `memory::ReadbackDest::PrefetchedPretouched`。env `FANDHE_AI_CUDA_READBACK_DEST=pretouched-prefetch` でのみ
  明示選択もできる（`readback_policy.rs` の完全一致 allowlist）。#3225 時点では env のみで選ばれ既定は
  `PretouchedFresh` だったが、#3227 以降の `READBACK_DEST` 既定は `PrefetchedPretouched`（§15.4。`pretouched` で従来方式へ戻せる）。
- `crates/backend-cuda/src/readback_prefetch.rs`: 同じ要素数の readback が 2 回目に来た後、D2H の同期が終わってから
  専用 worker スレッド 1 本が次回ぶんの `Vec<f32>` を sentinel で確保・事前タッチする。次の readback はそれを取り出す。
  Pending は最大 20 ms 待ち、期限切れ・poison・worker 不在・OOM はインライン確保へ倒す。worker は CUDA に触れない。
- 保持上限: 1 バッファ 1 MiB 以上 128 MiB 以下・合計 256 MiB・8 エントリ。f32 のみ。
- 解放: `memory::release_readback_prefetch()`（REQ-14。#3227 で `release_cached_device_memory` から呼ぶよう結線）。診断: `readback_prefetch_stats_diag`（`internal-diagnostics`）。
- 数値契約: D2H が全要素を上書きするため `PretouchedFresh` と bit 同一。tolerance・REQ-2 判定は不変。

### §15.2 検証状況

- 単体テスト（GPU 不要）: env allowlist・閾値・repeat_trigger・cap・エントリ上限・poison 回復・解放・OOM・待ち期限切れ。
- A/B ハーネス: `run_ab_readback_prefetch_cuda.sh`。判定規則は `logs/cuda-readback-reuse-fix-3225/RULE.txt`
  （reuse N=512〜4096 と fresh N=4096 は ratio <= 0.95、fresh N=512〜2048 は <= 1.03、checksum 完全一致）。
- **GB10 実測（2026-10-23・イシュー #3225）: 判定 ADOPT**（規則 `RULE.txt` を逐語適用）。
  - 機体・版: DGX Spark GB10（sm_121）・driver 580.173.02・CUDA 13.0・rustc 1.97.0。計測 sha `73768af83c0f45b482f1a209d4539a4f06b8e0bc`・
    ラベル `head-73768af-3225`・`fandhe-ai 0.11.0` を HEAD の `crates/facade` で path patch。before = env 未設定（`PretouchedFresh`）・after = `FANDHE_AI_CUDA_READBACK_DEST=pretouched-prefetch`。
    同一バイナリ（`bin_sha256` `4d5ea174…`）・5 回交互・専有ゲート exclusive 成立（load1<1.0 かつ GPU util 0% を 3 連続）。
  - 全 10 セル（5 回中央値。run 内比は run1〜5 の after/before）:

| size/mode | before | after | after/before | run 内比（5 回） | checksum |
|---|---|---|---|---|---|
| 512/reuse | 564.9 us | 265.6 us | 0.4703 | 1.174 0.459 0.449 0.475 0.876 | 完全一致 |
| 1024/reuse | 2.397 ms | 976.7 us | 0.4075 | 0.405 0.403 0.399 0.451 0.421 | 完全一致 |
| 2048/reuse | 8.631 ms | 4.230 ms | 0.4901 | 0.491 0.484 0.493 0.486 0.487 | 完全一致 |
| 4096/reuse | 38.759 ms | 22.797 ms | 0.5882 | 0.587 0.587 0.586 0.591 0.589 | 完全一致 |
| 4096/fresh | 39.754 ms | 22.432 ms | 0.5643 | 0.566 0.558 0.564 0.566 0.572 | 完全一致 |
| 512/fresh（ガード） | 265.0 us | 258.7 us | 0.9761 | 0.968 0.998 0.976 0.976 0.996 | 完全一致 |
| 1024/fresh（ガード） | 956.7 us | 966.8 us | 1.0106 | 1.011 0.998 1.013 1.015 1.015 | 完全一致 |
| 2048/fresh（ガード） | 4.196 ms | 4.201 ms | 1.0012 | 0.996 1.007 1.005 1.000 1.001 | 完全一致 |
| 256/reuse（record_only） | 92.1 us | 91.9 us | 0.9978 | 0.994 1.006 0.995 0.999 1.006 | 完全一致 |
| 256/fresh（record_only） | 88.0 us | 88.4 us | 1.0054 | 1.015 1.010 1.009 1.001 0.985 | 完全一致 |

  - 判定: 主判定 5 セルは ratio 0.41〜0.59（全て <= 0.95）、ガード 3 セルは最大 1.0106（全て <= 1.03）、`checksum_gate: OK` → ADOPT。
  - **後退セル（ratio > 1.00。判定に関係なく全て併記）**: 1024/fresh 1.0106・256/fresh 1.0054（record_only）・2048/fresh 1.0012。いずれもガード閾値 1.03 内（中立の範囲）。
    run 内では 512/reuse の run1 が 1.174（after 側 run1 の最大 663 us の外れ値。run5 も 0.876 でばらつく）で、中央値は 0.4703。
  - 事前表明した期待値との対比: reuse N=512〜2048 は「fresh 並みに近づく」と表明し、実測は fresh と同水準（512: 265.6 vs 265.0 us・1024: 976.7 vs 956.7 us・2048: 4.230 vs 4.196 ms）。
    N=4096 は「約 15 ms の事前タッチが隠れる」と表明し、実測は reuse で 16.0 ms・fresh で 17.3 ms 短縮（約 15 ms 見込みを上回る）。
    fresh N<=2048 は「中立の見込み・後退しうる」と表明し、実測は 0.976〜1.011（微小な後退が出たが閾値内）。
  - bit 一致: `readback_prefetch_bit_match_3225.rs`（`#[ignore]`）が GB10 で pass（`PrefetchedPretouched` と `PretouchedFresh`・元データの全要素を `to_bits()` で比較。
    numel 0/1/37/4099 は従来経路、262144〜16777216 はプール命中 3 回・解放バイト一致・最後に `cached_bytes == 0`）。framework-compare の checksum は 6 桁に丸めた和のため bit 同一の証拠ではなく、
    bit 一致の根拠は本テストの pass とする。`crates/backend-cuda/src` は origin/main から無変更（本番コード・新規 `unsafe` なし）。
  - 突合: `.rev-stamp` 一致・tracked ツリー指紋（2453 ファイル）がノードと `git archive` 展開で一致（`logs/cuda-readback-reuse-fix-3225/rev-stamp-verification-3225.md`）。
  - 補足: 実行ログ冒頭に pgrep の「他の bench プロセスの可能性」警告が出たが専有ゲートは成立。
  - 後の扱い: 既定値 `READBACK_DEST` の反転は #3227 の方針に従う別 PR（本 PR では `PretouchedFresh` のまま）。収録物は `logs/cuda-readback-reuse-fix-3225/`。

### §15.3 範囲外

- ゼロコピー readback・`Tensor` ストレージの drop フック・`mallopt`／`madvise`／`MAP_POPULATE`／THP ヒント・整列確保
  （新規 `unsafe` か libc 用途の拡張が要り所有者承認事項）。
- 既定の反転（ADOPT の場合）は #3227。f32 以外の型・Metal・MLP の `mem.download` の借用ビュー化。

### §15.4 既定の反転（#3227）

- 反転: `crates/backend-cuda/src/memory.rs` の `READBACK_DEST` を `PretouchedFresh` から `PrefetchedPretouched` へ。根拠は §15.2 の ADOPT（凍結 RULE の逐語適用。主判定 5 セル ratio 0.41〜0.59・ガード最大 1.0106・checksum 完全一致）。§15.3 の「既定の反転は #3227」はここで実施した。
- opt-out: env `FANDHE_AI_CUDA_READBACK_DEST=pretouched`（完全一致 allowlist・OnceLock は不変）。
- 到達範囲: A/B は gemm cuda 10 セルだが、既定化で facade から届く 1 MiB 以上 128 MiB 以下の f32 readback 全般に効く。数値は D2H が全要素を上書きするため bit 同一。f32 以外・1 MiB 未満・プール miss は従来処理。
- REQ-14: 既定経路で最大 256 MiB（8 エントリ）の通常ホストメモリと worker 1 本を保持しうる。`release_readback_prefetch()` は `release_cached_device_memory`（facade の `release_cached_memory(Device::Cuda)` の経路）の `allocator.release_cached()` 成功直後から呼ぶよう内部結線した（公開 API の追加なし。レビュー指摘対応）。実機での解放バイト数確認は未検証。
- 検証状況: CI で動く単体テスト（ドリフトガード `default_dest_is_prefetched_pretouched` を含む）に加え、**第 3 回（#3227・2026-10-24）で GB10 実機を確認した**。記録は `docs/perf/logs/cuda-readback-default-confirm-3227/`（`RULE.txt` は計測前に固定・確認計測であり判定は出さない）。実測 HEAD は `405e08358`（`crates/*/src` は origin/main と同一）。
  - 既定経路: env 未設定で本番の `CudaMemory::download` が 1 MiB 以上の numel（262144〜16777216）でプール命中（hits_delta 3／5 回）、1 MiB 未満（37・4099）は命中 0。`FANDHE_AI_CUDA_READBACK_DEST=pretouched` では全 numel で命中 0。出力は全要素 bit 一致。保持量の最大は 89128960 B（上限 256 MiB の内）で、`release_cached_device_memory()` の後は `cached_bytes == 0`（上の「実機での解放バイト数確認は未検証」を解消）。
  - 確認計測（record_only・5 round・14 セル。before = `pretouched`・after = 新既定・ratio = after/before）: gemm reuse N=512〜4096 は 0.4283〜0.5842、gemm fresh N=4096 は 0.5644、train・infer は 0.9918〜1.0052（checksum は全 run・両腕で完全一致）。**後退セル（ratio > 1.00）**: gemm fresh N=1024（1.0059）・N=2048（1.0040）・gemm reuse N=256（1.0052）・train fresh（1.0036）・infer fresh（1.0052）。いずれも 1.01 未満で run 内比は 1 を挟んで揺れる（train・infer の fresh は 0.95〜1.02）。N=256 はプール対象外で経路が同一。全表は同ディレクトリの `README.md`。
  - 条件の注記: 専有ゲートは record_only で、load1 は計測開始時 9.64・計測中 2.77〜9.15（直前の並列ビルドの余韻）。静かな系列ではないため絶対値は他の記録と直接比べない。事前表明（train・infer は中立 0.98〜1.02）の範囲に入った。初回の比較ステップは混在 JSONL を扱えず判定不能を出したため、同じ生 JSONL に集計ツール（`summarize_readback_confirm.py`）を適用した（再計測なし）。
  - `#[ignore]` 全件（env 未設定・PR head。FAIL は単独再実行・`pretouched` 指定・反転前 `c00d27a11` の 3 段で切り分け）: backend-cuda 465 pass／13 FAIL、cpu・autodiff・tensor-core・facade 335 pass／5 FAIL、setmaxnreg 4 件・env 契約の個別実行 3 件は pass。FAIL 18 件の分類は **反転が原因 0**・既存の不具合 8（反転前でも同一に FAIL する Tensor Core 経路の厳密判定。非後退版は pass）・並走による一過性 3（単独で pass）・環境要因 7（プローブ ID 等の env 契約・`docs/spec` が bundle に無い）。テスト名は同ディレクトリの `README.md`。
  - 受け入れ基準: 反転は #3225 の ADOPT に紐づく 1 件のみで、第 3 回で新しい反転は 0 件（`loss-attribution-matrix.md` §10.8.3）。反転が原因の FAIL は無い。
- 不変: tolerance・parity baseline・FMA 契約・`PREFETCH_LIMITS`・RULE.txt は変更していない。
