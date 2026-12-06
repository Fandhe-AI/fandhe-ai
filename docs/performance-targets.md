# 性能目標（対 PyTorch 性能下限）

TASK-8.4（REQ-8・M5・イシュー #159）の成果物。REQ-8 が要求する「バックエンド別・対 PyTorch
性能下限」を、v2 段階的下限（初期リリース／最適化後）としてバックエンド横断で一覧化する。

## 1. 位置づけ・承認の扱い

`docs/spec/05-tasks.md` の TASK-8.4 は担当欄を「人間」と定めている。先例 #158
（`docs/perf/performance-floor-decision.md` §1）と同じく、本ドキュメントは**判断案（既存確定値の
転記・集約）**であり、記載内容は本イシュー #159 の PR レビュー・マージ（人間承認）をもって
成立する。

本ドキュメントは**閾値・許容誤差を一切変更しない**。`crates/bench-harness/src/threshold.rs::floor_spec`
の定数・`docs/spec/archive/04-requirements.pre-behavior.md` REQ-8
表・バックエンド間数値一致テストの許容誤差は
すべて据え置きで、`docs/perf/performance-floor-decision.md` §3（#158 確定記録）＋ §8（#386。
Metal f16 初期リリース下限の確定）＋ §9（#393。CUDA f32/f16 最適化後下限の確定）＋ §10（#577。
GEMM 性能改善ツリー Phase F による Optimized 段 5 行の再確定）で確定した値をそのまま転記する
（新しい判断・数値変更は行わない）。

## 2. v2 段階的下限表（正）

`docs/perf/performance-floor-decision.md` §3・§8（#386）・§9（#393）・§10（#577）・
`crates/bench-harness/src/threshold.rs::floor_spec` と同一値。

| バックエンド・精度（比較対象・実機） | 実測比率の最小値（2048/4096、出典） | 初期リリース下限 | 最適化後下限 | 状態 |
|---|---|---|---|---|
| CPU 対 PyTorch CPU（Apple M4 Max、PyTorch 2.13.0 macOS arm64） | 初期リリース: 5.3%（`03-poc/poc-v2-1-tensor-cpu-gemm/README.md`「計測結果」節）／最適化後: 24.7%（size=2048、`docs/perf/cpu-gemm-optimized-remeasurement.md`。#574・PR #713） | **5%** | **20%** | 確定（最適化後は #577・§10 で既存確定値 20% と一致を再確認。値は変更なし） |
| CUDA f32 対 PyTorch CUDA（DGX Spark GB10、PyTorch 2.13.0+cu130） | 初期リリース: 25.64〜25.69%（`docs/perf/cuda-floor-remeasurement.md`「実測結果（#390 実機実測）」節、size=4096 が最小）／最適化後: 51.96%（size=4096・Rust/PyTorch とも 5 run 中央値、`docs/perf/cuda-optimized-remeasurement.md`。#571・PR #725） | **10%** | **50%** | 初期リリース: 確定／最適化後: **確定**（#577・§10。25%→50% へ引き上げ。限定条件: §9 由来の限定条件 1〜3〈候補経路 `wmma_tf32` は #389 §5.3 の parity 恒常 fail 対象と一致・#186 解決後の再確認を継続〉に加え、限定条件 4〈根拠実測が `wmma_tf32_staged` 経路〉は #726・2026-08-19 の実機ベースライン確立で**解消済み**〈`cuda-parity-baseline.md` §3・staged 行の非後退 pass 確認済み〉） |
| CUDA f16 対 PyTorch f16（同上） | 初期リリース: 12.97%（同上、size=2048 が最小）／最適化後: 37.47%（size=4096・Rust/PyTorch とも 5 run 中央値、同上） | **下限を設定しない**（脚注参照） | **35%** | 初期リリース: 未設定（構造的に指標無意味）／最適化後: **確定**（#577・§10。10%→35% へ引き上げ。限定条件: §9 由来の限定条件 1〜3〈候補経路 `mma_f16` は #389 §5.3 の parity 恒常 fail 対象と一致・#186 解決後の再確認を継続〉。丸め刻み境界近傍のため 5 run 計測で確認済み。`mma_f16` は非後退確認済み） |
| Metal f32 対 PyTorch MPS（Apple M4 Max、PyTorch 2.13.0） | 初期リリース: 23.2%（`03-poc/poc-v2-4-metal-gemm/README.md`「PyTorch MPS 比」表、size=4096）／最適化後: 13.01%（size=4096、`docs/perf/metal-floor-remeasurement.md`。#572・PR #725） | **20%** | **10%** | 確定（最適化後は #577・§10。旧 30% は §4 準拠前の非互換な旧計測系列由来のため、現行 prepared 計測系列〈`dispatch_tiled_prepared`〉で 30%→10% へ再確定。限定条件なし） |
| Metal f16 対 PyTorch MPS f16（同上） | 初期リリース: 18.6%（`docs/perf/metal-f16-vs-mps-f16.md`「実測結果」節、size=4096。#383）／最適化後: 18.78%（size=4096、`docs/perf/metal-floor-remeasurement.md`。同上） | **15%** | **15%**（新設） | 初期リリース: 確定（#386・実機実測に基づく。数値一致 #380 全 PASS・限定条件なし）／最適化後: **確定**（#577・§10 で新設。数値一致〈`cpu_metal_f16_parity.rs` 6 件〉全 PASS・限定条件なし） |
| Transformer 複合ワークロード（attention/softmax/LayerNorm を含む複合演算） | 非実機参考値 約 6.1%（QEMU 仮想 CPU） | **下限を設定しない** | **下限を設定しない** | 未実測（`docs/perf/transformer-workload-measurement.md`・#155。QEMU 参考値は naive 経路混入・非実機の 2 重下振れ要因を含むため根拠に使わない） |

上記各行の対象カーネル関数名・計測境界・Metal 2 系列の対応関係・CPU 基準実機の突合は
`docs/perf/gemm-optimization-baseline.md`（#481）を参照（#481 自体は本表の数値・下限・状態列を
変更していない。最適化後下限・状態列のその後の更改は #577・§10 による）。

- **CUDA f16 初期リリースの扱い（脚注）**: 実測比率 1.9%（`03-poc/poc-v2-3-cuda-gemm/README.md`）
  は tensor core 未使用のスカラー実装同士の比較であり、下限値として意味を持たない。
  tensor core（WMMA/mma）実装完了後、下記 §3 の丸め規則を適用して初期リリース下限を確定する。
  それまでは実測値 1.9% を制約事項として記録するに留める（REQ-8 脚注）。
- 「確定」は暫定値ではないことを示す。多くは `docs/perf/performance-floor-decision.md`（#158）で
  実機実測なしのまま据え置き確定した値だが、Metal f16 初期リリースは実機実測（#383）に基づき
  #386（§8）で、CUDA f32/f16 最適化後は実機実測（#390）に基づき #393（§9）で確定した後、
  GEMM 性能改善ツリー（#479）Phase F の再計測に基づき #577（§10）で GEMM 5 行の最適化後下限を
  再確定した（CPU f32 は既存値と一致を再確認、CUDA f32/f16 は引き上げ、Metal f32 は引き下げ、
  Metal f16 は新設）。「暫定」は tensor core 実装完了後の実機再実測で再確定する値（本表には
  現存しない）。「未設定」は実機実測が未実施、または実測はあるが下限を設定しない判断のため
  下限自体を設定していない状態（GEMM 5 行には現時点で該当行はない。Transformer 複合ワークロード
  行は実機実測自体が未実施のため状態列では「未実測」と区別する。§6 参照）。CUDA f32/f16 最適化後の「確定」
  には限定条件が付く（候補算出経路が数値一致 parity 恒常 fail 対象と一致・#186 解決後の再確認を
  要する、に加え CUDA f32 は根拠実測の staged 経路 parity ベースライン未確定。§6 参照）。

## 3. 丸め規則

実測比率（対 PyTorch、パーセント値）から下限を導出する規則は次の通り
（`docs/spec/archive/04-requirements.pre-behavior.md` REQ-8）。

- 実測比率が 10% 以上の場合は **5% 刻み**で切り下げる
- 実測比率が 10% 未満の場合は **1% 刻み**で切り下げる（10% 未満の領域は 5% 刻みが粗すぎるため）
- 境界（10% ちょうど）は 10% 以上側（5% 刻み）を適用する
- 条件付き追加ステップは廃止済み（v1 の「境界近傍でさらに 1 段安全側へ」は非単調〈実測比率
  16.9% → 15% だが 17.0% → 15% からさらに 1 段下げて 10% となる逆転〉であったため v2 で解消。
  実測比率に対し非減少であることが保証される規則に統一した）
- 個別のバックエンド・精度ごとに異なる丸め規則を設けない。将来のバックエンド・精度追加時も
  同一規則を適用する

実装は `bench_harness::floor_lower_bound`（`crates/bench-harness/src/rounding.rs`）に一本化済み
（#158 §6。旧 `crates/backend-cuda/examples/cuda_floor_bench.rs` のインライン丸め実装から移行）。

## 4. 計測プロトコル

計測は 2 層構造を取る（§2 表の「最適化後」列・`docs/perf/cuda-optimized-remeasurement.md`・
`docs/perf/metal-floor-remeasurement.md` で採用した構成）。

- **内層（1 run 内）**: warmup 20 回以上・計測 20 回以上の中央値・Q1/Q3 を記録する
  （`bench_harness::protocol::run`。PoC-v2-1/3/4 はすべて本条件で実施済み）
- **外層（run 間）**: 内層プロトコルに従う 1 回の実行を「1 run」とし、これを独立に 5 回実行して
  run 間の中央値を代表値として採用する（コーディング規約 `.claude/rules/coding-rust.md`
  「ベンチは 5 回計測の中央値を採用」に合わせる）。§2 表の「Rust/PyTorch とも 5 run 中央値」等の
  記載はこの外層 5 run を指す。PoC-v2 時点の初期リリース確定値は外層 5 run 化以前の内層のみの
  計測であり、Phase F（GEMM 性能改善ツリー #479・`docs/perf/performance-floor-decision.md` §10）
  による最適化後の再計測から外層 5 run を追加適用した（内層の warmup 20／計測 20 という下限自体は
  変更していない）
- 同期方式は「ホスト転送を伴わない完了待ち」で統一する。具体的な完了待ち手段はバックエンド固有
  API に委ねる:
  - CUDA: `stream.synchronize()`（`03-poc/poc-v2-3-cuda-gemm/README.md`）
  - Metal: コマンドバッファ完了待ち・`device.poll(PollType::wait_indefinitely())`
    （`03-poc/poc-v2-4-metal-gemm/README.md`）
  - CPU: バックグラウンド実行がないため該当なし
- 決定的シード（xorshift64*、`crates/bench-harness/src/rng.rs`）を用いる
- **判定対象形状**: 演算律速域（M=N=K=2048・4096）の実測比率の最小値を採る。M=N=K=512 は
  ディスパッチ・起動オーバーヘッドが支配的で試行間ばらつきが大きいため参考値とし、判定には
  用いない（PoC-v2-1「PyTorch CPU 比は 5.3〜38.1%」・PoC-v2-4「size=512 は…比較の代表性が
  低い」の整理を踏襲）

## 5. v1 確定値の位置づけ（v2 下限の根拠に用いない）

v1 の性能下限（**f32 GEMM 30%**・**Transformer 45%**・**f16 GEMM 15%**、いずれも CUDA を
基準としたバックエンド間相対値、Burn 0.21.0／CubeCL 前提）は、Burn 0.21.0 上での到達可能性の
存在証明・回帰検知の目安としての**参考値**であり、**v2 下限の根拠には用いない**
（`docs/spec/archive/04-requirements.pre-behavior.md` REQ-8「v1 確定値の位置づけ」受け入れ基準・
`docs/spec/v1-assets-inventory.md` の方針を踏襲）。

v1 は Burn/CubeCL の共通カーネル基盤を前提に「CUDA を基準とした Metal 比」を主指標としていたが、
v2 では各バックエンドのカーネルを個別に自作するため最適化進度によって相対値が大きく変動し
比較の意味を失う。実際、自作実装の実測でも Metal simdgroup（3.134 TFLOPS、
`03-poc/poc-v2-4-metal-gemm/README.md`）が CUDA tiled（1.832 TFLOPS、
`03-poc/poc-v2-3-cuda-gemm/README.md`）を上回り、v1（CUDA が Metal を上回る）と大小関係が
逆転している。この逆転自体が、バックエンド間相対値を主指標に据えることの妥当性を損なう実測
根拠である。よって v2 では各バックエンドを「そのバックエンド上の PyTorch 実装」とのみ比較し、
バックエンド間相対値は参考指標に位置づける（REQ-8「概要」節）。

## 6. 未確定領域と再確定手順

未確定行（Transformer 複合ワークロードのみ。状態列は「未実測」。GEMM 5 行はすべて初期リリース・
最適化後の両段が確定済み。Metal f16 最適化後は #386 で未設定だったが Phase F 再計測に基づき
#577（§10）で 15% を新設して確定済みのため、GEMM 側の未確定領域は解消している）は、実機実測
（Apple M4 Max・DGX Spark GB10）が揃い次第、以下の手順で再確定する
（`docs/perf/performance-floor-decision.md` §4 を要約）。

**CUDA f32/f16 最適化後の限定付き再確認（#393 承認記録・#577 で値のみ更改）**: #393 で確定した
下限は候補算出経路（`wmma_tf32`・`mma_f16`）が #389 §5.3 の数値一致 parity 恒常 fail 対象と一致
したままの実測値であり、承認記録に「#186（REQ-2 閾値改定）の解決後に本下限値を再確認する」限定
条件が付されている。#186 は 2026-08-06 に close 済みだが、閾値定数
（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）自体は変更されておらず
（`docs/perf/cuda-tensor-core-tolerance-evaluation.md` §4「結論」）、TF32/f16 Tensor Core 経路の
複合判定改定は REQ-2 改定として spec リポジトリ側対応待ちのままである。よってこの限定条件は
継続しており、当該改定が解決し parity green の経路で再実測できるようになった時点で下限値の
再確認（必要なら再確定）を行う（値の再変更は新たなユーザー承認事項）。GEMM 性能改善ツリー
（#479）Phase F の再計測（`docs/perf/cuda-optimized-remeasurement.md`）を踏まえ、#577（§10）で
下限値そのものは 25%→50%（CUDA f32）・10%→35%（CUDA f16）へ更改済みだが、上記限定条件
（候補経路が parity 恒常 fail 対象と一致・#186 解決後の再確認）は解消しておらず継続する。加えて
CUDA f32 の 50% の根拠実測は `launch_wmma_tf32` の 3 段選択が判定対象形状で選ぶ
`wmma_tf32_staged` 経路の値である。#577 承認時点では staged 経路のベースライン未計測により
parity 非後退が判定不能（限定条件 4）だったが、#726（2026-08-19）で staged 固有ベースラインを
実機確立し非後退 pass を確認したため、この限定条件は**解消済み**である
（`docs/perf/performance-floor-decision.md` §10 限定条件 4 の解消追記参照）。

1. 記録テンプレート（`docs/perf/transformer-workload-measurement.md`）の記入待ち箇所に実機実測値
   （中央値・Q1/Q3）を転記する（`metal-f16-vs-mps-f16.md`・`cuda-floor-remeasurement.md` はすでに
   実測記入済み。#386・#393 で確定済みのため対象外）
2. 判定対象形状（§4 参照）の実測比率の最小値を `bench_harness::floor_lower_bound` へ適用し
   候補下限値を得る
3. `docs/perf/performance-floor-decision.md` へ §3・§8〜§10 と同形式の新規追補（節）を追加し、
   確定判断・根拠実測・限定条件を記録する（§3 の確定表そのものは書き換えない。追補方式は §8〜§10
   の先例を踏襲する）
4. ユーザー承認（PR レビュー・マージ）を経る
5. `docs/spec/archive/04-requirements.pre-behavior.md` REQ-8 節への反映は spec リポジトリ
   （Fandhe-AI/fandhe-ai-spec）側での対応をユーザーへ提案する（本リポの `docs/spec/`
   submodule は編集しない）

## 7. 関連参照

- `docs/perf/gemm-optimization-baseline.md`（#481。REQ-8 GEMM 5 行の対象カーネル・実機・PyTorch 版・出典の突合確定。Metal 2 系列の対応関係・CPU 基準実機の判断を含む）
- `docs/perf/performance-floor-decision.md`（#158 確定記録 §3・#386 §8〈Metal f16 初期リリース確定〉・#393 §9〈CUDA f32/f16 最適化後確定〉・#577 §10〈GEMM 性能改善ツリー Phase F・Optimized 段 5 行の再確定〉。本ドキュメントの §2・§6 の入力）
- `docs/perf/transformer-workload-measurement.md`（#155）
- `docs/perf/metal-f16-vs-mps-f16.md`（#156・#380・#383）
- `docs/perf/cuda-floor-remeasurement.md`（#157）
- `docs/perf/cpu-gemm-optimized-remeasurement.md`（#574・PR #713。CPU f32 最適化後段の Phase F 実測入力）
- `docs/perf/cuda-optimized-remeasurement.md`（#571・PR #725。CUDA f32/f16 最適化後段の Phase F 実測入力）
- `docs/perf/metal-floor-remeasurement.md`（#572・PR #725。Metal f32/f16 最適化後段の Phase F 実測入力）
- `crates/bench-harness/src/threshold.rs`（REQ-8 下限表のデータ化・自動合否判定）
- `crates/bench-harness/src/rounding.rs`（丸め規則の公開 API。`floor_lower_bound`）
- `docs/spec/archive/04-requirements.pre-behavior.md` REQ-8（正本。段階的下限の受け入れ基準）
- `scripts/bench/framework-compare/results/summary.md`（candle・burn との横並び計測。§8 参照）

## 8. フレームワーク横並び（candle 比）の達成状況（イシュー #1052）

- 本節は `scripts/bench/framework-compare`（イシュー #915／#1050／#1051）による candle・burn との
  横並び計測に関する追補であり、**§2 の PyTorch 比段階的下限表・§3 丸め規則は変更しない**
  （REQ-8 の下限自体はここでは動かない。本節は別ツール・別比較対象〈candle〉での達成状況の記録）
- fandhe-ai 0.5.0（crates.io 公開版・2026-08-31 公開）での実機再計測（DGX Spark GB10・Apple
  M4 Max。計測日 2026-09-01）に対し `python3 summarize.py --target candle` を実行した結果、
  **達成 1 件・未達 23 件・判定不能 2 件**（終了コード 3）。出典・詳細な (task, device, size)
  ごとの判定表は `scripts/bench/framework-compare/results/summary.md` 環境 8（DGX Spark GB10）・
  環境 9（Apple M4 Max）節「〜の目標達成ゲート」および「目標達成ゲート総括」節、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-0.5.0.jsonl`・
  `results-m4max-0.5.0.jsonl` を参照
- **収録範囲の限定**: `v0.5.0` タグ以降に main へ入った改善（#1108 Metal 選択テーブル・#1110
  Metal SGD バッチング・#1111 CUDA variant selection 修正）はこの達成状況に反映されていない。
  CUDA GEMM 改善トラッカー #1031・Metal GEMM 改善トラッカー #1037 も本計測時点で open のまま
  （未着手）であり、下記の未達は「0.5.0 時点・上記改善適用前」の現在地である
- 未達・判定不能項目の追跡状況（詳細は `results/summary.md`「目標達成ゲート総括」節）:
  - CUDA GEMM（N=256〜4096）: 既存トラッカー #1031（open）
  - Metal GEMM（N=256〜4096）: 既存トラッカー #1037（open）
  - CPU GEMM・学習（train）・推論（infer）の全項目: 既存の個別トラッカーなし。次回 crates.io
    公開後の再計測とあわせた Issue 化の要否はユーザー判断（本 PR では Issue 操作を行わず、
    未追跡のまま `out-of-scope-tracking.md` に従いスコープ外として引き継ぐ）


### 8.1 v0.6.0 追補

- fandhe-ai 0.6.0（crates.io 公開版・2026-09-02 公開）での実機再計測（DGX Spark GB10・Apple
  M4 Max。計測日 2026-09-02）に対し `python3 summarize.py --target candle` を実行した結果、
  **達成 3 件・未達 21 件・判定不能 2 件**（終了コード 3）。0.5.0 時点（達成 1 件・未達 23 件・
  判定不能 2 件）比では DGX Spark の CPU GEMM N=256・M4 Max の CPU GEMM N=512 が新規達成に
  転じた。出典・詳細な (task, device, size) ごとの判定表は
  `scripts/bench/framework-compare/results/summary.md` 環境 10（DGX Spark GB10）・環境 11
  （Apple M4 Max）節「〜の目標達成ゲート」および「目標達成ゲート総括」節、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-0.6.0.jsonl`・
  `results-m4max-0.6.0.jsonl` を参照
- **収録範囲の限定**: `v0.5.0` タグ以降に main へ入っていた改善（#1108 Metal 選択テーブル・
  #1110 Metal SGD バッチング・#1111 CUDA variant selection 修正）は今回初めて反映されている。
  CUDA GEMM 改善トラッカー #1031・Metal GEMM 改善トラッカー #1037・学習/推論 candle 比未達
  トラッカー #1118 は本計測時点で open のまま（未着手）であり、下記の未達はそれらの改善適用前の
  現在地である
- 未達・判定不能項目の追跡状況（詳細は `results/summary.md`「目標達成ゲート総括」節）:
  - CUDA GEMM（N=256〜4096）: 既存トラッカー #1031（open）
  - Metal GEMM（N=256〜4096）: 既存トラッカー #1037（open）
  - 学習（train）・推論（infer）の全項目: 既存トラッカー #1118（open）
  - CPU GEMM（N=512〈DGX のみ未達〉・N=1024・N=2048）: 既存の個別トラッカーなし。次回再計測と
    あわせた Issue 化の要否はユーザー判断（本 PR では Issue 操作を行わず、未追跡のまま
    `out-of-scope-tracking.md` に従いスコープ外として引き継ぐ）

### 8.2 #1142 追補（CUDA GEMM N=1024/2048/4096 reuse の 5 回計測再計測・#1031 ゲート判定確定）

- 本節は §8/§8.1 の `summarize.py --target candle`（単発計測）を補う、CUDA GEMM の N=1024/
  2048/4096 reuse に限定した 5 回計測（coding-rust.md「ベンチは 5 回計測の中央値」）による
  #1031 の受け入れ判定確定であり、**§2 の PyTorch 比段階的下限表・§3 丸め規則は変更しない**
- DGX Spark GB10 実機で 2 系列（正式系列: 承認済みピン `fandhe-ai =0.6.0`／参考系列: #1137
  〈cp.async 多段パイプライン本番結線〉反映後の HEAD へ `--config patch` で差し替え）を計測した
  結果、**いずれの系列でも #1031 は未達成**（N=1024・N=4096 未達／N=2048 判定不能。candle 側
  要素単位検証の無効データ。原因は決定的で candle-core 側にあると特定・fandhe-ai 側は
  parity 0 fail）
- 参考系列（#1137 反映後）は N=4096 で候補比 0.824→0.898 倍まで改善したが 1.0 倍には未達。
  reuse 計測境界（`Tensor<f32>` ホスト常駐に起因する H2D/D2H・同期点）がカーネル改善の効果を
  希釈する構造要因であることを確認した
- 出典・詳細な突合表・N=2048 の原因分析は `docs/perf/cuda-gemm-candle-gate-remeasurement.md`
  （イシュー #1142）、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-gemm-gate-0.6.0.jsonl`・
  `results-dgx-gemm-gate-head-7e3e4b6.jsonl`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 12 節を参照
- #1031 のクローズ可否・後続 issue 化・crates.io 次回公開（v0.7.0 想定）の要否はユーザー判断
  （本 PR では Issue 操作を行わない。`docs/perf/cuda-gemm-candle-gate-remeasurement.md` §9）

### 8.3 #1147 追補（Metal GEMM N=1024/2048/4096 reuse の 5 回計測再計測・#1037 ゲート判定確定）

- 本節は §8.2 と同型の判定確定を Metal 側に適用したもの（`run_gemm_gate.sh <device> <label>`
  への device 汎用化・`compare_gemm_gate.py --device` の追加は #1147 で実施）。**§2 の
  PyTorch 比段階的下限表・§3 丸め規則は変更しない**
- Apple M4 Max 実機で 2 系列（正式系列: 承認済みピン `fandhe-ai =0.6.0`／参考系列: #1167
  〈転置ロード拡張。NN 経路はビット同一のまま維持・自動ルーティング未結線〉・#1168
  〈N=4096 カーネル純境界ギャップ調査。新候補不採用・選択ロジック不変〉反映後の HEAD へ
  `--config patch` で差し替え）を計測した結果、**いずれの系列でも #1037 は未達成**（N=1024・
  N=2048・N=4096 いずれも未達。fandhe-ai 側は全 run `parity_fail_count=0`）
- #1167/#1168 は `gemm metal` タスクが通る NN 正方 GEMM の本番経路自体を変更していないため、
  参考系列は正式系列とほぼ同水準（系統的な性能改善は確認されず）
- 出典・詳細な突合表は `docs/perf/metal-gemm-candle-gate-remeasurement.md`（イシュー #1147）、
  生データは
  `scripts/bench/framework-compare/results/raw/results-m4max-gemm-gate-0.6.0.jsonl`・
  `results-m4max-gemm-gate-head-bb7e35a.jsonl`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 13 節を参照
- #1037 のクローズ可否・後続 issue 化・crates.io 次回公開（v0.7.0 想定）の要否はユーザー判断
  （本 PR では Issue 操作を行わない。`docs/perf/metal-gemm-candle-gate-remeasurement.md` §9）

### 8.4 #1148 追補（CPU GEMM N=512/1024/2048 reuse の 5 回計測再計測・#1117 ゲート判定）

- 本節は §8.2/§8.3 と同型の判定確定を CPU 側に適用したもの（`run_gemm_gate.sh <device>
  <label>` の CPU device 対応拡張・`compare_gemm_gate.py --device cpu` の追加は #1148 で
  実施）。**§2 の PyTorch 比段階的下限表・§3 丸め規則は変更しない**
- DGX Spark GB10（Grace CPU）・Apple M4 Max 実機で単一系列（正式系列: 承認済みピン
  `fandhe-ai =0.6.0`。CPU GEMM 本番経路は crates.io 公開版と HEAD で実質同一のため参考系列は
  計測していない。#1144 で `SharedB`／`SharedBPcOuter` 系候補が本番未結線と確定済み）を計測
  した結果、**#1117 は判定可能な全形状で未達成**（DGX: N=512・N=1024 未達／N=2048 は candle
  側要素誤差超過により判定不能。M4 Max: N=512・N=1024・N=2048 いずれも未達。fandhe-ai 側は
  全 run `parity_fail_count=0`）
- **DGX N=2048 の candle 無効データは 5 run すべてで完全に決定的に再現した**（環境 10 の
  単発計測値とも一致）。原因は candle-core 0.11.0 の CPU GEMM カーネル側にあり fandhe-ai 側は
  無関係。tolerance は緩めていない
- 未達原因分析（計測境界固定費・並列化・マイクロカーネル効率・packing）は
  `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §8 に記録した
- 出典・詳細な突合表は `docs/perf/cpu-gemm-candle-gate-remeasurement.md`（イシュー #1148）、
  生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-cpu-gemm-gate-0.6.0.jsonl`・
  `results-m4max-cpu-gemm-gate-0.6.0.jsonl`、
  集計表は `scripts/bench/framework-compare/results/summary.md` 環境 14/15 節を参照
- #1117 のクローズ可否・後続 issue 化の要否・N=2048 の判定方式はユーザー判断（本 PR では
  Issue 操作を行わない。`docs/perf/cpu-gemm-candle-gate-remeasurement.md` §10）
- **2026-09-07 追補（イシュー #1364）**: §8.2 の非単調性仮説の実装（#1363「既定
  スレッド数の大コア限定」）を両実機・同一バイナリの `RAYON_NUM_THREADS` on/off
  で 5 回計測比較した結果、Apple M4 Max は 0.80〜0.91 倍（非後退・改善）だったが
  DGX Spark GB10 は `cpu_capacity` sysfs の誤検出（実質シングルスレッド化）により
  1.19〜4.34 倍の重大な後退を示し、**REJECT（不採用）**と確定した。
  `BIG_CORE_LIMIT_ENABLED` を `false` へ差し戻し済みのため、本節（§8.4）の
  `fandhe-ai =0.6.0`／`=0.7.0` 実測値・#1117 未達成の結論には影響しない
  （限定は既定 OFF のまま。詳細: `docs/perf/cpu-gemm-candle-gate-remeasurement.md`
  §13・`docs/perf/cpu-gemm-default-thread-limit.md` §6）

### 8.5 #1182 追補（reuse 計測境界のフェーズ分解。§2 段階的下限表・§3 丸め規則は不変）

- CUDA GEMM N=1024/2048/4096 の `gemm --mode reuse`（#1142・§8.2）が候補比未達となる
  固定費の内訳を GB10 実機で実測分解した（`docs/perf/cuda-gemm-reuse-phase-breakdown.md`。
  イシュー #1182）。§8.2 の「H2D/D2H 固定費が希釈要因」という推定は部分的に不正確と判明:
  H2D＋カーネル＋D2H＋同期（`matmul` 区間）単体は candle fresh 全体より高速（N=1024:
  1.59 倍、N=4096: 1.47 倍）であり、候補比未達の主因はベンチハーネス自身が追加する
  `host_copy`（二重ホストコピー）と `checksum`（診断用全要素和）である
  （`iter_total` の 66〜75%。N 依存）
- 本節は §2 の PyTorch 比段階的下限表・§3 丸め規則・既存の #1031/#1142 判定結果
  （`compare_gemm_gate.py` の `iter_total` 相当の判定は不変）を変更しない。判定境界の
  再定義の要否はユーザー判断事項として整理した（同ドキュメント §9）
- N=4096 の D2H は診断テスト内で顕著な二峰性（500〜650 ms vs 25〜27 ms）を示し、production
  経路（Layer A）とは乖離した。原因は本ラウンドでは未確定（同ドキュメント §4・§8）

### 8.6 #1189 追補（Metal GEMM reuse 計測境界のフェーズ分解。§2 段階的下限表・§3 丸め規則は不変）

- Metal GEMM N=1024/2048/4096 の `gemm --mode reuse`（#1147・§8.3）が candle 比未達となる
  固定費の内訳を M4 Max 実機で実測分解した（`docs/perf/metal-gemm-reuse-phase-
  breakdown.md`。イシュー #1189。CUDA #1182・§8.5 の Metal 版）。CUDA とは**非対称**な
  結論となった: N=1024/2048 は `matmul` 区間（統合メモリ upload＋カーネル＋
  commit_wait＋readback）単体が candle fresh とほぼ同等（0.90〜0.99 倍）まで縮まるが、
  **N=4096 は `matmul` 単体が candle fresh より 1.52 倍遅い**。ハーネス自身の
  `host_copy`＋`checksum` は `iter_total` の約 28〜37%（CUDA の 66〜75% より小さい）で、
  Metal の候補比未達はハーネス測定境界の産物ではなく GPU 実行自体の構造的なギャップである
- 本節は §2 の PyTorch 比段階的下限表・§3 丸め規則・既存の #1037/#1147 判定結果
  （`compare_gemm_gate.py` の `iter_total` 相当の判定は不変）を変更しない。CUDA と異なり、
  Metal では reuse 計測境界の再定義は候補比未達の解消に寄与しないと判断した（同ドキュメント
  §7・§9）

### 8.7 #1360 追補（CUDA GEMM reuse を Phase 4／5 反映後に再計測。§2 段階的下限表・§3 丸め規則は不変）

- §8.2（#1142）・#1185 の #1031 未達成確定後、Phase 4／5（#1341 配下）で CUDA f32 SIMT GEMM に
  入った変更（#1342: 128×64 cp.async pipeline 本番結線・#1337: 借用ビュー readout。§8.2 の
  #1137 とは別カーネル・別経路）を反映した状態で DGX Spark GB10 実機を再計測した
  （イシュー #1360）。crates.io の承認ピンは §8.2/#1185 時点から更新されていないため、
  §8.2 と同じ「正式系列（registry ピン）+ 参考系列（path 差し替え HEAD）」の 2 系列方式を
  踏襲し、参考系列は readout off／on の 2 本に分けて計測した
- **正式系列**（`fandhe-ai =0.7.0`）は #1185 の判定（0.381／判定不能／0.904 倍）と誤差範囲内で
  再現（0.379／判定不能／0.894 倍）。#1031 は正式判定として引き続き未達成
- **参考系列**（readout off。#1342 のみの効果）は 0.401／判定不能／0.933 倍で、いずれも未達の
  まま。**参考系列（readout on。#1342+#1337 の効果）は N=4096 で 1.433 倍（達成）**だが、
  **N=1024 で readout-off 比 15.0 倍・N=2048 で 1.2 倍の大幅後退**が生じる形状依存の混在結果
  であり、「Phase 4／5 反映後に #1031 が達成される」とは言えない
- 出典・詳細な突合表・readout 切替の A/B 計測は
  `docs/perf/cuda-gemm-candle-gate-remeasurement.md` §12（イシュー #1360）、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-gemm-gate-{0.7.0-1360,
  head-3d5e833-readout-off,head-3d5e833-readout-on}.jsonl`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 12 節を参照
- 正式再計測の確定タイミング（crates.io 次回公開・ピン更新後）・`host-view-readout` の既定化
  （N=1024/2048 後退の対策が前提）・N=2048 判定不能の解消（#1258／#1234 Phase 2）は
  いずれもユーザー判断（同ドキュメント §12.7）

### 8.8 #1337 追補（借用ビュー readout 切替前後を 3 バックエンド × 両実機で再計測。§2 段階的下限表・§3 丸め規則は不変）

- `scripts/bench/framework-compare/bench-fandhe` の `readout_var`（cargo feature
  `host-view-readout`。既定 OFF・`fandhe_ai::VarHostView`／`Tensor::host_slice` 利用。PR
  #1411）の効果を、Metal（M4 Max）・CPU（DGX Spark GB10 Grace／M4 Max）・CUDA（DGX Spark
  GB10）で切替前後 5 回中央値として実測し、`docs/perf/{cuda,metal,cpu}-gemm-candle-gate-
  remeasurement.md` へ追補した（CUDA §13・Metal §12・CPU §15。CUDA §13 は #1360 §12 の
  同一 sha 揃え実測を正式記録としつつ、#1337 独自実行の on 腕〈HEAD path + feature〉のみ
  同一符号を再現）
- **重要な限定**: `docs/perf/logs/gemm-candle-gate-readout-1337/` 配下の manifest 実測
  により、3 バックエンド × 両実機いずれも off 腕が `fandhe_ai_source=registry`（crates.io
  `fandhe-ai =0.7.0`）・on 腕のみ `fandhe_ai_source=path:<facade 絶対パス>`（HEAD
  `1c298ff...`）であることが判明した（「参考系列〈path 差し替え HEAD〉のみの計測」という
  当初の想定と異なり、off 腕は実質的に正式系列相当のビルド）。CUDA（§13）のみ §12.3 の
  同一 sha 揃え腕（`head-3d5e833-readout-off`／`-on`）との突合により on 腕の再現性を確認
  できているが、Metal（§12）・CPU（§15）の off/on 比較は readout feature の効果とライブラリ
  ソース差（HEAD 対 registry）が混在しており、#1337（readout 単独）への厳密な効果分離
  帰属はできない。以下の結果要約はこの限定のもとでの参考値として扱う
- いずれも crates.io 承認ピンには該当 API が未収録のため参考値としての計測。正式判定
  （registry ピン。§8.2〜§8.4・§8.7）は不変
- 結果は形状・バックエンド依存の混在:
  - CUDA（低負荷実機）: N=4096 のみ改善して達成（0.98～1.37 倍）、N=1024 は 15～16 倍の
    大幅後退、N=2048 は判定不能（既知の candle 側決定的誤差）
  - CPU-DGX（低負荷実機）: 全形状で非後退（改善または同等）だが candle 比は未達のまま
  - CPU-M4Max（共有負荷・片方向負荷差あり）: 3 形状とも達成の見込み。ただし高負荷が
    fandhe・candle 双方を遅くしつつ candle 側により強く効くことで比率を押し上げる
    （過大評価する）ケースが N=2048 で確認されており、「高負荷は過小評価にしか働かない」
    とは言えない。負荷ノイズによる過大評価・過小評価いずれの可能性も排除できないため
    確度は限定的（CPU doc §15.3 参照）
  - Metal（共有負荷・片方向負荷差あり）: 3 形状とも後退。負荷ノイズ・ソース差（上記）と
    readout 経路そのもののコストを完全には切り分けられていない
- 公正性の論点（candle 側ハーネス `to_vec2` は不変・checksum/parity 契約不変・#1336 は
  この readout 経路に非到達）は各節に明記。`host-view-readout` の既定化可否は判断していない
  （CUDA N=1024/2048 の大幅後退・Metal の全形状後退・上記ソース差の未分離が未解決）
- 生データ・実行ログ: `scripts/bench/framework-compare/results/raw/*head-1c298ff-readout-
  {off,on}*`・`docs/perf/logs/gemm-candle-gate-readout-1337/`

### 8.9 #1260 追補（CUDA GEMM N=2048 ゲートを承認済み tolerance 契約下で再計測。§2 段階的下限表・§3 丸め規則は不変）

- tolerance 契約変更（イシュー #1241・2026-09-08 承認・候補 A-1「係数 `c=0.5`」。
  `docs/candle-parity-tolerance-contract-decision.md` §8）を Phase 2（#1247: `bench-common::
  parity` へ第 3 救済項追加・#1250: `compare_gemm_gate.py::_parity_check` の判定不能条件更新）
  で実装後、承認済みピン `fandhe-ai =0.7.0`（正式系列。参考系列は計測せず）のみで DGX Spark
  GB10 の CUDA GEMM N=1024/2048/4096 reuse ゲートを再計測した（イシュー #1260）
- **N=2048 の「判定不能」（§8.2 以来 §11/§12 まで一貫して観測されていた candle 側の決定的な
  `parity_fail_count=2`）が解消**: candle 側 5 run すべてで `parity_fail_count=0`・
  `parity_scaled_abs_rescued=2`・`parity_scaled_abs_bound=1.525878e-05` を実測し、机上評価
  （`docs/perf/candle-parity-tolerance-candidates.md` §4）と一致した。fandhe-ai 側は全 15
  run で `parity_fail_count=0` かつ `parity_scaled_abs_rescued=0`（救済に依存しない厳密ゼロ
  fail が不変）
- N=2048 は「判定不能」から確定判定（**未達・candle/fandhe = 0.476 倍**）へ遷移した。
  N=1024（0.416 倍）・N=4096（0.919 倍）はいずれも未達のまま、§11/§12 との誤差範囲内で
  再現（本 run はフルビルド直後の計測で分散がやや拡大）
- **tolerance 定数・判定式・`docs/spec/`・本体 `assert_parity`／`ParityBaseline` はいずれも
  変更していない**（#1254／#1256 は承認スコープ外〈ハーネス限定〉として NOT_PLANNED
  クローズ済み）
- #1031 は既に #1185（2026-09-06）でユーザー指示によりクローズ・後継ツリー #1234 が引き継ぎ
  済みのため、本追補は #1234 配下のイシュー #1258（N=2048 判定不能の解消）の実測完了を記録
  するものであり #1031 の再判定ではない
- 出典・詳細な突合表・要素単位判定は `docs/perf/cuda-gemm-candle-gate-remeasurement.md` §14
  （イシュー #1260）、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-gemm-gate-0.7.0-1260.jsonl`、
  集計表は `scripts/bench/framework-compare/results/summary.md` 環境 12 節「5 回計測ゲート
  判定（イシュー #1260）」を参照
- CPU 側の同種再計測（イシュー #1262）は本追補の対象外（並走イシュー。§8.10 参照）

### 8.10 #1262 追補（CPU GEMM N=2048 ゲートを承認済み tolerance 契約下で GB10〈Grace CPU〉で再計測。§2 段階的下限表・§3 丸め規則は不変）

- tolerance 契約変更（イシュー #1241・2026-09-08 承認・候補 A-1「係数 `c=0.5`」。
  `docs/candle-parity-tolerance-contract-decision.md` §8）を Phase 2（#1443: `bench-common::
  parity` へ第 3 救済項追加・#1445: `compare_gemm_gate.py::_parity_check` の判定不能条件
  更新）で実装後、承認済みピン `fandhe-ai =0.7.0`（正式系列。参考系列は計測せず）のみで
  DGX Spark GB10（Grace CPU）の CPU GEMM N=512/1024/2048 reuse ゲートを再計測した
  （イシュー #1262。CUDA 側 #8.9 の CPU ミラー構成）
- **DGX N=2048 の「判定不能」（§5.2/§12.3 以来一貫して観測されていた candle 側の決定的な
  `parity_fail_count=2`）が解消**: candle 側 5 run すべてで `parity_fail_count=0`・
  `parity_scaled_abs_rescued=2`・`parity_scaled_abs_bound=1.525878e-05` を実測し、机上評価
  （`docs/perf/candle-parity-tolerance-candidates.md` §4.1）および CUDA 側 #1260 の実測値と
  一致した。fandhe-ai 側は全 15 run で `parity_fail_count=0` かつ `parity_scaled_abs_
  rescued=0`（救済に依存しない厳密ゼロ fail が不変）
- N=2048 は「判定不能」から確定判定（**未達・candle/fandhe = 0.950 倍**）へ遷移した。
  N=512（0.862 倍）・N=1024（0.778 倍）はいずれも未達のまま、`docs/perf/cpu-gemm-candle-
  gate-remeasurement.md` §12.2 との誤差範囲内で再現した
- Apple M4 Max は N=2048 が §12.2 の時点で元々 `parity_fail_count=0`（判定不能ではない）
  のため本追補の再計測対象外
- **tolerance 定数・判定式・`docs/spec/`・本体 `assert_parity`／`ParityBaseline` はいずれも
  変更していない**（#1254／#1256 は承認スコープ外〈ハーネス限定〉として NOT_PLANNED
  クローズ済み）
- #1117 は既に #1185（2026-09-06）でユーザー指示によりクローズ・後継ツリー #1283 が引き継ぎ
  済みのため、本追補は #1283 が引き継いだ DGX N=2048 判定不能の実測解消を記録するもので
  あり #1117 の再判定ではない
- 出典・詳細な突合表・要素単位判定は `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §19
  （イシュー #1262）、生データは
  `scripts/bench/framework-compare/results/raw/results-dgx-cpu-gemm-gate-0.7.0-1262.jsonl`、
  集計表は `scripts/bench/framework-compare/results/summary.md` 環境 14 節「5 回計測ゲート
  判定（イシュー #1262）」を参照

### 8.11 #1321 追補（Phase 1〜3 結線後の CPU GEMM candle 比ゲート再判定を両実機で実施。
§2 段階的下限表・§3 丸め規則は不変）

- #1283（CPU GEMM の candle 超えトラッキング）Phase 4「ゲート再判定」として、Phase 1
  （計測境界固定費）・Phase 2（並列分割）・Phase 3（マイクロカーネル・ブロッキング）の
  結線結果を反映した状態で、CPU GEMM N=512/1024/2048 reuse ゲートを DGX Spark GB10
  （Grace CPU）・Apple M4 Max の両実機で再計測した（イシュー #1321）。`git diff v0.7.0..HEAD`
  の実測突合により、v0.7.0 との実質的な差は「`RowPanel` → `TwoDDynamic`（#1313 で本番
  結線済み）」のみと確定した（他の Phase 施策は無効〈出力並列ゼロ埋め〉または REJECT）
- **正式系列（承認済みピン `fandhe-ai =0.7.0`）は両実機・全 3 形状で未達成のまま不変**
  （DGX N=2048 は §8.10／#1262 の確定判定〈未達・0.950 倍〉相当を本追補でも再確認
  〈0.938 倍〉）
- **参考系列（origin/main HEAD への path patch。次回 crates.io 公開後の見込み値）では、
  #1283 系列で初めて candle 比ゲート達成を観測**: Apple M4 Max が N=512/1024/2048 の
  全 3 形状で達成（1.133／1.169／1.051 倍）、DGX Spark GB10 が N=2048 のみ達成
  （1.562 倍）。M4 Max 参考系列は専有ゲート通過後に共有負荷が再上昇した状態下の計測である
  点に留意（詳細は出典を参照）
- fandhe-ai 側は 4 系列（正式・参考 × 両実機）・全 120 run（各系列 reuse 15 + fresh 15。
  reuse 60 + fresh 60）で `parity_fail_count=0` を確認
  （tolerance 契約・定数・判定式・`docs/spec/` はいずれも本追補で変更していない）
- **正式判定は不変**: 参考系列で達成した形状を正式達成にするには、`TwoDDynamic` を含む
  HEAD を次回 `release-all.yml` で crates.io へ公開しピンを更新する必要がある
  （リリースフローの実行はユーザー判断）
- 出典・詳細な突合表・帰属表・要素単位判定は
  `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §22（イシュー #1321）、生データは
  `scripts/bench/framework-compare/results/raw/results-{dgx,m4max}-cpu-gemm-gate-
  {0.7.0-1321,head-ced4d14-1321}.jsonl`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 26 節を参照

### 8.12 #1438 追補（借用ビュー readout の既定経路化・feature ゲート撤去。3 バックエンド × 両実機で before/after 再計測。§2 段階的下限表・§3 丸め規則は不変）

- `scripts/bench/framework-compare/bench-fandhe` の旧 `host-view-readout` cargo feature
  （既定 OFF・#1337 で導入）を撤去し、借用ビュー readout（`Var::host_view()`／
  `Tensor::host_slice()`）を既定経路化した（イシュー #1438）。crates.io ピン
  `fandhe-ai =0.7.0` には該当 API が未収録のため、ピン未更新の間は `GEMM_GATE_PATCH_
  FACADE_PATH` の path patch が正式系列でも必須になる（`bench_fandhe_pin_guard.sh` が
  未指定時をビルド起動前に fail-closed で検知する）
- CUDA（DGX Spark GB10）・Metal（Apple M4 Max）・CPU（両実機）の全 6 系列で before
  （base コミット `fddca17`＝旧 legacy 経路）/after（本 PR HEAD＝既定経路）を同一
  `crates/facade` ソースへ揃えて 5 回計測中央値を再計測し、**全セル非後退・checksum
  完全一致**を確認した:
  - CUDA: after/before 0.66〜0.94（N=4096 で 1.53 倍改善・#1031 参考系列で N=4096 が
    新規に達成〈1.489 倍〉）。**ADOPT**
  - Metal: after/before 0.47〜0.67（1.5〜2.1 倍改善）。before/after が同一マシン上で
    連続実行されており負荷変動と readout 切替の効果を分離できていないため、
    **参考結果（暫定・ADOPT 保留）**。詳細・再計測条件は
    `docs/perf/metal-gemm-candle-gate-remeasurement.md` §13.5 を参照
  - CPU（DGX）: after/before 0.87〜0.94（DGX N=2048 が #1117 参考系列で新規に達成
    〈1.103 倍〉）。**ADOPT**
  - CPU（M4 Max）: after/before 0.94〜0.96。**ADOPT**
- **正式系列（`fandhe-ai =0.7.0` ピン）の #1031／#1037／#1117 判定は本追補では更新しない**
  （ピン自体は本 PR で変更していないため、`docs/perf/{cuda,metal,cpu}-gemm-candle-gate-
  remeasurement.md` の既存正式判定〈§14／§11／§19〉が不変のまま。次回 crates.io 公開・
  ピン更新後に正式系列を再計測して確定する）
- `bench-candle` は本 PR で変更していない。fandhe-ai 側が借用ビュー・candle 側が
  `.to_vec2()` 所有コピーという読み出し方式の非対称は残る（公正性の論点。各 doc に明記）
- 出典・詳細な突合表・candle 比ゲート判定は `docs/perf/cuda-gemm-candle-gate-
  remeasurement.md` §15・`docs/perf/metal-gemm-candle-gate-remeasurement.md` §13・
  `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §21 を参照。生データ・実行ログは
  `docs/perf/logs/gemm-candle-gate-readout-default-1438/`

### 8.13 #1309 追補（Metal GEMM candle 比ゲートを Phase 3 反映後の正式系列で再計測。§2 段階的下限表・§3 丸め規則は不変）

- #1269 Phase 3（#1280・#1302・#1308・#1334・#1368 反映後）の HEAD `797030e` を対象に、
  正式系列（crates.io 公開ピン `fandhe-ai =0.7.0` の registry 解決）で N=1024/2048/4096
  reuse の candle 比を Apple M4 Max で 5 回計測中央値再取得した（イシュー #1309）
- 結果: N=1024 0.700 倍・N=2048 0.969 倍・N=4096 0.710 倍。**全形状未達のまま**（全 run
  `parity_fail_count=0`）。§8.3（#1147）・§11（#1185）の未達成判定を再確認した
- Phase 1〜3・#1334・#1368 はいずれも本番 NN 正方 GEMM reuse 経路（`tile::select_for_device`
  の選択構成）を変更していないため（`docs/perf/logs/metal-gemm-candle-gate-1309/
  attribution.md`）、§11 との差分（N=1024 低下・N=2048/4096 改善）はコード変更ではなく
  両計測時点の共有負荷差によるノイズと判断する
- **参考系列（HEAD への path patch）は本 PR では未計測**: 正式系列完了直後の負荷ゲート
  （1 分 load average < 4.0 を 2 回連続。事前宣言）が計測時間内に安定通過せず、選択的
  再実行はせずに打ち切った。後続の再計測へ引き継ぐ（`docs/perf/
  metal-gemm-candle-gate-remeasurement.md` §14.8）
- 出典: `docs/perf/metal-gemm-candle-gate-remeasurement.md` §14、生データ・実行ログは
  `docs/perf/logs/metal-gemm-candle-gate-1309/`

### 8.14 #1489 追補（CUDA GEMM candle 比ゲートを正式系列 `fandhe-ai =0.8.0` で再計測。N=4096 が正式系列として初達成。§2 段階的下限表・§3 丸め規則は不変）

- v0.8.0 公開（2026-09-09）・承認ピン更新（#1487）後の正式系列（crates.io `fandhe-ai =0.8.0` の
  registry 解決・path patch なし）で、CUDA GEMM N=1024/2048/4096 reuse の candle 比を DGX Spark
  GB10 で 5 回計測中央値再取得した（イシュー #1489）。承認済み tolerance 契約（#1241・A-1
  `c=0.5`）下の判定
- 結果: N=1024 0.429 倍（未達）・N=2048 0.496 倍（未達。candle 救済 2 要素・確定判定）・
  **N=4096 1.478 倍（達成）**。fandhe-ai 側は全 15 run `parity_fail_count=0` かつ `rescued=0`
- §8.2（#1142）・#1185・§8.9（#1260）で「3 形状とも未達」だった正式判定は、**「N=4096 達成・
  N=1024/2048 未達」へ更新**される。旧 #1031 の受け入れ条件（3 形状すべて）は依然として未達成
- §8.12（#1438）の参考系列 after 腕（0.428／0.494／1.489）と 3 形状とも誤差範囲内で一致し、
  借用ビュー readout 既定化（#1404/#1437/#1438）の効果が公開版で再現した。N=4096 の run 間
  分散は 2.3 % 幅（ビルドを計測から分離し事前宣言の専有ゲートを通過してから計測）
- 出典: `docs/perf/cuda-gemm-candle-gate-remeasurement.md` §16、生データ・実行ログ・ゲートログは
  `docs/perf/logs/cuda-gemm-candle-gate-0.8.0-1489/`・
  `scripts/bench/framework-compare/results/raw/results-dgx-gemm-gate-0.8.0-1489.jsonl`

### 8.15 #1488 追補（CPU GEMM candle 比ゲートを正式系列 `fandhe-ai =0.8.0` で両実機再計測。§2 段階的下限表・§3 丸め規則は不変）

- v0.8.0 の crates.io 公開（2026-09-10）とピン更新・pin guard 撤去（イシュー #1487）を
  受け、正式系列 `fandhe-ai =0.8.0`（registry 解決）のみで CPU GEMM N=512/1024/2048
  reuse の candle 比を DGX Spark GB10（Grace CPU）・Apple M4 Max で再計測した
  （イシュー #1488。`v0.8.0 ↔ origin/main` の CPU 計測経路 src 差分がゼロのため
  参考系列は計測せず）
- **DGX Spark GB10 は正式系列として初めて N=2048 で candle 比ゲート達成を記録した**
  （1.400 倍。candle 側 5 run とも `rescued=2, bound=1.525878e-05` の再現・
  fandhe-ai 側全 run `fail=0 かつ rescued=0`）。未達のまま残るのは DGX N=512
  （0.820 倍）・DGX N=1024（0.981 倍）
- **Apple M4 Max の専有ゲート（1 分 load average < 6.0 を 2 回連続・最大 10 試行・
  60 秒開始 1.5 倍バックオフ）は当初計 3 回の試行を要したが、この 3 回目
  （N=512 1.159 倍・N=1024 0.854 倍・N=2048 1.075 倍）はプロセス再起動により
  事前宣言した「約 30 分上限で不成立なら undetermined」という終了条件が実質的に
  リセットされた状態での計測であったため、PR #1506 の codex-review 指摘を受けて
  参考記録へ降格した。プロセス再起動をまたいで通用する経過時間上限へ是正した
  うえで独立再計測したが、事前宣言した約 30 分上限内に専有ゲートが成立せず
  `verdict=undetermined` に終わり、M4 Max の正式値は本 PR 時点で未確定のまま
  残る**（正式達成は DGX N=2048 のみ。是正版オーケストレーションはその後、累積
  試行数のセッション永続化・待機時間の非短縮・待機後の期限再確認まで契約どおりに
  整合済み。詳細は `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §24.1／§24.10）
- §8.11（#1321）の正式系列（`0.7.0-1321`。DGX N=2048=0.938 倍）から比較すると、
  DGX は 3 形状すべて改善しており、`docs/perf/cpu-gemm-candle-gate-
  remeasurement.md` §24.2 の帰属表（実質差分は借用ビュー readout の既定経路化
  のみ）と整合する方向の変化だが、1 回計測（5 run 中央値）のためコード差分への
  厳密な因果帰属は行わない。M4 Max との比較は正式値確定後（後続イシュー）に記録する
- 出典: `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §24、生データ・実行ログは
  `docs/perf/logs/cpu-gemm-candle-gate-0.8.0-1488/`（M4 Max 独立再計測は同配下
  `m4max-redo-pr1506/`）、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 29 節
- **#1522 追補**: M4 Max の `verdict=undetermined` を解消するため、専有ゲート
  opt-out（`GEMM_GATE_LOAD_GATE_MODE=record_only`。ルート #1519 のユーザー指示
  「Metal・M4 Max 側は現在の環境で測れる値で大丈夫」を受けた措置）版
  オーケストレーション（`docs/perf/logs/cpu-gemm-candle-gate-0.8.0-m4max-1522/
  orchestrate_m4max.sh`）・事前登録判定規則を整備した。本イシューの実行環境に
  Apple Silicon 実機への到達経路がないため実測は未実施のまま Mac セッションへ
  引き継いでおり、上記の「M4 Max の正式値は未確定のまま残る」という記述自体は
  本追補では反転しない（詳細は `docs/perf/cpu-gemm-candle-gate-remeasurement.md`
  §24.11）
- **#1522 実測追補（2026-09-11）**: 上記 record_only 版オーケストレーションを Apple
  M4 Max 実機で実行（ラベル `0.8.0-1522`・正式系列 `fandhe-ai =0.8.0` registry・
  共有負荷下 load1 4.92・5 回独立プロセス起動中央値）し、事前登録規則を緩和なしで
  適用した結果、**M4 Max の正式値は N=512 達成（1.015）・N=1024 未達（0.859）・
  N=2048 未達（0.884）** で確定した（要素単位検証は全 N・両フレームワークとも
  5 run 0 fail・判定不能なし）。§24.10 の `verdict=undetermined` は解消し、上記
  「M4 Max の正式値は未確定のまま残る」という記述はこの時点で反転する（正式達成は
  DGX N=2048 と M4 Max N=512 の 2 セル。§2 段階的下限表・§3 丸め規則は不変）。
  出典: `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §24.11.1、生データ・
  実行ログは `docs/perf/logs/cpu-gemm-candle-gate-0.8.0-m4max-1522/`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 29 節

### 8.16 #1490 追補（Metal GEMM candle 比ゲートを正式系列 `fandhe-ai =0.8.0` で M4 Max 再計測。§2 段階的下限表・§3 丸め規則は不変）

- v0.8.0 の crates.io 公開（2026-09-09）とピン更新・pin guard 撤去（イシュー #1487）を
  受け、正式系列 `fandhe-ai =0.8.0`（registry 解決）のみで Metal GEMM N=1024/2048/4096
  reuse の candle 比を Apple M4 Max（本セッションのホスト自身）で再計測した
  （イシュー #1490。`v0.8.0 ↔ origin/main` の Metal 計測経路 src 差分がゼロのため
  参考系列は計測せず）
- 専有ゲート（1 分 load average < 6.0 を 2 回連続・最大 10 試行・60 秒開始 1.5 倍
  バックオフ）は 6 試行（約 820 秒）で成立し、計測（ビルドは事前分離）は 1 回で完了した
- **N=2048 は正式系列として初めて candle 比ゲートを達成した**（1.002 倍）。
  N=1024（0.743 倍）・N=4096（0.634 倍）は未達のまま。fandhe-ai・candle とも全 30 run で
  `parity_fail_count=0`
- §11（0.7.0・0.638 倍）・§8.13（0.7.0-1309・0.969 倍）と比較すると N=2048 は達成側へ
  振れているが、`v0.7.0 → v0.8.0` の間で本番 NN 正方 GEMM reuse 経路（`tile::select_
  for_device` の選択構成・Metal readout）へのコード変更はなく（split-K opt-in 実装・
  結線は `SPLIT_K_NUMERIC_CONTRACT_APPROVED=false` により到達しない〈v0.8.0 タグ時点の
  事実。HEAD は #1513／#1516 で状態が更新されているが、対象形状〈NN 正方〉は `should_
  split_k` の並列度条件で引き続き非到達のため帰属判断は不変。`docs/backend-metal-
  splitk-decision.md` §5〉）、この差分は
  コード変更に帰属できない計測ノイズと判断する。旧 #1037 の「3 形状すべて」という
  受け入れ条件は依然として未達成
- 出典: `docs/perf/metal-gemm-candle-gate-remeasurement.md` §16、生データ・実行ログは
  `docs/perf/logs/metal-gemm-candle-gate-0.8.0-1490/`、集計表は
  `scripts/bench/framework-compare/results/summary.md` 環境 30 節
