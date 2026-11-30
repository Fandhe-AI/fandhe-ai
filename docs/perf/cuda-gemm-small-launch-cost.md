# CUDA gemm N=256 起動固定費の診断（イシュー #2109）

親 #2099（Phase 3 負けセル対処）の sub。**計装・診断テスト・事前登録規則・
計測スクリプトまでを初版 PR で整備し、GB10 での 5 run 実測は #3190 で実施した**（有効系列は §7.1）。修正実装は対象外。

## 1. 課題と数値の扱い

- スコアボード 2026-09-19 版（`docs/perf/logs/framework-compare-precision-class-remeasure-1988/scoreboard/gen_1988.out:14`）で GB10 の CUDA gemm N=256（セル G-CUDA-G256）は 2 位・対 candle 0.83×。生値は fandhe-ai reuse 92.216 µs／fresh 89.272 µs、candle fresh 76.433 µs（gap 約 15.8 µs。reuse が fresh より遅い逆転もある）
- **Issue 本文の「0.72×」は G-CPU-G256 の値で転記違いの可能性がある**（`loss-attribution-matrix.md` §8）。本診断は G-CUDA-G256 = 0.83× を対象とする。Issue 本文は編集しない
- 小形状では固定費が支配的になりうるが内訳は未計測。`docs/analysis/candle-0.11.0-cuda-path.md` §9-3 の「dispatch 多段」は未検証の仮説

## 2. 計測境界の非対称（BOUND）

- candle 側ベンチは A/B を計測ループの前に 1 回だけ device へ置く（`bench-candle/src/main.rs:111-112`）。fandhe-ai 側は毎反復 A/B を H2D する。これは起動固定費ではなく計測境界の非対称であり、H1 として区間分離して記録する
- 両者とも checksum（ホスト側 O(n²) の和）を計測窓に含む（H6。記録のみ）

## 3. 計装と診断テスト

| 対象 | 内容 |
|---|---|
| `crates/backend-cuda/src/gemm.rs`（`GemmLaunchDiagCounters`） | `run_f32_kernel`・`CudaGemm::with_driver_call` の driver 境界回数（scope・H2D・pool alloc・launch・D2H・sync）。thread-local。`cfg(any(test, internal-diagnostics))` 限定で、非該当ビルドは空の `#[inline(always)]` 関数（#2299 の 2 層規約）。増分位置は成功後のみ、早期 return 経路は数えない |
| `lib.rs` `diagnostics::gemm_launch_counters_snapshot`／`reset_gemm_launch_counters` | crate 外向け入口（`internal-diagnostics` 限定。内部型を出さず `[u64; 8]`） |
| `crates/backend-cuda/src/gemm_small_launch_cost_diag_tests.rs` | N ∈ {128, 256, 512} の多層分解（L0 `ops_total`／L1 `gemm_total`／L2 h2d_a・h2d_b・alloc_c・launch_issue・readback〈本番と同じ同期 1 回〉・teardown・driver_scope〈本番 with_driver_call 入退場〉／L2S kernel_wait・d2h〈追加同期を挟む非本番の分離用補助系列。l2_sum に含めない〉／D device event／E floor）。`gemm_small_launch_counts_exact` は 1 回の GEMM の件数を厳密断言。実機テストは `#[ignore]` |

- 新規 `unsafe`・依存・公開 API 面の変更なし
- 観測できないもの: cudarc 内部の `cuEventCreate`／`cuEventDestroy`・`cuMemAllocAsync`／`cuMemFreeAsync`・`cuCtxGetCurrent`。cudarc 0.19.8 では `new_event` が `bind_to_thread` の後に `cuEventCreate`（`safe/core.rs:551`）、`record_event` が event 生成＋record（同 `:751`）、`memcpy_htod` が `bind_to_thread` の後に async memcpy（同 `:1602`）を行う。event tracking 有効時は alloc 系が slice ごとに event を作る。実数は nsys 補助診断（任意。`RUN_NSYS=1` 時のみ 5 run の後にちょうど 1 回。判定・統計には使わない。RULE.txt 1a）で確認する
- device event は `CU_EVENT_DEFAULT` を明示（`new_event(None)` は DISABLE_TIMING）。event は計測区間の外で事前生成する
- `dev_kernel_b2b` は「1 回起動」と「9 回連続キューイング」の device 時間差 /8 で求める推定値（launch latency を差し引く近似。厳密値ではない）
- 出力一致の検証（PR #2454 指摘）: 所要時間を比較する全腕（L0・L1・L2・L2S・D・b2b・tiny・H2D・件数走行）の出力を、計測窓の外で `run_tiled_f32` の参照出力（計測前に 1 回取得）または既知の期待値と bit 一致で確認し、不一致・非有限値は panic する（純関数 `verify_bit_identical`。CPU 単体テストあり）。全腕が同一カーネル選択・単一の連続 K ループのため bit 一致が成立する構造で、許容誤差は新設・変更していない。保証は「実行した反復の出力が参照と一致した」ことまでで、参照の数学的正しさ（CPU 参照との一致）は対象外。実施結果は `verify` 行として出力され `aggregate.py` が全腕の存在を検査する
- D2H は本番 `memory::readback` を 1 区間として測るだけ。宛先方式の帰属は #2107 の担当
- 追記（#4621）: `kernel_launches` の増分を `launch_tiled_f32_resident`／`launch_tiled_f32_resident_nt` の起動成功後にも置いた（`gemm_device` が経由するため）。#2109 の N=256 件数契約（`run_tiled_f32`・`gemm_fp32_strict` で 1）は経路が異なるため不変

## 4. v0.9.0..HEAD の差分の扱い

- `memory.rs`／`host_staging.rs`／`pool.rs`: 差分は #2299 の cfg ゲート化とドキュメント整理のみ（実行文の変更なし。本 PR で `git diff v0.9.0..origin/main` を確認）
- `gemm.rs`（+953 行）・`ops.rs`（+763 行）・`context_cache.rs`（+261 行）: 多くは cfg ゲートと新機能と見られるが、N=256 NN 経路の実行文への影響は未分類
- 未分類が残るため RULE.txt 4 に従い、GB10 セッションでは **HEAD path-patch の Layer A を必須の正式な突合相手として実施する**（RULE.txt 4。H5 は HEAD の matmul − L0 で判定し、registry =0.9.0 は ratio の分母・参考値のみ）。分類結果は本節へ追記する

## 5. 仮説

| ID | 仮説 | 帰属に使う区間 |
|---|---|---|
| H1 | 毎反復 H2D（入力が resident でない境界の非対称） | L2 h2d_a + h2d_b |
| H2 | launch と同期の往復 | launch_issue + (L2S kernel_wait − dev_kernel_b2b)。floor と照合 |
| H3 | D2H readback | L2S d2h |
| H4 | host 側 dispatch | L0 − L1、L1 − l2_sum |
| H5 | facade・autodiff・tape | HEAD path-patch Layer A matmul − L0 |
| H6 | checksum | 記録のみ |
| 補助 | teardown（drop 時の free・event 破棄）・cudarc 内部 | L2 teardown、E h2d_clone_drop − h2d_prealloc、nsys 補助診断（1a・判定に不使用）|

判定閾値（gap の 50% 以上で「支持」）などの詳細は
[`RULE.txt`](logs/cuda-gemm-small-launch-cost-2109/RULE.txt) を正とし、本節では複製しない。

## 6. 再実行しない既存実験

| 実験 | 判定 | 出典 |
|---|---|---|
| H2D pinned staging（#1585） | REJECT（既定 OFF 維持） | `docs/perf/cuda-h2d-pinned-staging.md` |
| per-call alloc の release threshold・同期割当（#1149） | 差し戻し確定 | `docs/perf/cuda-percall-alloc-pool-threshold-ab.md` §7 |
| 都度同期の除去（#1011／#1013） | 実装済み（readback 1 点へ集約） | `docs/perf/cuda-async-sync-removal-*.md`・`docs/backend-cuda-async-execution-design.md` |
| CUDA Graph step capture（#1350） | 中立・既定 OFF | `docs/backend-cuda-graph-step-capture-design.md` §5 |
| Stream-K・persistent・TMA Stage 1 | REJECT／調査済み | `loss-attribution-matrix.md` §5 |
| reuse フェーズ分解（N=1024〜4096。#1182／#1973） | 記録済み（N=256 は本件で新規計測） | `cuda-gemm-reuse-phase-breakdown.md` §12 |

## 7. 結果（GB10 実測。イシュー #3190）

### 7.1 有効系列（`gb10-r2/`。2026-10-21・再開分）

**系列の扱い: 有効**。`aggregate.py` の Layer B 先頭行融合への対応（融合 1 形だけを受理。fail-closed の検査は弱めていない。
規則は `logs/optin-ab-gb10-3190/RULE-reopen.txt` 1。事前登録のコミットは GB10 上の最初のログより前）を入れたうえで、空の別ディレクトリ
`logs/cuda-gemm-small-launch-cost-2109/gb10-r2/` に `orchestrate.sh` を 1 回だけ実行し（`RUN_NSYS=1`）、`aggregate.py` は **exit 0** で完走した
（`gb10-r2/aggregate.md`）。専有ゲートは全 30 run が PASS（load1 0.29〜0.85・GPU 0%。`gb10-r2/load_gate.log`）、checksum・件数は一致、nsys 補助診断は取得済み。
registry 腕は framework-compare の現行ピン `fandhe-ai =0.11.0`（RULE.txt の `=0.9.0` 表記との条件差。RULE 4 で record_only のため判定は不変）。

| 項目 | 値（5 run 中央値, µs） |
|---|---|
| HEAD path-patch reuse（AC-2） | 90.720 |
| candle fresh | 75.088 |
| gap（HEAD − candle。RULE 5 の分母） | 15.632 |
| registry 腕 reuse | 89.769（HEAD/registry = 1.011。record_only・RULE 4。「要調査・別 issue」） |
| L0 ops_total／L1 gemm_total／L2 l2_sum | 52.737／48.752／52.208 |
| Layer A（HEAD）iter_total／matmul | 90.425／56.216 |
| 床: host→kernel 往復（E tiny_roundtrip） | 6.096（L0 の 11.6%） |
| 床: device idle 推定 | 2.268（4.3%） |

| 仮説 | µs (min–max) | L0 比 | gap 比 | 判定（RULE 6） |
|---|---|---|---|---|
| H1 毎反復 H2D | 22.896 (22.448–23.248) | 43.4% | 146.5% | **支持** |
| H2 launch+同期の往復 | 3.948 (3.948–4.032) | 7.5% | 25.3% | 未確定 |
| H3 D2H readback | 25.056 (24.832–25.120) | 47.5% | 160.3% | **支持** |
| H4a host dispatch（L0−L1） | 4.144 (3.376–5.231) | 7.9% | 26.5% | 未確定 |
| H5 facade/tape | 3.625 (3.001–5.599) | 6.9% | 23.2% | 未確定 |
| H6 checksum | 33.696 | 63.9% | 215.6% | 記録のみ |

- 支配項は **L2 readback（25.408 µs・L0 比 48.2%・iter_total 比 28.1%）**、次いで h2d_a（11.984 µs）・h2d_b（10.880 µs）。launch 往復の床は 6.1 µs（L0 の 11.6%）で、
  H2 の推定（3.9 µs）は床の 64.8%（E tiny_roundtrip 比）にとどまる。reuse が candle fresh より遅い逆転は GB10 でも再現した（+15.6 µs）。
- 含意: N=256 の差は launch 往復より **入出力の転送（H1・H3）が L0 の約 9 割（43.4% + 47.5% = 90.9%）を占める**。gap への寄与は相手側の転送時間を測っていないため未分離。
  readback 宛先の変更（#3186 で N>=1024 は REJECT、N=256 は #3190 の補遺 B6 でも REJECT〈ratio 1.0475〉）では縮まらず、計測境界の対称化（入力の resident 化）が先に要る。
  #3214・#3259 の前提データとして使う（旧無効系列の参考値〈7.2〉とも同じ向き。値は今回の有効系列を使う）。
- 判定は RULE 6 の語彙（支持／未確定）のとおり。H1・H3 の「支持」は、各項が gap の 50% 以上を占めるという RULE 6 の閾値を満たした結果である（gap 比 146.5%・160.3%）。
  H2・H4・H5 は閾値未満で未確定（推定しない）。

### 7.2 履歴: 旧系列（`gb10/`。無効。イシュー #3190・2026-10-20）

**系列の扱い: RULE.txt 7 により「無効」（履歴。7.1 の有効系列で置き換えた）**。`orchestrate.sh` は完走し（`logs/cuda-gemm-small-launch-cost-2109/gb10/`。
専有ゲート全 run PASS〈load1 0.11〜0.30・GPU 0%〉・nsys 補助診断取得済み）、`aggregate.py` は exit 1 で止まった
（原因: `LogIntegrityError: layerB-run1 区間: キー集合が期待と不一致（欠落 [(128, 'L0', 'ops_total')]）`）。
原因は、`--nocapture` の `test ... ... ` 行末に最初の `DIAG2109` 行が融合し（`layerB-run*.log` の 6 行目）、
行頭アンカーのパーサーが n=128 の最初のレコードを読めないこと。5 run すべてで同一であり、計測値の欠損ではない。
一部 run の差し替えはしない（RULE.txt）ので、**下表は判定に使わない参考値**として併記する。
参考値は、融合行を改行で分離しただけの正規化コピー（`logs/cuda-gemm-small-launch-cost-2109/gb10-normalized-reference/`。
変換は `logs/optin-ab-gb10-3190/` の README に記載）に同じ `aggregate.py` を当てたもの。
registry 腕は framework-compare の現行ピン `fandhe-ai =0.11.0`（RULE.txt の `=0.9.0` 表記との条件差。RULE 4 で record_only のため判定は不変）。

| 項目 | 値（5 run 中央値, µs） |
|---|---|
| HEAD path-patch reuse（AC-2） | 90.065 |
| candle fresh | 75.865 |
| gap（HEAD − candle） | 14.200 |
| registry 腕 reuse | 91.816（HEAD/registry = 0.981） |
| L0 ops_total／L1 gemm_total／L2 l2_sum | 51.648／47.808／51.057 |
| 床: host→kernel 往復（E tiny_roundtrip） | 6.064（L0 の 11.7%） |
| 床: device idle 推定 | 2.284（4.4%） |

| 仮説 | µs | L0 比 | 方向（参考・RULE 判定ではない） |
|---|---|---|---|
| H1 毎反復 H2D | 23.120 | 44.8% | 支持 |
| H2 launch+同期の往復 | 3.916 | 7.6% | 未確定 |
| H3 D2H readback | 23.776 | 46.0% | 支持 |
| H4a host dispatch | 3.968 | 7.7% | 未確定 |
| H5 facade/tape | 5.840 | 11.3% | 未確定 |

- 支配項は **L2 readback（24.1 µs・L0 比 46.7%）**、次いで h2d_a／h2d_b（各 約 11〜12 µs）。launch 往復の床は 6.1 µs で、
  gap 14.2 µs のうち起動往復で説明できるのは小さい。reuse が candle fresh より遅い逆転は GB10 でも再現した（+14.2 µs）。
- 含意: N=256 の差は launch 往復より **入出力の転送（H1・H3）が L0 の約 9 割（H1+H3 は L0 の約 91%）を占める**。gap への寄与は相手側の転送時間を測っていないため未分離。readback 宛先の変更（#3186 で N>=1024 は REJECT、
  N=256 は #3190 の補遺 B6 でも REJECT〈ratio 1.0475〉）では縮まらず、計測境界の対称化（入力の resident 化）が先に要る。
  #3214・#3259 の前提データとして使う。
- 判定の厳密さ: 上表の「方向」は本系列が無効なため RULE 判定ではなく、採用判断に使わない（「支持」は参考値が仮説の向きに大きいという意味にとどまる）。再計測が必要なら別の空ディレクトリで
  `orchestrate.sh` を再実行し、`aggregate.py` 側の先頭行融合の扱いを直す（起票候補）。

## 8. 起票候補（列挙のみ。起票はユーザー承認後）

- 入力の resident 化による計測境界の対称化（H1 が支配的な場合。compare 側の設計判断を含む）
- Legacy stream での event tracking 無効化（`unsafe` を伴うため要承認）
- `teardown` 削減（drop 時の free・event 破棄。teardown が支配的な場合）
- ~~`aggregate.py` の Layer B パーサーが `--nocapture` の test 行末に融合した最初の `DIAG2109` 行を読めない問題の是正~~（#3190 再開分で是正済み。7.1）
- readback 宛先の再利用（#2108）・CUDA 推論 Graph capture（#2115）は既存 issue
