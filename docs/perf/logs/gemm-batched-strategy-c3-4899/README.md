# gemm_batched の戦略選択（C3 形ごと・イシュー #4899）

C3 conv1d の `gemm_batched` 9 形について、戦略（`PerGemmParallel`／`BatchParallel`）・SME 選択・時間を Mac mini で記録する。解釈は `docs/perf/train-c3-step-breakdown.md` §15.6。

| ファイル | 内容 |
| --- | --- |
| `RULE.txt` | 計測前に固定した手順・ゲート・見込みの算出規則（sha256 は env_info に記録） |
| `macmini/` | 匿名化した生データ・ゲートのログ・env_info（計測した場合のみ） |
| `summary-4899-macmini.md` | 形ごとの集計（計測した場合のみ） |

診断本体: `crates/backend-cpu/src/ops_batch_strategy_c3_diag_tests.rs`。ランナー: `scripts/bench/framework-compare/run_gemm_batched_strategy_c3_4899.sh`。
