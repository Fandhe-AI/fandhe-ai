# conv 順伝播の常駐経路 A/B（#4918）の生データ

- 規則: `RULE.txt`（計測前に固定。sha256 を `env_info` の `rule_sha256` へ記録）。結果と結論は `docs/metal-conv-backward-tape-resident-design.md` §10.3。
- 診断: `crates/backend-metal/src/conv_fwd_resident_ab_diag_tests_4918.rs`（`conv_fwd_resident_ab_4918_k{3,5,7}`）
- ランナー: `scripts/bench/framework-compare/run_conv_fwd_resident_ab_metal_4918.sh`
- 集計: `scripts/bench/framework-compare/summarize_conv_fwd_resident_ab_4918.py`（出力は `summary-4918-macmini.md`。テストは `_test.py`）
- `macmini/`: 2026-12-06 の Mac mini（Apple M4）の生ログ。計測ツリーは `env_info-*.txt` の `rev_stamp_head`。
  ユーザー名・ホスト名・ホーム配下の絶対パスは収録していない（`grep` で 0 件を確認）。バイナリ・target・ビルドログは収録しない。
  負荷ゲートは各 round の前後の ps ゲート（`ps_gate-*.log`）。全 round で通過し、`skipped-*.log` は空。
- `train-step/`: ADOPT 後の C3 学習 1 step（Metal・層 0 と層 A）の切り替え前後の記録。`PROCEDURE.txt` は計測前に固定。
  `before-*`・`after-*` は各リビジョンの生ログ、`summary-metal.txt` は `summarize_breakdown_c3_4833.py` の出力。判定には使わない。
