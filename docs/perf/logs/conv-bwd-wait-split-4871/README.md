# conv 逆伝播の読み戻し待ちの分解（#4871）の生データ

- 規則: `RULE.txt`（計測前に固定）。結果と解釈は `docs/metal-conv-backward-tape-resident-design.md` §7。
- 診断: `crates/backend-metal/src/conv_backward_wait_diag_tests_4871.rs`
- ランナー: `scripts/bench/framework-compare/run_conv_bwd_wait_split_metal_4871.sh`
- 集計: `scripts/bench/framework-compare/summarize_conv_bwd_wait_split_4871.py`（出力は `summary-4871-macmini.md`）
- `macmini/`: 2026-12-06 の Mac mini（Apple M4）の生ログ。計測ツリーのリビジョンは `env_info-*.txt` の `rev_stamp_head`。
  ユーザー名・ホスト名・ホーム配下の絶対パスは収録していない（`grep` で 0 件を確認）。バイナリ・target は収録しない。
- 負荷ゲートは各 round の前後の ps ゲート（`ps_gate-*.log`）。Spotlight の収束待ちは別に行わず、ゲートログの上位プロセスで記録した。
