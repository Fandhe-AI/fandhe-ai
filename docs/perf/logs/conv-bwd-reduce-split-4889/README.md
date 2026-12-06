# conv 逆伝播の縮約段の dW 側・db 側の分離（#4889）の生データ

- 規則: `RULE.txt`（計測前に固定）。結果と解釈は `docs/metal-conv-backward-tape-resident-design.md` §9。
- 診断: `crates/backend-metal/src/conv_backward_wait_diag_tests_4871.rs` の `conv_bwd_reduce_split_4889_k{3,5,7}`
- ランナー: `scripts/bench/framework-compare/run_conv_bwd_reduce_split_metal_4889.sh`
- 集計: `scripts/bench/framework-compare/summarize_conv_bwd_reduce_split_4889.py`（出力は `summary-4889-macmini.md`）
- `macmini/`: 2026-12-06 の Mac mini（Apple M4）の生ログ。計測ツリーのリビジョンは `env_info-*.txt` の `rev_stamp_head`。
  ユーザー名・ホスト名・ホーム配下の絶対パスは収録していない（`grep` で 0 件を確認）。バイナリ・target は収録しない。
- 負荷ゲートは各 round の前後の ps ゲート（`ps_gate-*.log`）。Spotlight の収束はランナーが待つ（上限 20 分）。skipped ログは空。
