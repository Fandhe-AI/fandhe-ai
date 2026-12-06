# 常駐 conv 逆伝播の GPU 内訳（現行の経路。#4921）の生データ

- 規則: `RULE.txt`（計測前に固定。RULE-4871 は不変）。結果と解釈は `docs/metal-conv-backward-tape-resident-design.md` §14。
- 診断: `crates/backend-metal/src/conv_backward_wait_diag_tests_4871.rs`（`conv_bwd_wait_4921_k{3,5,7}`）
- ランナー: `scripts/bench/framework-compare/run_conv_bwd_wait_split_metal_4921.sh`
- 集計: `scripts/bench/framework-compare/summarize_conv_bwd_wait_split_4921.py`（出力は `summary-4921-macmini.md`。テストは `_test.py`）
- `macmini/`: 2026-12-06 の Mac mini（Apple M4）の生ログ。計測ツリーのリビジョンは `env_info-*.txt` の `rev_stamp_head`。
  ユーザー名・ホスト名・ホーム配下の絶対パスは収録していない（`grep` で 0 件を確認）。バイナリ・target・ビルドログは収録しない。
- 負荷ゲートは各 round の前後の ps ゲート（`ps_gate-*.log`）。全 round で通過し、`skipped-*.log` は空。
