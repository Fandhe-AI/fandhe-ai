# strided GEMM のレジスタブロッキング（#4893）の生データ

- 規則: `RULE.txt`（計測前に単独コミット済み）。結果と解釈は `docs/metal-conv-backward-tape-resident-design.md` §11。
- 診断: `crates/backend-metal/src/conv_bwd_gemm_regblock_diag_tests_4893.rs`。bit 一致テスト: `gemm_regblock_real_device_tests_4893.rs`。
- `macmini/`: Mac mini（Apple M4）の生ログ（`results.jsonl`・`ps_gate.log`）と集計（`summary-4893-macmini.md`）。
  ユーザー名・ホスト名・ホーム配下の絶対パスは収録していない。5 round・偶数 round は腕の順序を反転・各 round 前後に ps ゲート。
