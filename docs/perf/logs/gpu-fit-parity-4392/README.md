# GPU の fit parity（親 #4392）の事前登録・実測ログ置き場

決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§12・§17 に従い、GPU の `fit`（`Sequential::fit_on` 系）が
CPU の `fit`・同一デバイスの Tape 参照と一致することを実機で測るための合否基準（事前登録）と実測ログを置く。

| ファイル・ディレクトリ | 担当 issue | 内容 |
|---|---|---|
| `RULE-mlp-4393.txt` | #4393 | MLP の合否基準（実機の実測値を含まない。固定後に変更しない） |
| `RULE-cnn-transformer-4523.txt` | #4523 | CNN・Transformer の合否基準（実機の実測値を含まない。固定後に変更しない） |
| `metal-*/`・`cuda-*/`（予定） | #4394（Metal）・#4395（CUDA） | RULE を固定した後に取る実測ログ（機材ごとのサブディレクトリ） |

- RULE を固定してから測る。測った後に RULE を書き換えて合否を変えない（事後に基準を選ばない）。
- 実機値は RULE に書かない。実測ログは別ディレクトリに置く。
