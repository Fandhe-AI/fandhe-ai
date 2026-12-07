# 0.17.1 の 6 フレームワーク同席計測 — GB10（DGX Spark）

**状態: 道具のみ（RULE 未固定・未計測）。** crates.io `fandhe-ai =0.17.1`（framework-compare のピンは #4950 で更新済み。0.17.1 は 2026-12-07 公開・タグ `v0.17.1` = `4b171afc3`）を GB10 で 5 ラウンド測り直すための計測キット。
実測値・判定・`RULE.txt` はまだ無い。`RULE.txt` は別 PR（キットの次）で道具の sha256 と既定設定の文言を固定する（0.15.0 の「道具 #4306 → RULE #4307」と同じ分離）。計測 SHA は、このキットの PR のマージ後の main とし、RULE の PR で書き込む（0.15.0 と同じ）。
Mac mini は `../framework-compare-0.17.1-macmini-remeasure/` で行う。計測の実行と値の確認はこの PR の範囲外。
このキットに対応する Issue はまだ起票していない。ロック owner などの識別子は Issue 番号の代わりに `fc0171-gb10`（GB10）・`fc0171-mac`（Mac mini）を使う（Issue を起票したら所有者の判断で置き換える）。

## 目的と承認

0.17.1 の `fandhe-ai` で、framework-compare の 27 セル（GEMM・MLP の学習／推論。conv は対象外。GB10 は 14 セル・Mac mini は 13 セル）を、0.15.0 と同じ方法で測り直す。

所有者の承認（いずれも 2026-12-07・チャットでの明示的な指示）:

1. **測り直す**。原文「最新の値に更新してください」。同日の #4950（ピンを `=0.15.0` から `=0.17.1` に上げる PR）の時点では、確認の結果「ピン更新だけ（27 セルは測り直さない）」が選ばれていた。この指示はそれを**上書きする**（ピン更新だけの扱いは取り消し、0.17.1 で 27 セルを測り直す）。
2. **venv は作り直す**。事前確認で、両機体とも 0.15.0 の計測に使った venv・`bench_py.py`・`~/work` の作業物が残っていなかった。そこで選んだのは「同じ版で作り直す」で、0.15.0 の記録（`../framework-compare-0.15.0-remeasure/env/` と `../framework-compare-0.15.0-macmini-remeasure/env/`）の freeze と**バイト一致**することを計測の前に確かめて、同一性を担保する（一致しなければ測らず止まる）。場所は 0.15.0 の記録と同じ（GB10 は `~/work/.venv-bench`、Mac mini は `<home>/work/venv4168.noindex/venv-torch`・`venv-tf`）。venv の再構築は別作業。
3. **GB10 は「この機体で測る。同一機体は未確認と記録に書く」**。今回の GB10 が 0.15.0 の計測と同じ機体かどうかは確かめられていない。0.15.0 → 0.17.1 の差には、機体の違いが入りうる（入っていないとも言えない）。スコアボードの注記にも書く。

## 0.15.0 からの変更

写し元は `../framework-compare-0.15.0-remeasure/` の道具一式（`scripts/`・`collect.sh`・`aggregate/`・`scoreboard/` の生成・検査スクリプト）。判定式・閾値・N=5・期待行数（stage1 112・stage2 8・stage3 28・skipped 0）・`bench_py.py` の sha256（`9fd2c08f…`）・専有ゲート（load1<1.0 かつ GPU 0% を 3 サンプル連続・30 秒間隔・最大 30 分、系列の前と各 round の前に compute プロセス 0 件）・環境変数の検査（`FANDHE_AI_*`・`RAYON_NUM_THREADS` の拒否）は変えない。GB10 に他ジョブゲートは足さない。

| # | 変更 | 場所 |
|---|---|---|
| 版 | ラベル・出力先（`~/work/dgx-0171-logs`）・ファイル名の 0150 → 0171、`tree.txt` のピン検査を `fandhe-ai v0.17.1$` に、ロック owner の正規表現を `fc0171-gb10 rel-0\.17\.1 <UTC>` に（0.15.0 は `#4178 rel-0\.15\.0`）。前版の参照（venv の freeze・前版比・回帰の入力）は 0.14.0 から 0.15.0 の収録に付け替えた | 全ファイル |
| 1 | **漏れ検査に固定名を足した**。`mask_lib.sh` の `leak_count` が、実行時に取れないアカウント名・SSH 別名・launchd ラベル 5 件（`fixed_leak_names`。大文字小文字を区別しない部分一致）も探す。名前は断片の連結で作り、キットのファイルに素で書かない。自己テストで、検出・大文字・キット自身に素の名前が無いことを検査する | `scripts/mask_lib.sh`・`scripts/self-test.sh` |
| 2 | **前版参照**。`venv_preflight.sh`・`collect.sh` の freeze の参照先と、`scoreboard/run_0171.sh` の前版入力（5 本と `gen_0150.out` の sha256）を 0.15.0 の収録にした | `scripts/venv_preflight.sh`・`collect.sh`・`scoreboard/run_0171.sh` |
| 3 | **スコアボードの生成・検査** `scoreboard/{gen_0171.py,check_0171.py,run_0171.sh,style.css}`。`gen_0150.py` の派生で、`run_0171.sh` が判定関数 7 本（load・key・index・metric・better・paired_ratio・judge）の `gen_0150.py` との字句一致（ast）と、0.15.0 の入力に対する判定一覧の `gen_0150.out` との byte 一致（回帰）を確かめる（0.15.0 が `gen_0140.py`・`gen_0140.out` に対して行ったのと同型） | `scoreboard/` |
| 4 | 集計（5 run の中央値・同一性検査） | `aggregate/` |

`body_0171.html`（スコアボードの本文）・`gen_args.txt`・`unreached_0171.tsv` は実測値に依存するため置かない（計測後に別 PR で書く）。

**意図して 0.15.0 の文字列を残している箇所**: スクリプト冒頭のコメント（写し元・変更点の説明）、run の `bench-fandhe が 0.15.0 から変わっている` のメッセージ、`venv_preflight.sh`・`collect.sh` が参照する 0.15.0 の収録 freeze、`scoreboard/` の前版（0.15.0）の入力。

## 0.17.1 の既定（RULE で固定する。環境変数では変えない）

0.15.0 の「SME ON・jpw1・CUDA 推論 Graph 既定 ON・STEEL」を土台に、0.16.0・0.17.0・0.17.1 での既定の変更を RULE に列挙する（コードで確かめた結果は RULE の「既定設定」の節）。環境変数で既定を変えないことは `env_guard.sh` が担保する。GB10 は SME 非搭載で CPU は NEON のまま。

## 手順（機体側）

1. 計測 SHA は、このキットの PR のマージ後の main（RULE の PR で書き込む）。その SHA で clone し、`.rev-stamp`（40 桁 1 行）を作る。`ROOT` はその clone。
2. 事前検査: `bash scripts/venv_preflight.sh gb10 "${HOME}/work/.venv-bench"`（rc=0 かつ `bench identical`）。スクリプトを平置きした場合は `FREEZE_REF_DIR` に 0.15.0 の `env/` を指す。
3. `~/work/bench_py.py`（sha256 は run ごとに照合）を置く。
4. dry-run の前に実機ロックを取る（`mkdir ~/work/.fandhe-hw-lock` が成功したときだけ、`owner` に `fc0171-gb10 rel-0.17.1 <UTC>`〈`date -u +%FT%TZ`〉を 1 行で書く。`mkdir` が失敗したら他のジョブが使用中なので待つ）。`dgx-run-0171.sh` は owner がこの形式でないと計測前に止まる。
5. dry-run（ロックを持ったまま `dgx-run-0171.sh` で 1 round を通して rc=0・行数 112／8／28・skipped 0。値は見ない・残さない）。終わったら owner が自分のものであることを確かめてからロックを外す（`rm -rf ~/work/.fandhe-hw-lock`）。
6. 系列:

   ```bash
   mkdir -p ~/work/dgx-0171-logs
   ROOT=<clone> EXPECT_SHA=<計測 SHA> setsid nohup bash <clone>/docs/perf/logs/framework-compare-0.17.1-remeasure/scripts/dgx-0171-loop.sh > ~/work/dgx-0171-logs/loop.log 2>&1 &
   ```

   `loop.log` に `ALL-DONE completed=5/5` が出たものだけを採る。`SERIES-ABORTED` で打ち切ったら報告して止める（取り直しは別名の RULE）。系列のロックは `dgx-0171-loop.sh` が終了時（打ち切り・失敗を含む）に自動で外す（owner が `fc0171-gb10 rel-0.17.1 ` で始まるときだけ。`lock-released` が出る）。
7. 収録（clone の本ディレクトリで）: `SERIES_DIR=~/work/dgx-0171-logs bash collect.sh`。rc=0 なら漏れ 0 件・`SHA256SUMS` 生成済みで、freeze は 0.15.0 と byte 一致（`env/freeze-cmp.txt`）。rc=5 は収録完了だが計測後の freeze が不一致（所有者へ報告）。
8. 集計・スコアボード: `aggregate/` で 5 run の中央値を作り（`check_identity.py` で同一性を確かめる）、`scoreboard/run_0171.sh` で判定一覧と HTML を作る（別 PR）。

## 自己テスト

```bash
bash scripts/self-test.sh      # rc=0 なら全件通過。実機なしでも Linux で動く
shellcheck -s bash -S warning -x scripts/*.sh collect.sh
python3 -I aggregate/check_identity.py --self-test
```

環境変数検査・マスクの語境界・固定名の漏れ検査・venv の freeze 検査（macmini・gb10 の両形式）・`SHA256SUMS` を検査する（Mac mini 側のディレクトリと同一ファイル。他ジョブゲートの検査は `foreign_gate_wrapper.sh` が無いためこちらでは飛ばす）。

## ファイル

| パス | 内容 |
|---|---|
| `scripts/dgx-0171-loop.sh` | 5 ラウンドのループ（専有ゲート・環境変数検査・venv 事前検査・ロック解除） |
| `scripts/dgx-run-0171.sh` | 1 round |
| `scripts/env_guard.sh`・`venv_preflight.sh`・`mask_lib.sh`・`self-test.sh` | Mac mini 側ディレクトリと同一内容 |
| `collect.sh` | 収録 |
| `aggregate/` | 5 run の中央値・同一性検査 |
| `scoreboard/` | 判定一覧・HTML の生成と検査（本文・引数・理由表は計測後） |

## 未解決・申し送り

- `RULE.txt`（別 PR）に、道具の sha256 と既定設定の文言を書き込む。0.15.0 の RULE との差は版・前版参照・既定設定の文言と、承認の記録だけにする。計測 SHA は、キットの PR のマージ後の main を RULE の PR で書き込む（この PR の時点では確定できない）。
- GB10 が 0.15.0 の計測と同じ機体かは未確認（上の承認 3）。機体の識別（`env_info.txt` の GPU 名・driver）は run ごとに残る。
- 0.15.0 → 0.17.1 の差には、既定の変更・機体の違いの可能性・計測日の負荷の揺れが含まれる。スコアボードの注記に書く。
- `scoreboard/gen_0171.py` の分類保留セルの表示は 0.15.0 の引き継ぎを前提にした文言を含む。計測後に `unreached_0171.tsv` を書くときに、0.15.0 の `unreached_0150.tsv` と突き合わせる。

## 運用メモ・既知の制限

- **打ち切り後の再実行**: `~/work/dgx-0171-logs` は系列のログ置き場で、同じ場所へ重ねて回すと run のログが混ざる。打ち切り系列は採らず、再実行（取り直し）の判断は所有者が行い、新しいログ置き場（別名の RULE）を使う。
- **マスクの既知の制限**: ユーザー名が `home`・`user`・`node` のような語のとき、置換先（`<home>`・`<user>`・`<cuda-node>`）の中身と衝突して `<<user>>` のようになりうる。漏れは残さない側（fail-closed）なので直さず許容する。
- **固定名の漏れ検査はマスクしない**: 収録物に固定名が残っていれば `collect.sh` は rc 1 で止まる（何も収録しない）。止まったときは、該当の生ログを所有者が確認してから対処する。
