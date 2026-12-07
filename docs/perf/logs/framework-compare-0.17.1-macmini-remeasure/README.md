# 0.17.1 の 6 フレームワーク同席計測 — Mac mini（Apple M4）

**状態: 判定記録済み（計測 5/5・5 run 中央値の集計・判定一覧とスコアボードの生成）。** crates.io `fandhe-ai =0.17.1`（framework-compare のピンは #4950。0.17.1 は 2026-12-07 公開・タグ `v0.17.1` = `4b171afc3`）を Mac mini（Apple M4）の系列 B で 5 ラウンド測り直した収録物（#4954）と計測キット。
RULE は `RULE.txt` で固定済み（#4953。計測 SHA `96ac014a10d078ddc8a83d2458057105729faa63`〈#4952 のマージ〉）。判定一覧（`gen_0171.py`・`check_0171.py`・`gen_0171.out`）と HTML は `../framework-compare-0.17.1-remeasure/scoreboard/` に置いた（下の「スコアボード」節。Artifact は 2026-12-07 に公開）。数値は判定一覧・tally の範囲で書く。
GB10 は `../framework-compare-0.17.1-remeasure/` で行った。
このキットに対応する Issue はまだ起票していない。ロック owner などの識別子は Issue 番号の代わりに `fc0171-mac`（Mac mini）・`fc0171-gb10`（GB10）を使う（Issue を起票したら所有者の判断で置き換える）。

## 計測の事実（収録物で確認済み）

- 系列: 2026-12-07T13:37:17Z〜13:45:33Z（`env/env_info_before.txt`〜`loop-macmini.log` の `series rc=0`）。`loop-macmini.log` が `ALL-DONE completed=5/5`、終了時にロックを解放。
- 他ジョブゲート: 各 round で `gate=pass threshold=3.0`、`foreign-before`・`foreign-after` とも clean。round 4・5 だけ前ゲートで 30 秒待った（どちらも 1 回目の foreign 判定は CLEAN だったが load1 が閾値以上だったため。`macmini-series-b/foreign-gate/r4-before-a1.txt`・`r5-before-a1.txt`・`macmini-series-b/gate.log`）。
- 環境変数検査: 5 round とも `fandhe_ai_env=none`・`rayon_num_threads_env=none`（`run*/env_guard.txt`）。計測ツリーの指紋は系列の前後で一致（`env/tree-fingerprint-*.txt`）。
- venv: `venv-torch`・`venv-tf` の freeze は 0.15.0 の収録と byte 一致（系列の前 `loop-macmini.log` の `venv-preflight`・計測後 `env/freeze-cmp.txt`）。
- skipped: 5 round とも bench-burn gemm metal N=512／1024／2048／4096 fresh の 4 件だけ（`MEASURE_ERROR: gemm checksum is degenerate`。RULE の許容と同じ）。
- 計測 SHA: `rev-stamp.txt` は 5 round とも `96ac014a1…`（RULE と一致）。
- 同一性検査: `aggregate/check_identity.py`（0.15.0 の同名版から版の文字列を 0.17.1 に変えたもの）が rc=0。行数は Rust 48・Python 32（5 run とも）。

## 5 run 中央値の集計

`aggregate/median_rounds.py`（0.15.0 の同名版と byte 一致）で run1..5 から、セルごとに `median_s` の中央値 round の行を選んで 1 本にした（全セルで 5 run 揃い。2 回実行して byte 一致）。判定・勝敗・集計表は含まない（下の「スコアボード」節）。

| ファイル | セル数 | sha256 |
|---|---|---|
| `macmini-series-b/results-macmini-0.17.1-median5.jsonl` | 48 | `77d662441155dc84a9cead6050bdbeee53c7d34c016e0bf8898cbf3b1c43a962` |
| `macmini-series-b/results-macmini-py-0.17.1-median5.jsonl` | 32 | `f6aa54a00661dbfe30219c6047948948d1bf910749a977f92cadbb00c685967f` |

スクリプトの sha256: `aggregate/check_identity.py` は `c891a6e4e0f9be68d8782561cc9a8d00f28d720f52c51a87abae0ac7fc159c6a`、`aggregate/median_rounds.py` は `8b74f22339ee94a280617a209214134f6c55698eb86ef01bae3f9d657724306f`（どちらも RULE 固定時のキットのまま）。

再現（本ディレクトリで）:

```bash
PIN=96ac014a10d078ddc8a83d2458057105729faa63; M=macmini-series-b
python3 -I aggregate/check_identity.py $PIN results-macmini-0.17.1.jsonl=48,results-macmini-py-0.17.1.jsonl=32 $M/run{1..5}
python3 -I aggregate/median_rounds.py $M/results-macmini-0.17.1-median5.jsonl $M/run{1..5}/results-macmini-0.17.1.jsonl
python3 -I aggregate/median_rounds.py $M/results-macmini-py-0.17.1-median5.jsonl $M/run{1..5}/results-macmini-py-0.17.1.jsonl
sha256sum -c SHA256SUMS
```

## スコアボード（判定記録）

両機体を合わせた 27 セルの判定一覧とスコアボードは `../framework-compare-0.17.1-remeasure/scoreboard/` にある（生成器・検査器・再現手順・tally は同ディレクトリの README の「スコアボード」節）。
本ディレクトリの `macmini-series-b/` の run1..5 と `*-median5.jsonl` が入力で、Mac mini の 13 行は 1 位 9・僅差 2・負け 2（0.15.0 は 8・3・2）。区分が変わったのは infer Metal（僅差 0.97 → 1 位 1.00）だけ。Mac mini の計測条件（各ラウンドの前の他ジョブゲート。CLEAN かつ load1<3.0 を 30 秒間隔・最大 30 分待つ）は `scoreboard/gen_args.txt` に実測値から書いた。
0.15.0→0.17.1 の差には、ライブラリの変更（27 セルの経路の名前つき既定は同じ。実装の変更はある）と計測日の負荷の揺れが含まれる（前版比は表示のみ）。Mac mini は 0.15.0 と同じ計測専用の Mac mini（機体名は `Apple M4` の完全一致で検査）で、同じゲートで測った。

以降の節は計測前に書いた計測キットの説明（0.15.0 からの変更・手順・自己テスト）である。

## 目的と承認

0.17.1 の `fandhe-ai` で、framework-compare の 27 セル（GEMM・MLP の学習／推論。conv は対象外。Mac mini は 13 セル・GB10 は 14 セル）を、0.15.0 と同じ方法で測り直す。

所有者の承認（いずれも 2026-12-07・チャットでの明示的な指示）:

1. **測り直す**。原文「最新の値に更新してください」。同日の #4950（ピンを `=0.15.0` から `=0.17.1` に上げる PR）の時点では、確認の結果「ピン更新だけ（27 セルは測り直さない）」が選ばれていた。この指示はそれを**上書きする**（ピン更新だけの扱いは取り消し、0.17.1 で 27 セルを測り直す）。
2. **venv は作り直す**。事前確認で、両機体とも 0.15.0 の計測に使った venv・`bench_py.py`・`~/work` の作業物が残っていなかった。そこで選んだのは「同じ版で作り直す」で、0.15.0 の記録（`../framework-compare-0.15.0-macmini-remeasure/env/` と `../framework-compare-0.15.0-remeasure/env/`）の freeze と**バイト一致**することを計測の前に確かめて、同一性を担保する（一致しなければ測らず止まる）。場所は 0.15.0 の記録と同じ（Mac mini は `<home>/work/venv4168.noindex/venv-torch`・`venv-tf`、GB10 は `~/work/.venv-bench`）。venv の再構築は別作業。
3. **GB10 は「この機体で測る。同一機体は未確認と記録に書く」**（GB10 側の承認。詳細は GB10 側の README）。Mac mini は機体を `Apple M4` の完全一致で検査する（0.15.0 と同じ）。

## 0.15.0 からの変更

写し元は `../framework-compare-0.15.0-macmini-remeasure/` の道具一式（`scripts/`・`collect.sh`・`aggregate/`）。判定式・閾値・N=5・期待行数（Rust 48・Python 32・skipped は burn Metal gemm N=512〜4096 fresh の 4 件だけ）・`bench_py.py` の sha256（`9fd2c08f…`）・機体検査（`Apple M4` の完全一致）・系列 B（系列 A は行わず、ノイズ帯は na）・他ジョブゲート（`foreign_job_gate.py`・`ab_foreign_gate.sh` の sha256 固定と、各ラウンド前の CLEAN かつ load1<3.0〔30 秒間隔・最大 30 分〕、後の FOREIGN 判定）・環境変数の検査（`FANDHE_AI_*`・`RAYON_NUM_THREADS` の拒否）は変えない。

| # | 変更 | 場所 |
|---|---|---|
| 版 | ラベル・出力先・ファイル名の 0150 → 0171、`tree.txt` のピン検査を `fandhe-ai v0.17.1$` に、ロック owner の形式を `fc0171-mac rel-0.17.1 <UTC>` に（0.15.0 は `#4177 rel-0.15.0`）。前版の参照（venv の freeze・回帰の入力）は 0.14.0 から 0.15.0 の収録に付け替えた | 全ファイル |
| 1 | **漏れ検査に固定名を足した**。`mask_lib.sh` の `leak_count` が、実行時に取れないアカウント名・SSH 別名・launchd ラベル 5 件（`fixed_leak_names`。大文字小文字を区別しない部分一致）も探す。名前は断片の連結で作り、キットのファイルに素で書かない。自己テストで、検出・大文字・キット自身に素の名前が無いことを検査する | `scripts/mask_lib.sh`・`scripts/self-test.sh` |
| 2 | **前版参照**。`venv_preflight.sh`・`collect.sh` の freeze の参照先を 0.15.0 の収録（`env/pip-freeze-venv-{torch,tf}.txt`）にした | `scripts/venv_preflight.sh`・`collect.sh` |
| 3 | 集計（5 run の中央値・同一性検査） | `aggregate/` |

スコアボードの生成・検査（`gen_0171.py` ほか）は GB10 側のディレクトリ `../framework-compare-0.17.1-remeasure/scoreboard/` に置く（0.15.0 と同じ配置）。

**意図して 0.15.0 の文字列を残している箇所**: スクリプト冒頭のコメント（写し元・変更点の説明）、run の `bench-fandhe が 0.15.0 から変わっている` のメッセージ（`bench-fandhe` を 0.15.0 から変えない前提の検査）、`venv_preflight.sh`・`collect.sh` が参照する 0.15.0 の収録 freeze。

## 0.17.1 の既定（RULE で固定する。環境変数では変えない）

0.15.0 の「SME 既定 ON（SME small sched ON）・Metal STEEL large-N」を土台に、0.16.0・0.17.0・0.17.1 での既定の変更を RULE に列挙する（コードで確かめた結果は RULE の「既定設定」の節）。jpw1（aarch64 Linux 限定）と CUDA の Graph は GB10 側。環境変数で既定を変えないことは `env_guard.sh` が担保する。

## 手順（機体側）

計測用のアカウントは開発用の別アカウントで、rustup は `$HOME/.cargo/bin` にある。系列を起動するシェルで `export PATH="$HOME/.cargo/bin:$PATH"` を先に実行する（スクリプトは PATH を足さない）。系列ディレクトリは `D=<home>/work/fc-0171`、`bench_py.py` は `${D}/py/bench_py.py`。

1. 計測 SHA は、このキットの PR のマージ後の main（RULE の PR で書き込む）。その SHA で clone し、`.rev-stamp`（40 桁 1 行）を作る。`ROOT` はその clone。
2. 比較相手の venv: `<home>/work/venv4168.noindex/`（直下に `venv-torch`・`venv-tf`）を **`PY_VENV_DIR`** に指定する（既定は `D`）。
3. 事前検査: `bash scripts/venv_preflight.sh macmini "${PY_VENV_DIR}"`（rc=0 かつ `torch identical`・`tf identical`）。スクリプトを平置きした場合は `FREEZE_REF_DIR` に 0.15.0 の `env/` を指す。
4. 作業ディレクトリ `D` に `py/bench_py.py` を置く（sha256 は run ごとに照合）。dry-run の前に実機ロックを取る（`mkdir ~/work/.fandhe-hw-lock` が成功したときだけ、`owner` に `fc0171-mac rel-0.17.1 <UTC>`〈`date -u +%FT%TZ`〉を 1 行で書く。`mkdir` が失敗したら他のジョブが使用中なので待つ）。
5. dry-run: `BUILD_ONLY` ではなく 1 round を通して rc=0・行数（Rust 48・Python 32・skipped 4）を確かめる（結果の値は見ない・残さない）。終わったら owner が自分のものであることを確かめてからロックを外す（`rm -rf ~/work/.fandhe-hw-lock`）。
6. 系列（bash 3.2・`setsid` なし。`ROOT`・`D`・`EXPECT_SHA`・任意の `PY_VENV_DIR` を export。ロックは新しい時刻の owner で取り直し、その owner を引数に渡す）:

   ```bash
   (nohup bash "<ROOT>/docs/perf/logs/framework-compare-0.17.1-macmini-remeasure/scripts/macmini-0171-series.sh" "<ロックの owner>" > "${D}/loop-macmini.log" 2>&1 < /dev/null &)
   ```

   実行は `zsh -lc` で包み（ログインシェルの PATH で `uv` を解決する。0.15.0 の RULE と同じ）、`nohup` で切り離す。`venv_preflight.sh` も同じくログインシェルで実行する（非ログインシェルでは `uv` が PATH に無く rc 1 になる）。

   `loop-macmini.log` に `ALL-DONE completed=5/5` が出たものだけを採る。`SERIES-ABORTED`・`GATE-TIMEOUT`・`GATE-INVALID` で打ち切ったら報告して止める（再開・取り直しは別判断で、別名の RULE）。系列のロックは `macmini-0171-series.sh` が終了時（打ち切り・失敗を含む）に自動で外す（owner が引数と一致するときだけ）。
7. 収録（clone の本ディレクトリで。`SERIES_DIR=${D}/macmini-0171b`・`LOOP_LOG=${D}/loop-macmini.log`・`ENV_SERIES_DIR=${D}/env-series`）:

   ```bash
   SERIES_DIR=... LOOP_LOG=... ENV_SERIES_DIR=... PY_VENV_DIR=... bash collect.sh
   ```

   rc=0 なら漏れ 0 件・`SHA256SUMS` 生成済みで、freeze は 0.15.0 と byte 一致（`env/freeze-cmp.txt`）。rc=5 は収録完了だが計測後の freeze が不一致（所有者へ報告）。

## 自己テスト

```bash
bash scripts/self-test.sh      # rc=0 なら全件通過。実機・Mac なしでも Linux で動く（python3・sysctl・sleep・uv をモック）
shellcheck -s bash -S warning -x scripts/*.sh collect.sh
python3 -I aggregate/check_identity.py --self-test
```

ゲートのラッパーの判定分岐（CLEAN／FOREIGN／FOREIGN の後に CLEAN／load1 超過／ゲート自身の失敗 3 種／load1 取得不可／タイムアウトの待ち回数／sha256 不一致・欠落・相対パス・出力ディレクトリ既存）、マスクの語境界、固定名の漏れ検査、環境変数検査、venv の freeze 検査、`SHA256SUMS` を検査する。
ラッパーの固定値が #4168 の `RULE.txt` の値と一致することも見る。

## ファイル

| パス | 内容 |
|---|---|
| `scripts/macmini-0171-series.sh` | 起動役（owner 形式検査・環境変数検査・venv 事前検査・env 記録・ロック解放） |
| `scripts/macmini-0171b-loop.sh` | 系列 B（他ジョブゲートつき） |
| `scripts/macmini-run-0171.sh` | 1 round |
| `scripts/foreign_gate_wrapper.sh` | 他ジョブゲートの薄いラッパー（Mac mini 側のみ） |
| `scripts/env_guard.sh`・`venv_preflight.sh`・`mask_lib.sh`・`self-test.sh` | 両機体で同一内容（GB10 側ディレクトリにも同じものがある） |
| `collect.sh` | 収録 |
| `aggregate/` | 5 run の中央値・同一性検査 |

## 未解決・申し送り

- `RULE.txt`（別 PR）に、道具の sha256（上のスクリプト群と、固定済みの `foreign_job_gate.py`・`ab_foreign_gate.sh`）と既定設定の文言を書き込む。0.15.0 の RULE との差は版・前版参照・既定設定の文言と、承認の記録だけにする。計測 SHA は、キットの PR のマージ後の main を RULE の PR で書き込む。
- `venv4168.noindex` の中身の配置（直下に `venv-torch`・`venv-tf`）はこの PR では確認していない（機体側で `venv_preflight.sh` を当てて確かめる）。
- 0.15.0 → 0.17.1 の差には、既定の変更と計測日の負荷の揺れが含まれる。スコアボードの注記に書く。

## 運用メモ・既知の制限

- **打ち切り後の再実行**: 他ジョブゲートの出力ディレクトリ `${D}/macmini-0171b/foreign-gate/` は、`fg_require` が既存を拒否する（差し替え禁止）。そのため、打ち切った系列と同じ `D` で `macmini-0171-series.sh` を再実行すると `FOREIGN-GATE PRECHECK FAILED` で止まる。これは意図した動きで、打ち切り系列は採らず、再実行（取り直し）の判断は所有者が行い、その場合は新しい `D`（別名の RULE）を使う。self-test が確認している。
- **env_info の環境変数検査**: `env_info_before.txt`／`env_info_after.txt` は、それぞれの時点で `env_guard_check` を呼び直した結果を書く（`env_guard_checked_at=` の行つき）。
- **マスクの既知の制限**: ユーザー名が `home`・`user`・`node` のような語のとき、置換先（`<home>`・`<user>`・`<metal-node>`）の中身と衝突して `<<user>>` のようになりうる。漏れは残さない側（fail-closed）なので直さず許容する。
- **固定名の漏れ検査はマスクしない**: 収録物に固定名が残っていれば `collect.sh` は rc 1 で止まる（何も収録しない）。他ジョブゲートの出力（プロセス名）に当たる可能性があるため、止まったときは該当の生ログを所有者が確認してから対処する。
