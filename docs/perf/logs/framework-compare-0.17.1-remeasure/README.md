# 0.17.1 の 6 フレームワーク同席計測 — GB10（DGX Spark）

**状態: 判定記録済み（計測 5/5・5 run 中央値の集計・判定一覧とスコアボードの生成）。** crates.io `fandhe-ai =0.17.1`（framework-compare のピンは #4950。0.17.1 は 2026-12-07 公開・タグ `v0.17.1` = `4b171afc3`）を GB10（DGX Spark）で 5 ラウンド測り直した収録物と計測キット。
RULE は `RULE.txt` で固定済み（#4953。計測 SHA `96ac014a10d078ddc8a83d2458057105729faa63`〈#4952 のマージ〉）。判定一覧（`scoreboard/gen_0171.py`・`check_0171.py`・`gen_0171.out`）と HTML は `scoreboard/` に置いた（下の「スコアボード」節。Artifact は 2026-12-07 に公開）。数値は判定一覧・tally の範囲で書く。
Mac mini は `../framework-compare-0.17.1-macmini-remeasure/` で行った（#4954）。
このキットに対応する Issue はまだ起票していない。ロック owner などの識別子は Issue 番号の代わりに `fc0171-gb10`（GB10）・`fc0171-mac`（Mac mini）を使う（Issue を起票したら所有者の判断で置き換える）。

## 計測の事実（収録物で確認済み）

- 系列: 2026-12-07T13:36:59Z〜14:10:11Z。`gb10/loop.log` が `ALL-DONE completed=5/5`、終了時に `lock-released`。
- 専有ゲート: 各 round の前に load1<1.0 かつ GPU 0% を 3 サンプル連続で確認（`gb10/gate.log`。round 2〜5 は前の round の直後で load1 が高く、下がるまで 30 秒間隔で待った）。系列の前後の compute プロセスは 0 件（`gb10/compute_apps_before_series.txt`・`compute_apps_after_series.txt`）。各 run の `env_info.txt` も compute プロセス・vLLM・ComfyUI・Kokoro の常駐が 0。
- 環境変数検査: none（`gb10/env_guard_before_series.txt`・各 run の `env_info.txt`）。
- venv: `venv-bench` の freeze は 0.15.0 の収録と byte 一致（系列の前 `gb10/venv_preflight.txt`・計測後 `env/freeze-cmp.txt`）。
- 機体: `env_info.txt` の GPU 名・driver は 5 run とも `NVIDIA GB10, 580.173.02` で、0.15.0 の収録と同じ文字列。ただし 0.15.0 と同じ機体かどうかは確かめていない（RULE の承認 (c)）。
- 計測 SHA: `rev-stamp.txt` は 5 round とも `96ac014a1…`（RULE と一致）。
- 同一性検査: `aggregate/check_identity.py`（0.15.0 の同名版から版の文字列を 0.17.1 に変えたもの）が rc=0。行数は stage1 112・stage2（extra）8・stage3（Python）28（5 run とも）。skipped は 0。

## 5 run 中央値の集計

`aggregate/median_rounds.py`（0.15.0 の同名版と byte 一致）で run1..5 から、セルごとに `median_s` の中央値 round の行を選んで 1 本にした（全セルで 5 run 揃い。2 回実行して byte 一致）。stage1 の 112 行のうち `train_phases`・`infer_phases` の行は集約の対象外（0.15.0 と同じ）のため、集約後は 58 セルになる。判定・勝敗・集計表は含まない（下の「スコアボード」節）。

| ファイル | セル数 | sha256 |
|---|---|---|
| `gb10/results-dgx-0.17.1-median5.jsonl` | 58 | `01771ffd23d0df4e5eea719180c04c100d75b65019dbc78f069d5c0660dc73c1` |
| `gb10/results-dgx-0.17.1-extra-median5.jsonl` | 8 | `6fa5fa053575f06c8f0828971b76de5d9bed4de696bd3372b16af34d5834782e` |
| `gb10/results-dgx-py-0.17.1-median5.jsonl` | 28 | `39752307dc201f8d66476bacebfd8c0dbe6935d8d81a33f671dfb28a8aa3acfe` |

スクリプトの sha256: `aggregate/check_identity.py` は `e3648fcfb38a197375f34c3cc1e6b405cf4cb42d65a6563951ca46b6ff423791`、`aggregate/median_rounds.py` は `8b74f22339ee94a280617a209214134f6c55698eb86ef01bae3f9d657724306f`（どちらも RULE 固定時のキットのまま）。

再現（本ディレクトリで）:

```bash
PIN=96ac014a10d078ddc8a83d2458057105729faa63; g=gb10
python3 -I aggregate/check_identity.py $PIN results-dgx-0.17.1.jsonl=112,results-dgx-0.17.1-extra.jsonl=8,results-dgx-py-0.17.1.jsonl=28 $g/run{1..5}
python3 -I aggregate/median_rounds.py $g/results-dgx-0.17.1-median5.jsonl $g/run{1..5}/results-dgx-0.17.1.jsonl
python3 -I aggregate/median_rounds.py $g/results-dgx-0.17.1-extra-median5.jsonl $g/run{1..5}/results-dgx-0.17.1-extra.jsonl
python3 -I aggregate/median_rounds.py $g/results-dgx-py-0.17.1-median5.jsonl $g/run{1..5}/results-dgx-py-0.17.1.jsonl
sha256sum -c SHA256SUMS
```

## スコアボード（判定記録）

両機体を合わせた 27 セルの判定一覧とスコアボードは `scoreboard/` にある（Mac mini 側 `../framework-compare-0.17.1-macmini-remeasure/` の `macmini-series-b/` も入力に使う）。判定式・閾値・tolerance・tally の書式・noise `na` は 0.15.0 から変えていない（RULE）。生成器・検査器・`run_0171.sh`・`style.css` はキット（#4952）のまま触っていない。
判定側（fandhe-ai reuse）の要素検証の不合格は 0 件（あれば生成が止まる）。

| ファイル | 内容 |
|---|---|
| `scoreboard/gen_0171.py` | 生成器（判定関数は `gen_0150.py` と字句で同一）。判定一覧を標準出力へ、HTML を `--out` へ |
| `scoreboard/check_0171.py` | HTML と判定一覧・理由表の機械照合（ピン表記 `fandhe-ai =0.17.1` の存在と、それ以外の版のピン表記の禁止を含む） |
| `scoreboard/run_0171.sh` | 一括実行（下の手順） |
| `scoreboard/gen_args.txt`・`body_0171.html`・`style.css`・`unreached_0171.tsv` | 両機の実測依存の引数・本文・色・理由表（1 位でない 9 セル） |
| `scoreboard/gen_0171.out`・`scoreboard/out/scoreboard_0171.html` | 判定一覧（27 行＋tally 1 行）と HTML（生成物。コミット済み） |

再現（本ディレクトリで。Linux・macOS の bash 3.2 で動く）:

```bash
cd scoreboard
bash run_0171.sh            # rc 0 なら下の段がすべて通った
bash run_0171.sh skeleton   # 雛形（1 位以外のセルの TSV）だけを出す
```

`run_0171.sh` の段: (0) 前版参照の照合（0.15.0 の median5 5 本と `gen_0150.out`。両機体の `RULE.txt` の sha256。回帰用の 0.14.0 の median5 5 本と `gen_0140.out`）→ (1) 字句照合（判定関数 7 本が `gen_0150.py` と関数単位で diff 0）→ (2) 回帰（0.15.0 の入力と引数を `gen_0171.py` に与えた判定一覧が、コミット済みの `gen_0150.out` と byte 一致）→ 0.17.1 の生成 → コミット済み `gen_0171.out` との `cmp` → `check_0171.py`。
2026-12-07 に実行して rc 0（2 回実行して `gen_0171.out` と HTML が byte 一致。`gen_0171.out` は skeleton モードの判定一覧とも byte 一致）。`gen_0171.out` の sha256 は `bfff23b4891263818fe80eb42ffd7be66096ff4658598edc6aeb02164e0cf5c9`。

判定一覧の tally（同一ラウンド内の対戦相手比の 5 run 中央値。`scoreboard/gen_0171.out`）:

| 条件 | 1 位 | 僅差 | 負け | 判定不能 | ノイズ帯 | 計 |
|---|---|---|---|---|---|---|
| 0.17.1（本計測） | 18 | 3 | 6 | 1 | 未算出（対照系列なし） | 27 |
| 0.15.0（`../framework-compare-0.15.0-remeasure/scoreboard/gen_0150.out`） | 18 | 3 | 6 | 1 | 未算出（対照系列なし） | 27 |

機体別（0.17.1）: Mac mini 13 行は 1 位 9・僅差 2・負け 2（0.15.0 は 8・3・2）、GB10 14 行は 1 位 9・僅差 1・負け 4（0.15.0 は 10・0・4）。tally は 0.15.0 と同じだが、区分が変わったセルが 2 つある: Mac mini の infer Metal（僅差 0.97 → 1 位 1.00。最速の相手は PyTorch から candle に変わった）と、GB10 の gemm CPU N=512（1 位 1.09 → 僅差 0.98。run 別 0.63〜1.03）。ほかに最速の相手が変わったのは GB10 の gemm CPU N=256（負けのまま。PyTorch から candle）。
理由表 `unreached_0171.tsv` は 0.15.0 の `unreached_0150.tsv` を引き継ぎ、1 位になった M-MTL-INF を削り、新たに 1 位でなくなった G-CPU-G512 を足した。引き継いだ 8 セルの分類は変えず、理由列の末尾に 0.17.1 の正式値を足した（0.17.1 の正式計測では診断・区間分解をしていない）。
G-CPU-G512 は最初「分類保留（0.17.1 で新たに生じた・所有者判断は未）」で足し、そのあと正式記録とは別の診断（`../diag-0171-g-cpu-g512/`。同じ GB10 での 0.15.0 対 0.17.1 の交互 A/B 10 ラウンドと、0.15.0〜0.17.1 の 4 版の交互 6 ラウンド）を行った。所有者の判断（2026-12-07「理由表の分類保留を調査結果に置き換えて閉じる」。追試はしない）で、分類を 3 区分のうち最も近い「計測窓の定義」（確度低）に置き換えた。診断の結論は、機体側の揺れと順序効果が支配的で、ライブラリの退行とは確定できない（A/B は事前に決めた規則で「再現」〈B/A の中央値 1.0999・8/10〉だが境目ちょうどで、順序効果が同じ大きさ。4 版の交互ではどの版も「悪化あり」に届かない）。0.15.0→0.17.1 で動いたのは fandhe-ai の reuse の窓だけで、fresh の窓は変わらず 0.15.0 でも candle に届いていない。理由表は分類保留 4・計測窓の定義 2 になった。置き換えたのは TSV の G-CPU-G512 の行と見出しのコメント、`body_0171.html` の理由表の前書きだけで、生成・検査スクリプトは変えていない。`run_0171.sh` を再実行して rc 0、`gen_0171.out` は byte 一致（sha256 は上の値のまま）で、27 セルの値・区分・tally は変わらない。
**0.15.0→0.17.1 の差には、ライブラリの変更（27 セルの経路の名前つき既定は同じ。実装の変更はある）と計測日の負荷の揺れが含まれ、GB10 は 0.15.0 と同じ機体かを確かめていない**（前版比は表示のみで勝敗には使わない）。

対応表（「役割・機能の対応表」9 行）は、0.15.0 の再監査 `docs/perf/framework-compare-feature-matrix-0.15.0.md`（基準 v0.15.0）を引き継いで表示し、v0.17.1 版の再監査文書は作っていない。run_0171.sh・check_0171.py・両機体の RULE・README のいずれも対応表の再監査を求めておらず、v0.17.1 では行判定が動かないことだけを確かめた（facade の `pub` 宣言は追加だけで削除・改名 0 件・追跡表と集計スクリプトは無変更・#3159 は OPEN〈#3867 は #3159 に統合して close〉。確かめた内容は HTML の注記）。v0.17.1 で増えた公開（`Sequential::fit_on` ほか）は表の件数に入れていない。件数まで直すときは、0.15.0 版と同じ手順で v0.17.1 版の再監査文書を作る（`path:line` の引き直しを含む）。

スコアボードは claude.ai Artifact として公開した（<https://claude.ai/artifact/4r2PPybutnEBcjT3uq1XMB>。2026-12-07）。2026-12-07 に「下の html を埋め直して」の指示で手直しした 0.15.0 の値のページを、同じ URL のまま 0.17.1 の値へ差し替え、タイトルを「fandhe-ai 0.17.1 対戦成績」にした（その 0.15.0 の値のページは Artifact の版履歴に残る）。中身は `scoreboard/out/scoreboard_0171.html` を土台に、手直し版で足した節（0.16.0〜0.17.1 の公開と 12 月の改修・C3 学習 1 step・facade の機能）を 0.17.1 の事実に合わせて移し、0.15.0 から区分が変わった 2 セルの節を足したもの。27 セルの値・区分・tally は `gen_0171.out` と一致する。0.15.0 の正式ページ（<https://claude.ai/artifact/Vd2q3sSgWzsWEXU42aWuEp>）は上書きしていない。G-CPU-G512 の分類確定（#4958）を反映した版は、上のページを持つアカウントで更新できなかったため、2026-12-07 に別の Artifact として公開した（<https://claude.ai/artifact/3Q9grWBNfEoEe3zDZhgUi7>。中身は上のページに #4958 の理由表・2 セルの節の書き換えを当て、0.15.0 の版のページへの案内を 0.15.0 の正式ページへのリンクにしたもの）。こちらを最新とし、上の URL は #4958 の前の版のまま残る。GitHub Pages には載せない。

以降の節は計測前に書いた計測キットの説明（0.15.0 からの変更・手順・自己テスト）である。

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
- `scoreboard/gen_0171.py` の分類保留セルの表示は 0.15.0 の引き継ぎを前提にした文言を含む。計測後に `unreached_0171.tsv` を書くときに、0.15.0 の `unreached_0150.tsv` と突き合わせる。（突き合わせ済み。G-CPU-G512 の分類を 2026-12-07 に置き換えたため、引き継ぎ元のない保留に使う既定の文言〈0.15.0 以降に生じた保留〉を表示するセルは 0.17.1 にはない。）

## 運用メモ・既知の制限

- **打ち切り後の再実行**: `~/work/dgx-0171-logs` は系列のログ置き場で、同じ場所へ重ねて回すと run のログが混ざる。打ち切り系列は採らず、再実行（取り直し）の判断は所有者が行い、新しいログ置き場（別名の RULE）を使う。
- **マスクの既知の制限**: ユーザー名が `home`・`user`・`node` のような語のとき、置換先（`<home>`・`<user>`・`<cuda-node>`）の中身と衝突して `<<user>>` のようになりうる。漏れは残さない側（fail-closed）なので直さず許容する。
- **固定名の漏れ検査はマスクしない**: 収録物に固定名が残っていれば `collect.sh` は rc 1 で止まる（何も収録しない）。止まったときは、該当の生ログを所有者が確認してから対処する。
