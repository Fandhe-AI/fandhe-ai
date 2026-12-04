#!/usr/bin/env python3
"""JSONL 計測結果 → Markdown 表の集計ツール。

使い方:
    python3 summarize.py [JSONL ...] [--out FILE]

- 入力: results/raw/ の JSONL（省略時は results/raw/*.jsonl を全件）。環境ごとのファイル
  （例: results.jsonl = Apple M4 Max / macOS、results-dgx.jsonl = DGX Spark）を独立の
  セクションとして表化する。デバイス列（cpu / metal / cuda）は各ファイルに実在する行から導出する。
- 出力: 既定は標準出力。`--out FILE` を明示した場合のみファイルへ書く（コミット済みの
  results/summary.md を既定で上書きしない）。環境情報（チップ・OS 等）は JSONL から分からない
  ため出力に含めない（正は results/summary.md・results/versions.txt・run_all*.log）。
- mode: "fresh"（既定・毎回新規デバイス/tape）と "reuse"（使い回し。初期化コスト init_s を
  分離計測）を区別する。mode キー欠損の旧 JSONL は "fresh" 扱い（`get(row, "mode", "fresh")`）。
  GEMM 表 (a) は fresh 行のみを集計し、reuse 行があるファイルにのみ (a') 節（init_s・中央値・
  fresh との並記）を追加する。train の reuse 行も (b') 節で集計し、最終 loss（checksum）を
  同一フレームワーク内の fresh と突合する（フレームワーク間では突合しない: 重み初期化が異なる）。
- (b'') MLP 学習の 1 step フェーズ分解（`task:"train_phases"` 行）: `(device, mode)` ごとに
  `phase_index` 昇順で表示し、`step_total` 比を参考値として添える。`task != "train_phases"` の
  既存関数（`get`/`devices_in` 等）は本フィールドを読まないため既存表に影響しない。
- checksum 相互突合: GEMM は全フレームワーク・全 mode で同一入力のため、同一 size の checksum は
  本体の数値一致契約（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満。`.claude/rules/coding-rust.md`）
  内で一致するはず。各 size の参照値から外れる行を GEMM 表で「無効」表示する
  （`gemm_checksum_reference` / `gemm_checksum_mismatches`）。対象は gemm のみ（train/infer は
  重み初期化が異なり突合しない）。既定は警告を stderr へ出すだけで終了コードは変えず、
  `--strict` で不一致 1 件以上なら終了コード 2。
- 要素単位検証: 各 GEMM バイナリが反復ごとに FMA 契約の参照 GEMM（`bench-common::GemmReference`）と
  要素単位で突合し、worst-case を `parity_total`/`parity_fail_count`/`parity_max_abs_err`/
  `parity_max_rel_err` として JSONL に記録する（閾値は `PARITY_ABS_TOL`/`PARITY_REL_TOL`）。
  `parity_fail_count > 0`、または各フィールドの型・値が不正（`null` 含む）な行は GEMM 表で
  「無効（要素誤差超過）」と表示し `--strict` の対象にする（`parity_status`）。キー欠損の旧 JSONL は
  「未検証（旧形式）」と表示し、数値正当性が未確認のため `--strict` の対象にも含める
  （fail-closed だがデータは誤破棄しない）。checksum 突合とは独立に判定し、両方に該当する行は
  理由を併記する。
- 実行時失敗（skipped*.log）節は、入力 JSONL と同一ディレクトリの skipped*.log のみを集める
  （入力省略時は results/raw/ 配下）。(c) のバッチ/秒は 10 未満を小数 1 桁で表示する
  （`:.0f` だと 1 未満の値が 1 に丸まるため）。
- (b') train reuse: reuse 行の checksum を同一フレームワークの fresh 行と突合し、不一致・
  突合不能（無効値）・時間値（median_s/q1_s/q3_s）の不正を「無効」表示し、`--strict` の
  失敗条件（終了コード 2）にも含める。fresh 行が無い（比較対象なし）のみは値の正当性を
  否定しないため「無効」にも `--strict` の対象にもしない。
- (b'') train phases の検証: `step_total` phase の `median_s`/`q1_s`/`q3_s`・`init_s`（reuse 行のみ
  必須）は `_safe_time_s`（> 0 のみ有効）、`step_total` 以外の phase の `median_s`/`q1_s`/`q3_s` は
  `_safe_phase_time_s`（>= 0 有効。sub-ns 区間は計時の分解能で 0 になりうるため）、`phase` は
  非空 `str`、`phase_index` は非負整数。`step_total` の欠落・`phase`/`phase_index` の重複・
  `step_total` 比が 100% 超（集計不整合）・mode ごとの必須 phase 名・順序・件数
  （`_TRAIN_PHASES_REQUIRED_PHASES`。fresh: `phase_index` 0..9・reuse: 0..7）との不一致は
  「無効」表示し `--strict` の失敗条件にも含める（`section()` の戻り値 `has_train_phases_invalid`）。
- 目標達成ゲート（`--target candle`/`--target burn`）: 完了判定を機械的に行う。**同一入力 JSONL
  ファイル内**（1 ファイル = 1 環境。ファイルをまたぐ突合は環境混同のため行わない）の
  `(task, device, size)` ごとに、fandhe-ai と `--target` フレームワークの `median_s` を突合し、
  `fandhe_median_s <= target_median_s` かを判定する。各フレームワークで reuse 行があれば reuse を優先し、
  無ければ fresh を使う（`_pick_row_for_gate`。infer の reuse は `predict_resident` 経由）。
  checksum 不一致・要素誤差超過・train/infer reuse の checksum 不一致等（既存の無効判定と同じ規則）
  の行は「達成」とせず「判定不能（無効データ）」に倒す（壊れた計算の実行時間で達成判定しない。A08）。
  `--target` 指定時に未達／判定不能が 1 件でもあれば終了コード 3（`--strict` 由来の 2 と区別。
  両方満たす場合はデータ無効の解消を優先して 2）。判定式・許容マージンはユーザー承認なく
  緩めない（`.claude/rules/coding-rust.md`）。
"""

import argparse
import glob
import importlib.util
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FRAMEWORKS = ["fandhe-ai", "candle", "burn"]
DEVICE_ORDER = ["cpu", "metal", "cuda"]
DEVICE_LABEL = {"cpu": "CPU", "metal": "Metal", "cuda": "CUDA"}

# 目標達成ゲート（--target）の対象タスク・比較先 allowlist。`--target` は argparse の
# `choices=GATE_TARGET_CHOICES` で検証するため、任意の framework 文字列が Markdown 出力・
# 辞書キーへ流れ込まない（security.md A03）。fandhe-ai 自身を target にする比較は無意味なため
# FRAMEWORKS から除外する。
GATE_TARGET_CHOICES = [fw for fw in FRAMEWORKS if fw != "fandhe-ai"]
GATE_TASKS = ("gemm", "train", "infer")

# `run_all.sh`/`run_all_cuda.sh` の `run()` は実行時失敗を JSONL に書かず（"never fabricated"）
# `skipped*.log` にのみ記録する。JSONL の成功行だけから判定対象を導出すると、あるデバイスの
# 全実行（または特定 size）が丸ごと失敗した場合にその組合せが「全達成」に混入する（fail-open）。
# `_parse_skip_failure` は両スクリプトが書く行形式（`<bin> task=<task> device=<device>
# size=<size> mode=<mode> extra=<extra> : <エラーメッセージ>`）を解析し、`main()` が
# `gate_records_all` へ判定不能レコードとして注入する（`_inject_skip_failures_into_gate` 参照）。
_SKIP_BIN_TO_FRAMEWORK = {
    "bench-fandhe": "fandhe-ai",
    "bench-candle": "candle",
    "bench-burn": "burn",
}

_SKIP_LINE_RE = re.compile(
    r"^(?P<bin>\S+)\s+task=(?P<task>\S+)\s+device=(?P<device>\S+)\s+"
    r"size=(?P<size>\S+)\s+mode=(?P<mode>\S+)\s+extra=(?P<extra>\S+)\s*:\s*(?P<err>.*)$"
)


def _parse_skip_failure(line):
    """`skipped*.log` の 1 行を解析し、ゲート判定に使える構造化情報を返す。

    `run_all.sh`/`run_all_cuda.sh` の `run()` 関数（両スクリプト同一書式）が
    書き出す `<bin> task=<task> device=<device> size=<size> mode=<mode>
    extra=<extra> : <エラーメッセージ>` を対象とする。`build()`
    （`run_all_cuda.sh` のビルド失敗記録）等、この書式に一致しない行は
    `task`/`device`/`size` を特定できないため全て `None` に倒す
    （呼び出し側 `_inject_skip_failures_into_gate` が device 単位の粗い
    判定不能レコードへ fail-closed に倒す）。

    `framework`/`task`/`device` は許可された値（`_SKIP_BIN_TO_FRAMEWORK`・
    `GATE_TASKS`・`DEVICE_ORDER`）のみを採用する（security.md A03。外部
    プロセスの stderr 出力を含む行を未検証のまま辞書キー・Markdown へ
    通さない）。`size` は `_valid_gate_size` で検証し、不正・パース不能
    なら `None` に倒す（`--size` に非整数が渡ることはないが、外部ログの
    内容は信頼しない）。

    `mode` は `--mode` の allowlist（`_TRAIN_PHASES_MODES`。producer 側
    `bench_common::parse_cli_from` と同じ値域）で検証する。mode を保持しないと、失敗した実行
    （fresh/reuse のどちらか）を区別できず、別モードの成功データだけで「達成」を出してしまう。

    戻り値: {"framework": str|None, "task": str|None, "device": str|None,
              "size": int|None, "mode": str|None, "raw": str}
    """
    m = _SKIP_LINE_RE.match(line)
    if not m:
        return {
            "framework": None,
            "task": None,
            "device": None,
            "size": None,
            "mode": None,
            "raw": line,
        }
    framework = _SKIP_BIN_TO_FRAMEWORK.get(m.group("bin"))
    task = m.group("task") if m.group("task") in GATE_TASKS else None
    device = m.group("device") if m.group("device") in DEVICE_ORDER else None
    mode = m.group("mode") if m.group("mode") in _TRAIN_PHASES_MODES else None
    size = None
    try:
        size_candidate = int(m.group("size"))
    except ValueError:
        size_candidate = None
    if size_candidate is not None and _valid_gate_size(size_candidate):
        size = size_candidate
    return {
        "framework": framework,
        "task": task,
        "device": device,
        "size": size,
        "mode": mode,
        "raw": line,
    }


def _skip_log_paths_for_input(path):
    """入力 JSONL ファイルに対応する skipped*.log の一覧を返す（環境スコープ）。

    skip 失敗の注入を全入力ファイル横断の `gate_records_all` へ行うと、環境 A の JSONL にある
    達成行が、環境 B（別ディレクトリ・skipped*.log にしか記録が無い）の同じ組の失敗を握りつぶす
    （`target_gate` の「ファイルをまたいだ突合は環境混同になるため行わない」契約違反）。
    加えて `run_all.sh`/`run_all_cuda.sh` は同一ディレクトリ（`results/raw/`）に複数環境の JSONL を
    書く運用（README「計測結果」節）のため、ディレクトリ単位で skipped*.log を共有すると別環境の
    失敗が混入しうる。命名規約（`results<suffix>.jsonl` <-> `skipped<suffix>.log`。例:
    `results-cuda.jsonl` <-> `skipped-cuda.log`）に厳密一致する skipped*.log があれば
    それだけを対象にする（最も精度が高い環境識別）。一致するファイルが無い場合（命名規約外の
    ファイル名等で環境を特定できない）は、同じディレクトリの skipped*.log 全件へフォールバックする
    （判定不能の握りつぶしを避ける fail-closed 側の選択。ディレクトリという境界は超えない）。

    戻り値: 一致した skipped*.log の絶対パスのリスト（重複なし・昇順）。
    """
    d = os.path.dirname(os.path.abspath(path))
    base = os.path.basename(path)
    if base.endswith(".jsonl"):
        stem = base[: -len(".jsonl")]
        if stem.startswith("results"):
            suffix = stem[len("results") :]
            expected = os.path.join(d, f"skipped{suffix}.log")
            if os.path.isfile(expected):
                return [expected]
    return sorted(glob.glob(os.path.join(d, "skipped*.log")))


def _skip_failures_for_paths(log_paths):
    """`log_paths`（`_skip_log_paths_for_input` が返す skipped*.log 群）を
    読み、`_parse_skip_failure` で構造化した失敗のリストを返す。
    """
    failures = []
    for log_path in log_paths:
        for line in open(log_path):
            line = line.strip()
            if line:
                failures.append(_parse_skip_failure(line))
    return failures


def _sanitize_skip_raw_for_display(raw, max_len=120):
    """外部プロセスの stderr 出力を含む skipped*.log の生行（`raw`）を
    Markdown 表セルへ安全に埋め込める表現へ変換する。

    `raw` はベンチバイナリの stderr（外部プロセス出力）を含む未信頼文字列で、
    `target_gate_section()` は `reason` を `|` 区切りの Markdown 表セル・箇条書きへ埋め込む。
    無加工だと `|` が表構造を壊し、`<script>` 等の HTML/Markdown 構文が出力ページへ混入しうる
    （security.md A03）。

    呼び出し元は `target_gate_section()` の `reason` 生成箇所に加え、
    `main()` 内の「実行時失敗（skipped*.log）」節（skipped*.log の生行を
    箇条書きへ埋め込む別コードパス）でも使う。

    - 改行・連続空白は単一の半角スペースへ正規化する（表セル内で改行する
      とレンダリングが崩れるため）。
    - `&` を先に `&amp;` へ変換してから `<`/`>` を実体参照へ、`|` を
      Markdown のエスケープ形式 `\\|` へ変換する（`&` を後回しにすると
      置換で生成した実体参照自体を再エスケープしてしまう二重エスケープ
      を防ぐ）。
    - `max_len` 文字を超える場合は切り詰めて末尾に `…` を付す（表の
      横幅を制御し、巨大な stderr 出力の丸ごと埋め込みも防ぐ）。
    """
    normalized = " ".join(raw.split())
    escaped = (
        normalized.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "\\|")
    )
    if len(escaped) > max_len:
        escaped = escaped[:max_len] + "…"
    return escaped


def _inject_skip_failures_into_gate(gate_records, skip_failures, target, rows):
    """skip 由来の失敗を `gate_records` へ判定不能レコードとして注入する。

    **呼び出し契約**: `gate_records`・`skip_failures`・`rows` は必ず **単一の入力ファイル
    （＝単一環境）に属するものだけ** を渡すこと。全入力ファイル横断の `gate_records_all` を渡すと、
    環境 A に達成行がある `(task, device, size)` について、環境 B（skipped*.log にしか記録が無い）の
    同じ組の失敗が握りつぶされる（`target_gate` の「ファイルをまたいだ突合は環境混同になるため
    行わない」契約違反）。呼び出し元 `main()` は空ファイル用プレースホルダには `rows=[]` を渡す
    （`_skip_log_paths_for_input`/`_skip_failures_for_paths` も参照）。

    **判定単位は (framework, task, device, size, mode)**: skip 失敗 1 件ごとに、その正確な
    組の実行が成功して `rows`（同一環境の実データ）へ残っているかを `get()` で確認する。残って
    いれば「再実行後に成功した古い失敗記録（stale）」として無視する（重複抑止はこの場合のみ。
    `(task, device, size)` だけで判定すると、fresh の失敗が別モード〈reuse は `_pick_row_for_gate`
    で優先〉の成功に握りつぶされる）。残っていなければ、その (task, device, size) の既存レコードが
    「達成」でも判定不能へ格下げする（既に判定不能なら理由は上書きしない。1 件でも本物の失敗が
    あれば「達成」を名乗らせない fail-closed の原則）。既存レコードが無い場合は新規の判定
    不能レコードを追加する。

    **framework が特定できない行も握りつぶさない**: `task`/`device` が妥当でも、binary 名が
    `_SKIP_BIN_TO_FRAMEWORK` の allowlist に無ければ `framework` は `None` になる。これも
    `task`/`device` が `None` の場合と同じ粗い「詳細不明」判定不能レコードへ倒す（`None` を
    後続の `not in (...)` 判定へ通すと無条件に無視され、未知 binary 名の失敗が握りつぶされる）。

    `task`/`device`/`framework` のいずれかを特定できない行（ビルド失敗・
    未知 binary 名等）は、値を捏造せず device 単位より粗い「詳細不明」の
    判定不能レコード 1 件（重複行はまとめる）に倒す。

    戻り値: 新規追加または格下げされたレコードのリスト（Markdown 節への
    表示用。空なら `[]`）。`gate_records` は本関数の呼び出しにより
    直接変更される（呼び出し元が同じ list オブジェクトを
    `gate_records_all` へ extend する運用を前提に、in-place 追加のみ
    行い新しい list は作らない）。
    """
    existing_by_key = {(r["task"], r["device"], r["size"]): r for r in gate_records}
    injected = []
    seen_unparsed = set()
    for sf in skip_failures:
        if sf["task"] is None or sf["device"] is None or sf["framework"] is None:
            # task/device が妥当でも framework が allowlist 外で None になるケースも
            # ここへ倒す（docstring 参照）。
            if sf["raw"] in seen_unparsed:
                continue
            seen_unparsed.add(sf["raw"])
            # `sf["raw"]`（stderr を含む未信頼文字列）を無加工で `reason` に格納すると、
            # `target_gate_section()` が Markdown 表セルへ埋め込むため表構造・HTML を改変できる
            # （security.md A03）。理由文の主要部分は固定文にし、生内容は
            # `_sanitize_skip_raw_for_display`（長さ制限・エスケープ）を通した表現のみ付記する。
            record = {
                "task": "-",
                "device": "-",
                "size": None,
                "fandhe_mode": None,
                "target_mode": None,
                "fandhe_median": None,
                "target_median": None,
                "ratio": None,
                "status": "undeterminable",
                "reason": (
                    "skipped ログに未解析の失敗記録あり: "
                    f"{_sanitize_skip_raw_for_display(sf['raw'])}"
                ),
                "note": None,
            }
            gate_records.append(record)
            injected.append(record)
            continue
        if sf["framework"] not in ("fandhe-ai", target):
            continue
        mode = sf.get("mode")
        # `sf["size"] is None` のまま `get(..., size=None, ...)` を呼ぶと、`get()` は
        # `size=None` を「size で絞らない」と解釈し、同一 framework/task/device/mode の任意の
        # size の成功行で stale 判定されてしまう（fail-open）。size が特定できている場合のみ
        # stale 抑止の対象にする。
        if (
            mode is not None
            and sf["size"] is not None
            and get(
                rows, sf["framework"], sf["task"], sf["device"], sf["size"], mode=mode
            )
            is not None
        ):
            # この正確な (framework, task, device, size, mode) の実行は成功して `rows` に
            # 残っている＝skipped*.log は再実行前の古い失敗記録（stale）。判定不能化しない。
            continue
        key = (sf["task"], sf["device"], sf["size"])
        size_label = f"N={sf['size']}" if sf["size"] is not None else "size 不明"
        mode_label = mode if mode is not None else "mode 不明"
        reason = f"skipped*.log に実行時失敗（{sf['framework']}・{mode_label}・{size_label}）"
        existing = existing_by_key.get(key)
        if existing is not None:
            if existing["status"] != "undeterminable":
                existing["status"] = "undeterminable"
                existing["reason"] = reason
                injected.append(existing)
            continue
        record = {
            "task": sf["task"],
            "device": sf["device"],
            "size": sf["size"],
            "fandhe_mode": None,
            "target_mode": None,
            "fandhe_median": None,
            "target_median": None,
            "ratio": None,
            "status": "undeterminable",
            "reason": reason,
            "note": None,
        }
        existing_by_key[key] = record
        gate_records.append(record)
        injected.append(record)
    return injected

# `train_phases`（(b'') 節）専用の allowlist。producer 側の契約（`bench_common::parse_cli_from` の
# `--mode` allowlist・`PHASE_*` 定数の値域）と同じ値域に固定する。外部 JSONL 由来の値は
# 辞書キーへ使う前・Markdown へ出力する前に allowlist 検証する（security.md A03）。
_TRAIN_PHASES_MODES = ("fresh", "reuse")
_PHASE_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")

# `bench-fandhe --task train --phases`（`bench-fandhe/src/main.rs` の `PHASE_*` 定数群）が mode ごとに
# 出力する phase 名の完全な集合・順序（`phase_index` 0 始まり連番）。`_train_phases_validate` は
# mode ごとの必須 phase 名・順序・件数を突合し、いずれかが不一致なら当該グループ全体を無効とする
# （`step_total` さえ残っていれば有効と判定しない）。producer 側で phase を変更したら本定数も
# 追従させること（`bench-fandhe/src/main.rs` 側の doc コメント参照）。
_TRAIN_PHASES_REQUIRED_PHASES = {
    "fresh": (
        "tape_build",
        "leaf_register",
        "forward",
        "loss_readout",
        "backward",
        "param_readout",
        "host_sgd",
        "apply_params",
        "tape_drop",
        "step_total",
    ),
    "reuse": (
        "tape_build",
        "leaf_register",
        "forward_resident",
        "loss_readout",
        "backward",
        "device_update",
        "tape_drop",
        "step_total",
    ),
}

# `gemm_phases`（(a'') 節）専用の必須 phase 名・順序・件数。
# `bench-fandhe --task gemm --mode reuse --phases`（`bench-fandhe/src/main.rs` の `PHASE_GEMM_*`
# 定数群）が出力する唯一の mode（`reuse`。`--mode fresh --phases` は dispatch が MEASURE_ERROR で
# 拒否するため fresh 版は存在しない）。`_TRAIN_PHASES_REQUIRED_PHASES` と同じ
# 「集合・順序・件数の完全一致」検査（`_gemm_phases_validate` 参照）。
_GEMM_PHASES_MODES = ("reuse",)
_GEMM_PHASES_REQUIRED_PHASES = {
    "reuse": (
        "matmul",
        "to_tensor",
        "host_copy",
        "checksum",
        "iter_total",
    ),
}

# `infer_phases`（(c'') 節）専用の必須 phase 名・順序・件数。`bench-fandhe --task infer --phases`
# （`bench-fandhe/src/main.rs::measure_infer_phases`）の区間集合は `(mode, device_class)` で
# 異なる（README「`infer --phases`」節の表と対応）: fresh・cpu は `Sequential::predict` が
# 公開 API 上これ以上分解できず `predict` 単独、fresh・gpu（metal/cuda）は `leaf_register`/
# `forward` に分解でき、reuse（`predict_resident`。cpu/gpu 共通）は private ヘルパー経由で
# 分解不能のため `predict_resident` 単独。`device_class` は `DEVICE_ORDER` allowlist から
# `cpu`/`gpu` へ写像する（`_infer_phases_device_class`）。
_INFER_PHASES_MODES = ("fresh", "reuse")
_INFER_PHASES_REQUIRED_PHASES = {
    ("fresh", "cpu"): ("predict", "host_copy", "checksum", "iter_total"),
    ("fresh", "gpu"): (
        "leaf_register",
        "forward",
        "to_tensor",
        "host_copy",
        "checksum",
        "iter_total",
    ),
    ("reuse", "cpu"): ("predict_resident", "host_copy", "checksum", "iter_total"),
    ("reuse", "gpu"): ("predict_resident", "host_copy", "checksum", "iter_total"),
}


def _infer_phases_device_class(device):
    """`device`（`DEVICE_ORDER` allowlist 済みが前提）を `_INFER_PHASES_
    REQUIRED_PHASES` のキー片方（`"cpu"`/`"gpu"`）へ写像する。allowlist
    外の値は呼び出し元（`_infer_phases_groups`）が事前に弾くため
    `None` を返す（fail-closed。表示側は `None` を「必須 phase 集合の
    判定不能」として扱う）。
    """
    if device == "cpu":
        return "cpu"
    if device in ("metal", "cuda"):
        return "gpu"
    return None


def _valid_phase_name(value):
    """`phase` 文字列を producer 側（`bench_common::validate_phase_name`）と
    同じ `[a-z0-9_]+`（非空）allowlist で検証する。`str` 以外（配列・
    オブジェクト等の手組み JSON 混入）は無条件で拒否する。
    """
    return (
        isinstance(value, str)
        and len(value) > 0
        and all(c in _PHASE_NAME_CHARS for c in value)
    )


def fmt_ms(s):
    if s >= 1.0:
        return f"{s:.3f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.3f} ms"
    return f"{s * 1e6:.1f} µs"


def _safe_time_s(v):
    """外部 JSONL 由来の時間値（init_s / median_s / q1_s / q3_s）を表示・
    比率計算の前に検証する。`_is_plain_number` で bool・NaN・Infinity・
    非数値を弾いたうえで、時間として不正な非正値（0 以下）も無効とする
    （security.md「外部フォーマットのパース時検証（A03）」）。有効なら `float` を、
    無効なら `None` を返す（fail-closed。呼び出し側は `None` を「無効な値」表示に倒す）。

    `_is_plain_number` は任意精度の `int`（例: `10**1000`）を有限として許容するため、
    `float(v)` 自体が `OverflowError` を送出しうる。変換不能な値も `None` に倒す。
    """
    if not _is_plain_number(v):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if fv > 0 else None


def _safe_phase_time_s(v):
    """`train_phases`（(b'') 節）の phase 行専用の時間値検証。

    producer 側は各区間の時間を 9 桁固定小数の秒で JSONL へ書く。sub-100 ns 区間（例:
    `tape_build` の 41 ns）は丸められず表現できるが、同一区間の一部標本で `Instant::now()` の
    連続 2 回呼び出しが計時クロックの分解能未満の間隔で同一時刻を返し、区間長が厳密に 0 と
    計測されることがある（タイマ分解能の限界であり、シリアライズの丸めではない）。0 は sub-ns
    区間の妥当な下限であり、`_safe_time_s` が弾きたい不正値（負値・NaN・Infinity・bool・非数・
    変換不能な巨大整数）とは性質が異なるため、phase 行（`step_total` を除く）の
    median_s/q1_s/q3_s に限り本関数で 0 を許容する。fail-closed の対象は `_safe_time_s` と
    同じ判定基準のまま。呼び出し側 `_train_phases_validate` は `step_total` 行・`init_s`・比率計算の
    分母（`step_total_median`）には `_safe_time_s`（> 0 のみ有効）を使う
    （0 秒の step_total・init_s は実測として不合理で、比率計算のゼロ除算も避ける）。
    """
    if not _is_plain_number(v):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if fv >= 0 else None


def _safe_finite_number(v):
    """外部 JSONL 由来の数値（checksum 等、正値制約のないもの）を使用前に
    検証する。`_is_plain_number` と同じ bool・NaN・Infinity 除外に加え、
    `float` へ正規化する（`checksums_match` への未検証な受け渡しを避ける）。有効なら
    `float` を、無効なら `None` を返す。

    `_safe_time_s` と同じ理由（巨大整数 `int` の `float` 変換）で `OverflowError` を捕捉し
    `None` に倒す。
    """
    if not _is_plain_number(v):
        return None
    try:
        return float(v)
    except OverflowError:
        return None


def load_rows(path):
    # mode 欠損は "fresh" 扱い（旧 JSONL との互換維持。モジュール docstring 参照）。
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # `diag` キー（bench-fandhe の診断腕。全反復の parity 検証を行わない）を持つ行は、公式表・
    # target_gate・区間集計を含む全集計から除外する（compare_gemm_gate.py・compare_gemm_ab.py と同方針）。
    rows = [r for r in rows if "diag" not in r]
    for r in rows:
        r.setdefault("mode", "fresh")
        # `tf32` は外部 JSONL 由来の値で、`bool(r.get("tf32", False))` は文字列 `"false"`・
        # 空でない配列／オブジェクト等の非 bool 値も真として受理してしまう（fail-open。FP32 行が
        # TF32 専用扱いへ誤って除外されうる）。キー欠損（`False` 扱い。`get()`／`devices_in()`
        # docstring 参照）または厳密な `bool` 型であることを検証し、不正型はロード全体を
        # エラー終了させる（fail-closed。AGENTS.md「外部フォーマットのパース検証」）。
        # 検証後は各利用箇所が `r.get("tf32", False) is True` で判定できる。
        if "tf32" in r and not isinstance(r["tf32"], bool):
            raise ValueError(
                f"{path}: 不正な 'tf32' フィールド型（bool を期待）: "
                f"{r['tf32']!r}（行: {r!r}）"
            )
        # `managed`（CUDA managed memory 配置での計測）も `tf32` と同型の
        # 「キー欠損 = False」互換規約を持つ外部 JSONL 由来の値のため、同じ fail-closed 型検証を
        # 適用する（bool 以外はロード全体をエラー終了。A08）。
        if "managed" in r and not isinstance(r["managed"], bool):
            raise ValueError(
                f"{path}: 不正な 'managed' フィールド型（bool を期待）: "
                f"{r['managed']!r}（行: {r!r}）"
            )
        # イシュー #1339: `device_checksum`（`Record.device_checksum`）も
        # 同じ「キー欠損 = False」互換規約を持つ外部 JSONL 由来の値の
        # ため、同じ fail-closed 型検証を適用する。
        if "device_checksum" in r and not isinstance(r["device_checksum"], bool):
            raise ValueError(
                f"{path}: 不正な 'device_checksum' フィールド型（bool を期待）: "
                f"{r['device_checksum']!r}（行: {r!r}）"
            )
        # `graph`（CUDA Graph step capture 経路〈off/stream-only/on〉での計測）は `tf32`／`managed` と
        # 異なり文字列値の「キー欠損 = off」互換規約を持つ。目標達成ゲート・A/B 比較の判定意味論を
        # 汚染しないよう、`graph` キーを持つ行は本ファイル内の全ゲート・突合経路から除外する
        # （`compare_graph_ab.py` が専用の A/B 比較を担う。`docs/perf/train-step-phase-breakdown.md`
        # §16 参照）。
        if "graph" in r and not isinstance(r["graph"], str):
            raise ValueError(
                f"{path}: 不正な 'graph' フィールド型（str を期待）: "
                f"{r['graph']!r}（行: {r!r}）"
            )
        # `readout` も `graph` と同型の型検証（`--readout` override 行を fail-closed に除外する
        # 前提。文字列以外の値が混入した場合は不正行として例外を送出）。
        if "readout" in r and not isinstance(r["readout"], str):
            raise ValueError(
                f"{path}: 不正な 'readout' フィールド型（str を期待）: "
                f"{r['readout']!r}（行: {r!r}）"
            )
        # `metal_split_k`（Metal GEMM split-K opt-in 経路の runtime トグル A/B〈on/off〉での計測）も
        # `readout`／`graph` と同型の文字列値の「キー欠損 = 既定」互換規約を持つ。判定意味論を
        # 汚染しないよう、`metal_split_k` キーを持つ行は全ゲート・突合経路から除外する
        # （`run_ab_splitk_metal.sh` が `compare_gemm_ab.py` で専用の A/B 比較を担う。README
        # 「`--metal-split-k <on|off>`」節参照）。値は `"on"`/`"off"` のみ許容し、それ以外は
        # 不正行としてロード全体をエラー終了させる（fail-closed）。
        if "metal_split_k" in r and (
            not isinstance(r["metal_split_k"], str)
            or r["metal_split_k"] not in ("on", "off")
        ):
            raise ValueError(
                f"{path}: 不正な 'metal_split_k' フィールド型/値（'on'/'off' の"
                f"str を期待）: {r['metal_split_k']!r}（行: {r!r}）"
            )
        # `pinned_h2d`（CUDA H2D 側 pinned staging opt-in 経路〈`--pinned-h2d`〉での計測）も
        # `managed`／`device_checksum` と同型の bool 値「キー欠損 = False」互換規約を持つ。
        # 判定意味論を汚染しないよう、`pinned_h2d:true` の行は全ゲート・突合経路から除外する
        # （`compare_pinned_h2d_ab.py` が専用の A/B 比較を担う。README「`--pinned-h2d`」節参照）。
        if "pinned_h2d" in r and not isinstance(r["pinned_h2d"], bool):
            raise ValueError(
                f"{path}: 不正な 'pinned_h2d' フィールド型（bool を期待）: "
                f"{r['pinned_h2d']!r}（行: {r!r}）"
            )
    return rows


def get(rows, fw, task, device, size=None, mode="fresh", tf32=False):
    """`(framework, task, device, size, mode, tf32)` に一致する最初の行を返す。

    `size=None` は size 条件を適用しない（呼び出し元がフレームワーク・
    デバイス・mode のみで絞り込みたい場合の既定動作）。`size` を指定する
    場合、行側の `size` は `r.get("size")` で取得し `_valid_gate_size` で検証したうえで比較する
    （直接 `r["size"]` を読むと `size` キー欠損行で `KeyError`、`bool`（`True == 1`）混入行で
    意図しない一致が起こりうる。行の `size` が不正な場合は一致しないものとして扱う。fail-closed）。

    `tf32`（既定 `False`）: `r.get("tf32", False)` と一致する行のみを対象にする
    （キー欠損 = `False` の互換規約。`Record.tf32` のドキュメンテーションコメント参照）。
    既定 `False` により、通常の呼び出し元（`section()` の (a) GEMM 節・`target_gate` 系）が
    TF32 opt-in 行を FP32 行として誤って拾わない（fail-open 防止）。

    `managed:true`（CUDA managed memory 配置）行は device-only 配置の行と
    `(framework, task, device, size, mode, tf32)` キーが一致しうる。除外しないと
    `_pick_row_for_gate` との不整合により、出現順次第で表が managed 行を拾い、表とゲート判定が
    食い違う。`_pick_row_for_gate`／`_reuse_row_invalid_reason` と同じ除外条件をここにも適用する。
    """
    for r in rows:
        if (
            r["framework"] == fw
            and r["task"] == task
            and r["device"] == device
            and r["mode"] == mode
            and (r.get("tf32", False) is True) == tf32
            and r.get("managed", False) is not True
            and r.get("device_checksum", False) is not True
            and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
        ):
            if size is None:
                return r
            row_size = r.get("size")
            if _valid_gate_size(row_size) and row_size == size:
                return r
    return None


def devices_in(rows, task, mode="fresh", tf32=False):
    """`task`／`mode` に一致するデバイス一覧（`DEVICE_ORDER` 順）を返す。

    `tf32`（既定 `False`）: `get()` と同じ `r.get("tf32", False)` 一致規約でデバイスを絞り込む。
    既定 `False` の呼び出し元（(a) GEMM 節・(a') reuse 節）が、TF32 opt-in 専用に計測された
    デバイス（FP32 gemm 行を持たない）まで拾って「計測不可」プレースホルダ行を作らないようにするため
    （TF32 専用行は別途 (a-tf32) 節が表示する）。

    `get()` と同じ理由で `managed:true` 行を除外する。除外しないと managed 計測のみ存在し
    device-only 計測が存在しない（本来「計測不可」の）デバイスを「計測済み」として含めてしまう。
    """
    present = {
        r["device"]
        for r in rows
        if r["task"] == task
        and r["mode"] == mode
        and (r.get("tf32", False) is True) == tf32
        and r.get("managed", False) is not True
        and r.get("device_checksum", False) is not True
        and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
    }
    return [d for d in DEVICE_ORDER if d in present]


def _get_train_infer_row(rows, fw, task, device, mode="fresh"):
    """train/infer 表示節（(b)/(c)）専用の行取得。既定の FP32
    （`tf32=False`）行を優先し、無ければ TF32 強制フレームワーク（burn
    CUDA 等）の行をフォールバックとして返す。戻り値は `(row, is_tf32)`
    （該当行が無ければ `(None, False)`）。

    burn の CUDA
    train/infer は常時 TF32（FP32 厳密経路を持たない。
    `bench-burn/src/main.rs` の `tf32: cli.device == "cuda"`）で
    記録されるが、`get()` の既定 `tf32=False` のみで探索すると burn
    CUDA train/infer 行が「計測不可」表示になり、成功した計測が欠測
    として消える。GEMM の `--tf32` opt-in（同一フレームワークが
    FP32/TF32 両方の行を持ちうるため既定 FP32 探索から除外し、TF32 行は
    別途 (a-tf32) 節が表示する）とは異なり、train/infer では TF32 が
    当該フレームワーク・デバイスの唯一の実測値であるため、表示側では
    フォールバックとして拾う（精度条件が異なることは呼び出し元が
    `is_tf32` を見て列に注記する）。
    """
    row = get(rows, fw, task, device, mode=mode, tf32=False)
    if row is not None:
        return row, False
    row = get(rows, fw, task, device, mode=mode, tf32=True)
    if row is not None:
        return row, True
    return None, False


def _devices_in_train_infer(rows, task, mode="fresh"):
    """train/infer 表示節（(b)/(c)）専用のデバイス一覧（`DEVICE_ORDER`
    順）。`devices_in()` と異なり `tf32` の値を問わず union で集める
    （`_get_train_infer_row` と対になるヘルパー。理由は同関数の
    docstring 参照）。

    `managed:true` 行は除外する。`_get_train_infer_row` は `get()`（managed 行を除外済み）を
    使うため、ここで除外しないと `--managed` 限定計測しか無いデバイスが一覧に挙がる一方で
    行が引けず、(b)/(c) 節が「計測不可」と誤表示する。
    """
    present = {
        r["device"]
        for r in rows
        if r["task"] == task
        and r["mode"] == mode
        and r.get("managed", False) is not True
        and r.get("device_checksum", False) is not True
        and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
    }
    return [d for d in DEVICE_ORDER if d in present]


# 本体の数値一致契約と同一（`.claude/rules/coding-rust.md`「バックエンド構成」節）:
# 相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満。ここを緩めない。
#
# 正は `crates/tensor-core/src/tolerance.rs`（RELATIVE_TOLERANCE /
# ABSOLUTE_RESCUE_THRESHOLD。`backend-cpu::parity` は再エクスポート）。本ハーネスは独立 workspace
# （deps-policy.md 第 9 区分）で本体クレートを import できないため値をここへ再定義しており、
# 本体側だけが変更されると静かに乖離しうる。乖離は `summarize_test.py::ToleranceDriftTests` が
# 本体ソースを直接読んで機械照合し fail-closed に検出する。
# 数値一致契約（tolerance 定数・checksums_match）は checksum_contract.py を
# 単一真実源として参照する（分散定義の禁止）。
# sys.path に依存しないファイルパス指定 import（テストと同じ方式）。
_CONTRACT_SPEC = importlib.util.spec_from_file_location(
    "checksum_contract",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "checksum_contract.py"),
)
_checksum_contract = importlib.util.module_from_spec(_CONTRACT_SPEC)
_CONTRACT_SPEC.loader.exec_module(_checksum_contract)
CHECKSUM_ABS_TOL = _checksum_contract.CHECKSUM_ABS_TOL
CHECKSUM_REL_TOL = _checksum_contract.CHECKSUM_REL_TOL
checksums_match = _checksum_contract.checksums_match

# 要素単位検証の閾値。CHECKSUM_* と同値（本体契約と揃える
# ための独立の名前。JSONL 側の生成は `bench-common::parity::{PARITY_ABS_TOL,
# PARITY_REL_TOL}` を正とし、判定はバイナリ側で完結する。本ツールは判定済み
# の parity_fail_count 等を読むだけで、ここでは閾値を再適用しない）。
PARITY_ABS_TOL = CHECKSUM_ABS_TOL
PARITY_REL_TOL = CHECKSUM_REL_TOL

# 参照値選択の優先順。GEMM の入力は全フレームワーク共通
# なので、最も検証済みの経路（CPU・fresh）から優先的に参照を取る。
_REFERENCE_PRIORITY = [
    ("fandhe-ai", "cpu"),
    ("candle", "cpu"),
    ("burn", "cpu"),
]


def _priority_rank(row):
    """`_REFERENCE_PRIORITY` 上の (framework, device) の優先順位を返す。

    該当が無ければ `_REFERENCE_PRIORITY` の長さ（最下位）を返す。
    """
    key = (row["framework"], row["device"])
    for i, cand in enumerate(_REFERENCE_PRIORITY):
        if cand == key:
            return i
    return len(_REFERENCE_PRIORITY)




def gemm_checksum_reference(rows):
    """size ごとの GEMM checksum 参照値を選ぶ。

    優先順は `_REFERENCE_PRIORITY`（fandhe-ai/cpu → candle/cpu → burn/cpu、いずれも fresh）。
    ただし優先経路の値も無条件では採用しない: 同一 size の候補群から相互一致クラスタ
    （`checksums_match` で相互一致する集合）のうち最大のものを求め、そのクラスタが 2 件以上
    （＝真の多数派が存在する）なのに優先経路の値がそのクラスタに属さない場合は、孤立した誤値と
    みなして採用せず、次の優先経路 → 多数決クラスタの順にフォールバックする。全候補が互いに
    不一致（最大クラスタが 1 件）の場合は多数派による否定ができないため、優先経路の値を信頼する。
    クラスタサイズが同点の場合は、ファイル内の出現順ではなく `_REFERENCE_PRIORITY` 上の
    最上位メンバーを含むクラスタを優先する（出現順依存だと GPU 行が先に現れたとき CPU 優先経路の
    checksum が不当に無効判定されうる）。

    候補が 1 件も無い、または相互一致クラスタが 2 件未満で優先経路にも該当が無い場合は
    突合不能として None を返す。

    `candidate_count` は同一 size の fresh 行の総数。1 以下（この JSONL ファイル内に比較対象の
    行が無い）の場合、`gemm_checksum_mismatches` はその size を「無効」と誤判定しない
    （クロスチェック不能と実データの不整合を区別するため。例: `results-rtx3060.jsonl` は
    fandhe-ai/cuda のみで、checksum 自体は正当）。呼び出し側（`section` のデータ有効性節）も
    candidate_count<=1 の行を「一致」と誤表示せず「突合不能」と区別する
    （`gemm_checksum_unverifiable` 参照）。

    戻り値: {size: (ref_value, ref_source_label, candidate_count)}

    `size` は `_valid_gate_size` で検証済みの値のみを対象にする（本関数は `target_gate` の起点
    〈`gemm_checksum_mismatches` 経由〉から呼ばれ、外部 JSONL の `size` が不正値だと集合化・
    `sorted()` で例外終了しうる。不正な size の行はここで黙って除外する〈size 自体の妥当性判定は
    `target_gate` 側の `_valid_gate_size` 検査が別途「判定不能」として明示する〉）。
    """
    # `tf32` 行はここでは除外する。TF32 は FP32 と異なる精度で計算するため、FP32 行と混在させると
    # 多数決クラスタ・優先経路の判定が TF32 行に引きずられ、正当な FP32 行を「孤立した誤値」と
    # 誤判定しうる（fail-open）。TF32 行自身の checksum 妥当性検証は `section()` の TF32 専用節
    # （`_tf32_gemm_reference`）が担う。
    #
    # `managed:true` 行も除外する。`_row_key` が managed を区別しないため、同一
    # `(framework, device, size, mode)` の managed 行と device-only 行が衝突し、片方の
    # checksum 相違がもう片方（既定配置）へ誤伝播しうる（`get()`／`devices_in()` と同じ除外条件）。
    sizes = sorted(
        {
            r["size"]
            for r in rows
            if r["task"] == "gemm"
            and _valid_gate_size(r.get("size"))
            and r.get("tf32", False) is not True
            and r.get("managed", False) is not True
            and r.get("device_checksum", False) is not True
            and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
        }
    )
    result = {}
    for size in sizes:
        candidates = [
            r
            for r in rows
            if r["task"] == "gemm"
            and r["size"] == size
            and r["mode"] == "fresh"
            and r.get("tf32", False) is not True
            and r.get("managed", False) is not True
            and r.get("device_checksum", False) is not True
            and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
        ]

        # 相互一致するクラスタのうち最大のものを先に求める（多数派の把握）。
        # クラスタサイズが同点の場合は、出現順（GPU 行が先に現れるか）ではなく
        # `_REFERENCE_PRIORITY` 上の最上位メンバーを含むクラスタを優先する（さもないと CPU 優先経路の
        # checksum が不当に「孤立した誤値」判定されうる）。それも同点なら最初に見つかった
        # クラスタを使う（決定的な順序）。
        best_cluster = []
        best_rank = len(_REFERENCE_PRIORITY)
        for r in candidates:
            cluster = [
                c for c in candidates if checksums_match(c["checksum"], r["checksum"])
            ]
            cluster_rank = min(
                (_priority_rank(c) for c in cluster), default=len(_REFERENCE_PRIORITY)
            )
            if len(cluster) > len(best_cluster) or (
                len(cluster) == len(best_cluster) and cluster_rank < best_rank
            ):
                best_cluster = cluster
                best_rank = cluster_rank

        ref = None
        ref_label = None
        for fw, device in _REFERENCE_PRIORITY:
            hit = next(
                (r for r in candidates if r["framework"] == fw and r["device"] == device),
                None,
            )
            if hit is None:
                continue
            if len(best_cluster) >= 2 and hit not in best_cluster:
                # 真の多数派クラスタが存在するのに優先経路の値がそこに
                # 属さない＝孤立した誤値。優先経路として採用しない。
                continue
            ref = hit["checksum"]
            ref_label = f"{fw}/{device}/fresh"
            break
        if ref is None and len(best_cluster) >= 2:
            # 多数決フォールバック（優先経路の該当なし、または孤立値として
            # 却下された場合）。
            rep = best_cluster[0]
            ref = rep["checksum"]
            ref_label = f"{rep['framework']}/{rep['device']}/fresh（多数決）"
        result[size] = (ref, ref_label, len(candidates))
    return result


def gemm_checksum_mismatches(rows):
    """GEMM 行のうち参照値と不一致なものを列挙する。

    reuse 行も同一 size の参照（fresh 由来）に対して突合する（fresh/reuse は
    同一入力のため）。train/infer は対象外（モジュール docstring 参照）。
    同一 size の fresh 行が 1 件以下（クロスチェックできる他行が無い）場合は
    「突合不能」を報告しない（`gemm_checksum_reference` docstring 参照）。

    戻り値: [(row, ref_value_or_None, ref_label_or_None), ...]
    """
    reference = gemm_checksum_reference(rows)
    mismatches = []
    for r in rows:
        if r["task"] != "gemm":
            continue
        # TF32 行は FP32 参照との単純突合対象から除外する（専用の妥当性検証は `section()` の
        # TF32 節が担う）。
        if r.get("tf32", False) is True:
            continue
        # `managed:true` 行などの別系列行も除外する。突合対象に含めると `_row_key` を介した下流の辞書
        # （`mismatch_by_key`／`gemm_mismatch_map`）で device-only 行と同一キーに登録され、
        # managed 行固有の checksum 相違が正常な device-only 行の「不一致」として誤伝播しうる。
        # managed 配置固有の checksum 妥当性検証（off/on 完全一致）は
        # `compare_managed_ab.py::evaluate_cell` が担う。
        if r.get("managed", False) is True or r.get("device_checksum", False) is True or "graph" in r or "readout" in r or "metal_split_k" in r or r.get("pinned_h2d", False) is True:
            continue
        # `reference` のキーは `_valid_gate_size` 検証済みの size のみ
        # （`gemm_checksum_reference` docstring 参照）。`r["size"]` が unhashable 値だと
        # `dict.get()` 自体が `TypeError` を送出し、本関数を起点で呼ぶ `target_gate` が例外終了する。
        # 不正な size の行はここでは扱わず、判定不能レコード化は呼び出し元（`target_gate` の
        # `invalid_size_rows`）の責務とする。
        if not _valid_gate_size(r.get("size")):
            continue
        ref, ref_label, candidate_count = reference.get(r["size"], (None, None, 0))
        if ref is None:
            if candidate_count >= 2:
                mismatches.append((r, None, None))
            continue
        if not checksums_match(r["checksum"], ref):
            mismatches.append((r, ref, ref_label))
    return mismatches


def gemm_checksum_unverifiable(rows):
    """突合不能（比較対象が候補 1 件以下）な GEMM 行を列挙する。

    `candidate_count<=1`（この JSONL 内に同一 size の他フレームワーク／他デバイス行が無く、
    相互突合できない）の行を、データ有効性節で「全 checksum 一致」と表示すると、突合していないのに
    検証済みと誤認させる。そうした行を明示的に区別して報告するために使う
    （`gemm_checksum_reference` の `candidate_count` を参照。値の正当性自体は否定しない）。

    戻り値: [row, ...]
    """
    reference = gemm_checksum_reference(rows)
    unverifiable = []
    for r in rows:
        if r["task"] != "gemm":
            continue
        # `gemm_checksum_mismatches` と同じ理由で TF32 行を除外する。
        if r.get("tf32", False) is True:
            continue
        # 同じ理由で `managed:true` 行などの別系列行も除外する。除外しないと、checksum 突合対象外の
        # managed 行が突合不能候補・`section()` の `verified_total`（突合不能キーに含まれない行を
        # 「相互突合できた」と計上する集計）へ混入し、突合していない行を「検証済み」と誤表示しうる
        # （fail-open）。managed 配置固有の checksum 妥当性検証（off/on 完全一致）は
        # `compare_managed_ab.py::evaluate_cell` が担う。
        if r.get("managed", False) is True or r.get("device_checksum", False) is True or "graph" in r or "readout" in r or "metal_split_k" in r or r.get("pinned_h2d", False) is True:
            continue
        # `gemm_checksum_mismatches` と同じ理由（不正 size での `dict.get()` 例外終了防止）で、
        # 不正な size の行はここでは扱わない。
        if not _valid_gate_size(r.get("size")):
            continue
        _, _, candidate_count = reference.get(r["size"], (None, None, 0))
        if candidate_count <= 1:
            unverifiable.append(r)
    return unverifiable


def _is_plain_number(v):
    """`bool` は `int` のサブクラスのため `isinstance(v, (int, float))` だけ
    では `True`/`False` を数値として通してしまう。JSON の `parity_*` 4
    フィールドは常に数値または `null`（非有限センチネル）であるべきで、
    誤って `bool` が混入した場合も無効として扱いたい（fail-closed。
    security.md A03 と同じ「外部入力の型を信頼しない」思想）。

    Python の `json` モジュールは既定で `NaN`/`Infinity`/`-Infinity` を
    パース可能にする（RFC 8259 非準拠の拡張）ため、型が `float` であっても
    `math.isfinite()` を別途要求する（外部 JSONL の `NaN` が型検査だけでは弾けず "ok" 判定へ
    通ってしまうため）。

    `int` は Python では任意精度で常に有限（`NaN`/`Infinity` になり得ない）ため
    `math.isfinite()` を適用しない。適用すると内部で `float` へ変換され、桁数の大きい `int`
    （例: `parity_total: 10**1000`）で `OverflowError` が発生し、"fail" 判定を返す前に集計全体が
    例外終了してしまう。`int` は有限として扱い、後続の値域・整数性・期待要素数検証
    （`parity_status`）で妥当性を判定する。
    """
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return math.isfinite(v)


def _non_integral(v):
    """`v` が整数値でない `float` かどうかを判定する。

    `float(total) != int(total)` のような整数性検証は、`total` が桁数の
    大きい `int`（`_is_plain_number` により通過済み）の場合に `float()`
    変換で `OverflowError` を送出する（上記 `_is_plain_number` と同じ
    問題）。`int` は変換なしに自明に整数値であるため、`float` の場合の
    みを判定対象とする。
    """
    return isinstance(v, float) and not v.is_integer()


def _valid_gate_size(v):
    """`size` フィールドを set 内包・`sorted()`・突合比較へ渡す前に検証する。

    producer 契約（`bench-common::parse_cli_from` の `--size`）上 `size` は
    常に正の整数だが、外部 JSONL の値は型・値域未検証のまま信頼できない
    （security.md「外部フォーマットのパース時検証（A03）」）。配列・
    オブジェクト等の unhashable な値は `{r["size"] for r in ...}` の集合化で
    `TypeError: unhashable type` を、文字列と整数の混在は `sorted()` の
    比較演算で `TypeError` を、それぞれ送出し集計全体を例外終了させうる。

    `bool` は Python では `int` のサブクラスのため、後続の `_is_plain_number`
    に処理を委ねる前にここで明示的に弾く（`True == 1` により `_pick_row_for_gate`/
    `_train_reuse_row_invalid_reason` の突合で `size: true` の行が
    `size=1` の行として誤って選ばれうる。`_is_plain_number` も内部で
    `isinstance(v, bool)` を弾いているため機能的には冗長だが、本関数の
    契約〈bool を size として許容しない〉を独立に読み取れるようにする）。
    """
    if isinstance(v, bool):
        return False
    return _is_plain_number(v) and not _non_integral(v) and int(v) > 0


def _format_maybe_huge(v):
    """指数表記フォーマット（`f"{v:.3e}"`）は桁数の大きい `int` に対し
    内部で `float` 変換が発生し `OverflowError` になる（`_is_plain_number`
    と同根の問題）。報告用文字列の生成で集計全体を例外終了させないよう、
    フォーマット失敗時は `str()` へフォールバックする（fail-closed）。
    """
    try:
        return f"{v:.3e}"
    except OverflowError:
        return str(v)


def parity_status(row):
    """GEMM 行の要素単位検証結果を判定する。

    戻り値: "unverified" | "fail" | "ok"

    既存 4 キーの判定に加え、`parity_scaled_abs_bound`／`parity_scaled_abs_rescued`
    （`bench-common::parity` の第 3 救済項の診断値。承認済み契約:
    `docs/candle-parity-tolerance-contract-decision.md` §8）が**両方存在する場合のみ**
    追加検証する（新 2 キーがともに欠損の 4 キー行の挙動は変わらない）。一方のみ存在（部分欠損）・
    不正値・`bound=null`（非有限入力センチネル）・`framework=="fandhe-ai"` での `rescued>0` は
    いずれも "fail"（判定は `compare_gemm_gate.py::_parity_check` と同じ整合条件）。

    - "unverified": `parity_fail_count`・`parity_total`・`parity_max_abs_err`・
      `parity_max_rel_err` の 4 キーが**すべて**存在しない（旧形式 JSONL）。`row.get(...)` では
      「キー欠損」と「JSON `null`（非有限センチネル）」を区別できないため、キーの存在を先に検査する。
      4 キーの一部だけが欠けている場合は部分的に破損・改変された JSONL であり、"unverified" では
      なく "fail"（fail-closed。"unverified" だと `invalid_reasons()` に含まれず、GFLOP/s が有効値と
      して表示され `--strict` も通過してしまう）。
    - "fail": 上記に該当せず、4 フィールドのいずれかの型が不正（キー欠損・数値でない・`null`・
      非有限）、`parity_total`/`parity_fail_count` が整数値でない、値域が不正（`parity_total` が
      0 以下、`parity_fail_count` が負または `parity_total` 超過、誤差 2 項が負）、`parity_total` が
      GEMM の期待要素数（`size * size`）と不一致、または `parity_fail_count > 0`。期待要素数との
      完全一致を要求するのは、GEMM 結果のごく一部しか検証していない破損・改変 JSONL（例:
      `parity_total=1, parity_fail_count=0`）を "ok" にしないため。基準の `size` は本ツールが
      自ファイルから読んだ `row["size"]`（parity_* とは独立の情報源）で、数値型の非負整数で
      なければ期待要素数を算出できず "fail"。
    - "ok": 4 フィールドすべてが妥当な数値・整数値・値域で、`parity_total` が `size * size` と
      完全一致し、`parity_fail_count == 0`。

    比較対象の精度クラス: burn `tf32: true` 行の `parity_scaled_abs_bound` は
    `bench-common::parity::PrecisionClass::Tf32`（`u=2^-11`）で計算されうる（fandhe-ai 行は
    `verify_strict` のため構造的に対象外・candle 行は `PrecisionClass::F32`）。本関数は
    `compare_gemm_gate.py::_parity_check` と同じ判定式レプリカを維持するのみで `u` の再計算はしない。
    """
    parity_keys = (
        "parity_fail_count",
        "parity_total",
        "parity_max_abs_err",
        "parity_max_rel_err",
    )
    # 新契約のキー（`parity_scaled_abs_bound`／`parity_scaled_abs_rescued`）は旧 4 キーと独立に
    # 存在しうる。旧 4 キー欠損のみで "unverified" とすると、新 2 キーの一方が残った部分破損行が
    # 「未検証（旧形式）」表示で検証をすり抜ける。旧 4 + 新 2 の 6 キーすべてが欠損する場合に限り
    # 旧形式として "unverified" とし、それ以外の部分欠損は下記の通常検証へ進めて fail-closed に
    # "fail" 判定させる。
    new_keys_for_unverified_check = (
        "parity_scaled_abs_bound",
        "parity_scaled_abs_rescued",
    )
    if all(k not in row for k in parity_keys + new_keys_for_unverified_check):
        return "unverified"
    fail_count = row.get("parity_fail_count")
    total = row.get("parity_total")
    max_abs = row.get("parity_max_abs_err")
    max_rel = row.get("parity_max_rel_err")
    if not _is_plain_number(fail_count) or not _is_plain_number(total):
        return "fail"
    if not _is_plain_number(max_abs) or not _is_plain_number(max_rel):
        return "fail"
    # 整数性検証: total・
    # fail_count は要素数のカウントであり非整数値（例: 1.5）は不正入力。
    if _non_integral(total) or _non_integral(fail_count):
        return "fail"
    total = int(total)
    fail_count = int(fail_count)
    # 値域検証: total は正、
    # fail_count は [0, total] の範囲、誤差 2 項は非負でなければならない。
    if total <= 0:
        return "fail"
    if fail_count < 0 or fail_count > total:
        return "fail"
    if max_abs < 0 or max_rel < 0:
        return "fail"
    # 期待要素数検証: GEMM は size×size 要素の正方行列であるため、parity_total は size*size と
    # 完全一致しなければならない。row["size"] は本ツールが自ファイルから読んだ信頼できる値
    # （JSONL の parity_* とは独立の情報源）。
    size = row.get("size")
    if not _is_plain_number(size) or _non_integral(size) or int(size) < 0:
        return "fail"
    expected_total = int(size) * int(size)
    if total != expected_total:
        return "fail"
    if fail_count > 0:
        return "fail"

    # 承認済み契約（`docs/candle-parity-tolerance-contract-decision.md` §8）下の第 3 救済項
    # フィールド（`parity_scaled_abs_bound`／`parity_scaled_abs_rescued`）を、**両方存在する
    # 場合のみ**追加検証する。新 2 キーがともに欠損の旧形式 JSONL は "ok" のまま
    # （履歴ファイル集計・`results/summary.md` の再生成結果を変えない）。一方のみ存在（部分欠損）は
    # 破損・改変 JSONL として "fail"（compare_gemm_gate.py `_parity_check` と同じキー集合ポリシー）。
    new_keys = ("parity_scaled_abs_bound", "parity_scaled_abs_rescued")
    has_new = [k in row for k in new_keys]
    if any(has_new) and not all(has_new):
        return "fail"
    if all(has_new):
        bound = row.get("parity_scaled_abs_bound")
        rescued = row.get("parity_scaled_abs_rescued")
        if bound is None:
            return "fail"
        if not _is_plain_number(bound) or bound < 0:
            return "fail"
        if not _is_plain_number(rescued) or _non_integral(rescued):
            return "fail"
        rescued = int(rescued)
        if rescued < 0 or rescued > total or rescued + fail_count > total:
            return "fail"
        # 整合検査（判定式のレプリカを作らない。`compare_gemm_gate.py`
        # `_parity_check` と同じ整合条件）: 救済要素は
        # `!legacy_pass ∧ diff <= bound` の定義上 `diff >= CHECKSUM_ABS_TOL`
        # かつ `bound >= diff` を満たすため、`rescued > 0` なら
        # `bound >= CHECKSUM_ABS_TOL` が必要。
        if rescued > 0 and bound < _checksum_contract.CHECKSUM_ABS_TOL:
            return "fail"
        # 承認スコープ (b-2)「比較対象側限定」: fandhe-ai 側は全経路 `verify_strict`
        # （`bench-common/src/parity.rs`）のため構造的に rescued は常に 0。0 でなければ
        # 計装前提が崩れている。
        if row.get("framework") == "fandhe-ai" and rescued > 0:
            return "fail"
    return "ok"


def gemm_parity_failures(rows):
    """`parity_status(r) == "fail"` の gemm 行を列挙する。"""
    return [r for r in rows if r["task"] == "gemm" and parity_status(r) == "fail"]


def gemm_parity_unverified(rows):
    """`parity_status(r) == "unverified"`（旧形式 JSONL）の gemm 行を列挙する。"""
    return [r for r in rows if r["task"] == "gemm" and parity_status(r) == "unverified"]


def _parity_reason(row):
    """表・データ有効性節向けの「無効（要素誤差超過）」理由テキスト。

    `parity_status(row) != "fail"` の場合は `None` を返す。
    """
    if parity_status(row) != "fail":
        return None
    fail_count = row.get("parity_fail_count")
    total = row.get("parity_total")
    max_abs = row.get("parity_max_abs_err")
    max_rel = row.get("parity_max_rel_err")
    fail_str = (
        f"{fail_count}/{total}"
        if _is_plain_number(fail_count) and _is_plain_number(total)
        else "?"
    )
    abs_str = _format_maybe_huge(max_abs) if _is_plain_number(max_abs) else "null"
    rel_str = _format_maybe_huge(max_rel) if _is_plain_number(max_rel) else "null"
    reason = f"要素誤差超過 fail={fail_str}, max_abs={abs_str}, max_rel={rel_str}"
    # 新 2 キー（救済項の診断値）が存在する場合は理由文字列へ併記する（不正値でも表示できるよう
    # `_is_plain_number` チェックを都度行う。値が読めなければ "?"）。
    if "parity_scaled_abs_bound" in row or "parity_scaled_abs_rescued" in row:
        bound = row.get("parity_scaled_abs_bound")
        rescued = row.get("parity_scaled_abs_rescued")
        bound_str = (
            _format_maybe_huge(bound) if _is_plain_number(bound) else ("null" if bound is None else "?")
        )
        rescued_str = str(rescued) if _is_plain_number(rescued) else "?"
        reason += f", rescued={rescued_str}, bound={bound_str}"
    return reason


def _tf32_element_check_note(row, preason):
    """(a-tf32) 節「要素単位検証」列の表示文字列。

    `preason`（呼び出し元が計算済みの `_parity_reason(row)` の結果。二重計算を避けるため引数で
    受け取る）が `None` でなければ "無効"（理由自体はフレームワーク列側に表示済み）。

    `preason is None` は `parity_status(row) in {"ok", "unverified"}` のいずれかを意味する
    （`_parity_reason` は "fail" のときのみ非 `None`）。parity キー欠損の旧形式 JSONL は
    "unverified" で、要素単位検証を受けていないため "ok" と表示してはならない。
    `parity_status` を再判定し "未検証（旧形式）" と区別する。

    `None`（`parity_status == "ok"`）のときは既定 "ok" だが、
    `framework == "burn"` かつ `tf32 is True` かつ
    `parity_scaled_abs_rescued > 0` の行のみ、精度クラス TF32
    （`u=2^-11`）で救済されたことを注記する（判定式の再計算はせず表示の
    みを行う。`rescued` は外部 JSONL 由来のため `_is_plain_number`／
    `_non_integral` で再検証してから表示する。security.md A03）。
    """
    if preason is not None:
        return "無効"
    if parity_status(row) == "unverified":
        return "未検証（旧形式）"
    if row.get("framework") != "burn" or row.get("tf32") is not True:
        return "ok"
    rescued = row.get("parity_scaled_abs_rescued")
    if not _is_plain_number(rescued) or _non_integral(rescued) or rescued <= 0:
        return "ok"
    return f"ok（精度クラス TF32〈u=2^-11〉救済 {int(rescued)} 要素）"


def _row_key(r):
    # `tf32` をキーへ含める。同一 `(framework, device, size, mode)` で FP32 行と TF32 opt-in 行が
    # 同一ファイルへ同居しうる（`docs/cuda-tf32-optin-api-decision.md`）ため、含めないと
    # `mismatch_by_key`/`unverifiable_keys` 等の辞書で片方が上書きされ、無効判定（checksum 不一致・
    # parity 失敗）の付記先を取り違える（fail-open）。
    #
    # `managed` も同じ理由でキーへ含める。`gemm_checksum_mismatches` 側で managed 行自体は
    # 除外済みだが、`_row_key` が区別しないままだと、将来 managed 行を対象に含めた場合や別集合で
    # キー衝突が再発しうるため、多重防御として明示的に区別する。
    return (
        r["framework"],
        r["device"],
        r["size"],
        r["mode"],
        r.get("tf32", False) is True,
        r.get("managed", False) is True,
        r.get("device_checksum", False) is True,
        r.get("graph"),
    )


# 目標達成ゲート（--target）専用のヘルパー群。`section()`（Markdown 表生成）とは独立に、同じ
# 無効判定規則（checksum 突合・要素単位検証・train reuse 突合）を再適用して「達成／未達／
# 判定不能」を機械的に判定する。`section()` の戻り値シグネチャ（6-tuple）を変えないため、
# 無効判定は `gemm_checksum_mismatches`/`_parity_reason`/`_safe_time_s`/`_safe_finite_number`/
# `checksums_match` を再利用しつつ、train reuse の判定のみ `_train_reuse_row_invalid_reason` として
# 複製する（`section()` 内の (b') ループは表示副作用〈stderr warning・Markdown 行〉を持ち、
# 直接共有すると warning が重複出力される。ゲート判定は無音で理由文字列のみ返す）。


def _pick_row_for_gate(rows, fw, task, device, size):
    """ゲート判定に使う行を選ぶ: reuse 行があれば優先し、無ければ fresh。

    `size` は必須（唯一の呼び出し元 `target_gate` は `_valid_gate_size` で検証済みの整数を常に
    渡す）。`size=None`（size 条件なし）を許容すると、複数 size を持つフレームワークで後述の
    重複検出が「異なる size の行が複数ある」を「重複キー」と誤検知するため、必須引数にしている。

    戻り値は `(row, mode, dup_reason, used_tf32)`。該当行が無ければ
    `(None, None, None, False)`。gemm/train/infer いずれも fandhe-ai に reuse 行が存在しうる
    （infer は `predict_resident` 経由の reuse モード）。reuse 行が無い（他フレームワークの行・
    reuse 未対応のバージョンの fandhe-ai 行等）場合は fresh へフォールバックする。

    `used_tf32`: 選ばれた行が TF32 フォールバック（後述）経由なら
    `True`。呼び出し元（`target_gate`）はこれを見て達成／未達判定に
    「TF32 強制計測」の注記を添える（精度条件が FP32 と異なることを
    黙って隠さないため）。

    同じ `(framework, task, device, size, mode)` に複数行が存在する場合は
    `dup_reason`（`None` 以外）を返し `row`/`mode` は `None` にする
    （`get()` の最初の一致だけを採用すると、同一キーに正常行と壊れた行が混在した場合に出現順次第で
    遅い〈未達を示す〉fandhe-ai 行を握りつぶし「達成」を返す fail-open になるため、重複自体を
    判定不能として扱う）。

    TF32 フォールバック: gemm は `--tf32` opt-in（同一フレームワークが FP32/TF32 両方の行を持ちうる）
    のため TF32 行を判定対象から除外する（既定 FP32 との混同・fail-open 防止）。一方 train/infer は
    burn の CUDA 実行が常時 TF32（FP32 厳密経路なし。`bench-burn/src/main.rs` の
    `tf32: cli.device == "cuda"`）で、TF32 行を除外すると成功した burn CUDA 計測が「未計測」判定に
    なる（表示側 `_get_train_infer_row` と同じ根本原因）。train/infer では TF32 行がそのフレームワーク・
    デバイスの唯一の実測値のため、FP32（`tf32=False`）行が 1 件も無い場合に限り TF32 行へ
    フォールバックする。
    """
    tf32_candidates = (False,) if task == "gemm" else (False, True)
    for tf32_value in tf32_candidates:
        for mode in ("reuse", "fresh"):
            # `r.get("size")` を `_valid_gate_size` で検証してから比較する（直接 `r["size"]` を
            # 読むと `size` キー欠損行で `KeyError`、`bool` 混入行で `True == 1` による意図しない
            # 一致が起こりうる。不正な size の行は一致しないものとして扱う。fail-closed）。
            matches = [
                r
                for r in rows
                if r["framework"] == fw
                and r["task"] == task
                and r["device"] == device
                and r["mode"] == mode
                and (r.get("tf32", False) is True) == tf32_value
                # `managed:true`（CUDA managed memory 配置）行はゲート判定の対象外（既定 device-only
                # 配置との速度混同・fail-open 防止）。`tf32` と異なり他に device-only 行が無い
                # フレームワークのフォールバック事情がないため、無条件に除外する
                # （`docs/backend-cuda-managed-placement-decision.md`）。
                and r.get("managed", False) is not True
                and r.get("device_checksum", False) is not True
                and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
                and _valid_gate_size(r.get("size"))
                and r.get("size") == size
            ]
            if len(matches) > 1:
                return (
                    None,
                    None,
                    (
                        f"重複キー: framework={fw}, task={task}, device={device}, "
                        f"size={size}, mode={mode}, tf32={tf32_value} の行が "
                        f"{len(matches)} 件あり一意に選べない"
                    ),
                    False,
                )
            if matches:
                return matches[0], mode, None, tf32_value
    return None, None, None, False


def _reuse_row_invalid_reason(rows, r, task):
    """`task`・mode="reuse" 行の無効理由を返す（有効なら `None`）。

    train 用の判定ロジック（`_train_reuse_row_invalid_reason`）を task 引数で一般化したもの
    （infer の `predict_resident` reuse 行にも同一規則を適用するため）。`section()` の (b')/(c')
    ループと同一の判定規則（時間値の検証・同一フレームワーク内 fresh 行との checksum 突合）を、
    表示副作用なしで単一行に適用する。fresh 行が存在しない（比較対象なし）場合でも、reuse 自身の
    checksum が有限値であることは独立に検証する（突合先が無いだけで reuse 計測結果そのものの
    正当性は別問題であり、fresh の有無に関わらず fail-closed に検査する。`section()` の同節
    コメント参照）。

    fresh 側の検索は `r` と同一 `size` に限定する（`size` を渡さず `get()` を呼ぶと size 条件が
    無視され、複数 size が混在するデータで別 size の fresh 行と誤って突合される。正常な複数 size
    データが判定不能に倒れる、または壊れた reuse 行が別 size の先頭 fresh checksum と一致して
    無効判定をすり抜けるおそれがある）。

    同一 size の fresh 行が複数存在する場合は判定不能に倒す: `get()` は最初に一致した行だけを返し
    残りを検証しないため、checksum が一致する fresh 行が先に現れると他の不一致な fresh 行を
    握りつぶして「有効」判定してしまう fail-open がありうる（`_pick_row_for_gate` の重複キー検出は
    reuse 側のみを見るため、fresh 側 1 行を選ぶこの箇所は独立に検証が必要）。

    `task == "infer"` の行は `throughput_per_s` の有限正数チェックも行う（`section()` の (c')
    表示ループは `r_tps is None or r_tps <= 0` を無効としており、ここで検証しないと時間値・
    checksum が正常でも `throughput_per_s: null` の reuse 行が、表示では無効・ゲートでは
    「達成」と食い違う fail-open になる）。`train` は `throughput_per_s` を持たない行形状
    （`bench-common::Record` で train 系は常に `None`）のため対象外。
    """
    r_median = _safe_time_s(r.get("median_s"))
    r_q1 = _safe_time_s(r.get("q1_s"))
    r_q3 = _safe_time_s(r.get("q3_s"))
    r_init = _safe_time_s(r.get("init_s"))
    if r_median is None or r_q1 is None or r_q3 is None or r_init is None:
        return "時間値が不正な値"
    if task == "infer":
        r_tps = _safe_finite_number(r.get("throughput_per_s"))
        if r_tps is None or r_tps <= 0:
            return "throughput_per_s が不正な値"
    # `x.get("size")` を `_valid_gate_size` で検証してから比較する（直接 `x["size"]` を読むと
    # `size` キー欠損行で `KeyError`、`bool` 混入行で `True == 1` による意図しない一致が
    # 起こりうる。不正な size の行は一致しないものとして扱う。fail-closed）。`r`（reuse 行）は
    # `_pick_row_for_gate` 経由で有効な size を持つことが保証されているが、`r.get("size")` で取得し
    # 直接キーアクセスは避ける。
    fresh_matches = [
        x
        for x in rows
        if x["framework"] == r["framework"]
        and x["task"] == task
        and x["device"] == r["device"]
        and x["mode"] == "fresh"
        # `_pick_row_for_gate` と同じく managed:true 行を除外する（通常 fresh・managed fresh が
        # 各 1 件ずつある A/B 計測結果で「同一 size の fresh 行が複数」判定になり、判定可能な
        # reuse 行が判定不能になるのを防ぐ）。
        and x.get("managed", False) is not True
        # `_pick_row_for_gate` と同じく `graph` キーを持つ行（CUDA Graph capture A/B 計測。
        # `compare_graph_ab.py` が別途集計）を除外する（正式 train fresh 行と `graph:"on"` の
        # train fresh 行が同一 size で同居すると「fresh 行が複数」判定になる）。
        and "graph" not in x
                    and "readout" not in x
                    and "metal_split_k" not in x
                    and x.get("pinned_h2d", False) is not True
        and _valid_gate_size(x.get("size"))
        and x.get("size") == r.get("size")
    ]
    if len(fresh_matches) > 1:
        return f"同一 size の fresh 行が {len(fresh_matches)} 件あり突合先が一意に決まらない"
    # fresh が無い（突合対象なし）場合でも、reuse 自身の checksum が有限値であることは fresh の
    # 有無と独立に検証する（検証しないと、checksum が null/NaN の reuse 行と正常な target 側行の
    # 組合せを `target_gate` が達成と誤判定しうる。`section()` の表示側検証とは独立に、ゲート判定側にも
    # 同じ検証が必要。fail-closed に扱う）。
    r_checksum = _safe_finite_number(r.get("checksum"))
    if r_checksum is None:
        return "checksum が不正な値"
    if not fresh_matches:
        return None
    fresh = fresh_matches[0]
    fresh_median = _safe_time_s(fresh.get("median_s"))
    if fresh_median is None:
        return "fresh 側の時間値が不正な値"
    fresh_checksum = _safe_finite_number(fresh.get("checksum"))
    if fresh_checksum is None:
        return "checksum が不正な値"
    if not checksums_match(r_checksum, fresh_checksum):
        return "fresh と最終値不一致"
    return None


def _train_reuse_row_invalid_reason(rows, r):
    """`_reuse_row_invalid_reason(rows, r, "train")` の薄いラッパー。

    既存呼び出し元・テスト（`summarize_test.py`）との互換のため関数名を維持する。
    """
    return _reuse_row_invalid_reason(rows, r, "train")


def _gate_row_invalid_reason(rows, gemm_mismatch_map, row):
    """ゲート判定用の行無効理由（有効なら `None`）。

    task ごとに既存の無効判定規則を再適用する: gemm は checksum 不一致
    （`gemm_mismatch_map`。呼び出し側が `gemm_checksum_mismatches(rows)`
    から 1 回だけ構築し使い回す。行ごとに再計算すると size 数に対し
    O(n^2) になるため）と要素単位検証失敗（`_parity_reason`）、train・
    infer の reuse 行は `_reuse_row_invalid_reason`。train/infer の fresh 行には（`section()` 側にも）
    無効判定規則が無いため `None` を返す。
    """
    if row["task"] == "gemm":
        reasons = []
        if _row_key(row) in gemm_mismatch_map:
            reasons.append("checksum 不一致")
        preason = _parity_reason(row)
        if preason is not None:
            reasons.append(preason)
        return "; ".join(reasons) if reasons else None
    if row["task"] in ("train", "infer") and row["mode"] == "reuse":
        return _reuse_row_invalid_reason(rows, row, row["task"])
    return None


def _gate_devices(rows, target):
    """`target_gate` が列挙対象とするデバイス集合を返す。

    task 単位（`devices_in(rows, task, ...)`）ではなく **ファイル内の fandhe-ai/target 行全体**から
    デバイス集合を導出する。理由は 2 点:

    - `devices_in` は framework を絞らないため、`--target candle` 指定時に burn 専用デバイスまで
      対象に入り、双方未計測でも「fandhe-ai 未計測」の判定不能レコードが生成されてしまう。
      framework を `("fandhe-ai", target)` に限定して防ぐ。
    - task 単位で集合を作ると、あるデバイスで特定 task（例: train）が双方とも 0 件（実行時失敗等で
      丸ごと欠落）の場合、そのデバイス×task の組が一切生成されず（判定不能ではなく「存在しない」扱い）、
      後段の `gate_records_all` 集計が「全達成」を誤って通す。task をまたいでデバイス集合を 1 つに
      統一すれば、あるデバイスが他 task で計測されている限り当該デバイス×task の組が必ず列挙され、
      `fandhe_row`/`target_row` が `None` の場合の「未計測」判定（`target_gate` 内）で判定不能として
      捕捉される（run_all.sh/run_all_cuda.sh は 1 ファイル内で device ごとに gemm/train/infer を
      揃って計測するため、「デバイスは対象外」と「当該 task だけ欠落」を混同しない）。
    """
    present = {
        r["device"]
        for r in rows
        if r.get("framework") in ("fandhe-ai", target) and r.get("device") in DEVICE_ORDER
    }
    return [d for d in DEVICE_ORDER if d in present]


def target_gate(rows, target):
    """fandhe-ai と `target`（candle/burn）の中央値を同一ファイル内で
    突合し、達成／未達／判定不能を判定する。

    戻り値: dict のリスト。各要素のキーは `task`/`device`/`size`（fandhe-ai/target いずれの行にも
    当該 task・device の実測が 1 件も無い場合のみ `None`。それ以外は task を問わず実データの size を
    列挙する。train/infer も gemm と同じ経路で size 集合を実測から都度導出するため、複数 size が
    存在しても取りこぼさず全て判定する）/`fandhe_mode`/`target_mode`/`fandhe_median`/`target_median`/
    `ratio`（= target_median / fandhe_median）/`status`
    （"achieved"|"unmet"|"undeterminable"）/`reason`（判定不能の理由。
    achieved/unmet では `None`）/`note`（旧形式 gemm 行への注記など）。
    """
    mismatches = gemm_checksum_mismatches(rows)
    gemm_mismatch_map = {_row_key(r): (ref, ref_label) for r, ref, ref_label in mismatches}

    records = []
    devices = _gate_devices(rows, target)
    for task in GATE_TASKS:
        for device in devices:
            # サイズ集合は task を問わず実データから都度導出し、gemm と同じ経路で 1 size ごとに
            # 突合する。train/infer を `sizes = [None]` 固定にすると、`get()`/`_pick_row_for_gate` が
            # size=None を「size 条件なし（最初に一致した行を返す）」と扱うため、複数 size の行が
            # 混在したときに先頭の 1 行しか評価されず、他 size の未達・target 側の未計測が黙って
            # 無視されて「全達成」側へ fail-open する。
            #
            # gemm は `_pick_row_for_gate` が tf32=False の行のみを候補にする
            # （`tf32_candidates = (False,) if task == "gemm" else ...`）ため、`sizes`/
            # `invalid_size_rows` の導出元 `candidate_rows` に tf32=True の行を含めると、FP32 側に無い
            # size の TF32 専用行が `sizes` へ混入し、両フレームワークとも「該当行なし」の
            # undeterminable が誤生成されてゲートが失敗しうる。gemm では tf32=True の行を除外し、
            # `_pick_row_for_gate` が参照する母集団と size 集合の導出元を一致させる
            # （train/infer は tf32=True もフォールバック候補に含めるため除外しない）。
            candidate_rows = [
                r
                for r in rows
                if r["task"] == task
                and r["device"] == device
                and r["framework"] in ("fandhe-ai", target)
                and (task != "gemm" or r.get("tf32", False) is not True)
                # `_pick_row_for_gate` が managed:true 行を無条件除外するため、size 集合の導出元も
                # 揃える（除外先の size のみが混入して「該当行なし」の判定不能を誤生成するのを防ぐ。
                # 上記 tf32 除外と同じ理由）。
                and r.get("managed", False) is not True
                and r.get("device_checksum", False) is not True
                and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
            ]
            # 外部 JSONL 由来の `size` を検証せず set 内包・`sorted()` へ渡すと、配列／オブジェクト混入で
            # `unhashable type`、文字列と整数の混在で比較 `TypeError` となり集計全体が例外終了しうる。
            # producer 契約どおりの値（正の整数）のみを `sizes` に採用し、不正値の行は例外にせず
            # 判定不能レコードへ倒す（security.md A03）。
            invalid_size_rows = [r for r in candidate_rows if not _valid_gate_size(r.get("size"))]
            sizes = sorted({int(r["size"]) for r in candidate_rows if _valid_gate_size(r.get("size"))})
            if invalid_size_rows:
                records.append(
                    {
                        "task": task,
                        "device": device,
                        "size": None,
                        "fandhe_mode": None,
                        "target_mode": None,
                        "fandhe_median": None,
                        "target_median": None,
                        "ratio": None,
                        "status": "undeterminable",
                        "reason": (
                            f"{task} の size が不正な値（正の整数以外）の行が "
                            f"{len(invalid_size_rows)} 件"
                        ),
                        "note": None,
                    }
                )
            if not sizes:
                # このデバイスでは task が fandhe-ai/target 双方とも 0 件（size が 1 つも無い）。
                # `for size in sizes` を素通りさせると、このデバイス×task の組が gate_records_all へ
                # 現れず「全達成」の誤判定に加担するため、size=None の判定不能レコードを積む。
                # ただし不正 size 行がある場合は上記で既に積んでいるため重複追加は避ける。
                if not invalid_size_rows:
                    records.append(
                        {
                            "task": task,
                            "device": device,
                            "size": None,
                            "fandhe_mode": None,
                            "target_mode": None,
                            "fandhe_median": None,
                            "target_median": None,
                            "ratio": None,
                            "status": "undeterminable",
                            "reason": f"{task} 未計測（fandhe-ai/target 双方 0 件）",
                            "note": None,
                        }
                    )
                continue
            for size in sizes:
                fandhe_row, fandhe_mode, fandhe_dup_reason, fandhe_used_tf32 = _pick_row_for_gate(
                    rows, "fandhe-ai", task, device, size
                )
                target_row, target_mode, target_dup_reason, target_used_tf32 = _pick_row_for_gate(
                    rows, target, task, device, size
                )
                record = {
                    "task": task,
                    "device": device,
                    "size": size,
                    "fandhe_mode": fandhe_mode,
                    "target_mode": target_mode,
                    "fandhe_median": None,
                    "target_median": None,
                    "ratio": None,
                    "status": "undeterminable",
                    "reason": None,
                    "note": None,
                }
                if fandhe_dup_reason is not None or target_dup_reason is not None:
                    parts = [r for r in (fandhe_dup_reason, target_dup_reason) if r is not None]
                    record["reason"] = "; ".join(parts)
                    records.append(record)
                    continue
                if fandhe_row is None:
                    record["reason"] = "fandhe-ai 未計測"
                    records.append(record)
                    continue
                if target_row is None:
                    record["reason"] = f"{target} 未計測"
                    records.append(record)
                    continue
                freason = _gate_row_invalid_reason(rows, gemm_mismatch_map, fandhe_row)
                treason = _gate_row_invalid_reason(rows, gemm_mismatch_map, target_row)
                if freason is not None or treason is not None:
                    parts = []
                    if freason is not None:
                        parts.append(f"fandhe-ai: {freason}")
                    if treason is not None:
                        parts.append(f"{target}: {treason}")
                    record["reason"] = "無効データ（" + "; ".join(parts) + "）"
                    records.append(record)
                    continue
                fandhe_median = _safe_time_s(fandhe_row.get("median_s"))
                target_median = _safe_time_s(target_row.get("median_s"))
                if fandhe_median is None or target_median is None:
                    record["reason"] = "時間値が不正"
                    records.append(record)
                    continue
                record["fandhe_median"] = fandhe_median
                record["target_median"] = target_median
                record["ratio"] = target_median / fandhe_median
                # 旧形式（要素単位検証キー欠損）gemm 行は判定は行うが、一度も要素単位検証を
                # 受けていない点を注記する（実装計画 §3「旧形式（parity 未検証）行」）。
                notes = []
                if (
                    fandhe_row["task"] == "gemm" and parity_status(fandhe_row) == "unverified"
                ) or (target_row["task"] == "gemm" and parity_status(target_row) == "unverified"):
                    notes.append("未検証（旧形式）")
                # train/infer の TF32 フォールバック（`_pick_row_for_gate`）で選ばれた行は burn CUDA 等の
                # 常時 TF32 実行で、FP32 と精度条件が異なる。時間比較そのものは有効だが、精度条件の
                # 違いを黙って隠さないよう注記する（security.md の fail-closed 方針と同じ透明性の趣旨）。
                tf32_parties = []
                if fandhe_used_tf32:
                    tf32_parties.append("fandhe-ai")
                if target_used_tf32:
                    tf32_parties.append(target)
                if tf32_parties:
                    notes.append(
                        "TF32 強制計測（" + "・".join(tf32_parties) + "。FP32 と精度条件が異なる）"
                    )
                if notes:
                    record["note"] = "; ".join(notes)
                if fandhe_median <= target_median:
                    record["status"] = "achieved"
                else:
                    record["status"] = "unmet"
                records.append(record)
    return records


def target_gate_section(rel, records, target):
    """target_gate() の結果を 1 ファイル分の Markdown 節へ整形する。

    `device`/`task`/`mode` は `DEVICE_ORDER`/`GATE_TASKS`/
    `_TRAIN_PHASES_MODES` allowlist 由来の値のみで構成される
    `records`（`target_gate` が生成）から来るため、JSONL の生文字列を
    未検証のまま Markdown へ流さない（既存 (b'') 節と同じ方針）。
    """
    lines = [f"### 集計対象: {rel}\n"]
    lines.append(
        f"| タスク | デバイス | N | fandhe-ai 中央値 | {target} 中央値 | "
        "比（target/fandhe） | 判定 | 備考 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    unmet = []
    undeterminable = []
    for rec in records:
        device_label = DEVICE_LABEL.get(rec["device"], rec["device"])
        size_label = str(rec["size"]) if rec["size"] is not None else "-"
        key = f"{rec['task']}/{device_label}"
        if rec["size"] is not None:
            key += f"/N={rec['size']}"
        if rec["status"] == "undeterminable":
            fandhe_col = (
                f"{fmt_ms(rec['fandhe_median'])}（{rec['fandhe_mode']}）"
                if rec["fandhe_median"] is not None
                else "-"
            )
            target_col = (
                f"{fmt_ms(rec['target_median'])}（{rec['target_mode']}）"
                if rec["target_median"] is not None
                else "-"
            )
            ratio_col = "-"
            status_col = f"判定不能（{rec['reason']}）"
            undeterminable.append(f"{key}（{rec['reason']}）")
        else:
            fandhe_col = f"{fmt_ms(rec['fandhe_median'])}（{rec['fandhe_mode']}）"
            target_col = f"{fmt_ms(rec['target_median'])}（{rec['target_mode']}）"
            ratio_col = f"{rec['ratio']:.2f} 倍"
            if rec["status"] == "achieved":
                status_col = "達成"
            else:
                status_col = "**未達**"
                unmet.append(key)
        note_col = rec["note"] or ""
        lines.append(
            f"| {rec['task']} | {device_label} | {size_label} | {fandhe_col} | "
            f"{target_col} | {ratio_col} | {status_col} | {note_col} |"
        )
    lines.append("")
    lines.append("未達一覧:")
    lines.extend([f"- {u}" for u in unmet] if unmet else ["- なし"])
    lines.append("")
    lines.append("判定不能一覧:")
    lines.extend([f"- {u}" for u in undeterminable] if undeterminable else ["- なし"])
    lines.append("")
    return lines


# `bench-fandhe --task train --phases` が出力する `task:"train_phases"` 行の集計（(b'') 節）。
# 既存の `get`/`devices_in`/gemm 系関数・(b')（`task == "train"` のみ読む）はこのタスク値を
# 読まないため、以下のヘルパーは他節から独立している。


def _train_phases_groups(rows):
    """`task == "train_phases"` 行を `(device, mode)` ごとにグループ化する
    （出現順を保持）。fandhe-ai 単独タスクのためフレームワーク横断の集約は
    行わない（bench-candle/bench-burn は `--phases` を実装しない。README
    「train --phases」節参照）。

    `device`/`mode` は外部 JSONL 由来のためグループ化キーへ使う前に型・allowlist 検証する
    （security.md A03）。配列・オブジェクト等の unhashable な値が辞書キーになり `TypeError` で
    集計全体が例外終了するのを防ぐほか、想定外の device/mode 文字列が (b'') 節に無検証で紛れ込む
    のも防ぐ。不正な行は集計対象から除外し `skipped` として返す（呼び出し元が警告を出す）。

    戻り値: (groups, skipped)
    groups: {(device, mode): [row, ...]}
    skipped: [row, ...]（device/mode が不正だった行）
    """
    groups = {}
    skipped = []
    for r in rows:
        if r.get("task") != "train_phases":
            continue
        # `managed:true` 行（CUDA managed memory 配置。`compare_managed_ab.py` が別途 A/B 集計）は、
        # 同一 `(device, mode)` に device-only 行と混在すると `_train_phases_validate` の
        # `phase_index` 重複検査を誤発火させ、正常な行まで無効化されうる。無効行ではないため
        # `skipped`（不正値扱い）には含めず静かに除外する。
        if r.get("managed", False) is True or r.get("device_checksum", False) is True or "graph" in r or "readout" in r or "metal_split_k" in r or r.get("pinned_h2d", False) is True:
            continue
        device = r.get("device")
        mode = r.get("mode")
        if not (isinstance(device, str) and device in DEVICE_ORDER) or mode not in _TRAIN_PHASES_MODES:
            skipped.append(r)
            continue
        groups.setdefault((device, mode), []).append(r)
    return groups, skipped


def _train_phases_devices(groups):
    """`_train_phases_groups` が返した `groups` のキー `(device, mode)` を
    DEVICE_ORDER → mode（fresh → reuse）の順で返す。"""

    def rank(key):
        device, mode = key
        device_rank = DEVICE_ORDER.index(device) if device in DEVICE_ORDER else len(DEVICE_ORDER)
        mode_rank = 0 if mode == "fresh" else 1
        return (device_rank, mode_rank)

    return sorted(groups.keys(), key=rank)


def _train_phases_validate(group_rows, mode):
    """1 つの `(device, mode)` グループ内の `train_phases` 行を検証する。

    外部 JSONL 由来の `phase`/`phase_index`/時間値は使用前に検証する
    （security.md A03。他節と同じ `_safe_time_s`/`_is_plain_number` 方針）。

    - `phase` は producer 側（`bench_common::validate_phase_name`）と同じ
      `[a-z0-9_]+`（非空）allowlist、`phase_index` は非負整数でなければ
      ならない（不正・重複はその行を無効として個別に報告する）。非空文字列チェックのみでは
      改行・`|` 等を含む値が通過し Markdown 表へ無加工出力されうる。
    - `phase_index` の重複に加え、`phase` 名自体の重複（異なる `phase_index` に同じ `phase` 名を
      混入させる手組み JSON）も無効とする（`step_total` が複数存在する場合に最初の行だけを分母に
      使ってしまう不整合を防ぐ）。
    - `median_s`/`q1_s`/`q3_s`（reuse 行は `init_s` も）は `_safe_time_s`
      で検証する。
    - `step_total` phase が存在しない・複数存在する・`step_total` の
      `median_s` が不正な場合、本グループ全体を無効とする（比の分母が
      一意に決まらないため）。
    - 各 phase の中央値が `step_total` の中央値を上回る（計時区間の
      合計が全体を超過する不整合）場合もその行を無効とする。
    - 上記の個別行検証を通過しても、mode ごとの必須 phase 名の集合・
      `phase_index` 順序・件数（`_TRAIN_PHASES_REQUIRED_PHASES`。producer
      側 `bench-fandhe/src/main.rs` の `PHASE_*` 定数と同期）に完全一致
      しなければ本グループ全体を無効とする（`step_total` 行さえ残っていれば `backward` 等の
      必須 phase 行が欠落していても有効、とはしない）。

    戻り値: (entries, invalid, step_total_median, phase_set_reason)
    entries: [{"phase": str, "median": float|None, "q1": float|None,
               "q3": float|None, "reason": str|None}, ...]
             （有効な phase_index を持つ行は昇順、それ以外は末尾）
    invalid: bool（本グループに 1 件以上の無効行があるか）
    step_total_median: float|None（比の分母。一意に決まらなければ None）
    phase_set_reason: str|None（必須 phase 集合・順序・件数の不一致理由。
                       一致していれば None）
    """
    invalid = False
    keyed = {}
    unresolved = []
    for r in group_rows:
        phase = r.get("phase")
        phase_index = r.get("phase_index")
        phase_ok = _valid_phase_name(phase)
        index_ok = (
            _is_plain_number(phase_index)
            and not _non_integral(phase_index)
            and int(phase_index) >= 0
        )
        if not phase_ok or not index_ok:
            invalid = True
            unresolved.append((phase if phase_ok else "?", r, "phase/phase_index が不正な値"))
            continue
        pi = int(phase_index)
        if pi in keyed:
            invalid = True
            unresolved.append((phase, r, f"phase_index {pi} が重複"))
            continue
        keyed[pi] = (phase, r)

    name_to_pis = {}
    for pi, (phase, _r) in keyed.items():
        name_to_pis.setdefault(phase, []).append(pi)
    duplicate_names = {name for name, pis in name_to_pis.items() if len(pis) > 1}
    if duplicate_names:
        invalid = True

    step_total_pis = name_to_pis.get("step_total", [])
    if len(step_total_pis) != 1:
        invalid = True
        step_total_median = None
    else:
        step_total_median = _safe_time_s(keyed[step_total_pis[0]][1].get("median_s"))
        if step_total_median is None:
            invalid = True

    entries = []
    for pi in sorted(keyed):
        phase, r = keyed[pi]
        # `step_total`（比率の分母。ゼロ除算回避のため 0 秒を許容しない）
        # のみ `_safe_time_s`（> 0）を使い、他の phase は sub-ns 区間の 0 値を許容する
        # `_safe_phase_time_s`（>= 0）を使う（`_safe_phase_time_s` docstring 参照）。
        time_validator = _safe_time_s if phase == "step_total" else _safe_phase_time_s
        median = time_validator(r.get("median_s"))
        q1 = time_validator(r.get("q1_s"))
        q3 = time_validator(r.get("q3_s"))
        reason = None
        if median is None or q1 is None or q3 is None:
            reason = "時間値が不正な値"
        if reason is None and r.get("mode") == "reuse" and _safe_time_s(r.get("init_s")) is None:
            reason = "init_s が不正な値"
        if reason is None and phase in duplicate_names:
            reason = f"phase 名 '{phase}' が重複"
        if (
            reason is None
            and step_total_median is not None
            and median is not None
            and median > step_total_median * (1.0 + 1e-9)
        ):
            reason = "step_total 比が 100% を超過"
        if reason is not None:
            invalid = True
        entries.append({"phase": phase, "median": median, "q1": q1, "q3": q3, "reason": reason})
    for phase, r, reason in unresolved:
        entries.append({"phase": phase, "median": None, "q1": None, "q3": None, "reason": reason})

    # 必須 phase 名の集合・`phase_index` 順序・件数を突合する。`keyed` は個別行検証を通過した行のみを
    # 含むため、欠落・余剰・順序違いのいずれも `actual_order != required` として検出できる
    # （同名 phase の重複は上記 `duplicate_names` 側で既に invalid 化済みだが、`actual_order` にも
    # 重複が残るため二重に不一致となり結果は変わらない）。
    phase_set_reason = None
    required = _TRAIN_PHASES_REQUIRED_PHASES.get(mode)
    if required is not None:
        actual_order = tuple(keyed[pi][0] for pi in sorted(keyed))
        if actual_order != required:
            invalid = True
            missing = [p for p in required if p not in name_to_pis]
            extra = [p for p in name_to_pis if p not in required]
            details = []
            if missing:
                details.append(f"欠落: {', '.join(missing)}")
            if extra:
                details.append(f"未知: {', '.join(extra)}")
            if not details:
                details.append("phase の並び順が想定と不一致")
            phase_set_reason = f"mode={mode!r} の必須 phase 集合と不一致（{'; '.join(details)}）"

    return entries, invalid, step_total_median, phase_set_reason


def _train_phases_section(rel, rows):
    """(b'') 節の Markdown 行を生成する。`train_phases` 行が無ければ
    `([], False)`（節自体を出力しない。既存 (a')/(b') と同じ方針）。
    """
    groups, skipped = _train_phases_groups(rows)
    if not groups and not skipped:
        return [], False

    lines = ["### (b'') MLP 学習 1 step のフェーズ分解（イシュー #1009）\n"]
    any_invalid = False
    for r in skipped:
        any_invalid = True
        print(
            f"warning: {rel}: train_phases 行の device={r.get('device')!r}/"
            f"mode={r.get('mode')!r} が不正な値 — 集計対象外",
            file=sys.stderr,
        )
    for device, mode in _train_phases_devices(groups):
        group_rows = groups[(device, mode)]
        entries, invalid, step_total_median, phase_set_reason = _train_phases_validate(group_rows, mode)
        any_invalid = any_invalid or invalid
        device_label = DEVICE_LABEL.get(device, device or "?")
        lines.append(f"#### {device_label} / {mode}\n")
        if invalid:
            for e in entries:
                if e["reason"] is not None:
                    print(
                        f"warning: {rel}: train_phases {device}/{mode}/{e['phase']} "
                        f"— {e['reason']} — 無効データとして表示",
                        file=sys.stderr,
                    )
            if step_total_median is None:
                print(
                    f"warning: {rel}: train_phases {device}/{mode} "
                    "の step_total 行が欠落または不正 — 比の算出不能",
                    file=sys.stderr,
                )
            if phase_set_reason is not None:
                print(
                    f"warning: {rel}: train_phases {device}/{mode} — {phase_set_reason}",
                    file=sys.stderr,
                )
        if mode == "reuse":
            init_val = next(
                (_safe_time_s(r.get("init_s")) for r in group_rows if r.get("init_s") is not None),
                None,
            )
            init_col = fmt_ms(init_val) if init_val is not None else "無効な値"
            lines.append(f"初期化(init_s): {init_col}\n")
        lines.append("| フェーズ | 中央値 | Q1 | Q3 | step_total 比 |")
        lines.append("| --- | --- | --- | --- | --- |")
        median_total = 0.0
        median_total_valid = bool(entries)
        for e in entries:
            phase_col = f"{e['phase']}（無効: {e['reason']}）" if e["reason"] else e["phase"]
            median_col = fmt_ms(e["median"]) if e["median"] is not None else "無効な値"
            q1_col = fmt_ms(e["q1"]) if e["q1"] is not None else "無効な値"
            q3_col = fmt_ms(e["q3"]) if e["q3"] is not None else "無効な値"
            if e["median"] is not None and step_total_median is not None:
                ratio_col = f"{e['median'] / step_total_median * 100:.1f}%"
            else:
                ratio_col = "-"
            lines.append(f"| {phase_col} | {median_col} | {q1_col} | {q3_col} | {ratio_col} |")
            if e["phase"] != "step_total":
                if e["median"] is None or e["reason"] is not None:
                    # 無効行（重複 phase 名等）は合計に含めない。含めると
                    # 例えば同名 phase の重複混入が「フェーズ合計」へ二重
                    # 計上され、無効データの影響が集計値へ紛れ込む。
                    median_total_valid = False
                else:
                    median_total += e["median"]
        if median_total_valid:
            lines.append(
                f"\n- フェーズ合計（中央値の和。参考値: 中央値は加法的でないため "
                f"step_total と一致しない場合がある）: {fmt_ms(median_total)}"
            )
        lines.append("")
    return lines, any_invalid


# `task:"gemm_phases"` 行の集計（(a'') 節）。reuse の計測境界に残る H2D／D2H／同期の固定費が
# candle 比を押し下げているという推定（#1142 §4.3・§8）を、`_train_phases_*` と同じ検証方針
# （必須 phase 名・順序・件数の完全一致・時間値 allowlist・`step_total`〈gemm 側は `iter_total`〉比の
# 100% 超過検出）で実測確定する。`train_phases` と同じく他節から独立している（(a) GEMM 節・
# `--target` ゲート・checksum 突合・parity 集計は `task == "gemm"` のみを読み `gemm_phases` を
# 無視する。`_matching_rows`／`gemm_checksum_mismatches` の呼び出し元参照）。


def _gemm_phases_groups(rows):
    """`task == "gemm_phases"` 行を `(device, mode, size)` ごとにグループ化
    する（出現順を保持）。`device`/`mode`/`size` は外部 JSONL 由来のため
    型・allowlist 検証してからグループ化キーへ使う
    （`_train_phases_groups` と同じ理由・同じ方針）。

    戻り値: (groups, skipped)
    """
    groups = {}
    skipped = []
    for r in rows:
        if r.get("task") != "gemm_phases":
            continue
        # `_train_phases_groups` と同じ理由で `managed:true` 行を無効行扱いせず静かに除外する
        # （`compare_managed_ab.py` が別途 A/B 集計する）。
        if r.get("managed", False) is True or r.get("device_checksum", False) is True or "graph" in r or "readout" in r or "metal_split_k" in r or r.get("pinned_h2d", False) is True:
            continue
        device = r.get("device")
        mode = r.get("mode")
        size = r.get("size")
        size_ok = _is_plain_number(size) and not _non_integral(size) and int(size) > 0
        if (
            not (isinstance(device, str) and device in DEVICE_ORDER)
            or mode not in _GEMM_PHASES_MODES
            or not size_ok
        ):
            skipped.append(r)
            continue
        groups.setdefault((device, mode, int(size)), []).append(r)
    return groups, skipped


def _gemm_phases_split_runs(group_rows, mode):
    """`_gemm_phases_groups` が返した 1 グループ（`(device, mode, size)` が
    同一）の行を、実行単位（1 回のハーネス起動が出力する
    phase 0..len(required)-1 の連番 1 セット）ごとに分割する。

    producer（`bench-fandhe`）は `run_id` 等の実行識別子を出力しない（`bench_common::
    PhaseRecord::to_json_line` 参照）ため、同一 `(device, mode, size)` のハーネスを複数回実行して
    1 つの raw JSONL へ追記すると、複数回分の `phase_index` 列（各回 0 始まり）が同一グループへ
    混在する。`_gemm_phases_validate` は 1 実行分を前提にするため、分割せず渡すと 2 回目以降の
    行がすべて「`phase_index` が重複」＝無効と誤判定される
    （例: `results/raw/results-dgx-gemm-phases-0.6.0-extra.jsonl`）。

    分割方針（fail-closed）: `phase_index` の再出現を無条件に run 境界とすると、完全な run
    （0..N-1）の直後に重複した末尾 index と不完全な残り行が続く壊れた入力が、2 つの「正常な」
    run に再構成されて `_gemm_phases_validate` を通過し、`--strict` が exit 0 になる
    （fail-open。security.md A03）。そこで新しい run は次の 2 条件を両方満たす場合にのみ開始する:
      (a) 現在の行の `phase_index` が 0 である
      (b) 直前までに集めた現在の run が `_GEMM_PHASES_REQUIRED_PHASES[mode]` の必須 phase 名・
          順序・件数を完全一致で満たしている（`_is_complete_run` で判定）
    どちらか一方でも満たさない `phase_index` の重複は run 境界とせず現在の run に残し、
    `_gemm_phases_validate` の `phase_index` 重複検査でエラーとして表面化させる。
    `phase_index` が無い／不正な行も現在の run へ残し、`_gemm_phases_validate` 側の
    allowlist 検証に委ねる。

    `mode` が `_GEMM_PHASES_REQUIRED_PHASES` に存在しない（未知の
    mode）場合は run 境界を判定する基準（必須 phase 集合）が無いため
    分割せず 1 run として扱う（`_gemm_phases_validate` 側の
    mode 不明・phase 集合不一致判定に委ねる）。

    戻り値: [[row, ...], ...]（各要素が 1 実行分）
    """
    required = _GEMM_PHASES_REQUIRED_PHASES.get(mode)
    if required is None:
        return [group_rows]

    def _row_index(r):
        idx = r.get("phase_index")
        if _is_plain_number(idx) and not _non_integral(idx) and int(idx) >= 0:
            return int(idx)
        return None

    def _is_complete_run(rows):
        """`rows`（現在集めている run）が `required` の必須 phase 名・
        順序・件数を完全一致で満たしているかを判定する。件数が異なる
        時点で早期に False を返す（余剰行を含む run を「完了」と
        誤判定しない）。
        """
        if len(rows) != len(required):
            return False
        indexed = []
        for r in rows:
            phase = r.get("phase")
            idx = _row_index(r)
            if idx is None or not _valid_phase_name(phase):
                return False
            indexed.append((idx, phase))
        indexed.sort(key=lambda t: t[0])
        if [i for i, _ in indexed] != list(range(len(required))):
            return False
        return tuple(p for _, p in indexed) == required

    runs = []
    current = []
    for r in group_rows:
        idx_key = _row_index(r)
        if idx_key == 0 and current and _is_complete_run(current):
            runs.append(current)
            current = []
        current.append(r)
    if current:
        runs.append(current)
    return runs


def _gemm_phases_devices(groups):
    """`_gemm_phases_groups` が返した `groups` のキー `(device, mode, size)`
    を DEVICE_ORDER → size 昇順の順で返す（mode は現状 "reuse" のみ）。
    """

    def rank(key):
        device, _mode, size = key
        device_rank = DEVICE_ORDER.index(device) if device in DEVICE_ORDER else len(DEVICE_ORDER)
        return (device_rank, size)

    return sorted(groups.keys(), key=rank)


def _gemm_phases_validate(group_rows, mode):
    """1 つの `(device, mode, size)` グループ内の `gemm_phases` 行を検証
    する。`_train_phases_validate` と同じ検証方針（外部 JSONL 由来の
    `phase`/`phase_index`/時間値の allowlist 検証・`iter_total`（本節の
    分母。`train_phases` の `step_total` に相当）の一意性・各 phase 中央値
    が `iter_total` を超過しないこと・必須 phase 名の集合・順序・件数の
    完全一致）を `_GEMM_PHASES_REQUIRED_PHASES`・`"iter_total"` 分母で
    適用する。

    戻り値: (entries, invalid, iter_total_median, phase_set_reason)
    """
    invalid = False
    keyed = {}
    unresolved = []
    for r in group_rows:
        phase = r.get("phase")
        phase_index = r.get("phase_index")
        phase_ok = _valid_phase_name(phase)
        index_ok = (
            _is_plain_number(phase_index)
            and not _non_integral(phase_index)
            and int(phase_index) >= 0
        )
        if not phase_ok or not index_ok:
            invalid = True
            unresolved.append((phase if phase_ok else "?", r, "phase/phase_index が不正な値"))
            continue
        pi = int(phase_index)
        if pi in keyed:
            invalid = True
            unresolved.append((phase, r, f"phase_index {pi} が重複"))
            continue
        keyed[pi] = (phase, r)

    name_to_pis = {}
    for pi, (phase, _r) in keyed.items():
        name_to_pis.setdefault(phase, []).append(pi)
    duplicate_names = {name for name, pis in name_to_pis.items() if len(pis) > 1}
    if duplicate_names:
        invalid = True

    denom_pis = name_to_pis.get("iter_total", [])
    if len(denom_pis) != 1:
        invalid = True
        iter_total_median = None
    else:
        iter_total_median = _safe_time_s(keyed[denom_pis[0]][1].get("median_s"))
        if iter_total_median is None:
            invalid = True

    entries = []
    for pi in sorted(keyed):
        phase, r = keyed[pi]
        time_validator = _safe_time_s if phase == "iter_total" else _safe_phase_time_s
        median = time_validator(r.get("median_s"))
        q1 = time_validator(r.get("q1_s"))
        q3 = time_validator(r.get("q3_s"))
        reason = None
        if median is None or q1 is None or q3 is None:
            reason = "時間値が不正な値"
        if reason is None and r.get("mode") == "reuse" and _safe_time_s(r.get("init_s")) is None:
            reason = "init_s が不正な値"
        if reason is None and phase in duplicate_names:
            reason = f"phase 名 '{phase}' が重複"
        if (
            reason is None
            and iter_total_median is not None
            and median is not None
            and median > iter_total_median * (1.0 + 1e-9)
        ):
            reason = "iter_total 比が 100% を超過"
        if reason is not None:
            invalid = True
        entries.append({"phase": phase, "median": median, "q1": q1, "q3": q3, "reason": reason})
    for phase, r, reason in unresolved:
        entries.append({"phase": phase, "median": None, "q1": None, "q3": None, "reason": reason})

    phase_set_reason = None
    required = _GEMM_PHASES_REQUIRED_PHASES.get(mode)
    if required is not None:
        actual_order = tuple(keyed[pi][0] for pi in sorted(keyed))
        if actual_order != required:
            invalid = True
            missing = [p for p in required if p not in name_to_pis]
            extra = [p for p in name_to_pis if p not in required]
            details = []
            if missing:
                details.append(f"欠落: {', '.join(missing)}")
            if extra:
                details.append(f"未知: {', '.join(extra)}")
            if not details:
                details.append("phase の並び順が想定と不一致")
            phase_set_reason = f"mode={mode!r} の必須 phase 集合と不一致（{'; '.join(details)}）"

    return entries, invalid, iter_total_median, phase_set_reason


def _gemm_phases_section(rel, rows):
    """(a'') 節の Markdown 行を生成する。`gemm_phases` 行が無ければ
    `([], False)`（節自体を出力しない。`_train_phases_section` と同じ
    方針）。
    """
    groups, skipped = _gemm_phases_groups(rows)
    if not groups and not skipped:
        return [], False

    lines = ["### (a'') GEMM reuse 計測境界のフェーズ分解（イシュー #1182）\n"]
    any_invalid = False
    for r in skipped:
        any_invalid = True
        print(
            f"warning: {rel}: gemm_phases 行の device={r.get('device')!r}/"
            f"mode={r.get('mode')!r}/size={r.get('size')!r} が不正な値 — 集計対象外",
            file=sys.stderr,
        )
    for device, mode, size in _gemm_phases_devices(groups):
        group_rows = groups[(device, mode, size)]
        # 同一 (device, mode, size) に複数回分のハーネス実行結果が連結されている場合
        # （`_gemm_phases_split_runs` docstring 参照）に備え、実行単位へ分割してから
        # 1 実行ずつ検証・表示する。単一実行のみの場合は `runs == [group_rows]` となり
        # ヘッダーに run 番号を付けない（既存 JSONL・テストとの表示互換を維持）。
        runs = _gemm_phases_split_runs(group_rows, mode)
        multi_run = len(runs) > 1
        for run_index, run_rows in enumerate(runs, start=1):
            entries, invalid, iter_total_median, phase_set_reason = _gemm_phases_validate(run_rows, mode)
            any_invalid = any_invalid or invalid
            device_label = DEVICE_LABEL.get(device, device or "?")
            run_suffix = f" / run {run_index}/{len(runs)}" if multi_run else ""
            lines.append(f"#### {device_label} / {mode} / N={size}{run_suffix}\n")
            if invalid:
                for e in entries:
                    if e["reason"] is not None:
                        print(
                            f"warning: {rel}: gemm_phases {device}/{mode}/N={size}{run_suffix}/{e['phase']} "
                            f"— {e['reason']} — 無効データとして表示",
                            file=sys.stderr,
                        )
                if iter_total_median is None:
                    print(
                        f"warning: {rel}: gemm_phases {device}/{mode}/N={size}{run_suffix} "
                        "の iter_total 行が欠落または不正 — 比の算出不能",
                        file=sys.stderr,
                    )
                if phase_set_reason is not None:
                    print(
                        f"warning: {rel}: gemm_phases {device}/{mode}/N={size}{run_suffix} — {phase_set_reason}",
                        file=sys.stderr,
                    )
            init_val = next(
                (_safe_time_s(r.get("init_s")) for r in run_rows if r.get("init_s") is not None),
                None,
            )
            init_col = fmt_ms(init_val) if init_val is not None else "無効な値"
            lines.append(f"初期化(init_s): {init_col}\n")
            lines.append("| フェーズ | 中央値 | Q1 | Q3 | iter_total 比 |")
            lines.append("| --- | --- | --- | --- | --- |")
            median_total = 0.0
            median_total_valid = bool(entries)
            for e in entries:
                phase_col = f"{e['phase']}（無効: {e['reason']}）" if e["reason"] else e["phase"]
                median_col = fmt_ms(e["median"]) if e["median"] is not None else "無効な値"
                q1_col = fmt_ms(e["q1"]) if e["q1"] is not None else "無効な値"
                q3_col = fmt_ms(e["q3"]) if e["q3"] is not None else "無効な値"
                if e["median"] is not None and iter_total_median is not None:
                    ratio_col = f"{e['median'] / iter_total_median * 100:.1f}%"
                else:
                    ratio_col = "-"
                lines.append(f"| {phase_col} | {median_col} | {q1_col} | {q3_col} | {ratio_col} |")
                if e["phase"] != "iter_total":
                    if e["median"] is None or e["reason"] is not None:
                        median_total_valid = False
                    else:
                        median_total += e["median"]
            if median_total_valid:
                lines.append(
                    f"\n- フェーズ合計（中央値の和。参考値: 中央値は加法的でないため "
                    f"iter_total と一致しない場合がある）: {fmt_ms(median_total)}"
                )
            lines.append("")
    return lines, any_invalid



# `task:"infer_phases"` 行の集計（(c'') 節。イシュー #1217）。`_gemm_phases_*`
# と同じ検証方針（必須 phase 名・順序・件数の完全一致・時間値 allowlist・
# `iter_total` 比の 100% 超過検出）を、`(mode, device_class)` ごとに異なる
# 必須 phase 集合（`_INFER_PHASES_REQUIRED_PHASES`）へ適用する。他節
# （(c) infer 節・`--target` ゲート・checksum 突合）は `task == "infer"`
# のみを読むため、本節の追加は既存表に影響しない
# （`_gemm_phases_section` docstring と同じ独立性）。


def _infer_phases_groups(rows):
    """`task == "infer_phases"` 行を `(device, mode, size)` ごとにグループ化
    する（出現順を保持）。`_gemm_phases_groups` と同じ理由・同じ方針で
    `device`/`mode`/`size` を allowlist 検証してからグループ化キーへ
    使う。

    戻り値: (groups, skipped)
    """
    groups = {}
    skipped = []
    for r in rows:
        if r.get("task") != "infer_phases":
            continue
        # `_train_phases_groups` と同じ理由で `managed:true` 行を無効行扱いせず静かに除外する
        # （`compare_managed_ab.py` が別途 A/B 集計する）。
        if r.get("managed", False) is True or r.get("device_checksum", False) is True or "graph" in r or "readout" in r or "metal_split_k" in r or r.get("pinned_h2d", False) is True:
            continue
        device = r.get("device")
        mode = r.get("mode")
        size = r.get("size")
        size_ok = _is_plain_number(size) and not _non_integral(size) and int(size) > 0
        if (
            not (isinstance(device, str) and device in DEVICE_ORDER)
            or mode not in _INFER_PHASES_MODES
            or not size_ok
        ):
            skipped.append(r)
            continue
        groups.setdefault((device, mode, int(size)), []).append(r)
    return groups, skipped


def _infer_phases_split_runs(group_rows, required):
    """`_infer_phases_groups` が返した 1 グループの行を、実行単位ごとに
    分割する。`_gemm_phases_split_runs` と同一の fail-closed 分割方針
    （新しい run は `phase_index == 0` かつ直前までの run が `required`
    の必須 phase 名・順序・件数を完全一致で満たす場合にのみ開始する）を
    適用する。`required` が `None`（`_INFER_PHASES_REQUIRED_PHASES` に
    存在しない `(mode, device_class)`）の場合は分割せず 1 run として
    扱う（`_infer_phases_validate` 側の判定に委ねる）。

    戻り値: [[row, ...], ...]（各要素が 1 実行分）
    """
    if required is None:
        return [group_rows]

    def _row_index(r):
        idx = r.get("phase_index")
        if _is_plain_number(idx) and not _non_integral(idx) and int(idx) >= 0:
            return int(idx)
        return None

    def _is_complete_run(rows):
        if len(rows) != len(required):
            return False
        indexed = []
        for r in rows:
            phase = r.get("phase")
            idx = _row_index(r)
            if idx is None or not _valid_phase_name(phase):
                return False
            indexed.append((idx, phase))
        indexed.sort(key=lambda t: t[0])
        if [i for i, _ in indexed] != list(range(len(required))):
            return False
        return tuple(p for _, p in indexed) == required

    runs = []
    current = []
    for r in group_rows:
        idx_key = _row_index(r)
        if idx_key == 0 and current and _is_complete_run(current):
            runs.append(current)
            current = []
        current.append(r)
    if current:
        runs.append(current)
    return runs


def _infer_phases_devices(groups):
    """`_infer_phases_groups` が返した `groups` のキー
    `(device, mode, size)` を DEVICE_ORDER → mode → size 昇順の順で返す。
    """

    def rank(key):
        device, mode, size = key
        device_rank = DEVICE_ORDER.index(device) if device in DEVICE_ORDER else len(DEVICE_ORDER)
        mode_rank = _INFER_PHASES_MODES.index(mode) if mode in _INFER_PHASES_MODES else 99
        return (device_rank, mode_rank, size)

    return sorted(groups.keys(), key=rank)


def _infer_phases_validate(group_rows, mode, device):
    """1 つの `(device, mode, size)` グループ内の `infer_phases` 行を検証
    する。`_gemm_phases_validate` と同じ検証方針を、`device_class`
    （`_infer_phases_device_class`）で決まる必須 phase 集合へ適用する。
    `device_class` が判定できない（allowlist 外）場合は必須 phase 集合
    自体を判定不能として扱う（fail-closed。`phase_set_reason` へ反映）。

    戻り値: (entries, invalid, iter_total_median, phase_set_reason)
    """
    invalid = False
    keyed = {}
    unresolved = []
    for r in group_rows:
        phase = r.get("phase")
        phase_index = r.get("phase_index")
        phase_ok = _valid_phase_name(phase)
        index_ok = (
            _is_plain_number(phase_index)
            and not _non_integral(phase_index)
            and int(phase_index) >= 0
        )
        if not phase_ok or not index_ok:
            invalid = True
            unresolved.append((phase if phase_ok else "?", r, "phase/phase_index が不正な値"))
            continue
        pi = int(phase_index)
        if pi in keyed:
            invalid = True
            unresolved.append((phase, r, f"phase_index {pi} が重複"))
            continue
        keyed[pi] = (phase, r)

    name_to_pis = {}
    for pi, (phase, _r) in keyed.items():
        name_to_pis.setdefault(phase, []).append(pi)
    duplicate_names = {name for name, pis in name_to_pis.items() if len(pis) > 1}
    if duplicate_names:
        invalid = True

    denom_pis = name_to_pis.get("iter_total", [])
    if len(denom_pis) != 1:
        invalid = True
        iter_total_median = None
    else:
        iter_total_median = _safe_time_s(keyed[denom_pis[0]][1].get("median_s"))
        if iter_total_median is None:
            invalid = True

    entries = []
    for pi in sorted(keyed):
        phase, r = keyed[pi]
        time_validator = _safe_time_s if phase == "iter_total" else _safe_phase_time_s
        median = time_validator(r.get("median_s"))
        q1 = time_validator(r.get("q1_s"))
        q3 = time_validator(r.get("q3_s"))
        reason = None
        if median is None or q1 is None or q3 is None:
            reason = "時間値が不正な値"
        if reason is None and r.get("mode") == "reuse" and _safe_time_s(r.get("init_s")) is None:
            reason = "init_s が不正な値"
        if reason is None and phase in duplicate_names:
            reason = f"phase 名 '{phase}' が重複"
        if (
            reason is None
            and iter_total_median is not None
            and median is not None
            and median > iter_total_median * (1.0 + 1e-9)
        ):
            reason = "iter_total 比が 100% を超過"
        if reason is not None:
            invalid = True
        entries.append({"phase": phase, "median": median, "q1": q1, "q3": q3, "reason": reason})
    for phase, r, reason in unresolved:
        entries.append({"phase": phase, "median": None, "q1": None, "q3": None, "reason": reason})

    phase_set_reason = None
    device_class = _infer_phases_device_class(device)
    required = _INFER_PHASES_REQUIRED_PHASES.get((mode, device_class))
    if required is None:
        phase_set_reason = (
            f"device={device!r}/mode={mode!r} の必須 phase 集合を判定できない"
        )
        invalid = True
    else:
        # `actual_order`（名前を `phase_index` 昇順で並べたものが `required` と一致するか）だけでは、
        # 名前の相対順序さえ正しければ `phase_index` の実値（0 始まり連番）は検証されない
        # （例: 10,11,12,13 でも `actual_order` は変化せず有効判定されてしまう）。producer 側
        # （`bench-fandhe --phases`）の契約は `phase_index` が `range(len(required))` の連番で
        # あることを前提にする（`_TRAIN_PHASES_REQUIRED_PHASES` 等と同じ契約）ため、これを
        # 明示的に検証する。
        actual_keys = sorted(keyed)
        actual_order = tuple(keyed[pi][0] for pi in actual_keys)
        keys_contiguous = actual_keys == list(range(len(required)))
        if actual_order != required or not keys_contiguous:
            invalid = True
            missing = [p for p in required if p not in name_to_pis]
            extra = [p for p in name_to_pis if p not in required]
            details = []
            if missing:
                details.append(f"欠落: {', '.join(missing)}")
            if extra:
                details.append(f"未知: {', '.join(extra)}")
            if actual_order == required and not keys_contiguous:
                details.append(
                    f"phase_index が 0 始まり連番でない（実際: {list(actual_keys)}）"
                )
            if not details:
                details.append("phase の並び順が想定と不一致")
            phase_set_reason = (
                f"device={device!r}/mode={mode!r} の必須 phase 集合と不一致（{'; '.join(details)}）"
            )

    return entries, invalid, iter_total_median, phase_set_reason


def _infer_phases_section(rel, rows):
    """(c'') 節の Markdown 行を生成する。`infer_phases` 行が無ければ
    `([], False)`（節自体を出力しない。`_gemm_phases_section`/
    `_train_phases_section` と同じ方針）。
    """
    groups, skipped = _infer_phases_groups(rows)
    if not groups and not skipped:
        return [], False

    lines = ["### (c'') 推論 1 反復のフェーズ分解（イシュー #1217）\n"]
    any_invalid = False
    for r in skipped:
        any_invalid = True
        print(
            f"warning: {rel}: infer_phases 行の device={r.get('device')!r}/"
            f"mode={r.get('mode')!r}/size={r.get('size')!r} が不正な値 — 集計対象外",
            file=sys.stderr,
        )
    for device, mode, size in _infer_phases_devices(groups):
        group_rows = groups[(device, mode, size)]
        device_class = _infer_phases_device_class(device)
        required = _INFER_PHASES_REQUIRED_PHASES.get((mode, device_class))
        runs = _infer_phases_split_runs(group_rows, required)
        multi_run = len(runs) > 1
        for run_index, run_rows in enumerate(runs, start=1):
            entries, invalid, iter_total_median, phase_set_reason = _infer_phases_validate(
                run_rows, mode, device
            )
            any_invalid = any_invalid or invalid
            device_label = DEVICE_LABEL.get(device, device or "?")
            run_suffix = f" / run {run_index}/{len(runs)}" if multi_run else ""
            lines.append(f"#### {device_label} / {mode} / batch={size}{run_suffix}\n")
            if invalid:
                for e in entries:
                    if e["reason"] is not None:
                        print(
                            f"warning: {rel}: infer_phases {device}/{mode}/batch={size}{run_suffix}/"
                            f"{e['phase']} — {e['reason']} — 無効データとして表示",
                            file=sys.stderr,
                        )
                if iter_total_median is None:
                    print(
                        f"warning: {rel}: infer_phases {device}/{mode}/batch={size}{run_suffix} "
                        "の iter_total 行が欠落または不正 — 比の算出不能",
                        file=sys.stderr,
                    )
                if phase_set_reason is not None:
                    print(
                        f"warning: {rel}: infer_phases {device}/{mode}/batch={size}{run_suffix} "
                        f"— {phase_set_reason}",
                        file=sys.stderr,
                    )
            init_val = next(
                (_safe_time_s(r.get("init_s")) for r in run_rows if r.get("init_s") is not None),
                None,
            )
            if mode == "reuse":
                init_col = fmt_ms(init_val) if init_val is not None else "無効な値"
                lines.append(f"初期化(init_s): {init_col}\n")
            lines.append("| フェーズ | 中央値 | Q1 | Q3 | iter_total 比 |")
            lines.append("| --- | --- | --- | --- | --- |")
            median_total = 0.0
            median_total_valid = bool(entries)
            for e in entries:
                phase_col = f"{e['phase']}（無効: {e['reason']}）" if e["reason"] else e["phase"]
                median_col = fmt_ms(e["median"]) if e["median"] is not None else "無効な値"
                q1_col = fmt_ms(e["q1"]) if e["q1"] is not None else "無効な値"
                q3_col = fmt_ms(e["q3"]) if e["q3"] is not None else "無効な値"
                if e["median"] is not None and iter_total_median is not None:
                    ratio_col = f"{e['median'] / iter_total_median * 100:.1f}%"
                else:
                    ratio_col = "-"
                lines.append(f"| {phase_col} | {median_col} | {q1_col} | {q3_col} | {ratio_col} |")
                if e["phase"] != "iter_total":
                    if e["median"] is None or e["reason"] is not None:
                        median_total_valid = False
                    else:
                        median_total += e["median"]
            if median_total_valid:
                lines.append(
                    f"\n- フェーズ合計（中央値の和。参考値: 中央値は加法的でないため "
                    f"iter_total と一致しない場合がある）: {fmt_ms(median_total)}"
                )
            lines.append("")
    return lines, any_invalid


def section(path, rows):
    lines = []
    rel = os.path.relpath(path, HERE)
    lines.append(f"## 集計対象: {rel}\n")

    # イシュー #965: GEMM checksum 相互突合。不一致行は表で「無効」表示し、
    # GFLOP/s 列を "-" にする（壊れた計算の実行時間を性能値として見せない）。
    mismatches = gemm_checksum_mismatches(rows)
    mismatch_by_key = {_row_key(r): (ref, ref_label) for r, ref, ref_label in mismatches}
    for r, ref, ref_label in mismatches:
        if ref is None:
            print(
                f"warning: {rel}: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                "の gemm checksum は参照値を決定できず突合不能",
                file=sys.stderr,
            )
        else:
            print(
                f"warning: {rel}: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                f"の gemm checksum {r['checksum']:.6f} が参照 {ref:.6f}（{ref_label}）と不一致 "
                "— 無効データとして表示",
                file=sys.stderr,
            )

    # イシュー #970: GEMM 要素単位検証。閾値超過（または parity フィールドの
    # 型・値が不正）は checksum 突合とは独立に「無効」表示・GFLOP/s "-" の
    # 対象にする。旧形式（キー欠損）は「未検証」として区別し無効扱いしない。
    parity_failures = gemm_parity_failures(rows)
    for r in parity_failures:
        print(
            f"warning: {rel}: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
            f"の gemm 要素単位検証が閾値超過 — {_parity_reason(r)} — 無効データとして表示",
            file=sys.stderr,
        )

    def invalid_reasons(r):
        """表のフレームワーク列に付記する「無効」理由のリスト（無ければ空）。"""
        reasons = []
        if mismatch_by_key.get(_row_key(r)) is not None:
            reasons.append("checksum 不一致")
        preason = _parity_reason(r)
        if preason is not None:
            reasons.append(preason)
        return reasons

    versions = {r["framework"]: r["version"] for r in rows}
    lines.append("| フレームワーク | バージョン |")
    lines.append("| --- | --- |")
    for fw in FRAMEWORKS:
        lines.append(f"| {fw} | {versions.get(fw, '?')} |")
    lines.append("")

    lines.append("### (a) GEMM（C = A×B、f32、正方行列）\n")
    for device in devices_in(rows, "gemm"):
        # `_valid_gate_size` で不正な size（配列・文字列混在等）を除外して
        # から集合化・`sorted()` する（target_gate 側の同一パターンと同じ理由: 外部 JSONL 由来の
        # size を未検証のまま渡すと `unhashable type`/比較 `TypeError` で `main()` 全体が
        # traceback 停止しうる）。`r.get("tf32", False) is not True` で TF32 opt-in 行を除外する
        # （含めると `get()` が既定 tf32=False で見つけられない size が「計測不可」と誤表示される。
        # TF32 専用行は (a-tf32) 節が表示する）。
        sizes = sorted(
            {
                r["size"]
                for r in rows
                if r["task"] == "gemm"
                and r["device"] == device
                and r.get("tf32", False) is not True
                and _valid_gate_size(r.get("size"))
            }
        )
        lines.append(f"#### {DEVICE_LABEL[device]}\n")
        lines.append("| N | フレームワーク | 中央値 | Q1 | Q3 | GFLOP/s |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for n in sizes:
            for fw in FRAMEWORKS:
                r = get(rows, fw, "gemm", device, n)
                if r:
                    reasons = invalid_reasons(r)
                    if reasons:
                        fw_col = f"{fw}（無効: {'; '.join(reasons)}）"
                        lines.append(
                            f"| {n} | {fw_col} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | - |"
                        )
                    else:
                        lines.append(
                            f"| {n} | {fw} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | {r['gflops']:.1f} |"
                        )
                else:
                    lines.append(f"| {n} | {fw} | 計測不可 | - | - | - |")
        lines.append("")

    # (a') デバイス/tape 再利用モード。reuse 行が存在するファイルにのみ出力する
    # （mode キー追加前の JSONL では常にスキップ）。
    if any(r["task"] == "gemm" and r["mode"] == "reuse" for r in rows):
        lines.append(
            "### (a') GEMM（デバイス/tape 再利用モード。初期化コストとカーネル実行の分離。イシュー #925）\n"
        )
        for device in devices_in(rows, "gemm", mode="reuse"):
            # (a) 節と同じ防御（`_valid_gate_size`）と同じ理由で TF32 opt-in 行を除外する。
            sizes = sorted(
                {
                    r["size"]
                    for r in rows
                    if r["task"] == "gemm"
                    and r["device"] == device
                    and r["mode"] == "reuse"
                    and r.get("tf32", False) is not True
                    and _valid_gate_size(r.get("size"))
                }
            )
            lines.append(f"#### {DEVICE_LABEL[device]}\n")
            lines.append(
                "| N | フレームワーク | 初期化(init_s) | 中央値 | Q1 | Q3 | GFLOP/s | fresh 中央値（参考） |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for n in sizes:
                for fw in FRAMEWORKS:
                    r = get(rows, fw, "gemm", device, n, mode="reuse")
                    if not r:
                        continue
                    fresh = get(rows, fw, "gemm", device, n, mode="fresh")
                    fresh_col = fmt_ms(fresh["median_s"]) if fresh else "未計測"
                    init_col = fmt_ms(r["init_s"]) if r.get("init_s") is not None else "-"
                    reasons = invalid_reasons(r)
                    fw_col = f"{fw}（無効: {'; '.join(reasons)}）" if reasons else fw
                    gflops_col = "-" if reasons else f"{r['gflops']:.1f}"
                    lines.append(
                        f"| {n} | {fw_col} | {init_col} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | {gflops_col} | {fresh_col} |"
                    )
            lines.append("")

    # (a-tf32) TF32 opt-in GEMM。`--tf32` で計測された行が存在するファイルにのみ出力する。
    # 目標達成ゲート（(a) 節・`target_gate`）からは既定で除外済み（`get()`/`_pick_row_for_gate`/
    # `gemm_checksum_reference` の `tf32` 除外フィルタ参照）のため、ここで独立に表示する。
    # checksum 相互突合は FP32 行を巻き込まないため行わず、行自身の要素単位検証
    # （`parity_status`）のみを「無効」判定に使う。
    tf32_rows = [r for r in rows if r["task"] == "gemm" and r.get("tf32", False) is True]
    if tf32_rows:
        for r in tf32_rows:
            preason = _parity_reason(r)
            if preason is not None:
                print(
                    f"warning: {rel}: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                    f"(tf32) の gemm 要素単位検証が閾値超過 — {preason} — 無効データとして表示",
                    file=sys.stderr,
                )
        lines.append(
            "### (a-tf32) GEMM TF32（--tf32 opt-in。REQ-2 統一複合判定。CUDA Tensor Core reduced precision）\n"
        )
        lines.append(
            "burn cuda 行（`tf32:true`）の要素単位検証は "
            "`bench-common::parity::PrecisionClass::Tf32`（単位丸め `u=2^-11`）で"
            "第 3 救済項を評価する（fandhe-ai 行は全経路 `verify_strict` のため対象外。"
            "イシュー #1987・承認出典 #1989・`docs/candle-parity-precision-class-decision.md`）。\n"
        )
        tf32_devices = sorted(
            {r["device"] for r in tf32_rows if r["device"] in DEVICE_ORDER},
            key=DEVICE_ORDER.index,
        )
        for device in tf32_devices:
            sizes = sorted(
                {
                    r["size"]
                    for r in tf32_rows
                    if r["device"] == device and _valid_gate_size(r.get("size"))
                }
            )
            lines.append(f"#### {DEVICE_LABEL[device]}\n")
            lines.append("| N | フレームワーク | 中央値 | Q1 | Q3 | GFLOP/s | 要素単位検証 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for n in sizes:
                for fw in FRAMEWORKS:
                    r = get(rows, fw, "gemm", device, n, tf32=True)
                    if r:
                        preason = _parity_reason(r)
                        element_check = _tf32_element_check_note(r, preason)
                        if preason is not None:
                            fw_col = f"{fw}（無効: {preason}）"
                            lines.append(
                                f"| {n} | {fw_col} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | - | {element_check} |"
                            )
                        else:
                            lines.append(
                                f"| {n} | {fw} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | {r['gflops']:.1f} | {element_check} |"
                            )
                    else:
                        lines.append(f"| {n} | {fw} | 計測不可 | - | - | - | - |")
            lines.append("")

    lines.append(
        "### (b) MLP 学習（784→256→10、ReLU、バッチ 64、MSE、SGD lr=0.01、1 ステップあたり時間）\n"
    )
    lines.append("| デバイス | フレームワーク | 中央値 | Q1 | Q3 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for device in _devices_in_train_infer(rows, "train"):
        for fw in FRAMEWORKS:
            r, is_tf32 = _get_train_infer_row(rows, fw, "train", device)
            if r:
                # burn CUDA のように TF32 フォールバック行しか無い場合、FP32 と精度条件が異なる
                # ことを黙って隠さないようフレームワーク列に注記する（(a-tf32) 節と同じ透明性の趣旨）。
                fw_col = f"{fw}（TF32）" if is_tf32 else fw
                lines.append(
                    f"| {device} | {fw_col} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} |"
                )
            else:
                lines.append(f"| {device} | {fw} | 計測不可 | - | - |")
    lines.append("")

    # (b') MLP 学習 — デバイス常駐パラメータ更新モード。reuse 行が存在するファイルにのみ出力する
    # （(a') と同じく mode キー追加前の JSONL では常にスキップ）。gemm と異なり
    # fandhe-ai/candle/Burn 間の checksum（最終 loss）は重み初期化の違いにより一致しないため、
    # フレームワーク横断の参照値は選ばず、同一フレームワーク内の fresh 行とのみ突合する。
    # 上記 fw_col/match_col が「無効」判定する状態（checksum 不一致・突合不能・時間値の無効値）は
    # `section()` の戻り値へ反映して `--strict` の失敗条件に含める
    # （`summarize_test.py` の `test_main_strict_exit_code_reflects_train_reuse_mismatch` 参照）。
    # fresh 欠落のみ（`match_col == "突合不能"`、比較対象なし）は gemm 側の「突合不能
    # （検証対象外）」と同様に値そのものの正当性を否定しないため無効扱いにしない。
    has_train_reuse_invalid = False
    if any(r["task"] == "train" and r["mode"] == "reuse" for r in rows):
        lines.append(
            "### (b') MLP 学習（デバイス常駐パラメータ更新モード。ホスト経由 SGD との分離。イシュー #957/#958/#959）\n"
        )
        lines.append(
            "| デバイス | フレームワーク | 初期化(init_s) | 中央値 | Q1 | Q3 | fresh 中央値（参考） | fresh/reuse 比 | 最終 loss 突合（fresh） |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for device in devices_in(rows, "train", mode="reuse"):
            for fw in FRAMEWORKS:
                r = get(rows, fw, "train", device, mode="reuse")
                if not r:
                    continue
                fresh = get(rows, fw, "train", device, mode="fresh")
                # median_s・q1_s・q3_s・init_s（表示・比率計算に使う全時間値）
                # と checksum（最終 loss 突合）は外部 JSONL（bench-fandhe /
                # 他フレームワークの計測出力）由来であり、型・値域を検証せず
                # `fmt_ms` へ渡す・除数にする・`checksums_match` へ渡すと、
                # 文字列で TypeError、bool・NaN・Infinity・負値で不正な表示・
                # 判定を生じる（security.md「外部フォーマットのパース時検証
                # （A03）」）。
                # `_safe_time_s`（時間値: 有限かつ正のみ有効）・
                # `_safe_finite_number`（checksum: 有限数のみ有効、符号は
                # 制約しない）で使用前に検証し、不正な値は表示・計算に
                # 使わず fail-closed に「無効な値」扱いとする。
                r_median = _safe_time_s(r.get("median_s"))
                r_q1 = _safe_time_s(r.get("q1_s"))
                r_q3 = _safe_time_s(r.get("q3_s"))
                # `_safe_time_s(None)` は `_is_plain_number(None)` が False
                # を返すため素通しで None になる（`r.get("init_s") is not
                # None` による事前分岐は不要）。
                r_init = _safe_time_s(r.get("init_s"))
                r_checksum = _safe_finite_number(r.get("checksum"))

                init_col = fmt_ms(r_init) if r_init is not None else "-"
                median_col = fmt_ms(r_median) if r_median is not None else "無効な値"
                q1_col = fmt_ms(r_q1) if r_q1 is not None else "無効な値"
                q3_col = fmt_ms(r_q3) if r_q3 is not None else "無効な値"

                fresh_median = _safe_time_s(fresh.get("median_s")) if fresh else None
                fresh_checksum = _safe_finite_number(fresh.get("checksum")) if fresh else None

                # fresh_col は fresh 自身の有効性のみで決める（reuse 側の median が無効でも fresh の
                # 計測値自体は隠さない）。ratio_col（fresh/reuse 比）は両者が揃って初めて
                # 計算できるため別条件で判定する。
                if fresh:
                    fresh_col = fmt_ms(fresh_median) if fresh_median is not None else "計測不正"
                    if fresh_median is not None and r_median is not None:
                        ratio_col = f"{fresh_median / r_median:.2f} 倍"
                    else:
                        ratio_col = "-"
                else:
                    fresh_col = "未計測"
                    ratio_col = "-"

                # 時間値（median_s/q1_s/q3_s）の無効値も「無効」判定の一部として扱う。reuse 行の
                # init_s は本節（(b')）が計測する初期化コストの主対象で必須のため、欠損・不正値も
                # 無効判定に含める（表示列にのみ反映すると `--strict` が exit 0 のまま fail-open する）。
                # fresh 側 median_s（比率の算出・突合に使う値）が、fresh 行自体は存在するのに不正
                # （NaN・負値等）な場合も、比較に使う値が信頼できないため無効判定に含める
                # （fresh 行が存在しない「突合不能」ケースとは区別する）。
                row_invalid = (
                    r_median is None
                    or r_q1 is None
                    or r_q3 is None
                    or r_init is None
                    or (fresh is not None and fresh_median is None)
                )

                if fresh:
                    if r_checksum is None or fresh_checksum is None:
                        match_col = "突合不能（無効値）"
                        fw_col = f"{fw}（無効: checksum が不正な値）"
                        row_invalid = True
                        print(
                            f"warning: {rel}: {fw}/{device}/train/reuse の最終 loss "
                            "checksum が不正な値（非数値・NaN・Infinity 等）のため突合不能 "
                            "— 無効データとして表示",
                            file=sys.stderr,
                        )
                    elif checksums_match(r_checksum, fresh_checksum):
                        match_col = "一致"
                        fw_col = fw
                    else:
                        match_col = "不一致"
                        fw_col = f"{fw}（無効: fresh と最終 loss 不一致）"
                        row_invalid = True
                        print(
                            f"warning: {rel}: {fw}/{device}/train/reuse の最終 loss "
                            f"{r_checksum:.6f} が fresh {fresh_checksum:.6f} と不一致 "
                            "— 無効データとして表示",
                            file=sys.stderr,
                        )
                else:
                    match_col = "突合不能"
                    fw_col = fw

                if row_invalid:
                    has_train_reuse_invalid = True
                    if "（無効" not in fw_col:
                        fw_col = f"{fw}（無効: 時間値が不正な値）"

                lines.append(
                    f"| {device} | {fw_col} | {init_col} | {median_col} | "
                    f"{q1_col} | {q3_col} | {fresh_col} | {ratio_col} | {match_col} |"
                )
        lines.append("")

    # (b'') MLP 学習 1 step のフェーズ分解（`bench-fandhe --task train --phases` が出力する
    # `task:"train_phases"` 行）。`(b)`/`(b')` とは独立の節で、(b)/(b') は `task == "train"` のみを
    # 読むため本節による既存表への影響はない（モジュール docstring 参照）。
    train_phases_lines, has_train_phases_invalid = _train_phases_section(rel, rows)
    lines.extend(train_phases_lines)

    # (a'') GEMM reuse 計測境界のフェーズ分解（`bench-fandhe --task gemm --mode reuse --phases` が
    # 出力する `task:"gemm_phases"` 行）。(a) GEMM 節・`--target` ゲート・checksum 突合・parity 集計は
    # `task == "gemm"` のみを読むため本節による既存表への影響はない
    # （`_train_phases_section` と同型の独立性）。
    gemm_phases_lines, has_gemm_phases_invalid = _gemm_phases_section(rel, rows)
    lines.extend(gemm_phases_lines)

    lines.append(
        "### (c) 推論スループット（同 MLP forward のみ、バッチ 64。表のスループットはバッチ/秒 = 1/中央値。1 バッチ = 64 件）\n"
    )
    lines.append("| デバイス | フレームワーク | 中央値 | Q1 | Q3 | バッチ/秒 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")

    def fmt_tps(v):
        # 10 バッチ/秒未満は小数 1 桁。`:.0f` だと 1 未満の値（fandhe-ai CUDA 初回計測の約 0.55）が
        # 1 に丸まり約 2 倍に見える。
        if v < 10:
            return f"{v:.1f}"
        return f"{v:.0f}"

    for device in _devices_in_train_infer(rows, "infer"):
        for fw in FRAMEWORKS:
            r, is_tf32 = _get_train_infer_row(rows, fw, "infer", device)
            if r:
                # (b) 節と同じ理由で TF32 フォールバック行を注記する。
                fw_col = f"{fw}（TF32）" if is_tf32 else fw
                lines.append(
                    f"| {device} | {fw_col} | {fmt_ms(r['median_s'])} | {fmt_ms(r['q1_s'])} | {fmt_ms(r['q3_s'])} | {fmt_tps(r['throughput_per_s'])} |"
                )
            else:
                lines.append(f"| {device} | {fw} | 計測不可 | - | - | - |")
    lines.append("")

    # (c') 推論スループット — デバイス常駐パラメータ・`predict_resident` reuse モード。reuse 行が
    # 存在するファイルにのみ出力する（(a')/(b') と同じく mode キー追加前の JSONL では常にスキップ）。
    # (b') と異なり infer は `throughput_per_s`（バッチ/秒）を持つため列に加える。fresh との
    # checksum 突合規則は (b') と同一（`_reuse_row_invalid_reason`）。
    has_infer_reuse_invalid = False
    if any(r["task"] == "infer" and r["mode"] == "reuse" for r in rows):
        lines.append(
            "### (c') 推論スループット（デバイス常駐パラメータ・`predict_resident` reuse モード。イシュー #1217）\n"
        )
        lines.append(
            "| デバイス | バッチ | フレームワーク | 初期化(init_s) | 中央値 | Q1 | Q3 | バッチ/秒 | fresh 中央値（参考） | fresh/reuse 比 | checksum 突合（fresh） |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for device in devices_in(rows, "infer", mode="reuse"):
            for fw in FRAMEWORKS:
                # `get()` は同一キー（framework/task/device/mode）に一致する最初の 1 行だけを返す。
                # 同一キーに正常行と壊れた行が混在すると、出現順次第で後続の壊れた行が検証を素通りし
                # `--strict` が不正データを通してしまう（fail-open）ため、`_pick_row_for_gate` の
                # 重複キー検出と同じ理由で全一致行を集めて検証する。
                #
                # 重複判定・fresh 突合は `size` ごとに独立して行う（size を区別せずキー化すると、
                # 同一 framework/device に size=64 と size=128 の正常な計測が各 1 件あるだけで
                # 「重複キー」と誤判定される。`_reuse_row_invalid_reason`／`_pick_row_for_gate` は
                # 既に size 単位のため、表示側も揃える）。size が不正な値（`_valid_gate_size` 不合格）の
                # 行は `sizes` 集合化で例外を招かないよう分離し、専用の無効グループとして
                # まとめて表示する（一覧から黙って漏らさない）。
                all_reuse_for_fw = [
                    x
                    for x in rows
                    if x["framework"] == fw
                    and x["task"] == "infer"
                    and x["device"] == device
                    and x["mode"] == "reuse"
                    and (x.get("tf32", False) is True) is False
                    # managed:true 行は `compare_managed_ab.py::evaluate_cell` が別途 A/B 集計するため、
                    # 除外しないと通常行と混在して重複キー判定（`dup_reuse_count`/`--strict`）を
                    # 誤って招く（他の managed 除外箇所と同一方針）。
                    and x.get("managed", False) is not True
                    # `graph` キーを持つ行（CUDA Graph capture A/B 計測。`compare_graph_ab.py` が別途
                    # A/B 集計）も同じ理由で除外する。
                    and "graph" not in x
                    and "readout" not in x
                    and "metal_split_k" not in x
                    and x.get("pinned_h2d", False) is not True
                ]
                if not all_reuse_for_fw:
                    continue
                sizes = sorted(
                    {x["size"] for x in all_reuse_for_fw if _valid_gate_size(x.get("size"))}
                )
                invalid_size_reuse = [
                    x for x in all_reuse_for_fw if not _valid_gate_size(x.get("size"))
                ]
                if invalid_size_reuse:
                    has_infer_reuse_invalid = True
                    lines.append(
                        f"| {device} | - | {fw}（無効: size が不正な値 "
                        f"{len(invalid_size_reuse)} 件） | - | 無効な値 | 無効な値 | "
                        "無効な値 | 無効な値 | - | - | 突合不能（無効値） |"
                    )
                for size in sizes:
                    reuse_matches = [x for x in all_reuse_for_fw if x.get("size") == size]
                    r = reuse_matches[0]
                    dup_reuse_count = len(reuse_matches)
                    # fresh 側も `get()`（最初の一致行のみ）ではなく同一 size の全一致行を集める
                    # （fresh 側に同一キーの複数行〈checksum が食い違う〉があると `get()` は先頭だけを
                    # 見るため、先頭が reuse と一致すれば「一致」判定になり、後続の不一致な fresh 行が
                    # 握りつぶされる〈fail-open〉。`_reuse_row_invalid_reason` の同種検証
                    # 〈同一 size の fresh 行が複数あれば判定不能〉と揃える）。
                    fresh_matches = [
                        x
                        for x in rows
                        if x["framework"] == fw
                        and x["task"] == "infer"
                        and x["device"] == device
                        and x["mode"] == "fresh"
                        and _valid_gate_size(x.get("size"))
                        and x.get("size") == size
                        # reuse 側と同じ理由で managed:true 行・graph 行を fresh 突合対象から除外する。
                        and x.get("managed", False) is not True
                        and "graph" not in x
                    and "readout" not in x
                    and "metal_split_k" not in x
                    and x.get("pinned_h2d", False) is not True
                    ]
                    dup_fresh_count = len(fresh_matches)
                    fresh = fresh_matches[0] if fresh_matches else None
                    # (b') と同一の理由（外部 JSONL 由来の値を未検証で使わない。
                    # security.md A03）で全時間値・throughput・checksum を
                    # 使用前に検証する。
                    r_median = _safe_time_s(r.get("median_s"))
                    r_q1 = _safe_time_s(r.get("q1_s"))
                    r_q3 = _safe_time_s(r.get("q3_s"))
                    r_init = _safe_time_s(r.get("init_s"))
                    r_tps = _safe_finite_number(r.get("throughput_per_s"))
                    r_checksum = _safe_finite_number(r.get("checksum"))

                    init_col = fmt_ms(r_init) if r_init is not None else "-"
                    median_col = fmt_ms(r_median) if r_median is not None else "無効な値"
                    q1_col = fmt_ms(r_q1) if r_q1 is not None else "無効な値"
                    q3_col = fmt_ms(r_q3) if r_q3 is not None else "無効な値"
                    tps_col = fmt_tps(r_tps) if r_tps is not None and r_tps > 0 else "無効な値"

                    fresh_median = _safe_time_s(fresh.get("median_s")) if fresh else None
                    fresh_checksum = _safe_finite_number(fresh.get("checksum")) if fresh else None

                    if fresh:
                        fresh_col = fmt_ms(fresh_median) if fresh_median is not None else "計測不正"
                        if fresh_median is not None and r_median is not None:
                            ratio_col = f"{fresh_median / r_median:.2f} 倍"
                        else:
                            ratio_col = "-"
                    else:
                        fresh_col = "未計測"
                        ratio_col = "-"

                    row_invalid = (
                        r_median is None
                        or r_q1 is None
                        or r_q3 is None
                        or r_init is None
                        or r_tps is None
                        or r_tps <= 0
                        or (fresh is not None and fresh_median is None)
                        # 同一キーの重複行自体を無効条件に含める（`_pick_row_for_gate` と同じく一意に
                        # 選べない状態を判定不能＝無効として fail-closed に扱う）。fresh 側の重複
                        # （`dup_fresh_count > 1`）も突合先が一意に決まらない同種の条件として扱う。
                        or dup_reuse_count > 1
                        or dup_fresh_count > 1
                    )

                    if fresh:
                        if r_checksum is None or fresh_checksum is None:
                            match_col = "突合不能（無効値）"
                            fw_col = f"{fw}（無効: checksum が不正な値）"
                            row_invalid = True
                            print(
                                f"warning: {rel}: {fw}/{device}/infer/reuse の checksum が不正な値"
                                "（非数値・NaN・Infinity 等）のため突合不能 — 無効データとして表示",
                                file=sys.stderr,
                            )
                        elif checksums_match(r_checksum, fresh_checksum):
                            match_col = "一致"
                            fw_col = fw
                        else:
                            match_col = "不一致"
                            fw_col = f"{fw}（無効: fresh と checksum 不一致）"
                            row_invalid = True
                            print(
                                f"warning: {rel}: {fw}/{device}/infer/reuse の checksum "
                                f"{r_checksum:.6f} が fresh {fresh_checksum:.6f} と不一致 "
                                "— 無効データとして表示",
                                file=sys.stderr,
                            )
                    else:
                        # fresh 行が無い（突合対象なし）場合でも、reuse 自身の checksum が有限値であることは
                        # fresh の有無と独立に検証する（検証しないと checksum が null/NaN でも
                        # `has_infer_reuse_invalid` が false のまま `--strict` を通過する。突合先が無い
                        # だけで reuse 計測結果そのものの正当性は別問題のため fail-closed に検査する）。
                        if r_checksum is None:
                            match_col = "突合不能（無効値）"
                            fw_col = f"{fw}（無効: checksum が不正な値）"
                            row_invalid = True
                            print(
                                f"warning: {rel}: {fw}/{device}/infer/reuse の checksum が不正な値"
                                "（非数値・NaN・Infinity 等） — 無効データとして表示",
                                file=sys.stderr,
                            )
                        else:
                            match_col = "突合不能"
                            fw_col = fw

                    # 重複キー（同一 framework/task/device/mode の行が複数）は
                    # 上記 row_invalid へ既に含めているが、無効理由の注記が
                    # 他の条件（checksum 不一致等）で既に埋まっていない場合に
                    # 限り、重複であることを表示に明示する。
                    if dup_reuse_count > 1 and "（無効" not in fw_col:
                        fw_col = f"{fw}（無効: 重複キー {dup_reuse_count} 件）"
                    if dup_fresh_count > 1 and "（無効" not in fw_col:
                        fw_col = f"{fw}（無効: fresh 側重複キー {dup_fresh_count} 件）"

                    if row_invalid:
                        has_infer_reuse_invalid = True
                        if "（無効" not in fw_col:
                            fw_col = f"{fw}（無効: 時間値が不正な値）"

                    lines.append(
                        f"| {device} | {size} | {fw_col} | {init_col} | {median_col} | "
                        f"{q1_col} | {q3_col} | {tps_col} | {fresh_col} | {ratio_col} | {match_col} |"
                    )
        lines.append("")

    # (c'') 推論 1 反復のフェーズ分解（`bench-fandhe --task infer --phases` が出力する
    # `task:"infer_phases"` 行）。(c)/(c') と独立の節で、(c)/(c') は `task == "infer"` のみを
    # 読むため本節による既存表への影響はない（`_gemm_phases_section` と同型の独立性）。
    infer_phases_lines, has_infer_phases_invalid = _infer_phases_section(rel, rows)
    lines.extend(infer_phases_lines)

    lines.append("#### データ有効性（checksum 突合・要素単位検証。イシュー #965・#970）\n")
    # candidate_count<=1（この JSONL 内に比較対象となる他フレームワーク／他デバイス行が無い）の行は、
    # 値そのものは正当でも相互突合が原理的にできていない。「全 checksum 一致」表示に含めて
    # 検証済みと誤認させないよう、区別して報告する。
    unverifiable_rows = gemm_checksum_unverifiable(rows)
    unverifiable_keys = {_row_key(r) for r in unverifiable_rows}
    # `_row_key(r)` は `r["size"]` を含むタプルのため、size が不正
    # （配列等の unhashable 値）だとタプル自体が unhashable になり
    # `not in unverifiable_keys` のハッシュ計算で `TypeError` を送出する
    # `gemm_checksum_unverifiable`/`gemm_checksum_mismatches` 側で既に不正 size の行を除外している
    # のと同じ理由で、ここでも `_valid_gate_size` で事前に弾く（不正 size の行は「検証済み」にも
    # 「突合不能」にも数えない）。
    verified_total = sum(
        1
        for r in rows
        if r["task"] == "gemm"
        # TF32 行は checksum 相互突合の対象から除外済み（`gemm_checksum_unverifiable`/
        # `gemm_checksum_reference` 参照）のため `unverifiable_keys` にも現れない。ここで明示的に
        # 除かないと「相互突合できた」件数へ誤って計上される（fail-open）。
        and r.get("tf32", False) is not True
        # 同じ理由で `managed:true` 行も除外する。`unverifiable_keys` には managed 行が現れないが、
        # 本 `sum()` 側でも除かないと、同一 size に通常行が 2 件以上ある場合に checksum が異なる
        # managed 行まで「相互突合できた（一致）」件数へ計上されうる
        # （`gemm_checksum_mismatches` が managed 行を突合対象とせず素通りするため、実際には
        # 一度も checksum 突合していない）。
        and r.get("managed", False) is not True
        and r.get("device_checksum", False) is not True
        and "graph" not in r
        and "readout" not in r
        and "metal_split_k" not in r
        and r.get("pinned_h2d", False) is not True
        and _valid_gate_size(r.get("size"))
        and _row_key(r) not in unverifiable_keys
    )
    if mismatches:
        for r, ref, ref_label in mismatches:
            if ref is None:
                lines.append(
                    f"- **無効（突合不能）**: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                    f"— checksum {r['checksum']:.6f}、参照値を決定できず"
                )
            else:
                lines.append(
                    f"- **無効**: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                    f"— checksum {r['checksum']:.6f} が参照 {ref:.6f}（{ref_label}）と不一致"
                )
    elif verified_total > 0:
        lines.append(f"- 不一致なし（相互突合できた {verified_total} 行の checksum が参照値と一致）")
    else:
        lines.append("- 相互突合できた行なし（全 gemm 行が比較対象なしで突合不能）")
    if unverifiable_rows:
        for r in unverifiable_rows:
            lines.append(
                f"- **突合不能（検証対象外）**: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                f"— checksum {r['checksum']:.6f}、この JSONL 内に比較対象となる他フレームワーク／"
                "他デバイス行が無いため相互突合していない（値の正当性を否定するものではない）"
            )

    # イシュー #970: 要素単位検証の集計（checksum 突合とは独立の節）。
    unverified_rows = gemm_parity_unverified(rows)
    parity_verified_total = sum(
        1 for r in rows if r["task"] == "gemm" and parity_status(r) != "unverified"
    )
    if parity_failures:
        for r in parity_failures:
            lines.append(
                f"- **無効（要素誤差超過）**: {r['framework']}/{r['device']}/size={r['size']}/{r['mode']} "
                f"— {_parity_reason(r)}"
            )
    elif parity_verified_total > 0:
        lines.append(
            f"- 要素誤差超過なし（検証済み {parity_verified_total} 行が全て閾値内。"
            f"PARITY_ABS_TOL={PARITY_ABS_TOL:.0e}、PARITY_REL_TOL={PARITY_REL_TOL:.0e}）"
        )
    else:
        lines.append("- 要素単位検証済みの行なし（全 gemm 行が旧形式または対象外）")
    if unverified_rows:
        lines.append(
            f"- **未検証（旧形式）**: {len(unverified_rows)} 行（本フィールド追加〈イシュー #970〉前に"
            "コミットされた JSONL のため要素単位検証未実施。値の正当性を否定するものではない）"
        )
    lines.append("")
    return (
        lines,
        bool(mismatches),
        bool(parity_failures),
        bool(unverified_rows),
        has_train_reuse_invalid,
        has_train_phases_invalid,
        has_gemm_phases_invalid,
        has_infer_reuse_invalid,
        has_infer_phases_invalid,
    )


def main():
    parser = argparse.ArgumentParser(
        description="framework-compare の JSONL 計測結果を Markdown 表へ集計する"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="入力 JSONL（省略時は results/raw/*.jsonl を全件）",
    )
    parser.add_argument(
        "--out",
        help="出力先ファイル（省略時は標準出力。コミット済み summary.md を既定で上書きしない）",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "GEMM checksum の不一致（イシュー #965）・要素単位検証の閾値超過・"
            "要素単位検証を受けていない旧形式行（いずれもイシュー #970）・"
            "train reuse (b') の checksum 不一致／突合不能／時間値不正"
            "（イシュー #959）・train_phases (b'') の phase/phase_index 不正・"
            "step_total 欠落／時間値不正（イシュー #1009）・infer reuse (c') の"
            "checksum 不一致／突合不能／時間値不正・infer_phases (c'') の"
            "phase/phase_index 不正・iter_total 欠落／時間値不正"
            "（いずれもイシュー #1217）が1 件以上あれば"
            "終了コード 2 を返す（既定は 0 のまま警告のみ）"
        ),
    )
    parser.add_argument(
        "--target",
        choices=GATE_TARGET_CHOICES,
        default=None,
        help=(
            "指定フレームワーク（candle/burn）と fandhe-ai の GEMM/学習/推論"
            "中央値を同一ファイル内で突合し、目標達成ゲート節を出力する"
            "（イシュー #1051）。未達または判定不能が 1 件以上あれば"
            "終了コード 3 を返す（`--strict` の無効データ判定〈終了コード 2〉"
            "と両方該当する場合はデータ無効の解消を優先し 2 を返す）"
        ),
    )
    args = parser.parse_args()

    inputs = args.inputs or sorted(glob.glob(os.path.join(HERE, "results/raw/*.jsonl")))
    if not inputs:
        print("error: 入力 JSONL がありません（results/raw/*.jsonl）", file=sys.stderr)
        return 1

    lines = ["# ベンチマーク集計（summarize.py 生成）\n"]
    any_checksum_mismatch = False
    any_parity_failure = False
    any_parity_unverified = False
    any_train_reuse_invalid = False
    any_train_phases_invalid = False
    any_gemm_phases_invalid = False
    any_infer_reuse_invalid = False
    any_infer_phases_invalid = False
    gate_section_lines_by_file = []
    gate_records_all = []
    for path in inputs:
        rows = load_rows(path)
        if not rows:
            lines.append(f"## 集計対象: {os.path.relpath(path, HERE)}\n")
            lines.append("（有効な行なし）\n")
            if args.target:
                # 空ファイルを無条件に `continue` で読み飛ばすと、`--target` 指定時に複数入力のうち
                # 1 ファイルが空でも他ファイルが全達成なら、空ファイル分の判定不能が計上されず
                # exit 0 になる（fail-open。計測が丸ごと欠落したファイルを「対象外」と黙って扱う）。
                # ファイル単位の判定不能レコードを 1 件積み、後段の
                # `gate_achieved`/`gate_unmet`/`gate_undeterminable` 集計・exit code 判定へ
                # 確実に反映させる。
                rel = os.path.relpath(path, HERE)
                empty_record = {
                    "task": "-",
                    "device": "-",
                    "size": None,
                    "fandhe_mode": None,
                    "target_mode": None,
                    "fandhe_median": None,
                    "target_median": None,
                    "ratio": None,
                    "status": "undeterminable",
                    "reason": "入力ファイルに有効な行が無い",
                    "note": None,
                }
                gate_records = [empty_record]
                # skip 由来の失敗はこのファイル（環境）自身に対応する skipped*.log のみを対象にする
                # （`_inject_skip_failures_into_gate` docstring「呼び出し契約」参照。全ファイル横断の
                # `gate_records_all` へ直接注入すると環境が混同される）。
                skip_paths = _skip_log_paths_for_input(path)
                skip_failures = _skip_failures_for_paths(skip_paths)
                _inject_skip_failures_into_gate(gate_records, skip_failures, args.target, rows)
                gate_section_lines_by_file.append(
                    target_gate_section(rel, gate_records, args.target)
                )
                gate_records_all.extend(gate_records)
            continue
        (
            section_lines,
            has_mismatch,
            has_parity_failure,
            has_unverified,
            has_train_reuse_invalid,
            has_train_phases_invalid,
            has_gemm_phases_invalid,
            has_infer_reuse_invalid,
            has_infer_phases_invalid,
        ) = section(path, rows)
        lines.extend(section_lines)
        any_checksum_mismatch = any_checksum_mismatch or has_mismatch
        any_parity_failure = any_parity_failure or has_parity_failure
        any_parity_unverified = any_parity_unverified or has_unverified
        any_train_reuse_invalid = any_train_reuse_invalid or has_train_reuse_invalid
        any_train_phases_invalid = any_train_phases_invalid or has_train_phases_invalid
        any_gemm_phases_invalid = any_gemm_phases_invalid or has_gemm_phases_invalid
        any_infer_reuse_invalid = any_infer_reuse_invalid or has_infer_reuse_invalid
        any_infer_phases_invalid = any_infer_phases_invalid or has_infer_phases_invalid

        # 目標達成ゲート。--target 指定時のみ計算する（既存の呼び出し元は --target を渡さないため
        # 非破壊。モジュール docstring・実装計画 §3 参照）。
        if args.target:
            rel = os.path.relpath(path, HERE)
            gate_records = target_gate(rows, args.target)
            # skip 由来の失敗はこのファイル（環境）自身に対応する skipped*.log のみを対象にする
            # （`_inject_skip_failures_into_gate` docstring「呼び出し契約」参照）。全ファイル横断の
            # `gate_records_all` を渡すと、環境 A の JSONL に達成行がある組について、環境 B の同じ組の
            # skipped*.log 失敗が注入されず「全達成」に混入する（fail-open）。
            skip_paths = _skip_log_paths_for_input(path)
            skip_failures = _skip_failures_for_paths(skip_paths)
            _inject_skip_failures_into_gate(gate_records, skip_failures, args.target, rows)
            gate_section_lines_by_file.append(target_gate_section(rel, gate_records, args.target))
            gate_records_all.extend(gate_records)

    # 入力 JSONL と同一ディレクトリからのみ skipped*.log を収集する。HERE 固定 glob だと、別ディレクトリの
    # JSONL を明示指定したときに無関係な別ホスト・別ラウンドの skipped*.log が混ざる。入力省略時は
    # inputs が HERE/results/raw/*.jsonl になるため、収集元は results/raw/ に一致する。
    input_dirs = sorted({os.path.dirname(os.path.abspath(p)) for p in inputs})
    skip_logs = sorted(
        log
        for d in input_dirs
        for log in glob.glob(os.path.join(d, "skipped*.log"))
    )
    lines.append("## 実行時失敗（skipped*.log）\n")
    any_skip = False
    for sl in skip_logs:
        for line in open(sl):
            line = line.strip()
            if line:
                any_skip = True
                lines.append(
                    f"- **{os.path.basename(sl)}**: "
                    f"{_sanitize_skip_raw_for_display(line)}"
                )
    if not any_skip:
        lines.append("- なし（skipped*.log は空または不在）")
    lines.append("")
    # 目標達成ゲートへの skip 失敗の組み込みは、上のファイルごとのループ内
    # （`_skip_log_paths_for_input`/`_inject_skip_failures_into_gate`）で環境スコープを保ったまま
    # 完了している。ここでの表示用ループは人間向けの生ログ一覧でありゲート判定には使わない。
    # `line` はベンチバイナリの stderr を含む未信頼文字列のため、ゲート節と同じ
    # `_sanitize_skip_raw_for_display` で Markdown/HTML エスケープしてから埋め込む
    # （security.md A03。ファイル名部分 `os.path.basename(sl)` はローカル glob 一致で
    # ユーザー入力由来ではないため対象外）。

    gate_unmet = 0
    gate_undeterminable = 0
    if args.target:
        lines.append(
            f"## 目標達成ゲート（--target {args.target}。イシュー #1051）\n"
        )
        for gate_section_lines in gate_section_lines_by_file:
            lines.extend(gate_section_lines)
        gate_records_empty = not gate_records_all
        if gate_records_empty:
            # 入力 JSONL が全て「有効な行なし」だった、または全ファイルで fandhe-ai/target いずれの行も
            # 存在しなかった等で gate_records_all が 1 件も無い場合、達成 0・未達 0・判定不能 0 のまま
            # 下の分岐を素通りし exit 0（「全達成」の誤判定）になる。計測対象が丸ごと欠落した入力を
            # 「全達成」として通す fail-open を避けるため、判定不能 1 件として扱い後段の非ゼロ終了判定
            # （`gate_unmet > 0 or gate_undeterminable > 0`）に確実に載せる
            # （`--strict` との優先順位は後続の分岐に委ねる。実装計画 §3 の優先順位を変えない）。
            lines.append(
                "**全体集計**: 目標達成ゲートの対象データが 0 件のため判定不能"
                "（入力 JSONL に有効な行がない、または fandhe-ai/target "
                "いずれの行も存在しない）\n"
            )
        gate_achieved = sum(1 for r in gate_records_all if r["status"] == "achieved")
        gate_unmet = sum(1 for r in gate_records_all if r["status"] == "unmet")
        gate_undeterminable = sum(
            1 for r in gate_records_all if r["status"] == "undeterminable"
        )
        if gate_records_empty:
            gate_undeterminable = 1
        else:
            lines.append(
                f"**全体集計**: 達成 {gate_achieved} / 未達 {gate_unmet} / "
                f"判定不能 {gate_undeterminable}\n"
            )

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    if (
        any_checksum_mismatch
        or any_parity_failure
        or any_parity_unverified
        or any_train_reuse_invalid
        or any_train_phases_invalid
        or any_gemm_phases_invalid
        or any_infer_reuse_invalid
        or any_infer_phases_invalid
    ) and args.strict:
        if any_checksum_mismatch:
            print(
                "error: --strict: 1 件以上の gemm checksum 不一致（イシュー #965）",
                file=sys.stderr,
            )
        if any_parity_failure:
            print(
                "error: --strict: 1 件以上の gemm 要素単位検証の閾値超過（イシュー #970）",
                file=sys.stderr,
            )
        if any_parity_unverified:
            print(
                "error: --strict: 1 件以上の gemm 行が要素単位検証を受けていない"
                "旧形式（イシュー #970）",
                file=sys.stderr,
            )
        if any_train_reuse_invalid:
            # train reuse (b') の checksum 不一致・checksum 突合不能（無効値）・時間値の無効値を
            # fail-closed に --strict の失敗条件へ含める。
            print(
                "error: --strict: 1 件以上の train reuse 行が無効"
                "（checksum 不一致・突合不能・時間値の不正。イシュー #959）",
                file=sys.stderr,
            )
        if any_train_phases_invalid:
            print(
                "error: --strict: 1 件以上の train_phases 行が無効"
                "（phase/phase_index の不正・重複・step_total 欠落・"
                "時間値の不正。イシュー #1009）",
                file=sys.stderr,
            )
        if any_gemm_phases_invalid:
            print(
                "error: --strict: 1 件以上の gemm_phases 行が無効"
                "（phase/phase_index の不正・重複・iter_total 欠落・"
                "時間値の不正。イシュー #1182）",
                file=sys.stderr,
            )
        if any_infer_reuse_invalid:
            # (c') infer reuse の checksum 不一致・突合不能（無効値）・
            # 時間値の無効値を fail-closed に --strict の失敗条件へ含める
            # （(b') train reuse と同じ方針。イシュー #1217）。
            print(
                "error: --strict: 1 件以上の infer reuse 行が無効"
                "（checksum 不一致・突合不能・時間値の不正。イシュー #1217）",
                file=sys.stderr,
            )
        if any_infer_phases_invalid:
            print(
                "error: --strict: 1 件以上の infer_phases 行が無効"
                "（phase/phase_index の不正・重複・iter_total 欠落・"
                "必須 phase 集合との不一致・時間値の不正。イシュー #1217）",
                file=sys.stderr,
            )
        # イシュー #1051 実装計画 §3: --strict の無効データ判定（終了コード
        # 2）と目標達成ゲートの未達／判定不能（終了コード 3）が両方該当
        # する場合は、壊れたデータ上の達成判定は信用できないためデータ
        # 無効の解消を優先させる（2 を返す。ゲート結果自体は上で Markdown
        # へ出力済みのため情報は失われない）。
        return 2

    if args.target and (gate_unmet > 0 or gate_undeterminable > 0):
        print(
            f"error: --target {args.target}: 未達 {gate_unmet} 件 / "
            f"判定不能 {gate_undeterminable} 件",
            file=sys.stderr,
        )
        for r in gate_records_all:
            if r["status"] not in ("unmet", "undeterminable"):
                continue
            label = f"{r['task']}/{r['device']}"
            if r["size"] is not None:
                label += f"/N={r['size']}"
            if r["status"] == "unmet":
                print(f"  unmet: {label}", file=sys.stderr)
            else:
                print(f"  undeterminable: {label}（{r['reason']}）", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
