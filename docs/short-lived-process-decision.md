# 短命プロセス対応方針の決定（#172・TASK-13.2）

イシュー #172「docs(backend): TASK-13.2 短命プロセス対応方針の決定」に対応する。
TASK-13.2（`docs/spec/05-tasks.md:379-384`）の内容「TASK-13.1 の実測結果を踏まえ、短命プロセスのユースケース
（CLI・サーバーレス関数等）を初期スコープに含めるかどうかを決定する。未対応と決定した場合は
`04-requirements.md` の除外事項への追記を次フェーズへの申し送り事項として記録する（本タスクでは
`04-requirements.md` 自体は編集しない）」を満たすための決定記録である。判断材料は前提タスク
TASK-13.1（#169〜#171）の実測記録 `docs/perf/startup-cost-measurement.md` であり、同記録「後続」節
（`docs/perf/startup-cost-measurement.md:213-217`）が「TASK-13.2（#172）が本記録を入力とする」と明記している。

## 決定

**短命プロセスユースケース（CLI・サーバーレス関数等）は、初期スコープに含めない（未対応）。**

REQ-13 の受け入れ基準 4 点目（`docs/spec/archive/04-requirements.pre-behavior.md:264`
「短命プロセスのユースケース
〈CLI・サーバーレス関数等〉を初期スコープに含めるかどうかを、本要件の対応方針決定と合わせて明示すること
〈未対応の場合は除外事項に追記すること〉」）に対応し、本ドキュメントの「除外事項への追記文案（申し送り）」
節に追記文案を記録する。

## 決定の位置づけ（承認経路）

本イシューは `human-required`（担当: 人間）に分類されている。本エージェントは自動運転モードで動作しており
ユーザーへの質問・承認待ちができないため、決定内容は下記「判断材料」に基づき安全側（実測が伴わない対象を
「対応済み」と宣言しない側）に倒して起案し、**本決定を含む PR のレビュー・マージ（人間）をもって決定の
正式承認とみなす**。マージ前の本ドキュメントはあくまで起案であり、レビューで判断が覆った場合は本ドキュメント
を差し替える。

## 判断材料

TASK-13.1 実測記録（`docs/perf/startup-cost-measurement.md`）の要点:

| バックエンド | 状態 | 要点（出典） |
|------------|------|------|
| CPU | 実測済み | コールド／ウォームがほぼ同値（run1 first_kernel 中央値: コールド 2.117ms／ウォーム 2.132ms、差 0.015ms。`docs/perf/startup-cost-measurement.md:54-57,85-91`）。JIT を持たないため、短命プロセスでも起動コストが実用上の障害にならないことをミリ秒オーダーで確認済み |
| CUDA | 実機未実施 | NVRTC 実行時コンパイルがディスク非永続の契約として残存する（`backend-cuda/src/nvrtc.rs`）。動的ロード契約自体は実地確認済みだが（`docs/perf/startup-cost-measurement.md:93-108`）、実際のカーネル起動コストの定量値は DGX Spark GB10 実機実測が必要で、本セッションでは未実施 |
| Metal | 実機実測済み（#384） | ドライバ側 JIT キャッシュに相当する永続機構を `crates/backend-metal` 側で明示的に扱っていないが、実機実測（イシュー #384。`docs/perf/startup-cost-measurement.md`「Metal 実測結果」節）の結果、中央値ベースでは cold ≒ warm を確認済み（`MetalGemm::new` が `gemm.metal` を毎プロセス runtime コンパイルする契約自体は残存するが、CUDA 同様 autotune 探索はなく near-cold 観測点〈第 1 サンプル〉のみコンパイルコストと見られる突出〈first_kernel 約 2.6 倍〉を確認。同記録参照） |

実測記録自身が「CUDA/Metal 実機転記が完了するまでは、本記録の CPU 実測部分・構造差分の定性分析のみを
判断材料として扱う」（`docs/perf/startup-cost-measurement.md:216-217`）と明記しており、本決定もこの制約を
そのまま引き継ぐ。REQ-13 が主眼とする「頻繁なプロセス起動を伴うユースケース」（`docs/spec/archive/04-requirements.pre-behavior.md:257`）
は GPU バックエンド（CUDA・Metal）を含む構成が実運用上の主対象であり、その定量実測が欠けたまま
「初期スコープに含める」と宣言することは安全側の判断ではない。

参考として、v1（Burn/CubeCL・DGX Spark GB10 実機）の起動コストはウォーム時 PyTorch 比約 1.9〜2.7 倍・
コールド時約 21〜24 倍（`docs/spec/archive/04-requirements.pre-behavior.md:258`、PoC-5）だが、これは CubeCL の autotune 探索・
プロセスごとのシェーダー JIT コンパイルに起因する v1 固有の構造であり、v2（完全自作コア）はいずれも構造的に
持たない設計（`docs/dispatch-rules-design.md` の静的ディスパッチ規則、`docs/perf/startup-cost-measurement.md:171-177`
「構造差分」節）である。このため v1 実測値をそのまま v2 の短命プロセス対応可否の根拠にはできない
（構成が異なるハードウェア・ワークロードでの計測であり単純比較不可。同記録「計測前提の非対称性」節
`docs/perf/startup-cost-measurement.md:186-199` 参照）。

## 根拠のまとめ

1. **判断材料が CPU 実測のみ**: CUDA/Metal の実機実測が未転記であり、REQ-13 が主眼とする GPU バックエンドの
   起動コストを定量確定できていない。定量根拠を欠いたまま「対応（初期スコープに含める）」を宣言することは
   安全側の判断ではない
2. **CPU 経路の実用性は事実として付記する**: CPU バックエンドはコールド≒ウォーム・ms オーダーで、短命プロセス
   でも構造的な問題がないことを実測済みの事実として記録する。ただし本決定はこれをもって「初期スコープでの
   正式サポート」を宣言するものではない（GPU バックエンドを含む構成全体の判断が必要なため）
3. **再判定トリガーを明示する**: 下記「再判定トリガー」節の条件が満たされた時点で本決定を再検討する
4. **申し送りメモを残す**: `docs/spec/archive/04-requirements.pre-behavior.md`（正本 submodule）
   は本タスクでは編集しない
   （TASK-13.2 の制約・`out-of-scope-tracking.md` 準拠）。除外事項への追記は spec リポジトリ
   （Fandhe-AI/fandhe-ai-spec）側での対応とし、追記文案を下記に記録する

## 再判定トリガー

以下がいずれも完了した時点で、本決定（未対応）を再判定する。

- CUDA（DGX Spark GB10 実機）の起動コスト実測を `docs/perf/startup-cost-measurement.md`「CUDA（DGX Spark
  GB10・NVRTC 搭載）」節の転記テンプレート（`docs/perf/startup-cost-measurement.md:110-130`）へ転記完了する
- Metal（Apple Silicon 実機）の起動コスト実測を同ドキュメント「Metal（Apple Silicon 実機）」節の転記テンプレート
  （`docs/perf/startup-cost-measurement.md:132-148`）へ転記完了する

再判定時は、転記された実測値が「ms オーダーでコールド／ウォーム差が実用上無視できる」水準かどうかを基準に、
短命プロセスユースケースを初期スコープに含めるかどうかを判断し直す。

**事実追記（イシュー #387。`docs/peak-memory-coefficient-decision.md` の #385 事実追記と同型式）**: 上記
2 条件はいずれも転記完了済みである（CUDA: イシュー #391、Metal: イシュー #384。`docs/perf/startup-cost-
measurement.md`「CUDA 実測結果」節・「Metal 実測結果」節）。したがって本節冒頭のトリガー自体は消化済みだが、
**トリガー消化に基づく本決定（未対応）の再判定・方針決定そのものは TASK-13.2（イシュー #172・担当: 人間）の
スコープであり、本イシュー（#387・総括反映）では行わない**。本イシューはドキュメントの実測状況の事実反映に
留め、`human-required` の判断を代行しない（本ドキュメント「決定の位置づけ（承認経路）」節の方針を踏襲）。

## 除外事項への追記文案（申し送り。spec リポジトリ側での対応を要する）

`docs/spec/archive/04-requirements.pre-behavior.md` の「除外事項（v1 スコープ外）」節（`docs/spec/archive/04-requirements.pre-behavior.md:316` 以降）へ
以下の追記を提案する。本追記の実施は Fandhe-AI/fandhe-ai-spec 側で行い、本リポジトリの
`docs/spec/` は編集しない（`out-of-scope-tracking.md`「仕様変更が必要な場合」準拠）。

> **短命プロセスユースケース（TASK-13.2・#172、2026-08-08 追記提案）**: CLI・サーバーレス関数等、
> プロセス起動頻度が高いユースケースへの正式対応は初期スコープに含めない（Won't、初期リリース時点）。
> v2 自作コアの起動コスト実測（`docs/perf/startup-cost-measurement.md`）は CPU バックエンドについては
> コールド／ウォームがほぼ同値（ms オーダー）であることを確認済みだが、REQ-13 が主眼とする GPU バックエンド
> （CUDA・Metal）の実機実測が未実施であり、実用可否を定量的に確定できていないため。CUDA（DGX Spark GB10）・
> Metal（Apple Silicon）実機実測が `docs/perf/startup-cost-measurement.md` へ転記され次第、再判定する
> （`docs/short-lived-process-decision.md` 参照）。

## 決定の承認記録

- 起案: 本エージェント（自動運転モード、イシュー #172 対応）。判断材料は TASK-13.1 実測記録のみで、
  `human-required` の判断そのものは代行しない
- 承認: 本決定を含む PR のレビュー・マージ（人間）をもって承認とする。マージ後、本イシュー #172 を close する
