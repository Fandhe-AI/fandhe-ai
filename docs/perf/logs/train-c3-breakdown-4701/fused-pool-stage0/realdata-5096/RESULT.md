# 実データでの融合 Op の発火率と同点の割合（#5096）

判定規則: `../RULE.txt` の「実データ（fandhe-edge-model#895。#5096）」行。疎な逆伝播が使われた呼び出しが 90% 以上なら「進む」、90% 未満なら段 1 の前に戻りの原因を調べる。

## 条件

- 測定器: `crates/facade/examples/c3_realdata_fire_rate.rs`（`c3_realdata_fire_rate --data <dir> [--seeds 42,43,44] [--epochs 40]`）。融合 on と eager（off）を同じ seed で回す。
- 構成: C3（emb 64・conv 64→128 k=3/5/7・relu・加算マスク・時間 max・cat・dropout 0.3・Linear 384→9・CE・AdamW）・batch 64・Linux CPU（実機不要）。
- seed 42・43・44 × 40 epoch（560 step）。
- データ: fandhe-edge-model の `tools/fandhe-ai-trial/` の公開データを、手元で `prepare_data.py --verify` により作り直したもの。リポジトリにはコミットしていない。データの中身は本記録にも載せない（件数と割合だけ）。

## 結果

| 項目 | 結果 |
| --- | --- |
| 学習の呼び出し（5040 件） | 5040 件すべて融合・疎な逆伝播（backend）。戻りは理由別すべて 0 |
| val の順伝播 | seed ごとに 240 件すべて融合 |
| 正の同点の lane 割合（学習） | 0.98%（seed 別 1.01% / 0.94% / 1.00%） |
| 正の同点の lane 割合（val） | seed 別 0.83% / 0.85% / 0.89% |
| 融合 on と off の 560 step の loss | bit 一致 |
| 学習後の全パラメータ（143,177 要素） | bit 一致 |
| epoch ごとの val 正解数 | 完全一致（最終 val 正解数は seed 別 73 / 76 / 76） |

## 判定

疎な逆伝播が使われた呼び出しは 5040 件中 5040 件（100%）で（分母は順伝播で eager に戻った呼び出しも含む全呼び出し。戻りは 0 件）、基準の 90% 以上を満たす。段 1 の前に戻りの原因を調べる必要はない。

## 制約

- 実データは公開データの作り直しで、手元の 1 台・seed 3 つ。M4・CUDA は含まない（CPU の融合だけ）。
- 同点の割合は lane 単位の件数割合で、同点が起きた入力の中身は記録していない。
