# elementwise 二項演算の broadcast 高速経路（#4867）

## 内容

- `crates/backend-cpu/src/elementwise.rs` の `add`／`mul` に、片方が出力 shape の contiguous、もう片方が右揃えで size 1 軸を broadcast する contiguous の形（例 `[N,C,1,L]` + `[1,C,1,1]`）の高速経路を追加。
- 末尾の連続区間（長さ 16 以上）を slice で回す。要素数 2^15 以上は rayon で区間単位に並列化。LLVM の自動ベクトル化に任せ、`unsafe`・依存追加なし。
- 演算・引数順は汎用経路と同じで bit 一致（tolerance・FMA 契約に影響なし）。
- 範囲外: `sub`／`div`（`scalar_elementwise` 経路）、両オペランドが broadcast する形、非 contiguous view、区間長 16 未満（従来経路のまま）。

## 実測（Linux・release・5 回中央値）

形 `[64,128,1,256]` + `[1,128,1,1]`（C3 conv1d の bias 加算）。計測器 `tests/elementwise_broadcast_perf.rs`。
汎用経路は小オペランドを broadcast view にして強制。

| 経路 | 時間 |
|------|------|
| 汎用経路 | 7.608 ms |
| 高速経路 | 1.057 ms |

Mac mini の測り直し（#4874）は `docs/perf/train-c3-step-breakdown.md` §15。C3 学習の step は CPU 171.1→77.6 ms（#4867〜#4869 を含む変更全体の効果。単独の寄与は分離していない）。
