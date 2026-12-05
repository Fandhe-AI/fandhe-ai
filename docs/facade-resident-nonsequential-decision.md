# 枝分かれのあるモデルの GPU 常駐学習の形（決定記録）

親 #4700・対象 #4702。基準は `origin/main` の `10bad4c44`。本書は決定記録であり、コード・依存・CI・`docs/spec` は変えない。

## 1. 位置づけ・承認状況

- 依頼は 2 点: (a) 一列でないモデルから `DeviceParamStore` を作れる公開 API の案（作らない案を含む）、(b) 案ごとの公開 API の増え方と期待できる速さ
- **推奨は案 A（現時点では作らない）**。公開 API は増えないため、所有者承認は要らない
- 案 B〜D を採る場合は、実装より先に所有者承認が要る（`docs/compat-api-scope.md`・`docs/api-compat-0.14.0-decision.md` §3.1／§8）。**承認は未取得**で、本書は取得したものとして書かない
- 推奨は #4701（計測 issue。本書の時点で未着手）の内訳が出る前の暫定判断である。#4701 の結果を再判断の入力にする（§5）

## 2. 現状

### 2.1 入口の不足

- 内部の `DeviceParamStore::new` は内部クレートの `Tape` を取る。公開の `fandhe_ai::Tape` は `pub(crate)` フィールドの newtype で、渡せない。facade から store を作れるのは `Sequential::init_device_param_store`・`init_device_param_store_with_param_groups` だけ
- 常駐 forward に要る葉の登録（`register_resident_params`）と Linear の forward（`linear_forward`・`linear_forward_with_activation`）も、facade には `Sequential` 経由の入口しかない
- `docs/facade-handson-usability-decision.md` §10（論点 10）は、`register_resident_leaves`・`snapshot_resident_leaves`・`linear_forward` に「facade では入口を足さず、未サポートと書く」と決めている（承認: #4350 コメント 7080885230。適用記録は `docs/compat-api-scope.md` §5 の #4354 の項）。低位入口を足す案 B は、この既存決定の覆しにあたる

### 2.2 常駐経路の対象範囲

- 常駐に載るのは Linear の weight・bias だけ。`Sequential::layer_is_resident_unsupported` が Conv1d／ConvTranspose／Conv3d・各種 Norm・Embedding・PReLU・Attention／Transformer 系・再パラメータ化 Linear を拒否する。Conv2d・Pooling は `fit_on` の CNN 経路に限り許可される
- したがって、Embedding と Conv1d を含むモデルでは、どの案でも常駐化できるのは Linear 部分だけである。**案の効果はこの範囲に限られる**

### 2.3 既に使える形と使えない形

- 使える形: 学習可能な重みが `Sequential` 1 つにまとまり、その外側に枝分かれ（`x + seq(x)` のようなパラメータを持たない結合）を置く形。`Sequential::forward_resident(&tape, &x, &mut store)` が返す `Var` を、利用者の `Module` 内で他の `Var` 演算と結合し、1 つの store で `backward_device_param_store` → `step_device_param_store*` に繋げる。`compat::Sequential` の `Module` 実装の doc 例（`Residual`）が、結合の書き方としては同型
  - 本書では、型・シグネチャの読み取りで確認した。**この形の学習を実際に走らせる確認は行っていない（未検証）**。案 A を採るなら、案内を書く実装 issue で doctest か結合テストにして固定する
- 使えない形: パラメータを持つ枝が 2 本以上ある形（並列の枝がそれぞれ `Sequential`・複数ヘッドなど）。枝ごとに別 store を作ると、`store_id` 不一致で `DeviceParamStore` が fail-closed に拒否する（内部の `checked_resident_buffer`・単体テスト `linear_forward_rejects_leaf_from_a_different_store`）。`backward_device_param_store` は store を 1 つしか取らない

## 3. 案

| 案 | 内容 | 公開 API の増え方 | 欠点 |
|----|------|-------------------|------|
| A（推奨） | 作らない。パラメータを持つ部分を 1 つの `Sequential` にまとめ、外側で結合する書き方を rustdoc に案内する | 増えない。SemVer は該当なし | 並列の枝・複数ヘッドは常駐化できない |
| B | `Tape` に低位入口を足す（重みのスライスから store を作る・葉の登録・Linear の常駐 forward。メソッド 3 つ前後。型は既存の `DeviceParamStore`・`ResidentLeaf` を再利用） | 追加のみ（3 前後） | pending・poison・`backward_serial` の状態機械と、パラメータの位置契約を利用者に晒す。§2.1 の既存決定を覆す |
| C | 複数の `Sequential` を 1 つの store にまとめる（`Sequential` の列から store を作る入口と、枝ごとの forward 入口。関数 2 つ前後） | 追加のみ（2 前後） | 葉の割り当てとスロット添字の契約が要る（param groups の添字契約との整合を含む）。実装コストは中 |
| D | 枝分かれを持てる常駐対応の高位コンテナ型、または `Module` への常駐メソッド追加 | 追加のみ。公開面が最大 | REQ-9（薄いラッパーに徹する）・REQ-12 との整合確認が重い。実装コストは大 |

- 案 C は、Linear 重みを持つ並列枝・複数ヘッドをカバーし、状態機械を内部に閉じられる。作るなら第一候補
- 案 B〜D は追加のみの設計で、`docs/api-compat-0.14.0-decision.md` §8 の判定では破壊的変更にあたらない。0.16.0 の移行ノートも、B〜D を採る場合に限り要る

## 4. 速さの根拠（既存の実測。新規計測はしていない）

出典は `docs/perf/train-step-phase-breakdown.md` §17（v0.9.0 ピン再計測・5 run 中央値）。小形状のベンチで、枝分かれモデルの計測ではない。

| セル | fresh の step_total | reuse（常駐）の step_total | 備考 |
|------|--------------------:|---------------------------:|------|
| CPU（M4 Max） | 785.9 µs | 881.9 µs | 常駐の方が遅い。更新区間は fresh で約 57 µs |
| Metal（M4 Max） | 1596.6 µs | 1061.6 µs | 常駐の方が速い |
| CPU（GB10） | 1130.5 µs | 1080.6 µs | 差は小さい |
| CUDA（GB10） | 518.0 µs | 317.5 µs | 更新区間が fresh の 27.4%（`param_readout` 87.0 µs＋`host_sgd` 54.4 µs ほか）。差 −200.5 µs |

- backward が最大の項（41.9〜60.6%。CUDA の fresh は 40.1%）で、重み往復と更新が占める割合は構成で大きく変わる。CPU では数 %、CUDA（GB10）では約 27% になる
- 以上から、**重み往復を消す効果はバックエンドと形状に強く依存する**。CUDA で効きやすく、CPU では効かないか逆効果になりうる
- 枝分かれモデルの step 内訳は計測がない（未計測）。案 B〜D の期待値は、上の表の更新区間の割合から、**効果の上限の目安**を置けるだけである。実モデルの割合は #4701 の内訳が出るまで断定しない
- 2.2 のとおり、常駐非対応層が主体のモデル（Embedding＋Conv1d など）では、Linear 部分の割合だけが対象になる

## 5. 推奨と再判断条件

- 推奨: **案 A（現時点では作らない）**
  - 枝分かれモデルでの効果が未計測で、効果の大きさがバックエンドで大きく分かれる（§4）
  - 常駐に載る層が限られ、効かないモデルがある（§2.2）
  - 案 B〜D は公開面と SemVer の負担を増やし、B は既存の承認済み決定を覆す
- 再判断の条件: #4701 の内訳で、枝分かれを含む実モデルの「重み往復＋ホスト更新」が step の一定割合を超えると示されたとき。割合は 10% 前後を案とするが、閾値は所有者が確定する
- その場合に作るなら案 C を第一候補にする
- **所有者へ戻す論点**: (1) 再判断の閾値、(2) 案 C を採るか、(3) 案 B を採るなら §2.1 の既存決定（#4350 承認）の扱い

## 6. 互換への影響

案 A は公開名・シグネチャとも変わらない（該当なし）。案 B〜D は追加のみで、`docs/api-compat-0.14.0-decision.md` §8 に従い判定する。

## 7. セキュリティ観点

- 案 A は攻撃面が増えない。依存・`unsafe`・FFI・HTTP の追加はない
- 案 B〜D を採る場合: A04（信頼境界）として `store_id`・`tape_id`・スロット範囲の検査を維持し、利用者が渡すスライス長・shape を先に検証する。A08 として、検証の迂回経路を作らない。`unsafe` を増やさない

## 8. スコープ外・Closes／Refs

- コード変更なし。実装 issue は、所有者が案 B〜D を承認した後に起票する（`.claude/rules/out-of-scope-tracking.md`）。案 A の rustdoc 案内（§2.3 の使える形の固定を含む）も別 issue になる
- 本 PR は #4702 を Closes する（推奨が案 A のため、受入条件 1 を満たす）。ただし §1 のとおり暫定判断で、#4701 の結果で再判断する
