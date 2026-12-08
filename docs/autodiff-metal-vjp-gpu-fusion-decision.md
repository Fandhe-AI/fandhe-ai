# Metal で relu・マスク・max の VJP を GPU に置き順・逆伝播を融合する設計の決定記録

イシュー #4973・親 #4969（横断ツリー #4962）。**設計のみで、コード変更・公開 API 変更・依存追加は無い**。

## 1. 位置づけ・承認根拠・境界

- 目的: Tape 経路で Metal を使っても、Relu・Max・Amax・MaskedFill の VJP がホストで動く現状について、GPU へ置くかどうか、置くならどの形かを比べて推奨案を決める
- 承認: **未取得**。承認は #4974 で扱う。本書は承認の根拠にならず、実際に得ていない承認は書かない
- 境界: 実装・実装 issue の起票・CUDA／ROCm への展開・conv の GPU 計算そのものの短縮は扱わない（§12）
- Refs: #4962・#4969・#4972（`docs/perf/train-c3-step-breakdown.md` §23）・#4971（同 §22）・#4966・#4967・#1583（`docs/perf/elementwise-vjp-backend-ops.md`）・#4896
- 実機ホスト名は書かず、Apple 側は「Mac mini（Apple M4）」・`<metal-node>` と表す

## 2. 現状の事実

出典はいずれも `origin/main` の `d26e158d0` 時点のファイル。

- ホスト VJP の実体: `crates/autodiff/src/grad.rs` の `elementwise_mul_mask`（Relu）・`extremum_first_match_vjp`（Max）・`extremum_even_split_vjp`（Amax）・`masked_fill_vjp`（MaskedFill。実体は `masked_fill_view::masked_fill_vjp_view`）。値は `dense_vec`／`dense_vec_ref` でホストへ揃えてから走査する
- Tape の値はホストにある。`crates/autodiff/src/conv_backward_resident.rs` は `input`・`weight`・`upstream` を毎回 upload し、dX・dW を `download_many` で戻す。VJP を単独の GPU 演算にすると、演算ごとに upload・完了待ち・download が 1 組増える
- ホストはコマンドバッファごとに完了を待ってから次を作る（`docs/perf/train-c3-step-breakdown.md` §23.1。層 0・add で 799／799 組）
- 既存のデバイス面（`crates/tensor-core/src/backend_ops.rs`）
  - `relu_backward_mask_device`／`_tracked`: 選択形（乗算ではない）で bit 一致の契約。Metal は `crates/backend-metal/src/ops.rs` に実装がある。呼び出し元は常駐の `train_chain` だけで、Tape からは呼ばれない。受ける形は rank 2 の `DeviceBufferView` で、C3 の `[B,C,T]` をそのまま渡せるかは未確認（実装 issue で確かめる）
  - `activation_{forward,backward}_device_tracked`: 対応は Sigmoid・Tanh・Gelu で Relu は対象外。`activation_chain_backward.metal` を起動するのは常駐チェーンだけ
  - `run_fused_then_max`（#4896）: 順伝播の relu → broadcast 加算 → 軸 max だけを担い、逆伝播の対は無い
  - 既定実装を `Unsupported` にして型付きでフォールバックさせる型は確立している（`log_softmax_backward`・`concat`・`where_cond`）
- #1583 との関係: `grad.rs` の `ELEMENTWISE_VJP_VIA_BACKEND_OPS = false` の doc のとおり、Relu のマスク演算は「`BackendOps` にマスク演算面が無く、追加は公開 trait の拡張になる」として対象外にした。#1583 は elementwise の VJP を `BackendOps` 経由にする案を 3 バックエンドとも REJECT した（`docs/perf/elementwise-vjp-backend-ops.md`）。#4967 も trait 拡張を対象外のままにしている
- 数値の前提: Metal のパイプラインは `MathMode::Safe`・`MathFloatingPointFunctions::Precise` でコンパイルする（`crates/backend-metal/src/pipeline.rs`）。`crates/backend-metal/src/linalg_model.rs` は `precise::divide` を FMA 縮約しない IEEE f32 として扱う。amax の均等分配は `g / k` の f32 除算 1 回だけで、f64 長軸縮約の契約の対象外（`docs/autodiff-amax-grad-distribution-decision.md` §5）
- C3 の形: max の入力は `[B,C,T]`（約 110 万要素）、出力と勾配は `[B,C]`（8,192 要素）。最内軸を縮約する

## 3. 他ライブラリの方式（出典）

出典は #4962 の調査コメント（2026-12-08）と #4966 のコメントである。**本記録では原典を再確認していない**（参照コミット未固定）。

| ライブラリ | 方式 | 出典（リポジトリ・ファイル） |
|-----------|------|------------------------------|
| MLX | 逆伝播を GPU 上の演算（`Maximum::vjp`・`Select::vjp`・`Reduce::vjp`）として組み、`compile` の融合・再計算で束ねる | ml-explore/mlx: `mlx/primitives.cpp`・`mlx/compile/fuse.cpp`・`mlx/compile/recompute.cpp`・`mlx/backend/metal/copy.cpp`・`mlx/backend/metal/ternary.cpp` |
| PyTorch | 逆伝播を ATen の演算（`threshold_backward`・等値マスク・`value_selecting_reduction_backward`）として扱い、バックエンド上で走らせる | pytorch/pytorch: `tools/autograd/derivatives.yaml`・`aten/src/ATen/TensorIterator.cpp`・`aten/src/ATen/native/cpu/Loops.h` |

- 共通点: 逆伝播も順伝播と同じくバックエンド上の演算で、値はデバイスに残る。本ライブラリの Tape は値がホストにあるため、同じ形にするには upload・download の扱いが別問題になる（§2）
- PyTorch の max は順伝播で argmax の index を保存し、VJP を scatter にする（#4966 コメント。案 B）。amax の均等分配には使えない

## 4. 候補の比較

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A | ホスト実行を保つ（Phase 1 の改善で止める） | 変更なし。#1583 の REJECT と整合 | ホスト VJP が残る（§6） |
| B1 | Relu・MaskedFill の選択、Max の先勝ち scatter、Amax の均等分配を演算ごとの `BackendOps` メソッドにする。入出力はホストの `Tensor<f32>`、既定は `Unsupported` | 実装が局所的 | 演算ごとに upload・完了待ち・download が増え、固定費が節約を上回りうる（§6）。#1583 が対象外とした領域。内部 trait の拡張。既存の `relu_backward_mask_device` は常駐専用で、そのままは使えない |
| B2 | 順伝播で argmax の index を保存し、先勝ちの Max の VJP を scatter にする（#4966 案 B）。B1 と組める | Max の走査が GPU・ホストとも軽くなる | 先勝ちの Max に限る。index の保存先と Tape のノード形の変更が要る。タイと NaN の index 選びを先勝ちとそろえる必要がある |
| C1 | `activation_chain_backward.metal` の鎖へ Relu・マスク・max を足す | 既存の鎖の機構を使える | 鎖を起動するのは常駐の `train_chain` だけで、Tape から使うには橋渡しが要る。橋渡しの設計が大きい |
| C2（推奨） | conv 逆伝播のコマンドバッファ（`conv_backward_resident.rs`。完了待ち 1 回）の前段に、max の VJP → マスク（加算は素通し、masked_fill は選択）→ relu の選択を同じコマンドバッファの dispatch として積む。`run_fused_then_max` の逆伝播側の対。#4962 で対象外にした masked_fill＋amax の融合案もここで扱う | コマンドバッファを増やさない。ホスト VJP が消える。upload は上流勾配 110 万要素の代わりに `[B,C]` の勾配で済む | mask の元になる値（relu の出力や入力）の upload は要る。Tape の逆伝播はノードごとに進むため、複数ノードを 1 つにまとめる先読みが要る（現行コードでの実現性は未確認）。まとめたノードの中間勾配は実体化されない |

## 5. 数値契約の分類

| 演算 | 算術 | CPU 参照とのビット一致 | 根拠・条件 |
|------|------|------------------------|------------|
| Relu の選択（`v > 0.0`。NaN と 0 は +0.0） | なし | 保てる | 選択だけ。既存 `relu_backward_mask_device` と同じ契約 |
| MaskedFill の選択 | なし | 保てる | 選択だけ |
| 加算マスクの素通し | なし | 保てる | 値をそのまま渡す |
| Max の先勝ち（`==` で比べ最初の一致位置へ置く。一致しない NaN は全ゼロ） | なし | 保てる | B2 の index scatter は、タイと NaN の index 選びを先勝ちとそろえることが条件 |
| Amax の均等分配 `g / k` | f32 除算 1 回 | 見込みあり（**未実測**） | `MathMode::Safe` と `precise::divide` の IEEE 正しい丸めを前提にすると一致が見込める（`linalg_model.rs` の先例）。実機では未確認。前提が崩れたら REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）で扱う。イシュー本文は当初これを「保てない演算」に分類していた |

- `k` が 2^24 を超えると丸まる既知の限界はそのまま継承する
- C2 の conv 逆伝播の部分は既存の契約を変えない
- tolerance 定数・parity baseline・FMA 契約・f64 長軸縮約の契約・ガードレール閾値は変えない

## 6. 効果の見積もり

### 6.1 入力

| 項目 | 値 | 区分 | 出典 |
|------|----|------|------|
| ホスト VJP（Metal・層 d・add） | Max 1.29＋Relu 0.35＝1.64 ms／step（各 3 回の合計） | 実測 | `docs/perf/train-c3-step-breakdown.md` §22.4 |
| ホスト VJP（Metal・層 d・fill） | MaskedFill 1.16＋Amax 1.83＋Relu 0.39＝3.38 ms／step | 実測 | 同 §22.4 |
| step（Metal・層 0） | add 31.62 ms・fill 35.37 ms | 実測 | 同 §22.2 |
| コマンドバッファ数／step | add 16・fill 22。ホストは 1 個ごとに完了を待つ | 実測 | 同 §23.1 |
| 固定費 | commit から GPU 開始 0.11〜0.54 ms＋GPU 終了から完了通知 0.07〜0.18 ms＝1 個あたり 0.18〜0.72 ms | 実測 | 同 §23.2 |
| 逆伝播のコマンドバッファ | 4 個（conv 3＋埋め込み 1）。conv 逆伝播の前のホスト処理は 4.37 ms | 実測 | 同 §23.3 |
| 追加カーネルの GPU 時間 | 1 カーネル 0.05〜0.3 ms | 推定（fill の順伝播の relu＋マスク＋max が 1 カーネル 0.20 ms〈§23.3〉であることからの置き。逆伝播は未測定） | 本書 |
| 追加の転送 | 110 万要素 f32 は約 4.4 MB。C2 は上流勾配の upload が減り mask 元の upload が増えるため差し引きほぼ 0 とみなす。B1 は演算ごとに upload と download が増える | 推定（未実測） | 本書 |

層 d の値と層 0 の step は測った層が違う。以下は層 d のホスト VJP をそのまま step から引く近似で、上限の目安である。

### 6.2 式と範囲（推定。Metal・ms／step）

減る時間 ＝ 消えるホスト VJP − 増えるコマンドバッファ数 × 固定費 − 追加カーネルの GPU 時間 − 追加の転送

| 案 | add | fill | 備考 |
|----|-----|------|------|
| A | 0 | 0 | 基準 |
| B1 | 1.64 − 6×(0.18〜0.72) − 6×(0.05〜0.3) ＝ **約 −4.5〜＋0.3**（転送前） | 3.38 − 9×(0.18〜0.72) − 9×(0.05〜0.3) ＝ **約 −5.8〜＋1.3**（転送前） | add 6 個・fill 9 個のコマンドバッファ（3 層 × 2〜3 演算）。転送を引くとさらに悪化。#1583 の REJECT と同じ構図（固定費が節約を上回る） |
| B2 単独 | Max の走査のみ軽くなる | 同左 | 単独の効果は小さい見込み（推定。項の分解は未測定） |
| C1 | C2 と同じ節約に橋渡しの追加費用が乗る | 同左 | 橋渡しの費用は未測定 |
| C2 | 1.64 − 6×(0.05〜0.3) ＝ **約 −0.2〜＋1.3**（step の −0.6%〜＋4%） | 3.38 − 9×(0.05〜0.3) ＝ **約 ＋0.7〜＋2.9**（step の ＋2%〜＋8%） | コマンドバッファは増えない |

- 懸念: 仕事を GPU へ移しても、ホストが 1 個ごとに完了を待つため重ならず、置き換わるだけになる。C2 以外は固定費が節約を上回りうる
- 縮められる上限は小さい。MLX GPU（1 step 5.0 ms・M5）との差の大部分は conv の GPU 計算にあり、conv 逆伝播だけで周期の 46.8%（§23.3）を占める
- 範囲はいずれも推定で、Mac mini（Apple M4）での A/B 実測（§9 の (iv)）が要る

## 7. 推奨

**C2 を「実装する」。ただし実測ゲート付きで進め、ゲートを通らなければ A（ホスト実行）を保つ。B1・C1 は「対象外にする」。B2 は C2 の実測後に判断する。**

- 理由 1: B1 は演算ごとに完了待ちが増え、§6.2 の範囲で節約を上回りうる。#1583 で同種の案が REJECT された経緯と整合しない
- 理由 2: C2 はコマンドバッファを増やさず、ホスト VJP を消せる。fill では step の 2〜8% の見込みがあり、add では下限が負のため、効果は推定のみで確定していない
- 理由 3: C1 は橋渡しの設計が C2 より重い
- 留意: 推奨は推定に基づく。数値が逆なら従わない。結線は Mac mini での A/B（5 round の中央値・ビット一致・非後退）を通ったときだけとする
- 所有者の承認が前提（§10）

## 8. 公開 API・依存・数値契約の表

| 案 | 公開 API（facade） | 内部 trait `BackendOps`（tensor-core） | 依存 | 数値契約 |
|----|--------------------|----------------------------------------|------|----------|
| A | 変更なし | 変更なし | なし | 変更なし |
| B1 | 変更なし | 既定 `Unsupported` のメソッド追加（追加のみ） | なし | §5 のとおり |
| B2 | 変更なし | 変更なし、または保存 index 用の追加 | なし | §5。先勝ちとそろえる |
| C1 | 変更なし | 鎖の橋渡し用の追加が要りうる | なし | §5 |
| C2 | 変更なし | 融合した逆伝播用のメソッドを既定 `Unsupported` で追加（追加のみ） | なし | §5。conv 逆伝播の契約は不変 |

- `BackendOps` は crates.io で公開済みの内部クレート `tensor-core` の trait で、サポートされる公開面は facade だけ（`docs/compat-api-scope.md` §0）。互換の区分は「追加のみ」（判定手順は `docs/api-compat-0.14.0-decision.md` §8）。追加メソッドは必ず既定実装を持たせ、既存の実装者を壊さない
- 依存の追加はない

## 9. 承認後に起票する実装 issue の分け方の案（起票はしない）

| 順 | 内容 | 前提 | 受入基準の骨子 | owner:human |
|----|------|------|----------------|-------------|
| (i) | Metal カーネルと Linux で動くホスト逐語モデル。選択系は bit 一致テスト | 承認（#4974） | 境界検査（添字 `ulong`・`gid >= numel` で早期 return・`*_end` で範囲検査）。CPU 参照と bit 一致 | 不要 |
| (ii) | `BackendOps` に既定 `Unsupported` のメソッドを足し、CPU 参照を実装 | (i) | 既定が `Unsupported`。既存実装が壊れない | 不要 |
| (iii) | Tape の逆伝播に結線。`Unsupported` のときだけホストへフォールバックし、encode 後の失敗はエラーで返す | (ii) | 融合前後の勾配が bit 一致。中間勾配が要る場合は融合しない | 不要 |
| (iv) | Mac mini（Apple M4）での A/B。規則は計測前に固定（5 round の中央値・ビット一致・非後退） | (iii) | §6.2 の範囲との照合。後退時は規則を緩めず A を保つ | 要（実測） |
| (v) | 必要なら B2 の index 保存 | (iv) の結果 | タイと NaN の index が先勝ちと一致 | 不要 |

## 10. 所有者へ戻す論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| `BackendOps` の拡張の可否 | 既定 `Unsupported` のメソッド追加／しない | する（追加のみ） | 確認があるまで実装へ進めない |
| amax の契約区分 | ビット一致／REQ-2 統一複合判定 | 実機で確かめるまで REQ-2 判定を上限とする | 確認があるまで実装へ進めない |
| CUDA・ROCm へ広げるか | 広げる／本件は Metal のみ | Metal のみ | 範囲外のまま |
| C1 の橋渡しを採るか | 採る／採らない | 採らない | 採らない |
| B2 を同時にやるか | 同時／C2 の実測後 | C2 の実測後 | 実装しない |

承認の記録は `承認: <URL>・<日付>` の形で #4974 のコメントを書く（現時点は未取得）。

## 11. 保守・運用チェックリスト（イシュー #4973）

### 11.1 公開形

該当なし。facade の公開 API は変更しない（§8）。`api_surface.rs` のガードも変更しない。

### 11.2 rustdoc と doctest の例

該当なし。公開 API の追加がない。内部 trait のメソッドを足す場合は doc を付け、失敗系は正のプローブで組む。

### 11.3 エラー型

- 既定は `BackendError::Unsupported`。フォールバックは `Unsupported` のときだけとする
- 形状不一致は `ShapeMismatch`。入力検証を確保の前に行う
- encode 後の失敗はホストへ黙って落とさず、エラーで返す

### 11.4 テスト計画

| 受け入れ基準 | テスト | 区分 | `<metal-node>` |
|--------------|--------|------|----------------|
| 選択系が CPU 参照と bit 一致 | ホスト逐語モデルと CPU 参照の突合 | CI | 該当なし |
| Metal カーネルが CPU 参照と一致 | Metal 実機テスト | `#[ignore]` | 未実測 |
| amax の `g / k` の一致 | Metal 実機テスト | `#[ignore]` | 未実測 |
| 効果の A/B | Mac mini（Apple M4）の計測 | `#[ignore]` | 未実測 |

### 11.5 数値契約

§5 のとおり。REQ-2 の統一複合判定を適用し、tolerance 定数・baseline・FMA 契約・f64 長軸縮約の契約は変えない。baseline の追加・更新はない。

### 11.6 互換への影響

追加のみ（§8）。

### 11.7 適用記録・索引・追跡表

- [ ] `docs/compat-api-scope.md` の適用記録: 該当なし（公開面が変わらない）
- [x] `docs/README.md` の索引を更新した
- [ ] 追跡表 `docs/compat-matrix-ari-tracker.md`: 該当なし（公開面が変わらない）

### 11.8 ベンチと性能への影響

既定経路は変えない（本書は設計のみ）。実装後は §9 の (iv) で 5 round の中央値・ビット一致・非後退の規則を計測前に固定する。計測できない場合は「未実測」とし、後退や判定不能でも規則を緩めない。

### 11.9 依存の追加の有無

- 依存追加: なし
- 許容 12 区分・禁止リストとの照合: 追加がないため抵触しない
- 新規 `unsafe`: なし（本書）。実装時は `ew_relu_mask_select_f32` と同型の区分になる見込み

## 12. セキュリティ観点・スコープ外・Closes／Refs

- セキュリティ（OWASP Top 10）: A08 提案する設計は既定を `Unsupported` にし、判定の迂回経路を作らない。tolerance・ガードレール閾値は変えない。REQ-8 提案するカーネルは手動の境界検査を必須とする。A06 依存追加なし。A02・A09 秘密情報・内部ホスト名・個人のパスは書かない
- スコープ外: 実装・起票・所有者の承認（#4974）、CUDA・ROCm への展開（論点として §10 に記載）、conv の GPU 計算の短縮、ruleset と CI 設定の変更
- `Closes`／`Refs`: 本書だけの PR は設計の決定記録のため `Closes #4973`。#4974・#4969・#4962 は `Refs`
