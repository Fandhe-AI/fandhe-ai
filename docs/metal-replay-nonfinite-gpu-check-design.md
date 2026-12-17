# Metal 再生の非有限検査を GPU 側で済ませる設計（設計記録）

## 0. 位置づけ・承認根拠・境界・推奨

- **承認根拠: なし**。本記録はコードと既存の計時を読んだ設計の記録までで、実際に得ていない承認は書かない。`crates/`・`docs/spec/`・公開面・依存・許容誤差・数値の契約は変えない。Mac での新しい計測はしていない
- イシュー #5236、親 #5232（Phase 10）。実装は #5237、測定は #5238、CE の GPU 化（待ち 1 回の再生）は #5239。書式は [`decision-record-template.md`](decision-record-template.md)、兄弟の記録は [`metal-replay-encode-reduction-design.md`](metal-replay-encode-reduction-design.md)（#5233）
- 対象は再生ループ（`crates/autodiff/src/replay/run.rs`）の非有限（NaN・±Inf）検査。コードの行は main `dd6d77c2e` で確かめた。計時の出典は [`perf/train-c3-step-breakdown.md`](perf/train-c3-step-breakdown.md) §39.4・§39.6・§39.7（#5228）
- **推奨**: 案 A（独立した検査部品＋フラグ 1 個の読み出し）を設計の第一候補にする。既定を GPU 検査にするかは測定（#5238）の後に所有者が決める。ホスト検査は fallback と測定の切替用に残す
- 見込みの規模: 上限は §39.7 の「cb2 の後のホスト 62 µs（読み出し 38 µs＋検査 20 µs。B・trace なし）」で、step 5748.5 µs の約 1.1%。ここから GPU 側の追加の仕事を引いた正味は**未測定**

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | 独立した検査部品（範囲ごとのカテゴリのビットをフラグへ OR）を各バッファの最後の書き手の後に置く | 今の検査と同じ値を同じ時点で見られる。eager と共有のカーネルに触れない。CE（#5239）にも使い回せる | encode が 1〜2 回増える。`BackendOps` に既定 `Unsupported` の部品が 1 つ増える（§6） |
| B | AdamW など既存カーネルの中で検査する | encode が増えない | AdamW の中では fill_rows の前の値を見る。fill は param の行を 0 で上書きするので、今のホスト検査が見ない値で誤検出が増える。eager と共有のカーネルを変える（そのままでは不可。fill 対象行を除く条件が要る） |
| C | `StorageModeShared` のバッファをコピーなしでホストが走査する | download のコピーが要らない | NoCopy に当たる。**採るにはユーザーの承認が要る**。GPU の仕事の削減にはならない |
| D | 何もしない | 変更なし | 残る空き（§39.7）のうち 62 µs が残る。CE の GPU 化後は損失・dlogits の検査も GPU に置く必要が出る |

## 1. 今の検査の整理（受け入れ条件 1）

| `DivergePoint` | 時点 | 読むもの | 判定の順 | 検出後 |
|---|---|---|---|---|
| `AfterWait1Pooled` | 待ち 1 の後（`host_phase`。`run.rs:1562`） | pooled。A は枝ごとの `pooled` k 個、B は `pooled3` の 1 個（`run.rs:1597`〜） | 1 番目 | `snapshot_reserve` より前に `Diverged`。params・m・v は無傷で戻しは要らない（待ち 1 回） |
| `HostCe` | 同上 | ホスト CE の loss と dlogits（`run.rs:1628`） | 2 番目 | 同上 |
| `AfterWait2Upstream` | 待ち 2 の後（`check_after_wait2`。`run.rs:1909`） | 枝ごとの `br.grad`（k 個） | 1 番目 | `restore_reserve`（d2d コピー 3 回）→ 3 回目の待ち → `Diverged`（`run.rs:1270`〜）。`commit_adamw` は呼ばないのでスカラーは step 前のまま |
| `AfterWait2Params` | 同上 | 更新後の params（fill_rows の後） | 2 番目 | 同上 |
| `AfterWait2Moments` | 同上 | 更新後の m・v | 3 番目 | 同上 |

- 判定は `all_finite`（`run.rs:49`。短絡しない fold）。`download_many`（`backend-metal/src/memory.rs:409`）は `synchronize_coalesced` を 1 回通し、全体をホストへコピーする
- 待ち 2 の点は cb2 の最後（`encode_adamw` → `encode_fill_rows`。`run.rs:1877`）の後の値を見る。fill は param の行を 0 で上書きするので、ホスト検査は fill の後の値を見ている
- dropout の RNG の消費は `Diverged` でも戻らない。呼び出し元は `SetStep::Diverged` を受けると export → eager でやり直す → `try_record` の順に進む（`set.rs`、`diag.rs`）。影の経路 `run_shadow` は待ち 2 の後の検査を通らず、`set.rs` が loss・勾配の有限性と bit 一致を見る
- 「検出の結果が今と同じ」の定義: 返す `DivergePoint` の値まで含めて同じであること（`run_tests.rs` の `non_finite_values_diverge_and_restore_the_state` が `at`・待ちの回数・状態の巻き戻しを照合している）
- 実装時に確かめる点（#5237）: B で `br.grad` の各 slot に cb2 のどこで何が書かれるか。書かれない範囲を読むなら、今のホスト検査も同じ値を見ていることを確かめ、範囲を同じにする

## 2. GPU 側の方式（受け入れ条件 2）

### 2.1 インタフェース（汎用）

- 入力は「(バッファ, 範囲, カテゴリのビット) の列」と「フラグのバッファ」。範囲の各要素が非有限ならフラグへカテゴリのビットを立てる部品を 1 つ足す。再生部品（`tensor-core/src/backend_ops.rs`）と同じく、既定実装は `Unsupported`（token 不触）。再生は `Unsupported` を受けたら今のホスト検査へ戻る
- 損失・dlogits（#5239）も同じ部品でカテゴリを立てられる形にする
- 範囲（offset・len）は `checked_*` で検証し、範囲外・デバイス不一致は encode と書き込みより前に型付きエラーにする（REQ-8。省略しない）

### 2.2 判定式

- バッファを uint として読み、`(bits & 0x7f800000u) == 0x7f800000u` で判定する。Rust の `!f32::is_finite()` と同値（指数部が全 1 なら NaN か ±Inf）
- float の比較・`isfinite`・`isnan` は使わない。Metal の float の比較・積は非正規化数を 0 扱いにする（#5201。メモ「Metal の FTZ」）ので、float 経路は fast-math や `MathMode` の設定にも依存しうる。ビット判定はどちらにも左右されず、非正規化数は今と同じく有限と判定される

### 2.3 書き込みと決定性

- 要素のスレッドが `atomic_fetch_or_explicit`（relaxed）でカテゴリのビットを OR する。OR は可換・冪等で、スレッドの実行順によらず結果が決まる。threadgroup 内で縮約してから 1 回だけ OR する形も使えるが、結果は同じ
- 末尾のタイルは境界検査を入れる（REQ-8）。長さ 0 の範囲は dispatch しない

### 2.4 配置

- 各バッファの**最後の書き手の後**に置く。待ち 2 の点は cb2 の最後（`encode_fill_rows` の後）。待ち 1 の点（pooled）は cb1 の最後。どちらも今のホスト検査と同じ時点の値を読む
- 案 B（既存カーネルへの組み込み）は §0 の表のとおり、fill の前の値を見るので採らない

### 2.5 フラグの置き場所と fail-closed のライフサイクル

- 計画か状態が持つ小さな u32 バッファ 1 個（カテゴリのビット＋「走った」ビット）。`DispatchFailureCell`・status 語（`context.rs` の `encode_with_status`）とは**分ける**。失敗トークンは `Poisoned`、非有限は `Diverged` と戻しで処理が違い、混ぜると結果が変わる
- step ごとにリセットする（cb1 の先頭で 0 を書く dispatch か、commit 前のホスト書き込み）。古いフラグが残ると誤検出が増える
- 部品が走らなかった step を「有限」と読まない。部品が「走った」ビットを立て、ホストはそれが無ければ `Poisoned` 扱いのエラーにする（`Applied` にしない）。読み出しの失敗・個数の不一致も `Err`
- 読み出しは待ち 2 の後、`commit_adamw` の前（`run.rs:11` の不変条件を保つ）。ビットは Upstream → Params → Moments（待ち 1 側は Pooled → CE）の順に見て、最初に立っているものを返す。今と同じ `DivergePoint` になる

### 2.6 読み出しの方式

- 小さなバッファ 1 個を `download_many` で読む。完了済みでも `synchronize_coalesced` を 1 回通るので、その固定費は残る
- 共有メモリを直接読む案（C）は NoCopy。**採るにはユーザーの承認が要る**

### 2.7 見込み（上限の目安。実装・測定していない）

- 上限: §39.7 の 62 µs（読み出し 38＋検査 20）。§39.6 の 4 は読み出しを揺れとして扱っている（trace 下は 29.3 µs。§39.4）ので、上限は約 50〜62 µs の幅で見る
- 引くもの:
  1. 足す encode 1〜2 回。1 encode あたり約 4.1 µs（#5233 §2.4 の推定。内訳は未測定）
  2. フラグの読み出し。B の `host_phase` の読み出し 8.4 µs を目安にする（小さなバッファでも同期の固定費は残るため、下限は 0 にならない）
  3. cb2 の GPU 時間の増分。params・m・v・grad の総バイト数を計画（`ParamLayout`）から出して M4 の帯域で割る。総バイト数は #5237 で計算する（本記録では数値にしない）
- 待ち 1 側（B の pooled3）の上限は `host_phase` の読み出し（8.4 µs）の一部で、別に小さい。CE を GPU 化しない限り、待ち 1 の後のホストは CE のために読み出しが残る
- 正味は #5238 で測る。見込みが負になる（GPU の増分が上限を超える）可能性もあり、その場合は既定を変えない

## 3. 結果が今と同じになる根拠とテスト案（受け入れ条件 3）

### 3.1 根拠

1. 判定式がビット単位で `is_finite` と同値（§2.2）
2. 読む値が同じ（最後の書き手の後・同じバッファ・同じ範囲）
3. 全要素を走査する（grid の計算は checked、末尾のタイルに境界検査）
4. カテゴリの優先順を今と同じにする（§2.5）
5. 検査は読むだけで、再生の数値は変えない。eager との bit 一致に影響しない
6. **FTZ**: 非正規化数は float の比較では 0 扱いになりうるが、ビット判定は影響を受けず、今のホスト検査（`f32::is_finite`）と同じく有限と判定する。ゼロ判定をビットで行う方針は #5201 と同じ

### 3.2 テスト案（#5237 の受け入れ条件へ）

- 値: quiet NaN・signaling NaN・負符号の NaN・payload 違い、+Inf・−Inf、最小・最大の非正規化数、±0、最大の有限値、通常の値
- 位置: 各バッファの先頭・末尾・途中。threadgroup 幅の倍数でない長さ、長さ 1、長さ 0（dispatch しない）
- 複数カテゴリの同時成立（優先順が今と同じ）
- `Diverged` の次の step が `Applied` になる（フラグのリセット）
- 「走った」ビットが無いと `Poisoned` になる（部品を飛ばす合成バックエンド）
- 下ろし方 A・B の両方
- 合成の `BackendOps`（`run_tests.rs`）で `non_finite_values_diverge_and_restore_the_state` の全 `DivergePoint` を GPU 部品の経路でも通し、`at`・待ちの回数・状態の巻き戻しを今と照合する
- CI は MSL をコンパイルしないので、カーネルの逐語ホストモデル（`replay_small_model.rs` と同じ流儀）と CPU の参照核（§4）を `all_finite` と突き合わせる CPU テストを CI で回す。実機の Metal は `#[ignore]` のテストで同じ値・位置を参照核と照合し、Mac で通す（ラン自動マージの MSL は Mac で即確認する）

## 4. CPU の経路（受け入れ条件 4）

- 推奨: 部品の CPU 実装（参照核）を足す。置き場は `tensor-core::replay_ref`、呼び出しは `backend-cpu` の再生部品（`ops_replay_parts.rs`）。CPU の再生も同じ経路を通り、Metal との照合の正になる
- CPU の download はメモリのコピーだけなので、性能上の利得はほぼ無い。足す目的は経路の統一と照合
- ホスト検査は残す。部品が `Unsupported` のバックエンド（CUDA など）と、測定の切替スイッチ（#5237）で使う。どちらを既定にするかは §6

## 5. #5239（CE の GPU 化）への申し送り

- 同じ部品で loss・dlogits のカテゴリを立てられる
- 待ち 1 回の流れでは、今は待ち 1 の後に返している `AfterWait1Pooled`・`HostCe` の `Diverged` が、`snapshot_reserve` の後で起きうる。戻しの範囲が変わる点の指摘までにとどめ、流れの設計は #5239 に任せる

## 6. 所有者へ戻す論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. 既定を GPU 検査にするか | GPU を既定／ホストを既定のまま | #5238 の測定で正味が負でなければ GPU を既定。負ならホストのまま | 既定は変えない（ホスト検査） |
| 2. 共有メモリの直接読み（案 C・NoCopy） | 採る／採らない | 採らない（**採るにはユーザーの承認が要る**） | 実装しない |
| 3. `BackendOps` へ新しい再生部品を足す | 足す／足さない | 足す。`tensor-core` は内部クレートで、既定実装付きなので非破壊の見込み。ただし公開 API に当たるかは `compat-api-scope.md` §0 で判断し、当たるなら**承認が要る** | 当たるか未確認のうちは実装しない |
| 4. 新しい `unsafe` | 要る／要らない | 既存の encode の補助で足りる見込み。**新しい `unsafe` が要るなら承認と security-auditor の監査が要る** | 要る場合は実装しない |
| 5. 案 B（既存カーネルへの組み込み） | 採る／採らない | 採らない（§0。fill 対象行を除く条件が要る） | 採らない |

実際に得た承認は無い（承認: なし）。

## 7. 保守・運用チェックリスト（イシュー #5236）

### 7.1 公開形
`crates/` を変えない設計記録。実装時は §6 の 3 を判断する（`api_surface.rs` の否定ガードは変更しない）。

### 7.2 rustdoc と doctest の例
該当なし（公開 API なし）。

### 7.3 エラー型
該当なし。非有限は `Diverged`、フラグが読めない・「走った」ビットが無いは `Err`（`Poisoned` 扱い）で、新しいエラー型は足さない。

### 7.4 テスト計画
| 受け入れ基準 | テスト | 区分 | `<metal-node>` |
|---|---|---|---|
| 検査の対象・時点・検出後の処理の整理 | 本記録 §1（コードの読み） | 設計 | 未実測 |
| 結果が今と同じ | §3.2 の合成バックエンド・参照核・`#[ignore]` の実機 | CI（CPU）・`#[ignore]` | 未実測 |

### 7.5 数値契約
REQ-2 の複合判定・tolerance 定数・baseline は変えない。検査は読むだけで再生の数値を変えない。変える案は採らない（承認なし）。

### 7.6 互換への影響
該当なし（公開 API の変更なし）。

### 7.7 適用記録・索引・追跡表
- [ ] `docs/compat-api-scope.md` の適用記録は不要（公開 API なし）
- [x] `docs/README.md` の索引を更新した
- [ ] 追跡表 `docs/compat-matrix-ari-tracker.md` は対象外

### 7.8 ベンチと性能への影響
本記録は既定経路を変えない。実測は #5238（5 round の中央値・規則は測る前に固定）。見込みは未実測。

### 7.9 依存の追加の有無
- 依存追加: なし。許容 12 区分・禁止リストとの照合: 追加なし
- 新規 `unsafe`: 本記録の推奨では 0 の見込み。要るなら §6 の 4

## 8. 制約・セキュリティ・スコープ外

- **制約**: Mac mini（M4）1 台の §39 の値だけが根拠。62 µs の分解（読み出し 38・検査 20）は揺れを含む。1 encode あたり約 4.1 µs は推定。B の `br.grad` の書き込みの範囲はコードで未確認（§1）
- **セキュリティ（OWASP）**: A03 — 範囲指定は `checked_*` で検証し範囲外は `Err`。A04・A08 — 「走った」ビットで検査されなかった step を有限と誤認しない／step ごとにフラグをリセットする／フラグは失敗トークンと分けて `Diverged` と `Poisoned` の区別を保つ／`commit_adamw` は検査の後にだけ呼ぶ。A06 — 依存は足さない。秘密情報・実機ホスト名・個人のパスは書いていない
- **スコープ外（追跡先の起票は所有者の承認後。本 PR では起票しない）**: `docs/README.md`・`perf/train-c3-step-breakdown.md`・`metal-train-step-single-wait-design.md` が context-budget の 30 KB を超えている点
- `Closes`／`Refs`: 受け入れ条件は設計記録の作成までで実装・測定を含まないため、PR は `Closes #5236`。実装・測定は #5237・#5238
