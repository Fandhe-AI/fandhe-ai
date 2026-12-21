# Metal 再生（下ろし方 B）の encode の内訳と削減案（設計記録）

イシュー #5233・親 #5232（Phase 10: 再生 B の GPU の空きを減らす）。実装は #5234、測定は #5235。書式は [`decision-record-template.md`](decision-record-template.md) に従う。

> **注記（2026-12-21）**: 再生の encode の legacy 経路（`__set_replay_encode_lean`・`--replay-encode lean|legacy`・§6 の切り替えスイッチ）は所有者承認のうえ削除済みで、lean（R1〜R4）が唯一の経路である。`perf/logs/` 配下の `--replay-encode legacy` を使う手順は、削除前の main でのみ再現できる。

## 0. 位置づけ・承認根拠・境界・推奨

- **承認根拠: なし**。本記録はコードと既存の計時を読んだ設計の記録までで、実際に得ていない承認は書かない。`crates/`・`docs/spec/`・公開面・依存・許容誤差・数値の契約は変えない
- 対象は Metal の学習 1 step 再生（`crates/autodiff/src/replay/`）の下ろし方 B（#5227 以降の Metal 既定）。コードの行は main `0941227e7` で確かめた（`312cdcda4`〔§39 の計測版〕との差は `crates/backend-metal/tests/pool_real_device.rs` だけで、replay 系ソースは同一）
- 計時の出典は [`perf/train-c3-step-breakdown.md`](perf/train-c3-step-breakdown.md) §39（#5228）と `perf/logs/train-c3-breakdown-4701/replay-2a-gap/aggregate.txt`。Mac の新しい計測はしていない
- **推奨（実装する）**: 承認の要らない 4 案（R1〜R4）を #5234 で実装する。残りは「本記録では採らない」とし、理由と戻す条件を §5 に書く
- 見込みの規模: B の encode の step ごとの和は **73.7 µs（step 5748.5 µs の 1.3%）**。encode を全部ゼロにしても減る上限はこの値で、採る 4 案の見込みは 10〜31 µs（§4。単価は未実測の仮定）。残る空き 約 0.85 ms のうち encode は小さい部分である

| 案 | 内容 | 利点 | 欠点・影響 |
|---|---|---|---|
| A（推奨） | 承認不要の R1〜R4 を実装し、#5235 で測る | bit 一致がコード上自明、公開面・unsafe・MSL に触れない | 削れるのは encode のうち 10〜31 µs 程度 |
| B | MSL の統合（R7）や plan 前倒し（R8）まで一度にやる | dispatch 数・検査の回数が減る | 計測前に大きく変える。GPU 側の効果が未測。REQ-8 の検査の網羅を作り直す |
| C | 何もしない | 変更なし | 兄弟の変更（非有限検査・CE の GPU 化）で dispatch が増えると encode が増える |

## 1. 計時の基準（取り違え防止）

見込みの基準は **trace なし（stamp の run）の B**（`aggregate.txt` section 9。5 round の中央値）。

| 区間 | aggregate.txt の行名 | B（trace なし） | B（trace 下） |
|---|---|---|---|
| cb1 の encode（S3→S4） | `h_enc1` | 19.0 µs | 39.5（`g0_enc1`） |
| cb2 の逆伝播の encode（S8→S9） | `h_encbw` | 35.1 µs | 58.0（`g1_encbw`） |
| cb2 の予備・更新・後処理の encode（S9→S10） | `h_encupd` | 21.0 µs | 31.0（`g1_encupd`） |
| 和（step ごとの和の中央値） | `cand_enc` | **73.7 µs** | 約 128.5（3 区間の単純和） |

- イシュー本文の「約 0.1 ms」は trace なしの逆伝播と trace 下の更新が混ざった値。本記録は trace なしに揃える。trace 下は encode が約 1.7 倍に伸びる（§39.5）
- §39 が測ったのは encode の 3 区間だけで、**ホストの区間より細かい（encode ごと・dispatch ごとの）時間は測っていない**。以下の 1 encode あたりの値は「区間時間 ÷ encode 数」の推定である
- encode は GPU が止まっている時間に当たる。cb1 の encode は step の頭（gap0）、cb2 の encode は待ち 1 の後（gap1）で、どちらも commit 前なので GPU と重ならない（§39.3・§39.4）

## 2. encode の列挙（B・C3 の形: rows=64・hidden=384・classes=9・枝 k=3）

数え方は、`ctx.encode`／`ctx.encode_with_status`（以下「encode」。`encode_inner`〔`crates/backend-metal/src/context.rs:540`〕は呼び出しごとに autoreleasepool・バッチの mutex・`record_dispatch`・`in_flight` への retain・token の clone・status の積みを行い、最初の 1 回だけ command buffer と compute encoder を作る）の呼び出し回数。1 step の cb は 2 個、compute encoder は cb ごとに 1 個。run.rs は `ReplayRunner::run`（`run.rs:1241`）が `encode_cb1`（`:1395`）→ 待ち 1 → `host_phase`（`:1562`）→ `encode_backward`（`:1640`）→ `encode_update`（`:1877`）→ 待ち 2 の順に呼ぶ。

**「新規 MTLBuffer」は呼び出しごとに作る小さなバッファ**（`MetalIndexBuffer::new_with_u32` による `newBufferWithBytes` と `MetalBuffer::new_with_data`）。「pool」は `alloc_*_pooled` の確保（プール経由）。

### 2.1 cb1（S3→S4。`h_enc1` 19.0 µs）

| # | run.rs の呼び出し | backend-metal の実体 | encode | dispatch | 新規 MTLBuffer（pool） |
|---|---|---|---|---|---|
| 1 | `embed_conv_pool_multi_forward_tracked` | `replay_c3_fused.rs:157` | 1 | 1（`k.fwd`） | 3: params 表・status・dummy（`:240`・`:260`・`:261`） |
| 2 | `concat_dropout_tracked` | `replay_small.rs:317` | 1 | 1 | 1: status |
| 3 | `gemm_nn_auto_tracked` | `replay_small.rs:415` | 3 | 3（Classic）または 4（split-K 2 パス。実機の route は未確認） | 3: status ×3（`:486`。左辺が詰め不要のため **1 個は未使用**）（pool 2: 詰めた B と C） |
| 4 | `transpose_copy_tracked`（bias の写し） | `replay_small.rs:295` | 1 | 1 | 1: status |
| 計 | | | **6** | **6〜7** | **8**（pool 2） |

#3 は classes=9 が 8 の倍数でないため、B の詰めコピー（`replay_pad_copy`）・GEMM・C の戻しコピーの 3 encode になる。左辺 `drop_out`（64×384）は offset 0 で 8 の倍数なので詰めない（status は 3 個作られるが 1 個は使われない）。

### 2.2 cb2 の逆伝播（S8→S9。`h_encbw` 35.1 µs）

| # | run.rs の呼び出し | backend-metal の実体 | encode | dispatch | 新規 MTLBuffer（pool） |
|---|---|---|---|---|---|
| 1〜2 | `gemm_fp32_strict_into_device_tracked`（dX・dW） | `ops.rs:5964` → `gemm.rs:4507` | 2 | 2 | 0（pool 2: `zero_bias`〔`gemm.rs:4572`〕） |
| 3〜5 | `split_dropout_backward_tracked` ×3 | `replay_small.rs:354` | 3 | 3 | 3: status |
| 6 | `conv_pool_multi_backward_tracked` | `replay_c3_backward.rs`（`:155`・`:188`・`:189`） | 1 | 1 | 3: dummy・params 表・status |
| 7 | `embedding_backward_csr_tracked` | `replay_fused.rs:421`〜`:423` | 1 | 1 | 3: perm・offsets・status |
| 計 | | | **7** | **7** | **9**（pool 2） |

### 2.3 cb2 の予備・更新・後処理（S9→S10。`h_encupd` 21.0 µs）

| # | run.rs の呼び出し | 実体 | encode | dispatch | 新規 MTLBuffer |
|---|---|---|---|---|---|
| 1〜3 | `snapshot_reserve`（`state.rs:629`。`copy_flat`〔`:188`〕が `transpose_copy_tracked` を params・m・v に 1 回ずつ） | `replay_small.rs:295` | 3 | 3 | 3: status |
| 4 | `encode_adamw`（`state.rs:596`）→ `adam_step_device_grouped_tracked` | `adam.rs:197`（`run_grouped`） | 1 | **9**（セグメントごと） | 0 |
| 5 | `encode_fill_rows`（埋め込みの行 0） | `replay_small.rs:393` | 1 | 1 | 1: status |
| 計 | | | **5** | **13** | **4** |

AdamW の 1 dispatch ごとに `setComputePipelineState` 1・`setBuffer` 4・`setBytes` 10 回（`adam.rs:257`〜）。9 セグメントで encoder への呼び出しは 135 回になり、更新の encode の中で呼び出し数が最も多い。このうち `beta1`・`beta2`・`eps`・`bias_correction2_sqrt` と pipeline はセグメント間で同じ値である（`base` から複製）。

### 2.4 集計と §39 の区間との対応

| 区間（§39） | 時間（trace なし） | encode | dispatch | 新規 MTLBuffer（pool） | 1 encode あたり（推定） |
|---|---|---|---|---|---|
| S3→S4（cb1） | 19.0 µs | 6 | 6〜7 | 8（2） | 約 3.2 µs |
| S8→S9（逆伝播） | 35.1 µs | 7 | 7 | 9（2） | 約 5.0 µs |
| S9→S10（更新・後処理） | 21.0 µs | 5 | 13 | 4（0） | 約 4.2 µs |
| 計（`cand_enc`） | **73.7 µs** | **18** | **26〜27** | **21（4）** | 約 4.1 µs |

- 「1 encode あたり」は run.rs 側の `with_taken`・view・`Vec` の組み立て、plan_* と `check_buffer_args`、バッファ生成、bind、dispatch の全部を含む平均で、内訳は未測定。cb1 の 6 encode のうち #3 の 3 encode は短い小物（コピー）で、平均を単純に当てはめられない
- 部品数（`Layout::parts_*`、`run.rs:214`〜）は cb1 が 4・逆伝播が 7・更新が 5（計 16）で、encode 数 18 とは違う（部品 1 個が複数の encode になるのは `gemm_nn_auto` の 3 encode のため）。**§37.4 は `79dbae929` 時点の cb2 だけで 12 encode・20 dispatch だった**。今の main でも cb2 は 12 encode・20 dispatch（7+5、7+13）で変わらない。cb1 の 6 encode・6〜7 dispatch は §37.4 に無く、本記録で数えた
- 下ろし方 A は encode 単位では数えていない（既定が B のため）。部品数は cb1 が 4+2k=10、逆伝播が 4+2k+max(k−1,1)=12（k=3。`run.rs:214`〜）で、B の 4・7 より多い。§39.6 のとおり B の encode が短い理由は部品数の差と整合するが、encode 単位の突き合わせはしていない
- 診断カウンタ `MetalContext::diagnostic_batch_counters`（`context.rs:318`。`encode_calls`・`command_buffers`・`wait_until_completed`）は encode 数 18・cb 数 2 の確認に使える。**新規 MTLBuffer と dispatch の数を数えるカウンタは無い**（#5234 で足す。§6）

## 3. encode が時間を使う場所（コードから読んだもの。割合は未測定）

1. **呼び出しごとのバッファ生成**: 21 個の `newBufferWithBytes` 相当と pool 確保 4 個。内容は status（毎回 0 の 1 要素）15 個・params 表 2 個・dummy 2 個・CSR 2 個。status は 21 個のうち 15 個を占め、しかも `gemm_nn_auto` の 1 個は使われない
2. **呼び出しごとの共通処理**: encode 18 回ぶんの autoreleasepool・mutex・retain・token の clone・`record_dispatch`。pipeline の取得（`cached_context`・`cached_replay_small` は `OnceLock<Mutex<_>>` の引き当て）も呼び出しごとに行う
3. **encoder への bind**: AdamW の 135 回が突出。融合順伝播は `setBuffer` 16・`setBytes` 12（`replay_c3_fused.rs:287`〜）
4. **ホスト検査**: `plan_*`・`check_buffer_args`・`not_aliased`・view の downcast（REQ-8 の境界検査。外せない）

## 4. 削減案と評価

「見込み」は、そのまま採って測った値ではない。**上限**は削る対象を含む §39 の区間時間、**目安**は新規 MTLBuffer 1 個を 0.5〜1.5 µs と置いた**未実測の仮定**による（#5235 で測り直す）。承認の列は、依頼の 5 類型（許容誤差・数値の契約・公開 API・依存の追加・NoCopy／unsafe の追加）のどれに当たるか。

| 案 | 内容・変える箇所 | 見込み（上限／目安） | bit 一致 | リスク | 承認 |
|---|---|---|---|---|---|
| **R1** 無駄な生成の除去 | ①`gemm_nn_auto_tracked_impl`（`replay_small.rs:486`）で左辺が詰め不要のとき未使用の status を作らない ②`replay_c3_fused.rs`・`replay_c3_backward.rs` の dummy を context 常駐の 1 個へ共有（読み取り専用スロットのみ。書き込み可能スロットは対象外） | 3 個削減／目安 1.5〜4.5 µs。上限は cb1＋逆伝播 54.1 µs | 影響なし（計算も結線も同じ。dummy は長さ 0 の枝を読まない） | 共有 dummy を書き込む経路が無いことの確認。`conv_pool_multi_backward` の `grad`（`device float*`・書き込み可能）は `grad_buf` が `None` のとき dummy が結線されるため、共有の対象から外すか、カーネル側の `grad_len == 0` による書き込み抑止（`replay_c3_backward.metal` の `wi < grad_len`）が dummy 結線時に成り立つことを #5234 で確認する | 不要 |
| **R2** params 表のキャッシュ | 融合順伝播・逆伝播の params 表（形が固定の再生では内容が毎 step 同じ）を、backend-metal の kernel オブジェクトが「内容をキーにした有界の表」（上限数を決め、超えたら作りっぱなしの従来経路）で持つ。`BackendOps` と autodiff は変えない | 2 個削減／目安 1〜3 µs。上限は 54.1 µs | 影響なし（同じ内容の読み取り専用バッファ。カーネルの `params` は `device const uint*`） | キーの比較コスト（params 表は数十語）・キャッシュの寿命と上限（A04）・バッファが GPU で使用中でも読み取り専用なので安全 | 不要 |
| **R3** status の束ね | `encode_with_status`（`context.rs:516`）が受け取る status を、バッチごとに 1 個の 0 初期化 pool バッファ（`alloc_zeroed_pooled`）の「スロット」へ置き換える。カーネルは変えず、スロットの先頭へ `check_buffer_args` が返す `CheckedBufferArg`＋`set_buffer_arg_at`（offset 付き。既存の安全な口）で bind。`synchronize`（`:717`）が登録順にスロットを読み、非 0 ならその呼び出しの `token` だけへ登録（現状と同じ）。`new_status` の各呼び出し元は「スロットの確保」に変わる | 14 個削減（15 のうち R1 で 1 個）／目安 7〜21 µs（最大の寄与）。上限は 73.7 µs | 影響なし（計算は不変）。**status の契約は同じ**: スロットは 0 で確保・成功時は 0 のまま・失敗の登録先は呼び出しごとの token | **A08**: スロットの取り違えで失敗が別の token に付く・読み忘れで失敗が落ちると fail-closed が崩れる。offset の整列（device バッファは 4 バイト、念のため 256 バイト間隔を推奨）が未確認。`encode_with_status` の「値渡し・`Rc`／`Arc` を使わない」契約は「バッチが所有するアリーナ」へ書き換える | **不要**（offset 付き bind に既存の安全な口を使う場合）。新しい `unsafe` の口が要るなら**承認が要る**（§7 論点 1） |
| **R4** AdamW の再設定の省略 | `encode_adam_dispatch`（`adam.rs:257`）を、セグメントの 2 個目以降で pipeline と不変の `setBytes`（`beta1`・`beta2`・`eps`・`bias_correction2_sqrt`）を再設定しない形にする（Metal の compute encoder は bind を dispatch 間で保つ。Mac で確認。buffer の offset・`numel`・`weight_decay`・`decay_factor`・`step_size`・flag は毎回設定） | 135 → 95 回（−40）／上限は `h_encupd` 21.0 µs の 3 割 約 6 µs（呼び出し数比の推定） | 影響なし（カーネルへ渡る値は同じ。既存の `unsafe` ブロックの中の呼び出しを減らすだけで、`unsafe` の数は変えない） | 他の経路（`run`）と共通の関数なので、`run` では全値を設定する。状態の持ち越しの前提を Mac で確認 | 不要 |
| R5 CSR を常駐バッファへ | `perm`・`offsets` を `upload_inputs` と同様の容量固定バッファへ書き、`embedding_backward_csr_tracked` へデバイス上の入力として渡す（`BackendOps` に口を足す） | 2 個削減／目安 1〜3 µs（コピーは upload 側へ移るだけで純減ではない） | 影響なし | 内部 trait への追加（`docs/compat-api-scope.md` §0 の内部扱いを実装時に確認）。得が小さい | 公開 API に当たらなければ不要 |
| R6 小さな encode の束ね | 転置 3（snapshot）・split 3 をそれぞれ 1 回の `ctx.encode` に積む（dispatch・カーネルは同じ） | encode −4／上限 平均 4.1 µs × 4 = 約 16 µs（バッファ生成と bind は残るのでこれ未満） | 影響なし | `BackendOps` への新口（複数の組を受ける）か、`encode` の複数クロージャ版が要る。status ごとの失敗の帰属を保つ設計が R3 と重なる | 公開 API に当たらなければ不要 |
| R7 dispatch の統合 | split ×3→1・snapshot の転置 ×3→1・AdamW ×9→1（MSL の変更）。dispatch 26〜27 → 14〜15 | encode 側は上限 約 25 µs（推定）。GPU 側は cb 内の dispatch 間の待ちが減る可能性があるが**未測定** | 要確認: 要素ごとの演算が同一なら bit 一致するが、AdamW の結合は数値経路に近い | MSL の変更（Mac でコンパイルして bit 一致を確かめる。CI は MSL をコンパイルしない）。GPU 時間が変わりうる（§37 の範囲） | 数値の契約に触れるなら**要承認**。触れないことを示せれば不要 |
| R8 検査の plan 前倒し | `plan_*`・`check_buffer_args`・`not_aliased` を再生の計画時に済ませ、step では bind と dispatch だけにする | 上限は `cand_enc` 73.7 µs の一部（検査分は未分解） | 影響なし | **REQ-8 の境界検査を外す案は採らない**。前倒しは、バッファの同一性・長さ・offset が step 間で変わらないことの検査（`bufs.validate`）が網羅の代わりになる場合だけ成立。大きな再設計 | 公開 API に当たらなければ不要 |
| R9 コマンドの使い回し | indirect command buffer などで事前に組んだコマンドを再生する | 上限 73.7 µs（全部。実際は AdamW のスカラーなど毎 step 変わる引数の更新が要る） | 要確認 | 新しい FFI と `unsafe`。監査が要る | **要承認**（NoCopy／unsafe。security-auditor の監査も要る） |
| R10 逆伝播の先行 commit | 逆伝播 7 encode のあと cb2 を commit し、更新の encode を GPU 実行と重ねる（cb 3 個） | 上限 `h_encupd` 21.0 µs | 影響なし（順序は保たれる） | cb 境界の固定的な遅れ（commit から GPU 開始 約 125 µs〔§39.3・39.4〕）が増える恐れ。重ねて得る 21 µs を食う可能性が高い。`Stage`・Diverged の契約の見直し | 不要。ただし本記録では採らない |

- **R3 の変種（採らない）**: status を 0 にして使い回す案（スロットを持たない共有 1 個）は、失敗の帰属（どの呼び出しが書いたか）と、複数の token が同じバッチに載ったときの取り違えが起きるため採らない
- 見込みの合計（採る 4 案）: 目安 約 10〜31 µs（R1 1.5〜4.5・R2 1〜3・R3 7〜21・R4 ≤6 の和。重複なし）。step 5748.5 µs の約 0.2〜0.5%。**単価が未実測なので、#5235 の測定で 1 個あたりの単価を逆算する**

## 5. 採る案と採らない案

**採る（承認不要・#5234 で実装）**: R1・R2・R3（既存の安全な口で書ける場合）・R4。理由: 計算・結線・カーネル・公開面・依存・許容誤差・数値の契約のいずれも変えず、bit 一致がコード上自明（同じ値を同じ順に渡す）。優先順位は **R1 → R2 → R4 → R3**（R3 は最大の寄与だが、fail-closed の取り違えを避ける設計とテストが要るため最後）。

**採らない（本記録では）**:

| 案 | 採らない理由 | 戻す条件 |
|---|---|---|
| R5 | 得が小さく（コピーは upload へ移るだけ）、内部 trait を増やす | R1〜R4 の後に CSR の生成が残りの主因と測れたとき |
| R6 | バッファ生成と bind は残る。`BackendOps` の新口が要り、R3 の設計と重なる | R3 の後で encode の共通処理（2.）が支配的と測れたとき |
| R7 | MSL の変更。GPU 側の効果が未測で、AdamW の結合は数値の契約に近い | per-dispatch の encode 時間と cb 内の dispatch 間の待ちを測り、有意と分かったとき（別 issue。数値に触れるなら承認） |
| R8 | 大きな再設計。REQ-8 の検査を弱めない設計が先に要る | 上記で検査が支配的と測れたとき |
| R9 | **要承認**（新しい FFI・`unsafe`）。引数の更新も要る | 所有者の承認と監査 |
| R10 | cb の増加で境界の遅れが乗る恐れ。#5239〜#5243（cb 1 個化）と矛盾する | cb 数の増加が許容できると測れたとき |

**兄弟の変更後も効くか**: #5237（GPU の非有限検査）は dispatch と encode を足し、#5239〜#5243（CE の GPU 化・cb 1 個化）は CE の dispatch を足すので、1 encode あたりの共通処理（R3・R1・R2）の価値はむしろ上がる。cb が 1 個になると encode の全部（約 74 µs＋増分）が commit 前に並ぶため、前の step の GPU 実行と重ねられる #5246・#5247 の前倒しとの組み合わせで効き方が変わる（encode が GPU 実行中に済めば critical path から外れ、本記録の削減は効かなくなる）。この点は #5235 の測定で「準備の前倒し後」にも測り直す必要がある。

## 6. #5234 への申し送り

- **切り替えスイッチ**: backend-metal 内部の `#[doc(hidden)]` な切り替え口（既存の診断入口の流儀）と、example の CLI フラグ（例: `--replay-encode legacy|lean`。既存の `--replay-lowering a|b` と同じ形）。**既定は削減あり**（`lean`）。`legacy` は R1〜R4 のどれも使わない従来経路
- **bit 一致の確かめ方**: CPU の `--verify-replay`（既存）と、Metal の `#[ignore]` テスト（`cargo test --release -p fandhe-ai-backend-metal -- --ignored`。Mac で `ulimit -n 4096`）。R3 は、同じバッチの 2 つの encode が別々に失敗するケース（境界検査の不正 id を 2 か所に仕込む）で、各 `token` だけに `InvalidArgument` が付くこと、成功時にスロットが 0 のままなことを**正のプローブ**で確かめる（`compile_fail` に頼らない）
- **計数で確かめる項目**: `diagnostic_batch_counters` の `encode_calls`（18 のまま）・`command_buffers`（2）・`wait_until_completed`（2）が変わらないこと。新規 MTLBuffer 数（21 → R1・R2・R3 で 21−3−2−14=2 〔perm・offsets〕）と、R4 の bind 回数（135 → 95）を数えるカウンタを backend-metal に足す
- **#5235 で測る**: 区間 S3→S4・S8→S9・S9→S10 と `cand_enc`（trace なし。基準 19.0・35.1・21.0・73.7 µs）。主指標は `cand_enc` の中央値、副指標は plain の step 時間。**判定規則は測る前に固定する**（案: 5 round の中央値で `cand_enc` が 10 µs 以上減り、min–max が基準と重ならず、step が 0.5% を超えて悪化しないこと。閾値は #5235 の PROCEDURE で固定。本記録の案は承認ではない）。単価（1 個あたりの時間）は、R1・R2・R3 を 1 つずつ入れた版で逆算する

## 7. 所有者へ戻す論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. R3 で offset 付き bind に新しい `unsafe` の口が要る場合 | (a) 既存の `set_buffer_arg_at` で足りるので不要 / (b) 新しい口を足す（監査つき承認） | (a) を #5234 で確かめ、足りなければ R3 を外して R1・R2・R4 だけ実装 | 確認があるまで R3 は実装しない（R1・R2・R4 は進める） |
| 2. R9（indirect command buffer）・R7 のうち数値の契約に触れる部分 | 実装する／対象外 | 対象外（効果が未測。R1〜R4 の測定後に再検討） | 確認があるまで実装へ進めない（保留のまま） |
| 3. #5235 の判定閾値（`cand_enc` −10 µs 以上・step +0.5% 以内） | 承認／変更 | 案のまま測る前に PROCEDURE へ固定 | 閾値は固定しない＝測定へ進めない |

実際に得た承認は無い（承認: なし）。

## 8. 保守・運用チェックリスト（イシュー #5233）

### 8.1 公開形
該当なし（`crates/` を変えない設計記録。R1〜R4 は backend-metal の非公開の内部。`api_surface.rs` の否定ガードは変更しない）。

### 8.2 rustdoc と doctest の例
該当なし（公開 API なし）。#5234 の失敗系の検証は正のプローブで組む（§6）。

### 8.3 エラー型
該当なし（新しいエラー型なし）。R3 は既存の `MetalError`／`BackendError::InvalidArgument` の登録先（`token`）の契約を保つ。検証順（入力検査 → バッファ確保 → encode）は変えない（A03）。

### 8.4 テスト計画
| 受け入れ基準 | テスト | 区分 | `<metal-node>` |
|---|---|---|---|
| encode と dispatch の列挙・§39 との対応 | 本記録 §2（コードの読み。テストなし） | 設計 | 未実測 |
| #5234 の bit 一致・失敗の帰属 | §6 の `#[ignore]` テストと `--verify-replay` | `#[ignore]`・CI（CPU） | 未実測 |

### 8.5 数値契約
REQ-2 の複合判定・tolerance 定数・baseline は変えない。R1〜R4 は FMA 契約・f64 長軸縮約に影響しない。R7 の AdamW 統合だけが数値経路に近く、数値に触れるなら承認が要る（baseline の追加・更新: なし）。

### 8.6 互換への影響
該当なし（公開 API の変更なし）。

### 8.7 適用記録・索引・追跡表
- [ ] `docs/compat-api-scope.md` の適用記録は不要（公開 API なし）
- [x] `docs/README.md` の索引を更新した
- [ ] 追跡表 `docs/compat-matrix-ari-tracker.md` は対象外

### 8.8 ベンチと性能への影響
本記録は既定経路を変えない。#5234 の実装で遅くなりうるのは R3（スロットの管理）のみ。前後比較は §6 の計画（5 round の中央値・規則は測る前に固定）。実測は未実施（未実測）。

### 8.9 依存の追加の有無
- 依存追加: なし
- 許容 12 区分・禁止リストとの照合: 追加なし
- 新規 `unsafe`: 本記録の推奨（R1〜R4）では 0。R3 で新しい口が要る場合と R9 は承認の対象（§7）

## 9. 制約・セキュリティ・スコープ外

- **制約**: 機体は Mac mini（M4）1 台の §39 の値だけ。encode ごと・dispatch ごとの時間は未測定で、1 encode あたりの値と新規 MTLBuffer の単価（0.5〜1.5 µs）は推定・仮定。A の encode 単位の数えと split-K の route は未確認。採否の最終判断は所有者
- **セキュリティ（OWASP）**: A04・A08 — 削減案は status 検査（fail-closed）・token への伝播・REQ-8 の境界検査を弱めない。弱める案（R8 の検査の撤去）は採らない。R3 は失敗の帰属を保つ条件を §4 に書いた。秘密情報・実機ホスト名・個人のパスは書いていない
- **スコープ外（追跡先の起票は所有者の承認後）**: `perf/train-c3-step-breakdown.md`（約 292 KB）と `metal-train-step-single-wait-design.md`（約 66 KB）の 30 KB 超過の解消／cb 内のカーネルの GPU 時間（§37 の範囲）／待ちの上乗せ（OS・ドライバ側の固定的な遅れ）の短縮
- `Closes`／`Refs`: #5233 の受け入れ条件は設計記録の作成までで実測を含まないため、PR は `Closes #5233`。測定・実装は #5234・#5235
