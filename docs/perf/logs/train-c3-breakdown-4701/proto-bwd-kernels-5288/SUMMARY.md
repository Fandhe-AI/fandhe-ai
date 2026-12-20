# 融合逆伝播カーネルの試作 P3・P4（#5288）の要約

値はすべて診断値で、baseline にも目標にもしない。試作はローカルのブランチ `proto/5288-d-kernels`（push していない）。本体の `crates/`・公開面・依存・許容誤差は変えていない。手順・有効条件は `PROCEDURE.txt`（測る前に `f797a5f6a` で固定。測った後に変えていない）、集計は `aggregate.txt`。

## 結論

- **P3（dX の枝合流の条件つきネイティブ f32 加算）: 効果あり。** cb2 の GPU 時間は 2602.0 → 2426.8 µs、分割時の融合逆伝播は 2218.8 → 2048.1 µs（中央値どうしの差 −175.2・−170.8 µs）。差は 5 round すべてで同じ向き（減）で、§46.4 の見込み −100〜−250 µs の範囲に入った。
- **P4（dW の lane 割り当て・k=5 の分割）: 効果は判別できない。** 差の中央値は cb2 −2.2 µs・融合逆伝播 +5.6 µs で、round ごとの向きが割れた。§46.4 の見込み −80〜−200 µs に届かない。
- **P3+P4: P3 だけと同程度。** cb2 −170.9 µs・融合逆伝播 −164.8 µs で、P4 を足した分の上積みはない。
- どの変種も出力は変更前と bit 一致（下の確認）。値の契約は変えていない。

## 測った値（Apple M4・全部入り再生 Metal・B・l2・spin・T=135・batch 64・5 round の中央値〔min–max〕・µs）

分割なし（b。cb2 = 2 個目の cb の GPU 区間）:

| 腕 | cb2 の GPU 時間 | G（cb1+cb2） | step（trace 下） | base との差（中央値どうし）cb2 | round 別の差 |
|---|---|---|---|---|---|
| b-base | 2602.0（2597.4–2611.9） | 4797.8 | 5413.3 | — | — |
| b-p3 | 2426.8（2423.7–2432.7） | 4621.3 | 5238.4 | **−175.2** | −180.9 −175.0 −173.6 −187.7 −169.4（全 round で減） |
| b-p4 | 2599.8（2599.2–2601.1） | 4794.4 | 5412.5 | −2.2 | −8.1 −2.4 +3.8 −12.1 −2.8（割れる） |
| b-p3p4 | 2431.2（2430.3–2435.5） | 4626.3 | 5246.5 | **−170.9** | −177.7 −171.5 −162.5 −176.4 −170.9（全 round で減） |

分割あり（s。1 step を cb 14 個に分け、融合逆伝播の排他時間を測る）:

| 腕 | 融合逆伝播の排他時間 | U2（cb2 の和） | base との差（中央値どうし）融合逆伝播 | round 別の差 |
|---|---|---|---|---|
| s-base | 2218.8（2216.6–2228.3） | 2595.5 | — | — |
| s-p3 | 2048.1（2041.3–2049.2） | 2424.2 | **−170.8** | −173.0 −180.2 −169.6 −168.0 −175.7（全 round で減） |
| s-p4 | 2224.4（2217.8–2225.3） | 2593.2 | +5.6 | +0.4 −3.9 +6.4 +1.1 +8.3（割れる） |
| s-p3p4 | 2054.1（2047.7–2056.8） | 2429.0 | **−164.8** | −162.3 −174.2 −168.1 −161.6 −169.3（全 round で減） |

- 差は中央値どうしの差で、足し引きして幅は導いていない。同じ実装どうしの比較の分解能の目安 29.4 µs（§44.2 の S_pair）は判定規則ではない（正式な判定は #5290・#5291 で同じ回に測る）。この表は参考で、判定に使わない。
- 分割の伸び（U2 ÷ b の G2）は 4 変種とも −0.09〜−0.25% で、有効条件（5% 以内）を満たす。分割下の融合逆伝播の値を非分割の内訳として使える。
- 全 40 run が有効（取り直し 0 件・ゲートの発火 0 回）。loss_first は 40 run とも 2.1988368。step の差は G の差とほぼ同じ向き・大きさ（b-p3 −174.9 µs）で、GPU 時間の減りが step に出ている。
- base を基準にした割合（参考）: P3 は融合逆伝播 −7.7%、cb2 −6.7%、step −3.2%。

## 変えた箇所（試作ブランチ。本体 `54acc4399` との差 8 ファイル +1337／−60。うちテスト 約 900 行）

- `crates/backend-metal/src/shaders/replay_c3_backward.metal`（`conv_pool_multi_backward`、+121／−15）
  - `#if RC3B_P3`・`#if RC3B_P4` で変種を切り替える。define なし（base）の計算は変更前と同じ（合流の 4 本の `ebc_f64_narrow` を一度配列に置いてから使う並べ替えだけ。値は同じ）。
  - P3: `rc3b_native_ok`（ビットで判定。ゼロ、または指数部 27〜254）と `rc3b_add_native`（ゼロはビットで処理し、非零どうしだけ f32 加算）。4 チャネルとも両項が条件を満たすときだけ速い経路に入り、そうでなければ 4 本とも変更前の soft-f64 経路。
  - P4: dW・db 役の lane を `kw = e / c`・`ci = e % c`（書き込み先は `ci * k + kw` のまま）にし、k=5 で要素数 `c*k+1` が 256 を超える枝の要素の範囲を 2 つの threadgroup に分ける。分けた後ろ側の threadgroup は dW・db 役の末尾（`sum_o` の後ろ）に置き、dX 役の開始位置（`dw_tgs`）がずれる。
- `crates/backend-metal/src/replay_c3_backward.rs`: 変種ごとのパイプラインを初回使用時に作る（base は生成時）。`conv_pool_multi_backward_with_kernel`（変種指定）と、dispatch の encode 回数の計数。
- `crates/backend-metal/src/replay_bwd_kernel_runtime.rs`（新規）: 変種の選択（`AtomicU8`・既定 base）と計数。`lib.rs` の `__set_replay_bwd_kernel`・`__diagnostic_replay_bwd_kernel`（`#[doc(hidden)]`）。
- `crates/backend-metal/src/replay_c3_backward_model.rs`: `split_dw_branch`・`p4_extra_tgs`・`grid_for`（分割の規則のホスト側の式）と、P3 の述語・合流・P4 の規則の Linux 単体テスト。
- `crates/facade/examples/c3_train_breakdown.rs`: `--replay-bwd-kernel base|p3|p4|p3p4`。未知の値は拒否、`--replay on` と（base 以外は）`--device metal` が必須。base 以外のときだけ jsonl に `replay_bwd_kernel` と変種ごとの `replay_bwd_kernel_dispatches`（効いた回数）を出す。base の出力は不変。
- 実機テスト: `replay_c3_backward_variants_real_device_tests_5288.rs`（新規・`#[ignore]`）と、5185 のテストを全変種で流す入口（`run_all_variants_for_5288`）。

## スイッチ・失敗時の扱い・unsafe・メモリ

- 既定は base（main と同じ計算）。変種は example の引数かテストの `__set_replay_bwd_kernel` で選ぶ。プロセスワイドで、作る前の計画には効かない。
- 失敗時: 変種のコンパイルは初回使用時で、失敗は起動の `Err`（`launch_err`）として返り、base や既存カーネルには波及しない。境界検査・status・NaN 化の経路は変更前と同じコードを共有し、P4 の分割した threadgroup も `ids` 全検査（threadgroup 0）・`status`・`grad_len` 検査を維持している。
- `unsafe` の増減: 0（新規なし）。
- 増えるメモリ: threadgroup memory・バッファの増加なし。P4 は threadgroup の数が増える（C3 の実形 c=64 では o=128 の k=5 枝ぶん +128 個）。
- ホストのバッファ・公開 API・依存の変更なし。

## 確認の結果

- Linux: `cargo fmt --check`・`cargo clippy --locked -p fandhe-ai-backend-metal -p fandhe-ai --all-targets -- -D warnings`（Linux と `--target aarch64-apple-darwin` の両方）が警告なし。`cargo test --locked -p fandhe-ai-backend-metal --lib` 907 件通過、example のテスト 26 件通過。
- Mac（実機テスト・`--ignored`）: 全変種の出力が base と `to_bits` 完全一致（NaN の中身も同じ）。入力は、乱数・C3 の実形（N=64・53。c=64・o=128・k=3/5/7）・k=5 の分割の境目（要素 256／257）・積の指数部 24〜32 に散らした境目・相殺（枝 1 が枝 0 の符号反転）・合流の overflow（単独の dX は有限で合流が inf になる要素 152 個）・非正規化数の dX・NaN/inf/±0・非正規化数を混ぜた g と w・w=0。各ケースで base の dX が、枝を 1 本ずつ流して合流した逐語モデル（soft-f64）とも一致し、速い経路に入る群と戻る群の両方が実在することを確かめた。5185 の既存の照合（枝ごとの main の疎な逆伝播との bit 一致）も 4 変種で通った。P3 のホストの述語・合流は、境目・ゼロの符号・桁落ち・overflow の tie を含む約 60 万対で soft-f64 合流と bit 一致する単体テストがある。
- `--verify-replay 60`（metal・全部入り spin）: 8 腕（plain・split × base・p3・p4・p3p4）がすべて rc=0・`pass:true`・不一致 0・再生 59 step。base 以外は自分の変種の dispatch 回数が 60 で、他の変種は 0（`aggregate.txt` の 0.）。base はキーが出ない。

## bit 一致の根拠（P3）

- 両項が 0 または指数部 27 以上の正規数のとき、非零の和は 2^−123 以上の倍数で、結果は 0 か正規数。入力にも出力にも非正規化数が出ないので、GPU の非正規化数の 0 扱い（FTZ）に触れない。相殺で 0 になる和は +0。overflow は最近接偶数丸めで inf（soft-f64 側と同じ）。f32 の和を binary64 で丸めてから f32 へ丸める経路は二重丸めの誤りが起きない（シェーダ冒頭の契約）ので、ネイティブの f32 加算と同じ値になる。
- 条件の判定はビットで行う（浮動小数の比較は使わない）。NaN・inf（指数部 255）・非正規化数（指数部 0）は戻り先の soft-f64 経路。ゼロは `rc3b_add_native` がビットで処理し、コンパイラが `x + 0` を畳んで符号を変える経路を作らない。
- コンパイラ: `compile_source` は `mathMode = Safe`・`MathFloatingPointFunctions = Precise` で、fast-math による結合順の変更はない。P3 の加算は隣に積がなく、FMA 化の相手がない。最終的な確認は実機の bit 一致で行った。
- P4: 要素の割り当てを変えるだけで、要素ごとの n 昇順の binary64 逐次和は変えていない。

## 本実装に要る承認

- 現時点で見つかったものはない（数値契約・許容誤差・`unsafe`・公開 API・依存のどれも変えていない）。本実装にするなら、シェーダの変更として既存の `replay_c3_backward_model.rs` の逐語モデルを P3 の合流まで広げることと、証跡テストの更新が要る。P4 は効果が判別できないので本実装に進めない。

## 分からなかったこと・限界

- **P3 の速い経路に入る要素の割合は、実際の学習データでは測っていない。** 実機テストの乱数入力では全群が条件を満たすが、実データでは未確認。dispatch の計数は「変種のパイプラインで encode した回数」であって、速い経路に入った割合ではない。減りが −170 µs に収まる理由が、割合が高いことなのか、もともと見込みが高かったのかは区別できない。
- P4 が効かなかった理由（lane 割り当てと k=5 の分割が dW・db 役の時間の主因ではない、`tg_tp`・`tg_g`・`tg_row` の読み込みが分割で重複する、k=7 の分割をしていない、など）は切り分けていない。
- P3+P4 が P3 単独より 4〜6 µs 大きい（cb2 +4.4・融合逆伝播 +6.0）理由は切り分けていない。2 つの差は P4 単独の中央値の差（+5.6 µs）の範囲と同じ大きさで、足し引きして意味づけしない。
- 測ったのは Apple M4 の 1 台・5 round。腕の順は round ごとに替えた。

## 手順からの逸脱

- ビルドは、中止した回に取った hw-lock の中で作ったバイナリをそのまま使った（測定のやり直しで再ビルドしていない。バイナリの sha256 が `bin-sha256.txt` と一致することを確かめた）。
- 1 回目の駆動を所有者の都合で中止し、`out/` を別名に退避して verify から全部やり直した（記録の値は 2 回目だけ）。ほかの手順の変更はない。測定中に自分の別コマンドは流していない。

## 記録に含めたもの・含めないもの

`PROCEDURE.txt`・`build.sh`・`driver.sh`・`split.patch`・`rec.sh.patch`・`kernels_5288.py`・`aggregate.txt`・`driver.log`・`bin-sha256.txt`・`k/`（verify の jsonl）・`trace/<run>/example.jsonl` と `cbk.tsv.gz`。`.trace` の原本・xml・ゲートのログ・ビルドログ・stdout は含めない。

## コミット

- 試作（ローカルだけ。push していない）: `7de155b77`・`36e1dabaa`（ブランチ `proto/5288-d-kernels`、本体 `54acc4399` の上）。
- 手順の固定: `f797a5f6a`（`docs/5288-proto-summary`）。この要約と測定結果は、その上のコミット。
