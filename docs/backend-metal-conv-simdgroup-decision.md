# Metal conv の fwd・dX を統合 simdgroup GEMM で流す新経路の決定記録（イシュー #5040）

> **状態: 実装済み（`perf/5040-conv-kmajor-gemm`。本体 `d5566e134`・レビューと監査の是正 `89f2fa4c8`・再監査の是正 `773579700`）**。判断点（計画 `5039` の「所有者が決める点」1・2・4・5・10・11）は所有者が推奨どおり承認済み。親は #5039（段 1: C3 学習 step の Metal カーネル改善）。前提は #5041（im2col・col2im の 32bit 添字）。

conv2d の順伝播（fwd）と入力勾配（dX）を、k-major の 32bit im2col／col2im と、バッチ全体を 1 本にした simdgroup GEMM で流す新経路を足した。契約（REQ-2 判定・FMA 契約・soft-f64 の蓄積順・公開 API・依存）は変えない。本書は決定・条件・理由・検証を記し、**実測値は baseline ではない**。

## 1. 決定

### 1.1 経路

| 方向 | 順序 |
|------|------|
| fwd | k-major im2col（`[K_g, col_ld]`。pad 列は 0）→ 統合 GEMM（M=Cout・N=`col_ld`・K=K_g）→ 並べ替え＋bias＋ReLU（`[Cout, col_ld]` → `[N, Cout, P]`） |
| dX | g の並べ替え（`[N, Cout, P]` → `[Cout, col_ld]`。pad 列は 0）→ 統合 GEMM（M=K_g・N=`col_ld`・K=Cout。A は weight の転置 view）→ k-major col2im（soft-f64・(kh, kw) の蓄積順は不変） |

- `col_ld` は `N * P` を 8 の倍数へ切り上げた 1 行の列数。列は独立なので、有効列の値は pad 列の有無で変わらない。
- 統合 GEMM は 2 段 API（計画 `plan_strided_tiled`・encode `encode_strided_tiled_planned_tracked`）で呼ぶ。**`should_split_k` を通らず**、classic の単一 K ループ（K 昇順の FMA 連鎖）だけを使う。fwd の K は K_g（(ci, kh, kw) 昇順）、dX の K は Cout（co 昇順）。
- bias なしの fwd は `+0.0` を足さない。`-0.0` はそのまま保たれる。

### 1.2 適格判定と戻り先

判定は純関数（`conv_forward_model.rs`・`conv_backward_model.rs` の `simdgroup`）で、**最初の encode より前**に行う。次のどれかが外れると今の経路（fwd は bias 融合バッチ GEMM または `call(i)` のループ、dX は `batch()`）へ戻る。数値の契約は同じ。

| 条件 | 内容 |
|------|------|
| 装置 | Apple7 以上すべて（`ctx.caps().metal_apple7_supported`）。機種はこれ以上絞らない |
| 切り替え | `__set_conv_simdgroup_enabled`（既定 ON） |
| 形 | groups が 1・Cout % 8 == 0・K_g % 8 == 0 |
| 配置 | weight の offset % 4 == 0 |
| 添字 | k-major・並べ替えは `int` 添字だけ。要素数と中間座標が `i32::MAX` 以下（`kmajor_index_fits_i32`）、GEMM の次元は `u32` 以下 |
| grid | 並べ替えの grid の各次元が 65535 以下（`CONV_REORDER_MAX_GROUPS_PER_DIM`。x は `ceil(p / 64)`、y は `cout`、z は `n_batch + 1`） |
| 幾何 | `dims` の `n_batch`・`p` が計画の幾何と一致 |
| 活性化 | fwd は None・ReLU。dX はなし |

- **戻るのは、計画の段階で適格でない形だけ**。統合 GEMM の計画エラーのうち、形の不適格（`StridedTiledIneligible`・`DimensionExceedsU32`・`DimProductOverflow`）だけが旧経路へ戻る（`ops.rs::is_unified_gemm_shape_ineligible`）。パイプライン構築の失敗・バッファ長の不一致などは旧経路へ戻さず `Err` で返す（失敗を隠さない）。
- 戻った回数はルートカウンタに出る（1.6）。

### 1.3 判定方式

- **REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）のまま**。tolerance・baseline は追加も変更もしない。新経路の K ループは 1 本の連続ループで、classic の simdgroup GEMM と同じ扱い（`gemm_simdgroup_parity.rs` が CPU 参照との `assert_parity` で判定する）。
- 新旧（同じバイナリで切り替え関数を使った比較）と既存の合成経路の **bit 一致は M4 で観測した事実**で、構成から保証されるものではない。M1〜M3 と M5 では**未観測**。不一致の機種が出たら、判定を緩めず、その機種から新経路を外すか所有者へ戻す。
- `ops.rs` の常駐 conv の「Tape 経路と bit 一致の目標」の文言は、この趣旨に合わせて直した。

### 1.4 結線（`unsafe` を増やさない）

- k-major im2col／col2im の `col_ld` は、`encoder_args::set_u32_arg`（MT-2）で**空き index 3 へ先に結線**してから、既存の dispatch 関数（`Im2colDims` の構造体 `setBytes` を持つ既存ブロック）を呼ぶ。index 3 は `im2col_f32`・`col2im_f32` とも未使用。
- この方式は「Metal の引数テーブルが `setComputePipelineState` の後も残る」ことに依る。**M4 の実機で、pad 列ありの B=53 を含む形で確かめた**（`conv_simdgroup_real_device_tests_5040`）。ほかの機種では未確認。
- 並べ替えの 2 本（`conv_cols_to_nchw_f32`・`conv_nchw_to_cols_f32`）は新設シェーダーで、MT-1・MT-2・MT-3 で結線する。
- `unsafe {` の数は `crates/backend-metal` 全体で前後とも **181**（増減 0）。MT 行は `docs/backend-metal-resident-stage23-unsafe-audit.md` §4.2（MT-19〜MT-21）と §26。

### 1.5 入口の多層防御

- 並べ替えの encode 入口で、計画と同じ判定（`ConvSimdgroupGeometry::dims_valid`）を**再検査**する。k-major im2col／col2im の入口は長さと `kmajor_index_fits_i32` を再検査し、`int` 専用カーネルを守る。
- 計画の時点で、バッファ長と必要 span を照合する。fwd の bias の検査も最初の encode より前に置く。
- カーネル側は `gid` の手動境界検査を維持する（REQ-8）。

### 1.6 ルートカウンタ

- `#[doc(hidden)] pub fn __diagnostic_conv_route_counters()` が fwd_simdgroup・fwd_fallback・dx_simdgroup・dx_fallback を返す。実機テストは、新経路を通ったか戻ったかをこれで確かめる（単体テストは通るのに実際は通っていなかった、という見落としを防ぐ）。
- 切り替えは `__set_conv_simdgroup_enabled(bool)`（`#[doc(hidden)]`。facade の公開面に含めない）。既定は ON。

## 2. 理由

- 順伝播・逆伝播とも GEMM が支配的で、バッチ全体を 1 本の統合 GEMM にすると本番の `gemm_simdgroup_tiled` とタイル表（M4・M4 Max）にそのまま乗る。
- fwd と dX で、GEMM の encode 入口・並べ替えカーネル・k-major の配置を共通にできる。
- 契約（dX は GEMM → soft-f64 col2im）を保つ形は、この構成のほかにない。
- 案 B（implicit GEMM。conv1d 形限定・新カーネル族）は採らない。段 2 で順伝播の col を逆伝播へ持ち越す道を塞ぐため。

## 3. 実測（Mac mini・Apple M4・`89f2fa4c8`・5 round の中央値・µs）

**baseline にしない**。出典は「Mac mini 実測（PR 本文）」。生ログはリポジトリに置かない。`773579700` は最初の encode より前の長さ検査を足しただけで encode の順序と MSL は同じため、測り直していない。`d5566e134` でも同じ計測をし、各値の差は ±5 µs 以内だった。

| B | k | fwd 3 dispatch の和 | fwd 新（whole） | fwd 旧（whole） | dX 3 dispatch の和 | dX 新（whole） | dX 旧（whole） |
|---|---|---|---|---|---|---|---|
| 64 | 3 | 526.5 | 442.5 | 749.0 | 517.6 | 553.5 | 838.7 |
| 64 | 5 | 595.5 | 642.6 | 1212.0 | 793.4 | 829.1 | 1361.3 |
| 64 | 7 | 797.6 | 841.9 | 1673.7 | 1078.1 | 1105.7 | 1875.6 |
| 53 | 3 | 327.1 | 373.8 | 633.4 | 426.6 | 462.1 | 699.1 |
| 53 | 5 | 502.7 | 549.6 | 1009.9 | 663.2 | 691.3 | 1133.3 |
| 53 | 7 | 673.5 | 721.6 | 1393.3 | 897.6 | 924.3 | 1555.3 |

内訳（B=64。fwd は im2col／GEMM／並べ替え、dX は並べ替え／GEMM／col2im）:

| k | fwd | dX |
|---|-----|----|
| 3 | 281.1／193.4／52.0 | 53.5／193.6／270.5 |
| 5 | 230.2／312.1／53.1 | 52.4／307.0／433.9 |
| 7 | 319.9／421.5／56.2 | 55.4／425.4／597.3 |

- B=64・k=3 の fwd im2col だけ round ごとの値がばらつく（170.6〜287.0 µs。`d5566e134` でも 177.7 µs の round が 1 つあった）。k=5（230.2 µs）より遅く、ほかの形は round 間でほぼ一定。原因は調べていない。
- 新旧は同じバイナリで切り替えを使って比べた。whole は `ops` 経由の conv が積むバッチの GPU 時間の合計。3 dispatch の和は 1 dispatch ずつ commit した値で、whole とは足し方が違う。両者は直接比べない。
- 新は旧の fwd 0.50〜0.59 倍・dX 0.59〜0.66 倍。計画の所有者が決める点 12（新が旧より速くない、または fwd の 3 dispatch の和が 2.5 ms を超える）には**当たらなかった**。
- 他機種（M1〜M3・M5）の性能・数値は未確認。

## 4. 検証

### 4.1 Mac 実機（`#[ignore]`・Mac mini・Apple M4・`d5566e134` と `89f2fa4c8` で同じ結果）

| テスト | 件数 |
|--------|------|
| `im2col_col2im_parity` | 6 |
| `conv_simdgroup_real_device_tests_5040`（crate 内。新規） | 4 |
| `im2col_index32_real_device_tests_5041` | 2 |
| `conv2d_forward_resident_tape_real_device` | 5 |
| `conv2d_forward_device_real_device` | 3 |
| `conv2d_backward_device_real_device` | 4 |
| `conv2d_backward_resident_real_device` | 2 |
| `layer_norm_device_real_device` | 7 |
| `gemm_simdgroup_parity` | 9 |
| `gemm_strided_parity` | 15 |
| `im2col_source_evidence`（`#[ignore]` なし。Linux と Mac の両方） | 16 |

- `conv_simdgroup_real_device_tests_5040` の中身（テスト名より）: `c3_fwd_new_matches_old_and_host_reference`・`c3_dx_new_matches_old_and_host_reference`（C3 形の新旧 bit 一致とホスト参照との判定）、`ineligible_shapes_fall_back_for_fwd_and_dx`（旧経路への戻りとカウンタ）、`special_values_and_negative_zero_new_matches_old`（特殊値・`-0.0`）。ファイルには `#[ignore]` 付きの診断 `gpu_time_per_dispatch_diag`（dispatch ごとの GPU 時間。3 節の値の取得元）もあり、上の 4 件には含めていない（3 節の計測として別に回した）。`special_values_and_negative_zero_new_matches_old` は dX の K（= Cout）が 8 の倍数で 16 の倍数でない形（Cout=24）を含む（`89f2fa4c8` で追加）。

### 4.2 Linux の単体テスト

- 純関数モデル（`conv_forward_model.rs`・`conv_backward_model.rs`・`im2col_model.rs`）に、適格判定の各条件を 1 つずつ外すと `None` になるテスト、不適格形・dims 不整合の検査、C3 形が統合 GEMM 経路に入ること。
- ホスト模型: 並べ替え・k-major im2col／col2im・統合 GEMM を Rust で書き、従来の合成（Tape 側）と bit で突き合わせる。pad 列と端数バッチを含む。
- 陰性対照: dX の co 逆順の参照が昇順と bit で異なる（入力が結合順の違いを検出できる＝M4 での一致に意味がある）。
- `im2col_source_evidence`: k-major 入口が `int` 添字・`col_ld` を buffer 3 に持つこと、境界検査の維持、並べ替えカーネルの式。
- `scripts/check-cross.sh metal-tests` で macOS 向けの型検査と clippy（dead_code を含む）。

## 5. 範囲外

- dW の改善（計画の Phase 3b・PR-4）。所有者が範囲に入れた場合だけ。
- M5 での観測。
- 1 step 全体の効果（#5043 で測る）。
