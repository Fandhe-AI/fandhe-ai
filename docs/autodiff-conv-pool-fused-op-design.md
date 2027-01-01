# conv1d＋relu＋マスク加算＋時間方向 max の内部融合 Op（融合 Op 段 0）の設計記録

イシュー #5080（親 #5098）。基準 HEAD は `d349bf233`。本書は設計の記録で、コード・依存・CI・`docs/spec`・tolerance・baseline・公開 API は変えない。

## 0. 結論（要点）

- C3 の 3 枝の「conv1d → relu → add(mask) → max(dim=2)」を、内部 Op 1 つ（`Op::Conv1dReluAddMax`。公開 API なし）にまとめる。
- 契約は等級 1（§3）。同じ backend の eager 合成と `to_bits` で一致する。
- 能力メソッド 2 つは既定 `Unsupported`（§4）。
- 戻しの層は A0・A・A′・B（§5。A0 は段 1 で足した形の問い合わせ）。前提が崩れる入力は fail-closed で eager へ戻す。
- 進む・打ち切る基準は `docs/perf/logs/train-c3-breakdown-4701/fused-pool-stage0/RULE.txt` に測定前に固定した（本書に数値を二重に書かない）。

## 1. 位置づけ・承認・境界

- #5038 の段 1・2a・3 とは別の「融合 Op 段 0」である。結果で、段 1（facade に公開の融合関数を足す）へ進むかを決める。利用者側の動機は fandhe-edge-model#895。
- 承認は #5098 本文の「承認」節に記録された 2026-12-11 の所有者の承認による。範囲は次のとおりで、広げない。
  - 段 0 の実装と起票
  - `#[doc(hidden)]` の入口が crates.io に出ることの許容
  - 詰め物位置の省略（上界の検査つき）を等級 1 として入れること
- 承認に含まれないもの: 段 1（公開の融合関数・REQ-12 との整合・crates.io への公開）、B4（事前合成）、段 3、CUDA 専用カーネル（cudarc の `launch` に新しい unsafe が要る）、embedding 逆伝播、mask の fill 方式、3 枝を 1 回の呼び出しにまとめること、tolerance の変更。
- 既存の決定との関係:
  - `docs/autodiff-metal-vjp-gpu-fusion-decision.md`（#4973）の C2 は #4974 で見送りになり、`docs/perf/train-c3-step-breakdown.md` §24.7 は「再提案しない」とする。段 0 は Tape の 1 ノードとしての融合 Op で、VJP の GPU 化はその backend の能力として実装する。Metal の能力の着手は #5089 の判定の後である。
  - `docs/autodiff-graph-optimization-scope-decision.md` §5 の区分 A／B／C（B-3〜B-5 は bit 同一の契約）との関係も同様に整理が要る。
  - これらとの区別を認めるかは所有者の判断（#5098 の承認の範囲）であり、本書では確定させない。

## 2. 対象の演算と形

- C3 の各枝: x `[N, C, T]`・w `[O, C, k]`・b `[O]`（省略可）・mask `[N, 1, T]` か `[N, O, T]`（値は 0 か −1e9）。
- padding = k/2、stride・dilation・groups は 1、f32。出力は pooled `[N, O]`。
- 「同じ backend の eager 合成」のノード列: `Var::conv1d` → relu → add(mask) → `max(dim=2)`。

## 3. 契約（等級 1）

- 等級 1: 同じ backend の eager 合成と、pooled・dX・dW・db（と loss・更新後の params）が `to_bits` で一致する。REQ-2 の統一複合判定止まりは段 0 では採らない（RULE.txt の K1）。本書で定義する語で、他の doc に先行定義はない。

| 量 | 比べる相手 | 一致の条件 | 前提が崩れたとき |
|---|---|---|---|
| pooled | eager 合成の出力 | `to_bits` 一致 | eager へ戻す（A・A′） |
| dX | eager 合成の VJP | `to_bits` 一致 | 非有限の上流は層 B で eager と同じ VJP を再計算 |
| dW | 同上 | `to_bits` 一致 | 同上 |
| db | 同上 | `to_bits` 一致 | 同上 |

- 参照核の加算順（#5081 の進め方 3 の要約）:
  - dW: f32 の積を f64 へ上げて n 昇順に蓄積。
  - db: f64 で n 昇順。
  - dX: o 昇順の `mul_add` 連鎖（+0 始まり）の後、col2im を kw 昇順の f64 で足す。
- 同点の扱い: 0 の同点では relu のゲートが閉じて勾配 0（arg = −1）。正の同点は first-match（`extremum_first_match_vjp`〈`crates/autodiff/src/grad.rs`〉と同じ先頭の位置）。どちらも層 B へ送らない。
- `to_bits` 一致が取れないときは許容誤差を変えず、所有者に戻す。

## 4. 能力メソッド 2 つ（tensor-core に実装済み。型・precheck・参照核は `conv_pool_ref`。#5081）

`crates/tensor-core/src/backend_ops.rs` の `BackendOps` へ足す。以下の名前はすべて予定で、実装は #5081 以降。

| 名前 | 引数 | 戻り値 | 既定 | 担当 |
|---|---|---|---|---|
| `conv1d_relu_add_max_forward` | x, w, b, mask, padding | `ConvPoolForward { pooled, arg: i32（ゲートが閉じた lane は −1）, dense_bwd }` | `Err(Unsupported)` | 型・参照核 #5081／CPU #5084・#5087・#5088／Metal #5090／CUDA は `Unsupported` のまま（#5094 の合成は #5095 の測定で取り外し） |
| `conv1d_relu_add_max_backward` | x, w, arg, g, padding, need | `ConvPoolGrads` | `Err(Unsupported)` | 参照核 #5081／CPU #5084／Metal #5091・#5092 |

- `precheck` は autodiff が backend を呼ぶ前に 1 回だけ使い、backend ごとに重複して書かない。
- CUDA の能力は `Unsupported` のままにする。既存カーネルの合成（#5094）は bit 一致したが、DGX Spark で off より 13.14 ms 遅く、基準に届かなかったため取り外した（#5095。`docs/perf/train-c3-step-breakdown.md` §29.7）。

## 5. 戻しの層（A0・A・A′・B）

| 層 | いつ判定するか | 条件 | 戻り先 | カウンタ | 担当 |
|---|---|---|---|---|---|
| A0（入口） | 値を読む前の形の問い合わせ `BackendOps::supports_conv1d_relu_add_max_forward`（既定 `false`） | backend が融合できない形・padding・装置・切り替え。融合核を持たない backend（CUDA・ROCm）は常にここで戻る | A と同じ | `fwd_eager["backend_query_false"]` | #5126 |
| A（入口） | `precheck` | x・w・b が非有限、N=1、mask の値が {0, −1e9} 以外、全 pad の行、mask の形が対象外、mask が勾配を要する、stride・dilation・groups が 1 でない、`compute_dtype` が f32 でない | eager 合成のノード列をそのまま積む | `fwd_eager[reason]` | #5081・#5082（実装済み） |
| A′（backend） | 能力メソッド呼び出し | `Unsupported`・`ShapeMismatch` を返したとき | A と同じ | 同上 | #5082 |
| B（逆伝播の中） | VJP | `dense_bwd`（pooled が非有限）か、上流 g が非有限 | 融合ノードの VJP の中で conv の出力を eager と同じ関数で計算し直し、既存の VJP（max → relu → add〈恒等〉→ conv）を順に適用する。conv は `Op::Conv2d` の腕と同じ振り分け（`conv2d_vjp_dispatch`。resident を選ぶ backend でも eager と同じ経路）。実装済み（#5083） | `bwd_dense[reason]`。鍵は `dense_bwd`・`upstream_non_finite`（重なるときは `dense_bwd`） | #5083 |

- 層ではないが、疎な逆伝播の内訳: backend の backward（`bwd_sparse_backend`）→ `Unsupported` なら参照核（`bwd_sparse_ref`）。
- 同点（0・正）は層 B へ送らない（§3）。
- 既存の再利用先: `conv2d_composite_vjp`（`grad.rs`）・`conv2d_with_fallback_keep_col`・`max_vjp`。順伝播の常駐入口の前例は `conv_forward_resident.rs::conv2d_forward_resident_unchecked`（`#[doc(hidden)]`）。

## 6. Tape・create_graph との結線（実装済み。#5082）

- `is_checkpoint_eligible`（`tape.rs`）は false。
- `for_each_input` は x・w・b・mask。
- `supports_create_graph`（`tape.rs`）は false で、`create_graph.rs` の `validate_ancestors` が `Err(Backward)` を返す。
- 寄与は x・w・b の 3 つで、順は dX → dW → db。mask は勾配なし。
- 入口は自由関数 `#[doc(hidden)] pub fn __conv1d_relu_add_max`。`Var` のメソッドにはせず、facade から再エクスポートしない。eager のコードから自動で呼ぶ経路は作らない。
- 診断は `__conv_pool_fused_stats_take()`。
- 層 A0 は x・w・b・mask の値の実体化と `precheck` より前に行う。答えは順伝播の不適格判定と同じ関数で求める（CPU は `validate_shapes`、Metal は `plan_fused_forward`）。Metal で装置やパイプラインを得られないときは `true` を返し、順伝播に型付きエラーを返させる。
- 公開メソッド `Var::conv1d_relu_masked_max`（段 1。`docs/autodiff-conv1d-relu-masked-max-decision.md`）は同じ入口を通り、戻り値のノードに `no_create_graph` の印を立てて二階微分を拒否する。隠し入口 `__conv1d_relu_add_max` には立てない。
- 層 A′ のカウンタの鍵は `backend_unsupported`・`backend_shape_mismatch`。それ以外の backend エラーは `AutodiffError::Backend` で伝播し、eager へは戻さない。backend が返した pooled・arg の shape と arg の範囲は入口で検査し、契約違反は `KernelLaunchFailed`。
- `compute_dtype` 理由は autodiff から到達しない（eager の `Var::conv1d` は常に f32 のため、入口は `precheck` へ常に f32 を渡す）。この検査は tensor-core の `precheck` 単体テストが担う。
- `dense_bwd` か非有限の上流を持つ逆伝播は層 B（密な再計算）で行う。max の値は pooled でなく再計算した値を使う（eager の合成とだけ整合させるため）。
- facade の `api_surface.rs` の create_graph 拒否表（`CG_REJECT_OPS`・`CG_FACADE_REJECT_MAP`）へ `Conv1dReluAddMax` を facade 未到達として加えた。

### 6.1 順伝播の読み戻しの遅延（#5035）

続けて呼んだ融合 Op の完了待ちを 1 回にするため、順伝播を「積む」と「読み戻す」に分ける（`conv_pool_forward_defer.rs`）。

- 使う条件: `conv2d_forward_prefers_resident()` が真の装置（いまは Metal）だけ（判定は `batched_readback_enabled`）。積む前に未対応と判れば待つ版で計算する。CPU・CUDA は待つ版のまま。
- 確定の時点: どれか 1 本の値が最初に要るとき。同じテープの保留分を `download_many` 1 回でまとめて読み戻す。
  値・`arg`・`dense_bwd` は待つ版と同じ検査を通し、同時に確定する。
- 続く小さい演算: 未確定の結果だけを読む `cat`（列方向）・`dropout`・rank 2 の `matmul` と、その `matmul` に確定済みの値を足す
  `add` も、確定を待たずに積む。前段の device buffer をそのまま読み、待つ版と同じカーネルを使うので bit は変わらない。
  `matmul` の右辺が詰まった行優先でないとき（転置 view など）は、待つ版が別のカーネルを使いうるので、続けて積まない。
  - `cat` は GPU で計算しない。`dropout` が入力を 1 本ずつ読み、`cat` 自身の値は読み戻した入力からホストで作る。
    このため `dropout` を通らない `cat` → `matmul`（推論の形）は、`matmul` で一度確定させる。
  - 積めない形・未対応の backend では、入力を確定させて待つ版で計算する。
- `matmul` の逆伝播（#5035）: rank 2 の 2 本（`g Bᵀ`・`Aᵀ g`）も同じ条件のときに続けて積み、`download_many` 1 回で読み戻す
  （`grad.rs` の `matmul_vjp_one_wait`）。長さ 1 以下の次元と連続でない view は、別のカーネルになりうるのでまとめない。
  - 1 本目だけ積めて 2 本目が未対応なら、完了を待たず書き先と token を捨て、待つ版で 2 本とも計算し直す。
  - 寿命: Metal は `commandBuffer()` と `Batch::in_flight` が buffer の参照を持ち、プールへの返却も
    完了待ちの後まで遅らせる（`backend-metal-command-batching-design.md` §3.4・§8.1）。
    この経路を有効にする backend は、同じ保持を満たすこと。
  - 失敗: 捨てた 1 本の値は誰も読まないので token は見ない。Metal では続く待つ版の `synchronize` が
    未完了の全バッチを調べるため、通常はそこで `Err` になる。別スレッドが先に失敗を受け取ったときは
    報告しないが、勾配は計算し直した値なので誤らない。
  - 2 本とも積めたときは、どちらの失敗も共有の token に残り、`backward` が `Err` を返す。
  - 今の Metal では、この形（NT・TN、全次元が 2 以上）で 2 本目だけが未対応になることは無い。
- buffer の寿命: `DeviceBuffer` は `Send` でなく、`Tape: Send` は公開の契約なので、保留分はテープでなくスレッドごとの表に置く。
  ノードは札（`Arc`。`TapeNode::ticket`）だけを持つ。ノードが消えて札が切れた分は、次に表へ触れたときに捨てる。
- 失敗の範囲: まとめて読み戻した組の 1 本でも失敗したら、組の全本を失敗扱い（`recompute_failed`）にする。ホストでの計算し直しはしない。
- 失敗の返し方: 値を最初に使う演算か `backward` が `Err` を返す。`Err` を返せない `to_tensor` で直接読むと全要素 NaN になり、
  以後の演算と `backward` は `Err` になる。値を一度も読まずに捨てたノードの失敗は報告しない。
- 別のスレッドへ移したとき（#5341）: 保留分を残した `Tape` を移しても、値が壊れたり失敗が別の計算へ混ざったりはしない。
  - 移した先で保留ノードの値を読む道は無い。`Var` は `Tape` を借用するので、`Var` が残る間は移せない（コンパイルエラー）。
    移した後に `Tape::leaf` で取り直せるのは葉だけ。このため、移す前に確定させる処理もエラーを返す処理も足さない。
  - 移した先の計算は、そのスレッドの表だけを使う。同じ葉を入力に使っても、移す前の保留分とは混ざらない。
  - 読まないまま移した結果は、値も失敗も捨てる。GPU の buffer は、ノードが消えた後で元のスレッドが次に表へ触れるか終わるまで残る。

## 7. 進む・打ち切る基準

RULE.txt を正とする。正しさは K1（CPU の to_bits 不一致 1 件で打ち切り）・K2（Metal・CUDA の不一致はその能力を `Unsupported` のまま）・K3（C3 の戻り 0・発火 3 回/step）。性能の対象は CPU・C1（中間確認点）・Metal・CUDA・実データ。測定手順は PROCEDURE.txt。

## 8. 子 issue との対応

| issue | 担うこと | 実機 | 依存 |
|---|---|---|---|
| #5080 | 本書と基準の事前登録 | なし | — |
| #5081 | tensor-core: 能力メソッドと疎な逆伝播の参照核 | なし | #5080 |
| #5082 | autodiff: `Op::Conv1dReluAddMax` と eager へ戻す入口 | なし | #5081 |
| #5083 | 非有限の上流を密な VJP の再計算で eager と一致 | なし | #5082 |
| #5084 | backend-cpu: 合成版の順伝播＋並列の疎な逆伝播 | Mac（parity） | #5082 |
| #5085 | example: `--fused-pool`・`--verify-fused`・`--device cuda` | なし | #5082 |
| #5086 | Mac mini で C1 を測る | Mac | #5084・#5085 |
| #5087 | backend-cpu: im2col なしの 1 パスの順伝播 | Mac（parity） | #5084 |
| #5088 | backend-cpu: 詰め物位置を上界の検査つきで省く | Mac（parity） | #5087 |
| #5089 | Mac mini で CPU を測り判定 | Mac | #5085・#5087・#5088 |
| #5090 | backend-metal: 順伝播の 1 dispatch カーネル | Mac | #5089 が「進む」か所有者の判断 |
| #5091 | backend-metal: 疎な逆伝播 dW・db（soft-f64） | Mac | #5090 |
| #5092 | backend-metal: 疎な逆伝播 dX | Mac | #5090 |
| #5093 | Mac mini で Metal を測る | Mac | #5091・#5092 |
| #5094 | backend-cuda: 既存カーネルの合成の順伝播 | DGX | #5089 が「進む」か所有者の判断 |
| #5095 | DGX Spark で CUDA を測る | DGX | #5094 |
| #5096 | 実データで発火率と同点の割合を数える | なし | #5084 |
| #5097 | 結果のまとめと段 1 の判断材料 | なし | #5089・#5093・#5095・#5096 |

## 9. 不変条件

- facade の公開面（`crates/facade/tests/api_surface.rs`）・依存（`Cargo.toml`）・unsafe・tolerance・baseline を変えない。
- CPU の能力は unsafe 0（`par_chunks_mut`）。
- CPU の順伝播は #5087 で im2col なしの 1 パスにした（`conv_pool_fused/one_pass.rs`）。w は 1 回だけ pack し、窓は (n, t タイル, K チャンク) ごとにその場で pack して microkernel に渡し、タイル完成後に bias → relu → マスク → max・first-match をオンラインで当てる。bit 一致の根拠は、各出力が「+0.0 から始まる K 昇順の `f32::mul_add` 連鎖」で KC 分割と ISA に依らないこと。オペランドの役割は eager と同じ（A = w、B = 窓）にして NaN の伝播まで合わせた。合成版（`forward_composed`）は戻り先とテストの正解として残す。窓の詰めは ci → kw の二重ループで、全列が範囲内なら `NR` 固定長のコピー、端だけ 0 埋め＋区間コピーにする。後段は満幅のタイルなら `NR` 固定長の配列で y・z・最大・NaN の有無を 4 本ずつ 1 パスで求め（bias の有無は `const` で分ける）、端のタイルは 32 列ずつ計算する。`pad_skip_end` の x の走査は符号を落とした bit 列の整数最大（16 本の累積）で最大絶対値と非有限を同時に求める。チャンクの全 z が lane の最大値より小さい、または NaN・±0 を含まず最大値の更新が 1 回で決まる（最初の `z == cm` が first-match）ときだけ 1 要素ずつの `push` を省き、ほかは従来の `push` に落とす（bit 一致は `one_pass.rs` の単体テストと `tests/conv_pool_fused_epilogue.rs` で固定）。microkernel は x86_64 が AVX-512 → AVX2 → スカラー、aarch64 は NEON を既定とし、SME は `gemm_blis` の本番ゲートが ON・`o >= 128 && C·k >= 192`（Mac mini M4 で実測した C3 の形）・実行スレッドの `SmeKernel::try_new()` が `Some` のときだけ使う（ゲートを OFF にすると融合 Op も NEON に戻る。スレッドごとの再確認とフォールバックは `SmeKernel::run_with_ldc` が持つ）。
- CPU の順伝播は #5088 で、後ろ側の詰め物（pad）位置の t タイルを上界の検査つきで省く。n ごとに、(1) mask の各行が「`+0.0` の連続の後に `-1e9` だけ」（`to_bits` で判定）、(2) 各行の有効位置が 1 つ以上、(3) `1.01 * (|b_o| + Σ|w_o|·max|x_n|) < 5e8`（f64。x・w・b に非有限があれば不成立）、(4) `ck ≤ 65536`（丸め誤差の余裕 1.01 を保てる範囲）の全部が成り立つときだけ、有効長の最大値までを計算する。成り立てば pad の z は −5e8 以下で、有効位置で `m ≥ 0` になった lane は後ろの pad で状態が変わらず、省いても bit まで同じ。成り立たなければ同じ 1 パスの中で全位置を計算する（途中に挟まる pad・先頭の pad・-0.0・大値の入力）。
- Metal の順伝播は #5090 で 1 dispatch のカーネル（`backend-metal/src/shaders/conv_pool_fused.metal`）にした。1 threadgroup（8 simdgroup・256 スレッド）が 1 バッチの 64 出力チャネルを受け持ち（後段は 32 チャネルずつ 2 回。#5152 で 32 チャネル・128 スレッドから拡大し、C3 の step 中央値は 12.53→11.78 ms）、t を 144 ずつのタイルで回す。x は im2col せず窓として読み、K は `kidx = ci*k + j` の昇順に 16 刻み・8×8 の `simdgroup_multiply_accumulate` で積む（eager の統合 GEMM 経路と同じオペランド順）。後段は bias → relu → マスク → 全順序キーの max と first-match の arg（その t で `y > 0` でなければ −1）。適格は「eager が統合 GEMM を選ぶ形」と同じ以下（N ≥ 2・O と C·k が 8 の倍数・Apple7 以上・切り替え 2 つが ON・i32 添字）で、外れは `Unsupported` で eager へ戻る。逆伝播は次の項。実機でのコンパイルと parity（`tests/conv_pool_fused_parity.rs`）の確認結果は PR に記録する。
- Metal の疎な逆伝播 dX・dW・db は #5091・#5092 で GPU にした（`shaders/conv_pool_fused_backward.metal`。順伝播とは別ライブラリで、soft-f64 の部品は `embedding_backward_csr.metal` を前置して共有する）。dW は 1 スレッド 1 要素、db は 1 スレッド 1 チャネルで、`arg >= 0` の項だけを n 昇順に binary64 の逐次和で足し 1 回だけ f32 へ丸める（参照核と同じ結果。#5153 から、途中の和が正確な間は整数で足す `ebc_x_*` を通す。下の #5153 の項）。積 `g * x` は MSL の f32 積で、eager 側の `fma(g, x, 0)` と同じ丸めになる。Apple GPU のネイティブ演算は非正規化数を 0 に落としうるため、積や入力が非正規化数の範囲では参照核（CPU）と同時には一致できない可能性があり、等級 1 の相手である eager を正とする。実機（Apple M4）では dW・db は非正規化数の範囲でも eager と一致したが、参照核（CPU）で求めていた dX は非正規化数を残すため eager と一致しなかった（積が非正規化数になる入力だけ）。dX は #5092 で GPU にした。1 スレッド 1 要素で、`arg` からホストが作る当たり表（CSR。行 `n*t_out+tp`・o 昇順）を引き、kw 昇順に、tp ごとに f32 のネイティブ `fma(w, g, dcol)`（+0 始まり・o 昇順）で `dcol` を求め、その kw 方向の和を soft-f64 で足して 1 回だけ f32 へ丸める（当たり 0 件でも +0 を足す）。o 方向を soft-f64 にしないのは、eager の GEMM と非正規化数の扱いを揃えるため。密な GEMM は `g = 0` の項も足すが、+0 始まりの f64 和では dX の bit は変わらない（FTZ 模型を含む単体テストで確認）。積が非正規化数の範囲では eager を正とする。3 カーネルを 1 回の `dispatch_sync` に積み、往復は 1 回。実機（Apple M4）では、コンパイルと parity 10 件（dX の照合と、積が非正規化数になる入力を含む）・`--verify-fused 60` がすべて一致した（`perf/train-c3-step-breakdown.md` §29.9）。一致しなくなったら `BACKWARD_ENABLED` を `false` にして参照核へ戻し、許容誤差は足さず所有者へ戻す。
- dW・db は #5151 で、N ≤ 256（`DWT_MAX_N`）のとき出力チャネルごとに 1 threadgroup の 1 カーネル（`conv1d_relu_add_max_dwdb_tg_f32`）で求める。threadgroup は先に `arg` と `g` を n 昇順で threadgroup メモリへ読み（範囲外の `arg` は印を付けて quiet NaN にする）、barrier の後に各スレッドが dW の (ci, kw) と db を受け持つ。和の取り方（f32 の要素積・n 昇順の soft-f64 逐次和・1 回だけ f32 へ丸める）と境界検査は従来のカーネルと同じで、bit は変わらない。db は dW と同じ dispatch で求め、dW を求めないとき（db だけ・dW の出力が無い）と N > 256 は従来の dW・db カーネルを使う。上限 256 は threadgroup メモリを静的に確保するための固定値（実行時の長さ指定は unsafe が要るため使わない）。実機（Mac mini M4）の C3 で 1 step 12.79 → 12.58 ms（5 回の中央値）。
- #5153 の項（binary64 逐次和の整数経路）: 疎な逆伝播の dX・dW・db と embedding の逆伝播（`embedding_backward_csr.metal`）は、binary64 の逐次和を `ebc_x_*` で求める。和を「奇数の整数 × 2 のべき」で正確に持ち、足した後の有効桁が 53 bit 以内なら binary64 でも丸めが起きないので、整数の加算だけで済ませる。足した後の有効桁が 53 bit を超える項、または NaN・inf の項が来たら、その直前の正確な和を binary64 に直し、その項から従来の soft-f64（`ebc_f64_add`）へ移る（以後は戻らない）。シフトは値が 62 bit に収まる範囲に限り、収まらなければ soft-f64 へ移る。和が 0 のときは +0 を持つ（+0 始まりの最近接偶数丸めの和は -0 にならない）。f32 の非正規化数の項も 2^-149 の倍数として正確に持つ。ホスト側の逐語模型は `backend-metal/src/exact_sum.rs` で、host の `f64` 逐次和・`soft_f64::sequential_sum_f32_bits` と途中の和まで bit 一致することを単体テスト（乱数 20,000 列を含む）で確かめた。結果は従来と bit まで同じで、契約・許容誤差は変えない。積 `g * x`・`fma` の f32 演算が非正規化数を 0 に落としうる点は従来どおり（実機のテストは、積の経路では非正規化数を含む列を照合から外し、db と embedding では含めて照合する）。C3 の step 中央値は Mac mini（M4）の 5 回交互計測で 11.79→11.19 ms。
- 入力 `x` の連続化は入口で 1 回だけ行い、ノードの `x_packed` に持たせる（#5121）。同じ `NodeId` を入力にもつ後の融合ノードと疎な逆伝播はこれを共有する。ノードの値は不変なので中身は同じで、値・演算順・eager へ戻す条件は変わらない。`x` が連続していなければ、テープが生きている間は `x` 1 個ぶんのホストメモリを余分に使う（連続なら共有するだけで増えない）。密な逆伝播（層 B）は従来どおりノードの値を使う。
- `determinism_inventory.rs` の allowlist の件数変更は #5084 が行う（本 issue では触らない）。

## 10. 所有者に戻す論点・範囲外

- 段 1 の判断（#5097）、B4、CUDA 専用カーネル、Metal を段 1 に含めるか。
- K1 に当たったときの打ち切り。
- 実データの疎な逆伝播の割合が 90% 未満のとき。

## 11. セキュリティ観点・出典

- 入力検査: 非有限・形・mask 値の前提崩れは fail-closed で eager へ戻し、新しい unsafe を足さない。
- 判定基準は測定前に固定し、測定後に変えない（事後の基準操作の防止）。実データの中身・実機のホスト名・ユーザー名は docs に載せない。
- 出典: `docs/perf/train-c3-step-breakdown.md` §28、`docs/perf/logs/train-c3-breakdown-4701/remeasure-5063/`、イシュー #5098、`docs/autodiff-metal-vjp-gpu-fusion-decision.md`、`docs/autodiff-graph-optimization-scope-decision.md`。
