# LayerNorm 新設・RMSNorm 既存カーネル接続の設計記録（イシュー #1596）

## 0. 背景

`docs/compat-feature-gap.md` §2.7（対象 HEAD `097bff19`）が特定したギャップ:

- RMSNorm の行カーネルは CPU／CUDA／Metal に既存
  （`backend-{cpu,cuda,metal}::rmsnorm`）だが、`BackendOps::run_fused` の
  canonical プラン一致経路（`x * rsqrt(sum(x^2))`。`mean` 化・`eps`・`weight`
  なし）からしか到達できず、`BackendOps`／`Var`／`nn` に接続されていない
- LayerNorm は `onnx-interop`（`crates/onnx-interop/src/ops/layer_norm.rs`。
  推論専用・autograd 未接続・非公開）にホスト実装があるのみで、`BackendOps`・
  カーネル・VJP は存在しない

本イシューは Transformer 到達に必要な Tier 1 部品として、両者を
`BackendOps`／`Var`／`nn` へ接続する（`docs/compat-api-scope.md` §1.2）。

## 1. 最終軸限定契約

正規化軸は常に最終軸のみ（`fandhe_ai_tensor_core::row_norm_layout(shape)` が
`(rows, hidden)` を導出する。`hidden = shape[rank-1]`・`rows` は残りの先頭
次元群の要素数積）。PyTorch の多次元 `normalized_shape`（複数の末尾軸を
まとめて正規化）は対象外——利用者は `reshape` で最終軸へ畳める。

`row_norm_layout` は同種の `row_softmax_layout`（イシュー #1594）とは独立
関数とする。softmax は非最終軸を「ホストフォールバックの合図」として
`Ok(None)` で区別する契約だが、LayerNorm／RMSNorm はそもそも最終軸限定の
演算であり非最終軸という概念を持たないため `Option` を返す必要がない。

`rows` は `numel / hidden` の除算ではなく `shape[..rank-1]` の要素数積として
直接計算する（`row_softmax_layout` の `checked_div` によるゼロ除算吸収より
単純）。`rank == 0`（スカラー）は `ShapeError::RankMismatch { expected: 1,
actual: 0 }` で拒否する。

## 2. `eps` 検査

`Var::rms_norm`／`layer_norm` は forward の入口で `eps.is_finite() && eps >=
0.0` を検査し、違反時は `AutodiffError::InvalidArgument` を返す
（`Linear::new` の `in_features == 0` 拒否と同じ「構築不可能な引数を計算前に
弾く」規律）。`nn::RmsNorm::new`／`LayerNorm::new` 等のコンストラクタも同じ
検査を行い、誤った `eps` を持つ層が forward 実行まで検出されずに残ることを
防ぐ。

各バックエンドのカーネル起動前検証（`validate_rmsnorm_launch`／
`validate_layer_norm_launch`）でも同じ `eps` 検査を独立に行う（多層防御。
OWASP A03・`.claude/rules/security.md`）。

## 3. 0 サイズ契約

- `hidden == 0`: 既存 `run_rmsnorm_f32` と同じく空出力を返す
  （`rows` は `row_norm_layout` が先頭次元群の積として計算するためゼロ除算を
  経由しない）
- `rows == 0`: 空出力を返す
- rank 0: `row_norm_layout` が `ShapeError::RankMismatch` で拒否する
- **`hidden` 上限（Metal LayerNorm 限定。PR #1671 codex-review 指摘）**:
  `hidden > 2^24`（`(float)hidden` が丸め無しで表現できる上限）は
  `layer_norm.rs::validate_hidden_exact_f32` が起動前に fail-closed で
  拒否する。Metal カーネルは平均計算で `hidden` を `(float)hidden` へ
  直接変換し厳密除算するため、この上限を超えると最近接偶数丸めにより
  真の除数とのずれが `mean_lo` へ残存し出力へ伝播しうる（対応する実装
  〈整数の正確な値を保持した除算〉は行わず、この軸長を明示的に拒否
  する方針。`shaders/layer_norm.metal` 冒頭コメント参照）。CPU／CUDA
  は `f64`／`double` アキュムレータのためこの制約を持たない。

## 4. VJP（数式）

RMSNorm: `r = rstd`（行内 `rsqrt(mean(x²)+eps)`）・`x̂ = x·r`・
`dx̂ = dy·w`（`w` なしは `dy`）・
`dx = r·(dx̂ − x̂·mean(dx̂·x̂))`・`dw = Σ_rows dy·x̂`

LayerNorm: `x̂ = (x−μ)·r`（`μ` = 行内平均・`r` = 行内 `rsqrt(var+eps)`。分散は
biased ÷N）・`dx̂ = dy·w`・
`dx = r·(dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂))`・`dw = Σ_rows dy·x̂`・`db = Σ_rows dy`

forward 記録値 `out_value` だけでは（`weight` に 0 要素があると）正規化前の
`x` を逆算できないため、VJP（`crates/autodiff/src/grad.rs::rmsnorm_vjp_rows`／
`layer_norm_vjp_rows`）は `input`（と `weight` があれば `weight`）を
`materialize_fallible` で実体化し直し、行内統計（`rstd`／`mean`）を
`eval::row_rms_stats`／`row_ln_stats` で再計算する。

### 縮約精度契約

- 行内 `mean(dx̂·x̂)`（RMSNorm）・`mean(dx̂)`／`mean(dx̂·x̂)`（LayerNorm）の
  要素積は `softmax_vjp_along`（イシュー #1594 の先例）と同じ overflow 回避
  方針を踏襲する: 要素積を `f32` で確定してから `f64` へ昇格して蓄積し、
  `rstd` との最終乗算・`dy` からの減算は `f64` のまま保持して 1 回だけ
  `f32` へ downcast する
- `dw`／`db` の行方向（`rows` 軸）蓄積は `.claude/rules/coding-rust.md`
  「勾配の長軸縮約の要素積は `f32` で確定してから `f64` へ昇格して蓄積する」
  契約に厳密に従う（コメントが挙げる代表例そのもの）

数値微分テスト（`crates/autodiff/src/grad.rs::tests::rmsnorm_grad_matches_numeric_*`／
`layer_norm_grad_matches_numeric_*`）は中央差分（`H = 1e-3`）で `dx`／`dw`／`db`
を独立に検証する。

## 5. バックエンド別実装形

### CPU（`crates/backend-cpu/src/layer_norm.rs`）

`rmsnorm.rs::rmsnorm_row_scalar` と同じ縮約方式（平均・分散とも要素を `f64`
へ昇格してから計算し、`rstd` へ代入する 1 回だけ `f32` へ downcast）を
スカラー経路のみで実装する。NEON ベクトル化（`rmsnorm.rs` の `float64x2_t`
二乗和 SIMD 化と同型の最適化）は本イシューのスコープ外とし、後続の性能課題
として記録する（§9「対象外事項」参照）。`rayon` 行方向並列は既存 RMSNorm と
同じ `PARALLEL_THRESHOLD` 閾値を再利用する。

**縮約順序の是正（PR #1671 codex-review P1 指摘）**: 当初実装は上記の
「先頭から末尾まで 1 個ずつ逐次加算」だったが、これは CUDA／Metal の
warp／simdgroup butterfly 縮約（後述）とは加算順序が異なる。相殺を
含む入力（例 `x=[1e30, 1, -1e30, 0]`）ではこの順序差により結果が
乖離しうる（逐次和は `mean=0`、butterfly 縮約は数学的に正しい
`mean=0.25` を返し、最終出力が REQ-2 統一複合判定を超えて食い違う）。
そこで CPU 参照実装（`backend-cpu::layer_norm::warp_reduce_f64`）・
autodiff ホスト参照実装（`autodiff::eval::row_ln_stats` の
`warp_reduce_f64` ミラー。`grad::vjp` の逆伝播統計再計算も同関数を
再利用するため自動的に追従する）を、GPU 側の縮約順序（32 レーンの
ストライドアクセス + offset 16→8→4→2→1 の butterfly）へ合わせる形で
是正した（逆〈GPU をホストの逐次和へ合わせる〉は GPU 側の縮約を
直列化する必要があり性能面で著しく不利なため採用しない）。CUDA／Metal
カーネル自体はこの是正で変更していない（後述の各節がすでに butterfly
縮約を実装済みだったため）。

### CUDA（`crates/backend-cuda/src/kernels_layer_norm.rs`・`layer_norm.rs`）

既存 `kernels_rmsnorm.rs` の persistent block・SMEM 常駐・`float4`
ベクトル化・occupancy 予算に基づく grid 導出はいずれも採用しない。**1 CTA =
1 warp（32 レーン）が 1 行を担当し、`grid_dim = rows`（persistent block では
ない単純な 1 対 1 マッピング）**、device メモリを 2 回読む「二パス」構成
（平均 → 分散 → 書き出しの 3 段走査。`__shared__` メモリを一切使わない）と
する。理由:

- LayerNorm は平均・分散という 2 回の縮約を要し、RMSNorm の「1 縮約 + SMEM
  常駐再利用」ほど単純な 1 パス化ができない
- 受け入れ条件は「既存カーネルの接続パターンに倣った正しい新設」であり、
  persistent grid・occupancy 予算に基づくブロック数最適化は後続の性能課題
  とする

平均・分散とも `double` アキュムレータで蓄積する（CUDA は `double` 型を
ネイティブに持つため `__shfl_xor_sync` が直接対応する 5 段 warp butterfly
reduction で縮約する。`kernels_rmsnorm.rs` と同じ手法）。分散は「二パス」
（`Σ(x−μ)²/N`。`E[x²]−μ²` は使わない）。

`w`／`b` が `None` の場合のダミーバッファは `hidden` 要素のゼロ初期化
バッファを渡す（実装は `crates/backend-cuda/src/layer_norm.rs` の
`alloc_zeros::<f32>(hidden)`。`has_weight`／`has_bias == 0` により論理的には
デリファレンスされない契約だが、`hidden` 要素すべてに対する
`(has_weight != 0) ? w[i] : 1.0f` という warp 一様の三項式を nvcc が
predicated load（`i` の全域で `w[i]` の読み出し自体は無条件発行し、
書き込みのみ述語化する）へコンパイルしうるため、1 要素のダミーでは
`hidden > 1` のとき境界外読み出しになりうる〈Cursor Bugbot 指摘〉。
Metal 側 `layer_norm.rs`〈`MetalBuffer::alloc_zeroed_pooled(ctx, hidden)`。
後述〉と同じ `hidden` 要素契約へ揃えてある。既存 `rmsnorm.rs::
run_rmsnorm_f32_inner` の 1 要素ダミーはこの指摘の対象外〈スコープ外〉
として別途記録されている）。

### Metal（`crates/backend-metal/src/shaders/layer_norm.metal`・`layer_norm.rs`）

1 threadgroup = 1 simdgroup（32 スレッド）固定・persistent threadgroup 方式
（`for (row = tg_id; row < rows; row += grid_size)`。`grid_size` はホスト側
`row_kernel::derive_persistent_grid` が導出する既存の単一の真実源を再利用
する）・reduction は 5 段 butterfly（`simd_shuffle_xor` 幅 16/8/4/2/1）と、
`rmsnorm.metal` の構造イディオムを踏襲する。

MSL は `double` 型を持たないため、`mean`／`var`／`rstd` は「**64bit 整数
（`ulong`／`long`）による IEEE 754 binary64 のソフトウェアエミュレーション
（soft-f64）**」で計算する（`gemm.metal::bias_f64_*`〈イシュー #1566・
PR #1659〉と同じ手法を本ファイル独自に拡張。`ln_` 接頭辞を付けた独立関数
群として `layer_norm.metal` 内に実装する。Metal ソースは
`newLibraryWithSource` で個別ファイル単位にコンパイルされ翻訳単位を
共有できないため、`rmsnorm.metal` とは独立した複製になる）。

**当初は `rmsnorm.metal` と同じ Neumaier 改良版 Kahan 補償和 + scale/ssq
方式（LAPACK SLASSQ 系の overflow-safe な二乗和アルゴリズム）を「`f64`
アキュムレータ相当」の実装形として採用し、平均側は「行内 2 の冪
スケーリング（`row_scale`）+ 2 段補償和 + doubled-float」という設計を
経たが、いずれも次の 2 系統の反例で数値契約を満たせないことが codex-review
指摘（PR #1671）で判明し、最終的に本節冒頭の soft-f64 方式へ全面再設計した
（経緯の詳細・反例の具体的な入力値は `layer_norm.metal` 冒頭コメントを
正本とする）**:

1. **行スケール除算での微小値消失**: 同じ行に「巨大な値」と「小さいが
   非ゼロな寄与を持つ値」が混在する場合、小さい要素の比 `x_i/row_scale`
   が `f32` の正規化下限を割り込む subnormal になり、Apple GPU 実機の
   flush-to-zero（FTZ）で消える
2. **正規化係数の丸め誤差が affine の相殺で増幅される**: scale/ssq 状態を
   単一 `f32` へ丸めてから `sqrt`／逆数を取る 1 行があり、`weight` が
   極端に大きく `bias` がほぼ相殺する行でこの 1 ULP 未満の差が
   `weight` 倍に増幅され CPU（`f64` で保持）との差が数値契約を超えた

両方とも根本原因は「`f32` の限られた指数範囲・仮数精度に収まるよう値を
リスケールする」という当初のアプローチ自体にあり、soft-f64 化（`f64` は
`f32` の全域を正規化数として表現できる指数範囲を持つためリスケール自体が
不要になる）で構造的に解消した。

**平均・分散を「正しく丸めた除算」で求める理由（PR #1671 codex-review・
Cursor Bugbot 指摘・イシュー #1596 の追加是正）**: soft-f64 化した直後は
`mean`／`var` を `sum * ln_f64_recip_newton(hidden)`（Newton-Raphson 法に
よる近似逆数との積）で求めていたが、これは一様行（例
`x=[1e30f32;49]`。`weight`／`bias` なし）のような「割り切れる」ケースで
Newton 近似特有の 1 ULP 誤差が悪化し、本来 0 になるべき偏差
`x - mean` が約 `-1.407e14` という巨大な非ゼロ値になる反例が実測で
判明した。`mul_f64_bits` と対になる**正しく丸めた除算**
（`ln_f64_div`／ホスト側逐語モデル `soft_f64::div_f64_bits`。仮数を
`[2^52,2^53)` へ正規化し `numerator = ma << 55` を筆算除算〈2 進
shift-subtract〉で `mb` 除算してから 1 回だけ最近接偶数丸めする）へ
置き換えることで、この反例は解消する（`div_f64_bits` はホスト側の
ランダム・境界値・全指数組合せ網羅テストでネイティブ `f64` 除算と
bit 完全一致することを検証済み）。

平均・分散とも `mean = ln_f64_div(lane_sum, hidden_f64)`／
`var = ln_f64_div(lane_sq, hidden_f64)` として確定し、偏差計算まで
`f32` 単一値へ丸めない。`rstd = ln_f64_rsqrt_newton(var + eps)`
（Newton-Raphson 法。除算命令を使わず `mul`／`add` のみで構成し 4 回の
反復で `f64` の 52bit 精度へ収束）は引き続き近似で構わない（`rsqrt` は
「割り切れる」という特別な反例パターンを持たないため）。詳細な数式は
`layer_norm.metal` 冒頭コメントを正本とする。

**affine（`x̂·w+b`）を round-to-odd で計算する理由（PR #1671
codex-review 2 回目の P1 指摘・イシュー #1596 の追加是正）**: affine は
CPU 参照実装（`f32::mul_add`）・CUDA（nvcc 既定 FMA contraction）と同じ
「`f32` の `xhat`・`weight`・`bias` に対する単一丸めの FMA」でなければ
ならない（`.claude/rules/coding-rust.md` の FMA 契約統一）。この契約を
満たす経路には 2 つの罠がある: (1) 平坦な `float` の `fma()` は GPU
実機が入力側の subnormal を flush-to-zero しうるため使えない（1 回目の
codex-review 指摘で発覚済み）、(2) 罠 1 対策として `xhat`・`weight`・
`bias` を soft-f64 へ widen し `mul`＋`add`（最近接偶数丸め）してから
`f32` へ narrow する素朴な二段階丸めは、積と加数の指数が大きく乖離する
入力（`xhat=31/16`・`weight=f32::from_bits(0x7f042108)`・`bias=-1`）で
単一丸めの FMA と食い違う（`f64` への丸めが `f32` の桁決定に必要な
情報を握り潰し、続く narrow がハードウェア FMA〈本例では有限の
`f32::MAX`〉と異なる値〈`+inf`〉を返す「二重丸め」が発生する）。

対策として、和の丸めを通常の最近接偶数丸め（`ln_f64_add`）から
**round-to-odd 丸め加算**（`ln_f64_add_ro`。`crates/backend-metal/src/
soft_f64.rs::add_f64_bits_round_to_odd` が逐語モデル）へ差し替えた。
Boldo–Melquiond（2008）の round-to-odd 二重丸め定理（中間精度 `p2` が
目的精度 `p1` に対し `p2 >= p1+2` を満たせば `RN_p1(RO_p2(x)) ==
RN_p1(x)`。ここでは `p2=53`〈`f64`〉・`p1=24`〈`f32`〉で `53 >= 26` を
満たす）により、「`ln_f64_mul`（積・仮数 48bit 以内に収まるため丸め
無しで厳密）→ `ln_f64_add_ro`（round-to-odd）→ `ln_f64_narrow`（最近接
偶数丸め）」という 2 段階丸めは、厳密値 `xhat*w+b` を `f32` へ直接単一
丸めした結果と一致する。`crates/backend-metal/src/soft_f64.rs::
fma_f32_bits` がホスト側逐語モデルで、上記反例を含むランダム 200 万組・
`f32::mul_add` との bit 完全一致をユニットテストで検証する。実機
（Apple M4 Max）テストは `crates/backend-metal/tests/
layer_norm_parity.rs::layer_norm_affine_overflow_boundary_matches_
hardware_fma_not_double_rounding` を参照（上記反例を含む行で Metal 出力
が `f32::MAX` と bit 完全一致し、CPU 参照実装とも bit 完全一致すること
を確認済み）。

`rmsnorm.metal` と異なり常に「3 パス」（device メモリ再読・threadgroup
memory 不使用。平均 → 分散 → 書き出し。行スケール導出〈`maxabs`〉の
パスは soft-f64 化により不要になったため持たない）とし、
`rmsnorm_f32_onepass` に相当する threadgroup memory キャッシュ経路も
持たない。ベクトル化ロード（`float4`）も本イシューでは適用しない。

`w`／`b` が `None` の場合のダミーバッファは `hidden` 要素のゼロ初期化
バッファを渡す（CUDA と異なり、Metal コンパイラが `(has_weight != 0) ?
w[idx] : 1.0f` を select（両辺を無条件に評価してから選択する命令）へ
最適化しうるため、1 要素ダミーでは `hidden > 1` のとき範囲外読み出しに
なりうる。既存 `rmsnorm.rs` の同型コメント参照）。

## 6. `BackendOps` 契約

`fandhe_ai_tensor_core::BackendOps::rmsnorm`／`layer_norm` は非破壊拡張
（デフォルトメソッド追加。`mse_loss` と同じパターン）で、既定は
`BackendError::Unsupported` を返す fail-safe とする。`Var::rms_norm`／
`layer_norm` は `Unsupported` のときのみホスト参照実装
（`eval::rmsnorm_rows`／`layer_norm_rows`）へフォールバックし、それ以外の
エラーは伝播する（判定迂回経路を作らない。`.claude/rules/security.md`
A08）。

`rmsnorm` は既存の `run_fused`（canonical 融合プラン一致経路）とは**別の
独立エントリ**として追加した（`run_fused` 自体は変更しない）。`layer_norm`
は `run_fused` に一致経路を追加しない——LayerNorm は本エントリ経由でのみ
到達する。

戻り値の shape 契約（入力 `x` と恒等）は `Var::rms_norm`／`layer_norm`・
`Module::forward_host` の両方が明示検証する（実装バグの黙認防止。
`.claude/rules/security.md` A08。ソフトマックス系の先例と同じ規律）。

## 7. facade 到達経路

`crates/facade/src/` へ新規 `pub use`／`pub fn` は追加していない。
`docs/compat-api-scope.md` §1.2 に「LayerNorm／RMSNorm／BatchNorm」が
Tier 1 として列挙済みのため §5 の範囲拡張手続きは不要（同節）。利用者は
既存の `Var` 再エクスポート経由で `x.rms_norm(weight, eps)`／
`x.layer_norm(weight, bias, eps)` を直接呼べる（イシュー #1594 softmax と
同型の方針）。`nn::RmsNorm`／`LayerNorm` を `Sequential` の層として追加する
`Sequential::add_rms_norm`／`add_layer_norm` は #1618（Keras 風 Sequential
の層追加）のスコープとし本イシューでは対象外。

## 8. 実機実測状況

- **Metal（Apple M4 Max）**: 実装完了・実機実測済み。
  `cargo test -p fandhe-ai-backend-metal --release --test layer_norm_parity
  -- --ignored --nocapture` の全 6 テスト・`rmsnorm_parity.rs` 追加分
  （`backend_ops_rmsnorm_*`）2 テスト・facade
  `norm_backend_parity.rs::metal_{rms_norm,layer_norm}_forward_matches_cpu`
  2 テストがいずれも green（形状網羅・極端な大きさ／`eps`・NaN 伝播・
  `BackendOps` 経由の bit 一致／CPU 直接突合を含む）
- **CUDA（DGX Spark GB10 等）**: 実装完了・**未実測**（本エージェント実行
  環境に CUDA 実機への到達手段がないため）。環境適応スモークテスト
  （`layer_norm_parity_smoke_env_adaptive`・
  `backend_ops_layer_norm_smoke_env_adaptive`）はこのマシン（CUDA 非搭載）
  で `DriverUnavailable` 分岐が green であることのみ確認済み。実機必須の
  `#[ignore]` テスト（形状網羅・極端な大きさ・CPU 直接突合・
  `BackendOps` 横断突合）は記入欄を残す

## 9. 対象外事項

- **GPU backward カーネルの結線**: 当初（本節初版）は CUDA にしか backward
  カーネルが存在せず（`CudaRmsNorm::run_rmsnorm_f32_train`〈rstd 保存〉＋
  `run_rmsnorm_bwd_f32`。CPU／Metal は forward のみ）VJP は autodiff ホスト
  側（`grad.rs`）で 3 バックエンド共通にフォールバック実装するのみ
  だったが、**イシュー #1950（CUDA・`crate::norm_backward::
  CudaNormBackward`。§10 参照。既存の学習ループ専用 API
  〈`CudaRmsNorm::run_rmsnorm_f32_train`〈rstd 保存〉＋
  `run_rmsnorm_bwd_f32`。#596／#597〉は無変更のまま残し、
  `BackendOps::rmsnorm_backward`／`layer_norm_backward`〈autodiff の
  `grad::vjp` から一般的に呼ばれる新設エントリ〉専用に独立した
  recompute-in-backward カーネルを新設する設計とした）／#1953（Metal・
  `crate::norm_backward::MetalNormBackward`。いずれも `Op::RmsNorm`／
  `Op::LayerNorm` の forward カーネル・tape 記録を一切変更しない
  recompute-in-backward 方式）で `BackendOps::rmsnorm_backward`／
  `layer_norm_backward`（`docs/autodiff-nograd-leaf-dinput-skip-decision.
  md` 等とは独立の新設 trait メソッド。`crates/tensor-core/src/
  backend_ops.rs`）の CUDA／Metal 実装が完了し本節は解消済み**。dx／
  dw／db いずれも CPU ホスト参照実装（`grad::rmsnorm_vjp_rows`／
  `layer_norm_vjp_rows`）と REQ-2 統一複合判定で一致させる契約（bit
  完全一致は主張しない。行内統計の縮約順序が GPU の並列 reduction で
  あり CPU の逐次走査と異なるため。forward の `xhat` が REQ-2 契約な
  のと同じ理由。§5 参照）。**2026-09-18 M4 Max 実測済み**（#1953）: `crates/backend-metal/tests/norm_backward_parity.rs` 3/3 pass・facade `crates/facade/tests/norm_backend_parity.rs::metal_{rms_norm, layer_norm}_backward_matches_cpu` 各 1/1 pass（REQ-2 統一複合判定で合格）
- **多次元 `normalized_shape`**: 最終軸限定（§1）
- **`Sequential::add_rms_norm`／`add_layer_norm`**: #1618 のスコープ

## 10. 実装記録（#1950。CUDA backward）

- forward（`Op::RmsNorm`／`Op::LayerNorm` の tape 記録・forward カーネル・
  `rstd`／`mean` の非保存契約）は無変更のまま維持（`git diff` で
  `kernels_rmsnorm.rs`／`rmsnorm.rs`／`kernels_layer_norm.rs`／
  `layer_norm.rs` に差分がないことで担保）。
- `fandhe_ai_tensor_core::BackendOps` へ非破壊拡張の default メソッド
  `rmsnorm_backward`／`layer_norm_backward`（既定 `Unsupported`）を追加。
  `fandhe_ai_autodiff::grad::vjp` の `Op::RmsNorm`／`Op::LayerNorm` 分岐は
  これらを優先し、`Unsupported` のときのみ既存のホスト参照実装
  （`rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）へフォールバックする
  （`Op::MseLoss` 分岐と同型のフォールバック規律。それ以外のエラーは伝播
  しバックエンド戻り値の shape も検証する）。CPU・Metal はこの default を
  オーバーライドしないため引き続きホスト VJP（`rmsnorm_vjp_rows`／
  `layer_norm_vjp_rows`）へフォールバックする経路自体は維持される。
  **ただし「既存の挙動が bit 完全一致で不変」ではない**: 本 PR（#1995
  codex-review P1 是正）は host／CUDA 間の縮約順序不一致を解消するため
  `rmsnorm_vjp_rows`／`layer_norm_vjp_rows` 自体の `dot`／`sum_dxhat`
  （符号付き項の行内総和）を先頭からの単純逐次和から GPU の butterfly
  縮約順序（`eval::warp_reduce_f64`）へ変更しており、この変更はオーバー
  ライドしない CPU・Metal 経路にもそのまま適用される。相殺入力
  （`dy = [1e20, 1.0, -1e20, 0.0, ...]`）では従来 `dx[1] == 1.0` だった
  結果が是正後は `dx[1] == 0.96875` になる（§10 の回帰テスト参照）ため、
  CPU・Metal の数値結果は本 PR により変わりうる。
- CUDA 実装は新設ファイル `crates/backend-cuda/src/{kernels_norm_backward,
  norm_backward}.rs`（`CudaNormBackward`）＋`context_cache::
  cached_norm_backward`＋`ops.rs::CudaBackendOps` オーバーライド 2 件。
  dx カーネル（1 CTA = 1 warp = 1 行。`double` アキュムレータ・
  `__shfl_xor_sync` butterfly reduction で行内統計を再計算）と dw／db
  カーネル（列方向 grid-stride・行を `r=0..rows` の順に逐次走査し
  `float` で確定した積を `double` へ昇格して蓄積。
  `.claude/rules/coding-rust.md` の長軸縮約契約）の 2 段構成。

  **行内の符号付き項の縮約（PR #1995 codex-review P1 是正）**: dx カーネル
  内の `dot`（RMSNorm）・`sum_dxhat`／`dot`（LayerNorm）は符号付き項の
  行内総和であり相殺を起こしうる。当初実装はホスト参照実装
  （`rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）側がこれらを単純な先頭
  からの逐次和で計算していたため、極端な相殺入力（例:
  `dy = [1e20, 1.0, -1e20, 0.0, ...]`）では CUDA 側の butterfly 縮約
  （32 レーンストライド分担 + offset 16→1）と host 側の逐次和とで
  ペアリング順序が異なり、`dx` が REQ-2 統一複合判定（相対誤差 1e-3
  未満 または 絶対誤差 1e-5 未満）を外れる場合があった。§9「縮約順序
  の是正（PR #1671 codex-review P1 指摘）」が forward の `mean`／`var`
  （`row_ln_stats`）に適用した「ホスト側を GPU の butterfly 縮約順序
  （`eval::warp_reduce_f64`）へ合わせる」方針を本 backward VJP の
  `dot`／`sum_dxhat` へも横展開し是正した（`crates/autodiff/src/
  eval.rs::warp_reduce_f64` を `pub(crate)` 化し `grad.rs` から再利用。
  CUDA カーネル自体は無変更）。是正後は `dot`／`sum_dxhat` について
  host と CUDA が同一の縮約順序を計算するため、相殺入力を含む単体
  テスト（`crates/autodiff/src/grad.rs::tests::
  rmsnorm_grad_dot_reduction_matches_gpu_butterfly_order_on_cancelling_input`／
  `layer_norm_grad_sum_dxhat_reduction_matches_gpu_butterfly_order_on_cancelling_input`。
  Linux 実行可能）で厳密な期待値と bit 一致することを確認済み。
  ただし RMSNorm の二乗和（`rstd` 導出。`row_rms_stats` と CUDA の
  `acc`）は符号なし項のみで相殺が生じないため引き続き対象外（単純
  逐次和のまま）であり、これに起因する `rstd` の丸め誤差が `dx` へ
  伝播するため、dx は全体として bit 一致を主張せず REQ-2 統一複合判定
  で判定する（LayerNorm の `mean`／`var` は §9 の是正により forward
  時点で butterfly 縮約済みのため対象外）。
- 正しさ検証: `crates/tensor-core/src/backend_ops.rs`
  （`norm_backward_default_is_unsupported`）・`crates/autodiff/src/
  grad.rs`（`NormBackwardMockOps` によるモックテスト 8 件。優先呼び出し・
  フォールバック・shape 不正拒否・エラー伝播の 4 分岐 ×2 演算）・
  `crates/backend-cuda/src/{kernels_norm_backward,norm_backward}.rs`
  （静的検査・`validate_norm_backward_launch` 単体テスト）・
  `crates/backend-cuda/tests/norm_backward_parity.rs`（環境適応スモーク・
  実機必須の形状網羅〈`#[ignore]`〉）・`crates/facade/tests/
  norm_backend_parity.rs`（CUDA backward の facade 横断 `#[ignore]`
  テスト 2 件）。facade 新規公開面なし。
- **GB10 実機実測は未実施のまま `docs/perf/logs/cuda-norm-backward-1950/`
  へ申し送り**（本エージェント実行環境に CUDA 実機への到達手段がない
  ため。環境適応スモーク・Linux 実行可能な単体テストはすべて green）。
  → **2026-09-18 DGX Spark GB10 で実測済み**（転送元 `536c56a8`。
  `norm_backward_parity` 5/5 pass〈形状網羅・0 要素契約・数値安定性／決定性・
  相殺入力の縮約順序回帰検出〉・facade `norm_backend_parity` `cuda_` 4/4 pass・
  非後退確認〈`rmsnorm_backward_parity` 2・`rmsnorm_parity` 3・`layer_norm_parity` 4〉
  9/9 pass。事前登録規則 1〜3 充足・tolerance／baseline 不変。
  `docs/perf/logs/cuda-norm-backward-1950/README.md`「記入欄」。同日の全 `#[ignore]`
  群〈330 pass／12 FAIL。本イシュー対象外の FAIL は是正せず記録のみ〉は
  `docs/perf/logs/cuda-realdevice-phase4-2026-09-18/README.md`）。
- **CPU NEON ベクトル化**（LayerNorm）: `rmsnorm_row_neon` と同型の
  `float64x2_t` 二乗和・分散計算の SIMD 化は後続の性能課題
- **CUDA persistent grid・occupancy 予算に基づく grid 最適化**: §5「CUDA」
  節参照。単純な `grid_dim = rows` マッピングのみを実装
- **CUDA 実機実測**: §8 参照

## 11. GroupNorm／InstanceNorm 実装記録（#2066）

イシュー #2066（親 #2058）で `nn::GroupNorm`／`nn::InstanceNorm`
（`crates/autodiff/src/nn/normalization.rs`）を実装した。

- **軸削減公式**: 入力 `x: [N, C, *S]`（チャネル軸は dim 1。
  `batch_norm_layout` と同じレイアウト契約）を
  `[N*groups, (C/groups)*|S|]` へ reshape し、既存の最終軸限定
  `Var::layer_norm(None, None, eps)`（本 doc §1〜§10）をそのまま適用
  してから元の shape へ戻す。`c = g*cg + j`（`cg = C/groups`）とすると
  `index(n,c,s) = (n*groups+g)*hidden + (j*spatial_numel+s)` が
  `C = groups*cg` の代入のみで恒等的に成立するため、転置を一切伴わない
  純粋な relabel として実装できる（`Var::einsum` と同型の「既存演算の
  合成のみ・新規 `Op`／`BackendOps` を追加しない」方針）。`InstanceNorm`
  は `groups = C` とした `GroupNorm` に等しい（PyTorch の既知の等価
  関係）。
- **affine 非対応（本イシューのスコープ判断）**: PyTorch の
  `nn.GroupNorm`（既定 `affine=True`）／`nn.InstanceNorm1d/2d`（既定
  `affine=False`）と異なり、本実装はいずれも学習可能な per-channel
  `weight`／`bias` を持たない。理由は、affine を持たせると
  per-channel パラメータへの勾配縮約が `[N,C,*S]` → `[1,C,1,...]` への
  broadcast reduce になり、これは rank-2 `[m,n]→[n]/[1,n]` 限定の
  `f64` 縮約経路（`grad::reduce_bias_grad`）に乗らず、汎用
  `reduce_to_shape`（純 `f32` 逐次和）にしか乗らないため。
  `.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64` 相当」
  契約への抵触を避けるため、affine 対応は別イシューのスコープとして
  見送った。
- **facade 公開**: `Module` trait への統合（`as_group_norm`／
  `as_instance_norm`）は行った。facade 公開面（`compat::Sequential::
  add_group_norm`／`add_instance_norm`）は #2066 時点では未取得の承認が
  必要だったが、ルート #2499 の 2026-10-04 一括承認に基づき #2525 で
  公開済み（§11.x 参照）。
- **正しさ検証**: `crates/autodiff/src/nn/normalization.rs` の単体
  テスト 19 件（構築時検査・shape 検査・手計算値突合・`groups=1` の
  `layer_norm` との bit 一致・`groups=channels` の `InstanceNorm` との
  bit 一致・0 要素契約・中央差分による `dx` 検証・`Module::forward`／
  `forward_host` の一致）・`crates/facade/tests/
  group_instance_norm_backend_parity.rs`（CPU 上の `CpuBackendOps` vs
  `NaiveOps` の REQ-2 統一複合判定）。
- **CUDA／Metal 実機 parity は未実測のまま
  `docs/perf/logs/group-instance-norm-2066/` へ申し送り**（本エージェント
  実行環境に CUDA／Metal 実機への到達手段がないため。専用カーネルは
  追加していないため既存 `layer_norm` カーネルの正しさに全面的に依存
  する構造上、リグレッションのリスクは低いと考えられるが実測は未実施）。

### 11.x #2525 実装記録（facade 公開）

イシュー #2525（親 #2520・ルート #2499 の 2026-10-04 一括承認）で
`compat::Sequential` に次の `pub fn` 2 件だけを追加した（追加 API のみ。
`fandhe-ai =0.10.0` の公開 API は非破壊）。

- `add_group_norm(mut self, groups: usize, eps: f32) -> Result<Self, AutodiffError>`
  （`GroupNorm::new(groups, eps)` への 1:1 委譲）
- `add_instance_norm(mut self, eps: f32) -> Result<Self, AutodiffError>`
  （`InstanceNorm::new(eps)` への 1:1 委譲）

- **シグネチャの導出**: 本文書・`docs/compat-api-scope.md` は公開名のみを単一案として
  挙げ、競合する代替案も具体シグネチャも記録していない。#2523（`add_conv_transpose2d`）と
  同じ記述粒度であり、内部コンストラクタから機械的に導出した（停止条件には当たらないと判断）。
- **入れないもの**: `num_channels` 引数（内部層が保持しない）・affine（上記「affine 非対応」
  のとおり別イシュー）・既定 eps の別名メソッド・`GroupNorm`／`InstanceNorm` 型や既定 eps 定数の
  facade 再エクスポート。
- **検査の分担**: `groups == 0`・非有限／負の `eps` は構築時に `InvalidArgument`。
  `C % groups != 0`（`InvalidArgument`）・rank 不足（`Shape`）は forward 時の遅延検査。
- **学習経路**: 2 層とも `named_parameters()` が空の無状態層のため、`bind`／
  `trainable_parameters`／`apply_parameters`／`trainable_vars`／`trainable_grads` の既存走査を
  そのまま通過する（コード分岐の追加なし）。AMP では低精度版を持たず f32 で forward する。
- **常駐経路は fail-closed**: `contains_resident_unsupported_layer` に `as_group_norm`／
  `as_instance_norm` を追加し、`init_device_param_store`／`forward_resident`／`predict_resident` を
  `BackendError::Unsupported` で拒否する。理由は、常駐テンソル上で `contiguous → reshape →
  layer_norm` を通す経路の GPU 実測がないこと、および拒否は後から外せる追加的変更だが許可した
  ものを後で拒否すると破壊的変更になること。将来の解除は別イシュー。
- **保存**: manifest kind `group_norm`（`groups`・`eps`）・`instance_norm`（`eps`）を追加
  （パラメータ・buffer なし。`format_version` 不変。kind allowlist は 37 種）。非信頼 manifest は
  `Params` の厳密キー allowlist と、再構築時のコンストラクタ検査で拒否する。
- **ONNX export**: 対象外。`OnnxModel::from_sequential` は `UnsupportedLayer`（テストで固定）。
- **ガード**: 保留ガード・否定テストは存在しなかったため反転対象なし。`crates/facade/tests/
  api_surface.rs` に承認形だけを許す正ガード 4 件
  （`compat_sequential_group_instance_norm_add_methods_have_approved_signatures` とその
  `_detects_offense`、`compat_sequential_exposes_group_instance_norm_add_methods_issue_2525` と
  その `_counts_declarations`）を新設した。
- **検証**: `crates/facade/tests/compat_sequential_group_instance_norm.rs`（CPU。手組み
  `reshape → layer_norm → reshape` との bit 一致・学習・常駐拒否・保存往復と改竄拒否・ONNX 拒否）。
- **実機 parity は未実測**: `compat_sequential_group_instance_norm_backend_parity.rs`
  （`#[ignore]`）を整備し、`docs/perf/logs/compat-sequential-group-instance-norm-2525/README.md`
  へ GB10／M4 Max 向けに申し送る。

**LocalResponseNorm・weight_norm・spectral_norm はイシュー #2646 で内部実装済み**
（`docs/autodiff-lrn-weight-reparam-decision.md`。共有ホストカーネル＋専用 `Op`・内部クレート限定・facade 公開は承認待ち
〈承認依頼 #2677〉。層化・parametrization 結線は #2679）。

## 12. 常駐学習チェーンからの利用（#4387）

- **核の移設**: `eval::row_ln_stats`・`eval::warp_reduce_f64`・`grad::layer_norm_vjp_rows`（本記録 §4・縮約精度契約の対象）の本体を、逐語のまま `tensor-core::row_norm_ref` へ移した。`autodiff` 側は `pub(crate) use` で従来の名前を残し、呼び出し元（`grad.rs`・`eval.rs`・`create_graph_norm.rs`）とテストは変えていない。数値は不変（既存の LayerNorm・butterfly 順のテストが通ることで確認）。
- **目的**: 常駐学習チェーンの CPU 部品（`BackendOps::layer_norm_forward_device_*`・`layer_norm_backward_device_*`。`backend-cpu::ops_train_chain_parts`）が、Tape の LayerNorm 逆伝播と**同じ核**を呼べるようにするため（`backend-cpu` は `autodiff` に依存できない）。`CpuBackendOps` は `layer_norm_backward` を上書きせず Tape はこの核へフォールバックするので、核の共有で dx・dγ・dβ の bit 一致を構造的に保つ。
- **範囲**: CPU だけ。CUDA・Metal の常駐部品（デバイス入出力で既存カーネルを起動する経路）は新しい `unsafe` を伴うため未実装・未実測（`docs/compat-gpu-fit-entry-decision.md` §14・§17 の #4387）。
