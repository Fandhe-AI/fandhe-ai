---
paths:
    - "crates/**/*.rs"
---

# Rust コーディング規約

## 基盤方針（REQ-1 v2、変更禁止）

- **完全自作コア**（テンソル・autodiff・演算グラフ／カーネル融合機構・計算カーネル・バックエンド抽象層）とする。Burn 等の既存 ML フレームワークへの統合は行わない
- 依存は許容依存 12 区分のみ（本体 workspace の直接依存は第 1〜8・第 10〜12 区分の 11 区分、第 9 区分はベンチ比較対象の独立ハーネス限定。詳細は [deps-policy.md](./deps-policy.md)）。禁止リスト（`burn` 系一式・`cubecl`・`candle`・`tch`・`ndarray`）は CI で機械検査する（TASK-1.2）
- 互換 API 層（`compat::array`／`compat::Sequential` 相当）は自作コアの上の薄いラッパーに徹する（REQ-9）

## バックエンド構成（REQ-2）

- バックエンド切替は **feature フラグなしの cfg ベース**を基本とする（PoC-v2-5 実証構成）。`cudarc` は無条件依存＋動的ロード（CUDA toolkit 非搭載環境でもビルド成立）、`objc2`・`objc2-foundation`・`objc2-metal` は `cfg(target_os = "macos")` 分離、ROCm は `libloading` の無条件依存＋実行時ロード（ビルド時リンクなし。`crates/backend-rocm`・第 12 区分）
- バックエンド間数値一致は統一複合判定「**相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満**」（全ペア共通。REQ-2 は TF32 前提の複合指標に改定済み）
- 丸め方針（FMA 契約）をバックエンド間で統一する: CPU 参照実装は `f32::mul_add` を用い、GPU 側（CUDA NVRTC・Metal `simdgroup_multiply_accumulate`）の既定 FMA 契約と揃える（PoC-v2-5 の K=4096 ストレスケースで実測確認済み）。matmul 系の FMA 契約はこの方針のまま不変とする。**例外**: CUDA GEMM の 3×TF32 opt-in モード（`fandhe_ai_backend_cuda::precision::CudaGemmPrecision::Tf32x3`。既定 OFF・facade `fandhe_ai::set_cuda_gemm_precision` 経由の明示 opt-in 限定）は、hi/lo 分割・3 回の `mma.sync` 累積（split-single 法）という構造上 f32 SIMT 参照実装と bit 一致しない。数値一致の複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）自体は変更しない（ユーザー承認 2026-09-06・イシュー #1338 コメント。詳細は `docs/cuda-tf32x3-split-single-decision.md`）
- **正規化統計・勾配の長軸縮約（rmsnorm の `rstd` 二乗和・dw の行方向蓄積等）は `f64` アキュムレータで統一する**。この一般原則は 2 系統で扱いが異なる（精密化。イシュー #1102・codex-review 指摘・PR #1120。`docs/perf/cuda-parity-baseline.md` §9.10）:
  - **正規化統計の二乗和**（rmsnorm の `rstd` 導出）は要素を**先に `f64` へ昇格してから二乗**する（`f32` のまま二乗すると有限入力〈例 `2e20f`〉でも overflow しうるため。CUDA は `fma((double)v, (double)v, acc)`）
  - **勾配の長軸縮約の要素積**（dw の行方向蓄積等）は overflow リスクが実用上小さいため、要素積を **`f32` で確定してから** `f64` へ昇格して蓄積する（CUDA は `float term = dyv * r * xv; acc = (double)term + acc;`）。要素積を伴わない単純な行方向和（bias 勾配の縮約等）も本方針の適用対象であり、要素を直接 `f64` へ昇格して蓄積する（イシュー #1566・PR #1659。2026-09-12 ユーザー承認）。この bias 縮約の統一は `Op::LinearResident`（resident フォールバック）・`Op::LinearAct`（epilogue 融合）に加え、`nn::Linear` の既定 forward 経路（`LinearVars::forward`。`matmul → add` の非融合合成）が経由する `Op::Add` の VJP にも、bias パターン（`[m, n]` → `[n]`／`[1, n]` の行方向縮約）に限り横展開済み（2026-09-12 ユーザー承認・PR #1659→#1665→#1666。`crates/autodiff/src/grad.rs::reduce_bias_grad`。bias パターン以外の `Op::Add`・汎用 `reduce_to_shape` 本体は不変）。**Metal（bias 勾配の GPU カーネル）実装形**（PR #1659 codex-review 是正の最終形・2026-09-12）: MSL は `double` 非対応のため、`crates/backend-metal/src/shaders/gemm.metal::gemm_bias_grad_reduce_f32` は IEEE 754 binary64 の逐次加算（最近接偶数丸め）を 64bit 整数演算でソフトウェアエミュレートし（`bias_f64_widen`／`bias_f64_add`／`bias_f64_narrow`。ホスト側逐語モデルは `crates/backend-metal/src/soft_f64.rs`）、ホスト参照実装（`acc: f64 = 0.0` から index 順に加算し最後に 1 回 `as f32`）と **bit 完全一致**する（NaN のみ payload がハードウェア依存のためクラス一致）。f32 のみの補償和（Neumaier + 2 のべき乗 scale）は `[2^48, 2^24, 1, -2^48, -2^24]` のような相殺列でホストと一致せず、判定契約側を緩める案（Tier A/B）もレビューで受け入れられなかったため撤回した（`docs/backend-metal-command-batching-design.md` §10.14）。bias 勾配も weight 勾配と同じ bit 一致契約であり、REQ-2 判定・tolerance は不変
  最終書き出しはいずれも 1 回だけ `f32` へ downcast する。Metal（MSL）は `double` 型非対応のため、Neumaier 改良版 Kahan 補償和 + **scale/ssq 方式**（LAPACK SLASSQ 系の overflow-safe な二乗和アルゴリズム。単純な Kahan 補償和のみでは要素の二乗を `f32` のまま先に計算するため、有限入力でも overflow して `NaN` を生む。scale/ssq 方式は最大絶対値を `scale` として括り出し残りを比の二乗で蓄積するため二乗を直接計算せず overflow を避ける。`NaN`／`inf` 入力の伝播も明示的に扱う）を正規化統計の「`f64` 相当」実装形として適用する。Metal では **soft-f64 方式**（IEEE 754 binary64 を 64bit 整数演算でソフトウェアエミュレートし、要素を binary64 へ広げてから二乗・蓄積して最後に 1 回だけ `f32` へ丸める方式）も同じ「`f64` 相当」実装形として認める。両方式とも現役で、rmsnorm（`rmsnorm.metal`）は scale/ssq 方式、LayerNorm・BatchNorm（`layer_norm.metal`・`batch_norm.metal`・`norm_backward.metal`）は soft-f64 方式を使う（LayerNorm は PR #1671 codex-review の反例で scale/ssq 方式から置換）。正規化統計の soft-f64 は、下記の勾配の長軸縮約の soft-f64 と違って bit 一致契約ではなく（`mul`+`add` の二重丸め・Newton-Raphson `rsqrt` のため）、CPU 参照実装とは REQ-2 統一複合判定で検証する（出典: `docs/batch-norm-ops-design.md` §9.1・§9.3、LayerNorm の経緯は `docs/norm-ops-design.md` §5「Metal」）。CUDA・CPU（NEON は倍精度 SIMD `float64x2_t`）は `double`／`f64` アキュムレータを直接使う。この契約は matmul 系の FMA 契約とは独立の軸であり、既存の丸め方針を変更するものではない（ユーザー承認 2026-09-01。実測記録は `docs/perf/cuda-parity-baseline.md` §9.8〜§9.10）
  **勾配の長軸縮約（dw の行方向蓄積・bias 勾配の行方向縮約等）の Metal 実装形**は、正規化統計とは別に規定する。MSL は `double` 非対応のため、IEEE 754 binary64 逐次加算の 64bit 整数ソフトウェアエミュレーションとして実装し、ホスト `f64` 逐次和（index 順）を 1 回 `f32` へ downcast した値と**bit 完全一致**する（NaN のみ quiet NaN へ正規化しクラス一致で比較。tolerance・baseline・REQ-2 判定は不変）。f32 のみの補償和による近似契約（Tier A/B 等の事前判定可能な誤差上界方式）は、bit 一致するカーネル実装の採用により不要となる見込みである。実装は PR #1659（イシュー #1566）で導入済み。契約・実装記録の正本は `docs/metal-grad-reduction-parity-judgment-decision.md`。

## コード品質

- `cargo fmt --all`・`cargo clippy --workspace --all-targets --all-features -- -D warnings` を通す（`#[allow]` の安易な追加で黙らせない）
- `unsafe` は FFI 境界（cudarc・objc2 系）等の必要最小限に留め、理由をコメントで明記しレビュー必須とする
- エラーは型付きエラーとし、本番経路で `unwrap()` / `expect()` を使わない
- 依存クレートの追加・更新はライセンス確認（`docs/license-matrix.md` 更新）とセットで行い、ユーザー承認必須（deps-policy.md）

## カーネル実装の境界検査（REQ-8）

- **性能下限・最適化の達成を理由に、シェーダ・カーネル側の手動境界チェックを省略しない**
- 境界検査を無効化する最適化（ベクトル化ロード・タイル端の分岐削減等）を適用する場合は、シェーダ側で手動境界チェックを維持したうえで行う
- 本規約は CPU（intrinsics）・CUDA（NVRTC/mma）・Metal（simdgroup）の全カーネルに適用する

## テスト・ベンチ

- 受け入れ基準（`docs/spec/04-behavior/` のビヘイビア）に対応するテストを同一 PR に含める
- 実機（DGX Spark GB10・Metal 実機）依存テストは `#[ignore]` で分離し、CI（GitHub ホステッド。[`ci.md`](./ci.md)）で実行可能なテストと区別する
- バックエンド間数値一致テストの許容誤差（tolerance）を単独で緩和しない（ポリシー除外リストのブラインドスポット対象）。**（spec REQ-2 2026-09-12 追記・fandhe-ai-spec#64）第三者比較対象（candle 等）の出力が統一複合判定を外れた場合は比較データの妥当性上の「判定不能」であり fandhe-ai 側の REQ-2 違反ではない。framework-compare ハーネス（`bench-common::parity`・`compare_gemm_gate.py`）限定でスケール付き絶対誤差項（`diff <= 0.5・u・K・S_A・S_B`。`bench-common::parity::PARITY_SCALED_ABS_COEFF`）の OR 追加を認める。これは既存定数（`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD`）の維持・本体判定式（`compare`／`assert_parity`／`ParityBaseline`）不変を条件に「単独緩和」には該当しない。係数変更・本体への適用拡大は引き続きユーザー承認必須（出典: `docs/candle-parity-tolerance-contract-decision.md` §8）
- **結合順序が単一の連続 K ループと異なるカーネル（Tensor Core 経路・Metal f32 split-K 等）の parity テスト判定方式（spec REQ-2 2026-09-02 追記・2026-09-12 一般化〈fandhe-ai-spec#65〉。旧称: TF32/f16 Tensor Core 経路の parity テスト判定方式）**: 受け入れ基準の正は `docs/spec/04-behavior/api-multi-backend.md`（`BACK-12`〜`BACK-22`。旧 REQ-2。原文は `docs/spec/archive/04-requirements.pre-behavior.md`）「2026-09-02 追記・Tensor Core 経路の受け入れ判定方式」＋「2026-09-12 追記・実測ベースライン非後退方式の適用対象の一般化」（fandhe-ai-spec PR #63・PR #68）。適用対象は「単一の連続 K ループ（縮約ループ）とは異なる結合順序で部分和を求める構造を持つカーネル全般」（Tensor Core 経路を含むがそれに限らない）。厳密ゼロ fail 判定を実機実測でゼロ fail が成立する形状にのみ適用するか、全形状一律で baseline 方式へ移行するか（形状粒度）は spec が列挙する 2 方式のいずれかを各カーネルの決定記録が定める: CUDA Tensor Core 経路は形状二分方式（GB10 実測でゼロ fail 成立形状〈`fandhe_ai_backend_cpu::assert_parity`〉のみ厳密判定・`crates/backend-cuda/tests/common/parity_baseline.rs::ParityBaseline`。`docs/cuda-tensor-core-parity-judgment-decision.md`）、Metal split-K 経路は全形状一律 baseline 方式（丸め誤差が形状だけでなく入力データにも依存するため。`crates/backend-metal/tests/common/splitk_parity_baseline.rs::SplitKParityBaseline`／`assert_no_split_k_parity_regression`。`docs/backend-metal-splitk-parity-judgment-decision.md` §3・§7）を採用済み。いずれの方式でも次は不変: baseline 非後退判定は `fail_count`・総要素数一致・`mean_abs_diff`/`max_abs_diff`/`max_rel_err` ceiling の fail-closed 非後退検査を要求する／baseline の追加・更新は実機実測値のみ・人間承認必須／tolerance 定数（`RELATIVE_TOLERANCE`/`ABSOLUTE_RESCUE_THRESHOLD`）自体の変更は本規約の対象外で引き続きユーザー承認必須／単一連続ループで縮約する経路（f32 FMA の通常経路等）は従前どおり統一複合判定をそのまま適用する
- ベンチは 5 回計測の中央値を採用し、学習系回帰テストには決定的シード設定ユーティリティを使う

## 関連ルール

- 依存管理は [deps-policy.md](./deps-policy.md)
- コメントは [code-comment-style.md](./code-comment-style.md)
- セキュリティは [security.md](./security.md)
- CI は [ci.md](./ci.md)
