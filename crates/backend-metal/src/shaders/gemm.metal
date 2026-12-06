// GEMM カーネル 3 段（naive・tiled・simdgroup_matrix。TASK-1.8b・#39〜
// TASK-1.8c・#40）。
//
// 移植元: docs/spec/03-poc/poc-v2-4-metal-gemm/code/rust/src/shaders/gemm.metal
// の `gemm_naive`/`gemm_tiled`/`gemm_simdgroup`。naive 段は #39 で
// productize 済み。本ファイルは #40 で tiled・simdgroup を追加し 3 段
// すべてを揃えた。
//
// `crate::pipeline` が `include_str!` で本ファイルを取り込み、実行時に
// `MTLCompileOptions`（Safe/Precise。PoC-v2-5 実測構成）でコンパイルする。
// `crate::gemm` がバッファ・`Dims` を結線してディスパッチする
// （`GemmVariant::Simdgroup` の場合、`crate::pad` で 8 の倍数へパディング
// 済みの実効次元を `Dims` として渡す契約）。

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

// `crate::gemm::Dims`（`#[repr(C)]`）とレイアウトを一致させる（12 バイト）。
// `GemmVariant::Simdgroup` の場合、m/n/k は `crate::pad::pad8` によって
// 8 の倍数に切り上げられた実効次元（呼び出し元の元形状ではない）。
struct Dims {
    uint m;
    uint n;
    uint k;
};

// イシュー #1040: `gemm_tiled_bias_act` の A/B オペランドを転置パターン
// （NN/NT/TN/TT）・stride 付きで読み出すためのパラメータ。`lda`/`ldb` は
// leading dimension（`trans_* == 0` なら行 stride、`trans_* == 1` なら
// 列 stride。`crate::layout::MatrixLayout::ld` と同じ意味）。
// `crate::gemm::GemmStrides`（repr(C)）とレイアウトを一致させる
// （4 × uint32 = 16 バイト。`crate::gemm` のレイアウト一致テスト参照）。
// NN（`trans_a == 0 && trans_b == 0`・`lda == k`・`ldb == n`）は既存の
// 密行優先アクセスと完全に同一の添字になり、`crate::gemm::
// dispatch_bias_act_prepared`（後方互換入口）はこの構成で
// `dispatch_strided_bias_act_prepared` へ委譲する。
struct GemmStrides {
    uint lda;
    uint ldb;
    uint trans_a;
    uint trans_b;
};

// イシュー #4892: `gemm_tiled_strided_batched` のバッチ軸パラメータ。`z = batch_base + gid.z`
// を `(ni, gi) = (z / groups, z % groups)` に分け、A・B・C の要素 offset を
// `ni * *_sn + gi * *_sg` だけ進める。`crate::gemm_batch_model::GemmBatch`
// （repr(C)・9 × u32）とレイアウトを一致させる。split-K の `tgid.z` とは無関係。
struct GemmBatch {
    uint groups;
    uint a_sn;
    uint a_sg;
    uint b_sn;
    uint b_sg;
    uint c_sn;
    uint c_sg;
    uint batch_base;
    uint batch_count;
};

// イシュー #1327（E6 試作）: `gemm_simdgroup_tiled` の 1 dispatch を
// 内部タイル／端タイルの領域へ分割するためのタイル座標領域。
// `row_off`/`col_off`（タイル単位オフセット）＋`rows`/`cols`（タイル単位
// 幅）で threadgroup dispatch grid 上の矩形領域を表す。`TILE_CLASS==0`
// （Legacy）のときも常にバインドし（未バインドバッファ参照を作らない）、
// `crate::tile::TileClassRegion::full_grid` 相当の恒等領域（原点 0・
// `tiles_m`×`tiles_n` 全体）を渡す契約。`crate::gemm::TileClassRegion`
// （repr(C)）とレイアウトを一致させる（4 × uint32 = 16 バイト。
// `crate::gemm` のレイアウト一致テスト参照）。
struct TileClassRegion {
    uint row_off;
    uint col_off;
    uint rows;
    uint cols;
};

// split-K 2 パス GEMM（イシュー #1474。`docs/backend-metal-splitk-decision.md`
// 「採用検討推奨」・#1308 実測を踏まえた opt-in 実装）: K 支配的で M/N が
// 小さい形状（threadgroup 数が GPU コア数を大きく下回り並列度が枯渇する
// 形状。`crate::tile::should_split_k` が判定）向けに、K を `partitions`
// 個の区間へ分割してパーティションごとに部分和を書く（パス 1）＋
// 固定順序で逐次縮約する（パス 2）2 段カーネルの共通パラメータ。
// `SPLIT_K_ENABLED==0`（本番既定・classic 経路）のときも
// `gemm_simdgroup_tiled` へ常にバインドする（`region` と同じ「未バインド
// バッファ参照を作らない」契約。呼び出し元は
// `crate::gemm::SplitKParams::disabled(dims.k)` 相当の
// `{partitions:1, k_per_partition:dims.k}` を渡す）。
// `crate::gemm::SplitKParams`（repr(C)）とレイアウトを一致させる
// （4 × uint32 = 16 バイト。`crate::gemm` のレイアウト一致テスト参照）。
struct SplitKParams {
    uint partitions;
    uint k_per_partition;
    uint reserved0;
    uint reserved1;
};

// === タイル化カーネル共通境界検査ヘルパ（イシュー #1038） ===
//
// `gemm_simdgroup_tiled`（f32・#188/#532/#538/#745）・
// `gemm_simdgroup_tiled_f16`（half・#796/#797）の 2 系統が手書きで
// 二重管理していた REQ-8 境界検査述語（ブロック原点の早期 return・
// 協調ロードのベクトルグループ in-bounds 判定・境界グループの要素単位
// スカラーフォールバック判定）をここへ集約する。いずれも副作用のない
// 純粋述語（bool を返すのみ）であり、呼び出し側の判定式は抽出前後で
// 完全に等価（フラグメントロード順・MMA 発行順・累算順は一切変更しない。
// #536/#538 と同じ「ビット単位で不変」の論法）。
//
// dtype 差分（協調ロードのベクトル幅 4/8・共有メモリレイアウト・
// エピローグ staging）はこの述語だけでは吸収できないため、
// `docs/backend-metal-aligned-load-decision.md`「検査省略型 variant
// 不採用」判断を踏まえ、本イシューでは境界判定式の共通化までに留め、
// ロード・ストア本体（型テンプレート化）は Mac 実機での MSL コンパイル
// 確認が可能なセッションへ持ち越す（イシュー #1038 計画 §3.1 フォールバック
// 基準。以下 5 関数のいずれも `BM`/`BN`/`BK`/`WM`/`WN` 等の function
// constant に依存しないため、両カーネルより前方のファイル冒頭
// （`Dims` 定義直後）へ配置してもカーネル側の宣言順序制約を受けない）。

// ブロック原点（`row0`/`col0`）が実効次元を完全に超えるかどうかの判定
// （REQ-8 第 1 ガード）。f32/f16 両カーネルとも早期 return の条件式として
// 同一に使う。
inline bool tiled_block_out_of_range(uint row0, uint col0, constant Dims& dims) {
    return row0 >= dims.m || col0 >= dims.n;
}

// 協調ロード（staged 経路）の A タイル側ベクトルグループ in-bounds 判定
// （REQ-8）。`vec_w` はロード幅（f32 版 float4=4、f16 版 half8 相当の
// 128bit 幅=8）。グループ全 `vec_w` 要素が実効次元・K タイル端の内側に
// 収まる場合のみベクトルロードを許可し、境界グループは呼び出し側で
// 要素単位のスカラーフォールバック（`tiled_a_elem_in_bounds`）へ回す。
inline bool tiled_a_group_in_bounds(
    uint kk, uint bk_eff, uint global_row, uint global_k, uint vec_w, constant Dims& dims
) {
    return (kk + vec_w <= bk_eff) && (global_row < dims.m) && (global_k + vec_w <= dims.k);
}

// 協調ロードの B タイル側ベクトルグループ in-bounds 判定（A タイル側と対。
// REQ-8）。
inline bool tiled_b_group_in_bounds(
    uint kk, uint bk_eff, uint global_k, uint global_col, uint vec_w, constant Dims& dims
) {
    return (kk < bk_eff) && (global_k < dims.k) && (global_col + vec_w <= dims.n);
}

// A タイル境界グループの要素単位スカラーフォールバック判定（REQ-8）。
// ベクトル幅に依存しないため f32/f16 で完全同一の述語。
inline bool tiled_a_elem_in_bounds(
    uint kk_e, uint bk_eff, uint global_row, uint global_k_e, constant Dims& dims
) {
    return kk_e < bk_eff && global_row < dims.m && global_k_e < dims.k;
}

// B タイル境界グループの要素単位スカラーフォールバック判定（A タイル側と
// 対。REQ-8）。
inline bool tiled_b_elem_in_bounds(
    uint kk, uint bk_eff, uint global_k, uint global_col_e, constant Dims& dims
) {
    return kk < bk_eff && global_k < dims.k && global_col_e < dims.n;
}

// === 転置ロード側境界検査ヘルパ（イシュー #1138） ===
//
// `gemm_simdgroup_tiled` の `TRANS_A`/`TRANS_B` 分岐（協調ロード）が使う
// 4 関数。上記 NN 用 4 関数（`tiled_a_group_in_bounds` 等）とは「ベクトル化
// 方向（fast dim）」が入れ替わる関係にある: A が転置（`TRANS_A`）される
// と device 側の連続方向が K→M へ変わるため、ベクトルロードは M 方向へ
// 発行し K 方向はスカラー判定になる（B・NN と同じ形の判定式に帰着する
// ため `tiled_at_*` は `tiled_b_*` と同型・`dims.n`→`dims.m` 置換）。逆に
// B が転置（`TRANS_B`）されると device 側の連続方向が N→K へ変わるため、
// ベクトルロードは K 方向・N 方向はスカラー判定になる（A・NN と同型・
// `dims.m`→`dims.n` 置換）。既存 5 関数の本体・シグネチャは一切変更せず
// （`tests/shader_source_evidence.rs`
// `gemm_metal_boundary_helpers_retain_req8_condition_expressions` が
// 厳密固定）、新規関数として追加する。
inline bool tiled_at_group_in_bounds(
    uint kk, uint bk_eff, uint global_row, uint global_k, uint vec_w, constant Dims& dims
) {
    return (kk < bk_eff) && (global_k < dims.k) && (global_row + vec_w <= dims.m);
}

inline bool tiled_at_elem_in_bounds(
    uint kk, uint bk_eff, uint global_row_e, uint global_k, constant Dims& dims
) {
    return kk < bk_eff && global_k < dims.k && global_row_e < dims.m;
}

inline bool tiled_bt_group_in_bounds(
    uint kk, uint bk_eff, uint global_col, uint global_k, uint vec_w, constant Dims& dims
) {
    return (kk + vec_w <= bk_eff) && (global_col < dims.n) && (global_k + vec_w <= dims.k);
}

inline bool tiled_bt_elem_in_bounds(
    uint kk_e, uint bk_eff, uint global_col, uint global_k_e, constant Dims& dims
) {
    return kk_e < bk_eff && global_col < dims.n && global_k_e < dims.k;
}

// 素朴な 3 重ループ（タイル化なし）。gid.y = 行、gid.x = 列。
//
// 手動境界チェック（`gid.y >= dims.m || gid.x >= dims.n` で早期 return）は
// 性能上の下限・最適化の達成を理由に省略しない（REQ-8・
// `.claude/rules/coding-rust.md`「カーネル実装の境界検査」）。dispatch 側
// （`crate::gemm::gemm_naive`）は grid を `div_ceil(16)` で切り上げるため、
// m・n が threadgroup サイズ（16）の倍数でない場合にこの境界チェックが
// 実際に効く（はみ出したスレッドの書き込みを防ぐ）。
//
// 内積の丸め方針（FMA 契約。REQ-2）: CPU 参照実装
// （`backend_cpu::parity::matmul_reference_fma`）は `f32::mul_add`・k 昇順
// 逐次加算を用いる。ここでも `fma()` を明示し、コンパイラの自動 FMA 融合
// （かかる場合とかからない場合がある）に丸め方針を委ねない
// （PoC の `acc += a*b` から変更。PoC-v2-5 の K=4096 ストレスケースで
// mul_add 化により CPU/GPU 間 fail_cells=0 を実測確認済み）。
kernel void gemm_naive(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= dims.m || gid.x >= dims.n) {
        return;
    }
    float acc = 0.0;
    for (uint p = 0; p < dims.k; p++) {
        acc = fma(a[gid.y * dims.k + p], b[p * dims.n + gid.x], acc);
    }
    c[gid.y * dims.n + gid.x] = acc;
}

// threadgroup 共有メモリによるタイル化（TASK-1.8c・#40）。WGSL 版
// （`docs/spec/.../gemm.wgsl`）と同一のタイルサイズ・アルゴリズムで、
// 「同じアルゴリズムを Metal 直接で書いた場合の差」を切り分けられるよう
// にしている（PoC-v2-4 README「計測結果」。size=4096 で naive 比
// 約 1.67 倍）。
//
// 手動境界チェック（REQ-8）: タイルロード時は `(row < m && a_col < k)` /
// `(b_row < k && col < n)` の条件を満たさない要素を 0 埋めし、ストア時は
// `row < m && col < n` を満たす場合のみ書き込む。m・n・k が TILE（16）の
// 倍数でない場合にこの境界チェックが実際に効く（タイル端のはみ出し
// アクセス・書き込みを防ぐ。性能上の下限・最適化を理由に省略しない）。
//
// 内積の丸め方針（FMA 契約。REQ-2）: naive 段と同じ理由で `acc += a*b`
// （PoC 原文）ではなく `fma()` を明示する（CPU 参照実装 `f32::mul_add`
// との丸め方針統一。PoC-v2-5 実測確認済み）。
//
// バッファオフセットの 64-bit 化（PR #246 Bugbot 指摘対応）: `row * k`・
// `b_row * n`・`row * n` は `dims.m`/`n`/`k` が個々に `u32::MAX` 未満でも
// 積が `u32::MAX` を超えうる（例: m=n=k=100000 は各次元は収まるが
// `row * n` は最大 約 1.0e10 で 32-bit `uint` 溢れによりオフセットが
// ラップアラウンドし、書き込み先行が黙って不正になる）。`row`/`a_col`/
// `b_row`/`col` を `size_t`（64-bit）へ昇格してから乗算し、`u32::MAX` 超の
// 有効な行列サイズでも溢れないようにする。
constant uint TILE = 16;

kernel void gemm_tiled(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[TILE][TILE];
    threadgroup float tile_b[TILE][TILE];

    uint m = dims.m, n = dims.n, k = dims.k;
    uint row = gid.y, col = gid.x;
    float acc = 0.0;

    // オーバーフロー安全なタイル数計算: `(k + TILE - 1) / TILE` は
    // `k > u32::MAX - (TILE - 1)` で uint 加算がラップし、必要なタイルを
    // 処理せず誤った結果を正常応答してしまう（REQ-8・codex-review 指摘）。
    // 商と余りを別々に計算する `k / TILE + (k % TILE != 0)` はいずれの
    // 演算も k を超えない範囲に収まりオーバーフローしない。
    uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);
    for (uint t = 0; t < num_tiles; t++) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;

        tile_a[lid.y][lid.x] =
            (row < m && a_col < k) ? a[(size_t)row * (size_t)k + (size_t)a_col] : 0.0;
        tile_b[lid.y][lid.x] =
            (b_row < k && col < n) ? b[(size_t)b_row * (size_t)n + (size_t)col] : 0.0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; i++) {
            acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < m && col < n) {
        c[(size_t)row * (size_t)n + (size_t)col] = acc;
    }
}

// GEMM epilogue（bias 加算・activation）を融合した tiled GEMM（f32）。
// イシュー #605（CUDA 側 `TILED_BIAS_ACT_F32`〈#599〉の Metal 対応版）。
//
// `gemm_tiled` のアキュムレーション部分（threadgroup 共有メモリタイリング・
// 内積ループ）はそのまま維持し、C への書き込み直前の epilogue で
// `has_bias` が真なら `acc + bias[col]`、`act == 1` なら続けて
// `max(v, 0)` を適用してから 1 回だけ書く（`gemm` → `add` → `relu` の
// 非融合合成のように中間結果をバッファへ書いて読み直すことをしない。
// CPU 側 `gemm_blis_bias_act_parallel`・CUDA 側 `TILED_BIAS_ACT_F32` と
// 同じ「epilogue をカーネル内で完結させる」設計思想。`docs/kernel-fusion.md`
// §2.2）。
//
// **数値契約**: アキュムレーション自体は `gemm_tiled` と完全に同一の
// 演算順序（同じ threadgroup タイリング・同じ `fma()` ループ）のため、
// `gemm`→`add`→`relu` の非融合合成（同じ `gemm_tiled` を経由した後に
// 別カーネルで bias 加算・relu を適用する経路）と bit 完全一致になる
// （epilogue の加算・比較は要素独立で演算順序に依存しないため。
// `.claude/rules/coding-rust.md` の FMA 契約統一節・
// `docs/kernel-fusion.md` §2.2「bit 完全一致」と同じ論拠）。
//
// **`bias` が `None`（`has_bias == 0`）の場合**: ホスト側
// （`crate::gemm::MetalGemm::run_tiled_bias_act_f32`）は 1 要素ダミー
// バッファではなく `n` 要素のゼロ初期化バッファを渡す契約とする
// （`crate::rmsnorm::MetalRmsNorm::run_rmsnorm_f32_raw` の `w_buf` 契約と
// 同じ理由: `has_bias` ガードは条件分岐として書かれているが、Metal
// コンパイラがこれを両辺無条件評価の select 命令へ最適化する可能性が
// あり、その場合 `has_bias == 0` でも `bias[col]`〈`col` は最大 `n - 1`〉
// が実際にロードされうる。1 要素バッファでは `n > 1` のとき範囲外読み出し
// になるため、コンパイラの最適化戦略に依存しない fail-closed な対策として
// `n` 要素確保する。CUDA 側は条件分岐がハードウェア的に安全なため 1 要素
// ダミーで足りるが、Metal 側はこの追加保証が必要）。
//
// # REQ-8（カーネル境界検査規約）
//
// タイルロード時の三項ガード・C への書き込み時の `row < m && col < n`
// ガードは `gemm_tiled` と同一（該当コメント参照）。epilogue の
// `bias[col]` 参照は書き込みガード（したがって `col < n`）の内側でのみ
// 行うため、`bias`（`n` 要素確保済み）への範囲外読み出しは発生しない。
//
// イシュー #1040: A/B の添字を `GemmStrides`（`st`）に基づく転置対応式へ
// 一般化した。`st.trans_a == 0 && st.trans_b == 0 && st.lda == k &&
// st.ldb == n` の NN 構成では、以下の `A(row, kk)`/`B(kk, col)` は
// それぞれ従来の `a[row*k+kk]`/`b[kk*n+col]` と完全に同一の式へ簡約される
// ため、既存 `dispatch_bias_act_prepared`（NN 専用後方互換入口）の
// 数値結果は非後退（`crate::gemm` のビット同一テスト参照）。
// `lda`/`ldb` は転置有無に応じて「行 stride」または「列 stride」の
// いずれかを表す（`crate::layout::MatrixLayout` ドキュメンテーション
// コメント参照）。手動境界チェック（`row < m && a_col < k` 等）は
// 添字の変更後も変わらず維持する（REQ-8。境界検査省略の正当化に
// 最適化を用いない）。
kernel void gemm_tiled_bias_act(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant Dims& dims [[buffer(4)]],
    constant int& has_bias [[buffer(5)]],
    constant int& act [[buffer(6)]],
    constant GemmStrides& st [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[TILE][TILE];
    threadgroup float tile_b[TILE][TILE];

    uint m = dims.m, n = dims.n, k = dims.k;
    uint row = gid.y, col = gid.x;
    float acc = 0.0;

    // オーバーフロー安全なタイル数計算: `(k + TILE - 1) / TILE` は
    // `k > u32::MAX - (TILE - 1)` で uint 加算がラップし、必要なタイルを
    // 処理せず誤った結果を正常応答してしまう（REQ-8・codex-review 指摘）。
    // 商と余りを別々に計算する `k / TILE + (k % TILE != 0)` はいずれの
    // 演算も k を超えない範囲に収まりオーバーフローしない。
    uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);
    for (uint t = 0; t < num_tiles; t++) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;

        // A(row, a_col): `st.trans_a` が真なら列優先（転置 view）として
        // `a[a_col * lda + row]`、偽なら行優先として `a[row * lda +
        // a_col]`（`crate::layout` の `a_at` 参照実装・
        // `tests/shader_source_evidence.rs` の needle と一致させる）。
        tile_a[lid.y][lid.x] = (row < m && a_col < k)
            ? (st.trans_a != 0
                   ? a[(size_t)a_col * (size_t)st.lda + (size_t)row]
                   : a[(size_t)row * (size_t)st.lda + (size_t)a_col])
            : 0.0;
        // B(b_row, col): `st.trans_b` が真なら `b[col * ldb + b_row]`、
        // 偽なら `b[b_row * ldb + col]`。
        tile_b[lid.y][lid.x] = (b_row < k && col < n)
            ? (st.trans_b != 0
                   ? b[(size_t)col * (size_t)st.ldb + (size_t)b_row]
                   : b[(size_t)b_row * (size_t)st.ldb + (size_t)col])
            : 0.0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; i++) {
            acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // REQ-8: C への書き込み時の手動境界チェック（`gemm_tiled` と同一）。
    // epilogue（bias 加算・activation）はこのガードの内側でのみ適用し、
    // 中間結果を別カーネルへ渡さず 1 回の書き込みで完結させる。
    if (row < m && col < n) {
        float v = acc;
        if (has_bias != 0) {
            v += bias[col];
        }
        if (act == 1) {
            v = v > 0.0f ? v : 0.0f;
        }
        c[(size_t)row * (size_t)n + (size_t)col] = v;
    }
}

// `simdgroup_matrix`（8x8 ハードウェア行列演算命令。TASK-1.8c・#40）。
//
// 1 threadgroup = 1 simdgroup（32 スレッド）とし、各 simdgroup が C の
// 8x8 タイルを 1 つ担当する。`simdgroup_load`/`simdgroup_multiply_
// accumulate`/`simdgroup_store` は Apple GPU の行列専用命令にディスパッチ
// され、WGSL では表現できない（`crate::lib` クレートコメント・PoC-v2-4
// README「経路選定の比較判断」節が objc2-metal 直接経路を選定した中心的
// 根拠）。命令自体が Apple GPU の既定 FMA 契約で累積するため、CPU 参照
// 実装（`f32::mul_add`）との丸め方針統一は本命令のハードウェア契約に
// 委ねる（PoC-v2-5 の K=4096 ストレスケースで実測確認済み。naive/tiled
// 段のような `fma()` の明示呼び出しは不要）。
//
// **制約と手動境界チェック（REQ-8）**: `dims.m`/`n`/`k` は
// `crate::gemm::MetalGemm::dispatch_variant` が `crate::pad::pad8` で
// 8 の倍数に切り上げた実効次元であり、呼び出し元はこの契約を守って
// バッファ（A・B・C）も実効次元ぶん確保・0 パディング済みでなければ
// ならない。この前提が成立する限り 8x8 タイル内部の `simdgroup_load`/
// `_store` は常に確保領域内に収まるが、性能上の下限・最適化の達成を
// 理由に境界チェック自体を省略しない方針（REQ-8）に従い、タイル原点
// （`row0`/`col0`）が実効次元を超える場合の早期 return を明示的に残す
// （通常の dispatch では `n_eff/8 × m_eff/8` の grid により到達しない
// 防御的チェックだが、将来 dispatch 側の grid 計算に誤りがあっても
// 未確保領域への書き込みを起こさないための境界検査として維持する）。
//
// バッファオフセットの 64-bit 化（PR #246 Bugbot 指摘対応）: `row0 * dims.k`・
// `p0 * dims.n`・`row0 * dims.n` は `dims.m`/`n`/`k` が個々に `u32::MAX`
// 未満でも積が `u32::MAX` を超えうる（tiled 段と同じ懸念。上記コメント
// 参照）。`row0`/`col0`/`p0` を `size_t`（64-bit）へ昇格してから乗算し、
// `u32::MAX` 超の有効な行列サイズでもポインタオフセットが溢れないように
// する。
kernel void gemm_simdgroup(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row0 = tgid.y * 8;
    uint col0 = tgid.x * 8;

    if (row0 >= dims.m || col0 >= dims.n) {
        return;
    }

    simdgroup_float8x8 acc(0.0f);
    uint k_tiles = dims.k / 8;
    for (uint t = 0; t < k_tiles; t++) {
        uint p0 = t * 8;
        simdgroup_float8x8 a_tile;
        simdgroup_float8x8 b_tile;
        simdgroup_load(a_tile, a + (size_t)row0 * (size_t)dims.k + (size_t)p0, dims.k);
        simdgroup_load(b_tile, b + (size_t)p0 * (size_t)dims.n + (size_t)col0, dims.n);
        simdgroup_multiply_accumulate(acc, a_tile, b_tile, acc);
    }
    simdgroup_store(acc, c + (size_t)row0 * (size_t)dims.n + (size_t)col0, dims.n);
}

// f16 GEMM（TASK-8.3b・#156）: REQ-8「自作カーネルでの f16 実測」の実測対象
// カーネル。`gemm_simdgroup`（f32 版）と同じく 1 threadgroup = 1 simdgroup が
// C の 8x8 タイルを 1 つ担当する構成をそのまま half 型へ写し替える。
//
// **累算精度契約（イシュー #380 実機検証で確定。実装計画時点の half 統一
// 判断から変更）**: A・B は `simdgroup_half8x8`（`MM_T`）のまま、
// アキュムレータ（`ACC_T`）は `simdgroup_float8x8` の f32 累算とする。
// 実装計画時点（Linux 実装環境）では「A/B が half・C が float という
// 混在型オーバーロードは `apple-silicon` スキルの参照ドキュメントに記載が
// なく、実地検証もできない」ことを理由に half 統一を選んでいたが、Apple
// Silicon 実機（M4 Max・macOS 26.6）での `MTLDevice.makeLibrary(source:)`
// ランタイムコンパイルによる spike で以下が判明した:
//
//   1. `simdgroup_multiply_accumulate(simdgroup_float8x8&, simdgroup_half8x8,
//      simdgroup_half8x8, simdgroup_float8x8)` はコンパイル成功する
//      （A/B=half・アキュムレータ=float の混在オーバーロードは実在する）。
//   2. ただし `simdgroup_store(simdgroup_float8x8, device half*)` は
//      コンパイル不可（診断: "deduced conflicting types for parameter 'T'
//      ('float' vs. 'half')"）。float アキュムレータを half 出力バッファへ
//      直接 store する経路は存在しない。
//
// この 2 点から、`simdgroup_float8x8` → `threadgroup float` へ一旦
// `simdgroup_store` → `threadgroup_barrier` で同期 → スレッド単位で
// `(half)` へ変換して `device half*` へ書き戻す、という 2 段エピローグ
// （変種 B）を採用する。`device float*` へ直接 store する変種 A ではなく
// 変種 B を選ぶ理由: `dispatch_f16_prepared_unverified` のシグネチャ・
// `MetalHalfBuffer` の `c_buf`・C バッファの転送バイト数を変えずに済み、
// #383（f16 対 PyTorch MPS f16 実測）の比較手法・
// `f16_dispatch_prepared_rejects_undersized_and_misaligned_inputs` の
// 入力検証契約（`MetalError::ALenMismatch { expected: 64, actual: 32 }`）が
// 無傷で保たれる。
//
// 本変更は CPU 参照実装（`backend_cpu::parity::matmul_reference_fma`。
// f32 累算 → 最後に 1 回だけ f16 へ丸め）との累算精度契約を一致させる
// ものであり、`.claude/rules/coding-rust.md` の FMA 契約統一方針（CPU
// 参照は `f32::mul_add`、GPU 側の既定 FMA 契約と揃える）、および CUDA 側
// WMMA f16（`kernels_wmma.rs::gemm_wmma_f16`。`f32.f16.f16.f32`。f32 累算）
// との整合を高める（REQ-2 複合判定の閾値・`backend_cpu::parity` は無変更。
// 「許容誤差の緩和」ではなく「累算精度の向上」）。
typedef simdgroup_half8x8 MM_T; // A・B の simdgroup タイル型（half のまま）
typedef simdgroup_float8x8 ACC_T; // アキュムレータ型（f32 累算。#380 で変更）

// **手動境界チェック（REQ-8）**: `gemm_simdgroup`（f32 版）と同じ契約。
// `dims.m`/`n`/`k` は `crate::gemm::MetalGemm::dispatch_f16` が
// `crate::pad::pad8` で 8 の倍数に切り上げた実効次元であり、呼び出し元が
// A・B・C バッファもその実効次元ぶん確保・0 パディング済みであることを
// 前提とする。タイル原点（`row0`/`col0`）が実効次元を超える場合の早期
// return は、通常の dispatch（`n_eff/8 × m_eff/8` の grid）では到達しない
// 防御的チェックだが、性能上の下限・最適化の達成を理由に境界チェック自体を
// 省略しない方針（REQ-8）に従い明示的に残す（`gemm_simdgroup` 冒頭コメント
// と同じ判断）。
//
// バッファオフセットの 64-bit 化: `gemm_simdgroup`（PR #246 Bugbot 指摘
// 対応）と同じ理由で `row0`/`col0`/`p0` を `size_t` へ昇格してから乗算する
// （`u32::MAX` 超の有効な行列サイズでもポインタオフセットが溢れないように
// する）。
//
// エピローグの `threadgroup float stage[64]` は 8x8 タイル 1 つ分の
// 固定サイズ静的配列であり、`gemm_simdgroup_tiled` の動的共有メモリ
// （`setThreadgroupMemoryLength_atIndex`）とは別経路のため、本カーネルの
// dispatch 側（`encode_dispatch_f16`）に動的長さ設定を追加する必要はない。
// `thread_index_in_threadgroup` は `encode_dispatch_f16`
// （`crate::gemm::gemm.rs`）が `threads_per_tg = SIMDGROUP_THREADGROUP_WIDTH
// = 32` で dispatch する前提（`gemm_simdgroup` と同一の 1 threadgroup = 1
// simdgroup 構成）にもとづき、32 スレッドで 64 要素をストライド 2 巡で
// 書き戻す。
kernel void gemm_simdgroup_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row0 = tgid.y * 8;
    uint col0 = tgid.x * 8;

    if (row0 >= dims.m || col0 >= dims.n) {
        return;
    }

    ACC_T acc = ACC_T(0.0f);
    uint k_tiles = dims.k / 8;
    for (uint t = 0; t < k_tiles; t++) {
        uint p0 = t * 8;
        MM_T a_tile;
        MM_T b_tile;
        simdgroup_load(a_tile, a + (size_t)row0 * (size_t)dims.k + (size_t)p0, dims.k);
        simdgroup_load(b_tile, b + (size_t)p0 * (size_t)dims.n + (size_t)col0, dims.n);
        simdgroup_multiply_accumulate(acc, a_tile, b_tile, acc);
    }

    // 変種 B（#380 spike 実測で確定）: f32 アキュムレータを一旦
    // threadgroup メモリへ f32 のまま store し、全スレッド完了を
    // `threadgroup_barrier` で同期してから、各スレッドが担当要素を
    // half へ変換して `device half*` の C バッファへ書き戻す。
    // `simdgroup_store(simdgroup_float8x8, device half*)` は型不一致で
    // コンパイル不可（spike で確認済み）なため、f32 アキュムレータから
    // 直接 half バッファへ store することはできない。
    threadgroup float stage[64];
    simdgroup_store(acc, stage, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // stage はタイル内ローカル座標（行優先・ストライド 8）で埋まっている
    // 一方、`c` は行列全体のストライド `dims.n` を持つため、書き戻し時に
    // タイルローカル添字 (r, col) からグローバル添字
    // `(row0 + r) * dims.n + col0 + col` への写像を明示的に行う
    // （ストライドを取り違えると `f16_parity_baseline_8x8x8`
    // （dims.n == 8 のため写像ミスが露見しない）は通っても、非正方・
    // 大型形状（`dims.n != 8`）でパリティ FAIL として現れる）。
    for (uint i = tid; i < 64; i += 32u) { // 32 = Rust 側 SIMDGROUP_THREADGROUP_WIDTH（gemm.rs）と一致
        uint r = i / 8;
        uint col = i % 8;
        size_t dst = (size_t)(row0 + r) * (size_t)dims.n + (size_t)(col0 + col);
        c[dst] = (half)stage[i];
    }
}

// 動的タイル選択（TASK-1.8f・#188）: BM/BN/BK/WM/WN パラメータ化 GEMM。
//
// `gemm_simdgroup`（1 threadgroup = 1 simdgroup = C の 8x8 タイル 1 つ）は
// タイルサイズの自由度がなく、MLX steel カーネル方式（BM/BN/BK/WM/WN の
// パラメータ化＋行列サイズ別動的選択）の性能差の核心に対応できない
// （イシュー #188 本文・`docs/spec/v2-amendment-proposal-2026-08-06.md`
// 改定 1 根拠）。本カーネルは 1 threadgroup が C の BM×BN ブロックを担当し、
// 内部を WM×WN 個の simdgroup（threadgroup スレッド数 = WM*WN*32）で分担
// する。各 simdgroup は (BM/WM)/8 × (BN/WN)/8 個の `simdgroup_float8x8`
// アキュムレータを持ち、K 方向を BK 刻みでループする。
//
// BM/BN/BK/WM/WN・協調ロード有無（USE_TGP_STAGING）は MSL function
// constant として与える（`crate::pipeline::make_pipeline_with_constants`
// が `MTLFunctionConstantValues` 経由でパイプライン構築時に定数畳み込み・
// ループ展開させる。実行時コンパイル構成のため MLX steel のテンプレート
// 実体化と同等の効果が得られる。イシュー #188 計画「設計方針」節）。
// 整除制約（BM は WM*8 の倍数、BN は WN*8 の倍数、BK は 8 の倍数）は
// Rust 側 `crate::tile::TileConfig::validate` が事前検証する契約であり、
// カーネル側では前提として扱う。
// ソーステキスト特殊化経路（イシュー #1288。E2 試作）: `crate::
// spec_source::specialized_gemm_source` が `#define GEMM_SPEC_ENABLED 1`
// と下記 12 個の `#define GEMM_SPEC_*` を本ファイル先頭へ前置して
// 別ライブラリとしてコンパイルする opt-in 経路（本番既定は `#else` 側の
// function constant 経路のまま。`crate::tile::SOURCE_SPECIALIZATION_ENABLED`
// 〈既定 `false`〉・`crate::gemm::MetalGemm::new_with_source_specialization`）。
// `#ifdef` 分岐時は 12 定数がプリプロセッサ時点でリテラルへ畳み込まれる
// （function constant を介さない）ため、下記 12 行の値・意味自体は
// `#else` 側（本番既定・#188/#538/#540/#809/#1138/#1282 の各コメント）と
// 完全に同一で、ここでは重複記述しない。
#ifdef GEMM_SPEC_ENABLED
constant uint BM = GEMM_SPEC_BM;
constant uint BN = GEMM_SPEC_BN;
constant uint BK = GEMM_SPEC_BK;
constant uint WM = GEMM_SPEC_WM;
constant uint WN = GEMM_SPEC_WN;
constant bool USE_TGP_STAGING = GEMM_SPEC_USE_TGP_STAGING;
constant uint TGP_PAD = GEMM_SPEC_TGP_PAD;
constant bool SWIZZLE_ENABLED = GEMM_SPEC_SWIZZLE_ENABLED;
constant bool FINE_BARRIER_ENABLED = GEMM_SPEC_FINE_BARRIER_ENABLED;
constant bool TRANS_A = GEMM_SPEC_TRANS_A;
constant bool TRANS_B = GEMM_SPEC_TRANS_B;
constant bool UNROLL_ACC_ENABLED = GEMM_SPEC_UNROLL_ACC_ENABLED;
constant bool FRAG_LOAD_DEVICE_HOISTED = GEMM_SPEC_FRAG_LOAD_DEVICE_HOISTED;
constant uint FRAG_LOAD_KSTEPS = GEMM_SPEC_FRAG_LOAD_KSTEPS;
constant uint COOP_LOAD_LAYOUT = GEMM_SPEC_COOP_LOAD_LAYOUT;
constant uint TILE_CLASS = GEMM_SPEC_TILE_CLASS;
constant bool SPLIT_K_ENABLED = GEMM_SPEC_SPLIT_K_ENABLED;
constant uint COOP_SMEM_SWIZZLE = GEMM_SPEC_COOP_SMEM_SWIZZLE;
constant bool UNROLL_LOAD_ENABLED = GEMM_SPEC_UNROLL_LOAD_ENABLED;
constant bool FRAG_INTERLEAVE_ENABLED = GEMM_SPEC_FRAG_INTERLEAVE_ENABLED;
#else
constant uint BM [[function_constant(0)]];
constant uint BN [[function_constant(1)]];
constant uint BK [[function_constant(2)]];
constant uint WM [[function_constant(3)]];
constant uint WN [[function_constant(4)]];
constant bool USE_TGP_STAGING [[function_constant(5)]];
// threadgroup memory のパディング幅（イシュー #538。行末に加算する f32
// 要素数）。従来は `crate::tile::TileConfig::pad()`（`staged` からの導出値。
// 0 または 4 固定）のみを渡していたが、イシュー #1298（協調ロードパディング
// 候補）で `crate::tile::CoopLoadConfig::pad_elems`（`TgpPad::Zero`/`Four`/
// `Eight`。0/4/8 の 3 択）が渡す値へ一般化した。`crate::gemm::MetalGemm::
// pipeline_for_tile` が `self.coop_load.pad_elems(candidate)` を
// `make_pipeline_with_constants` 経由で畳み込む契約で、staged 経路の A/B
// タイル行ストライドを `BK+TGP_PAD`/`BN+TGP_PAD` へずらしてバンクコンフリクト
// を回避する（MLX steel `gemm.h` の `tgp_padding_a`/`tgp_padding_b` と同族の
// 技法。direct-load 経路〈USE_TGP_STAGING=false〉では未使用。`CoopLoadConfig::
// pad_elems` が `staged=false` のとき常に `0` を返すため、値が実際に効くのは
// staged 経路のみ）。`TgpPad` の 3 値はいずれも 4 の倍数（0/4/8）であり、
// `lda`/`ldb` の 4 要素境界アラインメント前提（本ファイル `USE_TGP_STAGING`
// 分岐のコメント参照）を崩さない（イシュー #538 の間接包含論法をそのまま
// 適用できる。`crate::tile` の `shared_mem_bytes_for_pad` 単体テストで固定）。
// **本番既定は `4`**（`crate::tile::COOP_LOAD_CONFIG.pad`。従来と無変更）。
constant uint TGP_PAD [[function_constant(6)]];

// threadgroup ID スウィズル（イシュー #540・実験的機構）を本番 dispatch で
// 実際に有効化するかどうかのゲート。`crate::tile::SWIZZLE_ENABLED`
// （既定 `false`）が `crate::pipeline::make_pipeline_with_constants` 経由で
// 畳み込む。実機での性能効果・数値一致が `docs/perf/
// metal-gemm-tgid-swizzle-ab.md` の判断基準を満たすまで `false` のまま
// 据え置き、恒等変換（`tid_y = tgid.y`・`tid_x = tgid.x`）で動作する
// （PR #661 codex-review 指摘: 未検証のスウィズルを本番経路へ無条件適用
// しない）。index は #538 で index 6 を占有した TGP_PAD の直後、index 7
// （main への rebase 時点での未使用最小 index）を割り当てる。
constant bool SWIZZLE_ENABLED [[function_constant(7)]];

// simdgroup 細粒度同期ゲート（イシュー #809・実験的機構）。
// `crate::tile::FINE_BARRIER_ENABLED`（既定 `false`）が
// `crate::pipeline::make_pipeline_with_constants` 経由で畳み込む。
// `gemm_simdgroup_tiled` の staged 経路（`USE_TGP_STAGING=true`）のみが
// 対象で、kk ループ内でフラグメント一括ロード（`a_frag`/`b_frag`。#745）
// と MMA 発行の間に `simdgroup_barrier(mem_flags::mem_none)`（MLX steel
// `mma.h` 型。`threadgroup_barrier` より軽量な simdgroup スコープの
// フェンス）を挿入するかどうかを切り替える。`tile_a`/`tile_b` の内容自体
// は前段の `threadgroup_barrier(mem_flags::mem_threadgroup)`（協調ロード
// 直後）で既に確定済みのため、この挿入は演算オペランド列を一切変えず
// （フラグメントロード順・MMA 発行順は不変）、有効化時も数値はビット単位
// で不変（#536・#538 と同じ論法）。採否は A/B 実測
// （`examples/gemm_fine_barrier_ab_bench.rs`・
// `docs/perf/metal-gemm-fine-barrier-ab.md`）で判断する。index は
// SWIZZLE_ENABLED（#540・index 7）の直後、index 8（main への rebase時点
// での未使用最小 index）を割り当てる。
constant bool FINE_BARRIER_ENABLED [[function_constant(8)]];

// 転置ロードゲート（イシュー #1138）: `gemm_simdgroup_tiled` を NT/TN/TT
// パターン（`GemmStrides.trans_a`/`trans_b`。`gemm_tiled_bias_act` の
// classic strided 経路が使う添字と同じ意味）へ拡張するための function
// constant。`crate::gemm::MetalGemm::pipeline_for_tile` が呼び出し元の
// `TransposePattern`（`crate::layout::TransposePattern`）から
// `make_pipeline_with_constants` 経由で畳み込む。index は
// FINE_BARRIER_ENABLED（#809・index 8）の直後、index 9/10（本ファイル内で
// 未使用の最小 index。#540/#538 の index 衝突再発防止として
// `tests/shader_source_evidence.rs` が index まで含めて固定する）を
// 割り当てる。`false`（NN）の場合は本カーネルの device 側アドレス式・
// threadgroup 側配置・フラグメントロード順・MMA 発行順が既存 NN 経路と
// 完全に同一になる（`crate::gemm` のビット同一テスト参照。
// `docs/backend-metal-transpose-collapse-design.md` §2）。
constant bool TRANS_A [[function_constant(9)]];
constant bool TRANS_B [[function_constant(10)]];

// 条件付き loop unroll ゲート（イシュー #1282）: `gemm_simdgroup_tiled` の
// アキュムレータ系ループ 10 箇所（acc 初期化・staged フラグメントロード・
// staged/direct-load MMA 発行・エピローグストア）を 6 ブロックの
// `if (UNROLL_ACC_ENABLED) { <unroll 版> } else { <非 unroll 版> }` で
// 挟み、`#pragma clang loop unroll(full)` を適用するかどうかを実行時
// コンパイル時定数で切り替える。E1 実験（`docs/perf/
// metal-gemm-n4096-kernel-gap.md` §7）で無条件付与を試み、
// `acc_rows*acc_cols>=16` の候補（`crate::tile::CANDIDATES[0]`/`[4]`/`[8]`）
// は改善する一方、本番 `dispatch_auto` が選ぶ `acc<=8` 系候補は後退した
// ため、`crate::tile::TileConfig::unroll_acc_loops`（acc 積 >=
// `crate::tile::UNROLL_ACC_MIN_PRODUCT`）で判定された候補のみへ適用を
// 限定する。値は `crate::gemm::MetalGemm::pipeline_for_tile` が
// フォールバック chain 巡回中の候補ごとに
// `crate::tile::unroll_acc_loops_for(candidate, instance_flag)` で導出し
// `make_pipeline_with_constants`（`crate::pipeline::GemmGateConstants`）
// 経由で畳み込む。**本番既定は `false`**（`crate::tile::
// UNROLL_ACC_ENABLED`）で、既定挙動は各ブロックの `else` 側（従来の
// 非 unroll ループとバイト同一）を通る。性能実測・本番既定の `true` への
// 切替判断は兄弟イシュー #1284 のスコープ（本ファイルの変更自体は
// `dispatch_auto` の既定挙動を変えない）。index は TRANS_B（#1138・
// index 10）の直後の 11（本ファイル内で未使用の最小 index。
// `tests/shader_source_evidence.rs` が index まで含めて固定する）。
// `gemm_simdgroup_tiled_f16`（下方）は本定数を参照しない
// （`crate::gemm::MetalGemm::pipeline_for_tile_f16` は常に `false` を渡す。
// `pipeline_for_tile_f16` 呼び出し側コメント参照）。
constant bool UNROLL_ACC_ENABLED [[function_constant(11)]];

// フラグメントロード方式候補ゲート（イシュー #1293）:
// `gemm_simdgroup_tiled` の 2 経路（staged/`USE_TGP_STAGING`・direct-load）
// それぞれで「ロード元・ロード粒度」を切り替えるための追加軸。
// `USE_TGP_STAGING`（index 5）が既に「threadgroup 経由／device 直接」の
// 切替軸を担っているため、本イシューでは新しい mode 定数は増やさず、
// 各経路の内部構造（K 方向の一括ロード幅）を切り替える 2 定数のみを
// 追加する（`docs/perf/metal-gemm-frag-load-candidates.md` §1 候補表）。
//
// `FRAG_LOAD_DEVICE_HOISTED`（index 12・bool）: direct-load 経路
// （`USE_TGP_STAGING=false`）専用。`false`（既定）では従来の legacy
// ブロック（kk ごとに a_tile を 1 回ロードし (r, ci) 内側ループで b_tile を
// 毎回再ロードする #536 蛇行走査版）を通り、`true` では #745 型の
// フラグメント一括ロード（`a_frag[acc_rows]`/`b_frag[acc_cols]` を kk 先頭で
// device メモリから直接ロードしてから MMA を発行する構造）を通る。
// staged 経路（`USE_TGP_STAGING=true`）はこの定数を一切参照しない
// no-op（`UNROLL_ACC_ENABLED` と同じ「参照しない経路では無害」設計）。
//
// `FRAG_LOAD_KSTEPS`（index 13・uint。値は 1 または 2）: staged・
// direct-load 双方の kk ループが「1 回の反復で何 kk ステップ（8 幅
// フラグメント）分をまとめてロード・MMA 発行するか」を切り替える。
// `1`（既定）では従来どおり 8 幅刻みの単一フラグメント処理、`2` では
// 16 幅（8 幅 × 2）をまとめて処理する。端数（BK/bk_full8 が 16 の倍数で
// ない残り 8 幅）は同一ループ内で ks_count を動的に 1 へ落として処理し、
// K 方向の要素は 1 度も欠落・重複しない（8 の倍数境界は
// `TileConfig::validate` の既存整除検査が保証する）。
//
// **bit 一致の論拠**（#536/#538/#745/#809/#1282/#1288 と同じ論法）:
// いずれの組合せでも `acc[r][c_]` ごとの K 方向累算オペランド列（値・
// kk 昇順）はロード元・一括ロード数・ループ構造を変えても不変であり、
// `simdgroup_multiply_accumulate` の結果はビット単位で一致する。0 埋め
// （境界外要素）の契約も staged/direct 双方で従来と同一のまま変えない。
//
// 非公式 `simdgroup_async_copy` 系 AIR intrinsic は使わない
// （`docs/backend-metal-async-copy-decision.md` の不採用判断を維持）。
//
// `gemm_simdgroup_tiled_f16` は両定数を参照しない（`crate::gemm::
// MetalGemm::pipeline_for_tile_f16` は常に既定値を渡す no-op 契約。
// `pipeline_for_tile_f16` 呼び出し側コメント参照）。性能実測・
// `tile::select` への組み込み判断は兄弟イシュー #1295 のスコープで、
// 本イシューは機構の実装と bit 一致の自己検証のみを行う
// （`crate::gemm::MetalGemm::new_with_frag_load`）。
constant bool FRAG_LOAD_DEVICE_HOISTED [[function_constant(12)]];
constant uint FRAG_LOAD_KSTEPS [[function_constant(13)]];

// 協調ロードレイアウト候補ゲート（イシュー #1298）: `gemm_simdgroup_tiled`
// の staged 経路（`USE_TGP_STAGING=true`）が threadgroup 全スレッドで
// A/B タイルへ float4 単位の協調ロードを行う際の「スレッド添字 vi →
// 非パディング平坦添字 idx」割当を切り替える。`0`（既定）は従来どおり
// `idx = vi*4`（連続スレッドが同一行内の連続 float4 グループを担当。行
// 優先・MLX steel `BlockLoader` 同型）。`1` は行ストライド割当
// （`r = vi % rows; chunk = vi / rows; idx = r*row_len + chunk*4`。
// 連続スレッドが同一列チャンク内の連続行を担当）。いずれも
// `vi ∈ [0, rows*row_len/4)` を全 float4 グループ先頭添字（4 の倍数）へ
// 過不足なく写す全単射であり（`crate::tile` の Rust 側モデル・単体
// テストで固定）、共有メモリ上の各要素の値・格納位置・以降の
// `simdgroup_load`/MMA 発行順は変えない（**bit 一致の論拠**は下記
// `coop_load_flat_index` 直前のコメント、および #536/#538/#745/#809/
// #1282/#1288/#1293 と同じ論法）。値は `crate::tile::CoopLoadConfig::
// layout`（`crate::gemm::MetalGemm::new_with_coop_load` が受け取る
// instance ゲート）が `crate::pipeline::make_pipeline_with_constants`
// 経由で畳み込む。**本番既定は `0`**（`crate::tile::COOP_LOAD_CONFIG`）で
// 挙動は無変更。性能実測・`tile::select` への組み込み判断は兄弟イシュー
// #1300／#1302／#1304 のスコープ（本ファイルの変更自体は `dispatch_auto`
// の既定挙動を変えない）。`gemm_simdgroup_tiled_f16` は本定数を参照
// しない（`crate::gemm::MetalGemm::pipeline_for_tile_f16` は常に `0` を
// 渡す no-op 契約。`pipeline_for_tile_f16` 呼び出し側コメント参照）。
constant uint COOP_LOAD_LAYOUT [[function_constant(14)]];

// タイルクラス分割ゲート（イシュー #1327・E6 試作）: `gemm_simdgroup_tiled`
// の 1 dispatch を「内部タイル（M×N に完全に収まり K が BK の倍数）」と
// 「端タイル（M/N/K のいずれかがブロック境界に満たない残り）」の 2 クラスへ
// 分割し、内部タイルは device 直接ロード（`USE_TGP_STAGING=false` の
// `else` ブロック）、端タイルは現行の協調ロード＋手動境界チェック
// （`USE_TGP_STAGING=true` の staged ブロック）を強制する（親イシュー
// #1323 の趣旨。`docs/backend-metal-aligned-load-decision.md`（#752→#808）
// で不採用となった「per-load の境界チェック短絡」とは異なり、本機構は
// 「タイル単位のクラス分類を dispatch 側〈`crate::tile::tile_class_plan`〉
// へ出す」だけで、staged/direct 両ブロックの境界チェックは一切変更・
// 短絡しない。REQ-8・`.claude/rules/coding-rust.md`「カーネル実装の
// 境界検査」）。
//
// 値: `0`（Legacy・本番既定）は従来どおり `USE_TGP_STAGING` のみで
// ロード方式を決める。`1`（Interior・内部タイル）は強制的に direct-load
// ブロックを通る。`2`（Edge・端タイル）は強制的に staged ブロックを通る。
// `crate::tile::TileClass::as_u32`・`crate::gemm::MetalGemm::
// encode_tiled_by_class` がタイル領域ごとに異なる `TILE_CLASS` 値で
// パイプラインを構築し dispatch する契約（本番既定
// `crate::tile::TILE_CLASS_MODE = TileClassMode::Legacy` では常に `0` の
// 単一 dispatch のまま不変）。index は COOP_LOAD_LAYOUT（#1298・index 14）
// の直後、15（本ファイル内で未使用の最小 index。`docs/perf/
// metal-gemm-coop-load-candidates.md` §1/§6 では index 15 を「XOR swizzle
// 軸〈未実装〉用に未割当」と記していたが、本イシューで `TILE_CLASS` に
// 割り当てる。XOR swizzle 軸を実装する場合は index 17 以降を使う。
// index 16 は下記 `SPLIT_K_ENABLED`〈#1474〉が占有する）。
constant uint TILE_CLASS [[function_constant(15)]];

// split-K 有効化ゲート（イシュー #1474・opt-in）: `gemm_simdgroup_tiled`
// を split-K パス 1（K 区間ごとの部分和書き出し）として実行するかどうか。
// `crate::tile::should_split_k`（`crate::gemm::MetalGemm::
// dispatch_split_k*`）が判定した形状のみでこの定数を `true` にして
// パイプラインを構築する。`false`（本番既定・`dispatch_auto`/
// `select_for_device` 経路）では本ファイル内の `SPLIT_K_ENABLED` 分岐が
// すべてコンパイル時に畳み込まれ、`k_begin=0`・`k_end=dims.k`・
// `c_out=c` に確定するため既存 NN/転置経路の演算オペランド列・ストア先は
// 一切変わらない（bit 同一。#536/#538/#745/#809/#1138/#1282/#1288/#1293/
// #1298/#1327 と同じ論法）。index は TILE_CLASS（#1327・index 15）の
// 直後の 16（`docs/perf/metal-gemm-tile-class-split.md`／
// `metal-gemm-coop-load-candidates.md` が「index 16 以降は XOR swizzle
// 軸に予約」と記していた枠を本イシューで占有する。XOR swizzle 軸は
// 直後の index 17〈`COOP_SMEM_SWIZZLE`。#1970〉が占有する）。
constant bool SPLIT_K_ENABLED [[function_constant(16)]];

// 協調ロードの threadgroup メモリ格納位置 XOR swizzle 軸（イシュー
// #1970）: `gemm_simdgroup_tiled` の staged 経路（`USE_TGP_STAGING=true`）
// が threadgroup タイルへ書く／から読む「列添字」を、行 8 ブロック単位で
// 一定の鍵を持つ XOR 全単射（`smem_swizzle_col`）で置換するかどうかを
// 切り替える。値: `0`（Off・本番既定）は恒等（`smem_swizzle_col` の
// `enabled=false` 分岐へコンパイル時に畳み込まれ従来と同一アドレス式）。
// `1`（ATile）は A オペランド（協調ロード書き込み＋フラグメントロード
// 読み出し双方）のみに適用。`2`（BothTiles）は A・B 両オペランドに適用。
//
// **bit 一致の論拠**（#536/#538/#745/#809/#1138/#1282/#1288/#1293/#1298/
// #1327/#1474 と同じ論法・詳細は `smem_swizzle_col` 直前のコメント）:
// swizzle は共有メモリ上の「物理格納位置」の全単射置換であり、writer
// （協調ロード）と reader（フラグメントロード）が同じ写像を通るため、
// `simdgroup_load` が読む 8×8 ブロックの内容・MMA 発行順・K 方向累算
// オペランド列は不変。値は `crate::tile::SmemSwizzle::as_u32`（instance
// ゲート。`crate::gemm::MetalGemm::new_with_smem_swizzle`）が
// `crate::pipeline::make_pipeline_with_constants` 経由で畳み込む。
// **本番既定は `0`**（`crate::tile::SMEM_SWIZZLE`）で挙動は無変更。
// 性能実測・`tile::select` への組み込み判断は本イシューのスコープ外
// （実機〈Apple Silicon〉未実測のまま Mac セッションへ申し送り。
// `docs/perf/metal-gemm-n4096-kernel-gap.md` §該当節）。
// `gemm_simdgroup_tiled_f16`／`_hfrag`／`_te` は本定数を参照しない
// no-op 契約（`COOP_LOAD_LAYOUT`／`TRANS_A`／`TRANS_B` 等と同じ設計）。
// index は SPLIT_K_ENABLED（#1474・index 16）の直後の 17（本ファイル内で
// 未使用の最小 index。`tests/shader_source_evidence.rs` が index まで
// 含めて固定する）。
constant uint COOP_SMEM_SWIZZLE [[function_constant(17)]];
// イシュー #2110: 協調ロード（`gemm_simdgroup_tiled` staged 経路の A/B 4 ブロック）
// の `vi` ループを「固定反復数 + `#pragma clang loop unroll(full)`」へ切り替える
// opt-in 軸（既定 false = 現行ループと本体同一・字下げのみ差）。candle steel の BlockLoader
// は読み出しループに `STEEL_PRAGMA_UNROLL` を付ける（`docs/analysis/candle-metal-01.md`
// §5・§6 候補 1・2）。`UNROLL_ACC_ENABLED`（#1282 E1・アキュムレータ系 10 ループのみ）
// とは別軸で、協調ロードの 4 ループは未着手だった。
// **bit 一致の論拠**: 各スレッドが担当する float4 グループの集合（`vi` の像）と
// 共有メモリへ書く値・位置はループ形状に依らず不変で、変わるのは反復構造のみ。
// `threadgroup_barrier` 以降のフラグメントロード・MMA オペランド列も不変
// （#536/#538/#1282/#1298 と同型）。**REQ-8**: 本体（`*_group_in_bounds` 判定と
// スカラー 0 埋めフォールバック）は両 variant で一字一句同一に維持し、整列可否での
// 分岐ロードは行わない（#808 で不採用確定）。部分反復は `vi < *_vecs` ガードで扱う。
// `gemm_simdgroup_tiled_f16`／`_hfrag`／`_te`／split-K パス 1 は本定数を参照しない
// no-op 契約。index は COOP_SMEM_SWIZZLE（17）の直後の 18
// （`tests/shader_source_evidence.rs` が固定する）。
constant bool UNROLL_LOAD_ENABLED [[function_constant(18)]];
// イシュー #3211: simdgroup の担当ブロックを candle／MLX steel 型の「交互配置
// （interleaved）」へ切り替える opt-in 軸（既定 false = 現行の連続帯配置と
// 同一コード。`FRAG_INTERLEAVE_ACTIVE` が偽なら従来の else 側へ畳み込まれる）。
// 現行は simdgroup `(wm, wn)` が連続した `sub_bm × sub_bn` の帯を持つのに対し、
// candle の BlockMMA（`TM_stride = 8*WM`）は 8×8 ブロック単位で行・列を WM／WN
// 個の simdgroup が交互に受け持つ（i 番目のブロックは行 `8*wm + i*8*WM`）。
// **bit 一致の論拠**: 出力の各 8×8 ブロックは、どの simdgroup が持つかに
// 依らず「K タイル昇順・kk 昇順の `simdgroup_multiply_accumulate` 列」で
// 計算され、オペランド列・結合順序は不変。割当は threadgroup 内の
// (BM/8)×(BN/8) ブロックへの全単射（`crate::tile` の Rust モデル
// `interleaved_block_origin_model` と単体テストで固定）。
// **REQ-8**: 協調ロードの境界検査は一切変更せず、ストアの
// `out_row >= dims.m`／`out_col >= dims.n` ガードも新 variant で維持する。
// 実効条件は `FRAG_INTERLEAVE_ACTIVE`（kernel 内）: TILE_CLASS==0・staged・
// FRAG_LOAD_KSTEPS==1・非 UNROLL_ACC・非 split-K のときのみ有効で、外れる場合は
// 現行コードを通る（no-op 契約）。`_f16`／`_hfrag`／`_te`／split-K パス 1 は
// 本定数を参照しない。index は UNROLL_LOAD_ENABLED（18）の直後の 19。
constant bool FRAG_INTERLEAVE_ENABLED [[function_constant(19)]];
#endif

// イシュー #1298: 協調ロードの「スレッド → float4 グループ」割当を
// `COOP_LOAD_LAYOUT` で切り替えるヘルパ。戻り値は非パディング平坦添字
// （行優先 `rows`×`row_len` 平面上。呼び出し側がパディング込みストライド
// へ変換する）。`vi` は `[0, rows*row_len/4)` の範囲を仮定する
// （`gemm_simdgroup_tiled` 呼び出し側の `a_vecs`/`b_vecs` ループ変数と
// 1:1 対応）。
//
// **bit 一致の論拠**: 「どのスレッドがどの float4 グループを書くか」の
// 割当（`vi` から `idx` への全単射）を変えるだけで、共有メモリ上の各
// 要素の値・格納位置は不変（両レイアウトとも `idx` は同じ像集合
// `{0, 4, 8, ..., rows*row_len-4}` を過不足なく被覆する。`crate::tile` の
// Rust 側モデル `coop_load_flat_index_model` と単体テストで固定）。
// `threadgroup_barrier` 後の `simdgroup_load`／MMA 発行順・オペランド列は
// 一切変わらないため、有効化時も数値はビット単位で不変
// （#536/#538/#745/#809/#1282/#1288/#1293 と同じ論法）。
inline uint coop_load_flat_index(uint vi, uint rows, uint row_len) {
    if (COOP_LOAD_LAYOUT == 1) {
        uint r = vi % rows;
        uint chunk = vi / rows;
        return r * row_len + chunk * 4;
    }
    return vi * 4;
}

// イシュー #1970: threadgroup 共有メモリ上の「列添字」を、行 8 ブロック
// 単位で一定の鍵を持つ XOR 全単射で置換するヘルパ（`COOP_SMEM_SWIZZLE`
// 直前のコメント参照）。`enabled` は呼び出し側が function constant のみ
// の式（`COOP_SMEM_SWIZZLE >= 1` 等）で渡すためコンパイル時に畳み込まれ、
// `enabled=false`（本番既定）では恒等（`col` をそのまま返す）へ確定する。
//
// **不変条件**（`crate::tile::smem_swizzle_col_model`〈Rust 側モデル。
// 単体テストで全単射性・8×8 ブロック連続性・float4 グループ連続性・
// パディング非到達を固定〉と 1:1 対応。本ヘルパ自体は Rust 側モデルの
// 逐語 MSL 実装であり、両者を Linux では機械的に単一ソース化できないため
// 意図的に複製する）:
// 1. 粒度は 8 要素（chunk8 = `col / 8`）単位。float4 協調ロード書き込み
//    （`col & 7 ∈ {0, 4}` 始まりの 4 要素）は必ず 1 つの chunk8 内に収まり、
//    chunk8 内の要素順は変えない（`(chunk << 3) | (col & 7)`）。
// 2. XOR 鍵は 8 行ブロック内で一定（`(row >> 3) & (chunks - 1)`）。任意の
//    8×8 フラグメント（8 行とも同じ `row >> 3`）は同じ物理列ブロックへ
//    一様に写るため、`simdgroup_load(ptr, ld)` の「`ptr + i*ld + j`」契約
//    を保ったままベースポインタの列オフセットだけを差し替えればよい
//    （`lda`/`ldb` ストライドは不変）。
// 3. `row_len/8`（`chunks`）が 2 のべき乗でない、または `chunks < 2`
//    （chunk 数 1。`BK=8` 候補が該当）の場合は恒等へ縮退する
//    （writer/reader が同一ヘルパを通るため縮退しても整合は保たれる）。
// 4. swizzle 後の列は常に `[0, row_len)` に閉じる（パディング列非到達。
//    `shared_mem_bytes_for_pad` の確保量は不変）。
//
// **bit 一致の論拠**は `COOP_SMEM_SWIZZLE` 直前のコメントを参照。
inline uint smem_swizzle_col(bool enabled, uint row, uint col, uint row_len) {
    uint chunks = row_len >> 3;
    if (!enabled || chunks < 2 || (chunks & (chunks - 1)) != 0) {
        return col;
    }
    uint chunk = (col >> 3) ^ ((row >> 3) & (chunks - 1));
    return (chunk << 3) | (col & 7);
}

// threadgroup 共有メモリは function constant でサイズ指定できないため、
// `threadgroup float*` 引数＋エンコード時 `setThreadgroupMemoryLength_
// atIndex`（`crate::gemm::encode_dispatch_tiled`）で渡す。A タイル
// （BM×BK、先頭から）＋ B タイル（BK×BN、A タイルの直後）を 1 領域へ
// オフセット分割する（`USE_TGP_STAGING=false` の場合は未使用でも
// エンコード側は 0 バイトのバッファを渡さず最小長で確保する契約
// （`crate::tile::TileConfig::shared_mem_bytes` が 0 を返す設計。実引数
// 自体は残しシグネチャを固定しておくことでパイプライン切替を単純化する）。
kernel void gemm_simdgroup_tiled(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    // イシュー #1138: NT/TN/TT 転置ロード（`TRANS_A`/`TRANS_B`）の lda/ldb
    // を受け取る。NN（`trans_a==0 && trans_b==0`）では `st.lda`/`st.ldb` を
    // 参照せず（`lda`/`ldb` は BK/BN + TGP_PAD の既存 NN 式のまま）、本
    // カーネルの NN 経路の数値・添字は非後退（`crate::gemm` のビット同一
    // テスト参照）。`crate::gemm::GemmStrides`（repr(C)。
    // `gemm_tiled_bias_act` と共用のレイアウト一致テスト対象）。
    constant GemmStrides& st [[buffer(4)]],
    // イシュー #1327（E6 試作）: タイルクラス分割時の担当領域（threadgroup
    // dispatch grid 上のタイル座標矩形）。`TILE_CLASS==0`（Legacy）では
    // `crate::gemm::encode_dispatch_tiled` が常に恒等領域（原点 0・
    // grid 全体）を渡すため、以下のガード・オフセット加算は事実上の
    // no-op になる（下記ガードのコメント参照）。
    constant TileClassRegion& region [[buffer(5)]],
    // split-K パス 1（イシュー #1474）: パーティション数・区間幅。
    // `SPLIT_K_ENABLED==0`（本番既定）でも常にバインドする
    // （`region` と同じ「未バインドバッファ参照を作らない」契約。
    // 非 split-K 呼び出し元は `crate::gemm::SplitKParams::disabled(dims.k)`
    // （`partitions:1`）を渡す）。
    constant SplitKParams& sk [[buffer(6)]],
    threadgroup float* shared_mem [[threadgroup(0)]],
    // split-K パス 1 の 3 次元 dispatch（depth = partitions）に対応する
    // ため `uint2` から `uint3` へ拡張（イシュー #1474）。`tgid.x`/`tgid.y`
    // の意味・SWIZZLE_ENABLED 経路の扱いは不変。`tgid.z` は
    // `SPLIT_K_ENABLED=false`（既定・2 次元 dispatch）では常に 0
    // （`crate::gemm::encode_dispatch_tiled` が depth=1 で dispatch する
    // ため、下記 SPLIT_K_ENABLED 分岐に到達せず無害）。
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // threadgroup ID スウィズル（`swizzle_log` 相当。イシュー #540・
    // 実験的機構。採否は `docs/perf/metal-gemm-tgid-swizzle-ab.md` の A/B
    // 計測で判断する）: dispatch grid 上で `tile`（`1 << SWIZZLE_LOG` = 4）
    // threadgroup を縦方向へ束ねて走査順を変え、近接時刻に実行される
    // threadgroup 群が B（列方向）の同一領域を再利用しやすくする（MLX
    // steel `swizzle_log`・DeepGEMM の L2 スウィズルと同種。MLX 自身は
    // classic 経路で `swizzle_log = 0`〈無効〉のまま据え置いており未実証の
    // 技法である点に留意）。`SWIZZLE_ENABLED`（既定 `false`。上記宣言参照）
    // が `true` の場合のみ `crate::tile::swizzled_grid` が張った grid
    // （`grid_w = tiles_n << SWIZZLE_LOG`・`grid_h = div_ceil(tiles_m,
    // tile)`）を tgid が走査する契約で、変換後の `(tid_y, tid_x)` が元の
    // `(tiles_m, tiles_n)` を過不足なく覆うことを `crate::tile` の
    // `swizzled_grid_covers_every_tile_exactly_once` テストが Linux 上で
    // 静的に検証する。`SWIZZLE_ENABLED=false`（本番既定。PR #661
    // codex-review 指摘）では恒等変換（`tid_y = tgid.y`・`tid_x = tgid.x`）
    // となり、`crate::gemm::encode_dispatch_tiled` 側もこのとき
    // `swizzled_grid` を使わず素朴な `(tiles_n, tiles_m)` grid を張る
    // （両者は同じ `SWIZZLE_ENABLED` 値で同期させる契約）。
    constexpr uint SWIZZLE_LOG = 2;
    constexpr uint SWIZZLE_TILE = 1u << SWIZZLE_LOG;
    uint tid_y = SWIZZLE_ENABLED ? ((tgid.y << SWIZZLE_LOG) + (tgid.x & (SWIZZLE_TILE - 1))) : tgid.y;
    uint tid_x = SWIZZLE_ENABLED ? (tgid.x >> SWIZZLE_LOG) : tgid.x;

    // タイルクラス領域ガード（イシュー #1327。REQ-8: 一様境界検査）:
    // `TILE_CLASS != 0`（Interior/Edge）のとき、`region` は dispatch grid
    // の一部矩形のみを表す。`crate::gemm::encode_dispatch_tiled` は
    // `region.rows`×`region.cols` に切り上げた grid を張るため、切り上げ
    // 余剰分の threadgroup（`tid_y >= region.rows || tid_x >= region.cols`）
    // が生じうる。ここで早期 return しない場合、`row0`/`col0` へのオフセット
    // 加算後に隣接クラスの領域へ侵入し二重書き（同一 C 要素へ 2 回の
    // ストア）を起こしうるため、他クラス領域への侵入前に必ず弾く
    // （threadgroup 全スレッドが同一分岐を取るため一様。SIMD 内分岐にならない）。
    // `TILE_CLASS == 0`（Legacy）ではこのブロック全体が function constant
    // 畳み込みで消え、以降の `tid_y`/`tid_x` は従来と完全に同一のまま
    // （`crate::gemm::encode_dispatch_tiled` が渡す恒等領域は
    // `rows=tiles_m`・`cols=tiles_n` のため、そもそも早期 return もオフセット
    // 加算も起こらない：数値的 no-op）。
    if (TILE_CLASS != 0) {
        if (tid_y >= region.rows || tid_x >= region.cols) {
            return;
        }
        tid_y += region.row_off;
        tid_x += region.col_off;
    }

    // 1 threadgroup が担当する C ブロックの原点（行優先: y=行, x=列）。
    // `tid_y`/`tid_x` はスウィズル後のタイル座標であり、`tiles_m` が
    // `SWIZZLE_TILE` の倍数でない場合に `tid_y >= tiles_m` となる余剰
    // threadgroup が生じうるが、直後の早期 return（REQ-8 境界チェック）が
    // これを無害化する（省略しない）。
    uint row0 = tid_y * BM;
    uint col0 = tid_x * BN;

    // ブロック全体が実効次元を完全に超える場合は早期 return する
    // （REQ-8。dispatch 側 grid は div_ceil(BM)/div_ceil(BN) で切り上げる
    // ため、末尾ブロックは部分的にしか実効次元へ収まらないケースが実際に
    // 発生する）。
    if (tiled_block_out_of_range(row0, col0, dims)) {
        return;
    }

    // この simdgroup が担当するブロック内サブ領域（WM×WN 分担）。
    uint wm_idx = simd_id / WN;
    uint wn_idx = simd_id % WN;
    uint sub_bm = BM / WM; // この simdgroup が担当する行幅
    uint sub_bn = BN / WN; // この simdgroup が担当する列幅
    uint sub_row0 = row0 + wm_idx * sub_bm;
    uint sub_col0 = col0 + wn_idx * sub_bn;

    // アキュムレータ数は最大 8x8 個（BM/BN 512 以下・WM/WN >=1 の実運用
    // 候補では十分な固定上限。`crate::tile::CANDIDATES` の暫定値は
    // 最大でも 4x4 個に収まる）。本カーネル自体は acc_rows/acc_cols を
    // 検査しないため、`(BM/WM)/8`・`(BN/WN)/8` が MAX_ACC を超える構成が
    // 渡されるとこのローカル配列への範囲外書き込みになる。安全性は
    // 呼び出し元の `crate::tile::TileConfig::validate`（`TileConfig::MAX_ACC`
    // 定数と 1:1 対応）が [`crate::gemm::MetalGemm::pipeline_for_tile`] の
    // パイプライン構築前に必ず検査し、超過構成を拒否してフォールバック
    // することで担保する契約（レビュー指摘。#188 PR review）。
    // ソーステキスト特殊化経路（イシュー #1288）: `GEMM_SPEC_ENABLED` 有効時は
    // `crate::spec_source::specialized_gemm_source` が候補固有の
    // `GEMM_SPEC_ACC_ROWS`/`GEMM_SPEC_ACC_COLS`（`TileConfig::acc_rows()`/
    // `acc_cols()` と同じ式で Rust 側が算出した厳密値）をリテラルとして
    // 前置する。`static_assert` はリテラル値と実行時に計算する
    // `acc_rows`/`acc_cols` の不整合、および `TileConfig::MAX_ACC`（8）
    // 超過をコンパイル時に fail-closed で検出する（ループ境界
    // `acc_rows`/`acc_cols` 自体は #else 側と同じ実行時計算式のまま変えず、
    // 配列容量のみを候補の厳密サイズへ縮小するため演算オペランド列・
    // 数値はビット単位で不変）。本番既定（`#else` 側。function constant
    // 経路）は従来どおり `MAX_ACC=8` 固定確保のまま。
#ifdef GEMM_SPEC_ENABLED
    constexpr uint ACC_ROWS_CAP = GEMM_SPEC_ACC_ROWS;
    constexpr uint ACC_COLS_CAP = GEMM_SPEC_ACC_COLS;
    static_assert(ACC_ROWS_CAP >= 1 && ACC_ROWS_CAP <= 8, "GEMM_SPEC_ACC_ROWS must be within [1, TileConfig::MAX_ACC]");
    static_assert(ACC_COLS_CAP >= 1 && ACC_COLS_CAP <= 8, "GEMM_SPEC_ACC_COLS must be within [1, TileConfig::MAX_ACC]");
    static_assert(ACC_ROWS_CAP == (GEMM_SPEC_BM / GEMM_SPEC_WM) / 8, "GEMM_SPEC_ACC_ROWS must equal (BM/WM)/8");
    static_assert(ACC_COLS_CAP == (GEMM_SPEC_BN / GEMM_SPEC_WN) / 8, "GEMM_SPEC_ACC_COLS must equal (BN/WN)/8");
#else
    constexpr uint MAX_ACC = 8;
    constexpr uint ACC_ROWS_CAP = MAX_ACC;
    constexpr uint ACC_COLS_CAP = MAX_ACC;
#endif
    uint acc_rows = sub_bm / 8;
    uint acc_cols = sub_bn / 8;
    simdgroup_float8x8 acc[ACC_ROWS_CAP][ACC_COLS_CAP];
    // 条件付き loop unroll（イシュー #1282。本ファイル冒頭
    // UNROLL_ACC_ENABLED 宣言のコメント参照）: unroll 版・非 unroll 版は
    // どちらも同じ acc[r][c_] = 0 の代入列を r/c_ 昇順で行うだけで、
    // 演算オペランド列は不変（数値は unroll 有無に関わらずビット単位で
    // 一致する）。
    if (UNROLL_ACC_ENABLED) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < acc_rows; r++) {
#pragma clang loop unroll(full)
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                acc[r][c_] = simdgroup_float8x8(0.0f);
            }
        }
    } else {
        for (uint r = 0; r < acc_rows; r++) {
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                acc[r][c_] = simdgroup_float8x8(0.0f);
            }
        }
    }

    // threadgroup 共有メモリ上の A タイル（BM×lda）・B タイル（BK×ldb）
    // オフセット（`USE_TGP_STAGING=true` の場合のみ使用）。
    //
    // 行ストライドのパディング（イシュー #538。TGP_PAD function constant。
    // 本ファイル冒頭 TGP_PAD 宣言のコメント参照）: `lda`/`ldb` を素の
    // `BK`/`BN` ではなく `+TGP_PAD` した値にすることで、`simdgroup_load` の
    // 列方向アクセス（`kk`/`wn_idx*sub_bn+c_*8` を跨ぐストライド走査）が
    // threadgroup メモリのバンク境界と整合してしまうことによるバンク
    // コンフリクトを回避する（MLX steel `gemm.h` の
    // `tgp_padding_a`/`tgp_padding_b`・metal-flash-attention の
    // leadingBlockDimensions 実値指定・TileKernels の `TILE_X + TILE_K`
    // 確保と同族の技法。CUDA 側 B-7 と同族。`TileConfig::shared_mem_bytes`
    // が本カーネルと同じ `bm*lda + bk*ldb` 総量を計算する契約）。
    uint lda = BK + TGP_PAD;
    uint ldb = BN + TGP_PAD;
    // イシュー #1138: `TRANS_A`/`TRANS_B` が真の場合、threadgroup タイルは
    // 転置後の物理レイアウト（A: BK×(BM+pad)・B: BN×(BK+pad)。本ファイル
    // 冒頭 TRANS_A/TRANS_B 宣言のコメント参照）で確保するため `lda`/`ldb`
    // を上書きする。上記 2 行（NN 既定値）は
    // `tests/shader_source_evidence.rs::gemm_simdgroup_tiled_source_uses_tgp_padding_stride`
    // が固定するテキストのため変更しない（NN 経路はこの分岐に入らず
    // 素通りする）。
    if (TRANS_A) {
        lda = BM + TGP_PAD;
    }
    if (TRANS_B) {
        ldb = BK + TGP_PAD;
    }
    // A タイルの行数（threadgroup 上の確保行数）。NN は BM（M 方向）、
    // TRANS_A は BK（K 方向）。B タイルのオフセットはこの行数 × lda で
    // 決まる（NN では従来の `BM * lda` と同じ値になる）。
    uint a_tile_rows = TRANS_A ? BK : BM;
    threadgroup float* tile_a = shared_mem;
    threadgroup float* tile_b = shared_mem + (size_t)a_tile_rows * (size_t)lda;

    // split-K パス 1（イシュー #1474）: K 全域 [0, dims.k) のうち
    // このパーティション（`tgid.z`）が担当する区間 [k_begin, k_end) の
    // みを計算し、パーティション別スクラッチ（`c_out`）へ書く。
    // `SPLIT_K_ENABLED=false`（既定・classic 経路）ではこのブロック
    // 全体が定数畳み込みで `k_begin=0`・`k_end=dims.k`・`c_out=c` に
    // 確定し、以下の K ループ・エピローグの演算オペランド列・ストア先は
    // 既存 NN/転置経路と完全に同一のまま（bit 同一。
    // `tests/gemm_fine_barrier_bit_match.rs` 等の既存非後退テスト・
    // `crate::gemm` の split-K bit 一致テストが確認する）。
    uint k_begin = 0;
    uint k_end = dims.k;
    device float* c_out = c;
    if (SPLIT_K_ENABLED) {
        // `tgid.z` は threadgroup 全体で共通の値のため、この early
        // return は一様分岐（SIMD 内分岐にならない。REQ-8 の一様境界
        // 検査に加え split-K 固有の「grid depth 超過」ガード）。
        uint part = tgid.z;
        if (part >= sk.partitions) {
            return;
        }
        k_begin = part * sk.k_per_partition;
        // 最終パーティションは K の端数（`sk.k_per_partition` の
        // 非倍数分）を引き受ける（`crate::tile::should_split_k_with`
        // 手順 5。`crate::gemm::MetalGemm::dispatch_split_k*` が渡す
        // `SplitKParams` はこの契約を満たすよう構築する）。
        k_end = (part + 1 == sk.partitions) ? dims.k : min(dims.k, k_begin + sk.k_per_partition);
        if (k_begin >= k_end) {
            // `should_split_k_with` が空区間を作らないよう構造的に
            // 保証するため通常到達しないが、fail-closed に空区間を
            // 無害化する（他パーティションの領域へは書かない）。
            return;
        }
        // パーティション `part` 用のスクラッチ平面（M×N 要素）へ書く。
        // `crate::gemm::MetalGemm::dispatch_split_k*` がホスト側で
        // `partitions * m * n` 要素のスクラッチを確保する契約
        // （`checked_mul` による overflow フォールバック込み）。
        c_out = c + (size_t)part * (size_t)dims.m * (size_t)dims.n;
    }
    uint k_len = k_end - k_begin;

    uint k_full_tiles = k_len / BK;
    uint k_tail = k_len - k_full_tiles * BK; // BK の倍数でない末尾（0 埋め扱い）
    uint k_tile_count = k_full_tiles + (k_tail > 0 ? 1 : 0);

    // タイルクラス別ロード方式述語（イシュー #1327）: `TILE_CLASS==0`
    // （Legacy）では従来どおり `USE_TGP_STAGING` のみで staged/direct を
    // 決める。`TILE_CLASS==1`（Interior・内部タイル）は強制的に direct-load
    // （`false`）、`TILE_CLASS==2`（Edge・端タイル）は強制的に staged
    // （`true`）を通る。全項が function constant のみから成る式のため
    // コンパイル時に畳み込まれ、per-load の実行時分岐は生じない
    // （`if (staging_active)` は以下の 2 ブロックそのものを丸ごと選ぶだけで、
    // ブロック本体〈境界チェックを含む〉は 1 文字も複製・変更しない）。
    const bool staging_active = (TILE_CLASS == 0) ? USE_TGP_STAGING : (TILE_CLASS == 2);
    // 交互配置の実効条件（イシュー #3211。FRAG_INTERLEAVE_ENABLED 宣言のコメント参照）。
    // 全項が function constant のみから成りコンパイル時に畳み込まれる。
    const bool FRAG_INTERLEAVE_ACTIVE = FRAG_INTERLEAVE_ENABLED && TILE_CLASS == 0
        && USE_TGP_STAGING && FRAG_LOAD_KSTEPS == 1 && !UNROLL_ACC_ENABLED && !SPLIT_K_ENABLED;
    // 交互配置の simdgroup 基点とストライド（8 の倍数。smem swizzle の鍵 `row >> 3` の
    // 前提を保つ）。非有効時は未使用。
    const uint frag_row_base = wm_idx * 8;
    const uint frag_col_base = wn_idx * 8;
    const uint FRAG_ROW_STEP = 8 * WM;
    const uint FRAG_COL_STEP = 8 * WN;

    for (uint t = 0; t < k_tile_count; t++) {
        uint p0 = k_begin + t * BK;
        // 末尾タイルが BK に満たない場合の有効幅（境界チェック。REQ-8。
        // split-K 有効時はパーティション境界 `k_end` に対する残り幅、
        // 無効時は `k_end == dims.k` のため従来と同一の値になる）。
        uint bk_eff = min(BK, k_end - p0);

        if (staging_active) {
            // 協調ロード: threadgroup 内の全スレッド（WM*WN*32 個）で
            // A タイル（BM*BK 要素）・B タイル（BK*BN 要素）を分担して
            // 共有メモリへロードする。実効次元・K タイル端をはみ出す
            // 要素は 0 埋めする（最適化を理由に境界チェックを省略しない。
            // REQ-8）。
            //
            // float4 ベクトルロード（イシュー #533。MLX `BlockLoader`
            // 〈loader.h〉が 128bit 幅相当の単位で読み出す方式を参考に、
            // 1 要素ずつのスカラーロードから変更）。アラインメント成立
            // 根拠:
            //   - `crate::tile::TileConfig::validate`（tile.rs）が
            //     `staged=true` の構成に対し要求する `bk % 8 == 0`・
            //     `bn % (wn*8) == 0`（`wn >= 1` のため `bn % 8 == 0` を
            //     含意）という既存の 8 整除検査が、`TileConfig::VEC_WIDTH`
            //     （4）整除を数学的に包含する（`8 | x ⟹ 4 | x`）。専用の
            //     VEC_WIDTH 整除検査 variant は追加していない（`pub enum
            //     TileConfigError` への variant 追加が下流の網羅的
            //     `match` を破壊する P1 指摘・PR #672 codex-review を受け
            //     既存 variant で拒否できる現行契約を維持する方針へ変更）。
            //     この間接包含はテスト（tile.rs
            //     `validate_ok_implies_vec_width_divisibility`）で固定
            //     済み（イシュー #535）。この前提により A タイルの行長
            //     BK・B タイルの行長 BN はともに 4 の倍数であり、4 要素
            //     グループが行境界をまたぐことはない
            //   - `MetalGemm::dispatch_variant`（gemm.rs）が `SimdgroupTiled`
            //     向けに m/n/k を `crate::pad::pad8` で 8 の倍数へ実効
            //     次元パディング済みで渡す契約のため、`p0 = t*BK`・
            //     `col0 = tgid.x*BN` は常に 8 の倍数（4 要素境界）に揃い、
            //     device メモリ側の読み出し先頭オフセットも 4 要素（16
            //     バイト）境界に揃う（MTLBuffer 先頭はページ境界確保）
            //   - 共有メモリ側オフセット（`tile_b` の `BM*lda`）も 4 の倍数
            //     のため `threadgroup float4*` 再解釈も 16 バイト境界に揃う
            //     （`lda = BK+TGP_PAD` は BK が上記 8 整除検査からの間接
            //     包含で常に 4 の倍数、TGP_PAD（`TileConfig::pad`）も
            //     `TGP_PAD_ELEMS=4` で常に 4 の倍数〈`TileConfig::validate`
            //     が dispatch 前に検証〉のため常に 4 の倍数。書き込み先
            //     添字 `r*lda+kk`／`kk*ldb+c_` も同じ理由で常に 4 要素境界
            //     に揃う。イシュー #538）
            // `TileConfig::validate` の既存 8 整除検査が上記を dispatch
            // 前に fail-closed で拒否するため、将来 `CANDIDATES` に
            // BK/BN が 8 で割り切れない構成を追加しようとしても検証段階
            // で弾かれ本カーネルへ到達しない（防衛層。イシュー #535）。
            // それでも「グループ全 4 要素が in-bounds か」を本シェーダ側
            // でも明示判定し、境界グループは範囲外アドレスへ一切触れず
            // 要素単位のスカラー読み出し + 0 埋めへフォールバックする
            // （最適化を理由に手動境界チェックを省略しない。REQ-8・
            // `.claude/rules/coding-rust.md`「カーネル実装の境界検査」）。
            // 共有メモリへ格納される値は変更前のスカラーループとビット単位
            // で一致するため、以降の `simdgroup_load`／MMA 発行順・数値
            // 結果は不変（論理添字 r/kk/c_ の導出・境界判定は非パディング
            // 平坦添字のまま維持し、書き込み先のみパディング込みストライド
            // へ変更しているため。イシュー #538 計画「設計方針」節）。
            // パディング列（`lda-BK`／`ldb-BN` 分の隙間）自体は
            // `simdgroup_load` が一切読まない（各行の読み出しは
            // `kk..kk+8 ⊆ 0..BK` に収まる）ため 0 埋め不要。
            uint local_tid = simd_id * 32 + simd_lane;
            uint threads_total = WM * WN * 32;

            uint a_vecs = (BM * BK) / 4;
            if (TRANS_A) {
                // イシュー #1138: device 側 A は `[k, m]` 行優先（連続方向が
                // M）のため、ベクトル方向を K→M へ入れ替える（`tiled_at_*`
                // ヘルパは `tiled_b_*` と同型・M 方向を検査。本ファイル冒頭
                // ヘルパ群のコメント参照）。threadgroup タイルは
                // `BK×(BM+pad)`（行=K・列=M）で確保済み（上記 `a_tile_rows`）。
                if (UNROLL_LOAD_ENABLED) {
                    // イシュー #2110: 固定反復数 + full unroll 版（本体は else 側と同一）。
                    // 部分反復は `vi < a_vecs` ガードで維持する（省略しない）。
                    const uint A_ITERS = (a_vecs + threads_total - 1) / threads_total;
                    #pragma clang loop unroll(full)
                    for (uint it = 0; it < A_ITERS; it++) {
                        uint vi = local_tid + it * threads_total;
                        if (vi < a_vecs) {
                            uint idx = coop_load_flat_index(vi, BK, BM);
                            uint kk = idx / BM;
                            uint r = idx % BM;
                            uint dst_idx = kk * lda + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, r, BM);
                            uint global_row = row0 + r;
                            uint global_k = p0 + kk;
                            bool group_in_bounds = tiled_at_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                            if (group_in_bounds) {
                                device const float4* src = reinterpret_cast<device const float4*>(
                                    a + (size_t)global_k * (size_t)st.lda + (size_t)global_row);
                                threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                                *dst = *src;
                            } else {
                                for (uint e = 0; e < 4; e++) {
                                    uint global_row_e = global_row + e;
                                    tile_a[dst_idx + e] = tiled_at_elem_in_bounds(kk, bk_eff, global_row_e, global_k, dims)
                                        ? a[(size_t)global_k * (size_t)st.lda + (size_t)global_row_e]
                                        : 0.0f;
                                }
                            }
                        }
                    }
                } else {
                    for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                        uint idx = coop_load_flat_index(vi, BK, BM);
                        uint kk = idx / BM;
                        uint r = idx % BM;
                        uint dst_idx = kk * lda + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, r, BM);
                        uint global_row = row0 + r;
                        uint global_k = p0 + kk;
                        bool group_in_bounds = tiled_at_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                        if (group_in_bounds) {
                            device const float4* src = reinterpret_cast<device const float4*>(
                                a + (size_t)global_k * (size_t)st.lda + (size_t)global_row);
                            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                            *dst = *src;
                        } else {
                            for (uint e = 0; e < 4; e++) {
                                uint global_row_e = global_row + e;
                                tile_a[dst_idx + e] = tiled_at_elem_in_bounds(kk, bk_eff, global_row_e, global_k, dims)
                                    ? a[(size_t)global_k * (size_t)st.lda + (size_t)global_row_e]
                                    : 0.0f;
                            }
                        }
                    }
                }
            } else {
                if (UNROLL_LOAD_ENABLED) {
                    // イシュー #2110: 固定反復数 + full unroll 版（本体は else 側と同一）。
                    // 部分反復は `vi < a_vecs` ガードで維持する（省略しない）。
                    const uint A_ITERS = (a_vecs + threads_total - 1) / threads_total;
                    #pragma clang loop unroll(full)
                    for (uint it = 0; it < A_ITERS; it++) {
                        uint vi = local_tid + it * threads_total;
                        if (vi < a_vecs) {
                            uint idx = coop_load_flat_index(vi, BM, BK);
                            uint r = idx / BK;
                            uint kk = idx % BK;
                            // パディング込みの書き込み先添字（イシュー #1970: 列項
                            // kk を `COOP_SMEM_SWIZZLE >= 1` ゲートで swizzle）。
                            uint dst_idx = r * lda + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, r, kk, BK);
                            uint global_row = row0 + r;
                            uint global_k = p0 + kk;
                            bool group_in_bounds = tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                            if (group_in_bounds) {
                                device const float4* src = reinterpret_cast<device const float4*>(
                                    a + (size_t)global_row * (size_t)st.lda + (size_t)global_k);
                                threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                                *dst = *src;
                            } else {
                                for (uint e = 0; e < 4; e++) {
                                    uint kk_e = kk + e;
                                    uint global_k_e = global_k + e;
                                    tile_a[dst_idx + e] = tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)
                                        ? a[(size_t)global_row * (size_t)st.lda + (size_t)global_k_e]
                                        : 0.0f;
                                }
                            }
                        }
                    }
                } else {
                    for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                        uint idx = coop_load_flat_index(vi, BM, BK);
                        uint r = idx / BK;
                        uint kk = idx % BK;
                        // パディング込みの書き込み先添字（イシュー #1970: 列項
                        // kk を `COOP_SMEM_SWIZZLE >= 1` ゲートで swizzle）。
                        uint dst_idx = r * lda + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, r, kk, BK);
                        uint global_row = row0 + r;
                        uint global_k = p0 + kk;
                        bool group_in_bounds = tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                        if (group_in_bounds) {
                            device const float4* src = reinterpret_cast<device const float4*>(
                                a + (size_t)global_row * (size_t)st.lda + (size_t)global_k);
                            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                            *dst = *src;
                        } else {
                            for (uint e = 0; e < 4; e++) {
                                uint kk_e = kk + e;
                                uint global_k_e = global_k + e;
                                tile_a[dst_idx + e] = tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)
                                    ? a[(size_t)global_row * (size_t)st.lda + (size_t)global_k_e]
                                    : 0.0f;
                            }
                        }
                    }
                }
            }

            uint b_vecs = (BK * BN) / 4;
            if (TRANS_B) {
                // イシュー #1138: device 側 B は `[n, k]` 行優先（連続方向が
                // K）のため、ベクトル方向を N→K へ入れ替える（`tiled_bt_*`
                // ヘルパは `tiled_a_*` と同型・K 方向をベクトル判定）。
                // threadgroup タイルは `BN×(BK+pad)`（行=N・列=K）で確保済み。
                if (UNROLL_LOAD_ENABLED) {
                    // イシュー #2110: 固定反復数 + full unroll 版（本体は else 側と同一）。
                    // 部分反復は `vi < b_vecs` ガードで維持する（省略しない）。
                    const uint B_ITERS = (b_vecs + threads_total - 1) / threads_total;
                    #pragma clang loop unroll(full)
                    for (uint it = 0; it < B_ITERS; it++) {
                        uint vi = local_tid + it * threads_total;
                        if (vi < b_vecs) {
                            uint idx = coop_load_flat_index(vi, BN, BK);
                            uint c_ = idx / BK;
                            uint kk = idx % BK;
                            uint dst_idx = c_ * ldb + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, c_, kk, BK);
                            uint global_k = p0 + kk;
                            uint global_col = col0 + c_;
                            bool group_in_bounds = tiled_bt_group_in_bounds(kk, bk_eff, global_col, global_k, 4, dims);
                            if (group_in_bounds) {
                                device const float4* src = reinterpret_cast<device const float4*>(
                                    b + (size_t)global_col * (size_t)st.ldb + (size_t)global_k);
                                threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                                *dst = *src;
                            } else {
                                for (uint e = 0; e < 4; e++) {
                                    uint kk_e = kk + e;
                                    uint global_k_e = global_k + e;
                                    tile_b[dst_idx + e] = tiled_bt_elem_in_bounds(kk_e, bk_eff, global_col, global_k_e, dims)
                                        ? b[(size_t)global_col * (size_t)st.ldb + (size_t)global_k_e]
                                        : 0.0f;
                                }
                            }
                        }
                    }
                } else {
                    for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                        uint idx = coop_load_flat_index(vi, BN, BK);
                        uint c_ = idx / BK;
                        uint kk = idx % BK;
                        uint dst_idx = c_ * ldb + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, c_, kk, BK);
                        uint global_k = p0 + kk;
                        uint global_col = col0 + c_;
                        bool group_in_bounds = tiled_bt_group_in_bounds(kk, bk_eff, global_col, global_k, 4, dims);
                        if (group_in_bounds) {
                            device const float4* src = reinterpret_cast<device const float4*>(
                                b + (size_t)global_col * (size_t)st.ldb + (size_t)global_k);
                            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                            *dst = *src;
                        } else {
                            for (uint e = 0; e < 4; e++) {
                                uint kk_e = kk + e;
                                uint global_k_e = global_k + e;
                                tile_b[dst_idx + e] = tiled_bt_elem_in_bounds(kk_e, bk_eff, global_col, global_k_e, dims)
                                    ? b[(size_t)global_col * (size_t)st.ldb + (size_t)global_k_e]
                                    : 0.0f;
                            }
                        }
                    }
                }
            } else {
                if (UNROLL_LOAD_ENABLED) {
                    // イシュー #2110: 固定反復数 + full unroll 版（本体は else 側と同一）。
                    // 部分反復は `vi < b_vecs` ガードで維持する（省略しない）。
                    const uint B_ITERS = (b_vecs + threads_total - 1) / threads_total;
                    #pragma clang loop unroll(full)
                    for (uint it = 0; it < B_ITERS; it++) {
                        uint vi = local_tid + it * threads_total;
                        if (vi < b_vecs) {
                            uint idx = coop_load_flat_index(vi, BK, BN);
                            uint kk = idx / BN;
                            uint c_ = idx % BN;
                            // パディング込みの書き込み先添字（イシュー #1970: 列項
                            // c_ を `COOP_SMEM_SWIZZLE >= 2` ゲートで swizzle）。
                            uint dst_idx = kk * ldb + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, c_, BN);
                            uint global_k = p0 + kk;
                            uint global_col = col0 + c_;
                            bool group_in_bounds = tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 4, dims);
                            if (group_in_bounds) {
                                device const float4* src = reinterpret_cast<device const float4*>(
                                    b + (size_t)global_k * (size_t)st.ldb + (size_t)global_col);
                                threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                                *dst = *src;
                            } else {
                                for (uint e = 0; e < 4; e++) {
                                    uint c_e = c_ + e;
                                    uint global_col_e = global_col + e;
                                    tile_b[dst_idx + e] = tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)
                                        ? b[(size_t)global_k * (size_t)st.ldb + (size_t)global_col_e]
                                        : 0.0f;
                                }
                            }
                        }
                    }
                } else {
                    for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                        uint idx = coop_load_flat_index(vi, BK, BN);
                        uint kk = idx / BN;
                        uint c_ = idx % BN;
                        // パディング込みの書き込み先添字（イシュー #1970: 列項
                        // c_ を `COOP_SMEM_SWIZZLE >= 2` ゲートで swizzle）。
                        uint dst_idx = kk * ldb + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, c_, BN);
                        uint global_k = p0 + kk;
                        uint global_col = col0 + c_;
                        bool group_in_bounds = tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 4, dims);
                        if (group_in_bounds) {
                            device const float4* src = reinterpret_cast<device const float4*>(
                                b + (size_t)global_k * (size_t)st.ldb + (size_t)global_col);
                            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                            *dst = *src;
                        } else {
                            for (uint e = 0; e < 4; e++) {
                                uint c_e = c_ + e;
                                uint global_col_e = global_col + e;
                                tile_b[dst_idx + e] = tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)
                                    ? b[(size_t)global_k * (size_t)st.ldb + (size_t)global_col_e]
                                    : 0.0f;
                            }
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // フラグメントロード方式候補（イシュー #1293。本ファイル冒頭
            // FRAG_LOAD_KSTEPS 宣言のコメント参照）: staged 経路の kk ループを
            // ロード粒度で分岐する。`FRAG_LOAD_KSTEPS == 2`（K=2 段候補）では
            // 1 回の反復で 16 幅（8 幅 x 2）のフラグメントをまとめてロード
            // してから ks 昇順（= kk 昇順）で MMA を発行し、既定（`else` 側。
            // 従来の 8 幅単一フラグメント処理）はテキスト無変更のまま残す。
            // acc[r][c_] の K 方向累算オペランド列は ks/kk いずれの粒度でも
            // 値・昇順が不変のため、結果はビット単位で一致する（#536・#538・
            // #745 と同じ論法）。
            if (FRAG_LOAD_KSTEPS == 2) {
                simdgroup_float8x8 a_frag2[2][ACC_ROWS_CAP];
                simdgroup_float8x8 b_frag2[2][ACC_COLS_CAP];
                uint kk = 0;
                // 主ループ: 16 幅刻み（8 幅 x 2 段）でフラグメントを一括
                // ロードし、ks（0→1）昇順で MMA を発行する。
                for (; kk + 16 <= BK; kk += 16) {
                    for (uint ks = 0; ks < 2; ks++) {
                        uint kk_s = kk + ks * 8;
                        for (uint r = 0; r < acc_rows; r++) {
                            if (TRANS_A) {
                                simdgroup_load(a_frag2[ks][r], tile_a + (size_t)kk_s * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk_s, wm_idx * sub_bm + r * 8, BM), lda, ulong2(0), true);
                            } else {
                                simdgroup_load(a_frag2[ks][r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk_s, BK), lda);
                            }
                        }
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            if (TRANS_B) {
                                simdgroup_load(b_frag2[ks][c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, wn_idx * sub_bn + c_ * 8, kk_s, BK), ldb, ulong2(0), true);
                            } else {
                                simdgroup_load(b_frag2[ks][c_], tile_b + (size_t)kk_s * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk_s, wn_idx * sub_bn + c_ * 8, BN), ldb);
                            }
                        }
                    }
                    if (FINE_BARRIER_ENABLED) {
                        simdgroup_barrier(mem_flags::mem_none);
                    }
                    for (uint ks = 0; ks < 2; ks++) {
                        for (uint r = 0; r < acc_rows; r++) {
                            for (uint c_ = 0; c_ < acc_cols; c_++) {
                                simdgroup_multiply_accumulate(acc[r][c_], a_frag2[ks][r], b_frag2[ks][c_], acc[r][c_]);
                            }
                        }
                    }
                }
                // 端数ループ（BK が 16 の倍数でない残り 8 幅。単一フラグ
                // メント版。主ループと同じロード式・MMA 発行式で、K 方向
                // 累算オペランド列は不変）。
                for (; kk < BK; kk += 8) {
                    simdgroup_float8x8 a_frag[ACC_ROWS_CAP];
                    simdgroup_float8x8 b_frag[ACC_COLS_CAP];
                    for (uint r = 0; r < acc_rows; r++) {
                        if (TRANS_A) {
                            simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, wm_idx * sub_bm + r * 8, BM), lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk, BK), lda);
                        }
                    }
                    for (uint c_ = 0; c_ < acc_cols; c_++) {
                        if (TRANS_B) {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, wn_idx * sub_bn + c_ * 8, kk, BK), ldb, ulong2(0), true);
                        } else {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, wn_idx * sub_bn + c_ * 8, BN), ldb);
                        }
                    }
                    if (FINE_BARRIER_ENABLED) {
                        simdgroup_barrier(mem_flags::mem_none);
                    }
                    for (uint r = 0; r < acc_rows; r++) {
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                        }
                    }
                }
            } else if (FRAG_INTERLEAVE_ACTIVE) {
            // 交互配置 variant（イシュー #3211）: フラグメントロードの行・列を
            // `frag_*_base + i * FRAG_*_STEP`（8*WM／8*WN ストライド）にする。
            // 各 acc[r][c_] の K 方向オペランド列は現行と同一。unroll pragma は付けない。
            // 本ブロックを 4 スペース深くインデントしているのは、既定側の
            // `if (FINE_BARRIER_ENABLED)` 厳密一致 needle（インデント込み。
            // shader_source_evidence.rs）を既定側だけに当てるため。
                for (uint kk = 0; kk < BK; kk += 8) {
                    simdgroup_float8x8 a_frag[ACC_ROWS_CAP];
                    simdgroup_float8x8 b_frag[ACC_COLS_CAP];
                    for (uint r = 0; r < acc_rows; r++) {
                        uint a_row = frag_row_base + r * FRAG_ROW_STEP;
                        if (TRANS_A) {
                            simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, a_row, BM), lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_frag[r], tile_a + (size_t)a_row * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, a_row, kk, BK), lda);
                        }
                    }
                    for (uint c_ = 0; c_ < acc_cols; c_++) {
                        uint b_col_il = frag_col_base + c_ * FRAG_COL_STEP;
                        if (TRANS_B) {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)b_col_il * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, b_col_il, kk, BK), ldb, ulong2(0), true);
                        } else {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, b_col_il, BN), ldb);
                        }
                    }
                    if (FINE_BARRIER_ENABLED) {
                        simdgroup_barrier(mem_flags::mem_none);
                    }
                    for (uint r = 0; r < acc_rows; r++) {
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                        }
                    }
                } // FRAG_INTERLEAVE_ACTIVE の for(kk) 閉じ
            } else {
            for (uint kk = 0; kk < BK; kk += 8) {
                // フラグメントのレジスタ常駐化（イシュー #745）: kk ステップ
                // 先頭で A の acc_rows 個・B の acc_cols 個の simdgroup
                // フラグメントを一括ロードしてから TM×TN の外積 MMA を発行
                // する（MLX steel `mma.h` の tile_matmad 型構造。#487 診断
                // で確認した「アキュムレータは K 全域でレジスタ常駐済み・
                // 差分はフラグメントロード構造のみ」を踏まえた是正）。従来は
                // (r, ci) の内側ループで毎回 b_tile を再ロードしていたため
                // 1 kk ステップあたり threadgroup→register ロードが
                // TM + TM*TN 回発生していた（acc_rows=acc_cols=4 で
                // 4+16=20 回）。フラグメント配列へ先出しすることで
                // TM + TN 回（4+4=8 回）まで削減する。旧蛇行（serpentine）
                // 走査（#536）は b_tile 再ロードの局所性向上を狙った技法
                // だったが、本巻き上げにより再ロード自体が構造的に消滅する
                // ため効果の前提が失われ撤去し、MMA 発行順は行優先へ戻す
                // （direct-load 経路〈else 節〉はフラグメント再ロードが
                // 残るため #536 の蛇行走査を引き続き維持する）。
                // 各 acc[r][c_] の K 方向累算オペランド列（値・順序）は
                // ロードスケジューリングを変えても c_/r の訪問順によらず
                // 不変なため、結果はビット単位で従来と一致する（#536・#538
                // と同じ論法）。
                simdgroup_float8x8 a_frag[ACC_ROWS_CAP];
                simdgroup_float8x8 b_frag[ACC_COLS_CAP];
                // 条件付き loop unroll（イシュー #1282。本ファイル冒頭
                // UNROLL_ACC_ENABLED 宣言のコメント参照）: unroll 版・非
                // unroll 版のどちらも a_frag[r] への `simdgroup_load` を r
                // 昇順で行うだけで、演算オペランド列は不変。
                if (UNROLL_ACC_ENABLED) {
#pragma clang loop unroll(full)
                    for (uint r = 0; r < acc_rows; r++) {
                        // ストライドを BK ではなく lda（パディング込み）にする
                        // ことで、パディングにより実際にずれた行の先頭アドレス
                        // を正しく指す（イシュー #538）。
                        //
                        // イシュー #1138: `TRANS_A` の場合 threadgroup タイルは
                        // `BK×(BM+pad)`（行=K・列=M）で確保されているため、
                        // `simdgroup_load` の `transpose_matrix=true` で
                        // K×M ブロックを M×K へ転置して読み出す（自然読み出しの
                        // 8x8 ブロックは K 方向 8・M 方向 8 で、transpose 後に
                        // A_frag の期待するレイアウト〈M 方向行・K 方向列〉と
                        // 一致する。`docs/backend-metal-transpose-collapse-design.md`
                        // §2・本ファイル冒頭 TRANS_A 宣言のコメント参照）。
                        if (TRANS_A) {
                            simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, wm_idx * sub_bm + r * 8, BM), lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk, BK), lda);
                        }
                    }
                } else {
                    for (uint r = 0; r < acc_rows; r++) {
                        // ストライドを BK ではなく lda（パディング込み）にする
                        // ことで、パディングにより実際にずれた行の先頭アドレス
                        // を正しく指す（イシュー #538）。
                        //
                        // イシュー #1138: `TRANS_A` の場合 threadgroup タイルは
                        // `BK×(BM+pad)`（行=K・列=M）で確保されているため、
                        // `simdgroup_load` の `transpose_matrix=true` で
                        // K×M ブロックを M×K へ転置して読み出す（自然読み出しの
                        // 8x8 ブロックは K 方向 8・M 方向 8 で、transpose 後に
                        // A_frag の期待するレイアウト〈M 方向行・K 方向列〉と
                        // 一致する。`docs/backend-metal-transpose-collapse-design.md`
                        // §2・本ファイル冒頭 TRANS_A 宣言のコメント参照）。
                        if (TRANS_A) {
                            simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, wm_idx * sub_bm + r * 8, BM), lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk, BK), lda);
                        }
                    }
                }
                // 条件付き loop unroll（B フラグメントロード版。上記 A タイル
                // 側と同じ理屈）。
                if (UNROLL_ACC_ENABLED) {
#pragma clang loop unroll(full)
                    for (uint c_ = 0; c_ < acc_cols; c_++) {
                        // ストライドを BN ではなく ldb（パディング込み）にする
                        // （上記 A タイル側と同じ理由。イシュー #538）。
                        //
                        // イシュー #1138: `TRANS_B` の場合 threadgroup タイルは
                        // `BN×(BK+pad)`（行=N・列=K）で確保されているため、
                        // 自然読み出しの 8x8 ブロック（N 方向 8・K 方向 8）を
                        // `transpose_matrix=true` で K×N へ転置し B_frag の
                        // 期待するレイアウト（K 方向行・N 方向列）に一致させる。
                        if (TRANS_B) {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, wn_idx * sub_bn + c_ * 8, kk, BK), ldb, ulong2(0), true);
                        } else {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, wn_idx * sub_bn + c_ * 8, BN), ldb);
                        }
                    }
                } else {
                    for (uint c_ = 0; c_ < acc_cols; c_++) {
                        // ストライドを BN ではなく ldb（パディング込み）にする
                        // （上記 A タイル側と同じ理由。イシュー #538）。
                        //
                        // イシュー #1138: `TRANS_B` の場合 threadgroup タイルは
                        // `BN×(BK+pad)`（行=N・列=K）で確保されているため、
                        // 自然読み出しの 8x8 ブロック（N 方向 8・K 方向 8）を
                        // `transpose_matrix=true` で K×N へ転置し B_frag の
                        // 期待するレイアウト（K 方向行・N 方向列）に一致させる。
                        if (TRANS_B) {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, wn_idx * sub_bn + c_ * 8, kk, BK), ldb, ulong2(0), true);
                        } else {
                            simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, wn_idx * sub_bn + c_ * 8, BN), ldb);
                        }
                    }
                }
                // simdgroup 細粒度同期（イシュー #809・実験的機構。本ファイル
                // 冒頭 FINE_BARRIER_ENABLED 宣言のコメント参照）。フラグメント
                // ロード完了後・MMA 発行前に挿入する MLX steel `mma.h` 型の
                // フェンス。function constant による条件のためコンパイル時
                // 畳み込みで `false`（本番既定）時の実行時コストはない。
                if (FINE_BARRIER_ENABLED) {
                    simdgroup_barrier(mem_flags::mem_none);
                }
                // 条件付き loop unroll（staged MMA 発行版）: unroll 版・非
                // unroll 版のどちらも acc[r][c_] への `simdgroup_multiply_
                // accumulate` 発行を r/c_ 昇順で行うだけで、K 方向累算
                // オペランド列は不変（数値はビット単位で従来と一致する）。
                if (UNROLL_ACC_ENABLED) {
#pragma clang loop unroll(full)
                    for (uint r = 0; r < acc_rows; r++) {
#pragma clang loop unroll(full)
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                        }
                    }
                } else {
                    for (uint r = 0; r < acc_rows; r++) {
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                        }
                    }
                }
            } // else (FRAG_LOAD_KSTEPS != 2) の for(kk) 閉じ
            } // FRAG_LOAD_KSTEPS 分岐の閉じ

            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // 直接ロード: device メモリから simdgroup ごとに直接
            // `simdgroup_load` する（協調ロードの同期コストを避ける経路。
            // BK の倍数でない末尾タイルは 8 要素単位でのみ発行できるため
            // full な 8 の倍数分のみを直接ロードし、端数（bk_eff が 8 の
            // 倍数でない残り）は寄与させない。呼び出し元は
            // `crate::pad::pad8` で k を 8 の倍数へパディング済みの実効
            // 次元を渡す契約のため、通常この端数は発生しない
            // （`crate::gemm::MetalGemm::dispatch_auto` 参照）。
            // フラグメントロード方式候補（イシュー #1293。本ファイル冒頭
            // FRAG_LOAD_DEVICE_HOISTED 宣言のコメント参照）: direct-load
            // 経路（このブロック全体）を「device メモリから simdgroup
            // ごとに直接 `simdgroup_load` する」点は不変のまま、フラグ
            // メントのロード構造だけを切り替える。既定（`false`。`else`
            // 側）はテキスト無変更の legacy 経路（kk ごとに a_tile を
            // 1 回ロードし (r, ci) の内側ループで b_tile を毎回再ロード
            // する #536 蛇行走査版）。`true` では #745 の staged 経路と
            // 同型の「kk 先頭で A の acc_rows 個・B の acc_cols 個の
            // フラグメントを device メモリから直接一括ロードしてから
            // TM×TN の外積 MMA を発行する」構造（hoisting）を使う。
            //
            // K 方向の一括ロード幅は `FRAG_LOAD_KSTEPS`（本ファイル冒頭
            // 宣言参照）で 8/16 幅を切り替える。`kstep` 刻みで kk を進め、
            // 1 反復あたりの実段数 `ks_count`（1 または 2）を
            // `min(kstep, bk_full8 - kk) / 8` で動的に決めることで、
            // `FRAG_LOAD_KSTEPS == 2` かつ bk_full8 が 16 の倍数でない
            // 残り 8 幅（端数）も同一ループ内で ks_count=1 として処理する
            // （別の端数ループを持たないため、境界チェック文言の重複が
            // 生じない設計。`tests/shader_source_evidence.rs`
            // `gemm_simdgroup_tiled_source_retains_req8_boundary_guards_in_both_unroll_variants`
            // が出現数を機械検証する）。
            //
            // **境界チェック（REQ-8。省略禁止）**: `a_row < dims.m`・
            // `b_col < dims.n` の判定式は legacy 経路と綴りまで完全に
            // 同一のまま維持する。
            //
            // acc[r][c_] の K 方向累算オペランド列（値・kk 昇順。ks は
            // kk_s = kk + ks*8 の昇順で走査するため kk 昇順と一致する）は
            // ロード元・一括ロード数を変えても不変のため、結果はビット
            // 単位で一致する（#536・#538・#745 と同じ論法）。
            if (FRAG_LOAD_DEVICE_HOISTED) {
                uint bk_full8 = (bk_eff / 8) * 8;
                uint kstep = (FRAG_LOAD_KSTEPS == 2) ? 16u : 8u;
                for (uint kk = 0; kk < bk_full8; kk += kstep) {
                    uint ks_count = min(kstep, bk_full8 - kk) / 8;
                    simdgroup_float8x8 a_frag[2][ACC_ROWS_CAP];
                    simdgroup_float8x8 b_frag[2][ACC_COLS_CAP];
                    for (uint ks = 0; ks < ks_count; ks++) {
                        uint kk_s = kk + ks * 8;
                        for (uint r = 0; r < acc_rows; r++) {
                            uint a_row = sub_row0 + r * 8;
                            a_frag[ks][r] = simdgroup_float8x8(0.0f);
                            if (a_row < dims.m) {
                                if (TRANS_A) {
                                    simdgroup_load(a_frag[ks][r], a + (size_t)(p0 + kk_s) * (size_t)st.lda + (size_t)a_row, st.lda, ulong2(0), true);
                                } else {
                                    simdgroup_load(a_frag[ks][r], a + (size_t)a_row * (size_t)st.lda + (size_t)(p0 + kk_s), st.lda);
                                }
                            }
                        }
                        for (uint c_ = 0; c_ < acc_cols; c_++) {
                            uint b_col = sub_col0 + c_ * 8;
                            b_frag[ks][c_] = simdgroup_float8x8(0.0f);
                            if (b_col < dims.n) {
                                if (TRANS_B) {
                                    simdgroup_load(b_frag[ks][c_], b + (size_t)b_col * (size_t)st.ldb + (size_t)(p0 + kk_s), st.ldb, ulong2(0), true);
                                } else {
                                    simdgroup_load(b_frag[ks][c_], b + (size_t)(p0 + kk_s) * (size_t)st.ldb + (size_t)b_col, st.ldb);
                                }
                            }
                        }
                    }
                    if (FINE_BARRIER_ENABLED) {
                        simdgroup_barrier(mem_flags::mem_none);
                    }
                    for (uint ks = 0; ks < ks_count; ks++) {
                        for (uint r = 0; r < acc_rows; r++) {
                            for (uint c_ = 0; c_ < acc_cols; c_++) {
                                simdgroup_multiply_accumulate(acc[r][c_], a_frag[ks][r], b_frag[ks][c_], acc[r][c_]);
                            }
                        }
                    }
                }
            } else {
            uint bk_full8 = (bk_eff / 8) * 8;
            for (uint kk = 0; kk < bk_full8; kk += 8) {
            // 条件付き loop unroll（direct-load MMA 発行版。本ファイル冒頭
            // UNROLL_ACC_ENABLED 宣言のコメント参照）: unroll 版・非 unroll 版の
            // どちらも同じ蛇行走査順（#536）で acc[r][c_] への
            // simdgroup_multiply_accumulate を発行するだけで、K 方向累算
            // オペランド列は不変（数値はビット単位で従来と一致する）。
            if (UNROLL_ACC_ENABLED) {
            #pragma clang loop unroll(full)
                for (uint r = 0; r < acc_rows; r++) {
                    uint a_row = sub_row0 + r * 8;
                    // 境界チェック（REQ-8）: `dims.m` は `crate::pad::pad8`
                    // により常に 8 の倍数へ揃えられ、`a_row` も常に 8 の
                    // 倍数（`sub_row0`・`r*8` がいずれも 8 の倍数）のため、
                    // `a_row < dims.m` が成立すれば `a_row+8 <= dims.m` も
                    // 常に成立し、8 行分の読み出しが実効次元内に収まる
                    // ことが保証される。不成立時は 0 埋めタイルを使う
                    // （協調ロード経路の 0 埋めと同じ契約。レビュー指摘。
                    // #188 PR review）。
                    simdgroup_float8x8 a_tile = simdgroup_float8x8(0.0f);
                    if (a_row < dims.m) {
                        // イシュー #1138: `TRANS_A` の direct-load 経路は
                        // device 側 A（`[k, m]` 行優先、ld=`st.lda`）から
                        // `transpose_matrix=true` で 8x8 ブロックを転置
                        // 読み出しする（staged 経路のフラグメントロードと
                        // 同じ理屈）。
                        if (TRANS_A) {
                            simdgroup_load(a_tile, a + (size_t)(p0 + kk) * (size_t)st.lda + (size_t)a_row, st.lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_tile, a + (size_t)a_row * (size_t)st.lda + (size_t)(p0 + kk), st.lda);
                        }
                    }
#pragma clang loop unroll(full)
                    for (uint ci = 0; ci < acc_cols; ci++) {
                        // 蛇行（serpentine）走査: staged 経路と同じ理由・出典（#536）。
                        // c_ の訪問順を変えるだけで acc[r][c_] の累算オペランド列は
                        // 不変のため数値はビット単位で従来と一致する。
                        uint c_ = (r % 2 == 1) ? (acc_cols - 1 - ci) : ci;
                        uint b_col = sub_col0 + c_ * 8;
                        // 上記と同じ理屈（`dims.n` も pad8 済みで 8 の倍数、
                        // `b_col` も常に 8 の倍数）。
                        simdgroup_float8x8 b_tile = simdgroup_float8x8(0.0f);
                        if (b_col < dims.n) {
                            // イシュー #1138: `TRANS_B` の direct-load 経路は
                            // device 側 B（`[n, k]` 行優先、ld=`st.ldb`）から
                            // `transpose_matrix=true` で 8x8 ブロックを転置
                            // 読み出しする（A タイル側と同じ理屈）。
                            if (TRANS_B) {
                                simdgroup_load(b_tile, b + (size_t)b_col * (size_t)st.ldb + (size_t)(p0 + kk), st.ldb, ulong2(0), true);
                            } else {
                                simdgroup_load(b_tile, b + (size_t)(p0 + kk) * (size_t)st.ldb + (size_t)b_col, st.ldb);
                            }
                        }
                        simdgroup_multiply_accumulate(acc[r][c_], a_tile, b_tile, acc[r][c_]);
                    }
                }
            } else {
                for (uint r = 0; r < acc_rows; r++) {
                    uint a_row = sub_row0 + r * 8;
                    // 境界チェック（REQ-8）: `dims.m` は `crate::pad::pad8`
                    // により常に 8 の倍数へ揃えられ、`a_row` も常に 8 の
                    // 倍数（`sub_row0`・`r*8` がいずれも 8 の倍数）のため、
                    // `a_row < dims.m` が成立すれば `a_row+8 <= dims.m` も
                    // 常に成立し、8 行分の読み出しが実効次元内に収まる
                    // ことが保証される。不成立時は 0 埋めタイルを使う
                    // （協調ロード経路の 0 埋めと同じ契約。レビュー指摘。
                    // #188 PR review）。
                    simdgroup_float8x8 a_tile = simdgroup_float8x8(0.0f);
                    if (a_row < dims.m) {
                        // イシュー #1138: `TRANS_A` の direct-load 経路は
                        // device 側 A（`[k, m]` 行優先、ld=`st.lda`）から
                        // `transpose_matrix=true` で 8x8 ブロックを転置
                        // 読み出しする（staged 経路のフラグメントロードと
                        // 同じ理屈）。
                        if (TRANS_A) {
                            simdgroup_load(a_tile, a + (size_t)(p0 + kk) * (size_t)st.lda + (size_t)a_row, st.lda, ulong2(0), true);
                        } else {
                            simdgroup_load(a_tile, a + (size_t)a_row * (size_t)st.lda + (size_t)(p0 + kk), st.lda);
                        }
                    }
                    for (uint ci = 0; ci < acc_cols; ci++) {
                        // 蛇行（serpentine）走査: staged 経路と同じ理由・出典（#536）。
                        // c_ の訪問順を変えるだけで acc[r][c_] の累算オペランド列は
                        // 不変のため数値はビット単位で従来と一致する。
                        uint c_ = (r % 2 == 1) ? (acc_cols - 1 - ci) : ci;
                        uint b_col = sub_col0 + c_ * 8;
                        // 上記と同じ理屈（`dims.n` も pad8 済みで 8 の倍数、
                        // `b_col` も常に 8 の倍数）。
                        simdgroup_float8x8 b_tile = simdgroup_float8x8(0.0f);
                        if (b_col < dims.n) {
                            // イシュー #1138: `TRANS_B` の direct-load 経路は
                            // device 側 B（`[n, k]` 行優先、ld=`st.ldb`）から
                            // `transpose_matrix=true` で 8x8 ブロックを転置
                            // 読み出しする（A タイル側と同じ理屈）。
                            if (TRANS_B) {
                                simdgroup_load(b_tile, b + (size_t)b_col * (size_t)st.ldb + (size_t)(p0 + kk), st.ldb, ulong2(0), true);
                            } else {
                                simdgroup_load(b_tile, b + (size_t)(p0 + kk) * (size_t)st.ldb + (size_t)b_col, st.ldb);
                            }
                        }
                        simdgroup_multiply_accumulate(acc[r][c_], a_tile, b_tile, acc[r][c_]);
                    }
                }
            }
            } // else (FRAG_LOAD_DEVICE_HOISTED=false) の for(kk) 閉じ
            } // FRAG_LOAD_DEVICE_HOISTED 分岐の閉じ
        }
    }

    // ストア: サブブロック原点（`sub_row0`/`sub_col0`）が実効次元を超える
    // 8x8 タイルは書き込みをスキップする（REQ-8。ブロック端の手動境界
    // チェックを維持する。最適化を理由に省略しない）。条件付き loop
    // unroll（イシュー #1282。本ファイル冒頭 UNROLL_ACC_ENABLED 宣言の
    // コメント参照）: unroll 版・非 unroll 版のどちらも同じ境界チェック
    // 付き `simdgroup_store` を r/c_ 昇順で行うだけで、書き込み先・値は
    // 不変（数値はビット単位で従来と一致する）。
    if (FRAG_INTERLEAVE_ACTIVE) {
        // 交互配置 variant のストア（イシュー #3211）: 出力原点を
        // `frag_*_base + i * FRAG_*_STEP` から求める。REQ-8 の境界ガードは
        // 現行ストアと同じ形で維持する。
        for (uint r = 0; r < acc_rows; r++) {
            uint out_row = row0 + frag_row_base + r * FRAG_ROW_STEP;
            if (out_row >= dims.m) {
                continue;
            }
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                uint out_col = col0 + frag_col_base + c_ * FRAG_COL_STEP;
                if (out_col >= dims.n) {
                    continue;
                }
                simdgroup_store(acc[r][c_], c_out + (size_t)out_row * (size_t)dims.n + (size_t)out_col, dims.n);
            }
        }
    } else if (UNROLL_ACC_ENABLED) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < acc_rows; r++) {
            uint out_row = sub_row0 + r * 8;
            if (out_row >= dims.m) {
                continue;
            }
#pragma clang loop unroll(full)
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                uint out_col = sub_col0 + c_ * 8;
                if (out_col >= dims.n) {
                    continue;
                }
                simdgroup_store(acc[r][c_], c_out + (size_t)out_row * (size_t)dims.n + (size_t)out_col, dims.n);
            }
        }
    } else {
        for (uint r = 0; r < acc_rows; r++) {
            uint out_row = sub_row0 + r * 8;
            if (out_row >= dims.m) {
                continue;
            }
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                uint out_col = sub_col0 + c_ * 8;
                if (out_col >= dims.n) {
                    continue;
                }
                simdgroup_store(acc[r][c_], c_out + (size_t)out_row * (size_t)dims.n + (size_t)out_col, dims.n);
            }
        }
    }
}

// half 版タイル化 GEMM 本体（イシュー #796。協調ロードの 8 要素ベクトル化・
// エピローグのタイル粒度統合はイシュー #797 で実施済み）: `gemm_simdgroup_tiled`
// （f32 版・BM/BN/BK/WM/WN・協調ロード＋レジスタ常駐フラグメント構成）を
// half 入力へ移植する。既存 `gemm_simdgroup_f16`（1 threadgroup =
// 1 simdgroup = C の 8x8 タイル 1 つの非タイル化構造）が対 PyTorch MPS
// f16 で大きく劣後する主因（親イシュー #787）に対応する。
//
// **スコープ境界**: 協調ロードの 8 要素（128bit）ベクトル化と、エピローグの
// barrier 粒度をタイル単位からサブタイル全体単位へ統合する対応は #797 で
// 完了済み（USE_TGP_STAGING 分岐・エピローグ実装の各コメント参照）。動的
// タイル選択（`tile::select`/`dispatch_auto`）への統合・バックエンド間
// 数値一致回帰テストの拡張は #798、実機再計測・ベースライン更新は #799。
//
// **function constant の再利用**: `BM`/`BN`/`BK`/`WM`/`WN`/
// `USE_TGP_STAGING`/`TGP_PAD`/`SWIZZLE_ENABLED`（index 0〜7。本ファイル
// 上方の `gemm_simdgroup_tiled` 直前の宣言）はファイルスコープの
// `constant` 宣言のため、本カーネルも再宣言せずそのまま参照できる。
// `crate::pipeline::make_pipeline_with_constants` は `function_name` 引数
// （`"gemm_simdgroup_tiled_f16"`）を切り替えるだけで同じ `TileConfig` から
// 特殊化パイプラインを構築できるため、Rust 側の変更が最小で済む（イシュー
// #796 計画「Rust 側」節）。
//
// **型**: A/B のタイル型は `MM_T`（`simdgroup_half8x8`）、アキュムレータは
// `ACC_T`（`simdgroup_float8x8`。f32 累算）を `gemm_simdgroup_f16`
// （本ファイル上方）の typedef からそのまま再利用する。混在オーバーロード
// `simdgroup_multiply_accumulate(simdgroup_float8x8&, simdgroup_half8x8,
// simdgroup_half8x8, simdgroup_float8x8)` の実在・`simdgroup_store` が
// float→half 直接変換をサポートしない制約は #380 実機 spike で確定済み
// （`gemm_simdgroup_f16` 冒頭コメント参照）。
//
// **threadgroup 共有メモリのレイアウト**: 先頭に staged 経路の A タイル
// （BM×(BK+TGP_PAD)。half）・B タイル（BK×(BN+TGP_PAD)。half）、直後に
// エピローグ staging 領域（f32。WM*WN simdgroup 分、各 simdgroup が担当
// サブタイル全体〈(BM/WM)*(BN/WN) 要素〉分。イシュー #797 でタイル粒度へ
// 拡大。合計 BM*BN 要素）を続ける。`USE_TGP_STAGING=false`（direct-load
// 経路。フォールバック終端 `TileConfig::SINGLE_SIMDGROUP_8X8` を含む）
// ではタイル領域を確保しない（`crate::tile::TileConfig::shared_mem_bytes_f16`
// 参照）ため、エピローグ領域の先頭オフセットは `USE_TGP_STAGING` の値で
// 分岐して決める（`shared_mem` の実確保長は
// `TileConfig::shared_mem_bytes_f16().max(16)` を呼び出し元がエンコード時に
// 指定する契約。`crate::gemm::encode_dispatch_tiled_f16` 参照）。A タイル＋
// B タイルの要素数（half 単位）は BM/BK/BN がいずれも 8 の倍数・TGP_PAD が
// 0 または 4（`TileConfig::validate` が保証する不変条件）のため常に偶数
// であり、half 2 バイト単位で確保しても続くエピローグ領域は f32 4 バイト
// 境界に整合する（`reinterpret_cast<threadgroup float*>` で安全に参照できる
// 根拠。`TileConfig::shared_mem_bytes_f16` ドキュメントコメント参照）。
//
// **手動境界チェック（REQ-8。省略禁止）**: ブロック原点の早期 return・
// staged ロード時の要素単位 in-bounds 判定＋0 埋め・direct-load 時の
// 行/列ガード＋0 埋めタイル・エピローグ書き戻し時の要素単位 in-bounds
// 判定を、f32 版 `gemm_simdgroup_tiled`・`gemm_simdgroup_f16` と同じ設計で
// 維持する。バッファオフセットは `size_t` へ昇格してから乗算する
// （PR #246 Bugbot 指摘の系譜。両カーネルの既存コメント参照）。
//
// **数値契約**: `dims` は呼び出し元が `pad8` で 8 の倍数へ揃えた実効次元
// （`gemm_simdgroup_tiled` と同じ契約）。累算は f32・K 昇順で、CPU 参照
// （f32 累算 → 最後に 1 回だけ f16 丸め）・CUDA WMMA f16
// （`f32.f16.f16.f32`）との精度契約に整合する（`gemm_simdgroup_f16` 冒頭
// コメント参照）。
kernel void gemm_simdgroup_tiled_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    threadgroup half* shared_mem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // threadgroup ID スウィズル: `gemm_simdgroup_tiled`（f32 版）と同一の
    // 恒等/スウィズル変換（`SWIZZLE_ENABLED` 分岐・イシュー #540）。本番
    // 既定 `false` では `tid_y = tgid.y`・`tid_x = tgid.x`（恒等）になる
    // （同ファイル `gemm_simdgroup_tiled` コメント参照）。
    constexpr uint SWIZZLE_LOG = 2;
    constexpr uint SWIZZLE_TILE = 1u << SWIZZLE_LOG;
    uint tid_y = SWIZZLE_ENABLED ? ((tgid.y << SWIZZLE_LOG) + (tgid.x & (SWIZZLE_TILE - 1))) : tgid.y;
    uint tid_x = SWIZZLE_ENABLED ? (tgid.x >> SWIZZLE_LOG) : tgid.x;

    uint row0 = tid_y * BM;
    uint col0 = tid_x * BN;

    // REQ-8: ブロック全体が実効次元を完全に超える場合は早期 return する
    // （`gemm_simdgroup_tiled` と同一の判断根拠）。
    if (tiled_block_out_of_range(row0, col0, dims)) {
        return;
    }

    uint wm_idx = simd_id / WN;
    uint wn_idx = simd_id % WN;
    uint sub_bm = BM / WM;
    uint sub_bn = BN / WN;
    uint sub_row0 = row0 + wm_idx * sub_bm;
    uint sub_col0 = col0 + wn_idx * sub_bn;

    // `gemm_simdgroup_tiled`（f32 版）と同一の固定上限（`TileConfig::MAX_ACC`
    // と 1:1 対応。`TileConfig::validate` が dispatch 前に超過構成を拒否する
    // 契約も同一）。
    constexpr uint MAX_ACC = 8;
    uint acc_rows = sub_bm / 8;
    uint acc_cols = sub_bn / 8;
    ACC_T acc[MAX_ACC][MAX_ACC];
    for (uint r = 0; r < acc_rows; r++) {
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            acc[r][c_] = ACC_T(0.0f);
        }
    }

    uint lda = BK + TGP_PAD;
    uint ldb = BN + TGP_PAD;
    threadgroup half* tile_a = shared_mem;
    threadgroup half* tile_b = shared_mem + (size_t)BM * (size_t)lda;
    // エピローグ staging 領域の先頭オフセットは USE_TGP_STAGING で分岐する
    // （direct-load 経路では shared_mem にタイル領域が確保されないため。
    // 上方レイアウトコメント参照。`tile_a`/`tile_b` 自体は direct-load
    // 経路でも計算されるが、その経路ではポインタ演算のみで実際に読み書き
    // されることはない。f32 版 `gemm_simdgroup_tiled` の同名変数と同じ
    // パターン）。
    threadgroup float* stage = USE_TGP_STAGING
        ? reinterpret_cast<threadgroup float*>(tile_b + (size_t)BK * (size_t)ldb)
        : reinterpret_cast<threadgroup float*>(shared_mem);

    uint k_full_tiles = dims.k / BK;
    uint k_tail = dims.k - k_full_tiles * BK; // BK の倍数でない末尾（0 埋め扱い）
    uint k_tile_count = k_full_tiles + (k_tail > 0 ? 1 : 0);

    for (uint t = 0; t < k_tile_count; t++) {
        uint p0 = t * BK;
        // 末尾タイルが BK に満たない場合の有効幅（境界チェック。REQ-8）。
        uint bk_eff = min(BK, dims.k - p0);

        if (USE_TGP_STAGING) {
            // 協調ロード（8 要素ベクトル化。イシュー #797。f32 版
            // `gemm_simdgroup_tiled` の float4〈128bit・4 要素〉ベクトル
            // ロード〈#533/#538〉と同じ構造を half 8 要素幅〈128bit〉へ
            // 移植する: threadgroup 内の全スレッド（WM*WN*32 個）が
            // 8 要素グループ単位で A タイル（BM*BK 要素）・B タイル
            // （BK*BN 要素）を分担してロードする。
            //
            // **アラインメント成立根拠**（f32 版 float4 ロードのコメントと
            // 同型の論拠。VEC_WIDTH_F16=8 版）:
            //   - `dims.k`/`dims.n` は呼び出し元が `crate::pad::pad8` で
            //     8 の倍数へ実効次元パディング済みで渡す契約
            //     （`crate::gemm::MetalGemm::dispatch_auto` 参照）
            //   - `p0`/`col0` は BK・BN のタイル境界（`TileConfig::validate`
            //     が `bk % 8 == 0`・`bn % (wn*8) == 0` ⟹ `bn % 8 == 0` を
            //     dispatch 前に fail-closed 保証）のため常に 8 の倍数
            //   - よって device 側の読み出し先頭オフセットは常に 8 half
            //     要素（16 バイト）境界に揃う（MTLBuffer 先頭はページ
            //     境界確保）
            // これにより `device const float4*` へ再解釈した 128bit（half
            // 8 要素分のビット幅）一括ロードが安全に成立する（数値変換は
            // 発生しないビットコピー）。
            //
            // **threadgroup 側は 4 要素（8 バイト）境界までしか保証されない**:
            // `lda = BK + TGP_PAD`・`ldb = BN + TGP_PAD` の `TGP_PAD` は
            // half 4 要素（8 バイト）単位（`TileConfig::TGP_PAD_ELEMS=4`）
            // のため、書き込み先添字は 16 バイト境界を跨ぐ書き込み先へ
            // 整合しない。よって 128bit 単発 store ではなく
            // `as_type<half4>` で分解した **2 回の half4（8 バイト境界）
            // store** とする（TGP_PAD の 16 バイト境界化・occupancy 影響は
            // #799 の計測課題）。
            //
            // **境界チェック（REQ-8。省略禁止）**: グループ全 8 要素の
            // in-bounds を明示判定し、境界グループは範囲外アドレスへ一切
            // 触れず要素単位スカラー読み出し + 0 埋めへフォールバックする
            // （f32 版 float4 ロードと同じ二層防御。上記
            // `TileConfig::validate` の dispatch 前検査が構成レベルで、
            // 本判定が実行時の端数タイルレベルで、それぞれ担保する）。
            // 共有メモリへ格納される値は変更前スカラーループとビット単位で
            // 一致する（格納順・添字導出は不変、ロード命令幅のみ変更のため。
            // 以降の `simdgroup_load`／MMA 発行順も不変）。
            uint local_tid = simd_id * 32 + simd_lane;
            uint threads_total = WM * WN * 32;

            uint a_vecs = (BM * BK) / 8;
            for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                uint idx = vi * 8;
                uint r = idx / BK;
                uint kk = idx % BK;
                uint dst_idx = r * lda + kk; // パディング込みの書き込み先添字。
                uint global_row = row0 + r;
                uint global_k = p0 + kk;
                bool group_in_bounds = tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 8, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        a + (size_t)global_row * (size_t)dims.k + (size_t)global_k);
                    float4 v = *src; // half8 を float4（128bit）としてビットコピー。
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_a + dst_idx);
                    dst[0] = as_type<half4>(v.xy);
                    dst[1] = as_type<half4>(v.zw);
                } else {
                    for (uint e = 0; e < 8; e++) {
                        uint kk_e = kk + e;
                        uint global_k_e = global_k + e;
                        tile_a[dst_idx + e] = tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)
                            ? a[(size_t)global_row * (size_t)dims.k + (size_t)global_k_e]
                            : half(0.0h);
                    }
                }
            }

            uint b_vecs = (BK * BN) / 8;
            for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                uint idx = vi * 8;
                uint kk = idx / BN;
                uint c_ = idx % BN;
                uint dst_idx = kk * ldb + c_; // パディング込みの書き込み先添字。
                uint global_k = p0 + kk;
                uint global_col = col0 + c_;
                bool group_in_bounds = tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 8, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        b + (size_t)global_k * (size_t)dims.n + (size_t)global_col);
                    float4 v = *src;
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_b + dst_idx);
                    dst[0] = as_type<half4>(v.xy);
                    dst[1] = as_type<half4>(v.zw);
                } else {
                    for (uint e = 0; e < 8; e++) {
                        uint c_e = c_ + e;
                        uint global_col_e = global_col + e;
                        tile_b[dst_idx + e] = tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)
                            ? b[(size_t)global_k * (size_t)dims.n + (size_t)global_col_e]
                            : half(0.0h);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < BK; kk += 8) {
                // フラグメントのレジスタ常駐化（`gemm_simdgroup_tiled`
                // ・イシュー #745 と同じ構造。MLX steel `mma.h` の
                // tile_matmad 型）: kk ステップ先頭で A の acc_rows 個・
                // B の acc_cols 個の simdgroup フラグメントを一括ロードして
                // から TM×TN の外積 MMA を発行する。
                MM_T a_frag[MAX_ACC];
                MM_T b_frag[MAX_ACC];
                for (uint r = 0; r < acc_rows; r++) {
                    simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)kk, lda);
                }
                for (uint c_ = 0; c_ < acc_cols; c_++) {
                    simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)(wn_idx * sub_bn + c_ * 8), ldb);
                }
                for (uint r = 0; r < acc_rows; r++) {
                    for (uint c_ = 0; c_ < acc_cols; c_++) {
                        simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // 直接ロード: `gemm_simdgroup_tiled` の direct-load 経路と同一
            // 構造（蛇行〈serpentine〉走査・8 の倍数保証による境界チェック
            // 省略可の論拠も同一。f32 版コメント参照）。
            uint bk_full8 = (bk_eff / 8) * 8;
            for (uint kk = 0; kk < bk_full8; kk += 8) {
                for (uint r = 0; r < acc_rows; r++) {
                    uint a_row = sub_row0 + r * 8;
                    MM_T a_tile = MM_T(0.0h);
                    if (a_row < dims.m) {
                        simdgroup_load(a_tile, a + (size_t)a_row * (size_t)dims.k + (size_t)(p0 + kk), dims.k);
                    }
                    for (uint ci = 0; ci < acc_cols; ci++) {
                        uint c_ = (r % 2 == 1) ? (acc_cols - 1 - ci) : ci;
                        uint b_col = sub_col0 + c_ * 8;
                        MM_T b_tile = MM_T(0.0h);
                        if (b_col < dims.n) {
                            simdgroup_load(b_tile, b + (size_t)(p0 + kk) * (size_t)dims.n + (size_t)b_col, dims.n);
                        }
                        simdgroup_multiply_accumulate(acc[r][c_], a_tile, b_tile, acc[r][c_]);
                    }
                }
            }
        }
    }

    // エピローグ（3 段・タイル粒度統合。イシュー #797。#380 で確定した
    // 変種 B〈f32 のまま staging → 最後に 1 回だけ half 変換〉を維持し
    // つつ、barrier 粒度のみをタイル単位からサブタイル全体単位へ統合する）:
    // `simdgroup_store(simdgroup_float8x8, device half*)` はコンパイル不可
    // （#380 spike で確認済み）なため、まず各 simdgroup 専用の staging
    // スラブ（`sub_bm*sub_bn` 要素。担当サブタイル全体分）へ全 acc タイルを
    // f32 のまま一括 store し、`simdgroup_barrier` で 1 回だけ同期してから
    // 32 レーンがサブタイル全体を half へ変換して `c` へ書き戻す。
    //
    // #796 時点は acc タイル（8x8）1 個ごとに store→barrier→書き戻し→
    // barrier を回しており、barrier が 1 simdgroup あたり
    // `2 * acc_rows * acc_cols` 回発生していた。各 simdgroup は自スラブの
    // みを読み書きするため他 simdgroup との競合はなく、サブタイル全体を
    // 一括 store してから読み出す構成に変えても正しさは変わらない
    // （store→barrier→読み出しの順序自体は不変。read-after-write の
    // 依存関係は 1 回の barrier で満たされる）。よって barrier は
    // 1 simdgroup あたり 1 回まで削減できる（書き戻し後に次の store が
    // 続かないため trailing barrier も不要。自 simdgroup 内の同期で足りる
    // ため `threadgroup_barrier` も不要）。
    threadgroup float* my_stage = stage + simd_id * (sub_bm * sub_bn);
    for (uint r = 0; r < acc_rows; r++) {
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            // ストライドを `sub_bn`（担当サブタイルの列幅）にすることで、
            // acc タイル群をサブタイル内の正しい位置へ隙間なく配置する。
            simdgroup_store(acc[r][c_], my_stage + (size_t)(r * 8) * (size_t)sub_bn + (size_t)(c_ * 8), sub_bn);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // REQ-8: 要素単位の境界チェック（`out_row`/`out_col` が実効次元を
    // 超える要素への書き込みをスキップする）を維持する。タイル原点の
    // 早期 continue は不要（staging はローカル領域で安全に読み書きできる。
    // 実効次元外への書き込みは本判定で完全に代替される）。
    for (uint i = simd_lane; i < sub_bm * sub_bn; i += 32u) {
        uint rr = i / sub_bn;
        uint cc = i % sub_bn;
        uint out_row = sub_row0 + rr;
        uint out_col = sub_col0 + cc;
        if (out_row < dims.m && out_col < dims.n) {
            c[(size_t)out_row * (size_t)dims.n + (size_t)out_col] = (half)my_stage[i];
        }
    }
}

// half フラグメント／f32 累算タイル化候補カーネル（イシュー #1369・親 #1368
// E9）: 入出力は `gemm_simdgroup_tiled`（f32 版）と同じ `device const
// float*`/`device float*` のまま、K ループの simdgroup フラグメント型のみ
// `MM_T`（`simdgroup_half8x8`。#380/#796 で確定した typedef を再利用）へ
// 差し替え、アキュムレータは `ACC_T`（`simdgroup_float8x8`。f32 累算）を
// 維持する。E9 の狙い（half MMA による ALU スループット向上）を、
// f16 専用ストレージへ移行せず f32 API 形状のまま検証するための候補
// カーネルであり、**`tile::select`／`dispatch_auto`／`MetalBackendOps::
// gemm` へは結線しない**（`docs/perf/metal-gemm-hfrag-candidate.md` §2）。
//
// **スコープ境界（本カーネルが実装する範囲）**:
//   - staged 経路（協調ロード）のみ。direct-load（`USE_TGP_STAGING=false`）
//     は実装しない。`crate::gemm::MetalGemm::pipeline_for_tile_hfrag` が
//     `crate::tile::fallback_chain` 巡回中 `staged=false` の候補を拒否する
//     （`SINGLE_SIMDGROUP_8X8` を含む）ことが唯一の防御であり、本カーネル
//     自体は `USE_TGP_STAGING` を参照しない（誤って `false` で呼ばれても
//     C を書かないまま return する安全側の分岐を持たない代わりに、
//     Rust 側検証を通過しない限り到達しない契約。実装計画§2.1参照）
//   - `TRANS_A`/`TRANS_B`（NT/TN/TT）: `gemm_simdgroup_tiled`（f32 版・
//     イシュー #1138）の協調ロード分岐・転置 `simdgroup_load` 分岐を
//     そのまま踏襲する
//   - `TILE_CLASS`/`FRAG_LOAD_DEVICE_HOISTED`/`FRAG_LOAD_KSTEPS`/
//     `COOP_LOAD_LAYOUT`/`UNROLL_ACC_ENABLED` は一切参照しない（no-op
//     契約。`crate::gemm::MetalGemm::pipeline_for_tile_hfrag` は常に既定値
//     ／`0`／`false` を渡す。他の実験的ゲートと同じ扱い）。`region`
//     （buffer 5）は f32 版とシグネチャを揃えるためだけに受け取り、本体
//     では読まない（呼び出し元は常に dispatch grid 全体を渡す契約。
//     実装計画§2.1参照）
//
// **threadgroup 共有メモリのレイアウト**: A タイル（`TRANS_A` なら
// `BK×(BM+pad)`、そうでなければ `BM×(BK+pad)`。half）・B タイル
// （`TRANS_B` なら `BN×(BK+pad)`、そうでなければ `BK×(BN+pad)`。half）の
// 2 領域のみ（`crate::tile::TileConfig::shared_mem_bytes_hfrag_for` が
// 同じ式でバイト数を計算する）。出力は `device float*` のため
// `gemm_simdgroup_tiled_f16` のようなエピローグ f32 staging 領域は不要
// （`simdgroup_store` を直接 `c` へ書ける。f32 版 `gemm_simdgroup_tiled`
// の非 staging エピローグと同一）。
//
// **協調ロード（float→half 変換。イシュー #1369）**: `gemm_simdgroup_tiled`
// （f32 版）の float4（128bit・4 要素）ベクトルロードと同じグループ幅・
// 同じアラインメント成立根拠（`TileConfig::validate` の 8 整除検査が
// `VEC_WIDTH`（4）整除を間接包含。本ファイル冒頭 `gemm_simdgroup_tiled`
// のコメント参照）を使い、device 側から f32 4 要素を読み出した直後に
// `half4(float4)`（要素ごと round-to-nearest-even 変換。Metal Shading
// Language 仕様。`half::f16::from_f32` と同じ丸めモード）で half4 へ変換し、
// threadgroup half4（8 バイト）へ 1 回で store する（`gemm_simdgroup_tiled_f16`
// の half→half ビットコピー 2 分割 store とは異なり、ここは値変換を伴う
// ため分割不要な単一 half4 store で足りる）。
//
// **手動境界チェック（REQ-8。省略禁止）**: ブロック原点の早期 return・
// 協調ロードの group/elem in-bounds 判定＋0 埋め・エピローグの要素単位
// 境界チェックを、f32 版 `gemm_simdgroup_tiled`・`gemm_simdgroup_tiled_f16`
// と同じ設計で維持する。バッファオフセットは `size_t` へ昇格してから
// 乗算する（PR #246 Bugbot 指摘の系譜。両カーネルの既存コメント参照）。
//
// **数値契約**: `dims` は呼び出し元が `pad8` で 8 の倍数へ揃えた実効次元
// （`gemm_simdgroup_tiled` と同じ契約）。入力 f32 を half（RTE）へ丸めて
// から K 昇順で f32 累算する。**f32 参照実装（`matmul_reference_fma`）
// との厳密ゼロ fail 一致は契約外**（half 丸め入力を経由するため。CUDA
// TF32 経路と同じ性質）。REQ-2 の「Tensor Core 経路の受け入れ判定方式」
// （形状別判定。厳密判定が成立する形状は厳密、それ以外は実測ベースライン
// 非後退方式）の対象とする（`docs/perf/metal-gemm-hfrag-candidate.md`
// §4/§5）。half 丸め済み入力に対する f32 FMA 参照との比較は統一複合判定
// （相対誤差 1e-3 未満 または絶対誤差 1e-5 未満）で一致するべき正しさ
// ゲート（`tests/gemm_hfrag_parity.rs` 参照）。
kernel void gemm_simdgroup_tiled_hfrag(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant TileClassRegion& region [[buffer(5)]],
    threadgroup half* shared_mem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // `region`（buffer 5）は f32 版 `gemm_simdgroup_tiled` とシグネチャを
    // 揃えるためだけの引数で、タイルクラス分割用の function constant は
    // 一切参照しないため読まない（上方コメント「スコープ境界」参照）。
    (void)region;

    // threadgroup ID スウィズル: f32 版・f16 版と同一の恒等/スウィズル
    // 変換（`SWIZZLE_ENABLED`。イシュー #540）。
    constexpr uint SWIZZLE_LOG = 2;
    constexpr uint SWIZZLE_TILE = 1u << SWIZZLE_LOG;
    uint tid_y = SWIZZLE_ENABLED ? ((tgid.y << SWIZZLE_LOG) + (tgid.x & (SWIZZLE_TILE - 1))) : tgid.y;
    uint tid_x = SWIZZLE_ENABLED ? (tgid.x >> SWIZZLE_LOG) : tgid.x;

    uint row0 = tid_y * BM;
    uint col0 = tid_x * BN;

    // REQ-8: ブロック全体が実効次元を完全に超える場合は早期 return する。
    if (tiled_block_out_of_range(row0, col0, dims)) {
        return;
    }

    uint wm_idx = simd_id / WN;
    uint wn_idx = simd_id % WN;
    uint sub_bm = BM / WM;
    uint sub_bn = BN / WN;
    uint sub_row0 = row0 + wm_idx * sub_bm;
    uint sub_col0 = col0 + wn_idx * sub_bn;

    // `gemm_simdgroup_tiled`／`gemm_simdgroup_tiled_f16` と同一の固定上限
    // （`TileConfig::MAX_ACC` と 1:1 対応。`TileConfig::validate` が
    // dispatch 前に超過構成を拒否する契約も同一）。
    constexpr uint MAX_ACC = 8;
    uint acc_rows = sub_bm / 8;
    uint acc_cols = sub_bn / 8;
    ACC_T acc[MAX_ACC][MAX_ACC];
    for (uint r = 0; r < acc_rows; r++) {
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            acc[r][c_] = ACC_T(0.0f);
        }
    }

    // threadgroup 共有メモリ上のタイルオフセット（`TGP_PAD` パディング込み。
    // イシュー #538）。`TRANS_A`/`TRANS_B` の物理配置切替は f32 版
    // `gemm_simdgroup_tiled`（イシュー #1138）と同一のため、以下 2 行
    // （NN 既定値）・分岐は `tests/shader_source_evidence.rs` が f32 版と
    // 同型のテキストとして固定する。
    uint lda = BK + TGP_PAD;
    uint ldb = BN + TGP_PAD;
    if (TRANS_A) {
        lda = BM + TGP_PAD;
    }
    if (TRANS_B) {
        ldb = BK + TGP_PAD;
    }
    uint a_tile_rows = TRANS_A ? BK : BM;
    threadgroup half* tile_a = shared_mem;
    threadgroup half* tile_b = shared_mem + (size_t)a_tile_rows * (size_t)lda;

    uint k_full_tiles = dims.k / BK;
    uint k_tail = dims.k - k_full_tiles * BK; // BK の倍数でない末尾（0 埋め扱い）
    uint k_tile_count = k_full_tiles + (k_tail > 0 ? 1 : 0);

    for (uint t = 0; t < k_tile_count; t++) {
        uint p0 = t * BK;
        // 末尾タイルが BK に満たない場合の有効幅（境界チェック。REQ-8）。
        uint bk_eff = min(BK, dims.k - p0);

        // 協調ロード（float4 ベクトルロード→ half4 変換→ 1 回 store。
        // 上方カーネルコメント「協調ロード」節参照）。アラインメント成立
        // 根拠は f32 版 `gemm_simdgroup_tiled` と同一（`VEC_WIDTH=4` の
        // 8 整除間接包含。本ファイル冒頭 `gemm_simdgroup_tiled` のコメント
        // 参照）。**境界チェック（REQ-8。省略禁止）**: グループ全 4 要素が
        // in-bounds か明示判定し、境界グループは範囲外アドレスへ一切
        // 触れず要素単位のスカラー読み出し＋0 埋めへフォールバックする。
        uint local_tid = simd_id * 32 + simd_lane;
        uint threads_total = WM * WN * 32;

        uint a_vecs = (BM * BK) / 4;
        if (TRANS_A) {
            // イシュー #1138 と同じ理屈: device 側 A は `[k, m]` 行優先の
            // ため、ベクトル方向を K→M へ入れ替える（`tiled_at_*` ヘルパ）。
            for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                uint idx = vi * 4;
                uint kk = idx / BM;
                uint r = idx % BM;
                uint dst_idx = kk * lda + r;
                uint global_row = row0 + r;
                uint global_k = p0 + kk;
                bool group_in_bounds = tiled_at_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        a + (size_t)global_k * (size_t)st.lda + (size_t)global_row);
                    float4 v = *src;
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_a + dst_idx);
                    *dst = half4(v);
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint global_row_e = global_row + e;
                        tile_a[dst_idx + e] = tiled_at_elem_in_bounds(kk, bk_eff, global_row_e, global_k, dims)
                            ? half(a[(size_t)global_k * (size_t)st.lda + (size_t)global_row_e])
                            : half(0.0h);
                    }
                }
            }
        } else {
            for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                uint idx = vi * 4;
                uint r = idx / BK;
                uint kk = idx % BK;
                uint dst_idx = r * lda + kk;
                uint global_row = row0 + r;
                uint global_k = p0 + kk;
                bool group_in_bounds = tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        a + (size_t)global_row * (size_t)st.lda + (size_t)global_k);
                    float4 v = *src;
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_a + dst_idx);
                    *dst = half4(v);
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint kk_e = kk + e;
                        uint global_k_e = global_k + e;
                        tile_a[dst_idx + e] = tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)
                            ? half(a[(size_t)global_row * (size_t)st.lda + (size_t)global_k_e])
                            : half(0.0h);
                    }
                }
            }
        }

        uint b_vecs = (BK * BN) / 4;
        if (TRANS_B) {
            // イシュー #1138 と同じ理屈: device 側 B は `[n, k]` 行優先の
            // ため、ベクトル方向を N→K へ入れ替える（`tiled_bt_*` ヘルパ）。
            for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                uint idx = vi * 4;
                uint c_ = idx / BK;
                uint kk = idx % BK;
                uint dst_idx = c_ * ldb + kk;
                uint global_k = p0 + kk;
                uint global_col = col0 + c_;
                bool group_in_bounds = tiled_bt_group_in_bounds(kk, bk_eff, global_col, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        b + (size_t)global_col * (size_t)st.ldb + (size_t)global_k);
                    float4 v = *src;
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_b + dst_idx);
                    *dst = half4(v);
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint kk_e = kk + e;
                        uint global_k_e = global_k + e;
                        tile_b[dst_idx + e] = tiled_bt_elem_in_bounds(kk_e, bk_eff, global_col, global_k_e, dims)
                            ? half(b[(size_t)global_col * (size_t)st.ldb + (size_t)global_k_e])
                            : half(0.0h);
                    }
                }
            }
        } else {
            for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                uint idx = vi * 4;
                uint kk = idx / BN;
                uint c_ = idx % BN;
                uint dst_idx = kk * ldb + c_;
                uint global_k = p0 + kk;
                uint global_col = col0 + c_;
                bool group_in_bounds = tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        b + (size_t)global_k * (size_t)st.ldb + (size_t)global_col);
                    float4 v = *src;
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tile_b + dst_idx);
                    *dst = half4(v);
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint c_e = c_ + e;
                        uint global_col_e = global_col + e;
                        tile_b[dst_idx + e] = tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)
                            ? half(b[(size_t)global_k * (size_t)st.ldb + (size_t)global_col_e])
                            : half(0.0h);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // K ループ本体: kk 先頭で A の acc_rows 個・B の acc_cols 個の
        // half フラグメントを一括ロードしてから TM×TN の外積 MMA を
        // 発行する（`gemm_simdgroup_tiled`／`gemm_simdgroup_tiled_f16` の
        // レジスタ常駐フラグメント構造〈イシュー #745〉と同型。16 幅一括
        // ロード方式候補は参照しない — 本カーネルのスコープ境界〈上方
        // コメント参照〉）。
        for (uint kk = 0; kk < BK; kk += 8) {
            MM_T a_frag[MAX_ACC];
            MM_T b_frag[MAX_ACC];
            for (uint r = 0; r < acc_rows; r++) {
                if (TRANS_A) {
                    simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)(wm_idx * sub_bm + r * 8), lda, ulong2(0), true);
                } else {
                    simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)kk, lda);
                }
            }
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                if (TRANS_B) {
                    simdgroup_load(b_frag[c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)kk, ldb, ulong2(0), true);
                } else {
                    simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)(wn_idx * sub_bn + c_ * 8), ldb);
                }
            }
            for (uint r = 0; r < acc_rows; r++) {
                for (uint c_ = 0; c_ < acc_cols; c_++) {
                    simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // エピローグ: 出力が `device float*` のため `gemm_simdgroup_tiled_f16`
    // のような f32 staging 領域は不要（f32 版 `gemm_simdgroup_tiled` の
    // 非 staging エピローグと同一）。REQ-8: サブブロック原点が実効次元を
    // 超える 8x8 タイルは書き込みをスキップする（省略禁止）。
    for (uint r = 0; r < acc_rows; r++) {
        uint out_row = sub_row0 + r * 8;
        if (out_row >= dims.m) {
            continue;
        }
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            uint out_col = sub_col0 + c_ * 8;
            if (out_col >= dims.n) {
                continue;
            }
            simdgroup_store(acc[r][c_], c + (size_t)out_row * (size_t)dims.n + (size_t)out_col, dims.n);
        }
    }
}

// split-K パス 2（縮約。イシュー #1474）: `gemm_simdgroup_tiled`
// （`SPLIT_K_ENABLED=true`）がパーティション別スクラッチ `c_split`
// （`partitions` 枚の M×N f32 プレーン）へ書いた部分和を、パーティション
// 昇順の固定順序で逐次加算し `c`（M×N）へ書く。`atomic` は使わず
// スレッドごとに独立した 1 要素（`row`,`col`）を担当するため、実行順に
// 依存しない決定的な結果になる（`crate::gemm::MetalGemm::
// dispatch_split_k*` が `dispatch_sync` の同一クロージャ内でパス 1 →
// パス 2 を発行し、`computeCommandEncoder()`〈serial〉により両パスの
// 実行順序を保証する）。f32 固定で蓄積する（`docs/backend-metal-splitk-
// decision.md` §2 の設計方針。half 蓄積はしない）。
kernel void gemm_splitk_reduce(
    device const float* c_split [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant Dims& dims [[buffer(2)]],
    constant SplitKParams& sk [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    // REQ-8: 縮約 grid（`ceil(n/16) x ceil(m/16)` threadgroup）は端で
    // 実効次元をはみ出しうるため手動境界チェックで弾く（省略しない）。
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    size_t idx = (size_t)row * (size_t)dims.n + (size_t)col;
    size_t plane = (size_t)dims.m * (size_t)dims.n;
    // パーティション昇順の固定順序で直列加算する（`docs/cuda-streamk-
    // decision.md` が指摘した fixup 非決定性と同種の懸念を、順序を
    // 固定することで解消する設計。#1358 の固定順序 fixup と同じ論法）。
    // Neumaier 改良版 Kahan 補償和を使う: K が大きい形状ほど
    // `k_per_partition` が増え各パーティション部分和の絶対値が大きくなる
    // ため、単純な逐次加算では丸め誤差が蓄積し REQ-2 統一複合判定
    // （相対誤差 1e-3 未満または絶対誤差 1e-5 未満）を割り込みうる
    // （実機実測で `(32,32,8192)` NN が単純加算では fail_count=1/1024 で
    // 不成立と確認済み）。`coding-rust.md` の正規化統計 f64 アキュムレータ
    // 方針と同種の考え方を f32 補償和として適用する（Metal は `double`
    // 非対応のため f64 化はできないが、補償項 `comp` で桁落ちを補正する）。
    float acc = 0.0f;
    float comp = 0.0f;
    for (uint p = 0; p < sk.partitions; p++) {
        float term = c_split[(size_t)p * plane + idx];
        float t = acc + term;
        // `t` が非有限（有限入力の overflow による `inf`／`NaN` 入力の伝播）
        // の場合、Neumaier 補正項の計算（`acc - t` 等）が `inf - inf` 等で
        // 補正自体が `NaN` になり、有限の `acc + term` なら `+inf` になる
        // はずの結果を `NaN` へ変えてしまう（PR #1496 codex-review 指摘。
        // classic 経路〈単純な逐次 FMA 加算〉は同じ有限入力 overflow で
        // `+inf` を返すため、この分岐がないと split-K だけ異なる値を返す
        // 数値契約違反になる）。非有限区間では補正を適用せず naive 加算と
        // 同じ挙動（`acc` をそのまま伝播）にすることで両経路を揃える。
        if (isfinite(t)) {
            if (fabs(acc) >= fabs(term)) {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
        }
        acc = t;
    }
    c[idx] = acc + comp;
}

// bias 勾配（`Op::LinearResident` の VJP における `g` の行方向和。
// `reduce_to_shape` の rank-2→rank-1 特殊ケース）を GPU 側で計算し、
// d_weight と同一の encode-only 書き込みで staging へ直接書く
// （イシュー #1566）。
//
// **数値方式（2026-09-12 ユーザー承認 A・PR #1659 codex-review 是正の
// 最終形）**: `.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64`
// アキュムレータで統一する」規約（イシュー #1102・PR #1120）に従う。
// Metal は `double` 型非対応のため `f64` そのものは使えないが、本
// カーネルは **IEEE 754 binary64 の逐次加算（最近接偶数丸め）を 64bit
// 整数演算でソフトウェアエミュレート**する（`bias_f64_widen`／
// `bias_f64_add`／`bias_f64_narrow`。本カーネル直前に定義）。演算列は
// ホスト参照実装 `crates/autodiff/src/eval.rs::reduce_bias_grad_rows`
// （および `crates/backend-metal/src/layout.rs::
// reduce_bias_grad_rows_host`）の「`acc: f64 = 0.0` から index 順に
// `acc += f64::from(x)`、最後に 1 回 `acc as f32`」と同一であり、
// 結果は **bit 完全一致**する（NaN のみ payload がハードウェア依存
// のため quiet NaN へ正規化し、クラス一致で比較する）。weight 勾配
// （`gemm_fp32_strict_into`）と同じ bit 一致契約であり、REQ-2 統一
// 複合判定の閾値・`backend_cpu::parity` の定数は無変更。
//
// **f32 のみの補償和を採らなかった理由（PR #1659 codex-review P1）**:
// 当初は Neumaier 改良版 Kahan 補償和（＋中間 overflow 回避のための
// 2 のべき乗 scale）で「`f64` 相当」を狙ったが、f32 の 24bit 仮数＋
// 補償項 1 語では `[2^48, 2^24, 1, -2^48, -2^24]`（ホスト `f64` 逐次和
// は `1`）のような相殺列で補償項自体が丸め落ち、ホストと一致しない。
// 判定契約側を緩める（理論上界・条件付き REQ-2 判定）案はレビューで
// 受け入れられず、`f64` の加算そのものを再現する本方式へ置き換えた。
// 経緯は `docs/backend-metal-command-batching-design.md` §10.10〜§10.14。
//
// **ホスト側の逐語モデル**: `crates/backend-metal/src/soft_f64.rs`
// （`widen_f32_bits`／`add_f64_bits`／`narrow_f64_bits`）が本ファイルの
// `bias_f64_*` と 1 対 1 対応し、Rust の `f64` 実演算と `to_bits` で
// 一致することをユニットテスト（Linux 実行可能）で網羅検証する。
// 本ファイルを変更した場合は同モジュールも追従させること。実機での
// カーネル出力 bit 一致は `tests/gemm_fp32_strict_into_parity.rs`・
// `tests/gemm_bias_grad_reduce_bit_match.rs`（`#[ignore]`）で確認する。
//
// **64bit 整数（`ulong`／`long`）の可用性**: Apple Silicon（本リポの
// Metal 実機 M4 Max・Apple9 ファミリ）で実行時コンパイル可能なことを
// 確認済み。64 以上のシフトは MSL で未定義動作のため、桁合わせ・
// subnormal 化の経路は必ず分岐で除外してから shift する（ホスト側
// `soft_f64.rs` と同じ構造）。
//
// `m == 1` は加算を経由せず直接コピーする（PR #1659 codex-review P2
// 是正。`reduce_to_shape` は既に `1` の軸を縮約しないため `-0.0` 等の
// 符号付きゼロが保持される。上記ホスト 2 関数と同じ特殊扱いをカーネル
// 側にも実装する。`f32` の直接コピーなのでエミュレーションの対象外）。
//
// `crate::gemm::BiasGradReduceParams`（repr(C)）とレイアウトを一致
// させる（4 × uint32 = 16 バイト）。`m`/`n`/`b_ld`/`b_transposed` は
// `crate::layout::MatrixLayout` から構築する（`b_offset`／
// `bias_offset` はここに含めず、呼び出し元が `setBuffer:offset:` の
// バイトオフセットとして渡す。`crate::gemm::
// encode_dispatch_bias_grad_reduce` doc 参照）。
struct BiasGradReduceParams {
    uint m;
    uint n;
    uint b_ld;
    uint b_transposed;
};

// ---- IEEE 754 binary64 逐次加算のソフトウェアエミュレーション ----
// `crates/backend-metal/src/soft_f64.rs` の逐語移植（`u64`→`ulong`・
// `u32`→`uint`・`leading_zeros()`→`clz()`。`gemm_bias_grad_reduce_f32`
// 冒頭コメント「ホスト側の逐語モデル」参照）。定数は同モジュールの
// `F64_*`／`F32_*` と同値。

#define BIAS_F64_SIGN      0x8000000000000000ul
#define BIAS_F64_EXP_MASK  0x7FFul
#define BIAS_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define BIAS_F64_QNAN      0x7FF8000000000000ul
#define BIAS_F64_INF       0x7FF0000000000000ul
#define BIAS_F32_QNAN      0x7FC00000u
#define BIAS_F32_INF       0x7F800000u

// 64bit leading zero count を 32bit `clz` 2 回で構成する（`clz(0u) == 32`
// は MSL 仕様で定義済み。`soft_f64::clz64` と同一構造）。
inline uint bias_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`。
inline ulong bias_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? BIAS_F64_QNAN : (sign | BIAS_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & BIAS_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` と同一手順（特殊値 → ガード 3 bit 付き桁合わせ
// → 加減算 → 正規化 → 丸め）。
inline ulong bias_f64_add(ulong a, ulong b) {
    ulong sa = a & BIAS_F64_SIGN;
    ulong sb = b & BIAS_F64_SIGN;
    ulong ea = (a >> 52) & BIAS_F64_EXP_MASK;
    ulong eb = (b >> 52) & BIAS_F64_EXP_MASK;
    ulong fa = a & BIAS_F64_FRAC_MASK;
    ulong fb = b & BIAS_F64_FRAC_MASK;

    if (ea == BIAS_F64_EXP_MASK || eb == BIAS_F64_EXP_MASK) {
        bool a_nan = (ea == BIAS_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == BIAS_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return BIAS_F64_QNAN;
        }
        if (ea == BIAS_F64_EXP_MASK && eb == BIAS_F64_EXP_MASK) {
            return (sa == sb) ? a : BIAS_F64_QNAN;
        }
        return (ea == BIAS_F64_EXP_MASK) ? a : b;
    }
    bool a_zero = (ea == 0ul) && (fa == 0ul);
    bool b_zero = (eb == 0ul) && (fb == 0ul);
    if (a_zero && b_zero) {
        return sa & sb;
    }
    if (a_zero) {
        return b;
    }
    if (b_zero) {
        return a;
    }

    ulong ma = (ea == 0ul) ? fa : (fa | (1ul << 52));
    ulong ea_eff = (ea == 0ul) ? 1ul : ea;
    ulong mb = (eb == 0ul) ? fb : (fb | (1ul << 52));
    ulong eb_eff = (eb == 0ul) ? 1ul : eb;
    // `|a| >= |b|` に揃える（指数・仮数の辞書順比較）。
    if (ea_eff < eb_eff || (ea_eff == eb_eff && ma < mb)) {
        ulong t;
        t = ma; ma = mb; mb = t;
        t = ea_eff; ea_eff = eb_eff; eb_eff = t;
        t = sa; sa = sb; sb = t;
    }
    ma <<= 3;
    mb <<= 3;
    // 桁合わせ。64 以上のシフトは UB のため sticky のみへ縮退させる。
    ulong d = ea_eff - eb_eff;
    if (d >= 64ul) {
        mb = (mb != 0ul) ? 1ul : 0ul;
    } else if (d > 0ul) {
        ulong lost = mb & ((1ul << d) - 1ul);
        mb = (mb >> d) | ((lost != 0ul) ? 1ul : 0ul);
    }

    ulong e = ea_eff;
    ulong m;
    if (sa == sb) {
        m = ma + mb;
        if (m >= (1ul << 56)) {
            ulong lost = m & 1ul;
            m = (m >> 1) | lost;
            e += 1ul;
        }
    } else {
        m = ma - mb;
        if (m == 0ul) {
            // 完全相殺は最近接丸めでは `+0`。
            return 0ul;
        }
        ulong sh = (ulong)bias_clz64(m);
        sh = (sh >= 8ul) ? (sh - 8ul) : 0ul;
        if (sh > e - 1ul) {
            sh = e - 1ul;
        }
        m <<= sh;
        e -= sh;
    }

    ulong r = m & 7ul;
    m >>= 3;
    if (r > 4ul || (r == 4ul && (m & 1ul) == 1ul)) {
        m += 1ul;
    }
    if (m >= (1ul << 53)) {
        m >>= 1;
        e += 1ul;
    }
    ulong exp_field = (m >= (1ul << 52)) ? e : 0ul;
    if (exp_field >= BIAS_F64_EXP_MASK) {
        return sa | BIAS_F64_INF;
    }
    return sa | (exp_field << 52) | (m & BIAS_F64_FRAC_MASK);
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・underflow は f32
// subnormal／`±0`。NaN は quiet NaN へ正規化）。`soft_f64::narrow_f64_bits`。
inline uint bias_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & BIAS_F64_EXP_MASK;
    ulong f = bits & BIAS_F64_FRAC_MASK;
    if (e == BIAS_F64_EXP_MASK) {
        return (f != 0ul) ? BIAS_F32_QNAN : (sign | BIAS_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | BIAS_F32_INF;
    }
    long extra = (ef <= 0l) ? (1l - ef) : 0l;
    long shift_l = 29l + extra;
    if (shift_l >= 54l) {
        return sign;
    }
    uint shift = (uint)shift_l;
    ulong q0 = m >> shift;
    ulong rem = m & ((1ul << shift) - 1ul);
    ulong halfway = 1ul << (shift - 1u);
    ulong q = q0;
    if (rem > halfway || (rem == halfway && (q0 & 1ul) == 1ul)) {
        q += 1ul;
    }
    uint exp_field = (ef <= 0l) ? 0u : (uint)ef;
    if (ef <= 0l) {
        if (q >= (1ul << 23)) {
            exp_field = 1u;
            q -= (1ul << 23);
        }
    } else {
        if (q >= (1ul << 24)) {
            q >>= 1;
            exp_field += 1u;
        }
        q -= (1ul << 23);
    }
    if (exp_field >= 255u) {
        return sign | BIAS_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}
kernel void gemm_bias_grad_reduce_f32(
    device const float* g [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant BiasGradReduceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    // REQ-8: grid は `ceil(n/64)` threadgroup（64 スレッド/グループ）
    // のため端で `n` をはみ出しうる（手動境界チェックを省略しない）。
    if (gid >= p.n) {
        return;
    }
    // `crate::layout::MatrixLayout` の添字式と一致させる契約
    // （`layout.rs` モジュール冒頭 doc「添字式」）: 転置 view
    // （`b_transposed == 1`）は `data[col * ld + row]`、非転置は
    // `data[row * ld + col]`。
    if (p.m == 1) {
        // `m == 1` は直接コピーし `0.0f` へ加算しない（PR #1659
        // codex-review P2 是正。`crate::layout::
        // reduce_bias_grad_rows_host` doc の「`rows == 1` は直接
        // コピー」と同じ理由。`grad::reduce_to_shape` は既に `1` の
        // 軸を縮約しないため `-0.0` 等の符号付きゼロが保持される）。
        size_t idx = p.b_transposed
            ? (size_t)gid * (size_t)p.b_ld
            : (size_t)gid;
        out[gid] = g[idx];
        return;
    }
    // binary64 逐次加算のソフトウェアエミュレーション（本カーネル冒頭
    // コメント「数値方式」）: `acc = +0.0`（f64）から index 順に加算し、
    // 最後に 1 回だけ f32 へ丸める。ホスト参照実装と bit 完全一致。
    ulong acc = 0ul;
    for (uint row = 0; row < p.m; row++) {
        size_t idx = p.b_transposed
            ? (size_t)gid * (size_t)p.b_ld + (size_t)row
            : (size_t)row * (size_t)p.b_ld + (size_t)gid;
        acc = bias_f64_add(acc, bias_f64_widen(as_type<uint>(g[idx])));
    }
    out[gid] = as_type<float>(bias_f64_narrow(acc));
}

// thread_elements() 方式 BlockMMA 候補カーネル（イシュー #1693・親 #1586）:
// candle・MLX steel（`mlx/backend/metal/kernels/steel/gemm/mma.h::
// BaseMMAFrag<T,8,8>`）が採用する「`simdgroup_float8x8::thread_elements()`
// （MSL 標準 API）でレーンごとにフラグメント要素を直接読み書きする」
// BlockMMA 方式を、本番 `gemm_simdgroup_tiled`（上方。`simdgroup_load`/
// `simdgroup_store` がレーン→要素対応を隠蔽する）に対する opt-in 候補と
// して追加する。本番へは一切結線しない（`crate::tile::MMA_FRAG_LOAD` の
// 既定 `SimdgroupLoad` では `crate::gemm::MetalGemm::pipeline_for_tile`
// が本カーネルへ到達しない。`crate::gemm::MetalGemm::
// new_with_mma_frag_load(_, ThreadElements)` 経由でのみ、`pipeline_for_tile`
// の `mma_frag_load == ThreadElements` 分岐から参照される）。
//
// **スコープ境界（本カーネルが実装しない事項）**: direct-load
// （`USE_TGP_STAGING=false`）経路・`TILE_CLASS`（タイルクラス分割）・
// `SPLIT_K_ENABLED`（split-K）・`FRAG_LOAD_DEVICE_HOISTED`/
// `FRAG_LOAD_KSTEPS`（フラグメントロード方式候補）・`COOP_LOAD_LAYOUT`
// 以外の協調ロードレイアウト・`UNROLL_ACC_ENABLED`/`FINE_BARRIER_ENABLED`。
// これらの function constant は本カーネル本体から一切参照しない
// （`crate::gemm::MetalGemm::pipeline_for_tile` の `ThreadElements`
// 分岐が非 staged 候補・`TileClass::Edge`/`Interior` を fail-closed で
// 拒否する契約と対応）。
// `region`/`sk` 引数はシグネチャを `gemm_simdgroup_tiled` と完全一致させ
// `crate::gemm::encode_dispatch_tiled`（既存の記録・ディスパッチ関数）を
// 無変更で再利用するために残すが、本体では一切参照しない（`(void)` で
// 明示）。
//
// **レーン座標**: `crate::tile::thread_elements_coord`（Rust 側モデル・
// 全単射を単体テストで固定）と同じ式（MLX `BaseMMAFrag<T,8,8>::
// get_coord` 一次情報）。各レーンは 8×8 フラグメントの同一行の連続 2 要素
// `(fm, fn)`・`(fm, fn+1)` を担当する。
//
// **協調ロード・境界チェック（REQ-8）**: 本番 staged 経路（上方
// `gemm_simdgroup_tiled` の `if (staging_active) { ... }` ブロック）と
// 逐語同一（float4 ベクトルロード・9 境界ヘルパによる要素単位 0 埋め
// フォールバックを一切変更しない）。フラグメント構築・MMA 発行・
// エピローグのみ `thread_elements()` 方式に置き換える。
//
// **数値契約**: 正式な受け入れ判定は REQ-2 統一複合判定（parity
// self-test。`tests/gemm_te_parity.rs`）。演算オペランド列（r/c_ 昇順・
// kk 昇順の `simdgroup_multiply_accumulate` 発行順）・共有メモリへ格納
// する値は本番 staged 経路と完全に同一のため、レーン→要素レイアウトが
// 実機で `thread_elements_coord` モデルと一致する限り出力は本番と bit
// 同一になる見込みだが、レーン→要素対応自体は MSL 仕様上
// implementation-defined（`docs/backend-metal-morton-mapping-decision.md`）
// のため実機検証（レイアウト probe。本ファイル末尾
// `simdgroup_thread_elements_layout_probe`）で確認する。
//
// **性能実測・本番結線・split-K 対応等は行わない**（兄弟イシュー #1694
// のスコープ。`docs/perf/metal-gemm-thread-elements-candidate.md`）。
kernel void gemm_simdgroup_tiled_te(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant TileClassRegion& region [[buffer(5)]],
    constant SplitKParams& sk [[buffer(6)]],
    threadgroup float* shared_mem [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // 本候補は TileClass 分割・split-K 経路のいずれも実装しない
    // （上方カーネル説明コメント「スコープ境界」参照）。シグネチャ一致の
    // ための引数だが本体では未参照。
    (void)region;
    (void)sk;

    constexpr uint SWIZZLE_LOG = 2;
    constexpr uint SWIZZLE_TILE = 1u << SWIZZLE_LOG;
    uint tid_y = SWIZZLE_ENABLED ? ((tgid.y << SWIZZLE_LOG) + (tgid.x & (SWIZZLE_TILE - 1))) : tgid.y;
    uint tid_x = SWIZZLE_ENABLED ? (tgid.x >> SWIZZLE_LOG) : tgid.x;

    uint row0 = tid_y * BM;
    uint col0 = tid_x * BN;
    if (tiled_block_out_of_range(row0, col0, dims)) {
        return;
    }

    uint wm_idx = simd_id / WN;
    uint wn_idx = simd_id % WN;
    uint sub_bm = BM / WM;
    uint sub_bn = BN / WN;
    uint sub_row0 = row0 + wm_idx * sub_bm;
    uint sub_col0 = col0 + wn_idx * sub_bn;

    // レーン座標（`crate::tile::thread_elements_coord` と同一式。
    // カーネル冒頭コメント「レーン座標」参照）: t（K タイル）ループ・
    // r/c_ 走査に依らず simd_lane のみで決まるため 1 回だけ計算する。
    uint qid = simd_lane / 4;
    uint fm = (qid & 4) + ((simd_lane / 2) % 4);
    uint fn = (qid & 2) * 2 + (simd_lane % 2) * 2;

    constexpr uint MAX_ACC = 8;
    uint acc_rows = sub_bm / 8;
    uint acc_cols = sub_bn / 8;
    simdgroup_float8x8 acc[MAX_ACC][MAX_ACC];
    for (uint r = 0; r < acc_rows; r++) {
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            acc[r][c_] = simdgroup_float8x8(0.0f);
        }
    }

    uint lda = BK + TGP_PAD;
    uint ldb = BN + TGP_PAD;
    if (TRANS_A) {
        lda = BM + TGP_PAD;
    }
    if (TRANS_B) {
        ldb = BK + TGP_PAD;
    }
    uint a_tile_rows = TRANS_A ? BK : BM;
    threadgroup float* tile_a = shared_mem;
    threadgroup float* tile_b = shared_mem + (size_t)a_tile_rows * (size_t)lda;

    uint k_full_tiles = dims.k / BK;
    uint k_tail = dims.k - k_full_tiles * BK;
    uint k_tile_count = k_full_tiles + (k_tail > 0 ? 1 : 0);

    for (uint t = 0; t < k_tile_count; t++) {
        uint p0 = t * BK;
        uint bk_eff = min(BK, dims.k - p0);

        // 協調ロード（`gemm_simdgroup_tiled` 本番 staged 経路の逐語
        // コピー。REQ-8 境界チェック・0 埋めフォールバックを一切変更
        // しない。上方カーネルの同名ブロックのコメント参照）。
        uint local_tid = simd_id * 32 + simd_lane;
        uint threads_total = WM * WN * 32;

        uint a_vecs = (BM * BK) / 4;
        if (TRANS_A) {
            for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                uint idx = coop_load_flat_index(vi, BK, BM);
                uint kk = idx / BM;
                uint r = idx % BM;
                uint dst_idx = kk * lda + r;
                uint global_row = row0 + r;
                uint global_k = p0 + kk;
                bool group_in_bounds = tiled_at_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        a + (size_t)global_k * (size_t)st.lda + (size_t)global_row);
                    threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                    *dst = *src;
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint global_row_e = global_row + e;
                        tile_a[dst_idx + e] = tiled_at_elem_in_bounds(kk, bk_eff, global_row_e, global_k, dims)
                            ? a[(size_t)global_k * (size_t)st.lda + (size_t)global_row_e]
                            : 0.0f;
                    }
                }
            }
        } else {
            for (uint vi = local_tid; vi < a_vecs; vi += threads_total) {
                uint idx = coop_load_flat_index(vi, BM, BK);
                uint r = idx / BK;
                uint kk = idx % BK;
                uint dst_idx = r * lda + kk;
                uint global_row = row0 + r;
                uint global_k = p0 + kk;
                bool group_in_bounds = tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        a + (size_t)global_row * (size_t)st.lda + (size_t)global_k);
                    threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_a + dst_idx);
                    *dst = *src;
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint kk_e = kk + e;
                        uint global_k_e = global_k + e;
                        tile_a[dst_idx + e] = tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)
                            ? a[(size_t)global_row * (size_t)st.lda + (size_t)global_k_e]
                            : 0.0f;
                    }
                }
            }
        }

        uint b_vecs = (BK * BN) / 4;
        if (TRANS_B) {
            for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                uint idx = coop_load_flat_index(vi, BN, BK);
                uint c_ = idx / BK;
                uint kk = idx % BK;
                uint dst_idx = c_ * ldb + kk;
                uint global_k = p0 + kk;
                uint global_col = col0 + c_;
                bool group_in_bounds = tiled_bt_group_in_bounds(kk, bk_eff, global_col, global_k, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        b + (size_t)global_col * (size_t)st.ldb + (size_t)global_k);
                    threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                    *dst = *src;
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint kk_e = kk + e;
                        uint global_k_e = global_k + e;
                        tile_b[dst_idx + e] = tiled_bt_elem_in_bounds(kk_e, bk_eff, global_col, global_k_e, dims)
                            ? b[(size_t)global_col * (size_t)st.ldb + (size_t)global_k_e]
                            : 0.0f;
                    }
                }
            }
        } else {
            for (uint vi = local_tid; vi < b_vecs; vi += threads_total) {
                uint idx = coop_load_flat_index(vi, BK, BN);
                uint kk = idx / BN;
                uint c_ = idx % BN;
                uint dst_idx = kk * ldb + c_;
                uint global_k = p0 + kk;
                uint global_col = col0 + c_;
                bool group_in_bounds = tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 4, dims);
                if (group_in_bounds) {
                    device const float4* src = reinterpret_cast<device const float4*>(
                        b + (size_t)global_k * (size_t)st.ldb + (size_t)global_col);
                    threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tile_b + dst_idx);
                    *dst = *src;
                } else {
                    for (uint e = 0; e < 4; e++) {
                        uint c_e = c_ + e;
                        uint global_col_e = global_col + e;
                        tile_b[dst_idx + e] = tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)
                            ? b[(size_t)global_k * (size_t)st.ldb + (size_t)global_col_e]
                            : 0.0f;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // thread_elements() 方式 kk ループ（本カーネルの核心。イシュー
        // #1693）: `simdgroup_load` の代わりに MSL 標準 API
        // `simdgroup_float8x8::thread_elements()` で各レーンがフラグメント
        // 要素 2 個を直接読み書きする。オペランド列（r/c_ 昇順・kk 昇順の
        // `simdgroup_multiply_accumulate` 発行順）は本番 staged 経路と同一。
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a_frag[MAX_ACC];
            simdgroup_float8x8 b_frag[MAX_ACC];
            for (uint r = 0; r < acc_rows; r++) {
                uint ar0 = wm_idx * sub_bm + r * 8;
                float v0;
                float v1;
                if (TRANS_A) {
                    v0 = tile_a[(size_t)(kk + fn) * (size_t)lda + (size_t)(ar0 + fm)];
                    v1 = tile_a[(size_t)(kk + fn + 1) * (size_t)lda + (size_t)(ar0 + fm)];
                } else {
                    v0 = tile_a[(size_t)(ar0 + fm) * (size_t)lda + (size_t)(kk + fn)];
                    v1 = tile_a[(size_t)(ar0 + fm) * (size_t)lda + (size_t)(kk + fn + 1)];
                }
                a_frag[r].thread_elements()[0] = v0;
                a_frag[r].thread_elements()[1] = v1;
            }
            for (uint c_ = 0; c_ < acc_cols; c_++) {
                uint bc0 = wn_idx * sub_bn + c_ * 8;
                float v0;
                float v1;
                if (TRANS_B) {
                    v0 = tile_b[(size_t)(bc0 + fn) * (size_t)ldb + (size_t)(kk + fm)];
                    v1 = tile_b[(size_t)(bc0 + fn + 1) * (size_t)ldb + (size_t)(kk + fm)];
                } else {
                    v0 = tile_b[(size_t)(kk + fm) * (size_t)ldb + (size_t)(bc0 + fn)];
                    v1 = tile_b[(size_t)(kk + fm) * (size_t)ldb + (size_t)(bc0 + fn + 1)];
                }
                b_frag[c_].thread_elements()[0] = v0;
                b_frag[c_].thread_elements()[1] = v1;
            }
            for (uint r = 0; r < acc_rows; r++) {
                for (uint c_ = 0; c_ < acc_cols; c_++) {
                    simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // エピローグ: `thread_elements()` で要素単位に読み出し、本番 staged
    // 経路と同じ手動境界チェック（REQ-8。最適化を理由に省略しない）で
    // c へストアする（`row < dims.m && col < dims.n` の要素単位判定）。
    for (uint r = 0; r < acc_rows; r++) {
        uint out_row = sub_row0 + r * 8 + fm;
        for (uint c_ = 0; c_ < acc_cols; c_++) {
            uint out_col = sub_col0 + c_ * 8 + fn;
            if (out_row < dims.m && out_col < dims.n) {
                c[(size_t)out_row * (size_t)dims.n + (size_t)out_col] = acc[r][c_].thread_elements()[0];
            }
            if (out_row < dims.m && out_col + 1 < dims.n) {
                c[(size_t)out_row * (size_t)dims.n + (size_t)out_col + (size_t)1] = acc[r][c_].thread_elements()[1];
            }
        }
    }
}

// thread_elements() レイアウト probe カーネル（イシュー #1693）: 実機の
// レーン→要素対応が `crate::tile::thread_elements_coord`（MLX
// `BaseMMAFrag<T,8,8>::get_coord` と同じ式）と一致するかを単独で検証する
// 診断専用カーネル。`crate::gemm::MetalGemm::diag_probe_thread_elements_
// layout`（`#[cfg(test)]` 限定）からのみ参照する。src は 0..63 の行優先
// 8×8 行列（`simdgroup_load` で読み込み）で、各レーンが担当する 2 要素を
// `out[lane*2]`/`out[lane*2+1]` へ書く。実機 `#[ignore]`
// `te_layout_probe_matches_model` が `out[lane*2+e] == fm*8+fn+e` を
// 検証する（不一致はレーン対応の実機仕様差異を示す。緩和目的の判定では
// ない）。
kernel void simdgroup_thread_elements_layout_probe(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& out_len [[buffer(2)]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    simdgroup_float8x8 m;
    simdgroup_load(m, src, 8);
    if (simd_lane < 32 && simd_lane * 2 + 1 < out_len) {
        out[simd_lane * 2] = m.thread_elements()[0];
        out[simd_lane * 2 + 1] = m.thread_elements()[1];
    }
}

// イシュー #4892: `gemm_tiled_bias_act`（bias なし・act なし）を、バッチ軸 `(n, g)` を grid の z に
// 載せて 1 dispatch にしたもの。各出力要素の K 方向は `gemm_tiled_bias_act` と同じ TILE 順の
// `fma` 累積で、結果は 1 GEMM ごとの dispatch と bit 一致する。手動境界チェック（REQ-8）も同じ。
// z は threadgroup 内で一様（depth 1）なので、barrier より前の早期 return は分岐不一致にならない。
kernel void gemm_tiled_strided_batched(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[TILE][TILE];
    threadgroup float tile_b[TILE][TILE];
    if (gid.z >= bb.batch_count) {
        return;
    }

    uint z = bb.batch_base + gid.z;
    size_t ni = (size_t)(z / bb.groups);
    size_t gi = (size_t)(z % bb.groups);
    device const float* a_z = a + ni * (size_t)bb.a_sn + gi * (size_t)bb.a_sg;
    device const float* b_z = b + ni * (size_t)bb.b_sn + gi * (size_t)bb.b_sg;
    device float* c_z = c + ni * (size_t)bb.c_sn + gi * (size_t)bb.c_sg;

    uint m = dims.m, n = dims.n, k = dims.k;
    uint row = gid.y, col = gid.x;
    float acc = 0.0;

    uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);
    for (uint t = 0; t < num_tiles; t++) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;

        tile_a[lid.y][lid.x] = (row < m && a_col < k)
            ? (st.trans_a != 0
                   ? a_z[(size_t)a_col * (size_t)st.lda + (size_t)row]
                   : a_z[(size_t)row * (size_t)st.lda + (size_t)a_col])
            : 0.0;
        tile_b[lid.y][lid.x] = (b_row < k && col < n)
            ? (st.trans_b != 0
                   ? b_z[(size_t)col * (size_t)st.ldb + (size_t)b_row]
                   : b_z[(size_t)b_row * (size_t)st.ldb + (size_t)col])
            : 0.0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; i++) {
            acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < m && col < n) {
        c_z[(size_t)row * (size_t)n + (size_t)col] = acc;
    }
}

// イシュー #4893: `gemm_tiled_strided_batched` のレジスタブロッキング版。各スレッド（16×16）が出力
// `R×R` 個を持つ。出力 `(i, j)` の行・列は `origin + lid + 16 * {i, j}`（ストライド配置）。
// bit 一致の契約: 出力ごとに独立の累積子を 0 で初期化し、K は旧カーネルと同じ TILE 幅で、各出力へ
// `fma(a, b, acc)` を kk 昇順に積む（split-K・simdgroup MMA・fast-math は使わない）。変えるのは
// 出力の割り当てと協調ロードの担当だけ。範囲外とパディングは A・B の両方を 0 埋めし（`0 * inf` 回避）、
// ストアは `row < m && col < n` の出力だけ書く（REQ-8）。tile 配列は `RB_TILE_ELEMS` 要素以上を渡す。
// ROW_BIAS=true（イシュー #4917）は書き込み直前に行方向 bias `bias[gi * bias_sg + row]` を 1 回足し、`act == 1` で
// ReLU する epilogue を足す（累積部は不変。`acc + bias` は tape の broadcast `add` と同じ f32 加算 1 回）。bias の
// 添字が `bias_len` を超える出力は書かない（REQ-8。ホスト検査で到達しない防御）。ROW_BIAS=false の生成コードは不変。
template <uint R, bool ROW_BIAS>
static inline void gemm_rb_body(
    device const float* a,
    device const float* b,
    device float* c,
    constant Dims& dims,
    constant GemmStrides& st,
    constant GemmBatch& bb,
    uint3 tgid,
    uint3 lid,
    threadgroup float* tile_a,
    threadgroup float* tile_b,
    device const float* bias,
    uint bias_sg,
    uint bias_len,
    uint act
) {
    const uint BLK = 16u * R;
    uint z = bb.batch_base + tgid.z;
    size_t ni = (size_t)(z / bb.groups);
    size_t gi = (size_t)(z % bb.groups);
    device const float* a_z = a + ni * (size_t)bb.a_sn + gi * (size_t)bb.a_sg;
    device const float* b_z = b + ni * (size_t)bb.b_sn + gi * (size_t)bb.b_sg;
    device float* c_z = c + ni * (size_t)bb.c_sn + gi * (size_t)bb.c_sg;

    uint m = dims.m, n = dims.n, k = dims.k;
    size_t row0 = (size_t)tgid.y * (size_t)BLK;
    size_t col0 = (size_t)tgid.x * (size_t)BLK;
    uint tid = lid.y * 16u + lid.x;

    float acc[R][R];
    for (uint i = 0; i < R; i++) {
        for (uint j = 0; j < R; j++) {
            acc[i][j] = 0.0;
        }
    }

    uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);
    for (uint t = 0; t < num_tiles; t++) {
        for (uint q = 0; q < R; q++) {
            uint idx = tid + q * 256u;
            // A: tile_a[r * TILE + kk]。trans_a 別に連続アドレスを連続スレッドへ割り当てる。
            uint ar = (st.trans_a != 0) ? (idx % BLK) : (idx / TILE);
            uint ak = (st.trans_a != 0) ? (idx / BLK) : (idx % TILE);
            size_t grow = row0 + (size_t)ar;
            size_t gk = (size_t)t * (size_t)TILE + (size_t)ak;
            tile_a[ar * TILE + ak] = (grow < (size_t)m && gk < (size_t)k)
                ? (st.trans_a != 0
                       ? a_z[gk * (size_t)st.lda + grow]
                       : a_z[grow * (size_t)st.lda + gk])
                : 0.0;
            // B: tile_b[kk * BLK + cc]。
            uint bk = (st.trans_b != 0) ? (idx % TILE) : (idx / BLK);
            uint bc = (st.trans_b != 0) ? (idx / TILE) : (idx % BLK);
            size_t gbk = (size_t)t * (size_t)TILE + (size_t)bk;
            size_t gcol = col0 + (size_t)bc;
            tile_b[bk * BLK + bc] = (gbk < (size_t)k && gcol < (size_t)n)
                ? (st.trans_b != 0
                       ? b_z[gcol * (size_t)st.ldb + gbk]
                       : b_z[gbk * (size_t)st.ldb + gcol])
                : 0.0;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < TILE; kk++) {
            float ar_[R];
            float br_[R];
            for (uint i = 0; i < R; i++) {
                ar_[i] = tile_a[(lid.y + 16u * i) * TILE + kk];
                br_[i] = tile_b[kk * BLK + lid.x + 16u * i];
            }
            for (uint i = 0; i < R; i++) {
                for (uint j = 0; j < R; j++) {
                    acc[i][j] = fma(ar_[i], br_[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < R; i++) {
        size_t row = row0 + (size_t)lid.y + (size_t)(16u * i);
        for (uint j = 0; j < R; j++) {
            size_t col = col0 + (size_t)lid.x + (size_t)(16u * j);
            if (row < (size_t)m && col < (size_t)n) {
                float v = acc[i][j];
                if (ROW_BIAS) {
                    size_t bi = gi * (size_t)bias_sg + row;
                    if (bi >= (size_t)bias_len) {
                        continue;
                    }
                    v += bias[bi];
                    if (act == 1u) {
                        v = v > 0.0f ? v : 0.0f;
                    }
                }
                c_z[row * (size_t)n + col] = v;
            }
        }
    }
}

// 出力タイル 64×64（1 スレッド 4×4）。
kernel void gemm_tiled_strided_batched_rb4(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[64 * 16];
    threadgroup float tile_b[16 * 64];
    if (tgid.z >= bb.batch_count) {
        return;
    }
    gemm_rb_body<4, false>(a, b, c, dims, st, bb, tgid, lid, tile_a, tile_b, a, 0u, 0u, 0u);
}

// 出力タイル 32×32（1 スレッド 2×2）。
kernel void gemm_tiled_strided_batched_rb2(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    if (tgid.z >= bb.batch_count) {
        return;
    }
    gemm_rb_body<2, false>(a, b, c, dims, st, bb, tgid, lid, tile_a, tile_b, a, 0u, 0u, 0u);
}

// イシュー #4917: 上記バッチ版に行方向 bias（`bias[gi * bias_sg + row]`）と任意の ReLU を融合したもの。
// 累積部は各バッチ版と同一で、`gemm_tiled_bias_act`（bias あり）と bit 一致する。bias の添字が `bias_len` を
// 超える出力は書かない（REQ-8）。
kernel void gemm_tiled_strided_batched_bias(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    constant uint& bias_sg [[buffer(7)]],
    constant uint& bias_len [[buffer(8)]],
    constant uint& act [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[TILE][TILE];
    threadgroup float tile_b[TILE][TILE];
    if (gid.z >= bb.batch_count) {
        return;
    }

    uint z = bb.batch_base + gid.z;
    size_t ni = (size_t)(z / bb.groups);
    size_t gi = (size_t)(z % bb.groups);
    device const float* a_z = a + ni * (size_t)bb.a_sn + gi * (size_t)bb.a_sg;
    device const float* b_z = b + ni * (size_t)bb.b_sn + gi * (size_t)bb.b_sg;
    device float* c_z = c + ni * (size_t)bb.c_sn + gi * (size_t)bb.c_sg;

    uint m = dims.m, n = dims.n, k = dims.k;
    uint row = gid.y, col = gid.x;
    float acc = 0.0;

    uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);
    for (uint t = 0; t < num_tiles; t++) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;

        tile_a[lid.y][lid.x] = (row < m && a_col < k)
            ? (st.trans_a != 0
                   ? a_z[(size_t)a_col * (size_t)st.lda + (size_t)row]
                   : a_z[(size_t)row * (size_t)st.lda + (size_t)a_col])
            : 0.0;
        tile_b[lid.y][lid.x] = (b_row < k && col < n)
            ? (st.trans_b != 0
                   ? b_z[(size_t)col * (size_t)st.ldb + (size_t)b_row]
                   : b_z[(size_t)b_row * (size_t)st.ldb + (size_t)col])
            : 0.0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; i++) {
            acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < m && col < n) {
        size_t bi = gi * (size_t)bias_sg + (size_t)row;
        if (bi < (size_t)bias_len) {
            float v = acc + bias[bi];
            if (act == 1u) {
                v = v > 0.0f ? v : 0.0f;
            }
            c_z[(size_t)row * (size_t)n + (size_t)col] = v;
        }
    }
}

kernel void gemm_tiled_strided_batched_bias_rb2(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    constant uint& bias_sg [[buffer(7)]],
    constant uint& bias_len [[buffer(8)]],
    constant uint& act [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    if (tgid.z >= bb.batch_count) {
        return;
    }
    gemm_rb_body<2, true>(a, b, c, dims, st, bb, tgid, lid, tile_a, tile_b, bias, bias_sg, bias_len, act);
}

kernel void gemm_tiled_strided_batched_bias_rb4(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    constant GemmStrides& st [[buffer(4)]],
    constant GemmBatch& bb [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    constant uint& bias_sg [[buffer(7)]],
    constant uint& bias_len [[buffer(8)]],
    constant uint& act [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile_a[64 * 16];
    threadgroup float tile_b[16 * 64];
    if (tgid.z >= bb.batch_count) {
        return;
    }
    gemm_rb_body<4, true>(a, b, c, dims, st, bb, tgid, lid, tile_a, tile_b, bias, bias_sg, bias_len, act);
}
