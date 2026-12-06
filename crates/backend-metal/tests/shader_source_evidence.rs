//! TASK-11.3（#70）: 行列演算ユニット活用（REQ-11）の証跡として、
//! `gemm.metal` に Apple GPU の行列専用命令（`simdgroup_matrix` API）が
//! 実在することを機械検査する。
//!
//! CUDA 側 `backend-cuda` の `kernels_wmma.rs`／`kernels_wmma_opt.rs`／
//! `kernels_mma.rs` 末尾 `#[cfg(test)]` にある「tensor core 命令実在検査」
//! と対になる証跡であり、`docs/matrix-unit-dispatch.md` の命令実在一覧表が
//! 参照する（同ドキュメントは主張のみを記述し、その主張の機械検証は
//! ここで担う。二重管理を避けるため実測値・命令リストの重複は書かない）。
//!
//! `include_str!` によるビルド時文字列埋め込みへの contains 検査のみで
//! 完結するため、Metal 実機・`cfg(target_os = "macos")` を必要とせず
//! Linux CI（self-hosted）上でも green になる。既存の `tile.rs`（本クレート
//! 同様の Linux 実行可テスト）と同じ位置づり。

/// `crates/backend-metal/src/shaders/gemm.metal` のソース全文。
/// このファイル自体が実行対象ではなく、文字列としての内容検査のみに使う。
const GEMM_METAL_SOURCE: &str = include_str!("../src/shaders/gemm.metal");

/// REQ-11 の証跡: `gemm_simdgroup`／`gemm_simdgroup_tiled` カーネルが
/// Apple GPU の行列専用命令（`simdgroup_float8x8` 型・
/// `simdgroup_load`／`simdgroup_multiply_accumulate`／`simdgroup_store`
/// 関数）を実際に使用していることをロックする。将来の書き換えで
/// これらの命令が誤って除去された場合に検出する（CUDA 側の
/// `wmma_f16_source_uses_wmma_instructions` と同方針）。
#[test]
fn gemm_metal_source_uses_simdgroup_matrix_instructions() {
    for needle in [
        "#include <metal_simdgroup_matrix>",
        "simdgroup_float8x8",
        "simdgroup_load",
        "simdgroup_multiply_accumulate",
        "simdgroup_store",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal に行列演算ユニット命令 `{needle}` が見つかりません"
        );
    }
}

/// `gemm_simdgroup_f16` の定義域（`MM_T`/`ACC_T` の `typedef simdgroup_half8x8`
/// 開始位置から、次に定義される `gemm_simdgroup_tiled` 開始位置まで）を切り出す。
///
/// 開始位置を `kernel void gemm_simdgroup_f16(` ではなく直前の `typedef` 行に取る
/// 理由: `MM_T` の実際の行列型 `simdgroup_half8x8` はカーネル本体ではなくこの
/// typedef 行にのみ現れる（本体は型エイリアス `MM_T`/`ACC_T` を使う）。`typedef`
/// 行はこの f16 カーネル専用（f32 版 `gemm_simdgroup` は typedef より前で完結）で、
/// かつカーネル本体全体を包含するため、命令実在検査・REQ-8 境界チェック検査の
/// 両方に使える。`ACC_T` は `simdgroup_float8x8`（f32 累算）だが、`simdgroup_half8x8`
/// typedef 自体は開始アンカーとして維持される（本ファイル末尾
/// `gemm_simdgroup_f16_source_uses_simdgroup_half_matrix_instructions` がこの
/// typedef 行の存在に依存する）。
///
/// 検索対象を `GEMM_METAL_SOURCE` 全文にすると、f32 版 `gemm_simdgroup` が同じ
/// `simdgroup_load`/`simdgroup_multiply_accumulate`/`simdgroup_store` 命令を先に
/// 使っているため、f16 カーネルから命令を誤って取り除いてもテストが green の
/// まま通過する偽陽性になる。
fn gemm_simdgroup_f16_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("typedef simdgroup_half8x8 MM_T;")
        .expect("gemm_simdgroup_f16 の MM_T typedef が見つかりません");
    let next_kernel_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("kernel void gemm_simdgroup_tiled(")
        .map(|offset| kernel_start + offset)
        .expect("gemm_simdgroup_tiled カーネル本体が見つかりません（次カーネル境界の特定に失敗）");
    &GEMM_METAL_SOURCE[kernel_start..next_kernel_start]
}

/// REQ-11・TASK-8.3b（#156）の証跡: `gemm_simdgroup_f16` が半精度
/// simdgroup 行列型（`simdgroup_half8x8`）と行列演算ユニット命令
/// （`simdgroup_load`/`simdgroup_multiply_accumulate`/`simdgroup_store`）を
/// 実際に使用していることをロックする（CUDA 側
/// `wmma_f16_source_uses_wmma_instructions` と同方針。
/// `docs/matrix-unit-dispatch.md` の命令実在一覧表が参照する）。
///
/// 検索範囲は `gemm_simdgroup_f16_kernel_body` で f16 カーネル本体に限定する
/// （全文検索だと f32 版 `gemm_simdgroup` の同一命令に一致する偽陽性になる）。
#[test]
fn gemm_simdgroup_f16_source_uses_simdgroup_half_matrix_instructions() {
    let kernel_body = gemm_simdgroup_f16_kernel_body();
    for needle in [
        "simdgroup_half8x8",
        "simdgroup_load",
        "simdgroup_multiply_accumulate",
        "simdgroup_store",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm.metal の gemm_simdgroup_f16 に `{needle}` が見つかりません"
        );
    }
}

/// イシュー #380 の証跡: `gemm_simdgroup_f16` のアキュムレータ型 `ACC_T` が
/// `simdgroup_float8x8`（f32 累算）で定義されていることを CI（Linux
/// self-hosted）上でロックする。
///
/// 背景: `gemm_simdgroup_f16` の実機パリティテスト
/// （`crates/backend-metal/tests/gemm_simdgroup_parity.rs` 等）は Metal 実機依存の
/// ため `#[ignore]` で分離され、通常 CI では実行されない（本ファイル冒頭のとおり
/// Linux CI は `include_str!` した文字列の検査のみ）。`ACC_T = simdgroup_float8x8`
/// （`MM_T`＝`simdgroup_half8x8` はロード型のまま、累算のみ f32）を `typedef` 行の
/// 文字列として固定しないと、`simdgroup_half8x8` へ差し戻す退行を実機
/// `#[ignore]` テストでしか検出できなくなる。
#[test]
fn gemm_simdgroup_f16_source_uses_f32_accumulator_type() {
    let kernel_body = gemm_simdgroup_f16_kernel_body();
    for needle in [
        "typedef simdgroup_half8x8 MM_T;",
        "typedef simdgroup_float8x8 ACC_T;",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm.metal の gemm_simdgroup_f16 に `{needle}` が見つかりません（f32 累算への変更が失われていないか確認する）"
        );
    }
}

/// REQ-8 の証跡: `gemm_simdgroup_f16` が手動境界チェック
/// （タイル原点が実効次元を超える場合の早期 return）を維持していることを
/// ロックする（`gemm_metal_source_uses_simdgroup_matrix_instructions` と
/// 対になる検査。性能上の下限・最適化の達成を理由に境界チェックを省略
/// しない方針 `.claude/rules/coding-rust.md` の機械検証）。
///
/// カーネル本体の切り出しは `gemm_simdgroup_f16_kernel_body` を共用し、EOF までで
/// はなく次に定義される `gemm_simdgroup_tiled` の開始位置までに限定する。EOF まで
/// だと後続カーネル内の同一境界ガード文字列にもマッチし、f16 カーネル側の境界
/// チェックを誤って削除しても green のまま通過する偽陽性が生じるため。
#[test]
fn gemm_simdgroup_f16_source_retains_req8_boundary_guard() {
    let kernel_body = gemm_simdgroup_f16_kernel_body();
    assert!(
        kernel_body.contains("if (row0 >= dims.m || col0 >= dims.n)"),
        "gemm_simdgroup_f16 に REQ-8 手動境界チェックが見つかりません"
    );
}

/// `gemm_simdgroup_tiled` カーネル本体（`kernel void gemm_simdgroup_tiled(`
/// 開始位置から、次に定義される `gemm_simdgroup_tiled_f16`
/// （イシュー #796）開始位置までを切り出す。
///
/// 境界を次カーネル開始位置までに絞る理由: EOF までのスライスだと、後続の
/// `gemm_simdgroup_tiled_f16`（f32 版と同じ蛇行走査式・`bool group_in_bounds =`・
/// `simdgroup_float8x8 a_frag[MAX_ACC];` 相当の文言をコメントに含む）の記述を
/// `gemm_simdgroup_tiled_source_uses_serpentine_scan_order` 等の exact-occurrence
/// 検査が算入し、偽陽性・偽陰性を招く（`gemm_simdgroup_f16_kernel_body` が f32 版
/// `gemm_simdgroup` との混同を避けるのと同じ理由）。
fn gemm_simdgroup_tiled_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("kernel void gemm_simdgroup_tiled(")
        .expect("gemm_simdgroup_tiled カーネル本体が見つかりません");
    let next_kernel_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("kernel void gemm_simdgroup_tiled_f16(")
        .map(|offset| kernel_start + offset)
        .expect(
            "gemm_simdgroup_tiled_f16 カーネル本体が見つかりません（次カーネル境界の特定に失敗）",
        );
    &GEMM_METAL_SOURCE[kernel_start..next_kernel_start]
}

/// `gemm_simdgroup_tiled_f16` カーネル本体（`kernel void
/// gemm_simdgroup_tiled_f16(` 開始位置から、次に定義される
/// `gemm_simdgroup_tiled_hfrag` 開始位置まで）を切り出す（イシュー #796）。
///
/// イシュー #1369 で `gemm_simdgroup_tiled_hfrag`（half フラグメント／f32
/// 累算候補）をファイル末尾へ追加したため、本関数の終端は「EOF」から
/// 「f16 カーネル自身の閉じ `}` の直後」へ変更した。境界の探索文字列は
/// `kernel void gemm_simdgroup_tiled_hfrag(` ではなく、その直前に置いた
/// 新カーネルの説明コメント冒頭行（`// half フラグメント／f32 累算
/// タイル化候補カーネル`）にする——新カーネルの説明コメント自体が
/// `TILE_CLASS`/`COOP_LOAD_LAYOUT` 等の語句を含む（no-op 契約の説明の
/// ため）ので、`kernel void ...hfrag(` を境界にするとその直前のコメント
/// 行が f16 側の範囲へ混入し、`gemm_simdgroup_tiled_f16_source_does_not_
/// reference_*` 系の証跡テストが誤検知する（実装計画「リスク・注意」節）。
fn gemm_simdgroup_tiled_f16_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("kernel void gemm_simdgroup_tiled_f16(")
        .expect("gemm_simdgroup_tiled_f16 カーネル本体が見つかりません");
    let next_kernel_comment_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("// half フラグメント／f32 累算タイル化候補カーネル")
        .map(|offset| kernel_start + offset)
        .expect("gemm_simdgroup_tiled_hfrag の説明コメントが見つかりません");
    &GEMM_METAL_SOURCE[kernel_start..next_kernel_comment_start]
}

/// `gemm_simdgroup_tiled_hfrag` カーネル本体（`kernel void
/// gemm_simdgroup_tiled_hfrag(` 開始位置から、次に定義される
/// `gemm_splitk_reduce`（イシュー #1474）の説明コメント冒頭直前まで）を
/// 切り出す（イシュー #1369。#1474 で末尾に `gemm_splitk_reduce` を
/// 追加したため、従来の「EOF まで」から境界を変更した。`gemm_simdgroup_
/// tiled_f16_kernel_body` と同じ理由: 新カーネルの説明コメント自体が
/// hfrag のスコープ外語句〈`SplitKParams` 等〉を含むため、境界を
/// コメント冒頭に置いて混入を避ける）。
fn gemm_simdgroup_tiled_hfrag_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("kernel void gemm_simdgroup_tiled_hfrag(")
        .expect("gemm_simdgroup_tiled_hfrag カーネル本体が見つかりません");
    let next_kernel_comment_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("// split-K パス 2（縮約。イシュー #1474）")
        .map(|offset| kernel_start + offset)
        .expect("gemm_splitk_reduce の説明コメントが見つかりません");
    &GEMM_METAL_SOURCE[kernel_start..next_kernel_comment_start]
}

/// `gemm_splitk_reduce` カーネル本体（説明コメント冒頭〈`// split-K
/// パス 2（縮約。イシュー #1474）`〉から EOF まで）を切り出す
/// （イシュー #1474）。本ファイル内で最後に定義されるカーネルのため
/// EOF までのスライスで安全。
fn gemm_splitk_reduce_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("// split-K パス 2（縮約。イシュー #1474）")
        .expect("gemm_splitk_reduce の説明コメントが見つかりません");
    &GEMM_METAL_SOURCE[kernel_start..]
}

/// `gemm_simdgroup_tiled_te`（`thread_elements()` 方式 BlockMMA 候補
/// カーネル。イシュー #1693）カーネル本体（`kernel void
/// gemm_simdgroup_tiled_te(` 署名開始位置から、直後に定義される
/// レイアウト probe カーネルの説明コメント冒頭直前まで）を切り出す
/// （`gemm_simdgroup_tiled_hfrag_kernel_body` と同じ理由: 直前の説明
/// コメント自体はカーネル本体のスコープ外語句〈`TILE_CLASS`／
/// `SPLIT_K_ENABLED` 等〉を含むため、開始位置をコメントの直後
/// 〈カーネル署名〉に取ることで負needle 検査の誤検知を避ける）。
fn gemm_simdgroup_tiled_te_kernel_body() -> &'static str {
    let kernel_start = GEMM_METAL_SOURCE
        .find("kernel void gemm_simdgroup_tiled_te(")
        .expect("gemm_simdgroup_tiled_te カーネル本体が見つかりません");
    let next_kernel_comment_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("// thread_elements() レイアウト probe カーネル")
        .map(|offset| kernel_start + offset)
        .expect("simdgroup_thread_elements_layout_probe の説明コメントが見つかりません");
    &GEMM_METAL_SOURCE[kernel_start..next_kernel_comment_start]
}

/// REQ-11・イシュー #796 の証跡: `gemm_simdgroup_tiled_f16` が半精度
/// simdgroup 行列型（`MM_T`＝`simdgroup_half8x8`）・f32 累算
/// （`ACC_T`＝`simdgroup_float8x8`）・行列演算ユニット命令
/// （`simdgroup_load`/`simdgroup_multiply_accumulate`/`simdgroup_store`）を
/// 実際に使用していることをロックする（`gemm_simdgroup_f16_source_uses_*`
/// と対になる検査。`docs/matrix-unit-dispatch.md` の命令実在一覧表が
/// 参照する）。
#[test]
fn gemm_simdgroup_tiled_f16_source_uses_matrix_unit_instructions() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    for needle in [
        "device const half* a",
        "device half* c",
        "MM_T a_frag[MAX_ACC];",
        "MM_T b_frag[MAX_ACC];",
        "ACC_T acc[MAX_ACC][MAX_ACC];",
        "simdgroup_load",
        "simdgroup_multiply_accumulate",
        "simdgroup_store",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm.metal の gemm_simdgroup_tiled_f16 に `{needle}` が見つかりません"
        );
    }
}

/// REQ-8 の証跡: `gemm_simdgroup_tiled_f16` が手動境界チェック（ブロック原点の
/// 早期 return・協調ロードのグループ単位 in-bounds 判定＋要素単位スカラー
/// フォールバック・エピローグ書き戻しの要素単位 in-bounds 判定）を維持している
/// ことをロックする（`gemm_simdgroup_tiled_source_retains_*` と同種。性能を理由に
/// 境界チェックを省略しない方針 `.claude/rules/coding-rust.md` の機械検証）。
///
/// ブロック原点・グループ単位 in-bounds・要素単位フォールバックの判定式は
/// `gemm_simdgroup_tiled`（f32）と共有する述語関数（`tiled_block_out_of_range`／
/// `tiled_a_group_in_bounds`／`tiled_b_group_in_bounds`／`tiled_a_elem_in_bounds`／
/// `tiled_b_elem_in_bounds`。ファイル冒頭 `Dims` 定義直後）にあるため、ここでは
/// ブール式ではなく**呼び出し**（ベクトル幅引数 `8` を含む）が本カーネル本体に
/// 実在することを検査する。エピローグは f32 版のタイル原点 `continue` 構造と
/// 異なり要素単位 `continue` を経ない即時判定のため共有述語化していない
/// （設計判断は `gemm.metal` 冒頭ヘルパ群コメント参照）。
#[test]
fn gemm_simdgroup_tiled_f16_source_retains_req8_boundary_guards() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    for needle in [
        "if (tiled_block_out_of_range(row0, col0, dims))",
        "tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, 8, dims)",
        "tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, 8, dims)",
        "tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)",
        "tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)",
        "if (out_row < dims.m && out_col < dims.n)",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_f16 に REQ-8 手動境界チェック `{needle}` が見つかりません"
        );
    }
}

/// イシュー #1038 の証跡: `gemm_simdgroup_tiled`（f32）・
/// `gemm_simdgroup_tiled_f16` の 2 系統が、共有の境界検査述語関数
/// （ファイル冒頭 `Dims` 定義直後。両カーネルより前方のため、いずれの
/// `_kernel_body()` スライスにも定義自体は含まれない）を**両方から**
/// 呼び出していることをロックする。片側のカーネルだけが共通化されて
/// もう片側が独自のインライン式へ後退する退行（境界検査ドリフト）を
/// 検出する目的（イシュー #1038 計画「3.2 節」）。
#[test]
fn gemm_simdgroup_tiled_variants_share_boundary_check_helpers() {
    for helper_def in [
        "inline bool tiled_block_out_of_range(",
        "inline bool tiled_a_group_in_bounds(",
        "inline bool tiled_b_group_in_bounds(",
        "inline bool tiled_a_elem_in_bounds(",
        "inline bool tiled_b_elem_in_bounds(",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(helper_def),
            "gemm.metal に共通境界検査ヘルパ `{helper_def}` の定義が見つかりません（イシュー #1038）"
        );
    }

    let f32_body = gemm_simdgroup_tiled_kernel_body();
    let f16_body = gemm_simdgroup_tiled_f16_kernel_body();
    for (call, vec_w_f32, vec_w_f16) in [
        ("tiled_block_out_of_range(row0, col0, dims)", "", ""),
        (
            "tiled_a_group_in_bounds(kk, bk_eff, global_row, global_k, ",
            "4, dims)",
            "8, dims)",
        ),
        (
            "tiled_b_group_in_bounds(kk, bk_eff, global_k, global_col, ",
            "4, dims)",
            "8, dims)",
        ),
        (
            "tiled_a_elem_in_bounds(kk_e, bk_eff, global_row, global_k_e, dims)",
            "",
            "",
        ),
        (
            "tiled_b_elem_in_bounds(kk, bk_eff, global_k, global_col_e, dims)",
            "",
            "",
        ),
    ] {
        let f32_needle = format!("{call}{vec_w_f32}");
        let f16_needle = format!("{call}{vec_w_f16}");
        assert!(
            f32_body.contains(&f32_needle),
            "gemm_simdgroup_tiled（f32）が共通ヘルパ呼び出し `{f32_needle}` を含んでいません（境界検査ドリフトの疑い。イシュー #1038）"
        );
        assert!(
            f16_body.contains(&f16_needle),
            "gemm_simdgroup_tiled_f16 が共通ヘルパ呼び出し `{f16_needle}` を含んでいません（境界検査ドリフトの疑い。イシュー #1038）"
        );
    }
}

/// 証跡: `gemm_simdgroup_tiled_variants_share_boundary_check_helpers` はヘルパの
/// **呼び出し**だけを検査するため、ヘルパ**本体**の境界条件式
/// （例: `kk + 8 <= bk_eff`／`global_k + 8 <= dims.k` 相当）が空実装・
/// `return true;` 等へ後退しても検出できない。本テストは空白を正規化した
/// **完全な `return` 式**を期待値と厳密一致で検査し、条件式の脱落だけでなく
/// 結合演算子の弱体化（`&&` → `||`）・条件の順序入れ替えも検出する。
/// 加えて A/B group・elem 系ヘルパ（4 個）は `&&` のみ（`||` を含まない）、
/// block ヘルパ（1 個）は `||` のみ（`&&` を含まない）であることを固定する
/// （`contains` の部分一致では見逃す論理演算子の入れ替えを遮断する）。
///
/// 5 個のヘルパの定義本体（シグネチャ直後の `{` から最初の `}` まで。
/// ネストした波括弧を持たない単純な `return ...;` 一文のため素朴に切り出せる）を
/// 個別に抽出し、REQ-8 の境界条件式がヘルパ本体に実在することを検査する
/// （Metal 実機非依存。`#[ignore]` の数値回帰テストとは独立に通常 CI で
/// 退行を検出する）。
#[test]
fn gemm_metal_boundary_helpers_retain_req8_condition_expressions() {
    /// `signature` の直後に現れる `{` から、対応する `}` までの本体
    /// （中括弧含む）を切り出す。5 ヘルパはいずれも単純な `return` 一文
    /// のみでネストした波括弧を持たないため、最初の `{`/`}` ペアで
    /// 本体全体を過不足なく取得できる。
    fn extract_helper_body(source: &str, signature: &str) -> String {
        let sig_pos = source.find(signature).unwrap_or_else(|| {
            panic!("gemm.metal にヘルパシグネチャ `{signature}` が見つかりません")
        });
        let after_sig = &source[sig_pos..];
        let open = after_sig
            .find('{')
            .unwrap_or_else(|| panic!("ヘルパ `{signature}` の本体開始 `{{` が見つかりません"));
        let close = after_sig[open..]
            .find('}')
            .unwrap_or_else(|| panic!("ヘルパ `{signature}` の本体終端 `}}` が見つかりません"));
        after_sig[open..=open + close].to_string()
    }

    /// 本体中の連続空白（改行・インデント含む）を単一の半角スペースへ
    /// 正規化する。ソース側のフォーマット（改行位置・インデント幅）が
    /// 変わっても意味的に同一な `return` 式を同一文字列として比較できる
    /// ようにするため。
    fn normalize_whitespace(body: &str) -> String {
        body.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    // (シグネチャ, 完全な return 式（正規化後の期待値）, 結合演算子)
    for (signature, expected_return, connective) in [
        (
            "inline bool tiled_block_out_of_range(",
            "return row0 >= dims.m || col0 >= dims.n;",
            "||",
        ),
        (
            "inline bool tiled_a_group_in_bounds(",
            "return (kk + vec_w <= bk_eff) && (global_row < dims.m) && (global_k + vec_w <= dims.k);",
            "&&",
        ),
        (
            "inline bool tiled_b_group_in_bounds(",
            "return (kk < bk_eff) && (global_k < dims.k) && (global_col + vec_w <= dims.n);",
            "&&",
        ),
        (
            "inline bool tiled_a_elem_in_bounds(",
            "return kk_e < bk_eff && global_row < dims.m && global_k_e < dims.k;",
            "&&",
        ),
        (
            "inline bool tiled_b_elem_in_bounds(",
            "return kk < bk_eff && global_k < dims.k && global_col_e < dims.n;",
            "&&",
        ),
    ] {
        let raw_body = extract_helper_body(GEMM_METAL_SOURCE, signature);
        let body = normalize_whitespace(&raw_body);

        // 空白正規化した本体全体が期待する `return` 式を含むことを厳密
        // 一致で検査する（部分式ごとの `contains` では検出できない結合
        // 演算子の弱体化・条件の脱落・順序入れ替えをまとめて検出する）。
        assert!(
            body.contains(expected_return),
            "ヘルパ `{signature}` の本体が期待する REQ-8 境界条件式 `{expected_return}` と一致しません（正規化後の本体: `{body}`）"
        );

        // 結合演算子そのものの入れ替え（`&&` → `||` 等）を構文レベルで
        // 固定する。上の完全一致検査だけでも検出できるが、意図（A/B
        // group・elem ヘルパは AND 結合、block ヘルパは OR 結合）を
        // 明示的に読み取れるよう独立した検査としても残す。
        let (required, forbidden) = if connective == "&&" {
            ("&&", "||")
        } else {
            ("||", "&&")
        };
        assert!(
            body.contains(required),
            "ヘルパ `{signature}` の本体に結合演算子 `{required}` が見つかりません（本体: `{body}`）"
        );
        assert!(
            !body.contains(forbidden),
            "ヘルパ `{signature}` の本体に本来含まれないはずの結合演算子 `{forbidden}` が含まれています（結合演算子の弱体化の疑い。本体: `{body}`）"
        );
    }
}

/// イシュー #797 の証跡: `gemm_simdgroup_tiled_f16` の協調ロードが
/// half 8 要素（128bit）幅のベクトルロードへ移行済みであることをロックする
/// （#796 時点はスカラーロードに留まっていた。上記
/// `gemm_simdgroup_tiled_f16_source_retains_req8_boundary_guards` の
/// group_in_bounds 判定と対になる証跡）。`reinterpret_cast<device const
/// float4*>`（half8 を 128bit ビットコピーする device 側読み出し）と、
/// threadgroup 側の 8 バイト境界 half4 分割 store（`as_type<half4>`）の
/// 両方が現れることを確認する。
#[test]
fn gemm_simdgroup_tiled_f16_source_uses_vectorized_staged_load() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    for needle in ["reinterpret_cast<device const float4*>", "as_type<half4>"] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_f16 にベクトルロードの証跡 `{needle}` が見つかりません（イシュー #797 の実装漏れ）"
        );
    }
}

/// イシュー #797 の証跡: `gemm_simdgroup_tiled_f16` のエピローグが
/// サブタイル全体単位（`sub_bm*sub_bn`）へ統合され、`simdgroup_barrier` が
/// 1 simdgroup あたり 1 回だけ発生することをロックする（#796 時点は 8x8
/// acc タイル毎に store→barrier→書き戻し→barrier の 2 回、
/// `acc_rows*acc_cols` 個のタイル分＝ `2*acc_rows*acc_cols` 回発生していた）。
/// カーネル本体全体（すべて 1 個の staging スラブを扱うエピローグ節に
/// 属する）に現れる `simdgroup_barrier` の出現回数を数える。
#[test]
fn gemm_simdgroup_tiled_f16_source_epilogue_uses_single_barrier() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    let barrier_count = kernel_body
        .matches("simdgroup_barrier(mem_flags::mem_threadgroup)")
        .count();
    assert_eq!(
        barrier_count, 1,
        "gemm_simdgroup_tiled_f16 の simdgroup_barrier 出現数が 1 ではありません（エピローグの barrier 粒度統合が崩れている可能性。イシュー #797）"
    );
}

/// 証跡: `gemm_simdgroup_tiled` の direct-load 経路の MMA 発行ループが蛇行
/// （serpentine）走査順（`acc_cols - 1 - ci`。奇数行 r で列を逆順に辿る）である
/// ことを Linux CI（ubuntu-latest）上でロックする。
///
/// - staged 経路: フラグメントを kk ステップ先頭で一括ロードしてからレジスタ常駐の
///   まま外積 MMA を発行するため、蛇行の狙い（`tile_b` 再ロードの局所性）が無く
///   行優先。
/// - direct-load 経路（else 節）: フラグメント再ロードが残るため蛇行を維持する。
/// - `UNROLL_ACC_ENABLED` function constant による `if { ... } else { ... }` の両
///   ブロックへ本ループ本体がバイト同一で複製されているため、出現数は 2
///   （`else` 側は従来コードとバイト同一を保つ契約。本ファイル冒頭の
///   `UNROLL_ACC_ENABLED` 宣言のコメント参照）。
///
/// 走査順の並べ替えは `acc[r][c_]` ごとの累算オペランド列（K 方向の順序）を
/// 変えないため、数値一致テストとは独立。本テストは Metal 実機を必要としない
/// 文字列検査。
#[test]
fn gemm_simdgroup_tiled_source_uses_serpentine_scan_order() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    let needle = "uint c_ = (r % 2 == 1) ? (acc_cols - 1 - ci) : ci;";
    let occurrences = kernel_body.matches(needle).count();
    assert_eq!(
        occurrences, 2,
        "gemm_simdgroup_tiled の直接ロード経路に蛇行走査式 `{needle}` が見つかりません（見つかった数: {occurrences}。イシュー #1282 の UNROLL_ACC_ENABLED 分岐複製で 2 箇所になる契約）"
    );
}

/// 証跡: `gemm_simdgroup_tiled` の staged 経路が MLX steel `mma.h` 型の
/// 「kk ステップ先頭でフラグメント配列を一括ロードしてからレジスタ常駐のまま
/// TM×TN の外積 MMA を発行する」構造であることを Linux CI（ubuntu-latest）上で
/// ロックする。(r, ci) の内側で `b_tile` を毎回再ロードすると 1 kk ステップあたり
/// TM + TM*TN 回のロードになるが、本構造では TM + TN 回で済む
/// （`docs/perf/metal-gemm-register-accumulator-ab.md` §2）。
/// A ロード → B ロード → MMA 二重ループの 3 段構成を検査し、ロードが内側ループへ
/// 巻き戻る退行を検出する。
#[test]
fn gemm_simdgroup_tiled_source_uses_register_resident_fragment_arrays() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "simdgroup_float8x8 a_frag[ACC_ROWS_CAP];",
        "simdgroup_float8x8 b_frag[ACC_COLS_CAP];",
        // イシュー #1970: XOR swizzle 軸の導入により列項（kk）が
        // `smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, ...)` で包まれた
        // （`enabled=false` では恒等へ畳み込まれ挙動は無変更）。
        "simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk, BK), lda);",
        "simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, wn_idx * sub_bn + c_ * 8, BN), ldb);",
        "simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled の staged 経路にフラグメントレジスタ常駐構造 `{needle}` が見つかりません"
        );
    }
    // 退行検出（インラインの a_tile 変数へ巻き戻されていないこと）: staged
    // 経路の kk ループ部分（`kernel_body` 先頭〜direct-load 経路〈else 節〉
    // 開始位置の手前まで）に検査範囲を限定する。`kernel_body` 全体（staged
    // ・direct-load 両経路を含む）を対象にすると、direct-load 経路側の
    // フラグメント変数宣言文言が偶然一致した場合に staged 経路の退行だと
    // 誤診断しうるため（現状 direct-load 側は
    // `simdgroup_float8x8 a_tile = simdgroup_float8x8(0.0f);` という別の
    // 宣言文言を使っており本 needle とは一致しないが、将来 direct-load 側の
    // 文言が変わった場合に備えて検査範囲自体を staged 経路へ絞る）。
    let direct_load_marker = "// 直接ロード: device メモリから simdgroup ごとに直接";
    let staged_scope = &kernel_body[..kernel_body.find(direct_load_marker).expect(
        "gemm_simdgroup_tiled の direct-load 経路（else 節）の目印コメントが見つかりません",
    )];
    assert!(
        !staged_scope.contains("simdgroup_float8x8 a_tile;"),
        "staged 経路の kk ループ内に旧来のインライン a_tile 宣言が残っています（フラグメント巻き上げの退行）"
    );
}

// `gemm_simdgroup_tiled` の SWIZZLE_LOG/SWIZZLE_ENABLED 証跡検査は
// `crates/backend-metal/src/tile.rs` の unit test
// （`gemm_simdgroup_tiled_source_uses_tgid_swizzle`）にある。
// `crate::tile::SWIZZLE_LOG`/`SWIZZLE_ENABLED` は `pub(crate)`（内部実装詳細を公開
// API に露出しない方針）で、別コンパイル単位の本ファイルからは参照できないため。

/// イシュー #533 の証跡: `gemm_simdgroup_tiled` の staged ロード（協調
/// ロード）経路が A/B タイルとも `float4` ベクトルロード（1 要素ずつの
/// スカラーロードではなく `reinterpret_cast<device const float4*>` 経由の
/// 128bit 幅読み出し）へ移植されていることを Linux CI（ubuntu-latest）上で
/// ロックする。Mac 実機依存の parity・A/B 計測（
/// `docs/perf/metal-gemm-float4-staged-load.md`）は別途実施する。将来の
/// 書き戻し（スカラー化への retrograde）をこのテストで検出する。
///
/// ベクトルロードは A タイル・B タイルの 2 箇所で発行されるため、needle の
/// 出現数を 2 に固定する（境界外グループのスカラーフォールバック側には
/// この needle は現れないため、退行〈float4 化の巻き戻し〉があれば
/// occurrences が 0 になり検出できる）。
#[test]
fn gemm_simdgroup_tiled_source_uses_float4_staged_load() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    let needle = "reinterpret_cast<device const float4*>(";
    let occurrences = kernel_body.matches(needle).count();
    // イシュー #1138: NN 用（A/B）2 箇所 + 転置ロード用（TRANS_A/TRANS_B
    // 分岐。A タイル・B タイルそれぞれ 1 箇所ずつ）2 箇所の計 4 箇所。
    // イシュー #2110: `UNROLL_LOAD_ENABLED` の if/else 複製で 4→8（本体同一の 2 variant）。
    assert_eq!(
        occurrences, 8,
        "gemm_simdgroup_tiled の staged 経路（NN・転置ロード双方）の A/B タイルロードに float4 ベクトルロード `{needle}` が見つかりません（見つかった数: {occurrences}）"
    );
}

/// 上記 float4 ベクトルロードが REQ-8 の手動境界チェックを省略していない
/// ことのロック（境界グループの要素単位スカラーフォールバックが staged
/// 経路に残っていることを検査。`.claude/rules/coding-rust.md`「カーネル
/// 実装の境界検査」: 性能上の下限・最適化の達成を理由に境界チェックを
/// 省略しない）。
#[test]
fn gemm_simdgroup_tiled_source_retains_float4_load_boundary_fallback() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    assert!(
        kernel_body.contains("bool group_in_bounds ="),
        "float4 ベクトルロードのグループ単位 in-bounds 判定が見つかりません（境界チェック省略の疑い）"
    );
    // イシュー #1138: NN 用（A/B）2 箇所 + 転置ロード用（TRANS_A/TRANS_B。
    // A タイル・B タイルそれぞれ 1 箇所ずつ）2 箇所の計 4 箇所。
    assert_eq!(
        kernel_body.matches("bool group_in_bounds =").count(),
        8,
        "A タイル・B タイルの NN・転置ロード双方（各 unroll_load variant）に group_in_bounds 判定が必要です"
    );
}

/// イシュー #538 の証跡: threadgroup memory のパディング幅 `TGP_PAD` が
/// MSL function constant（index 6）として宣言されていることを Linux CI
/// （ubuntu-latest）上でロックする。`crate::pipeline::make_pipeline_with_constants`
/// が渡す `TileConfig::pad` と 1:1 対応する契約（Rust 側は
/// `crates/backend-metal/src/tile.rs`・`crates/backend-metal/src/pipeline.rs`
/// の単体テストで別途検証する）。
#[test]
fn gemm_metal_source_declares_tgp_pad_function_constant() {
    assert!(
        GEMM_METAL_SOURCE.contains("constant uint TGP_PAD [[function_constant(6)]];"),
        "gemm.metal に TGP_PAD function constant（index 6）の宣言が見つかりません"
    );
}

/// イシュー #538 の証跡: `gemm_simdgroup_tiled` の staged 経路が
/// `simdgroup_load` の行ストライドに素の `BK`/`BN` ではなく `TGP_PAD` を
/// 含む `lda`/`ldb` を使用していることをロックする（バンクコンフリクト
/// 回避の要である「パディング込みストライドでのロード」自体が失われて
/// いないことの検査。`lda`/`ldb` の定義式自体〈`BK + TGP_PAD`〉も併せて
/// 固定する）。
#[test]
fn gemm_simdgroup_tiled_source_uses_tgp_padding_stride() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "uint lda = BK + TGP_PAD;",
        "uint ldb = BN + TGP_PAD;",
        // イシュー #745 でフラグメント配列（`a_frag`/`b_frag`）へ移植された後も
        // パディング込みストライド（`lda`/`ldb`）でのロードは維持される
        // （変数名のみ変更。ストライド式自体は不変）。イシュー #1970 で
        // 列項が `smem_swizzle_col` で包まれた（上記テストと同じ理由）。
        "simdgroup_load(a_frag[r], tile_a + (size_t)(wm_idx * sub_bm + r * 8) * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, wm_idx * sub_bm + r * 8, kk, BK), lda);",
        "simdgroup_load(b_frag[c_], tile_b + (size_t)kk * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, wn_idx * sub_bn + c_ * 8, BN), ldb);",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled に TGP_PAD 込みストライド `{needle}` が見つかりません"
        );
    }
}

/// イシュー #538 の証跡: 上記パディング導入後も staged 経路の REQ-8
/// 手動境界チェック（float4 グループ単位 in-bounds 判定・境界外要素の
/// スカラーフォールバック 0 埋め）が維持されていることをロックする
/// （`gemm_simdgroup_tiled_source_retains_float4_load_boundary_fallback`
/// と同種の検査を、パディング導入後の書き込み先添字〈`dst_idx`〉に対して
/// 再確認する）。
#[test]
fn gemm_simdgroup_tiled_source_retains_boundary_guard_with_padding() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    // イシュー #1970: NN 書き込み先添字の列項（kk）が
    // `smem_swizzle_col(COOP_SMEM_SWIZZLE >= N, ...)` で包まれた
    // （`enabled=false` では恒等へ畳み込まれ挙動は無変更）。
    assert!(
        kernel_body.contains(
            "uint dst_idx = r * lda + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, r, kk, BK);"
        ),
        "A タイルのパディング込み書き込み先添字 dst_idx が見つかりません"
    );
    assert!(
        kernel_body.contains(
            "uint dst_idx = kk * ldb + smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, kk, c_, BN);"
        ),
        "B タイルのパディング込み書き込み先添字 dst_idx が見つかりません"
    );
    // イシュー #1138: 上記コメントと同じ理由で 4 箇所（NN 2 + 転置 2）。
    // イシュー #2110: UNROLL_LOAD_ENABLED の if/else 複製で 8 箇所。
    assert_eq!(
        kernel_body.matches("bool group_in_bounds =").count(),
        8,
        "パディング導入後も A タイル・B タイル双方（NN・転置ロード）の group_in_bounds 判定が必要です"
    );
}

/// イシュー #809 の証跡: `FINE_BARRIER_ENABLED` function constant
/// （index 8。`SWIZZLE_ENABLED`〈#540・index 7〉の直後）がファイル冒頭で
/// 宣言されていることをロックする。
#[test]
fn gemm_metal_source_declares_fine_barrier_enabled_function_constant() {
    assert!(
        GEMM_METAL_SOURCE.contains("constant bool FINE_BARRIER_ENABLED [[function_constant(8)]];"),
        "gemm.metal に FINE_BARRIER_ENABLED function constant（index 8。SWIZZLE_ENABLED〈#540・index 7〉の \
         直後）宣言が見つかりません"
    );
}

/// イシュー #809 の証跡: `gemm_simdgroup_tiled` の staged 経路 kk ループが、
/// フラグメント一括ロード（`a_frag`/`b_frag`。#745）と MMA 発行の間に
/// `FINE_BARRIER_ENABLED` でゲートされた `simdgroup_barrier(mem_flags::mem_none)`
/// を挿入していることをロックする（本番既定 `false` のため実行時コストは
/// ないが、A/B 計測で `true` を渡した際に実際にこの挿入経路を通ることを
/// 保証する証跡）。挿入位置は B フラグメントロード（`b_frag[c_]` の
/// `simdgroup_load`）直後・MMA 発行ループ（`simdgroup_multiply_accumulate`）
/// 直前であることも合わせて検査する（barrier がフラグメントロード完了後・
/// MMA 発行前という契約〈本ファイル冒頭 FINE_BARRIER_ENABLED 宣言コメント
/// 参照〉から外れた位置への移動を検出するため）。
#[test]
fn gemm_simdgroup_tiled_source_gates_fine_barrier_between_fragment_load_and_mma() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();

    // イシュー #1293: フラグメントロード方式候補（staged 経路の
    // `FRAG_LOAD_KSTEPS == 2` 主ループ・端数ループ、direct-load 経路の
    // `FRAG_LOAD_DEVICE_HOISTED` ブロック）にも同じ FINE_BARRIER_ENABLED
    // ゲート付きフェンス（フラグメント一括ロード完了後・MMA 発行前という
    // 契約）を備えたため、`if (FINE_BARRIER_ENABLED) {` 自体の出現数は
    // 1→4 へ変わる（既定側〈staged legacy `else` 節。テキスト無変更〉1 箇所
    // + k2 主ループ 1 箇所 + k2 端数ループ 1 箇所 + direct-load hoisted
    // ブロック 1 箇所）。既定側のみ元のインデント（20 スペース）のまま
    // バイト同一のため、`gate_pattern`（インデント込み厳密一致）の出現数は
    // 1 のまま不変とする。
    let if_count = kernel_body.matches("if (FINE_BARRIER_ENABLED) {").count();
    // イシュー #3211: 交互配置 variant（`FRAG_INTERLEAVE_ACTIVE`）の kk ループにも
    // 同じフェンスを備えたため 4→5 へ変わる（既定側の出現数・インデントは不変）。
    assert_eq!(
        if_count, 5,
        "gemm_simdgroup_tiled の FINE_BARRIER_ENABLED 分岐の出現数が期待値と異なります \
         （見つかった数: {if_count}、期待値: 5）"
    );
    let gate_pattern = "if (FINE_BARRIER_ENABLED) {\n                    simdgroup_barrier(mem_flags::mem_none);\n                }";
    let occurrences = kernel_body.matches(gate_pattern).count();
    assert_eq!(
        occurrences, 1,
        "gemm_simdgroup_tiled の既定側（staged legacy `else` 節。テキスト無変更）の \
         FINE_BARRIER_ENABLED ゲート付き simdgroup_barrier(mem_flags::mem_none) 挿入の出現数が \
         期待値と異なります（見つかった数: {occurrences}、期待値: 1）"
    );

    // 直接ロード（direct-load）経路の目印コメントで staged 経路部分だけを
    // 切り出す（`gemm_simdgroup_tiled_source_uses_register_resident_fragment_arrays`
    // と同じ手法。hoisted ブロック側の同名 needle との取り違えを防ぐ）。
    let direct_load_marker = "// 直接ロード: device メモリから simdgroup ごとに直接";
    let staged_scope = &kernel_body[..kernel_body.find(direct_load_marker).expect(
        "gemm_simdgroup_tiled の direct-load 経路（else 節）の目印コメントが見つかりません",
    )];

    // 既定側（`else`。テキスト無変更のレガシー staged 経路）: staged
    // scope 内で末尾の出現（`rfind`）が b_frag ロード直後・MMA 発行直前に
    // 位置することを確認する（レガシー経路のテキストは #1293 で一切変更
    // していないため、この契約は不変のまま維持される）。
    let b_frag_load_pos = staged_scope
        .rfind("simdgroup_load(b_frag[c_],")
        .expect("B フラグメントロード（b_frag）が見つかりません");
    let barrier_pos = staged_scope
        .rfind("simdgroup_barrier(mem_flags::mem_none);")
        .expect("FINE_BARRIER_ENABLED ゲート付き simdgroup_barrier が見つかりません");
    let mma_pos = staged_scope
        .rfind("simdgroup_multiply_accumulate(acc[r][c_], a_frag[r], b_frag[c_], acc[r][c_]);")
        .expect("MMA 発行（simdgroup_multiply_accumulate）が見つかりません");

    assert!(
        b_frag_load_pos < barrier_pos && barrier_pos < mma_pos,
        "simdgroup_barrier(mem_flags::mem_none) は B フラグメントロード直後・MMA 発行直前に \
         位置する契約です（b_frag_load={b_frag_load_pos} barrier={barrier_pos} mma={mma_pos}）"
    );

    // K=2 段ブロック（`FRAG_LOAD_KSTEPS == 2`）側: staged scope 内で
    // `b_frag2` ロード直後・`a_frag2`/`b_frag2` を使う MMA 発行直前に位置
    // することを確認する（先頭の出現。`find` で k2 ブロック側を特定する）。
    let b_frag2_load_pos = staged_scope
        .find("simdgroup_load(b_frag2[ks][c_],")
        .expect("K=2 段ブロックの B フラグメントロード（b_frag2）が見つかりません");
    let barrier2_pos = staged_scope
        .find("simdgroup_barrier(mem_flags::mem_none);")
        .expect(
            "K=2 段ブロックの FINE_BARRIER_ENABLED ゲート付き simdgroup_barrier が見つかりません",
        );
    let mma2_pos = staged_scope
        .find("simdgroup_multiply_accumulate(acc[r][c_], a_frag2[ks][r], b_frag2[ks][c_], acc[r][c_]);")
        .expect("K=2 段ブロックの MMA 発行（simdgroup_multiply_accumulate）が見つかりません");
    assert!(
        b_frag2_load_pos < barrier2_pos && barrier2_pos < mma2_pos,
        "K=2 段ブロックの simdgroup_barrier(mem_flags::mem_none) は b_frag2 ロード直後・MMA 発行直前に \
         位置する契約です（b_frag2_load={b_frag2_load_pos} barrier={barrier2_pos} mma={mma2_pos}）"
    );

    // direct-load hoisted ブロック側（`kernel_body` 全体を使い、staged
    // scope より後ろに位置する `a_frag[ks][r]`/`b_frag[ks][c_]`〈2 次元
    // 配列。staged 経路の `a_frag2`/`b_frag2` とは別名〉ロードから
    // MMA 発行までの区間を検査する）。
    let hoisted_a_load_pos = kernel_body
        .find("simdgroup_load(a_frag[ks][r], a + (size_t)(p0 + kk_s)")
        .expect("direct-load hoisted ブロックの A フラグメントロードが見つかりません");
    let hoisted_barrier_pos = kernel_body[hoisted_a_load_pos..]
        .find("simdgroup_barrier(mem_flags::mem_none);")
        .map(|off| off + hoisted_a_load_pos)
        .expect("direct-load hoisted ブロックの FINE_BARRIER_ENABLED ゲート付き simdgroup_barrier が見つかりません");
    let hoisted_mma_pos = kernel_body[hoisted_barrier_pos..]
        .find(
            "simdgroup_multiply_accumulate(acc[r][c_], a_frag[ks][r], b_frag[ks][c_], acc[r][c_]);",
        )
        .map(|off| off + hoisted_barrier_pos)
        .expect("direct-load hoisted ブロックの MMA 発行が見つかりません");
    assert!(
        hoisted_a_load_pos < hoisted_barrier_pos && hoisted_barrier_pos < hoisted_mma_pos,
        "direct-load hoisted ブロックの simdgroup_barrier(mem_flags::mem_none) はフラグメント \
         ロード直後・MMA 発行直前に位置する契約です（a_load={hoisted_a_load_pos} \
         barrier={hoisted_barrier_pos} mma={hoisted_mma_pos}）"
    );
}

/// イシュー #1040 の証跡: `gemm_tiled_bias_act` が `GemmStrides`（lda/ldb/
/// trans_a/trans_b）を受け取り、転置パターン別の添字分岐（`crate::layout`
/// の `a_at`/`b_at` 参照実装と同じ式）を保持していることをロックする。
/// 将来の書き換えでこの分岐が誤って単純な密行優先添字へ巻き戻された
/// 場合に検出する（`gemm_metal_source_uses_simdgroup_matrix_instructions`
/// と同方針）。
#[test]
fn gemm_tiled_bias_act_source_retains_gemm_strides_transpose_branch() {
    for needle in [
        "struct GemmStrides {",
        "constant GemmStrides& st [[buffer(7)]]",
        "st.trans_a != 0",
        "st.trans_b != 0",
        "a[(size_t)a_col * (size_t)st.lda + (size_t)row]",
        "a[(size_t)row * (size_t)st.lda + (size_t)a_col]",
        "b[(size_t)col * (size_t)st.ldb + (size_t)b_row]",
        "b[(size_t)b_row * (size_t)st.ldb + (size_t)col]",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal に転置パターン別添字 `{needle}` が見つかりません"
        );
    }
}

/// `gemm_tiled_bias_act` の REQ-8 手動境界チェック（`row < m && a_col < k`・
/// `b_row < k && col < n`・C 書き込み時の `row < m && col < n`）が
/// `GemmStrides` 導入後も維持されていることをロックする（イシュー
/// #1040。カーネル境界検査規約「性能・最適化を理由に手動境界チェックを
/// 省略しない」への準拠を機械検証する）。
#[test]
fn gemm_tiled_bias_act_source_retains_req8_boundary_guards() {
    let kernel_start = GEMM_METAL_SOURCE
        .find("kernel void gemm_tiled_bias_act(")
        .expect("gemm_tiled_bias_act カーネルが見つかりません");
    let next_kernel_start = GEMM_METAL_SOURCE[kernel_start..]
        .find("\nkernel void gemm_simdgroup(")
        .map(|offset| kernel_start + offset)
        .expect("gemm_tiled_bias_act の後続カーネル境界が見つかりません");
    let kernel_body = &GEMM_METAL_SOURCE[kernel_start..next_kernel_start];

    for needle in [
        "row < m && a_col < k",
        "b_row < k && col < n",
        "row < m && col < n",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_tiled_bias_act に REQ-8 境界チェック `{needle}` が見つかりません"
        );
    }
}

/// イシュー #1138 の証跡: `gemm_simdgroup_tiled` の転置ロードゲート
/// `TRANS_A`/`TRANS_B`（function constant index 9/10。FINE_BARRIER_ENABLED
/// 〈#809・index 8〉の直後）が index まで含めて宣言されていることを
/// ロックする（#540/#538 の index 衝突再発防止として本規約に沿う）。
#[test]
fn gemm_metal_source_declares_trans_a_trans_b_function_constants() {
    for needle in [
        "constant bool TRANS_A [[function_constant(9)]];",
        "constant bool TRANS_B [[function_constant(10)]];",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal に転置ロードゲート `{needle}`（イシュー #1138）が見つかりません"
        );
    }
}

/// イシュー #1282 の証跡: 条件付き loop unroll ゲート `UNROLL_ACC_ENABLED`
/// （function constant index 11。TRANS_A/TRANS_B〈#1138・index 9/10〉の
/// 直後）が index まで含めて宣言されていることをロックする（#540/#538/
/// #1138 の index 衝突再発防止として本規約に沿う）。
#[test]
fn gemm_metal_source_declares_unroll_acc_enabled_function_constant() {
    assert!(
        GEMM_METAL_SOURCE.contains("constant bool UNROLL_ACC_ENABLED [[function_constant(11)]];"),
        "gemm.metal に条件付き loop unroll ゲート `UNROLL_ACC_ENABLED`（イシュー #1282）が見つかりません"
    );
}

/// イシュー #1282 の証跡: `gemm_simdgroup_tiled`（f32 本体）のアキュムレータ
/// 系ループ 6 ブロックが `if (UNROLL_ACC_ENABLED) { ... } else { ... }` で
/// 分岐し、`#pragma clang loop unroll(full)` が計 10 箇所（acc 初期化 外/内
/// 2・staged a_frag ロード 1・staged b_frag ロード 1・staged MMA 発行 外/内
/// 2・direct-load MMA 発行 外/内 2・エピローグストア 外/内 2）出現すること
/// をロックする。カーネル本体の切り出し（`gemm_simdgroup_tiled_kernel_body`）
/// で f16 側（本定数を参照しない。下記別テスト）を除外しているため、この
/// カウントは f32 経路の複製構造のみを検査する。
#[test]
fn gemm_simdgroup_tiled_source_gates_unroll_pragmas_behind_function_constant() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();

    let if_count = kernel_body.matches("if (UNROLL_ACC_ENABLED) {").count();
    assert_eq!(
        if_count, 6,
        "gemm_simdgroup_tiled の UNROLL_ACC_ENABLED 分岐ブロック数が 6 ではありません（見つかった数: {if_count}）"
    );

    let pragma_count = kernel_body
        .matches("#pragma clang loop unroll(full)")
        .count();
    // イシュー #2110: 協調ロード側の unroll pragma 4 個（`for (uint it = 0; it <
    // *_ITERS; ...)` 直前。別軸 `UNROLL_LOAD_ENABLED`）を除いた acc 系が 10 個。
    let load_pragma_count = kernel_body.matches("for (uint it = 0; it < ").count();
    assert_eq!(
        load_pragma_count, 4,
        "協調ロード unroll ループ数が 4 ではありません"
    );
    assert_eq!(
        pragma_count - load_pragma_count,
        10,
        "gemm_simdgroup_tiled の acc 系 #pragma clang loop unroll(full) 出現数が 10 ではありません（全体: {pragma_count}）"
    );
}

/// イシュー #1282 の証跡: `gemm_simdgroup_tiled_f16` は `UNROLL_ACC_ENABLED`
/// を参照しない（`crate::gemm::MetalGemm::pipeline_for_tile_f16` が常に
/// `false` を渡す no-op 契約。`shaders/gemm.metal` 側の f16 本体は本ファイル
/// の変更対象外）ことをロックする。
#[test]
fn gemm_simdgroup_tiled_f16_source_does_not_reference_unroll_acc() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    assert!(
        !kernel_body.contains("UNROLL_ACC_ENABLED"),
        "gemm_simdgroup_tiled_f16 が UNROLL_ACC_ENABLED を参照しています（イシュー #1282 のスコープ外）"
    );
    assert!(
        !kernel_body.contains("#pragma clang loop unroll(full)"),
        "gemm_simdgroup_tiled_f16 に #pragma clang loop unroll(full) が見つかりました（イシュー #1282 のスコープ外）"
    );
}

/// イシュー #1282/#1293 の証跡: `UNROLL_ACC_ENABLED` 分岐複製後も REQ-8
/// 手動境界チェック（`.claude/rules/coding-rust.md`「カーネル実装の境界
/// 検査」）が unroll 版・非 unroll 版の両方で維持されていることをロック
/// する。エピローグストアの `out_row >= dims.m`/`out_col >= dims.n` 早期
/// `continue` は分岐複製により出現数が 1→2 へ変わる契約（`if (UNROLL_ACC_
/// ENABLED)` ブロックと `else` ブロックそれぞれに 1 回ずつ）。direct-load
/// 経路の `a_row < dims.m`/`b_col < dims.n`（境界チェック本体）は #1293
/// の device hoisted ブロック（`FRAG_LOAD_DEVICE_HOISTED` 分岐。legacy
/// 経路と同一綴りを 1 回だけ使う設計）が追加されたことで 2→3 へ変わる
/// 契約（legacy 経路の unroll/非 unroll 各 1 回 + hoisted ブロック 1 回）。
#[test]
fn gemm_simdgroup_tiled_source_retains_req8_boundary_guards_in_both_unroll_variants() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for (needle, expected) in [
        // イシュー #3211: 交互配置 variant のストアにも REQ-8 ガードを維持したため
        // 2→3（unroll 版・非 unroll 版・交互配置版に 1 回ずつ。減らす方向の変更はしない）。
        ("if (out_row >= dims.m) {", 3),
        ("if (out_col >= dims.n) {", 3),
        ("if (a_row < dims.m) {", 3),
        ("if (b_col < dims.n) {", 3),
    ] {
        let occurrences = kernel_body.matches(needle).count();
        assert_eq!(
            occurrences, expected,
            "gemm_simdgroup_tiled の境界チェック `{needle}` の出現数が期待値と異なります \
             （見つかった数: {occurrences}、期待値: {expected}。UNROLL_ACC_ENABLED 分岐複製後も \
             unroll 版・非 unroll 版の両方で境界チェックを維持する契約）"
        );
    }
}

/// イシュー #1138 の証跡: `gemm_simdgroup_tiled` が `GemmStrides`
/// （`gemm_tiled_bias_act` と共用のレイアウト一致テスト対象。buffer index
/// 4）を受け取り、NT/TN/TT 用の転置フラグメントロード
/// （`simdgroup_load(..., true)`。A タイル・B タイルそれぞれ 1 箇所）を
/// staged 経路の kk ループに保持していることをロックする。
#[test]
fn gemm_simdgroup_tiled_source_retains_transpose_fragment_loads() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "constant GemmStrides& st [[buffer(4)]]",
        // イシュー #1970: 転置フラグメントロードの列項（それぞれ
        // wm_idx.../kk）が `smem_swizzle_col` で包まれた
        // （`enabled=false` では恒等へ畳み込まれ挙動は無変更）。
        "simdgroup_load(a_frag[r], tile_a + (size_t)kk * (size_t)lda + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1, kk, wm_idx * sub_bm + r * 8, BM), lda, ulong2(0), true);",
        "simdgroup_load(b_frag[c_], tile_b + (size_t)(wn_idx * sub_bn + c_ * 8) * (size_t)ldb + (size_t)smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2, wn_idx * sub_bn + c_ * 8, kk, BK), ldb, ulong2(0), true);",
        "if (TRANS_A) {",
        "if (TRANS_B) {",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled に転置フラグメントロード `{needle}`（イシュー #1138）が見つかりません"
        );
    }
}

/// イシュー #1138 の証跡: 転置ロード側の新規境界検査ヘルパ
/// （`tiled_at_group_in_bounds`/`tiled_at_elem_in_bounds`/
/// `tiled_bt_group_in_bounds`/`tiled_bt_elem_in_bounds`）が実在し、
/// 既存 5 ヘルパの本体を変更していないことをロックする。
#[test]
fn gemm_metal_source_declares_transpose_boundary_helpers() {
    for needle in [
        "inline bool tiled_at_group_in_bounds(",
        "inline bool tiled_at_elem_in_bounds(",
        "inline bool tiled_bt_group_in_bounds(",
        "inline bool tiled_bt_elem_in_bounds(",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal に転置ロード側境界ヘルパ `{needle}`（イシュー #1138）が見つかりません"
        );
    }
}

/// イシュー #1288/#1293/#1298/#1327/#1474/#1970 の証跡: ソーステキスト
/// 特殊化経路（`GEMM_SPEC_ENABLED`）が定義される `#ifdef` 分岐に 17 個の
/// `= GEMM_SPEC_*` リテラル代入（function constant 経路 17 宣言と 1:1
/// 対応。#1970 で XOR swizzle 軸 1 個〈index 17〉が追加され 16→17 へ
/// 増えた）が全て存在することをロックする。
#[test]
fn gemm_metal_source_declares_spec_ifdef_block_with_all_eighteen_defines() {
    assert!(
        GEMM_METAL_SOURCE.contains("#ifdef GEMM_SPEC_ENABLED"),
        "gemm.metal に #ifdef GEMM_SPEC_ENABLED 分岐（イシュー #1288）が見つかりません"
    );
    for needle in [
        "constant uint BM = GEMM_SPEC_BM;",
        "constant uint BN = GEMM_SPEC_BN;",
        "constant uint BK = GEMM_SPEC_BK;",
        "constant uint WM = GEMM_SPEC_WM;",
        "constant uint WN = GEMM_SPEC_WN;",
        "constant bool USE_TGP_STAGING = GEMM_SPEC_USE_TGP_STAGING;",
        "constant uint TGP_PAD = GEMM_SPEC_TGP_PAD;",
        "constant bool SWIZZLE_ENABLED = GEMM_SPEC_SWIZZLE_ENABLED;",
        "constant bool FINE_BARRIER_ENABLED = GEMM_SPEC_FINE_BARRIER_ENABLED;",
        "constant bool TRANS_A = GEMM_SPEC_TRANS_A;",
        "constant bool TRANS_B = GEMM_SPEC_TRANS_B;",
        "constant bool UNROLL_ACC_ENABLED = GEMM_SPEC_UNROLL_ACC_ENABLED;",
        "constant bool FRAG_LOAD_DEVICE_HOISTED = GEMM_SPEC_FRAG_LOAD_DEVICE_HOISTED;",
        "constant uint FRAG_LOAD_KSTEPS = GEMM_SPEC_FRAG_LOAD_KSTEPS;",
        "constant uint COOP_LOAD_LAYOUT = GEMM_SPEC_COOP_LOAD_LAYOUT;",
        "constant uint TILE_CLASS = GEMM_SPEC_TILE_CLASS;",
        "constant bool SPLIT_K_ENABLED = GEMM_SPEC_SPLIT_K_ENABLED;",
        "constant uint COOP_SMEM_SWIZZLE = GEMM_SPEC_COOP_SMEM_SWIZZLE;",
        "constant bool UNROLL_LOAD_ENABLED = GEMM_SPEC_UNROLL_LOAD_ENABLED;",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal の #ifdef GEMM_SPEC_ENABLED 分岐に `{needle}`（イシュー #1288/#1293/#1298/#1327/#1474/#1970）が見つかりません"
        );
    }
}

/// イシュー #1288/#1293/#1298/#1327/#1474/#1970 の証跡: `#ifdef
/// GEMM_SPEC_ENABLED` 導入後も `#else` 側の 19 個の function constant
/// 宣言（本番既定経路。#188/#538/#540/#809/#1138/#1282/#1293/#1298/
/// #1327/#1474/#1970 の各 index）がバイト同一で残っていることをロックする
/// （`crate::spec_source` へ移設した `SOURCE_SPECIALIZATION_ENABLED` 既定
/// `false` の裏付け——`#else` 側が変わっていなければ本番挙動は変わらない）。
#[test]
fn gemm_metal_source_else_branch_retains_all_eighteen_function_constants() {
    for needle in [
        "constant uint BM [[function_constant(0)]];",
        "constant uint BN [[function_constant(1)]];",
        "constant uint BK [[function_constant(2)]];",
        "constant uint WM [[function_constant(3)]];",
        "constant uint WN [[function_constant(4)]];",
        "constant bool USE_TGP_STAGING [[function_constant(5)]];",
        "constant uint TGP_PAD [[function_constant(6)]];",
        "constant bool SWIZZLE_ENABLED [[function_constant(7)]];",
        "constant bool FINE_BARRIER_ENABLED [[function_constant(8)]];",
        "constant bool TRANS_A [[function_constant(9)]];",
        "constant bool TRANS_B [[function_constant(10)]];",
        "constant bool UNROLL_ACC_ENABLED [[function_constant(11)]];",
        "constant bool FRAG_LOAD_DEVICE_HOISTED [[function_constant(12)]];",
        "constant uint FRAG_LOAD_KSTEPS [[function_constant(13)]];",
        "constant uint COOP_LOAD_LAYOUT [[function_constant(14)]];",
        "constant uint TILE_CLASS [[function_constant(15)]];",
        "constant bool SPLIT_K_ENABLED [[function_constant(16)]];",
        "constant uint COOP_SMEM_SWIZZLE [[function_constant(17)]];",
        "constant bool UNROLL_LOAD_ENABLED [[function_constant(18)]];",
        "constant bool FRAG_INTERLEAVE_ENABLED [[function_constant(19)]];",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal の #else 側（本番既定）に function constant 宣言 `{needle}` が見つかりません。\
             イシュー #1288/#1293/#1298/#1327/#1474/#1970 の #ifdef 導入で #else 側の内容が変わっている疑いがあります。"
        );
    }
}

/// イシュー #1298 の証跡: `gemm_simdgroup_tiled` の staged 協調ロード
/// 4 箇所（A-NN/A-T/B-NN/B-T）が `coop_load_flat_index` ヘルパを経由し、
/// `uint idx = vi * 4;` の直接記述が本体から消えヘルパ内の `return vi * 4;`
/// にのみ残っていることをロックする（`COOP_LOAD_LAYOUT` 分岐箇所の
/// 存在確認）。
#[test]
fn gemm_simdgroup_tiled_source_uses_coop_load_flat_index_helper() {
    for needle in [
        "uint idx = coop_load_flat_index(vi, BK, BM);",
        "uint idx = coop_load_flat_index(vi, BM, BK);",
        "uint idx = coop_load_flat_index(vi, BN, BK);",
        "uint idx = coop_load_flat_index(vi, BK, BN);",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal の gemm_simdgroup_tiled 協調ロードに `{needle}`（イシュー #1298）が見つかりません"
        );
    }
    // `gemm_simdgroup_tiled`（f32 版・本検査対象）に限定して判定する。ファイル末尾の
    // `gemm_simdgroup_tiled_hfrag`（`COOP_LOAD_LAYOUT`／`coop_load_flat_index` を
    // 参照しない no-op 契約。実装計画 §2.1）は意図的に `uint idx = vi * 4;` を
    // 直接記述する（f16 版が `vi * 8` を直接記述するのと同じ設計判断）ため、
    // 全文スキャンでは誤検知する。
    let tiled_body = gemm_simdgroup_tiled_kernel_body();
    assert_eq!(
        tiled_body.matches("uint idx = vi * 4;").count(),
        0,
        "coop_load_flat_index ヘルパ導入後も `uint idx = vi * 4;` が gemm_simdgroup_tiled 本体側に直接残っている\
         （ヘルパ経由への置換漏れの疑い）"
    );
    assert!(
        GEMM_METAL_SOURCE
            .contains("inline uint coop_load_flat_index(uint vi, uint rows, uint row_len) {"),
        "gemm.metal に coop_load_flat_index ヘルパ本体（イシュー #1298）が見つかりません"
    );
    assert!(
        GEMM_METAL_SOURCE.contains("return vi * 4;"),
        "coop_load_flat_index ヘルパ内の既定（LAYOUT=0）分岐 `return vi * 4;` が見つかりません"
    );
}

/// イシュー #1298 の証跡: `gemm_simdgroup_tiled_f16` は
/// `COOP_LOAD_LAYOUT`／`coop_load_flat_index` のいずれも参照しない
/// no-op 契約であることをソーステキストレベルで固定する
/// （`crate::gemm::MetalGemm::pipeline_for_tile_f16` が常に `0` を渡す
/// 契約の裏付け）。
#[test]
fn gemm_simdgroup_tiled_f16_source_does_not_reference_coop_load_constants() {
    // 本ファイル冒頭のヘルパ `gemm_simdgroup_tiled_f16_kernel_body()` を使う。
    // 末尾の `gemm_simdgroup_tiled_hfrag` はコメント中に `COOP_LOAD_LAYOUT` の語句を
    // 含み、ファイル末尾までの切り出しでは誤検知するため、次カーネル開始位置で
    // 区切るヘルパへ統一している（同ヘルパの doc「リスク・注意」参照）。
    let f16_body = gemm_simdgroup_tiled_f16_kernel_body();
    assert!(
        !f16_body.contains("COOP_LOAD_LAYOUT"),
        "gemm_simdgroup_tiled_f16 が COOP_LOAD_LAYOUT を参照している（no-op 契約違反）"
    );
    assert!(
        !f16_body.contains("coop_load_flat_index"),
        "gemm_simdgroup_tiled_f16 が coop_load_flat_index を参照している（no-op 契約違反）"
    );
}

/// イシュー #1970 の証跡: `gemm_simdgroup_tiled` の staged 協調ロード・
/// フラグメントロード計 20 箇所が `smem_swizzle_col` ヘルパを経由し、
/// A 箇所（協調ロード書き込み 2 + フラグメントロード 8 = 10）は
/// `COOP_SMEM_SWIZZLE >= 1`、B 箇所（同 10）は `COOP_SMEM_SWIZZLE >= 2`
/// をゲートに使っていること・direct-load 節（`else` 側。
/// `USE_TGP_STAGING=false`）には本ヘルパ呼び出しが一切現れないことを
/// ロックする（計画「S2」節・「2.2」節の 20 箇所という見積りの機械検証）。
#[test]
fn gemm_simdgroup_tiled_source_uses_smem_swizzle_col_helper() {
    assert!(
        GEMM_METAL_SOURCE.contains(
            "inline uint smem_swizzle_col(bool enabled, uint row, uint col, uint row_len) {"
        ),
        "gemm.metal に smem_swizzle_col ヘルパ本体（イシュー #1970）が見つかりません"
    );
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    let total_calls = kernel_body.matches("smem_swizzle_col(").count();
    assert_eq!(
        total_calls, 28,
        "gemm_simdgroup_tiled 本体内の smem_swizzle_col 呼び出しがちょうど 28 箇所で \
         あるはずです（見つかった数: {total_calls}）"
    );
    let a_gate_calls = kernel_body
        .matches("smem_swizzle_col(COOP_SMEM_SWIZZLE >= 1,")
        .count();
    assert_eq!(
        a_gate_calls, 14,
        "A タイル箇所（協調ロード書き込み 4〈#2110 の unroll_load 複製込み〉+ フラグメントロード 8\
         + 交互配置 variant 2〈#3211〉）の \
         COOP_SMEM_SWIZZLE >= 1 ゲート呼び出しが 14 箇所であるはずです \
         （見つかった数: {a_gate_calls}）"
    );
    let b_gate_calls = kernel_body
        .matches("smem_swizzle_col(COOP_SMEM_SWIZZLE >= 2,")
        .count();
    assert_eq!(
        b_gate_calls, 14,
        "B タイル箇所（協調ロード書き込み 4〈#2110 の unroll_load 複製込み〉+ フラグメントロード 8\
         + 交互配置 variant 2〈#3211〉）の \
         COOP_SMEM_SWIZZLE >= 2 ゲート呼び出しが 14 箇所であるはずです \
         （見つかった数: {b_gate_calls}）"
    );

    // direct-load 節（`else` 側）には smem_swizzle_col 呼び出しが一切
    // 現れないことを確認する（swizzle は staged 経路専用。ファイル冒頭
    // `smem_swizzle_col` doc comment「不変条件」参照）。
    let direct_load_marker = "// 直接ロード: device メモリから simdgroup ごとに直接";
    let direct_load_start = kernel_body.find(direct_load_marker).expect(
        "gemm_simdgroup_tiled の direct-load 経路（else 節）の目印コメントが見つかりません",
    );
    let staged_scope = &kernel_body[..direct_load_start];
    let staged_calls = staged_scope.matches("smem_swizzle_col(").count();
    assert_eq!(
        staged_calls, 28,
        "smem_swizzle_col 呼び出しは全て staged 経路（direct-load 目印コメントより前）に \
         収まっているはずです（staged 側で見つかった数: {staged_calls}）"
    );
}

/// イシュー #1970 の証跡: `gemm_simdgroup_tiled_f16`／`_hfrag`／`_te` は
/// `COOP_SMEM_SWIZZLE`／`smem_swizzle_col` のいずれも参照しない no-op
/// 契約であることをソーステキストレベルで固定する（`crate::gemm::
/// MetalGemm::pipeline_for_tile_f16` 等が常に `0` を渡す契約の裏付け。
/// `gemm_simdgroup_tiled_f16_source_does_not_reference_coop_load_
/// constants` と同型の設計）。
#[test]
fn f16_hfrag_te_kernels_do_not_reference_smem_swizzle() {
    for (label, body) in [
        (
            "gemm_simdgroup_tiled_f16",
            gemm_simdgroup_tiled_f16_kernel_body(),
        ),
        (
            "gemm_simdgroup_tiled_hfrag",
            gemm_simdgroup_tiled_hfrag_kernel_body(),
        ),
        (
            "gemm_simdgroup_tiled_te",
            gemm_simdgroup_tiled_te_kernel_body(),
        ),
    ] {
        assert!(
            !body.contains("COOP_SMEM_SWIZZLE"),
            "{label} が COOP_SMEM_SWIZZLE を参照している（no-op 契約違反）"
        );
        assert!(
            !body.contains("smem_swizzle_col"),
            "{label} が smem_swizzle_col を参照している（no-op 契約違反）"
        );
    }
}

/// イシュー #1288 の証跡: `gemm_simdgroup_tiled` のアキュムレータ配列
/// 容量が `GEMM_SPEC_ENABLED` 有無で `ACC_ROWS_CAP`/`ACC_COLS_CAP` へ切り
/// 替わり、特殊化側に 4 本の `static_assert`（範囲・整合性検査）が存在する
/// ことをロックする。
#[test]
fn gemm_simdgroup_tiled_source_declares_acc_cap_and_static_asserts() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "constexpr uint ACC_ROWS_CAP = GEMM_SPEC_ACC_ROWS;",
        "constexpr uint ACC_COLS_CAP = GEMM_SPEC_ACC_COLS;",
        "static_assert(ACC_ROWS_CAP >= 1 && ACC_ROWS_CAP <= 8,",
        "static_assert(ACC_COLS_CAP >= 1 && ACC_COLS_CAP <= 8,",
        "static_assert(ACC_ROWS_CAP == (GEMM_SPEC_BM / GEMM_SPEC_WM) / 8,",
        "static_assert(ACC_COLS_CAP == (GEMM_SPEC_BN / GEMM_SPEC_WN) / 8,",
        "constexpr uint MAX_ACC = 8;",
        "constexpr uint ACC_ROWS_CAP = MAX_ACC;",
        "constexpr uint ACC_COLS_CAP = MAX_ACC;",
        "simdgroup_float8x8 acc[ACC_ROWS_CAP][ACC_COLS_CAP];",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled に `{needle}`（イシュー #1288）が見つかりません"
        );
    }
}

/// イシュー #1288 の証跡: 直接ロード（direct-load）経路の f32 版
/// `gemm_simdgroup_tiled_f16` 側 `MAX_ACC` 固定確保（f16 経路は対象外。
/// 本イシューのスコープ外）が変更されていないことをロックする。
#[test]
fn gemm_simdgroup_tiled_f16_source_max_acc_unchanged() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    for needle in [
        "constexpr uint MAX_ACC = 8;",
        "MM_T a_frag[MAX_ACC];",
        "MM_T b_frag[MAX_ACC];",
        "ACC_T acc[MAX_ACC][MAX_ACC];",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_f16 の `{needle}` が変更されています（イシュー #1288 は f16 経路を対象外とする契約）"
        );
    }
}

/// イシュー #1293 の証跡: `gemm_simdgroup_tiled` の staged 経路（kk ループ）
/// が `FRAG_LOAD_KSTEPS == 2` ゲート、direct-load 経路（else 節）が
/// `FRAG_LOAD_DEVICE_HOISTED` ゲートで分岐し、既定側（`else`）が従来の
/// テキストのまま残っていることをロックする。
#[test]
fn gemm_simdgroup_tiled_source_gates_frag_load_candidates_behind_function_constants() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "if (FRAG_LOAD_KSTEPS == 2) {",
        "if (FRAG_LOAD_DEVICE_HOISTED) {",
        // staged 経路の既定（K=1）: 従来の 8 幅単一フラグメントループが
        // else 側にテキスト無変更のまま残ることの裏付け。
        "for (uint kk = 0; kk < BK; kk += 8) {",
        // direct-load 経路の既定（legacy）: 従来の `bk_full8` 宣言・
        // 蛇行走査ループが else 側にテキスト無変更のまま残ることの裏付け。
        "uint bk_full8 = (bk_eff / 8) * 8;",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled に `{needle}`（イシュー #1293）が見つかりません"
        );
    }
}

/// イシュー #1293 の証跡: `gemm_simdgroup_tiled_f16` は
/// `FRAG_LOAD_DEVICE_HOISTED`/`FRAG_LOAD_KSTEPS` のいずれも参照しない
/// （`crate::gemm::MetalGemm::pipeline_for_tile_f16` が常に既定値を渡す
/// no-op 契約。`UNROLL_ACC_ENABLED` と同型の設計判断）ことをロックする。
#[test]
fn gemm_simdgroup_tiled_f16_source_does_not_reference_frag_load_candidates() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    assert!(
        !kernel_body.contains("FRAG_LOAD_DEVICE_HOISTED"),
        "gemm_simdgroup_tiled_f16 が FRAG_LOAD_DEVICE_HOISTED を参照しています（イシュー #1293 のスコープ外）"
    );
    assert!(
        !kernel_body.contains("FRAG_LOAD_KSTEPS"),
        "gemm_simdgroup_tiled_f16 が FRAG_LOAD_KSTEPS を参照しています（イシュー #1293 のスコープ外）"
    );
}

/// イシュー #1327（E6 試作）の証跡: `gemm_simdgroup_tiled` の staged/
/// direct-load 選択が `if (USE_TGP_STAGING) {` の直接記述から
/// `const bool staging_active = (TILE_CLASS == 0) ? USE_TGP_STAGING :
/// (TILE_CLASS == 2);` ＋ `if (staging_active) {` へ置き換わっており、
/// 旧記述が本体から消えていることをロックする（2 ブロック本体〈境界
/// チェックを含む〉自体は複製・変更していない契約の裏付け）。
#[test]
fn gemm_simdgroup_tiled_source_gates_tile_class_behind_function_constant() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    let predicate_needle =
        "const bool staging_active = (TILE_CLASS == 0) ? USE_TGP_STAGING : (TILE_CLASS == 2);";
    assert_eq!(
        kernel_body.matches(predicate_needle).count(),
        1,
        "gemm_simdgroup_tiled に `{predicate_needle}`（イシュー #1327）が想定回数（1）存在しません"
    );
    assert_eq!(
        kernel_body.matches("if (staging_active) {").count(),
        1,
        "gemm_simdgroup_tiled に `if (staging_active) {{}}`（イシュー #1327）が想定回数（1）存在しません"
    );
    assert_eq!(
        kernel_body.matches("if (USE_TGP_STAGING) {").count(),
        0,
        "gemm_simdgroup_tiled に旧記述 `if (USE_TGP_STAGING) {{}}` がまだ残っています（イシュー #1327 で staging_active へ置き換える契約）"
    );
}

/// イシュー #1327（E6 試作）の証跡: タイルクラス領域ガード
/// （`if (tid_y >= region.rows || tid_x >= region.cols) { return; }`）が
/// `row0 = tid_y * BM;`（担当ブロック原点の算出）より前に存在することを
/// ロックする（領域外 threadgroup を row0/col0 算出前に弾く契約）。
#[test]
fn gemm_simdgroup_tiled_source_retains_region_guard_before_offset() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    let guard_needle = "if (tid_y >= region.rows || tid_x >= region.cols) {";
    let guard_pos = kernel_body.find(guard_needle).unwrap_or_else(|| {
        panic!("gemm_simdgroup_tiled に `{guard_needle}`（イシュー #1327）が見つかりません")
    });
    let row0_pos = kernel_body
        .find("uint row0 = tid_y * BM;")
        .unwrap_or_else(|| {
            panic!("gemm_simdgroup_tiled に `uint row0 = tid_y * BM;` が見つかりません")
        });
    assert!(
        guard_pos < row0_pos,
        "タイルクラス領域ガード（イシュー #1327）が row0 算出より後ろに置かれています"
    );
}

/// イシュー #1327 の証跡: `gemm_simdgroup_tiled_f16` は `TILE_CLASS`/
/// `region` のいずれも参照しない（`crate::gemm::MetalGemm::
/// pipeline_for_tile_f16` が常に `TileClass::Legacy`（`0`）を渡す no-op
/// 契約。`UNROLL_ACC_ENABLED`/`FRAG_LOAD_*` と同型の設計判断）ことを
/// ロックする。
#[test]
fn gemm_simdgroup_tiled_f16_source_does_not_reference_tile_class() {
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    assert!(
        !kernel_body.contains("TILE_CLASS"),
        "gemm_simdgroup_tiled_f16 が TILE_CLASS を参照しています（イシュー #1327 のスコープ外）"
    );
    assert!(
        !kernel_body.contains("region."),
        "gemm_simdgroup_tiled_f16 が region を参照しています（イシュー #1327 のスコープ外）"
    );
}

// === gemm_simdgroup_tiled_hfrag（half フラグメント／f32 累算候補。
// イシュー #1369・親 #1368 E9）の証跡 ===

/// イシュー #380 の証跡固定（イシュー #1369 で追記）: `gemm_simdgroup_f16`
/// 冒頭で確定した `MM_T`＝`simdgroup_half8x8`（A/B フラグメント）・
/// `ACC_T`＝`simdgroup_float8x8`（f32 累算）の typedef が、本番 f16 経路
/// （`gemm_simdgroup_tiled_f16`）で既に half 入力／float 累積として使われて
/// いることを機械的に固定する。E9（親 #1368）の前提「f16 経路を half 入力
/// ／float 累積へ切り替える」は本番経路で既に実現済みであることの裏付け
/// （実装計画 §1.1「現行構成の確認結果」）。
#[test]
fn gemm_simdgroup_tiled_f16_source_uses_half_fragments_and_f32_accumulator() {
    assert!(
        GEMM_METAL_SOURCE.contains("typedef simdgroup_half8x8 MM_T;"),
        "gemm.metal に `typedef simdgroup_half8x8 MM_T;` が見つかりません"
    );
    assert!(
        GEMM_METAL_SOURCE.contains("typedef simdgroup_float8x8 ACC_T;"),
        "gemm.metal に `typedef simdgroup_float8x8 ACC_T;` が見つかりません"
    );
    let kernel_body = gemm_simdgroup_tiled_f16_kernel_body();
    for needle in [
        "MM_T a_frag[MAX_ACC];",
        "MM_T b_frag[MAX_ACC];",
        "ACC_T acc[MAX_ACC][MAX_ACC];",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_f16 に `{needle}` が見つかりません（half フラグメント／f32 累算構成の裏付け）"
        );
    }
}

/// REQ-11 の証跡: `gemm_simdgroup_tiled_hfrag` が (a) half フラグメント
/// （`MM_T`）・f32 累算（`ACC_T`）・行列演算ユニット命令、(b) f32 入出力
/// （`device const float*`/`device float*`）を実際に使用していることを
/// ロックする（実装計画 §2.4 (a)(b)）。
#[test]
fn gemm_simdgroup_tiled_hfrag_source_uses_half_fragments_f32_io_and_matrix_unit_instructions() {
    let kernel_body = gemm_simdgroup_tiled_hfrag_kernel_body();
    for needle in [
        "device const float* a",
        "device const float* b",
        "device float* c",
        "MM_T a_frag[MAX_ACC];",
        "MM_T b_frag[MAX_ACC];",
        "ACC_T acc[MAX_ACC][MAX_ACC];",
        "simdgroup_load",
        "simdgroup_multiply_accumulate",
        "simdgroup_store",
        "half4(v)",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm.metal の gemm_simdgroup_tiled_hfrag に `{needle}` が見つかりません"
        );
    }
}

/// REQ-8 の証跡（実装計画 §2.4 (c)）: `gemm_simdgroup_tiled_hfrag` が
/// 協調ロードの境界ヘルパ（`gemm_simdgroup_tiled`〈f32 版〉と共有する
/// 8 関数）を使用し、エピローグの `out_row`/`out_col` 境界ガードを維持
/// していることをロックする。
#[test]
fn gemm_simdgroup_tiled_hfrag_source_retains_req8_boundary_guards() {
    let kernel_body = gemm_simdgroup_tiled_hfrag_kernel_body();
    for needle in [
        "tiled_block_out_of_range(row0, col0, dims)",
        "tiled_a_group_in_bounds(",
        "tiled_a_elem_in_bounds(",
        "tiled_b_group_in_bounds(",
        "tiled_b_elem_in_bounds(",
        "tiled_at_group_in_bounds(",
        "tiled_at_elem_in_bounds(",
        "tiled_bt_group_in_bounds(",
        "tiled_bt_elem_in_bounds(",
        "if (out_row >= dims.m) {",
        "if (out_col >= dims.n) {",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_hfrag に REQ-8 境界チェック `{needle}` が見つかりません"
        );
    }
}

/// イシュー #1138 と同型の証跡（実装計画 §2.4 (d)）: `gemm_simdgroup_tiled_hfrag`
/// が `TRANS_A`/`TRANS_B` 分岐・転置 `simdgroup_load`（`transpose_matrix=true`
/// 相当の第 4 引数 `true`）を持つことをロックする。
#[test]
fn gemm_simdgroup_tiled_hfrag_source_retains_transpose_branches() {
    let kernel_body = gemm_simdgroup_tiled_hfrag_kernel_body();
    for needle in [
        "if (TRANS_A) {",
        "if (TRANS_B) {",
        "lda, ulong2(0), true);",
        "ldb, ulong2(0), true);",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_hfrag に転置分岐 `{needle}` が見つかりません"
        );
    }
}

/// 実装計画 §2.4 (e) の証跡: `gemm_simdgroup_tiled_hfrag` が
/// `TILE_CLASS`/`FRAG_LOAD_DEVICE_HOISTED`/`FRAG_LOAD_KSTEPS`/
/// `COOP_LOAD_LAYOUT`/`UNROLL_ACC_ENABLED`/`USE_TGP_STAGING` のいずれも
/// 参照しない（本カーネルのスコープ境界。冒頭コメント参照）ことをロック
/// する。`gemm_simdgroup_tiled_f16_source_does_not_reference_*` 系と同型の
/// 設計判断。
#[test]
fn gemm_simdgroup_tiled_hfrag_source_does_not_reference_experimental_gates() {
    let kernel_body = gemm_simdgroup_tiled_hfrag_kernel_body();
    for needle in [
        "TILE_CLASS",
        "FRAG_LOAD_DEVICE_HOISTED",
        "FRAG_LOAD_KSTEPS",
        "COOP_LOAD_LAYOUT",
        "UNROLL_ACC_ENABLED",
        "USE_TGP_STAGING",
    ] {
        assert!(
            !kernel_body.contains(needle),
            "gemm_simdgroup_tiled_hfrag が `{needle}` を参照しています（本カーネルのスコープ外）"
        );
    }
}

/// 実装計画 §2.4 (f) の証跡（イシュー #1474 で index 16 の
/// `SPLIT_K_ENABLED` 追加に伴い 16→17 個・イシュー #1970 で index 17 の
/// `COOP_SMEM_SWIZZLE` 追加に伴い 17→18 個へ更新）: 18 個の function
/// constant 宣言
/// （`gemm_metal_source_declares_spec_ifdef_block_with_all_eighteen_defines`
/// が既に固定している宣言群）が `gemm_simdgroup_tiled_hfrag` の追加後も
/// 個数不変であることを再確認する（`gemm_simdgroup_tiled_hfrag` 自体は
/// 新規 function constant を追加しない契約。実装計画 §2.1
/// 「`gemm_simdgroup_tiled_tiled` の function constant index を再利用し
/// 新規追加しない」）。
#[test]
fn gemm_simdgroup_tiled_hfrag_introduces_no_new_function_constants() {
    let declared = GEMM_METAL_SOURCE.matches("[[function_constant(").count();
    // `gemm_metal_source_declares_spec_ifdef_block_with_all_eighteen_defines`
    // が個々の宣言文字列（index 0〜19 の 20 個。#2110 で index 18、#3211 で index 19 追加）を固定済みのため、本テストは
    // 総数のみを再確認する（`gemm_simdgroup_tiled_hfrag` が新規宣言を追加
    // していないことの裏付け）。
    assert_eq!(
        declared, 20,
        "function_constant 宣言の総数が想定外です（gemm_simdgroup_tiled_hfrag または他カーネルが新規 function constant を追加した疑い）"
    );
}

/// イシュー #1474 の証跡: `gemm_simdgroup_tiled`（f32 tiled 本体。
/// `SPLIT_K_ENABLED` 分岐追加）が split-K パス 1 の K 区間導出
/// （`k_begin`/`k_end`/`c_out` の算出・`tgid.z >= sk.partitions` の
/// 一様分岐 early return）を含み、`uint3 tgid` へ拡張されていることを
/// ロックする。
#[test]
fn gemm_simdgroup_tiled_source_contains_split_k_partition_derivation() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for needle in [
        "uint3 tgid [[threadgroup_position_in_grid]],",
        "constant SplitKParams& sk [[buffer(6)]],",
        "if (SPLIT_K_ENABLED) {",
        "uint part = tgid.z;",
        "if (part >= sk.partitions) {",
        "c_out = c + (size_t)part * (size_t)dims.m * (size_t)dims.n;",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled に split-K パス 1 の記述 `{needle}`（イシュー #1474）が見つかりません"
        );
    }
}

/// イシュー #1474 の証跡: `SplitKParams` 構造体（`TileClassRegion` 直後）
/// が repr(C) レイアウト一致契約どおり `partitions`/`k_per_partition`/
/// `reserved0`/`reserved1`（4 × uint32）で宣言されていることをロックする。
#[test]
fn gemm_metal_source_declares_split_k_params_struct() {
    assert!(
        GEMM_METAL_SOURCE.contains("struct SplitKParams {"),
        "gemm.metal に SplitKParams 構造体宣言（イシュー #1474）が見つかりません"
    );
    for needle in [
        "uint partitions;",
        "uint k_per_partition;",
        "uint reserved0;",
        "uint reserved1;",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal の SplitKParams 構造体に `{needle}`（イシュー #1474）が見つかりません"
        );
    }
}

/// イシュー #1474 の証跡（AC-4・REQ-8）: `gemm_splitk_reduce`（縮約パス 2）
/// が `atomic` 系 API を一切参照しない（各スレッドが独立した 1 要素を
/// 担当する設計。`docs/backend-metal-splitk-decision.md` §2 の設計方針）
/// ことをロックする。
#[test]
fn gemm_splitk_reduce_source_uses_no_atomics() {
    // `kernel void gemm_splitk_reduce(` の署名以降（コード本体のみ）を
    // 検査対象にする: 直前の説明コメントは「`atomic` は使わず」という
    // 日本語文中に `atomic` という語を含むため、コメントごと検査すると
    // 常に偽陽性になる（本テストが検証したいのは実際の MSL コードが
    // atomic 系 API を呼んでいないことであり、コメントの語句一致ではない）。
    let kernel_body = gemm_splitk_reduce_kernel_body();
    let code_only = kernel_body
        .find("kernel void gemm_splitk_reduce(")
        .map(|offset| &kernel_body[offset..])
        .expect("gemm_splitk_reduce カーネル署名が見つかりません");
    assert!(
        !code_only.contains("atomic"),
        "gemm_splitk_reduce が atomic 系 API を参照しています（実行順序に依存しない\
         決定的な縮約という設計方針〈#1474〉に反する）"
    );
}

/// イシュー #1474 の証跡（REQ-8）: `gemm_splitk_reduce` が縮約 grid の
/// M×N 境界を手動チェックし（`row >= dims.m || col >= dims.n`）、
/// パーティション昇順の固定順序ループ（`for (uint p = 0; p < sk.partitions; p++)`）
/// で Neumaier 改良版 Kahan 補償和（`comp` 補償項）により加算している
/// ことをロックする（実機実測で単純逐次加算が `(32,32,8192)` NN で
/// REQ-2 統一複合判定に不成立と判明し補償和へ変更した経緯は
/// `docs/perf/metal-gemm-splitk-two-pass.md` を参照）。
#[test]
fn gemm_splitk_reduce_source_has_boundary_check_and_ascending_loop() {
    let kernel_body = gemm_splitk_reduce_kernel_body();
    for needle in [
        "if (row >= dims.m || col >= dims.n) {",
        "for (uint p = 0; p < sk.partitions; p++) {",
        "float term = c_split[(size_t)p * plane + idx];",
        "c[idx] = acc + comp;",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_splitk_reduce に `{needle}`（イシュー #1474・REQ-8 境界検査／\
             固定順序縮約）が見つかりません"
        );
    }
}

/// イシュー #1474 の証跡: `gemm_simdgroup_tiled_f16`／`gemm_simdgroup_
/// tiled_hfrag` はいずれも `SPLIT_K_ENABLED`／`SplitKParams`／`c_out` を
/// 一切参照しない（split-K は f32 tiled 経路限定のスコープ。`crate::gemm::
/// MetalGemm::pipeline_for_tile_f16`／`pipeline_for_tile_hfrag` が常に
/// `split_k_enabled: false` を渡す no-op 契約と対応）。
#[test]
fn f16_and_hfrag_kernels_do_not_reference_split_k() {
    let f16_body = gemm_simdgroup_tiled_f16_kernel_body();
    let hfrag_body = gemm_simdgroup_tiled_hfrag_kernel_body();
    for needle in ["SPLIT_K_ENABLED", "SplitKParams", "c_out"] {
        assert!(
            !f16_body.contains(needle),
            "gemm_simdgroup_tiled_f16 が `{needle}` を参照しています（split-K は f32 tiled 限定のスコープ外）"
        );
        assert!(
            !hfrag_body.contains(needle),
            "gemm_simdgroup_tiled_hfrag が `{needle}` を参照しています（split-K は f32 tiled 限定のスコープ外）"
        );
    }
}

/// イシュー #1693 の証跡: `gemm_simdgroup_tiled_te`（`thread_elements()`
/// 方式候補カーネル）が MSL 標準 API `thread_elements()`・
/// `simdgroup_multiply_accumulate`・レーン座標 3 式（`crate::tile::
/// thread_elements_coord` と同一式）・9 境界ヘルパ呼び出し・エピローグの
/// 要素単位境界チェック・float4 ベクトルロード・転置分岐（`TRANS_A`/
/// `TRANS_B`）・シグネチャ 7 引数を実際に含んでいることをロックする。
#[test]
fn gemm_simdgroup_tiled_te_source_uses_thread_elements_and_matrix_unit_instructions() {
    let kernel_body = gemm_simdgroup_tiled_te_kernel_body();
    for needle in [
        "kernel void gemm_simdgroup_tiled_te(",
        "device const float* a [[buffer(0)]],",
        "device const float* b [[buffer(1)]],",
        "device float* c [[buffer(2)]],",
        "constant Dims& dims [[buffer(3)]],",
        "constant GemmStrides& st [[buffer(4)]],",
        "constant TileClassRegion& region [[buffer(5)]],",
        "constant SplitKParams& sk [[buffer(6)]],",
        "uint3 tgid [[threadgroup_position_in_grid]],",
        "(void)region;",
        "(void)sk;",
        "uint qid = simd_lane / 4;",
        "uint fm = (qid & 4) + ((simd_lane / 2) % 4);",
        "uint fn = (qid & 2) * 2 + (simd_lane % 2) * 2;",
        "thread_elements()",
        "simdgroup_multiply_accumulate",
        "tiled_block_out_of_range(row0, col0, dims)",
        "tiled_a_group_in_bounds",
        "tiled_a_elem_in_bounds",
        "tiled_at_group_in_bounds",
        "tiled_at_elem_in_bounds",
        "tiled_b_group_in_bounds",
        "tiled_b_elem_in_bounds",
        "tiled_bt_group_in_bounds",
        "tiled_bt_elem_in_bounds",
        "coop_load_flat_index",
        "if (TRANS_A) {",
        "if (TRANS_B) {",
        "reinterpret_cast<device const float4*>",
        "out_row < dims.m && out_col < dims.n",
        "out_row < dims.m && out_col + 1 < dims.n",
    ] {
        assert!(
            kernel_body.contains(needle),
            "gemm_simdgroup_tiled_te に `{needle}`（イシュー #1693）が見つかりません"
        );
    }
}

/// イシュー #1693 の証跡: `gemm_simdgroup_tiled_te` は本番専用の
/// function constant・direct-load 経路・split-K・タイルクラス分割を
/// 一切参照しない（カーネル冒頭コメント「スコープ境界」参照。
/// `crate::gemm::MetalGemm::pipeline_for_tile` の te ガードが非 staged
/// 候補・非 Legacy を拒否する契約と対応）。
#[test]
fn gemm_simdgroup_tiled_te_source_does_not_reference_out_of_scope_gates() {
    let kernel_body = gemm_simdgroup_tiled_te_kernel_body();
    for needle in [
        "simdgroup_load(",
        "simdgroup_store(",
        "USE_TGP_STAGING",
        "FINE_BARRIER_ENABLED",
        "UNROLL_ACC_ENABLED",
        "FRAG_LOAD_DEVICE_HOISTED",
        "FRAG_LOAD_KSTEPS",
        "COOP_LOAD_LAYOUT",
        "TILE_CLASS",
        "SPLIT_K_ENABLED",
        "sk.partitions",
        "c_out",
        "atomic",
    ] {
        assert!(
            !kernel_body.contains(needle),
            "gemm_simdgroup_tiled_te が `{needle}` を参照しています（イシュー #1693 のスコープ境界外）"
        );
    }
}

/// イシュー #1693 の証跡: レイアウト probe カーネル
/// `simdgroup_thread_elements_layout_probe`（`crate::gemm::MetalGemm::
/// diag_probe_thread_elements_layout` からのみ参照される診断専用カーネル）
/// が実在し、レーン数ガード（`simd_lane < 32`）・出力長ガードを含むことを
/// ロックする。
#[test]
fn gemm_metal_source_declares_thread_elements_layout_probe_kernel() {
    for needle in [
        "kernel void simdgroup_thread_elements_layout_probe(",
        "device const float* src [[buffer(0)]],",
        "device float* out [[buffer(1)]],",
        "constant uint& out_len [[buffer(2)]],",
        "simd_lane < 32",
        "simd_lane * 2 + 1 < out_len",
        "m.thread_elements()[0]",
        "m.thread_elements()[1]",
    ] {
        assert!(
            GEMM_METAL_SOURCE.contains(needle),
            "gemm.metal に simdgroup_thread_elements_layout_probe の `{needle}`（イシュー #1693）が見つかりません"
        );
    }
}

/// イシュー #1693 の証跡（AC-4 相当）: `gemm_splitk_reduce`（縮約パス 2）
/// が引き続き `atomic` 系 API を一切参照しない（追記〈bias 勾配
/// 縮約カーネル・te 候補カーネル・probe カーネル〉がこの既存契約を壊して
/// いないことを非後退確認する。`gemm_splitk_reduce_source_uses_no_atomics`
/// と同じ検査を te 追加後の状態で再確認する）。
#[test]
fn gemm_splitk_reduce_source_still_uses_no_atomics_after_te_addition() {
    let kernel_body = gemm_splitk_reduce_kernel_body();
    let code_only = kernel_body
        .find("kernel void gemm_splitk_reduce(")
        .map(|offset| &kernel_body[offset..])
        .expect("gemm_splitk_reduce カーネル署名が見つかりません");
    assert!(
        !code_only.contains("atomic"),
        "gemm_splitk_reduce が atomic 系 API を参照しています（イシュー #1693 追加後の非後退確認）"
    );
}

/// イシュー #2110 の証跡: 協調ロード unroll 軸 `UNROLL_LOAD_ENABLED` が
/// function constant index 18 として `COOP_SMEM_SWIZZLE`（17）の直後にちょうど
/// 1 回宣言され、`gemm_simdgroup_tiled` の協調ロード 4 ブロック（A-NN／A-T／
/// B-NN／B-T）が `if (UNROLL_LOAD_ENABLED) {` で 4 回だけ複製されていること、
/// 追加された full unroll pragma は協調ロード側の 4 個のみ（acc 系 10 個は
/// 別テストが固定）であることをロックする。
#[test]
fn gemm_simdgroup_tiled_source_gates_coop_load_unroll_behind_function_constant() {
    assert_eq!(
        GEMM_METAL_SOURCE
            .matches("constant bool UNROLL_LOAD_ENABLED [[function_constant(18)]];")
            .count(),
        1,
        "UNROLL_LOAD_ENABLED の function constant 宣言（index 18）がちょうど 1 回ではありません"
    );
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    assert_eq!(
        kernel_body.matches("if (UNROLL_LOAD_ENABLED) {").count(),
        4,
        "gemm_simdgroup_tiled の UNROLL_LOAD_ENABLED 分岐ブロック数が 4 ではありません"
    );
    // 協調ロード側の固定反復数化: A／B 各 2 ブロックが `it < *_ITERS` ループを持つ。
    assert_eq!(kernel_body.matches("it < A_ITERS").count(), 2);
    assert_eq!(kernel_body.matches("it < B_ITERS").count(), 2);
    // 部分反復ガード（省略すると cand6 の B 等で範囲外へ書く）。
    assert_eq!(kernel_body.matches("if (vi < a_vecs) {").count(), 2);
    assert_eq!(kernel_body.matches("if (vi < b_vecs) {").count(), 2);
    // pragma 総数 = acc 系 10 + 協調ロード 4。
    assert_eq!(
        kernel_body
            .matches("#pragma clang loop unroll(full)")
            .count(),
        14,
        "acc 系 10 + 協調ロード 4 の計 14 ではありません"
    );
}

/// イシュー #2110 / REQ-8 の証跡: 協調ロードの手動境界検査（`tiled_*_group_in_bounds`
/// 判定とスカラー 0 埋めフォールバック）が unroll_load 版・非 unroll_load 版の
/// 両方に残っていること（各 variant で 4 ブロック分 = 合計 8 と、0 埋め
/// 三項式が 8 箇所）をロックする。整列可否による分岐ロードは #808 で不採用。
#[test]
fn gemm_simdgroup_tiled_source_retains_req8_boundary_guards_in_both_unroll_load_variants() {
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    for (needle, expected) in [
        ("tiled_at_group_in_bounds(", 2),
        ("tiled_a_group_in_bounds(", 2),
        ("tiled_bt_group_in_bounds(", 2),
        ("tiled_b_group_in_bounds(", 2),
        ("tiled_at_elem_in_bounds(", 2),
        ("tiled_a_elem_in_bounds(", 2),
        ("tiled_bt_elem_in_bounds(", 2),
        ("tiled_b_elem_in_bounds(", 2),
    ] {
        let occurrences = kernel_body.matches(needle).count();
        assert_eq!(
            occurrences, expected,
            "`{needle}` の出現数が期待値と異なります（見つかった数: {occurrences}、期待値: {expected}。\
             unroll_load 版・非 unroll_load 版の両方で境界検査を維持する契約）"
        );
    }
}

/// イシュー #2110 の証跡: `gemm_simdgroup_tiled_f16`／`_hfrag`／`_te` は
/// `UNROLL_LOAD_ENABLED` を参照しない no-op 契約（ホスト側は常に `false`）。
#[test]
fn other_gemm_kernels_do_not_reference_unroll_load() {
    for (name, body) in [
        ("f16", gemm_simdgroup_tiled_f16_kernel_body()),
        ("hfrag", gemm_simdgroup_tiled_hfrag_kernel_body()),
    ] {
        assert!(
            !body.contains("UNROLL_LOAD_ENABLED"),
            "gemm_simdgroup_tiled_{name} が UNROLL_LOAD_ENABLED を参照しています（no-op 契約違反）"
        );
    }
}

/// イシュー #3211 の証跡: simdgroup 交互配置軸 `FRAG_INTERLEAVE_ENABLED` が
/// function constant index 19 として `UNROLL_LOAD_ENABLED`（18）の直後にちょうど
/// 1 回宣言され、ソーステキスト特殊化経路（`#ifdef GEMM_SPEC_ENABLED` 側）の束縛も
/// 1 回であること、実効条件 `FRAG_INTERLEAVE_ACTIVE` が TILE_CLASS・staged・
/// FRAG_LOAD_KSTEPS・UNROLL_ACC・split-K で no-op になる形で定義されていること、
/// 新 variant が `8 * WM`／`8 * WN` ストライドでロードとストアを行うこと、
/// `if (FRAG_INTERLEAVE_ACTIVE)` 系の分岐がロード 1・ストア 1 であること、
/// 新 variant に unroll pragma を足していない（総数 14 のまま）ことをロックする。
#[test]
fn gemm_simdgroup_tiled_source_gates_frag_interleave_behind_function_constant() {
    assert_eq!(
        GEMM_METAL_SOURCE
            .matches("constant bool FRAG_INTERLEAVE_ENABLED [[function_constant(19)]];")
            .count(),
        1,
        "FRAG_INTERLEAVE_ENABLED の function constant 宣言（index 19）がちょうど 1 回ではありません"
    );
    assert_eq!(
        GEMM_METAL_SOURCE
            .matches("constant bool FRAG_INTERLEAVE_ENABLED = GEMM_SPEC_FRAG_INTERLEAVE_ENABLED;")
            .count(),
        1,
        "特殊化経路（#ifdef 側）の FRAG_INTERLEAVE_ENABLED 束縛がちょうど 1 回ではありません"
    );
    let kernel_body = gemm_simdgroup_tiled_kernel_body();
    assert!(
        kernel_body.contains(
            "const bool FRAG_INTERLEAVE_ACTIVE = FRAG_INTERLEAVE_ENABLED && TILE_CLASS == 0\n        && USE_TGP_STAGING && FRAG_LOAD_KSTEPS == 1 && !UNROLL_ACC_ENABLED && !SPLIT_K_ENABLED;"
        ),
        "FRAG_INTERLEAVE_ACTIVE の実効条件が計画（#3211）と異なります"
    );
    assert_eq!(
        kernel_body
            .matches("else if (FRAG_INTERLEAVE_ACTIVE) {")
            .count(),
        1,
        "交互配置 variant の kk ループ分岐がちょうど 1 回ではありません"
    );
    assert_eq!(
        kernel_body.matches("if (FRAG_INTERLEAVE_ACTIVE) {").count(),
        2,
        "FRAG_INTERLEAVE_ACTIVE 分岐（kk ループの else if + ストアの if）が 2 回ではありません"
    );
    // 交互配置のストライドでロード・ストアする（8*WM／8*WN）。
    assert!(kernel_body.contains("const uint FRAG_ROW_STEP = 8 * WM;"));
    assert!(kernel_body.contains("const uint FRAG_COL_STEP = 8 * WN;"));
    assert!(kernel_body.contains("uint a_row = frag_row_base + r * FRAG_ROW_STEP;"));
    assert!(kernel_body.contains("uint b_col_il = frag_col_base + c_ * FRAG_COL_STEP;"));
    assert!(
        kernel_body.contains("uint out_row = row0 + frag_row_base + r * FRAG_ROW_STEP;"),
        "交互配置 variant のストア原点（行）が見つかりません"
    );
    assert!(
        kernel_body.contains("uint out_col = col0 + frag_col_base + c_ * FRAG_COL_STEP;"),
        "交互配置 variant のストア原点（列）が見つかりません"
    );
    // 新 variant に unroll pragma を足さない（acc 系 10 + 協調ロード 4 = 14 のまま）。
    assert_eq!(
        kernel_body
            .matches("#pragma clang loop unroll(full)")
            .count(),
        14,
        "交互配置 variant 追加後も unroll pragma 総数は 14 のままのはずです"
    );
}

/// イシュー #3211 の証跡: `gemm_simdgroup_tiled_f16`／`_hfrag`／`_te`／
/// `gemm_splitk_reduce` は `FRAG_INTERLEAVE_ENABLED` を参照しない no-op 契約。
#[test]
fn other_gemm_kernels_do_not_reference_frag_interleave() {
    for (name, body) in [
        ("f16", gemm_simdgroup_tiled_f16_kernel_body()),
        ("hfrag", gemm_simdgroup_tiled_hfrag_kernel_body()),
        ("te", gemm_simdgroup_tiled_te_kernel_body()),
        ("splitk_reduce", gemm_splitk_reduce_kernel_body()),
    ] {
        assert!(
            !body.contains("FRAG_INTERLEAVE"),
            "gemm_{name} が FRAG_INTERLEAVE を参照しています（no-op 契約違反）"
        );
    }
}

/// `gemm_tiled_strided_batched`（イシュー #4892）が `gemm_tiled_bias_act` と同じ K 方向の FMA 順・REQ-8 の手動
/// 境界チェック・転置分岐を持ち、バッチ offset を 64 bit で計算し z の範囲ガードを持つことをロックする。
#[test]
fn gemm_tiled_strided_batched_source_retains_fma_order_and_guards() {
    let start = GEMM_METAL_SOURCE
        .find("kernel void gemm_tiled_strided_batched(")
        .expect("gemm_tiled_strided_batched カーネルが見つかりません");
    let body = &GEMM_METAL_SOURCE[start..];
    for needle in [
        "acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);",
        "row < m && a_col < k",
        "b_row < k && col < n",
        "row < m && col < n",
        "st.trans_a != 0",
        "st.trans_b != 0",
        "gid.z >= bb.batch_count",
        "ni * (size_t)bb.a_sn + gi * (size_t)bb.a_sg",
    ] {
        assert!(
            body.contains(needle),
            "gemm_tiled_strided_batched に `{needle}` が見つかりません"
        );
    }
}
/// 行方向 bias 融合のバッチ版（イシュー #4917）が bias なし版と同じ累積・境界チェックを保ち、bias 添字の
/// 境界検査を持ち、MMA を使わないことをロックする。
#[test]
fn gemm_batched_bias_kernels_retain_fma_order_and_guards() {
    let start = GEMM_METAL_SOURCE
        .find("kernel void gemm_tiled_strided_batched_bias(")
        .expect("gemm_tiled_strided_batched_bias が見つかりません");
    let body = &GEMM_METAL_SOURCE[start..];
    for needle in [
        "acc = fma(tile_a[lid.y][i], tile_b[i][lid.x], acc);",
        "row < m && a_col < k",
        "b_row < k && col < n",
        "row < m && col < n",
        "gid.z >= bb.batch_count",
        "bi < (size_t)bias_len",
        "float v = acc + bias[bi];",
        "gemm_rb_body<2, true>(",
        "gemm_rb_body<4, true>(",
    ] {
        assert!(
            body.contains(needle),
            "bias 版カーネルに `{needle}` が見つかりません"
        );
    }
    let rb = &GEMM_METAL_SOURCE[GEMM_METAL_SOURCE
        .find("static inline void gemm_rb_body(")
        .unwrap()..start];
    for needle in [
        "bi >= (size_t)bias_len",
        "v += bias[bi];",
        "gemm_rb_body<4, false>(",
        "gemm_rb_body<2, false>(",
    ] {
        let hay = if needle.starts_with("gemm_rb_body") {
            GEMM_METAL_SOURCE
        } else {
            rb
        };
        assert!(hay.contains(needle), "`{needle}` が見つかりません");
    }
    for banned in ["simdgroup_multiply_accumulate", "fast::"] {
        assert!(!body.contains(banned) && !rb.contains(banned));
    }
}
/// レジスタブロッキング版（イシュー #4893）が K 方向の FMA 順・REQ-8 の手動境界チェック・64 bit offset・
/// z ガードを保ち、simdgroup MMA を使わないことをロックする。
#[test]
fn gemm_regblock_source_retains_fma_order_and_guards() {
    let start = GEMM_METAL_SOURCE
        .find("static inline void gemm_rb_body(")
        .expect("gemm_rb_body が見つかりません");
    let end = GEMM_METAL_SOURCE[start..]
        .find("kernel void gemm_tiled_strided_batched_rb4(")
        .expect("rb4 カーネルが見つかりません")
        + start;
    let body = &GEMM_METAL_SOURCE[start..end];
    for needle in [
        "acc[i][j] = fma(ar_[i], br_[j], acc[i][j]);",
        "for (uint kk = 0; kk < TILE; kk++)",
        "uint num_tiles = k / TILE + ((k % TILE != 0) ? 1u : 0u);",
        "grow < (size_t)m && gk < (size_t)k",
        "gbk < (size_t)k && gcol < (size_t)n",
        "row < (size_t)m && col < (size_t)n",
        "acc[i][j] = 0.0;",
        "st.trans_a != 0",
        "st.trans_b != 0",
        "ni * (size_t)bb.a_sn + gi * (size_t)bb.a_sg",
        "(size_t)tgid.y * (size_t)BLK",
    ] {
        assert!(
            body.contains(needle),
            "gemm_rb_body に `{needle}` が見つかりません"
        );
    }
    for banned in [
        "simdgroup_multiply_accumulate",
        "simdgroup_matrix",
        "fast::",
    ] {
        assert!(
            !body.contains(banned),
            "gemm_rb_body に `{banned}` は使えません"
        );
    }
    let tail = &GEMM_METAL_SOURCE[end..];
    // rb4・rb2・bias_rb2・bias_rb4 の各 1 個。境界ガードは全カーネルで必須。
    assert_eq!(tail.matches("tgid.z >= bb.batch_count").count(), 4);
    for k in [
        "kernel void gemm_tiled_strided_batched_bias_rb2(",
        "kernel void gemm_tiled_strided_batched_bias_rb4(",
    ] {
        assert!(tail.contains(k), "`{k}` が見つかりません");
    }
    assert!(tail.contains("kernel void gemm_tiled_strided_batched_rb2("));
}
