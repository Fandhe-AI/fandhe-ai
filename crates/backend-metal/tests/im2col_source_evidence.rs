//! イシュー #1768: `crates/backend-metal/src/shaders/im2col.metal` が
//! 想定どおりのカーネル・数値契約を実装していることを文字列パターンで
//! 機械検証する（`scan_source_evidence.rs`・`constant_pad_source_
//! evidence.rs` と同型。`objc2` 系 FFI に触れないため Linux（本実装
//! 環境・CI）でも実行できる）。
//!
//! カーネル実行結果そのものの正しさ（bit 一致）は macOS 実機限定の
//! `im2col_col2im_parity.rs`（`#[ignore]`）が担う。本テストは
//! ソーステキストの構造的な契約（`#include` の順序・`Im2colDims` の
//! フィールド数・REQ-8 境界検査の存在・`im2col_f32` が算術を含まない
//! こと・`col2im_f32` が binary64 ソフトウェアエミュレーションを使う
//! こと・座標計算の符号判定順序）を固定する。

const SRC: &str = include_str!("../src/shaders/im2col.metal");

/// `#include <metal_stdlib>` → `using namespace metal;` の順（他の
/// shader ファイルと同じ規約）。
#[test]
fn include_precedes_using_namespace() {
    let include_pos = SRC.find("#include <metal_stdlib>").expect("include");
    let using_pos = SRC.find("using namespace metal;").expect("using");
    assert!(include_pos < using_pos);
}

/// 入口 4 本が宣言されている。
#[test]
fn declares_four_kernels() {
    for name in [
        "im2col_f32",
        "im2col_f32_i32",
        "col2im_f32",
        "col2im_f32_i32",
    ] {
        assert_eq!(
            SRC.matches(&format!("kernel void {name}(")).count(),
            1,
            "{name}"
        );
    }
}

/// `kernel void <name>(` から次の `kernel void` の手前（なければ末尾）までの区間。
fn entry_section(name: &str) -> &'static str {
    let head = format!("kernel void {name}(");
    let start = SRC.find(&head).expect(name);
    let rest = &SRC[start + head.len()..];
    let end = rest
        .find("kernel void ")
        .map_or(SRC.len(), |e| start + head.len() + e);
    &SRC[start..end]
}

/// 入口ごとに、対応する添字型（`long`／`int`）で正しい本体だけを呼ぶ（入れ替えで落ちる）。
#[test]
fn entries_call_shared_bodies_with_index_type() {
    let table = [
        (
            "im2col_f32",
            "im2col_body<long, false>(in, out, dims, 0u, gid);",
            "im2col_body<int",
        ),
        (
            "im2col_f32_i32",
            "im2col_body<int, false>(in, out, dims, 0u, gid);",
            "im2col_body<long",
        ),
        (
            "col2im_f32",
            "col2im_body<long, false>(d_col, out, dims, 0u, gid);",
            "col2im_body<int",
        ),
        (
            "col2im_f32_i32",
            "col2im_body<int, false>(d_col, out, dims, 0u, gid);",
            "col2im_body<long",
        ),
    ];
    for (name, want, other) in table {
        let sec = entry_section(name);
        assert_eq!(sec.matches(want).count(), 1, "{name}: {want}");
        assert!(
            !sec.contains(other),
            "{name}: 別の添字型 {other} を呼んでいる"
        );
    }
}

/// 本体 2 つ（`template <typename IDX>`）から入口手前までの範囲。
fn bodies() -> &'static str {
    let start = SRC
        .find("template <typename IDX, bool KMAJOR>")
        .expect("template");
    let end = SRC.find("// ---- 入口 4 本").expect("entries");
    &SRC[start..end]
}

/// 本体は添字型を `IDX` でしか書かない（`long`／`int` の語が現れない）。
/// `ulong acc` と `uint` は別トークンなので許す。
#[test]
fn bodies_name_no_concrete_index_type() {
    let code: String = bodies()
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    for tok in code.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        assert!(tok != "long" && tok != "int", "本体に具体型 `{tok}`");
    }
    assert_eq!(code.matches("ulong acc").count(), 1);
}

/// バッファ index 0〜2（`in`／`d_col`・`out`・`dims`）の宣言。入口 4 本に k-major 入口 2 本（#5040）を足した数。
#[test]
fn declares_expected_buffer_indices() {
    assert_eq!(
        SRC.matches("device const float* in [[buffer(0)]]").count(),
        3
    );
    assert_eq!(
        SRC.matches("device const float* d_col [[buffer(0)]]")
            .count(),
        3
    );
    assert_eq!(SRC.matches("device float* out [[buffer(1)]]").count(), 6);
    assert_eq!(
        SRC.matches("constant Im2colDims& dims [[buffer(2)]]")
            .count(),
        6
    );
}

/// `struct Im2colDims` は 19 フィールド（`crate::im2col_model::
/// Im2colDims` と同数）。
#[test]
fn im2col_dims_struct_has_19_fields() {
    let start = SRC.find("struct Im2colDims {").expect("struct Im2colDims");
    let end = SRC[start..].find("};").expect("struct end") + start;
    let body = &SRC[start..end];
    let field_count = body.matches("uint ").count();
    assert_eq!(field_count, 19, "Im2colDims は 19 フィールドのはず");
}

/// REQ-8 境界検査（`gid >= dims.numel`）が両本体（入口 4 本すべてが通る）に存在する。
#[test]
fn both_kernels_have_bounds_check() {
    assert_eq!(SRC.matches("if (gid >= dims.numel) {").count(), 2);
}

/// im2col 本体は binary64 ソフトウェアエミュレーション（`im2col_f64_` 系）を呼ばない
/// （算術を含まない純粋コピー）。
#[test]
fn im2col_body_contains_no_f64_emulation_calls() {
    let start = SRC.find("inline void im2col_body(").expect("im2col_body");
    let end = SRC.find("inline void col2im_body(").expect("col2im_body");
    let body = &SRC[start..end];
    assert!(!body.contains("im2col_f64_widen("));
    assert!(!body.contains("im2col_f64_add("));
    assert!(!body.contains("im2col_f64_narrow("));
}

/// col2im 本体は widen／add／narrow を使い `mul` は使わない。蓄積は `ulong acc` への
/// (kh, kw) 昇順の逐次加算 1 行のまま。
#[test]
fn col2im_body_uses_f64_emulation() {
    let start = SRC.find("inline void col2im_body(").expect("col2im_body");
    let end = SRC.find("// ---- 入口 4 本").expect("entries");
    let body = &SRC[start..end];
    assert!(body.contains("ulong acc = im2col_f64_widen(as_type<uint>(0.0f));"));
    assert!(
        body.contains(
            "acc = im2col_f64_add(acc, im2col_f64_widen(as_type<uint>(d_col[col_idx])));"
        )
    );
    assert!(body.contains("out[gid] = as_type<float>(im2col_f64_narrow(acc));"));
    assert!(body.contains("for (uint kh_ = 0; kh_ < dims.kh; kh_++) {"));
    assert!(body.contains("for (uint kw_ = 0; kw_ < dims.kw; kw_++) {"));
    assert!(!body.contains("im2col_f64_mul("));
}

/// soft-f64 の補助関数部（本体の見出しコメントより前）は添字型に依存しない。
#[test]
fn soft_f64_helpers_are_independent_of_index_type() {
    let end = SRC
        .find("// ---- im2col／col2im 本体")
        .expect("bodies header");
    assert!(!SRC[..end].contains("IDX"));
}

/// 座標計算は剰余を取る前に符号判定する（C の負数 `%` の符号曖昧性を
/// 避けるため。`kernels_im2col.rs::col2im_checks_sign_before_modulo`
/// と同じ意図の Metal 版検証）。
#[test]
fn col2im_checks_sign_before_modulo() {
    let idx_h = SRC
        .find("if (num_h < 0) continue;")
        .expect("num_h sign check");
    let mod_h = SRC
        .find("if (num_h % (IDX)dims.sh != 0) continue;")
        .expect("num_h modulo");
    assert!(idx_h < mod_h);
    let idx_w = SRC
        .find("if (num_w < 0) continue;")
        .expect("num_w sign check");
    let mod_w = SRC
        .find("if (num_w % (IDX)dims.sw != 0) continue;")
        .expect("num_w modulo");
    assert!(idx_w < mod_w);
}

/// 座標計算・添字演算は符号付き（`IDX` = `long`／`int`）で行う（`ulong` の即座のラップ
/// アラウンドを避けるため）。
#[test]
fn coordinate_arithmetic_uses_signed_index_type() {
    assert!(SRC.contains("IDX h = oh * (IDX)dims.sh"));
    assert!(SRC.contains("IDX w = ow * (IDX)dims.sw"));
}

/// k-major 入口 2 本（#5040）: `int` 本体の `KMAJOR = true` だけを呼び、`col_ld` は buffer(3)。
#[test]
fn kmajor_entries_use_int_index_and_col_ld_at_buffer_3() {
    for (name, want) in [
        (
            "im2col_kmajor_f32_i32",
            "im2col_body<int, true>(in, out, dims, col_ld, gid);",
        ),
        (
            "col2im_kmajor_f32_i32",
            "col2im_body<int, true>(d_col, out, dims, col_ld, gid);",
        ),
    ] {
        let sec = entry_section(name);
        assert_eq!(sec.matches(want).count(), 1, "{name}");
        assert_eq!(
            sec.matches("constant uint& col_ld [[buffer(3)]]").count(),
            1,
            "{name}"
        );
        assert!(!sec.contains("<long"), "{name}: 64bit 添字は使わない");
    }
}

/// 既存 4 入口は配置引数を定数 `false`／`0u` で渡す（生成コードを従来から変えない）。
#[test]
fn legacy_entries_pass_constant_layout_arguments() {
    for name in [
        "im2col_f32",
        "im2col_f32_i32",
        "col2im_f32",
        "col2im_f32_i32",
    ] {
        let sec = entry_section(name);
        assert_eq!(sec.matches(", false>(").count(), 1, "{name}");
        assert_eq!(sec.matches(", 0u, gid);").count(), 1, "{name}");
    }
}

/// k-major の im2col は pad 列（`n >= n_batch`）へ 0 を書き、col2im は `col_ld` 超えの列を読まない
/// （REQ-8）。
#[test]
fn kmajor_bodies_keep_bounds_checks() {
    assert!(SRC.contains("if (n >= (IDX)dims.n_batch) {\n            out[gid] = 0.0f;"));
    assert!(SRC.contains("if (col_j >= (IDX)col_ld) continue;"));
}

/// 並べ替え 2 本（#5040）の証跡: 境界検査・bias の加算式・ReLU の式・pad 列への 0 書き込み・
/// 64bit 添字を使わないこと。
#[test]
fn reorder_kernels_evidence() {
    let to_nchw = entry_section("conv_cols_to_nchw_f32");
    assert!(to_nchw.contains("if (gid.x >= p || gid.y >= cout || gid.z >= n_batch) {"));
    assert!(to_nchw.contains("v = v + bias[gid.y];"));
    assert!(to_nchw.contains("v = v > 0.0f ? v : 0.0f;"));
    // bias なしでは加算しない（`-0.0f` を保つ）。
    assert!(to_nchw.contains("if (has_bias != 0u) {"));
    assert!(!to_nchw.contains("long"));

    let to_cols = entry_section("conv_nchw_to_cols_f32");
    assert!(to_cols.contains("if (gid.y >= cout) {"));
    assert!(to_cols.contains("if (gid.x >= p) {"));
    assert!(to_cols.contains("} else if (gid.z == n_batch) {"));
    assert!(to_cols.contains("if (gid.x < np_pad - valid) {"));
    assert!(to_cols.contains("= 0.0f;"));
    assert!(!to_cols.contains("long"));
}
