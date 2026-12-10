//! broadcast 付き `add`／`mul` カーネルの文字列証跡テスト（Metal 実機不要・Linux CI で回る）。
//! 手動境界チェック（REQ-8）と、起動側が共通のコンパイルオプションを使うことを固定する。

const MSL: &str = include_str!("../src/shaders/elementwise.metal");
const HOST: &str = include_str!("../src/elementwise.rs");

#[test]
fn bcast_kernels_keep_manual_bounds_check() {
    assert!(MSL.contains("kernel void ew_add_bcast_f32("));
    assert!(MSL.contains("kernel void ew_mul_bcast_f32("));
    let body = MSL
        .split("#define EW_BCAST_BODY(OP)")
        .nth(1)
        .and_then(|s| s.split("kernel void").next())
        .expect("EW_BCAST_BODY");
    assert!(body.contains("if (idx < numel)"));
}

#[test]
fn bcast_pipelines_share_library_compile_options() {
    assert!(HOST.contains("\"ew_add_bcast_f32\""));
    assert!(HOST.contains("\"ew_mul_bcast_f32\""));
    assert!(HOST.contains("pipeline::compile_options()"));
}

fn bcast_body() -> &'static str {
    MSL.split("#define EW_BCAST_BODY(OP)")
        .nth(1)
        .and_then(|s| s.split("kernel void").next())
        .expect("EW_BCAST_BODY")
}

/// divmod は 32bit（`uint`）。64bit（`ulong`／`long`）の分解が残っていないこと。
#[test]
fn bcast_divmod_is_32bit() {
    let body = bcast_body();
    for needle in [
        "uint rem = idx;",
        "uint s = shape[d - 1u];",
        "uint c = rem % s;",
    ] {
        assert!(body.contains(needle), "{needle}");
    }
    for bad in [
        "ulong rem",
        "ulong s ",
        "ulong c ",
        "long rem",
        "long s ",
        "long c ",
    ] {
        assert!(!body.contains(bad), "{bad}");
    }
}

/// 積と和は `ulong` のまま（桁あふれで添字が回り込み境界の前提を迂回しない）。
#[test]
fn bcast_index_product_stays_64bit() {
    let body = bcast_body();
    assert!(body.contains("ulong ai = 0, bi = 0;"));
    assert!(body.contains("c * (ulong)a_st[d - 1u]"));
    assert!(body.contains("c * (ulong)b_st[d - 1u]"));
}
