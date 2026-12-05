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
