//! イシュー #4522: 常駐チェーンの Sigmoid・Tanh・GELU 部品（MT-15）の文字列証跡テスト。
//! `mha_backward_device_source_evidence.rs` と同方針で、`include_str!` によるビルド時文字列埋め込みへの
//! 検査だけで完結するため Metal 実機・`cfg(target_os = "macos")` を必要とせず Linux CI でも green になる。
//!
//! 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の条件のうち、静的に固定できるもの
//! （新設シェーダーの条件 (a)〜(d)・新規ファイルに `unsafe` が無いこと・引数順序）の退行ガード。

const CHAIN_RS: &str = include_str!("../src/activation_chain.rs");
const MODEL_RS: &str = include_str!("../src/activation_device_model.rs");
const BWD_MSL: &str = include_str!("../src/shaders/activation_chain_backward.metal");
const SOFT_MSL: &str = include_str!("../src/shaders/activation_chain_soft_f64.metal");
const BATCH_NORM_MSL: &str = include_str!("../src/shaders/batch_norm.metal");

/// コメント行（`//`・`///`・`//!`）を除いた本文。
fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// テストモジュール以降を除いた本番コード部分。
fn production_code(src: &str) -> String {
    let code = code_only(src);
    match code.find("#[cfg(test)]") {
        Some(i) => code[..i].to_string(),
        None => code,
    }
}

#[test]
fn new_rust_files_have_no_unsafe_and_use_shared_wiring_helpers() {
    for (name, src) in [
        ("activation_chain.rs", CHAIN_RS),
        ("activation_device_model.rs", MODEL_RS),
    ] {
        assert!(
            !code_only(src).contains("unsafe"),
            "{name} に unsafe があります（承認範囲外）"
        );
    }
    let code = code_only(CHAIN_RS);
    assert!(code.contains("set_buffer_arg("), "MT-1 を使っていません");
    assert!(code.contains("set_u32_args("), "MT-2 を使っていません");
    assert!(
        !code.contains("set_buffer_arg_at") && !code.contains("MT-3"),
        "MT-3（offset 付き結線）は使わない（view 起点は u32 引数で渡す）"
    );
    assert!(
        !code.contains("setBuffer_offset_atIndex") && !code.contains("setBytes_length_atIndex"),
        "activation_chain.rs にインラインの結線があります"
    );
}

#[test]
fn library_compilation_goes_through_compile_options() {
    let code = production_code(CHAIN_RS);
    assert!(code.contains("pipeline::compile_source("));
    assert!(!code.contains("newLibraryWithSource_options_error"));
    assert!(!code.contains("MTLCompileOptions::new"));
}

#[test]
fn encode_registers_all_buffers_as_resources_and_never_waits() {
    let code = production_code(CHAIN_RS);
    assert!(code.contains("&[src.raw(), out.raw()]"));
    assert!(code.contains("&[g.raw(), v.raw(), out.raw()]"));
    assert!(code.contains("Some(token)"));
    assert!(!code.contains("synchronize"));
}

/// backward MSL の引数宣言がホスト結線（`activation_chain.rs`）の順序と一致する。
#[test]
fn backward_msl_argument_indices_match_host_wiring() {
    for kernel in [
        "chain_sigmoid_bwd_f32",
        "chain_tanh_bwd_f32",
        "chain_gelu_bwd_f32",
    ] {
        let start = BWD_MSL
            .find(&format!("kernel void {kernel}("))
            .unwrap_or_else(|| panic!("{kernel} がありません"));
        let decl = &BWD_MSL[start..];
        let end = decl.find(") {").expect("宣言の終端");
        let decl = &decl[..end];
        let mut last = 0usize;
        for needle in [
            "device const float* g [[buffer(0)]]",
            "device const float* v [[buffer(1)]]",
            "device float* out [[buffer(2)]]",
            "constant uint& numel [[buffer(3)]]",
            "constant uint& rows_l [[buffer(4)]]",
            "constant uint& cols_l [[buffer(5)]]",
            "constant uint& g_transposed [[buffer(6)]]",
            "constant uint& g_off [[buffer(7)]]",
            "constant uint& v_off [[buffer(8)]]",
            "constant uint& g_end [[buffer(9)]]",
            "constant uint& v_end [[buffer(10)]]",
        ] {
            let pos = decl
                .find(needle)
                .unwrap_or_else(|| panic!("{kernel} に `{needle}` がありません"));
            assert!(pos >= last, "{kernel}: `{needle}` の順序が違います");
            last = pos;
        }
    }
    // ホスト側の引数配列の順序（numel, rows, cols, g_transposed, g_off, v_off, g_end, v_end）。
    let host = code_only(CHAIN_RS);
    let order = [
        "\"numel\"",
        "\"rows\"",
        "\"cols\"",
        "u32::from(m.g_transposed)",
        "\"g_off\"",
        "\"v_off\"",
        "\"g_end\"",
        "\"v_end\"",
    ];
    let mut last = 0usize;
    for needle in order {
        let pos = host.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(pos >= last, "ホストの引数順が違います: {needle}");
        last = pos;
    }
}

/// 新設シェーダーの条件 (a)〜(d)。
#[test]
fn backward_msl_satisfies_audit_conditions() {
    let code = code_only(BWD_MSL);
    // (a) 1 スレッドが出力 1 要素だけを書く（`out[i]`。`i = gid`）。
    assert!(code.contains("ulong i = (ulong)gid;"));
    assert!(!code.contains("out[i + "));
    // (b) ulong 添字・早期 return・view 終端検査。
    assert!(code.contains("if (gid >= numel || cols_l == 0u)"));
    assert!(code.contains("return;"));
    assert!(code.contains("gi < (ulong)g_end && vi < (ulong)v_end"));
    // (c) barrier・threadgroup・simd・atomic が無い。
    for banned in [
        "threadgroup_barrier",
        "threadgroup ",
        "simd_",
        "simdgroup",
        "atomic",
    ] {
        assert!(
            !code.contains(banned),
            "backward MSL に {banned} があります"
        );
    }
    // 縮約を止める pragma（`g * factor` の 1 回乗算）。
    assert!(BWD_MSL.contains("#pragma clang fp contract(off)"));
}

/// (d) ホストは `numel == 0` で起動せず、grid は 1 以上。
#[test]
fn host_skips_empty_and_launches_at_least_one_group() {
    let code = production_code(CHAIN_RS);
    assert!(code.contains("plan.numel == 0"));
    assert!(code.contains("m.numel == 0"));
    assert!(code.contains(".max(1)"));
}
// ---- イシュー #4576: soft-f64 ヘルパー（`activation_chain_soft_f64.metal`）の証跡 ----

/// 関数本体（最初の `{` から対応する `}` まで）を取り出す（`pooling_source_evidence.rs` と同型）。
fn extract_fn_body<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!(" {name}(");
    let sig_start = source.find(&needle)?;
    let brace_start = source[sig_start..].find('{').map(|i| sig_start + i)?;
    let mut depth: i32 = 0;
    for (offset, ch) in source[brace_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&source[brace_start..=brace_start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

/// `act_f64_*` の基礎演算は `batch_norm.metal` の `bn_f64_*` の接頭辞違いの逐語複製（ドリフトガード）。
#[test]
fn act_f64_primitives_match_bn_f64_primitives_verbatim_modulo_prefix() {
    let renamed = BATCH_NORM_MSL
        .replace("bn_f64_", "act_f64_")
        .replace("BN_F64_", "ACT_F64_")
        .replace("BN_F32_", "ACT_F32_")
        .replace("BnU128", "ActU128")
        .replace("BnNormMantissa", "ActNormMantissa");
    for name in [
        "act_f64_clz64",
        "act_f64_widen",
        "act_f64_neg",
        "act_f64_add",
        "act_f64_sub",
        "act_f64_narrow",
        "act_f64_mul64_wide",
        "act_f64_shr128",
        "act_f64_low_bits128",
        "act_f64_cmp128",
        "act_f64_normalize_mantissa",
        "act_f64_mul",
        "act_f64_div64_wide",
        "act_f64_div",
    ] {
        let a = extract_fn_body(SOFT_MSL, name)
            .unwrap_or_else(|| panic!("soft に {name} の本体がありません"));
        let b = extract_fn_body(&renamed, name)
            .unwrap_or_else(|| panic!("batch_norm（接頭辞置換後）に {name} の本体がありません"));
        assert_eq!(
            a, b,
            "{name} が batch_norm.metal の逐語複製からずれています"
        );
    }
}

/// 定数表（Rust ホストモデルと MSL の `ACT_C_*`）が同じ bit・同じ並び。
#[test]
fn soft_msl_constants_match_host_model_table() {
    use fandhe_ai_backend_metal::activation_soft_model::CONST_TABLE;
    let mut last = 0usize;
    for (name, bits) in CONST_TABLE {
        let line = format!("#define ACT_C_{name} 0x{bits:016X}ul");
        let pos = SOFT_MSL
            .find(&line)
            .unwrap_or_else(|| panic!("MSL に `{line}` がありません"));
        assert!(pos >= last, "{name} の並びが表と違います");
        last = pos;
    }
}

/// 契約 (c)・REQ-8: 浮動小数点命令・barrier・simd・threadgroup・atomic・pragma・`double`・組込み `exp` を
/// 使わず、反復は `act_f64_div64_wide` の固定 128 回だけ（データ非依存。GPU のハング回避）。
#[test]
fn soft_msl_has_no_float_ops_cross_thread_ops_or_loops() {
    // `act_f64_exp(`・`act_expf(` は自前関数なので除外して数える。
    // 反復は `act_f64_div64_wide` の固定 128 回（`for (int i = 127; i >= 0; i--)`。データ非依存）だけを許す。
    let full = code_only(SOFT_MSL);
    let div_body = extract_fn_body(&full, "act_f64_div64_wide").expect("div64_wide");
    assert!(div_body.contains("for (int i = 127; i >= 0; i--)"));
    let code = full
        .replace(div_body, "")
        .replace("act_f64_exp(", "")
        .replace("act_expf(", "");
    for banned in [
        "threadgroup",
        "simd",
        "atomic",
        "pragma",
        "double",
        "float ",
        "precise::",
        "fast::",
        "while (",
        "while(",
        "for (",
        "for(",
        "exp(",
    ] {
        assert!(!code.contains(banned), "soft MSL に `{banned}` があります");
    }
    let code = code_only(SOFT_MSL);
    assert!(code.contains("inline ulong act_f64_exp(ulong x)"));
    assert!(
        !code.contains("kernel void"),
        "soft は関数群だけ（カーネルを持たない）"
    );
}

/// 新規 Rust ファイルに `unsafe` が無い。
#[test]
fn soft_model_has_no_unsafe() {
    const MODEL: &str = include_str!("../src/activation_soft_model.rs");
    assert!(!production_code(MODEL).contains("unsafe"));
}
