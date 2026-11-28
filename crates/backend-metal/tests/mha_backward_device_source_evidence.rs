//! イシュー #4519: 常駐チェーンの MultiheadAttention backward（MT-12・MT-16〜MT-18）の文字列証跡テスト。
//! `mha_forward_device_source_evidence.rs` と同方針で、`include_str!` によるビルド時文字列埋め込みへの
//! 検査だけで完結するため Metal 実機・`cfg(target_os = "macos")` を必要とせず Linux CI でも green になる。
//!
//! 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の条件のうち、静的に固定できるもの
//! （新設シェーダーの条件 (a)〜(d)・新規ファイルに `unsafe` が無いこと・soft-f64 補助関数が既存カーネルの
//! 逐語複製であること）の退行ガード。

const MHA_BWD_RS: &str = include_str!("../src/mha_backward.rs");
const MHA_MODEL_RS: &str = include_str!("../src/mha_device_model.rs");
const MHA_BWD_MSL: &str = include_str!("../src/shaders/mha_backward.metal");
const LSB_MSL: &str = include_str!("../src/shaders/log_softmax_backward.metal");

/// コメント行（`//`・`///`・`//!`）を除いた本文。
fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// 新設ファイルに `unsafe` は無い（バッファ・スカラーの結線は MT-1・MT-2 の既存ヘルパーだけ）。
#[test]
fn new_rust_files_have_no_unsafe() {
    for (name, src) in [
        ("mha_backward.rs", MHA_BWD_RS),
        ("mha_device_model.rs", MHA_MODEL_RS),
    ] {
        assert!(
            !code_only(src).contains("unsafe"),
            "{name} に unsafe があります（承認範囲外）"
        );
    }
    let code = code_only(MHA_BWD_RS);
    assert!(code.contains("set_buffer_arg("), "MT-1 を使っていません");
    assert!(code.contains("set_u32_args("), "MT-2 を使っていません");
    assert!(
        !code.contains("setBuffer_offset_atIndex") && !code.contains("setBytes_length_atIndex"),
        "mha_backward.rs にインラインの結線があります"
    );
}

/// 新設 MSL の引数宣言がホスト結線（`mha_backward.rs`）の順序と一致する。
#[test]
fn msl_argument_indices_match_host_wiring() {
    for needle in [
        "kernel void mha_softmax_vjp_f32(",
        "device const float* y [[buffer(0)]]",
        "device const float* g [[buffer(1)]]",
        "device float* out [[buffer(2)]]",
        "constant uint& rows [[buffer(3)]]",
        "constant uint& len [[buffer(4)]]",
        "kernel void mha_add_f32(",
        "device const float* a [[buffer(0)]]",
        "device const float* b [[buffer(1)]]",
        "constant uint& numel [[buffer(3)]]",
    ] {
        assert!(
            MHA_BWD_MSL.contains(needle),
            "mha_backward.metal に `{needle}` がありません"
        );
    }
    // ホスト側: softmax VJP は index 3 から [rows, len]、add は index 3 から [numel]。
    let host = code_only(MHA_BWD_RS);
    assert!(host.contains("&[rows_u32, len_u32], 3"));
    assert!(host.contains("&[numel_u32], 3"));
}

/// 条件 (a)〜(d): 競合しない担当割り・`ulong` 添字・早期 return・バリアなし。
#[test]
fn new_kernels_satisfy_audit_conditions() {
    let code = code_only(MHA_BWD_MSL);
    assert!(code.contains("if (gid >= rows || len == 0u)"));
    assert!(code.contains("if (gid >= numel)"));
    assert!(code.contains("(ulong)gid"), "添字が ulong ではありません");
    for banned in [
        "threadgroup_barrier",
        "simd_",
        "atomic",
        "threadgroup float",
        "threadgroup uint",
    ] {
        assert!(
            !code.contains(banned),
            "mha_backward.metal に `{banned}` があります"
        );
    }
    // 書き込みは自分の行（`out[idx]`。`idx` は `gid` 行の範囲）または自分の要素だけ。
    assert_eq!(code.matches("out[idx] =").count(), 1);
    assert_eq!(code.matches("out[(ulong)gid] =").count(), 1);
    assert!(code.contains("ulong base = (ulong)gid * (ulong)len;"));
}

/// 直前の `}` までの `mhab_f64_*` 補助関数群を、接頭辞を `lsb_` へ戻したときに
/// `log_softmax_backward.metal` の `lsb_f64_*` と文字列として一致する（逐語複製であることの固定）。
#[test]
fn soft_f64_helpers_are_verbatim_copies_of_log_softmax_backward() {
    let norm = |s: &str| -> String {
        code_only(s)
            .replace("mhab_", "lsb_")
            .replace("MHAB_", "LSB_")
            .replace("Mhab", "Lsb")
    };
    let mine = norm(MHA_BWD_MSL);
    let theirs = norm(LSB_MSL);
    let start = "#define LSB_F64_FRAC_MASK";
    let end = "kernel void ";
    let slice = |s: &str| {
        let a = s.find(start).expect("helpers start");
        let b = s[a..].find(end).expect("helpers end") + a;
        s[a..b].trim().to_string()
    };
    assert_eq!(
        slice(&mine),
        slice(&theirs),
        "soft-f64 補助関数が log_softmax_backward.metal と一致しません"
    );
}
