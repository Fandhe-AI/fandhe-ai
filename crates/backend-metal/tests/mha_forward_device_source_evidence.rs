//! イシュー #4518: 常駐チェーンの MultiheadAttention forward（MT-11・MT-16・MT-18）の文字列証跡テスト。
//! `layer_norm_device_source_evidence.rs` と同方針で、`include_str!` によるビルド時文字列埋め込みへの
//! 検査だけで完結するため Metal 実機・`cfg(target_os = "macos")` を必要とせず Linux CI でも green になる。
//!
//! 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の条件のうち、静的に固定できるもの
//! （新設シェーダーの条件 (a)〜(d)・新規ファイルに `unsafe` が無いこと・既存 MSL を変えないこと）の退行ガード。

const MHA_RS: &str = include_str!("../src/mha.rs");
const MHA_MODEL_RS: &str = include_str!("../src/mha_device_model.rs");
const MHA_MSL: &str = include_str!("../src/shaders/mha.metal");
const SOFTMAX_RS: &str = include_str!("../src/softmax.rs");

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
    for (name, src) in [("mha.rs", MHA_RS), ("mha_device_model.rs", MHA_MODEL_RS)] {
        assert!(
            !code_only(src).contains("unsafe"),
            "{name} に unsafe があります（承認範囲外）"
        );
    }
    let mha = code_only(MHA_RS);
    assert!(mha.contains("set_buffer_arg("), "MT-1 を使っていません");
    assert!(mha.contains("set_u32_args("), "MT-2 を使っていません");
    assert!(
        !mha.contains("setBuffer_offset_atIndex") && !mha.contains("setBytes_length_atIndex"),
        "mha.rs にインラインの結線があります"
    );
}

/// 新設 MSL の引数宣言（バッファ index とスカラー index）がホスト結線（`mha.rs`）の順序と一致する。
#[test]
fn msl_argument_indices_match_host_wiring() {
    for needle in [
        "kernel void mha_scale_f32(",
        "device const float* x [[buffer(0)]]",
        "device float* out [[buffer(1)]]",
        "constant uint& numel [[buffer(2)]]",
        "constant uint& scale_bits [[buffer(3)]]",
        "kernel void mha_permute_0213_f32(",
        "device const float* src [[buffer(0)]]",
        "device float* dst [[buffer(1)]]",
        "constant uint& d1 [[buffer(3)]]",
        "constant uint& d2 [[buffer(4)]]",
        "constant uint& d3 [[buffer(5)]]",
    ] {
        assert!(
            MHA_MSL.contains(needle),
            "mha.metal に `{needle}` がありません"
        );
    }
    // ホスト側: scale は index 2 から [numel, scale_bits]、permute は index 2 から [numel, d1, d2, d3]。
    let mha = code_only(MHA_RS);
    assert!(mha.contains("&[numel_u32, scale_bits], 2"));
    assert!(mha.contains("&[numel_u32, d1, d2, d3], 2"));
}

/// 条件 (a)〜(d): 競合しない担当割り・`ulong` 添字・早期 return・バリアなし。
#[test]
fn new_kernels_satisfy_audit_conditions() {
    let code = code_only(MHA_MSL);
    assert!(
        code.contains("if (gid >= numel"),
        "gid の早期 return がありません"
    );
    assert!(code.contains("(ulong)gid"), "添字が ulong ではありません");
    for banned in [
        "threadgroup_barrier",
        "simd_",
        "atomic",
        "threadgroup float",
        "threadgroup uint",
    ] {
        assert!(!code.contains(banned), "mha.metal に `{banned}` があります");
    }
    // 書き込みは 1 スレッド 1 要素（`dst[gid]`・`out[gid]` だけ）。
    assert_eq!(code.matches("out[(ulong)gid] =").count(), 1);
    assert_eq!(code.matches("dst[(ulong)gid] =").count(), 1);
}

/// MT-11: softmax の encode 版は既存の `encode_softmax_dispatch` をそのまま呼び、`resources` で retain する。
#[test]
fn softmax_resident_reuses_existing_dispatch_with_resources() {
    let code = code_only(SOFTMAX_RS);
    let start = code
        .find("fn encode_softmax_resident_tracked")
        .expect("encode_softmax_resident_tracked");
    let body = &code[start..];
    let end = body.find("\n    }\n").unwrap_or(body.len());
    let body = &body[..end];
    assert!(body.contains("ctx.encode("));
    assert!(body.contains("&[x.raw(), out.raw()]"));
    assert!(body.contains("encode_softmax_dispatch("));
    assert!(body.contains("Some(token)"));
}
