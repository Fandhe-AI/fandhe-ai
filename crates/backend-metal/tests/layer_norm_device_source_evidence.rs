//! イシュー #4516: 常駐チェーンの LayerNorm（MT-3・MT-8〜MT-10）の文字列証跡テスト。
//! `pooling_source_evidence.rs` と同方針で、`include_str!` によるビルド時文字列埋め込みへの検査だけで
//! 完結するため Metal 実機・`cfg(target_os = "macos")` を必要とせず Linux CI でも green になる。
//!
//! 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の条件のうち、静的に固定できる
//! もの（インラインの offset 結線が残っていない・MT-3 が検査済み型だけを受ける・既存 MSL を変えない）
//! の退行ガード。

const ENCODER_ARGS: &str = include_str!("../src/encoder_args.rs");
const LAYER_NORM: &str = include_str!("../src/layer_norm.rs");
const NORM_BACKWARD: &str = include_str!("../src/norm_backward.rs");
const LAYER_NORM_MSL: &str = include_str!("../src/shaders/layer_norm.metal");
const NORM_BACKWARD_MSL: &str = include_str!("../src/shaders/norm_backward.metal");

/// コメント行（`//`・`///`・`//!`）を除いた本文。
fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// `fn name(` から次の同インデントの `}` までの本体を切り出す。
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let start = src
        .find(&format!("fn {name}"))
        .unwrap_or_else(|| panic!("fn {name} not found"));
    let rest = &src[start..];
    let end = rest.find("\n}\n").unwrap_or(rest.len());
    &rest[..end]
}

/// 監査記録 §12 条件 2: LayerNorm の既存インライン `setBuffer_offset_atIndex` は MT-3 の呼び出しへ置換
/// されており、`layer_norm.rs` には残っていない。
#[test]
fn layer_norm_has_no_inline_set_buffer() {
    assert!(
        !code_only(LAYER_NORM).contains("setBuffer_offset_atIndex"),
        "layer_norm.rs に offset 付きのインライン結線が残っています（MT-3 への置換が要る）"
    );
}

/// LayerNorm backward の dx・dwdb の 2 つの encode 関数は、バッファ結線を MT-3 だけで行う。
#[test]
fn layer_norm_backward_dispatch_fns_use_only_mt3_for_buffers() {
    let code = code_only(NORM_BACKWARD);
    for name in [
        "encode_layer_norm_bwd_dx_dispatch",
        "encode_layer_norm_bwd_dwdb_dispatch",
    ] {
        let body = fn_body(&code, name);
        assert!(
            !body.contains("setBuffer_offset_atIndex"),
            "{name} にインラインの offset 結線があります"
        );
        assert!(
            body.contains("set_buffer_arg_at"),
            "{name} が MT-3（set_buffer_arg_at）を使っていません"
        );
    }
}

/// MT-3 は検査済み型（`CheckedBufferArg`）だけを受け、生の `&MtlBuffer` と byte offset を受ける版を
/// 持たない（監査記録 §12 条件 1・O7）。`CheckedBufferArg` のフィールドは非公開で、構築は
/// `check_buffer_args` に限る。
#[test]
fn mt3_accepts_only_checked_args() {
    let code = code_only(ENCODER_ARGS);
    let sig_start = code.find("pub(crate) fn set_buffer_arg_at(").expect("MT-3");
    let sig = &code[sig_start..sig_start + 200];
    assert!(
        sig.contains("arg: &CheckedBufferArg<'_>"),
        "MT-3 の引数型: {sig}"
    );
    assert!(
        !sig.contains("byte_offset: usize"),
        "生の byte offset を受けてはいけない"
    );
    // 構造体リテラルでの構築は check_buffer_args の中だけ。
    assert_eq!(
        code.matches("CheckedBufferArg {").count(),
        1,
        "CheckedBufferArg を構築してよいのは check_buffer_args 内の 1 か所だけ"
    );
    assert!(
        code.contains("buffer_arg_model::check_buffer_args(&specs)?"),
        "検査（O1・O2・O3'・O6）は純関数モデルを必ず経由する"
    );
    // MT-3 本体の unsafe は 1 ブロックだけ。
    let body = fn_body(&code, "set_buffer_arg_at");
    assert_eq!(body.matches("unsafe {").count(), 1);
}

/// 既存 MSL（`layer_norm_f32`・`layer_norm_bwd_*`）を変えない（監査記録 §12 条件 6）。Tape 経路と
/// bit 一致させる前提なので、カーネルの引数結線（index と宣言）をここで固定する。
#[test]
fn existing_kernels_signatures_are_pinned() {
    for decl in [
        "device const float* x [[buffer(0)]]",
        "device const float* w [[buffer(1)]]",
        "device const float* b [[buffer(2)]]",
        "device float* out [[buffer(3)]]",
        "constant uint& grid_size [[buffer(10)]]",
    ] {
        assert!(LAYER_NORM_MSL.contains(decl), "layer_norm.metal: {decl}");
    }
    for decl in [
        "device ulong* mean_out [[buffer(4)]]",
        "device ulong* rstd_out [[buffer(5)]]",
        "device const ulong* mean_in [[buffer(2)]]",
        "device const ulong* rstd_in [[buffer(3)]]",
        "device float* dw [[buffer(4)]]",
        "device float* db [[buffer(5)]]",
    ] {
        assert!(
            NORM_BACKWARD_MSL.contains(decl),
            "norm_backward.metal: {decl}"
        );
    }
}

/// dwdb カーネルは dw・db の両方を無条件に書く（ゆえに不要な側を `grad` へ結線してはいけず、scratch へ
/// 向ける設計の根拠）。この前提が MSL 側で変わったら ops.rs の結線を見直す。
#[test]
fn dwdb_kernel_writes_both_outputs_unconditionally() {
    let start = NORM_BACKWARD_MSL
        .find("kernel void layer_norm_bwd_dwdb_f32")
        .expect("dwdb kernel");
    let body = &NORM_BACKWARD_MSL[start..];
    assert!(body.contains("dw[col] ="), "dw への書き込み");
    assert!(body.contains("db[col] ="), "db への書き込み");
    assert!(!body.contains("has_bias") && !body.contains("has_weight"));
}
