//! イシュー #4564: 段階 2・3 常駐部品の事後監査（監査記録 `docs/backend-metal-resident-stage23-unsafe-audit.md`
//! §21.2・§22）で出た P2 の対応の、文字列証跡テスト。
//! `include_str!` による検査だけで完結するため Metal 実機・`cfg(target_os = "macos")` を必要とせず
//! Linux CI でも green になる（`gemm.rs`・`ops.rs` は macOS 限定でコンパイルされないため、静的な退行ガードは
//! 本テストが担う）。

const GEMM_RS: &str = include_str!("../src/gemm.rs");
const OPS_RS: &str = include_str!("../src/ops.rs");
const ENCODER_ARGS_RS: &str = include_str!("../src/encoder_args.rs");

/// コメント行（`//`・`///`・`//!`）を除いた本文。
fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// `fn <name>(` から次の関数宣言までの本文。
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let key = format!("fn {name}(");
    let start = src
        .find(&key)
        .unwrap_or_else(|| panic!("fn {name} not found"));
    let rest = &src[start + key.len()..];
    // 次の関数宣言（可視性・async・インデント違いを含む）の最も手前を終端とする。
    let end = [
        "\n    fn ",
        "\n    pub fn ",
        "\n    pub(crate) fn ",
        "\n    pub(super) fn ",
        "\n    async fn ",
        "\nfn ",
        "\npub fn ",
        "\npub(crate) fn ",
        "\npub(super) fn ",
        "\nasync fn ",
    ]
    .iter()
    .filter_map(|m| rest.find(m))
    .min()
    .unwrap_or(rest.len());
    &rest[..end]
}

/// split-K の 3 段ゲートの実行時トグル読み出しは `split_k_auto_gates_open` の 1 か所だけ。
#[test]
fn split_k_gate_has_single_implementation_point() {
    let code = code_only(GEMM_RS);
    assert_eq!(
        code.matches("split_k_runtime::split_k_enabled()").count(),
        1
    );
    assert!(
        fn_body(&code, "split_k_auto_gates_open").contains("split_k_runtime::split_k_enabled()")
    );
}

/// 3 つの判定入口がヘルパーを共有している。
#[test]
fn split_k_entries_share_helpers() {
    let code = code_only(GEMM_RS);
    for name in [
        "dispatch_auto_resident",
        "auto_route_is_split_k",
        "dispatch_auto_with_route_impl",
    ] {
        let body = fn_body(&code, name);
        assert!(body.contains("split_k_auto_gates_open()"), "{name}");
        assert!(body.contains("split_k_route_for_effective("), "{name}");
    }
}

/// MT-16・MT-17 の SAFETY が行 ID と生存前提（`resources` の retain）を引用している。
#[test]
fn bias_act_and_grad_reduce_safety_cite_row_ids() {
    let act = fn_body(GEMM_RS, "encode_dispatch_bias_act");
    assert!(act.contains("MT-16") && act.contains("resources") && act.contains("dispatch_sync"));
    let red = fn_body(GEMM_RS, "encode_dispatch_bias_grad_reduce");
    assert!(red.contains("MT-17") && red.contains("resources"));
}

/// `encoder_args.rs` のモジュール doc に古い「正味の新規 `unsafe` ブロックは 0」が残っていない。
#[test]
fn encoder_args_doc_has_no_stale_zero_unsafe_claim() {
    assert!(!ENCODER_ARGS_RS.contains("正味の新規 `unsafe` ブロックは 0"));
    assert!(ENCODER_ARGS_RS.contains("MT-3"));
}

/// MHA backward の別名検査が、最初の確保・context 取得（`cached_context`）より前にある。
#[test]
fn mha_backward_alias_check_precedes_context() {
    let body = fn_body(OPS_RS, "multihead_attention_backward_device_impl");
    let alias = body
        .find("check_grads_not_aliased(")
        .expect("alias check present");
    let ctx = body
        .find("cached_context()")
        .expect("cached_context present");
    let alloc = body.find("alloc_uninit_pooled").expect("alloc present");
    assert!(alias < ctx && alias < alloc);
}

/// `fn_body` の終端検出が `pub fn` を認識し、本文が次の関数へ伸びない（偽陽性の再発防止。再監査 P2）。
#[test]
fn fn_body_stops_at_next_pub_fn() {
    let code = code_only(GEMM_RS);
    let body = fn_body(&code, "dispatch_auto_with_route_impl");
    assert!(!body.contains("fn dispatch_f16_auto_unverified"));
    assert!(body.len() < code.len() / 2);
    let sample = "fn a() {\n}\n    pub fn b() {}\n";
    assert!(!fn_body(sample, "a").contains("pub fn b"));
}
