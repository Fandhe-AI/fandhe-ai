//! イシュー #5179: 融合 Op・embedding CSR の encode-only 部品の字句検査（Linux CI で動く）。
//! 字句の検査であり、動作・bit 一致は保証しない（実機確認は `replay_fused_real_device_tests_5179`）。

const HOST: &str = include_str!("../src/replay_fused.rs");
const MODEL: &str = include_str!("../src/replay_fused_model.rs");
const OPS: &str = include_str!("../src/ops.rs");
const LAUNCHERS: [(&str, &str); 3] = [
    ("conv_pool_fused", include_str!("../src/conv_pool_fused.rs")),
    (
        "conv_pool_fused_backward",
        include_str!("../src/conv_pool_fused_backward.rs"),
    ),
    (
        "embedding_backward_csr",
        include_str!("../src/embedding_backward_csr.rs"),
    ),
];

fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn tracked_parts_have_no_unsafe_and_never_wait() {
    for (name, src) in [("replay_fused.rs", HOST), ("replay_fused_model.rs", MODEL)] {
        assert!(
            !code_only(src).contains("unsafe"),
            "{name} に unsafe がある"
        );
    }
    assert!(
        !code_only(HOST).contains("dispatch_sync("),
        "待たない部品が dispatch_sync を呼んでいる"
    );
}

#[test]
fn bindings_go_through_checked_args() {
    let host = code_only(HOST);
    assert!(host.contains("check_buffer_args("));
    for (name, src) in LAUNCHERS {
        let code = code_only(src);
        let tracked = &code[code
            .find("fn encode_tracked(")
            .unwrap_or_else(|| panic!("{name}: encode_tracked が無い"))..];
        assert!(
            tracked.contains("set_buffer_arg_at(") || name == "embedding_backward_csr",
            "{name}"
        );
        assert!(!tracked.contains("dispatch_sync("), "{name}");
    }
}

#[test]
fn encode_paths_register_the_token() {
    let host = code_only(HOST);
    assert!(host.contains("ctx.encode(\"replay_conv_pool_fwd\""));
    assert!(host.contains("ctx.encode(\"replay_conv_pool_bwd\""));
    assert!(host.contains("ctx.encode_with_status("));
}

#[test]
fn ops_delegate_to_replay_fused() {
    let ops = code_only(OPS);
    for f in [
        "replay_fused::conv_forward_tracked_impl(",
        "replay_fused::conv_backward_tracked_impl(",
        "replay_fused::embedding_backward_csr_tracked_impl(",
    ] {
        assert_eq!(ops.matches(f).count(), 1, "{f}");
    }
}

#[test]
fn launchers_keep_their_single_synchronous_dispatch() {
    // 待つ版（eager）の dispatch_sync は増やさない。
    for (name, want) in [
        ("conv_pool_fused", 1usize),
        ("conv_pool_fused_backward", 1),
        ("embedding_backward_csr", 1),
    ] {
        let src = LAUNCHERS.iter().find(|(n, _)| *n == name).unwrap().1;
        assert_eq!(
            code_only(src).matches("dispatch_sync(").count(),
            want,
            "{name}"
        );
    }
}
