//! イシュー #5091: 融合逆伝播カーネル（dW・db）の字句検査（Linux CI で動く）。
//! 字句の検査であり、動作・bit 一致は保証しない（実機 parity は `conv_pool_fused_parity.rs`）。

const MSL: &str = include_str!("../src/shaders/conv_pool_fused_backward.metal");
const HOST: &str = include_str!("../src/conv_pool_fused_backward.rs");
const MODEL: &str = include_str!("../src/conv_pool_fused_backward_model.rs");
const OPS: &str = include_str!("../src/ops.rs");

fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn pos(code: &str, needle: &str) -> usize {
    code.find(needle)
        .unwrap_or_else(|| panic!("`{needle}` が無い"))
}

fn kernel<'a>(code: &'a str, name: &str) -> &'a str {
    let start = pos(code, &format!("kernel void {name}("));
    let rest = &code[start + 1..];
    let end = rest
        .find("kernel void")
        .map_or(code.len(), |e| start + 1 + e);
    &code[start..end]
}

#[test]
fn every_device_read_is_bounds_checked() {
    let c = code_only(MSL);
    let dw = kernel(&c, "conv1d_relu_add_max_dw_f32");
    for (access, guard) in [
        ("int tp = arg[ai]", "ai >= (ulong)arg_len"),
        ("g[ai] * x[xi]", "xi >= (ulong)x_len"),
        ("dw[gid] =", "(ulong)gid >= (ulong)dw_len"),
    ] {
        assert!(
            pos(dw, guard) < pos(dw, access),
            "dW: {access} の前に {guard}"
        );
    }
    assert!(pos(dw, "ai >= (ulong)g_len") < pos(dw, "arg[ai]"));
    let db = kernel(&c, "conv1d_relu_add_max_db_f32");
    for (access, guard) in [
        ("int tp = arg[ai]", "ai >= (ulong)arg_len"),
        ("as_type<uint>(g[ai])", "tp < 0 || (uint)tp >= t_out"),
        ("db[gid] =", "gid >= db_len"),
    ] {
        assert!(
            pos(db, guard) < pos(db, access),
            "db: {access} の前に {guard}"
        );
    }
    assert!(pos(db, "ai >= (ulong)g_len") < pos(db, "g[ai]"));
}

#[test]
fn accumulation_is_ascending_soft_f64_with_single_narrow() {
    let c = code_only(MSL);
    for name in ["conv1d_relu_add_max_dw_f32", "conv1d_relu_add_max_db_f32"] {
        let k = kernel(&c, name);
        assert!(
            k.contains("for (uint n_i = 0u; n_i < n; ++n_i)"),
            "{name}: n 昇順"
        );
        assert!(
            k.contains("ulong acc = ebc_f64_widen(0u);"),
            "{name}: +0 始まり"
        );
        assert_eq!(
            k.matches("ebc_f64_narrow(").count(),
            1,
            "{name}: narrow は 1 回"
        );
        assert!(k.contains("ebc_f64_add(acc, ebc_f64_widen("), "{name}");
    }
}

#[test]
fn banned_constructs_are_absent() {
    let c = code_only(MSL).to_lowercase();
    for banned in [
        "xacc",
        "fma(",
        "fast::",
        "barrier",
        "atomic",
        "threadgroup",
        "simdgroup",
        "half",
    ] {
        assert!(!c.contains(banned), "禁止構文 {banned}");
    }
}

#[test]
fn host_files_have_no_unsafe_and_share_soft_f64_source() {
    for (name, src) in [("host", HOST), ("model", MODEL)] {
        assert!(!code_only(src).contains("unsafe"), "{name} に unsafe");
    }
    let h = code_only(HOST);
    assert!(h.contains("include_str!(\"shaders/embedding_backward_csr.metal\")"));
    assert!(h.contains("include_str!(\"shaders/conv_pool_fused_backward.metal\")"));
    assert!(h.contains("set_buffer_arg(") && h.contains("set_u32_args("));
    assert_eq!(h.matches("dispatch_sync(").count(), 1, "往復は 1 回");
}

#[test]
fn ops_checks_and_plans_before_context() {
    let start = pos(OPS, "fn conv1d_relu_add_max_backward(");
    let body = &OPS[start..];
    let end = body.find("fn release_cached_device_memory").unwrap();
    let body = &body[..end];
    let ctx = pos(body, "cached_context()");
    assert!(pos(body, "sparse_backward_ref(x, w, arg, g, padding, none)") < ctx);
    assert!(pos(body, "plan_fused_backward(") < ctx);
    assert!(pos(body, "BACKWARD_ENABLED") < ctx);
}
