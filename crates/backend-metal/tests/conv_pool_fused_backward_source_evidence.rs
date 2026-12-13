//! イシュー #5091・#5092: 融合逆伝播カーネル（dX・dW・db）の字句検査（Linux CI で動く）。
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
fn dx_reads_are_bounds_checked_in_order() {
    let c = code_only(MSL);
    let dx = kernel(&c, "conv1d_relu_add_max_dx_f32");
    for (access, guard) in [
        ("hit_ptr[pi]", "pi + 1ul >= (ulong)ptr_len"),
        ("hit_o[h]", "end > (ulong)hit_len"),
        ("w[wi]", "wi >= (ulong)w_len"),
        ("g[gi]", "gi >= (ulong)g_len"),
        ("dx[di] =", "di < (ulong)dx_len"),
    ] {
        assert!(
            pos(dx, guard) < pos(dx, access),
            "dX: {access} の前に {guard}"
        );
    }
    assert!(pos(dx, "oi >= o") < pos(dx, "w[wi]"));
}

#[test]
fn dx_is_kw_ascending_soft_f64_over_a_single_f32_fma_chain() {
    let c = code_only(MSL);
    let dx = kernel(&c, "conv1d_relu_add_max_dx_f32");
    assert!(dx.contains("for (uint kw = 0u; kw < k; ++kw)"), "kw 昇順");
    assert!(dx.contains("acc[j] = ebc_x_init();"), "+0 始まり");
    assert!(dx.contains("dcol[j] = 0.0f;"), "dcol は +0 始まり");
    assert_eq!(dx.matches("fma(").count(), 1, "fma は 1 箇所");
    assert!(
        dx.contains("float gv = g[gi];") && dx.contains("dcol[j] = fma(w[wi], gv, dcol[j]);"),
        "オペランド順は w, g, dcol"
    );
    assert_eq!(dx.matches("ebc_f64_narrow(").count(), 1, "narrow は 1 回");
    assert!(dx.contains("ebc_f64_narrow(ebc_x_f64(acc[j]))"));
    assert!(dx.contains("ebc_x_add(acc[j], as_type<uint>(dcol[j]));"));
    // 当たり 0 件でも加算を省かない（加算は kw ループ直下で、当たりの有無の分岐の外）。
    assert!(pos(dx, "ebc_x_add(acc[j]") > pos(dx, "for (ulong h = begin; h < end; ++h)"));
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
            k.contains("EbcXAcc acc = ebc_x_init();"),
            "{name}: +0 始まり"
        );
        assert_eq!(
            k.matches("ebc_f64_narrow(").count(),
            1,
            "{name}: narrow は 1 回"
        );
        assert!(k.contains("ebc_x_add(acc, as_type<uint>("), "{name}");
        assert!(k.contains("ebc_f64_narrow(ebc_x_f64(acc))"), "{name}");
    }
}

#[test]
fn banned_constructs_are_absent() {
    // dX だけが f32 の `fma` を持つ（dW・db のカーネル本体は積を `*` で確定する）。
    let all = code_only(MSL);
    let tg = kernel(&all, "conv1d_relu_add_max_dwdb_tg_f32");
    let dwdb = format!(
        "{}{}{tg}",
        kernel(&all, "conv1d_relu_add_max_dw_f32"),
        kernel(&all, "conv1d_relu_add_max_db_f32")
    )
    .to_lowercase();
    assert!(!dwdb.contains("fma("), "dW・db に fma");
    let c = all.to_lowercase();
    for banned in ["fast::", "atomic", "simdgroup", "half"] {
        assert!(!c.contains(banned), "禁止構文 {banned}");
    }
    // threadgroup memory と barrier は threadgroup 版カーネルにだけ許す。
    let rest = all.replace(tg, "").to_lowercase();
    for banned in ["barrier", "threadgroup"] {
        assert!(!rest.contains(banned), "禁止構文 {banned}");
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
    assert!(h.contains("conv1d_relu_add_max_dx_f32"));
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
    assert_eq!(
        body.matches("sparse_backward_ref(").count(),
        1,
        "参照核は検査の 1 回だけ"
    );
}

#[test]
fn dwdb_tg_reads_are_bounds_checked_and_accumulate_ascending() {
    let c = code_only(MSL);
    let tg = kernel(&c, "conv1d_relu_add_max_dwdb_tg_f32");
    for (access, guard) in [
        ("int a = arg[ai]", "ai < (ulong)arg_len"),
        ("gv = g[ai]", "ai < (ulong)g_len"),
        ("tg_tp[n_i] = tp", "uint nn = min(n, DWT_MAX_N)"),
        ("tg_g[n_i] * x[xi]", "xi >= (ulong)x_len"),
        ("dw[wi] =", "wi < (ulong)dw_len"),
        ("db[oi] =", "oi < db_len"),
    ] {
        assert!(
            pos(tg, guard) < pos(tg, access),
            "tg: {access} の前に {guard}"
        );
    }
    assert!(tg.contains("threadgroup int tg_tp[DWT_MAX_N];"));
    assert!(tg.contains("threadgroup float tg_g[DWT_MAX_N];"));
    assert_eq!(
        tg.matches("threadgroup_barrier(").count(),
        1,
        "barrier は 1 回"
    );
    assert!(pos(tg, "threadgroup_barrier(") < pos(tg, "uint ck = c * k;"));
    assert_eq!(
        tg.matches("for (uint n_i = 0u; n_i < nn; ++n_i)").count(),
        2,
        "dW・db とも n 昇順"
    );
    assert!(
        tg.contains("float term = tg_g[n_i] * x[xi];"),
        "要素積を f32 で確定"
    );
    assert_eq!(
        tg.matches("ebc_f64_narrow(").count(),
        2,
        "dW・db で 1 回ずつ丸める"
    );
}
