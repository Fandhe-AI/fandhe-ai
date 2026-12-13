//! イシュー #5090: 融合順伝播カーネルの字句検査（Linux CI で動く）。
//! 字句の検査であり、動作・bit 一致は保証しない（実機 parity は `conv_pool_fused_parity.rs`）。

const MSL: &str = include_str!("../src/shaders/conv_pool_fused.metal");
const HOST: &str = include_str!("../src/conv_pool_fused.rs");
const MODEL: &str = include_str!("../src/conv_pool_fused_model.rs");

fn code_only(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn pos(code: &str, needle: &str) -> usize {
    code.find(needle)
        .unwrap_or_else(|| panic!("`{needle}` がシェーダに無い"))
}

#[test]
fn tile_constants_match_host_model() {
    let m = code_only(MODEL);
    for (name, v) in [("BM", 32), ("BN", 144), ("TG_THREADS", 128)] {
        assert!(
            m.contains(&format!("const {name}: usize = {v};")),
            "{name} の値が変わった"
        );
    }
    for d in [
        "#define CPF_BM 32u",
        "#define CPF_BN 144u",
        "#define CPF_BK 16u",
    ] {
        assert!(MSL.contains(d), "{d}");
    }
}

#[test]
fn every_device_access_is_bounds_checked() {
    let c = code_only(MSL);
    for (access, guard) in [
        ("v = w[wi]", "wi < (ulong)w_len"),
        ("v = x[xi]", "xi < (ulong)x_len"),
        ("mask[mi] : 0.0f", "mi < (ulong)mask_len"),
        ("pooled[oi] =", "oi < (ulong)n * (ulong)o"),
        ("arg_out[oi] =", "co < o"),
    ] {
        assert!(pos(&c, guard) < pos(&c, access), "{access} の前に {guard}");
    }
    assert!(
        pos(&c, "if (has_bias != 0u) {\n                bv = bias[co]") > 0,
        "bias の読みは has_bias で守る"
    );
}

#[test]
fn k_chunks_ascend_and_use_plain_multiply_accumulate() {
    let c = code_only(MSL);
    assert!(c.contains("for (uint k0 = 0u; k0 < k_g; k0 += CPF_BK)"));
    assert!(
        c.contains("simdgroup_multiply_accumulate(acc[r][cc], a_frag[r], b_frag[cc], acc[r][cc])")
    );
    for banned in ["fast::", "fma(", "half", "reverse"] {
        assert!(!c.contains(banned), "禁止構文 {banned}");
    }
}

#[test]
fn host_has_no_unsafe_and_uses_shared_wiring() {
    let h = code_only(HOST);
    assert!(!h.contains("unsafe"));
    assert!(h.contains("set_buffer_arg(") && h.contains("set_u32_args("));
    assert!(!h.contains("setThreadgroupMemoryLength"));
}

/// acc・frag を回すループはこの 4 つの書き方に限る。書き方を変えたり足したりしたら `fixed` と件数も直す。
#[test]
fn fixed_count_loops_are_fully_unrolled() {
    let c = code_only(MSL);
    let lines: Vec<&str> = c.lines().map(str::trim).collect();
    let fixed = [
        "for (uint r = 0u; r < 2u; r++) {",
        "for (uint cc = 0u; cc < 9u; cc++) {",
        "for (uint kf = 0u; kf < 2u; kf++) {",
        "for (uint m = 0u; m < 5u; m++) {",
    ];
    let mut n = 0;
    for (i, l) in lines.iter().enumerate() {
        if fixed.contains(l) {
            n += 1;
            assert!(
                i > 0 && lines[i - 1] == "#pragma clang loop unroll(full)",
                "固定回数ループに unroll(full) が無い: {l}"
            );
        }
    }
    assert_eq!(n, 12, "固定回数ループの数");
    assert_eq!(c.matches("#pragma clang loop unroll(full)").count(), 12);
}
