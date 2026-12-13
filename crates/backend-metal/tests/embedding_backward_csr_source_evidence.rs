//! #4838: `shaders/embedding_backward_csr.metal` と起動側に、REQ-8 境界検査・複製ヘルパのドリフト防止・
//! 新規 `unsafe` なしの字句上の形が残っていることを検査する Linux CI 向けの証跡テスト。
//!
//! # 保証の範囲（字句レベルの証跡。意味の保証ではない）
//! `include_str!` した本文への文字列検査だけで、MSL をコンパイルも実行もしない。数値（CPU との bit 一致）の
//! 正は Metal 実機の `#[ignore]` テスト（`embedding_backward_csr_parity.rs`）で、本ファイルが通っても動作は
//! 保証されない。

const MSL: &str = include_str!("../src/shaders/embedding_backward_csr.metal");
const GATHER_SCATTER: &str = include_str!("../src/shaders/gather_scatter.metal");
const OPS: &str = include_str!("../src/ops.rs");
const RUN_RS: &str = include_str!("../src/embedding_backward_csr.rs");
const MODEL_RS: &str = include_str!("../src/embedding_backward_csr_model.rs");

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn kernel_body() -> String {
    let code = strip_comments(MSL);
    let head = "kernel void embedding_bwd_csr_f32(";
    let start = code.find(head).expect("カーネルが見つかりません");
    code[start + head.len()..].to_string()
}

#[test]
fn soft_f64_helpers_are_verbatim_copies_of_gather_scatter() {
    let slice = |code: &str, from: &str, to: &str| {
        let a = code.find(from).unwrap_or_else(|| panic!("{from} なし"));
        let b = code[a..].find(to).unwrap_or_else(|| panic!("{to} なし")) + a + to.len();
        code[a..b].to_string()
    };
    let end = "return sign | (exp_field << 23) | (uint)q;\n}";
    let gs = slice(&strip_comments(GATHER_SCATTER), "#define GS_F64_SIGN", end)
        .replace("GS_F64", "EBC_F64")
        .replace("GS_F32", "EBC_F32")
        .replace("gs_f64", "ebc_f64");
    let ebc = slice(&strip_comments(MSL), "#define EBC_F64_SIGN", end);
    assert_eq!(gs, ebc, "ebc_f64_* が gs_f64_* の逐語複製でなくなった");
}

#[test]
fn kernel_keeps_bounds_checks_and_forbidden_constructs_are_absent() {
    let code = strip_comments(MSL);
    for banned in [
        "threadgroup_barrier",
        "simdgroup",
        "threadgroup ",
        "#pragma",
        "fast::",
        "atomic_fetch",
        "atomic_exchange",
        "break;",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned} が含まれる");
    }
    let body = kernel_body();
    // 早期 return は `gid >= total` の 1 形だけ（ほかは status を立てる経路）。
    assert!(body.contains("if ((ulong)gid >= total) {\n        return;\n    }"));
    // 各終端（offsets・perm・g・out）の `ulong` 検査が、対応する読み出し・書き込みより前にある。
    for (name, slot) in [
        ("g_end", 10),
        ("perm_end", 11),
        ("offsets_end", 12),
        ("out_end", 13),
    ] {
        assert!(
            MSL.contains(&format!("constant uint& {name} [[buffer({slot})]]")),
            "{name} の引数が buffer({slot}) でない"
        );
        assert!(body.contains(&format!("(ulong){name}")), "{name} 検査なし");
    }
    assert!(body.find("(ulong)gid >= (ulong)out_end").unwrap() < body.find("out[gid]").unwrap());
    assert!(
        body.find(">= (ulong)offsets_end").unwrap() < body.find("offsets[r]").unwrap(),
        "offsets の終端検査が読み出しより後"
    );
    assert!(body.find("end > n").unwrap() < body.find("perm[k]").unwrap());
    assert!(body.find("i >= n").unwrap() < body.find("(ulong)i * (ulong)d").unwrap());
    assert!(body.find("g_idx >= (ulong)g_end").unwrap() < body.find("g[g_idx]").unwrap());
    // status への store だけが atomic。
    let store = "atomic_store_explicit(status, 1u, memory_order_relaxed)";
    assert_eq!(
        body.matches("atomic_store_explicit(").count(),
        body.matches(store).count()
    );
    // 区間だけを昇順に binary64 逐次和（`ebc_x_*`）で足し、最後に 1 回 narrow。bit コピーへ近道しない。
    assert!(body.contains("for (uint k = start; k < end; ++k)"));
    assert!(body.contains("ebc_x_add(acc, as_type<uint>(g[g_idx]));"));
    assert_eq!(body.matches("ebc_f64_narrow(").count(), 1);
    assert!(body.contains("EbcXAcc acc = ebc_x_init();"));
    assert!(body.contains("ebc_f64_narrow(ebc_x_f64(acc))"));
    assert!(body.contains("out[gid] = as_type<float>(0u);"));
}

#[test]
fn padding_row_skips_only_the_add_and_keeps_range_checks() {
    let body = kernel_body();
    let skip = "bool skip_add = (has_pad != 0u && r == pad);";
    assert!(body.contains(skip));
    let loop_at = body.find("for (uint k = start; k < end; ++k)").unwrap();
    assert!(body.find(skip).unwrap() < loop_at);
    // 加算だけが `!skip_add` の内側で、範囲検査（`bad = true`）は外側にある。
    let guard = body.find("if (!skip_add) {").expect("加算のガードなし");
    let add = body.find("ebc_x_add(acc").unwrap();
    assert!(guard < add && add < body[guard..].find('}').unwrap() + guard);
    assert_eq!(body.matches("ebc_x_add(").count(), 1);
    assert_eq!(body.matches("bad = true;").count(), 2);
    assert!(body.find("i >= n").unwrap() < guard);
    assert!(body.find("g_idx >= (ulong)g_end").unwrap() < guard);
    // 早期 return で範囲検査ごと省かない。padding 行の判定はループ後の +0 書き出しだけ。
    assert_eq!(body.matches("skip_add").count(), 3);
    let tail = &body[body.find("if (bad) {").unwrap()..];
    assert!(tail.contains("if (skip_add) {\n        out[gid] = as_type<float>(0u);"));
}

#[test]
fn host_plans_before_context_and_launch() {
    let start = OPS.find("fn embedding_backward(").expect("fn なし");
    let rest = &OPS[start..];
    let end = rest.find("\n    fn ").map_or(rest.len(), |e| e + 1);
    let body = &rest[..end];
    let plan = body.find("plan_embedding_backward_csr(").unwrap();
    for later in ["cached_context()", "run_f32("] {
        assert!(plan < body.find(later).unwrap(), "{later} が plan より前");
    }
}

#[test]
fn no_new_unsafe_and_compile_goes_through_compile_options() {
    for (name, src) in [("embedding_backward_csr.rs", RUN_RS), ("model", MODEL_RS)] {
        assert!(!strip_comments(src).contains("unsafe"), "{name} に unsafe");
    }
    assert!(!strip_comments(MSL).contains("unsafe"));
    assert!(RUN_RS.contains("pipeline::compile_options()"));
}
