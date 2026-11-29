//! イシュー #4517: `shaders/embedding_resident.metal` と、その起動側（`ops.rs`・`embedding_resident.rs`）に、
//! REQ-8 境界検査・複製ヘルパのドリフト防止・新規 `unsafe` なしの**字句上の形**が残っていることを検査する
//! Linux CI 向けの証跡テスト（`cross_entropy_source_evidence.rs` と同じ位置づけ）。
//!
//! # 保証の範囲（字句レベルの証跡。意味の保証ではない）
//! `include_str!` した本文への文字列検査だけで、MSL をコンパイルも実行もしない。数値（Tape との bit 一致）と
//! 失敗通知（status・NaN 埋め）の挙動の正は、Metal 実機の `#[ignore]` テスト
//! （`embedding_device_real_device.rs`・facade の `train_step_chain_embedding_tests_4388::metal`）で、本ファイルが
//! 通っても動作は保証されない。意味が等価な書き換えやヘルパ関数への移動は検出しない。

const MSL: &str = include_str!("../src/shaders/embedding_resident.metal");
const GATHER_SCATTER: &str = include_str!("../src/shaders/gather_scatter.metal");
const CROSS_ENTROPY: &str = include_str!("../src/shaders/cross_entropy.metal");
const OPS: &str = include_str!("../src/ops.rs");
const EMB_RS: &str = include_str!("../src/embedding_resident.rs");
const MODEL_RS: &str = include_str!("../src/embedding_device_model.rs");

/// `//` 行コメントを除いたソース。
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn kernel_body(name: &str) -> String {
    let code = strip_comments(MSL);
    let head = format!("kernel void {name}(");
    let start = code
        .find(&head)
        .unwrap_or_else(|| panic!("カーネル {name} が見つかりません"));
    let rest = &code[start + head.len()..];
    let end = rest.find("kernel void").unwrap_or(rest.len());
    rest[..end].to_string()
}

/// `fn name` から次の `\n    fn ` までの本文（impl 内メソッド用）。
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let head = format!("fn {name}(");
    let start = src
        .find(&head)
        .unwrap_or_else(|| panic!("fn {name} が見つかりません"));
    let rest = &src[start + head.len()..];
    let end = rest.find("\n    fn ").unwrap_or(rest.len());
    &rest[..end]
}

/// 複製ヘルパが元ファイルと接頭辞違いだけで一致すること（コメントを除いて比較）。
#[test]
fn soft_f64_helpers_are_verbatim_copies_of_gather_scatter() {
    let slice = |code: &str, from: &str, to: &str| {
        let a = code.find(from).unwrap_or_else(|| panic!("{from} なし"));
        let b = code[a..].find(to).unwrap_or_else(|| panic!("{to} なし")) + a + to.len();
        code[a..b].to_string()
    };
    let end = "return sign | (exp_field << 23) | (uint)q;\n}";
    let gs = slice(&strip_comments(GATHER_SCATTER), "#define GS_F64_SIGN", end)
        .replace("GS_F64", "EMB_F64")
        .replace("GS_F32", "EMB_F32")
        .replace("gs_f64", "emb_f64");
    let emb = slice(&strip_comments(MSL), "#define EMB_F64_SIGN", end);
    assert_eq!(gs, emb, "emb_f64_* が gs_f64_* の逐語複製でなくなった");
}

#[test]
fn decode_helper_is_verbatim_copy_of_ce_decode_target() {
    let take = |code: String, name: &str| {
        let a = code.find(&format!("inline bool {name}(")).unwrap();
        let b = code[a..].find("\n}\n").unwrap() + a + 3;
        code[a..b].replace(name, "NAME")
    };
    assert_eq!(
        take(strip_comments(CROSS_ENTROPY), "ce_decode_target"),
        take(strip_comments(MSL), "emb_decode_id")
    );
}

#[test]
fn kernels_keep_bounds_checks_and_forbidden_constructs_are_absent() {
    let code = strip_comments(MSL);
    for banned in [
        "threadgroup_barrier",
        "simdgroup",
        "threadgroup ",
        "#pragma",
        "fast::",
        "atomic_fetch",
        "atomic_exchange",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned} が含まれる");
    }
    // atomic は status への relaxed store だけ。
    assert_eq!(code.matches("atomic_store_explicit(").count(), 2);
    assert_eq!(
        code.matches("atomic_store_explicit(status, 1u, memory_order_relaxed)")
            .count(),
        2
    );
    // 早期 return は `gid >= numel|total` の形だけ（カーネル冒頭）。
    let fwd = kernel_body("embedding_fwd_f32");
    let bwd = kernel_body("embedding_bwd_f32");
    assert!(fwd.contains("if ((ulong)gid >= numel) {\n        return;\n    }"));
    assert!(bwd.contains("if ((ulong)gid >= total) {\n        return;\n    }"));
    // forward: 復号失敗時は weight を索引せず NaN と status。添字は ulong。
    assert!(fwd.contains("if (!emb_decode_id("));
    assert!(fwd.contains("(ulong)id * (ulong)d"));
    assert!(fwd.contains("out[gid] = as_type<float>(0x7FC00000u);"));
    // backward: 全 id を走査（break しない）・昇順の soft-f64 加算・最後に 1 回 narrow・bit コピーへ近道しない。
    assert!(bwd.contains("for (uint i = 0u; i < m; ++i)"));
    assert!(!bwd.contains("break;"));
    assert!(bwd.contains("acc = emb_f64_add(acc, emb_f64_widen("));
    assert_eq!(bwd.matches("emb_f64_narrow(").count(), 1);
    assert!(bwd.contains("ulong acc = emb_f64_widen(0u);"));
    assert!(bwd.contains("grad[dst] = as_type<float>(0u);"));
}

#[test]
fn host_validates_before_allocation_and_context() {
    let fwd = fn_body(OPS, "embedding_forward_device_impl");
    let plan = fwd.find("plan_embedding_forward(").unwrap();
    for later in [
        "cached_context()",
        "alloc_zeroed(",
        "encode_forward_tracked(",
    ] {
        assert!(plan < fwd.find(later).unwrap(), "{later} が plan より前");
    }
    let bwd = fn_body(OPS, "embedding_backward_device_impl");
    let plan = bwd.find("plan_embedding_backward(").unwrap();
    let alias = bwd.find("check_grads_not_aliased(").unwrap();
    assert!(plan < alias);
    for later in [
        "cached_context()",
        "alloc_zeroed_pooled(",
        "encode_backward_tracked(",
    ] {
        assert!(alias < bwd.find(later).unwrap(), "{later} が別名検査より前");
    }
}

#[test]
fn no_new_unsafe_and_compile_goes_through_compile_options() {
    for (name, src) in [("embedding_resident.rs", EMB_RS), ("model", MODEL_RS)] {
        assert!(!strip_comments(src).contains("unsafe"), "{name} に unsafe");
    }
    assert!(!strip_comments(MSL).contains("unsafe"));
    assert!(EMB_RS.contains("pipeline::compile_options()"));
    assert!(
        EMB_RS.contains("encode_with_status("),
        "status 付きの encode を使うこと"
    );
    assert!(!fn_body(OPS, "embedding_forward_device_impl").contains("synchronize"));
    assert!(!fn_body(OPS, "embedding_backward_device_impl").contains("synchronize"));
}
