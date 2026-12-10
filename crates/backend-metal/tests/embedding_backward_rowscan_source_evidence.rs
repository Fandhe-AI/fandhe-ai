//! イシュー #5047: `shaders/embedding_backward_rowscan.metal` の REQ-8 境界検査・simd 演算の一様性・
//! 禁止構文なしの字句上の形を検査する Linux CI 向け証跡テスト。
//!
//! # 保証の範囲（字句レベルの証跡。意味の保証ではない）
//! 文字列検査だけで MSL をコンパイルも実行もしない。数値と失敗通知の正は Metal 実機の `#[ignore]` テスト
//! （`embedding_device_real_device.rs`・`embedding_backward_rowscan_real_device_tests_5047.rs`）で、
//! 本ファイルが通っても動作は保証されない。

const ROWSCAN: &str = include_str!("../src/shaders/embedding_backward_rowscan.metal");
const RESIDENT: &str = include_str!("../src/shaders/embedding_resident.metal");
const EMB_RS: &str = include_str!("../src/embedding_resident.rs");

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// `kernel void <name>(` の引数宣言（`) {` まで）。
fn args_of(src: &str, name: &str) -> String {
    let code = strip_comments(src);
    let head = format!("kernel void {name}(");
    let a = code.find(&head).expect("kernel") + head.len();
    let b = code[a..].find("\n) {").expect("args end") + a;
    code[a..b].to_string()
}

#[test]
fn arguments_extend_the_reference_kernel_without_changing_buffer_slots() {
    let old = args_of(RESIDENT, "embedding_bwd_f32");
    let new = args_of(ROWSCAN, "embedding_bwd_rowscan_f32");
    let old_buffers: Vec<&str> = old.lines().filter(|l| l.contains("[[buffer(")).collect();
    let new_buffers: Vec<&str> = new.lines().filter(|l| l.contains("[[buffer(")).collect();
    assert_eq!(old_buffers, new_buffers);
    assert_eq!(new_buffers.len(), 16);
}

#[test]
fn bounds_checks_precede_every_access_and_returns_are_threadgroup_uniform() {
    let code = strip_comments(ROWSCAN);
    for needle in [
        "ids_idx >= (ulong)ids_end",
        "g_idx >= (ulong)g_end",
        "dst < (ulong)grad_end",
    ] {
        assert!(code.contains(needle), "{needle} なし");
    }
    assert!(code.find("ids_idx >= (ulong)ids_end").unwrap() < code.find("ids[ids_idx]").unwrap());
    assert!(code.find("g_idx >= (ulong)g_end").unwrap() < code.find("g[g_idx]").unwrap());
    assert!(code.find("dst_ok =").unwrap() < code.find("grad[dst]").unwrap());
    // 早期 return は threadgroup 一様な 2 形だけ（simd 演算の一様性）。
    assert_eq!(code.matches("return;").count(), 2);
    assert!(code.contains("if (tg_threads.x != 32u || tg_threads.y != 1u) {"));
    assert!(code.contains("if (r >= v) {\n        return;\n    }"));
}

#[test]
fn forbidden_constructs_are_absent_and_scan_is_ordered() {
    let code = strip_comments(ROWSCAN);
    for banned in [
        "threadgroup_barrier",
        "threadgroup ",
        "#pragma",
        "fast::",
        "atomic_fetch",
        "atomic_exchange",
        "break;",
        "unsafe",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned}");
    }
    let stores = code.matches("atomic_store_explicit(").count();
    assert_eq!(
        code.matches("atomic_store_explicit(status, 1u, memory_order_relaxed)")
            .count(),
        stores
    );
    for needed in ["simd_ballot(", "ctz(", "simd_any("] {
        assert!(code.contains(needed), "{needed} なし");
    }
    assert_eq!(code.matches("emb_f64_add(acc, emb_f64_widen(").count(), 1);
    assert_eq!(code.matches("emb_f64_narrow(").count(), 1);
    assert!(code.contains("ulong acc = emb_f64_widen(0u);"));
    assert!(code.contains("grad[dst] = as_type<float>(0u);"));
    assert!(!code.contains("#define EMB_F64") && !code.contains("inline "));
}

#[test]
fn host_concatenates_sources_checks_width_and_has_no_unsafe() {
    assert!(EMB_RS.contains("concat!(\n    include_str!(\"shaders/embedding_resident.metal\")"));
    assert!(EMB_RS.contains("include_str!(\"shaders/embedding_backward_rowscan.metal\")"));
    let host = EMB_RS.split("fn encode_backward_with(").nth(1).expect("fn");
    assert!(host.contains("pipeline.threadExecutionWidth() != EMB_ROWSCAN_WIDTH"));
    assert!(
        host.find("threadExecutionWidth()").unwrap() < host.find("encode_with_status(").unwrap()
    );
    assert!(host.contains("end_u32(ids.len()),\n                        end_u32(g.len()),\n                        end_u32(grad.len()),"));
    assert!(!strip_comments(EMB_RS).contains("unsafe"));
}
