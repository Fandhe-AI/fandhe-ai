//! `shaders/replay_small.metal` と起動側に、REQ-8 境界検査・禁止構文の不在・新規 `unsafe` なしの字句上の形が
//! 残っていることを検査する Linux CI 向けの証跡テスト。MSL をコンパイルも実行もしない（数値の正は実機テスト）。

const MSL: &str = include_str!("../src/shaders/replay_small.metal");
const RUN_RS: &str = include_str!("../src/replay_small.rs");
const MODEL_RS: &str = include_str!("../src/replay_small_model.rs");

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn kernel(name: &str) -> String {
    let code = strip_comments(MSL);
    let head = format!("kernel void {name}(");
    let start = code
        .find(&head)
        .unwrap_or_else(|| panic!("{name} が見つかりません"));
    let rest = &code[start + head.len()..];
    let end = rest.find("kernel void").unwrap_or(rest.len());
    rest[..end].to_string()
}

const KERNELS: [&str; 5] = [
    "replay_transpose_f32",
    "replay_concat_dropout_f32",
    "replay_split_dropout_bwd_f32",
    "replay_fill_rows_u32",
    "replay_pad_copy_u32",
];

#[test]
fn forbidden_constructs_are_absent() {
    let code = strip_comments(MSL);
    for banned in [
        "threadgroup",
        "simdgroup",
        "#pragma",
        "fast::",
        "atomic_fetch",
        "atomic_exchange",
        "fma(",
        "mad(",
        "break;",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned} が含まれる");
    }
    assert_eq!(
        code.matches("atomic_store_explicit").count(),
        code.matches("atomic_store_explicit(status, 1u, memory_order_relaxed)")
            .count(),
        "status への relaxed store 以外の atomic がある"
    );
}

#[test]
fn every_kernel_has_single_early_return_and_end_checks_before_access() {
    for name in KERNELS {
        let body = kernel(name);
        assert!(
            body.contains("if (gid >= total) {\n        return;\n    }"),
            "{name}: gid >= total の早期 return がない"
        );
        assert!(
            body.contains("(ulong)"),
            "{name}: ulong で添字を組んでいない"
        );
        assert!(body.contains("status"), "{name}: status を立てない");
    }
    // 書き込み（`out[o] =`／`dst[o] =`）より前に終端検査がある。
    for (name, end_check, write) in [
        ("replay_transpose_f32", ">= (ulong)out_end", "out[o] ="),
        ("replay_concat_dropout_f32", ">= (ulong)out_end", "out[o] ="),
        (
            "replay_split_dropout_bwd_f32",
            ">= (ulong)out_end",
            "out[o] =",
        ),
        ("replay_fill_rows_u32", ">= (ulong)dst_end", "dst[o] ="),
        ("replay_pad_copy_u32", ">= (ulong)out_end", "out[o] ="),
    ] {
        let body = kernel(name);
        let c = body
            .find(end_check)
            .unwrap_or_else(|| panic!("{name}: 終端検査なし"));
        let w = body
            .find(write)
            .unwrap_or_else(|| panic!("{name}: 書き込みなし"));
        assert!(c < w, "{name}: 終端検査が書き込みより後");
    }
    // 読み出し側の終端検査。
    for (name, reads) in [
        ("replay_transpose_f32", vec![">= (ulong)src_end"]),
        (
            "replay_concat_dropout_f32",
            vec![">= (ulong)a_end", ">= (ulong)mask_end"],
        ),
        (
            "replay_split_dropout_bwd_f32",
            vec![">= (ulong)a_end", ">= (ulong)mask_end"],
        ),
        ("replay_pad_copy_u32", vec![">= (ulong)src_end"]),
    ] {
        let body = kernel(name);
        for r in reads {
            assert!(body.contains(r), "{name}: {r} がない");
        }
    }
}

#[test]
fn copy_kernels_keep_bits_and_dropout_is_a_single_multiply() {
    for name in [
        "replay_transpose_f32",
        "replay_fill_rows_u32",
        "replay_pad_copy_u32",
    ] {
        let body = kernel(name);
        assert!(!body.contains("float"), "{name}: コピー系が float を使う");
        assert!(body.contains("uint"), "{name}: uint でない");
    }
    let c = kernel("replay_concat_dropout_f32");
    assert!(c.contains("if ((as_type<uint>(m) & 0x7fffffffu) != 0u)") && c.contains("src[s] * m"));
    let s = kernel("replay_split_dropout_bwd_f32");
    assert!(s.contains("out[o] = g[gi] * mask[mi];"));
    assert!(!s.contains("0.0f"), "split は +0 の上書きをしない");
}

#[test]
fn host_side_has_no_unsafe() {
    for (name, src) in [
        ("replay_small.rs", RUN_RS),
        ("replay_small_model.rs", MODEL_RS),
    ] {
        assert!(
            !strip_comments(src).contains("unsafe"),
            "{name} に unsafe がある"
        );
    }
}
