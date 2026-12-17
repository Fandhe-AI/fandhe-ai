//! `shaders/replay_nonfinite.metal` と起動側に、REQ-8 境界検査・ビット判定・禁止構文の不在・新規 `unsafe` なしの
//! 字句上の形が残っていることを検査する Linux CI 向けの証跡テスト。MSL をコンパイルも実行もしない
//! （実機の正は `replay_nonfinite_real_device_tests_5237`）。

const MSL: &str = include_str!("../src/shaders/replay_nonfinite.metal");
const RUN_RS: &str = include_str!("../src/replay_nonfinite.rs");
const MODEL_RS: &str = include_str!("../src/replay_nonfinite_model.rs");

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_kernel_decides_by_exponent_bits_only() {
    let code = strip_comments(MSL);
    assert!(code.contains("(v & 0x7f800000u) == 0x7f800000u"));
    for banned in [
        "isfinite",
        "isnan",
        "isinf",
        "isnormal",
        "as_type<float>",
        "float",
        "half",
        "fast::",
        "fma(",
        "#pragma",
        "threadgroup",
        "simdgroup",
        "break;",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned} が含まれる");
    }
}

#[test]
fn reads_are_guarded_by_total_and_each_length_before_access() {
    let code = strip_comments(MSL);
    assert!(code.contains("if (gid >= total) {\n        return;\n    }"));
    for (idx, read) in [(0, "s0[i]"), (1, "s1[i]"), (2, "s2[i]"), (3, "s3[i]")] {
        let guard = format!("i < len{idx}");
        let g = code.find(&guard);
        let r = code.find(read);
        match (idx, g, r) {
            (3, _, Some(r)) => assert!(
                code.find("i >= len3").is_some_and(|g| g < r),
                "len3 の検査が s3 の読み出しより後"
            ),
            (_, Some(g), Some(r)) => assert!(g < r, "len{idx} の検査が読み出しより後"),
            _ => panic!("len{idx} の検査か読み出しがない"),
        }
    }
}

#[test]
fn only_or_atomics_write_the_flag_and_the_run_bit_comes_from_thread_zero() {
    let code = strip_comments(MSL);
    assert_eq!(code.matches("atomic_fetch_or_explicit").count(), 2);
    assert_eq!(code.matches("memory_order_relaxed").count(), 2);
    assert!(!code.contains("atomic_store") && !code.contains("atomic_exchange"));
    assert!(code.contains("if (gid == 0u && ran_bit != 0u)"));
}

#[test]
fn host_side_has_no_unsafe() {
    for (name, src) in [
        ("replay_nonfinite.rs", RUN_RS),
        ("replay_nonfinite_model.rs", MODEL_RS),
    ] {
        assert!(
            !strip_comments(src).contains("unsafe"),
            "{name} に unsafe がある"
        );
    }
}
