//! イシュー #4365: `shaders/cross_entropy.metal` に REQ-8 境界検査・CPU 参照と同じ演算順・
//! 整数 bit 復号・失敗通知の仕組みが実在することを機械検査する証跡テスト。
//!
//! `mse_source_evidence.rs` と同じ位置づけ: `include_str!` による contains 検査だけで完結し、
//! Metal 実機・`cfg(target_os = "macos")` を必要とせず Linux CI でも green になる
//! （MSL は Linux でコンパイルできないため、シェーダの文法・実行は実機テスト
//! `cross_entropy_device_parity.rs` でしか確かめられない）。

const SRC: &str = include_str!("../src/shaders/cross_entropy.metal");

/// `//` 行コメントを除いたソース（説明コメント中の語句で検査が通らないようにする）。
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// コメントを除いたカーネル `name` の本体（`kernel void name(` から次の `kernel void` まで）。
fn kernel_body(name: &str) -> String {
    let code = strip_comments(SRC);
    let head = format!("kernel void {name}(");
    let start = code
        .find(&head)
        .unwrap_or_else(|| panic!("カーネル {name} が見つかりません"));
    let rest = &code[start + head.len()..];
    let end = rest.find("kernel void").unwrap_or(rest.len());
    rest[..end].to_string()
}

/// REQ-8: 全カーネルの手動境界チェック（行ガード・列ループ上限・行起点 `ulong`）を
/// コメントを除いた各カーネル本体で個別に検査する。
#[test]
fn ce_kernels_keep_manual_bounds_checks() {
    for name in ["ce_row_loss_f32", "ce_backward_f32"] {
        let body = kernel_body(name);
        assert!(body.contains("if (s >= m)"), "{name}: 行ガード `s >= m`");
        assert!(
            body.contains("ulong base = (ulong)s * (ulong)c;"),
            "{name}: 行起点は ulong（u32 オーバーフローで境界検査を迂回させない）"
        );
        let loops = body.matches("for (uint j = 0u;").count();
        let bounded = body.matches("for (uint j = 0u; j < c; ++j)").count();
        assert!(loops >= 2, "{name}: 列ループが想定数ない");
        assert_eq!(loops, bounded, "{name}: すべての列ループの上限が `j < c`");
    }
    let fin = kernel_body("ce_finalize_f32");
    assert!(
        fin.contains("for (ulong s = 0; s < (ulong)m; ++s)"),
        "finalize の行ループ上限は ulong"
    );
    assert!(
        fin.contains("if (tid != 0u)"),
        "finalize は 1 スレッドだけが動く"
    );
}

/// CPU 参照と同じ演算順: 縮約に simdgroup 系・fast 系を使わない。
#[test]
fn ce_reduction_matches_cpu_order_without_simd_or_fast_math() {
    for banned in [
        "simd_sum",
        "simd_max",
        "fmax(",
        "fmin(",
        "exp2",
        "fast::",
        "threadgroup float",
    ] {
        assert!(
            !SRC.contains(banned),
            "cross_entropy.metal に `{banned}` が含まれています（演算順が CPU 参照と変わる）"
        );
    }
    assert!(SRC.contains("sum += exp("), "列順の f32 逐次和");
    assert!(SRC.contains("float lse = mx + log(sum);"));
    assert!(
        SRC.contains("total += row_loss[s];"),
        "行損失は行順に f32 で加算"
    );
    assert!(
        SRC.contains("total / (float)m"),
        "mean は除算（逆数乗算にしない）"
    );
    assert!(SRC.contains("/= sum;") && SRC.contains("-= 1.0f;") && SRC.contains("*= scale;"));
}

/// target の復号は bit 列だけで行い、uint 同士で比較する（非正規化数の flush・`(float)c` の丸め対策）。
#[test]
fn ce_target_decode_uses_integer_bits_only() {
    assert!(SRC.contains("as_type<uint>(tf)"));
    assert!(SRC.contains("v >= c"), "uint 同士の範囲比較");
    assert!(!SRC.contains("floor("), "浮動小数の floor 比較は使わない");
    assert!(!SRC.contains("(float)c"), "c を float へ丸めて比較しない");
}

/// 失敗通知: atomic は status への relaxed store だけ。fetch 系は使わない。
#[test]
fn ce_status_uses_only_relaxed_atomic_store() {
    assert_eq!(
        SRC.matches("atomic_store_explicit(status, 1u, memory_order_relaxed);")
            .count(),
        2
    );
    for banned in ["atomic_fetch", "atomic_exchange", "atomic_compare"] {
        assert!(!SRC.contains(banned), "`{banned}` は使わない");
    }
}

/// 不正 target の行は NaN で埋める（未書き込みを残さない）。
#[test]
fn ce_invalid_rows_are_filled_with_nan() {
    assert!(SRC.contains("row_loss[s] = ce_nan();"));
    assert!(SRC.contains("dlogits[base + (ulong)j] = ce_nan();"));
}
