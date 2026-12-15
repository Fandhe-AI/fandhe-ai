//! `shaders/replay_c3_fused.metal` が main の融合順伝播（`conv_pool_fused.metal`）の本体を逐語で保ち、
//! REQ-8 境界検査・禁止構文の不在・新規 `unsafe` なしの形を残していることを字句で検査する Linux CI 向け証跡テスト。
//! MSL をコンパイルも実行もしない（数値の正は実機テスト）。

const NEW: &str = include_str!("../src/shaders/replay_c3_fused.metal");
const MAIN: &str = include_str!("../src/shaders/conv_pool_fused.metal");
const RUN_RS: &str = include_str!("../src/replay_c3_fused.rs");

fn code(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn norm(src: &str) -> String {
    code(src).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `from` から `to` の手前までの正規化済み区間。
fn slice(src: &str, from: &str, to: &str) -> String {
    let s = norm(src);
    let i = s.find(from).unwrap_or_else(|| panic!("{from} が無い"));
    let j = s[i..].find(to).unwrap_or_else(|| panic!("{to} が無い")) + i;
    s[i..j].to_string()
}

#[test]
fn verbatim_sections_match_main() {
    // A タイル。
    let a = (
        "for (uint idx = tid; idx < CPF_BM * CPF_BK",
        "for (uint kk = sg; kk < CPF_BK",
    );
    assert_eq!(slice(NEW, a.0, a.1), slice(MAIN, a.0, a.1), "A タイル");
    // MMA ループ。
    let m = ("for (uint kf = 0u; kf < 2u; kf++)", "for (uint pass = 0u");
    assert_eq!(slice(NEW, m.0, m.1), slice(MAIN, m.0, m.1), "MMA ループ");
    // 後段の store と z・max キー。
    let p = (
        "for (uint pass = 0u; pass < 2u; pass++)",
        "uint tile_key = simd_max(local_key);",
    );
    assert_eq!(slice(NEW, p.0, p.1), slice(MAIN, p.0, p.1), "後段");
    // first-match。
    let f = (
        "if (tile_key > best_key[pass * 4u + i]) {",
        "best_gate[pass * 4u + i] = gate; }",
    );
    assert_eq!(slice(NEW, f.0, f.1), slice(MAIN, f.0, f.1), "first-match");
    // ヘルパ・タイル定数。
    let h = ("#define CPF_BM 64u", "kernel void");
    let new_h = slice(NEW, h.0, h.1);
    assert!(new_h.starts_with(&slice(MAIN, h.0, "inline bool cpf_is_nan")));
}

#[test]
fn forbidden_constructs_are_absent() {
    let c = code(NEW);
    for banned in [
        "fast::",
        "fma(",
        "mad(",
        "atomic_fetch",
        "atomic_exchange",
        "break;",
    ] {
        assert!(!c.contains(banned), "禁止構文 {banned}");
    }
    assert_eq!(
        c.matches("atomic_store_explicit").count(),
        c.matches("atomic_store_explicit(status, 1u, memory_order_relaxed)")
            .count(),
        "status への relaxed store 以外の atomic がある"
    );
}

#[test]
fn bounds_are_checked_before_access() {
    let c = norm(NEW);
    let before = |check: &str, access: &str| {
        let ci = c.find(check).unwrap_or_else(|| panic!("{check} が無い"));
        let ai = c.find(access).unwrap_or_else(|| panic!("{access} が無い"));
        assert!(ci < ai, "{check} は {access} より前");
    };
    before("ii < (ulong)ids_len", "ids[ii]");
    before("xi < (ulong)table_len", "table[xi]");
    before("nb * (ulong)RC3_PS > (ulong)params_len", "params[");
    before("oi < (ulong)pooled_len", "pooled[oi] =");
    before("3ul * plane <= (ulong)info_len", "info[oi] =");
    before("bi < (ulong)bits_len", "bits_out[bi] =");
    assert!(c.contains("rc3_decode_id(ids[ii], vocab, row_id)"));
}

#[test]
fn launcher_has_no_unsafe_and_single_dispatch() {
    let c = code(RUN_RS);
    assert!(!c.contains("unsafe"), "unsafe を持たない");
    assert_eq!(
        c.matches("dispatchThreadgroups_threadsPerThreadgroup")
            .count(),
        1
    );
}
