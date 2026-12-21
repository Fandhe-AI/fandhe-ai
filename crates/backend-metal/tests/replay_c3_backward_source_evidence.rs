//! `shaders/replay_c3_backward.metal` が main の疎な逆伝播（`conv_pool_fused_backward.metal`）の演算列を保ち、
//! REQ-8 境界検査・禁止構文の不在・新規 `unsafe` なしの形を残していることを字句で検査する Linux CI 向け証跡テスト。
//! MSL をコンパイルも実行もしない（数値の正は実機テスト）。

const NEW: &str = include_str!("../src/shaders/replay_c3_backward.metal");
const MAIN: &str = include_str!("../src/shaders/conv_pool_fused_backward.metal");
const FWD: &str = include_str!("../src/shaders/replay_c3_fused.metal");
const RUN_RS: &str = include_str!("../src/replay_c3_backward.rs");

fn code(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn norm(src: &str) -> String {
    code(src).split_whitespace().collect::<Vec<_>>().join(" ")
}

fn slice(src: &str, from: &str, to: &str) -> String {
    let s = norm(src);
    let i = s.find(from).unwrap_or_else(|| panic!("{from} が無い"));
    let j = s[i..].find(to).unwrap_or_else(|| panic!("{to} が無い")) + i;
    s[i..j].to_string()
}

#[test]
fn decode_id_is_verbatim_from_forward() {
    let (a, b) = ("inline bool rc3_decode_id", "kernel void");
    assert_eq!(slice(NEW, a, b), slice(FWD, a, b));
}

#[test]
fn accumulation_shapes_follow_main() {
    let n = norm(NEW);
    // dW・db: 項は f32 の積を ebc_x_add で足し、narrow と NaN を書き分ける（x の読みだけ表からの gather）。
    assert!(n.contains("float term = tg_g[n_i] * table[xi]; ebc_x_add(acc, as_type<uint>(term));"));
    assert!(n.contains("ebc_x_add(acc, as_type<uint>(tg_g[n_i]));"));
    assert!(
        norm(MAIN).contains("float term = tg_g[n_i] * x[xi]; ebc_x_add(acc, as_type<uint>(term));")
    );
    assert!(n.contains(
        "bad ? as_type<float>(RC3B_QNAN) : as_type<float>(ebc_f64_narrow(ebc_x_f64(acc)))"
    ));
    // tp の分岐（-1 は当たりなし・-2 は不正）。
    let a =
        "int tp = tg_tp[n_i]; if (tp == -1) { continue; } if (tp == -2) { bad = true; continue; }";
    assert_eq!(slice(NEW, a, "uint row_id"), slice(MAIN, a, "long i"));
    // 行 id は共有表（-1: 項なし、-2: 不正）か項ごとの復号のどちらでも、同じ条件で飛ばす・不正にする。
    assert!(n.contains("int r = tg_row[n_i * k + kw]; if (r == -1) { continue; } if (r == -2) { bad = true; continue; } row_id = (uint)r;"));
    assert!(n.contains("if (i < 0 || i >= (long)t) { continue; }"));
    // dX: o 方向は f32 の fma、kw ごとに +0 始まりの dcol を ebc_x_add で足す（当たり 0 件でも足す）。
    assert!(n.contains("dcol[j] = fma(w[wi], gv, dcol[j]);"));
    assert!(n.contains("ebc_x_add(acc[j], as_type<uint>(dcol[j]));"));
    // dX の当たり語は o 昇順（ctz で最下位ビットから）に fma する。語どうしも昇順。
    assert!(n.contains("uint oi = wd * RC3B_WORD + ctz(word); word &= word - 1u;"));
    assert!(n.contains("for (uint wd = 0u; wd < nw; ++wd) {"));
    // 合流は既定で binary64 を経由する。ネイティブ f32 の加算は、4 チャネルとも両項が `rc3b_native_ok`
    // （0 または指数部 27〜254 の正規数）のときだけ `rc3b_add_native` で行う（それ以外は 4 本とも binary64 経由）。
    assert!(n.contains("ebc_f64_narrow(ebc_f64_add(ebc_f64_widen(cur[j]), ebc_f64_widen(dj[j])))"));
    assert!(n.contains("bool native = have;"));
    assert!(n.contains("native = native && rc3b_native_ok(cur[j]) && rc3b_native_ok(dj[j]);"));
    assert!(n.contains("if (native) {"));
    assert!(n.contains("return (b & 0x7FFFFFFFu) == 0u || (e >= 27u && e <= 254u);"));
    assert!(n.contains("return as_type<uint>(as_type<float>(a) + as_type<float>(b));"));
    assert!(n.contains("cur[j] = rc3b_add_native(cur[j], dj[j]);"));
    assert!(!n.contains("cur[j] + d"));
    assert!(!n.contains("cur[j] += "));
}

#[test]
fn forbidden_constructs_are_absent() {
    let c = code(NEW);
    for banned in ["fast::", "atomic_fetch", "atomic_exchange", "break;"] {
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
    before("nb * (ulong)(RC3B_PS + 1u) > (ulong)params_len", "params[");
    before("ai < (ulong)info_len && gi < (ulong)g_len", "info[ai]");
    before("ii >= (ulong)ids_len", "ids[ii]");
    before("xi >= (ulong)table_len", "table[xi]");
    before("wi < (ulong)grad_len", "grad[wi] =");
    before("di < (ulong)grad_len", "grad[di] =");
    before("bi >= (ulong)bits_len", "bits[bi]");
    before(
        "ai >= (ulong)info_len || gi >= (ulong)g_len",
        "as_type<int>(info[ai]); if (a != (int)tp)",
    );
    before("wi >= (ulong)w_len", "w[wi]");
    before("di < (ulong)dx_len", "dx[di] =");
    // dX 役の表: arg の行は info・g の実長を見てから読み、当たり語は bits の実長を見てから読む。
    before(
        "if (ai < (ulong)info_len && gi < (ulong)g_len) { int x = as_type<int>(info[ai]);",
        "tg_a[oi] = a;",
    );
    before(
        "if (bi >= (ulong)bits_len) { wbad = 1u; } else if (((bits[bi] >>",
        "tg_m[it] = word;",
    );
    before("tp < tp_lo || tp > tp_hi", "uint word = tg_m[ix];");
    before(
        "if (gi >= (ulong)g_len) {",
        "float gv = g[gi]; ulong wrow = (ulong)oi * ck + (ulong)c0 * (ulong)k + (ulong)kw; #pragma clang loop unroll(full) for (uint j = 0u; j < RC3B_DX_CPT; ++j) { ulong wi = wrow + (ulong)j * (ulong)k; if (j < nch) { if (wi >= (ulong)w_len) { bad[j] = true; } else { dcol[j] = fma(w[wi], gv, dcol[j]); } } } } } } else",
    );
    assert!(c.contains("tgs != RC3B_THREADS"));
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
