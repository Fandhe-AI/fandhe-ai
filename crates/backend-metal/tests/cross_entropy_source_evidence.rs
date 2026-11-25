//! イシュー #4365: `shaders/cross_entropy.metal` に REQ-8 境界検査・CPU 参照と同じ演算順・
//! 整数 bit 復号・失敗通知の**字句上の形**が残っていることを検査する Linux CI 向けの証跡テスト。
//!
//! # 保証の範囲（字句レベルの証跡。意味の保証ではない）
//! `//` 行コメントだけを除いたシェーダ本文（`include_str!`）に対する文字列・波括弧構造の検査だけで、MSL を
//! コンパイルも実行もしない。**数値（CPU 参照との REQ-2 一致）と失敗通知（status・NaN 埋め）の挙動の
//! 正は、Metal 実機の `#[ignore]` テスト**（`cross_entropy_device_parity.rs` と facade の
//! `train_step_chain_ce_metal_tests_4365`）であり、本ファイルが通っても動作は保証されない。
//!
//! - **検出する形**: 禁止語（simdgroup・fast 系）の出現／対象カーネル本体での縮約文・演算順の文字列
//!   （`/= sum` → 目標列の `-= 1.0f`〈`if (j == t)` 直下〉→ `*= scale` の出現順）／復号失敗ブロックの構造
//!   （status 設定と NaN 書き込みが失敗ブロック直下・早期 `return` より前で無条件、勾配は直下の全列ループで
//!   全要素を書く、ブロック外に重複しない）／手動境界チェックの文字列・ループ上限／status が relaxed な
//!   `atomic_store` だけ／非有限 `scale` 用の分岐が無いこと。`//` 行コメントだけを除いて数える。
//! - **検出しない形**: 意味が等価な書き換え（例: 別の式で同じ値を作る・ループの書き換え）／ヘルパ関数・
//!   マクロへ文を移した形（`#define` 経由・別 `inline` 関数内での書き込み。失敗ブロックの直下に文字列が
//!   無ければ拒否するが、逆にヘルパ内で等価に書かれても正しいとは判定できない）／変数名や空白・改行の
//!   違いによる偽陰性・偽陽性／実行時の値（`m`・`c`・`scale` の実際の範囲）／コンパイラの最適化・
//!   非正規化数の扱い・メモリ順序／文字列リテラルを含むソース。次の 3 形も検出しない（所有者判断で
//!   「検出しない形」として確定済み。#4458 の Codex P2 3 件）:
//!   - `/* */` のブロックコメント内にある必須文（除くのは `//` 行コメントだけのため、ブロックコメント
//!     内の文は実コードとして数えて検査が通りうる）。
//!   - 波括弧のない条件文で包んだ書き込み（例: `if (s > 0u) status = …;`。失敗ブロックの status・
//!     行損失の NaN・列ループの NaN が、実際には条件付きでも直下の文として数えられうる）。
//!   - backward の `*= scale` が減算の直後のまま `if (j == t)` の内側へ移った形（文字列の出現順
//!     だけを見るため、`*= scale` が目標列だけに掛かる形になっても通りうる）。
//!
//! これらの正否は実機の `#[ignore]` テストで確かめるが、実機テストが確かめる入力は限られる。
//! 不正 target の行別の NaN 検査（`invalid_targets_register_failure_on_token_and_write_nan`）は
//! `t[2]`（m=4・c=5）だけで、先頭行の書き込みを条件文で囲んで落とした形などは実機テストでも検出しない。
//!
//! `mse_source_evidence.rs` と同じ位置づけで、Metal 実機・`cfg(target_os = "macos")` を必要とせず
//! Linux CI でも green になる（MSL は Linux でコンパイルできないため、文法・実行は実機テストでしか
//! 確かめられない）。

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

/// コメントを除いたシェーダ全体（生の `SRC` に対する contains 検査は、必須文がコメントアウトされても
/// 通ってしまうため使わない。禁止語の検査も同じ入力で行い、コメント中の語句で誤検出しない）。
fn code() -> String {
    strip_comments(SRC)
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

/// CPU 参照と同じ演算順: 縮約に simdgroup 系・fast 系を使わない。必須の縮約文は、コメントを除いた
/// **対象カーネルの本体**で検査する（別カーネルや無効化されたコメント内の同名文で通さない）。
#[test]
fn ce_reduction_matches_cpu_order_without_simd_or_fast_math() {
    let code = code();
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
            !code.contains(banned),
            "cross_entropy.metal に `{banned}` が含まれています（演算順が CPU 参照と変わる）"
        );
    }
    let row = kernel_body("ce_row_loss_f32");
    assert!(row.contains("sum += exp("), "row_loss: 列順の f32 逐次和");
    assert!(
        row.contains("float lse = mx + log(sum);"),
        "row_loss: lse = mx + log(sum)"
    );
    let fin = kernel_body("ce_finalize_f32");
    assert!(
        fin.contains("total += row_loss[s];"),
        "finalize: 行損失は行順に f32 で加算"
    );
    assert!(
        fin.contains("total / (float)m"),
        "finalize: mean は除算（逆数乗算にしない）"
    );
    // backward の同じ要素への演算順は `ce_backward_keeps_div_then_sub_then_scale_order` が検査する。
}

/// コメントを除いた `ce_decode_target` の関数本体（先頭の `{` から行頭 `}` まで）。
fn decode_body() -> String {
    let code = strip_comments(SRC);
    let head = "inline bool ce_decode_target(";
    let start = code.find(head).expect("ce_decode_target が見つかりません");
    let rest = &code[start..];
    let end = rest
        .find("\n}")
        .expect("ce_decode_target の終端がありません");
    rest[..end].to_string()
}

/// target の復号は bit 列だけで行い、uint 同士で比較する（非正規化数の flush・`(float)c` の丸め対策）。
/// 検査対象はコメントを除いた復号関数本体と、両カーネルでの復号結果の使用分岐（REQ-8 回帰検出）。
#[test]
fn ce_target_decode_uses_integer_bits_only() {
    let dec = decode_body();
    assert!(dec.contains("as_type<uint>(tf)"));
    assert!(dec.contains("v >= c"), "uint 同士の範囲比較");
    assert!(!dec.contains("floor("), "浮動小数の floor 比較は使わない");
    assert!(!dec.contains("(float)c"), "c を float へ丸めて比較しない");
    let code = strip_comments(SRC);
    assert!(!code.contains("floor("), "浮動小数の floor 比較は使わない");
    assert!(!code.contains("(float)c"), "c を float へ丸めて比較しない");
    // 両カーネルは復号結果が偽なら status を立てて NaN 埋めで抜ける（不正 target で範囲外参照しない）。
    for name in ["ce_row_loss_f32", "ce_backward_f32"] {
        let body = kernel_body(name);
        let call = body
            .find("if (!ce_decode_target(targets[s], c, t))")
            .unwrap_or_else(|| panic!("{name}: 復号結果による分岐がありません"));
        let branch_end = body[call..]
            .find("return;")
            .unwrap_or_else(|| panic!("{name}: 復号失敗分岐が return しません"));
        let branch = &body[call..call + branch_end];
        assert!(
            branch.contains("atomic_store_explicit(status, 1u, memory_order_relaxed);"),
            "{name}: 復号失敗で status を立てる"
        );
        // 復号結果 `t` の使用（forward: 添字 `(ulong)t]`、backward: 目標列の比較 `j == t`／`j != t`）は
        // 復号失敗分岐より後ろにだけ現れる。
        let uses = ["(ulong)t]", "j == t", "j != t"]
            .iter()
            .filter_map(|p| body.find(p))
            .min()
            .unwrap_or_else(|| panic!("{name}: t の使用がありません"));
        assert!(
            uses > call + branch_end,
            "{name}: 復号検査前に t を使っている"
        );
    }
}

/// 失敗通知: atomic は status への relaxed store だけ。fetch 系は使わない。
#[test]
fn ce_status_uses_only_relaxed_atomic_store() {
    const STORE: &str = "atomic_store_explicit(status, 1u, memory_order_relaxed);";
    let code = code();
    assert_eq!(
        code.matches(STORE).count(),
        2,
        "コメントを除いた全体で 2 か所"
    );
    for name in ["ce_row_loss_f32", "ce_backward_f32"] {
        assert_eq!(
            kernel_body(name).matches(STORE).count(),
            1,
            "{name}: 1 か所"
        );
    }
    for banned in ["atomic_fetch", "atomic_exchange", "atomic_compare"] {
        assert!(!code.contains(banned), "`{banned}` は使わない");
    }
}

/// 波括弧ブロックの分解結果。`top` は深さ 1 の文字列（入れ子のブロックは `{#k}` に置換）、`bodies[k]` は
/// k 番目の入れ子ブロックの中身（さらに入れ子を含む生の文字列）。
struct Block {
    top: String,
    bodies: Vec<String>,
}

/// `s[open]`（`{`）から始まる波括弧ブロックを分解する。対応する `}` が無ければ `None`。
fn split_block(s: &str, open: usize) -> Option<(Block, usize)> {
    let mut depth = 0usize;
    let (mut top, mut bodies) = (String::new(), Vec::new());
    let mut cur = String::new();
    for (i, ch) in s[open..].char_indices() {
        match ch {
            '{' => {
                depth += 1;
                if depth == 1 {
                    continue;
                }
                if depth == 2 {
                    cur.clear();
                } else {
                    cur.push(ch);
                }
            }
            '}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some((Block { top, bodies }, open + i));
                }
                if depth == 1 {
                    top.push_str(&format!("{{#{}}}", bodies.len()));
                    bodies.push(std::mem::take(&mut cur));
                } else {
                    cur.push(ch);
                }
            }
            _ => {
                if depth == 1 {
                    top.push(ch);
                } else {
                    cur.push(ch);
                }
            }
        }
    }
    None
}

/// 復号失敗分岐 `if (!ce_decode_target(` の波括弧ブロック（対応する閉じ括弧まで）を分解して返す。
fn decode_failure_block(body: &str) -> Option<Block> {
    let call = body.find("if (!ce_decode_target(")?;
    let open = call + body[call..].find('{')?;
    split_block(body, open).map(|(b, _)| b)
}

/// 検査するカーネルの種類。
#[derive(Clone, Copy)]
enum Kind {
    RowLoss,
    Backward,
}

const STATUS_STORE: &str = "atomic_store_explicit(status, 1u, memory_order_relaxed);";

/// 復号失敗ブロックの構造の違反（空なら合格）。コメントを除いたカーネル本体 `body` が対象。
/// - 失敗ブロックの直下（入れ子の `if` の中ではない）で、早期 `return;` より前に status を設定する
/// - `RowLoss`: 行損失 `row_loss[s] = ce_nan();` を失敗ブロックの直下で無条件に書き、`return;` より前
/// - `Backward`: 失敗ブロックの直下の列ループ `for (uint j = 0u; j < c; ++j)` の直下で
///   `dlogits[base + (ulong)j] = ce_nan();` を無条件に書き、そのループは `return;` より前
/// - NaN 書き込みと status の設定は失敗ブロックの外に現れない（意図しない上書き・移動を拒否）
fn failure_block_violations(kind: Kind, body: &str) -> Vec<String> {
    let mut v = Vec::new();
    let Some(block) = decode_failure_block(body) else {
        return vec!["復号失敗ブロックが見つからない".to_string()];
    };
    let top = &block.top;
    let ret = top.find("return;");
    let before_ret = |pos: Option<usize>| matches!((pos, ret), (Some(p), Some(r)) if p < r);
    if !before_ret(top.find(STATUS_STORE)) {
        v.push("status の設定が失敗ブロック直下の return より前にない".to_string());
    }
    let (write, loop_header) = match kind {
        Kind::RowLoss => ("row_loss[s] = ce_nan();", None),
        Kind::Backward => (
            "dlogits[base + (ulong)j] = ce_nan();",
            Some("for (uint j = 0u; j < c; ++j) {#"),
        ),
    };
    match loop_header {
        None => {
            if !before_ret(top.find(write)) {
                v.push("行損失の NaN 書き込みが失敗ブロック直下の return より前にない".to_string());
            }
        }
        Some(h) => {
            let k = top.find(h).and_then(|p| {
                let rest = &top[p + h.len()..];
                rest[..rest.find('}')?]
                    .parse::<usize>()
                    .ok()
                    .map(|k| (p, k))
            });
            match k {
                None => v.push("失敗ブロック直下に全列ループがない".to_string()),
                Some((p, k)) => {
                    if !before_ret(Some(p)) {
                        v.push("全列ループが return より後ろにある".to_string());
                    }
                    // ループ本体の直下（入れ子の `if` の中ではない）に無条件の書き込みがある。
                    let body_src = format!("{{{}}}", block.bodies[k]);
                    match split_block(&body_src, 0) {
                        Some((lb, _)) if lb.top.contains(write) => {}
                        _ => v.push("列ループ直下に無条件の NaN 書き込みがない".to_string()),
                    }
                }
            }
        }
    }
    // 失敗ブロックの外に NaN 書き込み・status 設定が無い（本体全体との件数差で数える）。
    let inside = |s: &str| {
        let mut n = top.matches(s).count();
        for b in &block.bodies {
            n += b.matches(s).count();
        }
        n
    };
    for pat in [write, STATUS_STORE] {
        if body.matches(pat).count() != inside(pat) {
            v.push(format!("`{pat}` が失敗ブロックの外にもある"));
        }
    }
    v
}

/// 不正 target の行は NaN で埋め、status を立てる（未書き込みを残さない）。構造は
/// [`failure_block_violations`]。`return` の後ろ・条件付き・失敗ブロックの外へ移した形を拒否する
/// （そうすると `ce_finalize_f32` が未初期化の作業バッファを読む）。
#[test]
fn ce_failure_blocks_write_nan_and_status_unconditionally_before_return() {
    for (name, kind) in [
        ("ce_row_loss_f32", Kind::RowLoss),
        ("ce_backward_f32", Kind::Backward),
    ] {
        let v = failure_block_violations(kind, &kernel_body(name));
        assert!(v.is_empty(), "{name}: {v:?}");
    }
}

/// 検査自体の自己確認: 正しい形は通り、各違反（return の後ろ・別条件ブロックへ移動・失敗ブロック内の条件付き
/// 書き込み・分岐の外への重複・status の移動・全列ループの条件付き書き込み・書き込みなし・コメントアウト）を拒否する。
#[test]
fn failure_block_check_rejects_each_violation() {
    let row_ok = "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n row_loss[s] = ce_nan();\n return;\n}\n";
    assert!(failure_block_violations(Kind::RowLoss, row_ok).is_empty());
    let row_bad = [
        // return の後ろ
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n return;\n row_loss[s] = ce_nan();\n}\n",
        // 別条件のブロックへ移動
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n return;\n}\nif (other) {\n row_loss[s] = ce_nan();\n}\n",
        // 失敗ブロック内の条件付き書き込み
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n if (s > 0u) {\n row_loss[s] = ce_nan();\n }\n return;\n}\n",
        // 分岐の外にも同じ書き込み
        "row_loss[s] = ce_nan();\nif (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n row_loss[s] = ce_nan();\n return;\n}\n",
        // status が return の後ろ・条件付き・無い
        "if (!ce_decode_target(t, c, v)) {\n row_loss[s] = ce_nan();\n return;\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n}\n",
        "if (!ce_decode_target(t, c, v)) {\n if (s > 0u) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n }\n row_loss[s] = ce_nan();\n return;\n}\n",
        "if (!ce_decode_target(t, c, v)) {\n row_loss[s] = ce_nan();\n return;\n}\n",
        // status を失敗ブロックの外へ移動
        "atomic_store_explicit(status, 1u, memory_order_relaxed);\nif (!ce_decode_target(t, c, v)) {\n row_loss[s] = ce_nan();\n return;\n}\n",
        // 書き込みなし
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n return;\n}\n",
    ];
    for bad in row_bad {
        assert!(
            !failure_block_violations(Kind::RowLoss, bad).is_empty(),
            "{bad}"
        );
    }
    let commented = strip_comments(
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n // row_loss[s] = ce_nan();\n return;\n}\n",
    );
    assert!(!failure_block_violations(Kind::RowLoss, &commented).is_empty());

    let back_ok = "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n for (uint j = 0u; j < c; ++j) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n return;\n}\n";
    assert!(failure_block_violations(Kind::Backward, back_ok).is_empty());
    let back_bad = [
        // 条件付き書き込み（一部の要素だけ）
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n for (uint j = 0u; j < c; ++j) {\n if (j > 0u) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n }\n return;\n}\n",
        // 列ループの上限が足りない
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n for (uint j = 0u; j < c - 1u; ++j) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n return;\n}\n",
        // ループが return の後ろ
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n return;\n for (uint j = 0u; j < c; ++j) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n}\n",
        // ループが別の分岐へ移動
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n return;\n}\nif (other) {\n for (uint j = 0u; j < c; ++j) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n}\n",
        // ループ無し（1 要素だけ）
        "if (!ce_decode_target(t, c, v)) {\n atomic_store_explicit(status, 1u, memory_order_relaxed);\n dlogits[base] = ce_nan();\n return;\n}\n",
        // status を失敗ブロックの外へ
        "atomic_store_explicit(status, 1u, memory_order_relaxed);\nif (!ce_decode_target(t, c, v)) {\n for (uint j = 0u; j < c; ++j) {\n dlogits[base + (ulong)j] = ce_nan();\n }\n return;\n}\n",
    ];
    for bad in back_bad {
        assert!(
            !failure_block_violations(Kind::Backward, bad).is_empty(),
            "{bad}"
        );
    }
}

/// backward の同じ `dlogits` 要素への演算順（通常経路）: `/= sum` → 目標列の `-= 1.0f`（`if (j == t)` の中）
/// → `*= scale`。字句の出現順を同じ `dlogits[base + (ulong)j]` への文として検査する。違反の一覧を返す。
fn backward_order_violations(body: &str) -> Vec<String> {
    const EL: &str = "dlogits[base + (ulong)j]";
    let div = format!("{EL} /= sum;");
    let sub = format!("{EL} -= 1.0f;");
    let mul = format!("{EL} *= scale;");
    let mut v = Vec::new();
    for (pat, what) in [(&div, "除算"), (&sub, "減算"), (&mul, "乗算")] {
        if body.matches(pat.as_str()).count() != 1 {
            v.push(format!("{what} `{pat}` がちょうど 1 か所でない"));
        }
    }
    let (Some(d), Some(s), Some(m)) = (
        body.find(div.as_str()),
        body.find(sub.as_str()),
        body.find(mul.as_str()),
    ) else {
        return v;
    };
    if !(d < s && s < m) {
        v.push("演算順が 除算 → 減算 → 乗算 でない".to_string());
    }
    // 減算は目標列だけ（`if (j == t) {` の直下）で、その if の外へ出ていない。
    let guard_ok = body[..s]
        .trim_end()
        .strip_suffix('{')
        .is_some_and(|h| h.trim_end().ends_with("if (j == t)"));
    if !guard_ok {
        v.push("減算が `if (j == t)` の直下にない".to_string());
    }
    v
}

/// CE backward の演算順（CPU 参照: `e / sum` → 目標列 `- 1` → `* scale`）。乗算が減算より先に移ると目標列の
/// 勾配が変わるため、字句の出現順と減算のガードを検査する。
#[test]
fn ce_backward_keeps_div_then_sub_then_scale_order() {
    let v = backward_order_violations(&kernel_body("ce_backward_f32"));
    assert!(v.is_empty(), "{v:?}");
}

/// 検査自体の自己確認: 乗算が減算より先・除算が最後・減算がガード外・文の欠落/重複を拒否する。
#[test]
fn backward_order_check_rejects_reordered_statements() {
    let ok = "dlogits[base + (ulong)j] /= sum;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\ndlogits[base + (ulong)j] *= scale;\n";
    assert!(backward_order_violations(ok).is_empty());
    for bad in [
        "dlogits[base + (ulong)j] /= sum;\ndlogits[base + (ulong)j] *= scale;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\n",
        "dlogits[base + (ulong)j] *= scale;\ndlogits[base + (ulong)j] /= sum;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\n",
        "dlogits[base + (ulong)j] /= sum;\ndlogits[base + (ulong)j] -= 1.0f;\ndlogits[base + (ulong)j] *= scale;\n",
        "dlogits[base + (ulong)j] /= sum;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\n",
        "dlogits[base + (ulong)j] /= sum;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\ndlogits[base + (ulong)j] *= scale;\ndlogits[base + (ulong)j] *= scale;\n",
        "dlogits[base + (ulong)j] /= sum;\nif (j == t) {\n dlogits[base + (ulong)j] -= 1.0f;\n}\ndlogits[base + (ulong)(j + 1u)] *= scale;\n",
    ] {
        assert!(!backward_order_violations(bad).is_empty(), "{bad}");
    }
}

/// 検査自体の自己確認: コメントアウトされた必須文は `kernel_body` に現れない。
#[test]
fn commented_out_statements_are_not_seen_in_kernel_bodies() {
    let masked = "kernel void k(\n    // row_loss[s] = ce_nan();\n    return;\n";
    let code = strip_comments(masked);
    assert!(!code.contains("row_loss[s] = ce_nan();"));
    assert!(code.contains("return;"));
}

/// 非有限 `scale` は host 入口が拒否する契約（所有者承認 2026-11-24）のため、カーネルは非有限 `scale` 用の
/// 再現分岐（`isfinite`・二段丸めの `rint`）を持たない。有限 `scale` の退避経路の定数は
/// `cross_entropy_model.rs` の数式モデル（`SHIFT_LN2_64`・`POW2_M64`）と同じ値であること。
#[test]
fn ce_backward_has_no_non_finite_scale_branches_and_keeps_escape_constants() {
    let body = kernel_body("ce_backward_f32");
    for banned in ["isfinite(", "isnan(", "isinf(", "rint(", "pow2_p85"] {
        assert!(
            !body.contains(banned),
            "ce_backward_f32 に `{banned}` が残っている（非有限 scale の再現分岐は削除済みの契約）"
        );
    }
    assert!(body.contains("float shift_ln2_64 = 44.361419555836500f;"));
    assert!(body.contains("as_type<float>(0x1F800000u)"));
    assert!(body.contains("(q * scale) * pow2_m64"));
    assert!(body.contains("xj < -80.0f"));
    assert!(body.contains("sum * 1.0e-30f"));
}
