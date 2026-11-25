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
    let back = kernel_body("ce_backward_f32");
    assert!(
        back.contains("/= sum;") && back.contains("-= 1.0f;") && back.contains("*= scale;"),
        "backward: 各要素 `/= sum` → `[t] -= 1` → `*= scale`"
    );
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

/// 復号失敗分岐 `if (!ce_decode_target(` の波括弧ブロック（開き括弧から対応する閉じ括弧まで）と、
/// ブロックの外側（前後）のソースを返す。`(ブロック本体, 外側)`。
fn decode_failure_block(body: &str) -> Option<(String, String)> {
    let call = body.find("if (!ce_decode_target(")?;
    let open = call + body[call..].find('{')?;
    let mut depth = 0usize;
    let mut close = None;
    for (i, ch) in body[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let block = body[open..=close].to_string();
    let outside = format!("{}{}", &body[..open], &body[close + 1..]);
    Some((block, outside))
}

/// NaN 書き込みが復号失敗ブロックの中で `return;` より前にあり、ブロックの外には無いことを返す。
fn nan_write_is_inside_failure_block_before_return(body: &str, write: &str) -> bool {
    let Some((block, outside)) = decode_failure_block(body) else {
        return false;
    };
    match (block.find(write), block.find("return;")) {
        (Some(w), Some(r)) => w < r && !outside.contains(write),
        _ => false,
    }
}

/// 不正 target の行は NaN で埋める（未書き込みを残さない）。NaN 書き込みはコメントを除いた各カーネル本体の
/// 復号失敗ブロック（対応する閉じ括弧まで）の中で、その `return` より**前**になければならない
/// （`return` の後ろや別条件のブロックへ移すと `ce_finalize_f32` が未初期化の作業バッファを読む）。
#[test]
fn ce_invalid_rows_are_filled_with_nan_before_the_failure_return() {
    for (name, write) in [
        ("ce_row_loss_f32", "row_loss[s] = ce_nan();"),
        ("ce_backward_f32", "dlogits[base + (ulong)j] = ce_nan();"),
    ] {
        assert!(
            nan_write_is_inside_failure_block_before_return(&kernel_body(name), write),
            "{name}: NaN 書き込み `{write}` が復号失敗ブロック内の return より前にない"
        );
    }
}

/// 検査自体の自己確認: 正しい形は通り、書き込みが return の後ろ・分岐の外・別条件のブロックにある形、
/// コメントアウトされた書き込みは拒否する。
#[test]
fn nan_write_check_rejects_writes_outside_the_failure_block() {
    let w = "row_loss[s] = ce_nan();";
    let ok = "if (!ce_decode_target(t, c, v)) {\n atomic_store();\n row_loss[s] = ce_nan();\n return;\n}\n";
    assert!(nan_write_is_inside_failure_block_before_return(ok, w));
    let after_return = "if (!ce_decode_target(t, c, v)) {\n return;\n row_loss[s] = ce_nan();\n}\n";
    let moved_to_other_block = "if (!ce_decode_target(t, c, v)) {\n atomic_store();\n}\nif (other) {\n row_loss[s] = ce_nan();\n return;\n}\n";
    let also_outside = "row_loss[s] = ce_nan();\nif (!ce_decode_target(t, c, v)) {\n row_loss[s] = ce_nan();\n return;\n}\n";
    let no_write = "if (!ce_decode_target(t, c, v)) {\n return;\n}\n";
    for bad in [after_return, moved_to_other_block, also_outside, no_write] {
        assert!(
            !nan_write_is_inside_failure_block_before_return(bad, w),
            "{bad}"
        );
    }
    let commented = strip_comments(
        "if (!ce_decode_target(t, c, v)) {\n // row_loss[s] = ce_nan();\n return;\n}\n",
    );
    assert!(!nan_write_is_inside_failure_block_before_return(
        &commented, w
    ));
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
