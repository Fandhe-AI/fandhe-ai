//! アーキテクチャ境界の固定テスト（TASK-12.1d・#164）。
//!
//! `docs/fusion-graph-design.md` §3.4「`autodiff` は具体クレートへの依存
//! を一切持たない」・`.claude/rules/coding-rust.md`「本番経路で
//! `unwrap()`/`expect()` を使わない」を、grep ベースで機械的に固定する
//! 回帰ガード。
//!
//! **A03 インジェクション対策の一環**でもある: `crates/autodiff/` 配下
//! （`Cargo.toml`・`src/`）以外は走査しない固定パスのみを対象とし、
//! 外部入力を受け取らない（`.claude/rules/security.md`）。

use std::path::Path;

fn autodiff_crate_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn read_to_string_or_panic(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("test fixture: {} が読めない: {e}", path.display()))
}

/// `crates/autodiff/Cargo.toml` が具体バックエンドクレート
/// （`backend-cpu`／`backend-cuda`／`backend-metal`）へ依存していないこと
/// を固定する（`docs/fusion-graph-design.md` §3.4「`autodiff` は
/// `backend-cpu`／`backend-cuda`／`backend-metal` のいずれにも依存しない
/// （`tensor-core` への既存依存のみを保つ）」）。
///
/// `[dev-dependencies]` も対象に含める: 境界検査テスト（本ファイル）自体
/// と矛盾しないよう、`autodiff` の src 内 `#[cfg(test)]` フィクスチャ
/// （`test_support.rs`）・統合テストのフィクスチャ（`tests/common/`）は
/// いずれも `eval.rs`／`tensor-core` の `pub` API のみで naive 実装を
/// 独立に持つ設計とし、`backend-cpu` を dev-dependency に追加していない
/// （実装計画の設計判断。`crates/onnx-interop`・`crates/guardrail`・
/// `crates/self-repair` の fixture とは異なる）。
#[test]
fn autodiff_cargo_toml_does_not_depend_on_concrete_backends() {
    let cargo_toml = autodiff_crate_root().join("Cargo.toml");
    let content = read_to_string_or_panic(&cargo_toml);
    for forbidden in ["backend-cpu", "backend-cuda", "backend-metal"] {
        assert!(
            !content.contains(forbidden),
            "crates/autodiff/Cargo.toml が具体バックエンドクレート {forbidden} に依存している\
             （docs/fusion-graph-design.md §3.4 の不変条件違反）"
        );
    }
}

/// `crates/autodiff/src/` 配下の `.rs` ファイルが `backend_cpu`／
/// `backend_cuda`／`backend_metal`（クレート名。Rust 識別子は `-` を `_`
/// に正規化する）を参照していないことを固定する。
#[test]
fn autodiff_src_does_not_reference_concrete_backend_crates() {
    let src_dir = autodiff_crate_root().join("src");
    let mut offending = Vec::new();
    visit_rs_files(&src_dir, &mut |path, content| {
        for forbidden in ["backend_cpu", "backend_cuda", "backend_metal"] {
            if content.contains(forbidden) {
                offending.push(format!("{}: {forbidden}", path.display()));
            }
        }
    });
    assert!(
        offending.is_empty(),
        "crates/autodiff/src/ が具体バックエンドクレートを直接参照している: {offending:?}"
    );
}

/// `crates/autodiff/src/eval.rs` に `panic!`／`unwrap()`／`expect()`／
/// `unreachable!()` が存在しないことを固定する
/// （`docs/fusion-graph-design.md` §2.5「eval.rs 非 panic 化の設計方針」・
/// §3.5.3 (iii)「`materialize_non_fallible` が `eval.rs` を最終手段として
/// 使う経路が構造的に失敗しないための前提」）。
///
/// `#[cfg(test)]` が付与された項目（関数単位の `#[cfg(test)] fn ...`・末尾
/// `mod tests { ... }` のいずれも）はテストコード自身とみなし対象外とする。
/// 対象は「本番経路（`#[cfg(test)]` が付与されていない項目）」のみ。
///
/// 最初の `#[cfg(test)]` より前だけを走査する単純な prefix 切り出しでは、個別
/// 関数へ `#[cfg(test)]` を付与しつつその後ろに本番コードが続く構成で、後続の
/// 本番コードを丸ごと取りこぼす。そのため `#[cfg(test)]` 属性行を検出するたびに、
/// 直後の項目（次に現れる `{` から対応する `}` までの波括弧ブロック）だけを
/// 中括弧の深さで追跡して除外し、それ以外の行はすべて本番経路として扱う
/// （`mod tests { ... }` と個別 `#[cfg(test)] fn` の両方をこの単一ロジックで扱える）。
#[test]
fn eval_rs_has_no_panic_macros_outside_test_module() {
    let eval_rs = autodiff_crate_root().join("src/eval.rs");
    let content = read_to_string_or_panic(&eval_rs);
    let production_code = strip_cfg_test_items(&content);

    for forbidden in ["panic!(", "unwrap()", "expect(", "unreachable!("] {
        assert!(
            !production_code.contains(forbidden),
            "eval.rs の本番経路（#[cfg(test)] が付与されていない項目）に {forbidden} が含まれている\
             （eval.rs 非 panic 化の契約違反。docs/fusion-graph-design.md §2.5）"
        );
    }
}

/// `content` から `#[cfg(test)]` が付与された項目（関数・`mod` 等の
/// 波括弧ブロック）を丸ごと除去し、残りを「本番経路」の行のみを結合した
/// 文字列として返す（コメント行 `//`／`///`／`//!` も除外する。規約を
/// 説明する散文が `unwrap()` 等の語を含みうるため誤検知防止）。
///
/// `eval_rs_has_no_panic_macros_outside_test_module`（上記）専用の
/// テストユーティリティ。中括弧の深さのみで項目境界を追跡する単純な
/// 実装のため、文字列リテラル中の `{`/`}` は非対応（`eval.rs` に該当
/// パターンが無いことを前提とする）。
fn strip_cfg_test_items(content: &str) -> String {
    let mut out = String::new();
    let mut lines = content.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if trimmed.starts_with("#[cfg(test)]") {
            // この属性が付与された項目（次の `{` から対応する `}` まで）
            // を丸ごと読み飛ばす。属性直後に別の属性（`#[derive(...)]`
            // 等）が続く場合もあるため、`{` が現れるまで行を読み進める。
            let mut depth = 0usize;
            let mut entered = false;
            for skip_line in lines.by_ref() {
                for ch in skip_line.chars() {
                    match ch {
                        '{' => {
                            depth += 1;
                            entered = true;
                        }
                        '}' => depth = depth.saturating_sub(1),
                        _ => {}
                    }
                }
                if entered && depth == 0 {
                    break;
                }
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// `content` から行コメント（`//`）とブロックコメント（`/* ... */`。ネスト対応）を
/// 空白へ置換して取り除いた文字列を返す。コメント除去前に `extract_trait_body`／
/// `extract_supertrait_bound_tokens` が `content.find("pub trait CustomFunction")` で
/// 最初の一致を採用すると、実定義より前にブロックコメントで置かれた偽の
/// `pub trait CustomFunction { ... }` を境界検査の対象として抜き出してしまう。
/// 文字列リテラル中の `//`／`/*` は非対応（`custom.rs` に該当パターンが無い
/// ことを前提とする簡易実装方針）。
///
/// **ブロックコメントは前後に半角スペース 1 個を挿入してから除去する**:
/// 単に読み飛ばすと `use crate::BackendOps/**/as Send;` のような隣接トークンが
/// `BackendOpsas` へ連結し、後段のトークナイザが 1 個の識別子と誤認して `as`
/// エイリアス検出・`use`／`type` キーワード判定（`strip_keyword_prefix`）を
/// すり抜ける。行コメントは常に行末（`\n` の直前）で終わるため、`\n` を保持した
/// まま読み飛ばせばトークン連結は起きない。
///
/// **本関数を単独で境界検査の前処理として使わない**: 文字列リテラルの中身を
/// 関知しない単純な文字走査のため、`impl Var { fn s() -> &'static str { "//" } pub
/// fn custom(&self) {} }` の `"//"` を実コメントの開始と誤認して**行末までを丸ごと**
/// 読み飛ばし、`} pub fn custom(&self) {}` を失う。文字列内容を別途空白化する
/// 後処理を挟んでも手遅れである。コメント検出とリテラル境界検出を単一パスで行う
/// [`normalize_source`] が現行の唯一の本番経路であり、本関数はこのバイパスを
/// 実演する回帰テスト（`var_impl_block_bodies_detects_declaration_in_other_module_file`
/// の対照実験・`architecture_boundary_bypass_scenarios_are_detected` の文字列内
/// `//`／文字列内偽トレイト定義シナリオ）専用のユーティリティとして残す。
fn strip_comments(content: &str) -> String {
    let chars: Vec<char> = content.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let c = chars[i];
        if c == '/' && i + 1 < len && chars[i + 1] == '/' {
            while i < len && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < len && chars[i + 1] == '*' {
            out.push(' ');
            let mut depth = 1i32;
            i += 2;
            while i < len && depth > 0 {
                if i + 1 < len && chars[i] == '/' && chars[i + 1] == '*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < len && chars[i] == '*' && chars[i + 1] == '/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if chars[i] == '\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// 単一パスの字句正規化: コメント（行・ブロック。ネスト対応）と、文字列・raw
/// 文字列・バイト文字列・char・ライフタイムを判別したうえでリテラルの中身のみを
/// 空白（改行は `\n` のまま保持）へ置換した文字列を返す。
///
/// **本ファイルの全ての境界検査（否定ガード・`extract_trait_body`／
/// `extract_supertrait_bound_tokens`・canonical import 検査・alias 検査等）は
/// 本関数の出力のみを走査対象とする。** `strip_comments` → `strip_string_literal_
/// contents` の 2 パス方式は、1 パス目で文字列リテラル中の `//` を実コメントの
/// 開始と誤認して行末までを削るため、2 パス目を挟んでも手遅れになる
/// （`strip_comments` の doc 参照）。また、コメント除去より前に
/// `content.find("pub trait CustomFunction")` 等の部分文字列一致を行うと、文字列
/// リテラルに埋め込まれた偽の定義テキストを実定義より先に抜き出す。本関数は
/// 文字列内容を空白化し、コメント検出とリテラル境界検出を単一の走査で行うことで
/// 両方のバイパスを構造的に塞ぐ。
///
/// 対応するリテラル形式:
/// - 行コメント（`//` から行末まで）・ブロックコメント（`/* ... */`。ネスト対応）
/// - 通常文字列（`"..."`。エスケープシーケンス対応）。開始・終了のクォート
///   自体は保持する（`skip_fn_declaration_qualifiers` が `extern "C"` の
///   クォートをトークンとして検出するのと整合させるため）
/// - raw 文字列（`r"..."`／`r#"..."#`／`r##"..."##` 等）: `#` の個数に応じて開始・
///   終了区切りをバランスさせる。エスケープ処理は行わず、中身は単純に空白化する
/// - バイト文字列（`b"..."`）・raw バイト文字列（`br"..."`／`br#"..."#` 等）
/// - C 文字列（`c"..."`）・raw C 文字列（`cr"..."`／`cr#"..."#` 等）
///   （`b`／`r`／`c`／`br`／`cr` は、直前の文字が識別子構成文字でない独立した
///   リテラル接頭辞として現れる場合のみ対象。`for` の `r`・`abc"..."` の `c` の
///   ように識別子途中の文字は対象外。接頭辞を認識しないと、`cr#"..."#` が単一の
///   raw リテラルとして扱われず内部の `"` が偽の通常文字列を開いて後続ソースを
///   飲み込む）
/// - char（`'a'`／`'\n'`／`'\''`／`'\u{7b}'` 等）・バイト char（`b'a'` 等）
/// - ライフタイム（`'a`・`'static` 等。閉じクォートを伴わないため char と区別して
///   そのまま素通しする）
///
/// トークン境界と行構造（改行位置）を保つため、コメント除去は前後に半角スペース
/// 1 個を挿入する（`strip_comments` の方針を踏襲。隣接トークンの意図しない連結を
/// 防ぐ）。
fn normalize_source(content: &str) -> String {
    fn is_ident_continue(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    // `chars[start..]` から連続する `#` の個数を数え、その直後が `"`
    // であれば `Some(個数)` を返す（raw 文字列の開始判定用）。
    fn raw_hash_run(chars: &[char], start: usize) -> Option<usize> {
        let mut j = start;
        while chars.get(j) == Some(&'#') {
            j += 1;
        }
        if chars.get(j) == Some(&'"') {
            Some(j - start)
        } else {
            None
        }
    }

    let chars: Vec<char> = content.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let c = chars[i];
        let prev_is_ident = i > 0 && is_ident_continue(chars[i - 1]);

        // 行コメント。
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < len && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // ブロックコメント（ネスト対応）。
        if c == '/' && chars.get(i + 1) == Some(&'*') {
            out.push(' ');
            i += 2;
            let mut depth = 1i32;
            while i < len && depth > 0 {
                if chars.get(i) == Some(&'/') && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    i += 2;
                } else if chars.get(i) == Some(&'*') && chars.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    if chars[i] == '\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }

        // リテラル接頭辞（`b`／`r`／`br`／`c`／`cr`）は、直前が識別子
        // 構成文字でない（＝独立した新しいトークンの先頭である）場合
        // のみ判定する。`for`・`return` の `r` のように識別子の一部で
        // ある場合は対象外（`prev_is_ident` 判定に加え、`raw_hash_run`
        // が直後に `"` を伴わない通常の識別子継続文字を見た時点で
        // `None` を返すため、いずれの条件でも誤爆しない）。
        if !prev_is_ident {
            // raw バイト文字列（`br"..."`／`br#"..."#` 等）。
            if c == 'b'
                && chars.get(i + 1) == Some(&'r')
                && let Some(hashes) = raw_hash_run(&chars, i + 2)
            {
                i = emit_raw_literal(&chars, &mut out, i, 2 + hashes, hashes);
                continue;
            }
            // raw C 文字列（`cr"..."`／`cr#"..."#` 等）。`br` と同様の 2 文字
            // 接頭辞として、単純な `r` 判定より先に判定する必要がある。
            // 先に `r` 単独判定を行うと `c` の直後の `r` を見落として通常の
            // `c"..."` 判定へフォールスルーし、`cr#"..."#` の `#` 以降が
            // ソースへそのまま漏れる。
            if c == 'c'
                && chars.get(i + 1) == Some(&'r')
                && let Some(hashes) = raw_hash_run(&chars, i + 2)
            {
                i = emit_raw_literal(&chars, &mut out, i, 2 + hashes, hashes);
                continue;
            }
            // raw 文字列（`r"..."`／`r#"..."#` 等）。
            if c == 'r'
                && let Some(hashes) = raw_hash_run(&chars, i + 1)
            {
                i = emit_raw_literal(&chars, &mut out, i, 1 + hashes, hashes);
                continue;
            }
            // バイト文字列（`b"..."`）・バイト char（`b'...'`）: `b` は
            // そのまま出力し、直後の通常文字列／char 処理へフォール
            // スルーする（次のループ反復で下の `"`／`'` 分岐に入る）。
            if c == 'b' && matches!(chars.get(i + 1), Some('"') | Some('\'')) {
                out.push('b');
                i += 1;
                continue;
            }
            // C 文字列（`c"..."`）: `c` はそのまま出力し、直後の通常
            // 文字列処理へフォールスルーする（Rust に `c'...'` という
            // 単一文字 C 文字リテラル形式は存在しないため char 分岐は
            // 不要）。
            if c == 'c' && chars.get(i + 1) == Some(&'"') {
                out.push('c');
                i += 1;
                continue;
            }
        }

        // char リテラル（`'"'`／`'\\''`／`'\u{XXXX}'` 等）とライフタイム
        // （`'a` 等・閉じクォートを伴わない）の判別
        // （`strip_string_literal_contents` から継承した判定ロジック）。
        if c == '\'' {
            if chars.get(i + 1) == Some(&'\\') {
                // エスケープシーケンス。`\u{XXXX}` は可変長のため `}` を
                // 含め閉じクォートまで読み進める。中身はソーステキスト
                // 上に `{`／`}` という文字がそのまま現れうる
                // （`'\u{7b}'` 等）ため空白化し、[`var_impl_block_bodies`]
                // の中括弧深さ追跡を誤らせない。バックスラッシュ直後の
                // 1 文字（エスケープ本体の先頭）は、それが `'\''` の
                // `\'` のように閉じクォートと同じ文字であっても判定せず
                // 無条件に消費する。これをしないと `'\''` の 2 文字目の
                // `'` を閉じクォートと誤認識し、直後の実際の閉じ
                // クォートから再同期してしまう（`('\'','"')` の `"` を
                // 文字列リテラル開始と誤認識する不具合）。
                out.push('\'');
                let mut j = i + 1; // バックスラッシュの位置
                out.push(' ');
                j += 1;
                if j < len {
                    out.push(' '); // エスケープ本体の先頭 1 文字（無条件消費）
                    j += 1;
                }
                while j < len && chars[j] != '\'' {
                    out.push(' ');
                    j += 1;
                }
                if j < len {
                    out.push('\'');
                    j += 1;
                }
                i = j;
                continue;
            }
            if chars.get(i + 2) == Some(&'\'') {
                // 単純な 1 文字の char リテラル（`'"'`／`'{'`／`'}'` 等）。
                out.push('\'');
                out.push(' ');
                out.push('\'');
                i += 3;
                continue;
            }
            // 閉じクォートが直後に無い ⇒ ライフタイム（`'a`／`'static`
            // 等）。そのまま素通しする。
            out.push(c);
            i += 1;
            continue;
        }

        // 通常の文字列リテラル。`//`／`/*` を含む中身も、この分岐に
        // 入った時点で閉じクォートまで一気に消費するため、上のコメント
        // 判定へ渡ることはない（2 パス方式の構造的欠陥を単一パス化で
        // 塞ぐ本関数の核心）。
        if c == '"' {
            out.push('"');
            i += 1;
            while i < len {
                let cur = chars[i];
                if cur == '\\' && i + 1 < len {
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                    continue;
                }
                if cur == '"' {
                    out.push('"');
                    i += 1;
                    break;
                }
                out.push(if cur == '\n' { '\n' } else { ' ' });
                i += 1;
            }
            continue;
        }

        out.push(c);
        i += 1;
    }

    out
}

/// [`normalize_source`] の raw 文字列（`r"..."`／`r#"..."#`／
/// `br"..."`／`br#"..."#` 等）処理を切り出したヘルパー。`start` は
/// 接頭辞の先頭（`b`／`r` のいずれか）の位置、`prefix_len` は `b`／
/// `r`／`#`（`hashes` 個）を含む開始区切り全体の長さ（開始 `"` 手前
/// まで）、`hashes` は開始区切りに含まれる `#` の個数（終端 `"` の
/// 直後に同数の `#` が続く箇所を終端とみなす。仕様どおり raw 文字列は
/// エスケープ処理を行わない）。開始・終了の区切り文字列（`b`／`r`／
/// `#`／`"`）はそのまま出力へコピーし、内容のみを空白（改行は `\n` の
/// まま保持）へ置換する。戻り値は処理後の走査位置（呼び出し元の `i`
/// に代入する）。
fn emit_raw_literal(
    chars: &[char],
    out: &mut String,
    start: usize,
    prefix_len: usize,
    hashes: usize,
) -> usize {
    let len = chars.len();
    let quote_pos = start + prefix_len;
    for &ch in &chars[start..=quote_pos] {
        out.push(ch);
    }
    let mut i = quote_pos + 1;
    while i < len {
        if chars[i] == '"' && chars[i + 1..].iter().take(hashes).all(|&c| c == '#') {
            out.push('"');
            for _ in 0..hashes {
                out.push('#');
            }
            return i + 1 + hashes;
        }
        out.push(if chars[i] == '\n' { '\n' } else { ' ' });
        i += 1;
    }
    i
}

/// `statement` 先頭の属性列（`strip_leading_attributes` と同じ `[`／`]` の深さ
/// 追跡）を走査し、いずれかの属性の**先頭識別子（属性パス名）**が `cfg`／
/// `cfg_attr` と一致するかを判定する。
///
/// ステートメント全体をトークン化して `cfg`・`(`・`test`・`)` の並びが**任意の
/// 位置**に現れるかで判定すると、次の 2 通りの迂回を許す:
///
/// 1. `#[cfg(any())]`（常に無効な条件）が付いた canonical import は `cfg(test)` の
///    並びを含まないため「条件付き属性なし」と判定され、素通りする。
/// 2. `#[cfg_attr(any(), cfg(test))]` のように属性の**引数内**に `cfg(test)` が
///    現れるだけの `cfg_attr` 属性まで「`#[cfg(test)]` 付き」と誤判定し、当該
///    import 文を検証対象から外してパス不一致の検証を迂回できる。
///
/// 本関数は属性ごとに `[` 直後の先頭識別子のみ（`cfg(...)` の `cfg`、
/// `cfg_attr(...)` の `cfg_attr`）を見るため、どちらの迂回も塞ぐ。判定は
/// 「`cfg`／`cfg_attr` が付いているか否か」のみで、`cfg(test)` のような特定条件
/// への一致は問わない（条件付き Tensor import はテスト専用スコープに限らずすべて
/// 拒否する設計。`find_canonical_tensor_import` の doc 参照）。
fn statement_has_conditional_attribute(statement: &str) -> bool {
    let mut rest = statement.trim_start();
    while let Some(after_hash) = rest.strip_prefix('#') {
        let after_hash = after_hash.trim_start();
        let Some(after_bracket) = after_hash.strip_prefix('[') else {
            break;
        };
        let mut depth = 1i32;
        let mut end = None;
        for (idx, ch) in after_bracket.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            // `strip_leading_attributes` と同じ fail-closed 方針:
            // 対応する `]` が無い不正な属性は読み飛ばさず走査を打ち切る。
            break;
        };
        let attr_body = &after_bracket[..end];
        let attr_name = extract_identifier_tokens(attr_body).into_iter().next();
        if matches!(attr_name.as_deref(), Some("cfg") | Some("cfg_attr")) {
            return true;
        }
        rest = after_bracket[end + 1..].trim_start();
    }
    false
}

/// ステートメント（またはその可視性修飾除去後の残り）の先頭が識別子
/// トークンとして `keyword`（`"use"`／`"type"`）と一致するかを判定し、一致すれば
/// キーワード以降の残り文字列（前後の空白は trim 済み）を返す。
/// `starts_with("use ")`／`starts_with("type ")` は半角スペース 1 個固定のため、
/// `use\ncrate::...`／`type\nTensor = ...` のように改行を挟んだ有効な Rust 記法を
/// 見逃す。本関数は `trim_start()` で任意の空白（改行・タブ含む）を読み飛ばして
/// から `keyword` の文字列一致を取り、直後が識別子構成文字（英数字／`_`）でない
/// こと（`used`／`typeof` 等の無関係な識別子ではないこと）を確認して残りを返す。
fn strip_keyword_prefix<'a>(statement: &'a str, keyword: &str) -> Option<&'a str> {
    let trimmed = statement.trim_start();
    let rest = trimmed.strip_prefix(keyword)?;
    if rest
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }
    Some(rest.trim_start())
}

fn visit_rs_files(dir: &Path, f: &mut impl FnMut(&Path, &str)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            visit_rs_files(&path, f);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let content = read_to_string_or_panic(&path);
            f(&path, &content);
        }
    }
}

/// `crates/autodiff/src/custom.rs` の `pub trait CustomFunction: <supertrait 境界>
/// { ... }` を、トレイト宣言（`pub trait` から続く supertrait 境界のヘッダー部分を
/// 含む）から閉じ括弧までまるごと部分文字列として抜き出す。
/// **ヘッダー（`pub trait Name: Send + Sync + 'static` の supertrait 境界部分）を
/// 検査対象から取りこぼさない**: 開始 `{` 以降のみを返すと、`Send + Sync +
/// 'static` 境界の削除も `BackendOps` 等の混入も検出できない。トレイト本体の開始
/// `{` から対応する `}` までは中括弧の深さで追跡する（`strip_cfg_test_items` と
/// 同じ単純な深さ追跡方式。トレイト本体は文字列リテラル中に `{`/`}` を含まない
/// ため対応不要）。トレイト定義が見つからない場合は空文字列を返す（呼び出し側の
/// アサーションで検出不能を明示的に fail させるため、黙って全文を返さない）。
///
/// **`content` は呼び出し側で `strip_comments` 済みであることを前提とする**:
/// コメント除去前の生テキストに対して `content.find(&needle)` で最初の一致を採用
/// すると、実定義より前にブロックコメントで置かれた偽の `pub trait CustomFunction
/// { ... }` を抜き出し、境界検査（denylist・allowlist・supertrait 境界）を
/// 素通りできてしまう。
fn extract_trait_body(content: &str, trait_name: &str) -> String {
    let needle = format!("pub trait {trait_name}");
    let Some(start) = content.find(&needle) else {
        return String::new();
    };
    let after_needle = &content[start..];
    let Some(brace_offset) = after_needle.find('{') else {
        return String::new();
    };
    let body_start = start + brace_offset;
    let mut depth = 0i32;
    let mut end = None;
    for (i, ch) in content[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(body_start + i + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    match end {
        // `start`（`pub trait Name` の先頭）から返すことで、開始 `{` の
        // 手前にある supertrait 境界（`: Send + Sync + 'static` 等の
        // ヘッダー）を検査対象に含める。
        Some(end) => content[start..end].to_string(),
        None => String::new(),
    }
}

/// `crates/autodiff/src/custom.rs` の `pub trait CustomFunction: <supertrait
/// 境界> { ... }` の **supertrait 境界リストのみ**（トレイト名〈ジェネリクス
/// `<...>` があればそれも読み飛ばした後〉直後の `:` から、`where` 節／本体開始 `{`
/// の手前までの区間を `+` 区切りで分割したトークン列）を抜き出す。ヘッダー全体
/// に対する単純なトークン存在判定では、`pub trait CustomFunction<Send, Sync, T>
/// where T: 'static` のように `Send`／`Sync` がジェネリクス仮引数名・`'static` が
/// where 節側の境界として現れる「偽装」ケースで、supertrait 自体を削除した検査を
/// 素通りできてしまう。ジェネリクス区間・where 節を構造的に除外し、実際の
/// supertrait 境界リストの区間だけを供出源とする。
///
/// - トレイト名の直後に `<...>`（ジェネリクス仮引数リスト）が続く場合は
///   `<`/`>` の深さ追跡でバランスよく読み飛ばす
/// - 続く最初の非空白文字が `:` でなければ supertrait 境界が存在しない
///   （空の `Vec` を返す。呼び出し側で「必須境界が見つからない」として
///   fail させるため、黙って全文を対象にしない）
/// - `:` の後は `where`（キーワード）・開始 `{` のうち先に現れる方の
///   手前までを境界リスト区間とし、`+` で分割してトリムしたトークン列
///   を返す
///
/// **`content` は呼び出し側で `strip_comments` 済みであることを前提とする**
/// （`extract_trait_body` と同じ理由。コメント除去前の生テキストではブロック
/// コメント中の偽ヘッダーを最初の一致として抜き出してしまう）。
fn extract_supertrait_bound_tokens(content: &str, trait_name: &str) -> Vec<String> {
    let needle = format!("pub trait {trait_name}");
    let Some(start) = content.find(&needle) else {
        return Vec::new();
    };
    let mut cursor = start + needle.len();
    let after_needle = &content[cursor..];
    let leading_ws = after_needle.len() - after_needle.trim_start().len();
    if after_needle.trim_start().starts_with('<') {
        let generics_start = cursor + leading_ws;
        let mut depth = 0i32;
        for (i, ch) in content[generics_start..].char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        cursor = generics_start + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let rest_trimmed = content[cursor..].trim_start();
    let Some(after_colon) = rest_trimmed.strip_prefix(':') else {
        return Vec::new();
    };
    let where_pos = after_colon.find("where");
    let brace_pos = after_colon.find('{');
    let end = match (where_pos, brace_pos) {
        (Some(w), Some(b)) => w.min(b),
        (Some(w), None) => w,
        (None, Some(b)) => b,
        (None, None) => after_colon.len(),
    };
    after_colon[..end]
        .split('+')
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
        .collect()
}

/// `text` 中の識別子トークン（`[A-Za-z_][A-Za-z0-9_]*`。ライフタイムは先頭の `'` を
/// 含めて 1 トークンとして扱う。例: `'static`）を出現順に列挙する
/// （`custom_function_trait_signatures_are_host_tensor_only` 専用の allowlist
/// 判定ユーティリティ）。denylist（固定識別子の文字列検索）だけでは `use ... as
/// Ops` のような別名を素通りするため、シグネチャに現れる識別子を allowlist と
/// 突き合わせる fail-closed 方式を追加する。
fn extract_identifier_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' || c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            if c == '\'' {
                i += 1;
            }
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let token: String = chars[start..i].iter().collect();
            if token != "'" {
                tokens.push(token);
            }
        } else {
            i += 1;
        }
    }
    tokens
}

/// `content` 中の `needle` が識別子境界で一致しているか判定する
/// （`needle` の前後が英数字／`_` でなければ独立した識別子とみなす）。
/// 部分一致（例: `Device` に対する `DeviceAllocator`）を誤検出しない
/// ための最小限のトークン境界チェック。
fn contains_identifier(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let before_ok =
            idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_';
        let after_idx = idx + needle_bytes.len();
        let after_ok = after_idx >= bytes.len()
            || !bytes[after_idx].is_ascii_alphanumeric() && bytes[after_idx] != b'_';
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// `content` を波括弧の深さ 0 の `;` 区切りでステートメント単位に分割し、各断片
/// （前後の空白を除去）を返す（`custom_function_trait_signatures_are_host_tensor_only`
/// 専用）。
///
/// `use crate::{A, B as C};` のように波括弧を含む文は、内側の `{`/`}` で深さが
/// 上下する間は `;` があっても分割せず、深さが 0 に戻った後の `;`（または
/// 波括弧そのものの閉じ）で初めて 1 断片として確定する。複数行にまたがる `use`
/// 文もひと続きの文字列として保持され、行単位の `starts_with` では検出できない
/// 複数行エイリアス import を後続の判定で捕捉できる。
///
/// 単純な深さ追跡のみのため文字列リテラル中の `{`/`}`/`;` には非対応
/// （`custom.rs` に該当パターンが無いことを前提とする。`strip_cfg_test_items` と
/// 同じ簡易実装方針）。
fn split_top_level_statements(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for ch in content.chars() {
        match ch {
            '{' => {
                depth += 1;
                current.push(ch);
            }
            '}' => {
                depth -= 1;
                current.push(ch);
                if depth <= 0 {
                    let trimmed = current.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_string());
                    }
                    current.clear();
                    depth = 0;
                }
            }
            ';' if depth == 0 => {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
                current.clear();
            }
            _ => current.push(ch),
        }
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

/// `text` を「識別子トークン」と「区切り文字（1 文字）」に分解したトークン列へ
/// 変換する（空白は読み飛ばす）。`declares_pub_fn` 専用。識別子のみを抽出する
/// `extract_identifier_tokens` と異なり `(`／`<` などの区切り文字もトークンとして
/// 残すことで、`pub`・`fn`・関数名の間に改行やコメント除去後の空白を挟んだ
/// 宣言を、固定文字列一致（`pub\nfn custom(` を見逃す）ではなくトークン列の
/// 連続一致で検出できるようにする。
fn tokenize_including_punctuation(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '\'' || c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            if c == '\'' {
                i += 1;
            }
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
        } else {
            tokens.push(c.to_string());
            i += 1;
        }
    }
    tokens
}

/// `tokens[j..]` の先頭から連続する `fn` 宣言の修飾子トークン（`unsafe`／
/// `const`／`async`／`extern` およびその ABI 文字列リテラル。任意順・0 個以上の
/// 繰り返し）を読み飛ばし、修飾子列の直後の index を返す。`extern` が `fn` の
/// 直前に残ると `tokens.get(j) == Some("fn")` の一致に失敗し `declares_pub_fn` が
/// false を返す（`pub extern "C" fn custom` 等）。`extern` は ABI 文字列リテラル
/// （`"C"` 等）を伴う場合と伴わない場合の両方が有効なため、`extern` の直後に
/// トークン化された文字列リテラル（`"` 開始トークンから対応する `"` 終了トークン
/// まで）が続けばそれもまとめて読み飛ばす。
fn skip_fn_declaration_qualifiers(tokens: &[String], mut j: usize) -> usize {
    loop {
        match tokens.get(j).map(String::as_str) {
            Some("unsafe" | "const" | "async") => {
                j += 1;
            }
            Some("extern") => {
                j += 1;
                if tokens.get(j).map(String::as_str) == Some("\"") {
                    j += 1;
                    while let Some(tok) = tokens.get(j) {
                        j += 1;
                        if tok == "\"" {
                            break;
                        }
                    }
                }
            }
            _ => break,
        }
    }
    j
}

/// `content`（コメント除去済み想定）に `pub fn <fn_name>(` または
/// `pub fn <fn_name><`（ジェネリクス付き）宣言が存在するかをトークン列の連続一致で
/// 判定する。`pub`・`fn`・`fn_name` の間の空白量（改行を含む）に影響されない。
/// `pub`・`fn` の間に `unsafe`／`const`／`async`／`extern`（ABI 文字列リテラル付き
/// 含む）修飾子（0 個以上・任意順の繰り返し）が挟まる宣言も検出する
/// （`skip_fn_declaration_qualifiers`。`crates/facade/tests/api_surface.rs::
/// unapproved_onnx_pub_fn_with_qualifiers_is_flagged` が固定している
/// `pub async fn`／`pub unsafe fn` の扱いに合わせる）。
/// `pub(crate) fn ...` のようなスコープ付き可視性は、`pub` の直後に `(` が来て
/// 修飾子または `fn` トークンが続かないため一致しない。検査対象は無条件
/// `pub fn` 宣言のみ。
fn declares_pub_fn(content: &str, fn_name: &str) -> bool {
    tokens_declare_pub_fn(&tokenize_including_punctuation(content), fn_name)
}

/// [`declares_pub_fn`] の本体（トークン列を直接受け取る版）。
/// [`var_impl_block_bodies`] が抜き出した impl ブロック本体トークン列
/// （部分スライス）にも同じ判定ロジックを適用できるように分離した。
fn tokens_declare_pub_fn(tokens: &[String], fn_name: &str) -> bool {
    for (i, token) in tokens.iter().enumerate() {
        if token != "pub" {
            continue;
        }
        let j = skip_fn_declaration_qualifiers(tokens, i + 1);
        if tokens.get(j).map(String::as_str) == Some("fn")
            && tokens.get(j + 1).map(String::as_str) == Some(fn_name)
            && matches!(tokens.get(j + 2).map(String::as_str), Some("(") | Some("<"))
        {
            return true;
        }
    }
    false
}

/// `tokens`（コメント除去済み想定のファイル全体トークン列）から、`Var` 型に対する
/// impl ブロック（`impl<...> Var { ... }` の inherent impl・`impl<...> Trait for
/// Var { ... }` の trait impl の両方）の本体トークン列をすべて抜き出す。
/// `Var` への impl はクレート内の任意ファイルに書けるため、単一ファイル全体では
/// なく impl ブロック単位で走査する。
///
/// 判定手順:
/// 1. `impl` トークンを見つけたら、直後の generic parameter リスト
///    （`impl<T: Trait<U>> ...` 等）を山括弧の深さ追跡で読み飛ばす。
///    `impl<T: Trait<Var>> Foo` のような無関係な型パラメータ境界に現れる `Var` を、
///    impl 対象そのものと誤認しないため。
/// 2. 続くヘッダー（型パス・`for`・`where` 節等）を開始 `{` まで走査し、
///    独立したトークンとして `Var` が現れるかを記録する（`where` 節中の `Var`
///    出現は許容する。対象を広げすぎて body が空振りするだけなら実害はなく、
///    否定ガードの検出漏れを防ぐ fail-closed 方針に沿う）。
/// 3. 開始 `{` から対応する `}` までを中括弧の深さ追跡で本体として抜き出す
///    （`extract_trait_body` と同じ方式）。**`tokens` は呼び出し側で
///    [`normalize_source`] 済みの content をトークン化したものであることを
///    前提とする**。文字列・char リテラル中の `{`/`}` を素通しした生トークン列
///    では、リテラル内の中括弧を誤カウントする（理由は [`normalize_source`] の
///    doc 参照）。
/// 4. ヘッダーに `Var` が含まれていた場合のみ本体トークン列を返す。
///
/// **ヘッダー走査中の深さ追跡**: `<`／`[`／`(` の深さを個別に追跡し、いずれも
/// 深さ 0 の位置で現れた最初の `{` だけを本体開始とする。`impl<const N: usize> Var
/// where [(); { N }]: Sized { pub fn custom() {} }` の `[(); { N }]` 内の `{`／`}` は
/// 深さが 0 でない間なので読み飛ばす。さらに `{`／`}` の深さ（`brace_depth`）も追跡し、
/// `brace_depth > 0` の間は `<`／`>`／`[`／`]`／`(`／`)` を深さ追跡の対象外とする
/// （const ジェネリクス既定値式 `{ 3 > 2 }` の比較演算子由来の `>` を山括弧の閉じと
/// 誤認しないため）。`{` は他のすべての深さが 0 の場合のみ本体開始とみなし、
/// それ以外は `brace_depth` を 1 増やして読み飛ばす（対応する `}` で減らす）。
/// ジェネリクスの有無に依らず単一のループがヘッダー全体を走査する。
///
/// [`var_impl_block_bodies_with_aliases`] の `extra_var_aliases` を空スライスで
/// 呼ぶ薄いラッパー（alias 判定が不要な合成入力のテストはこちらを使う）。
fn var_impl_block_bodies(tokens: &[String]) -> Vec<Vec<String>> {
    var_impl_block_bodies_with_aliases(tokens, &[])
}

/// `tokens`（`fn` 宣言を含む任意の本体トークン列）に `fn <fn_name>(` または
/// `fn <fn_name><`（ジェネリクス付き）宣言が存在するかを、可視性修飾（`pub` の有無）を
/// 問わずトークン列の連続一致で判定する。trait impl のメソッドは可視性修飾子を
/// 書かずに宣言でき、`Var: Trait` かつ `Trait` が到達可能なら `Var::custom` は
/// 外部から呼べる。[`tokens_declare_pub_fn`] は `pub` 必須で検出できないため、
/// [`var_impl_block_bodies_with_aliases_and_kind`] が trait impl と判定した本体には
/// こちらを使う。`unsafe`／`const`／`async`／`extern` 等の修飾子は `fn` の直前に
/// 来るため、`fn` トークン自体を起点に走査すれば足りる
/// （[`skip_fn_declaration_qualifiers`] は不要）。
fn tokens_declare_fn(tokens: &[String], fn_name: &str) -> bool {
    for (i, token) in tokens.iter().enumerate() {
        if token == "fn"
            && tokens.get(i + 1).map(String::as_str) == Some(fn_name)
            && matches!(tokens.get(i + 2).map(String::as_str), Some("(") | Some("<"))
        {
            return true;
        }
    }
    false
}

/// [`var_impl_block_bodies`] の本体。ヘッダー判定が文字どおりの `Var` トークンの
/// 有無のみだと、同一クレート内の別ファイルで `use crate::Var as V; impl V<'_> {
/// pub fn custom(...) {} }` のように import alias を経由した場合に `header_has_var`
/// が false のまま否定ガード（`autodiff_src_does_not_declare_pub_fn_custom_on_var`）を
/// 素通りする。本関数は呼び出し元が同一ファイルから事前に収集した `Var` の alias
/// 名集合（[`find_var_alias_declarations`]。`use ... Var as X`／`type X = Var...;`
/// を検出する）を `extra_var_aliases` として受け取り、ヘッダー走査中に `Var` または
/// これらの alias 名のいずれかが独立したトークンとして現れた場合も impl 対象を
/// `Var` とみなす。alias 解決自体は行わず、検出済みの alias 名との文字列一致のみで
/// 判定する（`autodiff_src_does_not_alias_var` が alias 宣言自体を fail-closed に
/// 拒否するため、alias 経由の impl も両テストの組み合わせで検出できる）。
fn var_impl_block_bodies_with_aliases(
    tokens: &[String],
    extra_var_aliases: &[String],
) -> Vec<Vec<String>> {
    var_impl_block_bodies_with_aliases_and_kind(tokens, extra_var_aliases)
        .into_iter()
        .map(|(body, _is_trait_impl)| body)
        .collect()
}

/// [`var_impl_block_bodies_with_aliases`] の本体。trait impl
/// （`impl<...> Trait for Var { ... }`）と inherent impl（`impl<...> Var { ... }`）を
/// 区別し、本体トークン列と `is_trait_impl` フラグのタプルで返す。
/// trait impl のメソッドは可視性修飾子を持たず（`impl SomeTrait for Var { fn
/// custom(&self) {} }`）、トレイト自体の可視性がそのまま公開 API になるため、
/// `pub` 必須の [`tokens_declare_pub_fn`] だけでは見逃す。ヘッダー走査中に深さ 0 の
/// 独立した `for` トークン（`impl<...> Trait for Var` の区切り）の出現を記録し、
/// 呼び出し側はこのフラグに応じて trait impl には [`tokens_declare_fn`]（可視性
/// 不問）、inherent impl には [`tokens_declare_pub_fn`]（`pub` 必須）を使い分ける。
///
/// **過剰検出側に倒す既知の限界**: where 節中の高階トレイト境界（HRTB。例:
/// `impl<F> Var where F: for<'a> Fn(&'a i32) { fn custom(&self) {} }`）に現れる
/// `for` も深さ 0 として拾い、inherent impl を trait impl と誤分類しうる。この場合
/// `pub` の有無を問わず `fn custom` を検出するため、非公開で無害な同名メソッドを
/// 違反と報告しうるが、trait impl 経由の本物の公開漏れを見逃すよりは安全側で、
/// 本ファイル全体の fail-closed 方針（過剰検出を許容し検出漏れを避ける）と整合する。
fn var_impl_block_bodies_with_aliases_and_kind(
    tokens: &[String],
    extra_var_aliases: &[String],
) -> Vec<(Vec<String>, bool)> {
    let mut bodies = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] != "impl" {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let mut header_has_var = false;
        let mut is_trait_impl = false;
        let mut angle_depth = 0i32;
        let mut bracket_depth = 0i32;
        let mut paren_depth = 0i32;
        let mut brace_depth = 0i32;
        while j < tokens.len() {
            match tokens[j].as_str() {
                // `>` は `saturating_sub` では 0 未満に飽和しない
                // （`i32::saturating_sub` は型の最小値方向にのみ飽和する
                // ため、`0i32.saturating_sub(1)` は `-1` になる）。where 節
                // に現れる `->`（戻り値型矢印。トークナイザは `-`／`>` の
                // 2 トークンに分解する）や比較演算子由来の対応しない `>`
                // で `angle_depth` が負に振れると、以降ずっと `angle_
                // depth == 0` の条件を満たせなくなり、実際の本体開始
                // `{` を永久に見失ってしまう（自己レビューで判明）。
                // `(depth - 1).max(0)` で 0 未満に飽和させることで、
                // 対応しない `>` を無害化しつつ、正しく対応する `<...>`
                // の深さ追跡は従来どおり機能する。
                //
                // `brace_depth > 0`（const ジェネリクス既定値式
                // `{ 3 > 2 }` 等のネストした中括弧の内側）の間は
                // `<`／`>`／`[`／`]`／`(`／`)` を一切カウントしない
                // （ドキュメンテーションコメント「ヘッダー走査中の
                // `{...}`」節参照）。式の中身に現れる比較演算子由来の
                // `>` 等を山括弧の閉じと誤認しないようにするための
                // ガードで、対応する `[`／`]`・`(`／`)` の深さ追跡自体
                // には影響しない。
                "<" if brace_depth == 0 => angle_depth += 1,
                ">" if brace_depth == 0 => angle_depth = (angle_depth - 1).max(0),
                "[" if brace_depth == 0 => bracket_depth += 1,
                "]" if brace_depth == 0 => bracket_depth = (bracket_depth - 1).max(0),
                "(" if brace_depth == 0 => paren_depth += 1,
                ")" if brace_depth == 0 => paren_depth = (paren_depth - 1).max(0),
                "{" if angle_depth == 0
                    && bracket_depth == 0
                    && paren_depth == 0
                    && brace_depth == 0 =>
                {
                    break;
                }
                "{" => brace_depth += 1,
                "}" => brace_depth = (brace_depth - 1).max(0),
                // `for`（深さ 0）は `impl<...> Trait for Var` の trait
                // impl 区切りキーワード。where 節中の HRTB（`for<'a> ...`）
                // も同じ深さ 0 で出現しうるため誤って trait impl と判定
                // する場合があるが、本関数の doc コメント「過剰検出側に
                // 倒す既知の限界」節が示すとおり fail-closed 方針上
                // 許容する。
                "for"
                    if angle_depth == 0
                        && bracket_depth == 0
                        && paren_depth == 0
                        && brace_depth == 0 =>
                {
                    is_trait_impl = true;
                }
                other if other == "Var" || extra_var_aliases.iter().any(|alias| alias == other) => {
                    header_has_var = true;
                }
                _ => {}
            }
            j += 1;
        }
        let Some("{") = tokens.get(j).map(String::as_str) else {
            // 対応する impl 本体（`{`）が見つからない不正な入力は
            // これ以上走査を続けられないため打ち切る（fail-closed:
            // クラッシュや無限ループより安全側の「検査終了」を選ぶ）。
            break;
        };
        let body_start = j + 1;
        let mut depth = 1i32;
        let mut k = body_start;
        while k < tokens.len() && depth > 0 {
            match tokens[k].as_str() {
                "{" => depth += 1,
                "}" => depth -= 1,
                _ => {}
            }
            k += 1;
        }
        let body_end = if depth == 0 { k - 1 } else { tokens.len() };
        if header_has_var {
            bodies.push((tokens[body_start..body_end].to_vec(), is_trait_impl));
        }
        // `body_end + 1`（本体を丸ごと読み飛ばす）にはしない: 関数本体の中に
        // 別の impl ブロックをネストできる（`impl Other { fn g() { impl Var {
        // pub fn custom(&self) {} } } }`）ため、本体を丸ごとスキップすると内側の
        // `impl Var` を見逃す。`body_start` から再走査し、外側ループ自身が
        // ネストした `impl` トークンを検出する。
        i = body_start;
    }
    bodies
}

/// `line` 先頭の可視性修飾（`pub`／`pub(crate)`／`pub(super)`／
/// `pub(in ...)` 等）を読み飛ばした残りを返す（可視性修飾が無ければ
/// そのまま `trim_start()` した文字列を返す）。`pub type Tensor = ...;`
/// のような可視性付き宣言を `type ` 始まりの行と同一視して判定するために使う。
fn strip_visibility_prefix(line: &str) -> &str {
    let trimmed = line.trim_start();
    let Some(after_pub) = trimmed.strip_prefix("pub") else {
        return trimmed;
    };
    let after_pub = after_pub.trim_start();
    if let Some(after_paren_open) = after_pub.strip_prefix('(')
        && let Some(close_rel) = after_paren_open.find(')')
    {
        return after_paren_open[close_rel + 1..].trim_start();
    }
    after_pub
}

/// `statement` 先頭に連続する外部属性（`#[...]`。`#[derive(Debug)]`・
/// `#[allow(unused_imports)]` 等）を、`[`／`]` の深さ追跡（ネスト対応。
/// `#[cfg(feature = "x")]` のような属性内の文字列リテラル中の `[`／`]` は非対応。
/// `custom.rs` に該当パターンが無いことを前提とする単純な実装方針は
/// `split_top_level_statements` と同じ）で読み飛ばし、属性の後に残る item 本体
/// （可視性修飾・`use`／`type` キーワード等）の先頭を返す。
/// `split_top_level_statements` は属性とその直後の item を 1 ステートメントに
/// 結合するため、属性を読み飛ばさないと後続の `strip_visibility_prefix`／
/// `strip_keyword_prefix` の前提が崩れ、alias 検出・type エイリアス検査の両ループを
/// 素通りする。
fn strip_leading_attributes(statement: &str) -> &str {
    let mut rest = statement.trim_start();
    while let Some(after_hash) = rest.strip_prefix('#') {
        let after_hash = after_hash.trim_start();
        let Some(after_bracket) = after_hash.strip_prefix('[') else {
            break;
        };
        let mut depth = 1i32;
        let mut end = None;
        for (idx, ch) in after_bracket.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            // 対応する `]` が見つからない不正な属性は読み飛ばさず、
            // そのまま残りをキーワード判定へ渡す（fail-closed: 判定に
            // 失敗させて検出漏れを起こすより、後続処理へ委ねる）。
            break;
        };
        rest = after_bracket[end + 1..].trim_start();
    }
    rest
}

/// `crates/autodiff/src/custom.rs` の `CustomFunction` trait が
/// `BackendOps`／`Tape`／`Var`／`Device`／`NodeId`（グラフ構築・デバイス
/// 結線に関わる型）を一切シグネチャへ含まないことを固定する。
/// `docs/autodiff-custom-function-decision.md` §12.4「契約」が定める
/// 「`forward`／`backward` は host `Tensor<f32>` のみを受け渡す（`BackendOps`
/// 非露出）」「`'static` 境界により `&Tape`・`Var<'t>` を捕捉できない」の構造的
/// 裏付けを、trait 定義そのものの grep で確認する。実装 `CustomFn` や
/// モジュール doc コメントは対象外で、`extract_trait_body` で trait 本体のみへ
/// 絞る。trait 本体自身の `///`（§12.4「契約」の説明文が `Tape`・`Var` 等の語を
/// 含む）はシグネチャではないため、`//` 行を除去してからシグネチャのみを検査する。
///
/// **ヘッダー（supertrait 境界）は専用の `extract_trait_header` で独立判定する**:
/// ヘッダー＋メソッド本体全体（`extract_trait_body`）に対する `contains` 判定では、
/// supertrait から `Send`／`Sync`／`'static` を落としても同じ文字列がメソッド
/// シグネチャ側に残っていれば素通りするため、必須境界の有無判定はヘッダー行のみに
/// 限定する。
///
/// **禁止識別子の denylist に加えて allowlist 判定も行う**: denylist のみでは
/// `use ... as Ops` のような型エイリアス経由の混入を検出できない。import／alias
/// 解決は行わず、シグネチャに現れる識別子トークンを現行シグネチャの実際の
/// トークン集合（`ALLOWED_SIGNATURE_TOKENS`）と突き合わせる fail-closed 方式で
/// 補完し、未知の識別子を検出する。さらに `use ... as ...` と
/// `type ... = <禁止型>;` が `custom.rs` に存在しないことも構造的に固定し、
/// 別名混入の経路自体を塞ぐ。
#[test]
fn custom_function_trait_signatures_are_host_tensor_only() {
    let custom_rs = autodiff_crate_root().join("src/custom.rs");
    let content = read_to_string_or_panic(&custom_rs);
    // コメント（行・ブロック。ネスト対応）と文字列・char リテラルの中身を
    // 単一パスで正規化した全文。`content` 中の位置に依存する走査は以降すべて
    // この `normalized` を対象にする（ブロックコメント・文字列リテラル中の偽
    // トレイト定義を最初の一致として抜き出す迂回と、文字列中の `//` を実コメントと
    // 誤認して後続コードが失われる迂回を、単一パスの [`normalize_source`] で塞ぐ）。
    let normalized = normalize_source(&content);

    let supertrait_bounds = extract_supertrait_bound_tokens(&normalized, "CustomFunction");
    assert!(
        !supertrait_bounds.is_empty(),
        "src/custom.rs から `pub trait CustomFunction` の supertrait 境界（`:` から\
         `where`／`{{` 手前まで）を抽出できなかった（テスト自体が検査対象を見失っている、\
         または supertrait 境界自体が存在しない。ファイル構成が変わっていないか確認）"
    );
    for required_bound in ["Send", "Sync", "'static"] {
        assert!(
            supertrait_bounds
                .iter()
                .any(|bound| bound == required_bound),
            "CustomFunction trait の supertrait 境界に必須の {required_bound} が\
             見つからない（ジェネリクス仮引数名・where 節側の同名トークンでは代替できない\
             構造的判定。§12.4「'static 境界により &Tape・Var<'t> を捕捉できない」契約違反）"
        );
    }

    let trait_body = extract_trait_body(&normalized, "CustomFunction");
    assert!(
        !trait_body.is_empty(),
        "src/custom.rs から `pub trait CustomFunction` 本体を抽出できなかった\
         （テスト自体が検査対象を見失っている。ファイル構成が変わっていないか確認）"
    );
    // `trait_body` は `normalized`（正規化済み）から抽出済みのため
    // 行単位の `//` 再フィルタは不要。
    let signatures_only: String = trait_body;

    // denylist 判定（既存。defense in depth として allowlist 判定と併用）。
    const FORBIDDEN_IDENTIFIERS: &[&str] = &["BackendOps", "Tape", "Var", "Device", "NodeId"];
    for forbidden in FORBIDDEN_IDENTIFIERS {
        assert!(
            !contains_identifier(&signatures_only, forbidden),
            "CustomFunction trait のシグネチャに {forbidden} が含まれている\
             （§12.4 の「host Tensor<f32> のみを受け渡す」契約違反の疑い）"
        );
    }

    // allowlist 判定: 現行シグネチャの識別子トークン集合そのもの。
    // シグネチャ変更時は本配列の更新も 1 行差分としてレビュー対象になる。
    const ALLOWED_SIGNATURE_TOKENS: &[&str] = &[
        "'static",
        "AutodiffError",
        "CustomFunction",
        "Option",
        "Result",
        "Send",
        "Sync",
        "Tensor",
        "Vec",
        "backward",
        "bool",
        "f32",
        "fn",
        "forward",
        "input_shapes",
        "inputs",
        "name",
        "out_value",
        "output_shape",
        "pub",
        "requires_grad",
        "self",
        "str",
        "trait",
        "upstream",
        "usize",
    ];
    for token in extract_identifier_tokens(&signatures_only) {
        assert!(
            ALLOWED_SIGNATURE_TOKENS.contains(&token.as_str()),
            "CustomFunction trait のシグネチャに allowlist 外の識別子 `{token}` が含まれている\
             （型エイリアス経由の禁止型混入の疑い。意図的なシグネチャ変更であれば\
             ALLOWED_SIGNATURE_TOKENS の更新漏れなのでレビューのうえ追加すること）"
        );
    }

    // 別名混入の経路自体を構造的に塞ぐ: allowlist 判定は現行シグネチャへの
    // 静的な検査で、将来 `use ... as` で禁止型を別名 import されると allowlist
    // 側の更新と一緒に通ってしまう。よってファイル全体でエイリアス import 自体を
    // 禁止する。
    //
    // 判定は文単位（波括弧の深さ 0 の `;` まで）で再構成してから行う。
    // 行単位の `starts_with` では複数行の波括弧 import や可視性修飾付き宣言を
    // 検出できない。
    //
    // - `use` 文は `strip_visibility_prefix` を先に適用し、`pub use`・
    //   `pub(crate) use` も対象にする。判定は固定スペース 1 個の `starts_with`
    //   ではなく `strip_keyword_prefix`（トークン境界での識別子一致）で行い、
    //   `use\ncrate::{...}` のように `use` の直後に改行が来る記法も見逃さない。
    // - alias 検出は `.contains(" as ")` ではなく `extract_identifier_tokens` の
    //   トークン列で行う。タブ区切りや `as/* alias */Tensor` のように前後の
    //   半角スペースが無い形は `" as "` 一致では見逃す。`as` は予約語で識別子と
    //   して現れず、トークナイザは英数字／`_`／先頭の `'` のみを識別子境界とする
    //   ため、独立した `as` トークンがあれば alias import とみなせる。
    for statement in split_top_level_statements(&normalized) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        if strip_keyword_prefix(after_visibility, "use").is_some() {
            let has_as_token = extract_identifier_tokens(after_visibility)
                .iter()
                .any(|token| token == "as");
            assert!(
                !has_as_token,
                "src/custom.rs の use 文にエイリアス（`use ... as ...`）が含まれている: \
                 {statement}（複数行の波括弧 import・可視性修飾・タブ区切り・コメント挟み込み\
                 を含む。禁止型を別名で混入させる経路になりうるため、本ファイルではエイリアス\
                 import を使わない設計とする）"
            );
        }
        // 可視性修飾（`pub`／`pub(crate)` 等）を読み飛ばしてから `type` を判定する。
        // `strip_keyword_prefix` により `type\nTensor = ...` のように改行を挟んだ
        // 宣言も見逃さない。
        if strip_keyword_prefix(after_visibility, "type").is_some() {
            for forbidden in FORBIDDEN_IDENTIFIERS {
                assert!(
                    !contains_identifier(after_visibility, forbidden),
                    "src/custom.rs の type エイリアス宣言が禁止型 {forbidden} を参照している: \
                     {statement}"
                );
            }
        }
    }

    // ローカル型定義による同名別型の混入を遮断する: `ALLOWED_SIGNATURE_TOKENS` は
    // 名前ベースの許可のため、`pub struct Tensor(BackendOps);` のように custom.rs
    // 内で `Tensor` という別型を直接定義されると、allowlist を素通りしたまま
    // 禁止型（`BackendOps`）を混入できる。ステートメント先頭一致では属性行
    // （`#[derive(Debug)]` 等）や `struct`／`Tensor` 間の改行で検出漏れになるため、
    // コメント除去済みの全文をトークン化し、`struct`／`enum`／`type` の直後に
    // `Tensor` が続く箇所を走査する。
    //
    // `type` も対象に含める: 直前の type エイリアス検査は右辺が
    // `FORBIDDEN_IDENTIFIERS` の denylist に一致する場合のみ拒否するため、
    // `type Tensor = SomeOtherType;` を見逃す。`Tensor` という名前の
    // ローカル型エイリアス自体を禁止すれば、右辺が何であっても「シグネチャの
    // `Tensor` は必ず canonical import 由来」という不変条件を保てる。
    let all_tokens = tokenize_including_punctuation(&normalized);
    let local_tensor_type_declared = all_tokens
        .windows(2)
        .any(|w| (w[0] == "struct" || w[0] == "enum" || w[0] == "type") && w[1] == "Tensor");
    assert!(
        !local_tensor_type_declared,
        "src/custom.rs に Tensor という名前のローカル型定義（struct／enum／type エイリアス）\
         が見つかった（tensor_core::Tensor と同名の別型でラップして禁止型を混入させる経路に\
         なりうるため、本ファイルでは定義しない設計とする）"
    );

    // シグネチャの `Tensor` トークンが指す型を一意に固定する（import 元の完全
    // パス検査）: `Tensor` を import する `use` 文が 1 つ以上あり、そのすべてが
    // `fandhe_ai_tensor_core::Tensor` という完全パスと一致することを検査する
    // （`crate::Tensor` や別クレートの同名型を経由した再エクスポートでは一致
    // しない）。判定は `find_canonical_tensor_import` に切り出し、回帰テスト
    // （`architecture_boundary_bypass_scenarios_are_detected`）から合成入力でも
    // 同じ経路で検証する。
    match find_canonical_tensor_import(&normalized) {
        Ok(true) => {}
        Ok(false) => panic!(
            "src/custom.rs に fandhe_ai_tensor_core::Tensor の import が見つからない\
             （シグネチャの Tensor トークンが指す型を一意に固定できない）"
        ),
        Err(message) => panic!("src/custom.rs: {message}"),
    }
}

/// `content` のトップレベル `use` 文を走査し、`Tensor` を import する文が
/// すべて無条件（`cfg`／`cfg_attr` 属性が付いていない）かつ
/// `fandhe_ai_tensor_core::Tensor` という完全パスと一致することを検査する
/// （`custom_function_trait_signatures_are_host_tensor_only` と、迂回シナリオ
/// 回帰テスト `architecture_boundary_bypass_scenarios_are_detected` の
/// 双方から呼ぶ共通ロジック）。
///
/// - 条件付き Tensor import（`cfg`／`cfg_attr` のいずれかが付いた
///   `use ... Tensor;`）が 1 つでも見つかった場合は `Err` を返す。パスが
///   `fandhe_ai_tensor_core::Tensor` と一致していても拒否する。
///   `#[cfg(test)]` だけを除外する判定では、常に無効な `#[cfg(any())]` 付きの
///   canonical import を素通しし、`#[cfg_attr(any(), cfg(test))]` のように
///   引数内にだけ `cfg(test)` を含む別属性でパス検証ごと迂回できるため、
///   `cfg`／`cfg_attr` のいずれの属性も一切許さない。テスト専用 import が
///   必要な場合は `#[cfg(test)] mod` 内に置く（`mod` ブロックは
///   `split_top_level_statements` が 1 ステートメントにまとめ、
///   `strip_keyword_prefix(_, "use")` が `mod` 始まりの文に一致しないため、
///   この検査の走査対象に元から入らない）。
/// - 無条件かつ完全パス不一致の import が見つかった場合も `Err` を返す。
/// - 無条件かつ完全パス一致の import が 1 つ以上見つかれば `Ok(true)`、
///   1 つも見つからなければ `Ok(false)` を返す。
fn find_canonical_tensor_import(content: &str) -> Result<bool, String> {
    let mut canonical_found = false;
    for statement in split_top_level_statements(content) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        let Some(use_body) = strip_keyword_prefix(after_visibility, "use") else {
            continue;
        };
        let use_tokens = extract_identifier_tokens(use_body);
        if use_tokens.last().map(String::as_str) != Some("Tensor") {
            continue;
        }
        if statement_has_conditional_attribute(&statement) {
            return Err(format!(
                "Tensor を import する use 文に cfg／cfg_attr 等の条件付き属性が付いている\
                 （トップレベルの Tensor import は無条件でなければならない。テスト専用\
                 import が必要な場合は #[cfg(test)] mod 内に置くこと）: {statement}"
            ));
        }
        if use_tokens != vec!["fandhe_ai_tensor_core".to_string(), "Tensor".to_string()] {
            return Err(format!(
                "use 文が Tensor を import しているが完全パスが fandhe_ai_tensor_core::Tensor\
                 と一致しない: {statement}"
            ));
        }
        canonical_found = true;
    }
    Ok(canonical_found)
}

/// `crates/autodiff/src` 配下のいずれのファイルにも、`Var` への impl ブロック
/// （inherent／trait 双方）が `pub fn custom(`／`pub fn custom<`・
/// `pub fn add_custom(`／`pub fn add_custom<` 宣言を持たないことを固定する。
/// facade は `Var` を型ごと再エクスポートしているため、`Var::custom` が生えると
/// `Tape::custom` の facade 転送メソッド不在ガード
/// （`crates/facade/tests/api_surface.rs::
/// facade_tape_does_not_expose_custom_forwarding_method`）を経由せずに未承認の
/// 到達経路が生まれる（`docs/autodiff-custom-function-decision.md` §12.4）。
///
/// inherent `impl Var { ... }` は同一クレート内のどのファイルにも書けるため、
/// `visit_rs_files` で `src/` 全体を再帰走査する。各ファイルを
/// [`normalize_source`]（コメント除去・文字列／char リテラル内容の空白化を
/// 単一パスで行う）し、[`var_impl_block_bodies`] で「ヘッダーに `Var` を含む
/// impl ブロック」の本体だけを抜き出して [`tokens_declare_pub_fn`] を適用する。
/// 無関係な型への同名メソッドは対象外で、関数本体内の `impl Var` も取りこぼさない。
#[test]
fn autodiff_src_does_not_declare_pub_fn_custom_on_var() {
    let src_dir = autodiff_crate_root().join("src");
    let mut violations: Vec<String> = Vec::new();
    visit_rs_files(&src_dir, &mut |path, content| {
        // 単一パスの正規化（コメント除去・文字列／char リテラル中身の空白化）。
        // ブロックコメントを挟んだ宣言、`"//"` を含む文字列、リテラル内の
        // `{`／`}` を構造的に扱える。
        let normalized = normalize_source(content);
        let tokens = tokenize_including_punctuation(&normalized);
        // 同一ファイル内の `use ... Var as X;`／`type X = Var...;` の alias 名を
        // 先に収集し、ヘッダー判定（`header_has_var`）に加える。`Var` トークンだけ
        // では alias 経由の宣言を見逃すため（`autodiff_src_does_not_alias_var` との
        // 二重の対策）。
        let var_aliases = find_var_alias_declarations(&normalized);
        // inherent impl は `pub` 必須の [`tokens_declare_pub_fn`]、trait impl は
        // メソッドに可視性修飾子を書かないのが通常のため `pub` 不問の
        // [`tokens_declare_fn`] で判定する（トレイト自体の可視性が公開 API になる）。
        for (body, is_trait_impl) in
            var_impl_block_bodies_with_aliases_and_kind(&tokens, &var_aliases)
        {
            for fn_name in ["custom", "add_custom"] {
                let declared = if is_trait_impl {
                    tokens_declare_fn(&body, fn_name)
                } else {
                    tokens_declare_pub_fn(&body, fn_name)
                };
                if declared {
                    violations.push(format!(
                        "{}: impl Var（または alias {var_aliases:?}。trait impl={is_trait_impl}）に \
                         {fn_name} 宣言",
                        path.display()
                    ));
                }
            }
        }
    });
    assert!(
        violations.is_empty(),
        "crates/autodiff/src 配下の impl Var ブロックに未承認の custom／\
         add_custom 宣言が見つかった（§16.2 で承認形外の Var 経由の到達口を\
         設けてしまっている。`pub`・`fn`・関数名の間に改行・ブロックコメントを\
         挟んだ宣言も、`src/var.rs` 以外のファイルに書かれた impl ブロックも、\
         同一ファイル内の import alias 経由の宣言も、trait impl 経由の\
         可視性修飾子なし宣言も検出する）: {violations:?}"
    );
}

/// [`autodiff_src_does_not_declare_pub_fn_custom_on_var`] のブロックコメント経由の
/// バイパスを、[`normalize_source`] + `declares_pub_fn`（本番経路と同一の
/// パイプライン）で検出できることを固定する回帰テスト。`src/var.rs` 本体を
/// 変更せずに検証するため、同じパターンの合成入力に対して直接アサートする。
#[test]
fn declares_pub_fn_detects_declaration_split_by_block_comment() {
    let forged = "pub/* separator */fn custom(&self) {}";
    let normalized = normalize_source(forged);
    assert!(
        declares_pub_fn(&normalized, "custom"),
        "ブロックコメントで pub と fn を分断した宣言を検出できていない: {normalized}"
    );
}

/// [`autodiff_src_does_not_declare_pub_fn_custom_on_var`] が使う
/// [`var_impl_block_bodies`] が、`src/var.rs` 以外のファイル相当の合成入力
/// （同一クレート内の別モジュール・別 impl ブロック）に対しても正しく検出・
/// 除外できることを固定する回帰テスト。
#[test]
fn var_impl_block_bodies_detects_declaration_in_other_module_file() {
    // 1) `src/var.rs` とは別ファイル相当の `mod extra { impl Var { ... } }` に
    //    書かれた `pub fn custom` を検出できる（impl ブロック単位で走査するため、
    //    module 宣言の有無に依らずトークン列上は同じ検出結果になる）。
    let forged_in_extra_module = "mod extra { impl Var { pub fn custom() {} } }";
    let tokens = tokenize_including_punctuation(&normalize_source(forged_in_extra_module));
    let bodies = var_impl_block_bodies(&tokens);
    assert_eq!(
        bodies.len(),
        1,
        "mod extra 内の impl Var ブロックを 1 件検出できていない: {bodies:?}"
    );
    assert!(
        tokens_declare_pub_fn(&bodies[0], "custom"),
        "mod extra 内の impl Var {{ pub fn custom() {{}} }} を検出できていない"
    );

    // 2) generic parameter・ライフタイム付き impl ヘッダー
    //    （`impl<'a> Var { ... }`）と、修飾子付き宣言（`pub extern "C"
    //    fn add_custom`）の組み合わせも検出できる。実運用の
    //    `autodiff_src_does_not_declare_pub_fn_custom_on_var` と同じ
    //    `normalize_source → tokenize` パイプラインを通す（PR #2212
    //    追加 P1 の是正時に自己レビューで判明: ABI 文字列リテラル `"C"`
    //    が正規化を経由しても `skip_fn_declaration_qualifiers` の判定と
    //    整合することを固定する）。
    let forged_with_lifetime_and_abi = "impl<'a> Var { pub extern \"C\" fn add_custom() {} }";
    let normalized = normalize_source(forged_with_lifetime_and_abi);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert_eq!(
        bodies.len(),
        1,
        "impl<'a> Var ブロックを 1 件検出できていない: {bodies:?}"
    );
    assert!(
        tokens_declare_pub_fn(&bodies[0], "add_custom"),
        "impl<'a> Var {{ pub extern \"C\" fn add_custom() {{}} }} を検出できていない"
    );

    // 3) 無関係な型への同名メソッドは誤検出しない（`impl Other { ... }`
    //    はヘッダーに `Var` トークンを含まないため対象外のまま）。
    let unrelated_impl = "impl Other { pub fn custom() {} }";
    let tokens = tokenize_including_punctuation(&normalize_source(unrelated_impl));
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies.is_empty(),
        "impl Other への pub fn custom を Var 向けと誤検出した: {bodies:?}"
    );

    // 4) 関数本体の中にネストされた `impl Var` ブロック（PR #2212 追加
    //    P1 の是正時に自己レビューで判明。`impl Other { fn g() { impl
    //    Var { pub fn custom(&self) {} } } }`）
    //    も見逃さない（本体を丸ごと読み飛ばすと外側 `impl Other` の
    //    走査終了と同時に内側 `impl Var` も飛ばしてしまうため、
    //    `var_impl_block_bodies` は本体開始位置から再走査する）。
    let nested_impl = "impl Other { fn g() { impl Var { pub fn custom(&self) {} } } }";
    let tokens = tokenize_including_punctuation(&normalize_source(nested_impl));
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "関数本体にネストされた impl Var 内の pub fn custom を検出できていない: {bodies:?}"
    );

    // 5) 文字列リテラル内の `}` による中括弧深さ追跡の誤り（PR #2212
    //    追加 P1 の是正時に自己レビューで判明）: 文字列リテラルの中身を
    //    空白化せずに `var_impl_block_bodies` へ渡すと、リテラル内の
    //    `}` を実際の中括弧として誤カウントし、本体末尾の `pub fn
    //    custom` を本体の外へ追い出してしまう。[`normalize_source`]
    //    （文字列リテラルの中身を空白化する）を通すことで正しく検出
    //    できることを固定する。
    let forged_with_brace_in_string =
        "impl Var { fn helper() { let _ = \"}\"; } pub fn custom(&self) {} }";
    let normalized = normalize_source(forged_with_brace_in_string);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "文字列リテラル内の }} を実際の中括弧と誤カウントし、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );
    // 対照実験（歴史的バイパスの実演）: 文字列リテラルの中身を関知しない
    // `strip_comments` 単独（コメント除去のみ）では、このバイパスが実際に
    // 成立する（誤って検出漏れになる）ことも併せて固定し、上記の
    // `normalize_source` による修正が実際に効いていることを裏付ける。
    let comments_only = strip_comments(forged_with_brace_in_string);
    let tokens_without_fix = tokenize_including_punctuation(&comments_only);
    let bodies_without_fix = var_impl_block_bodies(&tokens_without_fix);
    assert!(
        !bodies_without_fix
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "コメント除去のみ（文字列リテラルの中身を空白化しない）でも検出できてしまっている\
         （回帰テストの前提が崩れている）: {bodies_without_fix:?}"
    );

    // 6) char リテラル中の `"`（`'"'`）による文字列開始の誤検出
    //    （PR #2212 追加 P1 の是正時に自己レビューで判明）: char
    //    リテラルを判別せず `'` を無視すると、1 つめの `'"'` を
    //    「文字列の開始」と誤認し、離れた場所にある
    //    2 つめの `'"'` までを丸ごと文字列として空白化してしまい、
    //    その間に挟まれた `pub fn custom` が消えてしまう。
    let forged_with_char_literal_quote =
        "impl Var { fn q() -> char { '\"' } pub fn custom(&self) {} fn r() -> char { '\"' } }";
    let normalized = normalize_source(forged_with_char_literal_quote);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "char リテラル '\"' を文字列の開始と誤認識し、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );

    // 7) char リテラル `'}'`（`'{'`）による中括弧深さ追跡の誤り
    //    （PR #2212 追加 P1 の是正時に自己レビューで判明）: char
    //    リテラルの中身をそのまま素通しするとトークン化後に単独の
    //    `}` トークンとして現れ、impl 本体の
    //    終端を実際より手前で確定してしまい、本体末尾の `pub fn
    //    custom` を本体の外へ追い出してしまう。
    let forged_with_char_literal_brace =
        "impl Var { fn h() -> char { '}' } pub fn custom(&self) {} }";
    let normalized = normalize_source(forged_with_char_literal_brace);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "char リテラル '}}' を実際の中括弧と誤カウントし、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );

    // 8) 文字列リテラルの中身に `//` を含む場合: `strip_comments` 単独では
    //    `"//"` を実コメントの開始と誤認し、行末までを削って `pub fn custom` の
    //    宣言ごと消えて検出漏れになる。[`normalize_source`] は文字列リテラルを
    //    閉じクォートまで一気に消費するため、内部の `//` が行コメント判定へ
    //    渡らず、後続の `pub fn custom` を検出できる。
    let forged_with_line_comment_marker_in_string =
        "impl Var { fn s() -> &'static str { \"//\" } pub fn custom(&self) {} }";
    let normalized = normalize_source(forged_with_line_comment_marker_in_string);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "文字列リテラル中の \"//\" を実コメントと誤認し、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );
    // 対照実験（歴史的バイパスの実演）: `strip_comments` 単独では
    // `"//"` 以降（`} pub fn custom(&self) {} }` を含む）が行末まで
    // 丸ごと削られ、impl 本体の閉じ括弧が失われた不完全な入力になる
    // ため、`pub fn custom` は検出できない（誤って検出漏れになる）。
    let comments_only = strip_comments(forged_with_line_comment_marker_in_string);
    assert!(
        !comments_only.contains("pub fn custom"),
        "strip_comments 単独では文字列内の \"//\" 以降が削られないはずがない\
         （回帰テストの前提が崩れている）: {comments_only:?}"
    );
    let tokens_without_fix = tokenize_including_punctuation(&comments_only);
    let bodies_without_fix = var_impl_block_bodies(&tokens_without_fix);
    assert!(
        !bodies_without_fix
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "strip_comments 単独でも検出できてしまっている（回帰テストの前提が崩れている）: \
         {bodies_without_fix:?}"
    );

    // 9) raw 文字列（`"`／`//` を含む）・char `'"'`・ライフタイム `'static` が
    //    混在するケース。外側の raw 文字列は `#` 2 個（`r##"..."##`）で
    //    このテストソース自身を記述し、内側の合成入力に `#` 1 個の raw 文字列・
    //    char リテラル `'"'`・ライフタイム `'static` を埋め込む。
    //    いずれも `pub fn custom` の検出を妨げないことを固定する。
    let forged_raw_string_mix = r##"impl Var { fn s() -> &'static str { r#"has "quotes" and // not a comment"# } fn q() -> char { '"' } pub fn custom(&self) {} }"##;
    let normalized = normalize_source(forged_raw_string_mix);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "raw 文字列・char・ライフタイム混在ケースで\
         pub fn custom の検出を見逃した: {bodies:?}"
    );
}

/// [`var_impl_block_bodies_with_aliases_and_kind`] が trait impl
/// （`impl Trait for Var { ... }`）と inherent impl（`impl Var { ... }`）を区別し、
/// trait impl のメソッドは `pub` を伴わなくても検出することを固定する回帰テスト。
#[test]
fn var_impl_block_bodies_with_aliases_and_kind_detects_trait_impl_without_pub() {
    // 1) trait impl 経由で `pub` を書かずに宣言された `fn custom` は
    //    `is_trait_impl == true` として検出できる。
    let trait_impl = "impl SomeTrait for Var { fn custom(&self) {} }";
    let tokens = tokenize_including_punctuation(&normalize_source(trait_impl));
    let bodies = var_impl_block_bodies_with_aliases_and_kind(&tokens, &[]);
    assert_eq!(
        bodies.len(),
        1,
        "impl SomeTrait for Var ブロックを 1 件検出できていない: {bodies:?}"
    );
    let (body, is_trait_impl) = &bodies[0];
    assert!(
        *is_trait_impl,
        "impl SomeTrait for Var を trait impl として判定できていない"
    );
    assert!(
        tokens_declare_fn(body, "custom"),
        "trait impl 内の可視性修飾子なし fn custom を検出できていない: {body:?}"
    );
    // `tokens_declare_pub_fn`（`pub` 必須）ではこの trait impl のメソッド
    // を検出できないことも併せて固定する（否定ガード本体が
    // `is_trait_impl` で判定関数を使い分ける必要性の裏付け）。
    assert!(
        !tokens_declare_pub_fn(body, "custom"),
        "pub を伴わない trait impl のメソッドが tokens_declare_pub_fn で\
         誤って検出されている（本テストの前提が崩れている）: {body:?}"
    );

    // 2) inherent impl（`for` を含まない）で `pub` を伴わない `fn custom`
    //    は `is_trait_impl == false` のままであり、否定ガード本体は
    //    `tokens_declare_pub_fn` を適用するため違反として扱わない
    //    （非公開のヘルパーメソッドを誤検出しないことの固定）。
    let inherent_impl_without_pub = "impl Var { fn custom() {} }";
    let tokens = tokenize_including_punctuation(&normalize_source(inherent_impl_without_pub));
    let bodies = var_impl_block_bodies_with_aliases_and_kind(&tokens, &[]);
    assert_eq!(
        bodies.len(),
        1,
        "impl Var ブロックを 1 件検出できていない: {bodies:?}"
    );
    let (body, is_trait_impl) = &bodies[0];
    assert!(
        !*is_trait_impl,
        "for を含まない impl Var を trait impl と誤判定した"
    );
    assert!(
        !tokens_declare_pub_fn(body, "custom"),
        "pub を伴わない inherent impl のメソッドが tokens_declare_pub_fn で\
         誤って検出されている: {body:?}"
    );
}

/// `use_body`（`use` キーワード除去後・`;` 除去済みの残り。例: `crate::Var as V`・
/// `crate::{Tape, Var as V}`・`path::Var::{self as V}`）を走査し、`Var` に
/// 対する alias をすべて収集して返す（[`find_var_alias_declarations`] 専用）。
///
/// 構造保持トークン列（[`tokenize_including_punctuation`]。`{`／`}`／`:` を
/// 個別トークンとして残す）を使う（`Var::{self as V}` 判定に構造情報が必要）。
/// 検出パターンは 2 通り:
///
/// 1. 単純形（`Var as V`）: `Var` の直後が `as` なら、その次の識別子を alias
///    とする。波括弧グループ内の `Var as V` も同じ隣接パターンで一致する。
/// 2. `self` 再エクスポート形（`Var::{self as V}`）: `Var` の直後に `::`・`{` のみ
///    が続いて `self`、さらに `as` が続くなら、`self` は `Var` 自身を指す。
///    `use crate::{Var, self as X}` の `self as X` は `crate` 自身の
///    再エクスポートなので対象外（`Var` からの隣接判定が `,` で途切れる）。
///
/// `use crate::Var;`（alias なし）・`use crate::Variance as V;` は誤検出しない。
fn find_var_aliases_in_use_body(use_body: &str) -> Vec<String> {
    let tokens = tokenize_including_punctuation(use_body);
    let mut aliases = Vec::new();
    for i in 0..tokens.len() {
        if tokens[i] != "Var" {
            continue;
        }
        if tokens.get(i + 1).map(String::as_str) == Some("as")
            && let Some(alias) = tokens.get(i + 2)
        {
            aliases.push(alias.clone());
            continue;
        }
        // `Var::{self as V}` 形: "Var" の直後に ":"（"::" は 1 文字ずつ
        // 2 トークンに分解される）・"{" のみが連続して現れ、その先に
        // "self" が続く場合のみ「self が Var 自身を指す」とみなす。
        let mut j = i + 1;
        let mut reached_self = false;
        loop {
            match tokens.get(j).map(String::as_str) {
                Some(":") | Some("{") => j += 1,
                Some("self") => {
                    j += 1;
                    reached_self = true;
                    break;
                }
                _ => break,
            }
        }
        if reached_self
            && tokens.get(j).map(String::as_str) == Some("as")
            && let Some(alias) = tokens.get(j + 1)
        {
            aliases.push(alias.clone());
        }
    }
    aliases
}

/// `rest`（`type` キーワード除去後の残り。例: `V = Var;`・`V<'a> = Var<'a>;`・
/// `V = crate::Var;`・`V = crate::var::Var<'a>;`）が `Var`（パス修飾・
/// ジェネリクス適用形を含む）を指す type alias 宣言であれば、alias 名を返す
/// （[`find_var_alias_declarations`] 専用）。
///
/// - alias 名直後の generic parameter リスト（`<...>`）は山括弧の深さ追跡で
///   読み飛ばす。`type V<T = Foo> = Var<T>;` のデフォルト型引数中の `=` を
///   type alias 本体の代入演算子とみなさないため。
/// - `=` の後ろは `::` 区切りのパスセグメント列として読み、`::` 以外（`<` による
///   ジェネリクス開始・`;`・入力終端）に達したら打ち切る。最終セグメントが
///   `Var` なら alias とみなす（`crate::Var`・`self::Var`・先頭 `::` の絶対パス
///   を含む）。パス自体の妥当性は検証せず、名前一致のみで判定する。
fn type_alias_target_is_var(rest: &str) -> Option<String> {
    let tokens = tokenize_including_punctuation(rest);
    let alias_name = tokens.first()?.clone();
    let mut i = 1usize;
    let mut angle_depth = 0i32;
    while i < tokens.len() {
        match tokens[i].as_str() {
            "<" => angle_depth += 1,
            ">" => angle_depth = (angle_depth - 1).max(0),
            "=" if angle_depth == 0 => break,
            _ => {}
        }
        i += 1;
    }
    if tokens.get(i).map(String::as_str) != Some("=") {
        return None;
    }
    // `=` の直後から `::` 区切りのパスセグメント列を読み進め、最終
    // セグメント（`::` の後続が続かない直前のセグメント）を得る。
    let mut j = i + 1;
    // 絶対パス（`type V = ::fandhe_ai_autodiff::Var;`）の先頭 `::`（`:` `:` の
    // 2 トークン）を読み飛ばす。読み飛ばさないと先頭の `:` をセグメントとみなして
    // 直後に打ち切り、alias を見逃す。
    if tokens.get(j).map(String::as_str) == Some(":")
        && tokens.get(j + 1).map(String::as_str) == Some(":")
    {
        j += 2;
    }
    let mut last_segment: Option<&str> = None;
    while let Some(segment) = tokens.get(j).map(String::as_str) {
        if segment == "::" {
            // 単独の `::` トークンは現れない（tokenize_including_
            // punctuation は `:` を 1 文字ずつ 2 トークンに分解する）
            // ため到達しないが、将来のトークナイザ変更に対する保険と
            // して残す。
            j += 1;
            continue;
        }
        last_segment = Some(segment);
        j += 1;
        // `:` `:`（`::` 区切り）が続く場合のみ次のセグメントへ進む。
        if tokens.get(j).map(String::as_str) == Some(":")
            && tokens.get(j + 1).map(String::as_str) == Some(":")
        {
            j += 2;
            continue;
        }
        break;
    }
    if last_segment == Some("Var") {
        Some(alias_name)
    } else {
        None
    }
}

/// `content`（[`normalize_source`] 済みの入力を想定）中に宣言された `Var` 型への
/// alias 名をすべて収集して返す（`autodiff_src_does_not_alias_var`・
/// [`var_impl_block_bodies_with_aliases`] の呼び出し元専用）。
/// impl ヘッダに文字どおり `Var` トークンがある場合だけ本体を検査する
/// 否定ガードは、`use crate::Var as V;` のような alias をすり抜けるため。
///
/// 検出対象:
/// - `use ... Var as X;`（`crate::`／`super::`／`self::`／`crate::var::Var`
///   等パス不問。`use crate::{Var as X, …}` のような波括弧グループ内の
///   `Var as X` も対象——[`find_var_aliases_in_use_body`] 参照）
/// - `type X = Var...;`／`type X<...> = Var...;`
/// - `pub use ... Var as X;`（`strip_visibility_prefix` で可視性修飾を
///   読み飛ばしてから判定するため、`pub`／`pub(crate)` 等いずれも対象）
///
/// ネストした `mod x { ... }` の内部も再帰的に走査する
/// （[`split_top_level_statements`] は `mod` ブロックを波括弧ごと 1
/// ステートメントとして返すため、`mod` キーワード除去後の残りから本体
/// `{...}` を切り出して再帰する）。
fn find_var_alias_declarations(content: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    for statement in split_top_level_statements(content) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        if let Some(use_body) = strip_keyword_prefix(after_visibility, "use") {
            aliases.extend(find_var_aliases_in_use_body(use_body));
        } else if let Some(type_rest) = strip_keyword_prefix(after_visibility, "type")
            && let Some(alias) = type_alias_target_is_var(type_rest)
        {
            aliases.push(alias);
        }
        // ブロックスコープ（`fn`／`const`／`static`／`impl`／`trait`／`mod` 等、
        // 本体に `{...}` を持つ任意のステートメント）は種類を限定せず再帰走査する
        // （`fn` 本体・`impl` 本体に隠された alias 宣言を見逃さないため）。
        // 最初の top-level `{` から最後の `}` までを本体として切り出す。
        // `use crate::{...}` は二重に走査されうるが、alias 収集は冪等で実害はない。
        if let (Some(brace_start), Some(brace_end)) =
            (after_visibility.find('{'), after_visibility.rfind('}'))
            && brace_end > brace_start
        {
            aliases.extend(find_var_alias_declarations(
                &after_visibility[brace_start + 1..brace_end],
            ));
        }
    }
    aliases
}

/// `crates/autodiff/src/` 配下のいずれの `.rs` ファイルにも `Var` 型への alias
/// （`use ... Var as X`／`type X = Var...;`。可視性修飾・`mod` 内ネスト・
/// 波括弧グループ import を含む）が存在しないことを固定する。
///
/// [`autodiff_src_does_not_declare_pub_fn_custom_on_var`] の否定ガードは
/// 文字どおりの `Var` トークンのみを見るため、alias 経由の `impl V { pub fn
/// custom() {} }` を取りこぼす。alias import 自体を src 全体で fail-closed に
/// 禁止して塞ぐ（[`var_impl_block_bodies_with_aliases`] の同一ファイル内
/// alias 名の考慮と合わせた二重の対策）。
#[test]
fn autodiff_src_does_not_alias_var() {
    let src_dir = autodiff_crate_root().join("src");
    let mut violations: Vec<String> = Vec::new();
    visit_rs_files(&src_dir, &mut |path, content| {
        let normalized = normalize_source(content);
        for alias in find_var_alias_declarations(&normalized) {
            violations.push(format!("{}: Var の alias `{alias}`", path.display()));
        }
    });
    assert!(
        violations.is_empty(),
        "crates/autodiff/src 配下に Var 型への import alias／type alias が見つかった\
         （否定ガード `autodiff_src_does_not_declare_pub_fn_custom_on_var` の alias 経由\
         迂回を防ぐため、本ファイルでは Var の alias を作らない設計とする）: {violations:?}"
    );
}

/// [`find_var_alias_declarations`] の単体テスト（合成入力）。
/// `use crate::Var as V;`・`use crate::{Tape, Var as V};`・
/// `type V = Var;`・`mod inner { use super::Var as W; }` を alias として
/// 検出し、`use crate::Var;`（alias なし）・`use crate::Variance as V;`
/// （`Var` とは異なる識別子）はいずれも検出しないことを固定する。
#[test]
fn find_var_alias_declarations_detects_use_and_type_aliases() {
    let simple_use_alias = normalize_source("use crate::Var as V;");
    assert_eq!(
        find_var_alias_declarations(&simple_use_alias),
        vec!["V".to_string()],
        "use crate::Var as V; の alias V を検出できていない"
    );

    let grouped_use_alias = normalize_source("use crate::{Tape, Var as V};");
    assert_eq!(
        find_var_alias_declarations(&grouped_use_alias),
        vec!["V".to_string()],
        "use crate::{{Tape, Var as V}}; の alias V を検出できていない"
    );

    let type_alias = normalize_source("type V = Var;");
    assert_eq!(
        find_var_alias_declarations(&type_alias),
        vec!["V".to_string()],
        "type V = Var; の alias V を検出できていない"
    );

    let nested_mod_alias = normalize_source("mod inner { use super::Var as W; }");
    assert_eq!(
        find_var_alias_declarations(&nested_mod_alias),
        vec!["W".to_string()],
        "mod inner {{ use super::Var as W; }} の alias W を検出できていない"
    );

    let no_alias = normalize_source("use crate::Var;");
    assert!(
        find_var_alias_declarations(&no_alias).is_empty(),
        "alias を伴わない use crate::Var; を誤って alias 宣言として検出した"
    );

    let different_type = normalize_source("use crate::Variance as V;");
    assert!(
        find_var_alias_declarations(&different_type).is_empty(),
        "Var とは異なる識別子 Variance の alias 宣言を誤って Var の alias として検出した"
    );
}

/// [`type_alias_target_is_var`] がパス修飾された `Var`（`crate::Var`・
/// `crate::var::Var<'a>`・`self::Var`）を検出することを固定する回帰テスト。
/// パス修飾なしの `type X = Var;` は
/// [`find_var_alias_declarations_detects_use_and_type_aliases`] が固定済み。
#[test]
fn find_var_alias_declarations_detects_path_qualified_type_aliases() {
    let crate_qualified = normalize_source("type X = crate::Var;");
    assert_eq!(
        find_var_alias_declarations(&crate_qualified),
        vec!["X".to_string()],
        "type X = crate::Var; の alias X を検出できていない"
    );

    let module_and_generic_qualified = normalize_source("type X = crate::var::Var<'a>;");
    assert_eq!(
        find_var_alias_declarations(&module_and_generic_qualified),
        vec!["X".to_string()],
        "type X = crate::var::Var<'a>; の alias X を検出できていない"
    );

    let self_qualified = normalize_source("type X = self::Var;");
    assert_eq!(
        find_var_alias_declarations(&self_qualified),
        vec!["X".to_string()],
        "type X = self::Var; の alias X を検出できていない"
    );

    let absolute_path = normalize_source("type X = ::fandhe_ai_autodiff::Var;");
    assert_eq!(
        find_var_alias_declarations(&absolute_path),
        vec!["X".to_string()],
        "type X = ::fandhe_ai_autodiff::Var; の alias X を検出できていない"
    );

    let absolute_bare = normalize_source("pub(crate) type X<'a> = ::Var<'a>;");
    assert_eq!(
        find_var_alias_declarations(&absolute_bare),
        vec!["X".to_string()],
        "type X<'a> = ::Var<'a>; の alias X を検出できていない"
    );

    // 絶対パス alias 経由の `impl X { pub fn custom }` も alias 対応の
    // impl 走査で検出されること（alias 禁止ガードと impl 走査の両層）。
    let absolute_impl =
        normalize_source("type X = ::fandhe_ai_autodiff::Var;\nimpl X { pub fn custom(&self) {} }");
    let aliases = find_var_alias_declarations(&absolute_impl);
    let tokens = tokenize_including_punctuation(&absolute_impl);
    assert!(
        var_impl_block_bodies_with_aliases(&tokens, &aliases)
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "絶対パス alias 経由の impl X {{ pub fn custom }} を検出できていない"
    );

    // 対照実験: パスの最終セグメントが `Var` 以外なら検出しない
    // （`crate::Variance` は `Var` とは異なる識別子）。
    let path_qualified_different_type = normalize_source("type X = crate::Variance;");
    assert!(
        find_var_alias_declarations(&path_qualified_different_type).is_empty(),
        "crate::Variance を誤って Var の alias として検出した"
    );
}

/// [`find_var_alias_declarations`] が `mod` 以外のブロックスコープ（`fn` 本体・
/// `impl` 本体等）の中に隠された alias 宣言も検出することを固定する回帰テスト。
#[test]
fn find_var_alias_declarations_detects_alias_inside_fn_body() {
    let alias_inside_fn =
        normalize_source("fn f() { use crate::Var as V; impl V { pub fn custom() {} } }");
    assert_eq!(
        find_var_alias_declarations(&alias_inside_fn),
        vec!["V".to_string()],
        "fn f() {{ use crate::Var as V; impl V {{ pub fn custom() {{}} }} }} の\
         alias V を検出できていない"
    );

    // 上記に加えて、alias 経由の impl（`impl V { pub fn custom() {} }`）
    // 自体も var_impl_block_bodies_with_aliases_and_kind との組み合わせ
    // で検出できることを確認する（本テストは alias 収集単体の固定だが、
    // 実運用パイプラインとの整合を裏付けるために合わせて検証する）。
    let tokens = tokenize_including_punctuation(&alias_inside_fn);
    let aliases = find_var_alias_declarations(&alias_inside_fn);
    let bodies = var_impl_block_bodies_with_aliases_and_kind(&tokens, &aliases);
    assert!(
        bodies
            .iter()
            .any(|(body, _is_trait_impl)| tokens_declare_pub_fn(body, "custom")),
        "fn 本体内の alias 経由 impl V {{ pub fn custom() {{}} }} を検出できていない: \
         {bodies:?}"
    );
}

/// [`find_var_aliases_in_use_body`] が `Var::{self as V}` を alias として検出し、
/// `Var` と無関係な兄弟項目の `self as X`（`use crate::{Var, self as X}` の
/// `self` は `crate` モジュール自身を指し `Var` の alias ではない）を
/// 誤検出しないことを固定する回帰テスト。
#[test]
fn find_var_aliases_in_use_body_detects_self_as_form() {
    let self_as_form = "path::Var::{self as V}";
    assert_eq!(
        find_var_aliases_in_use_body(self_as_form),
        vec!["V".to_string()],
        "path::Var::{{self as V}} の alias V を検出できていない"
    );

    // 対照実験: `Var` の直後が `,` で途切れる場合、後続の `self as X` は
    // `Var` とは無関係な兄弟項目（`crate` モジュール自身の再エクスポート）
    // であり alias として検出してはならない。
    let unrelated_self_as = "crate::{Var, self as X}";
    assert!(
        find_var_aliases_in_use_body(unrelated_self_as).is_empty(),
        "crate::{{Var, self as X}} の self as X を誤って Var の alias として検出した: \
         {:?}",
        find_var_aliases_in_use_body(unrelated_self_as)
    );

    // 単純形（`Var as V`）は引き続き検出できる（回帰確認）。
    let simple_form = "crate::Var as V";
    assert_eq!(
        find_var_aliases_in_use_body(simple_form),
        vec!["V".to_string()],
        "crate::Var as V の alias V を検出できていない"
    );
}

/// [`var_impl_block_bodies_with_aliases`] が、同一ファイル内で検出済みの
/// `Var` alias 名（[`find_var_alias_declarations`] の出力）をヘッダー判定に使い、
/// `use crate::Var as V; impl V<'_> { pub fn custom() {} }` のように alias 経由で
/// 書かれた impl ブロックも検出できることを固定する。
#[test]
fn var_impl_block_bodies_with_aliases_detects_impl_via_use_alias() {
    let forged_alias_impl = "use crate::Var as V; impl V<'_> { pub fn custom() {} }";
    let normalized = normalize_source(forged_alias_impl);
    let aliases = find_var_alias_declarations(&normalized);
    assert_eq!(
        aliases,
        vec!["V".to_string()],
        "use crate::Var as V; から alias V を検出できていない"
    );

    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies_with_aliases(&tokens, &aliases);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "alias V 経由の impl V {{ pub fn custom() {{}} }} を検出できていない: {bodies:?}"
    );

    // 対照実験: alias 名を渡さない従来版（`var_impl_block_bodies`）では
    // ヘッダーに文字どおりの `Var` トークンが無いため検出できない
    // （alias 未考慮の死角が実在することの裏付け）。
    let bodies_without_aliases = var_impl_block_bodies(&tokens);
    assert!(
        !bodies_without_aliases
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "alias 名を考慮しない従来版が検出できてしまっている（回帰テストの前提が崩れている）: \
         {bodies_without_aliases:?}"
    );
}

/// [`var_impl_block_bodies`] のヘッダー走査が、where 節内の const ジェネリクス式
/// （`[(); { N }]` のような `[`／`]` の中に `{`／`}` を含む構造）を読み飛ばし、
/// 実際の impl 本体を取りこぼさないことを固定する回帰テスト。最初の `{` を
/// 本体開始とみなすと、where 節内の `{` で走査を早期終了して本体末尾の
/// `pub fn custom` を見逃す。
#[test]
fn var_impl_block_bodies_handles_where_clause_const_generic_block() {
    let forged_where_const_block =
        "impl<const N: usize> Var where [(); { N }]: Sized { pub fn custom() {} }";
    let normalized = normalize_source(forged_where_const_block);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert_eq!(
        bodies.len(),
        1,
        "where 節内に const ジェネリクス式（[(); {{ N }}]）を持つ impl Var ブロックを\
         1 件検出できていない: {bodies:?}"
    );
    assert!(
        tokens_declare_pub_fn(&bodies[0], "custom"),
        "where 節内の const ブロックの {{ を本体開始と誤認し、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );

    // 同様に `(...)`（括弧）の深さもヘッダー走査中に追跡する必要がある
    // ことの確認: where 節に関数ポインタ型の引数リスト（`(...)`）を含む
    // ケースでも本体開始 `{` を正しく特定できる。
    let forged_where_fn_pointer_bound =
        "impl Var where fn(usize) -> usize: Sized { pub fn custom() {} }";
    let normalized = normalize_source(forged_where_fn_pointer_bound);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert_eq!(
        bodies.len(),
        1,
        "where 節内に関数ポインタ型境界を持つ impl Var ブロックを 1 件検出できていない: \
         {bodies:?}"
    );
    assert!(
        tokens_declare_pub_fn(&bodies[0], "custom"),
        "where 節内の関数ポインタ型境界の括弧を誤って扱い、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );
}

/// [`var_impl_block_bodies`] のヘッダー走査が、const ジェネリクスパラメータの
/// 既定値式に含まれる比較演算子由来の `>`（`{ 3 > 2 }` 等）を山括弧の閉じと
/// 誤認しないことを固定する回帰テスト。誤認すると走査位置がジェネリクス
/// リスト終端より手前に残り、2 個目の既定値式の `{` を本体開始と取り違えて
/// ヘッダー走査を打ち切り、実際の本体（`pub fn custom` を含む）を取りこぼす。
#[test]
fn var_impl_block_bodies_handles_const_generic_default_value_comparison() {
    let forged_const_generic_comparison =
        "impl<const B: bool = { 3 > 2 }, const N: usize = { 1 }> Var { pub fn custom() {} }";
    let normalized = normalize_source(forged_const_generic_comparison);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert_eq!(
        bodies.len(),
        1,
        "const ジェネリクス既定値式の比較演算子由来の `>` を含む impl Var ブロックを\
         1 件検出できていない: {bodies:?}"
    );
    assert!(
        tokens_declare_pub_fn(&bodies[0], "custom"),
        "const ジェネリクス既定値式内の `>` を山括弧の閉じと誤認し、\
         2 個目の既定値式の {{ を本体開始と誤認して pub fn custom の検出を\
         見逃した: {bodies:?}"
    );
}

/// [`normalize_source`] 自体の単体テスト（本番パイプライン経由の固定に加え、
/// 正規化そのものの性質を直接固定する）。
#[test]
fn normalize_source_handles_all_literal_forms() {
    // 行コメント・ブロックコメント（ネスト対応）は空白へ置換される。
    let with_comments = "let a = 1; // trailing\n/* outer /* inner */ still comment */let b = 2;";
    let normalized = normalize_source(with_comments);
    assert!(!normalized.contains("trailing"));
    assert!(!normalized.contains("still comment"));
    assert!(normalized.contains("let a = 1;"));
    assert!(normalized.contains("let b = 2;"));

    // 通常文字列: エスケープシーケンスを含んでいても閉じクォートを
    // 正しく検出し、中身は空白化されるが開始・終了のクォートは残る。
    let with_string = r#"let s = "a\"b // not a comment"; let t = 1;"#;
    let normalized = normalize_source(with_string);
    assert!(normalized.contains("let t = 1;"));
    assert!(!normalized.contains("not a comment"));
    // クォート自体は保持される（`skip_fn_declaration_qualifiers` の
    // ABI 文字列リテラル判定との整合のため）。
    let quote_count = normalized.chars().filter(|&c| c == '"').count();
    assert_eq!(
        quote_count, 2,
        "開始・終了のクォートが保持されていない: {normalized:?}"
    );

    // raw 文字列（`#` の個数が異なる場合も終端を正しく判定する）。
    let with_raw_string =
        r###"let s = r##"contains "one hash" -> "# still inside"##; let t = 2;"###;
    let normalized = normalize_source(with_raw_string);
    assert!(normalized.contains("let t = 2;"));
    assert!(!normalized.contains("still inside"));

    // バイト文字列・バイト char。
    let with_byte_literals = r#"let b = b"raw // bytes"; let c = b'\n'; let d = 1;"#;
    let normalized = normalize_source(with_byte_literals);
    assert!(normalized.contains("let d = 1;"));
    assert!(!normalized.contains("raw // bytes"));

    // raw バイト文字列。
    let with_raw_byte_string = r##"let b = br#"raw "// bytes"#; let d = 1;"##;
    let normalized = normalize_source(with_raw_byte_string);
    assert!(normalized.contains("let d = 1;"));
    assert!(!normalized.contains("bytes"));

    // char リテラルと識別子途中の `r`／`b`（`for`／`bar` 等）を混同
    // しない: raw 文字列・バイト文字列の接頭辞判定は「直前が識別子構成
    // 文字でない」場合に限る。
    let with_ident_r_and_b = "for bar in 0..1 { let r = 1; let b = 2; }";
    let normalized = normalize_source(with_ident_r_and_b);
    assert_eq!(normalized, with_ident_r_and_b);

    // ライフタイムと char リテラルの判別。
    let with_lifetime_and_char =
        "fn f<'a>(c: char) -> &'a str { if c == '\\'' { \"q\" } else { \"n\" } }";
    let normalized = normalize_source(with_lifetime_and_char);
    assert!(
        normalized.contains("'a"),
        "ライフタイムが保持されていない: {normalized:?}"
    );

    // unicode escape char リテラル（`'\u{7b}'` は `{` を表す）の中身が
    // 空白化され、実際の中括弧深さ追跡を誤らせないことを確認する。
    let with_unicode_escape_char =
        "impl Var { fn h() -> char { '\\u{7b}' } pub fn custom(&self) {} }";
    let normalized = normalize_source(with_unicode_escape_char);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "unicode escape char リテラル中の {{ を実際の中括弧と誤カウントし、\
         pub fn custom の検出を見逃した: {bodies:?}"
    );

    // C 文字列（`c"..."`）: 中身は通常文字列と同様に空白化されるが、
    // 開始・終了のクォートと `c` 接頭辞は保持される。
    let with_c_string = r#"let s = c"raw // not a comment"; let t = 3;"#;
    let normalized = normalize_source(with_c_string);
    assert!(normalized.contains("let t = 3;"));
    assert!(!normalized.contains("not a comment"));
    assert!(
        normalized.contains("c\""),
        "C 文字列の `c` 接頭辞が保持されていない: {normalized:?}"
    );

    // raw C 文字列（`cr#"..."#`）: 内部に `"`／`//` を含んでいても、単一の
    // raw リテラルとして消費され後続のソースを飲み込まない。`c` の直後の `r` を
    // 識別子継続とみなすと内部の `"` が偽の通常文字列を開き、`pub fn custom` を隠す。
    let forged_raw_c_string = r####"impl Var { fn s() -> &'static [u8] { cr#"has "quotes" and // not a comment"# } pub fn custom(&self) {} }"####;
    let normalized = normalize_source(forged_raw_c_string);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies(&tokens);
    assert!(
        bodies
            .iter()
            .any(|body| tokens_declare_pub_fn(body, "custom")),
        "raw C 文字列（cr#\"...\"#）中の \"／// を実際の文字列・コメント境界と\
         誤認し、pub fn custom の検出を見逃した: {bodies:?}"
    );

    // 識別子途中の `c`（`abc"..."` の `c`）は C 文字列の接頭辞と
    // 誤認しない（`prev_is_ident` 判定の回帰確認）。
    let with_ident_c = "let abc = 1; let d = 2;";
    let normalized = normalize_source(with_ident_c);
    assert_eq!(normalized, with_ident_c);
}

/// [`normalize_source`] のエスケープされた閉じクォート（`'\''`）の後続トークン
/// 復元を、本番経路（`normalize_source` → `tokenize_including_punctuation` →
/// `var_impl_block_bodies_with_aliases_and_kind`）で固定する回帰テスト。
/// エスケープ本体の先頭 1 文字を閉じクォートと誤認すると、`('\'','"')` の直後の
/// `"` を文字列の開始と取り違えて後続コード（`impl CustomExt for Var { fn
/// custom(&self) {} }` 等）を呑み込み、否定ガードの検出漏れを招く。
/// `b'\''`（バイト char 版）も同型の迂回経路として併せて固定する。
#[test]
fn normalize_source_recovers_tokens_after_escaped_quote_char_literal() {
    let forged_via_char_literal = "const Q: (char, char) = ('\\'','\"'); \
         impl CustomExt for Var { fn custom(&self) {} } const S: &str = \"\";";
    let normalized = normalize_source(forged_via_char_literal);
    let tokens = tokenize_including_punctuation(&normalized);
    let bodies = var_impl_block_bodies_with_aliases_and_kind(&tokens, &[]);
    assert!(
        bodies
            .iter()
            .any(|(body, _is_trait_impl)| tokens_declare_fn(body, "custom")),
        "`'\\''`（エスケープされた閉じクォート）直後の `('\\'','\"')` の `\"` を\
         文字列リテラル開始と誤認識し、後続の impl CustomExt ブロック内の\
         fn custom を検出できなかった: normalized={normalized:?}, bodies={bodies:?}"
    );

    // バイト char 版（`b'\''`）も同型の迂回経路として固定する。
    let forged_via_byte_char_literal = "const Q: (u8, char) = (b'\\'','\"'); \
         impl CustomExt for Var { fn custom(&self) {} } const S: &str = \"\";";
    let normalized_byte = normalize_source(forged_via_byte_char_literal);
    let tokens_byte = tokenize_including_punctuation(&normalized_byte);
    let bodies_byte = var_impl_block_bodies_with_aliases_and_kind(&tokens_byte, &[]);
    assert!(
        bodies_byte
            .iter()
            .any(|(body, _is_trait_impl)| tokens_declare_fn(body, "custom")),
        "`b'\\''`（エスケープされた閉じクォートを含むバイト char リテラル）\
         直後の後続コードを誤って呑み込み、fn custom の検出を見逃した: \
         normalized={normalized_byte:?}, bodies={bodies_byte:?}"
    );
}

/// 過去に指摘されたバイパスシナリオ（ジェネリクス／where 節側の偽装トークン・
/// 複数行または可視性付き alias・タブ区切りやコメント挟み込みの alias・
/// `pub use`／`pub(crate) use` 等の可視性修飾付き alias import）を検出できる
/// ことを固定する回帰テスト。
#[test]
fn architecture_boundary_bypass_scenarios_are_detected() {
    // 1) supertrait 自体を削除し、ジェネリクス仮引数名・where 節側に
    //    Send／Sync／'static を偽装したヘッダーからは境界が抽出されない
    //    （＝呼び出し側で「必須境界が見つからない」として fail する）。
    let forged_header =
        "pub trait CustomFunction<Send, Sync, T> where T: 'static {\n    fn forward(&self);\n}\n";
    let bounds = extract_supertrait_bound_tokens(forged_header, "CustomFunction");
    assert!(
        bounds.is_empty(),
        "偽装ヘッダーから supertrait 境界が抽出されてしまった: {bounds:?}"
    );

    // 2) 複数行の波括弧 use エイリアスが 1 ステートメントとして結合され、
    //    トークン化した識別子列に `as` トークンが含まれる。
    let forged_use = "use crate::{\n    BackendOps as Tensor,\n};\n";
    let statements = split_top_level_statements(forged_use);
    assert_eq!(
        statements.len(),
        1,
        "複数行 use 文が 1 文として結合されていない: {statements:?}"
    );
    assert!(statements[0].starts_with("use "));
    assert!(
        extract_identifier_tokens(&statements[0])
            .iter()
            .any(|token| token == "as")
    );

    // 3) 可視性修飾付き type alias（`pub type ...`）も `type ` 始まりと
    //    同一視して検出される。
    let forged_type = "pub type Tensor = BackendOps;\n";
    for statement in split_top_level_statements(forged_type) {
        let after_vis = strip_visibility_prefix(&statement);
        assert!(
            after_vis.starts_with("type "),
            "pub type を検出できていない: {after_vis}"
        );
        assert!(contains_identifier(after_vis, "BackendOps"));
    }

    // 4) タブ区切り alias: `" as "`（前後半角スペース固定）の文字列一致では
    //    見逃すが、トークン化すれば `as` が独立した識別子として抽出される。
    let forged_use_tab = "use crate::BackendOps\tas\tTensor;\n";
    for statement in split_top_level_statements(forged_use_tab) {
        let after_vis = strip_visibility_prefix(&statement);
        assert!(after_vis.starts_with("use "));
        assert!(
            !after_vis.contains(" as "),
            "このシナリオは前後スペース固定の文字列一致では検出できないことの前提確認"
        );
        assert!(
            extract_identifier_tokens(after_vis)
                .iter()
                .any(|token| token == "as"),
            "タブ区切り alias の as トークンを検出できていない: {after_vis}"
        );
    }

    // 5) コメント挟み込み alias: `as` の直後に空白なしでブロックコメントが
    //    続いても、トークン化すれば `" as "` 一致の見逃しに影響されない。
    let forged_use_comment = "use crate::BackendOps as/* alias */Tensor;\n";
    for statement in split_top_level_statements(forged_use_comment) {
        let after_vis = strip_visibility_prefix(&statement);
        assert!(after_vis.starts_with("use "));
        assert!(
            !after_vis.contains(" as "),
            "このシナリオは前後スペース固定の文字列一致では検出できないことの前提確認"
        );
        assert!(
            extract_identifier_tokens(after_vis)
                .iter()
                .any(|token| token == "as"),
            "コメント挟み込み alias の as トークンを検出できていない: {after_vis}"
        );
    }

    // 6) 可視性修飾付き alias import（`pub use`・`pub(crate) use`）:
    //    `strip_visibility_prefix` を先に適用すればどちらも `use ` 始まりとして
    //    検出対象になる。
    for forged_pub_use in [
        "pub use crate::BackendOps as Tensor;\n",
        "pub(crate) use crate::BackendOps as Tensor;\n",
    ] {
        for statement in split_top_level_statements(forged_pub_use) {
            let after_vis = strip_visibility_prefix(&statement);
            assert!(
                after_vis.starts_with("use "),
                "可視性修飾付き use 文を検出できていない: {statement} -> {after_vis}"
            );
            assert!(
                extract_identifier_tokens(after_vis)
                    .iter()
                    .any(|token| token == "as"),
                "可視性修飾付き alias import の as トークンを検出できていない: {after_vis}"
            );
        }
    }

    // 7) 改行を挟んだ `pub fn custom(` 宣言: 固定文字列一致では見逃すが、
    //    `declares_pub_fn` はトークン列の連続一致で検出する。
    assert!(
        declares_pub_fn("pub\nfn custom(&self) {}", "custom"),
        "改行を挟んだ pub fn custom( 宣言を検出できていない"
    );
    assert!(
        declares_pub_fn("pub\n    fn\ncustom<'t>(&self) {}", "custom"),
        "改行を挟んだジェネリクス付き pub fn custom< 宣言を検出できていない"
    );
    assert!(
        !declares_pub_fn("pub fn custom_foo(&self) {}", "custom"),
        "custom_foo のような無関係な関数名を誤検出してはならない"
    );
    assert!(
        !declares_pub_fn("pub(crate) fn custom(&self) {}", "custom"),
        "pub(crate) fn custom はスコープ付き可視性のため対象外（旧実装と同じ扱い）"
    );
    assert!(
        declares_pub_fn("pub unsafe fn custom(&self) {}", "custom"),
        "pub unsafe fn custom 宣言を検出できていない"
    );
    assert!(
        declares_pub_fn("pub const fn custom() {}", "custom"),
        "pub const fn custom 宣言を検出できていない"
    );
    // 7b) `extern`（ABI 文字列リテラル付き・なし双方）を挟んだ宣言も検出する。
    //     `fn` 直前に `extern` が残ると一致に失敗するため、修飾子として読み飛ばす。
    assert!(
        declares_pub_fn("pub extern \"C\" fn custom() {}", "custom"),
        "ABI 文字列リテラル付き pub extern \"C\" fn custom 宣言を検出できていない"
    );
    assert!(
        declares_pub_fn("pub unsafe extern \"C\" fn custom() {}", "custom"),
        "pub unsafe extern \"C\" fn custom（修飾子併記）宣言を検出できていない"
    );
    assert!(
        declares_pub_fn("pub extern fn custom() {}", "custom"),
        "ABI 文字列リテラルなし pub extern fn custom 宣言を検出できていない"
    );

    // 8) 同名別型によるシグネチャ混入: `struct Tensor(BackendOps);` のような
    //    ローカル定義をトークン列の連続一致で検出する。ステートメント先頭一致
    //    では見逃す属性行付き・`struct`/`Tensor` 間に改行を挟むケースも対象にする。
    for forged_wrapper in [
        "pub struct Tensor(BackendOps);\n",
        "#[derive(Debug)]\npub struct Tensor(BackendOps);\n",
        "pub struct\nTensor(BackendOps);\n",
        "enum Tensor { Wrapped(BackendOps) }\n",
    ] {
        let tokens = tokenize_including_punctuation(forged_wrapper);
        assert!(
            tokens
                .windows(2)
                .any(|w| (w[0] == "struct" || w[0] == "enum") && w[1] == "Tensor"),
            "ローカル Tensor 型定義をトークン列で検出できていない: {forged_wrapper}"
        );
    }

    // 9) import 元の完全パス検査: `Tensor` を import する use 文の完全パスが
    //    `fandhe_ai_tensor_core::Tensor` と異なる場合（別クレート・
    //    再エクスポート経由）はトークン列が一致しない。
    let forged_other_crate_import = "use some_other_crate::Tensor;\n";
    for statement in split_top_level_statements(forged_other_crate_import) {
        let after_vis = strip_visibility_prefix(&statement);
        let use_body = after_vis
            .strip_prefix("use ")
            .expect("use 文の前提が崩れている");
        let use_tokens = extract_identifier_tokens(use_body);
        assert_ne!(
            use_tokens,
            vec!["fandhe_ai_tensor_core".to_string(), "Tensor".to_string()],
            "別クレート由来の Tensor import が誤って正規 import と一致してしまっている: \
             {use_body}"
        );
    }

    // 10) `strip_keyword_prefix` は `use`／`type` の直後に改行が来る有効な
    //     Rust 記法も検出する（半角スペース 1 個固定の `starts_with` では
    //     `use\ncrate::...`・`type\nTensor = ...` を見逃す）。
    assert_eq!(
        strip_keyword_prefix("use\ncrate::BackendOps as Tensor;", "use"),
        Some("crate::BackendOps as Tensor;")
    );
    assert_eq!(
        strip_keyword_prefix("type\nTensor = BackendOps;", "type"),
        Some("Tensor = BackendOps;")
    );
    // `used`／`typeof` のような無関係な識別子には一致しない。
    assert_eq!(strip_keyword_prefix("used_value = 1;", "use"), None);
    assert_eq!(strip_keyword_prefix("typeof_value = 1;", "type"), None);

    // 11) [`normalize_source`] はブロックコメント（ネスト対応）を除去するため、
    //     実定義より前に置かれた偽トレイト定義（ブロックコメント内）は
    //     `extract_trait_body`／`extract_supertrait_bound_tokens` の走査対象から外れる。
    let forged_comment_then_real = "/* pub trait CustomFunction { fn evil(&self); } */\n\
         pub trait CustomFunction: Send + Sync + 'static {\n    fn forward(&self);\n}\n";
    let normalized = normalize_source(forged_comment_then_real);
    assert!(
        !normalized.contains("evil"),
        "ブロックコメント内の偽トレイト定義が除去されていない: {normalized}"
    );
    let bounds = extract_supertrait_bound_tokens(&normalized, "CustomFunction");
    assert!(
        bounds.iter().any(|b| b == "Send")
            && bounds.iter().any(|b| b == "Sync")
            && bounds.iter().any(|b| b == "'static"),
        "ブロックコメント除去後は実定義の supertrait 境界を正しく抽出できるはず: {bounds:?}"
    );
    let body = extract_trait_body(&normalized, "CustomFunction");
    assert!(
        !body.contains("evil") && body.contains("forward"),
        "抽出したトレイト本体が実定義（forward のみ）ではなく偽定義（evil）を含んでいる: {body}"
    );

    // 11b) 文字列リテラルの中身に偽トレイト定義を埋め込み、実定義より前に置く
    //      場合。`strip_comments` はコメントしか除去しないため、
    //      `content.find("pub trait CustomFunction")` が偽定義を最初の一致として
    //      拾い、実定義の検査を素通りできてしまう。[`normalize_source`] は
    //      文字列リテラルの中身を空白化するため、偽装テキストが走査対象から消える。
    let forged_fake_trait_in_string = "const S: &str = \"pub trait CustomFunction { fn evil(&self); }\";\n\
         pub trait CustomFunction: Send + Sync + 'static {\n    fn forward(&self);\n}\n";
    let normalized = normalize_source(forged_fake_trait_in_string);
    let bounds = extract_supertrait_bound_tokens(&normalized, "CustomFunction");
    assert!(
        bounds.iter().any(|b| b == "Send")
            && bounds.iter().any(|b| b == "Sync")
            && bounds.iter().any(|b| b == "'static"),
        "文字列リテラル内の偽トレイト定義を実定義と誤って抽出している（境界抽出が空か\
         偽定義由来のはず）: {bounds:?}"
    );
    let body = extract_trait_body(&normalized, "CustomFunction");
    assert!(
        !body.contains("evil") && body.contains("forward"),
        "抽出したトレイト本体が実定義（forward のみ）ではなく文字列内の偽定義（evil）を\
         含んでいる: {body}"
    );
    // 対照: コメント除去のみでは文字列の中身が残るため、`content.find` は
    // 文字列内の偽定義を最初の一致として拾う。
    let comments_only = strip_comments(forged_fake_trait_in_string);
    let bounds_without_fix = extract_supertrait_bound_tokens(&comments_only, "CustomFunction");
    assert!(
        bounds_without_fix.is_empty(),
        "strip_comments 単独では文字列内の偽定義（supertrait 境界を持たない）が\
         最初の一致として抽出され、境界抽出は空になるはず（回帰テストの前提が崩れている）: \
         {bounds_without_fix:?}"
    );

    // 12) `type Tensor = <denylist 外の型>;` のようなローカル型エイリアスも、
    //     右辺が denylist に一致しなくても構造的に検出される。
    for forged_type_alias in [
        "type Tensor = SomeUnlistedType;\n",
        "pub type Tensor = SomeUnlistedType;\n",
        "type\nTensor = SomeUnlistedType;\n",
    ] {
        let tokens = tokenize_including_punctuation(forged_type_alias);
        assert!(
            tokens
                .windows(2)
                .any(|w| (w[0] == "struct" || w[0] == "enum" || w[0] == "type") && w[1] == "Tensor"),
            "denylist 外の型へすり替える type Tensor エイリアスを検出できていない: \
             {forged_type_alias}"
        );
    }

    // 13) `#[cfg(test)]` 配下の `use fandhe_ai_tensor_core::Tensor;` は
    //     canonical import 判定から除外される。トップレベル import を
    //     非 canonical な別名へ差し替えつつ、テスト専用スコープの正規 import
    //     だけで判定を通す迂回を塞ぐため、パスの正誤に関わらず条件付き
    //     Tensor import は `find_canonical_tensor_import` が `Err` で拒否する。
    let cfg_test_only_import =
        "#[cfg(test)]\nuse fandhe_ai_tensor_core::Tensor;\n\npub type Tensor = BackendOps;\n";
    assert!(
        find_canonical_tensor_import(cfg_test_only_import).is_err(),
        "#[cfg(test)] 配下の canonical import が誤って許容されている"
    );

    // 14) 条件付き属性の判定は、ステートメント全体ではなく属性の先頭識別子
    //     （属性パス名）だけで `cfg`／`cfg_attr` を見る。これにより (a) 常に
    //     無効な `#[cfg(any())]` 付きの canonical import と、(b)
    //     `#[cfg_attr(any(), cfg(test))]` のように引数内にだけ `cfg(test)` を
    //     含む別属性の、どちらも検出できる。
    assert!(
        statement_has_conditional_attribute("#[cfg(any())]\nuse fandhe_ai_tensor_core::Tensor;"),
        "常に無効な #[cfg(any())] 属性を検出できていない（(a) の迂回シナリオ）"
    );
    assert!(
        statement_has_conditional_attribute(
            "#[cfg_attr(any(), cfg(test))]\nuse other_crate::Tensor;"
        ),
        "cfg_attr 属性の引数内に cfg(test) を含むだけの別属性を誤って見逃している\
         （(b) の迂回シナリオ）"
    );
    assert!(
        statement_has_conditional_attribute("#[cfg( test )]\nuse fandhe_ai_tensor_core::Tensor;"),
        "空白入り #[cfg( test )] 属性を検出できていない"
    );
    assert!(
        !statement_has_conditional_attribute("use fandhe_ai_tensor_core::Tensor;"),
        "条件付き属性が無い文を誤って検出している"
    );
    assert!(
        !statement_has_conditional_attribute(
            "#[allow(unused_imports)]\nuse fandhe_ai_tensor_core::Tensor;"
        ),
        "cfg／cfg_attr 以外の属性（allow）を誤って条件付きと判定している"
    );

    // `find_canonical_tensor_import` への統合シナリオ: 常に無効な
    // `#[cfg(any())]` 付き（パスは正しい）import と `#[cfg_attr(any(),
    // cfg(test))]` 付き（パスが異なる）import は、どちらも条件付き属性の
    // 時点で拒否される。
    let forged_conditional_scenario = "#[cfg(any())]\n\
         use fandhe_ai_tensor_core::Tensor;\n\n\
         #[cfg_attr(any(), cfg(test))]\n\
         use other_crate::Tensor;\n";
    assert!(
        find_canonical_tensor_import(forged_conditional_scenario).is_err(),
        "条件付き属性付きの Tensor import（canonical パスであっても）が誤って\
         許容されている: {forged_conditional_scenario}"
    );

    // 無条件の canonical import のみが存在する通常ケースは引き続き
    // `Ok(true)` を返す（今回の変更による既存の正常経路への回帰が
    // ないことの確認）。
    assert_eq!(
        find_canonical_tensor_import("use fandhe_ai_tensor_core::Tensor;\n"),
        Ok(true),
        "無条件の canonical import が誤って拒否されている"
    );
    assert_eq!(
        find_canonical_tensor_import("use crate::BackendOps;\n"),
        Ok(false),
        "Tensor を import しない場合は canonical import 不在（Ok(false)）を返すはず"
    );

    // 15) 外部属性（`#[allow(unused_imports)]` 等）付きの `use`／`type` 宣言も
    //     alias 検出・type エイリアス検査の対象になる。
    //     `split_top_level_statements` は属性と後続 item を 1 ステートメントに
    //     結合するため、`strip_leading_attributes` で属性を読み飛ばしてから
    //     キーワード判定へ進まないと検査を素通りする。
    let forged_attr_use = "#[allow(unused_imports)]\nuse crate::BackendOps as Ops;\n";
    let mut alias_detected_via_attr = false;
    for statement in split_top_level_statements(forged_attr_use) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        if strip_keyword_prefix(after_visibility, "use").is_some()
            && extract_identifier_tokens(after_visibility)
                .iter()
                .any(|token| token == "as")
        {
            alias_detected_via_attr = true;
        }
    }
    assert!(
        alias_detected_via_attr,
        "外部属性付き use 文の alias（as トークン）を検出できていない: {forged_attr_use}"
    );

    let forged_attr_type = "#[allow(dead_code)]\npub type Tensor = BackendOps;\n";
    let mut type_detected_via_attr = false;
    for statement in split_top_level_statements(forged_attr_type) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        if strip_keyword_prefix(after_visibility, "type").is_some()
            && contains_identifier(after_visibility, "BackendOps")
        {
            type_detected_via_attr = true;
        }
    }
    assert!(
        type_detected_via_attr,
        "外部属性付き pub type 宣言の禁止型参照を検出できていない: {forged_attr_type}"
    );

    // 複数属性・複数行属性も読み飛ばせる（ネスト括弧・改行を含む）。
    let forged_multi_attr = "#[allow(unused_imports)]\n#[cfg_attr(test, allow(dead_code))]\nuse crate::BackendOps as Ops;\n";
    let mut alias_detected_via_multi_attr = false;
    for statement in split_top_level_statements(forged_multi_attr) {
        let after_attributes = strip_leading_attributes(&statement);
        let after_visibility = strip_visibility_prefix(after_attributes);
        if strip_keyword_prefix(after_visibility, "use").is_some()
            && extract_identifier_tokens(after_visibility)
                .iter()
                .any(|token| token == "as")
        {
            alias_detected_via_multi_attr = true;
        }
    }
    assert!(
        alias_detected_via_multi_attr,
        "複数行・複数個の外部属性を読み飛ばせていない: {forged_multi_attr}"
    );
}
