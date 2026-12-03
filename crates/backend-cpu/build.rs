//! `backend-cpu` のビルドスクリプト。
//!
//! AVX-512 intrinsics と `#[target_feature(enable = "avx512f")]` が使える
//! rustc かを、バージョン番号ではなく実コンパイルの probe で判定し、
//! 成功時に `avx512_stable` cfg を発行する。
//!
//! - probe 方式の理由: 安定化バージョンの決め打ちは将来の rustc 変更に脆い。
//!   `is_x86_feature_detected!` は実行時 CPU 機能検出で、コンパイラの
//!   stable 化状況とは無関係。
//! - self-hosted runner の rustc は台ごとに異なりうる
//!   （`.claude/rules/ci.md`: 未導入時のみ導入する冪等セルフヒール方針）。
//!   古い rustc では E0658 でビルドが失敗する。
//! - `avx512_stable` が立つときだけ AVX-512 カーネル
//!   （[`crate::gemm_blis::microkernel::Avx512Kernel`]）をコンパイルし、
//!   立たなければ AVX2 へフォールバックする。
//! - probe は x86_64 ターゲット時のみ実行する（他 arch に avx512 経路は無い）。

use std::env;
use std::path::Path;
use std::process::Command;

/// AVX-512F ロード intrinsics と `#[target_feature(enable = "avx512f")]`
/// の双方を用いる最小スニペット。PR #337 の CI で実際に E0658 を出した
/// 2 系統（`stdarch_x86_avx512` ライブラリ機能・`avx512_target_feature`）
/// をそのまま踏むことで、「この rustc でこの機能が使えるか」を
/// バージョン番号を介さず直接検査する。
const PROBE_SRC: &str = r#"
#[target_feature(enable = "avx512f")]
unsafe fn probe(p: *const f32) -> std::arch::x86_64::__m512 {
    unsafe { std::arch::x86_64::_mm512_loadu_ps(p) }
}
"#;

fn main() {
    // 未知の cfg として `-D warnings` に倒されないよう、本スクリプトが
    // 発行しうる cfg 名を明示登録する（Rust 1.80+ の check-cfg lint 対応。
    // 単一コロン記法は cargo 1.77 未満でも黙って無視されるだけで壊れない
    // ため、プール内の古い cargo に対する保険として単一コロンを使う）。
    println!("cargo:rustc-check-cfg=cfg(avx512_stable)");

    // avx512 モジュールは x86_64 のみが対象（[`crate::gemm_blis::microkernel`]
    // 参照）。他 arch では probe 自体が不要（cfg を立てても本体コードは
    // どのみち `target_arch = "x86_64"` でゲートされ効果がない）。
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch != "x86_64" {
        return;
    }

    if probe_avx512_compiles() {
        println!("cargo:rustc-cfg=avx512_stable");
    }
}

/// [`PROBE_SRC`] を実際に `rustc --emit=metadata` へ通し、AVX-512F
/// intrinsics と `target_feature` が stable rustc でコンパイル可能かを
/// 実測する。失敗（プロセス起動不可・非 0 終了）は安全側（AVX-512 無効）
/// に倒す。
fn probe_avx512_compiles() -> bool {
    // Cargo は `RUSTC` 環境変数経由で呼び出し対象の rustc バイナリを渡す
    // （クロスコンパイル・ツールチェーン上書き時も正しいバイナリを指す）。
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) => dir,
        None => return false,
    };
    let target = env::var("TARGET").unwrap_or_default();

    let probe_path = Path::new(&out_dir).join("avx512_probe.rs");
    if std::fs::write(&probe_path, PROBE_SRC).is_err() {
        return false;
    }
    let metadata_out = Path::new(&out_dir).join("avx512_probe.rmeta");

    let mut cmd = Command::new(&rustc);
    cmd.arg("--edition")
        .arg("2021")
        .arg("--crate-type")
        .arg("lib")
        .arg("--emit=metadata")
        .arg("-o")
        .arg(&metadata_out)
        .arg(&probe_path);
    if !target.is_empty() {
        cmd.arg("--target").arg(&target);
    }

    matches!(cmd.output(), Ok(output) if output.status.success())
}
