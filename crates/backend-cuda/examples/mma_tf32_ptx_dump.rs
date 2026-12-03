//! TF32 生 `mma.sync` 経路（`kernels_mma_tf32.rs`）のブロックタイル拡大候補を、
//! `examples/mma_ptx_dump.rs`（f16 経路）と同型の手順で NVRTC コンパイル → PTX ダンプする診断バイナリ（#806）。
//! - 背景: `mma_ptx_dump.rs` 冒頭の「背景」節と同じ制約（NVRTC に `-Xptxas -v` 相当の出力経路が無い・
//!   カーネルソース取得関数が非公開 `mod` 内・JIT キャッシュが成果物を残さない）が当てはまり、
//!   GB10 の CUDA 13.0 で NVRTC → PTX ダンプ → オフライン `ptxas -arch=sm_121 -v` が最小の観測経路。
//!   本ファイルは f16 側と分け、ブロックタイル候補のみ扱う
//!   （TF32 側は warp タイル単独候補・swizzle 経路が未整備で本番非結線のため。#802 スコープ）。
//! - 候補（`docs/perf/cuda-gemm-mma-tf32-block-tile.md` §3）: 現行 64x64x16・S3・warp2x4・28,416B（静的）に
//!   対し、ステージ増・M/N 拡大・両拡大・両拡大+ステージ増・BK 拡大の 5 候補を `__launch_bounds__`
//!   （なし／導出スレッド数）の 2 通りずつダンプする。`diagnostics::mma_tf32_source_with_block_tile` が
//!   候補ごとに静的/動的共有メモリ・opt-in 超過を判定し、超過候補は接続デバイスの実測 opt-in 上限と比べて
//!   非致命的に除外して根拠を標準出力へ記録する。
//! - 不変・未検証: 本番カーネル定数（`MMA_TF32_BM`/`MMA_TF32_BN`/`MMA_TF32_STAGES` 等）は変えない
//!   （`docs/cuda-tensor-core-design.md` §15）。動的 SMEM の生成ソースは実機の構文検証が未了で、
//!   本番起動側の opt-in 結線（`CudaFunction::set_attribute`・`shared_mem_bytes`）も未実装（追跡は #806）。
//! - feature: `internal-diagnostics`（既定 off）を要求する。`diagnostics::{mma_tf32_source,
//!   mma_tf32_source_with_block_tile, mma_tf32_block_tile}` は公開 API 面に出さない薄いラッパー。
//!   feature 未指定でも no-op main でビルドが通るよう、ファイル全体を `#[cfg]` で分岐する。
//!
//! 実行（CI では実行されず実機で手動。CUDA／NVRTC 非搭載では非 0 終了）:
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example mma_tf32_ptx_dump --release \
//!     --features internal-diagnostics -- --out-dir /tmp/mma-tf32-ptx-dump
//! ```

#[cfg(feature = "internal-diagnostics")]
use fandhe_ai_backend_cuda::{CudaDevice, CudaError, compile_ptx, diagnostics};

#[cfg(feature = "internal-diagnostics")]
const USAGE: &str = "usage: mma_tf32_ptx_dump [--out-dir PATH]";

/// `std::env::args` のみで CLI 引数をパースする（依存追加なし。
/// `mma_ptx_dump.rs::parse_out_dir` と同じ方針）。
#[cfg(feature = "internal-diagnostics")]
fn parse_out_dir() -> Result<std::path::PathBuf, String> {
    let mut out_dir: Option<String> = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out-dir" => {
                let v = it.next().ok_or("--out-dir には値が必要")?;
                out_dir = Some(v);
            }
            other => return Err(format!("未知の引数: '{other}'")),
        }
    }
    Ok(out_dir
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("target/mma-tf32-ptx-dump")))
}

/// `mma_ptx_dump.rs::sm_arch_string` と同一（手順出力〈オペレーターが
/// オフラインの `ptxas -arch=...` へそのまま使う値〉専用。`compile_ptx`
/// へは渡さない）。
#[cfg(feature = "internal-diagnostics")]
fn sm_arch_string(device: &CudaDevice) -> String {
    let (major, minor) = device.compute_capability();
    format!("sm_{major}{minor}")
}

/// `mma_ptx_dump.rs::dump_ptx` と同一契約（symlink 経由の任意ファイル破壊を防ぐため
/// `OpenOptions::create_new(true)` で新規作成のみを許す）。
#[cfg(feature = "internal-diagnostics")]
fn dump_ptx(
    src: &str,
    nvrtc_arch: &str,
    out_path: &std::path::Path,
    label: &str,
) -> Result<(), String> {
    use std::io::Write as _;

    let ptx = compile_ptx(src, nvrtc_arch)
        .map_err(|e| format!("{label}: NVRTC コンパイルに失敗しました ({e})"))?;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                format!(
                    "{label}: {} は既に存在します（symlink の可能性があるため上書きしません）。\
                     削除してから再実行してください。",
                    out_path.display()
                )
            } else {
                format!(
                    "{label}: {} への書き出しに失敗しました ({e})",
                    out_path.display()
                )
            }
        })?;
    file.write_all(ptx.to_src().as_bytes()).map_err(|e| {
        format!(
            "{label}: {} への書き出しに失敗しました ({e})",
            out_path.display()
        )
    })?;
    println!(
        "{label}: wrote {} (nvrtc_arch={nvrtc_arch})",
        out_path.display()
    );
    Ok(())
}

/// `mma_ptx_dump.rs::shell_quote` と同一（コマンドインジェクション対策）。
#[cfg(feature = "internal-diagnostics")]
fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

#[cfg(feature = "internal-diagnostics")]
fn main() {
    let out_dir = match parse_out_dir() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            std::process::exit(1);
        }
    };

    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            eprintln!(
                "backend-cuda mma_tf32_ptx_dump: CUDA driver unavailable ({detail}); \
                 this diagnostic requires a CUDA-equipped runner with the CUDA 13.0 \
                 toolkit (ptxas)."
            );
            std::process::exit(1);
        }
        Err(other) => {
            eprintln!("backend-cuda mma_tf32_ptx_dump: CudaDevice::new failed ({other})");
            std::process::exit(1);
        }
    };

    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!(
            "backend-cuda mma_tf32_ptx_dump: failed to create output directory {} ({e})",
            out_dir.display()
        );
        std::process::exit(1);
    }

    // symlink 経由の `create_dir_all` 迂回を防ぐため実パスへ確定させてから使う（`mma_ptx_dump.rs` と同じ）。
    let out_dir = match std::fs::canonicalize(&out_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "backend-cuda mma_tf32_ptx_dump: failed to canonicalize output directory {} ({e})",
                out_dir.display()
            );
            std::process::exit(1);
        }
    };
    match out_dir.metadata() {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            eprintln!(
                "backend-cuda mma_tf32_ptx_dump: output path {} resolves to a non-directory",
                out_dir.display()
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!(
                "backend-cuda mma_tf32_ptx_dump: failed to stat output directory {} ({e})",
                out_dir.display()
            );
            std::process::exit(1);
        }
    }

    let nvrtc_arch = device.arch().to_string();
    let ptxas_arch = sm_arch_string(&device);

    println!(
        "device: name={} compute_capability={:?} nvrtc_arch={nvrtc_arch} ptxas_arch={ptxas_arch}",
        device.name(),
        device.compute_capability()
    );

    let mut ptxas_lines: Vec<String> = Vec::new();

    // base（既定構成。現行本番カーネルと同一ソース）。
    let base_path = out_dir.join("mma_tf32_base.ptx");
    if let Err(e) = dump_ptx(
        diagnostics::mma_tf32_source(),
        &nvrtc_arch,
        &base_path,
        "base",
    ) {
        eprintln!("backend-cuda mma_tf32_ptx_dump: {e}");
        std::process::exit(1);
    }
    {
        let path_q = shell_quote(&base_path.display().to_string());
        let cubin_q = shell_quote(&format!("{}.cubin", base_path.display()));
        ptxas_lines.push(format!("ptxas -arch={ptxas_arch} -v {path_q} -o {cubin_q}"));
    }

    // opt-in 予算判定は `mma_ptx_dump.rs` の f16 ブロックタイル候補ループと同じく接続デバイスの実測値を使い、
    // 固定値へフォールバックしない（`docs/perf/sm121-device-attributes.md`: 他デバイスの実測値を
    // GB10 の値と誤扱いしない）。
    let optin_budget_bytes = match device.shared_memory_per_block_optin() {
        Some(v) => v,
        None => {
            eprintln!(
                "backend-cuda mma_tf32_ptx_dump: device.shared_memory_per_block_optin() \
                 returned None; cannot derive the opt-in shared memory budget without a real \
                 device attribute value."
            );
            std::process::exit(1);
        }
    };
    println!("device: optin_budget_bytes={optin_budget_bytes}");

    for (label, bm, bn, bk, stages, warp_tiles_m, warp_tiles_n, threads) in [
        // ステージ増のみ（現行ブロックタイルのまま S3→S4。37,888B。静的
        // 48KiB 以下のため extern __shared__ 変種にはならない）。
        ("bt64x64_s4", 64u32, 64u32, 16u32, 4u32, 2u32, 4u32, 128u32),
        // M 拡大（128x64・warp4x2。43,776B。静的 48KiB 以下）。
        ("bt128x64_s3_wt4x2", 128, 64, 16, 3, 4, 2, 256),
        // N 拡大（64x128・warp2x4。40,704B。静的 48KiB 以下）。
        ("bt64x128_s3_wt2x4", 64, 128, 16, 3, 2, 4, 256),
        // 両拡大（128x128・warp2x4。56,064B。静的超過→opt-in）。
        ("bt128x128_s3_wt2x4", 128, 128, 16, 3, 2, 4, 512),
        // 両拡大+ステージ増（128x128・S4・warp2x4。机上見積もり
        // 74,752B。opt-in 予算との比較は下記ループが実測値で判定する。
        ("bt128x128_s4_wt2x4", 128, 128, 16, 4, 2, 4, 512),
        // BK 拡大（64x64x32・warp2x2。53,760B。静的超過→opt-in）。
        ("bt64x64x32_s3_wt2x2", 64, 64, 32, 3, 2, 2, 256),
    ] {
        for launch_bounds in [None, Some(threads)] {
            let file_label = match launch_bounds {
                None => label.to_string(),
                Some(v) => format!("{label}_lb{v}"),
            };
            let source = match diagnostics::mma_tf32_source_with_block_tile(
                bm,
                bn,
                bk,
                stages,
                warp_tiles_m,
                warp_tiles_n,
                launch_bounds,
                optin_budget_bytes,
            ) {
                Ok(src) => src,
                // opt-in 予算超過（`smem_bytes > optin_budget_bytes`。
                // `kernels_mma_tf32.rs::mma_tf32_source_with_block_tile`
                // 参照）は実測上限に対する正当な机上除外であり非致命的に
                // 扱う。それ以外の `InvalidKernelConfig`（引数検証エラー
                // 等）は候補表・導出ロジックの不整合を示すため fatal。
                Err(CudaError::InvalidKernelConfig { detail })
                    if detail.contains("exceeding the opt-in budget") =>
                {
                    println!("desk-excluded: {file_label} ({bm}x{bn}x{bk} S{stages}) {detail}");
                    continue;
                }
                Err(e) => {
                    eprintln!(
                        "backend-cuda mma_tf32_ptx_dump: mma_tf32_source_with_block_tile({bm}, \
                         {bn}, {bk}, {stages}, {warp_tiles_m}, {warp_tiles_n}, \
                         {launch_bounds:?}) failed ({e})"
                    );
                    std::process::exit(1);
                }
            };
            let path = out_dir.join(format!("mma_tf32_{file_label}.ptx"));
            if let Err(e) = dump_ptx(&source, &nvrtc_arch, &path, &file_label) {
                eprintln!("backend-cuda mma_tf32_ptx_dump: {e}");
                std::process::exit(1);
            }
            let path_q = shell_quote(&path.display().to_string());
            let cubin_q = shell_quote(&format!("{}.cubin", path.display()));
            ptxas_lines.push(format!("ptxas -arch={ptxas_arch} -v {path_q} -o {cubin_q}"));
        }
    }

    let ptxas_commands = ptxas_lines
        .iter()
        .map(|line| format!("\x20   {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    println!(
        "done. out_dir={} nvrtc_arch={nvrtc_arch} ptxas_arch={ptxas_arch}. Run the following to \
         inspect register/spill counts (docs/perf/cuda-gemm-mma-tf32-block-tile.md §4):\n{ptxas_commands}",
        out_dir.display(),
    );
}

/// `internal-diagnostics` feature 未指定時の no-op（本ファイル冒頭
/// コメント参照。`cargo build -p fandhe-ai-backend-cuda --example mma_tf32_ptx_dump`
/// が feature なしでもビルド成立することを保証する）。
#[cfg(not(feature = "internal-diagnostics"))]
fn main() {
    println!(
        "mma_tf32_ptx_dump: internal-diagnostics feature not enabled; this diagnostic requires \
         `cargo run -p fandhe-ai-backend-cuda --example mma_tf32_ptx_dump --features internal-diagnostics`."
    );
}
