//! `mma_f16` カーネルのレジスタスピルを実機で観測するための PTX ダンプ診断バイナリ。
//!
//! NVRTC は `-Xptxas -v` 相当のログを出さず、JIT キャッシュも成果物を残さないため、
//! NVRTC で PTX を生成してダンプし、オフラインで `ptxas -arch=sm_121 -v` に掛ける
//! （手順は `docs/perf/cuda-gemm-swizzle-ab.md` §3。ptxas の実行はオペレーターが手動で行う）。
//! 本番カーネル定数（`MMA_WARP_TILES_M`/`_N`・`MMA_BM`/`MMA_BN`/`MMA_STAGES`）は変更しない。
//!
//! ダンプ対象: base・swizzle 版、warp タイル候補、ブロックタイル・段数候補（いずれも
//! `__launch_bounds__` なし/あり。候補表は `docs/perf/cuda-gemm-mma-warp-tile-register-budget.md`
//! と `docs/perf/cuda-gemm-mma-block-tile-stages.md` の §3.1）。共有メモリ要求量が実デバイスの
//! opt-in 上限（`optin_budget_bytes`）を超える候補は、除外根拠を標準出力へ記録してダンプしない。
//!
//! 動的 SMEM 変種は実機の構文検証が未了で、本番起動側の opt-in 結線
//! （`CudaFunction::set_attribute`・`shared_mem_bytes`）も未実装（追跡: #804）。
//!
//! `internal-diagnostics` feature（既定 off）を要求する。使う `fandhe_ai_backend_cuda::diagnostics::*`
//! は非公開 `mod kernels_mma`／`mod swizzle` への薄い診断用ラッパーで、既定ビルドの公開 API 面
//! （`facade`）には出さない契約（`lib.rs::diagnostics` モジュール冒頭コメント参照）。feature なしでも
//! ビルドが成立する no-op main を持つため `required-features` は使わず、ファイル内を
//! `#[cfg(feature = "internal-diagnostics")]`／`#[cfg(not(...))]` で分岐する。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --example mma_ptx_dump --release \
//!     --features internal-diagnostics -- --out-dir /tmp/mma-ptx-dump
//! ```
//!
//! CUDA・NVRTC 非搭載環境では、初期化・コンパイル失敗の時点で理由を表示し非 0 終了する
//! （実機での手動実行が前提のため `--allow-missing-driver` は設けない）。`mma.sync` 経路は
//! cc<8.0 では利用できず（`kernels_mma.rs` 冒頭コメント参照）、NVRTC コンパイル自体は実行元の
//! compute capability に依存しないが、生成 PTX の命令セットは `arch` に従うため、`arch` は
//! 接続中のデバイスの `arch()` をそのまま使う。

#[cfg(feature = "internal-diagnostics")]
use fandhe_ai_backend_cuda::{CudaDevice, CudaError, compile_ptx, diagnostics};

#[cfg(feature = "internal-diagnostics")]
const USAGE: &str = "usage: mma_ptx_dump [--out-dir PATH]";

/// `std::env::args` のみで CLI 引数をパースする（依存追加なし。
/// `gemm_profile_target.rs::parse_args` と同じ方針）。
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
        .unwrap_or_else(|| std::path::PathBuf::from("target/mma-ptx-dump")))
}

/// `CudaDevice::arch()`（NVRTC 向け `compute_XY` 形式。`compile_ptx` の
/// 呼び出し契約）から `ptxas -arch` が要求する `sm_XY` 形式を導出する。
/// `device.rs::arch()` の内部表現に依存せず `compute_capability()`
/// （major, minor の整数タプル）から直接組み立てることで、`compute_XY`
/// プレフィックスの文字列置換に頼らない（`arch()` の内部フォーマットが
/// 将来変わっても壊れない）。**この文字列は `compile_ptx` へは渡さない**
/// （NVRTC は `compute_XY` 形式を要求する。`nvrtc.rs::compile_ptx` の
/// ドキュメンテーションコメント参照）。手順出力（オペレーターがオフラインの
/// `ptxas -arch=...` へそのまま使う値）専用。
#[cfg(feature = "internal-diagnostics")]
fn sm_arch_string(device: &CudaDevice) -> String {
    let (major, minor) = device.compute_capability();
    format!("sm_{major}{minor}")
}

/// NVRTC コンパイル結果（`Ptx`）を `.ptx` テキストとしてファイルへ書き出す。
/// `compile_ptx`（`nvrtc.rs`）はコンパイル成果物をプロセス内に保持する
/// だけでディスクへ残さない（本ファイル冒頭「背景」節 3）ため、ここで
/// 明示的に永続化する。
///
/// `nvrtc_arch` は `device.arch()`（`compute_XY` 形式）をそのまま渡すこと
/// （本番経路 `gemm_mma.rs::CudaMmaGemm::new` が `compile_ptx` を呼ぶ際と
/// 同一の引数形式で NVRTC を呼ぶ必要がある。`sm_arch_string` の `sm_XY`
/// 形式を誤って渡すと、レジスタ確認の対象が本番と異なるコンパイル結果に
/// なってしまう）。
/// `out_path` に PTX テキストを書き出す。`std::fs::write` は symlink でも無条件 truncate
/// し、`--out-dir` 配下の symlink 経由で任意ファイルを破壊できるため、
/// `OpenOptions::create_new(true)` で既存パス（symlink 含む）を `AlreadyExists` で失敗させ、上書きを構造的に防ぐ。
/// ファイル名は呼び出し元が固定名（`mma_f16_base.ptx` 等）のみを渡し、外部入力から合成しない。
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

/// シェルの単一引用符でパスをクォートする。`--out-dir` はオペレーター入力で空白・`;`・`$()`
/// 等を含みうるため、貼り付け実行する `ptxas` コマンド例へ未クォートで埋め込むとコマンド
/// インジェクションが成立する。単一引用符内では `'` だけがエスケープを要し、`'\''`
/// （閉じる→エスケープした `'`→再度開く）で表現する。非 UTF-8 パスでは `display()` が
/// `U+FFFD` を挿入しうる（`'` は合成されずクォート安全性は保たれるが、コマンドが本来の
/// ファイルを指さなくなりうる）。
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
                "backend-cuda mma_ptx_dump: CUDA driver unavailable ({detail}); \
                 this diagnostic requires a CUDA-equipped runner with the CUDA 13.0 \
                 toolkit (ptxas)."
            );
            std::process::exit(1);
        }
        Err(other) => {
            eprintln!("backend-cuda mma_ptx_dump: CudaDevice::new failed ({other})");
            std::process::exit(1);
        }
    };

    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!(
            "backend-cuda mma_ptx_dump: failed to create output directory {} ({e})",
            out_dir.display()
        );
        std::process::exit(1);
    }

    // `--out-dir` が symlink（途中要素を含む）でも `create_dir_all` はリンク先を辿って成功
    // しうるため、`canonicalize` で実パスへ確定し、実在ディレクトリであることを検査してから
    // 書き出しに使う（この実パスに対して `dump_ptx` の `create_new` が効く）。
    let out_dir = match std::fs::canonicalize(&out_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "backend-cuda mma_ptx_dump: failed to canonicalize output directory {} ({e})",
                out_dir.display()
            );
            std::process::exit(1);
        }
    };
    match out_dir.metadata() {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            eprintln!(
                "backend-cuda mma_ptx_dump: output path {} resolves to a non-directory",
                out_dir.display()
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!(
                "backend-cuda mma_ptx_dump: failed to stat output directory {} ({e})",
                out_dir.display()
            );
            std::process::exit(1);
        }
    }

    // NVRTC へ渡す arch は `device.arch()`（`compute_XY` 形式）をそのまま
    // 使う。本番経路（`gemm_mma.rs::CudaMmaGemm::new`）も同じ形式で
    // `compile_ptx` を呼ぶため、ここで異なる形式を渡すと本番と異なる
    // コンパイル結果のレジスタ使用量を観測してしまう（advisor 指摘の
    // 是正）。`sm_arch_string` は ptxas 手順出力専用（`sm_XY` 形式）。
    let nvrtc_arch = device.arch().to_string();
    let ptxas_arch = sm_arch_string(&device);
    let num_sms = match device.multiprocessor_count() {
        Some(n) if n > 0 => n,
        _ => {
            // SM 数取得は実デバイス経由のみで行う（既知の固定値へ
            // フォールバックしない。`docs/perf/sm121-device-attributes.md`
            // の教訓——他デバイスの実測値を GB10 の値と誤扱いした過去の
            // 不備〈#758〉の再発防止）。取得失敗はエラー報告して非 0
            // 終了する。
            eprintln!(
                "backend-cuda mma_ptx_dump: device.multiprocessor_count() returned None or 0; \
                 cannot derive the dynamic swizzle group width without a real SM count."
            );
            std::process::exit(1);
        }
    };

    println!(
        "device: name={} compute_capability={:?} nvrtc_arch={nvrtc_arch} \
         ptxas_arch={ptxas_arch} num_sms={num_sms}",
        device.name(),
        device.compute_capability()
    );

    let base_path = out_dir.join("mma_f16_base.ptx");
    if let Err(e) = dump_ptx(
        diagnostics::mma_f16_source(),
        &nvrtc_arch,
        &base_path,
        "base",
    ) {
        eprintln!("backend-cuda mma_ptx_dump: {e}");
        std::process::exit(1);
    }

    let group_width = diagnostics::mma_swizzle_group_width(num_sms);
    println!("swizzle: dynamic group_width={group_width} (derived from num_sms={num_sms})");

    let swizzle_source = match diagnostics::mma_f16_source_with_swizzle(group_width) {
        Ok(src) => src,
        Err(e) => {
            eprintln!(
                "backend-cuda mma_ptx_dump: mma_f16_source_with_swizzle({group_width}) failed \
                 ({e})"
            );
            std::process::exit(1);
        }
    };
    let swizzle_path = out_dir.join(format!("mma_f16_swizzle_g{group_width}.ptx"));
    if let Err(e) = dump_ptx(&swizzle_source, &nvrtc_arch, &swizzle_path, "swizzle") {
        eprintln!("backend-cuda mma_ptx_dump: {e}");
        std::process::exit(1);
    }

    // `-o /dev/null` は toolkit バージョンによって ptxas のレジスタ割り当て
    // 完了前に打ち切られる可能性があるため使わず、スクラッチファイルへ
    // cubin を出力させる（advisor 指摘の是正。cubin 自体は破棄してよく
    // `-v` の stderr ログのみが目的）。
    //
    // `base`/`swizzle` は `--out-dir`（オペレーター入力）由来で、貼り付け実行する手順文字列へ
    // 未クォートで埋め込むとシェルインジェクションが成立しうるため、`shell_quote` で
    // 単一引用符クォートしてから埋め込む。
    let base_q = shell_quote(&base_path.display().to_string());
    let base_cubin_q = shell_quote(&format!("{}.cubin", base_path.display()));
    let swizzle_q = shell_quote(&swizzle_path.display().to_string());
    let swizzle_cubin_q = shell_quote(&format!("{}.cubin", swizzle_path.display()));

    let mut ptxas_lines = vec![
        format!("ptxas -arch={ptxas_arch} -v {base_q} -o {base_cubin_q}"),
        format!("ptxas -arch={ptxas_arch} -v {swizzle_q} -o {swizzle_cubin_q}"),
    ];

    // イシュー #803: warp タイル拡大候補（本ファイル冒頭コメント「warp
    // タイル拡大候補」節）を launch_bounds なし/あり（値=導出スレッド数）の
    // 2 通りずつダンプする。`(warp_tiles_m, warp_tiles_n)` は
    // `docs/perf/cuda-gemm-mma-warp-tile-register-budget.md` §3.1 候補表と
    // 一致させる（2x2 現行を含む: 既定構成との差分比較の基準点として
    // 必要）。`threads`（`launch_bounds` に渡す導出スレッド数）は候補表の
    // 値をそのままハードコードする。`diagnostics::mma_f16_source_with_warp_tiles`
    // 自体がブロックスレッド数を warp タイル構成から導出し、`launch_bounds`
    // に `Some(v)` を渡した場合は `v` が導出値と不一致なら fail-closed で
    // `CudaError::InvalidKernelConfig` を返す（`kernels_mma.rs` 該当エラー
    // 分岐参照）ため、ここでハードコードした `threads` の値が誤っていれば
    // 本ダンプ自体が Err で失敗し検知される。候補表・導出ロジックの整合は
    // `kernels_mma.rs` 側ユニットテスト
    // （`mma_f16_source_with_warp_tiles_replaces_defines_for_each_candidate`）が
    // pin していることに依拠する。
    for (warp_tiles_m, warp_tiles_n, threads) in
        [(2u32, 2u32, 512u32), (2, 4, 256), (4, 2, 256), (4, 4, 128)]
    {
        for launch_bounds in [None, Some(threads)] {
            let label = match launch_bounds {
                None => format!("wt{warp_tiles_m}x{warp_tiles_n}"),
                Some(v) => format!("wt{warp_tiles_m}x{warp_tiles_n}_lb{v}"),
            };
            let source = match diagnostics::mma_f16_source_with_warp_tiles(
                warp_tiles_m,
                warp_tiles_n,
                launch_bounds,
            ) {
                Ok(src) => src,
                Err(e) => {
                    eprintln!(
                        "backend-cuda mma_ptx_dump: mma_f16_source_with_warp_tiles(\
                         {warp_tiles_m}, {warp_tiles_n}, {launch_bounds:?}) failed ({e})"
                    );
                    std::process::exit(1);
                }
            };
            let path = out_dir.join(format!("mma_f16_{label}.ptx"));
            if let Err(e) = dump_ptx(&source, &nvrtc_arch, &path, &label) {
                eprintln!("backend-cuda mma_ptx_dump: {e}");
                std::process::exit(1);
            }
            let path_q = shell_quote(&path.display().to_string());
            let cubin_q = shell_quote(&format!("{}.cubin", path.display()));
            ptxas_lines.push(format!("ptxas -arch={ptxas_arch} -v {path_q} -o {cubin_q}"));
        }
    }

    // ブロックタイル拡大・ステージ数増候補（`docs/perf/cuda-gemm-mma-block-tile-stages.md`
    // §3.1）を launch_bounds なし/あり（値=導出スレッド数）の 2 通りずつダンプする。
    // `optin_budget_bytes` は GB10 実測値を直書きせず、接続中の実デバイスから
    // `device.rs::shared_memory_per_block_optin` で都度取得する（`num_sms` と同じ fail-closed:
    // 取得失敗時は固定値へフォールバックせずエラー終了。他デバイスの実測値の誤用を防ぐ。#758）。
    // 不一致は生成関数自体が fail-closed で拒否する契約に依拠する。
    let optin_budget_bytes = match device.shared_memory_per_block_optin() {
        Some(v) => v,
        None => {
            eprintln!(
                "backend-cuda mma_ptx_dump: device.shared_memory_per_block_optin() returned \
                 None; cannot derive the opt-in shared memory budget without a real device \
                 attribute value."
            );
            std::process::exit(1);
        }
    };
    println!("device: optin_budget_bytes={optin_budget_bytes}");
    for (label, bm, bn, bk, stages, warp_tiles_m, warp_tiles_n, threads) in [
        // ステージ増のみ（現行ブロックタイルのまま S3→S4。55,296B）。
        (
            "bt64x128_s4",
            64u32,
            128u32,
            32u32,
            4u32,
            2u32,
            2u32,
            512u32,
        ),
        // ブロックタイル拡大（128x128・warp2x4。56,832B）。
        ("bt128x128_s3_wt2x4", 128, 128, 32, 3, 2, 4, 512),
        // ブロックタイル拡大+（128x256・warp4x4。81,408B）。
        ("bt128x256_s3_wt4x4", 128, 256, 32, 3, 4, 4, 512),
        // ブロックタイル拡大+ステージ増（128x256・S4・warp4x4。机上見積もり 108,544B）。
        // 固定除外せず他候補と同じ経路（下記ループ）へ通し、opt-in 上限超過の判定は
        // `mma_f16_source_with_block_tile` 側（`smem_bytes > optin_budget_bytes`）に委譲する。
        ("bt128x256_s4", 128, 256, 32, 4, 4, 4, 512),
    ] {
        for launch_bounds in [None, Some(threads)] {
            let file_label = match launch_bounds {
                None => label.to_string(),
                Some(v) => format!("{label}_lb{v}"),
            };
            let source = match diagnostics::mma_f16_source_with_block_tile(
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
                // `kernels_mma.rs::mma_f16_source_with_block_tile` 参照）は
                // 実測上限に対する正当な机上除外であり非致命的に扱う。
                // それ以外の `InvalidKernelConfig`（引数検証エラー等）は
                // 候補表・導出ロジックの不整合を示すため従来どおり fatal。
                Err(CudaError::InvalidKernelConfig { detail })
                    if detail.contains("exceeding the opt-in budget") =>
                {
                    println!("desk-excluded: {file_label} ({bm}x{bn}x{bk} S{stages}) {detail}");
                    continue;
                }
                Err(e) => {
                    eprintln!(
                        "backend-cuda mma_ptx_dump: mma_f16_source_with_block_tile({bm}, {bn}, \
                         {bk}, {stages}, {warp_tiles_m}, {warp_tiles_n}, {launch_bounds:?}) \
                         failed ({e})"
                    );
                    std::process::exit(1);
                }
            };
            let path = out_dir.join(format!("mma_f16_{file_label}.ptx"));
            if let Err(e) = dump_ptx(&source, &nvrtc_arch, &path, &file_label) {
                eprintln!("backend-cuda mma_ptx_dump: {e}");
                std::process::exit(1);
            }
            let path_q = shell_quote(&path.display().to_string());
            let cubin_q = shell_quote(&format!("{}.cubin", path.display()));
            ptxas_lines.push(format!("ptxas -arch={ptxas_arch} -v {path_q} -o {cubin_q}"));
        }
    }

    // 冒頭の `out_dir={}` は `key=value` 形式の情報表示行であり、下記の
    // `ptxas ...` コマンド行（オペレーターがそのまま端末へ貼り付けて実行する
    // 想定）とは異なり、シェルコマンドとして貼り付けられる文脈ではない
    // ため未クォートのままとする（クォートすると `out_dir='...'` のように
    // 値として読みづらくなるだけで安全性向上に寄与しない）。
    let ptxas_commands = ptxas_lines
        .iter()
        .map(|line| format!("\x20   {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    println!(
        "done. out_dir={} nvrtc_arch={nvrtc_arch} ptxas_arch={ptxas_arch} \
         group_width={group_width}. Run the following to inspect register/spill counts \
         (docs/perf/cuda-gemm-swizzle-ab.md §3・docs/perf/\
         cuda-gemm-mma-warp-tile-register-budget.md §4・docs/perf/\
         cuda-gemm-mma-block-tile-stages.md §3):\n{ptxas_commands}",
        out_dir.display(),
    );
}

/// `internal-diagnostics` feature 未指定時の no-op（本ファイル冒頭
/// コメント参照。`cargo build -p fandhe-ai-backend-cuda --example mma_ptx_dump`
/// が feature なしでもビルド成立することを保証する）。
#[cfg(not(feature = "internal-diagnostics"))]
fn main() {
    println!(
        "backend-cuda mma_ptx_dump: requires --features internal-diagnostics; \
         see this file's doc comment. Nothing to do."
    );
}
