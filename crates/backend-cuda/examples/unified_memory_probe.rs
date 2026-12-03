//! イシュー #2123（親 #2121）: GB10 の unified memory 関連デバイス属性を 1 行 1 属性の
//! `key=value` で出力するプローブ。
//!
//! `docs/gb10-unified-memory-grace-cpu-consideration.md` §3 の prefetch／advise 契約と pageable
//! 直接アクセスの検討余地を、GB10 実機の属性値で分岐させる材料を出す。推定値で埋めず、実機出力を
//! `docs/perf/logs/gb10-unified-memory-grace-2123/` へ回収する（判定規則は同ディレクトリの `RULE.txt`）。
//! `device_attributes_dump`（#482）とは編集競合を避けるため別ファイルにしている。
//!
//! - `CudaDevice::context().attribute()`（safe API）のみを使い、新規 `unsafe`・依存はない。
//! - ドライバ不在（`DriverUnavailable`）・その他の `CudaDevice::new` 失敗は計測失敗として stderr に
//!   出して終了コード 1（属性 0 件を成功扱いにしない）。非 CUDA 環境のスモーク実行に限り
//!   `--allow-no-driver` でドライバ不在だけ終了コード 0 にできる。
//! - 属性取得に失敗した項目は `key=error` として継続し（`unwrap`/`expect` なし）、1 件でもあれば
//!   失敗属性を stderr に列挙して終了コード 1（判定不能な出力を成功として扱わない）。
//!   開発機（非 GB10）の出力は GB10 の値の代替にならない。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-cuda --release --features internal-diagnostics --example unified_memory_probe
//! # 非 CUDA 環境でのスモーク実行（ドライバ不在を許容）
//! cargo run -p fandhe-ai-backend-cuda --release --features internal-diagnostics --example unified_memory_probe -- --allow-no-driver
//! ```

use cudarc::driver::sys::CUdevice_attribute as A;
use fandhe_ai_backend_cuda::{CudaDevice, CudaError};

/// 属性を 1 行 `key=value`（失敗時 `key=error`）で出力し、失敗した属性名を `failed` へ集計する。
fn print_attr(device: &CudaDevice, key: &'static str, attr: A, failed: &mut Vec<&'static str>) {
    match device.context().attribute(attr) {
        Ok(v) => println!("{key}={v}"),
        Err(_) => {
            println!("{key}=error");
            failed.push(key);
        }
    }
}

fn main() {
    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            if std::env::args().skip(1).any(|a| a == "--allow-no-driver") {
                println!(
                    "unified_memory_probe: CUDA driver unavailable ({detail}); skipping (--allow-no-driver)."
                );
                return;
            }
            // GB10 計測でドライバが使えないのは計測失敗であり、明示スキップ指定がない限り成功扱いにしない。
            eprintln!(
                "unified_memory_probe: CUDA driver unavailable ({detail}); measurement failed (use --allow-no-driver to skip)."
            );
            std::process::exit(1);
        }
        Err(other) => {
            // ドライバ不在以外の失敗（デバイス初期化不能等）は GB10 計測の失敗であり、
            // 非 CUDA 環境のスキップと区別するため stderr 出力＋非 0 終了とする。
            eprintln!(
                "unified_memory_probe: CudaDevice::new failed ({other}); measurement failed."
            );
            std::process::exit(1);
        }
    };
    println!("device_name={}", device.name());
    let mut failed: Vec<&'static str> = Vec::new();
    print_attr(
        &device,
        "MANAGED_MEMORY",
        A::CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY,
        &mut failed,
    );
    print_attr(
        &device,
        "CONCURRENT_MANAGED_ACCESS",
        A::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        &mut failed,
    );
    print_attr(
        &device,
        "PAGEABLE_MEMORY_ACCESS",
        A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
        &mut failed,
    );
    print_attr(
        &device,
        "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES",
        A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
        &mut failed,
    );
    print_attr(
        &device,
        "DIRECT_MANAGED_MEM_ACCESS_FROM_HOST",
        A::CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST,
        &mut failed,
    );
    print_attr(
        &device,
        "HOST_NATIVE_ATOMIC_SUPPORTED",
        A::CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED,
        &mut failed,
    );
    print_attr(
        &device,
        "INTEGRATED",
        A::CU_DEVICE_ATTRIBUTE_INTEGRATED,
        &mut failed,
    );
    print_attr(
        &device,
        "CAN_MAP_HOST_MEMORY",
        A::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
        &mut failed,
    );
    print_attr(
        &device,
        "CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM",
        A::CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
        &mut failed,
    );
    if !failed.is_empty() {
        eprintln!(
            "unified_memory_probe: attribute query failed ({}); measurement incomplete.",
            failed.join(",")
        );
        std::process::exit(1);
    }
}
