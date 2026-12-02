//! プロセス全体のヒープ確保量を実測する `#[global_allocator]` 用トラッカー。
//!
//! [`crate::peak_memory`] の `MemoryOps` 経由の計測は、`BackendOps::gemm` が内部で確保する
//! 一時バッファを計上しない（`crates/backend-cpu/src/ops.rs` 参照）。本モジュールは
//! `GlobalAlloc` フックでプロセス全体の生存バイト数と最大値を実測し、この領域を埋める。
//!
//! - 適用範囲: CPU バックエンドのみ。CUDA・Metal のデバイスメモリは `GlobalAlloc` を
//!   経由せず観測できない（`docs/peak-memory-measurement-methods.md`）。
//!   [`crate::peak_memory`] は両者の値を `None` として扱う。
//! - スレッド安全性: rayon ワーカーの確保も取りこぼさないよう [`AtomicUsize`] の
//!   プロセス全体カウンタを使う。「起点記録 → 実行 → ピーク読み出し」は単一のアトミック
//!   操作でないため、計測区間を `MEASUREMENT_LOCK` で直列化する [`measure`] を唯一の入口とし、
//!   `reset_peak`／`peak_since_reset_bytes` は非 `pub` にする。
//! - テスト: `measure` の直列化は、同一バイナリ内の他 `#[test]`（libtest 自身のスレッド処理を
//!   含む）の干渉を防げない。実測値に依存するテストは `harness = false` の
//!   `tests/alloc_tracker_serial.rs` に集約し、`cargo test --lib` では実測しない。
//! - 依存: 標準ライブラリのみ（`.claude/rules/deps-policy.md`）。

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// プロセス全体で現在生存しているバイト数（`alloc` で加算・`dealloc` で減算）。
static CURRENT_BYTES: AtomicUsize = AtomicUsize::new(0);
/// 直近の [`reset_peak`] 以降に観測された `CURRENT_BYTES` の最大値。
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
/// [`reset_peak`] 呼び出し時点の `CURRENT_BYTES`（計測区間の起点）。
/// [`peak_since_reset_bytes`] はこの値を差し引いて区間中の純増分ピークを返す。
static BASELINE_BYTES: AtomicUsize = AtomicUsize::new(0);
/// `alloc`/`dealloc` フックが実際に一度でも呼ばれたか（＝本トラッカーが
/// プロセスの `#[global_allocator]` として実際に有効かの実行時検出）。
/// 未インストールの文脈（本クレートを通常の依存として利用する側の
/// ビルド等）で [`peak_since_reset_bytes`] が誤って `Some(0)`（「確保 0
/// バイトだった」）を返さないよう、`None`（未計測）と区別するために使う。
static HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);

/// `System` アロケータへ処理を委譲しつつ、確保・解放バイト数を
/// `CURRENT_BYTES`／`PEAK_BYTES` へ記録する `GlobalAlloc` 実装。
///
/// `peak_memory_bench` バイナリ（`src/bin/peak_memory_bench.rs`）・
/// `peak_memory` モジュールの単体テスト（`#[cfg(test)] mod tests`）でのみ
/// `#[global_allocator]` として宣言する。ライブラリクレート本体
/// （`lib.rs`）では宣言しない: `#[global_allocator]` はプロセス全体に
/// 1 つしか持てず、本クレートを `dev-dependencies` として参照する
/// `backend-cpu`／`backend-cuda`（`crates/bench-harness/Cargo.toml` 冒頭
/// コメント参照）のテストバイナリへ意図せず伝播させないため。
pub struct TrackingAllocator;

// SAFETY: `System`（標準ライブラリのシステムアロケータ）への単純な委譲に
// 加え、`Layout` から求まる確保サイズをアトミックカウンタへ加減算する
// だけであり、確保されたメモリ領域自体には一切触れない。`alloc`/`dealloc`
// は仕様どおり対になって呼ばれる前提（`GlobalAlloc` トレイト契約）に従う。
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` は呼び出し元（Rust allocator API）が構築した
        // 有効な `Layout` をそのまま `System::alloc` へ委譲するのみ。
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            HOOK_ACTIVE.store(true, Ordering::Relaxed);
            let new_current =
                CURRENT_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(new_current, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // `GlobalAlloc::alloc_zeroed` の既定実装（`self.alloc` + 手動ゼロ埋め）に委ねず、
        // `System::alloc_zeroed`（OS のゼロ埋め済みページを活かせる経路）へ明示的に委譲して
        // カウンタを更新する。`vec![0u8; N]` 等はこの経路を通るため、`alloc` 側の
        // override のみでは計上漏れが起こる。
        // SAFETY: `layout` は呼び出し元が構築した有効な `Layout` を
        // `System::alloc_zeroed` へそのまま委譲するのみ。
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            HOOK_ACTIVE.store(true, Ordering::Relaxed);
            let new_current =
                CURRENT_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(new_current, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HOOK_ACTIVE.store(true, Ordering::Relaxed);
        CURRENT_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: `ptr`／`layout` は対応する `alloc` 呼び出しのものを
        // そのまま `System::dealloc` へ委譲するのみ（呼び出し元契約）。
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr`／`layout`／`new_size` は呼び出し元契約どおり
        // `System::realloc` へそのまま委譲するのみ。
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            HOOK_ACTIVE.store(true, Ordering::Relaxed);
            CURRENT_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
            let new_current = CURRENT_BYTES.fetch_add(new_size, Ordering::Relaxed) + new_size;
            PEAK_BYTES.fetch_max(new_current, Ordering::Relaxed);
        }
        new_ptr
    }
}

/// 計測区間の起点を記録する。`PEAK_BYTES` を現在の生存バイト数まで
/// 引き下げ、以降の増加分のみを次回の [`peak_since_reset_bytes`] が
/// 報告するようにする（`MemoryStats::reset_peak()` と同型の意味論）。
///
/// プロセス全体で共有される [`PEAK_BYTES`]／[`BASELINE_BYTES`] への書き込みであり、
/// 計測区間が並行・重複すると他区間の値を破壊しうる。そのため非公開とし、
/// [`MEASUREMENT_LOCK`] で直列化された [`measure`] の内部でのみ呼ぶ。
fn reset_peak() {
    let current = CURRENT_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES.store(current, Ordering::Relaxed);
    BASELINE_BYTES.store(current, Ordering::Relaxed);
}

/// 直近の [`reset_peak`] 以降に観測された、生存バイト数の純増分ピークを
/// 返す。`TrackingAllocator` が実際にプロセスの `#[global_allocator]`
/// として有効化されていない文脈（`HOOK_ACTIVE` が一度も立っていない）
/// では `None` を返し、「確保 0 バイトだった」との誤った断定を避ける。
///
/// [`reset_peak`] と同様、非公開かつ [`measure`] の内部専用（理由は
/// [`reset_peak`] のドキュメント参照）。
fn peak_since_reset_bytes() -> Option<u64> {
    if !HOOK_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let baseline = BASELINE_BYTES.load(Ordering::Relaxed);
    let peak = PEAK_BYTES.load(Ordering::Relaxed);
    Some(peak.saturating_sub(baseline) as u64)
}

/// `PEAK_BYTES`／`BASELINE_BYTES`（プロセス全体で共有）への計測区間アクセスを直列化する
/// 排他ロック。[`measure`] だけがこれを獲得し、「起点記録 → 計測対象実行 →
/// ピーク読み出し」を単一の臨界区間として保護する。
static MEASUREMENT_LOCK: Mutex<()> = Mutex::new(());

/// `f` の実行区間中に生じたプロセス全体のヒープ確保ピーク（純増分。
/// バイト単位）を計測し、`f` の戻り値と併せて返す唯一の公開計測 API。
///
/// `MEASUREMENT_LOCK` を `f` の実行完了までホールドし、並行呼び出しされても
/// `reset_peak`（起点記録）・`peak_since_reset_bytes`（読み出し）のペアが他の計測区間と
/// 重ならないことを保証する。`TrackingAllocator` が有効化されていない文脈では
/// ピーク値は `None`（`peak_since_reset_bytes` 参照）。
///
/// ロック汚染（`f` 内での panic）時は `Mutex::lock` の `Err` から
/// 内部ガードを取り出して継続する: 本ロックが保護するのは単純な
/// アトミックカウンタの読み書き手順のみであり、`f` の panic によって
/// カウンタ自体が不変条件を破ることはないため（`into_inner()` で
/// poison を解除しても安全）。
pub fn measure<R>(f: impl FnOnce() -> R) -> (R, Option<u64>) {
    let _guard = MEASUREMENT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_peak();
    let result = f();
    let peak = peak_since_reset_bytes();
    (result, peak)
}
