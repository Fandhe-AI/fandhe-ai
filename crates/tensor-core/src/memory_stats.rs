//! アロケータ計測フック。
//!
//! REQ-14（`docs/spec/archive/04-requirements.pre-behavior.md`）は、プロセス内の確保済みバイト数のピーク値を返す内部計測 API を
//! CPU/CUDA/Metal で**同一シグネチャ**で提供することを求める。本モジュールは共通シグネチャ（[`MemoryStats`]）と、
//! 3 バックエンド共通の計測実装（[`AllocationTracker`]・[`TrackedAllocation`]）を提供する。
//! `buffer::MemoryOps` の必須メソッドにすると各実装を壊しかねないため、独立したトレイトにしている
//! （`device.rs`・`buffer.rs` と同じ依存逆転構成: trait は `tensor-core`、実装は各バックエンド）。
//!
//! # 計測対象の粒度
//!
//! 計測するのは `MemoryOps`（`alloc_zeroed`／`upload`）経由のデバイスバッファ確保のみ。`BackendOps` 演算内部が
//! 一時的に確保する `Vec<f32>`（例: `backend-cpu::ops::CpuBackendOps::gemm` の出力バッファ）は対象外
//! （`.claude/rules/out-of-scope-tracking.md`）。
//!
//! # トラッカーの共有範囲
//!
//! [`AllocationTracker`] は `Arc` で `CpuMemory`／`CudaMemory`／`MetalMemory` インスタンス間に共有させ、
//! `static` グローバルにはしない。並列実行される単体テスト間で計数が混線してフレーキーになるのと、
//! グローバル可変状態を避けるため。「プロセス内のピーク値」は、バックエンド入口を単一インスタンスで共有する運用で満たせる。

use std::sync::{Arc, Mutex};

/// バックエンド共通のアロケータ計測 API（PyTorch の `memory_allocated`／
/// `max_memory_allocated`／`reset_peak_memory_stats` 相当）。
///
/// CPU/CUDA/Metal で同一シグネチャを実装する。object-safe（`buffer::MemoryOps`・
/// `device::DeviceProvider` と同じく `&dyn MemoryStats` として扱える）。
pub trait MemoryStats {
    /// 現在の確保済みバイト数（この瞬間に生存しているアロケーションの合計）。
    fn allocated_bytes(&self) -> u64;

    /// このトラッカーを共有しているインスタンス群が観測してきた
    /// `allocated_bytes()` のピーク値（直近の `reset_peak` 以降の区間での
    /// 最大値）。`reset_peak` を挟まない限り単調非減少。`peak >=
    /// allocated_bytes()` は `reset_peak` 呼び出しの有無によらず常時成立する
    /// 強不変条件である（[`AllocationTracker`] の同期方式を参照）。
    fn peak_allocated_bytes(&self) -> u64;

    /// ピーク値を現在値へリセットする（以降のピーク計測区間を区切る用途。
    /// PyTorch の `reset_peak_memory_stats` 相当）。
    fn reset_peak(&self);
}

/// [`MemoryStats`] を実装するバックエンド入口型（`CpuMemory` 等）が内部に保持する計測本体。
/// [`TrackedAllocation`] 経由で `current`／`peak` が更新される。
///
/// # 同期方式（Mutex 一本化）
///
/// `current`・`peak` を 1 つの [`Mutex`] の背後に置き、確保（`current` 加算 → `peak` 更新）・
/// 解放（`current` 減算）・リセット（`peak = current`）をロック下の単一の原子操作にする。
/// 独立した `AtomicU64` と CAS では、並行する確保が `peak` を同じ値へ更新した場合に reset 側が変化を
/// 検出できず、古い `current` で `peak` を引き下げて `peak < current` の契約違反が生じうる。
/// ホットパス（演算カーネル内部）ではなく統計フック用途のため、`Mutex` のオーバーヘッドは許容する
/// （モジュールコメント「計測対象の粒度」参照）。
///
/// # 内部表現を `u128` にする理由
///
/// `u64` で飽和させると、飽和中に確保された分が切り捨てられて二度と計上されず、生存中のアロケーションが
/// `allocated_bytes()` から数え落とされる。実務上の合計は `u128::MAX` に達しないため、`u128` で保持すれば
/// 加減算は常に要求どおり厳密で、確保・解放の対称性が構造的に保証される。`u64` への飽和キャストは
/// [`MemoryStats`]（PyTorch 互換の `u64` シグネチャ）を満たす**表示境界でのみ**行うため
/// （[`AllocationTracker::allocated_bytes`]／[`AllocationTracker::peak_allocated_bytes`]）、
/// 表示が飽和していても内部合計が `u64` 範囲に戻れば次回の読み取りで正しい値が復元される。
#[derive(Debug, Default, Clone, Copy)]
struct MemoryCounters {
    current: u128,
    peak: u128,
}

#[derive(Debug, Default)]
pub struct AllocationTracker {
    counters: Mutex<MemoryCounters>,
}

impl AllocationTracker {
    /// ゼロ初期化された新規トラッカーを構築する。
    pub fn new() -> Self {
        Self::default()
    }

    /// `counters` のロックを取得する。他スレッドがロック保持中に panic
    /// した場合（poisoned）でも、本トラッカーが保持するのは単調カウンタの
    /// みで不変条件の破壊が起きないため、`unwrap()` で連鎖 panic させず
    /// `into_inner()` で中身をそのまま引き継ぐ（本番経路で `unwrap()` を
    /// 使わない方針。`coding-rust.md`）。
    fn lock(&self) -> std::sync::MutexGuard<'_, MemoryCounters> {
        self.counters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `bytes` 分の確保を内部の `u128` カウンタへ厳密に計上する。
    /// [`TrackedAllocation::new`] からのみ呼ばれる（減算経路 `on_free` との対称性を
    /// `TrackedAllocation` の RAII に閉じ込めるため non-pub）。
    /// `u128` で保持するため（[`MemoryCounters`] の doc 参照）、`bytes` は常に過不足なく `current` へ反映される。
    fn on_alloc(&self, bytes: u64) {
        let mut counters = self.lock();
        // `u128` への加算は現実的な確保量の合計では枯渇しないが、
        // 本番経路で panic しない方針（`coding-rust.md`）を保険として
        // 徹底するため `saturating_add` を用いる。
        counters.current = counters.current.saturating_add(u128::from(bytes));
        if counters.current > counters.peak {
            counters.peak = counters.current;
        }
    }

    /// `bytes` 分（[`TrackedAllocation`] が構築時に計上したのと同じ要求量）の解放を計上する。
    /// [`TrackedAllocation::drop`] からのみ呼ばれる（公開 API にはしない）。内部カウンタが `u128` で厳密なため
    /// `on_alloc`/`on_free` は常に対称で、過剰減算は構造的に発生しない。`saturating_sub` は
    /// 呼び出し順序の不整合に備えた保険（本番経路で panic しない方針）。
    fn on_free(&self, bytes: u64) {
        let mut counters = self.lock();
        counters.current = counters.current.saturating_sub(u128::from(bytes));
    }

    /// 現在の確保済みバイト数。[`MemoryStats::allocated_bytes`] の実体
    /// （バックエンド入口型が委譲実装するための公開メソッド）。
    ///
    /// 内部カウンタは `u128` で厳密に保持しており（`MemoryCounters` の
    /// doc コメント参照）、`u64`（[`MemoryStats`] の公開シグネチャ）への
    /// 飽和キャストはこの読み取り時にのみ行う。したがって内部合計が
    /// 一時的に `u64::MAX` を超えて表示が飽和していても、その後に他の
    /// 確保が解放され内部合計が `u64` 範囲へ戻れば、次回の読み取りで
    /// 正しい値が復元される（表示の飽和が生存中アロケーションの計上を
    /// 永久に失わせることはない）。
    pub fn allocated_bytes(&self) -> u64 {
        u64::try_from(self.lock().current).unwrap_or(u64::MAX)
    }

    /// ピーク確保済みバイト数。[`MemoryStats::peak_allocated_bytes`] の実体。
    /// 飽和キャストの扱いは [`Self::allocated_bytes`] と同じ。
    pub fn peak_allocated_bytes(&self) -> u64 {
        u64::try_from(self.lock().peak).unwrap_or(u64::MAX)
    }

    /// ピーク値を現在値へリセットする。[`MemoryStats::reset_peak`] の実体。
    pub fn reset_peak(&self) {
        // 「以降の区間のピーク」を求める `reset_peak` の意図どおり、
        // 現在値まで引き下げる（0 に戻すと生存中のアロケーションが
        // 未計上のピークとして扱われてしまい、直後に allocated_bytes()
        // > peak_allocated_bytes() という矛盾した観測が生じるため避ける）。
        //
        // `current` の読み取りと `peak` への書き込みを同一ロック区間で
        // 行うため、他スレッドの `on_alloc()` はこの区間の前後どちらかで
        // 完全に直列化される（構造体コメント「同期方式」参照）。CAS の
        // 値一致による検出漏れが原理的に発生しない。
        let mut counters = self.lock();
        counters.peak = counters.current;
    }
}

/// 1 回の確保に対応する RAII ガード。構築時に `tracker.on_alloc(bytes)`、
/// `Drop` 時に `tracker.on_free(bytes)` を呼ぶことで、確保・解放の対応漏れ
/// （計上漏れ・二重減算）を構造的に排除する。
///
/// バックエンドの具体ハンドル型（`backend-cpu::memory::CpuBufferHandle` 等）
/// にフィールドとして埋め込み、ハンドル本体（`Vec<f32>` 等）の `Drop` と
/// 同時に解放計上されるようにする想定（`buffer.rs` モジュールコメント
/// 「解放方針（RAII 一本化）」と同じ設計判断）。
#[derive(Debug)]
pub struct TrackedAllocation {
    tracker: Arc<AllocationTracker>,
    // 要求された確保量をそのまま保持する。内部カウンタが `u128` で厳密な
    // ため（`AllocationTracker::on_alloc` の doc コメント参照）、`on_alloc`
    // は要求量を過不足なく計上でき、`applied delta` のような「実際に
    // 計上できた量」を別途追跡する必要がない。Drop 時にこの値をそのまま
    // `on_free` へ渡すことで、加算・減算は構造的に対称になる。
    bytes: u64,
}

impl TrackedAllocation {
    /// `bytes` バイトの確保を `tracker` に計上し、対応する RAII ガードを返す。
    /// `bytes == 0`（空ハンドル契約。`buffer.rs` モジュールコメント参照）でも
    /// 呼び出し自体は許容する（0 バイト加算は現在値・ピークいずれも変化
    /// させない no-op として自然に振る舞う）。
    pub fn new(tracker: Arc<AllocationTracker>, bytes: u64) -> Self {
        tracker.on_alloc(bytes);
        Self { tracker, bytes }
    }
}

impl Drop for TrackedAllocation {
    fn drop(&mut self) {
        self.tracker.on_free(self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn alloc_increases_current_and_peak() {
        let tracker = Arc::new(AllocationTracker::new());
        let guard = TrackedAllocation::new(Arc::clone(&tracker), 1024);

        assert_eq!(tracker.allocated_bytes(), 1024);
        assert_eq!(tracker.peak_allocated_bytes(), 1024);
        drop(guard);
    }

    #[test]
    fn peak_persists_after_free_while_current_drops() {
        let tracker = Arc::new(AllocationTracker::new());
        let guard = TrackedAllocation::new(Arc::clone(&tracker), 4096);
        drop(guard);

        assert_eq!(tracker.allocated_bytes(), 0, "解放後は current が 0 に戻る");
        assert_eq!(
            tracker.peak_allocated_bytes(),
            4096,
            "peak は解放後も過去最大値を保持する"
        );
    }

    #[test]
    fn peak_tracks_sum_of_concurrently_live_allocations() {
        let tracker = Arc::new(AllocationTracker::new());
        let a = TrackedAllocation::new(Arc::clone(&tracker), 100);
        let b = TrackedAllocation::new(Arc::clone(&tracker), 200);

        assert_eq!(tracker.allocated_bytes(), 300);
        assert_eq!(tracker.peak_allocated_bytes(), 300);

        drop(a);
        assert_eq!(tracker.allocated_bytes(), 200);
        assert_eq!(
            tracker.peak_allocated_bytes(),
            300,
            "1 本解放してもピークは同時生存時の合計を保つ"
        );
        drop(b);
    }

    #[test]
    fn reset_peak_rebases_to_current_value() {
        let tracker = Arc::new(AllocationTracker::new());
        let a = TrackedAllocation::new(Arc::clone(&tracker), 500);
        let b = TrackedAllocation::new(Arc::clone(&tracker), 500);
        drop(b);
        assert_eq!(tracker.peak_allocated_bytes(), 1000);

        tracker.reset_peak();
        assert_eq!(
            tracker.peak_allocated_bytes(),
            tracker.allocated_bytes(),
            "reset_peak 直後は peak == current"
        );

        let c = TrackedAllocation::new(Arc::clone(&tracker), 100);
        assert_eq!(tracker.peak_allocated_bytes(), 600);
        drop(a);
        drop(c);
    }

    #[test]
    fn zero_byte_allocation_is_a_no_op_for_counters() {
        let tracker = Arc::new(AllocationTracker::new());
        let guard = TrackedAllocation::new(Arc::clone(&tracker), 0);
        assert_eq!(tracker.allocated_bytes(), 0);
        assert_eq!(tracker.peak_allocated_bytes(), 0);
        drop(guard);
        assert_eq!(tracker.allocated_bytes(), 0);
    }

    #[test]
    fn drop_deducts_exactly_once() {
        let tracker = Arc::new(AllocationTracker::new());
        let guard = TrackedAllocation::new(Arc::clone(&tracker), 64);
        assert_eq!(tracker.allocated_bytes(), 64);
        drop(guard);
        assert_eq!(
            tracker.allocated_bytes(),
            0,
            "TrackedAllocation は Drop 経由でのみ減算されるため二重減算は起きない"
        );
    }

    /// 複数スレッドから同時に確保・解放しても panic せず、最終的な
    /// `current` が理論値（0）に一致することを確認するスモークテスト
    /// （`Mutex` による直列化がカウンタの一貫性を損なわないことの
    /// 実行時裏付け）。
    #[test]
    fn concurrent_alloc_free_smoke_test_converges_to_zero() {
        let tracker = Arc::new(AllocationTracker::new());
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let tracker = Arc::clone(&tracker);
                thread::spawn(move || {
                    for _ in 0..1000 {
                        let guard = TrackedAllocation::new(Arc::clone(&tracker), 8);
                        drop(guard);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("計測スレッドが panic せずに完了する");
        }

        assert_eq!(tracker.allocated_bytes(), 0);
        assert!(tracker.peak_allocated_bytes() >= 8);
    }

    /// `reset_peak()` が並行する確保を取りこぼさないことのテスト（`AllocationTracker` の doc「同期方式」参照）。
    /// スレッド A が確保を繰り返し生存させ続け、スレッド B が `reset_peak()` を連打し、
    /// 全スレッド join 後に `peak >= current` を検査する。各確保は join まで生存させ、
    /// `current` が確保スレッドの活動を反映した非自明な値になるようにする
    /// （即 drop すると `peak >= current` が競合の有無によらず自明に成立してしまう）。
    #[test]
    fn reset_peak_does_not_lose_concurrent_allocations() {
        let tracker = Arc::new(AllocationTracker::new());
        // ベースライン確保: テスト全体を通じて生存させ、current > 0 を保つ
        // （reset_peak が 0 側に潰れていないかも合わせて検査できる）。
        let baseline = TrackedAllocation::new(Arc::clone(&tracker), 1);

        let alloc_thread = {
            let tracker = Arc::clone(&tracker);
            thread::spawn(move || {
                // join まで生存させる: 即 drop すると current がベースラインのみに縮退し、
                // reset_peak との競合を検証できなくなる。
                let mut guards = Vec::with_capacity(2000);
                for _ in 0..2000 {
                    guards.push(TrackedAllocation::new(Arc::clone(&tracker), 64));
                }
                guards
            })
        };
        let reset_thread = {
            let tracker = Arc::clone(&tracker);
            thread::spawn(move || {
                for _ in 0..2000 {
                    tracker.reset_peak();
                }
            })
        };

        let guards = alloc_thread
            .join()
            .expect("確保スレッドが panic せずに完了する");
        reset_thread
            .join()
            .expect("reset_peak スレッドが panic せずに完了する");

        assert!(
            tracker.peak_allocated_bytes() >= tracker.allocated_bytes(),
            "全スレッド join 後は peak >= current が成立するはず \
             （peak={}, current={}）",
            tracker.peak_allocated_bytes(),
            tracker.allocated_bytes()
        );
        // guards 生存中（drop 前）の current は「ベースライン + 2000 件分」
        // に達しているはずであり、alloc スレッドの確保が実際に join まで
        // 生き続けていたことを裏付ける（このアサーションがないと Vec に
        // 集めた意図がテストコード上で検証されないまま暗黙の前提になる）。
        assert_eq!(
            tracker.allocated_bytes(),
            1 + 2000 * 64,
            "join 直後・drop 前は全確保が生存しているはず"
        );
        drop(guards);
        drop(baseline);
    }

    /// `u64::MAX` 飽和中に確保されたアロケーションが、他の確保の解放で `current` に空きができた後も
    /// 計上され続けることのテスト（`MemoryCounters` の doc「内部表現を `u128` にする理由」参照）。
    /// `allocated_bytes()` は生存中アロケーションの合計を返す契約で、`guard`（1 バイト）は `huge` を
    /// drop した後も生存するため、`base`（500）+ `guard`（1）= 501 が返るべきである。
    #[test]
    fn saturated_allocation_is_recounted_once_headroom_reopens() {
        let tracker = Arc::new(AllocationTracker::new());
        // 飽和発生前に非ゼロの生存アロケーションを作る（部分飽和状態の
        // 土台）。
        let base = TrackedAllocation::new(Arc::clone(&tracker), 500);
        assert_eq!(tracker.allocated_bytes(), 500);

        let huge = TrackedAllocation::new(Arc::clone(&tracker), u64::MAX);
        assert_eq!(
            tracker.allocated_bytes(),
            u64::MAX,
            "内部合計が u64 範囲を超えるため表示は u64::MAX に飽和する"
        );

        let guard = TrackedAllocation::new(Arc::clone(&tracker), 1);
        // 飽和中の確保でも表示は変わらず u64::MAX のまま（内部カウンタは
        // u128 で厳密に 1 バイト分加算されているが、表示はまだ飽和圏内）。
        assert_eq!(tracker.allocated_bytes(), u64::MAX);

        drop(huge);
        // huge を解放すると内部合計が u64 範囲へ戻り、base（500）+
        // guard（1）= 501 が正しく復元される。guard は飽和中に確保された
        // アロケーションだが、数え落とされずに反映されている。
        assert_eq!(
            tracker.allocated_bytes(),
            501,
            "base（500）と guard（1）が両方とも生存しているため 501 になるはず"
        );

        drop(guard);
        assert_eq!(tracker.allocated_bytes(), 500);

        drop(base);
        assert_eq!(tracker.allocated_bytes(), 0);
    }

    /// 上記テストの非飽和版: 内部合計が `u64` 範囲に収まる通常の確保・
    /// 解放順序では表示上の飽和が一切発生せず、複数の生存中アロケーション
    /// のうち 1 本を解放しても残りの計上が正しく残ることを確認する
    /// （非飽和経路での回帰防止）。
    #[test]
    fn non_saturated_allocations_track_exact_requested_bytes() {
        let tracker = Arc::new(AllocationTracker::new());
        let a = TrackedAllocation::new(Arc::clone(&tracker), 1_000);
        let b = TrackedAllocation::new(Arc::clone(&tracker), 2_000);
        assert_eq!(tracker.allocated_bytes(), 3_000);

        drop(a);
        assert_eq!(
            tracker.allocated_bytes(),
            2_000,
            "a の解放分のみが減算され b の計上は生存し続ける"
        );
        drop(b);
        assert_eq!(tracker.allocated_bytes(), 0);
    }
}
