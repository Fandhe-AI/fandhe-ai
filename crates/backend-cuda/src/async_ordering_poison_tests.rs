//! `invalidate_with` の drain・ストリーム完了同期（b'）を実 CUDA クロージャで検証する
//! （設計文書 `docs/backend-cuda-async-execution-design.md` §8 T3i）。
//!
//! `context_cache.rs` の子モジュール（`#[path]` 宣言。`jit_cache_regression_tests.rs` と
//! 同じ配置）。[`super::OrdinalRegistry`]・[`super::invalidate_with`]・
//! [`super::ProbeFailure`] がモジュール非公開で、`tests/` 配下の統合テストから
//! アクセスできないため。
//!
//! 呼び出し側の拒否経路（GPU 不要・CI 常時実行）は `ops.rs` の `#[cfg(test)] mod tests`
//! にある（既存ヘルパー〈`unique_test_ordinal`・`EmptyHandle`・`sticky_driver_error`〉を
//! 再利用するため）。本ファイルには置かない。

use std::sync::Arc;

use super::{OrdinalRegistry, Phase, ProbeFailure, invalidate_with};
use crate::device::CudaDevice;
use crate::sgd::{CudaSgd, SgdKernelParams};

/// `invalidate_with` に実 `device.stream().synchronize()` を渡した配線の実機確認。
///
/// 残作業（多数の launch-only SGD カーネル）を抱えた状態でも `Ok(())` を返し、
/// `generation` がちょうど 1 進み、`phase` が `Active` へ復帰し、最終的な計算結果
/// （決定的な期待値）が正しく読めることを確かめる。
///
/// 限界: ordinal ごとに単一の in-order ストリームのため、復帰後の D2H は `sync` を
/// 呼んだかに関わらず先行カーネルの後に実行される。「値が正しい」ことや経過時間の
/// 下限では `sync` の有無を判別できない（閾値が環境依存でフレーキーになる）。
/// `sync` が呼ばれること・`probe` より前であること・失敗時は `probe` を呼ばず恒久
/// poison へ倒すことは、`context_cache.rs` の `poison_state_tests`（GPU 非依存モック）
/// が検証している（設計文書 `docs/backend-cuda-async-execution-design.md` §2.1・§3）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn invalidate_with_real_stream_sync_drains_pending_launches_and_reactivates() {
    let device =
        CudaDevice::new(0).expect("CUDA device 0 must be available on ignored test runner");
    let sgd = CudaSgd::new(&device).expect("CudaSgd::new must succeed on real hardware");
    let stream = device.stream().clone();

    // 実行時間を確保するため大きめの numel を使う（数百万要素）。
    const NUMEL: usize = 8 * 1024 * 1024;
    const STEPS: usize = 100;

    let mut param = stream
        .clone_htod(&vec![0.0f32; NUMEL])
        .expect("alloc param");
    let grad = stream.clone_htod(&vec![1.0f32; NUMEL]).expect("alloc grad");

    let params = SgdKernelParams {
        lr: 1.0,
        momentum: 0.0,
        dampening: 0.0,
        weight_decay: 0.0,
        nesterov: false,
        is_first_step: true,
    };

    // launch-only（同期なし）で連鎖投入する。momentum == 0.0 のため
    // velocity は不要（`sgd.rs::CudaSgd::run` 参照）。lr=1.0・grad=1.0・
    // weight_decay=0.0 なので各ステップで param -= 1.0（決定的）。
    for _ in 0..STEPS {
        sgd.run(
            crate::memory::CudaArgMut::SliceMut(&mut param),
            crate::memory::CudaArg::Slice(&grad),
            None,
            &params,
        )
        .expect("cuda sgd launch must succeed on real hardware");
    }

    // 独立レジストリ（グローバル `ordinal_registry()` とは無関係。並走
    // する他の実機テスト・並行イシュー実装の ordinal 0/1 の状態機械へ
    // 干渉しない。イシュー #1014 実装計画 §3 方針 3 の判断）。
    let registry = OrdinalRegistry::new();
    let ordinal = 0usize; // registry 内で閉じたキーであり他の ordinal とは無関係。

    let stream_for_sync = Arc::clone(&stream);
    let result = invalidate_with(
        &registry,
        ordinal,
        // b'. ストリーム完了同期（実 CUDA）。
        move || {
            stream_for_sync
                .synchronize()
                .map_err(|_| ProbeFailure::Sticky)
        },
        // c. 実処理プローブ（本テストでは検証しない部分のため常に成功）。
        || Ok(()),
    );
    assert!(
        result.is_ok(),
        "実ストリームの sync クロージャが成功する限り invalidate_with は Ok を         返すはず: {result:?}"
    );

    {
        let cell = registry.entry(ordinal).expect("entry must succeed");
        let state = cell.0.lock().expect("mutex must not be poisoned");
        assert_eq!(
            state.generation, 1,
            "sync・probe の双方が成功した invalidate_with は generation を             ちょうど 1 進めるはず"
        );
        assert_eq!(
            state.phase,
            Phase::Active,
            "sync・probe の双方が成功した invalidate_with は phase を Active へ             復帰させるはず"
        );
    }

    // `invalidate_with` 復帰後に読み出す（上記の限界注記のとおり、この
    // 値の正しさ自体は sync クロージャの呼び出し有無を判別しないが、
    // 「実 CUDA クロージャを渡した呼び出しが少なくとも壊れていない」
    // ことの確認として残す）。
    //
    // `clone_dtoh` は `cuMemcpyDtoHAsync` を発行する非同期 API で、`invalidate_with` に
    // 渡した `sync` クロージャは先行する SGD launch 群のみを待つ。D2H コピー自体の完了は
    // 別途保証されないため、`memory.rs::readback`（D2H 読み出し全経路が共有する唯一の
    // 同期点）と同じ `clone_dtoh` → `synchronize` の順（逆順ではコピーの完了を待てない）で
    // ホスト側 `Vec` を確定させてから検査する。
    let host: Vec<f32> = {
        let host = stream.clone_dtoh(&param).expect("readback must succeed");
        stream
            .synchronize()
            .expect("post-readback synchronize must succeed");
        host
    };
    let expected = -(STEPS as f32);
    for (i, &v) in host.iter().enumerate().take(8) {
        assert!(
            (v - expected).abs() < 1e-3,
            "param[{i}] = {v}, expected {expected} after {STEPS} steps"
        );
    }
}
