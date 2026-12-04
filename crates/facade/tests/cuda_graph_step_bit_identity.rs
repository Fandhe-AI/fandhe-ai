//! 学習 step を CUDA Graph capture 経路（opt-in ON）と非 capture 経路（opt-in OFF）で実行し、
//! 10 step の損失・勾配・パラメータが bit 同一であることを facade 公開 API 経由で検証する
//! 実機テスト。
//!
//! `crates/facade/tests/device_param_store_train.rs`（CPU・`fandhe_ai::tape()`）と同じ学習ループ
//! 構成を `fandhe_ai::tape_for(Device::Cuda(0))` へ差し替えたもの（共有ヘルパーは
//! `tests/cuda_graph_step_common/mod.rs`）。capture できるのは update 区間
//! （`sgd_step_device_tracked`）のみで forward／backward は対象外
//! （`docs/backend-cuda-graph-step-capture-design.md` §1・§3.2）のため、bit 同一性は
//! 「同じ update カーネル・同じポインタへ同じ引数で launch される」という構成上の保証
//! （同 doc §4.5）の直接検証となる。
//!
//! 2 GPU 構成の機械比較テスト（`graph_capture_matches_eager_baseline_bit_identical_across_two_gpus`）は
//! **別ファイル**（`tests/cuda_graph_step_two_gpu_bit_identity.rs`）にある（理由は分離先ファイル・
//! `cuda_graph_step_common/mod.rs` 冒頭コメント参照）。
//!
//! **opt-in はプロセス内で最初の CUDA デバイス初期化より前に設定する必要がある**
//! （`fandhe_ai::set_cuda_graph_step_enabled` doc 参照）。単一 GPU 構成（DGX Spark GB10 等）では
//! 別 ordinal を使う構成が成立しないため、実運用は「本ファイルを 2 回、環境変数
//! `FANDHE_AI_CUDA_GRAPH_STEP` の有無で切り替えてそれぞれ 1 プロセスとして実行し、出力 JSON を
//! 突合する」形を取る（`--nocapture` で loss ログを標準出力へ出す）。
//!
//! **各テストは必ず `--exact` を付けて単独実行すること**: `eager_baseline`・`graph_capture`・
//! `graph_capture_completes_training_loop_without_error` の 3 関数名はいずれも文字列
//! `graph_capture` を含むため、`--exact` なしの部分一致フィルタは複数関数を同一プロセス・
//! 並行スレッドで選んでしまう。各テストはプロセスワイドな opt-in フラグ
//! （`fandhe_ai::set_cuda_graph_step_enabled`）と「最初のデバイス初期化より前に固定される」
//! 前提を持つため、並行実行されると（a）ある関数が観測する opt-in の値が不定になる、
//! （b）「最初のデバイス初期化」がどのテストで発生するか実行順序に依存する、という形で
//! 検証契約が崩れる（`--test-threads=1` だけでは実行順序が非決定的なまま）。
//!
//! 実行コマンド（DGX Spark GB10 等 CUDA 実機。`docs/real-hardware-
//! verification-env.md` の手順に従う）:
//!
//! ```sh
//! # 非 capture 経路（比較の基準値）
//! cargo test -p fandhe-ai --release --test cuda_graph_step_bit_identity \
//!   -- --ignored --nocapture --exact eager_baseline
//!
//! # capture 経路（opt-in ON。同一プロセス内で最初のデバイス初期化前に
//! # 設定されるよう、テスト関数の先頭で `set_cuda_graph_step_enabled(true)`
//! # を呼ぶ）
//! FANDHE_AI_CUDA_GRAPH_STEP=1 \
//! cargo test -p fandhe-ai --release --test cuda_graph_step_bit_identity \
//!   -- --ignored --nocapture --exact graph_capture
//!
//! # 弱い受け入れ条件（opt-in ON で学習ループが最後まで通る）の単独確認
//! cargo test -p fandhe-ai --release --test cuda_graph_step_bit_identity \
//!   -- --ignored --nocapture --exact graph_capture_completes_training_loop_without_error
//! ```
//!
//! 両者の標準出力（loss 列・各 step の入力勾配・各 step の重み勾配・各 step 完了直後のパラメータ・
//! 最終パラメータのビット表現）を比較し、完全一致することを確認する。
//!
//! **単一 GPU 環境での自動比較**: 上記 2 コマンドの手動実行と目視比較では検出漏れのリスクがあるため、
//! `scripts/verify-cuda-graph-step-bit-identity.sh`
//! （CUDA 実機限定・通常 CI では実行しない）が両プロセスを順に実行し
//! `step[...].loss.bits`／`step[...].param[...][...].bits`／`final.param[...][...].bits` の
//! 全行を機械的に diff する。不一致があれば非ゼロ終了する（fail-closed）。2 GPU 搭載機での
//! 機械比較は `cuda_graph_step_two_gpu_bit_identity.rs`（`assert_eq!` による同一プロセス内比較）が担う。

#[path = "cuda_graph_step_common/mod.rs"]
mod cuda_graph_step_common;

use cuda_graph_step_common::{LR, STEPS, print_bit_identity_report, train_on_cuda};

/// 非 capture 経路（opt-in OFF。既定）の基準値を出力する。
///
/// `FANDHE_AI_CUDA_GRAPH_STEP` が未設定であれば opt-in は既定 OFF の
/// ままのはず（`--exact` 単独実行が前提。ファイル冒頭コメント参照）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須。docs/real-hardware-verification-env.md 参照。--exact 単独実行必須"]
fn eager_baseline() {
    assert!(
        !fandhe_ai::cuda_graph_step_enabled(),
        "本テストは opt-in OFF（既定）の基準値を記録する。環境変数 \
         FANDHE_AI_CUDA_GRAPH_STEP を設定せずに実行すること"
    );
    let (log, per_step_dinput, per_step_grads, per_step_params, final_params) =
        train_on_cuda(0, STEPS, LR);
    print_bit_identity_report(
        "eager (opt-in OFF)",
        &log,
        &per_step_dinput,
        &per_step_grads,
        &per_step_params,
        &final_params,
    );
}

/// capture 経路（opt-in ON）を実行する。`FANDHE_AI_CUDA_GRAPH_STEP=1`
/// を設定した別プロセスとして実行することを想定する
/// （`fandhe_ai::set_cuda_graph_step_enabled` は「最初のデバイス初期化
/// より前」の制約があるため、同一プロセス内で `eager_baseline` の後に
/// 実行しても capture は成立しない。`--exact` 単独実行が前提。ファイル
/// 冒頭コメント参照）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須。FANDHE_AI_CUDA_GRAPH_STEP=1 の別プロセスで --exact 単独実行すること"]
fn graph_capture() {
    assert!(
        fandhe_ai::cuda_graph_step_enabled(),
        "本テストは opt-in ON（環境変数 FANDHE_AI_CUDA_GRAPH_STEP=1）の \
         別プロセスとして実行すること"
    );
    let (log, per_step_dinput, per_step_grads, per_step_params, final_params) =
        train_on_cuda(0, STEPS, LR);
    print_bit_identity_report(
        "graph capture (opt-in ON)",
        &log,
        &per_step_dinput,
        &per_step_grads,
        &per_step_params,
        &final_params,
    );
}

/// 同一プロセス内でも検証できる範囲の簡易チェック: opt-in を
/// 明示的に ON へ設定してから学習ループを走らせ、少なくとも
/// `BackendError::Unsupported`（opt-in ON だが legacy stream のまま等
/// の設定順序ミス）を起こさずに完走することを確認する（bit 同一性
/// そのものはプロセスを跨いだ突合〈`eager_baseline`／`graph_capture`〉
/// または 2 GPU 機械比較〈`cuda_graph_step_two_gpu_bit_identity.rs`〉に
/// 委ねる。本テストは「opt-in ON の状態で学習ループが最後まで通る」
/// という弱い受け入れ条件のみを 1 プロセスで検証する）。
///
/// **opt-in を明示的に OFF へ戻す処理は行わない**: `set_cuda_graph_step_enabled(false)` は
/// プロセスワイドなグローバル状態を書き換えるため、他テストが同一プロセス・並行スレッドで
/// 選ばれた場合（フィルタの部分一致。ファイル冒頭コメント参照）に競合を起こす。本ファイルは
/// 各テストを `--exact` で単独実行する契約のため、プロセス終了時に破棄される opt-in フラグを
/// リセットする必要自体がない。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須。単独プロセスで --exact 単独実行すること（opt-in をプロセスワイドに変更するため）"]
fn graph_capture_completes_training_loop_without_error() {
    fandhe_ai::set_cuda_graph_step_enabled(true);
    let (log, _per_step_dinput, _per_step_grads, _per_step_params, _final_params) =
        train_on_cuda(0, STEPS, LR);
    assert_eq!(log.len(), STEPS);
    for loss in &log {
        assert!(loss.is_finite(), "loss must remain finite: {loss}");
    }
}
