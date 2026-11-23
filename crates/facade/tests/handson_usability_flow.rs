//! ハンズオンでつまずいた書き方が、公開面だけでそのまま動くことを 1 本にまとめて固定する結合テスト
//! （イシュー #4356・親 #4346。決定記録 `docs/facade-handson-usability-decision.md`）。
//!
//! 役割: #4351〜#4355 の個別の受入テストは内部クレート（`fandhe_ai_autodiff` 等）やベンチ用 RNG も
//! 使うため、「利用者が `fandhe_ai::*` だけで書いた手順がつながって通る」ことは別に保証されていない。
//! 本テストは `fandhe_ai`・`std`・テスト共有の `mod common` だけを import し、次を 1 つの流れで通す。
//!
//! 1. `FitConfig::default()` のビルダー指定と、`EarlyStopping` が止めた epoch の取得（`History::stopped_epoch`）
//! 2. `&str` のパスでの safetensors 保存・読み込み
//! 3. `&str` のパスでの ONNX export／import と、`input_names`／`output_names` だけで組んだ feed の実行
//! 4. 公開の `fandhe_ai::Tape` だけでの `DeviceParamStore` の常駐更新（構築→forward→backward→Adam→同期）
//!
//! 個々の契約（5 入口の等価性・エラー種別など）の網羅は既存の受入テストが担い、ここは「書き方が動く」ことだけを見る。
//! データは添字の算術で作り、重みは `add_linear` の固定シードで決めるため、グローバル RNG に依存しない。
//! 手順 4 の Metal・CUDA 実機版は `#[ignore]` で分離する（CI では実行しない）。

mod common;
#[path = "common/tolerance.rs"]
mod tolerance;

use std::collections::HashMap;
use std::path::PathBuf;

use common::temp_dir::TempDirGuard;
use fandhe_ai::compat::{Callback, EarlyStopping, FitConfig, Loss, Monitor, Optimizer, Sequential};
use fandhe_ai::interop::onnx::{OnnxExportOptions, OnnxModel, OnnxValue};
use fandhe_ai::interop::safetensors::{
    load_safetensors_f32_from_path, save_safetensors_f32_to_path,
};
use fandhe_ai::optim::{AdamConfig, SgdConfig};
use fandhe_ai::{Device, Tape, Tensor};
use tolerance::close;

const N: usize = 8;
const D_IN: usize = 3;
const D_OUT: usize = 2;

/// 添字だけで決まる入力（グローバル RNG を使わない）。
fn data(n: usize, offset: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i + offset) % 7) as f32 * 0.25 - 0.75)
        .collect()
}

fn xy() -> (Tensor<f32>, Tensor<f32>) {
    (
        Tensor::new(data(N * D_IN, 0), &[N, D_IN]).unwrap(),
        Tensor::new(data(N * D_OUT, 3), &[N, D_OUT]).unwrap(),
    )
}

/// `Linear→ReLU→Linear` を SGD・MSE で compile した状態で返す。重みは `seed` で決まる。
fn model(seed: u64) -> Sequential {
    let mut m = Sequential::new()
        .add_linear(D_IN, 4, seed)
        .unwrap()
        .add_relu()
        .add_linear(4, D_OUT, seed + 1)
        .unwrap();
    m.compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
        .unwrap();
    m
}

/// UTF-8 で表せるディレクトリ。TMPDIR が非 UTF-8 なら `CARGO_TARGET_TMPDIR` 配下へ切り替える。
fn utf8_dir() -> (TempDirGuard, PathBuf) {
    let g = TempDirGuard::new("handson");
    if g.path().to_str().is_some() {
        let p = g.path().to_path_buf();
        return (g, p);
    }
    let parent = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&parent).expect("フォールバックの親を作成できない");
    let g = TempDirGuard::new_in(&parent, "handson");
    let p = g.path().to_path_buf();
    assert!(p.to_str().is_some(), "フォールバックも UTF-8 で表せない");
    (g, p)
}

fn flat(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().expect("連続メモリ").to_vec()
}

/// 手順 1: `FitConfig::default()` のビルダー指定と停止 epoch の取得。
fn step_fit_and_stopped_epoch() {
    let (x, y) = xy();

    let mut stopped = model(11);
    let mut cbs = [Callback::EarlyStopping(
        EarlyStopping::new(1)
            .monitor(Monitor::Loss)
            .min_delta(1e30)
            .unwrap(),
    )];
    let h = stopped
        .fit_with_callbacks(
            &x,
            &y,
            FitConfig::default().epochs(10).batch_size(4),
            None,
            &mut cbs,
        )
        .unwrap();
    assert_eq!(h.stopped_epoch, Some(1), "epoch 1 で止まるはず");
    assert_eq!(h.loss.len(), 2);

    let mut full = model(11);
    let h = full
        .fit(&x, &y, FitConfig::default().epochs(2).batch_size(4))
        .unwrap();
    assert_eq!(h.stopped_epoch, None, "完走時は None");
    assert_eq!(h.loss.len(), 2);

    // batch_size(4) が実際に効いていること（8 サンプル → 1 epoch 2 バッチ）を、更新後の重みで固定する。
    // 期待値は batch_size の指定に依存させない: 入力を前半 4 件・後半 4 件に切り分け、それぞれを
    // 既定バッチサイズ（32 ≥ 4 件）の 1 バッチとして順に fit する（SGD は momentum なしで状態を持たず、
    // shuffle なしの既定なので 2 epoch 分は 4 回の 1 バッチ更新）。
    let (xv, yv) = (flat(&x), flat(&y));
    let half = |v: &[f32], width: usize, second: bool| {
        let n = 4 * width;
        let part = if second { &v[n..] } else { &v[..n] };
        Tensor::new(part.to_vec(), &[4, width]).unwrap()
    };
    let mut by_hand = model(11);
    for _ in 0..2 {
        for second in [false, true] {
            by_hand
                .fit(
                    &half(&xv, D_IN, second),
                    &half(&yv, D_OUT, second),
                    FitConfig::default().epochs(1),
                )
                .unwrap();
        }
    }
    let sorted_bits = |m: &Sequential| {
        let mut v: Vec<(String, Vec<u32>)> = m
            .state_dict()
            .iter()
            .map(|(k, t)| (k.clone(), flat(t).iter().map(|f| f.to_bits()).collect()))
            .collect();
        v.sort();
        v
    };
    assert_eq!(
        sorted_bits(&full),
        sorted_bits(&by_hand),
        "batch_size(4) の 2 epoch は 1 バッチずつ 4 回更新した結果と bit 一致するはず"
    );

    // 既定の batch_size(32) では 8 件が 1 バッチになり、同じ 2 epoch でも結果が変わる。
    let mut one_batch = model(11);
    one_batch
        .fit(&x, &y, FitConfig::default().epochs(2))
        .unwrap();
    assert_ne!(
        sorted_bits(&full),
        sorted_bits(&one_batch),
        "バッチ分割が効いていれば 1 バッチ学習とは結果が異なるはず"
    );
}

/// 手順 2: `&str` のパスでの safetensors 往復。読み込み前後で predict が変わることも見る。
fn step_safetensors_str_path(dir: &std::path::Path) {
    let (x, _) = xy();
    let src = model(21);
    let owned = dir.join("w.safetensors").to_str().unwrap().to_string();
    let path: &str = &owned;
    save_safetensors_f32_to_path(path, &src.state_dict()).unwrap();
    let loaded = load_safetensors_f32_from_path(path).unwrap();

    let mut dst = model(99);
    let before = flat(&dst.predict(&x).unwrap());
    let want = flat(&src.predict(&x).unwrap());
    assert_ne!(before, want, "別シードなら読み込み前は異なるはず");
    dst.load_state_dict(loaded).unwrap();
    let after = flat(&dst.predict(&x).unwrap());
    assert_eq!(after.len(), want.len());
    for (a, b) in after.iter().zip(&want) {
        assert_eq!(a.to_bits(), b.to_bits(), "読み込み後は bit 一致するはず");
    }
}

/// 手順 3: `&str` のパスでの ONNX 往復と、返された名前だけで組んだ feed の実行。
fn step_onnx_names_and_run(dir: &std::path::Path) {
    let (x, _) = xy();
    let seq = model(31);
    let owned = dir.join("m.onnx").to_str().unwrap().to_string();
    let path: &str = &owned;
    OnnxModel::from_sequential(&seq)
        .unwrap()
        .to_path(path, &OnnxExportOptions::default())
        .unwrap();
    let m = OnnxModel::from_path(path).unwrap();
    assert_eq!(m.input_names(), ["input"]);
    assert_eq!(m.output_names(), ["output"]);

    let feeds: HashMap<String, OnnxValue> = m
        .input_names()
        .into_iter()
        .map(|n| (n.to_string(), OnnxValue::F32(x.clone())))
        .collect();
    let out = m.run(feeds).unwrap();
    let mut keys: Vec<&str> = out.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, m.output_names());

    // 結果は output_names() が返した名前で取り出す（固定キーに依存しない手順）。
    let out_name = m.output_names()[0];
    let got = match &out[out_name] {
        OnnxValue::F32(t) => t.clone(),
        other => panic!("F32 出力のはず: {other:?}"),
    };
    let want = seq.predict(&x).unwrap();
    assert_eq!(got.shape(), want.shape());
    for (a, b) in flat(&got).into_iter().zip(flat(&want)) {
        assert!(close(a, b), "ONNX 出力と predict が不一致: {a} vs {b}");
    }
}

/// 手順 4: 公開 `Tape` だけでの `DeviceParamStore` 常駐更新。`Sequential::init_device_param_store` の
/// doctest と同じ閉形式（`Linear(1,1)`・w=0.5・b=0.1・損失 `sum`・Adam `lr=0.1`）で手計算の期待値と突き合わせる。
fn device_param_store_flow(make_tape: impl Fn() -> Tape) {
    let config = AdamConfig {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
    };
    for (x, want_w, want_b) in [(2.0_f32, 0.4_f32, 0.0_f32), (-2.0, 0.6, 0.0)] {
        let mut m = Sequential::new().add_linear(1, 1, 7).unwrap();
        m.apply_parameters(vec![
            Tensor::new(vec![0.5_f32], &[1, 1]).unwrap(),
            Tensor::new(vec![0.1_f32], &[1]).unwrap(),
        ])
        .unwrap();

        let tape = make_tape();
        let mut store = m.init_device_param_store(&tape).unwrap();

        let before = tape.sync_device_param_store_to_host(&store).unwrap();
        assert_eq!(before.len(), 2);
        assert_eq!(before[0].shape(), &[1, 1]);
        assert_eq!(before[1].shape(), &[1]);
        assert!(close(flat(&before[0])[0], 0.5));
        assert!(close(flat(&before[1])[0], 0.1));

        let input = tape.var(&Tensor::new(vec![x], &[1, 1]).unwrap());
        let pred = m.forward_resident(&tape, &input, &mut store).unwrap();
        let loss = pred.sum(None).unwrap();
        let grads = tape.backward_device_param_store(&loss, &store).unwrap();
        tape.step_device_param_store_adam(&mut store, &grads, &config)
            .unwrap();

        let after = tape.sync_device_param_store_to_host(&store).unwrap();
        assert_eq!(after.len(), 2);
        assert_eq!(after[0].shape(), &[1, 1]);
        assert_eq!(after[1].shape(), &[1]);
        assert!(close(flat(&after[0])[0], want_w), "weight: x={x}");
        assert!(close(flat(&after[1])[0], want_b), "bias: x={x}");
    }
}

#[test]
fn handson_snippets_work_as_written() {
    step_fit_and_stopped_epoch();
    let (_guard, dir) = utf8_dir();
    step_safetensors_str_path(&dir);
    step_onnx_names_and_run(&dir);
    device_param_store_flow(fandhe_ai::tape);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn device_param_store_flow_on_metal() {
    device_param_store_flow(|| {
        fandhe_ai::tape_for(Device::Metal).expect("Metal デバイスが利用可能であるはず")
    });
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn device_param_store_flow_on_cuda() {
    device_param_store_flow(|| {
        fandhe_ai::tape_for(Device::Cuda(0)).expect("CUDA デバイスが利用可能であるはず")
    });
}
