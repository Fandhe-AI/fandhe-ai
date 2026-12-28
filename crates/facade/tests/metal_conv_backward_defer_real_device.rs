//! Metal で conv 逆伝播 3 本の読み戻しを遅らせた走査（`backward_run` の保留・一括読み戻し）が、
//! 遅らせない従来の走査と全 Var の勾配で bit 一致することを固定する（イシュー #5006）。
//! 融合 Op（`conv1d_relu_masked_max`）3 本と、続く cat・dropout・全結合の完了待ちの回数も固定する。
//! CPU テープとは REQ-2 統一複合判定で突合する（参考）。
//!
//! ```sh
//! cargo test -p fandhe-ai --release --test metal_conv_backward_defer_real_device -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use fandhe_ai::{Device, Tensor};
use fandhe_ai_autodiff::conv_backward_resident::__conv_backward_defer_scope;
use fandhe_ai_autodiff::conv_pool_fused::__conv_pool_fused_stats_take;

/// `(N, L, E, COUT)`。融合 Op は小さい形を受けないので、C3 と同じ大きさにする。
const CONV_DIMS: (usize, usize, usize, usize) = (4, 24, 8, 6);
const FUSED_DIMS: (usize, usize, usize, usize) = (64, 135, 64, 128);
const KS: [usize; 3] = [3, 5, 7];

/// 完了待ちの計数はプロセス全体なので、数える試験を 1 件ずつ流す。
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// GPU の完了待ちの累計。
fn waits() -> usize {
    fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
        .unwrap()
        .wait_until_completed
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 20001) as f32 - 10000.0) / 5000.0
        })
        .collect()
}

fn t(seed: u64, dims: &[usize]) -> Tensor<f32> {
    Tensor::new(fill(seed, dims.iter().product()), dims).unwrap()
}

/// 全葉・中間 Var の勾配（f32 値）と、逆伝播の間の GPU の完了待ちの回数（プロセス全体の計数）を返す。
/// `defer` が偽なら従来どおり 1 本ごとに読み戻す。`fused` は各枝を融合 Op で組む。
fn run(device: Device, defer: bool, fused: bool) -> (Vec<Vec<f32>>, usize) {
    let (n, l, e, cout) = if fused { FUSED_DIMS } else { CONV_DIMS };
    let tape = fandhe_ai::tape_for(device).unwrap();
    let emb = tape.var(&t(1, &[n, l, e]));
    let ws: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(10 + k as u64, &[cout, e, k])))
        .collect();
    let bs: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(20 + k as u64, &[cout])))
        .collect();
    let x = emb.transpose(1, 2).unwrap();
    let mut acc: Option<fandhe_ai::Var<'_>> = None;
    for (i, &k) in KS.iter().enumerate() {
        let m = if fused {
            x.conv1d_relu_masked_max(&ws[i], Some(&bs[i]), k / 2, None)
                .unwrap()
        } else {
            let y = x.conv1d(&ws[i], Some(&bs[i]), 1, k / 2, 1, 1).unwrap();
            y.relu().max(Some(2)).unwrap()
        };
        let s = m.sum(None).unwrap();
        acc = Some(match acc {
            Some(a) => a.add(&s).unwrap(),
            None => s,
        });
    }
    let loss = acc.unwrap();
    // 遅延評価の順伝播が残す待ちを、逆伝播の計数へ混ぜない。
    let _ = loss.value();
    let _guard = __conv_backward_defer_scope(defer);
    let before = waits();
    let grads = tape.backward(&loss).unwrap();
    let waited = waits() - before;
    let stats = __conv_pool_fused_stats_take();
    if fused && device == Device::Metal {
        assert_eq!(
            (stats.fwd_fused, stats.bwd_sparse_backend),
            (3, 3),
            "{stats:?}"
        );
    }
    let mut vars = vec![emb, x];
    vars.extend(ws.iter().copied());
    vars.extend(bs.iter().copied());
    let grads = vars
        .iter()
        .map(|v| {
            grads
                .get(v)
                .unwrap()
                .unwrap()
                .contiguous()
                .as_slice()
                .unwrap()
                .to_vec()
        })
        .collect();
    (grads, waited)
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|g| g.iter().map(|f| f.to_bits()).collect())
        .collect()
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn deferred_conv_backward_matches_immediate_bit_exact_metal() {
    let _serial = serial();
    for fused in [false, true] {
        let (deferred, waits_on) = run(Device::Metal, true, fused);
        let (immediate, waits_off) = run(Device::Metal, false, fused);
        assert_eq!(bits(&deferred), bits(&immediate), "全 Var の勾配");
        if fused {
            assert_eq!((waits_off, waits_on), (3, 1), "融合 3 本の完了待ち");
        }

        // 参考: CPU との REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）。
        let (cpu, _) = run(Device::Cpu, true, fused);
        for (i, (m, c)) in deferred.iter().zip(&cpu).enumerate() {
            fandhe_ai_backend_cpu::assert_parity(&format!("勾配 #{i} vs CPU"), m, c);
        }
    }
}

/// 融合順伝播 3 本 → cat → dropout → 全結合（C3 の分類器の形）を流し、途中の値・損失・全勾配の bit と、
/// (出力を読むまで, 逆伝播) の完了待ちの回数を返す。`transposed` は全結合の重みを転置 view で渡す。
fn run_forward(defer: bool, classes: usize, transposed: bool) -> (Vec<Vec<u32>>, (usize, usize)) {
    let (n, l, e, cout) = FUSED_DIMS;
    let tape = fandhe_ai::tape_for(Device::Metal).unwrap();
    let _guard = __conv_backward_defer_scope(defer);
    fandhe_ai_autodiff::manual_seed(7);
    let emb = tape.var(&t(1, &[n, l, e]));
    let x = emb.transpose(1, 2).unwrap();
    let head_w = if transposed {
        let w = tape.var(&t(30, &[classes, 3 * cout]));
        w.transpose(0, 1).unwrap()
    } else {
        tape.var(&t(30, &[3 * cout, classes]))
    };
    let head_b = tape.var(&t(31, &[classes]));
    let params: Vec<_> = KS
        .iter()
        .map(|&k| {
            let w = tape.var(&t(10 + k as u64, &[cout, e, k]));
            (k, w, tape.var(&t(20 + k as u64, &[cout])))
        })
        .collect();
    let mut vars = vec![emb, head_w, head_b];
    vars.extend(params.iter().flat_map(|&(_, w, b)| [w, b]));
    let before = waits();
    let ys: Vec<_> = params
        .iter()
        .map(|(k, w, b)| x.conv1d_relu_masked_max(w, Some(b), k / 2, None).unwrap())
        .collect();
    let cat = fandhe_ai::Var::cat(&ys, 1).unwrap();
    let h = cat.dropout(0.5, true).unwrap();
    let m = h.matmul(&head_w).unwrap();
    let y = m.add(&head_b).unwrap();
    y.to_tensor();
    let forward = waits() - before;
    let loss = y.mul(&y).unwrap().sum(None).unwrap();
    loss.value();
    let before = waits();
    let grads = tape.backward(&loss).unwrap();
    let backward = waits() - before;
    let mut out: Vec<_> = [cat, h, m, y, loss]
        .iter()
        .map(|v| v.to_tensor().contiguous())
        .collect();
    out.extend(
        vars.iter()
            .map(|v| grads.get(v).unwrap().unwrap().contiguous()),
    );
    let out: Vec<_> = out.iter().map(|t| t.as_slice().unwrap().to_vec()).collect();
    (bits(&out), (forward, backward))
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn deferred_classifier_forward_matches_immediate_bit_exact_metal() {
    let _serial = serial();
    let (want, waits_off) = run_forward(false, 4, false);
    let (got, waits_on) = run_forward(true, 4, false);
    assert_eq!(got, want, "途中の値・損失・全 Var の勾配");
    // 順伝播は 1 回。逆伝播は全結合の 2 本が 1 回、融合逆伝播の 3 本が 1 回にまとまる。
    assert_eq!((waits_off, waits_on), ((6, 5), (1, 2)), "(順伝播, 逆伝播)");
}

/// 待つ版の行列積は、右辺が転置 view のとき別のカーネルを使う。続けて積まず、その経路に任せる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn transposed_weight_matches_immediate_bit_exact_metal() {
    let _serial = serial();
    // 1 列の転置 view は `is_contiguous()` が真になる。
    for classes in [4, 1, 32] {
        let (want, _) = run_forward(false, classes, true);
        let (got, _) = run_forward(true, classes, true);
        assert!(got == want, "{classes} 列");
    }
}

/// 全結合の逆伝播の両辺の勾配の bit と、完了待ちの回数を返す。
fn run_matmul(defer: bool, [m, k, n]: [usize; 3]) -> (Vec<Vec<u32>>, usize) {
    let tape = fandhe_ai::tape_for(Device::Metal).unwrap();
    let _guard = __conv_backward_defer_scope(defer);
    let (a, b) = (tape.var(&t(1, &[m, k])), tape.var(&t(2, &[k, n])));
    let y = a.matmul(&b).unwrap();
    let loss = y.mul(&y).unwrap().sum(None).unwrap();
    loss.value();
    let before = waits();
    let grads = tape.backward(&loss).unwrap();
    let waited = waits() - before;
    let out = [a, b].map(|v| {
        let g = grads.get(&v).unwrap().unwrap().contiguous();
        g.as_slice().unwrap().to_vec()
    });
    (bits(&out), waited)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn deferred_matmul_backward_matches_immediate_bit_exact_metal() {
    let _serial = serial();
    // C3 の全結合・8 の倍数でない形・大きい形・長さ 1 の次元（まとめない）。
    for (dims, waits_on) in [
        ([64, 384, 4], 1),
        ([7, 5, 3], 1),
        ([256, 512, 130], 1),
        ([5, 1, 3], 2),
    ] {
        let (want, waits_off) = run_matmul(false, dims);
        let (got, waited) = run_matmul(true, dims);
        assert_eq!(got, want, "{dims:?}");
        assert_eq!((waits_off, waited), (2, waits_on), "{dims:?}");
    }
}
