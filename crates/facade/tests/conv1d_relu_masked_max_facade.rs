//! `Var::conv1d_relu_masked_max` を facade の公開面（既定の設定・`tape_for(..)`）から呼び、
//! 通常の合成（conv1d → relu → add → max）と出力・dX・dW・db が `to_bits` で一致すること、
//! 融合できる形では融合の回数が増え、できない形では合成へ戻ることを確かめる。許容誤差は使わない。
//!
//! - 属性なし: CPU（CI で実行）。
//! - `#[ignore]`: Metal（macOS 限定）・CUDA の実機。
//!
//! 実機の実行:
//! ```sh
//! cargo test -p fandhe-ai --release --test conv1d_relu_masked_max_facade -- --ignored --nocapture --test-threads=1
//! ```

use fandhe_ai::{Device, Tensor};
use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, ConvPoolFusedStats};

const PAD_NEG: f32 = -1.0e9;

#[derive(Clone, Copy, Debug)]
struct Shape {
    n: usize,
    c: usize,
    t: usize,
    o: usize,
    k: usize,
    pad: usize,
    bias: bool,
    mask: bool,
}

impl Shape {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }

    /// 各行の先頭列は有効にして、全位置が無効な行を作らない。
    fn valid(&self) -> Vec<bool> {
        let to = self.t_out();
        (0..self.n * to)
            .map(|i| i % to == 0 || (i * 5) % 3 != 0)
            .collect()
    }
}

/// 決定的な擬似乱数列（-2.0 以上 2.0 以下の 0.001 刻み）。
fn values(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 4001) as f32 - 2000.0) / 1000.0
        })
        .collect()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// 出力・dX・dW・db の `to_bits`。
type Out = (Vec<u32>, Vec<u32>, Vec<u32>, Option<Vec<u32>>);

/// `public` が真なら公開メソッド、偽なら conv1d → relu → add → max の合成を通す。
fn run(device: Device, sh: &Shape, public: bool) -> Out {
    let tape = fandhe_ai::tape_for(device).unwrap();
    let to = sh.t_out();
    let x = tape.var(&Tensor::new(values(1, sh.n * sh.c * sh.t), &[sh.n, sh.c, sh.t]).unwrap());
    let w = tape.var(&Tensor::new(values(2, sh.o * sh.c * sh.k), &[sh.o, sh.c, sh.k]).unwrap());
    let b = sh
        .bias
        .then(|| tape.var(&Tensor::new(values(3, sh.o), &[sh.o]).unwrap()));
    let y = if public {
        let m = sh
            .mask
            .then(|| Tensor::new(sh.valid(), &[sh.n, to]).unwrap());
        x.conv1d_relu_masked_max(&w, b.as_ref(), sh.pad, m.as_ref())
            .unwrap()
    } else {
        let add: Vec<f32> = if sh.mask {
            sh.valid()
                .iter()
                .map(|&v| if v { 0.0 } else { PAD_NEG })
                .collect()
        } else {
            vec![0.0; sh.n * to]
        };
        let m = tape.var_no_grad(&Tensor::new(add, &[sh.n, 1, to]).unwrap());
        x.conv1d(&w, b.as_ref(), 1, sh.pad, 1, 1)
            .unwrap()
            .relu()
            .add(&m)
            .unwrap()
            .max(Some(2))
            .unwrap()
    };
    let up = Tensor::new(
        (0..sh.n * sh.o).map(|i| 1.0 + 0.37 * i as f32).collect(),
        &[sh.n, sh.o],
    )
    .unwrap();
    let loss = y.mul(&tape.var_no_grad(&up)).unwrap().sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    let grad = |v: &fandhe_ai::Var<'_>| bits(g.get(v).unwrap().unwrap());
    (
        bits(&y.to_tensor()),
        grad(&x),
        grad(&w),
        b.as_ref().map(grad),
    )
}

/// 合成と公開メソッドの出力・勾配が bit 一致することと、公開メソッド側の診断カウンタを返す。
fn compare(device: Device, sh: &Shape) -> ConvPoolFusedStats {
    let want = run(device, sh, false);
    let _ = __conv_pool_fused_stats_take();
    let got = run(device, sh, true);
    let stats = __conv_pool_fused_stats_take();
    assert_eq!(got.0, want.0, "出力 {sh:?}");
    assert_eq!(got.1, want.1, "dX {sh:?}");
    assert_eq!(got.2, want.2, "dW {sh:?}");
    assert_eq!(got.3, want.3, "db {sh:?}");
    stats
}

fn shape(n: usize, c: usize, t: usize, o: usize, k: usize, pad: usize) -> Shape {
    Shape {
        n,
        c,
        t,
        o,
        k,
        pad,
        bias: true,
        mask: true,
    }
}

#[test]
fn matches_composition_and_fuses_on_cpu() {
    for n in [1, 2, 5] {
        for pad in [0, 1, 2] {
            for bias in [false, true] {
                for mask in [false, true] {
                    let sh = Shape {
                        bias,
                        mask,
                        ..shape(n, 3, 12, 4, 3, pad)
                    };
                    let st = compare(Device::Cpu, &sh);
                    if n >= 2 {
                        assert_eq!(st.fwd_fused, 1, "融合されていない: {sh:?} {st:?}");
                        assert!(st.fwd_eager.is_empty(), "{sh:?} {st:?}");
                    } else {
                        // N = 1 は合成へ戻る。
                        assert_eq!(st.fwd_fused, 0, "{sh:?} {st:?}");
                        assert_eq!(st.fwd_eager.values().sum::<u64>(), 1, "{sh:?} {st:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn fuse_count_grows_per_call_on_cpu() {
    let sh = shape(4, 3, 12, 4, 3, 1);
    let _ = __conv_pool_fused_stats_take();
    let _ = run(Device::Cpu, &sh, true);
    let _ = run(Device::Cpu, &sh, true);
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.fwd_fused, 2, "{st:?}");
}

/// 融合できる形（C3 相当）で発火 1、できない形（`O % 8 != 0`）で発火 0・`backend_query_false` 1。
#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_composition_and_fuses_on_metal() {
    for k in [3usize, 5, 7] {
        let sh = shape(8, 64, 135, 128, k, k / 2);
        let st = compare(Device::Metal, &sh);
        assert_eq!(st.fwd_fused, 1, "k={k} {st:?}");
        assert!(st.fwd_eager.is_empty(), "k={k} {st:?}");
    }
    let sh = shape(8, 64, 135, 12, 3, 1);
    let st = compare(Device::Metal, &sh);
    assert_eq!(st.fwd_fused, 0, "{st:?}");
    assert_eq!(st.fwd_eager.get("backend_query_false"), Some(&1), "{st:?}");
}

/// CUDA は融合せず、形の問い合わせで合成へ戻る。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn matches_composition_and_falls_back_on_cuda() {
    for k in [3usize, 5, 7] {
        let sh = shape(8, 64, 135, 128, k, k / 2);
        let st = compare(Device::Cuda(0), &sh);
        assert_eq!(st.fwd_fused, 0, "k={k} {st:?}");
        assert_eq!(
            st.fwd_eager.get("backend_query_false"),
            Some(&1),
            "k={k} {st:?}"
        );
    }
}
