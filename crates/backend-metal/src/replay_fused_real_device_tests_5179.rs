//! 融合 Op の順伝播・疎な逆伝播と embedding CSR の encode-only 部品の実機確認（`#[ignore]`）。
//! 基準は同じプロセスの eager（`conv1d_relu_add_max_forward`／`_backward`・`embedding_backward`）で、
//! 判定は bit 一致（NaN はクラス一致）。tolerance は使わない。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_fused_real_device_tests_5179 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBackwardDeviceArgs, ConvPoolDxHits, ConvPoolForwardDeviceArgs, EmbeddingCsr,
};
use fandhe_ai_tensor_core::replay_ref::dx_hits_from_arg;
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, EmbeddingGradTarget, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;

const SENT: f32 = 55.5;

fn finite(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31 + seed) % 101) as f32 * 0.173 - 8.0)
        .collect()
}

fn up(ops: &MetalBackendOps, data: Vec<f32>) -> DeviceBuffer<f32> {
    let n = data.len();
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data, &[n]).unwrap())
        .expect("upload")
}

fn down(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    context_cache::cached_context()
        .expect("ctx")
        .synchronize()
        .expect("sync");
    let t = ops.memory_ops().unwrap().download(b).expect("download");
    t.contiguous().as_slice().unwrap().to_vec()
}

fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: len");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: NaN 期待");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]");
        }
    }
}

fn view<'a>(b: &'a DeviceBuffer<f32>, offset: usize, shape: &'a [usize]) -> DeviceBufferView<'a> {
    DeviceBufferView::new(b, offset, shape).expect("view")
}

fn finish(token: &DispatchFailureCell) {
    context_cache::cached_context()
        .expect("ctx")
        .synchronize()
        .expect("sync");
    assert!(!token.is_set(), "token が失敗している");
}

struct Case {
    n: usize,
    c: usize,
    t: usize,
    o: usize,
    k: usize,
    pad: usize,
}

impl Case {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }
}

struct Fwd {
    x: Vec<f32>,
    w: Vec<f32>,
    arg: Vec<i32>,
}

/// eager の順伝播と、params の非 0 offset に置いた w・bias を使う tracked 版を突き合わせる。
fn forward_case(cs: &Case, mask_full: bool, with_bias: bool) -> Fwd {
    let ops = MetalBackendOps::new();
    let x = finite(cs.n * cs.c * cs.t, 1);
    let w = finite(cs.o * cs.c * cs.k, 2);
    let b = finite(cs.o, 3);
    let mo = if mask_full { cs.o } else { 1 };
    let mask: Vec<f32> = finite(cs.n * mo * cs.t_out(), 4)
        .iter()
        .map(|v| v * 0.1)
        .collect();
    let xt = Tensor::new(x.clone(), &[cs.n, cs.c, cs.t]).unwrap();
    let wt = Tensor::new(w.clone(), &[cs.o, cs.c, cs.k]).unwrap();
    let bt = Tensor::new(b.clone(), &[cs.o]).unwrap();
    let mt = Tensor::new(mask.clone(), &[cs.n, mo, cs.t_out()]).unwrap();
    let want = ops
        .conv1d_relu_add_max_forward(&xt, &wt, with_bias.then_some(&bt), &mt, cs.pad)
        .expect("eager forward");

    let xb = up(&ops, x.clone());
    let mb = up(&ops, mask.clone());
    let mut params = vec![SENT; 3];
    params.extend(&w);
    params.extend(&b);
    let pb = up(&ops, params);
    let mut pooled = up(&ops, vec![SENT; cs.n * cs.o]);
    let mut arg = up(&ops, vec![SENT; cs.n * cs.o]);
    let (xs, ws, bs, ms) = (
        [cs.n, cs.c, cs.t],
        [cs.o, cs.c, cs.k],
        [cs.o],
        [cs.n, mo, cs.t_out()],
    );
    let token = DispatchFailureCell::new();
    ops.conv1d_relu_add_max_forward_tracked(
        ConvPoolForwardDeviceArgs {
            x: view(&xb, 0, &xs),
            w: view(&pb, 3, &ws),
            b: with_bias.then(|| view(&pb, 3 + w.len(), &bs)),
            mask: view(&mb, 0, &ms),
            padding: cs.pad,
        },
        &mut pooled,
        &mut arg,
        &token,
    )
    .expect("tracked forward");
    finish(&token);
    let want_pooled = want.pooled.contiguous().as_slice().unwrap().to_vec();
    same(&down(&ops, &pooled), &want_pooled, "pooled");
    let got_arg: Vec<i32> = down(&ops, &arg)
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    let want_arg = want.arg.contiguous().as_slice().unwrap().to_vec();
    assert_eq!(got_arg, want_arg, "arg");
    Fwd {
        x,
        w,
        arg: want_arg,
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn forward_matches_eager() {
    let _gpu = crate::test_gpu_lock::exclusive();
    for (cs, mask_full, with_bias) in [
        (
            Case {
                n: 8,
                c: 8,
                t: 20,
                o: 16,
                k: 3,
                pad: 1,
            },
            false,
            true,
        ),
        (
            Case {
                n: 8,
                c: 8,
                t: 20,
                o: 16,
                k: 3,
                pad: 1,
            },
            true,
            true,
        ),
        (
            Case {
                n: 8,
                c: 8,
                t: 20,
                o: 16,
                k: 3,
                pad: 1,
            },
            true,
            false,
        ),
        (
            Case {
                n: 64,
                c: 64,
                t: 135,
                o: 64,
                k: 5,
                pad: 2,
            },
            false,
            true,
        ),
        (
            Case {
                n: 64,
                c: 64,
                t: 135,
                o: 64,
                k: 7,
                pad: 3,
            },
            true,
            true,
        ),
    ] {
        let _ = forward_case(&cs, mask_full, with_bias);
    }
}

fn need(dx: bool, dw: bool, db: bool) -> ConvPoolNeed {
    ConvPoolNeed { dx, dw, db }
}

/// eager の逆伝播と、同じ grad の非 0 offset に dW・db を置く tracked 版を突き合わせる。区間の外は番兵のまま。
fn backward_case(cs: &Case, nd: ConvPoolNeed) {
    let ops = MetalBackendOps::new();
    let fwd = forward_case(cs, false, true);
    let (n, c, t, o, k) = (cs.n, cs.c, cs.t, cs.o, cs.k);
    let (dw_len, x_len) = (o * c * k, n * c * t);
    let g = finite(n * o, 9);
    let xt = Tensor::new(fwd.x.clone(), &[n, c, t]).unwrap();
    let wt = Tensor::new(fwd.w.clone(), &[o, c, k]).unwrap();
    let at = Tensor::new(fwd.arg.clone(), &[n, o]).unwrap();
    let gt = Tensor::new(g.clone(), &[n, o]).unwrap();
    let want = ops
        .conv1d_relu_add_max_backward(&xt, &wt, &at, &gt, cs.pad, nd)
        .expect("eager backward");

    let (xb, wb, gb) = (
        up(&ops, fwd.x.clone()),
        up(&ops, fwd.w.clone()),
        up(&ops, g.clone()),
    );
    let ab = up(
        &ops,
        fwd.arg.iter().map(|&a| f32::from_bits(a as u32)).collect(),
    );
    let (dw_off, db_off) = (3usize, 3 + dw_len + 2);
    let grad_len = db_off + o + 4;
    let mut grad = up(&ops, vec![SENT; grad_len]);
    let mut dxb = up(&ops, vec![SENT; x_len + 5]);
    let hits = dx_hits_from_arg(&fwd.arg, n, o, cs.t_out()).unwrap();
    let (xs, ws, as_) = ([n, c, t], [o, c, k], [n, o]);
    let token = DispatchFailureCell::new();
    ops.conv1d_relu_add_max_backward_tracked(
        ConvPoolBackwardDeviceArgs {
            x: view(&xb, 0, &xs),
            w: view(&wb, 0, &ws),
            arg: view(&ab, 0, &as_),
            g: view(&gb, 0, &as_),
            padding: cs.pad,
            need: nd,
            dw_offset: nd.dw.then_some(dw_off),
            db_offset: nd.db.then_some(db_off),
            dx_hits: nd.dx.then_some(ConvPoolDxHits {
                ptr: &hits.ptr,
                hit_o: &hits.hit_o,
            }),
        },
        &mut grad,
        nd.dx.then_some((&mut dxb, 2)),
        &token,
    )
    .expect("tracked backward");
    finish(&token);

    let flat = |t: &Option<Tensor<f32>>| {
        t.as_ref()
            .map(|t| t.contiguous().as_slice().unwrap().to_vec())
    };
    let got = down(&ops, &grad);
    let mut exp = vec![SENT; grad_len];
    if let Some(v) = flat(&want.dw).filter(|_| nd.dw) {
        exp[dw_off..dw_off + dw_len].copy_from_slice(&v);
    }
    if let Some(v) = flat(&want.db).filter(|_| nd.db) {
        exp[db_off..db_off + o].copy_from_slice(&v);
    }
    same(&got, &exp, "grad（dW・db と区間の外）");
    let got_dx = down(&ops, &dxb);
    let mut exp_dx = vec![SENT; x_len + 5];
    if let Some(v) = flat(&want.dx).filter(|_| nd.dx) {
        exp_dx[2..2 + x_len].copy_from_slice(&v);
    }
    same(&got_dx, &exp_dx, "dx と区間の外");
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn backward_matches_eager_for_every_need() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let small = || Case {
        n: 8,
        c: 8,
        t: 20,
        o: 16,
        k: 3,
        pad: 1,
    };
    let big = || Case {
        n: 300,
        c: 8,
        t: 12,
        o: 16,
        k: 3,
        pad: 1,
    };
    for nd in [
        need(true, false, false),
        need(false, true, false),
        need(false, false, true),
        need(false, true, true),
        need(true, true, true),
    ] {
        backward_case(&small(), nd);
        backward_case(&big(), nd);
    }
    backward_case(
        &Case {
            n: 64,
            c: 64,
            t: 135,
            o: 64,
            k: 5,
            pad: 2,
        },
        need(true, true, true),
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn backward_all_closed_lanes_uses_sentinel_hits() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t, o, k) = (8usize, 8usize, 20usize, 16usize, 3usize);
    let t_out = t + 2 - k + 1;
    let x = finite(n * c * t, 1);
    let w = finite(o * c * k, 2);
    let g = finite(n * o, 9);
    let arg = vec![-1i32; n * o];
    let want = ops
        .conv1d_relu_add_max_backward(
            &Tensor::new(x.clone(), &[n, c, t]).unwrap(),
            &Tensor::new(w.clone(), &[o, c, k]).unwrap(),
            &Tensor::new(arg.clone(), &[n, o]).unwrap(),
            &Tensor::new(g.clone(), &[n, o]).unwrap(),
            1,
            need(true, true, true),
        )
        .expect("eager");
    let (xb, wb, gb) = (up(&ops, x.clone()), up(&ops, w.clone()), up(&ops, g));
    let ab = up(
        &ops,
        arg.iter().map(|&a| f32::from_bits(a as u32)).collect(),
    );
    let hits = dx_hits_from_arg(&arg, n, o, t_out).unwrap();
    assert!(hits.hit_o.is_empty());
    let dw_len = o * c * k;
    let mut grad = up(&ops, vec![SENT; dw_len + o]);
    let mut dxb = up(&ops, vec![SENT; x.len()]);
    let (xs, ws, as_) = ([n, c, t], [o, c, k], [n, o]);
    let token = DispatchFailureCell::new();
    ops.conv1d_relu_add_max_backward_tracked(
        ConvPoolBackwardDeviceArgs {
            x: view(&xb, 0, &xs),
            w: view(&wb, 0, &ws),
            arg: view(&ab, 0, &as_),
            g: view(&gb, 0, &as_),
            padding: 1,
            need: need(true, true, true),
            dw_offset: Some(0),
            db_offset: Some(dw_len),
            dx_hits: Some(ConvPoolDxHits {
                ptr: &hits.ptr,
                hit_o: &hits.hit_o,
            }),
        },
        &mut grad,
        Some((&mut dxb, 0)),
        &token,
    )
    .expect("tracked");
    finish(&token);
    let flat = |t: Option<Tensor<f32>>| t.unwrap().contiguous().as_slice().unwrap().to_vec();
    let mut exp = flat(want.dw);
    exp.extend(flat(want.db));
    same(&down(&ops, &grad), &exp, "grad");
    same(&down(&ops, &dxb), &flat(want.dx), "dx");
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn backward_rejects_bad_input_without_writing() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t, o, k) = (8usize, 8usize, 20usize, 16usize, 3usize);
    let dw_len = o * c * k;
    let (xb, wb, gb) = (
        up(&ops, finite(n * c * t, 1)),
        up(&ops, finite(dw_len, 2)),
        up(&ops, finite(n * o, 9)),
    );
    let ab = up(&ops, vec![f32::from_bits(-1i32 as u32); n * o]);
    let (xs, ws, as_) = ([n, c, t], [o, c, k], [n, o]);
    let mk = |dw: usize, db: usize| ConvPoolBackwardDeviceArgs {
        x: view(&xb, 0, &xs),
        w: view(&wb, 0, &ws),
        arg: view(&ab, 0, &as_),
        g: view(&gb, 0, &as_),
        padding: 1,
        need: need(false, true, true),
        dw_offset: Some(dw),
        db_offset: Some(db),
        dx_hits: None,
    };
    let mut grad = up(&ops, vec![SENT; dw_len + o + 4]);
    let token = DispatchFailureCell::new();
    // dW と db の重なり。
    assert!(
        ops.conv1d_relu_add_max_backward_tracked(mk(0, dw_len - 1), &mut grad, None, &token)
            .is_err()
    );
    // 区間の超過。
    assert!(
        ops.conv1d_relu_add_max_backward_tracked(mk(5, dw_len + 5), &mut grad, None, &token)
            .is_err()
    );
    // need と dx_hits の不整合。
    let mut bad = mk(0, dw_len);
    bad.need = need(true, true, true);
    assert!(
        ops.conv1d_relu_add_max_backward_tracked(bad, &mut grad, None, &token)
            .is_err()
    );
    finish(&token);
    same(&down(&ops, &grad), &vec![SENT; dw_len + o + 4], "grad 不変");
}

/// id の列から CSR（offsets・perm）を作る。`perm` は行内で i 昇順。
fn csr_of(ids: &[usize], vocab: usize) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; vocab + 1];
    for &r in ids {
        offsets[r + 1] += 1;
    }
    for r in 0..vocab {
        offsets[r + 1] += offsets[r];
    }
    let mut cur = offsets[..vocab].to_vec();
    let mut perm = vec![0u32; ids.len()];
    for (i, &r) in ids.iter().enumerate() {
        perm[cur[r] as usize] = i as u32;
        cur[r] += 1;
    }
    (offsets, perm)
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn embedding_csr_matches_eager() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (vocab, dim) = (6usize, 4usize);
    let ids = [1usize, 3, 1, 0, 3, 3, 1, 5, 0];
    let n = ids.len();
    // 非有限を含む g（f64 逐次和の bit 一致を確かめる）。
    let mut g = finite(n * dim, 5);
    g[2] = f32::INFINITY;
    g[9] = f32::NAN;
    g[4] = 1.0e30;
    g[12] = -1.0e30;
    let index: Vec<i32> = ids
        .iter()
        .flat_map(|&r| std::iter::repeat_n(r as i32, dim))
        .collect();
    let (offsets, perm) = csr_of(&ids, vocab);
    for padding in [None, Some(3usize)] {
        let want = ops
            .embedding_backward(
                &Tensor::new(index.clone(), &[n, dim]).unwrap(),
                &Tensor::new(g.clone(), &[n, dim]).unwrap(),
                vocab,
                padding,
            )
            .expect("eager");
        let want = want.contiguous().as_slice().unwrap().to_vec();
        let gb = up(&ops, g.clone());
        let off = 3usize;
        let mut grad = up(&ops, vec![SENT; off + vocab * dim + 2]);
        let gs = [n, dim];
        let token = DispatchFailureCell::new();
        ops.embedding_backward_csr_tracked(
            EmbeddingCsr {
                offsets: &offsets,
                perm: &perm,
            },
            view(&gb, 0, &gs),
            EmbeddingGradTarget {
                offset: off,
                num_embeddings: vocab,
                padding_idx: padding,
            },
            &mut grad,
            &token,
        )
        .expect("tracked");
        finish(&token);
        let mut exp = vec![SENT; off + vocab * dim + 2];
        exp[off..off + vocab * dim].copy_from_slice(&want);
        same(&down(&ops, &grad), &exp, "embedding grad");
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn embedding_csr_rejects_malformed_without_writing() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (vocab, dim, n) = (3usize, 2usize, 4usize);
    let gb = up(&ops, finite(n * dim, 1));
    let gs = [n, dim];
    let mut grad = up(&ops, vec![SENT; vocab * dim]);
    let token = DispatchFailureCell::new();
    let target = EmbeddingGradTarget {
        offset: 0,
        num_embeddings: vocab,
        padding_idx: None,
    };
    for (offsets, perm) in [
        (vec![0u32, 1, 3, 4], vec![1u32, 2, 0, 3]), // 行内が昇順でない
        (vec![0, 1, 3, 4], vec![1, 0, 2, 4]),       // perm が範囲外
        (vec![0, 3, 1, 4], vec![1, 0, 2, 3]),       // 非単調
    ] {
        assert!(
            ops.embedding_backward_csr_tracked(
                EmbeddingCsr {
                    offsets: &offsets,
                    perm: &perm,
                },
                view(&gb, 0, &gs),
                target,
                &mut grad,
                &token,
            )
            .is_err()
        );
    }
    // 出力区間の超過。
    let (offsets, perm) = csr_of(&[0, 1, 1, 2], vocab);
    let over = EmbeddingGradTarget {
        offset: 1,
        ..target
    };
    assert!(
        ops.embedding_backward_csr_tracked(
            EmbeddingCsr {
                offsets: &offsets,
                perm: &perm,
            },
            view(&gb, 0, &gs),
            over,
            &mut grad,
            &token,
        )
        .is_err()
    );
    finish(&token);
    same(&down(&ops, &grad), &vec![SENT; vocab * dim], "grad 不変");
}
