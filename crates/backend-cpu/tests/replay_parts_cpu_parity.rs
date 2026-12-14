//! 再生部品（`BackendOps::*_tracked`）の CPU 実装と eager の `to_bits` 一致（NaN はクラス一致）。
//! dropout は全体 RNG を使うので、テストは `Mutex` で直列化する。

use std::sync::Mutex;

use fandhe_ai_autodiff::conv_pool_fused::__conv_pool_fused_stats_take;
use fandhe_ai_autodiff::{Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
use fandhe_ai_tensor_core::replay_ref::dx_hits_from_arg;
use fandhe_ai_tensor_core::{
    BackendOps, ColumnBlock, ConvPoolBackwardDeviceArgs, ConvPoolDxHits, ConvPoolForwardDeviceArgs,
    DeviceBuffer, DeviceBufferView, DeviceMatrixLayout, DispatchFailureCell, EmbeddingCsr,
    EmbeddingGradTarget, GemmNnDims, MemoryOps, RowFill, Tensor,
};

fn lock() -> &'static Mutex<()> {
    static L: Mutex<()> = Mutex::new(());
    &L
}

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("fixture")
}

fn same(a: &[f32], b: &[f32], tag: &str) {
    assert_eq!(a.len(), b.len(), "{tag}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let ok = if x.is_nan() || y.is_nan() {
            x.is_nan() && y.is_nan()
        } else {
            x.to_bits() == y.to_bits()
        };
        assert!(ok, "{tag}[{i}]: {x:?} vs {y:?}");
    }
}

fn same_bits(a: &[f32], b: &[f32], tag: &str) {
    assert_eq!(a.len(), b.len(), "{tag}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{tag}[{i}]");
    }
}

fn grid(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + salt * 11) % 97) as f32 / 13.0 - 3.5)
        .collect()
}

fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match (i + salt) % 11 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            k => (k as f32 - 6.0) * 0.37 + (i as f32) * 0.01,
        })
        .collect()
}

fn contig(g: &Tensor<f32>) -> Vec<f32> {
    g.contiguous().as_slice().unwrap().to_vec()
}

fn up(ops: &CpuBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    ops.upload(&t(data, shape)).unwrap()
}

fn host(ops: &CpuBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    contig(&ops.download(b).unwrap())
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn tape() -> Tape {
    Tape::new_with_ops(Box::new(CpuBackendOps::new()))
}

fn mask_for(seed: u64, shape: &[usize], p: f32) -> Vec<f32> {
    fandhe_ai_autodiff::manual_seed(seed);
    let u = fandhe_ai_autodiff::rand(shape).expect("rand");
    let scale = 1.0f32 / (1.0f32 - p);
    u.as_slice()
        .unwrap()
        .iter()
        .map(|&v| if v >= p { scale } else { 0.0 })
        .collect()
}

#[test]
fn transpose_matches_eager() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    let (b, p, q) = (2usize, 5usize, 3usize);
    let data = vals(b * p * q, 0);
    let tp = tape();
    let x = tp.var(&t(data.clone(), &[b, p, q]));
    let xt = x.transpose(1, 2).unwrap();
    let src = up(&ops, data, &[b, p, q]);
    let mut out = up(&ops, vec![123.5; b * p * q + 4], &[b * p * q + 4]);
    ops.transpose_copy_tracked(view(&src), &mut out, 4, &tok)
        .unwrap();
    let got = host(&ops, &out);
    same(&got[4..], &contig(&xt.value()), "fwd");
    assert!(got[..4].iter().all(|&v| v == 123.5));
    assert!(!tok.is_set());
}

#[test]
fn concat_and_split_dropout_match_eager() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    let (n, widths, p) = (4usize, [3usize, 5, 4], 0.3f32);
    let w_total: usize = widths.iter().sum();
    let mask = mask_for(11, &[n, w_total], p);
    let srcs: Vec<Vec<f32>> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| vals(n * w, i * 3))
        .collect();
    let tp = tape();
    let leaves: Vec<Var> = srcs
        .iter()
        .zip(&widths)
        .map(|(s, &w)| tp.var(&t(s.clone(), &[n, w])))
        .collect();
    let cat = Var::cat(&leaves, 1).unwrap();
    fandhe_ai_autodiff::manual_seed(11);
    let feat = cat.dropout(p, true).unwrap();
    let gup = vals(n * w_total, 5);
    let gv = tp.var(&t(gup.clone(), &[n, w_total]));
    let loss = feat.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tp.backward(&loss).unwrap();

    let mask_b = up(&ops, mask, &[n, w_total]);
    let g_b = up(&ops, gup, &[n, w_total]);
    let mut fwd = up(&ops, vec![123.5; n * w_total], &[n, w_total]);
    let mut off = 0;
    for ((s, &w), leaf) in srcs.iter().zip(&widths).zip(&leaves) {
        let blk = ColumnBlock {
            col_offset: off,
            total_cols: w_total,
        };
        let sb = up(&ops, s.clone(), &[n, w]);
        ops.concat_dropout_tracked(view(&sb), view(&mask_b), blk, &mut fwd, 0, &tok)
            .unwrap();
        let mut bwd = up(&ops, vec![123.5; n * w], &[n, w]);
        ops.split_dropout_backward_tracked(view(&g_b), view(&mask_b), blk, w, &mut bwd, 0, &tok)
            .unwrap();
        same(
            &host(&ops, &bwd),
            &contig(grads.get(leaf).unwrap().unwrap()),
            "bwd",
        );
        off += w;
    }
    same(&host(&ops, &fwd), &contig(&feat.value()), "fwd");
    assert!(!tok.is_set());
}

#[test]
fn gemm_nn_matches_gemm_and_matmul() {
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    for (m, k, n) in [
        (64, 192, 9),
        (3, 5, 4),
        (1, 1, 1),
        (4, 0, 3),
        (0, 3, 2),
        (7, 130, 33),
    ] {
        let (a, b) = (vals(m * k, 1), vals(k * n, 2));
        let (ta, tb) = (t(a.clone(), &[m, k]), t(b.clone(), &[k, n]));
        let want = contig(&ops.gemm(&ta, &tb).unwrap());
        let tp = tape();
        let mm = tp.var(&ta).matmul(&tp.var(&tb)).unwrap();
        same(&want, &contig(&mm.value()), "gemm vs matmul");
        let (ab, bb) = (up(&ops, a, &[m, k]), up(&ops, b, &[k, n]));
        let mut out = up(&ops, vec![123.5; m * n + 3], &[m * n + 3]);
        ops.gemm_nn_auto_tracked(
            view(&ab),
            view(&bb),
            GemmNnDims { m, n, k },
            &mut out,
            3,
            &tok,
        )
        .unwrap();
        let got = host(&ops, &out);
        same(&got[3..], &want, &format!("{m}x{k}x{n}"));
        assert!(got[..3].iter().all(|&v| v == 123.5));
    }
    assert!(!tok.is_set());
}

const N: usize = 3;
const C: usize = 4;
const T: usize = 12;
const O: usize = 5;

fn valid(n: usize, to: usize) -> Vec<bool> {
    (0..n * to)
        .map(|i| i % to == 0 || !(i * 5).is_multiple_of(3))
        .collect()
}

#[test]
fn conv_fused_matches_eager_and_dx_hits_table() {
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    for pad in [0usize, 1] {
        for k in [3usize, 5, 7] {
            let to = T + 2 * pad + 1 - k;
            let (xd, wd, bd) = (grid(N * C * T, 0), grid(O * C * k, 1), grid(O, 2));
            let vm = valid(N, to);
            let addm: Vec<f32> = vm.iter().map(|&v| if v { 0.0 } else { -1e9 }).collect();
            let upg: Vec<f32> = (0..N * O).map(|i| 1.0 + 0.37 * i as f32).collect();

            let tp = tape();
            let (x, w, b) = (
                tp.var(&t(xd.clone(), &[N, C, T])),
                tp.var(&t(wd.clone(), &[O, C, k])),
                tp.var(&t(bd.clone(), &[O])),
            );
            let m = Tensor::new(vm.clone(), &[N, to]).unwrap();
            let _ = __conv_pool_fused_stats_take();
            let y = x
                .conv1d_relu_masked_max(&w, Some(&b), pad, Some(&m))
                .unwrap();
            let loss = y
                .mul(&tp.var_no_grad(&t(upg.clone(), &[N, O])))
                .unwrap()
                .sum(None)
                .unwrap();
            let grads = tp.backward(&loss).unwrap();
            let st = __conv_pool_fused_stats_take();
            assert_eq!(st.fwd_fused, 1);
            assert_eq!(st.bwd_sparse_backend, 1);

            let (xb, wb, bb) = (
                up(&ops, xd.clone(), &[N, C, T]),
                up(&ops, wd.clone(), &[O, C, k]),
                up(&ops, bd.clone(), &[O]),
            );
            let mb = up(&ops, addm, &[N, 1, to]);
            let mut pooled = up(&ops, vec![123.5; N * O], &[N, O]);
            let mut arg = up(&ops, vec![123.5; N * O], &[N, O]);
            ops.conv1d_relu_add_max_forward_tracked(
                ConvPoolForwardDeviceArgs {
                    x: view(&xb),
                    w: view(&wb),
                    b: Some(view(&bb)),
                    mask: view(&mb),
                    padding: pad,
                },
                &mut pooled,
                &mut arg,
                &tok,
            )
            .unwrap();
            same_bits(&host(&ops, &pooled), &contig(&y.value()), "pooled");
            let arg_bits: Vec<i32> = host(&ops, &arg)
                .iter()
                .map(|v| v.to_bits() as i32)
                .collect();
            assert!(
                arg_bits
                    .iter()
                    .all(|&a| a == -1 || (0..to as i32).contains(&a))
            );

            // 逆伝播。
            let gb = up(&ops, upg.clone(), &[N, O]);
            let hits = dx_hits_from_arg(&arg_bits, N, O, to).unwrap();
            let (dw_len, dx_len) = (O * C * k, N * C * T);
            let mut grad = up(&ops, vec![123.5; dw_len + O + 2], &[dw_len + O + 2]);
            let mut dx = up(&ops, vec![123.5; dx_len + 1], &[dx_len + 1]);
            let need = ConvPoolNeed {
                dx: true,
                dw: true,
                db: true,
            };
            ops.conv1d_relu_add_max_backward_tracked(
                ConvPoolBackwardDeviceArgs {
                    x: view(&xb),
                    w: view(&wb),
                    arg: view(&arg),
                    g: view(&gb),
                    padding: pad,
                    need,
                    dw_offset: Some(1),
                    db_offset: Some(1 + dw_len),
                    dx_hits: Some(hits.view()),
                },
                &mut grad,
                Some((&mut dx, 1)),
                &tok,
            )
            .unwrap();
            let gh = host(&ops, &grad);
            same_bits(
                &gh[1..1 + dw_len],
                &contig(grads.get(&w).unwrap().unwrap()),
                "dw",
            );
            same_bits(
                &gh[1 + dw_len..1 + dw_len + O],
                &contig(grads.get(&b).unwrap().unwrap()),
                "db",
            );
            same_bits(
                &host(&ops, &dx)[1..],
                &contig(grads.get(&x).unwrap().unwrap()),
                "dx",
            );
            assert_eq!(gh[0], 123.5);
            assert_eq!(gh[gh.len() - 1], 123.5);

            // 当たり表による dX の逐語評価が参照核と一致する。
            let at = Tensor::new(arg_bits.clone(), &[N, O]).unwrap();
            let r = sparse_backward_ref(
                &t(xd.clone(), &[N, C, T]),
                &t(wd.clone(), &[O, C, k]),
                &at,
                &t(upg.clone(), &[N, O]),
                pad,
                need,
            )
            .unwrap();
            let by_table = dx_by_hits(&wd, &upg, &hits.ptr, &hits.hit_o, pad, k, to);
            same_bits(&by_table, &contig(&r.dx.unwrap()), "dx by hits table");
        }
    }
    assert!(!tok.is_set());
}

/// 当たり表から dX を作る逐語評価（時間位置ごとに o 昇順の `mul_add` 連鎖で dcol、kw 昇順に f64 加算）。
fn dx_by_hits(
    w: &[f32],
    g: &[f32],
    ptr: &[u32],
    hit_o: &[u32],
    pad: usize,
    k: usize,
    to: usize,
) -> Vec<f32> {
    let mut dx = vec![0f64; N * C * T];
    for n in 0..N {
        for tp in 0..to {
            let row = n * to + tp;
            let hs = &hit_o[ptr[row] as usize..ptr[row + 1] as usize];
            if hs.is_empty() {
                continue;
            }
            for c in 0..C {
                for kw in 0..k {
                    let mut dcol = 0f32;
                    for &o in hs {
                        let o = o as usize;
                        dcol = g[n * O + o].mul_add(w[(o * C + c) * k + kw], dcol);
                    }
                    let pos = tp + kw;
                    if pos >= pad && pos - pad < T {
                        dx[(n * C + c) * T + pos - pad] += f64::from(dcol);
                    }
                }
            }
        }
    }
    dx.into_iter().map(|v| v as f32).collect()
}

#[test]
fn conv_backward_nonfinite_upstream_is_ok() {
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    let (pad, k) = (1usize, 3usize);
    let to = T + 2 * pad + 1 - k;
    let (xd, wd) = (grid(N * C * T, 0), grid(O * C * k, 1));
    let mut upg: Vec<f32> = (0..N * O).map(|i| 1.0 + i as f32).collect();
    upg[2] = f32::NAN;
    let arg_i: Vec<i32> = (0..N * O)
        .map(|i| if i % 4 == 0 { -1 } else { (i % to) as i32 })
        .collect();
    let want = ops
        .conv1d_relu_add_max_backward(
            &t(xd.clone(), &[N, C, T]),
            &t(wd.clone(), &[O, C, k]),
            &Tensor::new(arg_i.clone(), &[N, O]).unwrap(),
            &t(upg.clone(), &[N, O]),
            pad,
            ConvPoolNeed {
                dx: true,
                dw: true,
                db: true,
            },
        )
        .unwrap();
    let (xb, wb, gb) = (
        up(&ops, xd, &[N, C, T]),
        up(&ops, wd, &[O, C, k]),
        up(&ops, upg, &[N, O]),
    );
    let ab = up(
        &ops,
        arg_i.iter().map(|&a| f32::from_bits(a as u32)).collect(),
        &[N, O],
    );
    let hits = dx_hits_from_arg(&arg_i, N, O, to).unwrap();
    let (dw_len, dx_len) = (O * C * k, N * C * T);
    let mut grad = up(&ops, vec![0.0; dw_len + O], &[dw_len + O]);
    let mut dx = up(&ops, vec![0.0; dx_len], &[dx_len]);
    ops.conv1d_relu_add_max_backward_tracked(
        ConvPoolBackwardDeviceArgs {
            x: view(&xb),
            w: view(&wb),
            arg: view(&ab),
            g: view(&gb),
            padding: pad,
            need: ConvPoolNeed {
                dx: true,
                dw: true,
                db: true,
            },
            dw_offset: Some(0),
            db_offset: Some(dw_len),
            dx_hits: Some(ConvPoolDxHits {
                ptr: &hits.ptr,
                hit_o: &hits.hit_o,
            }),
        },
        &mut grad,
        Some((&mut dx, 0)),
        &tok,
    )
    .unwrap();
    let gh = host(&ops, &grad);
    same(&gh[..dw_len], &contig(&want.dw.unwrap()), "dw");
    same(&gh[dw_len..], &contig(&want.db.unwrap()), "db");
    same(&host(&ops, &dx), &contig(&want.dx.unwrap()), "dx");
    assert!(!tok.is_set());
}

/// 安定な計数ソートで ids から CSR を作る。
fn csr_of(ids: &[i32], v: usize) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; v + 1];
    for &i in ids {
        offsets[i as usize + 1] += 1;
    }
    for r in 0..v {
        offsets[r + 1] += offsets[r];
    }
    let mut next = offsets.clone();
    let mut perm = vec![0u32; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        perm[next[id as usize] as usize] = i as u32;
        next[id as usize] += 1;
    }
    (offsets, perm)
}

#[test]
fn embedding_csr_matches_eager() {
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    let (v, d) = (7usize, 5usize);
    let ids: Vec<i32> = vec![3, 0, 3, 6, 3, 0, 1, 0, 3, 6];
    let n = ids.len();
    let gd = vals(n * d, 2);
    let (offsets, perm) = csr_of(&ids, v);
    let gb = up(&ops, gd.clone(), &[n, d]);
    for padding in [None, Some(0usize)] {
        let tp = tape();
        let wv = tp.var(&t(grid(v * d, 3), &[v, d]));
        let e = wv
            .embedding(&Tensor::new(ids.clone(), &[n]).unwrap(), padding)
            .unwrap();
        let loss = e
            .mul(&tp.var_no_grad(&t(gd.clone(), &[n, d])))
            .unwrap()
            .sum(None)
            .unwrap();
        let grads = tp.backward(&loss).unwrap();
        let want = contig(grads.get(&wv).unwrap().unwrap());

        let target = EmbeddingGradTarget {
            offset: 2,
            num_embeddings: v,
            padding_idx: padding,
        };
        let mut grad = up(&ops, vec![123.5; v * d + 3], &[v * d + 3]);
        ops.embedding_backward_csr_tracked(
            EmbeddingCsr {
                offsets: &offsets,
                perm: &perm,
            },
            view(&gb),
            target,
            &mut grad,
            &tok,
        )
        .unwrap();
        let got = host(&ops, &grad);
        same(&got[2..2 + v * d], &want, "vs tape");
        assert_eq!(got[0], 123.5);
        assert_eq!(got[got.len() - 1], 123.5);

        let idb = up(&ops, ids.iter().map(|&i| i as f32).collect(), &[n]);
        let mut grad2 = up(&ops, vec![123.5; v * d + 3], &[v * d + 3]);
        let r = ops.embedding_backward_device_tracked(
            view(&idb),
            view(&gb),
            DeviceMatrixLayout::RowMajor,
            target,
            &mut grad2,
            &tok,
        );
        if r.is_ok() {
            same(&got, &host(&ops, &grad2), "vs device_tracked");
        }
    }
    assert!(!tok.is_set());
}

#[test]
fn fill_rows_writes_only_the_range() {
    let ops = CpuBackendOps::new();
    let tok = DispatchFailureCell::new();
    let mut dst = up(&ops, vec![1.5; 20], &[20]);
    ops.fill_rows_tracked(
        &mut dst,
        RowFill {
            offset: 2,
            row_len: 4,
            row_start: 1,
            row_count: 2,
            value: 0.0,
        },
        &tok,
    )
    .unwrap();
    let h = host(&ops, &dst);
    let mut want = vec![1.5f32; 20];
    want[6..14].fill(0.0);
    same_bits(&h, &want, "fill");
    assert!(!tok.is_set());
}
