//! 3 枝の疎な逆伝播と dX 合流の融合カーネルの実機確認（`#[ignore]`）。判定は bit 一致（NaN はクラス一致）で tolerance は使わない。
//! 新経路は `embed_conv_pool_multi_forward_tracked` → `conv_pool_multi_backward_tracked`。
//! 比較先は、ホストで gather・転置した x を枝ごとに main の `conv1d_relu_add_max_backward` へ流し、
//! download してからホストで合流順に f32 加算して `[N,T,C]` へ転置した値。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_c3_backward_real_device_tests_5185 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBranchBackwardArgs, ConvPoolBranchDeviceArgs, ConvPoolMultiBackwardArgs,
    EmbedConvPoolMultiForwardArgs, multi_forward_layout,
};
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;

const SENTINEL: f32 = 12345.678;

#[derive(Clone, Copy)]
struct Spec {
    o: usize,
    k: usize,
    dw: bool,
    db: bool,
}

fn rnd(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn up(ops: &MetalBackendOps, data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data, shape).unwrap())
        .expect("upload")
}

fn down(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    context_cache::cached_context()
        .expect("ctx")
        .synchronize()
        .expect("sync");
    ops.memory_ops()
        .unwrap()
        .download(b)
        .expect("download")
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn same_class(got: f32, want: f32) -> bool {
    if want.is_nan() {
        got.is_nan()
    } else {
        got.to_bits() == want.to_bits()
    }
}

struct Case {
    n: usize,
    c: usize,
    t: usize,
    v: usize,
    specs: Vec<Spec>,
    order: Vec<usize>,
    /// bias の定数。大きな負なら relu が閉じて当たりなしになる。
    bias: f32,
    /// g へ混ぜる特殊値（NaN・inf・-0・非正規化数）。
    specials: bool,
    /// g を `[1, 2^60, -2^60, 1, 1]` の相殺列にする。
    cancel: bool,
}

fn case(n: usize, c: usize, t: usize, specs: &[Spec], order: &[usize]) -> Case {
    Case {
        n,
        c,
        t,
        v: 17,
        specs: specs.to_vec(),
        order: order.to_vec(),
        bias: 0.1,
        specials: false,
        cancel: false,
    }
}

fn sp(o: usize, k: usize) -> Spec {
    Spec {
        o,
        k,
        dw: true,
        db: true,
    }
}

fn run(cs: &Case) {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t) = (cs.n, cs.c, cs.t);
    let ids: Vec<f32> = rnd(7, n * t, 1.0)
        .iter()
        .map(|r| (((r + 0.5) * cs.v as f32) as usize).min(cs.v - 1) as f32)
        .collect();
    let table = rnd(8, cs.v * c, 2.0);
    let mut x = vec![0.0f32; n * c * t];
    for ni in 0..n {
        for s in 0..t {
            let row = ids[ni * t + s] as usize;
            for ci in 0..c {
                x[(ni * c + ci) * t + s] = table[row * c + ci];
            }
        }
    }
    let ids_b = up(&ops, ids, &[n, t]);
    let tab_b = up(&ops, table, &[cs.v, c]);

    // 順伝播（新経路）で pooled・info・bits を作る。
    let mut fwd = Vec::new();
    let mut dims = Vec::new();
    for (i, sp) in cs.specs.iter().enumerate() {
        let pad = sp.k / 2;
        let t_out = t + 2 * pad + 1 - sp.k;
        let mask: Vec<f32> = rnd(30 + i as u64, n * t_out, 1.0)
            .iter()
            .enumerate()
            .map(|(j, r)| {
                if j % t_out != 0 && *r > 0.2 {
                    -1.0e9
                } else {
                    0.0
                }
            })
            .collect();
        let w = rnd(10 + i as u64, sp.o * c * sp.k, 2.0);
        fwd.push((
            up(&ops, w.clone(), &[sp.o, c, sp.k]),
            up(&ops, vec![cs.bias; sp.o], &[sp.o]),
            up(&ops, mask, &[n, 1, t_out]),
            w,
            t_out,
        ));
        dims.push((sp.o, t_out));
    }
    let l = multi_forward_layout(n, &dims).unwrap();
    let wshapes: Vec<[usize; 3]> = cs.specs.iter().map(|s| [s.o, c, s.k]).collect();
    let bshapes: Vec<[usize; 1]> = cs.specs.iter().map(|s| [s.o]).collect();
    let mshapes: Vec<[usize; 3]> = dims.iter().map(|&(_, to)| [n, 1, to]).collect();
    let fviews: Vec<ConvPoolBranchDeviceArgs<'_>> = (0..cs.specs.len())
        .map(|i| ConvPoolBranchDeviceArgs {
            w: DeviceBufferView::new(&fwd[i].0, 0, &wshapes[i]).unwrap(),
            b: Some(DeviceBufferView::new(&fwd[i].1, 0, &bshapes[i]).unwrap()),
            mask: DeviceBufferView::new(&fwd[i].2, 0, &mshapes[i]).unwrap(),
            padding: cs.specs[i].k / 2,
        })
        .collect();
    let (is, ts) = ([n, t], [cs.v, c]);
    let mut pooled = up(&ops, vec![7.5; l.pooled_len], &[l.pooled_len]);
    let mut info = up(&ops, vec![7.5; l.info_len], &[l.info_len]);
    let mut bits = up(&ops, vec![7.5; l.bits_len], &[l.bits_len]);
    let token = DispatchFailureCell::new();
    ops.embed_conv_pool_multi_forward_tracked(
        EmbedConvPoolMultiForwardArgs {
            ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
            table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
            branches: &fviews,
        },
        &mut pooled,
        &mut info,
        &mut bits,
        &token,
    )
    .expect("multi forward");

    // g（特殊値・相殺列）。
    let series = [1.0f32, 2f32.powi(60), -(2f32.powi(60)), 1.0, 1.0];
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        1e-40,
        -1e-40,
    ];
    let gs: Vec<Vec<f32>> = cs
        .specs
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            let mut g = rnd(40 + i as u64, n * sp.o, 2.0);
            for (j, v) in g.iter_mut().enumerate() {
                if cs.cancel {
                    *v = series[j % 5];
                } else if cs.specials && j % 7 == 3 {
                    *v = specials[(j / 7) % specials.len()];
                }
            }
            g
        })
        .collect();
    let gbufs: Vec<_> = gs
        .iter()
        .zip(&cs.specs)
        .map(|(g, sp)| up(&ops, g.clone(), &[n, sp.o]))
        .collect();
    let gshapes: Vec<[usize; 2]> = cs.specs.iter().map(|s| [n, s.o]).collect();

    // grad の配置（offset 3 から連続）と dx（offset 5）。
    let mut cursor = 3usize;
    let mut offs = Vec::new();
    for sp in &cs.specs {
        let dw = sp.dw.then(|| {
            let o = cursor;
            cursor += sp.o * c * sp.k;
            o
        });
        let db = sp.db.then(|| {
            let o = cursor;
            cursor += sp.o;
            o
        });
        offs.push((dw, db));
    }
    let grad_len = cursor + 2;
    let dx_off = 5usize;
    let dx_len = n * t * c;
    let mut grad = up(&ops, vec![SENTINEL; grad_len], &[grad_len]);
    let mut dx = up(
        &ops,
        vec![SENTINEL; dx_off + dx_len + 3],
        &[dx_off + dx_len + 3],
    );
    let bviews: Vec<ConvPoolBranchBackwardArgs<'_>> = (0..cs.specs.len())
        .map(|i| ConvPoolBranchBackwardArgs {
            w: DeviceBufferView::new(&fwd[i].0, 0, &wshapes[i]).unwrap(),
            g: DeviceBufferView::new(&gbufs[i], 0, &gshapes[i]).unwrap(),
            padding: cs.specs[i].k / 2,
            need: ConvPoolNeed {
                dx: true,
                dw: cs.specs[i].dw,
                db: cs.specs[i].db,
            },
            dw_offset: offs[i].0,
            db_offset: offs[i].1,
        })
        .collect();
    let (ils, bls) = ([l.info_len], [l.bits_len]);
    let args = ConvPoolMultiBackwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        info: DeviceBufferView::new(&info, 0, &ils).unwrap(),
        bits: DeviceBufferView::new(&bits, 0, &bls).unwrap(),
        branches: &bviews,
        merge_order: &cs.order,
    };
    let bt = DispatchFailureCell::new();
    ops.conv_pool_multi_backward_tracked(args, &mut grad, (&mut dx, dx_off), &bt)
        .expect("multi backward");
    let (got_grad, got_dx, got_info) = (down(&ops, &grad), down(&ops, &dx), down(&ops, &info));
    assert!(!bt.is_set(), "token");

    // 比較先: 枝ごとの main の疎な逆伝播 → ホストで合流。
    let xt = Tensor::new(x, &[n, c, t]).unwrap();
    let mut dxs = Vec::new();
    let mut want_grad = vec![SENTINEL; grad_len];
    for (i, sp) in cs.specs.iter().enumerate() {
        let arg: Vec<i32> = (0..n * sp.o)
            .map(|j| {
                got_info[(j / sp.o) * l.sum_o + l.branches[i].col_off + j % sp.o].to_bits() as i32
            })
            .collect();
        let need = ConvPoolNeed {
            dx: true,
            dw: sp.dw,
            db: sp.db,
        };
        let r = ops
            .conv1d_relu_add_max_backward(
                &xt,
                &Tensor::new(fwd[i].3.clone(), &[sp.o, c, sp.k]).unwrap(),
                &Tensor::new(arg, &[n, sp.o]).unwrap(),
                &Tensor::new(gs[i].clone(), &[n, sp.o]).unwrap(),
                sp.k / 2,
                need,
            )
            .expect("single backward");
        if let (Some(off), Some(dw)) = (offs[i].0, r.dw) {
            let d = dw.contiguous().as_slice().unwrap().to_vec();
            want_grad[off..off + d.len()].copy_from_slice(&d);
        }
        if let (Some(off), Some(db)) = (offs[i].1, r.db) {
            let d = db.contiguous().as_slice().unwrap().to_vec();
            want_grad[off..off + d.len()].copy_from_slice(&d);
        }
        dxs.push(r.dx.unwrap().contiguous().as_slice().unwrap().to_vec());
    }
    let mut merged = dxs[cs.order[0]].clone();
    for &bi in &cs.order[1..] {
        for (m, d) in merged.iter_mut().zip(&dxs[bi]) {
            *m += *d;
        }
    }
    for (i, (g, w)) in got_grad.iter().zip(&want_grad).enumerate() {
        assert!(same_class(*g, *w), "grad[{i}]: {g:?} != {w:?}");
    }
    for ni in 0..n {
        for s in 0..t {
            for ci in 0..c {
                let (g, w) = (
                    got_dx[dx_off + (ni * t + s) * c + ci],
                    merged[(ni * c + ci) * t + s],
                );
                assert!(same_class(g, w), "dx[{ni},{s},{ci}]: {g:?} != {w:?}");
            }
        }
    }
    assert!(got_dx[..dx_off].iter().all(|v| *v == SENTINEL), "dx の前");
    assert!(
        got_dx[dx_off + dx_len..].iter().all(|v| *v == SENTINEL),
        "dx の後"
    );
}

const IGN: &str = "Metal 実機（Apple Silicon）依存。CI では実行しない";

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_single_branch_backward_on_c3_shapes() {
    let _ = IGN;
    for n in [64usize, 53] {
        run(&case(
            n,
            64,
            135,
            &[sp(128, 3), sp(128, 5), sp(128, 7)],
            &[2, 1, 0],
        ));
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_across_block_edges_orders_and_need_variants() {
    // 形は順伝播の融合が受ける範囲（o と c*k が 8 の倍数）に限る。
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        run(&case(5, 8, 40, &[sp(72, 3), sp(64, 5), sp(16, 7)], &order));
    }
    run(&case(3, 8, 33, &[sp(136, 1)], &[0]));
    let mut a = sp(72, 3);
    a.dw = false;
    let mut b = sp(16, 5);
    b.db = false;
    let mut c = sp(8, 3);
    c.dw = false;
    c.db = false;
    run(&case(4, 8, 20, &[a, b, c], &[1, 2, 0]));
    run(&case(2, 8, 5, &[sp(8, 5)], &[0]));
}

/// dX の当たり語（o の 32 本）の端数・表を使わない枝（o > 256・k > 9）・s の組をまたぐ時間長。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_on_table_word_edges_and_fallback_branches() {
    run(&case(
        3,
        8,
        41,
        &[sp(8, 3), sp(40, 5), sp(104, 3)],
        &[1, 2, 0],
    ));
    run(&case(
        3,
        8,
        41,
        &[sp(72, 3), sp(264, 5), sp(8, 3)],
        &[2, 0, 1],
    ));
    run(&case(
        2,
        8,
        44,
        &[sp(16, 11), sp(40, 9), sp(8, 3)],
        &[0, 2, 1],
    ));
}

/// 表の境界（o = 256・k = 9 は表で満杯、k = 10 は走査）と、タイルの端（c = 100 はスレッド 250 本、c = 1032 はチャネル組が 2 タイル）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_on_table_capacity_and_tile_edges() {
    run(&case(
        2,
        8,
        45,
        &[sp(256, 9), sp(256, 10), sp(8, 3)],
        &[2, 0, 1],
    ));
    run(&case(
        2,
        100,
        25,
        &[sp(8, 4), sp(40, 2), sp(72, 6)],
        &[0, 2, 1],
    ));
    run(&case(2, 1032, 10, &[sp(8, 3), sp(16, 1)], &[1, 0]));
}

/// bits が全 1 でも、不正な arg を持つ n の dX だけが NaN になり、status に残る。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn invalid_arg_makes_dx_nan_for_its_sample_only() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    let (n, c, t, v, o, k) = (4usize, 8usize, 10usize, 5usize, 8usize, 3usize);
    let l = multi_forward_layout(n, &[(o, t)]).unwrap();
    let ids_b = up(&ops, vec![1.0; n * t], &[n, t]);
    let tab_b = up(&ops, rnd(1, v * c, 2.0), &[v, c]);
    let w_b = up(&ops, rnd(2, o * c * k, 2.0), &[o, c, k]);
    let g_b = up(&ops, rnd(3, n * o, 2.0), &[n, o]);
    let (is, ts, ws, gs) = ([n, t], [v, c], [o, c, k], [n, o]);
    let (ils, bls) = ([l.info_len], [l.bits_len]);
    let bits = up(
        &ops,
        vec![f32::from_bits(u32::MAX); l.bits_len],
        &[l.bits_len],
    );
    let mut arg = vec![f32::from_bits(0); l.info_len];
    arg[0] = f32::from_bits(1000);
    let info = up(&ops, arg, &[l.info_len]);
    let br = [ConvPoolBranchBackwardArgs {
        w: DeviceBufferView::new(&w_b, 0, &ws).unwrap(),
        g: DeviceBufferView::new(&g_b, 0, &gs).unwrap(),
        padding: 1,
        need: ConvPoolNeed {
            dx: true,
            dw: false,
            db: false,
        },
        dw_offset: None,
        db_offset: None,
    }];
    let args = ConvPoolMultiBackwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        info: DeviceBufferView::new(&info, 0, &ils).unwrap(),
        bits: DeviceBufferView::new(&bits, 0, &bls).unwrap(),
        branches: &br,
        merge_order: &[0],
    };
    let mut grad = up(&ops, vec![SENTINEL; 1], &[1]);
    let mut dx = up(&ops, vec![SENTINEL; n * t * c], &[n * t * c]);
    let tok = DispatchFailureCell::new();
    ops.conv_pool_multi_backward_tracked(args, &mut grad, (&mut dx, 0), &tok)
        .expect("encode ok");
    ctx.synchronize().expect("sync");
    assert!(tok.is_set(), "不正な arg は token に登録される");
    let got = down(&ops, &dx);
    for ni in 0..n {
        for x in &got[ni * t * c..(ni + 1) * t * c] {
            assert_eq!(x.is_nan(), ni == 0, "n={ni}: {x}");
        }
    }
}

/// dW 役の行 id の共有（N * k <= 1024）に収まらない形は項ごとに復号する。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_when_row_ids_do_not_fit_the_shared_cache() {
    run(&case(256, 8, 20, &[sp(8, 5), sp(16, 3)], &[1, 0]));
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_with_cancellation_special_values_and_no_hits() {
    let specs = [sp(72, 3), sp(8, 5), sp(16, 3)];
    let mut cs = case(5, 8, 20, &specs, &[2, 0, 1]);
    cs.cancel = true;
    run(&cs);
    let mut cs = case(6, 8, 20, &specs, &[1, 2, 0]);
    cs.specials = true;
    run(&cs);
    let mut cs = case(4, 8, 20, &specs, &[0, 1, 2]);
    cs.bias = -1.0e4;
    run(&cs);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn contract_errors_leave_outputs_untouched() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t, v, o, k) = (4usize, 3usize, 10usize, 5usize, 8usize, 3usize);
    let t_out = t;
    let l = multi_forward_layout(n, &[(o, t_out)]).unwrap();
    let ids_b = up(&ops, vec![1.0; n * t], &[n, t]);
    let tab_b = up(&ops, rnd(1, v * c, 2.0), &[v, c]);
    let w_b = up(&ops, rnd(2, o * c * k, 2.0), &[o, c, k]);
    let g_b = up(&ops, rnd(3, n * o, 2.0), &[n, o]);
    let info = up(&ops, vec![0.0; l.info_len], &[l.info_len]);
    let bits = up(&ops, vec![0.0; l.bits_len], &[l.bits_len]);
    let (is, ts, ws, gs) = ([n, t], [v, c], [o, c, k], [n, o]);
    let (ils, bls) = ([l.info_len], [l.bits_len]);
    let mut grad = up(&ops, vec![SENTINEL; 64 + o * c * k], &[64 + o * c * k]);
    let mut dx = up(&ops, vec![SENTINEL; n * t * c], &[n * t * c]);
    let br = [ConvPoolBranchBackwardArgs {
        w: DeviceBufferView::new(&w_b, 0, &ws).unwrap(),
        g: DeviceBufferView::new(&g_b, 0, &gs).unwrap(),
        padding: 1,
        need: ConvPoolNeed {
            dx: true,
            dw: true,
            db: false,
        },
        dw_offset: Some(0),
        db_offset: None,
    }];
    let mk = |order: &'static [usize]| ConvPoolMultiBackwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        info: DeviceBufferView::new(&info, 0, &ils).unwrap(),
        bits: DeviceBufferView::new(&bits, 0, &bls).unwrap(),
        branches: &br,
        merge_order: order,
    };
    let bits_of = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let before = (bits_of(down(&ops, &grad)), bits_of(down(&ops, &dx)));
    let tok = DispatchFailureCell::new();
    // merge_order が置換でない。
    assert!(matches!(
        ops.conv_pool_multi_backward_tracked(mk(&[1]), &mut grad, (&mut dx, 0), &tok),
        Err(BackendError::InvalidArgument(_))
    ));
    // dx の区間がバッファを超える。
    assert!(matches!(
        ops.conv_pool_multi_backward_tracked(mk(&[0]), &mut grad, (&mut dx, 1), &tok),
        Err(BackendError::InvalidArgument(_))
    ));
    assert_eq!(
        before,
        (bits_of(down(&ops, &grad)), bits_of(down(&ops, &dx)))
    );
    assert!(!tok.is_set());
}

/// 不正な id は dW の要否・arg の値によらず、同期後に token へ登録される。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn invalid_ids_are_reported_without_dw_or_hits() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let ctx = context_cache::cached_context().expect("ctx");
    let (n, c, t, v, o, k) = (4usize, 3usize, 10usize, 5usize, 8usize, 3usize);
    let l = multi_forward_layout(n, &[(o, t)]).unwrap();
    let mut bad = vec![1.0f32; n * t];
    bad[5] = f32::NAN;
    bad[9] = 5.0;
    let ids_b = up(&ops, bad, &[n, t]);
    let tab_b = up(&ops, rnd(1, v * c, 2.0), &[v, c]);
    let w_b = up(&ops, rnd(2, o * c * k, 2.0), &[o, c, k]);
    let g_b = up(&ops, rnd(3, n * o, 2.0), &[n, o]);
    let (is, ts, ws, gs) = ([n, t], [v, c], [o, c, k], [n, o]);
    let (ils, bls) = ([l.info_len], [l.bits_len]);
    let bits = up(&ops, vec![0.0; l.bits_len], &[l.bits_len]);
    // arg が全て 0（有効）で dW 不要の場合と、arg が全て -1（命中なし）で dW 要の場合。
    let no_hit = f32::from_bits(-1i32 as u32);
    for (fill, dw) in [(0.0f32, false), (no_hit, true)] {
        let info = up(&ops, vec![fill; l.info_len], &[l.info_len]);
        let br = [ConvPoolBranchBackwardArgs {
            w: DeviceBufferView::new(&w_b, 0, &ws).unwrap(),
            g: DeviceBufferView::new(&g_b, 0, &gs).unwrap(),
            padding: 1,
            need: ConvPoolNeed {
                dx: true,
                dw,
                db: false,
            },
            dw_offset: dw.then_some(0),
            db_offset: None,
        }];
        let args = ConvPoolMultiBackwardArgs {
            ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
            table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
            info: DeviceBufferView::new(&info, 0, &ils).unwrap(),
            bits: DeviceBufferView::new(&bits, 0, &bls).unwrap(),
            branches: &br,
            merge_order: &[0],
        };
        let mut grad = up(&ops, vec![SENTINEL; o * c * k], &[o * c * k]);
        let mut dx = up(&ops, vec![SENTINEL; n * t * c], &[n * t * c]);
        let tok = DispatchFailureCell::new();
        ops.conv_pool_multi_backward_tracked(args, &mut grad, (&mut dx, 0), &tok)
            .expect("encode ok");
        ctx.synchronize().expect("sync");
        assert!(tok.is_set(), "dw={dw}: 不正な id は token に登録される");
    }
}
