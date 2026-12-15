//! 3 枝の embedding gather 融合順伝播の実機確認（`#[ignore]`）。判定は bit 一致（NaN はクラス一致）で tolerance は使わない。
//! 比較先は、ホストで gather・転置した x を 3 枝別々に `conv1d_relu_add_max_forward` へ流した結果。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_c3_fused_real_device_tests_5184 -- --ignored --nocapture --test-threads=1`
//! 一致数（info の面 1）は実機の比較先が無いため、ホストモデルの検査（`replay_c3_fused_model`）が担う。

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBranchDeviceArgs, EmbedConvPoolMultiForwardArgs, multi_forward_layout,
};
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;

#[derive(Clone, Copy)]
struct Spec {
    o: usize,
    k: usize,
    bias: bool,
    full_mask: bool,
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
    ids: Vec<f32>,
    table: Vec<f32>,
}

fn base_case(n: usize, c: usize, t: usize, v: usize, specs: &[Spec]) -> Case {
    let ids = rnd(7, n * t, 1.0)
        .iter()
        .map(|r| (((r + 0.5) * v as f32) as usize).min(v - 1) as f32)
        .collect();
    Case {
        n,
        c,
        t,
        v,
        specs: specs.to_vec(),
        ids,
        table: rnd(8, v * c, 2.0),
    }
}

/// 融合を 1 回流して、枝ごとの単独実行と突き合わせる。`ids`・`table` は特殊値を含んでよい（id は有効なもの）。
fn run(cs: &Case) {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t) = (cs.n, cs.c, cs.t);
    // ホストで gather・転置（bit のコピー）。
    let mut x = vec![0.0f32; n * c * t];
    for ni in 0..n {
        for s in 0..t {
            let row = cs.ids[ni * t + s] as usize;
            for ci in 0..c {
                x[(ni * c + ci) * t + s] = cs.table[row * c + ci];
            }
        }
    }
    let ids_b = up(&ops, cs.ids.clone(), &[n, t]);
    let tab_b = up(&ops, cs.table.clone(), &[cs.v, c]);
    let mut bufs = Vec::new();
    let mut dims = Vec::new();
    for (i, sp) in cs.specs.iter().enumerate() {
        let pad = sp.k / 2;
        let t_out = t + 2 * pad + 1 - sp.k;
        let mshape = if sp.full_mask {
            vec![n, sp.o, t_out]
        } else {
            vec![n, 1, t_out]
        };
        let mlen: usize = mshape.iter().product();
        let mask: Vec<f32> = rnd(30 + i as u64, mlen, 1.0)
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
        let b = sp.bias.then(|| rnd(20 + i as u64, sp.o, 2.0));
        bufs.push((
            up(&ops, w.clone(), &[sp.o, c, sp.k]),
            b.as_ref().map(|b| up(&ops, b.clone(), &[sp.o])),
            up(&ops, mask.clone(), &mshape),
            (w, b, mask, mshape),
        ));
        dims.push((sp.o, t_out));
    }
    let l = multi_forward_layout(n, &dims).unwrap();
    let shapes: Vec<_> = cs
        .specs
        .iter()
        .map(|sp| ([sp.o, c, sp.k], [sp.o]))
        .collect();
    let views: Vec<ConvPoolBranchDeviceArgs<'_>> = bufs
        .iter()
        .zip(&shapes)
        .zip(&cs.specs)
        .map(
            |(((wb, bb, mb, (_, _, _, ms)), (ws, bs)), sp)| ConvPoolBranchDeviceArgs {
                w: DeviceBufferView::new(wb, 0, ws).unwrap(),
                b: bb
                    .as_ref()
                    .map(|b| DeviceBufferView::new(b, 0, bs).unwrap()),
                mask: DeviceBufferView::new(mb, 0, ms).unwrap(),
                padding: sp.k / 2,
            },
        )
        .collect();
    let (is, ts) = ([n, t], [cs.v, c]);
    let args = EmbedConvPoolMultiForwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        branches: &views,
    };
    let mut pooled = up(&ops, vec![7.5; l.pooled_len], &[l.pooled_len]);
    let mut info = up(&ops, vec![7.5; l.info_len], &[l.info_len]);
    let mut bits = up(&ops, vec![7.5; l.bits_len], &[l.bits_len]);
    let token = DispatchFailureCell::new();
    ops.embed_conv_pool_multi_forward_tracked(args, &mut pooled, &mut info, &mut bits, &token)
        .expect("multi forward");
    let (gp, gi, gb) = (down(&ops, &pooled), down(&ops, &info), down(&ops, &bits));
    assert!(!token.is_set(), "token");

    let plane = l.pooled_len;
    let mut want_bits = vec![0u32; l.bits_len];
    for (bi, sp) in cs.specs.iter().enumerate() {
        let bl = l.branches[bi];
        let (w, b, mask, mshape) = &bufs[bi].3;
        let xt = Tensor::new(x.clone(), &[n, c, t]).unwrap();
        let wt = Tensor::new(w.clone(), &[sp.o, c, sp.k]).unwrap();
        let bt = b.as_ref().map(|b| Tensor::new(b.clone(), &[sp.o]).unwrap());
        let mt = Tensor::new(mask.clone(), mshape).unwrap();
        let r = ops
            .conv1d_relu_add_max_forward(&xt, &wt, bt.as_ref(), &mt, sp.k / 2)
            .expect("single forward");
        let rp = r.pooled.contiguous().as_slice().unwrap().to_vec();
        let ra = r.arg.contiguous().as_slice().unwrap().to_vec();
        for ni in 0..n {
            for co in 0..sp.o {
                let oi = ni * l.sum_o + bl.col_off + co;
                let i = ni * sp.o + co;
                assert!(same_class(gp[oi], rp[i]), "branch {bi} pooled[{ni},{co}]");
                assert_eq!(gi[oi].to_bits() as i32, ra[i], "branch {bi} arg[{ni},{co}]");
                assert_eq!(
                    gi[2 * plane + oi].to_bits(),
                    u32::from(ra[i] >= 0),
                    "branch {bi} valid[{ni},{co}]"
                );
                if ra[i] >= 0 {
                    let a = ra[i] as usize;
                    let wi = bl.bits_off + (ni * bl.blocks + co / 64) * bl.words_per_row + a / 32;
                    want_bits[wi] |= 1 << (a % 32);
                }
            }
        }
    }
    for (i, (g, w)) in gb.iter().zip(&want_bits).enumerate() {
        assert_eq!(g.to_bits(), *w, "bits[{i}]");
    }
}

fn sp(o: usize, k: usize, bias: bool, full_mask: bool) -> Spec {
    Spec {
        o,
        k,
        bias,
        full_mask,
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_single_branch_forward_on_c3_shapes() {
    for n in [64usize, 53] {
        run(&base_case(
            n,
            64,
            135,
            200,
            &[
                sp(128, 3, true, false),
                sp(128, 5, true, false),
                sp(128, 7, true, false),
            ],
        ));
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_across_tiles_tails_and_mask_forms() {
    run(&base_case(
        4,
        16,
        300,
        30,
        &[sp(72, 3, true, true), sp(8, 5, false, false)],
    ));
    run(&base_case(3, 8, 40, 9, &[sp(24, 1, false, true)]));
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn matches_with_ties_and_special_values() {
    // 定数の表と w（同点）。
    let mut cs = base_case(4, 8, 300, 4, &[sp(8, 1, false, false)]);
    cs.table = vec![1.0; cs.v * cs.c];
    run(&cs);
    // -0・inf・非正規化数を含む表。
    let mut cs = base_case(4, 8, 40, 6, &[sp(8, 3, true, false)]);
    for (i, s) in [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        -1.0e-40,
    ]
    .iter()
    .enumerate()
    {
        cs.table[i * cs.c] = *s;
        cs.table[i * cs.c + 3] = *s;
    }
    run(&cs);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn contract_errors_and_deferred_invalid_id() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ops = MetalBackendOps::new();
    let (n, c, t, v, o, k) = (4usize, 8usize, 20usize, 5usize, 8usize, 3usize);
    let t_out = t;
    let ids_b = up(&ops, vec![1.0; n * t], &[n, t]);
    let tab_b = up(&ops, rnd(1, v * c, 2.0), &[v, c]);
    let w_b = up(&ops, rnd(2, o * c * k, 2.0), &[o, c, k]);
    let m_b = up(&ops, vec![0.0; n * t_out], &[n, 1, t_out]);
    let (is, ts, ws, ms) = ([n, t], [v, c], [o, c, k], [n, 1, t_out]);
    let br = [ConvPoolBranchDeviceArgs {
        w: DeviceBufferView::new(&w_b, 0, &ws).unwrap(),
        b: None,
        mask: DeviceBufferView::new(&m_b, 0, &ms).unwrap(),
        padding: 1,
    }];
    let args = EmbedConvPoolMultiForwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        branches: &br,
    };
    let l = multi_forward_layout(n, &[(o, t_out)]).unwrap();
    let mk = |len| up(&ops, vec![7.5; len], &[len]);
    let (mut p, mut i, mut b) = (mk(l.pooled_len), mk(l.info_len), mk(l.bits_len));

    // 呼び出しは待たず、token をバッチへ登録する。
    let ctx = context_cache::cached_context().expect("ctx");
    ctx.synchronize().expect("drain");
    let token = DispatchFailureCell::new();
    let before = ctx.diagnostic_batch_counters();
    ops.embed_conv_pool_multi_forward_tracked(args, &mut p, &mut i, &mut b, &token)
        .expect("ok");
    let after = ctx.diagnostic_batch_counters();
    assert_eq!(after.wait_until_completed, before.wait_until_completed);
    assert!(after.encode_calls > before.encode_calls);
    ctx.synchronize().expect("sync");
    assert!(!token.is_set());

    // 出力の不足・別名は encode 前に型付きエラーで、出力は不変。
    // info・bits は整数のビット列を f32 として持ち NaN の型も含むので、ビットで比べる。
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let snapshot = (down(&ops, &p), down(&ops, &i), down(&ops, &b));
    let mut short = mk(l.pooled_len - 1);
    let t2 = DispatchFailureCell::new();
    assert!(matches!(
        ops.embed_conv_pool_multi_forward_tracked(args, &mut short, &mut i, &mut b, &t2),
        Err(BackendError::InvalidArgument(_))
    ));
    assert_eq!(bits(down(&ops, &i)), bits(snapshot.1));
    assert_eq!(bits(down(&ops, &b)), bits(snapshot.2));
    assert!(!t2.is_set());

    // 不正な id は同期後に token が InvalidArgument を返す。
    let mut bad = vec![1.0f32; n * t];
    bad[5] = f32::NAN;
    bad[9] = 5.0;
    let bad_b = up(&ops, bad, &[n, t]);
    let args_bad = EmbedConvPoolMultiForwardArgs {
        ids: DeviceBufferView::new(&bad_b, 0, &is).unwrap(),
        ..args
    };
    let t3 = DispatchFailureCell::new();
    ops.embed_conv_pool_multi_forward_tracked(args_bad, &mut p, &mut i, &mut b, &t3)
        .expect("encode ok");
    ctx.synchronize().expect("sync");
    assert!(t3.is_set(), "不正な id は token に登録される");
}
