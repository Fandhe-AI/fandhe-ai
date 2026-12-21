//! 融合逆伝播カーネルの dX 合流（条件つきネイティブ f32 加算）の実機確認（`#[ignore]`）。
//! 判定は GPU の出力と逐語ホストモデル（枝を 1 本ずつ流した dX を合流順に binary64 経由で足した値）の
//! `to_bits` 完全一致（NaN の中身も含む）。tolerance は使わない。
//! 入力は乱数・C3 の実形・指数部 26/27/28 の境目・相殺・overflow・非正規化数・NaN・inf・ゼロ行。
//! 空振り防止のため、ネイティブ加算に入る 4 チャネル群と戻る群の両方が実際に存在することも確かめる。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib replay_c3_backward_merge_real_device_tests_5306 -- --ignored --nocapture --test-threads=1`

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBranchBackwardArgs, ConvPoolMultiBackwardArgs, multi_forward_layout,
};
use fandhe_ai_tensor_core::{BackendOps, DispatchFailureCell, Tensor};

use crate::context_cache;
use crate::ops::MetalBackendOps;
use crate::replay_c3_backward::conv_pool_multi_backward_tracked_impl;
use crate::soft_f64;

const SENTINEL: f32 = 12345.678;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// [-1, 1)。
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 20) as usize % n
    }
}

fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Plain,
    /// 枝・チャネル群ごとに積の指数を 2^-103〜2^-95（指数部 24〜32）に散らす。
    Boundary,
    /// 枝 1 が枝 0 の符号反転（d が相殺して +0 になる）。
    Cancel,
    /// 積が 2^126 前後（合流が overflow する）。
    Huge,
    /// kw をまたぐ和の相殺で dX が非正規化数になる。
    Subnormal,
    /// g と w に NaN・inf・±0・非正規化数を混ぜる。
    Specials,
    /// w がすべて 0。
    ZeroW,
}

struct Inputs {
    n: usize,
    c: usize,
    t: usize,
    specs: Vec<(usize, usize)>,
    ids: Vec<f32>,
    table: Vec<f32>,
    ws: Vec<Vec<f32>>,
    gs: Vec<Vec<f32>>,
    args: Vec<Vec<i32>>,
}

fn gen_inputs(
    kind: Kind,
    seed: u64,
    n: usize,
    c: usize,
    t: usize,
    specs: &[(usize, usize)],
) -> Inputs {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let v = 17usize;
    let ids: Vec<f32> = (0..n * t).map(|_| r.below(v) as f32).collect();
    let table: Vec<f32> = (0..v * c).map(|_| r.unit() * 2.0).collect();
    let mut ws: Vec<Vec<f32>> = Vec::new();
    let mut gs: Vec<Vec<f32>> = Vec::new();
    let mut args: Vec<Vec<i32>> = Vec::new();
    for (bi, &(o, k)) in specs.iter().enumerate() {
        let pad = k / 2;
        let t_out = t + 2 * pad + 1 - k;
        let mut a: Vec<i32> = (0..n * o)
            .map(|_| {
                if r.below(100) < 15 {
                    -1
                } else {
                    r.below(t_out) as i32
                }
            })
            .collect();
        let (eg, mut w): (i32, Vec<f32>) = match kind {
            Kind::Boundary => {
                // 積 ~2^(eg + ew)。ew は 4 チャネル群ごと（6 割）か、チャネルごと（4 割。群が混ざる）に決める。
                let eg = -50;
                let mut grp = vec![0i32; c];
                for g4 in 0..c.div_ceil(4) {
                    let e = -50 + r.below(9) as i32 - 4;
                    for slot in &mut grp[g4 * 4..((g4 + 1) * 4).min(c)] {
                        *slot = if r.below(10) < 6 {
                            e
                        } else {
                            -50 + r.below(9) as i32 - 4
                        };
                    }
                }
                let w = (0..o * c * k)
                    .map(|j| r.unit() * pow2(grp[(j / k) % c]))
                    .collect();
                (eg, w)
            }
            // 積が [2^127, 1.44 * 2^127]（正）。当たり 1 件の dX は有限で、2 本の枝の合流は FLT_MAX を超える。
            Kind::Huge => (
                63,
                (0..o * c * k)
                    .map(|_| (1.0 + 0.2 * r.unit().abs()) * pow2(64))
                    .collect(),
            ),
            Kind::Subnormal => {
                // o 0 は tp = 5、o 1 は tp = 6、それ以外は当たりなし。w は 1.5 * 2^-126 と -2^-126（和は 2^-127）。
                for ni in 0..n {
                    for oi in 0..o {
                        a[ni * o + oi] = match oi {
                            0 => 5,
                            1 => 6,
                            _ => -1,
                        };
                    }
                }
                let w = (0..o * c * k)
                    .map(|j| match j / (c * k) {
                        0 => 1.5 * pow2(-126),
                        1 => -pow2(-126),
                        _ => 0.25,
                    })
                    .collect();
                (0, w)
            }
            Kind::ZeroW => (0, vec![0.0; o * c * k]),
            _ => (0, (0..o * c * k).map(|_| r.unit() * 2.0).collect()),
        };
        let mut g: Vec<f32> = match kind {
            Kind::Subnormal => vec![1.0; n * o],
            Kind::Huge => (0..n * o)
                .map(|_| (1.0 + 0.2 * r.unit().abs()) * pow2(eg))
                .collect(),
            _ => (0..n * o).map(|_| r.unit() * pow2(eg)).collect(),
        };
        if kind == Kind::Specials {
            let sp = [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                1e-40,
                -1e-40,
                f32::MAX,
                f32::MIN_POSITIVE,
            ];
            for (j, x) in g.iter_mut().enumerate() {
                if j % 9 == 4 {
                    *x = sp[(j / 9) % sp.len()];
                }
            }
            for (j, x) in w.iter_mut().enumerate() {
                if j % 13 == 6 {
                    *x = sp[(j / 13) % sp.len()];
                }
            }
        }
        if kind == Kind::Cancel && bi == 1 {
            assert_eq!(specs[0], specs[1], "Cancel は枝 0・1 の形が同じ");
            ws.push(ws[0].iter().map(|x: &f32| -*x).collect::<Vec<f32>>());
            gs.push(gs[0].clone());
            args.push(args[0].clone());
            continue;
        }
        ws.push(w);
        gs.push(g);
        args.push(a);
    }
    Inputs {
        n,
        c,
        t,
        specs: specs.to_vec(),
        ids,
        table,
        ws,
        gs,
        args,
    }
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

/// 出力（dx ビット列と status の有無）。
struct Out {
    dx: Vec<u32>,
    status_set: bool,
}

/// `sel` の枝だけを `order`（`sel` への添字の置換）で流す。dW・db とも求める。
fn exec(ops: &MetalBackendOps, inp: &Inputs, sel: &[usize], order: &[usize]) -> Out {
    let (n, c, t) = (inp.n, inp.c, inp.t);
    let v = inp.table.len() / c;
    let dims: Vec<(usize, usize)> = sel
        .iter()
        .map(|&b| {
            let (o, k) = inp.specs[b];
            (o, t + 2 * (k / 2) + 1 - k)
        })
        .collect();
    let l = multi_forward_layout(n, &dims).unwrap();
    let mut info = vec![0.0f32; l.info_len];
    for (si, &b) in sel.iter().enumerate() {
        let (o, _) = inp.specs[b];
        for ni in 0..n {
            for oi in 0..o {
                info[ni * l.sum_o + l.branches[si].col_off + oi] =
                    f32::from_bits(inp.args[b][ni * o + oi] as u32);
            }
        }
    }
    let ids_b = up(ops, inp.ids.clone(), &[n, t]);
    let tab_b = up(ops, inp.table.clone(), &[v, c]);
    let info_b = up(ops, info, &[l.info_len]);
    let bits_b = up(
        ops,
        vec![f32::from_bits(u32::MAX); l.bits_len],
        &[l.bits_len],
    );
    let wb: Vec<_> = sel
        .iter()
        .map(|&b| up(ops, inp.ws[b].clone(), &[inp.specs[b].0, c, inp.specs[b].1]))
        .collect();
    let gb: Vec<_> = sel
        .iter()
        .map(|&b| up(ops, inp.gs[b].clone(), &[n, inp.specs[b].0]))
        .collect();
    let wsh: Vec<[usize; 3]> = sel
        .iter()
        .map(|&b| [inp.specs[b].0, c, inp.specs[b].1])
        .collect();
    let gsh: Vec<[usize; 2]> = sel.iter().map(|&b| [n, inp.specs[b].0]).collect();
    let mut cursor = 3usize;
    let mut offs = Vec::new();
    for &b in sel {
        let (o, k) = inp.specs[b];
        let dw = cursor;
        cursor += o * c * k;
        let db = cursor;
        cursor += o;
        offs.push((dw, db));
    }
    let grad_len = cursor + 2;
    let dx_off = 5usize;
    let dx_len = n * t * c;
    let mut grad = up(ops, vec![SENTINEL; grad_len], &[grad_len]);
    let mut dx = up(
        ops,
        vec![SENTINEL; dx_off + dx_len + 3],
        &[dx_off + dx_len + 3],
    );
    let bviews: Vec<ConvPoolBranchBackwardArgs<'_>> = (0..sel.len())
        .map(|i| ConvPoolBranchBackwardArgs {
            w: DeviceBufferView::new(&wb[i], 0, &wsh[i]).unwrap(),
            g: DeviceBufferView::new(&gb[i], 0, &gsh[i]).unwrap(),
            padding: inp.specs[sel[i]].1 / 2,
            need: ConvPoolNeed {
                dx: true,
                dw: true,
                db: true,
            },
            dw_offset: Some(offs[i].0),
            db_offset: Some(offs[i].1),
        })
        .collect();
    let (is, ts, ils, bls) = ([n, t], [v, c], [l.info_len], [l.bits_len]);
    let args = ConvPoolMultiBackwardArgs {
        ids: DeviceBufferView::new(&ids_b, 0, &is).unwrap(),
        table: DeviceBufferView::new(&tab_b, 0, &ts).unwrap(),
        info: DeviceBufferView::new(&info_b, 0, &ils).unwrap(),
        bits: DeviceBufferView::new(&bits_b, 0, &bls).unwrap(),
        branches: &bviews,
        merge_order: order,
    };
    let tok = DispatchFailureCell::new();
    conv_pool_multi_backward_tracked_impl(args, &mut grad, (&mut dx, dx_off), &tok)
        .expect("multi backward");
    let d = down(ops, &dx);
    let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
    assert!(
        d[..dx_off].iter().all(|x| *x == SENTINEL)
            && d[dx_off + dx_len..].iter().all(|x| *x == SENTINEL),
        "dx の外側を書いた"
    );
    Out {
        dx: bits(&d[dx_off..dx_off + dx_len]),
        status_set: tok.is_set(),
    }
}

/// 逐語ホストモデル: 単独の枝の dX（`[N,T,C]`）を合流順に soft-f64 で足す。速い経路の条件が成り立つ 4 チャネル群の数も返す。
fn host_merge(singles: &[Vec<u32>], order: &[usize], c: usize) -> (Vec<u32>, usize, usize) {
    let mut cur = singles[order[0]].clone();
    let (mut native, mut fallback) = (0usize, 0usize);
    let ok = |b: u32| {
        let e = (b >> 23) & 0xFF;
        (b & 0x7FFF_FFFF) == 0 || (27..=254).contains(&e)
    };
    for &bi in &order[1..] {
        let d = &singles[bi];
        let groups = c.div_ceil(4);
        for base in (0..cur.len()).step_by(c) {
            for g4 in 0..groups {
                let range = base + g4 * 4..base + ((g4 + 1) * 4).min(c);
                if range.clone().all(|j| ok(cur[j]) && ok(d[j])) {
                    native += 1;
                } else {
                    fallback += 1;
                }
            }
        }
        for (x, y) in cur.iter_mut().zip(d) {
            *x = soft_f64::narrow_f64_bits(soft_f64::add_f64_bits(
                soft_f64::widen_f32_bits(*x),
                soft_f64::widen_f32_bits(*y),
            ));
        }
    }
    (cur, native, fallback)
}

fn same(a: &[u32], b: &[u32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x, y, "{what}[{i}]: {x:#010x} != {y:#010x}");
    }
}

/// GPU の dX を、枝を 1 本ずつ流した dX を合流順に binary64 経由で足した逐語モデルと突き合わせる。
/// ネイティブ加算に入る群の数と、binary64 経由に戻る群の数（native・fallback）を返す。
fn check(ops: &MetalBackendOps, label: &str, inp: &Inputs, order: &[usize]) -> (usize, usize) {
    let all: Vec<usize> = (0..inp.specs.len()).collect();
    let got = exec(ops, inp, &all, order);
    let singles: Vec<Vec<u32>> = all
        .iter()
        .map(|&b| {
            let one = exec(ops, inp, &[b], &[0]);
            assert!(!one.status_set, "{label}: 単独の枝 {b} で status が立った");
            one.dx
        })
        .collect();
    let (model, native, fallback) = host_merge(&singles, order, inp.c);
    assert!(!got.status_set, "{label}: status が立った");
    same(&model, &got.dx, &format!("{label} dx vs model"));
    println!(
        "{label}: order={order:?} native_groups={native} fallback_groups={fallback} dx_len={}",
        got.dx.len()
    );
    (native, fallback)
}

fn setup() -> (std::sync::RwLockWriteGuard<'static, ()>, MetalBackendOps) {
    (crate::test_gpu_lock::exclusive(), MetalBackendOps::new())
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn merge_matches_model_on_random_and_c3_shapes() {
    let (_gpu, ops) = setup();
    // 通常の乱数・形の端（c が小さい形と c = 64 の形）。
    let small = [(8usize, 3usize), (16, 5), (8, 7)];
    for (c, order) in [(8usize, [0usize, 1, 2]), (64, [2, 1, 0]), (52, [1, 0, 2])] {
        let inp = gen_inputs(Kind::Plain, 11 + c as u64, 5, c, 40, &small);
        check(&ops, &format!("plain c={c}"), &inp, &order);
    }
    // C3 の実形（N=64・T=135・c=64・o=128・k=3/5/7）と N=53。
    for n in [64usize, 53] {
        let inp = gen_inputs(Kind::Plain, 3, n, 64, 135, &[(128, 3), (128, 5), (128, 7)]);
        check(&ops, &format!("c3 n={n}"), &inp, &[2, 1, 0]);
    }
    // dW・db の要素数が 256 ちょうど・257 になる形（c*5 + 1）。
    for c in [51usize, 52] {
        let inp = gen_inputs(
            Kind::Plain,
            5 + c as u64,
            4,
            c,
            30,
            &[(8, 5), (8, 3), (8, 5)],
        );
        check(&ops, &format!("256 境目 c={c}"), &inp, &[0, 2, 1]);
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn merge_matches_model_at_the_exponent_boundary() {
    let (_gpu, ops) = setup();
    let (mut native, mut fallback) = (0usize, 0usize);
    for (seed, order) in [
        (1u64, [0usize, 1, 2]),
        (2, [2, 0, 1]),
        (3, [1, 2, 0]),
        (4, [2, 1, 0]),
    ] {
        let inp = gen_inputs(
            Kind::Boundary,
            seed,
            6,
            64,
            60,
            &[(128, 3), (128, 5), (128, 7)],
        );
        let (a, b) = check(&ops, &format!("boundary seed={seed}"), &inp, &order);
        native += a;
        fallback += b;
    }
    // 速い経路に入る群と、戻る群のどちらもある（空振りしていない）。
    assert!(
        native > 0 && fallback > 0,
        "native={native} fallback={fallback}"
    );
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn merge_matches_model_on_cancellation_overflow_subnormal_and_specials() {
    let (_gpu, ops) = setup();
    let same_spec = [(8usize, 3usize), (8, 3), (8, 5)];
    // 相殺: 枝 1 は枝 0 の符号反転。合流の和が +0 になる。
    let inp = gen_inputs(Kind::Cancel, 21, 4, 64, 30, &same_spec);
    for order in [[0usize, 1, 2], [0, 2, 1], [2, 0, 1]] {
        check(&ops, "cancel", &inp, &order);
    }
    let all: Vec<usize> = (0..3).collect();
    let b = exec(&ops, &inp, &all, &[0, 1, 2]);
    // 枝 0 + 枝 1 は全要素 +0、枝 2 を足すので、枝 2 の dX と一致する（相殺が届いている）。
    let only2 = exec(&ops, &inp, &[2], &[0]);
    same(&b.dx, &only2.dx, "cancel: (d0 + -d0) + d2 == d2");
    assert!(
        only2.dx.iter().any(|x| (x & 0x7FFF_FFFF) != 0),
        "枝 2 の dX が全部 0"
    );

    // overflow: 合流で inf になる要素がある。
    let inp = gen_inputs(Kind::Huge, 22, 4, 8, 20, &[(8, 3), (8, 3), (8, 3)]);
    for order in [[0usize, 1, 2], [2, 1, 0]] {
        check(&ops, "huge", &inp, &order);
    }
    let b = exec(&ops, &inp, &(0..3).collect::<Vec<_>>(), &[0, 1, 2]);
    let singles: Vec<Vec<u32>> = (0..3).map(|bi| exec(&ops, &inp, &[bi], &[0]).dx).collect();
    // 単独の dX がどれも有限なのに、合流で inf になった要素（合流の overflow）がある。
    let merge_overflow = (0..b.dx.len())
        .filter(|&j| {
            f32::from_bits(b.dx[j]).is_infinite()
                && singles.iter().all(|s| f32::from_bits(s[j]).is_finite())
        })
        .count();
    println!("huge: 合流で overflow した要素 {merge_overflow}");
    assert!(
        merge_overflow > 0,
        "合流の overflow が無い（入力が届いていない）"
    );
    assert!(
        b.dx.iter()
            .any(|x| f32::from_bits(*x).is_finite() && *x != 0),
        "有限の要素が無い"
    );

    // 非正規化数: 単独の枝の dX に非正規化数（指数部 0・非零）がある。
    let inp = gen_inputs(Kind::Subnormal, 23, 3, 8, 20, &[(8, 3), (8, 3), (8, 3)]);
    for order in [[0usize, 1, 2], [1, 2, 0]] {
        check(&ops, "subnormal", &inp, &order);
    }
    let one = exec(&ops, &inp, &[0], &[0]);
    assert!(
        one.dx
            .iter()
            .any(|x| (x >> 23) & 0xFF == 0 && (x & 0x7F_FFFF) != 0),
        "非正規化数の dX が無い（入力が届いていない）"
    );

    // NaN・inf・±0・非正規化数を g と w に混ぜる。
    let inp = gen_inputs(Kind::Specials, 24, 5, 64, 30, &[(16, 3), (16, 5), (16, 7)]);
    for order in [[0usize, 1, 2], [2, 0, 1]] {
        check(&ops, "specials", &inp, &order);
    }
    let b = exec(&ops, &inp, &(0..3).collect::<Vec<_>>(), &[0, 1, 2]);
    assert!(
        b.dx.iter().any(|x| f32::from_bits(*x).is_nan()),
        "NaN が無い"
    );

    // w がすべて 0: dX は +0 だけ（0 どうしの合流）。
    let inp = gen_inputs(Kind::ZeroW, 25, 4, 64, 30, &[(8, 3), (8, 5), (8, 7)]);
    check(&ops, "zero w", &inp, &[0, 1, 2]);
    let b = exec(&ops, &inp, &(0..3).collect::<Vec<_>>(), &[0, 1, 2]);
    assert!(b.dx.iter().all(|x| *x == 0), "w = 0 の dX は +0");
}

/// 条件を満たす対（指数部 27〜254 または 0）の GPU のネイティブ f32 加算が、binary64 経由の合流と bit 一致する。
/// Boundary 入力は境目の前後を多数含み、ネイティブ加算に入る群が実際に存在することも確かめる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn gpu_native_add_matches_soft_combine_for_every_admitted_pair() {
    let (_gpu, ops) = setup();
    let mut total_native = 0;
    for seed in 30..34u64 {
        let inp = gen_inputs(
            Kind::Boundary,
            seed,
            4,
            64,
            40,
            &[(64, 3), (64, 3), (64, 3)],
        );
        for order in [[0usize, 1, 2], [1, 0, 2]] {
            total_native += check(&ops, &format!("native seed={seed}"), &inp, &order).0;
        }
    }
    assert!(total_native > 0);
}
