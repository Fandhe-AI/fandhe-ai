//! `extremum_first_match_vjp`／`extremum_even_split_vjp` が変更前の実装（複製＋3 段走査）と
//! ビット単位で一致することを確かめる回帰テスト（`grad.rs` から `#[path]` で取り込む）。

use super::*;

fn reference_first_match_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let in_shape = input.shape().to_vec();
    let in_data = dense_vec(input);
    let g_data = dense_vec(g);
    let out_data = dense_vec(out_value);
    let mut grad = vec![0f32; in_data.len()];
    match dim {
        None => {
            if let (Some(target), Some(gv)) = (out_data.first(), g_data.first())
                && let Some(idx) = in_data.iter().position(|&v| v == *target)
            {
                grad[idx] = *gv;
            }
        }
        Some(axis) => {
            let outer: usize = in_shape[..axis].iter().product();
            let axis_len = in_shape[axis];
            let inner: usize = in_shape[axis + 1..].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let out_idx = o * inner + i;
                    // `out_data`/`g_data` の要素数は `reduce_out_shape`
                    // の契約上 `outer * inner` と一致するはずだが、
                    // 本ファイルの他ヘルパー（`transpose2d`／
                    // `unreduce_broadcast` 等）と同様、契約違反時に
                    // release ビルドで境界外アクセス panic させず
                    // `debug_assert!` で検知しつつ安全側（当該要素の
                    // 勾配は 0 のまま）へフォールバックする
                    // （coding-rust.md「本番経路で unwrap/expect を
                    // 使わない」方針の趣旨に揃える）。
                    let (Some(&target), Some(&g_val)) =
                        (out_data.get(out_idx), g_data.get(out_idx))
                    else {
                        debug_assert!(
                            false,
                            "max_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                        );
                        continue;
                    };
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        match in_data.get(src) {
                            Some(&v) if v == target => {
                                grad[src] = g_val;
                                break;
                            }
                            Some(_) => {}
                            None => {
                                debug_assert!(
                                    false,
                                    "max_vjp: input の要素数が in_shape と不一致（契約違反）"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    build_tensor(grad, &in_shape)
}

fn reference_even_split_vjp(
    input: &Tensor<f32>,
    dim: Option<usize>,
    out_value: &Tensor<f32>,
    g: &Tensor<f32>,
) -> Tensor<f32> {
    let in_shape = input.shape().to_vec();
    let in_data = dense_vec(input);
    let g_data = dense_vec(g);
    let out_data = dense_vec(out_value);
    let mut grad = vec![0f32; in_data.len()];
    match dim {
        None => {
            if let (Some(&target), Some(&gv)) = (out_data.first(), g_data.first()) {
                let k = in_data.iter().filter(|&&v| v == target).count();
                if k > 0 {
                    let share = gv / (k as f32);
                    for (dst, &v) in grad.iter_mut().zip(in_data.iter()) {
                        if v == target {
                            *dst = share;
                        }
                    }
                }
            }
        }
        Some(axis) => {
            let outer: usize = in_shape[..axis].iter().product();
            let axis_len = in_shape[axis];
            let inner: usize = in_shape[axis + 1..].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let out_idx = o * inner + i;
                    // `extremum_first_match_vjp` と同じ「契約違反時は
                    // `debug_assert!` で検知しつつ安全側（当該 lane の
                    // 勾配は 0 のまま）へフォールバックする」規律
                    // （coding-rust.md「本番経路で unwrap/expect を
                    // 使わない」方針の趣旨に揃える）。
                    let (Some(&target), Some(&g_val)) =
                        (out_data.get(out_idx), g_data.get(out_idx))
                    else {
                        debug_assert!(
                            false,
                            "extremum_even_split_vjp: out_value/g の要素数が reduce_out_shape の想定と不一致（契約違反）"
                        );
                        continue;
                    };
                    let mut k: usize = 0;
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        match in_data.get(src) {
                            Some(&v) if v == target => k += 1,
                            Some(_) => {}
                            None => {
                                debug_assert!(
                                    false,
                                    "extremum_even_split_vjp: input の要素数が in_shape と不一致（契約違反）"
                                );
                            }
                        }
                    }
                    if k == 0 {
                        continue;
                    }
                    let share = g_val / (k as f32);
                    for a in 0..axis_len {
                        let src = (o * axis_len + a) * inner + i;
                        if let Some(&v) = in_data.get(src)
                            && v == target
                        {
                            grad[src] = share;
                        }
                    }
                }
            }
        }
    }
    build_tensor(grad, &in_shape)
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick(&mut self, set: &[f32]) -> f32 {
        set[(self.next() as usize) % set.len()]
    }
}

const POOL: [f32; 7] = [-2.0, -1.0, -0.0, 0.0, 1.0, 2.0, f32::NAN];
const POOL_TIES: [f32; 4] = [-0.0, 0.0, 1.0, 2.0];

fn bits(t: &Tensor<f32>) -> (Vec<usize>, Vec<u32>) {
    (
        t.shape().to_vec(),
        dense_vec(t).iter().map(|v| v.to_bits()).collect(),
    )
}

fn out_shape(shape: &[usize], dim: Option<usize>) -> Vec<usize> {
    match dim {
        None => vec![1],
        Some(a) => shape
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != a)
            .map(|(_, &d)| d)
            .collect(),
    }
}

fn forward(x: &Tensor<f32>, dim: Option<usize>, is_max: bool) -> Tensor<f32> {
    let os = out_shape(x.shape(), dim);
    if is_max {
        eval::max(x, dim, &os)
    } else {
        eval::min(x, dim, &os)
    }
}

fn check(x: &Tensor<f32>, dim: Option<usize>, out: &Tensor<f32>, g: &Tensor<f32>) {
    assert_eq!(
        bits(&extremum_first_match_vjp(x, dim, out, g)),
        bits(&reference_first_match_vjp(x, dim, out, g)),
        "first_match shape={:?} dim={dim:?}",
        x.shape()
    );
    assert_eq!(
        bits(&extremum_even_split_vjp(x, dim, out, g)),
        bits(&reference_even_split_vjp(x, dim, out, g)),
        "even_split shape={:?} dim={dim:?}",
        x.shape()
    );
}

fn run_case(rng: &mut Lcg, shape: &[usize], dim: Option<usize>, pool: &[f32]) {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.pick(pool)).collect();
    let x = Tensor::new(data, shape).unwrap();
    let oshape = out_shape(shape, dim);
    let on: usize = oshape.iter().product();
    let gdata: Vec<f32> = (0..on).map(|_| rng.pick(&POOL)).collect();
    let g = Tensor::new(gdata, &oshape).unwrap();
    for is_max in [true, false] {
        let out = forward(&x, dim, is_max);
        check(&x, dim, &out, &g);
    }
    // どの要素とも一致しない out_value（k == 0 の lane）。
    let odata: Vec<f32> = (0..on)
        .map(|i| if i % 2 == 0 { 7.5 } else { 1.0 })
        .collect();
    let out = Tensor::new(odata, &oshape).unwrap();
    check(&x, dim, &out, &g);
}

fn sweep(shapes: &[&[usize]], dims: &dyn Fn(usize) -> Vec<Option<usize>>, pool: &[f32]) {
    let mut rng = Lcg(0x4966);
    for shape in shapes {
        for dim in dims(shape.len()) {
            for _ in 0..8 {
                run_case(&mut rng, shape, dim, pool);
            }
        }
    }
}

const SHAPES: [&[usize]; 10] = [
    &[5],
    &[1],
    &[3, 4],
    &[1, 6],
    &[4, 1],
    &[2, 3, 5],
    &[3, 1, 4],
    &[2, 3, 4, 2],
    &[1, 1, 3],
    &[2, 6, 1],
];

#[test]
fn bitwise_dim_none_with_ties_and_nan() {
    sweep(&SHAPES, &|_| vec![None], &POOL);
    sweep(&SHAPES, &|_| vec![None], &POOL_TIES);
}

#[test]
fn bitwise_dim_innermost_with_ties_and_nan() {
    sweep(&SHAPES, &|r| vec![Some(r - 1)], &POOL);
    sweep(&SHAPES, &|r| vec![Some(r - 1)], &POOL_TIES);
}

#[test]
fn bitwise_dim_middle_rank3_and_rank4() {
    let shapes: [&[usize]; 3] = [&[2, 3, 5], &[3, 1, 4], &[2, 3, 4, 2]];
    sweep(&shapes, &|r| (1..r - 1).map(Some).collect(), &POOL);
    sweep(&shapes, &|r| (1..r - 1).map(Some).collect(), &POOL_TIES);
}

#[test]
fn bitwise_dim_leading() {
    sweep(&SHAPES, &|_| vec![Some(0)], &POOL);
    sweep(&SHAPES, &|_| vec![Some(0)], &POOL_TIES);
}

#[test]
fn bitwise_empty_axes() {
    for (shape, dim) in [
        (&[2usize, 0][..], 1usize),
        (&[0, 3][..], 0),
        (&[2, 0, 3][..], 1),
    ] {
        let x = Tensor::new(Vec::<f32>::new(), shape).unwrap();
        let oshape = out_shape(shape, Some(dim));
        let on: usize = oshape.iter().product();
        let g = Tensor::new(vec![1.0f32; on], &oshape).unwrap();
        let out = Tensor::new(vec![0.0f32; on], &oshape).unwrap();
        check(&x, Some(dim), &out, &g);
    }
}

#[test]
fn bitwise_non_contiguous_input_and_broadcast_g() {
    let mut rng = Lcg(77);
    let data: Vec<f32> = (0..24).map(|_| rng.pick(&POOL_TIES)).collect();
    let base = Tensor::new(data, &[4, 6]).unwrap();
    let x = base.transpose(0, 1).unwrap();
    for dim in [None, Some(0), Some(1)] {
        let oshape = out_shape(x.shape(), dim);
        let on: usize = oshape.iter().product();
        let gdata: Vec<f32> = (0..on).map(|_| rng.pick(&POOL)).collect();
        let g = Tensor::new(gdata, &oshape).unwrap();
        for is_max in [true, false] {
            let out = forward(&x, dim, is_max);
            check(&x, dim, &out, &g);
        }
    }
    // stride 0 の broadcast g。
    let x = Tensor::new((0..12).map(|_| rng.pick(&POOL_TIES)).collect(), &[3, 4]).unwrap();
    let g = Tensor::new(vec![-0.0f32], &[1])
        .unwrap()
        .broadcast_to(&[3])
        .unwrap();
    for is_max in [true, false] {
        let out = forward(&x, Some(1), is_max);
        check(&x, Some(1), &out, &g);
    }
}
