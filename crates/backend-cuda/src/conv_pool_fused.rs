//! conv1d → relu → マスク加算 → 時間軸 max の融合 Op の CUDA 順伝播（`docs/autodiff-conv-pool-fused-op-design.md`）。
//!
//! eager と同じ `BackendOps` メソッドを同じ順で呼ぶ合成で、新しいカーネルは持たない。
//! 値は eager と同じ呼び出し列から出るため、`to_bits` 一致する契約（等級 1）。
//! 逆伝播は実装せず、呼び出し元の参照核に任せる。
//!
//! 検証はデバイス呼び出しより前に済ませる。形の崩れは `ShapeMismatch`、契約外は `Unsupported`
//! で返し（呼び出し元が eager へ戻る）、driver エラーと poison はそのまま伝播する。

use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Conv2dParams, ShapeError, Tensor};

/// 順伝播の能力を有効にするか（ロールバック用。false なら常に `Unsupported`）。
const FORWARD_ENABLED: bool = true;

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    shape_err(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

struct Dims {
    n: usize,
    c: usize,
    o: usize,
    k: usize,
    t_out: usize,
    ck: usize,
}

/// 形・要素数・バイト数の検証（デバイスに触れない）。
fn validate(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<Dims, BackendError> {
    let (xs, ws) = (x.shape(), w.shape());
    if xs.len() != 3 || ws.len() != 3 || xs[1] != ws[1] {
        return Err(mismatch(xs, ws));
    }
    let (n, c, t) = (xs[0], xs[1], xs[2]);
    let (o, k) = (ws[0], ws[2]);
    if n < 2 {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward: N < 2 is outside the contract".into(),
        ));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    if b.is_some_and(|b| b.shape() != [o]) {
        return Err(mismatch(b.map_or(&[], |b| b.shape()), &[o]));
    }
    let ms = mask.shape();
    if ms.len() != 3 || ms[0] != n || ms[2] != t_out || (ms[1] != 1 && ms[1] != o) {
        return Err(mismatch(ms, &[n, o, t_out]));
    }
    let ck = c
        .checked_mul(k)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    if c == 0 || t == 0 || o == 0 || k == 0 {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward: empty axis is outside the contract".into(),
        ));
    }
    // broadcast の実体化で capacity overflow の panic を起こさないよう、確保前にバイト数を見る。
    crate::ops::checked_bytes_for::<f32>(&[n, o, t_out]).map_err(shape_err)?;
    crate::ops::checked_bytes_for::<f32>(&[n, ck, t_out]).map_err(shape_err)?;
    Ok(Dims {
        n,
        c,
        o,
        k,
        t_out,
        ck,
    })
}

/// 順伝播。`ops` の eager と同じメソッド列（im2col → gemm_batched → add → relu → add → max）で
/// pooled を作り、`arg` と `dense_bwd` はホストで求める。
pub(crate) fn forward(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<ConvPoolForward, BackendError> {
    if !FORWARD_ENABLED {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward: disabled for CUDA".into(),
        ));
    }
    let Dims {
        n,
        c,
        o,
        k,
        t_out,
        ck,
    } = validate(x, w, b, mask, padding)?;
    let t = x.shape()[2];
    let params = Conv2dParams::new([1, k], [1, 1], [0, padding], [1, 1], 1)?;
    let x4 = match x.reshape_view(&[n, c, 1, t]) {
        Ok(v) => v,
        Err(_) => x.contiguous().reshape(&[n, c, 1, t]).map_err(shape_err)?,
    };
    let col = ops.im2col(&x4, &params)?;
    let w_mat = w.contiguous().reshape(&[1, o, ck]).map_err(shape_err)?;
    let mut y4 = ops
        .gemm_batched(&w_mat, &col)?
        .reshape(&[n, o, 1, t_out])
        .map_err(shape_err)?;
    if let Some(b) = b {
        let b4 = b.contiguous().reshape(&[1, o, 1, 1]).map_err(shape_err)?;
        y4 = ops.add(&y4, &b4)?;
    }
    let y = y4.reshape(&[n, o, t_out]).map_err(shape_err)?;
    let r = ops.relu(&y)?;
    let z = ops.add(&r, mask)?;
    let pooled = ops.max(&z, Some(2))?;
    if pooled.shape() != [n, o] || z.shape() != [n, o, t_out] {
        return Err(mismatch(pooled.shape(), &[n, o]));
    }

    // first-match の位置。relu のゲートが閉じた lane（y <= 0 か NaN）と一致なし（NaN）は -1。
    let (ys, zs, ps) = (y.contiguous(), z.contiguous(), pooled.contiguous());
    let (Some(ys), Some(zs), Some(ps)) = (ys.as_slice(), zs.as_slice(), ps.as_slice()) else {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward: non-host result".into(),
        ));
    };
    let mut arg = vec![-1i32; n * o];
    for (lane, slot) in arg.iter_mut().enumerate() {
        let row = lane * t_out..(lane + 1) * t_out;
        if let Some(i) = zs[row.clone()].iter().position(|&v| v == ps[lane])
            && ys[row][i] > 0.0
        {
            *slot = i as i32;
        }
    }
    let dense_bwd = ps.iter().any(|v| !v.is_finite());
    let arg = Tensor::new(arg, &[n, o]).map_err(shape_err)?;
    Ok(ConvPoolForward {
        pooled,
        arg,
        dense_bwd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaBackendOps;
    use fandhe_ai_backend_cpu::CpuBackendOps;
    use fandhe_ai_backend_cpu::conv_pool_fused::forward_composed;

    const PAD: f32 = -1e9;

    fn grid(len: usize, seed: usize, tb: &[f32]) -> Vec<f32> {
        (0..len)
            .map(|i| tb[(i * 7 + i / 3 + seed * 5) % tb.len()])
            .collect()
    }

    const TB: &[f32] = &[0.0, 0.5, -0.5, 1.0, 2.0, -1.0, -0.0, 1.5, 0.25];
    const TB0: &[f32] = &[0.0, 0.0, 0.0, 0.5, -0.5, 0.0, -0.0, 1.0];

    #[allow(clippy::too_many_arguments)]
    fn inputs(
        n: usize,
        c: usize,
        o: usize,
        t: usize,
        k: usize,
        pad: usize,
        full_mask: bool,
        tb: &[f32],
    ) -> (Tensor<f32>, Tensor<f32>, Tensor<f32>, Tensor<f32>) {
        let t_out = t + 2 * pad + 1 - k;
        let x = Tensor::new(grid(n * c * t, 1, tb), &[n, c, t]).unwrap();
        let w = Tensor::new(grid(o * c * k, 2, tb), &[o, c, k]).unwrap();
        let b = Tensor::new(grid(o, 3, tb), &[o]).unwrap();
        let rows = if full_mask { n * o } else { n };
        let mv: Vec<f32> = (0..rows * t_out)
            .map(|i| if (i % t_out) * 2 > t_out { PAD } else { 0.0 })
            .collect();
        let mshape = if full_mask {
            [n, o, t_out]
        } else {
            [n, 1, t_out]
        };
        (x, w, b, Tensor::new(mv, &mshape).unwrap())
    }

    fn bits(t: &Tensor<f32>) -> Vec<u32> {
        t.contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    fn composition_matches_cpu_composed_bitwise() {
        let cpu = CpuBackendOps::new();
        for tb in [TB, TB0] {
            for &(n, c, o, t, k, pad) in
                &[(2, 3, 4, 9, 3, 0), (3, 2, 5, 7, 5, 2), (2, 1, 1, 1, 1, 0)]
            {
                for full_mask in [false, true] {
                    for use_bias in [false, true] {
                        let (x, w, b, m) = inputs(n, c, o, t, k, pad, full_mask, tb);
                        let b = use_bias.then_some(&b);
                        let a = forward(&cpu, &x, &w, b, &m, pad).unwrap();
                        let e = forward_composed(&cpu, &x, &w, b, &m, pad).unwrap();
                        assert_eq!(bits(&a.pooled), bits(&e.pooled));
                        assert_eq!(a.arg.host_slice(), e.arg.host_slice());
                        assert_eq!(a.dense_bwd, e.dense_bwd);
                    }
                }
            }
        }
    }

    #[test]
    fn strided_x_and_nonfinite_match_cpu_composed() {
        let cpu = CpuBackendOps::new();
        let (x, w, b, m) = inputs(2, 3, 4, 9, 3, 1, false, TB);
        let xs = Tensor::new(x.contiguous().as_slice().unwrap().to_vec(), &[2, 9, 3])
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        let a = forward(&cpu, &xs, &w, Some(&b), &m, 1).unwrap();
        let e = forward_composed(&cpu, &xs, &w, Some(&b), &m, 1).unwrap();
        assert_eq!(bits(&a.pooled), bits(&e.pooled));
        assert_eq!(a.arg.host_slice(), e.arg.host_slice());

        let mut v = x.contiguous().as_slice().unwrap().to_vec();
        v[0] = f32::NAN;
        let xn = Tensor::new(v, &[2, 3, 9]).unwrap();
        let a = forward(&cpu, &xn, &w, Some(&b), &m, 1).unwrap();
        let e = forward_composed(&cpu, &xn, &w, Some(&b), &m, 1).unwrap();
        assert_eq!(a.dense_bwd, e.dense_bwd);
        assert_eq!(a.arg.host_slice(), e.arg.host_slice());
    }

    fn kind(r: Result<ConvPoolForward, BackendError>) -> &'static str {
        match r {
            Ok(_) => "ok",
            Err(BackendError::ShapeMismatch(_)) => "shape",
            Err(BackendError::Unsupported(_)) => "unsupported",
            Err(_) => "other",
        }
    }

    #[test]
    fn invalid_inputs_are_rejected_with_expected_kind_before_device() {
        let cpu = CpuBackendOps::new();
        // ordinal は実在しなくてよい。デバイスに触れれば "other" になる。
        let cuda = CudaBackendOps::new(40_000);
        let (x, w, b, m) = inputs(2, 3, 4, 9, 3, 0, false, TB);
        let t = |s: &[usize]| Tensor::new(vec![0.0; s.iter().product()], s).unwrap();
        let x1 = t(&[1, 3, 9]);
        let m1 = t(&[1, 1, 7]);
        let cases: Vec<(&str, Result<ConvPoolForward, BackendError>, &str)> = vec![
            (
                "rank",
                forward(&cuda, &t(&[2, 3]), &w, None, &m, 0),
                "shape",
            ),
            (
                "channel",
                forward(&cuda, &t(&[2, 4, 9]), &w, None, &m, 0),
                "shape",
            ),
            ("n<2", forward(&cuda, &x1, &w, None, &m1, 0), "unsupported"),
            (
                "t_out<1",
                forward(&cuda, &t(&[2, 3, 2]), &w, None, &m, 0),
                "shape",
            ),
            (
                "huge pad",
                forward(&cuda, &x, &w, None, &m, usize::MAX),
                "shape",
            ),
            (
                "bias",
                forward(&cuda, &x, &w, Some(&t(&[3])), &m, 0),
                "shape",
            ),
            (
                "mask",
                forward(&cuda, &x, &w, None, &t(&[2, 2, 7]), 0),
                "shape",
            ),
            (
                "empty",
                forward(&cuda, &t(&[2, 0, 9]), &t(&[4, 0, 3]), None, &m, 0),
                "unsupported",
            ),
        ];
        for (name, r, want) in cases {
            assert_eq!(kind(r), want, "{name}");
        }
        for (name, r) in [
            ("cpu rank", forward(&cpu, &t(&[2, 3]), &w, None, &m, 0)),
            ("cpu bias", forward(&cpu, &x, &w, Some(&t(&[3])), &m, 0)),
        ] {
            assert_eq!(kind(r), "shape", "{name}");
        }
        let _ = b;
    }
}
