//! 残差加算 `out = a + b`（`shaders/replay_residual_add.metal`）の起動計画と、カーネルの逐語ホストモデル。
//!
//! - 役割: `replay_residual_add.rs`（macOS 限定）が、確保・encode より前に `plan_residual_add` を呼ぶ。
//!   検査の順序とエラー型は CPU 実装（`backend-cpu::residual_add_device_core`）に揃え、Metal 固有の u32 上限は最後に判定する。
//!   `objc2` に触れないので cfg なしで、Linux CI で単体テストが回る。
//! - 境界検査（REQ-8）: 区間は `checked_*` で算出し、書き込み前に済ませる。モデルはカーネルと同じ添字・同じ終端検査で、
//!   範囲外なら書かずに status を立てる。
//! - 数値: eager の勾配合流（ホストの f32 加算）と bit 一致させるため、binary64 へ広げて足し 1 回だけ f32 へ丸める。

use fandhe_ai_tensor_core::DeviceMatrixLayout;
use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

use crate::conv_forward_model::ViewSpec;
use crate::soft_f64::{add_f64_bits, narrow_f64_bits, widen_f32_bits};

/// 1 次元ディスパッチの総スレッド数と、カーネルへ渡す起動引数（すべて u32）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidualAddLaunch {
    pub total: u32,
    pub m: u32,
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub a_tr: u32,
    pub b_tr: u32,
    pub a_end: u32,
    pub b_end: u32,
    pub out_end: u32,
}

fn logical_of(v: &ViewSpec<'_>, layout: DeviceMatrixLayout) -> Result<[usize; 2], BackendError> {
    let s = v.shape;
    if s.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: s.len(),
        }));
    }
    match layout {
        DeviceMatrixLayout::RowMajor => Ok([s[0], s[1]]),
        DeviceMatrixLayout::Transposed => Ok([s[1], s[0]]),
        _ => Err(BackendError::Unsupported(format!(
            "residual_add_device_tracked: unsupported layout {layout:?}"
        ))),
    }
}

fn to_u32(what: &str, v: usize) -> Result<u32, BackendError> {
    u32::try_from(v).map_err(|_| {
        BackendError::Unsupported(format!("replay_residual_add: {what} が u32 に収まらない"))
    })
}

/// 論理形 `[m, n]` と起動引数を返す。総要素数 0 は起動引数なし（`None`。確保だけして encode しない）。
pub fn plan_residual_add(
    a: (ViewSpec<'_>, DeviceMatrixLayout),
    b: (ViewSpec<'_>, DeviceMatrixLayout),
) -> Result<([usize; 2], Option<ResidualAddLaunch>), BackendError> {
    let a_logical = logical_of(&a.0, a.1)?;
    let b_logical = logical_of(&b.0, b.1)?;
    if a_logical != b_logical {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: a_logical.to_vec(),
            rhs: b_logical.to_vec(),
        }));
    }
    let [m, n] = a_logical;
    let total = m.checked_mul(n).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    for (v, what) in [(&a.0, "a"), (&b.0, "b")] {
        let end = v
            .offset
            .checked_add(total)
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        if end > v.buf_len {
            return Err(BackendError::InvalidArgument(format!(
                "residual_add_device_tracked: {what} range [{}, {end}) exceeds buffer length {}",
                v.offset, v.buf_len
            )));
        }
    }
    if total == 0 {
        return Ok((a_logical, None));
    }
    let tr = |l: DeviceMatrixLayout| u32::from(l == DeviceMatrixLayout::Transposed);
    let launch = ResidualAddLaunch {
        total: to_u32("total", total)?,
        m: to_u32("m", m)?,
        n: to_u32("n", n)?,
        a_off: to_u32("a offset", a.0.offset)?,
        b_off: to_u32("b offset", b.0.offset)?,
        a_tr: tr(a.1),
        b_tr: tr(b.1),
        a_end: to_u32("a length", a.0.buf_len)?,
        b_end: to_u32("b length", b.0.buf_len)?,
        out_end: to_u32("out length", total)?,
    };
    Ok((a_logical, Some(launch)))
}

/// `replay_residual_add_f32` のモデル。戻り値は status（0 なら範囲違反なし）。
pub fn residual_add_model(l: &ResidualAddLaunch, a: &[u32], b: &[u32], out: &mut [u32]) -> u32 {
    let mut status = 0;
    let (m, n) = (u64::from(l.m), u64::from(l.n));
    for gid in 0..u64::from(l.total) {
        if n == 0 {
            status = 1;
            continue;
        }
        let (i, j) = (gid / n, gid % n);
        let idx = |off: u32, tr: u32| u64::from(off) + if tr != 0 { j * m + i } else { gid };
        let (ai, bi) = (idx(l.a_off, l.a_tr), idx(l.b_off, l.b_tr));
        if gid >= u64::from(l.out_end) || ai >= u64::from(l.a_end) || bi >= u64::from(l.b_end) {
            status = 1;
            continue;
        }
        let (Some(&av), Some(&bv), Some(slot)) = (
            a.get(ai as usize),
            b.get(bi as usize),
            out.get_mut(gid as usize),
        ) else {
            status = 1;
            continue;
        };
        *slot = narrow_f64_bits(add_f64_bits(widen_f32_bits(av), widen_f32_bits(bv)));
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    const RM: DeviceMatrixLayout = DeviceMatrixLayout::RowMajor;
    const TR: DeviceMatrixLayout = DeviceMatrixLayout::Transposed;

    fn v<'a>(shape: &'a [usize], offset: usize, buf_len: usize) -> ViewSpec<'a> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    fn same(actual: u32, expected: f32) -> bool {
        let (a, e) = (f32::from_bits(actual), expected);
        if e.is_nan() {
            a.is_nan()
        } else {
            actual == e.to_bits()
        }
    }

    fn specials() -> Vec<u32> {
        let mut v = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x007F_FFFF),
            -f32::from_bits(1),
            -f32::MIN_POSITIVE,
            0.1,
            1e-38,
            3.0e-45,
        ]
        .into_iter()
        .map(f32::to_bits)
        .collect::<Vec<_>>();
        let mut s = 0x1234_5678u32;
        for _ in 0..4000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            v.push(s);
        }
        v
    }

    #[test]
    fn model_matches_host_f32_add_bitwise() {
        let vals = specials();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for &x in &vals {
            for &y in vals.iter().take(40).chain(vals.iter().rev().take(40)) {
                a.push(x);
                b.push(y);
            }
        }
        let total = a.len();
        let l = ResidualAddLaunch {
            total: total as u32,
            m: 1,
            n: total as u32,
            a_off: 0,
            b_off: 0,
            a_tr: 0,
            b_tr: 0,
            a_end: total as u32,
            b_end: total as u32,
            out_end: total as u32,
        };
        let mut out = vec![0u32; total];
        assert_eq!(residual_add_model(&l, &a, &b, &mut out), 0);
        for k in 0..total {
            let e = f32::from_bits(a[k]) + f32::from_bits(b[k]);
            assert!(same(out[k], e), "k={k} a={:#x} b={:#x}", a[k], b[k]);
        }
    }

    #[test]
    fn transposed_indexing_and_offsets() {
        let (m, n) = (3usize, 5usize);
        let a: Vec<u32> = (0..(2 + m * n) as u32)
            .map(|x| (x as f32).to_bits())
            .collect();
        let b: Vec<u32> = (0..(m * n) as u32)
            .map(|x| ((x * 10) as f32).to_bits())
            .collect();
        // a: 格納 [n, m] を転置、offset 2。b: 行優先。
        let (sa, sb) = ([n, m], [m, n]);
        let (shape, launch) =
            plan_residual_add((v(&sa, 2, a.len()), TR), (v(&sb, 0, b.len()), RM)).unwrap();
        assert_eq!(shape, [m, n]);
        let l = launch.unwrap();
        let mut out = vec![0u32; m * n];
        assert_eq!(residual_add_model(&l, &a, &b, &mut out), 0);
        for i in 0..m {
            for j in 0..n {
                let e = f32::from_bits(a[2 + j * m + i]) + f32::from_bits(b[i * n + j]);
                assert_eq!(f32::from_bits(out[i * n + j]), e);
            }
        }
    }

    #[test]
    fn plan_errors_match_cpu_order() {
        let s3 = [2usize, 2, 2];
        let s22 = [2usize, 2];
        let s23 = [2usize, 3];
        assert!(matches!(
            plan_residual_add((v(&s3, 0, 8), RM), (v(&s22, 0, 4), RM)),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: 3
            }))
        ));
        match plan_residual_add((v(&s22, 0, 4), RM), (v(&s23, 0, 6), RM)) {
            Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch { lhs, rhs })) => {
                assert_eq!((lhs, rhs), (vec![2, 2], vec![2, 3]));
            }
            other => panic!("{other:?}"),
        }
        // 転置すると論理形が揃う。
        assert!(plan_residual_add((v(&s23, 0, 6), TR), (v(&[3, 2], 0, 6), RM)).is_ok());
        assert!(matches!(
            plan_residual_add((v(&s22, 1, 4), RM), (v(&s22, 0, 4), RM)),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan_residual_add((v(&s22, usize::MAX, 4), RM), (v(&s22, 0, 4), RM)),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        let big = [1usize << 20, 1 << 13];
        assert!(matches!(
            plan_residual_add((v(&big, 0, 1 << 33), RM), (v(&big, 0, 1 << 33), RM)),
            Err(BackendError::Unsupported(_))
        ));
        let empty = [0usize, 4];
        let (shape, l) = plan_residual_add((v(&empty, 0, 0), RM), (v(&empty, 0, 0), RM)).unwrap();
        assert_eq!(shape, [0, 4]);
        assert!(l.is_none());
    }

    #[test]
    fn model_rejects_out_of_range_without_writing() {
        let l = ResidualAddLaunch {
            total: 4,
            m: 2,
            n: 2,
            a_off: 0,
            b_off: 0,
            a_tr: 0,
            b_tr: 0,
            a_end: 3,
            b_end: 4,
            out_end: 4,
        };
        let a = [1.0f32.to_bits(); 3];
        let b = [2.0f32.to_bits(); 4];
        let mut out = [0u32; 4];
        assert_eq!(residual_add_model(&l, &a, &b, &mut out), 1);
        assert_eq!(out[3], 0);
        assert_eq!(f32::from_bits(out[0]), 3.0);
    }
}
