//! 融合順伝播の 1 パス本体（直列）。im2col 行列と conv 出力を作らず、GEMM タイルの完成直後に
//! bias → relu → マスク加算 → 時間軸 max・first-match を当てる。
//!
//! - bit 一致の根拠: 各出力は「+0.0 から始まる K 昇順の `f32::mul_add` 連鎖」で、KC 分割は連鎖の途中で
//!   C タイルを退避・再ロードするだけで内容を変えない。オペランドの役割は eager と同じ（A = w、B = 窓）にして
//!   NaN の伝播まで一致させる。padding の位置は `+0.0` を連鎖に残す。
//! - max は t 昇順に `f32::max` で畳み、first-match は走査中にオンラインで保持する（eager の
//!   「最終 max に `==` で一致する最初の t」と同じ結果）。
//! - 配車（スレッド分割）は呼び出し側が持つ。ここは n 1 本ぶんの決定的な計算だけを担う。

use crate::gemm_blis::microkernel::Microkernel;
use fandhe_ai_tensor_core::{BackendError, ShapeError};

/// 本番の K 分割幅（`gemm_blis` の KC と同値）。値を変えても結果の bit は変わらない。
pub(super) const KC: usize = 256;

/// 検証済みの形。
#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub o: usize,
    pub k: usize,
    pub t_out: usize,
    pub ck: usize,
}

/// 1 パスの入力一式（すべて連続・読み取り専用）。
pub(super) struct Problem<'a> {
    pub dims: Dims,
    pub xs: &'a [f32],
    pub wpack: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub mask: &'a [f32],
    /// マスクの中央軸（1 か o）。
    pub mask_o: usize,
    pub padding: usize,
    pub kc: usize,
}

/// 使うマイクロカーネルの指定（テスト・計測用の強制指定を含む）。
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnePassKernel {
    /// ホストに合わせて選ぶ（x86_64: AVX-512 → AVX2 → スカラー、aarch64: NEON）。
    Auto,
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(target_arch = "x86_64", avx512_stable))]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    Sme,
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

/// w を MR 行ごとの p-major パネルへ並べる。o タイルの先頭は `ot * MR * ck`、
/// K 位置 `kc0` のパネルはそこから `kc0 * MR`。`i >= mr_eff` は 0 埋め。
pub(super) fn pack_w<K: Microkernel>(
    ws: &[f32],
    o: usize,
    ck: usize,
) -> Result<Vec<f32>, BackendError> {
    let tiles = o.div_ceil(K::MR);
    let len = tiles
        .checked_mul(K::MR)
        .and_then(|v| v.checked_mul(ck))
        .ok_or_else(overflow)?;
    let mut dst = vec![0f32; len];
    for ot in 0..tiles {
        let base = ot * K::MR * ck;
        let mr_eff = K::MR.min(o - ot * K::MR);
        for i in 0..mr_eff {
            let row = &ws[(ot * K::MR + i) * ck..(ot * K::MR + i + 1) * ck];
            for (p, &v) in row.iter().enumerate() {
                dst[base + p * K::MR + i] = v;
            }
        }
    }
    Ok(dst)
}

/// 窓（im2col の列）を `dst[p * NR + j]` へその場で並べる。範囲外（padding）と `j >= nr_eff` は 0。
fn pack_window<K: Microkernel>(
    dst: &mut [f32],
    xn: &[f32],
    d: &Dims,
    padding: usize,
    (t0, nr_eff): (usize, usize),
    (kc0, kc_len): (usize, usize),
) {
    for p in 0..kc_len {
        let q = kc0 + p;
        let (ci, kw) = (q / d.k, q % d.k);
        let row = &xn[ci * d.t..(ci + 1) * d.t];
        let out = &mut dst[p * K::NR..(p + 1) * K::NR];
        for (j, slot) in out.iter_mut().enumerate() {
            *slot = if j < nr_eff {
                (t0 + j + kw)
                    .checked_sub(padding)
                    .and_then(|s| row.get(s))
                    .copied()
                    .unwrap_or(0.0)
            } else {
                0.0
            };
        }
    }
}

/// lane ごとの max・first-match の状態。`idx < 0` は未確定。
pub(super) struct Lane {
    pub m: f32,
    pub idx: i32,
    pub y: f32,
}

impl Lane {
    pub(super) const INIT: Self = Self {
        m: f32::NEG_INFINITY,
        idx: -1,
        y: 0.0,
    };

    /// t 昇順に z を受ける。`f32::max` の引数順は eager の畳み込みと同じ。
    #[inline]
    pub(super) fn push(&mut self, t: usize, y: f32, z: f32) {
        let new_m = f32::max(self.m, z);
        if z == new_m && (self.idx < 0 || new_m > self.m) {
            self.idx = t as i32;
            self.y = y;
        }
        self.m = new_m;
    }

    /// relu のゲート（y > 0）が開いた first-match だけを位置として返す。
    pub(super) fn arg(&self) -> i32 {
        if self.idx >= 0 && self.y > 0.0 {
            self.idx
        } else {
            -1
        }
    }
}

/// 1 タスクぶんの作業領域。
pub(super) struct Scratch {
    cbuf: Vec<f32>,
    bp: Vec<f32>,
    lanes: Vec<Lane>,
}

impl Scratch {
    pub(super) fn new<K: Microkernel>(p: &Problem<'_>) -> Self {
        let d = &p.dims;
        let kc = p.kc.min(d.ck).max(1);
        Self {
            cbuf: vec![0f32; d.o.div_ceil(K::MR) * K::MR * K::NR],
            bp: vec![0f32; kc * K::NR],
            lanes: (0..d.o).map(|_| Lane::INIT).collect(),
        }
    }
}

/// n 1 本ぶんを計算して `pooled_n`・`arg_n`（長さ o）へ書く。
pub(super) fn run_n<K: Microkernel>(
    kernel: K,
    p: &Problem<'_>,
    ni: usize,
    s: &mut Scratch,
    pooled_n: &mut [f32],
    arg_n: &mut [i32],
) -> Result<(), BackendError> {
    let d = &p.dims;
    let xn = &p.xs[ni * d.c * d.t..(ni + 1) * d.c * d.t];
    let tiles = d.o.div_ceil(K::MR);
    for l in s.lanes.iter_mut() {
        *l = Lane::INIT;
    }
    for t0 in (0..d.t_out).step_by(K::NR) {
        let nr_eff = K::NR.min(d.t_out - t0);
        s.cbuf.fill(0.0);
        for kc0 in (0..d.ck).step_by(p.kc) {
            let kc_len = p.kc.min(d.ck - kc0);
            let bp = &mut s.bp[..kc_len * K::NR];
            pack_window::<K>(bp, xn, d, p.padding, (t0, nr_eff), (kc0, kc_len));
            for ot in 0..tiles {
                let a0 = ot * K::MR * d.ck + kc0 * K::MR;
                let ap = &p.wpack[a0..a0 + K::MR * kc_len];
                let c = &mut s.cbuf[ot * K::MR * K::NR..(ot + 1) * K::MR * K::NR];
                kernel.run_with_ldc(ap, bp, c, K::NR, kc_len).map_err(|e| {
                    BackendError::KernelLaunchFailed(format!("conv_pool one-pass: {e}"))
                })?;
            }
        }
        for oi in 0..d.o {
            let (ot, i) = (oi / K::MR, oi % K::MR);
            let crow = &s.cbuf[(ot * K::MR + i) * K::NR..][..nr_eff];
            let mrow = &p.mask
                [(ni * p.mask_o + if p.mask_o == 1 { 0 } else { oi }) * d.t_out + t0..][..nr_eff];
            let lane = &mut s.lanes[oi];
            for (j, (&cv, &mv)) in crow.iter().zip(mrow).enumerate() {
                let y = match p.bias {
                    Some(b) => cv + b[oi],
                    None => cv,
                };
                lane.push(t0 + j, y, y.max(0.0) + mv);
            }
        }
    }
    for (oi, l) in s.lanes.iter().enumerate() {
        pooled_n[oi] = l.m;
        arg_n[oi] = l.arg();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Lane;

    fn reference(ys: &[f32], zs: &[f32]) -> (f32, i32) {
        let m = zs.iter().fold(f32::NEG_INFINITY, |a, &z| f32::max(a, z));
        let arg = match zs.iter().position(|&z| z == m) {
            Some(i) if ys[i] > 0.0 => i as i32,
            _ => -1,
        };
        (m, arg)
    }

    fn check(ys: &[f32], zs: &[f32]) {
        let mut l = Lane::INIT;
        for (t, (&y, &z)) in ys.iter().zip(zs).enumerate() {
            l.push(t, y, z);
        }
        let (m, a) = reference(ys, zs);
        // `f32::max` は ±0 の符号を規定しない（最適化の水準で結果が変わる）ため、
        // 0 は符号を区別せず、それ以外は bit 一致で比べる。
        if l.m == 0.0 && m == 0.0 {
            assert_eq!(l.arg(), a, "{ys:?} {zs:?}");
            return;
        }
        assert_eq!(l.m.to_bits(), m.to_bits(), "{zs:?}");
        assert_eq!(l.arg(), a, "{ys:?} {zs:?}");
    }

    #[test]
    fn online_first_match_matches_position_scan() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let cases: Vec<Vec<f32>> = vec![
            vec![0.0, -0.0],
            vec![-0.0, 0.0],
            vec![0.0, -0.0, 0.0],
            vec![1.0, 2.0, 2.0, 1.0, 2.0],
            vec![-inf, -inf],
            vec![nan, nan],
            vec![nan, 1.0, nan, 1.0],
            vec![nan, -inf, nan, -inf],
            vec![-1e9, -1e9, -1e9],
            vec![inf, 1.0, inf],
            vec![3.0, nan, 3.0],
        ];
        for zs in &cases {
            for ypat in 0..3 {
                let ys: Vec<f32> = zs
                    .iter()
                    .enumerate()
                    .map(|(i, _)| match ypat {
                        0 => 1.0,
                        1 => -1.0,
                        _ => {
                            if i % 2 == 0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    })
                    .collect();
                check(&ys, zs);
            }
        }
        let table = [
            -2.0,
            -0.0,
            0.0,
            1.0,
            1.0,
            3.0,
            f32::NEG_INFINITY,
            f32::NAN,
            7.0,
            7.0,
        ];
        let mut s = 0x9E3779B97F4A7C15u64;
        for _ in 0..2000 {
            let len = 1 + (s % 12) as usize;
            let (mut zs, mut ys) = (Vec::new(), Vec::new());
            for _ in 0..len {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                zs.push(table[(s >> 33) as usize % table.len()]);
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ys.push(table[(s >> 33) as usize % table.len()]);
            }
            check(&ys, &zs);
        }
    }
}
