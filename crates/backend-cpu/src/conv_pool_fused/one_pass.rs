//! 融合順伝播の 1 パス本体（直列）。im2col 行列と conv 出力を作らず、GEMM タイルの完成直後に
//! bias → relu → マスク加算 → 時間軸 max・first-match を当てる。
//!
//! - bit 一致の根拠: 各出力は「+0.0 から始まる K 昇順の `f32::mul_add` 連鎖」で、KC 分割は連鎖の途中で
//!   C タイルを退避・再ロードするだけで内容を変えない。オペランドの役割は eager と同じ（A = w、B = 窓）にして
//!   NaN の伝播まで一致させる。padding の位置は `+0.0` を連鎖に残す。
//! - max は t 昇順に `f32::max` で畳み、first-match は走査中にオンラインで保持する（eager の
//!   「最終 max に `==` で一致する最初の t」と同じ結果）。
//! - 後ろ側の詰め物（pad）の省略: mask の行が「`+0.0` の連続の後に `-1e9` だけが続く」形で、有効位置が
//!   1 つ以上あり、上界 `|c| ≤ |b| + Σ|w|·max|x|`（1.01 倍）が 5e8 未満のときだけ、後ろの t タイルを
//!   計算しない。そのとき pad の z は −5e8 以下で、有効位置で `m ≥ 0` になった lane は変化せず、
//!   省いても状態は bit まで同じ。成り立たなければ全位置を計算する（`pad_skip_end`）。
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
    /// o ごとの `(Σ|w_o|, |b_o|)`（f64。bias なしは 0）。w・b に非有限がある・`ck` が大きいときは `None`（省略しない）。
    pub pad_skip: Option<&'a [(f64, f64)]>,
}

/// 後ろ側 pad の省略を使うか（ロールバック用）。
pub(super) const PAD_SKIP_ENABLED: bool = true;
/// mask の pad 値（`conv_pool_ref` と同値）。
const PAD_FILL: f32 = -1.0e9;
/// 省略してよい `|y|` の上界（pad の z を確実に負へ保つ）。
const PAD_SKIP_BOUND: f64 = 5.0e8;
/// 丸め誤差（`(1+u)(1+γ_ck) < 1.005`、`ck <= PAD_SKIP_MAX_CK`）を覆う余裕。
const PAD_SKIP_MARGIN: f64 = 1.01;
pub(super) const PAD_SKIP_MAX_CK: usize = 65536;

/// o ごとの `(Σ|w_o|, |b_o|)` を作る。省略できない条件なら `None`。
pub(super) fn pad_skip_coeffs(
    ws: &[f32],
    bias: Option<&[f32]>,
    o: usize,
    ck: usize,
) -> Option<Vec<(f64, f64)>> {
    if !PAD_SKIP_ENABLED || ck > PAD_SKIP_MAX_CK || ck == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(o);
    for oi in 0..o {
        let row = ws.get(oi * ck..(oi + 1) * ck)?;
        let mut a = 0f64;
        for &v in row {
            if !v.is_finite() {
                return None;
            }
            a += f64::from(v.abs());
        }
        let mut bb = 0f64;
        if let Some(b) = bias {
            let bv = *b.get(oi)?;
            if !bv.is_finite() {
                return None;
            }
            bb = f64::from(bv.abs());
        }
        out.push((a, bb));
    }
    Some(out)
}

/// n 1 本ぶんで計算する t の上端（`1..=t_out`）。省略できなければ `t_out`。
pub(super) fn pad_skip_end(p: &Problem<'_>, ni: usize, xn: &[f32]) -> usize {
    let d = &p.dims;
    let Some(coef) = p.pad_skip else {
        return d.t_out;
    };
    if d.t_out == 0 || coef.len() != d.o {
        return d.t_out;
    }
    let mut t_end = 0usize;
    for r in 0..p.mask_o {
        let Some(row) = p.mask.get((ni * p.mask_o + r) * d.t_out..) else {
            return d.t_out;
        };
        let Some(row) = row.get(..d.t_out) else {
            return d.t_out;
        };
        let valid = row
            .iter()
            .take_while(|v| v.to_bits() == 0.0f32.to_bits())
            .count();
        if valid == 0
            || row[valid..]
                .iter()
                .any(|v| v.to_bits() != PAD_FILL.to_bits())
        {
            return d.t_out;
        }
        t_end = t_end.max(valid);
    }
    if t_end == 0 || t_end >= d.t_out {
        return d.t_out;
    }
    let mut x_max = 0f64;
    for &v in xn {
        if !v.is_finite() {
            return d.t_out;
        }
        x_max = x_max.max(f64::from(v.abs()));
    }
    // 「成立したら省く」の正形。NaN が混ざれば偽になり全位置を計算する。
    if coef
        .iter()
        .all(|&(a, b)| PAD_SKIP_MARGIN * (b + a * x_max) < PAD_SKIP_BOUND)
    {
        t_end
    } else {
        d.t_out
    }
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
        // 範囲内になる列は j in [j0, j1)（s = t0 + j + kw - padding が 0..t）。両端は 0。
        let base = t0 + kw;
        let j0 = padding.saturating_sub(base).min(nr_eff);
        let j1 = (d.t + padding).saturating_sub(base).min(nr_eff).max(j0);
        out.fill(0.0);
        if j0 < j1 {
            let s0 = base + j0 - padding;
            if let (Some(src), Some(dstw)) = (row.get(s0..s0 + (j1 - j0)), out.get_mut(j0..j1)) {
                dstw.copy_from_slice(src);
            }
        }
    }
}

/// 後段をまとめて計算する列数。
const EPI_CHUNK: usize = 32;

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

    /// 連続する `n` 個（`n <= EPI_CHUNK`）を `push` の t 昇順列と同じ結果で受ける。近道を通ったら `true`。
    /// - 全 z < m: 何も変わらない。
    /// - NaN なし・`cm = max z` が有限の非 0 で `cm > m`: 最初の `z == cm` で m・idx・y が決まり、以降は変わらない。
    /// - NaN なし・`cm <= m`・m が非 0 かつ有限下側・idx 確定: `z == m` の再突入は idx を動かさない。
    ///
    /// ±0 と NaN を含む場合・m が 0 か −∞ の場合は `f32::max` の結果が順序依存なので逐次 `push` へ落とす。
    /// `zs[n..]` は本関数が `-inf` にそろえる（8 本の累積をベクトル化させるため）。
    pub(super) fn push_chunk(
        &mut self,
        t0: usize,
        ys: &[f32; EPI_CHUNK],
        zs: &mut [f32; EPI_CHUNK],
        n: usize,
    ) -> bool {
        let n = n.min(EPI_CHUNK);
        let len8 = n.next_multiple_of(8).min(EPI_CHUNK);
        zs[n..len8].fill(f32::NEG_INFINITY);
        let mut mx = [f32::NEG_INFINITY; 8];
        let mut nan = [false; 8];
        for c in zs[..len8].as_chunks::<8>().0 {
            for l in 0..8 {
                mx[l] = mx[l].max(c[l]);
                nan[l] |= c[l].is_nan();
            }
        }
        let cm = mx.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
        let any_nan = nan.iter().any(|&b| b);
        if !any_nan {
            if cm < self.m {
                return true;
            }
            if cm > self.m && cm.is_finite() && cm != 0.0 {
                if let Some(j) = zs[..n].iter().position(|&z| z == cm) {
                    self.m = cm;
                    self.idx = (t0 + j) as i32;
                    self.y = ys[j];
                    return true;
                }
            } else if cm <= self.m && self.m != 0.0 && self.m > f32::NEG_INFINITY && self.idx >= 0 {
                return true;
            }
        }
        for j in 0..n {
            self.push(t0 + j, ys[j], zs[j]);
        }
        false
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
    let t_end = pad_skip_end(p, ni, xn);
    run_n_upto(kernel, p, ni, t_end, s, pooled_n, arg_n)
}

/// `run_n` の本体。t を `t_end` 未満だけ計算する。
pub(super) fn run_n_upto<K: Microkernel>(
    kernel: K,
    p: &Problem<'_>,
    ni: usize,
    t_end: usize,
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
    for t0 in (0..t_end).step_by(K::NR) {
        let nr_eff = K::NR.min(t_end - t0);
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
            let bv = p.bias.map(|b| b[oi]);
            let mut j0 = 0;
            for (cc, mm) in crow.chunks(EPI_CHUNK).zip(mrow.chunks(EPI_CHUNK)) {
                let mut ys = [0f32; EPI_CHUNK];
                let mut zs = [f32::NEG_INFINITY; EPI_CHUNK];
                for (((y, z), &cv), &mv) in ys.iter_mut().zip(zs.iter_mut()).zip(cc).zip(mm) {
                    *y = match bv {
                        Some(b) => cv + b,
                        None => cv,
                    };
                    *z = y.max(0.0) + mv;
                }
                lane.push_chunk(t0 + j0, &ys, &mut zs, cc.len());
                j0 += cc.len();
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
    use super::*;

    const NEG: f32 = -1.0e9;

    /// n=1・c=1・k=1・o=1 の最小形で `pad_skip_end` を呼ぶ。
    fn end_of(
        mask: &[f32],
        mask_o: usize,
        o: usize,
        xmax: f32,
        coef: Option<&[(f64, f64)]>,
    ) -> usize {
        let t_out = mask.len() / mask_o;
        let xs = vec![xmax; t_out];
        let p = Problem {
            dims: Dims {
                n: 1,
                c: 1,
                t: t_out,
                o,
                k: 1,
                t_out,
                ck: 1,
            },
            xs: &xs,
            wpack: &[],
            bias: None,
            mask,
            mask_o,
            padding: 0,
            kc: 1,
            pad_skip: coef,
        };
        pad_skip_end(&p, 0, &xs)
    }

    fn tail(valid: usize, total: usize) -> Vec<f32> {
        (0..total)
            .map(|i| if i < valid { 0.0 } else { NEG })
            .collect()
    }

    #[test]
    fn pad_skip_end_skips_only_proven_tails() {
        let c: &[(f64, f64)] = &[(1.0, 0.0)];
        for (valid, total) in [(1, 20), (7, 20), (8, 20), (9, 20), (19, 20)] {
            assert_eq!(end_of(&tail(valid, total), 1, 1, 1.0, Some(c)), valid);
        }
        // pad なし・全 pad・先頭 pad・途中 pad・-0.0・別の値・NaN は省かない。
        let mut cases: Vec<Vec<f32>> = vec![
            tail(20, 20),
            tail(0, 20),
            vec![NEG, 0.0, 0.0, 0.0],
            vec![0.0, NEG, 0.0, NEG],
            vec![-0.0, 0.0, NEG, NEG],
            vec![0.0, 0.0, -2.0e9, -2.0e9],
            vec![0.0, 0.0, f32::NAN, NEG],
            vec![0.0, 0.0, 1.0, NEG],
        ];
        cases.push(tail(2, 4));
        for (i, m) in cases.iter().enumerate() {
            let want = if i == cases.len() - 1 { 2 } else { m.len() };
            assert_eq!(end_of(m, 1, 1, 1.0, Some(c)), want, "{m:?}");
        }
        // 係数なしは省かない。
        assert_eq!(end_of(&tail(2, 4), 1, 1, 1.0, None), 4);
    }

    #[test]
    fn pad_skip_end_takes_max_valid_length_and_rejects_bad_row() {
        let c: &[(f64, f64)] = &[(1.0, 0.0), (1.0, 0.0)];
        let mut m = tail(3, 8);
        m.extend(tail(5, 8));
        assert_eq!(end_of(&m, 2, 2, 1.0, Some(c)), 5);
        let mut m = tail(3, 8);
        m.extend(vec![0.0, NEG, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(end_of(&m, 2, 2, 1.0, Some(c)), 8);
    }

    #[test]
    fn pad_skip_end_checks_bound_and_non_finite_x() {
        let m = tail(2, 4);
        let ok: &[(f64, f64)] = &[(1.0, 0.0)];
        assert_eq!(end_of(&m, 1, 1, 4.85e8_f32, Some(ok)), 2);
        assert_eq!(end_of(&m, 1, 1, 4.96e8, Some(ok)), 4);
        assert_eq!(end_of(&m, 1, 1, 1e30, Some(ok)), 4);
        assert_eq!(end_of(&m, 1, 1, f32::NAN, Some(ok)), 4);
        assert_eq!(end_of(&m, 1, 1, f32::INFINITY, Some(ok)), 4);
        // bias 項も上界に入る。
        assert_eq!(end_of(&m, 1, 1, 1.0, Some(&[(1.0, 5.0e8)])), 4);
    }

    #[test]
    fn pad_skip_coeffs_reject_non_finite_and_large_ck() {
        assert!(pad_skip_coeffs(&[1.0, -2.0], None, 1, 2).is_some_and(|v| v == [(3.0, 0.0)]));
        assert!(pad_skip_coeffs(&[1.0, f32::NAN], None, 1, 2).is_none());
        assert!(pad_skip_coeffs(&[1.0], Some(&[f32::INFINITY]), 1, 1).is_none());
        assert!(pad_skip_coeffs(&[1.0], Some(&[-2.0]), 1, 1).is_some_and(|v| v == [(1.0, 2.0)]));
        assert!(
            pad_skip_coeffs(
                &vec![0.0; PAD_SKIP_MAX_CK + 1],
                None,
                1,
                PAD_SKIP_MAX_CK + 1
            )
            .is_none()
        );
    }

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

    fn same_lane(a: &Lane, b: &Lane) -> bool {
        // `f32::max` は ±0 の符号を規定しないため、0 同士は符号を区別しない。
        let eq = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0);
        eq(a.m, b.m) && a.idx == b.idx && eq(a.y, b.y)
    }

    /// 前状態 `pre`（z の列を先に push）の後で 1 チャンクを受け、逐次 push と同じ状態になることを確かめる。
    fn chunk_vs_seq(pre: &[f32], ys: &[f32], zs: &[f32]) -> bool {
        let mut a = Lane::INIT;
        let mut b = Lane::INIT;
        for (t, &z) in pre.iter().enumerate() {
            a.push(t, 1.0, z);
            b.push(t, 1.0, z);
        }
        let t0 = pre.len();
        for (j, (&y, &z)) in ys.iter().zip(zs).enumerate() {
            a.push(t0 + j, y, z);
        }
        let (mut yb, mut zb) = ([0f32; EPI_CHUNK], [0f32; EPI_CHUNK]);
        yb[..ys.len()].copy_from_slice(ys);
        zb[..zs.len()].copy_from_slice(zs);
        let fast = b.push_chunk(t0, &yb, &mut zb, zs.len());
        assert!(same_lane(&a, &b), "{pre:?} {ys:?} {zs:?}");
        fast
    }

    #[test]
    fn push_chunk_takes_shortcuts_when_proven() {
        // m 未確定（-inf）で正の最大値: 更新の近道。同値の 2 番目ではなく最初が選ばれる。
        assert!(chunk_vs_seq(&[], &[1.0; 5], &[1.0, 3.0, 2.0, 3.0, -1.0]));
        // m 確定済みで全て下回る・m と等しい要素が混じる: 何もしない近道。
        assert!(chunk_vs_seq(&[5.0], &[1.0; 4], &[1.0, 2.0, -3.0, 0.5]));
        assert!(chunk_vs_seq(&[5.0], &[1.0; 4], &[1.0, 5.0, 5.0, 0.5]));
        assert!(chunk_vs_seq(&[-2.0], &[1.0; 3], &[-2.0, -3.0, -2.0]));
        // 32 列ちょうどと 8 の倍数でない長さ。
        let z: Vec<f32> = (0..32).map(|i| (i % 7) as f32 + 1.0).collect();
        assert!(chunk_vs_seq(&[], &[1.0; 32], &z));
        assert!(chunk_vs_seq(&[100.0], &[1.0; 13], &z[..13]));
        assert!(chunk_vs_seq(&[], &[1.0; 13], &z[..13]));
    }

    #[test]
    fn push_chunk_falls_back_on_unsafe_cases() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        for (pre, zs) in [
            (vec![], vec![nan, 1.0]),
            (vec![2.0], vec![nan, 1.0]),
            (vec![], vec![0.0, -0.0]),
            (vec![], vec![-0.0, 0.0]),
            (vec![0.0], vec![0.0, -0.0]),
            (vec![-0.0], vec![0.0]),
            (vec![], vec![inf, 1.0]),
            (vec![], vec![-inf, -inf]),
            (vec![-inf], vec![-inf, -inf]),
            (vec![0.0], vec![-1.0, 0.0]),
            (vec![], vec![-1.0, 0.0, -2.0]),
        ] {
            let ys = vec![1.0; zs.len()];
            assert!(!chunk_vs_seq(&pre, &ys, &zs), "{pre:?} {zs:?}");
        }
    }

    #[test]
    fn push_chunk_matches_sequential_on_random_and_special() {
        let table = [
            -2.0,
            -0.0,
            0.0,
            1.0,
            1.0,
            3.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            7.0,
            7.0,
            -7.0,
        ];
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as usize
        };
        let mut taken = 0;
        for _ in 0..20000 {
            let np = next() % 4;
            let pre: Vec<f32> = (0..np).map(|_| table[next() % table.len()]).collect();
            let n = 1 + next() % EPI_CHUNK;
            // 特殊値の少ないチャンクも混ぜて近道を通す。
            let calm = next() % 2 == 0;
            let zs: Vec<f32> = (0..n)
                .map(|_| {
                    if calm {
                        [1.0, 2.0, 3.0, 4.0, -1.0, 3.0][next() % 6]
                    } else {
                        table[next() % table.len()]
                    }
                })
                .collect();
            let ys: Vec<f32> = (0..n).map(|_| table[next() % table.len()]).collect();
            taken += usize::from(chunk_vs_seq(&pre, &ys, &zs));
        }
        assert!(taken > 2000, "{taken}");
    }
}
