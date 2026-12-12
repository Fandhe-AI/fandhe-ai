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

/// `|v|` の最大（f32 の最大は正確なので f64 化しても同値）。非有限が 1 つでもあれば `None`。
/// 非負の f32 は bit 列の整数順が値の順と一致する（NaN・∞ は有限より大きい）ため、
/// 符号を落とした bit 列の整数最大を 16 本の累積で求め、途中では抜けない（ベクトル化のため）。
fn abs_max_finite(xs: &[f32]) -> Option<f64> {
    const ABS: u32 = 0x7fff_ffff;
    const INF_BITS: u32 = 0x7f80_0000;
    let (chunks, rem) = xs.as_chunks::<16>();
    let mut mx = [0u32; 16];
    for c in chunks {
        for l in 0..16 {
            mx[l] = mx[l].max(c[l].to_bits() & ABS);
        }
    }
    let mut m = mx.iter().fold(0u32, |a, &v| a.max(v));
    for &v in rem {
        m = m.max(v.to_bits() & ABS);
    }
    (m < INF_BITS).then(|| f64::from(f32::from_bits(m)))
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
    let Some(x_max) = abs_max_finite(xn) else {
        return d.t_out;
    };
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
/// K 位置 `kc0..kc0+kc_len` を ci → kw の二重で回し、除算と行の切り出しは ci ごとに 1 回。
fn pack_window<K: Microkernel>(
    dst: &mut [f32],
    xn: &[f32],
    d: &Dims,
    padding: usize,
    (t0, nr_eff): (usize, usize),
    (kc0, kc_len): (usize, usize),
) {
    if d.k == 0 {
        return;
    }
    let mut rows = dst.chunks_exact_mut(K::NR);
    let end = kc0 + kc_len;
    let mut q = kc0;
    while q < end {
        let (ci, kw0) = (q / d.k, q % d.k);
        let n = (d.k - kw0).min(end - q);
        let Some(row) = xn.get(ci * d.t..(ci + 1) * d.t) else {
            return;
        };
        for kw in kw0..kw0 + n {
            let Some(out) = rows.next() else {
                return;
            };
            pack_row::<K>(out, row, padding, (t0, nr_eff), kw);
        }
        q += n;
    }
}

/// 窓 1 行。全列が範囲内なら固定長で写し、端のときだけ 0 埋め＋区間コピー。
#[inline(always)]
fn pack_row<K: Microkernel>(
    out: &mut [f32],
    row: &[f32],
    padding: usize,
    (t0, nr_eff): (usize, usize),
    kw: usize,
) {
    let base = t0 + kw;
    if nr_eff == K::NR
        && base >= padding
        && let Some(src) = row.get(base - padding..)
        && copy_fixed(K::NR, out, src)
    {
        return;
    }
    // 範囲内になる列は j in [j0, j1)（s = t0 + j + kw - padding が 0..t）。両端は 0。
    let j0 = padding.saturating_sub(base).min(nr_eff);
    let j1 = (row.len() + padding)
        .saturating_sub(base)
        .min(nr_eff)
        .max(j0);
    out.fill(0.0);
    if j0 < j1 {
        let s0 = base + j0 - padding;
        if let (Some(src), Some(dstw)) = (row.get(s0..s0 + (j1 - j0)), out.get_mut(j0..j1)) {
            dstw.copy_from_slice(src);
        }
    }
}

/// `src` の先頭 `nr` 個を固定長で `out` へ写す。`nr` が未対応か長さが足りなければ `false`。
#[inline(always)]
fn copy_fixed(nr: usize, out: &mut [f32], src: &[f32]) -> bool {
    fn go<const N: usize>(out: &mut [f32], src: &[f32]) -> bool {
        match (out.first_chunk_mut::<N>(), src.first_chunk::<N>()) {
            (Some(o), Some(s)) => {
                *o = *s;
                true
            }
            _ => false,
        }
    }
    match nr {
        4 => go::<4>(out, src),
        8 => go::<8>(out, src),
        12 => go::<12>(out, src),
        16 => go::<16>(out, src),
        32 => go::<32>(out, src),
        _ => false,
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
    /// `zs[n..]` は本関数が `-inf` にそろえる（8 本の累積をベクトル化させるため）。判定は [`Lane::settle`]。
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
        self.settle(t0, &ys[..n], &zs[..n], cm, any_nan)
    }

    /// 満幅の行（`N` 列。`N` は 4 の倍数）を `push_chunk` と同じ契約で受ける。
    /// `c`・`mask` から y・z・最大・NaN の有無を固定長のまま求める。`bias` は `BIAS` が真のときだけ足す
    /// （`None` に `+0.0` を足すと `-0.0` が変わる）。
    #[inline(always)]
    pub(super) fn push_full<const N: usize, const BIAS: bool>(
        &mut self,
        t0: usize,
        c: &[f32; N],
        mask: &[f32; N],
        bias: f32,
    ) -> bool {
        let mut ys = [0f32; N];
        let mut zs = [0f32; N];
        // 4 本ずつ y・z・最大・NaN の有無を 1 パスで求める。最大の初期値は先頭の 4 本
        // （`-inf` の定数初期化は memset 呼び出しになる）。N は 4 以上。
        let mut mx = [0f32; 4];
        let mut nan = [0u32; 4];
        let rows = ys
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(zs.as_chunks_mut::<4>().0.iter_mut())
            .zip(c.as_chunks::<4>().0.iter().zip(mask.as_chunks::<4>().0));
        for (i, ((yc, zc), (cc, mc))) in rows.enumerate() {
            for l in 0..4 {
                let y = if BIAS { cc[l] + bias } else { cc[l] };
                let z = y.max(0.0) + mc[l];
                yc[l] = y;
                zc[l] = z;
                // NaN があれば下の `any_nan` で捨てるので、比較と選択の最大でよい。
                mx[l] = if i == 0 || z > mx[l] { z } else { mx[l] };
                nan[l] = nan[l].max(z.to_bits() & 0x7fff_ffff);
            }
        }
        let cm = mx.iter().fold(mx[0], |a, &v| if v > a { v } else { a });
        let any_nan = nan.iter().any(|&b| b > 0x7f80_0000);
        self.settle(t0, &ys, &zs, cm, any_nan)
    }

    /// `cm = max z`（NaN は無視）と NaN の有無から、`push` の t 昇順列と同じ結果を近道で出す。通ったら `true`。
    /// - 全 z < m: 何も変わらない。
    /// - NaN なし・`cm` が有限の非 0 で `cm > m`: 最初の `z == cm` で m・idx・y が決まり、以降は変わらない。
    /// - NaN なし・`cm <= m`・m が非 0 かつ −∞ でない・idx 確定: `z == m` の再突入は idx を動かさない。
    ///
    /// ±0・NaN を含む場合、m が 0 か −∞ の場合、`cm` が 0 か ±∞ の場合は逐次 `push` へ落とす。
    #[inline(always)]
    fn settle(&mut self, t0: usize, ys: &[f32], zs: &[f32], cm: f32, any_nan: bool) -> bool {
        let m = self.m;
        if !any_nan {
            if cm < m {
                return true;
            }
            if cm > m && cm.is_finite() && cm != 0.0 {
                if let Some(j) = zs.iter().position(|&z| z == cm) {
                    self.m = cm;
                    self.idx = (t0 + j) as i32;
                    self.y = ys[j];
                    return true;
                }
            } else if cm <= m && m != 0.0 && m > f32::NEG_INFINITY && self.idx >= 0 {
                return true;
            }
        }
        self.push_all(t0, ys, zs);
        false
    }

    /// 近道に当たらないとき、t 昇順に 1 要素ずつ `push` する。
    #[inline(never)]
    fn push_all(&mut self, t0: usize, ys: &[f32], zs: &[f32]) {
        for (j, (&y, &z)) in ys.iter().zip(zs).enumerate() {
            self.push(t0 + j, y, z);
        }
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

/// 満幅（`nr_eff == NR`）のタイルの後段。`NR` が未対応の値なら `false`（呼び出し側が一般経路で処理）。
/// bias の有無はここで 1 回だけ分ける。
fn epilogue_full<K: Microkernel>(
    p: &Problem<'_>,
    ni: usize,
    t0: usize,
    cbuf: &[f32],
    lanes: &mut [Lane],
) -> bool {
    match (K::NR, p.bias.is_some()) {
        (4, false) => epi_rows::<4, false>(p, ni, t0, cbuf, lanes),
        (4, true) => epi_rows::<4, true>(p, ni, t0, cbuf, lanes),
        (8, false) => epi_rows::<8, false>(p, ni, t0, cbuf, lanes),
        (8, true) => epi_rows::<8, true>(p, ni, t0, cbuf, lanes),
        (12, false) => epi_rows::<12, false>(p, ni, t0, cbuf, lanes),
        (12, true) => epi_rows::<12, true>(p, ni, t0, cbuf, lanes),
        (16, false) => epi_rows::<16, false>(p, ni, t0, cbuf, lanes),
        (16, true) => epi_rows::<16, true>(p, ni, t0, cbuf, lanes),
        _ => false,
    }
}

/// `cbuf` は o 行 × `N` 列（行 `oi` は `oi * N` から）。長さが足りなければ何も書かず `false`。
#[inline(always)]
fn epi_rows<const N: usize, const BIAS: bool>(
    p: &Problem<'_>,
    ni: usize,
    t0: usize,
    cbuf: &[f32],
    lanes: &mut [Lane],
) -> bool {
    let d = &p.dims;
    let mrows = (ni * p.mask_o) * d.t_out + t0;
    let bias = p.bias.unwrap_or(&[]);
    let last = if p.mask_o == 1 {
        mrows
    } else {
        mrows + lanes.len().saturating_sub(1) * d.t_out
    };
    // 先に全行ぶんの長さを確かめる（途中で抜けると一般経路が二重に処理するため）。
    if cbuf.len() < lanes.len() * N || (BIAS && bias.len() < lanes.len()) || p.mask.len() < last + N
    {
        return false;
    }
    for (oi, (lane, crow)) in lanes.iter_mut().zip(cbuf.as_chunks::<N>().0).enumerate() {
        let moff = if p.mask_o == 1 {
            mrows
        } else {
            mrows + oi * d.t_out
        };
        let (Some(c), Some(m)) = (
            crow.first_chunk::<N>(),
            p.mask.get(moff..).and_then(|r| r.first_chunk::<N>()),
        ) else {
            continue;
        };
        let b = if BIAS { bias[oi] } else { 0.0 };
        lane.push_full::<N, BIAS>(t0, c, m, b);
    }
    true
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
        if nr_eff == K::NR && epilogue_full::<K>(p, ni, t0, &s.cbuf, &mut s.lanes) {
            continue;
        }
        for oi in 0..d.o {
            let crow = &s.cbuf[oi * K::NR..][..nr_eff];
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

    /// 参照実装の microkernel（`run` のみ。MR×NR は任意）。ホストの ISA に依らず NR=12 などを試す。
    #[derive(Clone, Copy)]
    struct RefKernel<const MR_: usize, const NR_: usize>;

    impl<const MR_: usize, const NR_: usize> Microkernel for RefKernel<MR_, NR_> {
        const MR: usize = MR_;
        const NR: usize = NR_;
        fn run(&self, ap: &[f32], bp: &[f32], c: &mut [f32], kc_len: usize) {
            for p in 0..kc_len {
                for i in 0..MR_ {
                    for j in 0..NR_ {
                        c[i * NR_ + j] = ap[p * MR_ + i].mul_add(bp[p * NR_ + j], c[i * NR_ + j]);
                    }
                }
            }
        }
    }

    struct Shape {
        n: usize,
        c: usize,
        o: usize,
        t: usize,
        k: usize,
        pad: usize,
        mask_o: usize,
        bias: bool,
    }

    /// 畳み込み → bias → relu → +mask → max を要素ごとに直接計算する参照（`Lane::push` の逐次列）。
    fn naive(sh: &Shape, xs: &[f32], ws: &[f32], b: &[f32], m: &[f32]) -> (Vec<u32>, Vec<i32>) {
        let t_out = sh.t + 2 * sh.pad + 1 - sh.k;
        let (mut pooled, mut arg) = (vec![], vec![]);
        for ni in 0..sh.n {
            for oi in 0..sh.o {
                let mut lane = Lane::INIT;
                for t in 0..t_out {
                    let mut acc = 0f32;
                    for ci in 0..sh.c {
                        for kw in 0..sh.k {
                            let x = (t + kw)
                                .checked_sub(sh.pad)
                                .and_then(|s| xs[(ni * sh.c + ci) * sh.t..][..sh.t].get(s))
                                .copied()
                                .unwrap_or(0.0);
                            acc = ws[(oi * sh.c + ci) * sh.k + kw].mul_add(x, acc);
                        }
                    }
                    let y = if sh.bias { acc + b[oi] } else { acc };
                    let mrow = ni * sh.mask_o + if sh.mask_o == 1 { 0 } else { oi };
                    lane.push(t, y, y.max(0.0) + m[mrow * t_out + t]);
                }
                pooled.push(lane.m.to_bits());
                arg.push(lane.arg());
            }
        }
        (pooled, arg)
    }

    fn run_ref<K: Microkernel>(
        kernel: K,
        sh: &Shape,
        kc: usize,
        data: (&[f32], &[f32], &[f32], &[f32]),
    ) -> (Vec<u32>, Vec<i32>) {
        let (xs, ws, b, m) = data;
        let t_out = sh.t + 2 * sh.pad + 1 - sh.k;
        let ck = sh.c * sh.k;
        let wpack = pack_w::<K>(ws, sh.o, ck).unwrap();
        let p = Problem {
            dims: Dims {
                n: sh.n,
                c: sh.c,
                t: sh.t,
                o: sh.o,
                k: sh.k,
                t_out,
                ck,
            },
            xs,
            wpack: &wpack,
            bias: sh.bias.then_some(b),
            mask: m,
            mask_o: sh.mask_o,
            padding: sh.pad,
            kc,
            pad_skip: None,
        };
        let mut s = Scratch::new::<K>(&p);
        let (mut pooled, mut arg) = (vec![], vec![]);
        for ni in 0..sh.n {
            let (mut pn, mut an) = (vec![0f32; sh.o], vec![0i32; sh.o]);
            run_n(kernel, &p, ni, &mut s, &mut pn, &mut an).unwrap();
            pooled.extend(pn.iter().map(|v| v.to_bits()));
            arg.extend(an);
        }
        (pooled, arg)
    }

    fn same_bits_or_zero(a: &[u32], b: &[u32]) -> bool {
        a.iter()
            .zip(b)
            .all(|(&x, &y)| x == y || (f32::from_bits(x) == 0.0 && f32::from_bits(y) == 0.0))
            && a.len() == b.len()
    }

    /// NR=4・8・12・16 の各 microkernel 幅で、満幅・端のタイル、K 分割が k の途中で始まる形、
    /// padding が両端にかかる形を含めて参照と一致する。
    #[test]
    fn full_and_edge_tiles_match_naive_for_each_nr() {
        let table = [0.0f32, 0.5, -0.5, 1.0, -0.0, 0.25, 2.0];
        let mut seed = 7usize;
        let mut rnd = |n: usize, special: bool| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = seed >> 33;
                    if special && r.is_multiple_of(29) {
                        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][r / 29 % 3]
                    } else {
                        table[r % table.len()]
                    }
                })
                .collect()
        };
        for (t, k, pad) in [(40, 3, 1), (37, 5, 2), (19, 7, 3), (5, 3, 4), (33, 4, 0)] {
            for (mask_o, bias, special) in [(1, true, false), (5, false, false), (1, false, true)] {
                let sh = Shape {
                    n: 2,
                    c: 3,
                    o: 5,
                    t,
                    k,
                    pad,
                    mask_o,
                    bias,
                };
                let t_out = t + 2 * pad + 1 - k;
                let xs = rnd(sh.n * sh.c * t, special);
                let ws = rnd(sh.o * sh.c * k, false);
                let b = rnd(sh.o, false);
                let m: Vec<f32> = rnd(sh.n * mask_o * t_out, false)
                    .iter()
                    .enumerate()
                    .map(|(i, _)| if i % 11 > 7 { -1.0e9 } else { 0.0 })
                    .collect();
                let (want_p, want_a) = naive(&sh, &xs, &ws, &b, &m);
                let data = (&xs[..], &ws[..], &b[..], &m[..]);
                for kc in [1, 2, 4, 7, 256] {
                    for (name, got) in [
                        ("4", run_ref(RefKernel::<4, 4>, &sh, kc, data)),
                        ("8", run_ref(RefKernel::<4, 8>, &sh, kc, data)),
                        ("12", run_ref(RefKernel::<8, 12>, &sh, kc, data)),
                        ("16", run_ref(RefKernel::<16, 16>, &sh, kc, data)),
                    ] {
                        assert!(
                            same_bits_or_zero(&got.0, &want_p) && got.1 == want_a,
                            "NR={name} kc={kc} t={t} k={k} pad={pad} mask_o={mask_o} bias={bias}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn push_full_matches_sequential_for_each_width() {
        fn go<const N: usize>(seed: &mut u64) {
            let table = [
                -2.0f32,
                -0.0,
                0.0,
                1.0,
                3.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NAN,
                7.0,
                -1.0e9,
            ];
            let mut next = || {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) as usize
            };
            let mut taken = 0;
            for _ in 0..5000 {
                let (mut a, mut b) = (Lane::INIT, Lane::INIT);
                for t in 0..(next() % 3) {
                    let z = table[next() % table.len()];
                    a.push(t, 1.0, z);
                    b.push(t, 1.0, z);
                }
                let calm = next() % 2 == 0;
                let mut c = [0f32; N];
                let mut mk = [0f32; N];
                for l in 0..N {
                    c[l] = if calm {
                        [1.0, 2.0, 4.0, -3.0][next() % 4]
                    } else {
                        table[next() % 10]
                    };
                    mk[l] = if next() % 4 == 0 { -1.0e9 } else { 0.0 };
                }
                let bias = [0.5f32, -0.0, 0.0][next() % 3];
                let use_bias = next() % 2 == 0;
                for l in 0..N {
                    let y = if use_bias { c[l] + bias } else { c[l] };
                    a.push(100 + l, y, y.max(0.0) + mk[l]);
                }
                taken += usize::from(if use_bias {
                    b.push_full::<N, true>(100, &c, &mk, bias)
                } else {
                    b.push_full::<N, false>(100, &c, &mk, 0.0)
                });
                assert!(same_lane(&a, &b), "N={N} {c:?} {mk:?}");
            }
            assert!(taken > 500, "N={N} {taken}");
        }
        let mut seed = 99u64;
        go::<4>(&mut seed);
        go::<8>(&mut seed);
        go::<12>(&mut seed);
        go::<16>(&mut seed);
    }

    #[test]
    fn abs_max_finite_matches_scalar_scan() {
        assert_eq!(abs_max_finite(&[]), Some(0.0));
        for len in [1, 15, 16, 17, 40] {
            let xs: Vec<f32> = (0..len).map(|i| (i as f32 - 9.0) * 0.5).collect();
            let want = xs.iter().fold(0f64, |a, &v| a.max(f64::from(v.abs())));
            assert_eq!(abs_max_finite(&xs), Some(want));
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for pos in [0, len / 2, len - 1] {
                    let mut ys = xs.clone();
                    ys[pos] = bad;
                    assert_eq!(abs_max_finite(&ys), None, "{len} {pos}");
                }
            }
        }
    }
}
