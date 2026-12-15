//! 3 枝の embedding gather 融合順伝播（`shaders/replay_c3_fused.metal::embed_conv_pool_multi_forward`。
//! イシュー #5184）の適格判定・起動引数・カーネルの逐語ホストモデル。
//!
//! GPU 非依存の純関数。各枝の形・装置・切り替えの判定は `conv_pool_fused_model::plan_fused_forward` をそのまま通すので、
//! 単独の融合順伝播が不適格な形は必ずここでも不適格になる（呼び出し元は eager へ戻る）。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{
    MULTI_FORWARD_MAX_BRANCHES, MultiForwardLayout, multi_forward_layout,
};

use crate::conv_pool_fused_model::{FusedGate, FusedPlan, TG_THREADS, plan_fused_forward};

/// 枝ごとのパラメータ表の幅（u32 の個数）。順序は `shaders/replay_c3_fused.metal` の `RC3_P_*` と一致させる:
/// `o, k, pad, t_out, mask_o, has_bias, w_len, mask_len, blk_start, col_off, bits_off, wpr, bias_len`。
pub(crate) const PARAM_STRIDE: usize = 13;

/// 枝 1 本の入力の形。
#[derive(Debug, Clone, Copy)]
pub(crate) struct BranchShape<'a> {
    pub w: &'a [usize],
    pub b: Option<&'a [usize]>,
    pub mask: &'a [usize],
    pub padding: usize,
}

/// 検査済みの枝 1 本の起動計画。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BranchPlan {
    pub fused: FusedPlan,
    pub block_start: usize,
    pub col_off: usize,
    pub bits_off: usize,
    pub words_per_row: usize,
}

/// 検査済みの起動計画。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MultiPlan {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub vocab: usize,
    pub ids_len: usize,
    pub table_len: usize,
    pub branches: Vec<BranchPlan>,
    pub layout: MultiForwardLayout,
    params: Vec<u32>,
    args: [u32; 12],
}

impl MultiPlan {
    /// threadgroup 数（x = 全枝の出力チャネル塊、y = バッチ）。
    pub(crate) fn grid(&self) -> (usize, usize) {
        (self.layout.total_blocks, self.n)
    }

    /// 枝ごとの表（`PARAM_STRIDE` 個ずつ）。[`plan_multi_forward`] が全値の u32 収まりを検査して作った値で、クランプはしない。
    pub(crate) fn params_u32(&self) -> Vec<u32> {
        self.params.clone()
    }

    /// シェーダの `constant uint&`（index 16 から連番）。順序は宣言と一致させる:
    /// `n, c, t, vocab, sum_o, nb, ids_len, table_len, pooled_len, info_len, bits_len, params_len`。
    pub(crate) fn u32_args(&self) -> [u32; 12] {
        self.args
    }
}

/// 枝ごとの表を `usize` で並べる（順序は `PARAM_STRIDE` の doc と一致）。
fn branch_params(plans: &[BranchPlan]) -> Vec<usize> {
    let mut out = Vec::with_capacity(plans.len() * PARAM_STRIDE);
    for b in plans {
        let f = &b.fused;
        out.extend_from_slice(&[
            f.o,
            f.k,
            f.pad,
            f.t_out,
            f.mask_o,
            usize::from(f.has_bias),
            f.w_len,
            f.mask_len,
            b.block_start,
            b.col_off,
            b.bits_off,
            b.words_per_row,
            if f.has_bias { f.o } else { 0 },
        ]);
    }
    out
}

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn unsupported(why: &str) -> BackendError {
    BackendError::Unsupported(format!("embed_conv_pool_multi_forward(metal): {why}"))
}

fn rank2(shape: &[usize]) -> Result<(usize, usize), BackendError> {
    match shape {
        [a, b] => Ok((*a, *b)),
        _ => Err(shape_err(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        })),
    }
}

/// 形・切り替え・装置を検査して起動計画を返す（バッファの確保・実体の取り出しより前に呼ぶ。ゲート判定にパイプラインを使うため、コンパイル済みの核の後でよい）。
/// - `ids`: `[N, T]`、`table`: `[V, C]`、各枝は `plan_fused_forward` の入力（`x` は `[N, C, T]`）
/// - `ShapeMismatch`: rank・C・b・mask の不整合（`plan_fused_forward` の判定を含む）
/// - `Unsupported`: 枝の数が 1〜3 でない、`V == 0`、u32 に収まらない大きさ、`plan_fused_forward` の不適格
pub(crate) fn plan_multi_forward(
    ids_shape: &[usize],
    table_shape: &[usize],
    branches: &[BranchShape<'_>],
    gate: FusedGate,
) -> Result<MultiPlan, BackendError> {
    let (n, t) = rank2(ids_shape)?;
    let (vocab, c) = rank2(table_shape)?;
    if branches.is_empty() || branches.len() > MULTI_FORWARD_MAX_BRANCHES {
        return Err(unsupported("枝の数は 1〜3"));
    }
    if vocab == 0 {
        return Err(unsupported("V == 0"));
    }
    let ov = || shape_err(ShapeError::ElementCountOverflow);
    let ids_len = n.checked_mul(t).ok_or_else(ov)?;
    let table_len = vocab.checked_mul(c).ok_or_else(ov)?;

    let x_shape = [n, c, t];
    let fused: Vec<FusedPlan> = branches
        .iter()
        .map(|b| plan_fused_forward(&x_shape, b.w, b.b, b.mask, b.padding, gate))
        .collect::<Result<_, _>>()?;
    let shapes: Vec<(usize, usize)> = fused.iter().map(|f| (f.o, f.t_out)).collect();
    let layout = multi_forward_layout(n, &shapes).map_err(shape_err)?;
    let plans: Vec<BranchPlan> = fused
        .iter()
        .zip(&layout.branches)
        .map(|(f, l)| BranchPlan {
            fused: *f,
            block_start: l.block_start,
            col_off: l.col_off,
            bits_off: l.bits_off,
            words_per_row: l.words_per_row,
        })
        .collect();
    let too_big = || unsupported("u32 添字に収まらない大きさ");
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| too_big());
    let params = branch_params(&plans)
        .into_iter()
        .map(to_u32)
        .collect::<Result<Vec<u32>, _>>()?;
    let args = [
        n,
        c,
        t,
        vocab,
        layout.sum_o,
        plans.len(),
        ids_len,
        table_len,
        layout.pooled_len,
        layout.info_len,
        layout.bits_len,
        params.len(),
    ];
    let mut args_u32 = [0u32; 12];
    for (d, v) in args_u32.iter_mut().zip(args) {
        *d = to_u32(v)?;
    }
    to_u32(layout.total_blocks)?;
    Ok(MultiPlan {
        n,
        c,
        t,
        vocab,
        ids_len,
        table_len,
        branches: plans,
        layout,
        params,
        args: args_u32,
    })
}

/// 起動に使う threadgroup のスレッド数。
pub(crate) const THREADS: usize = TG_THREADS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv_pool_fused_model::{BM, BN, SIMD_WIDTH};
    use crate::embedding_device_model::decode_id_model;

    const BK: usize = 16;
    const OK_GATE: FusedGate = FusedGate {
        apple7: true,
        simdgroup_enabled: true,
        resident_enabled: true,
        simd_width: SIMD_WIDTH,
        max_threads: 1024,
    };

    /// テスト用の枝の仕様。
    #[derive(Clone, Copy)]
    struct Spec {
        o: usize,
        k: usize,
        pad: usize,
        bias: bool,
        full_mask: bool,
    }

    struct BranchData {
        w: Vec<f32>,
        bias: Option<Vec<f32>>,
        mask: Vec<f32>,
    }

    fn shapes_of(sp: &Spec, n: usize, c: usize, t: usize) -> ([usize; 3], [usize; 1], Vec<usize>) {
        let t_out = t + 2 * sp.pad + 1 - sp.k;
        let mask = if sp.full_mask {
            vec![n, sp.o, t_out]
        } else {
            vec![n, 1, t_out]
        };
        ([sp.o, c, sp.k], [sp.o], mask)
    }

    fn plan_of(n: usize, c: usize, t: usize, v: usize, specs: &[Spec]) -> MultiPlan {
        let owned: Vec<_> = specs.iter().map(|s| shapes_of(s, n, c, t)).collect();
        let bs: Vec<BranchShape<'_>> = owned
            .iter()
            .zip(specs)
            .map(|((w, b, m), s)| BranchShape {
                w,
                b: s.bias.then_some(&b[..]),
                mask: m,
                padding: s.pad,
            })
            .collect();
        plan_multi_forward(&[n, t], &[v, c], &bs, OK_GATE).unwrap()
    }

    fn key(bits: u32) -> u32 {
        if bits >> 31 == 1 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
    fn unkey(k: u32) -> u32 {
        if k >> 31 == 1 { k & 0x7FFF_FFFF } else { !k }
    }
    fn is_nan(bits: u32) -> bool {
        (bits >> 23) & 0xFF == 0xFF && bits & 0x7F_FFFF != 0
    }

    /// 乱数の仮数を持つ値（K の順序を取り違えると bit が変わる）。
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

    fn rnd_ids(seed: u64, len: usize, v: usize) -> Vec<f32> {
        rnd(seed, len, 1.0)
            .iter()
            .map(|r| (((r + 0.5) * v as f32) as usize).min(v - 1) as f32)
            .collect()
    }

    fn mask_for(len: usize, t_out: usize, seed: u64) -> Vec<f32> {
        rnd(seed, len, 1.0)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                if i % t_out != 0 && *v > 0.2 {
                    -1.0e9
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn branch_data(p: &MultiPlan, seed: u64) -> Vec<BranchData> {
        p.branches
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let f = &b.fused;
                let s = seed + i as u64 * 10;
                BranchData {
                    w: rnd(s + 1, f.w_len, 2.0),
                    bias: f.has_bias.then(|| rnd(s + 2, f.o, 2.0)),
                    mask: mask_for(f.mask_len, f.t_out, s + 3),
                }
            })
            .collect()
    }

    struct ModelOut {
        pooled: Vec<f32>,
        info: Vec<u32>,
        bits: Vec<u32>,
        status: u32,
    }

    /// `replay_c3_fused.metal` の添字式・K の塊の順・t タイル・後段・一致数・bits の後処理を逐語で写す。
    /// 累積は `f32::mul_add` の K 昇順連鎖（simdgroup 命令の内部順は実機テストが担う）。
    fn model(
        ids: &[f32],
        table: &[f32],
        data: &[BranchData],
        p: &MultiPlan,
        reverse_k: bool,
    ) -> ModelOut {
        let l = &p.layout;
        let mut out = ModelOut {
            pooled: vec![f32::NAN; l.pooled_len],
            info: vec![u32::MAX; l.info_len],
            bits: vec![u32::MAX; l.bits_len],
            status: 0,
        };
        let mut written = vec![0u8; l.pooled_len];
        let mut bit_written = vec![0u8; l.bits_len];
        let plane = l.pooled_len;
        for (bp, d) in p.branches.iter().zip(data) {
            let f = &bp.fused;
            let k_g = p.c * f.k;
            let blocks = f.o.div_ceil(BM);
            for n_i in 0..p.n {
                for blk in 0..blocks {
                    let co0 = blk * BM;
                    let mut bk = [key(0xFF80_0000); BM];
                    let mut bat = [u32::MAX; BM];
                    let mut bg = [false; BM];
                    let mut bcnt = [0u32; BM];
                    let mut t0 = 0;
                    while t0 < f.t_out {
                        let mut acc = vec![0.0f32; BM * BN];
                        let mut chunks: Vec<usize> =
                            (0..k_g.div_ceil(BK)).map(|i| i * BK).collect();
                        if reverse_k {
                            chunks.reverse();
                        }
                        for k0 in chunks {
                            for kk in 0..BK {
                                let kidx = k0 + kk;
                                if kidx >= k_g {
                                    continue;
                                }
                                let (ci, j) = (kidx / f.k, kidx % f.k);
                                // 列ごとの B（gather。不正な id は NaN と status）。
                                let mut b_row = vec![0.0f32; BN];
                                for (col, slot) in b_row.iter_mut().enumerate() {
                                    let s = (t0 + col) as i64 + j as i64 - f.pad as i64;
                                    if t0 + col < f.t_out && s >= 0 && (s as usize) < p.t {
                                        let id = ids[n_i * p.t + s as usize];
                                        *slot = match decode_id_model(id.to_bits(), p.vocab as u32)
                                        {
                                            Some(row) => table[row as usize * p.c + ci],
                                            None => {
                                                out.status = 1;
                                                f32::NAN
                                            }
                                        };
                                    }
                                }
                                // 行 co >= o は出力に使わないので積まない（A は 0 でも B の NaN で NaN になるだけ）。
                                for r in 0..BM.min(f.o - co0) {
                                    let a = d.w[(co0 + r) * k_g + kidx];
                                    for (col, b) in b_row.iter().enumerate() {
                                        acc[r * BN + col] = a.mul_add(*b, acc[r * BN + col]);
                                    }
                                }
                            }
                        }
                        for r in 0..BM.min(f.o - co0) {
                            let co = co0 + r;
                            let (mut tile_key, mut cand, mut gate) =
                                (key(0xFF80_0000), u32::MAX, false);
                            let mut zs = Vec::new();
                            for col in 0..BN {
                                if t0 + col >= f.t_out {
                                    continue;
                                }
                                let mut v = acc[r * BN + col];
                                if let Some(b) = &d.bias {
                                    v += b[co];
                                }
                                let rl = if v > 0.0 { v } else { 0.0 };
                                let mrow = if f.mask_o == 1 { 0 } else { co };
                                let mv = d.mask[(n_i * f.mask_o + mrow) * f.t_out + t0 + col];
                                let z = rl + mv;
                                zs.push((t0 + col, z, v));
                                if !is_nan(z.to_bits()) {
                                    tile_key = tile_key.max(key(z.to_bits()));
                                }
                            }
                            let prev = bk[r];
                            if tile_key > bk[r] {
                                let mx = f32::from_bits(unkey(tile_key));
                                if let Some(&(t, _, v)) = zs.iter().find(|(_, z, _)| *z == mx) {
                                    cand = t as u32;
                                    gate = v > 0.0;
                                }
                                bk[r] = tile_key;
                                bat[r] = cand;
                                bg[r] = gate;
                            }
                            if tile_key >= prev {
                                let want = unkey(tile_key);
                                let cnt = zs
                                    .iter()
                                    .filter(|(_, z, _)| !is_nan(z.to_bits()) && z.to_bits() == want)
                                    .count() as u32;
                                bcnt[r] = if tile_key > prev { cnt } else { bcnt[r] + cnt };
                            }
                        }
                        t0 += BN;
                    }
                    let mut arg_tg = [-1i32; BM];
                    for r in 0..BM.min(f.o - co0) {
                        let co = co0 + r;
                        let oi = n_i * l.sum_o + bp.col_off + co;
                        let a = if bat[r] != u32::MAX && bg[r] {
                            bat[r] as i32
                        } else {
                            -1
                        };
                        out.pooled[oi] = f32::from_bits(unkey(bk[r]));
                        out.info[oi] = a as u32;
                        out.info[plane + oi] = bcnt[r];
                        out.info[2 * plane + oi] = u32::from(a >= 0);
                        written[oi] += 1;
                        arg_tg[r] = a;
                    }
                    for w in 0..bp.words_per_row {
                        let mut word = 0u32;
                        for &a in &arg_tg {
                            if a >= 0 && (a as usize) / 32 == w {
                                word |= 1 << (a % 32);
                            }
                        }
                        let bi = bp.bits_off + (n_i * blocks + blk) * bp.words_per_row + w;
                        out.bits[bi] = word;
                        bit_written[bi] += 1;
                    }
                }
            }
        }
        assert!(
            written.iter().all(|&c| c == 1),
            "全 (n, o) をちょうど 1 回書く"
        );
        assert!(
            bit_written.iter().all(|&c| c == 1),
            "bits の各語の書き手はちょうど 1 つ"
        );
        out
    }

    /// x を gather・転置して materialize する（有効な id のみ）。
    fn gather_x(ids: &[f32], table: &[f32], p: &MultiPlan) -> Vec<f32> {
        let mut x = vec![0.0f32; p.n * p.c * p.t];
        for n_i in 0..p.n {
            for s in 0..p.t {
                let row = decode_id_model(ids[n_i * p.t + s].to_bits(), p.vocab as u32)
                    .expect("有効な id") as usize;
                for ci in 0..p.c {
                    x[(n_i * p.c + ci) * p.t + s] = table[row * p.c + ci];
                }
            }
        }
        x
    }

    /// 定義式（K 昇順の `mul_add` 連鎖 → bias → relu → mask → 時間軸 max・first-match の arg・一致数）。
    /// 返り値は枝ごとの `(pooled, arg, count)`（各 `[N, O]`）。
    fn reference(
        x: &[f32],
        d: &BranchData,
        p: &MultiPlan,
        f: &FusedPlan,
    ) -> (Vec<f32>, Vec<i32>, Vec<u32>) {
        let k_g = p.c * f.k;
        let mut pooled = vec![0.0; p.n * f.o];
        let mut arg = vec![-1; p.n * f.o];
        let mut cnt = vec![0u32; p.n * f.o];
        for n_i in 0..p.n {
            for co in 0..f.o {
                let mut ys = Vec::new();
                let mut zs = Vec::new();
                for t in 0..f.t_out {
                    let mut acc = 0.0f32;
                    for kidx in 0..k_g {
                        let (ci, j) = (kidx / f.k, kidx % f.k);
                        let s = t as i64 + j as i64 - f.pad as i64;
                        let b = if s >= 0 && (s as usize) < p.t {
                            x[(n_i * p.c + ci) * p.t + s as usize]
                        } else {
                            0.0
                        };
                        acc = d.w[co * k_g + kidx].mul_add(b, acc);
                    }
                    if let Some(b) = &d.bias {
                        acc += b[co];
                    }
                    let mrow = if f.mask_o == 1 { 0 } else { co };
                    let z = (if acc > 0.0 { acc } else { 0.0 })
                        + d.mask[(n_i * f.mask_o + mrow) * f.t_out + t];
                    ys.push(acc);
                    zs.push(z);
                }
                let mut best = f32::NEG_INFINITY;
                let mut best_key = key(best.to_bits());
                for &z in &zs {
                    if !z.is_nan() && key(z.to_bits()) > best_key {
                        best_key = key(z.to_bits());
                        best = z;
                    }
                }
                let i = n_i * f.o + co;
                pooled[i] = best;
                if let Some(t) = zs.iter().position(|&z| z == best)
                    && ys[t] > 0.0
                {
                    arg[i] = t as i32;
                }
                cnt[i] = zs
                    .iter()
                    .filter(|z| !z.is_nan() && z.to_bits() == best.to_bits())
                    .count() as u32;
            }
        }
        (pooled, arg, cnt)
    }

    /// arg から当たり表を作る定義式。
    fn bits_reference(args: &[Vec<i32>], p: &MultiPlan) -> Vec<u32> {
        let mut bits = vec![0u32; p.layout.bits_len];
        for (bp, arg) in p.branches.iter().zip(args) {
            let f = &bp.fused;
            let blocks = f.o.div_ceil(BM);
            for n_i in 0..p.n {
                for co in 0..f.o {
                    let a = arg[n_i * f.o + co];
                    if a >= 0 {
                        let (blk, a) = (co / BM, a as usize);
                        let bi = bp.bits_off + (n_i * blocks + blk) * bp.words_per_row + a / 32;
                        bits[bi] |= 1 << (a % 32);
                    }
                }
            }
        }
        bits
    }

    fn assert_matches_definition(
        ids: &[f32],
        table: &[f32],
        data: &[BranchData],
        p: &MultiPlan,
        tag: &str,
    ) {
        let m = model(ids, table, data, p, false);
        assert_eq!(m.status, 0, "{tag}: status");
        let x = gather_x(ids, table, p);
        let plane = p.layout.pooled_len;
        let mut args = Vec::new();
        for (bi, (bp, d)) in p.branches.iter().zip(data).enumerate() {
            let f = &bp.fused;
            let (rp, ra, rc) = reference(&x, d, p, f);
            for n_i in 0..p.n {
                for co in 0..f.o {
                    let oi = n_i * p.layout.sum_o + bp.col_off + co;
                    let i = n_i * f.o + co;
                    let at = format!("{tag}: branch {bi} (n={n_i}, o={co})");
                    assert_eq!(m.pooled[oi].to_bits(), rp[i].to_bits(), "{at} pooled");
                    assert_eq!(m.info[oi] as i32, ra[i], "{at} arg");
                    assert_eq!(m.info[plane + oi], rc[i], "{at} count");
                    assert_eq!(m.info[2 * plane + oi], u32::from(ra[i] >= 0), "{at} valid");
                }
            }
            args.push(ra);
        }
        assert_eq!(m.bits, bits_reference(&args, p), "{tag}: bits");
    }

    fn run_check(n: usize, c: usize, t: usize, v: usize, specs: &[Spec]) {
        let p = plan_of(n, c, t, v, specs);
        let ids = rnd_ids(7, n * t, v);
        let table = rnd(8, v * c, 2.0);
        let data = branch_data(&p, 100);
        let tag = format!("n={n} c={c} t={t} v={v} specs={}", specs.len());
        assert_matches_definition(&ids, &table, &data, &p, &tag);
    }

    fn sp(o: usize, k: usize, pad: usize, bias: bool, full_mask: bool) -> Spec {
        Spec {
            o,
            k,
            pad,
            bias,
            full_mask,
        }
    }

    // ---- 計画 ----

    #[test]
    fn plan_accepts_c3_shapes() {
        for (n, v) in [(64usize, 5000usize), (53, 100)] {
            let specs = [
                sp(128, 3, 1, true, false),
                sp(128, 5, 2, true, false),
                sp(128, 7, 3, true, false),
            ];
            let p = plan_of(n, 64, 135, v, &specs);
            assert_eq!(p.grid(), (6, n));
            assert_eq!(p.layout.sum_o, 384);
            assert_eq!(p.branches[2].col_off, 256);
            assert_eq!(p.branches[1].block_start, 2);
            assert_eq!(p.params_u32().len(), 3 * PARAM_STRIDE);
        }
    }

    #[test]
    fn plan_rejects_with_typed_errors() {
        let w = [128usize, 64, 3];
        let m = [4usize, 1, 135];
        let br = BranchShape {
            w: &w,
            b: None,
            mask: &m,
            padding: 1,
        };
        let ok = |ids: &[usize], tb: &[usize], bs: &[BranchShape<'_>]| {
            plan_multi_forward(ids, tb, bs, OK_GATE)
        };
        assert!(ok(&[4, 135], &[10, 64], &[br]).is_ok());
        // rank
        assert!(matches!(
            ok(&[4, 135, 1], &[10, 64], &[br]),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        assert!(matches!(
            ok(&[4, 135], &[10, 64, 1], &[br]),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // C の不一致（w の C と表の C）
        assert!(matches!(
            ok(&[4, 135], &[10, 32], &[br]),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 枝の数
        assert!(matches!(
            ok(&[4, 135], &[10, 64], &[]),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            ok(&[4, 135], &[10, 64], &[br; 4]),
            Err(BackendError::Unsupported(_))
        ));
        // V == 0
        assert!(matches!(
            ok(&[4, 135], &[0, 64], &[br]),
            Err(BackendError::Unsupported(_))
        ));
        // 各枝の `plan_fused_forward` の拒否（N < 2・切り替え OFF）がそのまま伝わる。
        let m1 = [1usize, 1, 135];
        let br1 = BranchShape { mask: &m1, ..br };
        assert!(matches!(
            ok(&[1, 135], &[10, 64], &[br1]),
            Err(BackendError::Unsupported(_))
        ));
        let off = FusedGate {
            simdgroup_enabled: false,
            ..OK_GATE
        };
        assert!(matches!(
            plan_multi_forward(&[4, 135], &[10, 64], &[br], off),
            Err(BackendError::Unsupported(_))
        ));
        // u32 超過（ids の要素数）
        assert!(plan_multi_forward(&[2, usize::MAX], &[10, 64], &[br], OK_GATE).is_err());
    }

    #[test]
    fn branch_params_cover_param_stride() {
        let specs = [sp(72, 3, 1, true, false), sp(8, 5, 2, false, true)];
        let p = plan_of(4, 8, 20, 11, &specs);
        assert_eq!(branch_params(&p.branches).len(), 2 * PARAM_STRIDE);
        assert_eq!(p.params_u32().len(), 2 * PARAM_STRIDE);
    }

    #[test]
    fn branch_values_beyond_u32_are_unsupported() {
        // 枝ごとの w_len（o*c*k）だけが 2^32 を超える形（n・c・t・全体の長さは収まる）。
        let (n, c, t, v) = (1usize, 1 << 16, 8usize, 2usize);
        let w = [1 << 15, c, 8];
        let mask = [n, 1, t + 1 - 8];
        let b = BranchShape {
            w: &w,
            b: None,
            mask: &mask,
            padding: 0,
        };
        let r = plan_multi_forward(&[n, t], &[v, c], &[b], OK_GATE);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    }

    #[test]
    fn u32_args_and_params_follow_shader_order() {
        let specs = [sp(72, 3, 1, true, false), sp(8, 5, 2, false, true)];
        let p = plan_of(4, 8, 20, 11, &specs);
        let l = &p.layout;
        assert_eq!(
            p.u32_args(),
            [
                4,
                8,
                20,
                11,
                80,
                2,
                80,
                88,
                (4 * 80) as u32,
                (3 * 4 * 80) as u32,
                l.bits_len as u32,
                (2 * PARAM_STRIDE) as u32
            ]
        );
        let q = p.params_u32();
        // o, k, pad, t_out, mask_o, has_bias, w_len, mask_len, blk_start, col_off, bits_off, wpr, bias_len
        assert_eq!(
            q[..PARAM_STRIDE],
            [72, 3, 1, 20, 1, 1, 72 * 8 * 3, 4 * 20, 0, 0, 0, 1, 72]
        );
        assert_eq!(
            q[PARAM_STRIDE..],
            [
                8,
                5,
                2,
                20,
                8,
                0,
                8 * 8 * 5,
                4 * 8 * 20,
                2,
                72,
                (4 * 2) as u32,
                1,
                0
            ]
        );
    }

    // ---- モデルと定義式 ----

    #[test]
    fn model_matches_definition_across_tiles_and_tails() {
        for t_out in [1usize, 31, 32, 33, 143, 144, 145, 288, 300] {
            run_check(2, 8, t_out, 9, &[sp(24, 1, 0, true, false)]);
        }
        // O の端数・K_g が 16 の倍数でない・mask 2 形・bias の有無。
        run_check(2, 8, 40, 9, &[sp(72, 3, 1, true, true)]);
        run_check(3, 8, 150, 9, &[sp(8, 3, 1, false, false)]);
        run_check(2, 3, 20, 9, &[sp(8, 8, 2, true, false)]);
        run_check(2, 8, 10, 5, &[sp(8, 4, 6, true, true)]);
    }

    #[test]
    fn model_matches_definition_for_three_branches() {
        run_check(
            3,
            8,
            60,
            13,
            &[
                sp(72, 3, 1, true, false),
                sp(8, 5, 2, false, true),
                sp(24, 7, 0, true, false),
            ],
        );
        // C3 の形（枝ごとに k・pad・T_out が違う）。C は小さくして N だけ C3 に寄せる。
        run_check(
            4,
            8,
            135,
            50,
            &[
                sp(64, 3, 1, true, false),
                sp(64, 5, 2, true, false),
                sp(128, 7, 3, true, false),
            ],
        );
    }

    #[test]
    fn model_keeps_first_match_and_counts_ties_across_tiles() {
        let (n, c, t, v) = (2usize, 8usize, 300usize, 4usize);
        let specs = [sp(8, 1, 0, false, false)];
        let p = plan_of(n, c, t, v, &specs);
        let ids = vec![1.0f32; n * t];
        let table = vec![1.0f32; v * c];
        let d = [BranchData {
            w: vec![0.25; p.branches[0].fused.w_len],
            bias: None,
            mask: vec![0.0; p.branches[0].fused.mask_len],
        }];
        assert_matches_definition(&ids, &table, &d, &p, "ties");
        let m = model(&ids, &table, &d, &p, false);
        // 全 t が同点（z = 2.0）: arg は最初の t、一致数は 300（タイルをまたぐ加算）。
        let plane = p.layout.pooled_len;
        assert!(m.info[..plane].iter().all(|&a| a == 0));
        assert!(m.info[plane..2 * plane].iter().all(|&c| c == 300));
        // 全ゲートが閉じる（y < 0）: arg = -1・有効 0・bits 0。
        let d2 = [BranchData {
            w: vec![-0.25; p.branches[0].fused.w_len],
            ..BranchData {
                w: vec![],
                bias: None,
                mask: vec![0.0; p.branches[0].fused.mask_len],
            }
        }];
        assert_matches_definition(&ids, &table, &d2, &p, "closed");
        let m2 = model(&ids, &table, &d2, &p, false);
        assert!(m2.info[..plane].iter().all(|&a| a as i32 == -1));
        assert!(m2.info[2 * plane..].iter().all(|&a| a == 0));
        assert!(m2.bits.iter().all(|&b| b == 0));
    }

    #[test]
    fn model_handles_signed_zero_and_non_finite_tables() {
        let (n, c, t, v) = (2usize, 8usize, 40usize, 6usize);
        let specs = [sp(8, 3, 1, true, false)];
        let p = plan_of(n, c, t, v, &specs);
        let ids = rnd_ids(3, n * t, v);
        let mut table = rnd(4, v * c, 2.0);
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
            table[i * c] = *s;
            table[i * c + 3] = *s;
        }
        let d = branch_data(&p, 50);
        let m = model(&ids, &table, &d, &p, false);
        let x = gather_x(&ids, &table, &p);
        let f = &p.branches[0].fused;
        let (rp, ra, rc) = reference(&x, &d[0], &p, f);
        let plane = p.layout.pooled_len;
        for i in 0..rp.len() {
            // NaN はクラス一致（payload は問わない）。
            if rp[i].is_nan() {
                assert!(m.pooled[i].is_nan(), "pooled[{i}]");
            } else {
                assert_eq!(m.pooled[i].to_bits(), rp[i].to_bits(), "pooled[{i}]");
            }
            assert_eq!(m.info[i] as i32, ra[i], "arg[{i}]");
            assert_eq!(m.info[plane + i], rc[i], "count[{i}]");
        }
    }

    #[test]
    fn model_reports_invalid_ids_by_status() {
        let (n, c, t, v) = (2usize, 8usize, 20usize, 6usize);
        let p = plan_of(n, c, t, v, &[sp(8, 3, 1, true, false)]);
        let table = rnd(4, v * c, 2.0);
        let d = branch_data(&p, 50);
        for bad in [f32::NAN, -1.0, v as f32, 1.5, f32::INFINITY] {
            let mut ids = rnd_ids(3, n * t, v);
            ids[7] = bad;
            let m = model(&ids, &table, &d, &p, false);
            assert_eq!(m.status, 1, "bad id {bad}");
        }
        // -0 は 0 として受理する。
        let mut ids = rnd_ids(3, n * t, v);
        ids[7] = -0.0;
        assert_eq!(model(&ids, &table, &d, &p, false).status, 0);
    }

    #[test]
    fn negative_control_reversed_k_changes_bits() {
        let (n, c, t, v) = (2usize, 16usize, 40usize, 7usize);
        let p = plan_of(n, c, t, v, &[sp(8, 3, 1, false, false)]);
        let ids = rnd_ids(11, n * t, v);
        let table = rnd(12, v * c, 4.0);
        let d = branch_data(&p, 20);
        let a = model(&ids, &table, &d, &p, false);
        let b = model(&ids, &table, &d, &p, true);
        assert!(
            a.pooled
                .iter()
                .zip(&b.pooled)
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            "K の塊を逆順にしても bit が変わらない入力では順序の誤りを検出できない"
        );
    }
}
