//! 3 枝の疎な逆伝播と dX の合流の融合カーネル
//! （`shaders/replay_c3_backward.metal::conv_pool_multi_backward`。イシュー #5185）の適格判定・起動引数・
//! カーネルの逐語ホストモデル。GPU 非依存の純関数（Linux CI で単体テストが回る）。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{
    MULTI_FORWARD_MAX_BRANCHES, MultiForwardLayout, multi_forward_layout,
};

use crate::conv_pool_fused_backward_model::{DWT_MAX_N, DX_CPT, plan_fused_backward};
use crate::replay_fused_model::{Region, check_dw_db_disjoint, check_regions};

/// 枝ごとのパラメータ行の幅（u32 の個数）。順序はシェーダの `RC3B_P_*` と一致させる:
/// `o, k, pad, t_out, w_len, g_len, col_off, bits_off, blocks, wpr, has_dw, dw_off, has_db, db_off`。
/// 表の末尾に `merge_order`（枝の数ぶん）が続く。
pub(crate) const PARAM_STRIDE: usize = 14;

/// 起動する threadgroup のスレッド数。
pub(crate) const THREADS: usize = 256;

/// dX 役の threadgroup が担う s の組数の上限。
pub(crate) const DX_ST_MAX: usize = 16;
/// dX 役が threadgroup 表で扱う枝の o の上限（これを超える枝は表を使わない走査へ回す）。
#[cfg(test)]
pub(crate) const DX_OMAX: usize = 256;
/// 同じく カーネル幅 k の上限。
#[cfg(test)]
pub(crate) const DX_KMAX: usize = 9;
/// 表の語（o の 32 本ぶん）の幅。
#[cfg(test)]
pub(crate) const DX_WORD: usize = 32;
/// dW 役が threadgroup memory に持つ x の行 id の個数の上限（`N * k` がこれ以下なら共有する）。
#[cfg(test)]
pub(crate) const DW_ROWCAP: usize = 1024;

/// 1 枝ぶんの入力の形。
#[derive(Debug, Clone, Copy)]
pub(crate) struct BackwardBranchShape<'a> {
    pub w: &'a [usize],
    pub g: &'a [usize],
    pub padding: usize,
    pub need: ConvPoolNeed,
    pub dw_offset: Option<usize>,
    pub db_offset: Option<usize>,
}

/// [`plan_multi_backward`] の入力。`*_numel`・`*_cap` は論理要素数と確保実体の長さの小さい方。
#[derive(Debug, Clone, Copy)]
pub(crate) struct BackwardInputs<'a> {
    pub ids_shape: &'a [usize],
    pub table_shape: &'a [usize],
    pub info_numel: usize,
    pub bits_numel: usize,
    pub branches: &'a [BackwardBranchShape<'a>],
    pub merge_order: &'a [usize],
    pub grad_cap: usize,
    pub dx_offset: usize,
    pub dx_cap: usize,
    pub max_threads: usize,
}

/// 検査済みの枝 1 本。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BackwardBranchPlan {
    pub o: usize,
    pub k: usize,
    pub pad: usize,
    pub t_out: usize,
    pub w_len: usize,
    pub g_len: usize,
    pub col_off: usize,
    pub bits_off: usize,
    pub blocks: usize,
    pub words_per_row: usize,
    pub dw_offset: Option<usize>,
    pub db_offset: Option<usize>,
}

/// 検査済みの起動計画。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MultiBackwardPlan {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub vocab: usize,
    pub ids_len: usize,
    pub table_len: usize,
    pub dx_len: usize,
    pub branches: Vec<BackwardBranchPlan>,
    pub layout: MultiForwardLayout,
    pub merge_order: Vec<usize>,
    params: Vec<u32>,
    args: [u32; 13],
}

impl MultiBackwardPlan {
    /// dX 役の threadgroup が担う `(s の組数, チャネル組数)`。スレッド数は `THREADS` 以下。
    pub(crate) fn dx_tile(&self) -> (usize, usize) {
        let groups = self.c.div_ceil(DX_CPT);
        let gw = groups.min(THREADS);
        ((THREADS / gw).clamp(1, DX_ST_MAX), gw)
    }

    /// dX 役の threadgroup 数（`N * ceil(T / st) * ceil(groups / gw)`）。
    pub(crate) fn dx_tiles(&self) -> usize {
        let (st, gw) = self.dx_tile();
        self.n * self.t.div_ceil(st) * self.c.div_ceil(DX_CPT).div_ceil(gw)
    }

    /// threadgroup 数。先頭の `sum_o` 個が dW・db 役、残りが dX 役。
    pub(crate) fn grid(&self) -> usize {
        self.layout.sum_o + self.dx_tiles()
    }

    /// 枝ごとの行（`PARAM_STRIDE` 個ずつ）と `merge_order`。
    pub(crate) fn params_u32(&self) -> Vec<u32> {
        self.params.clone()
    }

    /// シェーダの `constant uint&`（index 14 から連番）。順序は宣言と一致させる:
    /// `n, c, t, vocab, sum_o, nb, ids_len, table_len, info_len, bits_len, params_len, grad_len, dx_len`。
    pub(crate) fn u32_args(&self) -> [u32; 13] {
        self.args
    }
}

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    shape_err(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

fn unsupported(why: &str) -> BackendError {
    BackendError::Unsupported(format!("conv_pool_multi_backward(metal): {why}"))
}

fn invalid(why: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument(format!("conv_pool_multi_backward: {}", why.into()))
}

fn rank(shape: &[usize], expected: usize) -> Result<(), BackendError> {
    if shape.len() == expected {
        Ok(())
    } else {
        Err(shape_err(ShapeError::RankMismatch {
            expected,
            actual: shape.len(),
        }))
    }
}

/// 形・切り替え・区間・別名の前提を検査して起動計画を返す（実体バッファの取り出し・確保より前に呼ぶ）。
/// - `ShapeMismatch`: rank・C・`g`・`info`・`bits` の長さの不整合、桁あふれ
/// - `Unsupported`: 枝の数が 1〜3 でない、`N < 2`・`N > DWT_MAX_N`、`V == 0`、`need.dx == false`、
///   u32 に収まらない大きさ、スレッド数の不足
/// - `InvalidArgument`: `need` と offset の不整合、`grad`・`dx` の区間の逸脱・重なり、`merge_order` が置換でない
pub(crate) fn plan_multi_backward(
    i: &BackwardInputs<'_>,
) -> Result<MultiBackwardPlan, BackendError> {
    rank(i.ids_shape, 2)?;
    rank(i.table_shape, 2)?;
    let (n, t) = (i.ids_shape[0], i.ids_shape[1]);
    let (vocab, c) = (i.table_shape[0], i.table_shape[1]);
    let nb = i.branches.len();
    if nb == 0 || nb > MULTI_FORWARD_MAX_BRANCHES {
        return Err(unsupported("枝の数は 1〜3"));
    }
    if n < 2 {
        return Err(unsupported("N < 2"));
    }
    if n > DWT_MAX_N {
        return Err(unsupported("N が threadgroup memory の上限を超える"));
    }
    if vocab == 0 {
        return Err(unsupported("V == 0"));
    }
    if i.max_threads < THREADS {
        return Err(unsupported("threadgroup のスレッド数が足りない"));
    }
    let ov = || shape_err(ShapeError::ElementCountOverflow);
    let ids_len = n.checked_mul(t).ok_or_else(ov)?;
    let table_len = vocab.checked_mul(c).ok_or_else(ov)?;
    let dx_len = ids_len.checked_mul(c).ok_or_else(ov)?;

    let mut fused = Vec::with_capacity(nb);
    for b in i.branches {
        rank(b.w, 3)?;
        if b.w[1] != c {
            return Err(mismatch(&[vocab, c], b.w));
        }
        if b.g != [n, b.w[0]] {
            return Err(mismatch(b.g, &[n, b.w[0]]));
        }
        let f = plan_fused_backward(&[n, c, t], b.w, b.padding)?;
        if !b.need.dx {
            return Err(unsupported("need.dx は常に true（dX は合流で出す）"));
        }
        if b.need.dw != b.dw_offset.is_some() || b.need.db != b.db_offset.is_some() {
            return Err(invalid("need と dw_offset・db_offset が整合しない"));
        }
        fused.push(f);
    }
    let shapes: Vec<(usize, usize)> = fused.iter().map(|f| (f.o, f.t_out)).collect();
    let layout = multi_forward_layout(n, &shapes).map_err(shape_err)?;
    if i.info_numel != layout.info_len {
        return Err(mismatch(&[i.info_numel], &[layout.info_len]));
    }
    if i.bits_numel != layout.bits_len {
        return Err(mismatch(&[i.bits_numel], &[layout.bits_len]));
    }

    // merge_order は 0..nb の置換。
    let mut seen = [false; MULTI_FORWARD_MAX_BRANCHES];
    if i.merge_order.len() != nb
        || i.merge_order
            .iter()
            .any(|&b| b >= nb || std::mem::replace(&mut seen[b], true))
    {
        return Err(invalid("merge_order が 0..枝数 の置換でない"));
    }

    // grad 内の書き込み区間（枝の間・dW と db の間で重ならない）と dx の区間。
    let mut regions = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (b, f) in i.branches.iter().zip(&fused) {
        let region = |what, offset, len| Region {
            what,
            offset,
            len,
            cap: i.grad_cap,
        };
        if let Some(off) = b.dw_offset {
            regions.push(region("conv_pool_multi_backward dW", off, f.dw_len));
            spans.push((off, off.checked_add(f.dw_len).ok_or_else(ov)?));
        }
        if let Some(off) = b.db_offset {
            regions.push(region("conv_pool_multi_backward db", off, f.o));
            spans.push((off, off.checked_add(f.o).ok_or_else(ov)?));
        }
        check_dw_db_disjoint(b.dw_offset, f.dw_len, b.db_offset, f.o)?;
    }
    regions.push(Region {
        what: "conv_pool_multi_backward dX",
        offset: i.dx_offset,
        len: dx_len,
        cap: i.dx_cap,
    });
    check_regions(&regions)?;
    // grad_len は u32 へ丸めて渡すため、書き込み終端が u32 に収まらない計画は事前に拒否する。
    for &(_, end) in &spans {
        u32::try_from(end).map_err(|_| unsupported("u32 添字に収まらない大きさ"))?;
    }
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(invalid("grad 内の書き込み区間が枝の間で重なる"));
    }

    let plans: Vec<BackwardBranchPlan> = i
        .branches
        .iter()
        .zip(&fused)
        .zip(&layout.branches)
        .map(|((b, f), l)| BackwardBranchPlan {
            o: f.o,
            k: f.k,
            pad: f.pad,
            t_out: f.t_out,
            w_len: f.dw_len,
            g_len: f.arg_len,
            col_off: l.col_off,
            bits_off: l.bits_off,
            blocks: l.blocks,
            words_per_row: l.words_per_row,
            dw_offset: b.dw_offset,
            db_offset: b.db_offset,
        })
        .collect();

    let too_big = || unsupported("u32 添字に収まらない大きさ");
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| too_big());
    let mut params_usize = Vec::with_capacity(nb * PARAM_STRIDE + nb);
    for p in &plans {
        params_usize.extend_from_slice(&[
            p.o,
            p.k,
            p.pad,
            p.t_out,
            p.w_len,
            p.g_len,
            p.col_off,
            p.bits_off,
            p.blocks,
            p.words_per_row,
            usize::from(p.dw_offset.is_some()),
            p.dw_offset.unwrap_or(0),
            usize::from(p.db_offset.is_some()),
            p.db_offset.unwrap_or(0),
        ]);
    }
    params_usize.extend_from_slice(i.merge_order);
    let params = params_usize
        .into_iter()
        .map(to_u32)
        .collect::<Result<Vec<u32>, _>>()?;
    let raw_args = [
        n,
        c,
        t,
        vocab,
        layout.sum_o,
        nb,
        ids_len,
        table_len,
        layout.info_len,
        layout.bits_len,
        params.len(),
        i.grad_cap.min(u32::MAX as usize),
        dx_len,
    ];
    let mut args = [0u32; 13];
    for (d, v) in args.iter_mut().zip(raw_args) {
        *d = to_u32(v)?;
    }
    let plan = MultiBackwardPlan {
        n,
        c,
        t,
        vocab,
        ids_len,
        table_len,
        dx_len,
        branches: plans,
        layout,
        merge_order: i.merge_order.to_vec(),
        params,
        args,
    };
    to_u32(plan.grid())?;
    to_u32(plan.dx_tiles())?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding_device_model::decode_id_model;
    use crate::soft_f64;
    use fandhe_ai_tensor_core::Tensor;
    use fandhe_ai_tensor_core::conv_pool_ref::sparse_backward_ref;
    use fandhe_ai_tensor_core::replay_parts::MULTI_FORWARD_BITS_BLOCK;

    const QNAN: u32 = 0x7FC0_0000;
    const SENTINEL: f32 = 12345.678;

    /// ホストの f32 加算（eager の勾配合流）と同じ値を、binary64 経由で求める（シェーダの合流）。
    fn combine_f32_bits(a: u32, b: u32) -> u32 {
        soft_f64::narrow_f64_bits(soft_f64::add_f64_bits(
            soft_f64::widen_f32_bits(a),
            soft_f64::widen_f32_bits(b),
        ))
    }

    /// dX 役の threadgroup 表（1 枝・1 つの `(n, s の組)`）。tp ごと・o の 32 本ごとの当たり語と不正の印。
    struct DxTables {
        lo: usize,
        nw: usize,
        mask: Vec<u32>,
        bad: Vec<bool>,
    }

    impl DxTables {
        #[allow(clippy::too_many_arguments)] // シェーダの表の組み立ての逐語モデル
        fn build(
            p: &MultiBackwardPlan,
            b: &BackwardBranchPlan,
            br: usize,
            n_i: usize,
            s0: usize,
            info: &[u32],
            bits: &[u32],
            data: &[BranchData],
            skip_bits: bool,
        ) -> Self {
            let (st, _) = p.dx_tile();
            // arg の行。範囲外の読みと不正な arg は -2。
            let a_row: Vec<i32> = (0..b.o)
                .map(|oi| {
                    let ai = n_i * p.layout.sum_o + b.col_off + oi;
                    let gi = n_i * b.o + oi;
                    if ai >= info.len() || gi >= data[br].g.len() {
                        return -2;
                    }
                    let a = info[ai] as i32;
                    if a == -1 || (a >= 0 && (a as usize) < b.t_out) {
                        a
                    } else {
                        -2
                    }
                })
                .collect();
            let lo = (s0 + b.pad).saturating_sub(b.k - 1);
            let hi = (s0 + st - 1 + b.pad).min(b.t_out - 1);
            let nt = if hi >= lo { hi - lo + 1 } else { 0 };
            let nw = b.o.div_ceil(DX_WORD);
            let mut mask = vec![0u32; nt * nw];
            let mut bad = vec![false; nt * nw];
            for ti in 0..nt {
                let tp = lo + ti;
                for w in 0..nw {
                    let bi = b.bits_off
                        + (n_i * b.blocks + w / (MULTI_FORWARD_BITS_BLOCK / DX_WORD))
                            * b.words_per_row
                        + tp / 32;
                    if bi >= bits.len() {
                        bad[ti * nw + w] = true;
                        continue;
                    }
                    if !skip_bits && (bits[bi] >> (tp % 32)) & 1 == 0 {
                        continue;
                    }
                    for l in 0..DX_WORD.min(b.o - w * DX_WORD) {
                        match a_row[w * DX_WORD + l] {
                            -2 => bad[ti * nw + w] = true,
                            a if a == tp as i32 => mask[ti * nw + w] |= 1 << l,
                            _ => {}
                        }
                    }
                }
            }
            Self { lo, nw, mask, bad }
        }
    }

    /// `replay_c3_backward.metal` の逐語モデル。`Variant` は負の対照（契約を崩した変形）用。
    #[derive(Clone, Copy, Default)]
    struct Variant {
        reverse_n: bool,
        reverse_o: bool,
        skip_bits: bool,
    }

    struct BranchData {
        w: Vec<f32>,
        g: Vec<f32>,
    }

    #[allow(clippy::too_many_arguments)] // シェーダの buffer 引数の逐語モデル
    fn model(
        p: &MultiBackwardPlan,
        ids: &[f32],
        table: &[f32],
        info: &[u32],
        bits: &[u32],
        data: &[BranchData],
        grad: &mut [f32],
        dx: &mut [f32],
        dx_off: usize,
        v: Variant,
    ) -> u32 {
        let mut status = 0u32;
        let (n, c, t) = (p.n, p.c, p.t);
        let sum_o = p.layout.sum_o;
        // dW・db 役（threadgroup = 出力チャネル 1 本）。
        for tg in 0..sum_o {
            let (br, oi) = p
                .branches
                .iter()
                .enumerate()
                .find_map(|(bi, b)| {
                    (tg >= b.col_off && tg - b.col_off < b.o).then(|| (bi, tg - b.col_off))
                })
                .unwrap();
            let b = &p.branches[br];
            let (has_dw, has_db) = (b.dw_offset.is_some(), b.db_offset.is_some());
            let mut tg_tp = vec![-2i32; n];
            let mut tg_g = vec![0f32; n];
            for n_i in 0..n {
                let ai = n_i * sum_o + b.col_off + oi;
                let gi = n_i * b.o + oi;
                if ai < info.len() && gi < data[br].g.len() {
                    let a = info[ai] as i32;
                    if a == -1 || (a >= 0 && (a as usize) < b.t_out) {
                        tg_tp[n_i] = a;
                    }
                    tg_g[n_i] = data[br].g[gi];
                }
                if tg_tp[n_i] == -2 {
                    status = 1;
                }
            }
            // (n, kw) ごとの x の行 id（-1: 項なし、-2: 不正）。収まらない形は項ごとに復号する。
            let row_cache: Option<Vec<i64>> =
                (has_dw && p.vocab <= i32::MAX as usize && n * b.k <= DW_ROWCAP).then(|| {
                    (0..n * b.k)
                        .map(|idx| {
                            let (n_i, kw) = (idx / b.k, idx % b.k);
                            let tp = tg_tp[n_i];
                            let i = tp as i64 + kw as i64 - b.pad as i64;
                            if tp < 0 || i < 0 || i >= t as i64 {
                                return -1;
                            }
                            let ii = n_i * t + i as usize;
                            match (ii < ids.len())
                                .then(|| decode_id_model(ids[ii].to_bits(), p.vocab as u32))
                                .flatten()
                            {
                                Some(row) => row as i64,
                                None => -2,
                            }
                        })
                        .collect()
                });
            let order: Vec<usize> = if v.reverse_n {
                (0..n).rev().collect()
            } else {
                (0..n).collect()
            };
            let ck = c * b.k;
            let dw_n = if has_dw { ck } else { 0 };
            let total = dw_n + usize::from(has_db);
            for e in 0..total {
                let mut acc = soft_f64::widen_f32_bits(0);
                let mut bad = false;
                for &n_i in &order {
                    let tp = tg_tp[n_i];
                    if tp == -1 {
                        continue;
                    }
                    if tp == -2 {
                        bad = true;
                        continue;
                    }
                    let term = if e < dw_n {
                        let (ci, kw) = (e / b.k, e % b.k);
                        let row = if let Some(rc) = &row_cache {
                            match rc[n_i * b.k + kw] {
                                -1 => continue,
                                -2 => {
                                    bad = true;
                                    continue;
                                }
                                r => r as u32,
                            }
                        } else {
                            let i = tp as i64 + kw as i64 - b.pad as i64;
                            if i < 0 || i >= t as i64 {
                                continue;
                            }
                            let ii = n_i * t + i as usize;
                            let Some(row) = (ii < ids.len())
                                .then(|| decode_id_model(ids[ii].to_bits(), p.vocab as u32))
                                .flatten()
                            else {
                                bad = true;
                                continue;
                            };
                            row
                        };
                        let xi = row as usize * c + ci;
                        if xi >= table.len() {
                            bad = true;
                            continue;
                        }
                        tg_g[n_i] * table[xi]
                    } else {
                        tg_g[n_i]
                    };
                    acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(term.to_bits()));
                }
                let val = f32::from_bits(if bad {
                    status = 1;
                    QNAN
                } else {
                    soft_f64::narrow_f64_bits(acc)
                });
                let idx = if e < dw_n {
                    b.dw_offset.unwrap() + oi * ck + e
                } else {
                    b.db_offset.unwrap() + oi
                };
                if idx < grad.len() {
                    grad[idx] = val;
                } else {
                    status = 1;
                }
            }
        }
        // dX 役（threadgroup = (n, s の組 st 個, チャネル組 gw 個)。1 スレッド = (s, 連続する DX_CPT チャネル)）。
        let groups = c.div_ceil(DX_CPT);
        let (st, gw) = p.dx_tile();
        let (tiles_s, tiles_g) = (t.div_ceil(st), groups.div_ceil(gw));
        for dtg in 0..p.dx_tiles() {
            let n_i = dtg / (tiles_s * tiles_g);
            let r = dtg % (tiles_s * tiles_g);
            let (s0, g0) = ((r / tiles_g) * st, (r % tiles_g) * gw);
            // item = スレッド。s・チャネル組が範囲外のスレッドは何も書かない。
            let items: Vec<Option<(usize, usize)>> = (0..st * gw)
                .map(|it| {
                    let (s, grp) = (s0 + it / gw, g0 + it % gw);
                    (s < t && grp < groups).then_some((s, grp * DX_CPT))
                })
                .collect();
            let mut cur = vec![[0u32; DX_CPT]; items.len()];
            let mut bad = vec![[false; DX_CPT]; items.len()];
            let mut have = false;
            for &br in &p.merge_order {
                let b = &p.branches[br];
                let ck = c * b.k;
                let tables = (b.o <= DX_OMAX && b.k <= DX_KMAX)
                    .then(|| DxTables::build(p, b, br, n_i, s0, info, bits, data, v.skip_bits));
                for (ix, item) in items.iter().enumerate() {
                    let Some(&(s, c0)) = item.as_ref() else {
                        continue;
                    };
                    let nch = DX_CPT.min(c - c0);
                    let mut acc = [soft_f64::widen_f32_bits(0); DX_CPT];
                    for kw in 0..b.k {
                        let tp = s as i64 + b.pad as i64 - kw as i64;
                        if tp < 0 || tp >= b.t_out as i64 {
                            continue;
                        }
                        let tp = tp as usize;
                        let mut dcol = [0f32; DX_CPT];
                        let hit =
                            |oi: usize, dcol: &mut [f32; DX_CPT], bad: &mut [bool; DX_CPT]| {
                                let gv = data[br].g[n_i * b.o + oi];
                                let wrow = oi * ck + c0 * b.k + kw;
                                for j in 0..nch {
                                    let wi = wrow + j * b.k;
                                    if wi >= data[br].w.len() {
                                        bad[j] = true;
                                    } else {
                                        dcol[j] = data[br].w[wi].mul_add(gv, dcol[j]);
                                    }
                                }
                            };
                        if let Some(tb) = &tables {
                            let ti = tp - tb.lo;
                            let mut ois = Vec::new();
                            for w in 0..tb.nw {
                                if tb.bad[ti * tb.nw + w] {
                                    bad[ix] = [true; DX_CPT];
                                }
                                let mut word = tb.mask[ti * tb.nw + w];
                                while word != 0 {
                                    ois.push(w * DX_WORD + word.trailing_zeros() as usize);
                                    word &= word - 1;
                                }
                            }
                            if v.reverse_o {
                                ois.reverse();
                            }
                            for oi in ois {
                                hit(oi, &mut dcol, &mut bad[ix]);
                            }
                        } else {
                            for blk in 0..b.blocks {
                                let bi =
                                    b.bits_off + (n_i * b.blocks + blk) * b.words_per_row + tp / 32;
                                if bi >= bits.len() {
                                    bad[ix] = [true; DX_CPT];
                                    continue;
                                }
                                if !v.skip_bits && (bits[bi] >> (tp % 32)) & 1 == 0 {
                                    continue;
                                }
                                let o_lo = blk * 64;
                                let o_hi = b.o.min(o_lo + 64);
                                let range: Vec<usize> = if v.reverse_o {
                                    (o_lo..o_hi).rev().collect()
                                } else {
                                    (o_lo..o_hi).collect()
                                };
                                for oi in range {
                                    let ai = n_i * sum_o + b.col_off + oi;
                                    let gi = n_i * b.o + oi;
                                    if ai >= info.len() || gi >= data[br].g.len() {
                                        bad[ix] = [true; DX_CPT];
                                        continue;
                                    }
                                    let a = info[ai] as i32;
                                    if a != tp as i32 {
                                        if a < -1 || a >= b.t_out as i32 {
                                            bad[ix] = [true; DX_CPT];
                                        }
                                        continue;
                                    }
                                    hit(oi, &mut dcol, &mut bad[ix]);
                                }
                            }
                        }
                        for j in 0..DX_CPT {
                            acc[j] = soft_f64::add_f64_bits(
                                acc[j],
                                soft_f64::widen_f32_bits(dcol[j].to_bits()),
                            );
                        }
                    }
                    let d: [u32; DX_CPT] =
                        std::array::from_fn(|j| soft_f64::narrow_f64_bits(acc[j]));
                    // シェーダと同じく、4 チャネルとも両項が条件を満たすときだけネイティブ加算（そうでなければ 4 本とも binary64 経由）。
                    let native = have
                        && (0..DX_CPT)
                            .all(|j| merge_native_ok(cur[ix][j]) && merge_native_ok(d[j]));
                    for j in 0..DX_CPT {
                        cur[ix][j] = if native {
                            merge_add_native(cur[ix][j], d[j])
                        } else if have {
                            combine_f32_bits(cur[ix][j], d[j])
                        } else {
                            d[j]
                        };
                    }
                }
                have = true;
            }
            for (ix, item) in items.iter().enumerate() {
                let Some(&(s, c0)) = item.as_ref() else {
                    continue;
                };
                for j in 0..DX_CPT.min(c - c0) {
                    let di = (n_i * t + s) * c + c0 + j;
                    if bad[ix][j] {
                        status = 1;
                    }
                    if di < p.dx_len {
                        dx[dx_off + di] =
                            f32::from_bits(if bad[ix][j] { QNAN } else { cur[ix][j] });
                    } else {
                        status = 1;
                    }
                }
            }
        }
        status
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn val(&mut self) -> f32 {
            let v = (self.next() % 2001) as f32 / 1000.0 - 1.0;
            if v.abs() < 0.05 { 0.0 } else { v }
        }
    }

    #[derive(Clone)]
    struct BranchSpec {
        o: usize,
        k: usize,
        pad: usize,
        dw: bool,
        db: bool,
    }

    #[derive(Clone)]
    struct Case {
        n: usize,
        c: usize,
        t: usize,
        v: usize,
        branches: Vec<BranchSpec>,
        order: Vec<usize>,
        seed: u64,
        /// NaN・inf・-0・非正規化数を g と表へ混ぜる（w は有限のまま）。
        specials: bool,
        /// arg の -1（当たりなし）の確率（%）。
        no_hit_pct: u32,
    }

    fn br(o: usize, k: usize, pad: usize) -> BranchSpec {
        BranchSpec {
            o,
            k,
            pad,
            dw: true,
            db: true,
        }
    }

    fn case(branches: Vec<BranchSpec>, order: Vec<usize>, seed: u64) -> Case {
        Case {
            n: 5,
            c: 5,
            t: 13,
            v: 9,
            branches,
            order,
            seed,
            specials: false,
            no_hit_pct: 25,
        }
    }

    struct Built {
        plan: MultiBackwardPlan,
        ids: Vec<f32>,
        table: Vec<f32>,
        info: Vec<u32>,
        bits: Vec<u32>,
        data: Vec<BranchData>,
        grad_cap: usize,
        dx_off: usize,
        dx_cap: usize,
    }

    const SPECIALS: [f32; 7] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        1e-40,
        -1e-40,
        3.0e38,
    ];

    fn build(cs: &Case) -> Built {
        let mut rng = Lcg(cs.seed);
        let ids_shape = [cs.n, cs.t];
        let table_shape = [cs.v, cs.c];
        let ids: Vec<f32> = (0..cs.n * cs.t)
            .map(|_| (rng.next() as usize % cs.v) as f32)
            .collect();
        let mut table: Vec<f32> = (0..cs.v * cs.c).map(|_| rng.val()).collect();
        let w_shapes: Vec<[usize; 3]> = cs.branches.iter().map(|b| [b.o, cs.c, b.k]).collect();
        let g_shapes: Vec<[usize; 2]> = cs.branches.iter().map(|b| [cs.n, b.o]).collect();
        let mut cursor = 3usize;
        let mut offs = Vec::new();
        for (b, ws) in cs.branches.iter().zip(&w_shapes) {
            let dw = b.dw.then(|| {
                let o = cursor;
                cursor += ws[0] * ws[1] * ws[2];
                o
            });
            let db = b.db.then(|| {
                let o = cursor;
                cursor += b.o;
                o
            });
            offs.push((dw, db));
        }
        let grad_cap = cursor + 2;
        let dx_off = 5usize;
        let dx_cap = dx_off + cs.n * cs.t * cs.c + 3;
        let shapes: Vec<BackwardBranchShape<'_>> = cs
            .branches
            .iter()
            .enumerate()
            .map(|(i, b)| BackwardBranchShape {
                w: &w_shapes[i],
                g: &g_shapes[i],
                padding: b.pad,
                need: ConvPoolNeed {
                    dx: true,
                    dw: b.dw,
                    db: b.db,
                },
                dw_offset: offs[i].0,
                db_offset: offs[i].1,
            })
            .collect();
        let t_outs: Vec<usize> = cs
            .branches
            .iter()
            .map(|b| cs.t + 2 * b.pad + 1 - b.k)
            .collect();
        let layout = multi_forward_layout(
            cs.n,
            &cs.branches
                .iter()
                .zip(&t_outs)
                .map(|(b, &to)| (b.o, to))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let plan = plan_multi_backward(&BackwardInputs {
            ids_shape: &ids_shape,
            table_shape: &table_shape,
            info_numel: layout.info_len,
            bits_numel: layout.bits_len,
            branches: &shapes,
            merge_order: &cs.order,
            grad_cap,
            dx_offset: dx_off,
            dx_cap,
            max_threads: 1024,
        })
        .unwrap();
        // arg（info 面 0）と当たり表。
        let mut info = vec![0xDEAD_BEEFu32; layout.info_len];
        let mut bits = vec![0u32; layout.bits_len];
        for (bi, b) in plan.branches.iter().enumerate() {
            for n_i in 0..cs.n {
                for oi in 0..b.o {
                    let a: i32 = if rng.next() % 100 < cs.no_hit_pct {
                        -1
                    } else {
                        (rng.next() as usize % b.t_out) as i32
                    };
                    info[n_i * layout.sum_o + b.col_off + oi] = a as u32;
                    if a >= 0 {
                        let (blk, tp) = (oi / 64, a as usize);
                        bits[b.bits_off + (n_i * b.blocks + blk) * b.words_per_row + tp / 32] |=
                            1 << (tp % 32);
                    }
                }
            }
            let _ = bi;
        }
        let mut data: Vec<BranchData> = plan
            .branches
            .iter()
            .map(|b| BranchData {
                w: (0..b.w_len).map(|_| rng.val()).collect(),
                g: (0..b.g_len).map(|_| rng.val()).collect(),
            })
            .collect();
        if cs.specials {
            let inject = |v: &mut Vec<f32>, finite_only: bool, rng: &mut Lcg| {
                for x in v.iter_mut() {
                    if rng.next().is_multiple_of(11) {
                        let s = SPECIALS[rng.next() as usize % SPECIALS.len()];
                        if !finite_only || s.is_finite() {
                            *x = s;
                        }
                    }
                }
            };
            inject(&mut table, false, &mut rng);
            for d in &mut data {
                inject(&mut d.g, false, &mut rng);
                inject(&mut d.w, true, &mut rng);
            }
        }
        Built {
            plan,
            ids,
            table,
            info,
            bits,
            data,
            grad_cap,
            dx_off,
            dx_cap,
        }
    }

    fn assert_same(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: 長さ");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "{what}[{i}]: {x:?} ({:#x}) != {y:?} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    /// 枝ごとの `sparse_backward_ref`（gather した x）を流し、dX を合流順にホストの f32 加算で重ねて `[N,T,C]` へ転置する。
    fn reference(b: &Built, order: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let p = &b.plan;
        let mut x = vec![0f32; p.n * p.c * p.t];
        for n_i in 0..p.n {
            for s in 0..p.t {
                let row = decode_id_model(b.ids[n_i * p.t + s].to_bits(), p.vocab as u32).unwrap()
                    as usize;
                for ci in 0..p.c {
                    x[(n_i * p.c + ci) * p.t + s] = b.table[row * p.c + ci];
                }
            }
        }
        let xt = Tensor::new(x, &[p.n, p.c, p.t]).unwrap();
        let mut grad = vec![SENTINEL; b.grad_cap];
        let mut dxs: Vec<Vec<f32>> = Vec::new();
        for (bi, bp) in p.branches.iter().enumerate() {
            let arg: Vec<i32> = (0..p.n * bp.o)
                .map(|i| b.info[(i / bp.o) * p.layout.sum_o + bp.col_off + i % bp.o] as i32)
                .collect();
            let w = Tensor::new(b.data[bi].w.clone(), &[bp.o, p.c, bp.k]).unwrap();
            let a = Tensor::new(arg, &[p.n, bp.o]).unwrap();
            let g = Tensor::new(b.data[bi].g.clone(), &[p.n, bp.o]).unwrap();
            let need = ConvPoolNeed {
                dx: true,
                dw: bp.dw_offset.is_some(),
                db: bp.db_offset.is_some(),
            };
            let r = sparse_backward_ref(&xt, &w, &a, &g, bp.pad, need).unwrap();
            if let (Some(off), Some(dw)) = (bp.dw_offset, r.dw) {
                grad[off..off + bp.w_len].copy_from_slice(dw.as_slice().unwrap());
            }
            if let (Some(off), Some(db)) = (bp.db_offset, r.db) {
                grad[off..off + bp.o].copy_from_slice(db.as_slice().unwrap());
            }
            dxs.push(r.dx.unwrap().as_slice().unwrap().to_vec());
        }
        let mut merged = dxs[order[0]].clone();
        for &bi in &order[1..] {
            for (m, d) in merged.iter_mut().zip(&dxs[bi]) {
                *m += *d;
            }
        }
        let mut dx = vec![SENTINEL; b.dx_cap];
        for n_i in 0..p.n {
            for ci in 0..p.c {
                for s in 0..p.t {
                    dx[b.dx_off + (n_i * p.t + s) * p.c + ci] = merged[(n_i * p.c + ci) * p.t + s];
                }
            }
        }
        (grad, dx)
    }

    fn run_model(b: &Built, order: Option<&[usize]>, v: Variant) -> (Vec<f32>, Vec<f32>, u32) {
        let mut p = b.plan.clone();
        if let Some(o) = order {
            p.merge_order = o.to_vec();
        }
        let mut grad = vec![SENTINEL; b.grad_cap];
        let mut dx = vec![SENTINEL; b.dx_cap];
        let st = model(
            &p, &b.ids, &b.table, &b.info, &b.bits, &b.data, &mut grad, &mut dx, b.dx_off, v,
        );
        (grad, dx, st)
    }

    fn check(cs: &Case) {
        let b = build(cs);
        let (rg, rdx) = reference(&b, &cs.order);
        let (mg, mdx, st) = run_model(&b, None, Variant::default());
        assert_eq!(st, 0, "status");
        assert_same(&mg, &rg, "grad");
        assert_same(&mdx, &rdx, "dx");
    }

    #[test]
    fn three_branches_match_reference() {
        let mut cs = case(
            vec![br(72, 3, 1), br(64, 5, 2), br(70, 7, 3)],
            vec![2, 1, 0],
            1,
        );
        cs.n = 4;
        check(&cs);
    }

    #[test]
    fn all_merge_orders_match_reference() {
        for (i, order) in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ]
        .iter()
        .enumerate()
        {
            let mut cs = case(
                vec![br(8, 3, 1), br(9, 5, 2), br(7, 7, 3)],
                order.to_vec(),
                20 + i as u64,
            );
            cs.n = 3;
            check(&cs);
        }
    }

    #[test]
    fn one_and_two_branches_match_reference() {
        check(&case(vec![br(10, 3, 1)], vec![0], 31));
        check(&case(vec![br(10, 3, 0), br(6, 5, 2)], vec![1, 0], 32));
    }

    #[test]
    fn need_variants_match_reference() {
        let mut b0 = br(9, 3, 1);
        b0.dw = false;
        let mut b1 = br(9, 5, 2);
        b1.db = false;
        let mut b2 = br(9, 3, 1);
        b2.dw = false;
        b2.db = false;
        check(&case(vec![b0, b1, b2], vec![1, 2, 0], 41));
    }

    #[test]
    fn block_edges_and_thin_time_match_reference() {
        // o が 64 の塊をまたぐ・t_out が 1・32・33 になる形（bits の語の境界）。
        for (t, k, pad) in [
            (5usize, 5usize, 0usize),
            (36, 5, 0),
            (37, 5, 0),
            (32, 1, 0),
            (33, 1, 0),
        ] {
            let mut cs = case(
                vec![br(65, k, pad), br(64, k, pad)],
                vec![0, 1],
                50 + t as u64,
            );
            cs.t = t;
            cs.n = 2;
            cs.c = 3;
            check(&cs);
        }
    }

    #[test]
    fn special_values_match_reference() {
        for seed in 0..4u64 {
            let mut cs = case(
                vec![br(9, 3, 1), br(8, 5, 2), br(10, 3, 0)],
                vec![2, 0, 1],
                60 + seed,
            );
            cs.specials = true;
            check(&cs);
        }
    }

    #[test]
    fn no_hits_give_positive_zero() {
        let mut cs = case(vec![br(9, 3, 1), br(8, 5, 2)], vec![0, 1], 70);
        cs.no_hit_pct = 100;
        check(&cs);
        let b = build(&cs);
        let (g, dx, _) = run_model(&b, None, Variant::default());
        for br in &b.plan.branches {
            let off = br.dw_offset.unwrap();
            assert!(g[off..off + br.w_len].iter().all(|v| v.to_bits() == 0));
        }
        assert!(
            dx[b.dx_off..b.dx_off + b.plan.dx_len]
                .iter()
                .all(|v| v.to_bits() == 0)
        );
    }

    #[test]
    fn table_edges_and_fallbacks_match_reference() {
        // 表の語（o の 32 本）の端数・表を使わない枝（o > DX_OMAX・k > DX_KMAX）・s の組をまたぐ時間長。
        for (i, os) in [[8usize, 40, 72], [104, 31, 33], [DX_OMAX + 1, 8, 32]]
            .iter()
            .enumerate()
        {
            let mut cs = case(
                vec![br(os[0], 3, 1), br(os[1], 5, 2), br(os[2], 3, 0)],
                vec![1, 2, 0],
                120 + i as u64,
            );
            cs.n = 3;
            cs.t = 41;
            cs.c = 6;
            check(&cs);
        }
        let mut cs = case(
            vec![br(8, DX_KMAX + 2, 5), br(9, DX_KMAX, 4), br(8, 3, 1)],
            vec![0, 2, 1],
            130,
        );
        cs.n = 2;
        cs.t = 40;
        cs.c = 3;
        check(&cs);
        // 表の境界: o = DX_OMAX・k = DX_KMAX は表を使い（語数 8・tp 24 個で満杯）、k = DX_KMAX + 1 は走査へ回る。
        for (i, k) in [DX_KMAX, DX_KMAX + 1].into_iter().enumerate() {
            let mut cs = case(
                vec![br(DX_OMAX, k, k / 2), br(DX_OMAX, 3, 1), br(8, 3, 1)],
                vec![2, 0, 1],
                150 + i as u64,
            );
            cs.n = 2;
            cs.c = 8;
            cs.t = 45;
            check(&cs);
        }
        // s の組 × チャネル組がスレッド数に満たない（c = 100 は 25 組 × st = 10 で 250 スレッド）。
        let mut cs = case(
            vec![br(8, 4, 2), br(40, 2, 1), br(72, 3, 1)],
            vec![0, 2, 1],
            160,
        );
        cs.n = 2;
        cs.c = 100;
        cs.t = 25;
        check(&cs);
        // チャネル組が 1 つの threadgroup に収まらない（c > 4 * THREADS）。
        let mut cs = case(vec![br(8, 3, 1), br(5, 3, 1)], vec![0, 1], 140);
        cs.n = 2;
        cs.t = 20;
        cs.c = 4 * THREADS + 6;
        cs.v = 4;
        check(&cs);
    }

    #[test]
    fn full_batch_limit_matches_reference() {
        let mut cs = case(vec![br(4, 3, 1), br(3, 5, 2)], vec![1, 0], 80);
        cs.n = DWT_MAX_N;
        cs.c = 2;
        cs.t = 6;
        check(&cs);
    }

    /// 相殺列 `[1, 2^60, -2^60, 1, 1]`（f64 でも順序で値が変わる） を n 方向（dW・db）と o 方向（dX の fma 連鎖）へ置く。
    fn cancellation_case() -> Case {
        let mut cs = case(vec![br(5, 1, 0)], vec![0], 90);
        cs.n = 5;
        cs.c = 1;
        cs.t = 3;
        cs.v = 2;
        cs.no_hit_pct = 0;
        cs
    }

    fn cancellation_built() -> Built {
        let cs = cancellation_case();
        let mut b = build(&cs);
        let series = [1.0, 2f32.powi(60), -(2f32.powi(60)), 1.0, 1.0];
        b.table = vec![1.0, 1.0];
        let bp = b.plan.branches[0];
        // 全 (n, o) が tp = 0 に当たる。g は (n, o) とも series（dW・db は n 方向、dX は o 方向に相殺列）。
        for n_i in 0..5 {
            for oi in 0..bp.o {
                b.info[n_i * b.plan.layout.sum_o + oi] = 0;
                b.data[0].g[n_i * bp.o + oi] = series[(n_i + oi) % 5];
            }
        }
        b.data[0].w = vec![1.0; bp.w_len];
        b.bits.iter_mut().for_each(|w| *w = 0);
        for n_i in 0..5 {
            b.bits[bp.bits_off + n_i * bp.words_per_row] = 1;
        }
        b
    }

    #[test]
    fn cancellation_series_matches_reference_and_controls_differ() {
        let b = cancellation_built();
        let (rg, rdx) = reference(&b, &[0]);
        let (mg, mdx, st) = run_model(&b, None, Variant::default());
        assert_eq!(st, 0);
        assert_same(&mg, &rg, "grad");
        assert_same(&mdx, &rdx, "dx");
        let differs =
            |a: &[f32], r: &[f32]| a.iter().zip(r).any(|(x, y)| x.to_bits() != y.to_bits());
        let (g, _, _) = run_model(
            &b,
            None,
            Variant {
                reverse_n: true,
                ..Variant::default()
            },
        );
        assert!(differs(&g, &rg), "dW の n を逆順に足すと bit が変わる");
        let (_, dx, _) = run_model(
            &b,
            None,
            Variant {
                reverse_o: true,
                ..Variant::default()
            },
        );
        assert!(differs(&dx, &rdx), "o を降順に走査すると bit が変わる");
    }

    #[test]
    fn skipping_the_bits_filter_does_not_change_values() {
        // bits は当たりのない塊を飛ばす最適化で、値は変えない（全塊を走査しても a != tp で飛ばされる）。
        let cs = case(vec![br(70, 3, 1), br(9, 5, 2)], vec![1, 0], 95);
        let b = build(&cs);
        let (g0, d0, _) = run_model(&b, None, Variant::default());
        let (g1, d1, _) = run_model(
            &b,
            None,
            Variant {
                skip_bits: true,
                ..Variant::default()
            },
        );
        assert_same(&g0, &g1, "grad");
        assert_same(&d0, &d1, "dx");
    }

    #[test]
    fn merge_order_changes_bits_on_random_data() {
        let cs = case(
            vec![br(9, 3, 1), br(9, 5, 2), br(9, 3, 0)],
            vec![0, 1, 2],
            96,
        );
        let b = build(&cs);
        let (_, d0, _) = run_model(&b, None, Variant::default());
        let (_, d1, _) = run_model(&b, Some(&[2, 1, 0]), Variant::default());
        assert!(
            d0.iter().zip(&d1).any(|(x, y)| x.to_bits() != y.to_bits()),
            "合流順の入れ替えで bit が変わる"
        );
    }

    #[test]
    fn combine_matches_host_f32_add() {
        let mut rng = Lcg(7);
        let specials: [u32; 12] = [
            0x0000_0000,
            0x8000_0000,
            0x0000_0001,
            0x8000_0001,
            0x007F_FFFF,
            0x807F_FFFF,
            0x7F7F_FFFF,
            0xFF7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_0000,
            0x0080_0000,
        ];
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &a in &specials {
            for &b in &specials {
                pairs.push((a, b));
            }
        }
        for _ in 0..20_000 {
            let (a, b) = (
                rng.next() ^ (rng.next() << 16),
                rng.next() ^ (rng.next() << 16),
            );
            pairs.push((a, b));
            // 近い指数・非正規化数どうし・相殺。
            let m = a & 0x807F_FFFF;
            pairs.push((m, b & 0x807F_FFFF));
            pairs.push((a, a ^ 0x8000_0000 ^ (b & 0xF)));
        }
        for (a, b) in pairs {
            let want = f32::from_bits(a) + f32::from_bits(b);
            let got = f32::from_bits(combine_f32_bits(a, b));
            assert!(
                want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()),
                "{a:#x} + {b:#x}: {want:?} != {got:?}"
            );
        }
    }

    #[test]
    fn invalid_ids_and_args_set_status_and_nan() {
        let cs = case(vec![br(9, 3, 1), br(8, 5, 2)], vec![0, 1], 100);
        let mut b = build(&cs);
        b.ids[3] = 99.0; // V = 9 を超える id。
        let (g, dx, st) = run_model(&b, None, Variant::default());
        assert_eq!(st, 1);
        assert!(g.iter().any(|v| v.is_nan()), "dW のどこかが NaN");
        let _ = dx;
        // 範囲外の arg。
        let mut b = build(&cs);
        b.info[0] = 1000;
        let (g, _, st) = run_model(&b, None, Variant::default());
        assert_eq!(st, 1);
        assert!(g.iter().any(|v| v.is_nan()));
        // info・bits が短い。
        let b = build(&cs);
        let mut p = b.plan.clone();
        p.merge_order = vec![0, 1];
        let mut grad = vec![SENTINEL; b.grad_cap];
        let mut dx = vec![SENTINEL; b.dx_cap];
        let st = model(
            &p,
            &b.ids,
            &b.table,
            &b.info[..4],
            &b.bits[..1],
            &b.data,
            &mut grad,
            &mut dx,
            b.dx_off,
            Variant::default(),
        );
        assert_eq!(st, 1);
    }

    #[test]
    fn invalid_arg_makes_dx_nan_for_its_sample_only() {
        // bits が全 1 でも、不正な arg を持つ n の dX だけが NaN になる（表を使う枝・走査へ回る枝の両方）。
        for o in [9, DX_OMAX + 1] {
            let cs = case(vec![br(o, 3, 1), br(8, 5, 2)], vec![0, 1], 210);
            let mut b = build(&cs);
            b.bits.iter_mut().for_each(|w| *w = u32::MAX);
            b.info[0] = 1000;
            let (_, dx, st) = run_model(&b, None, Variant::default());
            assert_eq!(st, 1);
            let (t, c) = (b.plan.t, b.plan.c);
            for n_i in 0..b.plan.n {
                for v in &dx[b.dx_off + n_i * t * c..b.dx_off + (n_i + 1) * t * c] {
                    assert_eq!(v.is_nan(), n_i == 0, "o={o} n={n_i}");
                }
            }
        }
    }

    #[test]
    fn invalid_arg_sets_status_even_without_bits_or_dw_db() {
        // 全枝で dW・db が不要・bits がすべて 0 でも、不正な arg は status に残る。
        let mut b0 = br(9, 3, 1);
        b0.dw = false;
        b0.db = false;
        let mut b1 = br(8, 5, 2);
        b1.dw = false;
        b1.db = false;
        let cs = case(vec![b0, b1], vec![0, 1], 200);
        let mut b = build(&cs);
        b.bits.iter_mut().for_each(|w| *w = 0);
        b.info[0] = -2i32 as u32;
        let (_, _, st) = run_model(&b, None, Variant::default());
        assert_eq!(st, 1);
    }

    #[test]
    fn writes_stay_inside_the_declared_regions() {
        let cs = case(
            vec![br(9, 3, 1), br(8, 5, 2), br(7, 3, 0)],
            vec![1, 2, 0],
            110,
        );
        let b = build(&cs);
        let (g, dx, _) = run_model(&b, None, Variant::default());
        let mut touched = vec![false; b.grad_cap];
        for bp in &b.plan.branches {
            let (o1, o2) = (bp.dw_offset.unwrap(), bp.db_offset.unwrap());
            touched[o1..o1 + bp.w_len]
                .iter_mut()
                .for_each(|t| *t = true);
            touched[o2..o2 + bp.o].iter_mut().for_each(|t| *t = true);
        }
        for (i, t) in touched.iter().enumerate() {
            assert!(*t || g[i] == SENTINEL, "grad[{i}] は区間の外");
        }
        assert!(touched.iter().filter(|t| **t).count() < b.grad_cap);
        assert!(dx[..b.dx_off].iter().all(|v| *v == SENTINEL));
        assert!(
            dx[b.dx_off + b.plan.dx_len..]
                .iter()
                .all(|v| *v == SENTINEL)
        );
        assert!(
            dx[b.dx_off..b.dx_off + b.plan.dx_len]
                .iter()
                .all(|v| *v != SENTINEL)
        );
    }

    // ---- 計画の検査 ----

    struct Plan {
        ids: Vec<usize>,
        table: Vec<usize>,
        w: Vec<Vec<usize>>,
        g: Vec<Vec<usize>>,
        order: Vec<usize>,
    }

    fn base_plan() -> Plan {
        Plan {
            ids: vec![4, 10],
            table: vec![9, 3],
            w: vec![vec![8, 3, 3], vec![8, 3, 5]],
            g: vec![vec![4, 8], vec![4, 8]],
            order: vec![1, 0],
        }
    }

    fn try_plan(
        pl: &Plan,
        f: impl Fn(&mut Vec<BackwardBranchShape<'_>>, &mut BackwardInputs<'_>),
    ) -> Result<MultiBackwardPlan, BackendError> {
        let mut shapes: Vec<BackwardBranchShape<'_>> =
            pl.w.iter()
                .zip(&pl.g)
                .enumerate()
                .map(|(i, (w, g))| BackwardBranchShape {
                    w,
                    g,
                    padding: 1,
                    need: ConvPoolNeed {
                        dx: true,
                        dw: true,
                        db: true,
                    },
                    dw_offset: Some(i * 200),
                    db_offset: Some(i * 200 + 150),
                })
                .collect();
        let t_outs = [10 + 2 + 1 - 3, 10 + 2 + 1 - 5];
        let layout = multi_forward_layout(4, &[(8, t_outs[0]), (8, t_outs[1])]).unwrap();
        let mut inputs = BackwardInputs {
            ids_shape: &pl.ids,
            table_shape: &pl.table,
            info_numel: layout.info_len,
            bits_numel: layout.bits_len,
            branches: &[],
            merge_order: &pl.order,
            grad_cap: 1000,
            dx_offset: 0,
            dx_cap: 4 * 10 * 3,
            max_threads: 1024,
        };
        f(&mut shapes, &mut inputs);
        inputs.branches = &shapes;
        plan_multi_backward(&inputs)
    }

    #[test]
    fn plan_accepts_the_base_shape_and_orders_params() {
        let pl = base_plan();
        let p = try_plan(&pl, |_, _| {}).unwrap();
        assert_eq!(p.params_u32().len(), 2 * PARAM_STRIDE + 2);
        assert_eq!(&p.params_u32()[2 * PARAM_STRIDE..], &[1, 0]);
        let p0 = &p.params_u32()[..PARAM_STRIDE];
        assert_eq!(&p0[..6], &[8, 3, 1, 10, 72, 32]);
        let a = p.u32_args();
        assert_eq!(&a[..6], &[4, 3, 10, 9, 16, 2]);
        assert_eq!(a[10] as usize, p.params_u32().len());
        assert_eq!(a[11], 1000);
        assert_eq!(a[12] as usize, 4 * 10 * 3);
        // c = 3 は 1 組（gw = 1）・st = 16 の 1 組なので dX 役は N = 4 個。
        assert_eq!(p.grid(), 16 + 4);
    }

    #[test]
    fn plan_rejects_with_typed_errors() {
        let pl = base_plan();
        let unsup = |r: Result<MultiBackwardPlan, BackendError>| {
            matches!(r, Err(BackendError::Unsupported(_)))
        };
        let inval = |r: Result<MultiBackwardPlan, BackendError>| {
            matches!(r, Err(BackendError::InvalidArgument(_)))
        };
        let shape = |r: Result<MultiBackwardPlan, BackendError>| {
            matches!(r, Err(BackendError::ShapeMismatch(_)))
        };
        assert!(unsup(try_plan(&pl, |s, _| s[0].need.dx = false)));
        assert!(unsup(try_plan(&pl, |s, _| s.clear())));
        assert!(unsup(try_plan(&pl, |_, i| i.max_threads = 128)));
        // 書き込み終端が u32 に収まらない（grad_cap が u32::MAX を超えても事前に拒否する）。
        assert!(unsup(try_plan(&pl, |s, i| {
            i.grad_cap = u32::MAX as usize + 1000;
            s[0].dw_offset = Some(u32::MAX as usize - 10);
        })));
        assert!(inval(try_plan(&pl, |s, _| s[0].dw_offset = None)));
        assert!(inval(try_plan(&pl, |s, _| s[1].db_offset = Some(0))));
        assert!(inval(try_plan(&pl, |s, _| s[1].dw_offset = Some(10))));
        assert!(inval(try_plan(&pl, |_, i| i.grad_cap = 300)));
        assert!(inval(try_plan(&pl, |_, i| i.dx_cap = 119)));
        assert!(shape(try_plan(&pl, |_, i| i.info_numel += 1)));
        assert!(shape(try_plan(&pl, |_, i| i.bits_numel = 0)));
        assert!(shape(try_plan(&pl, |s, _| s[0].g = &[4, 7])));
        let bad_c = Plan {
            table: vec![9, 4],
            ..base_plan()
        };
        assert!(shape(try_plan(&bad_c, |_, _| {})));
        let bad_rank = Plan {
            ids: vec![4, 10, 1],
            ..base_plan()
        };
        assert!(shape(try_plan(&bad_rank, |_, _| {})));
        for order in [vec![0, 0], vec![0], vec![0, 2], vec![]] {
            let o = Plan {
                order,
                ..base_plan()
            };
            assert!(inval(try_plan(&o, |_, _| {})), "{:?}", o.order);
        }
        let small_n = Plan {
            ids: vec![1, 10],
            ..base_plan()
        };
        assert!(unsup(try_plan(&small_n, |_, _| {})));
        let big_n = Plan {
            ids: vec![DWT_MAX_N + 1, 10],
            ..base_plan()
        };
        assert!(unsup(try_plan(&big_n, |_, _| {})));
        let no_vocab = Plan {
            table: vec![0, 3],
            ..base_plan()
        };
        assert!(unsup(try_plan(&no_vocab, |_, _| {})));
    }

    /// シェーダの `rc3b_native_ok`（ビットで判定。浮動小数の比較は使わない）。
    fn merge_native_ok(b: u32) -> bool {
        let e = (b >> 23) & 0xFF;
        (b & 0x7FFF_FFFF) == 0 || (27..=254).contains(&e)
    }

    /// シェーダの `rc3b_add_native`。f32 加算はホストの IEEE 754 加算で代用する（GPU の加算が同じ値を返すことは実機テストで確かめる）。
    fn merge_add_native(a: u32, b: u32) -> u32 {
        if (a & 0x7FFF_FFFF) == 0 {
            return if (b & 0x7FFF_FFFF) == 0 { a & b } else { b };
        }
        if (b & 0x7FFF_FFFF) == 0 {
            return a;
        }
        (f32::from_bits(a) + f32::from_bits(b)).to_bits()
    }

    /// 合流（シェーダの dX 合流の 2 項版）: 条件が成り立つときだけネイティブ、そうでなければ soft-f64（今の経路）。
    fn merge_combine(a: u32, b: u32) -> u32 {
        if merge_native_ok(a) && merge_native_ok(b) {
            merge_add_native(a, b)
        } else {
            combine_f32_bits(a, b)
        }
    }

    fn merge_pairs() -> Vec<(u32, u32)> {
        let mut rng = Lcg(11);
        // 指数部の境目（0・1・26・27・28・254・255）× 仮数の端 × 符号。
        let exps = [
            0u32, 1, 2, 26, 27, 28, 29, 100, 126, 127, 128, 253, 254, 255,
        ];
        let mants = [0u32, 1, 2, 0x40_0000, 0x7F_FFFE, 0x7F_FFFF];
        let mut vals: Vec<u32> = Vec::new();
        for &e in &exps {
            for &m in &mants {
                for s in [0u32, 0x8000_0000] {
                    vals.push(s | (e << 23) | m);
                }
            }
        }
        let mut pairs = Vec::new();
        for &a in &vals {
            for &b in &vals {
                pairs.push((a, b));
            }
        }
        for _ in 0..200_000 {
            // 指数部を 20〜36 に寄せたランダム（境目の前後で桁落ち・繰り上がり・相殺を起こす）。
            let mk = |r: &mut Lcg| {
                let e = 20 + (r.next() % 17);
                ((r.next() & 1) << 31) | (e << 23) | (r.next() & 0x7F_FFFF)
            };
            let a = mk(&mut rng);
            let b = mk(&mut rng);
            pairs.push((a, b));
            // 相殺（a と ほぼ逆符号で同じ大きさ）。
            pairs.push((a, a ^ 0x8000_0000 ^ (b & 0x7)));
            pairs.push((a, a ^ 0x8000_0000));
        }
        // overflow の境目: FLT_MAX + 2^103（tie で inf）・その 1 ulp 手前・同符号の最大どうし。
        let max = f32::MAX.to_bits();
        for add in [
            2f32.powi(103).to_bits(),
            (2f32.powi(103) * (1.0 - f32::EPSILON)).to_bits(),
            max,
            2f32.powi(104).to_bits(),
        ] {
            pairs.push((max, add));
            pairs.push((max | 0x8000_0000, add | 0x8000_0000));
            pairs.push((max, add | 0x8000_0000));
        }
        pairs
    }

    #[test]
    fn merge_combine_matches_soft_combine_bitwise() {
        let (mut native, mut soft, mut zero_pairs) = (0usize, 0usize, 0usize);
        for (a, b) in merge_pairs() {
            let want = combine_f32_bits(a, b);
            let got = merge_combine(a, b);
            assert_eq!(want, got, "{a:#010x} + {b:#010x}");
            if merge_native_ok(a) && merge_native_ok(b) {
                native += 1;
                if (a | b) & 0x7FFF_FFFF == 0 || a & 0x7FFF_FFFF == 0 || b & 0x7FFF_FFFF == 0 {
                    zero_pairs += 1;
                }
            } else {
                soft += 1;
            }
        }
        // 速い経路・戻る経路・ゼロを含む対のどれも空振りしていない。
        assert!(
            native > 0 && soft > 0 && zero_pairs > 0,
            "{native} {soft} {zero_pairs}"
        );
    }

    #[test]
    fn merge_zero_signs_follow_ieee() {
        let (pz, nz) = (0u32, 0x8000_0000u32);
        assert_eq!(merge_combine(pz, pz), pz);
        assert_eq!(merge_combine(pz, nz), pz);
        assert_eq!(merge_combine(nz, pz), pz);
        assert_eq!(merge_combine(nz, nz), nz);
        // 桁落ちで 0 になる和は +0。
        let x = (30u32 << 23) | 0x12345;
        assert_eq!(merge_combine(x, x | 0x8000_0000), pz);
        assert_eq!(merge_combine(x | 0x8000_0000, x), pz);
    }

    #[test]
    fn merge_predicate_boundaries() {
        let at = |e: u32| e << 23;
        assert!(!merge_native_ok(at(26) | 1));
        assert!(merge_native_ok(at(27)));
        assert!(merge_native_ok(at(28)));
        assert!(merge_native_ok(at(254) | 0x7F_FFFF));
        assert!(!merge_native_ok(at(255)));
        assert!(!merge_native_ok(at(255) | 1));
        assert!(!merge_native_ok(1)); // 非正規化数
        assert!(merge_native_ok(0) && merge_native_ok(0x8000_0000));
    }

    #[test]
    fn constants_match_shader() {
        let src = include_str!("shaders/replay_c3_backward.metal");
        assert!(src.contains(&format!("#define RC3B_PS {PARAM_STRIDE}u")));
        assert!(src.contains(&format!("#define RC3B_DX_CPT {DX_CPT}u")));
        assert!(src.contains(&format!("#define RC3B_MAX_N {DWT_MAX_N}u")));
        assert!(src.contains("#define RC3B_BLOCK 64u"));
        for (name, v) in [
            ("RC3B_THREADS", THREADS),
            ("RC3B_ST_MAX", DX_ST_MAX),
            ("RC3B_OMAX", DX_OMAX),
            ("RC3B_KMAX", DX_KMAX),
            ("RC3B_WORD", DX_WORD),
            ("RC3B_NWMAX", DX_OMAX / DX_WORD),
            ("RC3B_TPMAX", DX_ST_MAX + DX_KMAX - 1),
            ("RC3B_ROWCAP", DW_ROWCAP),
        ] {
            assert!(src.contains(&format!("#define {name} {v}u")), "{name}");
        }
        assert_eq!(
            64,
            fandhe_ai_tensor_core::replay_parts::MULTI_FORWARD_BITS_BLOCK
        );
    }
}
