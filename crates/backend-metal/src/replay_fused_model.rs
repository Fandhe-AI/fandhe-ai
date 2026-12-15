//! 融合 Op の順伝播・疎な逆伝播と embedding CSR の encode-only 部品（`replay_fused.rs`）の検査と計画。
//!
//! - 役割: 確保・encode より前に、形・区間・当たり表・CSR をホストで検査する。順序とエラー型は
//!   CPU 実装（`backend-cpu::ops_replay_parts`）に揃える。`objc2` に触れないので cfg なし（Linux CI で単体テストが回る）。
//! - 境界検査（REQ-8）: 区間は `checked_*` で算出する。カーネル側の境界検査と MSL は変えない。
//! - 当たり表: arg はデバイスにあり照合に待ちが要るため、arg との一致は検査しない（構造だけ検査する）。
//!   再生ループは待ち 1 の後にダウンロードした arg から表を作る。ずれた表はカーネルが quiet NaN にする。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::device::BackendError;

fn invalid(msg: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument(msg.into())
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn add(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_add(b).ok_or_else(overflow)
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

/// 検査する区間 `[offset, offset + len)`。`cap` はバッファの `numel` と確保実体の長さの小さいほう。
#[derive(Debug, Clone, Copy)]
pub struct Region {
    pub what: &'static str,
    pub offset: usize,
    pub len: usize,
    pub cap: usize,
}

/// すべての区間が `cap` に収まることを確かめる。違反は `InvalidArgument`（桁あふれは `ShapeMismatch`）。
pub fn check_regions(regions: &[Region]) -> Result<(), BackendError> {
    for r in regions {
        let end = add(r.offset, r.len)?;
        if end > r.cap {
            return Err(invalid(format!(
                "{}: region [{}, {end}) exceeds buffer length {}",
                r.what, r.offset, r.cap
            )));
        }
    }
    Ok(())
}

/// `N * O`（pooled・arg の要素数）。
pub fn forward_out_len(n: usize, o: usize) -> Result<usize, BackendError> {
    mul(n, o)
}

/// 逆伝播の形検査（`x [N,C,T]`・`w [O,C,k]`・`arg`・`g` は `[N,O]`）。
pub fn check_backward_shapes(
    x: &[usize],
    w: &[usize],
    arg: &[usize],
    g: &[usize],
) -> Result<(), BackendError> {
    if x.len() != 3 || w.len() != 3 || x[1] != w[1] {
        return Err(mismatch(x, w));
    }
    let no = [x[0], w[0]];
    if arg != no {
        return Err(mismatch(arg, &no));
    }
    if g != no {
        return Err(mismatch(g, &no));
    }
    Ok(())
}

/// `need` と offset・dX・当たり表の整合。`need` が全部 false は `Unsupported`。
pub fn check_backward_need(
    need: ConvPoolNeed,
    dw_offset: Option<usize>,
    db_offset: Option<usize>,
    has_dx: bool,
    has_hits: bool,
) -> Result<(), BackendError> {
    if !(need.dx || need.dw || need.db) {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_backward_tracked: need is all false".into(),
        ));
    }
    if need.dw != dw_offset.is_some()
        || need.db != db_offset.is_some()
        || need.dx != has_dx
        || need.dx != has_hits
    {
        return Err(invalid("need と offset・dx・dx_hits が整合しない"));
    }
    Ok(())
}

/// dW `[dw_off, +dw_len)` と db `[db_off, +o)` が同じ `grad` 内で重ならないこと。
pub fn check_dw_db_disjoint(
    dw_off: Option<usize>,
    dw_len: usize,
    db_off: Option<usize>,
    o: usize,
) -> Result<(), BackendError> {
    if let (Some(a), Some(b)) = (dw_off, db_off) {
        let (ae, be) = (add(a, dw_len)?, add(b, o)?);
        if dw_len > 0 && o > 0 && a < be && b < ae {
            return Err(invalid("dW と db の区間が重なる"));
        }
    }
    Ok(())
}

/// 当たり表（CSR）の構造検査。arg との一致は検査しない（モジュール冒頭参照）。
/// - `ptr_len`: `N * T_out + 1`。`ptr[0] == 0`・単調・末尾が `hit_o.len()`
/// - `hit_o`: 各値が `o` 未満で、行内は狭義昇順。長さは u32 に収まる
pub fn check_dx_hits(
    ptr: &[u32],
    hit_o: &[u32],
    ptr_len: usize,
    o: usize,
) -> Result<(), BackendError> {
    if ptr.len() != ptr_len {
        return Err(invalid("dx_hits の ptr の長さが N*T_out+1 と一致しない"));
    }
    if u32::try_from(hit_o.len()).is_err() {
        return Err(BackendError::Unsupported(
            "dx_hits の総当たり数が u32 に収まらない".into(),
        ));
    }
    if ptr.first() != Some(&0)
        || ptr.windows(2).any(|p| p[0] > p[1])
        || ptr.last().map(|&e| e as usize) != Some(hit_o.len())
    {
        return Err(invalid(
            "dx_hits の ptr が不正（先頭 0・単調・末尾が hit_o の長さ）",
        ));
    }
    if hit_o.iter().any(|&h| h as usize >= o) {
        return Err(invalid("dx_hits の hit_o が範囲外"));
    }
    for p in ptr.windows(2) {
        let row = &hit_o[p[0] as usize..p[1] as usize];
        if row.windows(2).any(|q| q[0] >= q[1]) {
            return Err(invalid("dx_hits の行内で hit_o が狭義昇順でない"));
        }
    }
    Ok(())
}

/// 逆伝播で積むカーネルの選択（eager の `conv_pool_fused_backward::run` と同じ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackwardSelect {
    pub dx: bool,
    /// dW・db を出力チャネルごとの threadgroup で求める版（db は `need.db` のときだけ書く）。
    pub dwdb_tg: bool,
    /// dW を要素ごとに求める版（N が threadgroup memory に収まらないとき）。
    pub dw: bool,
    /// db 専用カーネル（`dwdb_tg` で済まなかったとき）。
    pub db: bool,
}

impl BackwardSelect {
    pub fn new(need: ConvPoolNeed, tg_fits: bool) -> Self {
        let dwdb_tg = tg_fits && need.dw;
        Self {
            dx: need.dx,
            dwdb_tg,
            dw: need.dw && !tg_fits,
            db: need.db && !dwdb_tg,
        }
    }
}

/// CSR 版 embedding 逆伝播の計画。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsrTrackedPlan {
    /// `V == 0` か `D == 0`。何も書かない。
    Noop,
    /// `N == 0`。`[V, D]` の範囲を +0 で上書きする。
    Fill {
        vocab: usize,
        dim: usize,
    },
    Launch {
        vocab: usize,
        dim: usize,
        n: usize,
    },
}

/// CSR 検査の入力。`g_cap`・`grad_cap` は `numel` と確保実体の長さの小さいほう。
#[derive(Debug, Clone, Copy)]
pub struct CsrTrackedInput<'a> {
    pub offsets: &'a [u32],
    pub perm: &'a [u32],
    pub g_shape: &'a [usize],
    pub g_offset: usize,
    pub g_cap: usize,
    pub num_embeddings: usize,
    pub padding_idx: Option<usize>,
    pub grad_offset: usize,
    pub grad_cap: usize,
}

/// CSR・形・区間を検査して計画を返す。`Launch` では `perm` が各行内で狭義昇順（`i` 昇順の加算順）であること、
/// Metal 固有の u32 上限も確かめる（超過は `Unsupported`）。
pub fn plan_csr_tracked(i: CsrTrackedInput<'_>) -> Result<CsrTrackedPlan, BackendError> {
    if i.g_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: i.g_shape.len(),
        }));
    }
    let (n, d) = (i.g_shape[0], i.g_shape[1]);
    let v = i.num_embeddings;
    if i.offsets.len() != add(v, 1)? || i.perm.len() != n {
        return Err(invalid("CSR の offsets／perm の長さが V+1／N と一致しない"));
    }
    if i.offsets.first() != Some(&0)
        || i.offsets.last().map(|&e| e as usize) != Some(n)
        || i.offsets.windows(2).any(|p| p[0] > p[1])
    {
        return Err(invalid("CSR の offsets が不正（先頭 0・単調・末尾 N）"));
    }
    if i.perm.iter().any(|&p| p as usize >= n) {
        return Err(invalid("CSR の perm が範囲外"));
    }
    for w in i.offsets.windows(2) {
        let row = &i.perm[w[0] as usize..w[1] as usize];
        if row.windows(2).any(|p| p[0] >= p[1]) {
            return Err(invalid("CSR の行内で perm が狭義昇順でない"));
        }
    }
    if i.padding_idx.is_some_and(|p| p >= v) {
        return Err(invalid("padding_idx が num_embeddings 以上"));
    }
    let (total, g_len) = (mul(v, d)?, mul(n, d)?);
    check_regions(&[
        Region {
            what: "embedding grad",
            offset: i.grad_offset,
            len: total,
            cap: i.grad_cap,
        },
        Region {
            what: "embedding g",
            offset: i.g_offset,
            len: g_len,
            cap: i.g_cap,
        },
    ])?;
    if total == 0 {
        return Ok(CsrTrackedPlan::Noop);
    }
    if n == 0 {
        return Ok(CsrTrackedPlan::Fill { vocab: v, dim: d });
    }
    let fits = |x: usize| u32::try_from(x).is_ok();
    if !(fits(v + 1) && fits(d) && fits(n) && fits(total) && fits(g_len)) {
        return Err(BackendError::Unsupported(
            "embedding_backward_csr_tracked: shape exceeds the Metal kernel u32 limit".into(),
        ));
    }
    Ok(CsrTrackedPlan::Launch {
        vocab: v,
        dim: d,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv_pool_fused_backward_model::{build_dx_hits, plan_fused_backward};
    use fandhe_ai_tensor_core::replay_ref::dx_hits_from_arg;

    const NEED_ALL: ConvPoolNeed = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };

    fn need(dx: bool, dw: bool, db: bool) -> ConvPoolNeed {
        ConvPoolNeed { dx, dw, db }
    }

    #[test]
    fn regions_accept_exact_fit_and_reject_overflow() {
        let r = |offset, len, cap| Region {
            what: "t",
            offset,
            len,
            cap,
        };
        assert!(check_regions(&[r(2, 3, 5), r(0, 0, 0)]).is_ok());
        assert!(matches!(
            check_regions(&[r(2, 4, 5)]),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            check_regions(&[r(usize::MAX, 1, 5)]),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            forward_out_len(usize::MAX, 2),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn backward_shapes_and_need() {
        let ok = check_backward_shapes(&[4, 3, 10], &[5, 3, 3], &[4, 5], &[4, 5]);
        assert!(ok.is_ok());
        for (x, w, a, g) in [
            (
                &[4usize, 3][..],
                &[5usize, 3, 3][..],
                &[4usize, 5][..],
                &[4usize, 5][..],
            ),
            (&[4, 3, 10], &[5, 2, 3], &[4, 5], &[4, 5]),
            (&[4, 3, 10], &[5, 3, 3], &[4, 6], &[4, 5]),
            (&[4, 3, 10], &[5, 3, 3], &[4, 5], &[5, 4]),
        ] {
            assert!(matches!(
                check_backward_shapes(x, w, a, g),
                Err(BackendError::ShapeMismatch(_))
            ));
        }
        assert!(matches!(
            check_backward_need(need(false, false, false), None, None, false, false),
            Err(BackendError::Unsupported(_))
        ));
        assert!(check_backward_need(NEED_ALL, Some(0), Some(9), true, true).is_ok());
        assert!(check_backward_need(need(false, true, false), Some(0), None, false, false).is_ok());
        for (n, dw, db, dx, h) in [
            (NEED_ALL, None, Some(9), true, true),
            (NEED_ALL, Some(0), None, true, true),
            (NEED_ALL, Some(0), Some(9), false, true),
            (NEED_ALL, Some(0), Some(9), true, false),
            (need(false, true, false), Some(0), Some(1), false, false),
        ] {
            assert!(matches!(
                check_backward_need(n, dw, db, dx, h),
                Err(BackendError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn dw_db_overlap() {
        assert!(check_dw_db_disjoint(Some(0), 10, Some(10), 4).is_ok());
        assert!(check_dw_db_disjoint(Some(10), 4, Some(0), 10).is_ok());
        assert!(check_dw_db_disjoint(Some(0), 10, Some(9), 4).is_err());
        assert!(check_dw_db_disjoint(Some(5), 3, Some(5), 1).is_err());
        assert!(check_dw_db_disjoint(None, 10, Some(0), 4).is_ok());
        assert!(check_dw_db_disjoint(Some(usize::MAX), 10, Some(0), 4).is_err());
    }

    #[test]
    fn dx_hits_structure() {
        // rows = 3、o = 4。行 0: [0, 2]、行 1: []、行 2: [3]。
        let (ptr, hit) = ([0u32, 2, 2, 3], [0u32, 2, 3]);
        assert!(check_dx_hits(&ptr, &hit, 4, 4).is_ok());
        assert!(check_dx_hits(&[0, 0, 0, 0], &[], 4, 4).is_ok());
        let bad: [(&[u32], &[u32], usize); 7] = [
            (&ptr, &hit, 5),
            (&[1, 2, 2, 3], &hit, 4),
            (&[0, 3, 2, 3], &hit, 4),
            (&[0, 2, 2, 2], &hit, 4),
            (&ptr, &[0, 2, 4], 4),
            (&ptr, &[2, 0, 3], 4),
            (&ptr, &[0, 0, 3], 4),
        ];
        for (p, h, len) in bad {
            assert!(check_dx_hits(p, h, len, 4).is_err(), "{p:?} {h:?}");
        }
    }

    #[test]
    fn built_hits_match_reference_and_pass_structure_check() {
        let (n, c, t, o, k, pad) = (6usize, 2usize, 9usize, 5usize, 3usize, 1usize);
        let plan = plan_fused_backward(&[n, c, t], &[o, c, k], pad).unwrap();
        let mut s = 12345u32;
        let arg: Vec<i32> = (0..n * o)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = (s >> 16) as usize % (plan.t_out + 1);
                if v == plan.t_out { -1 } else { v as i32 }
            })
            .collect();
        let mine = build_dx_hits(&plan, &arg).unwrap();
        let want = dx_hits_from_arg(&arg, n, o, plan.t_out).unwrap();
        assert_eq!(mine.ptr, want.ptr);
        assert_eq!(mine.hit_o, want.hit_o);
        assert!(check_dx_hits(&want.ptr, &want.hit_o, plan.ptr_len, o).is_ok());
        let all_closed = vec![-1i32; n * o];
        let h = build_dx_hits(&plan, &all_closed).unwrap();
        assert!(h.hit_o.is_empty());
        assert!(check_dx_hits(&h.ptr, &h.hit_o, plan.ptr_len, o).is_ok());
    }

    #[test]
    fn backward_select_table() {
        let sel = |n: ConvPoolNeed, fits| BackwardSelect::new(n, fits);
        let s = |dx, dwdb_tg, dw, db| BackwardSelect {
            dx,
            dwdb_tg,
            dw,
            db,
        };
        // N <= 256（tg が収まる）
        assert_eq!(
            sel(need(true, false, false), true),
            s(true, false, false, false)
        );
        assert_eq!(
            sel(need(false, true, false), true),
            s(false, true, false, false)
        );
        assert_eq!(
            sel(need(false, false, true), true),
            s(false, false, false, true)
        );
        assert_eq!(
            sel(need(false, true, true), true),
            s(false, true, false, false)
        );
        assert_eq!(sel(NEED_ALL, true), s(true, true, false, false));
        // N > 256
        assert_eq!(
            sel(need(false, true, false), false),
            s(false, false, true, false)
        );
        assert_eq!(
            sel(need(false, false, true), false),
            s(false, false, false, true)
        );
        assert_eq!(
            sel(need(false, true, true), false),
            s(false, false, true, true)
        );
        assert_eq!(sel(NEED_ALL, false), s(true, false, true, true));
        // 境界は plan の `dwdb_tg_fits`（N <= 256）。
        let at = |n| {
            plan_fused_backward(&[n, 1, 4], &[1, 1, 1], 0)
                .unwrap()
                .dwdb_tg_fits()
        };
        assert!(at(256) && !at(257));
    }

    fn csr<'a>(
        offsets: &'a [u32],
        perm: &'a [u32],
        g_shape: &'a [usize],
        v: usize,
    ) -> CsrTrackedInput<'a> {
        CsrTrackedInput {
            offsets,
            perm,
            g_shape,
            g_offset: 0,
            g_cap: usize::MAX,
            num_embeddings: v,
            padding_idx: None,
            grad_offset: 0,
            grad_cap: usize::MAX,
        }
    }

    #[test]
    fn csr_plan_variants() {
        // V = 3、N = 4、D = 2。ids = [1, 0, 1, 2]。
        let (offsets, perm) = ([0u32, 1, 3, 4], [1u32, 0, 2, 3]);
        let shape = [4usize, 2];
        assert_eq!(
            plan_csr_tracked(csr(&offsets, &perm, &shape, 3)).unwrap(),
            CsrTrackedPlan::Launch {
                vocab: 3,
                dim: 2,
                n: 4
            }
        );
        let mut i = csr(&offsets, &perm, &shape, 3);
        i.padding_idx = Some(2);
        i.grad_offset = 5;
        i.grad_cap = 11;
        assert!(plan_csr_tracked(i).is_ok());
        i.grad_cap = 10;
        assert!(matches!(
            plan_csr_tracked(i),
            Err(BackendError::InvalidArgument(_))
        ));
        i.grad_cap = 11;
        i.padding_idx = Some(3);
        assert!(plan_csr_tracked(i).is_err());
        // N = 0 は Fill、V = 0 または D = 0 は Noop。
        assert_eq!(
            plan_csr_tracked(csr(&[0, 0, 0], &[], &[0, 2], 2)).unwrap(),
            CsrTrackedPlan::Fill { vocab: 2, dim: 2 }
        );
        assert_eq!(
            plan_csr_tracked(csr(&[0], &[], &[0, 2], 0)).unwrap(),
            CsrTrackedPlan::Noop
        );
        assert_eq!(
            plan_csr_tracked(csr(&[0, 2], &[0, 1], &[2, 0], 1)).unwrap(),
            CsrTrackedPlan::Noop
        );
    }

    #[test]
    fn csr_rejects_malformed() {
        let shape = [4usize, 2];
        let cases: [(&[u32], &[u32]); 7] = [
            (&[0, 1, 3], &[1, 0, 2, 3]),    // offsets の長さ
            (&[0, 1, 3, 4], &[1, 0, 2]),    // perm の長さ
            (&[1, 1, 3, 4], &[1, 0, 2, 3]), // 先頭が 0 でない
            (&[0, 3, 1, 4], &[1, 0, 2, 3]), // 非単調
            (&[0, 1, 3, 3], &[1, 0, 2, 3]), // 末尾が N でない
            (&[0, 1, 3, 4], &[1, 0, 2, 4]), // perm が範囲外
            (&[0, 1, 3, 4], &[1, 2, 0, 3]), // 行内が昇順でない
        ];
        for (o, p) in cases {
            assert!(
                plan_csr_tracked(csr(o, p, &shape, 3)).is_err(),
                "{o:?} {p:?}"
            );
        }
        assert!(matches!(
            plan_csr_tracked(csr(&[0, 1, 3, 4], &[1, 0, 2, 3], &[4], 3)),
            Err(BackendError::ShapeMismatch(_))
        ));
        let mut i = csr(&[0, 1, 3, 4], &[1, 0, 2, 3], &shape, 3);
        i.g_offset = 1;
        i.g_cap = 8;
        assert!(plan_csr_tracked(i).is_err());
        i.grad_offset = usize::MAX;
        i.g_offset = 0;
        assert!(plan_csr_tracked(i).is_err());
    }
}
