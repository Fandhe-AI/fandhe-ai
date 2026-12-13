//! 融合 Op の疎な逆伝播 dX・dW・db（`shaders/conv_pool_fused_backward.metal`。イシュー #5091・#5092）の
//! 起動計画・dX の当たり表（CSR）と、カーネルの逐語ホストモデル。
//!
//! GPU 非依存の純関数（Linux CI で単体テストが回る）。モデルはシェーダの添字・分岐を写し、dW・db の加算と
//! dX の kw 方向の加算は `soft_f64`、dX の o 方向の連鎖は f32 の `fma` で行う。正解は `conv_pool_ref::sparse_backward_ref`（等級 1: eager 合成と bit 一致）。
//! 形・`arg` の範囲の検査は呼び出し元が `sparse_backward_ref` で済ませ、本計画は起動に要る桁あふれと
//! 空の形だけを見る。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::device::BackendError;

#[cfg(test)]
use crate::soft_f64;

/// 検査済みの起動計画。全フィールドは `i32::MAX` 以下（シェーダの `uint` 添字に収まる）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusedBackwardPlan {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub o: usize,
    pub k: usize,
    pub pad: usize,
    pub t_out: usize,
    pub x_len: usize,
    pub arg_len: usize,
    pub dw_len: usize,
    /// dX の当たり表の行数 `n * t_out + 1`。
    pub ptr_len: usize,
}

/// dX カーネルの 1 スレッドが受け持つチャネル数（シェーダの `DX_CPT` と一致させる）。
pub(crate) const DX_CPT: usize = 4;

/// dW・db の threadgroup 版カーネルが threadgroup memory に持てる N の上限（シェーダの `DWT_MAX_N` と一致させる）。
pub(crate) const DWT_MAX_N: usize = 256;

fn unsupported(why: &str) -> BackendError {
    BackendError::Unsupported(format!("conv1d_relu_add_max_backward(metal): {why}"))
}

fn u(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl FusedBackwardPlan {
    /// dW カーネルの `constant uint&`（index 4 から連番）。順序はシェーダの宣言と一致させる。
    pub(crate) fn dw_args(&self) -> [u32; 11] {
        [
            u(self.n),
            u(self.c),
            u(self.t),
            u(self.o),
            u(self.k),
            u(self.pad),
            u(self.t_out),
            u(self.x_len),
            u(self.arg_len),
            u(self.arg_len),
            u(self.dw_len),
        ]
    }

    /// dX カーネルのスレッド数 `n * ceil(c / DX_CPT) * t`（`x_len` 以下）。
    pub(crate) fn dx_threads(&self) -> usize {
        self.n * self.c.div_ceil(DX_CPT) * self.t
    }

    /// dX カーネルの `constant uint&`（index 5 から連番）。`hit_len` は当たり表 `hit_o` の実長。
    pub(crate) fn dx_args(&self, hit_len: usize) -> [u32; 12] {
        [
            u(self.n),
            u(self.c),
            u(self.t),
            u(self.o),
            u(self.k),
            u(self.pad),
            u(self.t_out),
            u(self.dw_len),
            u(self.arg_len),
            u(self.ptr_len),
            u(hit_len),
            u(self.x_len),
        ]
    }

    /// dW・db を threadgroup 版カーネルで求められるか（`arg`・`g` の列が threadgroup memory に収まる）。
    pub(crate) fn dwdb_tg_fits(&self) -> bool {
        self.n <= DWT_MAX_N
    }

    /// threadgroup 版カーネルの `constant uint&`（index 5 から連番）。`want_db` が偽なら db を書かない。
    pub(crate) fn dwdb_tg_args(&self, want_db: bool) -> [u32; 13] {
        [
            u(self.n),
            u(self.c),
            u(self.t),
            u(self.o),
            u(self.k),
            u(self.pad),
            u(self.t_out),
            u(self.x_len),
            u(self.arg_len),
            u(self.arg_len),
            u(self.dw_len),
            u(self.o),
            u32::from(want_db),
        ]
    }

    /// db カーネルの `constant uint&`（index 3 から連番）。
    pub(crate) fn db_args(&self) -> [u32; 6] {
        [
            u(self.n),
            u(self.o),
            u(self.t_out),
            u(self.arg_len),
            u(self.arg_len),
            u(self.o),
        ]
    }
}

/// 起動計画を作る（確保・コンテキスト取得より前に呼ぶ）。
/// - `x`: `[N, C, T]`、`w`: `[O, C, k]`。rank・C の整合は呼び出し元の検査済みを前提に再確認する
/// - `Unsupported`: 空の形、`i32` に収まらない大きさ（呼び出し元は参照核へ戻る）
pub(crate) fn plan_fused_backward(
    x_shape: &[usize],
    w_shape: &[usize],
    padding: usize,
) -> Result<FusedBackwardPlan, BackendError> {
    if x_shape.len() != 3 || w_shape.len() != 3 || x_shape[1] != w_shape[1] {
        return Err(unsupported("rank／C の不整合"));
    }
    let (n, c, t) = (x_shape[0], x_shape[1], x_shape[2]);
    let (o, k) = (w_shape[0], w_shape[2]);
    if [n, c, t, o, k].contains(&0) {
        return Err(unsupported("空の形"));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or_else(|| unsupported("T_out の算出が範囲外"))?;
    let prod = |xs: &[usize]| -> Option<usize> {
        let mut acc = 1usize;
        for &v in xs {
            acc = acc.checked_mul(v)?;
        }
        Some(acc)
    };
    let (x_len, arg_len, dw_len) = (prod(&[n, c, t]), prod(&[n, o]), prod(&[o, c, k]));
    let (Some(x_len), Some(arg_len), Some(dw_len)) = (x_len, arg_len, dw_len) else {
        return Err(unsupported("要素数の桁あふれ"));
    };
    let ptr_len = n
        .checked_mul(t_out)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| unsupported("要素数の桁あふれ"))?;
    let lim = i32::MAX as usize;
    let fits = [
        x_len, arg_len, dw_len, ptr_len, t_out, padding, t, k, n, c, o,
    ]
    .iter()
    .all(|&v| v <= lim)
        && t_out
            .checked_add(k)
            .and_then(|v| v.checked_add(padding))
            .is_some_and(|sum| sum < lim);
    if !fits {
        return Err(unsupported("i32 に収まらない大きさ"));
    }
    Ok(FusedBackwardPlan {
        n,
        c,
        t,
        o,
        k,
        pad: padding,
        t_out,
        x_len,
        arg_len,
        dw_len,
        ptr_len,
    })
}

/// dX の当たり表（CSR）。行 `n * t_out + tp` の区間 `ptr[r]..ptr[r + 1]` に、`arg[n, o] == tp` の o を昇順に並べる。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DxHits {
    pub ptr: Vec<u32>,
    pub hit_o: Vec<u32>,
}

/// `arg`（`[N, O]`）から当たり表を作る（計数ソート。o の昇順は走査順で保証される）。`-1` は入れない。
/// - `Err`: 長さの不一致、`-1` と `[0, t_out)` 以外の値（添字で panic しない）
pub(crate) fn build_dx_hits(plan: &FusedBackwardPlan, arg: &[i32]) -> Result<DxHits, BackendError> {
    if arg.len() != plan.arg_len {
        return Err(unsupported("arg の長さの不一致"));
    }
    let mut ptr = vec![0u32; plan.ptr_len];
    let row = |n_i: usize, a: i32| -> Result<Option<usize>, BackendError> {
        match a {
            -1 => Ok(None),
            v if v >= 0 && (v as usize) < plan.t_out => Ok(Some(n_i * plan.t_out + v as usize)),
            _ => Err(unsupported("arg が範囲外")),
        }
    };
    for (i, &a) in arg.iter().enumerate() {
        if let Some(r) = row(i / plan.o, a)? {
            ptr[r + 1] += 1;
        }
    }
    for r in 0..plan.ptr_len - 1 {
        ptr[r + 1] += ptr[r];
    }
    let mut next = ptr.clone();
    let mut hit_o = vec![0u32; ptr[plan.ptr_len - 1] as usize];
    for (i, &a) in arg.iter().enumerate() {
        if let Some(r) = row(i / plan.o, a)? {
            hit_o[next[r] as usize] = u(i % plan.o);
            next[r] += 1;
        }
    }
    Ok(DxHits { ptr, hit_o })
}

#[cfg(test)]
const QNAN: u32 = 0x7FC0_0000;

#[cfg(test)]
/// `conv1d_relu_add_max_dw_f32` の逐語モデル（1 要素 = 1 スレッド）。
pub(crate) fn dw_model(plan: &FusedBackwardPlan, x: &[f32], arg: &[i32], g: &[f32]) -> Vec<f32> {
    let ck = plan.c * plan.k;
    (0..plan.dw_len)
        .map(|gid| {
            let (oi, rem) = (gid / ck, gid % ck);
            let (ci, kw) = (rem / plan.k, rem % plan.k);
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for n_i in 0..plan.n {
                let ai = n_i * plan.o + oi;
                if ai >= arg.len() || ai >= g.len() {
                    bad = true;
                    continue;
                }
                let tp = arg[ai];
                if tp == -1 {
                    continue;
                }
                if tp < 0 || tp as usize >= plan.t_out {
                    bad = true;
                    continue;
                }
                let i = tp as i64 + kw as i64 - plan.pad as i64;
                if i < 0 || i >= plan.t as i64 {
                    continue;
                }
                let xi = (n_i * plan.c + ci) * plan.t + i as usize;
                if xi >= x.len() {
                    bad = true;
                    continue;
                }
                let term = g[ai] * x[xi];
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(term.to_bits()));
            }
            f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            })
        })
        .collect()
}

#[cfg(test)]
/// dX カーネルのスレッド `gid` が書く dX の添字（シェーダの添字計算の逐語モデル）。
pub(crate) fn dx_thread_outputs(plan: &FusedBackwardPlan, gid: usize) -> Vec<usize> {
    let groups = plan.c.div_ceil(DX_CPT);
    let s = gid % plan.t;
    let rest = gid / plan.t;
    let (c0, n_i) = ((rest % groups) * DX_CPT, rest / groups);
    (0..DX_CPT.min(plan.c - c0))
        .map(|j| (n_i * plan.c + c0 + j) * plan.t + s)
        .collect()
}

#[cfg(test)]
/// `conv1d_relu_add_max_dx_f32` の 1 要素分の逐語モデル（カーネルは `DX_CPT` チャネルを 1 スレッドで
/// 計算するが、各チャネルの演算列はこれと同じ）。`fma` は f32 の積和（o 方向の連鎖）で、
/// 実機の非正規化数の扱いを模すために差し替えられる。
pub(crate) fn dx_model(
    plan: &FusedBackwardPlan,
    w: &[f32],
    g: &[f32],
    hits: &DxHits,
    fma: fn(f32, f32, f32) -> f32,
) -> Vec<f32> {
    (0..plan.x_len)
        .map(|gid| {
            let s = gid % plan.t;
            let rest = gid / plan.t;
            let (ci, n_i) = (rest % plan.c, rest / plan.c);
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for kw in 0..plan.k {
                let tp = s as i64 + plan.pad as i64 - kw as i64;
                if tp < 0 || tp >= plan.t_out as i64 {
                    continue;
                }
                let pi = n_i * plan.t_out + tp as usize;
                if pi + 1 >= hits.ptr.len() {
                    bad = true;
                    continue;
                }
                let (begin, end) = (hits.ptr[pi] as usize, hits.ptr[pi + 1] as usize);
                if begin > end || end > hits.hit_o.len() {
                    bad = true;
                    continue;
                }
                let mut dcol = 0f32;
                for &oi in &hits.hit_o[begin..end] {
                    let oi = oi as usize;
                    let (wi, gi) = ((oi * plan.c + ci) * plan.k + kw, n_i * plan.o + oi);
                    if oi >= plan.o || wi >= w.len() || gi >= g.len() {
                        bad = true;
                        continue;
                    }
                    dcol = fma(w[wi], g[gi], dcol);
                }
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(dcol.to_bits()));
            }
            f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            })
        })
        .collect()
}

#[cfg(test)]
/// `conv1d_relu_add_max_dwdb_tg_f32` の逐語モデル。threadgroup memory へ読む段と、各出力要素の段を分けて模す。
pub(crate) fn dwdb_tg_model(
    plan: &FusedBackwardPlan,
    x: &[f32],
    arg: &[i32],
    g: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let nn = plan.n.min(DWT_MAX_N);
    let n_over = plan.n > DWT_MAX_N;
    let ck = plan.c * plan.k;
    let mut dw = vec![0f32; plan.dw_len];
    let mut db = vec![0f32; plan.o];
    for oi in 0..plan.o {
        let tg: Vec<(i32, f32)> = (0..nn)
            .map(|n_i| {
                let ai = n_i * plan.o + oi;
                if ai < arg.len() && ai < g.len() {
                    let a = arg[ai];
                    let ok = a == -1 || (a >= 0 && (a as usize) < plan.t_out);
                    (if ok { a } else { -2 }, g[ai])
                } else {
                    (-2, 0.0)
                }
            })
            .collect();
        for e in 0..=ck {
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = n_over;
            for (n_i, &(tp, gv)) in tg.iter().enumerate() {
                if tp == -1 {
                    continue;
                }
                if tp == -2 {
                    bad = true;
                    continue;
                }
                let term = if e < ck {
                    let (ci, kw) = (e / plan.k, e % plan.k);
                    let i = tp as i64 + kw as i64 - plan.pad as i64;
                    if i < 0 || i >= plan.t as i64 {
                        continue;
                    }
                    let xi = (n_i * plan.c + ci) * plan.t + i as usize;
                    if xi >= x.len() {
                        bad = true;
                        continue;
                    }
                    gv * x[xi]
                } else {
                    gv
                };
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(term.to_bits()));
            }
            let v = f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            });
            if e < ck {
                dw[oi * ck + e] = v;
            } else {
                db[oi] = v;
            }
        }
    }
    (dw, db)
}

#[cfg(test)]
/// `conv1d_relu_add_max_db_f32` の逐語モデル（1 チャネル = 1 スレッド）。
pub(crate) fn db_model(plan: &FusedBackwardPlan, arg: &[i32], g: &[f32]) -> Vec<f32> {
    (0..plan.o)
        .map(|oi| {
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for n_i in 0..plan.n {
                let ai = n_i * plan.o + oi;
                if ai >= arg.len() || ai >= g.len() {
                    bad = true;
                    continue;
                }
                let tp = arg[ai];
                if tp == -1 {
                    continue;
                }
                if tp < 0 || tp as usize >= plan.t_out {
                    bad = true;
                    continue;
                }
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(g[ai].to_bits()));
            }
            f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::Tensor;
    use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};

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

    fn same(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let ok = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
            assert!(ok, "{ctx}[{i}]: {x:?} != {y:?}");
        }
    }

    /// w は有限の乱数（呼び出し元の検査と同じく w は有限が前提）。
    fn rand_w(len: usize, tag: &str) -> Vec<f32> {
        let mut r = Lcg(97 + tag.len() as u64);
        (0..len).map(|_| r.val()).collect()
    }

    fn check(
        shape: (usize, usize, usize, usize, usize, usize),
        xs: Vec<f32>,
        arg: Vec<i32>,
        gs: Vec<f32>,
        tag: &str,
    ) {
        let (_, c, _, o, k, _) = shape;
        check_w(shape, xs, rand_w(o * c * k, tag), arg, gs, tag);
    }

    /// モデルを参照核と突き合わせる（dX・dW・db）。
    fn check_w(
        (n, c, t, o, k, pad): (usize, usize, usize, usize, usize, usize),
        xs: Vec<f32>,
        ws: Vec<f32>,
        arg: Vec<i32>,
        gs: Vec<f32>,
        tag: &str,
    ) -> Vec<f32> {
        let plan = plan_fused_backward(&[n, c, t], &[o, c, k], pad).unwrap();
        let x = Tensor::new(xs.clone(), &[n, c, t]).unwrap();
        let w = Tensor::new(ws.clone(), &[o, c, k]).unwrap();
        let a = Tensor::new(arg.clone(), &[n, o]).unwrap();
        let g = Tensor::new(gs.clone(), &[n, o]).unwrap();
        let need = ConvPoolNeed {
            dx: true,
            dw: true,
            db: true,
        };
        let r = sparse_backward_ref(&x, &w, &a, &g, pad, need).unwrap();
        let dw = r.dw.unwrap();
        let db = r.db.unwrap();
        same(
            &dw_model(&plan, &xs, &arg, &gs),
            dw.as_slice().unwrap(),
            tag,
        );
        same(&db_model(&plan, &arg, &gs), db.as_slice().unwrap(), tag);
        let (tdw, tdb) = dwdb_tg_model(&plan, &xs, &arg, &gs);
        same(&tdw, dw.as_slice().unwrap(), &format!("{tag} tg dW"));
        same(&tdb, db.as_slice().unwrap(), &format!("{tag} tg db"));
        let hits = build_dx_hits(&plan, &arg).unwrap();
        let dx = dx_model(&plan, &ws, &gs, &hits, f32::mul_add);
        same(&dx, r.dx.unwrap().as_slice().unwrap(), &format!("{tag} dX"));
        dx
    }

    fn random_case(shape: (usize, usize, usize, usize, usize, usize), seed: u64, tag: &str) {
        let (n, c, t, o, k, pad) = shape;
        let t_out = t + 2 * pad + 1 - k;
        let mut r = Lcg(seed);
        let xs: Vec<f32> = (0..n * c * t).map(|_| r.val()).collect();
        let gs: Vec<f32> = (0..n * o).map(|_| r.val()).collect();
        let arg: Vec<i32> = (0..n * o)
            .map(|_| {
                let v = r.next() as usize % (t_out + 1);
                if v == t_out { -1 } else { v as i32 }
            })
            .collect();
        check(shape, xs, arg, gs, tag);
    }

    #[test]
    fn random_shapes_match_reference() {
        for (i, s) in [
            (4, 3, 20, 5, 3, 1),
            (5, 2, 17, 4, 5, 2),
            (3, 4, 30, 6, 7, 3),
            (2, 1, 5, 3, 3, 0),
            (6, 2, 8, 3, 8, 6),
        ]
        .into_iter()
        .enumerate()
        {
            random_case(s, 11 + i as u64, &format!("random {s:?}"));
        }
    }

    #[test]
    fn all_minus_one_arg_gives_positive_zero() {
        let s = (3, 2, 9, 3, 3, 1);
        let (n, c, t, o, _, _) = s;
        let mut r = Lcg(5);
        let xs: Vec<f32> = (0..n * c * t).map(|_| r.val()).collect();
        let gs: Vec<f32> = (0..n * o).map(|_| r.val()).collect();
        check(s, xs, vec![-1; n * o], gs, "arg 全部 -1");
    }

    #[test]
    fn cancellation_sequence_matches_reference() {
        // n 方向に [2^48, 2^24, 1, -2^48, -2^24] を並べる（x = 1 なので積は g そのもの）。
        let seq = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let n = seq.len();
        check(
            (n, 1, 1, 1, 1, 0),
            vec![1.0; n],
            vec![0; n],
            seq.to_vec(),
            "相殺列",
        );
    }

    #[test]
    fn negative_zero_nan_inf_match_reference() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for (tag, gs) in [
            ("-0 だけ", vec![-0.0f32, -0.0, -0.0]),
            ("inf と -inf", vec![inf, -inf, 1.0]),
            ("inf のみ", vec![inf, 1.0, 2.0]),
            ("NaN", vec![1.0, nan, 2.0]),
            ("積が inf", vec![f32::MAX, f32::MAX, 1.0]),
        ] {
            let xs = vec![if tag == "積が inf" { 4.0 } else { 1.0 }; 3];
            check((3, 1, 1, 1, 1, 0), xs, vec![0, 0, 0], gs, tag);
        }
        // x 側の NaN・-0。
        check(
            (3, 1, 2, 1, 1, 0),
            vec![nan, 1.0, -0.0, 1.0, 1.0, 1.0],
            vec![0, 1, 0],
            vec![1.0, 2.0, 3.0],
            "x の NaN・-0",
        );
    }

    #[test]
    fn c3_like_shapes_match_reference() {
        for k in [3usize, 5, 7] {
            random_case(
                (6, 8, 24, 8, k, k / 2),
                100 + k as u64,
                &format!("c3 k={k}"),
            );
        }
    }

    /// 検出力: n を逆順にした和・f32 で蓄積した和は、モデルと bit が一致しない列が存在する。
    #[test]
    fn negative_controls_detect_order_and_precision() {
        let terms = [1.0f32, 1.0, 2f32.powi(54), -(2f32.powi(54))];
        let fwd = |ts: &[f32]| {
            let mut acc = soft_f64::widen_f32_bits(0);
            for v in ts {
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(v.to_bits()));
            }
            soft_f64::narrow_f64_bits(acc)
        };
        let rev: Vec<f32> = terms.iter().rev().copied().collect();
        assert_ne!(fwd(&terms), fwd(&rev), "逆順が区別できない");

        let cancel = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let f32_sum = cancel.iter().fold(0f32, |a, &v| a + v);
        assert_ne!(fwd(&cancel), f32_sum.to_bits(), "f32 蓄積が区別できない");
    }

    /// kw 方向: 同じ s に別々の tp から [2^48, 2^24, 1, -2^48, -2^24] が当たる。f64 なら 1 が残る。
    #[test]
    fn dx_kw_cancellation_keeps_the_one() {
        let seq = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let (n, o, k) = (2usize, 5usize, 5usize);
        let mut ws = vec![7.0f32; o * k];
        for (kw, &v) in seq.iter().enumerate() {
            ws[(k - 1 - kw) * k + kw] = v;
        }
        let arg: Vec<i32> = (0..n * o).map(|i| (i % o) as i32).collect();
        let dx = check_w(
            (n, 1, 1, o, k, 4),
            vec![1.0; n],
            ws,
            arg,
            vec![1.0; n * o],
            "dX kw 相殺",
        );
        assert_eq!(dx[0], 1.0);
        let f32_sum = seq.iter().fold(0f32, |a, &v| a + v);
        assert_ne!(f32_sum, 1.0, "kw の f32 蓄積が区別できない");
    }

    /// o 方向: 同じ tp に複数の o が当たり、f32 の連鎖が o の順序に敏感になる。
    #[test]
    fn dx_o_chain_is_order_sensitive() {
        let seq = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let (n, o) = (2usize, 5usize);
        let plan = plan_fused_backward(&[n, 1, 1], &[o, 1, 1], 0).unwrap();
        let arg = vec![0i32; n * o];
        let g = vec![1.0f32; n * o];
        let dx = check_w(
            (n, 1, 1, o, 1, 0),
            vec![1.0; n],
            seq.to_vec(),
            arg.clone(),
            g.clone(),
            "dX o 連鎖",
        );
        let mut hits = build_dx_hits(&plan, &arg).unwrap();
        for r in 0..n {
            let (b, e) = (hits.ptr[r] as usize, hits.ptr[r + 1] as usize);
            hits.hit_o[b..e].reverse();
        }
        let rev = dx_model(&plan, &seq, &g, &hits, f32::mul_add);
        assert_ne!(dx[0].to_bits(), rev[0].to_bits(), "o の逆順が区別できない");
    }

    /// `fma` を積と加算に分けた版は、単一丸めの列と区別できる。
    #[test]
    fn dx_split_mul_add_is_distinguishable() {
        let e = 1.0 + 2f32.powi(-11);
        let h = 1.0 + 2f32.powi(-12);
        let (n, o) = (2usize, 2usize);
        let plan = plan_fused_backward(&[n, 1, 1], &[o, 1, 1], 0).unwrap();
        let ws = [-e, h];
        let g = vec![1.0, h, 1.0, h];
        let arg = vec![0i32; n * o];
        let dx = check_w(
            (n, 1, 1, o, 1, 0),
            vec![1.0; n],
            ws.to_vec(),
            arg.clone(),
            g.clone(),
            "dX fma",
        );
        let hits = build_dx_hits(&plan, &arg).unwrap();
        let split = dx_model(&plan, &ws, &g, &hits, |a, b, c| a * b + c);
        assert_ne!(dx[0].to_bits(), split[0].to_bits());
    }

    #[test]
    fn dx_special_values_match_reference() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for (tag, gs) in [
            ("dX -0", vec![-0.0f32, -0.0, -0.0, -0.0]),
            ("dX inf", vec![inf, -inf, 1.0, 2.0]),
            ("dX NaN", vec![1.0, nan, 2.0, 3.0]),
            ("dX 積が inf", vec![f32::MAX, f32::MAX, 1.0, 1.0]),
        ] {
            check(
                (2, 2, 3, 2, 3, 1),
                vec![1.0; 12],
                vec![0, 1, 2, -1],
                gs,
                tag,
            );
        }
    }

    /// 密な連鎖（g = 0 の項も足す eager の GEMM）と疎な連鎖は、FTZ の積和でも dX が bit 一致する。
    #[test]
    fn dx_dense_and_sparse_chains_agree_under_ftz() {
        fn ftz(v: f32) -> f32 {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        }
        fn fma_ftz(a: f32, b: f32, c: f32) -> f32 {
            ftz(ftz(a).mul_add(ftz(b), ftz(c)))
        }
        for (si, fma) in [f32::mul_add as fn(f32, f32, f32) -> f32, fma_ftz]
            .into_iter()
            .enumerate()
        {
            let (n, c, t, o, k, pad) = (3usize, 2usize, 9usize, 6usize, 3usize, 1usize);
            let t_out = t + 2 * pad + 1 - k;
            let plan = plan_fused_backward(&[n, c, t], &[o, c, k], pad).unwrap();
            let mut r = Lcg(300 + si as u64);
            let scale = |r: &mut Lcg| match r.next() % 4 {
                0 => r.val() * 1e-20,
                1 => r.val() * 1e-30,
                _ => r.val(),
            };
            let ws: Vec<f32> = (0..o * c * k).map(|_| scale(&mut r)).collect();
            let gs: Vec<f32> = (0..n * o).map(|_| scale(&mut r)).collect();
            let arg: Vec<i32> = (0..n * o)
                .map(|_| match r.next() as usize % (t_out + 1) {
                    v if v == t_out => -1,
                    v => v as i32,
                })
                .collect();
            let hits = build_dx_hits(&plan, &arg).unwrap();
            let sparse = dx_model(&plan, &ws, &gs, &hits, fma);
            for (gid, &sp) in sparse.iter().enumerate() {
                let s = gid % t;
                let (ci, n_i) = ((gid / t) % c, gid / t / c);
                let mut acc = soft_f64::widen_f32_bits(0);
                for kw in 0..k {
                    let tp = s as i64 + pad as i64 - kw as i64;
                    if tp < 0 || tp >= t_out as i64 {
                        continue;
                    }
                    let mut dcol = 0f32;
                    for oi in 0..o {
                        let gv = if arg[n_i * o + oi] == tp as i32 {
                            gs[n_i * o + oi]
                        } else {
                            0.0
                        };
                        dcol = fma(ws[(oi * c + ci) * k + kw], gv, dcol);
                    }
                    acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(dcol.to_bits()));
                }
                assert_eq!(
                    soft_f64::narrow_f64_bits(acc),
                    sp.to_bits(),
                    "ftz={si} gid={gid}"
                );
            }
        }
    }

    #[test]
    fn build_dx_hits_is_ascending_and_rejects_bad_input() {
        let plan = plan_fused_backward(&[2, 1, 4], &[3, 1, 2], 0).unwrap();
        assert_eq!(plan.t_out, 3);
        // n=0: o0→2, o1→-1, o2→2。n=1: o0→0, o1→0, o2→1。
        let h = build_dx_hits(&plan, &[2, -1, 2, 0, 0, 1]).unwrap();
        assert_eq!(h.ptr, vec![0, 0, 0, 2, 4, 5, 5]);
        assert_eq!(h.hit_o, vec![0, 2, 0, 1, 2]);
        for bad in [vec![3, 0, 0, 0, 0, 0], vec![-2, 0, 0, 0, 0, 0]] {
            assert!(matches!(
                build_dx_hits(&plan, &bad),
                Err(BackendError::Unsupported(_))
            ));
        }
        assert!(build_dx_hits(&plan, &[0; 5]).is_err());
        let none = build_dx_hits(&plan, &[-1; 6]).unwrap();
        assert!(none.hit_o.is_empty());
    }

    #[test]
    fn dx_cpt_matches_shader() {
        let src = include_str!("shaders/conv_pool_fused_backward.metal");
        let want = format!("constant constexpr uint DX_CPT = {DX_CPT}u;");
        assert_eq!(src.matches(want.as_str()).count(), 1, "{want}");
    }

    #[test]
    fn dx_threads_write_every_element_once() {
        for c in 1..=9 {
            for (n, t) in [(1, 1), (2, 5), (3, 7)] {
                let plan = plan_fused_backward(&[n, c, t], &[2, c, 3], 1).unwrap();
                assert!(plan.dx_threads() <= plan.x_len);
                let mut seen = vec![0u8; plan.x_len];
                for gid in 0..plan.dx_threads() {
                    for di in dx_thread_outputs(&plan, gid) {
                        seen[di] += 1;
                    }
                }
                assert!(seen.iter().all(|&v| v == 1), "c={c} n={n} t={t}");
            }
        }
    }

    #[test]
    fn dwt_max_n_matches_shader() {
        let src = include_str!("shaders/conv_pool_fused_backward.metal");
        let want = format!("constant constexpr uint DWT_MAX_N = {DWT_MAX_N}u;");
        assert_eq!(src.matches(want.as_str()).count(), 1, "{want}");
    }

    #[test]
    fn dwdb_tg_model_matches_per_element_models_on_bad_input() {
        let plan = plan_fused_backward(&[3, 2, 6], &[4, 2, 3], 1).unwrap();
        let mut r = Lcg(7);
        let xs: Vec<f32> = (0..plan.x_len).map(|_| r.val()).collect();
        let gs: Vec<f32> = (0..plan.arg_len).map(|_| r.val()).collect();
        for arg in [
            vec![0, -1, 2, 5, -1, -1, 3, 1, 4, 0, -1, 2],
            vec![0, -2, 2, 5, -1, 6, 3, 1, 4, 0, -7, 2],
        ] {
            let (tdw, tdb) = dwdb_tg_model(&plan, &xs, &arg, &gs);
            same(&tdw, &dw_model(&plan, &xs, &arg, &gs), "dW");
            same(&tdb, &db_model(&plan, &arg, &gs), "db");
            // 実長が足りない入力（ホスト検査済みで到達しない想定）も同じ出力になる。
            let (sdw, sdb) = dwdb_tg_model(&plan, &xs[..10], &arg[..7], &gs);
            same(
                &sdw,
                &dw_model(&plan, &xs[..10], &arg[..7], &gs),
                "short dW",
            );
            same(&sdb, &db_model(&plan, &arg[..7], &gs), "short db");
        }
    }

    #[test]
    fn dwdb_tg_fits_only_up_to_the_threadgroup_limit() {
        let fits = |n| {
            plan_fused_backward(&[n, 2, 6], &[4, 2, 3], 1)
                .unwrap()
                .dwdb_tg_fits()
        };
        assert!(fits(DWT_MAX_N));
        assert!(!fits(DWT_MAX_N + 1));
    }

    #[test]
    fn plan_rejects_empty_and_oversized() {
        assert!(matches!(
            plan_fused_backward(&[0, 2, 5], &[2, 2, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[0, 2, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[1 << 20, 1 << 8, 1 << 8], &[2, 1 << 8, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[2, 3, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[2, 2, 3], usize::MAX),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn u32_args_follow_shader_declaration_order() {
        let p = plan_fused_backward(&[4, 3, 20], &[5, 3, 7], 2).unwrap();
        assert_eq!(p.t_out, 18);
        assert_eq!(p.dw_args(), [4, 3, 20, 5, 7, 2, 18, 240, 20, 20, 105]);
        assert_eq!(p.db_args(), [4, 5, 18, 20, 20, 5]);
        assert_eq!(p.ptr_len, 73);
        assert_eq!(p.dx_args(9), [4, 3, 20, 5, 7, 2, 18, 105, 20, 73, 9, 240]);
    }
}
