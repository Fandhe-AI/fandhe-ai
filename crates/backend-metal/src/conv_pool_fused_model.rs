//! `conv1d → relu → マスク加算 → 時間軸 max` を 1 dispatch で求めるカーネル
//! （`shaders/conv_pool_fused.metal::conv1d_relu_add_max_f32`。イシュー #5090）の適格判定と起動引数。
//!
//! GPU 非依存の純関数。eager が統合 GEMM 経路を選ぶ形（`ConvForwardPlan::simdgroup`）と同じか、それより
//! 厳しい形だけを受理し、外れたら `Unsupported`／`ShapeMismatch` で呼び出し元（autodiff 層 A′）を eager へ
//! 戻す。テスト側にカーネルの添字式・K 順・t タイル・後段のホスト模型を持つ。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Activation, Conv2dParams, ShapeError};

use crate::conv_forward_model::{ConvSimdgroupGate, ViewSpec, plan_conv2d_forward_device};

/// threadgroup のスレッド数（8 simdgroup = 行 4 × 列 2）。
pub(crate) const TG_THREADS: usize = 256;
/// 1 threadgroup が受け持つ出力チャネル数（o）。
pub(crate) const BM: usize = 64;
/// 1 タイルが受け持つ時間位置の数（t）。
pub(crate) const BN: usize = 144;
/// K（`C * k`）の 1 塊の幅。
#[cfg(test)]
pub(crate) const BK: usize = 16;
/// 実行時に必要な simdgroup 幅。
pub(crate) const SIMD_WIDTH: usize = 32;

/// 実行時の条件（装置・切り替え 2 つ・パイプラインの性質）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusedGate {
    pub apple7: bool,
    /// `conv_simdgroup_runtime::enabled()`。
    pub simdgroup_enabled: bool,
    /// `conv_forward_resident_enabled()`。
    pub resident_enabled: bool,
    /// パイプラインの `threadExecutionWidth`。
    pub simd_width: usize,
    /// パイプラインの `maxTotalThreadsPerThreadgroup`。
    pub max_threads: usize,
}

/// 検査済みの起動計画。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusedPlan {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub o: usize,
    pub k: usize,
    pub pad: usize,
    pub t_out: usize,
    /// mask の o 軸（1 か `o`）。
    pub mask_o: usize,
    pub has_bias: bool,
    pub x_len: usize,
    pub w_len: usize,
    pub mask_len: usize,
}

impl FusedPlan {
    /// threadgroup 数（x = o のブロック、y = バッチ）。
    pub(crate) fn grid(&self) -> (usize, usize) {
        (self.o.div_ceil(BM), self.n)
    }

    /// シェーダの `constant uint&`（index 6 から連番）。順序は `shaders/conv_pool_fused.metal` の宣言と一致させる。
    /// 各値は [`plan_fused_forward`] が `i32::MAX` 以下を確認済みのため `u32` に収まる。
    pub(crate) fn u32_args(&self) -> [u32; 12] {
        let u = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        [
            u(self.n),
            u(self.c),
            u(self.t),
            u(self.o),
            u(self.k),
            u(self.pad),
            u(self.t_out),
            u(self.mask_o),
            u32::from(self.has_bias),
            u(self.x_len),
            u(self.w_len),
            u(self.mask_len),
        ]
    }
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

fn unsupported(why: &str) -> BackendError {
    BackendError::Unsupported(format!("conv1d_relu_add_max_forward(metal): {why}"))
}

/// 形・切り替え・装置を検査して起動計画を返す（確保・連続化・シェーダのコンパイルより前に呼ぶ）。
/// - `x`: `[N, C, T]`、`w`: `[O, C, k]`、`b`: `[O]`、`mask`: `[N, 1, T_out]` か `[N, O, T_out]`
/// - `ShapeMismatch`: rank・C・b・mask の形の不整合、`T_out < 1`
/// - `Unsupported`: N < 2、eager が統合 GEMM を選ばない形（O・C·k が 8 の倍数でない等）、切り替え OFF、
///   i32 に収まらない大きさ、パイプラインの性質が前提と違う
pub(crate) fn plan_fused_forward(
    x_shape: &[usize],
    w_shape: &[usize],
    b_shape: Option<&[usize]>,
    mask_shape: &[usize],
    padding: usize,
    gate: FusedGate,
) -> Result<FusedPlan, BackendError> {
    if x_shape.len() != 3 || w_shape.len() != 3 || x_shape[1] != w_shape[1] {
        return Err(mismatch(x_shape, w_shape));
    }
    let (n, c, t) = (x_shape[0], x_shape[1], x_shape[2]);
    let (o, k) = (w_shape[0], w_shape[2]);
    if let Some(bs) = b_shape
        && bs != [o]
    {
        return Err(mismatch(bs, &[o]));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p2| t.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_sub(k))
        .filter(|&v| v >= 1 && t >= 1 && k >= 1)
        .ok_or_else(|| mismatch(x_shape, w_shape))?;
    let mask_o = match mask_shape {
        [mn, 1, mt] if *mn == n && *mt == t_out => 1,
        [mn, mo, mt] if *mn == n && *mo == o && *mt == t_out => o,
        _ => return Err(mismatch(mask_shape, &[n, o, t_out])),
    };
    if n < 2 {
        return Err(unsupported("N < 2"));
    }

    let ov = |what: &str| unsupported(&format!("{what} が桁あふれする"));
    let x_len = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(t))
        .ok_or_else(|| ov("x の要素数"))?;
    let w_len = o
        .checked_mul(c)
        .and_then(|v| v.checked_mul(k))
        .ok_or_else(|| ov("w の要素数"))?;
    let mask_len = n
        .checked_mul(mask_o)
        .and_then(|v| v.checked_mul(t_out))
        .ok_or_else(|| ov("mask の要素数"))?;
    let out_len = n.checked_mul(o).ok_or_else(|| ov("出力の要素数"))?;
    let out_full = out_len.checked_mul(t_out).ok_or_else(|| ov("n*o*t_out"))?;
    let t_tail = t_out
        .checked_add(BN)
        .and_then(|v| v.checked_add(k))
        .and_then(|v| v.checked_add(padding))
        .ok_or_else(|| ov("t_out + 端数"))?;
    let lim = i32::MAX as usize;
    if [x_len, w_len, mask_len, out_len, out_full, t_tail, c, o, n]
        .iter()
        .any(|&v| v > lim)
    {
        return Err(unsupported("i32 添字に収まらない大きさ"));
    }
    if gate.simd_width != SIMD_WIDTH || gate.max_threads < TG_THREADS {
        return Err(unsupported(
            "パイプラインが simdgroup 幅 32・256 スレッドを満たさない",
        ));
    }
    if !gate.simdgroup_enabled || !gate.resident_enabled {
        return Err(unsupported(
            "eager が統合 GEMM 経路を選ばない（切り替え OFF）",
        ));
    }

    // eager の統合 GEMM 経路と同じ形の条件（`ConvForwardPlan::simdgroup`）を再利用する。
    let params = Conv2dParams::new([1, k], [1, 1], [0, padding], [1, 1], 1)?;
    let x4 = [n, c, 1, t];
    let w4 = [o, c, 1, k];
    let conv = plan_conv2d_forward_device(
        &x4,
        x_len,
        ViewSpec {
            shape: &w4,
            offset: 0,
            buf_len: w_len,
        },
        b_shape.map(|s| ViewSpec {
            shape: s,
            offset: 0,
            buf_len: o,
        }),
        &params,
        Activation::None,
    )?;
    let sg = conv.simdgroup(ConvSimdgroupGate {
        apple7: gate.apple7,
        enabled: gate.simdgroup_enabled,
    });
    if sg.is_none() {
        return Err(unsupported("eager が統合 GEMM 経路を選ばない形・装置"));
    }
    Ok(FusedPlan {
        n,
        c,
        t,
        o,
        k,
        pad: padding,
        t_out,
        mask_o,
        has_bias: b_shape.is_some(),
        x_len,
        w_len,
        mask_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK_GATE: FusedGate = FusedGate {
        apple7: true,
        simdgroup_enabled: true,
        resident_enabled: true,
        simd_width: 32,
        max_threads: 1024,
    };

    fn c3(
        n: usize,
        o: usize,
        c: usize,
        t: usize,
        k: usize,
        gate: FusedGate,
    ) -> Result<FusedPlan, BackendError> {
        let pad = k / 2;
        let t_out = t + 2 * pad + 1 - k;
        plan_fused_forward(
            &[n, c, t],
            &[o, c, k],
            Some(&[o]),
            &[n, 1, t_out],
            pad,
            gate,
        )
    }

    #[test]
    fn accepts_c3_shapes() {
        for k in [3, 5, 7] {
            let p = c3(64, 128, 64, 135, k, OK_GATE).unwrap();
            assert_eq!(p.t_out, 135);
            assert_eq!(p.mask_o, 1);
            assert_eq!(p.grid(), (2, 64));
            assert!(p.has_bias);
        }
        let p = plan_fused_forward(
            &[53, 64, 135],
            &[128, 64, 3],
            None,
            &[53, 128, 135],
            1,
            OK_GATE,
        )
        .unwrap();
        assert_eq!((p.mask_o, p.has_bias), (128, false));
    }

    #[test]
    fn rejects_shape_inconsistencies_as_shape_mismatch() {
        let bad = [
            plan_fused_forward(
                &[4, 64, 135, 1],
                &[128, 64, 3],
                None,
                &[4, 1, 135],
                1,
                OK_GATE,
            ),
            plan_fused_forward(&[4, 64, 135], &[128, 32, 3], None, &[4, 1, 135], 1, OK_GATE),
            plan_fused_forward(
                &[4, 64, 135],
                &[128, 64, 3],
                Some(&[127]),
                &[4, 1, 135],
                1,
                OK_GATE,
            ),
            plan_fused_forward(&[4, 64, 135], &[128, 64, 3], None, &[4, 1, 134], 1, OK_GATE),
            plan_fused_forward(&[4, 64, 135], &[128, 64, 3], None, &[4, 2, 135], 1, OK_GATE),
            // T_out < 1
            plan_fused_forward(&[4, 64, 1], &[128, 64, 3], None, &[4, 1, 1], 0, OK_GATE),
        ];
        for r in bad {
            assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        }
    }

    #[test]
    fn rejects_unsupported_as_unsupported() {
        let un = |r: Result<FusedPlan, BackendError>| {
            assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        };
        // N = 1・O % 8・C*k % 8
        un(c3(1, 128, 64, 135, 3, OK_GATE));
        un(c3(64, 12, 64, 135, 3, OK_GATE));
        un(c3(64, 128, 3, 135, 3, OK_GATE));
        // 装置・切り替え・パイプライン
        un(c3(
            64,
            128,
            64,
            135,
            3,
            FusedGate {
                apple7: false,
                ..OK_GATE
            },
        ));
        un(c3(
            64,
            128,
            64,
            135,
            3,
            FusedGate {
                simdgroup_enabled: false,
                ..OK_GATE
            },
        ));
        un(c3(
            64,
            128,
            64,
            135,
            3,
            FusedGate {
                resident_enabled: false,
                ..OK_GATE
            },
        ));
        un(c3(
            64,
            128,
            64,
            135,
            3,
            FusedGate {
                simd_width: 16,
                ..OK_GATE
            },
        ));
        un(c3(
            64,
            128,
            64,
            135,
            3,
            FusedGate {
                max_threads: 64,
                ..OK_GATE
            },
        ));
        // 256 スレッド未満のパイプラインは受理しない（境界の 255・旧配置の 128）。
        for max_threads in [128usize, 255] {
            un(c3(
                64,
                128,
                64,
                135,
                3,
                FusedGate {
                    max_threads,
                    ..OK_GATE
                },
            ));
        }
        assert!(
            c3(
                64,
                128,
                64,
                135,
                3,
                FusedGate {
                    max_threads: 256,
                    ..OK_GATE
                },
            )
            .is_ok()
        );
        // i32 超過（t が極端に大きい）
        un(plan_fused_forward(
            &[2, 8, i32::MAX as usize],
            &[8, 8, 1],
            None,
            &[2, 1, i32::MAX as usize],
            0,
            OK_GATE,
        ));
    }

    #[test]
    fn u32_args_follow_shader_order() {
        let p = c3(64, 128, 64, 135, 5, OK_GATE).unwrap();
        assert_eq!(
            p.u32_args(),
            [
                64,
                64,
                135,
                128,
                5,
                2,
                135,
                1,
                1,
                64 * 64 * 135,
                128 * 64 * 5,
                64 * 135
            ]
        );
    }

    // ---- カーネルのホスト模型 ----
    //
    // `conv_pool_fused.metal` の添字式・K の塊の順・t タイル・後段を逐語で写す。累積は `f32::mul_add` の
    // K 昇順連鎖（simdgroup 命令の内部順はここでは扱えない。実機 parity が担う）。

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

    /// 返り値は `(pooled, arg)`（`[N, O]`）。
    fn model(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        mask: &[f32],
        p: &FusedPlan,
        reverse_k: bool,
    ) -> (Vec<f32>, Vec<i32>) {
        let k_g = p.c * p.k;
        let mut pooled = vec![f32::NAN; p.n * p.o];
        let mut arg = vec![i32::MIN; p.n * p.o];
        let mut written = vec![0u8; p.n * p.o];
        for n_i in 0..p.n {
            for blk in 0..p.o.div_ceil(BM) {
                let co0 = blk * BM;
                let mut bk = [key(0xFF80_0000); BM];
                let mut bat = [u32::MAX; BM];
                let mut bg = [false; BM];
                let mut t0 = 0;
                while t0 < p.t_out {
                    let mut acc = vec![0.0f32; BM * BN];
                    let mut chunks: Vec<usize> = (0..k_g.div_ceil(BK)).map(|i| i * BK).collect();
                    if reverse_k {
                        chunks.reverse();
                    }
                    for k0 in chunks {
                        for kk in 0..BK {
                            let kidx = k0 + kk;
                            if kidx >= k_g {
                                continue;
                            }
                            let (ci, j) = (kidx / p.k, kidx % p.k);
                            for r in 0..BM {
                                let co = co0 + r;
                                let a = if co < p.o { w[co * k_g + kidx] } else { 0.0 };
                                for col in 0..BN {
                                    let s = (t0 + col) as i64 + j as i64 - p.pad as i64;
                                    let b = if t0 + col < p.t_out && s >= 0 && (s as usize) < p.t {
                                        x[(n_i * p.c + ci) * p.t + s as usize]
                                    } else {
                                        0.0
                                    };
                                    acc[r * BN + col] = a.mul_add(b, acc[r * BN + col]);
                                }
                            }
                        }
                    }
                    for (r, brk) in bk.iter_mut().enumerate() {
                        let co = co0 + r;
                        if co >= p.o {
                            continue;
                        }
                        let (mut tile_key, mut cand, mut gate) =
                            (key(0xFF80_0000), u32::MAX, false);
                        let mut zs = Vec::new();
                        for col in 0..BN {
                            if t0 + col >= p.t_out {
                                continue;
                            }
                            let mut v = acc[r * BN + col];
                            if let Some(b) = bias {
                                v += b[co];
                            }
                            let rl = if v > 0.0 { v } else { 0.0 };
                            let mrow = if p.mask_o == 1 { 0 } else { co };
                            let mv = mask[(n_i * p.mask_o + mrow) * p.t_out + t0 + col];
                            let z = rl + mv;
                            zs.push((t0 + col, z, v));
                            if !is_nan(z.to_bits()) {
                                tile_key = tile_key.max(key(z.to_bits()));
                            }
                        }
                        if tile_key > *brk {
                            let mx = f32::from_bits(unkey(tile_key));
                            if let Some(&(t, _, v)) = zs.iter().find(|(_, z, _)| *z == mx) {
                                cand = t as u32;
                                gate = v > 0.0;
                            }
                            *brk = tile_key;
                            bat[r] = cand;
                            bg[r] = gate;
                        }
                    }
                    t0 += BN;
                }
                for r in 0..BM {
                    let co = co0 + r;
                    if co < p.o {
                        let i = n_i * p.o + co;
                        pooled[i] = f32::from_bits(unkey(bk[r]));
                        arg[i] = if bat[r] != u32::MAX && bg[r] {
                            bat[r] as i32
                        } else {
                            -1
                        };
                        written[i] += 1;
                    }
                }
            }
        }
        assert!(
            written.iter().all(|&c| c == 1),
            "全 (n, o) をちょうど 1 回書く"
        );
        (pooled, arg)
    }

    /// 定義式（K 昇順の `mul_add` 連鎖 → bias → relu → mask → 時間軸 max・first-match の arg）。
    fn reference(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        mask: &[f32],
        p: &FusedPlan,
    ) -> (Vec<f32>, Vec<i32>) {
        let k_g = p.c * p.k;
        let mut pooled = vec![0.0; p.n * p.o];
        let mut arg = vec![-1; p.n * p.o];
        for n_i in 0..p.n {
            for co in 0..p.o {
                let mut ys = Vec::new();
                let mut zs = Vec::new();
                for t in 0..p.t_out {
                    let mut acc = 0.0f32;
                    for kidx in 0..k_g {
                        let (ci, j) = (kidx / p.k, kidx % p.k);
                        let s = t as i64 + j as i64 - p.pad as i64;
                        let b = if s >= 0 && (s as usize) < p.t {
                            x[(n_i * p.c + ci) * p.t + s as usize]
                        } else {
                            0.0
                        };
                        acc = w[co * k_g + kidx].mul_add(b, acc);
                    }
                    if let Some(b) = bias {
                        acc += b[co];
                    }
                    let mrow = if p.mask_o == 1 { 0 } else { co };
                    let z = (if acc > 0.0 { acc } else { 0.0 })
                        + mask[(n_i * p.mask_o + mrow) * p.t_out + t];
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
                let i = n_i * p.o + co;
                pooled[i] = best;
                if let Some(t) = zs.iter().position(|&z| z == best)
                    && ys[t] > 0.0
                {
                    arg[i] = t as i32;
                }
            }
        }
        (pooled, arg)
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

    fn mask_for(p: &FusedPlan, seed: u64) -> Vec<f32> {
        let r = rnd(seed, p.mask_len, 1.0);
        r.iter()
            .enumerate()
            .map(|(i, v)| {
                if i % p.t_out != 0 && *v > 0.2 {
                    -1.0e9
                } else {
                    0.0
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn check(
        n: usize,
        o: usize,
        c: usize,
        t: usize,
        k: usize,
        pad: usize,
        bias: bool,
        full_mask: bool,
    ) {
        let t_out = t + 2 * pad + 1 - k;
        let mshape = if full_mask {
            [n, o, t_out]
        } else {
            [n, 1, t_out]
        };
        let b_shape = [o];
        let p = plan_fused_forward(
            &[n, c, t],
            &[o, c, k],
            bias.then_some(&b_shape[..]),
            &mshape,
            pad,
            OK_GATE,
        )
        .unwrap();
        let x = rnd(1, p.x_len, 2.0);
        let w = rnd(2, p.w_len, 2.0);
        let b = rnd(3, o, 2.0);
        let mask = mask_for(&p, 4);
        let bs = bias.then_some(&b[..]);
        let (mp, ma) = model(&x, &w, bs, &mask, &p, false);
        let (rp, ra) = reference(&x, &w, bs, &mask, &p);
        let tag = format!("n={n} o={o} c={c} t={t} k={k} pad={pad} bias={bias} full={full_mask}");
        for i in 0..mp.len() {
            assert_eq!(mp[i].to_bits(), rp[i].to_bits(), "{tag}: pooled[{i}]");
            assert_eq!(ma[i], ra[i], "{tag}: arg[{i}]");
        }
    }

    #[test]
    fn model_matches_definition_across_tiles_and_tails() {
        // O の端数（32 の倍数でない）・K_g が 16 の倍数でない・t タイル境界。
        for t_out in [1usize, 31, 32, 33, 143, 144, 145, 288, 300] {
            check(2, 24, 8, t_out, 1, 0, true, false);
        }
        check(2, 40, 8, 40, 3, 1, true, true);
        check(3, 8, 8, 150, 3, 1, false, false);
        // C*k = 24（16 の倍数でない）・偶数 k・大きい pad。
        check(2, 8, 3, 20, 8, 2, true, false);
        check(2, 8, 8, 10, 4, 6, true, true);
        check(2, 32, 8, 50, 7, 3, true, false);
    }

    #[test]
    fn model_keeps_first_match_across_tile_ties() {
        // 全 y が 0 以下で z が同点 → arg は -1。正の同点（x を定数、w を定数）は最初の t を返す。
        let (n, o, c, t, k) = (2, 8, 8, 300, 1);
        let t_out = t;
        let p =
            plan_fused_forward(&[n, c, t], &[o, c, k], None, &[n, 1, t_out], 0, OK_GATE).unwrap();
        let x = vec![1.0f32; p.x_len];
        let w = vec![0.25f32; p.w_len];
        let mask = vec![0.0f32; p.mask_len];
        let (mp, ma) = model(&x, &w, None, &mask, &p, false);
        let (rp, ra) = reference(&x, &w, None, &mask, &p);
        assert_eq!(mp, rp);
        assert_eq!(ma, ra);
        assert!(ma.iter().all(|&a| a == 0), "{ma:?}");
        // pad で z が 0 になる縁（y が大きく z=y+0 と pad 位置の 0 では y 側が最大）。
        let w2 = vec![-0.25f32; p.w_len];
        let (mp2, ma2) = model(&x, &w2, None, &mask, &p, false);
        let (rp2, ra2) = reference(&x, &w2, None, &mask, &p);
        assert_eq!(mp2, rp2);
        assert_eq!(ma2, ra2);
        assert!(ma2.iter().all(|&a| a == -1), "{ma2:?}");
    }

    #[test]
    fn negative_control_reversed_k_changes_bits() {
        let (n, o, c, t, k) = (2, 8, 16, 40, 3);
        let p = plan_fused_forward(&[n, c, t], &[o, c, k], None, &[n, 1, t], 1, OK_GATE).unwrap();
        let x = rnd(11, p.x_len, 4.0);
        let w = rnd(12, p.w_len, 4.0);
        let mask = vec![0.0f32; p.mask_len];
        let (a, _) = model(&x, &w, None, &mask, &p, false);
        let (b, _) = model(&x, &w, None, &mask, &p, true);
        assert!(
            a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits()),
            "K の塊を逆順にしても bit が変わらない入力では順序の誤りを検出できない"
        );
    }
}
