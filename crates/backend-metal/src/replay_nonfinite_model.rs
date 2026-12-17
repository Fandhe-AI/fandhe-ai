//! 再生の非有限検査（`shaders/replay_nonfinite.metal`）の起動計画と、カーネルの逐語ホストモデル（モデルはテスト限定）。
//!
//! - 役割: `replay_nonfinite.rs`（macOS 限定）が、結線・encode より前に [`plan_nonfinite`] を呼ぶ。
//!   `objc2` に触れないので cfg なしで、Linux CI で単体テストが回る。
//! - 判定: 指数部（`0x7f800000`）が全 1 なら非有限。`f32::is_finite()` とビット単位で同値で、
//!   float の比較を使わないので非正規化数（FTZ）にも設定にも左右されない。
//! - 範囲（REQ-8）: 各区間は全長を `checked_*` で検査し、切り詰めない。長さ 0 の区間は dispatch しない。
//! - 走った印: 最後の dispatch の先頭スレッドだけが [`NONFINITE_RAN_BIT`] を立てる。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::NONFINITE_RAN_BIT;

/// 1 回の dispatch が読む区間の最大数（カーネルの `s0`〜`s3`）。
pub const GROUP_LANES: usize = 4;

/// 指数部のマスク（テスト限定のモデル用）。
#[cfg(test)]
const EXP_MASK: u32 = 0x7f80_0000;

/// 検査対象 1 区間（確保実体の論理長 `buf_len` の内側に `[offset, offset+len)` があること）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSpec {
    pub offset: usize,
    pub len: usize,
    pub buf_len: usize,
    pub bits: u32,
}

/// 1 回の dispatch。`members[..count]` は呼び出しの区間列（`sources`）への添字で、長さ 0 の区間は含まない。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupLaunch {
    pub members: [usize; GROUP_LANES],
    pub count: usize,
    pub total: u32,
    pub lens: [u32; GROUP_LANES],
    pub bits: [u32; GROUP_LANES],
    /// 先頭スレッドが立てる走った印。最後の dispatch だけが [`NONFINITE_RAN_BIT`]、他は 0。
    pub ran_bit: u32,
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

/// 指数部のビットだけで非有限（NaN・±Inf）を判定する（テスト限定のモデル）。
#[cfg(test)]
fn is_non_finite_bits(bits: u32) -> bool {
    bits & EXP_MASK == EXP_MASK
}

/// 起動計画。結線・encode より前に呼ぶ。1 つでも違反があれば全体を `Err`（何も積まない）。
///
/// - `flag_word` / `flag_len`: フラグの語の位置と、フラグ実体の論理長（要素数）。
/// - 戻り値: 長さ 0 でない区間を最大 [`GROUP_LANES`] 個ずつ束ねた dispatch の列（全区間が長さ 0 なら空）。
pub fn plan_nonfinite(
    sources: &[SourceSpec],
    (flag_word, flag_len): (usize, usize),
) -> Result<Vec<GroupLaunch>, BackendError> {
    if flag_word >= flag_len {
        return Err(invalid(format!(
            "nonfinite: flag word {flag_word} is outside the flag buffer of {flag_len}"
        )));
    }
    let mut groups: Vec<GroupLaunch> = Vec::new();
    let mut cur: Option<GroupLaunch> = None;
    for (i, s) in sources.iter().enumerate() {
        if s.bits == 0 || s.bits & NONFINITE_RAN_BIT != 0 {
            return Err(invalid(format!(
                "nonfinite: range {i} has invalid category bits {:#x}",
                s.bits
            )));
        }
        let end = s.offset.checked_add(s.len).ok_or_else(overflow)?;
        if end > s.buf_len {
            return Err(invalid(format!(
                "nonfinite: range {i} [{}, {end}) exceeds buffer length {}",
                s.offset, s.buf_len
            )));
        }
        if s.len == 0 {
            continue;
        }
        let len = u32::try_from(s.len).map_err(|_| {
            BackendError::Unsupported(format!(
                "nonfinite: range {i} of {} elements does not fit in u32",
                s.len
            ))
        })?;
        let fits = cur
            .as_ref()
            .is_some_and(|g| g.count < GROUP_LANES && g.total.checked_add(len).is_some());
        if !fits {
            groups.extend(cur.take());
        }
        let g = cur.get_or_insert(GroupLaunch {
            members: [0; GROUP_LANES],
            count: 0,
            total: 0,
            lens: [0; GROUP_LANES],
            bits: [0; GROUP_LANES],
            ran_bit: 0,
        });
        g.members[g.count] = i;
        g.lens[g.count] = len;
        g.bits[g.count] = s.bits;
        g.count += 1;
        g.total += len;
    }
    groups.extend(cur);
    if let Some(last) = groups.last_mut() {
        last.ran_bit = NONFINITE_RAN_BIT;
    }
    Ok(groups)
}

/// カーネル 1 スレッドの逐語モデル（テスト限定。`plan_nonfinite` が作った計画と十分な長さの `srcs` を前提にする）。
///
/// `srcs[lane]` は区間の先頭から数えた `u32` 列（f32 のビット）。
#[cfg(test)]
fn thread_model(g: &GroupLaunch, srcs: &[&[u32]; GROUP_LANES], gid: u32, flags: &mut u32) {
    if gid >= g.total {
        return;
    }
    let mut local = gid;
    let mut hit = None;
    for lane in 0..GROUP_LANES {
        if local < g.lens[lane] {
            hit = Some((srcs[lane][local as usize], g.bits[lane]));
            break;
        }
        local -= g.lens[lane];
    }
    let Some((v, bits)) = hit else {
        return;
    };
    if is_non_finite_bits(v) {
        *flags |= bits;
    }
    if gid == 0 && g.ran_bit != 0 {
        *flags |= g.ran_bit;
    }
}

/// 全スレッド（末尾のスレッドグループの余りを含む）を流した後のフラグの語（テスト限定。`threadgroup > 0` を前提にする）。
#[cfg(test)]
fn run_model(g: &GroupLaunch, srcs: &[&[u32]; GROUP_LANES], threadgroup: u32, flags: u32) -> u32 {
    let mut f = flags;
    let groups = g.total.div_ceil(threadgroup);
    for gid in 0..groups * threadgroup {
        thread_model(g, srcs, gid, &mut f);
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(offset: usize, len: usize, buf_len: usize, bits: u32) -> SourceSpec {
        SourceSpec {
            offset,
            len,
            buf_len,
            bits,
        }
    }

    fn bits_of(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// 指数部が全 1 の全パターンと、その隣を、`f32::is_finite()` と突き合わせる。
    #[test]
    fn bit_test_matches_is_finite_for_special_values() {
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            1.0e-40,
            -1.0e-40,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xff80_0001),
            f32::from_bits(0x7fa0_0000),
            f32::from_bits(0x7fff_ffff),
            f32::from_bits(0xffff_ffff),
            f32::from_bits(0x7f7f_ffff),
        ];
        for v in specials {
            assert_eq!(is_non_finite_bits(v.to_bits()), !v.is_finite(), "{v:e}");
        }
        for sign in [0u32, 0x8000_0000] {
            for exp in 0..=255u32 {
                for mant in [0u32, 1, 0x40_0000, 0x7f_ffff] {
                    let b = sign | (exp << 23) | mant;
                    assert_eq!(
                        is_non_finite_bits(b),
                        !f32::from_bits(b).is_finite(),
                        "{b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_and_zero_length_ranges_plan_nothing() {
        assert!(plan_nonfinite(&[], (0, 2)).unwrap().is_empty());
        let z = [spec(0, 0, 4, 1), spec(4, 0, 4, 2)];
        assert!(plan_nonfinite(&z, (1, 2)).unwrap().is_empty());
    }

    #[test]
    fn invalid_plans_are_rejected_before_anything_is_encoded() {
        assert!(plan_nonfinite(&[], (2, 2)).is_err());
        assert!(plan_nonfinite(&[spec(0, 1, 4, 0)], (0, 2)).is_err());
        assert!(plan_nonfinite(&[spec(0, 1, 4, NONFINITE_RAN_BIT)], (0, 2)).is_err());
        assert!(plan_nonfinite(&[spec(0, 1, 4, 1 | NONFINITE_RAN_BIT)], (0, 2)).is_err());
        // 全長を要求し切り詰めない。
        assert!(plan_nonfinite(&[spec(0, 5, 4, 1)], (0, 2)).is_err());
        assert!(plan_nonfinite(&[spec(3, 2, 4, 1)], (0, 2)).is_err());
        assert!(plan_nonfinite(&[spec(usize::MAX, 2, 4, 1)], (0, 2)).is_err());
        // 長さ 0 でも offset は実体の内側にあること。後ろの違反も全体を拒否する。
        assert!(plan_nonfinite(&[spec(5, 0, 4, 1)], (0, 2)).is_err());
        assert!(plan_nonfinite(&[spec(0, 1, 4, 1), spec(0, 9, 4, 1)], (0, 2)).is_err());
        // u32 に収まらない長さは Unsupported（黙って切り詰めない）。
        if usize::BITS > 32 {
            let big = usize::try_from(u64::from(u32::MAX) + 1).unwrap();
            assert!(matches!(
                plan_nonfinite(&[spec(0, big, big, 1)], (0, 2)),
                Err(BackendError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn ranges_are_grouped_by_four_and_only_the_last_group_marks_the_run() {
        let s: Vec<SourceSpec> = (0..6).map(|i| spec(0, 3 + i, 16, 1 << i)).collect();
        let g = plan_nonfinite(&s, (0, 2)).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].count, g[1].count), (4, 2));
        assert_eq!(&g[0].members[..4], &[0, 1, 2, 3]);
        assert_eq!(&g[1].members[..2], &[4, 5]);
        assert_eq!(g[0].total, 3 + 4 + 5 + 6);
        assert_eq!(g[0].ran_bit, 0);
        assert_eq!(g[1].ran_bit, NONFINITE_RAN_BIT);
        // 長さ 0 は飛ばし、添字は呼び出しの並びのまま。
        let s = [spec(0, 0, 4, 1), spec(0, 2, 4, 2), spec(2, 0, 4, 4)];
        let g = plan_nonfinite(&s, (1, 2)).unwrap();
        assert_eq!((g.len(), g[0].count, g[0].members[0]), (1, 1, 1));
        assert_eq!(g[0].ran_bit, NONFINITE_RAN_BIT);
    }

    #[test]
    fn a_group_that_would_overflow_u32_is_split() {
        if usize::BITS <= 32 {
            return;
        }
        let half = usize::try_from(u32::MAX / 2 + 1).unwrap();
        let s = [spec(0, half, half, 1), spec(0, half, half, 2)];
        let g = plan_nonfinite(&s, (0, 1)).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].count, g[1].count), (1, 1));
    }

    #[test]
    fn model_sets_category_bits_and_the_run_bit_like_the_host_check() {
        let a = bits_of(&[1.0, 2.0, 1.0e-40, -0.0, f32::MAX]);
        let b = bits_of(&[0.5, f32::NEG_INFINITY, 3.0]);
        let c = bits_of(&[f32::NAN]);
        let s = [
            spec(0, a.len(), a.len(), 1),
            spec(0, b.len(), b.len(), 2),
            spec(0, c.len(), c.len(), 4),
        ];
        let g = plan_nonfinite(&s, (0, 2)).unwrap();
        assert_eq!(g.len(), 1);
        let none: &[u32] = &[];
        let srcs = [&a[..], &b[..], &c[..], none];
        for tg in [1u32, 3, 4, 256] {
            let f = run_model(&g[0], &srcs, tg, 0);
            assert_eq!(f, 2 | 4 | NONFINITE_RAN_BIT, "tg {tg}");
        }
        // 有限だけなら走った印だけが立つ。非正規化数は有限。
        let ok = bits_of(&[1.0e-45, -1.0e-45, 0.0, f32::MIN_POSITIVE]);
        let s = [spec(0, ok.len(), ok.len(), 1)];
        let g = plan_nonfinite(&s, (0, 2)).unwrap();
        let srcs = [&ok[..], none, none, none];
        assert_eq!(run_model(&g[0], &srcs, 256, 0), NONFINITE_RAN_BIT);
    }

    /// 各区間の先頭・途中・末尾と、スレッドグループ幅の倍数でない長さ。
    #[test]
    fn model_finds_a_single_bad_value_at_every_position() {
        for len in [1usize, 2, 3, 255, 256, 257, 511, 1000] {
            for pos in [0, len / 2, len - 1] {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut v = vec![1.0f32; len];
                    v[pos] = bad;
                    let a = bits_of(&v);
                    let other = bits_of(&vec![0.25f32; len]);
                    let s = [spec(0, len, len, 1), spec(0, len, len, 8)];
                    let g = plan_nonfinite(&s, (1, 2)).unwrap();
                    let none: &[u32] = &[];
                    let srcs = [&a[..], &other[..], none, none];
                    let f = run_model(&g[0], &srcs, 256, 0);
                    assert_eq!(f, 1 | NONFINITE_RAN_BIT, "len {len} pos {pos}");
                }
            }
        }
    }

    /// 複数の dispatch に分かれても、各 dispatch が自分の区間だけを見る。
    #[test]
    fn model_keeps_stale_flag_bits_and_never_clears() {
        let a = bits_of(&[1.0]);
        let s = [spec(0, 1, 1, 1)];
        let g = plan_nonfinite(&s, (0, 1)).unwrap();
        let none: &[u32] = &[];
        let srcs = [&a[..], none, none, none];
        assert_eq!(run_model(&g[0], &srcs, 4, 0x10), 0x10 | NONFINITE_RAN_BIT);
    }
}
