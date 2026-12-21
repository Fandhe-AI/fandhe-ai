//! 次 step の dropout マスクを、GPU が今の step を実行している間に作っておく前倒し。
//!
//! # 契約
//!
//! - 乱数の消費順・量・マスクの値は前倒しなしと同じ。先読みはグローバル RNG の状態 `s0` を写すだけで進めず、
//!   写しからマスクと進んだ後の状態 `s1` を作って置く。次の step の入口（前倒しなしの `dropout_mask` と同じ位置）で、
//!   `with_global_rng` の 1 回のロックの中で「グローバル == `s0`」を照合し、一致したときだけグローバルを `s1` へ
//!   置き換えてマスクを使う。違えば何も変えずに捨て、前倒しなしと同じ手順で引く。
//! - 先読みと入口の間に seed の再設定や別の乱数消費があれば照合が外れて捨てる（値は変わらず、前倒しの利益だけが
//!   無くなる）。利益を得るには、呼び出し元が次の seed を設定してから先読みする。
//! - 二重バッファ: 先読みしたマスクはホストのメモリだけに置く。実行中の step の逆伝播が読むデバイスのバッファ
//!   （今の step のマスク）には書かず、デバイスへのアップロードは入口の `upload_inputs`（前倒しなしと同じ位置）で
//!   行う。つまり今の step が今のマスクを読んでいる間に、次の step の分をホスト側で別に作る。

use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::rng::{Xorshift64Star, with_global_rng};

use crate::error::AutodiffError;
use crate::eval::build_tensor;

/// 先読みしたマスクと、その前後のグローバル RNG の状態。
pub(crate) struct StagedMask {
    s0: Xorshift64Star,
    s1: Xorshift64Star,
    mask: Tensor<f32>,
}

/// `rng` から `shape` 個を `rand` と同じ順に引き、`crate::grad::dropout_mask` と同じ変換でマスクにする。
/// `p` は呼び出し元が `[0, 1]` の有限値と検査済み（`dropout_mask` と同じ前提）。
fn mask_from(
    rng: &mut Xorshift64Star,
    shape: &[usize],
    p: f32,
) -> Result<Tensor<f32>, AutodiffError> {
    let numel = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| AutodiffError::InvalidArgument("prefetch mask: shape overflow".into()))?;
    let scale = 1.0f32 / (1.0f32 - p);
    let data: Vec<f32> = (0..numel)
        .map(|_| if rng.next_unit_f32() >= p { scale } else { 0.0 })
        .collect();
    Ok(build_tensor(data, shape))
}

impl StagedMask {
    /// 今のグローバル RNG を写し（進めない）、写しからマスクを作る。作れなければ `None`（先読みしないだけ）。
    pub(crate) fn stage(shape: &[usize], p: f32) -> Option<Self> {
        let s0 = with_global_rng(|g| g.clone());
        let mut s1 = s0.clone();
        let mask = mask_from(&mut s1, shape, p).ok()?;
        Some(Self { s0, s1, mask })
    }

    /// グローバルが `s0` のままなら `s1` へ進めてマスクを返す（照合と置き換えは 1 回のロックの中）。
    /// 違えば何も変えずに `None`。
    pub(crate) fn claim(self) -> Option<Tensor<f32>> {
        let Self { s0, s1, mask } = self;
        with_global_rng(move |g| {
            if *g == s0 {
                *g = s1;
                Some(mask)
            } else {
                None
            }
        })
    }
}
