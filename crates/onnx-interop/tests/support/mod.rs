//! 統合テスト共通の決定的シード PRNG（xorshift64*）と一時ディレクトリガード `temp_dir::TempDirGuard`。
//!
//! - 重複の理由: `bench_harness::rng::Xorshift64Star` を使うと `bench-harness` dev-dependency
//!   経由で `fandhe-ai-backend-cuda`（非 unix では `compile_error!`）に依存し、
//!   本クレートの CPU のみのテストが Windows でビルド不能になる。そのためテスト専用に複製する。
//! - アルゴリズムは `crates/bench-harness/src/rng.rs` と差分なしの複製（仕様として固定済み）。
//! - 各テストは `mod support;` で読み込む。全ファイルが全関数を使うわけではないため
//!   `#![allow(dead_code)]` を付ける。

#![allow(dead_code)]

pub mod temp_dir;

/// xorshift64* 状態。呼び出し元はシード値のみを指定し、生成される数列は
/// 完全に決定的になる。暗号学的に安全な PRNG ではないため、テスト入力
/// 生成以外（鍵・トークン生成等）に使わないこと（OWASP A02。
/// `.claude/rules/security.md`）。
pub struct Xorshift64Star {
    state: u64,
}

impl Xorshift64Star {
    /// シードが 0 だと xorshift の不動点（常に 0 を返す）に陥るため、
    /// 0 は非零値（黄金比由来の定数）に補正する。
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    /// 次の 64bit 乱数を返す。
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// `[-1.0, 1.0)` の範囲に収まる f32 を返す。
    pub fn next_f32(&mut self) -> f32 {
        // 上位 24bit を仮数部として使い、[0, 1) の一様分布を作ってから [-1, 1) に写す。
        let bits = (self.next_u64() >> 40) as u32; // 24bit
        let unit = bits as f32 / (1u32 << 24) as f32; // [0, 1)
        unit * 2.0 - 1.0
    }

    /// 長さ `len` の f32 ベクトルを決定的に生成する。
    pub fn fill_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_f32()).collect()
    }
}
