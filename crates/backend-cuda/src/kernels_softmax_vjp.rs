//! 常駐チェーンの softmax VJP（MultiheadAttention backward 用）の CUDA C カーネルソース
//! （NVRTC 実行時コンパイル用の静的文字列。イシュー #4578・親 #4508。監査記録
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §21）。
//!
//! `elementwise/softmax_vjp.rs`（呼び出し元）が [`render_softmax_vjp_f32`] を `nvrtc::compile_ptx` に
//! 渡す。将来は `ops.rs` の MHA backward 部品（#4579）が同ファイルの API 経由で使う。
//!
//! # 演算順は CPU 核へ逐語で揃える
//!
//! 比較先は `fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows`（CPU 部品
//! `backend-cpu::ops_train_chain_mha` が `[B,H,L,L]`・axis 3 で呼ぶ核）。行ごとに次の順:
//! `term = g*y` を f32 で確定 → `f64` へ昇格して軸の昇順に逐次加算 → `y * (g - acc)` を `f64` で
//! 計算し 1 回だけ `f32` へ丸める。1 スレッド 1 行で butterfly 縮約は使わない（結合順序が変わると
//! bit 一致を失うため）。`atomicAdd` も使わない。
//!
//! NVRTC は `fmad` 既定（暗黙の FMA 縮約が有効）のため、CPU 核の「積を丸めてから加える」順を守る
//! 目的で非縮約 intrinsic（`__fmul_rn`・`__dadd_rn`・`__dsub_rn`・`__dmul_rn`・`__double2float_rn`）を使う
//! （`kernels_linalg.rs`・`kernels_paged_kv.rs` の前例）。`expf` 等の超越関数は現れない。
//!
//! # 境界検査（REQ-8）
//!
//! 行 `r >= rows` のスレッドは戻り、`j < cols` の手動境界チェックを残し、行起点・添字は
//! `long long` で計算する。性能を理由に省略しない。`y`・`g` は読み取り専用、`dx` は
//! 起動側が `&mut` 借用で渡すため入力と別名にならない（`__restrict__` の前提）。

/// 1 ブロックあたりのスレッド数（1 スレッド 1 行。`grid = ceil(rows / 256)`）。
pub const SOFTMAX_VJP_BLOCK_DIM: u32 = 256;

const SOFTMAX_VJP_F32_BODY: &str = r#"
extern "C" __global__ void softmax_vjp_f32(
    const float* __restrict__ y,
    const float* __restrict__ g,
    float* __restrict__ dx,
    int rows,
    int cols)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= (long long)rows) { return; }
    long long off = r * (long long)cols;
    double acc = 0.0;
    for (int j = 0; j < cols; ++j) {
        float term = __fmul_rn(g[off + j], y[off + j]);
        acc = __dadd_rn(acc, (double)term);
    }
    for (int j = 0; j < cols; ++j) {
        double d = __dmul_rn((double)y[off + j], __dsub_rn((double)g[off + j], acc));
        dx[off + j] = __double2float_rn(d);
    }
}
"#;

/// softmax VJP カーネルの完全なソース（`#define` 付き）。
pub fn render_softmax_vjp_f32() -> String {
    format!("#define SOFTMAX_VJP_BLOCK_DIM {SOFTMAX_VJP_BLOCK_DIM}u\n{SOFTMAX_VJP_F32_BODY}")
}

/// カーネルの演算列の逐語ホストモデル（CUDA なしで契約を検査する）。`y`・`g` は `rows*cols`。
#[cfg(test)]
pub(crate) fn softmax_vjp_host_model(y: &[f32], g: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dx = vec![0f32; rows * cols];
    for r in 0..rows {
        let off = r * cols;
        let mut acc = 0.0f64;
        for j in 0..cols {
            let term = g[off + j] * y[off + j];
            acc += term as f64;
        }
        for j in 0..cols {
            let d = (y[off + j] as f64) * ((g[off + j] as f64) - acc);
            dx[off + j] = d as f32;
        }
    }
    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use bench_harness::rng::Xorshift64Star;
    use fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows;

    fn assert_bits_eq(label: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{label}: 要素数");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() || e.is_nan() {
                assert!(a.is_nan() && e.is_nan(), "{label}: 要素 {i} NaN クラス");
            } else {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{label}: 要素 {i} ({a:?} vs {e:?})"
                );
            }
        }
    }

    #[test]
    fn source_keeps_manual_bounds_checks_and_noncontracting_ops() {
        let s = render_softmax_vjp_f32();
        assert!(s.contains("#define SOFTMAX_VJP_BLOCK_DIM 256u"));
        assert!(s.contains("void softmax_vjp_f32("));
        assert!(s.contains("if (r >= (long long)rows) { return; }"));
        assert!(s.contains("long long off = r * (long long)cols;"));
        assert!(s.contains("j < cols"));
        for needle in [
            "__fmul_rn(",
            "__dadd_rn(",
            "__dsub_rn(",
            "__dmul_rn(",
            "__double2float_rn(",
        ] {
            assert!(s.contains(needle), "{needle}");
        }
        assert_eq!(s.matches("__restrict__").count(), 3);
        for banned in [
            "float4",
            "atomicAdd",
            "fmaf",
            "#include",
            "INFINITY",
            "__FLT_MAX__",
        ] {
            assert!(!s.contains(banned), "{banned}");
        }
        // 加算ループが出力ループより前。
        let add = s.find("__dadd_rn(").unwrap();
        let out = s.find("__double2float_rn(").unwrap();
        assert!(add < out);
    }

    fn inputs(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Xorshift64Star::new(seed);
        (rng.fill_vec(n), rng.fill_vec(n))
    }

    #[test]
    fn host_model_matches_cpu_core_on_general_shapes() {
        for (rows, cols, seed) in [(1, 1, 1u64), (3, 7, 2), (257, 33, 3), (4, 4096, 4)] {
            let (y, g) = inputs(seed, rows * cols);
            let model = softmax_vjp_host_model(&y, &g, rows, cols);
            let cpu = softmax_vjp_rows(&y, &g, &[rows, cols], 1);
            assert_bits_eq(&format!("{rows}x{cols}"), &model, &cpu);
        }
    }

    #[test]
    fn host_model_matches_cpu_core_in_mha_layout() {
        let (b, h, l) = (2usize, 4usize, 33usize);
        let (y, g) = inputs(9, b * h * l * l);
        let model = softmax_vjp_host_model(&y, &g, b * h * l, l);
        let cpu = softmax_vjp_rows(&y, &g, &[b, h, l, l], 3);
        assert_bits_eq("mha", &model, &cpu);
    }

    #[test]
    fn host_model_matches_cpu_core_on_special_values() {
        let (rows, cols) = (6usize, 5usize);
        let mut y = vec![0.2f32; rows * cols];
        let mut g = vec![0.5f32; rows * cols];
        y[0] = f32::NAN;
        g[cols + 1] = f32::INFINITY;
        y[2 * cols + 2] = f32::NEG_INFINITY;
        y[3 * cols] = -0.0;
        g[3 * cols + 1] = -0.0;
        y[4 * cols] = 1e-40;
        g[4 * cols] = 1e-40;
        for j in 0..cols {
            g[5 * cols + j] = if j % 2 == 0 { 3e38 } else { -3e38 };
        }
        let model = softmax_vjp_host_model(&y, &g, rows, cols);
        let cpu = softmax_vjp_rows(&y, &g, &[rows, cols], 1);
        assert_bits_eq("special", &model, &cpu);
        // 中間値が overflow しない（g=±3e38 の行は有限）。
        assert!(model[5 * cols..].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn host_model_matches_cpu_core_on_cancelling_columns() {
        let g = vec![16777216.0f32, 1.0, -16777216.0, 1.0, 0.5];
        let y = vec![1.0f32, 1.0, 1.0, 1.0, 1.0];
        let model = softmax_vjp_host_model(&y, &g, 1, 5);
        let cpu = softmax_vjp_rows(&y, &g, &[1, 5], 1);
        assert_bits_eq("cancel", &model, &cpu);
    }
}
