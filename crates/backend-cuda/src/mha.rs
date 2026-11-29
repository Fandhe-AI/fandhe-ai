//! 常駐チェーンの MultiheadAttention forward・backward の起動列と scratch（forward はイシュー #4507。親 #4487。
//! 監査記録 `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §20。backward は #4579。親 #4508。同 §21.10）。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::CudaBackendOps::multihead_attention_forward_device_tracked`（`BackendOps` の常駐チェーン用
//! フック。`autodiff` の eval／学習チェーンが呼ぶ）が、検査と buffer の取り出しを済ませたうえで本モジュールの
//! [`CudaMha::launch_forward`] へ委譲する。起動列は、同じバックエンドの Tape 経路
//! （`autodiff::nn::attention::MultiheadAttentionVars::forward`）が CUDA で実際に呼ぶ演算に 1 対 1 で合わせる:
//!
//! | 段 | Tape（CUDA・Fp32Strict） | 本モジュール |
//! |---|---|---|
//! | q・k・v 射影 | `matmul`（`run_tiled_f32`）→ bias の `add` | `launch_tiled_bias_act_f32_resident`（bias は epilogue） |
//! | スケール `q * (1/sqrt(Dh))` | `Var::mul`（スカラー Leaf） | `launch_binary_resident(Mul)` と定数バッファ |
//! | head 分割・`k^T` | `reshape`→`permute`→`contiguous`（コピー） | `launch_transpose_f32_into` の合成（丸めのないコピー） |
//! | scores・attn | `gemm_batched`（`run_tiled_f32_batched`） | `launch_tiled_f32_batched_into`（同じ関数のループ本体） |
//! | softmax | `run_softmax_f32`（`scale = log2(e)`） | `launch_row_kernel_f32_into`（CU-8。同じカーネル） |
//! | head 結合 | `permute`→`contiguous`→`reshape` | 転置の合成 |
//! | out 射影 | 射影と同じ | 射影と同じ |
//!
//! 同じカーネル・同じ引数・同じ累積順なので、同一デバイスの Tape と bit 一致することを構造で保つ（FMA 契約・
//! tolerance は不変）。Classic と Pipeline のカーネル選択が bit 同一であることは段階 1 の Linear・#4541 §16.2 と
//! 同じ前提で、実機での確認は #4509 が担う。
//!
//! # backward（[`CudaMha::launch_backward`]。イシュー #4579）
//! forward の中間値を [`encode_forward_stages`]（`launch_forward` と同じ関数）で再計算し、Tape の逆伝播
//! （`matmul_vjp`・`softmax_vjp_rows`・`project_backward`）へ 1 対 1 で合わせて積む。dW・bias 勾配は
//! `CudaGemm::launch_gemm_dw_device`（ホスト版 TN／NT と同じ手順）、rank 4 の GEMM は末尾 2 軸の転置を
//! 実体化したバッチ GEMM、softmax の VJP は `CudaSoftmaxVjp`、`dx = ((dv + dk) + dq)`。8 本の勾配は全部計算
//! してから `grads` の区間へ D2D コピーする（all-or-nothing）。対応表・ワークスペース・ロック順は監査記録 §21.10。
//!
//! # scratch と同期（承認条件 5(g)）
//! 中間値は本モジュールのワークスペース（grow-only。`FencedRetire`）に置く。拡張で外した旧領域は、fence の完了を
//! 確認できたときだけ解放する。ロックは確保・拡張から全起動を積み終えるまで保持する。**同期しない**:
//! 同期点は呼び出し元の `download` へ集約する。`1/sqrt(Dh)` の定数バッファだけは step 中に転送しないよう、
//! step の外で [`CudaMha::prepare_scale`]（`BackendOps::prepare_multihead_attention_device`）が用意する。
//!
//! # 境界検査（REQ-8・OWASP A03）
//! 形状・要素数の積（`checked_mul`）・`i32` の上限・転置の可否・スケール定数の準備済みかを、最初の確保・起動の
//! より前に検査し、型付きエラーで返す。本モジュールに `unsafe` はない（起動は既存の承認済みヘルパーが担う）。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaSlice, CudaStream};
use fandhe_ai_tensor_core::BinaryElementwiseOp;

use crate::context_cache;
use crate::device::CudaDevice;
use crate::elementwise::CudaElementwise;
use crate::elementwise::softmax_vjp::{CudaSoftmaxVjp, plan_softmax_vjp};
use crate::error::CudaError;
use crate::gemm::{BiasReduceTarget, CudaGemm, DwDeviceKind, validate_tiled_k_bound};
use crate::memory::{BasedArg, BasedArgMut, CudaArg, CudaArgMut, CudaStorage};
use crate::reduce::CudaReduce;
use crate::scratch::FencedRetire;
use crate::softmax::{CudaSoftmax, RowKernel};
use crate::transpose::transpose_rows_fit_grid_y_limit;

/// 検査済みの MultiheadAttention の形状（self-attention・`batch_first`・`[B, L, E]`・head 数 `H`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MhaDims {
    pub(crate) b: usize,
    pub(crate) l: usize,
    pub(crate) e: usize,
    pub(crate) h: usize,
    pub(crate) dh: usize,
}

fn bad(detail: String) -> CudaError {
    CudaError::InvalidShape { detail }
}

impl MhaDims {
    /// `b`・`l`・`e`・`h` を検査する。`h > 0`・`e > 0`・`e % h == 0`・`b > 0`・`l > 0`、要素数の積
    /// （`B*L*E`・`B*H*L*L`・`B*H*L`）が `usize` に収まり `i32::MAX` 以下であること（カーネル引数と添字
    /// 算術が 32bit `int` のため）。`k` の上限（`validate_tiled_k_bound`）は `Dh`・`L`・`E` について見る。
    pub(crate) fn new(b: usize, l: usize, e: usize, h: usize) -> Result<Self, CudaError> {
        if h == 0 || e == 0 || !e.is_multiple_of(h) {
            return Err(bad(format!(
                "mha: embed_dim {e} must be a positive multiple of num_heads {h}"
            )));
        }
        if b == 0 || l == 0 {
            return Err(bad(format!("mha: empty batch or sequence (b={b}, l={l})")));
        }
        let mul = |what: &str, a: usize, b2: usize| {
            a.checked_mul(b2)
                .ok_or_else(|| bad(format!("mha: {what} overflows usize")))
        };
        let bl = mul("b*l", b, l)?;
        let ble = mul("b*l*e", bl, e)?;
        let bh = mul("b*h", b, h)?;
        let bhl = mul("b*h*l", bh, l)?;
        let bhll = mul("b*h*l*l", bhl, l)?;
        let limit = i32::MAX as usize;
        for (what, v) in [
            ("b*l*e", ble),
            ("b*h*l*l", bhll),
            ("b*h*l", bhl),
            ("e", e),
            ("l", l),
        ] {
            if v > limit {
                return Err(bad(format!(
                    "mha: {what}={v} exceeds i32::MAX (kernel argument/index type)"
                )));
            }
        }
        let dh = e / h;
        for k in [dh, l, e] {
            // `k` は上で `i32` 範囲に収まっている。
            validate_tiled_k_bound(k as u32)?;
        }
        Ok(Self { b, l, e, h, dh })
    }

    /// 入出力・射影の要素数 `B*L*E`。
    pub(crate) fn io_numel(&self) -> usize {
        self.b * self.l * self.e
    }

    /// scores・weights の要素数 `B*H*L*L`。
    pub(crate) fn scores_numel(&self) -> usize {
        self.b * self.h * self.l * self.l
    }

    /// 転置で使う行数（`L`・`E`・`Dh`）が smem 転置カーネルの grid.y 上限に収まるか
    /// （`transpose_rows_fit_grid_y_limit`。超過は起動失敗になるため、最初の起動より前に拒否する）。
    fn check_transpose_grid(&self) -> Result<(), CudaError> {
        for rows in [self.l, self.e, self.dh] {
            if !transpose_rows_fit_grid_y_limit(rows as u32) {
                return Err(CudaError::InvalidKernelConfig {
                    detail: format!("mha: transpose rows {rows} exceed the grid.y limit"),
                });
            }
        }
        Ok(())
    }

    /// backward だけが要る次元の検査（最初の確保・起動より前。イシュー #4579）。dW の GEMM は `k = B*L`
    /// （`validate_tiled_k_bound`）で、`Tn` は格納 `[B*L, E]` の転置のため行数 `B*L` が smem 転置カーネルの
    /// grid.y 上限に収まる必要がある。超過は `InvalidKernelConfig`（`map_mha_device_error` で `Unsupported`）。
    /// Tape はこのとき NN fallback で計算するため挙動差になる（監査記録 §21.10。常駐チェーンは `Unsupported` を
    /// ホストへ戻さず fit が止まる）。`B*L <= B*L*E <= i32::MAX`（`new` で検査済み）なので `u32` に収まる。
    pub(crate) fn check_backward_bounds(&self) -> Result<(), CudaError> {
        let bl = (self.b * self.l) as u32;
        validate_tiled_k_bound(bl)?;
        if !transpose_rows_fit_grid_y_limit(bl) {
            return Err(CudaError::InvalidKernelConfig {
                detail: format!("mha backward: transpose rows {bl} (B*L) exceed the grid.y limit"),
            });
        }
        Ok(())
    }

    /// スケール `1/sqrt(Dh)`。式は Tape 経路（`forward_with_key_padding_mask`）・CPU 部品と逐語で同じ。
    pub(crate) fn scale(&self) -> f32 {
        1.0f32 / (self.dh as f32).sqrt()
    }
}

/// 射影 1 本（weight `[E, E]`・bias `[E]`）の入力。長さは呼び出し元が `E*E`・`E` で渡す。
pub(crate) struct MhaProjArg<'a> {
    pub(crate) w: CudaArg<'a>,
    pub(crate) b: Option<CudaArg<'a>>,
}

/// 常駐 MultiheadAttention forward の scratch（grow-only）。`__restrict__` のため、起動の入出力は別の領域にする。
struct MhaWorkspace {
    retire: FencedRetire,
    qp: Option<CudaSlice<f32>>,
    kp: Option<CudaSlice<f32>>,
    vp: Option<CudaSlice<f32>>,
    qs: Option<CudaSlice<f32>>,
    t: Option<CudaSlice<f32>>,
    qh: Option<CudaSlice<f32>>,
    kt: Option<CudaSlice<f32>>,
    vh: Option<CudaSlice<f32>>,
    scores: Option<CudaSlice<f32>>,
    weights: Option<CudaSlice<f32>>,
    attn: Option<CudaSlice<f32>>,
    merged: Option<CudaSlice<f32>>,
    /// backward 用の領域（イシュー #4579。forward 専用の呼び出しでは確保しない）。
    bw: MhaBackwardBufs,
    /// `scale` の f32 ビット列 → 全要素が `scale` の定数バッファ（長さは準備した最大の `B*L*E`）。
    scales: HashMap<u32, CudaSlice<f32>>,
}

/// backward の scratch（grow-only。`MhaWorkspace` と同じ `FencedRetire` で拡張する）。`n = B*L*E`・
/// `ns = B*H*L*L`。`__restrict__` のため、1 回の起動の入力と出力は必ず別の領域にする（表は監査記録 §21.10）。
#[derive(Default)]
struct MhaBackwardBufs {
    /// out 射影の入力勾配 `[B, L, E]`（n）。
    d_merged: Option<CudaSlice<f32>>,
    /// head 分割した `d_merged` `[B, H, L, Dh]`（n）。
    d_attn: Option<CudaSlice<f32>>,
    /// `v_heads` の head ごとの転置 `[B*H, Dh, L]`（n）。
    vt: Option<CudaSlice<f32>>,
    /// `weights` の head ごとの転置（ns）。
    wt: Option<CudaSlice<f32>>,
    /// `d_attn @ v^T`（ns）。
    d_weights: Option<CudaSlice<f32>>,
    /// `weights^T @ d_attn` `[B, H, L, Dh]`（n）。
    d_vh: Option<CudaSlice<f32>>,
    /// softmax VJP の出力（ns）。
    d_scores: Option<CudaSlice<f32>>,
    /// `k_t` の head ごとの転置 `[B*H, L, Dh]`（n）。
    kh: Option<CudaSlice<f32>>,
    /// `d_scores @ k_heads`（n。Tape の `d_q_scaled`）。
    d_qs: Option<CudaSlice<f32>>,
    /// `q_scaled` の head ごとの転置 `[B*H, Dh, L]`（n）。
    qst: Option<CudaSlice<f32>>,
    /// `q_scaled^T @ d_scores` `[B, H, Dh, L]`（n。Tape の `d_k_t`）。
    d_kt: Option<CudaSlice<f32>>,
    /// `d_qs * scale`（n）。
    d_qh: Option<CudaSlice<f32>>,
    /// q・k・v 射影の出力への勾配 `[B, L, E]`（各 n）。
    gq: Option<CudaSlice<f32>>,
    gk: Option<CudaSlice<f32>>,
    gv: Option<CudaSlice<f32>>,
    /// q・k・v 射影の入力への勾配（各 n）。
    dxq: Option<CudaSlice<f32>>,
    dxk: Option<CudaSlice<f32>>,
    dxv: Option<CudaSlice<f32>>,
    /// `dxv + dxk`（n）。
    dsum: Option<CudaSlice<f32>>,
    /// q・k・v・out の dW を連続に置く（`4*E*E`。区間 i が射影 i）。
    dw4: Option<CudaSlice<f32>>,
    /// q・k・v・out の db（`4*E`。bias があるときだけ確保）。
    db4: Option<CudaSlice<f32>>,
}

/// 8 本の勾配の書き込み先（勾配連結バッファの要素 offset。weight は `E*E`・bias は `E` の区間）。q・k・v・out の順。
#[derive(Debug, Clone, Copy)]
pub(crate) struct MhaGradDest {
    pub(crate) w: [usize; 4],
    pub(crate) b: Option<[usize; 4]>,
}

impl MhaGradDest {
    /// 8 区間の範囲（`checked_add`・`grad_numel` 以内）と相互の重なりを検査する（書き込みの前。panic しない）。
    /// 文言は CPU 部品の `grad_range` と同じ型（`InvalidShape` → `InvalidArgument`）。
    pub(crate) fn validate(&self, grad_numel: usize, e: usize) -> Result<(), CudaError> {
        let ee = e
            .checked_mul(e)
            .ok_or_else(|| bad("mha: e*e overflows usize".to_string()))?;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(8);
        let mut push = |off: usize, len: usize| -> Result<(), CudaError> {
            let end = off.checked_add(len).ok_or_else(|| {
                bad("mha backward: grad offset + length overflowed usize".to_string())
            })?;
            if end > grad_numel {
                return Err(bad(format!(
                    "mha backward: grad range [{off}, {end}) exceeds the gradient buffer ({grad_numel})"
                )));
            }
            ranges.push((off, end));
            Ok(())
        };
        for off in self.w {
            push(off, ee)?;
        }
        for off in self.b.iter().flatten() {
            push(*off, e)?;
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(bad(
                "mha backward: gradient ranges overlap in the gradient buffer".to_string(),
            ));
        }
        Ok(())
    }
}

/// backward の射影 1 本の入力（weight `[E, E]` は offset を伴う [`BasedArg`]。bias は forward の再計算にだけ使う）。
pub(crate) struct MhaBackwardProj<'a> {
    pub(crate) w: BasedArg<'a>,
    pub(crate) b: Option<CudaArg<'a>>,
}

/// backward が使う既存部品の束。
pub(crate) struct MhaBackwardSuite<'a> {
    pub(crate) gemm: &'a CudaGemm,
    pub(crate) softmax: &'a CudaSoftmax,
    pub(crate) ew: &'a CudaElementwise,
    pub(crate) reduce: &'a CudaReduce,
    pub(crate) softmax_vjp: &'a CudaSoftmaxVjp,
}

/// 常駐 MultiheadAttention のハンドル（device ごとに 1 つ。`context_cache::cached_mha`）。
pub(crate) struct CudaMha {
    stream: Arc<CudaStream>,
    ordinal: usize,
    ws: Mutex<MhaWorkspace>,
}

fn poisoned() -> CudaError {
    CudaError::ContextCacheUnavailable {
        detail: "CudaMha workspace mutex poisoned".to_string(),
    }
}

fn rd(s: &Option<CudaSlice<f32>>, n: usize) -> Result<CudaArg<'_>, CudaError> {
    let s = s.as_ref().ok_or_else(missing)?;
    if s.len() < n {
        return Err(missing());
    }
    Ok(CudaArg::View(s.slice(0..n)))
}

fn wr(s: &mut Option<CudaSlice<f32>>, n: usize) -> Result<CudaArgMut<'_>, CudaError> {
    let s = s.as_mut().ok_or_else(missing)?;
    if s.len() < n {
        return Err(missing());
    }
    Ok(CudaArgMut::View(s.slice_mut(0..n)))
}

/// ワークスペースの先頭 `n` 要素（確保の先頭 = offset 0）を [`BasedArg`] として読む（softmax・バッチ GEMM 用）。
fn rd_based(s: &Option<CudaSlice<f32>>, n: usize) -> Result<BasedArg<'_>, CudaError> {
    let s = s.as_ref().ok_or_else(missing)?;
    BasedArg::head(s, n).map_err(|_| missing())
}

/// [`rd_based`] の書き込み版。
fn wr_based(s: &mut Option<CudaSlice<f32>>, n: usize) -> Result<BasedArgMut<'_>, CudaError> {
    let s = s.as_mut().ok_or_else(missing)?;
    BasedArgMut::head_mut(s, n).map_err(|_| missing())
}

/// `prepare_scale` が作るホストバッファ（`n` 要素の f32）の上限検査（#4563・事後監査 P2）。上限は新しい
/// 数値を作らず、既存のホスト確保の上限 `HOST_STAGING_CAP_BYTES`（256 MiB）を再利用する。超過・バイト数の
/// overflow は [`CudaError::UnsupportedLaunchLayout`]（`map_mha_device_error` で `Unsupported` に写り、
/// 呼び出し元は確保・起動の前に `?` で返す）。これにより常駐 MHA の対象形状は `B*L*E <= 64Mi` 要素に限られる。
/// 常駐チェーンは `Unsupported` をホストへ戻さないため、超過形状では fit が止まる（Tape は処理する。
/// 所有者が 2026-11-28 に挙動差として受け入れた）。
pub(crate) fn check_scale_prep_len(n: usize) -> Result<(), CudaError> {
    let cap = crate::host_staging::HOST_STAGING_CAP_BYTES;
    let bytes = (n as u64).checked_mul(std::mem::size_of::<f32>() as u64);
    if bytes.is_none_or(|b| b > cap) {
        return Err(CudaError::UnsupportedLaunchLayout {
            detail: format!(
                "mha scale preparation: B*L*E={n} f32 elements exceeds the host buffer cap of {cap} bytes"
            ),
        });
    }
    Ok(())
}

fn missing() -> CudaError {
    CudaError::ContextCacheUnavailable {
        detail: "mha workspace buffer missing after ensure (internal error)".to_string(),
    }
}

impl CudaMha {
    /// `device` のストリームと空のワークスペースを持つハンドルを作る（カーネルのコンパイルはしない。
    /// 起動は `CudaGemm`・`CudaSoftmax`・`CudaElementwise` の既存カーネルを使う）。
    pub(crate) fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            ws: Mutex::new(MhaWorkspace {
                retire: FencedRetire::new(),
                qp: None,
                kp: None,
                vp: None,
                qs: None,
                t: None,
                qh: None,
                kt: None,
                vh: None,
                scores: None,
                weights: None,
                attn: None,
                merged: None,
                bw: MhaBackwardBufs::default(),
                scales: HashMap::new(),
            }),
        })
    }

    /// ロックを要さない起動前検査: CUDA Graph capture 中の拒否・smem 転置カーネルの有無・転置の grid.y 上限。
    fn precheck_unlocked(&self, gemm: &CudaGemm, dims: &MhaDims) -> Result<(), CudaError> {
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "mha resident launch is not supported during CUDA Graph capture \
                         (scratch workspace must not be baked into a graph)"
                    .to_string(),
            });
        }
        gemm.check_transpose_entry()?;
        dims.check_transpose_grid()
    }

    /// スケール定数が `dims` の `B*L*E` 以上の長さで準備済みか（step 中に転送しないため、未準備は拒否）。
    fn check_scale_ready(ws: &MhaWorkspace, dims: &MhaDims) -> Result<(), CudaError> {
        let bits = dims.scale().to_bits();
        if ws
            .scales
            .get(&bits)
            .is_some_and(|s| s.len() >= dims.io_numel())
        {
            return Ok(());
        }
        Err(bad(
            "mha: the 1/sqrt(Dh) scale constant is not prepared; call \
             prepare_multihead_attention_device before the step (no transfer is made inside a step)"
                .to_string(),
        ))
    }

    /// 最初の確保・起動より前に、起動できる状態か（capture 中でない・転置が使える・スケール定数が準備済み）を
    /// 検査する。`ops.rs` が出力バッファの確保より前に呼ぶ。
    pub(crate) fn check_ready(&self, gemm: &CudaGemm, dims: &MhaDims) -> Result<(), CudaError> {
        self.precheck_unlocked(gemm, dims)?;
        let guard = self.ws.lock().map_err(|_| poisoned())?;
        Self::check_scale_ready(&guard, dims)
    }

    /// `1/sqrt(Dh)` の定数バッファ（全要素が `scale`、長さ `dims.io_numel()` 以上）を用意する。step の外で
    /// 呼ばれる想定の H2D で、同じ `scale` に対して既に足りる長さがあれば何もしない（冪等）。長さが足りない
    /// ときだけ作り直し、旧領域は fence の完了後に解放する（grow-only）。CUDA Graph capture 中は拒否する。
    pub(crate) fn prepare_scale(&self, dims: &MhaDims) -> Result<(), CudaError> {
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(CudaError::CaptureExclusionRejected {
                detail: "mha scale preparation is not supported during CUDA Graph capture"
                    .to_string(),
            });
        }
        let scale = dims.scale();
        let bits = scale.to_bits();
        let n = dims.io_numel();
        // ホストの `vec![scale; n]` が無制限に膨らむのを、ロック・確保・H2D より前に拒否する（#4563 R3）。
        check_scale_prep_len(n)?;
        let mut guard = self.ws.lock().map_err(|_| poisoned())?;
        let ws = &mut *guard;
        ws.retire.begin_call(&self.stream);
        if ws.scales.get(&bits).is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = self.stream.clone_htod(&vec![scale; n])?;
        if let Some(old) = ws.scales.insert(bits, fresh) {
            ws.retire.retire_f32(old);
        }
        ws.retire.finish_retire(&self.stream);
        Ok(())
    }

    /// forward 本体（H2D・D2H・同期なし）。`x` は `[B, L, E]` 行優先の `B*L*E` 要素、`projs` は q・k・v・out の
    /// 射影（weight `E*E`・bias `E`。bias は 4 本とも有るか無いか）、`out` は `B*L*E` 要素（`x` とは別領域）。
    /// 検査はすべて最初の確保・起動より前に済ませる（`out` は最後の GEMM まで書かない）。
    /// 呼び出し元（`ops.rs`）が capture 排他・世代・poison の検査と TF32 モードの拒否を済ませている。
    pub(crate) fn launch_forward(
        &self,
        suite: (&CudaGemm, &CudaSoftmax, &CudaElementwise),
        x: &CudaArg<'_>,
        projs: &[MhaProjArg<'_>; 4],
        out: &mut CudaArgMut<'_>,
        dims: &MhaDims,
    ) -> Result<(), CudaError> {
        let (gemm, softmax, ew) = suite;
        let MhaDims { b, l, e, .. } = *dims;
        let n = dims.io_numel();
        let bl = b * l;

        // ---- 起動前の検査（確保・起動より前） ----
        if x.len() != n || out.len() != n {
            return Err(bad(format!(
                "mha: x/out length mismatch: B*L*E={n}, x.len()={}, out.len()={}",
                x.len(),
                out.len()
            )));
        }
        let has_bias = projs[0].b.is_some();
        for p in projs.iter() {
            if p.w.len() != e * e || p.b.as_ref().is_some_and(|v| v.len() != e) {
                return Err(bad(
                    "mha: projection weight/bias length mismatch".to_string()
                ));
            }
            if p.b.is_some() != has_bias {
                return Err(bad(
                    "mha: biases must be all present or all absent".to_string()
                ));
            }
        }
        self.precheck_unlocked(gemm, dims)?;

        let mut guard = self.ws.lock().map_err(|_| poisoned())?;
        let ws = &mut *guard;
        Self::check_scale_ready(ws, dims)?;

        // ---- scratch の確保・拡張（grow-only。旧領域は fence 後に解放） ----
        ws.retire.begin_call(&self.stream);
        grow_forward_buffers(&self.stream, ws, dims)?;
        ws.retire.finish_retire(&self.stream);
        // ①〜⑦（backward の再計算と同じ関数・同じ順）。
        encode_forward_stages(
            (gemm, softmax, ew),
            ws,
            x,
            [
                (&projs[0].w, projs[0].b.as_ref()),
                (&projs[1].w, projs[1].b.as_ref()),
                (&projs[2].w, projs[2].b.as_ref()),
            ],
            dims,
        )?;
        // ⑧ out 射影（出力は呼び出し元の `out`。ここで初めて書く）
        let o = &projs[3];
        gemm.launch_tiled_bias_act_f32_resident(
            &rd(&ws.merged, n)?,
            &o.w,
            o.b.as_ref(),
            false,
            out,
            bl as u32,
            e as u32,
            e as u32,
        )?;
        Ok(())
    }

    /// backward 本体（H2D・D2H・同期なし。イシュー #4579。親 #4508。監査記録 §21.10）。`x`・`upstream` は
    /// `[B, L, E]` 行優先の `B*L*E` 要素（確保の先頭〈offset 0〉から切り出した [`BasedArg`]）、`dx` は
    /// `B*L*E` 要素（`x`・`upstream` とは別領域）。8 本の勾配は**全部計算してから**末尾でまとめて `grads` の
    /// `dest` 区間へ書く（all-or-nothing。CPU 部品 `multihead_attention_backward_device_core` と同じ）。
    /// 検査（長さ・bias の一貫性・区間・次元の上限・capture 排他・スケール定数）はすべて最初の確保・起動より前。
    ///
    /// 起動列は forward を [`encode_forward_stages`] で再計算し、Tape の逆伝播（`matmul_vjp`・
    /// `softmax_vjp_rows`・`project_backward` 相当）へ 1 対 1 で合わせる（表は本ファイル冒頭）。
    /// ロックは確保から末尾の書き出しまで保持し、同期しない。`CudaGemm` の device workspace の mutex は
    /// `launch_gemm_dw_device` の内側で取る（順序は「MHA の ws → gemm の device workspace」の一方向のみ）。
    #[allow(clippy::too_many_arguments)] // 部品の契約（trait の引数列）と同じ。束ねると取り違えが型で防げない。
    pub(crate) fn launch_backward(
        &self,
        suite: &MhaBackwardSuite<'_>,
        x: &BasedArg<'_>,
        upstream: &BasedArg<'_>,
        projs: &[MhaBackwardProj<'_>; 4],
        dx: &mut CudaArgMut<'_>,
        grads: &mut CudaStorage,
        dest: &MhaGradDest,
        dims: &MhaDims,
    ) -> Result<(), CudaError> {
        let MhaBackwardSuite {
            gemm,
            softmax,
            ew,
            reduce,
            softmax_vjp,
        } = *suite;
        let MhaDims { b, l, e, h, dh } = *dims;
        let n = dims.io_numel();
        let nscores = dims.scores_numel();
        let ee = e * e;
        let (le, bl, bh) = (l * e, b * l, b * h);

        // ---- 起動前の検査（確保・起動より前） ----
        if x.arg().len() != n || upstream.arg().len() != n || dx.len() != n {
            return Err(bad(format!(
                "mha backward: x/upstream/dx length mismatch: B*L*E={n}, x.len()={}, \
                 upstream.len()={}, dx.len()={}",
                x.arg().len(),
                upstream.arg().len(),
                dx.len()
            )));
        }
        let has_bias = projs[0].b.is_some();
        for p in projs.iter() {
            if p.w.arg().len() != ee || p.b.as_ref().is_some_and(|v| v.len() != e) {
                return Err(bad(
                    "mha backward: projection weight/bias length mismatch".to_string()
                ));
            }
            if p.b.is_some() != has_bias {
                return Err(bad(
                    "mha backward: biases must be all present or all absent".to_string(),
                ));
            }
        }
        if dest.b.is_some() != has_bias {
            return Err(bad(
                "mha backward: bias gradient offsets must be present exactly when the biases are"
                    .to_string(),
            ));
        }
        dest.validate(grads.len(), e)?;
        dims.check_backward_bounds()?;
        let vjp_plan = plan_softmax_vjp(b * h * l, l)?;
        self.precheck_unlocked(gemm, dims)?;

        let mut guard = self.ws.lock().map_err(|_| poisoned())?;
        let ws = &mut *guard;
        let bits = dims.scale().to_bits();
        Self::check_scale_ready(ws, dims)?;

        // ---- scratch の確保・拡張（grow-only。旧領域は fence 後に解放） ----
        ws.retire.begin_call(&self.stream);
        grow_forward_buffers(&self.stream, ws, dims)?;
        {
            let st = &self.stream;
            let r = &mut ws.retire;
            let bw = &mut ws.bw;
            for (slot, len) in [
                (&mut bw.d_merged, n),
                (&mut bw.d_attn, n),
                (&mut bw.vt, n),
                (&mut bw.wt, nscores),
                (&mut bw.d_weights, nscores),
                (&mut bw.d_vh, n),
                (&mut bw.d_scores, nscores),
                (&mut bw.kh, n),
                (&mut bw.d_qs, n),
                (&mut bw.qst, n),
                (&mut bw.d_kt, n),
                (&mut bw.d_qh, n),
                (&mut bw.gq, n),
                (&mut bw.gk, n),
                (&mut bw.gv, n),
                (&mut bw.dxq, n),
                (&mut bw.dxk, n),
                (&mut bw.dxv, n),
                (&mut bw.dsum, n),
                (&mut bw.dw4, 4 * ee),
            ] {
                r.grow_f32(st, slot, len)?;
            }
            if has_bias {
                r.grow_f32(st, &mut bw.db4, 4 * e)?;
            }
            r.finish_retire(st);
        }

        // B0: forward の中間値の再計算（q・k・v 射影 → scale → 分割 → scores → softmax → attn → 結合）。
        encode_forward_stages(
            (gemm, softmax, ew),
            ws,
            x.arg(),
            [
                (projs[0].w.arg(), projs[0].b.as_ref()),
                (projs[1].w.arg(), projs[1].b.as_ref()),
                (projs[2].w.arg(), projs[2].b.as_ref()),
            ],
            dims,
        )?;

        let MhaWorkspace {
            t,
            qh,
            kt,
            vh,
            weights,
            merged,
            scales,
            bw,
            ..
        } = ws;
        let MhaBackwardBufs {
            d_merged,
            d_attn,
            vt,
            wt,
            d_weights,
            d_vh,
            d_scores,
            kh,
            d_qs,
            qst,
            d_kt,
            d_qh,
            gq,
            gk,
            gv,
            dxq,
            dxk,
            dxv,
            dsum,
            dw4,
            db4,
        } = bw;
        let scale_buf = scales.get(&bits).ok_or_else(missing)?;
        let scale_arg = CudaArg::View(scale_buf.slice(0..n));
        let (bl32, e32, l32, dh32) = (bl as u32, e as u32, l as u32, dh as u32);
        let dw = DwCtx {
            gemm,
            reduce,
            has_bias,
            e,
            bl,
        };

        // B1: out 射影。dWo = merged^T @ g（TN。bias 勾配は g の行方向縮約）、d_merged = g @ Wo^T（NT）。
        dw.tn(&rd_based(merged, n)?, upstream, dw4, db4, 3)?;
        gemm.launch_gemm_dw_device(
            DwDeviceKind::Nt,
            upstream,
            &projs[3].w,
            &mut wr(d_merged, n)?,
            bl32,
            e32,
            e32,
            None,
        )?;
        // B2: head 分割の逆（reshape → permute）。
        split_heads(gemm, &rd(d_merged, n)?, t, d_attn, dims)?;
        // B3: d_weights = d_attn @ v_heads^T（rank 4 の `matmul_vjp`: 末尾 2 軸を転置して実体化 → バッチ GEMM）。
        transpose_each(gemm, &rd(vh, n)?, vt, bh, l, dh)?;
        gemm.launch_tiled_f32_batched_into(
            &rd_based(d_attn, n)?,
            &rd_based(vt, n)?,
            &mut wr(d_weights, nscores)?,
            bh,
            (l32, l32, dh32),
        )?;
        // B4: d_vh = weights^T @ d_attn。
        transpose_each(gemm, &rd(weights, nscores)?, wt, bh, l, l)?;
        gemm.launch_tiled_f32_batched_into(
            &rd_based(wt, nscores)?,
            &rd_based(d_attn, n)?,
            &mut wr(d_vh, n)?,
            bh,
            (l32, dh32, l32),
        )?;
        // B5: softmax の VJP（最終軸。`dscores = y ⊙ (dattn − Σ(dattn ⊙ y))`）。
        softmax_vjp.launch_device_f32(
            &rd(weights, nscores)?,
            &rd(d_weights, nscores)?,
            &mut wr(d_scores, nscores)?,
            vjp_plan,
        )?;
        // B6: d_qs = d_scores @ k_t^T（`k_t` の head ごとの転置が `k_heads`）。
        transpose_each(gemm, &rd(kt, n)?, kh, bh, dh, l)?;
        gemm.launch_tiled_f32_batched_into(
            &rd_based(d_scores, nscores)?,
            &rd_based(kh, n)?,
            &mut wr(d_qs, n)?,
            bh,
            (l32, dh32, l32),
        )?;
        // B7: d_kt = q_scaled^T @ d_scores。
        transpose_each(gemm, &rd(qh, n)?, qst, bh, l, dh)?;
        gemm.launch_tiled_f32_batched_into(
            &rd_based(qst, n)?,
            &rd_based(d_scores, nscores)?,
            &mut wr(d_kt, n)?,
            bh,
            (dh32, l32, l32),
        )?;
        // B8: d_qh = d_qs * scale（`Var::mul` の VJP。スカラー側の勾配は葉でパラメータではない）。
        ew.launch_binary_resident(
            BinaryElementwiseOp::Mul,
            &rd(d_qs, n)?,
            &scale_arg,
            &mut wr(d_qh, n)?,
            n,
        )?;
        // B9: head 結合の逆（`merge_head_grad`）。k は `k_t = k_heads^T` の逆（バッチごとに `[E, L]` → `[L, E]`）。
        merge_heads(gemm, &rd(d_qh, n)?, t, gq, dims)?;
        merge_heads(gemm, &rd(d_vh, n)?, t, gv, dims)?;
        let d_kt_arg = rd(d_kt, n)?;
        for bi in 0..b {
            gemm.launch_transpose_f32_into(
                &d_kt_arg.sub_view(bi * le, le)?,
                &mut sub_mut(gk, bi * le, le)?,
                e32,
                l32,
            )?;
        }
        // B10: q・k・v 射影の逆（dW・db は dw4／db4 の区間 0・1・2。dx_p = g_p @ W_p^T）。
        for (idx, g, dxp) in [
            (0usize, &*gq, &mut *dxq),
            (1, &*gk, &mut *dxk),
            (2, &*gv, &mut *dxv),
        ] {
            dw.tn(x, &rd_based(g, n)?, dw4, db4, idx)?;
            gemm.launch_gemm_dw_device(
                DwDeviceKind::Nt,
                &rd_based(g, n)?,
                &projs[idx].w,
                &mut wr(dxp, n)?,
                bl32,
                e32,
                e32,
                None,
            )?;
        }
        // B11: `dx = ((dv + dk) + dq)`（Tape が x の 3 本の reshape ノードを v → k → q の順に累積する順）。
        ew.launch_binary_resident(
            BinaryElementwiseOp::Add,
            &rd(dxv, n)?,
            &rd(dxk, n)?,
            &mut wr(dsum, n)?,
            n,
        )?;
        ew.launch_binary_resident(BinaryElementwiseOp::Add, &rd(dsum, n)?, &rd(dxq, n)?, dx, n)?;
        // B12: 全勾配が積み終わってから `grads` の区間へ書く（D2D コピー）。
        for (i, off) in dest.w.iter().enumerate() {
            grads
                .view_mut(*off..*off + ee)
                .copy_from_dtod(&self.stream, &sub_ref(dw4, i * ee, ee)?)?;
        }
        if let Some(offs) = dest.b {
            for (i, off) in offs.iter().enumerate() {
                grads
                    .view_mut(*off..*off + e)
                    .copy_from_dtod(&self.stream, &sub_ref(db4, i * e, e)?)?;
            }
        }
        Ok(())
    }
}

/// forward の中間値の領域を `dims` に合わせて拡張する（grow-only。呼び出し元が `begin_call`／`finish_retire` で挟む）。
fn grow_forward_buffers(
    st: &Arc<CudaStream>,
    ws: &mut MhaWorkspace,
    dims: &MhaDims,
) -> Result<(), CudaError> {
    let n = dims.io_numel();
    let nscores = dims.scores_numel();
    let r = &mut ws.retire;
    for (slot, len) in [
        (&mut ws.qp, n),
        (&mut ws.kp, n),
        (&mut ws.vp, n),
        (&mut ws.qs, n),
        (&mut ws.t, n),
        (&mut ws.qh, n),
        (&mut ws.kt, n),
        (&mut ws.vh, n),
        (&mut ws.scores, nscores),
        (&mut ws.weights, nscores),
        (&mut ws.attn, n),
        (&mut ws.merged, n),
    ] {
        r.grow_f32(st, slot, len)?;
    }
    Ok(())
}

/// forward の段①〜⑦（q・k・v 射影 → scale → head 分割 → `k^T` → scores → softmax → attn → head 結合）を積み、
/// 中間値を `ws` に残す。`launch_forward`（⑧ の out 射影が続く）と `launch_backward`（再計算）が**同じ関数**を
/// 呼ぶので、backward の中間値は Tape の forward・forward 部品と bit で同じになる。領域は呼び出し元が確保済み。
fn encode_forward_stages(
    suite: (&CudaGemm, &CudaSoftmax, &CudaElementwise),
    ws: &mut MhaWorkspace,
    x: &CudaArg<'_>,
    projs: [(&CudaArg<'_>, Option<&CudaArg<'_>>); 3],
    dims: &MhaDims,
) -> Result<(), CudaError> {
    let (gemm, softmax, ew) = suite;
    let MhaDims { b, l, e, h, dh } = *dims;
    let n = dims.io_numel();
    let nscores = dims.scores_numel();
    let (le, bl) = (l * e, b * l);
    let bits = dims.scale().to_bits();
    let MhaWorkspace {
        qp,
        kp,
        vp,
        qs,
        t,
        qh,
        kt,
        vh,
        scores,
        weights,
        attn,
        merged,
        scales,
        ..
    } = ws;
    let scale_buf = scales.get(&bits).ok_or_else(missing)?;
    let scale_arg = CudaArg::View(scale_buf.slice(0..n));
    let (bl32, e32, l32, dh32) = (bl as u32, e as u32, l as u32, dh as u32);

    // ① q・k・v 射影（bias は epilogue。Tape の `matmul` → `add` と同じ値）
    for ((w, bias), dst) in projs.into_iter().zip([&mut *qp, &mut *kp, &mut *vp]) {
        gemm.launch_tiled_bias_act_f32_resident(
            x,
            w,
            bias,
            false,
            &mut wr(dst, n)?,
            bl32,
            e32,
            e32,
        )?;
    }
    // ② q にスカラー `1/sqrt(Dh)` を乗算（分割の前。要素ごとの演算で、分割はコピーなので bit は同じ）
    ew.launch_binary_resident(
        BinaryElementwiseOp::Mul,
        &rd(qp, n)?,
        &scale_arg,
        &mut wr(qs, n)?,
        n,
    )?;
    // ③ head 分割: `[B, L, E]` → `[B, H, L, Dh]`（q_scaled → qh、v_proj → vh）
    split_heads(gemm, &rd(qs, n)?, t, qh, dims)?;
    split_heads(gemm, &rd(vp, n)?, t, vh, dims)?;
    // ③' k^T: バッチ b の `[L, E]` を転置すると `[E, L]` = `[H, Dh, L]`（そのまま `k_t[b]`）
    let kp_arg = rd(kp, n)?;
    for bi in 0..b {
        gemm.launch_transpose_f32_into(
            &kp_arg.sub_view(bi * le, le)?,
            &mut sub_mut(kt, bi * le, le)?,
            l32,
            e32,
        )?;
    }
    // ④ scores = q_scaled @ k^T（m=L・n=L・k=Dh、バッチ B*H）
    gemm.launch_tiled_f32_batched_into(
        &rd_based(qh, n)?,
        &rd_based(kt, n)?,
        &mut wr(scores, nscores)?,
        b * h,
        (l32, l32, dh32),
    )?;
    // ⑤ 最終軸 softmax（Tape の `run_softmax_f32` と同じ `scale = log2(e)`・同じカーネル。offset は 0）
    softmax.launch_row_kernel_f32_into(
        RowKernel::Softmax,
        &rd_based(scores, nscores)?,
        &mut wr_based(weights, nscores)?,
        std::f32::consts::LOG2_E,
        (b * h * l, l),
    )?;
    // ⑥ attn = weights @ v（m=L・n=Dh・k=L、バッチ B*H）
    gemm.launch_tiled_f32_batched_into(
        &rd_based(weights, nscores)?,
        &rd_based(vh, n)?,
        &mut wr(attn, n)?,
        b * h,
        (l32, dh32, l32),
    )?;
    // ⑦ head 結合: `[B, H, L, Dh]` → `[B, L, E]`
    merge_heads(gemm, &rd(attn, n)?, t, merged, dims)?;
    Ok(())
}

/// dW（と bias 勾配）の GEMM の共通引数（`launch_backward` 内の `Tn` 起動用）。
struct DwCtx<'a> {
    gemm: &'a CudaGemm,
    reduce: &'a CudaReduce,
    has_bias: bool,
    e: usize,
    bl: usize,
}

impl DwCtx<'_> {
    /// `dW_idx = a^T @ g`（`Tn`。`a` は格納 `[B*L, E]`・`g` は `[B*L, E]`）を `dw4` の区間 `idx` へ、bias があれば
    /// `db_idx = Σ_rows g` を `db4` の区間 `idx` へ積む（Tape の `project_backward`: `x^T @ g` と
    /// `bias_grad_rows_f64(g)` に対応。縮約は `launch_gemm_dw_device` が GEMM と同じ起動内で積む）。
    fn tn(
        &self,
        a: &BasedArg<'_>,
        g: &BasedArg<'_>,
        dw4: &mut Option<CudaSlice<f32>>,
        db4: &mut Option<CudaSlice<f32>>,
        idx: usize,
    ) -> Result<(), CudaError> {
        let (e, bl) = (self.e, self.bl);
        let mut c = sub_mut(dw4, idx * e * e, e * e)?;
        let mut bias_out = if self.has_bias {
            Some(sub_mut(db4, idx * e, e)?)
        } else {
            None
        };
        let target = bias_out.as_mut().map(|out| BiasReduceTarget {
            reduce: self.reduce,
            out,
        });
        self.gemm.launch_gemm_dw_device(
            DwDeviceKind::Tn,
            a,
            g,
            &mut c,
            e as u32,
            e as u32,
            bl as u32,
            target,
        )
    }
}

/// `src` を `count` 個の `[rows, cols]` 行列とみなし、各行列を転置して `dst` の同じ位置へ書く
/// （丸めのないコピー。Tape の `t_last2` の実体化に対応）。
fn transpose_each(
    gemm: &CudaGemm,
    src: &CudaArg<'_>,
    dst: &mut Option<CudaSlice<f32>>,
    count: usize,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    let rc = rows * cols;
    for i in 0..count {
        gemm.launch_transpose_f32_into(
            &src.sub_view(i * rc, rc)?,
            &mut sub_mut(dst, i * rc, rc)?,
            rows as u32,
            cols as u32,
        )?;
    }
    Ok(())
}

fn sub_mut(
    s: &mut Option<CudaSlice<f32>>,
    offset: usize,
    len: usize,
) -> Result<CudaArgMut<'_>, CudaError> {
    let s = s.as_mut().ok_or_else(missing)?;
    if offset.checked_add(len).is_none_or(|end| end > s.len()) {
        return Err(missing());
    }
    Ok(CudaArgMut::View(s.slice_mut(offset..offset + len)))
}

fn sub_ref(
    s: &Option<CudaSlice<f32>>,
    offset: usize,
    len: usize,
) -> Result<CudaArg<'_>, CudaError> {
    let s = s.as_ref().ok_or_else(missing)?;
    if offset.checked_add(len).is_none_or(|end| end > s.len()) {
        return Err(missing());
    }
    Ok(CudaArg::View(s.slice(offset..offset + len)))
}

/// `[B, L, E]` の `src` を `[B, H, L, Dh]` の `dst` へ分割する（転置 2 段。`t` は `[B, E, L]` の一時領域）。
/// バッチ b の `[L, E]` を転置して `[E, L]`（= `H` 個の `[Dh, L]`）にし、head h ごとに `[Dh, L]` を `[L, Dh]` へ
/// 転置する。どちらも丸めのないコピーで、Tape の `reshape`→`permute`→`contiguous` と同じ値になる。
fn split_heads(
    gemm: &CudaGemm,
    src: &CudaArg<'_>,
    t: &mut Option<CudaSlice<f32>>,
    dst: &mut Option<CudaSlice<f32>>,
    dims: &MhaDims,
) -> Result<(), CudaError> {
    let MhaDims { b, l, e, h, dh } = *dims;
    let (le, ldh) = (l * e, l * dh);
    for bi in 0..b {
        gemm.launch_transpose_f32_into(
            &src.sub_view(bi * le, le)?,
            &mut sub_mut(t, bi * le, le)?,
            l as u32,
            e as u32,
        )?;
        for hi in 0..h {
            gemm.launch_transpose_f32_into(
                &sub_ref(t, bi * le + hi * dh * l, dh * l)?,
                &mut sub_mut(dst, (bi * h + hi) * ldh, ldh)?,
                dh as u32,
                l as u32,
            )?;
        }
    }
    Ok(())
}

/// `[B, H, L, Dh]` の `src` を `[B, L, E]` の `dst` へ結合する（[`split_heads`] の逆）。
fn merge_heads(
    gemm: &CudaGemm,
    src: &CudaArg<'_>,
    t: &mut Option<CudaSlice<f32>>,
    dst: &mut Option<CudaSlice<f32>>,
    dims: &MhaDims,
) -> Result<(), CudaError> {
    let MhaDims { b, l, e, h, dh } = *dims;
    let (le, ldh) = (l * e, l * dh);
    for bi in 0..b {
        for hi in 0..h {
            gemm.launch_transpose_f32_into(
                &src.sub_view((bi * h + hi) * ldh, ldh)?,
                &mut sub_mut(t, bi * le + hi * dh * l, dh * l)?,
                l as u32,
                dh as u32,
            )?;
        }
        gemm.launch_transpose_f32_into(
            &sub_ref(t, bi * le, le)?,
            &mut sub_mut(dst, bi * le, le)?,
            e as u32,
            l as u32,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `check_scale_prep_len`（#4563）: 上限ちょうどは可、超過・overflow は `UnsupportedLaunchLayout`。
    #[test]
    fn scale_prep_len_is_capped_by_host_staging_cap() {
        let cap_elems = (crate::host_staging::HOST_STAGING_CAP_BYTES / 4) as usize;
        assert!(check_scale_prep_len(0).is_ok());
        assert!(check_scale_prep_len(cap_elems).is_ok());
        for n in [cap_elems + 1, usize::MAX] {
            assert!(matches!(
                check_scale_prep_len(n),
                Err(CudaError::UnsupportedLaunchLayout { .. })
            ));
        }
    }

    #[test]
    fn dims_accepts_ordinary_shapes() {
        let d = MhaDims::new(2, 5, 8, 2).unwrap();
        assert_eq!((d.dh, d.io_numel(), d.scores_numel()), (4, 80, 100));
        assert_eq!(d.scale(), 1.0f32 / 2.0f32);
    }

    #[test]
    fn dims_rejects_invalid_heads_and_empty_shapes() {
        for (b, l, e, h) in [
            (1, 1, 8, 0),
            (1, 1, 7, 2),
            (1, 1, 0, 1),
            (0, 1, 8, 2),
            (1, 0, 8, 2),
        ] {
            assert!(
                matches!(
                    MhaDims::new(b, l, e, h),
                    Err(CudaError::InvalidShape { .. })
                ),
                "({b},{l},{e},{h})"
            );
        }
    }

    #[test]
    fn dims_rejects_overflow_and_i32_limits() {
        assert!(MhaDims::new(usize::MAX, 2, 8, 2).is_err());
        // B*H*L*L が i32::MAX を超える（B*L*E は収まる）。
        assert!(MhaDims::new(1, 50_000, 4, 1).is_err());
        assert!(MhaDims::new(1, 1, i32::MAX as usize + 1, 1).is_err());
    }

    #[test]
    fn dims_rejects_transpose_rows_exceeding_grid_y_limit() {
        // grid.y 上限（65_535 * TILE 行）を超える E は、転置の可否検査で拒否される。
        let d = MhaDims::new(1, 1, 2_097_121, 1).unwrap();
        assert!(matches!(
            d.check_transpose_grid(),
            Err(CudaError::InvalidKernelConfig { .. })
        ));
        assert!(
            MhaDims::new(2, 5, 8, 2)
                .unwrap()
                .check_transpose_grid()
                .is_ok()
        );
    }

    #[test]
    fn backward_bounds_accept_ordinary_and_reject_huge_rows() {
        assert!(
            MhaDims::new(2, 5, 8, 2)
                .unwrap()
                .check_backward_bounds()
                .is_ok()
        );
        // B*L が転置の grid.y 上限（65_535 * TILE 行）を超える（L=1・E=1 なので B*H*L*L・B*L*E も i32 に収まる）。
        let d = MhaDims::new(2_097_121, 1, 1, 1).unwrap();
        assert!(matches!(
            d.check_backward_bounds(),
            Err(CudaError::InvalidKernelConfig { .. })
        ));
    }

    #[test]
    fn grad_dest_validates_ranges_before_any_write() {
        let e = 4;
        let ee = e * e;
        let good = MhaGradDest {
            w: [0, ee, 2 * ee, 3 * ee],
            b: Some([4 * ee, 4 * ee + e, 4 * ee + 2 * e, 4 * ee + 3 * e]),
        };
        let total = 4 * ee + 4 * e;
        assert!(good.validate(total, e).is_ok());
        // バッファが短い。
        assert!(matches!(
            good.validate(total - 1, e),
            Err(CudaError::InvalidShape { .. })
        ));
        // 重なり。
        let mut overlap = good;
        overlap.w[1] = 1;
        assert!(overlap.validate(total, e).is_err());
        // overflow。
        let mut ov = good;
        ov.w[0] = usize::MAX - 1;
        assert!(ov.validate(total, e).is_err());
        // 隣接（重ならない）は許す。
        let adjacent = MhaGradDest {
            w: [0, ee, 2 * ee, 3 * ee],
            b: None,
        };
        assert!(adjacent.validate(4 * ee, e).is_ok());
    }
}
