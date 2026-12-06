//! GEMM 経路選択（ディスパッチ規則）の純関数実装。
//!
//! REQ-11 v2（`docs/spec/archive/04-requirements.pre-behavior.md`）に従い、実行時ベンチマーク探索ではなく**決定的な規則**で
//! 行列演算ユニット（NVIDIA Tensor Core／Apple `simdgroup_matrix`）経路を選ぶ。設計と決定表は
//! `docs/dispatch-rules-design.md` §5.3。
//!
//! [`select_gemm_kernel`] は **利用者向けの明示切替 API ではない**（REQ-11 受け入れ基準）。
//! `backend-cuda`／`backend-metal` の GEMM 自動経路入口が内部で呼ぶ規則エンジンであり、
//! 環境変数・feature flag・API 引数による上書き機構は設けない（外部入力が `unsafe` の駆動経路に
//! 影響しないため OWASP A03 の観点で安全側）。
//!
//! 副作用なしのため、実機なしで [`DeviceCaps`] を直接構築してユニットテストできる。

/// GEMM の入力・出力 dtype（`docs/dispatch-rules-design.md` §4「dtype
/// ゲート」に対応）。
///
/// `BackendOps` v1 は f32 専用（`docs/public-api-design.md:469`）だが、
/// CUDA 側は f16 WMMA 経路（[`crate::device`] とは独立の `backend-cuda`
/// クレートが持つ）が既に実装済みのため、本 enum は両方を扱う。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32bit 浮動小数点。CUDA では既定で Tiled 経路（TF32 既定採用は
    /// 実測・承認まで保留〈#186〉。§4 参照）。Metal では形状閾値付きで
    /// `simdgroup_matrix` 経路の対象になる。
    F32,
    /// 16bit 浮動小数点（`half::f16`）。CUDA WMMA 経路の対象
    /// （`cc >= CUDA_WMMA_MIN_CC`、形状下限なし）。
    F16,
}

/// GEMM の形状（`M x K` @ `K x N` = `M x N`）。
///
/// 経路選択の形状判定は `min(M, N, K)`（[`GemmShape::min_dim`]）を軸に
/// 行う（`docs/dispatch-rules-design.md` §3「形状判定」）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl GemmShape {
    /// 新規 `GemmShape` を構築する。
    pub fn new(m: u32, n: u32, k: u32) -> Self {
        Self { m, n, k }
    }

    /// `min(M, N, K)`。Metal の形状閾値判定（[`METAL_SIMDGROUP_MIN_DIM`]）
    /// に使う（`docs/dispatch-rules-design.md` §3.2）。
    pub fn min_dim(&self) -> u32 {
        self.m.min(self.n).min(self.k)
    }
}

/// フォールバック連鎖の到達先（`docs/dispatch-rules-design.md` §5.1・
/// §5.2）。CUDA の Tensor Core（WMMA/mma）と Metal の `simdgroup_matrix`
/// はいずれも行列演算ユニット経路として本 enum の `MatrixUnit` に統合する
/// （呼び出し側の `backend-cuda`／`backend-metal` が自クレート固有の型
/// （`CudaWmmaGemm`／`GemmVariant::Simdgroup` 系）へ写像する。§5.1
/// 「KernelKind: フォールバック連鎖の到達先を表す列挙」）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelKind {
    /// 行列演算ユニット経路（CUDA: WMMA/mma Tensor Core、Metal:
    /// `simdgroup_matrix`）。
    MatrixUnit,
    /// 共有メモリ／threadgroup メモリによるタイル化経路。
    Tiled,
    /// タイル化なしの素朴な経路（最終フォールバック）。
    Naive,
}

/// CUDA WMMA f16 経路が要求する compute capability 下限（major, minor）。
///
/// v1 PoC-8（CubeCL autotune 前提）の参考値・一般的な NVIDIA アーキ
/// テクチャ世代対応（WMMA は Volta＝cc 7.0 以降）による**暫定値**であり、
/// 世代境界の実機再確認は別途行う
/// （`docs/dispatch-rules-design.md` §2 表・確定度「暫定」欄）。
/// 実測記録・根拠は `docs/perf/dispatch-boundary-measurement.md` 参照
/// （cc 7.x 実機が無く世代境界自体の実測は据え置き。
/// 同文書「採用閾値の根拠表」参照）。
/// `backend-cuda::gemm_wmma::MIN_COMPUTE_CAPABILITY_MAJOR`（`= 7`）と
/// 値を一致させる契約（本定数が正本。閾値定数は 1 箇所集約する設計
/// 方針、§3.2「閾値定数は 1 箇所に集約する」）。
pub const CUDA_WMMA_MIN_CC: (i32, i32) = (7, 0);

/// CUDA TF32 経路が要求する compute capability 下限（major, minor）。
///
/// Ampere（cc 8.0）以降という世代対応による**暫定値**（`docs/dispatch-rules-design.md` §2 表）。
/// TF32 経路の採用は実測と承認まで保留（#186）のため、現状の [`select_gemm_kernel`] では未使用
/// （f32 は常に [`KernelKind::Tiled`]。§4）。将来の分岐点として定義だけ置く。
pub const CUDA_TF32_MIN_CC: (i32, i32) = (8, 0);

/// Metal `simdgroup_matrix` 経路を選択する形状下限（`min(M, N, K)`）。
///
/// v1 PoC-8 実測（M=N=K=256 で accelerated が unit の約 20.5 倍高速・
/// 256/512 の 2 点のみ計測）を参考値とした**暫定値**。境界形状（384・640
/// 等）の実測再検証は別途行う
/// （`docs/dispatch-rules-design.md` §3.1・§3.2）。CUDA 側には対応する
/// 形状閾値を設けない非対称設計（§3.2「CUDA との非対称設計の実体」）。
/// 実測記録・根拠は `docs/perf/dispatch-boundary-measurement.md`
/// （`crates/backend-metal/tests/dispatch_boundary.rs`）参照。
pub const METAL_SIMDGROUP_MIN_DIM: u32 = 512;

/// GEMM 実行時に参照するデバイスケイパビリティ（`docs/dispatch-rules-design.md`
/// §5.1「`DeviceCaps`: HW 判定結果をキャッシュした構造体」）。
///
/// デバイス初期化時に 1 回構築し、GEMM 呼び出しごとの FFI（`cudarc`・
/// `objc2-metal`）照会を繰り返さない契約（§2.1「判定タイミング」。
/// `backend-cuda`／`backend-metal` 側の初期化コードがこの契約を守る）。
/// フィールドはすべて `pub` とし、実機なしのテスト・`backend-*` クレート
/// の初期化コードから直接構築できるようにする（FFI なしで構築可能な
/// pub コンストラクタ、計画書 §3.1）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceCaps {
    /// CUDA compute capability（major, minor）。CUDA ドライバ不在・
    /// `backend-cuda` 以外の呼び出し元では `None`（fail-safe。§2.2）。
    pub cuda_compute_capability: Option<(i32, i32)>,
    /// Metal `MTLGPUFamily::Apple7` 以上に対応しているか
    /// （`MTLDevice::supportsFamily(MTLGPUFamilyApple7)`）。判定不能・
    /// 非 macOS 環境では `false`（fail-safe。§2.2「非対応ファミリは
    /// tiled → naive へフォールバック」）。
    pub metal_apple7_supported: bool,
}

impl DeviceCaps {
    /// CUDA デバイス向けの `DeviceCaps` を構築する。`backend-cuda` の
    /// デバイス初期化コード（`CudaDevice::compute_capability()`）から
    /// 呼ばれる想定（§2.1）。
    pub fn cuda(compute_capability: (i32, i32)) -> Self {
        Self {
            cuda_compute_capability: Some(compute_capability),
            metal_apple7_supported: false,
        }
    }

    /// CUDA ドライバ不在・非対応時の `DeviceCaps`（fail-safe。§2.2）。
    pub fn cuda_unavailable() -> Self {
        Self {
            cuda_compute_capability: None,
            metal_apple7_supported: false,
        }
    }

    /// Metal デバイス向けの `DeviceCaps` を構築する。`backend-metal` の
    /// コンテキスト初期化コード（`MTLDevice::supportsFamily`）から呼ばれる
    /// 想定（§2.1）。
    pub fn metal(apple7_supported: bool) -> Self {
        Self {
            cuda_compute_capability: None,
            metal_apple7_supported: apple7_supported,
        }
    }
}

/// 形状・HW ケイパビリティ・dtype から使用カーネル経路を決定する
/// （`docs/dispatch-rules-design.md` §5.1 のシグネチャ・§5.3 の決定表）。
///
/// 副作用なし・決定的な規則エンジン。**利用者向け切替 API ではなく**、バックエンド実装が内部で呼ぶ
/// （REQ-11 受け入れ基準。モジュール冒頭コメント参照）。
///
/// `caps.metal_apple7_supported` が真なら CUDA ケイパビリティを無視して Metal 判定を優先する。
/// 呼び出し元は自バックエンド分だけを設定した `DeviceCaps` を渡す（型では排他性を強制しない）。
///
/// | HW ゲート | dtype | 形状 | 選択経路 |
/// |---|---|---|---|
/// | CUDA `cc >= 7.0` | F16 | 任意（形状下限なし） | `MatrixUnit`（WMMA f16） |
/// | CUDA `cc >= 7.0`（f32 は TF32 経路保留） | F32 | 任意 | `Tiled` |
/// | CUDA `cc` 非対応 or ドライバ不在 | 任意 | 任意 | `Tiled`（呼び出し元がさらに `Naive` へフォールバックしうる） |
/// | Metal Apple7 以上 | F32 | `min(M,N,K) >= 512` | `MatrixUnit`（simdgroup） |
/// | Metal Apple7 以上 | F32 | `min(M,N,K) < 512` | `Tiled` |
/// | Metal Apple7 未満 | F32 | 任意 | `Tiled`（呼び出し元がさらに `Naive` へフォールバックしうる） |
///
/// 端数形状は除外条件にしない（境界検査はカーネルの責務）。`Tiled` が使えない場合の `Naive` への
/// フォールバックは本関数の責務外で、各バックエンドの呼び出し元が実行時エラーを検知して行う（§5.2）。
pub fn select_gemm_kernel(caps: &DeviceCaps, shape: GemmShape, dtype: DType) -> KernelKind {
    // Metal Apple7 以上: 形状閾値付きで MatrixUnit（simdgroup）。CUDA 呼び出しでは
    // metal_apple7_supported は false（DeviceCaps::cuda）なのでこの分岐に入らない。
    // 本分岐は dtype を参照しない。決定表（§5.3）の Metal 行は f32 専用で、唯一の呼び出し元
    // `MetalGemm::dispatch_backend_auto` も F32 固定で呼ぶ。将来 f16 経路が足されたとき、
    // 決定表にない組合せを黙って受理しないよう debug_assert で早期に検知する。
    if caps.metal_apple7_supported {
        debug_assert_eq!(
            dtype,
            DType::F32,
            "Metal 経路は f32 専用（docs/dispatch-rules-design.md §5.3）。f16 対応時は決定表の拡張が必要"
        );
        return if shape.min_dim() >= METAL_SIMDGROUP_MIN_DIM {
            KernelKind::MatrixUnit
        } else {
            KernelKind::Tiled
        };
    }

    // CUDA: cc ゲートを満たす場合のみ dtype 別に分岐する。cc はタプルの
    // 辞書式比較（major 優先・同一 major なら minor 比較）で判定する。
    if let Some(cc) = caps.cuda_compute_capability {
        if cc >= CUDA_WMMA_MIN_CC {
            return match dtype {
                // f16: 形状下限なしで常に MatrixUnit（WMMA）。§3.2。
                DType::F16 => KernelKind::MatrixUnit,
                // f32: TF32 経路は実測・承認待ちのため常に Tiled（§4）。
                DType::F32 => KernelKind::Tiled,
            };
        }
        // cc 非対応（cc < 7.0）: Tiled へ倒す（§5.3 決定表 3 行目）。
        return KernelKind::Tiled;
    }

    // CUDA ドライバ不在・Metal Apple7 未満・いずれの HW 判定にも
    // 該当しない（判定不能）場合は fail-safe で Tiled を返す（§2.2・§5.3）。
    KernelKind::Tiled
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- CUDA f16: cc >= 7.0 なら形状によらず MatrixUnit ---

    #[test]
    fn cuda_f16_cc_at_gate_selects_matrix_unit_regardless_of_shape() {
        let caps = DeviceCaps::cuda((7, 0));
        // 小形状（256）でも MatrixUnit（§3.2「CUDA は形状下限を設けない」）。
        let small = GemmShape::new(256, 256, 256);
        assert_eq!(
            select_gemm_kernel(&caps, small, DType::F16),
            KernelKind::MatrixUnit
        );
        let large = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, large, DType::F16),
            KernelKind::MatrixUnit
        );
    }

    #[test]
    fn cuda_f16_gb10_cc_12_1_selects_matrix_unit() {
        // GB10（Blackwell、sm_121）。cc major が gate の major を上回る
        // ケースをタプル比較の落とし穴なく扱えることを検証する。
        let caps = DeviceCaps::cuda((12, 1));
        let shape = GemmShape::new(512, 512, 512);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F16),
            KernelKind::MatrixUnit
        );
    }

    #[test]
    fn cuda_f16_cc_below_gate_falls_back_to_tiled() {
        // cc (6, x) は WMMA 非対応（Pascal 以前）。
        let caps = DeviceCaps::cuda((6, 9));
        let shape = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F16),
            KernelKind::Tiled
        );
    }

    #[test]
    fn cuda_f16_cc_just_below_minor_boundary_falls_back_to_tiled() {
        // (7, 0) がゲートちょうど。同一 major で minor が届かない
        // 組み合わせは実在しない（cc は major.minor の辞書式比較で
        // major が同じなら常に minor >= 0 のため 7.0 未満は major < 7
        // のみ）が、タプル比較の境界を明示的に検証する。
        let caps = DeviceCaps::cuda((6, 99));
        let shape = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F16),
            KernelKind::Tiled
        );
    }

    // --- CUDA f32: TF32 既定採用保留のため常に Tiled ---

    #[test]
    fn cuda_f32_with_cc_8_0_selects_tiled_pending_tf32_approval() {
        let caps = DeviceCaps::cuda((8, 0));
        let shape = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::Tiled
        );
    }

    #[test]
    fn cuda_f32_with_cc_7_0_selects_tiled() {
        let caps = DeviceCaps::cuda((7, 0));
        let shape = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::Tiled
        );
    }

    // --- CUDA: ドライバ不在・cc 非対応の fail-safe ---

    #[test]
    fn cuda_unavailable_selects_tiled() {
        let caps = DeviceCaps::cuda_unavailable();
        let shape = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F16),
            KernelKind::Tiled
        );
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::Tiled
        );
    }

    // --- Metal: 形状閾値の境界値（511/512） ---

    #[test]
    fn metal_apple7_min_dim_at_threshold_selects_matrix_unit() {
        let caps = DeviceCaps::metal(true);
        let shape = GemmShape::new(512, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::MatrixUnit
        );
    }

    #[test]
    fn metal_apple7_min_dim_just_below_threshold_selects_tiled() {
        let caps = DeviceCaps::metal(true);
        let shape = GemmShape::new(511, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::Tiled
        );
    }

    #[test]
    fn metal_apple7_min_dim_uses_minimum_of_all_three_axes() {
        // M・N は大形状だが K のみ小さい場合、min(M,N,K) 判定により
        // Tiled へ倒れることを検証する（軸ごとの独立判定ではないこと）。
        let caps = DeviceCaps::metal(true);
        let shape = GemmShape::new(4096, 4096, 256);
        assert_eq!(
            select_gemm_kernel(&caps, shape, DType::F32),
            KernelKind::Tiled
        );
    }

    // --- Metal: Apple7 未満の fail-safe ---

    #[test]
    fn metal_apple7_unsupported_selects_tiled_regardless_of_shape() {
        let caps = DeviceCaps::metal(false);
        let large = GemmShape::new(4096, 4096, 4096);
        assert_eq!(
            select_gemm_kernel(&caps, large, DType::F32),
            KernelKind::Tiled
        );
    }

    // --- 端数形状: 経路除外の条件にしない（§3.3） ---

    #[test]
    fn fragment_unaligned_shape_does_not_exclude_matrix_unit_path() {
        // WMMA fragment（16 の倍数）にも simdgroup_matrix（8 の倍数）にも
        // 揃わない 513 という端数形状でも、HW・形状ゲートさえ満たせば
        // MatrixUnit を選択する（境界検査はカーネル内部の責務。§3.3）。
        let cuda_caps = DeviceCaps::cuda((7, 0));
        let shape = GemmShape::new(513, 513, 513);
        assert_eq!(
            select_gemm_kernel(&cuda_caps, shape, DType::F16),
            KernelKind::MatrixUnit
        );

        let metal_caps = DeviceCaps::metal(true);
        assert_eq!(
            select_gemm_kernel(&metal_caps, shape, DType::F32),
            KernelKind::MatrixUnit
        );
    }

    // --- GemmShape::min_dim ---

    #[test]
    fn gemm_shape_min_dim_returns_smallest_axis() {
        assert_eq!(GemmShape::new(10, 20, 30).min_dim(), 10);
        assert_eq!(GemmShape::new(30, 10, 20).min_dim(), 10);
        assert_eq!(GemmShape::new(30, 20, 10).min_dim(), 10);
    }
}
