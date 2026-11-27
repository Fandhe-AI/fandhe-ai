//! `backend-cuda` の型付きエラー。
//!
//! `device.rs`（デバイス初期化）・`nvrtc.rs`（NVRTC コンパイル）が返す
//! 失敗をすべて `CudaError` に集約する。TASK-1.9（#43/#44）で
//! `BackendOps`/`BackendError`（`docs/public-api-design.md` §4.4）が
//! 導入された際は、呼び出し元（backend 抽象層）が本型を
//! `BackendError::CudaUnavailable(String)` 等へマップする想定である
//! （本イシューではマップ側は実装しない）。

use std::fmt;

/// CUDA バックエンドの初期化・コンパイル失敗を表す。
///
/// `#[non_exhaustive]` を付す理由: 公開 API 非破壊はガードレール条件
/// （`.claude/rules/security.md`）であり、#33/#34（カーネル起動・
/// メモリ転送）で variant が増えても呼び出し側の網羅的 match を
/// 破壊しないため。
#[non_exhaustive]
#[derive(Debug)]
pub enum CudaError {
    /// `libcuda` が動的リンカから見つからず `dlopen` できない
    /// （CUDA 非搭載環境。受け入れ条件「CUDA 非搭載環境で実行時に
    /// 型付きエラーが返る（panic しない）」の主役）。
    ///
    /// `cudarc` 0.19.8 の `dynamic-loading` feature は、この状態で
    /// driver API（`CudaContext::new` 等）を直接呼ぶと `Err` ではなく
    /// panic する（`culib()` が `panic_no_lib_found` を呼ぶ。
    /// cudarc-0.19.8/src/driver/sys/mod.rs:16119-16129、src/lib.rs:199-200）。
    /// `CudaDevice::new`/`device_count` は本 variant を返す前に必ず
    /// `cudarc::driver::sys::is_culib_present()` で存在確認し、
    /// 不在ならこの panic 経路に入る前に `Err` を返す（device.rs 参照）。
    DriverUnavailable { detail: String },

    /// `libnvrtc` が動的リンカから見つからず `dlopen` できない。
    ///
    /// driver 側と同様、NVRTC 側にも `is_culib_present` による
    /// panic 回避プローブが用意されている
    /// （cudarc-0.19.8/src/nvrtc/sys/mod.rs:529、540、550）。
    /// `compile_ptx`（nvrtc.rs）はコンパイル呼び出し前に必ずこれを
    /// 確認する。
    NvrtcUnavailable { detail: String },

    /// `cuInit`／コンテキスト生成／デバイス問い合わせ等、driver API
    /// 呼び出し自体が `Err` を返したケース（`libcuda` は存在するが
    /// 実行時エラーが発生した場合。例: ドライババージョン不一致）。
    Driver(cudarc::driver::result::DriverError),

    /// NVRTC コンパイル失敗（構文エラー・`--include-path` 未解決等）。
    Compile(cudarc::nvrtc::CompileError),

    /// GEMM 起動 API（`gemm.rs`）のホスト側形状検証が拒否した入力。
    ///
    /// `run_naive_f32`／`run_naive_f16` は GPU へバッファを転送しカーネルを
    /// 起動する前に、スライス長が `m*k`／`k*n` と一致するか・`m`/`n`/`k` の
    /// 積が `usize`/`i32` の範囲でオーバーフローしないかを検証する
    /// （`gemm.rs::validate_gemm_dims` 参照）。この検証は GPU 起動前の
    /// A03 インジェクション対策（外部由来の形状値を境界チェックなしに
    /// カーネル引数へ渡さない。`.claude/rules/security.md`）を兼ねる。
    InvalidShape { detail: String },

    /// elementwise 演算（`elementwise.rs::CudaElementwise`）のホスト側形状
    /// 検証、および GEMM epilogue の bias 長検証（`gemm.rs::run_tiled_bias_act_f32`）
    /// が拒否した入力。
    ///
    /// `InvalidShape` の `Display` 実装は "invalid GEMM shape" 接頭辞を
    /// 固定で付けるため、elementwise（`add`／`mul`／`relu`／`exp`／`tanh`）や
    /// bias 長不一致の失敗を `InvalidShape` で表すと `to_string()` 経由の
    /// エラーマッピングが GEMM 形状エラーと誤表示してしまう
    /// （codex-review 指摘・イシュー #599 PR #688 レビュー）。GEMM 本体の
    /// 形状検証（`m*k`／`k*n` 一致・オーバーフロー等）とは別 variant に
    /// 分離し、`Display` メッセージも専用文言にする。
    InvalidElementwiseShape { detail: String },

    /// `elementwise.rs::function_for_binary`／`function_for_unary` が
    /// `BinaryElementwiseOp`／`UnaryElementwiseOp`（いずれも
    /// `#[non_exhaustive]`）の未知 variant を受け取った場合に返す
    /// （イシュー #1584。advisor 指摘: 未知 variant を `_ =>` で
    /// `Add`／`Relu` へフォールバックする実装は、将来 variant が
    /// 追加された際に「別の演算を代わりに計算して黙って成功する」
    /// fail-open になる。`Activation` 系〈`gemm_bias_act` 等〉が未知
    /// variant を明示的に拒否する既存方針と揃える）。
    UnsupportedElementwiseOp { detail: String },

    /// 転置カーネル起動 API（`transpose.rs::CudaTranspose`）のホスト側形状
    /// 検証が拒否した入力。
    ///
    /// `validate_transpose_dims`／`validate_transpose_output_len`（素朴・
    /// smem 転置の `src.len()==m*n`／`dst.len()==out_m*out_n` 検証）と
    /// `validate_tiled_transposed_gemm_dims`（GEMM epilogue 融合転置の
    /// `a.len()==m*k`／`b.len()==k*n` 検証）が対象。転置は GEMM 本体
    /// （`InvalidShape`）でも elementwise／bias（`InvalidElementwiseShape`）
    /// でもないため、`Display` メッセージの誤表示（Cursor Bugbot 指摘・
    /// PR #690）を避けて独立 variant に分離する。GEMM epilogue 融合転置
    /// （`m`/`n`/`k` を持つ）が `InvalidShape` と紛らわしい構造を持つ点は
    /// 承知のうえで、あくまで転置 API（`transpose.rs`）の検証であることを
    /// 優先し本 variant に統一する。
    InvalidTransposeShape { detail: String },

    /// reduction 起動 API（`reduce.rs::CudaReduce`）のホスト側形状・
    /// 範囲検証（`outer`/`axis_len`/`inner`/`numel`/`num_partials` の
    /// `i32::MAX` 上限・`checked_mul` オーバーフロー）が拒否した入力
    /// （イシュー #1584）。`InvalidShape`（GEMM）・`InvalidElementwiseShape`
    /// （elementwise／bias）・`InvalidTransposeShape`（転置）と同じ理由で
    /// 独立 variant に分離し `Display` メッセージの誤表示を避ける。
    InvalidReduceShape { detail: String },

    /// reduction（`reduce.rs::CudaReduce`／`arg_reduce.rs::
    /// CudaArgReduce`）の縮約対象要素数が 0（イシュー #1584・#1720・
    /// #1948）。`max`／`min`／`argmax`／`argmin` は単位元を持たない
    /// ため、`backend-cpu::reduction::ReduceError::EmptyReduction` と
    /// 同一の意味論・`Display` 文言（`ops.rs` が
    /// `BackendError::KernelLaunchFailed` へ写像する際に CPU 側と同一
    /// の `"empty reduction for op \"{op}\""` 文字列を再現する）で表す。
    /// `op` は失敗した演算名（`"max"`／`"min"`／`"argmax"`／`"argmin"`。
    /// `sum` は単位元 `0.0` を持つため到達しない）。
    EmptyReduction { op: &'static str },

    /// `argmax`／`argmin`（`arg_reduce.rs::CudaArgReduce`）の対象サイズが
    /// バックエンド固有の上限（カーネル引数型 `int` の範囲〈`i32::MAX`〉
    /// を全軸縮約の `numel`／`chunk_len`／`num_chunks`、単一軸縮約の
    /// `outer`／`axis_len`／`inner` のいずれかが超過）を超過した
    /// （イシュー #1948。Cursor Bugbot 指摘・PR #2005 の是正）。
    /// `InvalidReduceShape`（`reduce.rs::CudaReduce` と共用する形状検証・
    /// `checked_mul` オーバーフロー等の内部契約違反）とは異なり、これは
    /// 有効な形状の巨大テンソルがこのカーネル実装の容量を超えるだけの
    /// 「このカーネルでは非対応」ケースであるため、`ScanSizeLimitExceeded`
    /// ／`UniqueSizeLimitExceeded`／`BatchNormSizeLimitExceeded` と同じ
    /// 設計判断で独立 variant に分離する。`ops.rs::CudaBackendOps::
    /// argmax`／`argmin` は本 variant のみを [`fandhe_ai_tensor_core::
    /// device::BackendError::Unsupported`] へ写像し
    /// `fandhe_ai_autodiff::grad::argext_with_fallback` のホスト
    /// フォールバック（`eval::argmax`／`argmin`）へ委ねる。
    ArgReduceSizeLimitExceeded { detail: String },

    /// gather／scatter 起動 API（`gather_scatter.rs::CudaGatherScatter`）
    /// のホスト側検証（`checked_numel` の要素数積オーバーフロー・
    /// `i32::MAX` 上限・`index`／`input`／`src` の長さが shape から導出
    /// した期待長と一致しないこと）が拒否した入力（イシュー #1777）。
    /// `InvalidReduceShape` と同じ理由で独立 variant に分離し `Display`
    /// メッセージの誤表示を避ける。`input`／`index`／`src` の rank・軸
    /// 整合（`gather_out_shape`／`scatter_out_shape`）は呼び出し元
    /// `ops.rs` が事前検査済みの契約のため、本 variant は主に長さ・
    /// オーバーフローに関する起動前検証の失敗を表す。
    InvalidGatherScatterShape { detail: String },

    /// `unique`（`unique.rs::CudaUnique`）の起動前検証（ホスト側
    /// 検証）が拒否した入力（イシュー #1734）。`InvalidGatherScatterShape`
    /// と同じ理由で独立 variant に分離する。要素数が 0 または 1 の
    /// 自明ケース（早期 return）以外で、`padded`（次の 2 のべき乗）が
    /// `i32::MAX` を超える、またはホストスライス長が期待長と一致しない
    /// といった内部契約違反を表す（`ops.rs` は本 variant を
    /// `BackendError::KernelLaunchFailed` へ写像する——ホスト側検証の
    /// 失敗であり `UniqueSizeLimitExceeded` とは異なりバックエンド固有
    /// 上限の超過ではないため）。
    InvalidUniqueShape { detail: String },

    /// `unique` の対象サイズがバックエンド固有の上限（本実装では
    /// ビットニックソートに必要な `padded`〈次の 2 のべき乗〉が
    /// カーネル引数型 `int` の範囲〈`i32::MAX`〉を超える場合）を
    /// 超過した（イシュー #1734）。`ops.rs::CudaBackendOps::unique` は
    /// 本 variant のみを [`fandhe_ai_tensor_core::device::BackendError::
    /// Unsupported`] へ写像し `Var::unique` のホストフォールバック
    /// （`eval::unique`）へ委ねる（`InvalidUniqueShape`〈内部契約違反〉
    /// はホストフォールバックへ流さず伝播させる方針との対比。
    /// `docs/unique-facade-exposure-decision.md` §3.1 参照）。
    UniqueSizeLimitExceeded { n: usize, limit: usize },

    /// scan（`scan.rs::CudaScan`。累積和／累積積）起動 API のホスト側
    /// 検証（`outer`／`axis_len`／`inner` の乗算オーバーフロー・入力
    /// スライス長が `numel` と不一致）が拒否した入力（イシュー #1740）。
    /// `InvalidGatherScatterShape` と同じ理由で独立 variant に分離する。
    /// 呼び出し元 `ops.rs` が `reduce_out_shape` で `dim` を事前検査
    /// 済みの契約のため、本 variant は主に起動前検証の防御的経路。
    InvalidScanShape { detail: String },

    /// scan の対象サイズがバックエンド固有の上限（カーネル引数 `int`
    /// の範囲〈`i32::MAX`〉を `lanes`／`axis_len`／`inner`／`numel` の
    /// いずれかが超過）を超過した（イシュー #1740）。`ops.rs::
    /// CudaBackendOps::cumsum`／`cumprod` は本 variant のみを
    /// [`fandhe_ai_tensor_core::device::BackendError::Unsupported`] へ
    /// 写像し `Var::cumsum`／`cumprod` のホストフォールバック
    /// （`eval::cumsum_along`／`cumprod_along`）へ委ねる
    /// （`UniqueSizeLimitExceeded` と同じ設計判断）。
    ScanSizeLimitExceeded { detail: String },

    /// `sort`／`topk`（`sort.rs::CudaSort`）の起動前検証（ホスト側検証）
    /// が拒否した入力（イシュー #1741）。`InvalidUniqueShape` と同じ
    /// 理由で独立 variant に分離する。カーネル引数への `i64` 変換失敗・
    /// `out_len > dim_size`・`input.len()` 不一致等の内部契約違反を表す
    /// （`ops.rs` は本 variant を `BackendError::ShapeMismatch(ShapeError::
    /// ElementCountOverflow)` へ写像する——ホスト側検証の失敗であり
    /// `SortSizeLimitExceeded` とは異なりバックエンド固有上限の超過では
    /// ないため）。**`dim_size` が `i32::MAX` を超える場合**は本 variant
    /// ではなく [`CudaError::SortDimSizeTooLarge`] を使う（PR #1844
    /// codex-review 指摘の是正: 両者を `InvalidSortShape` へ一括で畳み
    /// 込むと `ops.rs` 側で `ShapeError::ElementCountOverflow` へ一律
    /// 写像され、CPU 参照実装（`backend-cpu::sort_topk`）が同じ状況
    /// （`i32::try_from` 失敗）で返す `ShapeError::IndexRangeOverflow`
    /// とバックエンド間でエラー variant が食い違う）。
    InvalidSortShape { detail: String },

    /// `sort`／`topk`（`sort.rs::CudaSort`）の起動前検証で `dim_size`
    /// （ソート対象軸の長さ）がカーネル引数型の範囲（`i32::MAX`）を
    /// 超えた（イシュー #1741・PR #1844 codex-review 指摘の是正）。
    /// `crate::sort_model::SortPrepareError::DimSizeTooLarge` と同一の
    /// 意味論を独立 variant として保持する（`InvalidSortShape` へ畳み
    /// 込まない）。CPU 参照実装（`backend-cpu::sort_topk`）が同じ状況
    /// （軸内添字を `i32` へ変換する際の `i32::try_from` 失敗）で返す
    /// `fandhe_ai_tensor_core::ShapeError::IndexRangeOverflow` と一致
    /// させるため、`ops.rs` は本 variant のみ
    /// `BackendError::ShapeMismatch(ShapeError::IndexRangeOverflow { .. })`
    /// へ写像する（`InvalidSortShape` の `ElementCountOverflow` 写像とは
    /// 区別する）。
    SortDimSizeTooLarge { dim_size: usize },

    /// `sort`／`topk` の合成キー配列長（`lines * padded`）がバックエンド
    /// 固有上限（本実装ではビットニックソートに必要な `padded`〈次の
    /// 2 のべき乗〉を含む `lines * padded` がカーネル引数型の範囲
    /// 〈`i32::MAX`〉を超える場合）を超過した（イシュー #1741）。
    /// `ops.rs::CudaBackendOps::sort`／`topk` は本 variant のみを
    /// [`fandhe_ai_tensor_core::device::BackendError::Unsupported`] へ
    /// 写像し `Var::sort`／`Var::topk` のホストフォールバック
    /// （`eval::sort`／`eval::topk`）へ委ねる。
    SortSizeLimitExceeded { total: usize, limit: usize },

    /// f16 WMMA GEMM（`gemm_wmma.rs::CudaWmmaGemm`）が、Tensor Core（WMMA）
    /// の要件を満たさないデバイス上で要求された。
    ///
    /// WMMA f16 経路は compute capability 7.0 以降を要求する（設計メモ
    /// `docs/cuda-tensor-core-design.md` 7 節「ディスパッチ規則への引き渡し
    /// 事項」）。`CudaWmmaGemm::new` は NVRTC コンパイルを試みる前に
    /// `CudaDevice::compute_capability()` でこの下限を検査し、満たさない
    /// 場合は本 variant を返す（対応する tiled 経路へのフォールバック判断は
    /// TASK-11.2／#66 のディスパッチ規則側の責務であり、本クレートでは
    /// 判定のみを行う）。
    TensorCoreUnsupported { detail: String },

    /// WMMA(TF32) GEMM カーネル（`kernels::WMMA_TF32_F32`）が `CudaGemm::new`
    /// 時点でコンパイル・ロードに失敗しており、`run_wmma_tf32` を呼べない
    /// 状態であることを表す。
    ///
    /// `WMMA_TF32_F32` は `#include <mma.h>`（NVRTC の include パス解決が
    /// 必要）と compute capability 8.0 以降を要求するため、naive/tiled の
    /// 4 カーネル（`#include` を使わず全 compute capability で成立）より
    /// 失敗しうる環境が広い（レビュー指摘 #62。実機での `<mma.h>` 解決は
    /// 未検証）。`CudaGemm::new` はこの失敗を `Err` として早期 return せず
    /// 本 variant の detail として保持し、naive/tiled 4 カーネルの可用性を
    /// 道連れにしない（`gemm.rs::CudaGemm::new` ドキュメンテーションコメント
    /// 参照）。
    WmmaUnavailable { detail: String },

    /// tiled pipeline GEMM カーネル（イシュー #1033・
    /// `kernels_tiled_pipeline::tiled_pipeline_f32_source()`）が
    /// `CudaGemm::new` 時点でコンパイル・ロードに失敗しており、
    /// `run_tiled_pipeline_f32` を呼べない状態であることを表す。
    ///
    /// cp.async（`cp.async.cg.shared.global`/`commit_group`/`wait_group`）
    /// は sm_80（Ampere）以降限定のため、naive/tiled の 5 カーネルより
    /// 失敗しうる環境が広い（`WmmaUnavailable` と同じ理由）。`CudaGemm::new`
    /// はこの失敗を `Err` として早期 return せず本 variant の detail として
    /// 保持し、naive/tiled 5 カーネルの可用性を道連れにしない。
    TiledPipelineUnavailable { detail: String },

    /// `CudaGemm::launch_tiled_pipeline_f32`（`internal-diagnostics`
    /// feature 限定の常駐 API。既定 feature 構成の rustdoc からは非公開の
    /// ためリンク化しない）に渡された
    /// `TiledPipelineFunction`、または `a_dev`/`b_dev`/`c_dev`
    /// （`CudaSlice`）のいずれかが、この `CudaGemm` インスタンスの
    /// `stream`（＝生成元 `CudaDevice`）とは異なる `CudaContext` から
    /// 生成されたことを表す（codex-review P1・P0 指摘・PR #1071）。
    ///
    /// `compile_tiled_pipeline_variant` は任意の `CudaDevice` からハンドル
    /// を生成でき、`CudaSlice` も任意の `CudaDevice` で確保したものを
    /// safe Rust から渡せてしまうため、複数 GPU・複数 context 利用時に
    /// 別 context 由来のハンドル・バッファを渡せてしまう。context 固有の
    /// `CUfunction`・デバイスポインタと別 context の `stream` を
    /// 混在させた `unsafe` launch は invalid device context・実質的な
    /// UB／OOB リスクに到達しうるため、`launch_tiled_pipeline_f32` は
    /// 起動前に `func` と 3 バッファそれぞれの `Arc<CudaContext>` の
    /// ポインタ同一性を個別に検証し、いずれか 1 つでも不一致なら
    /// この variant で fail-closed に拒否する
    /// （`gemm.rs::TiledPipelineFunction` のドキュメンテーションコメント・
    /// `launch_tiled_pipeline_f32` 本体のコメント参照）。
    TiledPipelineContextMismatch { detail: String },

    /// VJP 専用 NT/TN 転置入口（イシュー #1214）の smem 転置カーネル
    /// （`gemm.rs::CudaGemm::transpose_smem_f32`）が `CudaGemm::new`
    /// 時点でコンパイル・ロードに失敗しており、`run_tiled_f32_nt`／
    /// `run_tiled_f32_tn`／`launch_tiled_f32_resident_nt` を呼べない
    /// 状態であることを表す。転置カーネル自体は `#include` を使わず
    /// 全 compute capability で成立するため通常は起きないが、`wmma_tf32`
    /// 等と同じ fail-soft 方針（`CudaGemm::new` の早期 return には合流
    /// させず naive/tiled 系の可用性を道連れにしない）を踏襲するため
    /// 型としては用意する。呼び出し元（`ops.rs`）はこの variant を
    /// 受け取った場合 `contiguous()` 経由の従来経路へフォールバックし、
    /// `GEMM_HOST_REPACK_COUNT` を計上する契約（`docs/matmul-vjp-zero-
    /// copy-decision.md` §4.3）。
    TransposeEntryUnavailable { detail: String },

    /// カーネルソースのテンプレート展開（`kernels_mma::render_mma_f16`・
    /// `kernels_wmma_opt::render_wmma_tf32_opt`／`render_wmma_f16_opt`。
    /// イシュー #516）に渡された shape／タイル／段数の構成値が、境界検査・
    /// 共有メモリ予算・整列制約等の不変条件を満たさないケースを表す。
    ///
    /// レンダラは文字列組み立てより前にこれらの不変条件を検査し、違反時は
    /// 実際に NVRTC へ渡すことなく本 variant で早期拒否する（A03 対策。
    /// 不正な構成値がそのままカーネルソースへ焼き込まれるのを防ぐ。
    /// `.claude/rules/security.md`）。既定 config はコンパイル時 const
    /// アサーションで別途保証されるため、本 variant は非既定 config
    /// （後続 #519 の次元別静的化選択・#521 の段数逆算等が生成する構成）
    /// を検証する経路でのみ返る。
    InvalidKernelConfig { detail: String },

    /// カーネル特化パラメータ記述子（[`crate::CudaKernelDescriptor`]）の
    /// 構築時、ブロックタイル寸法（BM/BN/BK）・パイプライン段数が
    /// ゼロ値で渡された。
    ///
    /// イシュー #504（Phase C-1）: metal-flash-attention の
    /// `Optional + fatalError` 方式（未確定パラメータのまま descriptor を
    /// 使うと実行時に fatal error）を、Rust では「非ゼロを要求する
    /// コンストラクタ + 型付きエラー」で置き換える。`NonZeroU32::new` が
    /// `None` を返した場合にのみこの variant を返し、`unwrap`/`expect` に
    /// よる panic 経路は持たない（`.claude/rules/coding-rust.md`
    /// 「本番経路で `unwrap()`/`expect()` を使わない」）。
    InvalidKernelDescriptor { detail: String },

    /// コンパイルキャッシュのルートディレクトリ（`nvrtc.rs::cache_root`）が
    /// 解決できない。
    ///
    /// イシュー #506（Phase C-2）: `RUST_AI_CUDA_CACHE_DIR` / `XDG_CACHE_HOME`
    /// / `HOME` のいずれからもキャッシュルートを導けない場合（全環境変数
    /// 欠落）、`RUST_AI_CUDA_CACHE_DIR` に空文字列・相対パスが指定された
    /// 場合、または解決結果（3 分岐いずれも）がコンパイル時ワークスペース
    /// ルート配下に字句上収まる場合（PR #659 codex-review P0 指摘。
    /// `resolve_cache_root`／`path_lexically_within` 参照）に返る。相対
    /// パスを許すとカレントディレクトリ（リポジトリツリー内でありうる）
    /// 配下にキャッシュが作られ、「キャッシュルートはリポジトリツリー外」
    /// 要件（security.md・runner workspace に成果物を残さない方針）に
    /// 反するため fail-closed で拒否する（panic 経路は持たない）。
    /// containment 検証はシンボリックリンク非対応の字句比較に留まり、
    /// シンボリックリンク対応の `canonicalize` 再検証は C-3（#509）が
    /// 実ディレクトリ作成・オープン時点で担う。
    CacheDirUnavailable { detail: String },

    /// コンパイルキャッシュへの実際の fs I/O（一時ディレクトリ作成・
    /// 書き込み・fsync・アトミック rename）が失敗した。
    ///
    /// イシュー #509（Phase C-3）: `nvrtc.rs::store_cache_entry_in`／
    /// `load_cache_entry_in`／`ensure_cache_root` が返す。`CacheDirUnavailable`
    /// が「ルート**パス**を解決できない」（fs I/O 前の純粋なパス計算の
    /// 失敗）を表すのに対し、本 variant は「解決済みパスに対する実際の
    /// fs 操作」が失敗したケースに限定する（責務分離）。並行プロセスに
    /// よる rename 競合（他プロセス先着）は本 variant を返さず正常系
    /// （`Ok`）として吸収する契約（`store_cache_entry_in` ドキュメンテー
    /// ションコメント参照）であり、本 variant は「1 回限りの破損置換
    /// 再試行も失敗した」等の fail-closed 経路にのみ現れる。panic 経路は
    /// 持たない（`.claude/rules/coding-rust.md` 「本番経路で
    /// `unwrap()`/`expect()` を使わない」）。
    CacheIo { detail: String },

    /// 融合 RMSNorm 順伝播カーネル起動 API（`rmsnorm.rs::CudaRmsNorm`）の
    /// ホスト側形状・数値検証が拒否した入力。
    ///
    /// イシュー #592: `rows*hidden == x.len()`（checked 乗算）・
    /// `w.len() == hidden`（`w` 指定時）・`numel/rows/hidden` が
    /// `i32::MAX`（カーネル引数の `int rows`／`int hidden` 契約）に
    /// 収まること・`eps` が有限値（`is_finite()`）であることを起動前に
    /// 検証する（OWASP A03。`elementwise.rs::InvalidElementwiseShape` と
    /// 同じ「専用 variant で `Display` メッセージの誤表示を避ける」方針。
    /// `error.rs` 冒頭の `InvalidElementwiseShape` ドキュメンテーション
    /// コメント参照）。
    InvalidRmsNormShape { detail: String },

    /// プロセス内 LRU カーネルモジュールキャッシュ（`module_cache.rs`。
    /// イシュー #511・Phase C-4）の容量設定 `RUST_AI_CUDA_MODULE_CACHE_CAPACITY`
    /// が不正だった。
    ///
    /// `resolve_module_cache_capacity` は 10 進整数 `1..=1024` のみを許容し、
    /// 空文字列・非数値・`0`・範囲外・非 UTF-8 は本 variant で fail-closed に
    /// 拒否する（A03 対策。`CacheDirUnavailable`〈`resolve_cache_root`〉と
    /// 同じ「外部プロセス環境変数由来の入力を明示検証する」方針。
    /// `.claude/rules/security.md`）。panic 経路は持たない。
    InvalidModuleCacheCapacity { detail: String },

    /// プロセス内 LRU カーネルモジュールキャッシュ（`module_cache.rs`。
    /// イシュー #511・Phase C-4）を保護する `Mutex` が poison していた
    /// （別スレッドがロック保持中に panic した場合にのみ発生。本クレートの
    /// 臨界区間自体は `unwrap`/`expect` を持たないため通常到達しない）。
    ///
    /// `.claude/rules/coding-rust.md`「本番経路で `unwrap()`/`expect()` を
    /// 使わない」に従い、`lock().unwrap()` で panic させず本 variant へ
    /// 写像する（キャッシュはあくまで最適化であり、取得できなければ
    /// キャッシュなしの縮退運転〈`kernels_mma.rs::RenderedMmaKernel::compile`
    /// の fail-safe 方針〉へフォールバックすればよい）。
    ModuleCacheUnavailable { detail: String },

    /// online softmax 順伝播カーネル起動 API（`softmax.rs::CudaSoftmax`）の
    /// ホスト側形状検証が拒否した入力。
    ///
    /// イシュー #594: `rows*cols == x.len()`（checked 乗算）・
    /// `numel/rows/cols` が `i32::MAX`（カーネル引数の `int rows`／
    /// `int cols` 契約）に収まることを起動前に検証する（OWASP A03。
    /// `InvalidRmsNormShape` と同じ「専用 variant で `Display` メッセージの
    /// 誤表示を避ける」方針。本 variant 上部の `InvalidRmsNormShape`
    /// ドキュメンテーションコメント参照）。
    InvalidSoftmaxShape { detail: String },

    /// 起動ヘルパーが、呼び出し元の配置（バッファの先頭 offset 等）では整列前提を満たせないと判断し、
    /// 黙って別経路へ落とさずに拒否した（イシュー #4507。承認条件 5(f)。softmax の `cols % 4 == 0` かつ
    /// 先頭 offset が 4 の倍数でない場合）。入力不正ではなく「この配置は未対応」の意味で、
    /// `BackendError::Unsupported` へ写像する。
    UnsupportedLaunchLayout { detail: String },

    /// プロセス内キャッシュ（`context_cache.rs`。イシュー #929）が
    /// [`crate::device::CudaDevice`]・[`crate::gemm::CudaGemm`]・
    /// [`crate::elementwise::CudaElementwise`]・[`crate::rmsnorm::CudaRmsNorm`]・
    /// [`crate::softmax::CudaSoftmax`] を保持する `Mutex` が poison していた
    /// （別スレッドがロック保持中に panic した場合にのみ発生。本クレートの
    /// 臨界区間自体は `unwrap`/`expect` を持たないため通常到達しない）。
    ///
    /// `ModuleCacheUnavailable`（`module_cache.rs`）と同じ変換方針だが、
    /// 対象が異なる別キャッシュのため独立 variant とする（`Display`
    /// メッセージの誤表示を避ける。`InvalidElementwiseShape` 等と同じ
    /// 「専用 variant」方針）。`.claude/rules/coding-rust.md`「本番経路で
    /// `unwrap()`/`expect()` を使わない」に従い panic させない。
    ContextCacheUnavailable { detail: String },

    /// 分解系線形代数カーネル（cholesky・eigh）が `status` で入力起因の失敗を
    /// 報告した（cholesky: 対称正定値でない、eigh: 巡回 Jacobi が反復上限内に
    /// 収束しない。イシュー #3136・監査記録 `docs/gpu-linalg-kernel-launch-unsafe-audit.md`
    /// 不変条件 (f)）。`ops.rs::map_linalg_factor_error` が
    /// `BackendError::InvalidArgument` へ写像し、CPU 参照実装と同じエラー分類で
    /// 利用者へ届く。ドライバ障害ではないため ordinal の poison 対象にならない。
    LinalgInvalidArgument { detail: String },

    /// 分解系線形代数カーネルの `status`／`refl_valid` が契約外の値だった
    /// （初期 sentinel のまま＝カーネルが書かなかった、または想定外の値。
    /// イシュー #3136・A08 fail-closed）。成功扱いにせず `ops.rs` 側で
    /// `KernelLaunchFailed` へ落とす。
    LinalgKernelStatusInvalid { detail: String },

    /// `crate::gemm_mma::CudaMmaGemm::launch_f16_pooled`／
    /// `crate::gemm_mma::CudaMmaGemm::download_f16_pooled`（イシュー
    /// #1153。`internal-diagnostics` feature 限定の診断専用入口。
    /// feature 既定 off のため intra-doc link にはしない —
    /// `cargo doc --workspace --no-deps`〈feature 既定 off〉では
    /// これらのアイテムが存在せず `rustdoc::broken-intra-doc-links`
    /// で fail するため。PR #1200 CI 実測・codex-review 指摘対応）に
    /// 渡された `crate::pool::PooledF16Buffer` が、呼び出し先
    /// `CudaMmaGemm` インスタンスの `stream`（＝生成元 `CudaDevice`）とは
    /// 異なる `CudaContext` から確保されたことを表す（codex-review P0
    /// 指摘。PR #1200 レビュー）。
    ///
    /// `PooledF16Buffer` は不透明な公開ラッパーだが、内部の
    /// `pool.rs::CudaAllocator`（`context_cache::cached_allocator`
    /// 経由でプロセスワイドに複数 `CudaContext` 分キャッシュされうる）が
    /// 確保した任意の `CudaContext` 由来のバッファを safe Rust から
    /// どの `CudaMmaGemm` インスタンスへも渡せてしまう。複数 GPU・複数
    /// `CudaContext` 利用時に別 context 由来のバッファを混在させると、
    /// context 固有のデバイスポインタと本インスタンスの `stream` を
    /// 混在させた `unsafe` kernel launch／readback に到達し、invalid
    /// device context・実質的な UB／OOB リスクを招く（`gemm.rs::
    /// TiledPipelineFunction` 検証・`CudaError::
    /// TiledPipelineContextMismatch` と同型の脅威モデル・同型の対処。
    /// `gemm.rs::CudaGemm::launch_tiled_pipeline_f32` ドキュメンテーション
    /// コメント「バッファ生成元 context の検証」参照）。
    ///
    /// `launch_f16_pooled`・`download_f16_pooled` は起動・readback 前に
    /// `PooledCudaHandle::context()`（`pool.rs`）のポインタ同一性を
    /// `self.stream.context()` と fail-closed に検証し、不一致ならこの
    /// variant を返して `unsafe` 呼び出しへ到達させない。
    PooledBufferContextMismatch { detail: String },

    /// managed memory（`cuMemAllocManaged`）配置が opt-in で要求された
    /// （`crate::placement::managed_placement_enabled()`）にもかかわらず、
    /// 対象デバイスが非対応（`crate::device::CudaDevice::
    /// managed_memory_supported()` が `false`）だったことを表す
    /// （イシュー #1352）。
    ///
    /// **意図的に非 `Driver` variant とする**: `cudarc::driver::safe::
    /// unified_memory::CudaContext::alloc_unified` 自身も `MANAGED_MEMORY`
    /// 属性を検査し非対応なら `DriverError(CUDA_ERROR_NOT_PERMITTED)` を
    /// 返すが、このエラーコードは `context_cache::classify_cuda_result`
    /// の operation-local 一覧に含まれないため sticky（ordinal を poison
    /// する）扱いになってしまう。`memory.rs` の managed 確保経路は driver
    /// 呼び出しの**前**に `managed_memory_supported()` を検査し、非対応
    /// デバイスではこの variant を driver 呼び出しに到達させず返す。
    /// `map_cuda_error`／`map_cuda_alloc_error` は本 variant を
    /// `BackendError::Unsupported` へマップする（`memory.rs` 参照）。
    ManagedMemoryUnsupported { detail: String },

    /// 3×TF32 split-single 経路（`gemm_mma_tf32x3.rs::CudaMmaTf32x3Gemm::
    /// run_tf32x3`。イシュー #1355）へ渡された A・B のいずれかに
    /// (1) 非有限値（`NaN`／`±inf`）が含まれていた、または
    /// (2) 有限値だが TF32（10 bit 仮数）丸めで `±inf` へオーバーフロー
    /// する値が含まれていたことを表す（codex-review 指摘。PR #1400。
    /// (2) は PR #1400 スレッド PRRT_kwDOTuUCJc6f01d6 で追加）。
    ///
    /// 本経路は `MMA_TF32X3_SPLIT`（`kernels_mma_tf32x3.rs`）でオペランド
    /// を `hi = round_tf32(v)`／`lo = round_tf32(v - hi)` の hi/lo 2 語へ
    /// レジスタ段で分割する。(1) `v` が非有限（`±inf`／`NaN`）の場合、
    /// または (2) `v` は有限でも仮数の丸め上げが指数へ繰り上がり
    /// `hi = round_tf32(v)` 自体が `±inf` になる場合（`f32::MAX` 等。
    /// `gemm_mma_tf32x3.rs::tf32_round_overflows` 参照）、いずれも
    /// `v - hi` は `inf - inf = NaN` 等の不定形になり `lo` が汚染される
    /// うえ、その `lo` が有限な相手オペランドと `mma.sync` で乗算される
    /// 際に `inf * 0 = NaN` のような偽の `NaN` を生みうる（IEEE 754 の
    /// 仕様上、单一 TF32／FP32 厳密経路が返す `±inf`／有限値と異なり
    /// 本来非有限であるべきでない要素まで `NaN` に汚染しうるため、
    /// 単純な `lo=0` 代入では契約を回復できない）。この不整合は
    /// split-single 近似固有の限界であり GPU 上で安価に補正できないため、
    /// `run_tf32x3` はカーネル起動前にホスト側で A・B の全要素を
    /// `f32::is_finite()` 検査に加え `tf32_round_overflows` 検査し、
    /// いずれかに該当する値が 1 つでもあればこの variant で fail-closed
    /// に拒否する（CPU・単発 TF32 経路は `±inf` をそのまま返す契約の
    /// ため、3×TF32 経路のみ明示的に未対応入力として扱う。
    /// `docs/cuda-tf32x3-split-single-decision.md` 追補）。
    NonFiniteInput { detail: String },

    /// 公開低レベル GEMM API（`gemm.rs::CudaGemm::with_driver_call`）が
    /// `context_cache::begin_driver_call`（CUDA Graph capture 排他制御。
    /// イシュー #1349）に入場を拒否されたことを表す（codex-review P0
    /// 指摘対応・PR #1390 是正: `run_naive_f32`／`run_tiled_f32` 等の
    /// 公開低レベル演算が capture 排他へ一切参加していなかった欠陥への
    /// 対策）。
    ///
    /// `context_cache::begin_driver_call` が返す [`fandhe_ai_tensor_core::
    /// device::BackendError`] の中で本 variant に対応するのは主に
    /// `DeviceContextCaptureInProgress`（別スレッドが capture 中の
    /// 一過性の競合）だが、`DeviceContextPoisoned`／
    /// `DeviceContextUnrecoverable`／`DeviceContextRetiring`（恒久的な
    /// ordinal 状態）も同じ経路で拒否されうるため、区別せず `detail` に
    /// 元エラーの `Display` 文字列を保持する統一 variant とする
    /// （`CudaGemm` は `ops.rs::CudaBackendOps` と異なり `DeviceParamStore`
    /// の poison 一過性判定〈`device_store.rs`〉の対象外であり、本 crate
    /// 内で `BackendError` variant ごとの再試行可否を区別する呼び出し元が
    /// 現状存在しないため、型を素通しせず detail 文字列へ畳み込む）。
    CaptureExclusionRejected { detail: String },

    /// interpolate 起動 API（`interpolate.rs::CudaInterpolate`）の
    /// ホスト側検証（`checked_numel` の要素数積オーバーフロー・
    /// `i32::MAX` 上限・`input` の長さが `in_shape` から導出した期待長
    /// と一致しないこと）が拒否した入力（イシュー #1757）。
    /// `InvalidGatherScatterShape` と同じ理由で独立 variant に分離
    /// する。`input.shape()`／`size` の rank 整合
    /// （`interpolate_out_shape`）は呼び出し元 `ops.rs` が事前検査
    /// 済みの契約のため、本 variant は主に長さ・オーバーフローに
    /// 関する起動前検証の失敗を表す。
    InvalidInterpolateShape { detail: String },
    /// pad 起動 API（`constant_pad.rs::CudaConstantPad`）のホスト側検証
    /// （`checked_numel` の要素数積オーバーフロー・`i32::MAX` 上限・
    /// `input` の長さが `in_shape` から導出した期待長と一致しないこと）
    /// が拒否した入力（イシュー #1756）。`InvalidGatherScatterShape` と
    /// 同じ理由で独立 variant に分離する。`input.shape()`／`pads` の
    /// rank 整合（`pad_out_shape`）は呼び出し元 `ops.rs` が事前検査済み
    /// の契約のため、本 variant は主に長さ・オーバーフローに関する
    /// 起動前検証の失敗を表す。
    InvalidConstantPadShape { detail: String },

    /// im2col／col2im 起動 API（`im2col.rs::CudaIm2col`）のホスト側検証
    /// （`checked_numel` の要素数積オーバーフロー・ホストスライス長が
    /// `in_shape`／`col_shape` から導出した期待長と不一致・`P` 軸が
    /// `conv_out_len` から再計算した `h_out*w_out` と不一致）が拒否
    /// した入力（イシュー #1766）。`InvalidScanShape` と同じ理由で
    /// 独立 variant に分離する。`input.shape()`／`params` の rank 整合
    /// （`im2col_out_shape`）は呼び出し元 `ops.rs` が事前検査済みの
    /// 契約のため、本 variant は主に長さ・オーバーフロー・内部整合に
    /// 関する起動前検証の失敗を表す。
    InvalidIm2colShape { detail: String },

    /// im2col／col2im の対象サイズがバックエンド固有の上限（形状
    /// パラメータのいずれかがカーネル引数型 `int` の範囲
    /// 〈`i32::MAX`〉を超える場合）を超過した（イシュー #1766）。
    /// `ops.rs::CudaBackendOps::im2col`／`col2im` は本 variant のみを
    /// [`fandhe_ai_tensor_core::device::BackendError::Unsupported`] へ
    /// 写像し `fandhe_ai_autodiff::grad::im2col_with_fallback`／
    /// `col2im_with_fallback` のホストフォールバック（`eval::im2col`／
    /// `col2im`）へ委ねる（`ScanSizeLimitExceeded`／
    /// `UniqueSizeLimitExceeded` と同じ設計判断）。
    Im2colSizeLimitExceeded { detail: String },

    /// BatchNorm1d／2d 順伝播カーネル起動 API（`batch_norm.rs::
    /// CudaBatchNorm`）のホスト側形状・数値検証が拒否した入力
    /// （イシュー #1735）。`InvalidRmsNormShape` と同じ「専用 variant で
    /// `Display` メッセージの誤表示を避ける」方針: `eps` が有限かつ
    /// 非負・`n*c*spatial == x.len()`（checked 乗算）・`w`／`b`／
    /// `mean`／`var` の長さが `c` と一致（指定時）・`c *
    /// size_of::<f32>() <= isize::MAX`（`n=0, c=usize::MAX` のような
    /// 退化入力での `vec![0.0f32; c]` capacity overflow panic を防ぐ。
    /// CPU 側 `batch_norm::validate_batch_norm_launch`〈PR #1874
    /// codex-review P1〉と同じ対策）を起動前に検証する。
    InvalidBatchNormShape { detail: String },

    /// BatchNorm1d／2d の対象サイズがバックエンド固有の上限（`n`・
    /// `c`・`spatial`・`numel` のいずれかがカーネル引数型 `int` の範囲
    /// 〈`i32::MAX`〉を超える場合）を超過した（イシュー #1735）。
    /// `ops.rs::CudaBackendOps::batch_norm_train`／`batch_norm_infer`
    /// は本 variant のみを [`fandhe_ai_tensor_core::device::
    /// BackendError::Unsupported`] へ写像し `fandhe_ai_autodiff::
    /// grad::batch_norm_train_with_fallback`／
    /// `batch_norm_infer_with_fallback` のホストフォールバック
    /// （`eval::batch_norm_train_channels`／`batch_norm_infer_channels`）
    /// へ委ねる（`Im2colSizeLimitExceeded`／`UniqueSizeLimitExceeded`
    /// と同じ設計判断）。
    BatchNormSizeLimitExceeded { detail: String },

    /// MaxPool／AvgPool／AdaptiveAvgPool 起動 API（`pooling.rs::
    /// CudaPooling`）のホスト側形状・パラメータ検査（イシュー #1729）
    /// が拒否した入力。`InvalidIm2colShape` と同じ「専用 variant で
    /// `Display` メッセージの誤表示を避ける」方針: `kernel/stride/
    /// dilation >= 1`・`padding <= floor(kernel/2)`・空間軸（`H`／`W`）
    /// 非ゼロ・`dilation` による空窓拒否・`pool_out_len` の負分子
    /// 拒否・要素数積の overflow・ホストスライス長の不一致を起動前に
    /// 検証する（`docs/pooling-ops-design.md` §3／§4）。**イシュー
    /// #1729 実装時点では `ops.rs::CudaBackendOps` への override 配線
    /// が無いため（`pooling.rs` モジュール doc の「`ops.rs::CudaBackendOps` への未配線」節参照）、本 variant は
    /// 現時点でクレート内テストからのみ到達する**。
    InvalidPoolingShape { detail: String },

    /// MaxPool／AvgPool／AdaptiveAvgPool の対象サイズがバックエンド
    /// 固有の上限（形状パラメータのいずれかがカーネル引数型 `int` の
    /// 範囲〈`i32::MAX`〉を超える、または MaxPool の索引値域
    /// `H * W` が `i32::MAX` を超える場合）を超過した（イシュー
    /// #1729）。`Im2colSizeLimitExceeded`／`BatchNormSizeLimitExceeded`
    /// と同じ設計判断（`ops.rs` 配線後は `BackendError::Unsupported`
    /// へ写像しホストフォールバックへ委ねる想定）。
    PoolingSizeLimitExceeded { detail: String },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::DriverUnavailable { detail } => {
                write!(f, "CUDA driver library unavailable: {detail}")
            }
            CudaError::NvrtcUnavailable { detail } => {
                write!(f, "CUDA NVRTC library unavailable: {detail}")
            }
            // `cudarc::driver::result::DriverError`／`cudarc::nvrtc::CompileError`
            // は本クレートが依存する `cudarc` の feature 構成（driver／nvrtc／
            // dynamic-loading／f16。deps-policy.md 記載の 4 feature に限定し
            // `std` feature は有効化しない）では `std::fmt::Display`／
            // `std::error::Error` を実装しない（`std` feature でのみ
            // `#[cfg(feature = "std")]` 実装が有効になる。cudarc-0.19.8
            // src/driver/result.rs:73-81）。そのため `Debug` 表示に委ねる
            // （PoC-v2-3 の `CudaGemmError` と同じ方針。cuda/mod.rs:48・54）。
            CudaError::Driver(e) => write!(f, "cuda driver error: {e:?}"),
            CudaError::Compile(e) => write!(f, "nvrtc compile error: {e:?}"),
            CudaError::InvalidShape { detail } => {
                write!(f, "invalid GEMM shape: {detail}")
            }
            CudaError::InvalidElementwiseShape { detail } => {
                write!(f, "invalid elementwise/bias shape: {detail}")
            }
            CudaError::LinalgInvalidArgument { detail } => {
                write!(f, "linalg invalid argument: {detail}")
            }
            CudaError::LinalgKernelStatusInvalid { detail } => {
                write!(f, "linalg kernel status invalid: {detail}")
            }
            CudaError::UnsupportedElementwiseOp { detail } => {
                write!(f, "unsupported elementwise op: {detail}")
            }
            CudaError::InvalidTransposeShape { detail } => {
                write!(f, "invalid transpose shape: {detail}")
            }
            CudaError::InvalidReduceShape { detail } => {
                write!(f, "invalid reduce shape: {detail}")
            }
            CudaError::EmptyReduction { op } => {
                write!(f, "cannot compute {op} of an empty reduction")
            }
            CudaError::ArgReduceSizeLimitExceeded { detail } => {
                write!(f, "argmax/argmin size limit exceeded: {detail}")
            }
            CudaError::InvalidGatherScatterShape { detail } => {
                write!(f, "invalid gather/scatter shape: {detail}")
            }
            CudaError::InvalidUniqueShape { detail } => {
                write!(f, "invalid unique shape: {detail}")
            }
            CudaError::UniqueSizeLimitExceeded { n, limit } => {
                write!(f, "unique size limit exceeded: n={n} exceeds limit={limit}")
            }
            CudaError::InvalidScanShape { detail } => {
                write!(f, "invalid scan shape: {detail}")
            }
            CudaError::ScanSizeLimitExceeded { detail } => {
                write!(f, "scan size limit exceeded: {detail}")
            }
            CudaError::InvalidSortShape { detail } => {
                write!(f, "invalid sort/topk shape: {detail}")
            }
            CudaError::SortDimSizeTooLarge { dim_size } => {
                write!(
                    f,
                    "sort/topk dim_size too large for kernel argument: {dim_size}"
                )
            }
            CudaError::SortSizeLimitExceeded { total, limit } => {
                write!(
                    f,
                    "sort/topk size limit exceeded: total={total} exceeds limit={limit}"
                )
            }
            CudaError::TensorCoreUnsupported { detail } => {
                write!(f, "tensor core (WMMA) unsupported on this device: {detail}")
            }
            CudaError::WmmaUnavailable { detail } => {
                write!(f, "WMMA(TF32) GEMM kernel unavailable: {detail}")
            }
            CudaError::TiledPipelineUnavailable { detail } => {
                write!(f, "tiled pipeline GEMM kernel unavailable: {detail}")
            }
            CudaError::TiledPipelineContextMismatch { detail } => {
                write!(f, "tiled pipeline kernel context mismatch: {detail}")
            }
            CudaError::TransposeEntryUnavailable { detail } => {
                write!(f, "VJP transposed GEMM entry (NT/TN) unavailable: {detail}")
            }
            CudaError::InvalidKernelConfig { detail } => {
                write!(f, "invalid kernel template config: {detail}")
            }
            CudaError::InvalidKernelDescriptor { detail } => {
                write!(f, "invalid CUDA kernel descriptor: {detail}")
            }
            CudaError::CacheDirUnavailable { detail } => {
                write!(
                    f,
                    "CUDA kernel compile cache directory unavailable: {detail}"
                )
            }
            CudaError::CacheIo { detail } => {
                write!(f, "CUDA kernel compile cache I/O failed: {detail}")
            }
            CudaError::InvalidRmsNormShape { detail } => {
                write!(f, "invalid RMSNorm shape/argument: {detail}")
            }
            CudaError::InvalidModuleCacheCapacity { detail } => {
                write!(
                    f,
                    "invalid RUST_AI_CUDA_MODULE_CACHE_CAPACITY value: {detail}"
                )
            }
            CudaError::ModuleCacheUnavailable { detail } => {
                write!(f, "CUDA kernel module cache unavailable: {detail}")
            }
            CudaError::InvalidSoftmaxShape { detail } => {
                write!(f, "invalid softmax shape/argument: {detail}")
            }
            CudaError::UnsupportedLaunchLayout { detail } => {
                write!(f, "unsupported launch layout: {detail}")
            }
            CudaError::ContextCacheUnavailable { detail } => {
                write!(f, "CUDA context/kernel-suite cache unavailable: {detail}")
            }
            CudaError::PooledBufferContextMismatch { detail } => {
                write!(f, "pooled f16 buffer context mismatch: {detail}")
            }
            CudaError::ManagedMemoryUnsupported { detail } => {
                write!(
                    f,
                    "managed memory (cuMemAllocManaged) unsupported on this device: {detail}"
                )
            }
            CudaError::NonFiniteInput { detail } => {
                write!(
                    f,
                    "3xTF32 (split-single) GEMM rejects non-finite input (NaN/inf): {detail}"
                )
            }
            CudaError::CaptureExclusionRejected { detail } => {
                write!(
                    f,
                    "cuda graph capture exclusion rejected the call: {detail}"
                )
            }
            CudaError::InvalidInterpolateShape { detail } => {
                write!(f, "invalid interpolate shape: {detail}")
            }
            CudaError::InvalidConstantPadShape { detail } => {
                write!(f, "invalid pad shape: {detail}")
            }
            CudaError::InvalidIm2colShape { detail } => {
                write!(f, "invalid im2col/col2im shape: {detail}")
            }
            CudaError::Im2colSizeLimitExceeded { detail } => {
                write!(f, "im2col/col2im size limit exceeded: {detail}")
            }
            CudaError::InvalidBatchNormShape { detail } => {
                write!(f, "invalid BatchNorm shape/argument: {detail}")
            }
            CudaError::BatchNormSizeLimitExceeded { detail } => {
                write!(f, "BatchNorm size limit exceeded: {detail}")
            }
            CudaError::InvalidPoolingShape { detail } => {
                write!(f, "invalid pooling shape/argument: {detail}")
            }
            CudaError::PoolingSizeLimitExceeded { detail } => {
                write!(f, "pooling size limit exceeded: {detail}")
            }
        }
    }
}

// 上記と同じ理由（`cudarc` を `std` feature なしで利用）で
// `DriverError`／`CompileError` は `std::error::Error` を実装しないため
// `source()` で辿ることができない。`Display` に整形済みメッセージを
// 含めているため、既定の `source() -> None` のままで足りる。
impl std::error::Error for CudaError {}

// `?` で `device.rs`／`nvrtc.rs` から `CudaError` へそのまま伝播できるよう、
// cudarc が返す 2 種類のエラー型（driver API 由来・NVRTC コンパイル由来）
// それぞれから個別に変換する（PoC-v2-3 の CudaGemmError と同じ方針。
// `std::error::Error` 全体へのブランケット実装は標準ライブラリの
// `impl<T> From<T> for T` と衝突するため採らない）。
impl From<cudarc::driver::result::DriverError> for CudaError {
    fn from(e: cudarc::driver::result::DriverError) -> Self {
        CudaError::Driver(e)
    }
}

impl From<cudarc::nvrtc::CompileError> for CudaError {
    fn from(e: cudarc::nvrtc::CompileError) -> Self {
        CudaError::Compile(e)
    }
}
