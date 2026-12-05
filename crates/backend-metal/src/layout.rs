//! GEMM 入口へ渡す 2 次元ビューの分類・先頭次元 collapse。
//!
//! `crate::gemm::MetalGemm` の strided 入口（`dispatch_strided_bias_act_prepared`）
//! が受け取る `MatrixLayout`（転置有無・leading dimension）を、
//! `fandhe_ai_tensor_core::Tensor::shape`/`strides` から純粋に導出する。
//! `objc2` 系 FFI に一切触れないため、`pad`/`tile` と同じ設計判断で
//! `cfg(target_os = "macos")` を付けず Linux（本実装環境・CI）でも
//! 単体テストが回るようにしてある（`lib.rs` の cfg 境界方針参照）。
//!
//! 学習ループの VJP（`crates/autodiff/src/grad.rs` の `Op::LinearResident` 分岐）は
//! `transpose2d(upstream)` で作った転置 view を `ops.rs::MetalBackendOps::gemm_resident_lhs` へ
//! 渡す。本モジュールは、行優先／列優先いずれの 2 次元 view も
//! `classify_2d` で判別し、ホスト側の転置コピー（repack）なしに GPU カーネルへ渡せる形
//! （`ld`・`transposed` フラグ）へ変換する。`[B, …, M, K]` のような
//! 先頭次元も `collapse_leading_dims` で `[B*…*M, K]` へ畳み、rank-2 GEMM
//! 入口をそのまま再利用できるようにする（バッチ matmul の公開 API 化は
//! 別イシュー。本モジュールは非公開の内部ヘルパに留める）。

/// 転置パターン（NN/NT/TN/TT）。タイル表のキーとして利用できるよう
/// `Copy + Eq + Hash` にしてある。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransposePattern {
    /// A・B ともに行優先 contiguous（既存 `gemm_simdgroup_tiled` 高速経路）。
    Nn,
    /// A は行優先、B は転置 view（列優先）。
    Nt,
    /// A は転置 view（列優先）、B は行優先。
    Tn,
    /// A・B ともに転置 view。
    Tt,
}

impl TransposePattern {
    /// A・B それぞれの `transposed` フラグから合成する。
    pub fn from_flags(trans_a: bool, trans_b: bool) -> Self {
        match (trans_a, trans_b) {
            (false, false) => TransposePattern::Nn,
            (false, true) => TransposePattern::Nt,
            (true, false) => TransposePattern::Tn,
            (true, true) => TransposePattern::Tt,
        }
    }
}

/// GEMM カーネルへ渡す 1 オペランド分の 2 次元レイアウト。
///
/// `rows`/`cols` は論理形状（転置前の意味論、すなわち呼び出し元が
/// 期待する `[rows, cols]` の行列としての形）。`ld`（leading dimension）は
/// 実データ上で 1 行（`transposed == false`）または 1 列
/// （`transposed == true`）分進めたときの要素ストライドで、
/// `shaders/gemm.metal::gemm_tiled_bias_act` の `GemmStrides` に
/// そのまま渡る。
///
/// 添字式（`crate::gemm` の `validate_strided_dims`・`gemm.metal` の
/// 添字計算と一致させる契約）:
/// - `transposed == false`（行優先）: 要素 `(r, c)` は `data[r * ld + c]`
/// - `transposed == true`（列優先 = 転置 view）: 要素 `(r, c)` は
///   `data[c * ld + r]`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixLayout {
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
    pub transposed: bool,
}

/// `shape`/`strides`（rank-2）を [`MatrixLayout`] へ分類する。
///
/// - 行優先 contiguous（`strides == [ld, 1]` かつ `ld >= cols`）→
///   `transposed = false`
/// - 列優先（転置 view。`strides == [1, ld]` かつ `ld >= rows`）→
///   `transposed = true`
/// - 上記いずれでもない（stride 0 のブロードキャスト・負 stride・
///   rank != 2 等）→ `None`（呼び出し元は `contiguous()` へ
///   フォールバックする）
///
/// `rows == 0 || cols == 0`（空次元）は `ld` の下限検査を満たせないため
/// 一律 `None` とする（呼び出し元の 0 次元縮退分岐に委ねる）。
pub fn classify_2d(shape: &[usize], strides: &[isize]) -> Option<MatrixLayout> {
    if shape.len() != 2 || strides.len() != 2 {
        return None;
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows == 0 || cols == 0 {
        return None;
    }
    let (sr, sc) = (strides[0], strides[1]);
    if sr <= 0 || sc <= 0 {
        return None;
    }
    let (sr, sc) = (sr as usize, sc as usize);

    if sc == 1 && sr >= cols {
        return Some(MatrixLayout {
            rows,
            cols,
            ld: sr,
            transposed: false,
        });
    }
    if sr == 1 && sc >= rows {
        return Some(MatrixLayout {
            rows,
            cols,
            ld: sc,
            transposed: true,
        });
    }
    None
}

/// `[B0, …, M, K]`（rank >= 2）の先頭次元を行次元へ畳み、
/// `[B0*…*M, K]` の [`MatrixLayout`] を返す（candle の collapse 条件と
/// 同種: 各先頭軸の stride が「直後の軸の shape × stride」に一致し、
/// かつ末尾軸の stride が 1 であるときのみ畳める）。
///
/// - rank < 2、または末尾軸の stride != 1 の場合は `None`
/// - 各先頭軸（`shape[..rank-1]`）のうちいずれかで
///   `strides[i] != shape[i+1] as isize * strides[i+1]` が成り立たない
///   （collapse 不能な非連続 view）場合は `None`
/// - 要素数オーバーフロー（`checked_mul`）時は `None`
///
/// 戻り値の `ld = strides[rank - 2]`（畳んだ後の行 stride）、
/// `transposed = false`（collapse 結果は常に行優先解釈で表現する。
/// 末尾 2 軸自体が転置 view であるケースは `collapse_leading_dims` の
/// 対象外——呼び出し元が `classify_2d` で別途判定する）。
pub fn collapse_leading_dims(shape: &[usize], strides: &[isize]) -> Option<MatrixLayout> {
    let rank = shape.len();
    if rank < 2 || strides.len() != rank {
        return None;
    }
    let k = shape[rank - 1];
    if strides[rank - 1] != 1 {
        return None;
    }
    // 先頭 rank-1 軸すべて（バッチ軸 + 行軸）が「直後の軸の shape × stride」
    // と一致することを要求する（連続 view であることの必要十分条件。
    // candle `Layout::collapse` と同種の判定）。
    for i in 0..rank - 1 {
        let expected = (shape[i + 1] as isize).checked_mul(strides[i + 1])?;
        if strides[i] != expected {
            return None;
        }
    }
    let m: usize = shape[..rank - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
    if m == 0 || k == 0 {
        return None;
    }
    let ld = strides[rank - 2];
    if ld <= 0 {
        return None;
    }
    Some(MatrixLayout {
        rows: m,
        cols: k,
        ld: ld as usize,
        transposed: false,
    })
}

/// [`MatrixLayout`] が要求する最小バッファ長（`offset` を含まない、
/// レイアウト自体が必要とする要素数）を返す。
///
/// - `transposed == false`: `(rows - 1) * ld + cols`
/// - `transposed == true`: `(cols - 1) * ld + rows`
///
/// いずれも `checked_mul`/`checked_add` を用い、オーバーフロー時は
/// `None` を返す（呼び出し元 `crate::gemm::validate_strided_dims` の
/// fail-closed なバッファ範囲検証に使う）。
pub fn required_span(layout: &MatrixLayout) -> Option<usize> {
    let (major, minor) = if layout.transposed {
        (layout.cols, layout.rows)
    } else {
        (layout.rows, layout.cols)
    };
    if major == 0 {
        return Some(0);
    }
    major
        .checked_sub(1)?
        .checked_mul(layout.ld)?
        .checked_add(minor)
}

/// `ops::MetalBackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked` が weight（GEMM 出力 `[m, n]`）と
/// bias（縮約結果 `[n]`）を同一 `out` バッファへ書く前に呼ぶ、範囲検証の純関数版。
/// `objc2` 系 FFI に触れない純粋な範囲計算のため、`pad`/`tile` と同じく cfg を付けず Linux でも単体テストが回る。
///
/// 検証項目（いずれも `checked_mul`/`checked_add` でオーバーフロー安全）:
/// 1. `m * n` のオーバーフロー、`out_offset + m*n` のオーバーフロー・`out_numel` 超過（weight 書き込み範囲）
/// 2. `bias` が `Some((bias_offset, bn))` の場合、`bn == n`・`bias_offset + bn` のオーバーフロー・
///    `out_numel` 超過（bias 書き込み範囲）
/// 3. **weight 範囲 `[out_offset, out_offset+m*n)` と bias 範囲 `[bias_offset, bias_offset+bn)` の重複禁止**
///    （例: `a` が単位行列・`out_offset=0`・`bias=Some((0, n))` は両範囲が `[0, n)` で重なり、bias の書き込みが
///    weight を無言で上書きする）。`m == 0` または `n == 0` は範囲が空集合なので重複判定から除外する。
///
/// 呼び出し元は返り値の `Err`（`BackendError::InvalidArgument`）をそのまま伝播すればよい。
pub fn validate_gemm_bias_write_ranges(
    m: usize,
    n: usize,
    out_offset: usize,
    out_numel: usize,
    bias: Option<(usize, usize)>,
) -> Result<(), fandhe_ai_tensor_core::device::BackendError> {
    use fandhe_ai_tensor_core::device::BackendError;

    let mn = m.checked_mul(n).ok_or_else(|| {
        BackendError::InvalidArgument(
            "validate_gemm_bias_write_ranges: m * n overflowed usize".into(),
        )
    })?;
    let end = out_offset.checked_add(mn).ok_or_else(|| {
        BackendError::InvalidArgument(
            "validate_gemm_bias_write_ranges: out_offset + m * n overflowed usize".into(),
        )
    })?;
    if end > out_numel {
        return Err(BackendError::InvalidArgument(format!(
            "validate_gemm_bias_write_ranges: weight write range [{out_offset}, {end}) exceeds \
             out buffer length {out_numel}"
        )));
    }
    let Some((bias_offset, bn)) = bias else {
        return Ok(());
    };
    if bn != n {
        return Err(BackendError::InvalidArgument(format!(
            "validate_gemm_bias_write_ranges: bias n ({bn}) does not match GEMM n ({n})"
        )));
    }
    let bias_end = bias_offset.checked_add(bn).ok_or_else(|| {
        BackendError::InvalidArgument(
            "validate_gemm_bias_write_ranges: bias_offset + n overflowed usize".into(),
        )
    })?;
    if bias_end > out_numel {
        return Err(BackendError::InvalidArgument(format!(
            "validate_gemm_bias_write_ranges: bias write range [{bias_offset}, {bias_end}) \
             exceeds out buffer length {out_numel}"
        )));
    }
    // 半開区間 [out_offset, end) と [bias_offset, bias_end) の重複判定。
    // どちらかが空（mn == 0 または bn == 0）なら重複しようがない。
    if mn > 0 && bn > 0 && out_offset < bias_end && bias_offset < end {
        return Err(BackendError::InvalidArgument(format!(
            "validate_gemm_bias_write_ranges: weight write range [{out_offset}, {end}) \
             overlaps bias write range [{bias_offset}, {bias_end})"
        )));
    }
    Ok(())
}

/// 常駐 Conv2d backward が 1 回の `ctx.encode` に積む `gemm_bias_grad_reduce_f32`
/// 群の範囲検証（純関数。`gemm.rs::encode_bias_grad_reduces_with_offsets` が最初の encode より前に
/// 呼ぶ。OWASP A03・REQ-8）。
///
/// `calls` の各要素は `(src_len, g_offset, layout, out_offset)`: 縮約元バッファの論理長・縮約元の
/// 要素 offset・縮約元の `[m, n]` レイアウト・出力（`n` 個）の要素 offset。検査項目は
/// 1. `m == 0` の拒否（カーネルは `+0.0` を書くが、`Ok` で古い値を残す誤用を許さず呼び出し側で除外する）
/// 2. `m`・`n`・`ld` の u32 上限（カーネル引数）
/// 3. 縮約元の読み取り範囲 `[g_offset, g_offset + required_span)` が `src_len` 以内（overflow 安全）
/// 4. 出力の書き込み範囲 `[out_offset, out_offset + n)` が `out_len` 以内（overflow 安全）
/// 5. 出力範囲同士が重ならない（`n == 0` は空範囲として除外）
/// 6. 縮約元のバッファが出力（`out_buf`）と同一の `MTLBuffer` でない（O6 相当。範囲が交わらなくても拒否する。
///    同一バッファだと読み取りと書き込みが同じ encode 内で競合し、`f64` 逐次和の bit 一致契約が崩れる）。
///    `src_is_out[i]` は `calls[i]` の縮約元が出力と同一バッファかどうか（呼び出し側がオブジェクト同一性で判定する）
pub fn validate_bias_grad_reduce_calls(
    calls: &[(usize, usize, MatrixLayout, usize)],
    src_is_out: &[bool],
    out_len: usize,
) -> Result<(), String> {
    if src_is_out.len() != calls.len() {
        return Err(format!(
            "bias_grad_reduce: src_is_out length {} does not match calls length {}",
            src_is_out.len(),
            calls.len()
        ));
    }
    if let Some(i) = src_is_out.iter().position(|&b| b) {
        return Err(format!(
            "bias_grad_reduce: source buffer of call {i} is the same buffer as the output"
        ));
    }
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(calls.len());
    for &(src_len, g_offset, layout, out_offset) in calls {
        if layout.rows == 0 {
            return Err("bias_grad_reduce: m == 0 is not allowed".to_string());
        }
        for (what, v) in [("m", layout.rows), ("n", layout.cols), ("ld", layout.ld)] {
            if u32::try_from(v).is_err() {
                return Err(format!(
                    "bias_grad_reduce: {what}={v} exceeds the u32 kernel argument limit"
                ));
            }
        }
        let span = required_span(&layout)
            .ok_or_else(|| "bias_grad_reduce: source span overflowed usize".to_string())?;
        let src_end = g_offset
            .checked_add(span)
            .ok_or_else(|| "bias_grad_reduce: source range overflowed usize".to_string())?;
        if src_end > src_len {
            return Err(format!(
                "bias_grad_reduce: source range [{g_offset}, {src_end}) exceeds buffer length {src_len}"
            ));
        }
        let out_end = out_offset
            .checked_add(layout.cols)
            .ok_or_else(|| "bias_grad_reduce: output range overflowed usize".to_string())?;
        if out_end > out_len {
            return Err(format!(
                "bias_grad_reduce: output range [{out_offset}, {out_end}) exceeds buffer length {out_len}"
            ));
        }
        if layout.cols > 0 {
            ranges.push((out_offset, out_end));
        }
    }
    for (i, &(a0, a1)) in ranges.iter().enumerate() {
        for &(b0, b1) in &ranges[i + 1..] {
            if a0 < b1 && b0 < a1 {
                return Err(format!(
                    "bias_grad_reduce: output ranges [{a0}, {a1}) and [{b0}, {b1}) overlap"
                ));
            }
        }
    }
    Ok(())
}

/// bias 勾配（`Op::LinearResident` の VJP における `g` の行方向和）のホスト参照実装。
///
/// GPU カーネル `shaders/gemm.metal::gemm_bias_grad_reduce_f32` の検証基準（REQ-2 統一複合判定）で、
/// `ops::MetalBackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked` の NN/TT・分類不能形状
/// フォールバック経路からも使う。`autodiff::eval::reduce_bias_grad_rows` と同一アルゴリズムだが、
/// `backend-metal` は `autodiff` に依存できないため独立実装する
/// （bit 完全一致は実機 `#[ignore]` テストで確認。`docs/backend-metal-command-batching-design.md` §10）。
///
/// **数値方式**: `.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64` アキュムレータで統一する」に従う。
/// GPU カーネル（Metal は `double` 非対応）は binary64 の逐次加算を 64bit 整数演算でソフトウェア
/// エミュレートし（ホスト側逐語モデル `crate::soft_f64`）、本関数と同じ演算列
/// （`0.0` から行 `0..rows` 昇順に加算し、最後に 1 回 `f32` へ downcast）を辿るため **bit 完全一致**する
/// （NaN のみ payload がハードウェア依存のためクラス一致。§10.14）。
///
/// `data` は `g` を [`classify_2d`] で分類した [`MatrixLayout`] が示す添字式（本モジュール冒頭「添字式」）で読む。
/// 呼び出し前に [`required_span`]（`crate::gemm::validate_strided_dims` と同じオーバーフロー安全な
/// 最小バッファ長算出）で `data.len()` を検証し、不足なら `Err(BackendError::InvalidArgument)` を返す
/// （`pub fn` は任意の `data`/`layout` を受理しうるため、境界外読み取り・添字乗算のオーバーフローを遮断する。
/// 通過後の `idx` は `required_span` 未満に収まる。`.claude/rules/coding-rust.md` の `unwrap()` 禁止は型付き `Result` で満たす）。
pub fn reduce_bias_grad_rows_host(
    data: &[f32],
    layout: &MatrixLayout,
) -> Result<Vec<f32>, fandhe_ai_tensor_core::device::BackendError> {
    let required = required_span(layout).ok_or_else(|| {
        fandhe_ai_tensor_core::device::BackendError::InvalidArgument(
            "reduce_bias_grad_rows_host: layout の添字計算が usize をオーバーフローする".into(),
        )
    })?;
    if data.len() < required {
        return Err(
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(format!(
                "reduce_bias_grad_rows_host: data の長さ {} が layout の要求範囲 {required} を満たさない",
                data.len()
            )),
        );
    }
    let (rows, cols, ld, transposed) = (layout.rows, layout.cols, layout.ld, layout.transposed);
    // `rows == 1` は直接コピーし `0.0f32` へ加算しない: `eval::reduce_bias_grad_rows` doc の
    // 「`m == 1` の特殊扱い」と同じ理由で、`grad::reduce_to_shape` は
    // 既に `1` の軸を縮約しないため `-0.0` 等の符号付きゼロが保持
    // される一方、単純な `+=` 版は `0.0 + (-0.0) == +0.0` により
    // 符号を失い bit 完全一致契約が崩れる。
    if rows == 1 {
        let mut out = Vec::with_capacity(cols);
        for col in 0..cols {
            let idx = if transposed { col * ld } else { col };
            out.push(data[idx]);
        }
        return Ok(out);
    }
    let mut acc = vec![0f64; cols];
    for row in 0..rows {
        for (col, a) in acc.iter_mut().enumerate() {
            let idx = if transposed {
                col * ld + row
            } else {
                row * ld + col
            };
            *a += f64::from(data[idx]);
        }
    }
    Ok(acc.into_iter().map(|v| v as f32).collect())
}

/// デバイス view の格納形と [`fandhe_ai_tensor_core::DeviceMatrixLayout`] から GEMM 入口の
/// [`MatrixLayout`] を導出する純関数（`ops.rs` の
/// `gemm_fp32_strict_into_device_impl`／`gemm_resident_lhs_device_impl` から呼ばれる）。
///
/// 格納形を `[r, c]`（行優先・`ld = c`）とし、`RowMajor` は
/// `{rows: r, cols: c, ld: c, transposed: false}`、`Transposed`（格納の転置を論理
/// オペランドとして読む）は `{rows: c, cols: r, ld: c, transposed: true}`。これは
/// ホスト版が `classify_2d(t.shape(), t.strides())`（`t` は格納の行優先、または
/// その `transpose(0, 1)` view）で得る値と一致し、同じ `MatrixLayout` を同じカーネルへ
/// 渡すことでホスト版との bit 一致を構造で保つ。`rank != 2` は `RankMismatch`、
/// 未知の variant（`#[non_exhaustive]`）は `Unsupported`（fail-closed）。
pub fn matrix_layout_from_device_view(
    stored_shape: &[usize],
    layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
) -> Result<MatrixLayout, fandhe_ai_tensor_core::device::BackendError> {
    use fandhe_ai_tensor_core::DeviceMatrixLayout;
    use fandhe_ai_tensor_core::ShapeError;
    use fandhe_ai_tensor_core::device::BackendError;

    if stored_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: stored_shape.len(),
        }));
    }
    let (r, c) = (stored_shape[0], stored_shape[1]);
    match layout {
        DeviceMatrixLayout::RowMajor => Ok(MatrixLayout {
            rows: r,
            cols: c,
            ld: c,
            transposed: false,
        }),
        DeviceMatrixLayout::Transposed => Ok(MatrixLayout {
            rows: c,
            cols: r,
            ld: c,
            transposed: true,
        }),
        _ => Err(BackendError::Unsupported(
            "matrix_layout_from_device_view: unknown DeviceMatrixLayout variant".into(),
        )),
    }
}

/// バッチ GEMM の 1 オペランド（`[batch.., rows, cols]` へ broadcast 済みの view）を、
/// ホスト側で実体化せず GPU へ渡すための記述。
///
/// `ops.rs::MetalBackendOps::gemm_batched` が view の借用スライスを 1 回 upload し、
/// バッチ `i` の要素オフセットを [`Self::batch_offset`] で求めて strided encode へ渡す。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedOperandView {
    /// 末尾 2 軸の分類結果。
    pub layout: MatrixLayout,
    /// バッチ軸の形状（行優先で平坦化する順序）。
    pub batch_shape: Vec<usize>,
    /// バッチ軸ごとの要素 stride（broadcast 軸は 0）。
    pub batch_strides: Vec<usize>,
}

impl BatchedOperandView {
    /// 平坦バッチ番号 `flat`（行優先）の要素オフセット。overflow 時は `None`。
    pub fn batch_offset(&self, flat: usize) -> Option<usize> {
        let mut rem = flat;
        let mut off = 0usize;
        for (&dim, &stride) in self.batch_shape.iter().zip(&self.batch_strides).rev() {
            if dim == 0 {
                return None;
            }
            off = off.checked_add((rem % dim).checked_mul(stride)?)?;
            rem /= dim;
        }
        (rem == 0).then_some(off)
    }

    /// 全バッチが読む最大の要素位置 + 1（`view_len` との照合用）。overflow 時は `None`。
    fn max_extent(&self) -> Option<usize> {
        let mut last = 0usize;
        for (&dim, &stride) in self.batch_shape.iter().zip(&self.batch_strides) {
            last = last.checked_add(dim.checked_sub(1)?.checked_mul(stride)?)?;
        }
        last.checked_add(required_span(&self.layout)?)
    }
}

/// `[batch.., rows, cols]` の view（`shape`/`strides`）を [`BatchedOperandView`] へ分類する。
///
/// 次のいずれかは `None`（呼び出し元は従来の `contiguous()` 経路へ落とす）:
/// 末尾 2 軸が `[rows, cols]` と不一致・`classify_2d` 不能・負のバッチ stride・
/// 空次元・全バッチの到達範囲が `view_len`（upload するスライス長）を超える・
/// `view_len` が実体化後の要素数 `materialized_len` を超える（現行よりバイト数が増える場合）。
/// 計算はすべて checked 演算で行う（REQ-8）。
pub fn batched_operand_view(
    shape: &[usize],
    strides: &[isize],
    rows: usize,
    cols: usize,
    view_len: usize,
    materialized_len: usize,
) -> Option<BatchedOperandView> {
    let rank = shape.len();
    if rank < 3 || strides.len() != rank || shape[rank - 2..] != [rows, cols] {
        return None;
    }
    let layout = classify_2d(&shape[rank - 2..], &strides[rank - 2..])?;
    let batch_shape = shape[..rank - 2].to_vec();
    if batch_shape.contains(&0) {
        return None;
    }
    let mut batch_strides = Vec::with_capacity(rank - 2);
    for &s in &strides[..rank - 2] {
        batch_strides.push(usize::try_from(s).ok()?);
    }
    let view = BatchedOperandView {
        layout,
        batch_shape,
        batch_strides,
    };
    if view_len > materialized_len || view.max_extent()? > view_len {
        return None;
    }
    Some(view)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rl(rows: usize, cols: usize) -> MatrixLayout {
        MatrixLayout {
            rows,
            cols,
            ld: cols,
            transposed: false,
        }
    }

    #[test]
    fn bias_grad_reduce_calls_accept_disjoint_in_range() {
        // dW（4 行 × 6 列）と db（8 行 × 3 列）が別スクラッチから 1 つの出力へ。
        let calls = [(24, 0, rl(4, 6), 2), (24, 0, rl(8, 3), 8)];
        assert!(validate_bias_grad_reduce_calls(&calls, &[false, false], 11).is_ok());
    }

    #[test]
    fn bias_grad_reduce_calls_reject_source_aliasing_output() {
        // 範囲が交わらなくても、縮約元が出力と同一バッファなら拒否する（O6 相当）。
        let calls = [(24, 0, rl(4, 6), 2), (24, 0, rl(8, 3), 8)];
        assert!(validate_bias_grad_reduce_calls(&calls, &[false, true], 11).is_err());
        assert!(validate_bias_grad_reduce_calls(&calls, &[true, false], 11).is_err());
        // 同一バッファの別領域（src_len が大きく出力範囲と交わらない形）でも拒否する。
        assert!(validate_bias_grad_reduce_calls(&[(40, 0, rl(4, 6), 30)], &[true], 36).is_err());
        // 長さ不一致は fail-closed。
        assert!(validate_bias_grad_reduce_calls(&calls, &[false], 11).is_err());
    }

    #[test]
    fn bias_grad_reduce_calls_reject_bad_ranges() {
        // 出力の範囲外・overflow・重なり。
        assert!(validate_bias_grad_reduce_calls(&[(24, 0, rl(4, 6), 6)], &[false], 11).is_err());
        assert!(
            validate_bias_grad_reduce_calls(&[(24, 0, rl(4, 6), usize::MAX)], &[false], 11)
                .is_err()
        );
        assert!(
            validate_bias_grad_reduce_calls(
                &[(24, 0, rl(4, 6), 0), (24, 0, rl(8, 3), 5)],
                &[false, false],
                20
            )
            .is_err()
        );
        // 縮約元の範囲外・overflow。
        assert!(validate_bias_grad_reduce_calls(&[(23, 0, rl(4, 6), 0)], &[false], 11).is_err());
        assert!(validate_bias_grad_reduce_calls(&[(24, 1, rl(4, 6), 0)], &[false], 11).is_err());
        assert!(
            validate_bias_grad_reduce_calls(&[(24, usize::MAX, rl(4, 6), 0)], &[false], 11)
                .is_err()
        );
        // m == 0 と u32 超過。
        assert!(validate_bias_grad_reduce_calls(&[(0, 0, rl(0, 6), 0)], &[false], 11).is_err());
        let big = MatrixLayout {
            rows: 2,
            cols: 1,
            ld: u32::MAX as usize + 1,
            transposed: false,
        };
        assert!(validate_bias_grad_reduce_calls(&[(usize::MAX, 0, big, 0)], &[false], 11).is_err());
    }

    #[test]
    fn classify_row_major_contiguous() {
        let layout = classify_2d(&[3, 4], &[4, 1]).unwrap();
        assert_eq!(
            layout,
            MatrixLayout {
                rows: 3,
                cols: 4,
                ld: 4,
                transposed: false,
            }
        );
    }

    #[test]
    fn classify_row_major_padded_ld() {
        // ld > cols（末尾にパディング列を持つ行優先バッファ）も受理する。
        let layout = classify_2d(&[3, 4], &[8, 1]).unwrap();
        assert_eq!(layout.ld, 8);
        assert!(!layout.transposed);
    }

    #[test]
    fn classify_col_major_transposed() {
        // `transpose2d` された view: 元 [4,3] 行優先を transpose すると
        // shape=[3,4]・strides=[1,4]（列優先）になる。
        let layout = classify_2d(&[3, 4], &[1, 4]).unwrap();
        assert_eq!(
            layout,
            MatrixLayout {
                rows: 3,
                cols: 4,
                ld: 4,
                transposed: true,
            }
        );
    }

    #[test]
    fn classify_rejects_broadcast_zero_stride() {
        assert_eq!(classify_2d(&[3, 4], &[0, 1]), None);
    }

    #[test]
    fn classify_rejects_negative_stride() {
        assert_eq!(classify_2d(&[3, 4], &[-4, 1]), None);
    }

    #[test]
    fn classify_rejects_non_rank2() {
        assert_eq!(classify_2d(&[3, 4, 5], &[20, 5, 1]), None);
        assert_eq!(classify_2d(&[3], &[1]), None);
    }

    #[test]
    fn classify_rejects_zero_dim() {
        assert_eq!(classify_2d(&[0, 4], &[4, 1]), None);
        assert_eq!(classify_2d(&[3, 0], &[0, 1]), None);
    }

    #[test]
    fn classify_rejects_unsupported_stride_combo() {
        // どちらの軸も stride 1 でない・かつどちらも ld 条件を満たさない。
        assert_eq!(classify_2d(&[3, 4], &[5, 2]), None);
    }

    #[test]
    fn collapse_rank2_contiguous() {
        let layout = collapse_leading_dims(&[3, 4], &[4, 1]).unwrap();
        assert_eq!(
            layout,
            MatrixLayout {
                rows: 3,
                cols: 4,
                ld: 4,
                transposed: false,
            }
        );
    }

    #[test]
    fn collapse_rank3_batch() {
        // [B=2, M=3, K=4] 行優先 contiguous → [6, 4]
        let layout = collapse_leading_dims(&[2, 3, 4], &[12, 4, 1]).unwrap();
        assert_eq!(
            layout,
            MatrixLayout {
                rows: 6,
                cols: 4,
                ld: 4,
                transposed: false,
            }
        );
    }

    #[test]
    fn collapse_rank4_batch() {
        // [B0=2, B1=3, M=5, K=7] 行優先 contiguous → [30, 7]
        let shape = [2usize, 3, 5, 7];
        let strides = [3isize * 5 * 7, 5 * 7, 7, 1];
        let layout = collapse_leading_dims(&shape, &strides).unwrap();
        assert_eq!(layout.rows, 30);
        assert_eq!(layout.cols, 7);
        assert_eq!(layout.ld, 7);
        assert!(!layout.transposed);
    }

    #[test]
    fn collapse_rejects_non_contiguous_batch_gap() {
        // バッチ軸間に隙間があり collapse 条件（stride[i] == shape[i+1]*stride[i+1]）
        // を満たさない（narrow 等による view）。
        let layout = collapse_leading_dims(&[2, 3, 4], &[16, 4, 1]);
        assert_eq!(layout, None);
    }

    #[test]
    fn collapse_rejects_trailing_stride_not_one() {
        // 末尾軸が転置 view（stride != 1）の場合は collapse 対象外。
        assert_eq!(collapse_leading_dims(&[2, 3, 4], &[12, 1, 3]), None);
    }

    #[test]
    fn collapse_rejects_rank_below_2() {
        assert_eq!(collapse_leading_dims(&[4], &[1]), None);
        assert_eq!(collapse_leading_dims(&[], &[]), None);
    }

    #[test]
    fn collapse_rejects_zero_dim() {
        assert_eq!(collapse_leading_dims(&[0, 3, 4], &[12, 4, 1]), None);
        assert_eq!(collapse_leading_dims(&[2, 3, 0], &[0, 0, 1]), None);
    }

    #[test]
    fn collapse_rejects_element_count_overflow() {
        // shape 積が usize をオーバーフローするケース（`try_fold` の
        // `checked_mul` が `None` を返す）。
        let shape = [usize::MAX, 2, 4];
        let strides = [8isize, 4, 1];
        assert_eq!(collapse_leading_dims(&shape, &strides), None);
    }

    #[test]
    fn required_span_row_major() {
        let layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 8,
            transposed: false,
        };
        assert_eq!(required_span(&layout), Some(2 * 8 + 4));
    }

    #[test]
    fn required_span_transposed() {
        let layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 6,
            transposed: true,
        };
        assert_eq!(required_span(&layout), Some(3 * 6 + 3));
    }

    #[test]
    fn required_span_zero_major_is_zero() {
        let layout = MatrixLayout {
            rows: 0,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        assert_eq!(required_span(&layout), Some(0));
    }

    #[test]
    fn required_span_overflow_is_none() {
        let layout = MatrixLayout {
            rows: usize::MAX,
            cols: 4,
            ld: usize::MAX,
            transposed: false,
        };
        assert_eq!(required_span(&layout), None);
    }

    /// NN/NT/TN/TT の 4 パターンで、`crate::gemm` の strided 添字式
    /// （`gemm.metal::gemm_tiled_bias_act` に実装する式と同一）を
    /// このモジュール内の純粋関数として再現し、素朴な稠密参照実装との
    /// 数値一致を検証する（Mac 実機なしでは検証できない
    /// MSL の添字ロジックを、Linux で先に固定するための回帰テスト）。
    fn a_at(data: &[f32], layout: &MatrixLayout, row: usize, kk: usize) -> f32 {
        if layout.transposed {
            data[kk * layout.ld + row]
        } else {
            data[row * layout.ld + kk]
        }
    }

    fn b_at(data: &[f32], layout: &MatrixLayout, kk: usize, col: usize) -> f32 {
        if layout.transposed {
            data[col * layout.ld + kk]
        } else {
            data[kk * layout.ld + col]
        }
    }

    fn strided_gemm_reference(
        a: &[f32],
        a_layout: &MatrixLayout,
        b: &[f32],
        b_layout: &MatrixLayout,
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a_at(a, a_layout, row, kk).mul_add(b_at(b, b_layout, kk, col), acc);
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    fn dense_reference(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a[row * k + kk].mul_add(b[kk * n + col], acc);
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    #[test]
    fn strided_reference_matches_dense_for_all_transpose_patterns() {
        let (m, n, k) = (3usize, 5usize, 4usize);
        let a_dense: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.5 - 1.0).collect();
        let b_dense: Vec<f32> = (0..k * n).map(|i| i as f32 * 0.25 + 0.3).collect();
        let expected = dense_reference(&a_dense, &b_dense, m, n, k);

        // NN: A・B とも行優先そのまま。
        let a_nn = classify_2d(&[m, k], &[k as isize, 1]).unwrap();
        let b_nn = classify_2d(&[k, n], &[n as isize, 1]).unwrap();
        assert_eq!(
            strided_gemm_reference(&a_dense, &a_nn, &b_dense, &b_nn, m, n, k),
            expected
        );

        // TN: A は転置 view（元 [k,m] 行優先データを転置）。
        // a_dense を [m,k] 行優先として得るには、[k,m] 行優先バッファを
        // 転置 view（strides=[1,m]）で読む必要がある。
        let mut a_km = vec![0.0f32; k * m];
        for row in 0..m {
            for kk in 0..k {
                a_km[kk * m + row] = a_dense[row * k + kk];
            }
        }
        let a_tn = classify_2d(&[m, k], &[1, m as isize]).unwrap();
        assert_eq!(
            strided_gemm_reference(&a_km, &a_tn, &b_dense, &b_nn, m, n, k),
            expected
        );

        // NT: B は転置 view（元 [n,k] 行優先データを転置）。
        let mut b_nk = vec![0.0f32; n * k];
        for kk in 0..k {
            for col in 0..n {
                b_nk[col * k + kk] = b_dense[kk * n + col];
            }
        }
        let b_nt = classify_2d(&[k, n], &[1, k as isize]).unwrap();
        assert_eq!(
            strided_gemm_reference(&a_dense, &a_nn, &b_nk, &b_nt, m, n, k),
            expected
        );

        // TT: A・B とも転置 view。
        assert_eq!(
            strided_gemm_reference(&a_km, &a_tn, &b_nk, &b_nt, m, n, k),
            expected
        );
    }

    #[test]
    fn strided_reference_matches_dense_with_padded_ld() {
        // ld > 実次元（末尾にパディング列を持つ行優先バッファ）でも
        // 添字式が正しく実データのみを参照することを確認する。
        let (m, n, k) = (2usize, 3usize, 2usize);
        let ld_a = k + 3; // A の各行にパディング 3 要素
        let mut a_padded = vec![f32::NAN; m * ld_a];
        let a_dense: Vec<f32> = (0..m * k).map(|i| i as f32 + 1.0).collect();
        for row in 0..m {
            a_padded[row * ld_a..row * ld_a + k].copy_from_slice(&a_dense[row * k..row * k + k]);
        }
        let b_dense: Vec<f32> = (0..k * n).map(|i| i as f32 * 2.0).collect();

        let a_layout = classify_2d(&[m, k], &[ld_a as isize, 1]).unwrap();
        let b_layout = classify_2d(&[k, n], &[n as isize, 1]).unwrap();
        let expected = dense_reference(&a_dense, &b_dense, m, n, k);
        assert_eq!(
            strided_gemm_reference(&a_padded, &a_layout, &b_dense, &b_layout, m, n, k),
            expected
        );
    }

    #[test]
    fn transpose_pattern_from_flags() {
        assert_eq!(
            TransposePattern::from_flags(false, false),
            TransposePattern::Nn
        );
        assert_eq!(
            TransposePattern::from_flags(false, true),
            TransposePattern::Nt
        );
        assert_eq!(
            TransposePattern::from_flags(true, false),
            TransposePattern::Tn
        );
        assert_eq!(
            TransposePattern::from_flags(true, true),
            TransposePattern::Tt
        );
    }

    // `reduce_bias_grad_rows_host` は `f64` アキュムレータで
    // 列ごとに蓄積するため（`autodiff::eval::reduce_bias_grad_rows` と
    // 同じ数値方式。クレート依存方向のため直接突合はできず、同一
    // アルゴリズムであることを手計算した期待値との一致で独立に確認
    // する）、単純な `f32` 逐次和なら桁落ちで消える寄与（`1e8 + 1.0 +
    // (-1e8)` の `1.0`）が保持される。
    #[test]
    fn reduce_bias_grad_rows_host_preserves_cancelling_contribution_via_f64_accumulator() {
        // g: [3, 2]（行優先 contiguous）。列 0 は 1e8 + 1.0 + -1e8。
        let data = vec![1.0e8, 10.0, 1.0, 20.0, -1.0e8, 30.0];
        let layout = MatrixLayout {
            rows: 3,
            cols: 2,
            ld: 2,
            transposed: false,
        };
        let got = reduce_bias_grad_rows_host(&data, &layout).expect("valid layout/data in test");

        // 対照: f32 逐次和では 1.0 の寄与が失われることの確認。
        let mut naive_f32_col0 = 0.0f32;
        naive_f32_col0 += 1.0e8;
        naive_f32_col0 += 1.0;
        naive_f32_col0 += -1.0e8;
        assert_eq!(
            naive_f32_col0, 0.0,
            "対照: f32 逐次和では桁落ちにより 1.0 の寄与が失われる"
        );

        assert_eq!(got.len(), 2);
        assert_eq!(
            got[0], 1.0,
            "f64 アキュムレータでは 1e8 + 1.0 + (-1e8) の 1.0 が保持されるはず"
        );
        assert_eq!(got[1], 60.0);
    }

    #[test]
    fn reduce_bias_grad_rows_host_transposed_view_matches_logical_shape() {
        // `g` が列優先 view（転置）の場合、`(row, col)` は
        // `data[col * ld + row]` で読む（本モジュール冒頭 doc「添字式」）。
        // 論理形状 [2, 3]（rows=2, cols=3）・実データは
        // `data[col*ld+row]`（ld=2）で `g[r][c] = data[c*2+r]` となる
        // 行列を手で構成する: g = [[1,3,5],[2,4,6]]。
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 2,
            transposed: true,
        };
        let got = reduce_bias_grad_rows_host(&data, &layout).expect("valid layout/data in test");
        // 列ごとの和: col0=1+2=3・col1=3+4=7・col2=5+6=11。
        assert_eq!(got, vec![3.0f32, 7.0, 11.0]);
    }

    #[test]
    fn reduce_bias_grad_rows_host_preserves_nan_and_inf() {
        let data = vec![-0.0, f32::NAN, f32::INFINITY, 1.0, -0.0, f32::NEG_INFINITY];
        let layout = MatrixLayout {
            rows: 3,
            cols: 2,
            ld: 2,
            transposed: false,
        };
        let got = reduce_bias_grad_rows_host(&data, &layout).expect("valid layout/data in test");
        // row0=[-0.0, NaN]・row1=[+inf, 1.0]・row2=[-0.0, -inf]。
        // col0: -0.0 + (+inf) + -0.0 = +inf
        assert!(got[0].is_infinite() && got[0] > 0.0);
        // col1: NaN + 1.0 + -inf = NaN
        assert!(got[1].is_nan());
    }

    // 回帰テスト（`reduce_bias_grad_rows_host`
    // doc「`rows == 1` は直接コピー」）: `rows == 1` の単純な `+=` 版
    // （`0.0f32 + (-0.0f32) == +0.0f32`）だと符号付きゼロが失われる
    // ことを直接検知する。転置 view（`transposed: true`）でも同じ
    // 契約が成立することを確認する。
    #[test]
    fn reduce_bias_grad_rows_host_single_row_preserves_negative_zero_sign() {
        let data = vec![-0.0f32, 0.0f32];
        let layout = MatrixLayout {
            rows: 1,
            cols: 2,
            ld: 2,
            transposed: false,
        };
        let got = reduce_bias_grad_rows_host(&data, &layout).expect("valid layout/data in test");
        assert!(
            got[0].is_sign_negative(),
            "rows == 1 では -0.0 の符号を保持するはず（reduce_to_shape との bit 完全一致契約）"
        );
        assert!(!got[1].is_sign_negative());

        // 転置 view: cols=1 の軸を rows==1 相当として扱う（`ld` 経由の
        // 添字式は転置版でも col*ld+row のため cols==1 で row 走査は
        // 単一要素になる想定だが、本関数の特殊扱いは `rows == 1` 判定
        // のみのため、転置 view でも `rows` フィールドの値で分岐する
        // ことを確認する）。
        let data_t = vec![-0.0f32, 0.0f32];
        let layout_t = MatrixLayout {
            rows: 1,
            cols: 2,
            ld: 1,
            transposed: true,
        };
        let got_t =
            reduce_bias_grad_rows_host(&data_t, &layout_t).expect("valid layout/data in test");
        assert!(got_t[0].is_sign_negative());
        assert!(!got_t[1].is_sign_negative());
    }

    // 回帰テスト: 空 `data` と最小 `MatrixLayout` を渡すと、契約違反検知が debug
    // ビルドの panic ではなく型付き `Err(BackendError::InvalidArgument)` に
    // なることを確認する（`required_span` によるオーバーフロー安全な事前
    // 検証。本モジュール冒頭の `reduce_bias_grad_rows_host` doc 参照）。
    #[test]
    fn reduce_bias_grad_rows_host_rejects_insufficient_data_instead_of_panicking() {
        let layout = MatrixLayout {
            rows: 1,
            cols: 1,
            ld: 1,
            transposed: false,
        };
        let err = reduce_bias_grad_rows_host(&[], &layout)
            .expect_err("空 data は required_span 未満のため Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    #[test]
    fn reduce_bias_grad_rows_host_rejects_overflowing_layout() {
        // `required_span` が `checked_mul`/`checked_add` でオーバーフローを
        // 検知するケース（`rows`/`ld` が usize::MAX 近傍）。
        let layout = MatrixLayout {
            rows: usize::MAX,
            cols: 2,
            ld: usize::MAX,
            transposed: false,
        };
        let err = reduce_bias_grad_rows_host(&[1.0, 2.0], &layout)
            .expect_err("layout の添字計算がオーバーフローするため Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    // 回帰テスト（`validate_gemm_bias_write_
    // ranges`）: weight・bias 書き込み範囲の重複検出。

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_full_overlap() {
        // 具体例: a=単位行列(2x2)・b=[[1,2],[3,4]]・
        // out_offset=0・bias=Some((0,2))。m=n=2 なので weight は [0,4)・
        // bias は [0,2) で完全に重なる。
        let err = validate_gemm_bias_write_ranges(2, 2, 0, 8, Some((0, 2)))
            .expect_err("weight・bias 範囲が重複するため Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_partial_overlap() {
        // weight [4, 8)・bias [6, 8) は末尾側で部分的に重なる。
        let err = validate_gemm_bias_write_ranges(2, 2, 4, 8, Some((6, 2)))
            .expect_err("weight・bias 範囲が部分的に重複するため Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    #[test]
    fn validate_gemm_bias_write_ranges_accepts_disjoint_ranges() {
        // weight [0, 4)・bias [4, 6) は互いに素（隣接するだけで重ならない）。
        validate_gemm_bias_write_ranges(2, 2, 0, 6, Some((4, 2)))
            .expect("互いに素な範囲は受理されるはず");
    }

    #[test]
    fn validate_gemm_bias_write_ranges_accepts_zero_rows_without_false_overlap() {
        // m == 0（空次元）は weight 範囲が空集合になるため、bias 範囲が
        // 数値上重なって見えても実際には書き込みが発生せず重複ではない。
        validate_gemm_bias_write_ranges(0, 2, 0, 8, Some((0, 2)))
            .expect("m == 0 は空範囲のため重複判定の対象外のはず");
    }

    #[test]
    fn validate_gemm_bias_write_ranges_accepts_no_bias() {
        validate_gemm_bias_write_ranges(2, 2, 0, 4, None)
            .expect("bias なしなら weight 範囲検査のみ通れば受理されるはず");
    }

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_out_of_bounds_weight() {
        let err = validate_gemm_bias_write_ranges(2, 2, 0, 3, None)
            .expect_err("out_numel を超える weight 範囲は Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_bias_n_mismatch() {
        let err = validate_gemm_bias_write_ranges(2, 2, 0, 8, Some((4, 3)))
            .expect_err("bias の n が GEMM の n と不一致のため Err のはず");
        assert!(matches!(
            err,
            fandhe_ai_tensor_core::device::BackendError::InvalidArgument(_)
        ));
    }

    /// デバイス view の写像が、ホスト版の `classify_2d`（格納の行優先 strides と
    /// その転置 view の strides）と一致することを固定する。
    #[test]
    fn device_view_layout_matches_classify_2d() {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        for &(r, c) in &[(2usize, 3usize), (7, 13), (64, 128), (1, 5), (5, 1)] {
            let row =
                matrix_layout_from_device_view(&[r, c], DeviceMatrixLayout::RowMajor).unwrap();
            // 縮退形状（1 行・1 列）は classify_2d が行優先側を先に返すため比較は
            // transposed でない側のみ厳密に行う。
            assert_eq!(
                Some(row),
                classify_2d(&[r, c], &[c as isize, 1]),
                "row-major [{r}, {c}]"
            );
            let tr =
                matrix_layout_from_device_view(&[r, c], DeviceMatrixLayout::Transposed).unwrap();
            assert_eq!(tr.rows, c);
            assert_eq!(tr.cols, r);
            assert_eq!(tr.ld, c);
            assert!(tr.transposed);
            if r > 1 && c > 1 {
                assert_eq!(
                    Some(tr),
                    classify_2d(&[c, r], &[1, c as isize]),
                    "transposed [{r}, {c}]"
                );
            }
        }
    }

    #[test]
    fn device_view_layout_rejects_non_rank2() {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        use fandhe_ai_tensor_core::device::BackendError;
        for shape in [&[4usize][..], &[2, 3, 4][..]] {
            let err =
                matrix_layout_from_device_view(shape, DeviceMatrixLayout::RowMajor).unwrap_err();
            assert!(matches!(err, BackendError::ShapeMismatch(_)), "{shape:?}");
        }
    }
}

#[cfg(test)]
mod batched_view_tests {
    use super::*;

    #[test]
    fn transposed_tail_gives_transposed_layout_and_batch_offsets() {
        // col_t: [N=2, G=1, P=4, K=3] strides [12, 12, 1, 4]（末尾 2 軸転置）
        let v = batched_operand_view(&[2, 1, 4, 3], &[12, 12, 1, 4], 4, 3, 24, 24).unwrap();
        assert!(v.layout.transposed);
        assert_eq!(v.layout.ld, 4);
        assert_eq!(v.batch_offset(0), Some(0));
        assert_eq!(v.batch_offset(1), Some(12));
        assert_eq!(v.batch_offset(2), None);
    }

    #[test]
    fn broadcast_batch_axis_has_zero_stride() {
        // w_mat [G=1,R,C] を [N=3,G=1,R,C] へ broadcast: stride [0,0,C,1]
        let v = batched_operand_view(&[3, 1, 2, 5], &[0, 0, 5, 1], 2, 5, 10, 30).unwrap();
        assert!((0..3).all(|i| v.batch_offset(i) == Some(0)));
    }

    #[test]
    fn broadcast_middle_axis() {
        // [B=2,1,..] -> [2,3,r=2,c=2]: strides [4,0,2,1]
        let v = batched_operand_view(&[2, 3, 2, 2], &[4, 0, 2, 1], 2, 2, 8, 24).unwrap();
        assert_eq!(v.batch_offset(0), Some(0));
        assert_eq!(v.batch_offset(2), Some(0));
        assert_eq!(v.batch_offset(3), Some(4));
        assert_eq!(v.batch_offset(5), Some(4));
    }

    #[test]
    fn rejects_unsupported_views() {
        // 負 stride
        assert!(batched_operand_view(&[2, 2, 2], &[-4, 2, 1], 2, 2, 8, 8).is_none());
        // 末尾 2 軸の不一致
        assert!(batched_operand_view(&[2, 2, 3], &[6, 3, 1], 2, 2, 12, 8).is_none());
        // 空次元
        assert!(batched_operand_view(&[0, 2, 2], &[4, 2, 1], 2, 2, 0, 0).is_none());
        // 到達範囲が view_len 超過
        assert!(batched_operand_view(&[2, 2, 2], &[4, 2, 1], 2, 2, 7, 8).is_none());
        // 実体化より大きい view
        assert!(batched_operand_view(&[2, 2, 2], &[100, 2, 1], 2, 2, 103, 8).is_none());
        // overflow
        assert!(
            batched_operand_view(
                &[usize::MAX, 2, 2],
                &[isize::MAX, 2, 1],
                2,
                2,
                8,
                usize::MAX
            )
            .is_none()
        );
        // rank 2
        assert!(batched_operand_view(&[2, 2], &[2, 1], 2, 2, 4, 4).is_none());
    }
}
