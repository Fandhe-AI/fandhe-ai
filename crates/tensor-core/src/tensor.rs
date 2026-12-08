//! テンソル型本体。
//!
//! `Tensor<T>` は `autodiff`（`Var`/`Tape` が非追跡の葉ノードとして保持
//! する）・各バックエンド（`backend-cpu`/`backend-cuda`/`backend-metal`
//! が演算グラフのノードをカーネルへ変換する際の入出力表現）から共通して
//! 参照される、本ライブラリの最も基礎的なデータ構造である
//! （spec 根拠: `docs/spec/05-tasks.md`、`docs/public-api-design.md`
//! §2）。
//!
//! 「行優先連続バッファ」のメモリレイアウト（`docs/spec/03-poc/poc-v2-1-tensor-cpu-gemm/`）を保ち、
//! 所有構造は `Arc<Storage<T>>` + `offset` + `strides`（`docs/public-api-design.md` §2.1）。
//! `Arc` 共有により `transpose`/`narrow`/`reshape`（contiguous ケース）がデータコピーなしで成立し、
//! `autodiff` のテープが同一データを複数ノードから参照する際の複製コストも避けられる。

use std::sync::Arc;

use crate::broadcast::{broadcast_shape, broadcast_strides};
use crate::element::Element;
use crate::error::ShapeError;

/// 実データを保持する共有バッファ。`Tensor` 間で `Arc` 共有される。
///
/// 非公開: 外部から直接構築・可変参照させると `Arc` 共有の前提
/// （複数 `Tensor` が同一データを指しうる）が壊れるため、公開 API は
/// すべて `Tensor` 経由に限定する。単一所有かつ非共有であることが
/// 分かっている経路（学習ループの勾配バッファ等）での `Arc::get_mut`
/// による in-place 更新最適化は行わず将来へ保留する
/// （`docs/public-api-design.md` §2.1 コメント）。
struct Storage<T: Element> {
    data: Vec<T>,
}

/// テンソル本体。`storage` を複数の `Tensor` が共有することで、view 系操作
/// （transpose/narrow/reshape の contiguous ケース）をデータコピーなしで表現する。
///
/// メモリレイアウトは行優先 + strides。`strides` は stride 0 ブロードキャスト（`broadcast_to`／
/// `broadcast_with`）と将来の負 stride 拡張に備えて `isize`（`docs/public-api-design.md` §2.1）。
///
/// `Clone` は `Arc` のポインタ複製のみで安価。`PartialEq` は意図的に derive しない:
/// `offset`/`strides` が異なる同値 view を構造的に不一致と誤判定するため。
// `Debug` は手書き実装（`tensor_fmt.rs`）。派生 `Debug` は構造体フィールドをそのまま出力して値が見えず、
// `Tape: Debug`（`docs/fusion-graph-design.md` §3.4）越しに多数の `Tensor` を持つ `Var`/`Op` のダンプで
// debuggability が得られないため、構造情報に打ち切り付きの値プレビューを加える。
#[derive(Clone)]
pub struct Tensor<T: Element> {
    storage: Arc<Storage<T>>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
}

/// 既存 view（`old_shape`/`old_strides`）を `new_shape` へコピーなしで reshape できる場合の strides を返す。
/// 表現できない形・負 stride・strides 計算のオーバーフローは `None`（呼び出し側は実体化へ落とす）。
fn view_strides(
    old_shape: &[usize],
    old_strides: &[isize],
    new_shape: &[usize],
) -> Option<Vec<isize>> {
    // torch `computeStride` と同型。負 stride・オーバーフローは None（fail-closed）。
    if old_strides.iter().any(|&s| s < 0) || old_shape.is_empty() {
        return None;
    }
    let mut new_strides = vec![0isize; new_shape.len()];
    let mut view_d = new_shape.len() as isize - 1;
    let mut chunk_base = *old_strides.last()?;
    let mut tensor_numel: isize = 1;
    let mut view_numel: isize = 1;
    for td in (0..old_shape.len()).rev() {
        tensor_numel = tensor_numel.checked_mul(isize::try_from(old_shape[td]).ok()?)?;
        let boundary = td == 0
            || (old_shape[td - 1] != 1
                && old_strides[td - 1] != tensor_numel.checked_mul(chunk_base)?);
        if boundary {
            while view_d >= 0 && (view_numel < tensor_numel || new_shape[view_d as usize] == 1) {
                new_strides[view_d as usize] = view_numel.checked_mul(chunk_base)?;
                view_numel =
                    view_numel.checked_mul(isize::try_from(new_shape[view_d as usize]).ok()?)?;
                view_d -= 1;
            }
            if view_numel != tensor_numel {
                return None;
            }
            if td > 0 {
                chunk_base = old_strides[td - 1];
                tensor_numel = 1;
                view_numel = 1;
            }
        }
    }
    if view_d != -1 {
        return None;
    }
    Some(new_strides)
}

/// 長さ 1 の軸を落とし、隣接軸を `strides[i] == strides[i+1] * shape[i+1]`
/// のとき 1 軸へ結合する（stride 0 同士も結合される）。全軸が長さ 1 なら空。
/// 呼び出し側は全 stride が非負であることを前提とする。
fn coalesce_dims(shape: &[usize], strides: &[isize]) -> (Vec<usize>, Vec<isize>) {
    let mut out_shape: Vec<usize> = Vec::with_capacity(shape.len());
    let mut out_strides: Vec<isize> = Vec::with_capacity(shape.len());
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim == 1 {
            continue;
        }
        if let (Some(last_dim), Some(last_stride)) = (out_shape.last_mut(), out_strides.last_mut())
        {
            let merged = isize::try_from(dim)
                .ok()
                .and_then(|d| stride.checked_mul(d));
            if merged == Some(*last_stride)
                && let Some(total) = last_dim.checked_mul(dim)
            {
                *last_dim = total;
                *last_stride = stride;
                continue;
            }
        }
        out_shape.push(dim);
        out_strides.push(stride);
    }
    (out_shape, out_strides)
}

/// shape から行優先（row-major）の strides を計算する。
///
/// 例: `[2, 3, 4]` → `[12, 4, 1]`。PoC-v2-1 の同名関数を `isize` 化して
/// 移植したもの（`docs/spec/03-poc/poc-v2-1-tensor-cpu-gemm/code/rust/src/tensor.rs`）。
/// サイズ 0 の軸を含む shape（空テンソル）にも対応する。
///
/// オーバーフロー方針: 本関数はすべての呼び出し元
/// （`Tensor::new`/`transpose`/`reshape`/`contiguous`）で事前に
/// `checked_numel` が `usize` 範囲の要素数積を検証済みの shape に
/// のみ適用されるため、通常到達しない。それでも `isize` は `usize` より
/// 表現範囲が狭く理論上超過しうる巨大 shape（実運用ではメモリ確保が
/// 先に失敗し到達不能）に備え、`checked_mul`（`ElementCountOverflow` を
/// 返す）ではなく `saturating_mul`（`isize::MAX` へクランプ）を用いる。
/// 本関数は `Result` を返さない内部ヘルパーであり、strides 計算単独の
/// オーバーフローを呼び出し元へ伝播する経路を持たないための妥協である。
fn row_major_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![0isize; shape.len()];
    let mut acc: isize = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        // shape[i] が 0 の場合でも acc は 0 になるが、空テンソルは
        // numel() が 0 のため後続アクセスは発生せず問題ない。
        acc = acc.saturating_mul(shape[i] as isize);
    }
    strides
}

/// shape の要素数積を `checked_mul` の畳み込みで計算する。
///
/// アロケーション前の要素数計算に整数オーバーフローが混入すると
/// 過小アロケーション・境界検査の不整合を招く（OWASP A03 相当の
/// 不正入力対策。`.claude/rules/security.md`）ため、`usize` の
/// オーバーフローを検査付きで検出する。
///
/// `pub(crate)`: 演算時 shape 検査（`ops_shape.rs`）が
/// matmul/reduction の出力 shape 確定時に同じオーバーフロー検査を要求
/// するため、クレート内で共有する。
pub(crate) fn checked_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(ShapeError::ElementCountOverflow)
}

/// `checked_numel` に加え、要素型 `T` でアロケーションした場合の
/// バイトサイズが `Vec` の allocation 上限（`isize::MAX` バイト。
/// `Vec::with_capacity`／`Iterator::collect` が capacity overflow で
/// panic する境界）に収まるかも検査する。
///
/// `checked_numel` 単体は要素数積が `usize` の範囲に収まるかしか
/// 見ないため、要素サイズが 1 バイトを超える型（`f32`/`i32` 等）では `shape = &[usize::MAX]` のように
/// 要素数積がオーバーフローしない shape でも通過し、後続の `Vec::with_capacity(numel)` が
/// capacity overflow で panic する（`.claude/rules/coding-rust.md` の本番経路 panic 禁止に反する DoS 経路）。
/// 乱数テンソル生成（`rng.rs` の `randn`/`rand`/`randint`）が `with_global_rng` のロックを取る前に
/// 本関数で事前検査すれば、確保不能な shape に乱数を消費せず `ShapeError::ElementCountOverflow` を返せる。
pub(crate) fn checked_numel_for<T>(shape: &[usize]) -> Result<usize, ShapeError> {
    let numel = checked_numel(shape)?;
    let elem_size = std::mem::size_of::<T>();
    if elem_size > 0 {
        let bytes = numel
            .checked_mul(elem_size)
            .ok_or(ShapeError::ElementCountOverflow)?;
        if bytes > isize::MAX as usize {
            return Err(ShapeError::ElementCountOverflow);
        }
    }
    Ok(numel)
}

impl<T: Element> Tensor<T> {
    /// 実行時 shape 検査を行うコンストラクタ（PoC-v2-1 で確定した方式）。
    /// `data.len()` が `shape` の要素数積と一致しない場合 `ShapeError` を
    /// 返す。要素数積のオーバーフローも生成前に検査する。
    pub fn new(data: Vec<T>, shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(ShapeError::ElementCountMismatch {
                expected,
                actual: data.len(),
            });
        }
        let strides = row_major_strides(shape);
        Ok(Tensor {
            storage: Arc::new(Storage { data }),
            offset: 0,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// `data` をコピーして `new` と同様に構築する。
    pub fn from_slice(data: &[T], shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        Tensor::new(data.to_vec(), shape)
    }

    /// 全要素 `T::zero()` で埋めたテンソルを生成する。
    /// shape の要素数積のオーバーフロー時に `Err` を返す
    /// （PoC の `expect` を排除し `Result` 化。本番経路で `unwrap`/
    /// `expect` を使わない方針。`.claude/rules/coding-rust.md`）。
    pub fn zeros(shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        Tensor::full(shape, T::zero())
    }

    /// 全要素 `T::one()` で埋めたテンソルを生成する。
    pub fn ones(shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        Tensor::full(shape, T::one())
    }

    /// 全要素を `value` で埋めたテンソルを生成する。
    pub fn full(shape: &[usize], value: T) -> Result<Tensor<T>, ShapeError> {
        // 要素数積が `usize` に収まっても `T` 込みのバイトサイズが `isize::MAX` を超える shape は
        // `vec![value; numel]` が capacity overflow で panic するため、
        // `checked_numel_for::<T>` で確保前に検査する。
        let numel = checked_numel_for::<T>(shape)?;
        let data = vec![value; numel];
        let strides = row_major_strides(shape);
        Ok(Tensor {
            storage: Arc::new(Storage { data }),
            offset: 0,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// 総コンストラクタ: `shape` から `numel` を導出し、添字 `0..numel` を `fill` で埋めて構築する。
    /// `fandhe_ai_autodiff::eval`（`crates/autodiff/src/eval.rs`）が shape とデータ長の一致を型で保証し、
    /// `unreachable!()` 経由のフォールバックを排除するための土台（`docs/fusion-graph-design.md` §2.5）。
    ///
    /// 要素数は `checked_numel` で求め `Result` を返す。本関数はクレート間契約として公開されており、
    /// `[usize::MAX, 2]` のような shape を排除できない。飽和乗算のまま `(0..numel).collect()` すると
    /// OOM abort／allocation panic を起こす DoS 経路になる（`.claude/rules/coding-rust.md` の本番経路 panic 禁止）。
    /// オーバーフロー shape は `Err(ShapeError::ElementCountOverflow)` として弾く。
    ///
    /// `fandhe_ai_autodiff::eval::build_tensor`（唯一の内部呼び出し元）は検査済みの shape だけを渡すため実運用では
    /// `Err` に到達しない。`Err` 分岐は `debug_assert!` で契約違反を検知しつつ [`Tensor::scalar`] を
    /// 安全側フォールバックとして返す（`eval.rs` は本番経路で `panic!`／`unwrap()` 等を使わない。
    /// `tests/architecture_boundaries.rs` で機械検査）。
    ///
    /// `pub` + `#[doc(hidden)]`: 公開 API ドキュメントに現れないクレート間内部契約（`autodiff` からのみ使う。
    /// `docs/fusion-graph-design.md` §3.4 と同型の判断）。
    #[doc(hidden)]
    pub fn from_shape_fill(
        shape: &[usize],
        mut fill: impl FnMut(usize) -> T,
    ) -> Result<Tensor<T>, ShapeError> {
        let numel = checked_numel(shape)?;
        let data: Vec<T> = (0..numel).map(&mut fill).collect();
        let strides = row_major_strides(shape);
        Ok(Tensor {
            storage: Arc::new(Storage { data }),
            offset: 0,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// rank-0（スカラー）テンソルを構築する真に infallible なコンストラクタ。
    /// shape `[]` の要素数積は `1` で、`checked_numel` は `checked_mul` を呼ばず `Ok(1)` を返すため、
    /// [`Tensor::from_shape_fill`] と違いオーバーフロー分岐が構造的に存在しない。
    /// `fandhe_ai_autodiff::eval::build_tensor`・`fandhe_ai_autodiff::tape` の安全側フォールバックが、
    /// 本番経路 panic 禁止規約を満たすために使う。
    pub fn scalar(value: T) -> Tensor<T> {
        Tensor {
            storage: Arc::new(Storage { data: vec![value] }),
            offset: 0,
            shape: Vec::new(),
            strides: Vec::new(),
        }
    }

    /// shape（各軸のサイズ）を返す。
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// strides（各軸を 1 進めた際の要素インデックス増分）を返す。
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// storage 先頭からの要素オフセットを返す。
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// 共有 `storage` の総要素数を返す（`self.numel()` とは異なり view
    /// が指す論理サイズではなく、`Arc` 共有元バッファの物理長）。
    ///
    /// `tensor_fmt.rs` の `Debug` 実装が構造情報（`Storage { len }` 相当）
    /// を維持表示するためのクレート内限定アクセサ。`Storage` 自体は
    /// private のため `tensor_fmt.rs`（同一クレートの sibling module）
    /// から直接フィールドへアクセスできず、この経由が必要になる。
    pub(crate) fn storage_len(&self) -> usize {
        self.storage.data.len()
    }

    /// 次元数（rank）を返す。
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// 全要素数を返す。
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// 要素数が 0 か判定する。
    pub fn is_empty(&self) -> bool {
        self.numel() == 0
    }

    /// 多次元インデックスから要素を取得する。
    ///
    /// `offset + Σ idx[i] * strides[i]` で対象要素の位置を解決する
    /// （stride ベースアクセスの受け入れ条件検証に用いる基本 API）。
    /// rank 不一致・軸範囲外は `None` を返す（型付きエラーではなく
    /// `Option` とするのは、ホットパスでの要素アクセスに `Result` の
    /// 分岐コストを強制しないため。範囲検査を伴う低頻度呼び出しの
    /// shape 検査は `ShapeError` を用いる view 系 API 側で行う）。
    pub fn get(&self, index: &[usize]) -> Option<T> {
        if index.len() != self.shape.len() {
            return None;
        }
        let mut pos: isize = self.offset as isize;
        for (i, &idx) in index.iter().enumerate() {
            if idx >= self.shape[i] {
                return None;
            }
            pos += idx as isize * self.strides[i];
        }
        self.storage.data.get(usize::try_from(pos).ok()?).copied()
    }

    /// contiguous な場合のみ、storage 全体を指すスライスを返す。
    ///
    /// 後続のカーネル実装（backend-cpu 等、#21 以降）がデータへ
    /// 直接アクセスする際の受け渡し口として想定する。非 contiguous な
    /// テンソル（transpose/narrow 後）は連続領域を保証できないため
    /// `None` を返す。
    ///
    /// `numel() == 0`（空テンソル）は `is_contiguous()` が常に `true` を
    /// 返す契約（上記コメント参照）に合わせ、ここでも無条件に
    /// `Some(&[])` を返す。連続する `narrow` 呼び出しにより `offset` が
    /// storage 長を超えて押し出された空テンソルでは
    /// `offset..offset`（`start == end` だが `start > storage.len()`）が
    /// `storage.data.get` で `None` になり得るため、要素 0 個の
    /// アクセスでは storage 範囲検査自体が無意味であることを踏まえ
    /// 早期 `Some(&[])` で切り上げる（`is_contiguous() == true` ならば
    /// `as_slice` が必ず成功するという呼び出し元の前提を守るため）。
    pub fn as_slice(&self) -> Option<&[T]> {
        if self.numel() == 0 {
            return Some(&[]);
        }
        if !self.is_contiguous() {
            return None;
        }
        let start = self.offset;
        let end = start + self.numel();
        self.storage.data.get(start..end)
    }

    /// ホスト可視の値を借用で読み出す。
    ///
    /// contiguous な場合は [`Self::as_slice`] の借用をそのまま
    /// `Cow::Borrowed` として返す（コピーなし）。非 contiguous な場合
    /// （`transpose`/`narrow` 後の view）のみ [`Self::contiguous`] で
    /// 1 回だけ実体化し `Cow::Owned` として返す（`Var::host_view`／
    /// facade 再エクスポートの内部実装が使う想定。`docs/public-api-
    /// design.md` §2.2 参照）。
    pub fn host_slice(&self) -> std::borrow::Cow<'_, [T]> {
        if let Some(slice) = self.as_slice() {
            std::borrow::Cow::Borrowed(slice)
        } else {
            // `contiguous()` は非 contiguous なら必ず参照カウント 1 の新規 `Arc<Storage>` を作るため、
            // 直後の `Arc::try_unwrap` は成功し、追加コピーなしで `Vec<T>` を取り出せる。
            // `Err` 分岐（他と共有された場合）は到達しない防御で、`Storage: Clone` ではないため
            // `data.clone()` を明示する。
            let Tensor { storage, .. } = self.contiguous();
            std::borrow::Cow::Owned(match Arc::try_unwrap(storage) {
                Ok(unique) => unique.data,
                Err(shared) => shared.data.clone(),
            })
        }
    }

    /// 非 contiguous な view でも、全 strides が非負である限り
    /// `[offset, offset + span)`（`span = 1 + Σ (shape_i − 1)·stride_i`）を storage から借用で返す。
    ///
    /// `as_slice`（contiguous 限定）と異なり転置 view もカバーする。`backend-metal::layout` が分類した view を、
    /// ホスト側で `contiguous()` せずそのまま GPU バッファへ渡すための口。返るスライスはそれ自体では論理形状を表さず、
    /// 呼び出し元が `layout` 側の `ld`/`transposed` 契約で再解釈する。
    ///
    /// - `numel() == 0`: `Some(&[])`（`as_slice` と同じ）
    /// - 負の stride を含む: `None`（現行の公開 API は負 stride を生成しないが、将来の拡張に備えた fail-safe）
    /// - `span` が storage 範囲を超える／`offset + span` がオーバーフローする: `None`
    pub fn as_view_slice(&self) -> Option<&[T]> {
        if self.numel() == 0 {
            return Some(&[]);
        }
        // span = 1 + Σ (shape_i − 1) * stride_i（各軸が到達しうる最大
        // オフセットの総和。dim == 0 の軸は `numel() == 0` の早期
        // リターンで捕捉済みのはずだが、万一の不整合に備え
        // `checked_sub` で防御する）。
        let mut span: usize = 1;
        for (&dim, &stride) in self.shape.iter().zip(self.strides.iter()) {
            if stride < 0 {
                return None;
            }
            let Some(dim_minus_one) = dim.checked_sub(1) else {
                continue;
            };
            let extent = dim_minus_one.checked_mul(stride as usize)?;
            span = span.checked_add(extent)?;
        }
        let start = self.offset;
        let end = start.checked_add(span)?;
        self.storage.data.get(start..end)
    }

    /// 2 軸の strides を入れ替えるのみ。常に zero-copy。
    /// 転置後は非 contiguous になりうる（`is_contiguous()` で判定）。
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Tensor<T>, ShapeError> {
        let rank = self.rank();
        if dim0 >= rank {
            return Err(ShapeError::AxisOutOfRange { axis: dim0, rank });
        }
        if dim1 >= rank {
            return Err(ShapeError::AxisOutOfRange { axis: dim1, rank });
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape,
            strides,
        })
    }

    /// rank 2 テンソル専用の転置（`transpose(0, 1)` への薄い委譲）。
    ///
    /// REQ-7（`docs/spec/archive/04-requirements.pre-behavior.md`）が明示する API 名。
    /// safetensors 経由でロードした PyTorch `nn.Linear.weight`
    /// （`[out_features, in_features]`）を matmul の右辺
    /// （`[in_features, out_features]`）へ変換する等、呼び出し側が
    /// **明示的に**転置する用途を想定する（`onnx-interop` クレートの
    /// safetensors ローダーが暗黙アダプタを設けない方針の一部。
    /// PoC-v2-6 `mlp.rs` の `Mlp::from_safetensors` と同型）。
    /// rank ≠ 2 は `ShapeError::RankMismatch` を返す。
    pub fn transpose_2d(&self) -> Result<Tensor<T>, ShapeError> {
        let rank = self.rank();
        if rank != 2 {
            return Err(ShapeError::RankMismatch {
                expected: 2,
                actual: rank,
            });
        }
        self.transpose(0, 1)
    }

    /// `perm` が指す軸順へ並べ替える N 階一般対応の転置（`transpose` の 2 軸限定を
    /// 補う）。`transpose` と同じ zero-copy 方式（`storage` を
    /// `Arc::clone` で共有し、`shape`／`strides` の並べ替えのみを行う）。
    ///
    /// `perm[k]` は出力軸 `k` が指す入力軸を表す（`out_shape[k] == self.shape()[perm[k]]`。
    /// ONNX `Transpose` の `perm` 属性と同じ規約。`onnx-interop::ops::shape_transform`
    /// の呼び出し元がこの規約に依存する）。`perm` の長さが rank と一致しない場合は
    /// `ShapeError::RankMismatch`、範囲外の軸は `ShapeError::AxisOutOfRange`、重複軸は
    /// `ShapeError::DuplicateAxis` を返す（perm が `0..rank` の順列であることを保証する）。
    pub fn permute(&self, perm: &[usize]) -> Result<Tensor<T>, ShapeError> {
        let rank = self.rank();
        if perm.len() != rank {
            return Err(ShapeError::RankMismatch {
                expected: rank,
                actual: perm.len(),
            });
        }
        let mut seen = vec![false; rank];
        for &axis in perm {
            if axis >= rank {
                return Err(ShapeError::AxisOutOfRange { axis, rank });
            }
            if seen[axis] {
                return Err(ShapeError::DuplicateAxis { axis });
            }
            seen[axis] = true;
        }
        let shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let strides: Vec<isize> = perm.iter().map(|&p| self.strides[p]).collect();
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape,
            strides,
        })
    }

    /// 指定軸の `[start, start+len)` をスライスする。offset/shape の
    /// 調整のみで常に zero-copy。
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Tensor<T>, ShapeError> {
        let rank = self.rank();
        if dim >= rank {
            return Err(ShapeError::AxisOutOfRange { axis: dim, rank });
        }
        let dim_size = self.shape[dim];
        let in_bounds = start.checked_add(len).is_some_and(|end| end <= dim_size);
        if !in_bounds {
            return Err(ShapeError::NarrowOutOfBounds {
                dim,
                start,
                len,
                dim_size,
            });
        }
        let mut shape = self.shape.clone();
        shape[dim] = len;
        // stride 0（ブロードキャスト view）でも
        // `start * 0 == 0` のため new_offset は不変であり、非負 offset の
        // 前提はそのまま成立する（本計算式の見直しは不要と確認済み）。
        // strides は依然として非負のみを保持する（transpose は入れ替えの
        // み・broadcast_strides は拡張軸を 0 にするのみで負値を導入しない）。
        let new_offset = self.offset as isize + start as isize * self.strides[dim];
        debug_assert!(new_offset >= 0, "narrow produced a negative offset");
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: new_offset.max(0) as usize,
            shape,
            strides: self.strides.clone(),
        })
    }

    /// 現在のテンソルが行優先で連続配置されているか判定する。
    /// サイズ 0・1 の軸は strides に依らず標準的に許容する
    /// （NumPy 等の慣習に合わせ、当該軸の stride 値は判定に用いない）。
    ///
    /// `numel() == 0`（空テンソル）は常に連続とみなす（NumPy 方式）。
    /// `transpose`／内側軸を長さ 0 まで `narrow` した後の空テンソルは
    /// 残った軸に非ゼロの stride を保持しうるが、`row_major_strides` は
    /// サイズ 0 の軸が存在すると外側の stride を 0 に潰す
    /// （`row_major_strides` の実装コメント参照）ため、要素アクセスが
    /// 発生しない空テンソルの軸ごと比較では偽陰性（誤って非連続と判定）
    /// になりうる。`reshape`/`as_slice` はいずれも本関数の結果を経由する
    /// ため、ここで早期 `true` を返すことで空テンソル同士の
    /// 有効な reshape・スライス取得を誤って弾かない。
    pub fn is_contiguous(&self) -> bool {
        if self.numel() == 0 {
            return true;
        }
        let expected = row_major_strides(&self.shape);
        for (i, &dim) in self.shape.iter().enumerate() {
            if dim <= 1 {
                continue;
            }
            if self.strides[i] != expected[i] {
                return false;
            }
        }
        true
    }

    /// 新しい shape へ再解釈する。contiguous な場合のみ zero-copy
    /// （storage を共有し新しい strides を割り当てるのみ）。
    ///
    /// 非 contiguous な場合は `ShapeError::NonContiguousReshape` を
    /// 返す（案 A。`docs/public-api-design.md` §2.2.1 が推奨する
    /// 安全側の方針。自動運転モードのため安全側に倒して採用した。
    /// 最終決定はユーザー承認事項として残っており、案 B（暗黙コピー）
    /// へ変更する場合はこの分岐のみを差し替えればよい）。
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        let expected = checked_numel(shape)?;
        if expected != self.numel() {
            return Err(ShapeError::ElementCountMismatch {
                expected,
                actual: self.numel(),
            });
        }
        if !self.is_contiguous() {
            return Err(ShapeError::NonContiguousReshape);
        }
        let strides = row_major_strides(shape);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// stride だけで表せるときに限り、コピーなしで `shape` へ reshape した view を返す
    /// （`torch.Tensor.view` と同じ規則。`reshape` と異なり非 contiguous 入力も受ける）。
    ///
    /// - contiguous 入力は [`Self::reshape`] と同一の結果
    /// - 表せない形・負 stride を含む入力は `NonContiguousReshape`
    /// - 要素数不一致・オーバーフローは `reshape` と同じエラー
    pub fn reshape_view(&self, shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        let expected = checked_numel(shape)?;
        if expected != self.numel() {
            return Err(ShapeError::ElementCountMismatch {
                expected,
                actual: self.numel(),
            });
        }
        if self.is_contiguous() {
            return self.reshape(shape);
        }
        let strides = view_strides(&self.shape, &self.strides, shape)
            .ok_or(ShapeError::NonContiguousReshape)?;
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// 一意所有・offset 0・contiguous・`data.len() == numel` のときだけ内部 `Vec` を
    /// 取り出す（`alloc::recycle_tensor_f32` 専用。`Arc::try_unwrap` により参照中の
    /// storage は絶対に取り出さない）。条件を満たさなければ自身を返す。
    pub(crate) fn try_into_unique_vec(self) -> Result<Vec<T>, Tensor<T>> {
        if self.offset != 0 || !self.is_contiguous() {
            return Err(self);
        }
        let numel = self.numel();
        let Tensor {
            storage,
            offset,
            shape,
            strides,
        } = self;
        match Arc::try_unwrap(storage) {
            Ok(unique) if unique.data.len() == numel => Ok(unique.data),
            Ok(unique) => Err(Tensor {
                storage: Arc::new(unique),
                offset,
                shape,
                strides,
            }),
            Err(shared) => Err(Tensor {
                storage: shared,
                offset,
                shape,
                strides,
            }),
        }
    }

    /// 非 contiguous な場合に、行優先連続バッファへ実体化した新しい
    /// `Tensor` を返す（常にコピーを伴う明示 API）。contiguous な場合は
    /// 自身の複製（`Arc` 共有のまま、コピーなし）を返す。
    pub fn contiguous(&self) -> Tensor<T> {
        if self.is_contiguous() {
            return self.clone();
        }
        let diag_token = crate::diag_timer::start(crate::diag_timer::DiagKind::ContiguousCopy);
        let shape = self.shape.clone();
        let numel = self.numel();
        // 非負 stride かつ範囲内の view は最内軸の区間ごとにコピーし、
        // それ以外（負 stride・範囲外）は要素ごとの `get` 走査へ落とす。
        let data = match self.contiguous_by_runs() {
            Some(data) => data,
            None => self.contiguous_by_index_walk(),
        };
        let strides = row_major_strides(&shape);
        crate::diag_timer::finish(diag_token, (numel * std::mem::size_of::<T>()) as u64);
        Tensor {
            storage: Arc::new(Storage { data }),
            offset: 0,
            shape,
            strides,
        }
    }

    /// 最内軸の区間（run）単位で行優先へコピーする。
    ///
    /// `as_view_slice` が `Some` の（全 stride 非負・範囲内の）view に限り
    /// 成立し、それ以外は `None`（呼び出し側が添字走査へ落とす）。
    /// 走査中の位置は view slice 内に収まることが事前検査で保証される。
    fn contiguous_by_runs(&self) -> Option<Vec<T>> {
        let src = self.as_view_slice()?;
        let numel = self.numel();
        let (shape, strides) = coalesce_dims(&self.shape, &self.strides);
        let mut out = Vec::with_capacity(numel);
        let Some((&len, &inner)) = shape.last().zip(strides.last()) else {
            // 全軸が長さ 1: 1 要素。
            out.push(*src.first()?);
            return Some(out);
        };
        let inner = inner as usize;
        let outer = shape.len() - 1;
        let mut counter = vec![0usize; outer];
        let mut base = 0usize;
        loop {
            if inner == 1 {
                out.extend_from_slice(src.get(base..base + len)?);
            } else if inner == 0 {
                out.extend(std::iter::repeat_n(*src.get(base)?, len));
            } else {
                let last = base + (len - 1) * inner;
                out.extend(src.get(base..=last)?.iter().step_by(inner).copied());
            }
            // 外側軸を行優先で繰り上げ、base を差分更新する。
            let mut axis = outer;
            loop {
                if axis == 0 {
                    return Some(out);
                }
                axis -= 1;
                // 加算前に判定し、base は常に検証済みの範囲内に留める。
                if counter[axis] + 1 < shape[axis] {
                    counter[axis] += 1;
                    base += strides[axis] as usize;
                    break;
                }
                base -= strides[axis] as usize * (shape[axis] - 1);
                counter[axis] = 0;
            }
        }
    }

    /// 多次元インデックスを行優先順に走査して実体化する（フォールバック）。
    ///
    /// 走査 index は各軸 `0..shape[axis]` に収まるため `get` の `None` は
    /// 到達不能で、本番経路では `T::zero()` に落とす。debug ビルドでは
    /// `debug_assert!` で検知する。
    fn contiguous_by_index_walk(&self) -> Vec<T> {
        let shape = &self.shape;
        let numel = self.numel();
        let mut data = Vec::with_capacity(numel);
        let mut index = vec![0usize; shape.len()];
        for _ in 0..numel {
            let value = self.get(&index);
            debug_assert!(
                value.is_some(),
                "contiguous(): shape 走査ロジックのバグにより index {index:?} が範囲外になった"
            );
            data.push(value.unwrap_or_else(T::zero));
            for axis in (0..shape.len()).rev() {
                index[axis] += 1;
                if index[axis] < shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
        data
    }

    /// `self` を `shape` へブロードキャストした zero-copy view を返す
    /// （NumPy `broadcast_to` 相当）。
    ///
    /// 拡張された軸（元の軸長 1 が `shape` 側で 1 より大きい値に
    /// 広がる軸）は stride 0 の view になり、`storage` は `Arc` 共有の
    /// ままデータ複製を伴わない。縮小方向（例: `[2,3]` → `[3]`）や
    /// 非互換 shape は `ShapeError::BroadcastIncompatible` を返す
    /// （`lhs` = 自身の shape・`rhs` = `shape`）。
    ///
    /// アロケーション（`Storage` 複製）を伴わないため `checked_numel`
    /// のオーバーフロー検査は本来不要だが、後続の `get`/`contiguous()`
    /// 呼び出しで扱う要素数が `usize` 範囲を超えないことを構築時点で
    /// 保証するため、他の生成系 API と同様に事前検査する
    /// （`.claude/rules/security.md` A03 観点: fail-closed）。
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Tensor<T>, ShapeError> {
        checked_numel(shape)?;
        if shape.len() < self.shape.len() {
            return Err(ShapeError::BroadcastIncompatible {
                lhs: self.shape.clone(),
                rhs: shape.to_vec(),
            });
        }
        let offset_axes = shape.len() - self.shape.len();
        for (src_axis, &target_dim) in self.shape.iter().zip(&shape[offset_axes..]) {
            if *src_axis != target_dim && *src_axis != 1 {
                return Err(ShapeError::BroadcastIncompatible {
                    lhs: self.shape.clone(),
                    rhs: shape.to_vec(),
                });
            }
        }
        let strides = broadcast_strides(&self.shape, &self.strides, shape.len());
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            offset: self.offset,
            shape: shape.to_vec(),
            strides,
        })
    }

    /// 二項演算向け: `self` と `other` を共通の shape（NumPy 互換
    /// ブロードキャスト規則で決定）へ揃えた view の組を返す。`backend-cpu` の elementwise カーネルや
    /// `autodiff` の演算入口が二項演算前の shape 整合に用いる想定。
    ///
    /// 共通 shape の算出は `broadcast_shape` に委譲し、両者を
    /// `broadcast_to` で view 化する。いずれかが失敗した場合は
    /// `ShapeError::BroadcastIncompatible` を返す。
    pub fn broadcast_with(&self, other: &Tensor<T>) -> Result<(Tensor<T>, Tensor<T>), ShapeError> {
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let lhs = self.broadcast_to(&shape)?;
        let rhs = other.broadcast_to(&shape)?;
        Ok((lhs, rhs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_strides_basic() {
        assert_eq!(row_major_strides(&[2, 3, 4]), vec![12, 4, 1]);
    }

    #[test]
    fn new_element_count_mismatch() {
        let err = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[2, 2]).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::ElementCountMismatch {
                expected: 4,
                actual: 3
            }
        ));
    }

    #[test]
    fn new_element_count_overflow() {
        let err = Tensor::<f32>::zeros(&[usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, ShapeError::ElementCountOverflow));
    }

    #[test]
    fn zeros_ones_full_values() {
        let z = Tensor::<f32>::zeros(&[2, 2]).unwrap();
        assert!(z.get(&[0, 0]).unwrap() == 0.0);
        assert_eq!(z.shape(), &[2, 2]);

        let o = Tensor::<f32>::ones(&[2, 2]).unwrap();
        assert_eq!(o.get(&[1, 1]).unwrap(), 1.0);

        let f = Tensor::<i32>::full(&[3], 7).unwrap();
        assert_eq!(f.get(&[2]).unwrap(), 7);

        let hz = Tensor::<half::f16>::zeros(&[2]).unwrap();
        assert_eq!(hz.get(&[0]).unwrap(), half::f16::ZERO);
        let ho = Tensor::<half::f16>::ones(&[2]).unwrap();
        assert_eq!(ho.get(&[0]).unwrap(), half::f16::ONE);
    }

    #[test]
    fn empty_tensor() {
        let t = Tensor::<f32>::zeros(&[0, 3]).unwrap();
        assert!(t.is_empty());
        assert_eq!(t.numel(), 0);
    }

    /// `from_shape_fill` は要素数積がオーバーフローする shape（`[usize::MAX, 2]`）を、
    /// 巨大 allocation を試みる前に `ShapeError::ElementCountOverflow` で拒否する
    /// （`fill` は一度も呼ばれない）。
    #[test]
    fn from_shape_fill_rejects_overflowing_shape() {
        let err = Tensor::<f32>::from_shape_fill(&[usize::MAX, 2], |_| 0.0).unwrap_err();
        assert!(matches!(err, ShapeError::ElementCountOverflow));
    }

    #[test]
    fn from_shape_fill_builds_expected_tensor() {
        let t = Tensor::<f32>::from_shape_fill(&[2, 2], |i| i as f32).unwrap();
        assert_eq!(t.shape(), &[2, 2]);
        assert_eq!(t.get(&[0, 0]), Some(0.0));
        assert_eq!(t.get(&[1, 1]), Some(3.0));
    }

    /// `Tensor::scalar` は shape `[]` 固定のため `checked_numel` が
    /// 一度も `checked_mul` を呼ばず常に成功する（infallible な設計の
    /// 根拠。`tensor.rs` の該当ドキュメンテーションコメント参照）。
    #[test]
    fn scalar_builds_rank0_tensor() {
        let t = Tensor::scalar(42.0f32);
        assert_eq!(t.shape(), &[] as &[usize]);
        assert_eq!(t.numel(), 1);
        assert_eq!(t.get(&[]), Some(42.0));
    }

    #[test]
    fn transpose_strides_and_contiguity() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        assert_eq!(tt.shape(), &[3, 2]);
        assert_eq!(tt.strides(), &[1, 3]);
        assert!(!tt.is_contiguous());
        // 転置後も要素アクセスは元データと整合する: t[i][j] == tt[j][i]
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(t.get(&[i, j]), tt.get(&[j, i]));
            }
        }
    }

    #[test]
    fn transpose_axis_out_of_range() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.transpose(0, 5).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::AxisOutOfRange { axis: 5, rank: 2 }
        ));
    }

    #[test]
    fn permute_identity_is_zero_copy() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let p = t.permute(&[0, 1]).unwrap();
        assert_eq!(p.shape(), t.shape());
        assert_eq!(p.strides(), t.strides());
        assert!(Arc::ptr_eq(&t.storage, &p.storage));
    }

    #[test]
    fn permute_rank3_matches_expected_layout() {
        // shape [2,3,4]、perm [2,0,1] -> 出力 shape [4,2,3]。
        // out[c,a,b] == t[a,b,c]（perm[k] は出力軸 k が指す入力軸）。
        let numel = 2 * 3 * 4;
        let t = Tensor::<f32>::new((0..numel).map(|v| v as f32).collect(), &[2, 3, 4]).unwrap();
        let p = t.permute(&[2, 0, 1]).unwrap();
        assert_eq!(p.shape(), &[4, 2, 3]);
        assert!(!p.is_contiguous());
        assert!(Arc::ptr_eq(&t.storage, &p.storage));
        for a in 0..2 {
            for b in 0..3 {
                for c in 0..4 {
                    assert_eq!(
                        p.get(&[c, a, b]),
                        t.get(&[a, b, c]),
                        "mismatch at a={a} b={b} c={c}"
                    );
                }
            }
        }
        // contiguous() 実体化後も同じ論理値を保つ（onnx-interop の
        // permute(perm).contiguous() 置換パターンの回帰確認）。
        let pc = p.contiguous();
        assert!(pc.is_contiguous());
        for a in 0..2 {
            for b in 0..3 {
                for c in 0..4 {
                    assert_eq!(pc.get(&[c, a, b]), t.get(&[a, b, c]));
                }
            }
        }
    }

    #[test]
    fn permute_rank_mismatch_rejected() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.permute(&[0]).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::RankMismatch {
                expected: 2,
                actual: 1
            }
        ));
    }

    #[test]
    fn permute_axis_out_of_range_rejected() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.permute(&[0, 5]).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::AxisOutOfRange { axis: 5, rank: 2 }
        ));
    }

    #[test]
    fn permute_duplicate_axis_rejected() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.permute(&[0, 0]).unwrap_err();
        assert!(matches!(err, ShapeError::DuplicateAxis { axis: 0 }));
    }

    #[test]
    fn narrow_offset_and_shape() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let n = t.narrow(1, 1, 2).unwrap();
        assert_eq!(n.shape(), &[2, 2]);
        assert_eq!(n.get(&[0, 0]).unwrap(), 1.0);
        assert_eq!(n.get(&[1, 1]).unwrap(), 5.0);
    }

    #[test]
    fn narrow_out_of_bounds() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.narrow(1, 2, 2).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::NarrowOutOfBounds {
                dim: 1,
                start: 2,
                len: 2,
                dim_size: 3
            }
        ));
    }

    #[test]
    fn narrow_out_of_bounds_overflow_display_does_not_panic() {
        // `start.checked_add(len)` がオーバーフローするケース
        // （`start` が `usize::MAX` 付近）でも `ShapeError` の
        // `Display` 実装（error.rs）が panic せず整形できることを
        // 検証する（`saturating_add` によるオーバーフロー回避の回帰テスト）。
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.narrow(0, usize::MAX, 1).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::NarrowOutOfBounds {
                dim: 0,
                start: usize::MAX,
                len: 1,
                dim_size: 2
            }
        ));
        let _ = err.to_string();
    }

    #[test]
    fn narrow_axis_out_of_range() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.narrow(5, 0, 1).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::AxisOutOfRange { axis: 5, rank: 2 }
        ));
    }

    #[test]
    fn reshape_contiguous_is_zero_copy() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let r = t.reshape(&[3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
        assert!(Arc::ptr_eq(&t.storage, &r.storage));
    }

    #[test]
    fn reshape_element_count_mismatch() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.reshape(&[4, 4]).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::ElementCountMismatch {
                expected: 16,
                actual: 6
            }
        ));
    }

    #[test]
    fn reshape_non_contiguous_errors_and_contiguous_recovers() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        let err = tt.reshape(&[6]).unwrap_err();
        assert!(matches!(err, ShapeError::NonContiguousReshape));

        let c = tt.contiguous();
        assert!(c.is_contiguous());
        let r = c.reshape(&[6]).unwrap();
        assert_eq!(r.shape(), &[6]);
        // contiguous() 経由の値は転置後の論理順（行優先で tt を読んだ順）と一致する。
        let expected: Vec<f32> = (0..3)
            .flat_map(|j| (0..2).map(move |i| (i * 3 + j) as f32))
            .collect();
        let got: Vec<f32> = (0..6).map(|i| r.get(&[i]).unwrap()).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn clone_shares_storage() {
        let t = Tensor::<f32>::zeros(&[2, 2]).unwrap();
        let v = t.narrow(0, 0, 1).unwrap();
        let v_clone = v.clone();
        assert!(Arc::ptr_eq(&v.storage, &v_clone.storage));
    }

    #[test]
    fn as_slice_contiguous_only() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        assert!(t.as_slice().is_some());
        let tt = t.transpose(0, 1).unwrap();
        assert!(tt.as_slice().is_none());
    }

    /// `host_slice()` は contiguous な場合 `Cow::Borrowed`（コピーなし）
    /// を返す。
    #[test]
    fn host_slice_contiguous_is_borrowed_and_bit_exact() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let view = t.host_slice();
        assert!(matches!(view, std::borrow::Cow::Borrowed(_)));
        assert_eq!(&*view, t.as_slice().unwrap());
    }

    /// `host_slice()` は非 contiguous（transpose 後）な場合 1 回だけ実体化した `Cow::Owned` を返し、
    /// `contiguous().as_slice()` と bit 同一である（二重コピーを経由しない）。
    #[test]
    fn host_slice_non_contiguous_is_owned_and_bit_exact() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        let expected = tt.contiguous().as_slice().unwrap().to_vec();

        let view = tt.host_slice();
        assert!(matches!(view, std::borrow::Cow::Owned(_)));
        assert_eq!(
            view.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "host_slice() は contiguous().as_slice() と bit 同一のはず"
        );
    }

    // `as_view_slice` は非 contiguous view（transpose 後）
    // でも storage の借用を返す（`backend-metal::layout::classify_2d` が
    // 分類した view をホスト側転置コピーなしで GPU へアップロードする
    // 受け渡し口）。
    #[test]
    fn as_view_slice_contiguous_matches_as_slice() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        assert_eq!(t.as_view_slice(), t.as_slice());
    }

    #[test]
    fn as_view_slice_returns_some_after_transpose() {
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        assert!(tt.as_slice().is_none());
        // strides == [1, 3]（非負）のため view slice は storage 全体を
        // 借用できる（storage 自体は転置されておらず、strides の入れ替え
        // のみで表現されている）。
        assert_eq!(
            tt.as_view_slice(),
            Some(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0][..])
        );
    }

    #[test]
    fn as_view_slice_after_narrow_offsets_correctly() {
        let t = Tensor::<f32>::new((0..12).map(|v| v as f32).collect(), &[4, 3]).unwrap();
        let n = t.narrow(0, 1, 2).unwrap();
        // narrow(dim=0, start=1, len=2) → offset=3、shape=[2,3]、
        // strides=[3,1] のままで、span = 1 + (2-1)*3 + (3-1)*1 = 6
        // なので storage[3..9] を借用する。
        assert_eq!(n.as_view_slice(), Some(&[3.0, 4.0, 5.0, 6.0, 7.0, 8.0][..]));
    }

    #[test]
    fn as_view_slice_empty_tensor_is_empty_slice() {
        let t = Tensor::<f32>::zeros(&[0, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        assert_eq!(tt.as_view_slice(), Some(&[][..]));
    }

    #[test]
    fn as_view_slice_broadcast_stride_zero_is_in_bounds() {
        // stride 0（ブロードキャスト view）は非負のため `as_view_slice`
        // は `None` を返さない契約（`classify_2d` 側が別途 stride 0 を
        // 拒否するため GEMM 入口へは伝播しない。本メソッド自体は
        // 「非負 stride なら範囲内借用を返す」という単純な契約に留める）。
        let t = Tensor::<f32>::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        let b = t.broadcast_to(&[2, 3]).unwrap();
        assert_eq!(b.strides(), &[0, 1]);
        assert_eq!(b.as_view_slice(), Some(&[1.0, 2.0, 3.0][..]));
    }

    // transpose／内側軸を長さ 0 まで narrow した空テンソル（numel == 0）は連続とみなされる
    // （NumPy 方式）。is_contiguous・reshape・as_slice の回帰テスト。
    #[test]
    fn empty_tensor_after_transpose_is_contiguous() {
        let t = Tensor::<f32>::zeros(&[0, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap();
        assert_eq!(tt.shape(), &[3, 0]);
        assert!(tt.numel() == 0);
        assert!(tt.is_contiguous());
        assert!(tt.as_slice().is_some());
        let r = tt.reshape(&[0]).unwrap();
        assert_eq!(r.shape(), &[0]);
    }

    #[test]
    fn empty_tensor_after_inner_narrow_is_contiguous() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let n = t.narrow(1, 0, 0).unwrap();
        assert_eq!(n.shape(), &[2, 0]);
        assert!(n.numel() == 0);
        assert!(n.is_contiguous());
        assert!(n.as_slice().is_some());
        let r = n.reshape(&[0]).unwrap();
        assert_eq!(r.shape(), &[0]);
    }

    // numel() == 0 でも is_contiguous == true なら as_slice は必ず成功する契約の回帰テスト。
    // narrow を 2 段階（dim=1 で末尾まで、続けて dim=0 で 1 要素分）適用し、
    // offset > storage.len() の空テンソルを作る。
    #[test]
    fn empty_tensor_with_offset_past_storage_len_as_slice_succeeds() {
        let t = Tensor::<f32>::zeros(&[1, 3]).unwrap();
        let n1 = t.narrow(1, 3, 0).unwrap();
        assert_eq!(n1.shape(), &[1, 0]);
        let n2 = n1.narrow(0, 1, 0).unwrap();
        assert_eq!(n2.shape(), &[0, 0]);
        assert!(n2.numel() == 0);
        // offset が storage 長（3）を超えて押し出されていることを前提の
        // 回帰条件として明示する。
        assert!(n2.offset > n2.storage.data.len());
        assert!(n2.is_contiguous());
        assert_eq!(n2.as_slice(), Some(&[][..]));
    }

    // --- broadcast_to / broadcast_with ---

    #[test]
    fn broadcast_to_expands_row_vector_over_matrix() {
        // PoC-v2-1 の add_broadcasts_row_vector_over_matrix と同じ形状組合せ
        // ([2,3] + [3]) を broadcast view として再現する（受け入れ条件の
        // 直接検証: 代表的な形状組合せでブロードキャスト結果が期待値と一致）。
        let row = Tensor::<f32>::new(vec![10.0, 20.0, 30.0], &[3]).unwrap();
        let b = row.broadcast_to(&[2, 3]).unwrap();
        assert_eq!(b.shape(), &[2, 3]);
        // 補完された先頭軸・拡張されない末尾軸はいずれも stride 0 ではなく、
        // 補完軸のみ 0（元 shape に軸が存在しないため）。
        assert_eq!(b.strides(), &[0, 1]);
        assert!(Arc::ptr_eq(&row.storage, &b.storage));
        // 両方の行が同じ値を指す（zero-copy 繰り返し読み）。
        for i in 0..2 {
            assert_eq!(b.get(&[i, 0]).unwrap(), 10.0);
            assert_eq!(b.get(&[i, 1]).unwrap(), 20.0);
            assert_eq!(b.get(&[i, 2]).unwrap(), 30.0);
        }
        // 非 contiguous（拡張軸を含む）ため実体化して期待値と突き合わせる。
        let c = b.contiguous();
        assert!(c.is_contiguous());
        let expected = [10.0, 20.0, 30.0, 10.0, 20.0, 30.0];
        for (i, &v) in expected.iter().enumerate() {
            assert_eq!(c.get(&[i / 3, i % 3]).unwrap(), v);
        }
    }

    #[test]
    fn broadcast_to_leading_axis_size_one_gets_stride_zero() {
        let t = Tensor::<f32>::new((0..5).map(|v| v as f32).collect(), &[1, 5]).unwrap();
        let b = t.broadcast_to(&[8, 5]).unwrap();
        assert_eq!(b.shape(), &[8, 5]);
        assert_eq!(b.strides(), &[0, 1]);
        for row in 0..8 {
            for col in 0..5 {
                assert_eq!(b.get(&[row, col]).unwrap(), col as f32);
            }
        }
    }

    #[test]
    fn broadcast_to_rejects_shrinking_shape() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.broadcast_to(&[3]).unwrap_err();
        assert!(matches!(
            err,
            ShapeError::BroadcastIncompatible { lhs, rhs }
                if lhs == vec![2, 3] && rhs == vec![3]
        ));
    }

    #[test]
    fn broadcast_to_rejects_incompatible_trailing_axis() {
        let t = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let err = t.broadcast_to(&[2, 4]).unwrap_err();
        assert!(matches!(err, ShapeError::BroadcastIncompatible { .. }));
    }

    #[test]
    fn broadcast_to_scalar_rank_zero() {
        let t = Tensor::<f32>::new(vec![42.0], &[]).unwrap();
        let b = t.broadcast_to(&[2, 3]).unwrap();
        assert_eq!(b.shape(), &[2, 3]);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(b.get(&[i, j]).unwrap(), 42.0);
            }
        }
    }

    #[test]
    fn broadcast_to_zero_size_axis() {
        // NumPy 準拠でサイズ 0 軸への broadcast_to は許容される（[3] → [0,3]）。
        let t = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let b = t.broadcast_to(&[0, 3]).unwrap();
        assert_eq!(b.shape(), &[0, 3]);
        assert!(b.is_empty());
    }

    #[test]
    fn broadcast_to_element_count_overflow() {
        let t = Tensor::<f32>::zeros(&[1]).unwrap();
        let err = t.broadcast_to(&[usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, ShapeError::ElementCountOverflow));
    }

    #[test]
    fn broadcast_to_composes_with_transpose_and_narrow() {
        // 転置済み（非標準 strides）view からの broadcast_to、および
        // narrow との合成が正しく動作することを確認する。
        let t = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let tt = t.transpose(0, 1).unwrap(); // shape [3, 2], strides [1, 3]
        let n = tt.narrow(1, 1, 1).unwrap(); // shape [3, 1]
        let b = n.broadcast_to(&[3, 4]).unwrap();
        assert_eq!(b.shape(), &[3, 4]);
        for row in 0..3 {
            let expected = t.get(&[1, row]).unwrap();
            for col in 0..4 {
                assert_eq!(b.get(&[row, col]).unwrap(), expected);
            }
        }
    }

    #[test]
    fn broadcast_with_common_shape_and_zero_copy() {
        let a = Tensor::<f32>::new((0..6).map(|v| v as f32).collect(), &[2, 3]).unwrap();
        let b = Tensor::<f32>::new(vec![100.0, 200.0, 300.0], &[3]).unwrap();
        let (ba, bb) = a.broadcast_with(&b).unwrap();
        assert_eq!(ba.shape(), &[2, 3]);
        assert_eq!(bb.shape(), &[2, 3]);
        assert!(Arc::ptr_eq(&a.storage, &ba.storage));
        assert!(Arc::ptr_eq(&b.storage, &bb.storage));
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(ba.get(&[i, j]), a.get(&[i, j]));
                assert_eq!(bb.get(&[i, j]).unwrap(), b.get(&[j]).unwrap());
            }
        }
    }

    #[test]
    fn broadcast_with_incompatible_returns_error() {
        let a = Tensor::<f32>::zeros(&[2, 3]).unwrap();
        let b = Tensor::<f32>::zeros(&[4]).unwrap();
        let err = a.broadcast_with(&b).unwrap_err();
        assert!(matches!(err, ShapeError::BroadcastIncompatible { .. }));
    }

    // --- contiguous() の区間コピー経路の回帰（変更前の添字走査とビット一致） ---

    trait Bits: Element {
        fn key(&self) -> u64;
        fn sample(i: usize) -> Self;
    }
    impl Bits for f32 {
        fn key(&self) -> u64 {
            u64::from(self.to_bits())
        }
        fn sample(i: usize) -> Self {
            match i % 7usize {
                0 => f32::NAN,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => f32::from_bits(0x7fc0_0001 + i as u32),
                4 => f32::MIN_POSITIVE / 4.0,
                _ => i as f32 * 0.37 - 5.0,
            }
        }
    }
    impl Bits for bool {
        fn key(&self) -> u64 {
            u64::from(*self)
        }
        fn sample(i: usize) -> Self {
            i.is_multiple_of(3)
        }
    }
    impl Bits for i64 {
        fn key(&self) -> u64 {
            *self as u64
        }
        fn sample(i: usize) -> Self {
            (i as i64 - 40) * 1_000_000_007
        }
    }

    /// 変更前と同じ要素ごとの `get` 走査による参照実装。
    fn reference_contiguous<T: Bits>(t: &Tensor<T>) -> Vec<u64> {
        let shape = t.shape().to_vec();
        let mut index = vec![0usize; shape.len()];
        let mut out = Vec::new();
        for _ in 0..t.numel() {
            out.push(t.get(&index).unwrap().key());
            for axis in (0..shape.len()).rev() {
                index[axis] += 1;
                if index[axis] < shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
        out
    }

    fn assert_contiguous_matches<T: Bits>(view: &Tensor<T>) {
        let c = view.contiguous();
        assert_eq!(c.shape(), view.shape());
        assert!(c.is_contiguous());
        if !view.is_contiguous() {
            assert_eq!(c.offset(), 0);
        }
        let got: Vec<u64> = c.as_slice().unwrap().iter().map(Bits::key).collect();
        assert_eq!(got, reference_contiguous(view));
    }

    fn src<T: Bits>(shape: &[usize]) -> Tensor<T> {
        let n: usize = shape.iter().product();
        Tensor::new((0..n).map(T::sample).collect(), shape).unwrap()
    }

    fn check_view_cases<T: Bits>() {
        // 最内軸 narrow（stride 1・offset 非 0・区間が飛び飛び）。
        assert_contiguous_matches(&src::<T>(&[4, 6]).narrow(1, 2, 3).unwrap());
        assert_contiguous_matches(&src::<T>(&[4, 6]).narrow(0, 1, 2).unwrap());
        // transpose（最内 stride > 1）。
        assert_contiguous_matches(&src::<T>(&[3, 5]).transpose(0, 1).unwrap());
        assert_contiguous_matches(&src::<T>(&[2, 3, 5]).transpose(1, 2).unwrap());
        assert_contiguous_matches(&src::<T>(&[2, 3, 5]).permute(&[2, 0, 1]).unwrap());
        // broadcast（外側 stride 0・内側 stride 0・scalar）。
        assert_contiguous_matches(&src::<T>(&[1, 4]).broadcast_to(&[3, 4]).unwrap());
        assert_contiguous_matches(&src::<T>(&[4, 1]).broadcast_to(&[4, 3]).unwrap());
        assert_contiguous_matches(&src::<T>(&[]).broadcast_to(&[5]).unwrap());
        assert_contiguous_matches(&src::<T>(&[]).broadcast_to(&[2, 3]).unwrap());
        assert_contiguous_matches(&src::<T>(&[3]).broadcast_to(&[2, 2, 3]).unwrap());
        // 合成。
        assert_contiguous_matches(
            &src::<T>(&[1, 4])
                .broadcast_to(&[3, 4])
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        );
        assert_contiguous_matches(
            &src::<T>(&[4, 5])
                .narrow(1, 1, 3)
                .unwrap()
                .permute(&[1, 0])
                .unwrap(),
        );
        assert_contiguous_matches(
            &src::<T>(&[5, 6, 4])
                .narrow(0, 1, 3)
                .unwrap()
                .transpose(0, 2)
                .unwrap()
                .narrow(1, 1, 4)
                .unwrap(),
        );
        // 長さ 1 の軸を挟む形。
        assert_contiguous_matches(&src::<T>(&[3, 1, 4]).transpose(0, 2).unwrap());
        assert_contiguous_matches(&src::<T>(&[1, 1]).transpose(0, 1).unwrap());
        // rank 5 の逆順 permute。
        assert_contiguous_matches(
            &src::<T>(&[2, 3, 1, 4, 2])
                .permute(&[4, 3, 2, 1, 0])
                .unwrap(),
        );
        // rank 1 narrow。
        assert_contiguous_matches(&src::<T>(&[7]).narrow(0, 2, 4).unwrap());
        // rank 0 と空テンソルは is_contiguous の早期 return を通る（新経路ではない）。
        assert_contiguous_matches(&src::<T>(&[]));
        assert_contiguous_matches(
            &Tensor::<T>::new(vec![], &[0, 3])
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        );
    }

    #[test]
    fn contiguous_runs_match_reference_f32() {
        check_view_cases::<f32>();
    }

    #[test]
    fn contiguous_runs_match_reference_bool() {
        check_view_cases::<bool>();
    }

    #[test]
    fn contiguous_runs_match_reference_i64() {
        check_view_cases::<i64>();
    }

    #[test]
    fn contiguous_negative_stride_falls_back_to_index_walk() {
        let base = src::<f32>(&[5]);
        let rev = Tensor {
            storage: Arc::clone(&base.storage),
            offset: 4,
            shape: vec![5],
            strides: vec![-1],
        };
        assert!(rev.as_view_slice().is_none());
        let got: Vec<f32> = rev.contiguous().as_slice().unwrap().to_vec();
        let want: Vec<f32> = (0..5).rev().map(|i| base.get(&[i]).unwrap()).collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn coalesce_dims_rules() {
        assert_eq!(coalesce_dims(&[2, 3, 4], &[12, 4, 1]), (vec![24], vec![1]));
        assert_eq!(coalesce_dims(&[2, 3], &[1, 2]), (vec![2, 3], vec![1, 2]));
        assert_eq!(coalesce_dims(&[3, 4], &[0, 1]), (vec![3, 4], vec![0, 1]));
        assert_eq!(coalesce_dims(&[4, 3], &[1, 0]), (vec![4, 3], vec![1, 0]));
        assert_eq!(coalesce_dims(&[2, 3], &[0, 0]), (vec![6], vec![0]));
        assert_eq!(coalesce_dims(&[1, 1], &[5, 7]), (vec![], vec![]));
        assert_eq!(coalesce_dims(&[1, 5, 1], &[9, 2, 3]), (vec![5], vec![2]));
    }
}
