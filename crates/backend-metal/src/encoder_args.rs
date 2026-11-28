//! compute encoder へのバッファ・スカラー引数結線の共有ヘルパー
//! （イシュー #3137・監査記録 `docs/gpu-linalg-kernel-launch-unsafe-audit.md`
//! §3 の案 A）。
//!
//! # 役割と呼び出し文脈
//!
//! objc2-metal の `setBuffer_offset_atIndex`／`setBytes_length_atIndex` は
//! `unsafe fn` である。`rnn_cell.rs`・`sort.rs` に個別にあった同型の
//! ヘルパー（MT-1・MT-2）を本モジュールへ移設し、`linalg_kernel.rs` を含む
//! 呼び出し元が共有する。`unsafe` ブロック数の内訳は、MT-1・MT-2 の移設が
//! 正味 0、MT-3（#4516）の `set_buffer_arg_at` が 1 ブロックの新設、同じ PR で
//! MT-8〜MT-10 のインライン結線 3 つを MT-3 へ置き換えて −3（クレート全体で
//! 186 → 184。監査記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §21.2）。
//! 各呼び出し元は `ctx.dispatch_sync` 内（関数スコープでバッファ生存を保証）か
//! `ctx.encode` 内（`resources` による retain が同じ役割を果たす。同 §4.3 の L1）で
//! 本ヘルパーを呼ぶ。
//!
//! # offset 付き結線（MT-3。イシュー #4516）
//! [`set_buffer_arg_at`] は byte offset を伴う結線の**唯一の入口**で、検査済みの [`CheckedBufferArg`]
//! だけを受ける。検査（O1・O2・O3'・O6・O7）は純関数 `buffer_arg_model::check_buffer_args` が
//! 最初の encode より前に済ませ、[`check_buffer_args`] がその結果から [`CheckedBufferArg`] を作る。
//! 生の `&MtlBuffer` と byte offset を受ける版は作らない（監査 §12 条件 1）。

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::buffer_arg_model::{self, BufferArgError, BufferArgSpec};

/// バッファを `index` バッファスロットへ結線する（MT-1）。
///
/// SAFETY: `setBuffer_offset_atIndex` は生存中の `MTLBuffer` への参照を保持する
/// のみで即座に読み書きしない。呼び出し元がコマンドバッファの完了まで `buf` の
/// 生存を保証する（`dispatch_sync` なら関数スコープで生存、`encode` なら
/// `resources` で retain）。`index` は対象 MSL の `[[buffer(i)]]` と一致させる
/// 責務を呼び出し側が負う。
pub(crate) fn set_buffer_arg(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf: &MtlBuffer,
    index: usize,
) {
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(buf), 0, index);
    }
}

/// `values`（`constant uint&` 系スカラー引数）を `start_index` から連番の
/// バッファインデックスへ順に `setBytes_length_atIndex` で複製する（MT-2）。
///
/// SAFETY: `setBytes_length_atIndex` は指定ポインタから指定バイト数を即座に
/// 複製して保持しない。値は呼び出し元スライスの要素で、本呼び出し中は生存する。
/// バイト数（4）は対象 MSL の `constant uint&` 宣言と一致させる責務を
/// 呼び出し側が負う。
pub(crate) fn set_u32_args(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    values: &[u32],
    start_index: usize,
) {
    for (offset, v) in values.iter().enumerate() {
        unsafe {
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(v).cast(),
                std::mem::size_of::<u32>(),
                start_index + offset,
            );
        }
    }
}

/// `u32` 1 個を `index` へ複製する（[`set_u32_args`] への委譲。`unsafe` を
/// 増やさない）。
pub(crate) fn set_u32_arg(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    value: u32,
    index: usize,
) {
    set_u32_args(encoder, &[value], index);
}

/// offset 付き結線 1 本の要求（検査前）。`offset_elems`・`numel` はカーネルのポインタ型の要素単位
/// （`buffer_arg_model` の doc 参照）。
#[derive(Clone, Copy)]
pub(crate) struct BufferArg<'a> {
    pub(crate) buf: &'a MetalBuffer,
    pub(crate) offset_elems: usize,
    pub(crate) numel: usize,
    /// カーネルのポインタ型の要素バイト数（4 または 8）。
    pub(crate) elem_size: usize,
    /// カーネルがこのバッファへ書き込むなら `true`。
    pub(crate) writable: bool,
    /// `[[buffer(i)]]` の index。
    pub(crate) index: usize,
}

/// 検査を通った結線。フィールドは非公開で、[`check_buffer_args`] 以外では構築できない
/// （[`set_buffer_arg_at`] が検査済みの値しか受けないことを型で強制する。O7）。
pub(crate) struct CheckedBufferArg<'a> {
    buf: &'a MetalBuffer,
    byte_offset: usize,
    index: usize,
}

/// 結線の集合を検査する（最初の encode より前に呼ぶ。1 件でも違反があれば全体を `Err`）。
/// 基準は `MetalBuffer::len()` の論理長で、`MTLBuffer.length` は使わない（プール確保の capacity が
/// 論理長以上のため）。`constant` アドレス空間のバッファ（`constant uint*` 等）には使わない（O5。
/// 本ヘルパーの対象はすべて `device` 宣言のバッファ）。
pub(crate) fn check_buffer_args<'a>(
    args: &[BufferArg<'a>],
) -> Result<Vec<CheckedBufferArg<'a>>, BufferArgError> {
    let specs: Vec<BufferArgSpec> = args
        .iter()
        .map(|a| BufferArgSpec {
            // 同じ MTLBuffer なら同じ id（重なり検査 O6 の鍵）。
            buf_id: std::ptr::from_ref(a.buf.raw()).cast::<()>() as usize,
            buf_len_f32: a.buf.len(),
            elem_size: a.elem_size,
            offset_elems: a.offset_elems,
            numel: a.numel,
            writable: a.writable,
            index: a.index,
        })
        .collect();
    let checked = buffer_arg_model::check_buffer_args(&specs)?;
    Ok(args
        .iter()
        .zip(checked)
        .map(|(a, c)| CheckedBufferArg {
            buf: a.buf,
            byte_offset: c.byte_offset,
            index: c.index,
        })
        .collect())
}

/// 検査済みの結線 1 本を byte offset 付きで `setBuffer_offset_atIndex` へ渡す（MT-3）。
///
/// SAFETY: `setBuffer_offset_atIndex` は生存中の `MTLBuffer` への参照と offset を保持するのみで即座に
/// 読み書きしない。(1) `arg` は [`check_buffer_args`] だけが構築でき、`offset + numel` が論理長
/// （`MetalBuffer::len()`）に収まること（O2。byte 換算は `checked_mul`＝O1）・要素サイズ 4／8 の
/// 倍数であること（O3'）・書き込み範囲が他の範囲と重ならないこと（O6）を検査済みである。
/// (2) 生存は呼び出し元が保証する（`dispatch_sync` なら関数スコープ、`ctx.encode` なら `resources` による
/// retain。L1）。(3) `index` は対象 MSL の `[[buffer(i)]]` と一致させる責務を呼び出し側が負う。
pub(crate) fn set_buffer_arg_at(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    arg: &CheckedBufferArg<'_>,
) {
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(arg.buf.raw()), arg.byte_offset, arg.index);
    }
}
