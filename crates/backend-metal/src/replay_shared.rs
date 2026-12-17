//! 再生の融合カーネルが使う読み取り専用の小バッファ（dummy・params 表）の取得（macOS 限定。R1・R2）。
//!
//! - 削減あり（[`crate::replay_encode_runtime::lean`]）: スレッドごとの常駐 dummy 1 個と、params 表の
//!   内容をキーにした有界の表から返す。削減なし: 呼び出しごとに作る（従来経路）。
//! - 返すバッファはカーネルが `device const` でしか読まない結線にだけ使う。書き込み可能なスロットへ
//!   結線してはならない（共有されているため）。
//! - `MTLBuffer` は `Send`／`Sync` でないため、共有はスレッドローカルに閉じる（新しい `unsafe` を持たない）。
//!   生存は呼び出し元が `resources` に渡して `Batch::in_flight` が retain することで保つ。

use std::cell::RefCell;

use objc2::Message;
use objc2::rc::Retained;

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::context::{MetalContext, MtlDevice};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::replay_encode_runtime::{self as rt, BoundedContentTable, PARAMS_CACHE_CAP};

struct Shared {
    device: Retained<MtlDevice>,
    dummy: Retained<MtlBuffer>,
    params: BoundedContentTable<Retained<MtlBuffer>>,
}

thread_local! {
    static SHARED: RefCell<Option<Shared>> = const { RefCell::new(None) };
}

fn new_dummy(ctx: &MetalContext) -> Result<Retained<MtlBuffer>, MetalError> {
    rt::record_small_buffers(1);
    Ok(MetalBuffer::new_with_data(ctx, &[0.0f32])?.raw().retain())
}

fn new_params(ctx: &MetalContext, params: &[u32]) -> Result<Retained<MtlBuffer>, MetalError> {
    rt::record_small_buffers(1);
    Ok(MetalIndexBuffer::new_with_u32(ctx, params)?.raw().retain())
}

/// `ctx` の device に結びついた共有状態で `f` を呼ぶ（device が変わったら作り直す）。
fn with_shared<T>(
    ctx: &MetalContext,
    f: impl FnOnce(&MetalContext, &mut Shared) -> Result<T, MetalError>,
) -> Result<T, MetalError> {
    SHARED.with(|cell| {
        let mut slot = cell.borrow_mut();
        let same = slot
            .as_ref()
            .is_some_and(|s| std::ptr::eq(&*s.device, ctx.device()));
        if !same {
            *slot = Some(Shared {
                device: ctx.device().retain(),
                dummy: new_dummy(ctx)?,
                params: BoundedContentTable::new(PARAMS_CACHE_CAP),
            });
        }
        match slot.as_mut() {
            Some(s) => f(ctx, s),
            None => Err(MetalError::BatchStateUnavailable {
                detail: "replay_shared: state missing after construction".to_string(),
            }),
        }
    })
}

/// 未使用スロットへ結線する 1 要素の dummy（読み取り専用の結線に限る）。
pub(crate) fn readonly_dummy(ctx: &MetalContext) -> Result<Retained<MtlBuffer>, MetalError> {
    if !rt::lean() {
        return new_dummy(ctx);
    }
    with_shared(ctx, |_, s| Ok(s.dummy.clone()))
}

/// 内容が `params` の読み取り専用 `u32` バッファ。
pub(crate) fn params_table(
    ctx: &MetalContext,
    params: &[u32],
) -> Result<Retained<MtlBuffer>, MetalError> {
    if !rt::lean() {
        return new_params(ctx, params);
    }
    with_shared(ctx, |ctx, s| {
        s.params
            .get_or_make(params, || new_params(ctx, params))
            .map(|(b, _)| b)
    })
}

/// 書き込み可能なスロット（`device float*`）の未使用時に結線する 1 要素の dummy。共有しない。
///
/// 削減なしでは [`readonly_dummy`] が呼び出しごとの 1 個なので、従来どおりそれを使い回す。
pub(crate) fn writable_dummy(
    ctx: &MetalContext,
    readonly: &Retained<MtlBuffer>,
) -> Result<Retained<MtlBuffer>, MetalError> {
    if !rt::lean() {
        return Ok(readonly.clone());
    }
    new_dummy(ctx)
}
