//! イシュー #4517: `shaders/embedding_resident.metal` と、その起動側（`ops.rs`・`embedding_resident.rs`）に、
//! REQ-8 境界検査・複製ヘルパのドリフト防止・新規 `unsafe` なしの**字句上の形**が残っていることを検査する
//! Linux CI 向けの証跡テスト（`cross_entropy_source_evidence.rs` と同じ位置づけ）。
//!
//! # 保証の範囲（字句レベルの証跡。意味の保証ではない）
//! `include_str!` した本文への文字列検査だけで、MSL をコンパイルも実行もしない。数値（Tape との bit 一致）と
//! 失敗通知（status・NaN 埋め）の挙動の正は、Metal 実機の `#[ignore]` テスト
//! （`embedding_device_real_device.rs`・facade の `train_step_chain_embedding_tests_4388::metal`）で、本ファイルが
//! 通っても動作は保証されない。意味が等価な書き換えやヘルパ関数への移動は検出しない。

const MSL: &str = include_str!("../src/shaders/embedding_resident.metal");
const GATHER_SCATTER: &str = include_str!("../src/shaders/gather_scatter.metal");
const CROSS_ENTROPY: &str = include_str!("../src/shaders/cross_entropy.metal");
const OPS: &str = include_str!("../src/ops.rs");
const EMB_RS: &str = include_str!("../src/embedding_resident.rs");
const MODEL_RS: &str = include_str!("../src/embedding_device_model.rs");

/// `//` 行コメントを除いたソース。
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn kernel_body(name: &str) -> String {
    let code = strip_comments(MSL);
    let head = format!("kernel void {name}(");
    let start = code
        .find(&head)
        .unwrap_or_else(|| panic!("カーネル {name} が見つかりません"));
    let rest = &code[start + head.len()..];
    let end = rest.find("kernel void").unwrap_or(rest.len());
    rest[..end].to_string()
}

/// `fn name` から次の `\n    fn ` までの本文（impl 内メソッド用）。
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let head = format!("fn {name}(");
    let start = src
        .find(&head)
        .unwrap_or_else(|| panic!("fn {name} が見つかりません"));
    let rest = &src[start + head.len()..];
    let end = rest.find("\n    fn ").unwrap_or(rest.len());
    &rest[..end]
}

/// 複製ヘルパが元ファイルと接頭辞違いだけで一致すること（コメントを除いて比較）。
#[test]
fn soft_f64_helpers_are_verbatim_copies_of_gather_scatter() {
    let slice = |code: &str, from: &str, to: &str| {
        let a = code.find(from).unwrap_or_else(|| panic!("{from} なし"));
        let b = code[a..].find(to).unwrap_or_else(|| panic!("{to} なし")) + a + to.len();
        code[a..b].to_string()
    };
    let end = "return sign | (exp_field << 23) | (uint)q;\n}";
    let gs = slice(&strip_comments(GATHER_SCATTER), "#define GS_F64_SIGN", end)
        .replace("GS_F64", "EMB_F64")
        .replace("GS_F32", "EMB_F32")
        .replace("gs_f64", "emb_f64");
    let emb = slice(&strip_comments(MSL), "#define EMB_F64_SIGN", end);
    assert_eq!(gs, emb, "emb_f64_* が gs_f64_* の逐語複製でなくなった");
}

#[test]
fn decode_helper_is_verbatim_copy_of_ce_decode_target() {
    let take = |code: String, name: &str| {
        let a = code.find(&format!("inline bool {name}(")).unwrap();
        let b = code[a..].find("\n}\n").unwrap() + a + 3;
        code[a..b].replace(name, "NAME")
    };
    assert_eq!(
        take(strip_comments(CROSS_ENTROPY), "ce_decode_target"),
        take(strip_comments(MSL), "emb_decode_id")
    );
}

#[test]
fn kernels_keep_bounds_checks_and_forbidden_constructs_are_absent() {
    let code = strip_comments(MSL);
    for banned in [
        "threadgroup_barrier",
        "simdgroup",
        "threadgroup ",
        "#pragma",
        "fast::",
        "atomic_fetch",
        "atomic_exchange",
    ] {
        assert!(!code.contains(banned), "禁止構文 {banned} が含まれる");
    }
    // atomic は status への relaxed store だけ。
    let stores = code.matches("atomic_store_explicit(").count();
    assert_eq!(
        code.matches("atomic_store_explicit(status, 1u, memory_order_relaxed)")
            .count(),
        stores,
        "status 以外への atomic store がある"
    );
    // 早期 return は `gid >= numel|total` の形だけ（カーネル冒頭）。
    let fwd = kernel_body("embedding_fwd_f32");
    let bwd = kernel_body("embedding_bwd_f32");
    // status の store はカーネルごとに個数を固定する（どれか 1 つを消すと落ちる）。
    // forward: out 終端・ids 終端・不正 id・weight 終端の 4 か所。
    // backward: grad 終端と、ids・g の終端と不正 id をまとめた `bad` の 2 か所。
    let store = "atomic_store_explicit(status, 1u, memory_order_relaxed)";
    assert_eq!(
        fwd.matches(store).count(),
        4,
        "forward の status store の個数が変わった"
    );
    assert_eq!(
        bwd.matches(store).count(),
        2,
        "backward の status store の個数が変わった"
    );
    assert_eq!(stores, 6, "カーネル外に atomic store がある");
    assert!(fwd.contains("if ((ulong)gid >= numel) {\n        return;\n    }"));
    assert!(bwd.contains("if ((ulong)gid >= total) {\n        return;\n    }"));
    // forward: 復号失敗時は weight を索引せず NaN と status。添字は ulong。
    assert!(fwd.contains("if (!emb_decode_id("));
    assert!(fwd.contains("(ulong)id * (ulong)d"));
    assert!(fwd.contains("out[gid] = as_type<float>(0x7FC00000u);"));
    // view 終端検査（REQ-8。`ew_relu_mask_select_f32` の `*_end` と同型）: 引数順と、すべての添字の前の
    // `ulong` 比較が残っていること。
    for (body, ends) in [
        (&fwd, [("ids_end", 9), ("w_end", 10), ("out_end", 11)]),
        (&bwd, [("ids_end", 13), ("g_end", 14), ("grad_end", 15)]),
    ] {
        for (name, slot) in ends {
            assert!(
                MSL.contains(&format!("constant uint& {name} [[buffer({slot})]]")),
                "{name} の引数が buffer({slot}) でない"
            );
            assert!(
                body.contains(&format!(">= (ulong){name}")),
                "{name} 検査なし"
            );
        }
    }
    assert!(fwd.contains("if (ids_idx >= (ulong)ids_end) {"));
    assert!(fwd.contains("if (w_idx >= (ulong)w_end) {"));
    assert!(fwd.contains("if ((ulong)gid >= (ulong)out_end) {"));
    assert!(bwd.contains("if (ids_idx >= (ulong)ids_end) {"));
    assert!(bwd.contains("if (g_idx >= (ulong)g_end) {"));
    assert!(bwd.contains("if (dst >= (ulong)grad_end) {"));
    // 読み出しは検査より後（検査の位置が添字の使用より前）。
    assert!(fwd.find("ids_idx >= (ulong)ids_end").unwrap() < fwd.find("ids[ids_idx]").unwrap());
    assert!(fwd.find("w_idx >= (ulong)w_end").unwrap() < fwd.find("weight[w_idx]").unwrap());
    assert!(bwd.find("ids_idx >= (ulong)ids_end").unwrap() < bwd.find("ids[ids_idx]").unwrap());
    assert!(bwd.find("g_idx >= (ulong)g_end").unwrap() < bwd.find("g[g_idx]").unwrap());
    // ホストは各バッファの実長を同じ順で渡す。
    let host_fwd = fn_body(EMB_RS, "encode_forward_tracked");
    assert!(host_fwd.contains("end_u32(ids.len()),\n                        end_u32(weight.len()),\n                        end_u32(out.len()),"));
    let host_bwd = fn_body(EMB_RS, "encode_backward_tracked");
    assert!(host_bwd.contains("end_u32(ids.len()),\n                        end_u32(g.len()),\n                        end_u32(grad.len()),"));
    // backward: 全 id を走査（break しない）・昇順の soft-f64 加算・最後に 1 回 narrow・bit コピーへ近道しない。
    assert!(bwd.contains("for (uint i = 0u; i < m; ++i)"));
    assert!(!bwd.contains("break;"));
    assert!(bwd.contains("acc = emb_f64_add(acc, emb_f64_widen("));
    assert_eq!(bwd.matches("emb_f64_narrow(").count(), 1);
    assert!(bwd.contains("ulong acc = emb_f64_widen(0u);"));
    assert!(bwd.contains("grad[dst] = as_type<float>(0u);"));
}

#[test]
fn host_validates_before_allocation_and_context() {
    let fwd = fn_body(OPS, "embedding_forward_device_impl");
    let plan = fwd.find("plan_embedding_forward(").unwrap();
    for later in [
        "cached_context()",
        "alloc_zeroed(",
        "encode_forward_tracked(",
    ] {
        assert!(plan < fwd.find(later).unwrap(), "{later} が plan より前");
    }
    let bwd = fn_body(OPS, "embedding_backward_device_impl");
    let plan = bwd.find("plan_embedding_backward(").unwrap();
    let alias = bwd.find("check_grads_not_aliased(").unwrap();
    assert!(plan < alias);
    for later in [
        "cached_context()",
        "alloc_zeroed_pooled(",
        "encode_backward_tracked(",
    ] {
        assert!(alias < bwd.find(later).unwrap(), "{later} が別名検査より前");
    }
}

#[test]
fn no_new_unsafe_and_compile_goes_through_compile_options() {
    for (name, src) in [("embedding_resident.rs", EMB_RS), ("model", MODEL_RS)] {
        assert!(!strip_comments(src).contains("unsafe"), "{name} に unsafe");
    }
    assert!(!strip_comments(MSL).contains("unsafe"));
    assert!(EMB_RS.contains("pipeline::compile_options()"));
    assert!(
        EMB_RS.contains("encode_with_status("),
        "status 付きの encode を使うこと"
    );
    assert!(!fn_body(OPS, "embedding_forward_device_impl").contains("synchronize"));
    assert!(!fn_body(OPS, "embedding_backward_device_impl").contains("synchronize"));
}
