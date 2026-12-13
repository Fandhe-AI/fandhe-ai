//! im2col／col2im の 32bit 添字入口（`_i32`）が 64bit 入口と bit 一致し、CPU 参照と bit 一致する
//! ことを確かめる実機テスト（`#[ignore]`）。col2im は soft-f64 蓄積のため bit 一致が必須。
//! 64bit へ戻る選択は `im2col_model` の Linux 単体テストが担う。
//! 経路: 入口の明示指定（I32／I64）・自動選択・常駐 encode（`encode_*_resident_tracked`）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib im2col_index32_real_device_tests_5041 -- --ignored --nocapture`

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{
    BackendOps, Conv2dParams, DispatchFailureCell, Tensor, im2col_out_shape,
};

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_im2col};
use crate::im2col_model::{
    Im2colIndexWidth, Im2colKind, derive_im2col_dims, select_im2col_index_width,
};

struct Case {
    label: &'static str,
    in_shape: [usize; 4],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
}

/// C3 形（conv1d を `[B, Cin, 1, T]`・kernel `[1, k]` で表す。padding は k/2）。
const fn c3(label: &'static str, b: usize, k: usize) -> Case {
    Case {
        label,
        in_shape: [b, 64, 1, 135],
        kernel: [1, k],
        stride: [1, 1],
        padding: [0, k / 2],
        dilation: [1, 1],
        groups: 1,
    }
}

const CASES: &[Case] = &[
    c3("c3 B=64 k=3", 64, 3),
    c3("c3 B=64 k=5", 64, 5),
    c3("c3 B=64 k=7", 64, 7),
    c3("c3 B=53 k=3", 53, 3),
    c3("c3 B=53 k=5", 53, 5),
    c3("c3 B=53 k=7", 53, 7),
    Case {
        label: "basic no pad",
        in_shape: [1, 2, 5, 5],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "conv2d overlap pad",
        in_shape: [2, 3, 16, 16],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "stride 2 dilation 2",
        in_shape: [2, 4, 17, 15],
        kernel: [3, 3],
        stride: [2, 2],
        padding: [2, 2],
        dilation: [2, 2],
        groups: 1,
    },
    Case {
        label: "groups 2 batch 3",
        in_shape: [3, 4, 9, 9],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 2,
    },
    Case {
        label: "depthwise",
        in_shape: [2, 6, 8, 8],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 6,
    },
    Case {
        label: "padding only window",
        in_shape: [1, 1, 3, 3],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [5, 5],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "coordinate underflow (large padding, kernel=1)",
        in_shape: [1, 1, 3, 3],
        kernel: [1, 1],
        stride: [1, 1],
        padding: [4, 4],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "stride > kernel extent (gaps)",
        in_shape: [1, 1, 7, 7],
        kernel: [2, 2],
        stride: [3, 3],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "asymmetric H/W combined",
        in_shape: [1, 4, 5, 7],
        kernel: [3, 2],
        stride: [2, 1],
        padding: [3, 1],
        dilation: [2, 3],
        groups: 2,
    },
    Case {
        label: "1d basic no pad",
        in_shape: [1, 2, 1, 9],
        kernel: [1, 3],
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "1d overlapping windows (pad)",
        in_shape: [1, 1, 1, 6],
        kernel: [1, 3],
        stride: [1, 1],
        padding: [0, 1],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "1d dilation",
        in_shape: [1, 1, 1, 9],
        kernel: [1, 3],
        stride: [1, 1],
        padding: [0, 2],
        dilation: [1, 2],
        groups: 1,
    },
    Case {
        label: "1d groups depthwise",
        in_shape: [1, 4, 1, 6],
        kernel: [1, 3],
        stride: [1, 1],
        padding: [0, 1],
        dilation: [1, 1],
        groups: 4,
    },
    Case {
        label: "1d groups (2 groups, batch>1)",
        in_shape: [2, 6, 1, 5],
        kernel: [1, 3],
        stride: [1, 2],
        padding: [0, 1],
        dilation: [1, 1],
        groups: 2,
    },
    Case {
        label: "1d stride > kernel extent",
        in_shape: [1, 1, 1, 7],
        kernel: [1, 2],
        stride: [1, 3],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "tg boundary 256 exact",
        in_shape: [1, 1, 1, 256],
        kernel: [1, 1],
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    // 256 スレッド境界の前後（255・257 は端数ブロックが出る。ちょうど 256 は上で足した）。
    Case {
        label: "tg boundary 255",
        in_shape: [1, 1, 15, 17],
        kernel: [1, 1],
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
    Case {
        label: "tg boundary 257",
        in_shape: [1, 1, 1, 257],
        kernel: [1, 1],
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    },
];

fn bits_eq(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: 要素数");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let same = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        assert!(same, "{label}: 要素 {i} が bit 不一致（{x:?} vs {y:?}）");
    }
}

fn params(c: &Case) -> Conv2dParams {
    Conv2dParams::new(c.kernel, c.stride, c.padding, c.dilation, c.groups).expect("params")
}

#[test]
#[ignore = "Metal 実機のみ"]
fn index32_matches_index64_and_cpu() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = cached_context().expect("ctx");
    let im2col = cached_im2col(&ctx).expect("im2col");
    let cpu = CpuBackendOps::new();
    let mut ran = 0usize;
    for c in CASES {
        let p = params(c);
        let out_shape = im2col_out_shape(&c.in_shape, &p).expect("out shape");
        let in_numel: usize = c.in_shape.iter().product();
        let col_numel: usize = out_shape.iter().product();
        let dims = derive_im2col_dims(&c.in_shape, &out_shape, &p, col_numel).expect("dims");
        let dims_back = derive_im2col_dims(&c.in_shape, &out_shape, &p, in_numel).expect("dims");
        assert_eq!(
            select_im2col_index_width(&dims, Im2colKind::Im2col, in_numel, col_numel, false),
            Im2colIndexWidth::I32,
            "{}: im2col は 32bit に収まる",
            c.label
        );
        assert_eq!(
            select_im2col_index_width(&dims_back, Im2colKind::Col2im, in_numel, col_numel, false),
            Im2colIndexWidth::I32,
            "{}: col2im は 32bit に収まる",
            c.label
        );

        let mut rng = Xorshift64Star::new(5041);
        let x = Tensor::new(rng.fill_vec(in_numel), &c.in_shape).expect("x");
        let d_col = Tensor::new(rng.fill_vec(col_numel), &out_shape).expect("d_col");
        let (xs, ds) = (x.as_slice().expect("x"), d_col.as_slice().expect("d"));

        let run_i = |w| {
            im2col
                .run_im2col_f32_with_width(&ctx, xs, &c.in_shape, &out_shape, &p, w)
                .expect("im2col")
        };
        let (a32, a64, auto) = (
            run_i(Some(Im2colIndexWidth::I32)),
            run_i(Some(Im2colIndexWidth::I64)),
            run_i(None),
        );
        bits_eq(&format!("im2col {} i32/i64", c.label), &a32, &a64);
        bits_eq(&format!("im2col {} auto/i64", c.label), &auto, &a64);
        let cpu_col = cpu.im2col(&x, &p).expect("cpu im2col");
        bits_eq(
            &format!("im2col {} cpu", c.label),
            &a32,
            cpu_col.as_slice().expect("cpu"),
        );

        let run_c = |w| {
            im2col
                .run_col2im_f32_with_width(&ctx, ds, &out_shape, &c.in_shape, &p, w)
                .expect("col2im")
        };
        let (b32, b64, bauto) = (
            run_c(Some(Im2colIndexWidth::I32)),
            run_c(Some(Im2colIndexWidth::I64)),
            run_c(None),
        );
        bits_eq(&format!("col2im {} i32/i64", c.label), &b32, &b64);
        bits_eq(&format!("col2im {} auto/i64", c.label), &bauto, &b64);
        let cpu_dx = cpu.col2im(&d_col, &c.in_shape, &p).expect("cpu col2im");
        bits_eq(
            &format!("col2im {} cpu", c.label),
            &b32,
            cpu_dx.as_slice().expect("cpu"),
        );
        ran += 1;
    }
    println!(
        "index32_matches_index64_and_cpu: {ran}/{} ケース実行（{}）",
        CASES.len(),
        case_summary()
    );
    assert_eq!(ran, CASES.len());
}

/// 常駐 encode 経路（`encode_*_resident_tracked`）が自動選択（32bit）で 64bit 入口と bit 一致する。
#[test]
#[ignore = "Metal 実機のみ"]
fn resident_encode_paths_use_index32_and_match_index64() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = cached_context().expect("ctx");
    let im2col = cached_im2col(&ctx).expect("im2col");
    let mut ran = 0usize;
    for c in CASES {
        let p = params(c);
        let out_shape = im2col_out_shape(&c.in_shape, &p).expect("out shape");
        let in_numel: usize = c.in_shape.iter().product();
        let col_numel: usize = out_shape.iter().product();
        // `dims.numel` は起動グリッド長。im2col は col 要素数、col2im は入力要素数を渡す
        // （本番 `conv_backward_model.rs` の col2im 側と同じ）。
        let dims = derive_im2col_dims(&c.in_shape, &out_shape, &p, col_numel).expect("dims");
        let dims_back = derive_im2col_dims(&c.in_shape, &out_shape, &p, in_numel).expect("dims");
        let mut rng = Xorshift64Star::new(5042);
        let x = rng.fill_vec(in_numel);
        let d_col = rng.fill_vec(col_numel);
        let token = DispatchFailureCell::new();

        let x_buf = MetalBuffer::new_with_data(&ctx, &x).expect("x");
        let col_buf = MetalBuffer::alloc_uninit_pooled(&ctx, col_numel).expect("col");
        im2col
            .encode_im2col_resident_tracked(&ctx, &x_buf, &col_buf, &dims, &token)
            .expect("encode im2col");
        ctx.synchronize().expect("sync");
        let want = im2col
            .run_im2col_f32_with_width(
                &ctx,
                &x,
                &c.in_shape,
                &out_shape,
                &p,
                Some(Im2colIndexWidth::I64),
            )
            .expect("im2col 64");
        bits_eq(
            &format!("resident im2col {}", c.label),
            &col_buf.read_to_vec(),
            &want,
        );

        let d_buf = MetalBuffer::new_with_data(&ctx, &d_col).expect("d_col");
        let dx_buf = MetalBuffer::alloc_uninit_pooled(&ctx, in_numel).expect("dx");
        im2col
            .encode_col2im_resident_tracked(&ctx, &d_buf, &dx_buf, &dims_back, &token)
            .expect("encode col2im");
        ctx.synchronize().expect("sync");
        let want = im2col
            .run_col2im_f32_with_width(
                &ctx,
                &d_col,
                &out_shape,
                &c.in_shape,
                &p,
                Some(Im2colIndexWidth::I64),
            )
            .expect("col2im 64");
        bits_eq(
            &format!("resident col2im {}", c.label),
            &dx_buf.read_to_vec(),
            &want,
        );
        ran += 1;
    }
    println!(
        "resident_encode_paths_use_index32_and_match_index64: {ran}/{} ケース実行（{}）",
        CASES.len(),
        case_summary()
    );
    assert_eq!(ran, CASES.len());
}

/// 回したケースの形の短い要約（先頭 3 件のラベルと入力形）。
fn case_summary() -> String {
    CASES
        .iter()
        .take(3)
        .map(|c| format!("{} {:?}", c.label, c.in_shape))
        .collect::<Vec<_>>()
        .join(", ")
        + ", ..."
}
