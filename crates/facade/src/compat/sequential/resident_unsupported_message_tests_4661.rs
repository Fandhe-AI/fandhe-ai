//! イシュー #4661: 常駐経路の入口が「拒否リストの層を含む」ときの拒否メッセージの検査。
//! 判定（どの構成を拒否するか）と型（`Unsupported`）は変えず、文面だけを issue 番号の列挙から
//! 利用者向けガイドへの案内へ改めた（`fit_on` の #4639 と同方式）。CPU だけで動く。

use super::fit_on_report::{SUPPORT_TABLE_PATH, SUPPORT_TABLE_URL};
use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;

fn conv_model() -> Sequential {
    Sequential::new()
        .add_conv2d(2, 4, [3, 3], [1, 1], [1, 1], [1, 1], 1, 7)
        .unwrap()
        .add_relu()
}

fn linear_model() -> Sequential {
    Sequential::new().add_linear(4, 4, 1).unwrap().add_relu()
}

fn assert_guide_message(m: &str, prefix: &str) {
    assert!(m.starts_with(&format!("{prefix}: ")), "{m}");
    // issue 番号（`#` + 数字）の列挙がない。
    let b = m.as_bytes();
    assert!(
        !(0..b.len().saturating_sub(1)).any(|i| b[i] == b'#' && b[i + 1].is_ascii_digit()),
        "{m}"
    );
    assert!(!m.contains("層を 含む") && !m.contains("層を  "), "{m}");
    for needle in [
        SUPPORT_TABLE_PATH,
        RESIDENT_INFERENCE_SECTION,
        RESIDENT_NO_GPU_PATH_SUBSECTION,
        SUPPORT_TABLE_URL,
        "predict",
        "CPU",
    ] {
        assert!(m.contains(needle), "{needle} がない: {m}");
    }
}

fn backend_msg(e: BackendError) -> String {
    match e {
        BackendError::Unsupported(m) => m,
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

fn autodiff_msg(e: AutodiffError) -> String {
    match e {
        AutodiffError::Backend(b) => backend_msg(b),
        other => panic!("Backend(Unsupported) を期待: {other:?}"),
    }
}

#[test]
fn every_resident_entry_points_to_the_guide() {
    let tape = crate::tape();
    let conv = conv_model();
    let lin = linear_model();
    let mut store = lin.init_device_param_store(&tape).unwrap();
    let x = Tensor::new(vec![0.5_f32; 4], &[1, 4]).unwrap();
    let xr = tape.upload_resident(&store, &x).unwrap();
    let yr = tape.upload_resident(&store, &x).unwrap();

    let m = backend_msg(conv.init_device_param_store(&tape).unwrap_err());
    assert_guide_message(&m, "Sequential::init_device_param_store");
    let m = backend_msg(
        conv.init_device_param_store_with_param_groups(&tape, &[])
            .unwrap_err(),
    );
    assert_guide_message(&m, "Sequential::init_device_param_store_with_param_groups");

    let xv = tape.var_no_grad(&x);
    let m = autodiff_msg(conv.forward_resident(&tape, &xv, &mut store).unwrap_err());
    assert_guide_message(&m, "Sequential::forward_resident");
    let m = autodiff_msg(conv.predict_resident(&store, &x).unwrap_err());
    assert_guide_message(&m, "Sequential::predict_resident");
    let m = autodiff_msg(conv.predict_resident_input(&store, &xr).unwrap_err());
    assert_guide_message(&m, "Sequential::predict_resident_input");
    let cfg = SgdConfig {
        lr: 0.1,
        momentum: 0.0,
        dampening: 0.0,
        weight_decay: 0.0,
        nesterov: false,
    };
    let m = autodiff_msg(
        conv.train_step_resident(&mut store, &xr, &yr, &cfg)
            .unwrap_err(),
    );
    assert_guide_message(&m, "Sequential::train_step_resident");
}

/// 判定が変わっていない: 代表的な拒否構成は引き続き拒否し、Linear＋ReLU は通る。
#[test]
fn rejection_set_is_unchanged() {
    let tape = crate::tape();
    let rejected = [
        Sequential::new().add_layer_norm(4, 1e-5).unwrap(),
        Sequential::new().add_embedding(8, 4, None, 1).unwrap(),
        Sequential::new().add_prelu(1, 0.25).unwrap(),
        conv_model(),
    ];
    for (i, m) in rejected.iter().enumerate() {
        assert!(
            matches!(
                m.init_device_param_store(&tape),
                Err(BackendError::Unsupported(_))
            ),
            "モデル {i} は拒否のはず"
        );
    }
    assert!(linear_model().init_device_param_store(&tape).is_ok());
}

/// 案内先の節と小見出しがガイドに実在する（改題したときに案内が宙に浮かない）。
#[test]
fn guide_headings_exist() {
    let guide = include_str!("../../../../../site/guides/gpu-training.md");
    assert!(guide.contains(&format!("\n## {RESIDENT_INFERENCE_SECTION}\n")));
    assert!(guide.contains(&format!("\n### {RESIDENT_NO_GPU_PATH_SUBSECTION}\n")));
}
