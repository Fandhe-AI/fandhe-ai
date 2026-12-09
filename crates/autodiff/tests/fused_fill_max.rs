//! `BackendOps::run_relu_masked_fill_max`（イシュー #5010）を経由する `relu → masked_fill → amax` の検証。
//! 融合・非融合・Unsupported・先読みの各経路で出力・勾配・masked_fill 出力が bit 一致し、
//! 融合側は専用エントリ 1 回で per-op が呼ばれないことを固定する。

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Device, Tensor};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fused,
    FusesButUnsupported,
    FusesButShapeMismatch,
    NotFusing,
    Fail,
    BadShape,
}

#[derive(Default)]
struct Counts {
    entry: AtomicUsize,
    relu: AtomicUsize,
    masked_fill: AtomicUsize,
    max: AtomicUsize,
    /// 真のとき `gemm` が失敗する（checkpoint 解放済みノードの再計算失敗の再現用）。
    fail_gemm: AtomicBool,
}

struct MockOps {
    inner: common::NaiveOps,
    mode: Mode,
    counts: Arc<Counts>,
}

fn host_masked_fill(x: &Tensor<f32>, mask: &Tensor<f32>, v: f32) -> Tensor<f32> {
    let xc = x.contiguous();
    let mc = mask.contiguous();
    let data: Vec<f32> = xc
        .as_slice()
        .unwrap()
        .iter()
        .zip(mc.as_slice().unwrap())
        .map(|(a, m)| if *m != 0.0 { v } else { *a })
        .collect();
    Tensor::new(data, x.shape()).unwrap()
}

impl BackendOps for MockOps {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if self.counts.fail_gemm.load(Ordering::SeqCst) {
            return Err(BackendError::KernelLaunchFailed("mock gemm failure".into()));
        }
        self.inner.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.counts.relu.fetch_add(1, Ordering::SeqCst);
        self.inner.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.counts.max.fetch_add(1, Ordering::SeqCst);
        self.inner.max(a, dim)
    }
    fn masked_fill(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        self.counts.masked_fill.fetch_add(1, Ordering::SeqCst);
        Ok(host_masked_fill(x, mask, value))
    }
    fn fuses_relu_masked_fill_max(&self) -> bool {
        self.mode != Mode::NotFusing
    }
    fn run_relu_masked_fill_max(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
        dim: Option<usize>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        self.counts.entry.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            Mode::FusesButUnsupported | Mode::NotFusing => {
                Err(BackendError::Unsupported("mock".into()))
            }
            Mode::FusesButShapeMismatch => Err(BackendError::ShapeMismatch(
                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                    lhs: vec![1],
                    rhs: vec![2],
                },
            )),
            Mode::Fail => Err(BackendError::KernelLaunchFailed("mock failure".into())),
            Mode::BadShape => {
                let t = Tensor::new(vec![0.0; 1], &[1]).unwrap();
                Ok((t.clone(), t))
            }
            Mode::Fused => {
                let r = self.inner.relu(x)?;
                let y = host_masked_fill(&r, mask, value);
                let m = self.inner.max(&y, dim)?;
                Ok((y, m))
            }
        }
    }
}

struct Run {
    amax_out: Vec<f32>,
    fill_value: Vec<f32>,
    grad_x: Vec<f32>,
}

fn x_data() -> Vec<f32> {
    // [2,3,4]。負値・0・同値・全行負値を含む。
    vec![
        0.5, -1.0, 2.0, 0.0, -3.0, -0.5, 1.5, 1.5, 0.25, 4.0, -2.0, 0.0, //
        -1.0, -2.0, -3.0, -4.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0,
    ]
}

/// [2,1,4]。第 2 バッチは全位置が立つ（全部 fill になる lane）。
fn mask() -> Tensor<bool> {
    Tensor::new(
        vec![false, false, true, false, true, true, true, true],
        &[2, 1, 4],
    )
    .unwrap()
}

#[derive(Clone, Copy)]
enum Pre {
    None,
    /// masked_fill の前に relu を実体化する（真の eager 経路）。
    Relu,
    /// amax の前に masked_fill の出力を読む。
    Fill,
}

fn setup(mode: Mode) -> (Tape, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let tape = Tape::new_with_ops(Box::new(MockOps {
        inner: common::NaiveOps,
        mode,
        counts: counts.clone(),
    }));
    (tape, counts)
}

fn run_pre(mode: Mode, pre: Pre) -> Result<(Run, Arc<Counts>), String> {
    let (tape, counts) = setup(mode);
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let r = x.relu();
    if let Pre::Relu = pre {
        let _ = r.to_tensor();
    }
    let f = r.masked_fill(&mask(), -1.0e9).map_err(|e| e.to_string())?;
    if let Pre::Fill = pre {
        let _ = f.to_tensor();
    }
    let a = f.amax(Some(2)).map_err(|e| e.to_string())?;
    if mode == Mode::Fused && matches!(pre, Pre::None) {
        let seen = (
            counts.entry.load(Ordering::SeqCst),
            counts.relu.load(Ordering::SeqCst),
            counts.masked_fill.load(Ordering::SeqCst),
            counts.max.load(Ordering::SeqCst),
        );
        assert_eq!(seen, (1, 0, 0, 0), "融合が効いていない");
    }
    let loss = a.sum(None).map_err(|e| e.to_string())?;
    let grads = tape.backward(&loss).map_err(|e| e.to_string())?;
    let gx = grads
        .get(&x)
        .map_err(|e| e.to_string())?
        .ok_or("no grad")?
        .contiguous();
    let run = Run {
        amax_out: a.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        fill_value: f.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        grad_x: gx.as_slice().unwrap().to_vec(),
    };
    Ok((run, counts))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn assert_same(a: &Run, b: &Run) {
    assert_eq!(bits(&a.amax_out), bits(&b.amax_out));
    assert_eq!(bits(&a.fill_value), bits(&b.fill_value));
    assert_eq!(bits(&a.grad_x), bits(&b.grad_x));
}

#[test]
fn fused_matches_eager_baselines_bit_for_bit() {
    let (fused, _) = run_pre(Mode::Fused, Pre::None).unwrap();
    for (mode, pre) in [
        (Mode::NotFusing, Pre::None),
        (Mode::NotFusing, Pre::Relu),
        (Mode::FusesButUnsupported, Pre::None),
        (Mode::FusesButShapeMismatch, Pre::None),
        (Mode::FusesButUnsupported, Pre::Fill),
        (Mode::Fused, Pre::Relu),
        (Mode::Fused, Pre::Fill),
    ] {
        let (base, _) = run_pre(mode, pre).unwrap();
        assert_same(&fused, &base);
    }
}

#[test]
fn not_fusing_backend_never_defers() {
    let (tape, counts) = setup(Mode::NotFusing);
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let f = x.relu().masked_fill(&mask(), -1.0e9).unwrap();
    // 遅延していなければ masked_fill は push 時点で呼ばれる。
    assert_eq!(counts.masked_fill.load(Ordering::SeqCst), 1);
    let _ = f.amax(Some(2)).unwrap();
    assert_eq!(counts.entry.load(Ordering::SeqCst), 0);
}

#[test]
fn deferred_value_is_readable_without_amax() {
    let (tape, counts) = setup(Mode::Fused);
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let f = x.relu().masked_fill(&mask(), -1.0e9).unwrap();
    assert_eq!(counts.masked_fill.load(Ordering::SeqCst), 0);
    let loss = f.sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    assert!(grads.get(&x).unwrap().is_some());
    let (base_tape, _) = setup(Mode::NotFusing);
    let bx = base_tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let bf = bx.relu().masked_fill(&mask(), -1.0e9).unwrap();
    assert_eq!(
        bits(f.to_tensor().contiguous().as_slice().unwrap()),
        bits(bf.to_tensor().contiguous().as_slice().unwrap())
    );
}

/// 遅延ノードを lazy 消費側（relu・add）と軸 reduce（max）が読んでも eager 基準と一致する。
fn consumers_run(mode: Mode, pre_relu: bool) -> (Vec<u32>, Vec<u32>) {
    let (tape, _) = setup(mode);
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let r = x.relu();
    if pre_relu {
        let _ = r.to_tensor();
    }
    let f = r.masked_fill(&mask(), -1.0e9).unwrap();
    let e = f.relu().add(&f).unwrap();
    let m = f.max(Some(2)).unwrap();
    let s = e.sum(None).unwrap().add(&m.sum(None).unwrap()).unwrap();
    let g = tape.backward(&s).unwrap();
    let gx = g.get(&x).unwrap().unwrap().contiguous();
    (
        bits(e.to_tensor().contiguous().as_slice().unwrap()),
        bits(gx.as_slice().unwrap()),
    )
}

#[test]
fn deferred_value_feeds_lazy_and_reduce_consumers() {
    let base = consumers_run(Mode::NotFusing, true);
    assert_eq!(consumers_run(Mode::Fused, false), base);
    assert_eq!(consumers_run(Mode::NotFusing, false), base);
}

#[test]
fn dim_none_is_not_fused() {
    let (tape, counts) = setup(Mode::Fused);
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let f = x.relu().masked_fill(&mask(), -1.0e9).unwrap();
    let _ = f.amax(None).unwrap();
    assert_eq!(counts.entry.load(Ordering::SeqCst), 0);
}

#[test]
fn non_unsupported_error_propagates() {
    let err = run_pre(Mode::Fail, Pre::None).err().expect("must fail");
    assert!(err.contains("mock failure"), "{err}");
}

#[test]
fn shape_contract_violation_is_typed_error() {
    let err = run_pre(Mode::BadShape, Pre::None).err().expect("must fail");
    assert!(err.contains("shape contract violation"), "{err}");
}

// ---- checkpoint・poison・create_graph との組み合わせ（P2-1） ----

fn a_data() -> Vec<f32> {
    (0..18).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.5).collect()
}

fn b_data() -> Vec<f32> {
    (0..12).map(|i| ((i * 5 % 7) as f32 - 3.0) * 0.25).collect()
}

/// [6,4]。全位置が立つ行（行 5）を含む。
fn mask2d() -> Tensor<bool> {
    let v: Vec<bool> = (0..24).map(|i| i % 3 == 0 || i >= 20).collect();
    Tensor::new(v, &[6, 4]).unwrap()
}

/// `x = a.matmul(b)`（checkpoint 区間内の解放対象）→ `relu → masked_fill`。
/// `amax_inside` が偽なら amax は区間の外で呼ぶ（区間をまたぐ）。
fn checkpointed_run(mode: Mode, amax_inside: bool) -> Result<(Run, Arc<Counts>), String> {
    let (tape, counts) = setup(mode);
    let a = tape.var(&Tensor::new(a_data(), &[6, 3]).unwrap());
    let b = tape.var(&Tensor::new(b_data(), &[3, 4]).unwrap());
    let m = mask2d();
    let e = |e: fandhe_ai_autodiff::AutodiffError| e.to_string();
    let a_out = if amax_inside {
        tape.checkpoint(|| {
            let x = a.matmul(&b)?;
            x.relu().masked_fill(&m, -1.0e9)?.amax(Some(1))
        })
        .map_err(e)?
    } else {
        let f = tape
            .checkpoint(|| {
                let x = a.matmul(&b)?;
                x.relu().masked_fill(&m, -1.0e9)
            })
            .map_err(e)?;
        f.amax(Some(1)).map_err(e)?
    };
    let loss = a_out.sum(None).map_err(e)?;
    let grads = tape.backward(&loss).map_err(e)?;
    let ga = grads.get(&a).map_err(e)?.ok_or("no grad")?.contiguous();
    let gb = grads.get(&b).map_err(e)?.ok_or("no grad")?.contiguous();
    let mut g = ga.as_slice().unwrap().to_vec();
    g.extend_from_slice(gb.as_slice().unwrap());
    let run = Run {
        amax_out: a_out.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        fill_value: Vec::new(),
        grad_x: g,
    };
    Ok((run, counts))
}

#[test]
fn checkpointed_interior_input_matches_non_fusing_bit_for_bit() {
    for amax_inside in [true, false] {
        let (base, _) = checkpointed_run(Mode::NotFusing, amax_inside).unwrap();
        let (fused, counts) = checkpointed_run(Mode::Fused, amax_inside).unwrap();
        assert_same(&fused, &base);
        if amax_inside {
            assert_eq!(counts.entry.load(Ordering::SeqCst), 1, "融合が効いていない");
        }
    }
}

#[test]
fn recompute_failure_of_deferred_fill_upstream_is_err_on_amax() {
    let (tape, counts) = setup(Mode::Fused);
    let a = tape.var(&Tensor::new(a_data(), &[6, 3]).unwrap());
    let b = tape.var(&Tensor::new(b_data(), &[3, 4]).unwrap());
    let m = mask2d();
    let f = tape
        .checkpoint(|| {
            let x = a.matmul(&b)?;
            x.relu().masked_fill(&m, -1.0e9)
        })
        .unwrap();
    // 区間の外で amax する前に、解放済み x の再計算（gemm）を失敗させる。
    counts.fail_gemm.store(true, Ordering::SeqCst);
    assert!(f.amax(Some(1)).is_err(), "再計算失敗が Err にならない");
}

#[test]
fn poisoned_upstream_of_deferred_fill_is_err_on_amax_and_backward() {
    let (tape, counts) = setup(Mode::Fused);
    let a = tape.var(&Tensor::new(a_data(), &[6, 3]).unwrap());
    let b = tape.var(&Tensor::new(b_data(), &[3, 4]).unwrap());
    let m = mask2d();
    let f = tape
        .checkpoint(|| {
            let x = a.matmul(&b)?;
            x.relu().masked_fill(&m, -1.0e9)
        })
        .unwrap();
    // 層 2 の読み出しが再計算失敗を吸収して poison を立てる。
    counts.fail_gemm.store(true, Ordering::SeqCst);
    let _ = f.to_tensor();
    counts.fail_gemm.store(false, Ordering::SeqCst);
    let r = f
        .amax(Some(1))
        .and_then(|o| o.sum(None))
        .and_then(|l| tape.backward(&l).map(|_| ()));
    assert!(r.is_err(), "poison が検出されず成功してしまう");
}

fn create_graph_grad(mode: Mode) -> Vec<u32> {
    let (tape, _) = setup(mode);
    let child = Tape::new_with_ops(common::naive_ops());
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let f = x.relu().masked_fill(&mask(), -1.0e9).unwrap();
    let am = f.amax(Some(2)).unwrap();
    let loss = am.mul(&am).unwrap().sum(None).unwrap();
    let cg = tape.backward_create_graph(&loss, &child).unwrap();
    let g = cg.grad(&x).unwrap().expect("x は loss に到達する");
    // 1 階勾配の和をさらに微分し、2 階の経路も固定する。
    let s = g.sum(None).unwrap();
    let cx = cg.child_var(&x).unwrap().unwrap();
    let g2 = child.backward(&s).unwrap();
    let h = g2.get(&cx).unwrap().map(|t| t.contiguous());
    let mut out = bits(g.to_tensor().contiguous().as_slice().unwrap());
    if let Some(h) = h {
        out.extend(bits(h.as_slice().unwrap()));
    }
    out
}

#[test]
fn create_graph_gradient_matches_non_fusing_bit_for_bit() {
    let base = create_graph_grad(Mode::NotFusing);
    assert_eq!(create_graph_grad(Mode::Fused), base);
}

/// view 入力の検証用。`build` が返す値の空いた view に `relu → masked_fill → amax` を掛ける。
/// 戻り値は (出力, masked_fill 出力, 各リーフの勾配, 呼び出し回数)。
type Built<'a> = (
    fandhe_ai_autodiff::Var<'a>,
    Vec<fandhe_ai_autodiff::Var<'a>>,
);
type ViewRun = (Vec<u32>, Vec<u32>, Vec<Vec<u32>>, [usize; 4]);

fn run_view<F>(mode: Mode, mask: &Tensor<bool>, build: F) -> ViewRun
where
    F: for<'a> Fn(
        &'a Tape,
    ) -> (
        fandhe_ai_autodiff::Var<'a>,
        Vec<fandhe_ai_autodiff::Var<'a>>,
    ),
{
    let (tape, counts) = setup(mode);
    let (v, leaves) = build(&tape);
    let f = v.relu().masked_fill(mask, -1.0e9).unwrap();
    let a = f.amax(Some(2)).unwrap();
    let seen = [
        counts.entry.load(Ordering::SeqCst),
        counts.relu.load(Ordering::SeqCst),
        counts.masked_fill.load(Ordering::SeqCst),
        counts.max.load(Ordering::SeqCst),
    ];
    let loss = a.sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let gs = leaves
        .iter()
        .map(|l| {
            bits(
                grads
                    .get(l)
                    .unwrap()
                    .unwrap()
                    .contiguous()
                    .as_slice()
                    .unwrap(),
            )
        })
        .collect();
    (
        bits(a.to_tensor().contiguous().as_slice().unwrap()),
        bits(f.to_tensor().contiguous().as_slice().unwrap()),
        gs,
        seen,
    )
}

fn assert_view_same(a: &ViewRun, b: &ViewRun) {
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
    assert_eq!(a.2, b.2);
}

#[test]
fn reshape_view_input_is_fused_and_bit_exact() {
    fn build<'a>(t: &'a Tape) -> Built<'a> {
        let x = t.var(&Tensor::new(x_data(), &[2, 12]).unwrap());
        (x.reshape(&[2, 3, 4]).unwrap(), vec![x])
    }
    let fused = run_view(Mode::Fused, &mask(), build);
    assert_eq!(fused.3, [1, 0, 0, 0], "view 入力で融合が効いていない");
    let base = run_view(Mode::NotFusing, &mask(), build);
    assert_view_same(&fused, &base);
}

#[test]
fn conv1d_output_input_is_fused_and_bit_exact() {
    fn build<'a>(t: &'a Tape) -> Built<'a> {
        let xd: Vec<f32> = (0..2 * 2 * 6)
            .map(|i| ((i * 7 % 11) as f32) - 5.0)
            .collect();
        let wd: Vec<f32> = (0..3 * 2 * 3)
            .map(|i| ((i * 5 % 7) as f32) * 0.25 - 0.75)
            .collect();
        let x = t.var(&Tensor::new(xd, &[2, 2, 6]).unwrap());
        let w = t.var(&Tensor::new(wd, &[3, 2, 3]).unwrap());
        let b = t.var(&Tensor::new(vec![0.1, -0.2, 0.3], &[3]).unwrap());
        let y = x.conv1d(&w, Some(&b), 1, 1, 1, 1).unwrap();
        (y, vec![x, w, b])
    }
    let m = {
        Tensor::new(
            vec![
                false, false, true, false, false, true, false, true, true, true, false, false,
            ],
            &[2, 1, 6],
        )
        .unwrap()
    };
    let fused = run_view(Mode::Fused, &m, build);
    assert_eq!(fused.3, [1, 0, 0, 0], "conv1d 出力で融合が効いていない");
    let base = run_view(Mode::NotFusing, &m, build);
    assert_view_same(&fused, &base);
}

#[test]
fn non_contiguous_view_input_is_not_fused() {
    fn build<'a>(t: &'a Tape) -> Built<'a> {
        let x = t.var(&Tensor::new(x_data(), &[2, 4, 3]).unwrap());
        (x.transpose(1, 2).unwrap(), vec![x])
    }
    let fused = run_view(Mode::Fused, &mask(), build);
    assert_eq!(fused.3[0], 0);
    assert_eq!(fused.3[2], 1, "non-contiguous は eager のはず");
    let base = run_view(Mode::NotFusing, &mask(), build);
    assert_view_same(&fused, &base);
}

#[test]
fn view_input_with_non_fusing_backend_is_untouched() {
    let (tape, counts) = setup(Mode::NotFusing);
    let x = tape.var(&Tensor::new(x_data(), &[2, 12]).unwrap());
    let f = x
        .reshape(&[2, 3, 4])
        .unwrap()
        .relu()
        .masked_fill(&mask(), -1.0e9)
        .unwrap();
    assert_eq!(counts.masked_fill.load(Ordering::SeqCst), 1);
    let _ = f.amax(Some(2)).unwrap();
    assert_eq!(counts.entry.load(Ordering::SeqCst), 0);
}
