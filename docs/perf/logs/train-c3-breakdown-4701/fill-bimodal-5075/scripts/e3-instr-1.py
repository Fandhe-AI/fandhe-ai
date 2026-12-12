# 使い捨ての診断: relu・masked_fill・max の時間と番地を stderr に出す（コミットしない）
import sys
def sub(p,a,b):
    s=open(p).read(); assert s.count(a)==1,(p,a,s.count(a)); open(p,'w').write(s.replace(a,b))
r=sys.argv[1]+'/crates/backend-cpu/src/'
e=r+'elementwise.rs'
sub(e,"pub fn relu(a: &Tensor<f32>) -> Result<Tensor<f32>, ShapeError> {","""pub fn relu(a: &Tensor<f32>) -> Result<Tensor<f32>, ShapeError> {
    let t = std::time::Instant::now();
    let o = relu_d(a);
    let n = t.elapsed().as_nanos();
    if let (Some(x), Ok(Some(y))) = (a.as_slice(), o.as_ref().map(|o| o.as_slice())) {
        eprintln!("D relu {n} {} {} 0 {}", x.as_ptr() as usize, y.as_ptr() as usize, x.len());
    } else { eprintln!("D relu_nc {n} 0 0 0 0"); }
    o
}
fn relu_d(a: &Tensor<f32>) -> Result<Tensor<f32>, ShapeError> {""")
sub(e,"""pub fn masked_fill(
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    value: f32,
) -> Result<Tensor<f32>, ShapeError> {""","""pub fn masked_fill(
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    value: f32,
) -> Result<Tensor<f32>, ShapeError> {
    let t = std::time::Instant::now();
    let o = masked_fill_d(x, mask, value);
    let n = t.elapsed().as_nanos();
    if let (Some(a), Some(m), Ok(Some(y))) = (x.as_slice(), mask.as_slice(), o.as_ref().map(|o| o.as_slice())) {
        eprintln!("D fill {n} {} {} {} {}", a.as_ptr() as usize, y.as_ptr() as usize, m.as_ptr() as usize, a.len());
    } else { eprintln!("D fill_nc {n} 0 0 0 0"); }
    o
}
fn masked_fill_d(
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    value: f32,
) -> Result<Tensor<f32>, ShapeError> {""")
sub(r+'reduction.rs',"pub fn max(a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, ReduceError> {","""pub fn max(a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, ReduceError> {
    let t = std::time::Instant::now();
    let o = max_d(a, dim);
    let n = t.elapsed().as_nanos();
    if let (Some(x), Ok(Some(y))) = (a.as_slice(), o.as_ref().map(|o| o.as_slice())) {
        eprintln!("D max {n} {} {} 0 {}", x.as_ptr() as usize, y.as_ptr() as usize, x.len());
    } else { eprintln!("D max_nc {n} 0 0 0 0"); }
    o
}
fn max_d(a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, ReduceError> {""")
