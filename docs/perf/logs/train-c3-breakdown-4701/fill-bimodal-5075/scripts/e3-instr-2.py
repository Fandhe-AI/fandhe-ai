import sys
def sub(p,a,b):
    s=open(p).read(); assert s.count(a)==1,(p,a,s.count(a)); open(p,'w').write(s.replace(a,b))
root=sys.argv[1]; e=root+'/crates/backend-cpu/src/elementwise.rs'
sub(e,"""    let xc = x.contiguous();
    let mc = mask.contiguous();
    let xs = xc.as_slice().unwrap_or(&[]);
    let ms = mc.as_slice().unwrap_or(&[]);
    debug_assert_eq!(
        xs.len(),
        out_shape.iter().product::<usize>(),
        "masked_fill: contiguous() 直後は必ず as_slice を返すはず（契約違反）"
    );
    let mut out = fandhe_ai_tensor_core::alloc::take_zeroed_f32(xs.len());
    masked_fill_slice(xs, ms, value, &mut out);
""","""    let t0 = std::time::Instant::now();
    let xc = x.contiguous();
    let mc = mask.contiguous();
    let xs = xc.as_slice().unwrap_or(&[]);
    let ms = mc.as_slice().unwrap_or(&[]);
    let t1 = std::time::Instant::now();
    let mut out = fandhe_ai_tensor_core::alloc::take_zeroed_f32(xs.len());
    masked_fill_slice(xs, ms, value, &mut out);
    let t2 = std::time::Instant::now();
    eprintln!("D mexp {} 0 {} 0 {}", (t1 - t0).as_nanos(), ms.as_ptr() as usize, xs.len());
    eprintln!("D fill {} {} {} {} {}", (t2 - t1).as_nanos(), xs.as_ptr() as usize, out.as_ptr() as usize, ms.as_ptr() as usize, xs.len());
""")
x=root+'/crates/facade/examples/c3_train_breakdown.rs'
sub(x,"""        let mx = mask_max(&r, arg)?;
""","""        let td = Instant::now();
        let mx = mask_max(&r, arg)?;
        eprintln!("D all {} 0 0 0 0", td.elapsed().as_nanos());
""")
