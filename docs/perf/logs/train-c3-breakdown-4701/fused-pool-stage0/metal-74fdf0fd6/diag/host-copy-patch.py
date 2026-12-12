import sys
R=sys.argv[1]
def sub(p,prs):
    t=open(R+'/'+p).read()
    for a,b in prs:
        assert t.count(a)==1,(p,a,t.count(a)); t=t.replace(a,b)
    open(R+'/'+p,'w').write(t)
T='let __t = std::time::Instant::now();\n'
def P(n): return f'eprintln!("PF {n} {{:.1}}", __t.elapsed().as_secs_f64()*1e6); let __t = std::time::Instant::now();\n'
sub('crates/autodiff/src/conv_pool_fused.rs',[
 ('    // 層 A: 入口の前提検査。\n','    '+T+'    let __c = xv.contiguous(); std::hint::black_box(&__c); '+P('x_contig_once')+'    eprintln!("PF x_is_contig {}", u8::from(xv.as_slice().is_some()));\n'+T),
 ('    if let Err(reason) = pre {\n','    '+P('fwd_precheck')+'    if let Err(reason) = pre {\n'),
 ('    let (n, o) = (xv.shape()[0], wv.shape()[0]);\n    let t_out','    '+P('fwd_backend_total')+'    let _ = __t;\n    let (n, o) = (xv.shape()[0], wv.shape()[0]);\n    let t_out'),
])
sub('crates/backend-metal/src/conv_pool_fused.rs',[
 ('        let (xh, wh, mh) =','        '+T+'        let (xh, wh, mh) ='),
 ('        let x_buf = Metal','        '+P('fwd_host_copy')+'        let x_buf = Metal'),
 ('        ctx.dispatch_sync(|encoder| {','        '+P('fwd_buffers')+'        ctx.dispatch_sync(|encoder| {'),
 ('        let pooled_v =','        '+P('fwd_dispatch')+'        let _ = __t;\n        let pooled_v ='),
])
sub('crates/backend-metal/src/conv_pool_fused_backward.rs',[
 ('        let (xc, wc) =','        '+T+'        let (xc, wc) ='),
 ('        let g_buf = Metal','        '+P('bwd_host_copy')+'        let g_buf = Metal'),
 ('        ctx.dispatch_sync(|encoder| {','        '+P('bwd_buffers')+'        ctx.dispatch_sync(|encoder| {'),
 ('        let to_tensor =','        '+P('bwd_dispatch')+'        let to_tensor ='),
 ('        Ok(ConvPoolGrads { dx, dw, db })','        '+P('bwd_read')+'        let _ = __t;\n        Ok(ConvPoolGrads { dx, dw, db })'),
])
sub('crates/backend-metal/src/ops.rs',[
 ('        sparse_backward_ref(x, w, arg, g, padding, none)?;','        '+T+'        sparse_backward_ref(x, w, arg, g, padding, none)?; '+P('bwd_check')+'        let _ = __t;'),
])
sub('crates/backend-metal/src/context.rs',[
 ('                observe(&batch.cmd_buf, &batch.meta);\n','                observe(&batch.cmd_buf, &batch.meta);\n                eprintln!("PF gpu {:.1}", (batch.cmd_buf.GPUEndTime() - batch.cmd_buf.GPUStartTime()) * 1e6);\n'),
])
