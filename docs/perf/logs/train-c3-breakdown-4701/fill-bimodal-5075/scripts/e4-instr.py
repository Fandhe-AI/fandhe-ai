import sys,re
root=sys.argv[1]; tags=['relu','relu_nc','mexp','fill','fill_nc','max','max_nc','all']
def conv(p,pre):
    s=open(p).read()
    def f(m):
        body=m[1]; args=m[2] or ''
        toks=body.split()[1:]; tag=toks[0]; it=iter(re.split(r',\s*(?![^()]*\))',args.strip().lstrip(',').strip())) if args.strip() else iter([])
        vals=[]
        for t in toks[1:]:
            if t=='{}': vals.append('('+next(it)+') as u64')
            elif t=='{n}': vals.append('n as u64')
            else: vals.append(t+'u64')
        assert len(vals)==5,(body,vals)
        return f'{pre}diag5075::rec({tags.index(tag)}, [{", ".join(vals)}]);'
    s,n=re.subn(r'eprintln!\("(D [^"]*)"((?:,[^;]*)?)\);',f,s); print(p,n); open(p,'w').write(s)
b=root+'/crates/backend-cpu/src/'
conv(b+'elementwise.rs','crate::'); conv(b+'reduction.rs','crate::')
x=root+'/crates/facade/examples/c3_train_breakdown.rs'; conv(x,'fandhe_ai_backend_cpu::')
open(b+'diag5075.rs','w').write('''//! 使い捨ての診断（コミットしない）
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
const CAP: usize = 8192;
static N: AtomicUsize = AtomicUsize::new(0);
static B: [AtomicU64; CAP * 6] = [const { AtomicU64::new(0) }; CAP * 6];
pub fn rec(tag: u64, v: [u64; 5]) {
    let i = N.fetch_add(1, Relaxed);
    if i < CAP { B[i * 6].store(tag, Relaxed); for (j, x) in v.iter().enumerate() { B[i * 6 + 1 + j].store(*x, Relaxed); } }
}
pub fn dump() {
    let t = %s;
    for i in 0..N.load(Relaxed).min(CAP) {
        let g = |j: usize| B[i * 6 + j].load(Relaxed);
        eprintln!("D {} {} {} {} {} {}", t[g(0) as usize], g(1), g(2), g(3), g(4), g(5));
    }
}
'''%str(tags).replace("'",'"'))
l=b+'lib.rs'; s=open(l).read(); s=re.sub(r'(?m)^pub mod elementwise;','pub mod diag5075;\npub mod elementwise;',s,count=1)
if 'diag5075' not in s: s+='\npub mod diag5075;\n'
open(l,'w').write(s)
s=open(x).read(); m=re.search(r'(?m)^fn main\(\)[^{]*\{',s); s=s[:m.end()]+'\n    struct Dump; impl Drop for Dump { fn drop(&mut self) { fandhe_ai_backend_cpu::diag5075::dump(); } }\n    let _dump = Dump;\n'+s[m.end():]; open(x,'w').write(s)
