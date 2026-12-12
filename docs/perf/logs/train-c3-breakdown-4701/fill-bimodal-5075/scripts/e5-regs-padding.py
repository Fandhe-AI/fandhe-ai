# 使い捨ての検証: チャンクごとの regs を 64 要素（256 バイト）以上にして、スレッド間で同じキャッシュラインに載らないようにする
import sys
p=sys.argv[1]+'/crates/backend-cpu/src/fused_elementwise.rs'
s=open(p).read(); a="                let mut regs = vec![0.0f32; ops.len()];\n"; assert s.count(a)==1
open(p,'w').write(s.replace(a,"                let mut regs = vec![0.0f32; ops.len().max(64)];\n"))
