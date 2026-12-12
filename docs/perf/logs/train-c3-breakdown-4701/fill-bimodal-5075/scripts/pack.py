# 1 run = 1 行に詰める。records は c3_train_breakdown の出力そのまま、proc は /usr/bin/time -l の値、stages は診断記録の step あたりの中央値（µs）
import sys,glob,os,re,json,statistics as st
src,dst=sys.argv[1:3]; n=0
with open(dst,'w') as w:
    fs=glob.glob(src+'/*-r*.jsonl')
    key=lambda f:(lambda m:(m[1],int(m[2]),m[3]))(re.match(r'(\w+)-r(\d+)-(\w+)\.jsonl',os.path.basename(f)))
    for f in sorted(fs,key=key):
        l,r,s=key(f); o={'run_layer':l,'round':r,'rev':s}
        t=f[:-6]+'.time'
        if os.path.exists(t):
            x=open(t).read(); g=lambda k:int(re.search(r'(\d+)\s+'+k,x)[1])
            o['proc']={'instructions':g('instructions retired'),'cycles':g('cycles elapsed'),'page_reclaims':g('page reclaims'),'page_faults':g('page faults'),'involuntary_ctx_switches':g('involuntary context')}
            D=[q.split()[1:] for q in x.splitlines() if q.startswith('D ')]
            if D:
                calls=[];cur={}
                for q in D:
                    cur[q[0]]=[int(v) for v in q[1:]]
                    if q[0]=='all': calls.append(cur);cur={}
                calls=calls[-180:]
                S=lambda fn:round(sum(st.median([fn(c)/1e3 for c in calls[i::3]]) for i in range(3)),1)
                o['stages_us']={'relu_and_rest':S(lambda c:c['all'][0]-c['fill_nc'][0]-c['max'][0]),'masked_fill':S(lambda c:c['fill_nc'][0]),'max':S(lambda c:c['max'][0])}
                o['buffer_offsets']=len({(c['fill'][2]-c['fill'][1],c['fill'][3]-c['fill'][1]) for c in calls})
                o['offsets_head']=[[c['fill'][2]-c['fill'][1],c['fill'][3]-c['fill'][1]] for c in calls[:30]]
        o['records']=[json.loads(q) for q in open(f) if q.strip()]
        w.write(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n'); n+=1
print(dst,n)
