import json,glob,statistics as st,sys,os
d=sys.argv[1]
def rows(tag):
    out=[]
    for f in sorted(glob.glob(f"{d}/r*-{tag}.jsonl")):
        for l in open(f):
            if l.strip(): out.append(json.loads(l))
    return out
med=lambda xs: st.median(xs) if xs else float('nan')
for L in "0ad":
    for fl in ("off","on"):
        rs=rows(f"L{L}-{fl}")
        steps=[r for r in rs if r.get("kind")=="step"]
        print(f"== L{L} {fl}: n={len(steps)} step_us median={med([r['step_us_median'] for r in steps]):.1f} per-round={[round(r['step_us_median'],1) for r in steps]}")
# layer a sections
secs={}
for fl in ("off","on"):
    for r in rows(f"La-{fl}"):
        if r.get("kind")!="step": continue
        for k,v in r["sections_us_median"].items(): secs.setdefault(k,{}).setdefault(fl,[]).append(v)
        secs.setdefault("_sum",{}).setdefault(fl,[]).append(r["sum_of_sections_us"])
print("\n[layer a sections, median of 5 rounds, us]")
for k,v in secs.items(): print(f"{k:34s} off={med(v.get('off',[])):10.1f} on={med(v.get('on',[])):10.1f}")
# layer d
print("\n[layer d]")
agg={}
for fl in ("off","on"):
    for r in rows(f"Ld-{fl}"):
        if r.get("kind")!="backward_breakdown": continue
        for k in ("step_us_median_layer_d","backward_wall_us","total_us","phase_sum_us","loop_residual_us","teardown_outside_backward_us"):
            agg.setdefault(k,{}).setdefault(fl,[]).append(r[k])
        for k,v in r["phases"].items():
            val=v.get("us") if isinstance(v,dict) else v
            if isinstance(v,dict):
                for kk,vv in v.items():
                    if isinstance(vv,(int,float)): agg.setdefault(f"phase.{k}.{kk}",{}).setdefault(fl,[]).append(vv)
            else: agg.setdefault(f"phase.{k}",{}).setdefault(fl,[]).append(v)
        for k,v in r.get("vjp_by_label",{}).items():
            if isinstance(v,dict):
                for kk,vv in v.items():
                    if isinstance(vv,(int,float)): agg.setdefault(f"vjp.{k}.{kk}",{}).setdefault(fl,[]).append(vv)
            else: agg.setdefault(f"vjp.{k}",{}).setdefault(fl,[]).append(v)
for k,v in agg.items(): print(f"{k:50s} off={med(v.get('off',[])):10.1f} on={med(v.get('on',[])):10.1f}")
