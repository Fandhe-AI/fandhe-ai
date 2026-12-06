#!/usr/bin/env python3
"""summarize_gemm_batched_strategy_c3_4899.py の自己検査。実行: python3 -I <this>"""
import importlib.util
import os

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s", os.path.join(here, "summarize_gemm_batched_strategy_c3_4899.py"))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def line(r, sme, per, bat):
    return (f"round={r} C3DIAG k_conv=5 section=dX batch=64 m=320 k=128 n=256 transpose=Tn a_bcast=true work=1 "
            f"auto={'PerGemmParallel' if sme else 'BatchParallel'} sme_selected={'true' if sme else 'false'} serial_eligible=false "
            f"per_gemm_ms_median={per} per_gemm_ms_min={per - 1} per_gemm_ms_max={per + 1} "
            f"batch_ms_median={bat} batch_ms_min={bat - 1} batch_ms_max={bat + 1} bit_mismatch=0 max_abs_diff=0e0")


aggs = s.aggregate(s.parse([line(1, True, 4.0, 2.0), line(2, True, 6.0, 3.0), line(3, True, 5.0, 2.5), "noise C3ENV x=1"]))
assert len(aggs) == 1 and aggs[0]["rounds"] == 3
assert aggs[0]["per_med"] == 5.0 and aggs[0]["bat_med"] == 2.5
assert aggs[0]["per_min"] == 3.0 and aggs[0]["per_max"] == 7.0
out = s.render(aggs, 100.0)
assert "+2.500 ms" in out and "+2.5%" in out
assert "該当なし" in s.render(s.aggregate(s.parse([line(1, False, 4.0, 2.0)])), 100.0)
full = []
for r in range(1, 6):
    for i in range(9):
        full.append(line(r, False, 4.0, 2.0).replace("k_conv=5", f"k_conv={(3, 5, 7)[i // 3]}").replace("section=dX", f"section={('fwd', 'dW', 'dX')[i % 3]}"))
assert s.validate(s.parse(full)) == []
assert s.validate(s.parse(full[:-1]))
assert s.validate(s.parse(full + [full[0]]))
assert s.validate(s.parse(full[9:]))
# round 5 の k_conv=7・dX を別形（k_conv=9）へ置換しても行数は 9 のまま。形集合の不一致で落ちること
swapped = full[:-1] + [full[-1].replace("k_conv=7", "k_conv=9")]
assert len(swapped) == 45 and s.validate(s.parse(swapped))
print("ok")
