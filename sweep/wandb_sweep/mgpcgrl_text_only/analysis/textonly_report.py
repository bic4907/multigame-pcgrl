import glob, sys
import numpy as np, pandas as pd
from scipy import stats
F = ["doom", "pokemon", "sokoban", "dungeon", "zelda"]
M = ["VIPCGRL", "ReWARD (-Ldir)", "ReWARD", "Text-only"]
r = pd.read_csv("textonly_rows.csv")
r["P"] /= 100
print("runs per method/fold:\n", r.groupby(["method", "fold"]).run_id.nunique().unstack()[F])
for split in ["target", "source"]:
    sf = r[r.split == split].groupby(["method", "fold", "seed"]).P.mean()
    fold = sf.groupby(["method", "fold"]).agg(["mean", "std"])
    sm = sf.groupby(["method", "seed"]).mean()
    t = fold["mean"].unstack()[F].loc[M].round(3).astype(str) + "±" + fold["std"].unstack()[F].loc[M].round(3).astype(str)
    t["mean"] = (sm.groupby("method").mean().loc[M].round(3).astype(str) + "±" + sm.groupby("method").std().loc[M].round(3).astype(str))
    print(f"\n===== {split} Progress =====\n", t.to_string())
    for b in ["ReWARD", "ReWARD (-Ldir)", "VIPCGRL"]:
        a, c = sm["Text-only"], sm[b]
        p_less = stats.ttest_rel(a, c, alternative="less").pvalue
        p_gt = stats.ttest_rel(a, c, alternative="greater").pvalue
        perf = {f: round(stats.ttest_rel(sf.loc[("Text-only", f)], sf.loc[(b, f)]).pvalue, 4) for f in F}
        print(f"  Text-only vs {b}: Δ={a.mean()-c.mean():+.3f}  p(TO<b)={p_less:.4g} p(TO>b)={p_gt:.4g}  per-fold two-sided {perf}")
