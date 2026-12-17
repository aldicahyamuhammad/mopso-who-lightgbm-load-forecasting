"""Summary of the TreeSHAP control groups (writes tables/T_shap_controls.csv and prints the numbers used in the text)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, weightedtau
NR = "tables/new_runs"; TB = "tables"
C = pd.read_csv(f"{NR}/shap_controls_importance.csv", float_precision="round_trip")
A = pd.read_csv(f"{NR}/shap_importance_all.csv", float_precision="round_trip")
meta = ["dataset", "group", "seed", "base_seed", "kind", "test", "test_stored"]
rows = []
def agree(a, b):
    top = lambda v: set(np.argsort(-v)[:5])
    return spearmanr(a, b)[0], weightedtau(a, b)[0], len(top(a) & top(b)) / 5
for ds in ("UCI", "Electricity"):
    c = C[C.dataset == ds]; f = [k for k in c.columns if k not in meta and not c[k].isna().all()]
    I0 = c[c.group == "default"][f].values[0]
    a0 = A[(A.dataset == ds) & (A.method == "default")].set_index("feature").v.reindex(f).values
    print(ds, "default importance equals stored:", np.allclose(I0, a0, rtol=1e-9))
    for _, r in c[c.group == "baseline"].iterrows():
        rho, wt, t5 = agree(I0, r[f].values.astype(float))
        rows.append(dict(dataset=ds, group=r.kind, kind="baseline", seed=r.seed, rho=rho, wtau=wt, top5=t5, test_diff=abs(r.test - r.test_stored)))
    for _, r in c[c.group == "reseed"].iterrows():
        orig = A[(A.dataset == ds) & (A.method == "seq") & (A.kind == r.kind) & (A.seed == r.base_seed)].set_index("feature").v.reindex(f).values
        rho, wt, t5 = agree(I0, r[f].values.astype(float)); rho_o, wt_o, t5_o = agree(orig, r[f].values.astype(float))
        rows.append(dict(dataset=ds, group="reseed", kind=r.kind, seed=r.seed, base_seed=r.base_seed, rho=rho, wtau=wt, top5=t5, rho_orig=rho_o, wtau_orig=wt_o, top5_orig=t5_o))
    for (m, k, s), g in A[(A.dataset == ds) & (A.method != "default")].groupby(["method", "kind", "seed"]):
        v = g.set_index("feature").v.reindex(f).values
        rho, wt, t5 = agree(I0, v)
        rows.append(dict(dataset=ds, group="tuned_" + m, kind=k, seed=s, rho=rho, wtau=wt, top5=t5))
R = pd.DataFrame(rows); R.to_csv(f"{TB}/T_shap_controls.csv", index=False)
for ds in ("UCI", "Electricity"):
    r = R[R.dataset == ds]; print(f"\n== {ds}")
    for grp in ("narrow", "wide"):
        g = r[r.group == grp]; print(f"{grp}: rho mean {g.rho.mean():.3f} range {g.rho.min():.3f}-{g.rho.max():.3f}; wtau mean {g.wtau.mean():.3f}; top5 {5*g.top5.mean():.1f}; max|test-stored| {g.test_diff.max():.2e}")
    for k in ("accurate", "compact"):
        g = r[(r.group == "reseed") & (r.kind == k)]
        t = r[(r.group == "tuned_seq") & (r.kind == k)]
        print(f"seq {k}: rho vs default {t.rho.mean():.3f} | reseed vs default {g.rho.mean():.3f} ({g.rho.min():.3f}-{g.rho.max():.3f}) | reseed vs original rho {g.rho_orig.mean():.3f} median {g.rho_orig.median():.3f} range {g.rho_orig.min():.3f}-{g.rho_orig.max():.3f}; wtau_orig {g.wtau_orig.mean():.3f}; top5_orig {5*g.top5_orig.mean():.1f}")
    tu = r[r.group.str.startswith("tuned_")]
    om = tu.groupby(["group", "kind"])[["rho", "wtau"]].mean()
    print("optimizer x kind means: rho", round(om.rho.min(), 3), "-", round(om.rho.max(), 3), "| wtau", round(om.wtau.min(), 3), "-", round(om.wtau.max(), 3))
    print("all tuned: rho mean", round(tu.rho.mean(), 3), "wtau mean", round(tu.wtau.mean(), 3), "n", len(tu))
