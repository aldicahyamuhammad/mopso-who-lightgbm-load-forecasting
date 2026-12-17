"""Explanation-stability statistics from tables/new_runs/shap_importance_all.csv (TreeSHAP, 1,000 test rows).

For every tuned model: Spearman rho of its importance vector (all features) with the default model's,
top-5 overlap, shares of the feature families and the total variation distance D_TV of those shares
from the default model's. For MOPSO-WHO: mean rho with a bootstrap 95% CI (2,000 resamples of the ten
seeds, rng seed 0, as before) and the median pairwise rho among the ten tuned models of each kind.
Writes tables/T_shap_stability_v2.csv, T_shap_permodel.csv, T_shap_top_features.csv, T_shap_family_v2.csv.
"""
import os, re, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
NR = os.path.join(HERE, "..", "tables", "new_runs"); TB = os.path.join(HERE, "..", "tables")


def family(ds, f):
    l = f.lower()
    if ds == "UCI":
        if "lag" in l: return "lag"
        if "roll" in l: return "rolling"
        return "calendar"
    if l.startswith("lag") or l.startswith("snaive"): return "lag"
    if re.match(r"^d\d+$", l): return "difference"
    if l.startswith(("rmean", "rstd", "rmin", "rmax")): return "rolling"
    return "calendar"


L = pd.read_csv(f"{NR}/shap_importance_all.csv")
L["family"] = [family(d, f) for d, f in zip(L.dataset, L.feature)]
rows, fam_rows = [], []
for ds, g in L.groupby("dataset"):
    d0 = g[g.method == "default"].set_index("feature").v
    top0 = set(d0.nlargest(5).index)
    s0 = g[g.method == "default"].groupby("family").v.sum(); s0 = s0 / s0.sum()
    fam_rows.append(dict(dataset=ds, method="default", kind="default", seed=-1, **s0.to_dict()))
    for (meth, kind, seed), x in g[g.method != "default"].groupby(["method", "kind", "seed"]):
        v = x.set_index("feature").v.reindex(d0.index)
        sh = x.groupby("family").v.sum(); sh = sh / sh.sum()
        fam_rows.append(dict(dataset=ds, method=meth, kind=kind, seed=seed, **sh.to_dict()))
        rows.append(dict(dataset=ds, method=meth, kind=kind, seed=seed, rho=spearmanr(d0.values, v.values)[0],
                         top5=len(top0 & set(v.nlargest(5).index)) / 5, top5_same=int(set(v.nlargest(5).index) == top0),
                         tv=0.5 * float(np.abs(sh.reindex(s0.index).fillna(0) - s0).sum())))
R = pd.DataFrame(rows); R.to_csv(f"{TB}/T_shap_permodel.csv", index=False)
F = pd.DataFrame(fam_rows); F.to_csv(f"{TB}/T_shap_family_v2.csv", index=False)

out = []
for (ds, kind), x in R[R.method == "seq"].groupby(["dataset", "kind"]):
    r = x.sort_values("seed").rho.values
    rng = np.random.default_rng(0); bs = [rng.choice(r, len(r)).mean() for _ in range(2000)]
    g = L[(L.dataset == ds) & (L.method == "seq") & (L.kind == kind)]
    W = g.pivot_table(index="feature", columns="seed", values="v")
    pw = [spearmanr(W[a], W[b])[0] for a, b in itertools.combinations(W.columns, 2)]
    allm = R[(R.dataset == ds) & (R.kind == kind)].groupby("method").rho.mean()
    out.append(dict(dataset=ds, kind=kind, n=len(r), rho_mean=r.mean(), rho_median=np.median(r), rho_min=r.min(), rho_max=r.max(),
                    rho_ci_lo=np.percentile(bs, 2.5), rho_ci_hi=np.percentile(bs, 97.5), top5_mean=x.top5.mean() * 5,
                    top5_same=int(x.top5_same.sum()), interseed_median=np.median(pw), interseed_q1=np.percentile(pw, 25),
                    interseed_q3=np.percentile(pw, 75), tv_median=x.tv.median(), tv_max=x.tv.max(),
                    allopt_mean_rho_min=allm.min(), allopt_mean_rho_max=allm.max(),
                    allopt_rho_min=R[(R.dataset == ds) & (R.kind == kind)].rho.min()))
S = pd.DataFrame(out); S.to_csv(f"{TB}/T_shap_stability_v2.csv", index=False)

top = []
for ds, g in L.groupby("dataset"):
    d0 = g[g.method == "default"].set_index("feature").v
    tot0 = d0.sum()
    for rank, f in enumerate(d0.nlargest(10).index, 1):
        rec = dict(dataset=ds, rank=rank, feature=f, family=family(ds, f), default=d0[f], default_share=d0[f] / tot0)
        for kind in ("accurate", "compact"):
            x = g[(g.method == "seq") & (g.kind == kind)]
            vv = x[x.feature == f].v
            tot = x.groupby("seed").v.sum()
            share = (x[x.feature == f].set_index("seed").v / tot)
            ranks = x.assign(r=x.groupby("seed").v.rank(ascending=False))
            rec.update({f"{kind}_mean": vv.mean(), f"{kind}_sd": vv.std(ddof=1), f"{kind}_share": share.mean(),
                        f"{kind}_rank_median": ranks[ranks.feature == f].r.median()})
        top.append(rec)
pd.DataFrame(top).to_csv(f"{TB}/T_shap_top_features.csv", index=False)
pd.set_option("display.width", 220)
print(S.round(3).to_string(index=False))
print(pd.DataFrame(top).round(4).to_string(index=False))
print(F.groupby(["dataset", "method", "kind"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
print(R.groupby(["dataset", "kind", "method"]).agg(rho_mean=("rho", "mean"), rho_min=("rho", "min"), top5=("top5", "mean"), tv_med=("tv", "median")).round(3).to_string())
