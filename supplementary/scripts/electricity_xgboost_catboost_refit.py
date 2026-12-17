"""Electricity reference models (XGBoost, CatBoost): exact refit, leaf counts and paired comparisons.

Reproduces the supplementary tables
  T_catboost_refit_elec.csv, T_xgboost_refit_elec.csv, T_baselines_elec_other.csv,
  T_vs_other_models_elec.csv and T_oper_vs_other_models.csv.
Inputs are the stored notebook outputs of the original study (results/ for UCI and
results_electricity_31feat/ for Electricity). Set ROOT to the folder that holds both.
The tuned hyperparameters come from baselines_other_31feat.csv (Optuna TPE, 100 trials,
seeds 1-10). CatBoost is refit with the settings of the original tuning cell:
bootstrap_type="Bernoulli", random_seed=seed, thread_count=-1, no early stopping.
"""
import os
ROOT = os.environ.get("MOPSO_ROOT", "mopso_revisi")
os.makedirs("tables", exist_ok=True)

import ast, json, time, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from itertools import combinations
import xgboost as xgb, catboost
from catboost import CatBoostRegressor

R = os.path.join(ROOT, "results_electricity_31feat") + "/"
rd = lambda f: pd.read_csv(R + f, float_precision="round_trip")
s = rd("features_electricity.csv")
TT = [c for c in s.columns if "tgt" in c.lower()][0]
feats = [c for c in s.columns if c not in ("y", TT)]
n = len(s); a, b = int(n * 0.65), int(n * 0.78)
Xtr, ytr, Xva, yva, Xte, yte = s.iloc[:a][feats], s.iloc[:a]["y"], s.iloc[a:b][feats], s.iloc[a:b]["y"], s.iloc[b:][feats], s.iloc[b:]["y"]
print("features", len(feats), "split", len(Xtr), len(Xva), len(Xte), "| catboost", catboost.__version__, "xgboost", xgb.__version__)
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

b2 = rd("baselines_other_31feat.csv")
# CatBoost: settings of the original tuning cell (bootstrap_type="Bernoulli", random_seed=seed, thread_count=-1)
rows = []
for _, r in b2[b2.model == "catboost_v2"].sort_values("seed").iterrows():
    P = ast.literal_eval(r.params); t0 = time.time()
    m = CatBoostRegressor(**P, bootstrap_type="Bernoulli", random_seed=int(r.seed), verbose=0, thread_count=-1).fit(Xtr, ytr)
    rows.append(dict(seed=int(r.seed), iterations=P["iterations"], depth=P["depth"], trees=m.tree_count_,
                     leaves=m.tree_count_ * 2 ** P["depth"], val_saved=r.val, val_refit=rmse(yva, m.predict(Xva)),
                     test_saved=r.test, test_refit=rmse(yte, m.predict(Xte)), secs=round(time.time() - t0, 1)))
    print(rows[-1], flush=True)
CB = pd.DataFrame(rows); CB.to_csv("tables/T_catboost_refit_elec.csv", index=False)
print("CatBoost max |val diff|", (CB.val_refit - CB.val_saved).abs().max(), "| max |test diff|", (CB.test_refit - CB.test_saved).abs().max())


import shutil, os
shutil.rmtree("catboost_info", ignore_errors=True)
b1 = rd("baselines_electricity.csv")
rows = []
for _, r in b2[b2.model == "xgboost"].sort_values("seed").iterrows():
    P = ast.literal_eval(r.params)
    m = xgb.XGBRegressor(**P, tree_method="hist", random_state=int(r.seed), n_jobs=-1).fit(Xtr, ytr)
    t = m.get_booster().trees_to_dataframe()
    rows.append(dict(seed=int(r.seed), trees=P["n_estimators"], leaves=int((t.Feature == "Leaf").sum()),
                     val_saved=r.val, val_refit=rmse(yva, m.predict(Xva)), test_saved=r.test, test_refit=rmse(yte, m.predict(Xte))))
XB = pd.DataFrame(rows); XB.to_csv("tables/T_xgboost_refit_elec.csv", index=False)
print(XB.round(5).to_string(index=False))
print("XGBoost max |test diff|", (XB.test_refit - XB.test_saved).abs().max(), "| leaves median", XB.leaves.median())

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r_, i in enumerate(o):
        run = max(run, (m - r_) * p[i]); adj[i] = min(1, run)
    return adj

# summary rows for the reference-model table
summ = []
for name, g in (("XGBoost", b2[b2.model == "xgboost"]), ("CatBoost", b2[b2.model == "catboost_v2"])):
    lv = XB.leaves if name == "XGBoost" else CB.leaves
    tr = XB.trees if name == "XGBoost" else CB.trees
    summ.append(dict(dataset="Electricity", model=name, n=len(g), val_mean=g.val.mean(), test_mean=g.test.mean(), test_sd=g.test.std(),
                     leaves_median=float(np.median(lv)), trees_median=float(np.median(tr)), sec_median=g.secs.median()))
S2 = pd.DataFrame(summ); S2.to_csv("tables/T_baselines_elec_other.csv", index=False); print(S2.round(4).to_string(index=False))

# pairwise tests among the four tuned models (test RMSE, paired by seed)
P4 = pd.concat([b1[b1.model.isin(["lightgbm", "lightgbm_wide"])][["model", "seed", "test"]],
                b2[b2.model.isin(["xgboost", "catboost_v2"])][["model", "seed", "test"]]]).pivot_table(index="seed", columns="model", values="test")
pr = []
for x_, y_ in combinations(P4.columns, 2):
    d = P4[[x_, y_]].dropna()
    pr.append(dict(a=x_, b=y_, n=len(d), mean_a=d[x_].mean(), mean_b=d[y_].mean(), d_pct=100 * (d[x_] / d[y_] - 1).mean(),
                   a_better=int((d[x_] < d[y_]).sum()), p_raw=wilcoxon(d[x_], d[y_], method="exact").pvalue))
PR = pd.DataFrame(pr); PR["p_holm"] = holm(PR.p_raw); PR.to_csv("tables/T_vs_other_models_elec.csv", index=False)
print(PR.round(4).to_string(index=False))

# operating points versus tuned XGBoost and CatBoost, both datasets (Holm within families of six)
ST_E = rd("selected_test.csv")
ST_U = pd.read_csv(os.path.join(ROOT, "results", "selected_test.csv"), float_precision="round_trip")
BU = pd.read_csv(os.path.join(ROOT, "results", "baselines.csv"), float_precision="round_trip")
REFM = {("UCI", "XGBoost"): BU[BU.model == "xgb"], ("UCI", "CatBoost"): BU[BU.model == "catboost"],
        ("Electricity", "XGBoost"): b2[b2.model == "xgboost"], ("Electricity", "CatBoost"): b2[b2.model == "catboost_v2"]}
out = []
for ds, ST in (("UCI", ST_U), ("Electricity", ST_E)):
    for refname in ("XGBoost", "CatBoost"):
        ref = REFM[(ds, refname)].set_index("seed").test
        for kind in ("accurate", "compact"):
            fam = []
            for meth in ["random", "optuna", "nsga2", "mopso", "who", "seq"]:
                g = ST[(ST.method == meth) & (ST.kind == kind)].set_index("seed").test
                d = pd.concat([g, ref], axis=1, keys=["m", "r"]).dropna()
                fam.append(dict(dataset=ds, reference=refname, kind=kind, method=meth, n=len(d), mean_m=d.m.mean(), mean_ref=d.r.mean(),
                                d_pct=100 * (d.m / d.r - 1).mean(), n_ref_better=int((d.r < d.m).sum()),
                                p_raw=wilcoxon(d.m, d.r, method="exact").pvalue))
            F = pd.DataFrame(fam); F["p_holm"] = holm(F.p_raw); out.append(F)
OP = pd.concat(out); OP.to_csv("tables/T_oper_vs_other_models.csv", index=False)
print(OP.groupby(["dataset", "reference", "kind"]).agg(d_min=("d_pct", "min"), d_max=("d_pct", "max"), p_holm_max=("p_holm", "max"), p_holm_min=("p_holm", "min"),
      worse_all=("n_ref_better", "min"), n_min=("n", "min")).round(4).to_string())
print("UCI XGBoost/CatBoost n:", len(REFM[("UCI", "XGBoost")]), len(REFM[("UCI", "CatBoost")]))

