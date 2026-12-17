"""Build the v3 summary tables from the stored results and the matched-space Electricity runs.

Writes tables/T_baselines_v3.csv, T_vs_other_models_elec_v3.csv, T_oper_vs_other_models_v3.csv,
T_errors_v3.csv and T_metric_rank_agreement.csv. Run from the results folder after
extra_metrics_and_catboost.py has finished.
"""
import os, ast
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

ROOT = os.environ.get("MOPSO_ROOT", "/home/claude/work/mopso/mopso_revisi")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
rd = lambda p: pd.read_csv(p, float_precision="round_trip")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r_, i in enumerate(o):
        run = max(run, (m - r_) * p[i]); adj[i] = min(1, run)
    return adj


CB = rd("new_runs/catboost_ucispace_Electricity.csv").sort_values("seed")
XB = rd("new_runs/xgboost_ucispace_Electricity.csv").sort_values("seed")
assert len(CB) == 10 and len(XB) == 10

# ---- reference-model summary
B = rd("tables/T_baselines.csv")
old_cb = B[(B.dataset == "Electricity") & (B.model == "CatBoost")].copy(); old_cb["model"] = "CatBoost, wide"
B = B[~((B.dataset == "Electricity") & B.model.isin(["XGBoost", "CatBoost"]))]
new = [dict(dataset="Electricity", model=n, n=len(g), val_mean=g.val.mean(), test_mean=g.test.mean(), test_sd=g.test.std(),
            leaves_median=float(g.leaves.median()), trees_median=float(g.trees.median()), sec_median=float(g.secs.median()))
       for n, g in (("XGBoost", XB), ("CatBoost", CB))]
B3 = pd.concat([B, pd.DataFrame(new), old_cb], ignore_index=True)
B3.to_csv("tables/T_baselines_v3.csv", index=False)

# ---- pairwise tests among tuned Electricity models (test RMSE, paired by seed, Holm over all pairs)
b1 = rd(f"{ROOT}/results_electricity_31feat/baselines_electricity.csv")
b2 = rd(f"{ROOT}/results_electricity_31feat/baselines_other_31feat.csv")
P = pd.concat([b1[b1.model.isin(["lightgbm", "lightgbm_wide"])][["model", "seed", "test"]],
               b2[b2.model == "catboost_v2"][["model", "seed", "test"]].replace({"catboost_v2": "catboost_wide"}),
               XB.assign(model="xgboost")[["model", "seed", "test"]], CB.assign(model="catboost")[["model", "seed", "test"]]]
              ).pivot_table(index="seed", columns="model", values="test")
pr = []
for a, b in combinations(P.columns, 2):
    d = P[[a, b]].dropna()
    pr.append(dict(a=a, b=b, n=len(d), mean_a=d[a].mean(), mean_b=d[b].mean(), d_pct=100 * (d[a] / d[b] - 1).mean(),
                   a_better=int((d[a] < d[b]).sum()), p_raw=wilcoxon(d[a], d[b], method="exact").pvalue))
PR = pd.DataFrame(pr); PR["p_holm"] = holm(PR.p_raw); PR.to_csv("tables/T_vs_other_models_elec_v3.csv", index=False)

# ---- operating points against XGBoost and CatBoost (matched spaces) and against the wide CatBoost (Electricity)
STU = rd(f"{ROOT}/results/selected_test.csv"); STE = rd(f"{ROOT}/results_electricity_31feat/selected_test.csv")
BU = rd(f"{ROOT}/results/baselines.csv")
REF = {("UCI", "XGBoost"): BU[BU.model == "xgb"], ("UCI", "CatBoost"): BU[BU.model == "catboost"],
       ("Electricity", "XGBoost"): XB, ("Electricity", "CatBoost"): CB,
       ("Electricity", "CatBoost, wide"): b2[b2.model == "catboost_v2"]}
out = []
for (ds, name), ref in REF.items():
    ST = STU if ds == "UCI" else STE; r = ref.set_index("seed").test
    for kind in ("accurate", "compact"):
        fam = []
        for m in M:
            g = ST[(ST.method == m) & (ST.kind == kind)].set_index("seed").test
            d = pd.concat([g, r], axis=1, keys=["m", "r"]).dropna()
            fam.append(dict(dataset=ds, reference=name, kind=kind, method=m, n=len(d), mean_m=d.m.mean(), mean_ref=d.r.mean(),
                            d_pct=100 * (d.m / d.r - 1).mean(), n_ref_better=int((d.r < d.m).sum()),
                            p_raw=wilcoxon(d.m, d.r, method="exact").pvalue))
        F = pd.DataFrame(fam); F["p_holm"] = holm(F.p_raw); out.append(F)
pd.concat(out).to_csv("tables/T_oper_vs_other_models_v3.csv", index=False)

# ---- MAE and MAPE summary
X = rd("new_runs/extra_metrics.csv")
S = X.groupby(["dataset", "model", "kind"], dropna=False)[["rmse", "mae", "mape"]].mean().reset_index()
MAP = {"UCI": {"default": "default", "lgbm": "narrow", "lgbm_wide": "wide", "xgb": "xgboost", "catboost": "catboost"},
       "Electricity": {"default": "default", "lightgbm": "narrow", "lightgbm_wide": "wide", "catboost_v2": "catboost_wide"}}
rows, groups = [], []
for ds in ("UCI", "Electricity"):
    s = S[S.dataset == ds]
    for mdl, grp in MAP[ds].items():
        g = s[s.model == mdl].iloc[0]
        rows.append(dict(dataset=ds, group=grp, mae_lo=g.mae, mae_hi=g.mae, mape_lo=g.mape, mape_hi=g.mape))
        groups.append(dict(dataset=ds, group=grp, rmse=g.rmse, mae=g.mae, mape=g.mape))
    if ds == "Electricity":
        for grp, g in (("xgboost", XB), ("catboost", CB)):
            rows.append(dict(dataset=ds, group=grp, mae_lo=g.mae.mean(), mae_hi=g.mae.mean(), mape_lo=g.mape.mean(), mape_hi=g.mape.mean()))
            groups.append(dict(dataset=ds, group=grp, rmse=g.test.mean(), mae=g.mae.mean(), mape=g.mape.mean()))
    for kind in ("accurate", "compact"):
        g = s[(s.kind == kind) & s.model.isin(M)]
        rows.append(dict(dataset=ds, group=kind, mae_lo=g.mae.min(), mae_hi=g.mae.max(), mape_lo=g.mape.min(), mape_hi=g.mape.max()))
        q = g[g.model == "seq"].iloc[0]
        rows.append(dict(dataset=ds, group=f"seq_{kind}", mae_lo=q.mae, mae_hi=q.mae, mape_lo=q.mape, mape_hi=q.mape))
        for _, q in g.iterrows():
            groups.append(dict(dataset=ds, group=f"{q.model}_{kind}", rmse=q.rmse, mae=q.mae, mape=q.mape))
pd.DataFrame(rows).to_csv("tables/T_errors_v3.csv", index=False)
G = pd.DataFrame(groups); G.to_csv("tables/T_errors_groups_v3.csv", index=False)
agr = [dict(dataset=ds, n=len(g), rho_rmse_mae=spearmanr(g.rmse, g.mae)[0], rho_rmse_mape=spearmanr(g.rmse, g.mape)[0])
       for ds, g in G.groupby("dataset")]
pd.DataFrame(agr).to_csv("tables/T_metric_rank_agreement.csv", index=False)
print(pd.DataFrame(agr).round(3).to_string(index=False))
