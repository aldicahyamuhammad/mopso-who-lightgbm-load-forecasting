"""Builds the tables added on 13 December 2026 from the stored v3 tables and the new runs of reviewer_checks.py.
Run from the results folder (the folder that holds tables/):  MOPSO_ROOT=<path to mopso_revisi> python -I finalize_v4_tables.py
Writes tables/T_errors_v4.csv, T_errors_groups_v4.csv, T_metric_rank_agreement_v4.csv (the v3 tables plus the
UCI wide CatBoost group), T_oper_vs_catboost_wide_uci.csv and T_trainval_refit_summary.csv."""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = os.environ.get("MOPSO_ROOT", "/home/claude/work/mopso/mopso_revisi")
rd = lambda f: pd.read_csv(f, float_precision="round_trip")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


# ---- MAE and MAPE: add the UCI wide CatBoost search (10 refits, tables/new_runs/catboost_uci_wide_metrics.csv)
C = rd("tables/new_runs/catboost_uci_wide_metrics.csv")
E = rd("tables/T_errors_v3.csv"); G = rd("tables/T_errors_groups_v3.csv")
E4 = pd.concat([E, pd.DataFrame([dict(dataset="UCI", group="catboost_wide", mae_lo=C.mae.mean(), mae_hi=C.mae.mean(),
                                      mape_lo=C.mape.mean(), mape_hi=C.mape.mean())])], ignore_index=True)
G4 = pd.concat([G, pd.DataFrame([dict(dataset="UCI", group="catboost_wide", rmse=C.test.mean(), mae=C.mae.mean(), mape=C.mape.mean())])],
               ignore_index=True)
E4.to_csv("tables/T_errors_v4.csv", index=False); G4.to_csv("tables/T_errors_groups_v4.csv", index=False)
agr = [dict(dataset=ds, n=len(g), rho_rmse_mae=spearmanr(g.rmse, g.mae)[0], rho_rmse_mape=spearmanr(g.rmse, g.mape)[0])
       for ds, g in G4.groupby("dataset")]
pd.DataFrame(agr).to_csv("tables/T_metric_rank_agreement_v4.csv", index=False)
print(pd.DataFrame(agr).round(3).to_string(index=False))

# ---- operating points against the UCI wide CatBoost search (paired by seed, Holm within each block of six)
P = rd(os.path.join(ROOT, "results", "selected_test.csv"))  # stored test RMSE of the operating points
c = C.set_index("seed").test
rows = []
for kind in ("accurate", "compact"):
    block = []
    for m in M:
        g = P[(P.method == m) & (P.kind == kind)].set_index("seed").test
        r = c.reindex(g.index)
        block.append(dict(dataset="UCI", kind=kind, method=m, reference="CatBoost, wide",
                          d_pct=(100 * (g / r - 1)).mean(), p=wilcoxon(g, r).pvalue))
    for x, a in zip(block, holm([x["p"] for x in block])):
        x["p_holm"] = a; rows.append(x)
pd.DataFrame(rows).to_csv("tables/T_oper_vs_catboost_wide_uci.csv", index=False)

# ---- refit on training plus validation data: change of test RMSE against the default model refit on the same data
T = rd("tables/new_runs/trainval_refit.csv")
out = []
for ds in ("UCI", "Electricity"):
    t = T[T.dataset == ds]; d0 = float(t[t.model == "default"].test.iloc[0])
    for kind in ("narrow", "wide"):
        g = t[(t.model == "lightgbm") & (t.kind == kind)]
        out.append(dict(dataset=ds, model="lightgbm_" + kind, kind="baseline", d_pct=(100 * (g.test / d0 - 1)).mean(),
                        p=wilcoxon(g.test - d0).pvalue, better=int((g.test < d0).sum()), n=len(g), p_holm=np.nan))
    for kind in ("accurate", "compact"):
        block = []
        for m in M:
            g = t[(t.model == m) & (t.kind == kind)]
            block.append(dict(dataset=ds, model=m, kind=kind, d_pct=(100 * (g.test / d0 - 1)).mean(), p=wilcoxon(g.test - d0).pvalue,
                              better=int((g.test < d0).sum()), n=len(g)))
        for x, a in zip(block, holm([x["p"] for x in block])):
            x["p_holm"] = a; out.append(x)
pd.DataFrame(out).to_csv("tables/T_trainval_refit_summary.csv", index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))
