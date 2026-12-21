"""Bootstrap comparisons of TreeSHAP rank agreement (Spearman rho with the default model's importance vector).

1. For each dataset, kind of operating point (accurate, compact) and optimizer, and for all six optimizers pooled:
   the difference between the mean rho of the tuned models and the mean rho of each accuracy-only LightGBM baseline
   (narrow, wide), with a 95% percentile bootstrap CI (10,000 resamples of the models within each group, drawn
   independently; numpy default_rng seeded with the row number of the output table).
2. For the MOPSO-WHO points: the agreement of the configurations refit with three other seeds with their original fits
   (mean over the three refits of each configuration) minus the agreement of the original fits with the default model,
   paired by configuration, with a 95% percentile bootstrap CI (10,000 resamples of the ten configurations; seed
   100 + row number). Positive values mean that a new seed moved the explanation less than tuning did.

Input: tables/T_shap_controls.csv (written by shap_controls_stats.py). Run from the folder that holds tables/:
    python -I scripts/shap_agreement_differences.py
Outputs: tables/T_shap_rho_differences.csv, tables/T_shap_reseed_vs_tuning.csv
"""
import numpy as np, pandas as pd

TB = "tables"
B = 10000
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
C = pd.read_csv(f"{TB}/T_shap_controls.csv", float_precision="round_trip")


def boot_diff(a, b, seed):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


rows = []
for ds in ("UCI", "Electricity"):
    ctl = {c: C[(C.dataset == ds) & (C.group == c)].rho.values for c in ("narrow", "wide")}
    for kind in ("accurate", "compact"):
        for m in M + ["all"]:
            sel = C.group.str.startswith("tuned_") if m == "all" else (C.group == f"tuned_{m}")
            t = C[(C.dataset == ds) & sel & (C.kind == kind)].rho.values
            for c in ("narrow", "wide"):
                d, lo, hi = boot_diff(t, ctl[c], seed=len(rows))
                rows.append(dict(dataset=ds, kind=kind, method=m, control=c, n_tuned=len(t), n_control=len(ctl[c]),
                                 rho_tuned=t.mean(), rho_control=ctl[c].mean(), diff=d, ci_lo=lo, ci_hi=hi,
                                 excludes_zero=bool(hi < 0 or lo > 0)))
D = pd.DataFrame(rows)

rs = []
for ds in ("UCI", "Electricity"):
    for kind in ("accurate", "compact"):
        r = C[(C.dataset == ds) & (C.group == "reseed") & (C.kind == kind)]
        t = C[(C.dataset == ds) & (C.group == "tuned_seq") & (C.kind == kind)].set_index("seed").rho
        g = r.groupby("base_seed").rho_orig.mean()
        common = g.index.intersection(t.index)
        d = (g.loc[common] - t.loc[common]).values
        rng = np.random.default_rng(100 + len(rs))
        bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
        rs.append(dict(dataset=ds, kind=kind, n_configs=len(common), n_refits=len(r),
                       rho_refit_vs_original=r.rho_orig.mean(), rho_tuned_vs_default=t.mean(),
                       seed_distance=1 - r.rho_orig.mean(), tuning_distance=1 - t.mean(),
                       distance_ratio=(1 - r.rho_orig.mean()) / (1 - t.mean()),
                       diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(rs)

D.to_csv(f"{TB}/T_shap_rho_differences.csv", index=False)
R.to_csv(f"{TB}/T_shap_reseed_vs_tuning.csv", index=False)
print("differences:", len(D), "| CIs excluding zero:", int(D.excludes_zero.sum()), "| reseed comparisons:", len(R))
