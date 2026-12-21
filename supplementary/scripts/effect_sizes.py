"""Matched-pairs rank-biserial correlations for the Wilcoxon signed-rank tests reported in the manuscript.

r = (T+ - T-) / (T+ + T-), where T+ and T- are the sums of the ranks of |d| over the positive and negative
nonzero differences d (zero differences dropped, as in the tests; tied |d| get average ranks). r lies in
[-1, 1]; |r| = 1 means that every seed moved in the same direction.

Inputs, all in tables/: per-seed fixed-box hypervolumes (hv_per_seed_*.csv), the stored test RMSE of every
operating point, baseline and default model (new_runs/extra_metrics.csv, column rmse_stored; the default model's
row holds its single fit in rmse), and the stored test tables (T_hv_pairwise_holm.csv, T_vs_default.csv,
T_vs_baselines.csv). Each recomputed p-value is checked against the stored test table before the effect size is
written. Run from the folder that holds tables/:  python -I scripts/effect_sizes.py
"""
import itertools, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon

TB = "tables"
EXTRA = os.environ.get("EXTRA_METRICS", f"{TB}/new_runs/extra_metrics.csv")
rd = lambda p: pd.read_csv(p, float_precision="round_trip")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
X = rd(EXTRA)
REF_TEST = {ds: float(X[(X.dataset == ds) & (X.model == "default")].rmse.iloc[0]) for ds in ("UCI", "Electricity")}
OP = X[X.kind.isin(["accurate", "compact"])].rename(columns={"model": "method", "rmse_stored": "test"})
SEL = {ds: OP[OP.dataset == ds][["kind", "method", "seed", "test"]] for ds in ("UCI", "Electricity")}
BASE = {"UCI": ("lgbm", "lgbm_wide"), "Electricity": ("lightgbm", "lightgbm_wide")}


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return float("nan"), 0
    r = rankdata(np.abs(d))
    tp, tm = r[d > 0].sum(), r[d < 0].sum()
    return float((tp - tm) / (tp + tm)), int(d.size)


def check(p_new, p_stored, what):
    if not np.isclose(p_new, p_stored, rtol=1e-9, atol=1e-12):
        raise SystemExit(f"p-value mismatch for {what}: recomputed {p_new}, stored {p_stored}")


# A. hypervolume in the fixed box on validation data, 15 pairs per dataset
P = rd(f"{TB}/T_hv_pairwise_holm.csv")
rows_hv = []
for ds in ("UCI", "Electricity"):
    W = rd(f"{TB}/hv_per_seed_{ds}.csv")
    W = W.set_index(W.columns[0])  # first column holds the seed
    for a, b in itertools.combinations(M, 2):
        d = (W[a] - W[b]).values
        st = P[(P.dataset == ds) & (P.a == a) & (P.b == b)].iloc[0]
        check(wilcoxon(W[a], W[b]).pvalue, st.p_raw, f"HV {ds} {a}-{b}")
        r, n = rank_biserial(d)
        rows_hv.append(dict(dataset=ds, a=a, b=b, n_nonzero=n, r_rb=r, p_raw=st.p_raw, p_holm=st.p_holm))
HVE = pd.DataFrame(rows_hv)

# B. operating points against the default model (one-sample tests on per-seed differences)
VD = rd(f"{TB}/T_vs_default.csv")
rows_op = []
for ds in ("UCI", "Electricity"):
    S = SEL[ds]
    for (kind, m), g in S.groupby(["kind", "method"]):
        d = g.test.values - REF_TEST[ds]
        st = VD[(VD.dataset == ds) & (VD.kind == kind) & (VD.method == m)].iloc[0]
        check(wilcoxon(d).pvalue, st.p_raw, f"default {ds} {kind} {m}")
        r, n = rank_biserial(d)
        rows_op.append(dict(dataset=ds, kind=kind, method=m, comparison="default", n_nonzero=n, r_rb=r,
                            p_raw=st.p_raw, p_holm=st.p_holm))

# C. operating points against the narrow and wide single-objective baselines (paired by seed)
VB = rd(f"{TB}/T_vs_baselines.csv")
for ds in ("UCI", "Electricity"):
    S = SEL[ds]
    for tag, bm in (("narrow", BASE[ds][0]), ("wide", BASE[ds][1])):
        bb = X[(X.dataset == ds) & (X.model == bm)].rename(columns={"rmse_stored": "test"}).set_index("seed").sort_index()
        for (kind, m), g in S.groupby(["kind", "method"]):
            g = g.set_index("seed").sort_index(); bt = bb.test.reindex(g.index)
            rel = (100 * (g.test - bt) / bt).values
            st = VB[(VB.dataset == ds) & (VB.baseline == tag) & (VB.kind == kind) & (VB.method == m)].iloc[0]
            check(wilcoxon(rel).pvalue, st.p_raw, f"{tag} {ds} {kind} {m}")
            r, n = rank_biserial(rel)
            rows_op.append(dict(dataset=ds, kind=kind, method=m, comparison=tag, n_nonzero=n, r_rb=r,
                                p_raw=st.p_raw, p_holm=st.p_holm))
OPE = pd.DataFrame(rows_op)

HVE.to_csv(f"{TB}/T_effect_sizes_hv.csv", index=False)
OPE.to_csv(f"{TB}/T_effect_sizes_operating_points.csv", index=False)
print("pairs checked:", len(HVE), "| operating-point tests checked:", len(OPE), "| all p-values reproduced")
