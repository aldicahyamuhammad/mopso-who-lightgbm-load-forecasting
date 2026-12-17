"""Summaries and tests for the extra searches (run_extra_searches.py).

Writes tables/T_variant_hv.csv, T_variant_tests.csv, T_budget300_hv.csv, T_budget300_tests.csv,
T_budget300_convergence.csv. HV is the fixed-box hypervolume of the manuscript (hpo_core.hv_box).
Paired two-sided exact Wilcoxon signed-rank tests over seeds 1-10 with Holm correction within each family.
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_core import hv_box, RES, REF

HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(HERE, "..", "tables", "new_runs", "searches")
TB = os.path.join(HERE, "..", "tables")
KEYS = ["n_estimators", "learning_rate", "max_depth", "num_leaves", "subsample", "colsample_bytree", "min_child_samples"]
SEEDS = list(range(1, 11))


def ref_of(ds):
    return REF["UCI"] if ds == "UCI" else json.load(open(f"{RES[ds]}/bounds.json"))["ref_rmse"]


def load(ds, name, s):
    if name in ("random", "optuna", "nsga2", "mopso", "who", "seq"):
        return pd.read_csv(f"{RES[ds]}/final/{name}_seed{s}.csv", float_precision="round_trip")
    f = f"{SR}/{ds}_{name}_seed{s}.csv"
    return pd.read_csv(f, float_precision="round_trip") if os.path.exists(f) else None


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def summary(ds, names, n_first=None):
    r = ref_of(ds); rows = []
    for nm in names:
        for s in SEEDS:
            h = load(ds, nm, s)
            if h is None:
                continue
            if n_first:
                h = h.iloc[:n_first]
            ok = h[h.rmse <= 1.01 * r]
            rows.append(dict(dataset=ds, method=nm, seed=s, n=len(h), hv=hv_box(h.rmse, h.leaves, r),
                             unique=h.drop_duplicates(subset=KEYS).shape[0], best_val=float(h.rmse.min()),
                             cmp_leaves=float(ok.leaves.min()) if len(ok) else np.nan))
    return pd.DataFrame(rows)


def pair_tests(D, pairs, family):
    out = []
    for a, b in pairs:
        x = D[D.method == a].set_index("seed").hv; y = D[D.method == b].set_index("seed").hv
        idx = x.index.intersection(y.index)
        if len(idx) < 10:
            continue
        d = x[idx] - y[idx]
        p = wilcoxon(x[idx], y[idx], alternative="two-sided", method="exact").pvalue if (d != 0).any() else 1.0
        out.append(dict(family=family, a=a, b=b, median_diff=float(np.median(d)), a_wins=int((d > 0).sum()), p_raw=float(p)))
    T = pd.DataFrame(out)
    if len(T):
        T["p_holm"] = holm(T.p_raw)
    return T


if __name__ == "__main__":
    # --- D: variants at 100 evaluations
    V, VT = [], []
    for ds in ("Electricity", "UCI"):
        D = summary(ds, ["seq", "seq_arch", "seq_dup", "seq_ap", "mopso", "optuna"])
        if D.empty:
            continue
        V.append(D)
        VT.append(pair_tests(D, [("seq_arch", "seq"), ("seq_dup", "seq"), ("seq_ap", "seq")], f"{ds}: variant vs MOPSO-WHO"))
        VT.append(pair_tests(D, [("seq_ap", "mopso"), ("seq_ap", "optuna")], f"{ds}: archive+dedup vs others"))
    if V:
        V = pd.concat(V); V.to_csv(f"{TB}/T_variant_hv.csv", index=False)
        pd.concat(VT).to_csv(f"{TB}/T_variant_tests.csv", index=False)
        print(V.groupby(["dataset", "method"]).agg(n_seeds=("hv", "size"), hv_med=("hv", "median"), hv_mean=("hv", "mean"),
                                                   uniq_med=("unique", "median"), best_val_med=("best_val", "median"),
                                                   cmp_leaves_med=("cmp_leaves", "median")).round(4).to_string())
        print(pd.concat(VT).round(4).to_string(index=False))
    # --- C: budget 300
    B, BT, CV = [], [], []
    for ds, names in (("Electricity", ["optuna300", "nsga2300", "mopso300", "seq300"]),):
        D300 = summary(ds, names)
        if D300.empty:
            continue
        D100 = summary(ds, names, n_first=100).assign(budget="first 100 of 300")
        D300 = D300.assign(budget="300")
        B += [D300, D100]
        for nm in names:
            for s in SEEDS:
                h = load(ds, nm, s)
                if h is None:
                    continue
                for n in range(10, len(h) + 1, 10):
                    CV.append(dict(dataset=ds, method=nm, seed=s, evals=n, hv=hv_box(h.rmse.iloc[:n], h.leaves.iloc[:n], ref_of(ds))))
        full = D300.groupby("method").seed.nunique()
        done = [m for m in names if full.get(m, 0) == 10]
        if len(done) >= 2:
            BT.append(pair_tests(D300, list(itertools.combinations(done, 2)), f"{ds}: 300 evaluations"))
            if len(done) >= 3:
                W = D300[D300.method.isin(done)].pivot(index="seed", columns="method", values="hv")[done]
                fr = friedmanchisquare(*[W[c] for c in done])
                ranks = pd.DataFrame(np.vstack([rankdata(-W.loc[s].values) for s in W.index]), columns=done).mean()
                print(ds, "Friedman chi2 =", round(fr.statistic, 2), "p =", f"{fr.pvalue:.4g}", "| mean ranks:", ranks.round(2).to_dict())
    if B:
        B = pd.concat(B); B.to_csv(f"{TB}/T_budget300_hv.csv", index=False)
        pd.DataFrame(CV).groupby(["dataset", "method", "evals"]).hv.agg(["mean", "sem", "median"]).reset_index().to_csv(f"{TB}/T_budget300_convergence.csv", index=False)
        print(B.groupby(["dataset", "budget", "method"]).agg(n_seeds=("hv", "size"), hv_med=("hv", "median"), hv_mean=("hv", "mean"),
                                                             uniq_med=("unique", "median"), best_val_med=("best_val", "median"),
                                                             cmp_leaves_med=("cmp_leaves", "median")).round(4).to_string())
        if BT:
            T = pd.concat(BT); T.to_csv(f"{TB}/T_budget300_tests.csv", index=False); print(T.round(4).to_string(index=False))
