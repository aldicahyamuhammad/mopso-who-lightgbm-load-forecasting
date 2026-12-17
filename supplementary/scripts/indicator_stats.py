"""Statistics for the additional front indicators (writes tables/T_indicators_summary.csv and T_indicators_pairs.csv)."""
import itertools, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
TB = "tables"
I = pd.read_csv(f"{TB}/new_runs/indicators.csv", float_precision="round_trip")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
summ, pairs = [], []
for ds in ("UCI", "Electricity"):
    for split, col, better in (("test", "hv_box", "high"), ("val", "hv_union", "high"), ("test", "hv_union", "high"), ("val", "igd_plus", "low"), ("test", "igd_plus", "low")):
        P = I[(I.dataset == ds) & (I.split == split)].pivot(index="seed", columns="method", values=col)[M]
        rk = pd.DataFrame(rankdata(-P.values if better == "high" else P.values, axis=1), columns=M).mean()
        fr = friedmanchisquare(*[P[m] for m in M])
        for m in M:
            summ.append(dict(dataset=ds, split=split, indicator=col, method=m, mean=P[m].mean(), sd=P[m].std(ddof=1), rank=rk[m], friedman_chi2=fr.statistic, friedman_p=fr.pvalue))
        pr = list(itertools.combinations(M, 2))
        pv = [wilcoxon(P[a], P[b]).pvalue if (P[a] - P[b]).abs().sum() > 0 else 1.0 for a, b in pr]
        for (a, b), p, ph in zip(pr, pv, holm(pv)):
            wins = int(((P[a] > P[b]) if better == "high" else (P[a] < P[b])).sum())
            pairs.append(dict(dataset=ds, split=split, indicator=col, a=a, b=b, a_wins=wins, p_raw=p, p_holm=ph))
S = pd.DataFrame(summ); S.to_csv(f"{TB}/T_indicators_summary.csv", index=False)
Q = pd.DataFrame(pairs); Q.to_csv(f"{TB}/T_indicators_pairs.csv", index=False)
for (ds, sp, ind), g in S.groupby(["dataset", "split", "indicator"], sort=False):
    print(f"{ds} {sp} {ind}: Friedman chi2={g.friedman_chi2.iloc[0]:.1f} p={g.friedman_p.iloc[0]:.2g} |", " ".join(f"{m}:{x:.3f}({r:.1f})" for m, x, r in zip(g.method, g["mean"], g["rank"])))
    q = Q[(Q.dataset == ds) & (Q.split == sp) & (Q.indicator == ind) & ((Q.a == "optuna") | (Q.b == "optuna"))]
    print("   optuna pairs:", "; ".join(f"{r.a}-{r.b} w{r.a_wins} p{r.p_holm:.3f}" for r in q.itertuples()))
    q = Q[(Q.dataset == ds) & (Q.split == sp) & (Q.indicator == ind) & (((Q.a == "random") & Q.b.isin(["mopso", "who", "seq"])) | ((Q.a == "mopso") & (Q.b == "seq")))]
    print("   rs/swarm:", "; ".join(f"{r.a}-{r.b} w{r.a_wins} p{r.p_holm:.3f}" for r in q.itertuples()))
