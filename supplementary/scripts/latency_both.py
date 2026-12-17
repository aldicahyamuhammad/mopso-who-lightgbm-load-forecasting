"""Single-thread prediction latency on one machine for both datasets (run with no other load).

Protocol as in the stored UCI measurement (authors' notebook cell 150): every model is fit with n_jobs=1 and
predicts the full test set; each model is timed in 8 repetitions within each of 5 interleaved rounds and the
median of the round medians is reported. Models: default, narrow and wide single-objective baselines, and
the accurate and compact points of MOPSO and MOPSO-WHO (ten seeds). Writes tables/new_runs/latency_both.csv.
"""
import ast, json, os, sys, time, platform
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_core import load_data, RES, REF, rmse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "new_runs")
KEYS = ["n_estimators", "learning_rate", "max_depth", "num_leaves", "subsample", "colsample_bytree", "min_child_samples"]
INT = {"n_estimators", "max_depth", "num_leaves", "min_child_samples"}
BASE = {"UCI": ("baselines.csv", "lgbm", "lgbm_wide"), "Electricity": ("baselines_electricity.csv", "lightgbm", "lightgbm_wide")}
rows = []
for ds in ("UCI", "Electricity"):
    d, TT, f, tr, va, te = load_data(ds)
    ref = REF["UCI"] if ds == "UCI" else json.load(open(f"{RES[ds]}/bounds.json"))["ref_rmse"]
    mk = lambda p, s: lgb.LGBMRegressor(**p, subsample_freq=1, random_state=s, verbose=-1, n_jobs=1).fit(tr[f], tr.y)
    M = [("default", "default", 0, lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=1).fit(tr[f], tr.y))]
    B = pd.read_csv(f"{RES[ds]}/{BASE[ds][0]}", float_precision="round_trip")
    for tag, name in (("narrow", BASE[ds][1]), ("wide", BASE[ds][2])):
        for _, r in B[B.model == name].iterrows():
            p = ast.literal_eval(r.params); p.pop("random_state", None); p.pop("verbose", None)
            M.append(("baseline", tag, int(r.seed), mk(p, int(r.seed))))
    for meth in ("seq", "mopso"):
        for s in range(1, 11):
            h = pd.read_csv(f"{RES[ds]}/final/{meth}_seed{s}.csv", float_precision="round_trip"); ok = h[h.rmse <= ref * 1.01]
            for kind, r in (("accurate", h.loc[h.rmse.idxmin()]), ("compact", ok.loc[ok.leaves.idxmin()] if len(ok) else None)):
                if r is None: continue
                M.append((meth, kind, s, mk({k: (int(r[k]) if k in INT else float(r[k])) for k in KEYS}, s)))
    X = te[f]; [m.predict(X) for *_, m in M]
    T = {i: [] for i in range(len(M))}
    for rnd in range(5):
        for i, (*_, m) in enumerate(M):
            ts = []
            for _ in range(8):
                t0 = time.perf_counter(); m.predict(X); ts.append((time.perf_counter() - t0) * 1000)
            T[i].append(float(np.median(ts)))
    for i, (a, b, s, m) in enumerate(M):
        rows.append(dict(dataset=ds, method=a, kind=b, seed=s, rows=len(X),
                         leaves=int(m.booster_.trees_to_dataframe().split_feature.isna().sum()),
                         kb=len(m.booster_.model_to_string()) / 1024, test=rmse(te.y, m.predict(X)), ms=float(np.median(T[i]))))
    print(ds, "done", flush=True)
R = pd.DataFrame(rows); R["machine"] = platform.processor() or platform.machine(); R.to_csv(f"{OUT}/latency_both.csv", index=False)
print(R.groupby(["dataset", "method", "kind"]).agg(leaves=("leaves", "median"), kb=("kb", "median"), ms=("ms", "median")).round(1).to_string())
