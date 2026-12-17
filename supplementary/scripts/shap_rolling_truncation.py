"""TreeSHAP for both datasets and all six optimizers, Electricity rolling origin, Electricity truncation.

TreeSHAP: LightGBM's built-in path-dependent TreeSHAP (predict(pred_contrib=True)), which is what the
stored analyses used (shap.TreeExplainer gives the same values for LightGBM without background data).
Rows: the same 1,000 test rows as before (te.sample(1000, random_state=0)). Models: the default model
(random_state=42) and, for each optimizer and seed, the accurate point (lowest validation RMSE in the
100-evaluation archive) and the compact point (fewest leaves within 1% of the default validation RMSE),
refit with random_state=seed and n_jobs=1 as in the stored analyses.
Outputs (tables/new_runs/): shap_importance_all.csv, shap_rows_seq.npz, shap_check.json,
rolling_origin_electricity.csv, truncation_electricity.csv.
"""
import ast, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_core import load_data, RES, REF, rmse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "new_runs")
KEYS = ["n_estimators", "learning_rate", "max_depth", "num_leaves", "subsample", "colsample_bytree", "min_child_samples"]
INT = {"n_estimators", "max_depth", "num_leaves", "min_child_samples"}
METHODS = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
SEEDS = range(1, 11)


def ref_of(ds):
    return REF["UCI"] if ds == "UCI" else json.load(open(f"{RES[ds]}/bounds.json"))["ref_rmse"]


def picks(ds, meth, s):
    h = pd.read_csv(f"{RES[ds]}/final/{meth}_seed{s}.csv", float_precision="round_trip")
    ok = h[h.rmse <= ref_of(ds) * 1.01]
    out = [("accurate", h.loc[h.rmse.idxmin()])]
    if len(ok):
        out.append(("compact", ok.loc[ok.leaves.idxmin()]))
    return out


def params(r):
    return {k: (int(r[k]) if k in INT else float(r[k])) for k in KEYS}


def contrib(m, X):
    c = m.predict(X, pred_contrib=True)
    return c[:, :-1], c[:, -1], float(np.abs(c.sum(1) - m.predict(X)).max())


def shap_part():
    rows, arrays, check = [], {}, {}
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        Xs = te[f].sample(1000, random_state=0)
        arrays[f"{ds}_X"] = Xs.values; arrays[f"{ds}_y"] = te.loc[Xs.index, "y"].values
        arrays[f"{ds}_features"] = np.array(f)
        sel = pd.read_csv(f"{RES[ds]}/selected_test.csv", float_precision="round_trip")
        m0 = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=1).fit(tr[f], tr.y)
        phi, base, err = contrib(m0, Xs); maxerr = err
        arrays[f"{ds}_default"] = phi; arrays[f"{ds}_default_base"] = np.array([base[0]])
        rows += [dict(dataset=ds, method="default", kind="default", seed=-1, feature=k, v=v) for k, v in zip(f, np.abs(phi).mean(0))]
        dtest = []
        for meth in METHODS:
            for s in SEEDS:
                for kind, r in picks(ds, meth, s):
                    m = lgb.LGBMRegressor(**params(r), subsample_freq=1, random_state=s, verbose=-1, n_jobs=1).fit(tr[f], tr.y)
                    st = sel[(sel.method == meth) & (sel.seed == s) & (sel.kind == kind)].test
                    if len(st):
                        dtest.append(abs(rmse(te.y, m.predict(te[f])) - float(st.iloc[0])))
                    phi, base, err = contrib(m, Xs); maxerr = max(maxerr, err)
                    rows += [dict(dataset=ds, method=meth, kind=kind, seed=s, feature=k, v=v) for k, v in zip(f, np.abs(phi).mean(0))]
                    if meth == "seq":
                        arrays[f"{ds}_seq_{kind}_{s}"] = phi
        check[ds] = dict(max_abs_test_rmse_diff_vs_stored=float(max(dtest)), max_additivity_error=maxerr)
        print(ds, check[ds], flush=True)
    L = pd.DataFrame(rows); L.to_csv(f"{OUT}/shap_importance_all.csv", index=False)
    np.savez_compressed(f"{OUT}/shap_rows_seq.npz", **arrays)
    json.dump(check, open(f"{OUT}/shap_check.json", "w"), indent=1)


def rolling_part():
    ds = "Electricity"; d, TT, f, tr, va, te = load_data(ds)
    n = len(d); b0 = int(n * 0.78); ed = np.linspace(0, n - b0, 5).astype(int)
    folds = [(d.iloc[:b0 + ed[i]], d.iloc[b0 + ed[i]: b0 + ed[i + 1]]) for i in range(4)]
    B = pd.read_csv(f"{RES[ds]}/baselines_electricity.csv", float_precision="round_trip"); B = B[B.model == "lightgbm_wide"]
    rows = []
    for k, (ftr, fte) in enumerate(folds, 1):
        for s in SEEDS:
            base = rmse(fte.y, lgb.LGBMRegressor(random_state=s, verbose=-1, n_jobs=-1).fit(ftr[f], ftr.y).predict(fte[f]))
            w = ast.literal_eval(B[B.seed == s].params.iloc[0])
            rw = rmse(fte.y, lgb.LGBMRegressor(**w, subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1).fit(ftr[f], ftr.y).predict(fte[f]))
            rows.append(dict(fold=k, n_train=len(ftr), n_test=len(fte), kind="wide", method="lightgbm_wide", seed=s, d_pct=100 * (rw / base - 1)))
            for meth in METHODS:
                for kind, r in picks(ds, meth, s):
                    m = lgb.LGBMRegressor(**params(r), subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1).fit(ftr[f], ftr.y)
                    rows.append(dict(fold=k, n_train=len(ftr), n_test=len(fte), kind=kind, method=meth, seed=s,
                                     d_pct=100 * (rmse(fte.y, m.predict(fte[f])) / base - 1)))
        print("rolling fold", k, "done", len(ftr), len(fte), flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/rolling_origin_electricity.csv", index=False)


def truncation_part():
    ds = "Electricity"; d, TT, f, tr, va, te = load_data(ds)
    B = pd.read_csv(f"{RES[ds]}/baselines_electricity.csv", float_precision="round_trip"); B = B[B.model == "lightgbm_wide"]
    FR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]; out = []
    for _, r in B.sort_values("seed").iterrows():
        p = ast.literal_eval(r.params); p.pop("random_state", None); p.pop("verbose", None)
        m = lgb.LGBMRegressor(**p, subsample_freq=1, random_state=int(r.seed), verbose=-1, n_jobs=1).fit(tr[f], tr.y)
        info = m.booster_.dump_model()["tree_info"]; nt = len(info)
        for fr in FR:
            k = max(1, int(round(fr * nt)))
            out.append(dict(seed=int(r.seed), frac=fr, k=k, leaves=sum(t["num_leaves"] for t in info[:k]),
                            val=rmse(va.y, m.predict(va[f], num_iteration=k)), test=rmse(te.y, m.predict(te[f], num_iteration=k)),
                            dval_full=abs(rmse(va.y, m.predict(va[f])) - r.val), dtest_full=abs(rmse(te.y, m.predict(te[f])) - r.test)))
    pd.DataFrame(out).to_csv(f"{OUT}/truncation_electricity.csv", index=False)
    print("truncation done", flush=True)


if __name__ == "__main__":
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["shap", "rolling", "truncation"]
    for p in parts:
        {"shap": shap_part, "rolling": rolling_part, "truncation": truncation_part}[p]()
