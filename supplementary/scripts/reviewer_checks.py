"""Additional analyses requested in the internal review of 12 Dec 2026 (Tier B), all on stored data.

Parts (run as: python reviewer_checks.py part1,part2,...):
  testfront  Refit every validation-nondominated configuration of every run (6 optimizers x 10 seeds x 2
             datasets) on the training period, check the refit against the stored validation RMSE, and
             score it on the test period. Output: new_runs/testfront_refits.csv.
  indicators Hypervolume in the fixed box on test data, and union-normalized hypervolume, IGD+ and the
             additive epsilon indicator on validation and test data. Output: new_runs/indicators.csv.
  byteshv    Fixed-box hypervolume with the stored model size (KB) in place of the leaf count.
             Output: new_runs/hv_bytes.csv.
  controls   TreeSHAP of the narrow and wide single-objective LightGBM baselines and of the MOPSO-WHO
             operating points refit with three other seeds. Output: new_runs/shap_controls.csv.
  trainval   Refit of the default model, the LightGBM baselines and all operating points on training plus
             validation data, scored on the test period. Output: new_runs/trainval_refit.csv.
  catboost   MAE and MAPE of the wide CatBoost models on UCI (stored in results/catboost_uci_max1000.csv).
             Output: new_runs/catboost_uci_wide_metrics.csv.
All CSV files are read with float_precision="round_trip", which reproduces the stored values.
"""
import ast, json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_core import load_data, RES, REF, rmse, hv_box, _hv2d, L0
from shap_rolling_truncation import picks, params, contrib, METHODS, SEEDS, KEYS, INT

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "new_runs")
RT = dict(float_precision="round_trip")


def arch(ds, meth, s):
    return pd.read_csv(f"{RES[ds]}/final/{meth}_seed{s}.csv", **RT)


def nondom(F):
    F = np.asarray(F, float); keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i] and (np.all(F <= F[i], 1) & np.any(F < F[i], 1)).any():
            keep[i] = False
    return keep


def default_model(tr, f, rs=42, nj=1):
    return lgb.LGBMRegressor(random_state=rs, verbose=-1, n_jobs=nj).fit(tr[f], tr.y)


def testfront():
    rows = []
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        for meth in METHODS:
            t0 = time.time()
            for s in SEEDS:
                h = arch(ds, meth, s).drop_duplicates(subset=["rmse", "leaves"]).reset_index(drop=True)
                nd = h[nondom(h[["rmse", "leaves"]].values)]
                for _, r in nd.iterrows():
                    m = lgb.LGBMRegressor(**params(r), subsample_freq=1, random_state=s, verbose=-1, n_jobs=2).fit(tr[f], tr.y)
                    rows.append(dict(dataset=ds, method=meth, seed=s, leaves=int(r.leaves), val_stored=float(r.rmse),
                                     val_refit=rmse(va.y, m.predict(va[f])), test=rmse(te.y, m.predict(te[f]))))
            print(ds, meth, "done", round(time.time() - t0), "s", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/testfront_refits.csv", index=False)
    D = pd.DataFrame(rows)
    print("max |val refit - stored|:", float((D.val_refit - D.val_stored).abs().max()), flush=True)


def igd_plus(A, R):
    d = np.sqrt((np.clip(A[None, :, :] - R[:, None, :], 0, None) ** 2).sum(2))
    return float(d.min(1).mean())


def eps_add(A, R):
    return float((A[None, :, :] - R[:, None, :]).max(2).min(1).max())


def hv_norm(A, ref=1.1):
    A = A[np.all(A < ref, 1)] / ref          # scale so that the reference point is (1, 1)
    return _hv2d(A) * ref * ref


def indicators():
    T = pd.read_csv(f"{OUT}/testfront_refits.csv", **RT)
    rows = []
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        rtest = rmse(te.y, default_model(tr, f).predict(te[f]))
        # validation: all evaluated points; test: the refit validation-front members
        V = {(m, s): arch(ds, m, s)[["rmse", "leaves"]].values.astype(float) for m in METHODS for s in SEEDS}
        Q = {(m, s): g[["test", "leaves"]].values.astype(float) for (m, s), g in T[T.dataset == ds].groupby(["method", "seed"])}
        for split, P in (("val", V), ("test", Q)):
            tf = lambda X: np.c_[X[:, 0], np.log10(X[:, 1])]
            U = np.vstack([tf(x) for x in P.values()]); U = U[nondom(U)]
            ideal, nadir = U.min(0), U.max(0)
            nz = lambda X: (tf(X) - ideal) / (nadir - ideal)
            R = nz(np.c_[U[:, 0], 10 ** U[:, 1]])
            for (m, s), X in P.items():
                A = nz(X); A = A[nondom(A)]
                r = dict(dataset=ds, split=split, method=m, seed=s, hv_union=hv_norm(A), igd_plus=igd_plus(A, R), eps_add=eps_add(A, R))
                if split == "test":
                    r["hv_box"] = hv_box(X[:, 0], X[:, 1], rtest)
                rows.append(r)
        print(ds, "default test RMSE", rtest, "union front size val/test", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/indicators.csv", index=False)


def byteshv():
    rows = []
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        K0 = len(default_model(tr, f).booster_.model_to_string()) / 1024
        ref = REF["UCI"] if ds == "UCI" else json.load(open(f"{RES[ds]}/bounds.json"))["ref_rmse"]
        lo, hi = np.log10(K0 * 100 / L0), np.log10(2 * K0)   # mirrors the 100 to 6,200 leaf range
        for m in METHODS:
            for s in SEEDS:
                h = arch(ds, m, s)
                u1 = (h.rmse.values - 0.90 * ref) / (0.15 * ref); u2 = (np.log10(h.size_kb.values) - lo) / (hi - lo)
                P = np.c_[np.clip(u1, 0, None), np.clip(u2, 0, None)]; P = P[np.all(P < 1, 1)]
                rows.append(dict(dataset=ds, method=m, seed=s, K0=K0, hv_bytes=_hv2d(P), hv_leaves=hv_box(h.rmse, h.leaves, ref)))
    pd.DataFrame(rows).to_csv(f"{OUT}/hv_bytes.csv", index=False)


def baseline_sets(ds):
    if ds == "UCI":
        B = pd.read_csv(f"{RES[ds]}/baselines.csv", **RT); names = {"lgbm": "narrow", "lgbm_wide": "wide"}
    else:
        B = pd.read_csv(f"{RES[ds]}/baselines_electricity.csv", **RT); names = {"lightgbm": "narrow", "lightgbm_wide": "wide"}
    out = []
    for name, kind in names.items():
        for _, r in B[B.model == name].sort_values("seed").iterrows():
            P = {k: v for k, v in ast.literal_eval(r.params).items() if k not in ("random_state", "verbose", "n_jobs")}
            out.append((kind, int(r.seed), P, float(r.test)))
    return out


def controls():
    rows, imp = [], []
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        Xs = te[f].sample(1000, random_state=0)
        I0 = np.abs(contrib(default_model(tr, f), Xs)[0]).mean(0)
        imp.append(dict(dataset=ds, group="default", seed=-1, base_seed=-1, kind="default", **dict(zip(f, I0))))
        for kind, s, P, stored in baseline_sets(ds):
            m = lgb.LGBMRegressor(**P, subsample_freq=1, random_state=s, verbose=-1, n_jobs=2).fit(tr[f], tr.y)
            I = np.abs(contrib(m, Xs)[0]).mean(0)
            imp.append(dict(dataset=ds, group="baseline", seed=s, base_seed=s, kind=kind, test=rmse(te.y, m.predict(te[f])), test_stored=stored, **dict(zip(f, I))))
        for s in SEEDS:
            for kind, r in picks(ds, "seq", s):
                for j in (1, 2, 3):
                    m = lgb.LGBMRegressor(**params(r), subsample_freq=1, random_state=s + 1000 * j, verbose=-1, n_jobs=2).fit(tr[f], tr.y)
                    I = np.abs(contrib(m, Xs)[0]).mean(0)
                    imp.append(dict(dataset=ds, group="reseed", seed=s + 1000 * j, base_seed=s, kind=kind, test=rmse(te.y, m.predict(te[f])), **dict(zip(f, I))))
        print(ds, "controls done", flush=True)
        pd.DataFrame(imp).to_csv(f"{OUT}/shap_controls_importance.csv", index=False)


def trainval():
    rows = []
    for ds in ("UCI", "Electricity"):
        d, TT, f, tr, va, te = load_data(ds)
        tv = pd.concat([tr, va])
        base = rmse(te.y, default_model(tv, f, nj=2).predict(te[f]))
        rows.append(dict(dataset=ds, model="default", kind="default", seed=-1, test=base))
        for kind, s, P, stored in baseline_sets(ds):
            m = lgb.LGBMRegressor(**P, subsample_freq=1, random_state=s, verbose=-1, n_jobs=2).fit(tv[f], tv.y)
            rows.append(dict(dataset=ds, model="lightgbm", kind=kind, seed=s, test=rmse(te.y, m.predict(te[f]))))
        for meth in METHODS:
            for s in SEEDS:
                for kind, r in picks(ds, meth, s):
                    m = lgb.LGBMRegressor(**params(r), subsample_freq=1, random_state=s, verbose=-1, n_jobs=2).fit(tv[f], tv.y)
                    rows.append(dict(dataset=ds, model=meth, kind=kind, seed=s, test=rmse(te.y, m.predict(te[f]))))
        print(ds, "trainval done", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/trainval_refit.csv", index=False)


def catboost():
    from catboost import CatBoostRegressor
    d, TT, f, tr, va, te = load_data("UCI")
    C = pd.read_csv(f"{RES['UCI']}/catboost_uci_max1000.csv", **RT)
    rows = []
    for _, r in C.sort_values("seed").iterrows():
        P = json.loads(r.params)
        m = CatBoostRegressor(**P, random_seed=int(r.seed), loss_function="RMSE", bootstrap_type="MVS", verbose=0,
                              thread_count=-1, allow_writing_files=False).fit(tr[f], tr.y)
        p = m.predict(te[f]); y = te.y.values
        rows.append(dict(seed=int(r.seed), val=rmse(va.y, m.predict(va[f])), val_stored=float(r.val), test=rmse(y, p), test_stored=float(r.test),
                         mae=float(np.mean(np.abs(y - p))), mape=float(100 * np.mean(np.abs(y - p) / np.abs(y))),
                         trees=int(m.tree_count_), depth=int(P["depth"]), leaves_nominal=int(m.tree_count_) * 2 ** int(P["depth"])))
    pd.DataFrame(rows).to_csv(f"{OUT}/catboost_uci_wide_metrics.csv", index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    for p in sys.argv[1].split(","):
        t = time.time(); globals()[p](); print(p, "finished in", round(time.time() - t), "s", flush=True)
