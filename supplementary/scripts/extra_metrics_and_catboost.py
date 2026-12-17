"""MAE/MAPE of every refit model and matched-space XGBoost/CatBoost on Electricity.

Part 1 refits, for both datasets, the default LightGBM, the stored accurate and compact
operating points of the six optimizers (selection rule of the original notebooks), and the
tuned reference models, then records test RMSE (checked against the stored value), MAE and MAPE.
Part 2 tunes CatBoost and XGBoost on Electricity with the UCI search spaces (Optuna TPE,
100 trials, seeds 1-10), so that both datasets use identical spaces capped at 300 trees.
Inputs: the stored notebook outputs in mopso_revisi (results/, results_electricity_31feat/, data/).
"""
import ast, json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb, optuna
from catboost import CatBoostRegressor

ROOT = os.environ.get("MOPSO_ROOT", "/home/claude/work/mopso/mopso_revisi")
OUT = os.environ.get("OUT_DIR", "new_runs")
os.makedirs(OUT, exist_ok=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
optuna.logging.set_verbosity(optuna.logging.WARNING)
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
mae = lambda y, p: float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
mape = lambda y, p: float(100 * np.mean(np.abs(np.asarray(y) - np.asarray(p)) / np.abs(np.asarray(y))))
INT = {"n_estimators", "max_depth", "num_leaves", "min_child_samples"}
KEYS = ["n_estimators", "learning_rate", "max_depth", "num_leaves", "subsample", "colsample_bytree", "min_child_samples"]


def load(ds):
    if ds == "UCI":
        d = pd.read_csv(f"{ROOT}/data/hourly_features.csv", index_col=0, float_precision="round_trip")
        TT = [c for c in d.columns if "tgt" in c.lower()][0]; d[TT] = pd.to_datetime(d[TT])
        f = [c for c in d.columns if c not in ("y", TT)]
        tr, va, te = d[d[TT] < "2009-07-01"], d[(d[TT] >= "2009-07-01") & (d[TT] < "2010-01-01")], d[d[TT] >= "2010-01-01"]
    else:
        d = pd.read_csv(f"{ROOT}/results_electricity_31feat/features_electricity.csv", float_precision="round_trip")
        TT = [c for c in d.columns if "tgt" in c.lower()][0]
        f = [c for c in d.columns if c not in ("y", TT)]
        n = len(d); a, b = int(n * 0.65), int(n * 0.78); tr, va, te = d.iloc[:a], d.iloc[a:b], d.iloc[b:]
    return tr[f], tr["y"], va[f], va["y"], te[f], te["y"]


RES = {"UCI": f"{ROOT}/results", "Electricity": f"{ROOT}/results_electricity_31feat"}
REF = {"UCI": 0.4565130704546314, "Electricity": json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_rmse"]}


def part1():
    rows = []
    for ds in ("UCI", "Electricity"):
        Xtr, ytr, Xva, yva, Xte, yte = load(ds)
        print(ds, "min |y| test", float(np.abs(yte).min()), flush=True)
        def rec(model, kind, seed, stored, p, extra=None):
            r = dict(dataset=ds, model=model, kind=kind, seed=seed, rmse_stored=stored, rmse=rmse(yte, p), mae=mae(yte, p), mape=mape(yte, p))
            r.update(extra or {}); rows.append(r)
        m0 = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1).fit(Xtr, ytr)
        rec("default", "", 0, np.nan, m0.predict(Xte))
        ST = pd.read_csv(f"{RES[ds]}/selected_test.csv", float_precision="round_trip")
        for meth in ["random", "optuna", "nsga2", "mopso", "who", "seq"]:
            for s in range(1, 11):
                h = pd.read_csv(f"{RES[ds]}/final/{meth}_seed{s}.csv", float_precision="round_trip")
                ok = h[h["rmse"] <= REF[ds] * 1.01]
                picks = [("accurate", h.loc[h["rmse"].idxmin()])]
                if len(ok): picks.append(("compact", ok.loc[ok["leaves"].idxmin()]))
                for kind, r in picks:
                    q = {k: (int(r[k]) if k in INT else float(r[k])) for k in KEYS}
                    m = lgb.LGBMRegressor(**q, subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1).fit(Xtr, ytr)
                    st = ST[(ST.method == meth) & (ST.seed == s) & (ST.kind == kind)].test
                    rec(meth, kind, s, float(st.iloc[0]) if len(st) else np.nan, m.predict(Xte))
            print(ds, meth, "done", flush=True)
        if ds == "UCI":
            B = pd.read_csv(f"{RES[ds]}/baselines.csv", float_precision="round_trip")
            makers = {"lgbm": lambda s, P: lgb.LGBMRegressor(random_state=s, n_jobs=1, verbose=-1, subsample_freq=1, **P),
                      "lgbm_wide": lambda s, P: lgb.LGBMRegressor(**P, subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1),
                      "xgb": lambda s, P: xgb.XGBRegressor(random_state=s, n_jobs=1, tree_method="hist", **P),
                      "catboost": lambda s, P: CatBoostRegressor(random_seed=s, thread_count=-1, verbose=0, allow_writing_files=False, **P)}
        else:
            B = pd.concat([pd.read_csv(f"{RES[ds]}/baselines_electricity.csv", float_precision="round_trip"),
                           pd.read_csv(f"{RES[ds]}/baselines_other_31feat.csv", float_precision="round_trip")])
            makers = {"lightgbm": lambda s, P: lgb.LGBMRegressor(**P, subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1),
                      "lightgbm_wide": lambda s, P: lgb.LGBMRegressor(**P, subsample_freq=1, random_state=s, verbose=-1, n_jobs=-1),
                      "xgboost": lambda s, P: xgb.XGBRegressor(**P, tree_method="hist", random_state=s, n_jobs=-1),
                      "catboost_v2": lambda s, P: CatBoostRegressor(**P, bootstrap_type="Bernoulli", random_seed=s, verbose=0, thread_count=-1, allow_writing_files=False)}
        for name, mk in makers.items():
            for _, r in B[B.model == name].sort_values("seed").iterrows():
                P = ast.literal_eval(r.params); m = mk(int(r.seed), P).fit(Xtr, ytr)
                rec(name, "baseline", int(r.seed), float(r.test), m.predict(Xte))
            print(ds, name, "done", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/extra_metrics.csv", index=False)
    D = pd.DataFrame(rows); D["diff"] = (D.rmse - D.rmse_stored).abs()
    print("max |rmse refit - stored| by model:", D.groupby(["dataset", "model"])["diff"].max().round(8).to_dict(), flush=True)


def tune(ds, name, mk, space, seeds=range(1, 11), n_trials=100):
    Xtr, ytr, Xva, yva, Xte, yte = load(ds)
    path = f"{OUT}/{name}_{ds}.csv"
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["seed"])
    for s in seeds:
        if (done.seed == s).any(): continue
        t0 = time.time()
        def obj(t):
            return rmse(yva, mk(s, space(t)).fit(Xtr, ytr).predict(Xva))
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=s)); st.optimize(obj, n_trials=n_trials)
        m = mk(s, st.best_params).fit(Xtr, ytr); p = m.predict(Xte)
        extra = {}
        if isinstance(m, CatBoostRegressor):
            extra = dict(trees=m.tree_count_, leaves=m.tree_count_ * 2 ** st.best_params["depth"])
        else:
            t = m.get_booster().trees_to_dataframe(); extra = dict(trees=int(t.Tree.nunique()), leaves=int((t.Feature == "Leaf").sum()))
        row = dict(model=name, seed=s, val=rmse(yva, m.predict(Xva)), val_best=st.best_value, test=rmse(yte, p), mae=mae(yte, p), mape=mape(yte, p),
                   secs=time.time() - t0, params=str(st.best_params), **extra)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True); done.to_csv(path, index=False)
        print(name, ds, s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "params"}, flush=True)


# UCI search spaces of the original notebook (cell 51 for XGBoost, cell 58 for CatBoost)
sp_cat = lambda t: dict(iterations=t.suggest_int("iterations", 50, 300), learning_rate=t.suggest_float("learning_rate", .01, .3, log=True),
                        depth=t.suggest_int("depth", 3, 8), l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 10))
sp_xgb = lambda t: dict(n_estimators=t.suggest_int("n_estimators", 50, 300), learning_rate=t.suggest_float("learning_rate", .01, .3, log=True),
                        max_depth=t.suggest_int("max_depth", 3, 10), subsample=t.suggest_float("subsample", .5, 1),
                        colsample_bytree=t.suggest_float("colsample_bytree", .5, 1), min_child_weight=t.suggest_int("min_child_weight", 1, 50))
mk_cat = lambda s, P: CatBoostRegressor(random_seed=s, thread_count=-1, verbose=0, allow_writing_files=False, **P)
mk_xgb = lambda s, P: xgb.XGBRegressor(random_state=s, n_jobs=-1, tree_method="hist", **P)

if PART in ("all", "metrics"):
    part1()
if PART in ("all", "catboost"):
    tune("Electricity", "catboost_ucispace", mk_cat, sp_cat)
if PART in ("all", "xgboost"):
    tune("Electricity", "xgboost_ucispace", mk_xgb, sp_xgb)
print("finished", PART, flush=True)
