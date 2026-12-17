"""Recompute every number reported in the revised manuscript from stored result files.

Usage: python -I analysis.py <mopso_revisi folder> <notebook folder> <output folder>
No model is trained here; all values come from the stored CSV/JSON files and notebook logs.
"""
import sys, os, json, re, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr

ROOT, NBDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
rd = lambda p: pd.read_csv(os.path.join(ROOT, p), float_precision="round_trip")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
KEYS = ["n_estimators", "learning_rate", "max_depth", "num_leaves", "subsample", "colsample_bytree", "min_child_samples"]
SEEDS = range(1, 11)
REF_LEAVES = 3100
K = {}  # key numbers

DS = {
    "UCI": dict(dir="results", ref_val=0.4565130704546314, ref_test=0.4688540079274437),
    "Electricity": dict(dir="results_electricity_31feat",
                        ref_val=json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_rmse"],
                        ref_test=json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_test"]),
    "Electricity29": dict(dir="results_electricity_29feat",
                          ref_val=json.load(open(f"{ROOT}/results_electricity_29feat/bounds.json"))["ref_rmse"],
                          ref_test=6.195129940165909),
}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

def hv2d(F):
    F = F[np.all(F < 1, axis=1)]
    if len(F) == 0: return 0.0
    F = F[np.argsort(F[:, 0])]; h, best = 0.0, 1.0
    for x, y in F:
        if y < best: h += (1 - x) * (best - y); best = y
    return h

def norm(h, ref, lo_f=0.90, r_f=1.05, rl_f=2.0, lo_leaf=100):
    f1 = (h.rmse.values - lo_f * ref) / ((r_f - lo_f) * ref)
    f2 = (np.log10(h.leaves.values) - np.log10(lo_leaf)) / (np.log10(rl_f * REF_LEAVES) - np.log10(lo_leaf))
    return np.c_[np.clip(f1, 0, None), np.clip(f2, 0, None)]

def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    b = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

H = {}
for ds, c in DS.items():
    H[ds] = {(m, s): rd(f"{c['dir']}/final/{m}_seed{s}.csv") for m in M for s in SEEDS}

# ---------------- 1. data description and naive baselines ----------------
du = pd.read_csv(f"{ROOT}/data/hourly_features.csv", index_col=0, float_precision="round_trip")
du["tgt_time"] = pd.to_datetime(du["tgt_time"])
tr = du[du.tgt_time < "2009-07-01"]; va = du[(du.tgt_time >= "2009-07-01") & (du.tgt_time < "2010-01-01")]; te = du[du.tgt_time >= "2010-01-01"]
se = pd.read_csv(f"{ROOT}/results_electricity_31feat/features_electricity.csv", float_precision="round_trip")
se["tgt_time"] = pd.to_datetime(se["tgt_time"])
n = len(se); a, b = int(n * 0.65), int(n * 0.78)
tre, vae, tee = se.iloc[:a], se.iloc[a:b], se.iloc[b:]
rmse = lambda x, y: float(np.sqrt(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))
rows = []
for name, parts, cols in (("UCI", (tr, va, te), {"persistence": "Global_active_power_lag0", "seasonal naive (24 h)": "Global_active_power_lag23", "seasonal naive (168 h)": "Global_active_power_lag167"}),
                          ("Electricity", (tre, vae, tee), {"persistence": "lag0", "seasonal naive (24 h)": "snaive24", "seasonal naive (168 h)": "snaive168"})):
    for lab, p in zip(("train", "validation", "test"), parts):
        rows.append(dict(dataset=name, part=lab, n=len(p), start=str(p.tgt_time.min()), end=str(p.tgt_time.max()),
                         y_mean=round(float(p.y.mean()), 4), y_sd=round(float(p.y.std()), 4)))
    for nb, col in cols.items():
        K[f"{name}_naive_{nb}_val"] = rmse(parts[1].y, parts[1][col]); K[f"{name}_naive_{nb}_test"] = rmse(parts[2].y, parts[2][col])
pd.DataFrame(rows).to_csv(f"{OUT}/T_data_splits.csv", index=False)
K["UCI_n_features"] = len([c for c in du.columns if c not in ("y", "tgt_time")])
K["Electricity_n_features"] = len([c for c in se.columns if c not in ("y", "tgt_time")])
K["UCI_rows"] = len(du); K["Electricity_rows"] = len(se)

# ---------------- 2. hypervolume (one rule for both datasets) ----------------
hv_rows, conv_rows, pair_rows, fried = [], [], [], {}
for ds in ("UCI", "Electricity", "Electricity29"):
    ref = DS[ds]["ref_val"]
    W = pd.DataFrame({m: [hv2d(norm(H[ds][(m, s)], ref)) for s in SEEDS] for m in M}, index=list(SEEDS))
    for m in M:
        hv_rows.append(dict(dataset=ds, method=m, hv_mean=W[m].mean(), hv_sd=W[m].std(), hv_median=W[m].median(),
                            mean_rank=W.rank(axis=1, ascending=False)[m].mean()))
    fr = friedmanchisquare(*[W[m] for m in M]); fried[ds] = (float(fr.statistic), float(fr.pvalue))
    pr = [(a_, b_, float((W[a_] - W[b_]).median()), int((W[a_] > W[b_]).sum()), wilcoxon(W[a_], W[b_]).pvalue) for a_, b_ in itertools.combinations(M, 2)]
    ph = holm([x[4] for x in pr])
    for (a_, b_, md, wins, p), q in zip(pr, ph):
        pair_rows.append(dict(dataset=ds, a=a_, b=b_, median_diff=md, a_wins=wins, p_raw=p, p_holm=q))
    for m in M:
        C = np.array([[hv2d(norm(H[ds][(m, s)].iloc[:k], ref)) for k in range(10, 101, 10)] for s in SEEDS])
        for j, k in enumerate(range(10, 101, 10)):
            conv_rows.append(dict(dataset=ds, method=m, evals=k, mean=C[:, j].mean(), se=C[:, j].std(ddof=1) / np.sqrt(10)))
    W.to_csv(f"{OUT}/hv_per_seed_{ds}.csv")
HVT = pd.DataFrame(hv_rows); HVT.to_csv(f"{OUT}/T_hv_summary.csv", index=False)
pd.DataFrame(pair_rows).to_csv(f"{OUT}/T_hv_pairwise_holm.csv", index=False)
pd.DataFrame(conv_rows).to_csv(f"{OUT}/T_hv_convergence.csv", index=False)
for ds, (st, p) in fried.items(): K[f"{ds}_friedman_chi2"] = st; K[f"{ds}_friedman_p"] = p

# sensitivity of the HV ranking to the reference box
sens = []
for ds in ("UCI", "Electricity"):
    ref = DS[ds]["ref_val"]
    for lo in (0.80, 0.85, 0.90):
        for rr in (1.02, 1.05, 1.10, 1.20):
            for rl in (1.5, 2.0, 4.0):
                W = pd.DataFrame({m: [hv2d(norm(H[ds][(m, s)], ref, lo, rr, rl)) for s in SEEDS] for m in M})
                rk = W.rank(axis=1, ascending=False).mean()
                sens.append(dict(dataset=ds, lo=lo, r_rmse=rr, r_leaf=rl, top=rk.idxmin(), **{f"rank_{m}": rk[m] for m in M}))
S = pd.DataFrame(sens); S.to_csv(f"{OUT}/T_hv_sensitivity.csv", index=False)
for ds in ("UCI", "Electricity"):
    s = S[S.dataset == ds]; K[f"{ds}_sens_boxes"] = len(s)
    K[f"{ds}_sens_top_counts"] = s.top.value_counts().to_dict()
    for m in M: K[f"{ds}_sens_rank_{m}"] = (float(s[f"rank_{m}"].min()), float(s[f"rank_{m}"].max()))

# shared initial evaluations and duplicates
for ds in ("UCI", "Electricity"):
    K[f"{ds}_shared_first10"] = int(sum(all(np.allclose(H[ds][("random", s)][KEYS].iloc[:10].values, H[ds][(m, s)][KEYS].iloc[:10].values) for m in ("mopso", "who", "seq")) for s in SEEDS))
    K[f"{ds}_seq_eq_mopso_first20"] = int(sum(np.allclose(H[ds][("mopso", s)][KEYS].iloc[:20].values, H[ds][("seq", s)][KEYS].iloc[:20].values) for s in SEEDS))
    for m in M:
        u = [H[ds][(m, s)].drop_duplicates(subset=KEYS).shape[0] for s in SEEDS]
        K[f"{ds}_unique_{m}"] = (int(min(u)), float(np.median(u)), int(max(u)))
    K[f"{ds}_best_val_overall"] = float(min(h.rmse.min() for h in H[ds].values()))

# ---------------- 3. selected models: vs default and vs tuned baselines ----------------
BASEFILE = {"UCI": ("results/baselines.csv", "lgbm", "lgbm_wide"),
            "Electricity": ("results_electricity_31feat/baselines_electricity.csv", "lightgbm", "lightgbm_wide"),
            "Electricity29": ("results_electricity_29feat/baselines_electricity.csv", "lightgbm", "lightgbm_wide")}
sel_rows, vsd_rows, vsb_rows = [], [], []
for ds in ("UCI", "Electricity", "Electricity29"):
    S_ = rd(f"{DS[ds]['dir']}/selected_test.csv"); D0 = DS[ds]["ref_test"]
    K[f"{ds}_max_val_refit_diff"] = float((S_.val_stored - S_.val_re).abs().max())
    for (kind, m), g in S_.groupby(["kind", "method"]):
        sel_rows.append(dict(dataset=ds, kind=kind, method=m, n=len(g), test_mean=g.test.mean(), test_sd=g.test.std(), test_median=g.test.median(),
                             leaves_median=g.leaves.median(), leaves_q1=g.leaves.quantile(.25), leaves_q3=g.leaves.quantile(.75),
                             kb_median=g.size_kb.median(), val_mean=g.val_stored.mean()))
    # vs default: one Holm family of 12 per dataset
    tmp = []
    for (kind, m), g in S_.groupby(["kind", "method"]):
        d = g.test.values - D0
        tmp.append(dict(dataset=ds, kind=kind, method=m, n=len(g), d_rmse_pct=100 * d.mean() / D0,
                        ci_lo=100 * boot_ci(d)[0] / D0, ci_hi=100 * boot_ci(d)[1] / D0,
                        leaves_ratio_median=float(np.median(g.leaves / REF_LEAVES)), d_leaves_pct_median=100 * (np.median(g.leaves) / REF_LEAVES - 1),
                        p_raw=wilcoxon(d).pvalue))
    T = pd.DataFrame(tmp); T["p_holm"] = T.groupby("kind").p_raw.transform(lambda x: pd.Series(holm(x.values), index=x.index)); vsd_rows.append(T)
    B = rd(BASEFILE[ds][0])
    for tag, bm in (("narrow", BASEFILE[ds][1]), ("wide", BASEFILE[ds][2])):
        bb = B[B.model == bm].set_index("seed").sort_index()
        tmp = []
        for (kind, m), g in S_.groupby(["kind", "method"]):
            g = g.set_index("seed").sort_index(); bt = bb.test.reindex(g.index)
            rel = 100 * (g.test - bt) / bt
            row = dict(dataset=ds, baseline=tag, kind=kind, method=m, n=len(g), d_pct_mean=rel.mean(),
                       ci_lo=boot_ci(rel)[0], ci_hi=boot_ci(rel)[1], n_better=int((rel < 0).sum()), p_raw=wilcoxon(rel.values).pvalue)
            if "leaves" in bb and bb.leaves.notna().all():
                row["leaves_ratio_median"] = float(np.median(g.leaves / bb.leaves.reindex(g.index)))
            tmp.append(row)
        T = pd.DataFrame(tmp); T["p_holm"] = T.groupby("kind").p_raw.transform(lambda x: pd.Series(holm(x.values), index=x.index)); vsb_rows.append(T)
pd.DataFrame(sel_rows).to_csv(f"{OUT}/T_selected_summary.csv", index=False)
pd.concat(vsd_rows).to_csv(f"{OUT}/T_vs_default.csv", index=False)
pd.concat(vsb_rows).to_csv(f"{OUT}/T_vs_baselines.csv", index=False)

# ---------------- 4. baselines table ----------------
brow = []
Bu = rd("results/baselines.csv"); Be = rd("results_electricity_31feat/baselines_electricity.csv"); Bo = rd("results_electricity_31feat/baselines_other_31feat.csv")
Lu = rd("results/baseline_lgbm_leaves.csv"); Lr = rd("results/baseline_leaves_refit.csv")
for m, lab in (("lgbm", "LightGBM, narrow"), ("lgbm_wide", "LightGBM, wide"), ("xgb", "XGBoost"), ("catboost", "CatBoost"), ("ridge", "Ridge")):
    g = Bu[Bu.model == m]
    lv = {"lgbm": Lu.leaves.median(), "lgbm_wide": g.leaves.median(),
          "xgb": Lr[(Lr.ds == "UCI") & (Lr.model == "xgb")].leaves.median(), "catboost": Lr[(Lr.ds == "UCI") & (Lr.model == "catboost")].leaves.median()}.get(m, np.nan)
    trees = np.nan
    if m != "ridge":
        import ast
        P = [ast.literal_eval(p) for p in g.params]; trees = float(np.median([p.get("n_estimators", p.get("iterations", np.nan)) for p in P]))
    brow.append(dict(dataset="UCI", model=lab, n=g.seed.nunique(), val_mean=g.val.mean(), test_mean=g.test.mean(), test_sd=g.test.std(),
                     leaves_median=lv, trees_median=trees, sec_median=g.sec.median() if m != "ridge" else np.nan))
for m, lab in (("lightgbm", "LightGBM, narrow"), ("lightgbm_wide", "LightGBM, wide")):
    import ast
    g = Be[Be.model == m]; P = [ast.literal_eval(p) for p in g.params]
    brow.append(dict(dataset="Electricity", model=lab, n=g.seed.nunique(), val_mean=g.val.mean(), test_mean=g.test.mean(), test_sd=g.test.std(),
                     leaves_median=g.leaves.median(), trees_median=float(np.median([p["n_estimators"] for p in P])), sec_median=g.sec.median()))
r = Bo[Bo.model == "ridge"].iloc[0]
brow.append(dict(dataset="Electricity", model="Ridge", n=1, val_mean=r.val, test_mean=r.test, test_sd=np.nan, leaves_median=np.nan, trees_median=np.nan, sec_median=np.nan))
K["Electricity_ridge_alpha"] = r.params
K["Electricity_xgb_seeds_done"] = int((Bo.model == "xgboost").sum())
pd.DataFrame(brow).to_csv(f"{OUT}/T_baselines.csv", index=False)
for ds, B_ , nm, wd in (("UCI", Bu, "lgbm", "lgbm_wide"), ("Electricity", Be, "lightgbm", "lightgbm_wide")):
    import ast
    for m in (nm, wd):
        P = pd.DataFrame([ast.literal_eval(p) for p in B_[B_.model == m].params])
        K[f"{ds}_{m}_n_estimators_range"] = (int(P.n_estimators.min()), int(P.n_estimators.max()))
    nw = B_[B_.model == nm].set_index("seed").test; ww = B_[B_.model == wd].set_index("seed").test
    K[f"{ds}_narrow_vs_wide_p"] = float(wilcoxon(nw - ww).pvalue); K[f"{ds}_wide_better_seeds"] = int((ww < nw).sum())
    K[f"{ds}_narrow_vs_default_pct"] = float(100 * (nw.mean() / DS[ds]["ref_test"] - 1))
    K[f"{ds}_wide_vs_default_pct"] = float(100 * (ww.mean() / DS[ds]["ref_test"] - 1))

# ---------------- 5. tolerance curves on validation (stored evaluations only) ----------------
tol_rows = []
for ds in ("UCI", "Electricity"):
    ref = DS[ds]["ref_val"]
    for m in M:
        for s in SEEDS:
            F = H[ds][(m, s)]
            for t in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05):
                ok = F[F.rmse <= ref * (1 + t)]
                tol_rows.append(dict(dataset=ds, method=m, seed=s, tol=t, feasible=len(ok) > 0,
                                     leaves_ratio=(ok.leaves.min() / REF_LEAVES) if len(ok) else np.nan))
TOL = pd.DataFrame(tol_rows); TOL.to_csv(f"{OUT}/T_tolerance_validation.csv", index=False)

# ---------------- 6. size, latency (UCI, one session) ----------------
LU = rd("results/latency_unified_full.csv")
lat = LU.groupby(["method", "kind"]).agg(leaves=("leaves", "median"), trees=("trees", "median"), kb=("kb", "median"), test=("test", "median"), ms=("ms", "median"),
                                         ms_min=("ms", "min"), ms_max=("ms", "max")).reset_index()
lat["ms_per_1000_leaves"] = 1000 * lat.ms / lat.leaves
lat.to_csv(f"{OUT}/T_latency_uci.csv", index=False)
LV = rd("results/latency_vs_leaves.csv"); u = LV[LV.dataset == "UCI"]
K["UCI_trunc_spearman_leaves_latency"] = float(spearmanr(u.leaves, u.latency_ms)[0]); K["UCI_trunc_spearman_leaves_kb"] = float(spearmanr(u.leaves, u.size_kb)[0])
for ds in ("UCI", "Electricity"):
    S_ = rd(f"{DS[ds]['dir']}/selected_test.csv")
    K[f"{ds}_kb_per_leaf_median"] = float((S_.size_kb / S_.leaves).median())
    K[f"{ds}_spearman_leaves_kb_selected"] = float(spearmanr(S_.leaves, S_.size_kb)[0])

# ---------------- 7. rolling origin (UCI) and tree truncation (UCI) ----------------
RO = rd("results/rolling_origin_true.csv")
ro = RO.groupby(["kind", "fold"]).d_pct.agg(["mean", "std", "min", "max"]).reset_index(); ro.to_csv(f"{OUT}/T_rolling_uci.csv", index=False)
RO.groupby(["kind", "method"]).d_pct.mean().reset_index().to_csv(f"{OUT}/T_rolling_uci_method.csv", index=False)
TW = rd("results/truncation_wide.csv"); tw = TW[TW.dataset == "UCI"].groupby("frac").agg(leaves=("leaves", "median"), val=("val", "median"), test=("test", "median")).reset_index()
tw.to_csv(f"{OUT}/T_truncation_uci.csv", index=False)
K["UCI_rolling_fold_sizes"] = RO.groupby("fold").n.first().to_dict() if "n" in RO else None

# ---------------- 8. TreeSHAP ----------------
L = rd("results/shap_importance_long.csv"); L = L[L.dataset == "UCI"]
dflt = L[L.model == "default"].set_index("feature").v
shap_rows = []
rng = np.random.default_rng(0)
fam = L.groupby(["model", "seed", "family"]).v.sum().unstack(); fam = fam.div(fam.sum(axis=1), axis=0); fd = fam.loc["default"].iloc[0]
for k in ("accurate", "compact"):
    P = L[L.model == k].pivot_table(index="feature", columns="seed", values="v")
    rv = P.apply(lambda c: spearmanr(c, dflt.reindex(P.index))[0])
    top5 = P.apply(lambda c: len(set(c.nlargest(5).index) & set(dflt.nlargest(5).index)) / 5)
    C = P.corr(method="spearman").values; pw = C[np.triu_indices_from(C, 1)]
    bs = [rng.choice(rv.values, len(rv)).mean() for _ in range(2000)]
    tv = 0.5 * (fam.loc[k].sub(fd, axis=1)).abs().sum(axis=1)
    shap_rows.append(dict(dataset="UCI", kind=k, rho_mean=rv.mean(), rho_median=rv.median(), rho_min=rv.min(), rho_max=rv.max(),
                          rho_ci_lo=np.percentile(bs, 2.5), rho_ci_hi=np.percentile(bs, 97.5), top5_mean=top5.mean(),
                          interseed_median=np.median(pw), interseed_q1=np.percentile(pw, 25), interseed_q3=np.percentile(pw, 75),
                          tv_median=tv.median(), tv_max=tv.max()))
fs = fam.groupby(level=0).mean(); fs.to_csv(f"{OUT}/T_shap_family_uci.csv")
top10 = dflt.nlargest(10); A = L.groupby(["model", "feature"]).v.agg(["mean", "std"])
pd.DataFrame({"default": top10, "accurate_mean": A.loc["accurate"]["mean"].reindex(top10.index), "accurate_sd": A.loc["accurate"]["std"].reindex(top10.index),
              "compact_mean": A.loc["compact"]["mean"].reindex(top10.index), "compact_sd": A.loc["compact"]["std"].reindex(top10.index)}).to_csv(f"{OUT}/T_shap_top10_uci.csv")
E = rd("results_electricity_31feat/shap_stability.csv"); e = E[E.seed > 0]
shap_rows.append(dict(dataset="Electricity", kind="compact", rho_mean=e.rho.mean(), rho_median=e.rho.median(), rho_min=e.rho.min(), rho_max=e.rho.max(),
                      top5_mean=e.top5_overlap.mean(), top5_full=int((e.top5_overlap == 1).sum()), leaves_min=int(e.leaves.min()), leaves_max=int(e.leaves.max())))
pd.DataFrame(shap_rows).to_csv(f"{OUT}/T_shap_stability.csv", index=False)
K["UCI_shap_top5_default"] = list(dflt.nlargest(5).index)
K["UCI_shap_share_global_intensity_lag0"] = float(dflt["Global_intensity_lag0"] / dflt.sum())

# ---------------- 9. optimizer wall-clock time from run logs ----------------
def parse_times(nb_path, cells):
    nb = json.load(open(nb_path)); out = []
    for i in cells:
        txt = "".join("".join(o.get("text", "")) for o in nb["cells"][i].get("outputs", []) if o.get("output_type") == "stream")
        prev = 0.0
        for mm in re.finditer(r"^(\w+) seed (\d+) \| HV [\d.]+ \|(?: best val [\d.]+ \|)? ([\d.]+) menit", txt, re.M):
            t = float(mm.group(3)); out.append(dict(method=mm.group(1), seed=int(mm.group(2)), minutes=t - prev)); prev = t
    return pd.DataFrame(out)
tu = parse_times(f"{NBDIR}/mopso_revisi", [23, 24, 25, 26])
te_ = parse_times(f"{NBDIR}/mopso_revisi", [175, 181])
tt = pd.concat([tu.assign(dataset="UCI"), te_.assign(dataset="Electricity")])
tt.to_csv(f"{OUT}/T_optimizer_minutes_raw.csv", index=False)
tt.groupby(["dataset", "method"]).minutes.agg(["median", "min", "max", "count"]).reset_index().to_csv(f"{OUT}/T_optimizer_minutes.csv", index=False)

# ---------------- 10. n_estimators at the 300-tree cap for accurate picks ----------------
cap_rows = []
for ds in ("UCI", "Electricity"):
    S_ = rd(f"{DS[ds]['dir']}/selected_test.csv")
    for _, r_ in S_.iterrows():
        F = H[ds][(r_.method, int(r_.seed))]
        h = F[np.isclose(F.rmse, r_.val_stored, rtol=0, atol=1e-9) & (F.leaves == r_.leaves)].iloc[0]
        cap_rows.append(dict(dataset=ds, kind=r_.kind, method=r_.method, seed=int(r_.seed), **{k: h[k] for k in KEYS}))
CAP = pd.DataFrame(cap_rows); CAP.to_csv(f"{OUT}/T_selected_hyperparameters.csv", index=False)
for ds in ("UCI", "Electricity"):
    c = CAP[(CAP.dataset == ds) & (CAP.kind == "accurate")]
    K[f"{ds}_accurate_at_cap_frac"] = float((c.n_estimators >= 285).mean())
    K[f"{ds}_accurate_median_trees"] = float(c.n_estimators.median())
    c2 = CAP[(CAP.dataset == ds) & (CAP.kind == "compact")]; K[f"{ds}_compact_median_trees"] = float(c2.n_estimators.median())

json.dump({k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in K.items()}, open(f"{OUT}/key_numbers.json", "w"), indent=1, default=str)
print("done", len(K), "key numbers")
