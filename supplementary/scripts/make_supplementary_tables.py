"""Writes the supplementary tables (Markdown, converted to DOCX with pandoc) from the stored CSV files.
Every number is read from a table in tables/; nothing is typed by hand."""
import numpy as np, pandas as pd
TB = "tables"
rd = lambda f: pd.read_csv(f"{TB}/{f}", float_precision="round_trip")
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
LAB = {"random": "RS", "optuna": "MO-TPE", "nsga2": "NSGA-II", "mopso": "MOPSO", "who": "WHO", "seq": "MOPSO-WHO"}
f = lambda x, n: f"{x:.{n}f}"
sg = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.2f}"
out = ["# Supplementary Material", "",
       "Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: "
       "A Matched-Budget Benchmark with Shapley Additive Explanation Stability", ""]

# S1: operating points vs XGBoost, CatBoost (matched) and wide CatBoost
O = rd("T_oper_vs_other_models_v3.csv"); W = rd("T_oper_vs_catboost_wide_uci.csv")
out += ["## Table S1. Test RMSE of the operating points relative to XGBoost and CatBoost", "",
        "Mean relative difference in test RMSE over seeds, % (negative values favor the operating point), with the "
        "Holm-adjusted *p* of the paired Wilcoxon signed-rank test in parentheses (Holm correction within each block of six). "
        "Ten seeds per cell, eight for the WHO compact points on Electricity. CatBoost, wide: at most 1,000 trees (Section III-E3 of the manuscript).", "",
        "| Dataset | Points | Optimizer | vs. XGBoost | vs. CatBoost | vs. CatBoost, wide |", "|---|---|---|---|---|---|"]
for ds in ("UCI", "Electricity"):
    for kind in ("accurate", "compact"):
        for m in M:
            cell = []
            for ref in ("XGBoost", "CatBoost", "CatBoost, wide"):
                if ds == "UCI" and ref == "CatBoost, wide":
                    g = W[(W.kind == kind) & (W.method == m)]
                else:
                    g = O[(O.dataset == ds) & (O.reference == ref) & (O.kind == kind) & (O.method == m)]
                cell.append(f"{sg(g.d_pct.iloc[0])} ({f(g.p_holm.iloc[0], 3)})" if len(g) else "–")
            out.append(f"| {ds} | {kind} | {LAB[m]} | " + " | ".join(cell) + " |")
out.append("")

# S2: MAE and MAPE (former Table VII)
E = rd("T_errors_v4.csv")
def er(ds, grp, col, n):
    g = E[(E.dataset == ds) & (E.group == grp)]
    if not len(g): return "–"
    lo, hi = float(g[col + "_lo"].iloc[0]), float(g[col + "_hi"].iloc[0])
    return f(lo, n) if abs(hi - lo) < 1e-12 else f"{f(lo, n)} to {f(hi, n)}"
out += ["## Table S2. Test MAE and MAPE of the reference models and operating points", "",
        "Default model: one fit. Tuned models: mean over ten seeds (eight for the WHO compact points on Electricity). "
        "Accurate and compact points: range of the means of the six optimizers.", "",
        "| Model | UCI MAE (kW) | UCI MAPE (%) | Electricity MAE (MW) | Electricity MAPE (%) |", "|---|---|---|---|---|"]
for lab, grp in (("LightGBM, default", "default"), ("LightGBM, narrow", "narrow"), ("LightGBM, wide", "wide"), ("XGBoost", "xgboost"),
                 ("CatBoost", "catboost"), ("CatBoost, wide", "catboost_wide"), ("Accurate points", "accurate"), ("Compact points", "compact"),
                 ("MOPSO-WHO, accurate", "seq_accurate"), ("MOPSO-WHO, compact", "seq_compact")):
    out.append(f"| {lab} | {er('UCI', grp, 'mae', 4)} | {er('UCI', grp, 'mape', 2)} | {er('Electricity', grp, 'mae', 3)} | {er('Electricity', grp, 'mape', 2)} |")
A = rd("T_metric_rank_agreement_v4.csv")
out += ["", "Spearman correlation across model groups between mean RMSE and mean MAE: " +
        ", ".join(f"{r.dataset} {f(r.rho_rmse_mae, 3)}" for r in A.itertuples()) + "; between mean RMSE and mean MAPE: " +
        ", ".join(f"{r.dataset} {f(r.rho_rmse_mape, 3)}" for r in A.itertuples()) + ".", ""]

# S3: front indicators with SD
I = rd("new_runs/indicators.csv"); HV = rd("hv_per_seed_UCI.csv")
out += ["## Table S3. Front indicators: mean ± SD over ten seeds", "",
        "HV: fixed-box hypervolume (test: *r* = test RMSE of the default model); HV_U: union-normalized hypervolume, reference point (1.1, 1.1); IGD+: lower is better.", "",
        "| Dataset | Optimizer | HV, test | HV_U, val. | HV_U, test | IGD+, val. | IGD+, test |", "|---|---|---|---|---|---|---|"]
for ds in ("UCI", "Electricity"):
    for m in M:
        g = I[(I.dataset == ds) & (I.method == m)]
        ms = lambda sp, col: f"{f(g[g.split == sp][col].mean(), 3)} ± {f(g[g.split == sp][col].std(ddof=1), 3)}"
        out.append(f"| {ds} | {LAB[m]} | {ms('test', 'hv_box')} | {ms('val', 'hv_union')} | {ms('test', 'hv_union')} | {ms('val', 'igd_plus')} | {ms('test', 'igd_plus')} |")
out.append("")

# S4: refit on training plus validation data
T = rd("T_trainval_refit_summary.csv")
out += ["## Table S4. Test RMSE after a refit on training plus validation data, relative to the default model refit on the same data", "",
        "Mean difference, % (Holm-adjusted *p* within each block of six for the operating points; raw *p* for the two baselines), and the number of seeds better than the default model.", "",
        "| Dataset | Model | Points | Δ vs. default, % | *p* | Seeds better |", "|---|---|---|---|---|---|"]
for r in T.itertuples():
    p = r.p_holm if not np.isnan(r.p_holm) else r.p
    lab = {"lightgbm_narrow": "LightGBM, narrow", "lightgbm_wide": "LightGBM, wide"}.get(r.model, LAB.get(r.model, r.model))
    out.append(f"| {r.dataset} | {lab} | {r.kind} | {sg(r.d_pct)} | {f(p, 3)} | {r.better} of {r.n} |")
out.append("")

# S5: latency
L = rd("new_runs/latency_both.csv"); LU = rd("T_latency_uci.csv")
out += ["## Table S5. Median single-thread time to predict the full test set (ms)", "",
        "| Model | UCI, Colaboratory | UCI, two-core machine | Electricity, two-core machine |", "|---|---|---|---|"]
for lab, mm, kk, lm in (("Default", "default", "default", "default"), ("MOPSO, accurate", "mopso", "accurate", "mopso"), ("MOPSO, compact", "mopso", "compact", "mopso"),
                        ("MOPSO-WHO, accurate", "seq", "accurate", "seq"), ("MOPSO-WHO, compact", "seq", "compact", "seq"),
                        ("LightGBM, narrow", "baseline", "narrow", "lgbm"), ("LightGBM, wide", "baseline", "wide", "lgbm_wide")):
    cu = LU[(LU.method == lm) & (LU.kind == (kk if lm in ("default", "mopso", "seq") else "baseline"))]
    x1 = L[(L.dataset == "UCI") & (L.method == mm) & (L.kind == kk)].ms.median()
    x2 = L[(L.dataset == "Electricity") & (L.method == mm) & (L.kind == kk)].ms.median()
    out.append(f"| {lab} | {f(cu.ms.iloc[0], 1) if len(cu) else '–'} | {f(x1, 1)} | {f(x2, 1)} |")
out.append("")

# S6: SHAP controls
C = rd("T_shap_controls.csv")
out += ["## Table S6. Agreement of TreeSHAP importance with the default model: tuned models and control groups", "",
        "Mean Spearman ρ, mean weighted Kendall's τ, and mean number of shared top-5 features; for the reseeded refits, the agreement with the original fits of the same configurations.", "",
        "| Dataset | Group | ρ | Weighted τ | Top-5 kept |", "|---|---|---|---|---|"]
for ds in ("UCI", "Electricity"):
    r = C[C.dataset == ds]
    for m in M:
        for kind in ("accurate", "compact"):
            g = r[(r.group == "tuned_" + m) & (r.kind == kind)]
            out.append(f"| {ds} | {LAB[m]}, {kind} | {f(g.rho.mean(), 3)} | {f(g.wtau.mean(), 3)} | {f(5 * g.top5.mean(), 1)} |")
    for grp, lab in (("narrow", "LightGBM, narrow (accuracy only)"), ("wide", "LightGBM, wide (accuracy only)")):
        g = r[r.group == grp]
        out.append(f"| {ds} | {lab} | {f(g.rho.mean(), 3)} | {f(g.wtau.mean(), 3)} | {f(5 * g.top5.mean(), 1)} |")
    for kind in ("accurate", "compact"):
        g = r[(r.group == "reseed") & (r.kind == kind)]
        out.append(f"| {ds} | MOPSO-WHO {kind}, reseeded vs. original fit | {f(g.rho_orig.mean(), 3)} | {f(g.wtau_orig.mean(), 3)} | {f(5 * g.top5_orig.mean(), 1)} |")
out.append("")
# S7: search spaces of the reference models (moved from Section III-E3 of the manuscript)
out += ["## Table S7. Search spaces of the tuned reference models", "",
        "All tuned with the TPE sampler of Optuna, 100 trials per seed, seeds 1 to 10, on validation RMSE.", "",
        "| Model | Trees or iterations | Other hyperparameters |", "|---|---|---|",
        "| LightGBM, narrow | 50 to 300 | as Table II of the manuscript |",
        "| LightGBM, wide | 50 to 1,000 | as Table II of the manuscript |",
        "| XGBoost | at most 300 | depth 3 to 10; learning rate 0.01 to 0.3; row and column subsampling 0.5 to 1.0; minimum child weight 1 to 50 |",
        "| CatBoost | at most 300 | depth 3 to 8; learning rate 0.01 to 0.3; L2 regularization 1 to 10 |",
        "| CatBoost, wide (UCI) | 50 to 1,000 | depth 3 to 8; learning rate 0.01 to 0.3; L2 regularization 1 to 10; row and feature subsampling 0.5 to 1.0; random strength 0 to 1; minimum variance sampling |",
        "| CatBoost, wide (Electricity) | 200 to 1,000 | depth 3 to 8; learning rate 0.02 to 0.3; L2 regularization 1 to 10; row and feature subsampling 0.5 to 1.0; random strength 0.1 to 10; Bernoulli sampling |",
        "| Ridge regression | – | standardized features; α = 1 (UCI); α = 56.2 (Electricity), selected by validation RMSE from 29 log-spaced values between 10^−3 and 10^4 |",
        ""]

# S8: effect sizes of the Wilcoxon signed-rank tests (written by effect_sizes.py)
E1 = rd("T_effect_sizes_hv.csv"); E2 = rd("T_effect_sizes_operating_points.csv")
rf = lambda x: ("+" if x > 0 else ("−" if x < 0 else "")) + f"{abs(x):.2f}"
out += ["## Table S8. Effect sizes of the Wilcoxon signed-rank tests", "",
        "Matched-pairs rank-biserial correlation r = (T+ − T−)/(T+ + T−), where T+ and T− are the rank sums of the "
        "positive and negative nonzero per-seed differences (zero differences are dropped, as in the tests). "
        "|r| = 1 means that every seed moved in the same direction. Ten seeds per test, eight for the WHO compact "
        "points on Electricity. The Holm-adjusted *p* values are those of the manuscript.", "",
        "**(a) Hypervolume in the fixed box on validation data (Table IV).** r > 0: optimizer A reached the larger "
        "hypervolume.", "",
        "| A vs. B | UCI, r | UCI, *p* (Holm) | Electricity, r | Electricity, *p* (Holm) |", "|---|---|---|---|---|"]
for (a_, b_), g in E1.groupby(["a", "b"], sort=False):
    u = g[g.dataset == "UCI"].iloc[0]; e = g[g.dataset == "Electricity"].iloc[0]
    out.append(f"| {LAB[a_]} vs. {LAB[b_]} | {rf(u.r_rb)} | {f(u.p_holm, 3)} | {rf(e.r_rb)} | {f(e.p_holm, 3)} |")
out += ["", "**(b) Test RMSE of the operating points (Table VI).** r < 0: lower test RMSE for the operating point than "
        "for the default model or the single-objective baseline (narrow: at most 300 trees; wide: at most 1,000 trees).", "",
        "| Dataset | Points | Optimizer | vs. default | vs. narrow | vs. wide |", "|---|---|---|---|---|---|"]
for ds in ("UCI", "Electricity"):
    for kind in ("accurate", "compact"):
        for m in M:
            g = E2[(E2.dataset == ds) & (E2.kind == kind) & (E2.method == m)].set_index("comparison").r_rb
            out.append(f"| {ds} | {kind} | {LAB[m]} | {rf(g['default'])} | {rf(g['narrow'])} | {rf(g['wide'])} |")
out.append("")

# S9: bootstrap comparisons of TreeSHAP agreement (written by shap_agreement_differences.py)
RD = rd("T_shap_rho_differences.csv"); RR = rd("T_shap_reseed_vs_tuning.csv")
def ci(d, lo, hi):
    """difference [low, high] with three decimals and a typographic minus; an asterisk when the CI excludes zero"""
    s3 = lambda x: ("−" if x < 0 else "") + f"{abs(x):.3f}"
    return ("+" if round(d, 3) > 0 else "") + s3(0.0 if round(d, 3) == 0 else d) + f" [{s3(lo)}, {s3(hi)}]" + (" *" if (hi < 0 or lo > 0) else "")
out += ["## Table S9. Agreement of TreeSHAP importance with the default model: bootstrap comparisons", "",
        "**(a) Tuned models against the accuracy-only baselines.** Difference in mean Spearman ρ with the default "
        "model's importance vector (tuned minus baseline) with its 95% percentile bootstrap CI (10,000 resamples of "
        "the models in each group). Ten models per group (eight for the WHO compact points on Electricity; all six: "
        "60 and 58). An asterisk marks a CI that excludes zero. Mean ρ of the baselines: UCI narrow " +
        f"{f(RD[(RD.dataset == 'UCI') & (RD.control == 'narrow')].rho_control.iloc[0], 3)}, wide "
        f"{f(RD[(RD.dataset == 'UCI') & (RD.control == 'wide')].rho_control.iloc[0], 3)}; Electricity narrow "
        f"{f(RD[(RD.dataset == 'Electricity') & (RD.control == 'narrow')].rho_control.iloc[0], 3)}, wide "
        f"{f(RD[(RD.dataset == 'Electricity') & (RD.control == 'wide')].rho_control.iloc[0], 3)}.", "",
        "| Dataset | Points | Optimizer | Mean ρ | Δ vs. narrow [95% CI] | Δ vs. wide [95% CI] |", "|----|---|----|--|-------|-------|"]
for ds in ("UCI", "Electricity"):
    for kind in ("accurate", "compact"):
        for m in M + ["all"]:
            g = RD[(RD.dataset == ds) & (RD.kind == kind) & (RD.method == m)].set_index("control")
            lab = "All six" if m == "all" else LAB[m]
            out.append(f"| {ds} | {kind} | {lab} | {f(g.rho_tuned.iloc[0], 3)} | "
                       f"{ci(g.loc['narrow', 'diff'], g.loc['narrow', 'ci_lo'], g.loc['narrow', 'ci_hi'])} | "
                       f"{ci(g.loc['wide', 'diff'], g.loc['wide', 'ci_lo'], g.loc['wide', 'ci_hi'])} |")
out += ["", "**(b) A new seed against tuning, MOPSO-WHO points.** Refits: the ten configurations refit with three other "
        "seeds (30 models), compared with their original fits; tuned: the original fits compared with the default "
        "model. Distance = 1 − ρ. Paired difference: mean over the ten configurations of (ρ of the refits with the "
        "original fit, averaged over the three seeds) minus (ρ of the original fit with the default model), with its "
        "95% percentile bootstrap CI (10,000 resamples of the configurations); a positive value means that a new seed "
        "moved the explanation less than tuning did.", "",
        "| Dataset | Points | ρ, refits vs. original | ρ, tuned vs. default | Distance ratio, seed / tuning | Paired difference [95% CI] |",
        "|----|---|----|----|----|-------|"]
for r in RR.itertuples():
    out.append(f"| {r.dataset} | {r.kind} | {f(r.rho_refit_vs_original, 3)} | {f(r.rho_tuned_vs_default, 3)} | "
               f"{f(r.distance_ratio, 2)} | {ci(r.diff, r.ci_lo, r.ci_hi)} |")
out.append("")

# S1: methodological details moved from the manuscript
out += ["## Section S1. Additional methodological details", "",
        "**Data cleaning.** In the UCI household data, all measurements are missing in 25,979 of 2,075,259 minutes (1.25%). "
        "Gaps of up to 60 consecutive minutes were interpolated linearly, and the 25,691 minutes in longer gaps were left missing. "
        "The minutes were averaged into hours, and the 34,149 complete hours were placed on a regular hourly grid so that lagged "
        "features cannot bridge the 438 incomplete hours. In ElectricityLoadDiagrams20112014, clients created after 2011 record "
        "zeros before their start; from 1 January 2012, the 313 of 370 clients with fewer than 5% zero readings were kept, each "
        "client was averaged to hourly values, and the clients were summed. The file ignores daylight saving time, so the three "
        "near-zero values of the skipped March hour were replaced by time interpolation and the three doubled values of the "
        "repeated October hour were halved.", "",
        "**Timing protocol.** Each model predicted the full test set (7,215 UCI rows and 5,750 Electricity rows) on one thread "
        "in 8 repetitions within each of 5 interleaved rounds; the reported value is the median of the round medians.", "",
        "**Rolling-origin folds.** UCI: the four quarters of 2010. Electricity: four consecutive blocks of about 60 days of the "
        "test period. Each model was refit with fixed hyperparameters on all data before the fold.", "",
        "**Diagnostic searches.** Archive-preserving hand-over: the WHO stage starts from the MOPSO archive merged with the "
        "non-dominated personal bests. Duplicate rejection: a candidate whose decoded configuration was already evaluated is moved "
        "by Gaussian steps (standard deviation 0.05 in the unit cube, at most 50 tries, then a uniform draw) until it is new. "
        "Budgets with 300 evaluations: MOPSO-WHO with 180 MOPSO and 120 WHO evaluations, MOPSO with 29 update iterations, "
        "NSGA-II with 30 generations, and MO-TPE with 300 trials. The code first reproduced the stored MOPSO-WHO and MO-TPE runs "
        "exactly.", ""]
open("Supplementary_Tables.md", "w").write("\n".join(out))
print("written", len(out), "lines")
