# Colab cells used to regenerate Figs. 2-6 of the manuscript.
# Run in Google Colab. Mount Google Drive first; ROOT must point to the folder with the result files
# (results/, results_electricity_31feat/). Fig. 3 reads one table and Figs. 5-6 read tables from the GitHub repository.

from google.colab import drive
drive.mount("/content/drive")

# ===== Fig. 2: hypervolume convergence =====
import os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = "/content/drive/MyDrive/mopso_revisi"

METHODS = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
LABEL = {"random": "RS", "optuna": "MO-TPE", "nsga2": "NSGA-II", "mopso": "MOPSO", "who": "WHO", "seq": "MOPSO-WHO"}
COL = {"random": "#7F7F7F", "optuna": "#0072B2", "nsga2": "#009E73", "mopso": "#56B4E9", "who": "#CC79A7", "seq": "#D55E00"}
REF_LEAVES = 3100
DATA = {"UCI household": ("results", 0.4565130704546314),
        "Electricity": ("results_electricity_31feat",
                        json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_rmse"])}

def norm(h, ref, lo_f=0.90, r_f=1.05, rl_f=2.0, lo_leaf=100):
    f1 = (h.rmse.values - lo_f * ref) / ((r_f - lo_f) * ref)
    f2 = (np.log10(h.leaves.values) - np.log10(lo_leaf)) / (np.log10(rl_f * REF_LEAVES) - np.log10(lo_leaf))
    return np.c_[np.clip(f1, 0, None), np.clip(f2, 0, None)]

def hv2d(F):
    F = F[np.all(F < 1, axis=1)]
    if len(F) == 0: return 0.0
    F = F[np.argsort(F[:, 0])]; h, best = 0.0, 1.0
    for x, y in F:
        if y < best: h += (1 - x) * (best - y); best = y
    return h

EVALS = range(10, 101, 10)
conv = []
for ds, (folder, ref) in DATA.items():
    for m in METHODS:
        C = np.array([[hv2d(norm(pd.read_csv(f"{ROOT}/{folder}/final/{m}_seed{s}.csv",
                                             float_precision="round_trip").iloc[:k], ref))
                       for k in EVALS] for s in range(1, 11)])
        for j, k in enumerate(EVALS):
            conv.append(dict(dataset=ds, method=m, evals=k, mean=C[:, j].mean(),
                             se=C[:, j].std(ddof=1) / np.sqrt(10)))
conv = pd.DataFrame(conv)
conv.to_csv(f"{ROOT}/hv_convergence_fig2.csv", index=False)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.direction": "in", "ytick.direction": "in"})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.45))
for ax, (letter, ds) in zip(axes, [("a", "UCI household"), ("b", "Electricity")]):
    for m in METHODS:
        d = conv[(conv.dataset == ds) & (conv.method == m)]
        ax.fill_between(d.evals, d["mean"] - d.se, d["mean"] + d.se, color=COL[m], alpha=0.2, lw=0)
        ax.plot(d.evals, d["mean"], "-o", color=COL[m], ms=2.5,
                lw=1.8 if m == "seq" else 1.0, label=LABEL[m])
    ax.set_title(f"({letter}) {ds}"); ax.set_xlabel("Evaluations"); ax.set_xticks([20, 40, 60, 80, 100])
axes[0].set_ylabel("Hypervolume")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=True, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.savefig(f"{ROOT}/Fig02_hypervolume_colab.png", dpi=600)
plt.show()
print(conv[conv.evals == 100].pivot(index="method", columns="dataset", values="mean").round(3))

# ===== Fig. 3: test RMSE versus model size =====
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.lines import Line2D
ROOT = "/content/drive/MyDrive/mopso_revisi"
TRUNC_ELEC = ("https://raw.githubusercontent.com/aldicahyamuhammad/mopso-who-lightgbm-load-forecasting/"
              "main/supplementary/tables/T_truncation_electricity.csv")

rd = lambda p: pd.read_csv(p, float_precision="round_trip")
METHODS = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
LABEL = {"random": "RS", "optuna": "MO-TPE", "nsga2": "NSGA-II", "mopso": "MOPSO", "who": "WHO", "seq": "MOPSO-WHO"}
COL = {"random": "#7F7F7F", "optuna": "#0072B2", "nsga2": "#009E73", "mopso": "#56B4E9", "who": "#CC79A7", "seq": "#D55E00"}
bounds = json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))
D = {"UCI": dict(title="UCI household", unit="kW", folder="results", base="results/baselines.csv", narrow="lgbm", wide="lgbm_wide",
                 default_test=0.4688540079274437, mx=0.10, my=0.14),
     "Electricity": dict(title="Electricity", unit="MW", folder="results_electricity_31feat", base="results_electricity_31feat/baselines_electricity.csv",
                         narrow="lightgbm", wide="lightgbm_wide", default_test=bounds["ref_test"], mx=0.17, my=0.2)}
tw = rd(f"{ROOT}/results/truncation_wide.csv")
tw = tw[tw.dataset == "UCI"].groupby("frac").agg(leaves=("leaves", "median"), test=("test", "median")).reset_index()
te = rd(TRUNC_ELEC)
TRUNC = {"UCI": tw[tw.frac >= 0.2], "Electricity": te[te.frac >= 0.2]}
LBL = {("UCI", "Default"): dict(xytext=(5, 3), ha="left", va="bottom"),
       ("UCI", "Narrow"): dict(xytext=(0, -16), ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=0.6, color="black", shrinkA=0, shrinkB=3)),
       ("UCI", "Wide"): dict(xytext=(0, 6), ha="center", va="bottom"),
       ("Electricity", "Default"): dict(xytext=(5, 3), ha="left", va="bottom"),
       ("Electricity", "Narrow"): dict(xytext=(6, 0), ha="left", va="center"),
       ("Electricity", "Wide"): dict(xytext=(0, -6), ha="center", va="top")}

points = []
for ds, c in D.items():
    S = rd(f"{ROOT}/{c['folder']}/selected_test.csv")
    for (kind, m), g in S.groupby(["kind", "method"]):
        points.append(dict(dataset=ds, kind=kind, method=m, leaves=g.leaves.median(), test=g.test.median()))
    B = rd(f"{ROOT}/{c['base']}")
    narrow_leaves = rd(f"{ROOT}/results/baseline_lgbm_leaves.csv").leaves.median() if ds == "UCI" else B[B.model == c["narrow"]].leaves.median()
    points += [dict(dataset=ds, kind="Default", method="", leaves=3100, test=c["default_test"]),
               dict(dataset=ds, kind="Narrow", method="", leaves=narrow_leaves, test=B[B.model == c["narrow"]].test.median()),
               dict(dataset=ds, kind="Wide", method="", leaves=B[B.model == c["wide"]].leaves.median(), test=B[B.model == c["wide"]].test.median())]
P = pd.DataFrame(points)
P.to_csv(f"{ROOT}/fig3_points.csv", index=False)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "xtick.direction": "in", "ytick.direction": "in"})
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
for ax, ds, lt in zip(axs, ("UCI", "Electricity"), "ab"):
    p = P[P.dataset == ds]
    ax.plot(TRUNC[ds].leaves, TRUNC[ds].test, ls="--", color="#555555", lw=0.9, zorder=2)
    for m in METHODS:
        for kind, mk in (("accurate", "o"), ("compact", "s")):
            r = p[(p.method == m) & (p.kind == kind)].iloc[0]
            ax.scatter(r.leaves, r.test, marker=mk, s=30, facecolor=COL[m] if kind == "accurate" else "white",
                       edgecolor=COL[m], lw=1.2, zorder=4)
    for name, mk in (("Default", "*"), ("Narrow", "D"), ("Wide", "^")):
        r = p[p.kind == name].iloc[0]
        ax.scatter(r.leaves, r.test, marker=mk, s=70 if mk == "*" else 32, color="black", zorder=5)
        ax.annotate(name, (r.leaves, r.test), textcoords="offset points", fontsize=7.5, zorder=6, **LBL[(ds, name)])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1000, 2000, 5000, 10000, 20000, 40000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k"))
    ax.set_xlabel("Total leaves (median, log scale)"); ax.set_ylabel(f"Test RMSE ({D[ds]['unit']}, median)")
    ax.set_title(f"({lt}) {D[ds]['title']}: test error versus model size")
    ax.margins(x=D[ds]["mx"], y=D[ds]["my"])
hd = [Line2D([], [], marker="o", ls="", color=COL[m], label=LABEL[m], ms=5) for m in METHODS]
hd += [Line2D([], [], marker="o", ls="", color="#555555", label="Accurate", ms=5),
       Line2D([], [], marker="s", ls="", mfc="white", mec="#555555", label="Compact", ms=5),
       Line2D([], [], ls="--", color="#555555", lw=0.9, label="Truncated wide")]
fig.legend(handles=hd, loc="lower center", ncol=9, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=0.8, handlelength=1.6)
fig.tight_layout(w_pad=1.4, rect=(0, 0.105, 1, 1))
fig.savefig(f"{ROOT}/Fig03_test_rmse_vs_leaves_colab.png", dpi=600)
plt.show()

# ===== Fig. 4: smallest model within a validation tolerance =====
ROOT = "/content/drive/MyDrive/mopso_revisi"
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
METHODS = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
LABEL = {"random": "RS", "optuna": "MO-TPE", "nsga2": "NSGA-II", "mopso": "MOPSO", "who": "WHO", "seq": "MOPSO-WHO"}
COL = {"random": "#7F7F7F", "optuna": "#0072B2", "nsga2": "#009E73", "mopso": "#56B4E9", "who": "#CC79A7", "seq": "#D55E00"}
REF_LEAVES = 3100
DATA = {"UCI household": ("results", 0.4565130704546314),
        "Electricity": ("results_electricity_31feat", json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_rmse"])}
rows = []
for ds, (folder, ref) in DATA.items():
    for m in METHODS:
        for s in range(1, 11):
            F = pd.read_csv(f"{ROOT}/{folder}/final/{m}_seed{s}.csv", float_precision="round_trip")
            for t in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05):
                ok = F[F.rmse <= ref * (1 + t)]       # smallest model within the validation tolerance
                rows.append(dict(dataset=ds, method=m, seed=s, tol=t, leaves_ratio=ok.leaves.min() / REF_LEAVES if len(ok) else np.nan))
TOL = pd.DataFrame(rows); TOL.to_csv(f"{ROOT}/fig4_tolerance.csv", index=False)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "xtick.direction": "in", "ytick.direction": "in"})
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
for ax, (lt, ds) in zip(axs, [("a", "UCI household"), ("b", "Electricity")]):
    d = TOL[TOL.dataset == ds]
    ax.axhline(1, color="#777777", ls=":", lw=0.9, zorder=1); ax.axvline(1, color="#9A9A9A", ls="-", lw=0.6, zorder=0)
    for m in METHODS:
        g = d[d.method == m].groupby("tol").leaves_ratio.median()
        ax.plot(100 * g.index, g.values, color=COL[m], lw=1.6 if m == "seq" else 0.9, marker="o", ms=2.4, label=LABEL[m], zorder=3 if m == "seq" else 2)
    ax.set_ylabel("Leaves / default"); ax.set_title(f"({lt}) {ds}")
    ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_xlim(-0.2, 5.2); ax.margins(y=0.08)
axs[1].set_xlabel("Allowed increase in validation RMSE (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(h_pad=0.4, rect=(0, 0.125, 1, 1))
fig.savefig(f"{ROOT}/Fig04_tolerance_colab.png", dpi=600)
plt.show()

# ===== Fig. 5: SHAP stability (tables from the GitHub repository) =====
ROOT = "/content/drive/MyDrive/mopso_revisi"
import re, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
GH = "https://raw.githubusercontent.com/aldicahyamuhammad/mopso-who-lightgbm-load-forecasting/main/supplementary/tables/"
COL_SEQ = "#D55E00"; KC = {"accurate": COL_SEQ, "compact": "#0072B2"}
UNIT = {"UCI": "kW", "Electricity": "MW"}; TITLE = {"UCI": "UCI household", "Electricity": "Electricity"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "xtick.direction": "in", "ytick.direction": "in"})
def nice(ds, f):                                           # readable feature names
    if ds == "UCI":
        m = re.match(r"(.+)_lag(\d+)$", f)
        if m:
            base = {"Global_active_power": "Active power", "Global_intensity": "Intensity", "Voltage": "Voltage",
                    "Global_reactive_power": "Reactive power", "Sub_metering_1": "Sub-metering 1",
                    "Sub_metering_2": "Sub-metering 2", "Sub_metering_3": "Sub-metering 3"}[m.group(1)]
            k = int(m.group(2)); return f"{base} (t)" if k == 0 else f"{base} (t\u2212{k})"
        return {"gap_roll24": "Active power, 24-h mean", "hr_sin": "Hour, sine", "hr_cos": "Hour, cosine",
                "dw_sin": "Weekday, sine", "dw_cos": "Weekday, cosine"}[f]
    m = re.match(r"lag(\d+)$", f)
    if m: k = int(m.group(1)); return "Load (t)" if k == 0 else f"Load (t\u2212{k})"
    if f == "snaive24": return "Load (t\u221223)"
    if f == "snaive168": return "Load (t\u2212167)"
    m = re.match(r"d(\d+)$", f)
    if m: return f"Difference, {m.group(1)} h"
    m = re.match(r"r(mean|std|min|max)(\d+)$", f)
    if m: return f"{m.group(2)}-h rolling {dict(mean='mean', std='SD', min='min', max='max')[m.group(1)]}"
    return {"hr_sin": "Hour, sine", "hr_cos": "Hour, cosine", "dow_sin": "Weekday, sine", "dow_cos": "Weekday, cosine",
            "mo_sin": "Month, sine", "mo_cos": "Month, cosine", "is_weekend": "Weekend"}[f]

L = pd.read_csv(GH + "new_runs/shap_importance_all.csv", float_precision="round_trip")   # mean |SHAP| per feature and model
R = pd.read_csv(GH + "T_shap_permodel.csv", float_precision="round_trip")                # Spearman rho with the default, 238 models
TICKS = {"UCI": [0.02, 0.05, 0.1, 0.2, 0.5], "Electricity": [0.3, 1, 3, 10, 30]}
fig = plt.figure(figsize=(7.16, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.82], wspace=0.95, left=0.165, right=0.945, top=0.9, bottom=0.185)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[0, j]); g = L[L.dataset == ds]
    d0 = g[g.method == "default"].set_index("feature").v; top = d0.nlargest(10).index.tolist()
    yy = np.arange(len(top))[::-1]; lo, hi = d0[top].min(), d0[top].max()
    ax.plot(d0[top].values, yy + 0.22, "s", ms=3.4, color="black", label="Default", zorder=3)
    for off, kind in ((-0.22, "accurate"), (-0.44, "compact")):
        W = g[(g.method == "seq") & (g.kind == kind)].pivot_table(index="feature", columns="seed", values="v").loc[top]
        m_, s_ = W.mean(axis=1).values, W.std(axis=1, ddof=1).values
        lo, hi = min(lo, (m_ - s_).min()), max(hi, (m_ + s_).max())
        ax.errorbar(m_, yy + 0.22 + off, xerr=s_, fmt="o", ms=3.0, color=KC[kind], elinewidth=0.9, capsize=1.5, label=kind.capitalize(), zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels([nice(ds, t) for t in top], fontsize=7.5)
    ax.set_ylim(-0.8, len(top) - 0.3); ax.set_xscale("log"); ax.set_xlim(lo * 0.8, hi * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(TICKS[ds])); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in TICKS[ds]]))
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel(f"Mean |SHAP| ({UNIT[ds]})")
    ax.set_title(f"({'ab'[j]}) {TITLE[ds]}")
    if j == 0: ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
ax = fig.add_subplot(gs[0, 2]); rng = np.random.default_rng(1)
for i, (ds, kind) in enumerate([("UCI", "accurate"), ("UCI", "compact"), ("Electricity", "accurate"), ("Electricity", "compact")]):
    a = R[(R.dataset == ds) & (R.kind == kind)]
    ax.scatter(i + rng.uniform(-0.28, 0.28, len(a)), a.rho, s=5, color="0.75", lw=0, zorder=1)          # all optimizers
    s_ = a[a.method == "seq"]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(s_)), s_.rho, s=11, color=KC[kind], lw=0, zorder=3)     # MOPSO-WHO
    ax.plot([i - 0.3, i + 0.3], [s_.rho.median()] * 2, color="black", lw=1.2, zorder=4)
ax.set_xticks(range(4)); ax.set_xticklabels(["UCI\nacc.", "UCI\ncmp.", "Elec.\nacc.", "Elec.\ncmp."], fontsize=7.5)
ax.set_xlim(-0.6, 3.6); ax.set_ylim(0.70, 1.0); ax.set_ylabel("Spearman \u03c1 with default"); ax.set_title("(c) Rank agreement")
fig.savefig(f"{ROOT}/Fig05_shap_stability_colab.png", dpi=600)
plt.show()

# ===== Fig. 6: local SHAP structure (per-row values from the GitHub repository) =====
ROOT = "/content/drive/MyDrive/mopso_revisi"
import io, urllib.request
from matplotlib.colors import LinearSegmentedColormap
Z = np.load(io.BytesIO(urllib.request.urlopen(GH + "new_runs/shap_rows_seq.npz").read()))   # per-row SHAP values (14 MB)
CMAP = LinearSegmentedColormap.from_list("bwr_cb", ["#2166AC", "#B2B2B2", "#B2182B"])
REP = {"UCI": 5, "Electricity": 1}                          # seed of the accurate model shown in (a) and (b)
def swarm_offsets(v, nbins=60, width=0.36):
    v = np.asarray(v); edges = np.linspace(v.min(), v.max() + 1e-12, nbins + 1)
    b = np.clip(np.digitize(v, edges) - 1, 0, nbins - 1); off = np.zeros(len(v)); cnt = np.bincount(b, minlength=nbins)
    step = width / max(cnt.max() / 2, 1)
    for k in range(nbins):
        idx = np.where(b == k)[0]
        if len(idx) == 0: continue
        idx = idx[np.argsort(v[idx])]
        for r, i in enumerate(idx): off[i] = ((r + 1) // 2) * step * (1 if r % 2 else -1)
    return off
fig = plt.figure(figsize=(7.16, 4.3))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.45, wspace=0.95, left=0.175, right=0.925, top=0.95, bottom=0.085)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[0, j]); f = list(Z[f"{ds}_features"]); X = Z[f"{ds}_X"]
    P = Z[f"{ds}_seq_accurate_{REP[ds]}"]; top = np.argsort(-np.abs(P).mean(0))[:10]
    for r, jf in enumerate(top):
        v = P[:, jf]; pct = pd.Series(X[:, jf]).rank(pct=True).values
        ax.scatter(v, len(top) - 1 - r + swarm_offsets(v), c=pct, cmap=CMAP, vmin=0, vmax=1, s=2.0, lw=0, rasterized=True)
    ax.axvline(0, color="0.4", lw=0.6, zorder=0)
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels([nice(ds, f[t]) for t in top], fontsize=7.5)
    ax.set_ylim(-0.7, len(top) - 0.3); ax.set_xlabel(f"SHAP value ({UNIT[ds]})"); ax.set_title(f"({'ab'[j]}) {TITLE[ds]}, accurate model")
    if j == 1: top_ax = ax
pos = top_ax.get_position()
cax = fig.add_axes([pos.x1 + 0.018, pos.y0 + 0.1 * pos.height, 0.011, 0.8 * pos.height])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP), cax=cax, ticks=[0, 1])
cb.ax.set_yticklabels(["Low", "High"], fontsize=7); cb.ax.tick_params(length=0, pad=1.5); cb.set_label("Feature value", fontsize=7, labelpad=-6)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[1, j]); f = list(Z[f"{ds}_features"]); ip = int(np.argmax(Z[f"{ds}_y"]))   # peak-load hour of the test set
    phi0 = Z[f"{ds}_default"][ip]; top = np.argsort(-np.abs(phi0))[:8]; yy = np.arange(len(top))[::-1]; hgt = 0.26
    ax.barh(yy + hgt, phi0[top], height=hgt, color="black", label="Default")
    for k, kind in enumerate(("accurate", "compact")):
        A = np.array([Z[f"{ds}_seq_{kind}_{s}"][ip] for s in range(1, 11)])[:, top]
        ax.barh(yy - k * hgt, A.mean(0), height=hgt, xerr=A.std(0, ddof=1), color=KC[kind], ecolor="0.25",
                error_kw=dict(elinewidth=0.7, capsize=1.2), label=kind.capitalize())
    ax.axvline(0, color="0.4", lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([nice(ds, f[t]) for t in top], fontsize=7.5); ax.set_ylim(-0.75, len(top) - 0.2)
    ax.set_xlabel(f"SHAP value ({UNIT[ds]})"); ax.set_title(f"({'cd'[j]}) {TITLE[ds]}, peak-load hour")
    if j == 0: ax.legend(loc="lower right", fontsize=7, handlelength=1.0, handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
fig.savefig(f"{ROOT}/Fig06_shap_local_colab.png", dpi=600)
plt.show()
