"""Final-layout versions of Figs. 2 to 6 for the 16-page manuscript (14 December 2026).
Same data and drawing code as the earlier versions; only figure sizes, legend spacing and two label
positions in Fig. 3 changed. Run from the results folder; fig_setup.py defines the data paths (ROOT, TB),
colours, labels and the plotting helpers (origin_style, frame, ttl, check)."""
exec(open("supp_scripts/fig_setup.py").read())
import re, json
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, FuncFormatter, NullLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

Z = np.load("tables/new_runs/shap_rows_seq.npz")
L = pd.read_csv("tables/new_runs/shap_importance_all.csv")
R = pd.read_csv("tables/T_shap_permodel.csv")
UNIT = {"UCI": "kW", "Electricity": "MW"}
KC = {"default": "black", "accurate": COL["seq"], "compact": "#0072B2"}
groups = [("UCI", "accurate"), ("UCI", "compact"), ("Electricity", "accurate"), ("Electricity", "compact")]
TICKS = {"UCI": [0.02, 0.05, 0.1, 0.2, 0.5], "Electricity": [0.3, 1, 3, 10, 30]}
CMAP = LinearSegmentedColormap.from_list("bwr_cb", ["#2166AC", "#B2B2B2", "#B2182B"])
REP = {"UCI": 5, "Electricity": 1}


def nice(ds, f):
    if ds == "UCI":
        m = re.match(r"(.+)_lag(\d+)$", f)
        if m:
            base = {"Global_active_power": "Active power", "Global_intensity": "Intensity", "Voltage": "Voltage",
                    "Global_reactive_power": "Reactive power", "Sub_metering_1": "Sub-metering 1",
                    "Sub_metering_2": "Sub-metering 2", "Sub_metering_3": "Sub-metering 3"}[m.group(1)]
            k = int(m.group(2)); return f"{base} (t)" if k == 0 else f"{base} (t−{k})"
        return {"gap_roll24": "Active power, 24-h mean", "hr_sin": "Hour, sine", "hr_cos": "Hour, cosine",
                "dw_sin": "Weekday, sine", "dw_cos": "Weekday, cosine"}[f]
    m = re.match(r"lag(\d+)$", f)
    if m: k = int(m.group(1)); return "Load (t)" if k == 0 else f"Load (t−{k})"
    if f == "snaive24": return "Load (t−23)"
    if f == "snaive168": return "Load (t−167)"
    m = re.match(r"d(\d+)$", f)
    if m: return f"Difference, {m.group(1)} h"
    m = re.match(r"r(mean|std|min|max)(\d+)$", f)
    if m: return f"{m.group(2)}-h rolling {dict(mean='mean', std='SD', min='min', max='max')[m.group(1)]}"
    return {"hr_sin": "Hour, sine", "hr_cos": "Hour, cosine", "dow_sin": "Weekday, sine", "dow_cos": "Weekday, cosine",
            "mo_sin": "Month, sine", "mo_cos": "Month, cosine", "is_weekend": "Weekend"}[f]


def swarm_offsets(v, nbins=60, width=0.36):
    v = np.asarray(v); edges = np.linspace(v.min(), v.max() + 1e-12, nbins + 1)
    b = np.clip(np.digitize(v, edges) - 1, 0, nbins - 1); off = np.zeros(len(v)); cnt = np.bincount(b, minlength=nbins)
    step = width / max(cnt.max() / 2, 1)
    for k in range(nbins):
        idx = np.where(b == k)[0]
        if len(idx) == 0: continue
        idx = idx[np.argsort(v[idx])]
        for r, i in enumerate(idx):
            off[i] = ((r + 1) // 2) * step * (1 if r % 2 else -1)
    return off


# ---------------- Fig. 2: hypervolume during the search (single column) ----------------
origin_style()
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.3))
for ax, ds, lt in zip(axs, ("UCI", "Electricity"), "ab"):
    for m in M:
        c = CONV[(CONV.dataset == ds) & (CONV.method == m)]
        ax.fill_between(c.evals, c["mean"] - c.se, c["mean"] + c.se, color=COL[m], alpha=0.14, lw=0)
        ax.plot(c.evals, c["mean"], color=COL[m], lw=1.5 if m == "seq" else 0.9, marker="o", ms=2.0, label=LAB[m], zorder=3 if m == "seq" else 2)
    ax.set_xlabel("Evaluations", labelpad=2)
    ax.set_xticks([20, 40, 60, 80, 100]); ax.set_xlim(5, 105)
    ttl(ax, f"({lt}) {SHORT[ds]}"); frame(ax, minor_x=False)
axs[0].set_ylabel("Hypervolume")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.0, fontsize=7)
fig.tight_layout(w_pad=0.6, rect=(0, 0.155, 1, 1))
fig.savefig("fig_hv_column.png"); check(fig, "fig_hv_column.png", 3.5); plt.close(fig)

# ---------------- Fig. 3: test error versus model size ----------------
SEL = pd.read_csv(f"{TB}/T_selected_summary.csv"); BL = pd.read_csv(f"{TB}/T_baselines.csv"); TR = pd.read_csv(f"{TB}/T_truncation_uci.csv")
REFT = {"UCI": 0.4688540079274437, "Electricity": json.load(open(f"{ROOT}/results_electricity_31feat/bounds.json"))["ref_test"]}
BASE_RAW = {"UCI": pd.read_csv(f"{ROOT}/results/baselines.csv", float_precision="round_trip"),
            "Electricity": pd.read_csv(f"{ROOT}/results_electricity_31feat/baselines_electricity.csv", float_precision="round_trip")}
BNAME = {"UCI": ("lgbm", "lgbm_wide"), "Electricity": ("lightgbm", "lightgbm_wide")}
TE = pd.read_csv("tables/T_truncation_electricity.csv")
TRUNC = {"UCI": TR[TR.frac >= 0.2], "Electricity": TE[TE.frac >= 0.2]}
LBL = {("UCI", "Default"): dict(xytext=(5, 3), ha="left", va="bottom"),
       ("UCI", "Narrow"): dict(xytext=(0, -16), ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=0.6, color="black", shrinkA=0, shrinkB=3)),
       ("UCI", "Wide"): dict(xytext=(0, 6), ha="center", va="bottom"),
       ("Electricity", "Default"): dict(xytext=(5, 3), ha="left", va="bottom"),
       ("Electricity", "Narrow"): dict(xytext=(6, 0), ha="left", va="center"),
       ("Electricity", "Wide"): dict(xytext=(0, -6), ha="center", va="top")}
origin_style()
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
for ax, ds, lt in zip(axs, ("UCI", "Electricity"), "ab"):
    s = SEL[SEL.dataset == ds]
    ax.plot(TRUNC[ds].leaves, TRUNC[ds].test, ls="--", color="#555555", lw=0.9, zorder=2)
    for m in M:
        for k, mk in (("accurate", "o"), ("compact", "s")):
            r = s[(s.method == m) & (s.kind == k)].iloc[0]
            ax.scatter(r.leaves_median, r.test_median, marker=mk, s=30, facecolor=COL[m] if k == "accurate" else "white", edgecolor=COL[m], lw=1.2, zorder=4)
    b = BL[BL.dataset == ds]; B0 = BASE_RAW[ds]
    pts = [("Default", 3100, REFT[ds], "*"),
           ("Narrow", float(b[b.model == "LightGBM, narrow"].leaves_median.iloc[0]), float(B0[B0.model == BNAME[ds][0]].test.median()), "D"),
           ("Wide", float(b[b.model == "LightGBM, wide"].leaves_median.iloc[0]), float(B0[B0.model == BNAME[ds][1]].test.median()), "^")]
    for name, x, yv, mk in pts:
        ax.scatter(x, yv, marker=mk, s=70 if mk == "*" else 32, color="black", zorder=5)
        ax.annotate(name, (x, yv), textcoords="offset points", fontsize=7.5, zorder=6, **LBL[(ds, name)])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1000, 2000, 5000, 10000, 20000, 40000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v/1000:g}k"))
    ax.set_xlabel("Total leaves (median, log scale)", labelpad=2); ax.set_ylabel(f"Test RMSE ({UNIT[ds]}, median)")
    ttl(ax, f"({lt}) {SHORT[ds]}: test error versus model size")
    ax.margins(x=0.10 if ds == "UCI" else 0.17, y=0.14 if ds == "UCI" else 0.2); frame(ax, minor_x=False)
hd = [Line2D([], [], marker="o", ls="", color=COL[m], label=LAB[m], ms=5) for m in M]
hd += [Line2D([], [], marker="o", ls="", mfc="#555555", mec="#555555", label="Accurate", ms=5), Line2D([], [], marker="s", ls="", mfc="white", mec="#555555", label="Compact", ms=5),
       Line2D([], [], ls="--", color="#555555", lw=0.9, label="Truncated wide")]
fig.legend(handles=hd, loc="lower center", ncol=9, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=0.8, handlelength=1.6)
fig.tight_layout(w_pad=1.4, rect=(0, 0.105, 1, 1))
fig.savefig("fig_tradeoff_plane_short.png"); check(fig, "fig_tradeoff_plane_short.png", 7.16); plt.close(fig)

# ---------------- Fig. 4: smallest model within a validation tolerance ----------------
origin_style()
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
for ax, ds, lt in zip(axs, ("UCI", "Electricity"), "ab"):
    d = TOLD[TOLD.dataset == ds]
    ax.axhline(1, color="#777777", ls=":", lw=0.9, zorder=1); ax.axvline(1, color="#9A9A9A", ls="-", lw=0.6, zorder=0)
    for m in M:
        g = d[d.method == m].groupby("tol").leaves_ratio.median()
        ax.plot(100 * g.index, g.values, color=COL[m], lw=1.6 if m == "seq" else 0.9, marker="o", ms=2.4, label=LAB[m], zorder=3 if m == "seq" else 2)
    ax.set_ylabel("Leaves / default")
    ttl(ax, f"({lt}) {SHORT[ds]}")
    ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_xlim(-0.2, 5.2); ax.margins(y=0.08); frame(ax)
axs[1].set_xlabel("Allowed increase in validation RMSE (%)", labelpad=2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(h_pad=0.4, rect=(0, 0.125, 1, 1))
fig.savefig("fig_tolerance_short.png"); check(fig, "fig_tolerance_short.png", 3.5); plt.close(fig)

# ---------------- Fig. 5: global importance and rank agreement ----------------
origin_style()
fig = plt.figure(figsize=(7.16, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.82], wspace=0.95, left=0.165, right=0.985, top=0.9, bottom=0.185)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[0, j]); g = L[L.dataset == ds]
    d0 = g[g.method == "default"].set_index("feature").v; top = d0.nlargest(10).index.tolist()
    yy = np.arange(len(top))[::-1]; lo, hi = d0[top].min(), d0[top].max()
    ax.plot(d0[top].values, yy + 0.22, "s", ms=3.4, color="black", label="Default", zorder=3)
    for off, kind in ((-0.22, "accurate"), (-0.44, "compact")):
        x = g[(g.method == "seq") & (g.kind == kind)]
        W = x.pivot_table(index="feature", columns="seed", values="v").loc[top]
        m_, s_ = W.mean(axis=1).values, W.std(axis=1, ddof=1).values
        lo, hi = min(lo, (m_ - s_).min()), max(hi, (m_ + s_).max())
        ax.errorbar(m_, yy + 0.22 + off, xerr=s_, fmt="o", ms=3.0, color=KC[kind], elinewidth=0.9, capsize=1.5, label=kind.capitalize(), zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels([nice(ds, t) for t in top], fontsize=7.5)
    ax.set_ylim(-0.8, len(top) - 0.3); ax.set_xscale("log"); ax.set_xlim(lo * 0.8, hi * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(TICKS[ds])); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in TICKS[ds]]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"Mean |SHAP| ({UNIT[ds]})", labelpad=2)
    frame(ax, minor_y=False); ax.tick_params(axis="y", which="minor", left=False, right=False)
    ttl(ax, f"({'ab'[j]}) {SHORT[ds]}")
axl = fig.axes[0]; h, l = axl.get_legend_handles_labels()
axl.legend(h, l, loc="lower right", fontsize=7, handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
ax = fig.add_subplot(gs[0, 2]); rng = np.random.default_rng(1)
for i, (ds, kind) in enumerate(groups):
    a = R[(R.dataset == ds) & (R.kind == kind)]
    ax.scatter(i + rng.uniform(-0.28, 0.28, len(a)), a.rho, s=5, color="0.75", lw=0, zorder=1)
    s_ = a[a.method == "seq"]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(s_)), s_.rho, s=11, color=KC[kind], lw=0, zorder=3)
    ax.plot([i - 0.3, i + 0.3], [s_.rho.median()] * 2, color="black", lw=1.2, zorder=4)
ax.set_xticks(range(4)); ax.set_xticklabels(["UCI\nacc.", "UCI\ncmp.", "Elec.\nacc.", "Elec.\ncmp."], fontsize=7.5)
ax.set_xlim(-0.6, 3.6); ax.set_ylim(0.70, 1.0); ax.set_ylabel("Spearman ρ with default")
frame(ax, minor_x=False); ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ttl(ax, "(c) Rank agreement")
fig.savefig("fig_shap_short.png"); check(fig, "fig_shap_short.png", 7.16); plt.close(fig)

# ---------------- Fig. 6: direction and local structure of the explanations ----------------
origin_style()
fig = plt.figure(figsize=(7.16, 4.3))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.45, wspace=0.95, left=0.175, right=0.925, top=0.95, bottom=0.085)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[0, j]); f = list(Z[f"{ds}_features"]); X = Z[f"{ds}_X"]
    P = Z[f"{ds}_seq_accurate_{REP[ds]}"]; imp = np.abs(P).mean(0); top = np.argsort(-imp)[:10]
    for r, jf in enumerate(top):
        y0 = len(top) - 1 - r; v = P[:, jf]; pct = pd.Series(X[:, jf]).rank(pct=True).values
        ax.scatter(v, y0 + swarm_offsets(v), c=pct, cmap=CMAP, vmin=0, vmax=1, s=2.0, lw=0, rasterized=True)
    ax.axvline(0, color="0.4", lw=0.6, zorder=0)
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels([nice(ds, f[t]) for t in top], fontsize=7.5)
    ax.set_ylim(-0.7, len(top) - 0.3); ax.set_xlabel(f"SHAP value ({UNIT[ds]})", labelpad=2)
    frame(ax, minor_y=False); ax.tick_params(axis="y", which="minor", left=False, right=False)
    ttl(ax, f"({'ab'[j]}) {SHORT[ds]}, accurate model")
    if j == 1: top_ax = ax
pos = top_ax.get_position()
cax = fig.add_axes([pos.x1 + 0.018, pos.y0 + 0.1 * pos.height, 0.011, 0.8 * pos.height])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP), cax=cax, orientation="vertical", ticks=[0, 1])
cb.ax.set_yticklabels(["Low", "High"], fontsize=7); cb.outline.set_linewidth(0.6); cb.ax.tick_params(length=0, pad=1.5)
cb.set_label("Feature value", fontsize=7, labelpad=-6)
for j, ds in enumerate(("UCI", "Electricity")):
    ax = fig.add_subplot(gs[1, j]); f = list(Z[f"{ds}_features"]); y = Z[f"{ds}_y"]; ip = int(np.argmax(y))
    phi0 = Z[f"{ds}_default"][ip]; top = np.argsort(-np.abs(phi0))[:8]
    yy = np.arange(len(top))[::-1]; hgt = 0.26
    ax.barh(yy + hgt, phi0[top], height=hgt, color="black", label="Default")
    for k, kind in enumerate(("accurate", "compact")):
        A = np.array([Z[f"{ds}_seq_{kind}_{s}"][ip] for s in range(1, 11)])[:, top]
        ax.barh(yy - k * hgt, A.mean(0), height=hgt, xerr=A.std(0, ddof=1), color=KC[kind], ecolor="0.25",
                error_kw=dict(elinewidth=0.7, capsize=1.2), label=kind.capitalize())
    ax.axvline(0, color="0.4", lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([nice(ds, f[t]) for t in top], fontsize=7.5); ax.set_ylim(-0.75, len(top) - 0.2)
    ax.set_xlabel(f"SHAP value ({UNIT[ds]})", labelpad=2); frame(ax, minor_y=False); ax.tick_params(axis="y", which="minor", left=False, right=False)
    ttl(ax, f"({'cd'[j]}) {SHORT[ds]}, peak-load hour")
    if j == 0: ax.legend(loc="lower right", fontsize=7, handlelength=1.0, handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
fig.savefig("fig_shap_local_short.png"); check(fig, "fig_shap_local_short.png", 7.16); plt.close(fig)
