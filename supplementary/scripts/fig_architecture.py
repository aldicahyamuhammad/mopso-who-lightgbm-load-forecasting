"""Fig. 1: benchmark protocol (schematic, no results). Standalone matplotlib with an OriginPro-like template:
Liberation Sans (Arial metrics), 0.8-pt dark-grey outlines, 7-pt text. Checks that every text stays inside its box
and that no two texts overlap."""
import itertools
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "savefig.dpi": 600})
EDGE = "#3C3C3C"; FS = 7.0; G = 0.015
COL = {"random": "#7F7F7F", "optuna": "#0072B2", "nsga2": "#009E73", "mopso": "#56B4E9", "who": "#CC79A7", "seq": "#D55E00"}
W, H = 7.16, 4.11
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
boxes, texts = [], []


def tint(hexc, a=0.18):
    c = mpl.colors.to_rgb(hexc); return tuple(1 - a * (1 - x) for x in c)


def band(x0, y0, x1, y1, title):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05", fc="#F4F4F4", ec="#8C8C8C", lw=0.8))
    texts.append(ax.text(x0 + 0.08, y1 - 0.06, title, ha="left", va="top", fontsize=8, fontweight="bold"))


def box(x0, y0, x1, y1, text, fc="white", bold_first=True, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.035", fc=fc, ec=ec, lw=0.8))
    lines = text.split("\n")
    if bold_first:
        ts = [ax.text((x0 + x1) / 2, y1 - 0.045, lines[0], ha="center", va="top", fontsize=FS, fontweight="bold")]
        if len(lines) > 1:
            ts.append(ax.text((x0 + x1) / 2, y1 - 0.165, "\n".join(lines[1:]), ha="center", va="top", fontsize=FS, linespacing=1.2))
    else:
        ts = [ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.2)]
    boxes.append(((x0, y0, x1, y1), ts)); texts.extend(ts)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=EDGE, linestyle=ls, shrinkA=0, shrinkB=0, zorder=3))


def line(xs, ys, ls="-"):
    ax.plot(xs, ys, color=EDGE, lw=0.9, ls=ls, solid_capstyle="butt", zorder=3)


def dot(x, y):
    ax.add_patch(Circle((x, y), 0.022, color=EDGE, zorder=4))


def label(x, y, s, **kw):
    kw.setdefault("ha", "left"); kw.setdefault("va", "center")
    t = ax.text(x, y, s, fontsize=FS, **kw); texts.append(t); return t


# ---------------- Phase 1 ----------------
band(0.05, 3.40, 6.84, 4.07, "Phase 1   Data preparation")
y0, y1 = 3.45, 3.88; ym = (y0 + y1) / 2
P1 = [(0.15, 1.95), (2.17, 3.32), (3.54, 4.99), (5.21, 6.74)]
box(0.15, y0, 1.95, y1, "Raw load series\nUCI: 1-min, one household\nElectricity: 15-min, 313 clients")
box(2.17, y0, 3.32, y1, "Cleaning\ngap handling,\nhourly aggregation")
box(3.54, y0, 4.99, y1, "Feature construction\nlag, rolling, calendar\n54 (UCI), 31 (Electricity)")
box(5.21, y0, 6.74, y1, "Chronological split")
rw = (6.74 - 5.21 - 0.08 - 2 * 0.025) / 3
for i, (lab, c) in enumerate((("training", "#E6E6E6"), ("validation", "#CFE3F2"), ("test", "#F6D7C3"))):
    xx = 5.25 + i * (rw + 0.025)
    ax.add_patch(Rectangle((xx, 3.50), rw, 0.22, fc=c, ec="none", zorder=2))
    texts.append(ax.text(xx + rw / 2, 3.61, lab, ha="center", va="center", fontsize=FS, zorder=3))
for (_, xa), (xb, _) in zip(P1[:-1], P1[1:]):
    arrow(xa + G, ym, xb - G, ym)

# ---------------- Phase 2 ----------------
band(0.05, 1.67, 6.84, 3.28, "Phase 2   Matched-budget bi-objective search: six optimizers, 100 evaluations, seeds 1 to 10")
ty0, ty1 = 2.66, 3.09; tm = (ty0 + ty1) / 2
box(0.15, ty0, 2.15, ty1, "Decoder Δ\n$\\mathbf{x} \\in [0, 1]^{7} \\rightarrow \\boldsymbol{\\theta}$\n(7 LightGBM hyperparameters)")
box(2.55, ty0, 4.45, ty1, "Model fit\nLightGBM($\\boldsymbol{\\theta}$) fitted on the\ntraining period with seed $s$")
box(4.85, ty0, 6.74, ty1, "Objectives (validation period)\n$f_1$ = RMSE$_{\\mathrm{val}}$($\\boldsymbol{\\theta}$)\n$f_2$ = log$_{10}$ $L$($\\boldsymbol{\\theta}$)")
arrow(2.15 + G, tm, 2.55 - G, tm); arrow(4.45 + G, tm, 4.85 - G, tm)
by0, by1 = 1.97, 2.40
OPT = [("RS", "uniform\nsampling", "random"), ("MO-TPE", "Bayesian\n(Parzen)", "optuna"), ("NSGA-II", "evolutionary\npop. 10", "nsga2"),
       ("MOPSO", "swarm\n10 particles", "mopso"), ("WHO", "swarm\n10 horses", "who"), ("MOPSO-WHO", "60 + 40 eval.\n(Alg. 1, 2)", "seq")]
cw, gap, cx0 = 0.70, 0.035, 0.15
for i, (nm, sub, key) in enumerate(OPT):
    a = cx0 + i * (cw + gap)
    box(a, by0, a + cw, by1, f"{nm}\n{sub}", fc=tint(COL[key], 0.22), ec=COL[key])
cx1 = cx0 + 6 * cw + 5 * gap
box(4.85, by0, 6.74, by1, "Evaluation log $\\mathcal{H}$\n100 evaluated configurations\nper optimizer and seed", fc="#FBE3D5")
yj = (by1 + ty0) / 2
line([cx0, cx1], [by1 + 0.06, by1 + 0.06])
arrow(1.10, by1 + 0.06, 1.10, ty0 - G); dot(1.10, by1 + 0.06)
label(1.17, yj + 0.02, "candidate $\\mathbf{x}$", ha="left")
arrow(5.80, ty0 - G, 5.80, by1 + G)
label(5.87, yj, "($\\boldsymbol{\\theta}$, $f_1$, $f_2$)")
yf = 1.75
xm = 2.70; yb = by0 - 0.06
line([cx0, cx1], [yb, yb])
line([5.40, 5.40, xm], [by0 - G, yf, yf]); arrow(xm, yf, xm, yb - 0.004)
label(xm + 0.10, yf + 0.02, "evaluated points guide the next proposals", ha="left", va="bottom")
arrow(5.80, y0 - G, 5.80, ty1 + G)
label(5.87, 3.18, "training, validation")

# ---------------- Phase 3 ----------------
band(0.05, 0.03, 4.37, 1.46, "Phase 3   Fronts and operating points (Algorithm 3)")
my0, my1 = 0.74, 1.17; mm = (my0 + my1) / 2
box(0.15, my0, 2.12, my1, "Search quality\nvalidation and test hypervolume,\nIGD+; Friedman, Wilcoxon-Holm")
box(2.30, my0, 4.27, my1, "Operating points from $\\mathcal{H}$\n$\\boldsymbol{\\theta}_{\\mathrm{acc}}$: lowest RMSE$_{\\mathrm{val}}$\n$\\boldsymbol{\\theta}_{\\mathrm{cmp}}$: fewest leaves, RMSE$_{\\mathrm{val}}$ ≤ 1.01$r$")
box(0.15, 0.09, 4.27, 0.64, "Held-out test\nrefit on the training period (run seed); score once on the test period\nagainst the default model and tuned baselines; latency, truncation,\nrolling origin, and refit on training plus validation data")
arrow(3.26, my0 - G, 3.26, 0.64 + G)
yg, xh, yd = 1.51, 4.05, 1.25
line([6.30, 6.30, xh, xh], [by0 - G, yg, yg, yd])
label(5.18, yg + 0.02, "$\\mathcal{H}$ of every run", ha="center", va="bottom")
arrow(xh, yd, xh, my1 + G); dot(xh, yd)
line([xh, 1.10], [yd, yd]); arrow(1.10, yd, 1.10, my1 + G)

# ---------------- Phase 4 ----------------
band(4.55, 0.03, 6.84, 1.46, "Phase 4   Explanation stability")
box(4.65, my0, 6.74, my1, "TreeSHAP on 1,000 test rows:\ndefault, selected models, and controls\n(accuracy-only tuning, reseeded refits)", bold_first=False)
box(4.65, 0.45, 6.74, 0.64, "Global importance $I_j$ = mean |$\\phi_j$|", bold_first=False)
box(4.65, 0.09, 6.74, 0.37, "Spearman ρ, weighted τ, top-5, $D_{\\mathrm{TV}}$;\nper-row local agreement", bold_first=False)
arrow(5.70, my0 - G, 5.70, 0.64 + G); arrow(5.70, 0.45 - G, 5.70, 0.37 + G)
arrow(4.27 + G, mm, 4.65 - G, mm)
xr = 6.97
line([6.74 + G, xr, xr], [3.61, 3.61, 0.955], ls=(0, (3, 2)))
arrow(xr, 0.955, 6.74 + G, 0.955)
texts.append(ax.text(7.065, 2.30, "test period (Phases 3 and 4 only)", ha="center", va="center", fontsize=FS, rotation=90))

out = "fig_architecture.png"
fig.savefig(out)
fig.canvas.draw(); rend = fig.canvas.get_renderer()
bad = []
for (x0, y0_, x1, y1_), ts in boxes:
    bb = ax.transData.transform([[x0, y0_], [x1, y1_]])
    for t in ts:
        e = t.get_window_extent(rend)
        if e.x0 < bb[0][0] + 2 or e.x1 > bb[1][0] - 2 or e.y0 < bb[0][1] + 2 or e.y1 > bb[1][1] - 2:
            bad.append(t.get_text()[:40])
ext = [t.get_window_extent(rend) for t in texts]
ov = [(texts[i].get_text()[:25], texts[j].get_text()[:25]) for i, j in itertools.combinations(range(len(texts)), 2) if ext[i].overlaps(ext[j])]
fw, fh = fig.bbox.width, fig.bbox.height
outside = [t.get_text()[:30] for t, e in zip(texts, ext) if e.x0 < 0 or e.y0 < 0 or e.x1 > fw or e.y1 > fh]
print("text outside its box:", bad); print("overlapping texts:", ov); print("outside canvas:", outside)
