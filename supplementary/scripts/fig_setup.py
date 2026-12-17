import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

import json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, NullLocator
from matplotlib.lines import Line2D
from PIL import Image
print([f for f in sorted({f.name for f in font_manager.fontManager.ttflist}) if "Liberation" in f or "Arial" in f])

ROOT = "/home/claude/work/mopso/mopso_revisi"; TB = "tables"
M = ["random", "optuna", "nsga2", "mopso", "who", "seq"]
LAB = {"random": "RS", "optuna": "MO-TPE", "nsga2": "NSGA-II", "mopso": "MOPSO", "who": "WHO", "seq": "MOPSO-WHO"}
COL = {"random": "#7F7F7F", "optuna": "#0072B2", "nsga2": "#009E73", "mopso": "#56B4E9", "who": "#CC79A7", "seq": "#D55E00"}
DSLAB = {"UCI": "UCI household", "Electricity": "Electricity (313 clients)"}
SANS = "Liberation Sans"

def origin_style():
    """OriginPro-like template: Arial-metric sans font, closed frame, inward major and minor ticks on all four sides."""
    apply_figure_style(frame="boxed", font=SANS, sizes=(8.5, 8, 7.5))
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"], "mathtext.fontset": "custom",
        "mathtext.rm": SANS, "mathtext.it": SANS + ":italic", "mathtext.bf": SANS + ":bold",
        "axes.linewidth": 0.8, "axes.edgecolor": "black", "axes.titleweight": "bold", "axes.titlesize": 8.5,
        "axes.titlelocation": "left", "axes.titlepad": 5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5,
        "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0,
        "legend.borderpad": 0.4, "legend.fontsize": 7.5, "lines.linewidth": 1.2, "savefig.dpi": 400})
    for side in ("top", "right"): mpl.rcParams[f"axes.spines.{side}"] = True

def frame(ax, minor_x=True, minor_y=True):
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.8); s.set_color("black")
    if minor_x and ax.get_xscale() == "linear": ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y and ax.get_yscale() == "linear": ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="both", direction="in", top=True, right=True)

def letter(ax, s, dx=-0.0, dy=1.02):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold")

scratch = pathlib.Path(os.environ["CS_WORKDIR"]) / ".cache"; scratch.mkdir(exist_ok=True)
def check(fig, path, final_w):
    found = {k: v for k, v in render_check(fig, final_width_in=final_w, min_pt=7.0).items() if v}
    im = Image.open(path); dpi = im.info.get("dpi", (400,))[0]
    print(f"{path}: {round(im.size[0] / dpi, 2)} in wide (target {final_w}); findings: {found if found else 'none'}")
    for f in scratch.glob("chk_*.png"): f.unlink()
    for k, box in panel_crops(fig, dpi=dpi).items(): im.crop(box).save(scratch / f"chk_{k}.png")
    ww = round(final_w * 110); im.resize((ww, round(im.height * ww / im.width))).save(scratch / "chk_whole.png")

# ---------------- Fig. 2: data and chronological splits ----------------
du = pd.read_csv(f"{ROOT}/data/hourly_features.csv", index_col=0, float_precision="round_trip"); du["tgt_time"] = pd.to_datetime(du.tgt_time)
se = pd.read_csv(f"{ROOT}/results_electricity_31feat/features_electricity.csv", float_precision="round_trip"); se["tgt_time"] = pd.to_datetime(se.tgt_time)
n = len(se); a, b = int(n * .65), int(n * .78)
split_e = (se.tgt_time.iloc[a], se.tgt_time.iloc[b]); split_u = (pd.Timestamp("2009-07-01"), pd.Timestamp("2010-01-01"))

HVS = {ds: pd.read_csv(f"{TB}/hv_per_seed_{ds}.csv", index_col=0) for ds in ("UCI", "Electricity")}
CONV = pd.read_csv(f"{TB}/T_hv_convergence.csv")
SHORT = {"UCI": "UCI household", "Electricity": "Electricity"}
def ttl(ax, s):
    ax.set_title(s, loc="left", fontsize=8.5, fontweight="bold")
TOLD = pd.read_csv(f"{TB}/T_tolerance_validation.csv")
RO = pd.read_csv(f"{ROOT}/results/rolling_origin_true.csv", float_precision="round_trip")
