"""Load the optimizer code of the original study verbatim and set it up for one dataset.

The search functions (decode, f_eval, run_optuna, run_mopso, run_who, run_seq, ...) are taken
unchanged from code cells 12-22 of the authors' Colab notebook (inputs/mopso_revisi_colab.ipynb),
in the same way as the authors' own batch runner (notebook cell 174): only function and class
definitions, imports, and the SPACE/KEYS/LL_LO/LL_HI assignments are executed.

setup(ds) returns a namespace dict in which those functions run on the chosen dataset with the
bounds used in the stored runs. hv_box() is the fixed-box hypervolume reported in the manuscript.
"""
import ast, json, os
import numpy as np, pandas as pd, lightgbm as lgb

ROOT = os.environ.get("MOPSO_ROOT", "/home/claude/work/mopso/mopso_revisi")
HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "inputs", "mopso_revisi_colab.ipynb")
CELLS = [12, 13, 14, 15, 18, 19, 20, 21, 22]
KEEP = {"SPACE", "KEYS", "LL_LO", "LL_HI"}
RES = {"UCI": f"{ROOT}/results", "Electricity": f"{ROOT}/results_electricity_31feat"}
REF = {"UCI": 0.4565130704546314}
L0 = 3100


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def load_data(ds):
    if ds == "UCI":
        d = pd.read_csv(f"{ROOT}/data/hourly_features.csv", index_col=0, float_precision="round_trip")
        TT = [c for c in d.columns if "tgt" in c.lower()][0]; d[TT] = pd.to_datetime(d[TT])
        f = [c for c in d.columns if c not in ("y", TT)]
        tr = d[d[TT] < "2009-07-01"]; va = d[(d[TT] >= "2009-07-01") & (d[TT] < "2010-01-01")]; te = d[d[TT] >= "2010-01-01"]
    else:
        d = pd.read_csv(f"{RES[ds]}/features_electricity.csv", float_precision="round_trip")
        TT = [c for c in d.columns if "tgt" in c.lower()][0]
        f = [c for c in d.columns if c not in ("y", TT)]
        n = len(d); a, b = int(n * 0.65), int(n * 0.78); tr, va, te = d.iloc[:a], d.iloc[a:b], d.iloc[b:]
    return d, TT, f, tr, va, te


def setup(ds):
    nb = json.load(open(NB))
    C = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    clean = lambda s: "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in s.splitlines())
    g = {"np": np, "pd": pd, "lgb": lgb, "rmse": rmse, "__name__": "hpo_core_ns"}
    for i in CELLS:
        body = []
        for n in ast.parse(clean(C[i])).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                body.append(n)
            elif isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id in KEEP
                                                   for tg in n.targets for x in ast.walk(tg)):
                body.append(n)
        exec(compile(ast.Module(body=body, type_ignores=[]), f"cell{i}", "exec"), g)
    d, TT, f, tr, va, te = load_data(ds)
    g.update(Xtr=tr[f], ytr=tr["y"], Xva=va[f], yva=va["y"], Xte=te[f], yte=te["y"], feat_cols=f)
    if ds == "UCI":
        ref = REF["UCI"]
        g.update(RMSE_LO=0.44, RMSE_HI=0.65, LO_RMSE=0.44, LO_LEAF=100, R_RMSE=ref * 1.05, R_LEAF=2 * L0)
    else:
        b = json.load(open(f"{RES[ds]}/bounds.json")); ref = b["ref_rmse"]
        g.update(RMSE_LO=b["RMSE_LO_search"], RMSE_HI=b["RMSE_HI"], LO_RMSE=b["LO_RMSE"], LO_LEAF=b["LO_LEAF"],
                 R_RMSE=b["R_RMSE"], R_LEAF=b["R_LEAF"])
    g["ref_rmse"] = ref; g["ds"] = ds
    return g


def _hv2d(P):
    """Exact 2-D hypervolume of points P (minimisation) against reference (1, 1)."""
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv, best2 = 0.0, 1.0
    for x, y in P:
        if y < best2:
            hv += (1.0 - x) * (best2 - y); best2 = y
    return float(hv)


def hv_box(rmse_val, leaves, ref):
    """Fixed box of the manuscript: RMSE 0.90r..1.05r, log10 leaves 2..log10(2*3100)."""
    u1 = (np.asarray(rmse_val, float) - 0.90 * ref) / (0.15 * ref)
    u2 = (np.log10(np.asarray(leaves, float)) - 2.0) / (np.log10(2 * L0) - 2.0)
    P = np.c_[np.clip(u1, 0, None), np.clip(u2, 0, None)]
    P = P[np.all(P < 1, axis=1)]
    return _hv2d(P)
