"""Extra searches for the revision (resumable; one CSV per run).

Part D (diagnostic, 100 evaluations, seeds 1-10; run on Electricity only, D_UCI was defined but stopped
for lack of compute time after one seed, which is not reported): sequential MOPSO-WHO with
  seq_arch  archive-preserving hand-over only,
  seq_dup   duplicate rejection only,
  seq_ap    both changes.
Part C (budget sensitivity, 300 evaluations, seeds 1-10, Electricity): MOPSO-WHO with 180 + 120
  evaluations, MOPSO, MO-TPE and NSGA-II (population 10, 30 generations). Search code and bounds as in
  the stored runs (hpo_core.setup). The C_UCI part was defined but not run for lack of compute time.
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_core import setup, hv_box, RES
from mopso_who_variant import make_variants

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "new_runs", "searches")
os.makedirs(OUT, exist_ok=True)
SEEDS = range(1, 11)
PARTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["D_Electricity", "D_UCI", "C_Electricity", "C_UCI"]


def jobs_for(part, g, var):
    kind, ds = part.split("_")
    if kind == "D":
        return {"seq_arch": lambda s: var(s, True, False), "seq_dup": lambda s: var(s, False, True),
                "seq_ap": lambda s: var(s, True, True)}
    J = {"seq300": lambda s: g["run_seq"](s, n_mopso_iter=17, n_who_iter=12),
         "mopso300": lambda s: g["run_mopso"](s, n_iter=29)[0],
         "optuna300": lambda s: g["run_optuna"](s, budget=300)}
    if ds == "Electricity":
        J["nsga2300"] = lambda s: g["run_nsga2"](s, budget=300)
    return J


t_all = time.time()
for part in PARTS:
    ds = part.split("_")[1]
    g = setup(ds); var = make_variants(g)
    if part.startswith("D") and ds == "Electricity":
        h = var(1, False, False)
        st = pd.read_csv(f"{RES[ds]}/final/seq_seed1.csv", float_precision="round_trip")
        assert np.allclose(h.rmse.values, st.rmse.values, rtol=0, atol=1e-12) and (h.leaves.values == st.leaves.values).all(), \
            "variant with both switches off does not reproduce the stored MOPSO-WHO run"
        print("check: variant(off, off) reproduces stored MOPSO-WHO seed 1 on Electricity", flush=True)
    for name, fn in jobs_for(part, g, var).items():
        for s in SEEDS:
            f = f"{OUT}/{ds}_{name}_seed{s}.csv"
            if os.path.exists(f):
                continue
            t0 = time.time(); h = fn(s)
            h.to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)
            print(f"{ds} {name} seed {s}: n={len(h)} HV={hv_box(h.rmse, h.leaves, g['ref_rmse']):.4f} "
                  f"unique={h.drop_duplicates(subset=g['KEYS']).shape[0]} {time.time() - t0:.0f}s "
                  f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
print("DONE", flush=True)
