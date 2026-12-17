"""Per-row agreement of TreeSHAP explanations between the MOPSO-WHO operating points and the default model
(1,000 test rows per dataset). Writes tables/T_shap_local_agreement.csv."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
Z = np.load("tables/new_runs/shap_rows_seq.npz", allow_pickle=True)
rows = []
def rowwise_spearman(A, B):
    ra = np.apply_along_axis(rankdata, 1, A); rb = np.apply_along_axis(rankdata, 1, B)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
for ds in ("UCI", "Electricity"):
    D = np.abs(Z[f"{ds}_default"])
    for kind in ("accurate", "compact"):
        for s in range(1, 11):
            k = f"{ds}_seq_{kind}_{s}"
            if k not in Z: continue
            T = np.abs(Z[k]); r = rowwise_spearman(D, T)
            rows.append(dict(dataset=ds, kind=kind, seed=s, rho_row_median=float(np.median(r)), rho_row_q10=float(np.quantile(r, 0.1)),
                             top1_same=float(np.mean(D.argmax(1) == T.argmax(1))),
                             sign_top3=float(np.mean([np.mean(np.sign(Z[f"{ds}_default"][i, j]) == np.sign(Z[k][i, j])) for i in range(len(D)) for j in np.argsort(-D[i])[:3]]))))
R = pd.DataFrame(rows); R.to_csv("tables/T_shap_local_agreement.csv", index=False)
print(R.groupby(["dataset", "kind"])[["rho_row_median", "rho_row_q10", "top1_same", "sign_top3"]].agg(["mean", "min"]).round(3).to_string())
