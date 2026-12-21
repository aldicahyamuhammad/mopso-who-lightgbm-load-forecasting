# Result tables

The `T_*.csv` files in this folder are the result tables behind the values in the manuscript and in Tables S1 to S9 of the supplementary material. The suffixes `_v2`, `_v3`, and `_v4` mark the final version of a table. The files `hv_per_seed_UCI.csv`, `hv_per_seed_Electricity.csv` and `hv_per_seed_Electricity29.csv` hold the hypervolume of each seed, and `key_numbers.json` holds the numbers quoted in the text of the manuscript.

The files `hv_convergence_fig2.csv`, `fig3_points.csv` and `fig4_tolerance.csv` are the plotted data of Figs. 2 to 4: hypervolume against evaluations (Fig. 2), median test RMSE and total leaves of each operating point and reference model (Fig. 3), and the smallest model within each validation tolerance, per method and seed (Fig. 4). They are written by `scripts/colab_figures_2_to_6.py`, which also regenerates Figs. 5 and 6 from `T_shap_permodel.csv`, `new_runs/shap_importance_all.csv` and `new_runs/shap_rows_seq.npz`.

The folder `new_runs/` holds the runs made after the Colab experiments (matched-space XGBoost and CatBoost on Electricity, refits, rolling-origin re-evaluation, truncation, latency, SHAP, and the diagnostic searches in `new_runs/searches/`).

The mapping from each manuscript table and figure to its source files is given in the section "Supplementary material (source of the manuscript values)" of the [main README](https://github.com/aldicahyamuhammad/mopso-who-lightgbm-load-forecasting/blob/main/README.md). Read every CSV file with `pd.read_csv(..., float_precision="round_trip")`.
