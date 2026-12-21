# Result tables

The `T_*.csv` files in this folder are the result tables behind the values in the manuscript and in Tables S1 to S9 of the supplementary material. The suffixes `_v2`, `_v3`, and `_v4` mark the final version of a table.

The folder `new_runs/` holds the runs made after the Colab experiments (matched-space XGBoost and CatBoost on Electricity, refits, rolling-origin re-evaluation, truncation, latency, SHAP, and the diagnostic searches in `new_runs/searches/`).

The mapping from each manuscript table and figure to its source files is given in the section "Supplementary material (source of the manuscript values)" of the [main README](https://github.com/aldicahyamuhammad/mopso-who-lightgbm-load-forecasting/blob/main/README.md). Read every CSV file with `pd.read_csv(..., float_precision="round_trip")`.
