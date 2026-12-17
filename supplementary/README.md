# Supplementary material

This folder holds the supplementary material of the manuscript "Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark With SHAP Feature Stability" (submitted to IEEE Access, 2026).

| Path | Content |
|---|---|
| `Supplementary_Material.pdf`, `Supplementary_Material.docx` | Section S1 and Tables S1 to S7 |
| `figures/` | The six manuscript figures |
| `scripts/` | Scripts that write the result tables |
| `tables/` | Result tables behind the manuscript values |
| `tables/new_runs/` | Runs made after the Colab experiments, including `searches/` (70 diagnostic search logs) |

The mapping from each manuscript table and figure to its source files is given in the section "Supplementary material (source of the manuscript values)" of the [main README](../README.md).

## Reading the result files

Read every CSV file with `pd.read_csv(..., float_precision="round_trip")`. The default pandas float parser changes the last bit of some values, which changes the fitted LightGBM models.

## Scripts

Install the packages in `requirements.txt` first.

| Script | Purpose |
|---|---|
| `hpo_core.py` | Core routines for the hyperparameter searches |
| `mopso_who_variant.py` | MOPSO-WHO variants used in the diagnostic searches |
| `run_extra_searches.py` | Runs the diagnostic searches on Electricity |
| `analyze_extra_searches.py` | Summarizes the diagnostic searches (Table V) |
| `electricity_xgboost_catboost_refit.py` | Matched-space XGBoost and CatBoost searches and refits on Electricity |
| `extra_metrics_and_catboost.py` | Extra metrics and the CatBoost results of Table III |
| `indicator_stats.py` | Front indicators and their tests (Table IV, Table S3) |
| `latency_both.py` | Single-thread latency on both datasets (Table S5) |
| `shap_stats.py` | TreeSHAP stability statistics (Table VII) |
| `shap_controls_stats.py` | TreeSHAP control groups (Table S6) |
| `shap_rolling_truncation.py` | SHAP, rolling-origin, and truncation runs |
| `local_agreement.py` | Row-wise SHAP agreement |
| `reviewer_checks.py` | Consistency checks (output in `tables/new_runs/reviewer_checks.log`) |
| `make_supplementary_tables.py`, `finalize_v3_tables.py`, `finalize_v4_tables.py` | Build the `T_*.csv` tables |
| `analysis.py` | Shared analysis helpers |
| `fig_architecture.py`, `fig_final_layout.py`, `fig_setup.py` | Manuscript figures |
