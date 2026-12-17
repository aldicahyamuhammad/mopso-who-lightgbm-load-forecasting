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
