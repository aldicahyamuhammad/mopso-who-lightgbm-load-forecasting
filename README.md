# MOPSO-WHO LightGBM Load Forecasting

Code, search logs, and result tables for the paper **"Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark With SHAP Feature Stability"** (A. C. Muhammad, I G. D. Nugraha, R. F. Sari; Universitas Indonesia).

LightGBM is tuned for one-hour-ahead load forecasting with two objectives: validation RMSE and log10 of the total leaf count. Six optimizers (random search, NSGA-II, MO-TPE, MOPSO, WHO, and a sequential MOPSO-WHO) are compared under a matched budget of 100 evaluations and ten seeds on two datasets: UCI household consumption and the aggregate load of 313 Portuguese clients. Fronts are compared by hypervolume and IGD+, accurate and compact operating points are evaluated on held-out test data, and the TreeSHAP importance rankings of the selected models are compared with those of the default model.

This repository holds the experiments carried out for the study, including analyses that are not reported in the paper. The Experiments section marks which is which.

## Repository structure

| Path | Content |
|---|---|
| `notebooks/mopso_revisi.ipynb` | Main notebook: preprocessing, optimizers, statistics, TreeSHAP analysis, and supplementary LIME analysis |
| `notebooks/mopso_electricity.ipynb` | Notebook containing the UCI pipeline and the aggregate-load (Electricity) pipeline |
| `data/hourly_features.csv` | Hourly feature table derived from the UCI household data (54 inputs) |
| `results/` | UCI household results: per-seed logs in `final/`, summary and test tables, figures |
| `results_electricity_31feat/` | Electricity results with the final 31 input features (used in the paper) |
| `results_electricity_29feat/` | Electricity results with 29 inputs (without the loads 24 h and 168 h before the target): ablation and earlier analyses, with figures |

Each `final/` folder holds the evaluation logs (`<method>_seed<k>.csv`, k = 1..10) of the six optimizers: `random`, `nsga2`, `optuna` (MO-TPE), `mopso`, `who`, `seq` (MOPSO-WHO). Each log contains the 100 evaluated configurations of one run.

## Experiments

### Reported in the paper

| Experiment | UCI household (`results/`) | Electricity (`results_electricity_31feat/`) |
|---|---|---|
| Search logs, six optimizers, seeds 1 to 10 | `final/` | `final/` |
| Hypervolume and rank tests | `summary_per_seed.csv`, `summary_methods.csv`, `hv_recomputed_m1.5.csv`, `hv_pairwise_holm_m1.5.csv`, `wilcoxon_holm.csv` | `summary_per_seed.csv`, `hv_manuscript_box.csv`, `wilcoxon_holm_hv.csv` |
| Accurate and compact operating points on test data | `selected_test.csv`, `vs_default_holm.csv`, `compact_tradeoff_test.csv`, `compact_threshold_sensitivity.csv` | `selected_test.csv`, `vs_default_holm.csv` |
| Reference models (default, narrow and wide LightGBM, XGBoost, CatBoost, ridge, naive) | `baselines.csv`, `baseline_summary.csv`, `baseline_lgbm_leaves.csv`, `baseline_leaves_refit.csv`, `catboost_uci_max1000.csv`, `mo_vs_gbdt_uci.csv`, `mo_vs_narrow.csv` | `baselines_electricity.csv`, `baselines_other_31feat.csv`, `catboost_archive_31feat.csv`, `vs_baselines_holm.csv`, `vs_other_models_holm.csv` |
| Latency and truncation of wide models | `latency_unified.csv`, `latency_unified_full.csv`, `latency_vs_leaves.csv`, `truncation_wide.csv` | `latency_electricity.csv`, `latency_all_electricity.csv`, `latency_size_all_electricity.csv`, `truncation_electricity.csv`, `truncation_wide_electricity.csv` |
| Rolling-origin re-evaluation | `rolling_origin_true.csv`, `rolling_uci.csv` | `rolling_electricity_31feat.csv` |
| TreeSHAP stability of the selected models | `shap_stability.csv`, `shap_stability_recomputed.csv`, `shap_importance_long.csv`, `shap_family_share.csv`, `size_latency_shap.csv` | `shap_stability.csv`, `shap_stability_31feat_full.csv` |
| Probe of 30 random configurations (leaves against file size and prediction time) | `random_cfg_probe.csv` | not applicable |
| Figures | `fig_hv.png`, `fig_xai_uci.png`, `hv_boxplot_convergence.png` | not uploaded |

The ablation without the loads 24 h and 168 h before the target (29 inputs) is in `results_electricity_29feat/`.

### Not reported in the paper

| Experiment | Where |
|---|---|
| LIME check of the household models (agreement with SHAP, local fit) | `results/lime_check_uci.csv` |
| Earlier latency versions | `results/latency_uci.csv`, `results/latency_uci_v2.csv` |
| Trade-off plane points | `results/tradeoff_plane_points.csv` |
| Electricity analyses with 29 inputs (sub-period results, probe, comparison with wide LightGBM, summary tables, figures) | `results_electricity_29feat/` |

## Data

Raw files are not included because of their size. Download them and place them under `data/`:

- Individual Household Electric Power Consumption: Hébrail & Bérard (2006), UCI Machine Learning Repository, https://doi.org/10.24432/C58K54
- ElectricityLoadDiagrams20112014: Trindade (2015), UCI Machine Learning Repository, https://doi.org/10.24432/C58C86

Preprocessing is described in the paper (Section III-B).

- UCI: gaps of up to 60 minutes are interpolated and only complete hours are kept (34,149 hours). The 54 inputs give 33,308 samples, split chronologically at 1 July 2009 and 1 January 2010 into 21,733 training, 4,360 validation, and 7,215 test targets.
- Electricity: from 1 January 2012, the hourly means of the 313 of 370 clients with fewer than 5% zero readings are summed (26,304 hourly values). The 31 inputs give 26,135 samples, split in time order into 16,987 training, 3,398 validation, and 5,750 test samples.

## Environment

The original searches ran on Google Colab (CPU, Python 3.13). The diagnostic searches and some baselines ran on a two-core Intel Xeon machine.

| Package | Version |
|---|---|
| lightgbm | 4.6.0 |
| shap | 0.54.1 |
| lime | 0.2.0.1 |
| xgboost | 3.4.1 |
| catboost | 1.2.10 |
| optuna | 5.1.0 |
| pymoo | 0.6.2 |
| scikit-learn | 1.6.1 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| matplotlib | 3.10.0 |

## Reproduction

1. Open a notebook in Google Colab and mount Google Drive.
2. Put the raw data in the Drive folder used by the notebook (`MyDrive/mopso_revisi/data/`).
3. Run the cells in order. Searches write one CSV per method and seed to `results*/final/`; long runs may need several sessions, and finished runs are skipped on re-run.
4. Summary tables, Friedman and Holm-corrected Wilcoxon tests, and figures are produced from those logs.

Runs use seeds 1 to 10 for every method. Refit LightGBM models can differ slightly across library versions.

## License

MIT, see `LICENSE`.

## Citation

If you use this code, please cite the paper (under review):

A. C. Muhammad, I G. D. Nugraha, and R. F. Sari, "Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark With SHAP Feature Stability," manuscript submitted to IEEE Access, 2026.
