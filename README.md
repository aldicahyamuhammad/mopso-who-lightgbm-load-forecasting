# MOPSO-WHO LightGBM Load Forecasting

Code, data, and results for the manuscript:

**Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark With SHAP Feature Stability**

*Manuscript submitted to IEEE Access, 2026.*

## Table of contents

1. [Overview](#overview)
2. [Repository structure](#repository-structure)
3. [Setup](#setup)
4. [How to reproduce](#how-to-reproduce)
5. [Electricity experiment (31 features)](#electricity-experiment-31-features)
6. [UCI household experiment](#uci-household-experiment)
7. [Key results](#key-results)
8. [LIME local explanations](#lime-local-explanations)
9. [Reproducibility notes](#reproducibility-notes)
10. [Citation](#citation)
11. [License](#license)

## Overview

This repository benchmarks six hyperparameter optimizers for LightGBM load forecasting under a matched evaluation budget. Two objectives are minimized: validation RMSE (accuracy) and the total number of leaves (model complexity).

| Key | Method |
|---|---|
| `random` | Random search |
| `optuna` | Bayesian optimization (TPE) |
| `nsga2` | NSGA-II |
| `mopso` | Multi-objective particle swarm optimization |
| `who` | Wild Horse Optimizer |
| `seq` | Sequential MOPSO-WHO (MOPSO global search followed by WHO local refinement) |

Each method is run with 10 seeds (1-10). For every run, two configurations are selected from the final archive and evaluated on the held-out test set:

- **Accurate**: the configuration with the lowest validation RMSE.
- **Compact**: the configuration with the fewest leaves whose validation RMSE is within a tolerance (1%, 2%, or 5%) of the default LightGBM model.

Two datasets are used: an hourly UCI household electricity dataset and an hourly electricity load dataset (final 31-feature set). Explainability is assessed with SHAP feature-importance stability (Spearman rank correlation against the default model) and with LIME local explanations on both datasets.

## Repository structure

| Path | Content |
|---|---|
| `data/hourly_features.csv` | Feature table for the UCI household experiment |
| `notebooks/mopso_revisi.ipynb` | Main notebook (UCI experiment and shared analysis) |
| `notebooks/mopso_electricity.ipynb` | Electricity experiment notebook |
| `mopso_revisi.ipynb` | Earlier snapshot of the main notebook (kept for history) |
| `results/` | UCI household results (tables, figures, `final/` archives) |
| `results_electricity_29feat/` | Electricity results with the earlier 29-feature set |
| `results_electricity_31feat/` | Electricity results with the final 31-feature set (used in the manuscript) |
| `requirements.txt` | Pinned package versions |
| `.gitignore`, `LICENSE` | Repository housekeeping |

## Setup

The experiments were run on Google Colab (Python 3). Pinned package versions are listed in [`requirements.txt`](requirements.txt):

| Package | Version |
|---|---|
| lightgbm | 4.6.0 |
| shap | 0.54.1 |
| lime | 0.2.0.1 |
| optuna | 5.1.0 |
| pymoo | 0.6.2 |
| pandas | 2.2.3 |
| numpy | 2.4.6 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.0 |

Install in a Colab or local environment:

```bash
pip install -r requirements.txt
```

## How to reproduce

1. Clone the repository or upload it to Google Drive (the notebooks expect a Drive folder named `mopso_revisi`).
2. Open the notebook in Colab and run the setup cells first (installation, imports, paths).
3. Load feature files with round-trip float parsing (see [Reproducibility notes](#reproducibility-notes)).
4. Run the optimizers, selection, SHAP/XAI, and LIME cells in order.
5. Compare your outputs with the stored files in the results folders.

Final archives are stored in `final/<method>_seed<k>.csv`, so selection, test evaluation, SHAP, and figure steps can be repeated without rerunning the optimizers.

## Electricity experiment (31 features)

- Features: 31 lag, rolling, difference, and calendar features (`features_electricity.csv`, listed in `feature_list.json`; target column `y`).
- Chronological split: 65% train / 13% validation / 22% test (16,987 / 3,398 / 5,750 rows).
- Default LightGBM: validation RMSE 4.1473, test RMSE 5.4552, 3,100 leaves.
- Compact selection tolerance: 1%, 2%, and 5% of the default validation RMSE.

### Files in `results_electricity_31feat/`

| Group | Files |
|---|---|
| Data and setup | `load_hourly_clean.csv`, `features_electricity.csv`, `feature_list.json`, `bounds.json` |
| Optimizer archives | `final/<method>_seed<k>.csv` (6 methods x 10 seeds), `catboost_archive_31feat.csv` |
| Selection and summaries | `selected_test.csv`, `summary_per_seed.csv`, `hv_manuscript_box.csv` |
| Baselines | `baselines_electricity.csv`, `baselines_other_31feat.csv` |
| Statistical tests | `vs_default_holm.csv`, `vs_baselines_holm.csv`, `vs_other_models_holm.csv`, `wilcoxon_holm_hv.csv` |
| Compact model analysis | `compact_threshold_sensitivity.csv`, `compact_tradeoff_test.csv` |
| Explainability | `shap_stability.csv`, `shap_stability_31feat_full.csv`, `xai_rho_recomputed.csv`, `lime_check_electricity_31feat.csv` |
| Robustness | `rolling_electricity_31feat.csv`, `truncation_electricity.csv`, `truncation_wide_electricity.csv` |
| Latency and size | `latency_electricity.csv`, `latency_all_electricity.csv`, `latency_size_all_electricity.csv` |
| Figures | `fig_hv_electricity.png/.pdf` (hypervolume), `fig_xai_electricity.png/.pdf` (SHAP share and rank stability) |

`xai_rho_recomputed.csv` holds the Spearman rho per method, seed, and model kind and is the source of the rank-stability panel in `fig_xai_electricity`.

## UCI household experiment

Results are in `results/`, using `data/hourly_features.csv`.

| Group | Files |
|---|---|
| Optimizer archives | `final/` |
| Selection and summaries | `selected_test.csv`, `summary_methods.csv`, `summary_per_seed.csv`, `tradeoff_plane_points.csv` |
| Baselines and other models | `baselines.csv`, `baseline_summary.csv`, `baseline_leaves_refit.csv`, `baseline_lgbm_leaves.csv`, `benchmark_uci.csv`, `catboost_uci_max1000.csv`, `mo_vs_gbdt_uci.csv`, `mo_vs_narrow.csv`, `random_cfg_probe.csv` |
| Hypervolume and statistics | `hv_recomputed_m1.5.csv`, `hv_pairwise_holm_m1.5.csv`, `wilcoxon_holm.csv`, `vs_default_holm.csv` |
| Compact model analysis | `compact_threshold_sensitivity.csv`, `compact_tradeoff_test.csv` |
| Explainability | `shap_importance_long.csv`, `shap_family_share.csv`, `shap_stability.csv`, `shap_stability_recomputed.csv`, `lime_check_uci.csv` |
| Robustness | `rolling_uci.csv`, `rolling_origin_true.csv`, `truncation_wide.csv` |
| Latency and size | `latency_uci.csv`, `latency_uci_v2.csv`, `latency_unified.csv`, `latency_unified_full.csv`, `latency_vs_leaves.csv`, `size_latency_shap.csv` |
| Figures | `fig_hv.png/.pdf`, `fig_xai_uci.png/.pdf`, `hv_boxplot_convergence.png` |

## Key results

### Compact trade-off, Electricity 31 features (median over methods and seeds)

`leaves_ratio` is the leaves of the selected model divided by the default model's 3,100 leaves. `d_test_pct` is the test-RMSE change relative to the default model, in percent.

| Validation tolerance | Median leaves ratio | Median test RMSE change (%) |
|---|---|---|
| 2% | 0.507 | +0.932 |
| 5% | 0.378 | +2.175 |

Median per method:

| Method | Leaves ratio (2%) | Test change % (2%) | Leaves ratio (5%) | Test change % (5%) |
|---|---|---|---|---|
| MOPSO | 0.470 | -0.033 | 0.387 | 3.105 |
| NSGA-II | 0.546 | 0.555 | 0.376 | 1.962 |
| Optuna | 0.295 | 1.724 | 0.263 | 2.999 |
| Random | 0.546 | 0.823 | 0.505 | 1.321 |
| MOPSO-WHO | 0.558 | 0.380 | 0.394 | 2.504 |
| WHO | 0.562 | 0.851 | 0.504 | 1.081 |

### SHAP rank stability, Electricity 31 features (mean Spearman rho vs. default model)

| Method | Accurate | Compact |
|---|---|---|
| MOPSO | 0.880 | 0.883 |
| NSGA-II | 0.882 | 0.869 |
| Optuna | 0.883 | 0.890 |
| Random | 0.879 | 0.862 |
| MOPSO-WHO | 0.885 | 0.869 |
| WHO | 0.844 | 0.815 (8 models) |

WHO compact has 8 models because two runs have no configuration within the 1% tolerance.

## LIME local explanations

LIME is used as a complementary local check against SHAP. For each model, 100 test instances (sampled with `RandomState(1)`) were explained with `LimeTabularExplainer` (regression mode, 5,000-row training background, `random_state=0`, 5 features, 2,000 perturbation samples per instance). For every instance, `overlap` is the share of the LIME top-5 features that also appear in the SHAP top-5, and `local_r2` is the R2 of the local LIME surrogate model.

The compared models are the default LightGBM and the MOPSO-WHO (`seq`) compact model of seed 1.

### Electricity, 31 features

File: `results_electricity_31feat/lime_check_electricity_31feat.csv`. The compact model is the MOPSO-WHO seed-1 configuration with the fewest leaves (1,848) within a 2% validation-RMSE tolerance (validation RMSE 4.1270).

| Model | Instances | Top-5 LIME-SHAP overlap (mean ± sd) | LIME local R2 (mean ± sd) | LIME local R2 (median) |
|---|---|---|---|---|
| Default LightGBM | 100 | 0.704 ± 0.164 | 0.314 ± 0.206 | 0.327 |
| MOPSO-WHO compact (seed 1) | 100 | 0.728 ± 0.174 | 0.329 ± 0.227 | 0.359 |

### UCI household

File: `results/lime_check_uci.csv`.

| Model | Instances | Top-5 LIME-SHAP overlap (mean ± sd) | LIME local R2 (mean ± sd) | LIME local R2 (median) |
|---|---|---|---|---|
| Default LightGBM | 100 | 0.584 ± 0.152 | 0.245 ± 0.204 | 0.167 |
| MOPSO-WHO compact (seed 1) | 100 | 0.582 ± 0.161 | 0.242 ± 0.194 | 0.181 |

On both datasets, the compact MOPSO-WHO model shows the same level of LIME-SHAP agreement as the default model. Local R2 values are modest (mean 0.24-0.33), so LIME explanations should be read as approximate local indications rather than faithful local models. Results are based on one compact model (seed 1) per dataset.

## Reproducibility notes

- Read `features_electricity.csv` with `pd.read_csv(..., float_precision="round_trip")`. The default pandas float parser can change the last bit of some values, which shifts LightGBM histogram bins and changes validation RMSE (about 4.136 instead of 4.1473).
- With round-trip parsing, all 118 selected configurations (accurate and compact) reproduce their stored validation RMSE.
- Models are refit with `subsample_freq=1` and `random_state` equal to the run seed.
- SHAP importances use `shap.TreeExplainer` on 1,000 test rows sampled with `random_state=0`.
- Per-seed rho values in `xai_rho_recomputed.csv` differ from earlier stored values, but the method means match.
- Environment used for the final tables: LightGBM 4.6.0 (Google Colab).

## Citation

If you use this repository, please cite:

> A. C. Muhammad et al., "Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark With SHAP Feature Stability," manuscript submitted to IEEE Access, 2026.

## License

See the [LICENSE](LICENSE) file.
