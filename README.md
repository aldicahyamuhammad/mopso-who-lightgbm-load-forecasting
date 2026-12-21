# MOPSO-WHO LightGBM Load Forecasting

Code, data, and results for the manuscript:

**Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark with Shapley Additive Explanation Stability**

*Manuscript submitted to IEEE Access, 2026.*

## Table of contents

1. [Overview](#overview)
2. [Repository structure](#repository-structure)
3. [Supplementary material](#supplementary-material-source-of-the-manuscript-values)
4. [Setup](#setup)
5. [How to reproduce](#how-to-reproduce)
6. [Electricity experiment (31 features)](#electricity-experiment-31-features)
7. [UCI household experiment](#uci-household-experiment)
8. [Additional analyses not reported in the manuscript](#additional-analyses-not-reported-in-the-manuscript)
9. [Reproducibility notes](#reproducibility-notes)
10. [Citation](#citation)
11. [License](#license)

## Overview

This repository benchmarks six hyperparameter optimizers for LightGBM load forecasting under a matched evaluation budget. Two objectives are minimized: validation RMSE (accuracy) and the total number of leaves (model complexity).

| Key | Method | Name in the manuscript |
|---|---|---|
| `random` | Random search | RS |
| `optuna` | Multi-objective Bayesian optimization (TPE) | MO-TPE |
| `nsga2` | NSGA-II | NSGA-II |
| `mopso` | Multi-objective particle swarm optimization | MOPSO |
| `who` | Wild Horse Optimizer | WHO |
| `seq` | Sequential MOPSO-WHO (MOPSO global search followed by WHO local refinement) | MOPSO-WHO |

Each method is run with 10 seeds (1-10). For every run, two configurations are selected from the final archive and evaluated on the held-out test set:

- **Accurate**: the configuration with the lowest validation RMSE.
- **Compact**: the configuration with the fewest leaves whose validation RMSE is within 1% of the default LightGBM validation RMSE. Other tolerances (2% and 5%) appear only in additional analyses.

Two datasets are used: an hourly UCI household electricity dataset and an hourly electricity load dataset (final 31-feature set). Explainability is assessed with TreeSHAP feature-importance stability (Spearman rank correlation against the default model). A LIME check is included as an additional analysis that the manuscript does not report.

## Repository structure

| Path | Content |
|---|---|
| `data/hourly_features.csv` | Feature table for the UCI household experiment |
| `notebooks/mopso_revisi.ipynb` | Main notebook (UCI experiment and shared analysis) |
| `notebooks/mopso_electricity.ipynb` | Electricity experiment notebook |
| `mopso_revisi.ipynb` | Earlier snapshot of the main notebook (kept for history) |
| `results/` | UCI household results (tables, figures, `final/` archives) |
| `results_electricity_29feat/` | Electricity results with the earlier 29-feature set (feature-set ablation) |
| `results_electricity_31feat/` | Electricity results with the final 31-feature set (Colab runs) |
| `supplementary/` | Supplementary material, figures, scripts, and the tables behind the manuscript values |
| `supplementary/tables/new_runs/` | Runs made after the Colab experiments (see below) |
| `requirements.txt` | Pinned package versions |
| `.gitignore`, `LICENSE` | Repository housekeeping |

## Supplementary material (source of the manuscript values)

The folder `supplementary/` holds the supplementary material of the manuscript: `Supplementary_Material.pdf` and `.docx` (Tables S1 to S9 and Section S1), the six manuscript figures and two supplementary figures (FigS1 and FigS2), the scripts, and the tables they write. Several values in the manuscript come from runs made after the Colab experiments: the matched-space XGBoost and CatBoost searches on Electricity, the refits, the rolling-origin re-evaluation, the truncation of the wide models, the latency measurements on a two-core Intel Xeon machine, the SHAP computations, and the diagnostic searches. These runs read every CSV file with `float_precision="round_trip"`. The refits, the rolling-origin re-evaluation, and the truncation of the wide models reproduce the stored Colab values. The matched-space XGBoost and CatBoost searches on Electricity are new searches in the UCI space and differ slightly from the earlier Colab searches. `supplementary/README.md` describes every script and how to run it.

| Manuscript item | Files (paths inside `supplementary/`) |
|---|---|
| Table III, Electricity XGBoost and CatBoost (same search spaces as on UCI, Table S7) | `tables/new_runs/xgboost_ucispace_Electricity.csv`, `tables/new_runs/catboost_ucispace_Electricity.csv`, `tables/T_baselines_v3.csv`, `scripts/extra_metrics_and_catboost.py` |
| Section IV-A, paired tests among the five tuned Electricity references | `tables/T_vs_other_models_elec_v3.csv` |
| Table IV and Table S3, front indicators | `tables/T_hv_summary.csv`, `tables/T_hv_pairwise_holm.csv`, `tables/T_indicators_summary.csv`, `tables/T_indicators_pairs.csv`, `tables/new_runs/indicators.csv` |
| Table V, diagnostic searches on Electricity | `tables/new_runs/searches/`, `tables/T_variant_hv.csv`, `tables/T_variant_tests.csv`, `tables/T_budget300_hv.csv`, `tables/T_budget300_tests.csv` |
| Table VI, operating points | `results/selected_test.csv` and `results_electricity_31feat/selected_test.csv` (Colab), `tables/T_vs_default.csv`, `tables/T_vs_baselines.csv` |
| Table VII, Figs. 5 and 6, Table S6 (TreeSHAP) | `tables/T_shap_stability_v2.csv`, `tables/T_shap_permodel.csv`, `tables/T_shap_controls.csv`, `tables/T_shap_local_agreement.csv`, `tables/new_runs/shap_rows_seq.npz` |
| Fig. 3 and Section IV-D, truncated wide models | `tables/new_runs/truncation_electricity.csv`, `tables/T_truncation_uci.csv` |
| Fig. 4, smallest model within a validation tolerance | `tables/T_tolerance_validation.csv` |
| Section IV-D, rolling-origin re-evaluation | `tables/new_runs/rolling_origin_electricity.csv`, `tables/T_rolling_uci.csv` |
| Table S1, operating points against XGBoost and CatBoost | `tables/T_oper_vs_other_models_v3.csv`, `tables/T_oper_vs_catboost_wide_uci.csv` |
| Table S2, MAE and MAPE | `tables/T_errors_v4.csv`, `tables/T_metric_rank_agreement_v4.csv` |
| Table S4, refit on training plus validation data | `tables/T_trainval_refit_summary.csv`, `tables/new_runs/trainval_refit.csv` |
| Table S5, single-thread latency | `tables/new_runs/latency_both.csv` (two-core Intel Xeon, both datasets), `tables/T_latency_uci.csv` (Colab, UCI) |
| Table S8, effect sizes (rank-biserial correlations) | `tables/T_effect_sizes_hv.csv`, `tables/T_effect_sizes_operating_points.csv` |
| Table S9, bootstrap comparisons of TreeSHAP agreement | `tables/T_shap_rho_differences.csv`, `tables/T_shap_reseed_vs_tuning.csv` |
| Reference list (62 references, Mendeley import) | `references/References_Mendeley.bib`, `.ris`, `.json`, `references/crossref_metadata.json` |

The folder `tables/new_runs/` also holds intermediate results and checks that support these runs and are not cited by a table: `catboost_uci_wide_metrics.csv`, `extra_metrics.csv`, `hv_bytes.csv`, `testfront_refits.csv`, `shap_importance_all.csv`, `shap_controls_importance.csv`, `shap_check.json`, `new_refs_crossref.json`, and `reviewer_checks.log`.

### Files in the Colab result folders that the manuscript does not use

| File | Reason |
|---|---|
| `results_electricity_31feat/rolling_electricity_31feat.csv` | Computed after reading the features with the default pandas float parser, which changes the fitted LightGBM models (first fold of the default model: 5.2123 MW instead of 5.2468 MW). The manuscript uses `supplementary/tables/new_runs/rolling_origin_electricity.csv`. |
| `results_electricity_31feat/truncation_wide_electricity.csv` | Its 100% rows do not reproduce the stored wide models (test RMSE differs by up to 0.033 MW). The manuscript uses `supplementary/tables/new_runs/truncation_electricity.csv`, whose 100% rows match them exactly. |
| `results_electricity_31feat/truncation_electricity.csv` | Truncation of the operating points, which the manuscript does not report. |
| `results_electricity_31feat/latency_electricity.csv`, `latency_all_electricity.csv`, `latency_size_all_electricity.csv` | Measured on Colab. The Electricity latency in the manuscript was measured on the two-core machine (`supplementary/tables/new_runs/latency_both.csv`). |
| XGBoost rows of `results_electricity_31feat/baselines_other_31feat.csv`, and `vs_other_models_holm.csv` | XGBoost tuned with minimum child weight 1 to 20; the manuscript uses the UCI space (1 to 50) on both datasets. |
| `results_electricity_31feat/shap_stability_31feat_full.csv` | Earlier SHAP run (compact mean rho 0.859). The manuscript values equal `xai_rho_recomputed.csv` and `supplementary/tables/T_shap_permodel.csv` (mean rho 0.885 and 0.869). |
| `results_electricity_31feat/compact_tradeoff_test.csv`, `results/lime_check_uci.csv`, `results_electricity_31feat/lime_check_electricity_31feat.csv` | Additional analyses (compact tolerances of 2% and 5%, LIME) that the manuscript does not report. |
| `results_electricity_31feat/fig_hv_electricity.*`, `fig_xai_electricity.*` | Colab figures. The manuscript figures are in `supplementary/figures/`. |

## Setup

The optimizer searches and most reference-model searches were run on Google Colab (Python 3). The matched-space XGBoost and CatBoost searches on Electricity, the diagnostic searches, and the refit, rolling-origin, truncation, latency, and SHAP runs listed above were run on a two-core machine. Pinned package versions are listed in [`requirements.txt`](requirements.txt):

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
4. Run the optimizers, selection, and SHAP/XAI cells in order. The LIME cells are optional.
5. Compare your outputs with the stored files in the results folders.

Final archives are stored in `final/<method>_seed<k>.csv`, so selection, test evaluation, SHAP, and figure steps can be repeated without rerunning the optimizers.

## Electricity experiment (31 features)

- Features: 31 lag, rolling, difference, and calendar features (`features_electricity.csv`, listed in `feature_list.json`; target column `y`).
- Chronological split: 65% train / 13% validation / 22% test (16,987 / 3,398 / 5,750 rows).
- Default LightGBM: validation RMSE 4.1473, test RMSE 5.4552, 3,100 leaves.
- Compact selection tolerance in the manuscript: 1% of the default validation RMSE.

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

Not every file in this folder is a source of manuscript values. See [the list of unused files](#files-in-the-colab-result-folders-that-the-manuscript-does-not-use). `xai_rho_recomputed.csv` holds the Spearman rho per method, seed, and model kind and is the source of the rank-stability values in Table VII.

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

The column `p_holm12` in `vs_default_holm.csv` corrects over 12 tests (accurate and compact together). The manuscript corrects within families of six; its values are in `supplementary/tables/T_vs_default.csv`.

## Additional analyses not reported in the manuscript

The results below come from Colab analyses that the manuscript does not report. They are kept for transparency and do not replace the values in the manuscript tables.

### Compact trade-off at other tolerances, Electricity 31 features (median over methods and seeds)

The manuscript uses the 1% tolerance. `leaves_ratio` is the leaves of the selected model divided by the default model's 3,100 leaves. `d_test_pct` is the test-RMSE change relative to the default model, in percent.

| Validation tolerance | Median leaves ratio | Median test RMSE change (%) |
|---|---|---|
| 2% | 0.507 | +0.932 |
| 5% | 0.378 | +2.175 |

Median per method:

| Method | Leaves ratio (2%) | Test change % (2%) | Leaves ratio (5%) | Test change % (5%) |
|---|---|---|---|---|
| MOPSO | 0.470 | -0.033 | 0.387 | 3.105 |
| NSGA-II | 0.546 | 0.555 | 0.376 | 1.962 |
| Optuna (MO-TPE) | 0.295 | 1.724 | 0.263 | 2.999 |
| Random | 0.546 | 0.823 | 0.505 | 1.321 |
| MOPSO-WHO | 0.558 | 0.380 | 0.394 | 2.504 |
| WHO | 0.562 | 0.851 | 0.504 | 1.081 |

### LIME local explanations

LIME is used as a complementary local check against SHAP. For each model, 100 test instances (sampled with `RandomState(1)`) were explained with `LimeTabularExplainer` (regression mode, 5,000-row training background, `random_state=0`, 5 features, 2,000 perturbation samples per instance). For every instance, `overlap` is the share of the LIME top-5 features that also appear in the SHAP top-5, and `local_r2` is the R2 of the local LIME surrogate model.

The compared models are the default LightGBM and the MOPSO-WHO (`seq`) compact model of seed 1.

Electricity, 31 features. File: `results_electricity_31feat/lime_check_electricity_31feat.csv`. The compact model is the MOPSO-WHO seed-1 configuration with the fewest leaves (1,848) within a 2% validation-RMSE tolerance (validation RMSE 4.1270).

| Model | Instances | Top-5 LIME-SHAP overlap (mean ± sd) | LIME local R2 (mean ± sd) | LIME local R2 (median) |
|---|---|---|---|---|
| Default LightGBM | 100 | 0.704 ± 0.164 | 0.314 ± 0.206 | 0.327 |
| MOPSO-WHO compact (seed 1) | 100 | 0.728 ± 0.174 | 0.329 ± 0.227 | 0.359 |

UCI household. File: `results/lime_check_uci.csv`.

| Model | Instances | Top-5 LIME-SHAP overlap (mean ± sd) | LIME local R2 (mean ± sd) | LIME local R2 (median) |
|---|---|---|---|---|
| Default LightGBM | 100 | 0.584 ± 0.152 | 0.245 ± 0.204 | 0.167 |
| MOPSO-WHO compact (seed 1) | 100 | 0.582 ± 0.161 | 0.242 ± 0.194 | 0.181 |

On both datasets, the compact MOPSO-WHO model shows the same level of LIME-SHAP agreement as the default model. Local R2 values are modest (mean 0.24-0.33), so LIME explanations should be read as approximate local indications rather than faithful local models. Results are based on one compact model (seed 1) per dataset.

## Reproducibility notes

- Read `features_electricity.csv` with `pd.read_csv(..., float_precision="round_trip")`. The default pandas float parser can change the last bit of some values, which shifts LightGBM histogram bins and changes validation RMSE (about 4.136 instead of 4.1473).
- With round-trip parsing, all 118 selected configurations (accurate and compact) reproduce their stored validation RMSE. The count is 118 rather than 120 because WHO seeds 3 and 4 have no compact configuration: their lowest validation RMSE (4.2827 and 4.2158) lies above 1.01 times the default validation RMSE (4.1473, threshold about 4.1888).
- Models are refit with `subsample_freq=1` and `random_state` equal to the run seed.
- SHAP importances use `shap.TreeExplainer` on 1,000 test rows sampled with `random_state=0`.
- Per-seed rho values in `xai_rho_recomputed.csv` differ from earlier stored values, but the method means match.
- Manuscript values for Electricity XGBoost, matched-space CatBoost, rolling origin, truncation, and latency come from `supplementary/tables/new_runs/`, not from the Colab result folders.
- Environment used for the final tables: LightGBM 4.6.0.

## Citation

If you use this repository, please cite:

> A. C. Muhammad et al., "Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting: A Matched-Budget Benchmark with Shapley Additive Explanation Stability," manuscript submitted to IEEE Access, 2026.

## License

See the [LICENSE](LICENSE) file.
