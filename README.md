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
6. [Key results](#key-results)
7. [LIME local explanations (UCI)](#lime-local-explanations-uci-household-dataset)
8. [Reproducibility notes](#reproducibility-notes)
9. [Citation](#citation)
10. [License](#license)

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

Explainability is assessed in two ways. SHAP feature-importance stability is measured as the Spearman rank correlation (rho) against the default model. LIME local explanations are compared with SHAP on the UCI dataset.

## Repository structure

| Path | Content |
|---|---|
| `mopso_revisi.ipynb` | Colab notebook (earlier snapshot) |
| `notebooks/` | Electricity notebook |
| `data/` | Input data |
| `results/` | UCI household results, including `lime_check_uci.csv` |
| `results_electricity_29feat/` | Electricity results with the earlier 29-feature set |
| `results_electricity_31feat/` | Electricity results with the final 31-feature set (used in the manuscript) |
| `LICENSE` | License |

## Setup

The experiments were run on Google Colab. Main dependencies:

- Python 3
- lightgbm (4.6.0 for the final tables)
- shap
- lime
- optuna
- pymoo
- pandas, numpy, scipy, scikit-learn, matplotlib

Install in a Colab or local environment:

```bash
pip install lightgbm shap lime optuna pymoo pandas numpy scipy scikit-learn matplotlib
```

## How to reproduce

1. Clone the repository or upload it to Google Drive (the notebooks expect a Drive folder named `mopso_revisi`).
2. Open the notebook in Colab and run the setup cells first (installation, imports, paths).
3. Load the feature file with round-trip float parsing (see [Reproducibility notes](#reproducibility-notes)).
4. Run the optimizers, selection, SHAP/XAI, and LIME cells in order.
5. Compare your outputs with the stored files in the results folders.

Stored final archives are in `final/<method>_seed<k>.csv`, so the selection, test evaluation, SHAP, and figure steps can be repeated without rerunning the optimizers.

## Electricity experiment (31 features)

- Features: 31 lag, rolling, difference, and calendar features (`features_electricity.csv`).
- Chronological split: 65% train / 13% validation / 22% test (16,987 / 3,398 / 5,750 rows).
- Default LightGBM: validation RMSE 4.1473, test RMSE 5.4552, 3,100 leaves.
- Compact selection tolerance: 1%, 2%, and 5% of the default validation RMSE.

### Files in `results_electricity_31feat/`

| File | Description |
|---|---|
| `final/<method>_seed<k>.csv` | Final archive per method and seed (6 methods x 10 seeds) |
| `summary_per_seed.csv` | Per-seed summary |
| `selected_test.csv` | Selected accurate and compact configurations and their test results |
| `hv_manuscript_box.csv` | Hypervolume values used in the manuscript |
| `shap_stability.csv`, `shap_stability_31feat_full.csv` | SHAP stability of MOPSO-WHO models |
| `compact_threshold_sensitivity.csv` | Leaves selected under different validation tolerances |
| `compact_tradeoff_test.csv` | Leaves ratio and test-RMSE change for 2% and 5% tolerances |
| `fig_hv_electricity.png` / `.pdf` | Hypervolume comparison figure |
| `fig_xai_electricity.png` / `.pdf` | SHAP share and rank-stability figure |
| `xai_rho_recomputed.csv` | Spearman rho per method, seed, and model kind (source of the rank-stability panel) |

## Key results

### Compact trade-off (median over methods and seeds)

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

### SHAP rank stability (mean Spearman rho vs. default model)

| Method | Accurate | Compact |
|---|---|---|
| MOPSO | 0.880 | 0.883 |
| NSGA-II | 0.882 | 0.869 |
| Optuna | 0.883 | 0.890 |
| Random | 0.879 | 0.862 |
| MOPSO-WHO | 0.885 | 0.869 |
| WHO | 0.844 | 0.815 (8 models) |

WHO compact has 8 models because two runs have no configuration within the 1% tolerance.

## LIME local explanations (UCI household dataset)

`results/lime_check_uci.csv` compares LIME local explanations with SHAP on the UCI dataset.
For each model, 100 test instances (sampled with `RandomState(1)`) were explained with
`LimeTabularExplainer` (regression mode, 5,000-row training background, `random_state=0`,
5 features, 2,000 perturbation samples per instance). For every instance, `overlap` is the
share of the LIME top-5 features that also appear in the SHAP top-5, and `local_r2` is the R2
of the local LIME surrogate model.

| Model | Instances | Top-5 LIME-SHAP overlap (mean ± sd) | LIME local R2 (mean ± sd) | LIME local R2 (median) |
|---|---|---|---|---|
| Default LightGBM | 100 | 0.584 ± 0.152 | 0.245 ± 0.204 | 0.167 |
| MOPSO-WHO compact (seed 1) | 100 | 0.582 ± 0.161 | 0.242 ± 0.194 | 0.181 |

The compact MOPSO-WHO model and the default model show the same level of LIME-SHAP agreement.
Local R2 values are low (many instances below 0.2), so LIME explanations should be read as
approximate local indications rather than faithful local models. LIME was computed for the
UCI dataset only.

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
