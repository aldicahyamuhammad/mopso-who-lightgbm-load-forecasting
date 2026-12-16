# MOPSO-WHO LightGBM Load Forecasting

Code and result files for the paper **"Balancing Accuracy and Model Size in LightGBM Load Forecasting: A Matched-Budget Evaluation of Sequential MOPSO-WHO Hyperparameter Search With SHAP Stability Analysis"** (A. C. Muhammad, I G. D. Nugraha, R. F. Sari; Universitas Indonesia).

LightGBM is tuned for one-hour-ahead load forecasting with two objectives: validation RMSE and log10 of the total leaf count. Six optimizers (random search, MO-TPE, NSGA-II, MOPSO, WHO, and a sequential MOPSO-WHO) are compared under a matched budget of 100 evaluations and ten seeds. Selected models are analysed with TreeSHAP (and LIME on the household data).

## Repository structure

| Path | Content |
|---|---|
| `notebooks/mopso_revisi.ipynb` | Main notebook: preprocessing, optimizers, statistics, SHAP and LIME analysis |
| `notebooks/mopso_electricity.ipynb` | Notebook containing the UCI pipeline and the aggregate-load (Electricity) pipeline |
| `data/hourly_features.csv` | Hourly feature table derived from the UCI household data |
| `results/` | UCI household results (per-seed logs in `final/`, summary and test tables, figures) |
| `results_electricity_31feat/` | Electricity results with the final 31 input features (used in the paper) |
| `results_electricity_29feat/` | Electricity ablation with 29 features (without the loads 24 h and 168 h before the target) |
| `results_electricity/` | Initial Electricity run written by the notebook (29 features) |

Each `final/` folder holds the evaluation logs (`<method>_seed<k>.csv`, k = 1..10) of the six optimizers: `random`, `optuna` (MO-TPE), `nsga2`, `mopso`, `who`, `seq` (MOPSO-WHO).

## Data

Raw files are not included because of their size. Download them and place them under `data/`:

- Individual Household Electric Power Consumption: Hébrail & Bérard (2006), UCI Machine Learning Repository, https://doi.org/10.24432/C58K54
- ElectricityLoadDiagrams20112014: Trindade (2015), UCI Machine Learning Repository, https://doi.org/10.24432/C58C86

Preprocessing is described in the paper (Section III-B): UCI gaps up to 60 minutes are interpolated and minutes are averaged to hours; for Electricity, the 313 of 370 clients with fewer than 5 zero readings since 1 January 2012 are summed to hourly load.

## Environment

Python 3.13 on Google Colab (CPU).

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
4. Summary tables, Holm-corrected tests, and figures are produced from those logs.

Runs use seeds 1 to 10 for every method. Refit LightGBM models can differ slightly across library versions.

## License

MIT, see `LICENSE`.

## Citation

If you use this code, please cite the paper (under review):

A. C. Muhammad, I G. D. Nugraha, and R. F. Sari, "Balancing Accuracy and Model Size in LightGBM Load Forecasting: A Matched-Budget Evaluation of Sequential MOPSO-WHO Hyperparameter Search With SHAP Stability Analysis," manuscript submitted to IEEE Access, 2026.
