# Supplementary material

Multi-Objective Swarm and Bayesian Hyperparameter Optimization of LightGBM for Energy Consumption Forecasting:
A Matched-Budget Benchmark with Shapley Additive Explanation Stability (manuscript for IEEE Access)

## What the manuscript cites here
- `Supplementary_Material.docx` and `.pdf`: Tables S1 to S9 and Section S1.
  - Table S1: test RMSE of the operating points relative to XGBoost and CatBoost (`T_oper_vs_other_models_v3.csv`, `T_oper_vs_catboost_wide_uci.csv`).
  - Table S2: test MAE and MAPE of the reference models and operating points (`T_errors_v4.csv`, `T_metric_rank_agreement_v4.csv`).
  - Table S3: front indicators, mean and SD over ten seeds (`new_runs/indicators.csv`).
  - Table S4: test RMSE after a refit on training plus validation data (`T_trainval_refit_summary.csv`).
  - Table S5: single-thread prediction time (`new_runs/latency_both.csv`, `T_latency_uci.csv`).
  - Table S6: TreeSHAP agreement of the tuned models and of the control groups (`T_shap_controls.csv`).
  - Table S7: search spaces of the tuned reference models.
  - Table S8: matched-pairs rank-biserial correlations (effect sizes) of the Wilcoxon signed-rank tests (`T_effect_sizes_hv.csv`, `T_effect_sizes_operating_points.csv`).
  - Table S9: bootstrap comparisons of TreeSHAP agreement: each optimizer's points against the accuracy-only baselines, and a new seed against tuning for the MOPSO-WHO points (`T_shap_rho_differences.csv`, `T_shap_reseed_vs_tuning.csv`).
  - Section S1: data cleaning, timing protocol, rolling-origin folds and the diagnostic searches.

Every number in these tables is written by `scripts/make_supplementary_tables.py` from the CSV files in `tables/`.

## Folders
- `tables/`: result tables (`T_*.csv`, `hv_per_seed_*.csv`, `key_numbers.json`) and `tables/new_runs/` (refits, indicators, latency, SHAP values, and one CSV per diagnostic search run in `new_runs/searches/`).
- `scripts/`: the code that wrote these tables, the figures and the supplementary document (listed below).
- `figures/`: the six manuscript figures (Fig01 to Fig06) at their final sizes, RGB PNG at 600 dpi, and two additional figures that the manuscript does not cite: the data splits (FigS1) and the rolling-origin re-evaluation (FigS2).
- `references/`: the 62 cited references as BibTeX, RIS and CSL-JSON for import into Mendeley, and `crossref_metadata.json`, the Crossref record of each of the 59 DOIs (all resolve to the cited work; none is retracted). The three references without a DOI are LightGBM and CatBoost (NeurIPS proceedings) and Holm (1979). 50 of the 62 references are IEEE publications (80.6%), 45 of them published from 2022 to 2026.
- `notebook/`: the recorded cells of the analyses, with their outputs (`mopso_revision_analysis.ipynb`, `notebook_revision_2026-12-09.ipynb`).

## Scripts
- `analysis.py`: recomputes the statistics of the manuscript from the stored result files; no model is trained. Run: `python -I analysis.py <mopso_revisi folder> <Colab Notebooks folder> <output folder>`
- `electricity_xgboost_catboost_refit.py`: refits the tuned Electricity XGBoost and CatBoost models of the original notebook (Optuna TPE, 100 trials, seeds 1 to 10) to count their leaves and runs their paired comparisons (`T_catboost_refit_elec.csv`, `T_xgboost_refit_elec.csv`, `T_baselines_elec_other.csv`, `T_vs_other_models_elec.csv`, `T_oper_vs_other_models.csv`). CatBoost reproduces the stored validation and test RMSE exactly only with the settings of the original tuning cell (`bootstrap_type="Bernoulli"`, `random_seed=seed`, `thread_count=-1`, no early stopping). Run: `MOPSO_ROOT=<mopso_revisi folder> python -I electricity_xgboost_catboost_refit.py`
- `extra_metrics_and_catboost.py`: refits the default model, all 238 operating points and the tuned reference models on both datasets and records test RMSE (checked against the stored value), MAE and MAPE (`new_runs/extra_metrics.csv`). Run: `MOPSO_ROOT=<mopso_revisi folder> OUT_DIR=new_runs python -I extra_metrics_and_catboost.py all`. The refits reproduce the stored test RMSE exactly, except the narrow UCI LightGBM baseline (seeds 1 to 9 differ by up to 0.7%, mean -0.08%; the original notebook's control rerun of seed 1 showed the same small mismatch).
- `finalize_v3_tables.py`, `finalize_v4_tables.py`: the reference-model, error and rank-agreement tables (`T_*_v3`, `T_*_v4`), `T_oper_vs_catboost_wide_uci.csv` and `T_trainval_refit_summary.csv`.
- `hpo_core.py`: loads the optimizer code of the original study verbatim from the authors' Colab notebook (code cells 12 to 22 of `mopso_revisi.ipynb`, placed at `inputs/mopso_revisi_colab.ipynb` next to the scripts folder); `hv_box()` is the fixed-box hypervolume of the manuscript and reproduces every stored per-seed hypervolume to 2e-16.
- `mopso_who_variant.py`, `run_extra_searches.py`, `analyze_extra_searches.py`: the diagnostic searches on Electricity (MOPSO-WHO with an archive-preserving hand-over, with duplicate rejection, and with both; MO-TPE, NSGA-II, MOPSO and MOPSO-WHO with 300 evaluations) and their tests (`T_variant_hv.csv`, `T_variant_tests.csv`, `T_budget300_*.csv`). With both switches off, the variant code reproduces the stored MOPSO-WHO run exactly. Run: `MOPSO_ROOT=<mopso_revisi folder> python run_extra_searches.py D_Electricity,C_Electricity`
- `reviewer_checks.py` (parts `testfront`, `indicators`, `byteshv`, `controls`, `trainval`, `catboost`): test refits of every validation-nondominated configuration, front indicators on validation and test data, hypervolume with model size in bytes, TreeSHAP of the control groups, refits on training plus validation data, and the UCI wide CatBoost refits. Run: `MOPSO_ROOT=<mopso_revisi folder> python -I reviewer_checks.py <part>` (log: `tables/new_runs/reviewer_checks.log`)
- `indicator_stats.py`: Friedman and Holm-corrected exact Wilcoxon tests of the front indicators (`T_indicators_summary.csv`, `T_indicators_pairs.csv`).
- `shap_rolling_truncation.py`, `shap_stats.py`, `shap_controls_stats.py`, `local_agreement.py`: TreeSHAP attributions on the same 1,000 test rows of each dataset, rank agreement with the default model, bootstrap intervals, control groups and row-wise agreement; also the Electricity rolling-origin re-evaluation and truncation of the wide Electricity models.
- `latency_both.py`: single-thread prediction time on one idle two-core Intel Xeon (2.3 GHz) machine (`new_runs/latency_both.csv`); the UCI times in `T_latency_uci.csv` were measured on Google Colaboratory.
- `fig_setup.py`, `fig_architecture.py`, `fig_final_layout.py`: the figures; `export_submission_figures.py`: the same figures as RGB files named `muham1.png` to `muham6.png` for submission (pixels unchanged).
- `effect_sizes.py`: matched-pairs rank-biserial correlations for the 30 pairwise hypervolume tests and for the 72 tests of the operating points against the default model and the narrow and wide LightGBM baselines. It reads only files in `tables/` and stops if any recomputed p-value differs from the stored test tables. Run from this folder: `python -I scripts/effect_sizes.py`
- `shap_agreement_differences.py`: 95% percentile bootstrap CIs (10,000 resamples) of the difference in mean Spearman rho with the default model between each optimizer's points and the narrow and wide baselines, and a paired bootstrap over the ten MOPSO-WHO configurations comparing the reseeded refits with tuning. Reads `tables/T_shap_controls.csv`. Run from this folder: `python -I scripts/shap_agreement_differences.py`
- `make_supplementary_tables.py`, `postprocess_supplement.py`: write the supplementary document. Run these three commands from this folder, in this order:
  - `python -I scripts/make_supplementary_tables.py`
  - `pandoc Supplementary_Tables.md -t docx --reference-doc=Supplementary_Material.docx -o Supplementary_Material.docx`
  - `python -I scripts/postprocess_supplement.py Supplementary_Material.docx`

## Fixed conventions
- All CSV files are read with `float_precision="round_trip"`.
- Hypervolume box: validation RMSE from 0.90r to 1.05r (r = validation RMSE of the default model), total leaves from 100 to 6,200, reference point (1, 1).
- Accurate point: lowest validation RMSE. Compact point: fewest leaves among configurations with validation RMSE `<= 1.01r`. If no configuration satisfies this condition, the run has no compact point: this happens for WHO seeds 3 and 4 on Electricity (lowest validation RMSE 4.2827 and 4.2158, against 1.01r = 4.1888). Electricity therefore has 118 selected configurations and the UCI household data 120, 238 in total.
- Holm correction within families of six tests (one per optimizer); over the ten pairs of the five tuned Electricity reference models (`T_vs_other_models_elec_v3.csv`); over 15 pairs for the hypervolume comparisons.
- Rank-biserial correlation r = (T+ - T-)/(T+ + T-), with T+ and T- the rank sums of the positive and negative nonzero differences; zero differences are dropped, as in the tests.

## Files in the authors' Colab output that are not used
The files written to `results_electricity_31feat/` by the Colab rolling-origin, SHAP, latency and truncation cells were produced after reading the CSV files with the default pandas float parser. That parser changes the last digit of 18% to 27% of the cells, and LightGBM, which bins the raw float64 values, then gives different models: the default model's validation and test RMSE become 4.1360 and 5.4435 MW instead of the stored 4.1473 and 5.4552 MW, and the first rolling-origin fold of the default model 5.2123 MW instead of 5.2468 MW. The manuscript uses the runs in `tables/new_runs/`, which read every CSV with `float_precision="round_trip"` and reproduce the stored values. CatBoost results are not affected, because CatBoost converts its inputs to float32.

## Changes
- 9 December 2026: diagnostic searches, TreeSHAP of all operating points, Electricity rolling origin and truncation, latency on both datasets.
- 13 December 2026: supplementary tables, test-front refits, front indicators, control groups, refits on training plus validation data, UCI wide CatBoost refits.
- 14 December 2026: `Supplementary_Material` replaces `Supplementary_Tables` and adds Table S7 and Section S1, moved from the manuscript; figures at their final sizes; no plotted value changed.
- 19 December 2026: Table S8 (effect sizes) and `scripts/effect_sizes.py`; table rules of the supplementary document written by `scripts/postprocess_supplement.py`; title with lower-case "with"; three references replaced by IEEE publications from 2022 to 2024 (Miao et al. 2023, Asiri et al. 2024, Tabanelli et al. 2022); in the Mendeley export, the year of Kennedy and Eberhart (1995) corrected from 1948, a page number read as the year. No result changed.
- 19 December 2026, second check: Table S9 and `scripts/shap_agreement_differences.py` (the household compact points of five optimizers agree slightly less with the default model than the accuracy-only baselines; a new seed moves the accurate points about half as far as tuning); reference 36 lists its fourth author as "Deepthi K", the name registered with Crossref (given name Deepthi, family name K). No stored result changed.
- 21 December 2026: changes for the IEEE Access template check. Title without the abbreviation SHAP ("... with Shapley Additive Explanation Stability"); figures re-rendered at 600 dpi from the same scripts and data (the experiment outputs of the uploaded `mopso_revisi` archive) and saved as RGB without an alpha channel; publication months added to 14 journal references from their Crossref issue dates. No stored result and no plotted value changed.
- 21 December 2026, reference check against the IEEE Reference Preparation Assistant: journal abbreviations of references 3 (IEEE Trans. Power Deliv.), 30 (Nat. Mach. Intell.) and 59 (Scand. J. Stat. Theory Appl.); author names D. Jahier Pagliari [18], E. Thu Thu Tun [33], K. Deepthi [36] and Q. E. Alahy Ratul [53]; *et al.* in italics; typographic quotation marks around paper titles; conference locations from the Crossref event records (from the NeurIPS and EMO proceedings for references 4, 49 and 60). In the Mendeley export, multi-word family names are kept whole and the conference location is stored as event-place. No stored result changed.
