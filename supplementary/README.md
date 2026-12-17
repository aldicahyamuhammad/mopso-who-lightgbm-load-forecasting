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

A description of each script and how to run it will be added here.
