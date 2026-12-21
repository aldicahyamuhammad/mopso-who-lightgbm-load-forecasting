# Runs made after the Colab experiments

This folder holds the result files of the runs that produced several values in the manuscript. They are listed in the section "Supplementary material (source of the manuscript values)" of the [main README](https://github.com/aldicahyamuhammad/mopso-who-lightgbm-load-forecasting/blob/main/README.md).

The folder `searches/` holds the 70 diagnostic search logs (`Electricity_<variant>_seed<k>.csv`, 7 variants x 10 seeds). The variants are `mopso300`, `nsga2300`, `optuna300`, `seq300`, `seq_ap`, `seq_arch`, and `seq_dup`; seeds are numbered 1 to 10. Read every CSV file with `pd.read_csv(..., float_precision="round_trip")`.
