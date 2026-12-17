# Runs made after the Colab experiments

This folder holds the result files of the runs that produced several values in the manuscript. They are listed in the section "Supplementary material (source of the manuscript values)" of the [main README](../../../README.md).

The folder `searches/` holds the 70 diagnostic search logs (`Electricity_<variant>_seed<k>.csv`, 7 variants x 10 seeds). Read every CSV file with `pd.read_csv(..., float_precision="round_trip")`.
