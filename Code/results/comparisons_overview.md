# Input comparisons: overview

R2 against the random walk in % (positive = better than the random walk), forecasts averaged over seeds. Validation and test years per setup:

* **main_lstm**: LSTM · train to 2024, validate 2025, test 2026
* **main_tdnn**: TDNN · train to 2024, validate 2025, test 2026

## Every version

| setup     | version        |   val h1 |   val h5 |   val h20 |   test h1 |   test h5 |   test h20 |   test h20 seed spread $ |
|:----------|:---------------|---------:|---------:|----------:|----------:|----------:|-----------:|-------------------------:|
| main_lstm | Base (neither) |      0.3 |     -0.5 |      -4   |       0.1 |       0.1 |        0.2 |                     0.02 |
| main_lstm | + satellite    |      0   |      0.2 |       0.4 |       0.6 |       0.3 |        0.4 |                     0    |
| main_lstm | + chart        |     -0.4 |     -3.3 |       3.4 |       0.1 |      -0.1 |        1.8 |                     0.29 |
| main_lstm | + both         |     -2.1 |     -2.7 |       0.4 |      -0.5 |      -0   |        0.3 |                     0.04 |
| main_lstm | + AIS only     |      0.1 |      1.9 |       3.3 |       0.2 |      -1.7 |       -4.9 |                     0.64 |
| main_tdnn | Base (neither) |     -0.2 |      2.6 |      12.2 |      -0   |       0.3 |       -0.2 |                     0.04 |
| main_tdnn | + satellite    |     -2.1 |      0.1 |      14.5 |       2.1 |       1.2 |       -2.2 |                     0.07 |
| main_tdnn | + chart        |     -0.4 |     -3   |      -7.4 |      -0.6 |      -0.7 |        0.4 |                     0.1  |
| main_tdnn | + both         |     -0.3 |     -0.9 |      -1.8 |      -0   |      -0.6 |        0.9 |                     0.04 |
| main_tdnn | + AIS only     |     -1   |      1.5 |      17.1 |       1.1 |      -0.2 |       -1.8 |                     0.01 |

## The version validation would choose, on its test year

| setup     | chosen on validation   |   test h1 |   test h5 |   test h20 | beats random walk on test at every horizon   |
|:----------|:-----------------------|----------:|----------:|-----------:|:---------------------------------------------|
| main_lstm | + AIS only             |       0.2 |      -1.7 |       -4.9 | False                                        |
| main_tdnn | + AIS only             |       1.1 |      -0.2 |       -1.8 | False                                        |

Significance tests for each setup are in its own summary.md. No R2 here is tested; differences of a few tenths of a percent are within seed noise.
