# Input comparisons: overview (--deep --interactions both)

R2 against the random walk in % (positive = better than the random walk), forecasts averaged over seeds. Validation and test years per setup:

* **main_lstm**: LSTM · train to 2024, validate 2025, test 2026
* **main_tdnn**: TDNN · train to 2024, validate 2025, test 2026

## Every version

| setup     | version        |   val h1 |   val h5 |   val h20 |   test h1 |   test h5 |   test h20 |   test h20 seed spread $ |
|:----------|:---------------|---------:|---------:|----------:|----------:|----------:|-----------:|-------------------------:|
| main_lstm | Base (neither) |      0.3 |     -0.3 |       3.5 |      -0   |       0   |        0.4 |                     0.03 |
| main_lstm | + satellite    |      0.3 |      0.3 |      -1.1 |      -0   |      -0   |       -0.1 |                     0    |
| main_lstm | + chart        |     -0.8 |     -0.6 |      -1.5 |      -0   |      -1.1 |        0.6 |                     0.1  |
| main_lstm | + both         |     -0.5 |     -2.4 |      -2.2 |      -0.1 |      -1.2 |        1.4 |                     0.1  |
| main_lstm | + AIS only     |      0.4 |      0.8 |      13.9 |      -0.1 |      -0.6 |       -4   |                     0.28 |
| main_tdnn | Base (neither) |      0.3 |      0.9 |       5.6 |      -0   |      -0.1 |       -0.2 |                     0.03 |
| main_tdnn | + satellite    |     -0.4 |      1.3 |       9.1 |      -0   |      -0.1 |       -1.3 |                     0.03 |
| main_tdnn | + chart        |     -0.8 |     -0.8 |       2.4 |      -0.4 |      -3.3 |       -1.2 |                     0.19 |
| main_tdnn | + both         |     -0.7 |     -0.9 |      -5.2 |      -0.2 |      -1.1 |        1.2 |                     0.01 |
| main_tdnn | + AIS only     |     -0.5 |      0   |       3.9 |      -0   |      -0.3 |       -2.2 |                     0.19 |

## The version validation would choose, on its test year

| setup     | chosen on validation   |   test h1 |   test h5 |   test h20 | beats random walk on test at every horizon   |
|:----------|:-----------------------|----------:|----------:|-----------:|:---------------------------------------------|
| main_lstm | + AIS only             |      -0.1 |      -0.6 |       -4   | False                                        |
| main_tdnn | + satellite            |      -0   |      -0.1 |       -1.3 | False                                        |

Significance tests for each setup are in its own summary.md. No R2 here is tested; differences of a few tenths of a percent are within seed noise.
