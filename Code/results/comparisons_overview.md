# Input comparisons: overview

R2 against the random walk in % (positive = better than the random walk), forecasts averaged over seeds. Validation and test years per setup:

* **main_lstm**: LSTM · train to 2024, validate 2025, test 2026
* **main_tdnn**: TDNN · train to 2024, validate 2025, test 2026
* **fold2025_lstm**: LSTM · train to 2023, validate 2024, test 2025
* **fold2025_tdnn**: TDNN · train to 2023, validate 2024, test 2025
* **multi_lstm**: LSTM · train to 2021, validate 2022-2025, test 2026
* **multi_tdnn**: TDNN · train to 2021, validate 2022-2025, test 2026

## Every version

| setup         | version        |   val h1 |   val h5 |   val h20 |   test h1 |   test h5 |   test h20 |   test h20 seed spread $ |
|:--------------|:---------------|---------:|---------:|----------:|----------:|----------:|-----------:|-------------------------:|
| main_lstm     | Base (neither) |      0   |     -1.2 |     -14   |       0   |       0.4 |        0.2 |                     0.01 |
| main_lstm     | + satellite    |      0.5 |      0.5 |       1   |       0.1 |       0.2 |        2.7 |                     0.16 |
| main_lstm     | + chart        |     -1.2 |     -3.9 |      -8   |      -0.4 |       0   |        0.9 |                     0.04 |
| main_lstm     | + both         |     -1.6 |     -2.1 |      -5   |      -0.4 |      -1   |        1.4 |                     0.13 |
| main_lstm     | + AIS only     |      1   |      3.8 |      -0.5 |       0.1 |       1.5 |       10   |                     0.71 |
| main_tdnn     | Base (neither) |     -0.1 |      1.8 |      17.8 |       0.1 |      -0.1 |       -1.6 |                     0.11 |
| main_tdnn     | + satellite    |      0.9 |      3.3 |      22.3 |       0.1 |       0.8 |        0.1 |                     0.85 |
| main_tdnn     | + chart        |     -2   |     -3.7 |      -3.9 |      -0.3 |      -0.6 |        2   |                     0.01 |
| main_tdnn     | + both         |      0.2 |     -3.1 |       1.4 |      -0.1 |      -1.4 |        1.1 |                     0.1  |
| main_tdnn     | + AIS only     |     -0.4 |      1.7 |      19.6 |       0.2 |      -0.9 |      -21.7 |                     1.72 |
| fold2025_lstm | Base (neither) |     -0.1 |     -2.3 |      -6.5 |       0.2 |      -0.8 |       -9.4 |                     0.03 |
| fold2025_lstm | + satellite    |      0   |     -1.7 |     -11.2 |       0.2 |      -0.9 |      -11.6 |                     0.06 |
| fold2025_tdnn | Base (neither) |     -0.1 |      0.9 |       2.4 |      -0.1 |       0.3 |        1.2 |                     0.3  |
| fold2025_tdnn | + satellite    |     -0.3 |      0.1 |      -4.1 |       0.4 |      -0.1 |       -0.1 |                     0.04 |
| multi_lstm    | Base (neither) |     -0.2 |     -1.8 |      -6.7 |       0.1 |       0.6 |        1.2 |                     0.15 |
| multi_lstm    | + AIS only     |      0.1 |     -0.8 |     -12   |      -0.1 |      -0.4 |        0.5 |                     0.57 |
| multi_tdnn    | Base (neither) |      0.1 |      0.2 |       1.5 |      -0.1 |      -1   |       -5.6 |                     0.87 |
| multi_tdnn    | + AIS only     |     -0.1 |      0.7 |       0.4 |      -0.5 |      -3   |      -12.8 |                     0.87 |

## The version validation would choose, on its test year

| setup         | chosen on validation   |   test h1 |   test h5 |   test h20 | beats random walk on test at every horizon   |
|:--------------|:-----------------------|----------:|----------:|-----------:|:---------------------------------------------|
| main_lstm     | + AIS only             |       0.1 |       1.5 |       10   | True                                         |
| main_tdnn     | + satellite            |       0.1 |       0.8 |        0.1 | True                                         |
| fold2025_lstm | Base (neither)         |       0.2 |      -0.8 |       -9.4 | False                                        |
| fold2025_tdnn | Base (neither)         |      -0.1 |       0.3 |        1.2 | False                                        |
| multi_lstm    | Base (neither)         |       0.1 |       0.6 |        1.2 | True                                         |
| multi_tdnn    | Base (neither)         |      -0.1 |      -1   |       -5.6 | False                                        |

Significance tests for each setup are in its own summary.md. No R2 here is tested; differences of a few tenths of a percent are within seed noise.
