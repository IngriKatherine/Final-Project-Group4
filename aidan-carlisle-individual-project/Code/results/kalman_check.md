# K3v curve states as long-memory inputs (modifier `kalman`)

Rolling years 2019-2025, seeds [0, 1, 2] averaged. RMSE in USD/bbl. Change and per-year columns: % RMSE change with kalman (negative = better). DM negative favours kalman; CW one-sided for kalman. p-values Holm-adjusted over horizons.

| base                    |   horizon |   rmse_base |   rmse_kalman |   change_pct | years_better   |    DM |   DM_p_holm |     CW |   CW_p_holm |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:------------------------|----------:|------------:|--------------:|-------------:|:---------------|------:|------------:|-------:|------------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| supply_level_layer_tdnn |         1 |       1.738 |         1.75  |        0.684 | 0/7            | 1.552 |       0.189 | -0.628 |           1 |  0.103 |  1.196 |  0.265 |  1.07  |  0.144 |  0.102 |  0.268 |
| supply_level_layer_tdnn |         5 |       3.759 |         3.872 |        3.025 | 0/7            | 1.722 |       0.189 | -0.748 |           1 |  1.291 |  5.83  |  0.639 |  4.511 |  1.184 |  0.204 |  0.238 |
| supply_level_layer_tdnn |        20 |       6.887 |         7.389 |        7.289 | 2/7            | 1.86  |       0.189 | -0.308 |           1 |  5.821 | -0.003 |  4.931 | 18.865 |  5.822 | -1.657 |  1.422 |
| growth_layer_tdnn       |         1 |       1.737 |         1.745 |        0.421 | 3/7            | 1.052 |       0.553 | -0.15  |           1 | -0.504 |  0.093 | -0.232 |  1.094 |  0.077 | -0.049 |  0.155 |
| growth_layer_tdnn       |         5 |       3.743 |         3.824 |        2.174 | 3/7            | 1.328 |       0.553 | -0.297 |           1 | -2.086 | -0.006 |  1.026 |  5.234 |  1.267 | -0.065 |  0.202 |
| growth_layer_tdnn       |        20 |       6.944 |         7.358 |        5.955 | 2/7            | 1.256 |       0.553 |  0.006 |           1 | -0.003 | -7.116 |  6.532 | 20.237 |  4.008 |  0.477 |  2.518 |
| in_level_deep_tdnn      |         1 |       1.74  |         1.74  |        0.015 | 3/7            | 0.342 |       1     | -0.066 |           1 |  0.034 |  0.094 |  0.039 |  0.015 | -0.057 | -0.028 | -0.011 |
| in_level_deep_tdnn      |         5 |       3.806 |         3.811 |        0.126 | 2/7            | 1.403 |       0.482 | -1.254 |           1 |  0.295 |  0.263 |  0.207 |  0.116 | -0.075 | -0.009 |  0.152 |
| in_level_deep_tdnn      |        20 |       6.864 |         6.874 |        0.147 | 3/7            | 0.436 |       1     | -0.243 |           1 |  0.234 |  0.532 | -0.156 |  0.221 | -0.812 | -1.074 |  2.245 |

## rolling_select score (mean RMSE over years and horizons)

| base                    |   score_base |   score_kalman |   change_pct |
|:------------------------|-------------:|---------------:|-------------:|
| growth_layer_tdnn       |       3.9353 |         4.0554 |       3.0515 |
| in_level_deep_tdnn      |       3.9127 |         3.9172 |       0.1157 |
| supply_level_layer_tdnn |       3.9188 |         4.0829 |       4.1878 |
