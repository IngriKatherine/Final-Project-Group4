# GDELT-enhanced GRU: results

Models with predictions: arima, gru_price_only, random_walk.
DM < 0: the first model is more accurate. CW > 0 favours the model over the random walk (one-sided). p-values adjusted with Holm across the 3 horizons within each family.

| period              |   horizon | model          |   n |    RMSE |     MAE |    MAPE |   DirAcc |   R2_OS_vs_RW |   seeds |   seed_RMSE_min |   seed_RMSE_max |     PT_p |   hit_rate_nonoverlap |
|:--------------------|----------:|:---------------|----:|--------:|--------:|--------:|---------:|--------------:|--------:|----------------:|----------------:|---------:|----------------------:|
| 2023-2025 (primary) |         1 | random_walk    | 746 |  1.4543 |  1.1245 |  1.541  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |         1 | arima          | 746 |  1.4544 |  1.1245 |  1.541  |   0.4839 |       -0.0001 |       1 |          1.4544 |          1.4544 |   0.7935 |                0.4853 |
| 2023-2025 (primary) |         1 | gru_price_only | 746 |  1.4548 |  1.1249 |  1.5413 |   0.4973 |       -0.0007 |       3 |          1.4549 |          1.4561 |   0.3825 |                0.5    |
| 2023-2025 (primary) |         5 | random_walk    | 746 |  3.2433 |  2.5303 |  3.4706 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |         5 | arima          | 746 |  3.2434 |  2.5303 |  3.4707 |   0.496  |       -0.0001 |       1 |          3.2434 |          3.2434 |   0.6949 |                0.48   |
| 2023-2025 (primary) |         5 | gru_price_only | 746 |  3.3084 |  2.586  |  3.5505 |   0.5013 |       -0.0405 |       3 |          3.2454 |          3.3861 |   0.2516 |                0.52   |
| 2023-2025 (primary) |        20 | random_walk    | 746 |  5.2274 |  4.211  |  5.7094 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |        20 | arima          | 746 |  5.2275 |  4.211  |  5.7095 |   0.4893 |       -0.0001 |       1 |          5.2275 |          5.2275 |   0.185  |                0.5526 |
| 2023-2025 (primary) |        20 | gru_price_only | 746 |  5.2729 |  4.2204 |  5.7114 |   0.5121 |       -0.0175 |       3 |          5.2705 |          5.291  |   0.515  |                0.5263 |
| 2026 (secondary)    |         1 | random_walk    | 221 |  3.725  |  2.5774 |  2.875  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |         1 | arima          | 221 |  3.7254 |  2.5772 |  2.875  |   0.5294 |       -0.0002 |       1 |          3.7254 |          3.7254 |   0.242  |                0.5294 |
| 2026 (secondary)    |         1 | gru_price_only | 221 |  3.7203 |  2.5847 |  2.8825 |   0.4796 |        0.0025 |       3 |          3.7187 |          3.7237 |   0.3777 |                0.4842 |
| 2026 (secondary)    |         5 | random_walk    | 221 |  7.5993 |  5.8611 |  6.516  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |         5 | arima          | 221 |  7.5997 |  5.8607 |  6.5156 |   0.5023 |       -0.0001 |       1 |          7.5997 |          7.5997 |   0.686  |                0.4667 |
| 2026 (secondary)    |         5 | gru_price_only | 221 |  7.5063 |  5.7632 |  6.3976 |   0.6063 |        0.0243 |       3 |          7.4677 |          7.635  |   0.018  |                0.6444 |
| 2026 (secondary)    |        20 | random_walk    | 221 | 14.2763 | 10.8795 | 12.3683 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |        20 | arima          | 221 | 14.2761 | 10.8797 | 12.3686 |   0.4977 |        0      |       1 |         14.2761 |         14.2761 |   0.9302 |                0.25   |
| 2026 (secondary)    |        20 | gru_price_only | 221 | 14.3669 | 11.0267 | 12.5184 |   0.4027 |       -0.0127 |       3 |         14.3322 |         14.4359 |   0.8171 |                0.3333 |

| period              | family                        |   horizon |      DM |   DM_p |      CW |   CW_p |   DM_p_holm |   CW_p_holm |
|:--------------------|:------------------------------|----------:|--------:|-------:|--------:|-------:|------------:|------------:|
| 2023-2025 (primary) | arima vs random_walk          |         1 |  0.8815 | 0.3784 | -0.8588 | 0.8048 |      0.3784 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk |         1 |  0.3461 | 0.7294 |  0.0151 | 0.494  |      0.7294 |      1      |
| 2023-2025 (primary) | arima vs random_walk          |         5 |  1.4171 | 0.1569 | -1.415  | 0.9215 |      0.3137 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk |         5 |  1.8366 | 0.0667 | -0.9541 | 0.83   |      0.2    |      1      |
| 2023-2025 (primary) | arima vs random_walk          |        20 |  1.6796 | 0.0935 | -1.7183 | 0.9571 |      0.2804 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk |        20 |  0.9874 | 0.3238 | -0.6198 | 0.7323 |      0.6476 |      1      |
| 2026 (secondary)    | arima vs random_walk          |         1 |  0.487  | 0.6267 | -0.4615 | 0.6778 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk |         1 | -0.5435 | 0.5873 |  0.7194 | 0.2359 |      1      |      0.4719 |
| 2026 (secondary)    | arima vs random_walk          |         5 |  0.3906 | 0.6964 | -0.3889 | 0.6513 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk |         5 | -0.5911 | 0.555  |  2.0916 | 0.0182 |      1      |      0.0547 |
| 2026 (secondary)    | arima vs random_walk          |        20 | -0.254  | 0.7998 |  0.2875 | 0.3869 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk |        20 |  0.6529 | 0.5145 | -0.5444 | 0.7069 |      1      |      0.7069 |
