# GDELT-enhanced GRU: results

Models with predictions: arima, gru_price_news, gru_price_news_masked, gru_price_only, random_walk, ridge_news, xgb_news.
DM < 0: the first model is more accurate. CW > 0 favours the model over the random walk (one-sided). p-values adjusted with Holm across the 3 horizons within each family.

| period              |   horizon | model                 |   n |    RMSE |     MAE |    MAPE |   DirAcc |   R2_OS_vs_RW |   seeds |   seed_RMSE_min |   seed_RMSE_max |     PT_p |   hit_rate_nonoverlap |
|:--------------------|----------:|:----------------------|----:|--------:|--------:|--------:|---------:|--------------:|--------:|----------------:|----------------:|---------:|----------------------:|
| 2023-2025 (primary) |         1 | random_walk           | 746 |  1.4543 |  1.1245 |  1.541  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |         1 | arima                 | 746 |  1.4544 |  1.1245 |  1.541  |   0.4839 |       -0.0001 |       1 |          1.4544 |          1.4544 |   0.7935 |                0.4853 |
| 2023-2025 (primary) |         1 | gru_price_only        | 746 |  1.4548 |  1.1249 |  1.5413 |   0.4973 |       -0.0007 |       3 |          1.4549 |          1.4561 |   0.3825 |                0.5    |
| 2023-2025 (primary) |         1 | gru_price_news        | 746 |  1.4628 |  1.1295 |  1.5496 |   0.508  |       -0.0118 |       3 |          1.4571 |          1.4719 |   0.5887 |                0.508  |
| 2023-2025 (primary) |         1 | ridge_news            | 746 |  1.6165 |  1.2479 |  1.7138 |   0.4718 |       -0.2355 |       1 |          1.6165 |          1.6165 |   0.9472 |                0.4732 |
| 2023-2025 (primary) |         1 | xgb_news              | 746 |  1.4533 |  1.1243 |  1.5405 |   0.4933 |        0.0013 |       3 |          1.4529 |          1.454  |   0.0081 |                0.496  |
| 2023-2025 (primary) |         1 | gru_price_news_masked | 746 |  1.4541 |  1.1251 |  1.5414 |   0.492  |        0.0003 |       3 |          1.453  |          1.4563 |   0.2666 |                0.4946 |
| 2023-2025 (primary) |         5 | random_walk           | 746 |  3.2433 |  2.5303 |  3.4706 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |         5 | arima                 | 746 |  3.2434 |  2.5303 |  3.4707 |   0.496  |       -0.0001 |       1 |          3.2434 |          3.2434 |   0.6949 |                0.48   |
| 2023-2025 (primary) |         5 | gru_price_only        | 746 |  3.3084 |  2.586  |  3.5505 |   0.5013 |       -0.0405 |       3 |          3.2454 |          3.3861 |   0.2516 |                0.52   |
| 2023-2025 (primary) |         5 | gru_price_news        | 746 |  3.3653 |  2.6345 |  3.6417 |   0.496  |       -0.0766 |       3 |          3.295  |          3.4221 |   0.5619 |                0.4733 |
| 2023-2025 (primary) |         5 | ridge_news            | 746 |  3.6089 |  2.8263 |  3.9148 |   0.4544 |       -0.2381 |       1 |          3.6089 |          3.6089 |   0.9071 |                0.44   |
| 2023-2025 (primary) |         5 | xgb_news              | 746 |  3.238  |  2.5286 |  3.4658 |   0.5    |        0.0033 |       3 |          3.2371 |          3.239  |   0.8301 |                0.52   |
| 2023-2025 (primary) |         5 | gru_price_news_masked | 746 |  3.2495 |  2.5329 |  3.4764 |   0.4933 |       -0.0038 |       3 |          3.2277 |          3.2668 |   0.2214 |                0.5    |
| 2023-2025 (primary) |        20 | random_walk           | 746 |  5.2274 |  4.211  |  5.7094 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2023-2025 (primary) |        20 | arima                 | 746 |  5.2275 |  4.211  |  5.7095 |   0.4893 |       -0.0001 |       1 |          5.2275 |          5.2275 |   0.185  |                0.5526 |
| 2023-2025 (primary) |        20 | gru_price_only        | 746 |  5.2729 |  4.2204 |  5.7114 |   0.5121 |       -0.0175 |       3 |          5.2705 |          5.291  |   0.515  |                0.5263 |
| 2023-2025 (primary) |        20 | gru_price_news        | 746 |  6.592  |  5.4273 |  7.5916 |   0.4786 |       -0.5903 |       3 |          6.4691 |          6.8474 |   0.0338 |                0.5263 |
| 2023-2025 (primary) |        20 | ridge_news            | 746 |  5.7784 |  4.7338 |  6.5013 |   0.4772 |       -0.2219 |       1 |          5.7784 |          5.7784 |   0.2254 |                0.5263 |
| 2023-2025 (primary) |        20 | xgb_news              | 746 |  5.3377 |  4.3446 |  5.9441 |   0.4933 |       -0.0426 |       3 |          5.2767 |          5.4042 |   0.0817 |                0.5263 |
| 2023-2025 (primary) |        20 | gru_price_news_masked | 746 |  5.4198 |  4.3343 |  5.8608 |   0.5308 |       -0.075  |       3 |          5.4283 |          5.4575 |   0.82   |                0.4737 |
| 2026 (secondary)    |         1 | random_walk           | 221 |  3.725  |  2.5774 |  2.875  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |         1 | arima                 | 221 |  3.7254 |  2.5772 |  2.875  |   0.5294 |       -0.0002 |       1 |          3.7254 |          3.7254 |   0.242  |                0.5294 |
| 2026 (secondary)    |         1 | gru_price_only        | 221 |  3.7203 |  2.5847 |  2.8825 |   0.4796 |        0.0025 |       3 |          3.7187 |          3.7237 |   0.3777 |                0.4842 |
| 2026 (secondary)    |         1 | gru_price_news        | 221 |  3.7574 |  2.6482 |  2.9438 |   0.4434 |       -0.0175 |       3 |          3.7515 |          3.7663 |   0.7792 |                0.448  |
| 2026 (secondary)    |         1 | ridge_news            | 221 |  4.0595 |  2.9226 |  3.248  |   0.4706 |       -0.1877 |       1 |          4.0595 |          4.0595 |   0.7504 |                0.4706 |
| 2026 (secondary)    |         1 | xgb_news              | 221 |  3.7362 |  2.5861 |  2.8844 |   0.448  |       -0.006  |       3 |          3.7317 |          3.746  |   0.6819 |                0.4525 |
| 2026 (secondary)    |         1 | gru_price_news_masked | 221 |  3.7228 |  2.5819 |  2.8797 |   0.4434 |        0.0012 |       3 |          3.7206 |          3.7245 |   0.7696 |                0.448  |
| 2026 (secondary)    |         5 | random_walk           | 221 |  7.5993 |  5.8611 |  6.516  | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |         5 | arima                 | 221 |  7.5997 |  5.8607 |  6.5156 |   0.5023 |       -0.0001 |       1 |          7.5997 |          7.5997 |   0.686  |                0.4667 |
| 2026 (secondary)    |         5 | gru_price_only        | 221 |  7.5063 |  5.7632 |  6.3976 |   0.6063 |        0.0243 |       3 |          7.4677 |          7.635  |   0.018  |                0.6444 |
| 2026 (secondary)    |         5 | gru_price_news        | 221 |  7.8625 |  5.9887 |  6.5625 |   0.5339 |       -0.0705 |       3 |          7.7341 |          8.1218 |   0.0853 |                0.5556 |
| 2026 (secondary)    |         5 | ridge_news            | 221 |  8.248  |  6.1715 |  6.7852 |   0.5249 |       -0.178  |       1 |          8.248  |          8.248  |   0.2385 |                0.5333 |
| 2026 (secondary)    |         5 | xgb_news              | 221 |  7.593  |  5.8465 |  6.5004 |   0.4706 |        0.0017 |       3 |          7.5733 |          7.6065 |   0.7663 |                0.4444 |
| 2026 (secondary)    |         5 | gru_price_news_masked | 221 |  7.6091 |  5.8659 |  6.52   |   0.5158 |       -0.0026 |       3 |          7.5992 |          7.6336 |   0.7189 |                0.4889 |
| 2026 (secondary)    |        20 | random_walk           | 221 | 14.2763 | 10.8795 | 12.3683 | nan      |        0      |       0 |        nan      |        nan      | nan      |              nan      |
| 2026 (secondary)    |        20 | arima                 | 221 | 14.2761 | 10.8797 | 12.3686 |   0.4977 |        0      |       1 |         14.2761 |         14.2761 |   0.9302 |                0.25   |
| 2026 (secondary)    |        20 | gru_price_only        | 221 | 14.3669 | 11.0267 | 12.5184 |   0.4027 |       -0.0127 |       3 |         14.3322 |         14.4359 |   0.8171 |                0.3333 |
| 2026 (secondary)    |        20 | gru_price_news        | 221 | 14.1983 | 11.1528 | 12.5387 |   0.5339 |        0.0109 |       3 |         14.1556 |         14.3784 |   0.6673 |                0.4167 |
| 2026 (secondary)    |        20 | ridge_news            | 221 | 15.7193 | 13.0219 | 14.6076 |   0.4615 |       -0.2124 |       1 |         15.7193 |         15.7193 |   0.8171 |                0.3333 |
| 2026 (secondary)    |        20 | xgb_news              | 221 | 14.4266 | 11.2446 | 12.6697 |   0.4525 |       -0.0212 |       3 |         14.4074 |         14.489  |   0.7164 |                0.3333 |
| 2026 (secondary)    |        20 | gru_price_news_masked | 221 | 14.5648 | 11.3546 | 12.8555 |   0.4977 |       -0.0408 |       3 |         14.46   |         14.7114 |   0.3327 |                0.5833 |

| period              | family                                     |   horizon |      DM |   DM_p |       CW |     CW_p |   DM_p_holm |   CW_p_holm |
|:--------------------|:-------------------------------------------|----------:|--------:|-------:|---------:|---------:|------------:|------------:|
| 2023-2025 (primary) | arima vs random_walk                       |         1 |  0.8815 | 0.3784 |  -0.8588 |   0.8048 |      0.3784 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk              |         1 |  0.3461 | 0.7294 |   0.0151 |   0.494  |      0.7294 |      1      |
| 2023-2025 (primary) | gru_price_news vs random_walk              |         1 |  1.8233 | 0.0687 |  -0.4883 |   0.6873 |      0.0687 |      1      |
| 2023-2025 (primary) | ridge_news vs random_walk                  |         1 |  5.9978 | 0      |  -1.2367 |   0.8919 |      0      |      1      |
| 2023-2025 (primary) | xgb_news vs random_walk                    |         1 | -1.1052 | 0.2694 |   1.3113 |   0.0949 |      0.8083 |      0.2846 |
| 2023-2025 (primary) | gru_price_news vs gru_price_only (PRIMARY) |         1 |  1.5383 | 0.1244 | nan      | nan      |      0.2488 |    nan      |
| 2023-2025 (primary) | gru_price_news vs news masked              |         1 |  1.6035 | 0.1092 | nan      | nan      |      0.1092 |    nan      |
| 2023-2025 (primary) | gru_price_news vs arima                    |         1 |  1.8042 | 0.0716 | nan      | nan      |      0.0716 |    nan      |
| 2023-2025 (primary) | gru_price_news vs ridge_news               |         1 | -5.8326 | 0      | nan      | nan      |      0      |    nan      |
| 2023-2025 (primary) | gru_price_news vs xgb_news                 |         1 |  1.7987 | 0.0725 | nan      | nan      |      0.0725 |    nan      |
| 2023-2025 (primary) | arima vs random_walk                       |         5 |  1.4171 | 0.1569 |  -1.415  |   0.9215 |      0.3137 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk              |         5 |  1.8366 | 0.0667 |  -0.9541 |   0.83   |      0.2    |      1      |
| 2023-2025 (primary) | gru_price_news vs random_walk              |         5 |  2.369  | 0.0181 |  -0.6132 |   0.7301 |      0.0362 |      1      |
| 2023-2025 (primary) | ridge_news vs random_walk                  |         5 |  4.8026 | 0      |  -1.6488 |   0.9504 |      0      |      1      |
| 2023-2025 (primary) | xgb_news vs random_walk                    |         5 | -0.8628 | 0.3885 |   1.084  |   0.1392 |      0.8083 |      0.2846 |
| 2023-2025 (primary) | gru_price_news vs gru_price_only (PRIMARY) |         5 |  0.9134 | 0.3613 | nan      | nan      |      0.3613 |    nan      |
| 2023-2025 (primary) | gru_price_news vs news masked              |         5 |  2.5059 | 0.0124 | nan      | nan      |      0.0249 |    nan      |
| 2023-2025 (primary) | gru_price_news vs arima                    |         5 |  2.3676 | 0.0182 | nan      | nan      |      0.0363 |    nan      |
| 2023-2025 (primary) | gru_price_news vs ridge_news               |         5 | -4.0045 | 0.0001 | nan      | nan      |      0.0001 |    nan      |
| 2023-2025 (primary) | gru_price_news vs xgb_news                 |         5 |  2.2403 | 0.0254 | nan      | nan      |      0.0507 |    nan      |
| 2023-2025 (primary) | arima vs random_walk                       |        20 |  1.6796 | 0.0935 |  -1.7183 |   0.9571 |      0.2804 |      1      |
| 2023-2025 (primary) | gru_price_only vs random_walk              |        20 |  0.9874 | 0.3238 |  -0.6198 |   0.7323 |      0.6476 |      1      |
| 2023-2025 (primary) | gru_price_news vs random_walk              |        20 |  3.525  | 0.0004 |  -0.6059 |   0.7277 |      0.0013 |      1      |
| 2023-2025 (primary) | ridge_news vs random_walk                  |        20 |  2.5379 | 0.0114 |  -0.5419 |   0.7061 |      0.0114 |      1      |
| 2023-2025 (primary) | xgb_news vs random_walk                    |        20 |  0.8822 | 0.3779 |   0.1349 |   0.4463 |      0.8083 |      0.4463 |
| 2023-2025 (primary) | gru_price_news vs gru_price_only (PRIMARY) |        20 |  3.2744 | 0.0011 | nan      | nan      |      0.0033 |    nan      |
| 2023-2025 (primary) | gru_price_news vs news masked              |        20 |  2.9035 | 0.0038 | nan      | nan      |      0.0114 |    nan      |
| 2023-2025 (primary) | gru_price_news vs arima                    |        20 |  3.5248 | 0.0004 | nan      | nan      |      0.0013 |    nan      |
| 2023-2025 (primary) | gru_price_news vs ridge_news               |        20 |  2.9628 | 0.0031 | nan      | nan      |      0.0031 |    nan      |
| 2023-2025 (primary) | gru_price_news vs xgb_news                 |        20 |  4.2354 | 0      | nan      | nan      |      0.0001 |    nan      |
| 2026 (secondary)    | arima vs random_walk                       |         1 |  0.487  | 0.6267 |  -0.4615 |   0.6778 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk              |         1 | -0.5435 | 0.5873 |   0.7194 |   0.2359 |      1      |      0.4719 |
| 2026 (secondary)    | gru_price_news vs random_walk              |         1 |  0.6916 | 0.4899 |   0.0916 |   0.4635 |      1      |      0.8062 |
| 2026 (secondary)    | ridge_news vs random_walk                  |         1 |  3.6861 | 0.0003 |  -0.8857 |   0.8121 |      0.0009 |      1      |
| 2026 (secondary)    | xgb_news vs random_walk                    |         1 |  1.5436 | 0.1241 |  -1.4209 |   0.9223 |      0.3724 |      1      |
| 2026 (secondary)    | gru_price_news vs gru_price_only (PRIMARY) |         1 |  0.9099 | 0.3638 | nan      | nan      |      0.8398 |    nan      |
| 2026 (secondary)    | gru_price_news vs news masked              |         1 |  0.7989 | 0.4252 | nan      | nan      |      0.8504 |    nan      |
| 2026 (secondary)    | gru_price_news vs arima                    |         1 |  0.6793 | 0.4977 | nan      | nan      |      1      |    nan      |
| 2026 (secondary)    | gru_price_news vs ridge_news               |         1 | -3.6839 | 0.0003 | nan      | nan      |      0.0009 |    nan      |
| 2026 (secondary)    | gru_price_news vs xgb_news                 |         1 |  0.4559 | 0.6489 | nan      | nan      |      1      |    nan      |
| 2026 (secondary)    | arima vs random_walk                       |         5 |  0.3906 | 0.6964 |  -0.3889 |   0.6513 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk              |         5 | -0.5911 | 0.555  |   2.0916 |   0.0182 |      1      |      0.0547 |
| 2026 (secondary)    | gru_price_news vs random_walk              |         5 |  0.7933 | 0.4285 |   0.2454 |   0.4031 |      1      |      0.8062 |
| 2026 (secondary)    | ridge_news vs random_walk                  |         5 |  1.3337 | 0.1837 |   0.0127 |   0.4949 |      0.3674 |      1      |
| 2026 (secondary)    | xgb_news vs random_walk                    |         5 | -0.2395 | 0.8109 |   0.3966 |   0.3458 |      1      |      1      |
| 2026 (secondary)    | gru_price_news vs gru_price_only (PRIMARY) |         5 |  1.0832 | 0.2799 | nan      | nan      |      0.8398 |    nan      |
| 2026 (secondary)    | gru_price_news vs news masked              |         5 |  0.7606 | 0.4477 | nan      | nan      |      0.8504 |    nan      |
| 2026 (secondary)    | gru_price_news vs arima                    |         5 |  0.7911 | 0.4298 | nan      | nan      |      1      |    nan      |
| 2026 (secondary)    | gru_price_news vs ridge_news               |         5 | -1.8992 | 0.0589 | nan      | nan      |      0.0589 |    nan      |
| 2026 (secondary)    | gru_price_news vs xgb_news                 |         5 |  0.8511 | 0.3956 | nan      | nan      |      1      |    nan      |
| 2026 (secondary)    | arima vs random_walk                       |        20 | -0.254  | 0.7998 |   0.2875 |   0.3869 |      1      |      1      |
| 2026 (secondary)    | gru_price_only vs random_walk              |        20 |  0.6529 | 0.5145 |  -0.5444 |   0.7069 |      1      |      0.7069 |
| 2026 (secondary)    | gru_price_news vs random_walk              |        20 | -0.1248 | 0.9008 |   0.6995 |   0.2421 |      1      |      0.7263 |
| 2026 (secondary)    | ridge_news vs random_walk                  |        20 |  1.286  | 0.1998 |  -0.0705 |   0.5281 |      0.3674 |      1      |
| 2026 (secondary)    | xgb_news vs random_walk                    |        20 |  0.3179 | 0.7508 |   0.1051 |   0.4582 |      1      |      1      |
| 2026 (secondary)    | gru_price_news vs gru_price_only (PRIMARY) |        20 | -0.3172 | 0.7514 | nan      | nan      |      0.8398 |    nan      |
| 2026 (secondary)    | gru_price_news vs news masked              |        20 | -1.1465 | 0.2528 | nan      | nan      |      0.7585 |    nan      |
| 2026 (secondary)    | gru_price_news vs arima                    |        20 | -0.1246 | 0.901  | nan      | nan      |      1      |    nan      |
| 2026 (secondary)    | gru_price_news vs ridge_news               |        20 | -2.3251 | 0.021  | nan      | nan      |      0.042  |    nan      |
| 2026 (secondary)    | gru_price_news vs xgb_news                 |        20 | -0.4904 | 0.6243 | nan      | nan      |      1      |    nan      |
