# Satellite x chart comparison (long memory: lstm, deeper, interactions: both, supply inputs: growth)

Seeds [0, 1]; forecasts averaged over seeds. Parameters: Base (neither) 117,475, + satellite 118,755, + chart 298,307, + both 299,587, + AIS only 117,731.
Split: train to 2024, validate 2025, test 2026.
Plan and tests fixed in main_model/input_ablation.py before running. Choose on validation; 2026 was already seen in earlier project work.

## Satellite coverage

| split   |   origins |   with_satellite |   share | first_satellite_day   |
|:--------|----------:|-----------------:|--------:|:----------------------|
| train   |      4705 |              512 |   0.109 | 2023-01-13            |
| val     |       260 |              260 |   1     | 2025-01-01            |
| test    |       237 |              237 |   1     | 2026-01-01            |

## Accuracy

| split   | model          |   horizon |   n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |   seed_rmse_std |
|:--------|:---------------|----------:|----:|-----------:|----------:|----------:|---------------:|----------------:|
| val     | Base (neither) |         1 | 260 |     1.2836 |    0.9247 |    0.504  |         0.0032 |          0.0002 |
| val     | Base (neither) |         5 | 256 |     3.0379 |    2.1658 |    0.5294 |        -0.003  |          0.0023 |
| val     | Base (neither) |        20 | 241 |     4.087  |    3.1903 |    0.668  |         0.0345 |          0.1912 |
| val     | + satellite    |         1 | 260 |     1.2838 |    0.9247 |    0.504  |         0.0028 |          0.0002 |
| val     | + satellite    |         5 | 256 |     3.0283 |    2.162  |    0.5529 |         0.0034 |          0.004  |
| val     | + satellite    |        20 | 241 |     4.1831 |    3.3002 |    0.3071 |        -0.0114 |          0.0227 |
| val     | + chart        |         1 | 260 |     1.2906 |    0.9313 |    0.4839 |        -0.0077 |          0.0044 |
| val     | + chart        |         5 | 256 |     3.0423 |    2.1806 |    0.4667 |        -0.0059 |          0.0285 |
| val     | + chart        |        20 | 241 |     4.1904 |    3.3247 |    0.4481 |        -0.0149 |          0.1145 |
| val     | + both         |         1 | 260 |     1.2887 |    0.9319 |    0.4758 |        -0.0048 |          0.0038 |
| val     | + both         |         5 | 256 |     3.0692 |    2.2296 |    0.4471 |        -0.0238 |          0.0352 |
| val     | + both         |        20 | 241 |     4.205  |    3.3428 |    0.5021 |        -0.022  |          0.1445 |
| val     | + AIS only     |         1 | 260 |     1.283  |    0.9243 |    0.504  |         0.0041 |          0.0016 |
| val     | + AIS only     |         5 | 256 |     3.0216 |    2.1446 |    0.5451 |         0.0078 |          0.0023 |
| val     | + AIS only     |        20 | 241 |     3.8604 |    2.9844 |    0.722  |         0.1387 |          0.1289 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6252 |    2.4564 |    0.4533 |        -0.0004 |          0.0008 |
| test    | Base (neither) |         5 | 233 |     7.4733 |    5.8204 |    0.5751 |         0.0001 |          0.0021 |
| test    | Base (neither) |        20 | 218 |    15.102  |   11.7397 |    0.6789 |         0.0036 |          0.0267 |
| test    | + satellite    |         1 | 237 |     3.6251 |    2.4577 |    0.4533 |        -0.0004 |          0.0003 |
| test    | + satellite    |         5 | 233 |     7.4753 |    5.8263 |    0.4592 |        -0.0005 |          0.0009 |
| test    | + satellite    |        20 | 218 |    15.1357 |   11.8386 |    0.5917 |        -0.0009 |          0.0037 |
| test    | + chart        |         1 | 237 |     3.6246 |    2.4656 |    0.48   |        -0.0001 |          0.0028 |
| test    | + chart        |         5 | 233 |     7.5162 |    5.8475 |    0.5365 |        -0.0115 |          0.0211 |
| test    | + chart        |        20 | 218 |    15.0873 |   11.737  |    0.5917 |         0.0055 |          0.0987 |
| test    | + both         |         1 | 237 |     3.6254 |    2.4659 |    0.4622 |        -0.0005 |          0.0033 |
| test    | + both         |         5 | 233 |     7.52   |    5.8725 |    0.5064 |        -0.0125 |          0.0209 |
| test    | + both         |        20 | 218 |    15.0198 |   11.6929 |    0.6422 |         0.0144 |          0.0983 |
| test    | + AIS only     |         1 | 237 |     3.6266 |    2.4596 |    0.4533 |        -0.0012 |          0.0041 |
| test    | + AIS only     |         5 | 233 |     7.4958 |    5.8395 |    0.4764 |        -0.006  |          0.0042 |
| test    | + AIS only     |        20 | 218 |    15.4276 |   12.0244 |    0.4358 |        -0.0399 |          0.2828 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) |  0.4127 |    0.6802 |   1      | -0.3563 |       0.6392 |      1      |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  1.6341 |    0.1034 |   1      | -1.2173 |       0.8883 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            |  1.4671 |    0.1436 |   1      | -1.1479 |       0.8745 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           | -0.4499 |    0.6532 |   1      |  0.8868 |       0.1876 |      1      |
| val     |         1 | + both vs + satellite (chart given satellite)       |  1.4166 |    0.1578 |   1      | -1.0649 |       0.8565 |      1      |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.7055 |    0.4811 |   1      |  0.7585 |       0.2241 |      1      |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  |  0.7493 |    0.4544 |   1      | -0.6945 |       0.7563 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.7237 |    0.4699 |   1      |  0.8896 |       0.1868 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.2197 |    0.8263 |   1      |  0.1619 |       0.4357 |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  1.3131 |    0.1903 |   1      | -0.7669 |       0.7784 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           |  1.1227 |    0.2626 |   1      | -0.7897 |       0.7851 |      1      |
| val     |         5 | + both vs + satellite (chart given satellite)       |  1.6248 |    0.1054 |   1      | -1.1682 |       0.8786 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.0195 |    0.3089 |   1      |  1.272  |       0.1017 |      1      |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  |  0.4097 |    0.6824 |   1      | -0.0404 |       0.5161 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) |  1.1493 |    0.2516 |   1      | -0.966  |       0.833  |      1      |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     |  0.8617 |    0.3897 |   1      | -0.1149 |       0.5458 |      1      |
| val     |        20 | + both vs Base (neither) (both together)            |  0.7265 |    0.4682 |   1      |  0.0964 |       0.4616 |      1      |
| val     |        20 | + both vs + chart (satellite given chart)           |  0.1946 |    0.8459 |   1      |  0.2884 |       0.3865 |      1      |
| val     |        20 | + both vs + satellite (chart given satellite)       |  0.1535 |    0.8781 |   1      |  0.7023 |       0.2413 |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.3539 |    0.177  |   1      |  1.9076 |       0.0282 |      0.5926 |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  |  2.3728 |    0.0184 |   0.3873 | -1.9007 |       0.9713 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.0573 |    0.9543 |   1      |  0.0853 |       0.466  |      1      |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     | -0.0849 |    0.9324 |   1      |  0.2504 |       0.4011 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  0.0397 |    0.9684 |   1      |  0.1306 |       0.4481 |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           |  0.1411 |    0.8879 |   1      | -0.0184 |       0.5074 |      1      |
| test    |         1 | + both vs + satellite (chart given satellite)       |  0.0525 |    0.9581 |   1      |  0.1128 |       0.4551 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.5635 |    0.5736 |   1      | -0.5185 |       0.698  |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -0.5707 |    0.5687 |   1      |  0.6326 |       0.2635 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.0999 |    0.9205 |   1      | -0.017  |       0.5068 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  1.1756 |    0.2409 |   1      | -1.0962 |       0.8635 |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  1.0907 |    0.2765 |   1      | -0.8985 |       0.8155 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           |  0.1615 |    0.8718 |   1      |  0.0221 |       0.4912 |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  0.994  |    0.3213 |   1      | -0.8014 |       0.7886 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.0818 |    0.2805 |   1      | -1.034  |       0.8494 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -0.8028 |    0.4229 |   1      |  0.9207 |       0.1786 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.2242 |    0.8228 |   1      | -0.1391 |       0.5553 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.0944 |    0.9249 |   1      |  0.4059 |       0.3424 |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.4127 |    0.6803 |   1      |  0.7623 |       0.2229 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           | -1.0425 |    0.2983 |   1      |  1.3836 |       0.0832 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       | -0.7265 |    0.4683 |   1      |  1.1191 |       0.1315 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.3543 |    0.177  |   1      | -1.3739 |       0.9153 |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -0.974  |    0.3312 |   1      |  1.257  |       0.1044 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -0.6183 |    0.5369 |  0.972  |       0.1655 |
| val     |         1 | + satellite vs random walk    | -0.5489 |    0.5835 |  0.8518 |       0.1972 |
| val     |         1 | + chart vs random walk        |  0.8195 |    0.4133 | -0.2262 |       0.5895 |
| val     |         1 | + both vs random walk         |  0.5252 |    0.5999 |  0.0077 |       0.4969 |
| val     |         1 | + AIS only vs random walk     | -0.8464 |    0.3981 |  1.2155 |       0.1121 |
| val     |         5 | Base (neither) vs random walk |  0.3589 |    0.7199 | -0.1189 |       0.5473 |
| val     |         5 | + satellite vs random walk    | -0.9236 |    0.3566 |  1.0098 |       0.1563 |
| val     |         5 | + chart vs random walk        |  0.6036 |    0.5467 | -0.2465 |       0.5974 |
| val     |         5 | + both vs random walk         |  1.5494 |    0.1225 | -1.0408 |       0.851  |
| val     |         5 | + AIS only vs random walk     | -0.5895 |    0.5561 |  1.0625 |       0.144  |
| val     |        20 | Base (neither) vs random walk | -0.7686 |    0.4429 |  1.1108 |       0.1333 |
| val     |        20 | + satellite vs random walk    |  1.3837 |    0.1677 | -1.4609 |       0.928  |
| val     |        20 | + chart vs random walk        |  0.301  |    0.7637 |  0.4002 |       0.3445 |
| val     |        20 | + both vs random walk         |  0.3059 |    0.7599 |  0.5199 |       0.3016 |
| val     |        20 | + AIS only vs random walk     | -2.3966 |    0.0173 |  3.2294 |       0.0006 |
| test    |         1 | Base (neither) vs random walk |  0.1957 |    0.845  | -0.0855 |       0.5341 |
| test    |         1 | + satellite vs random walk    |  0.1537 |    0.878  | -0.0244 |       0.5097 |
| test    |         1 | + chart vs random walk        |  0.0208 |    0.9834 |  0.2086 |       0.4174 |
| test    |         1 | + both vs random walk         |  0.129  |    0.8975 |  0.118  |       0.4531 |
| test    |         1 | + AIS only vs random walk     |  0.3945 |    0.6936 | -0.2775 |       0.6093 |
| test    |         5 | Base (neither) vs random walk | -0.0188 |    0.9851 |  0.0777 |       0.469  |
| test    |         5 | + satellite vs random walk    |  0.2427 |    0.8084 | -0.2178 |       0.5862 |
| test    |         5 | + chart vs random walk        |  1.1691 |    0.2436 | -1.0843 |       0.8609 |
| test    |         5 | + both vs random walk         |  1.0652 |    0.2879 | -0.876  |       0.8095 |
| test    |         5 | + AIS only vs random walk     |  0.8918 |    0.3734 | -0.818  |       0.7933 |
| test    |        20 | Base (neither) vs random walk | -0.1554 |    0.8766 |  0.3112 |       0.3778 |
| test    |        20 | + satellite vs random walk    |  0.2563 |    0.798  | -0.2431 |       0.596  |
| test    |        20 | + chart vs random walk        | -0.3111 |    0.756  |  0.596  |       0.2756 |
| test    |        20 | + both vs random walk         | -0.6515 |    0.5154 |  1.0513 |       0.1466 |
| test    |        20 | + AIS only vs random walk     |  0.9467 |    0.3448 | -0.8237 |       0.7949 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |       PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|---------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.504  | nan      |     nan      | 248 |
| val     |         1 | direction (PT): + satellite    |     0.504  | nan      |     nan      | 248 |
| val     |         1 | direction (PT): + chart        |     0.4839 |  -0.9438 |       0.8274 | 248 |
| val     |         1 | direction (PT): + both         |     0.4758 |  -1.8362 |       0.9668 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.504  | nan      |     nan      | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.4808 |  -0.3852 |       0.6499 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5192 |   0      |       0.5    |  52 |
| val     |         5 | direction (PT): + chart        |     0.4615 |  -0.5502 |       0.7089 |  52 |
| val     |         5 | direction (PT): + both         |     0.4808 |  -0.2595 |       0.6024 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5    |  -0.5317 |       0.7025 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.4615 |  -0.6923 |       0.7556 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.3846 |  -0.3795 |       0.6478 |  13 |
| val     |        20 | direction (PT): + chart        |     0.3846 |  -0.5934 |       0.7235 |  13 |
| val     |        20 | direction (PT): + both         |     0.4615 |   0.8565 |       0.1959 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.6154 |   0.3795 |       0.3522 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.4533 | nan      |     nan      | 225 |
| test    |         1 | direction (PT): + satellite    |     0.4533 | nan      |     nan      | 225 |
| test    |         1 | direction (PT): + chart        |     0.48   |   0.6317 |       0.2638 | 225 |
| test    |         1 | direction (PT): + both         |     0.4622 |   0.1323 |       0.4474 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.4533 | nan      |     nan      | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5532 |   0.7201 |       0.2357 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.4681 | nan      |     nan      |  47 |
| test    |         5 | direction (PT): + chart        |     0.5745 |   1.008  |       0.1567 |  47 |
| test    |         5 | direction (PT): + both         |     0.4681 |  -0.5888 |       0.722  |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4468 |  -0.8138 |       0.7921 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.6364 | nan      |     nan      |  11 |
| test    |        20 | direction (PT): + satellite    |     0.5455 |  -0.8315 |       0.7972 |  11 |
| test    |        20 | direction (PT): + chart        |     0.5455 |  -0.1342 |       0.5534 |  11 |
| test    |        20 | direction (PT): + both         |     0.5455 |  -0.1342 |       0.5534 |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.4545 |  -1.2396 |       0.8924 |  11 |
