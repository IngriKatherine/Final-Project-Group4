# Satellite x chart comparison (long memory: lstm, supply inputs: level)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 64,387, + satellite 65,155, + AIS only 64,515.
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
| val     | Base (neither) |         1 | 260 |     1.2846 |    0.9221 |    0.5202 |         0.0015 |          0.0022 |
| val     | Base (neither) |         5 | 256 |     3.0463 |    2.188  |    0.4902 |        -0.0085 |          0.0182 |
| val     | Base (neither) |        20 | 241 |     4.323  |    3.4583 |    0.3402 |        -0.0801 |          0.1532 |
| val     | + satellite    |         1 | 260 |     1.2815 |    0.9216 |    0.5282 |         0.0064 |          0.0021 |
| val     | + satellite    |         5 | 256 |     3.0303 |    2.1649 |    0.5529 |         0.002  |          0.0262 |
| val     | + satellite    |        20 | 241 |     4.1513 |    3.2798 |    0.5934 |         0.0039 |          0.1704 |
| val     | + AIS only     |         1 | 260 |     1.2797 |    0.9212 |    0.5363 |         0.0091 |          0.0071 |
| val     | + AIS only     |         5 | 256 |     3.0051 |    2.1573 |    0.549  |         0.0186 |          0.0933 |
| val     | + AIS only     |        20 | 241 |     4.2094 |    3.345  |    0.4813 |        -0.0242 |          0.1407 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6243 |    2.4485 |    0.5378 |         0.0001 |          0.0016 |
| test    | Base (neither) |         5 | 233 |     7.4638 |    5.8116 |    0.6137 |         0.0026 |          0.0063 |
| test    | Base (neither) |        20 | 218 |    15.1016 |   11.7806 |    0.6055 |         0.0036 |          0.0179 |
| test    | + satellite    |         1 | 237 |     3.623  |    2.4485 |    0.5067 |         0.0008 |          0.0022 |
| test    | + satellite    |         5 | 233 |     7.461  |    5.8105 |    0.5107 |         0.0034 |          0.0148 |
| test    | + satellite    |        20 | 218 |    14.9399 |   11.7659 |    0.5092 |         0.0248 |          0.0877 |
| test    | + AIS only     |         1 | 237 |     3.6365 |    2.4681 |    0.5022 |        -0.0067 |          0.0455 |
| test    | + AIS only     |         5 | 233 |     7.6535 |    6.0145 |    0.4549 |        -0.0487 |          0.7238 |
| test    | + AIS only     |        20 | 218 |    15.8504 |   12.1749 |    0.5229 |        -0.0976 |          2.8094 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 3 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.9496 |    0.3432 |   1      |  1.182  |       0.1186 |      0.5656 |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.0622 |    0.2891 |   1      |  1.3149 |       0.0943 |      0.5656 |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  |  0.9648 |    0.3355 |   1      | -0.8296 |       0.7966 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.994  |    0.3212 |   1      |  1.123  |       0.1307 |      0.5656 |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.3082 |    0.192  |   1      |  1.4195 |       0.0779 |      0.5451 |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  |  1.0465 |    0.2963 |   1      | -1.012  |       0.8442 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -2.1856 |    0.0298 |   0.2683 |  2.6514 |       0.004  |      0.0361 |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.085  |    0.279  |   1      |  1.5676 |       0.0585 |      0.4679 |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  | -0.9375 |    0.3494 |   1      |  1.314  |       0.0944 |      0.5656 |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.5876 |    0.5574 |   1      |  0.67   |       0.2514 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.7974 |    0.426  |   1      | -0.3792 |       0.6477 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -0.9095 |    0.364  |   1      |  1.3362 |       0.0907 |      0.6352 |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.1806 |    0.8569 |   1      |  0.2798 |       0.3898 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.4384 |    0.1517 |   1      | -0.7516 |       0.7738 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -1.5087 |    0.1327 |   1      |  2.1635 |       0.0153 |      0.1373 |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.5224 |    0.6019 |   1      |  0.7688 |       0.221  |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.1036 |    0.271  |   1      | -0.8416 |       0.8    |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -1.0015 |    0.3177 |   1      |  1.4918 |       0.0679 |      0.543  |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -0.384  |    0.7013 |  0.5241 |       0.3001 |
| val     |         1 | + satellite vs random walk    | -1.2927 |    0.1973 |  1.4988 |       0.067  |
| val     |         1 | + AIS only vs random walk     | -1.3731 |    0.1709 |  1.5871 |       0.0563 |
| val     |         5 | Base (neither) vs random walk |  0.7054 |    0.4812 | -0.4642 |       0.6788 |
| val     |         5 | + satellite vs random walk    | -0.3427 |    0.7321 |  0.5053 |       0.3067 |
| val     |         5 | + AIS only vs random walk     | -0.9084 |    0.3645 |  1.0324 |       0.1509 |
| val     |        20 | Base (neither) vs random walk |  2.0359 |    0.0429 | -1.3849 |       0.917  |
| val     |        20 | + satellite vs random walk    | -0.1379 |    0.8904 |  0.6299 |       0.2644 |
| val     |        20 | + AIS only vs random walk     |  0.5476 |    0.5845 | -0.2366 |       0.5935 |
| test    |         1 | Base (neither) vs random walk | -0.1304 |    0.8963 |  0.1669 |       0.4337 |
| test    |         1 | + satellite vs random walk    | -0.5517 |    0.5817 |  0.6425 |       0.2603 |
| test    |         1 | + AIS only vs random walk     |  0.7593 |    0.4484 | -0.3164 |       0.6242 |
| test    |         5 | Base (neither) vs random walk | -0.8902 |    0.3743 |  0.9768 |       0.1643 |
| test    |         5 | + satellite vs random walk    | -0.5524 |    0.5812 |  0.6877 |       0.2458 |
| test    |         5 | + AIS only vs random walk     |  1.313  |    0.1905 | -0.6122 |       0.7298 |
| test    |        20 | Base (neither) vs random walk | -0.2196 |    0.8264 |  0.4364 |       0.3313 |
| test    |        20 | + satellite vs random walk    | -0.8517 |    0.3953 |  1.0674 |       0.1429 |
| test    |        20 | + AIS only vs random walk     |  0.9658 |    0.3352 | -0.6188 |       0.732  |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.5202 |  1.161  |       0.1228 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5282 |  1.3825 |       0.0834 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.5363 |  1.7634 |       0.0389 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5    |  0.0549 |       0.4781 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5    | -0.0549 |       0.5219 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5    | -0.0108 |       0.5043 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.3846 | -0.3795 |       0.6478 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.6154 |  0.824  |       0.205  |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.5385 |  0.3662 |       0.3571 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5378 | -0.1926 |       0.5764 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.5067 | -0.2565 |       0.6012 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5022 | -0.8609 |       0.8054 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5745 |  0.9524 |       0.1704 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.5319 |  0.3184 |       0.3751 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4255 | -1.6617 |       0.9517 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.6364 |  0.4648 |       0.321  |  11 |
| test    |        20 | direction (PT): + satellite    |     0.6364 |  1.0802 |       0.14   |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.4545 | -1.2396 |       0.8924 |  11 |
