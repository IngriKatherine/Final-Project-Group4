# Satellite x chart comparison (long memory: lstm)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 64,387, + AIS only 64,515.
Split: train to 2021, validate 2022 to 2025, test 2026.
Plan and tests fixed in main_model/input_ablation.py before running. Choose on validation; 2026 was already seen in earlier project work.

## Satellite coverage

| split   |   origins |   with_satellite |   share | first_satellite_day   |
|:--------|----------:|-----------------:|--------:|:----------------------|
| train   |      3923 |                0 |   0     |                       |
| val     |      1042 |              773 |   0.742 | 2023-01-13            |
| test    |       237 |              237 |   1     | 2026-01-01            |

## Accuracy

| split   | model          |   horizon |    n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |   seed_rmse_std |
|:--------|:---------------|----------:|-----:|-----------:|----------:|----------:|---------------:|----------------:|
| val     | Base (neither) |         1 | 1042 |     1.9279 |    1.3512 |    0.4829 |        -0.0021 |          0.0017 |
| val     | Base (neither) |         5 | 1038 |     4.2611 |    3.0401 |    0.4552 |        -0.0176 |          0.0102 |
| val     | Base (neither) |        20 | 1023 |     6.9249 |    5.2781 |    0.4413 |        -0.0674 |          0.1613 |
| val     | + AIS only     |         1 | 1042 |     1.9253 |    1.3499 |    0.5101 |         0.0006 |          0.0064 |
| val     | + AIS only     |         5 | 1038 |     4.2401 |    3.0199 |    0.5149 |        -0.0076 |          0.0357 |
| val     | + AIS only     |        20 | 1023 |     7.0931 |    5.4615 |    0.4423 |        -0.1199 |          0.0866 |
| val     | Random walk    |         1 | 1042 |     1.9259 |    1.3481 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 1038 |     4.2242 |    3.0161 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 1023 |     6.7026 |    5.0922 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 |  237 |     3.622  |    2.4463 |    0.5689 |         0.0013 |          0.0026 |
| test    | Base (neither) |         5 |  233 |     7.4528 |    5.8034 |    0.6438 |         0.0055 |          0.0098 |
| test    | Base (neither) |        20 |  218 |    15.0378 |   11.7703 |    0.6376 |         0.012  |          0.1534 |
| test    | + AIS only     |         1 |  237 |     3.6263 |    2.4485 |    0.5467 |        -0.001  |          0.024  |
| test    | + AIS only     |         5 |  233 |     7.4884 |    5.8691 |    0.5236 |        -0.004  |          0.2236 |
| test    | + AIS only     |        20 |  218 |    15.0934 |   11.8056 |    0.6193 |         0.0047 |          0.5714 |
| test    | Random walk    |         1 |  237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 |  233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 |  218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 1 pairs x 3 horizons, per split)

| split   |   horizon | test                                              |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:--------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart) | -0.9316 |    0.3517 |        1 |  1.4527 |       0.0732 |      0.1463 |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart) | -0.7291 |    0.4661 |        1 |  1.6652 |       0.0479 |      0.1438 |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart) |  0.8159 |    0.4147 |        1 |  0.217  |       0.4141 |      0.4141 |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart) |  0.6211 |    0.5352 |        1 | -0.3777 |       0.6472 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart) |  0.6344 |    0.5264 |        1 | -0.3863 |       0.6504 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart) |  0.328  |    0.7432 |        1 | -0.0854 |       0.534  |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  1.803  |    0.0717 | -1.5424 |       0.9385 |
| val     |         1 | + AIS only vs random walk     | -0.1896 |    0.8496 |  0.7991 |       0.2121 |
| val     |         5 | Base (neither) vs random walk |  2.5918 |    0.0097 | -2.1575 |       0.9845 |
| val     |         5 | + AIS only vs random walk     |  0.4562 |    0.6484 |  0.6174 |       0.2685 |
| val     |        20 | Base (neither) vs random walk |  1.9495 |    0.0515 | -1.4309 |       0.9238 |
| val     |        20 | + AIS only vs random walk     |  1.3797 |    0.168  | -0.1905 |       0.5755 |
| test    |         1 | Base (neither) vs random walk | -0.778  |    0.4373 |  0.8595 |       0.195  |
| test    |         1 | + AIS only vs random walk     |  0.2153 |    0.8297 |  0.0381 |       0.4848 |
| test    |         5 | Base (neither) vs random walk | -0.4188 |    0.6758 |  0.6243 |       0.2662 |
| test    |         5 | + AIS only vs random walk     |  0.2004 |    0.8413 |  0.0655 |       0.4739 |
| test    |        20 | Base (neither) vs random walk | -0.4655 |    0.6421 |  0.9415 |       0.1732 |
| test    |        20 | + AIS only vs random walk     | -0.1705 |    0.8648 |  0.4297 |       0.3337 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.4829 | -1.4987 |       0.933  | 994 |
| val     |         1 | direction (PT): + AIS only     |     0.5101 |  0.1482 |       0.4411 | 994 |
| val     |         5 | direction (PT): Base (neither) |     0.4519 | -1.1429 |       0.8734 | 208 |
| val     |         5 | direction (PT): + AIS only     |     0.5096 |  0.936  |       0.1746 | 208 |
| val     |        20 | direction (PT): Base (neither) |     0.5294 |  1.1363 |       0.1279 |  51 |
| val     |        20 | direction (PT): + AIS only     |     0.4314 |  0.0568 |       0.4773 |  51 |
| test    |         1 | direction (PT): Base (neither) |     0.5689 |  1.5566 |       0.0598 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5467 |  0.1335 |       0.4469 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.6383 |  1.9897 |       0.0233 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.5319 |  0.0934 |       0.4628 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.7273 |  1.4552 |       0.0728 |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.5455 | -0.8315 |       0.7972 |  11 |
