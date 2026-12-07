# Satellite x chart comparison (long memory: lstm)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 64,387, + satellite 65,155.
Split: train to 2023, validate 2024, test 2025.
Plan and tests fixed in main_model/input_ablation.py before running. Choose on validation; 2026 was already seen in earlier project work.

## Satellite coverage

| split   |   origins |   with_satellite |   share | first_satellite_day   |
|:--------|----------:|-----------------:|--------:|:----------------------|
| train   |      4443 |              250 |   0.056 | 2023-01-13            |
| val     |       261 |              261 |   1     | 2024-01-01            |
| test    |       261 |              261 |   1     | 2025-01-01            |

## Accuracy

| split   | model          |   horizon |   n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |   seed_rmse_std |
|:--------|:---------------|----------:|----:|-----------:|----------:|----------:|---------------:|----------------:|
| val     | Base (neither) |         1 | 261 |     1.3526 |    1.0394 |    0.4798 |        -0.0009 |          0.0016 |
| val     | Base (neither) |         5 | 257 |     2.9094 |    2.3377 |    0.4669 |        -0.0227 |          0.0036 |
| val     | Base (neither) |        20 | 242 |     4.7786 |    3.9084 |    0.405  |        -0.0647 |          0.0319 |
| val     | + satellite    |         1 | 261 |     1.3517 |    1.0388 |    0.5202 |         0.0004 |          0.0016 |
| val     | + satellite    |         5 | 257 |     2.9017 |    2.3289 |    0.4903 |        -0.0173 |          0.0163 |
| val     | + satellite    |        20 | 242 |     4.8845 |    3.9905 |    0.4752 |        -0.1124 |          0.0949 |
| val     | Random walk    |         1 | 261 |     1.3519 |    1.0383 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 257 |     2.8769 |    2.3161 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 242 |     4.6311 |    3.8359 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 261 |     1.2822 |    0.9192 |    0.4879 |         0.0015 |          0.0009 |
| test    | Base (neither) |         5 | 261 |     3.0199 |    2.1587 |    0.4423 |        -0.0084 |          0.0111 |
| test    | Base (neither) |        20 | 261 |     4.2746 |    3.4232 |    0.3372 |        -0.0938 |          0.0311 |
| test    | + satellite    |         1 | 261 |     1.2818 |    0.9203 |    0.4798 |         0.0021 |          0.0047 |
| test    | + satellite    |         5 | 261 |     3.0209 |    2.159  |    0.4115 |        -0.0091 |          0.0308 |
| test    | + satellite    |        20 | 261 |     4.3172 |    3.481  |    0.3027 |        -0.1157 |          0.0624 |
| test    | Random walk    |         1 | 261 |     1.2832 |    0.9191 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 261 |     3.0073 |    2.1417 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 261 |     4.0872 |    3.2226 |  nan      |         0      |        nan      |

## Primary tests (Holm over 1 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.7649 |    0.445  |        1 |  0.9457 |       0.1721 |      0.4685 |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.8765 |    0.3816 |        1 |  1.0104 |       0.1562 |      0.4685 |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.9624 |    0.3368 |        1 | -0.7942 |       0.7865 |      0.7865 |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.2261 |    0.8213 |        1 |  0.3137 |       0.3769 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.1948 |    0.8457 |        1 | -0.1188 |       0.5473 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.8714 |    0.3843 |        1 | -0.7039 |       0.7593 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  0.6959 |    0.4871 | -0.6056 |       0.7276 |
| val     |         1 | + satellite vs random walk    | -0.1616 |    0.8718 |  0.3525 |       0.3622 |
| val     |         5 | Base (neither) vs random walk |  2.6244 |    0.0092 | -2.5501 |       0.9946 |
| val     |         5 | + satellite vs random walk    |  1.5769 |    0.1161 | -1.3978 |       0.9189 |
| val     |        20 | Base (neither) vs random walk |  1.117  |    0.2651 | -0.8444 |       0.8008 |
| val     |        20 | + satellite vs random walk    |  1.2896 |    0.1984 | -1.0204 |       0.8462 |
| test    |         1 | Base (neither) vs random walk | -0.8295 |    0.4076 |  0.9126 |       0.1807 |
| test    |         1 | + satellite vs random walk    | -0.6559 |    0.5125 |  0.785  |       0.2162 |
| test    |         5 | Base (neither) vs random walk |  1.2325 |    0.2189 | -1.1069 |       0.8658 |
| test    |         5 | + satellite vs random walk    |  1.1297 |    0.2596 | -1.0084 |       0.8434 |
| test    |        20 | Base (neither) vs random walk |  1.7298 |    0.0849 | -1.4746 |       0.9298 |
| test    |        20 | + satellite vs random walk    |  1.6146 |    0.1076 | -1.3102 |       0.9049 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.4798 | -0.4392 |       0.6698 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5202 |  0.9805 |       0.1634 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.3654 | -2.2701 |       0.9884 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.4615 | -0.6704 |       0.7487 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.3846 | -1.0616 |       0.8558 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.4615 | -1.003  |       0.8421 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.4879 | -1.4173 |       0.9218 | 248 |
| test    |         1 | direction (PT): + satellite    |     0.4798 | -1.0058 |       0.8427 | 248 |
| test    |         5 | direction (PT): Base (neither) |     0.4528 | -0.5557 |       0.7108 |  53 |
| test    |         5 | direction (PT): + satellite    |     0.4151 | -1.9053 |       0.9716 |  53 |
| test    |        20 | direction (PT): Base (neither) |     0.4286 | -0.2288 |       0.5905 |  14 |
| test    |        20 | direction (PT): + satellite    |     0.3571 | -1.2435 |       0.8932 |  14 |
