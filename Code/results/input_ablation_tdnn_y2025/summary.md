# Satellite x chart comparison (long memory: tdnn)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 32,899, + satellite 33,667.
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
| val     | Base (neither) |         1 | 261 |     1.3523 |    1.0386 |    0.504  |        -0.0006 |          0.0007 |
| val     | Base (neither) |         5 | 257 |     2.8641 |    2.3099 |    0.5019 |         0.0089 |          0.0124 |
| val     | Base (neither) |        20 | 242 |     4.5758 |    3.7755 |    0.5413 |         0.0238 |          0.0205 |
| val     | + satellite    |         1 | 261 |     1.3539 |    1.0443 |    0.4839 |        -0.003  |          0.0014 |
| val     | + satellite    |         5 | 257 |     2.8758 |    2.3114 |    0.5292 |         0.0008 |          0.015  |
| val     | + satellite    |        20 | 242 |     4.7249 |    3.9298 |    0.3182 |        -0.0409 |          0.0407 |
| val     | Random walk    |         1 | 261 |     1.3519 |    1.0383 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 257 |     2.8769 |    2.3161 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 242 |     4.6311 |    3.8359 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 261 |     1.2836 |    0.9196 |    0.5282 |        -0.0007 |          0.0039 |
| test    | Base (neither) |         5 | 261 |     3.0026 |    2.1371 |    0.5423 |         0.0031 |          0.028  |
| test    | Base (neither) |        20 | 261 |     4.0629 |    3.1902 |    0.5785 |         0.0119 |          0.2994 |
| test    | + satellite    |         1 | 261 |     1.2808 |    0.9235 |    0.504  |         0.0037 |          0.0005 |
| test    | + satellite    |         5 | 261 |     3.0092 |    2.1441 |    0.4808 |        -0.0013 |          0.0299 |
| test    | + satellite    |        20 | 261 |     4.0891 |    3.2351 |    0.4598 |        -0.0009 |          0.0422 |
| test    | Random walk    |         1 | 261 |     1.2832 |    0.9191 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 261 |     3.0073 |    2.1417 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 261 |     4.0872 |    3.2226 |  nan      |         0      |        nan      |

## Primary tests (Holm over 1 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) |  0.3378 |    0.7358 |   1      |  0.2037 |       0.4193 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.8039 |    0.4222 |   1      | -0.5779 |       0.7183 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.8835 |    0.3778 |   1      | -0.6421 |       0.7396 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.4317 |    0.6663 |   1      |  0.9491 |       0.1713 |      0.5139 |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  1.2137 |    0.226  |   0.6779 | -1.1058 |       0.8656 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.6659 |    0.5061 |   1      | -0.5283 |       0.7013 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  0.3333 |    0.7392 | -0.1944 |       0.5771 |
| val     |         1 | + satellite vs random walk    |  0.4101 |    0.6821 |  0.1273 |       0.4493 |
| val     |         5 | Base (neither) vs random walk | -1.4655 |    0.144  |  1.6039 |       0.0544 |
| val     |         5 | + satellite vs random walk    | -0.1584 |    0.8743 |  0.2935 |       0.3846 |
| val     |        20 | Base (neither) vs random walk | -0.4657 |    0.6418 |  0.7353 |       0.2311 |
| val     |        20 | + satellite vs random walk    |  1.4986 |    0.1353 | -1.4755 |       0.93   |
| test    |         1 | Base (neither) vs random walk |  0.3051 |    0.7606 | -0.2272 |       0.5899 |
| test    |         1 | + satellite vs random walk    | -0.4433 |    0.6579 |  0.9262 |       0.1772 |
| test    |         5 | Base (neither) vs random walk | -0.7769 |    0.4379 |  0.8673 |       0.1929 |
| test    |         5 | + satellite vs random walk    |  0.3586 |    0.7202 | -0.2987 |       0.6174 |
| test    |        20 | Base (neither) vs random walk | -0.6069 |    0.5444 |  0.8493 |       0.1979 |
| test    |        20 | + satellite vs random walk    |  0.0436 |    0.9652 |  0.0873 |       0.4652 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |       PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|---------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.504  |   0.1817 |       0.4279 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.4839 | nan      |     nan      | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5385 |   0.5211 |       0.3011 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5    |   0.9811 |       0.1633 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.4615 | nan      |     nan      |  13 |
| val     |        20 | direction (PT): + satellite    |     0.3846 |  -0.8935 |       0.8142 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5282 |   1.6801 |       0.0465 | 248 |
| test    |         1 | direction (PT): + satellite    |     0.504  | nan      |     nan      | 248 |
| test    |         5 | direction (PT): Base (neither) |     0.5472 |   0.6215 |       0.2671 |  53 |
| test    |         5 | direction (PT): + satellite    |     0.4906 |   0.9631 |       0.1678 |  53 |
| test    |        20 | direction (PT): Base (neither) |     0.5    |  -0.1671 |       0.5664 |  14 |
| test    |        20 | direction (PT): + satellite    |     0.2857 |  -1.5951 |       0.9447 |  14 |
