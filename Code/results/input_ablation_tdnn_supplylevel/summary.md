# Satellite x chart comparison (long memory: tdnn, supply inputs: level)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 32,899, + satellite 33,667, + AIS only 33,027.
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
| val     | Base (neither) |         1 | 260 |     1.2866 |    0.9245 |    0.496  |        -0.0015 |          0.0035 |
| val     | Base (neither) |         5 | 256 |     2.999  |    2.1399 |    0.5608 |         0.0226 |          0.0173 |
| val     | Base (neither) |        20 | 241 |     3.8635 |    2.9892 |    0.6763 |         0.1373 |          0.0587 |
| val     | + satellite    |         1 | 260 |     1.2812 |    0.9225 |    0.5121 |         0.0069 |          0.0058 |
| val     | + satellite    |         5 | 256 |     2.988  |    2.1309 |    0.5961 |         0.0298 |          0.0156 |
| val     | + satellite    |        20 | 241 |     3.6719 |    2.8062 |    0.7386 |         0.2207 |          0.2105 |
| val     | + AIS only     |         1 | 260 |     1.2858 |    0.9272 |    0.4879 |        -0.0002 |          0.0027 |
| val     | + AIS only     |         5 | 256 |     3.0163 |    2.1505 |    0.5686 |         0.0112 |          0.0172 |
| val     | + AIS only     |        20 | 241 |     3.8822 |    2.9861 |    0.722  |         0.1289 |          0.1586 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6243 |    2.4462 |    0.5289 |         0      |          0.0012 |
| test    | Base (neither) |         5 | 233 |     7.4645 |    5.8256 |    0.4635 |         0.0024 |          0.0104 |
| test    | Base (neither) |        20 | 218 |    15.1793 |   12.0155 |    0.3716 |        -0.0066 |          0.0665 |
| test    | + satellite    |         1 | 237 |     3.6219 |    2.4662 |    0.4622 |         0.0014 |          0.0025 |
| test    | + satellite    |         5 | 233 |     7.5036 |    5.8257 |    0.4936 |        -0.0081 |          0.2916 |
| test    | + satellite    |        20 | 218 |    15.3255 |   12.5876 |    0.3532 |        -0.0261 |          0.7038 |
| test    | + AIS only     |         1 | 237 |     3.6271 |    2.4891 |    0.4533 |        -0.0015 |          0.0255 |
| test    | + AIS only     |         5 | 233 |     7.6087 |    5.9661 |    0.4549 |        -0.0365 |          0.3491 |
| test    | + AIS only     |        20 | 218 |    17.587  |   14.653  |    0.3807 |        -0.3513 |          1.8138 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 3 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.8787 |    0.3804 |   1      |  1.2802 |       0.1002 |      0.6012 |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.2294 |    0.8187 |   1      |  0.713  |       0.2379 |      0.9517 |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  | -0.9586 |    0.3387 |   1      |  1.2953 |       0.0976 |      0.6012 |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.3109 |    0.7562 |   1      |  0.6011 |       0.2739 |      0.9517 |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.5825 |    0.5608 |   1      | -0.3141 |       0.6233 |      0.9517 |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  | -0.915  |    0.361  |   1      |  1.3665 |       0.0859 |      0.6012 |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -1.3826 |    0.1681 |   1      |  1.851  |       0.0321 |      0.2567 |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.1709 |    0.8644 |   1      |  0.5684 |       0.2849 |      0.9517 |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  | -1.2852 |    0.2    |   1      |  2.0731 |       0.0191 |      0.1717 |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.177  |    0.8597 |   1      |  0.5348 |       0.2964 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.1231 |    0.9021 |   1      |  0.7435 |       0.2286 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -0.3374 |    0.7361 |   1      |  0.8574 |       0.1956 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.2504 |    0.8025 |   1      |  0.3938 |       0.3468 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.7659 |    0.4445 |   1      |  0.4158 |       0.3388 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -1.1563 |    0.2487 |   1      |  1.914  |       0.0278 |      0.2225 |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.1776 |    0.8592 |   1      |  0.6299 |       0.2644 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.2019 |    0.2307 |   1      |  0.2302 |       0.409  |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -1.6879 |    0.0929 |   0.8359 |  2.4022 |       0.0081 |      0.0733 |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  0.269  |    0.7881 | -0.014  |       0.5056 |
| val     |         1 | + satellite vs random walk    | -1.3135 |    0.1902 |  1.5868 |       0.0563 |
| val     |         1 | + AIS only vs random walk     |  0.0479 |    0.9619 |  0.3074 |       0.3793 |
| val     |         5 | Base (neither) vs random walk | -1.0049 |    0.3159 |  1.3148 |       0.0943 |
| val     |         5 | + satellite vs random walk    | -1.1677 |    0.244  |  1.6624 |       0.0482 |
| val     |         5 | + AIS only vs random walk     | -0.9731 |    0.3314 |  1.6231 |       0.0523 |
| val     |        20 | Base (neither) vs random walk | -1.7406 |    0.083  |  2.4877 |       0.0064 |
| val     |        20 | + satellite vs random walk    | -2.6272 |    0.0092 |  3.0773 |       0.001  |
| val     |        20 | + AIS only vs random walk     | -2.0245 |    0.044  |  2.5214 |       0.0058 |
| test    |         1 | Base (neither) vs random walk | -0.015  |    0.9881 |  0.0961 |       0.4617 |
| test    |         1 | + satellite vs random walk    | -0.2552 |    0.7988 |  0.5807 |       0.2807 |
| test    |         1 | + AIS only vs random walk     |  0.1295 |    0.897  |  0.6915 |       0.2446 |
| test    |         5 | Base (neither) vs random walk | -0.2831 |    0.7773 |  0.4502 |       0.3263 |
| test    |         5 | + satellite vs random walk    |  0.1771 |    0.8596 |  0.559  |       0.2881 |
| test    |         5 | + AIS only vs random walk     |  0.6514 |    0.5154 |  0.6188 |       0.268  |
| test    |        20 | Base (neither) vs random walk |  0.2405 |    0.8102 | -0.0591 |       0.5236 |
| test    |        20 | + satellite vs random walk    |  0.201  |    0.8409 |  0.5448 |       0.2929 |
| test    |        20 | + AIS only vs random walk     |  1.1512 |    0.2509 |  0.3193 |       0.3748 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |       PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|---------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.496  | nan      |     nan      | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5121 |   0.4137 |       0.3395 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.4879 |  -0.4252 |       0.6647 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5    |  -0.198  |       0.5785 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5577 |   1.1327 |       0.1287 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.4808 |  -0.4617 |       0.6779 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.4615 |  -0.6923 |       0.7556 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.6923 |   1.3703 |       0.0853 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.5385 |   0.0938 |       0.4626 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5289 |  -1.4329 |       0.9241 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.4622 |   0.1323 |       0.4474 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.4533 |  -0.3039 |       0.6194 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.4894 |   0.3262 |       0.3721 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.4681 |  -0.0934 |       0.5372 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4681 | nan      |     nan      |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.3636 |  -0.4648 |       0.679  |  11 |
| test    |        20 | direction (PT): + satellite    |     0.3636 | nan      |     nan      |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.3636 | nan      |     nan      |  11 |
