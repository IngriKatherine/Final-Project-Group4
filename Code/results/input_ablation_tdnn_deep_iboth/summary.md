# Satellite x chart comparison (long memory: tdnn, deeper, interactions: both, supply inputs: growth)

Seeds [0, 1]; forecasts averaged over seeds. Parameters: Base (neither) 63,203, + satellite 64,483, + chart 244,035, + both 245,315, + AIS only 63,459.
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
| val     | Base (neither) |         1 | 260 |     1.2837 |    0.922  |    0.5121 |         0.0029 |          0.0007 |
| val     | Base (neither) |         5 | 256 |     3.019  |    2.1443 |    0.5725 |         0.0095 |          0.0126 |
| val     | Base (neither) |        20 | 241 |     4.0424 |    3.1476 |    0.7054 |         0.0555 |          0.0285 |
| val     | + satellite    |         1 | 260 |     1.288  |    0.9242 |    0.5    |        -0.0037 |          0.0023 |
| val     | + satellite    |         5 | 256 |     3.0136 |    2.1448 |    0.5882 |         0.013  |          0.0124 |
| val     | + satellite    |        20 | 241 |     3.9658 |    3.0942 |    0.6515 |         0.091  |          0.1007 |
| val     | + chart        |         1 | 260 |     1.2908 |    0.9253 |    0.504  |        -0.0081 |          0.0066 |
| val     | + chart        |         5 | 256 |     3.0451 |    2.2199 |    0.4863 |        -0.0077 |          0.0159 |
| val     | + chart        |        20 | 241 |     4.1099 |    3.2652 |    0.5768 |         0.0237 |          0.0437 |
| val     | + both         |         1 | 260 |     1.29   |    0.9282 |    0.5    |        -0.0069 |          0.0069 |
| val     | + both         |         5 | 256 |     3.0474 |    2.1906 |    0.4471 |        -0.0092 |          0.0142 |
| val     | + both         |        20 | 241 |     4.2668 |    3.3692 |    0.4896 |        -0.0522 |          0.0654 |
| val     | + AIS only     |         1 | 260 |     1.2886 |    0.9251 |    0.4919 |        -0.0046 |          0.0006 |
| val     | + AIS only     |         5 | 256 |     3.0332 |    2.1515 |    0.5765 |         0.0002 |          0.0061 |
| val     | + AIS only     |        20 | 241 |     4.0768 |    3.14   |    0.6017 |         0.0394 |          0.0119 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6251 |    2.4513 |    0.4756 |        -0.0004 |          0.0009 |
| test    | Base (neither) |         5 | 233 |     7.4767 |    5.827  |    0.4807 |        -0.0009 |          0.0032 |
| test    | Base (neither) |        20 | 218 |    15.1419 |   11.9597 |    0.3532 |        -0.0017 |          0.0282 |
| test    | + satellite    |         1 | 237 |     3.6244 |    2.4549 |    0.4933 |        -0      |          0.0009 |
| test    | + satellite    |         5 | 233 |     7.4791 |    5.8214 |    0.4721 |        -0.0015 |          0.0092 |
| test    | + satellite    |        20 | 218 |    15.2248 |   12.0438 |    0.3716 |        -0.0127 |          0.0322 |
| test    | + chart        |         1 | 237 |     3.6314 |    2.4682 |    0.4711 |        -0.0038 |          0.0003 |
| test    | + chart        |         5 | 233 |     7.5951 |    5.9231 |    0.5107 |        -0.0328 |          0.1088 |
| test    | + chart        |        20 | 218 |    15.2228 |   12.0261 |    0.5596 |        -0.0124 |          0.1864 |
| test    | + both         |         1 | 237 |     3.6289 |    2.4668 |    0.4622 |        -0.0025 |          0.0031 |
| test    | + both         |         5 | 233 |     7.5134 |    5.8557 |    0.5236 |        -0.0107 |          0.0624 |
| test    | + both         |        20 | 218 |    15.0403 |   11.7151 |    0.633  |         0.0117 |          0.01   |
| test    | + AIS only     |         1 | 237 |     3.6251 |    2.4531 |    0.5156 |        -0.0004 |          0.0007 |
| test    | + AIS only     |         5 | 233 |     7.4844 |    5.8289 |    0.4635 |        -0.0029 |          0.0105 |
| test    | + AIS only     |        20 | 218 |    15.2916 |   12.1252 |    0.3899 |        -0.0216 |          0.192  |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) |  0.9612 |    0.3374 |        1 | -0.5702 |       0.7157 |      1      |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.9624 |    0.3367 |        1 | -0.2899 |       0.6141 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            |  1.4112 |    0.1594 |        1 | -0.9175 |       0.8206 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           | -0.0846 |    0.9327 |        1 |  0.9252 |       0.1774 |      1      |
| val     |         1 | + both vs + satellite (chart given satellite)       |  0.2666 |    0.79   |        1 |  0.5043 |       0.307  |      1      |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.0204 |    0.3085 |        1 | -0.7713 |       0.7797 |      1      |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  | -0.2537 |    0.7999 |        1 |  0.4411 |       0.3296 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.3361 |    0.7371 |        1 |  0.8904 |       0.1866 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.6687 |    0.5043 |        1 |  0.4899 |       0.3121 |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  1.3108 |    0.1911 |        1 | -0.9014 |       0.8163 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           |  0.063  |    0.9498 |        1 |  0.6883 |       0.2456 |      1      |
| val     |         5 | + both vs + satellite (chart given satellite)       |  1.3743 |    0.1706 |        1 | -0.9303 |       0.8239 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.7791 |    0.4366 |        1 | -0.5934 |       0.7235 |      1      |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  | -1.0023 |    0.3171 |        1 |  1.1701 |       0.121  |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -1.8529 |    0.0651 |        1 |  2.3464 |       0.0095 |      0.199  |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     |  0.3576 |    0.721  |        1 |  1.7045 |       0.0441 |      0.8829 |
| val     |        20 | + both vs Base (neither) (both together)            |  1.4851 |    0.1388 |        1 | -0.9714 |       0.8343 |      1      |
| val     |        20 | + both vs + chart (satellite given chart)           |  0.8662 |    0.3872 |        1 |  0.2929 |       0.3848 |      1      |
| val     |        20 | + both vs + satellite (chart given satellite)       |  1.7146 |    0.0877 |        1 | -1.1642 |       0.8778 |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.2639 |    0.7921 |        1 |  0.085  |       0.4661 |      1      |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  | -1.0039 |    0.3164 |        1 |  1.2489 |       0.1059 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.1377 |    0.8906 |        1 |  0.3242 |       0.3729 |      1      |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.752  |    0.4528 |        1 | -0.4041 |       0.6569 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  0.5204 |    0.6033 |        1 | -0.3554 |       0.6388 |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           | -0.2431 |    0.8082 |        1 |  0.6083 |       0.2715 |      1      |
| test    |         1 | + both vs + satellite (chart given satellite)       |  0.5808 |    0.5619 |        1 | -0.255  |       0.6007 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.0067 |    0.9947 |        1 |  0.1726 |       0.4315 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -0.2313 |    0.8173 |        1 |  0.3048 |       0.3803 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.0422 |    0.9664 |        1 |  0.2093 |       0.4171 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  1.3546 |    0.1768 |        1 | -1.0654 |       0.8567 |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  0.9082 |    0.3647 |        1 | -0.7526 |       0.7742 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           | -1.1491 |    0.2517 |        1 |  1.4237 |       0.0773 |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  0.4991 |    0.6182 |        1 | -0.2079 |       0.5824 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.3534 |    0.7241 |        1 | -0.2065 |       0.5818 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -0.1374 |    0.8908 |        1 |  0.2857 |       0.3875 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.5836 |    0.5601 |        1 | -0.4115 |       0.6597 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     |  0.3025 |    0.7626 |        1 |  0.2909 |       0.3856 |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.4592 |    0.6466 |        1 |  0.7144 |       0.2375 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           | -0.7198 |    0.4724 |        1 |  1.2029 |       0.1145 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       | -0.5715 |    0.5682 |        1 |  0.928  |       0.1767 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.853  |    0.3946 |        1 | -0.658  |       0.7447 |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -0.6604 |    0.5097 |        1 |  0.7969 |       0.2128 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -1.0534 |    0.2931 |  1.2506 |       0.1055 |
| val     |         1 | + satellite vs random walk    |  0.7959 |    0.4268 | -0.5261 |       0.7006 |
| val     |         1 | + chart vs random walk        |  0.7844 |    0.4335 | -0.1588 |       0.5631 |
| val     |         1 | + both vs random walk         |  0.775  |    0.439  | -0.1882 |       0.5746 |
| val     |         1 | + AIS only vs random walk     |  0.8542 |    0.3938 | -0.6838 |       0.7529 |
| val     |         5 | Base (neither) vs random walk | -1.2659 |    0.2067 |  1.4904 |       0.0681 |
| val     |         5 | + satellite vs random walk    | -0.9737 |    0.3311 |  1.4033 |       0.0803 |
| val     |         5 | + chart vs random walk        |  0.2757 |    0.783  |  0.7588 |       0.224  |
| val     |         5 | + both vs random walk         |  0.6295 |    0.5296 | -0.2747 |       0.6082 |
| val     |         5 | + AIS only vs random walk     | -0.0151 |    0.988  |  0.2342 |       0.4074 |
| val     |        20 | Base (neither) vs random walk | -1.5406 |    0.1247 |  2.0178 |       0.0218 |
| val     |        20 | + satellite vs random walk    | -1.7686 |    0.0782 |  2.1853 |       0.0144 |
| val     |        20 | + chart vs random walk        | -0.2574 |    0.7971 |  2.1978 |       0.014  |
| val     |        20 | + both vs random walk         |  0.9748 |    0.3306 | -0.4158 |       0.6612 |
| val     |        20 | + AIS only vs random walk     | -0.428  |    0.6691 |  0.8291 |       0.2035 |
| test    |         1 | Base (neither) vs random walk |  0.2988 |    0.7654 | -0.2291 |       0.5906 |
| test    |         1 | + satellite vs random walk    |  0.0054 |    0.9957 |  0.1391 |       0.4447 |
| test    |         1 | + chart vs random walk        |  0.9457 |    0.3453 | -0.6047 |       0.7273 |
| test    |         1 | + both vs random walk         |  0.559  |    0.5767 | -0.3363 |       0.6317 |
| test    |         1 | + AIS only vs random walk     |  0.1619 |    0.8715 | -0.0243 |       0.5097 |
| test    |         5 | Base (neither) vs random walk |  0.2136 |    0.831  | -0.1339 |       0.5533 |
| test    |         5 | + satellite vs random walk    |  0.0862 |    0.9314 |  0.1728 |       0.4314 |
| test    |         5 | + chart vs random walk        |  1.356  |    0.1764 | -1.0701 |       0.8577 |
| test    |         5 | + both vs random walk         |  1.0758 |    0.2831 | -0.9396 |       0.8263 |
| test    |         5 | + AIS only vs random walk     |  0.367  |    0.714  | -0.2326 |       0.592  |
| test    |        20 | Base (neither) vs random walk |  0.1131 |    0.9101 | -0.0312 |       0.5124 |
| test    |        20 | + satellite vs random walk    |  0.4258 |    0.6707 | -0.2902 |       0.6142 |
| test    |        20 | + chart vs random walk        |  0.3746 |    0.7083 |  0.2246 |       0.4112 |
| test    |        20 | + both vs random walk         | -0.5709 |    0.5687 |  0.8606 |       0.1947 |
| test    |        20 | + AIS only vs random walk     |  0.6838 |    0.4949 | -0.5214 |       0.699  |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |       PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|---------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.5121 |   1.0265 |       0.1523 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5    |   0.1198 |       0.4523 | 248 |
| val     |         1 | direction (PT): + chart        |     0.504  |   0.1716 |       0.4319 | 248 |
| val     |         1 | direction (PT): + both         |     0.5    |  -0.4345 |       0.668  | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.4919 |  -0.2312 |       0.5914 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5385 |   1.0596 |       0.1447 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5962 |   1.4839 |       0.0689 |  52 |
| val     |         5 | direction (PT): + chart        |     0.4038 |  -1.4271 |       0.9232 |  52 |
| val     |         5 | direction (PT): + both         |     0.4423 |  -0.8649 |       0.8065 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5385 |   0.5668 |       0.2854 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.6154 | nan      |     nan      |  13 |
| val     |        20 | direction (PT): + satellite    |     0.5385 |  -0.8565 |       0.8041 |  13 |
| val     |        20 | direction (PT): + chart        |     0.4615 |  -0.0938 |       0.5374 |  13 |
| val     |        20 | direction (PT): + both         |     0.3846 |  -0.5934 |       0.7235 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.5385 |  -0.2167 |       0.5858 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.4756 |   1.2365 |       0.1081 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.4933 |  -0.3087 |       0.6212 | 225 |
| test    |         1 | direction (PT): + chart        |     0.4711 |  -1.1931 |       0.8836 | 225 |
| test    |         1 | direction (PT): + both         |     0.4622 |   0.8261 |       0.2044 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5156 |   0.5012 |       0.3081 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5319 |   1.6974 |       0.0448 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.4043 |  -1.2649 |       0.8971 |  47 |
| test    |         5 | direction (PT): + chart        |     0.4894 |  -0.0262 |       0.5104 |  47 |
| test    |         5 | direction (PT): + both         |     0.4894 |  -0.2162 |       0.5856 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4043 |  -1.3422 |       0.9102 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.3636 | nan      |     nan      |  11 |
| test    |        20 | direction (PT): + satellite    |     0.3636 |  -0.4648 |       0.679  |  11 |
| test    |        20 | direction (PT): + chart        |     0.3636 |  -0.7454 |       0.772  |  11 |
| test    |        20 | direction (PT): + both         |     0.6364 |   0.4648 |       0.321  |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.1818 |  -2.1119 |       0.9827 |  11 |
