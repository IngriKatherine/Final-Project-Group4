# Satellite x chart comparison (long memory: lstm)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 64,387, + satellite 65,155, + chart 245,219, + both 245,987, + AIS only 64,515.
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
| val     | Base (neither) |         1 | 260 |     1.2856 |    0.9231 |    0.4718 |         0.0001 |          0.0023 |
| val     | Base (neither) |         5 | 256 |     3.0522 |    2.1883 |    0.4588 |        -0.0124 |          0.0154 |
| val     | Base (neither) |        20 | 241 |     4.4421 |    3.5733 |    0.2905 |        -0.1405 |          0.1576 |
| val     | + satellite    |         1 | 260 |     1.2825 |    0.9219 |    0.5242 |         0.0048 |          0.0011 |
| val     | + satellite    |         5 | 256 |     3.0257 |    2.157  |    0.5569 |         0.0051 |          0.0093 |
| val     | + satellite    |        20 | 241 |     4.1385 |    3.2415 |    0.6141 |         0.0101 |          0.0254 |
| val     | + chart        |         1 | 260 |     1.2932 |    0.9354 |    0.4919 |        -0.0117 |          0.0062 |
| val     | + chart        |         5 | 256 |     3.0926 |    2.2277 |    0.4627 |        -0.0394 |          0.0131 |
| val     | + chart        |        20 | 241 |     4.3223 |    3.403  |    0.4855 |        -0.0798 |          0.2898 |
| val     | + both         |         1 | 260 |     1.2958 |    0.9359 |    0.4798 |        -0.0159 |          0.003  |
| val     | + both         |         5 | 256 |     3.0653 |    2.2113 |    0.4784 |        -0.0211 |          0.0399 |
| val     | + both         |        20 | 241 |     4.2624 |    3.3919 |    0.4772 |        -0.0501 |          0.1035 |
| val     | + AIS only     |         1 | 260 |     1.2792 |    0.919  |    0.5524 |         0.01   |          0.0041 |
| val     | + AIS only     |         5 | 256 |     2.9758 |    2.1083 |    0.6078 |         0.0376 |          0.053  |
| val     | + AIS only     |        20 | 241 |     4.1689 |    3.2463 |    0.6307 |        -0.0045 |          0.0126 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6238 |    2.4487 |    0.5111 |         0.0003 |          0.0016 |
| test    | Base (neither) |         5 | 233 |     7.4602 |    5.8084 |    0.6052 |         0.0036 |          0.006  |
| test    | Base (neither) |        20 | 218 |    15.1165 |   11.7707 |    0.6055 |         0.0017 |          0.0061 |
| test    | + satellite    |         1 | 237 |     3.6224 |    2.4491 |    0.5022 |         0.0011 |          0.0018 |
| test    | + satellite    |         5 | 233 |     7.4673 |    5.8359 |    0.5021 |         0.0017 |          0.0103 |
| test    | + satellite    |        20 | 218 |    14.9214 |   11.7705 |    0.5275 |         0.0273 |          0.1572 |
| test    | + chart        |         1 | 237 |     3.6316 |    2.4699 |    0.4489 |        -0.004  |          0.0089 |
| test    | + chart        |         5 | 233 |     7.4719 |    5.8344 |    0.5665 |         0.0004 |          0.0454 |
| test    | + chart        |        20 | 218 |    15.0603 |   11.698  |    0.6284 |         0.0091 |          0.043  |
| test    | + both         |         1 | 237 |     3.6311 |    2.4747 |    0.4622 |        -0.0037 |          0.0127 |
| test    | + both         |         5 | 233 |     7.51   |    5.8438 |    0.5622 |        -0.0098 |          0.066  |
| test    | + both         |        20 | 218 |    15.0225 |   11.7207 |    0.6193 |         0.014  |          0.1322 |
| test    | + AIS only     |         1 | 237 |     3.6222 |    2.4501 |    0.4933 |         0.0012 |          0.0142 |
| test    | + AIS only     |         5 | 233 |     7.4169 |    5.7866 |    0.5279 |         0.0151 |          0.0356 |
| test    | + AIS only     |        20 | 218 |    14.3526 |   11.5079 |    0.656  |         0.1    |          0.715  |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) | -1.0174 |    0.3099 |   1      |  1.2525 |       0.1052 |      1      |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  1.2173 |    0.2246 |   1      | -0.6095 |       0.7289 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            |  1.8177 |    0.0703 |   1      | -1.1402 |       0.8729 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           |  0.4056 |    0.6854 |   1      |  0.1207 |       0.452  |      1      |
| val     |         1 | + both vs + satellite (chart given satellite)       |  2.2315 |    0.0265 |   0.5566 | -1.6171 |       0.9471 |      1      |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.2348 |    0.218  |   1      |  1.6158 |       0.0531 |      0.8491 |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  |  0.8628 |    0.3891 |   1      | -0.604  |       0.7271 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -1.1216 |    0.2631 |   1      |  1.3601 |       0.0869 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  1.3972 |    0.1636 |   1      | -0.9192 |       0.821  |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  0.5414 |    0.5887 |   1      |  0.2566 |       0.3987 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           | -1.4204 |    0.1567 |   1      |  1.9347 |       0.0265 |      0.494  |
| val     |         5 | + both vs + satellite (chart given satellite)       |  1.0374 |    0.3005 |   1      | -0.4886 |       0.6875 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.7541 |    0.0806 |   1      |  2.0717 |       0.0191 |      0.3829 |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  |  1.8699 |    0.0626 |   1      | -1.7223 |       0.9575 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -1.5295 |    0.1275 |   1      |  2.1298 |       0.0166 |      0.3485 |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.6352 |    0.5259 |   1      |  1.3227 |       0.093  |      1      |
| val     |        20 | + both vs Base (neither) (both together)            | -0.9918 |    0.3223 |   1      |  1.9286 |       0.0269 |      0.494  |
| val     |        20 | + both vs + chart (satellite given chart)           | -0.757  |    0.4498 |   1      |  1.3417 |       0.0898 |      1      |
| val     |        20 | + both vs + satellite (chart given satellite)       |  0.4953 |    0.6208 |   1      |  0.4807 |       0.3154 |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.0771 |    0.2825 |   1      |  1.9431 |       0.026  |      0.494  |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  | -0.2626 |    0.7931 |   1      |  0.8203 |       0.206  |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -0.406  |    0.6851 |   1      |  0.5152 |       0.3032 |      1      |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.904  |    0.3669 |   1      | -0.6285 |       0.7352 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  1.058  |    0.2911 |   1      | -0.7183 |       0.7637 |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           | -0.068  |    0.9459 |   1      |  0.3413 |       0.3664 |      1      |
| test    |         1 | + both vs + satellite (chart given satellite)       |  1.1646 |    0.2454 |   1      | -0.8145 |       0.7923 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.0856 |    0.9318 |   1      |  0.6143 |       0.2695 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  |  0.0156 |    0.9876 |   1      |  0.4393 |       0.3302 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.2299 |    0.8184 |   1      | -0.0734 |       0.5292 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.2683 |    0.7887 |   1      | -0.087  |       0.5347 |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  0.7856 |    0.4329 |   1      | -0.6165 |       0.7312 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           |  0.918  |    0.3596 |   1      | -0.7918 |       0.7858 |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  0.6585 |    0.5109 |   1      | -0.4502 |       0.6737 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.3139 |    0.7539 |   1      |  0.9122 |       0.1808 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  |  0.4383 |    0.6616 |   1      |  0.121  |       0.4518 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.503  |    0.6154 |   1      |  0.8086 |       0.2094 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.3629 |    0.7171 |   1      |  0.718  |       0.2364 |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.4323 |    0.6659 |   1      |  0.8764 |       0.1904 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           | -0.3397 |    0.7344 |   1      |  0.6481 |       0.2585 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       |  0.3586 |    0.7203 |   1      | -0.1005 |       0.54   |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.4264 |    0.1552 |   1      |  2.3159 |       0.0103 |      0.2159 |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  |  0.9519 |    0.3422 |   1      | -0.4243 |       0.6643 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -0.0633 |    0.9496 |  0.1423 |       0.4434 |
| val     |         1 | + satellite vs random walk    | -0.8445 |    0.3992 |  1.1111 |       0.1333 |
| val     |         1 | + chart vs random walk        |  1.1284 |    0.2602 | -0.5054 |       0.6934 |
| val     |         1 | + both vs random walk         |  1.7381 |    0.0834 | -1.0727 |       0.8583 |
| val     |         1 | + AIS only vs random walk     | -1.3068 |    0.1924 |  1.6788 |       0.0466 |
| val     |         5 | Base (neither) vs random walk |  1.4517 |    0.1478 | -1.3081 |       0.9046 |
| val     |         5 | + satellite vs random walk    | -0.4053 |    0.6856 |  0.7099 |       0.2389 |
| val     |         5 | + chart vs random walk        |  1.7729 |    0.0774 | -1.3856 |       0.9171 |
| val     |         5 | + both vs random walk         |  1.0792 |    0.2815 | -0.4569 |       0.6761 |
| val     |         5 | + AIS only vs random walk     | -1.6301 |    0.1043 |  1.918  |       0.0276 |
| val     |        20 | Base (neither) vs random walk |  2.0123 |    0.0453 | -1.769  |       0.9616 |
| val     |        20 | + satellite vs random walk    | -0.2341 |    0.8151 |  0.8907 |       0.1865 |
| val     |        20 | + chart vs random walk        |  0.7876 |    0.4317 | -0.1794 |       0.5712 |
| val     |        20 | + both vs random walk         |  0.5324 |    0.5949 |  0.3102 |       0.3782 |
| val     |        20 | + AIS only vs random walk     |  0.0501 |    0.9601 |  0.5798 |       0.281  |
| test    |         1 | Base (neither) vs random walk | -0.8821 |    0.3786 |  0.9175 |       0.1794 |
| test    |         1 | + satellite vs random walk    | -0.6474 |    0.518  |  0.7421 |       0.229  |
| test    |         1 | + chart vs random walk        |  0.8393 |    0.4021 | -0.5497 |       0.7087 |
| test    |         1 | + both vs random walk         |  0.9647 |    0.3357 | -0.6168 |       0.7313 |
| test    |         1 | + AIS only vs random walk     | -0.1202 |    0.9044 |  0.6391 |       0.2614 |
| test    |         5 | Base (neither) vs random walk | -0.552  |    0.5815 |  0.6664 |       0.2526 |
| test    |         5 | + satellite vs random walk    | -0.1557 |    0.8764 |  0.3073 |       0.3793 |
| test    |         5 | + chart vs random walk        | -0.0328 |    0.9739 |  0.226  |       0.4106 |
| test    |         5 | + both vs random walk         |  0.5771 |    0.5644 | -0.3951 |       0.6536 |
| test    |         5 | + AIS only vs random walk     | -0.373  |    0.7095 |  0.9764 |       0.1644 |
| test    |        20 | Base (neither) vs random walk | -0.0553 |    0.9559 |  0.311  |       0.3779 |
| test    |        20 | + satellite vs random walk    | -1.0856 |    0.2789 |  1.3775 |       0.0842 |
| test    |        20 | + chart vs random walk        | -0.2877 |    0.7738 |  0.6284 |       0.2649 |
| test    |        20 | + both vs random walk         | -0.5037 |    0.615  |  0.9138 |       0.1804 |
| test    |        20 | + AIS only vs random walk     | -1.317  |    0.1892 |  2.2033 |       0.0138 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.4718 | -0.8889 |       0.813  | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5242 |  1.2936 |       0.0979 | 248 |
| val     |         1 | direction (PT): + chart        |     0.4919 | -0.4163 |       0.6614 | 248 |
| val     |         1 | direction (PT): + both         |     0.4798 | -0.7514 |       0.7738 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.5524 |  2.0578 |       0.0198 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5    |  0.198  |       0.4215 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.4808 | -0.5117 |       0.6956 |  52 |
| val     |         5 | direction (PT): + chart        |     0.4423 | -0.8408 |       0.7998 |  52 |
| val     |         5 | direction (PT): + both         |     0.5    |  0.0549 |       0.4781 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5192 |  0.1195 |       0.4524 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.3077 | -1.3703 |       0.9147 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.5385 | -0.2167 |       0.5858 |  13 |
| val     |        20 | direction (PT): + chart        |     0.3077 | -1.3703 |       0.9147 |  13 |
| val     |        20 | direction (PT): + both         |     0.4615 |  0.2167 |       0.4142 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.5385 | -0.2167 |       0.5858 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5111 |  0.5348 |       0.2964 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.5022 | -0.4719 |       0.6815 | 225 |
| test    |         1 | direction (PT): + chart        |     0.4489 | -1.0828 |       0.8605 | 225 |
| test    |         1 | direction (PT): + both         |     0.4622 | -0.8544 |       0.8036 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.4933 | -1.451  |       0.9266 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.617  |  2.2531 |       0.0121 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.5319 |  0.2007 |       0.4204 |  47 |
| test    |         5 | direction (PT): + chart        |     0.5106 |  0.0641 |       0.4745 |  47 |
| test    |         5 | direction (PT): + both         |     0.5957 |  1.2683 |       0.1023 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.5319 |  0.2595 |       0.3976 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.7273 |  1.4552 |       0.0728 |  11 |
| test    |        20 | direction (PT): + satellite    |     0.6364 |  1.0802 |       0.14   |  11 |
| test    |        20 | direction (PT): + chart        |     0.7273 |  1.3419 |       0.0898 |  11 |
| test    |        20 | direction (PT): + both         |     0.5455 | -0.1342 |       0.5534 |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.5455 | -0.8315 |       0.7972 |  11 |
