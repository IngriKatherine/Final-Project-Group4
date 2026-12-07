# Satellite x chart comparison (long memory: lstm, supply inputs: growth)

Seeds [0, 1]; forecasts averaged over seeds. Parameters: Base (neither) 64,387, + satellite 65,155, + chart 245,219, + both 245,987, + AIS only 64,515.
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
| val     | Base (neither) |         1 | 260 |     1.2837 |    0.9214 |    0.5645 |         0.0031 |          0.0025 |
| val     | Base (neither) |         5 | 256 |     3.0413 |    2.1832 |    0.5529 |        -0.0052 |          0.0209 |
| val     | Base (neither) |        20 | 241 |     4.2415 |    3.3801 |    0.3983 |        -0.0398 |          0.0235 |
| val     | + satellite    |         1 | 260 |     1.2856 |    0.9262 |    0.4839 |         0.0001 |          0.0039 |
| val     | + satellite    |         5 | 256 |     3.0306 |    2.1733 |    0.5373 |         0.0018 |          0.0001 |
| val     | + satellite    |        20 | 241 |     4.1514 |    3.2953 |    0.5104 |         0.0039 |          0.1291 |
| val     | + chart        |         1 | 260 |     1.288  |    0.9293 |    0.5161 |        -0.0036 |          0.007  |
| val     | + chart        |         5 | 256 |     3.0836 |    2.2403 |    0.451  |        -0.0334 |          0.0562 |
| val     | + chart        |        20 | 241 |     4.0873 |    3.2892 |    0.5145 |         0.0344 |          0.0884 |
| val     | + both         |         1 | 260 |     1.2989 |    0.9428 |    0.4798 |        -0.0208 |          0.0048 |
| val     | + both         |         5 | 256 |     3.0747 |    2.2305 |    0.4235 |        -0.0274 |          0.0323 |
| val     | + both         |        20 | 241 |     4.1522 |    3.2995 |    0.4689 |         0.0035 |          0.0125 |
| val     | + AIS only     |         1 | 260 |     1.285  |    0.9278 |    0.5161 |         0.0011 |          0.0035 |
| val     | + AIS only     |         5 | 256 |     3.0041 |    2.1168 |    0.5686 |         0.0192 |          0.0289 |
| val     | + AIS only     |        20 | 241 |     4.0905 |    3.1343 |    0.5602 |         0.0329 |          0.0768 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6234 |    2.4488 |    0.4889 |         0.0006 |          0.0016 |
| test    | Base (neither) |         5 | 233 |     7.4685 |    5.8175 |    0.5279 |         0.0014 |          0.0038 |
| test    | Base (neither) |        20 | 218 |    15.1103 |   11.8215 |    0.6101 |         0.0025 |          0.0248 |
| test    | + satellite    |         1 | 237 |     3.6142 |    2.44   |    0.5422 |         0.0057 |          0.0098 |
| test    | + satellite    |         5 | 233 |     7.462  |    5.8183 |    0.515  |         0.0031 |          0.0162 |
| test    | + satellite    |        20 | 218 |    15.0963 |   11.834  |    0.5688 |         0.0043 |          0.002  |
| test    | + chart        |         1 | 237 |     3.622  |    2.4684 |    0.4444 |         0.0014 |          0.0009 |
| test    | + chart        |         5 | 233 |     7.476  |    5.8122 |    0.5279 |        -0.0007 |          0.0091 |
| test    | + chart        |        20 | 218 |    14.9907 |   11.6562 |    0.6055 |         0.0182 |          0.2892 |
| test    | + both         |         1 | 237 |     3.634  |    2.487  |    0.4578 |        -0.0053 |          0.0141 |
| test    | + both         |         5 | 233 |     7.4739 |    5.8067 |    0.5322 |        -0.0001 |          0.0259 |
| test    | + both         |        20 | 218 |    15.1056 |   11.7302 |    0.6055 |         0.0031 |          0.0403 |
| test    | + AIS only     |         1 | 237 |     3.6214 |    2.4551 |    0.5067 |         0.0017 |          0.0014 |
| test    | + AIS only     |         5 | 233 |     7.5355 |    5.8861 |    0.4206 |        -0.0166 |          0.1338 |
| test    | + AIS only     |        20 | 218 |    15.4989 |   12.3641 |    0.4862 |        -0.0495 |          0.6369 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) |  0.7241 |    0.4697 |   1      | -0.5001 |       0.6915 |      1      |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.5938 |    0.5531 |   1      |  0.1801 |       0.4285 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            |  1.5372 |    0.1255 |   1      | -0.5831 |       0.7201 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           |  1.7245 |    0.0858 |   1      | -1.1362 |       0.8721 |      1      |
| val     |         1 | + both vs + satellite (chart given satellite)       |  1.346  |    0.1795 |   1      | -0.351  |       0.6372 |      1      |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.1833 |    0.8547 |   1      |  0.6542 |       0.2565 |      1      |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  |  0.0969 |    0.9229 |   1      |  0.6607 |       0.2544 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.6987 |    0.4853 |   1      |  0.8958 |       0.1852 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  1.1967 |    0.2325 |   1      | -0.4714 |       0.6813 |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  1.1263 |    0.2611 |   1      | -0.6633 |       0.7464 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           | -0.4594 |    0.6463 |   1      |  1.3137 |       0.0945 |      1      |
| val     |         5 | + both vs + satellite (chart given satellite)       |  1.8586 |    0.0642 |   1      | -1.4135 |       0.9212 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   | -1.2269 |    0.221  |   1      |  1.504  |       0.0663 |      1      |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  |  1.1334 |    0.2581 |   1      | -0.813  |       0.7919 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -3.4218 |    0.0007 |   0.0154 |  3.7584 |       0.0001 |      0.0018 |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.9486 |    0.3438 |   1      |  1.9362 |       0.0264 |      0.5284 |
| val     |        20 | + both vs Base (neither) (both together)            | -0.5032 |    0.6153 |   1      |  1.5782 |       0.0573 |      1      |
| val     |        20 | + both vs + chart (satellite given chart)           |  1.1913 |    0.2347 |   1      | -0.5208 |       0.6987 |      1      |
| val     |        20 | + both vs + satellite (chart given satellite)       |  0.0042 |    0.9967 |   1      |  1.0772 |       0.1407 |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.8622 |    0.3895 |   1      |  1.5502 |       0.0605 |      1      |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  |  0.3682 |    0.7131 |   1      |  0.2629 |       0.3963 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -2.23   |    0.0267 |   0.5163 |  2.315  |       0.0103 |      0.2061 |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     | -0.15   |    0.8809 |   1      |  0.4853 |       0.3137 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  0.764  |    0.4456 |   1      | -0.2391 |       0.5945 |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           |  1.3012 |    0.1945 |   1      | -0.9425 |       0.827  |      1      |
| test    |         1 | + both vs + satellite (chart given satellite)       |  1.2308 |    0.2196 |   1      | -0.7264 |       0.7662 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.203  |    0.8393 |   1      |  0.503  |       0.3075 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -0.7211 |    0.4715 |   1      |  0.9732 |       0.1652 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.4389 |    0.6611 |   1      |  0.5443 |       0.2931 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.1354 |    0.8924 |   1      |  0.1082 |       0.4569 |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  0.1043 |    0.917  |   1      |  0.1274 |       0.4493 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           | -0.0576 |    0.9542 |   1      |  0.256  |       0.399  |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  0.2155 |    0.8296 |   1      |  0.0144 |       0.4942 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.6883 |    0.4919 |   1      | -0.4305 |       0.6666 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -0.7576 |    0.4495 |   1      |  1.0205 |       0.1537 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.2683 |    0.7887 |   1      |  0.3553 |       0.3612 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.7204 |    0.472  |   1      |  1.0984 |       0.136  |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.0259 |    0.9794 |   1      |  0.3375 |       0.3679 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           |  0.9122 |    0.3627 |   1      | -0.7952 |       0.7867 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       |  0.0447 |    0.9644 |   1      |  0.2477 |       0.4022 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  2.2444 |    0.0258 |   0.5163 | -1.9347 |       0.9735 |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -2.3983 |    0.0173 |   0.3637 |  2.9037 |       0.0018 |      0.0387 |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -0.5149 |    0.6071 |  0.7166 |       0.2368 |
| val     |         1 | + satellite vs random walk    | -0.0296 |    0.9764 |  0.2378 |       0.406  |
| val     |         1 | + chart vs random walk        |  0.2894 |    0.7725 |  0.4722 |       0.3184 |
| val     |         1 | + both vs random walk         |  1.1942 |    0.2335 | -0.2004 |       0.5794 |
| val     |         1 | + AIS only vs random walk     | -0.0929 |    0.9261 |  0.9214 |       0.1784 |
| val     |         5 | Base (neither) vs random walk |  0.2822 |    0.778  |  0.1222 |       0.4514 |
| val     |         5 | + satellite vs random walk    | -0.1894 |    0.8499 |  0.492  |       0.3114 |
| val     |         5 | + chart vs random walk        |  1.608  |    0.1091 | -0.8067 |       0.7901 |
| val     |         5 | + both vs random walk         |  1.7976 |    0.0734 | -1.3041 |       0.9039 |
| val     |         5 | + AIS only vs random walk     | -1.281  |    0.2014 |  1.6257 |       0.052  |
| val     |        20 | Base (neither) vs random walk |  2.0636 |    0.0401 | -0.1146 |       0.5456 |
| val     |        20 | + satellite vs random walk    | -0.2103 |    0.8336 |  1.4297 |       0.0764 |
| val     |        20 | + chart vs random walk        | -0.4669 |    0.641  |  1.2997 |       0.0969 |
| val     |        20 | + both vs random walk         | -0.0425 |    0.9661 |  0.8349 |       0.2019 |
| val     |        20 | + AIS only vs random walk     | -0.4234 |    0.6724 |  1.1002 |       0.1356 |
| test    |         1 | Base (neither) vs random walk | -0.7516 |    0.453  |  0.7805 |       0.2175 |
| test    |         1 | + satellite vs random walk    | -2.7988 |    0.0056 |  2.8864 |       0.0019 |
| test    |         1 | + chart vs random walk        | -0.2444 |    0.8071 |  0.5735 |       0.2831 |
| test    |         1 | + both vs random walk         |  0.6508 |    0.5158 | -0.131  |       0.5521 |
| test    |         1 | + AIS only vs random walk     | -0.3075 |    0.7587 |  0.6129 |       0.27   |
| test    |         5 | Base (neither) vs random walk | -0.5384 |    0.5908 |  0.6511 |       0.2575 |
| test    |         5 | + satellite vs random walk    | -1.0512 |    0.2942 |  1.1563 |       0.1238 |
| test    |         5 | + chart vs random walk        |  0.0424 |    0.9662 |  0.2036 |       0.4194 |
| test    |         5 | + both vs random walk         |  0.0066 |    0.9947 |  0.2238 |       0.4115 |
| test    |         5 | + AIS only vs random walk     |  0.6375 |    0.5244 | -0.3689 |       0.6439 |
| test    |        20 | Base (neither) vs random walk | -0.3995 |    0.6899 |  0.6295 |       0.2645 |
| test    |        20 | + satellite vs random walk    | -0.6221 |    0.5345 |  0.8432 |       0.1996 |
| test    |        20 | + chart vs random walk        | -0.7626 |    0.4465 |  1.1414 |       0.1268 |
| test    |        20 | + both vs random walk         | -0.1137 |    0.9096 |  0.4734 |       0.318  |
| test    |        20 | + AIS only vs random walk     |  1.9318 |    0.0547 | -1.3792 |       0.9161 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.5645 |  2.0322 |       0.0211 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.4839 | -0.5197 |       0.6983 | 248 |
| val     |         1 | direction (PT): + chart        |     0.5161 |  0.532  |       0.2974 | 248 |
| val     |         1 | direction (PT): + both         |     0.4798 | -1.0058 |       0.8427 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.5161 |  0.7244 |       0.2344 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5    | -0.3839 |       0.6495 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.5962 |  1.4271 |       0.0768 |  52 |
| val     |         5 | direction (PT): + chart        |     0.4231 | -1.1611 |       0.8772 |  52 |
| val     |         5 | direction (PT): + both         |     0.4615 | -0.5037 |       0.6928 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5962 |  1.4013 |       0.0806 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.4615 | -0.3662 |       0.6429 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.6154 |  0.824  |       0.205  |  13 |
| val     |        20 | direction (PT): + chart        |     0.3077 | -1.3135 |       0.9055 |  13 |
| val     |        20 | direction (PT): + both         |     0.3077 | -1.3135 |       0.9055 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.6154 |  0.5934 |       0.2765 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.4889 | -0.2297 |       0.5908 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.5422 |  1.4128 |       0.0789 | 225 |
| test    |         1 | direction (PT): + chart        |     0.4444 | -1.1374 |       0.8723 | 225 |
| test    |         1 | direction (PT): + both         |     0.4578 | -0.5591 |       0.7119 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5067 |  0.7596 |       0.2237 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5319 |  0.9108 |       0.1812 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.5957 |  1.2899 |       0.0986 |  47 |
| test    |         5 | direction (PT): + chart        |     0.4894 | -0.2587 |       0.6021 |  47 |
| test    |         5 | direction (PT): + both         |     0.5106 |  0.1012 |       0.4597 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.383  | -1.9152 |       0.9723 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.6364 |  0.4648 |       0.321  |  11 |
| test    |        20 | direction (PT): + satellite    |     0.6364 |  1.0802 |       0.14   |  11 |
| test    |        20 | direction (PT): + chart        |     0.4545 | -0.6212 |       0.7328 |  11 |
| test    |        20 | direction (PT): + both         |     0.6364 |  0.7454 |       0.228  |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.4545 | -1.2396 |       0.8924 |  11 |
