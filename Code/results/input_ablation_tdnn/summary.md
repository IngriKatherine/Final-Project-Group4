# Satellite x chart comparison (long memory: tdnn, supply inputs: growth)

Seeds [0, 1]; forecasts averaged over seeds. Parameters: Base (neither) 32,899, + satellite 33,667, + chart 213,731, + both 214,499, + AIS only 33,027.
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
| val     | Base (neither) |         1 | 260 |     1.2869 |    0.9252 |    0.496  |        -0.0019 |          0.0049 |
| val     | Base (neither) |         5 | 256 |     2.9938 |    2.14   |    0.5176 |         0.026  |          0.0195 |
| val     | Base (neither) |        20 | 241 |     3.8976 |    3.0232 |    0.6556 |         0.122  |          0.0773 |
| val     | + satellite    |         1 | 260 |     1.2988 |    0.9434 |    0.4718 |        -0.0205 |          0.0084 |
| val     | + satellite    |         5 | 256 |     3.0315 |    2.1596 |    0.4941 |         0.0013 |          0.0148 |
| val     | + satellite    |        20 | 241 |     3.8462 |    2.9006 |    0.6971 |         0.145  |          0.0164 |
| val     | + chart        |         1 | 260 |     1.2881 |    0.9288 |    0.504  |        -0.0039 |          0.0026 |
| val     | + chart        |         5 | 256 |     3.0786 |    2.2134 |    0.4353 |        -0.03   |          0.0506 |
| val     | + chart        |        20 | 241 |     4.3111 |    3.4077 |    0.4523 |        -0.0742 |          0.0374 |
| val     | + both         |         1 | 260 |     1.2874 |    0.9287 |    0.5161 |        -0.0027 |          0.0015 |
| val     | + both         |         5 | 256 |     3.0465 |    2.1783 |    0.4902 |        -0.0086 |          0.0086 |
| val     | + both         |        20 | 241 |     4.1969 |    3.2801 |    0.4896 |        -0.018  |          0.0476 |
| val     | + AIS only     |         1 | 260 |     1.2921 |    0.9349 |    0.4919 |        -0.0101 |          0.0058 |
| val     | + AIS only     |         5 | 256 |     3.011  |    2.135  |    0.5608 |         0.0147 |          0.024  |
| val     | + AIS only     |        20 | 241 |     3.7865 |    2.8717 |    0.7925 |         0.1713 |          0.2157 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6244 |    2.4462 |    0.5378 |        -0      |          0.0017 |
| test    | Base (neither) |         5 | 233 |     7.4627 |    5.8204 |    0.4721 |         0.0029 |          0.0137 |
| test    | Base (neither) |        20 | 218 |    15.1433 |   11.955  |    0.367  |        -0.0019 |          0.0391 |
| test    | + satellite    |         1 | 237 |     3.5854 |    2.4157 |    0.5689 |         0.0214 |          0.013  |
| test    | + satellite    |         5 | 233 |     7.4304 |    5.7989 |    0.5021 |         0.0115 |          0.0309 |
| test    | + satellite    |        20 | 218 |    15.2973 |   12.189  |    0.3073 |        -0.0224 |          0.0663 |
| test    | + chart        |         1 | 237 |     3.635  |    2.4616 |    0.5333 |        -0.0058 |          0.0009 |
| test    | + chart        |         5 | 233 |     7.5013 |    5.863  |    0.485  |        -0.0074 |          0.0292 |
| test    | + chart        |        20 | 218 |    15.0963 |   11.8581 |    0.5183 |         0.0043 |          0.0998 |
| test    | + both         |         1 | 237 |     3.6247 |    2.4529 |    0.5556 |        -0.0001 |          0.0055 |
| test    | + both         |         5 | 233 |     7.4949 |    5.8382 |    0.5236 |        -0.0057 |          0.0106 |
| test    | + both         |        20 | 218 |    15.0583 |   11.7392 |    0.6147 |         0.0093 |          0.0356 |
| test    | + AIS only     |         1 | 237 |     3.6047 |    2.4294 |    0.5733 |         0.0108 |          0.0071 |
| test    | + AIS only     |         5 | 233 |     7.4827 |    5.8288 |    0.4421 |        -0.0024 |          0.0004 |
| test    | + AIS only     |        20 | 218 |    15.2642 |   12.0519 |    0.344  |        -0.0179 |          0.0133 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) |  1.4749 |    0.1415 |   1      | -0.6201 |       0.7324 |      1      |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.1067 |    0.9151 |   1      |  0.6294 |       0.2645 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            |  0.0514 |    0.9591 |   1      |  0.6425 |       0.2603 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           | -0.1429 |    0.8865 |   1      |  0.6261 |       0.2656 |      1      |
| val     |         1 | + both vs + satellite (chart given satellite)       | -1.1872 |    0.2362 |   1      |  1.9863 |       0.0235 |      0.47   |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.2178 |    0.2244 |   1      | -0.6623 |       0.7461 |      1      |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  |  1.438  |    0.1516 |   1      | -1.0084 |       0.8434 |      1      |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) |  0.8292 |    0.4078 |   1      | -0.423  |       0.6638 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  1.9622 |    0.0508 |   1      | -1.45   |       0.9265 |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  1.1334 |    0.2581 |   1      | -0.7478 |       0.7727 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           | -1.4002 |    0.1627 |   1      |  1.8344 |       0.0333 |      0.6327 |
| val     |         5 | + both vs + satellite (chart given satellite)       |  0.7629 |    0.4463 |   1      | -0.0776 |       0.5309 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.6664 |    0.5058 |   1      | -0.3593 |       0.6403 |      1      |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  |  0.5243 |    0.6005 |   1      | -0.2517 |       0.5994 |      1      |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.1865 |    0.8522 |   1      |  0.9872 |       0.1618 |      1      |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     |  1.9652 |    0.0505 |   1      | -0.9432 |       0.8272 |      1      |
| val     |        20 | + both vs Base (neither) (both together)            |  1.2675 |    0.2062 |   1      | -0.1445 |       0.5575 |      1      |
| val     |        20 | + both vs + chart (satellite given chart)           | -1.6048 |    0.1098 |   1      |  2.3482 |       0.0094 |      0.1981 |
| val     |        20 | + both vs + satellite (chart given satellite)       |  1.9237 |    0.0556 |   1      | -0.5215 |       0.699  |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.6774 |    0.4988 |   1      |  1.299  |       0.097  |      1      |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  |  0.3428 |    0.7321 |   1      |  0.1083 |       0.4569 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) | -2.8881 |    0.0042 |   0.089  |  3.1947 |       0.0007 |      0.0147 |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.7711 |    0.4414 |   1      | -0.4691 |       0.6805 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  0.0181 |    0.9855 |   1      |  0.2045 |       0.419  |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           | -1.577  |    0.1161 |   1      |  1.7585 |       0.0393 |      0.708  |
| test    |         1 | + both vs + satellite (chart given satellite)       |  1.7988 |    0.0733 |   1      | -1.49   |       0.9319 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -2.3925 |    0.0175 |   0.3329 |  2.6057 |       0.0046 |      0.0871 |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  | -2.7698 |    0.0061 |   0.1211 |  2.961  |       0.0015 |      0.0307 |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) | -1.0164 |    0.3105 |   1      |  1.3122 |       0.0947 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.7899 |    0.4304 |   1      | -0.5644 |       0.7138 |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  0.7942 |    0.4279 |   1      | -0.5906 |       0.7226 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           | -0.2037 |    0.8388 |   1      |  0.3729 |       0.3546 |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  1.5373 |    0.1256 |   1      | -1.2855 |       0.9007 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.8334 |    0.4055 |   1      | -0.7064 |       0.76   |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -1.4066 |    0.1609 |   1      |  1.5883 |       0.0561 |      0.9538 |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) |  0.5426 |    0.5879 |   1      | -0.2832 |       0.6115 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.1525 |    0.879  |   1      |  0.44   |       0.33   |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.3149 |    0.7532 |   1      |  0.7018 |       0.2414 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           | -0.3631 |    0.7169 |   1      |  0.5967 |       0.2753 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       | -0.517  |    0.6057 |   1      |  0.9308 |       0.176  |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  1.6373 |    0.103  |   1      | -1.6101 |       0.9463 |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  |  0.1072 |    0.9148 |   1      |  0.0696 |       0.4722 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  0.2384 |    0.8118 |  0.1429 |       0.4432 |
| val     |         1 | + satellite vs random walk    |  1.8079 |    0.0718 | -1.0095 |       0.8436 |
| val     |         1 | + chart vs random walk        |  0.3225 |    0.7474 |  0.2561 |       0.3989 |
| val     |         1 | + both vs random walk         |  0.2805 |    0.7793 |  0.2119 |       0.4161 |
| val     |         1 | + AIS only vs random walk     |  1.2619 |    0.2081 | -0.7477 |       0.7727 |
| val     |         5 | Base (neither) vs random walk | -0.8771 |    0.3812 |  1.2051 |       0.1141 |
| val     |         5 | + satellite vs random walk    | -0.1104 |    0.9122 |  0.7504 |       0.2265 |
| val     |         5 | + chart vs random walk        |  2.1301 |    0.0341 | -1.7129 |       0.9566 |
| val     |         5 | + both vs random walk         |  0.7064 |    0.4806 | -0.1827 |       0.5725 |
| val     |         5 | + AIS only vs random walk     | -0.5635 |    0.5736 |  0.9279 |       0.1767 |
| val     |        20 | Base (neither) vs random walk | -1.1106 |    0.2678 |  1.9487 |       0.0257 |
| val     |        20 | + satellite vs random walk    | -1.7525 |    0.081  |  2.7059 |       0.0034 |
| val     |        20 | + chart vs random walk        |  0.9225 |    0.3572 | -0.1576 |       0.5626 |
| val     |        20 | + both vs random walk         |  0.2443 |    0.8072 |  0.7685 |       0.2211 |
| val     |        20 | + AIS only vs random walk     | -2.3236 |    0.021  |  3.3496 |       0.0004 |
| test    |         1 | Base (neither) vs random walk |  0.0052 |    0.9959 |  0.0749 |       0.4701 |
| test    |         1 | + satellite vs random walk    | -2.5959 |    0.01   |  2.8934 |       0.0019 |
| test    |         1 | + chart vs random walk        |  0.9845 |    0.3259 | -0.7265 |       0.7662 |
| test    |         1 | + both vs random walk         |  0.0273 |    0.9782 |  0.152  |       0.4396 |
| test    |         1 | + AIS only vs random walk     | -1.9325 |    0.0545 |  2.1625 |       0.0153 |
| test    |         5 | Base (neither) vs random walk | -0.3426 |    0.7322 |  0.5221 |       0.3008 |
| test    |         5 | + satellite vs random walk    | -1.1598 |    0.2473 |  1.4147 |       0.0786 |
| test    |         5 | + chart vs random walk        |  0.6988 |    0.4854 | -0.5652 |       0.714  |
| test    |         5 | + both vs random walk         |  0.5858 |    0.5586 | -0.4424 |       0.6709 |
| test    |         5 | + AIS only vs random walk     |  0.283  |    0.7774 | -0.0922 |       0.5367 |
| test    |        20 | Base (neither) vs random walk |  0.0686 |    0.9454 |  0.1132 |       0.4549 |
| test    |        20 | + satellite vs random walk    |  0.3961 |    0.6925 | -0.2083 |       0.5825 |
| test    |        20 | + chart vs random walk        | -0.1665 |    0.868  |  0.5064 |       0.3063 |
| test    |        20 | + both vs random walk         | -0.4968 |    0.6198 |  0.9849 |       0.1623 |
| test    |        20 | + AIS only vs random walk     |  0.6586 |    0.5108 | -0.5638 |       0.7135 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.496  | -0.0311 |       0.5124 | 248 |
| val     |         1 | direction (PT): + satellite    |     0.4718 | -0.8889 |       0.813  | 248 |
| val     |         1 | direction (PT): + chart        |     0.504  |  0.0944 |       0.4624 | 248 |
| val     |         1 | direction (PT): + both         |     0.5161 |  0.5029 |       0.3075 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.4919 | -0.2223 |       0.588  | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.4808 | -0.3852 |       0.6499 |  52 |
| val     |         5 | direction (PT): + satellite    |     0.4808 | -0.5117 |       0.6956 |  52 |
| val     |         5 | direction (PT): + chart        |     0.4231 | -1.0857 |       0.8612 |  52 |
| val     |         5 | direction (PT): + both         |     0.5385 |  0.5317 |       0.2975 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5192 |  0.1868 |       0.4259 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.5385 |  0.0938 |       0.4626 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.5385 | -0.8565 |       0.8041 |  13 |
| val     |        20 | direction (PT): + chart        |     0.3077 | -1.3135 |       0.9055 |  13 |
| val     |        20 | direction (PT): + both         |     0.3077 | -1.3135 |       0.9055 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.6154 |  0.5934 |       0.2765 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5378 |  0.1579 |       0.4373 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.5689 |  2.0866 |       0.0185 | 225 |
| test    |         1 | direction (PT): + chart        |     0.5333 |  1.2266 |       0.11   | 225 |
| test    |         1 | direction (PT): + both         |     0.5556 |  2.2777 |       0.0114 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5733 |  1.8043 |       0.0356 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5106 |  0.7159 |       0.237  |  47 |
| test    |         5 | direction (PT): + satellite    |     0.5319 |  0.9108 |       0.1812 |  47 |
| test    |         5 | direction (PT): + chart        |     0.383  | -1.7423 |       0.9593 |  47 |
| test    |         5 | direction (PT): + both         |     0.5745 |  1.0875 |       0.1384 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4681 | -0.2887 |       0.6136 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.3636 | -0.4648 |       0.679  |  11 |
| test    |        20 | direction (PT): + satellite    |     0.2727 | -1.4552 |       0.9272 |  11 |
| test    |        20 | direction (PT): + chart        |     0.3636 | -1.0802 |       0.86   |  11 |
| test    |        20 | direction (PT): + both         |     0.6364 |  0.4648 |       0.321  |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.3636 | -0.4648 |       0.679  |  11 |
