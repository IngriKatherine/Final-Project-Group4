# Satellite x chart comparison (long memory: tdnn)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 32,899, + satellite 33,667, + chart 213,731, + both 214,499, + AIS only 33,027.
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
| val     | Base (neither) |         1 | 260 |     1.286  |    0.9244 |    0.496  |        -0.0006 |          0.0046 |
| val     | Base (neither) |         5 | 256 |     3.0064 |    2.1436 |    0.5804 |         0.0178 |          0.0116 |
| val     | Base (neither) |        20 | 241 |     3.7705 |    2.9199 |    0.722  |         0.1783 |          0.1321 |
| val     | + satellite    |         1 | 260 |     1.28   |    0.9219 |    0.5081 |         0.0088 |          0.0017 |
| val     | + satellite    |         5 | 256 |     2.9822 |    2.1305 |    0.5333 |         0.0335 |          0.0122 |
| val     | + satellite    |        20 | 241 |     3.6667 |    2.7824 |    0.7303 |         0.2229 |          0.1712 |
| val     | + chart        |         1 | 260 |     1.2986 |    0.9364 |    0.496  |        -0.0202 |          0.0037 |
| val     | + chart        |         5 | 256 |     3.0896 |    2.2197 |    0.4157 |        -0.0374 |          0.0812 |
| val     | + chart        |        20 | 241 |     4.2406 |    3.3412 |    0.5145 |        -0.0394 |          0.1853 |
| val     | + both         |         1 | 260 |     1.2842 |    0.9266 |    0.504  |         0.0022 |          0.0061 |
| val     | + both         |         5 | 256 |     3.0794 |    2.2066 |    0.4667 |        -0.0305 |          0.022  |
| val     | + both         |        20 | 241 |     4.1294 |    3.1934 |    0.5685 |         0.0144 |          0.1981 |
| val     | + AIS only     |         1 | 260 |     1.2884 |    0.9259 |    0.4919 |        -0.0043 |          0.0043 |
| val     | + AIS only     |         5 | 256 |     3.0077 |    2.1441 |    0.5686 |         0.0169 |          0.0235 |
| val     | + AIS only     |        20 | 241 |     3.7287 |    2.869  |    0.7925 |         0.1964 |          0.0935 |
| val     | Random walk    |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 | 237 |     3.6225 |    2.4468 |    0.5467 |         0.0011 |          0.0013 |
| test    | Base (neither) |         5 | 233 |     7.4772 |    5.8285 |    0.4549 |        -0.001  |          0.0083 |
| test    | Base (neither) |        20 | 218 |    15.2481 |   12.0435 |    0.3211 |        -0.0158 |          0.1089 |
| test    | + satellite    |         1 | 237 |     3.623  |    2.467  |    0.44   |         0.0008 |          0.0006 |
| test    | + satellite    |         5 | 233 |     7.4441 |    5.7771 |    0.5193 |         0.0079 |          0.1285 |
| test    | + satellite    |        20 | 218 |    15.1247 |   12.4481 |    0.4587 |         0.0006 |          0.8546 |
| test    | + chart        |         1 | 237 |     3.6302 |    2.459  |    0.5067 |        -0.0032 |          0.008  |
| test    | + chart        |         5 | 233 |     7.495  |    5.8599 |    0.5279 |        -0.0058 |          0.0206 |
| test    | + chart        |        20 | 218 |    14.9764 |   11.718  |    0.5596 |         0.0201 |          0.0089 |
| test    | + both         |         1 | 237 |     3.6258 |    2.4544 |    0.4933 |        -0.0007 |          0.0111 |
| test    | + both         |         5 | 233 |     7.5245 |    5.8772 |    0.485  |        -0.0137 |          0.0363 |
| test    | + both         |        20 | 218 |    15.0479 |   11.848  |    0.5183 |         0.0107 |          0.1034 |
| test    | + AIS only     |         1 | 237 |     3.62   |    2.4696 |    0.4933 |         0.0024 |          0.0133 |
| test    | + AIS only     |         5 | 233 |     7.5084 |    5.8792 |    0.4721 |        -0.0093 |          0.115  |
| test    | + AIS only     |        20 | 218 |    16.6917 |   14.0014 |    0.3807 |        -0.2172 |          1.7229 |
| test    | Random walk    |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 7 pairs x 3 horizons, per split)

| split   |   horizon | test                                                |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:----------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + satellite vs Base (neither) (satellite, no chart) | -1.2547 |    0.2107 |   1      |  1.7572 |       0.0394 |      0.6705 |
| val     |         1 | + chart vs Base (neither) (chart, no satellite)     |  2.0165 |    0.0448 |   0.6876 | -1.326  |       0.9076 |      1      |
| val     |         1 | + both vs Base (neither) (both together)            | -0.2524 |    0.8009 |   1      |  0.8569 |       0.1958 |      1      |
| val     |         1 | + both vs + chart (satellite given chart)           | -2.303  |    0.0221 |   0.4194 |  2.8108 |       0.0025 |      0.0519 |
| val     |         1 | + both vs + satellite (chart given satellite)       |  0.7741 |    0.4396 |   1      | -0.24   |       0.5948 |      1      |
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.8923 |    0.373  |   1      | -0.526  |       0.7005 |      1      |
| val     |         1 | + satellite vs + AIS only (image series given AIS)  | -1.8198 |    0.0699 |   0.9093 |  2.2433 |       0.0124 |      0.2487 |
| val     |         5 | + satellite vs Base (neither) (satellite, no chart) | -1.2376 |    0.217  |   1      |  1.4892 |       0.0682 |      1      |
| val     |         5 | + chart vs Base (neither) (chart, no satellite)     |  2.7313 |    0.0067 |   0.1417 | -2.2902 |       0.989  |      1      |
| val     |         5 | + both vs Base (neither) (both together)            |  2.0341 |    0.043  |   0.6876 | -1.6249 |       0.9479 |      1      |
| val     |         5 | + both vs + chart (satellite given chart)           | -0.4566 |    0.6484 |   1      |  0.8135 |       0.208  |      1      |
| val     |         5 | + both vs + satellite (chart given satellite)       |  2.2631 |    0.0245 |   0.4404 | -1.7401 |       0.9591 |      1      |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.0768 |    0.9388 |   1      |  0.338  |       0.3677 |      1      |
| val     |         5 | + satellite vs + AIS only (image series given AIS)  | -1.4381 |    0.1516 |   1      |  1.8965 |       0.0289 |      0.521  |
| val     |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.995  |    0.3207 |   1      |  1.6536 |       0.0491 |      0.7856 |
| val     |        20 | + chart vs Base (neither) (chart, no satellite)     |  2.67   |    0.0081 |   0.1621 | -1.9906 |       0.9767 |      1      |
| val     |        20 | + both vs Base (neither) (both together)            |  2.2519 |    0.0252 |   0.4404 | -1.2319 |       0.891  |      1      |
| val     |        20 | + both vs + chart (satellite given chart)           | -1.4406 |    0.151  |   1      |  2.1176 |       0.0171 |      0.325  |
| val     |        20 | + both vs + satellite (chart given satellite)       |  2.0131 |    0.0452 |   0.6876 | -1.0418 |       0.8512 |      1      |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.2958 |    0.7676 |   1      |  0.7576 |       0.2243 |      1      |
| val     |        20 | + satellite vs + AIS only (image series given AIS)  | -0.3319 |    0.7403 |   1      |  0.8599 |       0.1949 |      1      |
| test    |         1 | + satellite vs Base (neither) (satellite, no chart) |  0.0372 |    0.9703 |   1      |  0.3568 |       0.3606 |      1      |
| test    |         1 | + chart vs Base (neither) (chart, no satellite)     |  0.7523 |    0.4526 |   1      | -0.4604 |       0.6774 |      1      |
| test    |         1 | + both vs Base (neither) (both together)            |  0.4876 |    0.6263 |   1      | -0.2575 |       0.6016 |      1      |
| test    |         1 | + both vs + chart (satellite given chart)           | -0.613  |    0.5405 |   1      |  0.8281 |       0.2038 |      1      |
| test    |         1 | + both vs + satellite (chart given satellite)       |  0.2    |    0.8416 |   1      |  0.1059 |       0.4578 |      1      |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart)   | -0.1971 |    0.8439 |   1      |  0.7444 |       0.2283 |      1      |
| test    |         1 | + satellite vs + AIS only (image series given AIS)  |  0.2523 |    0.8011 |   1      |  0.0054 |       0.4978 |      1      |
| test    |         5 | + satellite vs Base (neither) (satellite, no chart) | -0.2677 |    0.7892 |   1      |  0.7703 |       0.2206 |      1      |
| test    |         5 | + chart vs Base (neither) (chart, no satellite)     |  0.3426 |    0.7322 |   1      | -0.1307 |       0.552  |      1      |
| test    |         5 | + both vs Base (neither) (both together)            |  0.9313 |    0.3527 |   1      | -0.7717 |       0.7798 |      1      |
| test    |         5 | + both vs + chart (satellite given chart)           |  0.7207 |    0.4718 |   1      | -0.5832 |       0.7201 |      1      |
| test    |         5 | + both vs + satellite (chart given satellite)       |  0.6515 |    0.5154 |   1      | -0.1342 |       0.5534 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.1908 |    0.8489 |   1      |  0.7751 |       0.2191 |      1      |
| test    |         5 | + satellite vs + AIS only (image series given AIS)  | -0.8477 |    0.3975 |   1      |  1.6142 |       0.0532 |      1      |
| test    |        20 | + satellite vs Base (neither) (satellite, no chart) | -0.1302 |    0.8965 |   1      |  0.9594 |       0.1687 |      1      |
| test    |        20 | + chart vs Base (neither) (chart, no satellite)     | -0.7973 |    0.4262 |   1      |  1.109  |       0.1337 |      1      |
| test    |        20 | + both vs Base (neither) (both together)            | -0.8094 |    0.4192 |   1      |  1.2223 |       0.1108 |      1      |
| test    |        20 | + both vs + chart (satellite given chart)           |  0.4549 |    0.6497 |   1      | -0.3139 |       0.6232 |      1      |
| test    |        20 | + both vs + satellite (chart given satellite)       | -0.0826 |    0.9343 |   1      |  0.9902 |       0.161  |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart)   |  0.9189 |    0.3592 |   1      |  0.3555 |       0.3611 |      1      |
| test    |        20 | + satellite vs + AIS only (image series given AIS)  | -1.9182 |    0.0564 |   1      |  2.5972 |       0.0047 |      0.0987 |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk |  0.1121 |    0.9108 |  0.2092 |       0.4171 |
| val     |         1 | + satellite vs random walk    | -1.675  |    0.0951 |  2.0079 |       0.0223 |
| val     |         1 | + chart vs random walk        |  2.5133 |    0.0126 | -1.8837 |       0.9702 |
| val     |         1 | + both vs random walk         | -0.288  |    0.7736 |  0.7834 |       0.2167 |
| val     |         1 | + AIS only vs random walk     |  0.8752 |    0.3823 | -0.6089 |       0.7287 |
| val     |         5 | Base (neither) vs random walk | -1.6503 |    0.1001 |  1.9386 |       0.0263 |
| val     |         5 | + satellite vs random walk    | -1.6919 |    0.0919 |  2.0079 |       0.0223 |
| val     |         5 | + chart vs random walk        |  2.4477 |    0.0151 | -1.9653 |       0.9753 |
| val     |         5 | + both vs random walk         |  1.326  |    0.186  | -0.8491 |       0.8021 |
| val     |         5 | + AIS only vs random walk     | -1.0355 |    0.3014 |  1.5387 |       0.0619 |
| val     |        20 | Base (neither) vs random walk | -2.9424 |    0.0036 |  3.7968 |       0.0001 |
| val     |        20 | + satellite vs random walk    | -2.7467 |    0.0065 |  3.1513 |       0.0008 |
| val     |        20 | + chart vs random walk        |  0.4843 |    0.6286 |  0.2485 |       0.4019 |
| val     |        20 | + both vs random walk         | -0.2031 |    0.8392 |  1.1196 |       0.1314 |
| val     |        20 | + AIS only vs random walk     | -2.4487 |    0.0151 |  3.0483 |       0.0012 |
| test    |         1 | Base (neither) vs random walk | -0.6029 |    0.5471 |  0.7037 |       0.2408 |
| test    |         1 | + satellite vs random walk    | -0.132  |    0.8951 |  0.4385 |       0.3305 |
| test    |         1 | + chart vs random walk        |  0.5354 |    0.5929 | -0.2801 |       0.6103 |
| test    |         1 | + both vs random walk         |  0.2034 |    0.839  | -0.0287 |       0.5115 |
| test    |         1 | + AIS only vs random walk     | -0.4027 |    0.6875 |  0.8759 |       0.1905 |
| test    |         5 | Base (neither) vs random walk |  0.1704 |    0.8649 | -0.0752 |       0.53   |
| test    |         5 | + satellite vs random walk    | -0.211  |    0.8331 |  0.779  |       0.218  |
| test    |         5 | + chart vs random walk        |  0.5044 |    0.6145 | -0.3183 |       0.6249 |
| test    |         5 | + both vs random walk         |  1.0039 |    0.3165 | -0.8517 |       0.8028 |
| test    |         5 | + AIS only vs random walk     |  0.1934 |    0.8468 |  0.8428 |       0.1997 |
| test    |        20 | Base (neither) vs random walk |  0.5756 |    0.5655 | -0.5028 |       0.6924 |
| test    |        20 | + satellite vs random walk    | -0.0041 |    0.9967 |  0.8963 |       0.185  |
| test    |        20 | + chart vs random walk        | -0.7341 |    0.4637 |  1.0605 |       0.1445 |
| test    |        20 | + both vs random walk         | -0.4303 |    0.6674 |  0.8787 |       0.1898 |
| test    |        20 | + AIS only vs random walk     |  0.9218 |    0.3576 |  0.4362 |       0.3313 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |       PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|---------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.496  | nan      |     nan      | 248 |
| val     |         1 | direction (PT): + satellite    |     0.5081 |   0.2222 |       0.4121 | 248 |
| val     |         1 | direction (PT): + chart        |     0.496  |  -0.1293 |       0.5515 | 248 |
| val     |         1 | direction (PT): + both         |     0.504  |   0.0994 |       0.4604 | 248 |
| val     |         1 | direction (PT): + AIS only     |     0.4919 |  -0.2488 |       0.5982 | 248 |
| val     |         5 | direction (PT): Base (neither) |     0.5385 |   0.4986 |       0.309  |  52 |
| val     |         5 | direction (PT): + satellite    |     0.4231 |  -1.2983 |       0.9029 |  52 |
| val     |         5 | direction (PT): + chart        |     0.4423 |  -0.8073 |       0.7902 |  52 |
| val     |         5 | direction (PT): + both         |     0.4808 |  -0.3273 |       0.6283 |  52 |
| val     |         5 | direction (PT): + AIS only     |     0.5    |  -0.1618 |       0.5643 |  52 |
| val     |        20 | direction (PT): Base (neither) |     0.5385 |  -0.2167 |       0.5858 |  13 |
| val     |        20 | direction (PT): + satellite    |     0.6154 |   0.5934 |       0.2765 |  13 |
| val     |        20 | direction (PT): + chart        |     0.3077 |  -1.3135 |       0.9055 |  13 |
| val     |        20 | direction (PT): + both         |     0.3846 |  -1.1258 |       0.8699 |  13 |
| val     |        20 | direction (PT): + AIS only     |     0.6923 |   1.1917 |       0.1167 |  13 |
| test    |         1 | direction (PT): Base (neither) |     0.5467 |   0.2333 |       0.4078 | 225 |
| test    |         1 | direction (PT): + satellite    |     0.44   |  -1.315  |       0.9058 | 225 |
| test    |         1 | direction (PT): + chart        |     0.5067 |  -0.0693 |       0.5276 | 225 |
| test    |         1 | direction (PT): + both         |     0.4933 |  -0.3343 |       0.6309 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.4933 |   1.0042 |       0.1576 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.5106 |   0.9238 |       0.1778 |  47 |
| test    |         5 | direction (PT): + satellite    |     0.5532 |   1.6014 |       0.0546 |  47 |
| test    |         5 | direction (PT): + chart        |     0.4681 |  -0.5888 |       0.722  |  47 |
| test    |         5 | direction (PT): + both         |     0.5319 |   0.4932 |       0.3109 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4681 | nan      |     nan      |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.3636 | nan      |     nan      |  11 |
| test    |        20 | direction (PT): + satellite    |     0.4545 |   0.8315 |       0.2028 |  11 |
| test    |        20 | direction (PT): + chart        |     0.2727 |  -1.5603 |       0.9407 |  11 |
| test    |        20 | direction (PT): + both         |     0.4545 |   0.1342 |       0.4466 |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.3636 | nan      |     nan      |  11 |
