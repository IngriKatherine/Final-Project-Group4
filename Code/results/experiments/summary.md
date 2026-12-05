Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Reference (no chart) 65,155, + OHLCV numbers 65,667, TDNN long memory 33,667.
Choose on validation (2025). The test year 2026 was already seen in earlier project work.

| split   | model                |   horizon |   n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |   seed_rmse_std |
|:--------|:---------------------|----------:|----:|-----------:|----------:|----------:|---------------:|----------------:|
| val     | Reference (no chart) |         1 | 260 |     1.2825 |    0.9219 |    0.5242 |         0.0048 |          0.0011 |
| val     | Reference (no chart) |         5 | 256 |     3.0257 |    2.157  |    0.5569 |         0.0051 |          0.0093 |
| val     | Reference (no chart) |        20 | 241 |     4.1385 |    3.2415 |    0.6141 |         0.0101 |          0.0254 |
| val     | + OHLCV numbers      |         1 | 260 |     1.2836 |    0.9226 |    0.5484 |         0.0031 |          0.0023 |
| val     | + OHLCV numbers      |         5 | 256 |     3.0255 |    2.1647 |    0.5765 |         0.0052 |          0.0195 |
| val     | + OHLCV numbers      |        20 | 241 |     4.1514 |    3.2733 |    0.6141 |         0.0039 |          0.0958 |
| val     | TDNN long memory     |         1 | 260 |     1.28   |    0.9219 |    0.5081 |         0.0088 |          0.0017 |
| val     | TDNN long memory     |         5 | 256 |     2.9822 |    2.1305 |    0.5333 |         0.0335 |          0.0122 |
| val     | TDNN long memory     |        20 | 241 |     3.6667 |    2.7824 |    0.7303 |         0.2229 |          0.1712 |
| val     | Random walk          |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk          |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk          |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Reference (no chart) |         1 | 237 |     3.6224 |    2.4491 |    0.5022 |         0.0011 |          0.0018 |
| test    | Reference (no chart) |         5 | 233 |     7.4673 |    5.8359 |    0.5021 |         0.0017 |          0.0103 |
| test    | Reference (no chart) |        20 | 218 |    14.9214 |   11.7705 |    0.5275 |         0.0273 |          0.1572 |
| test    | + OHLCV numbers      |         1 | 237 |     3.628  |    2.4483 |    0.5067 |        -0.002  |          0.0025 |
| test    | + OHLCV numbers      |         5 | 233 |     7.4699 |    5.8219 |    0.4807 |         0.001  |          0.01   |
| test    | + OHLCV numbers      |        20 | 218 |    15.0878 |   11.8971 |    0.578  |         0.0055 |          0.0303 |
| test    | TDNN long memory     |         1 | 237 |     3.623  |    2.467  |    0.44   |         0.0008 |          0.0006 |
| test    | TDNN long memory     |         5 | 233 |     7.4441 |    5.7771 |    0.5193 |         0.0079 |          0.1285 |
| test    | TDNN long memory     |        20 | 218 |    15.1247 |   12.4481 |    0.4587 |         0.0006 |          0.8546 |
| test    | Random walk          |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk          |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk          |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

| split   |   horizon | test                                |      DM |   p_value |   p_holm |       CW |   CW_p_value |
|:--------|----------:|:------------------------------------|--------:|----------:|---------:|---------:|-------------:|
| val     |         1 | Reference (no chart) vs random walk | -0.8445 |    0.3992 | nan      |   1.1111 |       0.1333 |
| val     |         1 | + OHLCV numbers vs reference        |  0.5047 |    0.6142 |   1      |  -0.2473 |       0.5977 |
| val     |         1 | + OHLCV numbers vs random walk      | -0.715  |    0.4753 | nan      |   0.9112 |       0.1811 |
| val     |         1 | TDNN long memory vs reference       | -0.6247 |    0.5327 |   1      | nan      |     nan      |
| val     |         1 | TDNN long memory vs random walk     | -1.675  |    0.0951 | nan      |   2.0079 |       0.0223 |
| val     |         5 | Reference (no chart) vs random walk | -0.4053 |    0.6856 | nan      |   0.7099 |       0.2389 |
| val     |         5 | + OHLCV numbers vs reference        | -0.0212 |    0.9831 |   1      |   0.2548 |       0.3994 |
| val     |         5 | + OHLCV numbers vs random walk      | -0.3605 |    0.7188 | nan      |   0.6657 |       0.2528 |
| val     |         5 | TDNN long memory vs reference       | -1.2336 |    0.2185 |   1      | nan      |     nan      |
| val     |         5 | TDNN long memory vs random walk     | -1.6919 |    0.0919 | nan      |   2.0079 |       0.0223 |
| val     |        20 | Reference (no chart) vs random walk | -0.2341 |    0.8151 | nan      |   0.8907 |       0.1865 |
| val     |        20 | + OHLCV numbers vs reference        |  0.1223 |    0.9028 |   1      |   0.132  |       0.4475 |
| val     |        20 | + OHLCV numbers vs random walk      | -0.1154 |    0.9082 | nan      |   0.7847 |       0.2163 |
| val     |        20 | TDNN long memory vs reference       | -3.022  |    0.0028 |   0.0167 | nan      |     nan      |
| val     |        20 | TDNN long memory vs random walk     | -2.7467 |    0.0065 | nan      |   3.1513 |       0.0008 |
| test    |         1 | Reference (no chart) vs random walk | -0.6474 |    0.518  | nan      |   0.7421 |       0.229  |
| test    |         1 | + OHLCV numbers vs reference        |  0.9201 |    0.3585 |   1      |  -0.7724 |       0.7801 |
| test    |         1 | + OHLCV numbers vs random walk      |  0.465  |    0.6424 | nan      |  -0.2826 |       0.6113 |
| test    |         1 | TDNN long memory vs reference       |  0.044  |    0.9649 |   1      | nan      |     nan      |
| test    |         1 | TDNN long memory vs random walk     | -0.132  |    0.8951 | nan      |   0.4385 |       0.3305 |
| test    |         5 | Reference (no chart) vs random walk | -0.1557 |    0.8764 | nan      |   0.3073 |       0.3793 |
| test    |         5 | + OHLCV numbers vs reference        |  0.0977 |    0.9222 |   1      |   0.0708 |       0.4718 |
| test    |         5 | + OHLCV numbers vs random walk      | -0.1336 |    0.8938 | nan      |   0.2534 |       0.4    |
| test    |         5 | TDNN long memory vs reference       | -0.1363 |    0.8917 |   1      | nan      |     nan      |
| test    |         5 | TDNN long memory vs random walk     | -0.211  |    0.8331 | nan      |   0.779  |       0.218  |
| test    |        20 | Reference (no chart) vs random walk | -1.0856 |    0.2789 | nan      |   1.3775 |       0.0842 |
| test    |        20 | + OHLCV numbers vs reference        |  0.8827 |    0.3784 |   1      |  -0.7442 |       0.7716 |
| test    |        20 | + OHLCV numbers vs random walk      | -0.3211 |    0.7484 | nan      |   0.7495 |       0.2268 |
| test    |        20 | TDNN long memory vs reference       |  0.2209 |    0.8254 |   1      | nan      |     nan      |
| test    |        20 | TDNN long memory vs random walk     | -0.0041 |    0.9967 | nan      |   0.8963 |       0.185  |

| split   |   horizon | test                                 |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Reference (no chart) |     0.5242 |  1.2936 |       0.0979 | 248 |
| val     |         1 | direction (PT): + OHLCV numbers      |     0.5484 |  1.5224 |       0.064  | 248 |
| val     |         1 | direction (PT): TDNN long memory     |     0.5081 |  0.2222 |       0.4121 | 248 |
| val     |         5 | direction (PT): Reference (no chart) |     0.4808 | -0.5117 |       0.6956 |  52 |
| val     |         5 | direction (PT): + OHLCV numbers      |     0.5    | -0.3    |       0.6179 |  52 |
| val     |         5 | direction (PT): TDNN long memory     |     0.4231 | -1.2983 |       0.9029 |  52 |
| val     |        20 | direction (PT): Reference (no chart) |     0.5385 | -0.2167 |       0.5858 |  13 |
| val     |        20 | direction (PT): + OHLCV numbers      |     0.6923 |  1.3135 |       0.0945 |  13 |
| val     |        20 | direction (PT): TDNN long memory     |     0.6154 |  0.5934 |       0.2765 |  13 |
| test    |         1 | direction (PT): Reference (no chart) |     0.5022 | -0.4719 |       0.6815 | 225 |
| test    |         1 | direction (PT): + OHLCV numbers      |     0.5067 | -1.6241 |       0.9478 | 225 |
| test    |         1 | direction (PT): TDNN long memory     |     0.44   | -1.315  |       0.9058 | 225 |
| test    |         5 | direction (PT): Reference (no chart) |     0.5319 |  0.2007 |       0.4204 |  47 |
| test    |         5 | direction (PT): + OHLCV numbers      |     0.5106 |  0.1383 |       0.445  |  47 |
| test    |         5 | direction (PT): TDNN long memory     |     0.5532 |  1.6014 |       0.0546 |  47 |
| test    |        20 | direction (PT): Reference (no chart) |     0.6364 |  1.0802 |       0.14   |  11 |
| test    |        20 | direction (PT): + OHLCV numbers      |     0.6364 |  0.7454 |       0.228  |  11 |
| test    |        20 | direction (PT): TDNN long memory     |     0.4545 |  0.8315 |       0.2028 |  11 |
