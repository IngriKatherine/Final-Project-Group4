# Satellite x chart comparison (long memory: tdnn)

Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: Base (neither) 32,899, + AIS only 33,027.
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
| val     | Base (neither) |         1 | 1042 |     1.9246 |    1.3499 |    0.495  |         0.0013 |          0.0005 |
| val     | Base (neither) |         5 | 1038 |     4.2191 |    3.0154 |    0.5072 |         0.0024 |          0.0077 |
| val     | Base (neither) |        20 | 1023 |     6.6525 |    5.0323 |    0.5714 |         0.0149 |          0.0662 |
| val     | + AIS only     |         1 | 1042 |     1.9267 |    1.3513 |    0.5131 |        -0.0009 |          0.0019 |
| val     | + AIS only     |         5 | 1038 |     4.2088 |    3.0095 |    0.5362 |         0.0073 |          0.0115 |
| val     | + AIS only     |        20 | 1023 |     6.6908 |    5.0929 |    0.5088 |         0.0035 |          0.0997 |
| val     | Random walk    |         1 | 1042 |     1.9259 |    1.3481 |  nan      |         0      |        nan      |
| val     | Random walk    |         5 | 1038 |     4.2242 |    3.0161 |  nan      |         0      |        nan      |
| val     | Random walk    |        20 | 1023 |     6.7026 |    5.0922 |  nan      |         0      |        nan      |
| test    | Base (neither) |         1 |  237 |     3.6269 |    2.4533 |    0.4756 |        -0.0014 |          0.0096 |
| test    | Base (neither) |         5 |  233 |     7.5107 |    5.8649 |    0.412  |        -0.01   |          0.0769 |
| test    | Base (neither) |        20 |  218 |    15.5454 |   12.1918 |    0.3945 |        -0.0558 |          0.8741 |
| test    | + AIS only     |         1 |  237 |     3.6342 |    2.4515 |    0.5111 |        -0.0054 |          0.0157 |
| test    | + AIS only     |         5 |  233 |     7.5841 |    5.9137 |    0.4549 |        -0.0298 |          0.1815 |
| test    | + AIS only     |        20 |  218 |    16.0679 |   12.4857 |    0.3945 |        -0.128  |          0.8658 |
| test    | Random walk    |         1 |  237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk    |         5 |  233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk    |        20 |  218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

## Primary tests (Holm over 1 pairs x 3 horizons, per split)

| split   |   horizon | test                                              |      DM |   p_value |   p_holm |      CW |   CW_p_value |   CW_p_holm |
|:--------|----------:|:--------------------------------------------------|--------:|----------:|---------:|--------:|-------------:|------------:|
| val     |         1 | + AIS only vs Base (neither) (AIS only, no chart) |  0.8419 |    0.4    |        1 | -0.4008 |       0.6557 |      0.977  |
| val     |         5 | + AIS only vs Base (neither) (AIS only, no chart) | -0.788  |    0.4309 |        1 |  1.339  |       0.0903 |      0.2708 |
| val     |        20 | + AIS only vs Base (neither) (AIS only, no chart) |  0.6935 |    0.4881 |        1 |  0.0288 |       0.4885 |      0.977  |
| test    |         1 | + AIS only vs Base (neither) (AIS only, no chart) |  0.6541 |    0.5137 |        1 | -0.2935 |       0.6154 |      1      |
| test    |         5 | + AIS only vs Base (neither) (AIS only, no chart) |  0.9064 |    0.3657 |        1 | -0.5203 |       0.6986 |      1      |
| test    |        20 | + AIS only vs Base (neither) (AIS only, no chart) |  0.7936 |    0.4283 |        1 | -0.6223 |       0.7331 |      1      |

## Each version vs the random walk

| split   |   horizon | test                          |      DM |   p_value |      CW |   CW_p_value |
|:--------|----------:|:------------------------------|--------:|----------:|--------:|-------------:|
| val     |         1 | Base (neither) vs random walk | -0.8233 |    0.4105 |  1.1514 |       0.1248 |
| val     |         1 | + AIS only vs random walk     |  0.4845 |    0.6281 | -0.127  |       0.5505 |
| val     |         5 | Base (neither) vs random walk | -0.7813 |    0.4348 |  1.1308 |       0.1291 |
| val     |         5 | + AIS only vs random walk     | -1.4438 |    0.1491 |  1.9761 |       0.0241 |
| val     |        20 | Base (neither) vs random walk | -1.383  |    0.167  |  1.7215 |       0.0426 |
| val     |        20 | + AIS only vs random walk     | -0.2826 |    0.7776 |  0.7911 |       0.2144 |
| test    |         1 | Base (neither) vs random walk |  0.588  |    0.5571 | -0.4491 |       0.6733 |
| test    |         1 | + AIS only vs random walk     |  0.8031 |    0.4227 | -0.465  |       0.6791 |
| test    |         5 | Base (neither) vs random walk |  1.6186 |    0.1069 | -1.5412 |       0.9384 |
| test    |         5 | + AIS only vs random walk     |  1.3139 |    0.1902 | -0.927  |       0.823  |
| test    |        20 | Base (neither) vs random walk |  1.0748 |    0.2837 | -1.0928 |       0.8628 |
| test    |        20 | + AIS only vs random walk     |  1.7113 |    0.0885 | -1.5931 |       0.9444 |

## Direction (Pesaran-Timmermann, non-overlapping origins)

| split   |   horizon | test                           |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:-------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Base (neither) |     0.495  |  0.6877 |       0.2458 | 994 |
| val     |         1 | direction (PT): + AIS only     |     0.5131 |  0.8008 |       0.2116 | 994 |
| val     |         5 | direction (PT): Base (neither) |     0.5288 |  0.2328 |       0.4079 | 208 |
| val     |         5 | direction (PT): + AIS only     |     0.5337 |  0.6797 |       0.2483 | 208 |
| val     |        20 | direction (PT): Base (neither) |     0.5882 |  1.0386 |       0.1495 |  51 |
| val     |        20 | direction (PT): + AIS only     |     0.4706 | -0.8489 |       0.802  |  51 |
| test    |         1 | direction (PT): Base (neither) |     0.4756 | -0.5493 |       0.7086 | 225 |
| test    |         1 | direction (PT): + AIS only     |     0.5111 | -0.8494 |       0.8022 | 225 |
| test    |         5 | direction (PT): Base (neither) |     0.4043 | -1.3206 |       0.9067 |  47 |
| test    |         5 | direction (PT): + AIS only     |     0.4468 | -1.2136 |       0.8875 |  47 |
| test    |        20 | direction (PT): Base (neither) |     0.2727 | -1.9877 |       0.9766 |  11 |
| test    |        20 | direction (PT): + AIS only     |     0.3636 | -1.0802 |       0.86   |  11 |
