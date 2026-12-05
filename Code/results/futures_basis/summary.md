# Futures-basis models vs the main model and the random walk

Same data (Data/processed/levels.csv), split (train to 2024, validation 2025, test 2026), horizons and USD performance indices as the main model. Ridge alpha and LSTM best epoch were chosen on validation, as the main model's best epoch. Main model: results/chart_ablation forecasts, 3 seeds averaged. LSTMs: seeds [0, 1, 2], averaged. 2025 and 2026 were already seen in earlier project work: these are consistency checks, not untouched tests.

| split   | model                                     |   horizon |   n |   rmse_usd |   mae_usd |   dir_acc |   rmse_gain_pct |   R2_oos_vs_RW |
|:--------|:------------------------------------------|----------:|----:|-----------:|----------:|----------:|----------------:|---------------:|
| val     | Random walk                               |         1 | 260 |     1.2856 |    0.9226 |  nan      |          0      |         0      |
| val     | Main model, no chart (team)               |         1 | 260 |     1.2825 |    0.9219 |    0.5242 |          0.2409 |         0.0048 |
| val     | Main model, with chart (team)             |         1 | 260 |     1.2958 |    0.9359 |    0.4798 |         -0.79   |        -0.0159 |
| val     | Futures price as forecast                 |         1 | 260 |     1.4746 |    1.0996 |    0.504  |        -14.6944 |        -0.3155 |
| val     | Basis ridge (proposed)                    |         1 | 260 |     1.2853 |    0.9244 |    0.504  |          0.0248 |         0.0005 |
| val     | Smoothed-basis ridge (sensitivity)        |         1 | 260 |     1.29   |    0.9283 |    0.504  |         -0.3388 |        -0.0068 |
| val     | LSTM, returns only (control)              |         1 | 260 |     1.2871 |    0.9256 |    0.5    |         -0.1172 |        -0.0023 |
| val     | Economic LSTM, returns + basis (proposed) |         1 | 260 |     1.2951 |    0.935  |    0.5081 |         -0.7381 |        -0.0148 |
| val     | Random walk                               |         5 | 256 |     3.0334 |    2.1665 |  nan      |          0      |         0      |
| val     | Main model, no chart (team)               |         5 | 256 |     3.0257 |    2.157  |    0.5569 |          0.2546 |         0.0051 |
| val     | Main model, with chart (team)             |         5 | 256 |     3.0653 |    2.2113 |    0.4784 |         -1.0493 |        -0.0211 |
| val     | Futures price as forecast                 |         5 | 256 |     3.0868 |    2.2057 |    0.5608 |         -1.7588 |        -0.0355 |
| val     | Basis ridge (proposed)                    |         5 | 256 |     3.0368 |    2.1535 |    0.5569 |         -0.1125 |        -0.0023 |
| val     | Smoothed-basis ridge (sensitivity)        |         5 | 256 |     3.0647 |    2.1814 |    0.5529 |         -1.0318 |        -0.0207 |
| val     | LSTM, returns only (control)              |         5 | 256 |     3.0327 |    2.157  |    0.5569 |          0.0247 |         0.0005 |
| val     | Economic LSTM, returns + basis (proposed) |         5 | 256 |     3.0632 |    2.179  |    0.5686 |         -0.9817 |        -0.0197 |
| val     | Random walk                               |        20 | 241 |     4.1595 |    3.2715 |  nan      |          0      |         0      |
| val     | Main model, no chart (team)               |        20 | 241 |     4.1385 |    3.2415 |    0.6141 |          0.5046 |         0.0101 |
| val     | Main model, with chart (team)             |        20 | 241 |     4.2624 |    3.3919 |    0.4772 |         -2.4735 |        -0.0501 |
| val     | Futures price as forecast                 |        20 | 241 |     4.1141 |    3.1395 |    0.6888 |          1.092  |         0.0217 |
| val     | Basis ridge (proposed)                    |        20 | 241 |     4.1248 |    3.1886 |    0.6846 |          0.8338 |         0.0166 |
| val     | Smoothed-basis ridge (sensitivity)        |        20 | 241 |     4.1348 |    3.1505 |    0.6971 |          0.5947 |         0.0119 |
| val     | LSTM, returns only (control)              |        20 | 241 |     4.0031 |    3.0765 |    0.6805 |          3.7615 |         0.0738 |
| val     | Economic LSTM, returns + basis (proposed) |        20 | 241 |     3.8941 |    2.9503 |    0.6971 |          6.3815 |         0.1236 |
| test    | Random walk                               |         1 | 237 |     3.6244 |    2.4479 |  nan      |          0      |         0      |
| test    | Main model, no chart (team)               |         1 | 237 |     3.6224 |    2.4491 |    0.5022 |          0.0549 |         0.0011 |
| test    | Main model, with chart (team)             |         1 | 237 |     3.6311 |    2.4747 |    0.4622 |         -0.1832 |        -0.0037 |
| test    | Futures price as forecast                 |         1 | 237 |     4.4477 |    3.3004 |    0.5111 |        -22.7152 |        -0.5059 |
| test    | Basis ridge (proposed)                    |         1 | 237 |     3.6193 |    2.46   |    0.5111 |          0.1424 |         0.0028 |
| test    | Smoothed-basis ridge (sensitivity)        |         1 | 237 |     3.6267 |    2.4895 |    0.52   |         -0.0621 |        -0.0012 |
| test    | LSTM, returns only (control)              |         1 | 237 |     3.6342 |    2.4522 |    0.52   |         -0.2688 |        -0.0054 |
| test    | Economic LSTM, returns + basis (proposed) |         1 | 237 |     3.6152 |    2.4723 |    0.4978 |          0.2531 |         0.0051 |
| test    | Random walk                               |         5 | 233 |     7.4735 |    5.8249 |  nan      |          0      |         0      |
| test    | Main model, no chart (team)               |         5 | 233 |     7.4673 |    5.8359 |    0.5021 |          0.0839 |         0.0017 |
| test    | Main model, with chart (team)             |         5 | 233 |     7.51   |    5.8438 |    0.5622 |         -0.4886 |        -0.0098 |
| test    | Futures price as forecast                 |         5 | 233 |     7.625  |    5.8859 |    0.5622 |         -2.0263 |        -0.0409 |
| test    | Basis ridge (proposed)                    |         5 | 233 |     7.4134 |    5.7537 |    0.5708 |          0.8039 |         0.016  |
| test    | Smoothed-basis ridge (sensitivity)        |         5 | 233 |     7.4456 |    5.7222 |    0.5622 |          0.3742 |         0.0075 |
| test    | LSTM, returns only (control)              |         5 | 233 |     7.5633 |    5.9088 |    0.4635 |         -1.2016 |        -0.0242 |
| test    | Economic LSTM, returns + basis (proposed) |         5 | 233 |     7.4296 |    5.7874 |    0.4979 |          0.5876 |         0.0117 |
| test    | Random walk                               |        20 | 218 |    15.1291 |   11.8579 |  nan      |          0      |         0      |
| test    | Main model, no chart (team)               |        20 | 218 |    14.9214 |   11.7705 |    0.5275 |          1.3724 |         0.0273 |
| test    | Main model, with chart (team)             |        20 | 218 |    15.0225 |   11.7207 |    0.6193 |          0.7043 |         0.014  |
| test    | Futures price as forecast                 |        20 | 218 |    14.6019 |   11.6264 |    0.5183 |          3.4846 |         0.0685 |
| test    | Basis ridge (proposed)                    |        20 | 218 |    14.725  |   11.6185 |    0.5275 |          2.6709 |         0.0527 |
| test    | Smoothed-basis ridge (sensitivity)        |        20 | 218 |    14.4784 |   11.4803 |    0.5367 |          4.3008 |         0.0842 |
| test    | LSTM, returns only (control)              |        20 | 218 |    15.8393 |   12.7694 |    0.3578 |         -4.6945 |        -0.0961 |
| test    | Economic LSTM, returns + basis (proposed) |        20 | 218 |    14.9889 |   12.0052 |    0.5229 |          0.9262 |         0.0184 |

Clark-West vs the random walk (one-sided; Holm over the 6 tests of the proposed models per split) and Diebold-Mariano pairs (two-sided; negative DM = first model more accurate):

| split   |   horizon | test                               |       CW |   CW_p_value |       DM |   DM_p_value |   CW_p_holm |
|:--------|----------:|:-----------------------------------|---------:|-------------:|---------:|-------------:|------------:|
| val     |         1 | CW: ridge_basis vs random_walk     |   0.4468 |       0.3275 | nan      |     nan      |      1      |
| val     |         1 | CW: lstm_basis vs random_walk      |   0.0969 |       0.4614 | nan      |     nan      |      1      |
| val     |         1 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |   0.83   |       0.4073 |    nan      |
| val     |         1 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |   1.3501 |       0.1782 |    nan      |
| val     |         1 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |   1.047  |       0.2961 |    nan      |
| val     |         1 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |   1.205  |       0.2293 |    nan      |
| val     |         1 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |   0.9867 |       0.3247 |    nan      |
| val     |         5 | CW: ridge_basis vs random_walk     |   0.4731 |       0.3181 | nan      |     nan      |      1      |
| val     |         5 | CW: lstm_basis vs random_walk      |   0.3749 |       0.3539 | nan      |     nan      |      1      |
| val     |         5 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |   0.5594 |       0.5764 |    nan      |
| val     |         5 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |   0.7604 |       0.4477 |    nan      |
| val     |         5 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |   0.3749 |       0.7081 |    nan      |
| val     |         5 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |   0.6421 |       0.5214 |    nan      |
| val     |         5 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |   1.0978 |       0.2733 |    nan      |
| val     |        20 | CW: ridge_basis vs random_walk     |   0.5666 |       0.2855 | nan      |     nan      |      1      |
| val     |        20 | CW: lstm_basis vs random_walk      |   2.1861 |       0.0144 | nan      |     nan      |      0.0864 |
| val     |        20 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |  -0.6239 |       0.5333 |    nan      |
| val     |        20 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |  -0.7784 |       0.4371 |    nan      |
| val     |        20 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |  -0.1282 |       0.8981 |    nan      |
| val     |        20 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |  -0.9627 |       0.3367 |    nan      |
| val     |        20 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |   0.0974 |       0.9225 |    nan      |
| test    |         1 | CW: ridge_basis vs random_walk     |   0.9511 |       0.1708 | nan      |     nan      |      0.5454 |
| test    |         1 | CW: lstm_basis vs random_walk      |   1.0969 |       0.1363 | nan      |     nan      |      0.5454 |
| test    |         1 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |  -0.6081 |       0.5437 |    nan      |
| test    |         1 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |  -0.3444 |       0.7309 |    nan      |
| test    |         1 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |  -0.2462 |       0.8058 |    nan      |
| test    |         1 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |  -0.367  |       0.7139 |    nan      |
| test    |         1 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |   0.4015 |       0.6884 |    nan      |
| test    |         5 | CW: ridge_basis vs random_walk     |   1.3092 |       0.0952 | nan      |     nan      |      0.4858 |
| test    |         5 | CW: lstm_basis vs random_walk      |   0.9282 |       0.1766 | nan      |     nan      |      0.5454 |
| test    |         5 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |  -0.7417 |       0.459  |    nan      |
| test    |         5 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |  -0.2918 |       0.7707 |    nan      |
| test    |         5 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |  -0.3179 |       0.7509 |    nan      |
| test    |         5 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |   0.2295 |       0.8187 |    nan      |
| test    |         5 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |   0.2656 |       0.7908 |    nan      |
| test    |        20 | CW: ridge_basis vs random_walk     |   1.3986 |       0.081  | nan      |     nan      |      0.4858 |
| test    |        20 | CW: lstm_basis vs random_walk      |   0.6947 |       0.2436 | nan      |     nan      |      0.5454 |
| test    |        20 | DM: lstm_basis vs lstm_returns     | nan      |     nan      |  -1.3487 |       0.1788 |    nan      |
| test    |        20 | DM: lstm_basis vs main_no_chart    | nan      |     nan      |   0.2846 |       0.7762 |    nan      |
| test    |        20 | DM: ridge_basis vs main_no_chart   | nan      |     nan      |  -0.853  |       0.3946 |    nan      |
| test    |        20 | DM: lstm_basis vs ridge_basis      | nan      |     nan      |   1.6064 |       0.1096 |    nan      |
| test    |        20 | DM: ridge_basis_ma5 vs ridge_basis | nan      |     nan      |  -0.9339 |       0.3514 |    nan      |
