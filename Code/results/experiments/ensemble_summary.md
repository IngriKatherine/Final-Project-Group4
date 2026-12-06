Equal-weight combinations fixed in advance; seeds [0, 1, 2]. Designed after the experiments.py test results were seen: an exploratory check, not an untouched test.

| split   |   horizon | model                   |   n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |
|:--------|----------:|:------------------------|----:|-----------:|----------:|----------:|---------------:|
| val     |         1 | LSTM                    | 260 |     1.2825 |    0.9219 |    0.5242 |         0.0048 |
| val     |         1 | TDNN                    | 260 |     1.28   |    0.9219 |    0.5081 |         0.0088 |
| val     |         1 | LSTM + TDNN             | 260 |     1.2809 |    0.9215 |    0.5161 |         0.0073 |
| val     |         1 | LSTM + TDNN, half to RW | 260 |     1.2831 |    0.9219 |    0.5161 |         0.0039 |
| val     |         1 | Random walk             | 260 |     1.2856 |    0.9226 |  nan      |         0      |
| val     |         5 | LSTM                    | 256 |     3.0257 |    2.157  |    0.5569 |         0.0051 |
| val     |         5 | TDNN                    | 256 |     2.9822 |    2.1305 |    0.5333 |         0.0335 |
| val     |         5 | LSTM + TDNN             | 256 |     3.0008 |    2.1424 |    0.5765 |         0.0214 |
| val     |         5 | LSTM + TDNN, half to RW | 256 |     3.016  |    2.1545 |    0.5765 |         0.0115 |
| val     |         5 | Random walk             | 256 |     3.0334 |    2.1665 |  nan      |         0      |
| val     |        20 | LSTM                    | 241 |     4.1385 |    3.2415 |    0.6141 |         0.0101 |
| val     |        20 | TDNN                    | 241 |     3.6667 |    2.7824 |    0.7303 |         0.2229 |
| val     |        20 | LSTM + TDNN             | 241 |     3.8733 |    2.9928 |    0.722  |         0.1329 |
| val     |        20 | LSTM + TDNN, half to RW | 241 |     4      |    3.1224 |    0.722  |         0.0752 |
| val     |        20 | Random walk             | 241 |     4.1595 |    3.2715 |  nan      |         0      |
| test    |         1 | LSTM                    | 237 |     3.6224 |    2.4491 |    0.5022 |         0.0011 |
| test    |         1 | TDNN                    | 237 |     3.623  |    2.467  |    0.44   |         0.0008 |
| test    |         1 | LSTM + TDNN             | 237 |     3.6216 |    2.4559 |    0.4444 |         0.0016 |
| test    |         1 | LSTM + TDNN, half to RW | 237 |     3.6228 |    2.4516 |    0.4444 |         0.0009 |
| test    |         1 | Random walk             | 237 |     3.6244 |    2.4479 |  nan      |         0      |
| test    |         5 | LSTM                    | 233 |     7.4673 |    5.8359 |    0.5021 |         0.0017 |
| test    |         5 | TDNN                    | 233 |     7.4441 |    5.7771 |    0.5193 |         0.0079 |
| test    |         5 | LSTM + TDNN             | 233 |     7.4285 |    5.789  |    0.5193 |         0.012  |
| test    |         5 | LSTM + TDNN, half to RW | 233 |     7.4472 |    5.8034 |    0.5193 |         0.007  |
| test    |         5 | Random walk             | 233 |     7.4735 |    5.8249 |  nan      |         0      |
| test    |        20 | LSTM                    | 218 |    14.9214 |   11.7705 |    0.5275 |         0.0273 |
| test    |        20 | TDNN                    | 218 |    15.1247 |   12.4481 |    0.4587 |         0.0006 |
| test    |        20 | LSTM + TDNN             | 218 |    14.8101 |   11.8815 |    0.4404 |         0.0417 |
| test    |        20 | LSTM + TDNN, half to RW | 218 |    14.8993 |   11.8454 |    0.4404 |         0.0301 |
| test    |        20 | Random walk             | 218 |    15.1291 |   11.8579 |  nan      |         0      |

| split   |   horizon | test                                   |      DM |   p_value |   p_holm |       CW |   CW_p_value |
|:--------|----------:|:---------------------------------------|--------:|----------:|---------:|---------:|-------------:|
| val     |         1 | TDNN vs LSTM                           | -0.6247 |    0.5327 |   1      | nan      |     nan      |
| val     |         1 | LSTM + TDNN vs LSTM                    | -0.7781 |    0.4372 |   1      | nan      |     nan      |
| val     |         1 | LSTM + TDNN, half to RW vs LSTM        |  0.2199 |    0.8261 |   1      | nan      |     nan      |
| val     |         1 | LSTM vs random walk                    | -0.8445 |    0.3992 | nan      |   1.1111 |       0.1333 |
| val     |         1 | TDNN vs random walk                    | -1.675  |    0.0951 | nan      |   2.0079 |       0.0223 |
| val     |         1 | LSTM + TDNN vs random walk             | -1.6318 |    0.1039 | nan      |   1.8859 |       0.0297 |
| val     |         1 | LSTM + TDNN, half to RW vs random walk | -1.7571 |    0.0801 | nan      |   1.8858 |       0.0297 |
| val     |         5 | TDNN vs LSTM                           | -1.2336 |    0.2185 |   1      | nan      |     nan      |
| val     |         5 | LSTM + TDNN vs LSTM                    | -1.3875 |    0.1665 |   0.9991 | nan      |     nan      |
| val     |         5 | LSTM + TDNN, half to RW vs LSTM        | -0.599  |    0.5497 |   1      | nan      |     nan      |
| val     |         5 | LSTM vs random walk                    | -0.4053 |    0.6856 | nan      |   0.7099 |       0.2389 |
| val     |         5 | TDNN vs random walk                    | -1.6919 |    0.0919 | nan      |   2.0079 |       0.0223 |
| val     |         5 | LSTM + TDNN vs random walk             | -1.7801 |    0.0763 | nan      |   2.0641 |       0.0195 |
| val     |         5 | LSTM + TDNN, half to RW vs random walk | -1.903  |    0.0582 | nan      |   2.0626 |       0.0196 |
| val     |        20 | TDNN vs LSTM                           | -3.022  |    0.0028 |   0.0223 | nan      |     nan      |
| val     |        20 | LSTM + TDNN vs LSTM                    | -3.1282 |    0.002  |   0.0178 | nan      |     nan      |
| val     |        20 | LSTM + TDNN, half to RW vs LSTM        | -2.2188 |    0.0274 |   0.1921 | nan      |     nan      |
| val     |        20 | LSTM vs random walk                    | -0.2341 |    0.8151 | nan      |   0.8907 |       0.1865 |
| val     |        20 | TDNN vs random walk                    | -2.7467 |    0.0065 | nan      |   3.1513 |       0.0008 |
| val     |        20 | LSTM + TDNN vs random walk             | -2.2686 |    0.0242 | nan      |   2.7711 |       0.0028 |
| val     |        20 | LSTM + TDNN, half to RW vs random walk | -2.4166 |    0.0164 | nan      |   2.7694 |       0.0028 |
| test    |         1 | TDNN vs LSTM                           |  0.044  |    0.9649 |   1      | nan      |     nan      |
| test    |         1 | LSTM + TDNN vs LSTM                    | -0.1322 |    0.8949 |   1      | nan      |     nan      |
| test    |         1 | LSTM + TDNN, half to RW vs LSTM        |  0.0956 |    0.9239 |   1      | nan      |     nan      |
| test    |         1 | LSTM vs random walk                    | -0.6474 |    0.518  | nan      |   0.7421 |       0.229  |
| test    |         1 | TDNN vs random walk                    | -0.132  |    0.8951 | nan      |   0.4385 |       0.3305 |
| test    |         1 | LSTM + TDNN vs random walk             | -0.5563 |    0.5785 | nan      |   0.6991 |       0.2423 |
| test    |         1 | LSTM + TDNN, half to RW vs random walk | -0.627  |    0.5313 | nan      |   0.6991 |       0.2423 |
| test    |         5 | TDNN vs LSTM                           | -0.1363 |    0.8917 |   1      | nan      |     nan      |
| test    |         5 | LSTM + TDNN vs LSTM                    | -0.4536 |    0.6505 |   1      | nan      |     nan      |
| test    |         5 | LSTM + TDNN, half to RW vs LSTM        | -0.3338 |    0.7388 |   1      | nan      |     nan      |
| test    |         5 | LSTM vs random walk                    | -0.1557 |    0.8764 | nan      |   0.3073 |       0.3793 |
| test    |         5 | TDNN vs random walk                    | -0.211  |    0.8331 | nan      |   0.779  |       0.218  |
| test    |         5 | LSTM + TDNN vs random walk             | -0.7666 |    0.4441 | nan      |   1.0381 |       0.1496 |
| test    |         5 | LSTM + TDNN, half to RW vs random walk | -0.8927 |    0.3729 | nan      |   1.0381 |       0.1496 |
| test    |        20 | TDNN vs LSTM                           |  0.2209 |    0.8254 |   1      | nan      |     nan      |
| test    |        20 | LSTM + TDNN vs LSTM                    | -0.2352 |    0.8142 |   1      | nan      |     nan      |
| test    |        20 | LSTM + TDNN, half to RW vs LSTM        | -0.1225 |    0.9026 |   1      | nan      |     nan      |
| test    |        20 | LSTM vs random walk                    | -1.0856 |    0.2789 | nan      |   1.3775 |       0.0842 |
| test    |        20 | TDNN vs random walk                    | -0.0041 |    0.9967 | nan      |   0.8963 |       0.185  |
| test    |        20 | LSTM + TDNN vs random walk             | -0.5072 |    0.6125 | nan      |   0.9792 |       0.1637 |
| test    |        20 | LSTM + TDNN, half to RW vs random walk | -0.7053 |    0.4814 | nan      |   0.9807 |       0.1634 |
