Seeds [0, 1, 2]; forecasts averaged over seeds. Parameters: with chart 245,987, no chart 65,155 (chart branch 180,832).
The test year 2026 was already seen in earlier project work, so it is not an untouched holdout.

| split   | model                    |   horizon |   n |   rmse_usd |   mae_usd |   dir_acc |   R2_oos_vs_RW |   seed_rmse_std |
|:--------|:-------------------------|----------:|----:|-----------:|----------:|----------:|---------------:|----------------:|
| val     | Main model, with chart   |         1 | 260 |     1.2958 |    0.9359 |    0.4798 |        -0.0159 |          0.003  |
| val     | Main model, with chart   |         5 | 256 |     3.0653 |    2.2113 |    0.4784 |        -0.0211 |          0.0399 |
| val     | Main model, with chart   |        20 | 241 |     4.2624 |    3.3919 |    0.4772 |        -0.0501 |          0.1035 |
| val     | Main model, no chart     |         1 | 260 |     1.2825 |    0.9219 |    0.5242 |         0.0048 |          0.0011 |
| val     | Main model, no chart     |         5 | 256 |     3.0257 |    2.157  |    0.5569 |         0.0051 |          0.0093 |
| val     | Main model, no chart     |        20 | 241 |     4.1385 |    3.2415 |    0.6141 |         0.0101 |          0.0254 |
| val     | With chart, blank charts |         1 | 260 |     1.332  |    0.9671 |    0.496  |        -0.0734 |          0.0506 |
| val     | With chart, blank charts |         5 | 256 |     3.0653 |    2.2008 |    0.4196 |        -0.0211 |          0.0211 |
| val     | With chart, blank charts |        20 | 241 |     6.4175 |    5.5325 |    0.3029 |        -1.3804 |          2.1597 |
| val     | Random walk              |         1 | 260 |     1.2856 |    0.9226 |  nan      |         0      |        nan      |
| val     | Random walk              |         5 | 256 |     3.0334 |    2.1665 |  nan      |         0      |        nan      |
| val     | Random walk              |        20 | 241 |     4.1595 |    3.2715 |  nan      |         0      |        nan      |
| test    | Main model, with chart   |         1 | 237 |     3.6311 |    2.4747 |    0.4622 |        -0.0037 |          0.0127 |
| test    | Main model, with chart   |         5 | 233 |     7.51   |    5.8438 |    0.5622 |        -0.0098 |          0.066  |
| test    | Main model, with chart   |        20 | 218 |    15.0225 |   11.7207 |    0.6193 |         0.014  |          0.1322 |
| test    | Main model, no chart     |         1 | 237 |     3.6224 |    2.4491 |    0.5022 |         0.0011 |          0.0018 |
| test    | Main model, no chart     |         5 | 233 |     7.4673 |    5.8359 |    0.5021 |         0.0017 |          0.0103 |
| test    | Main model, no chart     |        20 | 218 |    14.9214 |   11.7705 |    0.5275 |         0.0273 |          0.1572 |
| test    | With chart, blank charts |         1 | 237 |     3.6382 |    2.4579 |    0.5467 |        -0.0076 |          0.0269 |
| test    | With chart, blank charts |         5 | 233 |     7.4574 |    5.8069 |    0.5579 |         0.0043 |          0.0232 |
| test    | With chart, blank charts |        20 | 218 |    15.4954 |   11.8979 |    0.6468 |        -0.049  |          0.9103 |
| test    | Random walk              |         1 | 237 |     3.6244 |    2.4479 |  nan      |         0      |        nan      |
| test    | Random walk              |         5 | 233 |     7.4735 |    5.8249 |  nan      |         0      |        nan      |
| test    | Random walk              |        20 | 218 |    15.1291 |   11.8579 |  nan      |         0      |        nan      |

| split   |   horizon | test                       |      DM |   p_value |   p_holm |       CW |   CW_p_value |
|:--------|----------:|:---------------------------|--------:|----------:|---------:|---------:|-------------:|
| val     |         1 | with chart vs no chart     |  2.2315 |    0.0265 |   0.0795 |  -1.6171 |       0.9471 |
| val     |         1 | with chart vs blank charts | -1.761  |    0.0794 | nan      | nan      |     nan      |
| val     |         1 | with chart vs random walk  |  1.7381 |    0.0834 | nan      |  -1.0727 |       0.8583 |
| val     |         1 | no chart vs random walk    | -0.8445 |    0.3992 | nan      |   1.1111 |       0.1333 |
| val     |         5 | with chart vs no chart     |  1.0374 |    0.3005 |   0.6011 |  -0.4886 |       0.6875 |
| val     |         5 | with chart vs blank charts |  0.0002 |    0.9999 | nan      | nan      |     nan      |
| val     |         5 | with chart vs random walk  |  1.0792 |    0.2815 | nan      |  -0.4569 |       0.6761 |
| val     |         5 | no chart vs random walk    | -0.4053 |    0.6856 | nan      |   0.7099 |       0.2389 |
| val     |        20 | with chart vs no chart     |  0.4953 |    0.6208 |   0.6208 |   0.4807 |       0.3154 |
| val     |        20 | with chart vs blank charts | -3.7765 |    0.0002 | nan      | nan      |     nan      |
| val     |        20 | with chart vs random walk  |  0.5324 |    0.5949 | nan      |   0.3102 |       0.3782 |
| val     |        20 | no chart vs random walk    | -0.2341 |    0.8151 | nan      |   0.8907 |       0.1865 |
| test    |         1 | with chart vs no chart     |  1.1646 |    0.2454 |   0.7361 |  -0.8145 |       0.7923 |
| test    |         1 | with chart vs blank charts | -0.2622 |    0.7934 | nan      | nan      |     nan      |
| test    |         1 | with chart vs random walk  |  0.9647 |    0.3357 | nan      |  -0.6168 |       0.7313 |
| test    |         1 | no chart vs random walk    | -0.6474 |    0.518  | nan      |   0.7421 |       0.229  |
| test    |         5 | with chart vs no chart     |  0.6585 |    0.5109 |   1      |  -0.4502 |       0.6737 |
| test    |         5 | with chart vs blank charts |  0.7745 |    0.4394 | nan      | nan      |     nan      |
| test    |         5 | with chart vs random walk  |  0.5771 |    0.5644 | nan      |  -0.3951 |       0.6536 |
| test    |         5 | no chart vs random walk    | -0.1557 |    0.8764 | nan      |   0.3073 |       0.3793 |
| test    |        20 | with chart vs no chart     |  0.3586 |    0.7203 |   1      |  -0.1005 |       0.54   |
| test    |        20 | with chart vs blank charts | -0.4298 |    0.6678 | nan      | nan      |     nan      |
| test    |        20 | with chart vs random walk  | -0.5037 |    0.615  | nan      |   0.9138 |       0.1804 |
| test    |        20 | no chart vs random walk    | -1.0856 |    0.2789 | nan      |   1.3775 |       0.0842 |

| split   |   horizon | test                                   |   hit_rate |      PT |   PT_p_value |   n |
|:--------|----------:|:---------------------------------------|-----------:|--------:|-------------:|----:|
| val     |         1 | direction (PT): Main model, with chart |     0.4798 | -0.7514 |       0.7738 | 248 |
| val     |         1 | direction (PT): Main model, no chart   |     0.5242 |  1.2936 |       0.0979 | 248 |
| val     |         5 | direction (PT): Main model, with chart |     0.5    |  0.0549 |       0.4781 |  52 |
| val     |         5 | direction (PT): Main model, no chart   |     0.4808 | -0.5117 |       0.6956 |  52 |
| val     |        20 | direction (PT): Main model, with chart |     0.4615 |  0.2167 |       0.4142 |  13 |
| val     |        20 | direction (PT): Main model, no chart   |     0.5385 | -0.2167 |       0.5858 |  13 |
| test    |         1 | direction (PT): Main model, with chart |     0.4622 | -0.8544 |       0.8036 | 225 |
| test    |         1 | direction (PT): Main model, no chart   |     0.5022 | -0.4719 |       0.6815 | 225 |
| test    |         5 | direction (PT): Main model, with chart |     0.5957 |  1.2683 |       0.1023 |  47 |
| test    |         5 | direction (PT): Main model, no chart   |     0.5319 |  0.2007 |       0.4204 |  47 |
| test    |        20 | direction (PT): Main model, with chart |     0.5455 | -0.1342 |       0.5534 |  11 |
| test    |        20 | direction (PT): Main model, no chart   |     0.6364 |  1.0802 |       0.14   |  11 |
