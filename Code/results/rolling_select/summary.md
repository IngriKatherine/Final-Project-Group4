# Model selection on rolling windows: price RMSE (USD/bbl)

Rolling test years 2019-2019 (train to Y-2, best epoch on Y-1, forecast Y; satellite inputs off); seeds [0, 1, 2], forecasts averaged over seeds. Score = mean RMSE over years and horizons; vs_rw_pct = mean of RMSE / random-walk RMSE - 1. 2026 (usual split, satellite on) is the final check and plays no part in the ranking. Lower is better.

## Ranking (90 candidates)

| model                                |   rank |   score |   vs_rw_pct |   h=1 |   h=5 |   h=20 |   years_beat_rw |   2019 |
|:-------------------------------------|-------:|--------:|------------:|------:|------:|-------:|----------------:|-------:|
| in_level_layer_tdnn__gamma           |      1 |   2.416 |      -4.791 | 1.193 | 2.194 |  3.859 |               1 |  2.416 |
| in_level_layer_lstm__fgate1          |      2 |   2.436 |      -4.143 | 1.196 | 2.212 |  3.902 |               1 |  2.436 |
| in_level_deep_lstm                   |      3 |   2.488 |      -2.709 | 1.198 | 2.238 |  4.029 |               1 |  2.488 |
| in_level_base_lstm__fgate1           |      4 |   2.505 |      -2.036 | 1.2   | 2.273 |  4.043 |               1 |  2.505 |
| in_level_deep_all_lstm__fgate1       |      5 |   2.528 |      -1.628 | 1.201 | 2.253 |  4.129 |               1 |  2.528 |
| supply_level_deep_all_tdnn__gamma    |      6 |   2.531 |      -1.86  | 1.194 | 2.227 |  4.172 |               1 |  2.531 |
| in_level_layer_tdnn__fgate1          |      7 |   2.534 |      -1.654 | 1.2   | 2.232 |  4.17  |               1 |  2.534 |
| in_level_deep_all_lstm               |      8 |   2.564 |      -0.669 | 1.201 | 2.268 |  4.224 |               1 |  2.564 |
| growth_layer_tdnn__gamma             |      9 |   2.566 |      -0.912 | 1.198 | 2.235 |  4.265 |               1 |  2.566 |
| supply_level_layer_tdnn__gamma       |     10 |   2.568 |      -0.872 | 1.198 | 2.235 |  4.27  |               1 |  2.568 |
| in_level_base_tdnn                   |     11 |   2.569 |      -0.686 | 1.198 | 2.257 |  4.252 |               1 |  2.569 |
| in_level_feat_layer_lstm             |     12 |   2.572 |      -0.478 | 1.201 | 2.272 |  4.243 |               1 |  2.572 |
| in_level_deep_all_tdnn__fgate1       |     13 |   2.575 |      -0.406 | 1.201 | 2.27  |  4.255 |               1 |  2.575 |
| in_level_deep_tdnn__fgate1           |     14 |   2.577 |      -0.388 | 1.2   | 2.269 |  4.261 |               1 |  2.577 |
| in_level_feat_layer_lstm__fgate1     |     15 |   2.583 |      -0.052 | 1.203 | 2.29  |  4.256 |               1 |  2.583 |
| supply_level_feat_layer_tdnn__gamma  |     16 |   2.586 |      -0.404 | 1.195 | 2.251 |  4.312 |               1 |  2.586 |
| supply_level_layer_tdnn              |     17 |   2.586 |      -0.2   | 1.2   | 2.266 |  4.293 |               1 |  2.586 |
| supply_level_base_lstm               |     18 |   2.588 |      -0.137 | 1.2   | 2.268 |  4.297 |               1 |  2.588 |
| growth_base_lstm                     |     19 |   2.588 |      -0.137 | 1.2   | 2.268 |  4.297 |               1 |  2.588 |
| in_level_feat_tdnn                   |     20 |   2.589 |      -0.13  | 1.2   | 2.266 |  4.3   |               1 |  2.589 |
| in_level_deep_tdnn                   |     21 |   2.591 |       0.001 | 1.201 | 2.275 |  4.298 |               1 |  2.591 |
| growth_feat_layer_tdnn__gamma        |     22 |   2.592 |      -0.358 | 1.195 | 2.237 |  4.345 |               0 |  2.592 |
| growth_deep_all_lstm                 |     23 |   2.597 |       0.169 | 1.202 | 2.277 |  4.312 |               0 |  2.597 |
| supply_level_deep_all_lstm           |     24 |   2.597 |       0.169 | 1.202 | 2.277 |  4.312 |               0 |  2.597 |
| growth_deep_all_tdnn__gamma          |     25 |   2.597 |       0.136 | 1.201 | 2.273 |  4.317 |               0 |  2.597 |
| growth_base_lstm__fgate1             |     26 |   2.599 |       0.214 | 1.202 | 2.276 |  4.32  |               0 |  2.599 |
| supply_level_base_lstm__fgate1       |     27 |   2.599 |       0.214 | 1.202 | 2.276 |  4.32  |               0 |  2.599 |
| supply_level_layer_lstm              |     28 |   2.599 |       0.201 | 1.201 | 2.277 |  4.321 |               0 |  2.599 |
| growth_layer_lstm                    |     29 |   2.599 |       0.201 | 1.201 | 2.277 |  4.321 |               0 |  2.599 |
| growth_deep_tdnn__gamma              |     30 |   2.6   |       0.088 | 1.201 | 2.26  |  4.338 |               0 |  2.6   |
| supply_level_deep_tdnn__gamma        |     31 |   2.6   |       0.109 | 1.201 | 2.26  |  4.34  |               0 |  2.6   |
| growth_feat_lstm                     |     32 |   2.601 |       0.25  | 1.201 | 2.278 |  4.324 |               0 |  2.601 |
| supply_level_feat_lstm               |     33 |   2.601 |       0.25  | 1.201 | 2.278 |  4.324 |               0 |  2.601 |
| growth_feat_layer_lstm               |     34 |   2.601 |       0.231 | 1.201 | 2.276 |  4.326 |               0 |  2.601 |
| supply_level_feat_layer_lstm         |     35 |   2.601 |       0.231 | 1.201 | 2.276 |  4.326 |               0 |  2.601 |
| in_level_deep_tdnn__gamma            |     36 |   2.602 |       0.244 | 1.201 | 2.276 |  4.328 |               0 |  2.602 |
| supply_level_layer_lstm__fgate1      |     37 |   2.602 |       0.497 | 1.204 | 2.301 |  4.301 |               0 |  2.602 |
| growth_layer_lstm__fgate1            |     38 |   2.602 |       0.497 | 1.204 | 2.301 |  4.301 |               0 |  2.602 |
| in_level_layer_lstm                  |     39 |   2.603 |       0.331 | 1.199 | 2.289 |  4.32  |               0 |  2.603 |
| in_level_layer_tdnn                  |     40 |   2.607 |       0.453 | 1.201 | 2.286 |  4.335 |               0 |  2.607 |
| supply_level_base_tdnn__fgate1       |     41 |   2.609 |       0.425 | 1.201 | 2.277 |  4.348 |               0 |  2.609 |
| supply_level_deep_all_tdnn           |     42 |   2.61  |       0.497 | 1.201 | 2.282 |  4.347 |               0 |  2.61  |
| growth_base_tdnn__fgate1             |     43 |   2.614 |       0.581 | 1.201 | 2.281 |  4.36  |               0 |  2.614 |
| supply_level_deep_tdnn__fgate1       |     44 |   2.614 |       0.559 | 1.2   | 2.28  |  4.363 |               0 |  2.614 |
| growth_feat_lstm__fgate1             |     45 |   2.616 |       0.631 | 1.201 | 2.28  |  4.368 |               0 |  2.616 |
| supply_level_feat_lstm__fgate1       |     46 |   2.616 |       0.631 | 1.201 | 2.28  |  4.368 |               0 |  2.616 |
| growth_base_tdnn__gamma              |     47 |   2.618 |       0.581 | 1.202 | 2.266 |  4.387 |               0 |  2.618 |
| supply_level_base_tdnn__gamma        |     48 |   2.619 |       0.609 | 1.202 | 2.266 |  4.389 |               0 |  2.619 |
| in_level_feat_lstm__fgate1           |     49 |   2.619 |       0.972 | 1.202 | 2.318 |  4.339 |               0 |  2.619 |
| supply_level_layer_tdnn__fgate1      |     50 |   2.621 |       0.987 | 1.205 | 2.306 |  4.351 |               0 |  2.621 |
| supply_level_feat_layer_lstm__fgate1 |     51 |   2.621 |       0.839 | 1.202 | 2.294 |  4.367 |               0 |  2.621 |
| growth_feat_layer_lstm__fgate1       |     52 |   2.621 |       0.839 | 1.202 | 2.294 |  4.367 |               0 |  2.621 |
| in_level_base_tdnn__fgate1           |     53 |   2.621 |       0.699 | 1.202 | 2.273 |  4.389 |               0 |  2.621 |
| supply_level_base_tdnn               |     54 |   2.623 |       0.829 | 1.201 | 2.288 |  4.379 |               0 |  2.623 |
| in_level_feat_layer_tdnn__gamma      |     55 |   2.624 |       0.616 | 1.202 | 2.248 |  4.423 |               0 |  2.624 |
| growth_base_tdnn                     |     56 |   2.626 |       0.912 | 1.201 | 2.288 |  4.388 |               0 |  2.626 |
| growth_deep_all_lstm__fgate1         |     57 |   2.63  |       1.141 | 1.204 | 2.301 |  4.385 |               0 |  2.63  |
| supply_level_deep_all_lstm__fgate1   |     58 |   2.63  |       1.141 | 1.204 | 2.301 |  4.385 |               0 |  2.63  |
| supply_level_deep_lstm               |     59 |   2.63  |       1.078 | 1.202 | 2.297 |  4.391 |               0 |  2.63  |
| growth_deep_lstm                     |     60 |   2.63  |       1.078 | 1.202 | 2.297 |  4.391 |               0 |  2.63  |
| growth_feat_tdnn__gamma              |     61 |   2.633 |       0.958 | 1.201 | 2.274 |  4.424 |               0 |  2.633 |
| supply_level_feat_tdnn__gamma        |     62 |   2.633 |       0.97  | 1.201 | 2.274 |  4.426 |               0 |  2.633 |
| in_level_base_tdnn__gamma            |     63 |   2.635 |       1.076 | 1.202 | 2.279 |  4.422 |               0 |  2.635 |
| growth_deep_all_tdnn                 |     64 |   2.639 |       1.039 | 1.2   | 2.267 |  4.45  |               0 |  2.639 |
| in_level_deep_all_tdnn               |     65 |   2.639 |       1.335 | 1.203 | 2.301 |  4.415 |               0 |  2.639 |
| in_level_deep_lstm__fgate1           |     66 |   2.644 |       1.473 | 1.206 | 2.296 |  4.431 |               0 |  2.644 |
| growth_layer_tdnn                    |     67 |   2.647 |       1.501 | 1.202 | 2.302 |  4.436 |               0 |  2.647 |
| in_level_deep_all_tdnn__gamma        |     68 |   2.649 |       1.306 | 1.201 | 2.269 |  4.477 |               0 |  2.649 |
| growth_deep_all_tdnn__fgate1         |     69 |   2.649 |       1.639 | 1.203 | 2.311 |  4.433 |               0 |  2.649 |
| growth_deep_tdnn                     |     70 |   2.65  |       1.493 | 1.204 | 2.285 |  4.461 |               0 |  2.65  |
| growth_layer_tdnn__fgate1            |     71 |   2.653 |       1.55  | 1.201 | 2.289 |  4.47  |               0 |  2.653 |
| supply_level_deep_all_tdnn__fgate1   |     72 |   2.661 |       1.774 | 1.2   | 2.3   |  4.481 |               0 |  2.661 |
| growth_feat_layer_tdnn               |     73 |   2.661 |       1.787 | 1.203 | 2.292 |  4.489 |               0 |  2.661 |
| supply_level_deep_tdnn               |     74 |   2.673 |       2.257 | 1.204 | 2.318 |  4.497 |               0 |  2.673 |
| in_level_feat_tdnn__fgate1           |     75 |   2.675 |       2.008 | 1.201 | 2.285 |  4.538 |               0 |  2.675 |
| in_level_feat_lstm                   |     76 |   2.675 |       2.37  | 1.206 | 2.321 |  4.498 |               0 |  2.675 |
| supply_level_feat_layer_tdnn         |     77 |   2.684 |       2.375 | 1.203 | 2.299 |  4.552 |               0 |  2.684 |
| growth_deep_tdnn__fgate1             |     78 |   2.702 |       3.484 | 1.207 | 2.389 |  4.51  |               0 |  2.702 |
| in_level_feat_layer_tdnn__fgate1     |     79 |   2.71  |       2.963 | 1.204 | 2.296 |  4.63  |               0 |  2.71  |
| growth_feat_tdnn                     |     80 |   2.72  |       3.539 | 1.205 | 2.341 |  4.616 |               0 |  2.72  |
| in_level_feat_tdnn__gamma            |     81 |   2.724 |       3.113 | 1.201 | 2.278 |  4.694 |               0 |  2.724 |
| supply_level_feat_layer_tdnn__fgate1 |     82 |   2.735 |       4.135 | 1.207 | 2.371 |  4.626 |               0 |  2.735 |
| in_level_feat_layer_tdnn             |     83 |   2.735 |       4.024 | 1.209 | 2.349 |  4.647 |               0 |  2.735 |
| supply_level_feat_tdnn               |     84 |   2.756 |       4.583 | 1.208 | 2.365 |  4.695 |               0 |  2.756 |
| growth_feat_layer_tdnn__fgate1       |     85 |   2.788 |       5.52  | 1.21  | 2.387 |  4.766 |               0 |  2.788 |
| supply_level_feat_tdnn__fgate1       |     86 |   2.793 |       5.614 | 1.206 | 2.393 |  4.782 |               0 |  2.793 |
| growth_deep_lstm__fgate1             |     87 |   2.798 |       6.28  | 1.214 | 2.449 |  4.732 |               0 |  2.798 |
| supply_level_deep_lstm__fgate1       |     88 |   2.798 |       6.28  | 1.214 | 2.449 |  4.732 |               0 |  2.798 |
| in_level_base_lstm                   |     89 |   2.881 |       8.037 | 1.214 | 2.427 |  5.002 |               0 |  2.881 |
| growth_feat_tdnn__fgate1             |     90 |   2.882 |       7.938 | 1.212 | 2.413 |  5.021 |               0 |  2.882 |

## Ensembles of the top 5 (mean RMSE over horizons)

Members: `in_level_layer_tdnn__gamma`, `in_level_layer_lstm__fgate1`, `in_level_deep_lstm`, `in_level_base_lstm__fgate1`, `in_level_deep_all_lstm__fgate1`

Inverse-RMSE weights of year Y use the years before Y only; the members were picked on all rolling years, so only 2026 is a clean test.

| model                                    |   rolling mean |   2019 |
|:-----------------------------------------|---------------:|-------:|
| Equal-weight top                         |          2.445 |  2.445 |
| Inverse-RMSE top                         |          2.445 |  2.445 |
| Best single (in_level_layer_tdnn__gamma) |          2.416 |  2.416 |
| Random walk                              |          2.592 |  2.592 |
