# Google Trends in the three best models: price RMSE (USD/bbl)

Seeds [0, 1, 2], forecasts averaged over seeds, lower is better. GPR off. Trends as weekly growths, used from the Sunday after the week + the delay. Rerun noise on the mean validation RMSE: about +-1%.

Best on validation (mean over horizons): **Inputs level, predicts growth -> level | Trends, delay +23d** (2.545).

## Validation 2025

| label                                                                       |   h=1 |   h=5 |   h=20 |   mean | mean vs no Trends   |
|:----------------------------------------------------------------------------|------:|------:|-------:|-------:|:--------------------|
| Inputs level, predicts growth -> level | Trends, delay +23d                 | 1.281 | 2.976 |  3.377 |  2.545 | -5.1%               |
| Inputs level, predicts growth -> level | Trends, delay +30d                 | 1.277 | 2.947 |  3.443 |  2.555 | -4.7%               |
| Growth model, supply inputs in levels | no Trends                           | 1.28  | 2.97  |  3.568 |  2.606 | +0.0%               |
| Inputs level, predicts growth -> level | Trends, delay +2d                  | 1.28  | 2.938 |  3.618 |  2.612 | -2.6%               |
| Inputs level, predicts growth -> level | Trends, delay +9d                  | 1.277 | 2.943 |  3.702 |  2.64  | -1.6%               |
| Inputs level, predicts growth -> level | Trends, delay +16d                 | 1.282 | 2.987 |  3.653 |  2.641 | -1.6%               |
| Growth model, supply inputs in levels | Trends, delay +2d                   | 1.282 | 2.966 |  3.68  |  2.643 | +1.4%               |
| Growth model, supply inputs in levels | Trends, delay +30d                  | 1.289 | 3.023 |  3.625 |  2.646 | +1.5%               |
| Growth model, supply inputs in levels | Trends, delay +16d                  | 1.283 | 3     |  3.699 |  2.661 | +2.1%               |
| Growth model, supply inputs in levels | Trends, delay +9d                   | 1.28  | 2.975 |  3.727 |  2.661 | +2.1%               |
| Growth model, supply inputs in levels | Trends, delay +23d                  | 1.286 | 3.018 |  3.69  |  2.665 | +2.2%               |
| Inputs level, predicts growth -> level | no Trends                          | 1.282 | 2.986 |  3.78  |  2.683 | +0.0%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +2d  | 1.289 | 3.002 |  3.782 |  2.691 | -0.4%               |
| Growth model (inputs growth, predicts growth -> level) | no Trends          | 1.295 | 3.027 |  3.786 |  2.703 | +0.0%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +9d  | 1.291 | 3.03  |  3.901 |  2.741 | +1.4%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +16d | 1.292 | 3.05  |  3.942 |  2.761 | +2.2%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +30d | 1.293 | 3.057 |  3.978 |  2.776 | +2.7%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +23d | 1.292 | 3.06  |  4.006 |  2.786 | +3.1%               |

Random walk: h=1 1.286, h=5 3.033, h=20 4.160, mean 2.826

## Test 2026

| label                                                                       |   h=1 |   h=5 |   h=20 |   mean | mean vs no Trends   |
|:----------------------------------------------------------------------------|------:|------:|-------:|-------:|:--------------------|
| Growth model, supply inputs in levels | no Trends                           | 3.627 | 7.52  | 15.389 |  8.845 | +0.0%               |
| Growth model, supply inputs in levels | Trends, delay +2d                   | 3.623 | 7.583 | 16.382 |  9.196 | +4.0%               |
| Growth model, supply inputs in levels | Trends, delay +9d                   | 3.622 | 7.548 | 16.251 |  9.14  | +3.3%               |
| Growth model, supply inputs in levels | Trends, delay +16d                  | 3.628 | 7.564 | 15.925 |  9.039 | +2.2%               |
| Growth model, supply inputs in levels | Trends, delay +23d                  | 3.632 | 7.522 | 15.455 |  8.87  | +0.3%               |
| Growth model, supply inputs in levels | Trends, delay +30d                  | 3.621 | 7.489 | 15.44  |  8.85  | +0.1%               |
| Growth model (inputs growth, predicts growth -> level) | no Trends          | 3.593 | 7.434 | 15.336 |  8.788 | +0.0%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +2d  | 3.607 | 7.574 | 15.861 |  9.014 | +2.6%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +9d  | 3.613 | 7.495 | 15.611 |  8.906 | +1.4%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +16d | 3.617 | 7.446 | 15.246 |  8.77  | -0.2%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +23d | 3.617 | 7.521 | 15.412 |  8.85  | +0.7%               |
| Growth model (inputs growth, predicts growth -> level) | Trends, delay +30d | 3.616 | 7.482 | 15.299 |  8.799 | +0.1%               |
| Inputs level, predicts growth -> level | no Trends                          | 3.626 | 7.472 | 15.121 |  8.74  | +0.0%               |
| Inputs level, predicts growth -> level | Trends, delay +2d                  | 3.625 | 7.524 | 15.916 |  9.022 | +3.2%               |
| Inputs level, predicts growth -> level | Trends, delay +9d                  | 3.625 | 7.458 | 15.302 |  8.795 | +0.6%               |
| Inputs level, predicts growth -> level | Trends, delay +16d                 | 3.622 | 7.449 | 15.121 |  8.73  | -0.1%               |
| Inputs level, predicts growth -> level | Trends, delay +23d                 | 3.635 | 7.624 | 16.123 |  9.128 | +4.4%               |
| Inputs level, predicts growth -> level | Trends, delay +30d                 | 3.632 | 7.608 | 16.464 |  9.234 | +5.7%               |

Random walk: h=1 3.624, h=5 7.474, h=20 15.129, mean 8.742
