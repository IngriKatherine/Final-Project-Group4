# Levels vs growths: price RMSE (USD/bbl)

Seeds [0, 1, 2], forecasts averaged over seeds. Lower is better. Every setup is scored on the price in USD/bbl; the growth setups convert their forecast with P_hat[t+h] = P[t] * exp(g_hat), P[t] being the last observed price at the forecast origin. GPR is off here (see gpr_experiments).

Best on validation (mean over horizons): **Growth model, supply inputs in levels**.

## Validation 2025

| model                                                  |   h=1 |   h=5 |   h=20 |   mean | mean vs growth   |
|:-------------------------------------------------------|------:|------:|-------:|-------:|:-----------------|
| Growth model (inputs growth, predicts growth -> level) | 1.294 | 3.015 |  3.769 |  2.693 | +0.0%            |
| Levels model (inputs level, predicts level)            | 3.687 | 4.512 |  6.208 |  4.802 | +78.3%           |
| Inputs level, predicts growth -> level                 | 1.281 | 2.985 |  3.837 |  2.701 | +0.3%            |
| Inputs growth, predicts level                          | 3.861 | 4.34  |  4.442 |  4.214 | +56.5%           |
| Growth model, market inputs in levels                  | 1.286 | 3.023 |  4.126 |  2.812 | +4.4%            |
| Growth model, supply inputs in levels                  | 1.282 | 2.985 |  3.616 |  2.627 | -2.4%            |
| Random walk                                            | 1.286 | 3.033 |  4.16  |  2.826 | +4.9%            |

## Test 2026

| model                                                  |    h=1 |    h=5 |   h=20 |   mean | mean vs growth   |
|:-------------------------------------------------------|-------:|-------:|-------:|-------:|:-----------------|
| Growth model (inputs growth, predicts growth -> level) |  3.597 |  7.447 | 15.306 |  8.784 | +0.0%            |
| Levels model (inputs level, predicts level)            |  7.868 |  9.726 | 14.478 | 10.691 | +21.7%           |
| Inputs level, predicts growth -> level                 |  3.624 |  7.471 | 15.061 |  8.719 | -0.7%            |
| Inputs growth, predicts level                          | 30.263 | 29.942 | 30.072 | 30.092 | +242.6%          |
| Growth model, market inputs in levels                  |  3.612 |  7.426 | 14.793 |  8.61  | -2.0%            |
| Growth model, supply inputs in levels                  |  3.627 |  7.461 | 15.143 |  8.743 | -0.5%            |
| Random walk                                            |  3.624 |  7.474 | 15.129 |  8.742 | -0.5%            |

Random walk = no-change forecast P_hat[t+h] = P[t].