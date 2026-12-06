# Interactions and depth in our three best setups: price RMSE (USD/bbl)

Seeds [0, 1, 2], forecasts averaged over seeds; LSTM + TDNN = 50/50 average of the two log-return forecasts. Lower is better. Rerun noise on a mean RMSE: about +-1%.

Best on validation (mean over horizons): **TDNN | Growth model, supply inputs in levels | Interaction features + layer** (2.580).

## Validation 2025

|                                                                                                                    |   h=1 |   h=5 |   h=20 |   mean | vs same setup base   | vs Constantine's last   |
|:-------------------------------------------------------------------------------------------------------------------|------:|------:|-------:|-------:|:---------------------|:------------------------|
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'TDNN')                                  | 1.29  | 3.007 |  3.442 |  2.58  | -3.7%                | -5.1%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'TDNN')                                          | 1.279 | 2.954 |  3.515 |  2.583 | -3.5%                | -5.0%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'LSTM + TDNN')                                  | 1.277 | 2.929 |  3.565 |  2.591 | -2.4%                | -4.7%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'TDNN')                                 | 1.281 | 2.984 |  3.511 |  2.592 | -0.9%                | -4.7%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'LSTM')                                                       | 1.281 | 2.985 |  3.564 |  2.61  | -3.6%                | -4.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'TDNN')                         | 1.301 | 3.029 |  3.513 |  2.615 | -5.0%                | -3.8%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'TDNN')                                                         | 1.278 | 2.944 |  3.622 |  2.615 | +0.0%                | -3.8%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'TDNN')                         | 1.28  | 2.969 |  3.629 |  2.626 | -1.9%                | -3.4%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'LSTM + TDNN')                          | 1.28  | 2.977 |  3.658 |  2.638 | -0.6%                | -2.9%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'LSTM + TDNN')                 | 1.279 | 2.953 |  3.69  |  2.64  | -0.6%                | -2.9%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'TDNN')                        | 1.278 | 2.939 |  3.71  |  2.642 | +1.1%                | -2.8%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'TDNN')                                            | 1.284 | 2.957 |  3.702 |  2.648 | +1.3%                | -2.6%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'LSTM + TDNN')                                                | 1.281 | 2.976 |  3.701 |  2.652 | -0.1%                | -2.4%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'LSTM + TDNN')                                                  | 1.28  | 2.975 |  3.71  |  2.655 | +0.0%                | -2.3%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'TDNN')                                         | 1.282 | 2.988 |  3.708 |  2.659 | +1.7%                | -2.2%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'TDNN')                                             | 1.283 | 2.985 |  3.713 |  2.66  | -0.7%                | -2.1%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'LSTM + TDNN')                                     | 1.281 | 2.931 |  3.776 |  2.663 | +0.3%                | -2.1%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'TDNN')                                       | 1.285 | 3.006 |  3.708 |  2.667 | -3.1%                | -1.9%                   |
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'LSTM + TDNN')                           | 1.287 | 3.014 |  3.719 |  2.673 | -2.2%                | -1.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'TDNN')        | 1.289 | 2.979 |  3.759 |  2.676 | -2.7%                | -1.6%                   |
| ('Growth model, supply inputs in levels', 'Base', 'TDNN')                                                          | 1.284 | 2.993 |  3.757 |  2.678 | +0.0%                | -1.5%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'TDNN')                                                        | 1.284 | 2.989 |  3.763 |  2.679 | +0.0%                | -1.5%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'LSTM + TDNN')                  | 1.289 | 3.008 |  3.759 |  2.685 | -3.9%                | -1.2%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'LSTM + TDNN')                                   | 1.282 | 2.991 |  3.789 |  2.688 | -1.7%                | -1.1%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'LSTM')                                         | 1.283 | 2.925 |  3.864 |  2.691 | -0.6%                | -1.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'LSTM + TDNN')                                | 1.285 | 3.008 |  3.789 |  2.694 | -3.5%                | -0.9%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'TDNN')                                                       | 1.28  | 2.968 |  3.854 |  2.701 | +3.3%                | -0.6%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'LSTM')                                            | 1.279 | 2.914 |  3.929 |  2.707 | -0.0%                | -0.4%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'LSTM')                                                         | 1.283 | 3.012 |  3.827 |  2.707 | +0.0%                | -0.4%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'LSTM + TDNN')                                                 | 1.284 | 2.996 |  3.853 |  2.711 | -0.9%                | -0.3%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'LSTM + TDNN')                                      | 1.283 | 2.991 |  3.864 |  2.713 | -0.8%                | -0.2%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'LSTM + TDNN')                  | 1.282 | 2.996 |  3.864 |  2.714 | -0.7%                | -0.2%                   |
| ("Constantine's last (his setup)", '-', 'LSTM + TDNN')                                                             | 1.281 | 3.001 |  3.873 |  2.718 |                      | +0.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'LSTM + TDNN') | 1.285 | 2.993 |  3.886 |  2.721 | -2.6%                | +0.1%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'TDNN')                 | 1.295 | 3.032 |  3.854 |  2.727 | -0.9%                | +0.3%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'TDNN')                            | 1.302 | 3.035 |  3.843 |  2.727 | -0.9%                | +0.3%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'LSTM')                        | 1.28  | 2.989 |  3.924 |  2.731 | +0.9%                | +0.5%                   |
| ('Growth model, supply inputs in levels', 'Base', 'LSTM + TDNN')                                                   | 1.283 | 3.009 |  3.91  |  2.734 | +0.0%                | +0.6%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'LSTM')                                       | 1.285 | 3.013 |  3.91  |  2.736 | -4.0%                | +0.6%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'LSTM + TDNN')                     | 1.293 | 3.021 |  3.921 |  2.745 | -1.7%                | +1.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'TDNN')                                         | 1.294 | 3.024 |  3.935 |  2.751 | +0.0%                | +1.2%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'LSTM')                                                        | 1.285 | 3.007 |  3.962 |  2.751 | -2.0%                | +1.2%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'LSTM + TDNN')          | 1.287 | 3.028 |  3.983 |  2.766 | -0.9%                | +1.8%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'LSTM')                                 | 1.282 | 2.994 |  4.05  |  2.775 | +2.5%                | +2.1%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'LSTM')                                             | 1.285 | 2.998 |  4.055 |  2.779 | -1.0%                | +2.2%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'LSTM')                            | 1.286 | 3.015 |  4.048 |  2.783 | -2.4%                | +2.4%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'LSTM + TDNN')                                  | 1.289 | 3.031 |  4.058 |  2.793 | +0.0%                | +2.7%                   |
| ('Growth model, supply inputs in levels', 'Base', 'LSTM')                                                          | 1.283 | 3.031 |  4.108 |  2.807 | +0.0%                | +3.3%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'LSTM')        | 1.285 | 3.028 |  4.114 |  2.809 | -1.4%                | +3.3%                   |
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'LSTM')                                  | 1.285 | 3.036 |  4.135 |  2.819 | +0.4%                | +3.7%                   |
| ('-', '-', 'Random walk')                                                                                          | 1.286 | 3.033 |  4.16  |  2.826 |                      | +4.0%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'LSTM')                         | 1.284 | 3.03  |  4.168 |  2.827 | +0.7%                | +4.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'LSTM')                         | 1.284 | 3.035 |  4.191 |  2.837 | -0.5%                | +4.4%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'LSTM')                 | 1.282 | 3.036 |  4.204 |  2.841 | -0.3%                | +4.5%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'LSTM')                                          | 1.286 | 3.04  |  4.198 |  2.842 | +1.2%                | +4.5%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'LSTM')                                         | 1.286 | 3.041 |  4.223 |  2.85  | +0.0%                | +4.8%                   |

## Test 2026

|                                                                                                                    |   h=1 |   h=5 |   h=20 |   mean | vs same setup base   | vs Constantine's last   |
|:-------------------------------------------------------------------------------------------------------------------|------:|------:|-------:|-------:|:---------------------|:------------------------|
| ('Growth model, supply inputs in levels', 'Base', 'LSTM')                                                          | 3.625 | 7.463 | 15.011 |  8.7   | +0.0%                | +0.9%                   |
| ('Growth model, supply inputs in levels', 'Base', 'TDNN')                                                          | 3.627 | 7.485 | 15.329 |  8.814 | +0.0%                | +2.2%                   |
| ('Growth model, supply inputs in levels', 'Base', 'LSTM + TDNN')                                                   | 3.626 | 7.465 | 15.112 |  8.734 | +0.0%                | +1.3%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'LSTM')                                          | 3.625 | 7.477 | 15.24  |  8.781 | +0.9%                | +1.9%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'TDNN')                                          | 3.61  | 7.458 | 15.858 |  8.975 | +1.8%                | +4.1%                   |
| ('Growth model, supply inputs in levels', 'Interaction features', 'LSTM + TDNN')                                   | 3.615 | 7.439 | 15.243 |  8.766 | +0.4%                | +1.7%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'LSTM')                                             | 3.626 | 7.448 | 15.174 |  8.749 | +0.6%                | +1.5%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'TDNN')                                             | 3.62  | 7.436 | 15.633 |  8.896 | +0.9%                | +3.2%                   |
| ('Growth model, supply inputs in levels', 'Interaction layer', 'LSTM + TDNN')                                      | 3.622 | 7.434 | 15.159 |  8.738 | +0.0%                | +1.4%                   |
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'LSTM')                                  | 3.621 | 7.492 | 15.37  |  8.828 | +1.5%                | +2.4%                   |
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'TDNN')                                  | 3.67  | 8.298 | 19.316 | 10.428 | +18.3%               | +21.0%                  |
| ('Growth model, supply inputs in levels', 'Interaction features + layer', 'LSTM + TDNN')                           | 3.631 | 7.737 | 16.331 |  9.233 | +5.7%                | +7.1%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'LSTM')                                                        | 3.626 | 7.494 | 15.234 |  8.784 | +1.0%                | +1.9%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'TDNN')                                                        | 3.638 | 7.713 | 15.877 |  9.076 | +3.0%                | +5.3%                   |
| ('Growth model, supply inputs in levels', 'Deeper', 'LSTM + TDNN')                                                 | 3.631 | 7.585 | 15.431 |  8.882 | +1.7%                | +3.0%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'LSTM')                         | 3.625 | 7.475 | 15.136 |  8.745 | +0.5%                | +1.5%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'TDNN')                         | 3.64  | 7.733 | 16.454 |  9.276 | +5.2%                | +7.6%                   |
| ('Growth model, supply inputs in levels', 'Deeper + interaction features + layer', 'LSTM + TDNN')                  | 3.627 | 7.509 | 15.314 |  8.816 | +0.9%                | +2.3%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'LSTM')                                         | 3.615 | 7.458 | 15.049 |  8.708 | +0.0%                | +1.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'TDNN')                                         | 3.599 | 7.447 | 15.221 |  8.756 | +0.0%                | +1.6%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Base', 'LSTM + TDNN')                                  | 3.607 | 7.452 | 15.123 |  8.727 | +0.0%                | +1.2%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'LSTM')                         | 3.622 | 7.489 | 15.253 |  8.788 | +0.9%                | +1.9%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'TDNN')                         | 3.638 | 7.687 | 16.316 |  9.214 | +5.2%                | +6.9%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features', 'LSTM + TDNN')                  | 3.622 | 7.535 | 15.66  |  8.939 | +2.4%                | +3.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'LSTM')                            | 3.61  | 7.475 | 15.204 |  8.763 | +0.6%                | +1.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'TDNN')                            | 3.577 | 7.501 | 15.476 |  8.851 | +1.1%                | +2.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction layer', 'LSTM + TDNN')                     | 3.592 | 7.48  | 15.282 |  8.785 | +0.7%                | +1.9%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'LSTM')                 | 3.625 | 7.539 | 15.424 |  8.863 | +1.8%                | +2.8%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'TDNN')                 | 3.621 | 7.523 | 15.485 |  8.876 | +1.4%                | +3.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Interaction features + layer', 'LSTM + TDNN')          | 3.621 | 7.517 | 15.368 |  8.835 | +1.2%                | +2.5%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'LSTM')                                       | 3.628 | 7.591 | 15.591 |  8.937 | +2.6%                | +3.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'TDNN')                                       | 3.623 | 7.364 | 15.061 |  8.683 | -0.8%                | +0.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper', 'LSTM + TDNN')                                | 3.622 | 7.427 | 15.123 |  8.724 | -0.0%                | +1.2%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'LSTM')        | 3.624 | 7.473 | 15.107 |  8.735 | +0.3%                | +1.3%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'TDNN')        | 3.633 | 7.554 | 15.528 |  8.905 | +1.7%                | +3.3%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'Deeper + interaction features + layer', 'LSTM + TDNN') | 3.625 | 7.492 | 15.248 |  8.789 | +0.7%                | +2.0%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'LSTM')                                                         | 3.622 | 7.452 | 15.08  |  8.718 | +0.0%                | +1.1%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'TDNN')                                                         | 3.633 | 7.688 | 16.458 |  9.26  | +0.0%                | +7.4%                   |
| ('Inputs level, predicts growth -> level', 'Base', 'LSTM + TDNN')                                                  | 3.624 | 7.513 | 15.545 |  8.894 | +0.0%                | +3.2%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'LSTM')                                         | 3.681 | 8.308 | 16.558 |  9.515 | +9.1%                | +10.4%                  |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'TDNN')                                         | 3.628 | 7.526 | 15.762 |  8.972 | -3.1%                | +4.1%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features', 'LSTM + TDNN')                                  | 3.641 | 7.766 | 16.036 |  9.148 | +2.9%                | +6.1%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'LSTM')                                            | 3.616 | 7.58  | 15.685 |  8.96  | +2.8%                | +3.9%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'TDNN')                                            | 3.62  | 7.603 | 16.4   |  9.208 | -0.6%                | +6.8%                   |
| ('Inputs level, predicts growth -> level', 'Interaction layer', 'LSTM + TDNN')                                     | 3.618 | 7.58  | 15.997 |  9.065 | +1.9%                | +5.2%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'LSTM')                                 | 3.64  | 7.791 | 17.52  |  9.65  | +10.7%               | +12.0%                  |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'TDNN')                                 | 3.626 | 7.519 | 15.344 |  8.83  | -4.6%                | +2.4%                   |
| ('Inputs level, predicts growth -> level', 'Interaction features + layer', 'LSTM + TDNN')                          | 3.625 | 7.558 | 15.952 |  9.045 | +1.7%                | +4.9%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'LSTM')                                                       | 3.623 | 7.474 | 15.282 |  8.793 | +0.9%                | +2.0%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'TDNN')                                                       | 3.623 | 7.455 | 15.06  |  8.713 | -5.9%                | +1.1%                   |
| ('Inputs level, predicts growth -> level', 'Deeper', 'LSTM + TDNN')                                                | 3.623 | 7.464 | 15.15  |  8.746 | -1.7%                | +1.5%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'LSTM')                        | 3.621 | 7.456 | 15.049 |  8.709 | -0.1%                | +1.0%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'TDNN')                        | 3.626 | 7.493 | 15.292 |  8.804 | -4.9%                | +2.1%                   |
| ('Inputs level, predicts growth -> level', 'Deeper + interaction features + layer', 'LSTM + TDNN')                 | 3.622 | 7.454 | 15.012 |  8.696 | -2.2%                | +0.9%                   |
| ('-', '-', 'Random walk')                                                                                          | 3.624 | 7.474 | 15.129 |  8.742 |                      | +1.4%                   |
| ("Constantine's last (his setup)", '-', 'LSTM + TDNN')                                                             | 3.622 | 7.429 | 14.81  |  8.62  |                      | +0.0%                   |
