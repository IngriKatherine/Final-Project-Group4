# LSTM + TDNN combination on our three best setups: price RMSE (USD/bbl)

Seeds [0, 1, 2, 3, 4, 5] per architecture, forecasts averaged over seeds; combination = 50/50 average of the LSTM and TDNN log returns. Lower is better. Reference = Constantine's LSTM + TDNN (his last model).

Best on validation (mean over horizons): **TDNN | Inputs level, predicts growth -> level** (2.557).

## Validation 2025

|                                                                           |   h=1 |   h=5 |   h=20 |   mean | vs Constantine's last   |
|:--------------------------------------------------------------------------|------:|------:|-------:|-------:|:------------------------|
| ('Inputs level, predicts growth -> level', 'TDNN')                        | 1.275 | 2.9   |  3.496 |  2.557 | -5.9%                   |
| ('Inputs level, predicts growth -> level', 'LSTM + TDNN')                 | 1.276 | 2.92  |  3.616 |  2.604 | -4.2%                   |
| ("Constantine's setup (supply levels, no cap)", 'TDNN')                   | 1.28  | 2.982 |  3.667 |  2.643 | -2.8%                   |
| ('Growth model, supply inputs in levels', 'TDNN')                         | 1.286 | 2.994 |  3.712 |  2.664 | -2.0%                   |
| ('Inputs level, predicts growth -> level', 'LSTM')                        | 1.277 | 2.948 |  3.794 |  2.673 | -1.7%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'TDNN')        | 1.297 | 3.024 |  3.731 |  2.684 | -1.3%                   |
| ("Constantine's setup (supply levels, no cap)", 'LSTM + TDNN')            | 1.281 | 3.001 |  3.873 |  2.718 | +0.0%                   |
| ('Growth model, supply inputs in levels', 'LSTM + TDNN')                  | 1.284 | 3.007 |  3.871 |  2.721 | +0.1%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'LSTM + TDNN') | 1.289 | 3.013 |  3.896 |  2.733 | +0.5%                   |
| ('Growth model, supply inputs in levels', 'LSTM')                         | 1.283 | 3.024 |  4.096 |  2.801 | +3.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'LSTM')        | 1.284 | 3.01  |  4.149 |  2.814 | +3.5%                   |
| ("Constantine's setup (supply levels, no cap)", 'LSTM')                   | 1.283 | 3.026 |  4.139 |  2.816 | +3.6%                   |
| ('-', 'Random walk')                                                      | 1.286 | 3.033 |  4.16  |  2.826 | +4.0%                   |

## Test 2026

|                                                                           |   h=1 |   h=5 |   h=20 |   mean | vs Constantine's last   |
|:--------------------------------------------------------------------------|------:|------:|-------:|-------:|:------------------------|
| ('Growth model, supply inputs in levels', 'LSTM')                         | 3.624 | 7.473 | 15.135 |  8.744 | +1.4%                   |
| ('Growth model, supply inputs in levels', 'TDNN')                         | 3.628 | 7.457 | 15.333 |  8.806 | +2.2%                   |
| ('Growth model, supply inputs in levels', 'LSTM + TDNN')                  | 3.625 | 7.46  | 15.134 |  8.74  | +1.4%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'LSTM')        | 3.615 | 7.486 | 15.27  |  8.79  | +2.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'TDNN')        | 3.592 | 7.475 | 15.32  |  8.796 | +2.0%                   |
| ('Growth model (inputs growth, predicts growth -> level)', 'LSTM + TDNN') | 3.602 | 7.473 | 15.228 |  8.768 | +1.7%                   |
| ('Inputs level, predicts growth -> level', 'LSTM')                        | 3.618 | 7.408 | 15.064 |  8.697 | +0.9%                   |
| ('Inputs level, predicts growth -> level', 'TDNN')                        | 3.634 | 7.742 | 17.17  |  9.515 | +10.4%                  |
| ('Inputs level, predicts growth -> level', 'LSTM + TDNN')                 | 3.625 | 7.543 | 16.017 |  9.062 | +5.1%                   |
| ('-', 'Random walk')                                                      | 3.624 | 7.474 | 15.129 |  8.742 | +1.4%                   |
| ("Constantine's setup (supply levels, no cap)", 'LSTM')                   | 3.622 | 7.467 | 14.921 |  8.67  | +0.6%                   |
| ("Constantine's setup (supply levels, no cap)", 'TDNN')                   | 3.623 | 7.444 | 15.125 |  8.731 | +1.3%                   |
| ("Constantine's setup (supply levels, no cap)", 'LSTM + TDNN')            | 3.622 | 7.429 | 14.81  |  8.62  | +0.0%                   |
