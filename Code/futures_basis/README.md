# Futures-basis benchmarks: economic LSTM and basis ridge

Aditi Shukla's final contribution (issue #10). Two models that add the WTI futures term structure to the
forecast, evaluated with the main model's data, split, horizons and performance indices.

## Why the futures basis

The gap between the front-month futures price and the spot price (the basis) is the one information set that beat the
random walk (RW) in a 38-candidate search over 1990-2026 (theory of storage: Working 1949; Fama & French 1987;
futures-based oil forecasts: Alquist & Kilian 2010). In contango spot tends to rise toward futures, in backwardation to
fall.

    basis(t) = log F(t-1) - log S(t-1)     F: Yahoo CL=F close (Data/YAHOO/ohlcv_WTI.csv), S: WTI spot (levels.csv)

The futures price enters with a one-day lag, so row t only uses information available at the close of day t. No new
data is needed: both series are already downloaded by `data_collection/`.

## Models

| Model | Inputs | Fit |
|---|---|---|
| **Basis ridge** | basis | one coefficient per horizon, no intercept (no drift), last 8 training years (2017-2024), alpha chosen on validation |
| **Economic LSTM** | daily WTI return + basis, 60-day window | 2 x 64 LSTM, dropout 0.2, one network for h = 1/5/20; targets scaled without the mean (no drift); best epoch by validation RMSE in USD, as `main_model.train`; 3 seeds averaged |
| LSTM, returns only | daily WTI return | the same network without the basis: the control that isolates the basis |

Removing the drift matters. Models that estimate a mean return inherit the 2000s oil boom and lose to the RW.
Inputs are standardised on training rows only and clipped at 5 SD (the April 2020 outlier).

## Results (`python -m futures_basis.run`; `results/futures_basis/`)

RMSE gain vs the RW in % (positive = better). The main model is the team's dual-memory LSTM
(`results/chart_ablation`, 3 seeds averaged); the RW and the main model reproduce `chart_ablation/metrics.csv` exactly.

| Model | Val 2025: h = 1 | 5 | 20 | Test 2026: h = 1 | 5 | 20 |
|---|---|---|---|---|---|---|
| Random walk, RMSE in USD | 1.286 | 3.033 | 4.160 | 3.624 | 7.474 | 15.129 |
| Main model, no chart (team) | +0.24 | +0.25 | +0.50 | +0.05 | +0.08 | +1.37 |
| Main model, with chart (team) | -0.79 | -1.05 | -2.47 | -0.18 | -0.49 | +0.70 |
| **Basis ridge** | +0.02 | -0.11 | +0.83 | +0.14 | **+0.80** | **+2.67** |
| **Economic LSTM** (returns + basis) | -0.74 | -0.98 | +6.38 | **+0.25** | +0.59 | +0.93 |
| LSTM, returns only (control) | -0.12 | +0.02 | +3.76 | -0.27 | -1.20 | -4.69 |
| Futures price as forecast | -14.69 | -1.76 | +1.09 | -22.72 | -2.03 | +3.48 |
| Smoothed-basis ridge (5-day mean; sensitivity) | -0.34 | -1.03 | +0.59 | -0.06 | +0.37 | +4.30 |

* **Test 2026.** Both proposed models beat the RW at every horizon. The basis ridge beats the main model at all three
  horizons, and the economic LSTM beats it at 1 and 5 days.
* **The basis helps the network.** Adding the basis to the same LSTM improves test RMSE by 0.5 / 1.8 / 5.6 percentage
  points. It also cuts the seed spread of the 20-day RMSE from 0.61 to 0.10 USD.
* **No result is statistically significant in one year.** For the RW comparison, Clark-West p is 0.17 / 0.10 / 0.08
  for the ridge and 0.14 / 0.18 / 0.24 for the economic LSTM on test, and Holm-adjusted p is at least 0.49. For the
  pairwise comparisons, every Diebold-Mariano p (against the main model, the control or each other) is at least
  0.11 (`tests.csv`).
* **Validation numbers are optimistic for the networks.** Their best epoch, like the main model's, was chosen on 2025.
  The LSTMs' +3.8% and +6.4% at 20 days in 2025 did not carry over to 2026.

The stronger evidence for the basis comes from long samples in the research branch, using the same ridge with annual
refits. Over 2012-2022 validation the gains were +0.15 / +0.59 / +1.38%. In two held-out decades it beat the RW at
1 day, Holm p = 0.005 (1990-1999) and 0.013 (2004-2011), and at 5 days in 2004-2011, Holm p = 0.013. In that search
the economic LSTM lifted the plain LSTM by 1.8 percentage points at 20 days (-1.65% to +0.19% vs the RW) but did not
beat the ridge. **The gains are real but small: below 1% at 1-5 days.**

**Smoothed-basis ridge: not retained.** It loses to the raw basis at 1 and 5 days in 2025, in 2026 and in 2012-2022.
Its 2026 gain at 20 days is post hoc. It is reported only as a sensitivity check.

## Negative findings (summary; code not included)

Nothing else beat the RW under leakage-free, rolling-origin evaluation. That covers the following:

* **Zero-shot pre-trained models.** Chronos-2, both as an LSTM anchor and as input features, was PR #16 and is now in
  `main_archive`.
* **Other deep architectures.** GRU, TCN, PatchTST, N-HiTS, DLinear and multi-task networks.
* **Decomposition hybrids.** Wavelet, VMD and EMD gains vanish once the decomposition is causal.
* **Fundamentals and cross-asset predictors.** Inventories, real activity, spreads, the dollar, VIX and rates.
* **News.** SF Fed sentiment, GDELT attention and oil-news sentiment.

Forecast combinations failed as well.

The full search, with code, tables and pre-registration hashes, is on branch `aditi-shukla` (commit `86f2890`,
`Code/README_research.md` and `Code/EXPERIMENTS.md`).

## Limitations

* 2025 and 2026 were already seen in earlier project work. They are consistency checks, not untouched tests.
* One test year cannot detect gains of this size: no single-year result is significant.
* The deployable basis uses only the front month. A full futures curve after April 2024 needs licensed data.

## Reproduce (from `Code/`)

```bash
python -m futures_basis.run          # ~20 s on a GPU; outputs are bit-identical across runs
python -m pytest tests -q            # 7 tests: leakage, split boundaries, consistency with the main model, reproducibility
```
