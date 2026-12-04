# WTI forecasting against the random walk: final research summary (Aditi Shukla)

Branch `aditi-shukla`. Pipeline: `30_forecast_lab.py` + `lab_config.yaml` + `oilfc/lab/`. Every model tried,
including the failures, is summarised in [`EXPERIMENTS.md`](EXPERIMENTS.md). The team pipeline (scripts 01-08) and
the issue #10 work (scripts 15-21) are unchanged.

## 1. Objective

Forecast the EIA Cushing WTI spot price 1, 5 and 20 trading days ahead and find out whether deep learning (LSTM/GRU) or
any other model genuinely beats the no-change forecast (random walk, RW). Accuracy is RMSE on price levels;
gain = 1 - RMSE / RMSE_RW.

## 2. Data and features

| Series | Source | Use |
|---|---|---|
| WTI spot, 1986-2026 | FRED `DCOILWTICO` (EIA) | target; returns, volatility, momentum features |
| WTI front-month futures, 2000-2026 | Yahoo `CL=F` (matches EIA contract 1, correlation 0.997) | **futures basis** = log F(t-1) - log S(t-1) |
| WTI futures contracts 1, 2, 4, 1983-2024-04 | EIA `RCLC1d/2d/4d` | basis before 2000; curve slopes (validation evidence only: ends 2024-04) |

Raw files are in `data/lab/raw/` with SHA-256 checksums in `manifest.json`; `python 30_forecast_lab.py data` builds the
feature store `data/lab/processed/features.csv`. Futures prices enter with a one-day lag; the -$36.98 print of
2020-04-20 is interpolated, and forecasts whose base or target is that day are not scored.

## 3. Evaluation protocol

* **Rolling origin with annual refits.** For evaluation year Y a model trains on targets up to the end of Y-2, tunes
  on Y-1 (ridge alpha, tree count, network early stopping) and forecasts every origin whose target falls in Y.
  Scalers use training rows only.
* **Periods.** Model selection: validation 2012-2022 only. The fixed model family was then evaluated once on
  2023-2026 (examined by earlier team experiments), 2004-2011 (never evaluated before) and 1990-1999 (never used by any
  experiment, pre-registered by hash). Every period has now been examined: **no untouched historical data remains.**
* **Tests.** Clark-West (CW) vs the RW (nested models), Diebold-Mariano (DM) for pairwise comparisons, HAC variances,
  Holm correction over all tests of a period. 14 automated leakage tests (`tests/test_lab.py`).

## 4. Models retained

| Model | Type | Inputs |
|---|---|---|
| random walk | benchmark | - |
| `arima` | rolling ARIMA(1,1,1), no drift, refitted yearly | returns |
| `ar1`, `xgb_technical` | AR(1); gradient-boosted trees | returns; technical indicators |
| `lstm_price`, `gru_price` | **team LSTM / GRU** (2 x 64, dropout 0.2, 60-day window, joint 1/5/20-day head) | daily returns |
| `lstm_basis` | **economic LSTM** (same architecture) | daily returns + futures basis |
| `futures_forecast` | futures price as the forecast (Alquist & Kilian 2010) | basis |
| **`ridge_basis_roll8`** | **primary**: one-feature ridge on the basis, 8-year rolling window, no drift | basis |
| `ridge_basis`, `ridge_basis_smooth` | same with an expanding window / 5-day mean basis | basis |
| `ridge_curveonly`, `ridge_basis_curve` | ridge on the EIA curve (not deployable after 2024-04) | basis + slopes |

## 5. Methodological improvements over the original team pipeline

* **The futures basis as an input**, motivated by the theory of storage (Working 1949; Fama & French 1987): the only
  information set, out of 38 searched candidates and three later phases, that beat the RW.
* **No drift.** Models that estimate a mean return inherit the 2000-2010 oil boom; fixing the drift at zero, as the RW
  does, improved every model tested (networks: targets standardised without the training mean).
* **Leakage-free evaluation.** Annual refits, train-only scaling, lagged futures, interpolated negative price,
  truncation and perturbation tests, and causal features only (decompositions computed on full series leak).
* **Pre-registration and multiple-comparison control** for every held-out evaluation.

## 6. Final results

**Validation 2012-2022** (`results/lab/tables/val_scores.csv`; n = 2,747 origins per horizon; RW RMSE 1.556 / 3.351 / 6.707):

| Model | RMSE 1 / 5 / 20 days | MAE 20 days | Gain vs RW 1 / 5 / 20 days | Gain vs ridge (pp) 20 days | CW p vs RW 1 / 5 / 20 |
|---|---|---|---|---|---|
| random walk | 1.556 / 3.351 / 6.707 | 5.118 | - | -1.38 | |
| rolling ARIMA(1,1,1) | 1.555 / 3.351 / 6.733 | 5.133 | +0.03 / -0.01 / -0.04% | -1.42 | 0.21 / 0.48 / 0.87 |
| team LSTM (returns) | 1.556 / 3.365 / 6.842 | 5.194 | -0.05 / -0.42 / -1.65% | -3.03 | 0.50 / 0.69 / 0.93 |
| team GRU (returns) | 1.556 / 3.352 / 6.824 | 5.163 | 0.00 / -0.05 / -1.39% | -2.77 | 0.25 / 0.19 / 0.66 |
| **economic LSTM (returns + basis)** | 1.556 / 3.353 / 6.718 | 5.073 | -0.05 / -0.08 / **+0.19%** | -1.19 | 0.050 / 0.034 / 0.075 |
| futures price as forecast | 1.616 / 3.327 / 6.672 | 5.073 | -3.86 / +0.71 / +0.88% | -0.50 | 0.026 / 0.004 / 0.004 |
| **basis ridge, 8-year window (primary)** | 1.553 / 3.331 / 6.638 | 5.048 | **+0.15 / +0.59 / +1.38%** | 0 | **0.013 / 0.001 / 0.002** |
| smoothed-basis ridge | 1.554 / 3.334 / 6.631 | 5.034 | +0.11 / +0.50 / +1.49% | +0.11 | 0.029 / 0.005 / 0.010 |
| curve ridge (EIA, not deployable) | 1.553 / 3.321 / 6.589 | 5.012 | 0.00 / +0.68 / +1.76% | +0.38 | 0.043 / 0.003 / 0.007 |

Validation was used for selection: after Holm correction over all 36 validation tests only the basis ridge at 5 days
is significant (adjusted p = 0.049).

**Held-out periods for the primary model** (pre-registered family; Holm within it; `*_scores.csv`):

| Period | Status | Gain vs RW 1 / 5 / 20 days | CW p (Holm) 1 / 5 / 20 |
|---|---|---|---|
| 1990-1999 | never used before; EIA basis | **+0.51** / +0.23 / -0.54% | **0.005** / 0.055 / 1.0 |
| 2004-2011 | never evaluated before | **+0.59 / +0.82** / +0.36% | **0.013 / 0.013** / 0.20 |
| 2023-2026 | examined before | +0.05 / +0.04 / +3.23% | 0.63 / 0.63 / 0.57 |

The team GRU on the same periods: -0.71 / -1.84 / -7.94% (2004-2011), -0.47 / -2.53 / -12.8% (2023-2026),
+0.15 / +0.66 / -1.02% (1990-1999).

## 7. Statistical significance and what is (not) claimed

* **Supported:** the basis ridge beats the RW at **1 day** in two independent decades (1990-1999, 2004-2011; Holm
  p = 0.005 and 0.013), and at 5 days in 2004-2011. The gains are small (about 0.5% RMSE).
* **Not supported:** the 20-day gain (positive in validation and 2023-2026, negative in the 1990s); any advantage of
  the economic LSTM over the ridge (DM p 0.26 at 5 days and 0.15 at 20 days over 2012-2022; it loses on average).
* **Deep learning:** adding the futures basis lifts the team LSTM by 1.8 percentage points at 20 days (from -1.65% to
  +0.19% vs RW), but no LSTM/GRU beats the RW significantly or the basis ridge.

**Extension (retrospective, 1990-2023; `python 30_forecast_lab.py horizons`, `results/lab/tables/horizons.csv`).**
Predictability grows with the horizon: the maturity-matched futures forecast (contract 1, 2, 4) improves RMSE on h-day
log returns by +1.75% / +3.01% / +4.22% at 5 / 21 / 63 trading days (CW p 0.012 / 0.004 / 0.001, daily origins;
+1.87% at 1 month and +3.10% at 3 months on non-overlapping monthly origins). Small LSTM/GRU, residual, multi-frequency
and published architectures did not beat it at those horizons either (`EXPERIMENTS.md`).

## 8. Limitations and conclusions

* All historical periods are now examined; an independent test needs new data. `python 30_forecast_lab.py forecast`
  logs frozen forecasts (RW, ARIMA, basis ridge, economic LSTM) with a code hash, and `live-score` scores them later.
* The full futures curve after April 2024 is not free (available through LSEG/Datastream, e.g. GWU's subscription).
* Gains are statistically detectable only over long samples and are economically small.
* **Conclusion.** Daily WTI prices are close to a random walk. The only robust predictor found is the futures basis;
  a one-feature ridge uses it best. Deep learning learns from the basis but does not beat the linear model; the main,
  well-supported result for the project is that the random walk is very hard to beat.

## 9. Reproduce

```bash
cd Code
pip install -r requirements.txt                          # CUDA build of torch for the GPU (see file)
python 30_forecast_lab.py data                           # feature store from data/lab/raw
python -m pytest tests/test_lab.py -q                    # 14 leakage and reproducibility tests
python 30_forecast_lab.py run ridge_basis_roll8 lstm_basis gru_price lstm_price arima --period val --force
python 30_forecast_lab.py run lstm_basis --period val --force --save-models   # checkpoints: results/lab/checkpoints/val/lstm_basis/
python 30_forecast_lab.py report --period val            # also: --period pre | early | final
python 30_forecast_lab.py horizons                       # 5/21/63-day extension
```

Saved predictions reproduce exactly for the networks, ARIMA and XGBoost (GPU, A10G) and within 4e-15 for the ridges.

## 10. References

Alquist & Kilian (2010) *JAE* 25(4); Alquist, Kilian & Vigfusson (2013) *Handbook of Economic Forecasting* 2A;
Ellwanger & Snudden (2023) *Energy Journal* 44(4); Fama & French (1987) *Journal of Business* 60(1); Working (1949) *AER*
39(6); Clark & West (2007) *J. Econometrics* 138(1); Diebold & Mariano (1995) *JBES* 13(3); Holm (1979) *Scand. J. Stat.*
6(2); Hochreiter & Schmidhuber (1997) *Neural Computation* 9(8); Cho et al. (2014) GRU, EMNLP.
