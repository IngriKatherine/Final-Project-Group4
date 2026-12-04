# Adaptive forecast combination with an oil-fundamentals model (EXPLORATORY)

Branch `aditi-shukla`. A separate experiment: nothing in the GDELT experiments
(`README_gdelt.md`, `results/gdelt/`, `results/gdelt_attention/`) or in the team's pipeline was changed.
Their saved predictions are reused read-only.

**Result in one line:** neither combination beats the random walk. The pre-registered primary
method (constrained weights anchored to the random walk) is significantly *worse* than the
random walk at 5 days in 2023-2025, and the new oil-fundamentals model is significantly worse at all
three horizons. No weights, features or settings were changed after seeing these results.

## 1. Question and status of the evaluation periods

Can an adaptive combination of the random walk (RW), ARIMA, the price-only GRU, the GDELT-attention
models and a new oil-fundamentals model beat the RW at 1, 5 and 20 trading days?

The 2023-2025 test period and the 2026 holdout were **both examined in earlier experiments**, and the
audit that motivated this experiment looked at existing predictions in those periods. The
results below are therefore pseudo-out-of-sample. To limit the damage every design choice was fixed
in `hybrid_config.yaml` and hashed in `results/hybrid/PREREGISTRATION.txt` before any combination was
computed, and only one primary method was run. A clean test needs forecasts made after 2026-12-04.

## 2. Why a combination was worth trying, and why little was expected

Audit of the saved predictions (2022 validation, 2023-2025, 2026; GRU seeds averaged):

* Members disagree: pairwise forecast correlations are mostly -0.2 to 0.5.
* But every member's error correlates 0.92-1.00 with the RW error. Forecast variance is 1-45% of the
  return variance, and the correlation of forecasts with realised returns is between -0.19 and +0.34,
  changing sign between years. For example, the best weight on the price-only GRU at 5 days was +2.26
  in 2022 and -0.42 in 2023-2025.
* So the diversity is mostly noise. A combination can at best shrink toward the RW. Weights
  estimated on 2022 by a meta-learner (stacking) would have been unstable, so stacking was ruled out.

## 3. Choosing the weighting method (before running)

| Method | Treats correlated errors | Can shrink to RW | Estimation noise | Verdict |
|---|---|---|---|---|
| Unconstrained optimal weights (Granger & Ramanathan 1984) | yes | yes | extreme: error correlations ~0.99 make the covariance nearly singular (2022 weights of -7 to -108 on ARIMA) | rejected |
| Inverse-MSE (Bates & Granger 1969; Baumeister & Kilian 2015) | no, assumes uncorrelated errors | no: all members have MSE within a few % of the RW, so weights are ~1/7 each and harmful members keep ~13% | very low | comparator |
| **Constrained least squares anchored to the RW (`cls_rw`)** | yes | yes: weights are 0 when no member had positive covariance with outcomes | moderate: the constraints act as shrinkage | **primary** |

`cls_rw`: at each origin t, over the last 250 forecasts whose outcomes are known at t,

    min_w  sum_s (y_s - sum_i w_i f_{i,s})^2   s.t.  w_i >= 0,  sum_i w_i <= 1,

where y is the realised h-step log return and f_i the member forecasts. The RW forecasts a zero return,
so its weight is 1 - sum(w). This is simplex-constrained Granger-Ramanathan regression with the RW
as the anchor, in the spirit of constrained combination (Conflitti, De Mol & Giannone 2015) and
shrinkage toward a prior weight vector (Diebold & Pauly 1990), with the prior being "all weight on
the RW". The non-negativity and sum constraints act as shrinkage of the error covariance (the
argument of Jagannathan & Ma 2003). No extra penalty was added: it would need a tuning parameter, and
the only data to tune it on (2022) is the warm-up window. The solver enumerates every support (k = 6
members gives 63 supports) and is exact. It was checked against `scipy` trust-constr on 200 random
problems.

Fixed settings: window 250 realised forecasts (about one trading year), at least 100 required,
weights re-estimated at every origin, loss on log returns. Members: every model already run, **none
dropped**. Removing the GDELT-attention GRU or Ridge because they failed in 2023-2025 would have
been selection on test results.

## 4. The oil-fundamentals model (`ridge_fund`)

Ridge on a 30-day window of 7 inputs. It uses exactly the samples, splits, training-only scaling,
April 2020 exclusion and alpha grid {1, 10, 100} (chosen on 2022) of `ridge_news`, through
`oilfc.gdelt.build_gdelt_datasets` and `oilfc.gdelt_bench.fit_ridge`.

| Input | Definition | Source | Timing at row t |
|---|---|---|---|
| r_wti | WTI log return | FRED DCOILWTICO (`levels.csv`) | day t (the target's own base price) |
| brent_wti | log(Brent / WTI) | FRED DCOILBRENTEU | day t-1 |
| crack_ho | log(42 x NY Harbor ULSD / WTI) | FRED DHOILNYH | day t-1 |
| crack_gas | log(42 x NY Harbor gasoline / WTI) | FRED DGASNYH (new) | day t-1 |
| inv_chg4 | 4-week log change of US commercial crude stocks | EIA WCESTUS1 (new) | week ending W used from W+6, then 1 row lag, so from Friday W+7 |
| inv_gap | log stocks minus the mean of the same ISO week in the previous 5 years | EIA WCESTUS1 | same as above; past years only |
| log_ovx | log CBOE crude-oil volatility index (market regime) | Yahoo ^OVX | day t-1 |

These are the product-spread and inventory predictors of Baumeister & Kilian (2015) plus OVX as a
regime indicator.

**Publication timing.**
* Brent is a London assessment, OVX closes at 16:15 ET, and spot product prices are end of day. To
  avoid any doubt about the 14:30 ET WTI settlement, every non-WTI daily series is lagged one
  trading row.
* EIA stocks are released Wednesday 10:30 ET (Thursday in holiday weeks). The rule above leaves a
  margin of two days.
* Nothing is forward-filled for more than 10 rows, and there are no missing values from 2017 on.

**Left out on purpose.**
* The GPR index in `levels.csv` is published weekly and revised. Its d+1 alignment there is not
  point-in-time (see `oilfc/cra_gpr.py`), and it is not an oil fundamental.
* The WTI futures curve (EIA RCLC1-4, the Baumeister-Kilian futures-spread model) stops in April 2024.
* Kilian's real-activity index is monthly and revised.

**Known before running (from inputs only, not outcomes):** the crack spreads drift like the GDELT
news share. crack_ho averages 0.27 in 2017-2021, 0.31 in 2023-2025 and 0.57 in 2026, two
training SDs above.

## 5. Leakage checks (`tests/test_hybrid.py`, 11 pass)

* Inventories for week W do not affect any row before W+7 (perturbation test, three weeks).
* Brent, heating oil, gasoline and OVX changed on day t0 and later leave rows up to t0 unchanged.
* No missing fundamentals in the sample.
* Combination, both methods: perturbing every outcome and forecast not yet realised at origin t
  leaves the combined forecast at t unchanged.
* `cls_rw` returns pure RW weights when members point the wrong way.

`ridge_fund` produces exactly the members' samples (train 1189/1181/1151, val 251, test 746, holdout
221), and `27_hybrid_combination.py` asserts identical origins for every member.

## 6. Results

RMSE in USD/bbl. R2_OS is out-of-sample R² relative to the RW. 2023-2025: n = 746. 2026: n = 221.
Full tables: `results/hybrid/tables/`.

**2023-2025 (primary period, examined before)**

| Model | RMSE h=1 | R2_OS | RMSE h=5 | R2_OS | RMSE h=20 | R2_OS |
|---|---|---|---|---|---|---|
| Random walk | 1.4543 | 0 | 3.2433 | 0 | 5.2274 | 0 |
| ARIMA | 1.4544 | -0.0001 | 3.2434 | -0.0001 | 5.2275 | -0.0001 |
| GRU price-only | 1.4548 | -0.0007 | 3.3084 | -0.041 | 5.2729 | -0.018 |
| XGBoost + attention | 1.4533 | +0.0013 | 3.2380 | +0.0033 | 5.3377 | -0.043 |
| ridge_fund (new) | 1.5907 | -0.197 | 3.7018 | -0.303 | 6.4589 | -0.527 |
| **cls_rw (primary)** | 1.4613 | -0.0096 | 3.3081 | -0.040 | 5.3871 | -0.062 |
| inverse_mse (comparator) | 1.4669 | -0.017 | 3.2902 | -0.029 | 5.3019 | -0.029 |

**2026 (secondary, examined before)**

| Model | RMSE h=1 | R2_OS | RMSE h=5 | R2_OS | RMSE h=20 | R2_OS |
|---|---|---|---|---|---|---|
| Random walk | 3.7250 | 0 | 7.5993 | 0 | 14.2763 | 0 |
| cls_rw | 3.7468 | -0.012 | 7.6744 | -0.020 | 14.4872 | -0.030 |
| inverse_mse | 3.7502 | -0.014 | 7.5546 | +0.012 | 14.2330 | +0.006 |
| ridge_fund | 4.0266 | -0.169 | 8.1249 | -0.143 | 16.5769 | -0.348 |

**Significance.** Diebold-Mariano (HLN, Bartlett) and Clark-West one-sided vs the RW, Holm over the
3 horizons within each family. DM > 0 means the RW is more accurate.

| Family | Period | h=1 | h=5 | h=20 |
|---|---|---|---|---|
| cls_rw vs RW (PRIMARY), DM Holm p | 2023-2025 | 0.074 (worse) | **0.017 (worse)** | 0.27 |
| cls_rw vs RW, CW Holm p | 2023-2025 | 1.0 | 1.0 | 0.84 |
| inverse_mse vs RW, DM Holm p | 2023-2025 | 0.094 (worse) | 0.065 (worse) | 0.52 |
| ridge_fund vs RW, DM Holm p | 2023-2025 | **<0.001 (worse)** | **<0.001 (worse)** | **0.006 (worse)** |
| ridge_fund vs RW, CW p (raw / Holm) | 2023-2025 | 0.61 / 1.0 | 0.53 / 1.0 | 0.064 / 0.19 |
| cls_rw vs RW, DM Holm p | 2026 | 0.36 | 0.54 | 0.54 |
| inverse_mse vs RW, CW Holm p | 2026 | 0.61 | 0.61 | 0.61 |
| cls_rw vs GRU price-only, DM Holm p | 2023-2025 | 0.14 | 0.99 | 0.96 |
| cls_rw vs inverse_mse, DM Holm p | 2023-2025 | 0.84 | 0.84 | 0.84 |

No combination and no member is significantly better than the RW in either period.

**Weights** (`weights_by_year.csv`). `cls_rw` weights jump from year to year, and the RW weight is
often near 0. In 2025, for example, XGBoost gets 0.81 at h=1 and 0.71 at h=5, against 0.01-0.44 in
other years. `inverse_mse` weights stay within 0.07-0.17 of each other, close to equal.

## 7. Interpretation

* **Why the primary method lost.** With no stable signal, fitting 6 weights to 250 overlapping
  outcomes finds spurious positive covariance. The estimated weights then move the forecast away
  from the RW and pay for it out of sample. For h = 20 the 250 outcomes are only ~12
  non-overlapping ones. This is the forecast-combination puzzle (Smith & Wallis 2009): estimated
  weights lose to simple ones when estimation error dominates. The constraints limited the damage but
  did not remove it.
* **The comparator did less damage** because its weights are nearly equal. It is still not better
  than the RW. Its small 2026 gains at h=5 and h=20 (+1.2%, +0.6%) are not significant.
* **The fundamentals model has some direction but no usable accuracy.** At h=20 its Clark-West
  statistic is positive (raw p = 0.064), but its forecasts are too large and noisy: R2_OS is -53%.
  2022 validation picked the strongest penalty of the pre-set grid at every horizon, and even that
  was worse than a constant forecast on 2022. The drift of the crack spreads in 2026 makes it worse.
* **Overall:** across the price-only GRU, the GDELT-attention models, oil fundamentals and two
  combination rules, nothing beats the random walk at 1, 5 or 20 trading days in 2023-2026. This is
  consistent with the literature on daily oil prices. The gains Baumeister & Kilian report are for
  monthly forecasts.

## 8. Limitations

* Both evaluation periods were examined before this experiment, so p-values are optimistic.
* Warm-up weights for early 2023 use 2022 forecasts. 2022 was the validation year for Ridge alpha,
  XGBoost early stopping and GRU early stopping, so those forecasts are slightly optimistic. The
  effect ends once the 250-forecast window has moved past 2022 (early 2024).
* Window length (250) and the alpha grid were fixed a priori, not tuned. Other fixed choices could
  give different numbers. Trying them now would be selection on examined data.
* The EIA weekly stock file is the current vintage (revisions to weekly data are small). FRED spot
  series are not point-in-time either.
* Overlapping h=5 and h=20 forecasts give few independent observations. DM uses HAC variance with
  h-1 lags.
* Not tried, by design: stacking meta-learners, regime-switching weights, CP-AdaRNN, extra
  penalties, member selection.
* The only code change after the config was written and before the combination was run: the first
  solver (SLSQP) failed numerically in a unit test and was replaced by the exact enumeration solver.
  This was a numerical fix, not a design change.

## 9. Reproduce

    cd Code
    python -m pytest tests/test_hybrid.py -q
    python 27_hybrid_combination.py --fit        # ridge_fund (seconds)
    python 27_hybrid_combination.py --combine    # both combinations + tables (~20 s)

Files: `hybrid_config.yaml`, `oilfc/hybrid.py`, `27_hybrid_combination.py`, `tests/test_hybrid.py`,
`data/hybrid/raw/` (inputs with SHA-256 in `README.txt`), `results/hybrid/` (predictions with
per-origin weights, tables, `PREREGISTRATION.txt`).

## 10. References

* Baumeister, C. & Kilian, L. (2015). Forecasting the real price of oil in a changing world: a forecast
  combination approach. *JBES* 33(3). https://doi.org/10.1080/07350015.2014.949342
* Bates, J. & Granger, C. (1969). The combination of forecasts. *Operational Research Quarterly* 20(4).
* Granger, C. & Ramanathan, R. (1984). Improved methods of combining forecasts. *Journal of Forecasting* 3(2).
* Diebold, F. & Pauly, P. (1990). The use of prior information in forecast combination. *IJF* 6(4).
* Conflitti, C., De Mol, C. & Giannone, D. (2015). Optimal combination of survey forecasts. *IJF* 31(4).
* Jagannathan, R. & Ma, T. (2003). Risk reduction in large portfolios: why imposing the wrong
  constraints helps. *Journal of Finance* 58(4).
* Smith, J. & Wallis, K. (2009). A simple explanation of the forecast combination puzzle. *OBES* 71(3).
* Timmermann, A. (2006). Forecast combinations. *Handbook of Economic Forecasting* 1.
* Clark, T. & West, K. (2007). Approximately normal tests for equal predictive accuracy in nested
  models. *J. Econometrics* 138(1).
* Diebold, F. & Mariano, R. (1995), and Harvey, Leybourne & Newbold (1997), the small-sample DM correction.
* Considered and not used: Boubaker, Liu & Zhang (2022), CP-AdaRNN, *Annals of OR*
  (https://ideas.repec.org/a/spr/annopr/v345y2025i2d10.1007_s10479-022-05004-8.html). Du et al.
  (2021), AdaRNN, CIKM (https://arxiv.org/abs/2108.04443, code: github.com/jindongwang/transferlearning).
  Ma, Wang & Cheng (2026), stacking with mixed-frequency predictors, *J. Futures Markets*
  (https://doi.org/10.1002/fut.70139). Reasons are in section 2.
