# Beating the random walk for WTI: research summary

Branch `aditi-shukla`. Every candidate, including the failures, is listed in
[`EXPERIMENTS.md`](EXPERIMENTS.md). The team pipeline (scripts 01-08) and the issue #10 work
(15-21) are unchanged.

## Bottom line

* **One information source genuinely improves on the random walk (RW): the WTI futures term
  structure**, here the gap between the front-month futures price and the spot price (the basis).
  A one-feature, drift-free ridge regression on it:
  * In **1990-1999**, a decade no experiment had used (pre-registered, run once), it beats the RW at
    1 day (+0.51%, Holm p = 0.005, 8 of 10 years) and 5 days (+0.23%, p = 0.055), but **not at 20 days
    (-0.54%)**.
  * In **2004-2011**, a period no experiment had ever evaluated, it beats the RW at 1 day (+0.59%
    RMSE) and 5 days (+0.82%). Both are significant after Holm correction (p = 0.013). At 20 days it
    gains +0.36%, better in 8 of 8 years (p = 0.20).
  * In **validation 2012-2022** it gains +0.15% / +0.59% / +1.38%.
  * In **2023-2026** (already examined in earlier experiments) it gains +0.05% / +0.04% / +3.23%.
    None of these is significant: this period can only detect MSE gains above about 10%.
* **The gains are real but small, and robust only at short horizons.** The 1-day gain is significant
  in two independent decades (1990s, 2004-2011); 5 days is positive in every period; the 20-day gain
  (0.4-3% elsewhere) did not replicate in the 1990s.
* **Nothing else beat the RW**, out of 38 candidates. That includes:
  * deep architectures: GRU, TCN, PatchTST, N-HiTS, DLinear, multi-task GRU;
  * decomposition hybrids: wavelet, VMD, EMD;
  * cross-asset and oil-fundamental predictors: inventories, real activity;
  * news sentiment: SF Fed index, GDELT attention.
  Adding market features to networks hurt by 10-34% at 20 days.
* **Deep learning with the basis (Phase B, section 6a).** Giving the LSTM the basis turns it from
  worse than the RW to better at every validation horizon (+0.83% at 20 days vs -1.65% without), but
  no neural design (LSTM with economic inputs, ridge + LSTM residual, LSTM trust gate, ridge/LSTM
  combination) improves on the one-feature ridge. Better economic specifications (maturity-adjusted or
  asymmetric basis) did not either.
* **Oil news does not help (Phase C, section 6b).** Two news sources (EIA *This Week in Petroleum*
  2002-2023; 54,512 FNSPID oil headlines 2007-2020) and three representations (economic events
  classified by NLI with theory signs, FinBERT, news volume) in LSTM, GRU, gated hybrid and ridge
  models: no candidate passes, and adding news makes the networks worse than the same network without
  news (by 0.4 to 5.4 pp on average).
* **Removing the drift matters.** Models that estimate a mean return inherit the 2000-2010 oil
  boom and lose to the RW. Fixing the drift at zero, as the RW does, improved every model tested.

## 1. Question and benchmark

Forecast the EIA Cushing WTI spot price (FRED `DCOILWTICO`) 1, 5 and 20 trading days ahead. The
benchmark is the no-change forecast, P(t+h) = P(t). Accuracy is RMSE on price levels. The decision
metric is rel = 1 - RMSE / RMSE_RW.

## 2. Pipeline

| File | Role |
|---|---|
| `30_forecast_lab.py` | the only entry point: `data`, `run CAND... --period val/final/early`, `report` |
| `lab_config.yaml` | data sources, timing rules, protocol, pre-registered held-out family, candidates |
| `oilfc/lab/data.py` | download (with checksums) and the feature store, all timing rules in one place |
| `oilfc/lab/protocol.py` | rolling-origin annual refits shared by every model |
| `oilfc/lab/models.py` | ridge, XGBoost, futures forecast, GRU and LSTM (team `RNNForecaster` + `oilfc.train.train_model`) |
| `oilfc/lab/evaluate.py` | metrics and tests (reuses `oilfc/metrics.py`, `oilfc/cra_metrics.py`) |
| `tests/test_lab.py` | leakage tests (11) |
| `results/lab/` | predictions per period, score tables, pre-registration hashes, figure |

```bash
cd Code
pip install -r requirements.txt
python 30_forecast_lab.py data                         # raw data (only what is missing) + feature store
python -m pytest tests/test_lab.py -q
python 30_forecast_lab.py run ridge_basis_roll8 --period val    # or final / early / pre
python 30_forecast_lab.py run lstm_price --period val --save-models   # checkpoints per refit year and seed
python 30_forecast_lab.py report --period early
```

Everything reproduces: every saved forecast in all four periods was regenerated after each cleanup
(GRU and LSTM on the GPU and all 1990s forecasts exactly; ridge within 4e-15, floating-point rounding).

## 3. Protocol and integrity

* **Rolling origin.** For evaluation year Y, a model trains on targets dated up to the end of Y-2,
  tunes on Y-1 (ridge alpha, XGBoost trees, GRU early stopping) and forecasts every origin whose
  target falls in Y. Samples are assigned by target date, and scalers use training rows only.
* **Periods.**
  * Selection used only 2012-2022.
  * The model family for held-out testing was fixed and hashed in
    `results/lab/tables/final_preregistration.txt` before 2023-2026 was run. 2023-2026 is reported as
    **examined**, since earlier experiments looked at it.
  * 2004-2011 had only ever been training data, so I added it as a further held-out period for the
    same fixed family, with its own hash.
  * 1990-1999 had never been used by any experiment. FRED spot was extended back to 1986 (the
    download refuses to extend if any stored value changes; 8,594 overlapping days were identical).
    Yahoo's CL=F starts in 2000, so the period uses EIA's contract-1 settlement for the basis
    (correlation 0.997 with Yahoo where both exist). The family was pre-registered (hash matches
    commit `fcd29b6`) and run once.
* **Timing.**
  * Futures prices enter with a one-day lag.
  * WTI features use prices up to the forecast day.
  * In the search, the other daily series were also lagged one day. EIA inventories entered 7 days
    after the week ended (released Wednesday), Kilian's real-activity index 3 months after the month,
    and the SF Fed sentiment index 7 days later.
  * Windowed VMD and EMD were recomputed at every origin on the trailing 250 days. The a-trous wavelet
    is causal by construction.
* **Leakage tests.**
  * Truncation: the feature store built from raw data cut at a date equals the full store up to
    that date.
  * Publication lags (a futures price reaches only the next row).
  * Split boundaries.
  * Forecasts are unchanged when all later prices are perturbed.
  * The search version also checked inventory and real-activity release lags and decompositions.
* **April 2020.** The −$36.98 print is interpolated. Training and validation windows touching it are
  dropped, and forecasts whose base or target is that day are not scored.
* **Multiple comparisons.**
  * Holm over all 114 validation tests: nothing survives; the smallest adjusted p is 0.15.
  * Holm over the 12 pre-registered held-out tests per period: two survive in 2004-2011, one in
    1990-1999 (1 day, p = 0.005).
  * Clark-West tests predictive content against the nested RW. A significant CW with a negative RMSE
    gain (the raw futures forecast at 1 day) means the signal is real but over-applied.

## 4. Research prioritisation (literature, data and cost) and what happened

| Approach | Evidence before testing | Data | Cost | Outcome |
|---|---|---|---|---|
| Futures term structure / basis | theory of storage (Working 1949; Fama & French 1987); futures-based oil forecasts (Alquist & Kilian 2010) | EIA curve 1985-2024-04; Yahoo front month to 2026 | minutes | **only robust signal** |
| Forecast shrinkage / drift removal | no-change forecasts hard to beat (Alquist, Kilian & Vigfusson 2013) | - | minutes | adopted for all models |
| Oil fundamentals (inventories, surprises, real activity) | monthly evidence (Baumeister & Kilian 2015) | EIA weekly, FRED `IGREA` | minutes | reject (-6% at 20 days) |
| Cross-asset (Brent spread, cracks, dollar, equities, VIX, rates, commodity FX) | mixed; mostly contemporaneous | FRED, Yahoo | minutes | reject |
| News sentiment | GDELT tone blocked (HTTP 429); SF Fed index is general-economy | SF Fed daily | minutes | reject |
| Decomposition hybrids (wavelet, VMD, EMD + GRU/ridge/XGB) | large published gains, but usually from decomposing the full series (look-ahead) | prices | 1-2 h | reject when done leakage-free |
| Deep sequence models (GRU, TCN, PatchTST, N-HiTS, DLinear) | linear and naive baselines often win on financial series (Zeng et al. 2023) | prices (+ market) | GPU minutes | reject |
| Multi-task (return, direction, volatility) | weak | prices | minutes | reject (-12% at 20 days) |
| Distribution shift (annual refit, 8-year rolling window, RevIN) | AdaRNN-type methods (Du et al. 2021) | - | minutes | rolling window kept in the primary; RevIN rejected |
| TFT, CEEMDAN, CP-AdaRNN | see `EXPERIMENTS.md` | - | high | not run: all cheaper relatives failed |

## 5. The retained model

**Architecture.**

    basis(t) = log F1(t-1) - log S(t-1)                 F1: NYMEX front-month settlement (Yahoo CL=F), S: EIA spot
    forecast:  log S(t+h) - log S(t) = b_h * clip(z(basis(t)), +-5)      (no intercept)
    b_h:       ridge, alpha chosen on the previous year, refitted every year on the last 8 years

* **Mechanism.** When futures trade above spot (contango), spot tends to rise toward futures;
  in backwardation it tends to fall.
* **Spot, not futures, is predicted.** The basis predicts spot changes with a slope of about 1 at
  5 days, and futures returns much less, as the theory of storage implies.
* **Not an artifact.**
  * It isn't a contract-roll effect: the gain is larger away from expiry.
  * It isn't stale spot data: futures returns do not lead spot returns.
* **Stability.** The coefficient is positive in every one of 15 annual refits.
* **Data.** Yahoo `CL=F` matches EIA's contract-1 settlements (basis correlation 0.997) and is
  available to 2026. The full curve (EIA, to April 2024) is slightly stronger in validation
  (+1.76% at 20 days) but cannot be deployed for 2024-2026 without paid data.

![Yearly RMSE gain](results/lab/figures/primary_by_year.png)

**Failure case.** In mid-2024 Cushing spot traded about 2% above the front futures for weeks.
The model expected spot to fall back, prices rose instead, and 2024 lost 4.9% at 5 days.

## 6. Held-out results against all benchmarks

RMSE in USD/bbl. rel = RMSE gain vs the RW. p = Clark-West vs the RW, Holm-adjusted within the
pre-registered family (benchmarks: raw p).

**2004-2011 (never evaluated before, n = 1,830 per horizon)**

| Model | h=1 RMSE | rel | p | h=5 RMSE | rel | p | h=20 RMSE | rel | p |
|---|---|---|---|---|---|---|---|---|---|
| Random walk | 1.874 | | | 4.087 | | | 8.066 | | |
| **ridge_basis_roll8 (primary)** | 1.863 | +0.59% | **0.013** | 4.054 | +0.82% | **0.013** | 8.036 | +0.36% | 0.20 |
| ridge_basis | 1.863 | +0.58% | **0.013** | 4.054 | +0.82% | **0.013** | 8.034 | +0.40% | 0.20 |
| futures price as forecast | 1.888 | -0.75% | 0.013 | 4.023 | +1.58% | **0.035** | 8.018 | +0.60% | 0.15 |
| AR(1) | 1.872 | +0.06% | 0.27 | 4.087 | 0.00% | 0.20 | 8.081 | -0.19% | 0.74 |
| XGBoost, technical | 1.873 | +0.02% | 0.15 | 4.100 | -0.30% | 0.12 | 8.149 | -1.03% | 0.28 |
| GRU, team architecture (3 seeds) | 1.887 | -0.71% | 0.59 | 4.162 | -1.84% | 0.56 | 8.707 | -7.94% | 0.92 |

**1990-1999 (never used before, n = 2,223 per horizon; EIA front-month basis)**

| Model | h=1 RMSE | rel | p | h=5 RMSE | rel | p | h=20 RMSE | rel | p |
|---|---|---|---|---|---|---|---|---|---|
| Random walk | 0.618 | | | 1.244 | | | 2.210 | | |
| **ridge_basis_roll8 (primary)** | 0.615 | +0.51% | **0.005** | 1.241 | +0.23% | 0.055 | 2.222 | -0.54% | 1.0 |
| ridge_basis | 0.615 | +0.52% | **0.005** | 1.241 | +0.25% | 0.055 | 2.221 | -0.51% | 1.0 |
| futures price as forecast | 0.636 | -2.92% | 0.021 | 1.245 | -0.07% | 0.055 | 2.198 | +0.52% | 0.16 |
| AR(1) | 0.618 | +0.05% | 0.28 | 1.240 | +0.37% | 0.018 | 2.212 | -0.09% | 0.78 |
| XGBoost, technical | 0.618 | -0.07% | 0.086 | 1.270 | -2.07% | 0.40 | 2.266 | -2.52% | 0.41 |
| GRU, team architecture (3 seeds) | 0.617 | +0.15% | 0.010 | 1.236 | +0.66% | 0.002 | 2.233 | -1.02% | 0.80 |
| LSTM, team architecture (5 seeds) | 0.618 | -0.01% | 0.11 | 1.244 | -0.02% | 0.063 | 2.229 | -0.87% | 0.79 |

Benchmark p values are raw (outside the pre-registered family); no claim is made from the GRU's
5-day result.

**2023-2026 (examined before, n = 976 per horizon)**

| Model | h=1 rel | h=5 rel | h=20 rel | h=20 p |
|---|---|---|---|---|
| **ridge_basis_roll8** | +0.05% | +0.04% | **+3.23%** | 0.57 |
| ridge_basis | -0.46% | -0.18% | +3.24% | 0.63 |
| futures price as forecast | -18.1% | -1.73% | +2.74% | 0.63 |
| AR(1) | +0.03% | -0.12% | -0.01% | 0.73 |
| XGBoost, technical | -0.03% | -1.28% | -3.30% | 0.95 |
| GRU, team architecture | -0.47% | -2.53% | -12.8% | 0.90 |

* **Sub-periods.** For the primary, 2023-2025 gives +0.03% / -1.32% / +0.31% and 2026 gives
  +0.06% / +0.86% / +4.47%.
* **Earlier ARIMA results.** ARIMA(1,1,1) in earlier experiments was within 0.01% of the RW.
* **Monthly, non-overlapping origins** (20-day forecasts made at month-end only): +0.15% in
  validation and +5.3% in 2023-2026 (CW p = 0.047).

**Combined evidence.** I added this after seeing the results, so it is post-hoc. Stouffer's method
combines CW evidence over the two periods not used for selection, Holm-adjusted over 12 tests.
For the primary it gives p = 0.010 / 0.008 / 0.046 at 1 / 5 / 20 days
(`results/lab/tables/heldout_combined_posthoc.csv`).

**Significance vs size.** At 1-5 days the improvement is statistically significant over 2004-2011
but below 1% RMSE. At 20 days the gain is larger (up to 3-4% in some years) but noisier. No
single period has the power to confirm it.

## 6a. Phase B: can deep learning use the basis better? (validation 2012-2022)

Pre-registered before any run (`EXPERIMENTS.md`): candidates, thresholds (accept if the mean gain over
`ridge_basis_roll8` is at least 0.10 pp, no horizon worse by more than 0.10 pp, better in 6 of 11 years
at 2 or more horizons, and every neural seed at least as good on average; reject if worse on average),
5 seeds per network, and a single confirmation on 1990-1999.

| Approach | Idea | rel vs RW h1 / h5 / h20 | vs ridge_basis_roll8 | Decision |
|---|---|---|---|---|
| ridge_basis_roll8 | reference | +0.15 / +0.59 / +1.38% | | |
| maturity-adjusted basis (ridge) | spot converges to futures by expiry | +0.03 / +0.15 / +1.31% | worse at all | reject |
| asymmetric basis (ridge) | contango and backwardation differ | +0.18 / +0.42 / +0.96% | worse on average | reject |
| LSTM, returns only | team model in this protocol | -0.05 / -0.42 / -1.65% | | benchmark |
| LSTM + economic inputs | basis, maturity-adjusted basis, days to expiry, volatility | +0.09 / +0.75 / +0.83% | worse on average; seeds -1.0 to +0.6% at 20 days | reject |
| ridge + LSTM residual | the network corrects the ridge (starts at it) | +0.15 / +0.52 / -0.17% | worse at 20 days | reject |
| LSTM trust gate | (1 + tanh g) x ridge: the network learns when to trust the basis | +0.19 / +0.56 / +1.06% | worse on average | reject |
| ridge/LSTM average (post-hoc) | equal weights, nothing fitted | +0.26 / +0.91 / +1.42% | better on average, but negative with 2 of 5 seeds | no gain |

* The basis is what makes a recurrent network beat the RW, a useful course result: the same LSTM goes
  from -1.65% to +0.83% at 20 days when it sees the basis.
* The networks cannot do better than a linear use of it. The hybrids start at the ridge forecast and
  keep the trained network only if it beats the ridge on the inner validation year; the gate was kept
  in 22 of 55 refits and the residual in 39, and neither improved out of sample.
* The combination's validation edge depends on the network's random seed, and in 1990-1999 it is worse
  than the ridge at every horizon (+0.28 / -0.15 / -1.05% vs RW).
* The futures curve after April 2024 (to deploy the curve model) is not available from free sources:
  Yahoo serves live contracts only.

## 6b. Phase C: oil news and NLP (validation only; protocol fixed before any run)

**Sources.** EIA *This Week in Petroleum* (weekly analysis, 1,146 issues 2002-2023, public domain) on
validation 2012-2022; FNSPID financial headlines filtered to oil (54,512, 2007 to mid-2020, CC BY-NC 4.0)
on 2012-2019, with every comparator rerun on that window. GDELT and the SF Fed index had already failed
and were not repeated; Hugging Face oil-news sets start in 2019 or later.

**Representations.** FinBERT turned out not to be oil-directional ("Oil prices surge as OPEC agrees deep
output cuts" scores negative), and zero-shot "will oil rise or fall" only restates moves already in the
headline. The main representation is therefore **economic events** (supply disruption, supply increase,
demand strength and weakness, inventory draw and build, OPEC cut and increase) classified by a zero-shot
NLI model with the sign economic theory gives each event, frozen after a check on hand-labelled headlines
(recall 23/24). FinBERT and news volume are the comparisons.

**Alignment.** A document dated d reaches only trading rows after d (TWIP from the day after its Wednesday
release); tests inject a fake document and check that no earlier row changes.

| (gain vs RW, %) | TWIP 2012-2022, h1 / h5 / h20 | FNSPID 2012-2019, h1 / h5 / h20 |
|---|---|---|
| ridge_basis_roll8 (reference) | +0.15 / +0.59 / +1.38 | +0.29 / +0.83 / +1.17 |
| original LSTM (returns) | -0.05 / -0.42 / -1.65 | -0.14 / -1.09 / -2.27 |
| economic LSTM (returns + basis) | -0.05 / -0.08 / +0.19 | -0.12 / -1.81 / +0.01 |
| LSTM + basis + events | -0.16 / -0.99 / -1.97 | -0.34 / -3.35 / -3.80 |
| LSTM + basis + FinBERT | -0.53 / -2.07 / -1.10 | -0.60 / -3.65 / +1.01 |
| LSTM + basis + volume | -1.33 / -5.11 / -6.09 | -0.69 / -2.82 / -2.00 |
| LSTM + basis + all news | -0.12 / -1.22 / -3.40 | -0.79 / -4.12 / -7.88 |
| GRU + basis + all news | -0.13 / -0.90 / -3.98 | -0.63 / -5.43 / -8.37 |
| ridge trust gate (LSTM) with news | +0.13 / +0.68 / +1.49 (no gain) | +0.26 / +0.78 / +1.12 |
| ridge basis + event balances | +0.14 / +0.20 / +0.69 | +0.39 / +0.07 / +0.61 |

* Every news model is rejected against the ridge and against its no-news parent. The full-news LSTM and
  GRU are worse than their parents at 20 days (raw DM p 0.014 and 0.002 on TWIP; 0.036 and 0.001 on FNSPID).
* Ablation: volume hurts most, FinBERT next, economic events least; all three are negative, and their
  combination is not better than the best single group.
* The only consistent improvement for the LSTM comes from the futures basis, not from news.

**API keys for further daily sources** (not needed for the results above):
* The Guardian Open Platform: register at <https://open-platform.theguardian.com/access/> (developer key,
  free, non-commercial; up to 500 calls a day). Set `GUARDIAN_API_KEY`.
* The New York Times: create an account at <https://developer.nytimes.com/accounts/create>, add an app
  under *My Apps* with the **Archive API** enabled, and copy its key. Set `NYT_API_KEY`.
Keys belong in environment variables, never in the repository.

## 7. Limitations

* 2023-2026 was examined before. 2004-2011 was added after the final run, though its family was
  fixed beforehand. 1990-1999 uses the EIA futures settlement for the basis instead of Yahoo.
* The 20-day result is inconsistent across periods (+3.2% in 2023-2026, +0.4% in 2004-2011, -0.5% in
  1990-1999); only the 1-day result is significant in more than one period.
* The full futures curve after April 2024 needs paid data (CME DataMine, Barchart, Databento and
  others). The deployable model uses only the front month.
* FRED and Yahoo series are current vintages. Spot and futures settlements are not revised, so
  this matters mainly for the rejected macro series.
* Overlapping 5- and 20-day forecasts reduce the number of independent observations. All tests use
  HAC variances with h-1 lags.
* The GRU benchmark uses the team's architecture with 3 seeds. No large hyperparameter searches were
  run, by design.

## 8. Recommendation for the group project

1. **Report the RW as the benchmark that deep learning did not beat.** That holds across the team's
   LSTM/GRU grid, Chronos-2, GDELT news, forecast combination and the 38-candidate search here. It is
   the main, well-supported finding.
2. **Present the term-structure ridge as the one verified improvement.** Describe it as small:
   about 0.5% RMSE at 1 day, significant in two independent decades (1990-1999 and 2004-2011);
   smaller and less certain at 5 days; not reliable at 20 days (it lost to the RW in the 1990s).
   Use `ridge_basis_roll8`, the pre-registered primary.
3. **For the deep learning part, show what the basis does for the LSTM**: it turns a network that
   loses to the RW into one that beats it at every horizon, but the best neural designs (economic
   inputs, residual correction, trust gate) still match rather than beat a one-feature linear model.
   Oil news (events, FinBERT, volume) made the networks worse; report it as a tested, negative result.
4. **Do not report** gains from decompositions, news or deep architectures. They disappear under
   leakage-free, rolling-origin evaluation.
5. **Possible extensions** (not justified within this budget):
   * a licensed futures curve (contracts 1-12, 2024 onward) to deploy the stronger curve model;
   * forecasts made from December 2026 onward, the only truly untouched test.

## 9. Data sources

| Series | Source | Used in |
|---|---|---|
| WTI spot | FRED `DCOILWTICO` (EIA), from 1986 | target, all models |
| Oil news | EIA *This Week in Petroleum* text (`data/lab/raw/twip_text.jsonl.gz`); FNSPID headlines (Dong et al. 2024, CC BY-NC 4.0; rebuilt by commit `0ec5529`) | Phase C (rejected) |
| WTI front-month futures | Yahoo `CL=F` | retained model |
| WTI futures contracts 1, 2, 4 | EIA `RCLC1d`, `RCLC2d`, `RCLC4d` (1983 to 2024-04-05) | curve models; contract 1 is the basis for 1990-1999 |
| Brent, NY Harbor heating oil and gasoline, 10-year yield, 3-month bill, CAD and NOK per USD, Kilian real activity | FRED `DCOILBRENTEU`, `DHOILNYH`, `DGASNYH`, `DGS10`, `DTB3`, `DEXCAUS`, `DEXNOUS`, `IGREA` | search (rejected) |
| Dollar index, VIX, S&P 500, XLE | Yahoo `DX-Y.NYB`, `^VIX`, `^GSPC`, `XLE` | search (rejected) |
| US commercial crude stocks | EIA `WCESTUS1` | search (rejected) |
| Daily news sentiment | FRBSF (Buckman, Shapiro, Sudhof & Wilson) | search (rejected) |

Raw files are in `data/lab/raw/` with SHA-256 checksums in `manifest.json`.

## 10. References

* Alquist, R. & Kilian, L. (2010). What do we learn from the price of crude oil futures? *Journal of Applied Econometrics* 25(4).
* Alquist, R., Kilian, L. & Vigfusson, R. (2013). Forecasting the price of oil. *Handbook of Economic Forecasting* 2A.
* Baumeister, C. & Kilian, L. (2015). Forecasting the real price of oil in a changing world. *JBES* 33(3).
* Fama, E. & French, K. (1987). Commodity futures prices: some evidence on forecast power, premiums, and the theory of storage. *Journal of Business* 60(1).
* Working, H. (1949). The theory of price of storage. *American Economic Review* 39(6). Working, H. (1960). Note on the correlation of first differences of averages in a random chain. *Econometrica* 28(4).
* Clark, T. & West, K. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1).
* Diebold, F. & Mariano, R. (1995). *JBES* 13(3). Harvey, D., Leybourne, S. & Newbold, P. (1997). *IJF* 13(2).
* Holm, S. (1979). *Scandinavian Journal of Statistics* 6(2). Pesaran, M. H. & Timmermann, A. (1992). *JBES* 10(4).
* Zeng, A. et al. (2023). Are transformers effective for time series forecasting? AAAI (DLinear).
* Nie, Y. et al. (2023). A time series is worth 64 words (PatchTST). ICLR. Challu, C. et al. (2023). N-HiTS. AAAI.
* Bai, S., Kolter, J. & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks (TCN). arXiv:1803.01271.
* Kim, T. et al. (2022). Reversible instance normalization (RevIN). ICLR. Du, Y. et al. (2021). AdaRNN. CIKM.
* Araci, D. (2019). FinBERT: financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
* Laurer, M. et al. (2023). Less annotating, more classifying (zero-shot NLI with DeBERTa-v3). *Political Analysis*.
* Dong, Z. et al. (2024). FNSPID: a comprehensive financial news dataset in time series. KDD.
* Dragomiretskiy, K. & Zosso, D. (2014). Variational mode decomposition. *IEEE TSP* 62(3). Huang, N. et al. (1998). EMD. *Proc. R. Soc. A* 454.
* Renaud, O., Starck, J.-L. & Murtagh, F. (2005). Wavelet-based combined signal filtering and prediction. *IEEE TSMC-B* 35(6).
* Lim, B. et al. (2021). Temporal Fusion Transformers. *IJF* 37(4).
* Kilian, L. (2009). Not all oil price shocks are alike. *AER* 99(3).
* Buckman, S., Shapiro, A., Sudhof, M. & Wilson, D. (2020). News sentiment in the time of COVID-19. FRBSF Economic Letter.
