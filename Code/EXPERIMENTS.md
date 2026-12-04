# Experiment tracker (WTI forecasting vs the random walk)

One line per candidate, including every failure, so nothing is re-run by accident and nothing is
reported selectively. Methodology and conclusions: [`README_research.md`](README_research.md).

* Pipeline: `30_forecast_lab.py` + `lab_config.yaml` + `oilfc/lab/`. Full search code (all
  rejected implementations): commit `85444fc`. Earlier experiments (GDELT, combination): commit `cd1f1f0`.
  Phase B (maturity/asymmetric basis, LSTM with economic inputs, anchored hybrids, combination): commit
  `17b10b8`, scores in `results/lab/tables/phaseB_scores.csv`. Phase C (oil news, NLP): commit `0ec5529`,
  `results/lab/tables/phaseC_scores.csv` and `phaseC_decisions.csv`.
* Metric: rel = 1 - RMSE / RMSE_RW on prices, by horizon (1, 5, 20 trading days). Decision on
  **validation 2012-2022 only** (11 rolling annual refits): < 0 reject, 0-1% insufficient, 1-3%
  investigate if better than the RW in most years, 3-5% retain, > 5% strong.
* CW = Clark-West p vs the RW (one-sided, raw). Holm over all 114 validation tests: no candidate
  is significant after correction (smallest adjusted p = 0.15, ridge_basis_roll8 at h = 5).

## Protocol versions

| Version | Change | Evidence (validation, rel at h = 20) | Status |
|---|---|---|---|
| v1 | models estimate a drift (target mean) | AR(1) -0.99%, ridge_technical -3.53%, ridge_curveonly +0.97% | superseded |
| v2 | **no drift** (zero-mean target, the RW-without-drift restriction) + inputs clipped at ±5 training SD | AR(1) -0.03%, ridge_technical -1.96%, ridge_curveonly +1.81%; better for all 4 pairs tested (v1 table: `results/lab/tables/search_val_scores_protocol_v1.csv`) | current |

## Validation search, protocol v2 (38 candidates; `results/lab/tables/search_val_scores.csv`)

| # | Candidate | Information / model | rel h1 | rel h5 | rel h20 | years better (h20) | CW h20 | Decision |
|---|---|---|---|---|---|---|---|---|
| 1 | ridge_basis_curve | basis + EIA curve, ridge | -0.02 | 0.53 | **1.86** | 9/11 | 0.008 | investigate; validation only (EIA curve ends 2024-04) |
| 2 | ridge_curveonly | EIA curve (slopes, basis), ridge | -0.00 | 0.68 | **1.76** | 10/11 | 0.007 | investigate; validation only |
| 3 | ridge_curve | curve + technical | -0.06 | 0.06 | 1.52 | 6/11 | 0.006 | technical inputs add noise |
| 4 | ridge_basis_smooth | 5-day mean basis | 0.11 | 0.50 | 1.49 | 10/11 | 0.010 | **held-out family** |
| 5 | ridge_basis_roll8 | basis, 8-year rolling window | 0.15 | 0.59 | 1.38 | 8/11 | 0.002 | **held-out PRIMARY** (best mean over horizons) |
| 6 | ridge_basis | front futures vs spot basis (Yahoo CL=F) | 0.14 | 0.58 | 1.04 | 8/11 | 0.003 | **held-out family** |
| 7 | futures_forecast | futures price as forecast, no fitting | -3.86 | 0.71 | 0.88 | 9/11 | 0.004 | **held-out family** (literature benchmark) |
| 8 | gru_basis | GRU on returns + basis | -0.36 | -0.98 | 0.86 | 9/11 | 0.025 | nonlinearity adds nothing |
| 9 | xgb_all | XGB, all groups | -0.14 | -0.70 | 0.33 | 7/11 | 0.140 | insufficient |
| 10 | ar1 | AR(1) | -0.03 | 0.08 | -0.03 | 4/11 | 0.869 | benchmark |
| 11 | xgb_technical | XGB, technical | -0.04 | -0.07 | -0.20 | 5/11 | 0.119 | benchmark |
| 12 | xgb_basis | XGB, basis + technical | -0.01 | 0.13 | -0.45 | 7/11 | 0.249 | reject |
| 13 | xgb_wavelet | XGB, causal a-trous Haar wavelet | -0.05 | -0.06 | -0.55 | 5/11 | 0.220 | reject |
| 14 | xgb_curve | XGB, curve + technical | 0.05 | 0.22 | -0.56 | 5/11 | 0.401 | reject |
| 15 | xgb_market | XGB, cross-asset | -0.00 | -1.04 | -0.66 | 6/11 | 0.624 | reject |
| 16 | xgb_fundamentals | XGB, inventories + IGREA | -0.08 | -0.17 | -0.92 | 6/11 | 0.306 | reject |
| 17 | xgb_vmd | XGB, windowed VMD | -0.35 | -0.38 | -1.21 | 4/11 | 0.751 | reject |
| 18 | ridge_basis_technical | basis + technical | -0.04 | -0.82 | -1.77 | 4/11 | 0.354 | reject |
| 19 | tcn_price | TCN | -0.37 | -1.26 | -1.89 | 4/11 | 0.840 | reject |
| 20 | ridge_technical | momentum, volatility, drawdown | -0.19 | -0.74 | -1.92 | 3/11 | 0.752 | reject |
| 21 | ridge_wavelet | wavelet | -0.23 | -0.87 | -2.14 | 4/11 | 0.773 | reject |
| 22 | ridge_vmd | VMD | -0.21 | -0.98 | -2.15 | 3/11 | 0.770 | reject |
| 23 | dlinear_price | DLinear | -0.69 | -1.38 | -2.19 | 4/11 | 0.706 | reject |
| 24 | ridge_emd | windowed EMD | -0.32 | -0.72 | -2.68 | 2/11 | 0.851 | reject |
| 25 | gru_price | GRU, team architecture | 0.08 | 0.14 | -2.72 | 3/11 | 0.661 | benchmark |
| 26 | patchtst_price | PatchTST | -1.82 | -2.89 | -2.80 | 1/11 | 0.008 | reject |
| 27 | ridge_sentiment | SF Fed news sentiment | -0.27 | -1.24 | -2.96 | 3/11 | 0.880 | reject |
| 28 | gru_wavelet | wavelet-GRU hybrid | -0.34 | -1.87 | -3.03 | 4/11 | 0.555 | reject |
| 29 | nhits_price | N-HiTS | -1.74 | -2.36 | -5.10 | 3/11 | 0.897 | reject |
| 30 | ridge_fundamentals | inventories (change, seasonal gap, surprise), IGREA | -0.30 | -1.51 | -6.21 | 1/11 | 0.707 | reject |
| 31 | ridge_market | Brent spread, cracks, DXY, S&P, XLE, VIX, rates, CAD, NOK | -1.27 | -6.50 | -6.94 | 4/11 | 0.750 | reject |
| 32 | gru_multitask | GRU, returns + direction + volatility heads | -1.64 | -6.65 | -12.31 | 2/11 | 0.970 | reject |
| 33 | gru_vmd | VMD-GRU hybrid | -2.20 | -8.58 | -12.49 | 4/11 | 0.767 | reject |
| 34 | ridge_all | all groups | -1.55 | -8.01 | -12.98 | 1/11 | 0.791 | reject |
| 35 | tcn_market | TCN + cross-asset | -5.44 | -6.72 | -16.07 | 3/11 | 0.974 | reject |
| 36 | patchtst_market | PatchTST + cross-asset + RevIN | -12.84 | -19.16 | -19.96 | 1/11 | 0.768 | reject |
| 37 | gru_market | GRU + cross-asset | -1.87 | -10.87 | -25.00 | 3/11 | 0.957 | reject |
| 38 | nhits_market | N-HiTS + cross-asset | -3.24 | -15.61 | -34.31 | 3/11 | 0.875 | reject |

Checks on the term-structure signal (validation): not a contract-roll artifact (gain is larger on origins
more than 3 days from expiry); not stale spot data (futures returns do not lead spot returns, corr -0.07);
coefficient positive in all 15 refits 2012-2026.

## Held-out evaluation of the fixed family (pre-registered; `results/lab/tables/`)

Family: ridge_basis_roll8 (primary), ridge_basis, ridge_basis_smooth, futures_forecast. Holm over 12 tests.
Pre-registration hashes: the 2004-2011 file matches commit `85444fc` exactly. The 2023-2026 file matches it
for all model, protocol and evaluation code; config and script differ only by the later early-period additions.

| Period | Status | Primary rel h1 / h5 / h20 | CW p (Holm) h1 / h5 / h20 |
|---|---|---|---|
| 2004-2011 | never evaluated by any experiment | +0.59% / +0.82% / +0.36% (7, 7, 8 of 8 years) | **0.013 / 0.013** / 0.20 |
| 2023-2026 | examined in earlier experiments | +0.05% / +0.04% / +3.23% | 0.63 / 0.63 / 0.57 |
| 2023-2025 | examined | +0.03% / -1.32% / +0.31% | 1.0 / 1.0 / 0.89 |
| 2026 | examined | +0.06% / +0.86% / +4.47% | 0.98 / 0.98 / 0.98 |

Post-hoc (chosen after seeing results): Stouffer combination of 2004-2011 and 2023-2026, Holm over 12:
p = 0.010 / 0.008 / 0.046 for the primary (`heldout_combined_posthoc.csv`).

## Phase B: the basis signal in economic and neural models (pre-registered 2026-12-04, before any run)

Question: can the one verified signal (front futures vs spot basis) be used better, by a better economic
specification or by deep learning? Starting point `203a7c8`; all of its forecasts were re-verified bit for bit
(ridge/XGB on CPU, GRU on the A10G GPU).

**Reference** = `ridge_basis_roll8`, validation rel = +0.15 / +0.59 / +1.38% (mean +0.71%). Benchmarks: RW,
`gru_price`, `lstm_price` (team architecture, zero drift), `ar1`.

**Diagnostics seen before fixing the candidates** (validation years only, recorded so they are not mistaken for
untouched evidence): the slope of spot returns on the basis varies with business days to the front contract's
expiry. It is about zero when the basis is observed on expiry day at every horizon, and at 20 days it is large
mid-cycle (2.7 to 4.6) and near zero just after a roll. Bins are noisy (about 25 independent 20-day observations
each) and were not used to tune any candidate.

**Candidates** (all rolling origin, annual refits, no drift; neural: 5 seeds, seed-averaged):

| Round | Candidate | Definition |
|---|---|---|
| 1 | ridge_basis_tau | R1: maturity-adjusted basis, basis x min(h, d) / d, d = business days from the futures observation to the front contract's expiry (NYMEX rule, ex-ante holiday calendar); 0 when observed on expiry day; 8-year window |
| 1 | ridge_basis_asym | R2: separate slopes for contango and backwardation (max(basis, 0), min(basis, 0)); 8-year window |
| 1 | ridge_basis_tau_asym | R1 + R2 |
| 2 | lstm_price | benchmark: team LSTM on returns (the course's main model, in the lab protocol) |
| 2 | lstm_econ | LSTM with the economic inputs: returns, 20-day volatility, basis, maturity-adjusted basis (3 horizons), days to expiry |
| 2 | hybrid_residual | anchor forecast + LSTM residual correction; zero-initialised residual head, so training starts at the anchor |
| 2 | hybrid_gate | (1 + tanh g) x anchor, g from an LSTM on the economic inputs: learns when to trust the basis; zero-initialised (g = 0) |

The **anchor** is the Round 1 winner (highest mean gain among accepted), or `ridge_basis_roll8` if none is
accepted; it is fitted on exactly the reference's rows, so an inactive network reproduces the anchor exactly.
Hybrids keep the trained network only if it beats the anchor on the inner validation year (otherwise they return
the anchor). All neural candidates train jointly on the 3 horizons (multi-horizon heads).
Round 3, only if a hybrid is within the no-gain band below: at most two variants (GRU cell; hidden 32 + dropout 0.4).

**Decision rule** (validation 2012-2022; delta_h = rel_candidate - rel_reference in percentage points):

* **reject**: mean delta < 0, or delta < -0.25 pp at any horizon;
* **accept** (advance to confirmation): mean delta >= +0.10 pp, delta >= -0.10 pp at every horizon, and better than
  the reference in at least 6 of 11 years at 2 or more horizons; neural candidates also need every seed's mean
  delta >= 0;
* otherwise **no gain** (not adopted: the simpler reference is kept);
* "deep learning adds value" requires a hybrid to be accepted against the reference *and* against its anchor.

Reported for every candidate: RMSE, MAE, out-of-sample R2 (vs RW), Clark-West vs RW, Diebold-Mariano vs the
reference, years better than RW and than the reference. Significance is not required on validation (too little
power), but no improvement is claimed from validation alone.

**Confirmation** (R3; investigated first, see below): accepted candidates and the reference are pre-registered
(hash file) and evaluated **once** on 1990-1999, a decade that no experiment has used. Claims there need
Holm-adjusted p < 0.05 (CW vs RW; DM vs reference for "better than the reference"). 2004-2011 and 2023-2026 are
reported once for accepted candidates, never used to choose.

### Phase B results (validation 2012-2022; `results/lab/tables/val_scores.csv`, `val_vs_reference.csv`)

rel = gain vs RW (%); delta = rel - rel of `ridge_basis_roll8` (pp); CW = Clark-West p vs RW; DM = p vs reference.

| Round | Candidate | rel h1 / h5 / h20 | delta h1 / h5 / h20 | CW p h1 / h5 / h20 | DM p vs ref (h20) | Decision |
|---|---|---|---|---|---|---|
| ref | ridge_basis_roll8 | +0.15 / +0.59 / +1.38 | - | 0.013 / 0.001 / 0.002 | - | reference |
| 1 | ridge_basis_tau | +0.03 / +0.15 / +1.31 | -0.12 / -0.44 / -0.07 | 0.011 / 0.005 / 0.002 | 0.22 | reject |
| 1 | ridge_basis_asym | +0.18 / +0.42 / +0.96 | +0.04 / -0.18 / -0.42 | 0.018 / 0.001 / 0.002 | 0.10 | reject |
| 1 | ridge_basis_tau_asym | -0.01 / +0.47 / +1.07 | -0.16 / -0.13 / -0.31 | 0.019 / 0.001 / 0.001 | 0.20 | reject |
| 2 | hybrid_gate | +0.19 / +0.56 / +1.06 | +0.05 / -0.03 / -0.32 | 0.003 / 0.001 / 0.012 | 0.14 | reject (gate kept in 22 of 55 refits) |
| 2 | lstm_econ | +0.09 / +0.75 / +0.83 | -0.06 / +0.16 / -0.55 | 0.021 / 0.002 / 0.033 | 0.55 | reject (seeds -1.0 to +0.6% at h20) |
| 2 | hybrid_residual | +0.15 / +0.52 / -0.17 | 0.00 / -0.08 / -1.55 | 0.010 / 0.002 / 0.051 | 0.23 | reject (residual kept in 39 of 55) |
| 2 | gru_price (5 seeds) | 0.00 / -0.05 / -1.39 | | 0.25 / 0.19 / 0.66 | 0.065 | benchmark |
| 2 | lstm_price | -0.05 / -0.42 / -1.65 | | 0.50 / 0.69 / 0.93 | 0.013 | benchmark |

* R1: scaling the basis by the share of convergence left before expiry loses signal at 1 and 5 days: the
  EIA spot does not follow the theory-of-storage convergence path to the front contract.
* R2: separate contango and backwardation slopes add estimation noise.
* Deep learning: the basis turns the LSTM from worse than the RW (-1.65% at 20 days) to better at every horizon
  (+0.83%), but neither a plain LSTM with economic inputs nor a hybrid improves on the one-feature ridge.
  The hybrids mostly learned to stay at (or fell back to) the ridge anchor.
* Round 3 was conditional on a hybrid in the no-gain band; both were rejected, so it was not run.

**Round 4 (declared 2026-12-04 after seeing Rounds 1-2, i.e. post-hoc; same decision rule; no claim without the
1990-1999 confirmation):** `combo_ridge_lstm`, the equal-weight average of the `ridge_basis_roll8` and `lstm_econ`
log-return forecasts (no fitted weights). Motivation: their validation errors differ by horizon (LSTM better at 5
days, ridge at 20). One candidate, nothing else is added after it.

Round 4 result: delta +0.11 / +0.32 / +0.04 pp (mean +0.155), better than the reference in 7, 6, 7 of 11 years,
DM p vs reference 0.52 / 0.27 / 0.94; but with LSTM seeds 3 and 4 the combination's mean delta is -0.12 and -0.27 pp,
so the seed condition fails: **no gain** (the validation edge depends on the network's random seed).

**Phase B outcome: no candidate accepted; `ridge_basis_roll8` stays the primary.**

### R3: confirmation on 1990-1999 (investigated, then run once)

Investigation before the run: FRED spot starts 1986-01-02 and the stored series is unrevised (8,594 overlap
days identical; `fetch_raw` refuses to extend otherwise); EIA front-month futures start 1983 (2.9% of 1986-1999
spot days lack one); the 1986-1999 basis has the same scale as later (SD 0.0125); no experiment (team, issue #10,
GDELT, lab) used pre-2000 data. Yahoo CL=F starts 2000-08, so the period maps every `basis_y*` input to its EIA
twin `basis_spot*` (corr 0.997 where both exist). Chronology is the same as everywhere: for year Y, targets up to
the end of Y-2 train, Y-1 tunes, futures lagged one day; training starts 1986 (1990 has three years of history).

Family (Holm over 12, the same as the earlier held-out family since nothing new was accepted): ridge_basis_roll8
(primary), ridge_basis, ridge_basis_smooth, futures_forecast. Benchmarks, reported without claims: ar1,
xgb_technical, gru_price (3 seeds), lstm_price, lstm_econ and combo_ridge_lstm (5 seeds; not selected).
Hash file `results/lab/tables/pre_preregistration.txt` matches commit `fcd29b6` for all six files.

R3 result (n = 2,223 per horizon; rel vs RW, years better of 10, CW p: Holm within the family, raw for benchmarks):

| Model | h=1 | h=5 | h=20 |
|---|---|---|---|
| **ridge_basis_roll8 (primary)** | **+0.51%**, 8, **0.005** | +0.23%, 8, 0.055 | -0.54%, 4, 1.0 |
| ridge_basis | +0.52%, 8, 0.005 | +0.25%, 8, 0.055 | -0.51%, 4, 1.0 |
| ridge_basis_smooth | +0.13%, 8, 0.086 | +0.18%, 4, 0.28 | -0.94%, 3, 1.0 |
| futures_forecast | -2.92%, 3, 0.021 | -0.07%, 5, 0.055 | +0.52%, 3, 0.16 |
| ar1 | +0.05%, 5, 0.28 | +0.37%, 8, 0.018 | -0.09%, 7, 0.78 |
| xgb_technical | -0.07%, 6, 0.086 | -2.07%, 4, 0.40 | -2.52%, 5, 0.41 |
| gru_price (3 seeds) | +0.15%, 7, 0.010 | +0.66%, 6, 0.002 | -1.02%, 4, 0.80 |
| lstm_price (5 seeds) | -0.01%, 6, 0.11 | -0.02%, 5, 0.063 | -0.87%, 4, 0.79 |
| lstm_econ (not selected) | -0.16% | -1.01% | -2.43% |
| combo_ridge_lstm (not selected) | +0.28% | -0.15% | -1.05% |

* The 1-day basis signal replicates in a third independent period (significant after Holm); 5 days is positive
  in 8 of 10 years but not significant after Holm; the 20-day gain does **not** replicate.
* The GRU benchmark's 5-day gain is a raw p for a benchmark outside the family; no claim is made from it.
* The not-selected Phase B models are worse than the reference at every horizon, consistent with rejecting them.

Cleanup: the rejected Phase B code (maturity and asymmetric features, expiry calendar, hybrids, combination)
and their predictions were removed from the active pipeline; every retained forecast in all four periods was
regenerated with the cleaned code (neural and 1990s exact, ridge within 4e-15).

R4 (full futures curve after April 2024 from free data): Yahoo serves only live contracts (e.g. CLF27 from
2023); every expired contract (CLK24 ... CLH26) returns "not found", so the curve cannot be rebuilt for
2024-04 .. 2026 from free sources. Not pursued; the deployable model stays front-month only.

## Phase C: oil news and NLP (feasibility and protocol 2026-12-04; results below)

Goal: test whether oil-specific news sentiment or events, together with the basis and prices, improve a
multivariate LSTM/GRU. GDELT (attention, tone) and the SF Fed index were tested or blocked before and are not
repeated. Nothing below was scored against prices.

**Data availability** (the protocol trains from 2000 and selects on 2012-2022):

| Source | Frequency | 2000-2011 (training) | 2012-2022 (validation) | Access | Verdict |
|---|---|---|---|---|---|
| EIA *This Week in Petroleum* (analysis text) | weekly, Wednesday | from 2002 | complete (about 52 issues a year) | public domain; ~1,100 issues of ~2,000 words (`twipprint.html` to 2015, `analysis_print.php` after) | usable now |
| FNSPID `All_external.csv` (HF `Zihan1004/FNSPID`, 5.7 GB, streamed and filtered) | daily | **2007 onward only** | 2012-2019 complete, 2020 to June, 2021-2022 missing | free; 77,289 oil headlines; half carry a time of day | usable only for 2012-2019 with training from 2007; sources shift from Reuters/Bloomberg (2007-2016) to SeekingAlpha/Benzinga (2017-2020) |
| The Guardian Open Platform | daily, full text | 1999 onward | complete | free developer key needed (the public `test` key returns HTTP 401) | best daily source, pending key |
| NYT Archive API | daily, headline + abstract | complete | complete | free key needed; one request per month (~340 in total) | good daily source, pending key |
| HF oil-news datasets (fliarbi 2019-2026, newsdata01 <10k rows, gunnybd01 2023+) | daily | no | partial | free | not usable: no training years |
| Hashami & Maldonado Reuters headlines (GitHub) | daily | no (2014+) | partial | no license; only derived Brent sentiment published | not usable |

**Sentiment representations tested on hand-written oil headlines (A10G):**

* **FinBERT (ProsusAI) is not oil-directional.** "Oil prices surge as OPEC agrees deep output cuts" scores
  negative (0.66), "Saudi Arabia raises crude output, prices tumble" positive (0.77), "U.S. crude stockpiles fall
  more than expected" negative (0.97): it scores news for the economy and companies, not for the oil price.
  Throughput 6,454 headlines/s. Licence CC BY-NC-SA 4.0 (non-commercial: fine for a course project).
* **CrudeBERT** (FinBERT fine-tuned for crude oil) returns almost the same probabilities for every headline in this
  environment (about 0.06 / 0.4 / 0.5), and its training headlines (2005-2019 examples) overlap our periods: not used.
* **Zero-shot NLI direction** ("oil prices will rise / fall", DeBERTa-v3 MNLI) is right only when the headline
  already reports the move ("surge" +1.00, "slumps" -0.98): that is the realised return, already a model input.
  For news whose effect is still ahead it fails (Saudi attack +0.10, Libya shutdown -0.12, OPEC+ output rise +0.42).
* **Zero-shot event classes work**: supply disruption (attack, Libya: 1.00), demand weakness (China slowdown: 1.00),
  supply increase (Saudi, OPEC+, shale), inventories (recognised, but build vs draw is not). 1,232 headlines/s.

Implication: the defensible text feature is **event counts with the price direction set by economic theory**
(disruption and demand strength up; supply increase and demand weakness down), not raw polarity, plus FinBERT
as a comparison representation. Prior evidence is weak (GDELT attention significantly worse at 20 days; SF Fed
sentiment rejected), so the expected gain is small.

### Phase C protocol (pre-registered 2026-12-04, before any news feature was built or scored against prices)

**Event classifier (frozen before use).** Zero-shot DeBERTa-v3 MNLI, template "This text is about {}.", eight
events with theory signs: supply disruption +, supply increase -, demand strength +, demand weakness -, inventory
draw +, inventory build -, OPEC cut +, OPEC increase -. Checked on a hand-written set (3 headlines per event, 3
neutral; no price data): first wording recall 22/24 but "demand strength" fired on 2 of 3 neutral headlines; one
revision (more specific demand and OPEC wording) gave recall 23/24, top-1 20/24, and at threshold 0.7 one neutral
false fire and the right balance sign on 19/24. Frozen: revised wording, threshold 0.7, model revisions pinned in
`lab_config.yaml`.

**Features** (`oilfc/lab/news.py`): per document, signed event hits give a supply balance, a demand balance and
their sum; FinBERT p(pos) - p(neg); a volume measure. TWIP: averages over an issue's sentences, volume = share of
sentences with an event; available from the first trading row **after** the Wednesday release, carried at most
10 rows. FNSPID: headlines pooled over the last 5 trading rows, all dated strictly before the row's date (UTC;
date-only stamps count as the end of that day), volume = log count minus its trailing 250-row mean (removes the
source shifts); missing outside 2007-01 .. 2020-06. Networks see missing news as the training mean (0 after
standardising), so news and no-news models train on identical rows.

**Data built** (before any model run): TWIP 1,146 issues with text, 2002-01-16 .. 2024-01-04 (about 52 a year,
all of 2012 recovered by probing unlinked URLs; ~49 scored sentences per issue); FNSPID 54,512 unique oil headlines
(77,289 before removing repeated date-title pairs), 78% with at least one event; scoring took 8 and 4 minutes on
the A10G. Leakage tests (15) cover news: truncating all inputs at a date, and a fake document dated d changing
no row dated d or earlier, for both sources.

**Windows.** TWIP: validation 2012-2022 (news from 2002). FNSPID: `val_fn` = 2012-2019 (news from 2007, so the
first refit has 4 years of news history; 2020 is half covered and excluded); every comparator is rerun on it.

**Candidates** (5 seeds each, team architecture 2 x 64, lookback 60, no hyperparameter search), for each source
(`twip_*`, `fn_*`): `lstm_{src}_all` (returns + basis + events + FinBERT + volume); ablations `lstm_{src}_event`,
`lstm_{src}_finbert`, `lstm_{src}_volume` (returns + basis + one news group) and `lstm_{src}_nobasis` (returns +
all news); `gru_{src}_all`; `hybrid_{src}_gate` (ridge anchor x LSTM trust gate on all inputs); `ridge_basis_{src}`
(basis + event balances, 8-year window). No-news parents: `lstm_basis` and `gru_basis` (returns + basis: the
economic LSTM/GRU), `hybrid_basis_gate`, `ridge_basis_roll8`; `lstm_nobasis` uses `lstm_price`.
Comparators: RW, `lstm_price` (original LSTM), `gru_price`, `lstm_basis`, the Phase B `lstm_econ` (archived,
validation only), `ridge_basis_roll8`.

**Decision** (selection windows only): the Phase B rule against `ridge_basis_roll8` (mean gain >= +0.10 pp, no
horizon below -0.10 pp, better in more than half the years at 2+ horizons, every seed's mean gain >= 0), and the
same rule against the candidate's no-news parent. **Adopted** only if both pass. Ablation contributions are read
from the parent comparisons. Gains vs `lstm_price` are reported for every candidate.

**Afterwards.** No untouched period has news coverage (TWIP starts 2002; 2004-2011 and 2023-2026 are examined;
FNSPID ends 2020). An adopted model is run once on 2023-2025 (TWIP) and reported as examined, never used to choose.
Checkpoints are saved for adopted neural models.

### Phase C results (no model adopted; `results/lab/tables/phaseC_scores.csv`, `phaseC_decisions.csv`; code and predictions in commit `0ec5529`)

rel = gain vs RW (%), 5 seeds averaged. vs ref / vs parent = mean gain over the 3 horizons (pp) and the decision.

**TWIP, validation 2012-2022**

| Candidate | rel h1 / h5 / h20 | vs ridge_basis_roll8 | vs no-news parent | DM p vs parent h1 / h5 / h20 |
|---|---|---|---|---|
| ridge_basis_roll8 (reference) | +0.15 / +0.59 / +1.38 | | | |
| hybrid_twip_gate | +0.13 / +0.68 / +1.49 | +0.06, no gain | +0.03, no gain | 0.13 / 0.65 / 0.031 |
| ridge_basis_twip | +0.14 / +0.20 / +0.69 | -0.36, reject | -0.36, reject | 0.98 / 0.11 / 0.15 |
| lstm_twip_finbert | -0.53 / -2.07 / -1.10 | reject | -1.26, reject | 0.055 / 0.043 / 0.45 |
| lstm_twip_event | -0.16 / -0.99 / -1.97 | reject | -1.06, reject | 0.58 / 0.27 / 0.18 |
| lstm_twip_nobasis | -0.15 / -1.15 / -3.36 | reject | -0.85 vs lstm_price, reject | 0.28 / 0.023 / 0.077 |
| lstm_twip_all | -0.12 / -1.22 / -3.40 | reject | -1.60, reject | 0.79 / 0.072 / 0.014 |
| gru_twip_all | -0.13 / -0.90 / -3.98 | reject | -2.35, reject | 0.69 / 0.10 / 0.002 |
| lstm_twip_volume | -1.33 / -5.11 / -6.09 | reject | -4.20, reject | <0.001 / 0.005 / 0.038 |
| parents: lstm_basis / gru_basis / hybrid_basis_gate | -0.05 / -0.08 / +0.19; -0.22 / +0.24 / +2.04; +0.17 / +0.67 / +1.36 | reject; reject; no gain | lstm_basis vs lstm_price **+0.73, accept**; gru_basis vs gru_price +1.16, no gain (seeds) | |
| benchmarks: lstm_price / gru_price | -0.05 / -0.42 / -1.65; 0.00 / -0.05 / -1.39 | reject | | |

**FNSPID, 2012-2019 (every comparator rerun on this window)**

| Candidate | rel h1 / h5 / h20 | vs ridge_basis_roll8 | vs no-news parent | DM p vs parent h1 / h5 / h20 |
|---|---|---|---|---|
| ridge_basis_roll8 (reference) | +0.29 / +0.83 / +1.17 | | | |
| hybrid_fn_gate | +0.26 / +0.78 / +1.12 | -0.04, reject | -0.06, reject | 0.34 / 0.11 / 0.78 |
| ridge_basis_fn | +0.39 / +0.07 / +0.61 | -0.40, reject | -0.40, reject | 0.68 / 0.19 / 0.56 |
| lstm_fn_finbert | -0.60 / -3.65 / +1.01 | reject | -0.44, reject | 0.083 / 0.12 / 0.76 |
| lstm_fn_volume | -0.69 / -2.82 / -2.00 | reject | -1.20, reject | 0.004 / 0.12 / 0.18 |
| lstm_fn_event | -0.34 / -3.35 / -3.80 | reject | -1.85, reject | 0.34 / 0.13 / 0.025 |
| lstm_fn_nobasis | -0.41 / -2.65 / -4.46 | reject | -1.34 vs lstm_price, reject | 0.33 / 0.10 / 0.32 |
| lstm_fn_all | -0.79 / -4.12 / -7.88 | reject | -3.62, reject | 0.077 / 0.098 / 0.036 |
| gru_fn_all | -0.63 / -5.43 / -8.37 | reject | -5.35, reject | 0.13 / 0.001 / 0.001 |
| parents: lstm_basis / gru_basis / hybrid_basis_gate | -0.12 / -1.81 / +0.01; +0.05 / -1.01 / +2.56; +0.31 / +0.87 / +1.15 | reject; reject; no gain | | |
| benchmarks: lstm_price / gru_price | -0.14 / -1.09 / -2.27; -0.14 / -1.48 / -2.24 | reject | | |

DM p values vs parent are raw (two-sided), not corrected for the 54 comparisons; they are reported to show
direction and consistency, not as confirmatory claims.

* **No news representation helps.** Against the same network without news, every news LSTM/GRU is worse on
  average in both sources, by 0.4 to 5.4 pp; at 20 days the full-news LSTM and GRU are worse with raw DM p of
  0.014 / 0.002 (TWIP) and 0.036 / 0.001 (FNSPID).
* **Ablation.** Volume features hurt most (TWIP -4.2 pp), FinBERT next, economic events least, yet still
  negative (-1.1 and -1.9 pp). Combining all groups is not better than the best single group. Without the
  basis, news + returns is worse than the returns-only LSTM (-0.85 and -1.34 pp).
* **Linear check.** Adding the event balances to the basis ridge lowers its 5- and 20-day gains in both sources.
* **Hybrid.** The trust gate with news stays close to the ridge (+0.06 / -0.04 pp) because it fell back to the
  ridge in most refits (TWIP: kept in 23 of 55; FNSPID: 16 of 40); the small 20-day gain on TWIP (+0.12 pp vs
  its parent, raw p 0.031) is one of 54 comparisons and the rule says no gain.
* **What does help the LSTM is the basis:** `lstm_basis` (returns + basis) passes the rule against the original
  LSTM on validation (+0.73 pp on average, +1.83 pp at 20 days); it stays in the pipeline as the economic LSTM.
* Not run, as pre-registered: checkpoints and the 2023-2025 run (only for adopted models).
* Pending: daily news with full coverage needs Guardian or NYT keys (`README_research.md`, section 6b). Given the
  consistent negative result for two sources and three representations, a third source would be a confirmation
  of this conclusion rather than a likely improvement.

Cleanup: the news module, its configuration and candidates, the FNSPID window and the gate hybrid were removed
from the active pipeline; the TWIP text stays in `data/lab/raw/`. Every retained forecast in all four periods was
regenerated with the cleaned code (neural and 1990s exact, ridge within 4e-15); 11 leakage tests pass.

## Later phases D-F (summary; full code and records kept in local experiment branches, not pushed)

Each phase froze its protocol and acceptance criteria before any run, screened on a development window and checked at
most four finalists once on a later window. **No model qualified in any of them.** All of these periods had been
examined before, so the results are exploratory or retrospective.

| Phase | Hypotheses (configurations) | Best result | Outcome |
|---|---|---|---|
| D | CFTC positioning (open interest, hedging pressure), OVX implied volatility, out-of-fold residual networks (LSTM, GRU, TCN, MLP), volatility-normalised targets with Huber loss, direct MLP, rolling ARIMA baseline (38) | residual MLP with positioning: +2.4% over the ridge at 20 days on 2012-2016 (best of a 24-configuration search) | 4 finalists all worse than the strongest baseline on 2017-2022 (-1.8 to -2.5% at 20 days); correction uncorrelated with the ridge error (0.013) |
| E | Horizon study; attention, multi-frequency and mixture-of-experts LSTMs; published N-BEATSx, N-HiTS, PatchTST, TFT (neuralforecast); EIA weekly fundamentals, daily geopolitical risk, large-basis term, curve curvature; 5-day economic LSTM analysis (28) | curve ridge +0.65% over the strongest baseline at 20 days on 2012-2016 | rejected on 2017-2022 (-0.24%); best network (attention LSTM) -1.5%; economic LSTM's 5-day lead over 2017-2022 came from 2022 and high volatility (over 2012-2022 it is -0.68% vs the ridge, DM p 0.26; 20-seed range -3.4 to -0.2%) |
| F | 5-, 21-, 63-day horizons with daily-, weekly- and monthly-sampled LSTM/GRU, multi-frequency LSTM, futures-anchored residual LSTM, small MLP, single vs joint horizons, N-HiTS/N-BEATSx (13) | residual LSTM: -0.05% vs the futures forecast at 5 days (2005-2014) | nothing passed the screen; sampled-input networks worse than daily-input ones |

**Correction (excluded from all performance claims).** The about -300% scores reported for N-BEATSx and N-HiTS in Phase E
came from an implementation error: the published library was given unstandardised daily returns, so the networks
barely trained. A controlled synthetic test reproduced the failure and confirmed the fix; corrected, they still fail
(-24% / -27% at 20 days on the daily task, -30% / -42% at 1 month).

**Kept from these phases:** the rolling ARIMA(1,1,1) baseline (`arima`), the horizon study (`python 30_forecast_lab.py
horizons`: maturity-matched futures forecast +1.75 / +3.01 / +4.22% RMSE vs RW at 5 / 21 / 63 days, 1990-2023,
retrospective) and the frozen forward test (`forecast`, `live-score`). Adding `arima` to the validation family raised the
Holm-adjusted p values (36 tests): the basis ridge at 5 days remains the only significant validation result (0.049).

## Earlier experiments (before the lab), all rejected

| Experiment | Setup | Result vs RW | Where |
|---|---|---|---|
| Team LSTM/GRU grid (price only, all features, SHAP-selected) | test 2022-2025 | best: GRU price-only h=1 +0.26% RMSE (not significant); all-features models up to -34% at h=20 | `results/tables/final_comparison.md` |
| Chronos-2 priors for the LSTM (issue #10) | test 2022-25, 2026 | no design beats the RW; one 2026 win not significant | `README_issue10.md` |
| GDELT news attention (volume, share) + GRU / Ridge / XGB | train 2017-21, test 2023-25 | GRU + news significantly worse at h=20 (Holm p 0.003); XGB = RW | commit `cd1f1f0`, `README_gdelt.md` |
| GDELT tone (sentiment) GRU | pre-registered | **not run**: GDELT API returns HTTP 429 to this server | commit `cd1f1f0`; raw volume data kept in `data/gdelt/raw/` |
| Adaptive combination (constrained weights anchored to RW, inverse-MSE) + oil-fundamentals ridge | 2023-26 | combination significantly worse at h=5 (Holm p 0.017) | commit `cd1f1f0`, `README_hybrid.md` |

Restore any of them with `git checkout cd1f1f0 -- <path>` (or `85444fc` for the lab's rejected models).

## Considered, not run

| Approach | Reason |
|---|---|
| CEEMDAN / EEMD | EMD and VMD (windowed, leakage-free) showed no signal; CEEMDAN costs ~100x EMD per origin |
| Temporal Fusion Transformer | PatchTST, N-HiTS, TCN, GRU all failed; TFT's strengths (known future covariates, interpretability) do not apply, and no covariate carried signal |
| CP-AdaRNN / AdaRNN | evidence is monthly and one paper; distribution shift handled by annual refits, an 8-year rolling window and RevIN (tested) |
| Monthly-average targets | averaging makes prices predictable by construction (Working 1960); 20-day horizon and month-end non-overlapping origins used instead |
| Full futures curve 2024-2026 | free sources end 2024-04 (EIA); needs a paid data source |
