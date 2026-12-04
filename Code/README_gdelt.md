# GDELT-enhanced GRU: does news attention and tone improve WTI price forecasts?

Scripts `25_gdelt_fetch.py`, `26_gdelt_gru.py`, `gdelt_config.yaml`, `oilfc/gdelt.py`, `oilfc/gdelt_bench.py`,
`tests/test_gdelt.py`. Data in `data/gdelt/`, results in `results/gdelt/`. Branch `aditi-shukla`.
The team pipeline (`01`–`08`, `config.yaml`) and the issue #10 code are reused, not modified.

**Status:** see [Status and blockers](#status-and-blockers). The design below was fixed before any news model was trained.

## Question

Does adding daily GDELT news attention and tone for crude oil to a price-only GRU give more accurate
WTI price forecasts at 1, 5 and 20 trading days, and does either GRU beat the random walk (RW) and the
other benchmarks on held-out data?

## Data

| Source | What | Period used | Where |
|---|---|---|---|
| FRED `DCOILWTICO` | WTI spot, USD/bbl; defines the trading calendar | 2017-01-03 to 2026-11-17 | `data/cra/processed/levels.csv` (built by `15_cra_fetch_data.py`, issue #10) |
| GDELT DOC 2.0 API, `timelinevolraw` | daily count of English articles matching `"crude oil"`, and all articles GDELT monitored that day | 2017-01-01 onwards (the API rejects earlier start dates) | `data/gdelt/raw/` |
| GDELT DOC 2.0 API, `timelinetone` | daily average tone of the matching articles | same | `data/gdelt/raw/` |

Raw API responses are saved unchanged, with URL, fetch time and SHA-256 in `data/gdelt/raw/manifest.json`.
`data/gdelt/raw/crosscheck_2017/` holds both series fetched for 2017 alone, and
`data/gdelt/raw/exploratory_2026-12-04/` the first full-range volume download (see its README).

**What the volume data shows** (full-range volume series):
- 3,576 of 3,624 days present. Missing days: 2017-12-01/02, 2020-10-20, 2023-03-23, a run 2025-06-15 to 2025-07-01,
  and about 24 days in Jul–Nov 2026.
- About 38 further days are partial outages (GDELT monitored < 30% of its usual article total), including
  2026-02-28, the day the Strait of Hormuz closed.
- GDELT's monitored article base fell about 80% (≈628k articles/day in 2017 to ≈126k in 2026), so raw counts drift
  for reasons unrelated to oil. The model uses the **share** of monitored articles, which is stable
  (11–18 per 10k articles in 2017–2025, 29.7 in 2026).
- Weekday volume is about 2.5 times weekend volume.

## Negative WTI price on 2020-04-20

FRED records WTI spot at **−$36.98** on 2020-04-20. This was a real print: the May NYMEX contract expired the next day,
and holders who could not take physical delivery at Cushing, where uncommitted storage was nearly full, had to sell
([EIA](https://www.eia.gov/todayinenergy/detail.php?id=43495), [CRS](https://www.congress.gov/crs_external_products/IN/PDF/IN11354/IN11354.1.pdf)).
It was not a change in the value of crude oil.

The models work with log returns, which are undefined for a negative price. The options are:

| Option | Effect |
|---|---|
| Clip at $1 (the committed team `levels.csv`, issue #19) | −290% and +219% daily log returns, which roughly double measured volatility |
| Keep | log return undefined |
| Drop the day | the calendar loses a day and the next return spans two days |
| **Interpolate, and drop every sample that touches the day (used here)** | keeps the calendar; the made-up value is never a training input or target |

The team config (`negative_price_policy: "interpolate"`) and the issue #10 data already interpolate (WTI = 11.26) and flag the day.
Here, any origin whose 30-day input window or target includes the interpolated price or the return out of it
(origins 2020-04-20 − h through + 30 rows) is removed from training and validation (`interp_exclusion_rows: 31`),
and those two returns are left out when fitting the input scaler. The test periods (2023+) are not affected.

## Inputs and timing (leakage control)

| Config | Inputs per day (30-day window) |
|---|---|
| `price_only` | `r_wti`: WTI daily log return |
| `price_news` | `r_wti`, plus `news_share` = log(oil articles / all monitored articles × 10⁴), `d_news_share` (its daily change), `tone` (article-weighted average tone), `tone_mean5` (5-row mean of tone) |

- A forecast is made at the close of trading day t (NYMEX settlement 14:30 ET = 18:30/19:30 UTC).
- **News is lagged one full day.** Row t uses GDELT days from the previous trading day through t − 1. Friday, Saturday
  and Sunday news is pooled into Monday's row, with counts summed and tone article-weighted. Day t − 1 ends before t's
  settlement whether GDELT dates are UTC (its convention) or US Eastern.
- **Outage days count as missing.** A day is missing when it is absent from the API or GDELT monitored < 30% of its
  trailing 60-day median (earlier days only). A row with no valid day carries the last value for ≤ 2 rows, then uses
  the training mean (0 after scaling).
- **Missing-data flag and GRU-D:** no flag input and no GRU-D. Missingness is about 0.5% of training rows and comes from
  GDELT outages, which carry no information about oil, so the network could not learn a flag.
- **Scalers** are fit on training rows only. Samples are assigned to splits by target date.
- **Tests** (`tests/test_gdelt.py`):
  - The row mapping lags news one day and pools weekends.
  - Changing every GDELT value on or after day t₀ leaves every row ≤ t₀ unchanged.
  - The outage flag uses past days only.
  - Split boundaries hold, and both configs have identical samples and price inputs.
  - No training or validation window touches 2020-04-20.
  - Perturbing test-period inputs leaves training windows unchanged.

## Models and design

| Model | Implementation | Notes |
|---|---|---|
| Random walk | P̂ₜ₊ₕ = Pₜ | primary benchmark |
| ARIMA(1,1,1) | `03_baselines.arima_rolling_forecasts` (team code) on log prices from 2017-01-03 | refit every 20 origins **during** the test period, as in the team pipeline (an advantage over the fixed-weight models) |
| GRU, price only | `oilfc/models.RNNForecaster(cell="gru")` + `oilfc/train.train_model`, settings from `config.yaml` (2 layers, hidden 64, dropout 0.2, Adam 1e-3, batch 64, ≤200 epochs, early stopping patience 20, MSE) | 3 seeds, averaged |
| **GRU, price + news (proposed)** | same GRU and settings | 3 seeds, averaged; also scored with news inputs at the training mean |
| Ridge + news | sklearn `Ridge` on the flattened 30 × 5 window; α ∈ {1, 10, 100} chosen on 2022 | deterministic |
| XGBoost + news | `xgboost` 3.4.1, depth 3, learning rate 0.03, subsample/colsample 0.8, early stopping (100 rounds) on 2022 | 3 seeds, averaged |

- **Split by target date:** train 2017-02 to 2021 (≈1,150–1,190 samples), validation 2022 (251), test 2023–2025 (746),
  2026 secondary (221, to 2026-11-17).
- The 2017 start is forced by GDELT coverage. Every model uses the same samples, so the comparison is fair, but the
  results are not directly comparable with the team's tables (different period and calendar).
- **Why GRU, not LSTM or GRU-D:**
  - In the team results, GRU and LSTM are within noise of each other (1-day RMSE 1.920 vs 1.925).
  - GRU has fewer parameters for about 1,200 training samples.
  - GRU-D's decay addresses informative, heavy missingness. Here missingness is light and uninformative.
- **No hyperparameter search.** Settings are the team's, or fixed in advance.

## Evaluation

- **Metrics** on price levels (USD/bbl): RMSE (primary), MAE, MAPE, directional accuracy, out-of-sample R² vs the RW.
- **Primary test:** GRU + news vs GRU price-only, Diebold–Mariano with the Harvey–Leybourne–Newbold correction and a
  Bartlett (Newey–West) variance with h − 1 lags for overlapping h-step forecasts. Two-sided, Holm-adjusted across the
  3 horizons. The two models are not parametrically nested, and both are estimated once on a fixed window. Under
  Giacomini & White (2006) the DM statistic is then a valid test of the two forecasting *methods*.
- **Against the random walk:** DM (two-sided) and Clark–West (one-sided). CW corrects DM's bias against the larger
  model when the benchmark is a no-change forecast nested in it (Clark & West 2007). Holm across horizons.
- **Secondary:** each benchmark vs GRU + news (DM, Holm). Reliance check: GRU + news with its news inputs set to the
  training mean. If that leaves RMSE unchanged, any gain is not coming from news.
- **Direction:** Pesaran–Timmermann on non-overlapping origins.
- **Forecast averaging:** forecasts are averaged over seeds before testing, and the per-seed RMSE range is reported.
- **Power:** with 746 test days and daily-return noise, an RMSE gain under about 1% is unlikely to be significant.
  A null result is the expected outcome under efficient markets and is reported as such.

## Results

Filled in by `python 26_gdelt_gru.py --evaluate` → `results/gdelt/tables/summary.md`. See below.

### Interim (2026-12-04): models that do not need GDELT

Seed-averaged RMSE in USD/bbl, with out-of-sample R² vs the RW in brackets. 746 test origins (2023–2025) and
221 in 2026, identical for every model. Full tables: `results/gdelt/tables/`.

| Period | h | Random walk | ARIMA(1,1,1) | GRU price-only |
|---|---|---|---|---|
| 2023–2025 | 1 | **1.4543** | 1.4544 (−0.0001) | 1.4548 (−0.0007) |
| | 5 | **3.2433** | 3.2434 (−0.0001) | 3.3084 (−0.0405) |
| | 20 | **5.2274** | 5.2275 (−0.0001) | 5.2729 (−0.0175) |
| 2026 | 1 | 3.7250 | 3.7254 | **3.7203** (+0.0025) |
| | 5 | 7.5993 | 7.5997 | **7.5063** (+0.0243) |
| | 20 | **14.2763** | 14.2761 | 14.3669 (−0.0127) |

- **2023–2025 (primary):** neither benchmark beats the RW at any horizon. All Holm-adjusted DM and CW p-values are
  ≥ 0.20. ARIMA's forecasts are almost identical to the RW (R²_OS ≈ −0.0001). The price-only GRU is slightly worse,
  mostly at h = 5, where one seed is much worse than the others (per-seed RMSE 3.245–3.386).
- **2026 (secondary, previously seen period):** the price-only GRU has CW p = 0.018 at h = 5 (Holm 0.055) and
  Pesaran–Timmermann p = 0.018. Neither survives the correction, and 2026 is not a clean holdout.
- These are the reference numbers the GRU + news model has to beat.


## Status and blockers

- **Done:** data audit of market data; leakage tests written; ARIMA, price-only GRU and RW run and evaluated;
  Ridge + news and XGBoost + news implemented and smoke-tested on price-only inputs (no results saved).
- **Blocked: GDELT tone (and a fresh full-range volume file).** The DOC API now answers HTTP 429 to every request
  from this server (AWS EC2, us-east-1), even a 1-day query after more than 6 quiet minutes, with no `Retry-After`.
  The same request from Anthropic's web-fetch infrastructure also got 429. There are no Google Cloud / BigQuery
  credentials here. GDELT's raw GKG files cannot reproduce the full-text `"crude oil"` query without changing the
  features. Volume is complete (`exploratory_2026-12-04/`); tone exists only for 2017.
- **To finish once tone and volume files are in `data/gdelt/raw/`:**
  `python 25_gdelt_fetch.py --register` (checksums + 2017 cross-check), `python -m pytest tests/test_gdelt.py -q`,
  `python 26_gdelt_gru.py --models gru_price_news ridge_news xgb_news`, `python 26_gdelt_gru.py --evaluate`.


## Limitations

- **Short training period** (2017–2021, ≈1,200 samples), forced by the API's 2017 start.
- **The 2026 period is not clean:** issue #10 and #20 results for 2026 were already seen, and GDELT outages cluster there.
- **GDELT values are not point-in-time.** The DOC API recomputes counts and tone from today's index, so history may
  differ slightly from what was visible on each day.
- **One fixed query (`"crude oil"`, English sources).** Other queries were not tried, to avoid searching over specifications.
- **ARIMA is re-estimated during the test period and the other models are not.**
- **Results cover WTI spot at 1–20 trading days only.** They say nothing about volatility or longer horizons.


---

# Exploratory experiment: attention-only GDELT features (not the pre-registered design)

**Why:** the pre-registered design above needs GDELT tone, which could not be downloaded (see Status and blockers).
To finish a meaningful experiment with the data already in hand, the same pipeline was run with the two
**attention** inputs only. This is a separate, exploratory experiment. The original design, config
(`gdelt_config.yaml`) and results folder (`results/gdelt/`) are unchanged, and that experiment can still be completed
once tone is available.

**What differs** (`gdelt_attention_config.yaml`; everything else identical):

| | Pre-registered | Attention-only (exploratory) |
|---|---|---|
| News inputs | `news_share`, `d_news_share`, `tone`, `tone_mean5` | `news_share`, `d_news_share` |
| GDELT data | `data/gdelt/raw/` (volume + tone) | `data/gdelt/raw/exploratory_2026-12-04/` (full-range volume) |
| Outputs | `results/gdelt/` | `results/gdelt_attention/`, `data/gdelt/processed_attention/` |

Model names keep the suffix `_news`; here "news" means attention only. ARIMA and price-only GRU predictions are
copied from `results/gdelt/` (they do not use GDELT; see `results/gdelt_attention/PROVENANCE.txt`).
The leakage tests pass on this data: `GDELT_CONFIG=gdelt_attention_config.yaml python -m pytest tests/test_gdelt.py`
(8 passed). The tests found one bug before training, now fixed: the input scaler dropped training rows with missing
news, which rescaled the price column slightly differently in the news models. The price-only results were unaffected.

Run: `python 26_gdelt_gru.py --config gdelt_attention_config.yaml --models gru_price_news ridge_news xgb_news`
(three parallel processes), then `--evaluate`.

## Results (test 2023–2025, 746 origins; RMSE USD/bbl, R²_OS vs RW in brackets)

| h | Random walk | ARIMA | GRU price-only | **GRU + attention** | Ridge + attention | XGBoost + attention |
|---|---|---|---|---|---|---|
| 1 | 1.4543 | 1.4544 (−0.000) | 1.4548 (−0.001) | 1.4628 (−0.012) | 1.6165 (−0.236) | **1.4533 (+0.001)** |
| 5 | 3.2433 | 3.2434 (−0.000) | 3.3084 (−0.041) | 3.3653 (−0.077) | 3.6089 (−0.238) | **3.2380 (+0.003)** |
| 20 | **5.2274** | 5.2275 (−0.000) | 5.2729 (−0.018) | 6.5920 (−0.590) | 5.7784 (−0.222) | 5.3377 (−0.043) |

**Tests** (DM > 0 means the first model is less accurate; Holm across horizons):
- **GRU + attention vs GRU price-only:** the news model is **worse**. Significant at h = 20 (DM 3.27, Holm p = 0.003);
  not significant at h = 1 or 5.
- **Against the random walk:**
  - GRU + attention is significantly **worse** at h = 5 (Holm p = 0.036) and h = 20 (Holm p = 0.001).
  - Ridge + attention is significantly **worse** at every horizon (Holm p ≤ 0.011).
  - No model beats the RW. Every Clark–West Holm p-value is ≥ 0.28. XGBoost's small gains at h = 1 and 5 are not
    significant (CW p = 0.09 and 0.14 before correction).
- **Masking check:** setting the news inputs to their training mean makes the GRU **better** (h = 20 RMSE 6.59 → 5.42;
  Holm p = 0.011). The network does use the attention inputs, and they hurt.
- **2026 (secondary):** same picture. No model significantly beats the RW. Ridge is significantly worse.

**Likely cause (diagnosis, not tested):** `news_share` is not stable across periods. Its mean is 2.77 (SD 0.33) in
training, 2.51 in 2023–2025 (−0.8 training SDs) and 3.34 in 2026 (+1.7 SDs). Models that map the level of attention
to future returns extrapolate badly when the level shifts. The flattened 90-input Ridge is hit hardest. XGBoost stops
after 0–24 trees and stays close to the RW, so it does almost no harm.

**Conclusion:** with these features and this design, GDELT attention does **not** improve WTI forecasts. It makes
the GRU significantly worse at 20 days. This matches the literature reviewed earlier: attention and volume measures
help forecast oil **volatility**, not the price level. The result says nothing yet about **tone**, the second half of
the pre-registered design.

**Not done, to avoid tuning on the test set:** using only `d_news_share`, or a rolling-normalized share. Either
would be a new, post-hoc design, so it would need a fresh holdout (e.g. 2026 only), and 2026 has already been seen.

## Alternative news-sentiment datasets checked (2026-12-04)

| Dataset | Coverage | Usable here? |
|---|---|---|
| GDELT DOC API tone (pre-registered) | 2017– | **Blocked**: HTTP 429 from this server and from Anthropic's fetch infrastructure |
| GDELT raw GKG files (data.gdeltproject.org, reachable) | 2015– | Not without changing the design: no full-text "crude oil" match, so a theme filter would be needed; TB-scale download |
| **SF Fed Daily News Sentiment Index** ([page](https://www.frbsf.org/research-and-insights/data-and-indicators/daily-news-sentiment-index/)) | daily 1980 – 2026-11-29, complete | **Best available substitute, saved** in `data/alt_news/`. Caveats: economic news in general, not oil; very smooth (autocorrelation 0.997); revised at each update; source changed in 2021 |
| `baptle/financial_headlines_market_based` (HF, MIT) | 2010–2011 only; labels derived from **next-day** price moves | No: wrong period, and its labels leak the future |
| `RichardVR/GDELT_Alpha_and_Trading_Strategy` (HF) | 2020 – 2025-06, copper news | No: not oil; misses 2017–2019 and late 2025 |
| CrudeOilNews corpus ([GitHub](https://github.com/meisin/CrudeOilNews-Corpus)) | 425 annotated articles | No: event extraction, not a daily series |
| Hashami & Maldonado Reuters headlines ([GitHub](https://github.com/Romina-Hashami/Textual_Direction_Prediction_Oil_Volatility)) | 2014–2024 | Reuters content; redistribution not confirmed |
| CrudeBERT ([HF model](https://huggingface.co/Captain-1337/CrudeBERT)) | a model, not data | Needs a headline corpus |
| RavenPack via WRDS | 2000– | Paid subscription |
| FNSPID (S&P 500 company news) | 1999–2023 | Company news; ends before the 2024–2025 test years |
