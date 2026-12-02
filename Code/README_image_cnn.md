# Image CNN – forecasting oil price direction from chart images (Ren et al., 2024)

Scripts `09` and `22`–`24`, `oilfc/imaging.py`, `oilfc/direction.py`, `oilfc/cnn_feature.py`.
Outputs live under `results/predictions/image_cnn_*`, `results/tables/direction_comparison*`, `results/cnn_feature/`
and `results/cra/followup_cnn/`. No existing script or module was changed apart from `01_fetch_data.py`, which also
saves OHLCV for `data.ohlcv_tickers`.

**Bottom line:** the image CNN does not replicate. On WTI it does not predict direction better than simple benchmarks
at any horizon, under our split or the paper's own yearly retraining. Used as an extra input to the LSTMs, its
probability does not improve forecasts in either pipeline.

## Part 1 – Replication (`09_image_cnn.py`)

**Method** (Ren, Jiang, Ji & Zhai 2024, *Journal of Forecasting* 43(7), 2809–2821):
- **Images:** every 20-day window of WTI futures (Yahoo `CL=F`, Sep 2000 – Dec 2025, 6,347 charts) drawn as a 32×60
  black-and-white chart, 3 pixel columns per day (open tick, high–low bar, close tick), rescaled per image. Volume is the
  brightness of each day's bars (the paper's change to Jiang, Kelly & Xiu 2023). `--style no_volume` and `--style jiang`
  give the paper's two alternatives.
- **Label:** up if P<sub>t+h</sub> ≥ P<sub>t</sub>, using the same target series, calendar and test origins as the RNNs
  (`levels.csv`). Days with zero price change (holidays forward-filled by `02`, 5.8% of days at h = 1) are dropped,
  because they would count as "up" and hand free hits to up-biased models.
- **Network:** paper Fig. 2: [conv 3×3, 32 → ReLU → max-pool 2 → batch norm] → [conv 3×3, 64 → ReLU → max-pool 2 →
  batch norm] → dropout 0.25 → one sigmoid unit (~24k parameters). The paper's "FC 4993" box is that unit's
  parameter count: 6 × 13 × 64 weights + 1 bias. Cross-entropy, Adam, early stopping (patience 3), 3 seeds averaged.
- **Training designs:** *fixed* = the project split (train ≤ 2018, validation 2019–2021, test 2022–2025);
  *yearly* = the paper's expanding window, refit before each test year. For the validation set we use the most recent
  30% of each window with an h-day purge instead of the paper's random 70/30 split: consecutive charts share 19 of 20
  days, so a random split puts near-copies in training and validation and early stopping is tuned on leaked data.

**Direction is scored for every model on the same test days.** A price forecast becomes a direction call by its sign.
The random walk forecasts no change, which counts as "up", so it equals the "always up" rule.

**Results, test 2022–2025** (direction accuracy; n = 995 days at h = 1, 1,042 at h = 5 and 20)

| h | Image CNN fixed | Image CNN yearly | RW (always up) | Always down | ARIMA | ARIMAX | LSTM, shap_selected |
|---|---|---|---|---|---|---|---|
| 1 | 49.6% | 46.4% | 51.6% | 48.4% | 50.8% | 52.1% | **54.8%** |
| 5 | 45.4% | 44.7% | 50.9% | 49.1% | 49.6% | 52.3% | 50.5% |
| 20 | 53.0% | 53.0% | 45.0% | **55.0%** | 51.0% | 47.7% | 54.8% |

- The CNN is below the random walk at 1 and 5 days (fixed AUC 0.478 at h = 1, Pesaran–Timmermann p = 0.85).
- At 20 days it beats the random walk only because oil fell more often than it rose in the test period;
  always predicting "down" does better. Overlapping 20-day targets leave about 52 independent moves, so differences
  of a few points at h = 20 are noise (Pesaran–Timmermann statistics at h > 1 are inflated by roughly √h).
- The one significant direction result in the table is the LSTM with SHAP-selected features at h = 1
  (54.8% vs 51.6%, Pesaran–Timmermann p = 0.002, which survives a Holm correction over the 9 models).

**Why it did not work**
1. **Too little data for the network.** About 3,200–3,400 training charts per horizon, all overlapping. Validation
   loss is lowest after 1–3 epochs and rises after that, while training loss keeps falling: the network memorises
   charts. Jiang, Kelly & Xiu trained similar networks on millions of stock charts.
2. **No usable pattern was found.** SHAP on the CNN puts 20–21% of its attribution on the last 5 days of the chart,
   less than the 25% an even spread would give (`results/figures/image_cnn_attr_h*.png`).
3. **The paper's evaluation is optimistic.** Its random 70/30 validation split leaks information between overlapping
   charts, and it reports no significance tests (its big-move comparison rests on 87 days, standard error about 5 points).
   Its return formula also gets the sign wrong when the base price is negative (20 April 2020); we use the price change.

## Part 2 – The CNN's P(up) as an LSTM input (`22`–`24`)

**Walk-forward feature (`22`).** The CNN memorises its training charts, so in-sample probabilities would leak into any
model that uses them. For each year Y from 2005 to 2026, the CNN is trained only on charts whose target date is before
1 January Y and then predicts every day of Y (3 seeds averaged). Every value the LSTMs see, in training or test rows,
is therefore out of sample. Labels come from the futures close itself, so one file serves both pipelines; each aligns
it to its own calendar (last chart dated on or before day t).

The feature has no skill on its own (`cnn_prob_quality.csv`, 2005–2026):

| h | Accuracy | Share of up days | AUC |
|---|---|---|---|
| 1 | 49.4% | 52.4% | 0.491 |
| 5 | 49.1% | 53.0% | 0.485 |
| 20 | 51.8% | 53.9% | 0.497 |

**Issue #10 pipeline (`23`):** Design 2 (Chronos-feature LSTM) with `cnn_up` as a 16th input, on the same refits,
5 seeds, samples (checked per refit) and loss mask as `20`. RMSE, USD/bbl:

| Period | h | RW | Chronos-feature LSTM | + CNN | + CNN, CNN masked |
|---|---|---|---|---|---|
| Test 2022–25 | 1 | 1.969 | 1.969 | 1.977 | 1.974 |
| | 5 | 4.303 | 4.321 | 4.326 | 4.324 |
| | 20 | 7.015 | 7.558 | 7.791 | 7.892 |
| 2026\* | 1 | 3.725 | 3.727 | 3.723 | 3.724 |
| | 5 | 7.599 | 7.648 | 7.525 | 7.557 |
| | 20 | 14.276 | 14.162 | 14.417 | 14.292 |

\* Designed after 2026 results were seen, so 2026 is not a clean holdout. The h = 5 improvement there is not significant (p = 0.47).

- Adding the CNN input does not help at any horizon (Diebold–Mariano vs the same model without it, Holm p = 0.81 on the
  test period). Masking it after training changes nothing significantly (p ≥ 0.16).
- Yet the variable-selection weights rank `cnn_up` **1st of 16** at h = 1 (0.080) and h = 5 (0.074), and 3rd at h = 20
  (uniform = 0.062).

**Original pipeline (`24`):** LSTM and GRU, feature sets `all` and `shap_selected`, with and without `CNN_UP`, on identical
samples, 3 seeds. Test RMSE at h = 1, USD/bbl (RW 1.9250):

| Model | Features | Without CNN | With CNN | CNN masked |
|---|---|---|---|---|
| LSTM | all | 1.9241 | 1.9247 | 1.9241 |
| LSTM | shap_selected | 1.9219 | 1.9234 | 1.9220 |
| GRU | all | 1.9332 | 1.9228 | 1.9228 |
| GRU | shap_selected | 1.9213 | 1.9220 | 1.9222 |

- No improvement after correction (Holm p ≥ 0.49). GRU / all has Clark–West p = 0.006, but masking the input gives the
  identical RMSE, so the gain comes from a different training outcome, not from information in the input.
- SHAP ranks `CNN_UP` **8th of 14** in the `all + CNN` LSTM (share 7.2% vs 7.1% under equal importance), so the
  team's top-4 rule would not select it.
- h = 5 and 20: *to be added.*

**Importance is not usefulness.** The two importance measures disagree: the issue #10 model's selection weights rank
a no-skill input first, while SHAP places it in the middle. Both show how much a trained model uses an input, not whether
the input improves forecasts, and a network can lean on patterns in a feature that do not carry over to new data. Only
the with-vs-without forecast comparison answers that. This matters for the project's SHAP-selection question: a SHAP
ranking should always be checked against out-of-sample forecast tests.

## Reproduction

```bash
cd Code
python 01_fetch_data.py                   # needs data.ohlcv_tickers in config.yaml
python 09_image_cnn.py                    # fixed split, all horizons and seeds (--explain adds SHAP figures)
python 09_image_cnn.py --retrain yearly   # the paper's design
python 22_image_cnn_feature.py --refresh  # ~200 CNN fits, 20–30 min on CPU; --refresh extends OHLCV into 2026
python 23_cra_cnn_feature.py              # needs 20_cra_followup_train.py results; 75 runs
python 24_rnn_cnn_feature.py --shap       # 108 runs with config.yaml settings; use --features / --horizons to subset
```

- Settings: `image_cnn` and `cnn_feature` blocks in `config.yaml` (optional; defaults are in `09` and
  `oilfc/cnn_feature.py`).
- `09`, `22`, `23` and `24` skip finished runs; `--force` retrains. `22` caches one file per CNN fit in
  `results/cnn_feature/cache/`, so it can be stopped and restarted. `23` retrains automatically if the feature file changes.
- `--eval-only` in `23` and `24` rebuilds the tables from saved forecasts without retraining.
- Not committed: model checkpoints, the feature cache and `cnn_prob.csv` (regenerated by `22`).
- Data vintage: `--refresh` downloads OHLCV up to the day it is run, so 2026 numbers will shift slightly with a new download.
