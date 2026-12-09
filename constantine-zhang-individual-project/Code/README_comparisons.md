# Input comparisons: satellite, AIS, chart, LSTM vs TDNN

Does the main model forecast WTI better with the satellite supply data, the AIS ship tracking data or the
price chart CNN, and does the long memory work better as an LSTM or a TDNN? Every version is compared
with the others and with the random walk (tomorrow's price = today's), at 1, 5 and 20 business days.

## Run everything

From `Code/`:

```
python -u -m main_model.run_comparisons
```

Finished runs are skipped, so the command can be stopped and started again. Other options:

| Option | Effect |
|---|---|
| `--setups main_lstm multi_tdnn` | run only some setups |
| `--seeds 0 1` | other seeds (default 0 1 2) |
| `--eval-only` | rebuild every table from saved forecasts, no training |
| `--force` | retrain finished runs (needed after a change to the model or the data) |
| `--deep` | deeper networks, as defined in `arch_experiments.py` |
| `--interactions feat \| layer \| both` | input x WTI interaction features, a long x short interaction layer, or both |
| `--supply growth \| level` | form of the satellite and AIS inputs (default: `config.yaml`) |

With `--deep`, `--interactions` or `--supply`, results go to separate folders and to
`results/comparisons_overview_<options>.md`, so they never overwrite the plain runs. The LSTM setups always
use the LSTM and the TDNN setups the TDNN, whatever `model.long_memory.type` says in `config.yaml`.

A single setup can also be run directly with `python -u -m main_model.input_ablation` (see its docstring
for `--long-memory`, `--test-year`, `--train-end` and `--variants`).

## Setups

| Setup | Train | Validate | Test | Versions |
|---|---|---|---|---|
| main_lstm | 2006 to 2024 | 2025 | 2026 | base, + satellite, + chart, + both, + AIS only |
| main_tdnn | same, TDNN long memory | | | same |
| fold2025_lstm | to 2023 | 2024 | 2025 | base, + satellite |
| fold2025_tdnn | same, TDNN | | | same |
| multi_lstm | to 2021 | 2022 to 2025 | 2026 | base, + AIS only |
| multi_tdnn | same, TDNN | | | same |

**Versions:**
* **Base:** long memory (WTI, Brent and 11 market and macro series as daily changes (log growth; plain differences for interest rates)) + short memory with the WTI daily return.
* **+ satellite:** adds the Hormuz supply series to the short memory: four image-based series from the ship detector, AIS flow and an availability flag.
* **+ AIS only:** adds only the AIS flow (PortWatch tanker transits, million barrels per day).
* **+ chart:** adds the chart CNN branch (20-day price and volume image).

The image-based series start on 2023-01-13 and AIS on 2019-01-08, so setups with an earlier training cutoff
leave out the versions that would have no training data.

**Training** (all versions): backpropagation through time, MSE loss on standardised log returns, Adam
(learning rate 0.001, weight decay 1e-5), batch 64, gradient clipping 1.0, early stopping on validation RMSE
(patience 20, at most 200 epochs), forecasts averaged over seeds 0, 1 and 2.

**Tests:** Diebold-Mariano (is the error lower?) and Clark-West (does the larger model add information?)
for every planned pair, with a Holm correction per split; every version against the random walk; and
Pesaran-Timmermann for direction. The pairs are fixed in `input_ablation.py` before running.

## Outputs

* `results/comparisons_overview.md`: every version in every setup as R2 against the random walk (in %),
  and the version each setup's validation would choose, scored on its test year.
* `results/input_ablation*/summary.md`: per setup, accuracy, significance tests and satellite coverage
  (also `metrics.csv`, `tests.csv`, `coverage.csv`, `rmse_vs_rw.png`).

## Findings

These findings come from the model before the merge of Ingri's changes: satellite and AIS inputs in
levels, no input cap. Main now defaults to growth inputs with a +-5 standard deviation cap; rerun with
`--force` (`--supply level` brings the supply inputs back to levels; the cap stays on) and update the numbers below.


1. **No version beats the random walk reliably.** Which version validation picks depends on the
   validation period, and no pick holds up on its test year with significance after correction.
2. **The chart hurts.** It adds 180,000 parameters and makes forecasts worse on 2025 in both architectures.
   The network does rely on it (blank charts make it much worse), but what it learns does not carry over.
3. **The TDNN's validation gains do not transfer.** Validated on 2025 it is about 18% to 22% better than the
   random walk at 20 days; validated on 2022 to 2025 that falls to 1.5%; on 2026 it is worse than the
   random walk and unstable across seeds.
4. **AIS gives the best single result.** LSTM + AIS only is chosen on 2025 and is 10% better than the
   random walk at 20 days on 2026 (Clark-West p = 0.010 against base), but not after the Holm correction
   (p = 0.22). Its seeds disagree widely, and the same input makes the TDNN 22% worse.
5. **The image series add nothing beyond AIS.** Adding them to AIS does not improve any horizon in 2025 or
   2026, so earlier "+ satellite" gains most likely came from its AIS column.

## Caveats

* **2026 includes the Hormuz closure** that began in late February 2026: AIS flow averages 3 million barrels
  per day in 2026, against 16 to 21 in 2019 to 2025. The supply inputs are then far outside their training
  range, so the models extrapolate, which explains the unstable seeds and the opposite LSTM and TDNN results.
* **Image-series outliers:** the detector reports up to 62 million barrels per day in normal years (AIS never
  exceeds 27), including one value in the 2025 validation year.
* **Overfitting:** every version reaches its best validation score within the first few epochs.
* **2026 is not an untouched holdout:** it was seen in earlier project work, so choices are made on validation.
