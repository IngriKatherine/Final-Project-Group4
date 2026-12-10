# Code: Constantine Zhang (Group 4)

My code for the group project on forecasting the WTI crude oil price 1, 5 and 20 business days
ahead. All files are copies, listed below by the part of the project they belong to; Section 3 of my
individual report describes each part. They import shared project modules (`oilfc`, `main_model`,
`input_models`), so run them from the group repository's `Code/` folder, not from here.

## mywork.py: run my part with one command

`mywork.py` runs the steps below in order. Copy it into the group repository's `Code/` folder
(or pass `--code-dir`) and run:

```
python mywork.py                       # list the steps (runs nothing)
python mywork.py --run chart-ablation  # one step
python mywork.py --run all             # charts, chart ablation, experiments, comparisons, final model
python mywork.py --run all --dry-run   # show the commands only
```

The image CNN step (`--run image-cnn`) needs the old project layout from commit `dfce314`;
the note at the top of `mywork.py` explains how to check it out.

## Part 1: replication of Ren et al. (2024) and the CNN probability as an input

| File | What it does |
|---|---|
| `09_image_cnn.py` | Draws every 20 day window of WTI futures as a 32 x 60 chart and trains the paper's CNN to predict up or down (fixed split and the paper's yearly retraining); scores every model's direction on the same test days |
| `imaging_image_cnn.py` (`oilfc/imaging.py` in the project) | Turns open, high, low, close and volume into the chart images |
| `direction.py` (`oilfc/direction.py`) | Direction accuracy and Pesaran-Timmermann tests for every model |
| `22_image_cnn_feature.py` | Walk-forward CNN probability for every day from 2005: each year predicted by a CNN trained only on earlier years |
| `cnn_feature.py` (`oilfc/cnn_feature.py`) | Builds and aligns that feature for both pipelines |
| `23_cra_cnn_feature.py` | Adds the CNN probability to the Chronos feature LSTM (issue #10) and compares it with the same model without it |
| `24_rnn_cnn_feature.py` | The same comparison for the original LSTM and GRU |
| `README_image_cnn.md` | Method, results and how to rerun this part |

Run order (from the old project layout): `09_image_cnn.py`, then `22`, `23`, `24`.

## Part 2: testing the chart input of the main model

Ingri built the chart branch into the main model from my code: `imaging_image_cnn.py` became
`input_models/charts/imaging.py`, and `chart_cnn.py` uses the convolution blocks of my replication.
Those team files (`build_charts.py`, `chart_cnn.py`) are in the group repository, not here. My part
was to test whether the branch helps.

| File | What it does |
|---|---|
| `chart_ablation.py` | Trains the main model with and without the chart (3 seeds) and scores it with blank charts |
| `significance.py` | Diebold-Mariano, Clark-West, Pesaran-Timmermann tests and Holm's correction |

```
python -m data_collection.build_charts
python -m main_model.chart_ablation
```

## Part 3: the comparisons that chose the final model

| File | What it does |
|---|---|
| `experiments.py` | Variants against a common reference: chart information as OHLCV numbers, and the TDNN long memory |
| `ensemble_eval.py` | Exploratory: equal weight average of the LSTM and TDNN forecasts (not used for the final model) |
| `rolling_test.py` | Exploratory: walk-forward re-test of that average on 2019 to 2024 |
| `input_ablation.py` | Satellite, AIS and chart inputs with pre-registered tests; options for the long memory, split, deeper fusion, interactions and supply as growth or levels |
| `run_comparisons.py` | Runs `input_ablation.py` under six setups (LSTM and TDNN; validation 2025, 2024, or 2022 to 2025) with one command and writes an overview |
| `README_comparisons.md` | How to run the comparisons and what they found |

```
python -m main_model.experiments
python -m main_model.run_comparisons                      # all six setups
python -m main_model.input_ablation --long-memory tdnn --supply level
```

## Part 4: the presentation

| File | What it does |
|---|---|
| `05_charts.py` | The chart slide of the Streamlit presentation: how the chart branch works, two example charts, a five day zoom and the ablation numbers, all read from the result files |

## Outside code

Almost all of this code was written with an AI assistant (Claude, by Anthropic) from my
specifications; see Section 6 of my report. No code was copied from websites.
