# Final Group Project Report — OUTLINE

> **How to use this file:** this is the skeleton for the Word report, following the eight sections the
> guidelines require. Write the report in Word, export it as PDF and save it in this folder
> (e.g. `Final-Group-Project-Report/Group4-Final-Report.pdf`). Figures and tables come from
> `Code/results/` (main model), `Data/charts/` and `Code/input_models/satellite/figures/`.
> **All results (figures and tables) go in the main body, not in appendices.**
>
> **Results status:** `[TODO]` marks every number that comes from `python -m main_model.train` and
> `python -m main_model.test`. Fill them in from `Code/results/` after the final run, and rerun if
> anything in `Code/config.yaml` changes.

**Title:** A Dual-Memory LSTM with Chart and Satellite Inputs for Forecasting Crude Oil Prices
**Group 4:** Ingri Katherine Quevedo Rocha, Aditi Shukla, Aidan Carslisle, Constantine Zhang

---

## 0. Key findings at a glance (for the abstract and conclusion)

- One network forecasts WTI 1, 5 and 20 business days ahead from three kinds of information: market
  drivers (long memory), recent prices and Strait of Hormuz oil supply measured from satellite images
  (short memory), and the latest price chart as an image (CNN embedding).
- Test year 2026 (the Hormuz shock), never seen in training or model selection:
  RMSE `[TODO]` / `[TODO]` / `[TODO]` USD/bbl and directional accuracy `[TODO]` / `[TODO]` / `[TODO]`
  at h = 1 / 5 / 20 → `test_metrics.csv`
- Best epoch `[TODO]` chosen on the 2025 validation year by the performance index (RMSE in USD) →
  `training_history.csv`
- The ship detector reaches AP 0.82 on Ai2 validation chips and AP 0.88 (recall 0.94) on held-out Hormuz
  chips → `Code/input_models/satellite/weights/*/metrics.json` (`[TODO]` confirm the 300 Hormuz chip labels
  were checked by hand; until then the Hormuz scores measure agreement with the pre-trained detector's boxes)

---

## 1. Introduction
- Motivation: oil prices drive inflation, trade and policy; daily returns have almost no memory, while
  supply shocks (2008, 2020, 2022, 2026) move prices within days
- Idea: give one network the information that matters at each time scale
  - Long memory: slow macro-financial relationships (the drivers an ARIMAX would use)
  - Short memory: the recent price path and the physical oil supply, measured from space
  - A picture: the recent price chart, read the way a trader reads it (Ren et al., 2024)
- Objective: improve the chosen performance index (RMSE in USD/bbl) through the network's design and
  training (forward pass, backpropagation, gradient descent)
- Contributions (bullets)
  - A dual-memory LSTM that fuses two time scales and an image embedding in one end-to-end model
  - A daily oil-supply series for the Strait of Hormuz built from Sentinel-2 images with our own ship detector
  - A leakage-free evaluation on 2026, the year of the Hormuz closure
- Outline of the rest of the report

## 2. Description of the Data Set
- **Market data (long memory)** → `Data/FRED/fred.csv`, `Data/YAHOO/yahoo.csv`, `Code/config.yaml`
  - 13 daily series: WTI and Brent; broad dollar index, 10-year and 2-year Treasury yields, fed funds rate,
    10-year breakeven inflation (FRED); DXY, gold, S&P 500, VIX, natural gas, energy ETF XLE (Yahoo Finance)
- **Satellite supply data (short memory)** → `Data/satellite/`, `Data/processed/satellite_features.csv`
  - Sentinel-2 L2A images of the Strait of Hormuz from January 2023 (10 m, optical, cloud-filtered)
  - Five daily series: satellite tanker flow (mbd), tanker capacity at anchor, large ships in the lanes,
    days since the last clear image, IMF PortWatch AIS tanker flow; plus an availability flag
- **Chart images (CNN)** → `Data/YAHOO/ohlcv_WTI.csv`, `Data/charts/wti_charts.npz`
  - WTI futures (CL=F) open/high/low/close/volume, each 20-day window drawn as a 32 x 60 image
  - **Figure:** `Data/charts/examples.png`
- Cleaning → `Code/data_collection/build_dataset.py`
  - Business-day calendar, forward fill up to 5 days, WTI's −37.63 USD print of 2020-04-20 interpolated
  - Before the satellite series start (2023) they are held at their first value and the flag is 0
- Sample and split → `Data/processed/levels.csv`, `levels_info.json`
  - 5,455 business days, 2006-01-02 to 2026-11-30 (the dollar index starts in 2006)
  - By forecast origin: train 2006–2024 (4,705 origins), validation 2025 (260), test 2026 (237);
    targets that cross into a later block are masked
- **Figure:** WTI, Brent and the satellite supply series with the split shaded
- **Table:** descriptive statistics of every input; correlation of daily returns with WTI

## 3. Deep Learning Network and Training Algorithm
- RNN background, vanishing gradients, and how LSTM gates fix them
- LSTM equations (forget, input, output gates; cell state)
- CNN background: convolution, pooling, batch normalisation
- **The main model** → `Code/main_model/model.py`
  - Long-memory LSTM: 250-day window × 13 inputs (log returns, differences for rates), 2 layers × 64, dropout 0.2
  - Short-memory LSTM: 20-day window × 7 inputs (WTI return, 5 supply series, flag), 1 layer × 32
  - Chart encoder → `Code/input_models/charts/chart_cnn.py`: Conv 3×3 (32) → ReLU → max-pool → batch norm →
    Conv 3×3 (64) → ReLU → max-pool → batch norm → dropout 0.25 → dense 32 neurons
  - Fusion: concatenate [h_long, h_short, e_chart] (128) → dense 64 → ReLU → dropout → 3 outputs
    (log return at h = 1, 5, 20)
  - **245,987 parameters:** long LSTM 53,504; short LSTM 5,248; chart CNN 178,784; fusion 8,451
  - **Figure:** architecture diagram (presentation slide 3)
- **Training algorithm** → `Code/main_model/train.py`
  - Forward pass on mini-batches; masked MSE on standardised log returns (missing targets ignored)
  - Backpropagation (through time for the LSTMs, through the CNN for the chart branch)
  - Gradient clipping at 1.0; Adam (lr 1e-3, weight decay 1e-5); SGD with momentum as an option
  - Performance index after every epoch on the validation year; keep the best epoch; early stopping
- **Input model: the ship detector** → `Code/input_models/satellite/`
  - Faster R-CNN (ResNet-50 FPN, COCO weights), trained on the Ai2 Sentinel-2 vessel dataset
    (15,000 chips; val AP 0.82), fine-tuned on 300 Hormuz chips, split 200/40/60 by date (test AP 0.88, recall 0.94; see the label caveat in §0)
  - Ship length → deadweight tonnes → barrels; scaled to a daily flow with IMF PortWatch transits (2023–2025)

## 4. Experimental Setup
- Supervised framing: origin t, inputs known at the close of t, targets log(P[t+h] / P[t]) for h = 1, 5, 20;
  forecast price = P[t] · exp(predicted return)
- Avoiding leakage: split by origin, targets crossing a boundary masked, scaling statistics from training
  rows only (supply series: from rows where they are observed), saved with the model and reused in testing
- Implementation: PyTorch; hardware `[TODO: GPU / CPU, instance type]`; run time `[TODO]`
- Mini-batches: 64 shuffled windows; learning rate 1e-3, chosen on validation `[TODO: what was tried]`
- Overfitting: early stopping (patience 20), dropout in the LSTM, CNN and fusion layers, weight decay,
  gradient clipping; learning curves → `training_curves.png`
- Extrapolation: 2026 is a regime the model never saw (the strait closed on 28 February); discuss
- Performance index and metrics: RMSE (USD/bbl, the index), MAE, MAPE, directional accuracy (zero moves
  excluded)
- Experiments to improve the index (fill in as you run them; change one setting in `config.yaml` at a time,
  judge on validation only):

| Change | Validation RMSE | Kept? |
|---|---|---|
| Baseline configuration | `[TODO]` | |
| Long lookback 120 / 250 / 500 | `[TODO]` | |
| Hidden sizes, number of layers | `[TODO]` | |
| Chart embedding size 16 / 32 / 64 | `[TODO]` | |
| Adam vs SGD with momentum, learning rate | `[TODO]` | |
| Dropout, weight decay | `[TODO]` | |

## 5. Results  *(most important section)*

### 5.1 Training → `training_history.csv`, `training_curves.png`
- Loss curves and the validation performance index per epoch and per horizon; best epoch `[TODO]`

### 5.2 Test performance on 2026 → `test_metrics.csv`, `test_metrics.md`

| h | n | RMSE (USD/bbl) | MAE (USD/bbl) | MAPE (%) | Directional accuracy |
|---|---|---|---|---|---|
| 1 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| 5 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| 20 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

### 5.3 Forecasts through the Hormuz shock → `test_forecast.png`, `test_predictions_h*.csv`
- Forecast vs actual price in 2026; how fast each horizon reacts after 28 February

### 5.4 The satellite input → `Code/input_models/satellite/figures/`
- `supply_series.png`, `satellite_vs_ais_flow.png`: the supply drop after the closure, and where the
  satellite still sees tankers that AIS misses
- Detector accuracy table (Ai2 validation, Hormuz validation and test)

### 5.5 The chart input → `Data/charts/examples.png`
- Example images; what the encoder receives

- Explain **every** figure and table in the text, and connect each result back to the objective

## 6. Summary and Conclusions
- What the network achieves at each horizon, in one paragraph
- What we learned (technical and about the problem)
- Limitations: one test year; satellite data only from 2023; optical images miss cloudy days; ship type
  inferred from length only
- Future work: Sentinel-1 radar, more chokepoints and terminals, attention between branches, rolling
  re-training through 2026

## 7. References
- Hochreiter & Schmidhuber (1997); Ren, Jiang, Ji & Zhai (2024); Jiang, Kelly & Xiu (2023);
  Ren, He, Girshick & Sun (2015); Beukema et al. (2023); Kingma & Ba (2015); IMF PortWatch (2026)
- Data sources (FRED series pages, Yahoo Finance, Copernicus Sentinel-2 via Earth Search)
- **Links to any websites / GitHub repos we borrowed code from** (required by the guidelines)

## 8. Appendix — Code Listings
- `Code/main_model/` (train.py, test.py, model.py, data.py), `Code/input_models/`, `Code/data_collection/`,
  or a link to the repository plus key listings
