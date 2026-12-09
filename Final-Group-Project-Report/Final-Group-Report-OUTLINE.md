# Final Group Project Report — OUTLINE

> **Superseded:** the written report is `Final-Group-Report.md` in this folder. It resolves the open items
> below (seed-averaged test results, the Hormuz label caveat, the 2026 holdout note, Table 1, run times,
> the Chronos-2 reference and the final 2026 check of the rolling winners). Keep this file as the planning
> skeleton only.

> **How to use this file:** this is the skeleton for the Word report, following the eight sections the
> guidelines require. Write the report in Word, export it as PDF and save it in this folder
> (e.g. `Final-Group-Project-Report/Group4-Final-Report.pdf`). Figure paths are relative to the repo root.
> **All results (figures and tables) go in the main body, not in appendices.**
>
> **Results status:** every number below comes from the final model (`Code/config.yaml`, PR #36 "Final
> model: DTDNN + satellite in levels") and the experiment folders in `Code/results/`, and matches the README.
> If anything in `config.yaml` changes, rerun `python -m main_model.train` and `python -m main_model.test`
> and update §0 and §5. Open items are marked `[TODO]`.

**Title:** A Dual-Memory Time-Delay Network with Satellite Supply Data for Forecasting Crude Oil Prices<br>
**Group 4:** Ingri Katherine Quevedo Rocha, Aditi Shukla, Aidan Carlisle, Constantine Zhang

---

## 0. Key findings at a glance (for the abstract and conclusion)

- One network forecasts WTI 1, 5 and 20 business days ahead from two time scales: 250 days of market
  drivers (long memory, a distributed time-delay neural network, DTDNN) and 20 days of WTI growth plus
  Strait of Hormuz oil supply measured from satellite images (short memory, an LSTM).
- **Final model choice:** among the input variants, the DTDNN with the satellite supply in levels had the
  best 2025 validation score (20-day RMSE 3.67 vs 4.16 for the random walk) → `results/input_ablation_tdnn_supplylevel/`
- **Validation 2025** (final run, best epoch 5 of 25): price RMSE 1.29 / 2.93 / 3.69 USD/bbl at
  h = 1 / 5 / 20, mean 2.63, against 2.83 for the random walk → `training_history.csv`
- **Test 2026** (the Hormuz shock): RMSE 3.62 / 7.43 / 16.45 USD/bbl at h = 1 / 5 / 20 (single seed),
  against 3.62 / 7.47 / 15.13 for the random walk. Averaged over 3 seeds the same network scores
  3.62 / 7.50 / 15.33, so the 20-day gap is partly seed noise → `test_metrics.csv`,
  `results/input_ablation_tdnn_supplylevel/summary.md`
- **Rolling selection over 2019–2025** (90 candidate networks, 3 seeds each): the best single network
  beats the random walk in 6 of 7 years, but only by 0.6% on average (3.894 vs 3.920); the top-5
  combination by 0.8% (3.890). 9 of the top 10 networks are DTDNNs → `results/rolling_select/summary.md`
- **Ship detector:** AP 0.82 on Ai2 validation chips; after fine-tuning, AP 0.92 on Hormuz validation and
  0.88 (recall 0.94) on Hormuz test chips → `Code/input_models/satellite/weights/*/metrics.json`
  (`[TODO]` confirm the Hormuz chip labels were checked by hand; until then the Hormuz scores measure
  agreement with the stage-1 detector's pre-annotations)
- **Honest conclusion:** daily oil-price growth is close to unpredictable, as the oil-forecasting
  literature expects (Alquist, Kilian & Vigfusson, 2013). Every gain we found over the random walk is
  about the size of the noise between training runs, and no input variant chosen on validation holds up on
  its test year with significance after the Holm correction (`Code/main_model/README_comparisons.md`).

---

## 1. Introduction
- Motivation: oil prices drive inflation, trade and policy; daily returns have almost no memory, while
  supply shocks (2008, 2020, 2022, 2026) move prices within days (Kilian, 2009)
- Idea: give one network the information that matters at each time scale
  - Long memory: slow macro-financial relationships (the drivers an ARIMAX would use), read by a DTDNN
  - Short memory: the recent price path and the physical oil supply through the Strait of Hormuz, measured
    from space, read by an LSTM
- Objective: improve the chosen performance index (price RMSE in USD/bbl) through the network's design and
  training (forward pass, backpropagation, gradient descent), always against the random walk
- Contributions
  - A dual-memory network (DTDNN + LSTM) that fuses two time scales in one end-to-end model
  - A daily oil-supply series for the Strait of Hormuz built from Sentinel-2 images with our own ship
    detector, cross-checked against IMF PortWatch AIS
  - A leak-free evaluation: split by forecast date, publication delays, model selection on seven
    walk-forward years, and a final test on 2026, the year of the Hormuz closure
  - A documented record of what did not work (§4.2)
- Team contributions (one line each, `[TODO]` confirm with each member)
  - Ingri Quevedo: satellite pipeline and ship detector, project structure, main-model experiments
    (stationarity, GPR, Trends, rolling selection, gamma memory, NARX), presentation and live demo
  - Constantine Zhang: chart-image CNN, TDNN long memory, LSTM + TDNN combination, input comparisons,
    final model
  - Aidan Carlisle: baselines (ARIMA, ARIMAX), evaluation fixes (negative price, DM variance,
    Clark-West, out-of-sample R²), regime-switching and volatility models, futures-curve Kalman model
  - Aditi Shukla: Chronos-2 experiments, futures-basis and economic LSTM benchmarks, news-sentiment study
- Outline of the rest of the report

## 2. Description of the Data Set
- **Market data (long memory)** → `Data/FRED/`, `Data/YAHOO/`, `Code/config.yaml`
  - 13 daily series: WTI and Brent; broad dollar index, 10-year and 2-year Treasury yields, fed funds rate,
    10-year breakeven inflation (FRED); DXY, gold, S&P 500, VIX, natural gas, energy ETF XLE (Yahoo Finance)
- **Satellite supply data (short memory)** → `Data/satellite/`, `Data/processed/satellite_features.csv`
  - Sentinel-2 L2A images of the Strait of Hormuz from January 2023 (10 m, optical, cloud-filtered;
    Drusch et al., 2012)
  - Five daily series: satellite tanker flow (million barrels/day), tanker capacity at anchor, large ships
    in the lanes, days since the last clear image, IMF PortWatch AIS tanker flow (3-day publication delay);
    plus an availability flag
  - Coverage: 512 of the 4,705 training origins (11%) have satellite data; all validation and test origins do
- **Tested and switched off** (details in §4.2)
  - Chart images: WTI futures (CL=F) OHLCV, each 20-day window drawn as a 32 × 60 image (Ren et al., 2024)
  - Geopolitical Risk index (Caldara & Iacoviello, 2022) and Google Trends, with publication delays
- Cleaning → `Code/data_collection/build_dataset.py`
  - Business-day calendar, forward fill up to 5 days
  - WTI's −37.63 USD settlement of 2020-04-20 is **interpolated** (11.26), not floored at 1 USD: flooring
    created daily log returns of −290% and +219% that doubled the measured volatility of the whole sample
  - Before the satellite series start (2023) they are held at their first value and the flag is 0
- Transformations → `Code/main_model/data.py`, `results/stationarity/`
  - The price level is close to a unit root (ADF −3.03, p = 0.032; Dickey & Fuller, 1979); the daily log
    growth is stationary (ADF −11.5). Prices and indices enter as log growth, rates as daily differences
    (a log growth of a rate near zero explodes), supply in levels
  - Standardised with training-set statistics, capped at ±5 sd (20 April 2020 is −17 sd)
- Sample and split → `Data/processed/levels.csv`, `levels_info.json`
  - 5,455 business days, 2006-01-02 to 2026-11-30 (the dollar index starts in 2006)
  - By forecast origin: train 2006–2024 (4,705 origins), validation 2025 (260), test 2026 (237);
    targets that cross into a later block are masked
- **Figure 1:** WTI price level and its daily log growth with ACF → `Code/results/stationarity/wti_stationarity.png`,
  `wti_growth_stationarity.png`
- **Figure 2:** example chart images → `Data/charts/examples.png`
- **Table 1:** descriptive statistics of every input; correlation of daily returns with WTI `[TODO]`

## 3. Deep Learning Network and Training Algorithm
- Background: tapped delay lines and time-delay networks (Hagan & Jafari; Waibel et al., 1989), dilated
  1-D convolutions (van den Oord et al., 2016); RNNs, vanishing gradients, and how LSTM gates fix them
  (Hochreiter & Schmidhuber, 1997)
- DTDNN and LSTM equations (forget, input, output gates; cell state)
- **The main model** → `Code/main_model/model.py`
  - Long memory, DTDNN: 250-day window × 13 inputs; 7 dilated 1-D convolution layers (32 channels,
    kernel 3, dilations 1, 2, 4, …, 64, receptive field 255 days); dense layer on the last time step → 64
    neurons (tanh)
  - Short memory, LSTM: 20-day window × 7 inputs (WTI growth, 5 supply series, flag), 1 layer × 32
  - Fusion: concatenate [e_long, a_short] (96) → dense 64 → ReLU → dropout 0.2 → 3 outputs
    (log growth at h = 1, 5, 20); price forecast P̂(t+h) = P(t)·exp(ĝ)
  - **33,667 parameters:** DTDNN 22,016; LSTM 5,248; fusion 6,403
  - **Figure 3:** architecture diagram (README / presentation slide 3)
- **Training algorithm** → `Code/main_model/train.py`
  - Forward pass on shuffled mini-batches of 64; masked MSE on the standardised log growth over the three
    horizons (missing targets ignored)
  - Backpropagation (through time for the LSTM)
  - Gradient clipping at norm 1 (Pascanu et al., 2013); Adam (Kingma & Ba, 2015; lr 1e-3, L2 1e-5)
  - Performance index (price RMSE in USD/bbl, mean over horizons) after every epoch on the validation year;
    keep the best epoch; early stopping after 20 epochs without improvement (max 200)
- **Input model: the ship detector** → `Code/input_models/satellite/`
  - Faster R-CNN v2 (Ren et al., 2015): ResNet-50 (He et al., 2016) + FPN (Lin et al., 2017), COCO weights
    (Lin et al., 2014); smaller anchors (16–256 px) for 1–35 px ships, 512-px chips upsampled to 800 px,
    2-class output (background + vessel)
  - Stage 1: 15,000 Ai2 Sentinel-2 chips (Beukema et al., 2023; half with ships), 6 epochs, SGD lr 0.01 →
    val AP 0.82
  - Stage 2: 300 Hormuz chips split 200/40/60 by date, 15 epochs, SGD lr 0.003 → val AP 0.92, test AP 0.88,
    recall 0.94 (see the label caveat in §0)
  - SGD with momentum 0.9, weight decay 1e-4, warm-up + cosine learning rate, gradient clipping at norm 10;
    flips, 90° rotations and radiometric jitter as augmentation
  - Performance index: Faster R-CNN multi-task loss for training; centre-distance matching (10 px = 100 m)
    for AP, precision, recall, F1 and the per-chip count error
  - Detections kept only on water (NDWI > 0; McFeeters, 1996); ship length → deadweight tonnes → barrels;
    scaled to a daily flow and calibrated against IMF PortWatch AIS (2023–2025)
  - **Figure 4:** Hormuz chips with detector boxes → `Code/input_models/satellite/figures/labels_preview_hormuz.png`

## 4. Experimental Setup
- Supervised framing: origin t, inputs known at the close of t, targets log(P[t+h] / P[t]) for h = 1, 5, 20;
  forecast price = P[t] · exp(predicted growth)
- Avoiding leakage: split by origin, targets crossing a boundary masked, scaling statistics from training
  rows only (supply series: from rows where they are observed), saved with the model and reused in testing;
  publication delays for AIS (3 days), GPR and Google Trends
- Implementation: PyTorch; AWS g5.xlarge (NVIDIA A10G GPU) for the experiments and detector training;
  the demo runs on a laptop CPU. Run time `[TODO]`
- Mini-batches: 64 shuffled windows; Adam with learning rate 1e-3
- Overfitting: early stopping (patience 20), dropout, L2 regularization, gradient clipping, input cap;
  every version reaches its best validation score within the first few epochs → `training_curves.png`
- Extrapolation: 2026 is a regime the model never saw (the strait closed on 28 February; AIS flow fell from
  16–21 to ~3 million barrels/day)
- Performance index and metrics: RMSE (USD/bbl, the index), MAE, MAPE, directional accuracy (reported as
  undefined for the random walk, which never predicts a move); out-of-sample R² against the random walk
  (Campbell & Thompson, 2008)
- Significance: Diebold-Mariano (1995) with Newey-West (Bartlett) variance (Newey & West, 1987),
  Clark-West (2007) for nested models, Pesaran-Timmermann (1992) for direction, Holm (1979) correction;
  pairs fixed before running
- **Honesty note:** 2026 is not an untouched holdout. It was seen in earlier project work, and the GPR,
  Trends and interaction decisions used the observation that their validation gains did not carry over
  to 2026. The rolling selection (2019–2025) is the clean model-selection evidence.

### 4.1 How the project evolved (decisions from the commit history and pull requests)

| Date | Step (PR / commit) | Decision and reason |
|---|---|---|
| Nov 14 | Baselines (PR #5) | Interpolate the negative 2020 price; fix the DM variance with Bartlett weights (the unweighted version made a 0.05% gain look significant, p < 0.001 → p = 0.25); add Clark-West and out-of-sample R². ARIMA(1,1,1) and ARIMAX tie the random walk |
| Nov 22 | First full pipeline on AWS | LSTM/GRU grid (54 runs), SHAP and ablations; no network beat the random walk |
| Nov 25 | New project structure (PR #11) | Three paths: ARIMA vs LSTM vs GRU, price charts as input, satellite images of Hormuz |
| Nov 25–27 | Chart CNN (PR #15) | Image CNN after Ren et al. (2024) and Jiang, Kelly & Xiu (2023), later used as a P(up) input to the LSTM |
| Nov 29 | Chronos-2 (PR #16) | Pre-trained forecaster as an anchor or as inputs; neither beats the LSTM or the random walk |
| Nov 30–Dec 2 | Satellite pipeline (PR #17) | Download 2023–2026 scenes, train the detector; validation against PortWatch delayed while the site was down |
| Dec 2 | Regimes and volatility (PR #18) | Markov-switching P(stressed) adds nothing to price forecasts after Holm; volatility *is* predictable (21–26% explained) but networks only match GARCH/HAR. Supports separating long and short memory |
| Dec 2–4 | Simplified main (PR #24) | Side experiments archived in `main_archive`; main keeps only the oil-price model |
| Dec 4 | Chart ablation (PR #26) | Chart branch adds no skill (3 seeds): switched off |
| Dec 4–5 | Futures basis and news (Aditi) | Futures-basis ridge gives a small 1-day signal that replicates on 1990–1999; news inputs (EIA, FNSPID, FinBERT) make networks worse. Kept as benchmarks outside the main model |
| Dec 5 | TDNN + LSTM (PR #29) | TDNN long memory beats the LSTM on validation; the LSTM + TDNN average is best on 2026 (8.620) |
| Dec 5 | Stationarity, GPR, Trends, architecture | Growth inputs and target; ±5 sd cap; GPR, Trends and interaction features off (validation gains do not carry over); one calm validation year is not enough to choose → rolling selection |
| Dec 6 | Rolling selection, gamma memory, NARX (`Ingri_archive`) | 90 candidates on 2019–2025: best −0.6% vs the random walk. Gamma memory and forget-gate bias worse; ensemble adds 0.1%; NARX and weight-decay grid not run. Not merged |
| Dec 6–7 | Input comparisons (PR #33, #35) | Satellite vs AIS vs chart, LSTM vs TDNN, supply in growth vs levels: no version beats the random walk reliably; image series add little beyond AIS |
| Dec 7 | Futures-curve Kalman model (Aidan) | Futures-curve states as long-memory inputs make RMSE worse (+4.2%); off |
| Dec 8 | Final model (PR #36) | DTDNN + satellite supply in levels, chosen on 2025 validation |
| Dec 8 | Live demo (PR #37) | Ship counter and forecast time machine in the presentation |

### 4.2 Experiments to improve the index

| # | Experiment | Result | Kept? | Evidence |
|---|---|---|---|---|
| 1 | Target and inputs: growth vs levels | Levels target 57–243% worse; levels model 78% worse on validation (4.80 vs 2.69), 22% worse on test (10.69 vs 8.78) | Growth | `results/transform_experiments/` |
| 2 | Long memory: DTDNN vs 2-layer LSTM | 20-day validation RMSE 3.67 vs 4.14 (DM Holm p = 0.017), half the weights; no gain on 2026 | DTDNN | `results/experiments/` |
| 3 | Chart branch (CNN on price images) | +180,832 weights; validation 2.87 vs 2.82, test 8.72 vs 8.67 | Off | `results/chart_ablation/` |
| 4 | Satellite vs AIS-only supply inputs | DTDNN + satellite best on validation at 20 days (R² +22% vs the random walk; CW p = 0.03, Holm p = 0.26); on 2026 about level with the random walk | Satellite (levels) | `results/input_ablation_tdnn_supplylevel/` |
| 5 | Geopolitical Risk index, delays 1–10 days (126 runs) | Up to −5% on 2025 validation, no gain on 2026 | Off | `results/gpr_experiments/` |
| 6 | Google Trends, 8 series, 5 delays | No consistent gain | Off | `results/trends_experiments/` |
| 7 | Interaction features / layer, deeper networks (108 runs) | Only deeper networks avoid hurting 2026; none beats the LSTM + TDNN average | Off | `results/arch_experiments/`, `results/combo_experiments/` |
| 8 | Rolling selection of 90 candidates | See §5.4 | — | `results/rolling_select/` |
| 9 | Gamma memory branch (de Vries & Principe, 1992) | Worse in 15 of 18 networks (median +3.1%), even with μ at 30 × the learning rate | Off | `results/rolling_select/` |
| 10 | LSTM forget-gate bias 1 (Gers et al., 2000) | LSTMs worse (median +1.5%), TDNNs unchanged | Off | `results/rolling_select/` |
| 11 | Top-5 forecast combination | −0.1% against the best single network | Not used | `results/rolling_select/` |
| 12 | NARX error feedback; AdamW (Loshchilov & Hutter, 2019) / dropout grid | Implemented, not run (no network clearly beat the random walk) | — | `main_model/feedback.py` |
| 13 | Side studies (archived): regimes, Chronos-2, futures basis, news, futures-curve Kalman | No gain on price forecasts after Holm | Off | `main_archive`, commit messages |

## 5. Results  *(most important section)*

### 5.1 Training → `training_history.csv`
- **Figure 5:** loss curves and the validation performance index per epoch → `Code/results/training_curves.png`
- Best epoch 5; early stopping at epoch 25. Validation RMSE at the best epoch: 1.29 / 2.93 / 3.69
  (mean 2.63) against a random walk of 2.83 (mean). The early best epoch is a sign of how little signal
  there is to fit

### 5.2 Test performance on 2026 → `test_metrics.csv`, `test_metrics.md`

| h | n | RMSE (USD/bbl) | Random walk RMSE | MAE (USD/bbl) | MAPE (%) | Directional accuracy |
|---|---|---|---|---|---|---|
| 1 | 237 | 3.62 | 3.62 | 2.47 | 2.76 | 48.4% |
| 5 | 233 | 7.43 | 7.47 | 5.80 | 6.41 | 52.4% |
| 20 | 218 | 16.45 | 15.13 | 14.13 | 15.68 | 45.0% |

- Matches the random walk at 1 day, slightly better at 5 days, 9% worse at 20 days (single seed; the
  3-seed average is 1.3% worse at 20 days); directional accuracy is close to a coin flip. Discuss why: the
  supply inputs fell far outside the training range after 28 February
- **Figure 6:** forecast vs actual price through 2026 → `Code/results/test_forecast.png`

### 5.3 Single validation year vs the 2026 test → `results/arch_experiments/`, `results/combo_experiments/`

| Network (mean RMSE) | Validation 2025 | Test 2026 |
|---|---:|---:|
| Best on validation: DTDNN, inputs in levels, growth target | 2.557 | 9.515 |
| Average of an LSTM and a TDNN forecast | 2.718 | 8.620 |
| LSTM, inputs in levels, growth target | 2.673 | 8.697 |
| Random walk | 2.826 | 8.742 |

- The best network on validation (9.5% better than the random walk) is 9% worse on 2026; the lesson that
  led to rolling-window selection
- **Figure 7:** levels vs growth → `Code/results/transform_experiments/rmse_vs_growth.png`
- **Figure 8:** LSTM vs DTDNN long memory and the chart ablation against the random walk →
  `Code/results/experiments/rmse_vs_rw.png`, `Code/results/chart_ablation/rmse_vs_rw.png`
- **Figure 9:** GPR and Google Trends by publication delay → `Code/results/gpr_experiments/lag_grid.png`,
  `Code/results/trends_experiments/lag_grid.png`

### 5.4 Rolling-window selection, 2019–2025 → `results/rolling_select/summary.md`

| | Rolling mean RMSE | vs random walk | Years better than the random walk |
|---|---:|---:|---:|
| Forecast combination of the top 5 TDNNs | 3.890 | −0.8% | |
| DTDNN with interaction layer (`supply_level_layer_tdnn`) | 3.894 | −0.6% | 6 of 7 |
| Same with forget-gate bias 1 (`growth_layer_tdnn__fgate1`) | 3.894 | −0.5% | 4 of 7 |
| Random walk | 3.920 | | |

- 9 of the top 10 and all of the top 5 networks are DTDNNs; models with inputs in levels and a plain
  TDNN came last (up to 16% worse than the random walk)
- Explain why RMSE differs between tables: it grows with the price level and volatility of each year
  (about 2.8 on 2025, 3.9 on 2019–2025, 8.7 on 2026)
- `[TODO]` explain why the final model (chosen on 2025 validation, concatenation fusion) differs from the
  rolling winner (interaction layer). Either retrain the rolling winner on the usual split and report it on
  2026, or state that the final model was fixed before the rolling results and why it was kept

### 5.5 The satellite input → `Code/input_models/satellite/figures/`
- **Figure 10:** supply series through the 2026 closure → `supply_series.png`
- **Figure 11:** satellite vs AIS flow, and the calibration fit → `satellite_vs_ais_flow.png`,
  `calibration_scatter.png`
- **Figure 12:** satellite input effect on the DTDNN → `Code/results/input_ablation_tdnn_supplylevel/rmse_vs_rw.png`
- Detector accuracy table (Ai2 validation; Hormuz validation and test): AP, precision, recall, F1, count
  error. The detector over-counts by about 1.2 ships per Hormuz test chip; the AIS calibration removes this
  level bias. In normal years the image series has outliers up to 62 million barrels/day (AIS never exceeds 27)
- The image series add little beyond the AIS column (input comparisons, PR #33)

- Explain **every** figure and table in the text, and connect each result back to the objective

## 6. Summary and Conclusions
- What the network achieves at each horizon, in one paragraph: on par with the random walk at 1 and 5 days
  on 2026, worse at 20 days; about 0.6–0.8% better than the random walk across 2019–2025
- What we learned
  - Daily oil-price growth is close to unpredictable; gains over the random walk are about the size of
    the seed-to-seed noise. Volatility, by contrast, is predictable (side study)
  - Architecture matters more than extra inputs: the DTDNN beats the LSTM on long memory with half the weights
  - Satellite data works as a measurement (the 2026 closure is visible from space), but its short history
    limits its value as a forecasting input
  - One validation year is not enough to choose a model; rolling windows and several seeds are needed
  - Evaluation details matter: a floored negative price and an unweighted DM variance both produced
    misleading results before they were fixed
- Limitations: one test year dominated by one shock, and not an untouched holdout; satellite data only from
  2023 (off in the rolling years); detector over-counting and unverified Hormuz labels; optical images miss
  cloudy days; ship type inferred from length only; single-seed final test
- Future work: Sentinel-1 radar (sees through clouds), more chokepoints and terminals, a longer satellite
  history, NARX feedback and the regularization grid, rolling re-training through 2026, forecasting
  volatility as well as price

## 7. References
Full entries for 1–20 are in the README. Add these, cited in this report:

21. Alquist, R., Kilian, L., & Vigfusson, R. J. (2013). Forecasting the price of oil. In G. Elliott &
    A. Timmermann (Eds.), *Handbook of Economic Forecasting* (Vol. 2, pp. 427–507). Elsevier.
22. Kilian, L. (2009). Not all oil price shocks are alike: Disentangling demand and supply shocks in the
    crude oil market. *American Economic Review*, 99(3), 1053–1069.
23. Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything
    beat the historical average? *Review of Financial Studies*, 21(4), 1509–1531.
24. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and
    autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
25. van den Oord, A., et al. (2016). WaveNet: A generative model for raw audio. arXiv:1609.03499.
26. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
27. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). Feature pyramid
    networks for object detection. *CVPR*.
28. Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV*.
29. Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational
    services. *Remote Sensing of Environment*, 120, 25–36.
30. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of
    open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.
31. Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the
    business cycle. *Econometrica*, 57(2), 357–384.
32. Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of
    Econometrics*, 31(3), 307–327.
33. Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial
    Econometrics*, 7(2), 174–196.
34. Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. *Transactions on Machine
    Learning Research*. (`[TODO]` add the Chronos-2 technical report used in PR #16)
35. Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
36. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.

- Data sources: FRED series pages, Yahoo Finance, Google Trends, Copernicus Sentinel-2 via Earth Search,
  IMF PortWatch, Ai2 Sentinel-2 vessel dataset
- **Links to any websites / GitHub repos we borrowed code from** (required by the guidelines): torchvision
  Faster R-CNN (https://github.com/pytorch/vision); Ai2 `rslearn_projects` (https://github.com/allenai/rslearn_projects);
  torchgeo SSL4EO weights (https://github.com/microsoft/torchgeo)

## 8. Appendix — Code Listings
- `Code/main_model/` (train.py, test.py, model.py, data.py, rolling_select.py), `Code/input_models/`,
  `Code/data_collection/`, or a link to the repository plus key listings
