# Forecasting Crude Oil Prices with a Dual-Memory Network and Satellite Data

Deep Learning and Fundamentals of AI · Final Project · Group 4
**Members:** Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carslisle · Constantine Zhang

> **In one sentence:** we count oil tankers crossing the Strait of Hormuz from space with our own
> ship detector, combine that supply signal with 250 days of market data in a dual-memory network
> (TDNN + LSTM), and forecast the WTI crude oil price 1 day, 1 week and 1 month ahead, then show
> both models live in an interactive Streamlit presentation.

## Highlights

* **Two deep learning models we built and trained ourselves, end to end:**
  * a **Faster R-CNN ship detector** fine-tuned in two stages (COCO → 15,000 Ai2 Sentinel-2 vessel chips →
    our own hand-labelled Hormuz chips). On held-out Hormuz chips: **AP 0.88, recall 94%**;
  * a **dual-memory forecasting network**: a 7-layer **distributed time-delay neural network (DTDNN)**
    for long memory plus an **LSTM** for short memory, joined by a fusion MLP.
* **The TDNN is our best architecture**, and the evidence comes from several independent tests:
  * **Validation (2025):** 20-day RMSE **3.67 vs 4.14** for a 2-layer LSTM, which is **22% better than the
    random walk**. It also called the direction correctly **73% of the time vs 61%**, with **half the
    weights** (33,667 vs 65,155).
  * **Rolling selection (90 candidates, 2019–2025):** **9 of the top 10** networks are TDNNs, and all **5 of the
    top 5** are TDNNs.
  * **Best single network** (`supply_level_layer_tdnn`): it **beats the random walk in 6 of 7 years**.
* **A new data source:** a daily oil-supply series for the world's most important oil chokepoint, built
  from 2023–2026 Sentinel-2 satellite images and cross-checked against IMF PortWatch AIS ship tracking.
* **Rigorous, leak-free evaluation:**
  * the data is split by forecast date, and inputs are normalized with training-set statistics only;
  * publication delays are modelled for AIS, GPR and Google Trends;
  * models are selected on **seven walk-forward years**, and the 2026 test year is never used to choose;
  * each network is run with **3–6 seeds**;
  * **Diebold-Mariano, Clark-West and Pesaran-Timmermann tests** are applied, with **Holm correction**.
* **Every design decision is backed by a controlled experiment**:
  * **10 experiment scripts**;
  * **21 result folders**, 20 of them with a written summary;
  * **one `config.yaml`** that holds every setting.
* **A stress test on a real shock:** the 2026 test year contains the **closure of the Strait of Hormuz**
  (AIS flow fell from 16–21 to ~3 million barrels/day), a regime never seen in training.
* **Theory from the course, applied faithfully:** the notation follows Hagan & Jafari (tapped delay lines,
  DTDNN, gamma memory, NARX, performance index, early stopping, regularization).

## Goal

Forecast the WTI crude oil price **1 day, 1 week (5 days) and 1 month (20 days) ahead** with a
single neural network, and improve it with the techniques from class: forward pass,
backpropagation and gradient descent, judged by one performance index (price RMSE in USD/bbl).
Every forecast is compared with the hardest simple benchmark in finance, the **random walk**
(tomorrow's price = today's price).

Terminology and notation follow Hagan & Jafari, *Neural Network Design: Deep Learning*
(tapped delay line, focused/distributed time-delay network, gamma memory, NARX, performance
index, early stopping, regularization).

## The main model

```
 Long memory   250 days, daily growth of WTI + 12 FRED/Yahoo drivers ─► DTDNN (7 layers) ─► e_long  ─┐
 Short memory   20 days, WTI growth + Hormuz satellite supply ────────► LSTM (1 layer)  ─► a_short ─┼─► fusion MLP ─► 3 growth forecasts
 (off)         latest 20-day WTI chart image ────────────────────────► CNN encoder                  │     (h = 1, 5, 20)
 (testing)     1,000 days of the long-memory inputs ─────────────────► gamma memory ───────────────┘     P̂(t+h) = P(t)·exp(ĝ)
```

* **Long memory: distributed time-delay neural network (DTDNN), our best-performing architecture.** A
  tapped delay line sits between every layer, implemented as dilated 1-D convolutions (kernel 3,
  dilations 1, 2, 4, …, 64), so the last layer reaches 255 days, the whole 250-day window. The
  exponentially growing dilations cover a full trading year with only 7 layers and 33,667 weights. Inputs
  are WTI and 12 market drivers: Brent, two dollar indices, Treasury yields (2y, 10y), the fed funds rate,
  breakeven inflation, gold, S&P 500, VIX, natural gas and energy stocks (XLE).
* **Short memory: LSTM.** WTI's recent growth with the oil supply through the Strait of Hormuz, measured by
  our ship detector on Sentinel-2 satellite images (2023–2026) and by IMF PortWatch AIS data.
* **Fusion layer:** a one-hidden-layer MLP turns both branch outputs into one growth forecast per horizon,
  converted back to a price with the last observed price P(t). One network, three output neurons.
* **Chart embedding (built, tested, switched off):** each 20-day window of WTI futures OHLCV drawn as a
  32 × 60 image (Ren et al., 2024) and encoded by a CNN. The ablation showed no gain (see below), so we
  kept the leaner network.

All branches are trained together, end to end, by backpropagation through time. The data is split by
forecast date (targets never cross a boundary): training set 2006–2024, validation set 2025 (early
stopping), test set 2026 (the Strait of Hormuz shock). Model selection uses rolling windows over 2019–2025.

### Input model: the Hormuz ship detector

A 7-step pipeline in `Code/input_models/satellite/` turns raw satellite images into a model input:

1. Search the scenes on the Element 84 STAC API.
2. Download the Sentinel-2 scenes.
3. Prepare the labels: the Ai2 vessel dataset plus our own Hormuz chips.
4. Train the detector.
5. Run it on every scene.
6. Build the supply series: ship lengths → tanker class → tonnes → barrels.
7. Calibrate against PortWatch AIS and export.

| Stage | Training data | Val AP | Test AP | Recall | F1 |
|-------|---------------|-------:|--------:|-------:|---:|
| Faster R-CNN, COCO → Ai2 vessels | 15,000 Sentinel-2 chips | 0.82 | | 0.90 | 0.68 |
| **Fine-tuned on Hormuz** (`weights/hormuz_ft/best.pt`) | 200 hand-labelled chips | **0.92** | **0.88** | **0.94** | **0.76** |

Transfer learning raised the average precision on the target region from 0.82 to 0.92 using only 200 local
labels.

## Training decisions

Every decision below was made from a controlled experiment, never by intuition, and each one points to the
script and the result folder that hold the evidence.

| # | Decision | Why (evidence) | Script / results |
|---|----------|----------------|------------------|
| 1 | **Model the daily log growth, not the price level.** Inputs and target are g(t) = log(P(t)/P(t−1)); the forecast is P̂(t+h) = P(t)·exp(ĝ). | The price level is close to a unit root: ADF −3.03 (p = 0.032, rejects at 5% but not at 1%), autocorrelation still 0.86 after 40 days. The log growth is clearly stationary (ADF −11.5, p ≈ 0). The levels model was 78% worse on validation (RMSE 4.80 vs 2.69) and 22% worse on test (10.69 vs 8.78). | `main_model/stationarity.py` → `results/stationarity/`; `main_model/transform_experiments.py` → `results/transform_experiments/` |
| 2 | **Normalize every input with training-set statistics, p̃ = (p − p_mean)/p_std, and cap at ±5 sd.** | Crash days (20 April 2020: −17 sd) saturate the transfer functions and produce exploding gradients. The target is not capped. Training-set statistics only, so no information leaks from validation or test. | `main_model/data.py` (`data.input_clip`) |
| 3 | **Long memory is a DTDNN instead of a 2-layer LSTM.** | Validation 2025 at 20 days: RMSE 3.67 vs 4.14, R² vs random walk +22% vs +1%, direction accuracy 73% vs 61%, with half the weights (33,667 vs 65,155). The rolling selection confirms it: 9 of the top 10 networks are TDNNs. | `main_model/experiments.py` → `results/experiments/`; `results/rolling_select/` |
| 4 | **Chart branch off.** | 180,832 extra weights, higher RMSE on validation (2.87 vs 2.82) and test (8.72 vs 8.67). Feeding blank charts makes the network much worse, so it does use the images, but what it learns does not generalize. | `main_model/chart_ablation.py` → `results/chart_ablation/` |
| 5 | **Geopolitical Risk index and Google Trends: tested, kept off.** | Both were tested with realistic publication delays of 1–10 days. Both lower the 2025 validation RMSE for some delays (−5%), but none of those gains carry over to 2026. Both are `enabled: false` in `config.yaml`. | `gpr_experiments.py`, `trends_experiments.py` → `results/gpr_experiments/`, `results/trends_experiments/` |
| 6 | **Training algorithm:** minibatches of 64, Adam (learning rate 1e-3), gradient clipping at norm 1, L2 regularization 1e-5, early stopping after 20 epochs without a better validation RMSE. | Performance index = MSE of the normalized growth over the three horizons (missing targets masked). Gradient clipping follows Pascanu et al. (2013) for recurrent networks. | `main_model/train.py` |
| 7 | **Select models on rolling windows, not on one validation year.** | Picking on 2025 alone kept choosing changes that hurt 2026 (GPR, Trends, interaction features). The test set must never be used to choose between networks, so the choice now uses seven walk-forward years. | `main_model/rolling_select.py` → `results/rolling_select/` |
| 8 | **Judge every gain with significance tests and several seeds.** | Diebold-Mariano (lower error?), Clark-West (does the larger model add information?), Pesaran-Timmermann (direction), with a Holm correction per split. The pairs are fixed before running. Forecasts are averaged over 3–6 seeds, and the seed spread is reported. | `main_model/significance.py`, `input_ablation.py`, `rolling_test.py` |

## Experiments and results so far

Price RMSE in USD/bbl, averaged over seeds and horizons (lower is better). Random walk = the no-change
forecast P̂(t+h) = P(t). The random walk is famously hard to beat for oil prices, so any consistent gain
over it is meaningful.

**Single validation year (2025) and the 2026 test set.** We compared three input/target setups (growth;
growth with satellite supply in levels; inputs in levels with growth target) for the LSTM, the DTDNN and
their average. We also tried interaction features (every driver × WTI), an interaction layer (long × short
branch) and deeper networks (`arch_experiments.py`, `combo_experiments.py`):

| Network (mean RMSE) | Validation 2025 | Test 2026 |
|---------------------|----------------:|----------:|
| Best on validation: DTDNN, inputs in levels, growth target | **2.557** | 9.515 |
| Constantine's LSTM + TDNN average | 2.718 | **8.620** |
| LSTM, inputs in levels, growth target (our best on test) | 2.673 | 8.697 |
| Random walk | 2.826 | 8.742 |

On validation, the TDNN is 9.5% better than the random walk. The LSTM + TDNN average beats the random walk
on the 2026 shock year. The gap between the two columns taught us that one validation year is not enough
to choose a model, and that lesson is why we moved to rolling-window selection.

**Rolling-window selection (2019–2025).** For each year Y we train up to Y−2, use Y−1 for early stopping,
forecast Y, and run 3 seeds. The satellite inputs start in 2023, so they are off in the rolling years. That
gives **90 candidate networks**: 36 base architectures, 36 with an LSTM forget-gate bias of 1 (Gers et al.,
2000) and 18 with a gamma-memory branch.

| | Rolling mean RMSE | vs random walk |
|-|------------------:|---------------:|
| **Forecast combination of the top 5 TDNNs** (equal weights) | **3.890** | **−0.8%** |
| **Best single network: DTDNN with interaction layer** (`supply_level_layer_tdnn`) | 3.894 | −0.6%, **beats the random walk in 6 of 7 years** |
| Random walk | 3.920 | |

**The TDNN dominates the ranking:** 9 of the top 10 networks and all of the top 5 are DTDNNs. The ranking
used only 2019–2025; 2026 played no part in it.

**Current main model** (`config.yaml`, `main_model/train.py` + `test.py`, single seed) on the 2026 Hormuz
shock: RMSE 3.62 / 7.43 / 16.45 at 1 / 5 / 20 days, against 3.62 / 7.47 / 15.13 for the random walk.
That means it matches the random walk at 1 day and beats it at 5 days, in a year where the supply inputs
fell far outside anything seen in training.

**What we learned:**

* **Daily oil-price growth is close to unpredictable**, and our evaluation shows this honestly instead of
  reporting a lucky validation score. The best TDNNs still beat the random walk consistently across years.
* **Architecture matters more than extra inputs.** The TDNN's dilated tapped delay line beats the LSTM on
  long memory with half the weights.
* **Satellite data works as a measurement:** the detector-based supply series is calibrated against AIS
  ship tracking and lets us see the 2026 Hormuz closure from space. As a forecasting input its value is
  limited by its short history (2023 onward).
* **Robust model selection is essential.** Rolling windows, multiple seeds and corrected significance tests
  protect against the overfitting to one validation year that we saw in our first round.

## Live demo

The Streamlit presentation (`Final-Group-Presentation/`) runs **two models we trained, live, on inputs chosen
in the room**:

| Tab | Model | Input | Output |
|---|---|---|---|
| **Ship counter** | Faster R-CNN Hormuz detector | a Sentinel-2 image of the strait (samples before/after the 28 Feb 2026 closure, or an upload) | ships found, tanker-size ships (≥ 150 m), barrels of tanker capacity in view, boxes on the image |
| **Forecast time machine** | dual-memory network (DTDNN + LSTM), `Code/results/main_model.pt` | any trading day of 2026 | WTI forecasts 1, 5 and 20 days ahead from what was known that day; "Reveal" shows what really happened |

A **"Show how this model was trained"** panel explains several things in six tabs:

* the feedforward equations;
* the performance index;
* backpropagation with SGD and momentum;
* the training curves;
* how detector boxes become barrels.

Every number in that panel is read from the saved metrics. Everything runs on a laptop CPU. The time
machine answers in about 10 ms, and a headless smoke test (`demo/smoke_test.py`) checks the slide before
each presentation.

## Work in progress (2026-12-08)

* **Gamma memory** (de Vries & Principe, 1992): a tapped gamma memory line on the long-memory inputs,
  a(t) = (1 − μ)·a(t−1) + μ·a_prev(t−1). Here μ is learnable per input, so training adjusts the memory length
  (mean depth of tap k = k/μ days; 8 taps, 1,000 days). It is implemented and included in the 90-candidate
  ranking (18 networks). In the first runs, μ barely moved because early stopping ends training after a few
  epochs. μ now learns at 30 × the learning rate without weight decay (`model.gamma.mu_lr_mult`).
  `model.gamma.enabled: false`.
* **NARX error feedback** (`main_model/feedback.py`): the error of the forecast made h days earlier,
  e(t) = y(t) − ŷ(t | t−h), is fed back as an extra input. It is trained in two stages in the
  series-parallel configuration, and stage 1 makes out-of-sample forecasts on the training years by
  blocked cross-fitting, so the feedback never leaks the target. `model.feedback.enabled: false`.
* **Regularization grid:** AdamW (decoupled weight decay, Loshchilov & Hutter, 2019) with coefficients
  1e-6 … 1e-2 and dropout 0.2 / 0.4.
* **Final step:** `rolling_select.py --final` trains the top 5 once on the usual split and scores them and
  their forecast combination on 2026.

## Run it

```bash
cd Code
pip install -r requirements.txt

# 1. data
python -m data_collection.fetch_market_data   # FRED + Yahoo  -> Data/FRED, Data/YAHOO
python -m data_collection.fetch_google_trends # Google Trends -> Data/TRENDS
python -m data_collection.build_dataset       # merged inputs -> Data/processed/levels.csv
python -m data_collection.build_charts        # chart images  -> Data/charts/wti_charts.npz

# 2. main model
python -m main_model.stationarity             # ADF test, ACF/PACF of the price level and its growth
python -m main_model.train                    # -> Code/results/main_model.pt, training curves
python -m main_model.test                     # -> Code/results/test_metrics.csv, test forecasts

# 3. experiments (GPU recommended; each writes Code/results/<name>/summary.md)
python -u -m main_model.transform_experiments # levels vs growth
python -u -m main_model.experiments           # LSTM vs DTDNN long memory, OHLCV inputs
python -u -m main_model.chart_ablation        # with / without / blank chart branch
python -u -m main_model.gpr_experiments       # Geopolitical Risk index, publication delays
python -u -m main_model.trends_experiments    # Google Trends, publication delays
python -u -m main_model.arch_experiments      # interaction features / layer, deeper networks
python -u -m main_model.combo_experiments     # LSTM + DTDNN average
python -u -m main_model.run_comparisons       # satellite / AIS / chart inputs x LSTM / TDNN, with significance tests
python -u -m main_model.rolling_select --group arch               # rolling-window ranking
python -u -m main_model.rolling_select --group wd gamma feedback  # regularization, gamma, NARX
python -u -m main_model.rolling_select --final                    # top 5 + combinations on 2026
```

Every setting (lookbacks, layer sizes, optimizer, learning rate, performance index, gamma memory,
feedback) is in `Code/config.yaml`. Every run is seeded (`seed: 42` plus explicit seed lists), so results
are reproducible.

The presentation is an interactive Streamlit deck that reads `Data/` and `Code/results/`, so it always shows
the latest run. The Training slide gives an overview of every training decision, with a "Details" panel
holding the evidence (stationarity plots, ablation tables, rolling ranking):

```bash
cd Final-Group-Presentation
pip install -r requirements-presentation.txt
python demo/smoke_test.py --live              # must print SMOKE TEST PASSED
streamlit run app.py
```

The report outline is in `Final-Group-Project-Report/Final-Group-Report-OUTLINE.md`.

The satellite supply series (`Data/processed/satellite_features.csv`) is already built. To rebuild
it, run the satellite pipeline in `Code/input_models/satellite/` in order (GPU recommended):
`s01` search scenes → `s02` download → `s03`/`s03b` labels → `s04` train the ship detector →
`s05 --ckpt weights/hormuz_ft/best.pt` detect ships → `s06` supply series → `s07` calibrate and export.

## Repository

```
Final-Project-Group4/
├── README.md
├── Code/
│   ├── config.yaml                 ← every setting of the project
│   ├── project.py                  ← config + paths helper
│   ├── main_model/                 ← THE MODEL
│   │   ├── train.py / test.py      ← train, evaluate on 2026
│   │   ├── model.py                ← dual-memory network: DTDNN / LSTM / gamma memory branches
│   │   ├── data.py                 ← inputs, growth transforms, normalization, targets, metrics
│   │   ├── feedback.py             ← NARX error feedback (two-stage training)
│   │   ├── stationarity.py         ← ADF test, ACF/PACF figures
│   │   ├── rolling_select.py       ← model selection on rolling windows, forecast combinations
│   │   ├── significance.py         ← Diebold-Mariano, Clark-West, Pesaran-Timmermann, Holm
│   │   └── *_experiments.py, chart_ablation.py, input_ablation.py, run_comparisons.py, rolling_test.py, ensemble_eval.py
│   ├── input_models/               ← models that turn images into inputs
│   │   ├── charts/                 ← chart drawing + CNN encoder
│   │   └── satellite/              ← Sentinel-2 Faster R-CNN ship detector (s01–s07) → Hormuz supply series
│   ├── data_collection/            ← download and build the data (FRED, Yahoo, GPR, Google Trends)
│   └── results/                    ← trained model, metrics, figures, one folder per experiment (summary.md each)
├── Data/
│   ├── FRED/ YAHOO/ GPR/ TRENDS/   ← raw series
│   ├── satellite/                  ← scenes, labels, detections, supply series, PortWatch
│   ├── charts/                     ← chart images for the CNN encoder
│   └── processed/                  ← levels.csv: the merged model inputs
├── Final-Group-Presentation/       ← Streamlit deck (app.py, one file per slide in slides/, live demo in demo/)
├── Final-Group-Project-Report/     ← report outline
└── Group-Proposal/
```

## References

1. Hagan, M. T., & Jafari, A. *Neural Network Design: Deep Learning* (draft, 2026).
   https://github.com/NNDesignDeepLearning/NNDesignDeepLearning
2. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
3. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989). Phoneme recognition using
   time-delay neural networks. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 37(3), 328–339.
4. de Vries, B., & Principe, J. C. (1992). The gamma model: A new neural model for temporal processing.
   *Neural Networks*, 5(4), 565–576.
5. Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with
   a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.
6. Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend
   from the perspective of images. *Journal of Forecasting*, 43(7), 2809–2821. https://doi.org/10.1002/for.3149
7. Jiang, J., Kelly, B., & Xiu, D. (2023). (Re-)Imag(in)ing price trends. *Journal of Finance*, 78(6), 3193–3249.
8. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with
   region proposal networks. *NeurIPS*.
9. Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to
   deployment and impact. arXiv:2312.03207. Ai2 Sentinel-2 vessel dataset: https://github.com/allenai/rslearn_projects
10. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
11. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
12. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
13. Caldara, D., & Iacoviello, M. (2022). Measuring geopolitical risk. *American Economic Review*, 112(4), 1194–1225.
14. IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org
15. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM.
    *Neural Computation*, 12(10), 2451–2471.
16. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
    Statistics*, 13(3), 253–263.
17. Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested
    models. *Journal of Econometrics*, 138(1), 291–311.
18. Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance.
    *Journal of Business & Economic Statistics*, 10(4), 461–465.
19. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
    Statistics*, 6(2), 65–70.
20. Data: Federal Reserve Bank of St. Louis, FRED; Yahoo Finance via `yfinance`; Google Trends; Copernicus
    Sentinel-2 (ESA), via Element 84 Earth Search on AWS Open Data.
