# Forecasting Crude Oil Prices with a Dual-Memory Network and Satellite Data

Deep Learning and Fundamentals of AI · Final Project · Group 4
**Members:** Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carslisle · Constantine Zhang

## Goal

Forecast the WTI crude oil price **1 day, 1 week (5 days) and 1 month (20 days) ahead** with a
single neural network, and improve it with the techniques from class: forward pass,
backpropagation and gradient descent, judged by one performance index (price RMSE in USD/bbl).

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

* **Long memory: distributed time-delay neural network (DTDNN).** A tapped delay line between every layer,
  implemented as dilated 1-D convolutions (kernel 3, dilations 1, 2, 4, …, 64), so the last layer reaches
  255 days, the whole 250-day window. Inputs: WTI with the market drivers Brent, dollar indices, Treasury
  yields, the fed funds rate, breakeven inflation, gold, S&P 500, VIX, natural gas and energy stocks.
* **Short memory: LSTM.** WTI's recent growth with the oil supply through the Strait of Hormuz, measured by a
  ship detector on Sentinel-2 satellite images (2023-2026) and IMF PortWatch AIS data.
* **Fusion layer:** a one-hidden-layer MLP turns both branch outputs into one growth forecast per horizon,
  converted back to a price with the last observed price P(t).
* **Chart embedding (switched off):** each 20-day window of WTI futures OHLCV drawn as a 32 x 60 image
  (Ren et al., 2024) and encoded by a CNN. The ablation showed no gain (see below).

All branches are trained together, end to end. Data split by forecast date: training set 2006-2024,
validation set 2025 (early stopping), test set 2026 (the Strait of Hormuz shock). Model selection now
uses rolling windows over 2019-2025 (see below).

## Training decisions

| # | Decision | Why (evidence) | Script / results |
|---|----------|----------------|------------------|
| 1 | **Model the daily log growth, not the price level.** Inputs and target are g(t) = log(P(t)/P(t−1)); the forecast is P̂(t+h) = P(t)·exp(ĝ). | The price level is close to a unit root: ADF −3.03 (p = 0.032, rejects at 5% but not at 1%), autocorrelation still 0.86 after 40 days. The log growth is clearly stationary (ADF −11.5, p ≈ 0). The levels model was 78% worse on validation (RMSE 4.80 vs 2.69) and 22% worse on test (10.69 vs 8.78). | `main_model/stationarity.py` → `results/stationarity/`; `main_model/transform_experiments.py` → `results/transform_experiments/` |
| 2 | **Normalize every input with training-set statistics, p̃ = (p − p_mean)/p_std, and cap at ±5 sd.** | Crash days (20 April 2020: −17 sd) saturate the transfer functions and produce exploding gradients. The target is not capped. | `main_model/data.py` (`data.input_clip`) |
| 3 | **Long memory is a DTDNN instead of a 2-layer LSTM.** | Validation RMSE at 20 days 3.67 vs 4.14 with the LSTM, with half the weights (33,667 vs 65,155). On 2026 the two are close (mean 8.73 vs 8.67). | `main_model/experiments.py` → `results/experiments/` |
| 4 | **Chart branch off.** | 180,832 extra weights, higher RMSE on validation (2.87 vs 2.82) and test (8.72 vs 8.67). | `main_model/chart_ablation.py` → `results/chart_ablation/` |
| 5 | **Geopolitical Risk index and Google Trends: under review.** | Both lower the 2025 validation RMSE for some publication delays (−5%), but none of those gains carry over to 2026. Both are still `enabled: true` in `config.yaml`. | `gpr_experiments.py`, `trends_experiments.py` → `results/gpr_experiments/`, `results/trends_experiments/` |
| 6 | **Training algorithm:** minibatches of 64, Adam (learning rate 1e-3), gradient clipping at norm 1, L2 regularization 1e-5, early stopping after 20 epochs without a better validation RMSE. | Performance index = MSE of the normalized growth over the three horizons (missing targets masked). | `main_model/train.py` |
| 7 | **Select models on rolling windows, not on one validation year.** | Picking on 2025 alone kept choosing changes that hurt 2026 (GPR, Trends, interaction features). The test set must never be used to choose between networks, so the choice now uses seven walk-forward years. | `main_model/rolling_select.py` → `results/rolling_select/` |

## Experiments and results so far

Price RMSE in USD/bbl, averaged over seeds and horizons (lower is better). Random walk = the no-change
forecast P̂(t+h) = P(t).

**Single validation year (2025) and the 2026 test set.** Three input/target setups (growth; growth with
satellite supply in levels; inputs in levels with growth target) x LSTM / DTDNN / their average, plus
interaction features (every driver x WTI), an interaction layer (long x short branch) and deeper networks
(`arch_experiments.py`, `combo_experiments.py`):

| Network (mean RMSE) | Validation 2025 | Test 2026 |
|---------------------|----------------:|----------:|
| Best on validation: DTDNN, inputs in levels, growth target | **2.557** | 9.515 |
| Constantine's LSTM + TDNN average | 2.718 | **8.620** |
| LSTM, inputs in levels, growth target (our best on test) | 2.673 | 8.697 |
| Random walk | 2.826 | 8.742 |

The best network on 2025 is one of the worst on 2026. Our lesson: one validation year misleads.

**Rolling-window selection (2019-2025).** For each year Y: train to Y−2, early stopping on Y−1, forecast Y,
3 seeds. The satellite inputs start in 2023, so they are off in the rolling years (the "growth" and
"supply in levels" setups are then nearly the same network). 54 candidates (36 base networks + 18 with a
gamma-memory branch):

| | Rolling mean RMSE | vs random walk |
|-|------------------:|---------------:|
| Forecast combination of the top 5 (equal weights) | 3.883 | −0.9% |
| Best single network: DTDNN with interaction layer (`supply_level_layer_tdnn`) | 3.894 | −0.6% |
| Random walk | 3.920 | |

The best networks are all DTDNNs; the best beats the random walk in 6 of 7 years, but only by 0.6% on
average. 2026 has not been used for this ranking.

**Current main model** (`config.yaml`, `main_model/train.py` + `test.py`, single seed) on 2026: RMSE 3.61 / 7.66 /
15.75 at 1 / 5 / 20 days, against 3.62 / 7.47 / 15.13 for the random walk.

## Work in progress (2026-12-06)

* **Gamma memory** (de Vries & Principe, 1992): a tapped gamma memory line on the long-memory inputs,
  a(t) = (1 − μ)·a(t−1) + μ·a_prev(t−1), μ learnable per input, so training adjusts the memory length
  (mean depth of tap k = k/μ days; 8 taps, 1,000 days). First rolling run: worse in 13 of 18 networks, and μ
  barely moved from its initial value because early stopping ends training after a few epochs. μ now learns at
  30 x the learning rate without weight decay (`model.gamma.mu_lr_mult`); rerun pending. `model.gamma.enabled: false`.
* **NARX error feedback** (`main_model/feedback.py`): the error of the forecast made h days earlier,
  e(t) = y(t) − ŷ(t | t−h), as an extra input. Trained in two stages in the series-parallel configuration
  (stage 1 makes out-of-sample forecasts on the training years by blocked cross-fitting). `model.feedback.enabled: false`.
* **Regularization grid:** AdamW (decoupled weight decay) with coefficients 1e-6 … 1e-2 and dropout 0.2 / 0.4.
* **Bug fix:** the interaction features (`feat`, `feat_layer`, `deep_all`) were not switched off with the
  satellite inputs in the rolling years; those 27 candidates are to be rerun.
* Then: `rolling_select.py --final` trains the top 5 once on the usual split and scores them and their
  forecast combination on 2026.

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
python -u -m main_model.rolling_select --group arch               # rolling-window ranking
python -u -m main_model.rolling_select --group wd gamma feedback  # regularization, gamma, NARX
python -u -m main_model.rolling_select --final                    # top 5 + combinations on 2026
```

Every setting (lookbacks, layer sizes, optimizer, learning rate, performance index, gamma memory,
feedback) is in `Code/config.yaml`.

The presentation is an interactive Streamlit deck that reads `Data/` and `Code/results/`, so it shows
the latest run. The Training slide gives an overview of every training decision with a "Details"
panel holding the evidence (stationarity plots, ablation tables, rolling ranking):

```bash
cd Final-Group-Presentation
pip install -r requirements-presentation.txt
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
│   │   └── *_experiments.py, chart_ablation.py, rolling_test.py, ensemble_eval.py, significance.py
│   ├── input_models/               ← models that turn images into inputs
│   │   ├── charts/                 ← chart drawing + CNN encoder
│   │   └── satellite/              ← Sentinel-2 ship detector → Hormuz supply series
│   ├── data_collection/            ← download and build the data (FRED, Yahoo, GPR, Google Trends)
│   └── results/                    ← trained model, metrics, figures, one folder per experiment
├── Data/
│   ├── FRED/ YAHOO/ GPR/ TRENDS/   ← raw series
│   ├── satellite/                  ← scenes, detections, supply series, PortWatch
│   ├── charts/                     ← chart images for the CNN encoder
│   └── processed/                  ← levels.csv: the merged model inputs
├── Final-Group-Presentation/       ← Streamlit deck (app.py, one file per slide in slides/)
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
15. Data: Federal Reserve Bank of St. Louis, FRED; Yahoo Finance via `yfinance`; Google Trends; Copernicus
    Sentinel-2 (ESA), via Element 84 Earth Search on AWS Open Data.
