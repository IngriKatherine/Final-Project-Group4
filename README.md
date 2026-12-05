# Forecasting Crude Oil Prices with a Dual-Memory LSTM, Chart Images and Satellite Data

Deep Learning and Fundamentals of AI · Final Project · Group 4
**Members:** Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carslisle · Constantine Zhang

## Goal

Forecast the WTI crude oil price **1 day, 1 week (5 days) and 1 month (20 days) ahead** with a
single neural network, and improve it with the techniques from class: forward pass,
backpropagation and gradient descent, judged by one performance index (RMSE in USD/bbl by default).

## The main model

```
 Long memory   250 days of WTI + FRED/Yahoo drivers ─────► LSTM (2 layers) ─► h_long  ─┐
 Short memory   20 days of WTI + Hormuz satellite supply ─► LSTM ───────────► h_short ─┼─► MLP ─► 3 forecasts
 Chart         latest 20-day WTI chart image ────────────► CNN encoder ────► e_chart ─┘          (h = 1, 5, 20)
```

* **Long memory:** WTI with the market drivers: Brent, dollar indices, Treasury yields, the fed funds rate,
  breakeven inflation, gold, S&P 500, VIX, natural gas and energy stocks (FRED + Yahoo Finance).
* **Short memory:** WTI's recent returns with the oil supply through the Strait of Hormuz, measured by a ship
  detector on Sentinel-2 satellite images (2023-2026) and IMF PortWatch AIS data.
* **Chart embedding:** each 20-day window of WTI futures OHLCV is drawn as a 32 x 60 image
  (Ren et al., 2024); a CNN turns it into 32 extra neurons for the fusion layer.

All three branches are trained together, end to end. Data split by forecast date: train 2006-2024,
validation 2025 (best epoch / early stopping), test 2026 (the Strait of Hormuz shock).

## Run it

```bash
cd Code
pip install -r requirements.txt

# 1. data
python -m data_collection.fetch_market_data   # FRED + Yahoo  -> Data/FRED, Data/YAHOO
python -m data_collection.build_dataset       # merged inputs -> Data/processed/levels.csv
python -m data_collection.build_charts        # chart images  -> Data/charts/wti_charts.npz

# 2. main model
python -m main_model.train                    # -> Code/results/main_model.pt, training curves
python -m main_model.test                     # -> Code/results/test_metrics.csv, test forecasts

# 3. futures-basis benchmarks (economic LSTM, basis ridge) vs the main model and the random walk
python -m futures_basis.run                   # -> Code/results/futures_basis/
python -m pytest tests -q                     # leakage and reproducibility tests
```

Every setting (lookbacks, layer sizes, optimizer, learning rate, performance index) is in
`Code/config.yaml`.

The presentation is an interactive Streamlit deck that reads `Data/` and `Code/results/`, so it shows
the latest run:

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
│   │   ├── train.py                ← train
│   │   ├── test.py                 ← evaluate on 2026
│   │   ├── model.py                ← dual-memory LSTM + chart embedding
│   │   └── data.py                 ← inputs, targets, scaling, metrics
│   ├── futures_basis/              ← benchmarks with the futures basis: economic LSTM + ridge (README.md)
│   ├── tests/                      ← leakage and reproducibility tests
│   ├── input_models/               ← models that turn images into inputs
│   │   ├── charts/                 ← chart drawing + CNN encoder
│   │   └── satellite/              ← Sentinel-2 ship detector → Hormuz supply series
│   ├── data_collection/            ← download and build the data
│   └── results/                    ← trained model, metrics, figures
├── Data/
│   ├── FRED/                       ← FRED series
│   ├── YAHOO/                      ← Yahoo Finance prices + WTI futures OHLCV
│   ├── satellite/                  ← scenes, detections, supply series, PortWatch
│   ├── charts/                     ← chart images for the CNN encoder
│   └── processed/                  ← levels.csv: the merged model inputs
├── Final-Group-Presentation/       ← Streamlit deck (app.py, one file per slide in slides/)
├── Final-Group-Project-Report/     ← report outline
└── Group-Proposal/
```

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
2. Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend
   from the perspective of images. *Journal of Forecasting*, 43(7), 2809–2821. https://doi.org/10.1002/for.3149
3. Jiang, J., Kelly, B., & Xiu, D. (2023). (Re-)Imag(in)ing price trends. *Journal of Finance*, 78(6), 3193–3249.
4. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with
   region proposal networks. *NeurIPS*.
5. Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to
   deployment and impact. arXiv:2312.03207. Ai2 Sentinel-2 vessel dataset: https://github.com/allenai/rslearn_projects
6. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
7. IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org
8. Data: Federal Reserve Bank of St. Louis, FRED; Yahoo Finance via `yfinance`; Copernicus Sentinel-2 (ESA),
   via Element 84 Earth Search on AWS Open Data.
