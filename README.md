# Forecasting Crude Oil Prices: from Price History to Ships Seen from Space

Deep Learning and Fundamentals of AI · Final Project · Group 4
**Members:** Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carslisle · Constantine Zhang

## Goal

**Forecast the price of crude oil (WTI) one day, one week and one month ahead.**

## How the forecast is made

We build several models, each reading the market differently, and combine their forecasts into
**one forecast**:

| Model | What it reads |
|---|---|
| Random walk, ARIMA, ARIMAX | The price history (ARIMAX adds market drivers: Brent, dollar, rates, gold, S&P 500, VIX, gas, energy stocks) |
| LSTM and GRU networks | 30-day windows of the price and the market drivers |
| Chart-image CNN (Ren et al., 2024) | The recent price path drawn as a picture |
| Satellite ship-detector CNN (Faster R-CNN) | Sentinel-2 images of the Strait of Hormuz, turned into a daily oil-supply series that the LSTM/GRU and ARIMAX read |

**The ensemble.** Seventeen model and input combinations forecast the same day. Each one is weighted
by its accuracy over its last ~6 months of forecasts whose outcome is already known, so the weights
use no future information and move toward the models that cope best when the market changes. The
weighted average is the forecast. This ensembling method was chosen before the test year was
looked at, out of several we compared (equal weights, median, stacking, ...).

**The test.** The models train on data up to 2024, are tuned on 2025, and the forecast is scored
on **2026**, the year of the Strait of Hormuz shock, which no model saw before the test.

| Horizon | Typical error (RMSE, USD per barrel) | vs. "no change" (random walk) |
|---|---|---|
| 1 day | $3.61 | 0.3% better (not significant) |
| 1 week | $7.41 | 0.2% worse (not significant) |
| 1 month | $15.25 | 5.2% worse (not significant) |

Oil prices stay close to a random walk even through the 2026 shock, which is why "no change" is the
benchmark every forecast must beat.

## Run it

```bash
cd Code
pip install -r requirements.txt                    # on the AWS GPU machine: CUDA build of torch first

cd "FINAL MODEL"
python f00_data.py             # prices to 2026 + the Hormuz supply series
python f01_base_forecasts.py   # every model's forecast (GPU, resumable)
python f02_ensemble.py         # the ensemble and its 2026 scores -> results/final_forecast_h<h>.csv

cd ../../Final-Group-Presentation                  # the presentation (Streamlit)
pip install -r requirements-presentation.txt
streamlit run app.py
```

The satellite oil-supply series is built first with `Code/satellite/s01` to `s07` (Sentinel-2
download, ship detector training and detection, calibration with IMF PortWatch).
Settings: `Code/config.yaml`, `Code/FINAL MODEL/config_final.yaml`, `Code/satellite/config_satellite.yaml`.

## Repository

```
Final-Project-Group4/
├── README.md                       ← this file
├── Code/
│   ├── 01_fetch_data.py … 09_image_cnn.py   ← data, ARIMA/ARIMAX, LSTM/GRU, chart-image CNN
│   ├── oilfc/                      ← shared code (data, models, training, metrics)
│   ├── satellite/                  ← Strait of Hormuz ship detector and oil-supply series
│   └── FINAL MODEL/                ← the ensemble: one forecast from every model
├── Final-Group-Presentation/       ← Streamlit presentation (app.py)
├── Final-Group-Project-Report/
└── Group-Proposal/
```

## References

1. Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price
   trend from the perspective of images. *Journal of Forecasting*, 43(7), 2809–2821.
   https://doi.org/10.1002/for.3149
2. Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis:
   Forecasting and Control* (5th ed.). Wiley.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8).
4. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical
   machine translation. *EMNLP*.
5. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection
   with region proposal networks. *NeurIPS*.
6. Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research
   Quarterly*, 20(4), 451–468.
7. Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from
   research to deployment and impact. arXiv:2312.03207. Ai2 Sentinel-2 vessel dataset:
   https://github.com/allenai/rslearn_projects
8. IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org
9. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
   Economic Statistics*, 13(3).
10. Data: Federal Reserve Bank of St. Louis, FRED; Yahoo Finance via `yfinance`; Copernicus
    Sentinel-2 (ESA), via Element 84 Earth Search on AWS Open Data.

*Code borrowed from websites or GitHub repos must be linked here and in the reports.*
