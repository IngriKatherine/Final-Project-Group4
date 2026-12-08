# Final Group Presentation — OUTLINE (12 minutes)

The presentation is the Streamlit app in this folder. Every chart and number is read from `Data/` and
`Code/results/`, so it updates after each run of the main model.

```bash
cd Final-Group-Presentation
pip install -r requirements-presentation.txt
streamlit run app.py
```

Edit names, headlines and speaker notes in `content.py`; each slide's layout is in `slides/`.

| # | Slide | Content | Time | Speaker |
|---|-------|---------|------|---------|
| 1 | Title | Team, goal, WTI 2006–2026 | 0:25 | All |
| 2 | Why oil prices? | Shocks vs. trends; returns have little memory | 0:50 | Data |
| 3 | Our approach | Architecture: DTDNN long memory + LSTM short memory → fusion → 3 forecasts (chart off, gamma in testing) | 1:00 | Main model |
| 4 | Data | Sources, supply series, input explorer, correlations | 1:00 | Data |
| 5 | Long and short memory | DTDNN and LSTM equations (book notation), the two windows, parameter count | 1:10 | Main model |
| 6 | Ships from space | Detector accuracy, Hormuz supply series vs AIS | 1:25 | Satellite |
| 7 | Charts as images | Candlesticks vs the 32 × 60 image; ablation: switched off | 0:35 | Chart CNN |
| 8 | Training decisions | Six decision cards (stationarity → growth, normalization, DTDNN, ablations, training algorithm, rolling selection) + work in progress; each with "Details" | 1:50 | Main model |
| 9 | Results 2026 | Performance index per horizon vs random walk, forecast vs actual, other networks in Details | 1:35 | All |
| 10 | Live demo | Ship counter: our detector on before/after images of the strait (training math behind a toggle); forecast time machine: pick a 2026 day, reveal what happened | 2:00 | Satellite |
| 11 | Conclusions | Result per horizon, limitations, next steps | 0:50 | All |

Terminology follows Hagan & Jafari, *Neural Network Design: Deep Learning*.

**Total: about 12.6 minutes** (12-15 allowed). The demo code and inputs are in `demo/` (see `demo/README.md`). Rehearse with the sidebar timer at least once.
