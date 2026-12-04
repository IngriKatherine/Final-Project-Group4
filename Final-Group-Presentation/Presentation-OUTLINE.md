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
| 3 | Our approach | Architecture: two LSTMs + chart CNN → fusion → 3 forecasts | 1:00 | Main model |
| 4 | Data | Sources, supply series, input explorer, correlations | 1:00 | Data |
| 5 | Long and short memory | LSTM equations, the two windows, parameter count | 1:10 | Main model |
| 6 | Ships from space | Detector accuracy, Hormuz supply series vs AIS | 1:25 | Satellite |
| 7 | Charts as images | Candlesticks vs the 32 × 60 image, the encoder | 1:00 | Chart CNN |
| 8 | Training | Training step, settings, learning curves, best epoch | 1:10 | Main model |
| 9 | Results 2026 | Performance index per horizon, forecast vs actual | 1:35 | All |
| 10 | Conclusions | Result per horizon, limitations, next steps | 0:50 | All |

**Total: about 11.5 minutes.** Rehearse with the sidebar timer at least once.
