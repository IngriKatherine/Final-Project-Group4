"""
Everything a presenter might want to edit lives here: names, the repo link,
slide titles, headlines and speaker notes. The slide files only hold layout
and charts, so you can rewrite the story without touching any code.
"""

PROJECT_TITLE = "Forecasting crude oil prices, from price history to ships seen from space"
COURSE = "Deep Learning and Fundamentals of AI, final project"
GROUP = "Group 4"

TEAM = [
    "Ingri Katherine Quevedo Rocha",
    "Aditi Shukla",
    "Aidan Carslisle",
    "Constantine Zhang",
]

# Who presents which part (shown next to each slide's speaker notes).
# TODO: put the right name on each part.
ROLES = {
    "stats": "[ARIMA / ARIMAX owner]",          # random walk, ARIMA, ARIMAX
    "rnn": "[LSTM / GRU owner]",                # recurrent networks
    "image": "[image CNN owner]",               # price-chart images (Ren et al., 2024)
    "satellite": "Ingri Katherine Quevedo Rocha",   # Strait of Hormuz satellite CNN and 2026 forecasts
}

# Satellite track: set to True once the 300 Hormuz chips (Code/satellite/data/hormuz_to_label) are
# corrected by hand and Phase 3 is re-run. Until then slide 13 says the hormuz_ft scores are not accuracy.
HORMUZ_LABELS_CHECKED = False

# TODO: paste the GitHub URL once the repository is public.
REPO_URL = "https://github.com/<owner>/Final-Project-Group4"

GOAL = "Forecast the price of crude oil (WTI) one day, one week and one month ahead."

# The four model families, in the order the talk introduces them.
#   files: glob patterns under Code/ that show the family has results (status chip on slide 3)
FAMILIES = [
    dict(key="stats", name="Statistical baselines", models="Random walk, ARIMA, ARIMAX",
         input="Price history (ARIMAX adds market drivers)",
         output="Price h days ahead", color="#5F6B74",
         files=["results/predictions/baseline_arima_h*.csv", "results/predictions/baseline_arimax_h*.csv"]),
    dict(key="rnn", name="Recurrent networks", models="LSTM, GRU",
         input="30-day windows of daily returns (price only, or with market drivers)",
         output="Log return h days ahead", color="#2a78d6",
         files=["results/predictions/lstm_*_h*_s*.csv", "results/predictions/gru_*_h*_s*.csv"]),
    dict(key="image", name="Image CNN", models="CNN on price-chart images",
         input="The recent price path drawn as a picture",
         output="Direction of the next move (up / down)", color="#eda100",
         files=["results/predictions/imgcnn_*_h*_s*.csv"]),
    dict(key="satellite", name="Satellite CNN", models="Faster R-CNN ship detector + LSTM/GRU",
         input="Sentinel-2 images of the Strait of Hormuz; ship counts calibrated with IMF PortWatch",
         output="Oil-supply series, then the 2026 price forecast", color="#1baf7a",
         files=["satellite/data/series/supply_by_scene.csv", "results/predictions_2026/*.csv"]),
]

# -----------------------------------------------------------------------------
# The deck. Order here is the order of the presentation.
#   key      : file name in slides/ (without .py)
#   nav      : short label in the sidebar
#   section  : group in the sidebar and in the progress rail
#   headline : the claim the slide makes (big title on the slide)
#   lede     : one sentence under the headline
#   speaker  : key of ROLES, or "all"
#   minutes  : time budget, used by the presenter timer
#   notes    : speaker notes (shown when "Speaker notes" is on in the sidebar)
# -----------------------------------------------------------------------------
SLIDES = [
    dict(key="01_title", nav="Title", icon=":material/oil_barrel:", section="Story",
         headline=PROJECT_TITLE,
         lede="", speaker="all", minutes=0.3,
         notes="Introduce the four of us and the goal: forecast crude oil prices, and find out which kinds of "
               "information help. Point at the WTI line: twenty years of a price that refuses to be forecast."),
    dict(key="02_motivation", nav="Why oil prices?", icon=":material/show_chart:", section="Story",
         headline="Oil prices behave almost like a random walk",
         lede="Daily returns carry almost no memory, so 'tomorrow equals today' is the forecast to beat.",
         speaker="stats", minutes=0.6,
         notes="Use the range buttons for 2008, 2014-16, April 2020 and 2022. Then the autocorrelation bars: "
               "every lag sits inside the noise band. That is why the random walk is a strong benchmark and "
               "why beating it is a real result."),
    dict(key="03_approach", nav="Our approach", icon=":material/route:", section="Story",
         headline="Four ways to forecast one price",
         lede="Statistical models, recurrent networks, a CNN that reads price charts, and a CNN that counts "
              "tankers in the Strait of Hormuz.",
         speaker="all", minutes=0.7,
         notes="One goal: forecast the oil price. One sentence per family, left to right: what it reads and what "
               "it forecasts. Then the diagram: every family feeds one combined forecast, tested on 2026."),
    dict(key="04_data", nav="Data", icon=":material/database:", section="Data",
         headline="Thirteen market series, twenty years, one chronological split",
         lede="FRED and Yahoo Finance, aligned to business days; the satellite data come later in the talk.",
         speaker="stats", minutes=0.7,
         notes="Sources table first. Then Explore: switch to 'Indexed to 100' to compare series on one axis. "
               "Correlations tab: daily returns of most drivers are only weakly related to WTI, which is why "
               "ARIMAX and the multi-input networks have a hard job."),
    dict(key="05_preprocessing", nav="Preprocessing", icon=":material/tune:", section="Annex",
         headline="Every window only sees the past",
         lede="Returns instead of levels, a repaired negative price, and splits assigned by target date.",
         speaker="stats", minutes=0,
         notes="Pipeline diagram, then the April 2020 zoom: WTI settled below zero for one day. Finish with "
               "the window demo: move the origin and show which 30 days the network reads and which day it forecasts."),
    dict(key="06_baselines", nav="ARIMA and ARIMAX", icon=":material/flag:", section="Models",
         headline="ARIMA and ARIMAX: can statistics beat 'no change'?",
         lede="The random walk, a rolling ARIMA, and ARIMAX with market drivers, on the same test days as every network.",
         speaker="stats", minutes=0.7,
         notes="Equations first. ARIMAX adds the market drivers as regressors. RMSE grows with the horizon for "
               "all of them; the question is whether any statistical model gets under the random walk."),
    dict(key="07_networks", nav="LSTM and GRU", icon=":material/hub:", section="Models",
         headline="Gated recurrent networks decide what to remember",
         lede="A stacked LSTM or GRU reads a 30-day window and forecasts one h-step log return.",
         speaker="rnn", minutes=0.7,
         notes="Equations for both cells, then our architecture. The parameter calculator shows how quickly "
               "weights grow with inputs. The cell playground shows the forget gate at work."),
    dict(key="08_training", nav="Training", icon=":material/model_training:", section="Models",
         headline="Validation loss bottoms out within a few epochs",
         lede="Adam, early stopping and three seeds per configuration, trained on the AWS GPU.",
         speaker="rnn", minutes=0.6,
         notes="Training settings, then learning curves. The best-epoch marker shows the network finds what "
               "little signal there is quickly and then starts to overfit, so early stopping does the heavy lifting."),
    dict(key="09_images", nav="Price charts as images", icon=":material/image:", section="Models",
         headline="Reading price charts like a trader: a CNN on images",
         lede="Following Ren et al. (2024), each window of prices becomes a small chart image and a CNN "
              "forecasts whether the price goes up or down.",
         speaker="image", minutes=0.8,
         notes="Show the image builder: the same 20 days as a line and as a picture. The CNN never sees "
               "numbers, only pixels. Then the examples of up and down charts, the architecture, and the "
               "directional accuracy against a coin flip and against the LSTM/GRU."),
    dict(key="10_results", nav="Main results", icon=":material/leaderboard:", section="Annex",
         headline="Which model forecasts best, 2022 to 2025?",
         lede="Seed-averaged test forecasts, compared on prices in USD per barrel against the random walk.",
         speaker="rnn", minutes=0,
         notes="Skill vs. random walk is the headline number: below zero means the model loses to 'no change'. "
               "Then the significance tab: Diebold-Mariano tests against the baselines and between input sets."),
    dict(key="11_ablations", nav="Ablations", icon=":material/science:", section="Annex",
         headline="How much do depth, width, lookback and dropout matter?",
         lede="One setting changes at a time; settings are judged on validation error only.",
         speaker="rnn", minutes=0,
         notes="Pick each setting in turn. Validation RMSE picks the setting; test RMSE is shown for information only."),
    dict(key="12_forecasts", nav="Forecast explorer", icon=":material/timeline:", section="Annex",
         headline="Where the forecasts go wrong",
         lede="Actual vs. forecast prices over the test period, with rolling error to show when models struggle.",
         speaker="all", minutes=0,
         notes="Zoom into the 2022 spike. The rolling RMSE chart shows every model failing at the same time: the "
               "errors come from shocks that no price-based input anticipated. That motivates the satellite data."),
    dict(key="13_satellite", nav="Ships from space", icon=":material/satellite_alt:", section="2026 and Hormuz",
         headline="Counting tankers in the Strait of Hormuz from space",
         lede="A CNN finds ships in Sentinel-2 images of the strait; summed into tanker capacity, the counts "
              "become an oil-supply series that IMF PortWatch transits calibrate into barrels per day.",
         speaker="satellite", minutes=1.4,
         notes="Why Hormuz: about a fifth of the world's oil, effectively closed after 28 February 2026, and many "
               "tankers crossed with their AIS transponders off. Walk the tabs in order of the three phases. "
               "1 Images: 291 usable dates since January 2023. 2 Labels: 177k Ai2 chips with 38k ships. "
               "3 Detector: validation AP 0.82; the F1 of 0.68 is held down by ships Ai2 never labelled (show the "
               "false-positive grid), and a stricter cutoff makes the counts almost unbiased. 4 One image with its "
               "detections. 5 Supply series: large ships in the lanes fall by about two thirds after 28 February."),
    dict(key="13b_ship_vision", nav="How the CNN sees ships", icon=":material/center_focus_strong:",
         section="2026 and Hormuz",
         headline="How the CNN finds a tanker in five kilometres of sea",
         lede="One image through the network step by step, the ships it finds up close, and every large ship "
              "it saw in the strait from 2023 to 2026.",
         speaker="satellite", minutes=1,
         notes="Pick a chip with tankers. Walk the four panels: the image, what the backbone lights up (hulls and "
               "wakes glow), the candidate boxes, the final decision. Move the score cutoff to show faint boats "
               "appearing. Then the close-ups, the two heat maps (the lanes go dark after 28 February), the length "
               "histogram with tanker classes, and the two clear days side by side."),
    dict(key="14_forecast2026", nav="2026 forecast", icon=":material/query_stats:", section="Annex",
         headline="Forecasting 2026 with oil supply measured from space",
         lede="The networks read the price history plus the satellite supply series; 2026 is held out as the test year.",
         speaker="satellite", minutes=0,
         notes="First the chart: price and satellite vs. AIS supply in 2026; after 28 February AIS drops to almost "
               "zero while the satellite still sees tankers. Then the scores: every input set is run with and without "
               "the Hormuz supply series on the same 2026 days. Adding supply lowers the error in 15 of 21 pairs, "
               "but none of the gains is significant, and the best networks at 1 and 5 days (GRU with selected "
               "drivers + supply) beat the random walk by under 1%."),
    dict(key="14b_super_model", nav="Our forecast", icon=":material/query_stats:", section="Results",
         headline="Our forecast of the oil price through 2026",
         lede="One WTI forecast that combines all seventeen models, from the random walk to LSTMs reading satellite "
              "oil supply, weighted by each model's recent accuracy. Never seen 2026 before the test.",
         speaker="all", minutes=1.8,
         notes="This is the result: our forecast. Say how it is built in one breath: every model forecasts the "
               "same day, each gets a weight from its errors over the last ~6 months that are already known (no "
               "look-ahead), and the weighted average is the forecast. Then the chart: 2026, the forecast against "
               "the actual price, with the Hormuz shock on 28 February. Read the accuracy numbers: at 1 day the "
               "error is about $3.6 per barrel, 0.3% below 'no change' (not significant); at 5 days it ties "
               "'no change'; at 20 days it is 5% worse. Open the expanders only if asked."),
    dict(key="15_conclusions", nav="Conclusions", icon=":material/task_alt:", section="Wrap-up",
         headline="What we can say, and what we cannot",
         lede="How good the forecast is, what limits it, and what comes next.",
         speaker="all", minutes=0.7,
         notes="The forecast in one sentence per horizon, two limitations, two next steps, then open for "
               "questions. The Annex holds the model comparisons and detail slides."),
    dict(key="16_lab", nav="Model lab", icon=":material/experiment:", section="Annex",
         headline="Ask the trained network a what-if question",
         lede="Load a saved checkpoint, pick a day, shock one input, and watch the forecast move.",
         speaker="rnn", minutes=0,
         notes="Backup for questions: live inference with a saved LSTM or GRU checkpoint."),
]

# The talk is 12 minutes: these slides, in this order. Everything else is kept in the Annex
# (after Conclusions, for questions), so nothing is lost.
TALK = ["01_title", "02_motivation", "03_approach", "04_data", "06_baselines", "07_networks", "08_training",
        "09_images", "13_satellite", "13b_ship_vision", "14b_super_model", "15_conclusions"]
ANNEX = ["05_preprocessing", "10_results", "11_ablations", "12_forecasts", "14_forecast2026", "16_lab"]
_BY_KEY = {s["key"]: s for s in SLIDES}
assert set(_BY_KEY) == set(TALK) | set(ANNEX), "every slide must be in TALK or ANNEX"
SLIDES = [_BY_KEY[k] for k in TALK + ANNEX]
TALK_MINUTES = 12

SECTIONS = ["Story", "Data", "Models", "2026 and Hormuz", "Results", "Wrap-up", "Annex"]

# The image-CNN design shown on slide 9. Edit to match the implementation.
IMAGE_CNN = dict(
    window=20,                  # days drawn in one image
    size=(64, 64),              # image height x width in pixels
    layers=[
        "Conv 5x3, 64 filters, batch norm, LeakyReLU, max-pool 2x1",
        "Conv 5x3, 128 filters, batch norm, LeakyReLU, max-pool 2x1",
        "Conv 5x3, 256 filters, batch norm, LeakyReLU, max-pool 2x1",
        "Dropout 0.5, fully connected, softmax over {down, up}",
    ],
    loss="Cross-entropy on the sign of the h-day return",
)

REFERENCES = [
    "Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend from the "
    "perspective of images. Journal of Forecasting, 43(7), 2809-2821. https://doi.org/10.1002/for.3149",
    "Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). Time Series Analysis: Forecasting and Control (5th ed.). Wiley.",
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8).",
    "Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP.",
    "Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. NeurIPS.",
    "Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to deployment "
    "and impact (Ai2 Sentinel-2 vessel dataset). arXiv:2312.03207.",
    "IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org",
    "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics, 13(3).",
    "Data: FRED (Federal Reserve Bank of St. Louis); Yahoo Finance via yfinance; Copernicus Sentinel-2 L2A via the AWS "
    "Registry of Open Data (Earth Search).",
    "App structure follows the course's Streamlit examples (Data-Visualization/streamlit, A. Jafari).",
]

LIMITATIONS = [
    "One test year (2026), opened by the Hormuz shock: about 240 forecasts per horizon, so gains under 1% "
    "cannot be told apart from luck.",
    "Sentinel-2 is optical and daytime only: cloudy and dusty dates are dropped, so the supply series has gaps.",
    "At 10 m a tanker cannot be told from a container ship by shape; ship length is the proxy for oil capacity.",
    "The satellite series starts in 2023, so the networks see only two years of real supply data in training "
    "(held flat before).",
]

FUTURE_WORK = [
    "Sentinel-1 radar (through NASA's ASF archive) to see through cloud and at night.",
    "More chokepoints and export terminals (Bab el-Mandeb, Ras Tanura, Kharg Island) as extra supply series.",
    "Attention or Transformer encoders that read chart images and supply series together.",
    "Rolling re-training through 2026, so the models adapt as the strait reopens.",
]
