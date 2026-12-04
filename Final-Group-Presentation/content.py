"""
Everything a presenter might want to edit lives here: names, the repo link, slide titles,
headlines and speaker notes. The slide files only hold layout and charts, so the story can be
rewritten without touching any code.
"""

PROJECT_TITLE = "Forecasting crude oil with a dual-memory LSTM that reads charts and satellite images"
COURSE = "Deep Learning and Fundamentals of AI, final project"
GROUP = "Group 4"

TEAM = [
    "Ingri Katherine Quevedo Rocha",
    "Aditi Shukla",
    "Aidan Carslisle",
    "Constantine Zhang",
]

# Who presents which part (shown next to each slide's speaker notes). TODO: put the right name on each part.
ROLES = {
    "data": "[data owner]",
    "model": "[main model owner]",
    "charts": "[chart CNN owner]",
    "satellite": "Ingri Katherine Quevedo Rocha",
}

# TODO: paste the GitHub URL once the repository is public.
REPO_URL = "https://github.com/<owner>/Final-Project-Group4"

GOAL = "Forecast the price of crude oil (WTI) one day, one week and one month ahead, with one neural network."

# The three branches of the main model, in the order the talk introduces them.
BRANCHES = [
    dict(key="long", name="Long memory", color="#2a78d6", net="LSTM, 2 layers",
         window="250 trading days", inputs="WTI + 12 market drivers from FRED and Yahoo Finance",
         role="Slow macro-financial relationships: dollar, rates, inflation, equities, gas, Brent."),
    dict(key="short", name="Short memory", color="#1baf7a", net="LSTM, 1 layer",
         window="20 trading days", inputs="WTI + Strait of Hormuz oil supply measured from satellite images",
         role="The recent price path and the physical supply shock of 2026."),
    dict(key="chart", name="Chart embedding", color="#eda100", net="CNN encoder",
         window="latest 20-day chart", inputs="WTI futures OHLCV drawn as a 32 x 60 image",
         role="Visual price patterns, as a trader reads a chart, added as 32 extra neurons."),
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
         headline=PROJECT_TITLE, lede="", speaker="all", minutes=0.4,
         notes="Introduce the four of us and the goal: one network that forecasts WTI 1, 5 and 20 days ahead. "
               "Point at the price line: twenty years of shocks, ending with the 2026 Hormuz closure."),
    dict(key="02_motivation", nav="Why oil prices?", icon=":material/show_chart:", section="Story",
         headline="Oil prices are driven by slow trends and sudden shocks",
         lede="Daily returns carry little memory, while supply shocks like the 2026 Hormuz closure move the price "
              "within days. A good model needs both a long and a short memory.",
         speaker="data", minutes=0.8,
         notes="Use the range buttons for 2008, 2020 and 2026. Then the autocorrelation bars: yesterday's return "
               "says almost nothing about today's. The signal, if any, has to come from other information: "
               "market drivers over long horizons, and physical supply in the short run."),
    dict(key="03_approach", nav="Our approach", icon=":material/route:", section="Story",
         headline="One network, two memories, and a picture",
         lede="A long-memory LSTM for market drivers, a short-memory LSTM for recent prices and satellite supply, "
              "and a CNN that turns the latest price chart into extra neurons.",
         speaker="model", minutes=1.0,
         notes="Walk the diagram left to right. Each branch reads a different kind of information at a different "
               "time scale; the fusion layer combines them into three forecasts. Everything is trained together "
               "by backpropagation, so the network decides how much each branch matters."),
    dict(key="04_data", nav="Data", icon=":material/database:", section="Data",
         headline="Thirteen market series, a supply series from space, and 6,500 chart images",
         lede="FRED and Yahoo Finance from 2006, Sentinel-2 satellite supply from 2023, all on one business-day "
              "calendar and one chronological split.",
         speaker="data", minutes=1.0,
         notes="Sources table, then Explore: switch to 'Indexed to 100' to compare series. Point out that the "
               "satellite series only starts in 2023: before that the network sees a flag set to 0 and the series "
               "held flat, so it learns when supply information exists."),
    dict(key="05_long_memory", nav="Long and short memory", icon=":material/hub:", section="Model",
         headline="Two LSTMs that remember on different time scales",
         lede="The gates decide what to keep; a 250-day window carries the macro regime, a 20-day window the "
              "recent shock.",
         speaker="model", minutes=1.2,
         notes="LSTM equations first: the forget gate is what lets the long branch hold a regime for months. "
               "Then the two windows on one forecast day, and the parameter count of each part of the network."),
    dict(key="06_satellite", nav="Ships from space", icon=":material/satellite_alt:", section="Model",
         headline="Measuring oil supply by counting tankers from space",
         lede="A Faster R-CNN finds ships in Sentinel-2 images of the Strait of Hormuz; their size becomes "
              "barrels per day, the short-memory branch's supply input.",
         speaker="satellite", minutes=1.4,
         notes="Why Hormuz: about a fifth of the world's oil, effectively closed after 28 February 2026, and many "
               "tankers crossed with AIS switched off, so ship-tracking data went dark. The detector: pre-trained "
               "on the Ai2 vessel dataset, fine-tuned on 300 chips of the strait itself. Then the supply series: large "
               "ships in the lanes fall sharply after 28 February."),
    dict(key="07_charts", nav="Charts as images", icon=":material/image:", section="Model",
         headline="Reading the price chart like a trader",
         lede="Following Ren et al. (2024), each 20-day window of futures prices becomes a small black-and-white "
              "chart; a CNN encodes it into 32 neurons for the fusion layer.",
         speaker="charts", minutes=1.0,
         notes="Show the same 20 days as a line and as the image the CNN sees: open tick, high-low bar, close tick, "
               "brightness for volume. Then the encoder: two conv blocks, then a dense embedding instead of the "
               "paper's up/down classifier, trained end to end with the LSTMs."),
    dict(key="08_training", nav="Training", icon=":material/model_training:", section="Training",
         headline="Forward pass, backpropagation, gradient descent",
         lede="Mini-batches of 64 windows, a masked MSE loss on log returns, Adam with gradient clipping, and early "
              "stopping on the validation year's performance index.",
         speaker="model", minutes=1.2,
         notes="Training loop in four lines, then the learning curves: training loss keeps falling, the "
               "validation performance index bottoms out early, and that epoch is the model we keep. The "
               "performance index is set in config.yaml: RMSE in USD by default."),
    dict(key="09_results", nav="Results 2026", icon=":material/query_stats:", section="Results",
         headline="How well does the network forecast 2026?",
         lede="Scored on the test year it never saw, the year of the Strait of Hormuz shock, in USD per barrel.",
         speaker="all", minutes=1.6,
         notes="Read the performance index per horizon, then the chart: forecast against actual through 2026, with "
               "the closure on 28 February. Zoom on March to show how quickly each horizon reacts."),
    dict(key="10_conclusions", nav="Conclusions", icon=":material/task_alt:", section="Wrap-up",
         headline="What we built, what limits it, what comes next",
         lede="One network, three kinds of information, one honest test year.",
         speaker="all", minutes=0.8,
         notes="The result in one sentence per horizon, two limitations, two next steps, then open for questions."),
]
TALK_MINUTES = 12

SECTIONS = ["Story", "Data", "Model", "Training", "Results", "Wrap-up"]

REFERENCES = [
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.",
    "Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend from the "
    "perspective of images. Journal of Forecasting, 43(7), 2809-2821. https://doi.org/10.1002/for.3149",
    "Jiang, J., Kelly, B., & Xiu, D. (2023). (Re-)Imag(in)ing price trends. Journal of Finance, 78(6), 3193-3249.",
    "Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region "
    "proposal networks. NeurIPS.",
    "Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to deployment "
    "and impact (Ai2 Sentinel-2 vessel dataset). arXiv:2312.03207.",
    "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.",
    "IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org",
    "Data: FRED (Federal Reserve Bank of St. Louis); Yahoo Finance via yfinance; Copernicus Sentinel-2 L2A via the AWS "
    "Registry of Open Data (Earth Search).",
    "App structure follows the course's Streamlit examples (Data-Visualization/streamlit, A. Jafari).",
]

LIMITATIONS = [
    "One test year (2026), opened by the Hormuz shock: about 240 forecasts per horizon.",
    "The satellite series starts in 2023, so only two years of real supply data are in the training set.",
    "Sentinel-2 is optical and daytime only: cloudy dates leave gaps in the supply series.",
    "At 10 m resolution a tanker is told apart from other ships by its length only.",
]

FUTURE_WORK = [
    "Sentinel-1 radar to see through cloud and at night.",
    "More chokepoints and export terminals as extra supply inputs to the short-memory branch.",
    "Attention between the branches, so the network can weight supply more during shocks.",
    "Rolling re-training through 2026 as the strait reopens.",
]
