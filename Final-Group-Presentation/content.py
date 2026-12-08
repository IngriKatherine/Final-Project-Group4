"""
Everything a presenter might want to edit lives here: names, the repo link, slide titles,
headlines and speaker notes. The slide files only hold layout and charts, so the story can be
rewritten without touching any code.
"""

PROJECT_TITLE = "Forecasting crude oil with a dual-memory network and oil supply seen from space"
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
    "charts": "Constantine Zhang",
    "satellite": "Ingri Katherine Quevedo Rocha",
}

# TODO: paste the GitHub URL once the repository is public.
REPO_URL = "https://github.com/<owner>/Final-Project-Group4"

GOAL = "Forecast the price of crude oil (WTI) one day, one week and one month ahead, with one neural network."

# The branches of the main model, in the order the talk introduces them. Terminology follows
# Hagan & Jafari, Neural Network Design: Deep Learning (tapped delay line, DTDNN, LSTM gates, gamma memory).
# Final model: DTDNN long memory, satellite supply inputs in levels, chart off, all chosen on the 2025
# validation year (results/input_ablation_tdnn_supplylevel). The LSTM long memory did better on 2026 but was
# not chosen, because the test year must not choose the model; it is shown in the Results details and the annex.
BRANCHES = [
    dict(key="long", name="Long memory", color="#2a78d6", net="Time-delay network (DTDNN), 7 layers",
         window="250 trading days", inputs="Daily growth of WTI + 12 market drivers from FRED and Yahoo Finance",
         role="Slow macro-financial relationships: dollar, rates, inflation, equities, gas, Brent."),
    dict(key="short", name="Short memory", color="#1baf7a", net="LSTM, 1 layer",
         window="20 trading days", inputs="WTI growth + Strait of Hormuz oil supply (satellite tanker counts and "
                                           "AIS ship tracking, as levels)",
         role="The recent price path and the physical supply shock of 2026."),
    dict(key="chart", name="Chart embedding (off)", color="#eda100", net="CNN encoder",
         window="latest 20-day chart", inputs="WTI futures OHLCV drawn as a 32 x 60 image",
         role="Tested as an ablation: {chart_extra} extra weights and no gain, so the branch is switched off."),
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
         headline="One network, two memories",
         lede="A time-delay network reads a year of market drivers, an LSTM reads the last month of prices and "
              "satellite supply, and a fusion layer turns both into three forecasts.",
         speaker="model", minutes=1.0,
         notes="Walk the diagram left to right. Each branch reads a different kind of information at a different "
               "time scale; the fusion layer combines them into three forecasts. Everything is trained together "
               "by backpropagation, so the network decides how much each branch matters. The chart branch is "
               "drawn dashed: we built it, tested it, and switched it off because it added no skill. For the long "
               "memory we compared the time-delay network with an LSTM; the time-delay network was better on "
               "validation, so it is the long memory. The dashed gamma branch is the experiment we are running now."),
    dict(key="04_data", nav="Data", icon=":material/database:", section="Data",
         headline="Thirteen market series, a supply series from space, and {n_charts} chart images",
         lede="FRED and Yahoo Finance from 2006, Sentinel-2 satellite supply from 2023, all on one business-day "
              "calendar and one chronological split.",
         speaker="data", minutes=1.0,
         notes="Sources table, then Explore: switch to 'Indexed to 100' to compare series. Point out that the "
               "satellite series only starts in 2023: before that the network sees a flag set to 0 and the series "
               "held flat, so it learns when supply information exists."),
    dict(key="05_long_memory", nav="Long and short memory", icon=":material/hub:", section="Model",
         headline="Two memories on two time scales",
         lede="Tapped delay lines give the long branch a fixed 255-day reach; the LSTM's gates let the short "
              "branch decide what to keep from the last 20 days.",
         speaker="model", minutes=1.2,
         notes="Left: the two building blocks in the book's notation. The DTDNN puts a tapped delay line between "
               "every layer; dilations 1, 2, 4 ... 64 double the reach per layer, so 7 layers cover 255 days with "
               "{long_params} weights. The LSTM keeps a constant error carousel, opened and closed by the input, "
               "feedback (forget) and output gates. An LSTM long memory was the alternative; the DTDNN had the "
               "lower validation error. Then the two windows on one forecast day, and the parameter count of each "
               "part."),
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
         headline="Reading the price chart like a trader: tested, then switched off",
         lede="Following Ren et al. (2024), each 20-day window of futures prices becomes a small black-and-white "
              "chart and a CNN encodes it into 32 neurons. The ablation showed no gain, so the main model runs "
              "without it.",
         speaker="charts", minutes=0.6,
         notes="Show the same 20 days as a line and as the image the CNN sees: open tick, high-low bar, close tick, "
               "brightness for volume. On its own, the paper's CNN did not predict direction reliably better than "
               "the random walk on our data. Inside the main model we ran an ablation with three seeds: the chart "
               "branch adds {chart_extra} weights and makes validation RMSE worse, with both an LSTM and a TDNN long "
               "memory. A blank-chart check shows the network does lean on the images (20-day validation RMSE "
               "rises from {chart_h20} to {blank_h20} when they are replaced by an average chart), so it learns patterns from "
               "them that do not carry over to new years. That is why the branch is off. "
               "Details are on the Training slide."),
    dict(key="08_training", nav="Training", icon=":material/model_training:", section="Training",
         headline="Training decisions",
         lede="What we decided about the data, the architecture and the training algorithm, and the experiment "
              "behind each decision. Open \"Details\" for the evidence.",
         speaker="model", minutes=1.8,
         notes="Go through the six cards in one sentence each; open Details only if asked. (1) Stationarity: the "
               "price level is close to a unit root, so we model daily log growth and convert back to a price; the "
               "levels model was {levels_val} worse on validation. (2) Normalization with training-set statistics and a "
               "cap at 5 standard deviations; the satellite supply inputs are used as levels, chosen over growth "
               "on validation. (3) Long memory: the DTDNN had a lower validation error than an LSTM, on 2025 and on the "
               "rolling years, so it is the long memory. (4) Ablations: chart off; "
               "deeper networks and interactions did not help; GPR and Trends helped on 2025 but not on 2026. "
               "(5) Minibatch "
               "Adam, gradient clipping, L2 regularization, early stopping. (6) One validation year misled us, so "
               "we now rank candidates over seven rolling years and keep 2026 for the end. Finish with the work in "
               "progress: gamma memory, NARX error feedback, the weight-decay grid."),
    dict(key="09_results", nav="Results 2026", icon=":material/query_stats:", section="Results",
         headline="How well does the network forecast 2026?",
         lede="Scored on 2026, the year of the Strait of Hormuz shock, in USD per barrel, against the random walk "
              "(tomorrow's price = today's).",
         speaker="all", minutes=1.6,
         notes="Read the table against the random walk; in the last column, negative means better. Chosen on 2025 "
               "by our rule, the network's RMSE against the random walk on 2026 is {vs_h1} at 1 day, {vs_h5} at "
               "5 days and {vs_h20} at 20 days. {h20_story} Switch the chart to 20 days: the forecast trails the "
               "price by about a month at the closure. Direction accuracy averages {dir_mean}. In Details: the "
               "long memory we did not choose, and why we keep the one chosen on validation: choosing on the test "
               "year would make the test meaningless."),
    dict(key="10_conclusions", nav="Conclusions", icon=":material/task_alt:", section="Wrap-up",
         headline="What we built, what limits it, what comes next",
         lede="One network, three kinds of information, one honest test year.",
         speaker="all", minutes=0.8,
         notes="The result in one sentence per horizon, two limitations, two next steps, then open for questions."),
    # Backup slide for questions: not part of the 12 minutes (minutes=0, not counted in the slide total).
    dict(key="11_comparisons", nav="What else we tested", icon=":material/table_chart:", section="Annex",
         headline="Backup: what else we tested",
         lede="Every input and architecture comparison, scored against the random walk on the validation year "
              "and on 2026. Positive = better than the random walk.",
         speaker="charts", minutes=0,
         notes="Only for questions. Each row is one version, forecasts averaged over seeds. Point to the pattern: "
               "gains on validation rarely survive 2026, satellite inputs work better as levels, AIS alone breaks "
               "down in the closure, deeper networks do not help, and the chart never helps."),
]
TALK_MINUTES = 12

SECTIONS = ["Story", "Data", "Model", "Training", "Results", "Wrap-up", "Annex"]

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
    "Hagan, M. T., & Jafari, A. Neural Network Design: Deep Learning (draft, 2026). "
    "https://github.com/NNDesignDeepLearning/NNDesignDeepLearning (terminology used throughout).",
    "Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989). Phoneme recognition using time-delay "
    "neural networks. IEEE Transactions on Acoustics, Speech, and Signal Processing, 37(3), 328-339.",
    "de Vries, B., & Principe, J. C. (1992). The gamma model: A new neural model for temporal processing. "
    "Neural Networks, 5(4), 565-576.",
    "Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a "
    "unit root. Journal of the American Statistical Association, 74(366), 427-431.",
    "Caldara, D., & Iacoviello, M. (2022). Measuring geopolitical risk. American Economic Review, 112(4), 1194-1225.",
    "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR.",
    "Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML.",
    "IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org",
    "Data: FRED (Federal Reserve Bank of St. Louis); Yahoo Finance via yfinance; Copernicus Sentinel-2 L2A via the AWS "
    "Registry of Open Data (Earth Search).",
    "App structure follows the course's Streamlit examples (Data-Visualization/streamlit, A. Jafari).",
]

LIMITATIONS = [
    "One test year (2026), opened by the Hormuz shock: about 240 forecasts per horizon.",
    "Daily oil growth is close to unpredictable: on seven rolling years the best network is {rolling_vs} "
    "the random walk (no-change forecast).",
    "2026 was looked at during earlier project work, so it is not a fully untouched test set.",
    "The satellite series starts in 2023, so only two years of real supply data are in the training set.",
    "Sentinel-2 is optical and daytime only: cloudy dates leave gaps in the supply series.",
    "The 2026 closure pushed the supply inputs far outside their training range (AIS flow averages about {ais_2026} "
    "million barrels a day in 2026, against {ais_before} in 2019 to 2025), so the network has to extrapolate.",
    "At 10 m resolution a tanker is told apart from other ships by its length only.",
    "On 2026 the network chosen on validation has a 20-day RMSE {vs_h20} against the random walk; with one test "
    "year, luck and skill cannot be told apart.",
]

FUTURE_WORK = [
    "Finish the rolling runs for gamma memory, NARX error feedback and the weight-decay grid, then run the "
    "final 2026 check of the top five and their forecast combination once.",
    "Sentinel-1 radar to see through cloud and at night.",
    "More chokepoints and export terminals as extra supply inputs to the short-memory branch.",
    "Attention between the branches, so the network can weight supply more during shocks.",
    "Rolling re-training through 2026 as the strait reopens.",
]
