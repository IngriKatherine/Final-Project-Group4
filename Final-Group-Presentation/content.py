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
    "Aidan Carlisle",
    "Constantine Zhang",
]

# Who presents which slide (shown next to each slide's speaker notes).
ROLES = {
    "ingri": "Ingri",
    "constantine": "Constantine",
    "aditi": "Aditi",
    "aidan": "Aidan",
}

# TODO: paste the GitHub URL once the repository is public.
REPO_URL = "https://github.com/<owner>/Final-Project-Group4"

GOAL = "Forecast the price of crude oil (WTI) one day, one week and one month ahead, with one neural network."

# The three kinds of information the network combines (slide 3); each opens on its own slide.
INPUTS = [
    dict(n=1, name="Supply from space", color="#1baf7a", slide="04_ships",
         what="A ship detector we trained counts tankers crossing the Strait of Hormuz on Sentinel-2 satellite "
              "images.",
         feeds="Short memory (LSTM), last 20 days"),
    dict(n=2, name="The price chart", color="#eda100", slide="05_charts",
         what="A CNN reads the last 20 days of WTI price and volume as an image.",
         feeds="Chart encoder (tested, switched off in the final model)"),
    dict(n=3, name="Demand from markets", color="#2a78d6", slide="06_model",
         what="12 daily financial and macro variables: dollar, rates, inflation, gold, equities, gas, Brent.",
         feeds="Long memory (TDNN), last 250 days"),
]

# -----------------------------------------------------------------------------
# The deck, following "Final Presentation Outline — Group 4.md". Order here is the order of the talk.
#   key      : file name in slides/ (without .py)
#   nav      : short label in the sidebar
#   section  : group in the sidebar and in the progress rail
#   headline : the claim the slide makes (big title on the slide)
#   lede     : the slide's message, one sentence under the headline
#   speaker  : key of ROLES, or "all"
#   minutes  : time budget, used by the presenter timer
#   notes    : speaker notes (shown when "Speaker notes" is on in the sidebar)
# -----------------------------------------------------------------------------
SLIDES = [
    dict(key="01_nowcasting", nav="1 · Nowcasting", icon=":material/schedule:", section="Why",
         headline="Nowcasting: closing the data gap",
         lede="Governments make decisions today using data about the past; non-traditional data and deep learning "
              "let us see the present.",
         speaker="ingri", minutes=1.5,
         notes="Introduce the four of us. The problem: GDP, trade and production are published 1 to 3 months after "
               "the period they describe, and revised later. Central banks set interest rates and ministries plan "
               "spending on that lagged picture. Nowcasting = estimating the present before official numbers arrive. "
               "New data (satellite images, ship tracking, card payments, web searches) arrive daily, and deep "
               "learning turns them into economic measures: night lights for GDP, cars in parking lots and ships in "
               "ports for activity. Bridge: we apply this to one of the most important prices in the economy, "
               "crude oil."),
    dict(key="02_oil", nav="2 · Why oil is hard", icon=":material/oil_barrel:", section="Why",
         headline="Why oil is hard to forecast",
         lede="Oil prices are driven by supply shocks, but supply is exactly the data we see last.",
         speaker="ingri", minutes=1.5,
         notes="Inelastic demand: oil goes into transport, plastics and fertilizer, so people keep buying when the "
               "price jumps and small supply changes cause large swings. A cartel controls supply: OPEC+ sets "
               "quotas and each decision moves the price. The latest shock: the Strait of Hormuz closed in late "
               "February 2026; tanker flow through the strait fell from {ais_before} million barrels per day "
               "(2019-2025) to about {ais_2026} in 2026. The data gap: demand variables are daily with no delay, "
               "supply data (OPEC monthly reports) arrive weeks to months late. Our bet: a daily measure of supply "
               "fills the missing half of the picture."),
    dict(key="03_approach", nav="3 · Our approach", icon=":material/route:", section="Approach",
         headline="Our approach",
         lede="We combine three kinds of information in one neural network to forecast WTI 1 day, 1 week and "
              "1 month ahead.",
         speaker="ingri", minutes=1.0,
         notes="This slide is the roadmap: each of the next three slides opens one of these boxes. (1) Supply from "
               "space: a ship detector counts tankers in the Strait of Hormuz. (2) The price chart: a CNN reads the "
               "last 20 days of WTI as an image. (3) Demand from markets: 12 daily financial and macro variables. "
               "All three feed one dual-memory network, trained with the methods from class: forward pass, "
               "backpropagation, gradient descent."),
    dict(key="04_ships", nav="4 · Ships from space", icon=":material/satellite_alt:", section="Inputs",
         headline="Counting ships from space",
         lede="A detector we trained turns a satellite photo into barrels of oil.",
         speaker="ingri", minutes=3.0,
         notes="Training: Faster R-CNN in two stages (transfer learning). Stage 1 starts from COCO weights and trains "
               "on 15,000 Ai2 Sentinel-2 vessel chips; stage 2 fine-tunes on 200 chips of the Strait of Hormuz. "
               "Images 2023-2026 from the Element 84 catalogue on AWS. From boxes to supply: measure each ship's "
               "length, 150 m or more counts as a tanker, size -> tonnes -> barrels, a daily series checked against "
               "IMF PortWatch (AIS). LIVE DEMO: show an image from before the 28 Feb 2026 closure, then the same "
               "place after it. Click 'Run the detector live', point at the boxes, then at the barrel count. If the "
               "live run is slow (15-40 s per image), the stored result of the same model is already on screen."),
    dict(key="05_charts", nav="5 · Reading the chart", icon=":material/candlestick_chart:", section="Inputs",
         headline="Reading the price chart",
         lede="Traders read charts by eye, so we let a CNN read them too.",
         speaker="constantine", minutes=1.5,
         notes="Following Ren et al. (2024) and Jiang, Kelly and Xiu (2023), each 20-day window of WTI futures "
               "prices and volume is drawn as a 32 x 60 pixel image. A convolutional encoder turns the image into "
               "32 features that join the rest of the network. The two examples: 20 days before a large drop and "
               "20 days before a large rise, picked after the fact: ask the room whether they could call them from "
               "the picture. The rise is the start of the Hormuz closure, news that no chart contains. What we "
               "found: on its own, the paper's CNN did not predict direction better than the random walk in our "
               "replication. Inside our network it is used (blank charts make it much worse: {chart_h20} -> "
               "{blank_h20} USD at 20 days), but it adds {chart_extra} weights and the same network without it "
               "forecasts better: chart patterns from 2006 to 2024 did not carry over to new years. So the final "
               "model leaves this branch off. (The code encodes chart images with a CNN; it does not predict the "
               "next pixels.)"),
    dict(key="06_model", nav="6 · Demand and the model", icon=":material/hub:", section="Model",
         headline="Demand variables and the full model",
         lede="A long memory for the markets and a short memory for supply, joined into one forecast.",
         speaker="aditi", minutes=1.5,
         notes="Demand variables are daily, from FRED and Yahoo Finance. The network: the long memory is a 7-layer "
               "time-delay network over 250 trading days of WTI and the demand variables; dilated convolutions "
               "cover a full year with only {long_params} weights, about half an LSTM. The short memory is an LSTM "
               "over the last 20 days of WTI and the satellite supply series. A small fusion MLP combines both and "
               "outputs 1, 5 and 20 day forecasts. Training choices: predict daily log growth (the price is close to "
               "a unit root); scale with training-set statistics, capped at 5 standard deviations; Adam, gradient "
               "clipping and early stopping."),
    dict(key="07_results", nav="7 · Results and time machine", icon=":material/query_stats:", section="Results",
         headline="Results and the forecast time machine",
         lede="The TDNN wins among our networks; beating a no-change forecast on oil is very hard, and we tested "
              "that honestly.",
         speaker="aditi", minutes=3.0,
         notes="Benchmark: the random walk (tomorrow's price = today's), the standard benchmark for oil. Read the "
               "four numbers: TDNN vs LSTM on validation at 20 days; the rolling test over 2019-2025; then 2026, "
               "the Hormuz shock, far outside anything seen in training. LIVE DEMO: ask someone in the room to pick "
               "a trading day in 2026. The model forecasts 1, 5 and 20 days ahead from only what was known that day. "
               "Press 'Reveal': the forecasts are plotted against the actual price and the table shows the error "
               "in dollars."),
    dict(key="08_lessons", nav="8 · What we learned", icon=":material/task_alt:", section="Wrap-up",
         headline="What else we tried, and what we learned",
         lede="Every design choice was tested; the failures taught us as much as the winners.",
         speaker="aidan", minutes=1.5,
         notes="One line per row of the table, then the four conclusions: satellites can measure oil supply daily, "
               "months before official data; the TDNN is the strongest architecture for long market memory; one "
               "validation year can mislead, rolling windows are what make results trustworthy; next step, a longer "
               "satellite history so the supply signal can be learned across many shocks. Then questions."),
    # ------------------------------------------------------------ backup, for questions only ---
    dict(key="A1_training", nav="Training details", icon=":material/model_training:", section="Annex",
         headline="Backup: training decisions",
         lede="What we decided about the data, the architecture and the training algorithm, and the experiment "
              "behind each decision. Open \"Details\" for the evidence.",
         speaker="all", minutes=0,
         notes="Only for questions. (1) Stationarity: the levels model was {levels_val} worse on validation. "
               "(2) Normalization with training-set statistics and a cap at 5 standard deviations. (3) The long "
               "memory is a DTDNN. (4) Ablations: chart off; GPR and Trends helped on 2025 but not on 2026. "
               "(5) Minibatch Adam, gradient clipping, L2 regularization, early stopping. (6) Rolling-window "
               "selection over seven years."),
    dict(key="A2_comparisons", nav="All comparisons", icon=":material/table_chart:", section="Annex",
         headline="Backup: what else we tested",
         lede="Every input and architecture comparison, scored against the random walk on the validation year "
              "and on 2026. Positive = better than the random walk.",
         speaker="all", minutes=0,
         notes="Only for questions. Each row is one version, forecasts averaged over seeds: gains on validation "
               "rarely survive 2026, satellite inputs work better as levels, AIS alone breaks down in the closure, "
               "deeper networks do not help, and the chart never helps."),
    dict(key="A3_data", nav="Data explorer", icon=":material/database:", section="Annex",
         headline="Backup: thirteen market series and a supply series from space",
         lede="FRED and Yahoo Finance from 2006, Sentinel-2 satellite supply from 2023, all on one business-day "
              "calendar and one chronological split.",
         speaker="all", minutes=0,
         notes="Only for questions. Sources table; Explore to compare any series; Correlations of daily returns "
               "with WTI."),
    dict(key="A4_references", nav="References", icon=":material/menu_book:", section="Annex",
         headline="References",
         lede="The references of the final report (section 7), and the sources of the nowcasting examples on "
              "slide 1.",
         speaker="all", minutes=0,
         notes="Only for questions."),
]
TALK_MINUTES = 15

SECTIONS = ["Why", "Approach", "Inputs", "Model", "Results", "Wrap-up", "Annex"]

# Nowcasting examples named on slide 1.
NOWCASTING_REFS = [
    "Giannone, D., Reichlin, L., & Small, D. (2008). Nowcasting: The real-time informational content of "
    "macroeconomic data. Journal of Monetary Economics, 55(4), 665-676.",
    "Henderson, J. V., Storeygard, A., & Weil, D. N. (2012). Measuring economic growth from outer space. "
    "American Economic Review, 102(2), 994-1028. (night lights as a proxy for GDP)",
    "Katona, Z., Painter, M., Patatoukas, P. N., & Zeng, J. (2025). On the capital market consequences of "
    "alternative data: Evidence from outer space. Journal of Financial and Quantitative Analysis. "
    "(cars in retailers' parking lots)",
    "Cerdeiro, D. A., Komaromi, A., Liu, Y., & Saeed, M. (2020). World seaborne trade in real time: A proof of "
    "concept for building AIS-based nowcasts from scratch. IMF Working Paper 20/57. (ships in ports)",
    "Chetty, R., Friedman, J. N., Stepner, M., & the Opportunity Insights Team (2024). The economic impacts of "
    "COVID-19: Evidence from a new public database built using private sector data. Quarterly Journal of "
    "Economics, 139(2), 829-889. (card payments)",
    "Choi, H., & Varian, H. (2012). Predicting the present with Google Trends. Economic Record, 88, 2-9. "
    "(web searches)",
]

# The full reference list is read from the report (loaders.report_references, slide A4_references).

LIMITATIONS = [
    "One test year (2026), opened by the Hormuz shock: about 240 forecasts per horizon.",
    "Daily oil growth is close to unpredictable: on seven rolling years the best networks are only 0.6-0.8% "
    "better than the random walk (no-change forecast), about the size of the noise between seeds.",
    "2026 was looked at during earlier project work, and the GPR, Trends and interaction decisions used it, so it "
    "is not a fully untouched test set.",
    "The satellite series starts in 2023, so only two years of real supply data are in the training set.",
    "Week by week the satellite flow is uncorrelated with AIS: it captures the closure as a level drop, not the "
    "weekly traffic.",
    "The Hormuz detector labels are stage 1's pre-annotations, not hand-corrected, and the detector over-counts by "
    "about 1.2 ships per chip.",
    "Sentinel-2 is optical and daytime only: cloudy dates leave gaps in the supply series.",
    "At 10 m resolution a tanker is told apart from other ships by its length only.",
]

FUTURE_WORK = [
    "Hand-correct the Hormuz labels and re-score the detector against real ground truth.",
    "Sentinel-1 radar to see through cloud and at night.",
    "More chokepoints and export terminals as extra supply inputs to the short-memory branch.",
    "Run the NARX error feedback and the weight-decay grid that are implemented but not yet run.",
    "Rolling re-training through 2026 as the strait reopens.",
]
