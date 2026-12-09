# Final Presentation Outline — Group 4

Dec 9, 2026 · @Ingri

## Storyline at a glance

The talk moves from the big idea (real-time data for economic policy) to one hard case (oil, where supply data arrive late), then to our answer: a daily supply measure seen from space, fed into a deep learning forecaster.

| # | Slide | Speaker | Live demo |
| --- | --- | --- | --- |
| 1 | Nowcasting: closing the data gap | Ingri |  |
| 2 | Why oil is hard to forecast | Ingri |  |
| 3 | Our approach | Ingri |  |
| 4 | Counting ships from space | Ingri | Ship counter |
| 5 | Reading the price chart | Constantine |  |
| 6 | Demand variables and the full model | Aditi or Aidan |  |
| 7 | Results and the forecast time machine | Aditi or Aidan | Forecast time machine |
| 8 | What else we tried, and what we learned | Aditi or Aidan |  |

## Slide 1 — Nowcasting: closing the data gap (Ingri)

**Message:** governments make decisions today using data about the past; non-traditional data and deep learning let us see the present.

- **The problem:** official statistics such as GDP, trade and production are often published 1 to 3 months after the period they describe, and are revised later.
- **Why it matters:** central banks set interest rates and run inflation targeting, and ministries plan fiscal spending, on that lagged picture. Decisions about the future rest on an outdated view of today.
- **Nowcasting:** estimating the present, or the very near future, before official numbers arrive.
- **New data sources:** satellite images, ship tracking, card payments and web searches arrive daily. Deep learning turns them into economic measures. Examples to name: night lights as a proxy for GDP, and counts of cars in parking lots or ships in ports as proxies for activity.
- **Bridge to our project:** we apply this idea to one of the most important prices in the economy, crude oil.

*Visual idea:* a timeline showing "event happens" → "satellite sees it (same day)" → "official data published (months later)".

## Slide 2 — Why oil is hard to forecast (Ingri)

**Message:** oil prices are driven by supply shocks, but supply is exactly the data we see last.

- **Inelastic demand:** oil goes into transport, plastics, fertilizer and many basic products. When the price jumps, people still buy it, so small supply changes cause large price swings.
- **A cartel controls supply:** OPEC+ countries decide production quotas, and each decision moves the price.
- **The latest shock:** the closure of the Strait of Hormuz in late February 2026. In our data, tanker flow through the strait fell from 16–21 million barrels per day (2019–2025) to about 3 million.
- **The data gap:**

| Side of the market | Example variables | How often | Delay |
| --- | --- | --- | --- |
| Demand | Treasury yields, interest rates, dollar index, S&P 500, gold | Daily | None |
| Supply | Oil production and exports of OPEC (Organization of the Petroleum Exporting Countries) members, from OPEC's monthly reports | Monthly | Weeks to months |

- **Our bet:** a daily measure of supply would fill the missing half of the picture.

## Slide 3 — Our approach (Ingri)

**Message:** we combine three kinds of information in one neural network to forecast WTI 1 day, 1 week and 1 month ahead.

1. **Supply from space:** a ship detector counts tankers crossing the Strait of Hormuz on Sentinel-2 satellite images.
2. **The price chart:** a CNN reads the last 20 days of WTI price and volume as an image.
3. **Demand from markets:** 12 daily financial and macro variables.

All three feed one dual-memory network, trained with the methods from class (forward pass, backpropagation, gradient descent). This slide is the roadmap: each of the next three slides opens one of these boxes.

*Visual:* the model diagram from the README, with the three inputs highlighted.

## Slide 4 — Counting ships from space (Ingri, with live demo)

**Message:** a detector we trained turns a satellite photo into barrels of oil.

**How it was trained**

- **Model:** Faster R-CNN, trained in two stages (transfer learning).
- **Stage 1:** start from COCO weights and train on 15,000 Ai2 Sentinel-2 vessel chips. Validation AP 0.82.
- **Stage 2:** fine-tune on 200 chips of the Strait of Hormuz that we labelled by hand. Test AP 0.88, recall 94%.
- **Data:** Sentinel-2 images of the strait, 2023–2026, from the Element 84 catalogue on AWS.

**From boxes to supply**

1. Detect each ship and measure its length.
2. Ships of 150 m or more count as tankers.
3. Tanker size → tonnes → barrels of capacity.
4. Build a daily series and check it against IMF PortWatch ship tracking (AIS).

**Live demo (ship counter):** show a sample image from before the 28 Feb 2026 closure, then one from after. Click "Run the detector live", point at the boxes, then at the barrel count. Use the stored result if the live run is slow (15–40 s per image).

## Slide 5 — Reading the price chart (Constantine)

**Message:** traders read charts by eye, so we let a CNN read them too.

- **Idea:** following Ren et al. (2024) and Jiang, Kelly and Xiu (2023), each 20-day window of WTI futures prices and volume is drawn as a 32 × 60 pixel image.
- **Model:** a convolutional encoder turns the image into 32 features that join the rest of the network.
- **What we found:** the network does use the images (feeding it blank charts makes it much worse), but they add 180,832 weights and did not improve the forecast, so the final model leaves this branch switched off.
- **Why it still matters:** it shows deep learning can read the same visual patterns people do, and it is an honest ablation result.

*Visual:* two example chart images side by side, one before a price drop and one before a rise.

## Slide 6 — Demand variables and the full model (Aditi or Aidan)

**Message:** a long memory for the markets and a short memory for supply, joined into one forecast.

**Demand variables (daily, from FRED and Yahoo Finance):** Brent, two US dollar indices, 2- and 10-year Treasury yields, the fed funds rate, 10-year breakeven inflation, gold, S&P 500, VIX, natural gas and energy stocks (XLE).

**The network**

- **Long memory, TDNN (our best architecture):** a 7-layer time-delay network looks at 250 trading days of WTI and the demand variables. Dilated convolutions let it cover a full year with only 33,667 weights, half the size of an LSTM.
- **Short memory, LSTM:** the last 20 days of WTI with the satellite supply series.
- **Fusion layer:** a small MLP combines both and outputs three forecasts: 1, 5 and 20 days ahead.

**Key training choices:** predict daily log growth rather than the price level (the price is close to a unit root); scale inputs with training-set statistics and cap them at ±5 standard deviations; Adam, gradient clipping and early stopping.

*Visual:* the architecture diagram with the TDNN highlighted.

## Slide 7 — Results and the forecast time machine (Aditi or Aidan, with live demo)

**Message:** the TDNN wins among our networks; beating a no-change forecast on oil is very hard, and we tested that honestly.

- **Benchmark:** the random walk (tomorrow's price = today's), the standard benchmark for oil.
- **TDNN vs LSTM, validation 2025, 20 days ahead:** RMSE 3.67 vs 4.14 USD/bbl; direction right 73% vs 61% of the time.
- **Rolling test, 2019–2025 (90 networks):** 9 of the top 10 are TDNNs. The best one beats the random walk in 6 of 7 years.
- **2026, the Hormuz shock:** RMSE 3.62 / 7.43 / 16.45 USD/bbl at 1 / 5 / 20 days, level with the random walk at 1 and 5 days, in a year far outside anything seen in training.

**Live demo (forecast time machine):** someone in the room picks any trading day in 2026. The model forecasts 1, 5 and 20 days ahead from only what was known that day; "Reveal" then plots the forecasts against the **actual price** (no random-walk line) and shows the error in dollars.

## Slide 8 — What else we tried, and what we learned (Aditi or Aidan)

**Message:** every design choice was tested; the failures taught us as much as the winners.

| Tried | Result |
| --- | --- |
| Price levels instead of growth | 78% worse on validation |
| LSTM long memory instead of TDNN | Worse at 20 days, twice the weights |
| Chart CNN branch | No gain, 180,832 extra weights |
| Geopolitical Risk index, Google Trends | Helped on 2025, not on 2026 |
| LSTM + TDNN average | Beat the random walk on 2026 (8.62 vs 8.74) |
| Gamma memory, NARX error feedback | Built; still being tuned |

**Conclusions**

1. Satellite images can measure oil supply daily, months before official data.
2. The TDNN is the strongest architecture for long market memory.
3. One validation year can mislead; rolling windows and significance tests are what make results trustworthy.
4. **Next step:** a longer satellite history, so the supply signal can be learned across many shocks, not just one.

## Open questions to settle before 6pm

- [ ] **Demo graph:** replace the random-walk line with the actual price (Ingri is fixing this).
- [ ] **Chart slide:** Constantine to confirm the wording. The code encodes chart images with a CNN; it does not predict the next pixels.
- [ ] **Speakers:** Aditi and Aidan to split slides 6, 7 and 8.
- [ ] **Timing:** how many minutes do we have in total, and per speaker?
- [ ] **Slide 1 examples:** add a reference for each nowcasting example we name.
