# A Dual-Memory Time-Delay Network with Satellite Supply Data for Forecasting Crude Oil Prices

**Deep Learning and Fundamentals of AI · Final Group Project · Group 4**<br>
Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carlisle · Constantine Zhang

> Word-ready draft. Copy into the Word template, keep the figure and table numbers, and export to PDF.
> Figure paths are relative to this folder. Every number comes from `Code/results/` or
> `Code/input_models/satellite/weights/` and matches the repository README.

---

## Abstract

We forecast the WTI crude oil price 1, 5 and 20 business days ahead with one neural network that reads
two time scales: a 250-day distributed time-delay neural network (DTDNN) over 13 market and macro series,
and a 20-day LSTM over WTI's recent growth and the oil supply through the Strait of Hormuz. We measure that
supply ourselves by counting tankers on Sentinel-2 satellite images with a Faster R-CNN detector,
scaled to the average level of IMF PortWatch AIS ship tracking. Every network is compared with the random walk, which
is notoriously hard to beat for oil prices. Our best model, chosen on the 2025 validation year, is 22% better
than the random walk at 20 days on validation (R²). On 2026, the year the Strait of Hormuz closed, it is level
with the random walk at 1 and 5 days and 1.3% worse at 20 days (averaged over three seeds). Experiments on
seven walk-forward years (2019–2025) support its architecture (the DTDNN dominates a ranking of 90 candidates)
but show that no network beats the random walk by more than the noise between training runs.
The satellite series captures the closure clearly, but with only three years of history it adds little
forecasting skill. The main contributions are a working satellite supply measurement, a careful,
leak-free evaluation protocol, and a documented record of more than a dozen ideas that did not beat the
random walk.

## 1. Introduction

Oil prices feed into inflation, trade balances and monetary policy, and they react within days to supply
shocks such as 2008, 2020, 2022 and 2026 (Kilian, 2009). At the same time, daily oil-price changes have
almost no memory: decades of forecasting research find that the no-change forecast (the random walk) is
very hard to beat (Alquist, Kilian & Vigfusson, 2013). Our project asks whether a neural network trained with
the methods from this course can do better, and whether a new kind of information, the physical oil supply
seen from space, helps.

The idea is to give one network the information that matters at each time scale. A **long memory** reads
a year of slow macro-financial relationships, the drivers an ARIMAX model would use, through a DTDNN. A
**short memory** reads the last month of the price path and of the oil supply through the Strait of Hormuz
through an LSTM. Both branches are trained together by backpropagation, and the network is judged by one
performance index, the price RMSE in USD per barrel, always against the random walk.

Our contributions are:

1. a dual-memory network (DTDNN + LSTM) that fuses two time scales in one end-to-end model;
2. a daily oil-supply series for the Strait of Hormuz built from Sentinel-2 images with our own ship
   detector and scaled to AIS;
3. a leak-free evaluation: split by forecast date, modelled publication delays, model selection on seven
   walk-forward years and a final check on 2026;
4. a record of what did not work, from chart images and news to gamma memory and ensembles (Section 4.2).

**Team contributions** *(drafted from git authorship; each member to confirm)*. Ingri Quevedo built the
satellite pipeline and ship detector, the project structure, the stationarity, GPR, Google Trends and
rolling-selection experiments, the presentation and the live demo. Constantine Zhang built the chart-image
CNN, the TDNN long memory, the LSTM + TDNN combination, the input comparisons and the final model. Aidan
Carlisle built the ARIMA/ARIMAX baselines and the evaluation fixes (negative price, Diebold-Mariano variance,
Clark-West, out-of-sample R²), and the regime-switching, volatility and futures-curve studies. Aditi Shukla
ran the Chronos-2, futures-basis and news-sentiment studies.

Section 2 describes the data, Section 3 the networks and training algorithms, Section 4 the experimental
setup and how the project's decisions were made, Section 5 the results and Section 6 the conclusions.

## 2. Description of the Data Set

**Market data (long memory).** Thirteen daily series from FRED and Yahoo Finance: WTI and Brent spot
prices; the broad dollar index, 10-year and 2-year Treasury yields, the fed funds rate and 10-year breakeven
inflation (FRED); and the DXY dollar index, gold, the S&P 500, the VIX, natural gas and the energy-sector ETF
XLE (Yahoo Finance). The sample covers 5,455 business days from 2 January 2006 (when the broad dollar index
starts) to 30 November 2026. Table 1 summarises the training years.

**Table 1.** Market inputs, training years 2006–2024. Growth = daily log growth in % (daily change in
percentage points for rates); correlation of daily growth with WTI.

| Series | Mean level | Min | Max | SD of daily growth | Corr. with WTI |
|---|---:|---:|---:|---:|---:|
| WTI (USD/bbl) | 72.66 | 8.91 | 145.31 | 2.83% | 1.00 |
| Brent (USD/bbl) | 77.26 | 9.12 | 143.95 | 2.64% | 0.61 |
| Broad dollar index | 105.18 | 85.47 | 129.28 | 0.34% | −0.26 |
| 10-year Treasury (%) | 2.83 | 0.52 | 5.26 | 0.056 pp | 0.18 |
| 2-year Treasury (%) | 1.81 | 0.09 | 5.29 | 0.051 pp | 0.10 |
| Fed funds rate (%) | 1.61 | 0.04 | 5.41 | 0.067 pp | 0.02 |
| 10-year breakeven (%) | 2.06 | 0.04 | 3.02 | 0.034 pp | 0.28 |
| DXY | 89.89 | 71.33 | 114.11 | 0.47% | −0.17 |
| Gold (USD/oz) | 1,387 | 517 | 2,801 | 1.11% | 0.17 |
| S&P 500 | 2,415 | 677 | 6,090 | 1.21% | 0.25 |
| VIX | 19.45 | 9.14 | 82.69 | 7.48% | −0.19 |
| Natural gas (USD/MMBtu) | 4.09 | 1.48 | 13.58 | 3.56% | 0.13 |
| XLE (USD) | 23.50 | 9.12 | 45.76 | 1.89% | 0.49 |

**Satellite supply data (short memory).** Sentinel-2 L2A images of the Strait of Hormuz from January 2023
(10 m resolution, optical, cloud-filtered; Drusch et al., 2012) are turned into five daily series by the
detector of Section 3.2: the satellite tanker flow (million barrels/day), the tanker capacity waiting at
anchor (million barrels), the number of tanker-size ships, the days since the last clear image, and the IMF
PortWatch AIS tanker flow (entered with a 3-day publication delay), plus a 0/1 availability flag. The
closure is obvious in the data: AIS flow averaged 18.2 million barrels/day in 2023–2025 and 3.0 in 2026
(median 0.2), and the satellite flow fell from 18.4 to 9.8. Only 512 of the 4,705 training origins (11%)
have satellite data; every validation and test origin does.

**Cleaning.** All series are aligned on a business-day calendar and forward-filled for at most five
days. WTI settled at −37.63 USD on 20 April 2020. Flooring it at 1 USD, as we first did, created daily log
returns of −290% and +219% that doubled the measured volatility of the whole sample; we interpolate it
instead (11.26 USD). Before 2023 the satellite series are held at their first value with the flag at 0.

**Transformations.** The WTI price level is close to a unit root (ADF −3.03, p = 0.032, autocorrelation
0.86 after 40 days; Dickey & Fuller, 1979), while its daily log growth is clearly stationary (ADF −11.5;
Figure 1). Prices and indices therefore enter as daily log growth, and interest rates as daily differences
(a log growth of a rate near zero explodes: the 10-year breakeven went from 0.40 to 0.04 on one day in 2008).
The supply series enter in levels. Every input is standardised with training-set statistics only and
capped at ±5 standard deviations: on 20 April 2020 WTI's growth was −17 sd, enough to saturate the transfer
functions and blow up the gradients. The cap changes 0.3% of the long-memory training values.

![Figure 1](../Code/results/stationarity/wti_stationarity.png)
![Figure 1b](../Code/results/stationarity/wti_growth_stationarity.png)

**Figure 1.** WTI price level (top) and daily log growth (bottom) with their autocorrelation functions. The
level wanders like a unit root; the growth is stationary.

**Split.** Samples belong to a split by their forecast origin: training 2006–2024 (4,705 origins),
validation 2025 (260) and test 2026 (237). A target whose date falls in a later split is masked, so no
training target lies in the validation or test year.

## 3. Deep Learning Network and Training Algorithm

### 3.1 The forecasting network

**Background.** A tapped delay line feeds a network the last d values of its input; a focused time-delay
network has delays only at the input, a distributed time-delay network (DTDNN) between every layer (Hagan &
Jafari; Waibel et al., 1989). We implement the delays as dilated 1-D convolutions (van den Oord et al.,
2016): with kernel 3 and dilations 1, 2, 4, …, 64, layer k sees taps t, t − 2^k, t − 2·2^k, so seven layers
reach 255 days, a full trading year. Recurrent networks instead carry a state; the LSTM (Hochreiter &
Schmidhuber, 1997) adds input, forget and output gates and a cell state c(t) = f(t)⊙c(t−1) + i(t)⊙c̃(t),
which lets gradients flow over long sequences without vanishing.

**Architecture** (`Code/main_model/model.py`, Figure 2):

* **Long memory, DTDNN:** a 250-day window × 13 inputs; seven dilated convolution layers with 32 channels;
  a dense layer with tanh on the last time step gives a 64-neuron output e_long.
* **Short memory, LSTM:** a 20-day window × 7 inputs (WTI growth, 5 supply series, flag); one layer with
  32 hidden units gives a_short.
* **Fusion:** [e_long, a_short] (96 neurons) → dense 64 → ReLU → dropout 0.2 → three output neurons, the
  log growth ĝ at h = 1, 5 and 20. The price forecast is P̂(t+h) = P(t)·exp(ĝ).
* **33,667 weights and biases:** DTDNN 22,016, LSTM 5,248, fusion 6,403.

**Figure 2.** The dual-memory network, branch by branch.

| Branch | Input window | Layers | Output |
|---|---|---|---|
| Long memory | 250 days × 13 market series (log growth) | DTDNN: 7 dilated 1-D convolutions (32 channels, dilations 1–64) → dense 64, tanh | e_long (64) |
| Short memory | 20 days × WTI growth + 5 Hormuz supply series + flag | LSTM, 1 layer × 32 | a_short (32) |
| Fusion | [e_long, a_short] (96) | dense 64 → ReLU → dropout 0.2 → dense 3 | ĝ at h = 1, 5, 20 → P̂(t+h) = P(t)·exp(ĝ) |

**Training algorithm** (`Code/main_model/train.py`). Each epoch runs the forward pass on shuffled
mini-batches of 64 windows and computes the loss, the mean squared error of the standardised log growth
over the three horizons, ignoring masked targets. Backpropagation (through time for the LSTM) gives the
gradient, which is clipped at norm 1 because crash days can still produce exploding gradients in recurrent
networks (Pascanu et al., 2013). Adam (Kingma & Ba, 2015) with learning rate 10⁻³ and L2 regularization
10⁻⁵ takes the step. After each epoch the **performance index**, the price RMSE in USD/bbl averaged over the
three horizons, is computed on the validation year; the best epoch is kept and training stops after 20
epochs without improvement (at most 200).

### 3.2 The ship detector (input model)

**Architecture** (`Code/input_models/satellite/hormuz/detector.py`). A torchvision Faster R-CNN v2 (Ren et
al., 2015) with a ResNet-50 backbone (He et al., 2016) and a feature pyramid network (Lin et al., 2017),
starting from COCO weights (Lin et al., 2014). Ships are only 1–35 pixels long at 10 m, so we use smaller
anchors than the defaults (16–256 px, aspect ratios 0.5/1/2, still 3 per location so the pretrained RPN head
loads) and upsample the 512-pixel chips to 800 pixels. The COCO classifier is replaced by a two-class output
(background, vessel).

**Data and training** (`s03`, `s03b`, `s04`). Training runs in two stages of transfer learning. Stage 1 uses
15,000 chips of the Ai2 Sentinel-2 vessel dataset (Beukema et al., 2023), half of them with ships; its point
labels become 20-pixel boxes. Stage 2 fine-tunes on 300 chips from our own Hormuz scenes, half before and half
after the closure, split by date into 200 training, 40 validation and 60 test chips so that neighbouring
chips of one image never cross splits. Augmentation uses flips and 90° rotations (ships have no preferred
heading) and brightness, contrast and gamma jitter. Both stages use SGD with momentum 0.9, weight decay
10⁻⁴, batches of 8, a linear warm-up then cosine learning rate (0.01 in stage 1 for 6 epochs, 0.003 in stage 2
for 15 epochs) and gradient clipping at norm 10. Stage 1 took about 16 minutes per epoch on an A10G GPU;
stage 2 about 15 seconds.

**Performance index.** Training minimises the Faster R-CNN multi-task loss (RPN objectness and box
regression, classifier cross-entropy and box regression). Evaluation matches a detection to a label if their
centres are within 10 pixels (100 m), because the Ai2 labels are points, and reports average precision (AP),
precision, recall, F1 and the per-chip count error.

**From boxes to barrels.** Detections are kept only on water (NDWI > 0; McFeeters, 1996). Each ship's length
is measured, ships of 150 m or more count as tankers, length is converted to deadweight tonnes and barrels
(7.33 barrels per tonne), and the snapshot is turned into a daily flow and scaled to the average PortWatch AIS level
on 2023–2025 only.

![Figure 3](../Code/input_models/satellite/figures/labels_preview_hormuz.png)

**Figure 3.** Hormuz chips with detector boxes.

## 4. Experimental Setup

**Framing and leakage.** Row t holds what is known at the close of day t; the targets are
log(P(t+h)/P(t)) for h = 1, 5, 20. Scaling statistics come from training rows only (for the supply series,
from the rows where they are observed), are saved with the model and reused at test time. GPR, Google Trends
and AIS enter with realistic publication delays.

**Metrics and tests.** The performance index is the price RMSE in USD/bbl; we also report MAE, MAPE,
directional accuracy (undefined for the random walk, which never predicts a move) and the out-of-sample R²
against the random walk (Campbell & Thompson, 2008). Comparisons fixed in advance use the Diebold-Mariano
test (1995) with a Newey-West variance (Newey & West, 1987), the Clark-West test (2007) for nested models and
the Pesaran-Timmermann test (1992) for direction, with a Holm (1979) correction. Forecasts are averaged over
three seeds.

**Choosing the best model.** The best model was chosen on the 2025 validation year: among the input variants
(base, + satellite, + AIS only, + chart; supply in growth or levels) the DTDNN with satellite supply in levels
scored best. The satellite data starts in 2023, so this choice can only be made on 2025. Because choices made
on one validation year had failed on 2026 before (Section 5.3), we also checked the architecture on rolling
windows: for every year Y from 2019 to 2025, each of 90 candidates trains on origins up to Y − 2, early-stops
on Y − 1 and forecasts Y, with the satellite inputs off (Section 5.4).

**Is 2026 a clean test year?** Not entirely. 2026 was seen during earlier project work, and the decisions to
drop GPR, Google Trends and the interaction features used the observation that their validation gains did
not carry over to 2026. The rolling ranking (2019–2025) never used 2026, so it is the clean evidence for
model selection; we report 2026 as a final check on a real shock rather than as an untouched holdout.

**Implementation.** PyTorch; experiments and detector training on an AWS g5.xlarge instance (NVIDIA A10G).
The main network has only 33,667 weights: one training run takes a few minutes, and the live demo runs on a
laptop CPU.

### 4.1 How the project evolved

The decisions below come from the commit history and pull requests (PR numbers in brackets).

| Date (2026) | Step | Decision and reason |
|---|---|---|
| Nov 14 | Baselines (#5) | Interpolate the negative 2020 price; fix the DM variance with Bartlett weights (the unweighted version made a 0.05% gain look significant, p < 0.001 → p = 0.25); add Clark-West and out-of-sample R². ARIMA and ARIMAX tie the random walk |
| Nov 22 | First full pipeline | LSTM/GRU grid (54 runs), SHAP (Lundberg & Lee, 2017), ablations: no network beat the random walk |
| Nov 25 | New structure (#11) | Three paths: recurrent networks, price charts as input, satellite images of Hormuz |
| Nov 25–29 | Chart CNN (#15), Chronos-2 (#16) | Chart CNN after Ren et al. (2024) and Jiang, Kelly & Xiu (2023); Chronos-2 (Ansari et al., 2025) as an anchor or inputs: neither beats the LSTM or the random walk |
| Nov 30–Dec 2 | Satellite pipeline (#17) | Scenes downloaded and detector trained; AIS validation waited for PortWatch to come back online |
| Dec 2 | Regimes and volatility (#18) | Markov-switching regimes (Hamilton, 1989) add nothing after Holm; volatility is predictable (21–26% explained) but networks only match GARCH (Bollerslev, 1986) and HAR (Corsi, 2009) |
| Dec 2–4 | Simplified main (#24) | Side studies archived in `main_archive`; main keeps only the oil-price model |
| Dec 4 | Chart ablation (#26) | Chart branch adds no skill over 3 seeds: switched off |
| Dec 4–5 | Futures basis, news | A futures-basis ridge has a small 1-day signal that replicates on 1990–1999; news inputs (EIA, FNSPID, FinBERT; Araci, 2019) make networks worse |
| Dec 5 | TDNN + LSTM (#29) | TDNN long memory beats the LSTM on validation; the LSTM + TDNN average is best on 2026 |
| Dec 5 | Stationarity, GPR, Trends, architecture | Growth inputs and target, ±5 sd cap; GPR, Trends and interactions off; one calm validation year is not enough → rolling selection |
| Dec 6 | Rolling selection, gamma memory, NARX | 90 candidates on 2019–2025; gamma memory and forget-gate bias worse; ensemble +0.1%; not merged (branch `Ingri_archive`) |
| Dec 6–7 | Input comparisons (#33, #35) | Satellite vs AIS vs chart, LSTM vs TDNN, supply in growth vs levels: no version beats the random walk reliably |
| Dec 7 | Futures-curve Kalman model | Curve states as inputs make RMSE worse (+4.2%) |
| Dec 8 | Final model (#36), demo (#37) | DTDNN + satellite supply in levels, chosen on 2025 validation; ship counter and forecast time machine |

### 4.2 Experiments to improve the performance index

**Table 2.** Experiments on the forecasting network (each changes one thing).

| # | Experiment | Result | Decision |
|---|---|---|---|
| 1 | Growth vs levels | Levels target 57–243% worse; levels model 78% worse on validation (4.80 vs 2.69), 22% worse on test | Growth |
| 2 | DTDNN vs 2-layer LSTM long memory | 20-day validation RMSE 3.67 vs 4.14 (DM Holm p = 0.017), half the weights | DTDNN |
| 3 | Chart branch | +180,832 weights; validation 2.87 vs 2.82, test 8.72 vs 8.67 | Off |
| 4 | Satellite vs AIS-only supply | Satellite best on validation at 20 days (CW p = 0.03, Holm p = 0.26) | Satellite, in levels |
| 5 | GPR index, 1–10 day delays (126 runs) | Up to −5% on validation, no gain on 2026 | Off |
| 6 | Google Trends, 8 series, 5 delays | No consistent gain | Off |
| 7 | Interactions, deeper networks (108 runs) | Only deeper networks avoid hurting 2026 | Off |
| 8 | Gamma memory (de Vries & Principe, 1992) | Worse in 15 of 18 networks (median +3.1%) | Off |
| 9 | LSTM forget-gate bias 1 (Gers et al., 2000) | LSTMs +1.5% worse, TDNNs unchanged | Off |
| 10 | Top-5 forecast combination | −0.1% against the best single network | Not used |
| 11 | NARX feedback, AdamW (Loshchilov & Hutter, 2019) grid | Implemented, not run | — |

## 5. Results

### 5.1 Training

![Figure 4](../Code/results/training_curves.png)

**Figure 4.** Training and validation loss (left) and validation RMSE in USD/bbl (right) per epoch.

The validation RMSE is best at epoch 5 (1.28 / 2.94 / 3.75 USD/bbl at 1 / 5 / 20 days, mean 2.66 against
2.83 for the random walk), and early stopping ends training at epoch 25. That the best epoch comes so early,
while the training loss keeps falling, shows how little signal there is to fit: after a few epochs the
network starts to learn noise. The same happens in every variant we trained.

### 5.2 The best model on 2025 and 2026

**Table 3.** Best model (DTDNN + satellite supply in levels), averaged over 3 seeds.
`results/input_ablation_tdnn_supplylevel/summary.md`

| Split | h | n | RMSE | Random walk | MAE | Directional accuracy | Seed SD of RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation 2025 | 1 | 260 | 1.28 | 1.29 | 0.92 | 51.2% | 0.01 |
| Validation 2025 | 5 | 256 | 2.99 | 3.03 | 2.13 | 59.6% | 0.02 |
| Validation 2025 | 20 | 241 | 3.67 | 4.16 | 2.81 | 73.9% | 0.21 |
| Test 2026 | 1 | 237 | 3.62 | 3.62 | 2.47 | 46.2% | 0.00 |
| Test 2026 | 5 | 233 | 7.50 | 7.47 | 5.83 | 49.4% | 0.29 |
| Test 2026 | 20 | 218 | 15.33 | 15.13 | 12.59 | 35.3% | 0.70 |

On 2026 the best model is level with the random walk at 1 and 5 days and 1.3% worse at 20 days. A single seed
(`Code/results/test_metrics.csv`) is 7% worse at 20 days (16.13), which shows how much one run can vary:
the seed standard deviation at 20 days is 0.70 USD/bbl. Directional accuracy is at or below a coin flip.
On the 2025 validation year the same network was 22% better than the random walk at 20 days in R² terms
(RMSE 3.67 vs 4.16). The gap is explained by the shock: after 28 February the supply inputs fell far below
anything the network saw in training (AIS flow from 16–21 to about 3 million barrels/day), so the network
had to extrapolate.

![Figure 5](../Code/results/test_forecast.png)

**Figure 5.** Forecasts and actual WTI price through 2026 at 1, 5 and 20 days.

### 5.3 Experiment: one validation year is not enough

**Table 4.** Mean RMSE over horizons on validation 2025 and test 2026.

| Network | Validation 2025 | Test 2026 |
|---|---:|---:|
| Best on validation: DTDNN, inputs in levels, growth target | 2.557 | 9.515 |
| Average of an LSTM and a TDNN forecast | 2.718 | 8.620 |
| LSTM, inputs in levels, growth target | 2.673 | 8.697 |
| Random walk | 2.826 | 8.742 |

The network that was best on the calm 2025 validation year (9.5% better than the random walk) was 9% worse
on 2026, while two networks that looked worse on validation beat the random walk on 2026. Figures 6 and 7
show the same pattern for the individual experiments: gains on 2025 rarely carry over. This is why we added
the rolling-window check of Section 5.4.

![Figure 6](../Code/results/experiments/rmse_vs_rw.png)

**Figure 6.** LSTM vs DTDNN long memory against the random walk, validation and test.

![Figure 7](../Code/results/gpr_experiments/lag_grid.png)

**Figure 7.** Geopolitical Risk index by publication delay: validation gains do not repeat on 2026.
(Google Trends: `../Code/results/trends_experiments/lag_grid.png`; chart ablation:
`../Code/results/chart_ablation/rmse_vs_rw.png`; levels vs growth:
`../Code/results/transform_experiments/rmse_vs_growth.png`.)

### 5.4 Experiment: rolling-window check, 2019–2025

**Table 5.** The top rolling candidates of 90, mean RMSE over the seven rolling years and three horizons.

| Rolling candidate | Rolling mean RMSE | vs random walk | Years better than RW |
|---|---:|---:|---:|
| Forecast combination of the top 5 TDNNs | 3.890 | −0.8% | |
| DTDNN with interaction layer (`supply_level_layer_tdnn`) | 3.894 | −0.6% | 6 of 7 |
| Same with forget-gate bias 1 (`growth_layer_tdnn__fgate1`) | 3.894 | −0.5% | 4 of 7 |
| Random walk | 3.920 | | |

Nine of the top ten networks and all of the top five are DTDNNs, which supports the best model's
architecture, and networks with inputs in levels and a
plain TDNN come last (up to 16% worse than the random walk). The RMSE scale differs from Tables 3 and 4 because
it grows with each year's price level and volatility: about 2.8 on 2025, 3.9 on average over 2019–2025 and
8.7 on 2026.

**Why the best model is not a rolling candidate.** The best model was fixed on the 2025 validation year
(PR #36). The two best rolling candidates differ from it only in the fusion layer (an interaction layer instead of
concatenation), and none of them beats the random walk by more than the ±1% noise between runs, so they gave no
reason to change it. As a check, we trained the top five rolling candidates once more on the usual split and
scored them on 2026:

**Table 5b.** 2026 check of the top five rolling candidates.

| Network (2026, usual split, 3 seeds) | Mean RMSE | vs random walk | RMSE at h = 20 |
|---|---:|---:|---:|
| **Best model** (DTDNN + satellite in levels) | **8.817** | **+0.9%** | **15.33** |
| Rolling candidate `in_level_deep_tdnn` | 8.702 | −0.5% | 15.04 |
| Rolling candidate `in_level_deep_tdnn__fgate1` | 8.721 | −0.2% | 15.09 |
| Rolling candidate `growth_layer_tdnn__fgate1` | 8.744 | +0.0% | 15.15 |
| Rolling candidate `growth_layer_tdnn` | 8.750 | +0.1% | 15.21 |
| Rolling candidate `supply_level_layer_tdnn` | 8.961 | +2.5% | 15.77 |
| Top-5 forecast combination | 8.716 | −0.3% | 15.09 |
| Random walk | 8.742 | | 15.13 |

On 2026 every rolling candidate lies between 0.5% better and 2.5% worse than the random walk, and their
combination is 0.3% better; the best model is 0.9% worse. These differences are within the noise between
training runs (the best model's seed standard deviation at 20 days alone is 0.70 USD/bbl), so the check gives
no reason to replace the best model. Picking the candidate that happens to do best on 2026 would turn the test
year into a second validation year. (`results/rolling_select/summary.md`)

### 5.5 The satellite input

![Figure 8](../Code/input_models/satellite/figures/supply_series.png)

**Figure 8.** Satellite and AIS supply series, 2023–2026. The closure on 28 February 2026 is clearly
visible.

![Figure 9](../Code/input_models/satellite/figures/satellite_vs_ais_flow.png)
![Figure 9b](../Code/input_models/satellite/figures/calibration_scatter.png)

**Figure 9.** Satellite flow against AIS flow over time (top) and weekly satellite tonnage against AIS on
2023–2025 (blue) and after the closure (red) (bottom). The weekly points scatter with no relationship
(r = −0.13); only the post-closure level drop is shared.

**Table 6.** Detector accuracy (centre distance ≤ 100 m, score ≥ 0.5).

| Stage | Evaluated on | AP | Precision | Recall | F1 | Count error per chip |
|---|---|---:|---:|---:|---:|---:|
| COCO → Ai2 | 2,000 Ai2 validation chips (hand labels) | 0.82 | 0.55 | 0.90 | 0.68 | +0.12 |
| Ai2 → Hormuz | 40 Hormuz validation chips (pre-annotations) | 0.92 | 0.66 | 0.94 | 0.77 | +0.83 |
| Ai2 → Hormuz | 60 Hormuz test chips (pre-annotations) | 0.88 | 0.64 | 0.94 | 0.76 | +1.20 |

**Caveat on the Hormuz labels.** The Hormuz chips were exported with the stage-1 detector's boxes as
pre-annotations, to be corrected by hand. They were not corrected: all 300 label files still hold exactly the
pre-annotated boxes. The Hormuz scores therefore measure how consistently the fine-tuned detector reproduces
the stage-1 detector, not its accuracy against ground truth. The ground-truth evidence is the Ai2 score
(AP 0.82 on hand-labelled chips from around the world).

**Caveat on the AIS calibration.** The calibration only rescales the average level of the satellite flow
to AIS (k = 0.64 per day, a ratio of means). Week by week the two series are uncorrelated: r = −0.13 over
132 weeks of 2023–2025 and −0.02 in 2026, and the least-squares fit in Figure 9 has a negative R² (−9.4).
The satellite series does capture the closure as a level shift (18.4 → 9.8 million barrels/day, against
18.2 → 3.0 for AIS), but it does not measure week-to-week traffic. Sentinel-2 sees the strait only every few
days and only when it is cloud-free, so each value is a snapshot of a handful of ships.

Two further weaknesses show in the data: the detector over-counts (about +1.2 ships per Hormuz test chip,
a level bias that the AIS calibration removes), and the image series has outliers in normal years of up to
62 million barrels/day, where AIS never exceeds 27. As a forecasting input, the satellite series improved
the 20-day validation RMSE (3.67 vs 3.86 without it), but not significantly after the Holm correction, and
the input comparisons (PR #33) found that the image series add little beyond the AIS column.

## 6. Summary and Conclusions

Our best model, a DTDNN long memory and an LSTM short memory with satellite supply data, is 22% better than
the random walk at 20 days on the 2025 validation year (R²), and level with it at 1 and 5 days on the 2026
Hormuz shock and 1.3% worse at 20 days. The experiments around it, on seven walk-forward years, support the
DTDNN architecture, but no candidate beat the random walk by more than 0.6–0.8% on average.

What we learned:

* **Daily oil-price growth is close to unpredictable.** Every gain we found over the random walk is about
  the size of the seed-to-seed noise. A side study showed that volatility, unlike the price, is predictable.
* **Architecture matters more than extra inputs.** The DTDNN beats the LSTM as long memory with half the
  weights, and it dominates the rolling ranking; none of the extra inputs (charts, GPR, Trends, news, futures
  curve) helped.
* **Satellite data sees the shock, not the weekly traffic.** The 2026 closure is clearly visible from space
  as a drop in level, but week by week the satellite flow is uncorrelated with AIS, and three years of
  history are too short for it to add forecasting skill.
* **One validation year is a weak guide.** Choices made on the calm 2025 year repeatedly failed on 2026;
  rolling windows and several seeds give a fairer picture of an architecture.
* **Evaluation details matter.** A floored negative price and an unweighted Diebold-Mariano variance both
  produced misleading results before they were fixed.

**Limitations.** The test year is dominated by one shock and is not an untouched holdout; the satellite
series starts in 2023 and is off in the rolling years; the Hormuz labels are unverified pre-annotations and
the detector over-counts; optical images miss cloudy days; ship type is inferred from length only.

**Future work.** Hand-correct the Hormuz labels and re-score the detector; use Sentinel-1 radar, which sees
through clouds; extend to more chokepoints and terminals to lengthen the supply history; run the NARX
feedback and regularization grid; retrain on a rolling basis through 2026; and forecast volatility
alongside the price.

## 7. References

1. Hagan, M. T., & Jafari, A. *Neural Network Design: Deep Learning* (draft, 2026). https://github.com/NNDesignDeepLearning/NNDesignDeepLearning
2. Alquist, R., Kilian, L., & Vigfusson, R. J. (2013). Forecasting the price of oil. In G. Elliott & A. Timmermann (Eds.), *Handbook of Economic Forecasting* (Vol. 2, pp. 427–507). Elsevier.
3. Ansari, A. F., et al. (2025). Chronos-2: From univariate to universal forecasting. arXiv:2510.15821.
4. Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
5. Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to deployment and impact. arXiv:2312.03207.
6. Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
7. Caldara, D., & Iacoviello, M. (2022). Measuring geopolitical risk. *American Economic Review*, 112(4), 1194–1225.
8. Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509–1531.
9. Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.
10. Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
11. de Vries, B., & Principe, J. C. (1992). The gamma model: A new neural model for temporal processing. *Neural Networks*, 5(4), 565–576.
12. Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.
13. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
14. Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25–36.
15. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.
16. Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.
17. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
18. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
19. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
20. Jiang, J., Kelly, B., & Xiu, D. (2023). (Re-)Imag(in)ing price trends. *Journal of Finance*, 78(6), 3193–3249.
21. Kilian, L. (2009). Not all oil price shocks are alike: Disentangling demand and supply shocks in the crude oil market. *American Economic Review*, 99(3), 1053–1069.
22. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
23. Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV*.
24. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). Feature pyramid networks for object detection. *CVPR*.
25. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
26. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
27. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.
28. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
29. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
30. Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461–465.
31. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*.
32. Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend from the perspective of images. *Journal of Forecasting*, 43(7), 2809–2821.
33. van den Oord, A., et al. (2016). WaveNet: A generative model for raw audio. arXiv:1609.03499.
34. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989). Phoneme recognition using time-delay neural networks. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 37(3), 328–339.
35. IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org

**Data:** FRED (Federal Reserve Bank of St. Louis); Yahoo Finance via `yfinance`; Google Trends; Copernicus
Sentinel-2 (ESA) via Element 84 Earth Search on AWS Open Data; Ai2 Sentinel-2 vessel dataset.
**Code we built on:** torchvision Faster R-CNN (https://github.com/pytorch/vision); Ai2 `rslearn_projects`
(https://github.com/allenai/rslearn_projects); torchgeo (https://github.com/microsoft/torchgeo).

## 8. Appendix — Code Listings

The full code is in the repository: `Code/main_model/` (model.py, data.py, train.py, test.py,
rolling_select.py), `Code/input_models/satellite/` (s01–s07, hormuz/detector.py) and `Code/data_collection/`.
Key listings: `model.py` (the dual-memory network), `train.py` (the training loop) and `detector.py`
(the ship detector).
