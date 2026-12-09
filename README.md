# Forecasting Crude Oil Prices with a Dual-Memory Network and Satellite Data

Deep Learning and Fundamentals of AI · Final Project · Group 4<br>
**Members:** Ingri Katherine Quevedo Rocha · Aditi Shukla · Aidan Carlisle · Constantine Zhang

> **In one sentence:** we count oil tankers crossing the Strait of Hormuz from space with our own
> ship detector, combine that supply signal with 250 days of market data in a dual-memory network
> (TDNN + LSTM), and forecast the WTI crude oil price 1 day, 1 week and 1 month ahead, then show
> both models live in an interactive Streamlit presentation.

**Our best model** is the dual-memory network described in [The main model](#the-main-model): a DTDNN
long memory over 250 days of market data and an LSTM short memory over 20 days of WTI growth and Hormuz
satellite supply (in levels), chosen on the 2025 validation year (`Code/config.yaml`). Everything else in this
repository is an experiment that led to it or tested an alternative.

**Results at a glance (best model):** on the 2025 validation year it is 22% better than the random walk at 20
days in R² (RMSE 3.67 vs 4.16). On the 2026 Strait of Hormuz shock, averaged over 3 seeds, it is level with the
random walk at 1 and 5 days and 1.3% worse at 20 days. Daily oil-price growth is close to unpredictable: in the
experiments, no network beat the random walk by more than about 1% across 2019–2025.

## Highlights

* **Two deep learning models we built and trained ourselves:** a **Faster R-CNN ship detector**
  (AP 0.82 on hand-labelled Ai2 Sentinel-2 chips) and a **dual-memory forecasting network** (DTDNN + LSTM).
  See [The main model](#the-main-model) and [Input model](#input-model-the-hormuz-ship-detector).
* **The DTDNN is our best long-memory architecture:** on validation it has a lower 20-day RMSE than a
  2-layer LSTM (3.67 vs 4.14) with half the weights, and 9 of the top 10 networks in the rolling selection
  are TDNNs. See [Training decisions](#training-decisions).
* **A new data source:** a daily oil-supply series for the Strait of Hormuz, built from 2023–2026
  Sentinel-2 images and scaled to IMF PortWatch AIS ship tracking; it captures the 2026 closure, though not
  the week-to-week traffic.
* **Leak-free evaluation:** split by forecast date, training-set normalization only, modelled
  publication delays, an architecture check on seven walk-forward years, and 3–6 seeds per network.
* **A stress test on a real shock:** the 2026 test year contains the closure of the Strait of Hormuz
  (AIS flow fell from 16–21 to ~3 million barrels/day), a regime never seen in training.
* **Every decision is documented:** 12 experiment and model-selection scripts, 21 result folders (19 with a
  written `summary.md`) and one `config.yaml` that holds every setting.

## Goal

Forecast the WTI crude oil price **1 day, 1 week (5 days) and 1 month (20 days) ahead** with a
single neural network, and improve it with the techniques from class: forward pass,
backpropagation and gradient descent, judged by one performance index (price RMSE in USD/bbl).
Every forecast is compared with the hardest simple benchmark in finance, the **random walk**
(tomorrow's price = today's price).

Terminology and notation follow Hagan & Jafari, *Neural Network Design: Deep Learning*
(tapped delay line, focused/distributed time-delay network, gamma memory, NARX, performance
index, early stopping, regularization). The DTDNN, LSTM and early stopping are in the final model; gamma
memory was tested and switched off, and NARX feedback was implemented but not run
(see [Extensions](#extensions-that-did-not-improve-the-model)).

## The main model

```
 Long memory    250 days, daily growth of WTI + 12 FRED/Yahoo drivers ─► DTDNN (7 layers) ─► e_long  ─┐
 Short memory    20 days, WTI growth + Hormuz satellite supply ────────► LSTM (1 layer)  ─► a_short ─┼─► fusion MLP ─► 3 growth forecasts
 (tested, off)  latest 20-day WTI chart image ────────────────────────► CNN encoder                  │     (h = 1, 5, 20)
 (tested, off)  1,000 days of the long-memory inputs ─────────────────► gamma memory ───────────────┘     P̂(t+h) = P(t)·exp(ĝ)
```

### Architecture (`main_model/model.py`)

* **Long memory: distributed time-delay neural network (DTDNN), our best-performing architecture.** A
  tapped delay line sits between every layer, implemented as dilated 1-D convolutions (32 channels,
  kernel 3, dilations 1, 2, 4, …, 64), so the last layer reaches 255 days, the whole 250-day window. The
  exponentially growing dilations cover a full trading year with only 7 layers and 22,016 weights (33,667 for
  the whole network). A dense
  layer turns the last time step into a 64-neuron output e_long. Inputs are WTI and 12 market drivers:
  Brent, two dollar indices, Treasury yields (2y, 10y), the fed funds rate, breakeven inflation, gold,
  S&P 500, VIX, natural gas and energy stocks (XLE).
* **Short memory: LSTM** (1 layer, 32 hidden units, 20 days). Inputs are WTI's recent growth and the oil
  supply through the Strait of Hormuz: the satellite flow (million barrels/day), the barrels waiting at
  anchor, the number of tanker-size ships, the days since the last satellite pass, the PortWatch AIS flow,
  and a 0/1 flag that says whether a satellite observation exists (it is 0 before 2023).
* **Fusion layer:** the two branch outputs are concatenated and passed through a one-hidden-layer MLP
  (64 neurons, dropout 0.2) with **three output neurons**, one growth forecast per horizon. Each is converted
  back to a price with the last observed price P(t).
* **Chart embedding (built, tested, switched off):** each 20-day window of WTI futures OHLCV drawn as a
  32 × 60 image (Ren et al., 2024) and encoded by a CNN. The ablation showed no gain (decision 4), so we
  kept the leaner network.

### Data and data loader (`main_model/data.py`)

* **Samples:** row t holds what is known at the close of day t (the forecast origin). The target for
  horizon h is the log growth g = log(P(t+h)/P(t)), standardised with the training mean and standard
  deviation.
* **Split by forecast date:** training set 2006–2024, validation set 2025 (early stopping), test set 2026
  (the Strait of Hormuz shock). A target whose date falls in a later block is masked, so no training
  target lies in validation or test.
* **Transforms:** prices and indices enter as daily log growth, interest rates and breakeven inflation as
  daily differences (a log growth of a rate near zero explodes). The 20 April 2020 negative WTI settlement
  is interpolated. AIS data enter with a 3-day publication delay.
* **Normalization:** every input is standardised with training-set statistics and capped at ±5 sd
  (decision 2). The supply columns are standardised on the days with a satellite observation only, and
  the 0/1 flag is left as it is.
* **Loader:** `WindowDataset` cuts the 250-day and 20-day windows ending at each origin on the fly (no
  copies in memory). Training minibatches of 64 are shuffled; validation is scored in batches of 256.

### Performance index

* **Training loss:** mean squared error of the standardised growth over the three horizons, with masked
  targets left out.
* **Model selection and reporting:** price RMSE in USD/bbl, averaged over the three horizons, after
  converting the growth forecasts back to prices. The best epoch is chosen on this index on the
  validation year.

### Training algorithm (`main_model/train.py`)

* Backpropagation (through time for the LSTM) with **Adam**, learning rate 1e-3, L2 regularization 1e-5,
  minibatches of 64.
* **Gradient clipping at norm 1** (Pascanu et al., 2013), because crash days can produce exploding
  gradients in recurrent networks.
* **Early stopping:** at most 200 epochs; training stops after 20 epochs without a better validation RMSE
  and keeps the best epoch. The current model stopped at epoch 25 and kept epoch 5 (validation RMSE
  2.66 USD/bbl).
* All branches are trained together, end to end. Every run is seeded (`seed: 42`).

## Input model: the Hormuz ship detector

A 7-step pipeline in `Code/input_models/satellite/` turns raw satellite images into a model input:

1. Search the scenes on the Element 84 STAC API.
2. Download the Sentinel-2 scenes.
3. Prepare the labels: the Ai2 vessel dataset plus our own Hormuz chips.
4. Train the detector.
5. Run it on every scene.
6. Build the supply series: ship lengths → tanker class → tonnes → barrels.
7. Calibrate against PortWatch AIS and export.

| Stage | Training data | Val AP | Test AP | Recall | F1 |
|-------|---------------|-------:|--------:|-------:|---:|
| Faster R-CNN, COCO → Ai2 vessels | 15,000 Sentinel-2 chips | 0.82 | — | 0.90 | 0.68 |
| **Fine-tuned on Hormuz** (`weights/hormuz_ft/best.pt`) | Hormuz Sentinel-2 chips | **0.92** | **0.88** | **0.94** | **0.76** |

Stage 1 is scored on Ai2 validation chips from around the world (Ai2 has no test split). Stage 2 is
scored on Hormuz chips. The two validation APs come from different chip sets, so they show how well each
model does on its own data, not a before/after gain on Hormuz.

**Caveat on the Hormuz labels:** the Hormuz chips were exported with the stage-1 detector's boxes as
pre-annotations to be corrected by hand, and they were not corrected (all 300 label files still hold exactly
the pre-annotated boxes). The Hormuz scores therefore measure how consistently the fine-tuned detector
reproduces the stage-1 detector, not accuracy against ground truth. The ground-truth evidence is the Ai2 score
(hand-labelled chips).

**Caveat on the AIS calibration** (`Data/satellite/series/calibration.json`): the calibration only rescales
the average level (k = 0.64/day, ratio of means). Week by week, the satellite flow and AIS are uncorrelated:
r = −0.13 over 132 weeks of 2023–2025 and −0.02 in 2026. The satellite series does capture the closure as a
level drop (18.4 → 9.8 million barrels/day, against 18.2 → 3.0 for AIS), but not week-to-week traffic.

### Detector architecture (`hormuz/detector.py`)

* **Network:** torchvision Faster R-CNN v2 (`fasterrcnn_resnet50_fpn_v2`). It has a ResNet-50 backbone with a
  feature pyramid network (FPN), a region proposal network (RPN) and an RoI box head. The whole detector starts
  from COCO weights, and all 5 backbone stages are trainable.
* **Small-object changes:** ships are only 1–35 px long at 10 m resolution, so the anchors are smaller than
  torchvision's defaults: one size per FPN level, 16 / 32 / 64 / 128 / 256 px, with aspect ratios 0.5 / 1 / 2.
  That keeps 3 anchors per location, so the pretrained RPN head weights still load. The 512 × 512 chips are
  also upsampled to 800 px before the backbone.
* **Output layer:** the COCO classifier (91 classes) is replaced by a 2-class predictor (background + vessel),
  with up to 300 detections per image.
* **Backbone ablation** (`--backbone`): `coco` (used), `imagenet` (only the backbone pretrained),
  `ssl4eo` (ResNet-50 pretrained on Sentinel-2 RGB with MoCo, via torchgeo, normalized with our own
  channel statistics) and `scratch` (no pretraining, the control).

### Detector data and data loader

* **Images:** Sentinel-2 L2A red / green / blue at 10 m, with reflectance 0–0.25 mapped to 0–255. They are cut
  into 512 × 512 8-bit PNG chips. Labels are YOLO text files (`class cx cy w h`), which `ChipDataset` turns
  into pixel boxes in xyxy format. Inside the model, inputs are normalized with the ImageNet mean and
  standard deviation.
* **Stage 1, Ai2 vessels** (`s03_prepare_labels.py ai2`): the Ai2 Sentinel-2 dataset has about 43k patches
  and 37k ship labels. The labels are points, so each becomes a 20 px square box. Most chips are empty sea,
  so the 15,000 training chips are sampled with half of them containing ships (`--pos-frac 0.5`).
  Validation uses a fixed random subset of 2,000 chips.
* **Stage 2, Hormuz** (`s03b_hormuz_chips.py`): 300 chips from our own scenes, half before and half after the
  28 February 2026 closure, centred on likely ships. They are **split by date**, so all chips from one
  image go to the same split and neighbouring chips cannot leak between splits. That gives 200 train,
  40 validation (79 ships) and 60 test (155 ships).
* **Augmentation (training only):** each with probability 0.5, a horizontal flip, a vertical flip and a
  90° rotation. These come free because ships have no preferred heading in a nadir image. Every chip also
  gets contrast × U(0.8, 1.25), brightness ± 0.05 and gamma U(0.8, 1.25), to cover sun angle and haze.
  30% of chips also get Gaussian noise (σ = 0.01).
* **Loader:** minibatches of 8, shuffled, `drop_last`, 4 workers. Each worker has its own random generator,
  so workers do not repeat the same augmentations. A list collate handles the different number of boxes
  per chip.

### Detector performance index

* **Training:** the standard Faster R-CNN multi-task loss, which is the sum of four terms:
  * RPN objectness (binary cross-entropy);
  * RPN box regression (smooth L1);
  * box-head classification (cross-entropy);
  * box-head regression (smooth L1).

  In stage 2 the total fell from 0.146 to 0.076 over the 15 epochs (`weights/hormuz_ft/history.csv`).
* **Evaluation:** a detection is correct if its centre is within **10 px (100 m)** of an unmatched label.
  Matching is greedy, highest score first. We match on centre distance rather than IoU because the Ai2
  labels are points with no real box size. We report:
  * all-point interpolated average precision (AP);
  * precision, recall and F1 at score 0.5;
  * the per-chip **count error**, because the supply series is built from counts.

  On the Hormuz test chips the detector over-counts by about 1.2 ships per chip (precision 0.64, recall 0.94).
  Step 7 corrects this level bias by calibrating against PortWatch AIS.

### Detector training algorithm (`s04_train_detector.py`)

| | Stage 1: COCO → Ai2 | Stage 2: Ai2 → Hormuz |
|-|---------------------|-----------------------|
| Start | COCO weights | stage-1 `best.pt` |
| Training chips | 15,000 | 200 |
| Epochs | 6 | 15 |
| Learning rate | 0.01 | 0.003 |
| Best epoch (val AP) | 6 | 15 |

* **Both stages:** SGD with momentum 0.9 and weight decay 1e-4, minibatches of 8, and gradient clipping at
  norm 10. The learning rate warms up linearly over min(500, 10% of the steps) and then follows a cosine
  decay. Training uses mixed precision on the GPU, where a stage-2 epoch takes about 15 s.
* **Model selection:** the checkpoint with the best validation AP is kept. The test split is scored only once,
  with that checkpoint. In both stages the best epoch was the last one, so longer training might still help.
* **Inference on whole scenes** (`s05_detect_scenes.py`): a sliding window of 512 px with stride 448, keeping
  detections with score ≥ 0.5. Tiles with no visible water are skipped, and overlaps between windows are
  merged with NMS at IoU 0.3. A detection is kept only if its centre is on water (NDWI > 0).

## Training decisions

Each decision below comes from a controlled experiment and points to the script and the result folder
that hold the evidence.

| # | Decision | Evidence | Script / results |
|---|----------|----------|------------------|
| 1 | **Model the daily log growth, not the price level.** Forecast P̂(t+h) = P(t)·exp(ĝ). | The price level is close to a unit root (ADF −3.03, p = 0.032); the log growth is clearly stationary (ADF −11.5). The levels model was 22% worse on test (RMSE 10.69 vs 8.78). | `stationarity.py`, `transform_experiments.py` → `results/stationarity/`, `results/transform_experiments/` |
| 2 | **Normalize with training-set statistics and cap inputs at ±5 sd.** | Crash days (20 April 2020: −17 sd) saturate the transfer functions and produce exploding gradients. The target is not capped. | `data.py` (`data.input_clip`) |
| 3 | **Long memory is a DTDNN, not a 2-layer LSTM.** | Validation 2025, 20 days: RMSE 3.67 vs 4.14 with half the weights (33,667 vs 65,155). 9 of the top 10 rolling networks are TDNNs. | `experiments.py` → `results/experiments/`; `results/rolling_select/` |
| 4 | **Chart branch off.** | 180,832 extra weights and a higher RMSE on validation (2.87 vs 2.82) and test (8.72 vs 8.67). | `chart_ablation.py` → `results/chart_ablation/` |
| 5 | **Geopolitical Risk index and Google Trends kept off.** | With realistic publication delays, some delays lower the 2025 RMSE by up to 5%, but none of those gains carry over to 2026. | `gpr_experiments.py`, `trends_experiments.py` → `results/gpr_experiments/`, `results/trends_experiments/` |
| 6 | **Adam, gradient clipping at norm 1, early stopping on price RMSE.** | See [Training algorithm](#training-algorithm-main_modeltrainpy). | `train.py` |
| 7 | **Choose the best model on the 2025 validation year; check the architecture on rolling windows.** | Among the input variants (base, + satellite, + AIS only, + chart; supply in growth or levels), the DTDNN with satellite supply in levels has the best 2025 validation score. The satellite data starts in 2023, so this choice can only be made on 2025. Because one validation year misled us before (GPR, Trends, interaction features), the architecture was also checked on seven walk-forward years (2019–2025): 9 of the top 10 of 90 candidates are DTDNNs. | `input_ablation.py` → `results/input_ablation_tdnn_supplylevel/`; `rolling_select.py` → `results/rolling_select/` |
| 8 | **Use several seeds, and significance tests where the comparison was fixed in advance.** | Forecasts are averaged over 3–6 seeds and the seed spread is reported. The input ablations use Diebold-Mariano, Clark-West and Pesaran-Timmermann tests with a Holm correction; the rolling ranking compares mean RMSE. | `significance.py`, `input_ablation.py`, `rolling_test.py` |

## Results of the best model

DTDNN long memory + LSTM short memory with satellite supply in levels (`config.yaml`), forecasts averaged over
3 seeds (`results/input_ablation_tdnn_supplylevel/summary.md`). Price RMSE in USD/bbl; random walk = the
no-change forecast P̂(t+h) = P(t), famously hard to beat for oil prices.

| | h = 1 | h = 5 | h = 20 |
|-|------:|------:|-------:|
| **Validation 2025**, best model | **1.28** | **2.99** | **3.67** |
| Validation 2025, random walk | 1.29 | 3.03 | 4.16 |
| **Test 2026** (Hormuz shock), best model | **3.62** | **7.50** | **15.33** |
| Test 2026, random walk | 3.62 | 7.47 | 15.13 |
| Test 2026, seed SD of the best model | 0.00 | 0.29 | 0.70 |

On validation the best model is 22% better than the random walk at 20 days in R² (RMSE 3.67 vs 4.16). On the
2026 Hormuz shock it is level with the random walk at 1 and 5 days and 1.3% worse at 20 days, in a year where
the supply inputs fell far outside anything seen in training (AIS flow from 16–21 to about 3 million
barrels/day). One run varies a lot: the single seed saved by `main_model/train.py` + `test.py`
(`results/test_metrics.csv`, used by the live demo) scores 3.62 / 7.39 / 16.13 (7% worse than the random walk at 20 days). Figures:
`results/training_curves.png`, `results/test_forecast.png`.

## Experiments

Everything in this section is an experiment that led to the best model or tested an alternative to it.
RMSE in USD/bbl grows with the price level and the volatility of each year, so compare networks within a
column, not across tables: about 2.8 on the calm 2025 validation year, 3.9 on average over 2019–2025, and 8.7
on the 2026 shock.

**Single validation year (2025) and the 2026 test set.** We compared three input/target setups (growth;
growth with satellite supply in levels; inputs in levels with growth target) for the LSTM, the DTDNN and
their average. We also tried interaction features (every driver × WTI), an interaction layer (long × short
branch) and deeper networks (`arch_experiments.py`, `combo_experiments.py`):

| Network (mean RMSE) | Validation 2025 | Test 2026 |
|---------------------|----------------:|----------:|
| Best on validation: DTDNN, inputs in levels, growth target | **2.557** | 9.515 |
| Average of an LSTM and a TDNN forecast (Constantine Zhang) | 2.718 | **8.620** |
| LSTM, inputs in levels, growth target | 2.673 | 8.697 |
| Random walk | 2.826 | 8.742 |

On validation, the best DTDNN here is 9.5% better than the random walk, but on 2026 it is 9% worse. On the
2026 shock year the LSTM + TDNN average beats the random walk by 1.4% and the LSTM by 0.5%. The gap between
the two columns taught us that one validation year is a weak guide, which is why we added a rolling-window
check.

**Rolling-window check (2019–2025).** For each year Y we train up to Y−2, use Y−1 for early stopping,
forecast Y, and run 3 seeds. The satellite inputs start in 2023, so they are off in the rolling years. That
gives **90 candidate networks**: 36 base architectures, 36 with an LSTM forget-gate bias of 1 (Gers et al.,
2000) and 18 with a gamma-memory branch.

| Rolling candidate | Rolling mean RMSE | vs random walk | Years better than the random walk |
|-|------------------:|---------------:|----------------------------------:|
| Forecast combination of the top 5 TDNNs (equal weights) | 3.890 | −0.8% | |
| DTDNN with interaction layer (`supply_level_layer_tdnn`) | 3.894 | −0.6% | 6 of 7 |
| Same with LSTM forget-gate bias 1 (`growth_layer_tdnn__fgate1`) | 3.894 | −0.5% | 4 of 7 |
| Random walk | 3.920 | | |

**The DTDNN dominates the ranking:** 9 of the top 10 networks and all of the top 5 are DTDNNs, which supports
the best model's architecture. The two best candidates tie on mean RMSE and differ from the best model only in
the fusion layer (an interaction layer instead of concatenation). None of them beats the random walk by more
than the ±1% noise between runs, so we kept the best model chosen on validation. The ranking used only
2019–2025; 2026 played no part in it.

**2026 check of the rolling candidates** (`rolling_select.py --final`): the top five were trained once more
on the usual split (satellite inputs on) and scored on 2026.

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

### Extensions that did not improve the model

These were developed on branch `Ingri_archive` and not merged into `main`. They were ranked with the same
2019–2025 rolling selection as above; the full 90-network table is in `results/rolling_select/summary.md`.

| Extension | Result on the rolling years | Status |
|-----------|-----------------------------|--------|
| **Gamma memory** (de Vries & Principe, 1992): a tapped gamma memory line on the long-memory inputs, a(t) = (1 − μ)·a(t−1) + μ·a_prev(t−1), with μ learnable per input (mean depth of tap k = k/μ days; 8 taps, 1,000 days), as an extra branch beside the TDNN / LSTM | **Worse in 15 of 18 networks** (median +3.1% RMSE). At the normal learning rate μ barely moved, because early stopping ends training after 2–8 epochs; it stayed worse even with μ learning at 30 × the learning rate without weight decay (`model.gamma.mu_lr_mult`). | `model.gamma.enabled: false` |
| **LSTM forget-gate bias of 1** (Gers et al., 2000) | Made LSTMs worse (median +1.5%), no difference for TDNNs. | `model.lstm_forget_bias: null` |
| **Forecast combination of the top 5** (equal weights and inverse-RMSE weights) | 3.890 vs 3.894 for the best single candidate: only −0.1%. The top 5 are really 2 distinct networks, because without satellite data in the rolling years `supply_level` is identical to `growth`. | not used |
| **NARX error feedback** (`main_model/feedback.py`): the error of the forecast made h days earlier, e(t) = y(t) − ŷ(t \| t−h), fed back as an extra input, trained in two stages in the series-parallel configuration with blocked cross-fitting so the feedback never leaks the target | Implemented, **not run**. | `model.feedback.enabled: false` |
| **Regularization grid:** AdamW (decoupled weight decay, Loshchilov & Hutter, 2019) with coefficients 1e-6 … 1e-2 and dropout 0.2 / 0.4 | Implemented, **not run**. | — |

The last two were not run because no network clearly beat the random walk on the rolling years (the best is
about 0.5% better, inside the ±1% run-to-run noise), so there was no reason to continue down this path.

### What we learned

* **Daily oil-price growth is close to unpredictable**, and our evaluation shows this honestly instead of
  reporting a lucky validation score. The best model is level with the random walk on 2026, and in the
  rolling experiments the best candidates beat it in 6 of 7 years by only about 0.6%, within the noise
  between training runs.
* **Architecture matters more than extra inputs.** The TDNN's dilated tapped delay line beats the LSTM on
  long memory with half the weights.
* **Satellite data sees the shock, not the weekly traffic:** the detector-based supply series shows the 2026
  Hormuz closure from space as a clear drop in level, but week by week it is uncorrelated with AIS ship
  tracking (r = −0.13). As a forecasting input its value is also limited by its short history (2023 onward).
* **Robust model selection is essential.** Rolling windows and multiple seeds protect against the
  overfitting to one validation year that we saw in our first round.

### Limitations

* **Short satellite history.** The supply series starts in 2023, so it is off in every rolling year and the
  network has seen only two years of it in training.
* **Detector over-counting.** The detector finds about 1.2 extra ships per Hormuz test chip. Calibration
  against AIS removes the level bias, but not day-to-day noise.
* **Unverified Hormuz labels.** The Hormuz detector scores are measured against the stage-1 detector's
  pre-annotations, not hand labels (see the caveat in the detector section).
* **One test year, one shock, not an untouched holdout.** 2026 is dominated by a single event, the Hormuz
  closure, so the test RMSE says more about that shock than about normal years. 2026 was also seen during
  earlier project work, and the decisions to drop GPR, Google Trends and the interaction features used the
  fact that their validation gains did not carry over to 2026. The rolling ranking (2019–2025) never used
  2026 and is the clean model-selection evidence.
* **Small gains.** Against the random walk, every gain we found is around 1% or less, the same size as
  the differences between seeds.

## Live demo

The Streamlit presentation (`Final-Group-Presentation/`) runs **two models we trained, live, on inputs chosen
in the room**:

| Tab | Model | Input | Output |
|---|---|---|---|
| **Ship counter** | Faster R-CNN Hormuz detector | a Sentinel-2 image of the strait (samples before/after the 28 Feb 2026 closure, or an upload) | ships found, tanker-size ships (≥ 150 m), barrels of tanker capacity in view, boxes on the image |
| **Forecast time machine** | dual-memory network (DTDNN + LSTM), `Code/results/main_model.pt` | any trading day of 2026 | WTI forecasts 1, 5 and 20 days ahead from what was known that day; "Reveal" shows what really happened |

The ship counter has a **"Show how this model was trained"** panel with six tabs:

1. data and set-up;
2. the feedforward equations;
3. the performance index;
4. backpropagation with SGD and momentum;
5. the training curves and results;
6. how detector boxes become barrels.

Every number in that panel is read from the saved metrics. Everything runs on a laptop CPU. The time
machine answers in about 10 ms, and a headless smoke test (`demo/smoke_test.py`) checks the slide before
each presentation.

## Run it

```bash
cd Code
pip install -r requirements.txt

# 1. data
python -m data_collection.fetch_market_data   # FRED + Yahoo  -> Data/FRED, Data/YAHOO
python -m data_collection.fetch_google_trends # Google Trends -> Data/TRENDS
python -m data_collection.build_dataset       # merged inputs -> Data/processed/levels.csv
python -m data_collection.build_charts        # chart images  -> Data/charts/wti_charts.npz

# 2. main model
python -m main_model.stationarity             # ADF test, ACF/PACF of the price level and its growth
python -m main_model.train                    # -> Code/results/main_model.pt, training curves
python -m main_model.test                     # -> Code/results/test_metrics.csv, test forecasts

# 3. experiments (GPU recommended; each writes Code/results/<name>/summary.md)
python -u -m main_model.transform_experiments # levels vs growth
python -u -m main_model.experiments           # LSTM vs DTDNN long memory, OHLCV inputs
python -u -m main_model.chart_ablation        # with / without / blank chart branch
python -u -m main_model.gpr_experiments       # Geopolitical Risk index, publication delays
python -u -m main_model.trends_experiments    # Google Trends, publication delays
python -u -m main_model.arch_experiments      # interaction features / layer, deeper networks
python -u -m main_model.combo_experiments     # LSTM + DTDNN average
python -u -m main_model.run_comparisons       # satellite / AIS / chart inputs x LSTM / TDNN, with significance tests
python -u -m main_model.rolling_select --group arch               # rolling-window ranking
python -u -m main_model.rolling_select --final                    # top 5 + combinations on 2026

# implemented but not run (see "Extensions that did not improve the model")
python -u -m main_model.rolling_select --group wd gamma feedback  # regularization, gamma, NARX
```

Every setting (lookbacks, layer sizes, optimizer, learning rate, performance index, gamma memory,
feedback) is in `Code/config.yaml`. Every run is seeded (`seed: 42` plus explicit seed lists), so results
are reproducible.

The presentation is an interactive Streamlit deck that reads `Data/` and `Code/results/`, so it always shows
the latest run. The Training slide gives an overview of every training decision, with a "Details" panel
holding the evidence (stationarity plots, ablation tables, rolling ranking):

```bash
cd Final-Group-Presentation
pip install -r requirements-presentation.txt
python demo/smoke_test.py --live              # must print SMOKE TEST PASSED
streamlit run app.py
```

The written report is `Final-Group-Project-Report/Final-Group-Report.md` (planning outline: `Final-Group-Report-OUTLINE.md`).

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
│   │   ├── train.py / test.py      ← train, evaluate on 2026
│   │   ├── model.py                ← dual-memory network: DTDNN / LSTM / gamma memory branches
│   │   ├── data.py                 ← inputs, growth transforms, normalization, targets, metrics
│   │   ├── feedback.py             ← NARX error feedback (two-stage training)
│   │   ├── stationarity.py         ← ADF test, ACF/PACF figures
│   │   ├── rolling_select.py       ← model selection on rolling windows, forecast combinations
│   │   ├── significance.py         ← Diebold-Mariano, Clark-West, Pesaran-Timmermann, Holm
│   │   └── *_experiments.py, chart_ablation.py, input_ablation.py, run_comparisons.py, rolling_test.py, ensemble_eval.py
│   ├── input_models/               ← models that turn images into inputs
│   │   ├── charts/                 ← chart drawing + CNN encoder
│   │   └── satellite/              ← Sentinel-2 Faster R-CNN ship detector (s01–s07) → Hormuz supply series
│   ├── data_collection/            ← download and build the data (FRED, Yahoo, GPR, Google Trends)
│   └── results/                    ← trained model, metrics, figures, one folder per experiment (summary.md each)
├── Data/
│   ├── FRED/ YAHOO/ GPR/ TRENDS/   ← raw series
│   ├── satellite/                  ← scenes, labels, detections, supply series, PortWatch
│   ├── charts/                     ← chart images for the CNN encoder
│   └── processed/                  ← levels.csv: the merged model inputs
├── Final-Group-Presentation/       ← Streamlit deck (app.py, one file per slide in slides/, live demo in demo/)
├── Final-Group-Project-Report/     ← written report + planning outline
└── Group-Proposal/
```

## References

1. Hagan, M. T., & Jafari, A. *Neural Network Design: Deep Learning* (draft, 2026).
   https://github.com/NNDesignDeepLearning/NNDesignDeepLearning
2. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
3. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989). Phoneme recognition using
   time-delay neural networks. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 37(3), 328–339.
4. de Vries, B., & Principe, J. C. (1992). The gamma model: A new neural model for temporal processing.
   *Neural Networks*, 5(4), 565–576.
5. Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with
   a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.
6. Ren, X., Jiang, W., Ji, Q., & Zhai, P. (2024). Seeing is believing: Forecasting crude oil price trend
   from the perspective of images. *Journal of Forecasting*, 43(7), 2809–2821. https://doi.org/10.1002/for.3149
7. Jiang, J., Kelly, B., & Xiu, D. (2023). (Re-)Imag(in)ing price trends. *Journal of Finance*, 78(6), 3193–3249.
8. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with
   region proposal networks. *NeurIPS*.
9. Beukema, P., et al. (2023). Satellite imagery and AI: A new era in ocean conservation, from research to
   deployment and impact. arXiv:2312.03207. Ai2 Sentinel-2 vessel dataset: https://github.com/allenai/rslearn_projects
10. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
11. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
12. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
13. Caldara, D., & Iacoviello, M. (2022). Measuring geopolitical risk. *American Economic Review*, 112(4), 1194–1225.
14. IMF PortWatch (2026). Daily chokepoint transit calls and trade volume estimates. https://portwatch.imf.org
15. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM.
    *Neural Computation*, 12(10), 2451–2471.
16. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
    Statistics*, 13(3), 253–263.
17. Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested
    models. *Journal of Econometrics*, 138(1), 291–311.
18. Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance.
    *Journal of Business & Economic Statistics*, 10(4), 461–465.
19. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
    Statistics*, 6(2), 65–70.
20. Data: Federal Reserve Bank of St. Louis, FRED; Yahoo Finance via `yfinance`; Google Trends; Copernicus
    Sentinel-2 (ESA), via Element 84 Earth Search on AWS Open Data.
