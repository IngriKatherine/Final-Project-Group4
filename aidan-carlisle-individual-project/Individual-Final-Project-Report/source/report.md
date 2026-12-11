---
title: "Reading the Oil Futures Curve with a Kalman Filter, and Forecasting the Size of Oil Price Moves"
subtitle: "Individual Final Report"
author: "Aidan Carlisle · Group 4 (Ingri Katherine Quevedo Rocha, Aditi Shukla, Aidan Carlisle, Constantine Zhang)"
date: "Deep Learning and Fundamentals of AI, Final Project · December 2026"
---

# 1. Introduction

**The group project.** Our group built a neural network that forecasts the price of West Texas
Intermediate (WTI) crude oil 1, 5 and 20 business days ahead. The final model is a dual-memory network.
A distributed time-delay network (DTDNN) reads 250 days of daily growth in WTI and 12 market drivers
(Brent, dollar indices, Treasury yields, the fed funds rate, gold, the S&P 500, the VIX, and others).
An LSTM reads the last 20 days of WTI growth plus a new supply signal: tanker traffic through the Strait
of Hormuz, counted in Sentinel-2 satellite images by our own Faster R-CNN ship detector. A small fusion
MLP combines the two branches and outputs three growth forecasts, which are turned back into prices.
The data are split by forecast date:

* **Training:** 2006–2024
* **Validation:** 2025, used to choose the design
* **Test:** 2026, a hard year: the Strait of Hormuz closed in late February 2026, a shock no training
  year contains
* **Robustness check:** seven walk-forward years, 2019–2025. For year *Y*, the network trains on data
  up to *Y* − 2, uses *Y* − 1 for early stopping, and is scored on *Y*.

Every forecast is compared with the random walk (tomorrow's price equals today's).

**Outline of the shared work.**

1. A dataset of market series from FRED and Yahoo Finance.
2. The satellite pipeline: ship detection, daily supply series, and calibration to IMF PortWatch AIS
   data.
3. The main model and its training.
4. Experiments and model selection: architecture, inputs, transformations, rolling-window selection,
   significance tests.
5. The interactive Streamlit presentation.

**My part.** I worked on a source of information the rest of the model does not use: the **WTI futures
curve**, the prices of oil for delivery in each future month. The shape of the curve carries information
about inventories and about how stressed the market is. I built a state-space model of the whole curve,
estimated with a Kalman filter. I did this because I wondered whether the curve could tell the model
what state the market was in: our initial model struggled during some of the oil shocks. I asked two
questions:

* **Test B (price):** do the curve model's filtered states, given to the group's network as extra inputs,
  improve the price forecast?
* **Test A (volatility):** the main finding of the project is that the *direction* of oil prices is close
  to unforecastable. Is the *size* of future moves (the volatility) forecastable instead? I tested the
  curve model as a volatility forecaster. I also added a **Heston output layer** to the group's network,
  so the same network can be trained to forecast volatility. I compared all of these with the standard
  volatility models, HAR and GARCH.

The short answer: the curve states made the price forecast slightly worse, so they are not in the final
model. But the curve model forecasts volatility well. Its 20-day forecast loss is 30% lower than the
network's, and it is level with HAR and GARCH. Inside the network, the Heston output layer beat a free
output layer by 7–10%.

Section 2 gives the background and equations. Section 3 describes what I did, step by step. Section 4
gives the results. Section 5 concludes. Section 6 estimates how much of the code came from outside
sources, and Section 7 lists the references.

# 2. Background: the models I used

## 2.1 The futures curve and the Schwartz–Smith model

A futures contract fixes today the price of oil delivered at a future date. On any day, WTI futures trade
for delivery in each of the next several years, and together their prices form the *futures curve*. The
front of the curve reacts to current supply and demand: when inventories are scarce, near-term oil costs
more than oil delivered later (*backwardation*); in a glut it costs less (*contango*). The far end of the
curve reflects the market's view of the long-run price.

Schwartz and Smith (2000) model the log spot price as the sum of two unobserved factors: a short-term
deviation $\chi_t$ that mean-reverts to zero, and a long-term equilibrium level $\xi_t$ that follows a
random walk with drift:

$$\log S_t = \chi_t + \xi_t,\qquad d\chi_t = -\kappa\chi_t\,dt + \sigma_\chi\,dZ_\chi,\qquad d\xi_t = \mu\,dt + \sigma_\xi\,dZ_\xi .$$

Under this model, the log price of a futures contract with time to expiry $\tau$ is linear in the
factors:

$$\log F(t,\tau) = e^{-\kappa\tau}\chi_t + \xi_t + A(\tau) + \varepsilon_t ,$$

where $A(\tau)$ is a deterministic term (risk premia and a convexity correction) and $\varepsilon_t$ is
measurement error. The short end of the curve loads on $\chi$ and the long end on $\xi$. This is a linear
Gaussian **state-space model**:

* **Transition equation:** the factors at week $t$ are a linear function of the factors at $t-1$ plus
  noise, $x_t = c + G x_{t-1} + w_t$, with $w_t \sim N(0, Q)$.
* **Measurement equation:** the observed futures prices are a linear function of the factors plus noise,
  $y_t = d + H_t x_t + \varepsilon_t$, with $\varepsilon_t \sim N(0, R)$.

## 2.2 The Kalman filter

The Kalman filter (Kalman 1960) computes, each week, the best estimate of the hidden factors given all
prices observed so far. It alternates two steps.

Prediction:

$$\hat x_{t|t-1} = c + G\hat x_{t-1|t-1}, \qquad P_{t|t-1} = G P_{t-1|t-1} G^\top + Q .$$

Update, once week $t$'s prices $y_t$ are observed:

$$v_t = y_t - d - H_t\hat x_{t|t-1},\quad F_t = H_t P_{t|t-1}H_t^\top + R,\quad K_t = P_{t|t-1}H_t^\top F_t^{-1},$$
$$\hat x_{t|t} = \hat x_{t|t-1} + K_t v_t,\qquad P_{t|t} = (I - K_t H_t)P_{t|t-1} .$$

The innovations $v_t$ and their variances $F_t$ give the exact Gaussian log-likelihood,

$$\log L(\theta) = -\tfrac12\sum_t\left(\log\det F_t + v_t^\top F_t^{-1} v_t\right) + \text{const},$$

which is maximised numerically over the parameters $\theta$ (mean-reversion speeds, volatilities,
correlations, risk premia, measurement-error variances). The filter handles an unbalanced panel
naturally: each week $H_t$ has one row per contract that actually traded.

There is a connection with the recurrent networks in the course. The filter is itself a recurrent
computation: a hidden state $\hat x_t$ is updated from the previous state and the new input by a fixed
linear rule. Here the weights are physical parameters estimated by maximum likelihood rather than learned
by backpropagation, and the states are interpretable.

## 2.3 Regime switching: the Kim filter

Oil volatility is not constant: it jumps in crises (2008, 2020, 2022, 2026) and then decays. Kim (1994)
merged a hidden Markov model with the Kalman filter. A discrete regime $S_t\in\{\text{calm},
\text{stressed}\}$ follows a Markov chain with transition probabilities $p_{00}, p_{11}$, and the factor
noise is multiplied by $h(S_t)$, with $h(\text{calm})=1$ and $h(\text{stressed})>1$. For every pair
$(S_{t-1}=i, S_t=j)$, the Kim filter runs one Kalman step and weights it by
$\Pr(S_{t-1}=i,S_t=j\mid y_{1:t})$. To keep the number of paths from doubling each week, it collapses the
four results back to one mean and covariance per regime:

$$\hat x^{j}_{t|t} = \frac{\sum_i \Pr(i,j\mid y_{1:t})\,\hat x^{ij}_{t|t}}{\Pr(S_t=j\mid y_{1:t})} .$$

The filtered probability of the stressed regime, $\Pr(S_t=\text{stressed}\mid y_{1:t})$, uses only data
up to week $t$, so it can be given to a forecasting model.

## 2.4 Volatility forecasting: realised variance, QLIKE, HAR, GARCH and Heston

**Target.** The realised variance over the next $h$ days is the sum of squared daily log returns,
$RV(t,h)=\sum_{k=1}^{h} r_{t+k}^2$, for $h = 1, 5, 20$.

**Loss.** Volatility forecasts are compared with the QLIKE loss (Patton 2011). For a forecast $f$ of $RV$,
the evaluation loss is

$$\text{QLIKE}(RV, f) = \frac{RV}{f} - \log\frac{RV}{f} - 1 .$$

QLIKE is zero for a perfect forecast and is robust to noise in the realised-variance proxy. For training,
the networks minimise the equivalent form $\log f + RV/f$.

**Benchmarks.**

* **Naive:** the average squared return over the last 22 days, times $h$.
* **HAR-RV (Corsi 2009):** a linear regression of log realised variance on its last-day, last-week and
  last-month averages.
* **GARCH(1,1) (Bollerslev 1986):** $\sigma^2_{t+1} = \omega + \alpha r_t^2 + \beta\sigma_t^2$, estimated
  by maximum likelihood.

**Heston.** In the Heston (1993) model the variance follows a mean-reverting square-root process,
$dv = \kappa(\theta - v)\,dt + \xi\sqrt v\,dW$. Its expected integrated variance over $h$ days has a
closed form:

$$E[RV(t,h)] = \theta h + (v_0 - \theta)\,\frac{1-e^{-\kappa h}}{\kappa}.\qquad\qquad(1)$$

Three numbers determine the whole term structure:

* today's variance $v_0$
* the long-run variance $\theta$
* the speed $\kappa$ at which variance returns to $\theta$

I used Equation (1) as an output layer for the neural network (Section 3.4).

# 3. My work in detail

Figure 1 shows the two pieces. Branch (a) is the futures-curve model and its two tests; branch (b) is
the Heston output layer on the group's network.

![Figure 1. My two contributions. (a) The K3v futures-curve model: it is fitted to the whole WTI curve; its filtered states are tested as inputs to the main network (test B) and its closed-form variance forecast against volatility benchmarks (test A). (b) The neural Heston: the group's encoder with a Heston term-structure output layer, trained with the QLIKE loss.](figures/fig1_pipeline.png){width=100%}

## 3.1 Data (`fetch_extra_data.py`)

The group dataset had only the front-month WTI price, so I collected the curve myself, from free
sources that need no API key:

| Series | Source | Coverage |
|---|---|---|
| WTI futures contracts 1–4, daily settlements | EIA | 1983 – April 2024 (EIA stopped publishing) |
| Front-month WTI (CL=F) | Yahoo Finance | continues contract 1 after April 2024 |
| Deferred WTI contracts, 2027–2034 deliveries | Yahoo Finance | from 2018 (the long end of the curve) |
| US crude and Cushing inventories, weekly | EIA | 1982– / 2004– (used to validate the factors) |
| Commitments of Traders, WTI | CFTC | weekly (used to validate the factors) |

*Table 1. Data I added to the project.*

I computed time to expiry for each contract from the NYMEX rule: trading ends 3 business days before the
25th of the month before delivery, or 4 if the 25th is not a business day. I used the last observation
of each week (Friday). The panel is unbalanced: before 2018 only maturities up to about 4 months are
observed; from 2018 the deferred contracts reach out to about 9 years. Yahoo drops expired contracts, so
the long end exists only for contracts still trading today.

## 3.2 From two factors to K3v (`kalman_curve.py`, `curve_eda.py`, `kalman_curve_v2.py`, `kim_curve.py`)

**Step 1: the textbook model.** I implemented the Schwartz–Smith two-factor model and its Kalman filter.
I fitted it by maximum likelihood on 2018 to April 2024, the only years with both ends of the curve. To
check that $\chi$ means what the theory says, I compared it with Cushing inventories and CFTC
positioning.

**Step 2: exploratory analysis.** The two-factor fit did not match the data. I wrote `curve_eda.py` to
find out why, with one question per modelling decision. It found three problems:

1. **Two speeds of mean reversion.** The front spread (contract 1 minus contract 2) halves in about 4
   weeks, but the fitted $\kappa$ implied a half-life of about 45 weeks. One mean-reverting factor cannot
   do both.
2. **Volatility clustering.** Front-month volatility is 2.6 times higher when the OVX (oil VIX) is high.
   The squared standardised innovations have autocorrelation 0.42. The root-mean-square of the
   standardised errors ranges from 0.44 to 1.62 across years, where a well-specified model gives 1.
3. **Data quality.** The 2018–19 Yahoo deferred quotes are stale (lag-1 autocorrelation of −0.43), and
   the short and long ends have different noise levels.

**Step 3: respecification.** In `kalman_curve_v2.py` I changed the model to fix each problem:

* **A third factor.** The model now has a fast factor $\chi_f$ (the front spread) and a slow factor
  $\chi_s$ (inventories), plus the equilibrium level $\xi$.
* **Volatility scaling.** The factor variances are scaled by *lagged* realised volatility:
  $Q_t = D_t W D_t$ with $D_t=\text{diag}(r_t^{\beta_f}, r_t^{\beta_s}, r_t^{\beta_\xi})$, where $r_t$ is
  last week's 20-day realised volatility of the front contract divided by its median. Because $r_t$ is
  known at the start of week $t$, the model is still an exact linear Gaussian state space.
* **Separate measurement errors** for short (< 1 year) and long maturities.

To keep the covariance matrix valid during optimisation, I parametrised it by its Cholesky factor.
I also wrote $\kappa_f = \kappa_s + e^{a}$, so the fast factor always reverts faster than the slow one.

**Step 4: regimes.** In `kim_curve.py` I implemented the Kim filter in numba and fitted four
specifications:

| Specification | Volatility exponents | Calm/stressed regimes |
|---|---|---|
| M3v | one for both $\chi$ factors | no |
| M3v3 | separate per factor | no |
| K3e | none | yes (the HMM alone) |
| **K3v** | **separate per factor** | **yes (both)** |

To compare their calibration, I used the probability integral transform, $u=\Pr(\log F\le\text{observed}\mid
y_{1:t-1})$. If the model's predictive distribution is right, $\Phi^{-1}(u)$ is standard normal; this
works for mixture forecasts as well as Gaussian ones. **K3v**, which has both regimes and volatility
scaling, was the specification carried forward.

**Step 5: no look-ahead (`kim_rolling.py`).** To use K3v in a forecast evaluation, its parameters must
not see the evaluation years. For each walk-forward year *Y* I refitted K3v on 2000-01 to the end of
*Y* − 2, the same rows every network trains on, and then ran the filter with those parameters fixed. The
filtered states are causal: each week uses only prices up to that week. I used several starting values
(a neutral start, the previous year's fit, and two random perturbations), Nelder–Mead followed by
L-BFGS-B, and kept the best likelihood.

I found one problem in a data check, before any forecast was scored. The fits that end in 2017 and 2018
only see contracts 1–4. When the filter then priced 6-year contracts with those parameters, the fast and
slow factors ran to ±5 standard deviations in opposite directions. The fix: the filter only uses
maturities up to 1.1 times the longest maturity in the fit window.

| Fit ends | Weeks | Fast half-life (weeks) | Slow half-life (weeks) | Stressed variance multiple | $p_{00}$ | $p_{11}$ |
|---|---|---|---|---|---|---|
| 2017 | 939 | 2.5 | 18.4 | 5.9 | 0.907 | 0.744 |
| 2019 | 1043 | 2.7 | 17.5 | 6.3 | 0.919 | 0.777 |
| 2021 | 1148 | 2.8 | 28.9 | 7.7 | 0.923 | 0.729 |
| 2022 | 1200 | 2.8 | 37.7 | 8.0 | 0.924 | 0.690 |
| 2024 | 1304 | 2.9 | 38.6 | 8.4 | 0.930 | 0.706 |

*Table 2. K3v parameters for selected rolling refits (all eight are in `results/curve_rolling/fits.csv`).
The fast factor has a half-life of about 3 weeks in every refit. The slow factor's half-life lengthens
once the 2020–22 shocks enter the sample. In the stressed regime the factor variance is 6–8 times
higher. The calm regime lasts about 13 weeks on average ($1/(1-p_{00})$), the stressed regime about
3–4 weeks.*

Figure 2 shows the filtered states from the last refit. The fast factor captures the front-end
dislocations: late 2008, the negative WTI price in April 2020, and the 2026 Hormuz closure. The slow
factor tracks the inventory cycle: the glut of 2015–16, the 2020 collapse, the 2022 tightness. The
stressed-regime probability switches on in each crisis.

![Figure 2. Filtered K3v states, 2000–2026 (parameters fitted on 2000–2024). Top: the model's spot price and its equilibrium level. Then the fast factor (front spread), the slow factor (inventories), and the filtered probability of the stressed regime.](figures/fig2_states.png){width=100%}

## 3.3 Test B: the curve states as inputs to the main network (`kalman_check.py`, shared-file changes)

I added an optional input block to the group's data pipeline (`main_model/data.py`, switched on with
`data.kalman.enabled` in `config.yaml`). It adds four long-memory inputs:

* the fast factor $\chi_f$
* the slow factor $\chi_s$
* the stressed-regime probability
* the weekly change in $\xi$

Each trading day gets the states of the latest week that ended **strictly before** it, so nothing from
the same week leaks in. Days before the first filtered week get the training mean.

I also added a `kalman` modifier to the group's rolling-selection script (`rolling_select.py`). With it,
any candidate network can be retrained with the curve states on exactly the same seven walk-forward
years and three seeds as without them. I applied it to the three best base models of the group's
ranking. `kalman_check.py` compares each pair:

* pooled RMSE in USD/bbl, and in how many years the version with the states was better
* a Diebold–Mariano test (with the Harvey–Leybourne–Newbold correction)
* a Clark–West test, since the model without the states is nested in the one with them
* p-values Holm-adjusted over the three horizons

2026 was not touched.

## 3.4 The neural Heston output layer (`heston_experiments.py`)

To test whether the group's network can forecast the *size* of moves, I retrained it with a variance
target. The encoder is the main model's best base model (DTDNN long memory, LSTM short memory, the same
inputs). Its three raw outputs $z$ feed one of two output layers:

* **Free heads:** $E[RV_h] = \text{softplus}(z_h)\cdot s\cdot h$, one independent output per horizon.
* **Heston head:** $v_0=\text{softplus}(z_1)\,s$, $\theta=\text{softplus}(z_2)\,s$ and
  $\kappa=\text{softplus}(z_3)$, passed through Equation (1) to give all three horizons at once.

Here $s$ is the mean daily squared return on the training rows, so the outputs start at the right
scale. The softplus keeps every variance positive. The Heston layer has no extra weights. It forces the
three forecasts to lie on a mean-reverting term structure, which builds in the fact that volatility
spikes fade.

The core of the layer, from `VarianceNet.forward`:

```python
v0, theta = softplus(z[:, :1]) * scale, softplus(z[:, 1:2]) * scale
kappa = softplus(z[:, 2:3]) + 1e-4
return theta * h + (v0 - theta) * (1 - torch.exp(-kappa * h)) / kappa
```

**Training.**

* **Loss and optimiser:** QLIKE averaged over horizons, minimised with Adam (learning rate 0.001, weight
  decay $10^{-5}$), minibatches of 64, gradient clipping at 1.0. These are the group's training settings
  from `config.yaml`.
* **Early stopping:** for at most 200 epochs, keeping the epoch with the lowest validation QLIKE
  (patience 20).
* **Protocol:** the group's walk-forward protocol: for each test year *Y* in 2019–2025, train to
  *Y* − 2, validate on *Y* − 1, forecast *Y*. Three seeds, with forecasts averaged. Targets that would
  cross a split boundary are masked, so no training target uses validation data.
* **Benchmarks:** the naive, HAR and GARCH forecasts on the same dates, each estimated on the same
  training rows.

**Decision rule, fixed before running.** The Heston layer counts as verified at a horizon only if it has
a lower QLIKE than the free heads in a majority of the seven years **and** passes a Diebold–Mariano test
on the pooled losses (Holm over the three horizons, p < 0.05).

## 3.5 Test A: the curve model as a volatility forecaster (`kim_vol_test.py`)

K3v implies a variance forecast for the front contract over the next $h$ days:

$$\widehat{RV}(t,h) = \sum_{k=1}^{h} m_k\, H\,G^{h-k} Q\, (G^{h-k})^\top H^\top,\qquad H = e^{-\kappa\tau_{\text{front}}}.$$

The terms are:

* $Q$: the state covariance over one trading day, scaled by today's realised-volatility ratio
* $m_k$: the expected regime variance multiple $k$ steps ahead, from the latest filtered regime
  probabilities

This forecast requires no training on the target at all. I wrote the plan in the file header before
running anything:

* **Dates:** the same forecast dates and target as `heston_experiments.py`.
* **Parameters:** the rolling refit for each year (fit ends *Y* − 2).
* **Two versions:**
  * *raw*
  * *scaled*: multiplied by the training-period ratio of mean realised to mean forecast variance
* **Decision:** K3v (scaled) beats a benchmark at a horizon if it wins in a majority of years and passes a
  pooled Diebold–Mariano test, Holm-adjusted over 3 benchmarks × 3 horizons.

# 4. Results

All results are on the seven walk-forward years 2019–2025 (1,827 forecast dates), unless they are marked
2026. 2026 was looked at but never used for a decision.

## 4.1 Test B: the curve states did not improve the price forecast

| Base model | h | RMSE without | RMSE with states | Change | Years better | DM p (Holm) |
|---|---|---|---|---|---|---|
| supply_level_layer_tdnn (final model) | 1 | 1.738 | 1.750 | +0.7% | 0/7 | 0.19 |
| | 5 | 3.759 | 3.872 | +3.0% | 0/7 | 0.19 |
| | 20 | 6.887 | 7.389 | +7.3% | 2/7 | 0.19 |
| growth_layer_tdnn | 20 | 6.944 | 7.358 | +6.0% | 2/7 | 0.55 |
| in_level_deep_tdnn | 20 | 6.864 | 6.874 | +0.1% | 3/7 | 1.00 |

*Table 3. Price RMSE (USD/bbl, pooled 2019–2025, 3 seeds averaged) with and without the K3v states.
Positive change = worse with the states. The group's selection score (mean RMSE over years and
horizons) rose by 4.2%, 3.1% and 0.1% for the three base models. The full table is in
`results/kalman_check.md`.*

On the group's final model, adding the curve states made the forecast worse at every horizon: by 0.7%
at 1 day, 3.0% at 5 days and 7.3% at 20 days. None of the changes is statistically significant
(Holm-adjusted p ≥ 0.19), and the Clark–West test, which is designed to favour the larger nested model,
also finds nothing. Figure 3 shows where the damage comes from: mostly 2022 at 20 days (+19% for two of
the three models). In 2022 the curve was in extreme backwardation, a state the network had barely seen in
training. Four extra inputs gave the network a new way to overfit, and nothing that helped it forecast
the direction of the price. **Decision: the curve states are not in the final model.**

![Figure 3. Change in price RMSE from adding the curve states, by walk-forward year and horizon, for the three base models. Bars above zero mean the states made the forecast worse.](figures/fig5_kalman_check.png){width=100%}

## 4.2 Neural Heston: a better output layer, but not a better volatility model

| h | Free heads | Neural Heston | Heston vs free | Years Heston better | DM p (Holm) | Verified |
|---|---|---|---|---|---|---|
| 1 | 1.815 | 1.642 | −9.5% | 5/7 | 0.061 | no |
| 5 | 0.787 | 0.734 | −6.7% | 5/7 | 0.021 | **yes** |
| 20 | 0.857 | 0.775 | −9.5% | 5/7 | 0.032 | **yes** |

*Table 4. QLIKE of the same network with two output layers (pooled 2019–2025, 3 seeds averaged; lower
is better).*

The Heston output layer beat the free output layer at every horizon. It won in 5 of 7 years each time.
It passed the pre-registered test at 5 and 20 days and narrowly missed at 1 day. It adds no weights, so
the gain comes from the structure alone: forcing the three horizons onto one mean-reverting term
structure is a useful inductive bias, the same idea as building known physics into a network.

However, Figure 4 shows that both networks lose to the simple benchmarks. At 20 days the neural Heston's
loss is 34% higher than HAR and 27% higher than GARCH (not significant after Holm, p = 0.26 and 0.35). At
1 and 5 days it is significantly worse than both (p ≤ 0.05). The by-year results in Figure 5 show why:

* **The networks break down in shocks:** 2020, 2022 and especially 2026. In 2026 the 20-day QLIKE of the
  neural Heston is 1.74, against 0.41 for HAR. A network trained on calm years does not extrapolate to
  variance levels it has never seen.
* **They are competitive in calm years:** 2019, 2023 and 2025. The simple models, which re-anchor on the
  latest realised volatility every day, adapt immediately.

![Figure 4. QLIKE by horizon, pooled over 2019–2025: the group's network with free and Heston output layers, and the three volatility benchmarks. Lower is better.](figures/fig4_heston.png){width=100%}

## 4.3 Test A: the curve model forecasts volatility as well as HAR and GARCH

| Model | QLIKE h = 1 | h = 5 | h = 20 | K3v vs this (h = 20) | Years K3v better (h = 20) | DM p (h = 20) |
|---|---|---|---|---|---|---|
| **K3v (scaled)** | 1.448 | **0.499** | **0.540** | | | |
| K3v (raw) | 1.443 | 0.497 | 0.535 | | | |
| HAR-RV | 1.430 | 0.510 | 0.578 | −6.4% | 6/7 | 0.49 |
| GARCH(1,1) | **1.395** | 0.510 | 0.609 | −11.3% | 4/7 | 0.40 |
| Naive 22-day | 1.447 | 0.568 | 0.742 | −27.2% | 7/7 | 0.11 |
| Neural Heston | 1.642 | 0.734 | 0.775 | −30.3% | 6/7 | 0.024 |
| Network, free heads | 1.815 | 0.787 | 0.857 | −36.9% | 5/7 | 0.017 |

*Table 5. QLIKE of every volatility forecast (pooled 2019–2025). Negative "K3v vs this" = K3v has the
lower loss. The p-values against HAR, GARCH and naive are Holm-adjusted (×9 tests: 1.00, 1.00 and 0.96);
the raw values are shown. The network comparisons were reported, not part of the decision.*

The curve model, which was never trained on volatility, has the lowest 5- and 20-day loss of every model
tested:

* **Against the networks:** at 20 days its loss is 30% lower than the neural Heston (p = 0.02, better in
  6 of 7 years) and 37% lower than the network with free heads.
* **Against HAR and GARCH:** it is level. Its loss is 6% lower than HAR and 11% lower than GARCH, but
  neither difference is significant. By the pre-registered rule, K3v does not beat any benchmark.
* **At 1 day:** GARCH and HAR are slightly better (by 4% and 1%). The curve model is fitted on weekly
  data, so it reacts to a single day's shock more slowly.

Figure 5 shows the by-year pattern. K3v is never far from the best model. Its largest margins are in
the stressed years 2020–2022, exactly where the networks fail. In the four years where the models differ
most (2020, 2021, 2022 and 2026), K3v is the best model in the first three and second to HAR in 2026. Two
features explain why: the stressed regime and the realised-volatility scaling let its variance jump at
the start of a crisis, and its mean reversion brings the variance back down afterwards.

![Figure 5. 20-day QLIKE by year (log scale) for the curve model, HAR, GARCH and the two networks. 2026 was seen but not used to decide.](figures/fig3_vol_by_year.png){width=100%}

# 5. Summary and conclusions

**Results.**

1. A three-factor, regime-switching state-space model (K3v) fits the WTI futures curve. Its states have
   a clear economic meaning: front-end stress, the inventory cycle, a long-run level, and a crisis
   regime.
2. **Test B:** given to the group's network as extra inputs, the curve states made the price forecast
   worse (+4.2% on the selection score, +7.3% at 20 days, not significant). They are not in the final
   model.
3. **Neural Heston:** a Heston term-structure output layer improved the network's volatility forecasts
   by 7–10% over free outputs, with no extra weights. The gain is significant at 5 and 20 days.
4. **Test A:** as a volatility forecaster, the curve model has 30% lower 20-day loss than the best
   network (p = 0.02) and is level with HAR and GARCH. Neither network beats these classical
   benchmarks.

**What I learned.**

* **The direction of oil prices is close to unforecastable, but the size of its moves is not.** This
  matches the group's finding that no network beat the random walk on price by more than about 1%.
* **Structure beats flexibility when data are scarce.** Seven years of daily data contain only a handful
  of volatility shocks:
  * the Heston layer helped because it encodes how volatility behaves
  * the curve model did well because every one of its parameters has a meaning
  * the free-output networks did worst
* **Misspecification shows up in diagnostics before it shows up in results.** The exploratory analysis
  told me why the two-factor model was wrong and what to add, before I scored any forecast.
* **Fix the protocol before running.** I wrote the decision rules for both tests in the scripts before
  running them. That turned "the curve model looks good" into "the curve model is level with HAR and
  GARCH, not better".

**Improvements for future work.**

* Use the K3v variance forecast as an *input* to the volatility network, or combine the two forecasts;
  the networks and K3v fail in different years.
* Fit the curve model on daily rather than weekly data, to fix its 1-day weakness.
* Obtain a longer history of deferred contracts (Yahoo only keeps contracts that still trade), so the
  long end of the curve is identified before 2018.
* Train the volatility networks with more seeds and on more shock episodes, for example by pooling
  several commodities.

# 6. Code from outside sources

| Part | Files | Lines |
|---|---|---|
| Data collection | `fetch_extra_data.py` | 165 |
| Futures-curve models | `kalman_curve.py`, `curve_eda.py`, `kalman_curve_v2.py`, `kim_curve.py`, `kim_rolling.py` | 1,789 |
| Tests and the neural Heston | `kalman_check.py`, `heston_experiments.py`, `kim_vol_test.py` | 647 |
| Additions to shared files | `shared_files.patch` (`data.py`, `rolling_select.py`, `config.yaml`) | 37 |
| Runner and figures | `mywork.py`, `make_figures.py` | 264 |
| **Total** | | **2,902** |

*Table 6. Lines of code in my part: the `Code` folder of my individual submission, plus `make_figures.py` in the report's `source` folder.*

All of the code in Table 6 was generated by Claude Code, an AI coding assistant, at my direction. I
chose the models, the data, the tests and the evaluation protocol, described each step to the
assistant, and reviewed and ran the code it produced. Counting every line as generated, with none
written by me from scratch: (2,902 − 0) / (2,902 + 0) × 100 = **100%** of the code came from an
outside source.

The Kalman and Kim filter equations follow Kim and Nelson (1999) and Durbin and Koopman (2012); the model
equations follow Schwartz and Smith (2000) and Heston (1993).

# 7. References

Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of
Econometrics*, 31(3), 307–327.

Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested
models. *Journal of Econometrics*, 138(1), 291–311.

Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial
Econometrics*, 7(2), 174–196.

Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
Economic Statistics*, 13(3), 253–263.

Durbin, J., and Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford
University Press.

Hagan, M. T., and Jafari, A. *Neural Network Design: Deep Learning*. Course text.

Harvey, D., Leybourne, S., and Newbold, P. (1997). Testing the equality of prediction mean squared
errors. *International Journal of Forecasting*, 13(2), 281–291.

Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to
bond and currency options. *Review of Financial Studies*, 6(2), 327–343.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
Statistics*, 6(2), 65–70.

Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic
Engineering*, 82(1), 35–45.

Kim, C.-J. (1994). Dynamic linear models with Markov-switching. *Journal of Econometrics*, 60(1–2), 1–22.

Kim, C.-J., and Nelson, C. R. (1999). *State-Space Models with Regime Switching*. MIT Press.

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of
Econometrics*, 160(1), 246–256.

Schwartz, E., and Smith, J. E. (2000). Short-term variations and long-term dynamics in commodity prices.
*Management Science*, 46(7), 893–911.

Data: U.S. Energy Information Administration (eia.gov/dnav/pet/hist); CFTC Commitments of Traders
(cftc.gov/files/dea/history); Yahoo Finance via the `yfinance` package.

Group repository: github.com/IngriKatherine/Final-Project-Group4 (the shared code my scripts build on).
