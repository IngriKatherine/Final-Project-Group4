"""Training: an overview of the training decisions, each with a "Details" panel holding the evidence.

Terminology follows Hagan & Jafari, Neural Network Design: Deep Learning (performance index, tapped delay
line, focused / distributed time-delay network, gamma element, NARX series-parallel, early stopping,
regularization).
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import loaders as L
import theme

KEY = "A1_training"
theme.header(KEY)

cfg = L.config()
t, lm, d = cfg["training"], cfg["model"]["long_memory"], cfg["data"]
idx = t["performance_index"]
td = lm.get("tdnn", {})
reach = 1 + (td.get("kernel_size", 3) - 1) * sum(td.get("dilations", [1]))


def rmse_table(df: pd.DataFrame | None, height: int | None = None, highlight: str | None = None):
    """Price RMSE table (USD/bbl, lower is better)."""
    if df is None:
        st.caption("Result file not found.")
        return
    sty = df.style.format(precision=3)
    if highlight is not None and highlight in df.index:
        sty = sty.apply(lambda r: ["font-weight: 700" if r.name == highlight else "" for _ in r], axis=1)
    st.dataframe(sty, width="stretch", height=height or "auto")


def card(title: str, decision: str, why: str, status: str = "yes"):
    """status: yes (adopted) | mixed (partly decided) | pending."""
    label = {"yes": "adopted", "mixed": "partly decided", "pending": "in progress"}[status]
    st.markdown(f"**{title}**")
    st.markdown(f"{theme.verdict(status, label)} {decision}", unsafe_allow_html=True)
    st.caption(why)


ttab = L.transform_table()
lmt = L.long_memory_table()
rk = L.rolling_ranking()


def sat_rows(folder: str, split: str):
    """'+ satellite' rows of a comparison run (main_model/input_ablation.py), or None."""
    m = L._csv(L.RESULTS / folder / "metrics.csv")
    if m is None:
        return None
    r = m[(m.split == split) & (m.model == "+ satellite")].sort_values("horizon")
    return r if len(r) else None


sat_val = {a: sat_rows(f, "val") for a, f in (("tdnn", "input_ablation_tdnn_supplylevel"),
                                              ("lstm", "input_ablation_supplylevel"))}
sat_test = {a: sat_rows(f, "test") for a, f in (("tdnn", "input_ablation_tdnn_supplylevel"),
                                                ("lstm", "input_ablation_supplylevel"))}
have_sat = all(v is not None for v in (*sat_val.values(), *sat_test.values()))

c1, c2 = st.columns(2, gap="medium")

# ---------------------------------------------------------------- 1. stationarity ---
with c1, st.container(border=True):
    lv = ttab.loc["Levels model (inputs level, predicts level)"] if ttab is not None else None
    gr = ttab.loc["Growth model (inputs growth, predicts growth -> level)"] if ttab is not None else None
    card("1 · Stationarity: model the growth, not the price level",
         ("Market inputs" if d.get("inputs", {}).get("supply") == "level" else "Inputs") +
         " and target are daily log growths g(t) = log(P(t) / P(t−1)); the forecast is turned back into "
         "a price, P̂(t+h) = P(t)·exp(ĝ)." +
         (" The satellite supply inputs stay in levels (card 2)." if d.get("inputs", {}).get("supply") == "level"
          else ""),
         "The price level behaves like a random walk (its autocorrelation is still 0.86 after 40 days), so a "
         "network trained on 2006-2024 levels meets prices in 2026 it never saw. "
         + (f"The levels model's RMSE was {lv.iloc[0] / gr.iloc[0] - 1:+.0%} on validation and "
            f"{lv.iloc[1] / gr.iloc[1] - 1:+.0%} on test." if lv is not None else ""))
    with st.expander("Details"):
        tabs = st.tabs(["Price level", "Log growth", "ADF test", "Levels vs growth"])
        for tab, kind in zip(tabs[:2], ("level", "growth")):
            with tab:
                p = L.stationarity_figure(kind)
                if p:
                    st.image(str(p), width="stretch")
                else:
                    theme.pending("Stationarity figures missing.", "python -m main_model.stationarity")
        with tabs[2]:
            a = L.adf()
            if a is not None:
                st.dataframe(a[["series", "adf_stat", "p_value", "lags", "crit_1%", "crit_5%"]]
                             .style.format(precision=4), hide_index=True, width="stretch")
            st.caption("Augmented Dickey-Fuller, H0 = unit root. The level only just rejects at 5% (not at 1%) and "
                       "its ACF decays very slowly: a near unit root. The growth rejects with p ≈ 0 and its ACF is "
                       "inside the confidence band after lag 1.")
        with tabs[3]:
            rmse_table(ttab, highlight="Growth model (inputs growth, predicts growth -> level)")
            st.caption("Mean price RMSE over the three horizons, 3 seeds (main_model/transform_experiments.py).")

# ---------------------------------------------------------------- 2. normalization ---
with c2, st.container(border=True):
    card("2 · Input normalization and capping",
         f"Every input is normalized with the training set's mean and standard deviation, "
         f"p̃ = (p − p_mean) / p_std, then capped at ±{d.get('input_clip')} standard deviations."
         + (" The satellite supply inputs enter as levels, chosen over growth on validation."
            if d.get("inputs", {}).get("supply") == "level" else ""),
         "Crash days such as 20 April 2020 reach −17 standard deviations: one such net input saturates the "
         "transfer functions and produces exploding gradients. The target itself is not capped.")
    with st.expander("Details"):
        st.markdown(
            "- Statistics come from the **training set only**, so the validation and test sets never leak in.\n"
            "- Growth transforms per input group: prices and indices log(x(t)/x(t−1)); rates x(t) − x(t−1); "
            + ("satellite supply as levels (normalized), chosen over log(1 + x) growth on validation: as a growth, "
               "the 2026 closure is one capped day; as a level, it stays visible for months.\n"
               if d.get("inputs", {}).get("supply") == "level" else "satellite supply log(1 + x) growth.\n")
            +
            "- The satellite supply series starts in 2023: before that the inputs are held at the training mean "
            "and a 0/1 availability flag tells the network whether supply information exists.\n"
            "- WTI's −37.63 USD settlement on 20 April 2020 is replaced by a time interpolation of its "
            "neighbours (a log growth of a negative price is undefined).")

c1, c2 = st.columns(2, gap="medium")

# ---------------------------------------------------------------- 3. long memory ---
with c1, st.container(border=True):
    gain = (f"Validation RMSE at 20 days {lmt.loc['TDNN', 'validation 2025, h=20']:.2f} vs "
            f"{lmt.loc['LSTM', 'validation 2025, h=20']:.2f} USD with the LSTM, with half the weights."
            if lmt is not None else "")
    if lm.get("type", "lstm") == "lstm":
        card("3 · Long memory: an LSTM, after testing a time-delay network",
             f"The 250-day branch is an LSTM, {lm['num_layers']} layers of {lm['hidden_size']} units. The "
             f"alternative, a distributed time-delay network (DTDNN, dilations {td.get('dilations')}, reach "
             f"{reach} days), was tested in every comparison.",
             "The DTDNN had the lower validation error " + (f"({gain[0].lower()}{gain[1:].rstrip('.')}) " if gain else "") +
             "but was worse than the random walk on 2026 in every setup, while the LSTM stayed level with it.")
    else:
        levels_note = (f" With the satellite inputs in levels: mean validation RMSE {sat_val['tdnn'].rmse_usd.mean():.2f} "
                       f"vs {sat_val['lstm'].rmse_usd.mean():.2f} USD with an LSTM." if have_sat else "")
        card("3 · Long memory: a time-delay network instead of an LSTM",
             f"The 250-day branch is a distributed time-delay neural network (DTDNN): a tapped delay line between "
             f"every layer, implemented as dilated 1-D convolutions (dilations {td.get('dilations')}), "
             f"reach {reach} days.",
             " ".join(x for x in ("Feedforward, so no feedback loop to keep stable and no backpropagation "
                                  "through 250 time steps.", gain, levels_note.strip()) if x))
    with st.expander("Details"):
        st.latex(r"a^{l}(t) = \mathrm{relu}\Big(\sum_{k=0}^{2} LW^{l,l-1}_{k}\, a^{l-1}(t - k\,d_l) + b^{l}\Big),"
                 r"\qquad d_l = 1, 2, 4, \dots, 64")
        st.caption("Each layer is a tapped delay line with taps at t, t − d, t − 2d. Doubling d per layer reaches "
                   f"1 + 2·(1 + 2 + … + 64) = {reach} days with 7 layers. The short memory stays an LSTM "
                   "(20 days), and its output and the DTDNN output meet in the fusion layer.")
        if lmt is not None:
            st.dataframe(lmt.style.format(precision=3), width="stretch")
        st.caption("main_model/experiments.py and ensemble_eval.py, 3 seeds. LSTM + TDNN = average of the two "
                   "forecasts (Constantine's combination). The same pattern, DTDNN ahead on validation and behind "
                   "on 2026, held in every later comparison (main_model/README_comparisons.md)."
                   + (f" With the satellite inputs in levels, 20-day R² against the random walk on 2026: "
                      f"{sat_test['tdnn'].R2_oos_vs_RW.iloc[-1]:+.1%} (DTDNN) vs {sat_test['lstm'].R2_oos_vs_RW.iloc[-1]:+.1%} "
                      f"(LSTM). The DTDNN was chosen on validation; 2026 is reported, not used for this choice."
                      if have_sat else ""))

# ---------------------------------------------------------------- 4. pruning branches / inputs ---
with c2, st.container(border=True):
    card("4 · Keep only what improves the performance index",
         "The chart CNN branch is off; deeper networks and interaction features are not used; the Geopolitical "
         "Risk index and Google Trends are off.",
         "Each was tested as an ablation with the rest of the network fixed. The chart branch added "
         f"{L.chart_extra_weights():,} weights "
         "and no skill; deeper networks with interactions doubled the weights without helping on 2026; GPR and "
         "Trends lowered the validation RMSE but not the test RMSE.")
    with st.expander("Details"):
        tabs = st.tabs(["Chart branch", "GPR", "Google Trends"])
        with tabs[0]:
            rmse_table(L.chart_table())
            st.caption("'Blank charts' feeds empty images: if the network ignored the chart, this would equal 'with "
                       "chart'. main_model/chart_ablation.py.")
        with tabs[1]:
            rmse_table(L.gpr_table(), height=300, highlight="No GPR")
            st.caption("GPR growth with publication delays of 1 to 10 days. The best validation delay (raw, 3 days) "
                       "is not better on test: picking 1 of 20 variants on one year mostly fits noise.")
        with tabs[2]:
            rmse_table(L.trends_table(), highlight="Growth model, no Trends")
            st.caption("Weekly search interest for 8 oil keywords, delays 2-30 days. "
                       "main_model/trends_experiments.py.")

c1, c2 = st.columns(2, gap="medium")

# ---------------------------------------------------------------- 5. training algorithm ---
with c1, st.container(border=True):
    card("5 · Training algorithm",
         f"Minibatches of {t['batch_size']}, {t['optimizer'].capitalize()} (learning rate {t['learning_rate']}), "
         f"gradient clipping at norm {t['grad_clip']}, L2 regularization {t['weight_decay']}, early stopping "
         f"after {t['patience']} epochs without improvement.",
         f"Performance index F(x): mean squared error of the normalized growth over the three horizons. Early "
         f"stopping keeps the weights with the lowest validation {L.METRIC_LABELS[idx]}.")
    with st.expander("Details"):
        st.code(f"""a = net(p_long, p_short)                # forward pass
F = masked_mse(a, t)                    # performance index, 3 horizons, missing targets masked
F.backward()                            # backpropagation (dynamic: through time in the LSTM)
clip_grad_norm_(net.parameters(), {t['grad_clip']})
optimizer.step()                        # Adam update of the weights and biases""", language="python")
        h = L.training_history()
        if h is None:
            theme.pending("The main model has not been trained yet.", "python -m main_model.train")
        else:
            best = h.loc[h[f"val_{idx}"].idxmax() if idx == "dir_acc" else h[f"val_{idx}"].idxmin()]
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Performance index (loss)",
                                                                f"Validation {L.METRIC_LABELS[idx]}"))
            fig.add_trace(go.Scatter(x=h.epoch, y=h.train_loss, name="training set", line=dict(color=theme.BLUE)), 1, 1)
            fig.add_trace(go.Scatter(x=h.epoch, y=h.val_loss, name="validation set", line=dict(color=theme.ORANGE)), 1, 1)
            for c, col in zip([c for c in h.columns if c.startswith(f"val_{idx}_h")],
                              [theme.AQUA, theme.YELLOW, theme.CRUDE]):
                fig.add_trace(go.Scatter(x=h.epoch, y=h[c], name=c.split("_")[-1], line=dict(color=col, width=1)), 1, 2)
            fig.add_trace(go.Scatter(x=h.epoch, y=h[f"val_{idx}"], name="mean", line=dict(color=theme.INK, width=2)), 1, 2)
            fig.add_vline(x=best.epoch, line=dict(color=theme.MUTED, dash="dash"))
            fig.update_xaxes(title_text="Epoch")
            fig.update_layout(legend=dict(orientation="h", y=-0.25))
            theme.show(fig, height=320)
            st.caption(f"Best epoch {int(best.epoch)} (validation {L.METRIC_LABELS[idx]} {best[f'val_{idx}']:.3f}). "
                       "The validation performance stops improving after a few epochs: the signal in daily oil "
                       "growth is small, so the network starts to overfit quickly.")

# ---------------------------------------------------------------- 6. model selection ---
with c2, st.container(border=True):
    top = rk.iloc[0] if rk is not None else None
    card("6 · Best model chosen on validation, architecture checked on rolling windows",
         "The best model (DTDNN + satellite supply in levels) was chosen on the 2025 validation year, the only "
         "year with satellite data to choose on. Its architecture was then checked on seven walk-forward years "
         "(2019-2025).",
         "Choosing on the single 2025 year had misled us before (GPR, Trends, interactions), hence the check. "
         + (f"Of {len(rk)} rolling candidates, 9 of the top 10 are DTDNNs. The top two tie at a mean RMSE of "
            f"{top.score:.3f}, only 0.5-0.6% better than the random walk. Scored on 2026, the top five lie "
            "between −0.5% and +2.5% against the random walk and the best model at +0.9%, all within the noise "
            "between seeds, so there was no reason to change the best model. "
            if top is not None else "")
         + "2026 is not a fully untouched test set: it was looked at in earlier work, and the GPR, Trends and "
           "interaction decisions used it.")
    with st.expander("Details"):
        years = list(range(2019, 2026))
        fig = go.Figure()
        for y in years:
            for (a, b, name, col) in ((2006, y - 1, "training", theme.BLUE), (y - 1, y, "validation", theme.YELLOW),
                                       (y, y + 1, "test", theme.CRUDE)):
                fig.add_trace(go.Bar(x=[b - a], base=[a], y=[str(y)], orientation="h", marker_color=col, name=name,
                                     showlegend=(y == years[0]), hovertemplate=f"{name}: {a}-{b - 1}<extra></extra>"))
        fig.update_layout(barmode="stack", xaxis_title="Year", yaxis_title="Test year",
                          yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.3))
        theme.show(fig, height=260)
        st.caption("For each test year Y: train to Y−2, early stopping on Y−1, forecast Y. Every candidate, "
                   "3 seeds. The satellite inputs start in 2023, so they are off in the rolling years, and the "
                   "choices about them (levels rather than growth) are made on the 2025 validation year.")
        if rk is not None:
            show = rk.set_index("model")[["score", "vs_rw_pct", "h=1", "h=5", "h=20", "years_beat_rw"]].head(10)
            st.dataframe(show.rename(columns={"score": "mean RMSE", "vs_rw_pct": "% vs RW",
                                              "years_beat_rw": "years < RW"}).style.format(precision=3),
                         width="stretch")
        ens = L.rolling_ensemble()
        if ens is not None:
            st.markdown("**Forecast combination of the top 5**")
            st.dataframe(ens.style.format(precision=3), width="stretch")
            st.caption("Equal-weight and inverse-RMSE averages of the five best networks' forecasts.")

# ---------------------------------------------------------------- 7. in progress ---
with st.container(border=True):
    st.markdown("**7 · Tested, did not improve the model** (branch Ingri_archive, not merged)")
    a, b, c = st.columns(3, gap="medium")
    a.markdown("**Gamma memory.** A tapped gamma memory line replaces fixed delays by gamma elements, so "
               "training adjusts how far back the network looks (μ). Worse in 15 of 18 networks "
               "(median +3.1% RMSE): switched off.")
    b.markdown("**Forget-gate bias and ensembles.** A forget-gate bias of 1 made LSTMs 1.5% worse; the top-5 "
               "forecast combination gained only 0.1% over the best single network.")
    c.markdown("**NARX feedback, weight-decay grid.** Implemented (series-parallel NARX; AdamW with dropout "
               "0.2 / 0.4) but not run: no network clearly beat the random walk, so there was no reason to go on.")
    with st.expander("Details"):
        st.latex(r"\text{gamma element:}\quad a_k(t) = (1-\mu)\,a_k(t-1) + \mu\,a_{k-1}(t-1),"
                 r"\qquad \text{mean depth of tap } k = k/\mu \text{ days}")
        st.markdown(
            "- μ = 1 gives back the ordinary tapped delay line; smaller μ means a longer memory with the same "
            "number of weights. Our gamma branch reads 1,000 days with 8 taps per input, next to the long memory.\n"
            "- At the normal learning rate μ barely moved from its initial value, because early stopping ends "
            "training after 2-8 epochs. Even with μ learning at 30 × the learning rate, without weight decay, the "
            "gamma branch was worse in 15 of 18 networks.\n"
            "- NARX: stage 1 makes out-of-sample forecasts on the training years by blocked cross-fitting; stage 2 "
            "reads the error of the forecast made h days earlier, e(t) = y(t) − ŷ(t | t−h), which is known at t, "
            "so nothing looks ahead.\n"
            "- Adam adds the L2 term to the gradient, which its adaptive step sizes rescale; AdamW shrinks every "
            "weight by learning rate × coefficient each step.")
        st.caption("main_model/rolling_select.py --group gamma feedback wd; model.gamma and model.feedback in "
                   "config.yaml.")

theme.footer(KEY)
