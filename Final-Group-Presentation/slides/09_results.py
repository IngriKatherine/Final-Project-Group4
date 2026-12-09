"""Results: the performance index on the 2026 test year and the forecasts against the actual price.

Headline numbers are the final network averaged over 3 seeds (as in the README and the report); the chart and the
single-seed table come from the run saved by main_model/train.py + test.py.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "09_results"
theme.header(KEY)

m1 = L.test_metrics()                    # single seed: the saved model, its forecasts are in the chart
ms = L.test_metrics_seeds()              # final network, 3 seeds averaged
if m1 is None and ms is None:
    theme.pending("No test results yet.", "python -m main_model.train\npython -m main_model.test")
    theme.footer(KEY)
    st.stop()

idx = L.config()["training"]["performance_index"]
head = ms if ms is not None else m1
items = []
for r in head.itertuples():
    vs = f" ({r.rmse_usd / r.rmse_rw - 1:+.1%} vs random walk)" if "rmse_rw" in head else ""
    items.append((f"{r.rmse_usd:.2f}", f"RMSE (USD/bbl), {r.horizon} day{'s' if r.horizon > 1 else ''} ahead{vs}"))
theme.figures(items)

VS = "RMSE vs random walk (negative = better)"
if ms is not None:
    st.dataframe(ms.assign(vs_rw=lambda x: x.rmse_usd / x.rmse_rw - 1)
                 .rename(columns={**L.METRIC_LABELS, "rmse_rw": "RMSE random walk", "vs_rw": VS,
                                  "seed_sd": "seed SD of RMSE"})
                 .style.format(precision=3).format({VS: "{:+.1%}"}, na_rep="-"),
                 hide_index=True, width="stretch")
    st.caption("Best model (DTDNN + satellite supply in levels) on 2026, forecasts averaged over 3 seeds "
               f"({L.comparison_folder()}). Level with the random walk at 1 and 5 days, slightly worse at 20 days.")

if m1 is not None and (p := L.test_predictions(int(m1.horizon.iloc[0]))) is not None:
    h = st.segmented_control("Horizon", list(m1.horizon), default=int(m1.horizon.iloc[0]), required=True,
                             format_func=lambda x: f"{x} day" + ("s" if x > 1 else ""))
    p = L.test_predictions(h)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.target_date, y=p.true_price, name="WTI", line=dict(color=theme.INK, width=1.6)))
    fig.add_trace(go.Scatter(x=p.target_date, y=p.pred_price, name=f"forecast made {h} day(s) earlier",
                             line=dict(color=theme.CRUDE, width=1.6)))
    fig.add_vline(x=L.HORMUZ_CLOSURE, line=dict(color=theme.MUTED, dash="dash"))
    fig.add_annotation(x=L.HORMUZ_CLOSURE, y=1, yref="paper", text="Strait of Hormuz closed", showarrow=False,
                       xanchor="left")
    fig.update_layout(yaxis_title="USD per barrel", hovermode="x unified", legend=dict(orientation="h", y=-0.15))
    theme.show(fig, height=420)
    st.caption("Forecasts of the saved single-seed model (Code/results/main_model.pt), the one the live demo uses.")

    with st.expander("Details: one seed varies a lot"):
        rw = L.random_walk_rmse(list(m1.horizon))
        t = m1.assign(rmse_rw=rw, vs_rw=lambda x: x.rmse_usd / x.rmse_rw - 1) if rw is not None else m1
        st.dataframe(t.rename(columns={**L.METRIC_LABELS, "rmse_rw": "RMSE random walk", "vs_rw": VS})
                     .style.format(precision=3).format({VS: "{:+.1%}"}, na_rep="-"),
                     hide_index=True, width="stretch")
        st.caption("The single saved seed (Code/results/test_metrics.csv). At 20 days it is clearly worse than the "
                   "3-seed average: the seed standard deviation there is about 0.7 USD/bbl, so we report the average. "
                   "Directional accuracy ignores days the price did not move.")

with st.expander("Details: other networks on the same 2026 forecasts"):
    ct = L.combo_table()
    if ct is not None:
        st.dataframe(ct.sort_values("test 2026").style.format(precision=3), width="stretch")
    st.caption("Mean price RMSE over the three horizons (USD/bbl), 6 seeds per network; LSTM + TDNN = average of "
               "the two forecasts. Sorted by test. The best network on 2025 validation is not the best on 2026: "
               "the reason for the rolling-window selection on the Training slide. main_model/combo_experiments.py.")

with st.expander("Details: the long memory we did not choose"):
    rows = {}
    for name, folder in (("DTDNN (chosen on validation)", "input_ablation_tdnn_supplylevel"),
                         ("LSTM (not chosen)", "input_ablation_supplylevel")):
        r = L._csv(L.RESULTS / folder / "metrics.csv")
        if r is not None:
            for split, label in (("val", "validation 2025"), ("test", "test 2026")):
                s = r[(r.split == split) & (r.model == "+ satellite")].set_index("horizon").R2_oos_vs_RW
                for hh, v in s.items():
                    rows.setdefault(name, {})[f"{label}, {hh} d"] = v
    if rows:
        st.dataframe(pd.DataFrame(rows).T.style.format("{:+.1%}"), width="stretch")
        st.caption("R² against the random walk (positive = better), satellite inputs in levels, forecasts averaged "
                   "over 3 seeds (main_model/input_ablation.py). The DTDNN wins on validation, the LSTM on 2026. "
                   "We keep the DTDNN: switching because of the test year would turn 2026 into a second validation "
                   "year and leave no honest test.")
    else:
        st.caption("Comparison files not found: python -m main_model.input_ablation --long-memory tdnn --supply level")

theme.footer(KEY)
