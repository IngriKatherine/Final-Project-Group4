"""Charts as images: the same 20 days as a line and as the picture the CNN encoder reads."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "07_charts"
theme.header(KEY)

ch = L.charts()
if ch is None:
    theme.pending("No chart images yet.", "python -m data_collection.build_charts")
    theme.footer(KEY)
    st.stop()
imgs, dates = ch
cfg = L.config()
w = cfg["charts"]["window"]

day = st.select_slider("Chart ending on", options=list(dates[-1500:]), value=dates[-1],
                       format_func=lambda d: f"{d:%d %b %Y}")
k = dates.get_loc(day)
left, right = st.columns(2, gap="large")
with left:
    st.subheader("What we see")
    o = L.ohlcv()
    if o is not None:
        sub = o.loc[:day].iloc[-w:]
        fig = go.Figure(go.Candlestick(x=sub.index, open=sub.Open, high=sub.High, low=sub.Low, close=sub.Close,
                                       increasing_line_color=theme.BLUE, decreasing_line_color=theme.ORANGE))
        fig.update_layout(xaxis_rangeslider_visible=False, yaxis_title="USD/bbl", showlegend=False)
        theme.show(fig, height=330)
with right:
    st.subheader("What the CNN sees")
    fig = go.Figure(go.Heatmap(z=imgs[k][::-1], colorscale="gray", showscale=False, zmin=0, zmax=255,
                               hovertemplate="pixel (%{x}, %{y}): %{z}<extra></extra>"))
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      plot_bgcolor="black")
    theme.show(fig, height=330)
    st.caption(f"{imgs.shape[1]} x {imgs.shape[2]} pixels: per day an open tick, a high-low bar and a close tick; "
               "brightness is that day's volume.")

c = cfg["model"]["chart"]
st.subheader("The encoder")
st.write(f"Conv 3x3 ({c['channels'][0]} filters), ReLU, max-pool, batch norm → Conv 3x3 ({c['channels'][1]} filters), "
         f"ReLU, max-pool, batch norm → dropout {c['dropout']} → dense layer of **{c['embedding_dim']} neurons**. "
         "Ren et al. (2024) end with an up/down classifier; we replace it with the embedding so the chart becomes "
         "extra neurons in the fusion layer, learned end to end with the long and short memories.")

# ---------------------------------------------------------------- the ablation (results/chart_ablation) ---
st.subheader("What the ablation showed")
m = L._csv(L.RESULTS / "chart_ablation" / "metrics.csv")
if m is None:
    theme.pending("The chart ablation has not been run yet.", "python -m main_model.chart_ablation")
else:
    v = L._by_horizon(m, "model", "val")
    with_c, no_c, blank = "Main model, with chart", "Main model, no chart", "With chart, blank charts"
    extra = L.chart_extra_weights()
    theme.figures([
        (f"{extra:,}", "extra weights for the chart branch"),
        (f"{v.loc[with_c, 'mean']:.2f} vs {v.loc[no_c, 'mean']:.2f}",
         "validation RMSE (USD/bbl, mean of 3 horizons), with vs without the chart"),
        (f"{v.loc[with_c, 'h=20']:.2f} → {v.loc[blank, 'h=20']:.2f}",
         "20-day validation RMSE when the charts are replaced by an average chart"),
    ])
    st.write("The network does use the images: take them away and its error jumps. But a network trained without "
             "the chart branch is better still, so what it learns from the charts does not carry over to new years.")
    with st.expander("Details"):
        t = L.chart_table()
        if t is not None:
            st.dataframe(t.style.format(precision=3), width="stretch")
        st.caption("Mean price RMSE over the 1, 5 and 20 day horizons, forecasts averaged over 3 seeds "
                   "(main_model/chart_ablation.py). The later satellite x chart comparisons, with an LSTM and a "
                   "TDNN long memory, found no consistent gain either (main_model/README_comparisons.md).")

theme.footer(KEY)
