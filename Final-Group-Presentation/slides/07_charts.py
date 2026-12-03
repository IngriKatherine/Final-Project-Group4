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
         "extra neurons in the fusion layer, learned end to end with the two LSTMs.")

theme.footer(KEY)
