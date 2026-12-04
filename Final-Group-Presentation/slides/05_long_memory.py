"""Long and short memory: LSTM equations, the two windows on one forecast day, and the parameter budget."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import loaders as L
import theme

KEY = "05_long_memory"
theme.header(KEY)

cfg = L.config()
Ll, Ls = cfg["model"]["long_memory"]["lookback"], cfg["model"]["short_memory"]["lookback"]
left, right = st.columns([1, 1.35], gap="large")

with left:
    st.subheader("The LSTM cell")
    st.latex(r"""\begin{aligned}
    f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) && \text{forget gate}\\
    i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) && \text{input gate}\\
    o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) && \text{output gate}\\
    \tilde c_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c)\\
    c_t &= f_t \odot c_{t-1} + i_t \odot \tilde c_t\\
    h_t &= o_t \odot \tanh(c_t)
    \end{aligned}""")
    st.write("When the forget gate stays near 1, the cell state carries information across hundreds of steps: "
             "that is what lets the long branch hold a market regime for months, while the short branch only "
             "needs the last few weeks.")
    pc = L.param_counts()
    fig = go.Figure(go.Bar(x=list(pc.values()), y=list(pc.keys()), orientation="h",
                           marker_color=[theme.BLUE, theme.AQUA, theme.YELLOW, theme.CRUDE],
                           text=[f"{v:,}" for v in pc.values()], textposition="outside",
                           hovertemplate="%{y}: %{x:,} parameters<extra></extra>"))
    fig.update_layout(xaxis_title=f"Parameters (total {sum(pc.values()):,})", yaxis=dict(autorange="reversed"),
                      showlegend=False, margin=dict(r=60))
    theme.show(fig, height=240)

with right:
    st.subheader("What each branch reads on one forecast day")
    lv = L.levels()
    ret = L.returns()
    days = list(lv.index[Ll:])
    origin = st.select_slider("Forecast origin", options=days, value=days[days.index(
        lv.index[lv.index.get_indexer([pd.Timestamp("2026-03-06")], method="nearest")[0]])] if
        lv.index[-1] >= pd.Timestamp("2026-03-06") else days[-1], format_func=lambda d: f"{d:%d %b %Y}")
    pos = lv.index.get_loc(origin)
    long_w = lv.index[pos - Ll + 1: pos + 1]
    short_w = lv.index[pos - Ls + 1: pos + 1]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.16,
                        subplot_titles=(f"Long memory: last {Ll} days", f"Short memory: last {Ls} days"))
    fig.add_trace(go.Scatter(x=lv.index[max(0, pos - 2 * Ll):pos + 1], y=lv.WTI.iloc[max(0, pos - 2 * Ll):pos + 1],
                             line=dict(color=theme.MUTED, width=1), name="WTI"), 1, 1)
    fig.add_trace(go.Scatter(x=long_w, y=lv.WTI.loc[long_w], line=dict(color=theme.BLUE, width=2),
                             name="long window"), 1, 1)
    fig.add_trace(go.Scatter(x=short_w, y=lv.WTI.loc[short_w], line=dict(color=theme.AQUA, width=2),
                             name="WTI (short window)"), 2, 1)
    fig.add_trace(go.Scatter(x=short_w, y=lv.HZ_SAT_FLOW_MBD.loc[short_w], line=dict(color=theme.ORANGE, width=2,
                             dash="dot"), name="satellite flow, mbd", yaxis="y3"), 2, 1)
    fig.update_layout(yaxis3=dict(overlaying="y2", side="right", title="mbd", showgrid=False),
                      showlegend=True, legend=dict(orientation="h", y=-0.12))
    fig.update_yaxes(title_text="USD/bbl", row=1, col=1)
    fig.update_yaxes(title_text="USD/bbl", row=2, col=1)
    theme.show(fig, height=470)
    st.caption(f"The long branch reads {len(L.market_columns())} series (returns), the short branch WTI's return "
               "plus the five supply series and their availability flag.")

theme.footer(KEY)
