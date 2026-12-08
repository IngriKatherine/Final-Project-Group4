"""Long and short memory: LSTM (and the tested DTDNN) equations in Hagan & Jafari notation, the two windows on
one forecast day, and the parameter budget. The long-memory tab follows model.long_memory.type in config.yaml."""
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
LSTM_EQ = r"""\begin{aligned}
        i(t) &= \mathrm{logsig}(IW^{i}p(t) + LW^{i}a(t-1) + b^{i})\\
        f(t) &= \mathrm{logsig}(IW^{f}p(t) + LW^{f}a(t-1) + b^{f})\\
        o(t) &= \mathrm{logsig}(IW^{o}p(t) + LW^{o}a(t-1) + b^{o})\\
        \tilde{c}(t) &= \mathrm{tansig}(IW^{c}p(t) + LW^{c}a(t-1) + b^{c})\\
        c(t) &= f(t)\odot c(t-1) + i(t)\odot \tilde{c}(t)\\
        a(t) &= o(t)\odot \mathrm{tansig}(c(t))
        \end{aligned}"""


def dtdnn_tab(td: dict, tested: bool):
    st.latex(r"""\begin{aligned}
        a^{1}(t) &= \mathrm{relu}\big(IW^{1}_{0}\,p(t) + IW^{1}_{1}\,p(t-1) + IW^{1}_{2}\,p(t-2) + b^{1}\big)\\
        a^{l}(t) &= \mathrm{relu}\big(\textstyle\sum_{k=0}^{2} LW^{l,l-1}_{k}\,a^{l-1}(t-k\,d_l) + b^{l}\big),
        \quad d_l = 2^{\,l-1}\\
        e_{\text{long}} &= \mathrm{tansig}\big(LW^{8,7}\,a^{7}(t) + b^{8}\big)
        \end{aligned}""")
    st.write(f"A distributed time-delay network: a tapped delay line between every layer. With dilations "
             f"{td.get('dilations')} the last layer sees {1 + (td.get('kernel_size', 3) - 1) * sum(td.get('dilations', [1]))} "
             "days, the whole 250-day window, with a finite memory and no feedback to keep stable.")
    if tested:
        st.caption("The alternative long memory, tested in every comparison (Code/main_model/README_comparisons.md).")


with left:
    lm = cfg["model"]["long_memory"]
    td = lm.get("tdnn", {})
    long_is_lstm = lm.get("type", "lstm") == "lstm"
    names = (["Long memory: LSTM", "Short memory: LSTM", "Tested: DTDNN"] if long_is_lstm
             else ["Long memory: DTDNN", "Short memory: LSTM"])
    tabs = st.tabs(names)
    with tabs[0]:
        if long_is_lstm:
            st.latex(LSTM_EQ)
            st.write("i, f and o are the input, feedback (forget) and output gates, each between 0 and 1; c̃ is the "
                     "candidate value written into the cell.")
            st.write(f"The same LSTM cell, stacked {lm['num_layers']} layers deep with {lm['hidden_size']} units, reads "
                     f"the last {Ll} days of the {len(L.market_columns())} market series; the second layer's last "
                     f"output a({Ll}) goes to the fusion layer. The gates decide how much of the past year to keep.")
        else:
            dtdnn_tab(td, tested=False)
    with tabs[1]:
        st.latex(LSTM_EQ)
        st.write("i, f and o are the input, feedback (forget) and output gates; c̃ is the candidate value. "
                 "The cell c(t) is the constant error carousel: when the feedback gate stays near 1 it carries "
                 "information across many steps without the gradient vanishing. The short branch needs the last "
                 "20 days of prices and satellite supply; its last output a(20) goes to the fusion layer.")
    if long_is_lstm:
        with tabs[2]:
            dtdnn_tab(td, tested=True)
    pc = L.param_counts()
    fig = go.Figure(go.Bar(x=list(pc.values()), y=list(pc.keys()), orientation="h",
                           marker_color=[theme.BLUE, theme.AQUA, theme.YELLOW, theme.CRUDE][:len(pc) - 1] + [theme.CRUDE],
                           text=[f"{v:,}" for v in pc.values()], textposition="outside",
                           hovertemplate="%{y}: %{x:,} parameters<extra></extra>"))
    fig.update_layout(xaxis_title=f"Parameters (total {sum(pc.values()):,})", yaxis=dict(autorange="reversed"),
                      showlegend=False, margin=dict(r=60))
    fig.update_xaxes(range=[0, max(pc.values()) * 1.3])        # room for the value labels outside the bars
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
                      showlegend=True, legend=dict(orientation="h", y=-0.2), margin=dict(b=60))
    fig.update_yaxes(title_text="USD/bbl", row=1, col=1)
    fig.update_yaxes(title_text="USD/bbl", row=2, col=1)
    theme.show(fig, height=500)
    supply_form = "levels" if cfg["data"].get("inputs", {}).get("supply", "growth") == "level" else "daily growth"
    st.caption(f"The long branch reads the daily growth of {len(L.market_columns())} series, the short branch "
               f"WTI's growth plus the five supply series (as {supply_form}) and their availability flag.")

theme.footer(KEY)
