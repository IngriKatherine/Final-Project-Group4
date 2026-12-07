"""Data: sources, the supply series, and an explorer of every input."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "04_data"
theme.header(KEY)

lv = L.levels()
tr, va = L.split_dates()
n_ch = len(c[0]) if (c := L.charts()) else 0
theme.figures([(f"{len(lv):,}", f"business days, {lv.index[0]:%Y}-{lv.index[-1]:%Y}"),
               (f"{len(L.market_columns())}", "market series (long memory)"),
               (f"{len(L.SUPPLY_COLUMNS)}", "Hormuz supply series (short memory)"),
               (f"{n_ch:,}", "chart images (CNN)")])

tab_src, tab_exp, tab_corr = st.tabs(["Sources", "Explore", "Correlations"])
with tab_src:
    st.dataframe(L.series_sources(), hide_index=True, width="stretch")
    st.caption(f"Split by forecast date: train to {tr:%d %b %Y}, validation to {va:%d %b %Y}, test after. "
               "Means and standard deviations for scaling come from the training years only.")

with tab_exp:
    cols = [c for c in lv.columns if c != "HZ_SAT_AVAILABLE"]
    pick = st.multiselect("Series", cols, default=["WTI", "BRENT", "HZ_SAT_FLOW_MBD"], format_func=L.label)
    mode = st.segmented_control("Scale", ["Levels", "Indexed to 100"], default="Indexed to 100", required=True)
    start = st.select_slider("From", options=list(range(lv.index[0].year, lv.index[-1].year + 1)),
                             value=2022)
    sub = lv.loc[str(start):, pick]
    fig = go.Figure()
    for c in pick:
        y = sub[c] / sub[c].iloc[0] * 100 if mode == "Indexed to 100" and sub[c].iloc[0] else sub[c]
        fig.add_trace(go.Scatter(x=sub.index, y=y, name=L.label(c), mode="lines", line=dict(width=1.4)))
    theme.add_split_bands(fig, start=sub.index[0])
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.15))
    theme.show(fig, height=420)
    st.caption("The satellite series start in January 2023. Before that they are held at their first value and the "
               "flag 'satellite data available' is 0, so the network knows when supply is observed.")

with tab_corr:
    ret = L.returns()
    corr = ret.corr().loc[:, "WTI"].drop("WTI").sort_values()
    fig = go.Figure(go.Bar(x=corr.values, y=[L.label(c) for c in corr.index], orientation="h",
                           marker_color=np.where(corr.values > 0, theme.BLUE, theme.ORANGE),
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="Correlation of daily returns with WTI", xaxis_range=[-1, 1])
    theme.show(fig, height=420)
    st.caption("Only Brent and energy stocks move closely with WTI day to day; the long-memory time-delay network looks for "
               "slower relationships across 250 days.")

theme.footer(KEY)
