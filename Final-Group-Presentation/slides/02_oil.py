"""Slide 2, Why oil is hard to forecast: inelastic demand, a cartel, the Hormuz shock, and the data gap."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "02_oil"
theme.header(KEY)

lv = L.levels()
left, right = st.columns([1, 1.25], gap="large")

with left:
    st.markdown(
        "**Inelastic demand.** Oil goes into transport, plastics, fertilizer and many basic products. When the "
        "price jumps, people still buy it, so **small supply changes cause large price swings**.\n\n"
        "**A cartel controls supply.** OPEC+ countries decide production quotas, and each decision moves the "
        "price.\n\n"
        + L.fill("**The latest shock.** The Strait of Hormuz closed in late February 2026. In our data, tanker "
                 "flow through the strait fell from **{ais_before} million barrels per day** (2019-2025) to "
                 "**about {ais_2026}**."))

with right:
    tab_flow, tab_price = st.tabs(["Tanker flow through Hormuz", "WTI price"])
    with tab_flow:
        if "HZ_AIS_FLOW_MBD" in lv:
            ais = lv["HZ_AIS_FLOW_MBD"].loc["2019":].groupby(lv.loc["2019":].index.year).mean().dropna()
            fig = go.Figure(go.Bar(x=[str(y) for y in ais.index], y=ais.values,
                                   marker_color=[theme.CRUDE if y == 2026 else theme.BLUE for y in ais.index],
                                   text=[f"{v:.0f}" for v in ais.values], textposition="outside",
                                   hovertemplate="%{x}: %{y:.1f} million bbl/day<extra></extra>"))
            fig.update_layout(yaxis_title="Million barrels per day (yearly mean)", showlegend=False,
                              yaxis_range=[0, ais.max() * 1.2])
            theme.show(fig, height=330)
            st.caption("Tanker oil flow through the Strait of Hormuz from ship tracking (IMF PortWatch, AIS).")
    with tab_price:
        sub = lv.loc["2019":]
        fig = go.Figure(go.Scatter(x=sub.index, y=sub.WTI, mode="lines", line=dict(color=theme.INK, width=1.4),
                                   hovertemplate="%{x|%d %b %Y}: $%{y:.2f}<extra></extra>"))
        for d, text in [("2020-04-20", "COVID"), ("2022-03-08", "Russia invades Ukraine"),
                        ("2026-02-28", "Hormuz closed")]:
            if pd.Timestamp(d) <= lv.index[-1]:
                fig.add_vline(x=pd.Timestamp(d), line=dict(color=theme.MUTED, width=1, dash="dot"))
                fig.add_annotation(x=pd.Timestamp(d), y=1, yref="paper", text=text, showarrow=False,
                                   xanchor="left", font=dict(size=11, color=theme.INK_2))
        fig.update_layout(yaxis_title="WTI, USD per barrel", showlegend=False)
        theme.show(fig, height=330)

st.subheader("The data gap")
st.html(f"""
<table style="width:100%; border-collapse:collapse; font-size:1rem">
  <thead><tr style="text-align:left; border-bottom:2px solid {theme.INK}">
    <th style="padding:0.4rem">Side of the market</th><th>Example variables</th><th>How often</th><th>Delay</th>
  </tr></thead>
  <tbody>
    <tr style="border-bottom:1px solid {theme.RULE}">
      <td style="padding:0.5rem 0.4rem"><strong>Demand</strong></td>
      <td>Treasury yields, interest rates, dollar index, S&amp;P 500, gold</td>
      <td>Daily</td><td style="color:{theme.AQUA}; font-weight:700">None</td></tr>
    <tr style="border-bottom:1px solid {theme.RULE}">
      <td style="padding:0.5rem 0.4rem"><strong>Supply</strong></td>
      <td>Oil production and exports of OPEC (Organization of the Petroleum Exporting Countries) members, from
          OPEC's monthly reports</td>
      <td>Monthly</td><td style="color:{theme.CRUDE}; font-weight:700">Weeks to months</td></tr>
  </tbody>
</table>""")

theme.callout("<strong>Our bet:</strong> a <strong>daily measure of supply</strong> would fill the missing half "
              "of the picture.")

theme.footer(KEY)
