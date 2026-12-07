"""Title slide: the project, the team, the goal, and twenty years of WTI."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import content
import loaders as L
import theme

KEY = "01_title"
st.html(theme.rail(KEY))

names = " &middot; ".join(f"<strong>{html.escape(n)}</strong>" for n in content.TEAM)
st.html(f"""
<div class="title-hero">
  <h1>{html.escape(content.PROJECT_TITLE)}</h1>
  <div class="by">{html.escape(content.GROUP)}: {names}<br>{html.escape(content.COURSE)}</div>
</div>
""")

lv = L.levels()
wti = lv["WTI"]
fig = go.Figure(go.Scatter(x=wti.index, y=wti.values, mode="lines", line=dict(color=theme.INK, width=1.4),
                           hovertemplate="%{x|%d %b %Y}<br>$%{y:.2f} per barrel<extra></extra>"))
theme.add_split_bands(fig)


def mark(date, text, ay):
    d = wti.index[wti.index.get_indexer([pd.Timestamp(date)], method="nearest")[0]]
    fig.add_annotation(x=d, y=wti[d], text=text, showarrow=True, arrowhead=0, arrowwidth=1,
                       arrowcolor=theme.MUTED, ax=0, ay=ay, font=dict(size=12, color=theme.INK_2),
                       bgcolor="rgba(255,255,255,0.85)")


mark(wti.loc[:"2009"].idxmax(), f"July 2008: ${wti.loc[:'2009'].max():.0f}", -30)
mark(wti.loc["2020"].idxmin(), "April 2020 crash", 30)
mark(wti.loc["2022"].idxmax(), "2022 invasion spike", -30)
if wti.index[-1] >= pd.Timestamp("2026-03-01"):
    mark(wti.loc["2026-02-28":"2026-06-30"].idxmax(), "2026 Hormuz closure", -30)
fig.update_layout(height=340, showlegend=False, margin=dict(l=12, r=12, t=24, b=12),
                  yaxis_title="WTI spot, USD per barrel", xaxis=dict(showgrid=False))
theme.show(fig)

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.html(f'<div class="callout"><p class="question">{html.escape(content.GOAL)}</p></div>')
    st.write("One network with two memories: a time-delay network that reads a year of market drivers, and an "
             "LSTM that reads the last month of prices and oil supply measured from satellite images. Both learn "
             "the daily growth of the price, which is turned back into a price forecast.")
with right:
    cfg = L.config()
    tr, va = L.split_dates()
    rows = [
        ("Target", "WTI spot price, USD per barrel"),
        ("Inputs", f"{len(L.market_columns())} market series, Hormuz supply from Sentinel-2"),
        ("Split", f"train {lv.index[0]:%Y}-{tr:%Y}, validation {va:%Y}, test {va.year + 1}"),
        ("Horizons", ", ".join(map(str, cfg["model"]["horizons"])) + " business days ahead"),
        ("Training", f"backpropagation, {cfg['training']['optimizer'].upper()}, "
                     f"performance index: {L.METRIC_LABELS[cfg['training']['performance_index']]}"),
    ]
    st.html('<dl class="spec">' + "".join(f"<dt>{k}</dt><dd>{html.escape(v)}</dd>" for k, v in rows) + "</dl>")

theme.footer(KEY)
