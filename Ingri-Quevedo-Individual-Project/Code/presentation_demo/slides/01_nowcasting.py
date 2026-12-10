"""Slide 1, using deep learning to fill data gaps. Opens with the project title and the team."""
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import content
import loaders as L
import theme

KEY = "01_nowcasting"
_, S = theme._slide(KEY)
st.html(theme.rail(KEY))

DECK = Path(__file__).resolve().parents[1]
SAT_IMAGE = DECK / "demo" / "inputs" / "ship_counter" / "labelled_1_rgb.png"
CHART_EXAMPLES = DECK.parent / "Data" / "charts" / "examples.png"

names = " &middot; ".join(f"<strong>{html.escape(n)}</strong>" for n in content.TEAM)
st.html(f"""
<div class="title-hero" style="margin-bottom:0.6rem">
  <div class="by">{html.escape(content.PROJECT_TITLE)}<br>{html.escape(content.GROUP)}: {names}
  &middot; {html.escape(content.COURSE)}</div>
</div>
<h1 class="slide-headline">{html.escape(S["headline"])}</h1>
<p class="slide-lede">{html.escape(S["lede"])}</p>
""")

# Icons use the Material Symbols font (the same set Streamlit uses for :material/ icons).
ICON_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0');
.ms { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
      letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
      -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }
.pillars { display: flex; gap: 0.6rem; align-items: stretch; margin: 0.2rem 0 1.1rem; }
.pillar { flex: 1; background: var(--surface); border: 1px solid var(--rule); border-top: 6px solid var(--c);
          border-radius: 10px; padding: 1rem 1.1rem 1.05rem; }
.pillar .badge { width: 3rem; height: 3rem; border-radius: 50%; display: grid; place-items: center;
                 background: var(--soft); color: var(--c); margin-bottom: 0.6rem; }
.pillar .badge .ms { font-size: 1.8rem; }
.pillar .tag { font-size: 0.8rem; font-weight: 750; letter-spacing: 0.06em; text-transform: uppercase; color: var(--c); }
.pillar .big { font-stretch: 112%; font-weight: 760; font-size: 1.45rem; line-height: 1.12; margin: 0.2rem 0 0.35rem; }
.pillar .small { font-size: 0.95rem; color: var(--ink-2); }
.pillar-arrow { align-self: center; color: var(--muted); }
.pillar-arrow .ms { font-size: 2rem; }
.sources { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
.source { display: flex; gap: 0.75rem; align-items: center; background: var(--surface); border: 1px solid var(--rule);
          border-radius: 8px; padding: 0.75rem 0.9rem; }
.source .ms { font-size: 2rem; color: var(--c); }
.source .what { font-weight: 700; font-size: 1rem; }
.source .proxy { font-size: 0.88rem; color: var(--ink-2); }
.oil-callout { display: flex; align-items: center; gap: 1.1rem; padding: 1.1rem 1.3rem; margin-top: 0.6rem; }
.oil-callout p { font-size: 1.45rem; line-height: 1.35; max-width: none; }
.oil-icons { display: flex; gap: 0.35rem; flex-shrink: 0; }
.oil-icons .ms { font-size: 2.3rem; }
.sources-title { font-stretch: 108%; font-weight: 700; font-size: 1.1rem; margin: 0 0 0.55rem; }
</style>
"""

# ------------------------------------------------------- the three highlighted ideas ---
PILLARS = [
    ("The problem", "hourglass_bottom", theme.ORANGE, "Official data is 1 to 3 months late",
     "GDP, trade and production statistics, and they get revised."),
    ("Why it matters", "account_balance", theme.BLUE, "Decisions rest on an old picture",
     "Central banks set interest rates and ministries plan spending on lagged data."),
    ("Nowcasting", "satellite_alt", theme.AQUA, "Estimate the present",
     "Use data that arrives every day, before the official numbers are out."),
]
cards = []
for i, (tag, icon, color, big, small) in enumerate(PILLARS):
    cards.append(f"""
    <div class="pillar" style="--c:{color}; --soft:{theme.rgba(color, 0.13)}">
      <div class="badge"><span class="ms" aria-hidden="true">{icon}</span></div>
      <div class="tag">{html.escape(tag)}</div>
      <div class="big">{html.escape(big)}</div>
      <div class="small">{html.escape(small)}</div>
    </div>""")
    if i < len(PILLARS) - 1:
        cards.append('<div class="pillar-arrow"><span class="ms" aria-hidden="true">arrow_forward</span></div>')
st.html(ICON_CSS + f'<div class="pillars">{"".join(cards)}</div>')

# ------------------------------------------------- new data sources, with a real image ---
SOURCES = [
    ("nightlight", theme.YELLOW, "Night lights", "a proxy for GDP"),
    ("local_parking", theme.PURPLE, "Cars in parking lots", "a proxy for retail sales"),
    ("directions_boat", theme.BLUE, "Ships in ports", "a proxy for trade"),
    ("credit_card", theme.PINK, "Card payments, web searches", "spending and sentiment"),
]
img_col, src_col = st.columns([2, 3], gap="large", vertical_alignment="center")
with img_col:
    if SAT_IMAGE.exists():
        st.image(str(SAT_IMAGE), width="stretch",
                 caption="Satellite image of tankers near an oil coast: ships a deep learning model can count.")
with src_col:
    tiles = "".join(f"""
      <div class="source" style="--c:{color}">
        <span class="ms" aria-hidden="true">{icon}</span>
        <div><div class="what">{html.escape(what)}</div><div class="proxy">{html.escape(proxy)}</div></div>
      </div>""" for icon, color, what, proxy in SOURCES)
    st.html(ICON_CSS + '<div class="sources-title">Data that arrives daily, turned into economic measures</div>'
            f'<div class="sources">{tiles}</div>')

# ------------------------------------------------------------- our project: crude oil ---
OIL_ICONS = [("oil_barrel", theme.CRUDE), ("directions_boat", theme.BLUE), ("local_gas_station", theme.ORANGE),
             ("factory", theme.INK_2)]
icons = "".join(f'<span class="ms" style="color:{c}" aria-hidden="true">{i}</span>' for i, c in OIL_ICONS)
st.html(ICON_CSS + f"""
<div class="callout oil-callout">
  <div class="oil-icons">{icons}</div>
  <p><strong>Our project:</strong> we apply this idea to one of the most important prices in the economy,
     <strong>crude oil</strong>.</p>
</div>""")

lv = L.levels()
fig = go.Figure()
for col, label in (("WTI", "WTI"), ("BRENT", "Brent")):
    if col in lv:
        fig.add_trace(go.Scatter(x=lv.index, y=lv[col], mode="lines", name=label,
                                 line=dict(color=theme.SERIES_COLORS[col], width=1.3),
                                 hovertemplate="$%{y:.2f}"))
EVENTS = [("2008-07-03", "Peak $145, then the financial crisis"), ("2014-11-27", "OPEC price war"),
          ("2020-04-21", "COVID"), ("2022-03-08", "Russia invades Ukraine"), ("2026-02-28", "Hormuz closed")]
for i, (d, text) in enumerate(EVENTS):
    d = pd.Timestamp(d)
    if lv.index[0] <= d <= lv.index[-1]:
        fig.add_vline(x=d, line=dict(color=theme.MUTED, width=1, dash="dot"))
        fig.add_annotation(x=d, y=1.0 if i % 2 == 0 else 0.9, yref="paper", text=f"<b>{text}</b>",
                           showarrow=False, xanchor="left" if d < pd.Timestamp("2024-01-01") else "right",
                           xshift=4 if d < pd.Timestamp("2024-01-01") else -4,
                           font=dict(size=12, color=theme.INK), bgcolor=theme.rgba(theme.SURFACE, 0.85))
fig.update_layout(yaxis_title="USD per barrel", hovermode="x unified", margin=dict(t=30))
st.markdown(f"### Crude oil prices, {lv.index[0].year} to {lv.index[-1].year}")
theme.show(fig, height=380)

# ------------------------------------------------------- how our models see the price ---
if CHART_EXAMPLES.exists():
    st.image(str(CHART_EXAMPLES), width="stretch",
             caption="Examples of the 20-day WTI price charts our image model reads (brightness shows trading volume).")

with st.expander("References for the examples"):
    for r in content.NOWCASTING_REFS:
        st.write(f"- {r}")

theme.footer(KEY)
