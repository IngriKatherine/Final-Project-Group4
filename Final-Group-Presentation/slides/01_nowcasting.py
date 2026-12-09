"""Slide 1, Nowcasting: closing the data gap. Opens with the project title and the team."""
import html

import streamlit as st

import content
import theme

KEY = "01_nowcasting"
_, S = theme._slide(KEY)
st.html(theme.rail(KEY))

names = " &middot; ".join(f"<strong>{html.escape(n)}</strong>" for n in content.TEAM)
st.html(f"""
<div class="title-hero" style="margin-bottom:0.6rem">
  <div class="by">{html.escape(content.PROJECT_TITLE)}<br>{html.escape(content.GROUP)}: {names}
  &middot; {html.escape(content.COURSE)}</div>
</div>
<h1 class="slide-headline">{html.escape(S["headline"])}</h1>
<p class="slide-lede">{html.escape(S["lede"])}</p>
""")

# ------------------------------------------------------------ visual: the timeline of one event ---
STEPS = [
    ("Day 0", "Event happens", "A port closes, a factory stops, a tanker turns back.", theme.INK),
    ("Same day", "A satellite sees it", "Images, ship tracking, card payments and web searches arrive daily.",
     theme.AQUA),
    ("1 to 3 months later", "Official data published", "GDP, trade and production statistics, revised later.",
     theme.MUTED),
]
cells = []
for i, (when, what, detail, color) in enumerate(STEPS):
    cells.append(f"""
    <div style="flex:1; background:{theme.SURFACE}; border:1px solid {theme.RULE}; border-top:5px solid {color};
                border-radius:6px; padding:0.8rem 1rem;">
      <div style="font-size:0.85rem; color:{color}; font-weight:700; text-transform:uppercase;
                  letter-spacing:0.04em">{html.escape(when)}</div>
      <div style="font-size:1.25rem; font-weight:700; margin:0.2rem 0">{html.escape(what)}</div>
      <div style="font-size:0.92rem; color:{theme.INK_2}">{html.escape(detail)}</div>
    </div>""")
    if i < len(STEPS) - 1:
        cells.append(f'<div style="align-self:center; font-size:1.8rem; color:{theme.MUTED}">&rarr;</div>')
st.html(f'<div style="display:flex; gap:0.7rem; margin:0.4rem 0 0.3rem">{"".join(cells)}</div>'
        f'<div style="font-size:0.9rem; color:{theme.INK_2}; margin-bottom:0.8rem">Nowcasting lives in the gap '
        f'between the second box and the third.</div>')

# ------------------------------------------------------------------------------- the argument ---
left, right = st.columns(2, gap="large")
with left:
    st.markdown(
        "**The problem.** Official statistics such as GDP, trade and production are often published **1 to 3 "
        "months** after the period they describe, and are revised later.\n\n"
        "**Why it matters.** Central banks set interest rates and run inflation targeting, and ministries plan "
        "fiscal spending, on that lagged picture. Decisions about the future rest on an outdated view of today.\n\n"
        "**Nowcasting** is estimating the present, or the very near future, before official numbers arrive.")
with right:
    st.markdown(
        "**New data sources** arrive daily, and deep learning turns them into economic measures:\n"
        "- night lights seen from space as a proxy for GDP\n"
        "- cars in parking lots as a proxy for retail activity\n"
        "- ships in ports as a proxy for trade\n"
        "- card payments and web searches for spending and sentiment")

theme.callout("<strong>Our project:</strong> we apply this idea to one of the most important prices in the "
              "economy, <strong>crude oil</strong>.")

with st.expander("References for the examples"):
    for r in content.NOWCASTING_REFS:
        st.write(f"- {r}")

theme.footer(KEY)
