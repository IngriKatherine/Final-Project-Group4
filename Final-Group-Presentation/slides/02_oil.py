"""Slide 2, Why oil is hard to forecast: inelastic demand, a cartel, the Hormuz shock, and the data gap."""
import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "02_oil"
theme.header(KEY)

# Icons use the Material Symbols font (the same set Streamlit uses for :material/ icons).
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0');
.ms {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
      letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
      font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }}
.sec-head {{ display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 0.5rem; }}
.sec-head .badge {{ width: 2.4rem; height: 2.4rem; border-radius: 50%; display: grid; place-items: center;
                    background: var(--soft); color: var(--c); }}
.sec-head .badge .ms {{ font-size: 1.45rem; }}
.sec-head .t {{ font-stretch: 110%; font-weight: 750; font-size: 1.3rem; }}
.sec-text {{ font-size: 1.02rem; color: var(--ink-2); margin: 0 0 0.7rem; max-width: 60ch; }}
.products {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.45rem; }}
.product {{ display: flex; align-items: center; gap: 0.5rem; background: var(--surface); border: 1px solid var(--rule);
            border-radius: 8px; padding: 0.5rem 0.65rem; font-size: 0.93rem; font-weight: 600; }}
.product .ms {{ font-size: 1.4rem; color: {theme.CRUDE}; }}
.panel {{ background: var(--surface); border: 1px solid var(--rule); border-top: 5px solid var(--c);
          border-radius: 10px; padding: 1rem 1.1rem; height: 100%; }}
.country {{ display: inline-block; padding: 0.2rem 0.6rem; margin: 0 0.3rem 0.4rem 0; border-radius: 999px;
            font-size: 0.9rem; font-weight: 600; }}
.country.opec {{ background: {theme.CRUDE}; color: #fff; }}
.country.plus {{ background: {theme.CRUDE_SOFT}; color: {theme.INK}; border: 1px solid #E5C9A3; }}
.group-label {{ font-size: 0.8rem; font-weight: 750; letter-spacing: 0.05em; text-transform: uppercase;
                color: var(--ink-2); margin: 0.5rem 0 0.35rem; }}
.shock-nums {{ display: flex; align-items: center; gap: 0.8rem; margin: 0.6rem 0 0.5rem; }}
.shock-nums .n {{ font-stretch: 112%; font-weight: 780; font-size: 2.1rem; line-height: 1; font-variant-numeric: tabular-nums;
                  white-space: nowrap; }}
.shock-nums .k {{ font-size: 0.85rem; color: var(--ink-2); margin-top: 0.2rem; }}
.shock-nums .arrow .ms {{ font-size: 2rem; color: {theme.MUTED}; }}
table.gap {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 1.02rem; }}
table.gap th {{ text-align: left; padding: 0.55rem 0.8rem; border-bottom: 2px solid {theme.INK};
                font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-2); }}
table.gap td {{ padding: 0.75rem 0.8rem; border-bottom: 1px solid {theme.RULE}; vertical-align: middle; line-height: 1.45; }}
table.gap .side {{ display: flex; align-items: center; gap: 0.5rem; font-weight: 700; }}
table.gap .side .ms {{ font-size: 1.5rem; }}
table.gap .pill {{ display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px; font-weight: 700; font-size: 0.92rem; }}
</style>
"""
st.html(CSS)


def sec_head(icon: str, title: str, color: str) -> str:
    return (f'<div class="sec-head" style="--c:{color}; --soft:{theme.rgba(color, 0.13)}">'
            f'<div class="badge"><span class="ms" aria-hidden="true">{icon}</span></div>'
            f'<div class="t">{html.escape(title)}</div></div>')


# ------------------------------------------------------------------ 1. inelastic demand ---
PRODUCTS = [
    ("local_gas_station", "Gasoline and diesel"), ("flight", "Flights"), ("restaurant", "Food"),
    ("agriculture", "Fertilizer"), ("local_shipping", "Shipping and delivery"), ("directions_bus", "Public transport"),
    ("heat_pump", "Heating"), ("bolt", "Electricity"), ("checkroom", "Clothing (synthetic fibres)"),
    ("recycling", "Plastics and packaging"), ("medication", "Medicines"), ("add_road", "Roads (asphalt)"),
]
left, right = st.columns([1.15, 1], gap="large")
with left:
    tiles = "".join(f'<div class="product"><span class="ms" aria-hidden="true">{i}</span>{html.escape(t)}</div>'
                    for i, t in PRODUCTS)
    st.html(sec_head("trending_up", "Inelastic demand", theme.ORANGE)
            + '<p class="sec-text">Oil goes into almost everything we buy. When its price jumps, people still need '
              'it, so <strong>a small cut in supply causes a large price swing</strong>, and these prices follow:</p>'
            + f'<div class="products">{tiles}</div>')

with right:
    # Simulated supply and demand: a steep (inelastic) demand curve and a small leftward supply shift.
    q = np.linspace(92, 106, 400)
    demand = 80 + 40 * (100 - q)             # steep: quantity barely reacts to price
    supply0 = 80 + 8 * (q - 100)             # flatter supply
    supply1 = 80 + 8 * (q - 95)              # supply cut by 5% at every price
    q0, p0 = 100, 80
    q1 = (4000 + 8 * 95) / 48                # where demand meets the new supply
    p1 = 80 + 40 * (100 - q1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=q, y=demand, name="Demand (steep)", line=dict(color=theme.INK, width=3)))
    fig.add_trace(go.Scatter(x=q, y=supply0, name="Supply before", line=dict(color=theme.BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=q, y=supply1, name="Supply after a small cut",
                             line=dict(color=theme.ORANGE, width=2.5, dash="dash")))
    for qq, pp, c in [(q0, p0, theme.BLUE), (q1, p1, theme.ORANGE)]:
        fig.add_shape(type="line", x0=92, x1=qq, y0=pp, y1=pp, line=dict(color=c, width=1, dash="dot"))
        fig.add_trace(go.Scatter(x=[qq], y=[pp], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=11, color=c, line=dict(color="#fff", width=2))))
    fig.add_annotation(x=92.2, y=(p0 + p1) / 2, text=f"<b>Price +{(p1 / p0 - 1):.0%}</b>", showarrow=False,
                       xanchor="left", font=dict(size=15, color=theme.ORANGE))
    fig.add_annotation(x=99, y=10, text="<b>Supply cut by 5%</b>", showarrow=False,
                       font=dict(size=14, color=theme.INK_2))
    fig.update_traces(hoverinfo="skip", selector=dict(mode="lines"))
    fig.update_layout(xaxis=dict(title="Quantity of oil", range=[92, 106], showticklabels=False),
                      yaxis=dict(title="Price", range=[0, 160], showticklabels=False),
                      legend=dict(y=1.02), margin=dict(t=30))
    theme.show(fig, height=360)
    st.caption(f"Simulated illustration: because demand is steep, a 5% cut in supply raises the price by about "
               f"{p1 / p0 - 1:.0%}.")

# --------------------------------------------------------- 2. the cartel and 3. the shock ---
OPEC = ["Saudi Arabia", "Iraq", "Iran", "United Arab Emirates", "Kuwait", "Venezuela", "Nigeria", "Libya",
        "Algeria", "Congo", "Gabon", "Equatorial Guinea"]
OPEC_PLUS = ["Russia", "Kazakhstan", "Mexico", "Oman", "Azerbaijan", "Malaysia", "Bahrain", "Brunei", "Sudan",
             "South Sudan"]
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    members = "".join(f'<span class="country opec">{html.escape(c)}</span>' for c in OPEC)
    partners = "".join(f'<span class="country plus">{html.escape(c)}</span>' for c in OPEC_PLUS)
    st.html(f'<div class="panel" style="--c:{theme.CRUDE}">'
            + sec_head("groups", "A cartel controls supply", theme.CRUDE)
            + '<p class="sec-text">OPEC+ sets production quotas, and each decision moves the price.</p>'
            + f'<div class="group-label">OPEC members ({len(OPEC)})</div>{members}'
            + f'<div class="group-label">OPEC+ partners ({len(OPEC_PLUS)})</div>{partners}</div>')
with c2:
    before, after = L.fill("{ais_before}"), L.fill("{ais_2026}")
    st.html(f'<div class="panel" style="--c:{theme.ORANGE}">'
            + sec_head("sailing", "The latest shock", theme.ORANGE)
            + '<p class="sec-text">The <strong>Strait of Hormuz</strong> closed in late February 2026. Tanker oil '
              'flow through the strait:</p>'
            + f'''<div class="shock-nums">
                    <div><div class="n">{html.escape(before)}</div><div class="k">million barrels/day<br>2019 to 2025</div></div>
                    <div class="arrow"><span class="ms" aria-hidden="true">arrow_forward</span></div>
                    <div><div class="n" style="color:{theme.ORANGE}">{html.escape(after)}</div>
                         <div class="k">million barrels/day<br>2026</div></div>
                  </div>'''
            + f'<div style="font-size:0.85rem; color:{theme.MUTED}">Ship tracking (IMF PortWatch, AIS).</div></div>')

# ------------------------------------------------------------------------- 4. the data gap ---
st.html(sec_head("hourglass_bottom", "The data gap", theme.BLUE) + f"""
<table class="gap">
  <colgroup><col style="width:16%"><col style="width:52%"><col style="width:14%"><col style="width:18%"></colgroup>
  <thead><tr><th>Side of the market</th><th>Example variables</th><th>How often</th><th>Delay</th></tr></thead>
  <tbody>
    <tr>
      <td><div class="side"><span class="ms" style="color:{theme.AQUA}" aria-hidden="true">shopping_cart</span>Demand</div></td>
      <td>Treasury yields, interest rates, dollar index, S&amp;P 500, gold</td>
      <td>Daily</td>
      <td><span class="pill" style="background:#DDF2E6; color:#0B5E36">None</span></td></tr>
    <tr>
      <td><div class="side"><span class="ms" style="color:{theme.CRUDE}" aria-hidden="true">oil_barrel</span>Supply</div></td>
      <td>Oil production and exports of OPEC members, from OPEC's monthly reports</td>
      <td>Monthly</td>
      <td><span class="pill" style="background:{theme.CRUDE_SOFT}; color:#7A4D00">Weeks to months</span></td></tr>
  </tbody>
</table>""")

theme.footer(KEY)
