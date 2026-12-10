"""Slide 4, Counting ships from space: the data and its sources, how the labels were made, how the detector was
trained, how boxes become barrels, and the live ship counter (demo/ui.py). The supply series is in the second tab."""
import html

import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme
from demo import ui

KEY = "04_ships"
theme.header(KEY)

m = L.detector_metrics()
s1, s2 = m.get("ai2_coco", {}), m.get("hormuz_ft", {})
n1 = f"{s1['n_train']:,}" if s1 else "15,000"
n1v = f"{s1['n_val']:,}" if s1 else "2,000"
n2, n2v = (s2["n_train"], s2["n_val"]) if s2 else (200, 40)
n2t = s2["test"]["n_images"] if s2.get("test") else 60

st.html(f"""
<style>
.pipe {{ display: flex; align-items: stretch; gap: 0.4rem; margin: 0.2rem 0 1.4rem; }}
.pipe .step {{ flex: 1; background: var(--surface); border: 1px solid var(--rule); border-radius: 10px;
               padding: 0.8rem 0.7rem; text-align: center; }}
.pipe .step .ms {{ font-size: 2.1rem; color: var(--c); }}
.pipe .step .h {{ font-weight: 750; font-size: 1rem; margin-top: 0.3rem; }}
.pipe .step .d {{ font-size: 0.86rem; color: var(--ink-2); margin-top: 0.15rem; line-height: 1.35; }}
.pipe .arr {{ align-self: center; color: var(--muted); }}
.pipe .arr .ms {{ font-size: 1.6rem; }}
.sec {{ display: flex; align-items: center; gap: 0.55rem; margin: 0.4rem 0 0.6rem; }}
.sec .ms {{ font-size: 1.6rem; color: var(--crude); }}
.sec .t {{ font-stretch: 110%; font-weight: 750; font-size: 1.35rem; }}
.cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin-bottom: 1.2rem; }}
.card {{ background: var(--surface); border: 1px solid var(--rule); border-top: 5px solid var(--c);
         border-radius: 10px; padding: 0.95rem 1.05rem; }}
.card .top {{ display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.15rem; }}
.card .top .ms {{ font-size: 1.7rem; color: var(--c); }}
.card .name {{ font-weight: 750; font-size: 1.08rem; line-height: 1.25; }}
.card .who {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 0.5rem; }}
.card ul {{ margin: 0; padding-left: 1.1rem; font-size: 0.93rem; }}
.card li {{ margin-bottom: 0.25rem; line-height: 1.4; }}
.card .note {{ margin-top: 0.55rem; padding-top: 0.5rem; border-top: 1px solid var(--rule);
               font-size: 0.86rem; color: var(--ink-2); }}
.lab {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; margin-bottom: 1.2rem; }}
.flow {{ display: flex; flex-direction: column; gap: 0.35rem; }}
.flow .row {{ display: flex; gap: 0.6rem; align-items: flex-start; font-size: 0.93rem; line-height: 1.4; }}
.flow .num {{ flex-shrink: 0; width: 1.6rem; height: 1.6rem; border-radius: 50%; background: var(--c); color: #fff;
              display: grid; place-items: center; font-weight: 700; font-size: 0.85rem; }}
.metric {{ display: inline-flex; flex-direction: column; margin: 0.5rem 1.4rem 0 0; }}
.metric .v {{ font-stretch: 112%; font-weight: 780; font-size: 1.9rem; line-height: 1; color: var(--c);
              font-variant-numeric: tabular-nums; }}
.metric .k {{ font-size: 0.8rem; color: var(--ink-2); margin-top: 0.2rem; }}
</style>""")


def esc(s: str) -> str:
    return html.escape(s)


# ------------------------------------------------------------------- the pipeline at a glance ---
PIPE = [("satellite_alt", theme.BLUE, "Satellite image", "Sentinel-2, 10 m pixels"),
        ("center_focus_strong", theme.AQUA, "Detect ships", "Faster R-CNN draws a box per ship"),
        ("straighten", theme.PURPLE, "Measure length", "150 m or more = tanker"),
        ("oil_barrel", theme.CRUDE, "Barrels", "size → tonnes → barrels of capacity"),
        ("show_chart", theme.ORANGE, "Daily supply", "checked against AIS ship tracking")]
steps = []
for i, (icon, c, h, d) in enumerate(PIPE):
    steps.append(f'<div class="step" style="--c:{c}"><span class="ms" aria-hidden="true">{icon}</span>'
                 f'<div class="h">{esc(h)}</div><div class="d">{esc(d)}</div></div>')
    if i < len(PIPE) - 1:
        steps.append('<div class="arr"><span class="ms" aria-hidden="true">arrow_forward</span></div>')
st.html(f'<div class="pipe">{"".join(steps)}</div>')

# ----------------------------------------------------------------------- the data and sources ---
st.html(f"""
<div class="sec"><span class="ms" aria-hidden="true">database</span><span class="t">The data and where it comes from</span></div>
<div class="cards">
  <div class="card" style="--c:{theme.BLUE}">
    <div class="top"><span class="ms" aria-hidden="true">public</span><div class="name">Sentinel-2 satellite images</div></div>
    <div class="who">European Space Agency (ESA), Copernicus programme</div>
    <ul>
      <li>Two satellites photograph every coast at <strong>10 m per pixel</strong>.</li>
      <li>We use red, green and blue, plus near-infrared and the cloud mask to skip cloudy water.</li>
      <li>Area: the Strait of Hormuz, 56&ndash;57&deg;E, 26.15&ndash;27&deg;N, <strong>Jan 2023 to Nov 2026</strong>.</li>
    </ul>
    <div class="note">Downloaded free from the <strong>Element 84 Earth Search</strong> catalogue on AWS Open Data
      (Sentinel-2 Level-2A, surface reflectance).</div>
  </div>
  <div class="card" style="--c:{theme.AQUA}">
    <div class="top"><span class="ms" aria-hidden="true">sailing</span><div class="name">Ai2 Sentinel-2 vessel dataset</div></div>
    <div class="who">Allen Institute for AI (Ai2)</div>
    <ul>
      <li>About <strong>43,000</strong> Sentinel-2 image patches from oceans worldwide, with about
          <strong>37,000 ships marked by hand</strong> by Ai2's annotators.</li>
      <li>We cut them into 512 &times; 512 px chips: <strong>{n1}</strong> for training (half of them with ships)
          and <strong>{n1v}</strong> for validation.</li>
    </ul>
    <div class="note"><strong>What is Ai2?</strong> A non-profit AI research institute in Seattle, founded in 2014 by
      Microsoft co-founder Paul Allen. Its <strong>Skylight</strong> team uses satellites to track ships and fight
      illegal fishing, and it publishes its labelled data for free.</div>
  </div>
  <div class="card" style="--c:{theme.ORANGE}">
    <div class="top"><span class="ms" aria-hidden="true">cell_tower</span><div class="name">IMF PortWatch (AIS)</div></div>
    <div class="who">International Monetary Fund and University of Oxford</div>
    <ul>
      <li>Daily tanker transits through Hormuz, built from <strong>AIS</strong>: the radio transponders ships use
          to broadcast their position.</li>
      <li>Not used to train the detector. We use it to turn ship counts into barrels per day (2023&ndash;2025)
          and to check our series.</li>
    </ul>
    <div class="note">AIS can be switched off, a satellite photo cannot, which is why an image-based count is
      useful in a crisis.</div>
  </div>
</div>""")

# ------------------------------------------------------------------------- how the labels were made ---
st.html(f"""
<div class="sec"><span class="ms" aria-hidden="true">label</span><span class="t">How the labels were made</span></div>
<div class="lab">
  <div class="card" style="--c:{theme.AQUA}">
    <div class="top"><span class="ms" aria-hidden="true">touch_app</span><div class="name">Ai2 chips: points drawn by people</div></div>
    <div class="flow" style="--c:{theme.AQUA}; margin-top:0.5rem">
      <div class="row"><div class="num">1</div><div>Ai2's annotators clicked the <strong>centre of every ship</strong> in each image.</div></div>
      <div class="row"><div class="num">2</div><div>A detector needs boxes, so we drew a <strong>20 &times; 20 px square
           (200 m)</strong> around each point.</div></div>
      <div class="row"><div class="num">3</div><div>Because the boxes are approximate, a detection counts as correct when its
           centre is within <strong>10 px (100 m)</strong> of a label.</div></div>
    </div>
  </div>
  <div class="card" style="--c:{theme.CRUDE}">
    <div class="top"><span class="ms" aria-hidden="true">crop</span><div class="name">Hormuz chips: boxes from our own model</div></div>
    <div class="flow" style="--c:{theme.CRUDE}; margin-top:0.5rem">
      <div class="row"><div class="num">1</div><div>We cut <strong>300 chips</strong> from our Hormuz images, half before and half
           after the 28 Feb 2026 closure, centred on likely ships.</div></div>
      <div class="row"><div class="num">2</div><div>The stage-1 detector drew the boxes (<strong>pre-annotations</strong>).</div></div>
      <div class="row"><div class="num">3</div><div>Split <strong>by date</strong>, so a test image is never seen in training:
           {n2} train, {n2v} validation, {n2t} test.</div></div>
    </div>
  </div>
</div>""")

# ---------------------------------------------------------------------------- how it was trained ---
def metric(v: str, k: str) -> str:
    return f'<div class="metric"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div></div>'


m1 = metric(f"{s1['val']['ap']:.2f}", "Validation AP (Average Precision)") if s1 else ""
m2 = ""
if s2:
    m2 = metric(f"{s2['val']['ap']:.2f}", "Validation AP (Average Precision)")
    if s2.get("test"):
        m2 += metric(f"{s2['test']['ap']:.2f}", "Test AP") + metric(f"{s2['test']['recall']:.0%}", "Test recall")
st.html(f"""
<div class="sec"><span class="ms" aria-hidden="true">model_training</span>
  <span class="t">How it was trained: Faster R-CNN, transfer learning in two stages</span></div>
<div class="lab">
  <div class="card" style="--c:{theme.AQUA}">
    <div class="top"><span class="ms" aria-hidden="true">counter_1</span><div class="name">Stage 1: learn what a ship looks like from space</div></div>
    <ul style="margin-top:0.5rem">
      <li>Start from <strong>COCO weights</strong>: a detector already trained on the
          <strong>Common Objects in Context (COCO) dataset</strong> of everyday photos.</li>
      <li>Train on {n1} Ai2 chips from oceans worldwide.</li>
    </ul>
    {m1}
  </div>
  <div class="card" style="--c:{theme.CRUDE}">
    <div class="top"><span class="ms" aria-hidden="true">counter_2</span><div class="name">Stage 2: specialise on the Strait of Hormuz</div></div>
    <ul style="margin-top:0.5rem">
      <li>Start from stage 1's best epoch and fine-tune on {n2} Hormuz chips.</li>
      <li>The Hormuz labels come from stage 1, so these scores measure agreement with stage 1.</li>
    </ul>
    {m2}
  </div>
</div>""")

tab_demo, tab_series = st.tabs([":material/play_circle: Live demo: ship counter",
                                ":material/show_chart: The supply series"])
with tab_demo:
    st.caption("Pick a place, show the image from **before** the 28 Feb 2026 closure, then switch to **after**. "
               "The stored result of the same model is shown at once; \"Run the detector live\" takes 15-40 s "
               "per image on this laptop.")
    ui.ship_counter()

with tab_series:
    w = L.sat_vs_ais()
    if w is None:
        theme.pending("No supply series yet.", "python input_models/satellite/s07_calibrate_and_export.py")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w.index, y=w.sat_flow_mbd, name="Satellite (our detector)", mode="lines+markers",
                                 line=dict(color=theme.AQUA, width=2), marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=w.index, y=w.ais_flow_mbd, name="AIS ship tracking (PortWatch)", mode="lines",
                                 line=dict(color=theme.MUTED, width=1.5)))
        fig.add_vline(x=L.HORMUZ_CLOSURE, line=dict(color=theme.CRUDE, width=1.5, dash="dash"))
        fig.add_annotation(x=L.HORMUZ_CLOSURE, y=1, yref="paper", text="28 Feb 2026: strait closed", showarrow=False,
                           xanchor="left", font=dict(color=theme.CRUDE))
        fig.update_layout(yaxis_title="Tanker oil flow, million barrels per day", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.15))
        theme.show(fig, height=400)
        cal = L.sat_calibration()
        st.caption("Weekly oil flow through the strait. A scale factor fitted on 2023-2025 PortWatch data turns the "
                   "satellite snapshots into a daily flow, the short-memory branch's supply input."
                   + (f" Both series show the closure as a clear drop in level; week to week they are not "
                      f"correlated (r = {cal['pearson']:.2f}, 2023-2025)." if cal else ""))

theme.footer(KEY)
