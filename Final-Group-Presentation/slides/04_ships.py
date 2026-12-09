"""Slide 4, Counting ships from space: how the detector was trained, how boxes become barrels, and the live ship
counter (demo/ui.py). The supply series it produces is in the second tab."""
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
n2 = f"{s2['n_train']:,}" if s2 else "200"

left, right = st.columns(2, gap="large")
with left:
    st.subheader("How it was trained")
    st.markdown(
        "- **Model:** Faster R-CNN, trained in two stages (transfer learning).\n"
        f"- **Stage 1:** start from COCO weights and train on {n1} Ai2 Sentinel-2 vessel chips."
        + (f" Validation AP **{s1['val']['ap']:.2f}**." if s1 else "") + "\n"
        f"- **Stage 2:** fine-tune on {n2} chips of the Strait of Hormuz."
        + (f" Test AP **{s2['test']['ap']:.2f}**, recall **{s2['test']['recall']:.0%}**." if s2.get("test") else "")
        + "\n- **Data:** Sentinel-2 images of the strait, 2023-2026, from the Element 84 catalogue on AWS.")
    st.caption("The Hormuz chip labels are stage 1's boxes, not yet corrected by hand, so the stage-2 scores "
               "measure agreement with stage 1.")
with right:
    st.subheader("From boxes to supply")
    st.markdown(
        "1. Detect each ship and measure its length.\n"
        "2. Ships of **150 m or more** count as tankers.\n"
        "3. Tanker size → tonnes → **barrels of capacity**.\n"
        "4. Build a daily series and check it against IMF PortWatch ship tracking (AIS).")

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
