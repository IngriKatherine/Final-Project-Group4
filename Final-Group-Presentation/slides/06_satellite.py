"""Ships from space: the detector, its accuracy, and the Hormuz supply series it produces."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "06_satellite"
theme.header(KEY)

m = L.detector_metrics()
ft = m.get("hormuz_ft", {})
items = []
if "ai2_coco" in m:
    items.append((f"{m['ai2_coco']['val']['ap']:.2f}", "average precision, Ai2 vessels (validation)"))
if ft.get("test"):
    items += [(f"{ft['test']['ap']:.2f}", "average precision, Hormuz test chips (vs stage-1 pre-annotations)"),
              (f"{ft['test']['recall']:.0%}", "recall, Hormuz test chips (vs stage-1 pre-annotations)")]
sat = L.sat_series()
if sat is not None:
    items.append((f"{sat['transit_n_large'].notna().sum()}", "clear satellite dates since 2023"))
theme.figures(items)

tab_series, tab_det, tab_pipe = st.tabs(["Supply series", "Detector", "Pipeline"])

with tab_series:
    w = L.sat_vs_ais()
    if w is None:
        theme.pending("No supply series yet.", "python input_models/satellite/s07_calibrate_and_export.py")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w.index, y=w.sat_flow_mbd, name="Satellite (our detector)", mode="lines+markers",
                                 line=dict(color=theme.AQUA, width=2), marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=w.index, y=w.ais_flow_mbd, name="AIS transponders (PortWatch)", mode="lines",
                                 line=dict(color=theme.MUTED, width=1.5)))
        fig.add_vline(x=L.HORMUZ_CLOSURE, line=dict(color=theme.CRUDE, width=1.5, dash="dash"))
        fig.add_annotation(x=L.HORMUZ_CLOSURE, y=1, yref="paper", text="28 Feb 2026: strait closed", showarrow=False,
                           xanchor="left", font=dict(color=theme.CRUDE))
        fig.update_layout(yaxis_title="Tanker oil flow, million barrels per day", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.15))
        theme.show(fig, height=420)
        st.caption("Weekly oil flow through the strait. Ship size from the detector is turned into deadweight "
                   "tonnes and barrels; a scale factor fitted on 2023-2025 PortWatch data converts the snapshot "
                   "into a daily flow. These daily values are the short-memory branch's supply inputs.")
        cal = L.sat_calibration()
        if cal:
            theme.callout(
                f"<strong>What the satellite does and does not measure.</strong> The scale factor only matches the "
                f"average level to AIS (k = {cal['k']:.2f} per day). Week by week the two series are uncorrelated "
                f"(r = {cal['pearson']:.2f} over {cal['n']} weeks of 2023-2025, {cal.get('r_2026', float('nan')):.2f} in "
                "2026). What both see is the closure: a clear drop in level after 28 February.")

with tab_det:
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        rows = [{"Model": {"ai2_coco": "Pre-trained on Ai2 vessels", "hormuz_ft": "Fine-tuned on Hormuz chips"}[r],
                 "Training images": v["n_train"], "Epochs": v["args"]["epochs"],
                 "Optimizer": f"{v['args']['optimizer'].upper()}, lr {v['args']['lr']}",
                 "Val AP": round(v["val"]["ap"], 3), "Val F1": round(v["val"]["f1"], 3),
                 "Test AP": round(v["test"]["ap"], 3) if "test" in v else None} for r, v in m.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        h = L.detector_history("ai2_coco")
        if h is not None:
            fig = go.Figure(go.Scatter(x=h.epoch, y=h.val_ap, mode="lines+markers", line=dict(color=theme.AQUA)))
            fig.update_layout(xaxis_title="Epoch", yaxis_title="Validation AP (Ai2)")
            theme.show(fig, height=240)
    with c2:
        if f := L.sat_figure("labels_preview_hormuz.png"):
            st.image(str(f), caption="Hormuz chips used to fine-tune the detector")
        st.caption("Labels: the Ai2 chips are hand-labelled. The Hormuz chips carry the stage-1 detector's boxes as "
                   "pre-annotations, which were not hand-corrected, so the Hormuz scores measure agreement with "
                   "stage 1, not accuracy against ground truth.")

with tab_pipe:
    st.graphviz_chart(f"""
    digraph {{ rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}",
      fontname="Helvetica", fontsize=11]; edge [color="{theme.MUTED}", arrowsize=0.6];
      a [label="s01-s02\\nSentinel-2 scenes\\n(Earth Search, 10 m)"]; b [label="s03-s04\\nFaster R-CNN\\nAi2 -> Hormuz"];
      c [label="s05\\nships per scene,\\nlength -> tonnes"]; d [label="s06-s07\\nsupply series,\\nscaled to AIS level"];
      e [label="Short-memory\\nLSTM", color="{theme.AQUA}"]; a -> b -> c -> d -> e; }}""", width="stretch")
    st.caption("Code: Code/input_models/satellite/. Data: Data/satellite/.")

theme.footer(KEY)
