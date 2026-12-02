"""How the CNN sees a ship: one chip through the network step by step, zoomed-in detections, every
ship found 2023-2026, and the strait before and after 28 Feb 2026.

Reads Code/satellite/figures/explain (written by satellite/s08_explain_detector.py), the Hormuz chips,
data/detections/detections.csv (s05) and the s05 quicklooks."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import loaders as L
import theme

KEY = "13b_ship_vision"
theme.header(KEY)

CLOSURE = pd.Timestamp("2026-02-28")
ex = L.explain()

theme.figures([
    ("10 m", "per pixel: Sentinel-2's sharpest bands"),
    ("5.1 km", "side of one 512 x 512 chip the CNN reads at a time"),
    ("~33 px", "length of a 330 m supertanker (VLCC) in the image; a fishing boat is 1-3 px"),
])

# --- 1. One chip through the network -------------------------------------------------------------
st.subheader("Step by step through the network")
if ex is None:
    theme.pending("The step-by-step detector outputs are not computed yet (CPU is enough, ~15 min).",
                  "cd satellite\npython s08_explain_detector.py")
else:
    chips = ex["chips"]
    names = sorted(chips, key=lambda c: (chips[c]["date"], c))
    busy = sorted(names, key=lambda c: -sum(s >= 0.8 for s in chips[c]["scores"]))
    default = "hz_2024-07-01_107_3404" if "hz_2024-07-01_107_3404" in chips else busy[0]
    c1, c2 = st.columns([2, 1])
    chip = c1.selectbox(
        "Chip", names, index=names.index(default),
        format_func=lambda c: f"{chips[c]['date']} ({'before' if chips[c]['period'] == 'before' else 'after'} "
                              f"28 Feb 2026) · {sum(s >= 0.5 for s in chips[c]['scores'])} ships · {c}")
    cutoff = c2.slider("Score cutoff", 0.05, 0.95, 0.5, 0.05,
                       help="The detector gives every box a confidence score; only boxes above the cutoff count.")
    cols = st.columns(4, gap="small")
    steps = [
        ("input", "① What the satellite sees",
         "The RGB chip (bands B04, B03, B02). The model upsamples it to 800 px so small hulls cover more pixels."),
        ("features", "② Where it smells a ship",
         "Objectness from the region proposal network at every position (bright = likely a ship). Hulls "
         "glow; water, land and clouds stay dark."),
        ("proposals", "③ Where it decides to look",
         f"The region proposal network's top {len(chips[chip]['proposals'])} candidate boxes: "
         "'something might be here'."),
        ("detections", "④ What it decides",
         "The box head scores each candidate as vessel or background. Green: score ≥ 0.8; orange: below."),
    ]
    for col, (layer, title, cap) in zip(cols, steps):
        with col:
            st.markdown(f"**{title}**")
            st.image(L.chip_view(chip, layer, cutoff), width="stretch")
            st.caption(cap)
    n_kept = sum(s >= cutoff for s in chips[chip]["scores"])
    st.caption(f"At a cutoff of {cutoff:.2f} the detector keeps {n_kept} of {len(chips[chip]['scores'])} scored "
               "boxes on this chip. Move the slider: a low cutoff adds faint boats and glints, a high one keeps "
               "only the clearest hulls.")
    with st.expander("How Faster R-CNN works, in four sentences"):
        st.write(
            "A ResNet-50 turns the image into feature maps, and a feature pyramid (FPN) combines coarse and fine "
            "maps so a 3-pixel boat and a 33-pixel tanker are both visible at some level. The region proposal "
            "network slides small anchor boxes (16-256 px) over every position and keeps the ~1,000 most "
            "ship-like ones. For each proposal the box head pools a 7 x 7 patch of features, decides vessel or "
            "background, and tightens the box. Overlapping boxes are merged (non-maximum suppression), leaving one "
            "box per ship with a confidence score.")
        st.caption("Pretrained on COCO's everyday photos, trained on 177k Ai2 Sentinel-2 chips, then fine-tuned on "
                   "our Hormuz chips (Ren et al., 2015; torchvision fasterrcnn_resnet50_fpn_v2).")

    # --- 2. Ships up close ---------------------------------------------------------------------------
    st.subheader("Ships up close")
    t_before, t_after = st.tabs(["Before 28 Feb 2026", "After 28 Feb 2026"])
    for tab, period in ((t_before, "before"), (t_after, "after")):
        with tab:
            crops = L.ship_crops(period)
            if crops:
                for row in range(0, len(crops), 6):
                    cs = st.columns(6, gap="small")
                    for c, (img, cap) in zip(cs, crops[row:row + 6]):
                        c.image(img, caption=cap, width="stretch")
            st.caption("The most confident detections, each crop 480 x 480 m and enlarged 4 times. The bright "
                       "streak is the hull; the faint tail behind a moving ship is its wake, which also shows "
                       "its heading.")

# --- 3. Every ship it found ------------------------------------------------------------------------------
pts = L.detection_points()
if pts is not None:
    st.subheader("Every large ship it found, 2023-2026")
    big = pts[pts.size_class == "large"]
    n_dates = {"before": pts.loc[pts.date < CLOSURE, "date"].nunique(),
               "after": pts.loc[pts.date >= CLOSURE, "date"].nunique()}
    bins = 100                                                  # 100 px = 1 km cells
    xe = np.arange(0, pts.x.max() + bins, bins)
    ye = np.arange(0, pts.y.max() + bins, bins)
    grids = {}
    for period, m in (("before", big.date < CLOSURE), ("after", big.date >= CLOSURE)):
        h, _, _ = np.histogram2d(big.loc[m, "y"], big.loc[m, "x"], bins=[ye, xe])
        grids[period] = h / max(n_dates[period], 1)
    zmax = float(np.percentile(grids["before"][grids["before"] > 0], 99))
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.03, subplot_titles=(
        f"Before 28 Feb 2026 ({n_dates['before']} images)", f"After ({n_dates['after']} images)"))
    for i, period in enumerate(("before", "after"), start=1):
        z = np.where(grids[period] > 0, grids[period], np.nan)
        fig.add_trace(go.Heatmap(z=z, x=(xe[:-1] + bins / 2) / 100, y=(ye[:-1] + bins / 2) / 100,
                                 colorscale="Magma", zmin=0, zmax=zmax, showscale=(i == 2),
                                 colorbar=dict(title="Large ships<br>per image<br>per 1 km cell", thickness=12),
                                 hovertemplate="%{z:.3f} large ships per image<extra></extra>"), row=1, col=i)
        fig.update_xaxes(title_text="km east", row=1, col=i, showgrid=False)
        fig.update_yaxes(autorange="reversed", scaleanchor=f"x{i if i > 1 else ''}", showgrid=False,
                         title_text="km south" if i == 1 else None, row=1, col=i)
    fig.update_layout(plot_bgcolor="#0B1620")
    theme.show(fig, height=430)
    st.caption("Ships measured at 150 m or longer across the 100 x 90 km image of the strait, averaged per image. "
               "Before the closure the shipping lanes and the anchorages stand out; afterwards most of the lanes "
               "go dark.")

    a, b = st.columns([1.2, 1], gap="large")
    with a:
        meas = pts.dropna(subset=["length_m"])
        meas = meas[meas.length_m >= 60]
        fig = go.Figure()
        for period, m, c in (("Before 28 Feb 2026", meas.date < CLOSURE, theme.BLUE),
                             ("After", meas.date >= CLOSURE, theme.ORANGE)):
            fig.add_trace(go.Histogram(x=meas.loc[m, "length_m"], name=period, histnorm="percent",
                                       xbins=dict(start=60, end=420, size=10), marker_color=c, opacity=0.6))
        for L_m, name in ((245, "Aframax"), (275, "Suezmax"), (330, "VLCC")):
            fig.add_vline(x=L_m, line=dict(color=theme.MUTED, width=1, dash="dot"))
            fig.add_annotation(x=L_m, y=1, yref="paper", text=name, showarrow=False, textangle=-90,
                               xanchor="right", yanchor="top", font=dict(size=10, color=theme.INK_2))
        fig.add_vline(x=150, line=dict(color=theme.AQUA, width=1.5))
        fig.add_annotation(x=150, y=0.98, yref="paper", text="counted as oil-carrying size", showarrow=False,
                           xanchor="left", font=dict(size=10, color=theme.AQUA))
        fig.update_layout(barmode="overlay", xaxis_title="Measured hull length (m)", yaxis_title="% of ships",
                          legend=dict(orientation="h", y=1.12))
        theme.show(fig, height=320)
    with b:
        st.markdown("**Measuring each ship**")
        st.write("Around every detection the near-infrared band (B08) is thresholded against the surrounding "
                 "water: hulls are bright in near-infrared, water is dark. The longest axis of the bright blob is "
                 "the hull length (±5% on synthetic hulls), and its direction is the heading.")
        st.write("Length then gives capacity: deadweight ≈ 300,000 t × (length / 330 m)^3.3, and 7.33 barrels "
                 "per tonne. Only ships of 150 m or more count as oil-carrying size.")
        st.caption(f"{len(pts):,} detections on {pts.date.nunique()} dates; {pts.length_m.notna().mean():.0%} "
                   "could be measured.")

# --- 4. One strait, two days -------------------------------------------------------------------------------
idx = L.scene_index()
if idx is not None:
    st.subheader("One strait, two clear days")
    ok = idx[(idx.status == "ok") & (idx.data_frac > 0.99)]
    before = ok[(ok.date >= "2025-01-01") & (ok.date < CLOSURE)].nsmallest(1, "cloud_frac").date
    after = ok[ok.date >= CLOSURE + pd.Timedelta(days=3)].nsmallest(1, "cloud_frac").date
    c1, c2 = st.columns(2, gap="small")
    for col, d, label in ((c1, before, "Before"), (c2, after, "After")):
        f = L.quicklook(d.iloc[0]) if len(d) else None
        if f:
            col.image(str(f), width="stretch", caption=f"{label}: {d.iloc[0]:%d %b %Y}, the clearest image of the period")
    st.caption("Every detection on the whole strait: red = 150 m or longer, orange = 60-150 m, cyan = smaller, "
               "yellow = too faint to measure. White outlines: the Omani traffic lanes, the 2026 Iranian route "
               "and the Larak/Qeshm anchorage.")

theme.footer(KEY)
