"""Ships from space: the Strait of Hormuz, the satellite ship detector, and the oil-supply series.

Follows the satellite track's three phases (Code/satellite, run on AWS with ~/sat_jobs/phase*.sh):
    Phase 1  s01-s02  find and download the Sentinel-2 images
    Phase 2  s03-s04  Ai2 training labels, detector trained on Ai2, Hormuz chips exported for labelling
    Phase 3  s03b-s07 fine-tune on Hormuz, detect ships on every date, build and calibrate the series
Everything is read from ../Code/satellite outputs; each part says what to run while it is missing."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import content
import loaders as L
import theme

KEY = "13_satellite"
theme.header(KEY)

CLOSURE = pd.Timestamp("2026-02-28")
pw = L.portwatch_hormuz()
sat = L.sat_series()


def closure_line(fig):
    fig.add_vline(x=CLOSURE, line=dict(color=theme.ORANGE, width=1, dash="dash"))
    fig.add_annotation(x=CLOSURE, y=1, yref="paper", text="28 Feb 2026", showarrow=False, xanchor="left",
                       font=dict(size=11, color=theme.INK_2))


# --- Headline numbers: AIS (PortWatch) when it is there, otherwise what the satellite saw -----------
if pw is not None and pw["date"].max() > CLOSURE:
    pre = pw[(pw.date >= "2025-01-01") & (pw.date < CLOSURE)]
    post = pw[pw.date >= CLOSURE + pd.Timedelta(days=3)]
    theme.figures([
        (f"{pre.n_tanker.mean():.0f}", "tankers a day through Hormuz in 2025 (AIS, PortWatch)"),
        (f"{post.n_tanker.mean():.1f}", "tankers a day since the 28 Feb 2026 closure"),
        (f"{1 - post.n_tanker.mean() / pre.n_tanker.mean():.0%}", "drop in AIS-visible tanker transits"),
    ])
elif sat is not None:
    big = sat.dropna(subset=["transit_n_large"])
    pre, post = big[big.date < CLOSURE].transit_n_large.mean(), big[big.date >= CLOSURE].transit_n_large.mean()
    theme.figures([
        (f"{len(big)}", f"usable satellite images, {big.date.min():%b %Y} to {big.date.max():%b %Y}"),
        (f"{pre:.0f} → {post:.0f}", "ships of 150 m or more in the transit lanes per image, before → after 28 Feb 2026"),
        (f"{1 - post / pre:.0%}", "drop in large ships seen by the satellite"),
    ])

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("From pixels to barrels")
    hormuz_labels = "our hand-checked Hormuz chips" if content.HORMUZ_LABELS_CHECKED \
        else "300 Hormuz chips (hand check pending)"
    st.graphviz_chart(f"""
    digraph {{
      rankdir=TB; nodesep=0.25; ranksep=0.2;
      node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
            fontsize=11, fontcolor="{theme.INK}", margin="0.18,0.07"];
      edge [color="{theme.MUTED}", arrowsize=0.6];
      a [label="Phase 1: Sentinel-2, 10 m, every 2-5 days: one cloud-masked image of the strait per date"];
      b [label="Phase 2: Faster R-CNN (ResNet-50 + FPN), pretrained on COCO, trained on 38k Ai2 ship labels",
         fillcolor="#E3F5EE"];
      c [label="Phase 3: fine-tuned on {hormuz_labels}", fillcolor="#E3F5EE"];
      d [label="Ships per zone on every date; hull length from the near-infrared band"];
      e [label="Ships of 150 m or more -> tanker capacity (deadweight)"];
      f [label="IMF PortWatch tanker transits (AIS) = labels to calibrate capacity into barrels/day",
         fillcolor="{theme.CRUDE_SOFT}"];
      g [label="Oil-supply series: moving through the strait, and waiting at anchor"];
      a -> b -> c -> d -> e -> f -> g;
    }}""", width="stretch")
    st.caption("Code/satellite, scripts s01-s07. The calibration uses 2023-2025 only, so 2026 stays unseen.")
with right:
    st.subheader("Why look from space at all?")
    st.write("AIS transponders are how PortWatch and every ship-tracking service count transits. In 2026 many "
             "tankers crossed the strait with AIS switched off. A satellite image sees a ship whether or not it "
             "broadcasts, so the gap between the satellite count and the AIS count measures the oil that "
             "ship tracking missed.")
    if pw is not None:
        d = pw.set_index("date")["n_tanker"].rolling(7, min_periods=3).mean()
        fig = go.Figure(go.Scatter(x=d.index, y=d.values, mode="lines", line=dict(color=theme.PINK, width=1.8),
                                   name="Tanker transits, 7-day mean",
                                   hovertemplate="%{x|%d %b %Y}: %{y:.1f}<extra></extra>"))
        closure_line(fig)
        fig.update_layout(yaxis_title="Tankers per day (AIS)", showlegend=False)
        theme.show(fig, height=260)
        st.caption("IMF PortWatch daily chokepoint transits, Strait of Hormuz.")
    elif sat is not None:
        wk = sat.set_index("date")["transit_n_large"].resample("W-FRI").mean().dropna()
        fig = go.Figure(go.Scatter(x=wk.index, y=wk.values, mode="lines+markers", marker=dict(size=4),
                                   line=dict(color=theme.AQUA, width=1.8), name="Large ships in the lanes",
                                   hovertemplate="week of %{x|%d %b %Y}: %{y:.1f}<extra></extra>"))
        closure_line(fig)
        fig.update_layout(yaxis_title="Ships ≥150 m per image (weekly mean)", showlegend=False)
        theme.show(fig, height=260)
        st.caption("What the satellite CNN counts in the transit lanes. The AIS line from IMF PortWatch is added "
                   "once the PortWatch download works again (its data service is currently down).")

t_img, t_lab, t_det, t_one, t_ser = st.tabs(["1 · Images", "2 · Training labels", "3 · The detector",
                                              "4 · One image", "5 · Supply series"])

# --- Phase 1: the images -----------------------------------------------------------------------------
with t_img:
    idx = L.scene_index()
    if idx is None:
        theme.pending("No Sentinel-2 images downloaded yet.",
                      "cd satellite\npython s01_search_scenes.py\npython s02_download_scenes.py")
    else:
        ok = idx[idx.status == "ok"]
        n_items = L.stac_item_count()
        theme.figures([
            (f"{n_items:,}" if n_items else "n/a", "Sentinel-2 tiles found over the strait (Earth Search on AWS)"),
            (f"{len(ok)}", f"image dates kept, {ok.date.min():%b %Y} to {ok.date.max():%b %Y}"),
            (f"{ok.cloud_frac.median():.0%}", "median share of the strait under cloud on a kept date"),
        ])
        m = ok.assign(month=ok.date.dt.to_period("M").dt.to_timestamp(),
                      sky=pd.cut(ok.cloud_frac, [-1, 0.2, 0.6, 1.01], labels=["clear (<20% cloud)",
                                                                             "partly cloudy",
                                                                             "mostly cloudy (>60%)"]))
        counts = m.groupby(["month", "sky"], observed=False).size().unstack(fill_value=0)
        fig = go.Figure()
        for col, c in zip(counts.columns, (theme.AQUA, theme.BLUE, theme.MUTED)):
            fig.add_trace(go.Bar(x=counts.index, y=counts[col], name=str(col), marker_color=c,
                                 hovertemplate="%{x|%b %Y}: %{y} images<extra>" + str(col) + "</extra>"))
        closure_line(fig)
        fig.update_layout(barmode="stack", yaxis_title="Images per month", legend=dict(orientation="h", y=1.12))
        theme.show(fig, height=280)
        st.caption("Phase 1 (s01 search, s02 download): for every date the 10 m bands B02, B03, B04, B08 and the "
                   "SCL cloud mask are cut to the strait (56.0-57.0°E, 26.15-27.0°N) and put on one UTM grid. "
                   f"{len(idx) - len(ok)} dates had no usable data. Cloudy parts are masked later, zone by zone.")

# --- Phase 2: the training labels --------------------------------------------------------------------
with t_lab:
    lab = L.ai2_label_summary()
    if lab is None:
        theme.pending("Ai2 training labels not converted yet.",
                      "cd satellite\npython s03_prepare_labels.py ai2 --workers 8")
    else:
        theme.figures([
            (f"{lab['chips']:,}", f"512 x 512 training chips cut from the Ai2 dataset "
                                  f"({lab['chips_train']:,} train, {lab['chips_val']:,} validation)"),
            (f"{lab['boxes']:,}", "hand-labelled ships, worldwide"),
            ("15,000", "chips sampled to train the first detector (6 epochs, about 16 min each on an A10G)"),
        ])
    prev = L.sat_figure("labels_preview_ai2.png")
    if prev:
        st.image(str(prev), width="stretch",
                 caption="Random Ai2 training chips with their ship labels (yellow). Ai2 labels ships as points, "
                         "so every box is a fixed 20 px. Black areas lie outside the satellite swath.")
    hz = L.sat_figure("labels_preview_hormuz.png")
    if hz:
        with st.expander("Our Strait of Hormuz chips (in-domain labels)"):
            st.image(str(hz), width="stretch")
            st.caption("300 chips from our own images, half before and half after 28 Feb 2026, with the boxes "
                       "the Ai2-trained detector suggested. "
                       + ("They were corrected by hand." if content.HORMUZ_LABELS_CHECKED
                          else "Correcting them by hand is still to do."))

# --- The detector --------------------------------------------------------------------------------------
with t_det:
    runs = L.detector_runs()
    if runs.empty:
        theme.pending("No trained ship detector yet.",
                      "cd satellite\npython s04_train_detector.py --sources ai2 --backbone coco --tag ai2_coco\n"
                      "python s04_train_detector.py --sources hormuz --init runs/ai2_coco/best.pt --tag hormuz_ft")
    else:
        show = runs[["run", "backbone", "sources", "epochs", "n_train", "val_ap", "val_f1", "val_count_mae",
                     "test_ap", "test_f1", "test_count_mae"]]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "run": "Run", "backbone": "Pretrained on", "sources": "Labels", "epochs": "Best epoch",
            "n_train": "Training chips",
            **{c: st.column_config.NumberColumn(c.replace("_", " ").replace("count mae", "count MAE")
                                                .replace("ap", "AP").replace("f1", "F1"), format="%.3f")
               for c in show.columns if c.startswith(("val_", "test_"))}})
        st.caption("A ship counts as found when the detection's centre is within 100 m of a label, at a score "
                   "cutoff of 0.5. Count MAE is the average miscount per 5 x 5 km chip, the error that matters "
                   "for the supply series.")
        if not content.HORMUZ_LABELS_CHECKED and "hormuz_ft" in set(runs.run):
            theme.callout("<b>hormuz_ft</b> is scored against the detector's own suggested boxes, because the "
                          "Hormuz chips are not hand-checked yet. Its numbers show agreement with itself, not "
                          "accuracy.")
        run = st.selectbox("Training curves", runs.run.tolist())
        hist = L.detector_history(run)
        if hist is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist.epoch, y=hist.train_total, name="training loss", yaxis="y2",
                                     line=dict(color=theme.MUTED, width=1.5)))
            for k, c in (("val_ap", theme.AQUA), ("val_f1", theme.BLUE)):
                fig.add_trace(go.Scatter(x=hist.epoch, y=hist[k], name=k.replace("val_", "validation ").upper()
                                         .replace("VALIDATION", "validation"), mode="lines+markers",
                                         line=dict(color=c, width=2)))
            fig.update_layout(xaxis_title="Epoch", yaxis=dict(title="Score", range=[0, 1]),
                              yaxis2=dict(title="Loss", overlaying="y", side="right", showgrid=False))
            theme.show(fig, height=280)

        sweep = L.threshold_sweep("ai2_coco")
        if sweep is not None:
            st.subheader("Is an F1 of 0.68 a weak detector?")
            a, b = st.columns([1.1, 1], gap="large")
            with a:
                fig = go.Figure()
                for k, c, name in (("precision", theme.PINK, "Precision"), ("recall", theme.BLUE, "Recall"),
                                   ("f1", theme.AQUA, "F1")):
                    fig.add_trace(go.Scatter(x=sweep.threshold, y=sweep[k], name=name, mode="lines+markers",
                                             line=dict(color=c, width=2)))
                fig.add_trace(go.Scatter(x=sweep.threshold, y=sweep.count_bias, name="Count bias (ships/chip)",
                                         mode="lines+markers", yaxis="y2",
                                         line=dict(color=theme.ORANGE, width=1.5, dash="dot")))
                fig.update_layout(xaxis_title="Score cutoff", yaxis=dict(title="Score", range=[0, 1]),
                                  yaxis2=dict(title="Count bias", overlaying="y", side="right", showgrid=False,
                                              zeroline=True), legend=dict(orientation="h", y=1.15),
                                  hovermode="x unified")
                theme.show(fig, height=300)
                st.caption("ai2_coco on the same 2,000 validation chips. A stricter cutoff raises precision, and "
                           "at 0.8-0.9 the ship count is almost unbiased.")
            with b:
                st.write("Mostly no. Ai2's labels are points and not every ship got one, so a ship the detector "
                         "finds but nobody labelled counts as a false positive. The validation set is also thin: "
                         "376 ships in 2,000 chips.")
                fp = L.sat_figure("ai2_top_false_positives.png")
                if fp:
                    st.image(str(fp), width="stretch",
                             caption="The 48 highest-scoring 'false positives' (scores 0.91-0.98): nearly all are "
                                     "real ships, many with wakes; a few are islets or piers.")

# --- Phase 3: one image ----------------------------------------------------------------------------------
with t_one:
    qls = L.sat_quicklooks()
    if qls:
        pick = st.select_slider("Image date", options=qls, value=qls[len(qls) // 2], format_func=lambda p: p.stem)
        st.image(str(pick), width="stretch",
                 caption="Detections on one Sentinel-2 image: red = 150 m or longer, orange = 60-150 m, "
                         "cyan = smaller craft; white outlines are the transit lanes and the anchorage.")
    else:
        theme.pending("No detection quicklooks yet.",
                      "cd satellite\npython s05_detect_scenes.py --ckpt runs/hormuz_ft/best.pt --quicklook")

# --- Phase 3: the supply series --------------------------------------------------------------------------
with t_ser:
    w = L.sat_vs_ais()
    if w is not None:
        cal = L.sat_calibration()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w.index, y=w["ais_flow_mbd"], name="AIS transits (PortWatch)", mode="lines",
                                 line=dict(color=theme.PINK, width=1.6)))
        fig.add_trace(go.Scatter(x=w.index, y=w["sat_flow_mbd"], name="Satellite CNN estimate", mode="lines+markers",
                                 line=dict(color=theme.AQUA, width=2.2), marker=dict(size=4)))
        closure_line(fig)
        fig.update_layout(yaxis_title="Million barrels per day (tanker capacity)", hovermode="x unified")
        theme.show(fig, height=330)
        post = w[w.index >= CLOSURE]
        if len(post):
            ratio = cal.get("method") == "ratio_of_means"
            theme.figures([
                ("Level-matched" if ratio else f"{cal.get('r2', float('nan')):.2f}" if not cal.get("fallback") else "n/a",
                 "calibrated to the 2023-2025 AIS average" if ratio else "R² of the 2023-2025 calibration against AIS"),
                (f"{post.sat_flow_mbd.mean():.2f}", "mb/d seen by satellite since 28 Feb 2026"),
                (f"{post.ais_flow_mbd.mean():.2f}", "mb/d visible on AIS since 28 Feb 2026"),
            ])
            theme.callout("The gap between the two lines after the closure is oil the satellite saw but ship "
                          "tracking did not: the dark-fleet effect.")
            if ratio:
                st.caption(f"Calibration: one constant (k = {cal.get('k', float('nan')):.2f}/day) gives the satellite "
                           "series the same 2023-2025 average as AIS; 12 spike dates (haze, cloud edges) are filtered "
                           "first. Week to week the two series do not move together before 2026 (r = "
                           f"{cal.get('pearson', float('nan')):.2f}, R² = {cal.get('r2', float('nan')):.2f}), so read "
                           "the 2026 gap as a direction, not a precise number of barrels.")
    elif sat is not None:
        wk = sat.set_index("date")[["transit_mbbl", "anchor_mbbl"]].resample("W-FRI").mean().dropna(how="all")
        fig = go.Figure()
        for k, c, name in (("transit_mbbl", theme.AQUA, "Moving through the strait"),
                           ("anchor_mbbl", theme.BLUE, "Waiting at the Larak/Qeshm anchorage")):
            fig.add_trace(go.Scatter(x=wk.index, y=wk[k], name=name, mode="lines+markers", marker=dict(size=3),
                                     line=dict(color=c, width=1.8), connectgaps=False))
        closure_line(fig)
        fig.update_layout(yaxis_title="Tanker-size capacity, million barrels (snapshot)", hovermode="x unified",
                          legend=dict(orientation="h", y=1.12))
        theme.show(fig, height=330)
        st.caption("Weekly means of the per-image snapshot (s06): ships of 150 m or more, converted to deadweight "
                   "and barrels. Dates where a zone is more than 40% hidden by cloud are dropped.")
        theme.pending("Not yet calibrated into barrels per day against IMF PortWatch (its data service is down). "
                      "Once the daily chokepoint CSV downloads, run:",
                      "cd satellite\npython s07_calibrate_and_export.py --ais-lag 3 "
                      "--portwatch-csv data/portwatch/Daily_Chokepoints_Data.csv")
    else:
        theme.pending("No supply series yet.", "cd satellite\npython s05_detect_scenes.py --ckpt runs/hormuz_ft/best.pt\n"
                                               "python s06_build_supply_series.py\npython s07_calibrate_and_export.py")

theme.footer(KEY)
