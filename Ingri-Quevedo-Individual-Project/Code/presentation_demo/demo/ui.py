"""The two live demos, as functions a slide can call.

ship_counter()   slide 4: the Faster R-CNN ship detector (s04) on a Sentinel-2 image -> ships, sizes, tanker
                 capacity. A toggle opens how it was trained: data, feedforward, performance index, backpropagation.
time_machine()   slide 7: the dual-memory network (main_model) for any day of 2026 -> 1/5/20-day forecasts,
                 then "Reveal" plots them against the actual price and shows the error in dollars.
Code and inputs: Final-Group-Presentation/demo/ (see demo/README.md).
"""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme
from demo import detector_math
from demo import ship_counter as sc
from demo import time_machine as tm


# ------------------------------------------------------------------ models (loaded once) ---
@st.cache_resource(show_spinner="Loading our ship detector (43 M weights)...")
def _detector():
    return sc.load_detector()


@st.cache_resource(show_spinner="Loading our forecasting network and its inputs...")
def _forecaster():
    return tm.load_forecaster()


def _try_detector():
    try:
        return _detector(), None
    except ModuleNotFoundError as e:
        return None, f"PyTorch is not installed in this Python ({e.name}). `pip install torch torchvision`."
    except FileNotFoundError as e:
        return None, f"The detector weights are missing: `{e}`."
    except Exception as e:                       # e.g. a truncated .pt file
        return None, (f"The detector weights could not be loaded ({type(e).__name__}). The file "
                      "`Code/input_models/satellite/weights/hormuz_ft/best.pt` is probably damaged: copy it again "
                      "from the AWS machine (see demo/README.md).")


# =========================================================================== ship counter ===
def ship_counter():
    samples = sc.load_samples()
    places = list(dict.fromkeys(s["place"] for s in samples))
    left, right = st.columns([1, 2.1], gap="large")

    with left:
        place = st.radio("Image", places + ["Upload your own"], key="sc_place")
        sample, rgb, nir, gt, note = None, None, None, None, ""
        if place != "Upload your own":
            options = {s["id"]: s for s in samples if s["place"] == place}
            ids = list(options)
            if len(ids) > 1:
                pick = st.segmented_control(
                    "Date", ids, default=ids[0], required=True, key=f"sc_date_{place}",
                    format_func=lambda i: f"{pd.Timestamp(options[i]['date']):%d %b %Y} · {options[i]['when']}"
                    if options[i]["date"] else i)
            else:
                pick = ids[0]
            sample = options[pick]
            rgb, nir = sc.read_sample(sample)
            gt = sc.read_labels(sample, rgb.shape[1], rgb.shape[0])
        else:
            up = st.file_uploader("Sentinel-2 true-colour image (PNG, JPG or TIFF, 10 m pixels)",
                                  type=["png", "jpg", "jpeg", "tif", "tiff"], key="sc_upload")
            up_nir = st.file_uploader("Optional: the near-infrared band of the same area (grayscale)",
                                      type=["png", "jpg", "jpeg", "tif", "tiff"], key="sc_upload_nir")
            st.caption("The detector was trained on 10 m Sentinel-2 images: a ship is 2-35 pixels long. Photos at "
                       "other resolutions will not work. Without the near-infrared band, land is not masked and "
                       "ship lengths are measured on the true-colour image (less accurate).")
            if up is not None:
                rgb, nir, note = sc.read_upload(up.getvalue(), up_nir.getvalue() if up_nir else None)
        min_score = st.slider("Ship score threshold", 0.30, 0.95, 0.80, 0.05, key="sc_thr",
                              help="Keep a detection when the network's ship probability is at least this. "
                                   "Lower: more ships found, more false alarms. Higher: fewer false alarms, more misses. "
                                   "0.8 gave the best F1 on the validation chips; the pipeline run (s05) used 0.5.")
        compare = sample is not None and len([s for s in samples if s["place"] == place]) > 1 and \
            st.toggle("Compare both dates side by side", key="sc_compare")

    def results_for(s, live_key):
        """Ships for one image: this session's live run, else the precomputed run."""
        if live_key in st.session_state:
            return st.session_state[live_key]
        if s is not None and (pre := sc.load_precomputed(s["id"])) is not None:
            ships, meta = pre
            return ships, dict(meta, source="precomputed")
        return None

    def run_live(rgb_, nir_, live_key):
        loaded, err = _try_detector()
        if err:
            st.error(err, icon=":material/error:")
            return None
        model, info = loaded
        with st.spinner(f"Running the detector on {sc.n_tiles(*rgb_.shape[:2])} tiles of 512 px (CPU)..."):
            ships, sec = sc.detect(model, rgb_, nir_, device=info["device"])
        st.session_state[live_key] = (ships, dict(seconds=sec, device=info["device"], source="live"))
        return st.session_state[live_key]

    with right:
        if rgb is None:
            st.info("Upload an image to run the detector.", icon=":material/upload:")
        else:
            key = f"sc_live_{sample['id']}" if sample is not None else f"sc_live_upload_{hash(rgb.tobytes())}"
            res = results_for(sample, key)
            c1, c2 = st.columns([1, 1])
            go_live = c1.button("Run the detector live", icon=":material/play_arrow:", type="primary", key=f"btn_{key}")
            if go_live or (res is None and sample is None):
                res = run_live(rgb, nir, key)
            elif res is None:
                c2.caption("No stored result for this image yet: press **Run the detector live**.")
                st.image(sc.display_image(rgb), width="stretch")
            if res is not None:
                ships, meta = res
                k = sc.keep(ships, min_score)
                sm = sc.summarize(k)
                c2.caption(("Live run" if meta["source"] == "live" else "Stored run of the same model") +
                           f": {meta['seconds']:.1f} s on {meta['device'].upper()}" +
                           ("" if meta["source"] == "live" else " · press the button to run it again here"))
                items = [(f"{sm['n_ships']}", "ships found"),
                         (f"{sm['n_large']}", "tanker-size ships (≥ 150 m)"),
                         (f"{sm['mbbl_large']:.1f} M", "barrels of tanker capacity in view")]
                if gt is not None:
                    r = sc.score_against_labels(k, gt)
                    items.append((f"{r['hits']} / {r['n_labels']}", f"labels matched · {r['false_alarms']} extra detections"))
                theme.figures(items)
                if compare:
                    cols = st.columns(2)
                    for col, s in zip(cols, [s for s in samples if s["place"] == place]):
                        r_ = res if s["id"] == sample["id"] else results_for(s, f"sc_live_{s['id']}")
                        im_rgb, _ = sc.read_sample(s)
                        with col:
                            if r_ is None:
                                st.image(sc.display_image(im_rgb), caption=f"{s['date']}: no stored result")
                                continue
                            kk = sc.keep(r_[0], min_score)
                            ss = sc.summarize(kk)
                            st.image(sc.draw(im_rgb, kk), width="stretch",
                                     caption=f"{pd.Timestamp(s['date']):%d %b %Y} ({s['when']}): {ss['n_large']} "
                                             f"tanker-size ships, {ss['mbbl_large']:.1f} M barrels")
                else:
                    st.image(sc.draw(rgb, k, gt=gt), width="stretch")
                theme.chips([f"{sc.SIZE_LABELS[c]}: {int((k.size_class == c).sum())}" for c in sc.SIZE_COLORS]
                            + (["label (white circle)"] if gt is not None else []),
                            on={f"{sc.SIZE_LABELS[c]}: {int((k.size_class == c).sum())}": sc.SIZE_COLORS[c]
                                for c in sc.SIZE_COLORS})
                if gt is not None:
                    st.caption("Test chip from days the network never saw. Its labels are automatic: the boxes of "
                               "our stage-1 detector, not checked by hand. So the match count shows agreement with "
                               "stage 1, not accuracy against the truth.")
                if sample is not None and "pipeline_ships" in sample:
                    st.caption(f"{sample['place']}, {sample['date']} ({sample['when']}); "
                               f"{sample['size']} × {sample['size']} px = {sample['size'] / 100:.1f} × "
                               f"{sample['size'] / 100:.1f} km. In the full pipeline run (s05, whole image, "
                               f"threshold 0.5) our detector found {sample['pipeline_ships']} ships here, "
                               f"{sample['pipeline_large']} of them tanker-size. " + note)
                with st.expander(f"The {len(k)} ships, one per row"):
                    st.dataframe(k[["score", "length_m", "size_class", "dwt_t", "heading_deg", "x", "y"]]
                                 .sort_values("score", ascending=False)
                                 .rename(columns={"score": "ship score", "length_m": "length (m)",
                                                  "size_class": "size", "dwt_t": "deadweight (t)",
                                                  "heading_deg": "heading (°)", "x": "column", "y": "row"}),
                                 hide_index=True, width="stretch", height=260)

    st.divider()
    st.html("""<style>
.st-key-sc_math { background: #F4E6D3; border: 2px solid #A85D0C; border-radius: 10px; padding: 0.9rem 0.8rem; }
.st-key-sc_math label { gap: 0.6rem; align-items: center; }
.st-key-sc_math label p { font-size: 1.25rem !important; font-weight: 700; max-width: none !important; }
.st-key-sc_math label > span + div { transform: scale(1.6); transform-origin: left center; margin-right: 1.2rem; }
</style>""")
    if st.toggle("Show how this model was trained: data, feedforward, performance index, backpropagation",
                 key="sc_math"):
        detector_math.render(L.detector_metrics(), {r: L.detector_history(r) for r in ("ai2_coco", "hormuz_ft")})


# ================================================================= forecast time machine ===
def time_machine():
    try:
        fc = _forecaster()
    except Exception as e:
        st.error(f"The forecasting network could not be loaded ({type(e).__name__}: {e}). It needs "
                 "Code/results/main_model.pt, Data/processed/levels.csv, Data/charts/wti_charts.npz and "
                 "Data/GPR/ (see demo/README.md).", icon=":material/error:")
        return
    presets = tm.preset_dates(fc)
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        def _preset():
            if st.session_state.tm_preset:
                st.session_state.tm_day = presets[st.session_state.tm_preset]

        st.session_state.setdefault("tm_day", presets["Last day before the strait closed"])

        st.selectbox("Jump to", list(presets), key="tm_preset", on_change=_preset, index=None,
                     placeholder="a day of 2026...")
        day = st.select_slider("Forecast made at the close of", options=list(fc.test_dates), key="tm_day",
                               format_func=lambda d: f"{d:%a %d %b %Y}")
        reveal = st.toggle("Reveal", key="tm_reveal", help="Plot the forecasts against the actual price.")
        st.caption(f"The network ({fc.info['n_params']:,} weights: {fc.info['long']} long memory, "
                   f"{fc.info['short']} short memory) only sees data up to the chosen day. "
                   "Live forward pass on this laptop, about 10 ms.")
    t0 = time.time()
    r = tm.forecast(fc, day)
    ms = 1000 * (time.time() - t0)
    with right:
        items = [(f"${r['price']:.2f}", f"WTI on {r['origin']:%d %b %Y}")]
        for h, p, g in zip(r["horizons"], r["forecast"], r["growth_pct"]):
            items.append((f"${p:.2f}", f"forecast {h} day{'s' if h > 1 else ''} ahead ({g:+.1f}%)"))
        theme.figures(items)
        past, future = tm.history(fc, r["origin"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=past.index, y=past.values, name="WTI (known on the day)",
                                 line=dict(color=theme.INK, width=1.8)))
        if reveal:
            fig.add_trace(go.Scatter(x=future.index, y=future.values, name="actual price",
                                     line=dict(color=theme.BLUE, width=1.8)))
        fig.add_trace(go.Scatter(x=[r["origin"], *r["target_dates"]], y=[r["price"], *r["forecast"]],
                                 name="our forecasts (1, 5, 20 days)", mode="lines+markers",
                                 line=dict(color=theme.CRUDE, width=1.5, dash="dot"),
                                 marker=dict(size=[0, 10, 10, 10], color=theme.CRUDE)))
        if tm.CLOSURE >= past.index[0] and (reveal or tm.CLOSURE <= r["origin"]):
            fig.add_vline(x=tm.CLOSURE, line=dict(color=theme.MUTED, width=1, dash="dot"))
            fig.add_annotation(x=tm.CLOSURE, y=1, yref="paper", text="strait closed", showarrow=False,
                               xanchor="left", font=dict(color=theme.MUTED))
        fig.update_layout(yaxis_title="USD per barrel", hovermode="x unified",
                          legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
        theme.show(fig, height=400)
        if reveal:
            rows = [{"Horizon": f"{h} day{'s' if h > 1 else ''}", "Target day": f"{d:%d %b %Y}",
                     "Our forecast": p, "Actual price": a, "Error (USD/bbl)": p - a}
                    for h, d, p, a in zip(r["horizons"], r["target_dates"], r["forecast"], r["actual"])
                    if pd.notna(a)]
            if rows:
                st.dataframe(pd.DataFrame(rows).style.format(precision=2).format({"Error (USD/bbl)": "{:+.2f}"}),
                             hide_index=True, width="stretch")
                st.caption("Error = forecast − actual: positive means the network expected a higher price.")
            else:
                st.caption("The target days are after the end of the data.")
        with st.expander("What the short-memory branch saw: the last 20 days"):
            sw = r["short_window"]
            cols = [c for c in ["WTI", "HZ_SAT_FLOW_MBD", "HZ_SAT_LARGE_N", "HZ_AIS_FLOW_MBD", "GPR"] if c in sw]
            st.dataframe(sw[cols].rename(columns={c: L.label(c) for c in cols}).style.format(precision=2),
                         width="stretch", height=280)
            st.caption("Plus the long-memory branch: 250 days of WTI and 12 market drivers. The market inputs enter "
                       "the network as daily growth and the supply series as levels, all standardised with training-set statistics. "
                       f"Forward pass: {ms:.0f} ms. The numbers equal the saved 2026 test run "
                       "(Code/results/test_predictions_h*.csv).")
