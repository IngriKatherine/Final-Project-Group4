"""Slide 5, Reading the price chart: each 20-day window of WTI futures becomes a small image a CNN encodes.
Visual: two chart images side by side, one before a large price drop and one before a large rise; then the
ablation result (Code/results/chart_ablation)."""
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "05_charts"
theme.header(KEY)

cfg = L.config()
c = cfg["model"]["chart"]
w = cfg["charts"]["window"]
extra = L.chart_extra_weights()
ch = L.charts()

left, right = st.columns([1, 1.5], gap="large")
with left:
    st.markdown(
        "**Idea.** Following Ren et al. (2024) and Jiang, Kelly and Xiu (2023), each 20-day window of WTI "
        "futures prices and volume is drawn as a "
        + (f"{ch[0].shape[1]} × {ch[0].shape[2]}" if ch else "32 × 60") + " pixel image.\n\n"
        f"**Model.** A convolutional encoder turns the image into **{c['embedding_dim']} features** that join the "
        "rest of the network.\n\n"
        f"**What we found.** The network does use the images (feeding it blank charts makes it much worse), but "
        f"they add **{extra:,} weights** and did not improve the forecast, so the final model leaves this branch "
        "switched off.\n\n"
        "**Why it still matters.** It shows deep learning can read the same visual patterns people do, and it is "
        "an honest ablation result.")


def chart_image(k: int, height: int = 250):
    fig = go.Figure(go.Heatmap(z=ch[0][k][::-1], colorscale="gray", showscale=False, zmin=0, zmax=255,
                               hovertemplate="pixel (%{x}, %{y}): %{z}<extra></extra>"))
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      plot_bgcolor="black", margin=dict(l=4, r=4, t=4, b=4))
    theme.show(fig, height=height)


with right:
    if ch is None:
        theme.pending("No chart images yet.", "python -m data_collection.build_charts")
    else:
        imgs, dates = ch
        wti = L.levels().WTI
        fwd = (wti.shift(-w) / wti - 1).reindex(dates).loc["2021":].dropna()     # the next 20 days' change
        examples = [("Before a price drop", fwd.idxmin()), ("Before a price rise", fwd.idxmax())]
        cols = st.columns(2, gap="medium")
        for col, (title, d) in zip(cols, examples):
            with col:
                st.markdown(f"**{title}**")
                chart_image(dates.get_loc(d))
                st.caption(f"The 20 trading days to {d:%d %b %Y}. Over the next 20 days WTI moved "
                           f"**{fwd[d]:+.0%}**.")
        st.caption("Per day: an open tick, a high-low bar and a close tick; brightness is that day's volume. "
                   "The two examples are the largest 20-day drop and rise since 2021.")

st.subheader("The ablation")
m = L._csv(L.RESULTS / "chart_ablation" / "metrics.csv")
if m is None:
    theme.pending("The chart ablation has not been run yet.", "python -m main_model.chart_ablation")
else:
    v = L._by_horizon(m, "model", "val")
    with_c, no_c, blank = "Main model, with chart", "Main model, no chart", "With chart, blank charts"
    theme.figures([
        (f"{extra:,}", "extra weights for the chart branch"),
        (f"{v.loc[with_c, 'mean']:.2f} vs {v.loc[no_c, 'mean']:.2f}",
         "validation RMSE (USD/bbl, mean of 3 horizons), with vs without the chart"),
        (f"{v.loc[with_c, 'h=20']:.2f} → {v.loc[blank, 'h=20']:.2f}",
         "20-day validation RMSE when the charts are replaced by an average chart"),
    ])
    with st.expander("Details"):
        t = L.chart_table()
        if t is not None:
            st.dataframe(t.style.format(precision=3), width="stretch")
        st.write(f"Encoder: Conv 3x3 ({c['channels'][0]} filters), ReLU, max-pool, batch norm → Conv 3x3 "
                 f"({c['channels'][1]} filters), ReLU, max-pool, batch norm → dropout {c['dropout']} → dense layer "
                 f"of {c['embedding_dim']} neurons. Ren et al. (2024) end with an up/down classifier; we replace it "
                 "with the embedding so the chart becomes extra inputs of the fusion layer, learned end to end.")
        st.caption("Mean price RMSE over the 1, 5 and 20 day horizons, forecasts averaged over 3 seeds "
                   "(main_model/chart_ablation.py).")

theme.footer(KEY)
