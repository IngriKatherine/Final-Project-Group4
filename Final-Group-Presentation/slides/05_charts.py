"""Slide 5, Reading the price chart: each 20-day window of WTI futures becomes a small image a CNN encodes.
Visual: how it works (the pipeline, and one day of the picture up close); two chart images, one before a large
price drop and one before a large rise; then the ablation result (Code/results/chart_ablation)."""
import html

import numpy as np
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

H_px, W_px = (ch[0].shape[1], ch[0].shape[2]) if ch else (32, 60)

# ---------------------------------------------------------------- how it works ---
st.subheader("How it works")
off = not c.get("enabled", True)
steps = [  # (title, detail, accent colour)
    (f"Last {w} trading days", "open, high, low, close and volume of WTI futures", theme.INK_2),
    (f"A {H_px} x {W_px} image", "3 pixel columns per day; brightness is the day's volume", theme.INK_2),
    (f"Convolution, {c['channels'][0]} filters", "3x3 filters slide over the image and pick up small local patterns; max-pool",
     theme.YELLOW),
    (f"Convolution, {c['channels'][1]} filters", "combine those into larger shapes; max-pool", theme.YELLOW),
    (f"{c['embedding_dim']} features", "a dense layer sums up the chart in 32 numbers", theme.YELLOW),
    ("Fusion layer", "joins them with the long and short memory", theme.CRUDE),
    ("Forecasts", "WTI 1, 5 and 20 days ahead", theme.CRUDE),
]
cards = []
for i, (title, detail, col) in enumerate(steps, 1):
    cards.append(f'<div style="flex:1 1 0; min-width:118px; background:{theme.SURFACE}; border:1px solid {theme.RULE}; '
                 f'border-top:3px solid {col}; border-radius:8px; padding:0.55rem 0.7rem;">'
                 f'<div style="font-size:0.75rem; color:{theme.MUTED};">Step {i}</div>'
                 f'<div style="font-weight:650; font-size:0.95rem; line-height:1.25;">{html.escape(title)}</div>'
                 f'<div style="font-size:0.82rem; color:{theme.INK_2}; line-height:1.35; margin-top:0.2rem;">'
                 f'{html.escape(detail)}</div></div>')
    if i < len(steps):
        cut = off and i == 5                                   # the chart branch is off in the final model
        arrow = "&#8674;" if cut else "&#8594;"
        note = f'<div style="font-size:0.68rem; color:{theme.MUTED};">off</div>' if cut else ""
        cards.append(f'<div style="align-self:center; text-align:center; color:{theme.MUTED}; font-size:1.2rem;">'
                     f'{arrow}{note}</div>')
st.html('<div style="display:flex; gap:6px; align-items:stretch; margin:0.2rem 0 0.6rem;">' + "".join(cards) + "</div>")
st.caption("Following Ren et al. (2024) and Jiang, Kelly and Xiu (2023). Each image is scaled on its own window: the "
           "lowest low is the bottom row and the highest high the top row, so the network sees the shape of the "
           "last month, not the price level. The weights of all layers are learned together with the rest of the "
           "network by backpropagation." + (" The dotted arrow marked off: the final model runs without this branch." if off else ""))

left, right = st.columns([1, 1.5], gap="large")
with left:
    st.markdown(
        f"**What we found.** The network does use the images (feeding it blank charts makes it much worse), but "
        f"they add **{extra:,} weights** and did not improve the forecast, so the final model leaves this branch "
        "switched off.\n\n"
        "**What it tells us.** The network relies on the images, yet the same network without them forecasts "
        "better: the chart patterns of 2006 to 2024 did not carry over to new years. On its own, the paper's CNN "
        "did not predict direction better than the random walk in our replication.")
    strip_slot = st.container()                                   # filled below, once the examples are known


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
                end = wti.index[min(wti.index.get_loc(d) + w, len(wti) - 1)]     # last day of the next 20
                shock = (f" The Strait of Hormuz closed on {L.HORMUZ_CLOSURE:%d %b %Y}, inside those 20 days: "
                         "news that no chart contains." if d < L.HORMUZ_CLOSURE <= end else "")
                st.caption(f"The 20 trading days to {d:%d %b %Y}. Over the next 20 days WTI moved "
                           f"**{fwd[d]:+.0%}**.{shock}")
        # one day up close: the last 5 days of the drop example, cropped to the rows they use
        k = dates.get_loc(examples[0][1])
        strip = ch[0][k][::-1][:, -15:]
        used = np.where(strip.max(axis=1) > 0)[0]
        if len(used):
            strip = strip[max(used.min() - 1, 0): min(used.max() + 2, strip.shape[0])]
        pos = wti.index.get_loc(examples[0][1])
        days = wti.index[pos - 4: pos + 1]
        strip_slot.markdown("**One day up close:** the last 5 days of the drop example")
        fig = go.Figure(go.Heatmap(z=strip, colorscale="gray", showscale=False, zmin=0, zmax=255,
                                   hovertemplate="column %{x}, row %{y}: %{z}<extra></extra>"))
        for x in (2.5, 5.5, 8.5, 11.5):
            fig.add_vline(x=x, line=dict(color=theme.MUTED, width=1, dash="dot"))
        fig.update_layout(xaxis=dict(tickmode="array", tickvals=[1, 4, 7, 10, 13],
                                     ticktext=[f"{d:%d %b}" for d in days], showgrid=False),
                          yaxis=dict(visible=False), plot_bgcolor="black",       # stretched to the column width
                          margin=dict(l=4, r=4, t=6, b=4))
        with strip_slot:
            theme.show(fig, height=230)
            st.caption("Each day is 3 pixel columns, separated by dotted lines: an open tick on the left, the "
                       "high-low bar in the middle, a close tick on the right.")
        st.caption("Per day: an open tick, a high-low bar and a close tick; brightness is that day's volume. "
                   "The two examples are the largest 20-day drop and rise since 2021, picked after the fact. "
                   "Could you call them from the picture? The network could not.")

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
