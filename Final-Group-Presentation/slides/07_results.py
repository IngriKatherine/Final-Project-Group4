"""Slide 7, Results and the forecast time machine.

The four headline results (all read from Code/results): the benchmark, TDNN vs LSTM on the 2025 validation year,
the rolling test 2019-2025, and 2026 (final network, 3 seeds averaged, as in the README and the report). Then the
live time machine (demo/ui.py); the full 2026 chart and tables sit in expanders.
"""
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme
from demo import ui

KEY = "07_results"
theme.header(KEY)


def sat_row(folder: str, split: str, h: int):
    m = L._csv(L.RESULTS / folder / "metrics.csv")
    if m is None:
        return None
    r = m[(m.split == split) & (m.model == "+ satellite") & (m.horizon == h)]
    return r.iloc[0] if len(r) else None


tdnn, lstm = sat_row("input_ablation_tdnn_supplylevel", "val", 20), sat_row("input_ablation_supplylevel", "val", 20)
rk = L.rolling_ranking()
ms = L.test_metrics_seeds()

c1, c2 = st.columns(2, gap="large")
with c1:
    with st.container(border=True):
        st.markdown("**Benchmark: the random walk**")
        st.write("Tomorrow's price = today's. The standard benchmark for oil, and very hard to beat.")
    with st.container(border=True):
        st.markdown("**TDNN vs LSTM, validation 2025, 20 days ahead**")
        if tdnn is not None and lstm is not None:
            theme.figures([(f"{tdnn.rmse_usd:.2f} vs {lstm.rmse_usd:.2f}", "RMSE, USD/bbl (TDNN vs LSTM)"),
                           (f"{tdnn.dir_acc:.0%} vs {lstm.dir_acc:.0%}", "direction right")])
        else:
            st.caption("Comparison files not found (main_model/input_ablation.py).")
with c2:
    with st.container(border=True):
        st.markdown("**Rolling test, 2019-2025**")
        if rk is not None and len(rk):
            top = rk.sort_values("rank").head(10)
            n_tdnn = int(top.model.str.contains("tdnn").sum())
            ours = rk[rk.model == "supply_level_layer_tdnn"]
            best = ours.iloc[0] if len(ours) else rk.sort_values("rank").iloc[0]
            n_years = sum(str(c).isdigit() and int(c) < 2026 for c in rk.columns)
            theme.figures([(f"{len(rk)}", "networks compared"),
                           (f"{n_tdnn} of 10", "of the top 10 are TDNNs"),
                           (f"{int(best.years_beat_rw)} of {n_years}", "years the best TDNN with satellite supply "
                                                                      "beats the random walk")])
        else:
            st.caption("Rolling results not found (main_model/rolling_select.py).")
    with st.container(border=True):
        st.markdown("**2026, the Hormuz shock**")
        if ms is not None:
            theme.figures([(f"{r.rmse_usd:.2f}", f"RMSE {int(r.horizon)} day{'s' if r.horizon > 1 else ''} "
                                                 f"(random walk {r.rmse_rw:.2f})") for r in ms.itertuples()])
            st.caption("USD/bbl, forecasts averaged over 3 seeds: level with the random walk at 1 and 5 days, in a "
                       "year far outside anything seen in training.")

st.subheader("Live demo: the forecast time machine")
st.caption("Someone in the room picks any trading day in 2026. The network forecasts 1, 5 and 20 days ahead from "
           "only what was known that day; **Reveal** plots the forecasts against the actual price and shows the "
           "error in dollars.")
ui.time_machine()

# ---------------------------------------------------------------- details, for questions ---
m1 = L.test_metrics()
if m1 is not None and L.test_predictions(int(m1.horizon.iloc[0])) is not None:
    with st.expander("Details: every 2026 forecast against the actual price"):
        h = st.segmented_control("Horizon", list(m1.horizon), default=int(m1.horizon.iloc[0]), required=True,
                                 format_func=lambda x: f"{x} day" + ("s" if x > 1 else ""), key="res_h")
        p = L.test_predictions(h)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=p.target_date, y=p.true_price, name="actual price",
                                 line=dict(color=theme.INK, width=1.6)))
        fig.add_trace(go.Scatter(x=p.target_date, y=p.pred_price, name=f"forecast made {h} day(s) earlier",
                                 line=dict(color=theme.CRUDE, width=1.6)))
        fig.add_vline(x=L.HORMUZ_CLOSURE, line=dict(color=theme.MUTED, dash="dash"))
        fig.add_annotation(x=L.HORMUZ_CLOSURE, y=1, yref="paper", text="Strait of Hormuz closed", showarrow=False,
                           xanchor="left")
        fig.update_layout(yaxis_title="USD per barrel", hovermode="x unified", legend=dict(orientation="h", y=-0.15))
        theme.show(fig, height=380)
        st.caption("Forecasts of the saved single-seed model (Code/results/main_model.pt), the one the time "
                   "machine uses.")

if ms is not None:
    with st.expander("Details: the 2026 table (3 seeds)"):
        VS = "RMSE vs random walk (negative = better)"
        st.dataframe(ms.assign(vs_rw=lambda x: x.rmse_usd / x.rmse_rw - 1)
                     .rename(columns={**L.METRIC_LABELS, "rmse_rw": "RMSE random walk", "vs_rw": VS,
                                      "seed_sd": "seed SD of RMSE"})
                     .style.format(precision=3).format({VS: "{:+.1%}"}, na_rep="-"),
                     hide_index=True, width="stretch")
        st.caption(f"Best model (TDNN + satellite supply in levels) on 2026 ({L.comparison_folder()}).")

if rk is not None and len(rk):
    with st.expander("Details: the rolling ranking (top 10)"):
        cols = ["rank", "model", "vs_rw_pct", "years_beat_rw", "h=1", "h=5", "h=20"]
        st.dataframe(rk.sort_values("rank").head(10)[cols]
                     .rename(columns={"vs_rw_pct": "RMSE vs random walk (%)", "years_beat_rw": "years beating RW"})
                     .style.format(precision=2), hide_index=True, width="stretch")
        st.caption("Mean RMSE over 2019-2025, one year at a time, each network trained on the years before "
                   "(Code/results/rolling_select/ranking.csv).")

theme.footer(KEY)
